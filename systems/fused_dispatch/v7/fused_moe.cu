// v7: v6 pack plus a warp-parallel top-2. One warp per token.
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>

#include "../gen_tokens.h"
#include "../log_route.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <nvtx3/nvtx3.hpp>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

__global__ void tokens_to_logits(const float* x, const float* W, float* logits, int T, int H,
                                 int E) {
  int t = blockIdx.x;
  if (t >= T) return;
  for (int e = threadIdx.x; e < E; e += blockDim.x) {
    float s = 0.f;
    for (int h = 0; h < H; ++h) s += x[t * H + h] * W[h * E + e];
    logits[t * E + e] = s;
  }
}

__device__ void consider_top2(float v, int i, float& b, int& ib, float& s, int& is) {
  if (v > b) {
    s = b;
    is = ib;
    b = v;
    ib = i;
  } else if (v > s) {
    s = v;
    is = i;
  }
}

// One warp per token. Each lane owns a strided slice of the expert row, then the warp merges top-2.
__global__ void top2_softmax_kernel(const float* logits, int T, int E, int* topk_idx,
                                    float* topk_w) {
  int t = blockIdx.x;
  if (t >= T) return;
  int lane = threadIdx.x;
  const float* row = logits + static_cast<long long>(t) * E;

  float best = -INFINITY, second = -INFINITY;
  int ib = 0, isec = 1;
  for (int e = lane; e < E; e += 32) {
    float v = row[e];
    if (v > best) {
      second = best;
      isec = ib;
      best = v;
      ib = e;
    } else if (v > second) {
      second = v;
      isec = e;
    }
  }

  for (int offset = 16; offset > 0; offset >>= 1) {
    float ob = __shfl_xor_sync(0xffffffff, best, offset);
    int oib = __shfl_xor_sync(0xffffffff, ib, offset);
    float os = __shfl_xor_sync(0xffffffff, second, offset);
    int ois = __shfl_xor_sync(0xffffffff, isec, offset);
    consider_top2(ob, oib, best, ib, second, isec);
    consider_top2(os, ois, best, ib, second, isec);
  }

  if (lane == 0) {
    float m = fmaxf(best, second);
    float e0 = expf(best - m);
    float e1 = expf(second - m);
    float s = e0 + e1;
    topk_idx[t * 2 + 0] = ib;
    topk_idx[t * 2 + 1] = isec;
    topk_w[t * 2 + 0] = e0 / s;
    topk_w[t * 2 + 1] = e1 / s;
  }
}

// inputs:
// x[T,H], topk_idx, topk_w, T,H,E,K

// outputs:
// packed buffers + offsets + counts
// One block, many tokens. Shared histogram, then one global atomic per expert that this block touched.
__global__ void histogram(const int* topk_idx, int T, int E, int* d_counts) {
  extern __shared__ int sh[];
  for (int e = threadIdx.x; e < E; e += blockDim.x) sh[e] = 0;
  __syncthreads();

  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t < T) {
    atomicAdd(&sh[topk_idx[t * 2]], 1);
    atomicAdd(&sh[topk_idx[t * 2 + 1]], 1);
  }
  __syncthreads();

  for (int e = threadIdx.x; e < E; e += blockDim.x)
    if (sh[e]) atomicAdd(&d_counts[e], sh[e]);
}


void exclusive_scan(const int* counts, int* offsets, int E) {
  offsets[0] = 0;
  for (int e = 0; e < E; e++) {
    offsets[e + 1] = offsets[e] + counts[e];
  }
}

// __global__ void histo_and_scan(const int* topk_idx, int T, int* counts, int* offsets, int E) {
//   cg::grid_group grid = cg::this_grid(); //

//   // copy of histo
//   int t = blockIdx.x;
//   if (t < T) {
//     for (int j = 0; j<2; j++ ) {
//       int curr_expert = topk_idx[t * 2 + j];
//       atomicAdd(&counts[curr_expert], 1);
//     }
//   }

//   grid.sync();

//   // now es
//   if (blockIdx.x == 0 && threadIdx.x == 0) {
//     offsets[0] = 0;
//     for (int e = 0; e < E; e++) {
//       offsets[e + 1] = offsets[e] + counts[e];
//     }
//   }

//   grid.sync();

// }

__global__ void exclusive_scan_device(const int* counts, int* offsets, int E) {
  if (threadIdx.x || blockIdx.x) return;
  offsets[0] = 0;
  for (int e = 0; e < E; ++e)
    offsets[e + 1] = offsets[e] + counts[e];
}

// One block per token. Thread 0 claims slots; all threads copy x (float4). H % 4 == 0.
__global__ void pack(float* x, int* topk_idx, float* topk_w, int* offsets,
                     float* packed_x, float* packed_w, int* packed_idx, int T, int H) {
  int t = blockIdx.x;
  if (t >= T) return;

  int i0 = topk_idx[t * 2 + 0];
  int i1 = topk_idx[t * 2 + 1];
  float w0 = topk_w[t * 2 + 0];
  float w1 = topk_w[t * 2 + 1];

  // Broadcast atomic positions — locals on thread 0 are invisible to the rest of the block.
  __shared__ int pos0, pos1;
  if (threadIdx.x == 0) {
    pos0 = atomicAdd(&offsets[i0], 1);
    packed_idx[pos0] = t;
    packed_w[pos0] = w0;

    pos1 = atomicAdd(&offsets[i1], 1);
    packed_idx[pos1] = t;
    packed_w[pos1] = w1;
  }
  __syncthreads();

  for (int h = threadIdx.x * 4; h < H; h += blockDim.x * 4) {
    float4 v = *reinterpret_cast<const float4*>(x + t * H + h);
    *reinterpret_cast<float4*>(packed_x + pos0 * H + h) = v;
    *reinterpret_cast<float4*>(packed_x + pos1 * H + h) = v;
  }
}

void route_and_dispatch(float* d_x, float* d_W, float* d_logits, int* d_topk_idx, float* d_topk_w,
                        int* d_counts, int* d_offsets, int* h_counts, int* h_ranges,
                        float* d_packed_x, float* d_packed_w, int* d_packed_idx, int T, int H,
                        int E, bool capture) {
  nvtxRangePush("tokens_to_logits");
  tokens_to_logits<<<T, 32>>>(d_x, d_W, d_logits, T, H, E);
  nvtxRangePop();
  nvtxRangePush("top2_softmax_kernel");
  top2_softmax_kernel<<<T, 32>>>(d_logits, T, E, d_topk_idx, d_topk_w);
  nvtxRangePop();

  nvtxRangePush("fused");
  cudaMemset(d_counts, 0, E * sizeof(int));
  int threads = 256;
  int blocks = (T + threads - 1) / threads;
  histogram<<<blocks, threads, E * sizeof(int)>>>(d_topk_idx, T, E, d_counts);
  exclusive_scan_device<<<1, 1>>>(d_counts, d_offsets, E);
  if (capture) {
    cudaMemcpy(h_counts, d_counts, E * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_ranges, d_offsets, (E + 1) * sizeof(int), cudaMemcpyDeviceToHost);
  }
  // void* args[] = {&d_topk_idx, &T, &d_counts, &d_offsets, &E};
  // cudaLaunchCooperativeKernel(
  //   (void*)histo_and_scan,
  //   dim3(T), dim3(1), args, 0, nullptr);
  nvtxRangePop();
  nvtxRangePush("pack");
  int pack_block = 256;
  if (const char* s = std::getenv("PACK_BLOCK")) pack_block = std::atoi(s);
  if (pack_block < 1) pack_block = 1;
  pack<<<T, pack_block>>>(d_x, d_topk_idx, d_topk_w, d_offsets, d_packed_x, d_packed_w, d_packed_idx, T, H);
  nvtxRangePop();
}

int main(int argc, char** argv) {
  int T = 4096, H = 4096, E = 32, K = 2;
  if (argc >= 4) {
    T = std::atoi(argv[1]);
    H = std::atoi(argv[2]);
    E = std::atoi(argv[3]);
  }

  std::vector<float> hx, hW;
  if (!tokens::load(argv[0], T, H, E, hx, hW)) return 1;

  float *d_x, *d_W, *d_logits, *d_topk_w, *d_packed_x, *d_packed_w;
  int *d_topk_idx, *d_counts, *d_offsets, *d_packed_idx;
  cudaMalloc(&d_x, T * H * sizeof(float));
  cudaMalloc(&d_W, H * E * sizeof(float));
  cudaMalloc(&d_logits, T * E * sizeof(float));
  cudaMalloc(&d_topk_idx, T * K * sizeof(int));
  cudaMalloc(&d_topk_w, T * K * sizeof(float));
  cudaMalloc(&d_counts, E * sizeof(int));
  cudaMalloc(&d_offsets, (E + 1) * sizeof(int));
  cudaMalloc(&d_packed_idx, T * K * sizeof(int));
  cudaMalloc(&d_packed_x, T * K * H * sizeof(float));
  cudaMalloc(&d_packed_w, T * K * sizeof(float));
  cudaMemcpy(d_x, hx.data(), T * H * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(d_W, hW.data(), H * E * sizeof(float), cudaMemcpyHostToDevice);

  std::vector<int> h_counts(E), h_ranges(E + 1);
  constexpr int warmup = 10, iters = 50;
  for (int i = 0; i < warmup; ++i)
    route_and_dispatch(d_x, d_W, d_logits, d_topk_idx, d_topk_w, d_counts, d_offsets,
                       h_counts.data(), h_ranges.data(), d_packed_x, d_packed_w, d_packed_idx, T, H,
                       E, false);
  cudaDeviceSynchronize();

  cudaProfilerStart();
  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  cudaEventRecord(start);
  for (int i = 0; i < iters; ++i)
    route_and_dispatch(d_x, d_W, d_logits, d_topk_idx, d_topk_w, d_counts, d_offsets,
                       h_counts.data(), h_ranges.data(), d_packed_x, d_packed_w, d_packed_idx, T, H,
                       E, false);
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);
  float ms = 0.f;
  cudaEventElapsedTime(&ms, start, stop);
  printf("ms=%.3f\n", ms / iters);
  cudaEventDestroy(start);
  cudaEventDestroy(stop);

  std::vector<int> h_idx(T * K), h_packed_idx(T * K);
  std::vector<float> h_w(T * K), h_packed_w(T * K);

  route_and_dispatch(d_x, d_W, d_logits, d_topk_idx, d_topk_w, d_counts, d_offsets,
                     h_counts.data(), h_ranges.data(), d_packed_x, d_packed_w, d_packed_idx, T, H,
                     E, true);

  cudaMemcpy(h_idx.data(), d_topk_idx, T * K * sizeof(int), cudaMemcpyDeviceToHost);
  cudaMemcpy(h_w.data(), d_topk_w, T * K * sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemcpy(h_packed_idx.data(), d_packed_idx, T * K * sizeof(int), cudaMemcpyDeviceToHost);
  cudaMemcpy(h_packed_w.data(), d_packed_w, T * K * sizeof(float), cudaMemcpyDeviceToHost);
  cudaProfilerStop();

  int ok = 0;
  if (route_log::wanted(argc, argv)) {
    // packed_x only needed for --log correctness (large at default T/H)
    std::vector<float> h_packed_x(T * K * H);
    cudaMemcpy(h_packed_x.data(), d_packed_x, T * K * H * sizeof(float), cudaMemcpyDeviceToHost);
    if (!route_log::check_pack(hx.data(), h_idx.data(), h_w.data(), h_counts.data(), h_ranges.data(),
                               h_packed_x.data(), h_packed_w.data(), h_packed_idx.data(), T, H, E, K))
      ok = 1;
    route_log::dump(argv[0], "v7_fused_moe", h_idx, T, H, E, K, h_w, h_counts, h_ranges, h_packed_idx,
                    h_packed_w);
  }

  printf("counts: ");
  for (int e = 0; e < E; ++e) printf("%d ", h_counts[e]);
  printf("\n");
  printf("offsets: ");
  for (int e = 0; e < E + 1; ++e) printf("%d ", h_ranges[e]);
  printf("\n");

  printf("v7: T=%d H=%d E=%d k=%d\n", T, H, E, K);
  int show = T < 8 ? T : 4;
  for (int t = 0; t < show; ++t) {
    printf("  t=%d idx=[%d,%d] w=[%.4f,%.4f]\n", t, h_idx[t * K], h_idx[t * K + 1], h_w[t * K],
           h_w[t * K + 1]);
  }
  if (T > show) printf("  ... (%d tokens)\n", T);
  if (T <= 8) {
    for (int e = 0; e < E; ++e) {
      printf("expert %d:", e);
      for (int p = h_ranges[e]; p < h_ranges[e + 1]; ++p)
        printf(" t=%d w=%.4f", h_packed_idx[p], h_packed_w[p]);
      printf("\n");
    }
  }

  cudaFree(d_x);
  cudaFree(d_W);
  cudaFree(d_logits);
  cudaFree(d_topk_idx);
  cudaFree(d_topk_w);
  cudaFree(d_counts);
  cudaFree(d_offsets);
  cudaFree(d_packed_idx);
  cudaFree(d_packed_x);
  cudaFree(d_packed_w);
  return ok;
}
