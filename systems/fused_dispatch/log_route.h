#pragma once

#include "gen_tokens.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace route_log {

inline bool wanted(int argc, char** argv) {
  for (int i = 1; i < argc; ++i)
    if (std::string(argv[i]) == "--log") return true;
  return false;
}

// Each packed slot must map to a unique (t,k) with matching w and x[t].
inline bool check_pack(const float* x, const int* topk_idx, const float* topk_w, const int* counts,
                       const int* offsets, const float* packed_x, const float* packed_w,
                       const int* packed_idx, int T, int H, int E, int K, float atol = 1e-4f) {
  std::vector<char> used(T * K, 0);
  for (int e = 0; e < E; ++e) {
    if (offsets[e + 1] - offsets[e] != counts[e]) {
      fprintf(stderr, "pack fail: expert %d range %d != count %d\n", e, offsets[e + 1] - offsets[e],
              counts[e]);
      return false;
    }
    for (int p = offsets[e]; p < offsets[e + 1]; ++p) {
      int t = packed_idx[p];
      if (t < 0 || t >= T) {
        fprintf(stderr, "pack fail: bad token id %d at p=%d\n", t, p);
        return false;
      }
      // claim one unused topk slot that selected this expert
      int k = -1;
      for (int j = 0; j < K; ++j) {
        if (topk_idx[t * K + j] == e && !used[t * K + j]) {
          k = j;
          break;
        }
      }
      if (k < 0) {
        fprintf(stderr, "pack fail: t=%d not routed to expert %d (or duplicate)\n", t, e);
        return false;
      }
      used[t * K + k] = 1;
      if (fabsf(packed_w[p] - topk_w[t * K + k]) > atol) {
        fprintf(stderr, "pack fail: packed_w[%d]=%.6g vs topk_w[%d,%d]=%.6g\n", p, packed_w[p], t, k,
                topk_w[t * K + k]);
        return false;
      }
      for (int h = 0; h < H; ++h) {
        if (fabsf(packed_x[p * H + h] - x[t * H + h]) > atol) {
          fprintf(stderr, "pack fail: packed_x[%d] != x[%d] at h=%d\n", p, t, h);
          return false;
        }
      }
    }
  }
  for (int i = 0; i < T * K; ++i) {
    if (!used[i]) {
      fprintf(stderr, "pack fail: missing assignment t=%d k=%d\n", i / K, i % K);
      return false;
    }
  }
  return true;
}

inline void dump(const char* argv0, const char* stem, const std::vector<int>& idx, int T, int H,
                 int E, int K, const std::vector<float>& w, const std::vector<int>& counts,
                 const std::vector<int>& offsets, const std::vector<int>& packed_idx,
                 const std::vector<float>& packed_w) {
  std::string dir = tokens::repo_root(argv0) + "/bench/logs";
  mkdir(dir.c_str(), 0755);
  std::string path = dir + "/" + stem + "_T" + std::to_string(T) + "_H" + std::to_string(H) + "_E" +
                     std::to_string(E) + "_k" + std::to_string(K) + ".json";
  FILE* f = fopen(path.c_str(), "w");
  if (!f) {
    fprintf(stderr, "failed to write %s\n", path.c_str());
    return;
  }
  fprintf(f, "{\"indexes\":[");
  for (int t = 0; t < T; ++t) {
    if (t) fputc(',', f);
    fputc('[', f);
    for (int k = 0; k < K; ++k) {
      if (k) fputc(',', f);
      fprintf(f, "%d", idx[t * K + k]);
    }
    fputc(']', f);
  }
  fprintf(f, "],\"weights\":[");
  for (int t = 0; t < T; ++t) {
    if (t) fputc(',', f);
    fputc('[', f);
    for (int k = 0; k < K; ++k) {
      if (k) fputc(',', f);
      fprintf(f, "%.9g", w[t * K + k]);
    }
    fputc(']', f);
  }
  fprintf(f, "],\"counts\":[");
  for (size_t e = 0; e < counts.size(); ++e) {
    if (e) fputc(',', f);
    fprintf(f, "%d", counts[e]);
  }
  fprintf(f, "],\"offsets\":[");
  for (size_t e = 0; e < offsets.size(); ++e) {
    if (e) fputc(',', f);
    fprintf(f, "%d", offsets[e]);
  }
  fprintf(f, "],\"packed_idx\":[");
  for (size_t i = 0; i < packed_idx.size(); ++i) {
    if (i) fputc(',', f);
    fprintf(f, "%d", packed_idx[i]);
  }
  fprintf(f, "],\"packed_w\":[");
  for (size_t i = 0; i < packed_w.size(); ++i) {
    if (i) fputc(',', f);
    fprintf(f, "%.9g", packed_w[i]);
  }
  fprintf(f, "]}");
  fclose(f);
}

}  // namespace route_log
