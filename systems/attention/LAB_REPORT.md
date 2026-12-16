# LAB REPORT: Attention batching and padding

Date: 2026-12-16
Status: DONE
Related item: Attention batching

## 1. Idea

**Question:** does padding or an alternative attention path beat exact-length calls, including preparation? **Results:** full-path padding was 2.631× slower on the original FP32 workload; packed varlen missed the requirement to beat both baselines on the severe BF16 workload.

Predeclared primary threshold: paired 95% CI wholly beyond ±10% for padded/exact latency. Packed varlen advances only if its full-path upper 95% bound is below 0.90 against both exact and dense; compact mask also needs the same backend (`PROTOCOL.md`, lines 36–45; `VARIANTS_PROTOCOL.md`, lines 3–11).

## 2. Setup

- RTX 3060 Ti; PyTorch 2.13.0+cu130; CUDA 13.0; driver 580.178.04. Four heads, width 64, noncausal, zero dropout; FP32 and BF16 separately.
- **Independent variable:** exact-length loop, dense padding, compact mask, length buckets, packed varlen, or FlexAttention. **Dependent:** valid-output correctness and latency. **Controls:** matched inputs, seeds `(7, 17, 29)`, five warmups, two blocks per arm.
- Full path used synchronized wall time; prebuilt path used CUDA events. Baseline: 12 pairs normally, 24 for primary and largest eligible cell per dtype. Alternatives: 12 workers per case (`PROTOCOL.md`, lines 89–110; `VARIANTS_PROTOCOL.md`, lines 37–45).
- **Severe workload:** eight requests `[64,64,64,64,64,64,64,1024]` (`PROTOCOL.md`, lines 69–73). **Short equal workload:** eight requests of length 256 (`pad_waste.py`, lines 40–42).

## 3. Method

**Correctness-gated paired A/B benchmark.** Baseline full path includes packing, mask construction, SDPA, and output views; prebuilt timing covers SDPA with inputs prepared (`PROTOCOL.md`, lines 89–98). Alternative full path includes preparation; Flex compilation is warmed up and excluded from steady-state timing (`VARIANTS_PROTOCOL.md`, lines 30–35).

## 4. Results

| Comparison | Ratio (numerator / denominator) | 95% paired CI | Gate and result |
|---|---:|---:|---|
| Original FP32 `[32,128,512]`, full path | Padded / exact = 2.631× | 2.612–2.642 | Slower if CI entirely >1.10; met |
| Original FP32, prebuilt | Padded / exact = 2.221× | 2.216–2.230 | Descriptive; not primary full-path gate |
| Severe BF16 packed varlen | Packed / exact loop = 1.738× | 1.680–1.753 | Required upper bound <0.90; missed |
| Severe BF16 packed varlen | Packed / dense = 0.353× | 0.316–0.381 | Required upper bound <0.90; met |
| Severe BF16 buckets | Buckets / exact loop = 0.805× | 0.792–0.828 | Exploratory |
| Short equal FP32 compact mask | Compact / dense = 1.001× | 0.974–1.015 | Required upper bound <0.90 and same backend; missed |

Original full-path latencies were 0.3575 ms padded and 0.1360 ms exact. The severe case used seven 64-token requests and one 1,024-token request; the short equal case used eight 256-token requests.

**Correctness checks, separately from performance:** 588 baseline cases were accepted across 24 processes; all 600 alternative observations passed output checks across 12 workers.

## 5. Verification

The reported correctness checks passed. GPU clocks were not locked; BF16 backend dispatch varied across arms. Full and prebuilt timings use different clocks. Native varlen FP32, FlexAttention FP32, third-party FlashAttention, other GPUs, queue wait, service latency, and full-model performance were not measured.

## 6. Decision

- **Baseline:** CONFIRMED slower for the original FP32 full-path workload; paired CI is above 1.10.
- **Packed varlen:** misses the stated criterion because it beats dense padding but not the exact-length loop.
- **Compact mask:** misses the 0.90 criterion. Buckets were faster than the exact loop on the severe workload, but queue wait remains unmeasured.

## 7. Appendix

Protocols: [`PROTOCOL.md`](PROTOCOL.md), [`VARIANTS_PROTOCOL.md`](VARIANTS_PROTOCOL.md). Public figure paths: [`figures/variant_results.svg`](figures/variant_results.svg), [`figures/variant_layout.svg`](figures/variant_layout.svg), [`figures/comparison-buckets-loop.svg`](figures/comparison-buckets-loop.svg), [`figures/comparison-compact-dense.svg`](figures/comparison-compact-dense.svg), [`figures/comparison-packed-dense.svg`](figures/comparison-packed-dense.svg), [`figures/comparison-packed-loop.svg`](figures/comparison-packed-loop.svg).

Reproduction from this directory: `python3 pad_waste.py --check-only`; `python3 pad_waste.py` then `python3 pad_waste.py --pilot runs/<pilot-id>` and `python3 summarize.py runs/<main-id>`; `python3 run_variants.py --output variant_runs` then `python3 run_variants.py --output variant_runs --pilot variant_runs/<pilot-id>` and `python3 report_variants.py variant_runs/<main-id>`.
