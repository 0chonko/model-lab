# LAB REPORT: Fused MoE dispatch timing

Date: 2026-12-16
Status: DONE
Related item: Fused dispatch

## 1. Idea

**Question:** when does fused dispatch beat PyTorch gather? **Recorded result:** v6 had lower median latency on three of four shapes; the largest favored PyTorch.

## 2. Setup

- RTX 3060 Ti, top-2 routing; timings in milliseconds (`README.md`, lines 11–14).
- **Independent variable:** implementation—PyTorch gather or CUDA variants v4–v7. **Dependent:** CUDA-event latency. **Controls:** same shape and routing fan-out `k=2`.
- Four shapes vary tokens `T`, width `H`, and experts `E`.
- Recorded values are medians of three trial means, with 50 CUDA-event measurements per trial (`README.md`, lines 32–34).

## 3. Method

**Matched CUDA-event timing across four fixed shapes.** The shape matrix includes decode, medium, wide-expert, and large-prefill cases. The 3-of-4 comparison is retrospective and descriptive, not a predeclared threshold.

## 4. Results

| Shape `T×H×E` | PyTorch (ms) | v4 (ms) | v5 (ms) | v6 (ms) | v7 (ms) |
|---|---:|---:|---:|---:|---:|
| 4,096×4,096×32 | 5.595 | 3.043 | 3.038 | 1.984 | 1.979 |
| 4,096×4,096×256 | 40.798 | 13.026 | 13.031 | 12.000 | 11.941 |
| 16,384×16,384×32 | 18.080 | 47.307 | 47.406 | 30.932 | 30.903 |
| 1×4,096×32 | 3.758 | 0.205 | 0.205 | 0.098 | 0.097 |

Medians are from [`timings.csv`](timings.csv). v6 is lower than PyTorch on three shapes and higher on the largest. v7 adds little over v6 here (`README.md`, lines 19–26).

## 5. Verification

The timing table has all four shapes and PyTorch/v4–v7 entries. The original PyTorch baseline and CUDA v4–v7 sources, input generator, and pack checker are now included with the experiment. Historical raw trial values and a full environment manifest remain unavailable. Triton cells are empty; README attributes the failed attempts to missing `Python.h` (`README.md`, line 34).

## 6. Decision

**CONFIRMED, descriptively:** v6 has lower recorded median time on three of four sampled shapes, using a retrospective criterion. This does not establish correctness or a universal winner. Test output equivalence and deployment-representative shapes before adoption.

## 7. Appendix

Sources: [`README.md`](README.md), [`timings.csv`](timings.csv), [`results.png`](results.png), [PyTorch baseline](router_baseline.py), [input generator](gen_tokens.py), [pack checker](log_route.h), and CUDA [v4](v4/fused_moe.cu), [v5](v5/fused_moe.cu), [v6](v6/fused_moe.cu), and [v7](v7/fused_moe.cu). `baseline` is PyTorch gather; v4–v7 are global histogram/scalar pack, privatized histogram, vectorized pack, and warp top-2 plus vectorized pack. `gen_tokens.h` loads generated binary inputs.
