# LAB REPORT: Qwen training-step profile

Date: 2026-12-16
Status: DONE
Related item: Training-step profiling

## 1. Idea

**Question:** which phase takes longest in the recorded Qwen step? **Result:** backward, at 121.3 ms of the three named phases.

## 2. Setup

- **Recorded profile:** Qwen2.5-0.5B-Instruct, BF16, one 256-token chunk per step, AdamW, RTX 3060 Ti (`README.md`, lines 5, 21–28). Historical PyTorch version and full run settings are unavailable.
- **Independent variable:** phase (forward, backward, AdamW). **Dependent:** phase time and sampled memory. **Controls:** same recorded Qwen step/configuration.
- **Separate runnable example:** seed-7 width-32, four-head encoder, two 24-token sequences; CPU default (`step_profile.py`, lines 14–23, 42–50). Its command is an example, not the source of Qwen timings.

## 3. Method

**Phase-level CUDA-event profile with separate tensor-storage accounting.** The recorded phase timings directly answer the ranking question. Nested operator totals are excluded because they can include child operations (`README.md`, line 27).

## 4. Results

| Qwen phase | Time |
|---|---:|
| Forward | 61.9 ms |
| Backward | 121.3 ms |
| AdamW | 50.2 ms |
| Full step | 233.9 ms |

Values are from [`README.md`](README.md), line 5. Parameters plus optimizer state used 2,964.2 MB; sampled peak was 5,092.6 MB during an optimizer phase (`README.md`, lines 11, 25).

Separate synthetic example: README records 17,302,528 bytes peak; parameters, gradients, and AdamW state were 34,176, 34,176, and 68,400 bytes (`README.md`, line 19). This is not a Qwen result.

## 5. Verification

The source labels phases and gathers tensor storage (`step_profile.py`, lines 23–39). Historical per-step samples and complete run settings are unavailable. Memory fields `activ_mb` and `autograd_mb` overlap (`README.md`, line 28). The included CPU tests exercise only the synthetic profiler (`../../tests/test_labs.py`).

## 6. Decision

**CONFIRMED, limited to the three README phase timings:** backward is largest (121.3 ms vs. 61.9 ms forward and 50.2 ms AdamW). The synthetic profiler is not evidence for the Qwen timings. Repeat the Qwen profile with its original configuration before optimization decisions.

## 7. Appendix

Sources: [`README.md`](README.md), [`step_profile.py`](step_profile.py), [`qwen_operator_profile.csv`](qwen_operator_profile.csv), [`qwen_memory_timeline.csv`](qwen_memory_timeline.csv), [`../../tests/test_labs.py`](../../tests/test_labs.py).

Synthetic profiler commands:

```sh
python -m systems.step_profile.step_profile
python -m systems.step_profile.step_profile --device cuda
```
