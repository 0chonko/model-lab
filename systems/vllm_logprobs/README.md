# vLLM logprobs: noise and planted bugs

## Motivation

Logprobs can show an engine bug that output text hides, but only if you know how far they move when nothing is wrong. This plants bugs in Transformers to see what a logprob test catches, then measures how far vLLM's logprobs move across settings and execution paths. [Full write-up](https://blog.0chonko.dev/blog/what-moves-vllm-logprobs/).

## Setup

Qwen3-0.6B, GSM8K questions, one RTX 3060 Ti (8 GB), vLLM 0.35.0, torch 2.14.0, Transformers 5.25.1. Runs were made on 22, 23 and 28 December 2026.

An FP32 Transformers run writes 32 tokens for each of 1,024 prompts, and every condition scores those same tokens. Each prompt gets four statistics: exact output match, token agreement, token margin and mean absolute logprob difference. A test suite flags a condition when its mean passes a threshold set for 1% false alarms. N80 is the number of prompts needed to flag it in 80% of suites.

## Planted bugs

Prompts needed, in Transformers. "-" means 64 were not enough.

| Planted bug | Exact | Agreement | Margin | Logprob |
| --- | ---: | ---: | ---: | ---: |
| Rotary position off by 1 | - | 64 | 16 | 2 |
| Stale KV cache write, 1 layer | - | - | - | 32 |
| Stale KV cache write, 7 layers | 64 | 64 | 16 | 4 |
| RMSNorm epsilon 1e-5 (correct: 1e-6) | - | - | - | - |
| RMSNorm epsilon 1e-4 | - | 64 | 32 | 2 |

![Share of test suites flagging three planted bugs, against suite size](figures/bug-detection.png)

## vLLM settings and paths

The baseline scores 7.69 (x 0.001). Eager mode moves it by +0.73 [0.52, 0.94], as does turning compilation off. A wrong epsilon of 1e-5 moves it less, by +0.50.

![Score shifts against the baseline vLLM run](figures/score-shifts.png)

![Eager minus baseline, per prompt](figures/eager-per-prompt.svg)

Removing one BF16 rounding by hand did not explain the shift.

![Four ways of removing a BF16 rounding](figures/rounding.svg)

With an epsilon of 1e-4 planted on n-gram drafting, self-drafting, FP8 and GPTQ-Int8, two prompts were enough on each. The self-drafting bug run was added after the main experiment.

![Flag rates for drafting and quantized paths, with and without a planted bug](figures/paths-flag-rate.svg)

Carrying the Transformers thresholds over to vLLM, the highest false-alarm rate across ten harmless settings was 1.8%. With those thresholds the 1e-4 epsilon bug needs 4 prompts, not 2. It needs 2 when thresholds are recalibrated on vLLM's own harmless runs.

## Repeat test

| 200 prompts, up to 384 tokens | Identical outputs | Right/wrong changes |
| --- | ---: | ---: |
| One request at a time, twice | 200 | 0 |
| Same batch twice | 129 | 5 |
| One at a time against batched | 93 | 7 |
| Batched against shuffled batch | 96 | 10 |

## Files

| File | Content |
| --- | --- |
| [faults.py](faults.py) | The planted bugs and the checks that they took effect |
| [detect.py](detect.py) | Statistics, thresholds and N80 |
| [transformers_run.py](transformers_run.py) | Reference and planted-bug runs |
| [vllm_run.py](vllm_run.py) | vLLM settings, paths and planted bugs |
| [quant_ref.py](quant_ref.py) | FP32 references for FP8 and GPTQ-Int8 |
| [repeat_test.py](repeat_test.py) | The repeat test |
| [kernel/](kernel/) | SiLU kernel patch and build script |
| [analyze.py](analyze.py) | All numbers above from `results/` |
| [results/](results/) | Per-prompt scores and the repeat test outputs, as hashes |

## Reproduce

Recompute the numbers (NumPy only):

```sh
cd systems/vllm_logprobs
python analyze.py
```

Run the experiments again (CUDA GPU with vLLM):

```sh
python transformers_run.py ref      # first
python transformers_run.py rope-1   # any name in faults.CONDITIONS
python quant_ref.py fp8             # before the FP8 conditions; same for gptq8
python vllm_run.py eager2           # any name in vllm_run.CONDITIONS
python repeat_test.py
python analyze.py collect           # replaces results/scores.csv.gz; needs every condition
```

The `kernel-old` and `kernel-new` conditions need both libraries. Apply [the patch](kernel/single-rounding.diff) to a vLLM checkout (made against main at `2cff168`), run `kernel/build.sh VLLM_SRC OUT_DIR PYTHON`, and set `ACT_BUILD=OUT_DIR`.

## Limits

- One small model, one GPU, one vLLM version. Most conditions ran once; intervals cover variation between prompts, not between processes.
- Scoring replays fixed tokens, so it says nothing about free generation.
- The planted-bug table is from Transformers, not vLLM.
- FP8 activation rounding is not reproduced in its reference, so FP8 results are descriptive.
- This code is condensed from the scripts that made the results. The condensed runners have not been rerun on a GPU. The figures are those of the write-up, and no plotting code is included.
