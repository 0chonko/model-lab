# Model Lab

Recorded experiments in OCR catalog segmentation, parameter-efficient fine-tuning and GPU performance. The reports include measurement setups, results, and limitations.

| Experiment | What was measured | Data |
| --- | --- | --- |
| [OCR catalog segmentation with LoRA](adaptation/lfm_lora/) | Checkpoint scores on 93 clean catalog rows and exact span reproduction on two long-page evaluation sets | [Checkpoint scores](adaptation/lfm_lora/clean_checkpoint_scores.csv) |
| [PEFT methods against a tuned LoRA](adaptation/peft_knockout/) | Held-out loss for 21 adapter methods and LoRA on Qwen3-0.6B, with an 8-seed final check | [Selection rounds](adaptation/peft_knockout/results/knockout.csv), [Final check](adaptation/peft_knockout/results/final.csv) |
| [Fused MoE dispatch](systems/fused_dispatch/) | CUDA-event timings for PyTorch gather and four CUDA variants across four input shapes on an RTX 3060 Ti | [Dispatch timings](systems/fused_dispatch/timings.csv) |
| [Qwen training-step profiling](systems/step_profile/) | Operator costs and sampled GPU memory across forward, backward, and AdamW phases | [Operator profile](systems/step_profile/qwen_operator_profile.csv), [Memory timeline](systems/step_profile/qwen_memory_timeline.csv) |
| [Attention batching](systems/attention/) | Correctness-gated comparisons of exact-length, padded, compact-mask, bucketed, packed-varlen, and FlexAttention paths | [Variant timings](systems/attention/results/variants.csv), [Padding timings](systems/attention/results/padding.csv) |
| [vLLM logprobs](systems/vllm_logprobs/) | Planted bugs in Transformers, and how far vLLM logprobs move across settings and execution paths on Qwen3-0.6B | [Per-prompt scores](systems/vllm_logprobs/results/scores.csv.gz), [Repeat test](systems/vllm_logprobs/results/repeat.csv) |

## Run the local checks

The catalog and profiling reports also include small runnable examples. Python 3.12 is the reference environment. From the repository root, install the test dependencies and run the CPU suite.

```sh
python -m pip install -r requirements-cpu.txt
python -m pytest -q
```

The synthetic LFM2 adapter run also needs the model dependencies in `requirements-models.txt`. It downloads model weights on first use and benefits from a GPU.
