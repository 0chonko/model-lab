# Model Lab

Experiments in language-model adaptation and systems profiling.

## Projects

- **[`adaptation/lfm_lora/`](adaptation/lfm_lora/)** — Catalog segmentation using LoRA with LFM2.
- **[`systems/fused_dispatch/`](systems/fused_dispatch/)** — Timing experiments for MoE dispatch.
- **[`systems/step_profile/`](systems/step_profile/)** — Profiling Qwen execution steps.

## Attention batching

[PR #1](https://github.com/0chonko/model-lab/pull/1) explores batched SDPA and includes scripts for CUDA measurements. Its alternatives require BF16 and `torch.nn.attention.varlen`.

## Setup and tests

Python 3.12 is the reference environment. Install CPU requirements and run the test suite:

```bash
pip install -r requirements-cpu.txt
python -m pytest -q
```

For LFM2 experiments, install `requirements-models.txt`. The LFM2 run downloads model weights; a GPU is beneficial.
