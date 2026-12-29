# Figures

Qwen2.5-0.5B-Instruct in BF16 with one 256-token sequence per step.

| Figure | Shows |
| --- | --- |
| [transformer-training-profile](transformer-training-profile.svg) | Memory by phase over four steps |
| [timeline](timeline.png) | The profiler's original stacked memory plot |
| [transformer-memory-estimate](transformer-memory-estimate.svg) | Measured peak against two estimates, neither of which counts activations |
| [transformer-operator-metrics](transformer-operator-metrics.svg) | Top eight operators by CUDA time, single-step capture |
| [transformer-gpu-activity](transformer-gpu-activity.png) | Kernels, copies and memory sets within one step |
