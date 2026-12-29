# Figures

Attention batching on one RTX 3060 Ti, runs from 6 December 2026. Timings are for the attention component only. "Full path" counts input preparation; "prebuilt" does not. Diagrams are illustrations, not measurements.

| Figure | Shows |
| --- | --- |
| [variant_results](variant_results.svg) | Every method against dense padding, all workloads, FP32 and BF16 |
| [variant_comparisons](variant_comparisons.svg) | The four main comparisons, with 95% intervals |
| [variant_worker_spread](variant_worker_spread.svg) | Spread over the 12 processes for two workloads |
| [padding_sweep](padding_sweep.svg) | Earlier sweep: dense padding against the exact-length loop over batch size, length and imbalance |
| [variant_layout](variant_layout.svg), [use_case](use_case.svg) | Diagrams: padded, packed and separate requests |
| [serving_flow](serving_flow.svg), [transformer_integration](transformer_integration.svg) | Diagrams: where attention batching sits in a server and in a decoder block |
| [panels/](panels/) | Single panels: one workload (`sweep-*`), one comparison (`comparison-*`), one spread (`worker-spread-*`), one method (`method-*`), context (`context-*`) |
