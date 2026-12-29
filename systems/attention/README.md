# Attention batching

Source-only copy of the attention padding and batching experiments from PMMP's
`Larger-Deliverables/Evidence/attention/`. Run outputs, telemetry, reports,
figures, and cached files are not included.

The scripts compare exact-length PyTorch SDPA with padded and alternative
batching paths. Every timed method is checked against exact-length outputs.
See [the baseline protocol](PROTOCOL.md) and [the alternatives protocol](VARIANTS_PROTOCOL.md)
for workloads, timing scopes, acceptance thresholds, and limitations.

## Figures

The diagrams and plots below are copied from the matching attention article
and its figure assets in the author's `0chonko.github.io` site repository.
Plots use the recorded measurements described in the protocols.

![Dense padding and packed requests for one attention call](figures/variant_layout.svg)

![Measured attention batching alternatives across workloads and timing scopes](figures/variant_results.svg)

![Packed variable-length attention versus the exact-length loop on the severe BF16 workload](figures/comparison-packed-loop.svg)

![Packed variable-length attention versus dense padding on the severe BF16 workload](figures/comparison-packed-dense.svg)

![Length buckets versus the exact-length loop on the severe BF16 workload](figures/comparison-buckets-loop.svg)

![Compact mask versus dense mask on the short FP32 workload](figures/comparison-compact-dense.svg)

## Checks

From this directory:

```sh
python pad_waste.py --check-only
```

This runs the small FP64 correctness oracle on CUDA when available, otherwise
CPU. Full measurements require a CUDA GPU; the alternative runner also
requires CUDA BF16 and PyTorch support for `torch.nn.attention.varlen`.

## Measurements

Run the baseline pilot and then a repeated run:

```sh
python pad_waste.py
python pad_waste.py --pilot runs/<pilot-id>
```

Run the alternatives pilot and repeated run:

```sh
python run_variants.py --output variant_runs
python run_variants.py --output variant_runs --pilot variant_runs/<pilot-id>
```

Outputs are written under ignored run directories. They include environment
and process-boundary GPU telemetry. Review and remove any sensitive fields
before sharing generated output.
