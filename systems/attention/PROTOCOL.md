# Attention padding benchmark protocol

## Background

Attention lets each token combine information from other tokens in its
sequence. PyTorch's scaled dot-product attention (SDPA) takes query, key,
and value tensors. Serving systems often have requests of different lengths
ready at the same time. To call SDPA on one dense batch, this implementation
pads every sequence to the longest one and masks the added positions so
they don't affect valid tokens. The alternative runs one SDPA call per
sequence at its original length.

The padded path trades fewer calls for a potentially larger attention
workload, plus the cost of copying inputs and building the mask. For
lengths 32, 128, and 512, only about 36% of the padded attention cells
correspond to valid token pairs. That describes the shape, not how much
work the GPU actually executes. PyTorch can also select a different SDPA
backend when a mask is present. Timing both paths helps decide when dense
batching is worthwhile for this workload on this GPU.

The benchmark implements both paths using stock PyTorch. The full path
models a caller that receives separate tensors for each request and must
prepare the batch on demand. The prebuilt path answers whether batching
helps when that preparation has already happened, as it might in a pipeline
that produces batched tensors upstream. Neither scope includes a model
forward pass, a request queue, or time to first token.

## Question and decision

When is one padded PyTorch SDPA call faster than a call per exact-length
sequence? Does including request preparation change the result? Use a
matched, repeated A/B performance benchmark. The historical single-shape
result (0.182 ms exact vs. 0.471 ms padded) included packing on the padded
side. It had no equivalent-output check or repeat-level data.

The primary comparison is FP32 full-path latency at `[32, 128, 512]`.
The hypothesis is that padded batching is practically slower at this shape.
Call the result practically faster or slower only if its paired 95% interval
lies entirely below 0.90 or above 1.10 for padded / exact latency. If it lies
entirely between those bounds, report it as within the practical margin.
Otherwise call it inconclusive against that margin. Ten percent is the
preselected minimum difference worth using to prioritize a follow-up on
this machine. The other cells are exploratory scaling evidence. A valid
run need not show a speedup.

## Matched workloads

Use the same CUDA tensors within each pair: four heads, head width 64,
noncausal attention, no dropout. Run FP32 and BF16 separately. Use the
PyTorch default SDPA dispatch policy. The padded arm builds the original
dense Boolean query/key mask, including on equal-length controls. The exact
arm requires no mask. The comparison includes any difference in dispatch.

| Sweep | Varied axis | Fixed inputs |
|---|---|---|
| Batch | 4, 8, 16, 32 sequences | Max length 1,024 |
| Length | 256, 512, 1,024, 2,048, 4,096 | Batch 8 |
| Imbalance | Equal, mild, mixed, severe | Batch 8, max length 1,024 |
| Stress | Batch 16 at length 2,048 and batch 4 at length 4,096 | Report separately from fixed-axis curves |

The batch sweep tests whether one padded call becomes more attractive as
the exact path issues more calls. The length sweep increases the work per
sequence at fixed batch size. The imbalance sweep changes how much of the
padded shape is useful without changing that shape. Equal-length controls
retain the mask and packing path so they show the comparison without wasted
token positions. The stress cases check whether the comparison remains
feasible at larger shapes and record the allocator peak.

Batch, length, and stress cases use an equal-length control and an uneven
mix repeating `[¼, ½, 1, 1] × Lmax`. Mild uses four lengths of 768 and
four of 1,024. Severe uses seven lengths of 64 and one of 1,024. Reuse
shared cells across plots. Report useful tokens per second and the ratio
`sum(length²) / (batch × max(length)²)`, a property of the input shape.

## Execution and gates

1. Check both arms against explicit small FP64 attention, with nonzero
   masked positions in the padded case. For each timed case and process,
   check every valid output of both padded paths against exact SDPA, with
   `(rtol, atol)` of `(1e-4, 2e-5)` for FP32 and `(2e-2, 1.6e-2)` for BF16.
   Record maximum absolute error, maximum sequence-mean absolute error and
   maximum fraction of allowed tolerance. Reject nonfinite or mismatching
   outputs before recording timings.
2. Pilot all cases. Sample SDPA operator dispatch outside timing. If a
   case is unsupported, fails correctness, exhausts memory, or requires
   more than 75% of starting free VRAM in new PyTorch allocator
   reservations, omit it from the main schedule and record the reason.
   The allocator check is not a continuous whole-device memory reading.
3. Use a paired block size calibrated to approximately 250 ms for the
   slower arm in each case and scope, and freeze that size. The full path
   uses host wall time with CUDA synchronization at block boundaries. It
   includes packing, mask construction, SDPA and valid output views.
   The prebuilt path uses CUDA events around SDPA calls on prebuilt
   inputs. It still includes work performed internally by SDPA and
   stream gaps between calls. Both exclude RNG, transfers and logging.
   Prebuilt buffers are kept resident while measuring the full path, so
   the allocator high-water mark describes the benchmark fixture rather
   than the standalone memory requirement of either arm.
4. Measure two blocks per arm after five warmups. Each repeat starts a
   fresh Python process, which runs the eligible cells in shuffled order.
   Within a cell, balance arm order and rotate timing-scope order across
   processes. Cycle three fixed seeds identically across arms. Run 12
   pairs normally, and 24 for the primary cell and the largest eligible
   cell per dtype (by dense cell count, then useful tokens). Preserve run
   IDs, all block durations, correctness checks, allocator measurements,
   software versions, source hash, and GPU telemetry at process boundaries.
5. Average blocks within an arm and pair. Summarize with per-arm medians
   and the median of per-process padded/exact ratios. Use a deterministic
   percentile bootstrap of whole pairs for 95% intervals. Treat scaling
   curves as descriptive and show both timings and useful tokens per second.
   Expose incomplete cells without assigning them a timing decision.
   Operator dispatch is a pilot observation. Clocks are sampled, not locked.

## Commands

From this directory:

```sh
python3 pad_waste.py --check-only
python3 pad_waste.py
python3 pad_waste.py --pilot runs/<pilot-id>
python3 analyze.py  # reads results/*.csv
```

`--case original` (repeatable) restricts both commands for a smoke run.
PyTorch with CUDA is required for measurement. Matplotlib is required for
the SVG. The Markdown and SVG are generated from saved measurements only.
