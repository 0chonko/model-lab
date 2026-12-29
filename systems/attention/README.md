# Attention batching

## Motivation

A server often holds several short prompts next to a long one. Is it faster to pack them into one attention call than to call attention once per request? Here it was not, once building the inputs was counted. [Full write-up](https://blog.0chonko.dev/blog/when-packed-attention-loses-to-a-loop/).

## Setup

Attention only, on random Q, K and V tensors: four heads of width 64, noncausal, no dropout. RTX 3060 Ti (8 GB), PyTorch 2.13.0 with CUDA 13.0. Runs were made on 6 December 2026. 12 fresh processes; ratios are medians of per-process ratios with 95% bootstrap intervals. Every timed method is checked against the exact-length outputs.

## Result

BF16, seven requests of 64 tokens and one of 1,024, milliseconds per batch:

| Method | Preparation counted | Inputs prebuilt |
| --- | ---: | ---: |
| Length buckets | 0.115 | 0.058 |
| Exact-length loop | 0.140 | 0.131 |
| Packed (`varlen_attn`) | 0.241 | 0.092 |
| Compact mask | 0.558 | 0.432 |
| Dense padding | 0.679 | 0.530 |
| FlexAttention | 1.379 | 0.108 |

Packed attention was 0.353 times dense padding [0.316, 0.381] but 1.738 times the loop [1.680, 1.753].

![Packed attention and length buckets relative to the exact-length loop on five BF16 workloads](results.png)

## Files

| File | Content |
| --- | --- |
| [attention_variants.py](attention_variants.py) | The methods |
| [run_variants.py](run_variants.py) | Paired measurements |
| [pad_waste.py](pad_waste.py) | Earlier sweep of dense padding against the loop, and shared checks |
| [analyze.py](analyze.py) | Ratios and intervals from the CSVs |
| [results/](results/) | Mean milliseconds per batch for each process and case |
| [figures/](figures/) | All figures, with an index |

Acceptance thresholds and timing scopes are in [PROTOCOL.md](PROTOCOL.md) and [VARIANTS_PROTOCOL.md](VARIANTS_PROTOCOL.md).

## Reproduce

```sh
python systems/attention/analyze.py            # tables, Python only
python systems/attention/pad_waste.py --check-only
python systems/attention/run_variants.py       # needs a CUDA GPU
```

## Limits

- Attention only, not a Transformer block or a server. Most timings are well under 2 ms.
- One GPU, one session, unlocked clocks.
- The loop starts from the separate tensors it consumes, so it prepares nothing. A server holding packed inputs would pay less of the packing cost.
- The CSVs keep per-process means. Telemetry and the individual timing blocks are not included.
