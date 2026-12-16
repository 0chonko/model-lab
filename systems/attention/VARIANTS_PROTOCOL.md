# Alternatives to dense attention padding

## Decision

Can one attention call beat both the exact-length loop and the dense padded
batch after building its inputs? The primary comparison is BF16 packed
variable-length attention on eight severely uneven requests (`64 × 7, 1024`).
Advance it if the full-path upper 95% paired ratio is below 0.90 against each
baseline. For the compact mask, keep the previous short equal-length criterion:
full-path upper 95% ratio below 0.90 against the dense mask, with the same
observed SDPA backend. The other comparisons are exploratory.

## Matched A/B performance benchmark

- **Implementations:** `attention_variants.py`. Dense and compact masks
  have identical packing, differing only in mask shape. Power-of-two
  length buckets preserve request order and use unmasked SDPA where a
  bucket needs no padding. PyTorch `varlen_attn` uses one Q/K/V buffer per
  tensor plus sequence offsets. FlexAttention uses a compiled same-document
  block mask over packed tokens. No third-party FlashAttention package is
  installed or measured.
- **Runner:** `run_variants.py`. Five workloads reused from the padding
  study: original, short equal, 1,024-token mixed, 1,024-token severe, and
  2,048-token mixed. Four heads, width 64, noncausal, zero dropout. FP32
  includes exact, dense, compact, and buckets. Native varlen rejected FP32
  on the local backend. Flex is scoped to BF16 for the primary comparison.
- **Correctness gate:** Match valid outputs of both paths to exact SDPA
  with the baseline tolerances. Pilot also changes the first request's
  values and checks that every other request's output stays unchanged.
- **Full path:** Wall-clock blocks bracketed by CUDA synchronization.
  Includes preparation, device offset/mask creation, attention and output
  views. **Prebuilt inputs:** CUDA events around attention with all input
  tensors and metadata prepared. Flex compilation is warmed up and
  excluded from both steady-state timings. Its first preparation and
  attention call are saved separately in the pilot. Those observations
  may include compiler cache hits and aren't cold-compilation estimates.
- **Repeats:** One pilot to check paths, sample operator dispatch and
  calibrate each arm's block to roughly 60 ms. Then 12 fresh worker
  processes per case, three fixed seeds, two blocks per arm/scope,
  staggered method and scope order, and shuffled case order. Each arm's
  call count is fixed from the pilot, and can differ from other arms to
  keep block durations comparable. Pair normalized ms/call within the
  same worker. Report median latency and median paired ratio with a
  deterministic 95% bootstrap interval. Clock and temperature snapshots
  provide context without guaranteeing controlled clocks.
- **Scope:** Component microbenchmark on this GPU. Bucketing does not
  include serving queue delay. Backend samples are pilot operator traces.
  The external FlashAttention package, other GPUs, and full model or
  service latency are unverified.

```sh
python3 run_variants.py
python3 run_variants.py --pilot variant_runs/<pilot-id>
python3 report_variants.py variant_runs/<main-id>
```
