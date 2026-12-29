"""Recompute the write-up's numbers from the recorded scores.

Usage:  python analyze.py                (from results/)
        python analyze.py collect        (rebuild results/scores.csv.gz from your own runs/)
Inputs: results/scores.csv.gz (per prompt: four statistics and a hash of the logprobs), results/repeat.csv
Output: printed tables (numpy only)

Shifts are paired by prompt, in units of 0.001, with 95% bootstrap intervals. Thresholds are set for 1%
false alarms on the first 512 prompts and applied to the other 512.
"""
import csv
import gzip
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np

import detect
import faults

HERE = Path(__file__).parent
RESULTS = HERE / "results"
HARMLESS = ["base", "base-rerun", "seqs1", "seqs64", "shuffle", "groups48", "cache-warm", "chunk64", "eager", "sync"]


def load():
    """{study: {condition: [rows sorted by prompt]}}"""
    out = {}
    with gzip.open(RESULTS / "scores.csv.gz", "rt", newline="") as f:
        for r in csv.DictReader(f):
            out.setdefault(r["study"], {}).setdefault(r["condition"], []).append(r)
    return out


def column(rows, stat):
    return {c: np.array([float(r[stat]) for r in rs]) for c, rs in rows.items()}


def evaluate(rows, stat, benign, half=512):
    """Flag rates and N80 on the test half, with thresholds from the `benign` conditions' first half."""
    v = column(rows, stat)
    return detect.evaluate({c: v[c][:half] for c in benign}, {c: x[half:] for c, x in v.items()}, reps=4000)


def carried_over(data):
    """Transformers thresholds applied to the vLLM settings: (highest false-alarm rate, {planted eps: N80})."""
    worst, n80 = 0.0, {}
    for stat in detect.STATS:
        taus = evaluate(data["transformers"], stat, faults.BENIGN)["tau"]
        rng = np.random.default_rng(0)
        test = {c: x[512:] for c, x in column(data["settings"], stat).items()}
        rate = {c: [] for c in test}
        for n, tau in zip(detect.NS, taus):
            idx = detect.draws(512, n, 4000, rng)
            for c, x in test.items():
                rate[c].append(detect.rate_above(x, idx, tau))
        worst = max(worst, *(max(rate[c]) for c in HARMLESS))
        n80[stat] = {c: detect.n80(rate[c]) for c in data["settings"] if c.startswith("eps-")}
    return worst, n80


def shift(rows, condition, baseline, stat="logprob", half=512):
    """(mean, low, high) of the paired per-prompt difference, x 1000."""
    v = column({c: rows[c] for c in (condition, baseline)}, stat)
    d = (v[condition] - v[baseline])[half:]
    rng = np.random.default_rng(0)
    means = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10_000)]
    return tuple(1e3 * float(x) for x in (d.mean(), np.quantile(means, 0.025), np.quantile(means, 0.975)))


def identical(rows, a, b):
    return sum(x["lp_hash"] == y["lp_hash"] for x, y in zip(rows[a], rows[b], strict=True))


def repeat_test():
    """{(run a, run b): (identical outputs, answers that changed between right and wrong)}"""
    runs = {}
    with open(RESULTS / "repeat.csv", newline="") as f:
        for r in csv.DictReader(f):
            runs.setdefault(r["run"], {})[r["question"]] = (r["tokens_hash"], r["correct"])
    pairs = (("seq-a", "seq-b"), ("batch-a", "batch-b"), ("seq-a", "batch-a"), ("batch-a", "batch-shuffled"))
    return {(a, b): (sum(runs[a][q][0] == runs[b][q][0] for q in runs[a]),
                     sum(runs[a][q][1] != runs[b][q][1] for q in runs[a])) for a, b in pairs}


def collect():
    buf = io.StringIO()
    out = csv.writer(buf, lineterminator="\n")
    out.writerow("study condition prompt exact agree margin logprob lp_hash".split())
    for path in sorted((HERE / "runs").glob("*/*.jsonl")):
        for r in map(json.loads, path.read_text().splitlines()):
            digest = hashlib.sha256(json.dumps(r["lp"]).encode()).hexdigest()[:12]
            out.writerow([path.parent.name, path.stem, r["prompt"],
                          *(repr(r[s]) for s in detect.STATS), digest])
    (RESULTS / "scores.csv.gz").write_bytes(gzip.compress(buf.getvalue().encode(), mtime=0))


def main():
    data = load()
    print("Repeat test (identical of 200, right/wrong changes)")
    for (a, b), (same, flips) in repeat_test().items():
        print(f"  {a} vs {b}: {same}, {flips}")

    print("\nPlanted bugs in Transformers: prompts needed to flag 80% of suites (inf: not with 64)")
    n80 = {s: evaluate(data["transformers"], s, faults.BENIGN)["n80"] for s in detect.STATS}
    for c in faults.FAULTS:
        print(f"  {c:11}" + "".join(f"  {s} {n80[s][c]:>3}" for s in detect.STATS))

    worst, carried = carried_over(data)
    print(f"\nTransformers thresholds on vLLM: highest false-alarm rate over {len(HARMLESS)} harmless settings {worst:.1%}")
    for c in ("eps-1e-05", "eps-0.0001", "eps-0.001"):
        print(f"  {c:11}" + "".join(f"  {s} {carried[s][c]:>3}" for s in detect.STATS))
    print("Thresholds recalibrated on the vLLM harmless settings instead")
    own = {s: evaluate(data["settings"], s, HARMLESS)["n80"] for s in detect.STATS}
    for c in ("eps-1e-05", "eps-0.0001", "eps-0.001"):
        print(f"  {c:11}" + "".join(f"  {s} {own[s][c]:>3}" for s in detect.STATS))

    rows = data["settings"]
    base = column({"base": rows["base"]}, "logprob")["base"][512:].mean()
    print(f"\nBaseline score {1e3 * base:.2f}")
    print("vLLM settings against base: shift, prompts with identical logprobs")
    for c in rows:
        if c == "base":
            continue
        m, lo, hi = shift(rows, c, "base")
        print(f"  {c:12} {m:+.2f} [{lo:.2f}, {hi:.2f}]  {identical(rows, c, 'base')}")
    print(f"  base2 (second process, paths study) identical to base: "
          f"{sum(x['lp_hash'] == y['lp_hash'] for x, y in zip(rows['base'], data['paths']['base2'], strict=True))}")

    rows = data["paths"]
    print("\nvLLM paths against base2: shift, flag rate with 64 prompts, N80")
    q = evaluate(rows, "logprob", ["base2"])
    for c in rows:
        if c == "base2":
            continue
        m, lo, hi = shift(rows, c, "base2")
        print(f"  {c:17} {m:+.2f} [{lo:.2f}, {hi:.2f}]  {q['rate'][c][-1]:.0%}  {q['n80'][c]}")

    print("\nOne BF16 rounding removed, against the matching uncompiled run")
    for c, base in (("nocompile-silu32", "nocompile"), ("kernel-new", "kernel-old"),
                    ("nocompile-norm32", "nocompile"), ("nocompile-both32", "nocompile")):
        m, lo, hi = shift(rows, c, base)
        print(f"  {c:17} {m:+.2f} [{lo:.2f}, {hi:.2f}]")


if __name__ == "__main__":
    collect() if sys.argv[1:] == ["collect"] else main()
