"""Rebuild the selection rounds and the final check from the recorded results.

Usage:  python analyze.py
Inputs: results/knockout.csv, results/final.csv, entries.json
Output: printed tables. Standard library only.

A round keeps the best methods by loss, plus some that are still falling fast or sit within the noise margin.
The final check pairs each method with LoRA on eight new seeds.
"""
import csv, json, statistics
from pathlib import Path

HERE = Path(__file__).parent
NOISE = 0.02
T_975_DF7 = 2.364624  # two-sided 95% Student t for 8 seeds


def read(name):
    """{(entry, lr, seed): {step: (loss, accuracy)}}"""
    runs = {}
    with open(HERE / "results" / f"{name}.csv", newline="") as f:
        for r in csv.DictReader(f):
            key = (r["entry"], float(r["lr"]), int(r["seed"]))
            runs.setdefault(key, {})[int(r["step"])] = (float(r["loss"]), float(r["accuracy"]))
    return runs


def best_at(runs, step):
    """{entry: (loss, lr)} at the best learning rate still running at this step."""
    best = {}
    for (entry, lr, seed), curve in runs.items():
        if step in curve and (entry not in best or curve[step][0] < best[entry][0]):
            best[entry] = (curve[step][0], lr)
    return best


def advance(losses, fell, places, improver_places, extra_max=2):
    """Candidates that go on: the lowest losses, then the fastest improvers, then near misses."""
    order = sorted(losses, key=lambda e: (losses[e], e))
    main = places - improver_places
    chosen = order[:main]
    chosen += sorted(order[main:], key=lambda e: (-fell.get(e, 0), losses[e], e))[:improver_places]
    near = [e for e in order if e not in chosen and losses[e] <= losses[order[main - 1]] + NOISE]
    return set(chosen + near[:extra_max])


def rounds(runs, groups):
    """Entries still running after steps 100, 500 and 1,500."""
    survivors, alive = [], {e for e, g in groups.items() if g == "candidate"}
    for step, places, improvers in ((100, 10, 2), (500, 4, 0)):
        best = best_at(runs, step)
        losses = {e: best[e][0] for e in alive if e in best}
        fell = {e: runs[e, best[e][1], 0][50][0] - losses[e] for e in losses} if improvers else {}
        alive = advance(losses, fell, places, improvers)
        survivors.append(alive)
    best = best_at(runs, 1500)
    survivors.append({e for e in sorted(alive, key=lambda e: best[e][0]) if best[e][0] < best["lora"][0]})
    return survivors


def paired(runs, entry, step=1500, column=0):
    """Mean difference from LoRA over seeds with its 95% interval. column: 0 loss, 1 accuracy."""
    by_seed = {(e, s): curve[step][column] for (e, _, s), curve in runs.items() if step in curve}
    seeds = sorted(s for e, s in by_seed if e == entry)
    d = [by_seed[entry, s] - by_seed["lora", s] for s in seeds]
    assert len(d) == 8
    mean, half = statistics.fmean(d), T_975_DF7 * statistics.stdev(d) / len(d) ** 0.5
    return mean, mean - half, mean + half


def main():
    runs, final = read("knockout"), read("final")
    groups = {e: v["group"] for e, v in json.loads((HERE / "entries.json").read_text()).items()}
    print(f"{'entry':20}" + "".join(f"{s:>8}" for s in (100, 500, 1500, 5000)))
    columns = [best_at(runs, s) for s in (100, 500, 1500, 5000)]
    for entry in sorted(groups, key=lambda e: columns[0][e][0]):
        print(f"{entry:20}" + "".join(f"{c[entry][0]:8.3f}" if entry in c else f"{'':8}" for c in columns))
    for step, alive in zip((100, 500, 1500), rounds(runs, groups)):
        print(f"after step {step}: {', '.join(sorted(alive)) or 'none ahead of LoRA'}")
    print("\nagainst LoRA, 8 new seeds, step 1500 (95% interval)")
    for entry in ("shira", "lora_mlp"):
        loss, acc = paired(final, entry), paired(final, entry, column=1)
        print(f"{entry:10} loss {loss[0]:+.4f} ({loss[1]:+.4f} to {loss[2]:+.4f})"
              f"  accuracy {100 * acc[0]:+.1f} points ({100 * acc[1]:+.1f} to {100 * acc[2]:+.1f})")


if __name__ == "__main__":
    main()
