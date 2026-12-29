"""Ratios of each attention method to the exact-length loop or to dense padding.

Usage:  python analyze.py
Inputs: results/variants.csv, results/padding.csv (mean ms per batch, one row per worker and cell)
Output: printed tables. Standard library only.

A ratio is the median over workers of the two methods' times in the same worker.
The interval is a 95% bootstrap over workers. Below 1 means faster than the baseline.
"""
import csv, random
from pathlib import Path
from statistics import median

HERE = Path(__file__).parent


def read(name):
    """{(case, dtype, scope, method): {worker: ms}}"""
    cells = {}
    with open(HERE / "results" / f"{name}.csv", newline="") as f:
        for r in csv.DictReader(f):
            key = (r["case"], r["dtype"], r["scope"], r["method"])
            cells.setdefault(key, {})[int(r["worker"])] = float(r["ms_per_batch"])
    return cells


def ratio(cells, key, method, baseline):
    """(median ratio, low, high) for key = (case, dtype, scope)."""
    a, b = cells[(*key, method)], cells[(*key, baseline)]
    values = [a[w] / b[w] for w in sorted(a.keys() & b.keys())]
    rng = random.Random(8167)
    boot = sorted(median(rng.choices(values, k=len(values))) for _ in range(5000))
    return median(values), boot[125], boot[4874]


def main():
    cells = read("variants")
    for case, dtype, scope in sorted({k[:3] for k in cells if k[1] == "bf16"}):
        print(f"\n{case} {dtype} {scope}")
        for method in sorted(k[3] for k in cells if k[:3] == (case, dtype, scope)):
            r, lo, hi = ratio(cells, (case, dtype, scope), method, "exact")
            print(f"  {method:8} {median(cells[case, dtype, scope, method].values()):8.3f} ms"
                  f"  {r:6.3f} x loop [{lo:.3f}, {hi:.3f}]")
    padding = read("padding")
    results = [ratio(padding, k, "padded", "exact") for k in sorted({k[:3] for k in padding if k[2] == "full"})]
    wins = sum(high < 1 for _, _, high in results)
    print(f"\nearlier sweep, preparation counted: padding clearly beat the loop in {wins} of {len(results)} cases")


if __name__ == "__main__":
    main()
