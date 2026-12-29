"""Rebuild the attention experiment report and figure from one run directory."""

import argparse
import json
import math
import random
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter


ROOT = Path(__file__).resolve().parent
SCOPES = ("full", "prebuilt")
DTYPES = ("fp32", "bf16")
SCOPE_LABELS = {"full": "Full path", "prebuilt": "Prebuilt inputs"}
FIGURE_STYLE = {"svg.fonttype": "none", "axes.spines.top": False, "axes.spines.right": False}
VISUALIZATION_REFERENCE = (
    "Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026). "
    "Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents. "
    "[arXiv:2609.00065](https://doi.org/10.48550/arXiv.2609.00065) (figure design guidance)."
)


def load_run(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    complete = []
    interrupted = []
    for path in sorted(directory.glob(f"{manifest['batch_id']}-*.json")):
        raw = json.loads(path.read_text())
        if raw["run_id"] != path.stem or raw["environment"]["source_sha256"] != manifest["source_sha256"]:
            raise ValueError(f"{path}: run ID or runner hash does not match")
        if "finished_utc" in raw:
            complete.append(raw)
        else:
            interrupted.append(path.name)
    if not complete:
        raise ValueError("No complete worker runs")
    environment = complete[0]["environment"]
    if any(run["environment"] != environment for run in complete):
        raise ValueError("Worker environments differ")
    return manifest, complete, interrupted


def interval(ratios):
    if len(ratios) < 2:
        return None
    rng = random.Random(8167)
    boot = sorted(median(rng.choices(ratios, k=len(ratios))) for _ in range(5000))
    return boot[125], boot[4874]


def aggregate(manifest, complete):
    measured = {}
    issues = []
    for run in complete:
        for item in run["measurements"]:
            key = item["case"], item["dtype"]
            if item["status"] != "ok":
                issues.append((run["run_id"], *key, item["status"], item["reason"]))
                continue
            pairs = measured.setdefault(key, {})
            if run["repeat"] in pairs:
                raise ValueError(f"Duplicate measurement: {run['run_id']} {key}")
            if not all(check["passed"] for check in item["correctness"].values()):
                raise ValueError(f"Invalid correctness data: {run['run_id']} {key}")
            pairs[run["repeat"]] = item
    rows = []
    for entry in manifest["schedule"]:
        name, dtype = entry["case"], entry["dtype"]
        repeat_ids = set(range(entry["repeats"]))
        pairs = measured.get((name, dtype), {})
        if not pairs.keys() <= repeat_ids:
            raise ValueError(f"Unexpected repeat for {name} {dtype}")
        lengths = entry["lengths"]
        for scope in SCOPES:
            exact = []
            padded = []
            for item in pairs.values():
                block = item["blocks"][scope]
                iterations = block["iterations"]
                if (item["lengths"] != lengths or iterations <= 0 or
                        ("iterations" in entry and iterations != entry["iterations"][scope])):
                    raise ValueError(f"Workload or iterations differ for {name} {dtype}")
                for arm, series in (("exact", exact), ("padded", padded)):
                    values = block["ms"][arm]
                    if len(values) != manifest["blocks_per_arm"] or not all(
                        math.isfinite(value) and value > 0 for value in values
                    ):
                        raise ValueError(f"Invalid block data for {name} {dtype} {scope} {arm}")
                    series.append(sum(values) / len(values) / iterations)
            ratios = [b / a for a, b in zip(exact, padded, strict=True)]
            rows.append({
                "case": name, "dtype": dtype, "scope": scope, "lengths": lengths,
                "n": len(pairs), "expected": entry["repeats"],
                "operators": entry.get("operators") or next(
                    (item["operators"] for item in pairs.values() if "operators" in item), None
                ),
                "exact": median(exact) if exact else None,
                "padded": median(padded) if padded else None,
                "ratio": median(ratios) if ratios else None, "interval": interval(ratios),
                "peak_mib": max((item["memory"]["peak_reserved_bytes"] / 2**20
                                 for item in pairs.values()), default=None),
            })
    return rows, issues


@matplotlib.rc_context({**FIGURE_STYLE, "svg.hashsalt": "attention-padding"})
def figure(rows, path, gpu):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), sharey=True, layout="constrained")
    sweeps = (
        ("Batch size (max length 1,024)", (4, 8, 16, 32),
         lambda value, mix: f"b{value}-l1024-{mix}"),
        ("Max length (batch 8)", (256, 512, 1024, 2048, 4096),
         lambda value, mix: f"b8-l{value}-{mix}"),
        ("Length imbalance (8 × 1,024 max.)", ("even", "mild", "mixed", "severe"),
         lambda value, _: f"b8-l1024-{value}"),
    )
    index = {(r["case"], r["dtype"], r["scope"]): r for r in rows}
    styles = {"full": ("#0072B2", "o"), "prebuilt": ("#D55E00", "s")}
    plotted_counts = set()
    has_gaps = False
    for row_index, dtype in enumerate(DTYPES):
        for column, (title, ticks, name) in enumerate(sweeps):
            ax = axes[row_index, column]
            ax.axhline(1, color="#666666", linewidth=1, linestyle=":", zorder=1)
            ax.grid(axis="y", alpha=0.20)
            for scope_index, (scope, (color, marker)) in enumerate(styles.items()):
                mixes = ("even", "mixed") if column < 2 else ("",)
                for mix_index, mix in enumerate(mixes):
                    values = [index.get((name(value, mix), dtype, scope)) for value in ticks]
                    shift = (scope_index * len(mixes) + mix_index - (len(mixes) - 0.5)) * 0.12
                    xs = [x + shift for x in range(len(ticks))]
                    ratios = []
                    for x, row in zip(xs, values, strict=True):
                        if not row or not row["n"] or row["n"] != row["expected"]:
                            has_gaps = True
                            ratios.append(math.nan)
                            continue
                        plotted_counts.add(row["n"])
                        ratios.append(row["ratio"])
                        if row["interval"]:
                            ax.vlines(x, *row["interval"], color=color, linewidth=1.3, zorder=2)
                    label = SCOPE_LABELS[scope] + (f" · {mix}" if mix else "")
                    ax.plot(xs, ratios, color=color, marker=marker, markersize=4.5,
                            linestyle="--" if mix == "mixed" else "-", label=label, zorder=3)
            ax.set_yscale("log", base=2)
            ax.yaxis.set_major_locator(FixedLocator([0.25, 0.5, 1, 2, 4, 8, 16, 32, 64]))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}×"))
            labels = [f"{value:,}" if isinstance(value, int) else value for value in ticks]
            ax.set_xticks(range(len(ticks)), labels)
            ax.set_title(f"{chr(65 + row_index * 3 + column)}  {title}", loc="left", fontsize=10)
            if column == 0:
                ax.set_ylabel(f"{dtype.upper()} · Padded / exact latency")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False)
    sample_sizes = " or ".join(map(str, sorted(plotted_counts)))
    detail = f" · n = {sample_sizes} paired worker processes per point" if sample_sizes else ""
    subtitle = f"Median paired latency ratio with 95% bootstrap intervals{detail}"
    if has_gaps:
        subtitle += "\nGaps indicate cells without all scheduled pairs."
    title = f"Padded vs. exact-length SDPA on {gpu}"
    fig.suptitle(f"{title}\n{subtitle}\nBelow 1× favors padding · log₂ axis", fontsize=12)
    fig.savefig(path, facecolor="white", metadata={"Date": None, "Title": title, "Description": subtitle})
    plt.close(fig)


def operators(row):
    if not row["operators"]:
        return "—"
    label = {
        "aten::_scaled_dot_product_flash_attention": "Flash",
        "aten::_scaled_dot_product_efficient_attention": "efficient",
        "aten::_scaled_dot_product_attention_math": "math",
        "aten::_scaled_dot_product_cudnn_attention": "cuDNN",
    }
    return " / ".join(
        "+".join(label.get(op, op.removeprefix("aten::_scaled_dot_product")) for op in
                 row["operators"][arm] if op != "aten::_safe_softmax") or "unknown"
        for arm in ("exact", "padded")
    )


def decision(row):
    if not row or row["n"] != row["expected"] or not row["interval"]:
        return "INCONCLUSIVE. The required complete primary comparison is unavailable."
    low, high = row["interval"]
    if high < .90:
        outcome = "REJECTED. Padded batching is practically faster."
    elif low > 1.10:
        outcome = "CONFIRMED. Padded batching is practically slower."
    elif low >= .90 and high <= 1.10:
        outcome = "REJECTED. The interval stays within the ±10% practical margin."
    else:
        outcome = "INCONCLUSIVE. The interval overlaps a practical margin boundary."
    return f"{outcome} The primary padded/exact ratio is {row['ratio']:.3f} ({low:.3f}–{high:.3f})."


def scaling_summary(rows):
    complete = [r for r in rows if r["n"] == r["expected"] and r["interval"]]
    if not complete:
        return []
    summary = [
        "| Dtype | Scope | Range of observed median ratios | Cells with interval below / above parity |",
        "|---|---|---|---:|",
    ]
    for dtype in DTYPES:
        for scope in SCOPES:
            group = [r for r in complete if r["dtype"] == dtype and r["scope"] == scope]
            if not group:
                continue
            low = min(group, key=lambda row: row["ratio"])
            high = max(group, key=lambda row: row["ratio"])
            below = sum(r["interval"][1] < 1 for r in group)
            above = sum(r["interval"][0] > 1 for r in group)
            summary.append(f"| {dtype} | {scope} | {low['ratio']:.3f} ({low['case']}) to "
                           f"{high['ratio']:.3f} ({high['case']}) | {below} / {above} of {len(group)} |")
    return [*summary, "", "The scaling cells are descriptive and their intervals are not "
            "adjusted for multiple comparisons.", ""]


def clear_prebuilt_wins(rows):
    """Find measured cells where the prebuilt win did not extend to the full path."""
    full = {(r["case"], r["dtype"]): r for r in rows if r["scope"] == "full"}
    wins = []
    for row in rows:
        if (row["scope"] != "prebuilt" or row["n"] != row["expected"]
                or not row["interval"] or row["interval"][1] >= 1):
            continue
        matching = full[row["case"], row["dtype"]]
        if (matching["n"] == matching["expected"] and matching["interval"]
                and matching["interval"][1] >= 1):
            wins.append(row)
    if not wins:
        return []
    examples = ", ".join(sorted({row["case"] for row in wins}))
    return [f"**Prebuilt wins without a clear full-path win:** {len(wins)} dtype/workload cells "
            f"({examples}). The timing scopes use different clocks, so their difference is "
            "not a direct measurement of packing cost.", ""]


def telemetry_summary(complete):
    summaries = []
    for field, unit in (("temperature.gpu", "°C"), ("clocks.current.sm", "MHz SM clock")):
        values = [run[phase].get(field, "") for run in complete for phase in ("gpu_start", "gpu_end")]
        samples = [int(value) for value in values if value.isdecimal()]
        if samples:
            summaries.append(f"{min(samples)}–{max(samples)} {unit} ({len(samples)} samples)")
    return ", ".join(summaries) or "No telemetry samples available."


def report(directory, manifest, complete, interrupted, rows, issues, path):
    environment = complete[0]["environment"]
    primary = next((r for r in rows if (r["case"], r["dtype"], r["scope"])
                    == ("original", "fp32", "full")), None)
    all_complete = all(r["n"] == r["expected"] for r in rows)
    status = "DONE" if manifest["kind"] == "main" and all_complete else "RUNNING"
    relative = directory.relative_to(path.parent) if directory.is_relative_to(path.parent) else directory
    last = complete[-1]["run_id"]
    verified = [m for r in complete for m in r["measurements"] if m["status"] == "ok"]
    maximum = max((c["max_tolerance_fraction"] for m in verified for c in m["correctness"].values()),
                  default=0)
    text = [
        "# LAB REPORT: Padded attention versus exact lengths",
        "",
        f"Date: {complete[0]['started_utc'][:10]} UTC · Status: **{status}** · "
        f"Run: `{manifest['batch_id']}` ({manifest['kind']})",
        "",
        "![Three requests with 32, 128, and 512 tokens: three exact-length attention calls "
        "versus one padded and masked batch](use_case.svg)",
        "",
        "## Idea",
        "",
        "Serving systems often have several requests of different lengths ready at once. "
        "PyTorch scaled dot-product attention (SDPA) can process each sequence at its original "
        "length or take one dense batch padded to the longest sequence. A mask keeps added "
        "positions from affecting valid outputs. Batching saves calls, but it can increase "
        "the attention workload, add packing and mask construction, and change which SDPA "
        "backend PyTorch chooses.",
        "",
        "Measure where a padded SDPA batch beats exact-length calls and how preparation changes the "
        "comparison. The primary hypothesis is that padding is practically slower for FP32 "
        "full-path latency at lengths 32/128/512, against the predeclared ±10% margin.",
        "",
        "## Setup",
        "",
        f"{environment['gpu']} · driver {environment['driver']} · PyTorch {environment['torch']} · "
        f"CUDA {environment['cuda']}. Four heads, head width 64, noncausal, dropout zero.",
        "",
        "The control issues one exact-length SDPA call per sequence. The padded arm uses one "
        "dense Boolean mask and one SDPA call. The original 0.182 ms exact / 0.471 ms padded "
        "observation had no repeat-level data and is historical context.",
        "",
        "## Method",
        "",
        "Matched A/B performance benchmark. Full path uses synchronized wall-clock blocks including "
        "packing and valid output views. Prebuilt inputs use CUDA-event blocks around SDPA calls. "
        "Both arms share the same inputs and iteration count per pair. See [protocol](PROTOCOL.md).",
        "",
        "The full path represents requests that arrive as separate tensors. The prebuilt scope "
        "represents a pipeline that already has the batch and mask ready. The batch-size sweep "
        "tests whether fewer calls pay off, the sequence-length sweep tests what happens as "
        "attention work grows, and the imbalance sweep changes the amount of useful work at a "
        "fixed padded shape. Equal-length controls retain the packing and mask without any padded "
        "token positions. Larger stress cases check feasibility. These are component timings, "
        "so they do not measure serving throughput or time to first token.",
        "",
        "## Results",
        "",
        "![Padded-to-exact latency ratios across batch size, maximum length, and imbalance, "
        "shown separately for FP32 and BF16](results.svg)",
        "",
        "Each panel shows the median padded/exact latency ratio within paired worker processes "
        "with 95% bootstrap intervals on a common base-2 log scale. Ratios below 1 favor padding. "
        "Markers are offset horizontally to separate series within each tick. Missing or incomplete "
        "cells leave gaps. The table gives the pair count and values for each workload, including "
        "the original 32/128/512 benchmark.",
        "",
        *scaling_summary(rows),
        *clear_prebuilt_wins(rows),
        "Times are median ms/batch. Throughput is thousands of useful input tokens/s derived from "
        "each arm's median latency. Ratio is the median of paired ratios, with a paired 95% "
        "bootstrap interval. Backend labels are pilot operator dispatch, exact / padded. "
        "Peak MiB is the maximum PyTorch allocator reservation for the shared benchmark fixture.",
        "",
        "| Case | Dtype | Scope | Pairs | Useful cells | Exact ms | Padded ms | Exact ktok/s | "
        "Padded ktok/s | Ratio [95% interval] | Backend | Peak MiB |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---:|",
    ]
    for row in rows:
        lengths = row["lengths"]
        cells = sum(n * n for n in lengths) / (len(lengths) * max(lengths) ** 2)
        cells = f"{cells:.1%}"
        if row["n"]:
            suffix = f" [{row['interval'][0]:.3f}, {row['interval'][1]:.3f}]" if row["interval"] else ""
            values = (f"{row['exact']:.4f} | {row['padded']:.4f} | "
                      f"{sum(lengths) / row['exact']:.1f} | {sum(lengths) / row['padded']:.1f} | "
                      f"{row['ratio']:.3f}{suffix}")
        else:
            values = "— | — | — | — | —"
        peak = f"{row['peak_mib']:.0f}" if row["peak_mib"] is not None else "—"
        text.append(f"| {row['case']} | {row['dtype']} | {row['scope']} | "
                    f"{row['n']}/{row['expected']} | {cells} | {values} | {operators(row)} | {peak} |")
    text += [
        "",
        "## Verification",
        "",
        f"- {len(complete)} complete worker processes. {len(verified)} accepted workload/dtype pairs. "
        f"All accepted pairs passed both output checks. The largest observed error used "
        f"{maximum:.1%} of the declared tolerance.",
        "- Each complete process passed the small FP64 check, including nonzero masked positions.",
        f"- Process-boundary GPU telemetry: {telemetry_summary(complete)}. Clocks were not locked.",
        "- Actual kernel utilization, backend stability across all repeats, and performance on "
        "other GPUs are unverified.",
    ]
    for item in manifest["skipped"]:
        text.append(f"- Pilot {item['status']}: `{item['case']}` `{item['dtype']}` — {item['reason']}.")
    for run, case, dtype, status_name, reason in issues:
        text.append(f"- `{run}` `{case}` `{dtype}` {status_name}: {reason}.")
    for filename in interrupted:
        text.append(f"- Interrupted worker excluded: `{filename}`.")
    if not all_complete:
        text.append("- At least one scheduled timing cell is incomplete. Partial cells are descriptive only.")
    text += [
        "",
        "## Decision",
        "",
        decision(primary) if manifest["kind"] == "main" else
        "INCONCLUSIVE. These are calibration measurements, not the repeated comparison.",
        "",
        "Next experiment: compare the dense Boolean mask with a broadcast key-only mask while "
        "keeping SDPA dispatch fixed and checking valid output equivalence. The compact mask "
        "needs one entry per key rather than one per query/key pair. Since the caller discards "
        "padded query outputs, this could reduce preparation work without changing valid outputs. "
        "See [progress](PROGRESS.md)."
        if status == "DONE" else "Next decision: finish the repeated sweep before attributing the gap.",
        "",
        "## Appendix",
        "",
        f"- [Run manifest]({relative}/manifest.json) and [example raw worker]({relative}/{last}.json).",
        f"- Runner SHA-256: `{manifest['source_sha256']}`.",
        f"- Pilot ID: `{manifest['pilot_id'] or manifest['batch_id']}`.",
        f"- Regenerate: `python3 summarize.py {relative}`.",
        f"- {VISUALIZATION_REFERENCE}",
        "",
    ]
    path.write_text("\n".join(text))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    directory = args.run_directory.resolve()
    manifest, complete, interrupted = load_run(directory)
    rows, issues = aggregate(manifest, complete)
    args.output.mkdir(parents=True, exist_ok=True)
    figure(rows, args.output / "results.svg", complete[0]["environment"]["gpu"])
    report(directory, manifest, complete, interrupted, rows, issues, args.output.resolve() / "pad_waste.md")


if __name__ == "__main__":
    main()
