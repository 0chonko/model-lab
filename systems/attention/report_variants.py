"""Rebuild the attention-variants report and figures from raw CUDA runs."""

import argparse
import json
import math
import os
from pathlib import Path
from statistics import median

from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator

from summarize import FIGURE_STYLE, SCOPE_LABELS, VISUALIZATION_REFERENCE
from summarize import interval, plt, matplotlib, telemetry_summary


ROOT = Path(__file__).resolve().parent
SCOPES = ("full", "prebuilt")
DTYPES = ("fp32", "bf16")
LABELS = {
    "exact": "Exact loop", "dense": "Dense mask", "compact": "Compact mask",
    "buckets": "Length buckets", "varlen": "Packed varlen", "flex": "FlexAttention",
}
CASES = {
    "original": "32/128/512", "b8-l256-even": "8×256 even",
    "b8-l1024-mixed": "8×1,024 mixed", "b8-l1024-severe": "8×1,024 severe",
    "b8-l2048-mixed": "8×2,048 mixed",
}
SEVERE_BF16 = ("b8-l1024-severe", "bf16")
SHORT_FP32 = ("b8-l256-even", "fp32")
SCOPE_STYLES = {"full": ("#0072B2", "", -0.18), "prebuilt": ("#D55E00", "///", 0.18)}


def read_run(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    complete = []
    incomplete = []
    for path in sorted(directory.glob(f"{manifest['batch_id']}-*.json")):
        run = json.loads(path.read_text())
        if run["run_id"] != path.stem or run["environment"]["source_sha256"] != (
            manifest["source_sha256"]["pad_waste.py"]
        ):
            raise ValueError(f"{path}: run ID or shared-runner hash differs")
        if "finished_utc" in run:
            complete.append(run)
        else:
            incomplete.append(path.name)
    if not complete or any(r["environment"] != complete[0]["environment"] for r in complete):
        raise ValueError("No complete workers, or worker environments differ")
    repeats = [run["repeat"] for run in complete]
    if len(set(repeats)) != len(repeats) or not set(repeats) <= set(range(manifest["repeats"])):
        raise ValueError("Duplicate or unexpected repeat indices")
    return manifest, complete, incomplete


def aggregate(manifest, runs):
    timings = {}
    seen = set()
    errors = []
    schedule = {(e["case"], e["dtype"]): e for e in manifest["schedule"]}
    for run in runs:
        for item in run["measurements"]:
            cell = item["case"], item["dtype"]
            entry = schedule[cell]
            key = run["repeat"], *cell
            if key in seen or item["lengths"] != entry["lengths"] or set(item["methods"]) != set(entry["methods"]):
                raise ValueError(f"{run['run_id']}: unexpected or duplicate cell {cell}")
            seen.add(key)
            for name, result in item["methods"].items():
                if result["status"] != "ok":
                    errors.append((run["run_id"], *cell, name, result["status"], result["reason"]))
                    continue
                if not all(check["passed"] for check in result["correctness"].values()):
                    raise ValueError(f"{run['run_id']}: accepted method failed correctness")
                for scope in SCOPES:
                    timing = result["timing"][scope]
                    blocks, iterations = timing["block_ms"], timing["iterations"]
                    if (iterations <= 0 or len(blocks) != manifest["blocks"] or
                            not all(math.isfinite(value) and value > 0 for value in blocks) or
                            ("iterations" in entry and iterations != entry["iterations"][name][scope])):
                        raise ValueError(f"{run['run_id']}: invalid timing block")
                    timings.setdefault((*cell, scope, name), {})[run["repeat"]] = (
                        sum(blocks) / len(blocks) / iterations
                    )
    return timings, errors


def ratio(row, baseline):
    values = [row[repeat] / baseline[repeat] for repeat in sorted(row.keys() & baseline.keys())]
    return (len(values), median(values), interval(values)) if values else (0, None, None)


def by_key(timings, case, dtype, scope, method):
    return timings.get((case, dtype, scope, method), {})


def fastest_method(timings, entry, scope, expected):
    eligible = {}
    for method in entry["methods"]:
        values = by_key(timings, entry["case"], entry["dtype"], scope, method)
        if len(values) == expected:
            eligible[method] = median(values.values())
    return min(eligible.items(), key=lambda item: item[1], default=(None, None))


def winners(timings, manifest):
    lines = ["| Workload | Dtype | Lowest full-path median | Lowest prebuilt median |",
             "|---|---|---|---|"]
    for entry in manifest["schedule"]:
        case, dtype = entry["case"], entry["dtype"]
        row = []
        for scope in SCOPES:
            method, duration = fastest_method(timings, entry, scope, manifest["repeats"])
            row.append(f"{LABELS[method]} ({duration:.4f} ms)" if method else "—")
        lines.append(f"| {CASES[case]} | {dtype} | {row[0]} | {row[1]} |")
    return lines


def ratio_bar(axis, y, center, bounds, color, hatch, complete):
    fill = color if complete and not hatch else "white"
    axis.barh(y, center - 1, left=1, height=0.28, color=fill, edgecolor=color,
              hatch=hatch, linewidth=0.8, linestyle="-" if complete else "--", zorder=2)
    if bounds:
        low, high = bounds
        axis.hlines(y, low, high, color="#222222", linewidth=1, zorder=3)
        axis.vlines((low, high), y - 0.10, y + 0.10, color="#222222", linewidth=1, zorder=3)


@matplotlib.rc_context({**FIGURE_STYLE, "svg.hashsalt": "attention-variants"})
def plot_results(timings, manifest, gpu, path):
    cases = list(dict.fromkeys(entry["case"] for entry in manifest["schedule"]))
    scheduled = {(entry["case"], entry["dtype"]): entry for entry in manifest["schedule"]}
    fastest = {
        (*cell, scope): fastest_method(timings, entry, scope, manifest["repeats"])
        for cell, entry in scheduled.items() for scope in SCOPES
    }
    dense_wins = any(method == "dense" for method, _ in fastest.values())
    methods = [method for method in LABELS if dense_wins or method != "dense"]
    fig = plt.figure(figsize=(9.5, 1.65 + 2.45 * len(cases)), layout="constrained")
    grid = fig.add_gridspec(2, 1, height_ratios=(0.45, 2.45 * len(cases)))
    legend_axis = fig.add_subplot(grid[0])
    legend_axis.axis("off")
    axes = grid[1].subgridspec(len(cases), len(DTYPES)).subplots(sharex=True, sharey=True, squeeze=False)
    axes[0, 0].set_xscale("log", base=2)
    axes[0, 0].xaxis.set_major_locator(FixedLocator([0.125, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64]))
    axes[0, 0].xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}×"))
    axes[0, 0].set_yticks(range(len(methods)), [LABELS[method] for method in methods])
    axes[0, 0].set_ylim(len(methods) - 0.5, -0.5)
    has_missing = False
    has_partial = False
    for row, case in enumerate(cases):
        for column, dtype in enumerate(DTYPES):
            axis = axes[row, column]
            axis.axvline(1, color="#555555", linewidth=1.2, linestyle="--", zorder=1)
            axis.grid(axis="x", alpha=0.20)
            axis.tick_params(axis="x", labelbottom=True)
            axis.tick_params(axis="y", length=0)
            axis.set_title(f"{CASES[case]} · {dtype.upper()}", loc="left", fontweight="bold")
            for y, method in enumerate(methods):
                if method not in scheduled.get((case, dtype), {}).get("methods", ()):
                    axis.text(0.03, y, "Not scheduled", transform=axis.get_yaxis_transform(),
                              va="center", color="#595959", fontsize=9)
                    continue
                for scope, (color, hatch, offset) in SCOPE_STYLES.items():
                    n, center, bounds = ratio(by_key(timings, case, dtype, scope, method),
                                              by_key(timings, case, dtype, scope, "dense"))
                    if not n:
                        has_missing = True
                        axis.plot(0.03, y + offset, marker="x", color=color,
                                  transform=axis.get_yaxis_transform())
                        continue
                    complete = n == manifest["repeats"]
                    has_partial |= not complete
                    ratio_bar(axis, y + offset, center, bounds, color, hatch, complete)
                    best_method, best_ms = fastest[case, dtype, scope]
                    if method == best_method:
                        right = max(1, center, bounds[1] if bounds else center)
                        axis.annotate(f"Fastest · {best_ms:.4f} ms/batch", (right, y + offset),
                                      xytext=(5, 0), textcoords="offset points", va="center",
                                      fontsize=8, fontweight="bold", color="#222222")
    handles = [
        Patch(facecolor="white" if hatch else color, edgecolor=color, hatch=hatch,
              label=SCOPE_LABELS[scope])
        for scope, (color, hatch, _) in SCOPE_STYLES.items()
    ]
    handles.append(plt.Line2D([], [], color="#555555", linestyle="--", label="Dense padding (1×)"))
    legend_axis.legend(handles=handles, loc="center", ncols=3, frameon=False)
    notes = []
    if has_missing:
        notes.append("× at left: no valid pair")
    if has_partial:
        notes.append("Dashed bar outlines: fewer pairs than scheduled")
    title = f"Attention batching alternatives on {gpu}"
    subtitle = (f"Bar ends show median paired ratios; whiskers show 95% bootstrap intervals "
                f"· {manifest['repeats']} workers per complete estimate")
    if notes:
        subtitle += "\n" + " · ".join(notes)
    fig.suptitle(f"{title}\n{subtitle}", fontsize=12)
    fig.supxlabel("Method / dense padded latency (log₂ scale) · Bars extend left for faster, right for slower",
                  fontsize=11)
    fig.savefig(path, facecolor="white", metadata={"Date": None, "Title": title, "Description": subtitle})
    plt.close(fig)


@matplotlib.rc_context({**FIGURE_STYLE, "svg.hashsalt": "attention-comparisons"})
def plot_comparisons(timings, expected, path):
    comparisons = (
        (SEVERE_BF16, "varlen", "exact", "Severe BF16"),
        (SEVERE_BF16, "varlen", "dense", "Severe BF16"),
        (SEVERE_BF16, "buckets", "exact", "Severe BF16"),
        (SHORT_FP32, "compact", "dense", "Short FP32"),
    )
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 6), sharex=True, layout="constrained")
    labels = [f"{workload} · {LABELS[method]} / {LABELS[baseline]}"
              for _, method, baseline, workload in comparisons]
    for axis, scope in zip(axes, SCOPES, strict=True):
        color, hatch, _ = SCOPE_STYLES[scope]
        axis.set_title(SCOPE_LABELS[scope], loc="left", fontweight="bold")
        axis.set_yticks(range(len(labels)), labels)
        axis.set_ylim(len(labels) - 0.5, -0.5)
        axis.tick_params(axis="x", labelbottom=True)
        axis.tick_params(axis="y", length=0)
        axis.axvline(1, color="#555555", linestyle="--", linewidth=1.2, zorder=1)
        axis.grid(axis="x", alpha=0.20)
        for y, (cell, method, baseline, _) in enumerate(comparisons):
            n, center, bounds = ratio(by_key(timings, *cell, scope, method),
                                      by_key(timings, *cell, scope, baseline))
            label = "No paired measurements"
            if n:
                ratio_bar(axis, y, center, bounds, color, hatch, n == expected)
                label = f"{center:.3f}×"
                if bounds:
                    label += f" [{bounds[0]:.3f}, {bounds[1]:.3f}]"
                label += f" · n={n}"
            axis.text(1.02, y, label, transform=axis.get_yaxis_transform(), va="center", fontsize=9)
    axes[-1].xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}×"))
    fig.suptitle("Key comparisons against exact-length and dense attention\n"
                 "Median paired ratios [95% bootstrap interval] · n = paired workers", fontsize=12)
    fig.supxlabel("Method / named baseline latency · Left of 1× is faster", fontsize=11)
    fig.savefig(path, facecolor="white", metadata={"Date": None, "Title": "Key attention comparisons"})
    plt.close(fig)


@matplotlib.rc_context({**FIGURE_STYLE, "svg.hashsalt": "attention-worker-spread"})
def plot_worker_spread(timings, manifest, path):
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 5.7), sharex=True, layout="constrained")
    scheduled = {(entry["case"], entry["dtype"]): entry["methods"] for entry in manifest["schedule"]}
    expected = manifest["repeats"]
    for axis, (case, dtype) in zip(axes, (SEVERE_BF16, SHORT_FP32), strict=True):
        samples = []
        positions = []
        labels = []
        for y, (method, name) in enumerate(LABELS.items()):
            values = list(by_key(timings, case, dtype, "full", method).values())
            labels.append(f"{name} · {len(values)}/{expected}" if values else name)
            if values:
                samples.append(values)
                positions.append(y)
            else:
                note = "No measurements" if method in scheduled.get((case, dtype), ()) else "Not scheduled"
                axis.text(0.03, y, note, transform=axis.get_yaxis_transform(),
                          va="center", color="#595959", fontsize=9)
        if samples:
            axis.boxplot(samples, positions=positions, orientation="horizontal", widths=0.5,
                         whis=(0, 100), manage_ticks=False, patch_artist=True,
                         boxprops={"facecolor": "#DCEAF3", "edgecolor": "#0072B2"},
                         medianprops={"color": "#1B3B50", "linewidth": 1.8})
        axis.set_yticks(range(len(labels)), labels)
        axis.set_ylim(len(labels) - 0.5, -0.5)
        axis.set_title(f"{CASES[case]} · {dtype.upper()}", loc="left", fontweight="bold")
        axis.tick_params(axis="x", labelbottom=True)
        axis.tick_params(axis="y", length=0)
        axis.grid(axis="x", alpha=0.20)
    axes[-1].set_xscale("log")
    axes[-1].xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    axes[-1].xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    fig.suptitle("Full-path latency across worker processes\n"
                 "Box: middle 50% · inner line: median · whiskers: observed minimum and maximum",
                 fontsize=12)
    fig.supxlabel("Milliseconds per batch (log₁₀ scale) · Counts are observed / scheduled workers", fontsize=11)
    fig.savefig(path, facecolor="white", metadata={"Date": None, "Title": "Worker latency spread"})
    plt.close(fig)


@matplotlib.rc_context({**FIGURE_STYLE, "svg.hashsalt": "attention-layout"})
def plot_layout(path):
    fig, ax = plt.subplots(figsize=(10.5, 3.8), layout="constrained")
    ax.set_xlim(-315, 720)
    ax.set_ylim(-0.2, 4.7)
    ax.axis("off")
    colors = ("#2b6495", "#237f6f", "#895694")
    lengths = (32, 128, 512)
    title = "One attention call: dense padding vs. packed requests"
    ax.set_title(title, loc="left", fontsize=14, pad=12)
    for index, (length, color) in enumerate(zip(lengths, colors, strict=True)):
        y = 4 - index
        if length < 512:
            ax.barh(y, 512 - length, left=length, height=0.5,
                    color="#eef2f6", edgecolor="#697787", hatch="//")
        ax.barh(y, length, height=0.5, color=color, edgecolor="#253647", linewidth=0.6)
        ax.text(-15, y, f"{chr(65 + index)} · {length} tokens", ha="right", va="center")
    ax.text(-300, 3.5, "Dense batch\n3 rows × 512", weight="bold", va="center")
    ax.text(530, 3.5, "Hatched positions\nare masked padding", va="center")
    ax.text(-300, 0.7, "Packed buffer\n672 tokens", weight="bold", va="center")
    offset = 0
    for name, length, color in zip("ABC", lengths, colors, strict=True):
        ax.barh(0.7, length, left=offset, height=0.5, color=color, edgecolor="white", linewidth=0.7)
        ax.text(offset + length / 2, 0.7, name, ha="center", va="center", color="white", weight="bold")
        ax.plot([offset, offset], [0.34, 0.45], color="#253647", linewidth=0.8)
        ax.text(offset, 0.18, str(offset), ha="center", va="top", fontsize=9)
        offset += length
    ax.plot([offset, offset], [0.34, 0.45], color="#253647", linewidth=0.8)
    ax.text(offset, 0.18, str(offset), ha="center", va="top", fontsize=9)
    ax.text(-30, 0.18, "Token offsets:", ha="right", va="top", fontsize=9)
    fig.savefig(path, facecolor="white", metadata={"Date": None, "Title": title})
    plt.close(fig)


def decision(timings, manifest):
    expected = manifest["repeats"]
    primary = (*SEVERE_BF16, "full")
    compact = (*SHORT_FP32, "full")
    lines = []
    statuses = []
    for target, key, comparisons in (("Packed BF16 on the severe batch", primary, ("exact", "dense")),
                                      ("Compact FP32 on the short batch", compact, ("dense",))):
        selected = "varlen" if key == primary else "compact"
        row = by_key(timings, *key, selected)
        ratios = [(method, *ratio(row, by_key(timings, *key, method))) for method in comparisons]
        matched_backend = True
        if selected == "compact":
            entry = next(item for item in manifest["schedule"] if (item["case"], item["dtype"]) == key[:2])
            operators = entry.get("operators", {})
            matched_backend = bool(operators.get("compact")) and operators.get("compact") == operators.get("dense")
        if manifest["kind"] != "main" or any(n != expected or not bounds for _, n, _, bounds in ratios):
            status = "INCONCLUSIVE"
        elif not matched_backend:
            status = "INCONCLUSIVE"
        elif all(bounds[1] < .90 for _, _, _, bounds in ratios):
            status = "CONFIRMED"
        else:
            status = "REJECTED" if any(bounds[0] >= .90 for _, _, _, bounds in ratios) else "INCONCLUSIVE"
        details = "; ".join(f"{center:.3f}× vs. {method} [{bounds[0]:.3f}, {bounds[1]:.3f}]"
                            for method, _, center, bounds in ratios if bounds)
        if selected == "compact" and not matched_backend:
            details += ". Matched operator dispatch was not established"
        lines.append(f"- **{target}: {status}.** {details or 'Complete paired evidence unavailable'}.")
        statuses.append(status)
    if manifest["kind"] == "main":
        prebuilt = (*primary[:2], "prebuilt")
        n, center, bounds = ratio(by_key(timings, *prebuilt, "varlen"),
                                   by_key(timings, *prebuilt, "exact"))
        if n == expected and bounds:
            lines.append(f"- With inputs prebuilt, packed BF16 ran at {center:.3f}× the exact-loop "
                         f"latency [{bounds[0]:.3f}, {bounds[1]:.3f}] on the severe batch. "
                         "The full path reversed that result. The two scopes use different "
                         "clocks, so this does not isolate a component-level packing cost.")
    if statuses[0] == "CONFIRMED":
        lines.append("- **Next experiment:** Feed prepacked tensors from an upstream batching stage and "
                     "measure request-to-output latency with arrival traces and queue time included.")
    elif statuses[1] == "CONFIRMED":
        lines.append("- **Next experiment:** Validate compact-mask latency on a length sweep and check "
                     "that its SDPA backend remains matched.")
    elif manifest["kind"] == "main":
        bucket = by_key(timings, *primary, "buckets")
        n, center, bounds = ratio(bucket, by_key(timings, *primary, "exact"))
        if n == expected and bounds and bounds[1] < .90:
            lines.append(f"- **Next experiment:** Length buckets reached {center:.3f}× the exact-loop "
                         f"latency [{bounds[0]:.3f}, {bounds[1]:.3f}] on the severe BF16 batch. "
                         "Replay the same mixed-length arrivals with "
                         "and without bucketing. Advance bucketing only if p95 request-to-output "
                         "latency falls by at least 10% at the same offered load, including queue wait.")
        else:
            lines.append("- **Next experiment:** Hold BF16 kernel dispatch fixed and isolate token packing "
                         "and offset preparation before tuning the slower path.")
    return lines


def report(directory, manifest, runs, incomplete, timings, errors, output):
    environment = runs[0]["environment"]
    relative = os.path.relpath(directory, output)
    expect = manifest["repeats"]
    complete = all(len(by_key(timings, entry["case"], entry["dtype"], scope, method)) == expect
                   for entry in manifest["schedule"] for method in entry["methods"] for scope in SCOPES)
    status = "DONE" if manifest["kind"] == "main" and complete else "RUNNING"
    text = [
        "# LAB REPORT: Attention batching without dense padding", "",
        f"Date: {runs[0]['started_utc'][:10]} UTC · Status: **{status}** · Run: `{manifest['batch_id']}`", "",
        "![Requests of 32, 128, and 512 tokens as three padded rows and as a packed buffer "
        "with token offsets 0, 32, 160, and 672]"
        "(variant_layout.svg)", "",
        "## Idea", "",
        "Can one packed attention call beat both the exact-length loop and a dense masked batch "
        "after building its inputs? The primary test is BF16 on the severely uneven batch. "
        "Success requires the upper paired 95% bound below 0.90 versus each baseline. "
        "The compact FP32 mask has the same margin versus the dense mask on the short equal batch.",
        "", "## Setup", "",
        "The [initial padding benchmark](pad_waste.md) found short-shape wins with prebuilt inputs, "
        "but no clear full-path win for dense padding. This follow-up compares the alternatives "
        "with freshly measured exact and dense baselines.",
        "",
        f"{environment['gpu']} · PyTorch {environment['torch']} · CUDA {environment['cuda']} · "
        f"driver {environment['driver']}. Four heads, width 64, noncausal attention.", "",
        "| Approach | What changed |", "|---|---|",
        "| Exact loop | One call per request at its true length. |",
        "| Dense mask | One batch padded to its maximum length. |",
        "| Compact mask | Same padding and packing, with one mask entry per key. |",
        "| Length buckets | Group by next power-of-two length and pad only within each bucket. |",
        "| Packed varlen | Pack all valid tokens and pass sequence offsets to PyTorch `varlen_attn`. |",
        "| FlexAttention | Pack valid tokens and use a same-document block mask. |",
        "", "## Where these methods fit in an LLM server", "",
        "![Three prompts enter an API, become tokens, and pass through one of four attention batching "
        "methods before generation and per-client streaming](serving_flow.svg)", "",
        "This example shows the prefill stage of a decoder-only LLM. Each panel represents a separate "
        "choice for the same attention layer. The real model also applies a causal restriction: a "
        "position can see only itself and earlier positions in its own request. The benchmark used "
        "noncausal attention and did not time the surrounding serving stages.",
        "", "![Decoder block showing the four batching choices between Q/K/V projection and "
        "attention output projection, with residual and per-layer KV-cache paths]"
        "(transformer_integration.svg)", "",
        "The Transformer view zooms in on a typical pre-norm decoder block. The alternatives change "
        "the attention input layout and valid query–key pairs. The output returns to the model’s "
        "per-request token order before the output projection and residual addition. The diagram "
        "shows an integration point; the benchmark did not implement or time a full Transformer.",
        "", "## Method", "",
        "Matched A/B performance benchmark. Both timing scopes share the same inputs within a worker. "
        "Full-path wall time includes packing, offset/mask creation and output views. The prebuilt "
        "scope uses CUDA events around attention with prepared tensors and metadata. Flex compilation "
        "is warmed up. Pilot first-call observations may include compiler cache hits. See the "
        "[protocol](VARIANTS_PROTOCOL.md).", "",
        "## Results", "",
        "![Paired latency ratios by workload, with FP32 on the left and BF16 on the right. "
        "Each method has a labeled row with full-path and prebuilt bars and confidence intervals]"
        "(variant_results.svg)", "",
        "Bars start at the dense padding baseline (1×). Each bar ends at the median within-worker ratio "
        "and its whisker shows the 95% paired bootstrap interval. On the common base-2 log scale, equal "
        "distances from 1× represent reciprocal changes in latency (e.g., 0.5× and 2×). Left is faster. "
        "An × at the left edge marks a scheduled comparison with no valid pair. Dashed bar outlines "
        "denote incomplete pairing. For each workload, dtype, and timing scope, **Fastest** labels "
        "the method with the lowest median milliseconds per batch among methods with all scheduled "
        "workers. The labels describe the observed medians and do not imply statistical significance. "
        "The tables give the estimates and pair counts.", "",
        "Lowest median by workload and timing scope (descriptive, without a significance claim):", "",
        *winners(timings, manifest), "",
        "Times are median ms/batch. Ratios divide by the paired dense padded arm. The intervals are "
        "95% bootstraps across worker pairs. `—` means insufficient paired evidence.", "",
        "| Workload | Dtype | Scope | Method | Pairs vs. dense | ms/batch | Ratio [interval] |",
        "|---|---|---|---|---:|---:|---|",
    ]
    for entry in manifest["schedule"]:
        case, dtype = entry["case"], entry["dtype"]
        for scope in SCOPES:
            for method in entry["methods"]:
                values = by_key(timings, case, dtype, scope, method)
                n, center, bounds = ratio(values, by_key(timings, case, dtype, scope, "dense"))
                duration = f"{median(values.values()):.4f}" if values else "—"
                quotient = f"{center:.3f}" if n else "—"
                if bounds:
                    quotient += f" [{bounds[0]:.3f}, {bounds[1]:.3f}]"
                text.append(f"| {CASES[case]} | {dtype} | {scope} | {LABELS[method]} | "
                            f"{n}/{expect} | {duration} | {quotient} |")
    used = sum(len(values) for key, values in timings.items() if key[2] == "full")
    pilot_path = directory.parent / (manifest["pilot_id"] or manifest["batch_id"])
    pilot_file = pilot_path / f"{pilot_path.name}-00.json"
    text.extend([
        "", "## Verification", "",
        f"- {len(runs)} complete workers and {used} accepted per-method observations. "
        "Every timed method passed valid-output checks before timing. "
        "The pilot checked that changing one request's values did not change other requests' outputs.",
        f"- Process-boundary telemetry: {telemetry_summary(runs)}. Clocks were not locked.",
        "- FP32 native varlen is unsupported in the local backend. FP32 FlexAttention, third-party "
        "FlashAttention, serving queue delay, and other GPUs were not evaluated.",
    ])
    if pilot_file.is_file():
        pilot = json.loads(pilot_file.read_text())
        samples = [row["methods"]["flex"] for row in pilot["measurements"]
                   if "first_setup_ms" in row["methods"].get("flex", {})]
        if samples:
            first = [row["first_setup_ms"] + row["first_attention_and_views_ms"] for row in samples]
            text.append(f"- Flex first-use setup plus attention in the pilot was "
                        f"{min(first):.0f}–{max(first):.0f} ms across shapes. "
                        "This includes compilation and possible cache effects, so it is not "
                        "the steady-state preparation cost.")
    for row in manifest["skipped"]:
        text.append(f"- Pilot {row['status']}: {row['case']} {row['dtype']} {row['method']}: {row['reason']}.")
    for run, case, dtype, method, status_name, reason in errors:
        text.append(f"- `{run}` {case} {dtype} {method} {status_name}: {reason}.")
    for name in incomplete:
        text.append(f"- Interrupted worker excluded: `{name}`.")
    text.extend(["", "## Decision", "", *decision(timings, manifest),
                 "", "![Paired latency ratios against the named exact or dense baseline, "
                 "with separate full-path and prebuilt panels](variant_comparisons.svg)", "",
                 "The severe BF16 workload has eight requests up to 1,024 tokens; the short FP32 "
                 "workload has eight equal-length 256-token requests. The two timing scopes use "
                 "different clocks, so subtracting them does not isolate preparation cost.",
                 "", "![Box plots of full-path milliseconds per batch across workers for the "
                 "severe BF16 and short FP32 workloads](variant_worker_spread.svg)", "",
                 "The boxes summarize the middle half of observed worker latencies. Whiskers "
                 "span the observed minimum and maximum, rather than a confidence interval.",
                 "", "## Appendix", "",
                 f"- [Run manifest]({relative}/manifest.json) and "
                 f"[raw worker]({relative}/{runs[0]['run_id']}.json).",
                 f"- [Pilot raw data]({os.path.relpath(pilot_file, output)}). "
                 "The main manifest preserves the pilot operator traces.",
                  f"- Regenerate: `python3 report_variants.py {relative}`.",
                  f"- {VISUALIZATION_REFERENCE}", ""])
    (output / "variants.md").write_text("\n".join(text))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    directory = args.run_directory.resolve()
    manifest, runs, incomplete = read_run(directory)
    timings, errors = aggregate(manifest, runs)
    args.output.mkdir(parents=True, exist_ok=True)
    plot_layout(args.output / "variant_layout.svg")
    plot_results(timings, manifest, runs[0]["environment"]["gpu"], args.output / "variant_results.svg")
    plot_comparisons(timings, manifest["repeats"], args.output / "variant_comparisons.svg")
    plot_worker_spread(timings, manifest, args.output / "variant_worker_spread.svg")
    report(directory, manifest, runs, incomplete, timings, errors, args.output.resolve())


if __name__ == "__main__":
    main()
