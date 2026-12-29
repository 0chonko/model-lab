"""Verify and time exact-length versus padded PyTorch SDPA.

Usage:  python pad_waste.py --check-only        (small FP64 oracle, CPU or GPU)
        python pad_waste.py [--pilot runs/<id>]  (needs a CUDA GPU)
Inputs: none; random Q, K and V tensors from fixed seeds
Output: runs/<id>/ with one JSON file per worker process

run_variants.py reuses its workloads, checks and timing.
"""

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parent
HEADS, WIDTH = 4, 64
SCOPES = ("full", "prebuilt")
DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}
# Relative tolerance, absolute tolerance. Valid tokens only.
TOLERANCES = {"fp32": (1e-4, 2e-5), "bf16": (2e-2, 1.6e-2)}
WARMUP = 5
BLOCKS = 2
TARGET_MS = 250
SEEDS = (7, 17, 29)


def workloads():
    cases = {"original": [32, 128, 512]}
    for batch in (4, 8, 16, 32):
        cases[f"b{batch}-l1024-even"] = [1024] * batch
        cases[f"b{batch}-l1024-mixed"] = [256, 512, 1024, 1024] * (batch // 4)
    for length in (256, 512, 2048, 4096):
        cases[f"b8-l{length}-even"] = [length] * 8
        cases[f"b8-l{length}-mixed"] = [length // 4, length // 2, length, length] * 2
    cases["b8-l1024-mild"] = [768] * 4 + [1024] * 4
    cases["b8-l1024-severe"] = [64] * 7 + [1024]
    for batch, length in ((16, 2048), (4, 4096)):
        cases[f"b{batch}-l{length}-even"] = [length] * batch
        cases[f"b{batch}-l{length}-mixed"] = [length // 4, length // 2, length, length] * (batch // 4)
    return cases


def inputs(lengths, dtype, device, seed):
    generator = torch.Generator(device=device).manual_seed(seed)
    return [
        tuple(
            torch.randn(1, HEADS, length, WIDTH, device=device, dtype=dtype,
                        generator=generator)
            for _ in range(3)
        )
        for length in lengths
    ]


def pack(exact_inputs, fill=0):
    lengths = [q.size(-2) for q, _, _ in exact_inputs]
    template = exact_inputs[0][0]
    batch, longest = len(lengths), max(lengths)
    packed = [
        template.new_full((batch, HEADS, longest, WIDTH), fill)
        for _ in range(3)
    ]
    mask = torch.zeros((batch, 1, longest, longest), dtype=torch.bool,
                       device=template.device)
    for row, (length, tensors) in enumerate(zip(lengths, exact_inputs)):
        for destination, source in zip(packed, tensors):
            destination[row, :, :length].copy_(source[0])
        mask[row, :, :length, :length] = True
    return *packed, mask


def exact(exact_inputs):
    return [F.scaled_dot_product_attention(q, k, v) for q, k, v in exact_inputs]


def padded(packed):
    q, k, v, mask = packed
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


def valid_views(result, lengths):
    return [result[i:i + 1, :, :length] for i, length in enumerate(lengths)]


def verify(expected, actual, dtype_name):
    rtol, atol = TOLERANCES[dtype_name]
    errors = []
    for index, (reference, observed) in enumerate(zip(expected, actual, strict=True)):
        if reference.shape != observed.shape:
            raise AssertionError(f"sequence {index}: shapes differ")
        comparison_dtype = torch.promote_types(reference.dtype, torch.float32)
        observed, reference = observed.to(comparison_dtype), reference.to(comparison_dtype)
        absolute = (observed - reference).abs()
        scaled = absolute / (atol + rtol * reference.abs())
        errors.append((absolute.max(), absolute.mean(), scaled.max()))
    metrics = torch.stack([torch.stack(row) for row in errors]).tolist()
    finite = all(math.isfinite(value) for row in metrics for value in row)
    result = {
        "max_absolute": max(row[0] for row in metrics) if finite else None,
        "max_sequence_mean_absolute": max(row[1] for row in metrics) if finite else None,
        "max_tolerance_fraction": max(row[2] for row in metrics) if finite else None,
        "rtol": rtol,
        "atol": atol,
        "passed": finite and all(row[2] <= 1 for row in metrics),
    }
    return result


def oracle_check(device):
    """Compare with explicit FP64 attention, with nonzero masked positions."""
    lengths = [5, 11]
    small = inputs(lengths, torch.float32, device, seed=7)
    reference = []
    for q, k, v in small:
        weights = (q.double() @ k.double().transpose(-2, -1)) / math.sqrt(WIDTH)
        reference.append(weights.softmax(dim=-1) @ v.double())
    return {
        "exact": verify(reference, exact(small), "fp32"),
        "padded_nonzero_fill": verify(
            reference, valid_views(padded(pack(small, fill=3)), lengths), "fp32"
        ),
    }


def gpu_snapshot():
    fields = ("temperature.gpu", "clocks.current.sm", "clocks.current.memory",
              "utilization.gpu", "memory.free")
    try:
        values = subprocess.check_output(
            ["nvidia-smi", "-i", str(torch.cuda.current_device()),
             f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        ).strip().split(", ")
        return dict(zip(fields, values, strict=True))
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        return {"unavailable": str(error)}


def environment():
    props = torch.cuda.get_device_properties(0)
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "driver": subprocess.getoutput(
            "nvidia-smi --query-gpu=driver_version --format=csv,noheader"
        ).splitlines()[0],
        "gpu": props.name,
        "capability": [props.major, props.minor],
        "total_bytes": props.total_memory,
        "bf16_supported": torch.cuda.is_bf16_supported(),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def timed_block(fn, scope, iterations):
    torch.cuda.synchronize()
    if scope == "full":
        start = time.perf_counter_ns()
        for _ in range(iterations):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter_ns() - start) / 1e6
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end)


def backend_calls(fn):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as trace:
        fn()
        torch.cuda.synchronize()
    return {
        event.key: event.count
        for event in trace.key_averages()
        if event.key.startswith("aten::_scaled_dot_product") or event.key == "aten::_safe_softmax"
    }


def measure(case, dtype_name, seed, repeat, pilot, schedule, lengths):
    result = {"case": case, "dtype": dtype_name, "lengths": lengths, "seed": seed}
    if dtype_name == "bf16" and not torch.cuda.is_bf16_supported():
        return {**result, "status": "skipped", "reason": "CUDA BF16 unavailable"}
    free_before, _ = torch.cuda.mem_get_info()
    reserved_before = torch.cuda.memory_reserved()
    torch.cuda.reset_peak_memory_stats()
    # Avoid a known oversized allocation before dispatching. The measured gate below
    # additionally accounts for the backend's allocations and allocator reservations.
    mask_bytes = len(lengths) * max(lengths) ** 2
    if mask_bytes > free_before * 0.75:
        return {**result, "status": "skipped", "reason": "dense mask exceeds memory budget"}
    try:
        source = inputs(lengths, DTYPES[dtype_name], "cuda", seed)
        ready = pack(source)
        expected = exact(source)
        correctness = {
            "prebuilt": verify(expected, valid_views(padded(ready), lengths), dtype_name),
            "full": verify(expected, valid_views(padded(pack(source)), lengths), dtype_name),
        }
        del expected
        result["correctness"] = correctness
        if not all(check["passed"] for check in correctness.values()):
            return {**result, "status": "failed", "reason": "valid outputs differ"}
        paths = {
            "full": {"exact": lambda: exact(source),
                     "padded": lambda: valid_views(padded(pack(source)), lengths)},
            "prebuilt": {"exact": lambda: exact(source), "padded": lambda: padded(ready)},
        }
        scope_order = SCOPES if repeat % 4 < 2 else tuple(reversed(SCOPES))
        arm_order = ("exact", "padded") if repeat % 2 == 0 else ("padded", "exact")
        if pilot:
            result["operators"] = {arm: backend_calls(fn) for arm, fn in paths["prebuilt"].items()}
        blocks = {}
        for scope in scope_order:
            fns = paths[scope]
            for arm in arm_order:
                for _ in range(WARMUP):
                    fns[arm]()
            if pilot:
                estimates = [
                    median(timed_block(fns[arm], scope, 8) for _ in range(3)) / 8
                    for arm in arm_order
                ]
                iterations = max(1, round(TARGET_MS / max(estimates)))
            else:
                iterations = schedule[scope]
            blocks[scope] = {
                "iterations": iterations,
                "ms": {
                    arm: [timed_block(fns[arm], scope, iterations) for _ in range(BLOCKS)]
                    for arm in arm_order
                },
            }
        peak_reserved = torch.cuda.max_memory_reserved()
        memory = {
            "free_before_bytes": free_before,
            "reserved_before_bytes": reserved_before,
            "peak_reserved_bytes": peak_reserved,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        }
        if peak_reserved - reserved_before > free_before * 0.75:
            return {**result, "memory": memory, "status": "skipped",
                    "reason": "allocator exceeded 75% of starting free VRAM"}
        return {**result, "status": "ok", "memory": memory, "arms": arm_order,
                "scopes": scope_order, "blocks": blocks}
    except torch.cuda.OutOfMemoryError as error:
        return {**result, "status": "skipped", "reason": f"CUDA out of memory: {error}"}


def atomic_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


@torch.inference_mode()
def worker(args):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.init()
    manifest = json.loads((args.output / "manifest.json").read_text())
    repeat = args.repeat
    checks = oracle_check("cuda")
    if not all(check["passed"] for check in checks.values()):
        raise RuntimeError(f"FP64 mask oracle failed: {checks}")
    entries = [item for item in manifest["schedule"] if repeat < item["repeats"]]
    random.Random(39173 + repeat).shuffle(entries)
    raw = {
        "run_id": f"{manifest['batch_id']}-{repeat:02d}",
        "repeat": repeat,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "environment": environment(),
        "oracle": checks,
        "gpu_start": gpu_snapshot(),
        "measurements": [],
    }
    path = args.output / f"{raw['run_id']}.json"
    for entry in entries:
        gc.collect()
        torch.cuda.empty_cache()
        item = measure(entry["case"], entry["dtype"], SEEDS[repeat % len(SEEDS)], repeat,
                       manifest["kind"] == "pilot", entry.get("iterations"), entry["lengths"])
        raw["measurements"].append(item)
        atomic_json(path, raw)
        if manifest["kind"] == "pilot" or item["status"] != "ok":
            print(f"{raw['run_id']} {item['case']} {item['dtype']}: {item['status']} "
                  f"{item.get('reason', '')}", flush=True)
    raw["gpu_end"] = gpu_snapshot()
    raw["finished_utc"] = datetime.now(timezone.utc).isoformat()
    atomic_json(path, raw)


def run(args):
    if not torch.cuda.is_available():
        raise SystemExit("SKIPPED: CUDA unavailable; no benchmark data written")
    batch_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    output = args.output / batch_id
    source_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    cases = workloads()
    selected = args.case or list(cases)
    schedule = [
        {"case": case, "dtype": dtype, "lengths": cases[case], "repeats": 1}
        for case in selected
        for dtype in DTYPES
    ]
    skipped = []
    pilot = args.pilot
    if pilot:
        pilot_manifest = json.loads((pilot / "manifest.json").read_text())
        if pilot_manifest["kind"] != "pilot" or pilot_manifest["source_sha256"] != source_sha:
            raise SystemExit("Pilot must use the current runner")
        raw = json.loads((pilot / f"{pilot_manifest['batch_id']}-00.json").read_text())
        if "finished_utc" not in raw:
            raise SystemExit("Pilot is incomplete")
        observed = {(row["case"], row["dtype"]): row for row in raw["measurements"]}
        full_schedule = []
        for entry in schedule:
            key = entry["case"], entry["dtype"]
            if key not in observed:
                raise SystemExit(f"Pilot is missing {key}")
            row = observed[key]
            if row["status"] != "ok":
                skipped.append({**entry, "status": row["status"], "reason": row["reason"]})
                continue
            entry["iterations"] = {scope: row["blocks"][scope]["iterations"] for scope in SCOPES}
            entry["operators"] = row["operators"]
            full_schedule.append(entry)
        schedule = full_schedule
        if not schedule:
            raise SystemExit("No workloads passed the pilot")
        for dtype in DTYPES:
            candidates = [entry for entry in schedule if entry["dtype"] == dtype]
            largest = max(candidates, default=None, key=lambda e: (
                len(e["lengths"]) * max(e["lengths"]) ** 2,
                sum(e["lengths"]),
            ))
            for entry in candidates:
                entry["repeats"] = 24 if entry is largest or (
                    entry["case"] == "original" and dtype == "fp32"
                ) else 12
    output.mkdir(parents=True)
    manifest = {
        "batch_id": batch_id, "kind": "main" if pilot else "pilot",
        "command": [sys.executable, *sys.argv],
        "source_sha256": source_sha,
        "pilot_id": pilot_manifest["batch_id"] if pilot else None,
        "seeds": SEEDS, "warmup": WARMUP, "blocks_per_arm": BLOCKS,
        "target_slower_arm_ms": TARGET_MS, "schedule": schedule, "skipped": skipped,
    }
    atomic_json(output / "manifest.json", manifest)
    print(f"Run directory: {output}", flush=True)
    for repeat in range(max(entry["repeats"] for entry in schedule)):
        subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--worker",
             "--output", str(output), "--repeat", str(repeat)],
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}, check=True,
        )
        print(f"Completed process {repeat + 1}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs")
    parser.add_argument("--case", choices=workloads(), action="append")
    parser.add_argument("--pilot", type=Path, help="Run the main sweep using this completed pilot")
    parser.add_argument("--check-only", action="store_true", help="Run the small FP64 mask oracle")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--repeat", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.check_only:
        with torch.inference_mode():
            checks = oracle_check("cuda" if torch.cuda.is_available() else "cpu")
        print(json.dumps(checks, indent=2))
        if not all(check["passed"] for check in checks.values()):
            raise SystemExit(1)
    elif args.worker:
        worker(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
