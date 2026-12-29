"""Execute, verify, and save paired attention-variant measurements.

Usage:  python run_variants.py [--pilot variant_runs/<id>]  (needs a CUDA GPU with BF16)
Inputs: attention_variants.py methods on random tensors from fixed seeds
Output: variant_runs/<id>/ with one JSON file per worker process
"""

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

import torch

from attention_variants import METHODS
from pad_waste import (DTYPES, SCOPES, SEEDS, atomic_json, environment, exact,
                       gpu_snapshot, inputs, timed_block, verify, workloads)


ROOT = Path(__file__).resolve().parent
CASES = ("original", "b8-l256-even", "b8-l1024-mixed", "b8-l1024-severe", "b8-l2048-mixed")
REPEATS = 12
BLOCKS = 2
WARMUP = 5
TARGET_MS = 60


def sources():
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in
            ("attention_variants.py", "run_variants.py", "pad_waste.py")}


def measure_once(fn):
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    result = fn()
    torch.cuda.synchronize()
    return result, (time.perf_counter_ns() - start) / 1e6


def separation_check(prepare, source, expected, dtype):
    q, k, v = source[0]
    changed = [(q, k, v + 3), *source[1:]]
    outputs = prepare(changed).run()
    return verify(expected[1:], outputs[1:], dtype)


def trace(fn):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profiler:
        fn()
        torch.cuda.synchronize()
    return {event.key: event.count for event in profiler.key_averages() if any(
        phrase in event.key for phrase in ("scaled_dot_product", "flash_attention", "varlen",
                                           "Compiled Region")
    )}


def ordered(names, case, dtype, scope, repeat):
    names = list(names)
    random.Random(f"variants:{case}:{dtype}:{scope}").shuffle(names)
    offset = repeat % len(names)
    return names[offset:] + names[:offset]


def measure_case(entry, repeat, pilot):
    case, dtype, lengths = entry["case"], entry["dtype"], entry["lengths"]
    seed = SEEDS[repeat % len(SEEDS)]
    source = inputs(lengths, DTYPES[dtype], "cuda", seed)
    expected = exact(source)
    results = {}
    paths = {}
    methods = entry["methods"]
    scope_order = SCOPES if repeat % 2 == 0 else SCOPES[::-1]
    for name in ordered(methods, case, dtype, "setup", repeat):
        prepare = METHODS[name]
        result = {"status": "ok", "timing": {}}
        results[name] = result
        try:
            ready, prepare_ms = measure_once(lambda: prepare(source))
            seen, execute_ms = measure_once(ready.run)
            full = lambda prepare=prepare: prepare(source).run()
            checks = {
                "prebuilt": verify(expected, seen, dtype),
                "full": verify(expected, full(), dtype),
            }
            if pilot:
                checks["isolated_requests"] = separation_check(prepare, source, expected, dtype)
                result["operators"] = trace(ready.call)
                result["first_setup_ms"] = prepare_ms
                result["first_attention_and_views_ms"] = execute_ms
            result["correctness"] = checks
            if not all(check["passed"] for check in checks.values()):
                result.update(status="failed", reason="output correctness gate failed")
                continue
            paths[name] = {"full": full, "prebuilt": ready.call}
        except torch.cuda.OutOfMemoryError as error:
            result.update(status="skipped", reason=f"CUDA out of memory: {error}")
            torch.cuda.empty_cache()
    orders = {}
    for scope in scope_order:
        if not paths:
            break
        orders[scope] = ordered(paths, case, dtype, scope, repeat)
        for name in orders[scope]:
            fn = paths[name][scope]
            for _ in range(WARMUP):
                fn()
            if pilot:
                estimate = median(timed_block(fn, scope, 8) for _ in range(3)) / 8
                iterations = max(1, round(TARGET_MS / estimate))
            else:
                iterations = entry["iterations"][name][scope]
            results[name]["timing"][scope] = {
                "iterations": iterations,
                "block_ms": [timed_block(fn, scope, iterations) for _ in range(BLOCKS)],
            }
    return {"case": case, "dtype": dtype, "lengths": lengths, "seed": seed,
            "scope_order": scope_order, "method_order": orders, "methods": results}


@torch.inference_mode()
def worker(directory, repeat):
    manifest = json.loads((directory / "manifest.json").read_text())
    if sources() != manifest["source_sha256"]:
        raise SystemExit("Runner or implementation changed after the manifest was written")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.init()
    run_id = f"{manifest['batch_id']}-{repeat:02d}"
    output = directory / f"{run_id}.json"
    run = {"run_id": run_id, "repeat": repeat, "environment": environment(),
           "started_utc": datetime.now(timezone.utc).isoformat(),
           "gpu_start": gpu_snapshot(), "measurements": []}
    schedule = list(manifest["schedule"])
    random.Random(39173 + repeat).shuffle(schedule)
    for entry in schedule:
        row = measure_case(entry, repeat, pilot=manifest["kind"] == "pilot")
        run["measurements"].append(row)
        atomic_json(output, run)
        problems = {name: result["reason"] for name, result in row["methods"].items()
                    if result["status"] != "ok"}
        if manifest["kind"] == "pilot" or problems:
            print(f"{run_id} {row['case']} {row['dtype']}: {problems or 'passed'}", flush=True)
    run["gpu_end"] = gpu_snapshot()
    run["finished_utc"] = datetime.now(timezone.utc).isoformat()
    atomic_json(output, run)


def freeze_schedule(schedule, pilot_path):
    pilot = json.loads((pilot_path / "manifest.json").read_text())
    if pilot["kind"] != "pilot" or pilot["source_sha256"] != sources():
        raise SystemExit("Pilot must use the current code")
    raw = json.loads((pilot_path / f"{pilot['batch_id']}-00.json").read_text())
    if "finished_utc" not in raw or len(raw["measurements"]) != len(schedule):
        raise SystemExit("Pilot is incomplete or used a different workload matrix")
    observed = {(row["case"], row["dtype"]): row for row in raw["measurements"]}
    skipped = []
    for entry in schedule:
        row = observed[entry["case"], entry["dtype"]]
        entry["operators"] = {}
        entry["iterations"] = {}
        for name in entry["methods"]:
            result = row["methods"][name]
            if result["status"] != "ok":
                skipped.append({"case": entry["case"], "dtype": entry["dtype"],
                                "method": name, "status": result["status"],
                                "reason": result["reason"]})
                continue
            entry["operators"][name] = result["operators"]
            entry["iterations"][name] = {scope: result["timing"][scope]["iterations"]
                                         for scope in SCOPES}
        if not {"exact", "dense"} <= entry["iterations"].keys():
            raise SystemExit(f"Baseline failed in {entry['case']} {entry['dtype']}")
        entry["methods"] = list(entry["iterations"])
    return pilot["batch_id"], skipped


def run(args):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("SKIPPED: this experiment requires CUDA BF16")
    batch_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    directory = (args.output / batch_id).resolve()
    schedule = [{"case": case, "dtype": dtype, "lengths": workloads()[case],
                 "methods": list(METHODS) if dtype == "bf16" else list(METHODS)[:4]}
                for case in CASES for dtype in DTYPES]
    pilot_id, skipped = freeze_schedule(schedule, args.pilot) if args.pilot else (None, [])
    repeats = REPEATS if pilot_id else 1
    directory.mkdir(parents=True)
    atomic_json(directory / "manifest.json", {
        "batch_id": batch_id, "kind": "main" if pilot_id else "pilot", "pilot_id": pilot_id,
        "schedule": schedule, "repeats": repeats, "skipped": skipped,
        "blocks": BLOCKS, "warmup": WARMUP, "target_ms": TARGET_MS, "seeds": SEEDS,
        "source_sha256": sources(), "command": [sys.executable, *sys.argv],
    })
    print(f"Run directory: {directory}", flush=True)
    for repeat in range(repeats):
        subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--worker", str(directory),
             "--repeat", str(repeat)], env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}, check=True,
        )
        print(f"Completed worker {repeat + 1}/{repeats}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "variant_runs")
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--repeat", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, args.repeat)
    else:
        run(args)


if __name__ == "__main__":
    main()
