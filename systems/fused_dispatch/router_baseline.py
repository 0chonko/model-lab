"""CPU/GPU PyTorch baseline: MoE top-k routing + token dispatch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch
from torch import Tensor

from gen_tokens import DEFAULT_E, DEFAULT_H, DEFAULT_T, load_inputs


def route_from_logits(logits: Tensor, k: int) -> tuple[Tensor, Tensor]:
    topk_logits, topk_idx = torch.topk(logits, k, dim=-1)
    topk_w = torch.softmax(topk_logits, dim=-1)
    return topk_idx, topk_w


def route(x: Tensor, W_gate: Tensor, k: int) -> tuple[Tensor, Tensor]:
    with torch.cuda.nvtx.range("tokens_to_logits"):
        logits = x @ W_gate
    with torch.cuda.nvtx.range("top2_softmax"):
        return route_from_logits(logits, k)


def dispatch(x: Tensor, topk_idx: Tensor, topk_w: Tensor, num_experts: int) -> list[tuple[Tensor, Tensor, Tensor]]:
    T, K = topk_idx.shape
    device = x.device
    token_ids = torch.arange(T, device=device).unsqueeze(1).expand(T, K)  # [T, K]

    flat_idx = topk_idx.reshape(-1)
    flat_w = topk_w.reshape(-1)
    flat_tok = token_ids.reshape(-1)

    with torch.cuda.nvtx.range("histogram"):
        _ = torch.bincount(flat_idx, minlength=num_experts)

    out: list[tuple[Tensor, Tensor, Tensor]] = []

    with torch.cuda.nvtx.range("pack"):
        for e in range(num_experts):
            mask = flat_idx == e
            ids = flat_tok[mask]
            out.append((x[ids], flat_w[mask], ids))
    return out


def route_and_dispatch(
    x: Tensor, W_gate: Tensor, k: int
) -> tuple[Tensor, Tensor, list[tuple[Tensor, Tensor, Tensor]]]:
    topk_idx, topk_w = route(x, W_gate, k)
    packed = dispatch(x, topk_idx, topk_w, W_gate.shape[1])
    return topk_idx, topk_w, packed


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--T", type=int, default=DEFAULT_T)
    p.add_argument("--H", type=int, default=DEFAULT_H)
    p.add_argument("--E", type=int, default=DEFAULT_E)
    p.add_argument("--k", type=int, default=2)
    p.add_argument("--log", action="store_true")
    args = p.parse_args()
    T, H, E, k = args.T, args.H, args.E, args.k

    x, W_gate = [torch.from_numpy(a.copy()) for a in load_inputs(T, H, E)]

    idx, w = route(x, W_gate, k)
    counts = torch.bincount(idx.reshape(-1), minlength=E)
    if args.log:
        log_path = Path(__file__).resolve().parent / "bench" / "logs" / f"router_baseline_T{T}_H{H}_E{E}_k{k}.json"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(json.dumps({
            "indexes": idx.tolist(),
            "weights": w.tolist(),
            "counts": counts.tolist(),
        }))
    print(f"T={T} H={H} E={E} k={k}")
    print("counts:", " ".join(str(int(c)) for c in counts))
    show = min(4, T)
    for t in range(show):
        print(f"  t={t} idx=[{int(idx[t, 0])},{int(idx[t, 1])}] "
              f"w=[{w[t, 0]:.4f},{w[t, 1]:.4f}]")
    if T > show:
        print(f"  ... ({T} tokens)")

    assert torch.cuda.is_available()
    device = torch.device("cuda")
    x = x.to(device)
    W_gate = W_gate.to(device)

    for _ in range(10):
        route_and_dispatch(x, W_gate, k)
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    iters = 50

    torch.cuda.profiler.start()

    start.record()
    for _ in range(iters):
        route_and_dispatch(x, W_gate, k)
    end.record()
    torch.cuda.synchronize()

    torch.cuda.profiler.stop()
    ms = start.elapsed_time(end) / iters
    print(f"ms={ms:.3f}")


if __name__ == "__main__":
    main()
