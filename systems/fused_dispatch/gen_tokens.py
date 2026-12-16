"""Deterministic token / gate-weight binaries shared by all versions."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

BENCH = Path(__file__).resolve().parent / "bench"
DEFAULT_T, DEFAULT_H, DEFAULT_E = 4096, 4096, 32
SEED = 0


def paths(T: int, H: int, E: int, out_dir: Path = BENCH) -> tuple[Path, Path]:
    return out_dir / f"tokens-{T}x{H}.bin", out_dir / f"W-{H}x{E}.bin"


def ensure(
    T: int, H: int, E: int, seed: int = SEED, out_dir: Path = BENCH
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tok, w = paths(T, H, E, out_dir)
    wrote = []
    if not tok.exists():
        np.random.RandomState(seed).randn(T, H).astype(np.float32).tofile(tok)
        wrote.append(tok.name)
    if not w.exists():
        np.random.RandomState(seed + 1).randn(H, E).astype(np.float32).tofile(w)
        wrote.append(w.name)
    if wrote:
        print("gen_tokens: wrote", " ".join(wrote))
    else:
        print(f"gen_tokens: skip {tok.name} {w.name}")
    return tok, w


def load(path: Path, rows: int, cols: int) -> np.ndarray:
    a = np.fromfile(path, dtype=np.float32)
    if a.size != rows * cols:
        raise ValueError(f"{path} has {a.size} floats, expected {rows}x{cols}")
    return a.reshape(rows, cols)


def load_inputs(T: int, H: int, E: int, seed: int = SEED, out_dir: Path = BENCH):
    tok, w = ensure(T, H, E, seed=seed, out_dir=out_dir)
    return load(tok, T, H), load(w, H, E)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--T", type=int, default=DEFAULT_T)
    p.add_argument("--H", type=int, default=DEFAULT_H)
    p.add_argument("--E", type=int, default=DEFAULT_E)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--out-dir", type=Path, default=BENCH)
    args = p.parse_args()
    ensure(args.T, args.H, args.E, seed=args.seed, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
