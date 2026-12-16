"""v1: build and run the CUDA skeleton."""

from __future__ import annotations

import subprocess
from pathlib import Path

V1 = Path(__file__).resolve().parent


def main() -> None:
    bin_path = V1 / "fused_moe"
    subprocess.run(
        [
            "nvcc",
            "-O2",
            "-std=c++17",
            f"-arch=sm_{__import__('os').environ.get('CUDA_ARCH', '86')}",
            str(V1 / "fused_moe.cu"),
            "-o",
            str(bin_path),
        ],
        check=True,
    )
    import sys
    subprocess.run([str(bin_path)] + sys.argv[1:], check=True, cwd=str(V1.parent))


if __name__ == "__main__":
    main()
