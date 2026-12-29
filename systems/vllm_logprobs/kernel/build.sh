#!/usr/bin/env bash
# Build old (upstream main) and new (patched) activation kernels as two op libraries. usage: build.sh VLLM_SRC OUT_DIR PYTHON
set -euo pipefail
src="$1"; out="$2"; py="$3"; here="$(cd "$(dirname "$0")" && pwd)"; mkdir -p "$out"
T="$("$py" -c 'import torch,os;print(os.path.dirname(torch.__file__))')"
one() { local ns="$1" cu="$2"
  local f="-std=c++20 -O3 -DUSE_CUDA -DNS=$ns -DTORCH_TARGET_VERSION=0x020B000000000000ULL -I$src/csrc -I$T/include -I$T/include/torch/csrc/api/include"
  nvcc $f -Xcompiler -fPIC -gencode arch=compute_86,code=sm_86 --expt-relaxed-constexpr -allow-unsupported-compiler -c "$cu" -o "$out/$ns.cu.o"
  g++ $f -fPIC -I"$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")/include" -c "$here/bind.cpp" -o "$out/$ns.b.o"
  g++ -shared -o "$out/lib$ns.so" "$out/$ns.cu.o" "$out/$ns.b.o" -L"$T/lib" -ltorch -ltorch_cpu -ltorch_cuda -lc10 -lc10_cuda -L/usr/local/cuda/lib64 -lcudart_static -ldl -lrt -Wl,-Bsymbolic
  echo "built $ns"; }
git -C "$src" show main:csrc/activation_kernels.cu > "$src/csrc/.act_old.cu"
trap 'rm -f "$src/csrc/.act_old.cu"' EXIT
one act_old "$src/csrc/.act_old.cu" & a=$!; one act_new "$src/csrc/activation_kernels.cu" & b=$!; wait $a; wait $b
