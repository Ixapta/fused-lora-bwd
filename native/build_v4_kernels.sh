#!/usr/bin/env bash
# Build the v4 cubin and keep its PTX. Any spill is an error.
set -euo pipefail
fail() { echo "$1" >&2; exit 2; }

flags=${*//-/_}
[[ ${flags,,} != *fast_math* ]] || fail "fast math is forbidden"
[[ $# -eq 4 ]] || fail "usage: $0 NVCC ARCH OUT_DIR OPT_LEVEL"
nvcc=$1 arch=$2 out_dir=$3 opt_level=$4
[[ $arch =~ ^sm_(86|89|90|90a|120)$ ]] || fail "bad architecture: $arch"
[[ $opt_level =~ ^[0-3]$ ]] || fail "opt level must be 0 to 3: $opt_level"

"$nvcc" -std=c++20 --cubin --keep "--keep-dir=$out_dir" "-O${opt_level}" \
  "--ptxas-options=--verbose,--opt-level=${opt_level},--warn-on-spills,--warn-on-local-memory-usage,--warning-as-error" \
  "--gpu-architecture=$arch" -o "$out_dir/ixapta_lora_v4.cubin" "$(dirname "$0")/cuda/ixapta_lora_v4.cu"
