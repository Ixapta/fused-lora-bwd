#!/usr/bin/env bash
# Build one cubin. There are no defaults and no fallbacks.
set -euo pipefail
fail() { echo "$1" >&2; exit 2; }

[[ $# -eq 9 ]] || fail "usage: $0 NVCC ARCH OUT_DIR OPT_LEVEL TILE_M TILE_N TILE_K STAGES VEC_WIDTH"
nvcc=$1 arch=$2 out_dir=$3 opt_level=$4
source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

[[ $arch =~ ^sm_(86|89|90a|100a|120)$ ]] || fail "bad architecture: $arch"
[[ $opt_level =~ ^[0-3]$ ]] || fail "opt level must be 0 to 3: $opt_level"
[[ ${*:5} =~ ^[0-9\ ]+$ ]] || fail "macro values must be integers: ${*:5}"

"$nvcc" -std=c++20 --cubin "-O${opt_level}" \
  "--ptxas-options=--verbose,--opt-level=${opt_level}" \
  "--generate-code=arch=compute_${arch#sm_},code=${arch}" \
  "-DIXAPTA_LBD_TILE_M=$5" "-DIXAPTA_LBD_TILE_N=$6" "-DIXAPTA_LBD_TILE_K=$7" \
  "-DIXAPTA_LBD_STAGES=$8" "-DIXAPTA_LBD_VEC_WIDTH=$9" \
  -o "${out_dir}/lora_bwd_${arch}.cubin" "${source_dir}/cuda/lora_bwd_kernels.cu"
