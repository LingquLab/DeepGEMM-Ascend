#!/usr/bin/env bash
set -euo pipefail

# Build script for MegaMoE Single-NPU Ascend A5 (dav-3510) Memory Contention Microbenchmark.
# Requires CANN 9.2.1 environment ($ASCEND_HOME_PATH) and DeepGEMM-Ascend headers (no TileXR needed!).
#
# Usage:
#   ./build.sh [BUILD_DIR] [DEEPGEMM_INCLUDE_DIR]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${1:-$SCRIPT_DIR/.build}"
DEFAULT_DG_INC="$SCRIPT_DIR/../../../deep_gemm/include"
if [[ ! -f "$DEFAULT_DG_INC/deep_gemm/ascend.hpp" ]]; then
    DEFAULT_DG_INC="$SCRIPT_DIR/../DeepGEMM-Ascend-dispatch-32core/deep_gemm/include"
fi
if [[ ! -f "$DEFAULT_DG_INC/deep_gemm/ascend.hpp" ]]; then
    DEFAULT_DG_INC="$SCRIPT_DIR/../DeepGEMM-Ascend-dc32-fused/deep_gemm/include"
fi
DG_INC="${2:-${DEEPGEMM_INCLUDE_DIR:-$DEFAULT_DG_INC}}"

SDK="${ASCEND_HOME_PATH:?Please source CANN set_env.sh (ASCEND_HOME_PATH is not set)}"

if [[ ! -f "$DG_INC/deep_gemm/ascend.hpp" ]]; then
    echo "ERROR: Cannot find $DG_INC/deep_gemm/ascend.hpp" >&2
    echo "Pass DEEPGEMM_INCLUDE_DIR as arg 2 or env var." >&2
    exit 1
fi

mkdir -p -- "$BUILD_DIR"
BUILD_DIR="$(cd -- "$BUILD_DIR" && pwd)"

# NOTE: Omit --cce-disable-vf-stack-reserved-ubuf because Step 2 includes SIMT VF
# (vf_step2_tx_scan_ub / vf_step2_ldcg_6ptrs); all UB buffers stay <= 128 KiB.
KERNEL_FLAGS=(
    -O2 --npu-arch=dav-3510 --cce-aicore-only
    -mllvm -enable-hiipu-vf-loop-unroll
    -mllvm -cce-aicore-dcpreload-args=false
    -Wno-deprecated-declarations -std=c++20
    -I"$SCRIPT_DIR/include"
    -I"$DG_INC"
    -I"$SDK/aarch64-linux/asc/include/adv_api"
)

HOST_FLAGS=(
    -std=c++20 -O2 -Wall -Wextra -Werror
    -I"$SCRIPT_DIR/include"
    -I"$SDK/include"
)

echo "=== [1/3] Compiling kernels/mem_microbench.asc (dav-3510, MIX 1:2) ==="
CCC_OVERRIDE_OPTIONS=+-U__cpp_concepts "$SDK/bin/bisheng" "${KERNEL_FLAGS[@]}" \
    -c "$SCRIPT_DIR/kernels/mem_microbench.asc" -o "$BUILD_DIR/mem_microbench.rel.o"

echo "=== [2/3] Linking mem_microbench.o ==="
"$SDK/bin/ld.lld" -m aicorelinux -Ttext 0 --no-mmap-output-file \
    "$BUILD_DIR/mem_microbench.rel.o" -o "$BUILD_DIR/mem_microbench.o"

echo "=== [3/3] Compiling host/mem_microbench_host.cpp ==="
"${CXX:-g++}" "${HOST_FLAGS[@]}" "$SCRIPT_DIR/host/mem_microbench_host.cpp" \
    -L"$SDK/lib64" -lascendcl -ldl \
    -Wl,-rpath,"$SDK/lib64" \
    -o "$BUILD_DIR/mem_microbench_host"

echo "SUCCESS: Built $BUILD_DIR/mem_microbench.o and $BUILD_DIR/mem_microbench_host"
