#!/usr/bin/env bash
# Build Ascend A5 NIC-vs-HBM Contention Microbenchmark (dav-3510 + CANN 9.3.0 + TileXR).
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../../../.." && pwd)"
BUILD_DIR="${1:-$SCRIPT_DIR/build}"
mkdir -p -- "$BUILD_DIR"

SDK="${ASCEND_HOME_PATH:?please source CANN set_env.sh first}"
TILEXR_INCLUDE="${TILEXR_INCLUDE_DIR:-${TILEXR_PREFIX:?please set TILEXR_PREFIX or TILEXR_INCLUDE_DIR}/include}"
TILEXR_LIB="${TILEXR_LIBRARY_DIR:-${TILEXR_PREFIX:?please set TILEXR_PREFIX or TILEXR_LIBRARY_DIR}/lib64}"

test -f "$TILEXR_INCLUDE/tilexr/comm/api.h"
test -f "$TILEXR_INCLUDE/tilexr/comm/udma/device/api.h"
test -f "$TILEXR_LIB/libtile-comm.so"

DEEP_GEMM_INC="${DEEP_GEMM_INCLUDE_DIR:-$REPO_ROOT/deep_gemm/include}"
test -f "$DEEP_GEMM_INC/deep_gemm/ascend.hpp"

echo "=== [1/3] Compiling nic_hbm_bench.asc (dav-3510 MIX 1:2 + TileXR UDMA) ==="
CCC_OVERRIDE_OPTIONS=+-U__cpp_concepts "$SDK/bin/bisheng" \
    -O2 --npu-arch=dav-3510 --cce-aicore-only \
    -mllvm -enable-hiipu-vf-loop-unroll \
    -mllvm -cce-aicore-dcpreload-args=false \
    -Wno-deprecated-declarations -std=c++20 \
    -I"$SCRIPT_DIR/include" \
    -I"$DEEP_GEMM_INC" \
    -I"$TILEXR_INCLUDE" \
    -I"$SDK/aarch64-linux/asc/include/adv_api" \
    -c "$SCRIPT_DIR/kernels/nic_hbm_bench.asc" \
    -o "$BUILD_DIR/nic_hbm_bench.rel.o"

echo "=== [2/3] Linking nic_hbm_bench.o ==="
"$SDK/bin/ld.lld" -m aicorelinux -Ttext 0 --no-mmap-output-file \
    "$BUILD_DIR/nic_hbm_bench.rel.o" -o "$BUILD_DIR/nic_hbm_bench.o"

echo "=== [3/3] Compiling nic_hbm_bench_host ==="
"${CXX:-g++}" -std=c++20 -O2 -Wall -Wextra -Werror \
    -I"$SCRIPT_DIR/include" \
    -I"$TILEXR_INCLUDE" \
    -I"$SDK/include" \
    "$SCRIPT_DIR/host/nic_hbm_bench_host.cpp" \
    -L"$TILEXR_LIB" -ltile-comm \
    -L"$SDK/lib64" -lascendcl -ldl -pthread \
    -Wl,-rpath,"$TILEXR_LIB" -Wl,-rpath,"$SDK/lib64" \
    -o "$BUILD_DIR/nic_hbm_bench_host"

echo "BUILT OK:"
echo "  Kernel : $BUILD_DIR/nic_hbm_bench.o"
echo "  Host   : $BUILD_DIR/nic_hbm_bench_host"
