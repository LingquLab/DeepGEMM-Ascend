#!/usr/bin/env bash
# Copyright (c) 2026, DeepGEMM Ascend contributors.
# Build the FULL 5-POOL (D+W+G+S+C) unified Ascend A5 kernel + clock aligner
# and native TileXR multi-rank Host runner (EP8 / EP16 / EP32 / EP64 / ... / EP256),
# or run portable CPU launcher tests.
set -euo pipefail

repo_dir=$(cd -- "$(dirname -- "$0")/../.." && pwd)
cd "$repo_dir"

# V8 fixes the queue batch, route planning and cache policy for both binaries.
if [[ ${COMBINE_WQE_BATCH:-32} != 32 || ${COMBINE_R3:-1} != 1 || ${COMBINE_M2:-0} != 0 ]]; then
    echo "Combine V8 requires WQE_BATCH=32, R3=1 and M2=0" >&2
    exit 2
fi

mode=${1:-build}
case "$mode" in
    cpu)
        fifo_test_dir=$(mktemp -d)
        trap 'rm -rf -- "$fifo_test_dir"' EXIT
        for m in 128 256; do
            "${CXX:-g++}" -std=c++20 -O2 -Wall -Wextra -Werror -Ideep_gemm/include \
                -DDEEP_GEMM_POOLED_BLOCK_M="$m" -DDEEP_GEMM_POOLED_BLOCK_N="$((65536 / m))" \
                tests/megamoe_pooled/test_gmm_fifo_cpu.cpp -o "$fifo_test_dir/fifo$m"
            "$fifo_test_dir/fifo$m"
        done
        python3 -m unittest discover -s tests/megamoe_pooled -p test_full5_launcher.py -v
        python3 tests/megamoe_pooled/run_full5_distributed.py --dry-run --nnodes 4 --node-rank 0 \
            --master-addr 192.0.2.10 --tokens 1024 --local-experts 12 --shared 1 >/dev/null
        python3 tests/megamoe_pooled/run_full5_distributed.py --dry-run --nnodes 8 --node-rank 7 \
            --master-addr 192.0.2.10 --tokens 1024 --local-experts 6 --shared 1 >/dev/null
        echo "ALL full5 distributed launcher CPU checks PASSED."
        exit 0
        ;;
    build) ;;
    *)
        echo "usage: $0 build [BUILD_DIR] | cpu" >&2
        exit 2
        ;;
esac

build_dir=${2:-"$repo_dir/.build/pooled_full5"}
mkdir -p -- "$build_dir"
build_dir=$(cd -- "$build_dir" && pwd)

sdk=${ASCEND_HOME_PATH:?load the target CANN environment first}
tilexr_include=${TILEXR_INCLUDE_DIR:-${TILEXR_PREFIX:?set TILEXR_PREFIX or TILEXR_INCLUDE_DIR}/include}
tilexr_library=${TILEXR_LIBRARY_DIR:-${TILEXR_PREFIX:?set TILEXR_PREFIX or TILEXR_LIBRARY_DIR}/lib64}
test -f "$tilexr_include/tilexr/comm/api.h"
test -f "$tilexr_include/tilexr/comm/udma/device/api.h"
test -f "$tilexr_library/libtile-comm.so"

# NOTE: Omit --cce-disable-vf-stack-reserved-ubuf because Dispatch SIMT VF
# (vf_stage12a_simt) requires default VF UB stack reservation, while all 5 pools fit cleanly.
block_defs=(
    -DDEEP_GEMM_POOLED_BLOCK_M="${POOLED_BLOCK_M:-128}"
    -DDEEP_GEMM_POOLED_BLOCK_N="${POOLED_BLOCK_N:-512}"
)
kernel_flags=(
    -O2 --npu-arch=dav-3510 --cce-aicore-only
    -mllvm -enable-hiipu-vf-loop-unroll
    -mllvm -cce-aicore-dcpreload-args=false
    -Wno-deprecated-declarations -std=c++20
    "${block_defs[@]}"
    -Ideep_gemm/include
    -I"$tilexr_include"
    -I"$sdk/aarch64-linux/asc/include/adv_api"
)
host_flags=(
    -std=c++20 -O2 -Wall -Wextra -Werror
    "${block_defs[@]}"
    -Ideep_gemm/include
    -I"$tilexr_include"
    -I"$sdk/include"
)

echo "=== Compiling full5_stage4_npu.asc (dav-3510, 5 pools zero-overhead) ==="
CCC_OVERRIDE_OPTIONS=+-U__cpp_concepts "$sdk/bin/bisheng" "${kernel_flags[@]}" \
    -c tests/megamoe_pooled/full5_stage4_npu.asc -o "$build_dir/full5.rel.o"

echo "=== Compiling full5_profiled_npu.asc (dav-3510, 5 pools unified profiler) ==="
CCC_OVERRIDE_OPTIONS=+-U__cpp_concepts "$sdk/bin/bisheng" "${kernel_flags[@]}" \
    -c tests/megamoe_pooled/full5_profiled_npu.asc -o "$build_dir/full5_profiled.rel.o"

echo "=== Compiling combine_clock.asc (hardware clock alignment) ==="
CCC_OVERRIDE_OPTIONS=+-U__cpp_concepts "$sdk/bin/bisheng" "${kernel_flags[@]}" \
    -c tests/megamoe_pooled/combine_clock.asc -o "$build_dir/clock.rel.o"

echo "=== Linking full5_distributed.o & full5_distributed_profiled.o ==="
"$sdk/bin/ld.lld" -m aicorelinux -Ttext 0 --no-mmap-output-file \
    "$build_dir/full5.rel.o" "$build_dir/clock.rel.o" -o "$build_dir/full5_distributed.o"
"$sdk/bin/ld.lld" -m aicorelinux -Ttext 0 --no-mmap-output-file \
    "$build_dir/full5_profiled.rel.o" "$build_dir/clock.rel.o" -o "$build_dir/full5_distributed_profiled.o"

echo "=== Compiling full5_distributed_host ==="
"${CXX:-g++}" "${host_flags[@]}" tests/megamoe_pooled/full5_distributed_host.cpp \
    -L"$tilexr_library" -ltile-comm -L"$sdk/lib64" -lascendcl -ldl \
    -Wl,-rpath,"$tilexr_library" -Wl,-rpath,"$sdk/lib64" \
    -o "$build_dir/full5_distributed_host"

echo "Built $build_dir/full5_distributed.o, $build_dir/full5_distributed_profiled.o, and $build_dir/full5_distributed_host"
