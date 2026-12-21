#!/usr/bin/env bash
# Copyright (c) 2026, DeepGEMM Ascend contributors.
# Build the C-only kernel/native TileXR Host runner, or check portable fixtures.
set -euo pipefail
repo_dir=$(cd -- "$(dirname -- "$0")/../.." && pwd)
cd "$repo_dir"
batch=${COMBINE_WQE_BATCH:-32}
case "$batch" in
    32|64) ;;
    *) echo "COMBINE_WQE_BATCH must be 32 or 64" >&2; exit 2 ;;
esac
r3=${COMBINE_R3:-1}
m2=${COMBINE_M2:-0}
if [[ ! $r3 =~ ^[01]$ || ! $m2 =~ ^[01]$ ]]; then
    echo "COMBINE_R3 and COMBINE_M2 must be 0 or 1" >&2
    exit 2
fi
variant_flags=("-DDEEP_GEMM_COMBINE_WQE_BATCH=$batch" "-DDEEP_GEMM_COMBINE_R3=$r3" "-DDEEP_GEMM_COMBINE_M2=$m2")
for switch in F1 S6 B4; do
    variable="COMBINE_$switch"
    value=${!variable:-0}
    if [[ ! $value =~ ^[01]$ ]]; then
        echo "$variable must be 0 or 1" >&2
        exit 2
    fi
    variant_flags+=("-DDEEP_GEMM_COMBINE_$switch=$value")
done
mode=${1:-build}
case "$mode" in
    cpu|sanitize)
        check_dir=$(mktemp -d /tmp/pooled-combine-distributed.XXXXXX)
        trap 'rm -rf -- "$check_dir"' EXIT
        flags=("${variant_flags[@]}" -std=c++20 -O2 -Wall -Wextra -Werror)
        if [[ "$mode" == sanitize ]]; then
            flags+=(-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer)
        fi
        "${CXX:-g++}" "${flags[@]}" -Ideep_gemm/include \
            tests/megamoe_pooled/test_combine_distributed.cpp -o "$check_dir/fixtures"
        "$check_dir/fixtures"
        "${CXX:-g++}" "${flags[@]}" -pthread -Ideep_gemm/include \
            tests/megamoe_pooled/test_combine_clock.cpp -o "$check_dir/clock"
        "$check_dir/clock"
        if [[ "$mode" == cpu ]]; then
            python3 -m unittest discover -s tests/megamoe_pooled -p test_combine_launcher.py -v
            python3 tests/megamoe_pooled/test_combine_variants.py -v
        fi
        exit ;;
    build) ;;
    *) echo "usage: $0 build [BUILD_DIR] | cpu | sanitize" >&2; exit 2 ;;
esac
case "${COMBINE_TRACE:-0}" in
    0) build_name=pooled_combine ;;
    1) build_name=pooled_combine_trace ;;
    light) build_name=pooled_combine_light ;;
    *) echo "COMBINE_TRACE must be 0, 1 or light" >&2; exit 2 ;;
esac
build_dir=${2:-"$repo_dir/.build/$build_name"}
mkdir -p -- "$build_dir"
build_dir=$(cd -- "$build_dir" && pwd)
sdk=${ASCEND_HOME_PATH:?load the target CANN environment first}
tilexr_include=${TILEXR_INCLUDE_DIR:-${TILEXR_PREFIX:?set TILEXR_PREFIX or TILEXR_INCLUDE_DIR}/include}
tilexr_library=${TILEXR_LIBRARY_DIR:-${TILEXR_PREFIX:?set TILEXR_PREFIX or TILEXR_LIBRARY_DIR}/lib64}
test -f "$tilexr_include/tilexr/comm/api.h"
test -f "$tilexr_library/libtile-comm.so"
kernel_flags=("${variant_flags[@]}" -O2 --npu-arch=dav-3510 --cce-aicore-only
    -mllvm -enable-hiipu-vf-loop-unroll -mllvm -cce-aicore-dcpreload-args=false
    --cce-disable-vf-stack-reserved-ubuf -Wno-deprecated-declarations -std=c++20
    -Ideep_gemm/include -I"$tilexr_include" -I"$sdk/aarch64-linux/asc/include/adv_api")
host_flags=("${variant_flags[@]}" -std=c++20 -O2 -Wall -Wextra -Werror -Ideep_gemm/include -I"$tilexr_include" -I"$sdk/include")
if [[ -n ${COMBINE_SLICE_CHANNELS:-} ]]; then
    kernel_flags+=(-DDEEP_GEMM_COMBINE_SLICE_CHANNELS="$COMBINE_SLICE_CHANNELS")
    host_flags+=(-DDEEP_GEMM_COMBINE_SLICE_CHANNELS="$COMBINE_SLICE_CHANNELS")
fi
if [[ ${COMBINE_TRACE:-0} != 0 ]]; then
    kernel_flags+=(-DDEEP_GEMM_COMBINE_TRACE=1)
    host_flags+=(-DDEEP_GEMM_COMBINE_TRACE=1)
    if [[ $COMBINE_TRACE == light ]]; then
        kernel_flags+=(-DDEEP_GEMM_COMBINE_TRACE_LIGHT=1)
        host_flags+=(-DDEEP_GEMM_COMBINE_TRACE_LIGHT=1)
    fi
fi
CCC_OVERRIDE_OPTIONS=+-U__cpp_concepts "$sdk/bin/bisheng" "${kernel_flags[@]}" \
    -c tests/megamoe_pooled/combine_snapshot.asc -o "$build_dir/combine.rel.o"
CCC_OVERRIDE_OPTIONS=+-U__cpp_concepts "$sdk/bin/bisheng" "${kernel_flags[@]}" \
    -c tests/megamoe_pooled/combine_clock.asc -o "$build_dir/clock.rel.o"
"$sdk/bin/ld.lld" -m aicorelinux -Ttext 0 --no-mmap-output-file \
    "$build_dir/combine.rel.o" "$build_dir/clock.rel.o" -o "$build_dir/combine.o"
"${CXX:-g++}" "${host_flags[@]}" tests/megamoe_pooled/combine_distributed_host.cpp \
    -L"$tilexr_library" -ltile-comm -L"$sdk/lib64" -lascendcl -ldl \
    -Wl,-rpath,"$tilexr_library" -Wl,-rpath,"$sdk/lib64" \
    -o "$build_dir/combine_distributed_host"
echo "Built $build_dir/combine.o and $build_dir/combine_distributed_host"
