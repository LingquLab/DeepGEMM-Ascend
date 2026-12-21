#!/usr/bin/env bash
# Copyright (c) 2026, DeepGEMM Ascend contributors.
# Build the C-only kernel/native TileXR Host runner, or check portable fixtures.
set -euo pipefail
repo_dir=$(cd -- "$(dirname -- "$0")/../.." && pwd)
cd "$repo_dir"
tuning_flags=()
for setting in SEND_WORKERS SLICE_CHANNELS; do
    variable="COMBINE_$setting"
    value=${!variable:-0}
    if [[ ! $value =~ ^(0|[1-9][0-9]*)$ || ${#value} -gt 10 || $value -gt 4294967295 ]]; then
        echo "$variable must be an unsigned 32-bit integer" >&2
        exit 2
    fi
    tuning_flags+=("-DDEEP_GEMM_COMBINE_$setting=$value")
done
case "${COMBINE_I5:-0}" in
    0) ;;
    1) tuning_flags+=(-DDEEP_GEMM_COMBINE_I5=1) ;;
    *) echo "COMBINE_I5 must be 0 or 1" >&2; exit 2 ;;
esac
mode=${1:-build}
case "$mode" in
    cpu|sanitize)
        check_dir=$(mktemp -d /tmp/pooled-combine-distributed.XXXXXX)
        trap 'rm -rf -- "$check_dir"' EXIT
        flags=("${tuning_flags[@]}" -std=c++20 -O2 -Wall -Wextra -Werror)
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
            python3 tests/megamoe_pooled/test_combine_profile.py -v
        fi
        exit ;;
    build) ;;
    *) echo "usage: $0 build [BUILD_DIR] | cpu | sanitize" >&2; exit 2 ;;
esac
case "${COMBINE_TRACE:-0}" in
    0) build_name=pooled_combine ;;
    1) build_name=pooled_combine_trace ;;
    light) build_name=pooled_combine_light ;;
    d7|d7-token) build_name=pooled_combine_$COMBINE_TRACE ;;
    *) echo "COMBINE_TRACE must be 0, 1, light, d7 or d7-token" >&2; exit 2 ;;
esac
if [[ ${COMBINE_I5:-0} == 1 ]]; then build_name+=_i5; fi
build_dir=${2:-"$repo_dir/.build/$build_name"}
mkdir -p -- "$build_dir"
build_dir=$(cd -- "$build_dir" && pwd)
sdk=${ASCEND_HOME_PATH:?load the target CANN environment first}
tilexr_include=${TILEXR_INCLUDE_DIR:-${TILEXR_PREFIX:?set TILEXR_PREFIX or TILEXR_INCLUDE_DIR}/include}
tilexr_library=${TILEXR_LIBRARY_DIR:-${TILEXR_PREFIX:?set TILEXR_PREFIX or TILEXR_LIBRARY_DIR}/lib64}
test -f "$tilexr_include/tilexr/comm/api.h"
test -f "$tilexr_library/libtile-comm.so"
kernel_flags=("${tuning_flags[@]}" -O2 --npu-arch=dav-3510 --cce-aicore-only
    -mllvm -enable-hiipu-vf-loop-unroll -mllvm -cce-aicore-dcpreload-args=false
    --cce-disable-vf-stack-reserved-ubuf -Wno-deprecated-declarations -std=c++20
    -Ideep_gemm/include -I"$tilexr_include" -I"$sdk/aarch64-linux/asc/include/adv_api")
host_flags=("${tuning_flags[@]}" -std=c++20 -O2 -Wall -Wextra -Werror -Ideep_gemm/include -I"$tilexr_include" -I"$sdk/include")
if [[ ${COMBINE_TRACE:-0} != 0 ]]; then
    kernel_flags+=(-DDEEP_GEMM_COMBINE_TRACE=1)
    host_flags+=(-DDEEP_GEMM_COMBINE_TRACE=1)
    trace_flags=()
    if [[ $COMBINE_TRACE == light || $COMBINE_TRACE == d7* ]]; then
        trace_flags+=(-DDEEP_GEMM_COMBINE_TRACE_LIGHT=1)
    fi
    if [[ $COMBINE_TRACE == d7* ]]; then
        trace_flags+=(-DDEEP_GEMM_COMBINE_D7=1)
    fi
    if [[ $COMBINE_TRACE == d7-token ]]; then
        trace_flags+=(-DDEEP_GEMM_COMBINE_D7_TOKEN=1)
    fi
    kernel_flags+=("${trace_flags[@]}")
    host_flags+=("${trace_flags[@]}")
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
