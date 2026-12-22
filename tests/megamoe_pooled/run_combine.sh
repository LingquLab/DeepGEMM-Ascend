#!/usr/bin/env bash
# Copyright (c) 2026, DeepGEMM Ascend contributors.
# Build CPU protocol replays or the standalone A5 v2 snapshot binary/runner.
set -euo pipefail
cd "$(dirname "$0")/../.."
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
mode=${1:-cpu}
build_dir=$(mktemp -d /tmp/pooled-combine-v2.XXXXXX)
trap 'rm -rf -- "$build_dir"' EXIT
case "$mode" in
    cpu|sanitize)
        flags=("${tuning_flags[@]}" -std=c++20 -Wall -Wextra -Werror -O2)
        if [[ "$mode" == sanitize ]]; then
            flags+=(-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer)
        fi
        "${CXX:-g++}" "${flags[@]}" -Ideep_gemm/include tests/megamoe_pooled/test_combine.cpp -o "$build_dir/replay"
        "$build_dir/replay"
        "${CXX:-g++}" "${flags[@]}" -Ideep_gemm/include tests/megamoe_pooled/test_common_layout.cpp -o "$build_dir/common"
        "$build_dir/common"
        if [[ -n ${TILEXR_SOURCE_DIR:-} ]]; then
            "${CXX:-g++}" "${flags[@]}" -Itests/megamoe_pooled/combine_queue_stubs \
                -isystem "$TILEXR_SOURCE_DIR/include" -isystem "$TILEXR_SOURCE_DIR/tests/udma/unit/stubs" \
                -Ideep_gemm/include tests/megamoe_pooled/test_combine_queue.cpp -o "$build_dir/queue"
            "$build_dir/queue"
        fi
        exit ;;
    compile|device) ;;
    *) echo "usage: $0 cpu|sanitize|compile|device DEVICE" >&2; exit 2 ;;
esac
sdk=${ASCEND_HOME_PATH:?load the target CANN environment first}
tilexr=${TILEXR_INCLUDE_DIR:?set the include directory of the target TileXR build}
compiler_flags=("${tuning_flags[@]}" -O2 --npu-arch=dav-3510 --cce-aicore-only
    -mllvm -enable-hiipu-vf-loop-unroll -mllvm -cce-aicore-dcpreload-args=false
    --cce-disable-vf-stack-reserved-ubuf -Wno-deprecated-declarations -std=c++20
    -Ideep_gemm/include -I"$tilexr" -I"$sdk/aarch64-linux/asc/include/adv_api")
host_flags=("${tuning_flags[@]}")
CCC_OVERRIDE_OPTIONS=+-U__cpp_concepts "$sdk/bin/bisheng" "${compiler_flags[@]}" \
    -c tests/megamoe_pooled/combine_snapshot.asc -o "$build_dir/combine.rel.o"
"$sdk/bin/ld.lld" -m aicorelinux -Ttext 0 --no-mmap-output-file \
    "$build_dir/combine.rel.o" -o "$build_dir/combine.o"
"${CXX:-g++}" -std=c++20 -O2 -Wall -Wextra -Werror "${host_flags[@]}" \
    -Ideep_gemm/include -I"$sdk/include" tests/megamoe_pooled/combine_snapshot_host.cpp \
    -L"$sdk/lib64" -lascendcl -o "$build_dir/runner"
if [[ "$mode" == device ]]; then
    "$build_dir/runner" "$build_dir/combine.o" "${2:?specify an available device}"
fi
