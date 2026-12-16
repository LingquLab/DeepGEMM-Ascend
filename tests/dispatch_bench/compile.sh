#!/usr/bin/env bash
# 从仓库根目录运行，只实例化测试 kernel，不访问 NPU。
set -eu
export tilexr="$1" out="$2"
mkdir -p "$out"
one() {
    local label=$1 src="$out/$1.asc" obj="$out/$1"
    if [[ $label == w* ]]; then
        cat > "$src" <<EOF
#define DEEP_GEMM_DISPATCH_TILEXR 1
#include <deep_gemm/ep64_dispatch/dispatch_probe.hpp>
static void __instantiate() { auto p = reinterpret_cast<void*>(&deep_gemm::ep64_dispatch::probe::run<${label:1}>); }
EOF
    else
        cat > "$src" <<EOF
#define DG_DISPATCH_RETIRE_MODE ${label:1}
#define DEEP_GEMM_DISPATCH_TILEXR 1
#define DEEP_GEMM_TILEXR_OP_MODE 0
#define DEEP_GEMM_COMBINE_TILEXR 1
#define DEEP_GEMM_COMBINE_URMA_PORT_MODE 8
#include <deep_gemm/ep64_dispatch/mega_moe.hpp>
static void __instantiate() { auto p = reinterpret_cast<void*>(&deep_gemm::ep64_dispatch::mega_moe_impl<32,192,1,256,6,5120,2304,true,0,bfloat16_t,false,true,true,2,true,false,false,false,true,true,true,true,true,true,true,6,64,5120,false>); }
EOF
    fi
    bisheng -O2 --npu-arch=dav-3510 --cce-aicore-only -mllvm -enable-hiipu-vf-loop-unroll \
        -mllvm -cce-aicore-dcpreload-args=false --cce-disable-vf-stack-reserved-ubuf -std=c++17 \
        -I"$ASCEND_HOME_PATH/x86_64-linux/asc/include/adv_api" -Ideep_gemm/include -I"$tilexr" \
        -c "$src" -o "$obj.rel.o" >"$obj.log" 2>&1 || { head -16 "$obj.log"; return 1; }
    ld.lld -m aicorelinux -Ttext 0 --no-mmap-output-file "$obj.rel.o" -o "$obj.o" && echo "PASS $label"
}
export -f one
printf '%s\n' w0 w1 w2 w3 w4 w5 w6 r0 r1 r2 | xargs -n1 -P4 bash -c 'one "$1"' _
