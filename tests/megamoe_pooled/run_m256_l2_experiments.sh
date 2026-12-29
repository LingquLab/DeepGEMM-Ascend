#!/usr/bin/env bash
# Copyright (c) 2026, DeepGEMM Ascend contributors.
# End-to-end build & benchmark harness for:
#   - Experiment 1: M128xN512 vs Scheme A (2xM128->M256xN256) vs Native M256xN256
#                   (duration, AIC utilization, valid-row efficiency, ColdL2/HotL2)
#   - Experiment 2: Dual-Half L2 Affinity + Zero-Bubble Elastic Scheduling 4-way ablation
#                   (baseline vs strict vs elastic vs elastic-win) across balanced/skewed/single-hot
#   - Full5 (D+W+G+S+C): build both M128xN512 and Native M256xN256 distributed binaries
#
# Usage:
#   bash tests/megamoe_pooled/run_m256_l2_experiments.sh cpu
#   bash tests/megamoe_pooled/run_m256_l2_experiments.sh build
#   bash tests/megamoe_pooled/run_m256_l2_experiments.sh smoke [DEV_ID]
#   bash tests/megamoe_pooled/run_m256_l2_experiments.sh exp1 [DEV_ID]
#   bash tests/megamoe_pooled/run_m256_l2_experiments.sh exp2 [DEV_ID]
#   bash tests/megamoe_pooled/run_m256_l2_experiments.sh all [DEV_ID]
#   bash tests/megamoe_pooled/run_m256_l2_experiments.sh build-full5
set -euo pipefail

repo_dir=$(cd -- "$(dirname -- "$0")/../.." && pwd)
cd "$repo_dir"

cmd=${1:-help}
dev_id=${2:-0}
build_root=${BUILD_ROOT:-"$repo_dir/.build/m256_l2"}
out_dir=${OUT_DIR:-"$build_root/results_$(date +%Y%m%d_%H%M%S)"}
gmm_opt=${GMM_OPT:-737}
pool_map=${POOL_MAP:-paired}
warmup=${WARMUP:-10}
iters=${ITERS:-30}

build_wgs_variant() {
    local tag=$1
    local bm=$2
    local bn=$3
    local dir="$build_root/$tag"
    mkdir -p -- "$dir"

    local sdk=${ASCEND_HOME_PATH:?load the target CANN environment first (ASCEND_HOME_PATH)}
    # NOTE: Omit --cce-disable-vf-stack-reserved-ubuf so 1-warp SIMT VFs in
    # weights/engine.hpp and gmm/gmm_scheduler.hpp retain default UB stack reservation.
    local kflags=(
        -O2 --npu-arch=dav-3510 --cce-aicore-only
        -mllvm -enable-hiipu-vf-loop-unroll
        -mllvm -cce-aicore-dcpreload-args=false
        -Wno-deprecated-declarations -std=c++20
        -DDEEP_GEMM_POOLED_BLOCK_M="${bm}u"
        -DDEEP_GEMM_POOLED_BLOCK_N="${bn}u"
        -Ideep_gemm/include
        -I"$sdk/aarch64-linux/asc/include/adv_api"
    )
    local hflags=(
        -std=c++20 -O2 -Wall -Wextra -Werror
        -DDEEP_GEMM_POOLED_BLOCK_M="${bm}u"
        -DDEEP_GEMM_POOLED_BLOCK_N="${bn}u"
        -Ideep_gemm/include
        -I"$sdk/include"
    )

    echo "=== Building WGS [$tag: M${bm}xN${bn}] in $dir ==="
    CCC_OVERRIDE_OPTIONS=+-U__cpp_concepts "$sdk/bin/bisheng" "${kflags[@]}" \
        -c tests/megamoe_pooled/wgs_ep64_bench.asc -o "$dir/wgs_bench.rel.o"
    "$sdk/bin/ld.lld" -m aicorelinux -Ttext 0 --no-mmap-output-file \
        "$dir/wgs_bench.rel.o" -o "$dir/wgs_bench.o"

    CCC_OVERRIDE_OPTIONS=+-U__cpp_concepts "$sdk/bin/bisheng" "${kflags[@]}" \
        -c tests/megamoe_pooled/wgs_ep64_profiled.asc -o "$dir/wgs_prof.rel.o"
    "$sdk/bin/ld.lld" -m aicorelinux -Ttext 0 --no-mmap-output-file \
        "$dir/wgs_prof.rel.o" -o "$dir/wgs_prof.o"

    "${CXX:-g++}" "${hflags[@]}" tests/megamoe_pooled/wgs_ep64_host.cpp \
        -L"$sdk/lib64" -lascendcl -Wl,-rpath,"$sdk/lib64" \
        -o "$dir/wgs_host"
    echo "Built $dir/{wgs_bench.o,wgs_prof.o,wgs_host}"
}

run_one_wgs() {
    local variant=$1      # m128n512 | m256n256 (Scheme A) | native_m256n256
    local l2_mode=$2      # baseline | strict | elastic | elastic-win
    local route=$3        # balanced | skewed | single-hot
    local tokens=$4
    local verify=$5
    local wu=$6
    local it=$7
    local log_file=$8
    local prof_sub=$9

    local dir
    if [[ "$variant" == "native_m256n256" ]]; then
        dir="$build_root/wgs_native_m256n256"
    else
        dir="$build_root/wgs_m128n512"
    fi

    local bslots=76
    if (( tokens > 1024 )); then
        bslots=136
    fi

    local extra_prof=()
    if [[ -n "$prof_sub" ]]; then
        mkdir -p -- "$prof_sub"
        extra_prof=(--profile-dir "$prof_sub")
    fi

    echo ">>> RUN variant=$variant l2=$l2_mode route=$route T=$tokens B=$bslots dev=$dev_id" | tee -a "$log_file"
    "$dir/wgs_host" \
        --bench-bin "$dir/wgs_bench.o" \
        --prof-bin "$dir/wgs_prof.o" \
        --device "$dev_id" \
        --tokens "$tokens" \
        --experts 384 --ranks 64 --topk 6 --shared 1 \
        --hidden 5120 --intermediate 2304 \
        --block-slots "$bslots" \
        --ng 32 --nw 16 --ns 16 \
        --pool-map "$pool_map" \
        --gmm-opt "$gmm_opt" \
        --gmm-tile "$variant" \
        --l2-mode "$l2_mode" \
        --route "$route" \
        --verify "$verify" \
        --warmup "$wu" \
        --iters "$it" \
        "${extra_prof[@]}" 2>&1 | tee -a "$log_file"
}

summarize_log() {
    local log_file=$1
    local title=$2
    python3 - "$log_file" "$title" <<'PY'
import re, sys
log_path, title = sys.argv[1], sys.argv[2]
text = open(log_path, encoding="utf-8", errors="replace").read()

bench_re = re.compile(
    r"WGS_BENCH .*?gmm_tile=(\S+).*?mode=(ColdL2|HotL2)\s+mean(?:_us)?=([\d.]+)\s+p50(?:_us)?=([\d.]+)"
)
util_re = re.compile(
    r"WGS_L2_UTIL mode=(ColdL2|HotL2) blockM=(\d+) blockN=(\d+) gmm_tile=(\S+) "
    r"l2_mode=(\S+) route=(\S+) acl_us=([\d.]+) g_wall_us=([\d.]+) "
    r"aic_util_pct=([\d.]+) row_eff_pct=([\d.]+) dom0_busy_us=([\d.]+) "
    r"dom1_busy_us=([\d.]+) half_skew_us=([\d.]+) local_rt=(\d+) "
    r"cross_rt=(\d+) cross_pct=([\d.]+)% sh_steals=(\d+)"
)
run_re = re.compile(r">>> RUN variant=(\S+) l2=(\S+) route=(\S+) T=(\d+)")

cur = None
rows = []
bench_map = {}
for line in text.splitlines():
    m = run_re.search(line)
    if m:
        cur = m.groups()
        bench_map[cur] = {}
        continue
    if cur is None:
        continue
    bm = bench_re.search(line)
    if bm:
        _, mode, mean_us, p50_us = bm.groups()
        bench_map[cur][mode] = (mean_us, p50_us)
        continue
    um = util_re.search(line)
    if um:
        (mode, bm_v, bn_v, tile, l2m, route, acl_us, g_wall, aic_u, row_eff,
         d0, d1, skew, loc_rt, crs_rt, crs_pct, sh_st) = um.groups()
        b_mean, b_p50 = bench_map.get(cur, {}).get(mode, ("-", "-"))
        rows.append((cur[3], tile, l2m, route, mode, b_mean, b_p50, g_wall, aic_u, row_eff, d0, d1, skew, f"{crs_rt}/{int(loc_rt)+int(crs_rt)} ({crs_pct}%)", sh_st))

print(f"\n### {title}\n")
print("| T | Variant | L2 Mode | Route | L2 | Bench mean (us) | Bench p50 (us) | GMM wall (us) | AIC util (%) | Row eff (%) | D0 busy | D1 busy | Skew (us) | Cross-half tiles | Sh steals |")
print("|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|")
for r in rows:
    print("| " + " | ".join(r) + " |")
PY
}

case "$cmd" in
    cpu)
        echo "=== Host CPU verification (M128xN512 + Native M256xN256 + Full5 + Combine) ==="
        g++ -std=c++20 -O2 -pthread -Wall -Wextra -Werror -Ideep_gemm/include \
            tests/megamoe_pooled/test_m256_l2_elastic_cpu.cpp -o /tmp/test_elastic_m128
        /tmp/test_elastic_m128

        g++ -std=c++20 -O2 -pthread -Wall -Wextra -Werror \
            -DDEEP_GEMM_POOLED_BLOCK_M=256u -DDEEP_GEMM_POOLED_BLOCK_N=256u \
            -Ideep_gemm/include tests/megamoe_pooled/test_m256_l2_elastic_cpu.cpp -o /tmp/test_elastic_m256
        /tmp/test_elastic_m256

        g++ -std=c++20 -O2 -pthread -Wall -Wextra -Werror -Ideep_gemm/include \
            tests/megamoe_pooled/test_full5_cpu.cpp -o /tmp/test_full5_m128
        /tmp/test_full5_m128

        g++ -std=c++20 -O2 -pthread -Wall -Wextra -Werror \
            -DDEEP_GEMM_POOLED_BLOCK_M=256u -DDEEP_GEMM_POOLED_BLOCK_N=256u \
            -Ideep_gemm/include tests/megamoe_pooled/test_full5_cpu.cpp -o /tmp/test_full5_m256
        /tmp/test_full5_m256

        bash tests/megamoe_pooled/run_combine.sh cpu
        echo "ALL CPU verification suites PASSED."
        ;;

    build)
        build_wgs_variant wgs_m128n512 128 512
        build_wgs_variant wgs_native_m256n256 256 256
        ;;

    build-full5)
        echo "=== Building Full5 M128xN512 ==="
        bash tests/megamoe_pooled/run_full5_distributed.sh build "$build_root/full5_m128n512"
        echo "=== Building Full5 Native M256xN256 ==="
        BLOCK_M=256 BLOCK_N=256 bash tests/megamoe_pooled/run_full5_distributed.sh build "$build_root/full5_native_m256n256"
        ;;

    smoke)
        mkdir -p -- "$out_dir"
        log="$out_dir/smoke.log"
        : > "$log"
        for variant in m128n512 m256n256 native_m256n256; do
            for l2m in baseline strict elastic elastic-win; do
                run_one_wgs "$variant" "$l2m" balanced 256 1 2 5 "$log" ""
            done
            run_one_wgs "$variant" elastic-win skewed 1024 1 2 5 "$log" ""
            run_one_wgs "$variant" elastic-win single-hot 1024 1 2 5 "$log" ""
        done
        summarize_log "$log" "Smoke Verification Summary (dev=$dev_id)" | tee "$out_dir/smoke_summary.md"
        ;;

    exp1)
        mkdir -p -- "$out_dir"
        log="$out_dir/exp1_m128_vs_m256.log"
        : > "$log"
        for route in balanced skewed single-hot; do
            for T in 128 256 512 1024 2048; do
                for variant in m128n512 m256n256 native_m256n256; do
                    run_one_wgs "$variant" elastic "$route" "$T" 1 "$warmup" "$iters" "$log" \
                        "$out_dir/prof_exp1_${route}_T${T}_${variant}"
                done
            done
        done
        summarize_log "$log" "Experiment 1: M128xN512 vs Scheme A M256xN256 vs Native M256xN256" \
            | tee "$out_dir/exp1_summary.md"
        ;;

    exp2)
        mkdir -p -- "$out_dir"
        log="$out_dir/exp2_l2_elastic.log"
        : > "$log"
        for variant in m128n512 m256n256 native_m256n256; do
            for route in balanced skewed single-hot; do
                for l2m in baseline strict elastic elastic-win; do
                    run_one_wgs "$variant" "$l2m" "$route" 1024 1 "$warmup" "$iters" "$log" \
                        "$out_dir/prof_exp2_${variant}_${route}_${l2m}"
                done
            done
        done
        # Arbitrary small-M & large-M boundary checks under skewed/single-hot
        for T in 256 2048; do
            for variant in m128n512 native_m256n256; do
                for l2m in baseline strict elastic-win; do
                    run_one_wgs "$variant" "$l2m" single-hot "$T" 1 "$warmup" "$iters" "$log" ""
                done
            done
        done
        summarize_log "$log" "Experiment 2: Dual-Half L2 Affinity & Zero-Bubble Elastic Scheduling Ablation" \
            | tee "$out_dir/exp2_summary.md"
        ;;

    all)
        bash "$0" build
        OUT_DIR="$out_dir" bash "$0" smoke "$dev_id"
        OUT_DIR="$out_dir" bash "$0" exp1 "$dev_id"
        OUT_DIR="$out_dir" bash "$0" exp2 "$dev_id"
        echo "ALL experiments completed. Results in: $out_dir"
        ;;

    *)
        echo "Usage: $0 {cpu|build|build-full5|smoke [DEV]|exp1 [DEV]|exp2 [DEV]|all [DEV]}" >&2
        exit 2
        ;;
esac
