#!/usr/bin/env bash
set -euo pipefail

# One-click full-suite build + environment fingerprint + fault-isolated Step 0..5 runner
# for cross-environment comparison on Ascend A5 (dav-3510).
#
# Usage:
#   ./run_full_all.sh --tag <env_label> [--device 0] [--trials 15] [--dg-inc /path/to/deep_gemm/include] [--skip-build] [--force]
#
# Output (under results/<tag>_<timestamp>/):
#   - env_meta.txt         : hostname, npu-smi, CANN/bisheng/g++ versions
#   - step_<k>.csv/.log    : per-step raw outputs (one step failing won't abort other steps)
#   - full_all.csv         : merged full CSV across all succeeded steps
#   - full_all.md          : formatted Markdown report ready for comparison

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TAG="env"
DEVICE=0
TRIALS=15
DG_INC=""
BUILD_DIR="$SCRIPT_DIR/.build"
SKIP_BUILD=0
FORCE_FLAG=""
STEPS=(0 1 2 3 4 5)

while [[ $# -gt 0 ]]; do
    case "$1" in
        --tag)        TAG="$2"; shift 2 ;;
        --device)     DEVICE="$2"; shift 2 ;;
        --trials)     TRIALS="$2"; shift 2 ;;
        --dg-inc)     DG_INC="$2"; shift 2 ;;
        --build-dir)  BUILD_DIR="$2"; shift 2 ;;
        --skip-build) SKIP_BUILD=1; shift ;;
        --force)      FORCE_FLAG="--force"; shift ;;
        --steps)      IFS=',' read -r -a STEPS <<< "$2"; shift 2 ;;
        -h|--help)
            sed -n '3,14p' "$0"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

TS="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="$SCRIPT_DIR/results/${TAG}_${TS}"
mkdir -p -- "$OUT_DIR"

echo "=== [1/4] Recording environment fingerprint -> $OUT_DIR/env_meta.txt ==="
{
    echo "tag=$TAG"
    echo "timestamp=$TS"
    echo "hostname=$(hostname)"
    echo "kernel=$(uname -a)"
    echo "device=$DEVICE"
    echo "trials=$TRIALS"
    echo "ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-UNSET}"
    echo "--- bisheng --version ---"
    "${ASCEND_HOME_PATH:-/usr/local/Ascend/cann-9.2.1}/bin/bisheng" --version 2>&1 || true
    echo "--- g++ --version ---"
    "${CXX:-g++}" --version 2>&1 | head -n 2 || true
    echo "--- npu-smi info ---"
    npu-smi info 2>&1 || true
} > "$OUT_DIR/env_meta.txt"

if [[ "$SKIP_BUILD" -eq 0 ]]; then
    echo "=== [2/4] Building kernel & host runner -> $BUILD_DIR ==="
    if [[ -n "$DG_INC" ]]; then
        bash "$SCRIPT_DIR/build.sh" "$BUILD_DIR" "$DG_INC" 2>&1 | tee "$OUT_DIR/build.log"
    else
        bash "$SCRIPT_DIR/build.sh" "$BUILD_DIR" 2>&1 | tee "$OUT_DIR/build.log"
    fi
else
    echo "=== [2/4] Skipping build (--skip-build) ==="
fi

echo "=== [3/4] Running full suite step-by-step (steps: ${STEPS[*]}) on NPU $DEVICE ==="
MERGED_CSV="$OUT_DIR/full_all.csv"
HEADER_WRITTEN=0
PASSED_STEPS=()
FAILED_STEPS=()

for st in "${STEPS[@]}"; do
    STEP_DIR="$OUT_DIR/step_${st}"
    mkdir -p -- "$STEP_DIR"
    echo "--- Running Step $st (trials=$TRIALS) ---"
    set +e
    python3 "$SCRIPT_DIR/run_suite.py" \
        --build-dir "$BUILD_DIR" \
        --device "$DEVICE" \
        --step "$st" \
        --trials "$TRIALS" \
        --out-dir "$STEP_DIR" \
        $FORCE_FLAG \
        > "$STEP_DIR/stdout.md" 2> "$STEP_DIR/stderr.log"
    rc=$?
    set -e

    if [[ "$rc" -ne 0 ]]; then
        echo "[WARN] Step $st FAILED (rc=$rc). See $STEP_DIR/stderr.log — continuing remaining steps."
        FAILED_STEPS+=("$st")
        continue
    fi

    # Locate generated CSV inside STEP_DIR and append into MERGED_CSV
    STEP_CSV="$(ls -1 "$STEP_DIR"/*.csv 2>/dev/null | head -n 1 || true)"
    if [[ -n "$STEP_CSV" && -s "$STEP_CSV" ]]; then
        if [[ "$HEADER_WRITTEN" -eq 0 ]]; then
            cat "$STEP_CSV" > "$MERGED_CSV"
            HEADER_WRITTEN=1
        else
            tail -n +2 "$STEP_CSV" >> "$MERGED_CSV"
        fi
        PASSED_STEPS+=("$st")
        echo "[OK] Step $st completed -> $(wc -l < "$STEP_CSV") lines"
    else
        echo "[WARN] Step $st produced no CSV. See $STEP_DIR/stderr.log"
        FAILED_STEPS+=("$st")
    fi
done

echo "=== [4/4] Generating merged Markdown report -> $OUT_DIR/full_all.md ==="
if [[ -s "$MERGED_CSV" ]]; then
    python3 - "$MERGED_CSV" "$OUT_DIR/full_all.md" "$TAG" "$DEVICE" "$TRIALS" "${PASSED_STEPS[*]:-none}" "${FAILED_STEPS[*]:-none}" <<'PYEOF'
import csv
import sys
from collections import defaultdict
from pathlib import Path

csv_path, md_path, tag, dev, trials, passed, failed = sys.argv[1:8]
rows_by_step = defaultdict(list)
with open(csv_path, encoding="utf-8") as f:
    for r in csv.DictReader(f):
        rows_by_step[r["step"]].append(r)

cols = [
    ("case_name", "Case"), ("dut_cores", "DUT核"), ("dut_mode", "模式"),
    ("cold_l2", "冷L2"), ("int_probe", "干扰探针"), ("int_cores", "干扰核"),
    ("int_bw_gbps", "干扰实测(GB/s)"), ("dut_p50_us", "p50(us)"),
    ("dut_p95_us", "p95(us)"), ("core_skew_us", "核极差(us)"),
    ("dut_bw_gbps", "DUT带宽(GB/s)"), ("aux_a_us", "AuxA"),
    ("aux_b_us", "AuxB"), ("delta_vs_base_us", "Δ(us)"), ("slowdown_pct", "掉速(%)"),
]

out = [
    f"# Ascend A5 单卡全量访存微基准报告（{tag}）",
    "",
    f"- 环境标签：`{tag}` | 设备：`NPU {dev}` | 每点重复：`trials={trials}`",
    f"- 成功步骤：`{passed}` | 失败步骤：`{failed}`",
    f"- 合并原始 CSV：`{csv_path}`",
    "",
]
for step_name, rows in rows_by_step.items():
    out.append(f"## {step_name}")
    out.append("")
    out.append("| " + " | ".join(lbl for _, lbl in cols) + " |")
    out.append("| " + " | ".join("---" for _ in cols) + " |")
    for r in rows:
        out.append("| " + " | ".join(r.get(k, "") for k, _ in cols) + " |")
    out.append("")

Path(md_path).write_text("\n".join(out), encoding="utf-8")
PYEOF
    echo "DONE!"
    echo "  Env Meta : $OUT_DIR/env_meta.txt"
    echo "  Full CSV : $MERGED_CSV"
    echo "  Full MD  : $OUT_DIR/full_all.md"
    echo "  Passed   : ${PASSED_STEPS[*]:-none}"
    echo "  Failed   : ${FAILED_STEPS[*]:-none}"
else
    echo "ERROR: No steps succeeded; merged CSV is empty. Check logs under $OUT_DIR" >&2
    exit 1
fi
