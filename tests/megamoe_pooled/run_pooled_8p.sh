#!/usr/bin/env bash
# Copyright (c) 2026, DeepGEMM Ascend contributors.
# Usage: run_pooled_8p.sh M128_DIR M256_DIR [DEV_M128_DIR] [--dry-run]
# Build each directory with run_full5_distributed.sh from the corresponding checkout.
# The dev host must load its own device object because RunConfig changed.
set -euo pipefail

extra=()
if [[ ${!#} == --dry-run ]]; then
    extra+=(--dry-run)
    set -- "${@:1:$#-1}"
fi
if (( $# < 2 || $# > 3 )); then
    echo "usage: $0 M128_DIR M256_DIR [DEV_M128_DIR] [--dry-run]" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
m128=$1
m256=$2
baseline=${3:-}
port=${MASTER_PORT:-38300}
logs=${LOG_DIR:-"$m128/8p-logs"}

# Single-node 16D+16C control. Keep both builds on the same Combine path.
# These three overrides isolate WSG and the ready ring from a dev C timeout.
control=(--combine-fast-finish 0 --combine-fast-send 0 --combine-prebuild 0)
run_case() {
    local name=$1 build=$2
    shift 2
    echo "=== $name ==="
    python3 "$here/run_full5_distributed.py" --build-dir "$build" --log-dir "$logs/$name" \
        --nnodes 1 --local-ranks 8 --master-port "$port" --intra-node mte --combine-intra mte \
        --verify 1 --iterations "${ITERATIONS:-9}" --warmup 1 --timeout "${TIMEOUT:-180}" \
        "${control[@]}" "${extra[@]}" "$@"
    port=$((port + 1))
}

for tokens in 128 256; do
    if [[ -n $baseline ]]; then
        run_case "dev-$tokens" "$baseline" --tokens "$tokens"
    fi
    run_case "spsc-$tokens" "$m128" --tokens "$tokens" --combine-ready-ring 1
    run_case "unified-$tokens" "$m128" --tokens "$tokens" --combine-ready-ring 1 --wsg-unified 1
done
run_case paced "$m128" --tokens 128 --w-rotate 0 --w-pace-flags 1393 --w-pace-cyc 546
run_case m256-rms "$m256" --tokens 256 --topk 8 --fp32 --rms --wsg-unified 1
run_case empty-last "$m128" --tokens 64 --route empty-last --shared 0 --combine-ready-ring 0 --wsg-unified 1
