#!/usr/bin/env bash
# Run the same command on each node with distinct NODE_RANK and a shared MASTER_ADDR.
# Usage: run_pooled_1024.sh M128_DIR M256_DIR [DEV_M128_DIR] [--dry-run]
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
nodes=${NNODES:-1}
if [[ $nodes != 1 ]]; then
    : "${MASTER_ADDR:?set rank-zero IPv4 for multi-host runs}" "${NODE_RANK:?set the node index}"
fi
port=${MASTER_PORT:-39300}
logs=${LOG_DIR:-"$1/logs-1024-${nodes}n-${NODE_RANK:-0}"}
run_case() {
    local name=$1 build=$2
    shift 2
    echo "=== $name ==="
    python3 "$here/run_full5_distributed.py" --build-dir "$build" --log-dir "$logs/$name" \
        --nnodes "$nodes" --node-rank "${NODE_RANK:-0}" --local-ranks 8 \
        --master-addr "${MASTER_ADDR:-127.0.0.1}" --master-port "$port" \
        --tokens 1024 --hidden 5120 --intermediate 2304 --local-experts 6 --topk 6 --shared 1 \
        --cold-l2 1 --clock-align 1 --verify 1 --iterations "${ITERATIONS:-12}" --warmup 1 \
        --timeout "${TIMEOUT:-180}" "${extra[@]}" "$@"
    port=$((port + 1))
}

split=(--split32 1 --intra-node urma --combine-intra mesh --send-order flat)
run_case m128-mixed "$1" "${split[@]}" --qp-ports mixed --combine-ready-ring 1
run_case m128-unified "$1" "${split[@]}" --qp-ports mixed --combine-ready-ring 1 --wsg-unified 1
run_case m128-no-ring "$1" "${split[@]}" --qp-ports mixed --combine-ready-ring 0
# On a single node this checks the allocation only. CLOS payload needs multiple nodes.
run_case m128-six "$1" "${split[@]}" --qp-ports six --combine-ready-ring 1
run_case m256-mixed "$2" "${split[@]}" --qp-ports mixed --combine-ready-ring 1
run_case m256-unified "$2" "${split[@]}" --qp-ports mixed --combine-ready-ring 1 --wsg-unified 1

# The dev binary lacks Split32 on 8P/16P. Compare both revisions on independent pools.
if [[ -n ${3:-} ]]; then
    control=(--intra-node mte --combine-intra mte --qp-ports six
             --combine-fast-finish 0 --combine-fast-send 0 --combine-prebuild 0)
    run_case dev-m128 "$3" "${control[@]}"
    run_case independent-m128 "$1" "${control[@]}" --combine-ready-ring 1
fi
