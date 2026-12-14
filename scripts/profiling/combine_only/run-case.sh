#!/usr/bin/env bash
set -eo pipefail

if [[ $# != 5 ]]; then
    echo "Usage: MEGAMOE_MASTER_ADDR=<node0 address> $0 <result-dir> <node-rank> <case> <port> <domain>" >&2
    exit 2
fi

result=$(realpath -- "$1")
rank=$2
case_name=$3
port=$4
domain=$5
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
master=${MEGAMOE_MASTER_ADDR:?Set MEGAMOE_MASTER_ADDR to the node 0 address}

case "$rank" in
    0|1) ;;
    *) echo "Node rank must be 0 or 1" >&2; exit 2 ;;
esac
case "$case_name" in
    pr3-*) snapshot="$result/pr3-package"; work="$result/pr3-work"; options=() ;;
    sentinel-*) snapshot="$result/sentinel"; work="$result/sentinel-work"; options=(--sentinel) ;;
    *) echo "Unknown case: $case_name" >&2; exit 2 ;;
esac
if [[ $case_name == *-urma ]]; then options+=(--urma); fi

exec 9>/tmp/megamoe-eight-npu.lock
flock -n 9 || { echo "8P lock unavailable" >&2; exit 4; }
for id in {0..7}; do
    occupancy=$(npu-smi info -t proc-mem -i "$id")
    [[ $occupancy == *'No process in device.'* ]] || { echo "NPU $id occupied or unknown" >&2; exit 3; }
done

out="$result/$case_name/node$rank"
mkdir -p "$result/$case_name"
mkdir "$out"
if [[ -n "${MEGAMOE_ENV_FILE:-}" ]]; then
    source "$MEGAMOE_ENV_FILE"
fi
export RANK="$rank" PYTHONPATH="$snapshot:$snapshot/tests" PYTHONUNBUFFERED=1
export DG_JIT_CACHE_DIR="$work/jit"
cd "$snapshot"
echo "Starting $case_name node $rank $(date -u -Is)"
status=0
timeout -k 20s 480s python3 "$script_dir/bench.py" --snapshot "$snapshot" --work "$work" --output "$out" \
    --master "$master" --port "$port" --domain "$domain" --warmups 10 --rounds 30 \
    "${options[@]}" > "$out/run.log" 2>&1 || status=$?
echo "$status" > "$out/exit"
echo "Finished $case_name node $rank status=$status $(date -u -Is)"
if (( status != 0 )); then tail -45 "$out/run.log"; fi
exit "$status"
