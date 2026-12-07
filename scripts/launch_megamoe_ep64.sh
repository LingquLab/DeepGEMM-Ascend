#!/usr/bin/env bash
set -euo pipefail
scripts=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# 显式 TileXR 后端使用本仓入口，不进入只支持原生后端的已部署 wrapper。
previous=''
for option in "$@"; do
    if [[ $option == --comm-backend=tilexr || ( $previous == --comm-backend && $option == tilexr ) ]]; then
        exec python3 "$scripts/run_megamoe_ep64.py" "$@"
    fi
    previous=$option
done
if [[ -x /opt/deepgemm-ep64/bin/python3 && -f /opt/deepgemm-ep64/etc/worker-env.sh ]]; then
    exec /usr/bin/python3 -B "$scripts/run_deployed_megamoe_ep64.py" "$@"
fi
exec python3 "$scripts/run_megamoe_ep64.py" "$@"
