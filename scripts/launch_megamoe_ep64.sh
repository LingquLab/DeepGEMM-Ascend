#!/usr/bin/env bash
# 功能：按参数和固定部署入口是否存在，选择 MegaMoE controller 并转发全部参数。
# 调用关系：TileXR 使用本仓 run_megamoe_ep64.py；其他请求优先使用已部署 wrapper。
# 本脚本通过 exec 交出进程，worker 的启动与退出由选中的 controller 处理。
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
