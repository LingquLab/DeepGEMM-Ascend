#!/usr/bin/env bash
# Run once per container with the same MASTER_ADDR and MASTER_PORT.
set -e
: "${NODE_RANK:?set NODE_RANK to 0..3}" "${MASTER_ADDR:?set MASTER_ADDR}" "${MASTER_PORT:?choose a free port}"
[[ "$NODE_RANK" =~ ^[0-3]$ ]] || exit 2
source /usr/local/Ascend/cann-9.3.0/set_env.sh
export PATH=/usr/local/python3.12.13/bin:$PATH
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/..:${PYTHONPATH:-}" PYTHONDONTWRITEBYTECODE=1
work=$(mktemp -d /dev/shm/mte32.XXXXXXXX)
echo "Output in $work"
export TMPDIR=$work ASCEND_PROCESS_LOG_PATH=$work/log DG_JIT_CACHE_DIR=$work/cache
export HCCL_SOCKET_IFNAME==bond0.700 HCCL_HOST_SOCKET_PORT_RANGE=auto GLOO_SOCKET_IFNAME=bond0.700
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=1
export MTE_BINARY=$work/probe.o
export MTE_TIMINGS_DIR=$work/timings
python3 -c 'import mte_order as m; m.build(m.Path(m.os.environ["TMPDIR"]))'
set -o pipefail
timeout -k 12 170 python3 -m torch.distributed.run --nnodes 4 --nproc-per-node 8 \
    --node-rank "$NODE_RANK" --master-addr "$MASTER_ADDR" --master-port "$MASTER_PORT" \
    mte_order.py --lanes 16 --rounds 512 --modes C1 FAN1 FAN8 FAN16 2>&1 | tee "$work/run.log"
