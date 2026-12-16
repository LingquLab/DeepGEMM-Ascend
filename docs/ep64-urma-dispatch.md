# 原生 EP64 URMA WRITE Dispatch

这是原生HCCL/Hcomm路径的专用入口，与[TileXR通信域入口](tilexr-dispatch.md)区分使用。首次跑通8P/16P请先看[主指南](megamoe/README.md)，不要为了复用参数在较小world上强制此配置。

## 前提

原生`SymmBuffer(..., dispatch_urma_write=True)`要求64 rank，8机各8卡、低延迟、无POD Union映射。owner由全部rank共同创建，`base=owner`的view继承Dispatch配置。HCCL rank graph需提供所需的跨rank UBC_CTP连接；Combine先使用MTE。

所有节点使用同一源码、Host扩展和CANN环境。先确认64张目标卡空闲并持锁，设置有界超时；只停止和清理本轮资源。该路径不由16P的MTE Dispatch功能抽样证明已通过。

## Worker命令

以下为Linux Bash命令。`WORLD_SIZE=8`表示节点数，各机的`RANK`依次为0–7；主节点地址、端口和模型配置一致，输出目录按节点区分：

```bash
cd /path/to/DeepGEMM-Ascend
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export WORLD_SIZE=8
export RANK=0                       # 其他机器依次改为1..7
export MASTER_ADDR='<node0-ip>'
export MASTER_PORT=26901
OUTPUT_DIR=/path/to/results/native-urma-dispatch/node$RANK

flash=(--comm-backend hccl --num-processes 8
  --hidden 5120 --intermediate-hidden 2304 --num-experts 384
  --num-topk 6 --num-shared-experts 1 --num-tokens 1024
  --num-max-tokens-per-rank 1024 --activation-clamp 10
  --routing balanced --low-latency 1 --combine-policy mte
  --out-dtype bfloat16 --clock-align 0 --op-mode full
  --skip-baseline --skip-prof --num-correctness-tests 3)

python3 tests/test_mega_moe.py "${flash[@]}" --dispatch-urma-write \
  --samples-dir "$OUTPUT_DIR"
```

该专用分支保留同输入的MTE参考检查；`--skip-baseline`跳过外部DeepEP参考，不代表跳过此处MTE对照。不能将该语义推广到普通原生full的`--skip-baseline`。

当前集群runner会拒绝非TileXR后端的`--dispatch-urma-write`；本页使用直接worker入口。需要支持脚本内的模型、buffer或trace参数时，先核对[`tests/test_mega_moe.py`](../tests/test_mega_moe.py)和[`csrc/backends/hccl.hpp`](../csrc/backends/hccl.hpp)。

## 正确性与阶段记录

核对全部64 rank的输出、expert counts、重复输入、改变输入、实际执行的URMA路径以及收尾状态。更换源码、端点或路由后重新验证，不复用历史性能数据作为资格证明。

显式增加`--dispatch-phase-dir /path/to/results/phase/node$RANK`可保存独立阶段记录。该格式与融合timer不同，不和旧解码器或`--profile-timer`混用；采集命令和测量窗口应分别保存。计时边界及比较约束见[计时指南](megamoe-clock-align.md)。

一次阶段trace、建链成功或MTE输出匹配都不能独立证明完整URMA吞吐、稳定性和资源回收。失败时关联首个设备错误及实际binary，不将后续barrier/同步超时直接当成kernel根因。
