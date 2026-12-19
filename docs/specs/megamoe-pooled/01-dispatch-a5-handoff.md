# Dispatch 在 Ascend A5 上的编译与复测

在 `codex/megamoe-pooled-dispatch` 分支的仓库根目录执行。**带 TileXR 头文件编译一次，即可用同一个 `dispatch_snapshot.o` 测单卡、MTE 和 URMA。** 多卡 Host 通过 `--backend` 选择后端。仅测 MTE 时可以省略 TileXR 依赖，见下文。

本轮已在 WSL x86_64、CANN 9.2.3 下完成 `dav-3510` 编译、链接和 [Host 回归](01-dispatch-validation.md)。A5 集群历史环境为 CANN 9.3.0.P257，本轮尚待实机复测。对照组用 `72a314d`，两组使用相同 CANN、TileXR、编译选项和运行参数。

## 1. 编译

在 Bash 中加载机器上的 CANN 环境并设置 `TILEXR_INSTALL` 为 TileXR 安装根目录。请保留编译器默认的 VF 栈预留。旧命令关闭预留时，CANN 9.2.3 编译 `vf_stage12a_simt` 会报告 `args spill to UB stack higher than the max value: 0`。

```bash
set -e
git rev-parse HEAD
echo "CANN=$ASCEND_HOME_PATH"
command -v bisheng ld.lld g++
test -f "$TILEXR_INSTALL/include/tilexr/comm/udma/device/api.h"
export CCC_OVERRIDE_OPTIONS=+-U__cpp_concepts
bisheng -O2 --npu-arch=dav-3510 --cce-aicore-only -std=c++20 \
  -mllvm -enable-hiipu-vf-loop-unroll -mllvm -cce-aicore-dcpreload-args=false \
  -Wno-deprecated-declarations -Ideep_gemm/include \
  -I"$ASCEND_HOME_PATH/$(uname -m)-linux/asc/include/adv_api" \
  -I"$TILEXR_INSTALL/include" \
  -c tests/megamoe_pooled/dispatch_snapshot.asc -o /tmp/dispatch_snapshot.rel.o
ld.lld -m aicorelinux -Ttext 0 --no-mmap-output-file \
  /tmp/dispatch_snapshot.rel.o -o /tmp/dispatch_snapshot.o

lib="$ASCEND_HOME_PATH/lib64"
comm=(-lhccl)
if [[ ! -f "$lib/libhccl.so" ]]; then comm=(-lhcomm -lc_sec); fi
for runner in dispatch_snapshot_host dispatch_multirank_host; do
  g++ -std=c++20 -O2 -pthread -Ideep_gemm/include -I"$ASCEND_HOME_PATH/include" \
    "tests/megamoe_pooled/$runner.cpp" -L"$lib" -Wl,-rpath,"$lib" \
    -lascendcl "${comm[@]}" -ldl -o "/tmp/$runner"
done
```

仅测 MTE 时删除上面的 `test -f` 和 `-I"$TILEXR_INSTALL/include"` 两行。`transport.hpp` 按头文件是否可见启用 UDMA。URMA 还需要每个节点上的 `$TILEXR_INSTALL/lib64/libtile-comm.so`。将链接后的 `.o` 和 Host 程序放到每个测试节点的相同路径。

## 2. 单卡正确性和计时

```bash
dev=0
obj=/tmp/dispatch_snapshot.o
/tmp/dispatch_snapshot_host "$obj" --verify "$dev"
/tmp/dispatch_snapshot_host "$obj" "$dev" 8 256 6 6 1 10 30 /tmp/dispatch_t256_nd8
/tmp/dispatch_snapshot_host "$obj" "$dev" 8 256 6 6 1 10 30 --cold-l2
python3 deep_gemm/mega/dispatch_pooled_trace.py /tmp/dispatch_t256_nd8.bin \
  --workers 8 --summary-out /tmp/dispatch_t256_nd8.summary.json
```

先确认 `--verify` 全部通过，包括 `B=1` 槽位复用。计时参数顺序为 `device_id N_D T P E F warmup iters [trace_prefix]`。可用 `--sweep "$dev"` 扫描内置形状。Host 在计时后单独采集 trace，比较性能时分开记录冷、热 L2。

## 3. 多卡正确性和计时

每卡启动一个进程，由启动器提供 `MASTER_ADDR`、`MASTER_PORT`、`WORLD_SIZE`、`RANK` 和 `LOCAL_RANK`。`LOCAL_RANK` 在这里是本进程可见的设备编号。所有 rank 使用相同的后端和参数，每轮只运行下面一个 `run_dispatch_case` 调用，上一轮全部退出再切换。示例使用 `N_D=8` 和 `Tmax=256`，复测时可将 `ND` 改为 12 或 16。

```bash
run_dispatch_case() {
  /tmp/dispatch_multirank_host /tmp/dispatch_snapshot.o \
    "$MASTER_ADDR" "$MASTER_PORT" "$WORLD_SIZE" "$RANK" "$LOCAL_RANK" \
    "${ND:-8}" 256 --clock-align 1 --clock-align-lead-us 50000 "$@"
}
run_dispatch_case --backend mte
# run_dispatch_case --backend urma --intra-node mte --tilexr-prefix "$TILEXR_INSTALL" --tilexr-domain 40
# run_dispatch_case --backend urma --intra-node urma --tilexr-prefix "$TILEXR_INSTALL" --tilexr-domain 41
```

- 所有跨卡后端统一走**纯写（Push）+ 提前 Wave-0 + 消费序广度优先波次**：`--backend mte` 走 3-stage 4-row 聚合异步 `MTE2 || MTE3` 写对端 inbox，`--backend urma --intra-node mte` 为机内 MTE 写 + 跨机 TileXR URMA Fast-WQE 写，`--backend urma --intra-node urma` 为全 URMA Fast-WQE 写。
- 先看 rank 0 的 `[MULTIRANK-VERIFY]`，三轮含末 rank 空输入，预期 `total_err=0 -> PASS`。验证拆批和混合路径需覆盖 MTE、URMA+MTE 混合与全 URMA。
- 多卡 Host 扫描不超过 `Tmax` 的 `T=64/128/256`。记录跨 rank 最大耗时的 p50、p95、实际时钟对齐状态和偏差。校时失败会退回 TCP barrier，应分开比较。
- 对比首批可用时间、`RecvInboxWait`、`RecvPayloadCopy` 和 SQ 背压。关注空专家、奇数尾行、跨批续发以及重复轮询。多卡程序通过只能覆盖本次输入实际触发的情况，不能证明出现过 SQ 拆批。
- 回填 [验证报告](01-dispatch-validation.md) 时记录提交、硬件和工具链、拓扑、形状、核数、预热次数、采样次数和计时范围。历史对比见 [A5 基线与差距分析](01-dispatch-a5-gap-and-plan.md)。
