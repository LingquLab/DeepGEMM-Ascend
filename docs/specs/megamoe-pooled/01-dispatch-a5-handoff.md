# Dispatch 在 Ascend A5 上的编译与复测

在 `codex/megamoe-pooled-dispatch` 分支的仓库根目录执行。**带 TileXR 头文件编译一次，即可用同一个 `dispatch_snapshot.o` 测单卡、MTE 和 URMA。** 多卡 Host 通过 `--backend` 选择后端。仅测 MTE 时可以省略 TileXR 依赖，见下文。

先在 Linux 或 WSL 运行 `bash tests/megamoe_pooled/run_dispatch.sh`，核对 [Host 回归与验收范围](01-dispatch-validation.md)。A5 集群历史环境为 CANN 9.3.0.P257。保留 `7eac99e` 的固定模式结果作为历史参考。对 Auto 的直接对照应使用同一提交编译的固定模式，保持拓扑、编译参数、路由和计时口径一致。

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
  -Wno-deprecated-declarations -Ideep_gemm/include -I"$ASCEND_HOME_PATH/include" \
  -I"$ASCEND_HOME_PATH/$(uname -m)-linux/asc/include/adv_api" \
  -I"$TILEXR_INSTALL/include" \
  -c tests/megamoe_pooled/dispatch_snapshot.asc -o /tmp/dispatch_snapshot.rel.o
ld.lld -m aicorelinux -Ttext 0 --no-mmap-output-file \
  /tmp/dispatch_snapshot.rel.o -o /tmp/dispatch_snapshot.o

lib="$ASCEND_HOME_PATH/lib64"
comm=(-lhcomm -lc_sec)
if [[ -f "$lib/libhccl.so" ]]; then comm=(-lhccl "${comm[@]}"); fi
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

## 3. EP64 单独验证和计时

8 机各 8 卡，rank 在机内连续编号。启动器每卡启动一个进程，提供 `MASTER_ADDR`、`MASTER_PORT`、`WORLD_SIZE=64`、`RANK`、`LOCAL_RANK` 及 TileXR 通信环境。所有 rank 选择相同的 `MODE`、`PHASE` 和 `DOMAIN`。每次只启动一组，全部退出后再启动下一组，使用独立的 TileXR domain。每轮记录提交、CANN、驱动、TileXR 版本、拓扑和端口分配。

| MODE | 机内 / 跨机 | 预期 |
| --- | --- | --- |
| `mixed` | MTE / URMA | 全程混合 |
| `full` | URMA / URMA | 全程全 URMA，补测 16 核 T=1024 |
| `auto` | 随本轮 BS 选择 / URMA | BS<512 混合，BS≥512 全 URMA |
| `mte` | MTE / MTE | 独立纯写对照 |

### 3.1 每卡执行命令

先设置 `PHASE=trace` 做校验和打点，再设置 `PHASE=msprof` 测无追踪内核。下列示例默认使用 16 个 D AIV、Tmax=1024、E=384、P=6、H=5120、I=2304、F=1。为每次启动设置新的 `RUN_DIR`，避免写入旧结果。

```bash
set -eu
: "${MODE:?mixed/full/auto/mte}" "${PHASE:?trace/msprof}" "${RUN_DIR:?set output path}"
out="$RUN_DIR/$MODE/$PHASE/rank$RANK"
mkdir -p "$out"
case "$MODE" in
  mixed) args=(--backend urma --intra-node mte) ;;
  full)  args=(--backend urma --intra-node urma) ;;
  auto)  args=(--backend urma --intra-node auto --urma-min-bs 512) ;;
  mte)   args=(--backend mte) ;;
  *) exit 2 ;;
esac
if [[ "$MODE" != mte ]]; then
  args+=(--tilexr-prefix "$TILEXR_INSTALL" --tilexr-domain "${DOMAIN:?set domain}")
fi
cmd=(/tmp/dispatch_multirank_host /tmp/dispatch_snapshot.o
     "$MASTER_ADDR" "$MASTER_PORT" "$WORLD_SIZE" "$RANK" "$LOCAL_RANK"
     16 1024 --clock-align 1 --clock-align-lead-us 50000
     --phase "$PHASE" --warmup 10 --iters 20
     --t-list 32,64,128,256,320,384,448,511,512,513,1024,256 "${args[@]}")
case "$PHASE" in
  trace)  "${cmd[@]}" --trace-dir "$out" ;;
  msprof) msprof --ai-core=off --task-time=l0 --output="$out" --application="${cmd[*]}" ;;
  *) exit 2 ;;
esac
```

### 3.2 结果判读

1. `trace` 先做独立逐字节校验。固定模式验证 64、128、1024 三轮，首轮末 rank 为空。Auto 追加 511 验证从全 URMA 切回混合。检查 `[DISPATCH-AUTO]` 及 `[MULTIRANK-VERIFY]` 的 `total_err=0 -> PASS`。随后按列表各采一轮 trace。列表中的 512 和 513 是打点样本，不能据此宣称逐字节校验。rank 0 的 JSON 按 T 命名，末次 256 会覆盖首次，比较两次请保留标准输出。
2. `msprof` 跳过逐字节校验。每档 10 轮预热、20 轮采样。提取 64 个 rank 的 `dispatch_snapshot_kernel` Task Duration，逐档剔除预热，按启动序对齐每轮。分别记录整体 mean、逐轮最慢 rank 的 P50/P95。两次 256 分开统计。Host 日志中的 ACL Event 用于诊断。校时未开启或 missed 非零的结果单列。
3. 用同提交固定模式对照 Auto，核对 511/512/513 边界与 1024→256 回切。结合 FirstRoutedX、DEnd、接收间隙和 SQ 背压判断收益。当前多卡入口复用输入，未提供强制冷 L2 选项。冷缓存另测并记录方法。单卡 `--cold-l2` 结果不能代替多卡冷缓存测量。
4. 将校验、计时和异常记录分开回填 [验证报告](01-dispatch-validation.md)。均衡路由成功仅覆盖本次测试形状。上机前需单独确认极端路由下每个来源发往同一目标的总行数不超过 inbox 容量。
