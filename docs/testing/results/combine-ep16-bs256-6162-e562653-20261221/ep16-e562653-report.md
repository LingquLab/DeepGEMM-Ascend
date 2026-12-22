# pod3 .61/.62 EP16 复测：e562653

七组配置全部通过。本批固定负载下，**10 Send + 6 Reduce 最快**：plain P50 为 **184.465 μs**，比 8+8 低 **2.22%**。12+4 为 **193.879 μs**，比 8+8 高 **2.77%**。

## 环境与统计口径

- 分支：`codex/megamoe-pooled-combine`；准确提交：`e562653e08e617d60de3538bc542fd0b25655206`。14 个文件，新增 613 行、删除 25 行。
- 节点：`7.248.102.61`、`7.248.102.62`，各 8 张 Ascend950DT。实际使用 CANN 9.2.0 和既有 `/home/cyj/combine32-compare/install` SDK，两端对应二进制哈希一致。
- EP16，BS256/rank（全局 4096 token）、H5120、TopK6、BF16、16 AIV、WQE32，全宽归约，每个正式 epoch 校准时钟。
- plain 10 轮预热 + 20 轮正式；d7、d7-token 各 3 轮预热 + 10 轮正式。逐 rank 按启动时间排序，丢弃预热后，计算每轮 16 rank 最大 msprof Task Duration，再计算 P50/Mean/P95。仅选择准确的 Combine kernel 名称，排除时钟算子。
- 阶段指标是各核或收发配对的分布统计，样本量与 kernel 指标不同；各段可能重叠，不能相加还原同一条关键路径。

## 七组 kernel 结果（μs）

| Send+Reduce | 模式 | 正式轮数 | P50 | Mean | P95 |
|---|---|---:|---:|---:|---:|
| 8+8 | plain | 20 | 188.659 | 189.122 | 194.157 |
| 8+8 | d7 | 10 | 194.918 | 195.014 | 196.718 |
| 8+8 | d7-token | 10 | 195.537 | 195.709 | 196.739 |
| 10+6 | plain | 20 | 184.465 | 184.444 | 185.585 |
| 10+6 | d7 | 10 | 189.959 | 190.132 | 191.070 |
| 12+4 | plain | 20 | 193.879 | 193.802 | 194.776 |
| 12+4 | d7 | 10 | 197.815 | 197.837 | 198.974 |

![EP16 性能及 D7 阶段对照](ep16-e562653-comparison.svg)

d7 和 d7-token 为独立打点二进制；plain 用于比较本次负载的性能。d7-token 加入等待观测，会干扰流水，其 kernel 耗时只作为该诊断模式的结果。

## D7 阶段对照（P50，μs）

| 指标 | 8+8 | 10+6 | 12+4 |
|---|---:|---:|---:|
| Send 初始化 | 14.660 | 14.606 | 14.738 |
| 配置加载 | 4.251 | 4.277 | 4.330 |
| Peer 准备 | 9.691 | 9.637 | 9.798 |
| Send 数据推进 | 129.707 | 115.689 | 108.638 |
| 首条 WQE 到首批门铃返回 | 26.003 | 31.541 | 35.221 |
| 首批 SQ 拷贝及同步 | 0.212 | 0.276 | 0.271 |
| 首批门铃调用 | 0.004 | 0.004 | 0.004 |
| 首批门铃返回到观察到 CQE | 36.769 | 22.414 | 39.070 |
| 本 rank 最后数据门铃到本核收齐 Ready | 40.762 | 34.112 | 42.425 |
| 收齐 Ready 到 Reduce 完成 | 28.113 | 36.415 | 52.490 |
| 跨卡 Ready 门铃到接收核观察到 | 3.943 | 3.939 | 3.986 |
| 跨卡时钟误差半宽之和 | 3.120 | 3.355 | 3.498 |

可以据此优先检查以下路径：

1. **核数配比**：Send 数据推进 P50 随 Send 核增加从 129.707 降到 115.689、108.638 μs；但收齐 Ready 到 Reduce 完成从 28.113 增至 36.415、52.491 μs。结果与减少 Reduce 并行度后拖尾加重一致，本批 10+6 的权衡较好。单核每 token 活动区间约为 0.831、0.817、0.797 μs；12+4 的退步不能简单解释成单 token 计算变慢。
2. **初始化**：Send 初始化约 14.6–14.7 μs，其中 Peer 准备约 9.6–9.8 μs、配置加载约 4.3 μs，可作为独立优化目标。阶段分布不是相同关键核上的一条可相加链。
3. **首批发送推进**：首 WQE 到首批门铃返回约 26.0、31.5、35.2 μs；SQ 拷贝 P50 约 0.21–0.28 μs、门铃调用 P50 约 0.004 μs。优先核查首批形成和推进路径，而不能把整个间隔直接归为 SQ 拷贝或门铃调用。
4. **通信归因边界**：门铃到 CQE 包含数据传输、调度、轮询和打点。跨卡 Ready 观察间隔约 3.94–3.99 μs，与两端时钟误差半宽之和 3.12–3.50 μs 同量级；本次证据不足以给出精确的纯网络延迟。

## 首个输出

8+8 的 d7-token 测得，**收齐全部 Ready 到本 Reduce 核首个输出写回完成被观察到**：P50 **3.4635 μs**、Mean **3.4676 μs**、P95 **3.820 μs**，共 1280 个核/轮观测。首次预取到输入完成 P50 为 **0.9635 μs**。这项指标的起点是收齐 Ready，不能解释为从 kernel 启动或从模型请求开始计算的首 token 延迟。

## 质量与失败处理

共 **2272 次 rank-round** 正确性校验、**2808 次设备观测**。七组均接受首次实际测量尝试，全部 rank 正常退出，未发现本任务 rank 残留；接受样本的监控没有发现外部 PID、未知状态或查询错误。周期观测不能证明资源独占。本批没有需要剔除的冲突测量；脚本在冲突时会作废整次配置，等两端空闲后同步重测。

12+4 plain 的第一次请求在 PRELAUNCH 因 29930 端口绑定检查失败而阻塞，未启动 NPU。保留该记录后，换用 30200（plain）/30203（d7）完成测试。没有重跑已通过的 10+6 两组。

## 绿区保存位置

源码/构建目录两端相同：

```text
/home/cyj/DeepGEMM-Ascend-e562653e08e6-e8dd1c22-s8
/home/cyj/DeepGEMM-Ascend-e562653e08e6-e8dd1c22-s10
/home/cyj/DeepGEMM-Ascend-e562653e08e6-e8dd1c22-s12
```

各源码目录的 `.build/pooled_combine_profile/` 保存 native 节点报告、原始 rank 日志、占用记录和 msprof 数据；节点 0 的各轮汇总位置：

- 8+8 plain：`/home/cyj/combine-e562653-e8dd1c22-s8-plain-faf81bf827/summary-attempt1/summary.json`
- 8+8 d7：`/home/cyj/combine-e562653-e8dd1c22-s8-d7-c62e5fd646/summary-attempt1/summary.json`
- 8+8 d7-token：`/home/cyj/combine-e562653-e8dd1c22-s8-d7-token-b14c9da470/summary-attempt1/summary.json`
- 10+6 plain：`/home/cyj/combine-e562653-e8dd1c22-s10-plain-2666db487f/summary-attempt1/summary.json`
- 10+6 d7：`/home/cyj/combine-e562653-e8dd1c22-s10-d7-10c897312c/summary-attempt1/summary.json`
- 12+4 plain：`/home/cyj/combine-e562653-e8dd1c22-s12-plain-0001c0da1a/summary-attempt1/summary.json`
- 12+4 d7：`/home/cyj/combine-e562653-e8dd1c22-s12-d7-1824b215a9/summary-attempt1/summary.json`

绿区 Bridge 的当前会话工作目录另有 `ep16-e562653-final.json`；随报告提交的 JSON/CSV 是从 HAPI 返回值选择的数值证据，完整原始日志和时间线留在绿区。

## 复测命令

在 `.61` 设置 `NODE_RANK=0`，`.62` 设置 `NODE_RANK=1`。两端使用相同的 `SEND`、`MODE`、端口，同时运行对应节点；每次运行前协调两端空闲，按监控结论剔除冲突数据。可按本次顺序替换参数：`8/plain`、`8/d7`、`8/d7-token`、`10/plain`、`10/d7`、`12/plain`、`12/d7`。

```bash
set -e
NODE_RANK=0  # .62 上改为 1
SEND=10
MODE=plain
BASE_PORT=29930  # SEND=12 的本次复测使用 30200

source /usr/local/Ascend/cann-9.2.0/set_env.sh
export TILEXR_PREFIX=/home/cyj/combine32-compare/install
export LD_LIBRARY_PATH="$TILEXR_PREFIX/lib64:${LD_LIBRARY_PATH:-}"
export PATH="/usr/local/Ascend/cann-9.2.0/tools/profiler/bin:$PATH"
export TILEXR_UDMA_ROOTINFO_PATH=/etc/hccl_rootinfo.json
export PYTHONDONTWRITEBYTECODE=1
export COMBINE_SEND_WORKERS="$SEND" COMBINE_SLICE_CHANNELS=0
cd "/home/cyj/DeepGEMM-Ascend-e562653e08e6-e8dd1c22-s$SEND"
python3 tests/megamoe_pooled/run_combine_profile.py build --mode "$MODE"
python3 tests/megamoe_pooled/run_combine_profile.py run "$NODE_RANK"   7.248.102.61 --mode "$MODE" --port "$BASE_PORT"
```

将同一配置两端打印的 node 报告放在同一台机器上，调用：

```bash
python3 tests/megamoe_pooled/run_combine_profile.py summary   /path/to/node0.json /path/to/node1.json
```

## 结果文件

- [选定数值证据](ep16-e562653-selected-evidence.json)
- [Kernel 指标 CSV](ep16-e562653-kernel.csv)
- [D7 阶段指标 CSV](ep16-e562653-stages.csv)
- [性能及阶段对照图](ep16-e562653-comparison.svg)

HAPI 最终复核：`ep16-e562653-final-collect` iteration 1，事件 `green-f35383f113e3472e845c308659f3031e`。
