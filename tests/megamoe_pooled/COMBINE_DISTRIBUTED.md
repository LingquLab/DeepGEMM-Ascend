# 新 pooled Combine 独立多机测试

本测试与 `run_combine_pool` 共用 Combine 执行路径，由 Host 注入 Mock Dispatch/GMM 的
Block、Row、Z、映射和完成信号，不运行其他四个池，也不调用旧 MegaMoE
`--op-mode combine`。每机启动 8 个进程，每进程使用一张本地 NPU。

`--nnodes=N` 表示机器数量，总 rank 数为 `8*N`；`--node-rank` 为机器编号，
取值 `0..N-1`。支持 1–32 台，即 EP8、EP16、EP24、…、EP256，包含非
power-of-two 的配置。多机时，各机器须使用相同源码、二进制、case 参数和
bootstrap 地址，机器编号各不相同。

绿区连接、POD3 部署、跨区操作脚本及 EP16 复测步骤见
[绿区测试交接文档](../../docs/testing/megamoe-pooled-combine-green-zone.md)。

## 构建

目标为 Ascend A5 / `dav-3510`、CANN 9.3.0、同版本 TileXR 头文件与
`libtile-comm.so`。推荐包含 PR279 的 TileXR main，已核对的版本为 `2fc73dd7`。
使用原生 C++ Host 和
Python 3 标准库启动器，不需要 Torch、DeepGEMM Python 扩展或 MPI。

TileXR 源码目录和 SDK 安装目录可以不同。核心 SDK 的构建与安装步骤参见
[PR #1 运行指南的环境准备部分](https://github.com/LingquLab/DeepGEMM-Ascend/blob/aa54e1ea9abbe0ece756c8f3a3229f33424b1dfb/docs/megamoe/README.md#1-准备匹配的源码与环境)。
本 Runner 只需要其中的核心 SDK，不需要为它构建旧 MegaMoE 的 Python 扩展。
`TILEXR_PREFIX` 应指向包含 `include/tilexr/` 和 `lib64/libtile-comm.so` 的安装目录，
仅有 TileXR 源码目录不能代替已构建 SDK。两端使用匹配的安装头文件和动态库。

在每台机器上加载 CANN 环境并构建：

```bash
source /path/to/CANN/set_env.sh
export TILEXR_PREFIX=/path/to/TileXR/install
bash tests/megamoe_pooled/run_combine_distributed.sh build
```

默认产物为 `.build/pooled_combine/combine.o` 和
`.build/pooled_combine/combine_distributed_host`，构建脚本不会启动 NPU kernel。
可用 `build /path/to/output` 指定产物目录，并给启动器传相同的 `--build-dir`。
若 SDK 不是标准安装布局，分别设置 `TILEXR_INCLUDE_DIR`（包含 `tilexr/`）和
`TILEXR_LIBRARY_DIR`（包含 `libtile-comm.so`）。运行时 RPATH 使用真实 SDK 库，
不包含 CANN devlib。

`COMBINE_SLICE_CHANNELS=1024` 可在构建时强制 Reduce 分片，Host/Kernel 同步使用
该定义。更改定义后须重建，所有机器须使用一致产物。

当前生产实现固定为历史 V8：R3 + F1 + S6，WQE32。B4、M2 和 V0–V9 实验开关已删除。
`COMBINE_SEND_WORKERS=6` 可为 16 AIV 构建 6 Send + 10 Reduce；默认值 0 使用均分。
两端 Host/device 须一起重编，启动时核对有效 Send 数、Reduce 片宽、WQE 和 Trace 模式。

## 普通、轻量和完整采集入口

加载上述 CANN 和 TileXR 环境后，两端按同一模式构建。普通模式用于性能，D6
轻量模式用于日常阶段诊断，D5 完整模式用于专项诊断。产物分别放在
`.build/pooled_combine_profile/plain`、`light`、`full`，各有模式、调优参数和哈希清单。

```bash
python3 tests/megamoe_pooled/run_combine_profile.py build --mode plain
python3 tests/megamoe_pooled/run_combine_profile.py build --mode light
python3 tests/megamoe_pooled/run_combine_profile.py build --mode full
```

EP16 短测固定 BS256、H5120、TopK6、BF16、16 AIV、每轮时钟校准及正确性校验。
普通版 10 轮预热、20 轮正式；light/full 均为 3 轮预热、10 轮正式。
在机器 0、1 分别执行，将地址改为机器 0 的地址：

```bash
# 机器 0
python3 tests/megamoe_pooled/run_combine_profile.py run 0 192.0.2.10 --mode plain
# 机器 1
python3 tests/megamoe_pooled/run_combine_profile.py run 1 192.0.2.10 --mode plain
```

将两端的 `--mode plain` 同时改为 `light` 或 `full` 即可诊断；必须先构建对应模式。
加 `--dry-run` 只查看计划，不要求 CANN、产物或 NPU。端口分别为 29930、29931、
29932，D7 和首 token 诊断使用 29933、29934，`--port` 可更换基址。自定义 Shape 使用下文低层启动器。

每次正式启动前，按 120 秒窗口等待本地八张卡空闲，单次查询超时 6 秒；运行期间逐秒查询 `npu-smi`
并按父子关系及进程启动时间识别本任务 PID。额外 PID、未知观测、查询错误或
未观测到全部本任务设备都会使性能样本无效。原始观测和结论保存到模式日志目录的
`occupancy.json`。这是原外层 wrapper 监控的本地入口，不能代替资源独占；无效轮
需协调两端重新运行，不混入成功统计。

每端打印本次 `node0.json` 或 `node1.json` 路径。把同一次运行、同一模式的两个
报告放在同一台机器后汇总：

```bash
python3 tests/megamoe_pooled/run_combine_profile.py summary /path/to/node0.json /path/to/node1.json
```

汇总核对模式、二进制哈希、调优配置和占用结论。msprof 先按精确入口名筛选，按
rank 内启动时间排序并丢弃预热，再按每轮 16 rank 最大 Task Duration 计算
P50、Mean、P95 和标准差，同时保留逐轮最大值。时钟算子、Host 校验及会合不计入
kernel Task Duration。诊断模式与普通版是不同二进制，不能混合统计。

2026-12-21，准确提交 `b45a6f4` 在 `.61/.62` 重编并完成 plain 30/10 实测：
逐轮 16 rank 最大耗时的 P50 **189.2425 us**、Mean **189.3624 us**、P95
**190.743 us**。480 rank-round 校验通过，624 次内置设备观测无额外 PID、
未知状态或监控错误。首次请求在启动前因占用查询不确定被拒绝，未启动 NPU；
只读诊断及重新空闲检查后接受第二次请求。本轮未测 light/full。
[完整实测与历史 V8 参考](../../docs/specs/megamoe-pooled/05-combine-validation.md#b45a6f4-consolidated-v8-plain-pass-2026-12-21)。

## I5 静态 Peer 模板复用

I5 是独立多机入口的默认实现，不再提供关闭编译分支。公共 RunConfig、
run_combine_pool 和 16 AIV 默认 8+8 分配不变。以 EP16、BS256、H5120、
TopK6 的 10+6 为主测，8+8 为对照。每次切换核数都要重编。

    runner=tests/megamoe_pooled/run_combine_profile.py
    export COMBINE_SEND_WORKERS=10  # 对照组设 8
    mode=plain                      # 另跑 d7 定位 send.peers 与 send.init
    python3 "$runner" build --mode "$mode"
    python3 "$runner" run "$NODE_RANK" "$MASTER_ADDR" --mode "$mode"
    python3 "$runner" summary /path/to/node0.json /path/to/node1.json

所有 rank 在启动前核对表版本和 Send 数。每个进程的 Runtime 只持有一个通信域、
一组不可变的注册、描述符与队列映射。变更这些资源需重新启动测试。首次校验和上传后，
准备核按 Send 核生成模板，独立存储在 workspace 之外。EP16 每个 Send 核使用
1024 B 模板和 4 B 绑定信息。每轮检查表对应的地址与布局，变化时在前一轮退役后重建。
每个 Send 核一次搬入自己的模板，同时重新绑定数据队列并检查空队列。Ready 和
Abort 沿用原路径。单核或 UB 放不下模板时自动回退到即时构表，注册或队列校验失败会报错。

节点报告按 rank 保存以下时间，summary 分别取 16 rank 最大值，单位均为 μs。

- setup_host_us 包含一次性分配、清零、准备核提交、同步和绑定校验。
- setup_device_us 是准备核的 Task Duration，已包含在 Host 建表时间内。
- first_us 是首轮 Combine 的 Task Duration，预热后再计算稳态 P50 和 P95。

同一核数下用 plain 对比稳态。旧版关闭 I5 的数据只能作为历史对照，当前程序不再生成该分支。
摊平次数可用 setup_host_us 除以开启前后的 P50 差值估算。该估算忽略首轮差异与主机间并行，
仅用于判断复用规模。用 D7 检查 send.peers、send.init 和最慢 rank 的 Reduce 尾部。

## D7 通信时间线与首 token 测量

用 `plain` 比较 8+8、10+6、12+4 的性能，再用 `d7` 分析同一核数配置下的发送与归约。
`d7-token` 单独测量首 token 完成延迟，在第一次预取后和第一次输出写回发射后
分别加入 MTE2→S、MTE3→S 等待。它会干扰预取流水，不能用该模式评估吞吐。
两种 D7 模式支持最多 64 rank（`kTracePeers=64`、`kTraceBatches=64`）的 16-AIV 全宽 BF16 TopK6 H5120 负载，均预热 3 轮、采集 10 轮。`run_combine_profile.py run` 可通过 `--nnodes`、`--tokens`、`--local-experts` 扩展到 EP32 / BS1024 / 单卡多专家，`summary` 支持汇总任意节点数报告。

两端先用同一参数构建，再各自运行对应节点。改变核数后重编并保留原报告。

```bash
runner=tests/megamoe_pooled/run_combine_profile.py
mode=d7  # 或 d7-token、plain
COMBINE_SEND_WORKERS=8 python3 "$runner" build --mode "$mode"
python3 "$runner" run "$NODE_RANK" "$MASTER_ADDR" --mode "$mode"
```

沿用上面的 `summary` 命令。两份节点报告的 `timeline` 保存正式轮次的逐核记录和
对应时钟模型，原始日志包含预热轮。汇总新增 `intervals_us` 和 `critical`。
前者按核、批次或发送与接收的配对统计，各项有自己的样本数。后者列出每轮
最慢 rank、该 rank 最晚完成的 Reduce 核，以及该核最后观察到的来源。

| 问题 | 汇总字段与口径 |
|---|---|
| 初始化做了多久 | `send.init/config/io/peers` 及对应的 `reduce.*` 分别记录总时间、配置加载、IO 构造和 Peer 准备 |
| 首末 WQE 和门铃何时发生 | `send.entry_to_*` 从各 Send 核 Entry 起算，`send.init_to_*` 从初始化完成起算。WQE 取 UB 填写后进入 submit 的时间，DB 取门铃调用返回时间 |
| 每批实际开销 | `data0` 为第一批，依次递增。`sq_copy` 覆盖含回绕在内的 SQ 搬运到同步完成，`doorbell` 为调用前后差值。`db_to_poll` 和 `db_to_cqe` 为返回到首次轮询及观察到有效完成的间隔 |
| 何时收齐通知 | `reduce.local_last_db_to_all_ready` 从本 rank 最后数据门铃到本核收齐。`remote.last_data_db_to_all_ready` 从来源 rank 最后数据门铃算起，涵盖全卡汇合和其他来源拖尾 |
| Ready 传递多久 | `remote.ready_db_to_seen` 和 `remote.ready_db_to_all_ready` 分别从真实 Ready 门铃返回算到接收核看到该来源和收齐全部来源。`reduce.ready_spread` 是同一核首末命中之差 |
| 收齐后第一个 token 多久完成 | `reduce.ready_to_prefetch`、`reduce.ready_to_emit` 分别测到首次预取及首次矢量归约调用前。`d7-token` 的 `reduce.ready_to_first_output` 测到第一次写回完成被观察到。`reduce.active_per_token` 为活动区间除以 token 数 |

设备日志以 `COMBINE_D7` 开头。每条记录沿用 D6 的九个阶段时间戳，扩展字段使用
原始 tick（1000 tick/μs）。每核最多保存 64 批，超出容量、CQE 覆盖行数不符、
来源缺失或事件倒序会使该次采集失败。每条 WQE 读钟更新本批末条时刻，批内只保留
首末值，敲门铃后写出。每批 `ready_mask` 为零表示数据，非零表示 URMA 通知目标位图。
同机 MTE 和自环仅记录 `ready_sent`，没有门铃。每个 Reduce 核的 `observed` 按来源编号排列。

跨卡间隔按同一轮各自的 `本地 tick + offset` 计算。保留负值，结合
`remote.clock_halfwidth`（两端估计误差半宽之和）解读。门铃到完成或 Ready 被观察
到的间隔包含软件调度、轮询和打点开销。数据门铃只代表来源 rank 的整体发送边界，
不能将它与某个目标的单条数据包一一对应。

准确提交 `e562653` 已在 POD3 `.61/.62` 完成七组实测：8+8 的 plain/d7/d7-token，
以及 10+6、12+4 的 plain/d7，全部通过。本批 plain P50 分别为 188.6585、
184.4650、193.8785 us；10+6 较 8+8 低 2.22%。8+8 的收齐 Ready 到首输出
完成 P50 为 3.4635 us。完整统计、阶段对照、监控及复测命令见
[本轮报告](../../docs/testing/results/combine-ep16-bs256-6162-e562653-20261221/ep16-e562653-report.md)。

2026-12-22 在 4 机 32 张 Ascend950DT 上完成 EP32、BS1024、TopK6、单卡 6 专家（192 全局专家）、8+8 核数的 `plain`（P50 **832.479 us**）与 `d7`（P50 **857.557 us**，`send.data` P50 668.700 us，`reduce.ready_to_done` P50 114.996 us）实测，全部 32 rank 通过。详见[EP32 BS1024 E6 报告](../../docs/testing/results/combine-ep32-bs1024-e6-20261222/ep32-bs1024-e6-report.md)。随后同机完成 P0（`db56339`：plain P50 **547.083 us**，`-34.28%`）、P0+P1（`9ef7396`：`569.212 us`）与 P0+P1+P2（`7acc102`：`569.450 us`）递增消融实测，详见[P0→P1→P2 消融报告](../../docs/testing/results/combine-ep32-bs1024-e6-p012-20261222/ep32-bs1024-e6-p012-report.md)；继续同机完成 Stage 1（`bace079`：plain P50 `543.458 us` / Min `518.021 us`，d7 P50 `522.918 us`）与 Stage 2（`be27228`：plain P50 `563.475 us`，d7 P50 `547.890 us`，含 `PipeUtilization`）实测，详见[Stage 1→Stage 2 消融报告](../../docs/testing/results/combine-ep32-bs1024-e6-stage12-20261222/ep32-bs1024-e6-stage12-report.md)；随后同机完成 Stage 2-fix（`cdc8cc8`：plain P50 `508.367 us` / Min `486.944 us`，d7 P50 `485.670 us`）、Stage 3A（`36481b5 --intra-urma 0`：plain `509.634 us`，d7 `513.893 us`）与 Stage 3B（`36481b5 --intra-urma 1`：plain `543.993 us`，d7 `548.279 us`，验证 TileXR 支持同机 UDMA 但默认 `--intra-urma 0` 更优），详见[Stage 2-fix→Stage 3A/3B 实测报告](../../docs/testing/results/combine-ep32-bs1024-e6-stage23-20261222/ep32-bs1024-e6-stage23-report.md)；继续同机完成 Stage 3A-fix（`0f662ee --qp-ports six`：plain P50 `507.073 us`，d7 P50 `516.953 us`）与 Stage 4（`0f662ee --qp-ports auto` 6+2 口：plain P50 **413.922 us** / Stddev **1.068 us**，累计加速 **2.01×**，d7 P50 **442.614 us**），详见[Stage 3A-fix→Stage 4 实测报告](../../docs/testing/results/combine-ep32-bs1024-e6-stage4-20261222/ep32-bs1024-e6-stage4-report.md)；随后补测 Stage 4 `full`（P50 `438.966 us`）并完成 Stage 5A（`ee5ee94`，8+8，WQE64：plain P50 **410.797 us** / Min **408.455 us**，累计加速 **2.03×**，d7 P50 **423.805 us**，full P50 `433.602 us`）与 Stage 5B（`ee5ee94`，12+4：plain P50 `412.756 us`，full P50 `421.687 us`）实测，详见[Stage 4 `full` 与 Stage 5A/5B 实测报告](../../docs/testing/results/combine-ep32-bs1024-e6-stage5-20261222/ep32-bs1024-e6-stage5-report.md)；随后实测 Stage 6（`f613432`，8+8 SIMT VF + URMA-first，补齐 Host `ACL_RT_LAUNCH_KERNEL_ATTR_DYN_UBUF_SIZE` 启动配置）：`plain` P50 首次打穿 400 us 达 **396.844 us**（Min **394.808 us**，20/20 轮 < 400 us，累计加速 **2.10×**），`full` P50 **405.181 us**（`urma_send -71.3%`，`slot_scan -59.2%`，`wqe_span` 腰斩至 `130.91 us`），详见[Stage 6 实测报告](../../docs/testing/results/combine-ep32-bs1024-e6-stage6-20261222/ep32-bs1024-e6-stage6-report.md)；最新完成 Stage 7（`ccf6126`，8+8 SIMT `vf_poll_any_stop` + 零溢出 192 线程 WQE VF + 协同核提前进 Reduce）：`plain` P50 再降至 **377.389 us**（Min **376.155 us**，Stddev **0.965 us**，累计加速 **2.21×**），`full` P50 **383.866 us**（`stop_poll -59.4%`，`reduce_stop -83.5%`，`reduce_active 59.64 us`，`aiv_scalar_ratio 73.05%`），详见[Stage 7 实测报告](../../docs/testing/results/combine-ep32-bs1024-e6-stage7-20261222/ep32-bs1024-e6-stage7-report.md)；最新完成 Stage 8 全矩阵实测（`a323f76` Dual-QP 16 QP + FullMesh 7×1 与 `dea0144` defer MTE + 单门铃批 + 2-block SIMT ramp-up）：`dea0144` 在 `split + iu0` 下刷新历史最佳 `plain` P50 **376.054 us**（Min **373.362 us**，累计加速 **2.21× / -54.83%**，`send_data 274.55 us`，`doorbells 5`，`aiv_scalar_ratio 70.95%`），在 `auto + iu0` / `auto + iu2` 下分别较 `a323f76` 提速 `-7.54 us`（`385.688 → 378.152 us`）与 `-15.02 us`（`404.962 → 389.938 us`），并确认 8-QP `split` 与延后同机 MTE（`--intra-urma 0`）仍为最优默认配置，详见[Stage 8 实测报告](../../docs/testing/results/combine-ep32-bs1024-e6-stage8-20261222/ep32-bs1024-e6-stage8-report.md)。2026-12-23 在单 64P 机柜内同组 4 节点 32P 完成 Stage 8C / Stage 9A / Stage 9B `plain` 二分实测（8+8，`--qp-ports auto --intra-urma 0`）：`3ff84b7`（Stage 8C，精简回单 QP 8-QP + `dea0144` 启动优化）刷新历史最佳 `plain` P50 **367.787 us**（Min **365.146 us**，Stddev `1.343 us`，累计加速 **2.26× / -55.82%**）；`35bf509`（Stage 9A）32/32 通过但因 24 条 Ready WQE 全量 `STRONG_ORDER` 串行化回退至 **418.667 us**（`+50.88 us`）；`3beb4a5`（Stage 9B 4-Wave）在 `TileXRCommInit` 后发生核内软件死锁；`1247030`（仅首尾设 fence + 跨 Wave 重置 `Reducer::slice_index`）消除挂起并 32/32 通过，但 `plain` P50 为 **403.323 us**；随后同节点完成 `0f2e805`（Stage 9A-lite，`plain` P50 **371.945 us**，`full` 暴露 `poll_all_ready_fast` 未屏蔽 `DEEP_GEMM_COMBINE_TRACE` 导致 `invalid per-peer Ready observation`）与 `f4eba30`（Stage 9A-piggyback，`plain` P50 **372.933 us**，较 `35bf509` 暴降 `-45.73 us`）对照，并对全面胜出版本 `3ff84b7` 补齐 `full`（P50 **376.365 us**，`send_data 270.10 us`，`urma_send 19.35 us`，`aiv_scalar 264.57 us`）；继续实测 `a093551`（Stage 9C，纯 16-AIV 等分 Reduce：`plain` **377.210 us** / `full` **384.882 us**）定位错峰尾延迟并隔离出 L2 hints + SIMT Ready 收益；最新实测 `b7da4bb`（Stage 9D，在 `3ff84b7` 错峰 5:4 Reduce 上叠加 L2 hints + SIMT Ready 轮询）刷新三项历史新低：**`plain` P50 `362.195 us` / Min `360.107 us`**（较 `3ff84b7` 再降 `-5.59 us`，较基线 `832.479 us` 累计加速 **2.30× / -56.49%**，单卡 `173.70 GB/s` / 32 卡 `5.56 TB/s`），**`d7` P50 `369.980 us`**（`entry_to_last_db 86.81 us`、`last_db_to_cqe 187.03 us` 跨机线速 `182.69 GB/s`、`icache 0.010`），**`full` P50 `376.048 us`**（`aiv_mte3 48.07 us`）；同版 `12+4` `plain` 为 `367.522 us`（`+5.33 us`），确认默认 `8+8` 最优；随后实测 `225c757`（Stage 10A，2D Ring UB 计数排序 + 去流中 `STRONG_ORDER`）：32/32 通过但 `plain` P50 回退至 `416.005 us`（`+53.81 us`，Stddev `6.507 us`）、`full` P50 `429.400 us`，根因定位为 `simt_build_send_batch_vf` 内 32×192 UB 计数排序使 `send_submit` 暴涨 `+40.20 us`（`19.31 → 59.51 us`、`aiv_vec +24.72 us`）且 Ring 聚簇推高 `notify_us +10.05 us`，而纯去流中 `STRONG_ORDER` 正确省下 `queue_service -2.35 us`（`cq_retired 5→1`）；最新实测 `bbb61d2`（Stage 10B，移除 Ring 排序、保留 unsignaled 中间批、新增 SIMT `vf_probe_batch`）全面刷新三项历史新低：**`plain` P50 `360.118 us` / Min `357.803 us`**（8/20 轮 < 360 us，累计加速 **2.31× / -56.74%**，单卡 `174.71 GB/s` / 32 卡 `5.59 TB/s`），**`full` P50 `373.336 us`**（`send_data 263.92 us` `-6.45 us`，`aiv_scalar 249.44 us (67.85%)` `-16.13 us`），**`d7` P50 `362.780 us`**（较 `b7da4bb` `d7` 暴降 **`-7.20 us`**，`send.db_span` 从 `71.16` 压至 **`38.88 us`（`-45.4%`）**，`entry_to_last_db 54.36 us`，跨机线速 **`187.47 GB/s` / `6.00 TB/s`**）；最新实测 `d3ec7d5`（Stage 10C，纯 `vf_probe_batch` + 恢复每批 `ordered_cqe` + `full` 补齐 6+2 口分平面统计）再破 355 us 刷新历史新低：**`plain` P50 `354.743 us` / Min `352.494 us` / P95 `359.478 us`**（19/20 轮 < 360 us，较 `bbb61d2` 再降 `-5.38 us`，较基线 `832.479 us` 累计加速 **2.35× / -57.39%**，单卡 `177.35 GB/s` / 32 卡 `5.68 TB/s`），**`full` P50 `370.136 us` / Stddev `0.931 us`**（`aiv_scalar 246.54 us (67.45%)`，6 口 `268.61 us` vs 2 口 `268.27 us` 仅差 `0.34 us`）；随后实测 `72df99e`（Stage 11，Peer-Sharded Send + 尾部融合 Ready）：32/32 通过，`plain` P50 `362.075 us` / `full` P50 `371.674 us`，证实尾部融合 Ready 将 `last_cqe→all_ready` 压缩 **`-12.40 us`**（`19.28→6.88 us`）且 `aiv_scalar` 降至 `65.0%`，但 8× 全块 RowDesc 扫描使 `send_submit` 涨 `+37.43 us` / `db_span` 涨至 `73.52 us` 拖慢线速 `+11.19 us`；随后实测 `d707bf8`（Stage 11B，512T Peer VF + 即时 15 核均分 Reduce）：32/32 通过且 0 外进程干扰，`plain` P50 `360.875 us`（较 `72df99e` `-1.20 us`）/ `full` P50 `372.812 us`，512T VF 降 `send_submit -9.42 us`、15 核 Reduce 降 `ready_to_done -5.33 us`，但提前 Ready 轮询与 3-peer/QP 使跨机线速降至 `177.42 GB/s`（vs `d3ec7d5` `186.72 GB/s`）；最新基于 Stage 10C 恢复基线完成 `6f9fc25`（Stage 12，64-slot OOO SIMT 组批 + pre-DEnd 非回绕延后 MTE）零干扰 `plain` 回归验证：32/32 通过，P50 **`355.756 us`** / Min `353.124 us` / Mean `356.058 us` / P95 **`359.013 us`** / Stddev **`1.943 us`**（19/20 轮 < 360 us，P95/Max/Stddev 均优于 `d3ec7d5`，**2.34× / 176.85 GB/s**），确认五池化 OOO/pre-DEnd 改造无回退；随后实测 `91fca99`（Stage 13A+13B）：32/32 零干扰通过，`plain` P50 `364.943 us` / `full` P50 `373.603 us`，证实 `tail_wait` 单次预建 plan 将 `collab_ready_to_done` 暴砍 `-17.06 us`（`68.52→51.46 us`）并降 `all_ready_to_done -3.16 us`（`65.36 us`），但 1-block ramp 拖慢 `entry_to_last_cqe +5.88 us` 且 `plain` 的 `backoff(3000)`（3.0 μs 盲睡）引入约 `~3.0 us` 最大唤醒尾延迟；最新实测 `d1fe89d`（Stage 13C，9:8 Reduce 72/64 + `tail_wait` 预建 S1..S7 plan，移除 13B backoff 并恢复 2-block ramp）全面刷新历史新低：**`plain` P50 `352.672 us` / Min `349.725 us`**（首次打穿 350 us，20/20 轮 < 359 us，累计加速 **2.36× / -57.64%**，单卡 **`178.39 GB/s`** / 32 卡 **`5.71 TB/s`**），**`full` P50 暴降 `-9.75 us` 至 `360.386 us`**（Min `357.968 us`，`entry_to_last_cqe 268.26 us` 跨机线速 **`186.93 GB/s`**，`reduce.all_ready_to_done 59.44 us` `-9.08 us` 与 `collab 57.95 us` 完美收敛）；最新实测 `5b17a39`（Stage 14，`kNotifyBurst=16` 单门铃 EP64 Ready + `S1..S7` Reduce 末 `io.service()` 推 `NotifyDone`）再破 EP32 单算子纪录：**`plain` P50 `350.808 us` / Min `347.525 us` / P95 `354.241 us`**（7/20 轮 `< 350 us`，较 `d1fe89d` 再降 **`-1.865 us`**，累计加速 **2.37× / -57.86%**，单卡 **`179.34 GB/s`** / 32 卡 **`5.74 TB/s`**），**`full` P50 `360.441 us` / Min `357.432 us`**（5120 条 52 项 Trace 全通过，`aiv_scalar 68.0%`，`send.notify 19.97 us`，`collab_ready_to_done 57.08 us`），同步跨柜 32+32 EP64 五池（`95663c1` vs `11d988d`）Cold L2 P50 从 `959.96` 降至 `955.55 us`（`-4.41 us`，Min `948.07 us` 首破 950 us）；最新实测 Stage 14B（`ff6523e`：32-AIV `8+24` 默认 + `R0 AllRankReady` / `S0 PeerAbort` 汇总 + 128 槽 OOO SIMT + 单 VF 流式探测 + 异步 `RowDesc`/Header 重叠）单算子 AIV 消融一举突破 330 us：**`--aivs 16` `plain` `350.767 us`（Stddev `1.518 us`）、`--aivs 24` `335.186 us`（`-15.58 us`）、`--aivs 32` `327.510 us` / Min `324.959 us`（`-23.26 us`，累计加速 `2.54× / -60.66%`，单卡 `192.10 GB/s` / 32 卡 `6.15 TB/s`）**，32-AIV `full` P50 **`337.915 us`**（`reduce.all_ready_to_done 33.76 us` `-25.63 us`、`collab 28.28 us` `-28.80 us`、`detail.row_metadata_us 1.19 us` `-69.5%`），同步跨柜 EP64 五池（PR #21 `8f854f8` vs `dev` `aee2494`）16C 主线 Cold L2 降至 **`954.89 us`**（Profile `961.77 us` `-5.15 us`，`data_done→notify 18.8 us` `-7.8 us`）、**静态 `nc=24`（`8W+16D+16S+24C`）突破 950 us 至 `947.38 us`（`-9.08 us`，`C_red_dur 36.8 us` `-15.4 us`）**、静态 `nc=32`（`8W+16D+8S+32C`）`948.06 us` / Min `940.78 us`（`C_red_dur 32.5 us`，三档 64/64 精度全 PASS）；最新实测 Stage 14C（单算子 `e4c9d9b` P1 `kDedicatedReduceHeadStartTokens 9→4` + 五池 PR #22 `47ee3f7` Pool W 16 核在 `S_end` 后动态协援 Combine Reduce）：EP32 单算子 `--aivs 32` `plain` Min **`324.858 us`** / Mean **`328.357 us`** / P95 **`329.825 us`**（`-3.35 us`）/ Stddev **`1.415 us`**（`-46.8%`），`full` `reduce.all_ready_to_done 32.95 us` 与 `collab 31.92 us` 精准收敛至仅差 `1.03 us`；**跨柜 32+32 EP64 五池默认 `16W+16D+16S+16C` 主线（`47ee3f7` vs `d3f82da`）Cold L2 P50 一举打穿 940 us 暴降 `-16.15 us` 至 `937.85 us`（Min `931.07 us`, P95 `942.03 us` `-21.45 us`），96 核 Profile P50 暴降 `-18.81 us` 至 `943.18 us`（`G_end = 839.2 us` 精确 `0.0 us` 零抬升，`C_red_dur` 从 `50.5` 暴降 `-18.9 us` 至 `31.6 us`，`Skew 7.26 us`，64/64 精度全 PASS）；最新实测 Stage 14D（单算子 `edadd20` + 五池 `7dadfb0`）：EP32 单算子 **`--aivs 32` `plain` 凭 `p.any_error` + 紧耦合 `all_data_done`/`advance_finish` 暴降 `-3.37 us` 创历史最佳 `325.398 us` / Min `321.675 us`**（累计加速 **`2.56× / -60.91%`**，单卡 **`193.35 GB/s`** / 32 卡 **`6.19 TB/s`**），而 `--aivs 48` 反慢 `+1.20 us`（`326.596 us`）；同步 EP64 五池 48C（Pool W+S 协援 `7dadfb0`）虽将 `C_red_dur` 压至 `26.1 us`、Cold L2 `all_ranks_mean` 创 `930.76 us` 新低，但因 48 核尾抖动（`Skew 10.64 us`、慢卡 `red_done→c_end 16.8 us`）使最慢卡 Cold L2 P50 为 `939.72 us`（慢于 32C `937.85 us` `+1.87 us`），两端一致锁定 `32C（仅 Pool W 协援）+ p.any_error + 紧轮询` 为最优组合；最新完成 **Stage 14E 黄金组合（PR #22 终版 `aeef1cb` vs `dev` `d3f82da`，同 8 机背靠背 0 干扰）**验证：**跨柜 32+32 EP64 Cold L2 P50 暴降 `-18.96 us` 至 `934.60 us`（Mean `934.44 us`、Min `927.46 us` 首次打穿 930 us、P95 `940.50 us` `-21.98 us`、All-Ranks Mean `930.26 us`），96 核 Profile P50 暴降 `-19.97 us` 至 `941.24 us`（Min `937.86 us`、`G_end = 839.4 us` 零抬升、`C_red_dur = 31.4 us`、慢卡 `red_done→c_end` 压回 `4.6 us`、`Skew` 创历史最低 `5.89 us`，64/64 精度全 PASS）**；另完成 Stage 14E-VF（`61ed51d` / `ee21c2f` 融合 1-warp 串行 6× `asc_ldcg` probe+BlockDesc VF）双端负消融验证：EP64 五池较 `aeef1cb` 回退 `+2.92 us` Cold L2 / `+3.17 us` Profile（`G_end→data_done +2.1 us`），EP32 单算子较 `edadd20` 回退 `+1.97 us`（`db_span +3.68 us`、`entry_to_first_db +0.39 us`），两端一致锁定 **`aeef1cb` / `f4d443c`** 为最优版本；同时完成对齐 PR #15 主线默认 `--shared 1`（`F=1`）口径的跨柜 EP64 三方背靠背验证（`dev` `d3f82da` vs `aeef1cb` vs Stage 14F `9a6dafb`，两组独立 8 机零干扰）：`aeef1cb` 相对 `dev` Cold L2 P50 暴降 **`-50.56 us`**（`1078.98 → 1028.42 us`，P95 `-63.43 us`，`C_red_dur` 从 `76.8` 腰斩至 `38.3 us` `-50.1%`），`9a6dafb` 64/64 精度全 PASS 且再压 `C_red_dur -2.6..-3.9 us`，但 `TokenPlan` 预建在两套独立 8 机均抬升 `G_end +4.5..+4.6 us` 与 `G_end→data_done +4.2..+4.5 us`，端到端 Cold L2 略逊 `aeef1cb`（`+1.68..+3.25 us`），进一步确证 PR #22 锁定 **`aeef1cb`** 合入；另完成 **跨柜 32+32 EP64（8 机 64 卡，384 专家）单算子 Combine（`f4d443c` `--aivs 32` `plain + full`）** 实测：**`plain` P50 `274.169 us` / Min `272.422 us` / P95 `276.538 us` / Stddev `1.481 us`**（比同柜 32P 还快 `-51.23 us`，单卡总有效带宽 **`229.47 GB/s`** / CLOS `200.79 GB/s` / 64 卡聚合 **`14.69 TB/s`**），**`full` P50 `291.274 us` / Stddev `1.257 us`**（20,480 条正式记录，运行期 8 机 64 卡 1 Hz `occupancy` 零干扰全通过）：`send.data = 210.26 us`（CLOS `261.82 GB/s`，64 卡 `19.15 TB/s`），**纯发包窗口 `first_db→last_cqe = 199.50 us`（单卡 CLOS `275.95 GB/s`，100% 打满 `urma_bench` 跨柜 64P `200.82 us` 硬件线速天花板！）**，6+2 平面仅差 `0.21 us`，`entry→first_db 16.35 us`、`db_span 41.74 us`、`notify 27.70 us`、`reduce.all_ready_to_done 34.61 us` vs `collab 33.54 us`，详见[Stage 8C→14D 全系列实测报告](../../docs/testing/results/combine-ep32-bs1024-e6-stage8c9-20261223/ep32-bs1024-e6-stage8c9-report.md)与[全五池 EP32/EP64 实测报告](../../docs/testing/results/full5-ep32-ep64-bs1024-e6-20261223/full5-ep32-ep64-bs1024-e6-report.md)。

## 启动 EP8、EP16 和其他 8 的倍数

先查看 rank 映射和实际命令，`--dry-run` 不要求 CANN、NPU 或已构建的二进制：

```bash
python3 tests/megamoe_pooled/run_combine_distributed.py --dry-run
python3 tests/megamoe_pooled/run_combine_distributed.py --dry-run \
  --nnodes 3 --node-rank 2 --master-addr 192.0.2.10
```

单机 8 卡：

```bash
python3 tests/megamoe_pooled/run_combine_distributed.py --nnodes 1
```

双机 16 卡：在机器 0、1 分别执行以下命令。将示例地址替换为机器 0 上所有参与
机器均可达的 IPv4 地址；启动器不会通过 SSH 自动部署或连接其他机器。

```bash
# 机器 0：global rank 0..7，本地设备 0..7
python3 tests/megamoe_pooled/run_combine_distributed.py \
  --nnodes 2 --node-rank 0 --master-addr 192.0.2.10 --master-port 29600 \
  --tokens 8 --topk 6 --hidden 5120 --aivs 16 --iterations 2 --timeout 180

# 机器 1：global rank 8..15，本地设备 0..7
python3 tests/megamoe_pooled/run_combine_distributed.py \
  --nnodes 2 --node-rank 1 --master-addr 192.0.2.10 --master-port 29600 \
  --tokens 8 --topk 6 --hidden 5120 --aivs 16 --iterations 2 --timeout 180
```

EP24 使用 `--nnodes 3`，三端分别设置 `--node-rank 0/1/2`；其他规模依此类推。
所有参与设备应可用于该测试。不同测试选择不同的端口或 `--domain`，TileXR 实际
监听端口为 `master-port + domain`，两者之和必须不超过 65535。

跨机 URMA 需要各节点自己的 RootInfo。默认配置可用时直接沿用；否则使用平台已有
生成器在实验目录生成每机文件，并通过 `TILEXR_UDMA_ROOTINFO_PATH` 指定，参见
上述 PR #1 指南的设备与网络准备部分。各机的 device/local_id/EID 必须对应本机，
启动器会继承这些 SDK 环境变量。

## Case 参数与校验

| 参数 | 默认值 | 范围或含义 |
|---|---:|---|
| `--tokens` | 8 | 每 rank 的 token 数，可为 0；Tmax=T+2，保留未使用 Return 尾区 |
| `--topk` | 6 | 1–32，所有路由有效，使用逆序紧凑 Return 映射 |
| `--hidden` | 5120 | 1024 的正整数倍，受 UB 和注册 workspace 容量限制 |
| `--shared` | 0 | 0、1、2，Mock 提供已完成共享专家结果 |
| `--aivs` | 16 | C 池 AIV 数，1–61；默认 8 Send + 8 Reduce，1 时交替执行 |
| `--iterations` | 2 | 含预热的总轮数，每轮全局退休后才复用 workspace |
| `--warmup` | 0 | 预热轮数，须小于总轮数。外部采集脚本也须传入相同的预热数 |
| `--clock-align` | 1 | 1 启用，0 关闭 |
| `--clock-align-mode` | each | each 对每轮正式测量校准和放行，once 仅在第一轮正式测量前执行 |
| `--clock-align-lead-us` | 200000 | 校准结束后为 Host 交换结果和入队预留的时间，范围 1000–9000000 μs |
| `--fp32` | 关闭 | 开启 FP32 输出，否则输出 BF16 |
| `--rms` | 关闭 | 开启 RMSNorm，权重为 1、epsilon 为 1e-5 |
| `--timeout` | 180 | 本机启动总期限（秒），同时传给 Host 有界 collective |
| `--log-dir` | 产物目录下 `logs` | 日志父目录；每次运行创建独立子目录 |

Host 为每个 token/TopK 位置构造确定性的专家结果，payload 包含源 rank、计算
rank、token、TopK、通道及 epoch 的变化。比较全部有效 Return 行、未使用尾区、
Shared、Y、输出 guard、SendDone、DataDone、NotifyDone、ReduceDone、Free、全部
RankReady、CEnd 和 Abort。非 RMS 输出要求精确一致；RMS 的 FP32 相对/绝对容限
为 1e-5，BF16 为 0.008，以覆盖设备求平方和/倒数平方根的舍入差异。

启动器只在本机八个进程均退出 0，且各自输出与本次 rank/world/iterations 匹配
的唯一 `POOLED_COMBINE_PASS` 标记后报告 `scope=local_node` 的 PASS。**EP16
必须两端都通过，不能把一台的八个进程通过当成十六卡通过。** 日志目录包含
`launch.json`、每个 `rank_*.log` 和 `result.json`。发生失败或超时时，启动器结束
自己创建的进程组并返回非零；所有机器均退出后再处理失败轮次和重新启动。

## 正式测量的时钟对齐

普通版和 trace 版使用相同规则。以 EP16、BS256 的 10 轮预热和 50 轮正式测量为例，两端分别设置自己的 `--node-rank`。

```bash
python3 tests/megamoe_pooled/run_combine_distributed.py \
  --nnodes 2 --node-rank 0 --master-addr 192.0.2.10 \
  --tokens 256 --topk 6 --hidden 5120 --aivs 16 \
  --iterations 60 --warmup 10 --clock-align 1 --clock-align-mode each --timeout 600
```

1. epoch 1–10 正常预热。所有轮次仍执行原有 Host 会合、快照准备和结果校验。
2. epoch 11–60 每次启动前，在快照上传及 Host 会合后，所有 rank 各用一个 AIV 运行 `pooled_clock_sample`。按仓库四时间戳协议与 rank 0 交换，先丢弃 8 个校准样本，再从 64 个样本中选有效 RTT 最小的一组。有效样本须至少 48 个且最后一组完整。校准只估算时钟偏移，不改硬件时钟。
3. 用 rank 0 最后采样时间加预留时间并向上取整到毫秒，换算为各卡本地截止时刻。在同一 stream 连续提交 `pooled_clock_release` 和 Combine。若有卡进入放行算子过晚或未等到截止时刻，则整组报错。选择 `once` 时仅 epoch 11 执行对齐，epoch 12–60 不再校准或定时放行，后续 Host 调度仍可能产生偏差。

启用时在每卡 workspace 之后独立预留 `128 × world` 字节对齐邮箱。rank 0 与每个 rank 之间须有双向可写的 TileXR IPC 映射。映射或空间不足会报错。仅有 URMA 注册地址时可显式使用 `--clock-align 0`，需在结果中标注。两端须重新构建 Host 和设备入口。

每 rank 每次成功对齐输出一条 `COMBINE_CLOCK`，按 rank 和 epoch 匹配。默认配置下 50 轮预留共约 10 秒，计入启动器超时。该日志记录共同目标、偏移、最小 RTT 的半宽和组内放行时间差，单位为设备 tick。换算为参考时钟时用 `本地 tick + offset`。`COMBINE_HOST` 每轮记录本机 steady_clock 的会合返回、提交前后时间，不能跨机直接相减。msprof 只统计对应的 `pooled_combine_snapshot` 或 `pooled_combine_snapshot_trace`，先按名称筛选，再丢弃预热轮。两个时钟算子均不计入 Combine Task Duration。

## 通信、容量和覆盖边界

Runner 借用 TileXR 自己分配并注册的 peer memory，显式保留其公开 flag 前缀。
本地 Z/Return workspace 从该前缀之后开始；源注册、远端 Return、RankReady 和
PeerAbort 描述均显式计入前缀，不在 device 端暗加偏移。同机 peer 使用实际 IPC
映射走 MTE，跨机 peer 使用实际 UDMA 注册/队列元数据走 Z 直发。默认每 Send 核
独占一个数据 QP，S0 另占一个 Abort QP；32-QP profile 与 world 大小无关。测试域
不与 Dispatch 或其他工作负载共享队列。

当前 TileXR shared-QP 域分配约 2 GiB peer memory / rank，额外还有输出和描述符。
测试前须有相应可用内存。所有 rank 通过 Host bootstrap 比较 case 配置，并在
初始化、kernel 退休、校验完成处会合。正常退出后才释放注册资源；异常退出不在
仍可能有远端访问时主动注销该 workspace。

所有 Mock 块在启动前预加载，B 至少为逻辑块数，因此本入口不覆盖真实 GMM 并行
生产或硬件 ring 槽位动态填充；这些场景仍需单独集成验证。此入口验证功能与协议，
不把包含 Host 拷贝和会合的总时长当作 Combine kernel 性能。

## 无硬件回归

```bash
bash tests/megamoe_pooled/run_combine_distributed.sh cpu
bash tests/megamoe_pooled/run_combine_distributed.sh sanitize
bash tests/megamoe_pooled/run_combine.sh cpu
# 可选：同时运行真实 Queue 的 TileXR 编码回归
TILEXR_SOURCE_DIR=/path/to/TileXR bash tests/megamoe_pooled/run_combine.sh cpu
```

离线检查包含 8/16/24/32/256 rank 的路由与布局、空任务、尾块、epoch、精度和校验器
反例，以及启动参数、八进程成功标记、失败/超时和进程组收尾。它们不能证明设备
MTE/URMA 的可见性；真实多机结论必须来自目标环境全部 rank 的本次运行日志。

已在 CANN 9.2.0、两机各 8 张 NPU 上通过 EP16 正确性测试：BF16、T=8、TopK=6、
H=5120、16 AIV、两个 epoch，16/16 rank、32/32 轮次通过。测试代码版本为
`30734fba0783ca100ed870a3d8d99407ce8a6bc3`，未启用 Shared 或 RMS。
环境、产物哈希、日志位置、首次失败及 Runner 队列身份映射修正见
[Combine 验证记录](../../docs/specs/megamoe-pooled/05-combine-validation.md)。

EP16、每 rank BS256、H5120、TopK6、BF16、16 AIV 的官方 msprof 实测结果：
预热 10 次后采样 50 次，每轮取 16 个 rank 中最大的 kernel Task Duration，
P50 为 1623.321 us，平均 1656.684 us，P95 为 1907.205 us。独立正确性门禁及
全部 profiling 轮次均通过。该结果只覆盖预加载 Mock D/G 的独立 Combine；
计时口径、工具参数、产物哈希、统计及原始日志位置见上述验证记录。

## 日常 EP16 短测

当前推荐使用上面的三模式采集入口。以下低层入口和历史计时范围仍可用于专项回放；
历史耗时只属于其标注提交，不能当作收敛后代码的实测结果。


两端重新构建，使用相同端口和互异的 `--node-rank`。固定 `--nnodes 2 --tokens 256 --topk 6 --hidden 5120 --aivs 16 --clock-align 1 --clock-align-mode each`，默认 32 条 WQE。普通版每轮都校验输出及协议。只统计对应入口的 msprof Task Duration，按 epoch 取 16 卡最大值，比较 P50 和均值。

| 用途 | 构建和输出目录 | 轮次 | msprof 入口 |
|---|---|---|---|
| 普通版 | 默认构建 | `--iterations 30 --warmup 10` | `pooled_combine_snapshot` |
| 轻量阶段诊断 | `COMBINE_TRACE=light bash tests/megamoe_pooled/run_combine_distributed.sh build`，启动时加 `--build-dir .build/pooled_combine_light` | `--iterations 13 --warmup 3` | `pooled_combine_snapshot_light` |

D6 每 AIV 使用 128 B，Host 输出 `COMBINE_TRACE_LIGHT` 和原有 `COMBINE_START`。每条 JSON 包含 rank、epoch、worker、send_rows、reduce_tokens 和下文相同顺序的 9 个 ticks。轻量版省略逐行、Stop、CQ 计时及逐源 Ready 矩阵。每个正式 epoch 每卡有一条 COMBINE_CLOCK，按本轮模型换算。完整诊断保留给定位具体问题。

2026-12-21，准确提交 `00d682d6f8579b20da13a8fd7ec59e7458772df3` 已按该短测在
`.61/.62` 通过，两端普通 / 轻量版 Host/device 分别重编、对应产物哈希一致。
全部预热和正式轮次均执行原生正确性校验，两版均无本任务残留。

| 模式 | 正式样本数 | P50 (us) | 平均 (us) | P95 (us) | 最大 (us) |
|---|---:|---:|---:|---:|---:|
| 普通版 | 20 | 231.411 | 231.2982 | 232.047 | 232.492 |
| 轻量版 | 10 | 238.2805 | 239.1625 | 248.219 | 248.219 |

均为逐轮 16 rank 最大 msprof 耗时，排除时钟任务和校准/放行等待。
轻量版 P50 高 2.97%；采样窗口、二进制和 profiler 配置不同，差值不是纯打点开销。
10 个样本的 nearest-rank P95 等于最大值。普通 / 轻量版分别有 320 / 160 个
正式时钟模型，10 条轻量 COMBINE_START 全部一致；校正入口偏差不代表物理同步精度。
轻量记录共校验 3328 条，正式保留 2560 条，每 Send AIV 192 行、每 Reduce AIV 32 token。
本轮只测 WQE32 普通与轻量两项，详见
[本轮验证记录](../../docs/specs/megamoe-pooled/05-combine-validation.md#00d682d-ep16-plain-and-light-trace-pass-2026-12-21)及
[数值证据](../../docs/testing/results/combine-ep16-bs256-6162-00d682d-light-20261221.json)。

## 可选阶段诊断构建

`COMBINE_TRACE=1` 构建独立的 `pooled_combine_snapshot_trace` 入口和匹配 Host，
默认输出到 `.build/pooled_combine_trace`。普通构建仍使用原入口和产物目录：

```bash
COMBINE_TRACE=1 bash tests/megamoe_pooled/run_combine_distributed.sh build
python3 tests/megamoe_pooled/run_combine_distributed.py \
  --build-dir .build/pooled_combine_trace \
  --nnodes 2 --node-rank 0 --master-addr 192.0.2.10 \
  --tokens 256 --topk 6 --hidden 5120 --aivs 16 --iterations 53 --warmup 3 --timeout 600
```

另一端同时启动并设置 `--node-rank 1`。诊断入口使用原 Engine、DeviceIO 和队列，
增加独立输出参数，每 AIV 在独立的 512 B 槽内直接记录事件，退休时写汇总，
不参与跨核或跨 rank 同步。
Host 保留原正确性检查，另验记录身份、阶段顺序及发送行数/归约 token 数，输出
`COMBINE_TRACE` JSON 行。计数器为 `asc_get_system_cycle` 原始值；换算前须确认
目标型号/工具包频率，并以同轮官方 msprof Task Duration 检查时间尺度。

`ticks` 依次为入口、IO 初始化完成、首次 Send、DataDone、NotifyDone、首次
Reduce、ReduceDone、S0 发布 CEnd、退出。`work` 依次累计发送提交、DataDone 前
队列 service、MTE 排空、Reduce 调用的返回耗时。这些是调用区间，不是 DMA/NIC
独占硬件时间；跨 AIV 和异步搬运有重叠，不能简单累加。Reduce 开始前的区间
包含 Ready 门控等待，不是归约计算耗时。IO 构造前的时间包含入口配置读取。

**D1 明细**　原有 `ticks` 和 `work` 的顺序不变。第二个 128 B 存放以下
`detail` 字段。升级后需要一起重新构建 trace Host 和设备入口。

| 字段 | 统计范围 |
|---|---|
| `peer_init_ticks` | IO 构造后检查或构建索引并填充 peer 缓存的设备时间，Host 预构建时间在核外 |
| `stop_poll_ticks/count`、`local_stop_ticks/count` | 分别累计 Send 在 DataDone 前完整检查和只查 LocalStop 的时间与次数，字段后缀分别为 `_ticks`、`_count` |
| `row_metadata_ticks`、`row_batches` | 分段准备和行字段读取时间、非空尝试次数，背压恢复另计一次 |
| `slot_scan_ticks`、`slot_scan_count` | DataDone 前探测或恢复一个槽的总时间和次数，包含该次 transfer，不含独立的 Free 和待回收队列检查，与行、任务、停止及发送耗时存在重叠 |
| `task_load_store_ticks`、`task_load_count`、`task_store_count` | 保留历史字段，S1 不再访问 GM SlotTask，三项均为 0 |
| `cq_poll_count`、`cq_retired_count` | DataDone 前实际尝试读取 CQE 的次数及回收的 CQE 数，空队列不计，单个 CQE 可覆盖多个 WQE |
| `last_rank_ready_tick`、`last_ready_rank` | Reduce 核最后一次新命中 RankReady 的本地时间和发送 rank。每轮遍历全部未命中槽，同轮多次命中取遍历顺序的最后一个。该观测受 RouteReady 及轮询周期影响，无法推断网络到达顺序。纯 Send 核分别填 0 和 UINT32_MAX |

**D3 明细**　第三个 128 B 对应 `progress`。每轮还在全部 AIV 记录之后分配每个目标 128 B 的独立时间戳槽。Host 与设备 trace 必须一起重建。普通入口无这些输出。

| 字段 | 定义 |
|---|---|
| `stop_step/segment/ack/free/notify/reduce/finish` | 全程完整检查次数，分别覆盖调度入口和等待、发送段、SendDone、Free、DataDone 与通知、Reduce 批次与末尾、CEnd。各字段均带 `stop_` 前缀 |
| `reduce_stop_ticks`、`reduce_local_count` | Reduce 批首、批内和末尾的检查总 ticks，及批内 LocalStop 次数。门控等待单独计入 step |
| `submitted_blocks`、`bypass_blocks`、`peak_pending` | 本核已提交块数、其中旁路提交块数、待回收项数峰值。空分段计入已提交块 |
| `nonempty_drains` | MTE 实际有搬运需要排空的次数 |
| `last_data_wqe_tick`、`last_data_cqe_tick`、`last_ack_tick` | 最后一次数据门铃提交、最后一次观测到数据 CQE 回收、最后一次发布 SendDone。未发生的事件留 0 |
| 顶层 `ready_submit_ticks` | 由每个 Send 核导出其负责的目标 rank 到本地提交 tick 的映射。URMA 记录入队成功，MTE 与自环记录写入调用返回。跨卡可读性仍由传输完成条件保证 |

**D4 明细**　第四个 128 B 对应 `diagnostics`。前三个区域的偏移保持不变。

| 字段 | 定义 |
|---|---|
| `config_loaded_tick`、`io_built_tick`、`peers_done_tick` | 入口配置读取和分支选择完成、IO 构造完成、peer 初始化完成 |
| `first_poll_tick`、`last_poll_tick` | DataDone 前首次、末次实际尝试读数据 CQE 的轮询批次起点，未尝试时为 0 |
| `inner_polls`、`inner_cqes` | 发送循环内 C6 的尝试和回收数，已计入总 CQ 计数。其耗时同时包含在槽位扫描和队列 service 中 |
| 顶层 `ready_observed_ticks` | 每个 Reduce 核按发送 rank 排列的首次命中时间。每 AIV 在 ReadyStamp 之后占 `8 × align_up(world,16)` 字节，纯 Send 核输出空数组 |

**D5 明细**　每 AIV 的记录仍占 512 B。`diagnostics` 从 7 项扩展至 16 项，末尾新增字段如下。

| 字段 | 统计范围 |
|---|---|
| `first_data_wqe_tick` | 首次数据 Doorbell 提交返回后的 tick，未提交为 0 |
| `data_doorbells`、`data_wqes` | 实际数据批数及总条数，含尾批，排除 Ready 和 Abort。两者相除可得平均每批条数 |
| `mte_send_ticks`、`urma_send_ticks` | 成功提交的 Send 调用分路径累计，含调用内的背压检查和满批提交。重试失败耗时只计入总 Send |
| `window_drains`、`wait_drains`、`pressure_drains`、`abort_drains` | 非空 MTE 排空次数，分别来自四块边界、槽等待、提交压力和异常退出。用 `progress.nonempty_drains` 减这四项得到正常尾部次数。失败轮不进入正常统计 |

R3 路由准备后的首个 Reduce 打点在首次 Return 预取前，预取调用耗时也纳入 `work` 中的 Reduce 项。R3 只在 RouteReady 之后提前读取路由元数据，收齐全部 RankReady 后才读取数据。单次对齐时后续 epoch 使用首轮模型，逐轮对齐时每个 epoch 使用本轮模型。

校准成功后，rank 0 在每个正式轮次输出 `COMBINE_START`，复用原校验会合汇总各 rank 最早的 AIV 入口 tick。`entry_skew_ticks` 是各卡入口校正后的最大值减最小值，受校准误差和后续时钟漂移影响。它和放行算子的 `release_skew` 分别反映实际入口与放行偏差。

长尾分析按同一 trace 采样的 rank 和 epoch 对齐 msprof 及 JSON。选取该轮最慢 rank，在其本地时间轴比较数据提交、CQ 回收、SendDone、逐目标 Ready 提交和 Reduce 开始时间。跨卡时钟未校准时不得相减。普通版和 trace 分开运行，即使 epoch 编号相同也无法一一对应慢轮。

分布式快照在每轮 Host 校验后预构建通道索引。普通与 trace 两个入口都使用这份索引。
单 AIV 的 RowDesc 和 peer 访问保留原路径，`row_batches` 仍统计非空尝试次数。

插桩构建只用于诊断。报告其相对独立、未插桩基线的时间变化；不要把插桩结果
替代性能基线。原始记录和 msprof 应按 rank、epoch 对齐，先剔除预热，再分析。

2026-12-20 已在 `.62/.63` 完成同一 Shape 的普通版基线及阶段诊断，候选为
`e62965095c58f77f7922f2ac360677d163002999`。普通版 P50 为 1595.223 us、
P95 为 2049.523 us；trace P50 为 1604.338 us。全部 16 rank 通过，保留
2560 条阶段记录，并通过与官方 Task Duration 的时间尺度校验。
rank 3 的 Reduce Ready 等待中位数约 1255 us，Reduce 阶段约 257 us；
Send 初始化完成至 DataDone 约 1093 us。这些并行区间不能相加。
阶段表、调用区间残差、流水线指标和范围见
[验证记录](../../docs/specs/megamoe-pooled/05-combine-validation.md)，
复现脚本及新 Bridge 启动方式见
[绿区交接](../../docs/testing/megamoe-pooled-combine-green-zone.md)。

随后已在 `.59/.61` 验证提交 `f874482cffa6406d118b50a528e9ddab43654daf`：
同一 Shape 普通版 P50 为 **1075.8625 us**，平均 1079.48972 us，P95 为
1117.863 us；trace P50 为 1082.802 us。全部 16 rank、三个阶段通过，
保留 2560 条有效 AIV 记录，无本任务残留。rank 3 的 Send 数据阶段中位数为
696.572 us，Reduce Ready 等待为 847.4515 us，Reduce 阶段为 141.9215 us。
相对旧数据的变化涉及不同机器组合，不是严格同机 A/B；完整数值、阶段范围、
原始日志路径及复现步骤仍见上述验证记录和交接文档。

历史 `92bb096ab0887f9480bdfb547a0ca9a91627f0ce` 已在同一 `.59/.61` 重编
普通版和 256 B 打点版的 Host、设备端，并在空闲后完成三阶段验证。普通版
50 轮逐轮最大耗时 P50 为 **651.1665 us**、平均 **717.33674 us**、P95
**1054.448 us**、最大 **1351.907 us**；trace P50 为 **667.089 us**。
全部 16 rank 通过，保留 2560 条有效 AIV 记录，16 项明细校验通过。

rank 2 的 Send 数据阶段平均 305.555 us，其中完整 Stop/Abort 轮询累计
167.537 us；Row 元数据读取约 10.730 us。槽扫描 211.802 us 包含这些子调用。
Reduce Ready 门控中位等待 438.535 us，与 Send 并行；Reduce 阶段 143.804 us。
相对同机上一轮 P50 观察下降约 39.47%，但尾部波动增大：50 轮中 3 轮超过
1 ms，最大值更高，且没有交错 A/B。结果和原始路径见
[本轮数值证据](../../docs/testing/results/combine-ep16-bs256-5961-92bb096-20261220.json)
及[阶段与明细图](../../docs/testing/results/combine-ep16-bs256-5961-92bb096-stage-timeline.svg)。

历史 `072162acc8091eacebc7081e7332d9e5f0fbdb29` 已在 `.59/.61` 重编 Host/device，
通过同一 EP16 BS256 三阶段验证。普通版 50 轮逐轮最大值的 P50 为
**463.7125 us**、平均 **569.99078 us**、P95 **982.058 us**、最大 **2538.889 us**；
Trace P50 为 **471.934 us**。全部 16 rank 通过，384 B AIV 记录和每目标
128 B 时间戳全部校验通过，无本任务残留。

rank 2 的 Send 阶段平均 194.581 us，完整 Stop 轮询累计 84.228 us；每核槽位
探测 12 次，GM SlotTask 读写为 0。Reduce 阶段中位数 52.458 us，调用计时
不再包含原有逐 token 完整停止检查，不能据调用值推断纯计算耗时。
普通版有一轮达到 2.539 ms，独立十轮 Trace 没有复现它；两次运行不能按相同
epoch 编号对齐。P50 相比同机上一版观察下降 28.79%，最大值更高，尚无交错 A/B。
原始路径和口径见[本轮数值证据](../../docs/testing/results/combine-ep16-bs256-5961-072162a-20261220.json)
及[时间线和本地完成里程碑](../../docs/testing/results/combine-ep16-bs256-5961-072162a-stage-timeline.svg)。

历史 once 模式 `29637e1ede7603d8071837ef9b5969e3b26c03c1` 已在 `.61/.62` 同步重编
普通版/Trace 的 Host、设备端和时钟算子，并通过相同 Shape 的 EP16 三阶段测试。
普通版显式使用 `--iterations 60 --warmup 10 --clock-align 1`，Trace 使用
`--iterations 53 --warmup 3 --clock-align 1`，两者各保留 50 个逐轮 16 rank
最大值。正确性使用 2 轮、显式 warmup 0、clock-align 1。全部 16 rank 通过，
两端正常退出，无本任务残留。

普通版 P50 **334.851 us**、平均 **372.57948 us**、P95 **630.613 us**、最大
**869.927 us**；Trace P50 **348.7395 us**。两个时钟算子按入口名从统计排除。
512 B AIV 记录、每目标 128 B 时间戳及逐源 Ready 观测均通过解析校验；EP16
每 rank 每轮 Trace 输出 12288 B，全部 13568 条 AIV 记录校验，保留 12800 条。

每卡每阶段只校准一次，rank 0 双向 IPC 邮箱交换和定时放行实际通过。Trace
首个正式 epoch 4 的模型校正入口偏差为 0.106 us，后续 49 轮中位偏差
104.166 us、最大 483.260 us；单次放行不约束后续 Host 启动。逐轮入口偏差与
最大耗时相关系数为 0.996381。选定慢轮中较晚进入的源 rank 自身约 253–257 us，
同轮可见较长的 Host 启动调用，支持启动偏差对 collective 等待的贡献，未确定
Runtime/OS/设备队列内部原因。Host 时间只能在同一主机比较，初始校准误差不涵盖
后续漂移，Ready 提交与观测时间差不能直接作为网络时延。

该轮与上一版的机器组合和时钟/预热条件不同，不能据 P50 变化宣称单项代码加速。
完整产物哈希、命令、统计和范围见
[本轮验证记录](../../docs/specs/megamoe-pooled/05-combine-validation.md#29637e1-ep16-with-explicit-warmup-and-one-time-clock-alignment-pass-2026-12-20)、
[数值证据](../../docs/testing/results/combine-ep16-bs256-6162-29637e1-20261220.json)和
[Host / 校正设备时间线](../../docs/testing/results/combine-ep16-bs256-6162-29637e1-clock-timeline.svg)。

2026-12-21 已按 **`57665ca` → `c9ff990`** 在同一 `.61/.62` 完成逐轮对齐对比，
两版 Host/device 均重新编译，正确性、普通版和 Trace 全部 16 rank 通过，无本任务残留。
普通版使用 `--iterations 60 --warmup 10 --clock-align 1 --clock-align-mode each`；
Trace 使用 `--iterations 53 --warmup 3 --clock-align 1 --clock-align-mode each`。
各保留 50 个逐轮 16 rank 最大耗时，全部每卡 50 次校准和 Trace 的 50 条
`COMBINE_START` 校验通过。统计排除两个时钟算子，不含校准及定时等待。

| 模式 / 版本 | P50 (us) | 平均 (us) | P95 (us) | 最大 (us) |
|---|---:|---:|---:|---:|
| 普通版 / 57665ca | 257.529 | 257.414 | 258.933 | 259.314 |
| 普通版 / c9ff990 | 214.406 | 214.607 | 216.027 | 218.763 |
| Trace / 57665ca | 270.311 | 270.308 | 272.229 | 272.716 |
| Trace / c9ff990 | 266.387 | 266.774 | 269.551 | 271.391 |

普通版 P50 下降 **16.74%**，约 **1.20×** 加速；Trace P50 下降 1.45%。
Trace 中 rank 3 每 Send AIV 非空 MTE 排空 12 → 3 次，累计 28.098 → 6.601 us；
优化版为 96 条数据 WQE / 3 次门铃、3 次 window 排空，pending 峰值 6 → 8。
优化版按默认 32 条 WQE 构建；本轮未测 64 条的 NPU 性能。

两版均核对全部 13568 条 AIV 记录，保留 12800 条。记录仍为 512 B，但优化版
诊断字段从 7 扩展到 16，需同步新 Host/device 和离线解析器。逐轮模型入口偏差
中位为 0.125 / 0.103 us，而每卡校准误差半宽最大约 3.1 us，不能宣称物理亚微秒
同步精度。两版在同机独立窗口顺序运行，没有交错 A/B 或单项消融；Trace 与普通版
的差值不是纯打点开销。详见
[本轮验证记录](../../docs/specs/megamoe-pooled/05-combine-validation.md#57665ca-versus-c9ff990-ep16-with-per-epoch-clock-alignment-pass-2026-12-21)、
[数值证据](../../docs/testing/results/combine-ep16-bs256-6162-57665ca-c9ff990-each-20261221.json)和
[Trace 对比图](../../docs/testing/results/combine-ep16-bs256-6162-57665ca-c9ff990-each-profiling.svg)。

## 历史 V0–V9 实验

以下实验说明、数值和表格保留原始记录。命令只适用于
[`0e5cfd6`](https://github.com/LingquLab/DeepGEMM-Ascend/tree/0e5cfd6) 及其对应历史提交；
当前分支已移除 `run_combine_variants.py`、实验环境变量和版本选择。
历史完整入口见 [0e5cfd6 测试说明](https://github.com/LingquLab/DeepGEMM-Ascend/blob/0e5cfd6/tests/megamoe_pooled/COMBINE_DISTRIBUTED.md)。

### F1、S6、B4 单项和组合对照

默认仍为 V1：R3=1、M2=0、WQE32，新增的 F1/S6/B4 默认全部关闭。
三个环境变量 `COMBINE_F1`、`COMBINE_S6`、`COMBINE_B4` 分别取 0 或 1，
支持任意组合；两端 Host/device 必须一起重编。启动时跨 rank 比较全部六项
编译配置，`COMBINE_BUILD` 也记录这三个新开关。

统一入口固定 EP16、BS256、H5120、TopK6、BF16、16 AIV、逐轮时钟对齐。
普通版预热 10 轮、正式 20 轮；D6 预热 3 轮、正式 10 轮。

| 名称 | 配置 |
|---|---|
| v1 | V1 基线 |
| v4 | V1 + F1 提前收尾检查 |
| v5 | V1 + S6 分组错误 epoch 读取 |
| v6 | V1 + B4 RowDesc 双缓冲预取 |
| v7 | V1 + F1 + S6 + B4 |
| v8 | V1 + F1 + S6 |
| v9 | V1 + F1 + B4 |

在两台机器分别构建默认五组候选 v1/v4/v5/v6/v7（此步骤不启动 NPU）：

```bash
python3 tests/megamoe_pooled/run_combine_variants.py build
```

在机器 0、1 分别运行；将地址改成机器 0 的地址，两端选择相同版本和顺序：

```bash
# 机器 0
python3 tests/megamoe_pooled/run_combine_variants.py run 0 192.0.2.10 --variants v1 v4 v5 v6 v7
# 机器 1
python3 tests/megamoe_pooled/run_combine_variants.py run 1 192.0.2.10 --variants v1 v4 v5 v6 v7
```

只测一项时，将两端的 `--variants` 改为 `v1 v4`、`v1 v5` 或 `v1 v6`。
每次调用输出本次的 `node0.json` 或 `node1.json` 路径。将同一次双端运行的
两个报告放到同一台机器后汇总：

```bash
python3 tests/megamoe_pooled/run_combine_variants.py summary /path/to/node0.json /path/to/node1.json
```

汇总默认相对 v1 计算变化率，仍按每轮 16 rank 最大值计算 P50/Mean/P95。
`--baseline v0` 可用于显式选择的历史 V0–V3 对照。每个产物目录有开关及哈希
清单；旧清单必须重建。普通版端口为 `29930 + 版本编号`，D6 再加 10；
`--port` 可更换基址，应预留连续 20 个端口。测试应沿用外层逐组设备占用监控和干扰批次排除规则，
此 CLI 本身不实现设备预留或占用监控。

选出最快版本后，两端分别补测 D6，例如 v4：

```bash
# 机器 0；机器 1 将 0 改成 1。自动构建对应的 light Host/device。
python3 tests/megamoe_pooled/run_combine_variants.py run 0 192.0.2.10 --light v4
```

### 以 V4 为基线补测组合

本组固定 R3=1、M2=0、WQE32，选择 V4（F1）、V8（F1+S6）、V9（F1+B4）
和 V7（三项全开），比较 S6、B4 在 F1 基础上的收益。仅构建和运行这四组普通版，
每组预热 10 次、正式 20 次；逐组等待两端设备空闲并监控进程。

```bash
# 两端分别构建这四组
python3 tests/megamoe_pooled/run_combine_variants.py build --variants v4 v8 v9 v7
# 机器 0；机器 1 同时执行并将 0 改为 1
python3 tests/megamoe_pooled/run_combine_variants.py run 0 192.0.2.10 --variants v4 v8 v9 v7
# 合并两端报告，以 V4 为基线
python3 tests/megamoe_pooled/run_combine_variants.py summary node0.json node1.json --baseline v4
```

这次补测只采集普通版。统一入口的默认候选和默认汇总基线仍为上述五组及 V1，
因此本组须显式传入 `--variants` 和 `--baseline v4`。

准确提交 `378ec1b` 已在 `.61/.62` 完成四组补测，均在第 1 次采集通过，
16 rank 正确性通过，周期监控未观测到额外进程。单位 us，每组正式 20 个逐轮
16 rank 最大同名 Combine task duration：

| 版本 | P50 | Mean | P95 | P50 相对 V4 |
|---|---:|---:|---:|---:|
| V4 / F1 | 190.6035 | 190.81905 | 191.998 | 0% |
| V8 / F1+S6 | 189.557 | 189.40505 | 190.440 | −0.55% |
| V9 / F1+B4 | 191.923 | 192.1712 | 194.273 | +0.69% |
| **V7 / 三项组合** | **188.9135** | **188.95715** | **190.051** | **−0.89%** |

V7 仍最快，比 V8 的 P50 再少 0.6435 us（0.34%）；B4 在仅有 F1 时较慢，
在 F1+S6 上叠加则有小幅下降。每组仅一个顺序窗口，不能据此断言稳定收益或
孤立机制归因。详见[本轮报告](../../docs/specs/megamoe-pooled/05-combine-validation.md#378ec1b-v4-v8-v9-v7-f1-combinations-pass-2026-12-21)。

本地 CPU 或 sanitizer 回归可直接用开关选择，不需要 CANN：

```bash
COMBINE_F1=1 bash tests/megamoe_pooled/run_combine.sh cpu
COMBINE_S6=1 bash tests/megamoe_pooled/run_combine.sh cpu
COMBINE_B4=1 bash tests/megamoe_pooled/run_combine.sh cpu
COMBINE_F1=1 COMBINE_S6=1 COMBINE_B4=1 bash tests/megamoe_pooled/run_combine.sh sanitize
```

自定义组合也可用相同环境变量调用 `run_combine_distributed.sh build BUILD_DIR`，
再通过 `run_combine_distributed.py --build-dir BUILD_DIR ...` 运行。

准确提交 `a5b9d33` 已在 `.61/.62` 完成上述五组实测。单位 us，统计各正式轮次
16 rank 最大的同名 msprof Combine task duration，每组 20 次：

| 版本 | P50 | Mean | P95 | P50 相对 V1 |
|---|---:|---:|---:|---:|
| V1 | 195.2885 | 195.25725 | 197.262 | 0% |
| V4 / F1 | 190.8685 | 190.967 | 192.719 | −2.26% |
| V5 / S6 | 194.690 | 194.7073 | 195.843 | −0.31% |
| V6 / B4 | 197.155 | 196.96355 | 198.083 | +0.96% |
| **V7 / 三项组合** | **189.243** | **189.3484** | **190.655** | **−3.10%** |

五组均首次通过，周期监控未观测到额外进程；最快 V7 的 D6 同样首次通过，
正式 10 次 P50 **191.1775 us**、Mean **191.3341 us**、P95 / Max **192.679 us**。
普通版和 D6 的采集设置不同，P50 相差 +1.02% 不能单独归因于打点开销。
这是一次顺序窗口对照，S6 的小幅变化尚不证明稳定收益；周期观测也不代表设备独占。
详见[实测报告](../../docs/specs/megamoe-pooled/05-combine-validation.md#a5b9d33-f1-s6-b4-and-fastest-v7-light-pass-2026-12-21)。

### V0 到 V3 统一对照

在同一个提交上构建四套独立的 Host 和设备产物。显式选择 `--variants v0 v1 v2 v3`，每台机器一次命令完成四次构建。单个二进制的 WQE 批量、UB 布局及读取策略在编译期确定。各版本的输出目录位于 `.build/pooled_combine/variants/` 下，分别保存 SHA256 和开关。普通构建脚本的默认值保持 V1。

| 目录 | 对照内容 | COMBINE_R3 | COMBINE_M2 | COMBINE_WQE_BATCH |
|---|---|---:|---:|---:|
| v0 | `86482e8` 基线 | 0 | 0 | 32 |
| v1 | 仅提前解析 ReturnMap，对应 `00dabe7` | 1 | 0 | 32 |
| v2 | 仅改变 Z 和 Return 的整行读取策略 | 0 | 1 | 32 |
| v3 | 仅将 WQE 批量增至 64 | 0 | 0 | 64 |

两台主机使用相同源码和工具链，按上文加载 CANN 并设置 `TILEXR_PREFIX`，确保 `msprof` 在 PATH 中。两端各设置 `NODE_RANK` 为 0 或 1，`MASTER_ADDR` 为节点 0 的 IPv4 地址。先完成两端构建，再在设备可用时两端同时运行。普通组使用 29930 至 29933，轻量组使用 `29930 + 版本编号 + 8`，可在两端的 run 后加相同的 `--port 起始端口`。加 `--dry-run` 可查看命令。

```bash
tool=tests/megamoe_pooled/run_combine_variants.py
python3 "$tool" build --variants v0 v1 v2 v3
python3 "$tool" run "$NODE_RANK" "$MASTER_ADDR" --variants v0 v1 v2 v3
```

以上 `run` 顺序启动 v0、v1、v2、v3。沿用下方 EP16 短测配置，每组预热 10 轮、正式 20 轮，逐轮校准和校验。每个 rank 独立采集 msprof，保留日志、CSV 和 `launch.json`。仅选择 `pooled_combine_snapshot`，按每卡任务时间排序后丢弃预热。每端最后打印本次报告路径。将本次两端的 JSON 放在同一台机器上运行汇总，路径以实际输出为准。

```bash
python3 "$tool" summary /path/to/node0.json /path/to/node1.json --baseline v0
```

汇总先比较两端产物哈希和配置，再按 epoch 取 16 rank 的最大 Task Duration，输出 P50、均值、P95、相对 V0 的耗时变化百分比及 P50 最低的版本 `fastest`。只对该版本在两端各补测一次 D6。以下示例假定最快版本为 v2，命令会单独构建对应的轻量版并采集 3 轮预热、10 轮正式数据。

```bash
python3 "$tool" run "$NODE_RANK" "$MASTER_ADDR" --light v2
```

2026-12-21，准确提交 `a1c7be3d7a24a87c08a838880aad4ff231809bf0` 已在 `.61/.62`
完成四组实测，每组正式 20 次，全部 16 rank 逐轮校验通过。接受样本的结果如下：

| 配置 | P50 (us) | Mean (us) | P95 (us) | P50 相对 V0 |
|---|---:|---:|---:|---:|
| V0 | 214.590 | 214.7295 | 217.207 | 0% |
| V1 | 195.052 | 195.41735 | 197.159 | −9.10% |
| V2 | 213.1455 | 213.5392 | 216.001 | −0.67% |
| V3 | 221.5285 | 221.47975 | 223.959 | +3.23% |

本轮最快为 **V1**，以 `--light v1` 构建并补测，正式 10 次 P50 **197.4255 us**、
Mean **197.6018 us**、P95 / Max **199.664 us**。轻量记录共校验 3328 条，保留 2560 条。
轻量 P50 高 1.22%，包含二进制、采样窗口和 profiler 配置差异，不能单独解释为打点开销。

统一 CLI 本身不检测并发任务。本轮操作层逐组等待两端空闲，调用未修改的 `run_phase`
并观测 NPU PID；出现额外进程或未知状态即作废该组，等待空闲后重测。首轮受干扰批次
整批排除，重测中 V0 和轻量版各自第一次尝试也因额外 PID 被排除。最终接受样本均无
观测到的额外 PID 或未知状态，无本任务残留；周期采样不等于资源独占。
详细配置、产物、进程观测和适用范围见
[验证记录](../../docs/specs/megamoe-pooled/05-combine-validation.md#a1c7be3-v0-v3-and-fastest-v1-light-pass-2026-12-21)与
[数值证据](../../docs/testing/results/combine-ep16-bs256-6162-a1c7be3-variants-20261221.json)。
