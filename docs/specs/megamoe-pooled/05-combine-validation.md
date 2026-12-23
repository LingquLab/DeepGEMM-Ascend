# Combine v2 implementation and validation

## D7 通信与核数配比实测（2026-12-21）

准确提交 `e562653e08e617d60de3538bc542fd0b25655206` 已在 POD3 `.61/.62`
完成两端部署、七组 Host/device 重编及 EP16 实测。固定 BS256/rank、H5120、
TopK6、BF16、16 AIV、WQE32 和逐轮时钟校准；两端对应产物哈希一致。

| Send+Reduce | plain P50（us） | plain P95（us） | d7 P50（us） |
|---|---:|---:|---:|
| 8+8 | 188.6585 | 194.157 | 194.9180 |
| 10+6 | **184.4650** | **185.585** | **189.9595** |
| 12+4 | 193.8785 | 194.776 | 197.8145 |

普通版每组预热 10 轮、正式 20 轮；D7 和 8+8 的 D7-token 均预热 3 轮、正式
10 轮。kernel 指标按每轮 16 rank 最大 msprof Task Duration 汇总。本批 10+6
的 plain P50 较 8+8 低 **2.22%**。D7 显示增大 Send 分工时发送推进变快，
但 Reduce 拖尾增加；各阶段为分布统计，不能直接相加为同一关键路径。

8+8 D7-token 的“收齐 Ready 到首个输出写回完成被观察到”P50 为 **3.4635 us**、
P95 为 **3.820 us**，不代表从 kernel 或模型请求开始计算的首 token 延迟。
合计 **2272 rank-round** 校验通过，**2808 次**设备观测未发现额外 PID、未知
状态或监控错误；周期观测不能证明资源独占。12+4 首次在启动前受端口绑定检查
阻塞，未启动 NPU，保留回执后使用独立端口完成；已通过组未重复执行。

[完整报告、阶段分析和复测命令](../../testing/results/combine-ep16-bs256-6162-e562653-20261221/ep16-e562653-report.md)、
[选定数值证据](../../testing/results/combine-ep16-bs256-6162-e562653-20261221/ep16-e562653-selected-evidence.json)
与报告同目录的 CSV/SVG 一并保存。原始 rank 日志、完整时间线、占用和 profiler
数据保留在绿区，准确路径见报告。对应代码及 D7 指标口径见
[测试说明](../../../tests/megamoe_pooled/COMBINE_DISTRIBUTED.md#d7-通信时间线与首-token-测量)。

## V8 代码收敛（2026-12-21）

基于 `0e5cfd6` 固化其 V8 生产选择：R3 + F1 + S6、WQE32，正常 Cache 策略。
删除 R3/M2/F1/S6/B4/WQE64 的实验配置、旧归约路径、B4 状态/UB 规划和 `rows.hpp`。
保留可配置 Send 分工、四块 MTE 窗口、整行三缓冲、Z 直发、WQE 模板、Reduce
输入/输出双缓冲及全卡 RankReady 汇合。公共协议和布局未修改。

测试入口改为 `run_combine_profile.py` 的 plain/light/full，分别使用原生普通、D6
和 D5 入口，保留逐轮时钟同步、msprof 精确名称筛选及逐轮 rank 最大值统计。
原外层 wrapper 的空闲检查、PID 归属采样和污染判定移入 `combine_occupancy.py`；
原始观测保存在 `occupancy.json`，额外 PID、未知状态或监控错误拒绝性能样本。
跨 rank 构建契约改为核对实际 Send 数、Reduce 片宽、WQE 和 Trace 模式。

本地验证结果：

- `run_combine.sh cpu` 和 `sanitize` 通过，包含公共 ABI、精度、R3 缓存满回退、
  F1 延迟条件/晚到 Abort、S6 多错误竞争，以及动态槽位复用和异常退出。
  配置本地 TileXR 源头文件及测试桩后，同一入口的 WQE32 编码回归也通过，
  不再需要外加缓存枚举声明。
- `run_combine_distributed.sh cpu` 和 `sanitize` 通过：8/16/24/32/256 rank 快照，
  2/16 rank 时钟、五项启动器和七项三模式/采集/汇总/占用测试。首次与多个编译
  并行时，未修改的启动器 1 秒门限用例遇到超时；确认启动器及其测试与 `0e5cfd6`
  字节一致后，无并行编译负载重跑全部通过，未修改或放宽门限。
- `COMBINE_SLICE_CHANNELS=1024 ... run_combine.sh cpu` 通过。6 Send + 10 Reduce
  的独立 CPU 回放覆盖空 rank、延迟 RouteReady、尾块及 B=1/3 的复用，结果通过。
- 普通、D6 和 D5 设备预处理结果与历史 V8 选择对照：忽略空白、已删除的常量
  配置断言、32 的字面量后缀及无效形参/局部变量后，生产 token 序列相同。
  三种模式的 Host 和设备入口均通过 C++ 替身语法检查。
- 受版本管理的生产/测试代码已无六项实验宏或 B4 流水引用，历史 JSON/SVG
  产物未修改；原有验证章节和数据继续保留。

实现时本机无 bisheng、msprof 或 NPU；随后准确提交 `b45a6f4` 已在 `.61/.62`
完成两端 CANN 普通版重编和 EP16 测量，P50 **189.2425 us**、Mean
**189.3624 us**、P95 **190.743 us**。480 rank-round 校验通过，内置监控的
624 次设备观测无额外 PID、未知状态或监控错误。详见[本轮实测](#b45a6f4-consolidated-v8-plain-pass-2026-12-21)。
预处理和替身检查不验证设备事件时序；历史 V8 的 189.557 us 仍属于 `378ec1b`。
历史 V0–V9 的完整开关、命令和复现代码使用 `0e5cfd6`，当前三模式命令见
[测试说明](../../../tests/megamoe_pooled/COMBINE_DISTRIBUTED.md#普通轻量和完整采集入口)。

## V4 基线上的组合补测（2026-12-21）

准确提交 `378ec1bc55bc253fca10970147e1fc6cdd053d17` 已在 `.61/.62` 完成
V4/V8/V9/V7 普通版测试，保持 R3=1、M2=0、WQE32、逐轮对齐，每组预热
10 次、正式 20 次。V7 最快，P50 **188.9135 us**，较 V4 **190.6035 us**
低 **0.89%**；V8 为 **189.557 us（−0.55%）**，V9 为 **191.923 us（+0.69%）**。
全部接受组的 16 rank 校验通过，首次采集均被接受，周期监控未观测到额外进程。
详见[完整实测](#378ec1b-v4-v8-v9-v7-f1-combinations-pass-2026-12-21)。

## F1、S6、B4 开发验证（2026-12-21）

基于 `489e02b` 开发，准确提交 `a5b9d33a4d068cff40920be199aa730ca5fa0210`
随后已在 `.61/.62` 完成五组 CANN 目标构建及 EP16 实测。V7 最快，普通版
P50 **189.243 us**，较同批 V1 **195.2885 us** 低 **3.10%**；V7 D6 P50
**191.1775 us**。六组接受尝试均首次通过，监控未观测到额外进程。
详见[实机结果](#a5b9d33-f1-s6-b4-and-fastest-v7-light-pass-2026-12-21)。
默认保持 V1（R3=1、M2=0、WQE32），新增 `COMBINE_F1/S6/B4` 默认均为 0。
统一入口新增 v4=F1、v5=S6、v6=B4、v7=三项组合，默认构建和运行 v1/v4/v5/v6/v7；
可用 `--variants` 选组，汇总默认相对 v1，历史 V0–V3 使用显式选择和 `--baseline v0`。
[完整命令](../../../tests/megamoe_pooled/COMBINE_DISTRIBUTED.md#f1s6b4-单项和组合对照)。

- V1 上 F1/S6/B4 的全部八种开关组合通过 `run_combine.sh cpu`，覆盖公共 ABI、
  动态槽位和代次复用、旁路发送、背压、空任务、精度及停止路径。
- 三项全开的 `run_combine.sh sanitize` 通过 ASan/UBSan。新增回归分别扣住
  NotifyDone、ReduceDone、RankReady 和最终代次 Free，并在条件缓存后注入 Abort；
  S6 覆盖干净扫描、多错误竞争、过期 epoch 和不足四项的尾组。
- B4 的 CPU 适配器延迟到等待事件时才读取 RowDesc 源，检查读取期间 PlanReady
  代次未变且 Free 未提前。2/16 AIV 回放验证仅有 PlanReady 时预取元数据、
  GDone 延迟时不发下一块载荷、背压后复用后缀、Abort 排空元数据及跨代槽位复用。
  UB 回归确认 8 Send 核的两份 320 B 缓冲在原 scratch 内，载荷和 peer 缓存地址不变；
  完整 128 行分段和 UB 空间紧张时的同步路径容量检查通过。
- 三项全开的分布式 CPU 和 sanitizer 回归通过，覆盖 8/16/24/32/256 rank 快照及
  2/16 rank 逻辑时钟。五项启动器、四项配置/筛选/汇总/命令选择测试通过；
  两端下一轮完整候选的 dry-run 和非法开关拒绝检查通过。
- WQE32/64 的实际 Queue 编码回归通过，使用本地 TileXR 头文件和测试桩，
  额外提供 CPU 所需的缓存模式枚举声明。确认 WRITE/Ready 字节、SQ/CQ 背压、
  短批、计数和队列回绕；这些结果不验证硬件通信可见性。
- V1、v4、v5、v6、v7 的普通、D6 和完整 Trace 设备入口均通过 C++ 替身语法检查；
  三项全开 Host 的三种模式也通过替身语法检查。替身沿用真实 engine、DeviceIO、
  transport、Reducer 和 Trace 调用结构，用声明替代 CANN intrinsic/SIMD 与 ACL，
  不代表 bisheng 支持、设备事件时序或性能已通过。

本轮在两端重编全部对应 Host/device，逐组检查空闲并监控进程。普通版每组
10 次预热、20 次正式，逐轮对齐；最快 V7 的 D6 为 3 次预热、10 次正式。
下方 195.052 us 属于历史 `a1c7be3` V1；本轮比较使用重新构建和测量的 V1。

## V0 至 V3 单项对照验证

[历史统一测试入口](https://github.com/LingquLab/DeepGEMM-Ascend/blob/a1c7be3d7a24a87c08a838880aad4ff231809bf0/tests/megamoe_pooled/COMBINE_DISTRIBUTED.md#v0-到-v3-统一对照)在同一源码快照上分别构建基线、R3、M2 和 WQE64。V2 和 V3 均关闭 R3，V3 复用现有的 64 条 WQE 配置。普通版和 D6 分开构建。

- 四组配置通过本地 CPU、ASan/UBSan、公共 ABI 和 TileXR `f7508411` 队列回归。分布式用例、启动器、候选配置、CSV 过滤和逐轮最大值汇总测试通过。
- 四组的普通、轻量和完整入口以 C++ 测试替身检查 Host 和设备语法。替身下普通版设备预处理结果与相应基线核对，V0 对应 `86482e8`，V1 对应 `00dabe7`，V2 仅有两处读取策略变化，V3 对应 `86482e8` 的 WQE64 构建。
- 已用编译器和 msprof 替身回放批量构建、两端各 8 个进程、采集汇总和单组 D6。实现时蓝区没有 CANN 或 NPU，CPU 结果无法评价缓存策略的性能。

准确提交 `a1c7be3d7a24a87c08a838880aad4ff231809bf0` 随后已在 `.61/.62` 完成四套 Host/device 重编和逐组进程观测下的 EP16 测试。V1 最快：P50 **195.052 us**，较 V0 的 **214.590 us** 低 **9.10%**；V2 为 **213.1455 us**，V3 为 **221.5285 us**。最快 V1 的 D6 P50 为 **197.4255 us**。全部接受样本的 16 rank 校验通过；首轮受干扰批次、V0 和 D6 各自第一次受干扰尝试均已排除。详见[本轮实测](#a1c7be3-v0-v3-and-fastest-v1-light-pass-2026-12-21)。

## R3 等待 RankReady 时提前解析 ReturnMap

以 `86482e8` 为对照，只修改专用 Reduce 核的路由解析时机。保留 8+8 默认分工、WQE32、D6 和原有通信协议。原始 R3 版本默认启用；当前统一对照通过 `COMBINE_R3` 独立控制。

- 在 WQE32 下，用 `run_combine.sh` 和 `run_combine_distributed.sh` 执行 CPU、ASan/UBSan 回归，公共 ABI、TileXR `f7508411` 编码、多机启动器和时钟回放均通过。强制 Q=1024 的 CPU 分片回退通过。普通、轻量和完整快照入口通过 C++ 替身语法检查。
- 单 rank、BS256、H5120、TopK6、BF16、16 AIV 的 CPU 回放延迟 GDone。每个 Reduce 核在等待期间读取 32 个 Expect，按稀疏掩码读取 160 或 192 个有效编号，归约后读取次数不变。双 rank 回放检查延迟 RouteReady、通知立即到齐、仅缓存 4 项及缓存满后按需解析。补测非法编号及轮询之间的 PeerAbort，确认未发起数据预取或发布 ReduceDone。
- 实现时蓝区没有 CANN 和 NPU；随后同提交 `a1c7be3` 的 V0/V1 开关对照已完成，见[本轮结果](#a1c7be3-v0-v3-and-fastest-v1-light-pass-2026-12-21)。D6 的首个 Reduce 打点仍在第一次数据预取前，等待区间包含提前解析映射的工作。

## 恢复 `c9ff990` 生产代码，保留 D6

在 `7982970` 之后撤销 S4-A、C9、C10、N2。已核对 `deep_gemm/` 受版本管理的源码与 `c9ff990` 完全一致。D6 仍通过 `COMBINE_TRACE=light` 单独构建，完整 Trace 恢复原有的通知打点。保留历史报告和适用的队列回归用例。

WQE32 的本地 CPU、ASan/UBSan、公共 ABI、TileXR `f7508411` 编码及多机启动器回归通过，覆盖 SQ 背压提交、4 B Ready 和 CQ 满后重试。使用 C++ 测试替身检查了普通版、轻量版和完整版的 Host 与设备入口语法，普通版设备入口的预处理结果与 `c9ff990` 一致。

恢复实现时蓝区没有 CANN 和 NPU。随后 `a1c7be3` 的 V0 已作为同批对照实测，设备 ELF 哈希与 `c9ff990` 相同，P50 为 **214.590 us**；该结果归属于 `a1c7be3` 的 V0 配置。下方 `214.406 μs` 和 `231.411 μs` 分别属于历史版本 `c9ff990` 和 `00d682d`。

## 2026-12-21 S4-A、C9、C10、N2 和 D6

基于 `254f1ed`。本地执行 `run_combine.sh` 和 `run_combine_distributed.sh` 的 CPU 与 ASan/UBSan 回归，默认批量 32。覆盖 TileXR `f7508411` WRITE 和 4 B Ready 编码、SQ 短批及回绕、CQ 满后重试、有界收尾和错误注入、RankReady 顺序及背压、轻量阶段记录校验。普通、轻量和完整模式使用测试替身做 C++ 语法检查。实现时蓝区没有 CANN 和 NPU；随后准确提交 `00d682d` 已在 `.61/.62` 完成两端 Host/device 重编和指定短测。普通版 20 次正式样本 P50 为 **231.411 us**，轻量版 10 次为 **238.2805 us**，全部 16 rank 逐轮校验通过，详见[本轮实测](#00d682d-ep16-plain-and-light-trace-pass-2026-12-21)。各节结果只适用于其标注的提交和配置。

复测参数见[日常 EP16 短测](../../../tests/megamoe_pooled/COMBINE_DISTRIBUTED.md#日常-ep16-短测)。

## 逐轮对齐与 D5、M1、C7、C8、R1、S3-A

对照提交 `57665ca` 保留 `29637e1` 的设备实现，增加每个正式 epoch 单独校准
并放行的测试模式。本轮优化版保留这个入口。实现提交时蓝区没有 CANN 和 NPU。
随后已在 POD3 `.61/.62` 按先对照、后优化的顺序完成两版本的 Host/device 重编、
EP16 正确性、性能和 Trace；普通版 P50 从 257.529 降至 214.406 us。详见
[2026-12-21 对比结果](#57665ca-versus-c9ff990-ep16-with-per-epoch-clock-alignment-pass-2026-12-21)。
下方历史数据仍只适用于各自标注的版本和对齐模式。

- 以 TileXR `f7508411` 头文件及测试桩执行 `run_combine.sh` 和 `run_combine_distributed.sh`。32 和 64 条 WQE 的 CPU、ASan/UBSan 均通过，包含共享 ABI、TileXR WRITE 逐字节核对、SQ 与计数回绕、五项启动器测试和 2/16 rank 逻辑时钟回放。
- 连续 13 块纯 MTE 回放记录 3 次四块排空、1 次尾部排空。另测首选 GDone 延迟、提交背压及中途停止，验证 SendDone 和 Free 时序。次数来自 CPU 模型。
- H5120、TopK6、19 token 的双阶段回放扣住一个来源的 RankReady，验证只解析映射。释放后核对预取顺序、尾批、停止与 FP32、RMS 回退。另以强制 Q=1024 通过 CPU 回放。CPU 只验证调度和数值模型，设备事件时序仍需实测。
- 普通及 trace 的 Host 和入口做过 C++ 替身语法检查。上机须重编两端，按[多机测试说明](../../../tests/megamoe_pooled/COMBINE_DISTRIBUTED.md)区分 once 与 each，不合并统计。

## 2026-12-20 单次时钟对齐和 S2、I1、C6、N1、D4

本轮实现基于 `bed02c9`，实现提交时本机没有 CANN 和 NPU。随后已对准确提交
`29637e1` 在 POD3 `.61/.62` 完成两端构建、EP16 正确性、单次时钟对齐和性能测试，
结果见本文末尾。下方 `072162a` 及更早结果仍只适用于各自版本；时钟估计量不代表
实际同步精度保证，后续轮次漂移未测量。

- `run_combine.sh cpu` 和 `sanitize` 通过，覆盖公共 ABI、逐项注入 LocalStop、五个池 Abort 和所有 PeerAbort、空任务、尾块和多代复用。Stop 规模为 1、3、8、16、17、32、64、256 rank。使用 TileXR `f7508411` 头文件和单测桩对照 WQE。
- 立即和延迟 CQ 回放均通过。构造用例中提前回收时待确认块峰值为 4，延迟时可达 16。N1 在目标 2 注入背压，先提交前两个目标，恢复后 8 个目标各收到一次通知。这里的队列深度来自 CPU 模型。
- `run_combine_distributed.sh cpu` 和 `sanitize` 通过，含 2、16 rank 原子邮箱回放，运行两个时钟入口的 CPU 模拟，验证正负偏移、采样完整性、按时和过期放行。5 项 Python 启动器测试通过。60 轮、10 轮预热时只在 epoch 11 执行对齐，关闭后执行 0 次。
- 普通与 trace 的 Host、快照入口以 C++ 替身做语法检查。替身不能验证设备地址空间、I1 的 MTE2 事件顺序、跨机可见性或 ACL 加载多个内核。

实机复测按[独立多机测试说明](../../../tests/megamoe_pooled/COMBINE_DISTRIBUTED.md)重新构建两端。对比同机同 Shape 的普通版逐轮最慢 rank，另采 trace，检查 `COMBINE_CLOCK` 每 rank 一条和 `COMBINE_START` 每个正式 epoch 一条。先区分入口偏差和核内耗时，再按初始化、Stop、发送中 CQ 回收和逐源 Ready 分析尾部。时钟对齐仅改变首次正式启动条件，后续轮次的 Host 提交抖动和时钟漂移仍需观察。

## Implementation boundary

Target: Ascend A5, repository C API / SIMD model, CANN 9.3.0 `dav-3510` direct
launch. The standard `run_combine_pool(const RunConfig&, local_id, pool_size)`
is implemented in `deep_gemm/include/deep_gemm/megamoe_pooled/combine/combine.hpp`.
No shared v2 structure or other pool implementation is changed.

- `config.hpp`: C-private sizes, continuous rotating partitions, checked UB
  plan and C-specific launch validation. Default split is half Send, half Reduce
  (16 = 8+8); one AIV executes both roles. Build-time
  `DEEP_GEMM_COMBINE_SEND_WORKERS` selects another valid split and must match Host.
- `engine.hpp`: actual Host/Device-shared progress state machine, per-slot source
  retirement and Free, all-Send DataDone, per-destination Ready ownership,
  all-rank receive gate, token ownership, first error and stop propagation.
  After DataDone it stops transfer scans; after final owned Free generations it
  also stops release scans, retaining queue/error/CEnd and single-AIV Reduce work.
- `channels.hpp` supports an optional Host-prepared per-Send index. Without
  the epoch and descriptor-count stamp each Send worker builds its own index.
  Only S0 populates remote abort entries. Reduce-only AIVs skip both paths.
- `transport.hpp`: registered Z direct WRITE, UB WQE batches of 32 or 64,
  tail flush, ordered batch completion and bounded CQ progress. One manager owns
  each physical SQ/CQ, including aliases across peers. S0 owns one independent
  all-rank abort QP. Dedicated Send AIVs use up to three full-row UB buffers for local,
  shared and peer-memory payloads. Control words and single-AIV configurations
  retain the synchronous 4 KiB scratch path.
- `mte.hpp`: shared Host/Device window scheduler, alternating buffers by actual
  MTE submissions, with reuse dependencies and bounded cross-block draining.
- `reduce.hpp`: separate input/output ping/pong, vector-aligned H slices with
  tightly packed actual tail widths, existing `vf_combine_reduce`, runtime-H RMS
  with the existing instruction order and BF16 intermediate rounding.

Z is not copied into a network staging buffer. `c_send_staging` contains only
128-byte isolated, immutable epoch words for network Ready/PeerAbort sources.
Data channel source registrations must cover Z and the worker's epoch word.
Abort registrations must cover S0's epoch word. Both remain valid until drain.
`channel_handle` is a GM pointer to `deep_gemm::tilexr::TileXRChannel`, with the
exact TileXR `info` and QP selected by Host, not derived from physical AIV ids.
`queue_depth` is the SQ depth in 64-byte basic blocks, equal to the selected
`UDMAWQCtx::depth`. Abort URMA descriptors across peers alias S0's one physical
control SQ/CQ; they cannot alias any data SQ or CQ.

Peer indices are stored after slot tasks in C-private GM, with a 128-byte-aligned
slice per Send worker. The extra capacity is
`Nsend * align_up(R * sizeof(PeerChannelIndex), 128)`, or 4 KiB at R=64, Nsend=8.
The private sizing helper includes this storage; Host and Device must be rebuilt
together. The peer index uses the existing private allocation. Its self entry
can hold the Host stamp. Controls and uncached writes use the GM index directly.

Send UB reserves 8 KiB (12 KiB with 64 WQEs) for queues, control and RowDesc, followed
by three `align_up(2*H,128)` buffers (two under capacity pressure) and an optional
64 B per peer for Return bases and WRITE templates. At H=5120 and EP16 this is 39 or 43 KiB. Each
window drains outstanding reuse events, explicitly fences MTE2/MTE3 to Scalar and
performs a DDR barrier before retirement. No MTE work survives that window, so
the local FIFO needs only a logical block number and its URMA completion goal.
WQE publication may serialize parts of the same MTE3 pipeline; no speedup claim
is inferred from the reduced DMA instruction count.

Host validation normalizes each remote interval to
`remote_reg_base + offset`, checks its entire advertised capacity and registration
end without overflow, and rejects overlap between Return, RankReady and PeerAbort
for the same peer. Both control arrays must have a 128-byte-aligned target base
and cover all R isolated slots, including the 32-byte MTE control write. Send
workers must agree on the final Return/RankReady addresses and capacities;
different registration bases describing the same target interval are allowed.
Numeric addresses belonging to different peers are not compared. The Host
building the communication table must supply the backend's actual registered
target-address mapping; this validator cannot resolve undisclosed physical aliases
or authenticate registration metadata from the numeric descriptors alone.

The user confirmed successful PollCQ covers destination-AIV readability. The
incremental CQ manager uses TileXR owner/status/entryIdx semantics and treats
ordered batch completion as covering previous data requests on that SQ. It does
not assume ordering between different QPs. Cross-QP Ready follows local DataDone
acquisition from every Send worker.

The common entry owns previous-use retirement, writable handshakes and late
abort handling after local CEnd. Before announcing writable it must zero C's
private progress and return controls and populate registered epoch sources.
`initialize_host_workspace(run, host_image)` prepares a CPU-accessible image;
it must never be passed a raw device pointer as its Host image argument. An ACL
launcher can perform equivalent device resets/copies after global retirement.
The C kernel never clears live incoming RankReady slots. Run `combine::validate`
in addition to public validation before launch. Unfittable UB shapes are rejected.
On a local failure before DEnd, S0 keeps polling the responsibility handoff
instead of exiting just before D publishes DEnd. If an aborted D never publishes
DEnd, the bounded kernel timeout leaves Abort set and Host must isolate the
workspace. No normal CEnd is fabricated on this path.

## S1, A6, C3 and D3 combined regression (2026-12-20)

Based on `2d055b2`. The shared v2 layouts, private workspace offsets and
per-rank notification contract are unchanged. SlotTask space is reserved
for compatibility. The kernel keeps its send cursor and completion FIFO on
the worker. The FIFO holds up to 16 blocks. Probes rotate across up to four
other slots per stalled step. MTE drains at the segment boundary.

The four CPU commands below passed with GCC 15.2.0 and TileXR `f7508411`,
including ASan/UBSan, the common ABI checks, the queue encoder comparison,
distributed fixtures and launcher tests. The new cases cover these paths.

- Delayed the preferred block in a 20-slot ring and exposed only slot 9.
  The worker submitted it once, reached 16 pending goals with CQ held, and
  withheld SendDone and Free until completion. Subsequent ring reuse and
  numerical replay passed.
- Checked Reduce batches of eight tokens (four on one AIV), including tails
  and local, pool and peer stop injection after tokens 2, 8, 9 and 17.
- Replayed three stages at H=5120 and the two-stage fallback at H=51200,
  with delayed source reads, partial segments and repeated drain.
- Validated trace bounds, impossible completion order and peer notification
  stamps. A separate CPU check parsed the emitted JSON for worker 6 of
  eight senders at EP16, including its notifications to ranks 6 and 14.

At implementation time no CANN compiler or visible NPU was available. The
subsequent exact-commit `072162a` target compilation and EP16 measurements
are recorded at the end of this document. Trace Host and device were rebuilt
together for 384 B per AIV plus 128 B per destination. The plain and separate
diagnostic runs cover the stated fixture; the baseline outlier did not recur
in the diagnostic sample. Other event/failure cases remain outside that
measurement. See the [trace field definitions](../../../tests/megamoe_pooled/COMBINE_DISTRIBUTED.md#可选阶段诊断构建).

## A4, B1, B2, C2 and D1 combined regression (2026-12-20)

Base commit `f61b793`. The implementation retains per-route Z writes, per-rank
Ready, the all-rank gate and ordered TopK reduction. No public pool ABI changed.
The distributed snapshot calls `prepare_host_channels` after validation and
before uploading the Host image. Keep the descriptor table in the same order
through upload. Other callers can keep the device-side index build.

The following CPU tests passed on Linux with GCC 15.2.0, C++20, including
the optional queue test against TileXR `f7508411`. Set `TILEXR_SOURCE_DIR` to
the checkout containing both its headers and its UDMA unit-test stubs.

```bash
export TILEXR_SOURCE_DIR=/path/to/TileXR
bash tests/megamoe_pooled/run_combine.sh cpu
bash tests/megamoe_pooled/run_combine.sh sanitize
bash tests/megamoe_pooled/run_combine_distributed.sh cpu
bash tests/megamoe_pooled/run_combine_distributed.sh sanitize
```

- Injected local, pool and peer stops after rows 1, 8, 9 and 17. The local
  check stopped the next row. Full checks bounded pool and peer detection
  to one group of eight. No successful SendDone, Free, Ready or CEnd followed.
- Forced a yield after three rows. The replay prepared only the unsent suffix
  on resume. CQ-only retries and empty segments skipped metadata loads.
- Checked Host-prepared indices, stale epochs, device fallback, tight UB
  capacity, mixed routes, queue backpressure, numerical replay and common ABI.
- Compared each 64 B WQE with TileXR's WRITE encoder for two alternating
  peers, with and without the cache. Checked the doorbell at 16, a 3-WQE
  tail, physical and uint32 wrap, and rejection of an invalid EID.
  The CPU shim copies SQ bytes synchronously and emulates no NIC timing.
- Checked the expanded trace schema, rejected inconsistent CQ counts and
  invalid observations, and delayed a lower-numbered Ready slot. See
  [diagnostic field definitions](../../../tests/megamoe_pooled/COMBINE_DISTRIBUTED.md#可选阶段诊断构建).

At implementation time the local environment lacked CANN and a visible NPU,
so this change had no A5 measurement. The subsequent exact-commit `92bb096`
target build, EP16 correctness, uninstrumented performance and 256 B diagnostic
validation are recorded at the end of this document. Trace Host and kernel
were rebuilt together. Measurements for earlier commits apply only to those
versions; the stated target fixture does not prove every MTE/event/failure case.

## Sources inspected

- LingquLab harness main `9d6850af4cad7d48d36b8cfb128c6bd0966b348d`,
  `ascendc-development` 0.3.1: operator development, API practices, environment
  inspection and code review skills.
- TileXR main `f750841119d7bb5c32e8264b528df73d401f9f7b`, DeepEP memory
  `src/ep/kernels/tilexr_ep_{dispatch,combine}_memory_kernel.h`: buffer ownership,
  MTE read/write retirement and separate input/output event dependencies. Its
  TPipe model and data-as-flag transport are not copied into the v2 protocol.
- Existing MegaMoE `ep64_dispatch/mega_moe.hpp` and `combine_tilexr.hpp`:
  GM output row SGE source, UB-built WQEs and ordered completion frontier.

Pre-existing untracked v1 files `combine/{progress,snapshot,local}.hpp` and
`tests/pooled_combine/` are preserved and are not included by the v2 implementation.

## Executed evidence (2026-12-19)

Local machine: Linux x86_64; no CANN installation/compiler or NPU tools found by
the LingquLab environment inspector. No target-compile or device-run claim.

`bash tests/megamoe_pooled/run_combine.sh cpu` passed strict C++20 compilation
(`-Wall -Wextra -Werror`) and the public stage-0 ABI/layout/validation regression.
`bash tests/megamoe_pooled/run_combine.sh sanitize` passed the same tests with
AddressSanitizer and UndefinedBehaviorSanitizer.

The CPU integration replay uses the production Engine, SegmentMte scheduler,
public v2 descriptors and workspace calculator. Network packets and simulated
MTE buffers retain the original Z pointer until delayed completion; producers
immediately reuse Free slots. This covers:

- contiguous partitions for 1/3/8 Send workers, valid=1/3/13/127/128 and rotating
  logical blocks; physical-index and uint32-counter completion wrap arithmetic;
- pool sizes 1/3/6/16, B=1/3, reverse worker progress, tail blocks, late RouteReady;
- R=1/3/64, unequal T including an empty rank computing remote routes,
  empty calls, zero-data notifications and full all-rank Ready gates;
- default/sparse and compact non-affine mappings, P=32, F=0/1/2, BF16/FP32,
  RMS on/off, automatic H slicing, output guards and bytewise Return checks;
- withheld GDone and zero-data RankReady, invalid return id, simulated CQ errors,
  independent abort progress while data queues cannot drain, DEnd error handoff,
  epoch 7/9/7 reuse, empty/shared-only inputs, a cancellation-sensitive TopK-order
  counterexample and the BF16-before-RMS rounding counterexample;
- rejection of missing/aliased channels, unregistered Z, undersized data/control
  workspace and oversized UB plans. CPU model arithmetic is not device VF proof.

P1-01 regression adds 20 remote-region validation cases: full/partial overlap,
rebased registrations that target the same bytes, control alignment/capacity,
cross-worker target/capacity disagreement and registration overflow. Positive
controls retain adjacent layout regions, equivalent rebased registrations,
separately registered slices, equal numeric addresses on different peers and MTE
control arrays. Before the fix, the new Ready/Return test failed because launch
validation accepted the overlap. CPU and sanitizer commands above cover these
regressions; no device code or shared v2 ABI is changed by the Host-only fix.

P1-03 completion-path fix returns `Progress::complete` in the same step that
publishes CEnd, so the device caller skips its pending-only timeout check. The
regression injects that timeout boundary for pool sizes 1/3/16 and checks that
CEnd remains successful without creating Error/Abort/PeerAbort, other AIVs observe
completion, and a real timeout before completion still aborts without CEnd.
Before the fix the new regression failed with both CEnd and Abort set. This
change addresses the completion return-value defect; the existing whole-call
timeout and drain timing policy is unchanged.

P3-01 exercises workers reaching the deadline just before and just after S0
publishes CEnd. Workers that finished notification and release or finished
reduction leave the final timeout decision to S0. The replay checks that
observers record no private timeout and that active workers can still report
a genuine timeout through S0.

P2-02 and P2-05 cover invalid QP counts and indices, missing table bases,
null SQ/CQ and remote metadata, missing EIDs, and inconsistent SQ depths on
data and abort aliases. An MTE peer requires no SQ. A separate temporary CPU
test used TileXR `f7508411` headers and CPU stubs with ASan/UBSan. It exercised
`Queue::write` directly and rejected 17 invalid cases across initial binding
and reuse without advancing the offending request. This test did not ring a
doorbell or run on the NPU.

Peer-index regression uses the same builder/lookup implementation as DeviceIO
at R=3/64/256 and single-rank/no-channel startup. It covers arbitrary descriptor
order, interleaved Dispatch entries, worker ownership, S0-only abort entries,
self slots, independent worker slices and index rebuilding after epoch retirement.
Instrumented reads confirm one complete table scan per Send worker at startup,
one index read per subsequent lookup, no descriptor-matching reads for 1536
data lookups plus 1536 abort lookups, and no scan for Reduce-only AIVs.
This verifies the lookup work, not device latency or a measured speedup.

Segment-local MTE regressions cover 10 KiB rows, 0/1/2/3/5/16-row segments,
both buffers in flight, repeated drain and subsequent segment reuse. Mixed
local/mapped-peer MTE and URMA rows in one block verify alternation by MTE count,
SQ backpressure after a pending MTE row, and bytewise Return correctness. Invalid
Row after a submitted MTE and stop injected during drain both retire that work
without SendDone, Free or CEnd. Pure URMA and empty segments introduce no MTE
drain, and single-AIV replay retains the synchronous path. These are scheduling
and lifetime checks; CPU simulation does not validate A5 event instructions.

Quiescent Send regressions hold RouteReady after Send has finished, then count
slot-signal and SendDone reads during another 32 progress iterations. Those reads
stop while queue service continues; releasing RouteReady still completes Reduce,
including the single-AIV case. A separate final-Free race keeps owned release
coordination active after DataDone/NotifyDone, and verifies stop handling after
that worker becomes quiescent.

## Pending target validation

The attempted `bash tests/megamoe_pooled/run_combine.sh compile` stopped at the
explicit missing `ASCEND_HOME_PATH` check. On the target CANN/TileXR environment:

```bash
export TILEXR_INCLUDE_DIR=/path/to/target/TileXR/include
bash tests/megamoe_pooled/run_combine.sh compile
bash tests/megamoe_pooled/run_combine.sh device DEVICE
COMBINE_SLICE_CHANNELS=1024 bash tests/megamoe_pooled/run_combine.sh device DEVICE
```

The original single-device binary/ACL runner exercises the actual C entry with public Mock
D/G snapshots, H=5120, T=3, P=6/32, F=0/2, pool sizes 1/3/16, both output types
and RMS modes. It checks Return, Y, Free, CEnd and output guards. It does not test
network, true simultaneous D/G producers, or global entry handshake/retirement.

Before EP8/EP64 integration, supply exact registered channel descriptors and
independent D/C data/control queues. Verify real CQ wrap and batch completion,
FIX-to-NIC Z visibility, peer MTE-to-AIV visibility, DataDone-to-Ready ordering,
B=1 overwrite, interrupted calls and global writable/retired handshakes, including
CEnd-to-global-retirement abort ownership with the common-entry maintainer.

Kernel latency for the EP16 BS256 fixture is recorded below. No throughput,
cache hit rate or speedup comparison has been measured.
The EP16 fixture result below covers target compilation and mixed MTE/URMA
correctness for its stated case. Further event-reuse/visibility stress and
comparison of the original 4 KiB synchronous path with full-row ping/pong under
identical Shapes, routes and warmup/timing conditions remain unmeasured.

## Independent multi-host Host Runner

`tests/megamoe_pooled/COMBINE_DISTRIBUTED.md` describes the new native ACL/TileXR
runner and standard-library Python launcher. `--nnodes` selects 1–32 hosts with
eight ranks each (EP8 through EP256, including EP24). It invokes the same C-only
device entry directly, without the old MegaMoE extension or MPI. The supported
32-QP shared domain supplies owned, registered peer memory; descriptors use
actual same-host IPC mappings or cross-host UDMA metadata, with the TileXR flag
prefix represented explicitly. Case agreement and global retirement use the
existing bounded Host bootstrap collective. Each round uses a new epoch.

The Host preloads Mock D/G blocks and verifies all Return/Shared rows, inactive
Return slots, Y and its output guard, all Ready/Free/private completion signals,
CEnd and the absence of Abort. B holds the complete snapshot; concurrent GMM
production and dynamic hardware slot refill remain outside this runner's scope.
The launcher reports only its own node's eight checked rank results; a global
run requires successful reports from every participating host.

Executed offline checks: strict C++20 fixture tests at 8/16/24/32/256 ranks,
empty/tail snapshots, epoch reuse, BF16/FP32 and RMS reference/negative checks;
the same fixtures with ASan/UBSan; launcher integration for rank plans, CLI
bounds, fresh PASS evidence, child failure, timeout and process-group cleanup;
and the existing Combine/common ABI regressions. The native Host translation
unit passed strict syntax checking against TileXR main headers with temporary
ACL declarations. This last check is not a target CANN compile or link proof.
No multi-host NPU result or performance claim follows from these offline checks.

Green build-only evidence for candidate `e0d2509` on POD3 `.61`: the actual toolkit
is CANN 9.2.0 at `/usr/local/Ascend/cann-9.2.0`, with a matching installed TileXR
header/library pair at `/home/cyj/combine32-compare/install`. Native Host compile
and link passed (executable SHA256
`51ee2c12189004ae117cc21452c352ffc134534b54982e2f5e11d230b1d41116`).
Device compilation reported generic-reference/GM-reference mismatches. The
follow-up retains GM-qualified descriptor references in address/queue helpers,
and copies the immutable launch POD into a local object before entering the
standard const-reference pool API. This preserves the public ABI.

The target rebuild of `858572f794863c27131f6e655ab9b2703c9875f4` passed all four
stages: device compile, device link, native Host compile and native Host link.
This was the same CANN 9.2.0 environment and matching installed SDK, with source
at `/home/cyj/DeepGEMM-Ascend-combine-858572f79486`. The device ELF is 60240 bytes,
SHA256 `440106ccff57711592faa0db9c2fc829673a89fae6f112fbf271194bae80c313`;
the native Host is 81656 bytes with the executable hash recorded above. Its
339-file source manifest was verified before building. These are real target
compiler/linker results, not ACL-stub results. No dependencies were installed,
and no NPU kernel, EP8/EP16 run, visibility test or performance test was executed.

The first EP16 attempt on `ed73c7f873848487097ec9bd2d28f12cfaafc4ce`
used POD3 `.61`/`.62`, eight devices per host, BF16, T=8, P=6, H=5120,
16 C AIVs and two epochs. Both target builds passed and the two hosts produced
identical binaries. After all devices were confirmed idle, native ranks started
but multiple ranks failed Host communication-table validation with
`D/C physical SQ/CQ conflict or multi-worker queue share`. No round passed or
kernel correctness result was obtained. Both launchers exited and no owned rank
processes remained. Logs are under each host's
`/home/cyj/combine-ep16-correctness-ed73c7f87384-95080722861f`.

The runner had treated TileXR `wqn/cqn` as unique physical identities, although
shared-QP creation initializes those fields to zero for different queues. The
follow-up assigns descriptor identities from actual queue buffers and control
addresses, checks full metadata consistency for peer aliases, and rejects shared
control memory between distinct queues. Common queue-ownership validation is
unchanged. Offline coverage accepts distinct zero-number queues, preserves peer
aliases and still rejects cross-worker SQ sharing and inconsistent backing.

### EP16 target correctness: PASS (2026-12-19)

Tested code revision: `30734fba0783ca100ed870a3d8d99407ce8a6bc3` on
`codex/megamoe-pooled-combine`. Both POD3 hosts rebuilt the exact source snapshot
with CANN 9.2.0 and the matching installed TileXR SDK. Both produced identical
artifacts:

| Artifact | Bytes | SHA256 |
|---|---:|---|
| `combine.o` | 60240 | `440106ccff57711592faa0db9c2fc829673a89fae6f112fbf271194bae80c313` |
| `combine_distributed_host` | 82008 | `c5e7a7aeb452dc52a3c8384ac5973e4da6479398bae3a069945b5df1ca578dd0` |

Case: two hosts × eight NPUs, BF16 output, T=8 per rank, P=6, H=5120,
no shared expert or RMS, 16 C AIVs (8 Send + 8 Reduce), two epochs. Each
host's devices 0–7 were idle immediately before launch. Bootstrap used
`7.248.102.61:29819`, domain 0, with each host's own default RootInfo.

Both launchers returned 0. Ranks 0–7 on `.61` and 8–15 on `.62` each emitted
one matching final PASS marker and two ROUND_PASS markers: 16/16 ranks,
32/32 rank-rounds. There were no native failure markers or cleanup errors,
and no owned rank processes remained. Native verification checked Return
(including unused poison slots), Y and guards, Ready, Free, per-worker
completion signals, CEnd and the absence of Abort, over real same-host MTE
and cross-host URMA routes. This confirms the repaired Host queue identities
are accepted without relaxing queue ownership validation.

Logs retained on the respective target hosts:

- `.61`: `/home/cyj/combine-ep16-correctness-30734fba0783-8c5253f4c29b/node0-20261219T095956Z-nawe60zs`
- `.62`: `/home/cyj/combine-ep16-correctness-30734fba0783-8c5253f4c29b/node1-20261219T095956Z-7gkgn1fv`

Each directory contains `launch.json`, `result.json` and eight `rank_*.log`
files; its parent contains `receipt.json`, `launcher.log` and
`ep16-node-summary.json`. This is one functional fixture, not a performance
measurement or coverage of FP32/RMS/shared experts, dynamic ring refill,
concurrent GMM producers, network failure recovery or other EP sizes.

### EP16 BS256 kernel performance: PASS (2026-12-19)

The existing `30734fba0783ca100ed870a3d8d99407ce8a6bc3` source and the two
artifact hashes above were reverified on both hosts; no kernel or runner code
changed for this measurement. Hardware reported `Ascend950DT`; CANN is 9.2.0
and the driver metadata is `26.3.0.b061` on both nodes. The frequency query did
not provide an AI Core clock value; no clock or power settings were changed.

Configuration: EP16 on POD3 `.61`/`.62`, **256 tokens per rank** (4096 total),
H=5120, TopK=6, BF16 output, 16 C AIVs (8 Send + 8 Reduce), Shared=0, RMS off.
The deterministic balanced fixture preloads all 12 routed blocks per rank;
same-host rows use MTE and cross-host rows use URMA. It models C-only execution
with Mock D/G inputs, not concurrent GMM production or dynamic ring refill.

A separate unprofiled two-epoch correctness gate passed on all 16 ranks. Each
rank then ran 60 individually checked epochs under the installed official
`msprof`, using `--task-time=on --ai-core=off --aicpu=off`. Each rank had a
separate profiler output directory. The official `op_summary*.csv` export
contained exactly 60 named `pooled_combine_snapshot` tasks per rank. The first
10 tasks per rank were discarded; the remaining 50 supplied 800 rank samples.
All 960 profiled rank-round checks passed, both launchers returned 0, and no
owned rank processes or cleanup errors remained. All devices were confirmed
idle immediately before each phase; this does not establish exclusive occupancy
throughout the complete measurement interval.

The metric is the exported **Task Duration(us)** of the named kernel, excluding
Host snapshot generation/upload, readback/verification, bootstrap and process
startup. It retains device-side communication and waiting. Inputs and state
were reset/uploaded and globally retired between invocations; this is not a
back-to-back pipeline benchmark. See the official
[msprof collection guide](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/910/devaids/Profiling/atlasprofiling_16_0011.html)
and [task-duration output guide](https://www.hiascend.com/en-sg/document/detail/en/mindstudio/2620/TITools/msProf/docs/en/quick_start/msprof_quick_start.md).
Those online references describe adjacent tool releases; the actual installed
CANN 9.2.0 tool and its successful CSV export supply the target evidence.

For each measured iteration, take the maximum of its 16 rank durations, then
summarize those 50 maxima. This is not a cross-device wall-clock span or a
Host end-to-end latency measurement. P95 uses the nearest-rank definition.

| Statistic | Per-iteration maximum over 16 ranks (us) | All 800 rank samples (us) |
|---|---:|---:|
| Minimum | 1597.096 | 1486.179 |
| Mean | 1656.684 | 1594.738 |
| Median / P50 | 1623.321 | 1568.939 |
| P95 | 1907.205 | 1824.884 |
| Maximum | 1929.107 | 1929.107 |
| Population standard deviation | 85.491 | 90.269 |

Individual rank medians range from 1519.079 to 1620.647 us. No earlier-version
performance baseline, unprofiled timing comparison or NIC bandwidth measurement
was collected, so these data do not establish a speedup or profiler overhead.

Each host retains its results under
`/home/cyj/combine-ep16-bs256-perf-d138999925e1`:

- `correctness/`: native launch/rank logs and `node-summary.json` for the gate.
- `profile/`: launch/rank logs, `node-summary.json` with all 50 samples per rank,
  and official raw/CSV profiler artifacts under `profiler/rank-<global-rank>/`.

The cross-zone session retains the combined
`combine-ep16-performance-summary.json`, including per-rank samples and the
statistics above. Bootstrap ports were 29822 for correctness and 29823 for
profiling, both on `.61`, domain 0. No device reset or unrelated process
termination was used to acquire the devices.

### POD3 .63/.64 migration and BS256 baseline (2026-12-19)

The complete 340-file tracked snapshot at
`a0ae998d494ceef96c6bc11d3d936213361f64cf` was deployed and manifest-verified
on both hosts at `/home/cyj/DeepGEMM-Ascend-combine-a0ae998d494c`.
Device/Host compilation and linking passed on both. The device ELF, native
Host executable and installed TileXR library hashes exactly match the .61/.62
baseline above. Both hosts report Ascend950DT, CANN 9.2.0, valid local RootInfo
and eight healthy devices. This is a full source snapshot, not a Git checkout;
unrelated untracked blue drafts were not copied.

With all devices idle immediately before each phase, the same EP16 / T=256
per rank / H=5120 / P=6 / BF16 / 16 AIV / no Shared or RMS procedure passed
the two-epoch unprofiled correctness gate and all 960 profiled rank-rounds.
Every rank supplied 60 named tasks; discard ten warmups and retain 50. Both
launchers exited 0, with no cleanup errors or owned rank processes remaining.

| Per-iteration maximum over 16 ranks | .61/.62 (us) | .63/.64 (us) |
|---|---:|---:|
| Mean | 1656.684 | 1703.280 |
| Median | 1623.321 | 1700.026 |
| P95 | 1907.205 | 1741.841 |
| Maximum | 1929.107 | 1816.627 |

The new run's minimum is 1677.199 us and population standard deviation
23.096 us across the 50 maxima. These different host-pair runs use identical
binaries, but do not control clock/power or establish exclusive occupancy
throughout; they are not evidence of a code performance change.

Both hosts retain `/home/cyj/combine-6364-bs256-perf-4467a65c0a5b`, with the
same correctness/profile layout as above. Master is `.63`, domain 0, ports
29832/29833. The green session retains `combine-6364-prepared.json` and
`combine-6364-performance-summary.json`. This capture gives whole-kernel task
durations; stage attribution requires the separate opt-in trace build described
in the runner guide. Its results must remain separate from this baseline.

### Stage observer recovery and EP16 .62/.63 profiling: PASS (2026-12-20)

Tested business candidate: `e62965095c58f77f7922f2ac360677d163002999`.
The initial opt-in trace builds produced invalid identity fields and repeated
counter values when exporting a local Record aggregate; typed retirement-time
stores alone did not resolve this. These failed records are diagnostic evidence,
not usable phase timings. The candidate records milestones directly into a
private GM slot per AIV, following the existing flat PipelineTimer store pattern.
The exact compiler cause of the failed aggregate export has not been established.

The repaired observer first passed a one-epoch EP8 test on `.61`: all eight ranks
and 128 AIV records passed identity, ordering and work-count validation. An EP16
attempt on `.61/.62` later stopped after the 120-second occupancy wait because
all eight `.61` devices were busy; no NPU was launched by that attempt. After
the user selected idle `.62/.63`, both hosts received the same complete tracked
LF snapshot at `/home/cyj/DeepGEMM-Ascend-combine-e62965095c58-6263-lf`.
Plain and trace device/Host builds passed and corresponding hashes matched.

| Mode | Device ELF bytes / SHA256 | Native Host bytes / SHA256 |
|---|---|---|
| Plain | 60240 / `440106ccff57711592faa0db9c2fc829673a89fae6f112fbf271194bae80c313` | 82008 / `716c196e8154c187aef0e70b08e2e330ac716abc5a000a8c28fe4753e3638b4b` |
| Trace | 61512 / `cc5e2f3a0e5341bcb628da61fba1e45f88ec2c984dd791cdf524309853803caa` | 82360 / `1c2e4c98afe8bee9a9e5f847f6a8364fbb1db7b97437df54d9103e026a14a749` |

The installed CANN/SDK and hardware are those above; TileXR library hash is
`ce5567f8e3d117a7b443095f49a37917ebcc0450d4ceb094c0afed3b6619104b`
on both hosts. The plain kernel matches the earlier device ELF, but this
Host hash is recorded separately. No target dependency installation, device reset,
clock change or unrelated process termination was used.

Case: EP16, 256 tokens per rank, H5120, TopK6, BF16, eight Send and eight
Reduce AIVs, no Shared or RMS. Each phase checked all devices idle before
launch. The two-epoch unprofiled gate passed 32 rank-rounds. The plain build
passed all 960 rank-rounds under task-time-only msprof; retain 50 of 60 tasks
per rank after ten warmups. The trace build passed all 208 rank-rounds under
`--task-time=on --ai-core=on --aic-metrics=PipeUtilization --aicpu=off`;
retain ten of 13 tasks after three warmups. All 16 ranks passed every phase,
both launchers returned zero for every phase, and there were no cleanup
errors or owned native rank processes remaining.

| Statistic of per-iteration maximum over 16 ranks | Plain baseline (us), n=50 | Diagnostic trace (us), n=10 |
|---|---:|---:|
| Minimum | 1571.566 | 1578.983 |
| Mean | 1642.062 | 1604.956 |
| Median / P50 | 1595.223 | 1604.338 |
| P95 | 2049.523 | 1648.124 |
| Maximum | 2256.808 | 1648.124 |
| Population standard deviation | 145.873 | 17.946 |

The formal baseline is the plain column. Trace P50 is 9.115 us (about 0.57%)
higher, but the windows, sample counts and profiler settings differ; neither
this difference nor the lower trace mean isolates observer overhead. These
data also do not establish a code speedup over runs on different host pairs.

All 3328 trace records passed the native identity/order/work checks; 2560
records remain after warmup removal. Each Send AIV handled 192 rows and each
Reduce AIV handled 32 tokens. The analyzer converted 950DT system ticks using
1000 ticks/us and checked every retained rank/epoch span against its matching
official task duration. Per-rank median ratios range from 0.998877 to 0.999090,
supporting the time scale used here. Cross-rank timestamps are not merged into
a common wall clock.

Rank 3 on `.62` has the largest diagnostic rank median (1602.517 us). Its
phase statistics below aggregate 80 Send-AIV samples or 80 Reduce-AIV samples
(eight workers over ten retained epochs); they are not 80 independent runs.

| Rank 3 interval | Mean (us) | Median (us) | Meaning |
|---|---:|---:|---|
| Send initialized to DataDone | 1093.302 | 1093.380 | Entire data phase, including state-machine work and waits |
| DataDone to NotifyDone | 42.532 | 44.190 | Includes all-Send rendezvous and Ready publication |
| NotifyDone to Send exit | 366.480 | 366.004 | Finishing/release checks and waiting for CEnd |
| Reduce initialized to first reduce call | 1256.997 | 1254.885 | Ready gate and progress-loop work |
| First reduce call to ReduceDone | 257.478 | 257.390 | Whole Reduce phase, including work between token calls |
| ReduceDone to exit | 17.073 | 16.481 | Final rendezvous |

The longest elapsed interval is the Reduce Ready gate, overlapping the Send
data phase. It is waiting before reduction, not 1.25 ms of vector reduction.
Send and Reduce rows run concurrently, and medians from different workers
must not be added as sequential kernel phases.

Rank 3's mean send/queue-service/MTE-drain call accumulations are 57.496,
3.324 and 16.839 us. About 1015.643 us (92.90% of its mean Send data phase)
lies outside those measured call families. The mean Reduce call accumulation
is 76.445 us within a 257.478 us Reduce phase, leaving 181.033 us outside the
calls. These residuals include unmeasured control, metadata access, polling
and observer overhead; they do not measure pure NIC or DMA time.

Official rank-3 mean pipeline ratios are AIV Scalar 99.00%, MTE2 2.17%,
MTE3 2.96%, Vector 0.51%. Reported mean times are 1586.289, 34.617, 47.4515
and 8.6765 us respectively. These are overlapping profiler metrics, not an
exclusive decomposition. They support investigating scalar control/progress
rather than treating the 257 us Reduce phase as vector arithmetic alone.

Source inspection identifies concrete candidates for the unmeasured Send
interval: per-row `io.stopped()`, scalar Row/Block/task loads, slot/completion
checks and their acquire barriers. A no-abort `any_abort_active` at EP16 reads
one LocalStop, five pool Abort and 16 PeerAbort words: 22 GM loads per check.
The successful 192-row loop alone implies at least 4224 such flag reads per
Send worker, before outer-loop checks. This is a static source count, not a
measured attribution of the 1015.643 us. Further scoped timing would be needed
before changing polling frequency, visibility barriers or the stop protocol.

Representative rank-3 epoch 10 has official duration 1601.249 us. Relative to
its earliest AIV entry, Send workers reach DataDone at 1170.565–1202.523 us,
NotifyDone at 1226.674–1241.882 us; Reduce starts at 1320.567–1321.896 us and
finishes at 1576.508–1578.394 us. S0 publishes CEnd at 1593.351 us and the last
AIV exits at 1599.436 us. This is one representative local-rank timeline.

![Representative 16-AIV stage timeline](../../testing/results/combine-ep16-bs256-6263-stage-timeline.svg)

The [selected numeric evidence](../../testing/results/combine-ep16-bs256-6263-20261220.json)
records the returned statistics, milestones and evidence identity. Raw profiler
artifacts remain on their originating hosts under
`/home/cyj/combine-6263-bs256-profile-a1089f4b6d73/{correctness,baseline,trace}/`.
Each phase retains `receipt.json`, `node-summary.json`, native rank logs and,
when enabled, `profiler/rank-<global-rank>/` raw/CSV data. Master is `.62`,
domain 0, ports 29842/29843/29844 respectively. Green retains
`combine-6263-performance-summary.json`; execution used CrossZoneScript
`68ed13d5ff0a9e9e6f1396c3980f48580fe81cb5`, task
`combine-6263-bs256-profile-20261220`, iteration 1.

This remains a C-only preloaded Mock D/G fixture. It does not validate true
concurrent GMM production, dynamic ring refill, other Shapes or EP sizes,
exclusive occupancy throughout the measurement, network bandwidth or a
performance optimization. No production kernel or synchronization change was
made for this analysis.

### Combined scheduling changes after the EP16 baseline (2026-12-20)

The earlier EP16 timings apply to `e629650`. The subsequent combined change
skips unchanged SlotTask stores, polls up to eight CQEs per queue per step
and reduces up to four tokens per step after the full Ready gate.

Both `run_combine.sh` and `run_combine_distributed.sh` passed in `cpu` and
`sanitize` modes. Tests include first-row backpressure, delayed completion,
empty segments, independent CQ budgets, a 4/4/1 token tail and stops during
and at the end of a batch. A temporary CPU check using TileXR `f7508411`
stubs exercised the production poll loop across SQ/CQ wrap, an unavailable
owner bit and a CQE status error. At the time of that commit, A5 compilation,
EP16 device correctness and latency for the combined changes were unverified;
the subsequent exact-commit target validation follows below.

### f874482 target performance and stage profiling on .59/.61: PASS (2026-12-20)

The user requested the exact commit
`f874482cffa6406d118b50a528e9ddab43654daf` on POD3 `.59/.61`.
The strict local Combine/common CPU suite passed again at that HEAD. No
production code was changed by this validation task. The complete tracked LF
snapshot was deployed to both hosts at
`/home/cyj/DeepGEMM-Ascend-combine-f874482cffa6-5961-lf`.

Both hosts passed environment checks: aarch64, Ascend950DT, CANN 9.2.0, eight
healthy devices, valid own RootInfo/topology, matching installed TileXR SDK,
supported msprof options and free selected bootstrap ports. Both plain and
trace device/Host builds passed, with matching corresponding artifacts:

| Mode | Device ELF bytes / SHA256 | Native Host bytes / SHA256 |
|---|---|---|
| Plain | 61200 / `ddc59e2f93fd517e33fc8f3b7491aa31ae7d65e662002537cd9f0e2f908a544d` | 82008 / `716c196e8154c187aef0e70b08e2e330ac716abc5a000a8c28fe4753e3638b4b` |
| Trace | 65712 / `a70327f9effddc37fab6563a0f878cf45963c8df0d06f8b42d230aa91721c27f` | 82360 / `1c2e4c98afe8bee9a9e5f847f6a8364fbb1db7b97437df54d9103e026a14a749` |

TileXR library hash remains
`ce5567f8e3d117a7b443095f49a37917ebcc0450d4ceb094c0afed3b6619104b`.
No target dependencies were installed. The first profile request stopped at
the occupancy gate with `.59` busy and launched no NPU. A later read-only
check observed all sixteen devices idle after about 15.6 seconds; iteration 2
then performed the three phases, checking occupancy again before each launch.

The case and measurement method match the previous run: EP16, 256 tokens per
rank, H5120, TopK6, BF16, 16 C AIVs split 8 Send / 8 Reduce, Shared=0, RMS off,
same-host MTE and cross-host URMA Z direct. The unprofiled two-epoch gate
passed 32 rank-rounds. Plain msprof task-time sampling passed all 960
rank-rounds, discarding ten warmups and retaining 50 tasks per rank. Trace
sampling with PipeUtilization passed all 208 rank-rounds, discarding three
warmups and retaining ten tasks per rank. Every rank passed; both launchers
returned zero in every phase, with no cleanup errors or owned native ranks
remaining. All 3328 AIV records passed, with 2560 retained after warmup.

The primary metric remains the per-iteration maximum named-kernel official
Task Duration over sixteen ranks; it is not a cross-rank wall-clock span.

| Statistic | Plain baseline (us), n=50 | Diagnostic trace (us), n=10 |
|---|---:|---:|
| Minimum | 1041.777 | 1068.537 |
| Mean | 1079.490 | 1088.127 |
| Median / P50 | 1075.8625 | 1082.802 |
| P95 | 1117.863 | 1118.143 |
| Maximum | 1159.003 | 1118.143 |
| Population standard deviation | 19.486 | 14.394 |

Trace P50 is 6.9395 us (0.645%) higher than the plain baseline. The windows,
sample sizes and profiler settings differ, so this is not a calibration of
observer overhead. The 950DT 1000-ticks/us conversion passed every retained
rank/epoch check against official duration; per-rank median span ratios are
0.998225–0.998638. Rank 3 on `.59` has the largest diagnostic rank median,
1079.0715 us.

For context, the previous `e629650` plain P50 on `.62/.63` was 1595.223 us;
the new observed P50 is 32.56% lower. Host pairs differ, and no matched-host
old/new A/B or individual-change ablation was run. Do not attribute that
percentage exclusively to code or assign gains separately to the three changes.

The rank-3 stage medians below use the same trace schema and sample grouping
(eight workers per role over ten retained epochs). The columns are separate
host-pair observations; overlapping stages must not be added.

| Rank 3 interval | e629650, .62/.63 (us) | f874482, .59/.61 (us) |
|---|---:|---:|
| Send initialized to DataDone | 1093.380 | 696.572 |
| DataDone to NotifyDone | 44.190 | 33.024 |
| NotifyDone to Send exit | 366.004 | 255.638 |
| Reduce initialized to first reduce call | 1254.885 | 847.452 |
| First reduce call to ReduceDone | 257.390 | 141.922 |
| ReduceDone to exit | 16.481 | 9.919 |

The current rank-3 mean Send data phase is 694.648 us. The accumulated send,
queue-service and MTE-drain calls account for 56.939, 3.582 and 16.746 us;
617.382 us (88.88%) remains outside those measured call families. The Reduce
phase mean is 142.086 us while its reduce-call accumulation remains 76.798 us,
leaving 65.288 us outside the calls, versus 181.033 us previously. This pattern
is consistent with reduced state/progress work, but the residuals still include
unmeasured polling, metadata access and observer work, not pure NIC timing.

Reported rank-3 mean AIV ratios are Scalar 98.71%, MTE2 3.27%, MTE3 4.42% and
Vector 0.80%. Corresponding mean pipeline times are 1066.791, 35.3069,
47.6404 and 8.6934 us. MTE and Vector absolute times are close to the earlier
capture while the complete task is shorter; ratios have a different denominator
and remain overlapping metrics. Scalar control/progress is still a candidate
for further timing subdivision. The capture does not isolate stop polling,
slot/task loads or individual barriers.

Representative rank-3 epoch 9 has official duration 1077.755 us. Relative to
its earliest AIV entry, Send workers reach DataDone at 779.442–797.545 us and
NotifyDone at 815.846–834.224 us. Reduce starts at 918.868–919.284 us and
finishes at 1062.641–1064.490 us. S0 publishes CEnd at 1071.892 us; the last
AIV exits at 1076.122 us.

![f874482 representative 16-AIV timeline](../../testing/results/combine-ep16-bs256-5961-f874482-stage-timeline.svg)

The [selected numeric evidence](../../testing/results/combine-ep16-bs256-5961-f874482-20261220.json)
retains the task identity, statistics, artifact hashes and representative
milestones. Raw profiler artifacts remain on `.59` and `.61` under
`/home/cyj/combine-5961-bs256-profile-344239521bb2/{correctness,baseline,trace}/`,
with the same receipt/node-summary/native-log/profiler layout as above.
Master is `.59`, domain 0; ports are 29852/29853/29854 respectively. Green
retains `combine-5961-prepared.json` and `combine-5961-performance-summary.json`.
The actual sampling script pin is
`b5f5b2704cc47c79bb7993c382a08894f0331316`, entry
`combine_5961_profile.py`, task `combine-5961-bs256-profile-f874482-20261220`,
iteration 2. Both target build modes were verified before that run.

This evidence covers the stated C-only preloaded Mock D/G fixture, not
concurrent GMM, dynamic slot refill, other Shapes, failure injection on the
NPU, exclusive occupancy throughout the run or network bandwidth. The kernel
and public synchronization protocol were not altered during measurement.

### 92bb096 target performance and 256 B detail profiling: PASS (2026-12-20)

The exact user-specified candidate is
`92bb096ab0887f9480bdfb547a0ca9a91627f0ce`. Both local CPU commands
`run_combine.sh cpu` and `run_combine_distributed.sh cpu` passed at that HEAD.
No production code was changed for this measurement. POD3 `.57`–`.64` passed
environment checks but were all busy at selection time. The script selected
the previously tested `.59/.61` pair, deployed the complete tracked LF snapshot
to `/home/cyj/DeepGEMM-Ascend-combine-92bb096ab088-pod3-lf`, and built while
waiting for availability. Both modes rebuilt both device and Host, with
matching corresponding artifacts on the two hosts:

| Mode | Device ELF bytes / SHA256 | Native Host bytes / SHA256 |
|---|---|---|
| Plain | 65544 / `e2ca4c6d936db61a01a38927ab0857a484274191b29587aa4d9c538515db75d7` | 82040 / `6feb4611d8299d5ab87bb0a4ef821ec8104786178bcdbe531c39983dca6c46a4` |
| Trace | 90600 / `60e9c22d73b66129167d9d415d0e516baf285802315cb5f9c67556b0c31250c4` | 82608 / `6b1417fc60ef434859e1b69b944f259de71e995408722c0a451ebd5928257102` |

Both hosts used Ascend950DT, CANN 9.2.0 and the same installed TileXR library
hash recorded above. No dependency installation was needed. The trace ABI is
256 B per AIV, with the original first 128 B followed by 16 uint64 detail
fields. The matching parser checked duration/count units, identity, role,
Ready observations, CQ counts and bounds, in addition to the earlier checks.

Every phase waited for all sixteen devices to be idle before concurrent
launch. The case remains EP16, 256 tokens **per rank**, H5120, TopK6, BF16,
8 Send + 8 Reduce AIVs, Shared=0, RMS off; same-host MTE, cross-host URMA Z
direct. Correctness passed 32 rank-rounds; plain profiling passed 960 and
trace profiling passed 208. Every rank passed in all three phases, every
launcher exited zero, and no cleanup error or owned native rank remained.
All 3328 AIV records passed validation; 2560 remained after trace warmup.

| Statistic | Plain baseline (us), n=50 | Diagnostic trace (us), n=10 |
|---|---:|---:|
| Minimum | 628.143 | 651.585 |
| Mean | 717.33674 | 673.4523 |
| Median / P50 | 651.1665 | 667.089 |
| P95, nearest-rank | 1054.448 | 711.403 |
| Maximum | 1351.907 | 711.403 |
| Population standard deviation | 150.023 | 19.175 |

These are per-epoch maxima of official kernel Task Duration over sixteen
ranks, not synchronized cross-rank wall-clock spans. Plain discards 10 of
60 tasks per rank; trace discards 3 of 13. Trace P50 is 15.9225 us (2.445%)
higher. Separate windows, sample counts and profiler settings prevent using
that difference as a calibrated observer overhead. The 1000-ticks/us
conversion passed all retained rank/epoch comparisons; per-rank median span
ratios were 0.995051–0.996192. The exit milestone precedes final record stores.

Compared with `f874482` on the **same host pair**, plain P50 is 39.47% lower,
mean 33.55% lower and P95 only 5.67% lower; the maximum is 16.64% higher.
These are separate observations, without interleaved A/B, controlled clocks
or individual-change ablations. They establish a lower typical observed
latency alongside greater tail variation, not uniform speedup.

A read-only recomputation from the saved 800 baseline samples matched every
reported statistic. Of 50 epoch maxima, 9 exceed 800 us, 7 exceed 900 us,
3 exceed 1000 us and 1 exceeds 1200 us. Epoch 40 is slowest at 1351.907 us:
14 ranks exceed 1 ms and 15 exceed 900 us, while the shortest duration is
559.753 us. Epoch 21 has 15 ranks above 1 ms. This is multi-rank slowdown in
the same logical epochs; durations alone do not establish a common clock
interval, interference, network delay or a specific source-rank cause.

Rank 2 has the largest diagnostic rank median, 666.3895 us. Its stage and
call statistics below use 80 correlated role-specific AIV records from ten
epochs; initialization uses all 160 AIV records. Parallel stages overlap.

| Rank 2 interval | Mean (us) | Median (us) |
|---|---:|---:|
| Initialize | 72.714 | 73.949 |
| Send initialized to DataDone | 305.555 | 309.793 |
| DataDone to NotifyDone | 46.754 | 42.662 |
| NotifyDone to Send exit | 237.528 | 234.580 |
| Reduce initialized to first reduce call | 440.116 | 438.535 |
| First reduce call to ReduceDone | 143.585 | 143.804 |
| ReduceDone to exit | 13.995 | 13.419 |

The new detail fields identify full Stop/Abort polling as a remaining Send
hotspot. The following are mean cumulative call intervals before DataDone:

| Send leaf family | Mean (us) | Mean count where available |
|---|---:|---:|
| Full Stop/Abort poll | 167.537 | 82.6625 |
| MTE drain | 39.590 | — |
| Send submission | 29.415 | — |
| Row metadata | 10.730 | 12 batches |
| Queue service | 4.005 | 6.8625 CQ polls, 6 CQEs retired |
| LocalStop | 1.421 | 168 |
| SlotTask load/store | 0.925 | 25.725 loads, 12 stores |

Full Stop/Abort polling accounts for 54.83% of mean Send data time in this
capture. `slot_scan` is 211.802 us mean and **includes nested calls**; never
add it to this table. Peer initialization is separate, averaging 9.634 us on
Send and 0.214 us on Reduce. The nonvirtual Base call wrappers make the listed
leaf families disjoint; subtracting them from mean Send leaves 51.934 us for
other control and observer work. This residual is not pure NIC latency.
CQEs can cover multiple WQEs, so six retired CQEs does not mean six rows.
Very short LocalStop measurements include timer overhead.

For a consistent rank-3 comparison, Send data median changes from 696.572 to
299.8695 us and Ready gate from 847.4515 to 431.4335 us; Reduce remains near
142–143 us. This points to Send/progress work for further analysis. Changing
poll cadence or visibility barriers still requires preserving stop detection
and all completion/publication conditions.

After the last observed Ready, the first reduce call follows in 0.9854 us
mean, 0.9315 us median, P95 1.239 us on rank 2. Across all target ranks and
Reduce workers, rank 14 is last observed in 817/1280 records (63.83%). This
field records local **observation order**, biased by scanning and caching,
not synchronized arrival order or proof that source rank 14 is the bottleneck.

Rank-2 mean pipeline ratios are Scalar 95.99%, MTE2 5.14%, MTE3 5.23% and
Vector 1.29%, with mean times 644.261, 34.4092, 35.0468 and 8.6978 us.
These metrics overlap. In representative rank-2 epoch 7 (official 670.420 us),
Send DataDone occurs at 343.439–388.673 us, NotifyDone at 416.749–433.981 us,
Reduce starts at 511.201–512.373 us and finishes at 653.027–654.401 us. S0
publishes CEnd at 664.253 us; the last AIV exits at 667.871 us, all relative
to the earliest local AIV entry.

![92bb096 representative timeline and detail timings](../../testing/results/combine-ep16-bs256-5961-92bb096-stage-timeline.svg)

The [selected numeric evidence](../../testing/results/combine-ep16-bs256-5961-92bb096-20261220.json)
contains hashes, detail statistics, counts and the five slowest baseline
epochs. Raw data remains on each originating host under
`/home/cyj/combine-pod3-92bb096-bs256-profile-e9317e841fd8/{correctness,baseline,trace}/`.
Master is `.59`, domain 0, ports 29862/29863/29864. Green retains
`combine-pod3-92bb096-prepared.json`, `combine-pod3-92bb096-availability.json`
and `combine-pod3-92bb096-performance-summary.json`.

Preparation used CrossZoneScript `1b436d213b81ec62b7b9af1fc5de8b3809eb6ea8`.
Actual sampling used `d64db050929caa6d61282a278c76e3a3334ca303`, entry
`combine_pod3_92bb_wait_profile.py`, task `combine-pod3-92bb096-profile-20261220`,
iteration 1. Read-only tail analysis used
`74fcd6107c9a8bdf477bec2e04585d5a1eebb901`, entry
`combine_92bb_saved_analysis.py`, task `combine-92bb-saved-tail-20261220`,
iteration 1; it launched no NPU. The stated C-only fixture and occupancy,
concurrency, failure-injection and attribution limits above still apply.

### 072162a target performance and 384 B progress profiling: PASS (2026-12-20)

The exact user-specified candidate is
`072162acc8091eacebc7081e7332d9e5f0fbdb29`. Both local CPU commands
`run_combine.sh cpu` and `run_combine_distributed.sh cpu` passed at this HEAD.
No production code was changed during validation. POD3 `.57`–`.64` passed
environment checks; `.59/.61` were selected idle, preserving the previous
host pair. Both received the complete LF snapshot at
`/home/cyj/DeepGEMM-Ascend-combine-072162acc809-pod3-lf`. Both Host and device
were rebuilt in each mode; corresponding hashes match across hosts:

| Mode | Device ELF bytes / SHA256 | Native Host bytes / SHA256 |
|---|---|---|
| Plain | 61192 / `347993271a2e9c91b891b8f59409af193c806d008c2bc90fd72e973d8aaa10ac` | 82040 / `8e4b6e662e9d595d2954f00be916f9c5a50958cb365ea137b15fb5ee7907d4d5` |
| Trace | 74368 / `f00c8e7e2ca9154c5df71159593842b0f0c5cd8b638cee335f2d0e3accf8487c` | 148576 / `a935b074a4fce6b44ffb284941d4f88bdc9afdeb1f6707771f24ed657d953007` |

Both hosts used Ascend950DT, CANN 9.2.0 and the previously recorded matching
TileXR library hash `ce5567f8e3d117a7b443095f49a37917ebcc0450d4ceb094c0afed3b6619104b`.
No dependencies were installed. The trace buffer contains sixteen 384 B AIV
records followed by sixteen 128 B target Ready stamps: 8192 B per rank per
epoch. The parser checks all 16 `detail` and 16 `progress` fields, target
ownership, submission bounds and data doorbell/CQE/SendDone ordering.

Every phase checked all sixteen devices idle immediately before concurrent
launch. The case is EP16, **256 tokens per rank**, H5120, TopK6, BF16,
8 Send + 8 Reduce AIVs, Shared=0, RMS off, same-host MTE and cross-host URMA
Z direct. Correctness passed 32 rank-rounds; plain profiling passed 960;
trace profiling passed 208. Every rank passed, every launcher exited zero,
with no cleanup errors or owned native ranks remaining. All 3328 AIV records
and 3328 target stamps passed; 2560 AIV records remain after trace warmup.

| Statistic | Plain baseline (us), n=50 | Diagnostic trace (us), n=10 |
|---|---:|---:|
| Minimum | 428.396 | 463.993 |
| Mean | 569.99078 | 476.6743 |
| Median / P50 | 463.7125 | 471.934 |
| P95, nearest-rank | 982.058 | 528.016 |
| Maximum | 2538.889 | 528.016 |
| Population standard deviation | 318.497 | 17.841 |

The primary metric is the per-epoch maximum of official kernel Task Duration
across sixteen ranks, not synchronized cross-rank wall time. Plain discards
10 of 60 tasks per rank; trace discards 3 of 13. Trace P50 is 8.2215 us
(1.773%) higher, but its mean is lower because it lacks the large baseline
outlier. Different sample sizes, windows and profiler settings do not isolate
observer overhead. The 1000-ticks/us conversion passed every retained
epoch/rank comparison; per-rank median span ratios range 0.989423–0.992059.
The observer exit timestamp precedes the enlarged final record stores.

Relative to `92bb096` on the same pair, observed plain P50 is 28.79% lower,
mean 20.54% lower and P95 6.87% lower; the maximum is **87.80% higher**.
These are separate windows, without interleaved A/B, controlled clocks or
per-change ablations. They do not establish uniform improvement or an
individual optimization's speedup.

Read-only recomputation from all 800 saved baseline samples matches every
statistic. Of 50 epoch maxima, ten exceed 500 us, eight exceed 750 us and one
exceeds 1 ms. The maximum occurs in epoch 30 on rank 1 at 2538.889 us; fifteen
ranks exceed 1 ms while the shortest rank duration is 313.154 us. Epochs 20
and 56 reach 982.608 and 982.058 us. These are multi-rank slowdowns in the same
logical epochs, without synchronized starts or an established root cause.

Rank 2 has the largest diagnostic rank median, 470.9685 us. Stage summaries
use 80 correlated role-specific AIV records across ten epochs; initialization
uses 160 records. Overlapping role intervals must not be added:

| Rank 2 interval | Mean (us) | Median (us) |
|---|---:|---:|
| Initialize | 74.674 | 73.831 |
| Send initialized to DataDone | 194.581 | 193.449 |
| DataDone to NotifyDone | 33.398 | 33.834 |
| NotifyDone to Send exit | 158.392 | 157.861 |
| Reduce initialized to first reduce call | 332.341 | 332.542 |
| First reduce call to ReduceDone | 52.280 | 52.458 |
| ReduceDone to exit | 11.659 | 12.333 |

Rank-2 mean Send call accumulation is full Stop/Abort polling 84.228 us,
Send submission 30.515 us, MTE drain 25.516 us, Row metadata 10.961 us,
queue service 4.102 us and LocalStop 1.831 us. The measured full poll is
43.29% of Send data time, versus 54.83% previously. `slot_scan` averages
146.987 us and includes nested transfer work, but now excludes independent
Free and pending-retirement checks; it is not directly the old scan interval.
Do not add it to its children. Disjoint leaf calls leave 37.428 us for other
control and observer work, not pure NIC latency. Peer initialization remains
outside this interval: Send 9.482 us, Reduce 0.192 us mean.

Before DataDone, each Send records 12 Row batches and 12 slot probes;
GM SlotTask loads, stores and their time are all zero. Mean full Stop count
is 41.2375, versus 82.6625 in the previous capture; LocalStop count stays 168.
CQ polling is seven attempts and six retired CQEs; CQEs can cover many WQEs.
The new whole-kernel Send counters average 74.2375 `stop_step`, 24
`stop_segment`, 12 `stop_ack`, 1.5 `stop_free`, 5.125 `stop_notify` and 0.125
`stop_finish`. Their full-kernel scope differs from pre-DataDone D1 counters.
Each Send submits 12 blocks, reaches peak pending 12 and drains nonempty MTE
12 times. Bypass count is zero in these rank-2 samples: this preloaded fixture
does not exercise stalled-slot bypass or a 16-entry pending queue at capacity.

Reduce records 32 local checks and five `stop_reduce` checks per worker, plus
88.2625 mean `stop_step` checks over the full kernel. Its batch/local stop
time totals 11.632 us mean. The accumulated reduce-call time is now 4.437 us,
versus 76.914 us previously: the source moved `poll_any_stop` out of
`Reducer::reduce` into Engine batch/local checks, changing that call boundary.
This is not a measurement of complete vector-compute latency. Mean reported
Vector time remains 8.7108 us, versus 8.6978 us previously. The observed
complete Reduce stage is shorter; attribution needs a separate ablation.

The new rank-local milestone intervals are:

| Rank 2 interval | Mean (us) | Median (us) | Samples |
|---|---:|---:|---:|
| Last data doorbell to last observed data CQE | 36.120 | 36.366 | 80 |
| Last data CQE to last SendDone | 6.515 | 6.369 | 80 |
| Last SendDone to DataDone | 3.997 | 3.118 | 80 |
| DataDone to target Ready submission | 17.700 | 17.661 | 160 |
| Target Ready submission to NotifyDone | 15.698 | 17.015 | 160 |

These are local progress/observation intervals, not pure network latency.
URMA Ready stamps mean enqueue succeeded; MTE/self stamps mean the write call
returned. Remote visibility still follows the established transport completion
conditions. Cross-rank clocks are uncalibrated, so source Ready submission
cannot be subtracted from another rank's Ready observation.

The slowest retained **trace** epoch is epoch 5 on rank 1, 528.016 us. On that
rank's local timeline, the last data doorbells occur at 224.699–226.688 us,
CQ observations at 261.615–266.510 us, SendDone at 268.048–274.268 us,
DataDone at 270.732–277.222 us and NotifyDone at 297.619–305.995 us. Target
Ready submissions occur at 280.197–289.797 us. Reduce's last Ready observation
is at 455.028–455.609 us, first reduce at 458.723–459.248 us and completion
at 510.875–512.342 us. Thus 152.728 us separates the latest local NotifyDone
and earliest Reduce call. That interval includes waiting for incoming rank
readiness; it does not identify which peer or transport caused the wait.

The baseline's 2.539 ms epoch 30 did **not** recur in this separate ten-epoch
trace. Equal epoch numbers across plain and trace are different executions.
The captured trace cannot explain that baseline outlier. Across 1280 Reduce
records, source rank 14 is last observed 1104 times (86.25%); scan-order bias
still prevents treating this as arrival order or a source-rank bottleneck.

Representative rank-2 epoch 4 has official duration 470.338 us. DataDone is
at 271.608–286.446 us, NotifyDone at 308.064–315.435 us, Reduce starts at
398.216–398.674 us and finishes at 450.901–452.104 us. S0 publishes CEnd at
463.846 us; the last AIV exits at 466.126 us. Mean rank-2 pipeline ratios are
Scalar 95.82%, MTE2 7.18%, MTE3 6.47% and Vector 1.85%, with overlapping
mean times 451.182, 33.8349, 30.4581 and 8.7108 us.

![072162a local timeline, completion stamps and detail timings](../../testing/results/combine-ep16-bs256-5961-072162a-stage-timeline.svg)

The [selected numeric evidence](../../testing/results/combine-ep16-bs256-5961-072162a-20261220.json)
contains hashes, timings, counts, local milestones and baseline tail evidence.
Raw artifacts stay on both hosts under
`/home/cyj/combine-pod3-072162a-bs256-profile-aad584a91946/{correctness,baseline,trace}/`.
Master is `.59`, domain 0, ports 29872/29873/29874. Green retains
`combine-pod3-072162a-prepared.json`, `combine-pod3-072162a-availability.json`
and `combine-pod3-072162a-performance-summary.json`.
Preparation used script `402f457352b5bb72933ea9979ba4546b67f65724`;
actual sampling used `d236b1b7ea9c3fa1876e4f1a514b3440c41eb04b`, entry
`combine_pod3_072162a_wait_profile.py`, task `combine-pod3-072162a-profile-20261220`,
iteration 1. Saved-tail analysis used `8ab3345d8616073a330cc77a4264e2f4cfba2d50`,
entry `combine_072162a_saved_analysis.py`, task `combine-072162a-saved-tail-20261220`,
iteration 1, without launching NPU work. The C-only fixture, occupancy,
clock, attribution and untested Shape/failure/concurrency limits remain.

### 29637e1 EP16 with explicit warmup and one-time clock alignment: PASS (2026-12-20)

The exact candidate is `29637e1ede7603d8071837ef9b5969e3b26c03c1`.
Both local CPU commands `run_combine.sh cpu` and
`run_combine_distributed.sh cpu` passed, including logical clock exchange and
five launcher tests. No production code was changed during measurement.
POD3 `.61/.62` were selected idle because `.59` was busy. Both received the
complete LF snapshot at `/home/cyj/DeepGEMM-Ascend-combine-29637e1ede76-pod3-lf`.
Host and device were rebuilt in both modes, including the clock kernels;
corresponding artifacts match across hosts:

| Mode | Device ELF bytes / SHA256 | Native Host bytes / SHA256 |
|---|---|---|
| Plain | 103712 / `1bcf291f92afe9b750e7bf60382de2239128c4d1e6444b278b99504c8ec2d01e` | 147896 / `dfc10c57f60ea6e269a0efe903ba8ccafeec49072bff81fd17d9164f454a8e56` |
| Trace | 96232 / `7a832437325e37d7e67a81e832366a6fe52b729ef0123149c68586d6b7745fe1` | 149544 / `7c573e084a01716213e557f92dd6a66ab09b1831ce40671dfe93db617d0816b0` |

Hardware remains Ascend950DT / aarch64, CANN 9.2.0, with the installed TileXR
library hash `ce5567f8e3d117a7b443095f49a37917ebcc0450d4ceb094c0afed3b6619104b`.
No dependencies were installed. Every phase checked all sixteen devices idle
before concurrent launch. The case remains EP16, **256 tokens per rank**,
H5120, TopK6, BF16, eight Send and eight Reduce AIVs, Shared=0, RMS off,
same-host MTE and cross-host URMA Z direct.

Correctness used two rounds with explicit warmup 0. Plain used
`--iterations 60 --warmup 10 --clock-align 1`; Trace used
`--iterations 53 --warmup 3 --clock-align 1`. Every phase passed on all ranks:
32 correctness, 960 plain and 848 trace rank-rounds. Both launchers exited
zero each time, with no cleanup error or owned native rank remaining.
Bidirectional rank-0 IPC mapping, mailbox calibration and deadline release
passed on this pair. This validates the stated rank-0 calibration exchanges,
not arbitrary IPC mappings between every pair.

Each rank emitted exactly one accepted `COMBINE_CLOCK` per phase, at epoch
1, 11 and 4 respectively. Host warmup flags and all epoch counts passed.
The two clock kernels were excluded by name from Combine task statistics.
The trace ABI is now 512 B per AIV plus 128 B per target and 128 B of Ready
observations per AIV at EP16: 12288 B total per rank. All 13568 AIV records,
13568 target stamps and 108544 per-source Ready observations passed;
12800 AIV records remained after warmup. Every retained clock/span check and
all 50 native `COMBINE_START` records matched the merged clock models.

| Statistic | Plain baseline (us), n=50 | Diagnostic trace (us), n=50 |
|---|---:|---:|
| Minimum | 259.614 | 270.901 |
| Mean | 372.57948 | 378.65148 |
| Median / P50 | 334.851 | 348.7395 |
| P95, nearest-rank | 630.613 | 627.208 |
| Maximum | 869.927 | 747.633 |
| Population standard deviation | 109.334 | 89.415 |

The primary metric remains the per-epoch maximum official Combine Task
Duration across sixteen ranks, not synchronized wall-clock duration.
Trace P50 is 13.8885 us (4.148%) higher, across different profiler settings
and windows; this is not calibrated observer overhead. Per-rank median
AIV-span/task-duration ratios are 0.984238–0.988885; exit markers precede the
final record writes. The previous `072162a` plain P50 was 463.7125 us, so the
new observed value is 27.79% lower. Host pair, explicit warmup and alignment
conditions also changed. This is not a controlled code-speedup comparison.

Read-only recomputation of all 800 saved plain samples matches every
statistic. Eight epoch maxima exceed 400 us, six exceed 500 us, one exceeds
750 us and none exceeds 1 ms. Epoch 59 is slowest at 869.927 us on rank 1;
fifteen ranks exceed 750 us, while the shortest rank is 232.141 us. Plain
and trace are separate runs; do not match their outliers by epoch number.

#### Single release versus subsequent entry skew

The alignment gate executes only before the first measured epoch. The
model-reported release skew is 0.001 us in every phase, while maximum initial
RTT-derived error halfwidth is 3.153 us for correctness, 2.765 us for plain
and 2.838 us for Trace. These quantities do not demonstrate nanosecond physical
synchronization. Later oscillator drift is not measured or bounded by that
initial halfwidth.

The first measured Trace epoch, epoch 4, has model-corrected entry skew
0.106 us and critical duration 270.901 us. Across all fifty epochs the
entry-skew median is 102.402 us, mean 128.29482 us, P95 368.303 us and
maximum 483.260 us. Excluding the first gated epoch, the remaining 49 have
median 104.166 us and minimum 72.287 us. The one-time gate therefore does
not synchronize subsequent Host launches. Across fifty paired Trace epochs,
entry skew and critical Task Duration have Pearson r=0.996381. Correlation
alone is not a root-cause proof; the targeted Host evidence below narrows
the observed boundary.

| Trace epoch | Critical rank / duration (us) | Latest entrant | Entry skew (us) | Late source's own duration (us) |
|---|---|---:|---:|---:|
| 31 | rank 3 / 747.633 | rank 0 | 483.260 | 256.259 |
| 52 | rank 1 / 681.716 | rank 0 | 414.990 | 257.055 |
| 20 | rank 2 / 627.208 | rank 11 | 368.303 | 253.169 |

In epoch 31, using the earliest corrected device entry (rank 1) as origin,
rank 3 enters at 10.321 us and finishes its local Send notifications by
213.614 us. Rank 0 enters at 483.260 us. It submits Ready to rank 3 at
676.417 us, 193.157 us after its own entry. Rank 3 first observes that Ready
at 690.749 us and begins reducing at 693.593 us. The late source's own
kernel is short; the earlier-entered rank waits for its readiness. The
14.332 us corrected submit-to-first-observation difference includes local
submission/observation timing, calibration error and unmeasured drift;
it is not a pure network-latency measurement.

Read-only extraction of selected `COMBINE_HOST` lines establishes a slow
Host launch boundary in these same Trace epochs. Compare Host steady-clock
values only on the same machine; never align them directly to device ticks:

| Epoch / host | Rank | Barrier return (us) | Launch-call entry (us) | Launch-call return (us) | Call duration (us) |
|---|---:|---:|---:|---:|---:|
| 31 / .61 | 0 | 104.971 | 105.021 | 540.292 | 435.271 |
| 31 / .61 | 1 | 0.000 | 0.380 | 49.390 | 49.010 |
| 31 / .61 | 3 | 12.590 | 12.650 | 48.980 | 36.330 |
| 52 / .61 | 0 | 69.181 | 69.431 | 463.672 | 394.241 |
| 20 / .62 | 11 | 19.190 | 19.220 | 343.631 | 324.411 |

Each host/epoch uses its own earliest barrier return as origin. The API is
`aclrtLaunchKernelWithHostArgs`. Rank 6 on `.61` also spends 282.141 us in
that call in epoch 31. The evidence identifies delayed barrier returns and
long launch calls before late device entries; it does not isolate Runtime,
OS scheduling or device-queue internals. The measured long tail includes
collective waiting for late ranks and cannot be assigned entirely to
transport or Reduce computation.

![29637e1 slow epoch Host and corrected device timelines](../../testing/results/combine-ep16-bs256-6162-29637e1-clock-timeline.svg)

Late cross-card differences also expose the precision limit of one-time
models: in epoch 52, source 2 to target 1 has observation-minus-submission
-25.220 us, versus an initial combined halfwidth of 2.428 us. The submit
stamp follows the call, observation order is sampled, and later drift is
unmeasured. Preserve the negative value; do not treat it as network latency
or use it to claim a specific timing fault.

#### Kernel stages and new diagnostics

Rank 1 has the largest diagnostic rank median, 345.9155 us. Role statistics
use 400 correlated AIV records across fifty epochs; initialization uses 800.
Send and Reduce intervals overlap and must not be added:

| Rank 1 interval | Mean (us) | Median (us) |
|---|---:|---:|
| Initialize, all AIVs | 9.563 | 9.302 |
| Send initialized to DataDone | 166.613 | 166.535 |
| DataDone to NotifyDone | 18.039 | 18.423 |
| NotifyDone to Send exit | 168.544 | 143.742 |
| Reduce initialized to first reduce call | 303.017 | 278.038 |
| First reduce call to ReduceDone | 49.257 | 49.274 |
| ReduceDone to exit | 10.409 | 10.115 |

D4 splits initialization: entry-to-config-loaded means are 4.167 us on Send
and 4.394 us on Reduce; IO construction about 0.23 us; peer initialization
9.732 / 0.255 us respectively; final Engine/mark gap about 0.061 us. Summed
role means are 14.189 us for Send and 4.937 us for Reduce. These are observed
call intervals, not individual-change speedups.

Mean Send accumulation is full Stop 51.182 us, send calls 30.455 us,
MTE drain 29.169 us, Row metadata 10.686 us, queue service 4.745 us and
LocalStop 0.513 us. Full Stop is 30.72% of the mean Send data interval.
Disjoint leaf calls leave 39.862 us for other control and observer work.
`slot_scan` averages 149.768 us and contains nested transfer and inner CQ
service work; never add it to those children. Each Send still uses twelve
Row batches/probes and zero GM SlotTask accesses. Mean full pre-DataDone
Stop count is 40.7175; LocalStop count 168. Six data CQEs retire in 9.39 mean
attempts, including eight inner-loop attempts that retire five CQEs. Pending
peak is six; twelve blocks submit, twelve nonempty MTE drains occur and
bypass count is zero in these samples. Pending-capacity/stalled-ring paths
remain outside this preloaded device fixture.

Mean local completion intervals are last doorbell to last observed CQE
16.523 us, last CQE to last SendDone 4.264 us, SendDone to DataDone 2.296 us,
DataDone to each target Ready submission 7.889 us, and submission to NotifyDone
10.150 us. Last observed Ready to first reduce averages 2.687 us. These are
progress/observation intervals, not exclusive DMA/NIC times. Mean Reduce
stop time is 7.096 us and reduce-call accumulation 4.606 us; Vector pipeline
time is 8.70574 us, so the call value is not standalone compute latency.

Representative rank-1 epoch 25 has official duration 346.951 us. DataDone
is at 175.891–181.649 us, NotifyDone at 194.219–202.561 us, Reduce begins
at 283.532–283.794 us and finishes at 332.713–333.886 us; S0 CEnd is at
341.224 us and the last AIV exits at 342.869 us. Mean pipeline activity
ratios are Scalar 93.608%, MTE2 9.550%, MTE3 9.102% and Vector 2.418%,
with overlapping mean times 348.834, 34.44162, 32.82952 and 8.70574 us.

![29637e1 representative AIV stages and call timings](../../testing/results/combine-ep16-bs256-6162-29637e1-stage-timeline.svg)

The [selected numeric evidence](../../testing/results/combine-ep16-bs256-6162-29637e1-20261220.json)
contains measurement identity, hashes, phase/clock statistics, local milestones
and the selected same-host submission timings. Full raw artifacts remain on
both hosts at
`/home/cyj/combine-pod3-29637e1-bs256-profile-82645692835e/{correctness,baseline,trace}/`.
Master is `.61`, domain 0, ports 29882/29883/29884. Green retains
`combine-pod3-29637e1-prepared.json`, `combine-pod3-29637e1-availability.json`,
`combine-pod3-29637e1-performance-summary.json` and
`combine-29637e1-post-analysis.json`.
Preparation used CrossZoneScript `6b56d0dc407ff599aaa2fc539f7dcac88e7b7fc8`.
Sampling used `8ea9126706ed2c4e8bba155430a4d3949e1da812`, entry
`combine_pod3_29637e1_wait_profile.py`, task `combine-pod3-29637e1-profile-20261220`,
iteration 1. Read-only post-analysis used
`4068c3d3ca66ee198ff1da94078af8742a430c11`, entry
`combine_29637e1_saved_analysis.py`, task `combine-29637e1-post-analysis-20261220`,
iteration 1; it launched no NPU work. This C-only fixture still excludes
concurrent GMM, dynamic refill, other Shapes and device failure injection;
pre-launch occupancy checks do not prove whole-run exclusivity or clock stability.

### 57665ca versus c9ff990 EP16 with per-epoch clock alignment: PASS (2026-12-21)

Both requested candidates passed in the requested order on the same POD3 pair,
`.61` (ranks 0–7) and `.62` (ranks 8–15). The unchanged-device baseline is
`57665cac19a30792517a14469317aa35250eff8a`; the optimized candidate is
`c9ff990497a45de5e06e658488e5e6767f80e101`. No production code was changed
for measurement. The baseline plain and Trace device ELF hashes match those
of `29637e1`, confirming that the control retains that device implementation.
The control uses its fixed 16-WQE batch; the optimized build explicitly sets
`COMBINE_WQE_BATCH=32`. Batch 64 was not tested on NPU in this comparison.

Both candidates received separate full LF snapshots and fresh plain/Trace
Host and device builds, including clock kernels. Corresponding hashes match
on both hosts. Hardware is Ascend950DT / aarch64 with CANN 9.2.0 and the same
installed TileXR library SHA256
`ce5567f8e3d117a7b443095f49a37917ebcc0450d4ceb094c0afed3b6619104b`.
The SDK source commit is not established by that library hash. No dependencies
were installed. Blue CPU protocol and distributed-launcher checks passed on
each exact candidate; parser/controller checks covered changing per-epoch
models, malformed clock/D5 records and clock-task exclusion.

| Candidate / mode | Device ELF bytes / SHA256 | Native Host bytes / SHA256 |
|---|---|---|
| 57665ca / baseline | 103712 / `1bcf291f92afe9b750e7bf60382de2239128c4d1e6444b278b99504c8ec2d01e` | 147896 / `7a0de34b48f3d333852ca16251b53f58fc0f43252a4f853d5c3eedbb36d86356` |
| 57665ca / trace | 96232 / `7a832437325e37d7e67a81e832366a6fe52b729ef0123149c68586d6b7745fe1` | 149544 / `4baaf6c3274d155eb5d4323d6cb4e4df7330eaf9de138a3628c8778636cc4fe8` |
| c9ff990 / baseline | 125960 / `f0c9110147a3e07471e87e66468e792e5475e5622ab28674c58a83a0252031f2` | 147896 / `bfcb32d95f248646bba25b0b2a20e8d884bbfec8fdf5d418f6586c969989651b` |
| c9ff990 / trace | 97696 / `a9c218c0637b1c9fadbbf8e0ae5a1921ea59300a3977771b6f590b4ef50232c7` | 149544 / `3be83b8187a66f88105792d204ede6628a2f85208396c59ee3ace1ab4a461be2` |

The Shape remains EP16, **BS256 per rank** (4096 global tokens), H5120,
TopK6, BF16, sixteen AIVs (eight Send / eight Reduce), Shared=0, RMS off,
same-host IPC/MTE and cross-host URMA Z direct. Each candidate used:

| Phase | Explicit options | Retained measurement |
|---|---|---|
| Correctness | `--iterations 2 --warmup 0 --clock-align 1 --clock-align-mode each` | 32 checked rank-rounds |
| Plain | `--iterations 60 --warmup 10 --clock-align 1 --clock-align-mode each` | 50 epoch maxima / 800 rank samples |
| Trace | `--iterations 53 --warmup 3 --clock-align 1 --clock-align-mode each` | 50 epoch maxima / 800 rank samples |

Every rank and round passed, both launchers exited zero in every phase, and
there were no cleanup errors or owned native ranks remaining. Each phase
required all sixteen devices idle before launch. Both first sampling attempts
stopped at an indeterminate occupancy check **before any NPU launch**. Fresh
read-only checks and the unchanged idle gates allowed iteration 2 to proceed.
Those pre-launch blocks are not device correctness failures; the transient
probe failure's internal cause was not established.

#### Official performance comparison

The metric is the maximum named Combine msprof Task Duration over sixteen
ranks in each epoch. Plain uses task-time on / ai-core off; Trace additionally
uses ai-core on / PipeUtilization. Both clock tasks are excluded by name.
Calibration and deadline waits are excluded; this is not collective wall time
including Host bootstrap, clock alignment, validation or transfers outside the kernel.

| Mode / candidate | Minimum (us) | Mean (us) | P50 (us) | P95 (us) | Maximum (us) | Stddev (us) |
|---|---:|---:|---:|---:|---:|---:|
| baseline / 57665ca | 255.569 | 257.414 | 257.529 | 258.933 | 259.314 | 0.988 |
| baseline / c9ff990 | 213.236 | 214.607 | 214.406 | 216.027 | 218.763 | 0.963 |
| trace / 57665ca | 267.218 | 270.308 | 270.311 | 272.229 | 272.716 | 1.184 |
| trace / c9ff990 | 264.160 | 266.774 | 266.387 | 269.551 | 271.391 | 1.420 |

Read-only recomputation of all 800 rank samples per mode per candidate matches
every original statistic. P95 uses nearest rank and standard deviation is
population standard deviation. Plain P50 decreases by **43.123 us / 16.7449%**,
a **1.20113x** speedup; mean decreases 16.6297%, P95 16.5703% and maximum
15.6378%. All sampled epoch maxima are below 260 us before and 219 us after.
The slowest plain epochs are baseline epoch 34 (rank 3, 259.314 us) and
optimized epoch 33 (rank 4, 218.763 us).

Trace P50 improves only 1.45166%, from 270.311 to 266.387 us. Its gap versus
plain grows from 12.782 us (4.9633%) to 51.981 us (24.2442%). Different binaries,
expanded observer diagnostics and profiler settings contribute to these gaps;
they are not isolated instrumentation costs. Trace overall speedup must not
replace the plain performance result. This is a same-pair, same-Shape,
same-parameter ordered comparison in separate windows, without interleaved
A/B or per-optimization ablations.

![Each-mode official performance comparison](../../testing/results/combine-ep16-bs256-6162-57665ca-c9ff990-each-performance.svg)

#### Per-epoch clock evidence

Each card has 50 accepted `COMBINE_CLOCK` records in each sampling phase:
plain epochs 11–60 and Trace epochs 4–53, 800 models per phase. Correctness
has two calibrations per card. Both rank-0 bidirectional mailbox calibration
and deadline release passed. Every Trace epoch uses its own rank offsets;
all fifty merged entry-skew results match native `COMBINE_START` exactly.

| Trace clock quantity (us) | 57665ca | c9ff990 |
|---|---:|---:|
| Entry skew median | 0.125 | 0.103 |
| Entry skew P95 | 0.256 | 0.223 |
| Entry skew maximum | 0.334 | 0.385 |
| Maximum per-rank calibration halfwidth | 3.108 | 3.117 |
| Maximum model-reported release skew | 0.001 | 0.001 |

These small entry/release skews are corrected model estimates, not independent
physical synchronization accuracy. Per-round calibration limits reuse of old
models, but does not eliminate calibration error, within-round drift or the
post-call/polling semantics of Ready timestamps. The previous once-mode
`29637e1` P50 of 334.851 us is a different launch condition; the unchanged
kernel's each-mode P50 of 257.529 us must not be counted as code optimization.

#### Matched rank-3 Trace findings

Both traces have their largest rank median on rank 3. The following means
compare that same rank, using 400 correlated records per role over fifty
epochs (initialization uses 800). Stages, nested calls and pipeline activity
overlap and are not additive:

| Rank-3 interval, mean (us) | 57665ca | c9ff990 |
|---|---:|---:|
| Initialize, all AIVs | 9.562 | 9.743 |
| Send initialized to DataDone | 166.317 | 161.449 |
| DataDone to NotifyDone | 17.323 | 19.664 |
| Reduce initialized to first reduce | 199.338 | 191.656 |
| First reduce to ReduceDone | 49.200 | 51.287 |
| Send call accumulation | 30.455 | 26.481 |
| MTE drain call accumulation | 28.098 | 6.601 |
| Queue service accumulation | 4.854 | 3.724 |
| Reduce call accumulation | 4.554 | 6.228 |
| Full pre-DataDone Stop accumulation | 51.396 | 66.665 |

Nonempty MTE drains fall from twelve to **three per Send AIV**, with drain-call
accumulation falling 76.51%, from 28.098 to 6.601 us. Optimized D5 records
three window drains, zero wait/pressure/abort drains and zero residual tail
drains in these twelve-block samples. Data CQEs retired fall from six to
three; inner attempts/retirements fall from 8/5 to 5/2. Optimized data batching
records **96 WQEs / three doorbells = 32 WQEs per doorbell**. Pending peak rises
from six to eight; all twelve blocks still submit and receive SendDone,
with zero bypass blocks. These confirm the exercised batching/retirement
path, not behavior under a full/stalled ring or concurrent GMM.

Optimized successful Send calls split into 10.060235 us on MTE and
16.42033 us on URMA, totaling 26.480565 us. First-to-last data doorbell
span averages 86.6709475 us; it includes intervening scheduling, not just
NIC service. These new path calls include child work. Slot-scan accumulation
falls from 149.164 to 134.045 us, while full Stop accumulation rises from
51.396 to 66.665 us and Row metadata from 10.777 to 11.725 us. This Trace
does not establish an isolated S3-A stopping-cost win.

Reduce active time rises from 49.200 to 51.287 us, and Reduce-call accumulation
from 4.554 to 6.228 us; R1 now includes prefetch in its observed call range.
Vector pipeline time remains about 8.7 us (8.71764 / 8.70338). These intervals
do not demonstrate standalone R1 compute speedup. Last data doorbell to last
observed CQE increases from 16.102 to 21.178 us, and last CQE to last SendDone
from 4.270 to 8.488 us; neither is an isolated network latency measurement.

The representative rank-3 epochs are baseline epoch 6 (268.423 us) and
optimized epoch 45 (264.611 us), each chosen near that rank's median in its
own run. The figure selects AIV 0 and AIV 8 with separate rank-local origins;
epoch numbers across runs do not identify the same operation.

![Matched rank-3 stages and diagnostics](../../testing/results/combine-ep16-bs256-6162-57665ca-c9ff990-each-profiling.svg)

Each candidate validates 13568 AIV records, 13568 target stamps and 108544
per-source Ready observations, retaining 12800 AIV records after warmup.
The output layout is 512 B per AIV, 128 B per target and 128 B Ready observation
stride per AIV at EP16, totaling 12288 B per rank per epoch. Diagnostic field
count changes from seven to sixteen within the same 512 B ABI; Host/device
and offline parser must match. Only the selected Shape and 32-WQE optimized
build have these device results. Shared/RMS, other Shapes, dynamic refill,
concurrent GMM and failure paths remain outside this NPU fixture.

#### Artifacts and replay identity

The [selected numeric evidence](../../testing/results/combine-ep16-bs256-6162-57665ca-c9ff990-each-20261221.json)
contains exact identities, hashes, options and selected statistics, reconstructed
from bounded CrossZone summaries rather than raw exported profiling records.
Full artifacts remain on both hosts under:

- `/home/cyj/combine-pod3-57665ca-each-bs256-profile-72ecee3403a6/{correctness,baseline,trace}/`
- `/home/cyj/combine-pod3-c9ff990-each-bs256-profile-175f97d0b83d/{correctness,baseline,trace}/`

These contain receipts, node summaries, native rank logs and profiler raw/CSV.
Green saves `combine-pod3-<candidate>-each-{prepared,availability,performance-summary}.json`
and `combine-each-57665ca-c9ff990-comparison.json`. Master is `.61`, domain 0;
ports are 29902/29903/29904 before and 29912/29913/29914 after.

Baseline preparation used CrossZoneScript `3d40252ff63176f0edda48f3979dde6c44eb0678`;
its successful sampling used `50bb380e5d32ad36e88217fff66b2d22cc238786`, entry
`combine_pod3_57665ca_each_wait_profile.py`, task
`combine-pod3-57665ca-each-profile-20261221`, iteration 2. Optimized preparation
used `702dcb06fafd6b95d4447b4bff4e28b8e4de7556`; successful sampling used
`ae34c38befcf07465685dee96da1cd86696a69f7`, entry
`combine_c9ff990_retry_after_probe.py`, task
`combine-pod3-c9ff990-each-profile-20261221`, iteration 2. That entry first
performs read-only occupancy recovery, then uses the unchanged sampling
implementation from `702dcb06fafd6b95d4447b4bff4e28b8e4de7556`.
Saved-only comparison used `0e4f25765e5db8305ee6ee77d0f07706df1d3a26`, entry
`combine_each_comparison.py`, task
`combine-each-57665ca-c9ff990-comparison-20261221`, iteration 1; it launched no NPU.

### 00d682d EP16 plain and light Trace: PASS (2026-12-21)

The exact candidate is `00d682d6f8579b20da13a8fd7ec59e7458772df3` on
`codex/megamoe-pooled-combine`. The requested plain and light runs both passed
on the previous POD3 pair, `.61` (ranks 0–7) and `.62` (ranks 8–15).
The fixture remains EP16, BS256 **per rank** (4096 global tokens), H5120,
TopK6, BF16, sixteen AIVs (eight Send / eight Reduce), WQE32, Shared=0 and
RMS off. This run did not repeat old versions, full Trace, WQE64 or other
resource configurations. No production code was changed for measurement.

Both hosts received a fresh LF snapshot at
`/home/cyj/DeepGEMM-Ascend-combine-00d682d6f857-6162-light-lf`, with separate
plain and light Host/device builds. Corresponding hashes match across hosts:

| Mode | Device ELF bytes / SHA256 | Native Host bytes / SHA256 |
|---|---|---|
| Plain | 126192 / `1c717521004c964700ee87347e7b5f30b388d514e363e20628c291c5c9ba575c` | 147896 / `bfcb32d95f248646bba25b0b2a20e8d884bbfec8fdf5d418f6586c969989651b` |
| Light | 130840 / `90ebfa9214724305b8d0adbe2122ae49663f1df3218c99b4460b28073e8b7a36` | 148688 / `9bab72e98e7415854f2dd12cd682903c8c02a2dc0f50a5f590b53f2367b45156` |

The environment remains Ascend950DT / aarch64, CANN 9.2.0 and the installed
TileXR SDK at `/home/cyj/combine32-compare/install`. The library SHA256 is
`ce5567f8e3d117a7b443095f49a37917ebcc0450d4ceb094c0afed3b6619104b`
on both hosts; its source revision is not established. No dependencies were
installed. Blue CPU protocol and distributed-launcher checks passed on the
exact candidate archive at WQE32. Parser/controller checks exercised exact
kernel filtering, malformed light records, stage ordering, coverage, time
scale, changing per-epoch models and the two requested sample counts.

#### Requested sampling and correctness

Both modes explicitly use `--clock-align 1 --clock-align-mode each`.
The normal build uses `.build/pooled_combine`; `COMBINE_TRACE=light` uses
`.build/pooled_combine_light` and its matching native Host. The existing
msprof wrapper and collection settings are retained:

| Mode | Iterations / warmup | Exact msprof entry | Profiler settings | Formal samples |
|---|---|---|---|---:|
| Plain | `30 / 10` | `pooled_combine_snapshot` | task-time on, ai-core off, aicpu off | 20 epoch maxima / 320 rank samples |
| Light | `13 / 3` | `pooled_combine_snapshot_light` | task-time on, ai-core on, PipeUtilization, aicpu off | 10 epoch maxima / 160 rank samples |

The parser excludes clock tasks and matches the exact entry name, so plain
selection cannot include `_light` or `_trace`. Warmup is passed to the native
launcher and removed from official samples. Every warmup and formal round
retains the native snapshot correctness checks; no separate correctness
phase was added. Both nodes passed all their ranks: 240 checked rank-rounds
per node for plain and 104 per node for light, totaling 480 and 208.
All launcher exit codes are zero, with no cleanup errors or owned ranks
remaining. Preparation observed busy devices but launched no NPU; each
sampling phase subsequently required all sixteen devices idle before launch.

#### Official task durations

The statistic is the maximum exact named Combine msprof Task Duration over
sixteen ranks in each formal epoch. Calibration tasks and deadline waits
are excluded. This measures the named kernel, rather than collective wall
time including Host setup, alignment and validation. P95 uses nearest rank;
standard deviation is population standard deviation.

| Mode | Samples | Minimum (us) | Mean (us) | P50 (us) | P95 (us) | Maximum (us) | Stddev (us) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Plain | 20 | 229.243 | 231.2982 | 231.411 | 232.047 | 232.492 | 0.715846 |
| Light | 10 | 236.941 | 239.1625 | 238.2805 | 248.219 | 248.219 | 3.104861 |

Light P50 exceeds plain by **6.8695 us / 2.9685%**; the mean gap is
7.8643 us / 3.4001%. These are separate sampling windows with different
binaries and profiler settings, so the gaps are not isolated observer costs.
With only ten formal light samples, nearest-rank P95 equals the maximum.
That maximum is epoch 11, rank 12 (248.219 us); the next two are epoch 10,
rank 0 (239.650 us), and epoch 8, rank 2 (238.927 us). This short run does
not establish a long-tail distribution.

The historical `c9ff990` plain P50 is 214.406 us from fifty samples on the
same pair/Shape/each/WQE32. The current plain P50 is **17.005 us / 7.9312%
higher**. The old version was not rerun, and separate windows with different
sample counts do not establish a current controlled regression comparison
or identify which optimization caused the difference.

![00d682d plain and light task durations](../../testing/results/combine-ep16-bs256-6162-00d682d-light-performance.svg)

#### Light stages and coverage

Light uses a 128 B record per AIV, or **2048 B per rank per epoch**, without
the full Trace target stamps or Ready observation matrix. All 3328 records
(13 epochs × 16 ranks × 16 AIVs) passed identity, stage-order, coverage and
role checks; 2560 records remain after three warmups. Each Send AIV reports
192 rows and each Reduce AIV 32 tokens. The nine timestamp fields are
`entry`, `initialized`, `first_send`, `data_done`, `notify_done`,
`first_reduce`, `reduce_done`, `c_end`, `exit`. CEnd belongs to worker 0.

The largest rank median is rank 6 in plain and rank 3 in light; this is
distinct from the critical rank of each epoch. Rank 3's light stage means
use ten epochs, with 160 correlated AIV records for initialization and 80
per Send or Reduce role:

| Rank-3 interval | Mean (us) | P50 (us) | P95 (us) |
|---|---:|---:|---:|
| Entry → initialized, all AIVs | 9.9323 | 9.7155 | 15.527 |
| Send initialized → DataDone | 142.0091 | 141.7345 | 145.111 |
| DataDone → NotifyDone | 15.0943 | 15.373 | 18.313 |
| Send NotifyDone → exit | 61.5817 | 61.762 | 64.957 |
| Reduce initialized → first reduce | 169.6529 | 169.9065 | 170.895 |
| First reduce → ReduceDone | 49.3445 | 49.406 | 50.079 |
| ReduceDone → exit | 10.0925 | 10.040 | 12.187 |

Send data includes work before the first Send call. The Reduce gate includes
progress and Ready waiting; the active interval includes prefetch and
reduction scheduling. Light provides no per-call timers, CQ/Stop attribution
or Ready-source observations, so these intervals cannot identify an isolated
network or stopping cost. Different workers overlap; their intervals and
pipeline activity must not be added as exclusive kernel costs.

The representative near-median rank-3 epoch is 7, with official task duration
236.112 us. Its figure shows all sixteen AIVs using the earliest rank-local
AIV entry as origin, which differs from msprof task start. Median AIV-span /
official-duration ratios per rank range from 0.994326 to 0.995153, consistent
with the 1000 ticks/us scale check. Rank-3 pipeline means are 32.9109 us
MTE2, 31.8541 us MTE3, 8.7061 us vector and 223.9518 us scalar. Scalar
activity includes polling and does not imply that scalar arithmetic is the
exclusive bottleneck.

![00d682d representative sixteen-AIV light stages](../../testing/results/combine-ep16-bs256-6162-00d682d-light-stages.svg)

#### Per-epoch clock checks

Plain has twenty accepted calibrations per rank, epochs 11–30, totaling
320 models. Light has ten per rank, epochs 4–13, totaling 160 models.
Each light epoch uses its own offsets; all ten merged entry results match
native `COMBINE_START` exactly. Maximum calibration error halfwidth is
3.082 us plain / 3.105 us light; maximum model-reported release skew is
0.001 us in both. Light entry skew has median 0.101 us, P95 / maximum
0.177 us, and mean 0.1211 us. These corrected model estimates are not an
independent physical sub-microsecond synchronization guarantee.

#### Evidence and artifacts

The [selected numeric evidence](../../testing/results/combine-ep16-bs256-6162-00d682d-light-20261221.json)
records exact candidate/script identities, build hashes, options, statistics,
rank medians, selected light stages and the representative lanes. It is
reconstructed from the bounded returned summaries, not a raw profiler export
or a separate Blue recomputation of individual rank samples. Full node
profiles and samples remain in the Green summary and on the originating hosts.

Both hosts retain raw profiler/CSV and native rank logs under
`/home/cyj/combine-6162-00d682d-bs256-light-114521f36b5b/{baseline,light}/`.
The node log directories are recorded in the numeric evidence. Green saves
`combine-6162-00d682d-light-{prepared,availability,performance-summary}.json`.
Master is `.61`, domain 0; ports are 29922 plain / 29923 light.

Preparation used CrossZoneScript `bbbfd17ad4e4b0fe7295b20d51f8990f2d307400`,
entry `combine_00d682d_light_prepare.py`, task
`combine-6162-00d682d-light-prepare-20261221`, iteration 1, result
`green-9da7347268e047e893baca6ac638024f`. Sampling used the full dependency
snapshot [`429425283bf5d9a594ada7c056a597b6b0af8ba0`](https://github.com/LingquLab/CrossZoneScript/tree/429425283bf5d9a594ada7c056a597b6b0af8ba0),
entry `combine_00d682d_light_wait_profile.py`, task
`combine-6162-00d682d-light-profile-20261221`, iteration 1, result
`green-2060bb97b75c44a0abb6b1ff61eeffe0`. Both executions exited zero.
Recovery should read these saved receipts and completed summaries before
launching anything again. This is a C-only Mock Dispatch/GMM fixture;
concurrent GMM, dynamic refill, other Shapes, Shared/RMS and injected failure
paths remain outside this NPU result.

### a1c7be3 V0-V3 and fastest V1 light: PASS (2026-12-21)

The measured candidate is exactly `a1c7be3d7a24a87c08a838880aad4ff231809bf0`
on `codex/megamoe-pooled-combine`. All four plain configurations and the
fastest configuration's light Trace passed on `.61` (ranks 0–7) and `.62`
(ranks 8–15). **V1 is the measured winner: 195.052 us P50 versus V0's
214.590 us, a 9.1048% reduction / 1.10017x speedup.** The conclusions below
use only accepted attempts after the reported process conflict was addressed.

#### Builds and fixed workload

Both hosts received the same full LF snapshot at
`/home/cyj/DeepGEMM-Ascend-combine-a1c7be3d7a24-6162-variants-lf` and ran the
candidate's unified `run_combine_variants.py build`. That command builds all
four distinct Host/device pairs and records their switches and hashes.
There was no Git revision switching between variants. EP16, **BS256 per rank**
(4096 global tokens), H5120, TopK6, BF16, sixteen AIVs (eight Send / eight
Reduce), Shared=0 and RMS off were fixed throughout:

| Variant | R3 | M2 | WQE batch | Plain port |
|---|---:|---:|---:|---:|
| V0 / baseline | 0 | 0 | 32 | 29930 |
| V1 / early ReturnMap parsing | 1 | 0 | 32 | 29931 |
| V2 / row-read cache policy | 0 | 1 | 32 | 29932 |
| V3 / larger WQE batch | 0 | 0 | 64 | 29933 |

The environment remained Ascend950DT / aarch64, CANN 9.2.0 and the installed
TileXR SDK at `/home/cyj/combine32-compare/install`. Both library hashes are
`ce5567f8e3d117a7b443095f49a37917ebcc0450d4ceb094c0afed3b6619104b`;
the SDK source commit is not established by this hash. No dependencies were
installed. Corresponding artifacts match on both hosts:

| Build | Device ELF bytes / SHA256 | Native Host bytes / SHA256 |
|---|---|---|
| V0 | 125960 / `f0c9110147a3e07471e87e66468e792e5475e5622ab28674c58a83a0252031f2` | 147896 / `cd2d42136faece9cb898c0cce3a3af7cc2d67bd21b93ccf9114fbeb2a9366480` |
| V1 | 125992 / `7c9213b6f9fc135ca089b92fcdfcaab693c6135fa6669366ecb3c9f30087937d` | 147896 / `ca02b1dca89ecf2b86b9933f8d84242a75f2c02088547f658e9b3b0980bdd0b6` |
| V2 | 125960 / `819861ddb182d06f718686a90c5b7e03e65df54250768a32c71a42b29cc2fd45` | 147896 / `615e9297b022fbe6fa826865079bfc562e90fd63ee6b4d215a0cfdd49e0ae95e` |
| V3 | 125960 / `697c978f885025e2bcf95f181f556e8af516048014f9947327ba10880352a2a7` | 147896 / `571362331f8be913d6288bfc0575a402f8c841d43556cbfbb0a2d5fd022d391e` |
| V1 light | 126560 / `338227bc6a7266ec17158ee059612b057fe847f84d412224a87d1721af1e5924` | 148688 / `786069827aa77d40096f5da9c2a3a1d0cd0faeeb8dc35024ffa22976ba899193` |

Plain build directories are `.build/pooled_combine/variants/v0` through `v3`;
the winning light build is `variants/v1_light`. V0's device ELF hash matches
the historical `c9ff990` kernel, consistent with restoring that baseline.
Its Host includes the new build contract and switch logging. This observation
does not substitute for testing another historical commit.

#### Process-conflict exclusion and accepted attempts

The initial unified batch `combine-6162-a1c7be3-variants-bc89a357de99` passed
native correctness, but the user reported a process conflict. Its entire
performance comparison was excluded. The accepted replacement run is
`combine-6162-a1c7be3-clean-8862a41efb88`.

The unified CLI does not reserve devices or detect other jobs. For the
replacement, the operational wrapper waits for all sixteen devices idle
before **each variant**, then invokes the candidate's unchanged `run_phase`
with its original Shape, switches, iteration counts and profiler settings.
During each worker it queries local devices 0–7 and identifies owned NPU PIDs
by ancestry to that phase worker. Extra PIDs, unknown observations or monitor
errors invalidate the whole attempt. Only an accepted attempt contributes
samples; retries wait for idle again. Correctness or cleanup failures stop
dependent work.

Replacement V0 attempt 1 observed eight additional PIDs on each host and was
excluded despite passing native correctness. After waiting, V0 attempt 2
passed the observation gate. V1 light attempt 1 likewise observed sixteen
additional PIDs per host during its wrapper interval, which includes automatic
build and sampling; it was excluded and repeated after waiting.

| Accepted phase | Attempt | Polls on .61 / .62 | Additional PIDs | Unknown device observations |
|---|---:|---:|---:|---:|
| V0 plain | 2 | 34 / 34 | 0 | 0 |
| V1 plain | 1 | 26 / 27 | 0 | 0 |
| V2 plain | 1 | 24 / 25 | 0 | 0 |
| V3 plain | 1 | 27 / 27 | 0 | 0 |
| V1 light | 2 | 48 / 49 | 0 | 0 |

Accepted plain attempts contain 1792 device observations; accepted light has
776, totaling **2568**. Each host observed its owned processes on every local
device, all monitor threads stopped, and there were no monitor errors.
The loop waits one second between probes; actual maximum accepted poll gap
was 1.32414 seconds including query time. This is periodic evidence, not
an exclusive reservation or proof that no short job ran between samples.
The original and rejected attempts remain saved and are not pooled into the
accepted statistics.

#### Plain comparison

Each variant uses `--iterations 30 --warmup 10 --clock-align 1
--clock-align-mode each`. msprof has task-time on, ai-core off and aicpu off.
The exact entry is `pooled_combine_snapshot`; clock tasks and other Combine
entry names are excluded. The metric takes the maximum named Task Duration
over sixteen ranks in each formal epoch, then computes P50, Mean and P95.
Calibration tasks, deadline waits and Host validation are excluded, so this
is not collective wall time. P95 is nearest rank and standard deviation is
population standard deviation.

| Variant | Formal epochs | Minimum (us) | Mean (us) | P50 (us) | P95 (us) | Maximum (us) | Stddev (us) | P50 vs V0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| V0 | 20 | 213.279 | 214.7295 | 214.590 | 217.207 | 217.667 | 1.099812 | 0% |
| V1 | 20 | 193.844 | 195.41735 | 195.052 | 197.159 | 197.663 | 0.979361 | −9.1048% |
| V2 | 20 | 212.343 | 213.5392 | 213.1455 | 216.001 | 216.067 | 1.165010 | −0.6731% |
| V3 | 20 | 219.010 | 221.47975 | 221.5285 | 223.959 | 224.225 | 1.558140 | +3.2334% |

The unmodified native `summary` CLI received only the two nodes' accepted
phase reports. Independent recomputation agrees with its P50, Mean, P95,
relative P50 changes and `fastest=v1`. Blue additionally recomputed all eighty
returned epoch maxima. The original per-rank CSV remains in Green; the Blue
check does not claim to rebuild epoch maxima from all raw rank records.

V1 reduces P50 by **19.538 us**, Mean by **8.9937%** and P95 by **9.2299%**
versus V0. V2's P50 changes by −1.4445 us / −0.6731%, a small shift in this
single ordered comparison that does not establish stable benefit. V3's P50
is 6.9385 us / 3.2334% higher than V0. The measured choice for this workload
is V1, `(R3,M2,WQE)=(1,0,32)`. Combinations of the switches were not tested.
There is one accepted window per variant, rather than randomized/interleaved
A/B or a repeated stability study.

![a1c7be3 accepted V0-V3 performance](../../testing/results/combine-ep16-bs256-6162-a1c7be3-variants-performance.svg)

All warmup and formal rounds retain native snapshot verification. Each
accepted plain phase checks 480 rank-rounds and retains 320 formal rank
samples; all four total 1920 checked rank-rounds / 1280 formal rank samples.
Every rank's native build marker matches its R3, M2, WQE and trace-size
contract. Both launchers passed with zero exit codes, no cleanup errors and
no owned ranks remaining in every accepted phase.

#### Fastest V1 light Trace

Only V1 received light Trace. The unchanged unified `run ... --light v1`
command automatically builds the matching D6 Host/device pair, then runs
13 iterations with three warmups and ten formal epochs on port 29934.
Clock alignment remains `each`; msprof additionally enables ai-core and
PipeUtilization. Process observation and invalid-attempt retry remain active.

| V1 mode | Formal epochs | Minimum (us) | Mean (us) | P50 (us) | P95 (us) | Maximum (us) | Stddev (us) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Plain | 20 | 193.844 | 195.41735 | 195.052 | 197.159 | 197.663 | 0.979361 |
| Light | 10 | 196.034 | 197.6018 | 197.4255 | 199.664 | 199.664 | 1.055843 |

Blue recomputed these ten returned light epoch maxima as well. Light P50 is
**2.3735 us / 1.21685%** higher than plain. Different binaries, profiler
settings and windows contribute to this gap; it is not isolated observer
overhead. At ten samples, nearest-rank P95 equals the maximum: epoch 13,
rank 2, 199.664 us. Each accepted light node passed all eight ranks and 104
rank-rounds with no cleanup errors or owned ranks remaining.

D6 is 128 B per AIV / 2048 B per rank per epoch. All 3328 records passed
identity, event-order, role, row/token coverage and time-scale checks;
2560 formal records remain after warmup. Each Send AIV reports 192 rows,
and each Reduce AIV 32 tokens. Light has nine stage timestamps and no
per-call timers, CQ/Stop attribution or Ready-source matrix.

The largest light rank median belongs to rank 5. Its stage intervals use ten
epochs, 160 correlated AIV records for initialization and 80 per Send/Reduce
role; these are not 80 independent kernel executions:

| Rank-5 interval | Mean (us) | P50 (us) | P95 (us) |
|---|---:|---:|---:|
| Entry → initialized, all AIVs | 9.6967 | 9.5485 | 15.039 |
| Send initialized → DataDone | 126.3108 | 126.098 | 129.375 |
| DataDone → NotifyDone | 15.0583 | 15.2525 | 18.545 |
| Send NotifyDone → exit | 37.6182 | 37.634 | 40.952 |
| Reduce initialized → first reduce | 152.3687 | 152.433 | 153.303 |
| First reduce → ReduceDone | 26.6091 | 26.539 | 27.287 |
| ReduceDone → exit | 10.0528 | 10.2105 | 12.091 |

R3's early map preparation runs inside the gate interval before the first
prefetch timestamp. Reduce active includes prefetch and later scheduling,
not just vector computation. Rank-5 vector pipeline time averages 8.7043 us;
MTE2 is 31.152 us, MTE3 36.2762 us and scalar 181.5623 us. Pipeline activity
and worker intervals overlap and must not be added as exclusive costs.
Only V1 light was measured, so this is not a V0/V1 stage ablation or an
isolated explanation of the full R3 speedup.

The representative rank-5 epoch is 11, official task duration 195.706 us.
Its figure uses the earliest rank-local AIV entry as origin, separately from
msprof task start. Median AIV-span / official-duration ratios per rank range
from 0.993658 to 0.994296, consistent with 1000 ticks/us.

![a1c7be3 V1 representative light stages](../../testing/results/combine-ep16-bs256-6162-a1c7be3-variants-v1-light-stages.svg)

#### Clock evidence and scope

Each accepted plain phase validates twenty calibrations per card, epochs
11–30, totaling 320 models; the four phases total 1280. Accepted V1 light
validates ten per card, epochs 4–13, totaling 160. All ten merged light
entry results match native `COMBINE_START` exactly. Maximum calibration
halfwidths are 3.104 / 3.105 / 3.109 / 2.845 us for V0–V3 and 3.093 us for
V1 light. Maximum model-reported release skew is 0.001 us in all phases.
Light entry skew has median 0.090 us, mean 0.1006 us and P95 / maximum
0.162 us. These model-corrected estimates are not independent physical
sub-microsecond synchronization accuracy.

The results cover this C-only Mock Dispatch/GMM fixture, Shape and resource
configuration. Concurrent GMM, dynamic refill, other Shapes, Shared/RMS and
injected failure paths are outside this NPU result. No full Trace was run.
The independent variant switches and WQE64 configuration are tested here;
untested combinations cannot be inferred from their separate measurements.

#### Evidence, logs and replay identity

The [selected numeric evidence](../../testing/results/combine-ep16-bs256-6162-a1c7be3-variants-20261221.json)
contains exact candidate, script and result identities, artifact hashes,
accepted/discarded attempts, ninety returned epoch maxima, derived statistics,
monitor counts, clock evidence and representative light lanes. It is selected
numeric evidence reconstructed from returned summaries, not a raw CSV export.
The two figures are standalone SVGs generated from these numbers.

Each host retains native rank logs, `launch.json` and profiler CSV under
its snapshot's `.build/pooled_combine/variants/`. The evidence JSON records
all accepted run roots and exact node log directories. Wrapper receipts and
PID observations remain under `/home/cyj/combine-6162-a1c7be3-clean-8862a41efb88/`
and the corresponding `-light-attempt1` / `-light-attempt2` roots. The original
unmonitored `bc89a357de99` run remains available but excluded. The accepted
native summary inputs and output are under the replacement run's
`native-summary/` on `.61`. Master is `.61`, domain 0, ports 29930–29934.

Green saves `combine-6162-a1c7be3-variants-prepared.json`,
`combine-6162-a1c7be3-variants-clean-summary.json`,
`combine-6162-a1c7be3-excluded-runs.json` and
`combine-6162-a1c7be3-fastest-light-summary.json`. Read completed receipts
before recovery; do not repeat completed NPU work to recover output.

| Operation | CrossZoneScript pin / entry | Task / iteration | Result |
|---|---|---|---|
| Four-pair build | `90044c883b112bf0ae8de9f1c4102d0aab6221be` / `combine_a1c7be3_variants_prepare.py` | `combine-6162-a1c7be3-variants-prepare-20261221` / 1 | `green-75752c15a79c47eab03645d826f905f3` |
| Accepted plain retest | `20891cb197383e719de2d045f9a0caccc35c147c` / `combine_a1c7be3_variants_clean.py` | `combine-6162-a1c7be3-variants-clean-profile-20261221` / 1 | `green-7fca85d863ff431e99652bc31e0f4ac2` |
| Fastest light | `e1133cb3de1d4b5491eaf2eeb1518604ada37772` / `combine_a1c7be3_fastest_light.py` | `combine-6162-a1c7be3-v1-light-20261221` / 1 | `green-6566532b5f544a089ff728c5e70cc783` |

All three operations exited zero. The complete operational package is pinned
at [`e1133cb3de1d4b5491eaf2eeb1518604ada37772`](https://github.com/LingquLab/CrossZoneScript/tree/e1133cb3de1d4b5491eaf2eeb1518604ada37772).
Before dispatch, exact-archive Blue CPU protocol and distributed checks passed
for all four switch sets; the candidate's variant unit tests and operational
fixture checks covered switch isolation, sample filtering, epoch-max-first
summary, changing clock models, malformed light records and foreign-PID
invalidation/retry. Those checks establish controller behavior; the hardware
receipts above establish the measured candidate's bounded device result.

### a5b9d33 F1-S6-B4 and fastest V7 light: PASS (2026-12-21)

准确候选为 `a5b9d33a4d068cff40920be199aa730ca5fa0210`，分支
`codex/megamoe-pooled-combine`。两端统一构建 v1/v4/v5/v6/v7，五组普通版及
最快 V7 的 D6 均通过。所有接受尝试均为第 1 次，无作废尝试；两个节点正常退出，
各组全部 16 rank 正确性通过、无清理错误、无本任务残留进程。

#### 环境、配置与构建

沿用 `7.248.102.61` / `7.248.102.62`，每端八张 Ascend950DT、Linux aarch64、
CANN `/usr/local/Ascend/cann-9.2.0`。TileXR 安装根仍为
`/home/cyj/combine32-compare/install`，`lib64/libtile-comm.so` SHA256 为
`ce5567f8e3d117a7b443095f49a37917ebcc0450d4ceb094c0afed3b6619104b`，与上一轮相同。
未安装依赖；未记录该安装包的源码提交，不能据此称为当前 TileXR main。
两端部署准确提交的 LF 源码快照：
`/home/cyj/DeepGEMM-Ascend-combine-a5b9d33a4d06-6162-variants-lf`。

固定 EP16、每 rank BS256（全局 4096 token）、H5120、TopK6、BF16、16 AIV
（8 Send + 8 Reduce）、WQE32、Shared=0、RMS 关闭、domain 0、master `.61`。
每个正式 epoch 校准并定时放行：`--clock-align 1 --clock-align-mode each`。
所有组的 `(R3,M2,WQE)=(1,0,32)`，独立新开关如下：

| 版本 | F1 | S6 | B4 | 普通版端口 |
|---|---:|---:|---:|---:|
| V1 基线 | 0 | 0 | 0 | 29931 |
| V4 | 1 | 0 | 0 | 29934 |
| V5 | 0 | 1 | 0 | 29935 |
| V6 | 0 | 0 | 1 | 29936 |
| V7 | 1 | 1 | 1 | 29937 |

两端分别执行候选原生 `run_combine_variants.py build`，产物目录为
`.build/pooled_combine/variants/v1`、`v4`、`v5`、`v6`、`v7`。
对应 Host/device 哈希在两端一致，manifest 和各 rank 的 `COMBINE_BUILD`
均核对全部六项配置。V1/V4/V5 的 `combine.o` 各 125992 B，V6/V7 各
130272 B；普通 Host 各 147896 B。V7 D6 自动构建到 `v7_light`，
设备 134952 B、Host 148688 B，端口 29945。全部 SHA256 见
[数值证据](../../testing/results/combine-ep16-bs256-6162-a5b9d33-variants-20261221.json)。
这些 V1 产物属于新提交，不复用或冒认为历史 `a1c7be3` 二进制。

#### 资源观测与正确性

普通版 run 为 `combine-6162-a5b9d33-clean-780c721c5de4`。
每组开始前重新等待两端设备 0–7 全部 idle，随后并发启动两端。
操作层逐组调用候选未修改的 `run_phase`，参数、二进制和 msprof 配置与原生
`run` 相同；这样可在每组间实施空闲检查及受干扰重试。原生 `summary` CLI
在 `.61` 汇总接受的两端各组报告，基线显式体现在输出 `baseline=v1`，
其最快版本和统计量与独立复算一致。D6 使用原生 `run ... --light v7`，
绑定这次已完成普通版 run 的最快结果，自动重编后采集。

运行期间用只读 `npu-smi proc-mem` 周期采样每张设备，以本组 worker 的父子
进程关系识别归属；额外 PID 或未知状态会使整个尝试的性能数据作废，且不终止
其他任务。本轮无此情况，五组普通版和 D6 均在第 1 次被接受。

| 组 | 两端轮询数 | 设备观测总数 | 最大实际轮询间隔（秒） |
|---|---|---:|---:|
| V1 | 38 / 38 | 608 | 1.310897 |
| V4 | 27 / 27 | 432 | 1.232369 |
| V5 | 26 / 27 | 424 | 1.269199 |
| V6 | 27 / 26 | 424 | 1.239814 |
| V7 | 26 / 26 | 416 | 1.246561 |
| V7 D6 | 37 / 37 | 592 | 1.232386 |

普通版共 2304、D6 共 592、合计 **2896 次设备观测**。额外 PID 数、未知观测数
及监控错误均为 0，每组两端均观测到设备 0–7 的本任务进程。监控线程已结束。
这是周期观测，不能证明采样间隙绝无竞争，也不是独占设备预留。

普通版每组校验含预热的 480 rank-round，五组合计 2400；D6 校验 208，
总计 **2608 rank-round**。校验包括原生逐轮 PASS、最终 PASS、Return/poison、
Y/guard 和协议完成/退休状态。正式普通样本每组 320 个 rank task，共 1600；
D6 正式 160 个 rank task。两端都通过才记 EP16 PASS。

#### 普通版性能

普通版使用 `iterations=30,warmup=10`，每卡保留 20 个精确同名
`pooled_combine_snapshot` 的 msprof `Task Duration(us)`。
仅按各 rank 本地 task 起始顺序匹配 epoch，先取同一轮 16 rank 最大值，再计算
P50、Mean 和 nearest-rank P95；标准差为总体标准差。校准/放行 task 及其等待
不在样本中，该指标不是统一物理时钟上的 collective wall time。

| 版本 | P50（us） | Mean（us） | P95（us） | Max（us） | 标准差（us） | P50 相对 V1 |
|---|---:|---:|---:|---:|---:|---:|
| V1 | 195.2885 | 195.25725 | 197.262 | 197.750 | 1.13566 | 0% |
| V4 / F1 | 190.8685 | 190.967 | 192.719 | 193.078 | 0.94536 | −2.2633% |
| V5 / S6 | 194.690 | 194.7073 | 195.843 | 196.137 | 0.82916 | −0.3065% |
| V6 / B4 | 197.155 | 196.96355 | 198.083 | 198.847 | 0.82821 | +0.9558% |
| **V7 / 三项组合** | **189.243** | **189.3484** | **190.655** | **191.053** | **0.79549** | **−3.0957%** |

本轮最快为 **V7**，P50 比 V1 少 **6.0455 us**，约 **1.03195×** 加速；
Mean 低 **3.0262%**、P95 低 **3.3494%**。F1 单项的 P50 少 4.4200 us，
S6 单项少 0.5985 us，B4 单项多 1.8665 us。V7 比 F1 单项再少 1.6255 us。
每组只有一个顺序窗口，未交错、随机化或独立重复；S6 的小变化不建立稳定收益。
B4 单项较慢不代表含 B4 的组合必然较慢，组合效果也不能按单项相加归因。
未进行另三种两项组合或其他 shape / AIV / WQE 配置的 NPU 性能测量。

![a5b9d33 V1 and F1 S6 B4 performance](../../testing/results/combine-ep16-bs256-6162-a5b9d33-variants-performance.svg)

#### 最快 V7 的 D6

`iterations=13,warmup=3`，正式 10 个逐轮最大值：
P50 **191.1775 us**、Mean **191.3341 us**、P95 / Max **192.679 us**、
Min **190.416 us**、标准差 **0.69545 us**。10 次样本的 nearest-rank P95 等于
最大值。比普通 V7 的 P50 多 **1.9345 us / 1.0222%**；Mean 多 1.0487%、
P95 多 1.0616%。两组使用不同二进制、采集窗口和 profiler 设置，差值不是独立
测得的观察开销：普通版 `--ai-core=off`，D6 启用 PipeUtilization。

全部 3328 条轻量 AIV 记录（13 × 16 rank × 16 AIV）通过，正式保留 2560 条。
每条 128 B，每 rank/epoch 2048 B。每个 Send AIV 覆盖 192 行，Reduce AIV
覆盖 32 token。没有逐调用 Stop/CQ 计时或 Ready 来源矩阵。

下表为 rank 11（最大 rank 中位数）的十轮阶段汇总，初始化含 160 条记录，
其余各角色区间各 80 条，单位 us：

| 区间 | Mean | P50 | P95 |
|---|---:|---:|---:|
| Entry → Initialized | 9.68522 | 9.5180 | 14.658 |
| Send Initialized → DataDone | 128.06985 | 127.9335 | 131.029 |
| Send DataDone → NotifyDone | 14.27238 | 14.2070 | 16.996 |
| Send NotifyDone → Exit | 31.66024 | 31.8135 | 33.653 |
| Reduce Initialized → FirstReduce | 151.81405 | 151.8025 | 153.423 |
| Reduce FirstReduce → ReduceDone | 26.64236 | 26.6240 | 27.299 |
| Reduce ReduceDone → Exit | 5.03360 | 5.1210 | 6.127 |

R3 映射解析位于 gate 区间，FirstReduce 打点仍在第一次数据预取之前；活动区间
含预取及调度，不能直接当纯 vector 时间。rank 11 的 vector 平均 8.6925 us、
MTE2 30.7558 us、MTE3 33.5800 us、scalar 177.8342 us，官方 task 平均
190.2399 us。这些 pipeline 活动与 worker 区间重叠，不能作为独占成本相加。
只测了 V7 D6，不能将阶段与历史 V1 的差值当成本轮受控消融。

代表轮次为 rank 11 / epoch 8，官方 task duration **190.670 us**，图中使用
该 rank 最早 AIV Entry 为零点，独立于 msprof task start。
各 rank 的 AIV span / 官方耗时中位比为 0.993394–0.994162，符合 1000 tick/us。

![a5b9d33 V7 representative light stages](../../testing/results/combine-ep16-bs256-6162-a5b9d33-variants-v7-light-stages.svg)

#### 时钟证据与可复核材料

每个普通组正式 epoch 11–30、每卡 20 个模型，共 320 个；五组共 1600。
V7 D6 正式 epoch 4–13、每卡 10 个模型，共 160 个，并逐轮核对全部十条
原生 `COMBINE_START`。普通组校准半宽最大值依次为
3.206 / 3.098 / 3.100 / 3.109 / 3.109 us，D6 为 3.092 us。
模型 release skew 最大值均为 0.001 us，D6 entry skew 中位 0.0995 us、
最大 0.110 us。这些估计包含模型误差、提交后打点及轮询影响，没有独立测量
物理时钟精度，不能宣称物理亚微秒同步保证。

[选取的数值证据](../../testing/results/combine-ep16-bs256-6162-a5b9d33-variants-20261221.json)
记录准确候选、三次 RESULT 身份、开关、哈希、日志路径、监控及 110 个返回的
逐轮最大值。蓝区复算这些最大值的全部统计，与原生汇总一致；原始 per-rank CSV
由绿区控制器校验，未导出到蓝区。两张独立 SVG 由这些数值生成。

普通版各组 rank 日志、`launch.json`、CSV 和 node JSON 留在源码快照的
`.build/pooled_combine/variants/clean-<run>-<variant>-a1-node<n>/`；D6 原生目录为
`node0-1hofzjkl` / `node1-l9zlip3o`。JSON 保存全部精确目录。
外层回执及 PID 观测分别位于 `/home/cyj/<run>/<variant>-attempt1-node<n>/`
与 `/home/cyj/<run>-light-attempt1/light-node<n>/`，`<run>` 为上述普通版 run。
`.61` 的 `/home/cyj/<run>/native-summary/` 保存原生汇总输入和输出。

绿区保存 `combine-6162-a5b9d33-variants-prepared.json`、
`combine-6162-a5b9d33-variants-clean-summary.json` 和
`combine-6162-a5b9d33-fastest-light-summary.json`。所有实机任务已经结束；
恢复时读取完成回执，不为取回报告重复启动 NPU。

| 操作 | Task / iteration | RESULT event |
|---|---|---|
| 五组构建 | `combine-6162-a5b9d33-variants-prepare-20261221` / 1 | `green-7ee27884f79c4f04b912fc243b680f77` |
| 普通版采集 | `combine-6162-a5b9d33-variants-clean-profile-20261221` / 1 | `green-a4d7e60974af450a83e38c6b265fdab5` |
| V7 D6 | `combine-6162-a5b9d33-v7-light-20261221` / 1 | `green-a31b8e18cf00474d9c7f1272040f4b2e` |

三次 EXEC 均 exit 0、Direct PASS，无 AI review。完整操作包固定在
[CrossZoneScript `0d0246f72e21fac0d5c6d0e5b7e2066dff60a380`](https://github.com/LingquLab/CrossZoneScript/tree/0d0246f72e21fac0d5c6d0e5b7e2066dff60a380)，
依次入口为 `combine_a5b9d33_variants_prepare.py`、
`combine_a5b9d33_variants_clean.py`、`combine_a5b9d33_fastest_light.py`。
派发前四项候选 Python 测试通过，操作脚本及两端所有候选生成程序、嵌套 worker
均通过语法及配置/动态端口核查。此前开发阶段的 CPU/sanitizer 结果见页首，
这次目标编译和性能结论归属本节准确候选及硬件回执。

### 378ec1b V4-V8-V9-V7 F1 combinations: PASS (2026-12-21)

准确候选为 `378ec1bc55bc253fca10970147e1fc6cdd053d17`，分支
`codex/megamoe-pooled-combine`。本提交新增 V8/V9 的测试配置及端口范围校验，
内核实现沿用 `a5b9d33`。最终测试机器为 `.61/.62`，仅构建并测量
V4/V8/V9/V7 普通版，四组全部通过。每组在实际性能任务 iteration 2 内的
第 1 次采集被接受，无受干扰性能尝试、清理错误或本任务残留。

#### 配置、环境与构建

固定 EP16、每 rank BS256（全局 4096 token）、H5120、TopK6、BF16、16 AIV
（8 Send + 8 Reduce）、Shared=0、RMS 关闭、R3=1、M2=0、WQE32，
`--clock-align 1 --clock-align-mode each`。master 为 `7.248.102.61`，domain 0。

| 版本 | F1 | S6 | B4 | 端口 |
|---|---:|---:|---:|---:|
| V4，新基线 | 1 | 0 | 0 | 29934 |
| V8 | 1 | 1 | 0 | 29938 |
| V9 | 1 | 0 | 1 | 29939 |
| V7 | 1 | 1 | 1 | 29937 |

两端均为 Linux aarch64、Ascend950DT，CANN 为 `/usr/local/Ascend/cann-9.2.0`，
TileXR 为 `/home/cyj/combine32-compare/install`。库 `lib64/libtile-comm.so`
SHA256 仍为 `ce5567f8e3d117a7b443095f49a37917ebcc0450d4ceb094c0afed3b6619104b`。
未安装依赖，未记录 SDK 源码 commit。准确 LF 快照部署到两端：
`/home/cyj/DeepGEMM-Ascend-combine-378ec1bc55bc-6162-f1-combinations-lf`。

原生 `build --variants v4 v8 v9 v7` 仅生成这四套产物，全部六个编译开关在
manifest 及 `COMBINE_BUILD` 中核对，对应 Host/device 哈希在两端一致。
`combine.o` 的 V4/V8/V9/V7 大小分别为 125992 / 130088 / 130272 / 130272 B，
Host 均为 147896 B。完整 SHA256、目录及开关见
[选取的数值证据](../../testing/results/combine-ep16-bs256-6162-378ec1b-f1-combinations-20261221.json)。

#### 空闲门禁与进程观测

构建核查时两端均 busy。性能入口每组前等待两端设备 0–7 全部 idle，才并发
调用原生未修改的 `run_phase`。busy 时在有界请求内继续等待，indeterminate
不启动；运行期间周期查询 `npu-smi proc-mem`，以 worker 祖先关系辨别归属。
额外 PID 或未知观测会使该尝试的性能作废；本轮未触发此情况。

| 组 | `.61/.62` 轮询数 | 设备观测总数 | 最大实际轮询间隔（秒） |
|---|---|---:|---:|
| V4 | 38 / 38 | 608 | 1.327484 |
| V8 | 25 / 25 | 400 | 1.238043 |
| V9 | 27 / 26 | 424 | 1.281902 |
| V7 | 28 / 26 | 432 | 1.581083 |

合计 **1864 次设备观测**，额外 PID、未知观测和监控错误均为 0，两端每组均
观测到设备 0–7 的本任务进程。监控线程均已结束。周期观测不代表独占资源，
无法排除采样间隙的竞争。

全部 16 rank 的逐轮及最终 PASS 通过，每组含预热的 480 rank-round，合计
**1920 rank-round**。正式每组 320 个 rank task，共 **1280 个**；两端均
正常退出、无清理错误、无本任务残留。Return/poison、Y/guard 及协议完成和
退休状态由原生 Runner 每轮校验。

#### 普通版结果与组合差异

每组 `iterations=30,warmup=10`，精确筛选 `pooled_combine_snapshot` 的
msprof `Task Duration(us)`，先取同一正式 epoch 的 16 rank 最大值，再汇总
20 轮的 P50、Mean 和 nearest-rank P95；标准差为总体标准差。时钟采样、放行
算子及校准等待不在该指标中，它不是跨卡同步 collective 的物理 wall time。

| 版本 | P50（us） | Mean（us） | P95（us） | Max（us） | 标准差（us） | P50 相对 V4 |
|---|---:|---:|---:|---:|---:|---:|
| V4 / F1 | 190.6035 | 190.81905 | 191.998 | 192.992 | 0.75571 | 0% |
| V8 / F1+S6 | 189.557 | 189.40505 | 190.440 | 190.696 | 0.73112 | −0.5490% |
| V9 / F1+B4 | 191.923 | 192.1712 | 194.273 | 194.470 | 1.11507 | +0.6923% |
| **V7 / 三项组合** | **188.9135** | **188.95715** | **190.051** | **190.128** | **0.62812** | **−0.8867%** |

原生 `summary ... --baseline v4` 与蓝区对返回的 80 个逐轮最大值复算一致。
V7 的 P50 比 V4 少 **1.6900 us**，Mean 低 **0.9757%**，P95 低 **1.0141%**。
组合对照如下，正值为耗时增加；每行百分比以该行起始版本为分母：

| 加入的开关 / 比较 | P50 差值（us） | P50 变化 | Mean 变化 | P95 变化 |
|---|---:|---:|---:|---:|
| S6 加到 F1：V4 → V8 | −1.0465 | −0.5490% | −0.7410% | −0.8115% |
| B4 加到 F1：V4 → V9 | +1.3195 | +0.6923% | +0.7086% | +1.1849% |
| S6 加到 F1+B4：V9 → V7 | −3.0095 | −1.5681% | −1.6725% | −2.1732% |
| B4 加到 F1+S6：V8 → V7 | −0.6435 | −0.3395% | −0.2365% | −0.2043% |

本轮 V7 仍最快，但比 V8 仅低 **0.34%**。在 F1 基础上，S6 对应小幅下降，
B4 对应上升；B4 在已有 F1+S6 时则对应小幅下降。各开关的组合差异不能按
单项结果简单相加，也不足以孤立归因于某个硬件机制。每组仅一个顺序窗口，
未交错、随机化或独立重复；这些小幅差异尚不建立稳定收益。本轮不补测 Trace，
也不把历史 V1/V5/V6 的数值混入 V4 基线的百分比。

![378ec1b F1 combination performance](../../testing/results/combine-ep16-bs256-6162-378ec1b-f1-combinations-performance.svg)

每组正式 epoch 11–30、每卡 20 个校准模型，共 320 个，四组合计 1280。
V4/V8/V9/V7 的校准半宽最大值分别为 3.112 / 3.105 / 2.852 / 3.099 us，
模型 release skew 最大值均为 0.001 us。模型估计包含校准误差和提交/轮询影响，
没有独立测量物理时钟精度，不能宣称物理亚微秒同步保证。

#### 回执、取消记录及日志

普通版有效 run 为 `combine-6162-f1_combinations-clean-3657768284df`。
最初性能任务 iteration 1 因机器选择变更被取消。随后只读退出核查显示旧 run
`combine-6162-f1_combinations-clean-646c691633ee` 处于 PRELAUNCH，
`npu_launched=false`、无完成组，且两端无匹配原生进程或阶段 worker。
因此该取消请求没有性能样本；它与 iteration 2 内四组均接受 attempt 1 是不同层级。
最终仍按用户指示在 `.61/.62` 测试，没有在 `.57/.58` 部署或启动任务。

| 操作 | Task / iteration | RESULT event |
|---|---|---|
| 四组构建 | `combine-6162-378ec1b-f1-combinations-prepare-20261221` / 1 | `green-4507ff4ddaf14f15827bc4e46e0eb725` |
| 取消的性能请求 | `combine-6162-378ec1b-f1-combinations-profile-20261221` / 1 | `green-49980d11d853450da4fcc4d8900d762b` |
| 只读退出核查 | `combine-6162-378ec1b-f1-stop-check-20261221` / 1 | `green-d5eea076fd4a4e288cf16bc7c6ae6222` |
| 接受的性能请求 | `combine-6162-378ec1b-f1-combinations-profile-20261221` / 2 | `green-0efc5b8abe684ecc972eff46b9291a68` |

构建及接受的采集固定操作包
[`a07149c50d0a9a3574f509f155f86899531d55be`](https://github.com/LingquLab/CrossZoneScript/tree/a07149c50d0a9a3574f509f155f86899531d55be)，
入口分别为 `combine_f1_combinations_variants_prepare.py`、
`combine_f1_combinations_variants_clean.py`；退出核查使用
[`7059e2f10adf57f2cbaa940e8bb106434fa249b1`](https://github.com/LingquLab/CrossZoneScript/tree/7059e2f10adf57f2cbaa940e8bb106434fa249b1)
的 `combine_6162_f1_stop_status.py`。三个完成操作均 exit 0、Direct PASS，
无 AI review；取消回执为 CANCELLED / exit 1。

原生 rank 日志、`launch.json`、CSV 与 node JSON 在快照的
`.build/pooled_combine/variants/clean-<run>-<variant>-a1-node<n>/` 下。
外层回执与进程观测在 `/home/cyj/<run>/<variant>-attempt1-node<n>/`，
`.61` 的 `/home/cyj/<run>/native-summary/` 保存原生汇总输入和输出。
[JSON 数值证据](../../testing/results/combine-ep16-bs256-6162-378ec1b-f1-combinations-20261221.json)
保存精确路径、哈希、80 个返回的最大值、组合差值及进程观测。它由返回汇总中
选取的数值重建，不是原始 CSV 导出；原始 per-rank CSV 在绿区经控制器核验。

绿区保存 `combine-6162-f1_combinations-variants-prepared.json`、
`combine-6162-f1_combinations-variants-clean-summary.json` 和
`combine-6162-f1-combinations-stop-status.json`。实机任务均已结束，恢复时读取
保存回执，不为取回输出重复 NPU 工作。派发前六项 Python 测试、两端四组
30/10/each dry-run，以及生成的远端程序、嵌套 worker、busy→idle 等待及
indeterminate 拒绝检查均通过。内核代码未随测试配置变更，未重复 CPU/sanitizer
全套回归；本节目标编译及硬件回执属于准确提交 `378ec1b`。

### b45a6f4 consolidated V8 plain PASS (2026-12-21)

准确提交 `b45a6f449275117e88976319e0145ec86e6a300c` 在 POD3 `.61/.62`
完成部署、两端重编及空闲后的普通版性能验证。固定 R3 + F1 + S6、WQE32，
EP16、BS256/rank、H5120、TopK6、BF16、16 AIV（8 Send + 8 Reduce）、
Shared=0、RMS 关闭；默认调优值均为 0，有效 Reduce 片宽 5120。
本轮只构建和测量 plain，未补测 light/full。

#### 性能、校验和监控

使用候选原生 `run_combine_profile.py`，`iterations=30,warmup=10`，
`--clock-align 1 --clock-align-mode each`。msprof 使用 task-time，关闭 AI Core
和 AICPU 采集，精确筛选 `pooled_combine_snapshot`；同一正式 epoch 先取
16 rank 的最大 `Task Duration(us)`，再汇总 20 轮。P95 使用 nearest rank，
标准差为总体标准差。

| P50（us） | Mean（us） | P95（us） | Min（us） | Max（us） | 标准差（us） |
|---:|---:|---:|---:|---:|---:|
| **189.2425** | **189.3624** | **190.743** | 187.580 | 191.231 | 0.98027 |

蓝区复算返回的 20 个逐轮最大值，与候选原生 summary CLI 一致。320 个正式
rank task 进入统计；含预热的 **480 rank-round** 校验通过。两端各 8 rank
均正常退出，无清理错误或本任务残留。该指标排除时钟采样/放行算子、校准等待、
Host 校验及会合，不是跨卡同步 collective 的物理 wall time。

候选内置 `combine_occupancy` 在两端启动前各查询一次，均为八卡 idle；运行中
每端 39 次轮询、312 次设备观测，合计 **624 次**。额外 PID、未知状态和监控
错误均为 0，两端均观测到设备 0–7 的本任务进程。最大实际轮询间隔分别为
1.289585 / 1.430770 秒。周期观测不能代替独占，无法排除采样间隙的竞争。

正式 epoch 11–30 每 rank 校准 20 次，共 320 个模型。时钟误差半宽最大
3.110 us，P95 2.823 us；模型 release skew 最大 0.001 us。这些估计包含
校准误差和提交/轮询影响，没有独立测量物理同步精度；plain 不提供入口偏差
或核内阶段归因。

![b45a6f4 consolidated V8 plain performance](../../testing/results/combine-ep16-bs256-6162-b45a6f4-plain-performance.svg)

与上一轮 `378ec1b` V8 的历史参考如下，正值表示耗时增加：

| 指标 | 历史 V8（us） | 本轮（us） | 差值（us） | 变化 |
|---|---:|---:|---:|---:|
| P50 | 189.557 | 189.2425 | −0.3145 | −0.1659% |
| Mean | 189.40505 | 189.3624 | −0.04265 | −0.0225% |
| P95 | 190.440 | 190.743 | +0.303 | +0.1591% |

本次性能仍在约 189 us 的水平。两版二进制不同、测量窗口分离，未重测旧版，
因此差值仅作历史参考，不构成受控 A/B 或严格的无回退证明。

#### 构建和来源

两端为 aarch64 / Ascend950DT，CANN `/usr/local/Ascend/cann-9.2.0`，
沿用 `/home/cyj/combine32-compare/install` 的 TileXR，未安装依赖。
库 SHA256 为 `ce5567f8e3d117a7b443095f49a37917ebcc0450d4ceb094c0afed3b6619104b`；
未记录该安装包的源码提交。归档为 LF。两端 plain 清单及产物哈希一致：

| 产物 | 字节 | SHA256 |
|---|---:|---|
| `combine.o` | 130088 | `61de53f1b401e71b3d512718527c136823e8898840eb9f4f0fe6ff436a4c02b9` |
| `combine_distributed_host` | 147992 | `4b323620f890725d4038e98e5918e1e9c986ddb3cabbabcca88e18f451ebdfb5` |

构建和采集的准确源码均为 `b45a6f4`。蓝区从该提交的独立归档执行
`run_combine.sh cpu`、`run_combine_distributed.sh cpu`，以及 7 项 profile
测试，结果通过；操作层的生成程序语法、清单/占用拒绝、WQE 契约和原生汇总
替身检查也通过。替身数据不参与硬件性能统计。

#### 启动前阻塞、回执及日志

首次性能 EXEC iteration 1 的 run `combine-6162-b45a6f4-plain-1ed7f350254b`
在 PRELAUNCH 阶段返回 `BLOCKED / OCCUPANCY_INDETERMINATE`，没有启动 NPU
或产生性能样本。两端最初忙；后续 `.61` 空闲，而 `.62` 的一次查询失败或格式
无法识别，八张卡均为 unknown。只读诊断随后由原有检查器和候选原生探针均确认
16 卡 idle。具体查询异常原因未独立查明，没有放宽 unknown 拒绝规则。
使用相同采集脚本重发 iteration 2，重新检查空闲后，实际测量 attempt 1 接受。

| 操作 | Task 后缀 / iteration | RESULT event |
|---|---|---|
| 两端构建 | `plain-prepare-20261221` / 1 | `green-6a1a1ab990b94de6ae9f0d7ab52e5716` |
| 启动前阻塞 | `plain-profile-20261221` / 1 | `green-384716c5babd40b8be0cdc4634325688` |
| 只读占用诊断 | `occupancy-diagnostic-20261221` / 1 | `green-36c3921e0e2a40c08aa4bf169780b91a` |
| 接受的性能请求 | `plain-profile-20261221` / 2 | `green-f6284ff798bd48f7bd90974b668892f7` |

Task 共同前缀为 `combine-6162-b45a6f4-`。构建固定操作包
[`bb59ef040248fc490bc71c6e2f69dacf32e58718`](https://github.com/LingquLab/CrossZoneScript/tree/bb59ef040248fc490bc71c6e2f69dacf32e58718)
的 `combine_b45a6f4_prepare.py`；两次性能请求均使用
[`fb1c3a30ce2ea1b4cc21f877f947afb8771ecded`](https://github.com/LingquLab/CrossZoneScript/tree/fb1c3a30ce2ea1b4cc21f877f947afb8771ecded)
的 `combine_b45a6f4_profile.py`。只读诊断固定
[`21c64c6b3f38f96d584ac78ab0b274b5bfa3d807`](https://github.com/LingquLab/CrossZoneScript/tree/21c64c6b3f38f96d584ac78ab0b274b5bfa3d807)
的 `combine_b45a6f4_occupancy_diagnostic.py`。完成操作为 Direct EXEC，未经过
AI review；构建、诊断及接受的性能请求均 exit 0。

有效 run 为 `combine-6162-b45a6f4-plain-220ad612d19b`；master `.61`、端口
29930、domain 0。快照为 `/home/cyj/DeepGEMM-Ascend-combine-b45a6f449275-6162-profile-lf`。
产物在 `.build/pooled_combine_profile/plain/`；两端原生 run 目录分别为
`.build/pooled_combine_profile/node0-vtymcx94/` 和 `node1-m_h0ldli/`。
各自保存 node JSON、plain 下的 `occupancy.json`、rank 日志和 msprof CSV；
`.61` 的 `/home/cyj/<run>/native-summary/` 保存汇总输入及输出。

[JSON 数值证据](../../testing/results/combine-ep16-bs256-6162-b45a6f4-plain-20261221.json)
保存 20 个返回最大值、复算结果、精确路径、哈希、占用结论和历史差值。它由
跨区返回汇总选取重建，不是原始 per-rank CSV 导出。绿区保存
`combine-6162-b45a6f4-profile-prepared.json`、`combine-6162-b45a6f4-plain-summary.json`
及 `combine-6162-b45a6f4-occupancy-diagnostic.json`。任务已结束，恢复时读取
完成回执，不重复 NPU 工作。

### EP32 / BS1024 / TopK6 / 6 local experts (8+8) plain & D7: PASS (2026-12-22)

在 `codex/megamoe-pooled-combine`（基于 `1827f4935b97df298afcaa0df541cbb6e7c0aab2`）完成 32P、BS1024、单卡多专家（`--local-experts`）及 D7 64-peer/64-batch 扩展后，离线 CPU 与 ASan/UBSan 回归全过，并在 4 机 32 张 Ascend950DT（CANN `9.2.2`，TileXR SDK `tilexr-sdk-2018be38c187`）上完成 8+8 核数配置实测。

- 负载：EP32（`nnodes=4`）、单卡 6 专家（`num_experts=192`，48 routed blocks/rank）、BS1024/rank、TopK6、H5120、BF16、16 AIV（8 Send + 8 Reduce）、逐轮时钟对齐。全部 32 rank 正确性校验通过，占用监控无外部干扰。
- **`plain`（10 预热 / 20 正式）**：逐轮 32 rank 最大耗时 P50 **832.4785 us**、Mean **832.5182 us**、P95 **834.935 us**、Max **836.480 us**、Stddev **1.439 us**；`first_us` 1026.432 us，`setup_host_us` 632.417 us，`setup_device_us` 58.408 us。
- **`d7`（3 预热 / 10 正式）**：逐轮 32 rank 最大耗时 P50 **857.557 us**、Mean **857.9376 us**、P95/Max **861.407 us**、Stddev **1.251 us**；`send.init` P50 6.592 us（`send.peers` 1.960 us），`send.data` P50 **668.700 us**，`send.gather` P50 12.497 us，`send.notify` P50 24.922 us，`reduce.ready_to_done` P50 **114.996 us**（`active_per_token` 0.875 us）。Rank 0 `PipeUtilization` 中位数：`aiv_scalar_ratio` 94.7%、`aiv_mte2_ratio` 10.4%、`aiv_mte3_ratio` 7.7%、`aiv_vec_ratio` 4.1%。
- 完整报告与数值证据见 [EP32 BS1024 E6 报告](../../testing/results/combine-ep32-bs1024-e6-20261222/ep32-bs1024-e6-report.md) 与 [选定数值证据](../../testing/results/combine-ep32-bs1024-e6-20261222/ep32-bs1024-e6-selected-evidence.json)。

### EP32 / BS1024 / TopK6 / 6 local experts P0→P1→P2 递增消融（8+8）: PASS (2026-12-22)

同集群 4 机 32 张 Ascend950DT（CANN `9.2.2`，TileXR SDK `tilexr-sdk-2018be38c187`）上依次叠加实测 `db56339`（P0）、`9ef7396`（P0+P1）与 `7acc102`（P0+P1+P2）的 `plain`（10/20）和 `d7`（3/10），全量 32 rank 校验通过且占用监控无外部干扰：

| 阶段 | Commit | `plain` P50 (us) | 较 `a203138` | `d7` P50 (us) | `send.data` P50 | `send.gather` P50/P95 | `reduce.ready_spread` P50 | `reduce.ready_to_done` P50 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | `a203138` | 832.479 | — | 857.557 | 668.700 | 12.497 / 42.385 | 37.337 | 114.996 |
| **+P0** | `db56339` | **547.083** | **-34.28% (1.52×)** | **570.359** | **374.975** | 11.427 / 42.348 | 53.255 | 108.935 |
| +P0+P1 | `9ef7396` | 569.212 | -31.62% | 601.208 | 445.808 | 5.615 / 11.140 | 11.698 | 110.055 |
| +P0+P1+P2 | `7acc102` | 569.450 | -31.60% | 597.448 | 445.865 | 5.356 / 12.443 | 11.247 | **107.843** |

P0 贡献主要加速（`-285.40 us`）；P1 显著压缩 `send.gather`/`ready_spread`/`notify`，但 `send.data` 回退 `+70.83 us` 导致净回退 `+22.13 us`；P2 将 `reduce.ready_to_done` 进一步压至 `107.843 us`（`d7` `-3.76 us`）。详见 [P0→P1→P2 消融报告](../../testing/results/combine-ep32-bs1024-e6-p012-20261222/ep32-bs1024-e6-p012-report.md) 与 [选定数值证据](../../testing/results/combine-ep32-bs1024-e6-p012-20261222/ep32-bs1024-e6-p012-selected-evidence.json)。

### EP32 / BS1024 / TopK6 / 6 local experts Stage 1 → Stage 2 递增消融（8+8，含 PipeUtilization）: PASS (2026-12-22)

同集群 4 机 32 张 Ascend950DT（CANN `9.2.2`，TileXR SDK `tilexr-sdk-2018be38c187`）上依次叠加实测 Stage 1（`bace079`：P1-clean 修正 + Send 流水线二次解堵）与 Stage 2（`be27228`：+16 AIV 协同 Reduce）的 `plain`（10/20）和 `d7`（3/10，启用 `--ai-core=on --aic-metrics=PipeUtilization`），全量 32 rank 校验通过且占用监控无外部干扰：

| 阶段 | Commit | `plain` P50 / Min (us) | `d7` P50 (us) | `send.data` P50 | `send.db_span` P50 | `send.gather` P95 | `reduce.ready_spread` | `reduce.ready_to_done` / `all_ready_to_done` | node0 8卡 `scalar` / `mte2` / `mte3` ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Stage 1** | `bace079` | **543.458 / 518.021** | **522.918** | **363.997** | **314.004** | 15.176 | 16.787 | 109.396 / — | `0.880` / `0.168` / `0.1335` |
| Stage 2 | `be27228` | 563.475 / 544.026 | 547.890 | 364.542 | 314.210 | 15.173 | 16.260 | **56.502** / 94.458 | `0.921` / `0.172` / `0.129` |

Stage 1 彻底修复 P1 回退并刷新最佳成绩（`d7` P50 `522.918 us`，`send.data` `363.997 us`，`send.last_cqe_to_data_done` `7.962 us`）；Stage 2 将专用 Reduce 核压至 `56.502 us`（全核 `94.458 us`），但受 `S0` 将 `advance_finish()` 串行卡在 `reduced` 之后、50/50 均分导致专用 Reduce 核空等 ~38 us 以及 Send 核缺 `prepare_plans()` 冷读 GM 影响，`aiv_scalar_time` 增 `+40.25 us`，端到端反升 `+20.02 us`（`plain`）/ `+24.97 us`（`d7`）。详见 [Stage 1→Stage 2 消融报告](../../testing/results/combine-ep32-bs1024-e6-stage12-20261222/ep32-bs1024-e6-stage12-report.md) 与 [选定数值证据](../../testing/results/combine-ep32-bs1024-e6-stage12-20261222/ep32-bs1024-e6-stage12-selected-evidence.json)。

### EP32 / BS1024 / TopK6 / 6 local experts Stage 2-fix → Stage 3A → Stage 3B 实测（8+8，含 PipeUtilization）: PASS (2026-12-22)

同集群 4 机 32 张 Ascend950DT（CANN `9.2.2`，TileXR SDK `tilexr-sdk-2018be38c187`）上依次实测 Stage 2-fix（`cdc8cc8`）、Stage 3A（`36481b5 --intra-urma 0`，与 `a5388b2` 设备二进制等价）与 Stage 3B（`36481b5 --intra-urma 1`，复用同份二进制）的 `plain`（10/20）和 `d7`（3/10，启用 `--ai-core=on --aic-metrics=PipeUtilization`），全量 32 rank 校验通过且占用监控无外部干扰：

| 阶段 | Commit / 开关 | `plain` P50 / Min (us) | `d7` P50 (us) | `send.data` P50 | `send.db_span` P50 | `reduce.all_ready_to_done` / `collab` | node0 8卡 `scalar` / `mte2` / `mte3` time (us) |
|---|---|---:|---:|---:|---:|---:|---|
| **Stage 2-fix** | **`cdc8cc8`** | **508.367 / 486.944** | **485.670** | **363.194** | 314.305 | **78.167 / 58.378** | **428.30** / 87.40 / 69.62 |
| Stage 3A | `36481b5` (`--intra-urma 0`) | 509.634 / 497.278 | 513.893 | 388.637 | **250.172** | 78.377 / 58.479 | 473.51 / **76.77** / **55.51** |
| Stage 3B | `36481b5` (`--intra-urma 1`) | 543.993 / 538.316 | 548.279 | 420.162 | 265.786 | 78.291 / **56.227** | 509.72 / **56.63** / **18.02** |

Stage 2-fix（`cdc8cc8`）刷新最佳成绩（`d7` 跌破 500 us 达 `485.670 us`，较 Stage 1 降 `-37.25 us`；`plain` `508.367 us` / Min `486.944 us`，较基线累计加速 `1.64×`）；Stage 3A 将 `send.db_span` 压降 `-64.13 us` 且大幅降低 MTE 时间，但首门铃延后 `+10.97 us` 且提交期未收 CQE（`last_db_to_cqe 108.22 us`）导致 `send.data +25.44 us`；Stage 3B 验证 TileXR 支持同机 UDMA 并把 `aiv_mte3_time` 压至 `18.02 us`，但额外同机流量拥塞跨机 URMA 出口导致端到端反升 `+34.4 us`，结论保持默认 `--intra-urma 0`。详见 [Stage 2-fix→Stage 3A/3B 实测报告](../../testing/results/combine-ep32-bs1024-e6-stage23-20261222/ep32-bs1024-e6-stage23-report.md) 与 [选定数值证据](../../testing/results/combine-ep32-bs1024-e6-stage23-20261222/ep32-bs1024-e6-stage23-selected-evidence.json)。

### EP32 / BS1024 / TopK6 / 6 local experts Stage 3A-fix → Stage 4（6+2 口）实测（8+8，含 PipeUtilization）: PASS (2026-12-22)

同集群 4 机 32 张 Ascend950DT（CANN `9.2.2`，TileXR SDK `tilexr-sdk-2018be38c187`）上仅编译一次 `0f662ee`（与 `7da1de3` 设备二进制等价），保持默认 `--intra-urma 0`，依次用 `--qp-ports six`（Stage 3A-fix，纯 6 口）与 `--qp-ports auto`（Stage 4，6+2 口按 rank 轮转）实测 `plain`（10/20）和 `d7`（3/10，启用 `--ai-core=on --aic-metrics=PipeUtilization`），全量 32 rank 校验通过且占用监控无外部干扰：

| 阶段 | Commit / 开关 | `plain` P50 / Stddev (us) | `d7` P50 / Stddev (us) | `send.data` P50 | `send.db_span` P50 | `send.last_db_to_cqe` | `reduce.all_ready_to_done` / `collab` | node0 8卡 `scalar` / `mte2` / `mte3` time (us) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Stage 3A-fix | `0f662ee` (`--qp-ports six`) | 507.073 / 5.502 | 516.953 / 9.556 | 394.841 | **279.368** | 95.757 | 71.927 / 65.520 | 476.40 / 77.12 / 55.79 |
| **Stage 4（6+2 口）** | **`0f662ee` (`--qp-ports auto`)** | **413.922 / 1.068** | **442.614 / 0.961** | **329.678** | 282.429 | **26.063** | **71.893 / 67.419** | **402.15** / 77.35 / 56.15 |

Stage 4（6+2 口）相对同份二进制纯 6 口将 `plain` P50 暴降 **-93.15 us（-18.37%）** 至 **`413.922 us`**（Min `412.645 us`，Stddev `1.068 us`，较基线 `832.479 us` 累计加速 **2.01× / -50.28%**），`d7` P50 降至 **`442.614 us`**（Stddev `0.961 us`），`send.last_db_to_cqe` 骤降 `-69.69 us` 至 `26.063 us`，`reduce.all_ready_to_done` 稳定在 `71.893 us`。详见 [Stage 3A-fix→Stage 4 实测报告](../../testing/results/combine-ep32-bs1024-e6-stage4-20261222/ep32-bs1024-e6-stage4-report.md) 与 [选定数值证据](../../testing/results/combine-ep32-bs1024-e6-stage4-20261222/ep32-bs1024-e6-stage4-selected-evidence.json)。

### EP32 / BS1024 / TopK6 / 6 local experts Stage 4 `full` 与 Stage 5A（8+8）/ Stage 5B（12+4）实测（6+2 口）: PASS (2026-12-22)

同集群 4 机 32 张 Ascend950DT（CANN `9.2.2`，TileXR SDK `tilexr-sdk-2018be38c187`）上保持 `--qp-ports auto --intra-urma 0`，补测 Stage 4（`0f662ee`，8+8，WQE32）的 `full` 模式（同步修复 `tests/megamoe_pooled/combine_trace.hpp` 中协同 Reduce 下的 Host 侧 `reduce_local_count` 校验上界，设备 `combine.o` 哈希不变），并实测 Stage 5（`ee5ee94`：WQE64 + 批量 CQ commit + `tail_wait` stop 去重）的 `8+8`（`plain + d7 + full`）与 `12+4`（`plain + full`），全量 32 rank 校验通过且占用监控无外部干扰（`10+6` 已编译，按用户指令暂缓实测）：

| 阶段 | Commit / 配比 | `plain` P50 / Min (us) | `d7` P50 (us) | `full` P50 (us) | `full` `send_data` / `slot_scan` / `stop_poll` | `full` `reduce_active` (专职) | node0 8卡 `scalar` / `mte2` / `mte3` (`full`, us) |
|---|---|---:|---:|---:|---|---:|---|
| Stage 4 | `0f662ee` (8+8, WQE32) | 413.922 / 412.645 | 442.614 | 438.966 | 319.17 / 227.90 / 36.20 | 67.83 | 399.78 / 77.91 / 56.38 |
| **Stage 5A** | **`ee5ee94` (8+8, WQE64)** | **410.797 / 408.455** | **423.805** | 433.602 | 319.08 / 220.03 / 36.20 | **67.46** | 395.39 / 78.03 / 56.09 |
| Stage 5B | `ee5ee94` (12+4, WQE64) | 412.756 / 410.427 | — | **421.687** | **296.42 / 151.39** / 50.96 | 74.88 | **375.10** / 79.78 / 61.29 |

Stage 5A（8+8）刷新最优 `plain` P50 至 **`410.797 us`**（Min `408.455 us`，较基线 `832.479 us` 累计加速 **2.03× / -50.65%**），`d7` 骤降 `-18.81 us` 至 **`423.805 us`**（`send.db_span -24.01 us`，`send.last_cqe_to_data_done 8.03 → 1.16 us`，`data_doorbells 19 → 10`）；Stage 5B（12+4）将 `slot_scan` 砍掉 `-68.64 us` 并把 `send_data` 压至 6+2 口跨机线速上限 `296.42 us`，但 12 Send 核尾等增加（`stop_poll +14.75 us`）且 4 专职 Reduce 核增 `+7.43 us`，综合选型保持 `8+8` 默认。详见 [Stage 4 `full` 与 Stage 5A/5B 实测报告](../../testing/results/combine-ep32-bs1024-e6-stage5-20261222/ep32-bs1024-e6-stage5-report.md) 与 [选定数值证据](../../testing/results/combine-ep32-bs1024-e6-stage5-20261222/ep32-bs1024-e6-stage5-selected-evidence.json)。

### EP32 / BS1024 / TopK6 / 6 local experts Stage 6（`f613432` SIMT VF + URMA-first，8+8）实测: PASS，突破 400 μs (2026-12-22)

同集群 4 机 32 张 Ascend950DT（CANN `9.2.2`，TileXR SDK `tilexr-sdk-2018be38c187`）上固定 `8+8`（`--qp-ports auto --intra-urma 0`），实测 `f613432`（SIMT VF 64 线程并行构造 WQE 批 + URMA-first 与同机 MTE 重叠）的 `plain`（10/20）与 `full`（3/10，含 `PipeUtilization` 与 52 项拆解）。首次运行暴露 `tests/megamoe_pooled/combine_distributed_host.cpp` 启动 SIMT 内核未传 `ACL_RT_LAUNCH_KERNEL_ATTR_DYN_UBUF_SIZE` 导致 A5 硬件报 `ACL status 507035` / 错误码 `341`（UB 越界）；补齐该 Host 启动配置（保持 `f613432` 设备 `combine.o` 逐字节不变）后全部 32 rank 一次通过且占用监控无外部干扰：

| 阶段 | Commit / 配比 | `plain` P50 / Min / Max (us) | `full` P50 (us) | `full` `send_data` / `urma_send` / `slot_scan` | `full` `wqe_span` / `last_wqe_to_cqe` | node0 8卡 `aiv_time` / `scalar` / `vec` (us) |
|---|---|---:|---:|---|---|---|
| Stage 5A | `ee5ee94` (8+8, WQE64) | 410.797 / 408.455 / 413.209 | 433.602 | 319.08 / 100.43 / 220.03 | 264.90 / 39.22 | 429.12 / 395.39 (`0.922`) / 32.43 (`0.076`) |
| **Stage 6** | **`f613432` (8+8, SIMT VF)** | **396.844 / 394.808 / 399.682** | **405.181** | **287.45 / 28.85 / 89.87** | **130.91 / 141.13** | **399.77 / 331.48 (`0.829`) / 41.02 (`0.1025`)** |

Stage 6（`f613432`）一举打穿 400 μs 门槛：**`plain` P50 达到 `396.844 us`**（20/20 轮全部 < 400 us，较 Stage 5A 降 **-13.95 us / -3.40%**，较基线 `832.479 us` 累计加速 **2.10× / -52.33%**），`full` P50 降 **-28.42 us** 至 **`405.181 us`**；`urma_send_us` 暴降 **-71.3%**、`slot_scan_us` 暴降 **-59.2%**、`wqe_span` 腰斩（`264.90 → 130.91 us`），用 `+8.59 us` VEC 换取 `-63.91 us` Scalar，8 个 Send 核在 `151.70 us` 即发完全部 576 条跨机 WQE，后续 `141.13 us` 纯等待 6+2 口物理线速排空（窗口内单卡跨机有效吞吐 **`173.47 GB/s`**）。详见 [Stage 6 实测报告](../../testing/results/combine-ep32-bs1024-e6-stage6-20261222/ep32-bs1024-e6-stage6-report.md) 与 [选定数值证据](../../testing/results/combine-ep32-bs1024-e6-stage6-20261222/ep32-bs1024-e6-stage6-selected-evidence.json)。

### EP32 / BS1024 / TopK6 / 6 local experts Stage 7（`ccf6126` SIMT stop poll + 192T 0-spill WQE VF + 提前 Reduce，8+8）实测: PASS，377.4 μs (2026-12-22)

同集群 4 机 32 张 Ascend950DT（CANN `9.2.2`，TileXR SDK `tilexr-sdk-2018be38c187`）上固定 `8+8`（`--qp-ports auto --intra-urma 0`），实测 `ccf6126`（1-warp SIMT `vf_poll_any_stop` + 零溢出 192 线程 WQE VF + `NOTALLOC_DROP` + 协同核提前进 Reduce 5:4 连续切片 + `kReduceTokensPerStep=96`）的 `plain`（10/20）与 `full`（3/10，含 `PipeUtilization` 与 52 项拆解），32 rank 一次全过且占用监控无外部干扰：

| 阶段 | Commit | `plain` P50 / Min / Stddev (us) | `full` P50 (us) | `full` `send_data` / `urma_send` / `stop_poll` | `full` `reduce_active` / `reduce_stop` (专职) | node0 8卡 `aiv_time` / `scalar` / `vec` / `icache_miss` |
|---|---|---:|---:|---|---|---|
| Stage 6 | `f613432` | 396.844 / 394.808 / 1.166 | 405.181 | 287.45 / 28.85 / 72.35 | 67.82 / 10.49 | 399.77 / 331.48 (`0.829`) / 41.02 (`0.1025`) / `0.013` |
| **Stage 7** | **`ccf6126`** | **377.389 / 376.155 / 0.965** | **383.866** | **280.83 / 21.59 / 29.41** | **59.64 / 1.73** | **379.76 / 277.28 (`0.7305`) / 72.00 (`0.190`) / `0.012`** |

Stage 7（`ccf6126`）再降 **-19.46 us（-4.90%）** 突破 380 μs：**`plain` P50 达 `377.389 us`**（Min `376.155 us`，Stddev `0.965 us`，较基线 `832.479 us` 累计加速 **2.21× / -54.67%**，单卡总发送有效带宽 **`166.71 GB/s`** / 32 卡 **`5.33 TB/s`**），`full` P50 达 **`383.866 us`**；`detail.stop_poll_us` 暴降 `-59.4%`、`progress.reduce_stop_us` 暴降 `-83.5%`、`stage.reduce_active_us` 降至 `59.64 us`、`diagnostics.urma_send_us` 再降至 `21.59 us`，`aiv_scalar_ratio` 跌至 `73.05%`。详见 [Stage 7 实测报告](../../testing/results/combine-ep32-bs1024-e6-stage7-20261222/ep32-bs1024-e6-stage7-report.md) 与 [选定数值证据](../../testing/results/combine-ep32-bs1024-e6-stage7-20261222/ep32-bs1024-e6-stage7-selected-evidence.json)。

### EP32 / BS1024 / TopK6 / 6 local experts Stage 8（`a323f76` Dual-QP + FullMesh 7×1 与 `dea0144` defer MTE + 单门铃批 + 2-block ramp-up，8+8）实测: PASS，新纪录 376.1 μs (2026-12-22)

同集群 4 机 32 张 Ascend950DT（CANN `9.2.2`，TileXR SDK `tilexr-sdk-2018be38c187`）上固定 `8+8`（`COMBINE_SEND_WORKERS=0`），先修复 `a323f76` 的 3 处编译/校验问题（`transport.hpp` `__simt_callee__`、`combine_distributed_host.cpp` `TileXRUDMARegionDesc`、`config.hpp` FullMesh 跨地址空间校验，均已正式合入 `dea0144`），系统实测 `a323f76`（Stage 8A `auto+iu0`、Stage 8B `auto+iu2`）与 `dea0144`（`split+iu0`、`auto+iu0`、`auto+iu2`）共 5 组构型的 `plain`（10/20）与 `full`（3/10，含 `PipeUtilization` 与 52 项拆解），全部 32 rank 通过且 0 外部干扰：

| 阶段 | Commit / 构型 | `plain` P50 / Min / Stddev (us) | `full` P50 (us) | `full` `send_data` / `slot_scan` / `queue_svc` | `doorbells` / `cq_poll` | node0 8卡 `scalar` / `vec` / `mte3` (`full`, us) |
|---|---|---:|---:|---|---:|---|
| Stage 7 | `ccf6126` (`split + iu0`) | 377.389 / 376.155 / 0.965 | 383.866 | 280.83 / 81.75 / 37.22 | 9 / 100 | 277.28 (`0.7305`) / 72.00 / 52.05 |
| Stage 8A | `a323f76` (`auto + iu0`) | 385.688 / 383.080 / 2.741 | 394.771 | 285.42 / 89.38 / 50.43 | 14 / 124 | 284.57 (`0.728`) / 69.87 / 52.02 |
| Stage 8B | `a323f76` (`auto + iu2`) | 404.962 / 401.668 / 3.373 | 414.558 | 304.01 / 70.22 / 66.71 | 19 / 161 | 312.33 (`0.761`) / 83.73 / **17.84** |
| **Stage 8B-opt** | **`dea0144` (`split + iu0`)** | **376.054 / 373.362 / 1.686** | **384.666** | **274.55 / 24.16 / 29.42** | **5 / 69** | **270.25 (`0.7095`)** / 71.34 / 50.13 |
| Stage 8B-opt | `dea0144` (`auto + iu0`) | 378.152 / 376.416 / **0.967** | 386.219 | 276.80 / 24.98 / 43.45 | 10 / 115 | 273.84 (`0.715`) / 70.62 / 49.95 |
| Stage 8B-opt | `dea0144` (`auto + iu2`) | 389.938 / 387.283 / 1.419 | 397.273 | 287.09 / 51.63 / 67.25 | 15 / 178 | 298.44 (`0.757`) / 87.43 / **16.68** |

`dea0144` 的 defer MTE + 单门铃批 + 2-block SIMT ramp-up 在所有构型上全部显著提速（`auto+iu0` `-7.54 us`、`auto+iu2` `-15.02 us`、`split+iu0` `-1.34 us` 刷新历史最佳 **`376.054 us`** / Min **`373.362 us`**，累计加速 **2.21× / -54.83%**，`stage.send_data_us` 首破 275 us 至 **`274.55 us`**，`data_doorbells` 压至 **5** 次，`aiv_scalar_ratio` 降至 **`70.95%`**）。对比确认：8-QP `split` 优于 16-QP Dual-QP（快 `2.10 us`），延后同机 MTE（`--intra-urma 0`）显著优于 FullMesh 7×1（快 `11.79 us`）。详见 [Stage 8 实测报告](../../testing/results/combine-ep32-bs1024-e6-stage8-20261222/ep32-bs1024-e6-stage8-report.md) 与 [选定数值证据](../../testing/results/combine-ep32-bs1024-e6-stage8-20261222/ep32-bs1024-e6-stage8-selected-evidence.json)。

### EP32 / BS1024 / TopK6 / 6 local experts Stage 8C（`3ff84b7`，367.8 μs 新纪录）与 Stage 9A/9B（`35bf509` / `3beb4a5`）`plain` 二分实测 (2026-12-23)

在单 64P 超节点/机柜内的同组 4 机 32 张 Ascend950DT（CANN `9.2.2`，TileXR SDK `tilexr-sdk-2018be38c187`）上固定 `8+8`（`COMBINE_SEND_WORKERS=0`，`--qp-ports auto --intra-urma 0`），按“先测 `3beb4a5` `plain`，异常/回退再二分回测 `35bf509` 与 `3ff84b7` `plain`、暂不跑 `full`”完成三版本实测（10/20，0 外部干扰）：

| 阶段 | Commit | 状态 | `plain` P50 / Min / Stddev (us) | 较 `3ff84b7` | 备注 / 定位结论 |
|---|---|---|---:|---:|---|
| **Stage 8C** | **`3ff84b7`** | **32/32 PASS** | **367.787 / 365.146 / 1.343** | 基线 | **双项历史最佳**：`full` P50 **`376.365 us`**（`init 7.03`、`send_data 270.10`、`urma_send 19.35`、`slot_scan 19.63`、`aiv_scalar 264.57 (71.15%)`、`icache 0.013`），较 `832.479` 加速 **2.26× / -55.82%** |
| Stage 9A | `35bf509` | 32/32 PASS | 418.667 / 416.111 / 1.900 | **`+50.880`** | `post_ready_burst()` 给全部 24 条 Ready WQE 均设置 `STRONG_ORDER`，导致单 QP 上 24 条 Ready 串行 fence 等待 |
| Stage 9B | `3beb4a5` | **FAIL（核内挂起）** | — | — | `TileXRCommInit 0/32 success` 后 32 卡核内死锁（`plog` 无 `[ERROR]`，SQ 深度 `16384` 未溢出）；`append_ready_wqes()` 亦存在全量 `STRONG_ORDER` 串行化 |
| Stage 9B-fix | `1247030` | 32/32 PASS | 403.323 / 401.112 / 1.929 | **`+35.536`** | 仅首尾设 fence + 跨 Wave 重置 `Reducer::slice_index` 后彻底消除挂起、较 `35bf509` 快 `-15.34 us`，但 4-Wave 波间硬 fence 排空冒泡与 4× Ready 开销仍慢于 `3ff84b7` |
| Stage 9A-lite | `0f2e805` | `plain` PASS / `full` trace FAIL | 371.945 / 369.103 / 1.293 | **`+4.158`** | 16-AIV 等分 Reduce + L2 hints + SIMT Ready 轮询；两新提交中略胜 `f4eba30`（`-0.99 us`）但仍慢于 `3ff84b7`；`full` 因 `poll_all_ready_fast()` 未屏蔽 `DEEP_GEMM_COMBINE_TRACE` 报 `invalid per-peer Ready observation` |
| Stage 9A-piggyback | `f4eba30` | 32/32 PASS | 372.933 / 368.403 / 1.723 | **`+5.146`** | 1-Wave 仅首尾设 fence 的 Piggyback Ready 较 `35bf509` 暴降 **`-45.73 us`**，证实串行化根因，但仍较 `0f2e805` 慢 `+0.99 us` |
| Stage 9C | `a093551` | 32/32 PASS | 377.210 / 374.660 / 1.931 | **`+9.423`** | `full` P50 `384.882 us`；虽把专职 Reduce 降至 `50.92 us`（`-8.69 us`），但晚进场的 Send/S0 64-token Reduce 反成尾延迟（专职 Reduce `stop_step 59→79` 空等 ~22 us）；对比 `0f2e805` 反证 L2 hints + SIMT Ready 轮询可带来 `~5.27 us` 净收益 |
| Stage 9D | `b7da4bb` (`8+8`) | 32/32 PASS | 362.195 / 360.107 / 1.955 | `-5.593` | `plain` 20/20 轮全快于 `3ff84b7` P50（**2.30× / -56.49%**，单卡 `173.70 GB/s`）；`full` P50 `376.048 us`（`aiv_mte3 48.07 us`）；`d7` P50 `369.980 us`（`last_db = 86.81 us`，`db_span = 71.16 us`，`182.69 GB/s`）；同版 `12+4` `plain` 为 `367.522 us`（`+5.33 us`），确认 `8+8` 最优 |
| Stage 10A | `225c757` (`8+8`) | 32/32 PASS | 416.005 / 410.434 / 6.507 | **`+48.218`**（较 `b7da4bb` **`+53.810`**） | `full` P50 `429.400 us`；`simt_build_send_batch_vf` 内 32×192 UB 计数排序使 `send_submit` / `slot_scan` 从 `19.31` 暴涨至 `59.51 us`（`+40.20 us`，`aiv_vec +24.72 us`），2D Ring 聚簇另致 `notify_us +10.05 us` 与 3.3× 抖动；去流中 `STRONG_ORDER` 正确通过（`cq_retired 5→1`）并省 `queue_service -2.35 us`，应剥离 Ring 排序后单独评估 |
| Stage 10B | `bbb61d2` (`8+8`) | 32/32 PASS | 360.118 / 357.803 / 1.739 | `-7.669`（较 `b7da4bb` `-2.077`） | 8/20 轮破 360 us（**2.31×**）；`full` P50 `373.336 us`（`send_data 263.92 us`，`aiv_scalar 249.44 us`）；`d7` P50 `362.780 us`（`-7.20 us`，`db_span 71.16→38.88 us`，跨机线速 `187.47 GB/s`），但 unsignaled 中间批使 `plain` 损失 ~5.4 us |
| Stage 10C | `d3ec7d5` (`8+8`) | 32/32 PASS | 354.743 / 352.494 / 2.383 | `-13.044`（较 `bbb61d2` `-5.375` / 较 `b7da4bb` `-7.452`） | 19/20 轮 < 360 us（**2.35× / -57.39%**，单卡 `177.35 GB/s` / 32 卡 `5.68 TB/s`）；`full` P50 `370.136 us` / Stddev `0.931 us`（`send_data 263.62 us`、`notify 23.96 us`、`aiv_scalar 246.54 us (67.45%)`、`db_span 38.77 us`）；新增 6+2 口分平面统计证实零偏斜（6 口 `268.61 us` vs 2 口 `268.27 us`，仅差 `0.34 us`） |
| Stage 11 | `72df99e` (`8+8`) | 32/32 PASS | 362.075 / 359.752 / 1.630 | `-5.713`（较 `d3ec7d5` **`+7.332`**） | `full` P50 `371.674 us`；**尾部融合 Ready 实测把 `last_cqe→all_ready` 暴砍 `-12.40 us`（`19.28→6.88 us`）**、`aiv_scalar 238.76 us (65.0%)` / `aiv_mte3 43.67 us` 均创新低；但 8× 全块 RowDesc 扫描使 `send_submit` 涨 `+37.43 us`（`19.55→56.98 us`）、`db_span` 涨至 `73.52 us`，拖慢 `entry_to_last_cqe +11.19 us` 抵消了融合 Ready 收益 |
| Stage 11B | `d707bf8` (`8+8`) | 32/32 PASS | 360.875 / 357.938 / 2.441 | `-6.913`（较 `72df99e` `-1.200` / 较 `d3ec7d5` **`+6.132`**） | `full` P50 `372.812 us`；512T VF 降 `send_submit -9.42 us`（`47.56 us`）/`db_span -9.05 us`（`64.47 us`），15 核均分 Reduce 降 `ready_to_done -5.33 us`（`55.72 us`）；但 Send 核提前在 ~150 us 进入 Ready 轮询（`aiv_scalar +11.17 us`）叠加 3-peer/QP 线速仅 `177.42 GB/s`（vs `d3ec7d5` `186.72 GB/s`），`d3ec7d5` 仍以 `-6.13 us` 稳居最优 |
| Stage 12 | `6f9fc25` (`8+8`) | 32/32 PASS | 355.756 / 353.124 / 1.943 | `-12.031`（较 `d3ec7d5` `+1.013`） | 基于 Stage 10C 恢复基线叠加 64-slot OOO SIMT 组批 + pre-DEnd 非回绕延后 MTE；单轮零干扰 `plain` 验证通过（Mean `356.058 us` 仅 `+0.44 us`，P95 `359.013` / Max `361.969` / Stddev `1.943 us` 均优于 `d3ec7d5`，19/20 轮 < 360 us，**2.34× / 176.85 GB/s**），确认五池化改造零回退 |
| Stage 13A+13B | `91fca99` (`8+8`) | 32/32 PASS | 364.943 / 362.377 / 1.601 | `-2.845`（较 `d3ec7d5` **`+10.200`**） | `full` P50 `373.603 us`；**`tail_wait` 预建 plan 使 `collab_ready_to_done` 暴降 `-17.06 us`（`68.52→51.46 us`）、`all_ready_to_done` 降 `-3.16 us`（`65.36 us`）**，但 `13:9` 过偏致专职核晚 13.9 us；1-block ramp 拖慢 `entry_to_first_db +1.45 us` / `last_db_to_cqe +1.74 us` / `entry_to_last_cqe +5.88 us`，且 `plain` 独有的 `backoff(3000)`（3.0 μs 盲睡）带来约 `~3.0 us` 跨卡最大唤醒延迟 |
| Stage 13C | `d1fe89d` (`8+8`) | 32/32 PASS | 352.672 / 349.725 / 2.583 | `-15.115`（较 `d3ec7d5` `-2.071` / 较 `91fca99` `-12.271`） | 双项刷新纪录，首次出现 `< 350 us` 单轮（20/20 轮 `< 359 us`）：累计加速 2.36× / -57.64%（单卡 `178.39 GB/s` / 32 卡 `5.71 TB/s`）；`full` P50 暴降 `-9.75 us` 至 `360.386 us`（Min `357.968 us`，`entry_to_last_cqe 268.26 us` 跨机线速 `186.93 GB/s`，`reduce.all_ready_to_done 59.44 us` `-9.08 us` 与 `collab 57.95 us` 完美收敛） |
| Stage 14 | `5b17a39` (`8+8`) | 32/32 PASS | 350.808 / 347.525 / 2.470 | `-16.980`（较 `d1fe89d` `-1.865`） | `plain` 逼近 350 us（7/20 轮 `< 350 us`，P95 `354.241 us`，2.37× / `179.34 GB/s`）；`full` P50 `360.441 us`（Min `357.432 us`，`aiv_scalar 68.0%`，`send.notify 19.97 us`，`reduce.collab_ready_to_done 57.08 us`，5120 条 52 项 Trace 全通过，`io.service()` 零污染 `last_data_cqe_tick`） |
| Stage 14B（16 AIV） | `ff6523e` (`8+8`) | 32/32 PASS | 350.767 / 348.546 / **1.518** | `-17.021`（较 `5b17a39` `-0.041`） | `R0 AllRankReady` / `S0 PeerAbort` 汇总 + 128 槽 OOO SIMT + 单 VF 流式探测 + 异步 `RowDesc`/Header；16-AIV `plain` 零回退且 Stddev 收窄 `-38.5%`（P95 `353.224` / Max `353.729 us`） |
| Stage 14B（24 AIV） | `ff6523e` (`8+16`) | 32/32 PASS | 335.186 / 332.855 / 2.007 | `-32.601`（较 16 AIV **`-15.581`**） | 8 Send + 16 Reduce，`plain` 稳步下探至 `335.19 us`（2.48× / `187.70 GB/s` / 32 卡 `6.01 TB/s`） |
| Stage 14B（32 AIV 默认） | `ff6523e` (`8+24`) | 32/32 PASS | **327.510** / 324.959 / 2.657 | `-40.277`（较 16 AIV `-23.257`） | 累计加速 **2.54× / -60.66%**（单卡 `192.10 GB/s` / 32 卡 `6.15 TB/s`）；`full` P50 `337.915 us`（`reduce.all_ready_to_done 33.76 us` / `collab 28.28 us`，`detail.row_metadata_us 1.19 us` `-69.5%`，`icache 0.012`） |
| Stage 14C（32 AIV） | `e4c9d9b` (`8+24`) | 32/32 PASS | 328.766 / 324.858 / 1.415 | `-39.021`（P95 `-3.352` / Stddev `-46.8%`） | P1 (`kDedicatedReduceHeadStartTokens: 9→4`) + P0 Pool W 协援接口；`full` P50 `337.975 us`（Stddev `1.278 us`），`reduce.all_ready_to_done 32.95 us` 与 `collab 31.92 us` 收敛至仅差 `1.03 us` |
| **Stage 14D（32 AIV，最新最佳）** | **`edadd20`** (`8+24`) | **32/32 PASS** | **325.398 / 321.675 / 1.982** | **`-42.390`**（同 4 机较 `e4c9d9b` **`-3.368`**） | **`p.any_error` 单槽汇总 + 紧耦合 `all_data_done` / `advance_finish`**：累计加速 **2.56× / -60.91%**（单卡 **`193.35 GB/s`** / 32 卡 **`6.19 TB/s`**），P95 `327.944 us`，Min **`321.675 us`** 创全系列新纪录 |
| Stage 14D（48 AIV 消融） | `edadd20` (`8+40`) | 32/32 PASS | 326.596 / 324.895 / 1.348 | `-41.191`（较同版 32 AIV `+1.199`） | 8 Send + 40 Reduce 反慢于 32-AIV（Mean `326.87` vs `325.31 us`），与五池 48C 实测互相印证 32-AIV 为硬件甜点 |
| Stage 14E-VF（32 AIV 负消融） | `ee21c2f` (`8+24`) | 32/32 PASS | 327.370 / 323.577 / 2.301 | `-40.418`（较 `edadd20` **`+1.972`**） | 融合 1-warp 串行 6× `asc_ldcg` 取代 96 线程并行 `vf_load_block_descs` 使 `full` `db_span` 涨 `+3.68 us`（`42.58→46.26 us`）、`entry_to_first_db` 涨 `+0.39 us`（`16.01→16.40 us`），两端一致放弃、保留 `edadd20` / `f4d443c` |
| **跨柜 32+32 EP64（32 AIV 黄金版）** | **`f4d443c`** (`8+24`, 64P) | **64/64 PASS** | **274.169 / 272.422 / 1.481** | 较单柜 32P 还快 **`-51.229`** | `plain` 单卡总 **`229.47 GB/s`** / CLOS `200.79 GB/s` / 64 卡聚合 **`14.69 TB/s`**；**`full` P50 `291.274 us` (`Stddev 1.257`, 20,480 条)**：`send.data 210.26 us`（CLOS `261.82 GB/s`, 64 卡 `19.15 TB/s`），**纯发包窗口 `first_db→last_cqe = 199.50 us`（CLOS `275.95 GB/s` = `urma_bench` 64P `200.82 us` 的 `100.7%`！）**，`6-port` vs `2-port` 仅差 `0.21 us`；`notify 27.70 us`、`all_ready→done 34.61 us` vs `collab 33.54 us` |

详见 [Stage 8C / Stage 9A/9B `plain` 二分报告](../../testing/results/combine-ep32-bs1024-e6-stage8c9-20261223/ep32-bs1024-e6-stage8c9-report.md) 与 [选定数值证据](../../testing/results/combine-ep32-bs1024-e6-stage8c9-20261223/ep32-bs1024-e6-stage8c9-selected-evidence.json)。

### TileXR `urma_bench` EP32 vs EP64 与 QP 数量硬件线速天花板对照 (2026-12-23)

使用 `LingquLab/TileXR` 分支 `feat/urma-64p-half16-rx`（`7ad272f`）的 `urma_bench` 在同超节点（CANN `9.2.2`，Ascend950DT，两台 64P 物理机框）固定 `Row=10240 B (H=5120 BF16)`、`BS=1024`、`WRITE`、`single`、`pack=1`，完成四组对照实测（5 热身 + 5 采样，测前确认零外部 NPU 进程，测后确认保活 `TRAIN_EXACT=8`）：

| 拓扑与配置 | P50 (us) | Min / Max (us) | Total (GB/s/卡) | CLOS (GB/s/卡) | 关键结论 |
| --- | ---: | --- | ---: | ---: | --- |
| 4 机单柜 32P `6+2 prebuild` (Chassis A) | 260.104 | 257.95 / 262.80 | 234.324 | 181.412 | 仅放开 host 侧 `6:2` 校验，复用原样 kernel；与同组 `16+8`（`258.370 us`）仅差 `0.67%` |
| 4 机单柜 32P `8+4 prebuild` (Chassis B) | 256.884 | 256.12 / 259.00 | 237.261 | 183.686 | 与同组 `16+8` 仅差 `1.02 us`（`0.40%`） |
| 4 机单柜 32P `16+8 prebuild` (Chassis B) | 255.869 | 255.06 / 256.47 | 238.202 | 184.414 | 3 倍 QP + 零构包仍锁在 `~184–185 GB/s` CLOS；机内改 MTE（`mem`）为 `255.249 us` |
| **8 机跨柜 32+32 64P `16+8 prebuild`** | **200.818** | 200.62 / 201.41 | **308.396** | **274.130** | 单卡 CLOS 字节多 `16.7%`（55.05 vs 47.19 MB），耗时反而快 `55.1 us`（CLOS 达单柜 32P 的 `1.49×`）；`8+4` 为 `203.396 us`（`270.66 GB/s` CLOS） |
| **8 机同柜 64P `16+8 prebuild`** (Chassis A) | **381.665** | 379.24 / 388.23 | **162.267** | **144.237** | `100%` CLOS 流量挤在单 64P 框内，比跨柜 32+32 慢 `1.90×`；`8+4` 为 `382.743 us` |

- **开发参考结论**：① `6+2 / 8+4 / 16+8` 差距 `< 1.7%`，**QP 数量不是单柜 32P 线速停在 `~184–185 GB/s` 的原因**；② 单柜 4 机 32P 下 Combine Stage 10C（`d3ec7d5`，`full` 6 口/2 口 `268.6 / 268.3 us`）已接近 `6+2` 纯硬件极限（`260.1 us`，约 `97%`），后续应聚焦发包之外的 init / 尾同步 / Reduce 开销；③ 评估 EP64 或跨拓扑带宽时须明确区分单柜满框与跨柜 32+32 落点。
- **完整报告与证据**：[urma-bench-ep32-vs-64p-report.md](../../testing/results/combine-urma-bench-ep32-vs-64p-20261223/urma-bench-ep32-vs-64p-report.md)、[urma-bench-ep32-vs-64p-evidence.json](../../testing/results/combine-urma-bench-ep32-vs-64p-20261223/urma-bench-ep32-vs-64p-evidence.json)（其中 32P `6+2 mem` 末轮存在外部作业碰边毛刺，已在报告与 JSON 中标明）。

### 全五池（D+W+G+S+C，96 核）EP32 与跨柜 32+32 EP64 端到端 A/B 实测 (2026-12-23)

在同集群（Ascend950DT，CANN `9.2.2`，TileXR SDK `tilexr-sdk-2018be38c187`）固定 `T=1024 / TopK=6 / L=6 / shared=0 / H=5120 / I=2304 / BF16 (fp32=0, rms=0) / --qp-ports auto (d_split=12:4, c_split=6:2) / --intra-node auto / --clock-align 1`，背靠背完成 Combine Stage 10C（PR #17）、Stage 12（PR #18）、Stage 13B 消融与 Stage 13C（PR #19）的全五池端到端 2-epoch 精度验证与零开销 / 96 核 Profile 实测（全部零外部干扰）：

| 拓扑与阶段 | Commit / PR | Warm L2 P50 (us) | Cold L2 P50 (us) | 96-Core Profile P50 (us) | Cluster Mean `G_end → data_done` / `C_red_dur` / `C_end - G_end` (us) |
|---|---|---:|---:|---:|---|
| 同柜 EP32 基线（合 PR #17 前） | `132861d` | 1007.14 | 1005.70 | 1010.91 | `99.5` / `66.0` / `203.1` |
| 同柜 EP32 Stage 10C | `5026071` / PR #17 (`9081ac5`) | 972.59 (`-34.55`) | 972.94 (`-32.76`) | 989.09 (`-21.82`) | `85.6` / `57.2` / `169.5` |
| 同柜 EP32 Stage 12（64 槽 OOO SIMT） | `2b15c3f` / PR #18 (`f36b819`) | **941.40** (`-32.72`) | **939.90** (`-34.10`) | 973.56 (`-46.94`) | **`45.0`** / `56.2` / **`128.6`** |
| 同柜 EP32 Stage 13B（消融回退） | `1216734`（弃用） | 943.11 (`+1.79`) | 944.10 (`+0.68`) | 972.91 (`+20.94`) | `48.5` / `58.3` / `131.6`（`G_end` 未降，`Skew 32.12`） |
| 同柜 EP32 Stage 13C（9:8 + `tail_wait`） | `938ce9e` / PR #19 | **941.72** (`-0.50`) | **942.65** (`+0.02`) | **948.46** (`-6.61`) | `50.0` / **`50.7`** (`-6.7`) / **`127.8`** (`Skew 7.35`) |
| 跨柜 32+32 EP64 基线（Stage 12） | `f36b819` (`dev`) | 963.84 | 963.74 | 977.21 | `50.2` / `61.3` / `143.7` (`Skew 18.15`) |
| 跨柜 32+32 EP64 Stage 13C | `938ce9e` / PR #19 (`11d988d`) | 959.20 (`-4.64`) | 957.37 (`-6.37`) | 969.16 (`-8.05`) | `47.1` / `51.0` (`-10.3`) / `135.3` (`Skew 14.18`) |
| 跨柜 32+32 EP64 Stage 14（`kNotifyBurst=16` + 末 `io.service()`） | `95663c1` / PR #20 (`aee2494`) | — | 955.55 (`-4.41`, Min `948.07`) | 978.84（`all_ranks 965.73`） | `47.7` / `51.1` / `data_done→notify 24.4`, `Skew 17.49` |
| 跨柜 32+32 EP64 Stage 14B（`16C` 主线 A/B） | `8f854f8` / PR #21（vs `aee2494`） | — | **954.89** (`-1.57`, P95 `961.19` `-2.55`) | **961.77** (`-5.15`, `Skew 8.07`) | `48.0` / **`50.4`** / **`data_done→notify 18.8` (`-7.8`)**, 慢卡 `red_done→c_end 4.7` (`-3.4`) |
| **跨柜 32+32 EP64 Stage 14B（静态 `24C`：`8W+16D+16S+24C`）** | **`8f854f8`**（PR #21 加测） | — | **947.38** (**`-9.08`**, Min `942.89`, P95 `952.68`) | **956.40** (`-10.52`, **`Skew 6.73`**) | `G_end 841.5 (+4.4)` / **`C_red_dur 36.8` (`-15.4`)** / `C_end - G_end 121.8` |
| 跨柜 32+32 EP64 Stage 14B（静态 `32C`：`8W+16D+8S+32C`） | `8f854f8`（PR #21 加测） | — | 948.06 (`-8.40`, Min `940.78`) | 954.43 (`-12.49`, `Skew 9.48`) | `G_end 844.6 (+7.5)` / `C_red_dur 32.5` (`-19.7`) / `C_end - G_end 122.1` |
| 跨柜 32+32 EP64 Stage 14C（默认 `16C` + Pool W 动态协援 → 32C） | `47ee3f7` / PR #22（vs `d3f82da`） | — | 937.85 (`-16.15`, Min `931.07`, P95 `942.03`) | 943.18 (`-18.81`, `Skew 7.26`) | `G_end 839.2 (0.0)` / `C_red_dur 31.6` (`-18.9`) / `C_end - G_end 114.2` |
| 跨柜 32+32 EP64 Stage 14D（默认 `16C` + Pool W+S 协援 → 48C + `any_error`/紧轮询） | `7dadfb0` / PR #22（消融） | — | 939.72 (`-13.86`, All-Ranks Mean `930.76`) | 948.61 (`-13.17`, `Skew 10.64`) | `G_end 840.3 (+3.0)` / `C_red_dur 26.1` (`-24.4`) / 慢卡 `red_done→c_end 16.8` |
| **跨柜 32+32 EP64 Stage 14E 黄金组合（默认 `16C` + 仅 Pool W 32C + `any_error`/紧轮询，最新最佳）** | **`aeef1cb` / PR #22 终版（vs `d3f82da`）** | — | **934.60** (**`-18.96`**, **Min `927.46`** 首破 930!, **P95 `940.50`** `-21.98`, **All-Ranks Mean `930.26`**) | **941.24** (**`-19.97`**, **Min `937.86`**, **`Skew 5.89`**) | **`G_end 839.4 (+0.8)`** / **`C_red_dur 31.4` (`-19.1` / `-37.8%`)** / **慢卡 `red_done→c_end 4.6` (`-3.0` vs 14C)** |
| 跨柜 32+32 EP64 Stage 14E-VF（融合 probe+BlockDesc VF 负消融） | `61ed51d`（vs `aeef1cb`，弃用） | — | 938.87（同批较 `aeef1cb` `935.95` **`+2.92`**） | 944.20（同批较 `aeef1cb` `941.03` **`+3.17`**） | `G_end→data_done 52.6`（`+2.1`），确认回退融合 VF、锁定 `aeef1cb` 合入 PR #22 |
| **跨柜 32+32 EP64 `--shared 1`（PR #15 默认口径）三方对照** | `dev` `d3f82da` vs **`aeef1cb`** vs `9a6dafb` | — | `1078.98` → **`1028.42` (`-50.56`!)** vs `1031.67` (`+3.25`) | `1067.42` → **`1029.81` (`-37.61`)** vs `1037.89` (`+8.08`) | `aeef1cb` 腰斩 `C_red_dur`（`76.8→38.3` `-50.1%`）；`9a6dafb` 虽再降 `C_red_dur`（`-2.6..-3.9`）但预建 `TokenPlan` 抬升 `G_end +4.6`/`G→data +4.5`，锁定 `aeef1cb` 合入 PR #22 |

- **关键结论**：① Stage 10C + Stage 12 累计使 EP32 五池端到端提速 **`-65.8 μs`（`-6.5%`）**；② Stage 14C（`47ee3f7`）验证默认 `16W+16D+16S+16C` 上 Pool W 16 AIV 动态协援 Reduce（32C）降 `-16.15 μs` 至 `937.85 μs`；③ Stage 14D（`7dadfb0` 48C + `edadd20` 32/48-AIV）交叉消融锁定 `32C + p.any_error + 紧耦合轮询` 为硬件甜点；④ **Stage 14E 黄金组合（PR #22 终版 `aeef1cb`）精准兑现全部收益：跨柜 32+32 EP64 Cold L2 较 `dev`（`d3f82da` `953.56 μs`）暴降 `-18.96 μs` 至 `934.60 μs`（Mean `934.44 μs` `-19.37 μs`、Min `927.46 μs` 首次打穿 930 μs、P95 `940.50 μs` `-21.98 μs`、All-Ranks Mean `930.26 μs`），Profile P50 暴降 `-19.97 μs` 至 `941.24 μs`（Min `937.86 μs`、`Skew` 历史最低 `5.89 μs`、`G_end = 839.4 μs` 零抬升、`C_red_dur = 31.4 μs`、慢卡 `red_done→c_end` 压回 `4.6 μs`），64/64 卡 2-epoch 精度校验 PASS（`335,544,320` elems/epoch，`global_max_rel = 0.003891`）**。
- **完整报告与证据**：[full5-ep32-ep64-bs1024-e6-report.md](../../testing/results/full5-ep32-ep64-bs1024-e6-20261223/full5-ep32-ep64-bs1024-e6-report.md)、[full5-ep32-ep64-bs1024-e6-evidence.json](../../testing/results/full5-ep32-ep64-bs1024-e6-20261223/full5-ep32-ep64-bs1024-e6-evidence.json)。
