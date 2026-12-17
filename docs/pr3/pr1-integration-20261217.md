# PR #1 与 recv 优化路径的合入

最终版本 `f14e5a51c58805e8cc6af0d3cf2cc99847a5e5bc` 已通过 EP64 balanced 256/128 正确性检查。同口径 kernel 均值由 241.175394375 µs 降至 239.303460625 µs，降低 0.776171%；本轮 192 份 URMA、64 份原生 MTE trace JSON 已下载到绿区本地并通过 SHA256 校验。

PR #1 固定为 `1a33e56f7f8ac4f681458bc978d9107e78fc0543`。本分支按用户要求保留已验证的 URMA WRITE Dispatch；PR 中删除该路径的决定不在本分支采用。原生 MTE Dispatch、A4、Combine 及其入口采用 PR 的实现。

## 使用与计时

- 默认入口继续采用 PR 的原生 MTE Dispatch。显式 `dispatch_urma_write=True` 保留 EP64 原生 URMA Dispatch；TileXR 的 `tests/megamoe_tilexr_urma_dispatch.py::DispatchDomain` 保留 fast-WQE URMA Dispatch 与 URMA Combine。
- 原生 MTE 使用 `deep_gemm.mega.timer` 的 v11 布局。URMA Dispatch 使用 `deep_gemm.mega.dispatch_timer` 的 v5 布局；设备端布局独立为 `ep64_dispatch/timer_layout.hpp`，不会将 v5 issue 事件误解为 v11 block 事件。必须使用对应模块分配和导出 timer。
- URMA recv 的 chunk SO epoch 只判定 payload 到达；route/weight metadata 另有 arrival 发布。当前保留这些到达条件，未将首块到达推断为整轮所有 expert 到齐。

## 本轮验证约束

本轮按用户后续指示，不获取资源锁；每 60 秒检查 `ep64-57..64` 的 64 张卡，全部空闲即启动，不停止其他任务、不重置设备。硬件健康状态只记录。任务级设置 `HCCL_NPU_SOCKET_PORT_RANGE=auto`。固定测试期限为 2026-12-17 13:01:49–19:01:49 UTC；若测试被 kill，确认本任务进程退出后等待 15 分钟再重试，截止后不再启动测试。

性能窗口在输入、权重、对称缓冲区、JIT 和加载完成后执行：AllReduce → 一次同步 → BF16 `[20000, 30000]` 的 20 次 exp → 连续 30 次 MegaMoE。窗口内不增加同步或辅助算子；统计原始 profiler 的后 25 次，并独立导出 native timer trace JSON。

## 合入首轮验证

`gpr-run1` 的 `run-candidate-goal-001` 已通过：启动时 64 卡全部空闲，八台节点均正常退出，64 个 rank 全部完成，每卡 URMA Dispatch 与原生 MTE 各 5 个 balanced 256/128 正确性用例通过。实际测试代码为 `b9d29c2333310a83aa7e17b2dec68bfd06de2918`，worker SHA256 为 `5ad9bf863332ec4cf7a5cfcae5c96471b9b5f81e0210e22d91fae0bb85fa1066`。

每卡已生成并归档 3 份 URMA v5 timer JSON、1 份原生 MTE v11 timer JSON 和原始 profiler CSV，全部文件通过 SHA256 校验。绿区本地目录为 `Desktop/URMA技术报告/megamoe/recv_block_bench_20261217_5acbd76/ep64-balanced/candidate-pr1-goal-a001`，统计及 5 份分布 CSV 位于同级 `comparison-pr1-goal-a001`。

两轮均为 64 卡各保留 25 次、共 1600 个原始 kernel 样本，timer 开启；独立运行，未交错配对。首轮均值回退 0.219252%，64 卡均值均略慢，该轮未达到“不劣化”目标。接收块均值为 7.661923 µs（旧值 7.659083 µs）；这些块及 AIV_METADATA 的时间不与 kernel 或端到端时延混用。完整首轮结果保留，后续实验不覆盖它。验证范围限于本轮 balanced 256/128 用例；此前 uniform256 macro0 超时仍未解决。

本轮使用新构建的合入版 Host 扩展；私有测试副本沿用已验证的可选 SYRK 不支持保护，因此不声称完整源码未经修改。其余合入边界见上文；未将单卡 fixture 的约 13 µs 与完整 kernel 耗时混用。

## 后续 chunk DMA 实验

合入首轮后增加按 4 行 chunk 搬运的实现，测试代码为 `7e4da1ac9e94d52dea6f2a0a3b2126b8924b3ea0`。它借用发送路径已分配的 4 行 UB，不增加 UB 容量。远端每个来源的 X 和 SF 各用一次 2D DMA 搬入，目标的 4 个连续行各批量写回；同宿主机输入仍按 route 索引逐行加载。每核仍处理 8 行，每行生产路径为 X 5120 B、SF 160 B，payload 字节数、metadata 到达检查、SO epoch 检查和输出布局均保持原协议。

`DEEP_GEMM_DISPATCH_CHUNK_RECV=0` 可恢复原有逐行流水用于定位；连续路径的 shape 和 uniform-prefix 门槛不变，128 token 等非匹配输入继续走通用路径。该优化不构成对首轮 0.22% 回退原因的因果解释；以下按完整流程报告实测结果。

`gpc-run6` 的 `run-candidate-chunk-002` 已完成 EP64：64 个 rank 均通过 URMA Dispatch 5 个用例和原生 MTE 5 个用例，并各生成 3 份 URMA v5 trace、1 份原生 MTE v11 trace及原始 profiler CSV。启动时 64 卡全部空闲，未获取资源锁，8 台节点均正常退出。192 份 URMA JSON、64 份原生 MTE JSON 和原始 profiler CSV 已下载到绿区同级 `candidate-pr1-chunk-a002`，八台节点各 988 个文件均通过 SHA256 校验；统计及 5 份分布 CSV 位于 `comparison-pr1-chunk-a002`。

chunk DMA 本轮均值相对既有 R8 回退 0.250084%，64 卡均值均慢 0.165634%–0.318612%，未达到“不劣化”目标。完整接收 block 均值降至 7.013169 µs、中位数降至 3.463 µs，但 P95 升至 22.2177 µs；AIV_METADATA 均值为 18.854185 µs。这表明接收阶段的局部改善没有转化为整核收益，不能以接收块耗时替代性能验收。逐次最慢卡耗时均值为 245.21936 µs，P95 为 247.9134 µs。三个实测版本及原始分布均保留；仍为独立运行，不能据此断言因果或测得端到端时延。

本轮先使用 DeepJIT 后端的 CPU 编译与官方磁盘缓存发布接口，核对既有缓存键后补齐 URMA Dispatch + MTE Combine 专门化，并在启动设备任务前完成八台节点的缓存分发及 SHA256 校验。Host 扩展沿用 `b9d29c2` 新构建的版本，因为本次 Host 源文件和 ABI 布局未改变；设备头文件 SHA256 为 `9197f90fa1957cec20c19f77032394db1149c430c0a9a74d6d1816e4667964a1`。

此前 `run-candidate-chunk-001` 的 worker 被 SIGKILL 终止，没有完成 URMA 正确性或性能采集。确认本任务进程全部退出后，调度器记录 900 秒冷却，成功的第二轮在该时间之后启动；失败回执、原始日志和首轮合入版的回退结果均保留。

## 规约循环展开与最终验收

保存的 trace 显示 chunk DMA 的 issue 均值从合入首轮的 2.031409 µs 降到 0.904472 µs，但末尾完成等待仍较长。本项实验只针对完整路由集：把模板已知的路由数传给 SIMD 规约函数，展开内层循环，保留各路 FP32 加法顺序、所有 sentinel 检查及缺失路由的通用路径。该修改不改变 DMA、UB 布局或通信协议，原生 MTE 默认调用继续使用运行时数量。

实际测试代码为 `f14e5a51c58805e8cc6af0d3cf2cc99847a5e5bc`。81 项 CPU 检查和四个设备对象的 CANN 编译通过；两种实际运行的 JIT 缓存提前完成编译、发布和八节点 SHA256 校验。`gpd-run2` 的 `run-candidate-reduce-001` 已通过 64 卡各 5 项 URMA、5 项原生 MTE 正确性检查，每卡生成 3 份 URMA v5 trace、1 份原生 MTE v11 trace及原始 profiler CSV，八台节点均正常退出。启动时第 8 次占用检查确认 64 卡全部空闲，未获取资源锁。本轮实际 profiler 数据与 trace 已完成统计、下载和校验；以下结果只使用该次运行的新采集数据。

本轮设备头文件 SHA256 为 `62251001b3d1981440be688a09ec0e073af8c3260dabf4cbd540645fcde17e79`；Host 扩展仍为已核对 Host 源码和 ABI 一致的 `b9d29c2` 构建，未声称本轮重新编译 Host。本轮 Host 扩展 SHA256 为 `64d401bc786698522df81f6ecb95d21eae98daa87c9bec6f42da906233349f73`，TileXR SDK 动态库 SHA256 为 `db6868e1f9d393c4240d7d74ccb76ec08dd2ca822780120640873381c1158a88`，worker SHA256 为 `8921ec4bf1439438902607dfefc69dabdab89096d0521ceb458c34ef6385e77b`；每卡 `capture.json` 另存包版本、输入和采集身份。之前控制器在测试启动前因一次 SSH 端口查询连接中断而退出；恢复前核实没有测试启动记录及遗留任务进程，仅恢复占用等待，没有重放设备测试。端口查询缺失或失败都按状态未知处理，不能放行测试。

四轮均采用同一连续提交流程，每卡 30 次目标调用、弃前 5 次保留后 25 次，跨 64 卡共 1600 个 kernel/task 样本。下表 STD 为样本标准差（ddof=1），CV 为无量纲变异系数；比较为独立运行，未交错配对，不构成持续性能或因果保证。

| kernel 指标（µs；CV 除外） | 既有 R8 | PR1 合入首轮 | chunk DMA | 最终规约展开 |
| --- | ---: | ---: | ---: | ---: |
| mean | 241.175394375 | 241.70417625 | 241.778535625 | 239.303460625 |
| median | 241.0875 | 241.5965 | 241.7245 | 239.309 |
| min | 236.270 | 234.894 | 236.335 | 233.296 |
| max | 247.366 | 251.273 | 248.371 | 244.896 |
| P95 | 244.1493 | 244.87705 | 244.7132 | 241.70215 |
| STD | 1.722620 | 1.897543 | 1.739480 | 1.452041 |
| CV | 0.0071426 | 0.0078507 | 0.0071945 | 0.0060678 |

最终均值相对 R8 降低 0.776171%，达到本次“均值不劣化”验收条件。64 卡均值均更快，降幅为 0.695909%–0.869344%；最快均值卡为 rank 16，最慢为 rank 13。逐次最慢卡的 25 个样本均值为 242.1066 µs、中位数 241.9 µs、范围 239.96–244.896 µs、P95 244.2132 µs、STD 1.334717 µs、CV 0.0055129。kernel 等待时间另行统计，均值为 0.053831875 µs，未与 kernel duration 相加。

完整 recv block 的 36864 个 native v5 样本均值为 6.822567 µs、中位数 3.362 µs、范围 1.697–35.738 µs、P95 21.737 µs、STD 6.455757 µs、CV 0.946236。其 P95 仍高于 R8 的 21.4537 µs；AIV_METADATA 均值为 18.624936 µs，也高于 R8 的 17.675738 µs。因此不声称所有阶段或尾部指标都改善。block、issue 与 AIV_METADATA 是独立阶段观测，不能求和替代完整 kernel 或端到端耗时；本轮未测端到端时延。

性能输入为 EP64、384 个 routed experts、1 个 shared expert、top-k 6、batch/capacity 256、hidden 5120、intermediate hidden 2304，FP8 激活与 FP4 routed 权重，BF16 输出。另行执行的正确性用例覆盖 balanced 256/128，且包含重入和缩小输入。验证范围限于这些用例；此前 uniform256 macro0 超时未在本轮解决，未验证所有 A4 或其他硬件配置。

绿区本地根目录为 `Desktop/URMA技术报告/megamoe/recv_block_bench_20261217_5acbd76/ep64-balanced/`：

- `candidate-r8/`：原始 241 µs 基线的 192 份 URMA v5 JSON 和原始 profiler 数据。
- `candidate-pr1-goal-a001/` 与 `candidate-pr1-chunk-a002/`：两次有效但性能回退的结果，均保留原始数据与校验记录。
- `candidate-pr1-reduce-a001/`：最终版本的 192 份 URMA v5 JSON（84075907 B）、64 份原生 MTE v11 JSON、64 份 profiler CSV；八台节点各 988 个文件均经 SHA256 校验，`preservation.json` 保存归档摘要。
- `comparison-pr1-reduce-a001/`：`comparison.json`、`all-experiments-summary.json`、`RESULTS.md`，以及 `kernel-per-rank.csv`、`block-per-rank.csv`、`kernel-per-iteration.csv`、`block-per-tile.csv`、`per-rank-comparison.csv`。kernel/block 的每卡统计及 `comparison.json` 的跨卡汇总包含 mean、median、min、max、P95、STD、CV，逐次文件保留快慢卡和分布。
- 同一比较目录的 `goal-audit.json` 和 `execution-evidence/`：最终验收、138 个本地执行证据文件及其 SHA256 清单；此前 SIGKILL 失败尝试的 344 个远端文件再次核对 SHA256，失败与成功记录均保留。

最终证据核验 `gpd-final1` 已通过：所有本任务测试控制器终止、八节点任务进程退出；JIT 编译与分发先于测试，启动时 64 卡空闲、未使用资源锁，之前被 kill 后的 900 秒等待满足要求，实际测试在固定截止时间之前结束。验收完成后不再启动本任务的新测试。
