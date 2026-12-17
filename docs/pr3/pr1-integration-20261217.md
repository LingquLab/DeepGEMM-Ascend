# PR #1 与 recv 优化路径的合入

PR #1 固定为 `1a33e56f7f8ac4f681458bc978d9107e78fc0543`。本分支按用户要求保留已验证的 URMA WRITE Dispatch；PR 中删除该路径的决定不在本分支采用。原生 MTE Dispatch、A4、Combine 及其入口采用 PR 的实现。

## 使用与计时

- 默认入口继续采用 PR 的原生 MTE Dispatch。显式 `dispatch_urma_write=True` 保留 EP64 原生 URMA Dispatch；TileXR 的 `tests/megamoe_tilexr_urma_dispatch.py::DispatchDomain` 保留 fast-WQE URMA Dispatch 与 URMA Combine。
- 原生 MTE 使用 `deep_gemm.mega.timer` 的 v11 布局。URMA Dispatch 使用 `deep_gemm.mega.dispatch_timer` 的 v5 布局；设备端布局独立为 `ep64_dispatch/timer_layout.hpp`，不会将 v5 issue 事件误解为 v11 block 事件。必须使用对应模块分配和导出 timer。
- URMA recv 的 chunk SO epoch 只判定 payload 到达；route/weight metadata 另有 arrival 发布。当前保留这些到达条件，未将首块到达推断为整轮所有 expert 到齐。

## 本轮验证约束

本轮按用户后续指示，不获取资源锁；每 60 秒检查 `ep64-57..64` 的 64 张卡，全部空闲即启动，不停止其他任务、不重置设备。硬件健康状态只记录。任务级设置 `HCCL_NPU_SOCKET_PORT_RANGE=auto`。固定测试期限为 2026-12-17 13:01:49–19:01:49 UTC；若测试被 kill，确认本任务进程退出后等待 15 分钟再重试，截止后不再启动测试。

性能窗口在输入、权重、对称缓冲区、JIT 和加载完成后执行：AllReduce → 一次同步 → BF16 `[20000, 30000]` 的 20 次 exp → 连续 30 次 MegaMoE。窗口内不增加同步或辅助算子；统计原始 profiler 的后 25 次，并独立导出 native timer trace JSON。

## 本轮设备验证

`gpr-run1` 的 `run-candidate-goal-001` 已通过：启动时 64 卡全部空闲，八台节点均正常退出，64 个 rank 全部完成，每卡 URMA Dispatch 与原生 MTE 各 5 个 balanced 256/128 正确性用例通过。实际测试代码为 `b9d29c2333310a83aa7e17b2dec68bfd06de2918`，worker SHA256 为 `5ad9bf863332ec4cf7a5cfcae5c96471b9b5f81e0210e22d91fae0bb85fa1066`。

每卡已生成并归档 3 份 URMA v5 timer JSON、1 份原生 MTE v11 timer JSON 和原始 profiler CSV，全部文件通过 SHA256 校验。绿区本地目录为 `Desktop/URMA技术报告/megamoe/recv_block_bench_20261217_5acbd76/ep64-balanced/candidate-pr1-goal-a001`，统计及 5 份分布 CSV 位于同级 `comparison-pr1-goal-a001`。

| 同口径 kernel 指标（µs） | 既有 R8 | PR1 合入首轮 |
| --- | ---: | ---: |
| mean | 241.175394375 | 241.70417625 |
| median | 241.0875 | 241.5965 |
| min / max | 236.270 / 247.366 | 234.894 / 251.273 |
| P95 | 244.1493 | 244.87705 |
| 样本标准差 | 1.722620 | 1.897543 |
| 变异系数 | 0.0071426 | 0.0078507 |

两轮均为 64 卡各保留 25 次、共 1600 个原始 kernel 样本，timer 开启；独立运行，未交错配对。首轮均值回退 0.219252%，64 卡均值均略慢，尚未达到“不劣化”目标。接收块均值为 7.661923 µs（旧值 7.659083 µs）；这些块及 AIV_METADATA 的时间不与 kernel 或端到端时延混用。完整首轮结果保留，后续实验不覆盖它。验证范围限于本轮 balanced 256/128 用例；此前 uniform256 macro0 超时仍未解决。

本轮使用新构建的合入版 Host 扩展；私有测试副本沿用已验证的可选 SYRK 不支持保护，因此不声称完整源码未经修改。其余合入边界见上文；未将单卡 fixture 的约 13 µs 与完整 kernel 耗时混用。

## 后续 chunk DMA 实验

合入首轮后增加按 4 行 chunk 搬运的实现，测试代码为 `7e4da1ac9e94d52dea6f2a0a3b2126b8924b3ea0`。它借用发送路径已分配的 4 行 UB，不增加 UB 容量。远端每个来源的 X 和 SF 各用一次 2D DMA 搬入，目标的 4 个连续行各批量写回；同宿主机输入仍按 route 索引逐行加载。每核仍处理 8 行，每行生产路径为 X 5120 B、SF 160 B，payload 字节数、metadata 到达检查、SO epoch 检查和输出布局均保持原协议。

`DEEP_GEMM_DISPATCH_CHUNK_RECV=0` 可恢复原有逐行流水用于定位；连续路径的 shape 和 uniform-prefix 门槛不变，128 token 等非匹配输入继续走通用路径。该优化不是对首轮 0.22% 回退原因的既定结论，收益需按上述完整流程实测。

`gpc-run6` 的 `run-candidate-chunk-002` 已完成 EP64：64 个 rank 均通过 URMA Dispatch 5 个用例和原生 MTE 5 个用例，并各生成 3 份 URMA v5 trace、1 份原生 MTE v11 trace及原始 profiler CSV。启动时 64 卡全部空闲，未获取资源锁，8 台节点均正常退出。192 份 URMA JSON、64 份原生 MTE JSON 和原始 profiler CSV 已下载到绿区同级 `candidate-pr1-chunk-a002`，八台节点各 988 个文件均通过 SHA256 校验；统计及 5 份分布 CSV 位于 `comparison-pr1-chunk-a002`。

| 同口径 kernel 指标（µs） | 既有 R8 | PR1 合入首轮 | chunk DMA |
| --- | ---: | ---: | ---: |
| mean | 241.175394375 | 241.70417625 | 241.778535625 |
| median | 241.0875 | 241.5965 | 241.7245 |
| min / max | 236.270 / 247.366 | 234.894 / 251.273 | 236.335 / 248.371 |
| P95 | 244.1493 | 244.87705 | 244.7132 |
| 样本标准差 | 1.722620 | 1.897543 | 1.739480 |
| 变异系数 | 0.0071426 | 0.0078507 | 0.0071945 |

chunk DMA 本轮均值相对既有 R8 回退 0.250084%，64 卡均值均慢 0.165634%–0.318612%，未达到“不劣化”目标。完整接收 block 均值降至 7.013169 µs、中位数降至 3.463 µs，但 P95 升至 22.2177 µs；AIV_METADATA 均值为 18.854185 µs。这表明接收阶段的局部改善没有转化为整核收益，不能以接收块耗时替代性能验收。逐次最慢卡耗时均值为 245.21936 µs，P95 为 247.9134 µs。三个实测版本及原始分布均保留；仍为独立运行，不能据此断言因果或测得端到端时延。

本轮先使用 DeepJIT 后端的 CPU 编译与官方磁盘缓存发布接口，核对既有缓存键后补齐 URMA Dispatch + MTE Combine 专门化，并在启动设备任务前完成八台节点的缓存分发及 SHA256 校验。Host 扩展沿用 `b9d29c2` 新构建的版本，因为本次 Host 源文件和 ABI 布局未改变；设备头文件 SHA256 为 `9197f90fa1957cec20c19f77032394db1149c430c0a9a74d6d1816e4667964a1`。

此前 `run-candidate-chunk-001` 的 worker 被 SIGKILL 终止，没有完成 URMA 正确性或性能采集。确认本任务进程全部退出后，调度器记录 900 秒冷却，成功的第二轮在该时间之后启动；失败回执、原始日志和首轮合入版的回退结果均保留。

## 规约循环展开实验（待设备验证）

保存的 trace 显示 chunk DMA 的 issue 均值从合入首轮的 2.031409 µs 降到 0.904472 µs，但末尾完成等待仍较长。下一项实验只针对完整路由集：把模板已知的路由数传给 SIMD 规约函数，展开内层循环，保留各路 FP32 加法顺序、所有 sentinel 检查及缺失路由的通用路径。该修改不改变 DMA、UB 布局或通信协议，原生 MTE 默认调用继续使用运行时数量。81 项 CPU 检查通过；CANN 编译及本轮设备正确性、性能仍待验证，不能将此前结果作为该版本的结果。
