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

合入首轮后增加按 4 行 chunk 搬运的候选实现，设备验证待完成。它借用发送路径已分配的 4 行 UB，不增加 UB 容量。远端每个来源的 X 和 SF 各用一次 2D DMA 搬入，目标的 4 个连续行各批量写回；同宿主机输入仍按 route 索引逐行加载。payload 字节数、metadata 到达检查、SO epoch 检查和输出布局均保持原协议。

`DEEP_GEMM_DISPATCH_CHUNK_RECV=0` 可恢复原有逐行流水用于定位；连续路径的 shape 和 uniform-prefix 门槛不变，128 token 等非匹配输入继续走通用路径。该优化不是对首轮 0.22% 回退原因的既定结论，收益需按上述完整流程实测。
