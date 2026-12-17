# PR #1 与 recv 优化路径的合入

PR #1 固定为 `1a33e56f7f8ac4f681458bc978d9107e78fc0543`。本分支按用户要求保留已验证的 URMA WRITE Dispatch；PR 中删除该路径的决定不在本分支采用。原生 MTE Dispatch、A4、Combine 及其入口采用 PR 的实现。

## 使用与计时

- 默认入口继续采用 PR 的原生 MTE Dispatch。显式 `dispatch_urma_write=True` 保留 EP64 原生 URMA Dispatch；TileXR 的 `tests/megamoe_tilexr_urma_dispatch.py::DispatchDomain` 保留 fast-WQE URMA Dispatch 与 URMA Combine。
- 原生 MTE 使用 `deep_gemm.mega.timer` 的 v11 布局。URMA Dispatch 使用 `deep_gemm.mega.dispatch_timer` 的 v5 布局；设备端布局独立为 `ep64_dispatch/timer_layout.hpp`，不会将 v5 issue 事件误解为 v11 block 事件。必须使用对应模块分配和导出 timer。
- URMA recv 的 chunk SO epoch 只判定 payload 到达；route/weight metadata 另有 arrival 发布。当前保留这些到达条件，未将首块到达推断为整轮所有 expert 到齐。

## 本轮验证约束

64p 在八台宿主机全部取得 `/tmp/megamoe-eight-npu.lock` 且 64 卡全部空闲后启动。锁覆盖整个本轮设备任务；占用时每 60 秒检查一次，不停止其他任务、不重置设备。硬件健康状态只记录。

性能窗口在输入、权重、对称缓冲区、JIT 和加载完成后执行：AllReduce → 一次同步 → BF16 `[20000, 30000]` 的 20 次 exp → 连续 30 次 MegaMoE。窗口内不增加同步或辅助算子；统计原始 profiler 的后 25 次，并独立导出 native timer trace JSON。

本文件记录合入边界；本轮硬件结果将在实际执行完成后补充，既有 R8 结果不代替本轮验证。
