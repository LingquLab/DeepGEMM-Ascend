# ① Dispatch 模块内部待确认项

- **归属模块**：① Dispatch 数据传输模块（D 池，AIV）
- **适用范围**：仅影响 Dispatch 内部实现、数据结构选型、调度策略与性能调优的待确认事项，**不改变**任何跨模块公共 GM 布局、信号定义或上下游接口（已冻结于 `common.hpp` v2、`MM-001`~`MM-016`）。
- **跨模块终审文档**：[方案细化待定文档.md](方案细化待定文档.md)（`MM-001`~`MM-016` 已定稿）与 [待确定项/01-dispatch.md](待确定项/01-dispatch.md)。
- **主设计文档**：[01-dispatch.md](01-dispatch.md)

---

## 一、模块内待确认事项总表

表中 A5 数据为历史实测。本轮 SIMT、SIMD 与 UB 优化待按 [实机复测说明](01-dispatch-a5-handoff.md) 重新计时。当前多卡 Host 已支持显式选择 MTE 和 URMA，I8 的自动切换仍属候选方案。

| 编号 | 类别 | 待确认项 | 当前默认方案 | 决策与验证依据 | 状态 |
|---|---|---|---|---|---|
| **I1** | 防死锁与调度 | `N_D=1` / `B=1` 下 Send / Recv / Shared 协同循环的轮转配额与 Shared 槽位占用上限 | Send 永不因本地 `Free[s]` 阻塞；Shared 优先发射但在小 `B` 时首批占槽不超过 `max(1, B/2)` | 已在 Host 多线程单测与 A5 实机 `b1_mock_c_slot_reuse`（`B=1`, 6 块复用 `mismatch=0`）验证无死锁 | A5 单卡实测已验证 |
| **I2** | 输入校验 | `topk_idx` 完整 64 位读取与越界判定实现 | 强制按 64 位 `int64_t` 读取并经 UB MTE2 批量加载（`stage1_scan_routes_ub`），精确判定 `e == -1`、`0 ≤ e < E` 及高 32 位非零越界 | Host 单测 + A5 实机验证通过；UB 批量化后 `Stage1RouteScan` 在 `T=256` 降至 `25.61 us`（9.6× 提速）、`T=1024` 降至 `82.63 us`（12.6× 提速） | A5 实机已验证并优化 |
| **I3** | 跨机发送 | Fast-WQE 批次大小、UB staging 窗口、按 SQ 分组背景提交（`391685e`）与 Doorbell 合并阈值 | 初版采用 TileXR 独立 SQ/CQ 批提交；终版融合 `fc42878` 2-Row/4-SGE Fast-WQE + `391685e` 按 SQ 分组背景批 | 在 `N_D ∈ {8, 12, 16}` 与 `T ∈ {64, 128, 256, 1024}` 下于 A5 多卡实测 WQE 发射率与 TTFB | 待 A5 多卡实测 |
| **I4** | 机内通信选型 | 机内同节点（7 peer）传输路径选型：独立 FullMesh QP vs `MteDirectPull` vs MTE Push Inbox | 已在 A5 8 卡单机实测 `CommBackend::kMte`（UB 批量元数据 + 双槽 ping-pong 载荷流水）：`T=64/128/256` 分别达 `234.76 / 358.65 / 569.24 us` | 已完成 `kMte` 8 卡实机基线与调优（1.45×–1.80× 提速），待补 FullMesh QP 对比 | `kMte` 8 卡已实测，QP 对比待补 |
| **I5** | 成块策略 | 全量源计数收齐后统一分块 vs 按源流式凑满 128 行即发块 | 第一版采用 Stage 2 全量源计数收齐后立即发 `ExpertBlockCount[0..L-1]` 并贪心 128 行成块（简单确定、便于 4-Row 批量搬运） | 已在 A5 64 卡（`E=384`）完成 `kMte` 实测（`T=256` 优化后 `2899.21 us`，Stage 2 计数与元数据 span 约 `939 us`），建议下一步批量合并每 peer `L=6` 计数写与接入 URMA | A5 64 卡基线已实测 |
| **I6** | 收端搬运与资源配比 | 收端批量搬运行数 `K_rows`（1 / 2 / 4）、UB 流水级数（2 / 3）及池大小 `N_D`（4 / 8 / 12 / 16） | `H=5120` 时默认 `K_rows = 4`、3-stage UB 流水；单卡 `T=256` 实测 `N_D=4/8/12/16` 分别为 `149.96 / 110.86 / 94.07 / 97.34 us`（Hot），`N_D=12` 为单卡最优拐点 | 已在 A5 单卡完成冷/热 L2 `N_D` 与 `T` 全量扫描（总加速 6.0×–8.0×，`RecvPayloadCopy` 每 640 KB 块 `7.7–8.1 us`） | A5 单卡已实测定型 |
| **I7** | 极端偏斜容量 | 私有区 `src_expert_routes` / `inbox_meta` / `inbox_payload` 的单源单专家容量上限与超限处理 | 由 `compute_private_layout` 按配置计算固定上限，启动前与运行时双向检查，超限写 `Error[0]` 并中止 | 评估全量 `Tmax × P` 预留的显存开销与分段滑窗/分批发送的复杂度权衡 | 初版硬校验已固化，终版按需扩展滑窗 |
| **I8** | 后端自动切换与混合首波 | `MteDirectPull`、`TileXrUrma` 与 `HybridFirstWaveMte` 的 BS 切换阈值及首波块数 `first_wave_blocks` | 初版多卡默认 `kMte`；终版按 BS ≤ 128 走 `kMte`、BS ≥ 256 评估 `HybridFirstWaveMte` | 在 A5 64 卡实机对 `BS ∈ {64, 128, 256, 512, 1024}` 消融 `first_wave_blocks` | 待 A5 64 卡实测 |
| **I9** | 终版跨轮快路径 | 稳态同 shape 推理下“带 `epoch` + 小环形计数槽（`K_bank=4/8`）+ 上轮 Combine 因果免等直发”的启用条件 | 初版遵循 `MM-006` 显式跨轮可写确认（`last_used_epoch`）+ `d_send_staging` 内 Epoch-Stamped Barrier，支持任意非零首轮与多轮免清零复用 | 终版在同 shape 连续调用下实测显式确认 vs 环形计数槽免等直发延迟差 | 待 A5 多卡实测 |
| **I10** | 紧凑 `return_id` 开关归口 | `RunConfig::flags` 中紧凑 `return_id` 开关位（当前暂用 bit 0 `kFlagCompactReturnId`）是否合入公共 `constants.hpp` | 默认 `flags == 0` 走 `p * Tmax + t`（8 B 元数据）；置 bit 0 时走源端紧凑递增 `return_id`（16 B 扩展元数据），不改公共头文件 | 待阶段 1 合入前与 ③ GMM 确认 `RunConfig::flags` 位分配，避免跨池位冲突 | 待与 ③ GMM 确认位号 |

---

## 二、已随 v2（`MM-001`~`MM-016`）关闭的事项说明

1. **公共头与 128 B 信号/Block 隔离（`MM-001`/`MM-013`）**：已由阶段 0 合入的 `deep_gemm/include/deep_gemm/megamoe_pooled/common.hpp` 唯一冻结，不再保留任何私有 `dispatch_types.hpp` 或 4 B/24 B 兼容宏。
2. **Shared 双零拷贝（`MM-012`）**：v2 定稿强制跳过 shared 块的 `X1/SF1` 搬运并在 `PlanReady` 后直接发布 `XReady`，无须再保留拷贝开关。
3. **`ExpertBlockCount[L]` 发布（`MM-016`）**：已在 Stage 2 计数归约完成后立即按 128 B `ExpertBlockCountSlot` 发布，含 0 行空专家。
4. **`PeerAbort` 方案 A（`MM-006`）**：D 仅在 `DEnd` 前负责经独立 `kAbortControl` 通道向对端广播 `PeerAbort[r]=epoch`，发布 `DEnd` 后即彻底退出。
