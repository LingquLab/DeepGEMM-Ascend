# MegaMoE v2 Dispatch 32 核拆分（16 TX + 16 RX）与 64P 半区 16+8+7 设计规格

- **基准分支**：`origin/codex/megamoe-pooled-dev` (`9081ac5`)
- **开发分支**：`codex/megamoe-pooled-dispatch-32core`
- **工作范围**：仅修改 Dispatch 算子（`dispatch/config.hpp`、`dispatch/engine.hpp`、`dispatch/transport.hpp`、`dispatch/dispatch.hpp`）及 Dispatch 独立多卡宿主与单元测试，不改动 W/G/S/C 池。

## 1. 五项核心变更

1. **32 核职责拆分（16 发送 + 16 接收，发送完自动辅助接收）**
   - `local_id 0..15` 为发送核（TX），`local_id 16..31` 为接收核（RX）。
   - 发送核固定映射 `16+8+7 = 31` 条独立物理 SQ（零跨核共享，柜内/跨柜 CLOS 严格拆域）：
     - 核 `0..7`：每核 2 条 6 口 CLOS SQ（`sq0` 柜内 6 口、`sq1` 跨柜 6 口，共 16 条）；
     - 核 `8..11`：每核 1 条柜内 2 口 CLOS SQ + 1 条 FullMesh SQ（`0..3`）；
     - 核 `12..14`：每核 1 条跨柜 2 口 CLOS SQ + 1 条 FullMesh SQ（`4..6`）；
     - 核 `15`：1 条跨柜 2 口 CLOS SQ。
   - 接收核中 `16..16+L-1`（`L=6` 时为 `16..21`）专职本地专家 `e_local = 0..L-1` 的到达探测与行块发布，其余 `16-L` 个核（`22..31`，共 10 核）自启动起专职 `help_copy` 搬运 `X1/SF1`；发送核完成发送后在 CQ 排空与 `pool_barrier(5u)` 期间自动加入 `help_copy` 辅助接收。

2. **彻底剥离 ShareGMM1 数据准备**
   - `Engine::run()` 不再生成任何 `BlockKind::kShared` 行块描述或发布 shared `PlanReady/XReady`。
   - `kCtrlNextBlockB` 固定从 `0` 开始分配，`nblocks` 仅计 routed blocks。

3. **64P 前后 32p 半区 16p 分组**
   - Group 0（两个前 16p）：`{0..15} ∪ {32..47}`，判定 `((rank >> 4) & 1) == 0`。
   - Group 1（两个后 16p）：`{16..31} ∪ {48..63}`，判定 `((rank >> 4) & 1) == 1`。

4. **两阶段发送 A/B 项与 `rank_cq` 排空开关**
   - `RunConfig::flags` 新增 `kFlagSplit32Core16Tx16Rx`（bit 6）、2-bit `SendOrderMode`（bits 7..8）与 `kFlagDisableRankCqSync`（bit 9，默认 0 = 开启 `rank_cq`）：
     - **A 项 (`kHalf16OutFmFirst`)**：Phase 0 发 `7 FM + 外部 32p (16 柜内 + 16 跨柜) = 39p`，Phase 1 发剩余 `24p (8 柜内 + 16 跨柜)`。
     - **B 项 (`kHalf16InFirst`)**：Phase 0 发 `内部 32p (7 FM + 8 柜内 + 16 跨柜 = 31p)`，Phase 1 发 `外部 32p (16 柜内 + 16 跨柜 = 32p)`。
     - **对照 (`kFlat`)**：单阶段发全部 63p。
   - `rank_cq` 默认开启：16 个发送核各自排空 Phase 0 全部 SQ（CLOS + FM）CQ 后，写 64 B 隔离的 `phase0_done[w] = epoch`，经 1-warp SIMT `vf_split32_check_phase0_done` 汇合后统一发 Phase 1；置 `kFlagDisableRankCqSync`（Host `--rank-cq 0`）则关闭栅栏退回 `per_qp`。

5. **按 `local 0 ~ L-1` 顺序发送 + count-in-Ready + 极速启动**
   - 接收端 `d_recv_inbox` 改按 `(e_local, src, row)` 独立定槽（`R=64, L=6` 时 `cap_per_exp = 512`，总容量 ~992 MiB < 2 GiB）；Ready 槽按 **64 B 步长**隔离（总计 `6 × 64 × 64 B = 24 KiB`），网线写 **8 B** `uint64_t` 载荷 `(epoch << 32) | (is_final << 31) | arrived_rows`，彻底省去独立 UBMEM `inbox_counts` 写入与接收端前缀和循环。
   - 每个 `(peer, e_local)` 通过 `split32_route_target()` 确定性原子映射到 31 条 SQ 中的唯一一条，保证每个阶段、每个专家、每个接收卡均严格满足 **6 口 : 2 口 = 3 : 1** 且单 `(peer, e_local)` 永不跨 SQ。
   - 启动阶段 TX/RX 零跨组同步：发送核 1-warp SIMT 直接算 `own_map`（0 GM 扫描）+ 512T SIMT 纯 UB 分桶（每桶 64 行 UB 缓存，0 GM 写、0 `DSB_DDR`）；接收核并行分片写 `expect_mask/return_map` 并原子计数触发 `RouteReady`，owner 核同时收集 `self` 路由至 UB。
   - Phase 0 门铃节奏：`local 0` 独立敲第 1 声门铃（核 `8..14` 优先 FM）→ `local 1` 独立敲第 2 声门铃 → `local 2..L-1` 合并敲 1 次门铃（内部按每专家分段 Data+SF+Meta-First / Ready-Tail，保逐专家供数且压低门铃次数）；Phase 1 合并 1 次门铃覆盖 `local 0..L-1`。
