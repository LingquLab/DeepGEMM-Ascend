# EP32 / BS1024 / TopK6 / 单卡 6 专家 Stage 8C（`3ff84b7` 367.8 μs 新纪录）与 Stage 9A/9B（`35bf509` / `3beb4a5`）`plain` 二分实测

在单 64P 超节点/机柜内的同组 4 机 32 张 Ascend950DT（CANN `9.2.2`，TileXR SDK `tilexr-sdk-2018be38c187`）上，固定 `8+8`（`COMBINE_SEND_WORKERS=0`，`--qp-ports auto --intra-urma 0`，EP32 / BS1024 / TopK6 / E6 / H5120 / BF16 / 16 AIV），按“先测 `3beb4a5` `plain`，异常/性能回退则二分回测 `35bf509` 与 `3ff84b7` `plain`、暂不跑 `full`”的策略完成三版本对照实测（10 预热 + 20 正式，占用监控 0 外部进程干扰）。

## 三版本 `plain` 对照汇总（同机柜同 4 节点，32P，8+8，μs）

| 阶段 | Commit | 改动摘要 | 状态 | `plain` P50 | `plain` Min | `plain` Mean | `plain` P95 | `plain` Max | `plain` Stddev | 较 `3ff84b7` | 较基线 `832.479` |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stage 7（历史对照） | `ccf6126` | SIMT stop poll + 192T 0-spill VF + 提前 Reduce | 32/32 PASS | 377.389 | 376.155 | 377.459 | 378.456 | 380.571 | 0.965 | +9.602 | 2.21× (-54.67%) |
| Stage 8B-opt（历史对照） | `dea0144` (`split+iu0`) | defer MTE + 单门铃批 + 2-block ramp-up | 32/32 PASS | 376.054 | 373.362 | 376.361 | 379.208 | 380.045 | 1.686 | +8.267 | 2.21× (-54.83%) |
| **Stage 8C（当前最佳）** | **`3ff84b7`** | 精简移除 Dual-QP/FullMesh，保留 `dea0144` 启动优化 | **32/32 PASS** | **367.787** | **365.146** | **367.869** | **369.521** | **370.915** | **1.343** | **基线** | **2.26× (-55.82%)** |
| Stage 9A | `35bf509` | Per-sender Piggyback Ready + SIMT Ready poll + 16-AIV Reduce | 32/32 PASS | 418.667 | 416.111 | 419.226 | 422.486 | 423.016 | 1.900 | **+50.880 (+13.83%)** | 1.99× (-49.71%) |
| Stage 9B | `3beb4a5` | 4-Wave Token Streaming 重叠（融合 data+Ready + 分波 MTE + 提前 Reduce） | **FAIL（核内挂起）** | — | — | — | — | — | — | 核内死锁 | — |

- **`3ff84b7`（Stage 8C）大幅刷新历史最低延迟**：`plain` P50 降至 **`367.787 μs`**（Min **`365.146 μs`**，20/20 轮全部 <= `370.915 μs`，Stddev `1.343 μs`），较 Stage 8 `dea0144`（`376.054 μs`）再降 **`-8.27 μs`**，较 Stage 7（`377.389 μs`）降 **`-9.60 μs`**，较基线 `832.479 μs` 累计加速 **2.26×（-55.82%）**，单卡端到端总发送有效带宽达 **`171.06 GB/s`**（32 卡总计 **`5.47 TB/s`**）。
- **同节点三点二分完全隔离回归来源**：在同一 64P 机柜内同一组 4 节点上，`3ff84b7` 稳定在 `367.787 μs`，仅叠加 `35bf509` 即跳升至 `418.667 μs`（`+50.880 μs`），排除了集群/机柜基线差异；叠加 `3beb4a5` 后出现核内挂起。

## 根因定位

1. **`35bf509`（Stage 9A）回退 `+50.88 μs` 根因 — Ready burst 全量 `STRONG_ORDER` 串行化**：
   - 核对集群 TileXR SDK 头文件确认：`TILEXR_UDMA_SQE_FLAG_STRONG_ORDER = 0x02U`、`TILEXR_UDMA_SQE_FLAG_COMPLETION = 0x20U`、`TILEXR_UDMA_SQE_FLAG_ORDERED_COMPLETION = 0x22U`。
   - 在 `deep_gemm/include/deep_gemm/megamoe_pooled/combine/transport.hpp` 的 `post_ready_burst()` 中，每个 Send 核向 24 个跨机 peer 发送的 4B Ready WQE 被全部标记为 `TILEXR_UDMA_SQE_FLAG_STRONG_ORDER`（末条为 `ORDERED_COMPLETION`），导致同一条 QP 上 24 条 Ready 写操作逐条串行 fence 等待（约 `24 × ~2 μs ≈ 50 μs`）。
   - 对比同仓已硬件验证的 `deep_gemm/include/deep_gemm/ep64_dispatch/fast_wqe_tilexr.hpp`（`mark_ready()`）与 `combine_tilexr.hpp`：Ready burst 仅需在**首条与末条**设置 fence（末条带 `COMPLETION`），中间 22 条应设为 `flag = 0` 并行发出。
2. **`3beb4a5`（Stage 9B）核内挂起根因定位进展**：
   - `plain` 与 `full` 均一次编译通过；启动后 4 机 32 卡全部完成 `TileXRCommInit 0/32 success` 并持续停留在设备核函数内。
   - 检查 `plog` 确认无任何 `[ERROR]` 日志，排除了 Vector Core 异常/UB 越界；同时核实 TileXR SDK `TILEXR_UDMA_SQ_BB_COUNT = 16384`（`4096 × 4`），排除了 SQ 满队列溢出，确认属于 4-Wave 路径上的软件死锁。
   - 此外 `transport.hpp` 中 4-Wave 专用的 `append_ready_wqes()` 也存在与 `post_ready_burst()` 相同的全量 `STRONG_ORDER` 串行化问题（4 波合计 96 条），修复死锁时需一并修正。

## 产物与证据

- 数值证据：[ep32-bs1024-e6-stage8c9-selected-evidence.json](ep32-bs1024-e6-stage8c9-selected-evidence.json)
- 构建事件：`ep32-build-s8c-s9` / iter 1（`green-686c5ce82d214c17930daf36c6c20d4c`，三提交 `plain + full` 全部一次编译通过）
- 实测事件（同机柜同 4 节点）：
  - `3ff84b7` Stage 8C `plain`：`green-52d6ca68bda34f8ead451edf102d69c1`
  - `35bf509` Stage 9A `plain`：`green-abb4d514e41f4bd7b5cccdf668d7403e`
  - `3beb4a5` Stage 9B `plain`：`green-ab150b06050d406b85d3dd426f8d7e11`（核内挂起，已清理残留进程）
