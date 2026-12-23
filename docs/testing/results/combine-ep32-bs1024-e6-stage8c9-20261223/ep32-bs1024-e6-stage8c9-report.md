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
| Stage 9B-fix | `1247030` | 仅首尾打 fence（`kOrderedFlags` / `kOrderedCompletionFlags`）+ 跨 Wave 重置 `Reducer::slice_index` | 32/32 PASS | 403.323 | 401.112 | 403.856 | 407.909 | 407.918 | 1.929 | **+35.536 (+9.66%)** | 2.06× (-51.55%) |
| Stage 9A-lite | `0f2e805` | 16-AIV 等分 Reduce（含 S0）+ L2 cache hints + SIMT Ready 轮询（无 Piggyback / 无 4-Wave） | 32/32 PASS | 371.945 | 369.103 | 371.875 | 373.762 | 374.956 | 1.293 | **+4.158 (+1.13%)** | 2.24× (-55.32%) |
| Stage 9A-piggyback | `f4eba30` | 在 `0f2e805` 上叠加 1-Wave 仅首尾设 fence 的 Piggyback Ready | 32/32 PASS | 372.933 | 368.403 | 372.675 | 374.383 | 375.299 | 1.723 | **+5.146 (+1.40%)** | 2.23× (-55.20%) |
| Stage 9C | `a093551` | 在 `3ff84b7` 上仅保留纯 16-AIV 等分 Reduce（含 S0，无 Piggyback / 无 SIMT Ready / 无 L2 hints） | 32/32 PASS | 377.210 | 374.660 | 377.373 | 380.470 | 382.108 | 1.931 | **+9.423 (+2.56%)** | 2.21× (-54.69%) |

- **`3ff84b7`（Stage 8C）稳居全面冠军（`plain` `367.787 μs` / `full` `376.365 μs`）**：在全部 7 个候选提交的同机柜同节点横向对比中，`3ff84b7` 同时创下 `plain`（P50 **`367.787 μs`**，Min **`365.146 μs`**，较基线 `832.479 μs` 加速 **2.26× / -55.82%**，单卡有效带宽 **`171.06 GB/s`** / 32 卡 **`5.47 TB/s`**）与 `full`（P50 **`376.365 μs`**，Min `374.171 μs`，Stddev `1.247 μs`）双项历史最低纪录。
- **Stage 9C（`a093551`）52 项拆解彻底揭开 16-AIV 等分 Reduce 的反直觉退化根因，并量化出 L2 hints + SIMT Ready 的正向收益**：
  - `a093551` 仅在 `3ff84b7` 上做 16-AIV 1:1 等分 Reduce（含 `S0`，每核 64 tokens），虽把专职 Reduce 耗时从 `59.614` 压至 **`50.923 μs`**（`-8.69 μs`），但 `plain` 反而慢 `+9.423 μs`（`377.210 μs`）、`full` 慢 `+8.517 μs`（`384.882 μs`）。
  - 根本原因：Send 核（尤其是还要承担 `notify` 与 `advance_finish` 的 `S0`）必须等 `ready_posted && mte_idle()` 才能进 Reduce，天然比专职 Reduce 核晚约 `~22 μs`；`3ff84b7` 采用 `S0=0`、`S1..S7=60`、`R0..R7=76`（5:4 错峰配比），让晚进场的 Send 核与专职 Reduce 核几乎同时结束；而 `a093551` 强行改为 64:64 等分（含 `S0`），导致专职 Reduce 核提前 ~22 μs 跑完后空等（`reduce_p50.progress.stop_step` 从 `59` 飙升至 **`79`**），晚进场的 Send/S0 64 token Reduce 成为新的关键路径尾延迟！
  - 同时，对比 `0f2e805`（`371.945 μs`）与 `a093551`（`377.210 μs`）恰好只差 **L2 cache hints（`NOTALLOC_DROP/CLEAN`）+ SIMT `vf_poll_all_ready`**，说明这两项优化单独提供了 **`~5.27 μs` 净正向收益**——若直接把这两项（修复 `full` trace 屏蔽条件）叠加到 `3ff84b7`（保持 `S0=0` 与 5:4 错峰 Reduce 切分），有望将 `plain` P50 推向 **`~362–363 μs`**！

## `3ff84b7`（Stage 8C）vs `a093551`（Stage 9C）`full` 52 项拆解与 `PipeUtilization` 对照（8+8，μs / 次）

| 指标 | Stage 7 (`ccf6126`) | Stage 8 (`dea0144` `split+iu0`) | **Stage 8C (`3ff84b7`)** | Stage 9C (`a093551`) | `a093551` vs `3ff84b7` |
|---|---:|---:|---:|---:|---:|
| **`full` 端到端 P50 / Stddev** | 383.866 / 0.922 | 384.666 / 2.120 | **376.365 / 1.247** | 384.882 / 1.698 | **+8.517** |
| **`stage.init_us` (Send)** | 6.950 | 9.274 | 7.027 | **6.792** | -0.235 |
| **`stage.send_data_us`** | 280.828 | 274.553 | 270.095 | **269.332** | -0.763 |
| `stage.notify_us` | 23.721 | 25.514 | 24.739 | 25.248 | +0.509 |
| `stage.reduce_active_us` (专职 / 协同) | 59.639 / 47.600 | 59.608 / 47.523 | 59.614 / 47.503 | **50.923** / 50.672 | **-8.691** / +3.169 |
| **`reduce_p50.progress.stop_step`** | — | — | **59** | **79** | **+20（专职 Reduce 提前完工空等）** |
| **`work.send_submit_us` / `urma_send_us`** | 78.610 / 21.587 | 23.924 / 23.924 | 19.347 / 19.347 | **19.178 / 19.178** | -0.169 |
| **`detail.slot_scan_us`** | 81.749 | 24.163 | 19.627 | **19.543** | -0.084 |
| `work.queue_service_us` | 37.221 | 29.417 | **28.107** | 28.404 | +0.297 |
| `work.mte_drain_us` (`mte_send_us`) | 0.720 (57.311) | 70.471 (0.000) | **70.268 (0.000)** | 70.814 (0.000) | +0.546 |
| `diagnostics.data_doorbells` / `cq_poll` | 9 / 100 | 5 / 69 | **5 / 80** | **5 / 80** | 0 / 0 |
| `PipeUtilization` node0 `Task Duration` | 380.022 | 380.870 | **371.570** | 380.372 | +8.802 |
| `aiv_scalar_time` / `ratio` | 277.281 (`0.7305`) | 270.248 (`0.7095`) | **264.573 (`0.7115`)** | 266.751 (`0.7015`) | +2.178 |
| `aiv_vec_time` / `mte2` / `mte3` | 72.00 / 74.79 / 52.05 | 71.34 / 75.66 / 50.13 | **70.16 / 75.71 / 50.29** | 77.66 / 76.15 / 50.11 | **+7.49** / +0.43 / -0.18 |
| **`aiv_icache_miss_rate`** | **0.012** | 0.015 | 0.013 | **0.012** | -0.001 |

## 根因定位

1. **`35bf509` → `f4eba30`（Stage 9A）根因闭环**：
   - 核对集群 TileXR SDK 头文件确认：`TILEXR_UDMA_SQE_FLAG_STRONG_ORDER = 0x02U`、`TILEXR_UDMA_SQE_FLAG_COMPLETION = 0x20U`、`TILEXR_UDMA_SQE_FLAG_ORDERED_COMPLETION = 0x22U`。
   - `35bf509` 对全部 24 条 Ready WQE 打 `STRONG_ORDER` 造成单 QP 串行 fence 等待；`f4eba30` 改为仅首尾打 fence 后实测从 `418.667 μs` 降至 `372.933 μs`（`-45.73 μs`），完全验证该根因。
2. **`0f2e805` `full` 校验失败定位**：
   - `0f2e805` 在 `full` 模式下触发 `POOLED_COMBINE_FAIL rank=0: invalid per-peer Ready observation`；
   - 原因是 `combine.hpp` 中 `poll_all_ready_fast()` 仅用 `#ifndef DEEP_GEMM_COMBINE_D7` 屏蔽而未屏蔽 `DEEP_GEMM_COMBINE_TRACE`，导致 `full` 模式下 `vf_poll_all_ready` 就绪后仅调用 `observed_ready(0u)`，其余 31 个 peer 缺少观测时间戳。
3. **`3beb4a5` → `1247030`（Stage 9B 4-Wave）死锁修复与残留 `+35.54 μs` 瓶颈**：
   - `1247030` 修正 Ready burst fence 并在 `Reducer::finish()` 重置 `slice_index = 0` 后，32/32 一次性跑通（`403.323 μs`）；残留 `+35.54 μs` 源于 4-Wave 在单条跨机 QP 数据流中插入 4 次全队列硬 fence 排空冒泡、4× Ready WQE 规模及 4 遍行扫描开销。

## 产物与证据

- 数值证据：[ep32-bs1024-e6-stage8c9-selected-evidence.json](ep32-bs1024-e6-stage8c9-selected-evidence.json)
- 构建事件：`ep32-build-s8c-s9`（`green-686c5ce82d214c17930daf36c6c20d4c`）、`ep32-build-1247030`（`green-6813a69a234842cb86f9389050ceef32`）、`ep32-build-s9a-pair`（`green-03afc570697e4e6d8015ac82b06c75f2`）、`ep32-build-a093551`（`green-2e727838924c46ba99ef7d80710e7fd4`）
- 实测事件（同机柜同 4 节点）：
  - `3ff84b7` Stage 8C：`plain` `green-52d6ca68bda34f8ead451edf102d69c1` / `full` `green-5708fa5c5459454b95493432263a5b7b`
  - `35bf509` Stage 9A `plain`：`green-abb4d514e41f4bd7b5cccdf668d7403e`
  - `3beb4a5` Stage 9B `plain`：`green-ab150b06050d406b85d3dd426f8d7e11`（核内挂起，已清理残留进程）
  - `1247030` Stage 9B-fix `plain`：`green-ac1d95f542df46f3923d78183564efb6`
  - `0f2e805` Stage 9A-lite：`plain` `green-4467d9d8d94342c2a829ebdfcf18a5fb` / `full` `green-db4974360ecc4a75af4d632dc6eb076c`（trace 校验失败，已定位）
  - `f4eba30` Stage 9A-piggyback `plain`：`green-f0cdc40bdc114a7fa75c2b75aecfab38`
  - `a093551` Stage 9C：`plain + full` `green-cc353acc1ee04f32b3054789b80ca61a`
