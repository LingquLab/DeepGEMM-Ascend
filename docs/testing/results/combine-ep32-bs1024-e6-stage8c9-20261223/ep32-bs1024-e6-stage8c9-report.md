# EP32 / BS1024 / TopK6 / 单卡 6 专家 Stage 8C → Stage 9D（`b7da4bb` 新纪录 362.2 μs / 2.30×）全系列消融实测

在单 64P 超节点/机柜内的同组 4 机 32 张 Ascend950DT（CANN `9.2.2`，TileXR SDK `tilexr-sdk-2018be38c187`）上，固定 `8+8`（`COMBINE_SEND_WORKERS=0`，`--qp-ports auto --intra-urma 0`，EP32 / BS1024 / TopK6 / E6 / H5120 / BF16 / 16 AIV），系统完成 Stage 8C（`3ff84b7`）与 Stage 9A/9B/9C/9D 共 8 个提交的同节点对照实测（`plain` 10 预热 + 20 正式，`full` 3 预热 + 10 正式，占用监控 0 外部进程干扰）。

## 全系列 `plain` 对照汇总（同机柜同 4 节点，32P，8+8，μs）

| 阶段 | Commit | 改动摘要 | 状态 | `plain` P50 | `plain` Min | `plain` Mean | `plain` P95 | `plain` Max | `plain` Stddev | 较 `3ff84b7` | 较基线 `832.479` |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stage 7（历史对照） | `ccf6126` | SIMT stop poll + 192T 0-spill VF + 提前 Reduce | 32/32 PASS | 377.389 | 376.155 | 377.459 | 378.456 | 380.571 | 0.965 | +9.602 | 2.21× (-54.67%) |
| Stage 8B-opt（历史对照） | `dea0144` (`split+iu0`) | defer MTE + 单门铃批 + 2-block ramp-up | 32/32 PASS | 376.054 | 373.362 | 376.361 | 379.208 | 380.045 | 1.686 | +8.267 | 2.21× (-54.83%) |
| Stage 8C | `3ff84b7` | 精简移除 Dual-QP/FullMesh，保留 `dea0144` 启动优化 | 32/32 PASS | 367.787 | 365.146 | 367.869 | 369.521 | 370.915 | 1.343 | 基线 | 2.26× (-55.82%) |
| Stage 9A | `35bf509` | Per-sender Piggyback Ready + SIMT Ready poll + 16-AIV Reduce | 32/32 PASS | 418.667 | 416.111 | 419.226 | 422.486 | 423.016 | 1.900 | +50.880 (+13.83%) | 1.99× (-49.71%) |
| Stage 9B | `3beb4a5` | 4-Wave Token Streaming 重叠（融合 data+Ready + 分波 MTE + 提前 Reduce） | FAIL（核内挂起） | — | — | — | — | — | — | 核内死锁 | — |
| Stage 9B-fix | `1247030` | 仅首尾打 fence（`kOrderedFlags` / `kOrderedCompletionFlags`）+ 跨 Wave 重置 `Reducer::slice_index` | 32/32 PASS | 403.323 | 401.112 | 403.856 | 407.909 | 407.918 | 1.929 | +35.536 (+9.66%) | 2.06× (-51.55%) |
| Stage 9A-lite | `0f2e805` | 16-AIV 等分 Reduce（含 S0）+ L2 cache hints + SIMT Ready 轮询（无 Piggyback / 无 4-Wave） | 32/32 PASS | 371.945 | 369.103 | 371.875 | 373.762 | 374.956 | 1.293 | +4.158 (+1.13%) | 2.24× (-55.32%) |
| Stage 9A-piggyback | `f4eba30` | 在 `0f2e805` 上叠加 1-Wave 仅首尾设 fence 的 Piggyback Ready | 32/32 PASS | 372.933 | 368.403 | 372.675 | 374.383 | 375.299 | 1.723 | +5.146 (+1.40%) | 2.23× (-55.20%) |
| Stage 9C | `a093551` | 在 `3ff84b7` 上仅保留纯 16-AIV 等分 Reduce（含 S0，无 Piggyback / 无 SIMT Ready / 无 L2 hints） | 32/32 PASS | 377.210 | 374.660 | 377.373 | 380.470 | 382.108 | 1.931 | +9.423 (+2.56%) | 2.21× (-54.69%) |
| **Stage 9D（最新最佳）** | **`b7da4bb`** (`8+8`) | **在 `3ff84b7` 错峰 5:4 Reduce（`S0=0`）上叠加 L2 cache hints + SIMT Ready 轮询（`trace/d7` 自动回退）** | **32/32 PASS** | **362.195** | **360.107** | **362.774** | **365.831** | **367.320** | **1.955** | **-5.593 (-1.52%)** | **2.30× (-56.49%)** |
| Stage 9D (`12+4`) | `b7da4bb` (`12+4`) | `COMBINE_SEND_WORKERS=12`（12 Send + 4 Reduce，5:4 切分为 80/64/`S0=0`） | 32/32 PASS | 367.522 | 365.533 | 367.635 | 369.077 | 371.840 | 1.266 | -0.266（较 `8+8` `+5.327`） | 2.27× (-55.85%) |
| Stage 10A | `225c757` (`8+8`) | 非阻塞 2D Ring 聚簇（`simt_build_send_batch_vf` UB 计数排序）+ 去流中 `STRONG_ORDER`（修复 `b217991` `__simt_callee__` 编译错误） | 32/32 PASS | 416.005 | 410.434 | 418.662 | 430.224 | 433.154 | 6.507 | +48.218（较 `b7da4bb` **`+53.810`**） | 2.00× (-50.03%) |

- **`b7da4bb`（Stage 9D）精准兑现消融预测，创下 EP32 `plain` / `full` 双项历史新低**：
  - `plain` P50 达到 **`362.195 μs`**（Min **`360.107 μs`**，Mean `362.774 μs`，Max `367.320 μs` —— **20/20 轮全部快于 `3ff84b7` 的 P50 `367.787 μs`**），较 `3ff84b7` 再降 **`-5.593 μs`（`-1.52%`）**，较 Stage 8 `dea0144`（`376.054 μs`）降 **`-13.86 μs`**，较基线 `832.479 μs` 累计加速 **`2.30×`（`-56.49%`）**，单卡端到端总发送有效带宽达 **`173.70 GB/s`**（32 卡总计 **`5.56 TB/s`**）。
  - `full` P50 同步刷新历史最低 **`376.048 μs`**（较 `3ff84b7` `full` `376.365 μs` 再降 `-0.317 μs`），且因 `full` 为保留逐 peer Ready 时间戳自动屏蔽了 `vf_poll_all_ready`，`PipeUtilization` 实测 `aiv_mte3_time` 借 `NOTALLOC_CLEAN` 从 `50.292` 降至 **`48.068 μs`**（`-2.224 μs`），同时精确分解出 `plain` 的 `-5.593 μs` 净收益中约 **`~5.0–5.3 μs`** 来自 `vf_poll_all_ready`、其余来自 L2 cache hints。
- **Stage 9C（`a093551`）52 项拆解彻底解释了为何必须保留 `3ff84b7` 的错峰 5:4 Reduce（`S0=0`）**：
  - Send 核（尤其是还要承担 `notify` 与 `advance_finish` 的 `S0`）必须等 `ready_posted && mte_idle()` 才能进 Reduce，天然比专职 Reduce 核晚约 `~22 μs`；`3ff84b7` / `b7da4bb` 采用 `S0=0`、`S1..S7=60`、`R0..R7=76`（5:4 错峰配比），让专职核与晚进场的 Send 核同时完工（`reduce_p50.progress.stop_step = 59`）；而 `a093551` 改为 1:1 等分 64:64（含 `S0`）后，专职 Reduce 核虽提前至 `50.923 μs` 完工却空等 ~22 μs（`stop_step 59→79`），晚进场的 Send/S0 64 token Reduce 反而把端到端拉长 `+9.423 μs`。

## `3ff84b7`（Stage 8C）vs `a093551`（Stage 9C）vs `b7da4bb`（Stage 9D）vs `225c757`（Stage 10A）`full` 52 项拆解与 `PipeUtilization` 对照（8+8，μs / 次）

| 指标 | Stage 8 (`dea0144` `split+iu0`) | Stage 8C (`3ff84b7`) | Stage 9C (`a093551`) | **Stage 9D (`b7da4bb`)** | Stage 10A (`225c757`) | `225c757` vs `b7da4bb` |
|---|---:|---:|---:|---:|---:|---:|
| **`plain` P50 / Min** | 376.054 / 373.362 | 367.787 / 365.146 | 377.210 / 374.660 | **362.195 / 360.107** | 416.005 / 410.434 | **`+53.810 / +50.327`** |
| **`full` 端到端 P50 / Stddev** | 384.666 / 2.120 | 376.365 / 1.247 | 384.882 / 1.698 | **376.048 / 1.524** | 429.400 / 3.990 | **`+53.352`** |
| **`stage.init_us` (Send)** | 9.274 | 7.027 | **6.792** | 6.952 | 6.891 | -0.061 |
| **`stage.send_data_us`** | 274.553 | 270.095 | **269.332** | 270.368 | **308.291** | **`+37.923`** |
| `stage.notify_us` | 25.514 | 24.739 | 25.248 | **24.368** | **34.421** | **`+10.053`** |
| `stage.reduce_active_us` (专职 / 协同) | 59.608 / 47.523 | 59.614 / 47.503 | **50.923** / 50.672 | 59.514 / **47.472** | 59.443 / 47.426 | -0.071 / -0.046 |
| **`reduce_p50.progress.stop_step`** | — | **59** | 79 | **59** | 71 | +12（等慢 Send） |
| **`work.send_submit_us` / `urma_send_us`** | 23.924 / 23.924 | 19.347 / 19.347 | **19.178 / 19.178** | 19.308 / 19.308 | **59.509 / 59.509** | **`+40.201 (3.08×)`** |
| **`detail.slot_scan_us`** | 24.163 | 19.627 | **19.543** | 19.685 | **59.918** | **`+40.233 (3.04×)`** |
| `work.queue_service_us` | 29.417 | 28.107 | 28.404 | 28.136 | **25.790** | **`-2.346`** |
| `work.mte_drain_us` (`mte_send_us`) | 70.471 (0.000) | **70.268 (0.000)** | 70.814 (0.000) | 70.938 (0.000) | 70.410 (0.000) | -0.528 |
| `diagnostics.data_doorbells` / `cq_poll` / `cq_retired` | 5 / 69 / 5 | 5 / 80 / 5 | 5 / 80 / 5 | 5 / 80 / 5 | **5 / 73 / 1** | 0 / -7 / **-4** |
| `PipeUtilization` node0 `Task Duration` | 380.870 | **371.570** | 380.372 | 372.446 | 422.949 | +50.503 |
| `aiv_scalar_time` / `ratio` | 270.248 (`0.7095`) | **264.573 (`0.7115`)** | 266.751 (`0.7015`) | 265.564 (`0.713`) | 289.751 (`0.6865`) | **`+24.187`** |
| `aiv_vec_time` / `mte2` / **`mte3`** | 71.34 / 75.66 / 50.13 | **70.16** / 75.71 / 50.29 | 77.66 / 76.15 / 50.11 | 70.28 / **75.54 / 48.07** | **95.00** / 75.51 / 48.07 | **`+24.72`** / -0.02 / 0.00 |
| `aiv_icache_miss_rate` | 0.015 | 0.013 | **0.012** | 0.013 | **0.012** | -0.001 |

## `b7da4bb`（Stage 9D，`8+8`）`d7` 跨节点时序全景与 `12+4` 配比结论

- **`12+4` vs `8+8`（同版本 `b7da4bb`）**：`12+4` `plain` P50 为 `367.522 μs`（Min `365.533` / Stddev `1.266 μs`），较 `8+8`（`362.195 μs`）慢 **`+5.327 μs`**（4 专职 Reduce 增至 80 tokens 且 12 QP 未突破 6+2 物理网口线速），**确认默认保持 `8+8`**。
- **`b7da4bb` `8+8` `d7` 刷新历史最低**：`d7` P50 **`369.980 μs`**（Min `368.658` / Stddev `1.206 μs`；`PipeUtilization` `Task Duration = 366.078 μs`，`aiv_mte3 = 48.024 μs`，`aiv_icache_miss_rate = 0.010` 历史最低），关键端到端时序分解（P50，μs）：
  - `send.init`: **`6.709`**（`config 4.213` + `io 0.257` + `peers 1.956`）
  - `send.entry_to_first_db`: **`15.625`** → `send.entry_to_last_db`: **`86.812`**（`send.db_span = 71.164`，全部 576 条跨机 WQE 在 86.8 μs 即全部发完敲完门铃）
  - `send.last_db_to_cqe`: **`187.029`**（`send.entry_to_last_cqe = 273.906`，`send.data = 268.937`；在 `first_db → last_cqe` 258.28 μs 窗口内单卡跨机有效线速高达 **`182.69 GB/s`**，同机 ~70 μs defer MTE 100% 隐藏在其中）
  - `send.last_cqe_to_data_done`: **`1.912`** → `send.gather`: **`4.737`** → `send.gather_to_ready_db`: **`1.947`** → `remote.ready_db_to_seen`: **`5.868`** / `remote.ready_db_to_all_ready`: **`9.885`**（`reduce.ready_spread = 9.619`）
  - `reduce.ready_to_done`: **`60.915`**（`0.790 μs/token`），且 **`reduce.all_ready_to_done == reduce.collab_ready_to_done == 68.464 μs`**（10/10 轮 `last_reducer` 均落在 `8..13` 专职核），表明 5:4 错峰切分（76 vs 60 tokens，`S0=0`）已达到亚微秒级完美对齐。

## 根因定位

1. **`35bf509` → `f4eba30`（Stage 9A）根因闭环**：
   - 核对集群 TileXR SDK 头文件确认：`TILEXR_UDMA_SQE_FLAG_STRONG_ORDER = 0x02U`、`TILEXR_UDMA_SQE_FLAG_COMPLETION = 0x20U`、`TILEXR_UDMA_SQE_FLAG_ORDERED_COMPLETION = 0x22U`。
   - `35bf509` 对全部 24 条 Ready WQE 打 `STRONG_ORDER` 造成单 QP 串行 fence 等待；`f4eba30` 改为仅首尾打 fence 后实测从 `418.667 μs` 降至 `372.933 μs`（`-45.73 μs`），完全验证该根因。
2. **`0f2e805` `full` 校验失败定位**：
   - `0f2e805` 在 `full` 模式下触发 `POOLED_COMBINE_FAIL rank=0: invalid per-peer Ready observation`；
   - 原因是 `combine.hpp` 中 `poll_all_ready_fast()` 仅用 `#ifndef DEEP_GEMM_COMBINE_D7` 屏蔽而未屏蔽 `DEEP_GEMM_COMBINE_TRACE`，导致 `full` 模式下 `vf_poll_all_ready` 就绪后仅调用 `observed_ready(0u)`，其余 31 个 peer 缺少观测时间戳。
3. **`3beb4a5` → `1247030`（Stage 9B 4-Wave）死锁修复与残留 `+35.54 μs` 瓶颈**：
   - `1247030` 修正 Ready burst fence 并在 `Reducer::finish()` 重置 `slice_index = 0` 后，32/32 一次性跑通（`403.323 μs`）；残留 `+35.54 μs` 源于 4-Wave 在单条跨机 QP 数据流中插入 4 次全队列硬 fence 排空冒泡、4× Ready WQE 规模及 4 遍行扫描开销。
4. **`225c757`（Stage 10A，`+53.81 μs` 回退）精确归因**：
   - **主因（`+40.20 μs`）**：`simt_build_send_batch_vf` 中新增的 UB 计数排序由 `tid < 32` 的 32 线程各自串行扫描全部 `192` 行 `row_bucket[i]`（每批 `32 × 192 = 6144` 次 UB 广播读 + 32-lane 扫前缀和 + 离散写 WQE），5 批累计把 `work.send_submit_us` / `detail.slot_scan_us` 从 `19.31 / 19.69 μs` 拉爆至 **`59.51 / 59.92 μs`（`+40.20 μs`，3.08×）**，`PipeUtilization` `aiv_vec_time` 暴涨 **`+24.72 μs`**（`70.28 → 95.00 μs`）、`aiv_scalar_time` 涨 `+24.19 μs`。
   - **次因（`+10.05 μs` 及 3.3× 抖动）**：2D Ring 聚簇后同 peer WQE 集中背靠背发射叠加各卡排序/起跑相位差，导致 `stage.notify_us` 从 `24.37` 涨至 **`34.42 μs`（`+10.05 μs`）**、`plain` Stddev 从 `1.955` 扩大 3.3× 至 **`6.507 μs`**（`410.43..433.15 μs`）。
   - **正向验证**：去流中 `STRONG_ORDER` / 中间批 unsignaled 逻辑 32/32 正确通过（`detail.cq_retired_count: 5 → 1`，`inner_polls: 6 → 1`，`inner_cqes: 1 → 0`），实际节省了 `work.queue_service_us` **`-2.35 μs`**（`28.14 → 25.79 μs`），完全被 Ring 排序与抖动开销淹没；后续若要保留该特性，应**剥离 Ring 计数排序**、仅在 `b7da4bb` 上单独验证纯 unsignaled 中间批。

## 产物与证据

- 数值证据：[ep32-bs1024-e6-stage8c9-selected-evidence.json](ep32-bs1024-e6-stage8c9-selected-evidence.json)
- 构建事件：`ep32-build-s8c-s9`（`green-686c5ce82d214c17930daf36c6c20d4c`）、`ep32-build-1247030`（`green-6813a69a234842cb86f9389050ceef32`）、`ep32-build-s9a-pair`（`green-03afc570697e4e6d8015ac82b06c75f2`）、`ep32-build-a093551`（`green-2e727838924c46ba99ef7d80710e7fd4`）、`ep32-build-b7da4bb`（`green-f3a34dc8a8d6482682f184d8f498af49`）
- 实测事件（同机柜同 4 节点）：
  - `3ff84b7` Stage 8C：`plain` `green-52d6ca68bda34f8ead451edf102d69c1` / `full` `green-5708fa5c5459454b95493432263a5b7b`
  - `35bf509` Stage 9A `plain`：`green-abb4d514e41f4bd7b5cccdf668d7403e`
  - `3beb4a5` Stage 9B `plain`：`green-ab150b06050d406b85d3dd426f8d7e11`（核内挂起，已清理残留进程）
  - `1247030` Stage 9B-fix `plain`：`green-ac1d95f542df46f3923d78183564efb6`
  - `0f2e805` Stage 9A-lite：`plain` `green-4467d9d8d94342c2a829ebdfcf18a5fb` / `full` `green-db4974360ecc4a75af4d632dc6eb076c`（trace 校验失败，已定位）
  - `f4eba30` Stage 9A-piggyback `plain`：`green-f0cdc40bdc114a7fa75c2b75aecfab38`
  - `a093551` Stage 9C：`plain + full` `green-cc353acc1ee04f32b3054789b80ca61a`
  - `b7da4bb` Stage 9D：`plain + full` `green-27c5572d919746b6a01332fe219d7d3b` / `8+8 d7` `green-4a1e3f5bed424cec9be259a6ff83a3a4` / `12+4 plain` `green-7829de6d2f8843898441a6bf93592bd9`（`train_restore` 全部 `TRAIN_EXACT=8`）
  - `225c757` Stage 10A（修复 `b217991` `__simt_callee__`）：构建 `green-2cd5bf202b434f379c60497ba2682f41` / `plain + full` `green-df48e0be3c314f58b71106006aea9199`（`train_restore` 全部 `TRAIN_EXACT=8`）
