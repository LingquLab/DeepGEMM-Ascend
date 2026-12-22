# EP32 / BS1024 / TopK6 / 单卡 6 专家 Stage 7（`ccf6126` SIMT stop poll + 零溢出 192 线程 WQE VF + 提前进入 Reduce）实测（8+8，377.4 μs）

在 4 机 32 张 Ascend950DT（CANN `9.2.2`，TileXR SDK `tilexr-sdk-2018be38c187`）上，固定 `8+8`（`COMBINE_SEND_WORKERS=0`、`--qp-ports auto --intra-urma 0`，EP32 / BS1024 / TopK6 / E6 / H5120 / BF16 / 16 AIV），实测 **`ccf6126`（Stage 7：1-warp SIMT `vf_poll_any_stop` + 零溢出 192 线程 WQE VF 与 `PIPE_V→PIPE_MTE3` 直连 + `NOTALLOC_DROP` + 协同核提前进入 Reduce 与 5:4 连续切片 + `kReduceTokensPerStep=96`）** 的 `plain`（10 预热 + 20 正式）与 `full`（3 预热 + 10 正式，含 `PipeUtilization` 与 52 项细粒度拆解）。全部 32 rank 一次通过校验，占用监控无外部干扰。

## 端到端全历程对照（32P，8+8，μs）

| 阶段 | Commit / 核心优化 | `plain` P50 | `plain` Min | `plain` Mean | `plain` P95 | `plain` Stddev | 较基线 | `full` P50 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | `a203138` (WQE32) | 832.479 | 829.969 | 832.518 | 834.935 | 1.439 | — | — |
| +P0 | `db56339` | 547.083 | 543.026 | 547.803 | 555.251 | 4.015 | 1.52× | — |
| Stage 1 | `bace079` | 543.458 | 518.021 | 542.804 | 552.835 | 9.157 | 1.53× | — |
| Stage 2-fix | `cdc8cc8` | 508.367 | 486.944 | 506.038 | 518.135 | 10.187 | 1.64× | — |
| Stage 4 | `0f662ee` (6+2 口) | 413.922 | 412.645 | 414.124 | 415.806 | 1.068 | 2.01× | 438.966 |
| Stage 5A | `ee5ee94` (WQE64 + 批量 CQ) | 410.797 | 408.455 | 410.837 | 412.092 | 1.071 | 2.03× | 433.602 |
| Stage 6 | `f613432` (64T SIMT VF + URMA-first) | 396.844 | 394.808 | 396.935 | 398.824 | 1.166 | 2.10× | 405.181 |
| **Stage 7** | **`ccf6126` (SIMT stop + 192T 0-spill + 提前 Reduce)** | **377.389** | **376.155** | **377.459** | **378.456** | **0.965** | **2.21× (-54.67%)** | **383.866** |

- **再降 `-19.46 μs`（`-4.90%`），突破 380 μs 大关**：
  - **`plain` P50 达到 `377.389 us`**（Min **`376.155 us`**，P95 **`378.456 us`**，Stddev 仅 **`0.965 us`**），较基线 `832.479 us` 累计加速 **2.21×（-54.67%）**！
  - 单卡端到端有效总发送带宽达到 **`166.71 GB/s`**（`62.91 MB / 377.389 us`，32 卡总计 **`5.33 TB/s`**）。
  - **`full` P50 达到 `383.866 us`**（较 Stage 6 `405.181 us` 暴降 **-21.32 us / -5.26%**，Stddev **`0.922 us`**；node0 8 卡 `aiv_time` 中位数 **`379.755 us`**）。

## `full` 模式 52 项拆解对照：Stage 5A → Stage 6 → Stage 7（8+8，5,120 条记录 P50，μs / 次）

| 指标 | Stage 5A (`ee5ee94`) | Stage 6 (`f613432`) | **Stage 7 (`ccf6126`)** | Stage 7 − Stage 6 |
|---|---:|---:|---:|---|
| `full` 端到端 P50 / Stddev | 433.602 / 0.678 | 405.181 / 0.913 | **383.866 / 0.922** | **-21.315 us (-5.26%)** |
| **`stage.send_data_us`** | 319.076 | 287.452 | **280.828** | **-6.624 us** |
| `stage.notify_us` | 18.399 | 19.372 | 23.721 | +4.349 us（S1..S7 提前进 Reduce 后统计口径覆盖到 CQE 回收） |
| **`stage.reduce_active_us` (专职 / 协同)** | 67.459 / 46.722 | 67.815 / 47.100 | **59.639 / 47.600** | **专职 -8.176 us (-12.1%)** |
| **`diagnostics.urma_send_us`** | 100.434 | 28.852 | **21.587** | **-7.265 us (-25.2%)** |
| **`detail.slot_scan_us`** | 220.031 | 89.873 | **81.749** | **-8.124 us (-9.0%)** |
| `work.send_submit_us` | 120.943 | 86.941 | **78.610** | **-8.331 us (-9.6%)** |
| `diagnostics.mte_send_us` | 19.919 | 58.320 | **57.311** | -1.009 us |
| **`detail.stop_poll_us` (Send)** | 36.202 | 72.345 | **29.405** | **-42.940 us (-59.4%)** |
| **`progress.reduce_stop_us` (专职 / 协同)** | 10.389 / 7.485 | 10.492 / 7.428 | **1.729 / 1.482** | **-8.763 / -5.946 us (-83.5% / -80.0%)** |
| `work.queue_service_us` | 11.368 | 24.495 | 37.221 | +12.726 us（`stop_poll` 极快后每轮更密集轮询 CQE：`cq_poll 64 → 100`） |
| `progress.stop_step` (Send / Reduce) | 14 / 40 | 34 / 36 | 50 / 59 | 单次 stop 从 ~2.1 us 降至 ~0.55 us，响应更快 |
| `progress.stop_reduce` (专职 / 协同) | 4 / 3 | 4 / 3 | **2 / 2** | `kReduceTokensPerStep=96` 减半 Reduce 期 stop 次数 |
| `work.reduce_call_us` (专职 / 协同) | 40.217 / 26.461 | 39.901 / 26.393 | 40.951 / 31.896 | 5:4 配比下协同核多分担 token |

## `PipeUtilization` 流水线利用率对照（`full`，node0 8 卡中位数）

| 指标 | Stage 5A (`ee5ee94`) | Stage 6 (`f613432`) | **Stage 7 (`ccf6126`)** | Stage 7 − Stage 6 |
|---|---:|---:|---:|---:|
| `Task Duration(us)` | 429.385 | 400.016 | **380.022** | **-19.995 us** |
| `aiv_time(us)` | 429.120 | 399.765 | **379.755** | **-20.010 us** |
| **`aiv_vec_time(us)` / `ratio`** | 32.429 (`0.076`) | 41.023 (`0.1025`) | **72.003 (`0.190`)** | **+30.980 us (`+0.0875`)** |
| **`aiv_scalar_time(us)` / `ratio`** | 395.388 (`0.922`) | 331.477 (`0.829`) | **277.281 (`0.7305`)** | **-54.196 us (`-0.0985`)** |
| `aiv_mte2_time(us)` / `ratio` | 78.032 (`0.182`) | 76.245 (`0.191`) | **74.789 (`0.197`)** | **-1.456 us** |
| `aiv_mte3_time(us)` / `ratio` | 56.086 (`0.130`) | 52.640 (`0.132`) | **52.047 (`0.137`)** | -0.593 us |
| **`aiv_icache_miss_rate`** | 0.006 | 0.013 | **0.012** | -0.001 |

## 归因分析与下一阶段展望

1. **四项改动全部产生叠加净收益（净降 `-19.46 us` `plain` / `-21.32 us` `full`）**：
   - **1-warp SIMT `vf_poll_any_stop`** 将 38 次串行非缓存 DDR 读压缩为单 warp 并行 `asc_ldcg + asc_ballot`：`detail.stop_poll_us` 暴降 **-42.94 us**（`72.35 → 29.41 us`），`progress.reduce_stop_us` 暴降 **-83.5%**（`10.49 → 1.73 us`），同时缩短了 `tail_wait` 响应周期（`stage.send_data_us 287.45 → 280.83 us`，降 `-6.62 us`）。
   - **零溢出 192 线程 WQE VF + `PIPE_V→PIPE_MTE3` 直连** 将 `diagnostics.urma_send_us` 再降 **-7.27 us**（`28.85 → 21.59 us`，累计较 Stage 5A 提速 **4.65×**），`detail.slot_scan_us` 降至 `81.75 us`。
   - **协同核提前进 Reduce + 5:4 连续切片 + `kReduceTokensPerStep=96`** 将专职 Reduce 活跃时间从 `67.82 us` 压降至 **`59.64 us`**（`-8.18 us`）。
   - **`aiv_scalar_ratio` 首次跌至 `73.05%`**（较基线 `94.7%` 下降 21.7 个百分点，`aiv_scalar_time` 较 Stage 6 再降 `-54.20 us`），`aiv_vec_ratio` 升至 `19.0%`。
2. **当前剩余瓶颈已压缩到极简两段**：
   - **段 1（~280.8 us）**：6+2 口跨机 URMA 线速硬件传输（47.19 MB 跨机净载荷，已逼近物理极限）。
   - **段 2（~80–95 us）**：`gather + notify + ready_spread`（~20–24 us）+ `Reduce`（`59.64 us`）。
   - **进一步冲刺 < 340 us 的终极方向**：按 source rank / token 渐进式流式 Reduce，把后段的 `59.64 us` Reduce 与前段 `280.8 us` 网线传输（其中 Send 核发完 WQE 后空闲 ~140 us、8 个专职 Reduce 核更全程空闲 ~280 us！）重叠起来。

## 产物与证据

- 数值证据：[ep32-bs1024-e6-stage7-selected-evidence.json](ep32-bs1024-e6-stage7-selected-evidence.json)
- 构建事件：`ep32-build-s7` / iter 1（`green-f623edea124e40b1a339d7e4c8e70681`）
- 实测事件：`ep32-run-s7` / iter 1（`green-1f83ec2710604c17b39e91cfae3974bb`）
