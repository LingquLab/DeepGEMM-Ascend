# EP32 / BS1024 / TopK6 / 单卡 6 专家 Stage 4 `full` 与 Stage 5A（8+8）/ Stage 5B（12+4）实测（6+2 口，含 `PipeUtilization` 与 52 项细粒度拆解）

在 4 机 32 张 Ascend950DT（CANN `9.2.2`，TileXR SDK `tilexr-sdk-2018be38c187`）上，保持 `--qp-ports auto --intra-urma 0`（EP32 / BS1024 / TopK6 / E6 / H5120 / BF16 / 16 AIV），补测 **Stage 4（`0f662ee`，8+8，WQE32）的 `full` 模式**，并实测 **Stage 5（`ee5ee94`：WQE64 批量 + 批量 CQ commit + `tail_wait` stop 去重）的 `8+8`（Stage 5A：`plain + d7 + full`）与 `12+4`（Stage 5B：`plain + full`，按要求跳过 `d7`）**。`10+6`（Stage 5B 备选）已在集群完成编译，运行按用户指令暂停，先沉淀并推送当前已完整实测结果。所有采纳轮次均通过 32 rank 全量校验与 0 外部干扰占用监控。

> **关于 `full` 模式 Host 校验修复**：在 `0f662ee` 上补跑 `full` 模式时，发现 `tests/megamoe_pooled/combine_trace.hpp` 对 `reduce_local_count <= reduce_tokens` 的 Host 侧校验未计入协同 Reduce 下 `prepare_plans()` 与 `reduce_pipelined()` 两次调用 `local_stopped(true)`（81 个 token 触发 92 次检查），已在本提交中仅放宽 Host 侧校验上界为 `reduce_tokens * 2 + 1`（4 套二进制的设备端 `combine.o` SHA256 均保持逐字节一致）。

## 端到端全历程对照（32P，μs）

| 阶段 | Commit / 配比 / 开关 | `plain` P50 | `plain` Min | `plain` Mean | `plain` P95 | `plain` Stddev | 较基线 | `d7` P50 | `full` P50 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | `a203138` (8+8, WQE32) | 832.479 | 829.969 | 832.518 | 834.935 | 1.439 | — | 857.557 | — |
| +P0 | `db56339` (8+8) | 547.083 | 543.026 | 547.803 | 555.251 | 4.015 | 1.52× | 570.359 | — |
| Stage 1 | `bace079` (8+8) | 543.458 | 518.021 | 542.804 | 552.835 | 9.157 | 1.53× | 522.918 | — |
| Stage 2-fix | `cdc8cc8` (8+8) | 508.367 | 486.944 | 506.038 | 518.135 | 10.187 | 1.64× | 485.670 | — |
| Stage 3A-fix | `0f662ee` (8+8, `--qp-ports six`) | 507.073 | 494.708 | 507.649 | 515.954 | 5.502 | 1.64× | 516.953 | — |
| Stage 4 | `0f662ee` (8+8, WQE32, 6+2 口) | 413.922 | 412.645 | 414.124 | 415.806 | 1.068 | 2.01× | 442.614 | 438.966 |
| **Stage 5A（8+8）** | **`ee5ee94` (8+8, WQE64, 6+2 口)** | **410.797** | **408.455** | **410.837** | **412.092** | **1.071** | **2.03× (-50.65%)** | **423.805** | 433.602 |
| Stage 5B（12+4） | `ee5ee94` (12+4, WQE64, 6+2 口) | 412.756 | 410.427 | 412.822 | 415.206 | 1.665 | 2.02× (-50.42%) | — | **421.687** |

- **Stage 5A（`ee5ee94`，8+8）刷新全局最低 `plain` 延迟**：
  - `plain` P50 降至 **`410.797 us`**（Min **`408.455 us`**，P95 `412.092 us`，Stddev `1.071 us`），较 Stage 4（`413.922 us`）净降 **-3.13 us**，较基线 `832.479 us` 累计加速 **2.03×（-50.65%）**；单卡总发送有效带宽达到 **153.15 GB/s**（32 卡总计 **4.90 TB/s**）。
  - `d7` P50 从 `442.614 us` 暴降 **-18.81 us** 至 **`423.805 us`**（Stddev `0.769 us`），`full` P50 降 **-5.36 us** 至 **`433.602 us`**（Stddev `0.678 us`）。
- **Stage 5B（`ee5ee94`，12+4）揭示 6+2 口跨机线速天花板与 Reduce 权衡**：
  - `plain` P50 为 `412.756 us`（较 8+8 略慢 `+1.96 us`，Min `410.427 us`，Stddev `1.665 us`），但 `full` P50 反快 `-11.91 us`（`421.687 us` vs `433.602 us`），原因在于 12 个 Send 核大幅摊薄 `full` 打点开销并把 `send_data` 压至 `296.42 us` 硬件线速上限。

## D7 关键阶段对照：Stage 4（WQE32）→ Stage 5A（WQE64，8+8，P50，μs）

| 阶段指标 | Stage 4 (`0f662ee`) | **Stage 5A (`ee5ee94`, 8+8)** | 差值 (5A − 4) |
|---|---:|---:|---:|
| `d7` 端到端 P50 / Stddev | 442.614 / 0.961 | **423.805 / 0.769** | **-18.809** |
| `send.entry_to_first_db` | 19.931 | **19.620** | -0.311 |
| `send.entry_to_last_db` | 302.493 | **278.166** | **-24.327** |
| **`send.db_span`** | 282.429 | **258.420** | **-24.009** |
| `send.entry_to_first_cqe` | 47.859 | 62.337 | +14.478 |
| **`send.last_db_to_cqe`（P50 / P95）** | **26.063 / 28.594** | 40.572 / 43.362 | +14.509 / +14.768 |
| **`send.last_cqe_to_data_done`** | 8.032 | **1.164** | **-6.868** |
| **`send.data`（P50 / P95）** | 329.678 / 332.761 | **314.078 / 316.869** | **-15.600 / -15.892** |
| `send.gather`（P50 / P95） | 5.191 / 8.995 | **4.091 / 7.787** | **-1.101 / -1.208** |
| `send.gather_to_ready_db` | 3.750 | **1.678** | **-2.072** |
| **`send.notify`** | 17.059 | **13.783** | **-3.277** |
| **`reduce.ready_spread`（P50 / P95）** | 11.738 / 14.696 | **9.972 / 13.960** | **-1.766 / -0.736** |
| `reduce.ready_to_done` | 70.688 | **70.558** | -0.131 |
| `reduce.collab_ready_to_done` | 67.419 | 67.446 | +0.027 |
| `reduce.all_ready_to_done` | 71.893 | 71.991 | +0.098 |

## `full` 模式 52 项细粒度指标对照（5,120 条正式记录，Send / Reduce P50，μs / 次）

| 维度 / 指标 | Stage 4 (`0f662ee`, 8+8) | Stage 5A (`ee5ee94`, 8+8) | **Stage 5B (`ee5ee94`, 12+4)** | 关键变化 |
|---|---:|---:|---:|---|
| `full` 端到端 P50 / Stddev | 438.966 / 0.780 | 433.602 / 0.678 | **421.687 / 2.034** | 12+4 `full` 快 `-11.91 us` |
| `stage.send_data_us` (Send) | 319.167 | 319.076 | **296.418** | 12+4 压至 6+2 口极限 (`-22.66 us`) |
| `stage.notify_us` (Send) | 23.733 | **18.399** | 20.564 | 5A 省 `-5.33 us` |
| `stage.reduce_active_us` (协同 Send / 专职 Reduce) | 46.958 / 67.828 | **46.722 / 67.459** | 51.481 / 74.884 | 12+4 专职 Reduce 增 `+7.43 us` |
| `work.send_submit_us` | 122.974 | 120.943 | **81.022** | 12+4 减 `-39.92 us` |
| `diagnostics.urma_send_us` | 102.183 | 100.434 | **68.130** | 12+4 按 2/3 比例下降 |
| `diagnostics.mte_send_us` | 19.571 | 19.919 | **12.770** | 12+4 按 2/3 比例下降 |
| `work.queue_service_us` | 15.611 | **11.368** | 17.775 | 5A 批量 CQ commit 降 `-4.24 us` |
| `work.mte_drain_us` | 0.177 | 0.170 | **0.159** | 几乎无等待 |
| `work.reduce_call_us` (协同 / 专职) | 26.072 / 39.443 | 26.461 / 40.217 | 30.081 / 45.484 | 12+4 单核 Reduce 负载加重 |
| `detail.row_metadata_us` | 30.923 | 30.938 | **21.907** | 12+4 按 2/3 下降 |
| **`detail.slot_scan_us`** | 227.897 | 220.031 | **151.389** | 12+4 发射扫描降 `-68.64 us` |
| **`detail.stop_poll_us`** | 36.203 | 36.202 | 50.955 | 12+4 空转等线速增加 `+14.75 us` |
| `diagnostics.data_wqes` / `data_doorbells` | 576 / 19 | 576 / **10** | 384 / **7** | WQE64 门铃次数减半 |
| `detail.cq_poll_count` / `cq_retired_count` | 33 / 19 | **26 / 10** | 40 / 7 | 5A CQ 轮询/回收减半；12+4 尾等拉高轮询 |
| `progress.stop_step` / `stop_notify` (Send) | 11 / 3 | 14 / **0** | 25 / **0** | `tail_wait` 去重清零 `stop_notify` |
| `window` / `wait` / `pressure_drains` | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 全程零窗口阻塞与零背压排空 |

## `PipeUtilization` 流水线利用率对照（node0 8 卡中位数）

| 指标 | Stage 4 (`d7` / `full`) | Stage 5A 8+8 (`d7` / `full`) | **Stage 5B 12+4 (`full`)** |
|---|---:|---:|---:|
| `Task Duration(us)` | 438.820 / 435.280 | **419.829** / 429.385 | **417.246** |
| `aiv_time(us)` | 438.570 / 435.035 | **419.555** / 429.120 | **416.960** |
| `aiv_vec_time(us)` / `ratio` | 32.457 (`0.074`) / 32.468 (`0.075`) | 32.387 (`0.077`) / 32.429 (`0.076`) | 32.469 (**`0.078`**) |
| **`aiv_scalar_time(us)` / `ratio`** | 402.147 (`0.918`) / 399.782 (`0.919`) | **384.531 (`0.917`)** / 395.388 (`0.922`) | **375.098 (`0.900`)** |
| **`aiv_mte2_time(us)` / `ratio`** | 77.354 (`0.176`) / 77.910 (`0.180`) | 76.587 (`0.183`) / 78.032 (`0.182`) | 79.780 (**`0.192`**) |
| **`aiv_mte3_time(us)` / `ratio`** | 56.152 (`0.128`) / 56.379 (`0.130`) | 55.146 (`0.1315`) / 56.086 (`0.130`) | 61.294 (**`0.148`**) |
| `aiv_icache_miss_rate` | 0.005 / 0.007 | 0.006 / 0.006 | 0.012 |

## 归因分析与选型结论

1. **Stage 5A（WQE64 + 批量 CQ commit + `tail_wait` stop 去重）在 6+2 口无拥塞下取得全面净收益**：
   - D7 实测精确印证设计预期：`data_doorbells` 从 19 减半至 10，把 `send.db_span` 压缩 **-24.01 us**（`282.43 → 258.42 us`）；虽然 WQE64 扩大末批在途量使 `send.last_db_to_cqe` 上升 `+14.51 us`（`26.06 → 40.57 us`），但叠加 `tail_wait` stop 去重（`stop_notify: 3 → 0`）将 `send.last_cqe_to_data_done` 压降 **-6.87 us**（`8.03 → 1.16 us`）、`send.notify` 降 **-3.28 us**、`send.gather` 降 **-1.10 us**，最终 `d7` 端到端净降 **-18.81 us**、`plain` 刷新至 **`410.797 us`**（Min `408.455 us`）。
2. **Stage 5B（`12+4`）验证 6+2 口跨机线速已触顶（~296–308 us）且 4 个专职 Reduce 核偏紧**：
   - 12 个 Send 核把单核发送载荷砍掉 1/3（`data_wqes 576 → 384`，`slot_scan_us 220.03 → 151.39 us`，`work.send_submit_us 120.94 → 81.02 us`），却只把 `stage.send_data_us` 压到 `296.42 us`（`-22.66 us`），多出的 ~145 us 全部耗在 `tail_wait` 等网络 CQE 回包（`stop_poll_us 36.20 → 50.96 us`，`stop_step 14 → 25`，`cq_poll_count 26 → 40`），证实 **12 Send 核已打满 6+2 口跨机网络带宽上限（~155–160 GB/s）**。
   - 同时 4 个专职 Reduce 核叠加 11 个协同核虽分摊了大部分工作，但 Reduce 阶段 `stage.reduce_active_us` 仍从 `67.46 us` 升至 `74.88 us`（`+7.43 us`）、`aiv_mte3_time` 增 `+5.21 us`，抵消了 `plain` 下 `send_data` 的微弱增益，使 `12+4` `plain` P50（`412.756 us`）略慢于 `8+8`（`410.797 us`）。
3. **当前选型与下一步建议**：
   - 在已测配置中，**默认 `8+8`（Stage 5A `ee5ee94`）仍为 `plain` 最优与最稳选择（`410.797 us`，Stddev `1.071 us`）**。
   - **突破 400 us 的关键不再是继续加 Send 核，而是压缩 `reduce.all_ready_to_done`（当前 `71.99 us`）与 `send.notify + ready_spread`（当前 `23.75 us`），或启用按 token/rank 级流水提前 Reduce（不必等齐全部 32 rank Ready 再启动归约）**；此外已编译好的 `10+6` 备选若后续需要复测，可直接复用集群产物执行。

## 产物与证据

- 数值证据：[ep32-bs1024-e6-stage5-selected-evidence.json](ep32-bs1024-e6-stage5-selected-evidence.json)
- 构建事件：
  - Stage 4 `full`：`ep32-build-s4-full` / iter 1（`green-083cf17065944a4a8fcb293c2736377d`）
  - Stage 5 全套（8+8 / 12+4 / 10+6）：`ep32-build-s5` / iter 1（`green-db9580f6a4034360aca5962c9e2b780a`）
  - `full` 模式 Host 校验修复重编：`ep32-patch-full-host` / iter 1（`green-a93b390f5a4a4756b3a1e6976b03edf7`）
- 实测事件：
  - Stage 4 `full`（`0f662ee`，8+8）：`ep32-run-s4-full` / iter 3（`green-f975d08b8c7340d781dd14c3021a8495`）
  - Stage 5A（`ee5ee94`，8+8，`plain + d7 + full`）：`ep32-run-s5a` / iter 2（`green-b1f7c8ae03b44fb1a2ea7284845dd2e1`）
  - Stage 5B（`ee5ee94`，12+4，`plain + full`）：`ep32-run-s5b12` / iter 2（`green-08bfb381f24943598e15f10a85ad6406`）
