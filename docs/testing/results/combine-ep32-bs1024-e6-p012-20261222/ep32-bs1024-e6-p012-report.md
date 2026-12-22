# EP32 / BS1024 / TopK6 / 单卡 6 专家 P0→P1→P2 递增消融实测（8+8）

在 4 机 32 张 Ascend950DT（CANN `9.2.2`，TileXR SDK `tilexr-sdk-2018be38c187`）上，按同一负载与统计口径依次叠加测试 `db56339`（P0）、`9ef7396`（P0+P1）和 `7acc102`（P0+P1+P2）的 `plain` 与 `d7`（8+8 核数），并与基线 `a203138` 对比。所有被采纳轮次均通过 32 rank 全量正确性校验与内置占用监控（0 外部干扰）。

## 负载与统计口径

- 负载：EP32（`nnodes=4`），单卡 6 专家（`num_experts=192`，每卡 48 个 routed block），BS1024/rank（全局 32768 token），TopK6，H5120，BF16，Shared=0，RMS 关，16 AIV（8 Send + 8 Reduce），WQE32，全宽归约，逐轮时钟对齐（`clock-align-mode=each`）。
- 采样：`plain` 为 10 轮预热 + 20 轮正式；`d7` 为 3 轮预热 + 10 轮正式。按精确 Combine 入口名筛选，丢弃预热后取每轮 32 rank 最大 `msprof Task Duration(us)` 计算 P50 / Mean / P95 / Stddev。
- 注：P0 首次尝试（`ep32-run-p0` iteration 1）在 `plain` 期间检测到外部 8 进程短暂介入（`foreign_pid_count=8`），已被占用监控自动判废并舍弃；重测（iteration 2）及 P0+P1、P0+P1+P2 均在干净窗口一次通过。

## 递增消融总览（μs）

| 阶段 | Commit | `plain` P50 | `plain` Mean | `plain` P95 | `plain` Stddev | 较基线 | 较上一步 | `d7` P50 | `d7` Mean | `d7` P95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | `a203138` | 832.479 | 832.518 | 834.935 | 1.439 | — | — | 857.557 | 857.938 | 861.407 |
| **+P0** | `db56339` | **547.083** | **547.803** | **555.251** | 4.015 | **-34.28% (1.52×)** | **-285.396** | **570.359** | **570.329** | **573.159** |
| +P0+P1 | `9ef7396` | 569.212 | 569.771 | 572.033 | 1.494 | -31.62% (1.46×) | +22.129 (+4.04%) | 601.208 | 601.006 | 604.575 |
| +P0+P1+P2 | `7acc102` | 569.450 | 569.504 | 571.766 | 1.031 | -31.60% (1.46×) | +0.238 (+0.04%) | 597.448 | 597.506 | 599.789 |

- **最快版本为 P0（`db56339`）**：`plain` P50 **547.083 us**，单卡总发送有效带宽约 **115.00 GB/s**（`62.91 MB / 547.083 us`），跨机 URMA 单向有效带宽约 **86.25 GB/s**（`47.19 MB / 547.083 us`）。

## D7 关键阶段对照（P50，μs）

| 阶段指标 | Baseline (`a203138`) | +P0 (`db56339`) | +P0+P1 (`9ef7396`) | +P0+P1+P2 (`7acc102`) |
|---|---:|---:|---:|---:|
| `send.init` / `send.peers` | 6.592 / 1.960 | 6.689 / 2.087 | 6.527 / 1.872 | 6.633 / 1.936 |
| **`send.data`** | 668.700 | **374.975** | 445.808 | 445.865 |
| `send.first_wqe_to_db` | 25.052 | 12.543 | **3.867** | **3.794** |
| **`send.db_span`** | 599.320 | **313.426** | 393.465 | 394.478 |
| `data0.db_to_poll` / `data0.db_to_cqe` | 13.935 / 55.477 | **7.819** / 57.448 | 55.707 / 56.124 | 55.998 / 56.418 |
| `data1.db_to_cqe` | 37.733 | 63.913 | 98.741 | 98.895 |
| `send.last_db_to_cqe` | 21.313 | 27.710 | 27.183 | 27.038 |
| `send.gather`（P50 / P95） | 12.497 / 42.385 | 11.427 / 42.348 | 5.615 / **11.140** | **5.356** / 12.443 |
| `send.gather_to_ready_db` | 12.588 | 7.311 | 3.930 | **3.835** |
| `send.notify` | 24.922 | 20.085 | **18.320** | 18.334 |
| **`reduce.ready_spread`** | 37.337 | 53.255 | 11.698 | **11.247** |
| `reduce.local_last_db_to_all_ready` | 69.052 | 83.979 | 59.928 | **58.540** |
| `remote.ready_db_to_all_ready` | 26.333 | 44.830 | 12.523 | **11.780** |
| **`reduce.ready_to_done`** | 114.996 | 108.935 | 110.055 | **107.843** |
| `reduce.active_per_token` | 0.875 | 0.829 | 0.836 | **0.819** |

## 消融归因与后续建议

1. **P0（`db56339`）收益巨大且干净**：并行化 32-rank `StopSignals::full()` + 降低热路径 Stop/DDR 屏障频率直接把 `send.data` 压降 `293.73 us`（`668.70 -> 374.97 us`），`kReduceTokensPerStep` 提至 32 使 `reduce.ready_to_done` 降 `6.06 us`，端到端 `plain` P50 降 **285.40 us（-34.28%）**。
2. **P1（`9ef7396`）存在明显的正负抵消，导致净回退 +22.13 us（d7 +30.85 us）**：
   - 正收益项全部兑现：`send.gather` P95 从 `42.35` 压到 `11.14 us`，`reduce.ready_spread` 从 `53.26` 压到 `11.70 us`，`remote.ready_db_to_all_ready` 从 `44.83` 压到 `12.52 us`，`send.gather_to_ready_db` 从 `7.31` 压到 `3.93 us`，`send.first_wqe_to_db` 从 `12.54` 压到 `3.87 us`，且 `last_source` 均匀分布到各 rank。
   - 负开销项集中在 `send.data`（`374.97 -> 445.81 us`，**+70.83 us**；`send.db_span` `+80.04 us`；`data0.db_to_poll` `7.82 -> 55.71 us`；`data1.db_to_cqe` `63.91 -> 98.74 us`）。主要嫌疑在于：跨步 `row_partition()` 导致 `prepare_rows()` 每块搬运整块 128 行（2560 B vs 原 320 B）、URMA+MTE 两遍扫描 `row_desc` 与非连续行访问，以及 `kPollEveryBlocks=8` 延后 CQE 轮询回收。
3. **P2（`7acc102`）在 Reduce 侧有稳定小幅收益**：`reduce.ready_to_done` 从 `110.05` 降至 `107.84 us`（`-2.21 us`），`active_per_token` 降至 `0.819 us/token`，`d7` P50 从 `601.21` 降至 `597.45 us`（`-3.76 us`），`plain` Stddev 收窄至 `1.03 us`；由于端到端瓶颈仍被 P1 的 `send.data` 主导，`plain` P50 几乎持平（`569.21 -> 569.45 us`）。
4. **建议下一步**：拆分 P1，保留其纯正收益项（`CachedPeer` 缓存 `ctrl_base` + URMA-first Ready + `DataDone` bitmap + 首批 `kFirstWqeBatch=8`）叠加到 P0+P2 上，回退或重设计导致 `send.data +71 us` 的跨步全块搬运 / 双遍扫描 / `kPollEveryBlocks=8`。

## 产物哈希与 HAPI 证据

- 数值证据：[ep32-bs1024-e6-p012-selected-evidence.json](ep32-bs1024-e6-p012-selected-evidence.json)
- 构建事件：`ep32-build-3commits` / iteration 3（`green-a30721ff617249dcae90783e0d7a3318`）
- 实测事件：
  - P0（`db56339`）：`ep32-run-p0` / iteration 2（`green-57281c33a3d142ef89003167e300ed99`）
  - P0+P1（`9ef7396`）：`ep32-run-p1` / iteration 1（`green-8c093991f572419abb9d357ad90e6f55`）
  - P0+P1+P2（`7acc102`）：`ep32-run-p2` / iteration 1（`green-642a1d1654e840f79b6ef8ec9021b873`）
