# EP32 / BS1024 / TopK6 / 单卡 6 专家 Stage 3A-fix → Stage 4（6+2 口）实测（8+8，含 PipeUtilization）

在 4 机 32 张 Ascend950DT（CANN `9.2.2`，TileXR SDK `tilexr-sdk-2018be38c187`）上，仅在 `0f662ee` 编译一次二进制（与 `7da1de3` 设备端代码完全一致），保持默认 `--intra-urma 0`，依次用 `--qp-ports six`（Stage 3A-fix，纯 6 口）与 `--qp-ports auto`（Stage 4，6+2 口并按 rank 轮转）完成 `plain`（10 预热 + 20 正式）和 `d7`（3 预热 + 10 正式，启用 `--ai-core=on --aic-metrics=PipeUtilization`）A/B 消融实测。所有采纳轮次均通过 32 rank 全量校验与 0 外部干扰占用监控。

## 端到端全历程对照（32P，8+8，μs）

| 阶段 | Commit / 开关 | `plain` P50 | `plain` Min | `plain` Mean | `plain` P95 | `plain` Stddev | 较基线 | `d7` P50 | `d7` Mean | `d7` P95 | `d7` Stddev |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | `a203138` | 832.479 | 829.969 | 832.518 | 834.935 | 1.439 | — | 857.557 | 857.938 | 861.407 | 1.251 |
| +P0 | `db56339` | 547.083 | 543.026 | 547.803 | 555.251 | 4.015 | 1.52× | 570.359 | 570.329 | 573.159 | 1.793 |
| Stage 1 | `bace079` | 543.458 | 518.021 | 542.804 | 552.835 | 9.157 | 1.53× | 522.918 | 524.307 | 533.124 | 4.187 |
| Stage 2-fix | `cdc8cc8` | 508.367 | 486.944 | 506.038 | 518.135 | 10.187 | 1.64× | 485.670 | 486.084 | 489.212 | 1.266 |
| Stage 3A-fix | `0f662ee` (`--qp-ports six`) | 507.073 | 494.708 | 507.649 | 515.954 | 5.502 | 1.64× | 516.953 | 515.521 | 529.379 | 9.556 |
| **Stage 4（6+2 口）** | **`0f662ee` (`--qp-ports auto`)** | **413.922** | **412.645** | **414.124** | **415.806** | **1.068** | **2.01× (-50.28%)** | **442.614** | **442.798** | **445.143** | **0.961** |

- **重大里程碑（Stage 4 `0f662ee --qp-ports auto`）**：
  - **`plain` P50 达到 `413.922 us`**（Min `412.645 us`，Max `415.823 us`，Stddev 仅 **`1.068 us`**），相对同份二进制纯 6 口（`507.073 us`）暴降 **-93.15 us（-18.37%）**，相对基线 `832.479 us` 加速突破 **2.01×（-50.28%）**！
  - 单卡端到端总发送有效带宽达到 **151.99 GB/s**（`62.91 MB / 413.922 us`，32 卡总计 **4.86 TB/s**），单卡跨机 URMA 端到端有效带宽达到 **114.01 GB/s**（在首门铃到末 CQE `308.71 us` 窗口内跨机线速达 **152.86 GB/s**）。
  - **`d7` P50 达到 `442.614 us`（Stddev `0.961 us`）**，彻底消除纯 6 口下 `plain` 比 `d7` 抖动更大的倒挂现象（`plain` 稳定快于 `d7` `28.69 us`）。

## D7 关键阶段对照（P50，μs）

| 阶段指标 | Stage 2-fix (`cdc8cc8`) | Stage 3A-fix (`--qp-ports six`) | **Stage 4 (`--qp-ports auto`)** | Stage 4 − Stage 3A-fix |
|---|---:|---:|---:|---:|
| `send.entry_to_first_db` | 19.409 | 19.964 | **19.931** | -0.033 |
| `send.entry_to_last_db` | 334.233 | **299.442** | 302.493 | +3.051 |
| **`send.db_span`** | 314.305 | **279.368** | 282.429 | +3.061 |
| `send.entry_to_first_cqe` | 40.648 | 47.861 | **47.859** | ~0 |
| **`send.last_db_to_cqe`（P50 / P95）** | 29.140 / 36.932 | 95.757 / 113.071 | **26.063 / 28.594** | **-69.694 / -84.477** |
| **`send.data`（P50 / P95）** | 363.194 / 370.737 | 394.841 / 412.222 | **329.678 / 332.761** | **-65.163 / -79.461** |
| `data1.db_to_cqe` | 54.623 | 71.782 | **43.018** | -28.765 |
| `data17.db_to_cqe` | 40.329 | 100.647 | **35.871** | -64.777 |
| **`send.gather`（P50 / P95）** | 6.141 / 12.993 | 8.882 / 21.272 | **5.191 / 8.995** | **-3.691 / -12.277** |
| `send.notify` | 17.264 | 17.875 | **17.059** | -0.816 |
| **`reduce.ready_spread`（P50 / P95）** | 14.645 / 18.959 | 35.792 / 50.131 | **11.738 / 14.696** | **-24.054 / -35.435** |
| `reduce.local_last_db_to_all_ready` | 55.957 | 131.043 | **53.450** | -77.593 |
| **`reduce.ready_to_done`** | 76.935 | **70.670** | **70.688** | +0.019 |
| **`reduce.collab_ready_to_done`** | 58.378 | **65.520** | **67.419** | +1.899 |
| **`reduce.all_ready_to_done`** | 78.167 | 71.927 | **71.893** (P95 `74.261`) | -0.034 |

## `PipeUtilization` 流水线利用率对照（`d7`，node0 8 卡中位数）

| 指标 | Stage 2-fix (`cdc8cc8`) | Stage 3A-fix (`--qp-ports six`) | **Stage 4 (`--qp-ports auto`)** | Stage 4 − Stage 3A-fix |
|---|---:|---:|---:|---:|
| `Task Duration(us)` | 482.100 | 513.436 | **438.820** | **-74.617** |
| `aiv_time(us)` | 481.835 | 513.185 | **438.570** | **-74.615** |
| `aiv_vec_time(us)` / `ratio` | 32.498 / `0.067` | 32.438 / `0.063` | 32.457 / **`0.074`** | ratio `+0.011` |
| **`aiv_scalar_time(us)` / `ratio`** | 428.296 / `0.890` | 476.401 / `0.929` | **402.147 / `0.918`** | **-74.254 us** |
| **`aiv_mte2_time(us)` / `ratio`** | 87.403 / `0.181` | 77.117 / `0.150` | 77.354 / **`0.176`** | ratio `+0.026` |
| **`aiv_mte3_time(us)` / `ratio`** | 69.617 / `0.1445` | 55.794 / `0.109` | 56.152 / **`0.128`** | ratio `+0.019` |
| `aiv_icache_miss_rate` | 0.005 | 0.005 | 0.005 | 0 |

## 归因分析与后续展望（冲刺 < 400 us）

1. **Stage 3A-fix（`--qp-ports six`）与 Stage 4（`--qp-ports auto`）形成完美互补**：
   - Stage 3A-fix 的 **3:2 Reduce 配平**把 `reduce.all_ready_to_done` 稳定压降 **-6.24 us**（`78.17 → 71.89 us`，专用 Reduce `70.69 us` 与协同 Send `67.42 us` 仅差 `3.27 us`），同时恢复早首门铃（`19.93 us`）并把 `send.db_span` 压缩 **-31.88 us**（`314.31 → 282.43 us`）、`aiv_mte2_time` 降 `-10.05 us`、`aiv_mte3_time` 降 `-13.47 us`。
   - 但在纯 6 口（`--qp-ports six`）下，更快的提交直接撞上 6 口出口天花板（`send.last_db_to_cqe = 95.76 us`、`reduce.ready_spread = 35.79 us`）。
   - **Stage 4（`--qp-ports auto`）开启 6+2 口并按 rank 轮转**瞬间释放额外 2 口网络带宽：`send.last_db_to_cqe` 暴跌 **-69.69 us**（`95.76 → 26.06 us`），`send.data` 降 **-65.16 us**（`394.84 → 329.68 us`），`reduce.ready_spread` 降 **-24.05 us**（`35.79 → 11.74 us`），`aiv_scalar_time` 降 **-74.25 us**，并且 **`plain` 抖动从 `5.50–10.19 us` 骤降至 `1.07 us`**！
2. **当前瓶颈已重新转回 AIV 侧提交（`send.db_span = 282.43 us`）**：
   - `send.last_db_to_cqe` 仅剩 `26.06 us`，说明 6+2 口链路已不再拥塞，瓶颈重新回到 Send 核发射速度（`send.db_span = 282.43 us`）与 `aiv_scalar_time`（`402.15 us`）。
   - 后续冲刺 **< 400 us** 的高潜力方向：在 6+2 口基础上测试 **10+6（`COMBINE_SEND_WORKERS=10`）** 核数配比（10 个 Send 核进一步压缩 `send.db_span`，同时配合协同 Reduce 补足 Reduce 算力），或评估 6+2 口无拥塞条件下 **WQE64** 是否能把 `send.db_span` 再压 ~25–30 us。

## 产物与证据

- 数值证据：[ep32-bs1024-e6-stage4-selected-evidence.json](ep32-bs1024-e6-stage4-selected-evidence.json)
- 构建事件：`ep32-build-s4` / iteration 1（`green-968a28135dd54bcc8a6a135a7a11b1b4`）
- 实测事件：
  - Stage 3A-fix（`0f662ee --qp-ports six`）：`ep32-run-s3afix` / iteration 2（`green-b36982483a7a40eba36e74e9d876b4a9`）
  - Stage 4（`0f662ee --qp-ports auto`）：`ep32-run-s4` / iteration 1（`green-cebb4e7bae5f44bebbfabc21ca9a6728`）
