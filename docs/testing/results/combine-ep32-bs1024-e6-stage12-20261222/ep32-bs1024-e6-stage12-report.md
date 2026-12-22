# EP32 / BS1024 / TopK6 / 单卡 6 专家 Stage 1 → Stage 2 递增消融实测（8+8，含 PipeUtilization）

在 4 机 32 张 Ascend950DT（CANN `9.2.2`，TileXR SDK `tilexr-sdk-2018be38c187`）上，沿固定 EP32 / BS1024 / TopK6 / 单卡 6 专家 / 8+8 负载依次叠加实测 Stage 1（`bace079`：P1-clean 修正 + Send 流水线二次解堵）与 Stage 2（`be27228`：+16 AIV 协同 Reduce）的 `plain` 与 `d7`（启用 `--ai-core=on --aic-metrics=PipeUtilization`）。所有采纳轮次均通过 32 rank 全量正确性校验与内置占用监控（0 外部干扰）。

## 负载与采样口径

- 负载：EP32（`nnodes=4`），单卡 6 专家（`num_experts=192`，48 routed blocks/rank），BS1024/rank，TopK6，H5120，BF16，Shared=0，RMS 关，16 AIV（8 Send + 8 Reduce），WQE32，全宽归约，逐轮时钟对齐（`clock-align-mode=each`）。
- 采样：`plain` 为 10 预热 + 20 正式；`d7` 为 3 预热 + 10 正式且附带 `--ai-core=on --aic-metrics=PipeUtilization`。按精确 Combine 入口名筛选，丢弃预热后取每轮 32 rank 最大 `msprof Task Duration(us)` 统计 P50 / Mean / P95 / Stddev。
- 注：Stage 1 前两次尝试（`ep32-run-s1` iteration 1、2）在 `plain` 期间检测到外部 8 机作业并发占用（iteration 2 记录 `foreign_pid_count=16`），均被内置占用监控自动判废；随后在干净窗口（iteration 3）与 Stage 2（iteration 1）均一次通过。

## 端到端递增对照（μs）

| 阶段 | Commit | `plain` P50 | `plain` Min | `plain` Mean | `plain` P95 | `plain` Stddev | `d7` P50 | `d7` Mean | `d7` P95 | `d7` Stddev |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | `a203138` | 832.479 | 829.969 | 832.518 | 834.935 | 1.439 | 857.557 | 857.938 | 861.407 | 1.251 |
| +P0 | `db56339` | 547.083 | 543.026 | 547.803 | 555.251 | 4.015 | 570.359 | 570.329 | 573.159 | 1.793 |
| +P0+P1 | `9ef7396` | 569.212 | 567.786 | 569.771 | 572.033 | 1.494 | 601.208 | 601.006 | 604.575 | 1.608 |
| +P0+P1+P2 | `7acc102` | 569.450 | 567.287 | 569.504 | 571.766 | 1.031 | 597.448 | 597.506 | 599.789 | 1.451 |
| **Stage 1（P1-clean + Send 解堵）** | **`bace079`** | **543.458** | **518.021** | **542.804** | **552.835** | 9.157 | **522.918** | **524.307** | **533.124** | 4.187 |
| Stage 2（+16 AIV 协同 Reduce） | `be27228` | 563.475 | 544.026 | 561.481 | 573.104 | 8.699 | 547.890 | 548.755 | 553.716 | 2.125 |

- **最快版本为 Stage 1（`bace079`）**：`d7` P50 降至 **522.918 us**（较 P0 降 **-47.44 us / -8.32%**，较 P0+P1+P2 降 **-74.53 us**）；`plain` P50 **543.458 us**（Min **518.021 us**，较基线 `832.479 us` 加速 **1.53× / -34.72%**）。
- **Stage 2（`be27228`）端到端回退**：较 Stage 1，`plain` P50 **+20.02 us**，`d7` P50 **+24.97 us**。

## D7 关键阶段对照（P50，μs）

| 阶段指标 | +P0 (`db56339`) | +P0+P1+P2 (`7acc102`) | Stage 1 (`bace079`) | Stage 2 (`be27228`) | Stage 2 − Stage 1 |
|---|---:|---:|---:|---:|---:|
| **`send.data`** | 374.975 | 445.865 | **363.997** | 364.542 | +0.545 |
| **`send.db_span`** | 313.426 | 394.478 | **314.004** | 314.210 | +0.206 |
| `send.first_wqe_to_db` | 12.543 | 3.794 | **2.145** | 2.338 | +0.193 |
| `data0.db_to_poll` / `db_to_cqe` | 7.819 / 57.448 | 55.998 / 56.418 | **20.684 / 21.105** | 20.675 / 21.072 | ~0 |
| `data1.db_to_cqe` | 63.913 | 98.895 | **54.606** | 54.633 | +0.027 |
| **`send.last_cqe_to_data_done`** | — | — | **7.962** (P95 `8.573`) | 8.027 (P95 `8.612`) | +0.065 |
| **`send.gather`（P50 / P95）** | 11.427 / 42.348 | 5.356 / 12.443 | **6.226 / 15.176** | 6.253 / 15.173 | ~0 |
| `send.notify` | 20.085 | 18.334 | 18.078 | **17.157** | -0.921 |
| `send.gather_to_ready_db` | 7.311 | 3.835 | **3.757** | 3.857 | +0.100 |
| **`reduce.ready_spread`** | 53.255 | 11.247 | **16.787** | **16.260** | -0.527 |
| `remote.ready_db_to_all_ready` | 44.830 | 11.780 | 15.356 | **13.888** | -1.468 |
| **`reduce.ready_to_done`** | 108.935 | 107.843 | 109.396 | **56.502** | **-52.894** |
| **`reduce.all_ready_to_done`** | — | — | — (`= 109.396`) | **94.458** (P95 `101.546`) | **-14.938** |
| `reduce.active_per_token` | 0.829 | 0.819 | 0.828 | 0.834 | +0.006 |

## `PipeUtilization` 流水线利用率对照（`d7`，正式轮次中位数）

| 指标 | Baseline (`a203138`, rank0) | Stage 1 (`bace079`, rank0) | Stage 1 (`bace079`, node0 8卡) | Stage 2 (`be27228`, rank0) | Stage 2 (`be27228`, node0 8卡) |
|---|---:|---:|---:|---:|---:|
| `Task Duration(us)` | 851.721 | **516.339** | **516.752** | 545.931 | 538.455 |
| `aiv_time(us)` | 851.420 | **516.085** | **516.460** | 545.665 | 538.175 |
| `aiv_vec_time(us)` / **`ratio`** | 34.637 / `0.041` | 32.344 / **`0.063`** | 32.352 / **`0.063`** | 32.416 / `0.059` | 32.438 / `0.060` |
| `aiv_scalar_time(us)` / **`ratio`** | 806.156 / `0.947` | **443.969 / `0.860`** | **454.775 / `0.880`** | 492.855 / `0.903` | 495.029 / **`0.921`** |
| `aiv_mte2_time(us)` / **`ratio`** | 88.776 / `0.104` | **86.929 / `0.168`** | **87.431 / `0.168`** | 93.177 / `0.170` | 93.414 / **`0.172`** |
| `aiv_mte3_time(us)` / **`ratio`** | 65.276 / `0.077` | **64.814 / `0.125`** | **69.843 / `0.1335`** | 64.651 / `0.1185` | 69.897 / `0.129` |
| `aiv_icache_miss_rate` | 0.005 | 0.009 | 0.009 | 0.005 | 0.005 |

## 归因分析与后续建议

1. **Stage 1（`bace079`）全面消除 P1 回退并进一步压低 Send 尾部**：
   - `send.data` 从 `445.81 us` 回落至 **`364.00 us`**（较 P0 还降 `-10.98 us`），`send.db_span` 回到 `314.00 us`，`data0.db_to_cqe` 降至 `21.11 us`、`data1.db_to_cqe` 降至 `54.61 us`、`send.first_wqe_to_db` 降至 `2.15 us`。
   - 保留 P1 均衡与通知收益：`send.gather` P95 `42.35 → 15.18 us`，`reduce.ready_spread` `53.26 → 16.79 us`，`send.last_cqe_to_data_done` 仅 `7.96 us`。
   - `PipeUtilization` 验证标量占比明显改善：`aiv_scalar_ratio` 从基线 `0.947` 降至 `0.860–0.880`，`mte2_ratio` 升至 `0.168`、`mte3_ratio` 升至 `0.125–0.134`。
   - 另观察到 Stage 1 / Stage 2 的 `plain` P50 均较 `d7` 高约 15–20 us 且 `plain` Stddev 扩大至 `8.7–9.2 us`（而 Stage 1 `plain` Min 可达 `518.02 us`），需关注无打点紧凑循环下 8 Send 核同步冲击 URMA doorbell/CQ/DDR 引起的抖动。
2. **Stage 2（`be27228`）16 核协同 Reduce 端到端反升 `+25 us` 的三处代码级根因**：
   - **`S0` 的 `advance_finish()` 被串行阻塞在 `reduced` 之后**（`engine.hpp`）：`if (id == 0u && !failed && notified && reduced && advance_finish())` 使 `S0` 先去处理 64 个 token，直到 `reduced=true` 后才开始扫描 `DEnd` + 48 个 `block_free` slot（受 `kLookahead=4` 限制需走 12 轮完整 `step()`，每轮附加 `StopSite::step`、`scan_errors` 与 `all_ready`），相比 Stage 1 将 `advance_finish()` 与 109 us Reduce 并行隐藏，额外引入 ~25–35 us 纯标量尾巴。
   - **50/50 静态均分不匹配启动时差**：专用 8 个 Reduce AIV 在 `56.50 us` 完成后空等，而 Send AIV 必须等待 `notified && io.drained()`（比 `all_ready` 晚 ~25–40 us）才进入 Reduce，导致 `reduce.all_ready_to_done` 仍达 `94.46 us`（P95 `101.55 us`），比专用 Reduce 核晚 ~38 us。
   - **Send AIV 缺少 `prepare_plans()` 预编译**：Send AIV 进 `reduce()` 时 `all_ready()` 已就绪（`planned == 0`），64 个 token 全部在热路径冷读 GM `resolve_token()`，叠加 16 核并发读 HBM 使 `aiv_scalar_time` 上升 **+40.25 us**（`454.78 → 495.03 us`，`aiv_scalar_ratio 0.880 → 0.921`），`aiv_mte2_time` 增加 `+5.98 us`。
3. **后续建议**：
   - 将 `S0` 移出 Reduce 负载（或解除 `advance_finish()` 对 `reduced` 的门控，并取消 `advance_finish()` 内的 `kLookahead=4` 步长上限）；
   - 将 50/50 均分改为非对称切分（如专用 Reduce 拿 70%–75% token）或基于原子游标的动态分片，消除专用 Reduce 核 38 us 空等；
   - 避免 Send AIV 热路径冷读 `resolve_token()`（例如由专用 Reduce 核在等待期代算共享 plan 或做轻量预取）。

## 产物与证据

- 数值证据：[ep32-bs1024-e6-stage12-selected-evidence.json](ep32-bs1024-e6-stage12-selected-evidence.json)
- 构建事件：`ep32-build-stage12` / iteration 3（`green-234cc537f8114465add5b5a433e1ac55`）
- 实测事件：
  - Stage 1（`bace079`）：`ep32-run-s1` / iteration 3（`green-1489d8821e2f422bb60580f5a7326a74`）
  - Stage 2（`be27228`）：`ep32-run-s2` / iteration 1（`green-e9beb90997c74ff3a87de347182b5a86`）
