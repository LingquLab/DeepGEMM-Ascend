# EP32 / BS1024 / TopK6 / 单卡 6 专家 Stage 2-fix → Stage 3A → Stage 3B 实测（8+8，含 PipeUtilization）

在 4 机 32 张 Ascend950DT（CANN `9.2.2`，TileXR SDK `tilexr-sdk-2018be38c187`）上，沿固定 EP32 / BS1024 / TopK6 / 单卡 6 专家 / 8+8 负载依次实测 **Stage 2-fix（`cdc8cc8`）**、**Stage 3A（`36481b5 --intra-urma 0`，与 `a5388b2` 设备二进制完全等价）** 与 **Stage 3B（`36481b5 --intra-urma 1`，复用同一份已编译二进制）** 的 `plain`（10 预热 + 20 正式）和 `d7`（3 预热 + 10 正式，启用 `--ai-core=on --aic-metrics=PipeUtilization`）。所有采纳轮次均通过 32 rank 全量正确性校验与内置占用监控（0 外部干扰）。

## 端到端性能总览（32P，8+8，μs）

| 阶段 | Commit / 开关 | `plain` P50 | `plain` Min | `plain` Mean | `plain` P95 | `plain` Stddev | `d7` P50 | `d7` Mean | `d7` P95 | `d7` Stddev |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | `a203138` | 832.479 | 829.969 | 832.518 | 834.935 | 1.439 | 857.557 | 857.938 | 861.407 | 1.251 |
| Stage 1 | `bace079` | 543.458 | 518.021 | 542.804 | 552.835 | 9.157 | 522.918 | 524.307 | 533.124 | 4.187 |
| Stage 2 | `be27228` | 563.475 | 544.026 | 561.481 | 573.104 | 8.699 | 547.890 | 548.755 | 553.716 | 2.125 |
| **Stage 2-fix** | **`cdc8cc8`** | **508.367** | **486.944** | **506.038** | **518.135** | 10.187 | **485.670** | **486.084** | **489.212** | **1.266** |
| Stage 3A | `36481b5` (`--intra-urma 0`) | 509.634 | 497.278 | 509.107 | 518.564 | 6.326 | 513.893 | 513.127 | 517.878 | 3.889 |
| Stage 3B | `36481b5` (`--intra-urma 1`) | 543.993 | 538.316 | 543.784 | 549.580 | 3.402 | 548.279 | 548.692 | 553.192 | 3.825 |

- **当前最佳版本为 Stage 2-fix（`cdc8cc8`）**：`d7` P50 首次跌破 500 us 达到 **485.670 us**（Stddev `1.266 us`，较 Stage 1 降 **-37.25 us**，较原 Stage 2 降 **-62.22 us**）；`plain` P50 **508.367 us**（Min **486.944 us**，较 Stage 1 降 **-35.09 us**，较基线 `832.479 us` 累计加速 **1.64× / -38.93%**）。
- 注：Stage 2-fix 与 Stage 3A 的首次尝试均因外部作业短暂介入被占用监控判废并舍弃；重跑及 Stage 3B 均在干净窗口一次通过。

## D7 关键阶段指标对照（P50，μs）

| 阶段指标 | Stage 1 (`bace079`) | **Stage 2-fix (`cdc8cc8`)** | Stage 3A (`--intra-urma 0`) | Stage 3B (`--intra-urma 1`) |
|---|---:|---:|---:|---:|
| `send.entry_to_first_wqe` | 17.360 | **17.283** | 28.169 | 27.807 |
| `send.entry_to_first_db` | 19.508 | **19.409** | 30.383 | 30.014 |
| `send.entry_to_last_db` | 333.859 | 334.233 | **280.560** | 295.841 |
| **`send.db_span`** | 314.004 | 314.305 | **250.172** | 265.786 |
| `send.entry_to_first_cqe` | 40.618 | **40.648** | 284.889 | 300.224 |
| `data0.db_to_poll` | 20.684 | **20.842** | 254.137 | 269.767 |
| **`send.last_db_to_cqe`** | 29.616 | **29.140** | 108.219 | 124.152 |
| **`send.data`** | 363.997 | **363.194** | 388.637 | 420.162 |
| `send.gather` (P50 / P95) | 6.226 / 15.176 | **6.141 / 12.993** | 6.671 / 17.265 | 6.634 / 16.059 |
| `send.notify` | 18.078 | **17.264** | 17.546 | 18.144 |
| `reduce.ready_spread` | 16.787 | **14.645** | 19.144 | 20.484 |
| **`reduce.ready_to_done`** | 109.396 | **76.935** | 77.067 | 77.054 |
| **`reduce.collab_ready_to_done`** | — | **58.378** | 58.479 | **56.227** |
| **`reduce.all_ready_to_done`** | — (`= 109.40`) | **78.167** (P95 `80.312`) | 78.377 | 78.291 |
| `remote.*` 样本数 | 61440 | 61440 | 61440 | **79360**（含同机 7 peers） |

## `PipeUtilization` 流水线利用率对照（`d7`，node0 8 卡中位数）

| 指标 | Stage 1 (`bace079`) | **Stage 2-fix (`cdc8cc8`)** | Stage 3A (`--intra-urma 0`) | Stage 3B (`--intra-urma 1`) |
|---|---:|---:|---:|---:|
| `Task Duration(us)` | 516.752 | **482.100** | 509.327 | 544.501 |
| `aiv_time(us)` | 516.460 | **481.835** | 509.090 | 544.240 |
| `aiv_vec_time(us)` / `ratio` | 32.352 / `0.063` | 32.498 / **`0.067`** | 32.381 / `0.064` | 32.382 / `0.059` |
| **`aiv_scalar_time(us)` / `ratio`** | 454.775 / `0.880` | **428.296 / `0.890`** | 473.507 / `0.930` | 509.717 / `0.937` |
| **`aiv_mte2_time(us)` / `ratio`** | 87.431 / `0.168` | 87.403 / `0.181` | **76.774 / `0.152`** | **56.627 / `0.104`** |
| **`aiv_mte3_time(us)` / `ratio`** | 69.843 / `0.1335` | 69.617 / `0.1445` | **55.507 / `0.109`** | **18.018 / `0.033`** |
| `aiv_icache_miss_rate` | 0.009 | 0.005 | 0.005 | 0.005 |

## 归因结论与建议

1. **Stage 2-fix（`cdc8cc8`）彻底兑现协同 Reduce 收益**：`reduce.collab_ready_to_done`（`58.38 us`）早于专用 Reduce 核（`76.94 us`）18.56 us 收工，全核 `reduce.all_ready_to_done` 压至 **78.17 us**（较 Stage 1 `109.40 us` 净降 **-31.23 us**）；`S0` 移出 Reduce 负载后，`aiv_scalar_time` 降 **-26.48 us**，端到端 `d7` 净赚 **-37.25 us**、`plain` 净赚 **-35.09 us**。
2. **Stage 3A（`36481b5 --intra-urma 0`）把提交压快 64 us，但暴露跨机 URMA 排空成为新瓶颈**：
   - `send.db_span` 骤降 **-64.13 us**（`314.30 → 250.17 us`），`aiv_mte2_time` 降 **-10.63 us**，`aiv_mte3_time` 降 **-14.11 us**；
   - 但首门铃延迟 **+10.97 us**（`send.entry_to_first_db: 19.41 → 30.38 us`）且提交期全程未轮询 CQE（`send.entry_to_first_cqe = 284.89 us`，`send.last_db_to_cqe` 飙至 **108.22 us**），导致跨机 URMA 排空时间由 `343.42 us`（`137.4 GB/s`）拉长至 `358.50 us`（`131.6 GB/s`），`send.data` 反升 **+25.44 us**（`363.19 → 388.64 us`），`aiv_scalar_time` 升 **+45.21 us**，`d7` 回退 **+28.22 us**。
3. **Stage 3B（`36481b5 --intra-urma 1`）证实 TileXR 支持同机 UDMA，但应维持默认 `--intra-urma 0`**：
   - 同机 7 个 peer 全部成功走 UDMA（`remote.*` 样本数 `61440 → 79360`，32 rank PASS），AIV MTE 大幅卸载（`aiv_mte3_time: 55.51 → 18.02 us` / 占比 `3.3%`，`aiv_mte2_time: 76.77 → 56.63 us`）；
   - 但将同机 `13.76 MB/rank` 流量并入已打满的 URMA 出口（URMA 总量 `+29.2%` 至 `60.95 MB/rank`）使 `send.data` 再增 **+31.53 us**（`388.64 → 420.16 us`），端到端 `plain` 与 `d7` 均回退 **+34.4 us**（`543.99` / `548.28 us`）。应固定默认 `--intra-urma 0`，让同机 MTE 继续与跨机 URMA 免费并行。
4. **下一步优化方向**：以 `cdc8cc8` 为基线保持早首门铃（`~19.4 us`）与在途 CQE 回收，并重点排查 `cdc8cc8` 上 `plain`（`508.37 us`，Stddev `10.19 us`）较 `d7`（`485.67 us`，Stddev `1.27 us`）多出 ~22 us 抖动的原因。

## 产物与证据

- 数值证据：[ep32-bs1024-e6-stage23-selected-evidence.json](ep32-bs1024-e6-stage23-selected-evidence.json)
- 构建事件：`ep32-build-stage23` / iteration 1（`green-77cff43d17fd469e806cb1ce9aeaf782`）
- 实测事件：
  - Stage 2-fix（`cdc8cc8`）：`ep32-run-s2fix` / iteration 2（`green-45f581ab24d94dfba853fcddef0d1208`）
  - Stage 3A（`36481b5 --intra-urma 0`）：`ep32-run-s3a` / iteration 2（`green-be891fca896b46c8ae86ec1706b7b422`）
  - Stage 3B（`36481b5 --intra-urma 1`）：`ep32-run-s3b` / iteration 1（`green-e6e1f3fbe6724ea79d9f8b7e5796ed88`）
