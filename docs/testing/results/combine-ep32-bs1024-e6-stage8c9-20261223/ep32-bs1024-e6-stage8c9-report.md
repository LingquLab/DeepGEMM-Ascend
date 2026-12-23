# EP32 / BS1024 / TopK6 / 单卡 6 专家 Stage 8C → Stage 14D（`edadd20` 32-AIV 新纪录 325.4 μs / Min 321.7 μs / 2.56× / 6.19 TB/s）全系列消融实测

在单 64P 超节点/机柜内的同组 4 机 32 张 Ascend950DT（CANN `9.2.2`，TileXR SDK `tilexr-sdk-2018be38c187`）上，固定 `8+8`（`COMBINE_SEND_WORKERS=0`，`--qp-ports auto --intra-urma 0`，EP32 / BS1024 / TopK6 / E6 / H5120 / BF16 / 16 AIV），系统完成 Stage 8C（`3ff84b7`）→ Stage 13C（`d1fe89d`）共 16 个提交的同节点对照实测（`plain` 10 预热 + 20 正式，`d7`/`full` 3 预热 + 10 正式，全部通过内置 1 Hz `occupancy` 零外部进程校验）。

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
| Stage 9D | `b7da4bb` (`8+8`) | 在 `3ff84b7` 错峰 5:4 Reduce（`S0=0`）上叠加 L2 cache hints + SIMT Ready 轮询（`trace/d7` 自动回退） | 32/32 PASS | 362.195 | 360.107 | 362.774 | 365.831 | 367.320 | 1.955 | -5.593 (-1.52%) | 2.30× (-56.49%) |
| Stage 9D (`12+4`) | `b7da4bb` (`12+4`) | `COMBINE_SEND_WORKERS=12`（12 Send + 4 Reduce，5:4 切分为 80/64/`S0=0`） | 32/32 PASS | 367.522 | 365.533 | 367.635 | 369.077 | 371.840 | 1.266 | -0.266（较 `8+8` `+5.327`） | 2.27× (-55.85%) |
| Stage 10A | `225c757` (`8+8`) | 非阻塞 2D Ring 聚簇（`simt_build_send_batch_vf` UB 计数排序）+ 去流中 `STRONG_ORDER`（修复 `b217991` `__simt_callee__` 编译错误） | 32/32 PASS | 416.005 | 410.434 | 418.662 | 430.224 | 433.154 | 6.507 | +48.218（较 `b7da4bb` **`+53.810`**） | 2.00× (-50.03%) |
| Stage 10B | `bbb61d2` (`8+8`) | 移除 Ring 排序，保留 unsignaled 中间批，新增 1-warp SIMT `vf_probe_batch` | 32/32 PASS | 360.118 | 357.803 | 360.224 | 363.265 | 364.195 | 1.739 | -7.669（较 `b7da4bb` `-2.077`） | 2.31× (-56.74%) |
| Stage 10C | `d3ec7d5` (`8+8`) | 纯 `vf_probe_batch` + 恢复每批 `ordered_cqe`（去除 unsignaled 中间批）+ `full` 补齐 D7/6+2 口分平面统计 | 32/32 PASS | 354.743 | 352.494 | 355.616 | 359.478 | 362.335 | 2.383 | -13.044（较 `bbb61d2` `-5.375` / 较 `b7da4bb` `-7.452`） | 2.35× (-57.39%) |
| Stage 11 | `72df99e` (`8+8`) | Peer-Sharded Send（3 远端 peer/QP）+ 尾部融合 Ready（修复 `8aadc66` `__ubuf__ SimtMteJob` 逐字段拷贝） | 32/32 PASS | 362.075 | 359.752 | 362.392 | 365.154 | 366.764 | 1.630 | -5.713（较 `d3ec7d5` **`+7.332`**） | 2.30× (-56.51%) |
| Stage 11B | `d707bf8` (`8+8`) | 512T 零溢出 Peer VF + 1-block ramp-up + 即时 15 核均分 Reduce | 32/32 PASS | 360.875 | 357.938 | 361.472 | 366.455 | 367.443 | 2.441 | -6.913（较 `72df99e` `-1.200` / 较 `d3ec7d5` **`+6.132`**） | 2.31× (-56.65%) |
| Stage 12 | `6f9fc25` (`8+8`) | 基于 Stage 10C 恢复基线叠加 64-slot OOO SIMT 组批 + pre-DEnd 非回绕延后 MTE | 32/32 PASS | 355.756 | 353.124 | 356.058 | 359.013 | 361.969 | 1.943 | -12.031（较 `d3ec7d5` `+1.013`，P95/Max/Stddev 更优） | 2.34× (-57.27%) |
| Stage 13A+13B | `91fca99` (`8+8`) | 13:9 Reduce + `tail_wait` 单次预建 S1..S7 plan + 1-block ramp + self-Ready gate + 空闲 backoff（3000/500 cycles） | 32/32 PASS | 364.943 | 362.377 | 365.292 | 368.207 | 368.587 | 1.601 | -2.845（较 `d3ec7d5` **`+10.200`**） | 2.28× (-56.16%) |
| Stage 13C | `d1fe89d` (`8+8`) | 9:8 Reduce（72/64）+ `tail_wait` 单次预建 S1..S7 plan（移除 13B backoff，恢复 2-block ramp） | 32/32 PASS | 352.672 | 349.725 | 353.227 | 358.444 | 358.874 | 2.583 | -15.115（较 `d3ec7d5` `-2.071`，`full` 暴降 `-9.750`） | 2.36× (-57.64%) |
| Stage 14 | `5b17a39` (`8+8`) | `kNotifyBurst=16`（EP64 单门铃 Ready）+ `S1..S7` Reduce 末 `io.service()` 顺手推 `NotifyDone` | 32/32 PASS | 350.808 | 347.525 | 351.038 | 354.241 | 359.697 | 2.470 | -16.980（较 `d1fe89d` `-1.865`） | 2.37× (-57.86%) |
| Stage 14B（16 AIV） | `ff6523e` (`8+8`) | `R0 AllRankReady` / `S0 PeerAbort` 汇总 + 128 槽 OOO SIMT + 单 VF 流式探测 + `RowDesc`/Header 异步重叠 | 32/32 PASS | 350.767 | 348.546 | 350.945 | 353.224 | 353.729 | **1.518** | -17.021（较 `5b17a39` `-0.041`，Stddev 收敛 `-38.5%`） | 2.37× (-57.86%) |
| Stage 14B（24 AIV） | `ff6523e` (`8+16`) | 同版本增至 24 AIV（8 Send + 16 Reduce） | 32/32 PASS | 335.186 | 332.855 | 335.315 | 339.319 | 340.073 | 2.007 | -32.601（较 16 AIV **`-15.581`**） | 2.48× (-59.74%) |
| **Stage 14B（32 AIV 默认）** | **`ff6523e`** (`8+24`) | 32-AIV（8 Send + 24 Reduce）默认分核 + 上述全部 Stage 14B 优化 | 32/32 PASS | **327.510** | 324.959 | 328.376 | 333.177 | 334.653 | 2.657 | -40.277（较 16 AIV `-23.257`） | 2.54× (-60.66%) |
| Stage 14C（32 AIV） | `e4c9d9b` (`8+24`) | P1 `kDedicatedReduceHeadStartTokens: 9→4` + P0 Pool W 动态协援接口 | 32/32 PASS | 328.766 | 324.858 | 328.357 | 329.825 | 330.867 | 1.415 | -39.021（较 `ff6523e` P95 `-3.352` / Stddev `-46.8%`） | 2.53× (-60.51%) |
| **Stage 14D（32 AIV，最新最佳）** | **`edadd20`** (`8+24`) | **`p.any_error` 单槽错误汇总 + 紧耦合 `all_data_done`(16×) & `S0 advance_finish`(32×)** | **32/32 PASS** | **325.398** | **321.675** | **325.311** | **327.944** | **330.895** | **1.982** | **-42.390（同 4 机较 `e4c9d9b` `-3.368` / 较 `ff6523e` `-2.113`）** | **2.56× (-60.91%)** |
| Stage 14D（48 AIV 消融） | `edadd20` (`8+40`) | 同版本增至 48 AIV（8 Send + 40 Reduce） | 32/32 PASS | 326.596 | 324.895 | 326.868 | 328.913 | 329.814 | **1.348** | -41.191（较同版 32 AIV **`+1.199`**，确认 32-AIV 为拐点） | 2.55× (-60.77%) |
| Stage 14E-VF（32 AIV 负消融） | `ee21c2f` (`8+24`) | 32/32 PASS | 327.370 | 323.577 | 327.456 | 330.913 | 331.871 | 2.301 | -40.418（较 `edadd20` **`+1.972`**；1-warp 串行 6× `asc_ldcg` 拖慢 `db_span +3.68 us`） | 2.54× (-60.68%) |
| **跨柜 32+32 EP64（32 AIV 黄金版）** | **`f4d443c`** (`8+24`, 64P) | **64/64 PASS** | **274.169** | **272.422** | **274.435** | **276.538** | **278.000** | **1.481** | **跨柜 64P 较单柜 32P `edadd20` 还快 `-51.229 us`！单卡 `229.47 GB/s` / 64 卡 `14.69 TB/s`** | **较 `urma_bench` 64P (`200.82`) 仅多 `73.35 us`** |

- **`b7da4bb`（Stage 9D）精准兑现消融预测，创下 EP32 `plain` / `full` 双项历史新低**：
  - `plain` P50 达到 **`362.195 μs`**（Min **`360.107 μs`**，Mean `362.774 μs`，Max `367.320 μs` —— **20/20 轮全部快于 `3ff84b7` 的 P50 `367.787 μs`**），较 `3ff84b7` 再降 **`-5.593 μs`（`-1.52%`）**，较 Stage 8 `dea0144`（`376.054 μs`）降 **`-13.86 μs`**，较基线 `832.479 μs` 累计加速 **`2.30×`（`-56.49%`）**，单卡端到端总发送有效带宽达 **`173.70 GB/s`**（32 卡总计 **`5.56 TB/s`**）。
  - `full` P50 同步刷新历史最低 **`376.048 μs`**（较 `3ff84b7` `full` `376.365 μs` 再降 `-0.317 μs`），且因 `full` 为保留逐 peer Ready 时间戳自动屏蔽了 `vf_poll_all_ready`，`PipeUtilization` 实测 `aiv_mte3_time` 借 `NOTALLOC_CLEAN` 从 `50.292` 降至 **`48.068 μs`**（`-2.224 μs`），同时精确分解出 `plain` 的 `-5.593 μs` 净收益中约 **`~5.0–5.3 μs`** 来自 `vf_poll_all_ready`、其余来自 L2 cache hints。
- **Stage 9C（`a093551`）52 项拆解彻底解释了为何必须保留 `3ff84b7` 的错峰 5:4 Reduce（`S0=0`）**：
  - Send 核（尤其是还要承担 `notify` 与 `advance_finish` 的 `S0`）必须等 `ready_posted && mte_idle()` 才能进 Reduce，天然比专职 Reduce 核晚约 `~22 μs`；`3ff84b7` / `b7da4bb` 采用 `S0=0`、`S1..S7=60`、`R0..R7=76`（5:4 错峰配比），让专职核与晚进场的 Send 核同时完工（`reduce_p50.progress.stop_step = 59`）；而 `a093551` 改为 1:1 等分 64:64（含 `S0`）后，专职 Reduce 核虽提前至 `50.923 μs` 完工却空等 ~22 μs（`stop_step 59→79`），晚进场的 Send/S0 64 token Reduce 反而把端到端拉长 `+9.423 μs`。

## `b7da4bb`（Stage 9D）→ `d3ec7d5`（Stage 10C）→ `72df99e`（Stage 11）→ `d707bf8`（Stage 11B）`full` 52 项拆解与 `PipeUtilization` 对照（8+8，μs / 次）

| 指标 | Stage 9D (`b7da4bb`) | **Stage 10C (`d3ec7d5`)** | Stage 11 (`72df99e`) | Stage 11B (`d707bf8`) | `11B` vs `11` / `10C` |
|---|---:|---:|---:|---:|---:|
| **`plain` P50 / Min** | 362.195 / 360.107 | **354.743 / 352.494** | 362.075 / 359.752 | 360.875 / 357.938 | **`-1.200`** / `+6.132` |
| **`full` 端到端 P50 / Stddev** | 376.048 / 1.524 | **370.136 / 0.931** | 371.674 / 1.717 | 372.812 / 2.074 | `+1.138` / `+2.676` |
| **`stage.send_data_us`** | 270.368 | **263.624** | 274.645 | 279.792 | `+5.147` / `+16.168` |
| **`work.send_submit_us` / `slot_scan_us`** | **19.308 / 19.685** | 19.553 / 19.763 | 56.980 / 57.376 | **47.557 / 47.772** | **`-9.423`** / `+28.004` |
| `send.entry_to_first_db` / **`send.db_span`** | — | **15.827 / 38.774** | 18.960 / 73.524 | 18.526 / **64.471** | **`-9.053`** / `+25.697` |
| `send.entry_to_last_db` / **`entry_to_last_cqe`** | — | **54.622 / 268.539** | 92.490 / 279.732 | **83.005** / 284.486 | `-9.485` / **`+4.754` (+15.95 vs 10C)** |
| **`send.last_db_to_cqe` / 窗口线速** | — | 213.97 / **186.72 GB/s** | 187.24 / 180.95 GB/s | 201.46 / **177.42 GB/s** | **`+14.22` / `-3.53 GB/s`** |
| **`reduce.ready_to_done` / `all_ready_to_done`** | — | 60.990 / 68.519 | 61.044 / 68.622 | **55.718 / 66.827** | **`-5.326 / -1.795`** |
| `work.queue_service_us` / `cq_poll_count` | 28.136 / 80 | 32.123 / 83 | 28.393 / 78 | **14.546 / 36** | **`-13.847 / -42`** |
| `PipeUtilization` node0 `Task Duration` (`full`) | 372.446 | **365.592** | 366.771 | 368.616 | `+1.845` / `+3.024` |
| `aiv_scalar_time` / `ratio` (`full`) | 265.564 (`0.713`) | 246.538 (`0.6745`) | **238.762 (`0.650`)** | 249.929 (`0.678`) | **`+11.167`** / `+3.391` |
| `aiv_vec_time` / `mte2` / **`mte3`** (`full`) | **70.28** / 75.54 / 48.07 | 73.17 / **75.43** / 48.17 | 95.59 / 79.86 / 43.67 | 87.48 / 79.10 / **43.53** | **`-8.11`** / -0.75 / `-0.14` |
| `aiv_icache_miss_rate` (`full`) | **0.013** | 0.024 | **0.013** | **0.013** | `0.000` / `-0.011` |

## `b7da4bb`（Stage 9D）vs `bbb61d2`（Stage 10B）`d7` 跨节点时序全景与 `db_span` 压缩验证

- **`12+4` vs `8+8`（同版本 `b7da4bb`）**：`12+4` `plain` P50 为 `367.522 μs`（Min `365.533` / Stddev `1.266 μs`），较 `8+8`（`362.195 μs`）慢 **`+5.327 μs`**，**确认默认保持 `8+8`**。
- **`bbb61d2`（Stage 10B）`d7` 暴降 `-7.20 μs` 刷新三项新纪录，`send.db_span` 几乎腰斩（`-45.4%`）**：
  - `d7` 端到端 P50 从 `369.980` 暴降至 **`362.780 μs`（`-7.200 μs` / `-1.95%`）**，Min **`361.052 μs`** / Stddev `1.433 μs`；`PipeUtilization` `node0_all8` **`Task Duration = 358.996 μs`**（首次打穿 360 μs）、`aiv_scalar = 247.823 μs`（`-13.45 μs`）、`aiv_mte3 = 47.828 μs`、`aiv_icache_miss_rate = 0.012`。
  - 关键跨节点时序对照（P50，μs）：
    - `send.entry_to_first_db`：`15.625 → 15.483`（保持极速首发）
    - **`send.db_span`**：`71.164` → **`38.876`（`-32.288 μs` / `-45.37%`）**
    - **`send.entry_to_last_db`**：`86.812` → **`54.362`（`-32.450 μs` / `-37.38%`）**（全部 576 条跨机 WQE 在 54.4 μs 即全部发完敲完门铃）
    - **`send.entry_to_last_cqe` / `send.data`**：`273.906 / 268.937` → **`267.176 / 261.970`（`-6.730 / -6.967 μs`）**；`first_db → last_cqe` 251.69 μs 窗口内单卡跨机持续有效线速跃升至 **`187.47 GB/s`**（32 卡合计 **`6.00 TB/s`**，较 `b7da4bb` `182.69 GB/s` 再涨 `+4.78 GB/s`）
    - `send.last_db_to_cqe`：`187.029 → 212.814`（因 `last_db` 提前 32.45 μs 而线速排空提前 6.73 μs）
    - `send.gather`: `4.612`、`remote.ready_db_to_all_ready`: `9.750`、`reduce.ready_to_done`: `60.915`（`0.789 μs/token`），且 **`reduce.all_ready_to_done == reduce.collab_ready_to_done == 68.632 μs`**（10/10 轮 `last_reducer` 均落在 `8..15` 专职核）。
- **Stage 10C（`d3ec7d5`）精准兑现上述预测，一举突破 355 μs 创下全系列新纪录**：
  - 恢复逐批 `ordered_cqe = true` 后，`plain` P50 较 `bbb61d2` 暴降 **`-5.375 μs`** 至 **`354.743 μs`**（Min **`352.494 μs`**，Mean `355.616 μs`，P95 **`359.478 μs`** —— **19/20 轮 < 360 μs**，较 `b7da4bb` 再降 **`-7.452 μs`**，较基线 `832.479 μs` 累计加速 **`2.35×` / `-57.39%`**，单卡有效总发送带宽跃升至 **`177.35 GB/s`** / 32 卡 **`5.68 TB/s`**）。
  - `full` P50 同步降至 **`370.136 μs`**（Min `368.825`，Stddev **`0.931 μs`** 亚微秒级极稳，较 `bbb61d2` 降 `-3.200 μs` / 较 `b7da4bb` 降 `-5.912 μs`），`aiv_scalar_time` 创历史新低 **`246.538 μs`（`67.45%`）**，`detail.stop_poll_us` 回落 `-3.771 μs`，`stage.notify_us` 降至 **`23.957 μs`**。
  - **新增 6 口 / 2 口分平面统计证实近乎完美均衡**：`send.six_port_entry_to_last_cqe` P50 **`268.612 μs`**（`last_db_to_cqe 214.046 μs`，1920 样本）vs `send.two_port_entry_to_last_cqe` P50 **`268.273 μs`**（`last_db_to_cqe 213.700 μs`，640 样本），两平面相差仅 **`0.34 μs`（`0.13%`）**，不存在 6+2 平面偏斜瓶颈；同时 `send.db_span = 38.774 μs`、`send.entry_to_last_db = 54.622 μs`、`reduce.all_ready_to_done == reduce.collab_ready_to_done == 68.519 μs`。
- **Stage 11（`72df99e`）实测揭示“一增一减”关键突破口（有望直指 ~342–345 μs）**：
  - **重大收益（尾部融合 Ready 彻底打掉 `-12.40 μs` 尾开销）**：每条 QP 仅管 3 个远端 peer 并在最后一批数据 WQE 后直接追加融合 Ready（`send.data_done_to_first_ready = -185.82 μs`），使 `last_cqe → all_ready`（`remote.last_data_db_to_all_ready - send.last_db_to_cqe`）从 `d3ec7d5` 的 `19.28 μs` 暴降至 **`6.88 μs`（`-12.40 μs`）**！同时 `aiv_scalar_time` 再创新低 **`238.76 μs`（`65.0%`）**、`aiv_mte3_time` 降至 **`43.67 μs`（`-4.50 μs`）**、`work.mte_drain_us` 降至 **`63.85 μs`（`-6.43 μs`）**，6 口 / 2 口分平面依然均衡（`279.82 vs 279.55 μs`）。
  - **唯一拖累（8× 全块 RowDesc 扫描导致发包慢 `+37.43 μs`、饿死线速 `+11.19 μs`）**：`simt_build_send_batch_peer_vf` 每核全量搬运并扫描 `12×128 = 1536` 行 `RowDesc`（8 pass × 2 遍读 UB），使 `work.send_submit_us` 从 `19.55` 涨至 **`56.98 μs`（`+37.43 μs`）**、`aiv_vec` 涨 `+22.42 μs`、`aiv_mte2` 涨 `+4.43 μs`、`entry_to_first_db` 晚 `+3.13 μs`（`15.83 → 18.96 μs`）、`send.db_span` 翻倍至 **`73.52 μs`（`+34.75 μs`）**，导致网口未能早早吃满（跨机持续线速从 `186.72` 降至 `180.95 GB/s`，`entry_to_last_cqe` 晚 `+11.19 μs`），抵消了融合 Ready 的 `-12.40 μs` 收益（`full` 仅略慢 `+1.54 μs`，`plain` 慢 `+7.33 μs`）。
  - **Stage 13C（`d1fe89d`）全面刷新 `plain` 与 `full` 历史新纪录，首破 350 μs**：
    - `plain` P50 达到 **`352.672 μs`**（Min **`349.725 μs`** 历史首次打穿 350 μs，20/20 轮全部 `< 359 μs`，较 `d3ec7d5` 再降 **`-2.071 μs`** / 较 `91fca99` 暴降 **`-12.271 μs`**，累计加速 **`2.36×` / `-57.64%`**，单卡有效总发送 **`178.39 GB/s`** / 32 卡 **`5.71 TB/s`**）。
    - `full` P50 暴降 **`-9.750 μs`** 至 **`360.386 μs`**（Min **`357.968 μs`** 首次破 360 μs，`PipeUtilization` node0 `Task Duration` **`356.918 μs`**，`stage.total_us` **`351.381 μs`**，`stage.notify_us` **`20.529 μs`** 新低）。
    - 全部关键预期逐项兑现：`send.entry_to_first_db` 精确回归 **`15.827 μs`**、`send.entry_to_last_cqe` 创新低 **`268.260 μs`**（窗口跨机线速 **`186.93 GB/s`** / 32 卡 **`5.98 TB/s`**）、`reduce.ready_to_done = 58.318 μs` 与 `reduce.collab_ready_to_done = 57.955 μs` 误差仅 **`0.36 μs`** 完美对齐，将 `reduce.all_ready_to_done` 从 `68.519` 压降至 **`59.442 μs`（净省 `-9.077 μs`）**。
  - **Stage 14（`5b17a39`）再破纪录：`plain` P50 降至 `350.808 μs` / Min `347.525 μs`，`full` 52 项 Trace 零污染通过**：
    - `plain`（20 正式轮，零干扰）P50 达 **`350.808 μs`**（较 `d1fe89d` 再降 **`-1.865 μs`**），**Min `347.525 μs`**（7/20 轮 `< 350 μs`，20/20 轮 `< 360 μs`，P95 `354.241 μs`，Stddev `2.470 μs`），累计加速 **`2.37×` / `-57.86%`**，单卡有效总发送 **`179.34 GB/s`** / 32 卡 **`5.74 TB/s`**。
    - `full`（10 正式轮，5120 条记录）P50 **`360.441 μs`** / Min **`357.432 μs`**（`node0_all8 Task Dur 357.247 μs`，`aiv_scalar 243.32 μs / 68.0%`），`send.notify 19.966 μs`、`reduce.collab_ready_to_done 57.078 μs`（`-0.88 μs`）、`reduce.all_ready_to_done 59.391 μs`，确认点 2 用 `io.service()` 未污染 `last_data_cqe_tick`（`send.last_cqe_to_data_done = 2.007 μs`，32/32 全量 Trace 校验 PASS）。
  - **Stage 14B（`ff6523e`）16 / 24 / 32 AIV 消融一举打穿 330 μs，单算子吞吐冲上 `6.15 TB/s`（`2.54×`）**：
    - **`--aivs 16`（8+8，`plain` 20 轮零干扰）**：P50 **`350.767 μs`** / Min `348.546 μs` / P95 `353.224 μs` / Max `353.729 μs`，Stddev 压降至 **`1.518 μs`**（较 `5b17a39` `2.470 μs` 抖动收窄 `-38.5%`），确认 `R0 AllRankReady` / `S0 PeerAbort` 汇总 + 128 槽 OOO + 异步 `RowDesc` 在 16-AIV 下完全无回退且尾抖动更紧。
    - **`--aivs 24`（8+16，`plain` 20 轮零干扰）**：P50 降至 **`335.186 μs`**（较 16-AIV **`-15.581 μs`**，Min `332.855 μs`，Stddev `2.007 μs`，`187.70 GB/s` / `6.01 TB/s`）。
    - **`--aivs 32`（8+24 默认，`plain` 20 轮零干扰）**：P50 暴降至 **`327.510 μs`**（较 16-AIV **`-23.257 μs`**，**Min `324.959 μs`**，Mean `328.376 μs`，P95 `333.177 μs`，Stddev `2.657 μs`），较基线 `832.479 μs` 累计加速 **`2.54×` / `-60.66%`**，单卡有效总发送 **`192.10 GB/s`** / 32 卡 **`6.15 TB/s`**。
    - **`--aivs 32` `full`（10 正式轮，10,240 条记录，运行期内置 1 Hz `occupancy` 32/32 PASS）**：端到端 P50 **`337.915 μs`**（Min `336.350`，Stddev `1.844 μs`，较 `5b17a39` 16-AIV `full` `360.441 μs` 暴降 **`-22.526 μs`**）；关键拆解完全兑现设计预期：
      - **`reduce.all_ready_to_done`**：`59.391 → 33.759 μs`（**`-25.632 μs`**，`-43.2%`），`reduce.collab_ready_to_done`：`57.078 → 28.280 μs`（**`-28.798 μs`**，`-50.5%`），`reduce.ready_to_done`：`58.303 → 32.160 μs`（`-26.143 μs`）；
      - **`detail.row_metadata_us`**：`3.897 → 1.187 μs`（**`-2.710 μs` / `-69.5%`**），直接验证 `RowDesc`/`SimtBatchHeader` 异步重叠生效；
      - **`stage.notify_us`**：`19.966 → 19.042 μs`（`-0.924 μs`），`send.data = 263.168 μs`（6 口 `268.971` vs 2 口 `267.936 μs` 保持均衡）；
      - `PipeUtilization`（`node0_all8` 80 行）：`Task Duration = 334.757 μs`，`aiv_vec = 59.332 μs (17.7%)`，`aiv_mte2 = 39.928 μs (11.9%)`，`aiv_mte3 = 23.947 μs (7.2%)`，`aiv_icache_miss_rate = 0.012`（较 `5b17a39` `0.022` 接近腰斩）；注：`full_aiv32` 收尾后处理时检测到外部任务入场，自动跳过 `full_aiv16`。
  - **Stage 14C（`e4c9d9b`，`--aivs 32`）精准收敛专职/协同 Reduce 均衡并将尾抖动腰斩**：
    - `plain`（20 正式轮，100% 干净零干扰）：P50 `328.766 μs` / **Mean `328.357 μs`**（与 `ff6523e` `328.376 μs` 持平）/ **Min `324.858 μs` 新低** / **P95 `329.825 μs`**（较 `ff6523e` `333.177` 暴收 **`-3.352 μs`**）/ **Max `330.867 μs`**（较 `334.653` 收窄 **`-3.786 μs`**）/ **Stddev `1.415 μs`**（较 `2.657` 收窄 **`-46.8%`**），单卡 `191.37 GB/s` / 32 卡 `6.12 TB/s`。
    - `full`（10 正式轮，10,240 条 52-metric 记录，零干扰）：P50 `337.975 μs` / **Mean `338.011 μs`** / **Min `335.640 μs`** / **P95 `339.868 μs`**（`-2.656 μs`）/ **Stddev `1.278 μs`**（`-30.7%`）；`PipeUtilization` `node0_all8 Task Duration = 334.208 μs`（`-0.55 μs`），`icache = 0.012`；**P1 (`kDedicatedReduceHeadStartTokens: 9→4`) 完全兑现**：`reduce.ready_to_done = 31.143 μs`（`-1.017 μs`），**`reduce.all_ready_to_done = 32.945 μs`（`-0.814 μs`）** 与 **`reduce.collab_ready_to_done = 31.916 μs`** 从原先差 `5.48 μs` 精准收敛至仅差 **`1.03 μs`**。
  - **Stage 14D（`edadd20`）`--aivs 32` 刷新历史最佳 `325.4 μs / Min 321.7 μs`，`--aivs 48` 反慢 `+1.20 μs` 锁定 32-AIV 拐点**：
    - **`--aivs 32` `plain`（20 正式轮，同 4 机零干扰）**：P50 暴降至 **`325.398 μs`**（较同 4 机 `e4c9d9b` `328.766` 净降 **`-3.368 μs`**，较 `ff6523e` `327.510` 再降 **`-2.113 μs`**），**Min `321.675 μs`**，Mean `325.311 μs`，P95 **`327.944 μs`**，累计加速 **`2.56× / -60.91%`**，单卡有效总发送 **`193.35 GB/s`** / 32 卡 **`6.19 TB/s`**，实锤 `p.any_error` 单槽错误汇总 + 紧耦合 `all_data_done` / `advance_finish` 在 32-AIV 下带来 `~3.4 μs` 显著纯收益。
    - **`--aivs 48` `plain`（20 正式轮，同 4 机零干扰）**：P50 `326.596 μs` / Mean `326.868 μs` / Min `324.895 μs` / Stddev `1.348 μs`，较同版 32-AIV 反慢 **`+1.199 μs`**（Mean `+1.557 μs`），与 EP64 五池 `48C` 略逊 `32C` 结论完全一致，确认 **32-AIV（`8+24`）** 是当前硬件甜点。
  - **Stage 14E-VF（`ee21c2f`，`--aivs 32` 负消融，实锤 1-warp 串行 6× `asc_ldcg` 不如 96 线程并行读）**：
    - `plain`（20 正式轮，同 4 机零干扰）：P50 `327.370 μs` / Mean `327.456 μs` / Min `323.577 μs`，较同 4 机 `edadd20`（`325.398 μs`）回退 **`+1.972 μs`**。
    - `full`（10 正式轮，10,240 条记录，零干扰）：P50 `338.359 μs`（较 `e4c9d9b` `+0.384 μs`）；52 项拆解精确锁定原因——1-warp 内单 lane 串行 6 次 `asc_ldcg` 取代 96 线程并行 `vf_load_block_descs`，导致 **`send.entry_to_first_db` 反慢 `+0.394 μs`（`16.008 → 16.402 μs`）**、**`send.db_span` 拖长 `+3.679 μs`（`42.583 → 46.262 μs`）**、`entry_to_last_db +4.086 μs`、`send.data +1.070 μs`、`aiv_vec +1.20 μs`、`icache 0.012→0.014`（虽 `data_done_to_first_ready` 因紧轮询降 `-1.458 μs` 至 `4.764 μs`），两端一致建议放弃融合 VF、保留 **`edadd20` / `f4d443c`**。
  - **Stage 13A+13B（`91fca99`）三项关键指标拆解与 `< 348 μs` 明确路径**：
    - **最大亮点（`S1..S7` `tail_wait` 单次预建 plan 暴砍 `-17.06 μs`）**：`reduce.collab_ready_to_done` 从 `68.519` 暴降至 **`51.459 μs`（`-17.060 μs`）**，`reduce.all_ready_to_done` 也降至 **`65.364 μs`（`-3.155 μs`）**；但 `13:9`（80 vs 55 tokens）矫枉过正，导致协同核比专职核早完 **`13.90 μs`**（10/10 轮 `last_reducer` 全在 `8..11` 专职核）。改回约 **`11:10`（`~71:65` tokens）** 可再从专职核抠出 `~7–8 μs`（`all_ready_to_done → ~57 μs`）。
    - **发包退步（`+5.88 μs`）**：1-block ramp + 64-slot OOO 使 `send.entry_to_first_db` 晚 `+1.447 μs`（`15.827→17.274 μs`）、`db_span` 拉长 `+2.679 μs`（`38.774→41.453 μs`）、`last_db_to_cqe` 慢 `+1.737 μs`（`213.966→215.703 μs`），合并导致 `entry_to_last_cqe` 慢 `+5.882 μs`（`268.539→274.421 μs`）。
    - **`plain` 额外回退根因（`backoff(3000)` = 3.0 μs 盲睡）**：`asc_get_system_cycle()` 为 **1 GHz（1000 ticks/μs）**，`kReduceIdleBackoffCycles = 3000` 仅在 `plain` 生效，相当于让全集群 256 个专职 Reduce 核按 **3.0 μs 步长盲睡**，32 卡取最大值必然引入 **`~3.0 μs` 唤醒尾延迟**（叠加 `kSendTailBackoffCycles = 500` 的 `0.5 μs` 及 `aiv_scalar +15.40 μs`）。保留 `tail_wait` 单次预建 plan、去掉 `backoff`、恢复 2-block ramp 并把 Reduce 调至 `~11:10`，`plain` P50 有望直破 **`345–347 μs`**。
  - **Stage 11B（`d707bf8`）实测进一步验证了两个核心机制与 Peer-Sharded 的线速天花板**：
    - 512T Peer VF 兑现 `-9.42 μs`（`send_submit 56.98→47.56 μs`、`db_span 73.52→64.47 μs`、`aiv_vec -8.11 μs`），15 核均分 Reduce 兑现 `reduce.ready_to_done -5.33 μs`（`61.04→55.72 μs`、`all_ready_to_done 68.62→66.83 μs`），使 `plain` 较 Stage 11 提速 `-1.20 μs`（`362.08→360.87 μs`，Min `357.94 μs`）。
    - 但 **不等待 `data_done` 即提前让 7 个 Send 核在 `~150 μs` 进入 Ready 轮询**，使 15 核同时高频轮询 DDR/HBM（`aiv_scalar +11.17 μs`、`cq_poll_count 78→36`），在 `entry_to_last_db` 提早 `-9.49 μs` 的情况下反而把 `last_db_to_cqe` 拖长 `+14.22 μs`、`remote.last_data_db_to_all_ready` 拖长 `+12.12 μs`（`194.11→206.23 μs`，`entry→all_ready` 变慢 `+2.62 μs`），跨机线速从 `180.95` 跌至 **`177.42 GB/s`**（相比 Stage 10C `d3ec7d5` 全域喷射 24 peer/QP 的 **`186.72 GB/s`** 低 `9.30 GB/s`），证实 **Peer-Sharded（每 QP 仅盯 3 peer + 8× 行扫描）不仅有 `+28 μs` 发包开销，且线速效率显著低于 Stage 10C `d3ec7d5`**；当前默认最优仍牢牢锁定 **`d3ec7d5`（`354.743 μs` / `2.35×`）**。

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
  - `bbb61d2` Stage 10B：构建 `green-0f025688320c4c83ba162b9865e24246`（`plain + full`）与 `green-1761bb6995a7463f9f8ddca22b9078b7`（`d7`）/ 实测 `plain + full` `green-d01323c5c2ea4fd8be3f995b847472ec` / `d7` `green-a59b7b8f739341efa274505d6bde2c20`（`train_restore` 全部 `TRAIN_EXACT=8`）
  - `d3ec7d5` Stage 10C：构建 `green-57a87fed56784597829b6bdb918535cc` / 实测 `plain + full` `green-75e2f34058214215a8bcbbfc15fa7085`（`train_restore` 全部 `TRAIN_EXACT=8`）
  - `72df99e` Stage 11（修复 `8aadc66` `__ubuf__ SimtMteJob`）：构建 `green-dcc327ce3f2d4c809f9cabbec94f64b0` / 实测 `plain + full` `green-0617f332e1684fcea633e367c83625b2`（`train_restore` 全部 `TRAIN_EXACT=8`）
  - `d707bf8` Stage 11B：构建 `green-22b589c1d4254b77958cfc9e0884c83c` / 实测 `plain + full` `green-84ccd801ede148f8a21b3224f4d9be08`（内置 1 Hz `occupancy` 零干扰通过，`train_restore` 全部 `TRAIN_EXACT=8`）
  - `6f9fc25` Stage 12：构建 `green-601a5c65ddd54b1c980f3bf71ace37ab`（`plain`）/ 实测 `plain` `green-ed1710c013f14d7eb87575c902c87344`（首轮因外部作业侵入 48 foreign PIDs 由 `occupancy` 自动拒收，第二轮零干扰 32/32 PASS，`train_restore` 全部 `TRAIN_EXACT=8`）
  - `91fca99` Stage 13B：构建 `green-db63df4903c84170b38bf172f0314e56` / 实测 `plain + full` `green-ad3d18da626544cfba56abe93ab338e5`（首次避让外部占用，二次零干扰 32/32 PASS，`train_restore` 全部 `TRAIN_EXACT=8`）
  - `d1fe89d` Stage 13C：构建 `green-642332a487ae446aa89113f9edffb42b` / 实测 `plain + full` `green-b9e1406f061c4dafab220a926151b671`（内置 1 Hz `occupancy` 零干扰 32/32 PASS，`train_restore` 全部 `TRAIN_EXACT=8`）
  - `5b17a39` Stage 14：构建 `green-3e5c33b61cd241de9ebc83e89617fc76` / 实测 `plain + full` `green-14604c1c2a80431b91ff4f2c2a9ee911`（跑前 + 每模式后 NPU 进程巡检 + 内置 `occupancy` 零干扰 32/32 PASS，`train_restore` 全部 `TRAIN_EXACT=8`）
  - `ff6523e` Stage 14B（修复 `49c6af1` `bisheng` `__simt_vf__` lambda 与 `prepare_blocks_list const` 编译错误）：构建 `green-7edaf67c8c9c4f959661b90ab6a6a216` / 实测 `plain`（`--aivs 16/24/32`）+ `full`（`--aivs 32`）`green-5c57b78683604d90b9c9c9df7b820826`（`plain` 三档跑前/跑后 0 外进程；`full_aiv32` 运行期内置 1 Hz `occupancy` 32/32 PASS，后处理发现外部任务自动跳过 `full_aiv16` 并避让恢复）
  - `e4c9d9b` Stage 14C（P1 `kDedicatedReduceHeadStartTokens 9→4` + P0 Pool W 动态协援接口）：构建 `green-b284d66186e846aba75fa34e2d731bda` / 实测 `--aivs 32` `plain + full` `green-7be1f3efb17f44f8997cdff0dc0a19b4`（跑前/跑后 0 外进程 + 内置 1 Hz `occupancy` 32/32 PASS，`train_restore` 全部 `TRAIN_EXACT=8`）
  - `edadd20` Stage 14D（`p.any_error` 单槽错误汇总 + 紧耦合 `all_data_done`/`advance_finish` + 48-AIV 消融）：构建 `green-73221fe7655848129fafc777830a825d` / 实测 `--aivs 32` & `--aivs 48` `plain` `green-3778f39f12a8467ca04f0a674fd3f661`（跑前/跑后 0 外进程 + 内置 1 Hz `occupancy` 32/32 PASS，`train_restore` 全部 `TRAIN_EXACT=8`）
  - `ee21c2f` Stage 14E-VF（融合 probe+BlockDesc VF + `s0_fast_stop` 负消融）：构建 `green-64d30989571343e98947453d6c6589c5` / 实测 `--aivs 32` `plain + full` `green-e1fc9f701a4c4f6c9a0e8f9629de9d48`（0 外进程 + 内置 `occupancy` 32/32 PASS，`train_restore` 全部 `TRAIN_EXACT=8`）
  - `f4d443c` 跨柜 32+32 EP64 单算子 Combine（`--aivs 32`, `BS1024, TopK6, E6 (384 全局专家), H5120, BF16`, `--qp-ports auto --intra-urma 0`）：构建 `green-f1463b04df774a8090f3f22511cef370`（`plain` `combine.o` SHA256 与 `edadd20` 逐字节一致）/ `plain` 回读 `green-969444ebd793485cb97e07e268b89bc2`（64/64 PASS，0 外进程 + 8 机内置 1 Hz `occupancy` 全通过，P50 **`274.169 μs`** / Min `272.422 μs` / P95 `276.538 μs` / Stddev `1.481 μs`，单卡总带宽 `229.47 GB/s` / CLOS `200.79 GB/s` / 64 卡聚合 **`14.69 TB/s`**）/ **`full` 52-metric + `PipeUtilization` 实测 `green-767dca1bac254243974a64f763e2c52b`**（20,480 条正式记录，跑前 0 外进程 + 运行全期 8 机 64 卡内置 1 Hz `occupancy` 零干扰全通过，P50 **`291.274 μs`** / Min `290.004 μs` / Max `293.749 μs` / Stddev **`1.257 μs`**；注：结束约 30s 后后置巡检观测到外部任务在 4 节点新启动，未侵入 `full` 采样期）：
    - **纯发送段精准拆解（5,120 条 Send 样本 P50）**：`send.init = 7.229 μs`、`entry_to_first_db = 16.347 μs`（`init_to_first_db = 9.068 μs`）、`db_span = 41.737 μs`（`entry_to_last_db = 58.113 μs`，5 门铃 / 672 WQE，`send_submit = 20.805 μs`，`row_metadata = 1.104 μs`）、`last_db_to_cqe = 157.651 μs`、`entry_to_last_cqe = 215.841 μs`、**`send.data = 210.263 μs`**（`last_cqe_to_data_done = 1.994 μs`）。
    - **跨柜 64P 发送段有效带宽打满硬件线速天花板**：纯网络发射窗口 `first_db → last_cqe = 199.495 μs`，对应单卡跨机 CLOS 有效带宽 **`275.95 GB/s`**（达 `urma_bench` 跨柜 64P 纯裸写 `200.818 μs / 274.13 GB/s` 的 **100.7%**！）；含 MTE/WQE/CQ 的完整 `send.data` 阶段（`210.263 μs`）单卡总有效带宽 **`299.22 GB/s`**（CLOS `261.82 GB/s`，64 卡聚合 **`19.15 TB/s`**）；6+2 双平面零偏斜（6 口 `215.896 μs` vs 2 口 `215.688 μs`，仅差 **`0.209 μs`**）。
    - **尾同步与 32-AIV Reduce 拆解（15,360 条 Reduce 样本 P50）**：`data_done_to_first_ready = 4.530 μs`、`first_ready_to_notify_done = 21.448 μs`（`send.notify = 27.701 μs`，`remote.ready_db_to_seen = 10.457 μs`，`ready_db_to_all_ready = 15.972 μs`，`reduce.ready_spread = 13.550 μs`、`local_last_db_to_all_ready = 180.647 μs`）；`reduce.ready_to_prefetch = 1.787 μs`、`ready_to_done = 31.673 μs`、`all_ready_to_done = 34.614 μs` vs `collab_ready_to_done = 33.538 μs`（仅差 `1.08 μs`）；`PipeUtilization`（`node0_all8`, 80 rows）：`Task Duration = 288.108 μs`、`aiv_scalar = 213.290 μs (74.1%)`、`aiv_vec = 53.326 μs (18.5%)`、`aiv_mte2 = 33.752 μs (11.7%)`、`aiv_mte3 = 15.412 μs (5.3%)`、`icache = 0.017`。
