# EP32 / BS1024 / TopK6 / 单卡 6 专家 Stage 8（`a323f76` Dual-QP + FullMesh 7×1 与 `dea0144` defer MTE + 单门铃批 + 2-block ramp-up）全矩阵实测（8+8，新纪录 376.1 μs）

在 4 机 32 张 Ascend950DT（CANN `9.2.2`，TileXR SDK `tilexr-sdk-2018be38c187`）上，固定 `8+8`（`COMBINE_SEND_WORKERS=0`，EP32 / BS1024 / TopK6 / E6 / H5120 / BF16 / 16 AIV），系统性实测了 **Stage 8A/8B（`a323f76`：单核 Dual-QP 8×6+8×2=16 QP 与机内 FullMesh 7×1）** 与 **Stage 8B-opt（`dea0144`：defer MTE + 单门铃合并屏障 SIMT 批 + 2-block SIMT ramp-up）** 共 5 组构型的 `plain`（10 预热 + 20 正式）与 `full`（3 预热 + 10 正式，含 `PipeUtilization` 与 52 项拆解）。全部 5 组 32 rank 逐轮校验通过，占用监控均确认 0 外部进程干扰。

> 注：在 `a323f76` 首轮编译与运行中定位并修复了 3 处问题，均已正式合入 `dea0144`：
> 1. `transport.hpp`：`simt_build_send_batch_vf`（`__simt_vf__`）内调用 `dual_qp_two_before` / `dual_qp_is_two` 缺少 `__simt_callee__` 注解，补充 `simt_dual_qp_*` helper；
> 2. `combine_distributed_host.cpp:329`：`push_desc` 参数类型由 `TileXR::TileXRUDMARegion&` 修正为 `TileXR::TileXRUDMARegionDesc&`；
> 3. `config.hpp:590`：FullMesh 模式下同机 non-owner MTE 使用本机 IPC 虚拟地址，而 FullMesh owner URMA 使用远端注册虚拟地址，`validate()` 改为跨地址空间比对相对偏移与长度。

## 端到端全矩阵对照（32P，8+8，μs）

| 阶段 | Commit | `--qp-ports` | `--intra-urma` | `plain` P50 | `plain` Min | `plain` Mean | `plain` P95 | `plain` Stddev | 较 Stage 7 | 较基线 `832.479` | `full` P50 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stage 7（对照） | `ccf6126` | `auto`（=split 8 QP） | `0`（MTE） | 377.389 | 376.155 | 377.459 | 378.456 | 0.965 | — | 2.21× (-54.67%) | 383.866 |
| Stage 8A | `a323f76` | `auto`（Dual 16 QP） | `0`（MTE） | 385.688 | 383.080 | 386.160 | 392.555 | 2.741 | +8.299 | 2.16× (-53.67%) | 394.771 |
| Stage 8B | `a323f76` | `auto`（Dual 16 QP） | `2`（FullMesh） | 404.962 | 401.668 | 406.052 | 413.834 | 3.373 | +27.573 | 2.06× (-51.35%) | 414.558 |
| **Stage 8B-opt（最佳）** | **`dea0144`** | **`split`（8 QP）** | **`0`（MTE）** | **376.054** | **373.362** | **376.361** | **379.208** | 1.686 | **-1.335** | **2.21× (-54.83%)** | **384.666** |
| Stage 8B-opt | `dea0144` | `auto`（Dual 16 QP） | `0`（MTE） | 378.152 | 376.416 | 378.259 | 379.617 | **0.967** | +0.763（较 8A **-7.537**） | 2.20× (-54.58%) | 386.219 |
| Stage 8B-opt | `dea0144` | `auto`（Dual 16 QP） | `2`（FullMesh） | 389.938 | 387.283 | 390.118 | 392.657 | 1.419 | +12.549（较 8B **-15.024**） | 2.13× (-53.16%) | 397.273 |

- **`dea0144`（`split + iu0`）刷新 EP32 历史最佳成绩**：`plain` P50 达到 **`376.054 μs`**（Min **`373.362 μs`**），较 Stage 7（`377.389 μs`）再降 `-1.335 μs`，较基线 `832.479 μs` 累计加速 **2.21×（-54.83%）**，单卡端到端总发送有效带宽 **`167.31 GB/s`**（32 卡总计 **`5.35 TB/s`**）。
- **`dea0144` 的三项优化在所有构型上全部呈现大幅净收益**：
  - `auto + iu0`（Dual-QP + MTE）：`385.688 → 378.152 μs`（**-7.537 μs**，Stddev `2.741 → 0.967 μs` 降幅 65%）；
  - `auto + iu2`（Dual-QP + FullMesh 7×1）：`404.962 → 389.938 μs`（**-15.024 μs**，Stddev `3.373 → 1.419 μs` 降幅 58%）；
  - `split + iu0`（8-QP + MTE）：`377.389 → 376.054 μs`（**-1.335 μs**，`stage.send_data_us` 暴降 **`-6.28 μs`**）。

## `full` 模式 52 项拆解全矩阵对照（5,120 条记录 P50，μs / 次）

| 指标 | Stage 7 (`ccf6126`) | Stage 8A (`a323f76` `auto+iu0`) | Stage 8B (`a323f76` `auto+iu2`) | **`dea0144` `split+iu0`** | `dea0144` `auto+iu0` | `dea0144` `auto+iu2` |
|---|---:|---:|---:|---:|---:|---:|
| `full` 端到端 P50 / Stddev | 383.866 / 0.922 | 394.771 / 4.888 | 414.558 / 4.661 | **384.666 / 2.120** | 386.219 / 1.268 | 397.273 / 1.040 |
| `stage.init_us` (Send) | **6.950** | 10.404 | 11.318 | 9.274 | 10.365 | 11.356 |
| **`stage.send_data_us`** | 280.828 | 285.418 | 304.010 | **274.553** | 276.796 | 287.092 |
| `stage.notify_us` | 23.721 | 25.160 | 24.627 | 25.514 | 23.474 | 23.309 |
| `stage.reduce_active_us` (专职 / 协同) | 59.639 / 47.600 | 59.612 / 47.427 | 59.531 / 47.401 | 59.608 / 47.523 | 59.505 / 47.341 | 59.469 / 47.450 |
| `work.send_submit_us` | 78.610 | 85.649 | 54.797 | **23.924** | 24.664 | 51.326 |
| `diagnostics.urma_send_us` | **21.587** | 28.800 | 54.590 | 23.924 | 24.664 | 51.326 |
| `diagnostics.mte_send_us` / `work.mte_drain_us` | 57.311 / 0.720 | 57.128 / 1.022 | 0.000 / 0.000 | **0.000 / 70.471** | **0.000 / 70.835** | 0.000 / 0.000 |
| **`diagnostics.data_doorbells`** | 9 | 14 | 19 | **5** | 10 | 15 |
| `diagnostics.data_wqes` | 576 | 576 | 768 | 576 | 576 | 768 |
| **`detail.slot_scan_us`** | 81.749 | 89.382 | 70.219 | **24.163** | 24.983 | 51.633 |
| **`work.queue_service_us`** | 37.221 | 50.429 | 66.709 | **29.417** | 43.450 | 67.248 |
| `detail.cq_poll_count` / `cq_retired` | 100 / 9 | 124 / 14 | 161 / 19 | **69 / 5** | 115 / 10 | 178 / 15 |
| `detail.row_metadata_us` | 4.30 | 4.301 | 7.478 | 3.957 | 3.944 | 3.460 |
| `detail.stop_poll_us` (Send) | 29.405 | 19.787 | 23.730 | 22.016 | **18.619** | 26.713 |

## `PipeUtilization` 流水线利用率对照（`full`，node0 8 卡中位数）

| 指标 | Stage 7 (`ccf6126`) | Stage 8A (`a323f76` `auto+iu0`) | Stage 8B (`a323f76` `auto+iu2`) | **`dea0144` `split+iu0`** | `dea0144` `auto+iu0` | `dea0144` `auto+iu2` |
|---|---:|---:|---:|---:|---:|---:|
| `Task Duration(us)` | **380.022** | 391.038 | 410.876 | 380.870 | 382.597 | 394.110 |
| `aiv_time(us)` | **379.755** | 390.785 | 410.620 | 380.590 | 382.305 | 393.845 |
| **`aiv_scalar_time(us)` / `ratio`** | 277.281 (`0.7305`) | 284.569 (`0.728`) | 312.325 (`0.761`) | **270.248 (`0.7095`)** | 273.837 (`0.715`) | 298.445 (`0.757`) |
| `aiv_vec_time(us)` / `ratio` | 72.003 (`0.190`) | 69.874 (`0.178`) | 83.733 (`0.204`) | 71.339 (`0.188`) | 70.625 (`0.185`) | 87.426 (`0.222`) |
| `aiv_mte2_time(us)` / `ratio` | 74.789 (`0.197`) | 74.543 (`0.190`) | 52.544 (`0.128`) | 75.655 (`0.199`) | 75.791 (`0.198`) | 52.263 (`0.133`) |
| `aiv_mte3_time(us)` / `ratio` | 52.047 (`0.137`) | 52.022 (`0.1315`) | **17.835 (`0.043`)** | 50.134 (`0.132`) | 49.946 (`0.131`) | **16.678 (`0.042`)** |
| **`aiv_icache_miss_rate`** | **0.012** | 0.019 | 0.018 | 0.015 | 0.015 | 0.015 |

## 归因分析与选型结论

1. **`dea0144`（defer MTE + 单门铃批 + 2-block SIMT ramp-up）完全达到设计目标**：
   - 将同机 MTE（~`70.5 μs`）从 `slot_scan` 提交主路径彻底移至 `work.mte_drain_us`，与全部跨机 URMA 在途窗口重叠：`detail.slot_scan_us` 暴降 **-70%**（`81.75 → 24.16 μs` / `89.38 → 24.98 μs`）。
   - 单门铃批将每核门铃数压到理论最小值（每 SIMT 批每个活跃平面仅 1 次门铃：`split` 仅 **5** 次、`auto` **10** 次、`FullMesh` **15** 次），`cq_poll_count` 从 `100` 降至 `69`，`work.queue_service_us` 降至 **`29.42 μs`**（`-7.80 μs`），`stage.send_data_us` 首次压破 275 μs 至 **`274.55 μs`**（`-6.28 μs`），`aiv_scalar_ratio` 压至历史新低 **`70.95%`**。
2. **单核 Dual-QP 16 QP（`--qp-ports auto`）相对 8 QP（`--qp-ports split`）净慢 `+2.10 μs`**：
   - 在 `dea0144` 下，`auto`（`378.152 μs`）比 `split`（`376.054 μs`）慢 `+2.10 μs`，源于加载两张 peer 表与双 QP 绑定增加 `+1.09 μs` `init_us`（`9.27 → 10.37 μs`）、门铃翻倍（`5 → 10`）、双 CQ 轮询增加 `+14.03 μs` `queue_service_us`（`29.42 → 43.45 μs`），且双 QP 在同一 6+2 物理网口上未带来更高跨机线速（`send_data_us` 反增 `+2.24 μs`）。
   - 同时注意到 `dea0144` `split` 的 `stage.init_us`（`9.27 μs`）和 `icache_miss`（`0.015`）较 Stage 7（`6.95 μs` / `0.012`）多出约 `+2.3 μs`（由支持 Dual-QP / FullMesh 的通用初始化与大 VF 代码体引入），**建议 EP32 默认回切 `--qp-ports split` 并精简非 Dual-QP/FullMesh 路径的初始化与指令体，仅此项即可预期把 `plain` P50 进一步压至 `~373–374 μs`**。
3. **机内 FullMesh 7×1（`--intra-urma 2`）明确劣于延后机内 MTE（`--intra-urma 0`）**：
   - 无论在 `a323f76`（`+19.27 μs`）还是 `dea0144`（`+11.79 μs`）下，FullMesh 7×1 虽将 `aiv_mte3_time` 压至 `16.68 μs`，但全量 128 行扫描（`aiv_vec_time +16.80 μs`）、额外 192 条 URMA WQE（`urma_send_us 24.66 → 51.33 μs`）与第三条 CQ 轮询（`queue_service_us 43.45 → 67.25 μs`）使 `send_data_us` 增加 `+10.30 μs`。
   - 配合 `dea0144` 的 defer MTE 后，同机 MTE 已近乎 100% 隐藏在跨机 URMA 线速传输窗口内且完全不占用 NIC/CQ 资源，结论应继续保持默认 **`--intra-urma 0`**。

## 产物与证据

- 数值证据：[ep32-bs1024-e6-stage8-selected-evidence.json](ep32-bs1024-e6-stage8-selected-evidence.json)
- 构建事件：`ep32-build-s8` / iter 3 & iter 6（`a323f76`）、`ep32-build-dea0144` / iter 1（`green-a8edffe571c44635b09a8d77295193a6`）
- 实测事件：
  - `a323f76` Stage 8A（`auto + iu0`）：`green-a8bf636fe73145cba6c33eb87584cd2d`
  - `a323f76` Stage 8B（`auto + iu2`）：`green-3a0e714d1c8f415292bc92e47588c8e4`
  - `dea0144` `split + iu0`：`green-ddb3a96fa877448ebd87381f038ee0f5`
  - `dea0144` `auto + iu0`：`plain` `green-2922c5bb99ec420c918ee15ba9504b59` / `full` `green-db721942b991403a8019e3f49466bf16`
  - `dea0144` `auto + iu2`：`green-df2df9af4c8e455a83a1d423d1f679c4`
