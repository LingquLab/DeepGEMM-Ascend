# EP32 / BS1024 / TopK6 / 单卡 6 专家 Stage 6（`f613432` SIMT VF 并行 WQE 构造 + URMA-first 重叠）实测（8+8，首次突破 400 μs）

在 4 机 32 张 Ascend950DT（CANN `9.2.2`，TileXR SDK `tilexr-sdk-2018be38c187`）上，固定 `8+8`（`COMBINE_SEND_WORKERS=0`、`--qp-ports auto --intra-urma 0`，EP32 / BS1024 / TopK6 / E6 / H5120 / BF16 / 16 AIV），实测 **`f613432`（SIMT VF 64 线程并行构造 WQE 批 + URMA-first 与同机 MTE 重叠）** 的 `plain`（10 预热 + 20 正式）和 `full`（3 预热 + 10 正式，含 `PipeUtilization` 与 52 项细粒度拆解）。所有采纳轮次均通过 32 rank 全量校验与 0 外部干扰占用监控。

> **关于 Host 侧 `ACL_RT_LAUNCH_KERNEL_ATTR_DYN_UBUF_SIZE` 启动配置修复**：首次运行 `f613432` 时，全部 8 个 Send AIV 在 `simt_build_send_batch_vf + 0x28`（`0x193b0: LDS.b128 R44, [S4]`，`S4 = hdr = 65536`）触发 `ACL_ERROR_RT_VECTOR_CORE_EXCEPTION (507035)`（硬件错误码 `341`: `The address for VEC to access UB is out of bounds`）。原因是 `tests/megamoe_pooled/combine_distributed_host.cpp:523` 调用 `aclrtLaunchKernelWithHostArgs` 时第 4 参传了 `nullptr`，未按 A5 SIMT VF 要求通过 `ACL_RT_LAUNCH_KERNEL_ATTR_DYN_UBUF_SIZE` 声明动态 UB 窗口（且 `simt_build_send_batch_vf` 存在 44B/thread 栈溢出需保留 SIMT warp stack 空间）。本提交在 `combine_distributed_host.cpp` 中为 SIMT 路径补齐 `ACL_RT_LAUNCH_KERNEL_ATTR_DYN_UBUF_SIZE` 启动属性后**一次跑通（设备端 `f613432` 的 `combine.o` SHA256 逐字节保持不变）**。

## 端到端全历程对照（32P，μs）

| 阶段 | Commit / 配比 / 开关 | `plain` P50 | `plain` Min | `plain` Mean | `plain` P95 | `plain` Max | `plain` Stddev | 较基线 | `d7` P50 | `full` P50 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | `a203138` (8+8, WQE32) | 832.479 | 829.969 | 832.518 | 834.935 | 836.480 | 1.439 | — | 857.557 | — |
| +P0 | `db56339` (8+8) | 547.083 | 543.026 | 547.803 | 555.251 | 555.568 | 4.015 | 1.52× | 570.359 | — |
| Stage 1 | `bace079` (8+8) | 543.458 | 518.021 | 542.804 | 552.835 | 559.105 | 9.157 | 1.53× | 522.918 | — |
| Stage 2-fix | `cdc8cc8` (8+8) | 508.367 | 486.944 | 506.038 | 518.135 | 518.887 | 10.187 | 1.64× | 485.670 | — |
| Stage 3A-fix | `0f662ee` (8+8, `--qp-ports six`) | 507.073 | 494.708 | 507.649 | 515.954 | 518.418 | 5.502 | 1.64× | 516.953 | — |
| Stage 4 | `0f662ee` (8+8, WQE32, 6+2 口) | 413.922 | 412.645 | 414.124 | 415.806 | 415.823 | 1.068 | 2.01× | 442.614 | 438.966 |
| Stage 5A | `ee5ee94` (8+8, WQE64, 6+2 口) | 410.797 | 408.455 | 410.837 | 412.092 | 413.209 | 1.071 | 2.03× | 423.805 | 433.602 |
| Stage 5B | `ee5ee94` (12+4, WQE64, 6+2 口) | 412.756 | 410.427 | 412.822 | 415.206 | 416.096 | 1.665 | 2.02× | — | 421.687 |
| **Stage 6（SIMT VF）** | **`f613432` (8+8, SIMT+URMA-first)** | **396.844** | **394.808** | **396.935** | **398.824** | **399.682** | **1.166** | **2.10× (-52.33%)** | — | **405.181** |

- **历史性突破（一举打穿 400 μs）**：
  - **`plain` P50 达到 `396.844 us`**（Min **`394.808 us`**，Max **`399.682 us`**，20/20 轮全部 < 400 us，Stddev 仅 `1.166 us`），较 Stage 5A（`410.797 us`）再降 **-13.95 us（-3.40%）**，较基线 `832.479 us` 累计加速 **2.10×（-52.33%）**！
  - 单卡端到端有效总发送带宽达到 **`158.54 GB/s`**（`62.91 MB / 396.844 us`，32 卡总计 **`5.07 TB/s`**）。
  - **`full` P50 达到 `405.181 us`**（较 Stage 5A `433.602 us` 暴降 **-28.42 us / -6.55%**，Stddev 仅 **`0.913 us`**；node0 8 卡 `aiv_time` 中位数 **`399.765 us`** 已跌破 400 us）。

## `full` 模式 52 项拆解与 WQE 时间线对照：Stage 5A（`ee5ee94`）→ Stage 6（`f613432`，8+8，P50）

| 维度 / 指标 | Stage 5A (`ee5ee94`, 8+8) | **Stage 6 (`f613432`, 8+8)** | 变化（6 − 5A） |
|---|---:|---:|---|
| `full` 端到端 P50 / Stddev (us) | 433.602 / 0.678 | **405.181 / 0.913** | **-28.421 us (-6.55%)** |
| **`stage.send_data_us`** | 319.076 | **287.452** | **-31.624 us (-9.91%)** |
| `stage.notify_us` | **18.399** | 19.372 | +0.973 us |
| `stage.reduce_active_us` (协同 / 专职) | 46.722 / 67.459 | 47.100 / 67.815 | 基本持平 |
| **`diagnostics.urma_send_us`** | 100.434 | **28.852** | **-71.582 us (-71.3%, 3.48×)** |
| **`detail.slot_scan_us`** | 220.031 | **89.873** | **-130.158 us (-59.2%, 2.45×)** |
| **`detail.row_metadata_us`** | 30.938 | **3.866** | **-27.072 us (-87.5%, 8.00×)** |
| `work.send_submit_us` | 120.943 | **86.941** | **-34.002 us (-28.1%)** |
| `diagnostics.mte_send_us` | 19.919 | 58.320 | +38.401 us（URMA-first 后集中并发 MTE） |
| `work.queue_service_us` | **11.368** | 24.495 | +13.127 us（提前提交完后轮询 CQE 次数增多） |
| `work.mte_drain_us` | 0.170 | 2.197 | +2.027 us |
| **`detail.stop_poll_us`** | 36.202 | 72.345 | +36.143 us（提前发完后纯等网口排空） |
| `detail.slot_scan_count` / `row_batches` | 48 / 5 | **5 / 5** | 按 12-block 批处理 |
| `diagnostics.data_wqes` / `data_doorbells` | 576 / 10 | 576 / 14 | 每 12-block 批内按 <=64 分块直发 |
| `detail.cq_poll_count` / `cq_retired_count` | 26 / 10 | 64 / 14 | 尾等轮询上升（`stop_step 14 → 34`） |
| `window` / `wait` / `pressure_drains` | 0 / 0 / 0 | **0 / 0 / 0** | 零背压排空 |
| **`entry_to_first_wqe`（`full` 2560 条 P50）** | 20.090 | 20.693 | +0.603 us（Block 0 早门铃保持完好） |
| **`entry_to_last_wqe`（P50）** | 285.042 | **151.703** | **-133.339 us (-46.8%)** |
| **`wqe_span`（`first_wqe → last_wqe` P50 / P95）** | 264.904 / 266.715 | **130.908 / 134.012** | **-133.996 us (-50.6%, 2.02×)** |
| **`last_wqe_to_cqe`（`last_wqe → last_cqe` P50 / P95）** | 39.222 / 41.512 | **141.134 / 146.572** | **+101.912 us（6+2 口全速排空在途数据）** |
| `last_cqe_to_data_done`（P50） | 1.037 | **0.771** | -0.266 us |
| `entry_to_data_done`（P50） | 326.024 | **294.581** | **-31.443 us** |

## `PipeUtilization` 流水线利用率对照（`full`，node0 8 卡中位数）

| 指标 | Stage 4 (`0f662ee`) | Stage 5A (`ee5ee94`) | **Stage 6 (`f613432`, SIMT VF)** | Stage 6 − Stage 5A |
|---|---:|---:|---:|---:|
| `Task Duration(us)` | 435.280 | 429.385 | **400.016** | **-29.369 us** |
| `aiv_time(us)` | 435.035 | 429.120 | **399.765** | **-29.355 us** |
| **`aiv_vec_time(us)` / `ratio`** | 32.468 (`0.075`) | 32.429 (`0.076`) | **41.023 (`0.1025`)** | **+8.594 us (`+0.0265`)** |
| **`aiv_scalar_time(us)` / `ratio`** | 399.782 (`0.919`) | 395.388 (`0.922`) | **331.477 (`0.829`)** | **-63.911 us (`-0.093`)** |
| `aiv_mte2_time(us)` / `ratio` | 77.910 (`0.180`) | 78.032 (`0.182`) | **76.245 (`0.191`)** | -1.787 us |
| `aiv_mte3_time(us)` / `ratio` | 56.379 (`0.130`) | 56.086 (`0.130`) | **52.640 (`0.132`)** | **-3.446 us** |
| `aiv_icache_miss_rate` | 0.007 | 0.006 | 0.013 | +0.007 |

## 归因分析与下一阶段冲刺方向

1. **SIMT VF + URMA-first 彻底终结 Send 核发射瓶颈，以 +8.6 us VEC 换取 -63.9 us Scalar**：
   - `diagnostics.urma_send_us` 从 `100.43 us` 骤降至 **`28.85 us`**（`-71.3%`），`detail.slot_scan_us` 从 `220.03 us` 骤降至 **`89.87 us`**（`-59.2%`），`wqe_span` 直接腰斩（`264.90 → 130.91 us`）。
   - `aiv_scalar_time` 首次暴降 `-63.91 us` 至 `331.48 us`（`ratio 0.922 → 0.829`），而 `aiv_vec_time` 仅增加 `+8.59 us`（`32.43 → 41.02 us`），净收益比高达 **7.4×**。
   - URMA-first 把同机 10 KB MTE 拷贝与跨机 URMA 真正并行化，把 `stage.send_data_us` 压进 **`287.45 us`**（甚至比 12+4 还快 `-8.97 us`）；在 `first_wqe → last_cqe` 的 `272.04 us` 窗口内，单卡跨机 URMA 持续有效吞吐达到 **`173.47 GB/s`**（32 卡总跨机出口 **`5.55 TB/s`**）。
2. **新瓶颈全景：Send 核空闲等网线 `141.1 us` + 串行化的 `notify + Reduce` `~95 us`**：
   - 8 个 Send 核在 `151.7 us` 就已将全部 576 条 WQE 发射完毕，随后整整 **`141.1 us`** 都在等待 6+2 口物理网线排空 CQE（`stop_poll_us = 72.35 us`、`cq_poll_count = 64`）。
   - 此时 `plain` `396.84 us` 的构成已非常透明：**~287–295 us（跨机 6+2 口物理线速传输下界）+ ~25 us（`gather + notify + ready_spread`）+ ~72 us（`reduce.all_ready_to_done`）**。
   - **下一阶段冲刺 330–350 us 的核心机会**：
     1. **源 rank 级渐进式 Reduce（流式提前归约）**：在 `151.7–294.6 us` 的线速传输窗口内，同机 8 rank 与先到达的远端 rank 数据早已就绪，让 8 个专职 Reduce 核（乃至发射完毕后空闲 `141 us` 的 Send 核）按到达的 source rank 边收边归约，隐藏当前串行在末端的 `~72 us` Reduce 耗时。
     2. **消除 `simt_build_send_batch_vf` 的 44B/thread 寄存器溢出**：将 64 线程 × 3 行展开改为低寄存器占用或 192 线程 × 1 行，可消除 30+ 条 `STK.NMFV/LDK.NMFV` 溢出指令并压低 `aiv_icache_miss_rate`（`0.013 → 0.006`），同时使内核在无需 SIMT stack 的场景下也保持零栈溢出。

## 产物与证据

- 数值证据：[ep32-bs1024-e6-stage6-selected-evidence.json](ep32-bs1024-e6-stage6-selected-evidence.json)
- 构建与 Host 补丁事件：
  - `f613432` 初始构建：`ep32-build-s6` / iter 1（`green-30d8611462f84295b4b01fc5d91851eb`）
  - Host `ACL_RT_LAUNCH_KERNEL_ATTR_DYN_UBUF_SIZE` 补丁重编：`ep32-patch-s6-host` / iter 4（`green-5592c38afa5e4035a8e8f05897d4ed85`）
- 实测事件：
  - `plain`（30 轮，0 干扰）：`ep32-run-s6` / iter 2（读取事件 `green-b98c17d311c1400693d9f9e5b216ca0d`）
  - `full`（13 轮，0 干扰，含 `PipeUtilization` 与 52 项拆解）：`ep32-run-s6-full` / iter 1（`green-300aa82d37244f809cb469195be2631a`）
  - `full` WQE 时间线提取：`ep32-read-s6-wqespan` / iter 1（`green-d82f63b3f0104e07a4d5a2f768b69a3b`）
