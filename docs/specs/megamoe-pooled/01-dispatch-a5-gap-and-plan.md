# ① Dispatch 模块 Ascend A5 实测结果、与 v1 EP64 基线对比及整改方案

- **归属模块**：MegaMoE v2 — ① Dispatch 数据传输模块（D 池，AIV）
- **分支与提交**：`codex/megamoe-pooled-dispatch`（实测代码提交 `2610997` / `3464830`，文档汇总 `2026-12-19`）
- **测试集群与环境**：绿区 EP64 集群 B（跳板机 `7.221.134.132:8120` → 8 台节点 `7.248.102.57`–`.64`，每机 8 卡 `Ascend950DT` 98 GB HBM，驱动 `25.1.rc5`，容器 `deepep_test`，CANN `9.3.0.P257`）
- **核心结论**：
  1. 当前 v2 Dispatch 已在 **1 卡 / 8 卡 / 64 卡** Ascend 950DT 实机上全部跑通 **100% 逐字节正确性校验**（含空 rank、Shared 零拷贝哨兵、3 轮私有区免清零复用、`B=1` Mock C 复用），并通过单卡 UB 批量化与 MTE2 `RunConfig` 加载将单卡耗时压缩 **6.0×–8.0×**（`T=256, N_D=12` 降至 `93.84 us`）。
  2. **但 64 卡实机性能与 v1 EP64 存在 25×–46× 的严重差距**：当前 v2 64 卡 `kMte` 耗时为 `1910 / 2215 / 2899 us`（`BS=64/128/256`），而 v1 `d488218_mte` 整个 MegaMoE 仅 `104 / 150 / 250 us`（其中 Dispatch 仅 **`41 / 67 / 116 us`**），`fc42878_fastwqe` Dispatch 仅 **`76 / 85 / 95 us`**。
  3. 差距全部来自可精确定位的 **5 个实现缺陷**（并非 v2 架构本身瓶颈）：① `kMte` 误走了两跳 Push 而非一跳 DirectPull；② Stage 2 为 ~1.9 KB metadata 串行执行了 48 次跨节点 `DSB_DDR`（硬等 `~940 us`）；③ 64 卡宿主尚未接入 `kTileXrUrma`；④ 64 卡宿主未开 `clock_align`；⑤ `N_D=8` 标量循环 vs v1 32 AIV VF/SIMT。

---

## 一、当前 v2 Dispatch 实测结果汇总（Ascend 950DT，CANN `9.3.0.P257`）

### 1.1 正确性验证（全部 PASS）

| 范围 | 测试集群与规模 | 覆盖内容 | 结果 |
|---|---|---|---|
| WSL Host 回归 | 本地 WSL2 x86_64 | 11 头文件自包含 + Stage 0 布局 + O2（11/11）+ Python 解码 + ASan/UBSan + TSan | **PASS** |
| A5 单卡 6-Case | `7.248.102.58:0`（独立内核 & TileXR 内核） | `T=1/128/129/130/256`、`F=0/1/2` `0xA5` 哨兵、空专家、`-1` 跳过、3 轮复用 `ep=7→12→19`、`B=1` Mock C 复用 | **6/6 PASS**（两套 ELF） |
| A5 8 卡单机 | `7.248.102.58`（`R=8, E=48, N_D=8`） | HCCL UBMEM `kMte`、末 rank 空输入 `T[7]=0`、3 轮复用、全量 `BlockDesc/RowDesc/X1/SF1` 逐字节核对 | **`total_err=0` PASS** |
| A5 64 卡 8 机 | `7.248.102.57`–`.64`（`R=64, E=384, N_D=8`） | HCCL UBMEM `kMte`、末 rank 空输入 `T[63]=0`、3 轮复用、`0xA5` 哨兵、全量逐字节核对 | **`total_err=0` PASS** |

### 1.2 单卡性能演进（`7.248.102.58:0`，`H=5120, I=2304, P=6, E=6, F=1`，`warmup=10, iters=30`，无打点 ACL Event `p50`，单位 `us`）

| 配置 | 基线 (`e297f5f`) Hot / Cold | 优化 v1 UB 批量 (`c2e6594`) Hot / Cold | 优化 v2 + MTE2 RunConfig (`2610997`) Hot / Cold | 总加速比 |
|---|---|---|---|---|
| `N_D=4, T=256`（14 块） | 894.72 / 896.41 | 400.45 / 400.35 | **149.96 / 150.44** | **5.97× / 5.96×** |
| `N_D=8, T=256`（14 块） | 777.73 / 775.08 | 359.65 / 362.93 | **110.86 / 111.01** | **7.02× / 6.98×** |
| `N_D=12, T=256`（14 块） | 714.02 / 708.71 | 346.94 / 345.24 | **94.07 / 93.84** | **7.59× / 7.55×** |
| `N_D=16, T=256`（14 块） | 720.42 / 716.32 | 349.23 / 352.05 | **97.34 / 97.52** | **7.40× / 7.35×** |
| `N_D=8, T=64`（7 块） | 463.10 / 462.18 | 320.66 / 324.04 | **67.57 / 68.22** | **6.85× / 6.77×** |
| `N_D=8, T=128`（7 块） | 589.73 / 582.41 | 350.64 / 350.06 | **80.14 / 79.64** | **7.36× / 7.31×** |
| `N_D=8, T=512`（28 块） | 1264.50 / 1263.18 | 407.68 / 410.94 | **158.15 / 158.13** | **8.00× / 7.99×** |
| `N_D=8, T=1024`（56 块） | 2077.23 / 2080.74 | 522.89 / 523.52 | **275.93 / 276.48** | **7.53× / 7.53×** |

### 1.3 多卡性能实测（HCCL UBMEM `kMte`，`N_D=8, P=6, F=1`，`warmup=5, iters=20`，未开 `clock_align`，跨卡最大 ACL Event `p50 / p95`，单位 `us`）

| 拓扑与形状 | 初版多卡 `p50 / p95` | 发送优化后（`3464830`）`p50 / p95` | 加速比 |
|---|---|---|---|
| **8 卡单机** `T=64`（`E=48`） | 340.71 / 369.85 | **234.76 / 272.95** | 1.45× |
| **8 卡单机** `T=128`（`E=48`） | 579.78 / 615.06 | **358.65 / 368.29** | 1.62× |
| **8 卡单机** `T=256`（`E=48`） | 1027.39 / 1058.24 | **569.24 / 605.19** | 1.80× |
| **64 卡 8 机** `T=64`（`E=384`） | 2281.69 / 2341.68 | **1909.68 / 1958.54** | 1.19× |
| **64 卡 8 机** `T=128`（`E=384`） | 2983.64 / 3058.99 | **2214.62 / 2344.74** | 1.35× |
| **64 卡 8 机** `T=256`（`E=384`） | 4336.94 / 4387.40 | **2899.21 / 2958.59** | 1.50× |

#### 当前 v2 64 卡 `T=256, N_D=8` 独立 `PhaseTrace` 分解（`rank=0`，`kernel=2705.02 us`）
- `Stage1RouteScan`：`span = 44.80 us`（`RouteReady TTFB = 65.81 us`）
- `SharedBlockEmit`：`mean = 2.06 us`，`span = 2.86 us`（`FirstShared TTFB = 74.03 us`）
- `SendMetaIssue`（189 次）：`sum = 532.15 us`，`mean = 2.82 us`，`span = 932.82 us`
- `SendCountIssue`（378 次）：`sum = 432.40 us`，`mean = 1.14 us`，`span = 939.10 us`（`FirstExpertCnt TTFB = 1338.30 us`）
- `SendPayloadBatch`（126 次）：`sum = 4664.05 us`，`mean = 37.02 us`，`span = 1202.95 us`
- `RecvInboxWait`（8 次）：`sum = 2344.64 us`，`mean = 293.08 us`，`span = 358.65 us`（`FirstRoutedX TTFB = 1779.39 us`）
- `RecvPayloadCopy`（12 块）：`sum = 128.97 us`，`mean = 10.75 us`，`span = 138.00 us`
- `PoolBarrierWait`：`sum = 3944.86 us`，`max = 749.00 us`

---

## 二、与 v1 EP64 实测基线的逐阶段直接对比

### 2.1 v1 EP64 三套 64 卡实测基线（64 卡均值，相对 `KERNEL_TIMING` 起点，单位 `us`，均开 `clock_align`）

| BS | 版本 | `timer=off` 整算子均值 | `AIV_META` 结束 | `DISP_BLOCK` 区间（单核累计） | 首个 GMM1 开算 | 末个 GMM1 结束 | 末个 GMM2 结束 | Combine 结束 |
|---|---|---|---|---|---|---|---|---|
| 64 | `d488218_mte` | 104.00 | **16.42** | **12.50..41.06** (15.70) | 24.96 | 64.13 | 75.13 | 85.07 |
| 64 | `fc42878_mte` | 105.18 | **17.11** | **12.68..41.49** (15.70) | 25.29 | 64.23 | 75.04 | 84.99 |
| 64 | `fc42878_fastwqe` | 127.46 (+22.3) | **19.61** | **17.55..75.97** (42.86, 含 `INBOX_WAIT` 22.67) | 50.98 (+25.7) | 93.17 (+28.9) | 101.02 | 106.86 |
| 128 | `d488218_mte` | 149.65 | **19.18** | **13.69..67.23** (36.46) | 31.63 | 98.75 | 114.69 | 125.31 |
| 128 | `fc42878_mte` | 150.64 | **18.86** | **14.10..67.76** (36.89) | 32.20 | 99.68 | 115.41 | 126.11 |
| 128 | `fc42878_fastwqe` | 158.73 (+8.1) | **21.57** | **17.29..85.05** (51.45, 含 `INBOX_WAIT` 27.68) | 51.72 (+19.5) | 111.47 (+11.8) | 124.79 | 134.40 |
| 256 | `d488218_mte` | 249.57 | **21.53** | **13.72..116.84** (76.37) | 36.98 | 182.34 | 203.39 | 214.20 |
| 256 | `fc42878_mte` | 252.22 | **21.57** | **13.41..116.08** (75.82) | 36.45 | 181.61 | 202.70 | 213.53 |
| 256 | `fc42878_fastwqe` | 239.02 (-13.2) | **22.63** | **17.29..95.08** (55.06) | 54.08 (+17.6) | 163.44 (-18.2) | 197.07 | 206.39 |

- **v1 核心规律**：`fast-WQE`（URMA）存在约 `+18 ~ +26 us` 的固定首包冷启动延迟（`SETUP + META + WQE/Doorbell + INBOX_WAIT`），导致 `BS=64/128` 上不如原生一跳 MTE（`+22.3 / +8.1 us`）；但在 `BS=256` 上 URMA 高带宽反超 MTE（`DISP_BLOCK` 提前 `21 us` 结束，整算子净优 `10.6 ~ 13.2 us`）。盈亏平衡点落在 **`BS=128–256` 之间**。

### 2.2 v2 当前 64 卡 vs v1 Dispatch 核心指标落差表

| 指标（64 卡，`E=384`） | v1 `d488218_mte` | v1 `fc42878_fastwqe` | v2 当前 `kMte`（`3464830`） | 差距倍数 |
|---|---|---|---|---|
| `BS=64` Dispatch 总耗时 | **~41.1 us** | ~76.0 us | **1909.7 us** | **46.5×** |
| `BS=128` Dispatch 总耗时 | **~67.2 us** | ~85.1 us | **2214.6 us** | **33.0×** |
| `BS=256` Dispatch 总耗时 | **~116.8 us** | **~95.1 us** | **2899.2 us** | **24.8×（vs MTE）/ 30.5×（vs URMA）** |
| `BS=256` 元数据阶段结束（`AIV_META` / `FirstExpertCnt`） | **21.5 us** | 22.6 us | **1338.3 us** | **62.2×** |
| `BS=256` 首块 Routed 数据就绪（`FirstRoutedX` / 首个 GMM1） | **~36.5 us** | ~54.1 us | **1779.4 us** | **48.8×** |

---

## 三、落差根因逐条拆解（为什么慢了 25×–46×）

1. **根因 1（最严重，占 ~`1560 us`）：`kMte` 误实现了“两跳 Push Inbox”，而非 v1 的“一跳 DirectPull”**
   - v1 MTE 是**收端直接按需 MTE2 拉取远端 `peer_input_x[src_rank]`**，0 次 `SendPayloadBatch`，0 次 `RecvInboxWait`，UBMEM 流量仅 1×。
   - 当前 v2 `dispatch.hpp` 强行把 `kMte` 走成“发端 MTE3 推到远端 `d_recv_inbox` + 发 `chunk_ready` → 收端 `RecvInboxWait` → 收端再 MTE2 搬到 `X1/SF1`”的两跳路径，直接多出 **`SendPayloadBatch`（`1203 us`）+ `RecvInboxWait`（`359 us`）**，且 UBMEM 流量翻倍。

2. **根因 2（最严重，占 ~`940 us`）：Stage 2 为每核总共 ~`1.9 KB` 的 metadata 串行做了 48 次跨节点 `DSB_DDR`**
   - `T=256, P=6, R=64, L=6` 下，每对 `(src, peer)` 总共仅 ~24 行（`WireRoute8 = 192 B` + `counts = 48 B` = **240 B / peer**；`N_D=8` 每核负责 8 个 peer，总计仅 **`1.92 KB`**，不到 256 KB UB 的 1%）。
   - 但 `engine.hpp` 按 `for peer -> for e_local` 逐专家交替调用 `send_peer_meta` / `send_peer_count`，且 `send_peer_count` 每次写 8 B 计数前都调用一次 `DeviceMemOps::barrier_ddr()`——哪怕 `cnt == 0` 没发 meta 也在做 `DSB_DDR`，导致每核串行阻塞 **48 次跨节点 `DSB_DDR` 往返**，把 240 B 的元数据拖成 `1338 us`。

3. **根因 3（占 ~`200–400 us`）：64 卡宿主未接入 `clock_align`**
   - `dispatch_multirank_host.cpp` 仅用 8 机宿主 TCP `barrier()` 后各自 `aclrtLaunchKernelWithHostArgs`，8 机发核偏斜直接进入首道跨卡等待（`RecvCountWait` / `PoolBarrierWait`）。

4. **根因 4：64 卡宿主尚未接入 `kTileXrUrma`（URMA / Fast-WQE）**
   - 设备侧 `transport.hpp` / `dispatch.hpp` 已实现 `CommBackend::kTileXrUrma`（独立 SQ/CQ 与 abort 队列）并编译通过 `dispatch_snapshot_tilexr.o`，但 64 卡宿主只接了 HCCL UBMEM（`kMte`），未调用 `libtile-comm.so` 建链，尚未实测跨机 URMA 与 2-Row/4-SGE Fast-WQE。

5. **根因 5：并发度与 Stage 1/2 标量实现差距**
   - v1 用 32 个 AIV0 的 VF/SIMT（`asc_vf_call`）并行完成 `AIV_META`（`16–21 us`）、32 个 AIV1 跑 Dispatch；
   - 本次 64 卡测试仅配 `N_D=8`，且 `Stage 1` 路由扫描为单标量循环（`44.8 us`），本身就比 v1 整个 `AIV_META` 慢 2×。

---

## 四、针对性整改方案（目标对齐并吸收 v1 最优路径）

所有改动**严格限定于 `dispatch/` 模块与 `tests/megamoe_pooled/` 测试宿主**，不修改任何 Stage 0 公共头文件（`common.hpp` 等）。

### 阶段 A：彻底消灭 Stage 2 的 `1338 us`（目标 `FirstExpertCnt`：`1338 us → 20–30 us`）
1. **UB 一次性打包全部 owned peer 的 metadata + counts（零中间 `DSB_DDR`、零中间 `pipe_fence`）**：
   - 将每个 `(src, peer)` 的 `counts[0..L-1]`（48 B）与各专家 `WireRoute`（~192 B）合并进同一段连续槽位（或在 `d_recv_inbox` 内采用“合并槽位 + 尾部 `epoch` 哨兵 / 每条 `meta` 带 `epoch`”）；
   - 单个 worker 把自己负责的所有 peer 的 ~`2 KB` 数据在 UB 中一次性排好，连续下发全部 MTE3 / URMA 写请求，**彻底删除 `send_peer_count` 里的逐专家 `DSB_DDR`（48 次 → 0 次中间屏障）**，仅在全部发完后按需做 1 次尾部发布/刷新。
2. **Stage 1 / Stage 2 向量化或 VF/SIMT 加速 + 提升多卡 `N_D`**：
   - 对标 v1 `asc_vf_call`，将 Stage 1 `topk_idx` 64 位校验与分桶、Stage 2 本地计数规约改为多核（`N_D=16`）+ VF/SIMT 并行，将 `Stage1RouteScan` 从 `44.8 us` 压至 **`< 10 us`**。

### 阶段 B：`CommBackend::kMte` 改为一跳 DirectPull（目标对齐 v1 MTE：`41 / 67 / 116 us`）
1. **远端 `input_x / input_x_sf` 直接注册进 UBMEM**：
   - 64 卡宿主通过 `HcclCommMemReg` 同步注册 `input_x` / `input_x_sf`（或将 `input_x / input_x_sf` 放入对称 buffer）并传入 `CommChannelDesc`；
2. **收端一跳直拉（`src_uses_push_payload(src) == false`）**：
   - 当 `backend == kMte` 时，发端完全跳过 `SendPayloadBatch` 与 `SendChunkReady`；
   - 收端在 `RecvPlanEmit` 解码 `(src_rank, token)` 后，直接通过已有 3-stage UB `mte_copy_routed_block_payload` 从远端 `peer_input_x[src_rank]` 一跳拉入本地 `X1 / SF1`，彻底消除 `1203 us` 发送与 `359 us` `RecvInboxWait`。

### 阶段 C：64 卡宿主接入 `kTileXrUrma` + `clock_align` + Fast-WQE（目标对齐 v1 URMA：`76 / 85 / 95 us`）
1. **接入 `clock_align`**：
   - 在 `dispatch_multirank_host.cpp`（或 Python 64p 驱动）中集成与 v1 同口径的 `--clock-align 1 --clock-align-lead-us 200000`，消除跨 8 机 launch 偏斜。
2. **接入 `libtile-comm.so`（`--backend urma`）**：
   - 参考 `csrc/backends/tilexr.hpp` 调用 `TileXRGetCommArgsHost`，获取 `args->udma` 与 `RemoteMemory`，将 `CommChannelDesc` 填为 `CommBackend::kTileXrUrma`；
   - 在设备侧 `transport.hpp` 中把 URMA 发送升级为 v1 已验证的 **2-Row / 4-SGE Fast-WQE 批提交 + 顺序同 QP 写（meta + count 零中间 `DSB_DDR`）**。
3. **分段自动选路（吸收 v1 BS=64/128 vs BS=256 实测结论）**：
   - **`BS ≤ 128`**：默认走 **一跳 `kMte DirectPull`**，完全避开 URMA `+18 ~ +26 us` 首包冷启动与 `INBOX_WAIT`；
   - **`BS ≥ 256`**：切 **`kTileXrUrma`（Fast-WQE）** 或 **首波 MTE DirectPull + 后续块 URMA Push（`HybridFirstWaveMte`）**，同时拿到 MTE 的低首包延迟（`~36 us`）与 URMA 的大包高吞吐（`~95 us`）。

### 阶段 D：整改后 64 卡复测验收指标（开 `clock_align`，`N_D ∈ {8, 12, 16}`，无打点 ACL Event）
| 验收项（64 卡，`E=384, P=6, F=1`） | 整改前（当前） | 整改目标（对标 v1） |
|---|---|---|
| 64 卡全量逐字节正确性（含空 rank + 3 轮复用 + `0xA5` 哨兵） | PASS（`kMte`） | **PASS（`kMte` + `kTileXrUrma` 双后端）** |
| `AIV_META` / `FirstExpertCnt`（`BS=256`） | 1338.3 us | **≤ 25 us** |
| `BS=64` Dispatch（`kMte DirectPull`） | 1909.7 us | **≤ 45 us**（对标 v1 `41.1 us`） |
| `BS=128` Dispatch（`kMte DirectPull`） | 2214.6 us | **≤ 72 us**（对标 v1 `67.2 us`） |
| `BS=256` Dispatch（`kMte DirectPull` / `kTileXrUrma`） | 2899.2 us | **≤ 120 us（MTE）/ ≤ 98 us（URMA）**（对标 v1 `116.8 / 95.1 us`） |

---

## 五、已完成落地的完整整改（阶段 A SIMT VF + 阶段 B DirectPull + 阶段 C URMA Fast-WQE + `clock_align`）

> 严格遵守模块边界：以下改动仅涉及 `deep_gemm/include/deep_gemm/megamoe_pooled/dispatch/{config,transport,dispatch,engine}.hpp` 与 `tests/megamoe_pooled/{dispatch_snapshot.asc,dispatch_multirank_host.cpp,test_dispatch.cpp}`，**未改动任何 Stage 0 公共头文件**。

### 5.1 本轮落地的核心修复（全量覆盖 5 个根因）
1. **1-hop `kMte DirectPull`（消除 Root Cause 1：`SendPayloadBatch 1203 us` + `RecvInboxWait 359 us`）**：
   - `dispatch/config.hpp`：复用 `kDispatchInput` 通道的 `remote_ctrl_offset / remote_ctrl_bytes`（零 `common.hpp` 改动，完全通过 Stage 0 `validate_comm_table`）指向对端 UBMEM 对称注册的连续 `[input_x | input_x_sf]` 区域。
   - `dispatch/dispatch.hpp` & `dispatch/transport.hpp`：通道支持 DirectPull 时，`peer_uses_push_payload == false`、`src_uses_push_payload == false`，发端 0 次 `SendPayloadBatch`、收端 0 次 `RecvInboxWait`，3-stage UB 流水直接一跳拉入本地 `X1 / SF1`（连续行合并为单次 burst + 远端加载 `NOTALLOC_DROP`）。
2. **512 线程 SIMT VF Stage 1 + Stage 2a（消除 Root Cause 2 & 5：`48 次串行 DSB_DDR` 与 `Stage 1 44.8 us`）**：
   - `dispatch/dispatch.hpp`：
     - DirectPull / 单卡路径新增 `__simt_vf__ vf_stage12a_direct_pull`（512 SIMT 线程/AIV，支持任意 `T=64/128/256/512/1024` 无 UB 长度上限）：单遍并行 64-bit `topk_idx` 校验 + 写 `Expect/ReturnMap` + UB `asc_atomic_add` 分桶 + 512 路并行 `asc_stcg` 写出所有 owned peers 的 `inbox_meta`（**0 次 GM atomic、0 次 `src_expert_routes` GM 往返**）→ **单次 `asc_threadfence()`** → 512 路并行发布所有 owned peers 的 `inbox_counts`。
     - URMA / Push 非紧凑路径新增 `__simt_vf__ vf_stage1_scan_owned_routes`（512 SIMT 线程/AIV，按 disjoint owned experts 分桶，**0 次 GM atomic**，支持任意 `T`）+ 批量 `stage2_send_owned_peers_ub`（专用每核 `8 KiB` `meta_send_staging_off`，每 peer 一次打包全部 meta + 连续 `L×8B` 计数 → 1 次 `DSB_DDR` → 顺序 WQE + 1 次 flush，彻底消除逐专家 `drain_all_data_queues()`）。
3. **256 线程 SIMT VF `vf_build_dispatch_fast_wqes`（2-Row/4-SGE Fast-WQE）+ 按 SQ 分组背景提交（吸收 `391685e`，消除 Root Cause 4）**：
   - `dispatch/config.hpp`：新增 `DispatchTileXRPeerCacheEntry`（64 B）、向后兼容的 48 B `DispatchTileXRChannel`（前 32 B 与原生 `tilexr::TileXRChannel` 二进制一致，由 `RunConfig::flags` bit 2 `kFlagTileXRFastWqe` 开启）、`DispatchFastWqeRange`（64 B）与共享位打包函数 `build_fast_wqe_word`。
   - `dispatch/transport.hpp`：新增 `__simt_vf__ vf_build_dispatch_fast_wqes`（256 线程 / 16 lane per job，一次构造最多 64 BBs = 4 KiB 的 2-Row/4-SGE 数据 WQE + 尾部 1-BB `chunk_ready` WQE；借助 UB `peer_exp_prefix` 跨专家边界拼满 2-Row/4-SGE，即使每专家仅 1 行也能两行合一 WQE）。
   - `dispatch/dispatch.hpp` & `dispatch/engine.hpp`：新增 `FastWqeSendState` 与 `step_fast_wqe_send_nonblocking`——Wave 0 首波优先发送全部 SQ 的 batch 0 并立刻让出 1 轮给收端拉数；Wave 1 背景波按物理 SQ 分组连续提交（如先刷完 Network SQ 再刷 FullMesh SQ，零 SQ 乒乓切换），永不阻塞本地 `Free[s]`。
4. **热路径同步清零 + `clock_align` + `--backend urma`（`libtile-comm.so`）（消除 Root Cause 3 与热路径隐形瓶颈）**：
   - `dispatch/engine.hpp`：删除 `pool_barrier(4u)`（`pool_barrier(3u)` 后每核本地前缀和并栈上缓存 `L <= 64` 专家计划）；Stage 2b 64× 冗余 `DSB_DDR` 压为每专家 1 次；消除热路径每次循环 70 次未缓存 `asc_load_dev`（`any_abort_active`）风暴；`DeviceIO::backoff()` 降为 16 cycles。
   - `tests/megamoe_pooled/dispatch_snapshot.asc`：同 `__mix__(1, 2)` 段内新增 `dispatch_clock_sync_kernel` / `dispatch_clock_sleep_until_kernel`（单 `.o` 文件）。
   - `tests/megamoe_pooled/dispatch_multirank_host.cpp`：单块对称缓冲区 `[d_ws | d_x | d_sf | d_clock_mailboxes]`，支持 `--backend mte`（HCCL UBMEM `direct|push`）与 `--backend urma`（`dlopen("libtile-comm.so")`、`TileXRCommInitRankWithSharedQpDomain`、`TileXRGetCommArgsHost`、`TileXRUDMAFullmeshQuery`，支持 `--intra-node mte|urma`）及 `--clock-align 1`。

### 5.2 当前验证状态（严格区分 WSL 与 A5 实机）
- **WSL2 Host（已实测 PASS）**：`bash tests/megamoe_pooled/run_dispatch.sh` 全部 6 关通过（11 头文件自包含 + Stage 0 + O2 13/13 含 `test_mte_direct_pull_1hop_and_zero_push` 与 `test_fast_wqe_bit_layout_and_channel_abi` + Python 解码 + ASan/UBSan + TSan）；`dispatch_multirank_host.cpp`（含 `TileXRDomainState` 与 `--backend urma`）在 `-Wall -Wextra -Werror` 下静态编译检查通过。
- **Ascend 950DT 64 卡实机（待绿区复测）**：尚未在 A5 集群 B 执行本轮复测，禁止用理论估算替代实测结果。

### 5.3 绿区 A5 64 卡复测命令（覆盖 `kMte DirectPull` 与 `kTileXrUrma Fast-WQE` 双后端）
```bash
# 1. 编译带 TileXR UDMA 支持的单 .o（同时覆盖 kMte DirectPull、kTileXrUrma Fast-WQE、clock_align）
bisheng -O2 --cce-aicore-arch=dav-c310 -std=c++20 -c \
  -Ideep_gemm/include -I$ASCEND_HOME_PATH/include -I$TILEXR_INSTALL/include \
  tests/megamoe_pooled/dispatch_snapshot.asc -o /tmp/dispatch_snapshot_tilexr.o

# 2. 编译多卡宿主（-ldl 动态加载 libtile-comm.so，同一份二进制同时支持 --backend mte 与 --backend urma）
/usr/bin/g++ -O2 -std=c++20 -pthread -Ideep_gemm/include -I$ASCEND_HOME_PATH/include \
  -L$ASCEND_HOME_PATH/lib64 -Wl,-rpath,$ASCEND_HOME_PATH/lib64 \
  tests/megamoe_pooled/dispatch_multirank_host.cpp -lascendcl -lhccl -ldl -o /tmp/dispatch_multirank_host

# 3A. 64 卡 kMte 1-hop DirectPull + SIMT VF Stage1/2a + clock_align（测 N_D=8 与 N_D=16）
/tmp/dispatch_multirank_host /tmp/dispatch_snapshot_tilexr.o <master_ip> <port> 64 <rank> <local_dev> \
  8 256 --backend mte --mte-mode direct --clock-align 1 --clock-align-lead-us 50000

# 3B. 64 卡 kTileXrUrma SIMT 2-Row/4-SGE Fast-WQE（跨机 URMA + 机内 MTE DirectPull）+ clock_align
/tmp/dispatch_multirank_host /tmp/dispatch_snapshot_tilexr.o <master_ip> <port> 64 <rank> <local_dev> \
  16 256 --backend urma --intra-node mte --tilexr-prefix $TILEXR_INSTALL --tilexr-domain 40 \
  --clock-align 1 --clock-align-lead-us 50000

# 3C. 64 卡 kTileXrUrma SIMT Fast-WQE + 机内 FullMesh QP（按 SQ 分组背景批）+ clock_align
/tmp/dispatch_multirank_host /tmp/dispatch_snapshot_tilexr.o <master_ip> <port> 64 <rank> <local_dev> \
  16 256 --backend urma --intra-node urma --tilexr-prefix $TILEXR_INSTALL --tilexr-domain 41 \
  --clock-align 1 --clock-align-lead-us 50000
```
