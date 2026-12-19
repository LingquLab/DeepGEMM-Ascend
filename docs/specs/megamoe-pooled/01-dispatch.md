# ① Dispatch · 从源 token 到专家行块

[总设计与 GM 信号表](README.md) · v2 定稿（`MM-001`~`MM-016`） · D 池负责人

直接对接 [FP4 权重展开](02-weights.md)、[GMM](03-gmm.md)、[SwiGLU](04-swiglu.md)、[Combine](05-combine.md)。

## 交付边界

D 同时承担源 rank 的路由发送和计算 rank 的接收。对每条有效 routed 路由，交付一行原始激活、scale、系数和可逆的回传信息；为每个本地 routed 专家发布总块数 `ExpertBlockCount[e]`（支持固定 3+3 权重池整专家换槽，`MM-016`）；为本地共享专家建立行块描述但**零拷贝跳过 `X1/SF1` 搬运**（`MM-012`）；维护可选接收统计。D 拥有行块分配权，不参与权重展开、路由权重乘法或返回归约。

## 输入、路由身份与校验边界

| 只读 GM | 有效内容 |
|---|---|
| `X`、`X_SF` | 源 rank 的 `E4M3FN[Tmax,H]`、`int16[Tmax,H/64]`，只读前 `T[r]` 行，保留原始位模式。调用结束前保持只读有效 |
| `topk_idx`、`topk_weights` | `int64[Tmax,P]`、`FP32[Tmax,P]`，第 `p` 列即原始 TopK 位置 |
| `Run`、通信表 | `epoch`、`R`、`E`、`Tmax`、`T[r]`、本地发送源注册区、对端注册区（明文基址口径）、D 独占物理 SQ/CQ、可选统计指针 |

源路由唯一标识为 `(epoch, src_rank, token, p)`。专家号 `e ∈ [0, E)` 时，目标 rank 为 `e / L`，本地专家为 `e % L`；`-1` 跳过且不访问对应权重，其余越界值报错。相同专家出现在不同 `p` 时保留独立身份；有效系数为 0 也有返回位置。

**映射范围与唯一性（`MM-011`）：**
- D 仅写入本 rank `t ∈ [0, T[r])` 的 `Expect[t]`（`P=32` 时 bit 31 合法，全 1 代表 32 路全有效）与 `ReturnMap[t, 0..P-1]`（无效写 `NONE`），不读写 `[T[r], Tmax)` 尾部；`T[r]==0` 直接发布 `RouteReady=epoch`。
- **源端 D 保证同源同轮 `return_id < P×Tmax` 严格唯一、每条有效路由仅派发一次**，发出前同步写入 `ReturnMap[t,p]` 与远端 `Row.return_id`。缺省取 `p×Tmax+t`，若采用紧凑编号同样由 D 分配固化，C 只认 `ReturnMap` 与 `Row.return_id`。
- 源端 D 按实际 `T[r]` 校验 token 范围；计算端 D 接收远端行时若未传各源 `T[src]`，仅按 `Tmax` 校验 `row.token`，**严禁用本卡 `T[r]` 过滤远端行**。
- 新 pooled 路径 Host 启动前校验 `P×Tmax < 2^31`（64 位防溢出）；沿用旧 8+24 位元数据打包路径时同时保留 `uint64(R)×Tmax×P < 2^24`。

## 对端 D 与本地各池的 GM 交接

跨 rank 路由交付 `epoch、目标本地专家、Row、X、X_SF`，遵循三种独立证据：请求入队、本地源读结束（含在 `DEnd` 排空条件内）、远端 Inbox 可读（带 `epoch` 有序通知）。若 D 采用零拷贝从 `X`/`X_SF` 直接发起 SGE 读，启动前须校验 `X`/`X_SF` 位于本地已注册可读范围内，否则经 D 独立已注册发送暂存区中转（`MM-014`）。所有独立信号与 `Block[B]` 均按 **128 B 隔离**，`Row[s,m]` 保持 **20 B 紧凑排列**（`Row_base + 2560*s` 写前 `20*valid` B，不要求填尾行），发布与等待统一走 ③ 提供的 `release/acquire` 原语（`MM-001`/`MM-002`）。

| 时点 | D 写入或等待 | 其他池可执行的动作 |
|---|---|---|
| 取得 `b` | 检查 `Free[s]==g-1`（`s=b%B, g=1+floor(b/B)`；初版默认配大 `B` 不回绕，`MM-007` 方案 7A） | C 是 `Free` 唯一写方 |
| 确定专家块数 | 写定各本地 routed 专家的总块数 `ExpertBlockCount[e]`（含 0 行空专家，128 B 隔离，`MM-016`） | G 判定专家 `e` 全部行块消费完毕即可发 `W1Free`/`W2Free`；W 对后续 `e≥3` 空专家可跳过搬运 |
| 确定行集 | 填 `Block[s]`（128 B 槽）与 `Row[s, 0..valid-1]`（20 B/行），发布 `PlanReady[s]=g` | G 识别专家与行范围，S 读 `Block`/routed `Row.alpha`，C 定位回传 |
| 输入到齐 | routed 填 `X1[s, 0..valid-1, :]` 与 `SF1` 后发 `XReady[s]=g`；**shared 跳过 `X1/SF1` 搬运直发 `XReady[s]=g`**（`MM-012`） | G1 读输入（shared 按 `Block.first` 直读只读 `X/X_SF`）；D 此后不再修改该槽 |
| 本 rank 收尾 | 写定 `nblocks` 与已启用可选统计区，排空全部发出输入传输与本地源读，发布 `DEnd=epoch` | G、S、C 按 `nblocks` 核对总块数并退出；D 随之彻底退出（`MM-006` 方案 A） |

每个专家的 `[first, first+valid)` 互不重叠且完整覆盖实际接收行；不同源 rank 可同块，专家不可混块；尾块有效行紧排在 `[0, valid)`，不得产生空块。`F>0` 时，D 为本地 token 生成 shared 行块（`Row=(r,t,NONE,NONE,1.0)`，`F=2` 仍建一组行块 `J=2I`），**不搬运 `X1`/`SF1`**、不占 TopK 位、不跨卡发送、不计入 routed 统计，并优先发布以尽早启动 shared GMM1。

**可选统计区（`MM-010`）：** `Run` 提供 `expert_recv_stats`（`uint32[R,L]`，128 B 对齐）与 `cumulative_local_expert_recv_stats`（`int32[L]`，128 B 对齐）两个可选指针（空指针=关闭）；开启时仅统计 routed 有效行（后者保留原累计值并每轮累加一次），在 `DEnd` 前保证可见。

## 与 Combine、入口共同确认

- **SQ/CQ 分别互斥（`MM-009`）**：D 与 C 各自独占跨机 QP 与机内 FullMesh 队列，启动前按 `(device, domain)` 对 D/C 的 **SQ 集合** 和 **CQ 集合分别校验互斥**（含跨 peer 别名与控制队列），队列数与 AIV 数独立配置。
- **跨轮握手与 `PeerAbort` 方案 A（`MM-006`）**：跨轮复用采用单活动区 + 按 `last_used_epoch` 显式跨 rank 可写确认（兼容 `epoch=7` 等任意非零首轮）。D 在活跃期（`DEnd` 前）经自身独立控制通道转发本地 `Abort` 至各对端 128 B 对齐的 `PeerAbort[r]=epoch`，发布 `DEnd` 后即彻底退出，后半程异常广播由 C 接管。
- **活性保障（`MM-013`）**：已发布 `PlanReady[s]=g` 的行块，其 `XReady[s]=g` 必能在不等待其他块 `Free` 的前提下到达；D 发送路径绝不等待本地 `Free` 或 `Y`。

## 独立验收

- TopK 为 `[13, -1, 13]` 时位置 0 和 2 分配不同 `return_id`，`Expect=101₂`；更改位置 1 权重无影响；测非默认紧凑 `return_id` 与 `P=32` 全有效。
- 同专家 129 行拆 128 行 + 1 行两块且 `ExpertBlockCount[e]=2`；测 `B=1` 截住首次 `Free` 确认未覆写，再测大 `B` 一字排开。
- 测 `F=1/2` 下 shared 块跳过 `X1/SF1` 搬运并最快发布；测本地 `T=0` 代算远端大 token 号（不被本地 `T` 误杀）及完全无输入（`nblocks=0`、`ExpertBlockCount` 全 0）正常退出。

---

## 模块详细设计（D 池 v2 内部实现方案）

> 以下设计严格基于已合入阶段 0 的唯一公共头文件 `deep_gemm/include/deep_gemm/megamoe_pooled/common.hpp`（`kProtocolVersion == 2`、`MM-001`~`MM-016`）展开，零私有协议副本。
> - 跨模块历史评审结论见 [方案细化待定文档.md](方案细化待定文档.md) 与 [待确定项/01-dispatch.md](待确定项/01-dispatch.md)；
> - 仅影响 Dispatch 模块内部实现与性能选型的待确认事项见 [01-dispatch-internal-open-items.md](01-dispatch-internal-open-items.md)。

### 1. 计算资源需求与池大小可配置性

- **核类型**：D 池仅使用 AIV，不占用任何 AIC，不访问 L1/L0A/L0B/L0C。
- **标准池级设备入口与任意池大小**：实现 `common.hpp`（`entry.hpp`）规定的唯一入口：
  `__aicore__ void run_dispatch_pool(const RunConfig& run, uint32_t local_id, uint32_t pool_size);`
  合法范围 `1 ≤ pool_size ≤ 64`（实际由 `PoolMap` 保证四 AIV 池之和 ≤ 64）。内部任务划分、队列映射、池内 barrier 全部按 `(local_id, pool_size)` 参数化，禁止固定 32 核假设，禁止设备侧可变静态全局变量。
- **物理通信队列归属（`MM-009`/`MM-014`）**：
  - 入口先调用公共 `validate_run_config(run)`，再调用 Dispatch 模块私有校验 `dispatch::validate_dispatch_config(run)`，补全校验：`pool_size[kD] >= 1`、`T[r] > 0` 时输入指针非空且无 64 位溢出、`d_send_staging`/`d_recv_inbox` 满足最小布局字节数、多卡模式下全部远端 peer 均具备 `kDispatchInput` 与 `kAbortControl` 通道且发送源注册边界合法。
  - 每个物理 SQ/CQ 静态绑定唯一 `owner_worker_id < pool_size[kD]`，保证同一 SQ/CQ 的 WQE 写入、Doorbell 提交与 CQE 回收始终由单 AIV 完成。
  - 当可用独占 QP 数 `Q_D < pool_size` 时，仅持有通道的 worker 驱动远端发送队列，全部 `pool_size` 个 AIV 共同参与源端路由扫描、元数据聚合与本地 `X1/SF1` 成块搬运。
- **推荐资源配置参考（待 Ascend A5 实机调优）**：

| 部署规模 | 推荐 `N_D` | 依据 |
|---|---:|---|
| 单卡（`R=1`） | 4 ~ 8 | 无跨卡通信，仅本地分桶与 GM↔UB↔GM 搬运，4~8 AIV 即可逼近片内 MTE 带宽上限 |
| 单机机内（`R=8`） | 8 ~ 12 | 机内 7 个 peer 可走 MTE 直读/直写或独立 FullMesh QP，每 AIV 负责 1 个 peer 通道 |
| 跨机（`R=16/32/64`） | 12 ~ 16 | EP64 下 16 AIV 对应每核 4 个 peer，兼顾 Fast-WQE 发射率与收端 4-Row 批量搬运吞吐，为 W/S/C 留出 48~52 AIV |

### 2. 多核任务划分、执行状态机与防死锁设计

D 池一次 `epoch` 调用按五个清晰阶段推进（Stage 0..4），所有阶段均受 `poll_any_stop(run)` 保护，且在 Stage 3 采用 **Send / Recv / Shared 非阻塞协同循环**，杜绝小核数（`N_D=1`）或小槽位数（`B=1`）下的跨卡死锁。

```mermaid
flowchart TD
    S0["Stage 0 局部重置"] -->|融合路径| F["SIMT 路由扫描并发送元数据和计数"]
    S0 -->|回退路径 phase 1| S1["路由扫描和分桶"]
    S1 -->|phase 2| S1B["发布 RouteReady 并优先发射 Shared 块"]
    S1B --> M["发送元数据和计数"]
    F --> R["核 0 汇总完成标记并发布 RouteReady"]
    F --> S2["Stage 2b 归约计数并发布 ExpertBlockCount"]
    M --> S2
    R --> S2
    S2 -->|"Barrier(phase=3)"| S3["Stage 3: 非阻塞协同主循环 (Send ∥ Recv/Emit ∥ Shared 尾块)<br/>Send 永不等待本地 Free[s]；Recv 非阻塞测 Free[s]==g-1 → PlanReady → XReady"]
    S3 -->|"全部块 XReady 且全部发送源读排空"| S4["Stage 4: Barrier(phase=5) → local_id==0 写 nblocks & DEnd=epoch"]
```

#### Stage 0：非零化私有区初始化与 Epoch-Stamped Barrier
- **关键约束（`MM-006`）**：`RegionTable` 中的 `d_send_staging` 和 `d_recv_inbox` 位于 `local_signal_zero_begin..end` 之外，**跨轮不会被 `zero_local_signals_host` 自动清零**。
- **无竞态初始化方案**：
  - 在 `d_send_staging` 头部为每个 worker 分配独立 128 B 槽位 `barrier_slot[64]`，存 64 位标签 `(uint64_t{epoch} << 32) | phase`。由于每轮 `epoch` 非零且变化，上一轮残留的 `(prev_epoch, phase)` 绝不会误匹配本轮 `(epoch, 1)`。
  - 进入 Stage 0 后，每个 worker 清零自身归属的 `worker_errors[local_id]`、自身分片范围的 `src_expert_count[e_begin..e_end)`；`local_id == 0` 初始化共享标量控制字（`next_block_b = 0`、`shared_next_idx = 0`、`routed_next_task = 0`、`compact_rid_cursor = 0`、`error_claimed = 0`、`peer_abort_sent = 0`）。
  - 仅回退路径执行 **Barrier(phase = 1)**（每核向自身 `barrier_slot[local_id]` 写 `(epoch, 1)` 后轮询所有 `0..pool_size-1` 达到 `(epoch, >= 1)`，同时检查 `poll_any_stop`）。

#### Stage 1：源端 64 位路由扫描、`Expect`/`ReturnMap` 与 `RouteReady`
- **任务划分**：`Expect` 和 `ReturnMap` 按 token 分核。SIMT 路径各核扫描完整 TopK，仅为本核负责的专家在 UB 计数和分桶；若 `T[r] == 0`，所有核跳过扫描、严禁解引用 `input_x`/`input_x_sf`/`topk_idx`/`topk_weights`。
- **64 位严格校验**：强制按 `int64_t` 读取 `topk_idx[t * P + p]`：
  - `e == -1`：跳过且**严禁读取 `topk_weights[t * P + p]`**，`ReturnMap[t * P + p] = kNone`，不置 `Expect[t]` 第 `p` 位。
  - `0 ≤ e < E`：置 `Expect[t] |= (uint32_t{1} << p)`（`p ∈ [0, 31]`，无 UB）；
    - 缺省模式：`return_id = p * Tmax + t`（Host 已校验 `P * Tmax < 2^31`）；
    - 紧凑模式（`run.flags & kFlagCompactReturnId`）：通过源端原子递增（或两趟前缀和）分配连续唯一 `return_id ∈ [0, P * Tmax)`，保证同源同轮严格唯一、仅派发一次；
    - 写入 `ReturnMap[t * P + p] = return_id`；回退到标量分桶时通过原子递增在 `src_expert_count[e]` 上申请槽位，将 `{token_topk_idx, return_id, alpha_bits}` 写入 `src_expert_routes[e, slot]`。若超 `slot_cap` 记录 `ErrorCode::kInsufficientCapacity`。
  - 其余任意 64 位越界值（`e < -1` 或 `e ≥ E`，含高 32 位非零如 `0x1_00000000`）：立即记录 `ErrorCode::kInvalidParamOrRoute` 到 `worker_errors[local_id]` 并触发池内中止。
- **发布 `RouteReady`**：融合路径由核 0 等待各核完成标记，其他核可直接推进 Shared 和 Stage 2b。仅回退路径执行 **Barrier(phase = 2)**；若任一核有错，由 `local_id == 0` 汇总首个错误调用 `publish_pool_error_and_abort(run, PoolId::kD, ...)` 并（多卡时）经 D 的 `kAbortControl` 通道广播 `PeerAbort[r] = epoch` 后退出；无错则 `local_id == 0` 执行 `DSB_DDR` + `release_signal_after_pipe_s(route_ready, epoch)`（`T[r] == 0` 同样发布）。

#### Stage 1b：Shared 行块优先双零拷贝发射（`MM-012`）
- 当 `F > 0 && T[r] > 0` 时，总 shared 块数为 `num_shared_blocks = ceil(T[r] / kBlockM)`（`F = 2` 仍仅生成一组 shared 块，不跨卡发送、不计入 routed 统计）。
- **零延迟起跑**：在 `RouteReady` 发布后、跨卡 routed 计数尚未回齐之前，若空闲槽允许（大 `B` 时全部发射；小 `B` 时单轮首批最多占 `max(1, B / 2)` 槽以防饿死 routed），D 直接把 shared 块写入 `Block[s]` 与 `Row[s, 0..valid-1]`（`(r, first + m, kNone, kNone, 1.0f)`），发 `PlanReady[s] = g`，**跳过 `X1/SF1` 搬运**直接发 `XReady[s] = g`，立刻启动 GMM1 共享专家计算。

#### Stage 2：跨卡元数据/计数交换、`ExpertBlockCount[e]` 与可选统计发布（`MM-010`/`MM-016`）
- **元数据线格式（双模式统一）**：
  - **默认 8 B 紧凑模式**：`uint64_t rec = (uint64_t{alpha_bits} << 32) | (1ull << 31) | uint64_t{token_topk_idx}`，相比 20 B `Row` 节省 60% 元数据流量，收端按 `token = idx / P`、`topk_pos = idx % P`、`return_id = topk_pos * Tmax + token` 还原；
  - **非默认紧凑 `return_id` 16 B 扩展模式**：`struct CompactWireRoute { uint32_t token_topk_idx; uint32_t return_id; uint32_t alpha_bits; uint32_t epoch; }`，显式随路携带 D 固化的 `return_id`，使 C 无需反推公式。
- **带 `epoch` 源计数**：每对 `(dst_rank, e_local)` 发送 `uint64_t packed = (uint64_t{epoch} << 32) | count`（含 `count == 0`），收端仅判 `(packed >> 32) == epoch` 即可确认到达，不依赖入口清零 `d_recv_inbox`。
- **聚合与立即发布 `ExpertBlockCount[e]`**：
  - 全池 worker 按 `e_local ∈ [0, L)` 切分并行归约 `R` 个源计数，生成源前缀和 `expert_src_prefix[e_local, 0..R]` 与总行数 `expert_total_rows[e_local]`；
  - 计算 `expert_blocks = (expert_total_rows[e_local] + kBlockM - 1) / kBlockM`（0 行空专家为 `0`），立即按 `MM-016` 写 `ExpertBlockCountSlot`：`slot->count = expert_blocks` → `DSB_DDR` → `store(&slot->ready_epoch, epoch)`，第一时间通知 W 池跳过后续空专家并通知 G 池整专家释放条件；
  - 同步写出已启用的可选统计区：`expert_recv_stats[src * L + e_local] = count`；若 `cumulative_local_expert_recv_stats != 0`，对 `cumulative_local_expert_recv_stats[e_local]` 累加 `expert_total_rows[e_local]` 一次（仅 routed，不含 shared）。
- **远端行安全校验（`MM-011`）**：收端解码远端路由时严格校验 `token < Tmax`、`topk_pos < P`、`return_id < P * Tmax`，**严禁用接收方本地 `T[r]` 过滤远端行**。

#### Stage 3：可插拔传输后端与非阻塞协同主循环（防死锁 + 低 TTFB）
将“行块调度与公共 GM 协议层”与“跨卡载荷传输后端”解耦，支持按 `CommChannelDesc::backend` 选路：
- `CommBackend::kLocalCopy`（`R = 1` 与本地自环）：直接从本地 `input_x`/`input_x_sf` 经 UB 3-stage 流水搬运到 `X1`/`SF1`；
- `CommBackend::kMte`（机内/纯 MTE 写路径）：发送端使用 3-stage 4-row 聚合异步 `MTE2 || MTE3` **直接写对端 `d_recv_inbox`** + 批尾 `chunk_ready`，收端从本卡 `d_recv_inbox` 经 3-stage UB 流水搬运到 `X1`/`SF1`；
- `CommBackend::kUrma` / `CommBackend::kTileXrUrma`（跨机高吞吐写路径）：发送端使用 `TileXR` 独占物理 SQ/CQ 256 线程 SIMT 2-Row/4-SGE Fast-WQE 零拷贝（若 `X`/`X_SF` 已注册）或经 `d_send_staging` 中转（`MM-014`）推送到对端 `d_recv_inbox`，收端从 `d_recv_inbox` 经 3-stage UB 流水搬运到 `X1`/`SF1`；
- **纯写 + 提前 Wave-0 + 消费序广度优先调度**：所有跨卡载荷均严格走**写（Push）**，严禁跨卡读；Stage 1+2a 完成后、Stage 2b 等待远端计数前，各核立即发射 Wave-0（`cur_batch = 0`，优先覆盖 `e_local = 0`；URMA 先敲 Doorbell 异步发包，再推机内 MTE 写），与 Stage 2b 及共享专家计算完全重叠；后续 Stage 3 严格按消费波次（`cur_batch = 1, 2, ...` 跨全部 owned peer 广度优先推进），避免单 peer 深度优先饿死其余接收卡。

**核心防死锁不变量（`MM-013`）**：
1. **Send 永不等待本地 `Free[s]`**：即使本地全部 `B` 个槽均被占用，发送状态机仍持续推进发往所有 peer 的数据与就绪标记，并回收自身 CQ。
2. **非阻塞槽位获取**：worker 领取逻辑块任务后先按非阻塞检查 `acquire_signal_eq(block_free[s], g - 1)`；未释放时立即让出控制权继续推进 `step_send()`、`poll_cq()` 与 `poll_any_stop()`，保证 `N_D = 1, B = 1` 下绝不死锁。
3. **两级发布与零拷贝分支**：
   - routed 块：写 `Block[s]`（128 B 槽）与 `Row[s, 0..valid-1]`（20 B/行）→ `release_signal_after_mte3(plan_ready[s], g)` → 搬运 `X1[s, 0..valid-1, :]` & `SF1[s, 0..valid-1, :]` → `release_signal_after_mte3(x_ready[s], g)`；
   - shared 块：写 `Block[s]` 与 `Row[s, 0..valid-1]` → `release_signal(plan_ready[s], g)` → 跳过 `X1/SF1` → `release_signal(x_ready[s], g)`。

#### Stage 4：传输排空、`nblocks` 与 `DEnd`
- 所有发送 worker 排空其独占 SQ/CQ（确保本地发送源读彻底结束，且满足 `MM-014` 三种独立证据中的本地源读退役条件）；
- 所有本地 routed 块与 shared 块均已发布 `XReady`（含 `nblocks == 0` 场景）后，全部 `pool_size` 个 worker 执行 **Barrier(phase = 5)**；
- 若过程中发生任何错误或外部 `Abort`/`PeerAbort`，禁止发布 `DEnd`，先向对端广播 `PeerAbort[r] = epoch`（若为本地触发且 `R > 1`）并排空在途访问后退出；
- 无异常时由 `local_id == 0` 写入 `nblocks = total_routed_blocks + total_shared_blocks`，执行 `DSB_DDR` 后发布 `DEnd = epoch`，D 池彻底退出（后续异常广播由 C 接管）。

### 3. D 池私有 GM 区域划分（复用 `RegionTable::d_send_staging` 与 `d_recv_inbox`）

不修改公共 `RegionTable`，D 池所有内部状态统一切分在 `d_send_staging`（本 rank 私有控制 + 源端分桶 + 发送暂存）与 `d_recv_inbox`（跨 rank 接收计数 + 接收元数据 + 接收载荷 + 批次就绪），全部子区域按 128 B 对齐、全程 64 位防溢出计算，由唯一辅助函数 `dispatch::compute_private_layout(shape, pool_size, opts)` 计算并在 `validate_dispatch_config` 中校验容量。

| 归属公共区 | 内部子区域 | 物理形状 / 对齐 | 用途 |
|---|---|---|---|
| `d_send_staging` | `barrier_slots` | `uint64[64]`（128 B 步长，8 KiB） | Stage 0..4 Epoch-Stamped 每核到达槽 |
| `d_send_staging` | `ctrl_scalars` | 若干 128 B 隔离原子控制字 | `next_block_b`、`shared_cursor`、`routed_cursor`、`compact_rid_cursor`、`error_claimed`、`peer_abort_sent` |
| `d_send_staging` | `worker_errors` | `ErrorSlot[64]`（128 B 步长，8 KiB） | 每 worker 独立首错槽，由 `local_id == 0` 汇总写 `Error[0]` |
| `d_send_staging` | `src_expert_count` | `uint32[E]`（128 B 对齐） | Stage 1 源端每专家发送计数 |
| `d_send_staging` | `src_expert_routes` | `SrcRouteEntry[E, src_slot_cap]`（8 B/项） | 源端按专家分桶的 `(token_topk_idx, return_id)` 列表 |
| `d_send_staging` | `expert_block_plan` | `ExpertPlan[L]` + `uint32[L, R+1]` | Stage 2 聚合后的每本地专家源前缀和与全局逻辑块起止号 |
| `d_send_staging` | `send_payload_staging` | `uint8[send_staging_rows, row_stride]` | 当 `X/X_SF` 未直接注册网卡时，发送端已注册中转暂存区（`MM-014`） |
| `d_recv_inbox` | `inbox_counts` | `uint64[R, L]`（128 B 对齐） | 跨 rank 带 `epoch` 源计数 `(epoch << 32) \| count` |
| `d_recv_inbox` | `inbox_meta` | `WireMeta[L, R, recv_slot_cap]`（16 B/项兼容双模式） | 接收端按 `(e_local, src_rank)` 存放路由元数据 |
| `d_recv_inbox` | `inbox_payload` | `uint8[R, max_rows_per_src, row_stride]` | `row_stride = H + (H/64)*2`，远端推送的 `X + X_SF` 载荷区 |
| `d_recv_inbox` | `inbox_chunk_ready` | `uint64[R, max_batches]`（128 B 步长） | 写入 `epoch`，标记对应 batch 载荷对接收端可见 |

### 4. UB 片上资源规划（Ascend A5 256 KiB UB）

实际窗口由 `transport.hpp` 的 `kUbDispatchWindowBytes` 和各段对齐偏移决定。Stage 1、Stage 2a 与 Stage 3 复用同一段空间，峰值取三个阶段末地址的最大值。编译时检查窗口不超过 `UBSizeBytes`，编译器另需 VF 栈预留。

| 阶段 | UB 使用与流水 |
|---|---|
| 路由与元数据 | SIMT 在 UB 维护专家归属与计数，并在结束时直接由 `ub_cnt` 写入持久发送前缀 `ub_send_prefix`（零 GM 读）。回退打包路径由 SIMD 生成 8 B 或 16 B 元数据再交给 MTE3。 |
| 提前 Wave-0 与发送 | Stage 1b 后、Stage 2b 前立即发射 `cur_batch = 0`（消费序首波）；URMA 双缓冲存放 Fast-WQE（Ballot + Shuffle 单次查表），MTE 复用 72 KiB Pull 窗口做 3-stage 4-row 聚合异步 `MTE2 \|\| MTE3` 写对端 inbox；Stage 3 按 `cur_batch = 1, 2, ...` 广度优先推进，SQ 拆批续发保持原 Ready 边界。 |
| 接收 | Stage 3 建表从 UB 中相邻专家前缀之差计算接收偏移。SIMT 生成 Row 时复用 `kUbRowBufOff` 保存源段末行的后一位置，仅核查远端源依赖的批次并保留游标。本地 `d_recv_inbox`（及自环 `input_x`）由 MTE2/MTE3 三级流水搬运至 `X1/SF1`。 |

### 5. 同步原语与 Ascend A5 L2 Cache 策略

- **跨模块同步（`MM-002`）**：一律调用 `common.hpp`（`sync.hpp`）提供的 `release_signal_after_mte3`、`release_signal_after_pipe_s`、`acquire_signal_eq`、`poll_any_stop`、`publish_pool_error`，禁用普通赋值 + `dcci` 或裸 `volatile` 轮询。
- **L2 Cache 策略（内部可调，不影响协议正确性，`MM-004`）**：
  - 读本地 `X`/`X_SF`：`NORMAL_LAST_VICTIM` 或 `NOTALLOC_KEEP`（复用同 token 多 TopK 命中）；
  - 读一次性 `inbox_payload`：`NOTALLOC_DROP`（消费即弃，不挤占 128 MiB L2 中的权重与 `X1/GU`）；
  - 写 `X1`/`SF1` 供 32 AIC 消费：`kWriteThroughShare`（mode 12）；
  - 机内 MTE 写对端 Inbox：`NOTALLOC_CLEAN`。

### 6. 定量访存分析与后端选型参照

以联调样例 `H=5120, I=2304, P=6, E=384, R=64 (L=6), F=1` 均衡路由为例（理论访存量，非实机耗时）：

| 指标 | `T=1024` | `T=256` | 说明 |
|---|---:|---:|---|
| 单行载荷（`X + SF1`） | 5,280 B | 5,280 B | `5120 + (5120/64)×2` |
| 单卡 routed 接收总行数 / 行块数 | 6,144 行 / 48 块 | 1,536 行 / 12 块 | 每块最多 128 行 |
| 单卡 routed 载荷总量 | 30.94 MiB | 7.73 MiB | — |
| **Shared 搬运开销（v2 `MM-012` 双零拷贝）** | **0 B**（省 10.32 MiB） | **0 B**（省 2.58 MiB） | 跳过 `X1`/`SF1` 搬运，直发 `XReady` |
| 单卡 8 B 默认元数据总量（vs 20 B） | 48 KiB（省 72 KiB） | 12 KiB（省 18 KiB） | — |

> 已有 64 卡耦合基线实测参照（非池化实测值）：BS64/128 下 `MteDirectPull` 领先 `Fast-WQE` 22.3 / 8.1 µs（因首波 `INBOX_WAIT` 22.7~27.7 µs 拖慢首个 GMM1 开算）；BS256 下 `Fast-WQE` 稳态反超 13.2 µs。池化版初版以 `LocalCopy`（单卡）与 `Mte`（多卡默认）打底，同步提供 `TileXrUrma` 发送通道与首波混合切换框架，待第四阶段 Ascend A5 实机测量标定切换阈值。

### 7. 边界场景与异常处理矩阵

| 场景 | D 池预期行为 |
|---|---|
| `T[r] = 0`，无远端输入 | 不解引用 `X/X_SF/topk`，发 `RouteReady=epoch`，发全部 `ExpertBlockCount[0..L-1]=(0, epoch)`，写 `nblocks=0`，发 `DEnd=epoch` |
| `T[r] = 0`，有远端输入（含远端 `token > 0`） | 发 `RouteReady=epoch`；按 `Tmax`（非 `T[r]`）校验远端行，正常交付 routed 行块与 `ExpertBlockCount`，不生成空 shared 块，写实际 `nblocks` 与 `DEnd=epoch` |
| `topk_idx` 含 `-1` 或全为 `-1` | `-1` 跳过、严禁读 `topk_weights`、`ReturnMap=kNone`、`Expect` 对应位为 0；全 `-1` 且 `F=0` 时 `nblocks=0` |
| 同 token 重复专家 `[13, -1, 13]` | 位置 0 和 2 独立路由、不同 `return_id`、`Expect = 0b101`；改位置 1 权重无任何影响 |
| 非默认紧凑 `return_id` | D 分配连续唯一 `return_id < P×Tmax`，同时写 `ReturnMap[t,p]` 与 `Row.return_id`，跨卡经 16 B 扩展元数据传递 |
| `P = 32` 全有效 | `Expect[t] = 0xffffffffu`（bit 31 合法，无移位 UB） |
| 有效路由且 `alpha = 0.0f` | 保留 `Expect` 位与 `ReturnMap`，`Row.alpha = 0.0f` |
| 空专家 / 尾块（129 行） | 空专家不产块且 `ExpertBlockCount[e] = 0`；129 行产 `valid=128 (first=0)` 与 `valid=1 (first=128)` 且 `ExpertBlockCount[e] = 2` |
| `F = 0 / 1 / 2` | `F=0` 无 shared 块；`F=1/2` 均仅生成一组 shared 块，**跳过 `X1/SF1` 搬运**直发 `XReady`，不计入 routed 统计 |
| `B = 1` 与 `N_D = 1..16` | 非阻塞轮询 `Free[s] == g - 1`；截住首次 `Free[0]` 时槽 0 `Block/Row/X1/SF1` 严禁覆写；Send 永不阻塞在 `Free` 上 |
| 多轮复用（`epoch=7 → 12`） | `d_send_staging`/`d_recv_inbox` 无需外部清零即可靠 epoch 标签安全复用，`cumulative_local_expert_recv_stats` 准确累加 |
| 非法 64 位 `topk_idx`（含高 32 位非零）/ 容限超界 / 队列错误 / 外部 `Abort`/`PeerAbort` | 停领新块、绝不伪造 `PlanReady`/`XReady`/`DEnd`；首错写 `Error[0]` + `Abort[0]=epoch` + `local_stop=epoch`；多卡在 `DEnd` 前广播 `PeerAbort[r]=epoch`，排空后退出 |

### 8. 代码目录结构（遵循 README §6.2 & §7）

```text
deep_gemm/include/deep_gemm/megamoe_pooled/dispatch/
├── trace.hpp         # 零开销 PhaseTrace 兼容发送/接收侧细粒度打点与 Host 汇总/Chrome JSON 导出
├── config.hpp        # D 池私有布局计算、DispatchOptions、Host 校验 validate_dispatch_config、64 位越界检查
├── transport.hpp     # A5 设备侧 MTE 3-stage 搬运流水 + TileXR UDMA SQ/CQ 发送与 PeerAbort 控制发信
├── engine.hpp        # Host/Device 共用核心状态机（模板化 IO/kEnableTrace，覆盖 Stage 0..4、非阻塞协同循环、双模式元数据）
└── dispatch.hpp      # 标准设备入口 run_dispatch_pool / run_dispatch_pool_traced（#ifdef __CCE__ DeviceIO 适配）

deep_gemm/mega/
└── dispatch_pooled_trace.py   # PhaseTrace 二进制解码、Send/Recv 包络与 TTFB 汇总、Chrome/Perfetto 导出

tests/megamoe_pooled/
├── test_dispatch.cpp          # WSL/CPU 全量功能、接口、边界、多核多线程、多 rank 模拟、打点与异常单测
├── run_dispatch.sh            # WSL 一键验证脚本（自包含头检查 + Stage 0 + O2 + Python 解码 + ASan/UBSan + TSan）
├── dispatch_snapshot.asc      # Ascend A5 单卡独立核函数编译入口（零开销基准入口 + 独立 traced 入口）
├── dispatch_multirank_host.cpp # MTE 和 URMA 多卡验证与计时
└── dispatch_snapshot_host.cpp # Ascend A5 单卡实机运行、冷/热 L2 计时与独立打点采集 Harness
```

### 9. 无侵入发送/接收侧打点设计（接入仓库 `PhaseTrace` 体系）

对照仓库既有两套打点工具（`tilexr/main` 耦合版 96-lane `PipelineTimer` 与 `ep64_dispatch/phase_trace.hpp` 通用按核 append-only `PhaseTrace`），池化 Dispatch 核数可变（`N_D ∈ [1, 64]`，无固定 `1 AIC + 2 AIV` 绑定），因此直接沿用仓库 `PhaseTrace` 二进制格式（`kPhaseTraceMagic = 0x44474d4d54524333ULL`，64 B/行，每核独立 128 B 对齐 lane），并遵守四条无失真铁律：

1. **编译期零开销（`template <bool kEnableTrace>`）**：默认生产入口 `run_dispatch_pool`（`DEEP_GEMM_POOLED_DISPATCH_TRACE=0`）实例化 `Engine<DeviceIO, false>`，时间状态结构体为空（1 B），**0 条额外指令、0 额外寄存器、0 GM 流量**；实机计时与打点严格分轮运行（参考 `docs/megamoe-clock-align.md`）。
2. **严禁为打点额外排空或插屏障**：绝不为取时间戳插入额外 `DSB_DDR`、`pipe_fence`、`data_q.flush()` 或 `data_q.drained()`，仅在真实热路径的自然边界记录 1 cycle 的 `asc_get_system_cycle()`，向本核私有 GM lane 顺序写记录（零原子、零跨核竞争），退出时写一次 64 B lane 头（由 Host 在 stream 完成后读取）。
3. **自旋等待合并打点（杜绝刷屏与溢写）**：`kPoolBarrierWait`、`kRecvCountWait`、`kRecvFreeWait`、`kRecvInboxWait`、`kSendSqBackpressure`、`kStage4SendDrain` 均只在**首次未就绪→最终就绪**时合并输出 **1 条记录**（附 `poll_iters`），首次即命中时不写 0-cycle 噪声记录。
4. **发送侧 vs 接收侧细粒度拆解（快速定位瓶颈）**：
   - **Send 侧（`kTraceSideSend`）**：`kSendMetaIssue`（元数据发包）、`kSendCountIssue`（源计数发包）、`kSendPeerFlush`（Doorbell 提交）、`kSendPayloadBatch`（载荷批下发 + `chunk_ready`）、`kSendSqBackpressure`（SQ/CQ 满反压）、`kStage4SendDrain`（Stage 4 自然排空尾延迟）；
   - **Recv 侧（`kTraceSideRecv`）**：`kRecvCountWait`（跨卡慢源计数等待）、`kRecvExpertPlanPub`（`ExpertBlockCount[e]` 发布）、`kRecvFreeWait`（下游 C 槽位反压）、`kRecvPlanEmit`（解码 `Block`/`Row` + `PlanReady`）、`kRecvInboxWait`（跨卡载荷 `INBOX_WAIT`）、`kRecvPayloadCopy`（`X1`/`SF1` 搬运 + `XReady`）、`kRecvBlockEnvelope`（整块端到端包络）；
   - **关键 TTFB 锚点**：`kRouteReadyPublish`、`kSharedBlockEmit`（零拷贝首块）、`kRecvExpertPlanPub`、`kRecvPlanEmit`、`kRecvPayloadCopy`、`kDEndPublish`。

