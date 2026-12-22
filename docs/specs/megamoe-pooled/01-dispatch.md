# ① Dispatch · 从源 token 到专家行块

[总设计与 GM 信号表](README.md) · v2 定稿（`MM-001`~`MM-016`） · D 池负责人

直接对接 [FP4 权重展开](02-weights.md)、[GMM](03-gmm.md)、[SwiGLU](04-swiglu.md)、[Combine](05-combine.md)。

已实现[连续收发流水重构](#连续收发流水重构)，暂缓[512 B 直接哨兵方案](#512-b-直接哨兵方案评审稿)。[低时延全写与动态成块设计](#低时延全写与动态成块设计) 已实现按到达行成块。公共接口沿用 v2，文末保留原基线说明。

## 独立测试与 EP64 选型

[Host 回归及联调契约](01-dispatch-validation.md) 覆盖 CPU 参考结果、信号与异常退出。[A5 复测说明](01-dispatch-a5-handoff.md) 给出独立编译、逐字节验证和 msprof 采集方法。

- **通信选择**。EP64 先按 16 个 D AIV 做对照。独立多卡 Host 使用 `--backend urma --intra-node auto --urma-min-bs 512` 时，所有 rank 按本轮约定 BS 选择通信表。BS<512 用机内 MTE、跨机 URMA，BS≥512 的数据通道全用 URMA。控制通道保持不变。512 为待验证阈值。
- **SF 发送**。URMA Fast-WQE 对本地 T≤256 的输入按最多四行直接读取 SF，较大输入使用连续打包。该条件与机内模式阈值独立。T=256 的扩展和 Auto 仍待 A5 验证。
- **容量**。R≥32 时，每个来源在目标 rank 的 payload 默认最多容纳 `min(P × Tmax, 3072)` 行。多个本地专家共用这段容量。Tmax=1024、P=6 的均衡路由可放入该区，极端倾斜时需核对单来源到目标的总行数。单专家溢出测试只验证该专家的容量保护。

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

## 按权重槽分组发送

每个源 rank 向每个 peer 发送时，按每层的权重槽数分组。先发第一组，再发下一组。完整组内按 `src_rank % kWeightPoolSlots` 左移，末尾不足一组时保持升序。6 个本地专家对应三种顺序 `012|345`、`120|453`、`201|534`。空专家保留 Count，载荷不占行。原有 Ready 批次可以跨组，不为组边界增加门铃或屏障。

接收端用来源 rank 反推专家在载荷中的位置，按发送顺序累加前缀。Count 和输出 BlockDesc 仍按真实专家号解释。**所有 rank 必须使用相同版本的排列规则**。接收不等前一组全部完成，也不等权重就绪。槽位充足时各专家独立按到达行成块，小 B 时沿用同一权重槽的链式准入。已发布 Plan 的块仍须独立推进到 XReady。

EP64 验证时固定 16 个 D 核、通道、批次与门铃配置，分别比较 BS512、1024 的首个 E0 XReady、前三专家累计第 4 和第 8 个完整块的 XReady、首个 routed GMM1、GMM 空闲间隔以及五池总耗时。用 `RecvBlockEnvelope` 的结束时间和专家号区分块，不能用任意专家的 FirstRoutedX 代替 GMM 实际开算。时延收益待 A5 实测。

## 连续收发流水重构

以 `8c0521f` 为对照版本。保留 `chunk_ready[src,batch]`，不改变 MTE 接力模式和公共信号协议。当前实现通过 WSL 编译、链接及 Host 测试，尚未在 A5 测量时延或验证跨卡可见性。

### 调度和交接

动态路径在本核路由、早期 shared 块就绪后进入收发循环。核 0 在循环内继续检查本轮映射标签，收齐后发布 `RouteReady`。首个发送机会后即可探测到达，不用跑完整轮 Wave 0。固定前缀路径在等待 Count 前先尝试一次发送。小 B 沿用权重槽链的分核和准入顺序。

每个物理 SQ 和 MTE 各有一条活跃 peer 链。按非空掩码轮转，额度不足时跳到下一条链。一个 peer 完成一批就移到队尾，拆分的批次保留在队首。多 SQ 独立推进，不要求不同来源按 rank 到达。EP64 在现有 UB 内可以分别缓存四条 SQ 的 peer 表。容量不足时切换队列再加载，使用 `MTE2→V` 交接。

**接收与 WQE 构造重叠。** 已有可搬运块时，`step_fast_wqe_send_nonblocking` 和 `advance_rx` 按下列顺序提交命令。默认一圈为三组，连续段的每组最多四行，实际行数受段尾、对齐和容量限制。只有 RX 工作时可连续推进到块尾。

```text
S     选择 SQ 和 peer，填 range
V     构造 WQE，通知 MTE3
S     在 V 工作期间下发第一组 RX 搬运
MTE3  等待 V，写 SQ（回绕时两段），设置 SQ 完成标记
S     下发本圈剩余 RX 组，等待 SQ 标记，发布队列状态并敲 DB
S     若 RX 已到块尾，等待 RX 标记后发布 XReady
```

SQ 完成标记紧跟最后一次 SQ 写，后面下发的 RX 写无需在 DB 前完成。每个 AIV 同时只保留一次尚未提交的 WQE 构造，跨 SQ 复用 range 和 WQE 缓冲前已完成上一笔提交。当前没有同时挂起两笔 DB，也不需要第二份 range。每段末条 WQE 都预留 CQ 完成项。若末段只有部分数据，完成项标在最后一条数据 WQE 上，续发时从已发偏移恢复。只有批末才追加带 SO 的 Ready。这样前三段已完整、第四段只装下 12 行时，前三个 Ready 仍能随本次 DB 发出。CQ 在额度紧张、发送结束后的空闲轮和收尾时推进。注册区中转仍走原有回收路径。

**MTE 发送**仍以一批为单位。最后一组写后放 TX 完成标记，穿插一圈 RX 命令，再等 TX 标记并按原有 release 发布远端 Ready。无 RX 时直接发布。`V→S` 只用于读取收集好的 token 等实际 Scalar 依赖。

### UB 复用和保序

`PayloadRing` 按发射顺序为收发分配物理段。默认载荷窗口从 `kUbPullXOff=103104` 开始，共 72 KiB，分成三个 24 KiB 的段。每次占用期间 TX 按行交错放 X 和 SF，RX 在同一段内先放 X 平面再放 SF 平面。`H=5120` 时每组四行共 21120 B。大行保留分段路径。未扩大 Dispatch UB 窗口。

| 操作 | 必须满足的依赖 |
|---|---|
| 首次使用与复用 | 初次直接读。复用同一段时由 MTE2 等待上次 MTE3 的 `empty` 事件 |
| 搬运组 | MTE2 读齐组内 X 和 SF 后通知 MTE3。MTE3 写完两部分再释放该段 |
| 发布 | `Free[s]==g-1` 的 acquire 成功后才写描述并发 `PlanReady`。本块末组 X1 和 SF1 都完成后才发 `XReady[s]=g`。已发布计划的搬运不依赖其他槽的 Free |
| 收尾 | 不再每批或每块回收整圈事件。退出或异常时回收实际用过的段，保留最终队列回收和全池汇合 |

去掉了 `RouteReady` 和接收搬运结束时与公共 release 重复的两处 `DSB_DDR`。保留发布前的 DDR 屏障和不同方向的完成标记。常规路径不增加全局同步。

### SIMD、SIMT 与到达探测

连续路由沿用 `vf_route_tokens` 的 SIMD gather。离散 token 由 SIMT 查找专家，Scalar 只为实际地址发起搬运。到达探测先检查各来源的下一批，Count 前缀缺失时保留已解析的进度。命中一批且仍缺多批时，在同一 VF 内按子组并行向前探测。默认每组 8 个 lane，各负责一个后续批次，越界 lane 不访问 GM。每组选择一个热点来源。用 `popc(mask & ~(mask + 1u))` 求低位连续命中数。若从低位起观察到 `1,1,0,1`，仅推进两批，缺口后的批次留待下次确认。

直接复用现有 warp 归约、前缀和及段压缩，尾块仍等全部 Count 确定。`H=5120` 时满块单向 660 KiB。`I=2304、kBlockN=512` 时每个 routed 块提供 9 个 GMM1 切片，四块理论上可覆盖 32 个 AIC。实机同时看首块、第四块、`W1Ready` 和 G 实际开算时间。

### 验证和打点

WSL 使用 CANN 9.2.3、`bisheng -O2 --npu-arch=dav-3510 --cce-aicore-only` 和 `ld.lld -m aicorelinux`，带和不带 TileXR 的 `dispatch_snapshot.asc` 均通过。正式目标文件反汇编确认 `VF_SIMT → SET_FLAG_V.MTE3 → WAIT_FLAG.V.MTE3 → MOV_UB_TO_OUT_ALIGN_V2`，并含 `VGATHER2.b32`、`VOTE.ballot`、`POPC`、`SHFL.up` 与 `REDUX.add.u32`。Host 测试覆盖队列轮转、部分批次完成项和子组掩码。设备执行顺序与收益仍需 A5 实测。

`SendDoorbell` 在 Fast-WQE 实际敲 DB 后记录，使用 `asc_get_system_cycle()`。解码结果的 `doorbells` 按核和同一 SQ 分别报告间隔、期间发射的 RX 行数及发布 XReady 的行数。首笔无上次时间时不填间隔。行数来自软件游标和实际发布记录，无法直接测得硬件在区间内完成了几行。追踪溢出时先检查 `complete` 和 `total_dropped`。纯 MTE 只看批次与 Ready。关追踪测性能，每轮取最慢 rank，再对比 P50/P95。

参考 [PR1 接收推进](https://github.com/LingquLab/DeepGEMM-Ascend/blob/391685e/deep_gemm/include/deep_gemm/ep64_dispatch/mega_moe.hpp#L2396)、[PR1 穿插发送](https://github.com/LingquLab/DeepGEMM-Ascend/blob/391685e/deep_gemm/include/deep_gemm/ep64_dispatch/mega_moe.hpp#L3706)和 [TileXR 本地搬运](https://github.com/LingquLab/TileXR/blob/6e11dd5/src/moonep/dispatch/urma/kernels/tilexr_moonep_dispatch_kernel.cpp#L2487)。

---

## 512 B 直接哨兵方案（评审稿）

> **状态**　尚未实现。对照版本为 [8c0521f](https://github.com/LingquLab/DeepGEMM-Ascend/commit/8c0521fb4becc5cbd047f0906c7cf13c24238f69)。首个实验只改远端 routed 行的 MTE 写入和本地接收。现有程序仍按批次发布 `chunk_ready`。公共 `Row`、`PlanReady`、`XReady`、`Free` 和 `DEnd` 的含义保持不变。

**设计选择**　保留连续的 FP8 X。每个 512 B 块选一个固定位置，接收端预填 `0xFFFFFFFF`，发送端用完整数据覆盖。接收端并行确认一行的所有块，读完该行后在本地恢复哨兵。本轮只恢复用过的位置。各源 rank、各行以及同一行的各块都允许乱序到达。

目标是去掉 [MTE 发送批尾](../../../deep_gemm/include/deep_gemm/megamoe_pooled/dispatch/transport.hpp) 为独立 Ready 执行的 `MTE3 → S` 等待、`DSB_DDR` 和远端 Scalar 写。保留 UB 复用所需的事件、接收侧可见性约束和跨轮安全交接。收益取决于省下的等待能否覆盖补齐、探测和本地复位的开销。

### 1. 启用条件和协议边界

| 条件 | 如何满足 |
|---|---|
| 512 B 写原子可见 | 按本次给定的硬件条件设计。跨卡实际写入的源、目的起始地址和右开结束地址都对齐 512 B。每块只写一次，完整覆盖。合并多块时也须保持逐块原子可见 |
| 读端可见性 | 观察到探测字已被覆盖后，后续有序读取能拿到该块的新值。实机要核对非缓存探测、acquire 与 MTE2 读取的组合。不能假设一笔与写入并发的整行读取能得到一致快照 |
| X 的取值 | 首轮实验假设 E4M3FN 输入无 NaN，因此真实 X 中不会出现 `0xFF`。允许全零、负零和全部有限值。上游尚未承诺此条件，现有接口仍要求按位传递 |
| 每轮唯一写入 | 每个远端物理行只分配给一个源的一条路由，只有该源能写入，接收 owner 只消费一次。确认所有读写退役前不得重用。任何晚到的重复写都可能破坏复位 |
| 后端及形状 | 首版仅对全组协商一致的 MTE 配置启用，保留动态成块路径的 `R≤64`、`L≤16` 上限。不同后端都可评估相同原理。现有 URMA 多 SGE 发送要先验证实际分片和两端对齐，不能从 SO 标志推断 512 B 原子性 |

Host 在发出首笔写以前统一选择路径。输入可能含 NaN、布局不兼容或原子性不成立时，使用满足该链路保序要求的既有协议。若链路也不能保证旧协议的数据先于 Ready 可见，应禁用该组合。禁止遇到哨兵超时后直接放行。调试时可在上游量化或输入校验中检查 `0x7F/0xFF`，避免在正式热路径增加整表扫描。

### 2. 物理布局与路由身份

记 `A=512 B`、`D=32 B`、`S=sf1_row_bytes(H)`。首版要求 `H % A == 0`、`S <= A-D` 且 `sizeof(WireRoute16) <= D`。令 `K=H/A`、`N=K+1`、`row_bytes=N*A`。这里的常量对应原子写粒度和本地复位粒度。实现时使用具名常量，并验证各偏移与步长。`H=5120` 时的物理行如下。

| 行内右开区间（B） | 发送内容 | 到达探测 |
|---|---|---|
| `[0,5120)` | 原样复制 X，分为 10 个 512 B 块 | 各块偏移 `A-D` 处的首个 uint32 |
| `[5120,5280)` | 原样复制 160 B SF | 与本行路由元数据共用最后一块 |
| `[5280,5600)` | 320 B 填充 | 不参与计算 |
| `[5600,5616)` | `WireRoute16{token_topk_idx, return_id, alpha_bits, epoch}` | `token_topk_idx` 同时用作尾块探测字 |
| `[5616,5632)` | 16 B 填充 | 不参与计算 |

所有块的探测地址统一为 `row_addr + j*A + (A-D)`，`0 <= j < N`。只有该处 4 B 参与比较。本地按 32 B 写复位模板，所有字节均为 `0xFF`。**不能清成数值零**，合法的 X 和 `token_topk_idx` 都可能为零。尾块复用 [config.hpp](../../../deep_gemm/include/deep_gemm/megamoe_pooled/dispatch/config.hpp) 的 `WireRoute16` 字段，`token_topk_idx = t*P+p < 2^31`，不会等于复位值。`epoch` 每行仅存于路由记录中，用于核对轮次。尾块已到只证明 SF 与元数据可读，不能据此跳过 X 的探测。

发送端在分桶时保留 `alpha_bits` 和 `return_id`。当前融合路径只为远端暂存下标和 token，改造时须补齐这两个字段。默认和紧凑回传编号均按原映射写入。组包时将暂存记录的最后一个字替换为本轮 epoch，复用 `vf_pack_route_meta<true>` 的向量操作。接收端按实际来源重建 `Row`，不再取另一份远端 `inbox_meta`。共享专家及自环仍走本地路径。

**Count 独立传递。** 每对源和目标 rank 由唯一发送核写一个独立对齐的 512 B 控制块，存放 `epoch` 和 `prefix[0..L]`。`prefix[0]=0`，相邻差值为 `C[src,e]`，最后一项为该源总行数。要求 `(L+2)*sizeof(uint32_t) <= A`。`L=16` 时共 `(1+17)*4=72 B`，余下填充，零路由也必须发。先在 UB 中构造完整块，再一次写入。接收端观察本轮 epoch 后按 acquire 约定读取前缀，按需缓存。每轮的 epoch 在同一物理槽复用期间不得重复，回绕前须重建初始化状态。

控制块确认行数和位置。数据可以先到。接收端按已确认的源定位候选行，其他源迟到不挡满块。所有源的 Count 确定后才能发布 `ExpertBlockCount`，包含零块。控制块与数据块独立检查，因此无需依赖两笔写的到达次序，也不需要为每批 Payload 再发 Ready。

### 3. 根工作区与跨模型复用

[PR #19](https://github.com/baimangmang3/DeepGEMM-Ascend/pull/19) 提供了批量尾部探测、UB 向量检测和本地跨步复位的实现参考。[PR #46](https://github.com/baimangmang3/DeepGEMM-Ascend/pull/46) 修复了共享工作区中 Draft 临时区覆盖 Target 数据的问题。覆盖产生的合法有限值可以通过哨兵检查。**物理隔离是正确性的前提，尾块 epoch 也无法识别所有误写。**

- 初版沿用 [MM-006 单活动区](README.md)。根分配固定控制块区、Payload 区、每源行容量、物理行步长和复位范围，并与所有模型的 Scratch、通信控制区及 Combine 区互斥。每个视图继承相同的注册基址和物理偏移。`P`、`L`、`Tmax` 随模型变化时，禁止用当前视图重新推导物理分区。
- 同一物理布局首版固定 H。根行容量至少为所有共享视图中最大的 `P*Tmax`。若 H 或行格式变化，切换独立区域或等全部访问退役后重新布局并初始化。旧协议与哨兵协议切换同样处理。
- `row_addr = payload_base + (uint64(src)*root_rows_per_src + prefix[src,e] + u)*root_row_bytes`。`u` 是该源该专家的行内序号。`payload_base` 是目标卡实际可写首地址，使用通信表规定的偏移口径。源 UB stage、目标 GM、控制块、每源区间、每行及每个实际拆分传输都须验证对齐。只检查根指针不够。
- Host 同步更新 `compute_private_layout`、私有区容量、工作区注册和各视图的布局校验。现有入口使用 `alignas(64)`，哨兵窗口需按 UB 实际绝对地址对齐 512 B，再核对总占用与 VF 栈余量。首轮不得沿用未初始化的接收字节。

### 4. 发送、探测与成块

```mermaid
flowchart TD
    A["根工作区可写握手完成"] --> B["源 D 在 UB 分桶并生成前缀"]
    B --> C["独立写 512 B Count 控制块"]
    B --> D["MTE2 读 X 和 SF，向量写入尾块路由"]
    D --> E["MTE3 整块写入远端 Inbox"]
    C --> F["目的 D 确认本轮各源可探测范围"]
    E --> G["SIMT 探测候选行中尚缺的块"]
    F --> G
    G --> H{"同专家满块或合法尾块？"}
    H -->|否| I["轮转其他来源、推进发送与 CQ"]
    I --> G
    H -->|是| J["预留行，取得 Free，核对元数据，发布 PlanReady"]
    J --> K["搬运到 X1 和 SF1，写完发布 XReady"]
    K --> L["本地批量复位已消费区间"]
    L --> M["收尾确认所有复位完成后发布 DEnd"]
```

**发送。** 保留首波按消费优先级分发、后续按 peer 轮转的调度。每当 stage 从其他用途切回发送时初始化填充字节，避免将 UB 残留数据写到对端。MTE2 写 X、SF，向量流水补齐尾部路由。两个生产者均完成后 MTE3 才能读该 stage。按 `min(可用行数, floor(stage_bytes/row_bytes), kMtePushMaxPackRows)` 合并连续行。跨调用保留 stage 的读写进度，在即将复用时回收对应事件。仅删除批尾 Ready 写还会留下当前函数末尾的整环等待，实现时要同时调整环的生命周期。发送和接收共用同一段 UB 时，必须划定互斥的 stage 所有权。

**接收。** 沿用 `8c0521f` 的专家 owner、权重槽链和动态成块规则。首个实验每个来源仅探测已确认前缀之后的一个小窗口，窗口行数 `W` 由 UB 预算决定。每行在 UB 保存一个缺块掩码。已经证实到达的块不再读取探测字。取走行后滑动窗口并初始化新行的掩码。使用环形索引避免搬移整个窗口。

```text
for each candidate row in parallel:
    bits = ballot(valid_lane && probe_word != 0xFFFFFFFF)
    hit = (bits >> group_start_lane) & valid_chunk_mask
    missing[row] &= ~hit
    ready[row] = (missing[row] == 0)

advance = number_of_consecutive_ready_rows_from_head(src)
arrived[src] += advance
slide_window(src, advance)
available[src] = arrived[src] - used[src]
pending = warp_sum(available)
valid = arrival_block_rows(pending, reserved_total, known_total)
```

- SIMT 以 `asc_ldcg` 读取仍缺少的探测字。对 `N=11` 可将一个 32-lane warp 分成两个 16-lane 组，每组负责一行。组内越界 lane 禁止访问 GM，仍参加 `asc_ballot`。用组掩码和移位提取各行的命中位。一般取 `group_width=bit_ceil(N)`，首版限制 `group_width <= kSimtWarpSize`。初始化时只置有效的 N 位，已命中的 lane 再次探测时不发 GM 请求。可用 `ctz` 查找窗口内首个缺行位，全部就绪时取有效窗口长度。
- 沿用 `asc_reduce_add`、`warp_prefix_sum`、`asc_ballot` 和 `__popc`，按可用行数生成 UB 段描述符。已确认区间不足一块时，须允许继续积累行。若满窗口都已确认，将连续长度累加到 UB 中的 `arrived` 并向前滑动探测起点，即使 `used` 尚未推进。否则 `W < kBlockM` 时单一热点来源可能永远凑不满一块。
- 同源窗口有缺口时缓存后续已到行，首版仅取该源连续前缀。其他来源可立即补足块。按源维护连续段可继续用带步长的 MTE2 拆出 X 与 SF，代价是同源缺口后面的行暂时不能参与成块。实测该等待明显时再评估稀疏取行。
- **先确认，再读取。** 选中行后，才能按有序读取规则取尾部路由和 X/SF。优先核对现有 `Free` 成功时的 acquire 是否覆盖前面的探测和随后的 SIMT/MTE2 读取。若无此保证，按选定的一批行做必要的读侧同步。不得直接消费探测前预取的旧数据。`PlanReady` 前核对本轮路由身份，`XReady` 前确认有效行已写入公共槽。空专家和合法尾块仍按总 Count 处理。

### 5. 本轮复位的时机

**正常路径只写本轮实际消费过的远端行。** 第一次使用和异常恢复单独处理。无需逐行发布清理完成信号。

| 阶段 | 本地接收端动作 | 允许其他核或对端执行的操作 |
|---|---|---|
| 首次初始化 | 按根容量分核，将全部可用物理行的探测位置填成 `0xFF`，控制块初始化为无效 epoch | 完成本地初始化和 MM-006 可写握手后，对端才能写入 |
| 等待与预留 | 保存已到掩码及段列表，`Free` 未到时继续推进独立任务 | 不复位任何仍可能被读取的行 |
| 行块交付 | 完成该段最后一次元数据、X 和 SF 读取，公共槽可见后发 `XReady` | G 可以开始计算，D 无需等待 C 归还公共槽 |
| 本轮异步复位 | 将该块的远端源区间交给本核 MTE3。对每个连续段，从首行偏移 `A-D` 开始，间隔 A 写 D 个 `0xFF` 字节，共 `rows*N` 次。按硬件重复次数上限拆分 | 与后续 MTE2、向量探测或 GMM 重叠。复位模板常驻 UB，最后一次读取结束前不得覆盖 |
| 正常收尾 | 各核在现有收尾汇合前确认本核所有复位写已可见、发送源读已退役。保留 `DEnd` 和下一轮可写握手 | 下一轮不再扫描全容量。不得重复清理已交给新一轮的区域 |
| 异常或布局切换 | 按 `Abort/PeerAbort` 停止接收新任务。确认旧访问完全退役后重建所有可能污染的位置。无法证明退役时隔离该工作区 | 未消费行也可能已经被写入，不能仅清理已发布的块然后重用 |

复位模板可用 `asc_duplicate_scalar` 一次构造。参考 PR #19 的跨步写法，按目标地址步长换算实际 API 参数。若接口使用间隙字节数则为 `A-D`，若使用相邻起始地址差则为 A。每次发起复位前保留实际段地址和行数，不能在描述符被下一块覆盖后再反推地址。避免在每个段后插入 Scalar 等待。若本地 MTE3 与紧急发送竞争，先合并连续区间，再按有界队列分批提交，队列满时优先释放已读完的段。

### 6. 成本与验收

以 `H=5120` 为例，下表只计算布局和逻辑字节数，实际 GM 事务量及延迟用实机测量。

| 项目 | 每行或每核成本 |
|---|---|
| 跨卡载荷 | `5280 → 5632 B`，增加 352 B，约 6.67%。新行含路由记录，另计每对源和目标每轮 512 B 控制块。比较总流量时还要扣除旧元数据、Count 和 Ready |
| 本地复位 | `11 × 32 = 352 B/行`，占新行的 6.25%。跨步小写的物理流量可能更高 |
| 探测 | 无重试时读 `11 × 4 = 44 B/行`。缺块重试和 512 B 跨度造成的读放大单独计量 |
| UB | `4 × 5632 = 22528 B`，单个 24 KiB stage 余 2048 B。每核每活跃专家的窗口掩码占 `R × W × sizeof(mask)`。EP64、W=4、16 位掩码时为 512 B。另计状态表、段队列、控制块、复位模板、对齐填充和 VF 栈 |

**精度与活性。** 以下为实施后的验收项。

1. Host 按 `(epoch,src_rank,token,topk_pos)` 对照来源，逐字节比较 X、SF、`alpha_bits` 和 `return_id`。要求零差异，核对专家行数、覆盖范围、重复 TopK、紧凑编号及最终 Combine 结果。保留原有任意字节测试，另建有限 FP8 输入用例。加入全零、负零、最大有限值及探测字处 NaN 的负例，验证不满足假设的配置不会误走快路径。
2. 对单行枚举所有 `2^11` 种到达掩码，只有全到状态允许消费。再测尾块最先到、任意中间块最后到、控制块迟到、同源缺口、单源超过窗口、多来源抢先凑满 128 行，以及 `B=1` 和 `N_D=1`。强制复位流水延迟，检查 `XReady` 不依赖复位完成且 `DEnd` 不早于复位完成。
3. 按 PR #46 场景在同一根工作区交替运行 Target（384 专家、TopK 6）和 Draft（128 专家、TopK 3），切换大、小、零输入和非连续 epoch。用两套不同的合法有限数据，检查物理区间和保护字节，并用独立参考结果查出旧轮有限值误读。覆盖初次使用、异常退出与重新注册。
4. A5 双端压力测试应覆盖 FullMesh、Clos 和接力模式差异。每个 512 B 块写入可区分块号与轮次的已知有限值，观测哨兵变化后立即按正式路径读取并逐字节比对。加入错位、短写、分片的禁用测试。`MTE3_S` 耗时与 RTT 的关系只用于分析排空行为，不能单独证明原子性或数据可见性。

**打点与决策。** 复用 [DispatchTrace](../../../deep_gemm/include/deep_gemm/megamoe_pooled/dispatch/trace.hpp) 的 `asc_get_system_cycle()`。保留首个 `RecvBlockSelect`、`PlanReady`、首块及第四块 routed `XReady`、`DEnd` 和 GMM1 实际开算时间。新增候选指标包括首笔载荷提交、首行全到、探测次数、缺块重试数、复位字节数和收尾等待时间。按核汇总计数，关闭追踪时编译消除。新路径没有独立 Ready，不填造 `SendReadyIssue` 或批次依赖。发送提交时间与接收观察时间分开报告，不能直接相减未校准的跨卡时钟。

对照 `8c0521f`，固定形状、路由、核数和拓扑，分别测均匀、倾斜和慢源。每轮先取最慢 rank，再统计 P50/P95。只有按位校验、复用隔离、端到端正确性均通过，且关打点后首块与首批供给改善、端到端和稳态没有超出测量波动的退化，才考虑开启默认路径。

---

## 低时延全写与动态成块设计

> **实现状态。** 已实现按到达行成块与分批 Ready，累计进度协议仍在评审。对照版本为 [Dispatch bfc622b](https://github.com/LingquLab/DeepGEMM-Ascend/tree/bfc622b/deep_gemm/include/deep_gemm/megamoe_pooled/dispatch)。新路径只调整 D 池内部实现。后文保留此提交的基线，供复测对照。

**目标是让 GMM 尽早拿到可计算的行块，并持续有任务可领。** 发送端按权重供给顺序写远端 Inbox。接收端从同一专家已到达且未使用的行中取出 `kBlockM` 行，立即成块。只要其他源能凑齐一块，就可以先处理这一块。同一专家的所有来源计数确定后，D 才能确认该专家的总块数。剩余行全部可读后，D 才能发布不足一块的尾块。

### 当前代码路径

- 已建立 peer 表、存在跨卡写入、`R≤2*kSimtWarpSize` 且 `L≤kFastWqeMaxLocalExperts` 时，`enable_arrival_blocks` 启用动态成块。当前上限为 64 个 rank、每卡 16 个专家。其他配置保留固定前缀路径。Host 参考测试显式选择 `ArrivalHostIO`。
- 发送端沿用 `chunk_ready[src,batch_id]=epoch`，MTE 写入载荷后发 Ready，URMA 在同一 SQ 上提交带 Strong Order 的 Ready。每个源的批次按其段内进度独立确认。**不同 rank 之间不要求到达顺序**。同一专家可先从已经就绪的来源凑齐 `kBlockM` 行。只有确认尾块和发布总数需要该专家的全部 Count。
- `vf_probe_arrivals` 先检查各来源下一批，再按子组并行探测热点来源的后续批次。一个 warp 归约可用行数，成块时压缩非空来源段。在 UB 中复用旧前缀表空间，单个 owner 同时最多预留一个块。预留时推进私有 `used`，在 `Free` 满足前不写公共槽，也不再为该 owner 取下一块。`Free` 成功时已有的 acquire 屏障位于进度探测与读取元数据之间。
- 动态路径不执行 phase 3 汇合。融合路径在首次分配块之前只检查核 0 的本轮初始化标签。小 B 时同一权重槽链由同一核负责。最后汇合后从 `kCtrlNextBlockB` 读取总块数。当前收发按物理段共用三级载荷窗口，详见前文连续收发流水。
- 开启追踪时，`RecvProgress` 记录专家、来源和本次观察到的批次。`RecvArrivalWait` 记录首次未成块到成功成块的区间，包含穿插的发送和其他工作。`RecvBlockSelect` 与 `RecvBlockBatch` 分别记录选定的专家和实际依赖。Python 解码器按专家、来源、批次关联观察时刻，输出 `ready_by_routed_block`。`FourthRoutedXReady` 仅反映 D 供给，G 开算仍取决于权重和任务调度。

### 1. 消费需求决定调度顺序

| 时机 | D 池的动作 | 消费者可以做什么 |
|---|---|---|
| 本地路由确定 | 写定 `Expect`、`ReturnMap`，发布 `RouteReady` | C 确定每个 token 等待哪些返回，空输入也可推进 |
| 有 shared 输入 | 优先发 shared 的 `PlanReady` 和 `XReady`，跳过 `X1/SF1` 搬运 | GMM1 直接读本地输入，W 同时预展开 routed 权重 |
| 同一专家已凑齐一块 | 固定 `Block` 和各行的 `Row`，发布 `PlanReady[s]=g` | G 识别任务，S 和 C 得到行身份。实际读取计算结果仍要等各自的生产者信号 |
| 同代有效行的 X 和 SF 已可见 | 发布 `XReady[s]=g`，此后 D 不再改槽 | G 在对应 `W1Ready` 满足时启动 routed GMM1 |
| 某专家全部 Count 已到 | 发布 `ExpertBlockCount[e]`，包括零块 | G 核对该专家的退役块数，W 识别空专家并按槽位协议推进 |
| 全部任务和源读排空 | 写定 `nblocks`、统计区并发布 `DEnd=epoch` | G、S、C 核对本轮总量并完成收尾 |

当前 W1 和 W2 各有 `kWeightPoolSlots=3` 个槽，专家 `e` 与 `e+3` 复用权重槽。启动时优先供应前 `min(L,kWeightPoolSlots)` 个专家。若首批任务已充足，优先补齐即将释放权重槽的专家尾块。G 分层确认最后一次权重读退役后，W 才能换槽。D 不等待权重来推进网络发送。

单个 routed 行块可提供 `A = I / (kBlockN / 2)` 个 GMM1 列片。取 `I=2304`、`kBlockN=512`，每块提供 9 片，32 个 AIC 对应 `ceil_div(32,9)=4` 块的理论任务量。以首块和首批供给时间分别衡量启动与持续供给。实际并发还受 shared、GMM2、权重可用性以及 Job Ring 容量影响。

### 2. 发送、到达与消费的边界

`bfc622b` 默认按每对源、目标 rank 的连续 16 行发送一次 `chunk_ready[src,batch_id]=epoch`。一个传输批次可能跨专家，一个 Block 也可能依赖多批。当前 `Wave-0` 在 Stage 2b 前按 peer 推进首批，随后所有 D 核在 phase 3 汇合。动态路径在首波后交错推进网络和按专家成块。

```mermaid
flowchart LR
    A["源 D 按专家分桶"] --> B["元数据可见后发布 Count"]
    A --> C["MTE 或 URMA 写入目标 Inbox"]
    C --> D["有序发布累计进度"]
    B --> E["接收 D 确认来源和可用范围"]
    D --> E
    E --> F{"满块或尾块？"}
    F -->|否| G["继续发送、收 CQ 或处理其他专家"]
    G --> E
    F -->|是| H["取得 Free 槽，固定 Row 并发布 PlanReady"]
    H --> I["本地搬运 X1 和 SF1"]
    I --> J["发布 XReady"]
    J --> K["GMM1 按权重就绪情况领取列片"]
```

#### 2.1 后续累计进度实验与适用条件

在同一条有序发送通道内，先评估**每个源 rank 对每个目标 rank 维护一份累计完成行数**。目标的本地地址已隐含目标 rank。进度值 `p` 表示该源载荷区间 `[0,p)` 已完整可读。首轮实验在每个非空专家段末尾通知。若专家段大于 `kBlockM`，每写完 `kBlockM` 行也通知一次。以基线的 `payload_batch_rows` 作为另一组实验的段内通知间隔。相邻小专家可以共享一次通知，前提是合并不会延迟已经可消费的首块。

| 比较项 | 按源累计 `Progress[src]` | 按专家累计 `Progress[e,src]` |
|---|---|---|
| 有序范围 | 同一源到同一目标的整段载荷 | 同一源到同一目标的单个专家 |
| 数据排列 | 源内按专家号连续排列，进度不得越过空洞 | 专家可独立推进，必须先知道各段基址 |
| EP64、L=6，按 `kSignalStrideBytes=128` 隔离 | 64 槽，8 KiB | 384 槽，48 KiB |
| 适用情况 | 单一有序通道，多个专家可复用同一份进度快照 | 需要跨专家抢先发送，或不同专家走独立队列 |

槽位数决定 GM 容量，通知次数由实际发布边界决定。多个 AIV 的 UB 彼此独立，只有同一 AIV 管理的专家能直接复用它读到的进度。若同一专家也跨独立 SQ 分片，应分别跟踪每条通道的完成范围，或改用基线的分批标记。任何时候都不能用多个队列的最大完成序号代表连续完成范围。

#### 2.2 地址、可见性与跨轮复用

- 保留 `d_recv_inbox` 中每源独立的紧凑载荷区。令 `C[r,e]` 为该源发往本地专家的最终行数，`base[r,e] = sum(C[r,j], j<e)`。源内第 `u` 行的字节地址为 `inbox_payload_base + (r * recv_payload_rows_per_src + base[r,e] + u) * row_payload_stride`。偏移和乘法使用 64 位。`row_payload_stride = H + sf1_row_bytes(H)`。
- Count 携带本轮 epoch，包含零行。它确认对应元数据已经可见。接收端只使用已知 `C[r,e]` 且基址可确定的来源。若更早专家的 Count 未到，先处理其他来源。若测得该依赖阻塞首块，再评估随元数据显式携带段基址。无需等待其他来源的 Count 才能使用已确认的行。
- MTE 在相应远端载荷写完成并满足可见性后写进度。URMA 在同一 SQ 的载荷 WQE 后追加带 Strong Order 的进度写，复用现有批尾 Completion 回收规则。SQ 空间不足时保留未完成段的游标。Doorbell、发送源读退役、接收端观察到进度分别记录。SO 不能替代跨 SQ 汇合。
- 候选信号按 `epoch:32 | completed_rows:32` 打包。启用前验证容量上界、对齐、发送与接收双方的 64 位无撕裂读写及有序可见性。URMA 的进度值要放在已注册且在源读退役前保持不变的发送区，不能复用仍在途的可变源字。若硬件保证不足，保留一次写定的 `chunk_ready`，按已确认区间计算连续前缀。
- 同一轮所有 rank 采用相同的私有布局与协议。Host 统一计算发送暂存区、进度槽大小和偏移，更新 `compute_private_layout` 及容量校验。沿用 `last_used_epoch` 握手，旧轮信号不计数。自环直接使用本地输入及元数据，不生成网络 Ready。

### 3. 到达发现与动态成块

每个专家只有一个 D 核修改取行进度。初始分工取 `owner(e)=e % N_D`，发送队列仍归通信表指定的 `owner_worker_id`。两种职责可以落在同一核。没有专家任务的核继续推进发送和 CQ。第一版不引入跨核共享的逐行原子计数。

每个 owner 在 UB 缓存各源的 `base`、`count`、本轮已确认进度和 `used`。`used` 包括已为在途 Block 预留的行，避免同一行重复分配。下面的 `r` 只遍历元数据已确认的来源。`M=kBlockM`，`end` 为源内该专家的右开边界。

```text
end[r]       = base[r] + count[r]
arrived[r]   = clamp(progress[r], base[r], end[r]) - base[r]
available[r] = arrived[r] - used[r]
pending      = sum(available)

if pending >= M:
    valid = M
else if count_known_all and pending > 0 and reserved_total + pending == total_rows:
    valid = pending
else:
    yield_to_other_work()
```

按专家进度模式直接取 `arrived[r] = min(progress[e,r], count[r])`。本地行在元数据确认后取 `arrived[self]=count[self]`。同轮只接受单调进度，重复通知不重复累计。`total_rows` 确定后发布 `ceil_div(total_rows,M)`，空专家发布 0，不生成空块。

**成块示例。** 同一专家四个来源各有 40、40、48、40 行，第二个来源较慢。其余三个来源已经可读时，D 取 `40+48+40=128` 行生成首块。第二个来源到达后，D 输出 40 行尾块。`first` 分别为 0 和 128。专家最终共有 168 行、2 个 Block。固定按源编号取前 128 行则必须等待第二个来源。

取行时对本次快照的 `available` 做排他前缀，得到 `offset[r]`。先判断 `offset[r] < valid`，再求 `take[r] = min(available[r], valid-offset[r])`，避免无符号下溢。仅为 `take>0` 的来源生成 `{src, src_row, dst_row, rows}`。一个来源超出本块的部分留在 UB 进度表，下轮继续取。每一段同时决定 Row 和 Payload 的位置。远端段从本地 Inbox 连续读取。自环段按路由表中的 token 下标读取本地 X 和 SF，只有 token 连续时才合并搬运。

发布前必须满足下列条件。

1. 取得 `b` 后，等 `s=b%B` 的 `Free[s]==g-1`，其中 `g=1+floor(b/B)`。槽未释放时继续推进通信，已预留的行不会分给其他块。
2. 唯一 owner 按快照预留行，设置 `first=reserved_total`，更新 `used` 与 `reserved_total`。确认槽可写后才提交描述符。每个有效行保留 `src_rank、token、topk_pos、return_id、alpha`。同一专家的行号完整覆盖且不重叠，禁止跨专家拼块。
3. 写完 `Block` 和 `Row` 后发布 `PlanReady`。此后行集固定，完成该块不再依赖其他块的 `Free`。等待有效行的 X 与 SF 写完后发布 `XReady`。C 独占 `Free` 的发布权。
4. 若先于总 Count 发布满块，G 必须能先发现块、再核对总数。公共分支 `2b900a3` 的 GMM 调度已有这一处理。联调时仍须验证空专家、晚到 Count、权重退役和动态行序下的端到端结果。若调用方要求固定物理行序，使用固定前缀多候选块调度。


### 4. A5 指令选择与复用

#### 4.1 一次 warp 归约判断能否成块

EP64 下，每个活跃专家由一个 warp 处理。令 `W=kSimtWarpSize`。lane `i` 同时负责来源 `i` 和 `i+W`，取行顺序为 `0,W,1,W+1,…`。这也给出了第 3 节前缀计算的确定顺序。各 lane 在访问 GM 前屏蔽越界来源。未确认、已耗尽或越界的来源贡献 0，所有 lane 都参与 warp 内的集合操作。

```text
a, b = available[i], available[i+W]
pending = asc_reduce_add(a+b)
valid = choose_full_or_tail(pending, reserved_total, total_rows, count_known_all)
if valid == 0: return_to_scheduler()

pos = warp_prefix_sum(a+b, i) - (a+b)
take0 = min(a, valid - min(valid, pos))
take1 = min(b, valid - min(valid, pos+a))
m0, m1 = asc_ballot(take0>0), asc_ballot(take1>0)
j = __popc(m0 & lanemask_lt()) + __popc(m1 & lanemask_lt())
if take0>0: emit_segment(j,           i,   pos,   take0)
if take1>0: emit_segment(j+(take0>0), i+W, pos+a, take1)
```

`asc_reduce_add` 给出**行数**。不足一块且不能收尾时，整个 warp 直接返回。只有能成块时才执行前缀和、两次 ballot 和段压缩。`emit_segment` 在 UB 中写本核独占的段描述符并预留对应行。`__popc(m0)+__popc(m1)` 给出**非空段数**。`lanemask_lt()` 表示 lane 编号小于当前 lane 的位掩码。第 `r` 个来源的段起点为 `base[r]+used[r]`，按第 3 节的槽位规则提交后才更新 `used`。

`R≤W` 时只取第一组。`W<R≤2W` 时使用上述双组路径。更大的 R 先复用基线分组实现，按 `ceil_div(R,W)` 处理，禁止截断。首版只在 UB 容量和通道顺序满足要求的配置启用新路径。以 [Dispatch 的 Stage 2b](../../../deep_gemm/include/deep_gemm/megamoe_pooled/dispatch/dispatch.hpp) 为分核参考，前缀和复用 [deep_gemm::warp_prefix_sum](../../../deep_gemm/include/deep_gemm/utils/simt.hpp)。

#### 4.2 编译器生成的指令

在 WSL 用 CANN 9.2.3 的 `bisheng -O2 --npu-arch=dav-3510` 编译独立指令样例，以 `llvm-objdump` 核对下表。结果仅说明该工具链的指令选择。指令数不等于周期数，完整内核还需检查寄存器溢出、跨流水等待和访存延迟。

| 工作 | 候选接口 | 样例反汇编与使用条件 |
|---|---|---|
| 按源取进度、缓存状态 | `asc_ldcg`、UB 读写 | `LDG.NC.NMFV.b32/b64`、`LDS/STS.b32`。只读仍有缺口的源。载入指令本身不能证明跨卡有序性 |
| 行数归约、段索引 | `asc_reduce_add`、`asc_ballot`、`__popc` | `REDUX.add.u32`、`VOTE.ballot`、`POPC`。归约样例每 warp 一条 REDUX |
| 成块后计算位置 | `asc_shfl_up` | 32 个 lane 对应 5 次 `SHFL.up`，无跨 warp 同步 |
| UB 内连续计数与压缩 | `asc_sub`、`asc_ne_scalar`、`asc_squeeze`、`asc_reduce_sum` | `VSUB.u32`、`VCMPS.NE.u32`、`VSQZ.b32`、`VCADD.u32`。64 个 uint32 的样例共 11 条静态指令。适合已有连续 UB 数据的批处理 |
| 从结构数组中取字段 | `asc_gather` | `VGATHER2.b32`。含生成索引和步长乘法的样例共 6 条。用于 UB 内的路由表，避免逐项 scalar 解包 |
| 从连续来源拆出 X 与 SF | 带步长的 MTE2 / MTE3 搬运 | 样例生成两次 `MOV_OUT_TO_UB_ALIGN_V2.b8`、一对 `SET_FLAG/WAIT_FLAG`、两次 `MOV_UB_TO_OUT_ALIGN_V2`。按段搬运，分别指定 X 与 SF 的源偏移和目的跨度 |

发送端优先在 Stage 1 分桶时保留 token 下标 `t`，线上元数据继续使用 `token_topk_idx=t*P+p`。若发送核与分桶核不同，按段预取路由表，不能引用其他核的 UB。通用路径用 SIMT 并行解码。独立样例中，运行时 `li/P` 与常量 `li/6` 分别生成 34 和 12 条静态指令（含函数外层代码）。只有已知 P 的编译配置才做特化。发送游标保存当前专家和段内偏移，续发时从断点开始，避免每批从专家 0 开始扫描。

| 可复用实现 | 借鉴范围 |
|---|---|
| [comm/mega_moe.hpp](../../../deep_gemm/include/deep_gemm/comm/mega_moe.hpp) 与 [simd/sparse_mqa_logits.hpp](../../../deep_gemm/include/deep_gemm/simd/sparse_mqa_logits.hpp) | 沿用仓库的 warp 归约、前缀和及 UB 向量操作写法。稀疏 GM 信号优先走 SIMT，连续 UB 数据再评估 SIMD |
| [PR1 调度优化 391685e](https://github.com/LingquLab/DeepGEMM-Ascend/tree/391685e) | 借用首波先发、后续轮转的调度方式。跨卡载荷始终由源 D 写入 |
| [TileXR 2fc73dd](https://github.com/LingquLab/TileXR/tree/2fc73dd) | 复用 WQE 模板预填、动态字段更新与环形队列回收思路。队列顺序和远端可见性按当前后端逐项验证 |

### 5. UB 布局与收发流水

#### 5.1 先划分存活区间

当前 [transport.hpp](../../../deep_gemm/include/deep_gemm/megamoe_pooled/dispatch/transport.hpp) 中 `kUbMtePushWindowOff = kUbPullXOff = kUbStage12BaseOff`。这三段在不同时期使用相同地址。若直接让发送、接收和元数据处理并发，后发的 MTE2 可能覆盖 MTE3 尚未读完的数据。

| 每核资源 | 容量计算 | 生命周期 |
|---|---|---|
| 专家状态 | 每专家 4 个 `uint32[R]` 数组。若另存 `R+1` 个前缀和两个 32 位掩码，EP64 合计 1292 B，未含对齐 | 从接收 Count 到该专家最后一块完成。已确认的 Count 不再轮询 |
| 段描述 | 每个在途块最多 `min(R,M)` 段，每段 4 个 uint32。EP64、M=128 时上限 1 KiB | 从预留行到该块最后一段搬运提交。异步读描述符时延长至读完 |
| 载荷窗口 | 现有 72 KiB，按 `kNumPullStages` 划为 3 个 24 KiB 的 stage。`H=5120` 时一行 `5120+160=5280` B，4 行占 21120 B | 每个 stage 同时只服务一个方向，直至该 stage 的 MTE3 读完 |
| 临时区 | 路由表、token 表、WQE、事件和 VF 栈分别计入每核预算。按最大并发存活量核对 256 KiB 上限 | 发送游标和未用完的 token 表须跨调度轮次保留 |

首个实验沿用三段窗口，统一收发两端的 stage 偏移，按 `min(kMtePushMaxPackRows, stage_bytes / row_payload_stride, remaining_rows)` 选择行数。若合并条件不满足，分片搬运。旧接收路径将 X 和 SF 分区存放，启用统一窗口前必须一起调整地址。Stage 1/2 元数据仍占用该区时，先结束对应访问或另划空间。每种布局在编译期检查对齐和上界。

**大 H 路径已经隔离 token 表。** 基线中 `!fused_row` 分支的 `mte_copy_bytes` 最多使用 4096 B scratch，而 `ub_tok` 从同一基址偏移 2048 B 开始。以 `H=24576` 为例，第一行拷贝可能覆盖后续 token 下标。当前实现将 token 表移出该范围。实机上需用多行、不连续 token 的输入核对 X 和 SF。

#### 5.2 流水与调度约束

1. MTE2 读下一段，MTE3 写上一段，SIMT 同时准备可独立处理的进度或 WQE。每个 stage 在 MTE2 写完后才交给 MTE3，在 MTE3 读完后才允许复用。事件随 stage 分配。发布进度还要满足第 2 节的远端可见性要求。
2. 每个调度轮次为发送、CQ 回收、shared 和接收成块保留执行机会。SQ 满时转到其他通道。缺行或缺 `Free` 时保留候选并继续发送，避免单核同时负责收发时互等。优先处理已发 `PlanReady` 的剩余搬运。
3. 小 B 模式下，先限制准入，再分配 `b`。保守方案只允许 shared 和每条权重槽复用链上最早尚未发完的专家占槽。前驱全部块已发 `XReady` 或确认为空后，后继才可入队。尤其在 `B=1` 时，不能让 `e+3` 先占唯一的槽再等待 `e` 退役。准入条件不限制向远端发数据。
4. 若专家分属不同核，后继需要可见的前驱完成信息。可按权重槽分配 owner，让同一条链由同一核维护，或按专家发布一次内部完成标记。前者限制并行度，后者增加 GM 通知。首版小 B 采用同链同核，`owner(e)=(e % kWeightPoolSlots) % N_D`。槽足以容纳本轮所有块时沿用第 3 节分工。
5. 只有在各 owner 能独立确认 Count、段基址、槽位初始化和本核 UB 可用，且不再依赖全池计划表后，才移除 phase 3 汇合。保留 `RouteReady` 的本地映射完成条件、`DEnd` 前的排空和 `Abort/PeerAbort` 处理。每轮调度沿用 `poll_any_stop(run)`。


### 6. 实施顺序和对照实验

每步沿用相同的路由输入、权重、核数、槽数和后端，单独记录相对上一步与 `bfc622b` 的变化。先检查数据和活性，再测时延。

| 步骤 | 在现有文件内修改 | 要回答的问题 |
|---|---|---|
| A. 固定基线 | `trace.hpp`、`dispatch_pooled_trace.py` 和 `test_dispatch.cpp` 区分首波、通知、观察和消费 | 等待发生在发送、远端观察、凑块、搬运还是权重供给 |
| B. 优化本地路径 | `transport.hpp` 隔离 token 表，按段取路由、拆 X/SF，按 stage 回收 UB | 固定原有批次和取行顺序后，scalar 解码和流水等待减少多少 |
| C. 动态成块 | `dispatch.hpp`、`engine.hpp` 先用现有 `chunk_ready` 求连续可读范围，按到达行成块，保留阶段同步 | 慢源场景下首块提前多少，分段数量和搬运开销增加多少 |
| D. 优化通知 | `config.hpp`、`transport.hpp` 和 Host 布局计算增加累计进度实验。分别比较按源、按专家两种模式 | 通知次数、GM 轮询量、SQ 占用和首批供给时间如何变化 |
| E. 重叠启动 | `dispatch.hpp`、`engine.hpp` 用本核依赖替代 phase 3 汇合，保留收尾协议 | 能否在慢源 Count 到达前让 GMM1 真正开始计算 |

若累计进度无法证明有序可见，保留步骤 C 的分批标记。若按源累计遇到明显的专家间等待，再测试独立专家进度。若专家倾斜导致单 owner 搬运饱和，先量化各核忙闲差，再决定是否把已固定的段交给其他 D 核搬运。

### 7. 验证与验收

#### 7.1 功能与活性

- **行守恒。** Host 参考按 `(epoch,src_rank,token,topk_pos)` 比对每条路由的目的专家、`return_id`、`alpha` 和 X/SF 位模式。每条有效路由恰好一次。核对每个专家的 `first` 覆盖、尾块长度、`ExpertBlockCount`、接收统计及 Combine 最终输出。动态模式下不要求两次运行的物理排列相同。
- **进度边界。** 覆盖 `0、1、M-1、M、M+1、2M` 行，单源跨块，多源拼块，单个通知跨专家，迟到的零 Count，重复观察和旧 epoch。人为延迟一个来源。其他来源凑足 M 行且有空槽时，应在慢源到达前发出该块的 `XReady`。不足 M 行时不得提前封尾。
- **调度与复用。** 测单核和多核、`B=1` 与不回绕两端、`F=0/1/2`、本地 `T=0`、热点专家、重复 TopK、空专家、SQ 满、CQ 延迟、`Free` 延迟、前驱权重滞留和跨轮复用。检查无覆盖、无遗漏、无互等，异常时能沿公共协议退出。Host 分别用 ASan 和 TSan 检查越界和竞争。
- **A5 双端验证。** 分别运行 MTE 与 URMA。收端一旦观察到本轮进度，立即核对整个新增区间的 X、SF 和路由标识。交替写入不同轮次的数据图案，覆盖 SQ 回绕、分批续发和多队列。压力测试配合硬件顺序规范一起判断能否启用累计进度。

前期 CPU 简化模型随机检查 3000 组行数分配，覆盖 11084 个块、7329 次来源段拆分。模型参数包含 `R=1…256` 和 `M∈{64,128,256}`。该检查只验证取行数量与覆盖关系。当前公共协议使用 `kBlockM=128`，其他块高仅用于算法推演。完整内核、跨卡顺序和性能仍待实机验证。

#### 7.2 打点与性能判据

工作区的打点改动在 `bfc622b` 之后。`FusedRouteMetaCount` 标识融合路径，`SendWave0` 标识首波，`SendReadyIssue` 记录发送端发出通知，`RecvReadyObserved` 记录接收端首次观察。观察时间包含轮询间隔。只有同一时钟域内的时间戳才能直接相减。`ready_by_routed_block` 只用于追踪块依赖，动态成块后需按实际取用的来源区间关联通知，不能沿用固定块号反推。

| 指标 | 测量方法 |
|---|---|
| shared 首块与 routed 首块 | 从本 rank 同一轮起点分别计到首次 shared 和首次 routed `XReady`。没有对应块时记为不适用 |
| 首批可算任务 | 对每个 routed 块，在 G 侧记录 `PlanReady`、`XReady` 和同代 `W1Ready` 全部满足的时刻，统计首块和首批达到第 1 节理论任务量的时间。另记 GMM1 实际开算时间。缺少 G 侧记录时只报告 D 的供给时间 |
| 等待与收尾 | 分析 `RecvInboxWait`、每专家 `ExpertBlockCount` 发布、首尾 `XReady`、`DEnd` 及整算子耗时。多核等待可能重叠，不能把各核耗时相加当作关键路径 |
| 资源代价 | 对比每有效行的通知数、进度 GM 读取量、每块段数、SQ/CQ 峰值占用和各 D 核的工作量 |

按 [Dispatch 验证说明](01-dispatch-validation.md) 固定环境和预热方式，对均匀、热点与慢源输入分别测试。每轮先取各 rank 本地耗时的最大值，再跨轮统计 P50 和 P95。打开追踪定位原因，关闭追踪测正式性能。首块与首批时间的下降须超过基线重复测量的波动范围，同时检查稳态吞吐、`DEnd` 及端到端 P95。若首块提前但端到端退化，保留对照配置并定位新增开销，暂不切换默认路径。

---

## 基线设计与实现说明（bfc622b）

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
| 单机机内（`R=8`） | 8 ~ 12 | 机内 7 个 peer 可走 MTE 写对端 Inbox 或独立 FullMesh QP，每 AIV 负责 1 个 peer 通道 |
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

