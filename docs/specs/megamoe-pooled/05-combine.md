# ⑤ Combine · 专家结果回传与源端归约

**设计基线**　[公共协议 v2](README.md) · dev `651d025` · [跨模块评审 PR #9](https://github.com/LingquLab/DeepGEMM-Ascend/pull/9) 待联合确认

每张卡同时承担两种职责。Send 把本卡计算出的每条专家结果送回 token 来源卡，源数据安全后逐块归还槽位。Reduce 在本地收齐本轮全部发送卡的通知后，按原 TopK 顺序计算最终输出。**归还槽位和启动归约是两个独立的事件。**

[1 目标与范围](#1-设计目标与范围) · [2 总体架构](#2-总体架构) · [3 数据布局](#3-数据布局) · [4 Send](#4-send-详细设计) · [5 Reduce](#5-reduce-详细设计) · [6 同步](#6-同步与生命周期) · [7 边界场景](#7-边界场景与正确性保证) · [8 性能](#8-性能分析与优化方向) · [9 联调](#9-独立验证与联调要求)

## 文档分工与维护

**本文是 Combine 的正式设计 Spec。** 后续详细设计直接扩展本文。开发时先查 [README.md](README.md) 确认公共协议，再按本文实现模块内部逻辑。联调时对照 [Dispatch](01-dispatch.md) 和 [GMM](03-gmm.md) 核对上下游的读写条件，并通过 [common.hpp](../../../deep_gemm/include/deep_gemm/megamoe_pooled/common.hpp) 核对公共数据结构、地址布局和同步原语。

| 文件 | 内容与维护方式 |
|---|---|
| [README.md](README.md) | 定义模块边界、公共 GM 布局、信号发布条件和跨轮协议。跨模块实现遵循已联合定稿的版本。 |
| [方案细化待定文档.md](方案细化待定文档.md) | 记录 `MM-001` 至 `MM-016` 的终审结论、决策依据和适用条件。按编号查阅公共约束的由来。 |
| `05-combine.md`（本文） | 集中维护已确认的 Send、Reduce、UB、流水、同步、异常处理及验收要求。涉及公共协议的提案在联合评审通过前标注“待联合评审”。 |
| [05-combine-internal-open-items.md](05-combine-internal-open-items.md) | 在 Combine 分支记录内部待确认项、备选方案、反例和容量分析。确认后将实现要求写入本文，保留评审依据供追溯。 |
| [待确定项/05-combine.md](待确定项/05-combine.md) | 记录跨模块问题、影响范围、涉及的模块和修改建议，通过面向 `codex/megamoe-pooled-dev` 的 PR 联合评审。评审通过后按总设计同步更新公共协议和相关子文档。 |
| `05-combine-validation.md`（验证阶段新增） | 记录功能、接口和性能验证结果，注明环境、Shape、资源配置、预热与测试次数、计时范围。区分理论估算、实测结果和未测项。 |

## 1. 设计目标与范围

### 1.1 模块职责与决策状态

| 事项 | 设计要求 | 状态 |
|---|---|---|
| D → C → D | Dispatch 固定路由和行块。C 按 `Row` 回传，按 `ReturnMap` 归约，独占 `Free` 的发布权 | v2，MM-007、011 |
| G → C | GMM 逐片发布 `ZReady`，全部完成后发布 `GDone`。C1 按整行回传 | 按③文档的整块完成承诺 acquire `GDone`；联合验证生产核汇合 |
| C 池内 | 连续分行、每个 Send 核独占数据 QP、分批等待、多核并行通知、全员就绪后归约、A2 + B | ⑤ 已确认 |
| C → 对端 C | 计算卡确认所有路径写入可读后，每轮向每个对端写一次 `RankReady` | ⑤ 已确认；负责人确认 URMA PollCQ 成功保证目的端 AIV 可读，控制区布局待①③⑤同步 |
| 异常广播 | `DEnd` 前 D 负责，之后 C 接管。建议本地 `CEnd` 后由公共入口继续检查至全局退休 | 前两段按 MM-006，最后一段待③确认 |

下文把上述待审项作为联调目标。公共 v2 的 MM-014 首选同一有序通道在载荷之后发通知。采用多 QP 汇合方案前，须验证第 4 章的目的端可见性条件。涉及公共字段、步长或发布条件的变更按总设计联合审签、升级版本并同步两端。联审前可用模拟信号独立验证，所有参与 rank 须采用同一协议。

**2026-12-19 开发确认。** 负责人确认现用 URMA PollCQ 的成功完成边界保证对应数据对目的端 AIV 可读。各 Send 核取得覆盖本核数据请求的完成证据后发布 DataDone，全卡汇合后发 RankReady，无需新增目的端确认握手。跨机初版采用 Z 直发，沿用现有 MegaMoE 的 GM 输出行作为 WRITE SGE 源；Host 必须使新 pooled Z 及通知源落在正确的注册范围内。机内仍走 MTE。该确认是实现契约，设备实测结果另记于 [验证文档](05-combine-validation.md)。

### 1.2 硬件资源与约束

- 目标为 Ascend A5。C 只使用分给自己的 AIV、各核 UB、GM 和通信资源，无需 AIC、L1 或 L0。核间通过 GM 交接，不读取其他池的核号、局部事件或片上地址。
- 默认分块使用公共常量 `M=kBlockM=128`、`N=kBlockN=512`。每核 UB 按仓库 [UBSizeBytes](../../../deep_gemm/include/deep_gemm/common.hpp#L70-L88) 的 256 KiB 预算计算。所有运行状态都属于当前调用，禁止跨轮保留可变设备全局状态。
- 正确性依赖明确的读写完成和信号顺序。L2 驻留、到达先后、队列号和固定核数均不提供完成证明。

### 1.3 Shape 与数据类型

| 记号 | 约束与含义 |
|---|---|
| `R, r, E, L` | 共 `R` 张卡，本卡编号 `r`。`E` 个 routed 专家均分为每卡 `L=E/R` 个。按 [validate_shape](../../../deep_gemm/include/deep_gemm/megamoe_pooled/layout.hpp#L307-L329) 检查上限 |
| `T[r], Tmax, P` | `0 ≤ T[r] ≤ Tmax`，`Tmax ≥ 1`，`1 ≤ P ≤ 32`。`P×Tmax < 2^31`，旧 24 位打包另需 `R×Tmax×P < 2^24` |
| `F, H, I` | `F∈{0,1,2}`。默认分块下 `H` 是 1024 的正倍数，`I ≥ 512` 且为 256 的倍数。`F>0` 时每个 token 只有一行 shared 结果 |
| `B, b, s, g` | `B≥1` 个物理行块槽。逻辑块 `b` 从 0 计，`s=b%B`，槽代次 `g=1+floor(b/B)`。首代为 1，和非零调用标识 `epoch` 分开 |
| 输入与输出 | `Z`、`Return`、`Shared` 均为 BF16。FP32 累加。`Y` 为 BF16 或 FP32，启用 RMSNorm 时权重类型与 `Y` 一致 |

## 2. 总体架构

### 2.1 数据流

令 `k` 为专家所在的计算卡，`d` 为原始 token 所在的卡。回传时 `k` 是发送方，`d = Row.src_rank` 是接收方。二者可以相同。

```mermaid
flowchart LR
  D["D · Block / Row"] --> S["卡 k · Send"]
  G["G · Z / ZReady / GDone"] --> S
  S -->|"源读结束，逐槽 Free"| D
  S -->|"每条 route 整行写"| T["卡 d · Return"]
  S -->|"本轮全部数据可读后"| A["卡 d · RankReady[k]"]
  T --> V["卡 d · Reduce"]
  A -->|"收齐全部发送卡"| V
  M["卡 d · Expect / ReturnMap"] --> V
  L["卡 d · 本地 Shared"] --> V
  V --> Y["可选 RMSNorm 后写 Y"]
```

例如 Rank 0 和 Rank 2 分别计算 Rank 3 的同一 token 的两个专家。两行写入 Rank 3 不同的 `return_id`。Rank 3 从本地 `RankReady[0]`、`RankReady[2]` 得知这两卡的结果可读，还要等其余 rank 的通知。归约次序由 `ReturnMap[t,p]` 中的 `p` 决定。

### 2.2 资源分组与任务归属

公共入口调用 [run_combine_pool(const RunConfig& run, uint32_t local_id, uint32_t pool_size)](../../../deep_gemm/include/deep_gemm/megamoe_pooled/entry.hpp#L20-L32)。`PoolMap` 提供 C 池逻辑编号。以下分工只依赖池内编号。

| 角色 | 16 核初始配置 | 可配置规则 |
|---|---|---|
| Send | `local_id=0..7` | 前 `Nsend` 个核，`send_id=local_id`，每核处理每块的一个连续分段 |
| Reduce | `local_id=8..15` | 后 `Nreduce` 个核，`reduce_id=local_id-Nsend`，独占 `t % Nreduce == reduce_id` 的 token |
| 槽协调者 | 每槽由一个 Send 核兼任 | `send_id=s%Nsend`，检查该槽代次、汇合所有 SendDone、唯一发 Free |
| 收尾和首错发布 | 建议由 S0 兼任 | 汇合 C 私有进度，唯一发布本池首错或正常 `CEnd`。各队列仍由原管理者操作 |

多核时两组非空，`Nsend+Nreduce=pool_size`。初版用 C 内部配置选择拆分，Host 与设备侧共用相同规则，无需增添 `RunConfig` 字段。单 AIV 时两个逻辑组均为 1，由同一核交替推进。该核复用 UB 前先等上一角色的异步读写完成。

### 2.3 一轮执行顺序

| 时间范围 | Send | Reduce |
|---|---|---|
| 上一轮退休至本轮可写 | 初始化本地进度和返回控制区，参与跨卡握手 | 初始化本轮命中集合和 UB 状态 |
| 行块持续到达 | 按槽推进 Plan、数据提交、完成回收和 Free。槽间允许乱序 | 可获取 `RouteReady` 和有效映射，轮询本地通知，不提前归约 |
| 收到 `DEnd` | 读取最终 `nblocks`，补齐尚未完成的块，汇合本卡所有写入，分工发 Ready | 继续等齐本轮所有槽，包括自环 |
| 通知与归约 | 确认通知写完，继续处理异常和未结清的释放 | 满足第 5 章条件后执行搬入、归约和写回 |
| 正常退出 | 汇合全部进度后发布 `CEnd` | 写回完成后上报本核完成，空任务也参与 |

各核在循环中先检查停止状态，再轮流推进未完成的通信、行块及收尾工作。一次检查未命中就转向其他任务。等待对端时必须保留推进本地发送和异常控制通道的机会。建议按以下顺序组织每轮工作，表中各阶段可以重叠。

```text
每次循环
    检查停止信号、私有首错和 DEnd 交接，异常转入 6.5
    Send 核回收已有请求，轮转扫描活动槽，推进可发送行和尾批
    槽协调者检查同代 GDone 与 SendDone，逐槽发布 Free
    已见 DEnd 的 Send 核核清自己的任务，推进 DataDone、通知和 NotifyDone
    Reduce 核检查 RouteReady 与未命中的 RankReady，条件满足时推进下一片
    收尾核核对释放、通知、输出及排空情况，满足 6.5 后发布 CEnd
```

Send 核发布本核 `DataDone` 后停止扫描 Plan、Row、Z 和 SendDone，仅继续负责的槽位释放与通知收尾。槽协调者仍须推进自己负责的 `s=i,i+Nsend,…`，直到 `DEnd` 给出的最终 `nblocks` 对应的所有 Free 代次均已到达，才能记住 `releases_done` 并停止槽位轮询；不能仅凭 DataDone 或 NotifyDone 跳过最后一次 Free。NotifyDone 发布后不再重复通知收尾。静候期间继续服务通信队列、停止信号和 CEnd，S0 保留首错汇合及全池完成检查；单 AIV 仍继续推进 Reduce。

## 3. 数据布局

本章给出核对用的字节公式。实现统一引用 [types.hpp](../../../deep_gemm/include/deep_gemm/megamoe_pooled/types.hpp) 和 [layout.hpp](../../../deep_gemm/include/deep_gemm/megamoe_pooled/layout.hpp) 的公共结构和访问器。下表偏移相对各自 `run.workspace_base + run.regions.<区域>.offset`。使用受检的 64 位乘加，先检查区域容量，再形成指针。

### 3.1 上游输入

| 区域 | 地址或尺寸 | 访问条件 |
|---|---|---|
| `block_desc` | `128*s`，首 24 B 为 `BlockDesc` | `PlanReady[s]==g` 后读 `epoch,b,kind,expert,first,valid` |
| `row_desc` | `20*(M*s+m)`，默认每槽 2560 B | 同代 PlanReady 后仅读 `0≤m<valid`。尾部未初始化，禁止按 32 B 跨行覆盖 |
| `z` | `2*((s*M+m)*H+j*N)`，每片默认 1024 B | 按 `z_tile_byte_offset` 定位，`0≤j<H/N`。同代 `ZReady[s,j]` 证明该片可读，整行启动见 4.2 |
| `expect_mask` | uint32 位图，`4*t` | 本轮 `RouteReady` 后仅读 `t<T[r]`，第 p 位标记有效路由 |
| `return_map` | uint32，`4*(t*P+p)` | 同上。仅为有效 p 取 `return_id`，无效位置为 `kNone` |

`RowDesc` 顺序为 `src_rank, token, topk_pos, return_id, alpha`。D 保证每个源 rank 在同一轮为每条有效路由分配唯一返回位置且只派发一次。C 做边界检查，省去逐行查重和身份复核。④ 已经应用 `alpha`。

### 3.2 Return Buffer

每卡用一份 `return_buf`，布局为 `BF16[P*Tmax,H]`。设返回编号为 `u`，本地行偏移为 `2*u*H`。D 默认分配 `u=p*Tmax+t`，也可紧凑分配。Send 从 `Row.return_id` 取 u，Reduce 从 `ReturnMap[t,p]` 取 u，均不反推编号。

| 访问 | 基址 | 检查范围 |
|---|---|---|
| 本地注册发送源 | `local_reg_base + local_src_offset` | `local_src_bytes` 覆盖本次 Z 或暂存行，源区在 `local_reg_bytes` 内 |
| 远端数据写入 | `remote_reg_base + remote_active_offset` | `remote_active_bytes` 覆盖目标行，活动区在 `remote_reg_bytes` 内 |
| 远端控制写入 | `remote_reg_base + remote_ctrl_offset` | `remote_ctrl_bytes` 覆盖目标控制槽，控制区在同一注册范围内且与载荷分离 |

`explicit_payload_base=1`，禁止暗加 `4 MiB`。对任意长度为 `len` 的区间，先确认 `off ≤ capacity`，再检查 `len ≤ capacity-off`。回传须满足 `u < P*Tmax`。公共 `combine_return_slice_bounds_ok` 只校验一片，整行发送还要校验从 `2*u*H` 起的全部 `2*H` 字节。也要检查基址和偏移相加无溢出。

### 3.3 Shared Buffer

`F>0` 时 `shared_out` 分配 `BF16[Tmax,H]`，行 t 的偏移为 `2*t*H`。D 生成 `Row=(r,t,kNone,kNone,1.0)`。Send 仅复制本地 shared 行，不占 Return 位置，不跨卡传输。`F=2` 时 G 仍只产生一个结果向量。`F=0` 时不访问该区。

### 3.4 RankReady 控制区（待联合评审）

每个接收 rank 在 `c_return_ctrl` 按发送 rank 预留 `R` 个槽。设 `A=kSignalStrideBytes=128`。`RankReady[k]` 位于 `A*k`，只使用前 4 B 的 uint32，其余字节保留。使用 `signal_ptr` 定位，每轮唯一写入方为卡 k 上负责该目标的 Send 核。槽值等于 `epoch` 时，接收卡可按后端规定读取 k 发来的所有行。该区与 `peer_abort`、`return_buf` 互不重叠。

### 3.5 C 私有 Workspace

Host 通过 `PoolPrivateSizes` 向公共 `compute_workspace_layout` 提供字节需求。以下为 C 内部布局建议。名称仅描述 C 私有状态，均不新增公共字段或公共信号。`c_private_progress` 按下表次序排列独立信号，每项占 A 字节。

| 相对起始槽号 | 数量 | 记录与写入方 |
|---|---|---|
| 0 | `B*Nsend` | `SendDone[s,i]=g`，下标 `s*Nsend+i`，核 i 对本槽的源访问结束 |
| `B*Nsend` | `Nsend` | `DataDone[i]=epoch`，核 i 本轮载荷全部可读，含本地 shared |
| `(B+1)*Nsend` | `Nsend` | `NotifyDone[i]=epoch`，核 i 发出的通知全部完成 |
| `(B+2)*Nsend` | `Nreduce` | `ReduceDone[a]=epoch`，核 a 的 Y 写回和输入读均结束 |

- 这四组信号占 `A*((B+2)*Nsend+Nreduce)` 字节。其后按 128 B 对齐为每核首错记录、槽状态、在途请求和队列进度留空间。按实际队列深度和在途上限核算总量，不把信号表大小当作完整的 `c_private_progress_bytes`。每条在途记录至少能追溯 `(s,g)`、源类型、暂存位置、提交序号及尚欠的完成条件。
- 初版 Z 直发，不分配整行发送暂存。`c_send_staging` 仅预留 `Nsend*A` 字节，保存每核一个本轮不可变的 epoch 通知源；该区须注册并保持到通知及异常控制队列排空。后续若引入整行暂存，须另计 `Nsend*W*align_up(2*H,A)` 容量，且未确认网卡源读结束前禁止复用。
- 私有进度区的槽状态之后为每个 Send 核分配一份长度为 `R` 的 peer 索引。远端项为 `uint32 {data, abort}`，保存公共通信表的描述符下标，无效项为 `kNone`。只有 S0 填充和使用远端 abort 字段，数据与 RankReady 共用 data 字段。自环无需通道，其索引项可供 Host 标记预构建状态，详见 §4.4。每核索引切片按 128 B 对齐，占 `align_up(8*R,A)` 字节，EP64、8 个 Send 核合计 4 KiB。Reduce 核不构建索引。公共 ABI 和 C 私有区大小不变。
- `c_return_ctrl_bytes ≥ R*A`。本地信号清零范围不包含这些 C 区域。第 6 章规定初始化时机，避免覆盖已到达的结果。

### 3.6 最终输出

`run.output_y` 指向外部连续的 `Y[T[r],H]`。`run.output_is_fp32` 决定每个元素的字节数 `Dout∈{2,4}`。第 t 行偏移为 `Dout*t*H`。`enable_rms_norm` 打开时，`rms_weight` 覆盖 H 个同类型元素，使用 `run.rms_eps`。不读写 `[T[r],Tmax)` 的输出或映射。

## 4. Send 详细设计

### 4.1 多核任务划分

#### Send 按块内有效行连续均分

取得同代 `PlanReady[s]=g` 后，从 `BlockDesc` 读取逻辑块号 `b` 和有效行数 `valid`。每个 Send 核独立算出唯一的半开区间 `[begin, end)`。当行数不能整除时，按逻辑块号轮转多分一行的起始核，使 `B=1` 反复复用同一物理槽时仍能轮转。公式只依赖块描述和组内编号，所有核按相同规则计算，允许不同槽乱序完成。

```text
S      = Nsend                         # S >= 1，0 <= send_id < S
q, rem = divmod(valid, S)
first  = (b % S) if rem != 0 else 0
i      = (send_id + S - first) % S
begin  = i * q + min(i, rem)
end    = begin + q + (1 if i < rem else 0)
```

按逻辑分段号 `i` 排列时，首段起于 0，相邻段首尾相接，末段止于 `valid`。每个核分到 `q` 或 `q+1` 行。轮转仅改变分段归属，保持原始行号和路由身份。

| 8 个 Send 核的输入 | 非空分段归属 | 其余核 |
|---|---|---|
| `valid=128` | S0 负责 [0,16)，依次至 S7 负责 [112,128) | 无 |
| `valid=13, b=3` | S3–S7 各 2 行覆盖 [0,10)，S0–S2 各 1 行覆盖 [10,13) | 无 |
| `valid=3, b=7` | S7、S0、S1 依次负责第 0、1、2 行 | S2–S6 确认空任务 |

每个 Send 核独立获取本代 Plan，核对 `epoch`、`b=(g-1)*B+s`、块类型、专家号和 `1≤valid≤M` 后才访问行。每核跟踪当前 `(s,g)` 和下一待发的行，确认该代后不再为相同 Plan 重复提交。空分段核也须结束对元数据的读取并参与 SendDone。槽协调者独占归还计数和 Free 的发布权。

#### S1 顺序发送与独立完成回收

每个 Send AIV 在核内维护一份 `CombinePushState`，保存当前逻辑块、下一行、段尾、块类型、最后一个 URMA 序号及活动标志。仅在首次取得同代 PlanReady 和 GDone 时读取 Block 并划分区间。遇到背压时先排空本段 MTE，保留行游标和 URMA 序号。下次从未提交的行恢复。原 GM SlotTask 空间保留以兼容已有私有布局，内核不再读写它。

1. 发送游标从逻辑块 0 开始。正常顺推由 `b` 直接算出 `s=b%B`、`g=1+b/B`。顺序游标达到已提交块号上界时不读取 SendDone。一次调度最多尝试 16 次顺序推进。
2. 当前块未就绪时，每轮额外探测最多 4 个其他物理槽，持续未就绪时轮转偏移，覆盖全部槽。旁路只能认领该核 `SendDone[s]+1` 对应的一代。通过本核已确认代次和待回收队列去重。顺序游标再次经过这些块时跳过已提交的块。
3. **M1** 连续发送最多 4 个逻辑块后排空 MTE。存在未排空的 MTE 或尚未完成的 URMA 时，把块号和本块 URMA 完成序号放入核内 16 项 FIFO。MTE 排空后按单数据 QP 的完成边界逐块确认。没有在途 MTE 且本块 URMA 已完成时可直接确认。FIFO 满时排空窗口、提交 WQE 尾批并返回外层推进 CQ。
4. 协调核独立轮转检查自己负责的槽，每轮最多 4 个。只有同代 GDone 和全部 SendDone 成立才可发布 Free。即使发送游标停滞、尚未收到 DEnd 或已经发布 DataDone，仍推进未完成的 Free。
5. 每核对每个逻辑块只计一次提交，空分段同样计数。收到 DEnd 后，要求最大已提交块号小于 nblocks，已提交块数等于 nblocks，当前段、待回收队列及传输队列全部排空，才能发布 DataDone。S0 发布 CEnd 前继续逐槽验证最终 Free 代次。

**停止检查**　调度入口完整检查本轮 LocalStop、池 Abort 及 PeerAbort。每段开始和背压恢复时从下一行重新计数，第 0、8、16… 行执行完整检查，其余行检查 LocalStop。空槽探测不再逐槽重复完整检查。SendDone、Free、DataDone、RankReady、NotifyDone 及 CEnd 发布前保留完整检查。停止后禁止继续发布成功信号，已发操作仍须排空或由 Host 隔离。

**S2 停止信号读取**　每核初始化时只保存三个 GM 基址、rank 数和 epoch。完整检查每次重新读取信号，每组先发起四个相互独立的标量读再判断。EP8、16、32 采用固定循环边界，其余规模按四个一组加尾项处理。EP16 正常路径仍读 1 个 LocalStop、5 个池 Abort 和 16 个 PeerAbort，优化目标是地址计算和分支开销。检查点及成功发布条件保持不变。 **S3-A** 对 EP16 显式展开 4 组各 4 个 PeerAbort 读取，组间没有依赖分支，检查频率不变。

### 4.2 Z 的读取与目的地址

**M2 整行读取策略**　`COMBINE_M2=1` 时，专用 Send 核对 MTE 搬运的 Z 行、Reduce 核对 Q=H 的 Return 行使用 `NOTALLOC_DROP`。分片读取、SharedOut 读取、单核同步拷贝、控制区、元数据、MTE3 写入策略及 URMA 直发均沿用原路径。此实验仅改变缓存提示，完成证据及可见性要求不变。

1. `PlanReady` 允许准备安全的元数据快照。routed 行检查 `src_rank<R`、`token<Tmax`、`topk_pos<P` 和返回地址。本地来源可进一步按 `T[r]` 检查。远端 token 不受计算卡本地 token 数限制。shared 行检查本地来源、`token<T[r]` 和 `kNone` 标记。
2. C1 等同代整行可读。按③文档，`GDone` 发布前已汇合全部生产核、全部 ZReady 与本块读写退役，Send acquire 同代 `GDone` 后启动整行发送。GMM 继续保留逐片 ZReady，联调验证 GDone 兑现整块承诺。D 的 `RouteReady` 和 `DEnd` 都不阻塞首块发送。
3. 每条有效 route 单独写 `2*H` 字节，即使相邻行去往相同 rank 也不合并。只保留后续完成检查所需的独立信息，禁止把 `Row` 指针挂到延迟处理的请求上。

**B1 行元数据**　专用 Send 核在取得同代 GDone 后，以一次 MTE2 搬入 `RowDesc[next:end]`，按原字段校验每行。16 行为 320 B，最多 128 行为 2560 B。仅 UB 步长向上对齐至 32 B，GM 长度严格取 `20×(end-next)`。用事件 7 的 S → MTE2 和 MTE2 → S 保护缓冲复用与标量读取。背压恢复只重新搬入未发后缀，空段和只等 CQ 的重试不搬入。单 AIV 保留 GM 标量读。

### 4.3 本地与机内 MTE 路径

自环将数据写入本地 Return，shared 写入本地 Shared。机内走 MTE 时按目标卡通道取得可写 GM 地址。专用 Send AIV 使用整行三缓冲，行缓冲可跨块轮换，异步范围限制在当前发送窗口内。

令 `row_bytes=2*H`、`stride=align_up(row_bytes,128)`。Send 核 UB 布局如下，容量计算使用受检的 64 位运算，启动前拒绝无法放下两行的配置。 表中为默认 32 条 WQE 的布局。64 条时两个队列各占 4096 B，Control 起点为 4096，其余区域的起点整体增加 4096 B。

| UB 区域 | 起始字节 | 容量 |
|---|---:|---:|
| Data WQE | 0 | 2048 B |
| Control WQE | 2048 | 2048 B |
| 专用 Send 控制字 | 4096 | 保留 128 B，使用前 32 B |
| 专用 Send RowDesc | 4224 | 最多 2560 B |
| Stage 0 | 8192 | stride |
| Stage 1 | 8192 + stride | stride |
| Stage 2（容量允许时） | 8192 + 2×stride | stride |
| 可选 peer 缓存 | 8192 + stages×stride | R×64 B |

**C3**　H=5120 时 row_bytes=stride=10240 B，三缓冲基础占用 38 KiB，EP16 加上 peer 缓存共 39 KiB。UB 只能容纳两行时回退到两个 Stage，剩余容量不足时通过 GM 索引访问 peer。每个缓冲只保存一个专家结果行，独立 Reduce AIV 的 UB 布局不变。单 AIV 交替执行 Send/Reduce 时保留队列后的 4096 B同步分段搬运区，关闭两种缓存。Ready/PeerAbort 等控制字保留同步 MTE 或原 URMA 路径。

- 仅在实际提交 MTE 数据行时递增 `mte_issued`，按 `mte_issued % stages` 轮换缓冲。穿插的 URMA 行不占缓冲、不改变该序号，不能按原始 row 奇偶选择缓冲。
- 各 Stage 使用独立的核内事件 0、1、2。`MTE2 → MTE3` 保证当前行读入后才能写出，`MTE3 → MTE2` 保证上一次写出后才能覆盖同一缓冲。提交后不做逐行 `PIPE_S` 等待，使下一行 MTE2 可以和上一行 MTE3 重叠。
- 以核内累计提交块数的 4 的倍数为窗口边界。遇首选槽阻塞、提交背压、尾批、错误或停止时提前排空，消费使用过的各 Stage 复用事件，汇合 `PIPE_MTE2 → PIPE_S` 和 `PIPE_MTE3 → PIPE_S`，执行 GM 可见性屏障。纯 URMA 窗口无需 MTE 排空。
- 窗口内没有 MTE 完成证据时不发布对应的 SendDone。排空后，各块仍须单独核对 URMA 完成序号和 Stop。停止或失败时禁止补发成功信号。保留未提交行游标和 URMA 边界，绝不重发已提交行。公共 Free、DataDone 和 RankReady 条件不变。
- 机内远端写入还需满足所用后端对目的卡可见性的规定。只有通过本地可读检查或取得远端可读证明，才计入本轮 DataDone。URMA WQE 发布也使用 MTE3，可能压缩流水重叠空间，实际收益须在 A5 测量。

### 4.4 跨机 URMA 路径

#### 每个 Send AIV 独占一条数据 QP（已确认）

采用 URMA 时，初版 8 个 Send AIV 使用 8 条数据 QP。每条 QP 可向所有 rank 发数据。Send 核负责自己分段内的每一行，根据 `Row.src_rank` 选对端、根据 `Row.return_id` 定位目标行，自行提交、轮询 CQ 并回收。多个 Send 核向同一 rank 发数据时各用自己的 QP，无需跨核转交任务。自环和纯 MTE 拷贝不占数据 QP，`PeerAbort` 控制通道单独配置。

- 启动时按 C 池内的 `owner_worker_id` 绑定数据 QP，用 `peer_rank` 查找该核对应的对端描述符。不同对端的描述符可指向相同的物理 SQ/CQ，管理者保持一致。队列进度按物理队列维护，同一 QP 发往不同对端的写入共用一套提交、完成和回绕计数。
- `Nsend` 与队列资源均由配置提供。该方案要求每个参与 URMA 发送的核都能独占一条覆盖各目标的 QP。启动前按物理队列核对映射和目标覆盖范围，不能用描述符条数代替 QP 数量，或按物理核号推导队列编号。
- 例如 S0 用自己的 QP 依次发往 Rank 3、Rank 5 和 Rank 3，S1 同时用另一条 QP 发往 Rank 3。两核分别确认各自的数据完成，整卡汇合后只向 Rank 3 写一次 Ready。

按 `owner_pool=kC`、`direction=kCombineReturn`、核号和 peer 选择通道。按 `(device_id,domain_id)` 分别校验 D/C 的物理 SQ 集合和 CQ 集合互斥，包括控制队列。通信表中的跨 peer 别名只允许同池同管理者使用。在同一 QP 上切换 peer 时保留该队列的提交和回收进度。

同一物理 QP 的所有 peer 描述符必须声明相同的 `queue_depth`，单位为 64 B 基本块。Host 分别校验数据 QP 和 Abort QP。设备首次绑定和复用时均核对实际 SQ 深度。首次绑定先校验 TileXR 的 QP 数量、索引及 SQ、SCQ、MemInfo 表基址，再获取并检查队列上下文。构造模板或直接编码 WQE 前检查对应 peer 的内存描述符及 `eidAddr`。检查失败按传输错误处理，禁止推进该请求的提交序号。

**B2 通道索引和 peer 缓存**　Host 每轮先清理私有区，使用 Host 通信表完成 `combine::validate` 后，可在上传前调用 `combine::prepare_host_channels(run, image)`。自环项记录 `{epoch,num_comm_channels}`。上传表的次序必须与预构建时一致。缺少匹配标记时，各 Send 核在设备侧各扫描一次公共表建索引。两种方式均要求通信表、注册与 peer 元数据在全局退休前保持有效且不变。

专用 Send 核按索引检查每个远端的 Return 区间。对于 URMA，同时检查整段 Z 注册和物理队列归属，调用 TileXR 生成带 EID 的 48 B WRITE 头模板。每个 64 B 缓存项还保存 Return 基址、后端及源 token。发送时继续检查行偏移和长度，按当前逻辑 head 更新 SQ 下标、owner 和目的地址，再用 TileXR 写入源 SGE。队列进度始终由本核唯一的队列管理器维护。缓存放不下时使用原索引路径。RankReady 和独立 PeerAbort 仍查 GM 索引，不依赖数据缓存初始化成功。

| 路径 | 选择条件 | 发送流程 |
|---|---|---|
| Z 直发（初版） | Host 提供合法的本地源注册及可见性保证 | 用整行 Z 作发送源，记录对应 WQE 及其完成边界 |
| 注册整行暂存（后续备选） | 后端无法直接从 Z 发网，需要另行适配 | 本次不实现该路径；不得在直发注册无效时静默切换 |

启动前若无合法的 Z 直发注册范围，报告配置错误。远端数据地址只使用通信表中约定的接收区，禁止依赖旧 workspace 的隐式前缀。

### 4.5 分批提交与 PollCQ（2.3-A）

每条物理 QP 独立维护提交序号、批末序号、已回收范围和未完成请求。区分三个事件。

| 事件 | 可以执行的动作 | 仍需证明 |
|---|---|---|
| 请求已提交 | 记录序号、推进提交游标 | 源读结束和目的端可读 |
| 网卡已读完源 | 回收对应暂存位置或解除对 Z 的引用 | 数据写入在目的端可读 |
| 目的端可读 | 将对应数据计入本核写入完成范围 | 所有核、所有路径均完成，才能发布 RankReady |

**C7 批量提交**　默认每 32 条 WQE 提交一次，可用 `COMBINE_WQE_BATCH=64` 重建。批末按 TileXR 规则设置有序完成标记，搬入 SQ 并敲门铃。等待 GDone 时已有至少 4 条就提交，较小尾批最迟在下次 service 提交。遇背压、FIFO 满或结束时提交尾批。C6 轮询不强制截断跨窗口的大批次。

**C8 描述符**　数据快速路径沿用 TileXR 产生的 peer 模板。按 8 个 64 位字写入位置与 owner、路由与 token、远端地址、长度与本地 token、源地址。未缓存路径和控制消息仍调用 TileXR 编码。用实际 TileXR 头文件逐字节比对两种批量的满批、尾批和回绕。

每次外层调度分别为数据 CQ 和 Abort CQ 提供最多 8 个 CQE 的回收额度。逐项确认成功后更新完成序号和队尾，队列为空、下一项未就绪或发生错误时立即结束该队列的本次轮询。

**C6 发送中回收**　每核每提交 4 个逻辑块且存在待回收块时，额外尝试读取最多 8 个数据 CQE，只查询已提交的 WQE，保留未满的尾批。按原有完成序号从队首推进 SendDone，逐项复查停止信号。队列错误或停止立即结束本次发送。16 项待回收容量和外层 Abort 预算保持不变。

**已确认的 URMA 契约**　采用现用 TileXR ordered-completion / SQ frontier 语义：覆盖目标提交边界的成功 PollCQ 证明此前对应数据对目的端 AIV 可读，同时解除相应 Z 源引用。实现使用相同 CQE owner、状态和 entryIdx 语义进行有界增量回收，不能把尚未出现的 CQE 当成功，或用任意一个 CQE 代表整卡完成。各核取得自身完成证明后才参与 DataDone 汇合。替换通信后端时须重新落实该契约；CPU 模型不构成网络硬件证明。

### 4.6 行块 Free 与空间回收

每槽的释放路径为 `PlanReady → 同代 Z 可读 → 接管全部有效行 → SendDone 汇合 → Free`。每个 Send 核结束本代最后一次 `Block`、`Row`、`Z` 访问后仅发布一次 `SendDone[s,i]=g`。直发须确认全部相关网卡源读结束。暂存路径中，只要副本已独立保存且原槽读取已退役，网络可继续使用副本。

槽协调者取得同代 `GDone` 和全部 `SendDone`，确认自身也不再访问原槽后唯一发布 `Free[s]=g`。发布后仅能读取私有记录。D 可立即覆盖原槽。`Free` 不等 `DEnd`、其他专家、`RankReady`、`Y` 或 `CEnd`。每次只按明确的源读证据回收对应空间。

### 4.7 整卡通知

#### Send 多核并行发布 Ready（已确认方案 B）

1. **核清本轮数据。** 取得本地 `DEnd=epoch` 后，按 `nblocks` 核对本核在每槽的分段数（含空分段）。最后一批必须已经提交。检查所有 MTE 写入及各 QP 完成范围覆盖最后一条数据 WRITE，包括从已释放槽复制到暂存区的请求。用 4.3 和 4.5 的条件确认目的端可读。
2. **本地汇合。** Send 核 `i` 确认自己本轮的数据全部完成后，在 C 私有 GM 发布 `DataDone[i]=epoch`。无数据的核也要在核清任务后发布。每个 Send 核取得全部 `Nsend` 个本轮 DataDone 后才能发送任何 Ready。汇合只涉及本卡 Send 组，不能等待 Reduce 或对端通知。
3. **并行通知。** 发送卡 `k` 上的 Send 核 `i` 依次处理 `d=i, i+Nsend, … < R`。目标卡 `d` 的唯一写入者为 `d % Nsend`，即使该核没有向 `d` 发送过数据也负责通知。它向卡 `d` 的 `RankReady[k]` 写一次 `epoch`。URMA 使用本核独占的 QP，机内按目标通道写入，自环在本地发布。仅在提交成功后推进目标游标，重复轮询时不得重复提交。
4. **通知收尾。** 核 `i` 确认所有分配给自己的通知均已写完后发布 `NotifyDone[i]=epoch`。无目标的核在本地汇合后直接确认。唯一的 `CEnd` 发布者收齐全部 NotifyDone 后还须核对下文的接收、输出和排空条件。等待期间持续检查停止信号，发生错误按异常协议退出。

例如 EP64、`Nsend=8`、发送卡为 Rank 0 时，S0 负责 0、8、16、…、56，其中 0 为自环。S3 负责 3、11、19、…、59。即使只有 S0、S1 向 Rank 3 写过数据，仍由 S3 向 Rank 3 的 `RankReady[0]` 写一次。全卡共 63 次远端通知和 1 次本地发布。零路由卡对、`nblocks=0` 和 `T=0` 的卡同样参与。

`DataDone` 与 `NotifyDone` 使用不同槽，避免快核完成通知后覆盖慢核尚未读到的状态。8 个 Send 核合计占 2 KiB。两组信号只写本地，不产生额外的远端握手。

**N1 通知批次**　Send 核首次观察到全部 DataDone 后记住本轮汇合结果。每次调度最多处理 4 个归属自己的目标，逐目标检查停止状态。成功才推进游标，遇背压提交已成功的前缀，下一次从首个未发送目标恢复。全部目标已提交、通信排空且无错误或停止后发布 NotifyDone。EP16、8 Send 时每核负责两个目标，无背压时可一次提交两条通知。每个发送 rank 对每个目标仍只发布一次 RankReady。

## 5. Reduce 详细设计

### 5.1 等待本地 RankReady

每个 Reduce 核仅轮询本地 GM。为本轮维护 `ceil(R/32)` 个 uint32 的命中位图，尾字只比较有效位。已命中的槽无需逐行重读。收齐所有 `RankReady[k]==epoch` 后，按后端要求处理载荷缓存。任何 rank 即使没有向本卡发送数据也必须通知，自环计入 R。

归约还需 `RouteReady==epoch` 和可选的 `Shared[t]` 完成。自环 Ready 也必须等待全部 Send 核的 DataDone。各核在发布 DataDone 前须完成本地 shared 的 MTE3 写入，通知核取得全部 DataDone 后才发布自环 Ready。这样可以用本地自环通知证明 shared 已可读，无需增加跨池的 SharedReady。即使某个 token 提前到齐，仍等全部 R 个通知。`T[r]=0` 时跳过输出，保留接收和收尾检查。

### 5.2 Token 任务分配

核 a 依次处理 `t=a, a+Nreduce, … < T[r]`。设 t 是该核第 n 个任务（从 0 开始），则 `t=a+n*Nreduce`。一个 token 的所有通道均由该核完成。核间不传中间累加结果。

本轮首次取得 RouteReady 和全部 RankReady 后，核内记录就绪状态。**A6**　专用 Reduce 核每批最多处理 8 个 token，单 AIV 交替执行时上限为 4。Engine 在批首完整检查停止信号，批内逐 token 读 LocalStop。池和对端 Abort 的检查间隔至多一批。尾批按剩余数量执行。末批写回排空后再次检查停止信号，确认正常才发布 ReduceDone。

**R3 提前解析路由**　`COMBINE_R3=0` 时沿用 R1，在 RouteReady 后预解析本核前两个 token 的映射。默认打开 R3。专用 Reduce 核在 BF16 输出、H5120、TopK6、无 Shared 和 RMS 且 Q=H 时使用此路径。先取得本轮 RouteReady，再查本地 RankReady。若通知尚未收齐，每次轮询最多解析本核后续 4 个 token 的 Expect 和 ReturnMap。每个 token 前检查 LocalStop，回到外层后再完整检查停止信号。只读取有效位对应的映射，按 TopK 顺序保存通过范围检查的编号及数量。此时不读取 Return 数据。

专用 Reduce 核复用本核 UB 的行描述符临时区，从 `kCopyOffset + 128` 到 `kScratchBytes` 前共 3968 B，与 Send 核分属不同 AIV。快照入口在创建 Engine 前已用完配置临时区。每项 28 B，容量 141 项。BS256、8 个 Reduce 核时每核最多缓存 32 项，共 896 B，保留原有输入和输出缓冲布局。单 AIV、分片及其他配置沿用原来的逐 token 解析路径。

**R1 跨 token 预取**　收齐全部 RankReady 并复查 Stop 后，有缓存时执行一次 UB 屏障，按本核的 token 顺序跨批消费。通知提前到齐或缓存已满时，其余 token 在预取前按需解析，无需等待缓存填满。每批最多 8 个 token，在另一输入 Stage 提前发射下一 token 的 Return 读取，按有效 TopK 顺序归约，输出缓冲独立轮换。数据预取不跨批，尾批不越界。停止或元数据错误时消费未使用的 MTE2 完成事件并清理输出流水。

1. 读取 `Expect[t]`，按 p 升序提取有效位并查 `ReturnMap[t,p]`。只对有效编号访问 `Return[u,:]`。无效位置不搬入。紧凑编号不保证行距一致，仅当实际地址满足等距条件时才合并 DMA。
2. 若 `F>0`，把一行 `Shared[t,:]` 放在全部 routed 行之后。每个 token 的有效行地址可跨片复用。`P=32` 时使用完整 32 位掩码，shared 单独记录，不对 32 位整数左移 32 位。
3. 归约后只写自己的 `Y[t,:]`。无有效输入且无 shared 时结果为零。全部 token 的写回结束后发布本核 ReduceDone，无任务的核也要完成本轮检查。

### 5.3 UB 布局（A2）

每个 Reduce AIV 的输入和输出各有两块独立缓冲。定义 `K=P+(F>0)` 为最多输入行数，`Q` 为片宽。按最大容量分配，运行时仅搬运有效行。

| UB 区域 | 容量（字节） | 复用时机 |
|---|---|---|
| Input Ping / Pong | 每块 `2*K*Q` | Vector 读完这一片后允许 MTE2 覆盖 |
| Output Ping / Pong | 每块 `Dout*H` | MTE3 写完这一行后允许 Vector 覆盖 |
| 可选 RMS Weight | `Dout*H` | 每核从 GM 搬入一次，当前调用内复用 |
| 可选平方和 | `64*4` | 当前 token 的归一化用完后复用 |
| 元数据、对齐及临时区 | 按实现核算 | 包含当前任务的地址信息及实际保留区 |

### 5.4 沿 H 自适应分片（B）

#### 片宽选择

令 `U` 为扣除元数据、对齐和临时区后的可用 UB 字节数。先计算两行输出、可选权重与平方和的占用，剩余字节平均分给两块输入。参考 [make_reduce_buffer](../../../deep_gemm/include/deep_gemm/mega_moe.hpp#L168-L182) 的向量对齐方法，计算时使用受检的 64 位整数。

```text
fixed_bytes = 2 * H * Dout + (RMSNorm ? H * Dout + 256 : 0)
V = sizeof(vector_bfloat16_t) / sizeof(bfloat16_t)
if fixed_bytes > U:  转入容量不足处理
Q = min(H, align_down((U - fixed_bytes) / (2 * K * sizeof(bfloat16_t)), V))
if Q == 0:           转入容量不足处理
```

- `Q=H` 时，一次搬入一个 token 所有有效输入的完整行。`Q<H` 时，每次搬入所有有效输入的同一段通道，仍按原 TopK 顺序累加。分片只影响本地 GM 到 UB 的读宽，不改变 Send 的整行回传和通知次数。
- `base` 从 0 开始，每次增加 Q。尾片取 `q=min(Q,H-base)`。GM 相邻通道连续，UB 以实际 q 紧排输入行，传给归约函数的行距也必须是 q。输出写到当前 token 的 `Output[base:base+q]`。
- **容量边界**　如果连双输出和最小片都放不下，继续缩小输入宽度已无效。建议为超大 H 单独评估双输出分段写回。开启 RMSNorm 时可用首遍计算整行平方和、次遍按相同顺序重算并归一化的方法，权重按片搬入。该路径尚未验证。实现前须在启动检查中明确报告容量不足，禁止下溢、截断或以零步长运行。

### 5.5 输入输出流水

MTE2、Vector、MTE3 通过核内事件交接。输入缓冲按本核连续处理的**分片序号**轮换，输出缓冲按本核的**任务序号 n** 轮换。同一 token 的各片写入同一行。不能用全局 token 编号的奇偶判断缓冲归属。

```text
整行路径示例，Nreduce=8，核 a=0          推进方向 →
MTE2      读 t0 → I0    读 t8 → I1    读 t16 → I0   读 t24 → I1
Vector                  算 t0 → O0    算 t8 → O1    算 t16 → O0
MTE3                                  写 O0 → Y0    写 O1 → Y8
```

这是依赖关系示意。各引擎的实际持续时间由硬件决定。首个任务直接使用空闲缓冲，之后每次复用遵循下表。

| 交接 | 条件 |
|---|---|
| MTE2 → Vector | 当前片有效行与可选 shared 全部搬入，才读取输入 |
| Vector → MTE2 | 本片最后一次向量读取完成，才允许覆盖该输入缓冲 |
| MTE3 → Vector | 同一输出缓冲上一次写回结束，才允许写入新 token 的首片 |
| Vector → MTE3 | 末片归约及可选 RMSNorm 完成，才整行写回 |

结束时只等待实际提交过的读写，两个输出缓冲都要排空。单核兼任 Send 时不能在切换角色时覆盖仍在使用的缓冲或复用未退役的事件。

### 5.6 FP32 归约

复用 [vf_combine_reduce](../../../deep_gemm/include/deep_gemm/simd/mega_moe.hpp#L464-L527)。对每组向量通道，将 BF16 精确扩展为 FP32，在向量寄存器中按 p 升序逐次相加，shared 最后加。重复专家的不同位置各自参与，零权重的有效位置也按映射读取。C 不再乘 `alpha`，不按卡先求局部和。

### 5.7 RMSNorm 与精度

令 `v` 为 FP32 累加结果，`u=cast_Y(v)`。BF16 输出沿用最近偶数舍入，FP32 输出保留原值。关闭 RMSNorm 时直接写 u。开启时使用 [vf_rms_norm](../../../deep_gemm/include/deep_gemm/simd/mega_moe.hpp#L529-L557) 的运算次序。

```text
square_sum = sum_h(float(u[h]) * float(u[h]))
inv_rms    = 1 / sqrt(square_sum / H + rms_eps)
Y[t,h]     = cast_Y(float(u[h]) * inv_rms * float(rms_weight[h]))
```

首片清零 64 路 FP32 部分和，后续片沿通道顺序延续，末片才进行横向归约并归一化。BF16 路径必须先舍入再求平方。下一个 token 在当前 token 用完平方和后才复用这 256 B。验收同时检查累加顺序和舍入位置，反例见[内部评审](05-combine-internal-open-items.md#三精度与数据布局)。

## 6. 同步与生命周期

### 6.1 模块内部同步

C 的本地 GM 信号沿用 [sync.hpp](../../../deep_gemm/include/deep_gemm/megamoe_pooled/sync.hpp) 发布与获取原语。每个信号每代只有一个写入者。发布者先将实际参与的引擎汇合至 `PIPE_S`，再执行 `DSB_DDR` 和设备写。获取者通过 `acquire_signal_eq` 观察到精确匹配后再读载荷。不得用裸 `volatile` 或普通赋值替代。

- 最后一次 MTE2 读退役用 `release_signal_after_mte2` 或等价的显式 `PIPE_MTE2 → PIPE_S` 汇合。MTE2 到 MTE1 的核内依赖不能证明标量侧可回收源区。
- 写入载荷后用 `release_signal_after_mte3` 或等价的显式汇合。涉及多个引擎或多个核时先分别取得各自的完成证明，再由唯一发布者用 `release_signal_scalar` 发布。公共原语不替代网络完成确认。

### 6.2 跨模块 GM 信号

| 信号与区域 | 写方 → 读方 | 精确匹配后允许的操作 |
|---|---|---|
| `PlanReady[s]=g` / `plan_ready` | D → C | 读取本代 Block、有效 Row，准备分段与地址 |
| `ZReady[s,j]=g` / `z_ready` | G → C | 读取有效行的第 j 个 N512 片，平铺索引用 `z_ready_flat_idx` |
| `GDone[s]=g` / `g_done` | G → C | G 已结束对该槽的访问。配合本地源读退役判断 Free。整行读启动另见 4.2 |
| `Free[s]=g` / `block_free` | C → D | D 可以复用本槽，C 不再访问这一代的原数据 |
| `RouteReady=epoch` / `route_ready` | D → C | 读取本地有效区内的 Expect 和 ReturnMap |
| `DEnd=epoch` / `d_end` | D → C | 读取固定的 `nblocks`，核对本轮总数并接管跨卡异常广播 |
| `CEnd=epoch` / `c_end` | C → 入口 | 本地 C 已完成正常收尾，入口继续执行全局退休检查 |

### 6.3 跨 rank 同步

`RankReady[k]` 与 `PeerAbort[k]` 独立存放，不能借用返回数据位型充当哨兵。前者表示正常完成，后者要求停止。轮询通知时也要检查异常。若本卡部分通知发出后发生失败，立即停止后续正常通知，启动异常流程。已到达的单卡 Ready 不授权上层消费失败轮次的输出。

### 6.4 单 Return Buffer 跨轮复用

1. 公共入口按 `last_used_epoch` 确认上一次实际使用该 workspace 的所有 rank 已停止读写，包括迟到的控制请求。新 workspace 跳过旧轮检查。不能假设前一轮是 `epoch-1`。
2. 安全退休后，入口只清公共本地信号范围。C 初始化私有进度、队列跟踪状态和命中位图。首次使用或复用 epoch 值时，在宣布可写前使所有可能命中旧值的控制槽失效。Return 载荷无需逐轮清零。按握手协议保护 `PeerAbort` 和握手区，不能在对端可能写入时清理。
3. D 确认 Inbox 可写，C 确认返回数据与控制区可写。公共入口汇合全部 rank 的确认后才能发本轮首条远端数据或通知。握手实现由公共入口协调。早于 `RouteReady` 到达的结果必须保留。
4. 本地 `CEnd` 不能授权下一轮覆盖。正常退出后仍须由公共入口完成跨 rank 退休确认。

### 6.5 结束、首错与异常交接

**正常退出**　`DEnd` 到达后，每槽预期完成次数为 `s<nblocks ? 1+floor((nblocks-1-s)/B) : 0`。对使用过的槽，最终 `Free[s]` 必须等于该次数，未使用的槽保持初值 0。唯一发布者核对全部槽已归还、总数等于 `nblocks`、所有 NotifyDone 和 ReduceDone 已到、本地收齐 R 个 RankReady、`T[r]` 行 Y 已写完、C 自身数据与通知队列均已排空。报告某一资源已释放前，该核先结束对它的最后一次访问，此后不再读取已交还的区域。最后复查停止状态，满足全部条件才发布 `CEnd`。

**超时判定**　S0 负责最终汇合超时。其余 Send 核在 NotifyDone 和所属槽位的最终 Free 均完成后、Reduce 核在 ReduceDone 后，只等待本轮 CEnd 或停止信号。此时若到达超时边界，先复查 CEnd，未观察到完成则继续有界等待，不再写入私有超时错误。尚有本核任务的 AIV 仍负责上报超时。

**异常退出**　等待点使用与 `poll_any_stop(run)` 同语义的 `StopSignals::full()` 检查本轮 `local_stop`、各池 Abort 和 PeerAbort。检测到参数或路由非法、容量不足、代次错误、传输失败或超时时，发现核立即停止新提交并上报首错候选。建议每核独写私有错误记录，S0 持续轮询，唯一调用 `publish_pool_error(run, PoolId::kC, …)`，按 MM-005 保留首错，先写 `Error[4]` 再发 `Abort[4]=epoch`。停止状态下继续推进控制通知与在途访问的排空或安全取消，禁止补发成功的 Ready、Free、CEnd。无法证明排空时由 Host 隔离 workspace，本轮 Y 作废。

| 异常出现时段 | 跨卡处理责任 |
|---|---|
| `DEnd` 前 | D 使用自己的控制通道转发本地异常 |
| `DEnd` 后至本地 `CEnd` 前 | C 在看到 DEnd 时立即重查异常，接管各池本地异常广播。独立控制通道必须覆盖含空卡在内的所有对端，数据队列满时也要能推进 |
| 本地 `CEnd` 后至全局退休 | 建议公共入口继续检查并通知仍在等待的 rank。该阶段的首次报错传播方式待③联合确认，不能依赖已经退出的 C |

## 7. 边界场景与正确性保证

### 7.1 空专家与零 token

| 条件 | 必须继续的工作 |
|---|---|
| 某专家 0 行 | D 不为此专家生成空块。C 只按实际 Plan 和 `nblocks` 计数 |
| `T[r]=0` | 本卡仍可能替其他卡计算。继续回传、发布和接收通知、归还行块及检查停止状态 |
| `nblocks=0` | 本卡不等任何 Plan。核清本轮后发布零数据通知，仍可能收到其他卡的返回行并产生 Y |
| 两者同时为 0 | 参与跨轮握手、整卡通知和异常处理，正常核对后退出 |
| `R=1` | 本地发布唯一 Ready，不申请远端数据 QP。仍执行相同的可见性和释放检查 |

### 7.2 非均匀路由

分工按块内有效行数和本地 token 数决定，避免按专家静态分核。不同源 rank 可出现在同一块内。遇到热点目标时，各 Send 核继续使用自己的队列，允许先回收已完成的其他槽。最慢的发送卡会影响所有接收卡的首次归约时间。稀疏路由不改变全员通知规则。

### 7.3 尾块与尾片

`valid` 在 1 到 M 之间，最后不足 M 行时只访问有效行。`valid<Nsend` 的空分段不发数据但必须确认元数据访问结束。按 `q` 处理最后一个 H 分片，禁止把其余 UB 内容计入输出。无效路由和 `Tmax` 尾区可在测试中填充特殊字节以检测误读。

### 7.4 单槽复用示例

取 `B=1`，同一 token 的两个专家各占一个块，第二块要复用第一块的槽。

| 步骤 | 本槽发生的事件 | 必须成立的条件 |
|---|---|---|
| 1 | D 发布 `PlanReady[0]=1`，G 完成第一块 | C 可准备并提交第一行，不等第二块 |
| 2 | 尾批不足，Send 主动提交并推进完成 | 直发源仍在读时不得 Free。暂存路径保留独立副本 |
| 3 | 同代 GDone 和所有 SendDone 到达，C 发布 `Free[0]=1` | 即使还没有 DEnd 或 RankReady，D 也能立即覆盖槽 |
| 4 | D 发布 `PlanReady[0]=2` 并在派发完成后发布 DEnd | 第一块的延迟完成只能引用独立进度记录。第二块允许在 DEnd 之后完成 |
| 5 | 第二块释放，全卡汇合并分工发布通知 | 两行占用独立 Return 位置。收齐通知后归约一次，最终 `Free[0]=2` |

### 7.5 并发与活性检查

- **无重复写入**　D 分配唯一返回位置，Send 分段互斥，每个目标只有一个通知核，每个 token 只有一个归约核，每个槽每代只有一个 Free 发布者。
- **无跨代误用**　每槽记录下一预期代次，尚未发布的旧值继续等，出现跳代或描述符不匹配则报错。核操作完成后，即使重复读到旧 Plan 也不能再次提交。
- **消除循环等待**　已发布的数据批次可独立完成，Free 不等待整轮结束，发布己方通知不等待对端，队列满时仍可轮询 CQ 和控制通道。单核执行不能在发送未结束时阻塞等待本地 Ready。
- **外部进展条件**　上游须兑现已发布 Plan 的数据生产承诺，通信后端须能返回成功或可识别的失败。若超时，记录具体槽、代次或队列并按 6.5 退出，不能跳过缺失数据。

### 7.6 F1、S6、B4 可选候选

三个 C 内部开关默认关闭，可独立或组合构建，不改变公共结构或信号语义。
基线保持 R3=1、M2=0、WQE32。测试入口见
[多机说明](../../../tests/megamoe_pooled/COMBINE_DISTRIBUTED.md#f1s6b4-单项和组合对照)。

- **F1**：S0 完成本核 NotifyDone 并取得 DEnd 后，在等待 ReduceDone 期间
  同时推进本核 RankReady 命中集合、NotifyDone/ReduceDone 位图，以及最终
  BlockFree 前缀。DEnd 固定 nblocks；每次最多确认四个 Free 槽，只缓存精确
  等于本轮最终目标代次的结果。正常发布 CEnd 前仍实时检查 Stop 和队列排空。
- **S6**：S0 每次调度仍扫描私有错误，每组先读四个 epoch，再按 worker 编号
  选择第一个本轮记录。尾组逐项检查。命中后通过原 error() acquire 屏障读取
  完整记录；不缓存无错误状态，不改变异常交接和首错发布规则。
- **B4**：专用 Send 核在发送当前块前，尝试预取下一逻辑块的本核 RowDesc
  分段。只在取得同代 PlanReady 并验证 BlockDesc 后发起元数据 DMA；GDone
  仍是载荷发送门槛。已取得的下一块描述可供实际 probe 复用，自己的 SendDone
  发布前对应槽不可复用。双缓冲按逻辑块和行范围匹配，背压恢复复用已缓存后缀；
  乱序块未命中时正常搬入，B=1 不跨代预取。Abort/退出等待未完成元数据 DMA。
  元数据缓冲按最大分段计算并向 32 B 对齐。8 Send 核时两份各 320 B，均放在
  既有 scratch 内，不改变载荷和 peer 缓存地址。较大分段的第二份缓冲放在
  Send 载荷双缓冲之后、可选第三级之前；空间不足时保留同步元数据路径。
  单个 Send 核支持 128 行的完整分段，Reduce UB 布局始终不变。

## 8. 性能分析与优化方向

以下均为容量、请求数或逻辑字节数的**理论计算**，没有 A5 实测耗时。示例取 `R=64, T=Tmax=256, H=5120, I=2304, P=6, F=1`，8 Send、8 Reduce。假设所有路由有效且每卡代算行数均衡。

### 8.1 GM 访存量

每行 BF16 为 10 KiB。每卡 routed 结果 1536 行，shared 结果 256 行。按每行一次 Z 读、一次 Return 或 Shared 写和一次 Reduce 读计算。

| 项目 | 每卡逻辑字节数 | 范围 |
|---|---:|---|
| Return 单活动区 | 15 MiB | `2*P*Tmax*H`，不含控制区 |
| Shared | 2.5 MiB | `2*Tmax*H` |
| Z 读、结果落地、Reduce 读 | 合计 52.5 MiB | 每个阶段各 17.5 MiB，不含权重、元数据、控制轮询和输出 |
| Y 写回 | BF16 2.5 MiB，FP32 5 MiB | 每 token 写一次 |
| 注册暂存额外流量 | 每个满块 2.5 MiB | 额外一次暂存写和一次暂存读，`2*128*10 KiB` |

Z 直发的价值取决于减少的复制与增加的源区占用时间。对比两条路径时同时记录 D 等待 Free 的时间。Return 在全员通知前可能已被逐出 L2，不能把上述逻辑流量直接当作 HBM 读写量。

### 8.2 UB 占用

按 5.4 的 A2 布局，`F>0` 且 FP32 输出并启用 RMSNorm 时，固定区为 60.25 KiB。输入两块共 `4*(P+1)*Q` 字节。

| P | Q | 每 token 片数 | 每核数据区 | 结论 |
|---:|---:|---:|---:|---|
| 6 | 5120 | 1 | 200.25 KiB | 余 55.75 KiB 用于元数据、对齐等 |
| 32 | 5120 | 1 | 720.25 KiB | 超过 UB 容量 |
| 32 | 1024 | 5 | 192.25 KiB | 可选分片示例，实际 Q 由可用 U 决定 |

按每行每片独立 DMA 计算，P=6 时整行需 7 次输入搬运，改为 Q=1024 时需 35 次。逻辑输入字节数相同。片宽影响指令数、流水等待及剩余 UB，不能据此推断时延比例。

### 8.3 网络请求与等待

满块 128 条 routed 行各发一个整行数据请求。实际网络请求数要扣除本地和纯 MTE 路径。每卡发布 63 次远端 Ready 和 1 次本地 Ready，接收区占 `64*128 B=8 KiB`。8 个 Send 核各负责 8 个目标，其中一个核负责自环。稀疏场景下通知次数可能多于远端数据行数。

在上述稠密样例中，每卡的逻辑通知从 1536 次减至 64 次。全员等待可能推迟首次归约。记录首行到达、最慢发送卡完成、收齐 Ready、首个 Y 写回和最终排空的时间，区分队列等待、卡间负载差异和本地归约耗时。

### 8.4 待实测参数

| 变量 | 比较方式 | 重点观察 |
|---|---|---|
| C 池大小与分工 | 先固定 8+8，再比较不同总核数及同总数下不同配比 | 各核有效行数、发送结束时间、Reduce 空等和末核退出时间 |
| 数据发送 | 同一路由比较 Z 直发与注册暂存，改变批量和队列在途上限 | 源读结束、Free 延迟、尾批等待及 CQ 回收 |
| 输入片宽 | 同 Shape 比较自动 Q 与若干合法对齐片宽 | 搬运次数、Vector 等输入和 MTE3 等待 |
| L2 使用 | 固定数据与轮换数据分别测，对比 Z 单读、Return 读写和 RMS 权重复用 | 命中率、实际内存带宽和总耗时 |

## 9. 独立验证与联调要求

以下为验收计划。功能、接口、性能分别记录证据。本章不声明已通过设备验证。

### 9.1 启动与调用

1. Host 填写 `ShapeConfig`、`PoolMap`、`PoolPrivateSizes`。用公共 `compute_workspace_layout` 取得 `WorkspacePlan`，检查 `ok`、基址、对齐和容量，填入 `RunConfig`。传入有效的输出指针及可选 RMS 参数。
2. 准备 `comm_channels_ptr` 和 `num_comm_channels`，调用公共 `validate_run_config`。另核对 C 配置实际需要的每核数据队列、所有目标的通知地址、源注册范围、返回区容量和 UB 片宽。现有入口的通用边界校验不能代替这些检查。
3. 按 6.4 完成握手。公共入口通过 `dispatch_pooled_kernel` 将分配给 C 的 AIV 交给 `run_combine_pool`。联调时可由 Mock 提供其他池的 GM 载荷和信号，布局和发布顺序与真实上游一致。
4. 成功时核对 CEnd、每槽最终 Free 值、Y 和保护区。失败时保留 Error、停止传播路径及在途状态。仅在全局退休后复用 workspace。

**I1 独立入口**　普通和 trace 快照入口用单次 MTE2 把 `sizeof(RunConfig)` 字节从 GM 读入 UB 中两个队列之后的临时区，按 64 位字复制到核内结构。只对齐 UB 行距，GM 读取长度等于实际结构大小。用事件 7 完成 MTE2→S 和 S→MTE2 交接，建 IO 前结束临时区访问。仅影响独立测试入口，公共入口仍接收核内常量引用。

**D6 轻量诊断**　独立构建 `COMBINE_TRACE=light`，每 AIV 输出一个 128 B 记录，只在阶段边界打点并记录行数和 token 数。保留普通版和完整 D5 诊断入口。日常先跑普通版，按需跑轻量版。

**D5 诊断与对齐**　独立测试默认在每个正式轮次前校准并放行，`once` 可切换为只对齐首轮。 trace 在既有校验会合汇总逐轮入口偏差，配合初始化分段、CQ 轮询和逐源 RankReady 命中时间定位慢轮。普通版计时只取 Combine kernel。配置与输出字段见[多机测试说明](../../../tests/megamoe_pooled/COMBINE_DISTRIBUTED.md)。

### 9.2 最小输入与参考结果

采用[总设计共同样例](README.md#L249-L259)，`R=1, E=1, T=Tmax=1, P=1, F=0, B=1, H=5120, I=2304, epoch=7`。独立 C 验证可直接注入 GMM2 的最终 Z。

| 提供方 | 写入及发布 | 预期 |
|---|---|---|
| Mock D | `Block[0]=(7,0,0,0,0,1)`，`Row[0,0]=(0,0,0,0,0.5)`，`PlanReady[0]=1` | 仅有一条本地 route，`return_id=0` |
| Mock D | `Expect[0]=1`，`ReturnMap[0,0]=0`，发布 `RouteReady=7`。写定 `nblocks=1`，满足 D 排空条件后发布 `DEnd=7` | 允许 DEnd 早于最后一片 Z |
| Mock G | 按位置写 10 个 N512 片并逐片发布 `ZReady[0,j]=1`，完成后发 `GDone[0]=1` | 全零 Z 对应全零 Y。另测只含 `Z[0,0,0]=0.375` 的结果，关闭 RMSNorm |
| C | 写 Return、自环通知和 Y，按条件释放与退出 | `Free[0]=1`，`RankReady[0]=7`，`CEnd=7`。非零用例中 `Y[0,0]=0.375`，其余为 0，不能再乘 0.5 |

### 9.3 功能与协议验收矩阵

| 场景 | 输入或故障注入 | 验收条件 |
|---|---|---|
| 路由映射 | 默认及紧凑编号 `[7,NONE,0]`（容量至少 8）、重复专家、零权重、`P=1/6/32`、`F=0/1/2`、纯 shared、全无效 | 仅使用有效行，按 p 升序累加。Return 逐行按字节比对，尾区保护值不变 |
| 分工与复用 | `Nsend=1/3/8`，`valid=1/3/13/127/128`，129 行拆块，`B=1/3`，延迟含空分段在内的最后一个 SendDone | 不漏发或重复发。Free 到达前禁止覆盖，之后立即覆盖旧槽仍正确 |
| 源和目标完成 | 暂存复制后延迟发网并复用原槽。直发扣住源读。让最后 1 KiB 先到、中间片延迟 | 直发不早 Free。暂存副本不被提前覆盖。到达不完整时不发 Ready、不写 Y |
| 多核通知 | `(R,Nsend)=(64,8),(8,3),(3,8),(1,1)`，扣住最后一个 DataDone、零数据卡 Ready 或 NotifyDone | 分别阻止提前发通知、提前归约或提前 CEnd。每个目标由唯一核通知一次 |
| 通信 | 同 QP 交替写多个 peer 并回绕，多个 QP 写同一 peer 的不同位置，延迟一条 QP 或 MTE 写 | 各队列独立完成，所有路径均可读后才通知。跨池 SQ 或 CQ 冲突以及注册区少 1 B 均拒绝 |
| 分片与精度 | 对同一输入比较整行与强制分片，含不等宽尾片、奇偶片数、单次与连续输出，延迟 MTE3 | 输入与输出均不早复用。覆盖 BF16/FP32、RMS 开关、舍入反例及 TopK 顺序反例 |
| 空卡与跨轮 | 不同卡的 T 不同，空卡代算、空专家、`nblocks=0`。轮次 7、9、再用 7，缩小 T/P 后放入旧控制值 | 旧轮未退休时禁止覆盖，延迟任一卡初始化时不提前发。旧 epoch 不得误触发 |
| 异常 | DEnd 交接时出错、数据队列满时注入 CQ 错误、等待 Free 时对端中止、CEnd 后迟到 PeerAbort | 空 rank 也能退出或由 Host 隔离。首错可定位，无伪造成功标记，不把局部成功当作全局成功 |

数值参考按 5.6、5.7 独立构造。沿用 [check_output](../../../tests/test_mega_moe.py#L28-L42)，全局 diff 和最大逐 token diff 均小于 `5e-6`。FP32 同精度 RMS 另验 `rtol=1e-5, atol=1e-6`。字节传输、映射、代次和发布次数单独判定。

### 9.4 联调顺序与性能记录

按[总设计第 6 章](README.md#L151-L169)安排合入，各阶段回归用例保留在 `tests/megamoe_pooled/`。先用公共头和 Mock 独立验证 C。单卡五池阶段先配大 B，再用 B=1 压测复用与停止。跨卡先联调 D+C 与模拟计算，再接入实际 W、G、S，覆盖 EP8 和 EP64。

性能测试计划每组预热 20 次，正式计时 100 次。先单卡再跨卡，固定 H/I 后分别扫描 `T=1/128/256/1024`、`P=6/32`、`B=1/4/16` 及 C 核数。热数据重复同一地址，冷数据轮换超过有效 L2 容量的工作集并通过计数器核实。未确认命中率时只记录“固定地址”或“轮换地址”。

报告须注明设备型号、卡数与拓扑、CANN 和编译器版本、提交、Shape、路由分布、输出类型、RMS 开关、AIV 分配、QP 配置、片宽、批量、预热与正式次数。分别报告独立 kernel、首片可读至末行写回、开始发送至通知排空、D 等 Free 的平均值与 P95。跨卡还记录最慢 rank 和计时对齐方式。重叠区间不得相加。无法实测的项目标记“未测”。
