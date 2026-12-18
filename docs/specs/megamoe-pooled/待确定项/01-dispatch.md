# ① Dispatch 模块评审结果与公共待确定项

对应基线：`docs/specs/megamoe-pooled/README.md`、`01-dispatch.md`（v1，提交 `b461f58`），并已核对 `codex/megamoe-pooled-dev` 最新合入的 [④ SwiGLU 评审](04-swiglu.md)（`07b7940`）与 [方案细化待定文档](../方案细化待定文档.md)（`0932306`，`MM-001`~`MM-008`）。
评审方：① Dispatch（D 池，AIV）

**解耦与分类原则**：
- 以下内部事项全部在 Dispatch 模块内部闭环，不泄漏给上下游、不请求修改公共接口（已单列于本模块分支 `codex/megamoe-pooled-dispatch` 的 `01-dispatch-internal-open-items.md`）：池大小 `N_D` 动态适配与非阻塞协同防死锁（`N_D=1/B=1`）、`topk_idx` 完整 64 位读取校验、跨卡 8 B 紧凑元数据编解码、跨机 Fast-WQE 批次窗口、机内传输后端选型（独立 FullMesh QP / MTE Direct Pull / MTE Push）、L2 Cache 内部读写模式、UB 三级流水与 `K_rows` 调优、私有 Inbox 容量策略。
- 本文**仅收录影响模块间交互**（公共 GM 布局、信号同步边界、跨 rank 终止/可写握手、通信资源表冲突校验及上下游接口语义）的评审结论，包含对既有 `MM-001`~`MM-008` 的对齐/分歧反馈，以及建议新增的公共待确定项。在联合评审定稿前，Dispatch 仍严格按 v1 公共接口推进独立实现。

---

## 一、与既有公共待定项（`MM-001`~`MM-008`）的对齐与分歧

| 既有编号 | 涉及方 | Dispatch 核对结论 | 需评审对齐的分歧 / 补充点 |
|---|---|---|---|
| **MM-001** 信号步长 | 五池，③维护 | **信号 128 B 隔离：同意**<br>**描述符保持 24 B 原布局：存在分歧** | **分歧点**：`MM-001` 初版推荐“独立信号占 128 B，描述符和数据数组保持原布局”。但 `Block[B]` 每条 24 B 紧排，D 池多核并发写相邻槽位 `Block[s]` 与 `Block[s+1]` 时会落入同一 64 B DCache Line / 128 B L2 Sector，无法使用 32 B 粒度 MTE3，也存在并发写冲突风险。详见下方 **二.1**。 |
| **MM-002** 跨引擎可见性 | 五池，③维护 | **同意统一原语，需补齐 D 池交接表** | `MM-002` 当前交接表仅列出 `G1→S`、`S→G2`、`W→G`、`G2→C`，建议补入 D 池的 `PlanReady`、`XReady`、`RouteReady`、`DEnd` 四条发布条件。详见下方 **二.2**。 |
| **MM-004** 中间数据缓存 | 五池 | **同意完全解耦** | 赞同缓存模式不进入跨池接口或 Ready 条件；D 池对 `X1/SF1` 与私有 Inbox 的缓存策略留在模块内部配置，不依赖其他池配合。 |
| **MM-005** 错误记录 | 五池，③维护 | **同意** | 接受 `D=0`、`Error[5]` / `Abort[5]` 128 B 分槽布局及 1~5 错误码、0~4 对象类别定义；D 池在本地唯一发布者写 `Error[0]` 后发布 `Abort[0]=epoch`。 |
| **MM-006** 终止与排空 | 五池，①⑤负责通信 | **同意职责分工，需锁定跨 rank 控制区布局** | `MM-006` 已明确由 ① 通过预留通信控制区向其他 rank 广播带 `epoch` 的终止通知。需 ①③⑤ 共同锁定跨 rank `PeerAbort[R]` 槽位布局，以及连续 epoch 间的 `PeerRetired[R]` / 双缓冲可写握手边界。详见下方 **二.3**。 |
| **MM-007** 行块生命周期 | ①③④⑤ | **同意，且与 ④ 已就 `Row` 20 B 达成一致** | ④ 已确认 `Row[s,m]` 20 B 连续读与 `shared` 跳过 `Row` 均在 S 内闭环；D 池承诺按整块连续写出 `Row[s, 0..valid-1]` 并为 C 保留 shared 行记录。只需与 ⑤ Combine 最终确认 `Row` 20 B 读取方式即可。 |

---

## 二、跨模块公共待确定项（分歧补充与新增提案）

### 1. [分歧对齐 · 对应 MM-001] `Block[B]` 描述符按 128 B 隔离还是保持 24 B 紧排（涉及 ③ GMM / 公共布局、① Dispatch、④ SwiGLU、⑤ Combine）

- **现状与风险**：
  - `MM-001` 已推荐所有独立跨池信号按 128 B 隔离，但提出“描述符保持原布局”（即 `Block[B]` 仍按 24 B 紧排）。
  - 在 D 池中，不同 AIV 会并发组装并写入相邻槽位 `Block[s]` 与 `Block[s+1]`，同时 G/S/C 在并发读取其他活跃槽位。`Block[0..5]` 共用同一 128 B L2 Sector、`Block[0..2]` 共用同一 64 B DCache Line：
    1. 24 B 紧排使 D 池无法用 MTE3 写 `Block[s]`（32 B 写粒度会覆写相邻槽）；
    2. 若任意读写方对同 cache line 使用缓存写回或驱逐语义，会造成相邻槽位元数据损坏。
- **建议方案（二选一，需 ③ 牵头与 ①④⑤ 确认）**：
  - **方案 A（推荐，最解耦）**：将 `Block[s]` 物理步长与独立信号一致改为 **128 B**（前 24 B 存原字段，后 104 B 保留）。`B=64` 仅占 8 KiB GM，各槽位完全物理隔离，允许 D 池任意核并发独立写不同槽位，也不再依赖隐式标量写约束。（`Req[u]` 同理可按 128 B 对齐。）
  - **方案 B（保底兼容，若坚持 24 B 紧排）**：在 `MM-001`/`MM-002` 中显式锁定 `Block[B]` 仅允许 D 池使用 4 B `asc_store_dev` 逐字段写入（共 6 次 4 B 直写，禁止 MTE3 与缓存写），并禁止所有读方对 `Block[B]` 使用破坏性 L2 缓存加载模式。

---

### 2. [补充锁定 · 对应 MM-002] 补齐 D 池四条跨模块发布交接（涉及 ① Dispatch → ③ GMM / ④ SwiGLU / ⑤ Combine）

建议在 `MM-002` 交接表中补入以下四行，均复用 ③ 提供的统一 `release / acquire` 设备原语（相关引擎完成汇合至 `PIPE_S` → `DSB_DDR` → `asc_store_dev`；读方 `asc_load_dev` 命中预期值 → `DSB_DDR` → 读载荷）：

| 交接 | 发布前必须完成 | 观察同代信号后允许 |
|---|---|---|
| `D → C`，`RouteReady=epoch` | 本 rank `[0, T[r])` 全部 `Expect` 与 `ReturnMap` 写入完成（`T[r]=0` 直接发布） | C 判定本 rank token 归约条件并查返回映射 |
| `D → G/S/C`，`PlanReady[s]=g` | 已观察 `Free[s]==g-1`，`Block[s]` 与 `Row[s, 0..valid-1]` 全部写入完成 | G 发 W1 请求，S 读 `Block` 与 routed `Row.alpha`，C 读回传元数据 |
| `D → G`，`XReady[s]=g` | 同代 `PlanReady[s]=g` 已发，`X1[s, 0..valid-1, :]` 与 `SF1[s, 0..valid-1, :]` 全部写入完成 | G1 读本块激活与 scale，D 此后不再修改该槽 |
| `D → G/S/C`，`DEnd=epoch` | `RouteReady`、全部 `PlanReady` 与 `XReady` 已发，`nblocks` 与已启用统计区写定，D 全部发出输入传输已排空 | G/S/C 按 `nblocks` 核对总块数并退出 |

---

### 3. [细化锁定 · 对应 MM-006] 跨 Rank `PeerAbort` 槽位与连续 Epoch 接收区可写握手（涉及 ① Dispatch、③ GMM、⑤ Combine）

- **现状与风险**：
  - `MM-006` 已明确由 ① 通过预留通信控制区向其他 rank 传播带 `epoch` 的终止通知，但具体控制区字段与清零边界尚未定稿。
  - 连续调用（`epoch` 与 `epoch+1`）之间在低延迟场景不宜依赖 Host 全局屏障。若入口在未确认对端退出的前提下清零跨 rank 接收区或控制字，会与快跑 rank 的下一轮远端写发生竞争。
- **建议锁定**：
  1. **入口清零边界解耦**：入口只清零本 rank 私有池间信号（`PlanReady`、`XReady`、`GUReady`、`ActReady`、`ZReady`、`GDone`、`Free`、`ReqReady`、`WReady`、`WDone`、`WFree`、`Error[5]`、`Abort[5]` 及本地全局结束信号）；跨 rank 通信接收区（D 的 Inbox、C 的 Return）不由入口无保护清零，改为**双缓冲（`epoch & 1`）+ 对端已退休代次 `PeerRetired[rank]` 握手**（发送前确认对端 `retired_epoch >= epoch - 1`）。
  2. **独立 `PeerAbort[R]` 控制区**：在公共通信表的对称控制区中为每个源 rank 预留 1 个 128 B 对齐的 `PeerAbort[src_rank]`（`uint32`，写入 `epoch`），独立于数据槽与块槽 `B`。本 rank 任一池触发 `Abort[pool]=epoch` 时，由 D 池经通信控制通道写入各对端 `PeerAbort[r]=epoch`，并由本 rank 汇总检测，避免数据槽耗尽时无法传递终止消息。

---

### 4. [新增提案 · 建议编号 MM-009] D 池与 C 池独立 QP（跨机网络 QP 与机内 FullMesh QP）的通信表结构与冲突校验（涉及 ① Dispatch、⑤ Combine、③ 入口）

- **现状与风险**：
  - `README.md §5.4` 禁止 D 与 C 共享同一物理 SQ/CQ，要求启动前校验冲突。
  - 现有耦合实现中 D 与 C 在同一 AIV1 上串行共用 32 条网络 QP。池化后 D 与 C 在不同 AIV 上并发执行，必须彻底解耦物理队列归属。同时机内 FullMesh 队列应由各模块按需独立建立，不应受固定条数上限约束。
- **建议锁定（彻底解耦 D 与 C 的通信资源）**：
  1. **独立建链、各自独占**：Dispatch 与 Combine 各自独立建立并管理自己的跨机网络 QP 与机内 FullMesh QP（不限制 FullMesh 的队列条数），Dispatch 直接使用自身独占 QP，不与 Combine 共享任何 SQ/CQ，也不复用 Combine 的完成进度。
  2. **通信表分区描述**：公共通信表将输入方向（归 D）与返回方向（归 C）分表或按 `owner_pool` 字段严格隔离，每条记录提供 `peer`、`backend`、`physical_sq_id`、`physical_cq_id`、`channel_handle`、`remote_reg_base`、`remote_reg_bytes` 与双缓冲基址。
  3. **入口硬校验**：启动前入口遍历 `owner_pool == D` 与 `owner_pool == C` 的全部队列句柄，校验两集合的物理 `(sq_id, cq_id)` 交集为空且全部远端偏移不越界；冲突则直接报错拒绝启动。

---

### 5. [新增提案 · 建议编号 MM-010] `Run` 与公共区域表补充可选统计张量（涉及 ① Dispatch、③ 公共定义）

- **现状与风险**：
  - `01-dispatch.md` 明确要求支持“累计统计（保留原累计值）”及“按源统计 `expert_recv_count[src, e_local]`”，现有端到端测试 `tests/test_mega_moe.py` 也校验这两个输出，但 `README.md §4` 尚未将其写入 `Run` 参数与公共区域表。
- **建议锁定**：
  - 在 `Run` 与区域表中新增两个**可选** GM 指针（空指针表示关闭，不影响不需要统计的独立调用与联调）：
    - `expert_recv_stats`：`uint32_t[R, L]`，首地址 128 B 对齐，写本轮各源 rank 发给各本地 routed 专家的有效行数（含 0）；
    - `cumulative_local_expert_recv_stats`：`int32_t[L]`，首地址 128 B 对齐，对每个本地 routed 专家累加本轮总有效接收行数一次，保留原累计值。
  - 二者仅统计 routed 有效行（不含 shared），在发布 `DEnd=epoch` 前保证可见。

---

### 6. [新增提案 · 建议编号 MM-011] `Expect`/`ReturnMap` 有效行范围与默认 `return_id` 上限约定（涉及 ① Dispatch、⑤ Combine）

- **现状与风险**：
  - `Expect[Tmax]` 与 `ReturnMap[Tmax, P]` 按 `Tmax` 分配，而实际输入为 `T[r] ≤ Tmax`。文档未显式约定 `[T[r], Tmax)` 尾部是否需要写 `0`/`NONE`。
  - 默认 `return_id = p * Tmax + t`。若 `P × Tmax` 上限未在启动前锁定，跨卡 31 位打包存在溢出风险。
- **建议锁定**：
  1. D 仅写入 `t ∈ [0, T[r])` 的 `Expect[t]` 与 `ReturnMap[t, 0..P-1]`，C 仅读取 `t ∈ [0, T[r])`；`T[r] == 0` 时 D 不写任何条目并直接发布 `RouteReady = epoch`。
  2. Host 启动校验统一锁定 `P × Tmax < 2^31`（覆盖 `P=32` 下 `Tmax ≤ 67,108,863`）。若某通信后端采用非默认紧凑 `return_id`，D 在发送前完成分配并同时写入 `ReturnMap[t, p]` 与远端 `Row.return_id`，C 始终以 `ReturnMap` 与 `Row.return_id` 为准，两者互不推导内部编号算法。

---

### 7. [新增提案 · 建议编号 MM-012] Shared 专家输入零拷贝作为终版可选能力（涉及 ① Dispatch、③ GMM）

- **现状与定量分析**：
  - v1 要求 D 为 `F>0` 的 shared 行块将只读本地 `X/X_SF` 复制进 `X1/SF1`。在 `T=1024, H=5120` 下产生 5.16 MiB 读 + 5.16 MiB 写（约 10.3 MiB 额外 GM 访存），而基线中 Shared GMM1 直接读只读 `input.acts`。
- **分阶段解耦建议（对齐 `方案细化待定文档.md` 的初版/终版节奏）**：
  - **初版推荐（优先保证解耦与快速打通）**：严格保持 v1，D 照常将 shared 输入写入 `X1/SF1`，使 ③ GMM 的 routed 与 shared 加载路径完全一致、无额外分支。
  - **终版可选优化**：在 `Run` 预留 1 位可选能力开关 `shared_zero_copy_input`（默认关闭）。若端到端实测 shared 拷贝成为瓶颈，经 ①③ 联合确认开启后：`Block[s].kind == 1` 时 G 按 `Block[s].first` 直接读只读 `X/X_SF`，D 跳过 `X1/SF1` 搬运并直接顺序发布 `PlanReady[s]=g` 与 `XReady[s]=g`（信号状态机不变）。

---

## 三、Dispatch 对外同步边界与解耦承诺

为保证五模块独立开发与低耦合接入，Dispatch 明确对外仅暴露以下 GM 交接，不假设任何其他池的核数、核号、调度顺序或 L2 缓存策略：

| 交互边界 | 读/写对象 | 边界承诺 |
|---|---|---|
| **外部 → D** | 读 `X`、`X_SF`、`topk_idx`（64 位）、`topk_weights`、`Run`、通信表 | 只读前 `T[r]` 行；`topk_idx == -1` 跳过且不读权重；保留 `X`/`X_SF` 原始位模式 |
| **D → G** | 写 `Block[s]`、`X1[s]`、`SF1[s]`、`nblocks`；发 `PlanReady[s]`、`XReady[s]`、`DEnd` | `PlanReady` 先于或同批于 `XReady`；`XReady` 后不再修改该槽 |
| **D → S** | 写 `Block[s]`、`Row[s, 0..valid-1]`、`nblocks`；发 `PlanReady[s]`、`DEnd` | 按整块连续写 `Row`（20 B AoS）；`shared` 行写 `alpha=1.0` 供需要方一致解析 |
| **D ↔ C** | D 写 `Expect`、`ReturnMap`、`Block`、`Row`，发 `RouteReady`/`PlanReady`/`DEnd`；C 发 `Free[s]` | D、C 物理 SQ/CQ 严格隔离；D 看到 `Free[s]==g-1` 后才复用槽 `s`；D 发送路径绝不等待本地 `Free[s]` 或 `Y` |
| **异常通道** | D 写 `Error[0]`、`Abort[0]` 与跨 rank `PeerAbort[r]`；轮询本 rank 停止状态与对端 `PeerAbort` | 遇非法路由/越界/队列冲突/超时即停发新块、保留首错并排空在途访问 |

---

## 四、需与上下游共同评审签字项

| 序号 | 评审议题 | 涉及上下游与负责人 | 当前状态 |
|---|---|---|---|
| 1 | `Block[B]` 改 128 B 隔离（方案 A）还是保持 24 B + 强制 4 B `asc_store_dev`（方案 B）（**与 `MM-001` 存在分歧**） | ③ GMM（`SilentEmotion`）、④ SwiGLU（`DHP`）、⑤ Combine | 待评审对齐 |
| 2 | `MM-002` 补齐 D 池四条交接表并由 ③ 提供统一 release/acquire 公共原语 | ③ GMM（`SilentEmotion`）、④ SwiGLU（`DHP`）、⑤ Combine | 待确认 |
| 3 | `MM-006` 跨 rank `PeerAbort[R]` 槽位、双缓冲 `PeerRetired[R]` 握手及入口清零范围 | ③ GMM（`SilentEmotion`）、⑤ Combine | 待确认 |
| 4 | D/C 独立跨机 QP 与独立机内 FullMesh QP 的通信表字段及冲突校验（建议 `MM-009`） | ⑤ Combine、③ GMM（`SilentEmotion`） | 待确认 |
| 5 | `Run` 补充可选统计区（`MM-010`）、`Expect/ReturnMap` `[0, T[r])` 范围与 `P×Tmax < 2^31`（`MM-011`）、Shared 零拷贝终版开关（`MM-012`） | ③ GMM（`SilentEmotion`）、⑤ Combine | 待确认 |
| 6 | ⑤ Combine 确认 `Row[s,m]` 20 B 整块连续读取方式（④ SwiGLU 已确认） | ⑤ Combine | 待确认 |
