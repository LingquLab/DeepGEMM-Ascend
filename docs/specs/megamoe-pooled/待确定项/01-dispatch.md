# ① Dispatch 模块评审结果与公共待确定项

对应基线：`docs/specs/megamoe-pooled/README.md`、`01-dispatch.md`（v1，提交 `b461f58`），并已核对 `codex/megamoe-pooled-dev` 最新合入的全部其他模块评审与汇总文档（截至 `ab7733f`）：
- [方案细化待定文档](../方案细化待定文档.md)（`0932306`，`MM-001`~`MM-008`）
- [② Weights 评审](02-weights.md)（`2a1a7f1`，`W-C1`~`W-C4`）
- [③ GMM 评审](03-gmm.md)（`d0dd227`，`G-C1`~`G-C3`）
- [④ SwiGLU 评审](04-swiglu.md)（`07b7940`）
- [⑤ Combine 评审](05-combine.md)（`4882062` / PR #7 `ab7733f`）

评审方：① Dispatch（D 池，AIV）

**解耦与分类原则**：
- 以下内部事项全部在 Dispatch 模块内部闭环，不泄漏给上下游、不请求修改公共接口（单列于本模块分支 `codex/megamoe-pooled-dispatch` 的 `01-dispatch-internal-open-items.md`）：池大小 `N_D` 动态适配与非阻塞协同防死锁（`N_D=1/B=1`）、`topk_idx` 完整 64 位读取校验、跨卡 8 B 紧凑元数据编解码、跨机 Fast-WQE 批次窗口、机内传输后端选型（独立 FullMesh QP / MTE Direct Pull / MTE Push）、L2 Cache 内部读写模式、UB 三级流水与 `K_rows` 调优、私有 Inbox 容量策略。
- 本文**仅收录影响模块间交互**的评审结论。针对 ⑤ Combine（`4882062`）提出的反例与细化建议、③ GMM（`d0dd227`）的公共头与活性补充、以及 ② Weights（`2a1a7f1`）的 `W-C2` 分歧，本文已同步修订对齐；`MM-xxx` 编号由公共评审统一分配，下文沿用前版拟议编号便于追踪。在联合评审定稿前，Dispatch 仍严格按 v1 公共接口推进独立实现。

---

## 一、五池跨模块核对总表（对齐状态与剩余分歧）

| 既有编号 / 来源 | 涉及方 | 五池当前核对状态 | ① Dispatch 最新表态与对齐说明 |
|---|---|---|---|
| **MM-001** / **W-C2** 信号与 `Block[B]` 步长 | 五池，③维护 | **唯一核心分歧项**：①③④⑤ 支持 128 B 信号隔离（①③⑤ 同时支持 `Block[B]` 128 B 步长）；**② `W-C2` 首选保留 v1 4 B 紧排** | 同意交由项目负责人统一拍板，由 ③ 在唯一公共头 `common.hpp` 中通过 `kSignalStrideBytes`、`kBlockStrideBytes` 与版本号统一切换；定稿前不单方 padding。详见 **二.1**。 |
| **MM-002** / **W-C2** 跨引擎可见性 | 五池，③维护 | **五池基本一致**（③⑤ 均同意补入 D 池四条交接，③ 补充 AIC `PIPE_MTE2->PIPE_S` 读退役，⑤ 补充网络源读完成退役） | 同意由 ③ 提供统一 `release/acquire` 设备原语，并与 ②③④⑤ 共同在 Ascend A5 实机完成跨引擎探针。详见 **二.2**。 |
| **MM-004** 中间数据缓存 | 五池 | **五池一致** | 缓存模式不进入跨池数据格式或 Ready 条件，由各池内部独立优化。 |
| **MM-005** / **W-C4** 错误记录 | 五池，③维护 | **五池一致** | 接受 `D=0..C=4`、`Error[5]`/`Abort[5]` 128 B 分槽及字段布局，每池单一发布者，池内汇总机制自闭环。 |
| **MM-006** / **⑤ 第 3 节** 跨轮可写与终止排空 | 五池，①③⑤重点 | **已采纳 ⑤ 的全部反例指正** | 撤回前版 `retired_epoch >= epoch-1` 与单纯奇偶选区写法（避免首轮 `epoch=7` 死锁、初始化竞争与隔两轮迟到写）；采纳 ⑤ 建议的初版显式跨 rank 确认可写 + 按实际 `last_used_epoch` 判定退休，并补充 `DEnd` 后 `PeerAbort` 转发归属方案。详见 **二.3**。 |
| **MM-007** / **G-C3** 行块生命周期与 `Row` 20 B | ①③④⑤ | **①③④⑤ 已达成一致** | ①④⑤ 三方确认 **`Row[s,m]` 保持 20 B 紧凑布局**（`Row_base + 2560*s` 写前 `20*valid` 字节，不要求填尾行，含 shared 行记录）。① 承诺满足 ③ `G-C3` 的 `U=1` 活性前提（已发 `PlanReady[s]` 的行块其 `XReady[s]` 不依赖其他行块 `Free`）。 |
| **G-C2** / **W-C1** 唯一公共头与 `PoolMap` | 五池，③维护 | **五池一致** | 支持 ③ 提供单一可编译公共头 `common.hpp`、AIC/AIV 双可配 `PoolMap` 及统一启动校验 `validate_run_config`。 |
| **① 拟 MM-009** / **⑤ 第 1、2 节** 独立 QP 冲突校验与发送源注册 | ①⑤，③入口 | **已采纳 ⑤ 的严化修正** | 采纳 ⑤ 提出的 **SQ 与 CQ 分别判重**（覆盖跨 peer 别名与控制队列，队列数与 AIV 数独立配置），并同步补入本地发送源 `X`/`X_SF` 注册范围及载荷基址偏移约定。详见 **二.4**。 |
| **① 拟 MM-010** `Run` 可选统计区 | ①③ | **①③ 一致，⑤ 无新增依赖** | 由 ③ 在 `Run` 与 `RegionTable` 增设可选 `expert_recv_stats`（`uint32[R,L]`）与 `cumulative_local_expert_recv_stats`（`int32[L]`），空指针关闭。详见 **二.5**。 |
| **① 拟 MM-011** / **⑤ 第 4 节** `Expect/ReturnMap` 与 `T[src]` 校验 | ①⑤，③入口 | **已采纳 ⑤ 的边界澄清** | 明确源端 D 校验 `t < T[r]` 并保证同源同轮 `return_id` 唯一与单次派发；计算端 D 仅以 `Tmax` 校验远端 `row.token`，严禁用本地 `T[r]` 过滤远端行；Host 校验区分新 pooled 路径与旧 24 位路径。详见 **二.6**。 |
| **① 拟 MM-012** Shared 零拷贝终版开关 | ①③ | **①③ 一致，⑤ 无新增依赖** | 初版保持 v1（D 写 `X1/SF1`，G 路径统一零分支）；终版在 `Run` 预留 `shared_zero_copy_input` 可选位（默认关）。详见 **二.7**。 |

---

## 二、跨模块公共待确定项详细说明

### 1. [待联合拍板 · 对应 MM-001 / W-C2] 信号步长（128 B vs 4 B）与 `Block[B]` 步长（128 B vs 24 B）

- **当前分歧**：
  - ① Dispatch、③ GMM、④ SwiGLU、⑤ Combine 均支持初版独立跨池信号采用 **128 B 隔离**，且 ①③⑤ 一致支持将 `Block[B]`（及 `Req[U]`）改为 **128 B 步长**（`B=64` 仅 8 KiB），从物理地址上彻底消除 D 池多核并发写相邻槽位 `Block[s]`/`Block[s+1]` 的 64 B DCache Line / 128 B L2 Sector 冲突；
  - ② Weights（`W-C2`）首选保留 v1 的 **4 B 紧排** 并依赖统一设备原语与 A5 实机探针验证。
- **建议决定方案（二选一，由项目负责人统一拍板，③ 在 `common.hpp` 唯一落地）**：
  - **方案 A（①③④⑤ 推荐，物理最解耦）**：跨池独立信号与 `Block[B]` 均按 **128 B** 步长对齐（同步升级协议版本、区域容量与清零长度）；
  - **方案 B（若采纳 `W-C2` 保持 v1 紧排）**：`Block[B]` 维持 24 B、信号维持 4 B，但在 `MM-001`/`MM-002` 强制约束 D 池仅允许用 6 次 4 B `asc_store_dev` 逐字段写 `Block[s]`（严禁 32 B MTE3 写或缓存写回），所有信号读写强制走统一 `asc_store_dev`/`asc_load_dev` 原语，禁止对同 cache line 使用破坏性 L2 加载。

---

### 2. [已对齐待入总表 · 对应 MM-002] D 池四条跨模块发布交接

③ GMM 与 ⑤ Combine 均已确认补入以下四条交接，复用 ③ 提供的统一 `release / acquire` 原语（相关引擎完成汇合至 `PIPE_S` → `DSB_DDR` → `asc_store_dev`；读方 `asc_load_dev` 命中预期值 → `DSB_DDR` → 读载荷）：

| 交接 | 发布前必须完成 | 观察同代信号后允许 |
|---|---|---|
| `D → C`，`RouteReady=epoch` | 本 rank `[0, T[r])` 全部 `Expect` 与 `ReturnMap` 写入完成（`T[r]=0` 直接发布） | C 判定本 rank token 归约条件并查返回映射 |
| `D → G/S/C`，`PlanReady[s]=g` | 已观察 `Free[s]==g-1`，`Block[s]` 与 `Row[s, 0..valid-1]` 全部写入完成 | G 发 W1 请求，S 读 `Block` 与 routed `Row.alpha`，C 读回传元数据 |
| `D → G`，`XReady[s]=g` | 同代 `PlanReady[s]=g` 已发，`X1[s, 0..valid-1, :]` 与 `SF1[s, 0..valid-1, :]` 全部写入完成 | G1 读本块激活与 scale，D 此后不再修改该槽 |
| `D → G/S/C`，`DEnd=epoch` | `RouteReady`、全部 `PlanReady` 与 `XReady` 已发，`nblocks` 与已启用统计区写定，D 全部发出输入传输与本地源读已排空 | G/S/C 按 `nblocks` 核对总块数并退出 |

---

### 3. [已按 ⑤ 修正 · 对应 MM-006 / ⑤ 第 3 节] 跨轮可写确认与 `DEnd` 后 `PeerAbort` 转发归属（涉及 ①③⑤）

采纳 ⑤ Combine 第 3 节指出的反例（首轮 `epoch=7` 时 `retired_epoch >= epoch - 1` 会死锁；未初始化完成前的早到通知竞争；奇偶选区挡不住隔两轮迟到写；`DEnd` 后 C 池仍可能报 CQ 错），修订如下：

1. **跨轮可写与退休时序（废弃 `retired_epoch >= epoch - 1`）**：
   - **初版**：遵循 v1 单次独占与入口跨 rank 确认时序——新 workspace 首次直接初始化；复用前由 ③ 确认上一次实际使用该区（记录实际 `last_used_epoch`，支持任意非连续非零 `epoch` 如首轮 `epoch=7`）的所有相关 rank 均已停止访问，再初始化本 rank 本地信号与接收控制区；①⑤ 分别确认本轮输入区与返回区就绪，③ 汇合宣布本 `epoch` 及活动区可写后（含 `T[r]=0` 的 rank）才允许发送。
   - **终版双缓冲**：按每个 bank 独立的 `last_used_epoch` 退休确认与本轮 `ready_epoch == epoch` 显式握手判定，不依赖奇偶假设。
2. **独立 `PeerAbort[R]` 控制区与 `DEnd` 后转发归属（待 ①③⑤ 选定其一）**：
   - 在公共通信控制区为每个源 rank 预留 1 个 128 B 对齐的 `PeerAbort[src_rank]`（`uint32`，写入本轮 `epoch`，独立于数据槽与块槽 `B`）。
   - **针对 `DEnd` 后发生 C/G/S/W 异常的转发归属，提出两种解耦方案供拍板**：
     - **方案 A（推荐，彻底解耦 D 与 C 生命周期）**：D 与 C 各自保有独立的控制消息写能力（均指向各对端 `PeerAbort[rank]`）；D 池在活跃期（`DEnd` 前）负责转发本地 `Abort` 与轮询对端 `PeerAbort`，发布 `DEnd` 后即可完全退出，之后若发生 C 传输错误或其他池中止，由 C 池（仍在活跃期）经自身控制通道直接向对端写 `PeerAbort[rank]=epoch`；
     - **方案 B**：D 池在发布 `DEnd` 后释放大部分工作 AIV，但保留 1 个轻量监听核持续转发本地 `Abort` 至对端 `PeerAbort`，直到本 rank 五池全部结束或收到集体停止确认。

---

### 4. [已按 ⑤ 严化 · 拟 MM-009 / ⑤ 第 1、2 节] D/C 物理 SQ/CQ 分别判重与本地发送源注册约定（涉及 ①⑤③）

1. **独立建链与分别判重**：
   - Dispatch 与 Combine 各自独立建立并独占管理自己的跨机网络 QP 与机内 FullMesh QP（不限制机内 FullMesh 队列条数，可在同一域切分互斥子集或各自独立建域，队列数与 AIV 池大小 `N_D`/`N_C` 独立配置）。
   - 采纳 ⑤ 第 1 节修正：入口启动前按 `(device, domain, sq_id)` 与 `(device, domain, cq_id)` **分别**校验 `owner_pool == D` 与 `owner_pool == C` 两集合交集为空（防止共享同 CQ 或跨 peer 句柄别名），控制队列一并纳入检查；本地拷贝路径不占队列名额。
2. **本地发送源注册与基址偏移明确（采纳 ⑤ 第 2 节检查点）**：
   - 公共通信表须区分**本地可作发送源的已注册范围**与**远端可写范围**，并显式标明所有相对偏移是相对“注册基址”还是“已加载荷前缀（如 4 MiB）的基址”。
   - 若 D 池 Zero-Copy Fast-WQE 直接从源 `X`/`X_SF` 发起 SGE 读，启动前须校验 `X`/`X_SF` 位于发送队列的本地已注册可读范围内；否则由 D 池经已注册发送暂存区中转，不向对端暴露本地私有区。
   - 明确 D 池同样遵循三种独立完成证据：请求入队、本地源读结束（可覆写/退出的前提，包含在 `DEnd` 排空条件内）、远端 Inbox 可读（带 `epoch` 的有序就绪通知）。

---

### 5. [已与 ③ 对齐 · 拟 MM-010] `Run` 与公共区域表补充可选统计张量（涉及 ①③）

③ GMM 已同意在 `Run` 与 `RegionTable` 中增设两个**可选** GM 指针（空指针关闭，不影响无统计场景的独立联调）：
- `expert_recv_stats`：`uint32_t[R, L]`，128 B 对齐，记录本轮各源 rank 发给各本地 routed 专家的有效行数（含 0）；
- `cumulative_local_expert_recv_stats`：`int32_t[L]`，128 B 对齐，对每个本地 routed 专家原子累加本轮总有效接收行数一次，保留原累计值。
- 二者仅计 routed 有效行（不含 shared），在 `DEnd=epoch` 前保证可见。

---

### 6. [已按 ⑤ 澄清 · 拟 MM-011 / ⑤ 第 4 节] `Expect`/`ReturnMap` 有效范围、`T[src]` 边界与 `return_id` 唯一性（涉及 ①⑤③）

1. **有效行与 `T[src]` 边界**：
   - D 仅写入本 rank `t ∈ [0, T[r])` 的 `Expect[t]` 与 `ReturnMap[t, 0..P-1]`，C 仅读取 `[0, T[r])`；`T[r] == 0` 时 D 直接发布 `RouteReady = epoch`。
   - **源端 vs 计算端校验分工**：源端 D 校验 `0 ≤ t < T[r]`；计算端 D 接收远端行时若 `Run` 仅含本 rank `T[r]`，则按 `row.token < Tmax` 校验，**严禁用接收方本地 `T[r]` 过滤远端行**。
2. **容量上限校验与旧路径隔离**：
   - 新 pooled 路径的 Host 校验在 `validate_run_config` 中锁定 `P × Tmax < 2^31`（覆盖 `P=32` 满位图），且从第一步起使用 64 位算术检查溢出；该校验不静默替代旧耦合路径的 `R × Tmax × P < 2^24` 限制。
3. **`return_id` 唯一性与重复返回检测**：
   - 启动前校验容量与映射规则；运行期由源端 D 保证同源同轮 `return_id < P × Tmax` 严格唯一、每条有效路由仅派发一次并在发出前写入 `ReturnMap[t, p]` 与远端 `Row.return_id`。
   - 初版依赖 D 的唯一派发保证，联调验收模式支持 ⑤ 按返回控制区记录核对到达集合与条数。

---

### 7. [已与 ③ 对齐 · 拟 MM-012] Shared 输入零拷贝作为终版可选能力（涉及 ①③）

- **初版（优先解耦）**：严格遵守 v1，D 将 `F > 0` 的 shared 输入写入 `X1/SF1`，使 ③ GMM 的 routed 与 shared 加载路径完全统一。
- **终版（可选优化）**：在 `Run` 预留 `shared_zero_copy_input` 能力位（默认关闭）；开启后 `Block[s].kind == 1` 时 G 按 `Block[s].first` 直读只读 `X/X_SF`，D 跳过 `X1/SF1` 搬运并顺序发布 `PlanReady[s]=g` 与 `XReady[s]=g`，对 ④⑤ 无任何接口变更。

---

## 三、Dispatch 对外同步边界与解耦承诺

| 交互边界 | 读/写对象 | 边界承诺 |
|---|---|---|
| **外部 → D** | 读 `X`、`X_SF`、`topk_idx`（64 位）、`topk_weights`、`Run`、通信表 | 只读前 `T[r]` 行；`topk_idx == -1` 跳过且不读权重；保留 `X`/`X_SF` 原始位模式 |
| **D → G** | 写 `Block[s]`、`X1[s]`、`SF1[s]`、`nblocks`；发 `PlanReady[s]`、`XReady[s]`、`DEnd` | `PlanReady` 先于或同批于 `XReady`；已发 `PlanReady` 的块其 `XReady` 不依赖其他块 `Free`；`XReady` 后不再修改该槽 |
| **D → S** | 写 `Block[s]`、`Row[s, 0..valid-1]`、`nblocks`；发 `PlanReady[s]`、`DEnd` | `Row` 保持 20 B 紧凑布局，写 `Row_base + 2560*s` 前 `20*valid` 字节（不要求填尾行）；shared 行填 `alpha=1.0` |
| **D ↔ C** | D 写 `Expect`、`ReturnMap`、`Block`、`Row`，发 `RouteReady`/`PlanReady`/`DEnd`；C 发 `Free[s]` | D/C 物理 SQ 与 CQ 分别互斥；D 看到 `Free[s]==g-1` 后才复用槽 `s`；D 发送路径绝不等待本地 `Free[s]` 或 `Y` |
| **异常通道** | D 写 `Error[0]`、`Abort[0]` 与 `PeerAbort[r]`；响应本地停止状态与对端 `PeerAbort` | 遇非法路由/越界/队列冲突/超时即停发新块、保留首错并排空在途访问 |

---

## 四、待项目负责人最终拍板的收敛项

截至五池评审完毕，① Dispatch 与 ③④⑤ 之间的文本分歧已全部对齐收敛，仅余以下 **2 项待负责人拍板** 及 **1 项公共头落地**：

| 序号 | 待拍板项 | 参与方 | 决策选项 |
|---|---|---|---|
| 1 | `MM-001` / `W-C2` 信号步长与 `Block[B]` 步长 | 全部五池（负责人拍板） | 方案 A（128 B 隔离，①③④⑤ 支持）vs 方案 B（4 B 信号 + 24 B `Block` + 强制 4 B `asc_store_dev`，② `W-C2` 首选） |
| 2 | `MM-006` 中 `DEnd` 后 `PeerAbort` 跨 rank 转发归属 | ①③⑤ | 方案 A（D/C 各自独立控制通道转发，D 发完 `DEnd` 即彻底退出，推荐）vs 方案 B（D 留 1 监听核直至集体退出） |
| 3 | `G-C2` / `W-C1` 唯一公共头 `common.hpp` 冻结 | ③ 交付，五池核验 | 固化 `RunConfig`、`PoolMap`、`RegionTable`、通信表（含本地发送源注册与载荷基址约定）、`Error[5]`/`Abort[5]`、统一 `release/acquire` 原语与 `validate_run_config` |
