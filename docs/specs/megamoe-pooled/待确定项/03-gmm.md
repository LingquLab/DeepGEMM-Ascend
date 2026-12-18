# ③ GMM 模块评审结果与公共待确定项

对应基线：`docs/specs/megamoe-pooled/README.md`、`03-gmm.md`（v1，提交 `b461f58`），并已核对 `codex/megamoe-pooled-dev` 最新合入的 [④ SwiGLU 评审](04-swiglu.md)（`07b7940`）、[方案细化待定文档](../方案细化待定文档.md)（`0932306`，`MM-001`~`MM-008`）、[① Dispatch 评审](01-dispatch.md)（`ee7263b`）与 [② Weights 评审](02-weights.md)（`2a1a7f1`，`W-C1`~`W-C4`）。
评审方：③ GMM（G 池，AIC；兼公共 GM 布局、信号定义、错误区与入口集成维护方）

**解耦与分类原则**：
- 以下内部事项全部在 GMM 模块内部闭环，不泄漏给上下游、不请求修改公共接口（单列于本模块分支 `codex/megamoe-pooled-gmm` 的 `03-gmm-open-items.md`）：协作式 Try-Lock 调度状态机与双 Locality Domain 亲和工作队列、GMM2 固定升序 `a=0..J/256-1` 累加保证逐 bit 可重复性、`WDone` 快速路径、动态 L2 淘汰提示、延迟 `PIPE_FIX->PIPE_S` 同步、2-Block N256 L1B 权重复用、设备侧每 AIC 事件计时及内部 `PENDING_WDONE` 退休状态机。
- 本文**仅收录影响模块间交互**（公共 GM 布局、信号步长、跨引擎可见性、错误与终止通道、通信表校验、入口清零及权重槽协议）的评审结论，包括对既有 `MM-001`~`MM-008`、① 提案与 ② `W-C1`~`W-C4` 的逐项表态，以及 ③ 的补充跨模块议题 `G-C1`~`G-C3`（`MM-xxx` 编号由公共评审统一分配，本文不抢占新号）。在联合评审定稿前，③ GMM 严格按 v1 公共接口推进独立设计与实现。

---

## 一、与既有公共待定项（`MM-001`~`MM-008`、① 与 ② 提案）的对齐与表态

| 既有编号 / 来源 | 涉及方 | ③ GMM 核对结论 | 补充说明 / 分歧对齐 |
|---|---|---|---|
| **MM-001** / **W-C2** 信号步长与描述符隔离 | 五池，③维护 | **初版倾向 128 B 信号隔离（同意 MM-001）；明确记录与 W-C2（首选 4 B 紧排）的分歧**<br>**支持 ① 将 `Block[B]` 改为 128 B 步长（方案 A）** | 1. 信号 128 B 隔离（`base + 128 × flat_index`）可直接消除 32 AIC 并发写 `GUReady`/`ZReady` 及多池写 `Abort` 时的 L2 sector 假共享；② `W-C2` 倾向保留 v1 4 B 紧排并验证统一原语。③ 维护的公共头将用唯一 `kSignalStrideBytes` 与索引函数同时兼容两种方案，**待项目负责人统一拍板，任何模块不得单方 padding**。<br>2. **支持 ① 对 `Block[B]` 的方案 A**：改为 128 B 步长（前 24 B 原字段 + 后 104 B 保留，`B=64` 仅 8 KiB），`Req[U]` 同样建议按 128 B 向上对齐（若初版保持 v1 4 B 紧排则保持 `4×(5+B)` 步长，统一听从定稿决议）。 |
| **MM-002** / **W-C2** 跨引擎可见性 | 五池，③维护 | **同意统一原语 + 补齐 D/G 交接表 + 补充 AIC 读退役条件** | 1. 赞同补入 ① 提出的 D 池四条交接，由 ③ 在 `common.hpp` 交付统一的 `release_signal` / `acquire_signal` 辅助原语，并与 ④、② 共同在 Ascend A5 完成 `FIX→GM→MTE2`、`MTE3→GM→MTE2` 及串联探针。<br>2. **关键硬件补充（AIC 读退役）**：在 Ascend A5 上，`notify/wait<PIPE_MTE2, PIPE_MTE1>` 仅阻塞 `PIPE_MTE1`，**不会阻塞 `PIPE_S`**。G 扣减权重读者计数、发布 `WFree[u]` 或 `GDone[s]` 前，必须显式等待 **`PIPE_MTE2 -> PIPE_S`** 确认最后一次 `W8`/`X1`/`X2` GM 读已真实退役；发布 `GUReady`/`ZReady` 前必须等待 **`PIPE_FIX -> PIPE_S`** + `DSB_DDR` + `asc_store_dev`。详见下方 **二.1**。 |
| **MM-003** `F=2` 物理步长 | ③④ | **完全同意** | 接受 `X2 = ((s×128 + m)×Jmax + 256×a + c)` 与 `SF2 = ((s×(Jmax/64) + 4×a + p)×128 + m)×2`（全程 64 位乘法）；G2 加载 `X2` 时 `gm_ptr` 物理行步长恒传 `Jmax`，routed 仅消费前 `A = I/256` 片。 |
| **MM-004** 中间数据缓存 | 五池 | **同意完全解耦** | 赞同缓存模式不进入接口或 Ready 条件；初版按默认可用策略保证正确性，终版 G 在内部独立评估 `W8` 最后读者 `NOTALLOC_DROP` 与 `GU`/`Z` L2 保留策略。 |
| **MM-005** / **W-C4** 错误记录 | 五池，③维护 | **完全同意** | 接受 `D=0, W=1, G=2, S=3, C=4`、`Error[5]` / `Abort[5]` 128 B 分槽及 8×`uint32` 字段布局、`code 1..5`、`object_kind 0..4`。同意 `W-C4` 原则：池内如何汇总首错（如是否用池内私有状态抢占）留在各池内部闭环，不暴露给其他池；跨池只认 `Error[pool]` 读格式与 `Abort[pool]=epoch`。 |
| **MM-006** / **W-C4** 终止、排空与清零边界 | 五池，①⑤负责通信 | **同意，并支持 ① 对 `PeerAbort[R]` 与入口清零边界的细化** | 1. 同意入口仅清零本 rank 私有信号与控制区，跨 rank 接收区由 D/C 经双缓冲 + `PeerRetired[R]` 管理。<br>2. 同意新增独立 128 B 对齐的 `PeerAbort[R]`；终版由本 rank 汇总发布单一 `LocalStop=epoch`，使 W/G/S 的轮询点无需遍历所有 peer。<br>3. 支持“首次 Host 清零 + 稳态 epilogue 并行清零本轮已用区段”，各池入口统一假定本地信号初始为 0。 |
| **MM-007** 行块生命周期 | ①③④⑤ | **完全同意** | 与 ④ SwiGLU 一致，G 池内由单一逻辑发现者（协作式 Try-Lock 状态机）独占轮询 `PlanReady[s]==expected_g[s]` 并快照 `Block[s]`，避免忙核看到新代次误判跳代；G 在 `GDone[s]=g` 后不再访问槽 `s`。 |
| **MM-008** W2 请求时点 | ②③④ | **完全同意初版/终版分阶段路线** | 1. 初版严格保持“该块全部 `GUReady` 完成后才申请 W2”，保障 `U=1` 无死锁。<br>2. 终版在 `U>=2` 且确认不饿死 G1 时放宽提前申请 W2，G2 按固定升序 `a=0..J/256-1` 归约 L0C 并等待每片 `ActReady[s,a]==g` 与 `WReady[u,j,a]==h` 均就绪后消费。 |
| **W-C1** 公共 ABI 与 PoolMap 绑定 | 五池，③维护 | **完全同意，并入 G-C2 推进** | 由 ③ 尽快交付带版本校验与字节级单测的唯一公共头 `common.hpp`，G/W 共用同一组字节级布局用例交叉核验。 |
| **W-C3** `WDone` 后允许访问集合 | ②③ | **完全同意文字澄清** | 确认 `WDone[u]=h` 后允许 W 只读轮询 `ReqReady[u]` 发现下一代 `h+1`；G 仅在观察 `WDone[u]==h` 且全部读者退役、发完 `WFree[u]=h` 后才改写 `Req[u]` 并发布 `ReqReady[u]=h+1`。 |
| **① MM-009** D/C 独立 QP 校验 | ①⑤，③入口 | **同意** | 由 ③ 在公共通信表结构（兼容本仓 TileXR 32 B `TileXRChannel`）与启动校验中实现 `owner_pool == D` 与 `owner_pool == C` 的物理 `(sq_id, cq_id)` 互斥与远端越界硬校验。 |
| **① MM-010** `Run` 可选统计区 | ①，③维护 | **同意** | 由 ③ 在 `Run` 与 `RegionTable` 增设可选指针 `expert_recv_stats`（`uint32[R,L]`）与 `cumulative_local_expert_recv_stats`（`int32[L]`），空指针表示关闭。 |
| **① MM-011** `Expect/ReturnMap` 上限 | ①⑤，③入口 | **同意** | 由 ③ 将 `P × Tmax < 2^31` 纳入启动前 Host 校验。 |
| **① MM-012** Shared 输入零拷贝 | ①③ | **完全同意** | 与 ③ 独立评审结论一致：初版保持 v1（D 写 `X1`/`SF1`，G 路径统一），终版在 `Run` 预留 `shared_zero_copy_input` 位（默认关），开启后 `kind==1` 时 G 按 `Block[s].first` 直读只读源 `X`/`X_SF`，省去 T=1024 下约 10.3 MiB GM 读写并提前启动 shared GMM1。 |

---

## 二、跨模块公共待确定项（补充细节与 ③ 新增议题）

### 1. [补充锁定 · 对应 MM-002] 补齐 G 池全部交接表与 AIC 读退役条件（涉及 ②W、③G、④S、⑤C）

在 `MM-002` 交接表中，除 `GUReady`、`ZReady` 外，建议显式补入 G 侧四项权重与块完成交接，明确区分 `PIPE_FIX` 写完成与 `PIPE_MTE2` 读完成两条硬件管线：

| 交接 | 发布前必须完成（AIC 侧） | 观察同代信号后允许 |
|---|---|---|
| `G → W`，`ReqReady[u]=h` | 已观察 `WFree[u]==h-1`，完整写出 `Req[u]` → `DSB_DDR` → `asc_store_dev` | W 读取 `Req[u]` 并展开 `W8[u]` |
| `G → G/W`，`WFree[u]=h` | 名单内全部读者最后一个 K 块的 `PIPE_MTE2 -> PIPE_S` 均已退役，且已观察 `WDone[u]==h` → `DSB_DDR` → `asc_store_dev` | G 复用槽 `u` 发起 `ReqReady[u]=h+1`、W 覆写 `W8[u]` |
| `G → C`，`GDone[s]=g` | 全部 `O` 个 `ZReady[s,j]=g` 已发布、本块两层所有 `PIPE_MTE2`/`PIPE_FIX` 均已退役、读者完成记录已独立保存 → `DSB_DDR` → `asc_store_dev` | C 在本地/远端发送源安全后发布 `Free[s]=g` |
| `G → W`，`ReqEnd=epoch` | 已观察 `DEnd==epoch` 且全部 routed 块的 W1/W2 请求均已发完，`last_h[0..U-1]` 写定 → `DSB_DDR` → `asc_store_dev` | W 按 `last_h` 逐槽核对 `WDone` 并发布 `WEnd` |

---

### 2. [新增议题 · G-C1] `Req[u]` 定长精简与终版动态读者搭车 / 惰性 `W8` 缓存（涉及 ② Weights、③ GMM）

- **现状与性能影响**：
  - `README.md §4.1` 规定 `Req[u]` 含变长 `blocks[B]`（每条 `4×(5+B)` B）且“发布后不得追加读者”；`03-gmm.md` 规定“不得因等待未来块凑满名单而阻塞当前块”，“全部读者完成且 `WDone=h` 后，恰好发布一次 `WFree[u]=h`”。
  - 在 EP64 / BS128~512 场景下，同专家的多个 M128 行块由 Dispatch 异步到达（间隔数至数十微秒）。首块 `b0` 到达后 G 立即发 `Req[u]`；数微秒后同专家 `b1` 到达时，`W8[u]` 仍在展开中或热驻留于 L2，但协议禁止追加 `b1` 为读者，迫使 G 另占权重槽并让 W 重复展开同一专家 22.5 MiB（W1）/ 11.25 MiB（W2）权重，直接倍增 W 池算力、HBM 读和 L2 写流量。
  - 同时，当 `U >= 2` 甚至 `U >= L` 时，强制读者结束立即发 `WFree` 阻止了跨波次的 `W8` 惰性缓存（LRU 命中）。
  - `02-weights.md` 已确认 W 不跟踪行块槽生命周期、不关心读者核号，`blocks[B]` 对 W 展开计算无业务依赖。
- **分阶段建议（与 `MM-008` 协同）**：
  - **初版推荐**：严格遵守 v1，保留 `Req[u]` 固定读者名单，读者完成且 `WDone=h` 后立即发 `WFree[u]=h`，先打通五池端到端。
  - **终版推荐（需 ②③ 与项目负责人联合确认）**：
    1. 将 `Req[u]` 精简为定长槽：`{epoch, h, layer, expert}`（可选 `hint_count` 供诊断），移除变长 `blocks[B]`；
    2. 明确 G 独占管理 `W8[u]` 的读者引用计数与槽淘汰时机，W 仅在 `ReqReady[u]=h` 到 `WFree[u]=h` 间保护 `W8[u]` 不被覆写；
    3. 允许 G 在发布 `WFree[u]=h` 前动态将新到达的同 `(layer, expert)` 行块挂接到该槽（动态搭车），并允许在槽位充裕时延迟淘汰（在被其他请求淘汰或 `DEnd` 排空收尾前必发 `WFree[u]=h`）。

---

### 3. [新增议题 · G-C2，对齐 W-C1] `Run`、`PoolMap`（含 AIC 可配置规模）与 `RegionTable` 唯一公共头文件（涉及全部五池，③ 维护）

- **现状与风险**：
  - v1 仅文字描述了 `Run`、`PoolMap` 与 `RegionTable`，五池尚无统一可编译 POD 定义；且 `README.md §1` 默认“32 个 AIC 组成一个 GMM 池”，未在 `PoolMap` 中为 AIC 预留可配置核数，不利于单核功能验收与 `N_G = 8/16/24/32` 核数缩放调优。
- **建议锁定（由 ③ 提供 `deep_gemm/include/deep_gemm/megamoe_pooled/common.hpp`）**：
  1. **单一权威定义**：Host 与 Device 共用同一 POD 头，包含 `kProtocolVersion`、`BlockDesc`、`RowDesc`、`ErrorRecord`、`PoolMap`、`RegionEntry`/`RegionTable`、`CommChannelDesc`、`RunConfig` 及全部信号索引与偏移计算函数，避免五池各自手写步长产生静默错位。
  2. **`PoolMap` 支持 AIC/AIV 双可配**：显式映射全部 32 AIC 与 64 AIV 的 `(pool_id, local_id)` 及 `pool_size[5]`，要求启用池 `pool_size >= 1`、`1 <= pool_size[G] <= 32`、四个 AIV 池之和 `<= 64`、无核号重复映射。
  3. **启动前统一硬校验（`validate_run_config`）**：校验版本、`epoch != 0`、`H % 1024 == 0`、`I >= 512 && I % 256 == 0`、`1 <= P <= 32`、`F <= 2`、`B >= 1`、`U >= 1`、`P × Tmax < 2^31`、64 位字节容量无溢出、全部区域 128 B 对齐且区间两两不重叠、D/C 物理 QP 无冲突，并附带五池可共用的字节级布局单元测试。

---

### 4. [新增议题 · G-C3] `W8`/`WReady` 物理公式锁定与 `U=1` 跨模块活性前提（涉及 ② Weights、③ GMM、① Dispatch）

- **物理公式显式锁定（与 ② `02-weights.md` 已核对一致，写入公共头）**：
  - `W8` 每槽固定保留 `2 × I × H` 字节；当前层视图 `E4M3FN[N/512, K/32, 512, 32]`，片 `(n, k)` 相对槽基址的字节偏移恒为 `(n × K + 256 × k) × 512`（连续 128 KiB）。
  - `WReady` 物理维序固定为 `[U, Nmax_w, Kmax_w]`，其中 `Nmax_w = max(I/256, H/512)`、`Kmax_w = max(H, I)/256`，展平下标恒为 `(u × Nmax_w + n) × Kmax_w + k`（再乘以 `MM-001` 最终确定的信号步长）；W1 有效范围 `n < I/256, k < H/256`，W2 有效范围 `n < H/512, k < I/256`。
- **`U=1` 活性前提确认**：
  - **D → G**：已发布 `PlanReady[s]=g` 的行块，其 `XReady[s]=g` 必能在不等待其他行块 `Free` 的前提下到达（已在 `01-dispatch.md` 声明）。
  - **W → G**：收到合法 `ReqReady[u]=h` 后，W 必能在不依赖后续新请求或 `ReqEnd` 的前提下独立发布全部有效 `WReady[u,n,k]=h` 及最终 `WDone[u]=h`。
  - **G 内部保障**：即使最后一名读者先于 `WDone[u]=h` 结束，G 仍通过 `PENDING_WDONE` 状态持续轮询并在 `WDone[u]==h` 后恰好发布一次 `WFree[u]=h`，且 `GDone[s]=g` 释放后不再访问 `Block[s]`。

---

## 三、GMM 对外同步边界与公共维护承诺

| 交互边界 | 读/写对象 | 边界承诺 |
|---|---|---|
| **公共基础（③ → 全部五池）** | `RunConfig`、`PoolMap`、`RegionTable`、信号索引、`Error[5]`/`Abort[5]`、`release/acquire` 原语、入口校验 | 五池编译同一份公共头，保证偏移、步长、版本检查与清零范围完全一致 |
| **D → G** | 读 `Block[s]`、`X1[s]`、`SF1[s]`、`nblocks`；等 `PlanReady[s]`、`XReady[s]`、`DEnd` | 校验 `Block[s]` 字段；仅读 `[0, valid)` 有效行；`GDone[s]=g` 后不再访问槽 `s` |
| **G ↔ W** | 写 `Req[u]`、`last_h[U]`，发 `ReqReady[u]`、`WFree[u]`、`ReqEnd`；读 `W8[u]`、`WSF`，等 `WReady`、`WDone` | 读者计数独立于 `Block[s]`；确认全部读者 `PIPE_MTE2->PIPE_S` 退役且 `WDone[u]==h` 后才发 `WFree[u]=h`；纯 shared 与空 rank 写 `last_h=0` 后立刻发 `ReqEnd` |
| **G ↔ S** | 写 `GU[s,a]` 发 `GUReady[s,a]`；读 `X2[s]`（步长 `Jmax`）、`SF2[s]` 等 `ActReady[s,a]` | 完整 K 归约并 `PIPE_FIX->PIPE_S` + `DSB_DDR` 后才发 `GUReady`；GMM2 等待全部有效 `ActReady[s,a]==g` 按固定升序归约 |
| **G → C** | 写 `Z[s,0..valid-1,512j..]` 发 `ZReady[s,j]` 与 `GDone[s]` | 全部 `O` 个 `ZReady` 可见、本块两层读写退役且读者记录独立保存后才发 `GDone[s]=g` |

---

## 四、需与上下游共同评审签字项

| 序号 | 评审议题 | 涉及模块 | 当前状态 |
|---|---|---|---|
| 1 | `MM-001` / `W-C2` 信号 128 B 隔离与 4 B 紧排分歧决定，及 `Block[B]`/`Req[U]` 128 B 槽步长（③ 支持 ① 方案 A） | 全部五池 | 待联合拍板 |
| 2 | `MM-002` 补齐 D/G 交接表（含 AIC `PIPE_MTE2->PIPE_S` 读退役）及 ③④② A5 实机可见性探针 | 全部五池（③④② 先测） | 待确认 |
| 3 | `MM-005`/`MM-006`/`W-C4` `Error[5]`/`Abort[5]`、`PeerAbort[R]` 布局及入口清零边界 | 全部五池（①③⑤ 重点） | 待确认 |
| 4 | `W-C3` `WDone` 后允许只读 `ReqReady` 门铃文字澄清 | ②③ | ③ 已同意，待定稿 |
| 5 | ① 提案（`MM-009`~`MM-012`）：D/C 独立 QP 校验、可选统计区、`P×Tmax < 2^31`、Shared 零拷贝终版开关 | ①③⑤ | ③ 已表态同意，待终审 |
| 6 | `G-C1`（③ 提案）：终版 `Req[u]` 去 `blocks[B]` + 动态读者搭车与惰性 `W8` 缓存 | ②③ | 待 ② 与负责人评审 |
| 7 | `G-C2`/`W-C1` 与 `G-C3`：公共头 `common.hpp`（含 AIC 可配置 `PoolMap`）、`W8`/`WReady` 公式及 `U=1` 活性前提 | 全部五池 | 待联合确认 |
