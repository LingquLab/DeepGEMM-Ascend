# ③ GMM · 两次矩阵乘、3+3 权重池消费与公共集成

[总设计与 GM 信号表](README.md) · v2 定稿（`MM-001`~`MM-016`） · G 池负责人（兼公共布局与入口集成维护方）

直接对接 [Dispatch](01-dispatch.md)、[权重展开](02-weights.md)、[SwiGLU](04-swiglu.md)、[Combine](05-combine.md)。

## 交付边界

G 池 AIC（通过 `PoolMap` 配置 `1..32` 核，默认 32 核）共享 GMM1 和 GMM2 的任务，按 **`N512` 列方向多核并发消费**。任务身份为 `(epoch, r, b, layer, n)`，同一行块的两层及不同列片可由任意空闲 AIC 完成。G 保持行序，不改路由、不乘 `alpha`、不负责跨 rank 传输。

调度优先级上，**共享专家（`kind == 1`）最先起算**：共享权重直读预处理 FP8（不走 W、不占 3+3 槽），共享输入零拷贝直读只读 `X`/`X_SF`（`MM-012`），充分利用此时间窗掩盖 W 池预展开 routed 专家 `0, 1, 2`。

## 输入与输出

观察 `PlanReady[s] == g` 后读取 `Block[s]`（128 B 步长槽），核对 `b, kind, expert, valid`。对 routed 取 `J = I`，对 shared 取 `J = F × I`，以下 `m < valid`。矩阵表达式中的 `X` 和 `W` 均按对应 MX scale 解释，权重按输出通道为行。

| 项目 | GMM1 | GMM2 |
|---|---|---|
| 逻辑运算 | `X1[valid, H] × W1[2J, H]ᵀ` | `X2[valid, J] × W2[H, J]ᵀ` |
| 激活就绪 | `XReady[s]=g` 后：routed 读 `X1[s,m,d]` 与 `SF1[s,m,d/64]`；**shared 按 `Block.first` 零拷贝直读只读 `X` 与 `X_SF`**（`MM-012`） | `ActReady[s,a]=g` 后读 `d ∈ [256a, 256(a+1))` 的 `X2` 与 `SF2`，**物理行步长恒为 `Jmax`**（`MM-003`） |
| 权重就绪 | shared 直读预处理 FP8；routed 按 `slot=expert%3, round=1+expert/3` 等 `W1Ready[slot]=round`（初版 A2）或 `W1RowReady[slot,k]=round`（终版 A1） | shared 直读预处理 FP8；routed 按 `slot=expert%3, round=1+expert/3` 等 `W2Ready[slot]=round`（初版 A2）或 `W2RowReady[slot,a]=round`（终版 A1） |
| 完整输出片 | 写 `GU[s, a, m, 0..511]`（gate 和 up 各 256） | 写 `Z[s, m, 512j..512j+511]` |
| 发布条件 | `H/256` 个 K 片均计入，**`PIPE_FIX -> PIPE_S` + `DSB_DDR`** 后发 `GUReady[s,a]=g` | `J/256` 个 K 片均计入，**`PIPE_FIX -> PIPE_S` + `DSB_DDR`** 后发 `ZReady[s,j]=g` |

`X2`/`SF2` 64 位字节偏移恒为 `X2 = ((s*128 + m)*Jmax + 256*a + c)`、`SF2 = ((s*(Jmax/64) + 4*a + p)*128 + m)*2`（`F=2` 下 routed 仅读前 `A = I/256` 片，`MM-003`）。GMM2 对每个输出列片 `j` 按固定升序 `a = 0 .. J/256 - 1` 累加保证逐 bit 可重复性；跨模块不暴露部分和，完整 K 归约后再转 BF16。

## 3+3 权重池消费与整专家释放协议（`MM-002`/`MM-008`/`MM-016`）

1. **固定映射、无需下发 `Req`**：对本地 routed 专家 `e ∈ [0, L)`，其 W1 固定位于 `W1Pool[e % 3]`、W2 固定位于 `W2Pool[e % 3]`，轮次 `round = 1 + floor(e / 3)`。片 `(n, k)` 偏移恒为 `(n × K + 256 × k) × 512`，配套读取外部只读 `WSF[layer, e]`，读者不得修改权重或再次补偿 scale。
2. **初版 A2 / 终版 A1 消费**：初版观察到整槽信号 `W1Ready[slot] == round` / `W2Ready[slot] == round` 后，全部 AIC 按 `N512` 列并发消费；终版观察到 `W1RowReady[slot, k] == round` / `W2RowReady[slot, a] == round` 即流式消费对应 `K256` 行。
3. **关键硬件规则（AIC 读退役，`MM-002`）**：在 Ascend A5 上，`notify/wait<PIPE_MTE2, PIPE_MTE1>` **不会阻塞 `PIPE_S`**。G 在扣减专家读者计数、发布 `W1Free`/`W2Free` 或 `GDone` 前，**必须显式等待 `PIPE_MTE2 -> PIPE_S`** 确认最后一次 `W1Pool`/`W2Pool`/`X1`/`X2` 的 GM 读已真实退役，再执行 `DSB_DDR` + `asc_store_dev`。
4. **整专家释放条件**：
   - G 独立维护每个本地 routed 专家 `e` 在 W1 和 W2 两层已读退役的逻辑块数（独立于可复用的 `Block[s]`）；
   - 一旦看到 `ExpertBlockCount[e]`，且专家 `e` 的全部行块均已完成 W1（或 W2）最后一次 `PIPE_MTE2 -> PIPE_S` 读退役，**恰好发布一次 `W1Free[e % 3] = round`**（或 `W2Free[e % 3] = round`），立刻放行 W 池覆写专家 `e + 3`；
   - 若 `ExpertBlockCount[e] == 0`（空专家），G 无需计算，按顺序直接发 `W1Free[e % 3] = round` 与 `W2Free[e % 3] = round` 释放槽位，确保后续专家 `e + 3` 不被阻塞。

## 返还行块、退出与公共基础设施维护（`MM-005`/`MM-006`/`MM-013`）

- **行块退手**：G 在某块 `b` 的全部 `O` 个 `ZReady[s,j]=g` 可见、两层对本块所有 `PIPE_MTE2`/`PIPE_FIX -> PIPE_S` 均已退役且专家读者完成计数已更新后，发布 `GDone[s]=g`，之后不再访问槽 `s`。
- **退出**：收到 `DEnd` 并核对 `nblocks` 个块全部发布 `GDone`，且全部 `L` 个本地 routed 专家的 `W1Free` 与 `W2Free` 均已发布（含 0 行空专家与纯 shared 场景）后，发布 `GEnd=epoch`。
- **③ 负责交付的唯一公共头文件与入口校验（`MM-013`，阶段 0 必须最先合入，详见 [README §6、§7](README.md)）**：
  - 按 6 文件分层结构交付 `deep_gemm/include/deep_gemm/megamoe_pooled/{constants,types,layout,sync,entry,common}.hpp` 及五池共用的字节级布局单测 `tests/megamoe_pooled/test_common_layout.cpp`；
  - 统一承载 `kProtocolVersion`、只读常量与枚举、128 B 隔离信号/Block 与 20 B `Row` 访问器、`W1Pool[3]`/`W2Pool[3]`/`X2`/`SF2`/`Z`/`Return` 64 位偏移函数、`Error[5]`/`Abort[5]` 128 B 布局、统一 `release`/`acquire`/`poll_any_stop`/`publish_pool_error` 原语、5 个标准池入口签名与 `PoolMap` 薄分发壳、`RegionTable`（含可选统计区与 C 私有进度/暂存区）及 `CommTable`；
  - 提供启动前硬校验 `validate_run_config`（版本、非零 `epoch`、形状、64 位容量无溢出、`P×Tmax < 2^31` 及旧打包 `R×Tmax×P < 2^24`、128 B 对齐且无重叠、核号不冲突、D/C 物理 **SQ 集合与 CQ 集合分别互斥**、本地发送源注册与偏移口径、C 控制通道全 rank 连通校验）；
  - 入口仅清零本 rank 私有信号与控制区，组织跨 rank 按 `last_used_epoch` 的可写与退休握手（`MM-006`）。

## 独立验收

- 与 ②④ 优先在 Ascend A5 实机完成 `FIX → GM → MTE2`、`MTE3 → GM → MTE2` 及 `AIC(MTE2 → PIPE_S)` 读退役探针（含不插屏障反例）。
- 测 `L = 6/7` 固定 3+3 槽轮转、同专家多行块共享 1 次展开、0 行空专家立即释放、纯 shared 零拷贝直读 `X`/`X_SF`（`F=1/2`）及 `F=2` 下 routed 读 `X2`/`SF2` 步长 `Jmax`。
- 扣住一片 `ActReady` 或 `W2Ready`，确认所有依赖它的 `ZReady` 绝不提前发布。

---

## 5. 详细设计：公共头文件 `common.hpp` 与资源配置

### 5.1 AIC 资源配置与 `PoolMap`（`MM-013`）

- Ascend A5（950DT）单卡提供 32 个 AIC（2 个 locality domain：domain 0 为物理 AIC `0..15`，domain 1 为物理 AIC `16..31`）与 64 个 AIV。
- `PoolMap` 显式映射全部 32 个 AIC 与 64 个 AIV：
  - `aic_pool[32]` / `aic_local_id[32]`、`aiv_pool[64]` / `aiv_local_id[64]`、`pool_size[5]`（`D=0, W=1, G=2, S=3, C=4`）。
  - G 池支持任意活跃 AIC 数量 `N_G ∈ [1, 32]`（包括单核 `N_G=1` 功能验证及 `8/16/24/32` 核性能缩放），不绑定固定核号；仅依据物理核号 `phys_aic >= 16` 选择优先亲和队列，空队列自动窃取另一 domain 任务。

### 5.2 公共 POD、128 B 隔离布局与 `ExpertBlockCount` 二进制格式

由 ③ 交付 `deep_gemm/include/deep_gemm/megamoe_pooled/{constants,types,layout,sync,entry,common}.hpp` 作为五池唯一编译期权威定义（`kProtocolVersion = 2`）：

1. **128 B 隔离描述符与信号（`MM-001`、`MM-005`）**：
   - `SignalSlot`：128 B 步长（`alignas(128)`），首 4 B 为 `uint32_t value`，后 124 B 保留清零。所有独立跨池信号均以 `base + 128 × flat_index` 定位。
   - `BlockSlot`：128 B 步长，前 24 B 为 `BlockDesc{epoch, b, kind, expert, first, valid}`，后 104 B 保留。
   - `RowDesc`：20 B 紧排 `{src_rank, token, topk_pos, return_id, alpha}`，每槽 128 行步长 `2560 B`。
   - `ExpertBlockCountSlot`（128 B 步长，`L` 槽）：
     - 偏移 `+0`：`uint32_t count`（专家 `e` 本轮总块数，含 `0`）；
     - 偏移 `+4`：`uint32_t ready_epoch`（写完 `count` → `DSB_DDR` → `asc_store_dev(&ready_epoch, epoch)` 发布）。
     - 用独立 `ready_epoch == epoch` 判就绪，无需位掩码哨兵，天然区分“尚未到达（0）”与“0 行空专家（`count=0, ready_epoch=epoch`）”，且随本 rank 本地信号区一并清零。
   - `ErrorSlot`（128 B 步长，5 槽，`D=0, W=1, G=2, S=3, C=4`）：前 32 B 为 `{epoch, code, object_kind, object_id, expected, observed, origin_rank, origin_pool}`，后 96 B 清零；`Abort[5]` 与 `PeerAbort[R]` 各占独立 128 B 槽。
2. **数据区偏移（全程 64 位整数运算）**：
   - `Jmax = max(I, F * I)`，`Amax = Jmax / 256`，`O = H / 512`。
   - `X1[B, 128, H]`、`SF1[B, 128, H/64]`：仅 routed 使用；shared 按 `Block[s].first` 直读 `Run.input_x`（行步长 `H`）与 `Run.input_x_sf`（行步长 `H/64`）。
   - `W1Pool[3]`：每槽 `2 × I × H` 字节；`W2Pool[3]`：每槽 `I × H` 字节；片 `(n, k)` 相对槽基址偏移 `(n * K + 256 * k) * 512`。同时提供 `W4` 两层专家步长（Layer1 `I * H` B，Layer2 `I * H / 2` B）与 `WSF` 专家步长（Layer1 `2 * I * (H / 64)` int16，Layer2 `H * (I / 64)` int16）。
   - `GU[B, Amax, 128, 512]`（BF16），片 `(s, a)` 偏移 `((s * Amax + a) * 128) * 512` 个 BF16（连续 128 KiB）。
   - `X2[B, 128, Jmax]`、`SF2[B, Jmax/64, 128]`：严格按 `MM-003` 字节偏移公式寻址。
   - `Z[B, 128, H]`（BF16），片 `(s, j)` 写列区间 `[512j, 512(j+1))`。
3. **固定 3+3 权重池信号区（均 128 B 隔离，初版仅 A2，不做 A1 预留）**：
   - `W1Ready[3]`、`W2Ready[3]`、`W1Free[3]`、`W2Free[3]`（共 12 槽 = 1.5 KiB）。后续若需升级 A1 行级流式放行，再统一升 `kProtocolVersion` 调整布局。
4. **启动前硬校验 `validate_run_config`（`MM-009`/`MM-010`/`MM-011`/`MM-013`/`MM-014`）**：
   - 校验 `kProtocolVersion == 2`、`epoch != 0`、`R >= 1`、`E > 0 && E % R == 0`、`H > 0 && H % 1024 == 0`、`I >= 512 && I % 256 == 0`、`1 <= P <= 32`、`F <= 2`、`B >= 1`；
   - 校验 `P * Tmax < (1ull << 31)`（以及旧打包模式开启时的 `R * Tmax * P < (1ull << 24)`）；
   - 校验 `PoolMap` 无重号、`1 <= pool_size[G] <= 32`、四 AIV 池之和 `<= 64`；
   - 校验 `RegionTable` 全部公共区与私有区 64 位无溢出、128 B 对齐、两两无重叠，以及可选统计区对齐；
   - 校验通信表：按 `(device, domain)` 对 D/C 的 **SQ 集合** 和 **CQ 集合分别校验交集为空**，核对本地发送源注册范围、远端基址明文偏移口径（无隐式 `+4 MiB`）与 C 控制通道对全 rank（含 `T=0`）连通。
5. **统一跨引擎 `release/acquire` 原语（`MM-002`）**：
   - `release_signal_after_fix(sig, val)`：`notify/wait<PIPE_FIX, PIPE_S>` → `DSB_DDR` → `asc_store_dev(sig, val)`；
   - `release_signal_after_mte2(sig, val)`：`notify/wait<PIPE_MTE2, PIPE_S>` → `DSB_DDR` → `asc_store_dev(sig, val)`；
   - `release_signal_after_mte3(sig, val)`：`notify/wait<PIPE_MTE3, PIPE_S>` → `DSB_DDR` → `asc_store_dev(sig, val)`；
   - `acquire_signal_eq(sig, expected)`：`asc_load_dev(sig) == expected` 后紧跟 `DSB_DDR`。

---

## 6. 详细设计：G 池多核调度与 3+3 权重槽状态机

### 6.1 零 CAS 协作式分发架构（Worker-0 协作状态机 + 每核无锁 SPSC 队列）

结合 Ascend A5 AIC Scalar 访存原语特性（不依赖 GM `CAS` 锁指令），同时避免浪费专用调度核，G 池采用 **Worker-0 协作式分发器 + 每核 128 B 隔离 SPSC 收件箱/回执环**（见 [gmm_scheduler.hpp](../../../deep_gemm/include/deep_gemm/megamoe_pooled/gmm_scheduler.hpp)）：

```mermaid
flowchart TD
    W0["Worker 0 (兼任分发器与计算核)"] --> Step["dispatcher.step() 回收回执、轮询上游、推进 3+3 权重槽与任务分发"]
    Step --> W0Q{"Worker 0 收件箱有任务?"}
    W0Q -->|"是"| W0Run["执行 Cube GEMM Tile 并写入回执环"]
    W0Run --> Step
    W0Q -->|"否且未退出"| W0Flush["flush_pending + 短暂退避"]
    W0Flush --> Step
    Wk["Worker 1..N_G-1 (纯计算核)"] --> WkQ{"本核 SPSC 收件箱有任务?"}
    WkQ -->|"是"| WkRun["执行 Cube GEMM Tile 并写入回执环"]
    WkRun --> WkQ
    WkQ -->|"否"| WkShut{"pool_shutdown != 0?"}
    WkShut -->|"否"| WkFlush["flush_pending + 短暂退避"]
    WkFlush --> WkQ
    WkShut -->|"是"| Exit["排空在途管线后退出"]
```

- **零 CAS 单状态机优势**：
  - 全程仅用 `asc_load_dev` / `asc_store_dev` + `DSB_DDR`，不依赖 GM `CAS` / `fetch_add`，直接兼容 Ascend A5 AIC 与主机多线程 CPU 验证。
  - Worker-0 独自推进 `expected_g[B]`、校验并快照 `Block[s]`、检查 `ExpertBlockCount[L]`、发布 `GDone[B]`、`W1Free[3]`/`W2Free[3]`、`Error[2]`/`Abort[2]` 与 `GEnd`，天然满足 `MM-005` 单错误发布者约束，杜绝多核轮询误报跳代或重复发释放信号。
  - 分发任务时按 Locality Domain 亲和选核（列片前半优先 domain 0、后半优先 domain 1，本域满载时自动溢出至另一域空闲核），并天然支持任意 `N_G ∈ [1, 32]`（包括 `N_G = 1`）。

### 6.2 3+3 权重池严格步进释放机制（防连续空专家跳代）

对每层（`layer ∈ {1, 2}`）的 3 个物理槽 `slot ∈ {0, 1, 2}`，状态机维护当前活跃专家号 `cur_expert[layer][slot]`（初值 `slot`，每次释放后 `+3`，直至 `>= L`）：

- 设 `e = cur_expert[layer][slot]`，`round = 1 + e / 3`。
- **该槽何时允许消费（派发 routed GEMM 任务）**：
  - 初版 A2：观察 `W{layer}Ready[slot] == round` + `DSB_DDR` 后，将该专家已就绪激活的所有待算块立即拆分为 `N512` 列任务入队（GMM1 需 `XReady[s]==g`，GMM2 需 `gu_done == A` 且推荐至少有 `ActReady` 推进）。
  - 终版 A1：观察 `W{layer}RowReady[slot, 0] == round` 即可将列任务入队，AIC 在 K 循环内逐行等待 `W{layer}RowReady[slot, k] == round`。
- **该槽何时发布 `W{layer}Free[slot] = round`（严格步进，防空专家跳代死锁）**：
  - **重要并发边界**：即使 `ExpertBlockCount[e] == 0`（空专家），G 也**必须先观察到本轮权重就绪信号（`W{layer}Ready[slot] == round` 或 A1 下末行就绪）再发布 `W{layer}Free[slot] = round`**！
    - 原因：若前 3 位专家 `e=0` 与后续 `e=3` 均为空专家，如果 G 不等 `W1Ready[0]==1` 就连续写入 `W1Free[0]=1`、`W1Free[0]=2`，正在预填 `e=0` 的 W 写完后轮询 `W1Free[0]==1` 会直接看到 `2` 导致代次跳过或死锁。
    - 按 `02-weights.md` 定稿约定，W 对跳过的空专家（`e >= 3`）同样直接发就绪信号推进代次，因此每个槽严格满足 `WReady(round) → WFree(round) → WReady(round+1) → WFree(round+1)` 的乒乓不变量，**零竞态、零死锁**。
  - 完整释放判定（4 条件同时满足，对 `count == 0` 与 `count > 0` 完全统一）：
    1. 本轮 `round` 的权重就绪信号已到达（确认 W 已完成本轮并转为只读等待 `WFree`）；
    2. `ExpertBlockCount[e].ready_epoch == epoch`（已获知专家 `e` 的总块数 `total_blocks`）；
    3. `retired_blocks[layer][e] == total_blocks`（该专家全部行块的该层全部 `N512` 列任务均已完成 **`PIPE_MTE2 -> PIPE_S`** 读退役，独立记录于私有数组，不依赖已释放的 `Block[s]`）；
    4. 满足后执行 `DSB_DDR` → `asc_store_dev(&W{layer}Free[slot], round)` → `cur_expert[layer][slot] += 3`。

### 6.3 行块状态机与调度优先级

每个物理行块槽 `s ∈ [0, B)` 维护私有状态 `BlockTrack[s]`：

| 状态 | 含义 | 迁移条件 |
|---|---|---|
| `FREE` | 等待 `PlanReady[s] == expected_g[s]` | 读并校验 `Block[s]`（`epoch, b, kind, expert, valid` 及 `F==0` 禁 shared）→ 快照到 `BlockTrack[s]` → 转 `WAIT_X` |
| `WAIT_X` | 等待 `XReady[s] == g` | 观察 `XReady[s] == g` → 转 `WAIT_W1`（shared 跳过权重检查直接推入 `A` 个 GMM1 列任务转 `GMM1_ACTIVE`） |
| `WAIT_W1` | routed 块等待其 `expert` 成为 `cur_expert[1][slot]` 且 W1 就绪 | W1 就绪后推入 `A` 个 GMM1 列任务 → 转 `GMM1_ACTIVE` |
| `GMM1_ACTIVE` | GMM1 列任务执行中 | 每列完成 `PIPE_MTE2->PIPE_S` 后 `w1_mte2_done++`（满 `A` 则 `retired_blocks[1][e]++`）；每列 `PIPE_FIX->PIPE_S` 后发 `GUReady[s,a]=g` 且 `gu_done++`；`gu_done == A` 转 `WAIT_W2` |
| `WAIT_W2` | 全部 `GUReady` 已发，准备进 GMM2 | shared 直接推入 `O` 个 GMM2 列任务转 `GMM2_ACTIVE`；routed 待其 `expert` 在 `W2Pool[slot]` 就绪（且优先有 `ActReady` 推进）推入 `O` 个 GMM2 列任务转 `GMM2_ACTIVE` |
| `GMM2_ACTIVE` | GMM2 列任务执行中 | 每列 `PIPE_MTE2->PIPE_S` 后 `w2_mte2_done++`（满 `O` 则 `retired_blocks[2][e]++`）；每列 `PIPE_FIX->PIPE_S` 后发 `ZReady[s,j]=g` 且 `z_done++`；`z_done == O && w2_mte2_done == O` → 发 `GDone[s]=g` → `expected_g[s]++`、`completed_blocks++` → 转 `FREE` |

**任务入队优先级**：
1. **最高优先：Shared GMM1 与 Shared GMM2**（双零拷贝，立即可算，最大化掩盖 Dispatch 通信与 W 预填 `0,1,2`）；
2. **高优先：Routed GMM2（当前驻留 `W2Pool` 且已有 `ActReady[s,0]` 就绪的块）**（尽快释放 `W2Pool` 槽位推动 `e+3` 与行块 `GDone`）；
3. **常规优先：Routed GMM1（当前驻留 `W1Pool` 且已 `XReady` 的块）**（尽快喂饱 S 池并推动 `W1Pool` 释放到 `e+3`）；
4. **双 Locality Domain 亲和分队列**：列片 `n < N_tiles / 2` 入 `queue[0]`，其余入 `queue[1]`；空闲核优先取本 domain 队列，空时自动跨 domain 窃取。

### 6.4 退出与异常处理（`MM-005`/`MM-006`）

- **正常退出（`GEnd = epoch`）**：同时满足 ① 已观察 `DEnd == epoch` 且读定 `nblocks`；② `completed_blocks == nblocks`（全部行块已发 `GDone`）；③ 对 `layer ∈ {1, 2}` 与 `slot ∈ {0, 1, 2}` 全部满足 `cur_expert[layer][slot] >= L`（即全部 `L` 个本地 routed 专家的 `W1Free` 与 `W2Free` 均已发布，含空专家与纯 shared）；排空在途管线后发布 `GEnd = epoch`。
- **异常退出**：校验失败或超时由池内唯一发布者（或原子抢占首错后）写 `Error[2]` → `DSB_DDR` → `Abort[2] = epoch`。全部阻塞等待点（队列空、`WReady`/`WRowReady`、`ActReady`）检查 `Abort[0..4]` 与 `PeerAbort[0..R-1]`（终版检单字 `LocalStop`），命中后停止领新任务、排空本 AIC 在途 `PIPE_MTE2`/`PIPE_FIX` 后退出，绝不发布伪造的 `GUReady`/`ZReady`/`GDone`/`WFree`/`GEnd`。

---

## 7. 详细设计：数据切分、片上资源与计算流水

### 7.1 分块几何与片上资源规划（Ascend A5）

沿用经验证的 `BLOCK_M = 128, BLOCK_N = 512, BLOCK_K = 256`、`MAD_M = 128, MAD_N = 128, MAD_K = 256`：

| 片上存储 | 总容量 | 布局分配 | 占用 | 说明 |
|---|---:|---|---:|---|
| L1 (`__cbuf__`) | 512 KiB | `l1a`: `3 × (128 × 256 × 1B)` = 96 KiB<br>`l1b`: `3 × (512 × 256 × 1B)` = 384 KiB<br>`l1_sfa`: `4 × (128 × 4 × 2B)` = 4 KiB<br>`l1_sfb`: `4 × (512 × 4 × 2B)` = 16 KiB | **500 KiB** | 3-stage A/B 双路流水 + 4-stage SF（每 chunk = 4 SF pairs = 1 个 K256 块，精确对齐 GMM2 的 `ActReady[s,a]` 与终版 A1 的 `WRowReady`） |
| L0A (`__ca__`) | 64 KiB | `2 × (128 × 256 × 1B)` | **64 KiB** | 2-stage 乒乓，`MAD_K == BLOCK_K` 单次装入 |
| L0B (`__cb__`) | 64 KiB | `2 × (128 × 256 × 1B)` | **64 KiB** | 2-stage 乒乓，4 次 `MAD_N=128` 覆盖 `BLOCK_N=512` |
| L0C (`__cc__`) | 256 KiB | `4 × (128 × 128 × 4B)` | **256 KiB** | 完整 `M128 × N512` FP32 累加器，跨模块无部分和 |

- **尾块处理（`valid ∈ [1, 128]`）**：`aligned_valid_m = aligned(valid, 16)`；`copy_gm_to_l1`/`copy_gm_to_l1_mx` 仅搬 `valid` 行；`mad` 按 `aligned_valid_m` 发射；`copy_l0c_to_gm` 精确写回 `m_elems = valid` 行，不污染尾部。
- **输入源精确切换**：
  - GMM1 routed：`X1[s]`（stride `H`）+ `SF1[s]`（stride `H/64`）+ `W1Pool[e%3]` + `WSF_l1[e]`；
  - GMM1 shared（`MM-012` 零拷贝）：`Run.input_x + first * H`（stride `H`）+ `Run.input_x_sf + first * (H/64)`（stride `H/64`）+ `shared_W1` + `shared_WSF1`；
  - GMM2 routed：`X2[s]`（**stride 恒为 `Jmax`**）+ `SF2[s]`（pair stride `128`，槽 stride `(Jmax/64)*128`）+ `W2Pool[e%3]` + `WSF_l2[e]`；
  - GMM2 shared：`X2[s]`（stride `Jmax`）+ `SF2[s]` + `shared_W2` + `shared_WSF2`。

### 7.2 单 Tile 流水、读退役与延迟 Fixpipe 发布

按严格升序 `k_blk = 0 .. K/256 - 1` 执行 K 循环（保证 FP32 累加顺序确定、跨轮逐 bit 可复现）：

1. **A2 / A1 权重就绪**：初版 A2 入队前整槽已就绪，K 循环内 **0 次权重轮询**；终版 A1 在每步 `k_blk` 发射 `W` 搬运前轮询 `W{layer}RowReady[slot, k_blk] == round` + `DSB_DDR`。
2. **GMM2 `ActReady` 流水**：在每步 `k_blk`（即 `a = k_blk`）搬运 `X2`/`SF2` 前轮询 `ActReady[s, a] == g` + `DSB_DDR`；同时可提前发射该步已就绪的 `W2Pool` 与 `WSF` 搬运以隐藏等待。
3. **权重读退役（`MM-002`）**：末 K 块 `PIPE_MTE2` 全部发射后执行 `notify/wait<PIPE_MTE2, PIPE_S>(kMte2Retire)`，再向 Worker-0 提交 `GmmDoneRecord`，保证 `W1Free`/`W2Free`/`GDone` 绝不早于物理 GM 读退役。
4. **Fixpipe 写回与延迟发布（Opt-4）**：末 K 块 4 次 `copy_l0c_to_gm`（`unit_flag = ENABLE_UPDATE`）发射后，默认同步执行 `release_signal_after_fix`（`PIPE_FIX->PIPE_S` + `DSB_DDR` + `asc_store_dev`）；开启 `cfg.gmm_deferred_fix_publish` 时仅对 GMM1 `GUReady` 延后至下一 tile 写回前、进入任何 GMM2 任务前或队列空闲时刷新（防止 `ActReady` 自锁死，同时保证 GMM2 的 `ZReady` 严格早于 `GDone`），待 A5 实机消融。

---

## 8. L2 Cache、GM 带宽定量分析与优化方案对比

> **标注**：本节数值基于联调样例（`H=5120, I=2304, P=6, F=1, E=384, EP64 → L=6`）的**理论定量分析**，并非实机实测结果；实机收益须在 Ascend A5 上实测确认。

### 8.1 工作集定量分析（v2 3+3 权重池 + Shared 零拷贝，样例 6 routed + 1 shared 满块）

| 数据对象 | 体积 | 读写特征 | 与 L2 关系（理论分析） |
|---|---:|---|---|
| `W1Pool[3]` | `3 × 22.5 MiB = 67.5 MiB` | W 写 1 次 / 专家，G 按专家块数复用 | `L=6` 下共 2 轮复用；3 槽活跃工作集 67.5 MiB |
| `W2Pool[3]` | `3 × 11.25 MiB = 33.75 MiB` | W 写 1 次 / 专家，G 按专家块数复用 | 3+3 合计 101.25 MiB（略小于 128 MiB L2 理论容量，实际可用受通信与中间数据竞争影响） |
| `Shared X` 直读（`MM-012`） | 省 `5.24 MiB` 写 + `5.24 MiB` 读（`T=1024`） | G1 零拷贝直读只读 `X`/`X_SF` | 彻底省去 D 搬运并让 shared 零延迟起算 |
| `GU`（新增 GM 边界） | `1.125 MiB / 块`（7 块共 `7.875 MiB`） | G1 单写 → S 单读 | 体积小，缩短 G1→S 生产消费间距可高概率留驻 L2 |
| `X2 + SF2` | `297 KiB / 块`（7 块共 `2.03 MiB`） | S 单写 → G2 读 10 次 | 高复用度，终版优先保 L2 |
| `Z` | `1.25 MiB / 块`（7 块共 `8.75 MiB`） | G2 单写 → C 单读 | 写完即消费 |

### 8.2 模块内部优化路线

| 方案 | 原理 | 理论预期收益 | 实施阶段 |
|---|---|---|---|
| **Opt-1：Shared 优先 + 双 Domain 亲和队列** | Shared 最高优先级入队；输出列前半/后半分入双队列对应 A5 双 locality domain，空队列自动窃取 | 掩盖 W 预填 `0,1,2` 并减少跨 domain L2 流量 | **初版默认启用** |
| **Opt-2：初版 A2 → 终版 A1 行级流式** | A2 整槽就绪零内层轮询；A1 按 `K256` 行流式放行实现 `W 行搬入 × G 列消费` 重叠 | 显著降低首专家等待权重展开的尾延迟 | 初版先通 A2，终版切 A1 对比实测 |
| **Opt-3：动态 L2 淘汰提示（`MM-004`）** | 同专家最后一块读 `W1Pool`/`W2Pool` 用 `NOTALLOC_DROP` 释放 L2，多块共享用 `NORMAL_LAST_VICTIM`；`GU` 短时保留 | 在 101.25 MiB 3+3 权重池压力下保护 `GU`/`X2`/`SF2` 命中率 | 终版 A5 实机 A/B 消融 |
| **Opt-4：延迟 Fixpipe 发布** | 将上一 tile `PIPE_FIX->PIPE_S` 等待延后至下一 tile `k=0` `MTE2` 发射后 | 隐藏 Fixpipe 写回气泡 | 可配置开关，A5 实机消融 |
| **Opt-5：同专家 2-Block N256 L1B 复用** | 同专家 `≥2` 块同时就绪时，单 AIC 用 L0C `2×(128×256)` 共享一份 `N256×K256`（64 KiB）L1B | 同专家多块时权重 L2→L1B 读流量减半 | 单块路径跑通后先写最小 Demo 在 A5 实测评估 |

---

## 9. 实机验证与性能测试计划（参考 TileXR 实践）

借鉴本仓 TileXR 既有实践（[metadata_visibility_probe.asc](../../../tests/recv_block_bench/metadata_visibility_probe.asc)、[phase_trace.hpp](../../../deep_gemm/include/deep_gemm/ep64_dispatch/phase_trace.hpp)、[megamoe-tilexr.md](../../megamoe-tilexr.md) 对角权重零容差解析用例）：

1. **第一阶段（CPU 独立验证，已实现并实测通过）**：
   - [test_common_layout.cpp](../../../tests/megamoe_pooled/test_common_layout.cpp)：`common.hpp` 字节级布局与启动校验单测（五池共用，覆盖所有 `MM-001`~`MM-016` 结构体大小、偏移、溢出、重叠、SQ/CQ 分别互斥、空 rank、`P=32`），已在 CPU（含 ASan/UBSan）通过。
   - [test_gmm_cpu.cpp](../../../tests/megamoe_pooled/test_gmm_cpu.cpp)：多线程主机模拟测试（`N_G ∈ {1, 4, 8, 16, 32}`），覆盖 `README.md` 第 6 节两个验收样例（全零 `SF2=0x6969` 与非零 `0.375`）、随机非均匀 MXFP8×FP4、`L=1/4/7` 固定 3+3 轮转、连续空专家锁步、纯 shared（`F=1/2`）零拷贝、`F=2` routed `Jmax` 步长与尾块保护、扣留 `ActReady`、大 `B` 与 `B=1` 复用、9 项错误与 `PeerAbort` 注入，已在 CPU（含 TSan）零竞态通过。
2. **第二阶段（Ascend A5 单卡实机验证，代码已就绪，待接入 A5 实机执行）**：
   - [gmm_npu_probe_bench.asc](../../../tests/megamoe_pooled/gmm_npu_probe_bench.asc) 与 [gmm_npu_probe_bench_host.cpp](../../../tests/megamoe_pooled/gmm_npu_probe_bench_host.cpp)：跨 Locality Domain 硬件可见性探针（`AIC PIPE_FIX -> AIV MTE2` 与 `AIV MTE3 -> AIC MTE2 -> PIPE_S 读退役后立即覆写`）及单卡热/冷 L2（256 MiB 冲刷）性能基准（20 轮预热 + 50 轮计时，扫描 `N_G ∈ {8, 16, 32}` 与 `Opt-3`/`Opt-4` 开关），配合编译期可选每 AIC `GmmTrace`（见 [gmm_kernel.hpp](../../../deep_gemm/include/deep_gemm/megamoe_pooled/gmm_kernel.hpp)）定位瓶颈。构建与运行步骤见 [tests/megamoe_pooled/README.md](../../../tests/megamoe_pooled/README.md)。

---

## 10. 与上下游联调清单（v2 最终版）

| 对接方 | 共享对象 | 严格交接顺序 |
|---|---|---|
| **① Dispatch → ③ GMM** | `Block[s]`（128 B）、`ExpertBlockCount[L]`（128 B）、routed `X1`/`SF1`、只读 `X`/`X_SF`、`nblocks` | `PlanReady[s]=g` → `XReady[s]=g`（shared 跳搬运直发）；发布 `ExpertBlockCount[e]`（含 0）；结束发 `DEnd=epoch` |
| **② Weights ↔ ③ GMM** | `W1Pool[3]`、`W2Pool[3]`、`W1Ready[3]`/`W2Ready[3]`（终版 `W*RowReady`）、`W1Free[3]`/`W2Free[3]` | W 启动主动预填 `0,1,2` 发 `W*Ready[slot]=round` → G 见 `W*Ready` 与 `ExpertBlockCount[e]` 且全部行块 `PIPE_MTE2->PIPE_S` 退役（0 行直接放行）发 `W*Free[slot]=round` → W 覆写 `e+3` |
| **③ GMM ↔ ④ SwiGLU** | `GU[s,a]`、`X2[s]`（步长 `Jmax`）、`SF2[s]` | G1 `PIPE_FIX->PIPE_S` + `DSB_DDR` 发 `GUReady[s,a]=g` → S `PIPE_MTE3/MTE2->PIPE_S` + `DSB_DDR` 发 `ActReady[s,a]=g` → G2 按升序 `a` 消费 |
| **③ GMM → ⑤ Combine** | `Z[s,0..valid-1,512j..]` | G2 每列 `PIPE_FIX->PIPE_S` + `DSB_DDR` 发 `ZReady[s,j]=g` → 全部 `O` 片与两层读退役完成发 `GDone[s]=g` → C 脱离槽后唯一发 `Free[s]=g` |
