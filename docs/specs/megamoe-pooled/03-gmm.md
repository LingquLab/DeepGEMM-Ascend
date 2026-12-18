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
