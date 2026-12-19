# Mega MoE 五模块池化设计

**接口定稿 v2 · 2026-12-18 · 已联合评审定稿（`MM-001`~`MM-016`）**

适用仓库 `LingquLab/DeepGEMM-Ascend`，开发基线 `codex/pr1-urma-dispatch-optimized-20261218`（`5b5fe53`），适用 V0、M128/N512 的 FP8 × FP4 路径。本文汇总并冻结经五模块联合评审与项目负责人终审拍板后的 v2 模块边界与 GM 交互协议，全部 16 项决策背景与分阶段（初版/终版）演进见 [方案细化待定文档](方案细化待定文档.md)。

## 1. 模块职责与交付物

每个 rank 内，AIC 组成 GMM 池（支持 `PoolMap` 配置 `1..32` 核，默认 32 核），承担两次矩阵乘；64 个 AIV 分配给其余四个池（之和不超过 64）。**任何模块都可以更换执行某个任务的核。下游只认 GM 中的数据、任务标识和就绪信号。** 同组 AIC 与 AIV 的物理编号只供入口识别资源，接口中没有配对核号，也没有跨模块的 L1、UB 指针或核内事件。

| 负责人及子设计 | 池 | 交付给其他人的结果 | 同时负责的公共事项 |
|---|---|---|---|
| ① [Dispatch](01-dispatch.md) | D，AIV | 专家行块、`X1`/`SF1`（仅 routed）、各专家块总数 `ExpertBlockCount`、路由和回传地址 | 路由标识、输入通信表、发送与接收容量、可选统计区 |
| ② [FP4 权重展开](02-weights.md) | W，AIV | 按小专家号顺序主动预展开到固定 3+3 双权重池（`W1Pool[3]`/`W2Pool[3]`）的 FP8 NZ 权重 | 预处理权重视图和展开结果校验 |
| ③ [GMM](03-gmm.md) | G，AIC | GMM1 的 `GU`、GMM2 的 `Z`、整专家消费完毕后的权重槽释放信号 | 唯一公共头文件 `common.hpp`、公共 GM 布局、统一 `release/acquire` 原语、入口校验与五模块集成 |
| ④ [SwiGLU](04-swiglu.md) | S，AIV | 加权并量化的 `X2` 及其 `SF2` | 量化与激活参考值 |
| ⑤ [Combine](05-combine.md) | C，AIV | 回传、逐 token 归约、可选 RMSNorm、最终 `Y`、`DEnd` 后跨 rank `PeerAbort` 广播 | 返回区回收、返回控制区、跨 rank 完成条件和端到端验收 |

③ 维护唯一可编译公共头文件 `deep_gemm/include/deep_gemm/megamoe_pooled/common.hpp` 及字节级布局单测，① 与 ⑤ 共同确认通信表。公共职责由这五个人分担，不设第六个调度池。任何跨模块字段、步长或发布条件调整均须先升级 `kProtocolVersion` 并同步更新总表与两端子文档。各自的任务领取方式、UB 切分、流水级数及内部缓存策略留在模块内部（`MM-004`）。

## 2. 一次调用的数据流

```mermaid
flowchart LR
    X["源 rank 的 X、X_SF、TopK"] --> D["① Dispatch"]
    X -.->|"shared 零拷贝直读"| G1
    D -->|"块描述、routed X1/SF1"| G1["③ GMM1"]
    D -->|"ExpertBlockCount[L]"| G1
    D -->|"ExpertBlockCount[L]"| W["② FP4 展开 (3+3 槽主动预填)"]
    D -->|"逐行路由权重"| S["④ SwiGLU"]
    D -->|"来源、返回索引、期望集合"| C["⑤ Combine"]
    W -->|"W1Pool[3] FP8 NZ"| G1
    G1 -->|"W1Free[3] 整专家释放"| W
    G1 -->|"BF16 gate 和 up"| S
    S -->|"X2、SF2"| G2["③ GMM2"]
    W -->|"W2Pool[3] FP8 NZ"| G2
    G2 -->|"W2Free[3] 整专家释放"| W
    G2 -->|"BF16 专家结果 Z"| C
    C -->|"Free[s] 释放行块槽"| D
    C --> Y["源 rank 的 Y"]
```

图中 GMM1 和 GMM2 共用 G 池，W1 和 W2 物理分设独立 3+3 权重池（`W1Pool[3]`、`W2Pool[3]`），**取消原 v1 的动态 `Req` 下单机制**（`MM-016`）。算子启动后三路并行：
1. **共享专家最先算且双零拷贝**：共享专家权重为预处理 FP8（跳过 W，不占 3+3 槽），共享专家输入由 GMM1 直接读取只读 `X`/`X_SF`（D 跳过 `X1`/`SF1` 搬运，`MM-012`），零延迟起跑；
2. **W 池启动即主动预展开**：W 池不等路由到达，直接按本地 routed 专家号从小到大（`e = 0, 1, 2, ...`）主动把前 `min(3, L)` 个专家预填进 `W1Pool[0..2]` 和 `W2Pool[0..2]`，与 Dispatch 通信和共享专家计算重叠；
3. **行搬入 × 列消费，整专家消费完换槽**：W 池多核沿矩阵 `B[K, N]` 的行（`K` 维）并发搬入，G 池 AIC 沿列（`N512` 维）并发消费；只有当专家 `e` 的全部行块消费结束且读退役后，G 才释放该槽，W 再覆写进专家 `e + 3`。

**用一条路由检查全过程。** 假设 EP64、384 个专家，rank 3 的 token 17 在 TopK 位置 2 选择全局专家 13。D 将它发给 rank 2 的本地专家 1。若落在该 rank 的第 5 个逻辑块第 7 行，后面所有模块都保留这行的位置。S 在该行乘一次原始 `topk_weights[17,2]`。C 依据行记录把 BF16 结果送回 rank 3 的 `(17,2)` 返回位置。rank 3 只等 token 17 的有效路由及可选共享结果，按原 token 顺序写 Y。重新调度任何一个核都不会改变这条对应关系。

## 3. 启动前共同确认的参数

| 项目 | v2 定稿约定 |
|---|---|
| 算子语义 | 继承现有 V0 的 FP8 × FP4、SwiGLU、MX 分组 32、共享专家和输出选项。外部 Python 调用及权重预处理语义保持一致。新增 GM 空间按 `common.hpp` 重新计量，旧 workspace 偏移不可直接套用 |
| 拓扑和容量 | `R` 个 rank，当前 rank 为 `r`，`E` 个 routed 专家，`L=E/R` 为整数。每 rank 有实际 token 数 `T[r]` 和统一注册上限 `Tmax`。`1≤P≤32`，`F∈{0,1,2}`。Host 校验 `P×Tmax < 2^31`（64 位防溢出）；沿用旧 8+24 位打包路径时同时保留 `uint64(R)×Tmax×P < 2^24`（`MM-011`） |
| 形状 | 隐藏维 `H`，单专家中间维 `I`，当前块中间维 `J` 对 routed 为 `I`，对 shared 为 `F×I`。行块 `M=128`，交接宽度 `N512`，权重行片深度 `K256`。`H` 为 1024 的倍数、`I` 为 256 的倍数且至少 512 |
| 并行资源 | `PoolMap` 显式映射全部 32 AIC 与 64 AIV 的 `(pool_id, local_id)` 及 `pool_size[5]`（`MM-013`）。允许 `1 ≤ pool_size[G] ≤ 32`，四个 AIV 池之和 `≤ 64`，启用池至少 1 核且无重号。一次调用内映射稳定 |
| 空间与槽位 | `Run` 给出 `kProtocolVersion`、非零 `epoch`、形状、容量、区域表、池映射、通信表、权重及 scale 视图、可选统计指针（`MM-010`）、各池私有区（含 C 私有进度/暂存区）、clamp、可选 RMS 和输出类型。每 rank 有 `B≥1` 个行块槽（初版默认配大实现一字排开不回绕，终版调小 `B` 启用复用，`MM-007` 方案 7A）以及**固定 3+3 个权重池槽**（`W1Pool[3]` + `W2Pool[3]`，`MM-016`） |
| 一致性 | 同一次调用各 rank 对版本、epoch、专家映射、形状、通信模式和对称区偏移达成一致。实际 `T[r]` 可以不同。同一 workspace 同时只服务一次调用。输入 `X`/`X_SF`、原始权重、scale、通信注册与描述表在全部相关读写结束前保持只读有效 |

联调样例用 `H=5120, I=2304, P=6`。一个满行块的 GMM1 产生 9 个 N512 片（每片 gate256 + up256），S 产生 9 个 256 通道片，GMM2 产生 10 个 N512 片。GMM1 和 GMM2 的 K256 行片数分别为 20 和 9。

## 4. GM 中如何定位数据

### 4.1 标识与描述符

所有下标从 0 开始。行块编号 `b` 在本 rank、本 epoch 内从 0 连续分配，物理槽 `s = b % B`，代次 `g = 1 + floor(b / B)`。跨模块引用写作 `(epoch, r, b)`，可还原 `s` 和 `g`。一个块只含一种路径和一个专家的有效行。固定 3+3 权重池按本地 routed 专家号 `e ∈ [0, L)` 确定槽位 `slot = e % 3` 与轮次 `round = 1 + floor(e / 3)`。**`g`、`round`、网络返回位置和专家号分别编号，不能互相代替。**

| 对象 | 字段、物理步长与含义 | 唯一写方 |
|---|---|---|
| `Block[s]` | **128 B 步长隔离**（`MM-001`）：前 24 B 为 `epoch, b, kind, expert, first, valid`，后 104 B 保留。`kind` 为 0 routed 或 1 shared；`expert` 为本地专家号，shared 用 `NONE`；`first` 为该专家内首行序号，shared 为本地 token 起点；`valid ∈ [1, 128]` | D |
| `Row[s,m]` | **20 B 紧凑排列**（每槽步长 `2560 B`，`MM-001`/`MM-007`）：`src_rank, token, topk_pos, return_id, alpha`。前四项标识原路由和源 rank 返回位置，`alpha` 是 FP32 路由权重。shared 写 `(r, t, NONE, NONE, 1.0)`，仅需写前 `20×valid` 字节 | D |
| `Expect[t]` | 源 rank 上 `t ∈ [0, T[r])` 每个 token 的有效 TopK 位图（`P=32` 时 bit 31 合法）。`ReturnMap[t,p]` 给有效位置的 `return_id`，无效位置写 `NONE`，`[T[r], Tmax)` 尾部不读写（`MM-011`） | D |
| `ExpertBlockCount[e]` | **128 B 步长隔离**（`MM-016`）：每个本地 routed 专家 `e ∈ [0, L)` 本轮总接收块数（含 0 行空专家，写 0 配合就绪标志或独立信号），供 G 判定整专家消费完毕释放权重槽 | D |
| `nblocks` | 128 B 对齐单字，D 写本 rank 共发布多少行块（含 shared），在 `DEnd` 前写定 | D |
| `Error[5] / Abort[5]` | **128 B 步长隔离**（`MM-005`）：池号固定 `D=0, W=1, G=2, S=3, C=4`。`Error[i]` 前 32 B 为 8 个 `uint32`（`epoch, code, object_kind, object_id, expected, observed, origin_rank, origin_pool`），后 96 B 清零；`Abort[i]` 在首错可见后写 `epoch` | 各池唯一发布者 |

上述记录按表内字段顺序连续存储，除 `alpha` 和 64 位地址/偏移外整数均为无符号 32 位，`NONE = 0xffffffff`，小端序。所有数组首地址 128 B 对齐；地址、偏移、容量和乘法中间值从第一步起使用 64 位整数。

**公共区域表与通信表由 ③ 在 `common.hpp` 定义，五池共用（`MM-013`）。** `RegionTable` 给出全部公共区及各池私有区（含 C 的私有进度与已注册发送暂存区）的基址和有效字节数，以及可选统计指针 `expert_recv_stats`（`uint32[R,L]`）和 `cumulative_local_expert_recv_stats`（`int32[L]`，`MM-010`）。`Block`、`Row`、`ExpertBlockCount`、行块数据、权重池、池间信号只在本 rank 访问。跨 rank 仅暴露通信表声明的区域；通信表严格区分**本地已注册发送源区**与**远端可写接收/返回区**，明文规定偏移口径（禁止隐式 `+4 MiB` 偏移，`MM-014`），并按 `(device, domain)` 对 D 与 C 的物理 **SQ 集合** 和 **CQ 集合分别校验互斥**（含跨 peer 别名与控制队列，`MM-009`）。

### 4.2 数据区

每个名称对应独立的 GM 数组。表内为物理维序。设 `Jmax = max(I, F×I)`，`Amax = Jmax / 256`，`O = H / 512`，`A = J / 256`。只读每块的有效行及实际 `A`、`J` 范围。

| 数组 | 类型与物理形状 | 写方 → 读方 |
|---|---|---|
| `X1, SF1` | `E4M3FN[B, 128, H]`，`int16[B, 128, H/64]`（**仅 routed 使用**；shared 零拷贝直读只读 `X`/`X_SF`，`MM-012`） | D → GMM1 |
| `W1Pool` | 固定 3 槽，每槽 `2×I×H` 字节（样例 22.5 MiB × 3 = 67.5 MiB），视图 `E4M3FN[2I/512, H/32, 512, 32]` | W → GMM1 |
| `W2Pool` | 固定 3 槽，每槽 `I×H` 字节（样例 11.25 MiB × 3 = 33.75 MiB），视图 `E4M3FN[H/512, I/32, 512, 32]` | W → GMM2 |
| `WSF` | 预处理权重附带的 `int16[N/512, K/64, 512]`，按层及本地专家选择，shared 省专家维 | 外部只读 → G |
| `GU` | `BF16[B, Amax, 128, 512]`，末维前 256 是 gate，后 256 是对应 up | GMM1 → S |
| `X2, SF2` | `E4M3FN[B, 128, Jmax]`，`int16[B, Jmax/64, 128]`。shared 和 routed 恒用 `Jmax` 物理步长（`MM-003`） | S → GMM2 |
| `Z` | `BF16[B, 128, H]`，按行写回，片 `j` 占列 `[512j, 512(j+1))` | GMM2 → C |
| `Return, Shared, Y` | 源 rank 的逻辑返回区 `BF16[P×Tmax, H]`、可选本地 `BF16[Tmax, H]` 和输出 `BF16/FP32[T[r], H]`；另配 C 专用远端返回控制区（`MM-014`） | C → C、调用者 |

`X2` 与 `SF2` 64 位字节偏移公式恒为（`MM-003`）：
```text
X2(s, m, 256*a + c) = ((s * 128 + m) * Jmax + 256 * a + c)
SF2(s, 4*a + p, m)  = ((s * (Jmax / 64) + 4 * a + p) * 128 + m) * 2
```
`W1Pool`/`W2Pool` 片 `(n, k)` 相对槽基址的 64 位字节偏移恒为 `(n * K + 256 * k) * 512`（连续 128 KiB）。每个 int16 scale pair 的低、高字节分别描述连续两个 32 元素分组（UE8M0）。缓存模式与跨池协议彻底解耦，正确性不依赖 L2 驻留（`MM-004`）。

## 5. 信号与生命周期

### 5.1 公共规则

1. **128 B 信号隔离（`MM-001`）**：所有独立发布的跨池信号一律按 `base + 128 × flat_index` 存放，只用首 4 B 存 `uint32` 代次，后 124 B 保留禁止挪用。清零必须按实际总字节数清零。
2. **统一跨引擎 `release/acquire` 原语（`MM-002`）**：由 ③ 在 `common.hpp` 提供统一封装，禁用普通赋值 + `dcci` 或裸 `volatile` 轮询：
   - **发布方**：先汇合本片/本槽涉及的全部异步引擎至 `PIPE_S`（写看 `PIPE_FIX`/`PIPE_MTE3 -> PIPE_S`，**读退役必须显式等 `PIPE_MTE2 -> PIPE_S`**，因为在 Ascend A5 上 `PIPE_MTE2 -> PIPE_MTE1` 不阻塞 `PIPE_S`） → `DSB_DDR` → `asc_store_dev`；
   - **接收方**：`asc_load_dev` 观察到与预期代次精确相等 → `DSB_DDR` → 发起载荷读。
3. **入口清零与跨轮可写握手（`MM-006`）**：入口仅清零本 rank 私有信号与控制区，绝不无保护清零跨卡接收区。初版采用单活动区 + 跨 rank 显式两步握手：复用前由 ③ 按 `last_used_epoch` 确认上一次实际用过该 workspace 的所有 rank 已停止访问（全新 workspace 跳过，兼容首轮 `epoch = 7` 等任意非零值），本 rank 初始化后由 ①⑤ 分别确认输入区和返回区可写，③ 汇合宣布全员可写（含 `T=0`）才允许发首条远端数据。
4. **单发布者与在途访问保护**：每个逻辑信号的每一代恰有一个发布者。发布释放信号（`Free`/`W1Free`/`W2Free`）后，原读方不得再解引用其数据、描述符或延迟完成的 DMA 源。

### 5.2 行块信号表

| GM 信号及值（均 128 B 步长） | 写方 → 读方 | 发布时承诺 | 读方获准执行的动作 |
|---|---|---|---|
| `PlanReady[s]=g` | D → G、S、C | 已见 `Free[s]==g-1`，`Block[s]` 及有效 `Row`（前 `20×valid` B）写完可见 | G 识别专家与行范围，S 读 `Block`/routed `Row.alpha`，C 定位回传 |
| `XReady[s]=g` | D → G | 同代 `PlanReady` 已发；routed 的 `X1`/`SF1` 写完可见（shared 零拷贝跳过搬运直发） | GMM1 读输入（shared 按 `Block.first` 直读 `X`/`X_SF`）；D 不再改槽 |
| `GUReady[s,a]=g` | G → S | 对应有效行 gate/up 完整 K 归约结束，`PIPE_FIX -> PIPE_S` 写完可见 | S 读该片 `GU` 及 routed `Row.alpha` |
| `ActReady[s,a]=g` | S → G | 同片 `X2` 与 4 组 `SF2` 写完可见，且 S 对 `GU`/`Row` 的 `MTE2 -> PIPE_S` 读退役完成 | GMM2 读对应 `K256`；发完最后一片 S 彻底脱手 |
| `ZReady[s,j]=g` | G → C | 第 `j` 列片有效行完整 K 归约结束，`PIPE_FIX -> PIPE_S` 写完可见 | C 读或发送该 512 列 BF16 片 |
| `GDone[s]=g` | G → C | 全部 `O` 个 `ZReady` 已发，本块两层所有 `MTE2`/`FIX -> PIPE_S` 均已退役 | C 在本地发送源安全后可发 `Free` |
| `Free[s]=g` | C → D | 已见 `GDone`，所有有效行已脱离该槽（拷至暂存区或网络源读完成） | D 可复用槽 `s`（初版配大 `B` 默认不回绕，绝不等 `Y` 或 `DEnd`） |

### 5.3 权重池信号表（固定 3+3 双权重池 + W 主动预展开，`MM-008`/`MM-015`/`MM-016`）

本地 routed 专家 `e ∈ [0, L)` 固定映射 `slot = e % 3`、`round = 1 + floor(e / 3)`。共享专家使用预处理 FP8 权重，不占这 3+3 槽，调度上最先算；与此同时 W 启动即主动预填前 `min(3, L)` 个 routed 专家。搬运采用**按行（`K` 维）多核并发搬入、按列（`N512` 维）多核并发消费**。

| GM 信号及值（均 128 B 步长） | 写方 → 读方 | 发布时承诺 | 读方获准执行的动作 |
|---|---|---|---|
| `ExpertBlockCount[e]`（附就绪位或独立信号） | D → G、W | 本地 routed 专家 `e` 的总接收块数已固定（含 0 行空专家） | G 确认专家 `e` 全部行块消费完毕即可释放权重槽；W 对后续 `e≥3` 的空专家可跳过搬运 |
| `W1Ready[slot]=round` / `W2Ready[slot]=round` | W → G | 对应专家 `e` 整槽全部 `K` 行的 `PIPE_MTE3 -> PIPE_S` 写完可见（初版与终版统一采用整槽就绪，不做按 `K256` 行的细粒度放行） | G1/G2 全部 AIC 按 `N512` 列多核并发消费该槽 |
| `W1Free[slot]=round` / `W2Free[slot]=round` | G → W | 已见 `ExpertBlockCount[e]`，专家 `e` 全部行块（0 行直接跳过）该层最后一次 **`PIPE_MTE2 -> PIPE_S`** 读退役完成 | W 覆写该槽填充专家 `e + 3`（下一轮 `round + 1`）；发完就绪前后的 W 严禁触碰旧载荷，仅只读轮询此门铃（`MM-015`） |

### 5.4 全局信号、异常与退出

| 信号（128 B 步长，值为 `epoch`） | 发布者与条件 | 接收者 |
|---|---|---|
| `RouteReady` | D 已为本 rank `[0, T[r])` 固定 `Expect` 与 `ReturnMap`（`T[r]=0` 直接发布） | C 判定本 rank token 归约条件并查返回映射 |
| `DEnd` | D 已发布 `RouteReady`、全部 `PlanReady`/`XReady` 与 `ExpertBlockCount`，写定 `nblocks` 与可选统计区，输入传输及本地源读已排空 | G、S、C 按 `nblocks` 核对总块数并退出；D 随之彻底退出 |
| `WEnd` | W 已完成全部 `L` 个 routed 专家（W1 与 W2，含跳过的空专家）的槽填充与写入排空 | 入口完成检查 |
| `SEnd / GEnd` | S 已完成 `nblocks` 对应的全部 `ActReady`；G 已发布全部 `GDone` 及全部 `L` 个专家的 `W1Free`/`W2Free` 并排空在途访问 | 入口完成检查 |
| `CEnd` | C 已归还全部本地行块、完成所有有效返回与 `Y` 写出、收发及完成队列全部排空 | 入口完成检查；随后 ③ 组织跨 rank 退休确认 |

**异常终止与 `PeerAbort` 方案 A（`MM-005`/`MM-006`）。** 对称通信控制区为每个源 rank 预留独立 128 B 对齐的 `PeerAbort[src_rank]`（独立于数据槽与块槽 `B`）。任一池发现非法参数/路由、容量不足、代次错误、传输失败或超时，由池内唯一发布者先写 `Error[pool]` 再发 `Abort[pool]=epoch`。采用 **方案 A**：D 与 C 各自持有独立控制发信通道写对端 `PeerAbort[r]=epoch`——D 在 `DEnd` 前负责跨卡转发并可在 `DEnd` 后彻底退出；`DEnd` 后若发生异常由仍在活跃期的 C 负责向全部参与 rank（启动前校验对含 `T=0` 在内的全 rank 连通）广播 `PeerAbort`。各池所有阻塞等待点均须检查本地 `Abort` 与对端 `PeerAbort`，命中后停领新任务、绝不伪造 Ready/Free/End、排空或安全取消在途访问；无法证明排空时由 Host 隔离该 workspace，输出无效。

## 6. 积木式增量合入顺序与联调硬约束（强制执行）

为确保五模块并行开发可控收敛，**严禁不按顺序合入公共开发分支 `codex/megamoe-pooled-dev`**。未满足前置阶段门禁、或仍基于旧 v1 协议的 PR 一律拒绝合入。

> **特别声明（旧 v1 实现分支处理）**：远端分支 `codex/megamoe-pooled-weights`（`17070d9`）实现的是已废弃的旧 v1 协议（动态 `Req` 被动接单 + 4 B 紧排 `WReady` + `WDone`），不符合 v2 方案要求，**禁止合入 `codex/megamoe-pooled-dev`**。请 ② Weights 待阶段 0 底座冻结后，仅复用内部 K128 FP4→FP8 UB 展开内核，按 v2 固定 3+3 权重池协议重新基于 `common.hpp` 适配提交。

### 6.1 强制五阶段合入顺序（禁止跳级或倒序合入）

| 阶段 | 允许合入的内容 | 前置准入条件（缺一不可） | 本阶段必过验收 |
|---|---|---|---|
| **阶段 0（底座，必须最先合入）** | - **阶段 0a（已合入 `19c7d2c`）**：③ 交付 6 文件分层公共头 `common.hpp`、`validate_run_config`、`test_common_layout.cpp` 及 A5 可见性探针<br>- **阶段 0b（`MM-017` 补丁，须先于阶段 1 合入）**：③ 一次性补齐 `w_private`（`W-V2-01`）与 `s_private`（`S-V2-01`，128 B）进 `PoolPrivateSizes`/`RegionTable`/`local_signal_zero_range`（同步补全 `K32/W4` 偏移与校验） | 五模块签字确认 v2 协议与头文件分工；②④ 不单方改公共头 | 字节级布局单测全绿；A5 实机通过 `FIX→GM→MTE2`、`MTE3→GM→MTE2` 及 `AIC(MTE2→PIPE_S)` 读退役探针（含不插屏障反例） |
| **阶段 1（单模块独立自验 · 允许 ②③④ 优先合入）** | **优先批次（单卡可验）**：② W、③ G、④ S 各自合入 `megamoe_pooled/{weights,gmm,swiglu}/` 及独立单测<br>**通信批次（并行推进，不阻塞阶段 2）**：① D、⑤ C 各自完成 A5 独立验证后合入 `megamoe_pooled/{dispatch,combine}/` | **阶段 0a + 0b 均已合入**；模块强制 `#include <deep_gemm/megamoe_pooled/common.hpp>`，零私有 ABI/常量副本，不私自修改公共头 | 各模块用 GM 快照或轻量 Mock 通过各自子文档规定的 CPU 与 Ascend A5 独立验收用例 |
| **阶段 2（单卡计算三池串联 · 优先推进，不等 ①⑤）** | **`W + G + S` 单卡真核串联集成用例**（单次 `__mix__(1, 2)` 32 Mix Block 启动：`32 AIC (G) + 16 AIV0 (W) + N_S AIV (S)`；Host 静态灌入 `Block`/`Row`/`X1`/`ExpertBlockCount`/`DEnd` 替代 D，配大 `B` 一字排开免等 C） | **阶段 1 中 ②、③、④ 均已合入**（无需等待 ①、⑤ 合入） | 真 AIV（W/S）↔ 真 AIC（G）在 Ascend A5 单卡实核协同跑通，`GU`/`X2`/`SF2`/`Z` 与参考逐 bit 对齐，覆盖 `L=6/7` 3+3 权重槽轮转、连续空专家 `e=0,3`、shared 双零拷贝（`F=1/2`）、尾块及三池 `Abort` 联退 |
| **阶段 3（单卡五池闭环）** | **接入单卡 ① D + ⑤ C**，完成 `R=1` 环回五池端到端 | **阶段 2 通过**，且阶段 1 中 ①、⑤ 均已合入 | 先以大 `B` 一字排开打通 `X→Y` 全链路（shared 双零拷贝、尾块、空专家、RMSNorm）；再以 **`B=1`** 压测槽位复用与逐池 `Abort` 退出 |
| **阶段 4（跨卡通信合龙）** | 先合入 **`D + C` 跨卡通信骨架验证**（中间可用直通 Mock 替代 `W+G+S`），通过后再切回真 `W+G+S` 完成 `EP8/EP64` 五池合龙 | **阶段 3 通过** | 验通 SQ/CQ 分别互斥、发送源注册、带 `epoch` 返回控制区、`epoch=7` 跨轮握手、`DEnd` 后 C 广播 `PeerAbort` 与端到端精度/性能回归 |

### 6.2 三条合入硬门禁

1. **禁止私有协议副本**：任何模块合入 `codex/megamoe-pooled-dev` 时，禁止在自身目录定义私有 `contract.hpp`、私有结构体或重复手算偏移，必须统一引用 §7 公共头文件并通过公共字节级单测。
2. **统一池级设备入口签名**：五个模块各自只实现自己的池入口函数（见 §7.3），不得硬编码全局 kernel 入口或固定物理核号；顶层入口仅为薄 `PoolMap` 分发壳，积木拼接时只需替换对应池的函数调用，不侵入其他模块。
3. **分层回归用例留仓**：阶段 0~4 每一阶段的验证用例须保留在 `tests/megamoe_pooled/` 下持续回归；后续推进终版优化（小 `B` 复用、L2 缓存消融、双 bank 轮转与单字 `LocalStop`）时，必须逐层通过回归后方可合入。

| 联调边界 | 双方必须演示的结果 |
|---|---|
| ① 与 ③、④、⑤ | 同一 `Row`（20 B）在四池间保持行号；覆盖空专家、尾块、跨 rank、被忽略路由、shared 零拷贝与 `ExpertBlockCount` |
| ② 与 ③ | 固定 3+3 双权重池在 `L=6/7` 轮转、同专家多行块共享 1 次展开、0 行空专家跳过；延迟 `WFree` 时禁止覆写 |
| ③ 与 ④ | 乱序交付 `GU`、延迟一个 `SF2`、`F=2` 下固定 `Jmax` 步长；对照未融合 BF16 和量化参考值 |
| ③ 与 ⑤ | 打乱 `Z` 列片和回传顺序；提前到达不丢；带 `epoch` 返回控制区防乱序；归还后覆盖 `Z` 不影响 `Y` |
| ① 与 ⑤ | 核对 SQ/CQ 分别互斥、返回映射（非默认紧凑 id）、本地发送源注册、空 rank 收发、`epoch=7` 首轮启动与 `DEnd` 后 C 异常广播 |
| 五池共同 | 初版大 `B` 一字排开打通，再测 `B=1` 强制复用；改变 `PoolMap` 核数；逐池注入错误验证全集群退出与排空 |

## 7. 公共头文件分层、接口/常量规范与分工（避免重复定义）

为避免五个模块各自重复定义常量、结构体、偏移公式和同步原语，公共定义统一放在 `deep_gemm/include/deep_gemm/megamoe_pooled/` 下，拆分为 **5 个职责单一的子头文件 + 1 个伞头文件 `common.hpp`**，五个业务模块分别放在各自独立子目录 `{dispatch,weights,gmm,swiglu,combine}/` 下，统一只 `#include <deep_gemm/megamoe_pooled/common.hpp>`。

### 7.1 文件分层与维护分工

| 公共头文件 | 唯一负责内容 | 主维护方 | 联合审签方 |
|---|---|---|---|
| `constants.hpp` | 全部只读编译期常量（`inline constexpr`）与强类型枚举（版本、几何尺寸、步长、池号、错误码） | ③ GMM | 全五池只读引用，严禁私自重定义 |
| `types.hpp` | Host/Device 共用 POD 结构体（`BlockDesc`/`RowDesc`/`ErrorRecord`/`PoolMap`/`RegionTable`/`CommTable`/`RunConfig`）及 `static_assert` 尺寸/偏移锁 | ③ GMM | ①⑤ 共审 `CommChannelDesc`/`CommTable`；全五池共审 `RunConfig` |
| `layout.hpp` | 全部 64 位纯内联槽位/偏移/指针换算函数与唯一容量计算器 `compute_workspace_layout` | ③ GMM | ②④ 审签 `W1Pool`/`W2Pool`/`X2`/`SF2` 公式；①⑤ 审签 `Return` 偏移 |
| `sync.hpp` | 设备侧 `release`/`acquire` 同步原语、统一停止检测 `poll_any_stop` 与首错发布 `publish_pool_error` | ③ GMM | ③④② 共同在 A5 实机 Probe 验收 |
| `entry.hpp` | 5 个标准池入口函数声明、5 个积木 Mock 桩声明及 Host 唯一硬校验 `validate_run_config` | ③ GMM | ①⑤ 审签队列互斥与控制通道连通校验 |
| `common.hpp` | 伞头文件，仅聚合 `#include` 上述 5 个文件 | ③ GMM | 五模块统一唯一公共入口 |

### 7.2 常量与变量归属原则（严禁设备侧可变全局变量）

- **编译期只读常量（集中在 `constants.hpp`，`inline constexpr`）**：
  - 协议与几何：`kProtocolVersion`、`kBlockM = 128`、`kBlockN = 512`、`kBlockK = 256`、`kMxGroupSize = 32`、`kMxSfDivisor = 64`、`kNumWeightPoolsPerLayer = 3`
  - 对齐与步长：`kL2SectorBytes = 128`、`kSignalStrideBytes = 128`、`kBlockDescStrideBytes = 128`、`kRowDescBytes = 20`、`kNone = 0xffffffffu`
  - 强类型枚举：`PoolId`（`kDispatch=0..kCombine=4`）、`ErrorCode`（`1..5`）、`ObjectKind`（`0..4`）
- **运行期可变状态（严禁做成设备侧全局变量）**：所有与单次调用、rank、槽位、信号、通信句柄相关的状态一律经 `const RunConfig& run` 传参（指向 GM 区域表），禁止任何模块使用静态可变全局变量保存跨调用状态，避免多轮 `epoch` 污染或模块间符号冲突。

### 7.3 公共辅助函数与标准池入口建议接口

```cpp
namespace deep_gemm::megamoe_pooled {

// --- 1. layout.hpp：统一 64 位槽位与字节偏移换算（五池零手算偏移） ---
constexpr __aicore__ uint32_t block_slot(uint32_t b, uint32_t B);
constexpr __aicore__ uint32_t block_gen(uint32_t b, uint32_t B);
constexpr __aicore__ uint32_t weight_slot(uint32_t local_expert);   // local_expert % 3
constexpr __aicore__ uint32_t weight_round(uint32_t local_expert);  // 1 + local_expert / 3

__aicore__ __gm__ uint32_t* signal_ptr(uint64_t base, uint64_t flat_idx); // base + 128 * flat_idx
__aicore__ __gm__ BlockDesc* block_desc_ptr(uint64_t base, uint32_t s);   // base + 128 * s
__aicore__ __gm__ RowDesc*   row_desc_ptr(uint64_t base, uint32_t s, uint32_t m); // base + 2560*s + 20*m

constexpr __aicore__ uint64_t x2_byte_offset(uint32_t s, uint32_t m, uint32_t a, uint32_t c, uint32_t Jmax);
constexpr __aicore__ uint64_t sf2_byte_offset(uint32_t s, uint32_t a, uint32_t p, uint32_t m, uint32_t Jmax);
constexpr __aicore__ uint64_t weight_tile_byte_offset(uint32_t n, uint32_t k, uint32_t K);
constexpr __aicore__ uint64_t z_tile_byte_offset(uint32_t s, uint32_t m, uint32_t j, uint32_t H);
constexpr __aicore__ bool     checked_return_tile_offset(uint32_t return_id, uint32_t j, uint32_t H,
                                                         uint64_t active_bytes, uint64_t& out_offset);

// Host/Device 唯一容量计算器，保证双方算出完全一致的区域偏移与总字节数
WorkspacePlan compute_workspace_layout(const ShapeConfig& cfg);

// --- 2. sync.hpp：统一跨引擎发布/获取、停止检查与首错发布 ---
__aicore__ void release_signal_after_pipe_s(__gm__ uint32_t* sig, uint32_t value); // 调用前已汇合 FIX/MTE3/MTE2->PIPE_S
__aicore__ bool acquire_signal_eq(__gm__ const uint32_t* sig, uint32_t expected);  // asc_load_dev + DSB_DDR
__aicore__ bool poll_any_stop(const RunConfig& run); // 统一检查本地 Abort[5] 与对端 PeerAbort[R]
__aicore__ void publish_pool_error(const RunConfig& run, PoolId pool, ErrorCode code,
                                   ObjectKind kind, uint32_t obj_id, uint32_t expected, uint32_t observed);

// --- 3. entry.hpp：五模块统一池级设备入口与 Host 硬校验 ---
__aicore__ void run_dispatch_pool(const RunConfig& run, uint32_t local_id, uint32_t pool_size);
__aicore__ void run_weights_pool (const RunConfig& run, uint32_t local_id, uint32_t pool_size);
__aicore__ void run_gmm_pool     (const RunConfig& run, uint32_t local_id, uint32_t pool_size);
__aicore__ void run_swiglu_pool  (const RunConfig& run, uint32_t local_id, uint32_t pool_size);
__aicore__ void run_combine_pool (const RunConfig& run, uint32_t local_id, uint32_t pool_size);

void validate_run_config(const RunConfig& run); // 启动前统一硬校验，任意冲突直接抛错拒绝启动

} // namespace deep_gemm::megamoe_pooled
```

### 共同验收样例

设 `R=1, E=1, T=1, P=1, F=0, B=1`（或大 `B`），`H=5120, I=2304`，`epoch=7`。唯一 token 选择专家 0，系数 0.5。激活与两层权重数据均取正零，输入 scale 两字节 127，预处理 routed 权重 scale 两字节 133：

| 交接 | 样例中应观察到的内容 |
|---|---|
| W 启动预填 | W 不等路由，自动展开专家 0 到 `W1Pool[0]` 与 `W2Pool[0]`（全正零），发布 `W1Ready[0]=1`、`W2Ready[0]=1` |
| D 发布 | `Expect[0]=1`，`ReturnMap[0,0]=0`，`Block[0]=(7,0,0,0,0,1)`（128 B 槽），`Row[0,0]=(0,0,0,0,0.5)`（20 B），`ExpertBlockCount[0]=1`，`PlanReady[0]=1`，`XReady[0]=1` |
| GMM1 与 S 交接 | 9 个 `GUReady[0,a]=1` 和 9 个 `ActReady[0,a]=1`；G 确认专家 0 全部块 W1 读退役后发 `W1Free[0]=1`；有效 `GU`/`X2` 为零，`SF2` 为 `0x6969` |
| GMM2 与 C 交接 | 10 个 `ZReady[0,j]=1`，`GDone[0]=1`，G 确认专家 0 全部块 W2 读退役后发 `W2Free[0]=1`；C 源安全后发 `Free[0]=1`；最终 `Y` 全零 |
| 退出 | `nblocks=1`，`RouteReady`、`DEnd`、`WEnd`、`SEnd`、`GEnd`、`CEnd` 均为 7 |

非零数值用例保持不变（首位有效通道与映射权重改 1、clamp 取 7、关 RMSNorm 时 `Y[0,0]=0.375` 其余为零），用于捕获路由系数遗漏、重复应用及 scale 重复补偿。

### 基线索引

- [方案细化待定文档（MM-001~MM-016 终审记录）](方案细化待定文档.md)
- [M128 迁移与验证](../../pr3/m128-port-20261218.md) 与 [EP64 URMA Dispatch](../../ep64-urma-dispatch.md)
- [外部参数和张量检查](../../../csrc/apis/mega_moe.hpp)、[权重变换](../../../deep_gemm/mega/inference.py)、[现有 GM 布局](../../../deep_gemm/include/deep_gemm/layout/mega_moe.hpp)
- [激活、量化与归约](../../../deep_gemm/include/deep_gemm/simd/mega_moe.hpp)、[端到端参考](../../../tests/test_mega_moe.py)
