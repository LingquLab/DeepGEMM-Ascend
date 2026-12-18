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

- **SQ/CQ 分别互斥（`MM-009`）**：D 与 C 各自独占跨机 QP 与机内 FullMesh 队列，启动前按 `(device, domain)` 对 D/C 的 **SQ 集合** 和 **CQ 集合分别校验交集为空**（含跨 peer 别名与控制队列），队列数与 AIV 数独立配置。
- **跨轮握手与 `PeerAbort` 方案 A（`MM-006`）**：跨轮复用采用单活动区 + 按 `last_used_epoch` 显式跨 rank 可写确认（兼容 `epoch=7` 等任意非零首轮）。D 在活跃期（`DEnd` 前）经自身独立控制通道转发本地 `Abort` 至各对端 128 B 对齐的 `PeerAbort[r]=epoch`，发布 `DEnd` 后即彻底退出，后半程异常广播由 C 接管。
- **活性保障（`MM-013`）**：已发布 `PlanReady[s]=g` 的行块，其 `XReady[s]=g` 必能在不等待其他块 `Free` 的前提下到达；D 发送路径绝不等待本地 `Free` 或 `Y`。

## 独立验收

- TopK 为 `[13, -1, 13]` 时位置 0 和 2 分配不同 `return_id`，`Expect=101₂`；更改位置 1 权重无影响；测非默认紧凑 `return_id` 与 `P=32` 全有效。
- 同专家 129 行拆 128 行 + 1 行两块且 `ExpertBlockCount[e]=2`；测 `B=1` 截住首次 `Free` 确认未覆写，再测大 `B` 一字排开。
- 测 `F=1/2` 下 shared 块跳过 `X1/SF1` 搬运并最快发布；测本地 `T=0` 代算远端大 token 号（不被本地 `T` 误杀）及完全无输入（`nblocks=0`、`ExpertBlockCount` 全 0）正常退出。
