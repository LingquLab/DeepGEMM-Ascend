# ① Dispatch · 从源 token 到专家行块

[总设计与 GM 信号表](README.md) · v1 · D 池负责人

直接对接 [GMM](03-gmm.md)、[SwiGLU](04-swiglu.md)、[Combine](05-combine.md)。

## 交付边界

D 同时承担源 rank 的路由发送和计算 rank 的接收。对每条有效路由，交付一行原始激活、scale、系数和可逆的回传信息。D 还为本地共享专家建立行块，维护接收统计。D 拥有行块分配权，不参与权重申请、路由权重乘法或返回归约。

## 输入和路由身份

| 只读 GM | 有效内容 |
|---|---|
| X、X_SF | 源 rank 的 E4M3FN[Tmax,H]、int16[Tmax,H/64]，只读前 T[r] 行。保留原始位模式 |
| topk_idx、topk_weights | int64[Tmax,P]、FP32[Tmax,P]，第 p 列就是原始 TopK 位置 |
| Run、通信表 | epoch、R、E、Tmax、有效行数、对端注册区、D 独占队列、返回区容量和映射规则 |

源路由的唯一标识为 `(epoch,src_rank,token,p)`。专家号 e 在 [0,E) 时，目标 rank 为 `e/L` 的整数商，本地专家为 `e%L`。-1 跳过且不访问对应权重，其他越界值报错。相同专家出现在不同 p 时仍保留独立身份。有效系数为 0 也有返回位置。

D 在源 rank 写 `Expect[t]` 的第 p 位及 `ReturnMap[t,p]`。无效位置写 NONE。每个有效 return_id 在本源 rank、本 epoch 内唯一且小于 P×Tmax。缺省取 `p×Tmax+t`。若通信后端采用紧凑编号，D 在发出该行前分配实际编号，并同时写入 ReturnMap 和远端 Row。C 禁止按接收顺序反推编号。全部本地映射固定后发布 RouteReady，包括 T=0。映射保留至 CEnd，禁止绑定短生命周期的行块槽。

## 对端 D 与本地三个池的 GM 交接

跨 rank 路由在逻辑上交付 `epoch、目标本地专家、Row、X、X_SF`。收端需要知道各源的有效行数或等价的结束标识，0 行也要可判定。数据、索引及 scale 对接收方可见之后才能宣布该行就绪。发送源在通信后端确认不再读它之前保持有效。通信暂存、包格式与同机或跨机传输细节归 D。下游只读下表中的本 rank GM。

| 时点 | D 写入或等待 | 其他池可执行的动作 |
|---|---|---|
| 取得 b | 检查 `Free[s]=g−1`，其中 s=b%B，g=1+floor(b/B)。没有空槽时保留未完成输入 | C 是 Free 的唯一写方 |
| 确定行集 | 填 Block 和 Row 的前 valid 行，发布 `PlanReady[s]=g` | G 确定专家和权重需求，S 读取 alpha，C 获取回传地址 |
| 输入到齐 | 填 `X1[s,m,:]` 和 `SF1[s,m,:]` 后发布 `XReady[s]=g` | G 可消费同代输入，D 此后不再修改该槽 |
| 本 rank 收尾 | 写 nblocks，完成统计和输入通信回收，发布 DEnd | G、S、C 按逻辑块总数核对，后续不会再增加块 |

每个专家的 `[first,first+valid)` 互不重叠且完整覆盖实际接收的行。不同源 rank 可同块，专家不可混块。尾块有效行紧排在 [0,valid)，不得产生空块。若启用累计统计，对每个本地 routed 专家只增加本次真实接收行数一次，保留原累计值。按源统计时 `expert_recv_count[src,e_local]` 只计该源有效行。

F>0 时，D 为本 rank 的每个 token 额外生成一条 shared 行，使用 `Row=(r,t,NONE,NONE,1.0)`，X1、SF1 取本地输入。F=2 仍只建立一组 shared 行，J=2I。shared 不占 TopK 位、不发送、不增加 routed 统计。

## 与 Combine 共同确认

启动前按真实物理队列检查 D、C 的 SQ/CQ 归属，核对通信表中的 peer、用途、注册基址、字节上限、活动返回区和可写代次。来源记录必须能由 C 独立解析。D 不复用 C 的完成进度，不等待所有 Y 就绪后才继续分发。B 个行块槽被占满时，已发布计划所承诺的 X1 必须仍能到达。

## 独立验收

- 构造 TopK 为 `[13,-1,13]` 的 token，位置 0 和 2 各有不同的 return_id，Expect 为二进制 101。更改位置 1 的权重不影响任何输出。
- 同专家 129 行生成 128 行和 1 行两个块。令 B=1，截住第一次 Free，检查第一块的 Row、X1、SF1 未被覆盖。
- 本地 T=0 但有远端路由时仍交付行块。完全无输入时发布空集合与 nblocks=0。两种情况下均能结束。
