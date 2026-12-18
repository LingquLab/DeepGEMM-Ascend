# ③ GMM · 两次矩阵乘及权重请求

[总设计与 GM 信号表](README.md) · v1 · G 池负责人

直接对接 [Dispatch](01-dispatch.md)、[权重展开](02-weights.md)、[SwiGLU](04-swiglu.md)、[Combine](05-combine.md)。

## 交付边界

32 个 AIC 共享 GMM1 和 GMM2 的任务。G 根据 Block 识别专家与层，向 W 申请 routed 权重，消费两侧 GM 数据与 scale，交付 BF16 的 GU 和 Z。任务身份是 `(epoch,r,b,layer,n)`。同一行块的两层及不同列片均可由任意空闲 AIC 完成。G 保持行序，不改路由、不乘 alpha、不负责跨 rank 传输。

## 输入与输出

观察 `PlanReady[s]=g` 后读取 Block，核对 b、kind、expert、valid。对 routed 取 J=I，对 shared 取 J=F×I。以下 m 始终满足 m<valid。矩阵表达式中的 X 和 W 均按对应 MX scale 解释，权重按输出通道为行。

| 项目 | GMM1 | GMM2 |
|---|---|---|
| 逻辑运算 | X1[valid,H] × W1[2J,H]ᵀ | X2[valid,J] × W2[H,J]ᵀ |
| 激活就绪 | `XReady[s]=g` 后读 `X1[s,m,d]` 与 `SF1[s,m,d/64]` | `ActReady[s,a]=g` 后读 d 属于 [256a,256(a+1)) 的 `X2[s,m,d]` 与 `SF2[s,d/64,m]` |
| 权重就绪 | routed 等 layer=1 的 `WReady[u,a,k]=h` | routed 等 layer=2 的 `WReady[u,j,a]=h` |
| 完整输出片 | 写 `GU[s,a,m,0..511]`，gate 和 up 各 256 | 写 `Z[s,m,512j..512j+511]` |
| 发布条件 | H/256 个 K 片均计入，BF16 写入可见，发 `GUReady[s,a]=g` | J/256 个 K 片均计入，BF16 写入可见，发 `ZReady[s,j]=g` |

GMM1 片 a 的前半和后半对应同一组中间通道。S 输出片 a 恰好成为 GMM2 的第 a 个 K256 输入。GMM2 的每个输出片 j 都依赖全部 a。无论内部如何计算，跨模块不暴露部分和。对有效行的 K 归约完成后再转换为 BF16。

## G 与 W 的权重槽协议

1. 对同一层、同一本地 routed 专家，G 选定已取得槽的逻辑块 b，将它们写入同一请求的读者名单。每个 `(b,layer)` 只加入一次。W1 名单中的块必须已发 PlanReady。W2 名单中的块必须已完成全部 GUReady，保证生成 X2 不再依赖新的 W1 请求。不得因等待未来块凑满名单而阻塞当前块。
2. 取得 `WFree[u]=h−1` 的槽后，G 写完整 Req，再发 `ReqReady[u]=h`。从此名单固定。G 保存 `(b,layer)→(u,h)` 对应关系，W 无需知道哪些核读取该片。
3. 对应 WReady 到达后，读 `W8[u]` 中本片及已有 `WSF[layer,expert]`。对于片 n、通道 c、K 元素 d，访问 `[n,d/32,c,d%32]` 与 `[n,d/64,c]`，低高字节按 `(d/32)%2` 选择。读者不得修改 W8 或再次调整 scale。
4. G 汇总名单中全部读者的本层最后一次 GM 读取完成情况。读者完成记录独立于可复用的 Block。某个 b 提前释放后不能再追读其 Row 或描述符。全部读者完成且 WDone=h 后，恰好发布一次 `WFree[u]=h`。W1 回收与 W2 的分配解开，不等对应行块 GMM2 完成。
5. shared 的两层按预处理 FP8 NZ 和原始配套 scale 直接读取，维序与 W8、WSF 一致，使用 J=F×I。没有 Req 或 WFree。

## 返还行块与结束

G 只有在某 b 的全部 ZReady 可见、两层对本块的所有访问结束、读者完成记录已保存后才发 `GDone[s]=g`。之后 G 不再访问该槽。C 决定何时发 Free。G 收到 DEnd 后核对 nblocks，最后一次请求发布后写 last_h 和 ReqEnd，所有权重均已归还且每块 GDone 已发后发布 GEnd。无 routed 块时 last_h 全为 0。

作为集成负责人，③还需向四个池提供一致的 Run、区域表、PoolMap、停止信号及版本检查。五池必须读到相同的槽步长和信号索引。若分配或入口资源冲突，启动前返回错误。

## 独立验收

- 给出已展开的 W1/W2 与非均匀 scale，对照两次独立矩阵乘，分别检查 GU 的通道顺序、Z 的行列地址和有效行数。
- 在一个 GMM2 输入片上只放行权重、扣住 ActReady，确认所有依赖它的 ZReady 均未发布。再交换两个输入的到达顺序。
- U=1 时测试同一专家两块共用 W1，后一个读者延迟。已读完的块可继续处理 GU，未归还的槽不可覆盖。另测纯 shared 调用不等待 W。
