# MegaMoE LL1 Combine Sentinel 设计

## 1. 背景与范围

基于本地已同步的 DeepGEMM-Ascend [PR3](https://github.com/LingquLab/DeepGEMM-Ascend/pull/3) 提交 `2e382568da63fe28f45f4397949465a0d20980e1`，将 LL1 Full MegaMoE 的 Combine 到达检测从跨 Rank Ready Prefix 改为接收端原始 Payload Sentinel。

| 项目 | 设计范围 |
| --- | --- |
| 执行入口 | Full MegaMoE，同一 Stream 连续调用 |
| 模式 | LL1 |
| Combine 通信 | MTE、URMA v0 |
| 接收区 | Ping-Pong |
| Sentinel | 每个512B Packet尾部2B（一个BF16元素） |
| 到达检测 | 单个Token的全部有效TopK Slot批量检测 |
| Reduce | Token独立调度，FP32累加，BF16输出 |
| 恢复 | Token数据消费后恢复Sentinel |
| 跨轮复用 | 利用整算子现有跨Rank数据依赖，无独立READY握手 |
| 首版验证 | EP16、H5120、I2304、E384、TopK6、Shared1、BF16 |

LL0及裁剪模式的代码改造和测试留待后续任务。

## 2. 参考实现与现状

- TileXR [PR268](https://github.com/LingquLab/TileXR/pull/268) `365cb557d05ffa9d94e5d04b41596d08a3df0385` 的 `src/ep/kernels/tilexr_ep_combine_memory_kernel.h` 中，`CombineWindowBase()` 按magic选择Ping-Pong分区，`LocalWindowCopy()` 逐Token检查Flag并消费，`ClearPackedTokenFlags()` 清理已消费Token的Flag。`src/ep/common/ep_memory_window.h` 中的 `TileXREpMemoryRoundIndex()` 使用magic模2。
- TileXR [Memory Sentinel AllToAll](https://github.com/LingquLab/TileXR/blob/ea0f9b4f3c6ea18b341d671ceac1e1a392b0c996/src/collectives/kernels/91093/all2all_mem.h) 的 `FillSentinel()`、`WaitPacketBatch()`、`BooleanizePacketTails()`、`RestorePacketTails()` 提供初始化、跨步采样、批量检测和消费后恢复的参考。这里将原32B采样改为2B，适配MegaMoE数据布局和调度。
- DeepGEMM PR3 的 `deep_gemm/include/deep_gemm/ep64_dispatch/mega_moe.hpp` 中，`advance_combine_push()` 按GMM2 M-block进度发送，LL1通过跨Rank发布 `combine_ready_prefix` 最终完成标记，`advance_combine_reduce()` 依据路由对应Rank的标记加载专家输出。现有Reduce使用Token轮询和多Stage预加载，两组AIV均参与归并。

## 3. 接收区与Sentinel

本地实验将 `codex/megamoe-combine-sentinel-nosync-token-major` 的 Routed 接收行距扩大到两行，每条有效 route 后预留一个 route 长度的空洞。此前密排版本的同节点性能对照及验证范围见[EP16性能记录](../megamoe/combine-sentinel-cachefix-ep16-performance-2026-12-16.md)，其中已有性能和硬件正确性结论不覆盖本次稀疏布局。

在 `deep_gemm/include/deep_gemm/ep64_dispatch/layout.hpp` 使用两个分区，每个分区内 Routed 保持 Token-major 逻辑顺序，物理行距为 2；Shared 保留独立连续后缀。

```text
combine_input[bank] = [ routed[MaxTokens][TopK][payload_or_gap=2][Hidden] | shared[MaxTokens][Hidden] ]
bank = round % 2
row  = 2 * (token * TopK + slot)            // Routed: slot < TopK，仅第 0 行放 payload
row  = 2 * TopK * MaxTokens + token         // Shared: slot == TopK
bank_elems = (2 * TopK + (Shared > 0)) * MaxTokens * Hidden
byte_offset = bank * bank_bytes + row * Hidden * sizeof(bfloat16_t)
```

Workspace 的 `get_combine_m_idx()` 统一供 Metadata 生成、Shared 输出和接收消费使用。Shared 跨行 FIX 写入仍以 Hidden 为行距，Push 继续读取 Metadata 中的物理目标行号，每次只发送 H 个 BF16，不发送空洞。探测与 restore 也只访问有效 route。非 Sentinel 模式仍使用密排 Slot-major 布局。

H5120、MaxTokens256、TopK6、Shared1 时，每条 payload 为 10KiB，route 起点间距为 20KiB；每个 bank 的 Routed 容量由 15MiB 增至 30MiB，Shared 为 2.5MiB，两个 bank 合计由 35MiB 增至 65MiB。Bank stride 和 Shared 起点随容量一起调整，后续 workspace 区域顺延；源 payload 的布局、发送顺序及 UB 流水保持原实现。

私有 stage views 的 `combine_input` 暴露一个 bank 的完整物理行区间，`combine_token_major`、`combine_route_stride`、`combine_routed_rows` 和 `combine_bank_elems` 描述其布局。测试工具须据此生成 source metadata、跳过空洞回读 Routed payload，并在 `combine_routed_rows` 处准备 Shared。先前固定密排行数的 ABBA worker 必须适配后才能测试本实验；不能直接复用其切片及行号公式。工作区首次初始化仍覆盖两个完整 bank，空洞也被初始化为 Sentinel。

发送侧、Shared GMM2直接写入侧和Reduce侧使用同一轮次索引。可沿用现有 `dispatch_epoch` 轮次，实施时核对其发布、读取及初始值，使全部Rank首次调用落入同一分区。Host/JIT的工作区大小、切片和注册长度需与设备布局一致。

H5120、BF16的每行有效长度为10240B，正好包含20个512B Packet。每个分区起始VA、Slot行首均按512B对齐。

```text
Packet 0                    Packet 1                           Packet 19
| 510B Payload | 2B Tail |  | 510B Payload | 2B Tail |  ...   | 510B | 2B |
                    ^                            ^                       ^
                Sentinel                     Sentinel                Sentinel
```

每个Tail仍是原始Payload中的一个BF16元素，首次创建工作区时为两个分区的全部Routed Slot设置Sentinel。建议采用 `uint16_t{0x7fc0}`（BF16 NaN）并按原始位模式比较。采用此值需要有效专家输出有限这一数值约定，否则与Sentinel相同的合法Payload会导致等待无法完成。

已确认Ascend 950（dav-3510）支持2B跨步读取和写入。实现使用2B GM burst及32B对齐的UB采样记录，批量SIMD Gather后比较原始位模式。硬件验证需检查实际搬运指令、缓存可见性和相邻Payload完整性。240B为逻辑GM采样量。

Sentinel采样和最终规约的payload读取均使用 `NORMAL_FIRST_VICTIM`，保留可能尚未写回内存的缓存数据。CANN 9.2.1、Ascend 950上的无发送方对照中，Host `fill_` 及全量初始化检查通过后，`NOTALLOC_DROP` 的第一遍探测仍读到Sentinel，第二遍却读到旧零值；三次实验分别有286、432、164个Packet尾值丢失。不执行探测或改用正常读取时均未发生变化。未写回的Sentinel被丢弃后，零值也会满足“与Sentinel不同”的到达条件，因此接收读取不得使用 `NOTALLOC_DROP`。此约束同时适用于Routed及Shared输入。

修复版本 `5eea229` 已通过 EP16及EP32、BS256、MTE、balanced 路由的冷启动测试，两种规模各运行两次独立进程：每次零 warmup、四轮逐轮检查，bank 顺序为0、1、0、1；EP16共128次、EP32共256次 rank 输出检查，位差异、NaN 和Routed尾值恢复错误均为0。此结果覆盖这些配置的真实远端写入可见性和跨分区复用。实验范围和证据见[正确性定位记录](../megamoe/combine-sentinel-cache-correctness-2026-12-16.md)，另已完成[EP16性能复测和profiling](../megamoe/combine-sentinel-cachefix-ep16-performance-2026-12-16.md)。

## 4. Combine Push

继续由 `kLinear2Ready` 驱动GMM2完成M-block的发送。读取 `src_metadata` 定位源Rank和Token Slot，在原有目标偏移上加当前分区偏移。

- MTE路径直接搬运原始BF16行到目标分区。
- URMA v0路径使用当前分区的注册VA，沿用现有WQE批量提交、SQ/CQ窗口和回收机制。
- 保留本地 `kCombineSent` 和发送退休条件以保护GMM2输出ring buffer的复用。
- 删除Sentinel模式下跨Rank的 `combine_ready_prefix` 数据到达发布，包括LL1最终完成标记。发送侧Payload覆盖目标Sentinel，接收侧自行检测。

## 5. Combine Reduce

### 5.1 Token批量检测

以单个Token为一次检测任务，根据当前路由确定有效Slot位图。未完成Slot的每个512B Packet尾部按2B采样，每份采样占用32B对齐的UB记录。读完成后，SIMD VF只比较记录低16位，并在有效Packet范围内归约仍含Sentinel的数量；Scalar每个Slot读取一个计数，以零表示该Slot就绪。当前接收布局为带空洞的 Token-major，仍分别提交各有效Slot的Gather，再集中执行检测；合并TopK探测搬运属于下一步优化。

Packet尾部2B与Sentinel不同表示该512B Packet到达，Slot的20个Packet全部就绪表示该Slot可消费，Token的全部有效TopK Slot就绪且本地Shared输出满足 `kLinear2Ready` 后即可执行Reduce。

| 逻辑检测范围 | 采样量 |
| --- | ---: |
| 一个Packet | 2B |
| 一个Slot（H5120） | 40B |
| 一个Token（TopK6） | 240B |

### 5.2 Token独立调度

沿用 `CombineReduceState` 的Token归属与轮询。为待处理Token维护有效Slot和已就绪Slot位图，后续只检测未就绪Slot。全部有效Slot和Shared就绪后，启动该Token内部的route输入双buffer流水。为防止已恢复Sentinel的Slot被重复检测，已消费状态必须保留至该Token完成。

```mermaid
flowchart TD
    A[选择待处理Token] --> B[批量检测未就绪有效Slot的2B Sentinel]
    B --> C[更新Slot就绪位图]
    C --> D{当前Token所有有效Slot及Shared就绪?}
    D -->|否| E[检查其他待处理Token]
    E --> A
    D -->|是| F[MTE2加载Payload至UB]
    F --> G[FP32按原Slot顺序累加]
    F --> H[MTE2读取完成后MTE3恢复Sentinel]
    G --> I[转换BF16并写出Token]
    H --> J[记录Token完成]
    I --> J
```

例如BS20时，如果Token0～12及Token19的所有有效Slot已经到齐，则这些Token可分别进入Reduce。Token13～18随各自Slot到达进度继续轮询。

无效路由跳过检测和恢复。Shared Expert输出继续使用本地 `kLinear2Ready`，其地址随本轮分区切换。

### 5.3 最终规约的UB与流水

参考TileXR memory combine的输入队列、FP32累加区及单输出区，用现有C API和定向事件管理所有权。BF16转换与累加融合在同一VF中，转换结果直接在寄存器中参与Add，不再写入整行FP32临时区。H5120时，BF16输入A/B各10KiB、FP32累加区20KiB、BF16输出区10KiB，共50KiB，另保留约9.875KiB的哨兵scratch。当前规约没有乘法操作，无需乘法临时区。

Token全部就绪后，输入A/B各预取一条route，再交替消费、释放和搬入后续route。每条route的Vector计算按channel分段读取BF16，在寄存器中精确扩展为FP32，读取对应部分和并执行Add，再写回FP32累加区；有效Slot递增、Shared最后的累加顺序保持一致。全部输入累加后只转换一次BF16，存入独立输出区再由MTE3写回。每个输入buffer等待Vector读完即可复用；输出区等待MTE3读完才能覆盖。单输出区的完成等待放在下一Token计算开始前。

最终规约复用低地址UB前，退休之前的MTE3和Vector使用者。输入Full/Empty、输出Full/Empty、哨兵采样完成使用分开的定向事件；结束时收集剩余credit。哨兵恢复必须位于该Token全部payload读取完成之后。融合省去转换临时区的写入和读取，FP32中间和仍逐route写回UB，吞吐收益必须通过端到端性能测试确认。

融合版 `d6e8024` 已在EP16、BS256、MTE、balanced配置完成原版、融合前及融合后的同节点对照。三版零warmup四轮逐轮校验及profiling输出检查通过；融合版P50为95.563μs，比融合前96.975μs降低1.46%，比同批原版87.953μs仍高8.65%。配置、采样方法和三版profiling位置见[EP16性能记录](../megamoe/combine-sentinel-cachefix-ep16-performance-2026-12-16.md)。

Profiling中，`SentinelProbe`包含采样、比较、Vector归约及Scalar读取结果；`ReduceRouteLoad`和`ReduceRouteAccumulate`分别记录route搬运与计算的指令提交区间，`ReduceTail`覆盖Token规约的提交过程。这些提交区间不能直接作为硬件流水的执行时长。

## 6. 消费后恢复与跨轮复用

Token的有效Routed Slot数据完成全部GM到UB读取后，使用独立只读UB Sentinel源，批量跨步MTE3写回各Packet尾部2B。当前实现将恢复提交放在该Token规约及输出提交之后。MTE2读完成必须先于原地址恢复，所有恢复DMA必须在本轮Kernel退出前完成。

```mermaid
sequenceDiagram
    participant P as Combine Push
    participant G as 本轮GM接收区
    participant U as UB
    participant V as Vector
    P->>G: 写入原始Payload
    G->>U: 批量Gather 2B Sentinel
    U->>V: 计算Slot就绪位图
    loop 有效Slot递增，Shared最后
        G->>U: 经A/B搬入一条route
        U->>V: 转FP32并累加
    end
    Note over G,U: 所有MTE2读取已完成
    V->>U: FP32中间和转换为BF16输出
    U->>G: MTE3输出并恢复各Packet尾部2B
```

完整MegaMoE在同一Stream连续运行时，现有Dispatch的专家计数收集需要所有Rank发布本轮计数（包含零路由），Combine Push也要求Metadata Ready和GMM2数据已就绪。设计以此约束Rank间轮次差，使快Rank进入下一轮时使用另一个接收分区，而原分区再次被写入前慢Rank已经完成此前的消费和恢复。无需增加独立READY握手。

| 轮次 | 快Rank | 慢Rank |
| --- | --- | --- |
| N | Buffer A消费、恢复 | Buffer A消费中 |
| N+1 | Dispatch等待本轮跨Rank依赖，Combine使用B | 完成A恢复后进入N+1 |
| N+2 | Buffer A复用 | A已恢复 |

原有 `combine_ready_prefix` 最终等待还保护了Dispatch输入区、专家计数和Metadata等单缓冲区域。当前实现将原有 `retired.epoch` 的发布放在本卡所有读取、Sentinel恢复和控制区清理完成之后，Kernel尾部检查各Rank本轮retirement epoch，覆盖空Rank及不均衡路由。此处沿用既有轮次信息保护单缓冲区生命周期，Token到达检测和Reduce由本地Sentinel独立推进。无需单独READY消息或每轮Host barrier。硬件验证需覆盖这一跨Rank退出路径。

## 7. 修改位置

| 位置（DeepGEMM仓库内） | 改动 |
| --- | --- |
| `deep_gemm/include/deep_gemm/ep64_dispatch/layout.hpp` | Ping-Pong大小、对齐、分区地址计算 |
| `csrc/apis/mega_moe.hpp`、`csrc/backends/tilexr_dispatch.hpp` 及工作区初始化调用链 | Host/JIT布局一致性及双分区2B Sentinel首次初始化 |
| `deep_gemm/include/deep_gemm/ep64_dispatch/mega_moe.hpp` 中GMM2 Shared输出 | 本轮分区地址 |
| 同文件 `advance_combine_push()` | MTE/URMA分区寻址及移除跨RankReady Prefix发布 |
| 同文件 `advance_combine_reduce()`、`combine_reduce()` | Token批量检测、位图、消费后恢复、终止条件 |
| 同文件Kernel Cleanup | 恢复DMA退休与跨轮控制区生命周期 |
| `tests/megamoe_tilexr_dispatch.py` 和现有Full测试入口 | 同输入与原实现对拍，连续多轮和性能观察 |

## 8. 验证及验收

以PR3 Full入口验证EP16、LL1、H5120/I2304、E384、TopK6、Shared1、BF16，分别覆盖MTE和URMA v0 Combine。沿用原策略和原实现作为对照，测试过程中使用同一输入、权重和路由。

| 场景 | 验证目标 |
| --- | --- |
| 512B Packet传输 | MTE、URMA对应实际地址、对齐和接收可见性下的2B检测 |
| 2B Sentinel初始化、恢复 | 两个分区全部有效Slot的Sentinel正确，周边Payload保持完整 |
| Token乱序到达 | 同一个Token的全部有效Slot到齐后独立Reduce |
| 连续多轮同Stream Full | A/B反复复用、哨兵无残留、输出逐元素一致 |
| 不均衡路由、空Rank、无效Slot | 跨Rank进度差、生命周期及终止条件正确 |
| BS32、64、128、256、512、1024 | 覆盖不同发送批次和环形缓冲区复用 |
| 相同配置原版对拍 | BF16输出逐元素精确一致，专家计数与发送行数一致 |
| 性能采样 | Sentinel检测开销、恢复开销、首个Token Reduce时间、Combine尾部等待及整算子耗时 |

硬件验证记录固定候选提交和配置，区分功能验证和性能测量。2B实际访存指令、有效Payload数值约定、跨轮生命周期及真实性能收益均需在实现后建立对应证据。
