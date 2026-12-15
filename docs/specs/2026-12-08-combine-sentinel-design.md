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

在 `deep_gemm/include/deep_gemm/ep64_dispatch/layout.hpp` 将当前Slot-major `combine_input` 扩展为两个分区。

```text
combine_input[2][TopK + SharedSlot][MaxTokens][Hidden]
bank = round % 2
row  = slot * MaxTokens + token
byte_offset = bank * bank_bytes + row * Hidden * sizeof(bfloat16_t)
```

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

## 4. Combine Push

继续由 `kLinear2Ready` 驱动GMM2完成M-block的发送。读取 `src_metadata` 定位源Rank和Token Slot，在原有目标偏移上加当前分区偏移。

- MTE路径直接搬运原始BF16行到目标分区。
- URMA v0路径使用当前分区的注册VA，沿用现有WQE批量提交、SQ/CQ窗口和回收机制。
- 保留本地 `kCombineSent` 和发送退休条件以保护GMM2输出ring buffer的复用。
- 删除Sentinel模式下跨Rank的 `combine_ready_prefix` 数据到达发布，包括LL1最终完成标记。发送侧Payload覆盖目标Sentinel，接收侧自行检测。

## 5. Combine Reduce

128B到达检测候选：四机EP32、BS256、MTE的首轮逐元素检查发现，原512B尾部检测可能通过，而同一512B区域的前384B仍为初始化NaN。Kernel结束后源GM已完整，输出则保留坏值；未启用route预加载的原Sentinel也出现同样现象。因此不能把512B尾部变化直接当作整块512B可消费的证明。候选将2B采样与恢复间隔一并改为128B，保留工作区布局、发送代码和同步链。H5120每route检查80个尾部，TopK6逻辑采样量960B。此候选仍须完成冷启动、双bank复用及跨轮完整性验证；128B粒度的硬件合同尚未由该现象单独证明，不能据此宣布根因已关闭。

### 5.1 Token批量检测

以单个Token为一次检测任务，根据当前路由确定有效Slot位图。未完成Slot的每个512B Packet尾部按2B采样，连续提交跨步Gather，在读完成后通过一次批量SIMD VF按位比较并生成Slot就绪位图。每个Token内的Slot地址遵循现有Slot-major布局，因此可对各有效Slot分别提交Gather，再集中执行检测。

Packet尾部2B与Sentinel不同表示该512B Packet到达，Slot的20个Packet全部就绪表示该Slot可消费，Token的全部有效TopK Slot就绪且本地Shared输出满足 `kLinear2Ready` 后即可执行Reduce。

| 逻辑检测范围 | 采样量 |
| --- | ---: |
| 一个Packet | 2B |
| 一个Slot（H5120） | 40B |
| 一个Token（TopK6） | 240B |

### 5.2 Token独立调度

沿用 `CombineReduceState` 的Token归属与轮询。为待处理Token维护有效Slot和已就绪Slot位图，后续只检测未就绪Slot。为防止已恢复Sentinel的Slot被重复检测，已消费状态必须保留至该Token完成。

Route预加载复用现有两个Payload UB Stage。每个Stage驻留一个Token，分别记录Token编号及已提交Payload搬运的Slot位图；Slot的全部Packet到达后即可加载该Slot的完整Hidden行，不等待其他Slot。UB行号由有效Slot的原始编号决定，Shared排在最后，FP32累加顺序不随到达顺序变化。

最多一个未齐Token可以占用Stage，另一个Stage留给已齐Token绕过等待。已齐TokenReduce后释放描述符；下次分配该Stage前仍须消费原有MTE3→MTE2 Empty Credit，确保前次输出已读完UB。所有Token保留各自的到达位图，但只有驻留的两个Token具有Payload缓存。

采样仍使用一份Scratch，同步执行MTE2→V→S。此改动不增加异步探测或第二份采样缓存。Payload的“已提交”位图不代表DMA完成，Reduce沿用MTE2→V依赖；恢复Sentinel前也必须经过此依赖。

```mermaid
flowchart TD
    A[选择待处理Token] --> B[批量检测未就绪有效Slot的2B Sentinel]
    B --> C[更新Slot就绪位图]
    C --> D{有可分配的Payload Stage?}
    D -->|否| E[检查其他待处理Token]
    E --> A
    D -->|是| F[MTE2加载已到达且未加载的Slot]
    F --> K{全部有效Slot及Shared已加载?}
    K -->|否| E
    K -->|是| G[等待MTE2后按原Slot顺序FP32累加]
    G --> H[MTE3恢复Sentinel]
    G --> I[转换BF16并写出Token]
    H --> J[记录Token完成]
    I --> J
```

例如同一AIV拥有Token0、64、128、192时，Token0的Slot0已到可先放入Stage A。Token64未齐时不会占满Stage B；Token128若全部就绪，则使用Stage B完成Reduce。轮询再次访问Token0时只加载新增就绪Slot，全部输入齐备后才执行Reduce。

无效路由跳过检测和恢复。Shared Expert输出继续使用本地 `kLinear2Ready`，其地址随本轮分区切换。

## 6. 消费后恢复与跨轮复用

Token的有效Routed Slot数据完成全部GM到UB读取后，使用独立只读UB Sentinel源，批量跨步MTE3写回各Packet尾部2B。参考TileXR的消费后恢复设计，恢复可以与UB内FP32 Reduce重叠。MTE2读完成必须先于原地址恢复，所有恢复DMA必须在本轮Kernel退出前完成。

```mermaid
sequenceDiagram
    participant P as Combine Push
    participant G as 本轮GM接收区
    participant U as UB
    participant V as Vector
    P->>G: 写入原始Payload
    G->>U: 批量Gather 2B Sentinel
    U->>V: 计算Slot就绪位图
    G->>U: 加载Token有效Payload
    Note over G,U: 所有MTE2读取已完成
    par Reduce
        U->>V: FP32累加及BF16输出
    and 恢复
        U->>G: MTE3恢复各Packet尾部2B
    end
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
| Route部分到达、Shared延迟 | 已到Slot只加载一次；未齐Token最多驻留一个Stage；已齐Token可绕过；固定累加顺序 |
| 连续多轮同Stream Full | A/B反复复用、哨兵无残留、输出逐元素一致 |
| 不均衡路由、空Rank、无效Slot | 跨Rank进度差、生命周期及终止条件正确 |
| BS32、64、128、256、512、1024 | 覆盖不同发送批次和环形缓冲区复用 |
| 相同配置原版对拍 | BF16输出逐元素精确一致，专家计数与发送行数一致 |
| 性能采样 | Sentinel检测开销、恢复开销、首个Token Reduce时间、Combine尾部等待及整算子耗时 |

硬件验证记录固定候选提交和配置，区分功能验证和性能测量。2B实际访存指令、有效Payload数值约定、跨轮生命周期及真实性能收益均需在实现后建立对应证据。
