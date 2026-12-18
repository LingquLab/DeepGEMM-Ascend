# TileXR 通信域下的实验性 URMA WRITE Dispatch

本分支将 `urma-dispatch-fast-wqe-v1`（`25daab9`）的 Dispatch 调度移到 PR #3（`af7524d`）。沿用 TileXR 通信域、注册内存、UDMA 队列、timer 和 phase trace。使用前请重建 Host 扩展，旧版本的描述符和工作区布局不兼容。原 PR 的实测结果仅适用于原调度。

## 启动入口

安装 DeepGEMM 扩展和匹配的 TileXR 构建后，在两台主机各运行一次下列命令。`RANK` 为节点序号0或1，`WORLD_SIZE=2` 表示节点数，每节点启动8个进程。两机使用相同的 `MASTER_ADDR`、`MASTER_PORT` 和模型配置。

```bash
export WORLD_SIZE=2
# 在每台机器设置 RANK、MASTER_ADDR、MASTER_PORT。
python tests/test_mega_moe.py \
  --comm-backend tilexr --dispatch-urma-write \
  --tilexr-source <tilexr-source> --tilexr-install <tilexr-install> \
  --tilexr-domain 60 --tilexr-rounds 3 --num-processes 8 \
  --hidden 5120 --intermediate-hidden 2304 --num-experts 384 \
  --num-topk 6 --num-shared-experts 1 --num-tokens 32 \
  --activation-clamp 10 --routing balanced --low-latency 1 \
  --combine-policy urma-v0 --clock-align 0 --skip-baseline --skip-prof \
  --samples-dir <results>
```

也可使用统一入口 `scripts/launch_megamoe_ep64.sh --comm-backend tilexr --dispatch-urma-write --op-mode <mode>`，附上 `--hosts`、TileXR源码/安装路径与原入口要求的模型参数；使用 `--LL 1`、`--timer 0`、`--clock-align 0`。原有普通 TileXR MTE Dispatch 路径的通过记录不能验证本入口。

## 七种模式

`--op-mode` 默认 `full`；本文URMA路径同时显式传 `--comm-backend tilexr --dispatch-urma-write`。EP16/32/64 的 TileXR 入口默认开启 URMA Dispatch，普通 MTE 路径请传 `--no-dispatch-urma-write`，见[使用说明](pr3/README.md)。阶段选择进入JIT编译参数，跳过阶段的生产者、消费者、等待和完成通知一并调整。

| 模式 | 被测阶段 | 区间外准备与结果核对 |
| --- | --- | --- |
| `dispatch` | URMA Dispatch | full准备参考；按源rank/route排序，比较有效Dispatch数据、scale、元数据及expert counts；不执行GMM和Combine |
| `combine` | URMA Combine | full准备路由与元数据，模拟每route输出全1、shared输出0；结果必须为topk，精确检查发送行数 |
| `no-combine` | Dispatch＋GMM | 选中kernel输出区保持NaN；区间外首次组合MTE Combine，逐route送达值与最终输出精确对full，随后缓存已验证canonical参考 |
| `no-dispatch` | GMM＋Combine | full准备冻结的routed输入，区间外恢复count和Dispatched控制字；结果与full逐元素一致；Dispatch统计必须不增加 |
| `dispatch-combine` | URMA Dispatch＋URMA Combine | 模拟专家返回全1、shared输出0；同时校验Dispatch数据及Combine结果/发送行数 |
| `full` | Dispatch＋GMM＋Combine | 同输入MTE Combine精确对拍、expert counts、重复一致性、有限值及发送行数 |
| `no-dispatch-combine` | 仅GMM | 区间外准备routed输入，选中kernel跳过两种通信阶段；采用与no-combine相同的组合参考及逐轮精确比对 |

裁剪模式在每次正式调用前完成准备与JIT预热，再对被选模式单次launch记录stream event；准备full、工作区恢复、数据拷贝、控制barrier和正确性核对都在该event区间外。三轮记录用于功能调试，不作为正式性能统计。纯通信模式中的全1专家结果不代表真实GMM输出。

裁剪模式当前要求所有有效routed块都能保存在ring中；任何rank超出容量会集体明确拒绝，避免把已覆盖的数据当作有效重放输入。普通full不受这项重放限制。

统一七模式入口中，TileXR使用独立rank信息和同域Host bootstrap完成控制、expert counts与校验交换，不初始化Torch process group。原生裁剪使用已有HCCL处理验证计数。算子payload仍由选中的MTE或TileXR UDMA执行；适配内部启用communicator-owned peer-memory注册模式，TileXR持有底层分配与注册，DeepGEMM借用payload工作区。WQE在UB组装后经MTE3写入SQ，等待发布完成后敲门铃，再回收CQ。

no-combine和仅GMM不在CPU间收集所有rank的大型delivery矩阵。full准备只保留本rank真实送达参考；选中launch的event结束后，首次恢复combine-only控制、清NaN于route接收区并保留本次shared产出，再通过MTE Combine实际交付本次GMM结果。逐route数据与最终输出都零容差对拍后，才缓存按route排序的routed/shared参考供冻结窗口后续每轮清毒、精确比较。变更种子的功能调用分别准备并验证；额外Combine不属于被测阶段，也不覆盖选中kernel的timer/phase缓冲。

### Fast-WQE V3-B 调度

TileXR URMA Dispatch 默认使用 V3-B。多机启动器和测试入口在 EP32 下默认 E192，EP64 默认 E384，均为 TopK6。可传 `--num-experts 384` 复测 EP32 旧形状。各 rank 必须使用相同的本轮 BS、专家数、TopK 和版本，不能混跑旧的三批 Ready 协议。

每个 AIV1 独占一个 TileXR shared QP，范围为 `world..world+31`。同机的其他 7 个 peer 默认走 URMA WRITE，按本机循环顺序追加到跨机 peer 之后。自卡直接读本地数据。传 `--intra-node-transport mte` 时，同机 Dispatch 用 SIMT 组装 X/SF、MTE3 写目标 Inbox，写完每批再发布 Ready。机内 Combine 独立选择，默认使用 MTE 写。跨机按批次推进，同批内按原来的错位 peer 顺序发送。仅看跨机，EP32 的核 0–23 各负责一个远端 peer，EP64 的核 0–23 各负责两个、24–31 各负责一个。一个 peer 的元数据尚未发布时可以先发同批其他 peer，重试时跳过已经提交的部分。

按本轮全局平均每专家行数划分批次。平均不超过 256 行时每两个本地专家一批。超过 256 行时按专家划分，每批每来源最多取 `512 / world` 行，最后一批收齐该来源的剩余行。EP32 E192 和 EP64 E384 的 balanced 路由下，BS32/64/128/256 各有 3 批，BS512 有 6 批，BS1024 有 12 批。非均衡路由仍按来源槽号索引，批次与两个实际计算块未必一一对应。

标量核只准备行区间。256 线程 SIMT 每 16 个 lane 构造一条 WQE，直接读取路由并计算 X 和 SF 地址。两行合并为 4-SGE，单行尾部使用 2-SGE。每个非空 peer 批次以一条携带 SO、Fence 和 Completion 的 8B epoch WRITE 发布 Ready，槽号为 `src_rank * batch_count + batch`。空批不写 Ready。UB 分段不会增加 Ready。超长数据段必须提前回收 SQ 时，允许数据 WQE 带有序完成标志。

单 peer 的小包在首批不超过 4 行时尝试合并最多 3 个已就绪的连续消费批次，合并上限为 9 条 WQE、16 个 BB（1 KiB）。每个非空批次保留一条独立的 SO Ready。遇到未就绪的路由、队列水位不足或超过合并预算时，先提交已有内容。EP32 E192 Top6 均衡路由下，BS32 和 BS64 三批合计分别为 6 条 WQE / 9 BB 和 9 条 WQE / 15 BB。

首批独立提交后，发送核可先尝试首波 Pull，再继续后台发送。接收侧在同一轮、同一来源和同一消费批次内复用 Ready，小块每轮最多连续推进两块，分别发布完成。Combine 复用同一 SQ，计数从 Dispatch 提交结束处开始。

### Phase trace

在 `scripts/run_megamoe_ep64.py` 的 TileXR 命令中保留 `--comm-backend tilexr --dispatch-urma-write`。多机 EP16/32/64 选择 TileXR 后会自动打开 URMA Dispatch。原生 Timer v5 扩展了 GM 缓冲区，须从同一提交重建 C++ 扩展并使用配套的 JIT 头文件和 Python 解码器。

| 目的 | 启动器追加参数 | 产物 |
|---|---|---|
| 直接看发送、接收和 Combine | `--timer 1` | `case000_bs32/rank0000_timer.csv` 和 Perfetto JSON |
| 只抓原始 phase | `--timer 0 --dispatch-phase-trace` | `phase-trace/case000_bs32/rank0000_dispatch_phase.npy` 和元数据 JSON |
| 同一次捕获核对两套记录 | `--timer 1 --dispatch-phase-trace` | 上述两套文件 |

直接调用 worker 时，分别用 `--timer-dir <目录>` 和 `--dispatch-phase-dir <目录>` 指定输出位置。另加 `--measure-timer` 才会采集正式耗时，正式采样不写 phase，Timer 开关仍生效。跨 rank 比较建议加 `--clock-align 1`。以下事件使用 rank 本地系统计数器，1000 cycle 为 1 µs。

Perfetto 中查看 AIV1 的 `AIV_DISPATCH_WQE_BUILD`、`AIV_DISPATCH_SQ_PUBLISH`、`AIV_DISPATCH_DOORBELL`、`AIV_DISPATCH_SEND_DONE` 和 `AIV_DISPATCH_RECV_BEGIN`，再对照 AIV0 的 `AIV_DISPATCH_READY_PROBE`。CSV 追加 `phase_id`、`peer`、`batch`、`details`。每条 AIV 轨道最多 4096 条细分事件，超限时解码器报错。Combine 在实际 Issue 和块 Sync 处直接写 Timer，最终输出同步单独记录，采样不增加排空操作。

| ID | 事件 | 时间含义 | task / detail0 / detail1 | flags |
|---|---|---|---|---|
| 38 | DispatchWritePack | 标量准备区间，可能嵌套队列回收 | 起始本地专家 / 目标 peer / 行数 | 批次 |
| 42 | DispatchWriteInboxWait | 首次未命中至重试成功 | M 块 / 源 peer / Ready 槽 | 0 |
| 58 | DispatchExpertChunkPost | 首批或元数据暂停时有进展的提交 | 核 / 批次 / 新 head | 是否首批 |
| 62 | DispatchWqeBuild | UB 同步和 SIMT 构造 | 起始 SQ head / WQE 数 / BB 数 | 区间描述符数 |
| 63 | DispatchSqPublish | 构造完成至 MTE3 发布完成 | 同上 | 1 |
| 64 | DispatchDoorbell | 更新元数据并写门铃 | 原 committed head / 新 head / 累计 completion 数 | 0 |
| 65 | DispatchBatch | 每个非空批次的准备区间 | 批次 / 目标 peer / 行数 | 高 32 位为起始 head，低 32 位为结束 head（开区间） |
| 66 | DispatchReadyProbe | AIV0 在权重流水中独立采样首批 Ready | 0 / 源 peer / 命中 | 采样序号 |
| 67 | DispatchReadyHit | AIV1 首次成功检查该批来源的区间 | M 块 / 源 peer / 批次 | 源槽号 |
| 68 | DispatchSourceReady | 发送核确认源元数据可用并开始准备 | 批次 / 目标 peer / 行数 | 起始全局专家 |
| 69 | DispatchSendDone | 本核完成所有 Dispatch 提交 | 核 / 批次数 / 已提交 head | 0 |
| 70 | DispatchSendBegin | 本核首次进入发送循环 | 核 / 批次数 / 初始 head | 0 |
| 71 | DispatchRecvBegin | 本核首次尝试推进该 M 块 | M 块 / 0 / 0 | 0 |
| 72 | DispatchSourceWait | 本地源 epoch 首次未命中到重试命中，可包含其他 peer 的工作 | 批次 / 目标 peer / 首专家 | 0 |
| 76 | DispatchSetup | AIV1 启动偏移表 DMA 到队列和偏移表就绪 | 核 / rank 数 / FullMesh peer | 0 |
| 77 | DispatchRetireProbe | 首次检查及重试命中，首轮本地直接通过 | 批次 / 目标 peer / 命中 | 0 |
| 78 | DispatchPullSetup | 成功取得当前块的专家、行分工和前缀的准备区间 | M 块 / 本地专家 / 本核首行 | 块内有效行数 |
| 79 | DispatchPullRow | 成功推进该行的 Issue 起点，限双专家分批且该专家不超过 64 行 | M 块 / 源 rank / 消费批次 | Ready 状态、源槽和物理行 |

EP32 在双专家分批且单个专家不超过 64 行时，按目标 rank 和消费批次轮换接收核。核心编号与源 rank 可不同，物理行布局保持不变。对均衡来源，按条带直接计算源 rank 和槽位，每个专家的公共 Inbox 偏移只累计一次。各来源行数不同的专家仍使用逐来源前缀。

在 Perfetto 查看 `AIV_DISPATCH_PULL_ROW` 的 `peer`、`row`、`src_slot` 和 `ready`。事件 79 的 flags 从低到高分别为 16 位物理行、16 位源槽和 Ready 状态（0 自卡、1 首次命中、2 复用、3 重试命中）。同一 AIC 的 GMM1 Wait 和 Issue 数量一致且时间顺序匹配时，Timer 解码器用对应 Issue 的 `routed_tile` 标记 Wait。

无丢失的 Phase 摘要在 `dispatch_tail` 中列出收齐 32 核 Sync 的每个块。以 cycle 计，`sync_gap_cycles` 给出最后完成与第 1、16、28、31 个完成核的间隔，`max_input_wait_cycles` 为最长 AIC 输入等待。并列最后的核全部列在 `last`，其中 `sources` 只包含事件 79 记录的来源，`inbox_cycles` 是该核在该块的 Inbox 等待累计值。Ready 记录接收端的观测时刻，无法直接确定链路到达时刻。
| 73 | DispatchRecordRetry | 路由记录首次未命中到重试命中，可包含其他工作 | M 块 / 源 peer / 源槽号 | 0 |

在同一 rank 和 lane 上按 SQ head 区间关联 65、62、63、64，head 按无符号 32 位处理。门铃可以覆盖多个批次。比较首个 64 结束到最后一个 62 结束的时间和 66 的可见窗口。66 每个来源最多采 16 次，首次命中即停止，没有命中不能断言丢包。首次即命中只有上界，未命中后命中可给出观察区间。67 是消费者看到 Ready 的时刻。跨 rank 对齐需考虑校准误差。38 与 65 重叠，不能与内层耗时相加。

TileXR `--dispatch-urma-write` 下默认使用 URMA v0 Combine 和 6+2 口，显式 `--combine-policy mte` 只切换 Combine。跨机分配保持 24 个六口 QP 和 8 个两口 QP，`--urma-ports 6` 可强制全六口。其他 Dispatch 路径沿用原来的自动策略。

EP32 默认每个 rank 的 AIV1 核 0–23 各发一个跨机 peer，24–30 各负责一个机内 FullMesh 专用 QP，31 不发 Dispatch。跨机 Dispatch 和 Combine 都走 URMA 6+2，均衡路由下跨机有效载荷比为 3:1。机内 Dispatch 默认走 FullMesh，机内 Combine 默认走 MTE 写。`--intra-node-transport mte` 只改机内 Dispatch，`--intra-node-combine-transport urma` 只改机内 Combine。全量 MTE Combine 使用 `--combine-policy mte`。

请从同一提交重建 Host 扩展和 JIT 内核。默认配置的 rank 日志和结果 `transport_info` 应包含 `fast_wqe_version=4`、`intra_node_transport=urma`、`intra_node_combine_transport=mte`、`port_mode=8`。启动器校验每个 rank 的配置，同时核对 Combine 的实际 URMA 发送行数。

Timer 和 Phase 的 64、75 分别记录 Dispatch 和 Combine 当场敲门铃，flags 高 32 位为 6、2 或 1（FullMesh），低 32 位为网络 QP 编号或机内全局 peer，FullMesh QP 为 peer % 8。旧版 64 的 flags 为 0。按核和队列关联 65 的 Dispatch 行数，75 直接记录 Combine 行数。不能用门铃次数推算带宽。

## 检查范围与限制

三轮输入种子依次为0、1、0，检查输出有限值、重复输入输出一致性和独立汇总的 expert counts。URMA Combine 每轮额外运行相同输入、权重、路由及同一Dispatch实现的 MTE Combine，并进行逐元素精确对拍；同时用各source路由推导 URMA 发送行数，与实际WQE行数精确比较。该对照验证Combine，不是Dispatch独立数学参考。

该入口按每机8卡接受EP8/16/32/64、低延迟模式、BF16输出；EP8使用MTE，URMA Dispatch仍只接受EP16/32/64。新增EP8/64仅完成CPU检查，C++/设备编译与实机未测；既有设备证据仍仅覆盖相应EP16组合。timer、clock和正式event采样已接通，具体实测组合见能力矩阵。phase trace使用launcher的 `--dispatch-phase-trace` 或直接worker的 `--dispatch-phase-dir <path>`，默认关闭；额外调用导出96lane NPY及JSON，核对容量、丢失记录和被裁剪阶段的事件缺席。原始cycle保留rank-local；clock开启时附带rank0坐标映射。Host桥临时镜像TileXR的通信参数与注册信息布局，必须配合匹配版本使用；这不是稳定的跨版本ABI。

### 独立开启timer、clock和正式采样

统一launcher新增能力沿用现有开关，无需环境变量功能开关：

```bash
scripts/launch_megamoe_ep64.sh \
  --comm-backend tilexr --dispatch-urma-write --op-mode full \
  --hosts <node0> <node1> --repo <absolute-repo> \
  --env-file <absolute-env-file> --python <absolute-python> \
  --tilexr-source <absolute-tilexr-source> --tilexr-install <absolute-tilexr-install> \
  --num-tokens 32 --LL 1 --combine-policy auto \
  --timer 1 --clock-align 1 --align-mode at-first \
  --dispatch-phase-trace --measure-timer --measure-combine
```

`auto`保留原策略，EP16选MTE；要单独验证URMA队列时显式传`urma-v0`。`--timer 1`预热10次并导出第11次原生v5 GM timer；`--measure-timer`另外执行10次预热和30次正式采样，TileXR明确使用stream event，不是task PMU。准备full、工作区恢复、JIT、clock校准和sleep等待均在event之前，结果核对在event之后。`--measure-combine`仅full/no-dispatch，要求timer开启，其包络包含等待及流水重叠，不是纯网络传输时间。phase可独立开启，也可与timer共用第11次捕获；`--profile-timer`及msprof kernel CSV仍未接入。

原生timer直接写v5 GM布局，沿用解码器与CSV/Perfetto JSON。各事件边界依迁移kernel的实际阶段，不能视为旧kernel逐事件时长等价；尚未覆盖细分scheduler/final-reduce poll槽，Dispatch wait沿用已接入的早波观察点。Clock借用TileXR注册区尾部mailbox，由同域Host bootstrap交换标量。七种模式的被测阶段均为一次融合launch，仅接受at-first，在该launch之前执行，不提供kernel内部阶段屏障。every暂不支持，不启用、不测试，等待用户明确开放。

## 未支持能力的可行性

| 能力 | 可行性与改造点 | 当前状态 |
| --- | --- | --- |
| phase trace | 高：沿用迁移kernel已有的trace模板，补CLI、独立采集与产物/阶段校验 | 已接入；各模式实测范围见能力矩阵 |
| clock-align | TileXR尾部独立mailbox、借用peer映射及同域Host gather；需验证生命周期与跨机时间戳 | 已实现，上机范围见矩阵 |
| 原生逐事件GM timer | 原生v5设备GM写者、参数和阶段打点；关闭开销及导出需实测，不能用phase改名替代 | 已实现，上机范围见矩阵；部分poll细分槽未覆盖 |
| 6/6+2端点 | TileXR shared QP 按核选择，建域后核对端口数量 | 支持 |
| EP32/64 | 中：移除16p限制前，须扩Dispatch peer-owner/QP分配并避开Combine QP区，核对TileXR资源预算及多机拓扑 | 不支持 |
| 正式耗时分布 | stream event、独立10预热/30正式、逐轮rank配对、极差及最慢rank分布；三轮功能测试不能替代 | 已实现，上机范围见矩阵；不冒充task PMU |

`no-combine`调试中发现full结束后的routed/shared源工作区快照与实际消费值不一致。已保留失败与诊断记录，快照差异原因尚未确定；不宣称已定位为ring覆盖或缓存问题。正式校验使用full实际逐route送达数据和最终输出，仍保持零容差，不把内部临时区末态当作结果契约。

## 当前验证状态

- 42项 CPU 检查通过；新增URMA Combine的 native Host 扩展构建和 CANN 9.3.0、dav-3510 的 EP16 `.asc` kernel 编译通过。
- 首轮 BS32 实测：16个 TileXR UDMA 域初始化成功，进入 Dispatch kernel 后 local wait timeout，异步同步报告 `507015`。首轮未通过；退出后16卡空闲，但同步失败，不能宣称设备侧资源完整释放。
- 修正远端注册 VA，并将 SQ 发布改为 UB→MTE3，保留原始错误与收尾错误。随后 Host 的注册范围检查发现尚未启用 TileXR peer-memory 注册，已补齐该配置。
- 相同双机16卡的官方 HCCL Test（`aiv_only`，4096B，1轮预热、2轮正式、`-c 2`）退出0并输出 `check_result: success`。前一次失败由试验脚本把 `HCCL_CONNECT_TIMEOUT` 错设为30秒引起；按当前 CANN 的合法下限改为120秒后检查通过，不把参数错误归因于机器通信故障。
- 先前MTE Combine版本的 BS32、H5120/I2304、E384/topk6/shared1、balanced、LL1、BF16、clock关闭：两节点退出0，16份rank结果均完成三轮，有限值、重复一致性、expert counts和正常收尾检查通过；前后16卡空闲，未触发外层超时强杀。
- 新URMA Combine候选 `0076e67` 在双机16p、BS32完成3轮：两节点退出0，16份rank结果均通过MTE Combine逐元素精确对拍、有限值、重复一致性和expert counts检查。每rank跨机URMA发送96行，与路由推导精确一致；前后16卡空闲，无外层强杀。运行标识 `dispatch16-20261207-145357`，紧凑核对结果保存为该运行的 `validated-full.json`。这是功能验证，无性能结论。
- 五裁剪模式均已完成16p功能验证，六模式trace kernel编译通过，五模式phase trace由候选 `3ef3b5b` 实测通过；no-combine及full由 `5e18c35` 通过原始launcher、16rank×3轮及额外phase trace，前后16卡idle。此前占用、对拍及控制器导入失败记录保留在能力矩阵，不据此宣称任意模型/BS组合都已测试。
- `9f3ab4a` 的URMA full已补测balanced BS64/128/256/512/1024及uniform/skew BS32，各16rank×3轮、MTE精确对照和发送行数核对通过、后查idle。大BS裁剪模式尚未测试。
- `5e18c35` 在24/27补测原始launcher的六模式auto：每模式16rank×3轮及额外phase trace均通过，汇总实际Combine后端均为MTE，未固定URMA v0；各次前后16卡idle，本轮lease已退出。独立20项CPU回归和审阅通过。固定候选、入口与远端产物路径见[紧凑验证记录](megamoe/results/tilexr-op-modes-16p-validation.json)。
- 完整状态与固定候选见[能力矩阵](megamoe-capabilities.md)。PR保持草稿，内部源区末态快照差异仍未归因；当前只有功能验证，无正式性能结论。

迁移来源为原 fork PR16 的独立 Dispatch 提交；原生 EP64 Hcomm 路径说明见 [URMA WRITE Dispatch](ep64-urma-dispatch.md)。
