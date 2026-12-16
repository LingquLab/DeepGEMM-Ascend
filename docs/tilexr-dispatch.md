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

`--op-mode` 默认 `full`；本文URMA路径同时显式传 `--comm-backend tilexr --dispatch-urma-write`。普通MTE路径省略Dispatch开关，见[使用说明](pr3/README.md)。阶段选择进入JIT编译参数，跳过阶段的生产者、消费者、等待和完成通知一并调整。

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

### Fast-WQE 调度

每个 AIV1 独占一个 TileXR shared QP，范围为 `world..world+31`。同机通过 MTE 读取，跨机先发每个 peer 的前两个非空数据包，再按本地专家序号和发送 lane 发其余包。每包最多 16 行，X 直接引用输入，单行 scale 直接发送，多行 scale 由 SIMT 打包。每批先提交数据，再集中发送 8 字节的 epoch 通知，批尾请求一次有序完成。接收侧确认当前 epoch 后才能消费对应数据。接收行顺序由下述 `DG_DISPATCH_SOURCE_CONTIGUOUS` 选择。

Dispatch 完成提交后，同一核可以在同一条 SQ 继续提交 Combine。Combine 行数从两阶段交界处开始计数。队列按 TileXR 的 SQ 进度回收。phase trace 中的 `DispatchWritePack` 记录每包准备，`DispatchExpertChunkPost` 记录每批发布，`DispatchWriteInboxWait` 记录到达等待。裁剪掉 Dispatch 的模式不发这些事件。

### 按源顺序整理接收行

完整算子的 TileXR fast-WQE 接收路径默认按源 rank、slot 顺序排列同一专家的目标行，每个 AIV1 负责连续8行，沿用逐行 DMA 与32核完成发布。重建 Host 扩展后，可用 `DG_DISPATCH_SOURCE_CONTIGUOUS=0` 对照原有行置换和跨步行归属；所有 rank 使用相同设置。布局、边界与验证方法见[按源顺序整理 Dispatch 输入](megamoe/dispatch-source-order.md)。

### 接收端分阶段打点

只关注输入已到达后的搬运与发布时，可使用[单卡 microbenchmark](megamoe/dispatch-recv-ready.md)，无需 URMA 通信域。

沿用 `--dispatch-phase-trace`（launcher）或 `--dispatch-phase-dir <path>`（worker），不新增同步或功能开关。新增事件只在 phase trace kernel 中记录；关闭 phase 时，timer-only 和普通 kernel 不执行新增的读钟、记录与计数。原生 v4 GM timer 的协议和事件保持不变。

| 事件 | 边界与参数 |
| --- | --- |
| `DispatchRecvBlock`（62） | 本核取得有效 M-block 后首次进入接收，到本核提交完成进度并记录原有 DispatchSync；跨调度轮次。参数为 block、expert、本核行数、valid_m。无有效行的核仍记录完成发布。 |
| `DispatchWriteInboxWait`（已有42） | 首次发现所需 packet 的 epoch 不匹配，到观察到当前 epoch；期间可返回调度器执行其他工作，不是纯忙等或纯网络时延。 |
| `DispatchRecvCopyIssue`（63） | packet 已就绪后，UB 槽位等待、X/scale 的 MTE2/MTE3 提交及路由信息保存。参数为 block、source_rank、source_slot、目标 m_row；不表示全部 DMA 已完成。 |
| `DispatchRecvPayloadDrain`（64） | 发布前已有的 DDR barrier 和 MTE3 同步，不插入额外排空。 |
| `DispatchRecvPublishIssue`（65） | 排空结束到完成计数原子操作提交；不是该原子操作对所有 AIC 可见的时刻。 |

采集后用 CPU 工具将单个 rank 的原始 NPY 转为 Perfetto 和汇总。依赖 NumPy，不需要 torch、CANN 或 NPU：

```bash
python3 tests/megamoe_dispatch_recv_trace.py \
  <phase-dir>/case001_bs32/rank0000_dispatch_phase.npy --rank 0
```

同目录生成 `rank0000_dispatch_phase.recv.perfetto.json` 和 `.recv.summary.json`。Perfetto 每核分开显示 block 包络、inbox 等待、copy issue、payload drain、publish issue，以及 AIC 的输入等待和首个 GMM1 加载/矩阵提交。NPY 同名 JSON 中的 clock alignment（如有）会用于 Perfetto 映射；汇总保留原始 rank-local cycle。

汇总按 M-block 列出32核的行数、各段时间、未归属时间、最后一个 publish **提交**的核及提交时间差，并关联该 block 的 AIC 输入等待。等待包络可能包含其他有效工作；各段按区间并集计算覆盖，不能将等待包络当作网络时间或把其他时间当作硬件空闲。缺少核时标记 incomplete；有丢失记录、错误行数或无效时间戳时拒绝生成耗时归因。旧 trace 没有事件62，需使用本版头文件重建 JIT kernel 重新采集。

细分 phase 写入会扰动耗时。使用独立 trace launch 定位候选瓶颈；比较优化收益时关闭 phase，保持输入、路由、timer、clock 与预热/采样口径一致，用正式 stream-event 分布验证。当前代码准备不代表已经取得设备性能提升。

`--combine-policy auto` 调用原有 `select_pod_union_flash_policy`，保留原来按EP/模型/BS选择的逻辑，当前EP16自动选择MTE。显式 `urma-v0` 才强制URMA v0，显式 `mte` 强制MTE。原策略选中尚未适配的POD Union/V5时明确拒绝，不能静默替换成URMA v0。`--urma-ports` 暂只支持默认 `auto`，不提供PR2原生端点的6/6+2选择。

## 检查范围与限制

三轮输入种子依次为0、1、0，检查输出有限值、重复输入输出一致性和独立汇总的 expert counts。URMA Combine 每轮额外运行相同输入、权重、路由及同一Dispatch实现的 MTE Combine，并进行逐元素精确对拍；同时用各source路由推导跨机发送行数，与实际WQE行数精确比较。该对照验证Combine，不是Dispatch独立数学参考。

该入口按每机8卡接受EP8/16/64、低延迟模式、BF16输出；EP8使用MTE，URMA Dispatch仍只接受EP16/64。新增EP8/64仅完成CPU检查，C++/设备编译与实机未测；既有设备证据仍仅覆盖相应EP16组合。timer、clock和正式event采样已接通，具体实测组合见能力矩阵。phase trace使用launcher的 `--dispatch-phase-trace` 或直接worker的 `--dispatch-phase-dir <path>`，默认关闭；额外调用导出96lane NPY及JSON，核对容量、丢失记录和被裁剪阶段的事件缺席。原始cycle保留rank-local；clock开启时附带rank0坐标映射。Host桥临时镜像TileXR的通信参数与注册信息布局，必须配合匹配版本使用；这不是稳定的跨版本ABI。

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

`auto`保留原策略，EP16选MTE；要单独验证URMA队列时显式传`urma-v0`。`--timer 1`预热10次并导出第11次原生v4 GM timer；`--measure-timer`另外执行10次预热和30次正式采样，TileXR明确使用stream event，不是task PMU。准备full、工作区恢复、JIT、clock校准和sleep等待均在event之前，结果核对在event之后。`--measure-combine`仅full/no-dispatch，要求timer开启，其包络包含等待及流水重叠，不是纯网络传输时间。phase可独立开启，也可与timer共用第11次捕获；`--profile-timer`及msprof kernel CSV仍未接入。

原生timer直接写v4 GM布局，沿用解码器与CSV/Perfetto JSON。各事件边界依迁移kernel的实际阶段，不能视为旧kernel逐事件时长等价；尚未覆盖细分scheduler/final-reduce poll槽，Dispatch wait沿用已接入的早波观察点。Clock借用TileXR注册区尾部mailbox，由同域Host bootstrap交换标量。七种模式的被测阶段均为一次融合launch，仅接受at-first，在该launch之前执行，不提供kernel内部阶段屏障。every暂不支持，不启用、不测试，等待用户明确开放。

## 未支持能力的可行性

| 能力 | 可行性与改造点 | 当前状态 |
| --- | --- | --- |
| phase trace | 高：沿用迁移kernel已有的trace模板，补CLI、独立采集与产物/阶段校验 | 已接入；各模式实测范围见能力矩阵 |
| clock-align | TileXR尾部独立mailbox、借用peer映射及同域Host gather；需验证生命周期与跨机时间戳 | 已实现，上机范围见矩阵 |
| 原生逐事件GM timer | 原生v4设备GM写者、参数和阶段打点；关闭开销及导出需实测，不能用phase改名替代 | 已实现，上机范围见矩阵；部分poll细分槽未覆盖 |
| 6/6+2端点 | 中：需要TileXR明确提供端点选择及匹配的队列/注册资源，不能直接套用Hcomm端点参数 | 不支持 |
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
