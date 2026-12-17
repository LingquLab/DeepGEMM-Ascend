# Sentinel EP16 性能与 profiling（2026-12-16）

本页记录缓存修复、Cast与累加融合、TileXR改造前旧版，以及token-major第一步的EP16、BS256、MTE、balanced性能复测，并追加2026-12-17的三版push-only诊断。完整Combine测试中，token-major候选 `0d16941` 的P50为114.378μs，比同批融合版基线 `d6e8024` 的95.475μs高19.80%；两版冷启动和profiling输出检查通过。用户随后指出同一AIV所负责的四个token仍不连续，当前第一步暂按存在问题处理，不能作为已成功完成的优化继续推进。

最新三版push-only重测已完成：PR3、d6、token-major的P50分别为81.171、80.118、100.708μs，token-major比同批d6高25.70%。每版使用一个独立EP16进程组，10轮warmup、30轮计时，每轮取16个rank的最大延迟。关闭reduce、探测及restore后回退仍存在；该结果不能单独证明具体缓存或HBM机制。各批数据和范围分别记录如下。

随后完成同一二进制、同一workspace的ABBA性能对照：A（slot-major目标行）P50为79.951μs，B（token-major目标行）为100.617μs。30个配对block中B全部更慢，block配对差值的中位数为20.492μs、相对差值的中位数为25.63%。两种布局及两个节点的原生二进制SHA256一致；profiling安排在性能结果回传之后，当前待采集。

此前补测的旧版 `6d29938` P50为90.082μs，比同批原版88.057μs高2.30%；旧版冷启动校验失败，warmup后的profiling最终轮输出检查通过，其历史记录保留在下文。

此前三版对照中，Cast与累加融合版 `d6e8024` 的P50为95.563μs，比融合前 `5eea229` 的96.975μs降低1.46%；同批原版为87.953μs，融合版延迟仍高8.65%。这三版独立正确性检查和profiling输出检查均通过，48对rank BIN/JSON已保存在绿区工作目录。各批次的配置、校验范围和结果分别保留在下文。

## 固定代码与配置

- 原版：`2e382568da63fe28f45f4397949465a0d20980e1`。
- Sentinel修复版：`5eea22992428c920b7a62dde1afab853c5a47486`。复用此前正确性验证的固定源码及扩展；no sync分支在测试发起时的 `51c4b78` 仅比该提交增加文档，原生kernel一致。
- 节点67、68，各8张NPU；EP16、BS256、H5120、I2304、E384、TopK6、Shared1、BF16、LL1 combine-only，balanced路由，每个专家64行。
- Benchmark SHA256：`f87bcd4e9d064c07afcba28e09dde60a811ee3ee5ef11e08334ff4cbaefa9b2d`，与此前EP16配置一致。

任务 `pod2-cachefix-ep16-perf1216`、iteration 1 完成全部10个用例；调度前检查两台节点的16张卡均空闲。原生kernel保持固定源码内容，本次没有修改代码或启动32p测试。

## 测量方法与结果

先各运行一次独立正确性用例：零warmup、四轮逐轮检查，两版共128次rank检查通过。Sentinel的bank顺序为0、1、0、1。

随后各采集一次profiling：两轮warmup、一轮正式采集，最后一轮全部rank输出检查通过。性能测量另开进程，每版运行三次，每次10轮warmup、30轮计时，关闭phase trace及计时轮的输出回读检查。性能用例按原版/修复版、修复版/原版、原版/修复版交替执行。

每个计时轮取16个rank的最大延迟作为一个样本；每版合计90个样本，表中P50/P95由这些样本计算。

| 版本 | P50（μs） | P95（μs） | 三次独立运行的P50（μs） |
| --- | ---: | ---: | --- |
| 原版 `2e38256` | 87.325 | 110.435 | 87.263 / 87.401 / 87.349 |
| 修复版 `5eea229` | 96.253 | 118.500 | 96.273 / 96.270 / 96.197 |

修复版P50增加8.929μs（10.22%），P95增加8.065μs（7.30%）。该结果衡量当前Sentinel整体实现相对原版的延迟差异，包含Sentinel检测和TileXR式UB流水等实现差异。

## 绿区文件

根目录：`D:\1-code\261209_mega\profiling\1216_cachefix_ep16`。

- 原版profiling：`bs256_mte_org`。
- 修复版profiling：`bs256_mte_sentinel`。
- 每个目录包含 `rank00` 至 `rank15` 的16对BIN/JSON，两版合计32个BIN和32个JSON。
- `summary.json`、`REPORT.md` 保存汇总，`raw\export01` 保存两组profiling及六组性能用例的原始记录和源码元数据。

两组profiling均完整、无丢失记录。Edge对两版rank0和rank15共四份文件的导入抽检通过，显示32条AIC和64条AIV轨道，按核编号递增排序。结束时节点67、68全部NPU空闲，临时镜像挂载均为0。

## Cast与累加融合后的三版复测

任务 `pod2-castfuse-ep16-1216`、iteration 1，在节点66、67完成全部15个用例。只运行EP16，EP32继续暂停。三版均在同一对空闲节点上运行，保持H5120、I2304、E384、TopK6、Shared1、BF16、LL1 combine-only、MTE、balanced及每个专家64行一致；benchmark SHA256仍为 `f87bcd4e9d064c07afcba28e09dde60a811ee3ee5ef11e08334ff4cbaefa9b2d`。

固定源码：原版 `2e382568da63fe28f45f4397949465a0d20980e1`，融合前 `5eea22992428c920b7a62dde1afab853c5a47486`，融合后 `d6e8024294c9ea7f702bd06a7931bb9e490e447d`。融合版已推送至 `codex/megamoe-combine-sentinel-nosync`；原生kernel相对融合前仅修改 `sentinel_reduce.hpp`。

融合版删除整行FP32转换buffer，在寄存器中精确扩展BF16后直接更新FP32累加buffer，减少一次转换临时区的写入和读取。H5120的规约UB由70KiB降至50KiB，哨兵scratch另计。保留两份BF16输入buffer、固定route顺序、Shared最后累加、最终BF16舍入和缓存读取策略。

三版各完成零warmup、四轮逐轮正确性检查，共192次rank输出检查通过；两种Sentinel的bank顺序均为0、1、0、1。三版各采集一次profiling，使用两轮warmup、一轮正式采集，最后一轮的48次rank输出检查全部通过。

性能测量关闭phase trace和输出回读检查，每版三次独立进程、每次10轮warmup及30轮计时，每轮沿用时钟对齐。三次顺序分别为原版/融合前/融合后、融合前/融合后/原版、融合后/原版/融合前。每轮取16个rank的最大延迟，每版共90个样本。

| 版本 | P50（μs） | P95（μs） | 三次独立运行的P50（μs） |
| --- | ---: | ---: | --- |
| 原版 `2e38256` | 87.953 | 107.952 | 87.942 / 87.798 / 88.236 |
| 融合前 `5eea229` | 96.975 | 119.985 | 96.614 / 97.220 / 96.778 |
| 融合后 `d6e8024` | 95.563 | 117.481 | 95.534 / 95.660 / 95.414 |

融合后相对融合前P50减少1.412μs（1.46%），相对同批原版仍增加7.610μs（8.65%）。这是本次同节点轮换测量的端到端Combine耗时，尚未分解各硬件流水的执行时间，也不将不同节点批次的历史数值直接相减。

本次绿区根目录：`D:\1-code\261209_mega\profiling\1216_castfuse_ep16`。

- 原版：`bs256_mte_org`。
- 融合前：`bs256_mte_sentinel`。
- 融合后：`bs256_mte_fused`。
- 每个目录包含rank00至rank15的16对BIN/JSON，三版合计48个BIN和48个JSON。
- `summary.json`保存三版性能、各次运行及比较结果，`REPORT.md`保存说明，`raw\export01`保存三组profiling和九组性能用例的原始记录及源码元数据。

三组profiling均完整、无丢失记录；Edge对各版本rank0和rank15共六份文件的导入抽检通过，显示32条AIC及64条AIV轨道，编号递增。测试结束时节点66、67全部NPU空闲，临时镜像挂载均为0。

## TileXR改造前旧版 `6d29938` 复测

在节点66、67，各使用8张NPU，复测原版 `2e382568da63fe28f45f4397949465a0d20980e1` 与旧Sentinel `6d2993886ed248f7c0425550a989406ffdb8d777`。配置仍为EP16、BS256、H5120、I2304、E384、TopK6、Shared1、BF16、LL1 combine-only、MTE、balanced，每个专家64行；benchmark SHA256保持 `f87bcd4e9d064c07afcba28e09dde60a811ee3ee5ef11e08334ff4cbaefa9b2d`。

旧版 `6d29938` 位于TileXR式规约改造 `c6b9053` 之前，也未包含后续缓存策略修复或Cast+Add融合。该版本的Sentinel路径等待Token全部有效route就绪后才搬运payload；部分route提前预加载属于另一个实验提交 `e0de0a3`，本次未测试该实验版。两版原生kernel均保持固定提交的源码，本次按用户要求只记录历史性能与校验问题，未修改旧版实现，也未启动EP32测试。

### 校验记录与测量范围

任务 `pod2-oldsentinel-ep16-1216`、iteration 2 首先运行独立冷启动校验，配置为零warmup、计划四轮逐轮检查。原版通过；旧Sentinel在第一轮（iteration 0、bank 0）失败：rank 10有254个输出元素与参考值的BF16位模式不同，其中192个为NaN，Routed尾值恢复错误为0。本次保留该失败，不将后续warm结果作为冷启动通过的证据。

iteration 3 单独完成两组profiling和六组性能用例。两组profiling各使用两轮warmup、一轮正式采集，最终轮共32次rank输出检查通过。性能用例关闭phase trace和输出回读检查，每版运行三次独立进程，每次10轮warmup、30轮计时；每轮沿用同一benchmark的时钟对齐。三次顺序分别为原版/旧Sentinel、旧Sentinel/原版、原版/旧Sentinel。每个计时轮取16个rank的最大延迟，每版共90个样本。

### 性能结果

| 版本 | P50（μs） | P95（μs） | 三次独立运行的P50（μs） |
| --- | ---: | ---: | --- |
| 原版 `2e38256` | 88.057 | 109.588 | 87.831 / 88.304 / 88.186 |
| TileXR改造前旧Sentinel `6d29938` | 90.082 | 112.569 | 90.054 / 90.118 / 90.071 |

旧Sentinel相对本批原版P50增加2.025μs（2.30%），P95增加2.981μs（2.72%）。以上是warmup后、关闭profiling的性能结果；旧版冷启动正确性仍为FAIL。与前文缓存修复版、融合版的数值属于不同测量批次，应分别参考各批原版基线，不直接用跨批次差值归因某项优化。

### 绿区profiling与原始记录

根目录：`D:\1-code\261209_mega\profiling\1216_oldsentinel_ep16`。

- 原版profiling：`bs256_mte_org`。
- 旧Sentinel profiling：`bs256_mte_sentinel`。
- 每个目录包含rank00至rank15的16对BIN/JSON，两版合计32个BIN和32个JSON；完整性检查通过，无丢失记录。
- `summary.json`保存两版性能、各次运行、profiling路径及冷启动失败状态；`REPORT.md`保存测量说明。
- `raw\export01`保存两组profiling和六组性能用例的原始记录及源码元数据；`warm-progress.json`保存这八个用例的进度。
- `cold-validation-status.json`保存冷启动失败摘要，原始失败结果保留于 `/home/cyj/combine32-compare/oldsentinel1216/ep16/reports/run01/sentinel-16p-bs256-tilexr1216-oldsentinel-r0-correctness-mte-results.json`。

Edge对两版rank0和rank15共四份文件的导入抽检通过，显示32条AIC及64条AIV轨道，编号递增。采集结束时节点66、67全部NPU空闲，临时镜像挂载均为0。

## Token-major第一步：接收GM布局对照

本轮只实施五点方案中的第一点，候选提交为 `0d169414b9e080b3e9e487da66ee4caf33557dc7`，分支为 `codex/megamoe-combine-sentinel-nosync-token-major`。基线为当前Cast+Add融合版 `d6e8024294c9ea7f702bd06a7931bb9e490e447d`。

候选将Sentinel Routed接收行改为 `[MaxTokens][TopK][H]`，Shared保留独立连续后缀。Workspace统一计算Metadata生成、Shared输出、探测、规约和恢复的行地址；Push仍按Metadata提供的目标行号发送。非Sentinel布局保持原实现，UB与事件、输入buffer粒度、探测及恢复的搬运次数、缓存策略、AIV分工和累加顺序均未改变。第二至第五点尚未实施。

### 固定配置与校验

任务 `pod2-tokenmajor-step1-ep16-1216`、iteration 1完成四节点构建及导入，并在节点66、67完成两版共10个用例。候选四机扩展SHA256均为 `be37e35cf5c5a8f12eda83d145f90d2d88a018a2fe91dcc87f6f83899a81e231`；原生kernel源码与候选提交一致。

配置为EP16、BS256、H5120、I2304、E384、TopK6、Shared1、BF16、LL1 combine-only、MTE、balanced，每个专家64行。两版使用同一份适配后的benchmark，SHA256为 `2a70477bd114ca0c770695893f7513f5001eb0e7cf100d8aa23344fb7d889bcb`。适配基于此前EP16配方 `f87bcd4e...`，仅调整准备阶段的source metadata及逻辑Routed回读视图，并记录实际接收布局；计时区内的launch保持原实现。基线按slot-major准备，候选按token-major准备，逐rank记录均检查布局与版本一致。

两版各完成零warmup、四轮逐轮输出位比较、NaN及Routed尾值恢复检查，bank顺序均为0、1、0、1，共128次rank检查通过。两组profiling各使用两轮warmup、一轮正式采集，最终轮共32次rank输出检查通过。

蓝区原生layout头文件的CPU属性检查通过，覆盖Routed行唯一性、范围、两bank容量、Shared连续性及非Sentinel兼容；计时CPU回归11项和no-dispatch CPU回归5项通过。另一个TileXR CPU测试集合中一项因蓝区缺少NumPy报依赖错误。绿区实际profiling完整性及Edge导入检查通过。

本轮硬件验证范围是Combine-only MTE；benchmark直接准备source metadata与Shared值，未运行完整MoE的Dispatch Metadata生产、Shared FIX生产或URMA调用。相关地址调用已统一到同一Workspace函数并经源码复核，但不能将本轮结果扩展为这些路径的运行验证。

### 性能结果与保留判断

关闭phase trace及计时轮输出回读，每版三次独立进程，每次10轮warmup、30轮计时，每轮沿用时钟对齐。执行顺序为基线/候选、候选/基线、基线/候选。每轮取16个rank的最大延迟，每版共90个样本。

| 版本 | 接收布局 | P50（μs） | P95（μs） | 三次独立运行的P50（μs） |
| --- | --- | ---: | ---: | --- |
| 融合版基线 `d6e8024` | slot-major | 95.475 | 101.859 | 95.537 / 95.497 / 95.457 |
| 第一步候选 `0d16941` | token-major | 114.378 | 127.858 | 114.323 / 114.460 / 114.351 |

候选P50增加18.903μs（19.80%），P95增加25.999μs（25.53%）。三次独立运行均出现回退，单独改变接收布局在本配置下没有带来性能收益。用户随后指出AIV的token分配不符合连续范围预期，当前第一步暂按存在问题处理；代码尚未回退，第二至第五步仍未实施。下文追加已有trace分析和push-only诊断，不能将这些诊断视为第一步已获保留确认。

### 绿区profiling与原始记录

根目录：`D:\1-code\261209_mega\profiling\1216_tokenmajor_ep16`。

- 融合版基线profiling：`bs256_mte_baseline`。
- token-major候选profiling：`bs256_mte_tokenmajor`。
- 每个目录包含rank00至rank15的16对BIN/JSON，共32个BIN和32个JSON；记录完整，无丢失。
- `summary.json`保存两版性能、各次运行、P50比较和profiling路径，`REPORT.md`保存测量说明。
- `raw\export01`保存两组profiling及六组性能用例的原始记录与源码元数据；`progress.json`保存两组正确性、两组profiling及六组性能用例的进度。
- `build-receipt.json`与`setup-receipt.json`保存固定源码、构建及benchmark身份。

Edge对两版rank0和rank15共四份文件的导入抽检通过，显示32条AIC及64条AIV轨道，编号递增。采集结束时节点66、67全部NPU空闲，临时镜像挂载均为0。

## 2026-12-17：三版push-only诊断与性能重测

### 第一步的布局偏差与诊断目的

`0d16941` 的Routed行号为 `token * TopK + slot`，Shared仍在 `TopK * MaxTokens + token` 后缀；AIV的token分配仍是初始 `aiv_idx`、步长64。因此AIV0负责token 0、64、128、192，其24条Routed行分成四段，段起点相距3.75MiB；当前代码没有实现AIV0处理token 0至3、使其自己的24条route连续。后续调整token分配时还需一起修改 `owned = token / kNumAIVs` 及对应ready/completion状态，不能只改起点和步长。

本次诊断检验：去掉reduce、Sentinel探测和restore后，token-major的push回退是否仍然存在。三个版本分别从固定产品提交派生push-only诊断内核：

| 诊断版本 | 原始产品提交 | Routed目标行 |
| --- | --- | --- |
| PR3非Sentinel原版 | `2e382568da63fe28f45f4397949465a0d20980e1` | `slot * MaxTokens + token` |
| d6融合版 | `d6e8024294c9ea7f702bd06a7931bb9e490e447d` | `slot * MaxTokens + token` |
| 当前token-major | `0d169414b9e080b3e9e487da66ee4caf33557dc7` | `token * TopK + slot` |

诊断内核跳过两个最终reduce调用，保留各版原有push循环、bank选择、完成发布和清理，并统一增加 `PushOnlyDrain` 事件记录本地MTE3退休边界。d6与token-major的push循环保持相同，接收目标行通过metadata低24位提供；metadata高8位仍为目标rank。PR3自身的完成发布逻辑继续保留，因此完整push-only kernel延迟还包括各版保留的控制逻辑。

配置保持EP16、每rank BS256、H5120、I2304、E384、TopK6、Shared1、BF16、LL1、MTE、balanced，每专家64行；没有运行URMA、真实Dispatch或完整MoE。每次launch前均在计时外按相同方式初始化当前Routed接收bank。每条Routed payload为10240B；三版profiling各记录24576条Routed发送，总计251658240B（240MiB），覆盖16个rank的512条发送AIV。

固定push-only benchmark SHA256为 `02631320438c489b8054755875087fe9a70868ac50cf3218c8edf35e3a894234`。诊断版修改的两个原生头文件按固定提交生成并校验，`mega_moe.hpp` SHA256如下；PR3的 `phase_trace.hpp` 为 `837a57fdf8e05af343668b954ed6da882a260f54d52a68d3267f16ea78e3db3a`，d6及token-major均为 `869b2412c7c366909a4929caa6c08df2413ca1d528c18de5d25f25180fdff2a8`。

| 版本 | 诊断 `mega_moe.hpp` SHA256 |
| --- | --- |
| PR3 | `8b83850e2c27fc2c4fba2aa51508cb9595425eae8cc56b90688fe46c0e84bde8` |
| d6 | `9be9a4a8e016c4256f92467694d74667f7b58cf59f55c07e030689175c677886` |
| token-major | `cdef1a7ce3bd8d6b96383eaec6e40c07e26cfbd73dab424434250bdddcae3c2c` |

复用各版固定Host扩展，使用独立诊断头文件与JIT目录，不能把Host扩展复用解释为诊断内核未重新编译。绿区原始快照部分头文件为CRLF，准备脚本先校验原manifest，再将换行规范化为LF核对Git源码及诊断patch身份。

### 已完成的payload检查与profiling

此前在65、66节点完成三版各一次零warmup、四轮逐轮Routed payload检查，共192次rank逐轮检查通过；三版profiling均为两轮warmup、一轮正式采集，最终轮48次rank payload检查通过。这里检查的是push到达的Routed数据，reduced output保持未写入，不把该检查记为完整Combine输出或Sentinel尾值恢复正确性。

每版正式采集的一帧包含全部16个rank，统计发送AIV共512条；不是单rank profiling，也不是512次独立运行。三版均未出现 `SentinelProbe`、`ReduceTail`、`ReduceRouteLoad` 或 `ReduceRouteAccumulate` 事件，确认诊断中的reduce/探测没有执行。逐轮时钟校准和设备启动对齐保留，正式采集轮也执行对齐。

| profiling指标（μs） | PR3 | d6 | token-major |
| --- | ---: | ---: | ---: |
| 全16 rank最后一次push提交结束 | 66.901 | 66.079 | 89.536 |
| 全16 rank本地MTE3退休最晚结束 | 78.220 | 77.553 | 99.850 |
| 每发送AIV的push跨度P50 | 50.008 | 49.609 | 60.544 |
| 每发送AIV的push事件累计区间P50 | 30.356 | 30.264 | 40.909 |

`CombineIssue`结束代表提交完成，`PushOnlyDrain`结束代表此前本地MTE3工作退休，均不等于每个远端packet的到达时刻。累计软件事件区间包含等待，不是纯DMA占用时间；不得累加重叠AIV时长或相加无关中位数解释总耗时。每版仅一帧profiling，本表与下面新性能批次分开使用。

profiling与检查原始数据位于 `D:\1-code\261209_mega\profiling\1217_pushonly_ram_ep16\raw\export01`，三版转换结果位于同级 `bs256_mte_org`、`bs256_mte_fused`、`bs256_mte_tokenmajor`，共48个BIN和48个JSON。该批 `summary.json` 的performance列表为空，当时只完成了检查和profiling导出。

### 新性能批次：每版10轮warmup与30轮计时

任务 `pod2-pushonly-retest03-1217`、iteration 2完成三个新用例，使用CrossZoneScript会话分支中的固定操作脚本提交 `f165e46fc746a60a193f6fa48396abee5379353c`。在65、66各8张NPU上完成设备初始化预检查，并在同一节点对按PR3、d6、token-major顺序执行。

每版只启动一个独立EP16进程组，使用10轮warmup及30轮计时，关闭phase trace和计时轮payload/输出回读。每个计时轮取16个rank的kernel延迟最大值；每版30个样本，不是此前完整Combine对照中的三次进程、90个样本。本轮不复用前序push-only性能尝试的数据，也没有重新采集profiling。

三个版本每轮均执行时钟校准与启动对齐。每版40轮、640条rank launch记录完整，30个计时轮对应480条rank记录，且每轮16个rank的对齐reference一致。接收bank初始化及metadata准备位于计时外，计时区包含保留完成发布及清理的完整push-only kernel。

| 版本 | P50（μs） | P95（μs） | 均值（μs） | 样本数 |
| --- | ---: | ---: | ---: | ---: |
| PR3 | 81.171 | 104.310 | 85.266 | 30 |
| d6 | 80.118 | 105.227 | 85.561 | 30 |
| token-major | 100.708 | 104.547 | 101.584 | 30 |

按未舍入数据计算，token-major相对同批d6的P50增加20.590μs（25.70%），相对PR3增加19.538μs（24.07%）。d6相对PR3的P50减少1.053μs（1.30%）。三版P95接近，PR3与d6的P95明显高于各自P50；本轮各版只有一个进程组、30个样本，不据此宣称P95改善或把P50差异作为重复进程统计结论。

| 版本 | 时钟校准误差P50（μs） | P95（μs） | 最大值（μs） |
| --- | ---: | ---: | ---: |
| PR3 | 1.019 | 2.189 | 2.323 |
| d6 | 1.091 | 2.314 | 2.329 |
| token-major | 1.089 | 2.314 | 2.333 |

token-major的rank 4–7、12–15的逐rank P50约99–100μs，其余rank约73–75μs；相应d6两组约78–80μs及71μs。该分组与已有push-only profiling中的慢rank分布一致，但尚不证明节点链路、缓存冲突或HBM地址映射机制。

新批次汇总和报告位于 `D:\1-code\261209_mega\profiling\1217_pushonly_retest03_ep16\summary.json`、`REPORT.md`；原始记录、配方及源码manifest位于该目录的 `raw\export01`。计算节点用例配方位于 `/home/cyj/combine32-compare/pushonly1217ram/ep16/recipe`，调度报告位于相邻的 `reports/retest03`。导出结束时65、66全部NPU空闲，临时镜像挂载均为0；这只是当时快照。

前序尝试中，磁盘JIT编译曾因ENOSPC失败，后续统一使用任务私有32GiB tmpfs进行JIT和临时文件写入，原共享runtime脚本保持不变。旧RAM批次第一组性能用例曾在设备初始化时报507033，后续性能续跑又因节点占用停止。本轮第一次调度同样因四机占用而未启动任何用例，之后恢复连接、重新检查空闲并完成上述三个新用例；这些历史失败及前序已完成样本不计入本表。

### 结论与后续实验范围

当前token-major的回退在关闭reduce、探测和restore后仍然存在，不能仅用reduce探测干扰解释。三版push-only仍来自不同产品提交，各版保留的完成发布逻辑、bank选择及编译产物等差异尚未完全控制；当前数据支持继续检验目标地址排列，不能单独证明具体硬件瓶颈。

建议ABBA实验基于token-major分支最新代码派生的一份固定push-only二进制，在同一组16个rank进程及同一workspace内只切换metadata低24位目标行：A为slot-major，B为token-major；A不换成另一份d6二进制。固定源payload、源地址、发送顺序及搬运量，每轮计时外以同一方式初始化接收bank，逐轮校准对齐。按A/B/B/A及bank 0/1/0/1覆盖两种布局和两个bank，再重复完整block做配对比较。

上述ABBA已按下节实施并完成性能测试：benchmark固定了原先随iteration变化的payload，回读视图随A/B切换，模式不进入JIT参数。产品kernel保持 `0d16941` 的实现，第一步仍暂按存在问题处理，后续第二至第五点未实施。

## 2026-12-17：同一二进制与workspace的ABBA性能对照

### 固定内容与测量顺序

任务 `pod2-pushonly-abba-perf1217`、iteration 3，在65、66各8张NPU上完成性能测试。产品分支测试身份为 `ed445efbde16d8cf29087a82b9203ed7f57c4997`，相比原生候选 `0d169414b9e080b3e9e487da66ee4caf33557dc7` 仅增加文档；实际复用前节已校验的token-major push-only诊断内核。固定操作脚本提交为 `78f8d9c92e7b986b26ce702047283cf5267a0026`，ABBA benchmark SHA256为 `a5efc765d518d3fabd74bf1219220f01e0453163e283404aaf76afdc144e1690`。

本次只有一组持续存活的EP16进程；每个rank只创建一个workspace。配置保持BS256、H5120、I2304、E384、TopK6、Shared1、BF16、LL1、MTE、balanced，每专家64行。Dispatch、GMM、reduce、Sentinel探测及restore不执行。A和B均使用当前token-major的push-only内核，A不是另一份d6二进制。

metadata高8位目标rank保持相同，仅改变低24位目标接收行：A为 `slot * 256 + token`，B为 `token * 6 + slot`。例如token 5、slot 2，在A中目标行为517，在B中为32。源payload只准备一次，去掉了此前 `iteration * 11` 的变化项；源地址、发送顺序和搬运量保持一致。每次launch在计时外初始化同一物理接收bank，并写入对应metadata；Host布局标记及原生launch的参数结构不随A/B变化。

每个block依次执行A/B/B/A，bank依次为0/1/0/1。10个预热block之后采集30个计时block，共40次预热launch、120次计时launch；A、B各60个样本，每种布局在每个bank上各30个样本。第一预热block逐次校验四种布局/bank组合，共64次rank payload检查通过；之后9个预热block及正式计时轮关闭payload回读。整个性能阶段关闭phase trace。

每次launch前重新采样校准设备时钟并对齐16个rank，校准及放行等待位于起始event之前。160次launch共2560条rank时钟记录完整，逐次reference一致；误差界P50为1.092μs、P95为2.317μs、最大2.339μs。本会话PR3原始Combine-only配方（源码SHA256 `a030943e18e5922d56fe9d2db94acd8c62db4b2c2a7a4416582424f7c012baca`）同样将 `clock.launch()` 放在迭代循环内；对象只构造一次，每轮校准重新执行。

所有rank的源payload校验和在测试前后相同，workspace、source、metadata、output等指针保持相同；JIT缓存记录及前后二进制校验一致。65、66两个节点所有rank加载的目标内核二进制SHA256均为 `d1743d4f6f70df45e5cfa4d4fe31182ddce1db3bf10d81c5172df8c17d65592a`，A/B切换没有产生第二份目标内核。

### 性能及配对结果

每次launch先取16个rank的最大kernel延迟，再在A、B各自60个样本上统计分位数：

| 目标行模式 | P50（μs） | P95（μs） | 均值（μs） | 样本数 |
| --- | ---: | ---: | ---: | ---: |
| A：slot-major | 79.951 | 103.476 | 83.942 | 60 |
| B：token-major | 100.617 | 104.575 | 101.528 | 60 |

合并分布的P50之差为20.666μs，B相对A的P50高25.85%。另外按block配对，定义 `D = (B第1次 + B第2次)/2 - (A第1次 + A第2次)/2`，其中每一项均为该launch的16 rank最大延迟：

- 30个block中，B全部更慢。
- 配对差值D的中位数为20.492μs、均值为17.586μs，最小2.419μs、最大31.253μs。
- block内B相对A的差值百分比中位数为25.63%。该数值按每个block分别计算，不等于合并分布P50的比值。

两个bank分别统计也呈现同一方向：

| bank | A P50（μs） | B P50（μs） | 每种布局样本数 |
| --- | ---: | ---: | ---: |
| 0 | 79.983 | 100.834 | 30 |
| 1 | 79.951 | 100.460 | 30 |

逐rank结果中，rank 4–7、12–15的A P50约78–80μs、B约99–100μs；其余rank的A约71μs、B约73–75μs。该分布与此前三版push-only实验观察到的慢rank分组一致。A存在长尾，因此配对差值均值低于配对差值中位数；本次只有一组进程及一次workspace分配，30个block不是30次独立进程重复。

### 证据范围、文件与运行记录

在本配置和ABBA运行顺序下，仅切换metadata目标接收行就复现了回退。固定二进制与workspace后结果仍随A/B变化，强支持目标地址排列本身是当前push-only回退的原因；不能仅用reduce探测干扰解释。具体涉及哪一级缓存、HBM地址映射、互联写入或其他硬件因素，仍没有直接证据。本节不将数值与前节独立进程测试跨批次相减，也不扩展为完整MoE或URMA的结论。

绿区根目录为 `D:\1-code\261209_mega\profiling\1217_pushonly_abba_ep16`，`perf-summary.json`、`summary.json`、`REPORT.md`保存性能统计，`raw\perf-export01`保存16个rank的160轮记录、每rank身份校验及源码manifest。节点配方位于 `/home/cyj/combine32-compare/pushonlyabba1217/ep16/recipe`，性能调度回执位于相邻 `reports/perf`。

前两次执行均止于设备预检查，未启动ABBA kernel：第一次达到120秒时限，第二次在逐卡初始化中以241退出。启动器直接传递子进程返回码，241与SIGTERM负返回码的转换一致，但信号发起方未确定。旧日志和保留镜像目录继续保存。第三次将预检查改为每卡一个独立子进程，65、66均约32秒完成8张卡初始化，子进程退出码全部为0，镜像挂载回收为0、无延迟卸载，随后完成上述性能用例。未终止其他任务的进程。

性能导出时，两节点各有1张卡显示占用，其余7张空闲，临时挂载为0；这是导出时的快照。下一阶段按用户要求在性能完成后单独采集profiling，仍需重新确认这对节点全部空闲。计划为2个预热ABBA block及1个正式ABBA block，正式4次launch分别覆盖A0、B1、B0、A1，每次覆盖全部16个rank并逐次校准对齐。
