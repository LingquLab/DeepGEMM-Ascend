# Sentinel EP16 性能与 profiling（2026-12-16）

本页记录缓存修复、Cast与累加融合、TileXR改造前旧版，以及token-major第一步的EP16、BS256、MTE、balanced性能复测，并追加2026-12-17的三版push-only诊断。完整Combine测试中，token-major候选 `0d16941` 的P50为114.378μs，比同批融合版基线 `d6e8024` 的95.475μs高19.80%；两版冷启动和profiling输出检查通过。用户随后指出同一AIV所负责的四个token仍不连续，当前第一步暂按存在问题处理，不能作为已成功完成的优化继续推进。

最新三版push-only重测已完成：PR3、d6、token-major的P50分别为81.171、80.118、100.708μs，token-major比同批d6高25.70%。每版使用一个独立EP16进程组，10轮warmup、30轮计时，每轮取16个rank的最大延迟。关闭reduce、探测及restore后回退仍存在；该结果不能单独证明具体缓存或HBM机制。各批数据和范围分别记录如下。

随后在pod2完成同一二进制、同一workspace的ABBA性能对照：A（slot-major目标行）P50为79.951μs，B（token-major目标行）为100.617μs。30个配对block中B全部更慢，block配对差值的中位数为20.492μs、相对差值的中位数为25.63%。pod2后续profiling未完成，已按用户要求暂停。迁移到pod3后，在58、59节点连续完成性能与profiling：A、B的性能P50分别为56.976μs、76.923μs，B高35.01%；30个配对block中B仍全部更慢，配对差值中位数为19.754μs。正式4次profiling均覆盖16个rank，64对BIN/JSON完整。

在同一对pod3节点增加 `global_rank * 1024B` 逻辑workspace偏移后，A、B的性能P50为55.530μs、61.498μs；30个ABBA block中B仍全部更慢，配对差值中位数降为5.840μs、10.45%。同配置独立复测的A、B P50为56.224μs、62.537μs，分别增加1.25%、1.69%；配对差值中位数为6.138μs、10.99%，第二批30个block中B也全部更慢。SharedQP初始化、TileXR库和各阶段kernel二进制身份保持既有版本。首个偏移批次的64对profiling BIN/JSON也已返回；本次性能复测没有追加profiling。详细实现范围、性能和采集结果见“Pod3：每个全局rank增加1KiB逻辑窗口偏移”节。

随后拉取稀疏token-major提交 `433b607`，保留上述shape、rank偏移及主机锁，完成同一二进制内的ABBA：A为密集slot-major，B为间隔一行的token-major。A、B P50分别为56.466μs、60.851μs；B比上一次密集token-major复测低2.70%，但本批30个block中仍全部慢于A，配对差值中位数4.891μs、8.69%。新布局要求更大的接收bank及Host扩展重建，跨批次比较不把这些变化视为固定变量；本批未追加profiling，详见末节。

2026-12-18在相同pod3节点完成轮转slot的[AEEA实验](combine-pushonly-rotate-aeea-2026-12-18.md)，复用稀疏版原生二进制、Host扩展及workspace大小：A、E P50为56.172μs、55.948μs，30个块中E有15个更慢，E−A配对差值中位数+0.003μs、均值−0.077μs，本批没有观察到E持续回退。结果从取消前已完成的16个rank记录恢复校验、导出，没有重跑测试，也没有追加profiling。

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

性能导出时，两节点各有1张卡显示占用，其余7张空闲，临时挂载为0；这是导出时的快照。后续pod2 ABBA profiling首次尝试等待空闲退出；第二次在设备预检查通过、正式测试进程启动后，被SIGTERM中断，65、66分别记录本地worker 2、5终止，均未保存rank记录或trace，信号来源未确定。该失败不覆盖已完成的性能结果。用户随后要求暂停pod2并迁移到pod3；本节没有有效的pod2 ABBA profiling，后文单独记录pod3的新批次。

## 2026-12-17：pod3迁移与连续ABBA性能、profiling复测

### 迁移与固定身份

任务 `pod3-migration-inventory1217` 确认pod2没有本次测试的活动控制器或测试进程，随后停止安排pod2新测试。57至64八台pod3节点均可连接，架构为aarch64，驱动身份均为 `Version=26.3.0.b061`、`Innerversion=V100R001C12SPC200B223`。最初资源快照只有57的8张卡全部空闲；该快照不作为后续启动依据。

八台节点原本均能访问既有共享只读镜像 `/share/c00996840/ai/DeepGEMM-Ascend/pr3-green64-20261212/images/rootfs-verified32`。镜像目录约40.16GB，而62当时可用磁盘约7.58GB，因此复用该共享镜像，不在每个节点再复制完整rootfs；在 `/home/cyj/verified32-sentinel/images/rootfs-verified32` 建立指向它的链接。运行时可写目录、代码、日志及结果全部位于 `/home/cyj`。镜像身份比较覆盖4个文件，不将其表述为对整个rootfs逐文件校验。

任务 `pod3-code-runtime-migration1217`、iteration 1在57至64全部完成代码及运行配方迁移。源为65上的既有已校验push-only快照；每节点安装522个文件，总展开字节数19992667，逐文件哈希校验通过。迁移包SHA256为 `94af555182dc6896a7e0e9ba2b1e558560a791e51d11b920607b6eb806bd85e7`，固定操作脚本提交为 `834fabdfb19aa39bd4343e985b8814370ca65f3c`。迁移过程没有启动NPU测试或终止进程。

实际测试任务为 `pod3-abba-perf-profile1217`、iteration 1，操作脚本固定为 `9a259dc2f6cd8f5a9e140542160c092f5e2df1c1`。八节点测试配方及 `bond0.700` 地址校验通过，最终选中58、59各8张卡。仍使用从产品原生版本 `0d169414b9e080b3e9e487da66ee4caf33557dc7` 派生的既有push-only诊断内核，产品测试身份保持 `ed445efbde16d8cf29087a82b9203ed7f57c4997`。未增加新的kernel修改。

ABBA benchmark与pod2逐字节相同，SHA256仍为 `a5efc765d518d3fabd74bf1219220f01e0453163e283404aaf76afdc144e1690`。形状保持EP16、每rank BS256、H5120、I2304、E384、TopK6、Shared1、BF16、LL1、MTE、balanced，每专家64行。A为 `slot * 256 + token`，B为 `token * 6 + slot`，只切换metadata低24位目标行；高8位目标rank、源payload、源地址、发送顺序、数据量、进程内workspace保持固定。每次launch在计时外初始化活动接收bank，均执行时钟校准和rank启动对齐。

### 性能与连续启动

启动前确认所选两台的16张卡全部空闲，每卡独立进程的设备预检查全部通过，退出码均为0，预检查清理后挂载为0、无延迟卸载。性能阶段在一个持续存活的EP16进程组中运行10个预热ABBA block与30个计时ABBA block，bank顺序均为0/1/0/1；共40次预热launch与120次计时launch，A、B各60个样本，每个布局/bank组合各30个。计时阶段关闭phase trace及payload回读；首个预热block完成64次rank payload检查。

每个计时样本先取该launch的16个rank最大kernel延迟，再分别统计A、B分布：

| 目标行模式 | P50（μs） | P95（μs） | 均值（μs） | 样本数 |
| --- | ---: | ---: | ---: | ---: |
| A：slot-major | 56.976 | 60.801 | 57.414 | 60 |
| B：token-major | 76.923 | 81.527 | 77.201 | 60 |

B相对A的合并分布P50增加19.947μs，即35.01%。按相同ABBA block内两次B均值减去两次A均值配对：30个block中B全部更慢，差值中位数19.754μs、均值19.787μs、最小16.822μs、最大23.140μs；block内相对差值的中位数为34.38%。本批仍只有一个性能进程组和一次workspace分配，30个block不等于30次独立进程重复。

| bank | A P50（μs） | B P50（μs） | 每种布局样本数 |
| --- | ---: | ---: | ---: |
| 0 | 56.773 | 76.230 | 30 |
| 1 | 57.144 | 77.422 | 30 |

逐rank的A P50约53.064至55.274μs，B约69.574至75.801μs，16个rank的B P50均高于A。本批不再呈现pod2原有rank 4–7、12–15独占明显慢组的同一分布；不据此推定具体拓扑或硬件原因，也不将pod2与pod3的绝对延迟直接相减归因。160次launch共2560条rank时钟记录完整，逐次reference一致；误差界P50为1.108μs、P95为2.599μs、最大2.690μs。

性能阶段完成于08:41:45.959 UTC，调度脚本随即进入同一对节点的profiling，不等待聊天回执或性能文件导出。08:41:48.432 UTC的新占用检查再次确认58、59的16张卡全部空闲，然后启动profiling；profiling于08:42:33.040 UTC完成。节点入口和内层启动器还会在实际启动前检查NPU占用。若出现其他任务占用，脚本停止而不终止其进程。两阶段完成后才统一导出性能和trace。

### Profiling、正确性与证据范围

Profiling使用独立的EP16进程组，内部仍固定同一workspace和二进制。2个预热ABBA block之后采集1个正式block，共12次逐次校准对齐的launch、192条rank时钟记录。正式4帧依次为A/bank0、B/bank1、B/bank0、A/bank1；每帧覆盖全部16个rank的512条发送AIV，不是单rank结果。每帧只有一次正式采集，不能把lane、rank或两帧同模式的数据当作独立重复实验。

| 正式顺序 | 模式 / bank | 最晚发送提交结束（μs） | 最晚本地MTE3退休结束（μs） | 发送AIV跨度P50（μs） | 发送事件累计区间P50（μs） |
| --- | --- | ---: | ---: | ---: | ---: |
| 0 | A / 0 | 49.526 | 54.607 | 38.576 | 15.159 |
| 1 | B / 1 | 65.304 | 73.630 | 44.816 | 23.951 |
| 2 | B / 0 | 68.669 | 75.473 | 44.875 | 24.122 |
| 3 | A / 1 | 43.807 | 54.124 | 38.625 | 14.154 |

表中最晚结束时刻先通过各rank的校准offset转换到共同设备时钟，再以该帧最早有效lane起点归零。每帧记录24576个 `CombineIssue`、512个 `PushOnlyDrain`、1024个 `CommDrain` 和512个 `CombineExitWait`，Routed发送量均为24576行、251658240B（240MiB）。四帧均无 `SentinelProbe`、`ReduceTail`、`ReduceRouteLoad`、`ReduceRouteAccumulate`；发送条数和数据量不随A/B变化。B在两个bank上的发送提交与本地退休结束均更晚，与独立性能阶段的方向一致。`CombineIssue`结束是提交边界，`PushOnlyDrain`结束是本地MTE3退休边界，均不等于远端packet到达；事件累计区间包含软件等待，不能按纯DMA耗时解释，也不能累加重叠lane或无关中位数推导总耗时。

性能阶段两节点全部rank的目标kernel二进制SHA256为 `d1743d4f6f70df45e5cfa4d4fe31182ddce1db3bf10d81c5172df8c17d65592a`，与pod2 ABBA性能相同。Profiling开启trace后目标二进制SHA256为 `b1a131937820ff6ef3cc587122200919dd3a85be3587fc877d39dd65287cfbd3`；这是单独的trace构建，A/B内部及两个节点之间一致，不宣称性能与profiling使用相同二进制。

性能首个预热block的64次rank payload检查通过；profiling首个预热block和正式block各64次，共128次rank payload检查通过，总计192次。输出未被reduce写入，payload位差异及NaN为0；这不是完整Combine输出或sentinel restore正确性测试。源payload前后校验和、workspace/source/metadata/output指针和JIT身份校验均通过。64份正式trace无掉点，全部转换为64个BIN及64个JSON；未重新进行Edge图形界面导入抽检。Profiling时钟误差界P50为1.110μs、P95为2.659μs、最大2.681μs。

此批再次表明：在固定发送算法、数据量、二进制及workspace且关闭reduce/探测/restore的条件下，单独切换目标行排列即可使B变慢。不能仅用reduce探测竞争解释当前push-only回退；具体缓存、HBM或互联写入机制仍未直接测定。该结论限于本次形状和MTE路径，不扩展为完整MoE或URMA。Token-major第一步仍按存在问题处理，未回退，第二至第五步仍未实施。

### 文件与手动入口

绿区根目录为 `D:\1-code\261209_mega\profiling\1217_pod3_pushonly_abba_ep16`，其中 `perf-summary.json`、`profile-summary.json`、`summary.json`及 `REPORT.md`保存汇总，`raw\perf-export01`、`raw\profile-export01`保存逐rank原始记录、身份及源码manifest。四组转换目录为 `abba00_A_bank0`、`abba01_B_bank1`、`abba02_B_bank0`、`abba03_A_bank1`，每组包含rank00至rank15的16对BIN/JSON。

节点代码为 `/home/cyj/combine32-compare/pushonly1217-tokenmajor`，运行环境为 `/home/cyj/verified32-sentinel`，测试入口位于 `/home/cyj/combine32-compare/pod3abba1217/ep16/recipe`；跳板机调度回执位于相邻的 `reports/perf`及 `reports/profile`，逐节点结果位于 `/home/cyj/combine32-compare/sentinel-16p-bs256-pod3abba1217-tokenmajor-{perf,profile}-mte`。该批次的服务器入口是在既有跳板机执行 `python3 /home/cyj/combine32-compare/pod3abba1217/ep16/recipe/controller1217.py --phase pipeline`，由它通过已有SSH连接调度两台计算节点；不是在任意计算节点直接执行。入口会复用本批已完成回执，不会覆盖或重新测量已完成结果；新的独立复测需要新的批次身份。

性能、profiling导出时58、59均为8张NPU空闲，临时镜像挂载为0；这是当时快照。本轮未终止其他任务的进程。

## Pod3既有trace：各阶段与同号卡发送区间

### 数据来源与配对方法

任务 `pod3-abba-stage-analysis1217`、iteration 1使用固定操作脚本 `0f9b5d253df6fe3da39bae69b70765df50825153`，只解析上述正式4帧、64份rank trace及既有性能汇总，没有重新启动NPU测试。A/B仍是同一份trace二进制，而不是两份不同的kernel代码。逐rank、发送AIV和发送序号核对了目标rank、源行、expert、token与slot，4帧的发送序列一致。按同一bank配对：bank0为正式顺序2的B减顺序0的A，bank1为顺序1的B减顺序3的A。

此处“同号卡互发”指两台机器相同local device ID之间的发送：58的rank 0至7分别对应59的rank 8至15，即rank `r`与 `r xor 8`。它与本卡自写分开统计。每个rank对每个接收rank每帧发送96行；同号跨机、self各1536行/帧，同机异号、跨机异号各10752行/帧，合计24576行/帧。

该固定balanced路由使每个发送AIV只向一个local device编号发送，但同时覆盖两个节点。每rank有4条发送AIV负责同号卡，其中各有24条self写和24条同号跨机写；另28条发送AIV负责异号卡。因此可以单独分析同号发送AIV的drain，但不能把这段drain进一步按self与跨机逐行拆开。

### 互不重叠的阶段拆分

下表取每个发送AIV在两帧A、两帧B中的算术均值。每帧有512个发送AIV，每个模式包含1024个lane观测。各区间互不重叠，精确覆盖该lane的trace起点到终点；这些均值可以核对单lane的区间分解，不代表16个rank的总墙钟耗时，也不是1024次独立实验。

| 平均每发送AIV（μs） | A | B | B−A |
| --- | ---: | ---: | ---: |
| lane起点至首次发送区间 | 1.352 | 1.441 | +0.090 |
| 48次CombineIssue区间累计 | 14.510 | 24.694 | +10.185 |
| 相邻CombineIssue之间的区间累计 | 24.023 | 20.678 | −3.345 |
| 最后一次Issue结束至PushOnlyDrain开始 | 0.120 | 0.117 | −0.003 |
| PushOnlyDrain | 4.959 | 12.643 | +7.685 |
| PushOnlyDrain结束至退出CommDrain开始 | 0.015 | 0.015 | 约0 |
| 退出CommDrain | 0.093 | 0.094 | +0.001 |
| 退出CommDrain结束至lane终点 | 0.014 | 0.014 | 约0 |
| 发送lane总时长 | 45.085 | 59.697 | +14.612 |

观察到的主要增量在发送Issue区间与末尾PushOnlyDrain，发送区间之间的间隙反而缩短。Issue加间隙的平均跨度增加6.840μs，不能只取Issue增加的10.185μs再加其他重叠指标解释kernel延迟。`CombineIssue`内部包括metadata/地址处理、源GM→UB、buffer同步及UB→目标GM提交，当前打点不能把其中MTE2和MTE3各自的硬件执行时间分开。

非发送的偶数AIV平均总时长仅由0.376μs变为0.437μs。AIC的 `CombineExitWait` 平均由50.136μs变为68.294μs，增加18.158μs；这段等待跟随本地AIV结束及AIC间汇合，不是额外增加的独立接收探测。AIC等待结束后的清理尾段由0.465μs变为0.461μs，基本相同。不能将AIC等待与并行AIV的发送/drain再次相加。

| rank（节点 / 卡号） | Issue累计 A→B（μs） | PushOnlyDrain A→B（μs） | 发送lane平均总时长 A→B（μs） |
| --- | --- | --- | --- |
| 0（58 / 0） | 14.523→25.304 | 5.751→11.172 | 45.848→58.898 |
| 1（58 / 1） | 14.409→25.173 | 5.487→15.631 | 45.923→63.497 |
| 2（58 / 2） | 14.740→24.904 | 5.343→11.620 | 45.978→58.452 |
| 3（58 / 3） | 14.321→24.837 | 5.442→11.596 | 45.819→58.352 |
| 4（58 / 4） | 15.005→24.786 | 5.468→15.028 | 45.827→61.899 |
| 5（58 / 5） | 14.437→25.348 | 5.612→12.184 | 45.565→59.744 |
| 6（58 / 6） | 14.302→24.944 | 5.754→13.332 | 45.776→60.376 |
| 7（58 / 7） | 14.361→25.153 | 6.021→13.282 | 46.146→60.558 |
| 8（59 / 0） | 14.713→24.807 | 3.894→11.202 | 44.186→58.273 |
| 9（59 / 1） | 14.356→24.667 | 4.448→11.708 | 44.105→59.100 |
| 10（59 / 2） | 14.837→24.157 | 4.023→11.867 | 44.502→58.833 |
| 11（59 / 3） | 14.450→25.102 | 4.678→11.155 | 44.279→58.830 |
| 12（59 / 4） | 14.290→23.588 | 4.492→13.103 | 44.143→59.143 |
| 13（59 / 5） | 14.263→24.111 | 4.279→13.325 | 44.405→59.748 |
| 14（59 / 6） | 14.637→23.885 | 4.034→12.776 | 44.481→59.179 |
| 15（59 / 7） | 14.508→24.347 | 4.612→13.315 | 44.377→60.272 |

### 同号跨机与本机访问：中位数与长尾不同

以下统计的是按目标rank归类的单次 `CombineIssue` 软件区间，每个模式合并两帧。self及同号跨机每模式3072个事件，同机异号及跨机异号每模式21504个事件。事件样本来自同一个正式ABBA block，不当作独立重复采样。

| 目标类别 | A均值（μs） | B均值（μs） | A P50（μs） | B P50（μs） | A P95（μs） | B P95（μs） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| self：本卡自写 | 0.3054 | 0.2491 | 0.2650 | 0.2140 | 0.5754 | 0.5114 |
| 同号卡跨机 | 0.2984 | 0.7992 | 0.2570 | 0.2560 | 0.5680 | 4.4882 |
| 异号卡同机 | 0.3043 | 0.2484 | 0.2640 | 0.2140 | 0.5750 | 0.5100 |
| 异号卡跨机 | 0.3004 | 0.7778 | 0.2615 | 0.2550 | 0.5670 | 4.2371 |

同号跨机的P50几乎相同，B的均值约为A的2.68倍，P95约为7.90倍，最大单次区间为22.301μs。异号跨机也有相近变化，而同机两类区间均值略降。因此本次不是所有发送都等幅变慢，也不是仅同号卡出现变化；长区间主要与跨机目标关联。

作为数值核对，每发送AIV有24次同机目标和24次跨机目标。按目标类别行数加权，跨机Issue平均每次增加约0.4803μs，同机平均每次减少约0.0560μs，`24 * (0.4803 - 0.0560)`约为10.185μs，与每AIV Issue累计增量一致。这是事件区间的记账核对，不是测得纯互联传输时间。

同号卡双向单次Issue均值如下；每个方向、每个模式192个事件：

| local device ID | 58→59 A→B（μs） | 59→58 A→B（μs） |
| --- | --- | --- |
| 0（rank 0↔8） | 0.3569→0.7425 | 0.3544→0.5949 |
| 1（rank 1↔9） | 0.3337→0.5892 | 0.3612→0.6776 |
| 2（rank 2↔10） | 0.3394→0.6344 | 0.3866→0.6738 |
| 3（rank 3↔11） | 0.3103→0.7737 | 0.3166→0.7428 |
| 4（rank 4↔12） | 0.2581→0.9200 | 0.2500→0.8935 |
| 5（rank 5↔13） | 0.2538→0.9923 | 0.2467→0.9953 |
| 6（rank 6↔14） | 0.2520→0.9241 | 0.2458→0.7607 |
| 7（rank 7↔15） | 0.2583→1.0573 | 0.2501→0.8147 |

同号发送AIV组只包含self及同号跨机目标，其平均Issue累计由14.491μs变为25.159μs、drain由5.152μs变为12.707μs，总时长由45.332μs变为60.275μs；异号发送AIV组总时长由45.050μs变为59.615μs。drain是该lane之前全部MTE3工作的本地退休等待，不是某个peer的独立到达时间。

### 代码机制相同与目标地址差异

同号卡的指令路径、发送源行、目标rank与发送字节数在A/B中确实相同。但目标行仍随major改变，`SymBuffer::map`把相同行内地址加上相同目标rank的peer offset，不会消除行号差异。例如rank0向rank8的同号跨机发送，沿同一AIV考察各expert的对应行：

| expert | 源行（expert块内） | token / slot | A目标行 | B目标行 |
| --- | ---: | --- | ---: | ---: |
| 0 | 32 | 0 / 0 | 0 | 0 |
| 1 | 32 | 2 / 4 | 1026 | 16 |
| 2 | 32 | 5 / 2 | 517 | 32 |
| 3 | 32 | 8 / 0 | 8 | 48 |

对每条同号跨机有向rank连接，所有发送AIV上相邻发往该peer的目标行差，A为+1026或−509，B均为+16。每方向每帧96行中，A/B目标行完全相同的只有0或1行。self写入也有相同行号变化，但这类事件没有跨机目标所对应的长尾，说明仅凭“地址更连续”仍不能推导硬件代价。

当前证据能定位到：B的跨机目标相关Issue长尾和本地MTE3退休等待增大，清理本身基本不变。同一Issue仍可能等待前面已排队写入的buffer/流水依赖，不能将某个目标的长区间等同于该peer链路的独立服务时间，也不能据此单独证明网络带宽、HBM或缓存冲突机制。要分离MTE2、MTE3及队列等待需要更细的独立证据；本轮没有增加打点或运行新测试。

完整分析保存在绿区根目录的 `analysis\push-stages-summary.json`；`per-lane-stages.csv`保存6144条lane分解，`per-issue-destinations.csv`保存98304条发送事件及重建目标，`per-peer-issues.csv`保存256条有向rank连接的统计。

## Pod3：每个全局rank增加1KiB逻辑窗口偏移

### 偏移范围与固定代码

本次仍在58、59节点运行EP16 push-only ABBA，使用原生版本 `0d169414b9e080b3e9e487da66ee4caf33557dc7` 的既有诊断内核。形状保持每rank BS256、H5120、I2304、E384、TopK6、Shared1、BF16、LL1、MTE、balanced，每专家64行。ABBA worker逐字节不变，SHA256仍为 `a5efc765d518d3fabd74bf1219220f01e0453163e283404aaf76afdc144e1690`；仍关闭reduce、接收探测及restore，单条payload为10240B，512B packet布局不变。

初始化继续调用 `TileXRCommInitRankWithSharedQpDomain`，`memoryOnlyDomain=false`。原TileXR memory-only初始化还会改变UDMA及队列资源配置；本实验通过DeepGEMM借用窗口加入地址偏移，保留SharedQP初始化及原TileXR库。对bridge返回的第r个peer payload窗口使用 `raw_peers[r] + r * 1024`，r为0至15的全局rank，偏移依次为0、1024、…、15360B。相对本rank的peer映射因此增加 `(peer_rank - local_rank) * 1024B`；时钟mailbox随所属窗口一致移动。

移动的是整个借用逻辑workspace，包括源payload、metadata、接收bank和mailbox，不只移动接收bank。每个进程内A/B之间源数据、源地址、workspace分配及发送顺序固定；跨偏移与无偏移两个批次不保证绝对地址或物理页相同。逻辑workspace长度保持562038784B；bridge覆盖检查及计时外清零范围增加最大偏移15360B，检查长度为562054144B，底层通信内存分配大小不变。16个rank的本地/peer偏移、相对映射、mailbox映射及workspace长度断言均通过。

TileXR库SHA256为 `ce5567f8e3d117a7b443095f49a37917ebcc0450d4ceb094c0afed3b6619104b`，两台启动前后均核对与迁移清单一致。性能kernel SHA256仍为 `d1743d4f6f70df45e5cfa4d4fe31182ddce1db3bf10d81c5172df8c17d65592a`；profiling kernel SHA256仍为 `b1a131937820ff6ef3cc587122200919dd3a85be3587fc877d39dd65287cfbd3`。两阶段分别与无偏移批次对应二进制一致；不把开启trace的构建与性能构建视为同一个二进制。

偏移代码、宿主机锁与启动配方保存在 [CrossZoneScript固定提交70c8823f](https://github.com/LingquLab/CrossZoneScript/tree/70c8823f2bee1adbcabba1656ece0da5080276b1/pod3_16)。偏移实现为 `rank_offset_contract1217.py`，原worker的加载入口为 `rank_offset_entry1217.py`；`rank_offset_host1217.py` 在宿主机持有 `/tmp/megamoe-eight-npu.lock`，并通过子进程继承锁fd覆盖镜像运行期。启动前同时检查锁和8卡占用，原有工作目录锁也保留。两台的测试回执均确认统一锁已持有、未终止任何进程，收尾临时挂载为0。

### 性能结果与无偏移批次的对照

性能实际执行任务为 `pod3-rankoffset-abba-perf1217`、iteration 1，脚本固定提交为 `dcceab1e7b1c0740cfcdfc97493ee341114bca98`。服务器控制器于11:48:46.000 UTC成功结束，全部16个rank各保存160轮记录。首次导出因与旧归档重名而失败；任务 `pod3-rankoffset-perf-export1217`、iteration 1用固定提交 `70c8823f2bee1adbcabba1656ece0da5080276b1` 从已有记录恢复导出，没有重跑性能或增加NPU测试。

统计仍为10个预热ABBA block加30个正式block，bank顺序0/1/0/1，共40次预热和120次计时launch。A、B各60个样本，每个布局/bank组合各30个。每轮先取16个rank的最大kernel延迟，再统计A、B分布；逐轮在计时外进行时钟校准和启动对齐。

| 目标行模式 | 无偏移P50（μs） | 加偏移P50（μs） | 加偏移P95（μs） | 加偏移均值（μs） |
| --- | ---: | ---: | ---: | ---: |
| A：slot-major | 56.976 | 55.530 | 58.495 | 55.999 |
| B：token-major | 76.923 | 61.498 | 64.554 | 61.757 |

本批B相对A的合并分布P50高5.968μs、10.75%。30个配对block中B全部更慢；块内两次B均值减两次A均值的差值中位数为5.840μs、均值5.758μs、最小2.807μs、最大9.743μs；块内相对差值中位数为10.45%。合并分布P50之差与配对差值中位数属于不同统计量。

无偏移批次的配对差值中位数为19.754μs、34.38%；本次差值中位数缩小70.44%。B的P50由76.923μs降至61.498μs，降低20.05%；A的P50降低2.54%。这是同节点、同对应阶段二进制的不同时段采集，仍有独立进程、分配及共享机器状态差异，不能仅凭跨批差值将全部改善归因于偏移或证明具体HBM/缓存/互联机制。

| bank | A P50（μs） | B P50（μs） | 每布局样本数 |
| --- | ---: | ---: | ---: |
| 0 | 55.505 | 60.796 | 30 |
| 1 | 55.692 | 62.684 | 30 |

16个rank的B P50均高于A，逐rank值保存于下述JSON汇总。160次launch的2560条rank时钟误差界P50为1.101μs、P95为2.664μs、最大2.971μs。首个预热ABBA block的64次rank payload检查通过，位差异和NaN均为0，reduce输出保持未写入；正式性能计时轮没有payload回读。

### 已完成的profiling与保存位置

首个profiling调度在空闲/锁门禁处退出，两台均没有启动case或生成trace。接续任务 `pod3-rankoffset-profile-wait1217`、iteration 1只恢复同一对节点的空闲等待，使用固定脚本提交 `70c8823f2bee1adbcabba1656ece0da5080276b1`；成功获得资源后完成采集，控制器于12:10:01.771 UTC退出0。此处只归档已经返回的采集结果；用户随后要求暂停进一步profiling，本次整理和推送未增加测试。

Profiling仍为独立EP16进程组内2个预热ABBA block、1个正式block，共12次逐轮校准对齐的launch、192条rank时钟记录。正式A0/B1/B0/A1各1帧，每帧16个rank，合计64对BIN/JSON，无掉点。每帧包含24576个 `CombineIssue`、512个 `PushOnlyDrain`、1024个 `CommDrain`、512个 `CombineExitWait`，发送24576行、240MiB，未出现reduce或接收探测事件。

| 正式位置 / 模式 / bank | kernel最大耗时（μs） | 最晚发送提交结束（μs） | 最晚本地MTE3退休结束（μs） | 发送AIV跨度P50（μs） | 每AIV发送事件累计P50（μs） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 / A / 0 | 53.400 | 42.289 | 50.861 | 38.720 | 14.139 |
| 1 / B / 1 | 60.737 | 52.944 | 58.187 | 38.446 | 16.012 |
| 2 / B / 0 | 60.941 | 48.905 | 58.465 | 38.045 | 15.585 |
| 3 / A / 1 | 58.515 | 49.431 | 55.850 | 38.580 | 14.641 |

本正式block的两次B均值减两次A均值为4.881μs、8.72%，仅为一个trace block的观测，不替代独立性能阶段的30个计时block统计。最晚结束时刻按共同设备时钟归一化；`PushOnlyDrain`仍是本地MTE3退休边界，不是接收端到达检测。发送事件累计区间包含软件和流水等待，不能视作隔离的链路耗时。

Profiling首个预热block和正式block各64次rank payload检查通过；连同性能首个预热block，本次共192次rank payload检查，位差异及NaN为0，reduce输出保持未写入。这不构成完整Combine reduce/restore正确性验证。Profiling时钟误差界P50为1.092μs、P95为2.616μs、最大2.950μs。Profiling导出时两台均为8卡空闲，临时挂载为0。

版本化结果为 [2026-12-17-pod3-pushonly-rankoffset-abba.json](results/2026-12-17-pod3-pushonly-rankoffset-abba.json)，保存配置、脚本与二进制身份、偏移证明、性能分布/配对统计/逐rank P50、正式四帧及校验范围。完整原始记录和trace保留在绿区 `D:\1-code\261209_mega\profiling\1217_pod3_rankoffset_abba_ep16`：

- 性能汇总：根目录的 `perf-summary.json`；原始记录：`raw\perf-export02`。
- Profiling汇总：`profiling\profile-summary.json`；原始记录：`profiling\raw\profile-export01`。
- 四帧BIN/JSON：`profiling\abba00_A_bank0`、`profiling\abba01_B_bank1`、`profiling\abba02_B_bank0`、`profiling\abba03_A_bank1`，每目录16对。

服务器配方分别位于 `/home/cyj/combine32-compare/pod3rankoffset1217/ep16/recipe` 和 `/home/cyj/combine32-compare/pod3rankprofile1217/ep16/recipe`。产品原生kernel及TileXR库没有纳入新的修改；token-major第一步仍按存在问题处理，未回退，第二至第五步仍未实施。

### 同配置一次独立性能复测

任务 `pod3-rankoffset-perf-retest1217`、iteration 1在58、59上完成一次新的性能用例，控制器于12:45:06.082 UTC退出0。固定操作脚本为 [95618db2](https://github.com/LingquLab/CrossZoneScript/blob/95618db2a63995f48a9050c533a0f653cd01c2b6/pod3_16/rank_offset_retest1217.py)。它保留原ABBA worker、偏移实现、原生kernel、TileXR库、shape、逐轮时钟校准、10个预热块和30个正式块；采用独立的进程组及workspace分配、用例名、JIT临时目录和导出目录。新批次通信端口/域号63831/2831用于与旧批次隔离，不改变MTE数据路径。

两台的设备预检和实际测试均持有宿主机统一锁 `/tmp/megamoe-eight-npu.lock`，实际启动前8卡占用检查通过；全部16卡预检退出0。库哈希、benchmark哈希、性能二进制 `d1743d4f…d65592a`、0至15360B的16个rank窗口偏移及562038784B逻辑workspace长度核对通过。该批只启动一个性能用例，未采集profiling，未终止任何进程。

统计口径与首次偏移测试相同：A、B各60个正式样本，每个样本取同次launch全部16个rank的最大kernel耗时；两批分开统计，不将两批混合成一个120样本分布。

| 模式 | 首次P50（μs） | 复测P50（μs） | P50变化 | 首次P95（μs） | 复测P95（μs） | P95变化 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A：slot-major | 55.530 | 56.224 | +1.25% | 58.495 | 58.851 | +0.61% |
| B：token-major | 61.498 | 62.537 | +1.69% | 64.554 | 65.395 | +1.30% |

复测A、B的均值分别为56.288μs、62.564μs。30个配对block中B全部更慢，配对差值中位数6.138μs、均值6.276μs、最小3.530μs、最大9.874μs；块内相对差值中位数10.99%。首次对应中位数为5.840μs、10.45%，两次配对差值中位数相差0.298μs，相对差值中位数相差0.54个百分点。合并分布P50之差与配对差值中位数分别计算。

| bank | 首次A P50（μs） | 复测A P50（μs） | 首次B P50（μs） | 复测B P50（μs） |
| --- | ---: | ---: | ---: | ---: |
| 0 | 55.505 | 55.325 | 60.796 | 61.403 |
| 1 | 55.692 | 56.774 | 62.684 | 63.092 |

本次16个rank的B P50仍均高于A。两次独立运行的总体A/B P50变化均小于2%，P95变化均小于1.4%，并重复观察到B约慢11%的配对差异，因此在这两次同配置采集中结果较一致。当前只有两个独立进程组的证据，不能据此保证长期、其他shape或其他共享机器状态下的稳定性，也不将运行间波动归因到某个具体硬件机制。

160次launch的2560条rank时钟记录完整，误差界P50为1.100μs、P95为2.653μs、最大2.968μs。首个预热块的64次rank payload检查通过，位差异及NaN为0，reduce输出保持未写入；正式计时轮不回读payload。结束及导出回执中的临时挂载均为0，导出时两台各8卡空闲。

复测结果和首次对比已追加到同一版本化JSON的 `performance_retest`、`repeat_comparison` 字段。绿区新根目录为 `D:\1-code\261209_mega\profiling\1217_pod3_rankoffset_retest_ep16`，其中 `perf-summary.json`、`repeat-comparison.json` 和 `raw\perf-export01`分别保存本次汇总、两次运行对比和逐rank原始记录；首次结果未覆盖。服务器配方为 `/home/cyj/combine32-compare/pod3rankretest1217/ep16/recipe`。

## Pod3：稀疏token-major的push-only ABBA性能

### 固定代码与测量范围

本批拉取分支 `codex/megamoe-combine-sentinel-nosync-token-major` 的固定提交 `433b607cfbc9563b37839cf27f98e1d993003941`。该提交将token-major接收布局的routed物理行改为 `2 * (token * TopK + slot)`，有效payload之间留一行空洞。ABBA的A仍为密集slot-major目标行 `slot * 256 + token`；B改为 `2 * (token * 6 + slot)`。kernel只读取metadata中的目标行，模式不进入JIT参数；同一组16个rank、同一份编译后二进制及workspace内切换A/B，源payload、源地址、发送顺序、目标rank和10240B单条搬运量固定，不传输空洞。

节点仍为pod3的58、59，各8卡，工作根目录为 `/home/cyj`。配置保持EP16、每rank BS256、H5120、I2304、E384、TopK6、Shared1、BF16、LL1、MTE、balanced、每专家64行；继续采用 `global_rank * 1024B` 逻辑窗口偏移、`TileXRCommInitRankWithSharedQpDomain` 和 `memoryOnlyDomain=false`。TileXR库仍为 `ce5567f8e3d117a7b443095f49a37917ebcc0450d4ceb094c0afed3b6619104b`。使用既有push-only诊断补丁，仍关闭reduce、接收探测和restore。

新布局的routed区域为3072个物理行，B只写其中偶数行，最后一个payload行为3070；Shared后缀从3072行开始、连续256行。每个bank为3328行、34078720B（32.5MiB），两个bank合计65MiB。逻辑workspace为593496064B；此前密集版为562038784B、每bank1792行。A/B每轮均在计时外将全部3072个物理routed行填NaN，并按相同方式初始化Shared后缀。A也使用这个扩大的bank，不单独换回旧workspace。

因此本批按新API布局重建Host `_C` 扩展；两节点共用同一文件，SHA256为 `9c47095fda30729cdc631fa8eec7dfd433c1c6fa32176cebde491973a610f5cc`，大小8447256B。保留此前的CANN9.2.1 Host兼容处理，仅为不可用的batched_syrk API提供报错stub。绿区Git归档的CRLF经固定提交的LF哈希校验后机械归一化，再应用原有诊断补丁；原归档及失败日志保留。构建任务 `pod3-sparse-source-build1217`、iteration 3成功，没有运行NPU测试或import探测。

### 资源门禁、样本与校验

操作脚本固定为 [d6c1ddd3](https://github.com/LingquLab/CrossZoneScript/blob/d6c1ddd339ed8aa8a5dc272ba4be9b440dbca15d/pod3_16/sparse_abba1217.py)，worker SHA256为 `38b86b0a1b6451f3d044135c1a9ccd7e6678779e4b6b3f2de5b19cf21fdd52e2`。首轮预检通过后，临启动复查发现58有1张卡占用，退出3并让出资源；只读检查确认两节点均未创建性能case、未保存rank记录，也无本任务活动进程。任务 `pod3-sparse-abba-perf1217`、iteration 2恢复等待，在两台全部空闲后完成一个性能用例，控制器于15:19:42.061 UTC退出0。两台实际测试均持宿主机统一锁 `/tmp/megamoe-eight-npu.lock`，未终止任何进程，收尾临时挂载为0。

10个预热ABBA block之后测量30个正式block，bank顺序0/1/0/1。共40次预热和120次计时launch，A、B各60个正式样本，每个布局/bank组合各30个；每轮在计时外校准时钟并对齐rank启动。每个正式样本先取16个rank的最大kernel耗时，再分别统计A/B。块内配对先计算两次B的均值减去两次A的均值，再统计30个差值；它与两个合并P50相减不是同一统计量。

两节点所有rank的目标kernel SHA256均为 `f02ed3d4ea0609c29f09d462cf97567a9fc4aefb7f0d645e49d01e3083c4d203`，每rank运行前后及A/B内部一致。首个预热块的64次rank payload校验通过，32次B模式rank空洞检查确认奇数行仍为NaN；reduce输出保持未写入，不验证reduced结果。正式计时轮不回读payload。2560条rank时钟误差界记录的P50为1.083μs、P95为2.780μs、最大3.008μs。本批没有采集profiling。

### 性能与密集布局参考

| 模式 | 本批P50（μs） | 本批P95（μs） | 本批均值（μs） | 上次密集版P50（μs） | P50变化 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A：密集slot-major | 56.466 | 58.115 | 56.425 | 56.224 | +0.43% |
| B：稀疏token-major | 60.851 | 63.605 | 61.126 | 62.537 | −2.70% |

B的P95相比上次密集token-major的65.395μs降低2.74%。本批30个配对block中B仍全部更慢，配对差值中位数4.891μs、均值4.701μs、最小2.308μs、最大7.382μs，块内相对差值中位数8.69%。上次密集版对应中位数为6.138μs、10.99%。本批合并P50之差为4.384μs；该差值与配对中位数分开报告。

| bank | A P50（μs） | B P50（μs） |
| --- | ---: | ---: |
| 0 | 55.977 | 60.938 |
| 1 | 57.035 | 60.763 |

本批16个rank的B P50均高于A。该次稀疏结果相对上次密集版有小幅改善，但仍保留B慢于A的差异。两批使用不同进程组、workspace分配、kernel二进制及Host扩展，接收bank大小与初始化范围也随新布局变化；跨批次差值不能单独归因于稀疏地址排列。本批只有一个独立进程组，30个ABBA块不作为30次独立进程复测，也没有新profiling用于拆分阶段或定位硬件原因。

版本化汇总为 [2026-12-17-pod3-pushonly-sparse-abba.json](results/2026-12-17-pod3-pushonly-sparse-abba.json)，保存版本、二进制身份、配置、锁证明、完整汇总分布、配对统计和逐rank P50。原始记录保留在绿区 `D:\1-code\261209_mega\profiling\1217_pod3_sparse_abba_ep16`，其中 `perf-summary.json` 为本批汇总，`dense-reference-comparison.json` 为密集参考对比，`raw\perf-export01` 为逐rank原始记录；旧批次未覆盖。代码目录为 `/home/cyj/combine32-compare/pushonly1217-sparse433b607`，配方为 `/home/cyj/combine32-compare/pod3sparse1217/ep16/recipe`，调度回执为相邻的 `reports/perf`。导出时58为7卡空闲、1卡占用，59为8卡空闲；该快照发生在测试完成后，不据此判断计时阶段的占用。
