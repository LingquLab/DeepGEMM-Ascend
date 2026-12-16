# Sentinel EP16 性能与 profiling（2026-12-16）

本页记录缓存修复、Cast与累加融合、TileXR改造前旧版，以及token-major第一步的EP16、BS256、MTE、balanced性能复测。最新token-major候选 `0d16941` 的P50为114.378μs，比同批融合版基线 `d6e8024` 的95.475μs高19.80%；两版冷启动和profiling输出检查通过。第一步是否保留待用户确认，结果与绿区路径见文末。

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

候选P50增加18.903μs（19.80%），P95增加25.999μs（25.53%）。三次独立运行均出现回退，单独改变接收布局在本配置下没有带来性能收益。回退原因尚未分解，建议先分析本轮profiling，再决定是否保留。按照逐项确认的要求，本轮停在第一步，等待用户判断；后续步骤的潜在收益尚未验证。

### 绿区profiling与原始记录

根目录：`D:\1-code\261209_mega\profiling\1216_tokenmajor_ep16`。

- 融合版基线profiling：`bs256_mte_baseline`。
- token-major候选profiling：`bs256_mte_tokenmajor`。
- 每个目录包含rank00至rank15的16对BIN/JSON，共32个BIN和32个JSON；记录完整，无丢失。
- `summary.json`保存两版性能、各次运行、P50比较和profiling路径，`REPORT.md`保存测量说明。
- `raw\export01`保存两组profiling及六组性能用例的原始记录与源码元数据；`progress.json`保存两组正确性、两组profiling及六组性能用例的进度。
- `build-receipt.json`与`setup-receipt.json`保存固定源码、构建及benchmark身份。

Edge对两版rank0和rank15共四份文件的导入抽检通过，显示32条AIC及64条AIV轨道，编号递增。采集结束时节点66、67全部NPU空闲，临时镜像挂载均为0。
