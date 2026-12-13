# PR3 能力矩阵

**性能对照口径已审计：** 跨Dispatch算法、端口或独立准备窗口的百分比已撤回；参见[审计记录](megamoe/pr3-performance-comparison-audit-20261213.md)。同配置配对与单侧记录分开，不用正确性输出匹配代替性能配置匹配。

## 绿区32p补测与64p恢复排队

**32p已恢复，E192专家减半用例优先。** E384 URMA WRITE非full保留62/72；E192主矩阵48/252，仅GMM/MTE准备12项、仅MTE Dispatch/MTE准备12项、MTE Dispatch＋GMM/MTE准备12项、GMM＋Combine/MTE准备12项通过，参考证据及cleanup确认。full已验收4/4窗（native/A1、tilexr/B1、tilexr/B2、native/A2），每窗12项、每case30轮，384份逐rank输出和cleanup通过；这些单窗不追加配对进度。修正后的CPU汇总已正常退出，但stdout 231995字节超过Bridge 65536字节上限，返回NEEDS_HUMAN，尚未验收统计。现仅读已保存汇总文件精简导出12项分位数，不重复汇总、不访问服务器或重跑NPU；输出验收前不追加配对进度。首次CPU契约FAIL及四窗PASS分别保留。B1已通过独立只读复验：384份记录、固定worker对齐契约、clock共同参考、A1输出指纹和cleanup均验收完成。缺失字段通过固定源码SHA及明确at-first入参证明，未补字段、未改原样本、未重跑NPU，原EXEC FAIL保留；后续NPU窗口仍须实时资源和Host锁复核。64p原等待条件不变。

32p使用65–68各0–7卡，各窗口单独设置启动期限和超时；64p的57–64等待外部autotest整批结束后再复核资源，不以短暂空闲放行。clock保持开启且仅at-first，timer0/1分别测试。下方32p历史表默认E384，E192单独列明；16p历史矩阵保留原验证范围，不能替代本轮32p或64p验收。

| 规模 | full MTE/MTE | full MTE/URMA6 | full 6+2 | 其他op-mode |
| --- | --- | --- | --- | --- |
| 32p | **六BS×T0/T1完整ABBA通过，每侧60轮** | **六BS×T0/T1完整ABBA通过，每侧60轮** | **六BS×T0/T1完整ABBA通过，每侧60轮** | **MTE六种非full模式六BS×T0/T1配对全部通过，每侧30轮**；**URMA6六项非full也已通过**；**URMA6+2六项也全部通过** |
| 64p | 此前BS32×T0/T1两侧通过；六BS Native A1通过，TileXR B1输出校验失败，ABBA未完成；历史失败保留 | 新原生A1共12项PASS；TileXR B1约152秒以143提前退出，cleanup未确认，ABBA为1/4窗口 | Native BS64双T PASS、cleanup确认；TileXR B1同步507015、0采样、cleanup未确认 | 未测，待full通过后接续 |

32p测试候选718e93f，已同步到PR3的源码修正包括EP32入口、正2次幂拓扑检查及遗漏的32p时钟邮箱校验。固定wheel与环境、绝对耗时/百分比、尾部分布及失败边界见[32p报告](megamoe/pr3-green-32p-20261212.md)；64p见[独立进度](megamoe/pr3-green64-perf-20261212.md)。尚未完成或失败的窗口不纳入正式配对。

### 本轮32p覆盖与剩余缺口

**E192优先补测：** 原E384保留；192专家、每rank6，已通过配置共48/252。四机CPU布局一致，设备验证只覆盖已列明模式、策略和BS。见[E192报告](megamoe/pr3-green32-e192-20261213.md)和[追加计划](megamoe/results/pr3-green32-half-experts-plan-20261213.json)。

本轮已验收的数据固定为clock1/at-first、LL1、BF16、balanced，六BS×T0/T1；下方16p历史表不替代32p证据。六种阶段模式均按实际执行阶段解释，关闭Combine时URMA策略只用于区间外准备，不表示区间内发生URMA Combine。

| 32p项目 | 当前证据 | 后续状态 |
| --- | --- | --- |
| full：MTE、URMA6、URMA6+2 | 三套六BS完整ABBA通过，每case每侧60正式轮 | 已完成 |
| 六种非full：MTE | 六BS配对全部通过，每case每侧30正式轮、参考一致、收尾确认 | 已完成 |
| 六种非full：URMA6、URMA6+2 | 06:07确认两种端口策略各六项全部通过，总进度12/12，参考一致、收尾确认 | 阶段配对已完成 |
| URMA WRITE Dispatch参考 | MTE Combine路径扩容后BS32有完成记录，BS1024发生507015、收尾未确认 | URMA6 Combine的full六BS/T0/T1通过，每case30轮、指纹一致及cleanup确认；MTE失败保留 |
| URMA WRITE full / URMA6+2 | 原窗bind 41300失败；修正为11583后，最后BS1024/T1 timer预热出现507015 | 原窗三项独立指纹通过；重试11项记录齐全但未独立复核指纹。两窗FAIL、最终cleanup未确认，停止复跑 |
| URMA WRITE阶段裁剪 | BS1024/T0/T1的纯Dispatch、Dispatch＋GMM及Dispatch＋URMA6 Combine通过，cleanup确认 | Dispatch＋MTE Combine在T0复现507015，收尾未确认；有限单窗差异不证明根因 |
| URMA WRITE阶段性能 | 保存窗口20项已提取，新增仅GMM五BS后5种模式的六BS性能齐全，六口非full总覆盖62/72项；原生历史MTE Dispatch参考，不是ABBA | Combine BS32/T1 timer校验异常、最终cleanup未确认；纯GMM启动前因67/68 busy拒绝、未启动NPU，第8轮排队已取消且未启动NPU；当前优先E192，E384剩余Combine暂缓；BS128 phase及BS1024 MTE准备隔离记录分列；[性能JSON](megamoe/results/pr3-green32-urma-stage-performance-20261213.json) |
| 端口auto | BS32/T0/T1/C1的dispatch-combine、no-combine、no-dispatch三组auto配对通过，参考一致、cleanup确认 | 包含一窗Native保存记录重验；两轮原FAIL保留，不扩大至其他BS |
| 内部阶段计时 | 六BS/T1内部Combine包络记录核验通过：MTE、URMA6、URMA6+2各四种含Combine模式，两侧共24窗口、32rank×30轮 | 包络包含等待与重叠；BS32的dispatch-combine/no-combine两侧T0/T1 MTE投影phase通过，六口URMA细分phase见下行 |
| URMA细分phase | **TileXR六口BS128七模式×T0/T1/C1共14项通过**；每rank96lane、零丢失、阶段排除及cleanup确认 | full匹配原生MTE输出指纹；无原生phase配对，其他BS及6+2未测；[验收JSON](megamoe/results/pr3-green32-urma-raw-phase-20261213.json) |
| clock0及其他路由 | 未纳入本轮固定clock1、balanced配置 | 不从16p历史或本轮其他配置扩大结论 |

`every`继续关闭；LL0、RMSNorm及FP32输出不属于本阶段入口已支持范围，不将“不支持”填写为“未测通过”。32p当前优先E192，E384其余缺口待E192完成后接续；不能仅凭主矩阵完成宣布全能力矩阵完成。


**缩写图例：** T0＝`--timer 0`，关闭算子内部打点；T1＝`--timer 1`，开启算子内部打点；C0＝`--clock-align 0`，关闭时钟对齐；C1＝`--clock-align 1`，开启时钟对齐。T与C是独立开关，`T0/T1/C1`表示分别运行“timer0＋clock1”和“timer1＋clock1”两组；耗时列`T0 / T1`也按这个顺序排列。timer关闭仍可通过NPU stream event采样整体耗时，不代表没有计时；clock仅使用at-first，every暂不支持。

仅按“原生旧入口 / TileXR”分列，MTE/URMA是参数组合。TileXR列中，**当前候选已实机验证**加粗，*已实现但未完成当前匹配实测*使用斜体；不支持保持普通字体。历史记录单列说明，不能代替新入口的验证。

本轮URMA6准备配置的dispatch曾在BS256/T0基础正确性的ring容量检查中间歇失败，后续两轮诊断未复现，根因尚未闭环；该失败组排除正式性能，保留原回执并整组重采。详见[失败与复现边界](megamoe/pr3-modes-fixed-16p-20261211.md#dispatch--urma6准备配置的间歇容量检查失败)。单元格通过仅覆盖所列有限用例，不表示已证明长期稳定。

当前修正`20f89ab`针对无GMM调用的块数清理竞态：所有AIC在会合前缓存清理范围，之后core 0才可清零共享块数。**原失败BS512/T0、BS512/T1及full BS128/T0均完成16p三轮基础校验和10预热＋30正式，progress归零、原生参考SHA及前后空闲检查通过**；六BS正式配对已严格验收12/12项，计划内配对已结束。下方`74c0eca`的full正式数据和既有局部通过记录保留固定版本范围，不能代替新候选的全矩阵回归。此前输入缓存和发布协议试验均已撤回；不将原生新增裁剪失败等同于PR1已有full旧API失败。

性能差距已通过[端口与完成协议两轮16p对照定位](megamoe/pr3-perf-diagnosis-20261211.md)。代码现已接入匹配端口及批次末尾CQE/SQ frontier回收，先发布再做实机回归。28项Python CPU、C++QP排列与4项设备头编译检查通过；74c0eca五项16p full冒烟通过，MTE/MTE、URMA6、URMA6+2三套正式ABBA已完成。full行已更新为三套修复后数据，其他行历史范围不扩为新代码全矩阵通过。

修复后full已完成三套同算法ABBA对照，以及URMA Dispatch＋MTE/URMA6两套各两组正式采样，均六BS×T0/T1/C1。原生16p无URMA Dispatch，后两套只作不同Dispatch算法参考。此前未修复版本的[同MTE Dispatch诊断](megamoe/pr3-16p-mte-urma-full-20261211.md)与[不同Dispatch诊断](megamoe/pr3-16p-urma-full-20261211.md)保留历史范围，不替代本轮数据。

此前在a5-31-22（177.31.22.1）和a5-31-23（177.31.23.1）各0–7、共16p，完成当前七项控制隔离与参考校验用例后，按用户要求停止测试。七项数值/控制来源验收通过；六项原控制器通过，第七项测试体退出0、独立资源后查安全，但原即时后查失败回执保留。该组用于功能调试，不纳正式性能对照，见[本组验证记录](pr3/validation-16p-control.md)。

## 算子模式

下方各模式性能小表并列原生、TileXR绝对耗时与百分比，均来自同一批已验收样本；每列的T0/T1为timer0/1，单位µs。每轮取 16 rank 中最慢值，再统计 P50；full 每侧60轮，非full每侧30轮。clock1/at-first、10轮预热、phase0，BS均为每rank token数；不能将两个单元格的T0/T1当作不同后端。原生新增裁剪的标注保留，不将其称为已有旧API。

共同配置为22/23各0–7，H5120/I2304、E384/topk6/shared1、clamp10、LL1、balanced、BF16输出、FP8输入/SF与routed FP4/shared FP8权重，最大分配容量1024。计时为选中融合launch的stream event，准备、校验、JIT和clock校准在区间外。input5280B/token、另72B元数据；Combine10240B/route。每卡32AIC/64AIV，最多32个Combine发送角色，实际活跃lane未采集；通信模式每rank15peer、120无向卡对/240方向，其中跨机64对/128方向，逻辑双向、瞬时并发和每peer带宽未采集。仅GMM的被测区间无通信payload；CCU payload、Loop/MS/bank不适用。完整极值、P95、rank极差和失败边界保留在各行链接的报告中。

| 能力/参数 | 原生旧入口 | TileXR | 性能明细 |
| --- | --- | --- | --- |
| `full` | **PR1 MTE Dispatch下MTE/MTE、URMA6、URMA6+2三套六BS/T0/T1/C1各60轮通过** | **修复版同三套配置全部通过，跨后端逐rank SHA一致**；**URMA Dispatch＋MTE/URMA6两套full六BS×T0/T1/C1、每case60轮通过**（原生16p无同Dispatch算法基线） | [绝对耗时与差异](#full-性能) |
| `dispatch` | **新增原生融合阶段裁剪；非已有旧API**；原DeepEP通信API另计；已完成MTE、URMA6配对 | **MTE、URMA6六BS×T0/T1/C1，每case30轮，正确性、timer/clock及收尾验收通过**；**另有URMA Dispatch：BS128/T0/T1/C1/phase1各30轮通过**；*其余BS纯URMA Dispatch未测* | [绝对耗时与差异](#dispatch-性能) |
| `combine` | **新增原生融合阶段裁剪；非已有旧API**；原DeepEP通信API另计；已完成MTE、URMA6配对 | **MTE、URMA6六BS×T0/T1/C1，每case30轮，正确性、timer/clock及收尾验收通过** | [绝对耗时与差异](#combine-性能) |
| `no-combine` | **新增原生融合阶段裁剪；非已有旧API**；已完成MTE、URMA6配对 | **MTE、URMA6六BS×T0/T1/C1，每case30轮，正确性、timer/clock及收尾验收通过** | [绝对耗时与差异](#no-combine-性能) |
| `no-dispatch` | **PR1原no-dispatch冻结重放API**；已完成MTE、URMA6配对 | **MTE、URMA6六BS×T0/T1/C1，每case30轮，正确性、timer/clock及收尾验收通过** | [绝对耗时与差异](#no-dispatch-性能) |
| `dispatch-combine` | **新增原生融合阶段裁剪；非已有旧API**；原DeepEP通信API另计；已完成MTE、URMA6配对 | **MTE、URMA6六BS×T0/T1/C1，每case30轮，正确性、timer/clock及收尾验收通过** | [绝对耗时与差异](#dispatch-combine-性能) |
| `no-dispatch-combine` | **新增原生融合阶段裁剪；非已有旧API**；已完成MTE、URMA6配对 | **MTE、URMA6六BS×T0/T1/C1，每case30轮，正确性、timer/clock及收尾验收通过** | [绝对耗时与差异](#no-dispatch-combine-性能) |
| `baseline`非融合八步 | 原有DeepEP/GMM入口保留 | 不支持 | 不适用 |

历史五组参数×七模式共35组合、各16rank×三轮的记录保留；本轮控制与参考实现已变，不能将历史结果扩为当前全矩阵通过。

## 各模式性能明细

**路径图例：** `Dispatch/Combine`只表示被测mode实际执行的通信引擎。关闭的阶段一律记为`-`：`no-dispatch`为`-/MTE`或`-/URMA6`，`no-combine`为`MTE/-`，仅GMM为`-/-`，纯dispatch为`MTE/-`或`URMA/-`。样本组P1/P2分别对应原报告中MTE组、URMA6组的区间外参考准备与采样批次，仅用于区分既有数据，不表示被裁阶段仍在通信。区间外准备、clock与控制校验另计。

以下均引用已有验收记录，不新增或替换样本。PR3双机16p与PR6单机8p分开列出，开关和轮数按各段说明，不能跨段混用。每行列出timer0/1两种配置的P50绝对耗时与差异，单位µs，正差表示TileXR更慢。full为原生旧API；no-dispatch为PR1冻结重放API；其余五模式为新增原生融合裁剪。

### full 性能

| Dispatch/Combine | BS/rank | 原生 T0 / T1（µs） | TileXR T0 / T1（µs） | 差异 T0 / T1 |
| --- | ---: | ---: | ---: | ---: |
| MTE/MTE | 32 | 186.577 / 191.246 | 186.263 / 190.650 | -0.17% / -0.31% |
| MTE/MTE | 64 | 188.403 / 193.291 | 188.095 / 192.952 | -0.16% / -0.18% |
| MTE/MTE | 128 | 192.640 / 198.452 | 192.270 / 198.682 | -0.19% / +0.12% |
| MTE/MTE | 256 | 217.035 / 226.092 | 217.033 / 227.154 | -0.00% / +0.47% |
| MTE/MTE | 512 | 337.409 / 344.350 | 336.174 / 343.855 | -0.37% / -0.14% |
| MTE/MTE | 1024 | 655.197 / 662.364 | 646.362 / 652.780 | -1.35% / -1.45% |
| MTE/URMA6 | 32 | 195.830 / 201.451 | 196.453 / 200.639 | +0.32% / -0.40% |
| MTE/URMA6 | 64 | 197.509 / 203.066 | 201.011 / 203.854 | +1.77% / +0.39% |
| MTE/URMA6 | 128 | 201.697 / 206.928 | 207.888 / 212.870 | +3.07% / +2.87% |
| MTE/URMA6 | 256 | 221.601 / 232.010 | 224.426 / 235.094 | +1.27% / +1.33% |
| MTE/URMA6 | 512 | 367.247 / 374.578 | 370.401 / 377.402 | +0.86% / +0.75% |
| MTE/URMA6 | 1024 | 673.254 / 680.075 | 676.185 / 681.748 | +0.44% / +0.25% |
| MTE/URMA6+2 | 32 | 195.372 / 201.213 | 196.643 / 200.421 | +0.65% / -0.39% |
| MTE/URMA6+2 | 64 | 197.389 / 203.151 | 200.375 / 203.499 | +1.51% / +0.17% |
| MTE/URMA6+2 | 128 | 201.778 / 207.054 | 206.628 / 211.669 | +2.40% / +2.23% |
| MTE/URMA6+2 | 256 | 219.912 / 230.757 | 222.772 / 233.319 | +1.30% / +1.11% |
| MTE/URMA6+2 | 512 | 357.851 / 364.971 | 361.207 / 368.415 | +0.94% / +0.94% |
| MTE/URMA6+2 | 1024 | 654.815 / 661.406 | 658.252 / 663.668 | +0.52% / +0.34% |

[完整分布、P95、rank极差及验证边界](megamoe/pr3-full-fixed-16p-20261211.md)。

### URMA Dispatch full：原生通信域与TileXR对照（EP16，PR6扩展）

**本表补齐了原生HCCL/Hcomm通信域的16p URMA Dispatch full，与TileXR使用同一候选ca648eb对照。** Native API的EP16规模校验、双URMA和timer入口在PR6扩展中开放，不是把PR1已有旧API重新命名为URMA基线。两侧保留相同融合调度及首块MTE策略；下方数值与旧74c0eca单侧记录分开，不混用候选。

22/23各0–7，full，BS32–1024，H5120/I2304、E384/topk6/shared1、clamp10、LL1、balanced、BF16输出，最大分配1024。T0/T1分别为timer0/1，C1/at-first、lead200000µs、phase0，四组ABBA各10预热＋30正式，每侧60轮；NPU stream event取每轮16rank最慢耗时后统计P50。准备、建域、JIT、clock校准和校验在event外。下表仅列已完成整套ABBA的配置，正确性、独立原生输出参考、端口、timer/clock及纳入统计组的前后16卡idle均通过。

| Dispatch/Combine | BS/rank | 原生通信域 T0 / T1（µs） | TileXR T0 / T1（µs） | 差异 T0 / T1 |
| --- | ---: | ---: | ---: | ---: |
| URMA/URMA6 | 32 | 304.088 / 314.684 | 300.491 / 324.911 | -1.18% / +3.25% |
| URMA/URMA6 | 64 | 368.418 / 384.141 | 376.122 / 391.433 | +2.09% / +1.90% |
| URMA/URMA6 | 128 | 384.799 / 398.520 | 393.624 / 407.272 | +2.29% / +2.20% |
| URMA/URMA6 | 256 | 432.640 / 452.171 | 452.655 / 467.765 | +4.63% / +3.45% |
| URMA/URMA6 | 512 | 574.714 / 603.005 | 581.397 / 603.435 | +1.16% / +0.07% |
| URMA/URMA6 | 1024 | 811.902 / 834.333 | 825.219 / 849.312 | +1.64% / +1.80% |

正数表示TileXR更慢；这是full时延差，不是单独建域成本或纯Dispatch带宽。组间曾等待外部资源锁，组P50与完整尾部均保留；未锁频/采功耗，不能将全部差异归因于通信域。input5280B/token＋72B元数据，Combine10240B/route；32AIC/64AIV、最多32个Combine发送角色，实际活跃lane未采。Dispatch每rank15peer、全局120卡对/240方向；URMA Combine跨机8peer/rank、64卡对/128方向，同机仍MTE；逻辑双向，瞬时并发及每peer带宽未采，CCU payload、Loop/MS/bank不适用。

[新候选完整P95/极值、组间漂移、计时边界与归档](https://github.com/LingquLab/DeepGEMM-Ascend/blob/codex/pr3-ep8-urma63/docs/megamoe/pr6-native16-urma-full-20261212.md)。旧PR3 74c0eca的URMA Dispatch单侧结果保留在[历史full报告](megamoe/pr3-full-fixed-16p-20261211.md)，不当作本轮原生配对。

URMA/MTE当前仅完成BS32/T0冒烟，六BS正式配对尚未完成：首次原生组在HCCL预热阶段报AICPU初始化异常，尚未进入full；保留原回执并继续诊断，不把该配置标为正式性能通过。

### 原生与TileXR的URMA/URMA6对照（PR6扩展，EP8）

**这是PR6的单机EP8扩展数据，不是PR3原生16p旧API对照。** 两侧均执行URMA Dispatch＋URMA v0 Combine：原生为新增Hcomm TokenWriter Dispatch＋Jetty Combine，TileXR使用同一融合调度及shared-QP域。仅full、T0/C0、phase0；原生A1→TileXR B1→TileXR B2→原生A2，每组10预热＋30正式，每侧合并60轮，stream event取每轮8rank最大值后统计P50。

实测9f82471加两项本地CANN兼容补丁；绿区141.62.19.63、容器deepep_pr3_8p_63_rdma、设备0–7、CANN9.2.1、TileXR365cb557。H5120/I2304、E384/topk6/shared1、clamp10、LL1、balanced、FP8激活/FP4权重/BF16输出、最大分配1024，无RMSNorm。控制分别为HCCL与同域TileXR Host bootstrap，无Gloo；跨后端输出精确一致，前后八卡idle、收尾通过。

| BS/rank | 原生 URMA/URMA6 P50（µs） | TileXR URMA/URMA6 P50（µs） | 差异 |
| ---: | ---: | ---: | ---: |
| 32 | 625.579 | 641.351 | +2.52% |
| 64 | 660.477 | 699.282 | +5.88% |
| 128 | 647.362 | 670.601 | +3.59% |
| 256 | 686.218 | 727.403 | +6.00% |
| 512 | 875.820 | 969.887 | +10.74% |
| 1024 | 1326.548 | 1381.728 | +4.16% |

本组P95差异为+3.12%～+46.33%，BS512的P50差距最大；未定时同步放行、未记录锁频/功耗轨迹，不能将尾部差异全部归因于通信域。不是纯Dispatch传输耗时，也没有把蓝区新抽样与这份旧绿区ABBA混在一起。input5280B/token＋72B元数据，Combine10240B/route；32AIC/64AIV、最多32个Combine发送角色，实际活跃lane未采集。每rank7peer、全局28无向卡对/56方向，逻辑双向；瞬时并发及每peer带宽未采集，CCU payload、Loop/MS/bank不适用。

[PR6完整P95/P99、极值与原始证据位置](https://github.com/LingquLab/DeepGEMM-Ascend/blob/284702e3e0f23c5b6dee7af85262f76acd5f0071/docs/megamoe/pr3-ep8-full-20261212.md)。原生URMA Dispatch的纯dispatch配对性能尚无本组记录，不能把full当作纯dispatch。

### dispatch 性能

**独立B16诊断：** [BS32/T0/C1的原生与TileXR纯URMA Dispatch配对](megamoe/pr3-blue16-urma-dispatch-20261213.md)已通过；使用独立16p Host及writer候选，不扩大下方原固定版本矩阵的范围。

| Dispatch/Combine | 样本组 | BS/rank | 原生 T0 / T1（µs） | TileXR T0 / T1（µs） | 差异 T0 / T1 |
| --- | --- | ---: | ---: | ---: | ---: |
| MTE/- | P1 | 32 | 50.657 / 54.768 | 49.828 / 54.959 | -1.63% / +0.35% |
| MTE/- | P1 | 64 | 52.351 / 56.683 | 52.900 / 56.949 | +1.05% / +0.47% |
| MTE/- | P1 | 128 | 55.349 / 59.364 | 56.604 / 60.550 | +2.27% / +2.00% |
| MTE/- | P1 | 256 | 75.040 / 76.712 | 65.357 / 70.242 | -12.90% / -8.43% |
| MTE/- | P1 | 512 | 129.737 / 131.922 | 110.950 / 113.845 | -14.48% / -13.70% |
| MTE/- | P1 | 1024 | 239.422 / 240.633 | 195.522 / 196.596 | -18.34% / -18.30% |
| MTE/- | P2 | 32 | 50.620 / 54.222 | 49.144 / 53.403 | -2.92% / -1.51% |
| MTE/- | P2 | 64 | 52.647 / 56.618 | 52.437 / 57.150 | -0.40% / +0.94% |
| MTE/- | P2 | 128 | 55.687 / 60.387 | 55.753 / 59.943 | +0.12% / -0.74% |
| MTE/- | P2 | 256 | 74.996 / 77.027 | 74.128 / 75.819 | -1.16% / -1.57% |
| MTE/- | P2 | 512 | 129.888 / 132.037 | 129.880 / 131.312 | -0.01% / -0.55% |
| MTE/- | P2 | 1024 | 238.272 / 241.968 | 237.555 / 240.193 | -0.30% / -0.73% |

[完整分布、P95、rank极差及验证边界](megamoe/pr3-modes-fixed-16p-20261211.md)。

### URMA Dispatch：纯dispatch能力抽样（PR3，EP16）

以下确实只执行URMA Dispatch，被测launch不执行Combine；URMA Combine策略只用于区间外准备。BS128、T0/T1/C1、phase1、每case16rank×30正式轮，代码20f89ab；模型和event口径同EP16能力抽样。原生16p本次仅补full，尚无纯dispatch同算法入口和配对，因此本行没有原生配对百分比，其他五档BS的纯URMA Dispatch尚未补测。

| 实际执行路径 | BS/rank | TileXR T0 / T1 P50（µs） |
| --- | ---: | ---: |
| URMA/- | 128 | 253.077 / 258.912 |

[纯URMA Dispatch及其余七模式的能力抽样证据](megamoe/pr3-capabilities-16p-20261212.md)。

### combine 性能

| Dispatch/Combine | 样本组 | BS/rank | 原生 T0 / T1（µs） | TileXR T0 / T1（µs） | 差异 T0 / T1 |
| --- | --- | ---: | ---: | ---: | ---: |
| -/MTE | P1 | 32 | 31.063 / 42.447 | 30.319 / 42.325 | -2.40% / -0.29% |
| -/MTE | P1 | 64 | 32.078 / 44.482 | 32.366 / 46.505 | +0.90% / +4.55% |
| -/MTE | P1 | 128 | 49.182 / 54.449 | 48.615 / 54.542 | -1.15% / +0.17% |
| -/MTE | P1 | 256 | 88.368 / 90.067 | 86.590 / 89.062 | -2.01% / -1.12% |
| -/MTE | P1 | 512 | 165.655 / 166.583 | 162.319 / 164.944 | -2.01% / -0.98% |
| -/MTE | P1 | 1024 | 321.951 / 321.733 | 313.500 / 315.865 | -2.62% / -1.82% |
| -/URMA6 | P2 | 32 | 46.959 / 60.662 | 42.961 / 56.904 | -8.51% / -6.19% |
| -/URMA6 | P2 | 64 | 55.115 / 70.750 | 55.121 / 68.410 | +0.01% / -3.31% |
| -/URMA6 | P2 | 128 | 71.062 / 90.829 | 68.811 / 87.452 | -3.17% / -3.72% |
| -/URMA6 | P2 | 256 | 109.677 / 133.525 | 107.869 / 129.337 | -1.65% / -3.14% |
| -/URMA6 | P2 | 512 | 183.955 / 192.824 | 182.685 / 193.527 | -0.69% / +0.36% |
| -/URMA6 | P2 | 1024 | 311.746 / 317.102 | 309.163 / 313.412 | -0.83% / -1.16% |

[完整分布、P95、rank极差及验证边界](megamoe/pr3-modes-fixed-16p-20261211.md)。

### no-combine 性能

| Dispatch/Combine | 样本组 | BS/rank | 原生 T0 / T1（µs） | TileXR T0 / T1（µs） | 差异 T0 / T1 |
| --- | --- | ---: | ---: | ---: | ---: |
| MTE/- | P1 | 32 | 184.913 / 186.619 | 183.895 / 186.734 | -0.55% / +0.06% |
| MTE/- | P1 | 64 | 185.895 / 188.459 | 186.007 / 188.331 | +0.06% / -0.07% |
| MTE/- | P1 | 128 | 189.871 / 192.791 | 189.530 / 192.981 | -0.18% / +0.10% |
| MTE/- | P1 | 256 | 210.957 / 216.134 | 211.394 / 216.974 | +0.21% / +0.39% |
| MTE/- | P1 | 512 | 318.494 / 322.315 | 317.274 / 322.218 | -0.38% / -0.03% |
| MTE/- | P1 | 1024 | 613.955 / 617.012 | 612.161 / 615.143 | -0.29% / -0.30% |
| MTE/- | P2 | 32 | 185.211 / 186.716 | 184.947 / 186.637 | -0.14% / -0.04% |
| MTE/- | P2 | 64 | 185.591 / 188.238 | 185.254 / 188.068 | -0.18% / -0.09% |
| MTE/- | P2 | 128 | 189.636 / 192.498 | 188.898 / 192.544 | -0.39% / +0.02% |
| MTE/- | P2 | 256 | 211.244 / 216.682 | 210.734 / 217.226 | -0.24% / +0.25% |
| MTE/- | P2 | 512 | 318.440 / 322.586 | 317.490 / 321.984 | -0.30% / -0.19% |
| MTE/- | P2 | 1024 | 614.037 / 617.011 | 614.134 / 616.699 | +0.02% / -0.05% |

[完整分布、P95、rank极差及验证边界](megamoe/pr3-modes-fixed-16p-20261211.md)。

### no-dispatch 性能

| Dispatch/Combine | 样本组 | BS/rank | 原生 T0 / T1（µs） | TileXR T0 / T1（µs） | 差异 T0 / T1 |
| --- | --- | ---: | ---: | ---: | ---: |
| -/MTE | P1 | 32 | 188.664 / 190.901 | 187.583 / 190.544 | -0.57% / -0.19% |
| -/MTE | P1 | 64 | 187.779 / 193.168 | 189.725 / 192.815 | +1.04% / -0.18% |
| -/MTE | P1 | 128 | 192.065 / 199.141 | 194.551 / 198.932 | +1.29% / -0.10% |
| -/MTE | P1 | 256 | 218.475 / 229.095 | 217.751 / 233.847 | -0.33% / +2.07% |
| -/MTE | P1 | 512 | 338.256 / 342.927 | 337.774 / 342.532 | -0.14% / -0.12% |
| -/MTE | P1 | 1024 | 650.678 / 653.352 | 648.295 / 651.198 | -0.37% / -0.33% |
| -/URMA6 | P2 | 32 | 196.894 / 198.437 | 196.108 / 198.931 | -0.40% / +0.25% |
| -/URMA6 | P2 | 64 | 197.046 / 201.656 | 200.090 / 204.644 | +1.54% / +1.48% |
| -/URMA6 | P2 | 128 | 200.947 / 207.543 | 206.925 / 214.728 | +2.97% / +3.46% |
| -/URMA6 | P2 | 256 | 222.015 / 238.809 | 232.531 / 245.556 | +4.74% / +2.82% |
| -/URMA6 | P2 | 512 | 368.321 / 373.774 | 372.209 / 376.817 | +1.06% / +0.81% |
| -/URMA6 | P2 | 1024 | 674.991 / 682.112 | 681.837 / 686.437 | +1.01% / +0.63% |

[完整分布、P95、rank极差及验证边界](megamoe/pr3-modes-fixed-16p-20261211.md)。

### dispatch-combine 性能

| Dispatch/Combine | 样本组 | BS/rank | 原生 T0 / T1（µs） | TileXR T0 / T1（µs） | 差异 T0 / T1 |
| --- | --- | ---: | ---: | ---: | ---: |
| MTE/MTE | P1 | 32 | 77.569 / 77.275 | 77.057 / 77.020 | -0.66% / -0.33% |
| MTE/MTE | P1 | 64 | 80.560 / 80.630 | 80.376 / 80.730 | -0.23% / +0.12% |
| MTE/MTE | P1 | 128 | 91.378 / 91.619 | 89.579 / 90.869 | -1.97% / -0.82% |
| MTE/MTE | P1 | 256 | 145.748 / 145.726 | 138.744 / 141.067 | -4.81% / -3.20% |
| MTE/MTE | P1 | 512 | 270.889 / 272.164 | 257.109 / 259.087 | -5.09% / -4.80% |
| MTE/MTE | P1 | 1024 | 527.390 / 528.609 | 495.613 / 498.742 | -6.03% / -5.65% |
| MTE/URMA6 | P2 | 32 | 69.173 / 75.518 | 76.019 / 79.646 | +9.90% / +5.47% |
| MTE/URMA6 | P2 | 64 | 76.957 / 82.640 | 82.425 / 87.768 | +7.10% / +6.21% |
| MTE/URMA6 | P2 | 128 | 92.668 / 98.323 | 101.366 / 104.569 | +9.39% / +6.35% |
| MTE/URMA6 | P2 | 256 | 140.730 / 150.890 | 144.579 / 152.604 | +2.74% / +1.14% |
| MTE/URMA6 | P2 | 512 | 251.156 / 254.243 | 256.354 / 260.057 | +2.07% / +2.29% |
| MTE/URMA6 | P2 | 1024 | 473.431 / 476.992 | 478.751 / 482.586 | +1.12% / +1.17% |

[完整分布、P95、rank极差及验证边界](megamoe/pr3-modes-fixed-16p-20261211.md)。

### no-dispatch-combine 性能

| Dispatch/Combine | 样本组 | BS/rank | 原生 T0 / T1（µs） | TileXR T0 / T1（µs） | 差异 T0 / T1 |
| --- | --- | ---: | ---: | ---: | ---: |
| -/- | P1 | 32 | 181.668 / 184.582 | 181.407 / 184.623 | -0.14% / +0.02% |
| -/- | P1 | 64 | 184.086 / 187.105 | 183.985 / 187.166 | -0.05% / +0.03% |
| -/- | P1 | 128 | 190.168 / 193.524 | 189.501 / 193.284 | -0.35% / -0.12% |
| -/- | P1 | 256 | 209.232 / 222.722 | 209.564 / 223.877 | +0.16% / +0.52% |
| -/- | P1 | 512 | 316.414 / 319.992 | 316.154 / 319.577 | -0.08% / -0.13% |
| -/- | P1 | 1024 | 610.089 / 614.514 | 610.135 / 614.269 | +0.01% / -0.04% |
| -/- | P2 | 32 | 181.768 / 184.430 | 181.712 / 185.154 | -0.03% / +0.39% |
| -/- | P2 | 64 | 184.062 / 187.264 | 183.679 / 187.266 | -0.21% / +0.00% |
| -/- | P2 | 128 | 190.143 / 193.750 | 189.702 / 193.973 | -0.23% / +0.12% |
| -/- | P2 | 256 | 209.004 / 222.920 | 209.774 / 223.600 | +0.37% / +0.30% |
| -/- | P2 | 512 | 316.398 / 320.187 | 316.016 / 319.559 | -0.12% / -0.20% |
| -/- | P2 | 1024 | 610.067 / 614.457 | 611.020 / 613.925 | +0.16% / -0.09% |

[完整分布、P95、rank极差及验证边界](megamoe/pr3-modes-fixed-16p-20261211.md)。

## 通信及模型参数

| 能力/参数 | 原生旧入口 | TileXR |
| --- | --- | --- |
| 默认MTE Dispatch＋MTE Combine | 原生kernel保留 | **full六BS/T0/T1/C1正式通过**；**非full已完成：no-combine、no-dispatch、no-dispatch-combine、dispatch、combine、dispatch-combine**；其余按模式行标注 |
| MTE Dispatch＋`--combine-policy urma-v0` | **PR1 full六BS/T0/T1、clock1已测** | **原MTE融合调度＋TileXR shared-QP Combine，EP16 full六BS/T0/T1、clock1已测**；*其他模式与EP64已实现未测* |
| `--dispatch-urma-write` | 原生EP64实验入口保留；**PR6新增EP16 full与TileXR同候选ABBA通过**，不冒充PR1已有旧API | **TileXR持有队列和注册的URMA WRITE Dispatch：full六BS/T0/T1/C1、七模式BS128/T0/T1/C1/phase1通过**；其他BS的非full URMA Dispatch未测 |
| URMA Dispatch＋MTE Combine（`URMA/MTE`） | **PR6原生16p BS32/T0冒烟通过**；*六BS正式配对未完成，HCCL预热异常诊断中* | **full六BS×T0/T1/C1各60轮通过**；auto的BS32/T0、BS512/T1/C1各30轮能力抽样通过 |
| URMA Dispatch＋URMA Combine（`URMA/URMA6`） | **PR6扩展：原生16p full六BS×T0/T1/C1同算法ABBA通过** | **full六BS×T0/T1/C1各60轮通过**；**七模式BS128/T0/T1/C1/phase1能力抽样通过**，被裁阶段不实际执行 |
| 纯URMA Dispatch（`URMA/-`） | 本轮原生16p仅补full；纯dispatch未配对 | **dispatch模式BS128/T0/T1/C1/phase1各30轮通过**；*其余五BS未测* |
| `--combine-policy mte` | 原逻辑保留 | **MTE Dispatch七模式六BS/T0/T1/C1配对通过；URMA Dispatch的full六BS/T0/T1/C1通过**；URMA Dispatch其余模式＋MTE Combine组合未测 |
| `--combine-policy urma-v0` | 原full/no-dispatch保留Hcomm队列；新增裁剪另计 | **MTE Dispatch七模式六BS/T0/T1/C1、URMA Dispatch七模式BS128/T0/T1/C1/phase1通过**；关闭Combine时policy仅在区间外准备使用 |
| `--combine-policy auto` | 原EP/形状策略保留 | **三profile的full BS32/T0、BS512/T1、C1通过，EP16按原策略选择MTE Combine，不固定URMA** |
| 关闭通信阶段时的policy | 新增裁剪也跳过相应阶段 | **关闭的阶段不在被测kernel发送payload**；准备、验证与clock仍可在event外通信 |
| `--urma-ports auto/6/6+2` | **full显式6/6+2六BS/T0/T1/C1正式通过**，原生auto逻辑保留 | **full显式6/6+2六BS/T0/T1/C1正式通过；EP16 auto端口6的BS32/T0冒烟通过**；*no-dispatch显式覆盖、EP64未测；auto后端策略未改* |
| POD Union/V5 | 原full已有范围 | 不支持；不将原策略选中的V5静默降级为v0 |
| EP8/16/64 | 原full/no-dispatch保留原有支持范围 | **EP16保留上述有限用例实测**；*EP8 MTE和EP64 MTE/URMA已按实际rank数适配，CPU检查通过，C++/设备编译及实机未测*；不支持EP8 URMA Dispatch |
| EP32、LL0、RMSNorm/FP32输出 | 原full/no-dispatch保留原有支持范围 | 不支持；统一阶段入口仍限定LL1、BF16 |
| H5120/I2304、E384/topk6/shared1、clamp10、balanced | 原入口保留 | **本轮七项用例均采用该配置** |
| BS32～1024 | 原有范围保留 | **full五套配置及以下非full六BS×T0/T1/C1配对通过：MTE：no-combine、no-dispatch、no-dispatch-combine、dispatch、combine、dispatch-combine；URMA6：no-combine、no-dispatch、no-dispatch-combine、dispatch、combine、dispatch-combine**；其他未完成组合不扩大范围 |
| uniform/skew及其他合法模型配置 | 原有入口按原约束处理 | *接口已实现，本轮未测；裁剪仍须满足ring容量guard* |

## timer、clock、phase trace与计时

| 能力/参数 | 原生旧入口 | TileXR |
| --- | --- | --- |
| `--timer 0` | 原full/no-dispatch及新增融合裁剪可独立开关；原DeepEP通信API不提供融合GM timer | **full五套配置与上述已完成非full配对通过**；*其他组合按模式行继续补测* |
| `--timer 1` | 原full/no-dispatch及新增融合裁剪可独立开关；原DeepEP通信API不提供融合GM timer | **full五套配置与上述已完成非full配对通过**；*其他组合按模式行继续补测* |
| timer CSV/Perfetto JSON | 原v4协议保留 | **full五套配置、已完成非full配对的T1逐rank文件已核验非空并解码**；*其他路径未测* |
| `--timer-warmups` | 普通launcher/worker可配置，默认10；受限快照仅默认值 | **默认10及三profile抽样值3均已测，后者trace_launch=4；正式仍10预热＋30轮** |
| `--clock-align 0` | 保留原有行为 | **MTE/URMA Dispatch下full、no-dispatch、no-combine、仅GMM，BS32×T0/T1均通过**；其他组合未测 |
| `--clock-align 1` | 原生HCCL路径保留 | **full五套配置与上述已完成非full配对通过，全rank共同参考已核对；同域Host bootstrap及借用mailbox校准** |
| `--align-mode at-first` | 每轮首个被测launch前对齐 | **本轮融合首launch对齐通过** |
| `--align-mode every` | 暂不支持，入口禁用 | 暂不支持；不启用、不测试，等待用户后续明确开放，不列入补测计划 |
| `--dispatch-phase-trace` | **新增原生MTE融合入口七模式BS128/T0/T1/C1通过**；未修改PR1普通旧入口不提供 | **MTE/URMA七模式BS128/T0/T1/C1通过，逐rank96lane、无丢失及阶段排除验收；T0为独立trace捕获**；MTE投影与URMA细分事件不同粒度 |
| clock开启后的trace坐标 | 原timer支持rank0映射 | **上述T1/C1用例通过，原始cycle保留rank-local并附rank0映射** |
| `--measure-timer` | 原full/no-dispatch默认为task PMU，本轮使用共同event包装；新增裁剪为event；DeepEP通信API保留step event | **full五套六BS/T0/T1每case60轮，以及已完成非full配对每case30轮event通过**；*其他组合未测* |
| `--measure-combine` | **原full/no-dispatch及新增combine/dispatch-combine已测**；需T1和measure-timer | **full、no-dispatch、combine、dispatch-combine的T1逐轮包络已测；MTE/URMA抽样通过**；包含等待和重叠，非纯传输 |
| `--profile-timer`、msprof kernel CSV | 原入口保留 | 不支持 |

计时区间只包选中的融合launch及最终Host提交间隙；full准备、恢复/清毒、JIT、clock校准/sleep、组合参考和结果核对在event外。stream event不能与task PMU混用。无Combine阶段在每轮检查后经控制通道汇合，随后才允许复用源输入与fast metadata。

MTE phase使用真实v4事件/cycle、1000起的独立ID及名称字典、按记录数分配；原timer溢出拒绝导出。timer0的临时phase缓冲仅用于独立捕获，正式采样仍传空timer；CPU隔离检查通过，七模式BS128/T0/T1/C1实机组合已通过，详见[能力抽样](megamoe/pr3-capabilities-16p-20261212.md)。

## 验证与停止状态

本次隔离前，Gloo/Store混用、唯一端口以及只替换clock的候选都出现过间歇Gloo异常。统一入口现在将测试计数、barrier和参考交换也隔离到TileXR Host或HCCL，未改算子kernel。当前有限用例通过不等于已定位旧Gloo根因，也不证明任意长序列稳定性。

原生旧DeepEP三通信API、历史35个基础组合和旧MTE60轮数据均保留原范围。no-combine跨轮不一致已定位为无GMM调用的progress清理竞态，并由20f89ab修复；当前组合参考使用真实送达值和最终输出，不把临时区末态当作正确结果。

本轮NPU测试已结束并停止后续启动：六种非full模式12/12配对、三profile共72/72能力抽样均已严格验收。每组退出与收尾通过，最终两机各8卡idle，无本轮PID、监听或持锁；源码、Host产物、两机JIT、SDK头文件/实际库及日志/results已归档。原间歇ring失败继续保留，未宣称根因已关闭或长期稳定。未覆盖参数继续按单元格标注；clock every不支持、不测试。

- [本组16p验证记录](pr3/validation-16p-control.md)
- [双机16p README](pr3/README.md)
- [历史性能与本轮边界](megamoe/pr1-pr3-16p-comparison.md)
- [阶段实现与参考机制](tilexr-dispatch.md)

[本轮能力抽样详细数据与范围](megamoe/pr3-capabilities-16p-20261212.md)。
