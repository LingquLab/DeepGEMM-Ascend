# PR3性能差距定位：端口路由与完成协议

已通过两轮独立16p ABBA实验定位到两项主要原因：适配层把Combine分配到SDK默认2口QP，而原生使用6口；同时将原生批次末尾有序完成改成逐WRITE有序CQE及对应的计数回收。端口与完成策略的TileXR单变量实验支持这两项原因；原生旧参考未在诊断窗口重跑，候选与原生只保留独立绝对值，不发布后端配对百分比。

下述数据为b583b25基础上的两轮独立诊断。后续代码已接入端口与批次完成/回收修复，先更新PR再开始正式回归；新候选的验证状态以[README](../pr3/README.md)和[能力矩阵](../megamoe-capabilities.md)为准。诊断数据未冒充修复后新候选的全档性能。

## 原因与代码证据

1. **Combine全部落到2口QP。** EP16分配48个shared QP，SDK默认仅0–15为6口；DeepGEMM把Combine基址设为world=16，再由AIV选择16–47，所以32个Combine QP均落在2口段。默认组运行时查询确认sixPortQps=16、twoPortQps=32；6口组查询确认48、0。该查询反映SDK实际采用的路由配置，不等于采集了逐硬件端口吞吐。

2. **原有完成协议没有保持。** 原生普通WRITE不逐行请求有序完成，在批次最后一条WRITE设置完成标记、完成计数加1。适配器每条WRITE都设置ORDERED_COMPLETION，完成计数按WRITE数增加，提交还要读改写GM计数；回收按该计数等待CQE。候选改为仅批次末尾请求有序CQE、按批次维护完成计数、发布匹配的绝对完成目标，并使用SDK的UDMAPollCQUntilSqTail回收整个SQ前缀。第二轮验证的是这一套匹配的完成/回收协议，不能把全部收益单独分摊给CQE数量或某条计数指令。

代码位置：

- [域的QP数量](https://github.com/LingquLab/DeepGEMM-Ascend/blob/b583b255712f54e92b483c5b031c5c2d31c7df48/tests/megamoe_tilexr_dispatch.py#L34)、[Combine从world起使用QP](https://github.com/LingquLab/DeepGEMM-Ascend/blob/b583b255712f54e92b483c5b031c5c2d31c7df48/csrc/backends/tilexr_dispatch.hpp#L98)。
- [SDK固定版本的默认端口配置](https://github.com/LingquLab/TileXR/blob/365cb557d05ffa9d94e5d04b41596d08a3df0385/src/comm/udma/tilexr_udma_config.h)。
- [适配器逐WRITE有序CQE](https://github.com/LingquLab/DeepGEMM-Ascend/blob/b583b255712f54e92b483c5b031c5c2d31c7df48/deep_gemm/include/deep_gemm/ep64_dispatch/combine_tilexr.hpp#L52)、[按WRITE计数](https://github.com/LingquLab/DeepGEMM-Ascend/blob/b583b255712f54e92b483c5b031c5c2d31c7df48/deep_gemm/include/deep_gemm/ep64_dispatch/combine_tilexr.hpp#L59)。
- [原生仅标记批次最后WRITE](https://github.com/LingquLab/DeepGEMM-Ascend/blob/727d369c4f47727694b3af98afc8296c82044e9b/deep_gemm/include/deep_gemm/comm/urma.hpp#L181)。

## 公共配置与计时边界

177.31.22.1与177.31.23.1，各设备0–7、每机8进程，共16rank。固定b583b25源码及Host库；两侧始终使用TileXR域、MTE Dispatch＋URMA v0 Combine、full。H5120/I2304、E384/topk6/shared1、clamp10、LL1、balanced、容量1024；FP8输入/SF、routed FP4/shared FP8权重、BF16输出。诊断BS/rank为32/256/512/1024；timer1、clock1/at-first、lead200000µs、phase0；clock every未启用。

每个变量各做四组ABBA，每组每case10预热＋30正式，每侧合并60轮。计时为原共同stream event，在JIT与clock校准/sleep完成后、最终kernel提交前开始，包含Host最后提交间隙及kernel尾部；域初始化、准备、校验、trace读取在区间外。每轮取16rank最大耗时再统计，单位µs。未删除正式样本。

input5280B/token、元数据另72B；四档每rank input分别168960/1351680/2703360/5406720B。Combine10240B/route，balanced每跨机peer发送3×BS/8行，每rank跨机3×BS行。每rank32AIC/64AIV，其中最多32个Combine发送角色，实际活跃lane与瞬时并发未采集。每rank15peer（7同机、8跨机），全局120卡对/240方向，其中跨机64卡对/128方向；逻辑双向发起，瞬时并发与每peer带宽未采集。CCU payload、Loop/MS/bank不适用。

## 实验一：仅改变端口配置

算子、Host库、WQE/CQE写者保持不变。A1/A2采用SDK默认sixPortQps=16（Combine全2口）；B1/B2显式设48（Combine全6口）。每rank每case在创建域后调用TileXRUDMAGetSharedQpPortCounts核对，查询与日志在计时外。

| BS/rank | 2口 Min / P50 / P95 / Max | 6口 Min / P50 / P95 / Max | 6口相对2口P50变化 |
| ---: | --- | --- | ---: |
| 32 | 207.341 / 209.523 / 211.480 / 211.650 | 205.682 / 206.735 / 209.072 / 210.435 | -1.33% |
| 256 | 276.586 / 278.325 / 280.394 / 281.855 | 247.381 / 248.760 / 249.530 / 250.884 | -10.62% |
| 512 | 543.940 / 547.267 / 550.029 / 551.683 | 431.328 / 433.013 / 434.273 / 434.966 | -20.88% |
| 1024 | 983.294 / 986.373 / 989.147 / 990.834 | 762.252 / 764.587 / 766.634 / 771.447 | -22.49% |

## 实验二：6口固定，仅改变完成/回收协议

A1/A2使用当前逐WRITE有序CQE写者；B1/B2使用独立的批次末尾有序CQE＋SQ frontier回收候选。两边运行时均确认sixPortQps=48、twoPortQps=0；相同Host库、相同MTE/GMM调度和输入。改变设备头的诊断副本，未覆盖原实测源码。

| BS/rank | 逐WRITE Min / P50 / P95 / Max | 批次候选 Min / P50 / P95 / Max | 候选P50变化 |
| ---: | --- | --- | ---: |
| 32 | 204.532 / 207.087 / 208.653 / 211.922 | 198.422 / 200.576 / 202.836 / 205.253 | -3.14% |
| 256 | 247.748 / 248.907 / 249.823 / 252.344 | 234.006 / 235.119 / 236.615 / 239.122 | -5.54% |
| 512 | 430.926 / 433.028 / 434.730 / 436.892 | 375.567 / 377.129 / 378.220 / 378.716 | -12.91% |
| 1024 | 762.350 / 764.208 / 766.419 / 768.938 | 679.689 / 682.627 / 685.281 / 685.620 | -10.68% |

## 与此前原生参考的关系

原生列引用此前727d369同形状、timer1/clock1的60轮结果；它没有在本次诊断窗口同时重跑。两轮诊断各自有ABBA，但下表三种TileXR配置来自两个独立窗口，不能拼成一轮连续四后端测试，也不作零开销保证。

| 独立来源/配置 | BS/rank | T1 P50（µs） |
| --- | --- | --- |
| 原生旧窗 MTE/URMA6 | 32 | 201.332 |
| TileXR 2口逐WRITE | 32 | 209.523 |
| TileXR 6口逐WRITE | 32 | 206.735 |
| TileXR 6口批次 | 32 | 200.576 |
| 原生旧窗 MTE/URMA6 | 256 | 232.011 |
| TileXR 2口逐WRITE | 256 | 278.325 |
| TileXR 6口逐WRITE | 256 | 248.760 |
| TileXR 6口批次 | 256 | 235.119 |
| 原生旧窗 MTE/URMA6 | 512 | 374.642 |
| TileXR 2口逐WRITE | 512 | 547.267 |
| TileXR 6口逐WRITE | 512 | 433.013 |
| TileXR 6口批次 | 512 | 377.129 |
| 原生旧窗 MTE/URMA6 | 1024 | 679.956 |
| TileXR 2口逐WRITE | 1024 | 986.373 |
| TileXR 6口逐WRITE | 1024 | 764.587 |
| TileXR 6口批次 | 1024 | 682.627 |


## trace支持与验证边界

此前原生/TileXR的BS32/512/1024各选rank0与8、四组共24次独立v4 trace捕获。按每lane累计忙时观察，Dispatch、GMM1及GMM2计算忙时接近，而full差额主要落在Combine包络；包络含等待、归并及重叠，不能当纯网络时间。该分析是独立捕获的诊断证据，不冒充逐轮正式计时分布，也不将并行lane时间相加当墙钟。

两轮合计8组、512份rank记录、15360个正式rank耗时样本，另有512份timer CSV及512份Perfetto JSON。所有样本、clock共同参考、trace非空、运行时QP配置及输出指纹核对通过；输出与此前原生对应rank指纹一致，并完成三轮变种子、专家计数、发送行数及同输入MTE Combine零容差参考校验。未额外运行独立数学基线。每组双端退出0、无强杀、收尾确认，前后16卡idle。

候选仅完成四档BS、full、MTE Dispatch、timer1/clock1的诊断实测；timer0、BS64/128、其他op-mode、URMA Dispatch及EP8/64未在候选上回归。正式修复需保持原生auto选择语义，明确配置活跃Combine QP的端口路由，并将完成计数、SQ frontier和收尾一起迁移，不能只清除CQE标记。

## 版本与证据路径

SoC Ascend950DT、CANN9.3.0/B036、驱动25.1.rc5；Python3.12.14、torch2.12.0+cpu、torch-npu2.12.0.post2、TileLang0.1.15、NumPy2.5.3，沿用上一轮固定环境。SDK源码365cb557d05ffa9d94e5d04b41596d08a3df0385、库SHA256=00369a8b61bddaed5e3339c59994ffa4d6925e91852569de83877623f247c334；Host库SHA256=486590e75405d7f204d2bf1df74ca8fa2d339b457284bb54d82b1cdb41a710f6。

候选设备头SHA256=fda0af88816f4a7cb0b3eb231226fc1b8c7a7d502607d2580877425f0b3c7473；基线头SHA256=b1072540f38c32d95ae94013a4f859a55a6911ca23614831c30409594ae430f4。候选与基线Host库相同，JIT从各自源码路径编译；每rank记录writer与source路径，离线核对头文件哈希。

共享归档：

- `/mnt/weight/c00996840/ai/tmp/pr3-perf-locate-20261211`：port-comparison.json、previous-trace-analysis.json、四组原始回执、plan、每机results及archive-a5/archive-a5-23。
- `/mnt/weight/c00996840/ai/tmp/pr3-cqe-locate-20261211`：cqe-comparison.json、四组回执与results、运行时transport记录、候选设备头、脚本/JIT/设备日志归档。

端口实验约860MiB，四组各182/179/179/179MiB、两机归档各72MiB；完成协议实验约868MiB，四组各182/181/179/179MiB、两机归档各75MiB。共享目录只统计一次，合计约1.69GiB，未计入复用的旧运行时与源码；共享盘剩余约283TiB。

端口汇总SHA256=`00d74b185bdb68a8e745c833243495410596b7a2b734a508fc6627755deb9958`；完成协议汇总SHA256=`74066f048ffab0295c22acfee399cadb32183d5d0fb9eb4a0e6c85efa06cbea4`。原始JSON、bulk日志和二进制不提交Git。最终独立后查两机各8卡idle，无本轮PID/startticks残留、待发worker、目标监听或持锁；两轮调度器均正常退出。空间分项与文件哈希保存在各目录artifact-manifest.json。
