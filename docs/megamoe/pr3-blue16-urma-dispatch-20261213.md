# 蓝区16p同URMA Dispatch纯阶段诊断（2026-12-13）

本轮完成原生Hcomm URMA Dispatch与TileXR URMA Dispatch的BS32/T0/C1配对，两机退出0、无强杀、16rank正确性和清理通过。Dispatch使用的六口配置已核对，未见旧“Combine全部落入两口QP”的同类错配证据。

这是718e93f基础上的独立诊断：Native Host副本开放16p及原生阶段裁剪、显式六口；两侧使用同一Dispatch融合调度和首块MTE策略，writer为公开批次API/CQ退休候选3186354。未替换公共安装包，不作为未修改候选的正式回归。与绿区32p/64p数据分别列示。

| 后端 | Min / P50 / P95 / Max（µs） | 相对原生P50 |
| --- | --- | --- |
| 原生Hcomm URMA Dispatch | 184.418 / 186.312 / 191.105 / 193.696 | 基准 |
| TileXR URMA Dispatch | 194.595 / 197.486 / 200.691 / 201.375 | +6.00% |

统计为各侧30轮逐轮16rank最大NPU stream event耗时的分布；10预热，Native A1→TileXR B1各一窗，非ABBA。T0关闭内部timer，C1/at-first/lead200000µs，phase0。被测区间只有dispatch；full参考准备、MTE Combine、GMM、清毒/校验、JIT和clock校准均在event外。两侧control分别为HCCL和同域TileXR Host bootstrap，无Gloo。差异包含融合Dispatch与最终Host提交间隙，不能当纯网络带宽或单独建域开销。

共同配置：22=`177.31.22.1`、23=`177.31.23.1`，各0–7卡，共16rank。H5120/I2304、E384/topk6/shared1、clamp10、LL1、balanced，FP8输入/SF、routed FP4/shared FP8权重、BF16，分配1024、progress跨度796。每token input5280B，BS32每rank168960B，路由metadata另2304B；实际URMA payload含map/header/padding且保留首块MTE策略，未采集，不能以input代替。配置32AIC/64AIV，实际活跃lane未采集。逻辑上限15peer/rank、120无向卡对/240方向，跨机8peer/rank、64对/128方向；实际URMA激活peer、卡对、方向、瞬时双向并发和逐peer带宽未采集。CCU payload、Loop/MS/bank不适用。

## 真实路径与端口核验

原生诊断域通过`_C.SymmBuffer(..., dispatch_urma_write=True)`创建，建域时断言真实handle标志；C++依据该标志进入原生Hcomm URMA writer。Host运行时getter逐rank读回`port_mode=6`、`endpoint_widths=[6]`、15通道。通用测试日志仍有历史路径名，派生benchmark结合实际handle断言记录为`native-hcomm-urma-write`，原日志保留。

TileXR逐rank调用`TileXRUDMAGetSharedQpPortCounts`读回16个六口＋32个两口QP；此策略下Dispatch使用QP0–14，均在SDK六口段。未执行Combine，其预留QP不算实际通信或并发。该证据反映SDK配置，不等于采集逐硬件端口吞吐。

每侧三轮变种子正确性全部PASS，metadata、X/SF与路由权重精确核对，无GMM progress退休检查通过；每rank30正式样本及最终cleanup文件齐全。每窗双机退出0、无强杀、前后16卡idle。没有额外独立数学基线；没有锁频/功耗轨迹，只覆盖本轮有限诊断，不据此判定32p根因或长期稳定。

## 版本、失败记录与归档

CANN9.3.0、dav-3510、驱动25.1.rc5，Python3.12.14、torch2.12.0+cpu、torch_npu2.12.0.post2、TileLang0.1.15、NumPy2.5.3。Host使用现有Python3.12开发头、GCC13.4构建；两侧同Host SHA256=50f4ec6c02f78d584bcfd476b75055d34b92a7aade3703430dd63ae429cc6192。SDK11e3d08，libtile-comm SHA256=a1d9d15d18db72b17b9ea7815e04dc9174d6b29f22b9304cc126863e7c9bc677。writer SHA256=31863543864f747c79e88488ead5b8be50a3f48d7f7293f04012cf2f766ede6a；测试源码5823b5e。完整身份与分布见[汇总JSON](results/pr3-blue16-urma-dispatch-20261213.json)。

旧失败保持FAIL：第一窗适配类漏接`urma_ports`，两机清理确认后修正；第二窗在第一次HCCL预热all-reduce报TCPStore EOF，任务plog显示hrn5接口无IP。当前通过窗只在命令内显式设置各机`HCCL_IF_IP`后复测，未改系统网络；它越过原预热失败点，但不将一次成功描述为网络长期修复。所有失败窗均不纳入本表。绿区CANN9.2.1的原生64p JIT缺失`write_nbi`问题另列，不能混用本轮环境或成功。

共享实验目录：`/mnt/weight/c00996840/ai/tmp/pr3-blue16-urma-dispatch-20261213-101138-587b50`。Native窗口`native-urma-dispatch-210804-44915b`，TileXR窗口`tilexr-urma-dispatch-211121-a57966`，逐rank原始样本、运行时端口、plan/commands、清理与日志保留在其中，不上传raw JSON/npy/CSV或bulk日志。

分配空间快照：总283.35MiB；shared约168.98MiB、archives约30.94MiB、a5约36.08MiB、a5-23约9.34MiB、trials约26.03MiB。共享盘剩余281.708TiB，共享数据只统计一次；引用的旧运行时和工具链未重复计入。
