# MegaMoE 模式、入口与验证边界

本优化分支另按用户要求保留显式 URMA WRITE Dispatch，默认路径仍沿用本指南；接口与 timer 的区别见 [PR #1 合入说明](pr3/pr1-integration-20261217.md)。

从[运行主指南](megamoe/README.md)开始。这里区分源码支持、CLI实际调用路径与有限功能抽样，不保留历史耗时或加速比。

## 后端与阶段

| 入口 | 控制/校验通信 | 数据与计算 |
| --- | --- | --- |
| 原生 full/no-dispatch | HCCL | HCCL对称内存与原生MTE/URMA；DeepGEMM融合kernel |
| 原生 no-combine/no-dispatch-combine | HCCL | `NativeDomain`与融合阶段裁剪 |
| 原生 CLI dispatch/combine/dispatch-combine/baseline | HCCL及依赖的DeepEP接口 | DeepEP分步API；不是原生融合裁剪 |
| TileXR 七模式 | 同域Host bootstrap，无Torch进程组 | TileXR通信域/队列；本仓DeepGEMM阶段kernel |
| 原生融合裁剪的直接调试 | HCCL | `tests/megamoe_tilexr_modes.py:run_mode`配合`NativeDomain`；不是同名DeepEP CLI |

原生 HCCL 仍参与 SymmBuffer 创建、内存注册和rank graph。只替换一个barrier不能把它变成无HCCL的原生基线。TileXR Host bootstrap用于小量控制数据，不是设备侧AllReduce性能测试。

TileXR阶段选择如下；`baseline`是独立的DeepEP非融合路径，不属于这七种模式：

| `--op-mode` | 执行阶段 |
| --- | --- |
| `full` | Dispatch、GMM、Combine |
| `dispatch` | 仅Dispatch |
| `combine` | 仅Combine |
| `dispatch-combine` | Dispatch、Combine |
| `no-dispatch` | GMM、Combine |
| `no-combine` | Dispatch、GMM |
| `no-dispatch-combine` | 仅GMM |

裁剪模式需要准备输入和元数据；有环形缓冲容量限制，超出时应明确拒绝，不能将被覆盖的数据用于重放。关闭Combine的模式仍需在下一轮复用输入前完成跨rank收尾。详见[阶段说明](tilexr-dispatch.md)。

## 参数限制

| 参数/能力 | 当前边界 |
| --- | --- |
| TileXR统一阶段入口 | BF16、LL1，每机8 rank；CLI拓扑检查要求world为2的幂，实际运行仍受下一行的kernel规模限制 |
| 低延迟kernel | EP8/16/32/64；不能将EP2强制LL1的失败视为受支持路径 |
| Combine策略 | `auto`保留原选择，`mte`固定MTE，`urma-v0`固定无POD Union的URMA V0 |
| TileXR URMA Combine | 跨机，8<world≤64；EP8使用MTE |
| `--urma-ports` | `auto/6/6+2`；显式6/6+2要求`full/no-dispatch`和`urma-v0`，EP16的auto选择6口 |
| clock | 默认关闭；TileXR融合阶段仅`at-first`；`every`入口禁用，不启用、不测试 |
| timer/phase | 可选，先以关闭状态跑通；阶段phase统一由原生GM timer投影导出 |
| TileXR RMSNorm/FP32/profile-timer | 当前统一入口拒绝；不从原生能力推断支持 |
| POD Union/V5 | TileXR统一阶段入口尚未支持原策略选中的Union，不静默改为URMA V0 |

原生源码包含A4、MXFP8和持久化Combine bank等上游能力；当前TileXR指南以MXFP8输入、FP4 routed权重、BF16输出为起点，不将原生其他格式视为TileXR验证通过。

## 已做的功能抽样

当前SDK验证基线为未修改的TileXR main `2fc73dd`（已合入PR279），DeepGEMM为删除专用WRITE Dispatch后的`1a33e56`。两机CANN 9.3.0.P257；SDK源码归档中1,169个文件构建前后哈希一致，加载器及DeepGEMM必需Host导出检查通过，无PR268依赖或额外SDK补丁。

共用形状为H5120、I2304、384 experts、topk6、shared1、balanced、BF16、LL1，clock/timer关闭。每项seed0、seed1、seed0三轮，TileXR使用同域Host bootstrap、没有Torch进程组。

| EP | TileXR配置 | 当前结果 |
| --- | --- | --- |
| 8P | full MTE/MTE，BS32、256 | 两项三轮、全rank校验及域关闭通过 |
| 8P | 仅Dispatch MTE，BS128 | 三轮、全rank校验及域关闭通过 |
| 8P | 仅Combine MTE，BS128 | 三轮、全rank校验及域关闭通过 |
| 16P | full MTE/MTE，BS32 | 三轮、全rank校验及该域关闭通过 |
| 16P | full MTE/URMA6，BS512 | 三轮通过，逐rank输出与同域MTE Combine参考精确一致，该域关闭通过 |
| 16P | 仅Dispatch MTE，BS128 | 三轮、全rank校验及该域关闭通过 |
| 16P | 仅Combine URMA6，BS128 | 首次507014失败；后续独立、原顺序及30轮复用通过，原失败首因未闭环 |
| 16P | full MTE/URMA6+2，BS512 | 三轮、全rank对拍及域关闭通过 |
| 16P | 仅Combine URMA6+2，BS128 | 三轮、全rank校验及域关闭通过 |

首次16P串行窗口的前三项分别完成域关闭；最后一项首轮失败，整窗仍保留FAIL和失败域清理未确认状态。后续六口独立三轮、全新缓存原四项顺序、原始代码30轮复用、原四项顺序连续三遍，以及6+2两项对照均通过，共1392次rank轮次校验，各窗口正常退出、域关闭通过，无本轮worker残留。这些重复诊断不等价于完整参数矩阵或长期稳定性。

原失败首错发生于DeepGEMM仅Combine的设备kernel，先于Host EOF。失败PC映射覆盖尾标记读取、归约轮询和CQ退休等等待位置，尚不能确定哪个条件首先失效。六口30轮复测的kernel指令段与失败窗口逐字节一致；没有修改SDK或Device算法来取得通过。两项Host时序观测窗口也未复现，但不能据此认定原失败是JIT偏斜。当前没有证据支持修改WQE/CQ协议；保留偶发问题，等待可复现触发条件。首次失败后的进程收尾和后查空闲不补记为正常设备清理，未reset设备。

此前同一DeepGEMM版本在旧main上已完成8P原生五项与TileXR MTE四项抽样，67项CPU回归、Host扩展重编译及24项kernel头文件依赖闭包检查通过。历史兼容SDK下的16P通过不替代当前失败项。完整七模式、六BS、clock/timer矩阵、性能、ABBA、故障恢复和长稳未在当前SDK重测；历史HCCL/AICPU间歇失败未认定根治。

## 正确性与计时

full核对输出有限性、重复输入、改变输入及expert counts；URMA路径还校验适用的MTE参考或保留的原生指纹。纯通信裁剪使用模拟专家输出，Combine的解析参考为每route全1、shared为0，不等同于真实GMM数学参考。

性能比较必须固定算法、数据、准备窗口、端口和控制通信，并保留正式样本。默认功能三轮、内部ISSUE包络和不同粒度phase都不能直接作为网络带宽或加速比。计时参数与输出含义见[时钟和计时指南](megamoe-clock-align.md)。
