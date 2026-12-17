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

下表为兼容修正版SDK下的抽样范围。共用形状为H5120、I2304、384 experts、topk6、shared1、balanced、BF16、LL1，clock/timer关闭。每项seed0、seed1、seed0三轮。

| 规模 | 配置 | 覆盖 |
| --- | --- | --- |
| 8P | full MTE/MTE，BS32和256 | 原生、TileXR |
| 8P | full MTE/URMA V0 auto，BS32 | 原生 |
| 8P | 仅Dispatch MTE、仅Combine MTE，BS128 | 原生融合裁剪、TileXR |
| 16P | full MTE/MTE，BS32 | 原生、TileXR |
| 16P | full MTE/URMA6，BS512 | 原生、TileXR |
| 16P | 仅Dispatch MTE、仅Combine URMA6，BS128 | 原生融合裁剪、TileXR |

以上是兼容修正版SDK下8P九个和16P八个后端配置的有限功能覆盖，来自不同窗口，不能替代原样TileXR main的复测，也不能替代完整七模式、六BS、ABBA、性能、故障恢复或长稳验收。当前原样main在P257上的UDMA加载器因缺少`RaCtxQpBind/Unbind`返回`-7`，URMA数据面仍受此初始化条件阻塞；MTE独立核验。其他模型、路由、端口、timer/clock组合和更大规模需在目标环境重新验证。历史HCCL/AICPU间歇失败不能因后来单次通过就认定根治。

切换为原样TileXR main后、删除专用WRITE Dispatch前，已重新核验上述8P九个配置及16P六个配置（原生四项、TileXR MTE两项），每项三轮通过；TileXR full MTE的逐rank输出指纹与同轮原生结果一致。TileXR两项URMA仍因上述加载器条件阻塞。删除与目录迁移后的验证需单独记录，不能用这批结果替代。

删除专用WRITE Dispatch并迁移目录后，67项CPU回归、Host扩展重编译通过；上述8P九个配置已用新扩展重新完成三轮校验，TileXR full MTE输出指纹与同轮原生逐rank一致。迁移后的TileXR Combine完成16P实例形状的Bisheng编译和链接；该检查不启动NPU，不能替代URMA数据面验证。本次整改未重新运行16P数据面。

## 正确性与计时

full核对输出有限性、重复输入、改变输入及expert counts；URMA路径还校验适用的MTE参考或保留的原生指纹。纯通信裁剪使用模拟专家输出，Combine的解析参考为每route全1、shared为0，不等同于真实GMM数学参考。

性能比较必须固定算法、数据、准备窗口、端口和控制通信，并保留正式样本。默认功能三轮、内部ISSUE包络和不同粒度phase都不能直接作为网络带宽或加速比。计时参数与输出含义见[时钟和计时指南](megamoe-clock-align.md)。
