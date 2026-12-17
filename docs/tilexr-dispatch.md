# TileXR 通信域、阶段选择与排障

本页用于理解当前调用路径及排查运行失败。首次构建和命令见[主指南](megamoe/README.md)，支持范围见[能力说明](megamoe-capabilities.md)。

## 确认执行的是哪套算子

统一入口的调用链为`tests/test_mega_moe.py` → [`megamoe_tilexr_dispatch.test`](../tests/megamoe_tilexr_dispatch.py) → TileXR通信域与Host桥接 → 本仓[`fp8_fp4_mega_moe`](../csrc/apis/mega_moe.hpp) → Deep-JIT生成的DeepGEMM kernel。

TileXR main 提供peer-memory、远端基地址、URMA队列描述符及同域Host bootstrap。此入口只使用安装 SDK 的库与头文件，不依赖PR268、独立MegaMoE adapter的manifest或离线计算kernel；旧离线adapter测试入口已移除。

- MTE两侧使用本仓的计算/通信实现，通信域提供的地址布局和偏移可能不同。应核对JIT参数、源码和二进制，不能仅凭kernel名字相同断言所有执行条件一致。
- URMA的原生实现位于[`comm/urma.hpp`](../deep_gemm/include/deep_gemm/comm/urma.hpp)，TileXR队列适配位于[`combine/tilexr_urma.hpp`](../deep_gemm/include/deep_gemm/combine/tilexr_urma.hpp)。两者均在DeepGEMM仓中，但不是同一个二进制或只换Host通信域的等价实现。
- 使用[`csrc/backends/tilexr.hpp`](../csrc/backends/tilexr.hpp)提供的桥接时，SDK内部结构与Host扩展必须匹配。库文件存在、缓存存在或include路径正确，都不能单独证明某轮实际启动的binary；需要时保存launch/JIT证据。

原生SymmBuffer依赖[`HCCLSymmetricBuffer`](../csrc/backends/hccl.hpp)的communicator、内存注册和rank graph。TileXR独立路径只传`RankInfo`，不创建Torch进程组；控制计数、barrier及错误交换使用[`TileXRHostControl`](../tests/megamoe_tilexr_control.py)。不为统一测试代码把原生控制改成TileXR，也不在TileXR外层无条件初始化HCCL。

## 融合阶段的准备与校验

[`run_mode`](../tests/megamoe_tilexr_modes.py)按照阶段同时调整生产者、消费者、等待和完成通知，不是只隐藏某个计时区间：

| 模式 | 准备与校验要点 |
| --- | --- |
| `full` | 真实Dispatch/GMM/Combine；有限输出、重复性、expert counts，适用时核对MTE参考及URMA发送行数 |
| `dispatch` | full准备参考；按源rank/route核对有效输入、scale、metadata与计数 |
| `combine` | 准备路由；每route模拟输出为1、shared为0，精确核对topk结果与发送行数 |
| `dispatch-combine` | 同时检查Dispatch与模拟Combine，不宣称执行了专家GMM |
| `no-dispatch` | 准备真实routed输入；恢复计数与就绪状态，结果对full，Dispatch统计不应增加 |
| `no-combine`、`no-dispatch-combine` | 保留本rank真实delivery参考，区间外用组合参考核对routed/shared产出；无Combine时仍须等待跨rank退休 |

裁剪输入须装入当前ring容量；超出时集体明确拒绝。每轮使用有效bank和就绪协议，不能重复使用已被覆盖的数据。full准备、工作区恢复、额外验证Combine和Host控制不计入被选模式的event区间。

原生持久化双Combine bank使用sentinel和退休状态。初始化应先清零再prime；阶段视图须指向下一活动bank和独立shared输出。随意在prime后整体清零、复用旧bank视图或忽略shared输出，会破坏协议。

## 通信域与 Combine 适配的边界

| 层次 | 本仓位置 |
| --- | --- |
| TileXR Host 域映射、队列描述查询 | [`csrc/backends/tilexr.hpp`](../csrc/backends/tilexr.hpp) |
| TileXR 共用通道描述 | [`comm/tilexr_channel.hpp`](../deep_gemm/include/deep_gemm/comm/tilexr_channel.hpp) |
| TileXR Combine 的 QP 选择、批次与完成计数 | [`combine/tilexr_urma.hpp`](../deep_gemm/include/deep_gemm/combine/tilexr_urma.hpp) |
| 原生 URMA Combine | [`comm/urma.hpp`](../deep_gemm/include/deep_gemm/comm/urma.hpp) |

底层 WQE 构造、门铃及 CQ API 由 Dispatch/Combine 共用，复用 TileXR SDK 的 `tilexr/comm/udma/device/api.h`；本仓的 Combine 文件只适配该阶段的队列使用方式。

Dispatch 使用本仓原生 MTE 实现。专用 URMA WRITE Dispatch kernel、布局、调度、writer 及其开关已移除。阶段 trace 通过原生 GM timer 投影导出，不再提供该专用 kernel 的细分事件。

## 按首错逐层定位

1. **加载与ABI。** 保存实际`_C`、`libtile-comm.so`、CANN Host库与AICPU包路径/哈希。早期main强制加载UDMA未使用的`RaCtxQpBind/Unbind`，在P257返回`-7`；PR279已移除这个依赖。当前验证基线`2fc73dd`的原样SDK在两机加载检查通过。加载成功不代表数据面通过，不能无条件忽略其他缺失接口或单独混换`libra.so`。
2. **RA所有权。** `RaInit=328002`表示已初始化。独立TileXR不先启动HCCL；明确共存时才按SDK接口显式启用`TILEXR_UDMA_ATTACH_EXISTING_RA=1`，核对全rank附着状态一致，且不由附着方释放已有RA。
3. **RootInfo和路由。** 使用本节点文件，检查device映射、EID、topology和端口宽度。默认文件不存在与不匹配的节点文件都应保留首错，不手工拼地址绕过检查。
4. **Host控制。** `HostAllGatherTimeout`通过Host TCP交换CPU数据。各rank顺序和单rank字节宽度必须一致；单rank异常可能造成其他rank的次生超时，不能将最后一个错误当作首因。
5. **设备与kernel。** 关联同一轮PID、device、stream、launch参数和第一条plog错误。同步点只是异步报告边界；看到HCCL/AICPU前置失败时，先独立跑TileXR确认范围，不直接归因于MegaMoE kernel。

当前固定SDK的Host bootstrap可能仍通过已核对的C++导出绑定；若升级后公开同签名C入口则优先使用它，缺失或原型不符须明确拒绝。不能把某版修饰符号当成跨版本稳定ABI。

仅Combine出现507014而full通过时，分别检查独立阶段、原用例顺序、全新JIT缓存、重复调用和域反复创建/关闭，保持端口及数值校验一致。可用Host时序记录区分准备、JIT和launch；未经校准的跨主机时间戳或共享文件系统mtime不能直接用于推算launch偏斜。当前六口首次失败后的这些有限复测及6+2对照均通过，原首因未闭环，不能据此宣称修复或将6+2当作已证明的修复方案。

排查URMA时先做不调用设备初始化的加载器检查，再在空闲设备上检查通信域初始化、注册和数据传输。仅Host符号加载或两机各一卡的初始化/注册通过，不证明MegaMoE每机一卡可用，也不能替代16P数据面或长稳验收。

## 收尾与证据

正常路径保留stream完成、注册注销、域销毁和相关进程组销毁状态，再检查本轮worker退出与设备占用。失败后停止新提交，保留首错，只操作本轮拥有的PID、句柄和内存。部分初始化、超时或强制退出的清理未确认必须如实标记。

同卡随后有其他进程、卡空闲或一个close调用成功，都不足以单独证明全部设备资源已回收。不要自动hot reset，不清理不明任务。修正后按原触发条件做有界复测，有限用例通过不等于间歇错误根治。
