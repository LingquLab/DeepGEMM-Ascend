# MegaMoE 时钟、timer 与阶段 trace

先按[运行主指南](megamoe/README.md)在clock/timer关闭时完成正确性和收尾检查，再启用本页功能。本页说明如何采集与解释结果，不提供历史性能数据。

## 三类开关

| 功能 | Worker参数 | 含义 |
| --- | --- | --- |
| 时钟对齐 | `--clock-align 1 --align-mode at-first` | 跨rank校准并在launch前定时放行；默认关闭 |
| 融合timer | `--timer-dir <dir>` | 导出当前版本的设备内打点；集群runner对应`--timer 1` |
| 正式采样 | `--measure-timer --samples-dir <dir>` | 额外执行采样，timer可保持关闭；不是三轮功能检查 |
| Combine包络 | `--measure-combine` | 需full/no-dispatch、timer与measure-timer；记录内部时间包络 |
| 阶段trace | `--dispatch-phase-dir <dir>` | TileXR可采集阶段信息；集群runner对应`--dispatch-phase-trace` |

当前timer协议为11，见[Host解码器](../deep_gemm/mega/timer.py)和[设备协议](../deep_gemm/include/deep_gemm/mega_moe_timer.hpp)。Host扩展、JIT头文件、buffer与解码器须匹配；旧格式不能按当前布局直接解释。

## 对齐位置

TileXR七种模式均为一次融合launch，clock开启时只接受`at-first`。原生full/no-dispatch同样只有一个融合边界，不能在内部Dispatch/GMM/Combine之间插入Python barrier。

原生DeepEP分步入口还接受`dispatch`、`combine`和`dispatch-combine`，分别在选中的API前定时放行；目标step不存在时不会自动改为首步。`every`明确禁用，不启用、不测试。

对齐使用设备mailbox采样估计各卡到rank0的时钟偏移，再选择共同reference和放行tick。默认提前量为200000微秒，可显式传`--clock-align-lead-us`。普通Host barrier只汇合进度，不能代替设备时钟校准。release时间戳极差也不能单独证明物理时钟精度。

native使用HCCL控制；TileXR复用同域Host bootstrap交换校准标量，不另建HCCL/Gloo进程组。各rank须按相同顺序调用校准和控制交换。

## 给已通过的TileXR用例增加采集

以下是在[主指南](megamoe/README.md)既有worker参数后追加的选项；两端须同步修改，结果写入新的目录：

```bash
# 对齐，保持timer关闭。
--clock-align 1 --align-mode at-first --clock-align-lead-us 200000

# 独立timer trace。
--timer-dir /path/to/results/timer/node$RANK

# 正式stream-event采样，timer关闭。
--measure-timer --samples-dir /path/to/results/events/node$RANK

# full/no-dispatch内部Combine包络。
--timer-dir /path/to/results/combine-trace/node$RANK --measure-timer --measure-combine

# 独立阶段trace。
--dispatch-phase-dir /path/to/results/phase/node$RANK
```

这些是参数片段，不是独立命令。`--timer-warmups`默认10，只控制timer trace的准备次数；正式采样当前采用10次预热和30次记录，定义见[采样实现](../tests/megamoe_tilexr_measure.py)。`--profile-timer`是另一条profiling路径，当前TileXR统一入口拒绝，不与这些开关混用。

集群模式须显式提供`--hosts`和环境文件，避免误用runner内的默认机器清单。`scripts/launch_megamoe_ep64.sh`可能选择固定部署wrapper；需要保证普通入口时直接使用`scripts/run_megamoe_ep64.py`，并先检查其`--help`。

## 计时边界与输出

JIT、输入准备、Host控制、clock校准、定时等待和正确性核对放在选中launch的测量区间外。裁剪模式仍可能在区间外执行full准备、恢复控制字或组合参考；这些准备不能冒充被测阶段。

| 记录 | 能说明什么 | 不能直接说明什么 |
| --- | --- | --- |
| NPU stream event | 选中launch/API的设备stream区间 | 纯网络payload时间、整条程序墙钟耗时 |
| 原生GM timer | kernel内实际记录的事件及等待 | 不经边界核对的独立算子耗时 |
| Combine envelope | combine issue到输出同步的包络 | 单纯传输时间或独立DeepEP Combine API耗时 |
| MTE phase | 原生GM timer事件投影 | 与URMA细分phase同粒度的硬件测量 |
| URMA phase | 特定设备细分事件 | 所有网络传输的统一完成时间 |

保留每rank全部正式样本、timer/clock状态、端口配置、缓存策略及统计口径。汇总同一iteration的rank最大值或极差，不直接相减未校准的不同卡时钟，不把并行lane耗时相加，也不挑峰值或静默删除慢样本。

独立准备窗口、不同算法、控制通信、端口、L2策略或timer状态的数据不能直接计算加速比。若实际输出带宽，还须记录真实发送payload、有效字节数、参与卡/peer/方向及完成边界；input大小和注册容量不能代替实际传输字节。

对齐失效、事件缺失、计数溢出、trace非法或清理未确认的窗口应保留为失败诊断，不计作性能验收。Host bootstrap的socket收发超时不等于整个collective的统一截止时间，外层运行器仍需设置有界退出和记录首错。
