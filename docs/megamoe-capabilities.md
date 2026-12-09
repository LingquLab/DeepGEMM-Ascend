# PR3 能力矩阵

本页数据固定于PR3的非Sentinel实现；PR4新增Sentinel尚未实机验证，不能用本页数据声明Sentinel正确性或性能通过。

仅按“原生旧入口 / TileXR”分列，MTE/URMA是参数组合。TileXR列中，**PR3所列候选已实机验证**加粗，*已实现但未完成匹配实测*使用斜体；不支持保持普通字体。历史记录单列说明，不能代替新入口的验证。

本轮URMA6准备配置的dispatch曾在BS256/T0基础正确性的ring容量检查中间歇失败，后续两轮诊断未复现，根因尚未闭环；该失败组排除正式性能，保留原回执并整组重采。详见[失败与复现边界](megamoe/pr3-modes-fixed-16p-20261211.md#dispatch--urma6准备配置的间歇容量检查失败)。单元格通过仅覆盖所列有限用例，不表示已证明长期稳定。

当前修正`20f89ab`针对无GMM调用的块数清理竞态：所有AIC在会合前缓存清理范围，之后core 0才可清零共享块数。**原失败BS512/T0、BS512/T1及full BS128/T0均完成16p三轮基础校验和10预热＋30正式，progress归零、原生参考SHA及前后空闲检查通过**；六BS正式配对已严格验收12/12项，计划内配对已结束。下方`74c0eca`的full正式数据和既有局部通过记录保留固定版本范围，不能代替新候选的全矩阵回归。此前输入缓存和发布协议试验均已撤回；不将原生新增裁剪失败等同于PR1已有full旧API失败。

性能差距已通过[端口与完成协议两轮16p对照定位](megamoe/pr3-perf-diagnosis-20261211.md)。代码现已接入匹配端口及批次末尾CQE/SQ frontier回收，先发布再做实机回归。28项Python CPU、C++QP排列与4项设备头编译检查通过；74c0eca五项16p full冒烟通过，MTE/MTE、URMA6、URMA6+2三套正式ABBA已完成。full行已更新为三套修复后数据，其他行历史范围不扩为新代码全矩阵通过。

修复后full已完成三套同算法ABBA对照，以及URMA Dispatch＋MTE/URMA6两套各两组正式采样，均六BS×T0/T1/C1。原生16p无URMA Dispatch，后两套只作不同Dispatch算法参考。此前未修复版本的[同MTE Dispatch诊断](megamoe/pr3-16p-mte-urma-full-20261211.md)与[不同Dispatch诊断](megamoe/pr3-16p-urma-full-20261211.md)保留历史范围，不替代本轮数据。

此前在a5-31-22（177.31.22.1）和a5-31-23（177.31.23.1）各0–7、共16p，完成当前七项控制隔离与参考校验用例后，按用户要求停止测试。七项数值/控制来源验收通过；六项原控制器通过，第七项测试体退出0、独立资源后查安全，但原即时后查失败回执保留。该组用于功能调试，不纳正式性能对照，见[本组验证记录](pr3/validation-16p-control.md)。

## 算子模式

| 能力/参数 | 原生旧入口 | TileXR | 相对原生旧入口性能 |
| --- | --- | --- | --- |
| `full` | **PR1 MTE Dispatch下MTE/MTE、URMA6、URMA6+2三套六BS/T0/T1/C1各60轮通过** | **修复版同三套配置全部通过，跨后端逐rank SHA一致**；**URMA Dispatch＋MTE/URMA6两套full六BS×T0/T1/C1、每case60轮通过**（原生16p无同Dispatch算法基线） | 新版差异T0/T1：<br>MTE/MTE：<br>BS32：-0.17% / -0.31%<br>BS64：-0.16% / -0.18%<br>BS128：-0.19% / +0.12%<br>BS256：-0.00% / +0.47%<br>BS512：-0.37% / -0.14%<br>BS1024：-1.35% / -1.45%<br>URMA6：<br>BS32：+0.32% / -0.40%<br>BS64：+1.77% / +0.39%<br>BS128：+3.07% / +2.87%<br>BS256：+1.27% / +1.33%<br>BS512：+0.86% / +0.75%<br>BS1024：+0.44% / +0.25%<br>URMA6+2：<br>BS32：+0.65% / -0.39%<br>BS64：+1.51% / +0.17%<br>BS128：+2.40% / +2.23%<br>BS256：+1.30% / +1.11%<br>BS512：+0.94% / +0.94%<br>BS1024：+0.52% / +0.34%<br>[完整正式分布](megamoe/pr3-full-fixed-16p-20261211.md)；正数更慢；BS128残差保留 |
| `dispatch` | **新增原生融合阶段裁剪；非已有旧API**；原DeepEP通信API另计；已完成MTE、URMA6配对 | **MTE、URMA6六BS×T0/T1/C1，每case30轮，正确性、timer/clock及收尾验收通过** | MTE：<br>BS32：-1.63% / +0.35%<br>BS64：+1.05% / +0.47%<br>BS128：+2.27% / +2.00%<br>BS256：-12.90% / -8.43%<br>BS512：-14.48% / -13.70%<br>BS1024：-18.34% / -18.30%<br>URMA6：<br>BS32：-2.92% / -1.51%<br>BS64：-0.40% / +0.94%<br>BS128：+0.12% / -0.74%<br>BS256：-1.16% / -1.57%<br>BS512：-0.01% / -0.55%<br>BS1024：-0.30% / -0.73%<br>[完整30轮分布](megamoe/pr3-modes-fixed-16p-20261211.md)；T0/T1，正数更慢 |
| `combine` | **新增原生融合阶段裁剪；非已有旧API**；原DeepEP通信API另计；已完成MTE、URMA6配对 | **MTE、URMA6六BS×T0/T1/C1，每case30轮，正确性、timer/clock及收尾验收通过** | MTE：<br>BS32：-2.40% / -0.29%<br>BS64：+0.90% / +4.55%<br>BS128：-1.15% / +0.17%<br>BS256：-2.01% / -1.12%<br>BS512：-2.01% / -0.98%<br>BS1024：-2.62% / -1.82%<br>URMA6：<br>BS32：-8.51% / -6.19%<br>BS64：+0.01% / -3.31%<br>BS128：-3.17% / -3.72%<br>BS256：-1.65% / -3.14%<br>BS512：-0.69% / +0.36%<br>BS1024：-0.83% / -1.16%<br>[完整30轮分布](megamoe/pr3-modes-fixed-16p-20261211.md)；T0/T1，正数更慢 |
| `no-combine` | **新增原生融合阶段裁剪；非已有旧API**；已完成MTE、URMA6配对 | **MTE、URMA6六BS×T0/T1/C1，每case30轮，正确性、timer/clock及收尾验收通过** | MTE：<br>BS32：-0.55% / +0.06%<br>BS64：+0.06% / -0.07%<br>BS128：-0.18% / +0.10%<br>BS256：+0.21% / +0.39%<br>BS512：-0.38% / -0.03%<br>BS1024：-0.29% / -0.30%<br>URMA6：<br>BS32：-0.14% / -0.04%<br>BS64：-0.18% / -0.09%<br>BS128：-0.39% / +0.02%<br>BS256：-0.24% / +0.25%<br>BS512：-0.30% / -0.19%<br>BS1024：+0.02% / -0.05%<br>[完整30轮分布](megamoe/pr3-modes-fixed-16p-20261211.md)；T0/T1，正数更慢 |
| `no-dispatch` | **PR1原no-dispatch冻结重放API**；已完成MTE、URMA6配对 | **MTE、URMA6六BS×T0/T1/C1，每case30轮，正确性、timer/clock及收尾验收通过** | MTE：<br>BS32：-0.57% / -0.19%<br>BS64：+1.04% / -0.18%<br>BS128：+1.29% / -0.10%<br>BS256：-0.33% / +2.07%<br>BS512：-0.14% / -0.12%<br>BS1024：-0.37% / -0.33%<br>URMA6：<br>BS32：-0.40% / +0.25%<br>BS64：+1.54% / +1.48%<br>BS128：+2.97% / +3.46%<br>BS256：+4.74% / +2.82%<br>BS512：+1.06% / +0.81%<br>BS1024：+1.01% / +0.63%<br>[完整30轮分布](megamoe/pr3-modes-fixed-16p-20261211.md)；T0/T1，正数更慢 |
| `dispatch-combine` | **新增原生融合阶段裁剪；非已有旧API**；原DeepEP通信API另计；已完成MTE、URMA6配对 | **MTE、URMA6六BS×T0/T1/C1，每case30轮，正确性、timer/clock及收尾验收通过** | MTE：<br>BS32：-0.66% / -0.33%<br>BS64：-0.23% / +0.12%<br>BS128：-1.97% / -0.82%<br>BS256：-4.81% / -3.20%<br>BS512：-5.09% / -4.80%<br>BS1024：-6.03% / -5.65%<br>URMA6：<br>BS32：+9.90% / +5.47%<br>BS64：+7.10% / +6.21%<br>BS128：+9.39% / +6.35%<br>BS256：+2.74% / +1.14%<br>BS512：+2.07% / +2.29%<br>BS1024：+1.12% / +1.17%<br>[完整30轮分布](megamoe/pr3-modes-fixed-16p-20261211.md)；T0/T1，正数更慢 |
| `no-dispatch-combine` | **新增原生融合阶段裁剪；非已有旧API**；已完成MTE、URMA6配对 | **MTE、URMA6六BS×T0/T1/C1，每case30轮，正确性、timer/clock及收尾验收通过** | MTE：<br>BS32：-0.14% / +0.02%<br>BS64：-0.05% / +0.03%<br>BS128：-0.35% / -0.12%<br>BS256：+0.16% / +0.52%<br>BS512：-0.08% / -0.13%<br>BS1024：+0.01% / -0.04%<br>URMA6：<br>BS32：-0.03% / +0.39%<br>BS64：-0.21% / +0.00%<br>BS128：-0.23% / +0.12%<br>BS256：+0.37% / +0.30%<br>BS512：-0.12% / -0.20%<br>BS1024：+0.16% / -0.09%<br>[完整30轮分布](megamoe/pr3-modes-fixed-16p-20261211.md)；T0/T1，正数更慢 |
| `baseline`非融合八步 | 原有DeepEP/GMM入口保留 | 不支持 | 不适用 |

历史五组参数×七模式共35组合、各16rank×三轮的记录保留；本轮控制与参考实现已变，不能将历史结果扩为当前全矩阵通过。

## 通信及模型参数

| 能力/参数 | 原生旧入口 | TileXR |
| --- | --- | --- |
| 默认MTE Dispatch＋MTE Combine | 原生kernel保留 | **full六BS/T0/T1/C1正式通过**；**非full已完成：no-combine、no-dispatch、no-dispatch-combine、dispatch、combine、dispatch-combine**；其余按模式行标注 |
| MTE Dispatch＋`--combine-policy urma-v0` | **PR1 full六BS/T0/T1、clock1已测** | **原MTE融合调度＋TileXR shared-QP Combine，EP16 full六BS/T0/T1、clock1已测**；*其他模式与EP64已实现未测* |
| `--dispatch-urma-write` | 原生EP64实验入口保留，本轮不作EP16旧基线 | **TileXR持有队列和注册的URMA WRITE Dispatch：full六BS/T0/T1/C1、七模式BS128/T0/T1/C1/phase1通过**；其他BS的非full URMA Dispatch未测 |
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
