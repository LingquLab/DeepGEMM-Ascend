# PR3 能力矩阵

仅按“原生旧入口 / TileXR”分列，MTE/URMA是参数组合。TileXR列中，**当前候选已实机验证**加粗，*已实现但未完成当前匹配实测*使用斜体；不支持保持普通字体。历史记录单列说明，不能代替新入口的验证。

性能差距已通过[端口与完成协议两轮16p对照定位](megamoe/pr3-perf-diagnosis-20261211.md)。代码现已接入匹配端口及批次末尾CQE/SQ frontier回收，先发布再做实机回归。28项Python CPU、C++QP排列与4项设备头编译检查通过；74c0eca五项16p full冒烟通过，MTE/MTE、URMA6、URMA6+2三套正式ABBA已完成。full行已更新为三套修复后数据，其他行历史范围不扩为新代码全矩阵通过。

本轮又完成相同Dispatch路径的四组对照：**原生与TileXR均为MTE Dispatch＋URMA v0 Combine，16p六BS×timer0/1、clock1/at-first，各侧60轮，输出指纹及收尾通过**。队列写者、CQE策略与端口布局仍有区别，见[同路径性能报告](megamoe/pr3-16p-mte-urma-full-20261211.md)；下方full性能列更新为这组数据。

2026-12-11此前新增22/23双机16p full四组正式复测：PR1 MTE Dispatch＋URMA Combine，对比PR3 URMA Dispatch＋URMA Combine；六BS×timer0/1、clock1/at-first均通过，逐rank输出指纹一致。Dispatch及队列配置不同，不能当作纯通信域开销，见[本轮完整参数与性能](megamoe/pr3-16p-urma-full-20261211.md)。其余单元格保留原验证范围。

此前在a5-31-22（177.31.22.1）和a5-31-23（177.31.23.1）各0–7、共16p，完成当前七项控制隔离与参考校验用例后，按用户要求停止测试。七项数值/控制来源验收通过；六项原控制器通过，第七项测试体退出0、独立资源后查安全，但原即时后查失败回执保留。该组用于功能调试，不纳正式性能对照，见[本组验证记录](pr3/validation-16p-control.md)。

## 算子模式

| 能力/参数 | 原生旧入口 | TileXR | 相对原生旧入口性能 |
| --- | --- | --- | --- |
| `full` | **PR1 MTE Dispatch下MTE/MTE、URMA6、URMA6+2三套六BS/T0/T1/C1各60轮通过** | **修复版同三套配置全部通过，跨后端逐rank SHA一致**；*URMA Dispatch两套full六BS性能继续补测* | 新版差异T0/T1：<br>MTE/MTE：<br>BS32：-0.17% / -0.31%<br>BS64：-0.16% / -0.18%<br>BS128：-0.19% / +0.12%<br>BS256：-0.00% / +0.47%<br>BS512：-0.37% / -0.14%<br>BS1024：-1.35% / -1.45%<br>URMA6：<br>BS32：+0.32% / -0.40%<br>BS64：+1.77% / +0.39%<br>BS128：+3.07% / +2.87%<br>BS256：+1.27% / +1.33%<br>BS512：+0.86% / +0.75%<br>BS1024：+0.44% / +0.25%<br>URMA6+2：<br>BS32：+0.65% / -0.39%<br>BS64：+1.51% / +0.17%<br>BS128：+2.40% / +2.23%<br>BS256：+1.30% / +1.11%<br>BS512：+0.94% / +0.94%<br>BS1024：+0.52% / +0.34%<br>[完整正式分布](megamoe/pr3-full-fixed-16p-20261211.md)；正数更慢；BS128残差保留 |
| `dispatch` | 原DeepEP API保留，历史BS32/C1/30轮event通过；另有新增原生裁剪 | *MTE/URMA独立Dispatch已实现，未完成本轮新入口匹配验证；历史BS32基础通过* | 没有本轮匹配正式性能对照 |
| `combine` | 原DeepEP API保留，历史BS32/C1/30轮event通过；融合裁剪对照另计 | **MTE combine-only作为NC/仅GMM的区间外参考调用已通过**；*独立MTE/URMA Combine用例未完成本轮匹配验证* | 验证用Combine不计入选中模式event，不冒充独立Combine性能 |
| `no-combine` | PR1无此旧入口；新增原生裁剪，本轮BS32/T0/C0三轮通过 | **MTE BS32/T0/C0三轮、URMA BS128/T1/C1三轮＋10预热30正式通过；逐route交付及full输出零容差校验** | 新增裁剪对照；本轮BS/timer条件未配齐，不给正式差异百分比 |
| `no-dispatch` | PR1冻结输入重放API保留，旧版六BS数据已保存 | **URMA Combine：BS128/T0/C1，三轮＋10预热30正式通过**；*MTE及其他参数已实现，未完成本轮新入口全档验证* | 旧控制MTE（各侧60轮；新版对照已停止）：<br>BS32：T0 +0.56% / T1 -0.42%<br>BS64：T0 +0.97% / T1 -0.23%<br>BS128：T0 +1.10% / T1 -0.17%<br>BS256：T0 -0.42% / T1 +2.40%<br>BS512：T0 -0.06% / T1 -0.07%<br>BS1024：T0 -0.22% / T1 -0.19%<br>URMA：待匹配复测；原PR1旧入口对照；正数更慢 |
| `dispatch-combine` | 原DeepEP两个API保留，历史BS32/C1/30轮event通过；融合裁剪另计 | *MTE/URMA已实现，未完成本轮新入口匹配验证；历史BS32基础通过* | 没有本轮匹配正式性能对照 |
| `no-dispatch-combine` | 新增原生裁剪：BS1024/T1/C1测试体数值与10+30通过；即时资源后查失败，独立后查安全，详见记录 | **MTE仅GMM：BS1024/T1/C1，三轮＋10预热30正式通过，选中输出区保持NaN，组合参考通过**；*URMA路径已实现未完成本轮匹配验证* | 原生配对用例资源首查存在归属未确认PID，不纳正式性能对照 |
| `baseline`非融合八步 | 原有DeepEP/GMM入口保留 | 不支持 | 不适用 |

历史五组参数×七模式共35组合、各16rank×三轮的记录保留；本轮控制与参考实现已变，不能将历史结果扩为当前全矩阵通过。

## 通信及模型参数

| 能力/参数 | 原生旧入口 | TileXR |
| --- | --- | --- |
| 默认MTE Dispatch＋MTE Combine | 原生kernel保留 | **本轮MTE域no-combine与仅GMM验证通过**；*其他模式已实现未完成本轮验证* |
| MTE Dispatch＋`--combine-policy urma-v0` | **PR1 full六BS/T0/T1、clock1已测** | **原MTE融合调度＋TileXR shared-QP Combine，EP16 full六BS/T0/T1、clock1已测**；*其他模式与EP64已实现未测* |
| `--dispatch-urma-write` | 原生EP64实验入口保留，本轮不作EP16旧基线 | **迁移的URMA WRITE Dispatch，队列和注册由TileXR持有；本轮full/no-dispatch/no-combine验证通过** |
| `--combine-policy mte` | 原逻辑保留 | **MTE域及验证用MTE Combine已运行**；*URMA Dispatch＋MTE Combine独立全模式组合已实现未完成本轮验证* |
| `--combine-policy urma-v0` | 原full/no-dispatch保留Hcomm队列 | **MTE/URMA Dispatch的full六BS/T0/T1，以及此前URMA no-dispatch128通过**；*其他模式未完成匹配验证*；关闭Combine的模式只在区间外准备使用该policy |
| `--combine-policy auto` | 原EP/形状策略保留 | *保留原选择逻辑，EP16选MTE，不固定URMA v0；本轮未单独测试auto* |
| 关闭通信阶段时的policy | 新增裁剪也跳过相应阶段 | **关闭的阶段不在被测kernel发送payload**；准备、验证与clock仍可在event外通信 |
| `--urma-ports auto/6/6+2` | **full显式6/6+2六BS/T0/T1/C1正式通过**，原生auto逻辑保留 | **full显式6/6+2六BS/T0/T1/C1正式通过；EP16 auto端口6的BS32/T0冒烟通过**；*no-dispatch显式覆盖、EP64未测；auto后端策略未改* |
| POD Union/V5 | 原full已有范围 | 不支持；不将原策略选中的V5静默降级为v0 |
| EP8/16/64 | 原full/no-dispatch保留原有支持范围 | **EP16保留上述有限用例实测**；*EP8 MTE和EP64 MTE/URMA已按实际rank数适配，CPU检查通过，C++/设备编译及实机未测*；不支持EP8 URMA Dispatch |
| EP32、LL0、RMSNorm/FP32输出 | 原full/no-dispatch保留原有支持范围 | 不支持；统一阶段入口仍限定LL1、BF16 |
| H5120/I2304、E384/topk6/shared1、clamp10、balanced | 原入口保留 | **本轮七项用例均采用该配置** |
| BS32～1024 | 原有范围保留 | **full的BS32～1024、T0/T1、C1已于12月11日完成16p实测；其他已测范围为no-dispatch128、no-combine32/128、仅GMM1024**；*其余组合已实现未测* |
| uniform/skew及其他合法模型配置 | 原有入口按原约束处理 | *接口已实现，本轮未测；裁剪仍须满足ring容量guard* |

## timer、clock、phase trace与计时

| 能力/参数 | 原生旧入口 | TileXR |
| --- | --- | --- |
| `--timer 0` | 原full/no-dispatch及新增裁剪可关闭 | **URMA full六BS、no-dispatch128、MTE no-combine通过**；*其他组合未完成匹配验证* |
| `--timer 1` | 原融合GM timer保留；本轮新增原生仅GMM测试体通过；DeepEP三个通信API不支持融合GM timer | **URMA full六BS、MTE仅GMM1024及URMA no-combine128通过**；*其他组合已实现未完成本轮匹配验证* |
| timer CSV/Perfetto JSON | 原v4协议保留 | **full六BS及此前T1用例已导出并解码原生v4 trace；本轮TileXR各192份CSV/JSON（两侧合计各384份）已核验**；*其他路径未完成本轮验证* |
| `--timer-warmups` | 普通launcher/worker可配置，默认10；受限快照仅默认值 | **本轮T1默认10通过**；*非默认值已实现未实测*；不改变正式10预热＋30轮 |
| `--clock-align 0` | 保留原有行为 | **MTE no-combine32三轮变种子与跨轮退休验证通过**；*其他组合未完成本轮匹配验证* |
| `--clock-align 1` | 原生HCCL路径保留 | **URMA full六BS/T0/T1及此前no-dispatch128/no-combine128、MTE仅GMM1024通过；同域Host bootstrap及借用mailbox校准** |
| `--align-mode at-first` | 每轮首个被测launch前对齐 | **本轮融合首launch对齐通过** |
| `--align-mode every` | 暂不支持，入口禁用 | 暂不支持；不启用、不测试，等待用户后续明确开放，不列入补测计划 |
| `--dispatch-phase-trace` | 普通旧MTE入口不提供；原生URMA实验入口另计 | *已实现，当前七项均phase0，未完成新入口实机验证；URMA细分事件与MTE native_gm_timer_projection分别标识，不能当同粒度* |
| clock开启后的trace坐标 | 原timer支持rank0映射 | **上述T1/C1用例通过，原始cycle保留rank-local并附rank0映射** |
| `--measure-timer` | 原full/no-dispatch为task PMU；新增裁剪为event；DeepEP通信API保留step event | **full六BS×T0/T1各侧16rank×60正式样本及此前no-dispatch128、仅GMM1024/no-combine128通过**；*其他组合已实现未测* |
| `--measure-combine` | 原full/no-dispatch需T1和measure-timer | **full六BS/T1的逐轮Combine包络及trace已验证，各侧60轮**；*其他模式未完成当前匹配验证* |
| `--profile-timer`、msprof kernel CSV | 原入口保留 | 不支持 |

计时区间只包选中的融合launch及最终Host提交间隙；full准备、恢复/清毒、JIT、clock校准/sleep、组合参考和结果核对在event外。stream event不能与task PMU混用。无Combine阶段在每轮检查后经控制通道汇合，随后才允许复用源输入与fast metadata。

MTE phase使用真实v4事件/cycle、1000起的独立ID及名称字典、按记录数分配；原timer溢出拒绝导出。timer0的临时phase缓冲仅用于独立捕获，正式采样仍传空timer；CPU隔离检查通过，实机组合尚未测试。

## 验证与停止状态

本次隔离前，Gloo/Store混用、唯一端口以及只替换clock的候选都出现过间歇Gloo异常。统一入口现在将测试计数、barrier和参考交换也隔离到TileXR Host或HCCL，未改算子kernel。当前有限用例通过不等于已定位旧Gloo根因，也不证明任意长序列稳定性。

原生旧DeepEP三通信API、历史35个基础组合和旧MTE60轮数据均保留原范围。no-combine/full源临时区末态快照差异仍未归因；当前组合参考使用真实送达值和最终输出，不把临时区末态当作正确结果。

按用户指令，本组结束后停止全部后续NPU测试。12月11日已完成full六BS×timer0/1的两侧MTE Dispatch＋URMA Combine四组对照，以及此前原生MTE Dispatch/URMA Combine与TileXR双URMA四组对照；MTE Dispatch＋MTE Combine在新入口的完整交叉对照、其余模式/phase/路由抽样未完成，明确保留未测标记，不将失败chunk或probe拼成完整正式性能结论。

- [本组16p验证记录](pr3/validation-16p-control.md)
- [双机16p README](pr3/README.md)
- [历史性能与本轮边界](megamoe/pr1-pr3-16p-comparison.md)
- [阶段实现与参考机制](tilexr-dispatch.md)
