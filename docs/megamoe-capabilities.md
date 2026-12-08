# PR3 能力矩阵

只按“原生旧入口 / TileXR”分列，MTE、URMA放在参数行及各单元格的范围中。TileXR列中，**已支持且实机通过**加粗，*已实现但未完成匹配实测*使用斜体；不支持保持普通字体。历史记录不能代替本轮候选或新组合的验证。

本轮目标主机为a5-31-22（177.31.22.1）、a5-31-23（177.31.23.1），各设备0–7，共16p。先补齐七种op-mode，再进行性能对比，其余能力随后补齐。`--combine-policy auto`保留原选择逻辑，EP16当前选择MTE，不强制URMA v0。

## 算子模式

| 能力/参数 | 原生旧入口 | TileXR | 相对原生旧入口性能 |
| --- | --- | --- | --- |
| `full` | 保留PR1完整融合API；本轮原生kernel的MTE/URMA Combine均通过16p基础验证 | **MTE Dispatch＋MTE Combine、URMA Dispatch＋MTE/URMA Combine：16p BS32，各3轮通过** | 旧控制MTE（各侧60轮；新版重采中）：<br>BS32：T0 -0.29% / T1 -0.30%<br>BS64：T0 -0.09% / T1 +0.06%<br>BS128：T0 -0.10% / T1 -0.02%<br>BS256：T0 -0.09% / T1 +0.38%<br>BS512：T0 -0.41% / T1 -0.14%<br>BS1024：T0 -1.41% / T1 -1.52%<br>URMA：待匹配复测；原PR1旧入口对照；正数更慢 |
| `dispatch` | 保留原DeepEP API；匹配依赖已重新构建，本轮BS32、clock1、30轮event通过。另有原生kernel裁剪对照 | **修正前MTE/URMA Dispatch：16p BS32，各3轮，接收数据、scale、元数据与计数通过**；*当前跨轮退休修正待匹配复测* | 原DeepEP API与融合裁剪的实现、布局不同；暂未选入主性能表 |
| `combine` | 保留原DeepEP API，本轮BS32、clock1、30轮event通过；原生kernel裁剪对照已通过 | **MTE/URMA Combine：16p BS32，各3轮，模拟逐route全1、shared全0，输出精确等于topk** | 暂未选入主性能表 |
| `no-combine` | PR1没有该旧入口；新增原生kernel阶段裁剪，16p BS32基础通过 | **修正前MTE/URMA Dispatch＋GMM：16p BS32，各3轮，通过真实送达参考及重建输出零容差检查**；*当前跨轮退休修正待匹配复测* | MTE：待匹配复测<br>URMA：待匹配复测；新增原生裁剪对照；正数更慢 |
| `no-dispatch` | 保留PR1冻结输入及重放API；本轮原生kernel的MTE/URMA Combine基础通过 | **GMM＋MTE/URMA Combine：16p BS32，各3轮，与full输出一致** | 旧控制MTE（各侧60轮；新版重采中）：<br>BS32：T0 +0.56% / T1 -0.42%<br>BS64：T0 +0.97% / T1 -0.23%<br>BS128：T0 +1.10% / T1 -0.17%<br>BS256：T0 -0.42% / T1 +2.40%<br>BS512：T0 -0.06% / T1 -0.07%<br>BS1024：T0 -0.22% / T1 -0.19%<br>URMA：待匹配复测；原PR1旧入口对照；正数更慢 |
| `dispatch-combine` | 保留原DeepEP两API，本轮BS32、clock1、30轮event通过；原生kernel裁剪对照已通过 | **MTE/URMA：16p BS32，各3轮；跳过GMM，在区间外准备模拟专家输出** | 暂未选入主性能表 |
| `no-dispatch-combine` | 新增原生kernel阶段裁剪，16p BS32基础通过 | **新增：仅GMM（Linear1、SwiGLU、Linear2和shared expert），16p BS32，各3轮通过；最终输出区保持NaN，并用真实逐route数据重建结果对拍** | MTE：待匹配复测<br>URMA：待匹配复测；新增原生裁剪对照；正数更慢 |
| `baseline`非融合八步 | 原DeepEP/GMM入口保留，原有NOT_CHECKED口径不变 | 不支持 | 不适用 |

本轮基础验证覆盖五组参数：原生MTE Combine、原生URMA v0 Combine、TileXR MTE Dispatch＋MTE Combine、TileXR URMA Dispatch＋MTE Combine、TileXR URMA Dispatch＋URMA v0 Combine。每组七模式，合计35个组合、每组合16rank×3轮正确性记录；准备full及额外JIT预热不计为这三轮。各组正常退出，16卡前后空闲、无超时强杀。此处原生kernel裁剪对照通过，不等于原DeepEP API已经全部复测。

## 通信参数

| 能力/参数 | 原生旧入口 | TileXR |
| --- | --- | --- |
| 默认MTE Dispatch | 原生完整kernel保留 | **不传`--dispatch-urma-write`时使用原生MTE kernel，TileXR持有memory domain和peer-memory；七模式BS32基础通过** |
| `--dispatch-urma-write` | 原生EP64实验worker保留，本轮不以其作为16p旧基线 | **迁移的URMA WRITE Dispatch，队列及内存由TileXR提供；同机及首块仍有MTE路径，七模式基础通过** |
| `--combine-policy mte` | 原逻辑保留 | **普通MTE与URMA Dispatch两条路径均完成七模式基础验证** |
| `--combine-policy urma-v0` | full/no-dispatch保留原URMA v0算法及Hcomm队列 | **URMA Dispatch路径复用原URMA v0调度，队列接入TileXR，七模式基础通过**；普通memory-only MTE域尚不提供URMA队列 |
| `--combine-policy auto` | 原EP/形状策略保留 | **原六模式历史已测试，EP16选择MTE**；*新增仅GMM模式已实现，auto组合未单独实测* |
| 关闭某通信阶段时的policy | 原生新增裁剪同样跳过相应阶段 | **被关闭阶段不发送payload**；policy可影响区间外的full参考准备，不能据此声称被关闭阶段执行了URMA |
| `--urma-ports 6/6+2` | 原full/no-dispatch支持 | 不支持；仅接受auto |
| POD Union/V5 | 原生full已有入口 | 不支持；原策略选中未适配方案时明确报错，不降级为v0 |
| EP32/64 | 原生full/no-dispatch已有范围；新增裁剪入口仅EP16 | 不支持；当前仅双机各8卡、EP16 |

## timer、clock、phase trace与计时

| 能力/参数 | 原生旧入口 | TileXR |
| --- | --- | --- |
| `--timer 0` | 原full/no-dispatch及新裁剪可关闭；DeepEP通信API没有原生融合GM timer | **修正前七模式基础验证均关闭timer通过**；*dispatch/no-combine的跨轮退休修正待匹配复测* |
| `--timer 1` | full/no-dispatch沿用原GM timer；新裁剪代码已接通，待本轮验证。DeepEP通信API不支持该融合timer | **MTE full/no-dispatch：六档BS、clock1、每侧两组各30轮通过；URMA原六模式有历史16p记录**；*其余MTE组合、新增仅GMM已实现，匹配实测进行中* |
| timer CSV/Perfetto JSON | 原v4协议及解码器保留 | **MTE full/no-dispatch六档及URMA原六模式历史已测试**；*新增仅GMM等其余路径已接通，未完成本轮导出验证* |
| `--timer-warmups` | 普通launcher和worker均可配置，默认10次后导出第11次；受限快照只接受默认值 | **MTE full/no-dispatch及URMA六模式历史默认值已测试**；*launcher已补透传，其他模式与非默认值未完成实机验证*；不改变正式采样的10预热＋30轮 |
| `--clock-align 0` | 保留 | **修正前五组参数的七模式基础验证均通过**；*dispatch/no-combine的跨轮退休修正待匹配复测* |
| `--clock-align 1` | 原full/no-dispatch保留；本轮旧DeepEP三个通信模式的at-first通过 | **MTE full/no-dispatch：六档BS、timer0/1每侧两组各30轮通过；URMA原六模式历史已测试**；*其余MTE组合及新增仅GMM已实现，匹配实测进行中* |
| `--align-mode at-first/every` | 原融合API保留；DeepEP分步API另支持按step对齐 | **URMA原六模式有历史实测**；*其余七模式组合均已接入at-first/every，匹配实测进行中* |
| `--dispatch-phase-trace` | 原生普通MTE旧入口不提供此开关；原生EP64 Dispatch实验路径另计 | **URMA原六模式历史已测试，96lane原始cycle及阶段缺席检查通过**；*新增仅GMM及MTE七模式已实现，未完成实机验证。MTE使用原生GM timer投影，非URMA同粒度事件* |
| clock开启后的trace坐标 | 原timer支持rank0坐标 | **MTE full/no-dispatch六档及URMA原六模式历史已测试**；*其余路径已接入未完成本轮验证*；关闭clock时保留rank-local坐标 |
| `--measure-timer` | 原full/no-dispatch为task PMU；新增裁剪为stream event；DeepEP通信API保留30轮step event | **MTE full/no-dispatch六档、timer0/1各侧60轮通过；URMA原六模式历史已测试**；*其余MTE模式及新增仅GMM已实现未完成本轮正式验证* |
| `--measure-combine` | 需full/no-dispatch、timer1及measure-timer | **URMA full/no-dispatch历史已测试**；*MTE已实现未测试*；该包络含等待与流水重叠，不是纯网络时间 |
| `--profile-timer`、msprof kernel CSV | 原生已有profiling入口，未作为本轮对比口径 | 不支持 |

本轮性能对照统一使用stream event、10轮预热、30轮正式采样，按同轮最慢rank及rank极差统计，不能与task PMU直接混合。完整输入准备、JIT、参考计算、clock校准/sleep及正确性核对在event之外；event仍包含最终Host提交间隙，不能当作纯指令执行时间。

MTE的phase捕获额外运行一次带原生v4 GM timer的kernel，按真实事件数生成96lane NPY/JSON，标记`source=native_gm_timer_projection`，使用1000起的独立事件ID并附名称字典；不构造URMA的细分阶段。timer0时该临时缓冲只用于独立捕获，正式采样仍传空timer；timer1时共享正常的第11次trace捕获。保留rank-local原始cycle，clock开启时附rank0映射。原timer溢出直接拒绝导出，投影不截断；无通信模式允许公共收尾及GMM2/FIX等待，但拒绝真正被裁剪的发送/归并事件。以上CPU检查通过，待实机验证。

同一采样窗口输入不变时，裁剪模式只在区间外准备一次full参考，随后恢复控制字、清毒并逐轮校验；三轮变更种子的正确性检查仍分别准备。批量比较使用与原生入口一致的最大容量及progress跨度，并记录实际跨度。上述新的采样准备和几何统一正在实测，不用基础三轮结果代替正式性能结论。

现版Clock复用TileXR域的Host bootstrap交换int64时钟标量，设备校准仍用该域尾部peer-memory mailbox；Gloo保留用于测试准备与参考检查。原生入口继续使用HCCL。已完成四组控制替换验证，共14个case：URMA full/timer0和no-dispatch/timer1各六档BS，MTE full/BS32/timer0与no-dispatch/BS1024/timer1；全部clock1、16rank、10预热＋30正式、正确性与正常收尾通过，记录均标记`control_backend=tilexr-bootstrap`。

原Gloo／Store混合控制曾间歇出现接收长度异常；固定模式、唯一端口及进程清理均未根治。带诊断的一次通过未观测到序列分歧或Store键跨端口传输，不能据此解释原abort。失败与诊断记录保留；新控制替换的通过也不等于已定位旧路径根因。右侧现有MTE百分比来自旧控制版本，正在按统一的新控制候选重新采样，不将替换probe和旧组拼成同一版正式数据。

## 模型与其他参数

| 能力/参数 | 原生旧入口 | TileXR |
| --- | --- | --- |
| 默认生产模型 | 原生入口保留 | **H5120/I2304、E384/topk6/shared1、LL1、BF16、clamp10、balanced，七模式基础通过** |
| BS32～1024 | 原生已有入口 | **MTE full/no-dispatch本轮六档通过；URMA full历史六档通过**；*其余模式的多档正在补测* |
| uniform/skew | 原生已有入口 | **URMA full历史BS32通过**；*其他模式、较大BS抽样未完成* |
| LL0 | 原生full支持 | 当前统一阶段入口不支持，仅LL1 |
| RMSNorm / FP32输出 | 原生full/no-dispatch原有接口保留 | 不支持 |
| 其他合法H/I/E/topk/shared配置 | 原入口按原约束处理 | *接口已接入，但本轮仅默认生产形状通过*；不能外推到任意配置 |

## 证据与边界

- 本轮工作目录：`/mnt/weight/c00996840/ai/tmp/pr3-seven-20261209`；每次运行按`a5/`与`a5-23/`分别回收日志、逐rank结果和控制器收尾。临时执行位于两机`/tmp/c00996840/pr3-seven-20261209`，重要结果在释放锁后复制到共享盘。
- `smoke-fixed-20261209-021350`：原生MTE及TileXR MTE，两组各七模式，均正常退出及16卡后查空闲。
- `smoke-native-urma-20261209-022148`：原生URMA Combine，七模式通过，正常退出及后查空闲。
- `smoke-tilexr-urma-20261209-022745`：URMA Dispatch分别搭配MTE/URMA Combine，两组各七模式通过，正常退出及后查空闲。
- 基础候选Host扩展SHA256：`677def3c5757f37702b26d9b8c6226c031ab7d76a75e6d61e2abb6b3988aba39`。首轮纯combine漏关闭Dispatch生产者，已修正并强制重建；失败记录保留，不能计为通过。
- 新控制版本：`probe-store-clock-full-20261209-042542`（full六档）、`probe-store-nogroup-nodp-20261209-044702`（no-dispatch六档），各timer0/1、16rank×30轮，通过前后空闲与正常退出。
- `ablation-nodp-c1-separated-20261209-033153`：MTE no-dispatch的timer0/1＋clock1、BS32、最大容量1024、实际progress跨度796；各16rank×30轮，正常退出及16卡前后空闲。
- Host控制候选的50项相关CPU检查通过。旧控制版本MTE full/no-dispatch四组数据已齐，每侧60轮，四组输出指纹一致；B2原运行器回执保留收尾超时失败，采用独立进程、端口、16卡占用与锁后查补证。分组P50、排障间隔及补证边界见[性能对比口径与结果](megamoe/pr1-pr3-16p-comparison.md)。统一Host控制的正式对照及新增裁剪仍在复测。
- [双机16p使用说明](pr3/README.md)、[URMA实现及限制](tilexr-dispatch.md)。旧六模式timer/clock/phase证据见[此前22/23归档](megamoe/results/tilexr-a531-capabilities-validation.json)，不代替本轮新能力验证。

保留原有边界：生产full的重复一致性及expert counts不是独立数学参考；URMA Combine与同Dispatch下的MTE Combine精确对拍只验证Combine。no-combine使用full真正送达的逐route数据，源临时区末态快照差异仍未归因。

独立审查补充了dispatch/no-combine的跨轮生命周期边界：在结果检查后、event区间外汇合，防止clock0快rank提前改写慢rank仍读取的源输入或fast metadata。该检查适配修正尚待匹配实机复测；此前基础三轮通过不能证明不存在跨轮竞态。full/no-dispatch的性能代码不受此修正影响。
