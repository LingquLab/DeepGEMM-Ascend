# PR3 能力矩阵

状态口径：**已测试**表示有匹配路径的NPU实测证据；**没测试已实现**表示代码及接口已接入，但没有匹配的实机通过记录；**不支持**表示未接入或入口明确拒绝。CPU测试、离线编译及其他后端的成功不等于本路径已测试。原生列的已测试包含继承的历史实测，不能作为PR3最新提交的全量硬件回归。

本表比较三条不同路径：原生HCCL/DeepEP入口；PR2 TileXR普通MTE离线adapter；PR3显式 `--comm-backend tilexr --dispatch-urma-write`。PR3的Dispatch使用迁移的URMA实现；Combine按原策略选择MTE或PR2 URMA v0调度，未替换为DeepEP。当前EP16的auto选MTE，显式urma-v0的队列也由TileXR提供。

最新22/23验证：**六种op-mode的timer1＋clock1＋phase trace＋30轮采样全部通过**，提前量为1,000,000µs；full及no-dispatch的Combine包络也通过。各模式均有16rank、三轮正确性及480个正式样本，共2880个正式rank样本、96份timer CSV、96份完整phase NPY。其他参数组合仍按实际范围标注；PR1/PR3性能对比尚未开始，[统一测量口径与抽样计划](megamoe/pr1-pr3-16p-comparison.md)已记录。

PR3列字体：**已支持且测试通过**，*已支持但未测试*；不支持或测试未通过保持普通字体。同一单元格含多个范围时分别标注。

性能列口径：差异百分比＝（PR3每轮最慢rank耗时的P50／原生同口径P50－1）×100%；**正数表示PR3更慢，负数表示更快**。T0/T1分别为timer0/1，clock全程开启。full/no-dispatch主表使用原auto策略，balanced路由；显式URMA v0另列。同环境、同口径数据完整前填“待复测”，不从历史异口径数据推算。六档详细表及其他路由抽样见[性能对比报告](megamoe/pr1-pr3-16p-comparison.md)。

## 算子模式与通信

| 能力/参数 | 原生旧入口 | PR2 TileXR MTE | PR3 TileXR URMA | 相对原生旧入口性能 |
| --- | --- | --- | --- | --- |
| `full` | 已测试：历史16p/32p/64p，见原生报告 | 已测试：16p六档 | **已测试：16p BS32×3轮；a5-8候选0076e67，a5-31-22/23候选df91146** | BS32：T0待复测 / T1待复测<br>BS64：T0待复测 / T1待复测<br>BS128：T0待复测 / T1待复测<br>BS256：T0待复测 / T1待复测<br>BS512：T0待复测 / T1待复测<br>BS1024：T0待复测 / T1待复测 |
| `dispatch` | 已测试：DeepEP API，非PR3 Dispatch | 不支持 | **已测试：16p BS32；a5-8候选2208004，22/23候选df91146** | 未抽样；原生为DeepEP分步API，与本列路径不同 |
| `combine` | 已测试：DeepEP API | 不支持 | **已测试：16p BS32，PR2 URMA v0调度＋TileXR队列；含22/23基础验证** | 未抽样；原生为DeepEP分步API，与本列路径不同 |
| `no-combine` | 不支持 | 不支持 | **已测试：5e18c35及22/23候选df91146，16p BS32，真实送达参考及重建输出零容差**；源快照差异未归因 | PR1无同模式基线，不计算差异百分比；仅报告PR3分项 |
| `no-dispatch` | 已测试：16p，MTE/URMA v0 | 不支持 | **已测试：16p BS32，准备数据恢复后GMM＋Combine；含22/23基础验证** | BS32：T0待复测 / T1待复测<br>BS64：T0待复测 / T1待复测<br>BS128：T0待复测 / T1待复测<br>BS256：T0待复测 / T1待复测<br>BS512：T0待复测 / T1待复测<br>BS1024：T0待复测 / T1待复测 |
| `dispatch-combine` | 已测试：DeepEP两API | 不支持 | **已测试：16p BS32，跳过GMM，区间外模拟专家输出** | 未抽样；原生为DeepEP分步API，与本列路径不同 |
| `baseline`非融合八步 | 已测试：历史运行；输出标NOT_CHECKED | 不支持 | 不支持 | 不适用 |
| URMA WRITE Dispatch | 没测试已实现：迁移的原生Hcomm EP64 worker实验路径 | 不支持 | **已测试：16p BS32 full** | 见关联op-mode；本项不单独计算百分比 |
| MTE Combine对照 | 已测试 | 已测试 | **已测试：full同输入精确对拍** | 见关联op-mode；本项不单独计算百分比 |
| URMA v0 Combine | 已测试：原生16p/64p等历史记录 | 不支持 | **已测试：16p BS32 full** | 显式URMA v0：full/no-dispatch六档BS、T0/T1待复测，见详细对照表 |
| `--combine-policy auto` | 已测试：原生形状策略 | 已测试：MTE | **已测试：5e18c35六模式EP16均选MTE，复用原策略**；不静默降级V5 | 主表采用原auto策略，EP16两侧均为MTE Combine；待复测 |
| `--combine-policy mte` | 已测试 | 已测试 | **已测试：旧PR3 full BS32对照路径** | 见关联op-mode；本项不单独计算百分比 |
| `--combine-policy urma-v0` | 已测试 | 不支持 | **已测试：六模式，BS32**；候选及入口见下方证据 | 显式URMA v0：full/no-dispatch六档BS、T0/T1待复测，见详细对照表 |
| `--urma-ports 6/6+2` | 已测试：原生16p/64p端点对比 | 不支持 | 不支持；仅接受auto | 不适用 |
| POD Union/URMA V5 | 没测试已实现：原生full特定形状；no-dispatch不支持 | 不支持 | 不支持 | 不适用 |
| TileXR owns通信域、peer-memory、注册和SQ/CQ | 不支持：由原生HCCL/Hcomm持有 | 已测试：memory domain，无UDMA队列 | **已测试：full，shared-QP域** | 见关联op-mode；本项不单独计算百分比 |
| 算子payload通过TileXR，Gloo仅作控制及区间外校验 | 不支持：不是原生数据通路约定 | 已测试 | **已测试：full**；no-combine逐route参考另外通过CPU/Gloo收集，不计入算子 | 见关联op-mode；本项不单独计算百分比 |

## timer、clock、phase trace与计时

| 能力/参数 | 原生旧入口 | PR2 TileXR MTE | PR3 TileXR URMA | 相对原生旧入口性能 |
| --- | --- | --- | --- | --- |
| `--timer 0`关闭原生打点 | 已测试；普通full仍可做PMU采样 | 已测试：仅功能测试 | **已测试：full**；不等于30轮PMU采样 | 见full/no-dispatch各BS的T0差异；待复测 |
| `--timer 1` / worker `--timer-dir` | 已测试：原生timer v4接口；部分归档为旧v3数据 | 不支持 | **已测试：六模式三开、lead1000000us；full另有timer-only**；默认提前量的历史失败见证据 | 见full/no-dispatch各BS的T1差异；待复测 |
| `--timer-warmups`及第11次trace导出 | 已测试：原生默认10次准备 | 不支持 | **已测试：六模式默认10预热＋第11次导出**；*非默认预热没测试已实现* | 见关联op-mode；本项不单独计算百分比 |
| worker `--profile-timer`每个profiling sample打点 | 没测试已实现：原生普通kernel | 不支持 | 不支持 | 不适用 |
| `--measure-timer` 10预热＋30轮 | 已测试：原生full/no-dispatch，task PMU | 不支持 | **已测试：六模式三开、每模式480个stream-event样本；full另有四种timer/clock组合**；不是task PMU | 见关联op-mode；本项不单独计算百分比 |
| `--measure-combine`原生combine包络 | 已测试：需timer1＋measure-timer | 不支持 | **已测试：full/no-dispatch三开及30轮包络；full另有timer-only**；均要求timer1＋measure-timer | 见关联op-mode；本项不单独计算百分比 |
| 原生v4 timer CSV/JSON | 已测试：原生路径；旧归档版本另标 | 不支持 | **已测试：六模式各16rank原解码器、CSV/Perfetto JSON，共96份CSV** | 见关联op-mode；本项不单独计算百分比 |
| 原生逐事件GM timer | 已测试：沿用原生GM timer | 不支持 | **已测试：六模式直接GM写入及裁剪阶段发起事件排除**；no-combine的AIV_COMBINE_WAIT表示GMM2完成等待；尚缺细分sched/final-reduce poll槽 | 见关联op-mode；本项不单独计算百分比 |
| Recorder新打点 | 不支持：本PR不引入Recorder | 不支持 | 不支持 | 不适用 |
| `--clock-align 0`关闭对齐 | 已测试 | 已测试 | **已测试：full** | 见关联op-mode；本项不单独计算百分比 |
| `--clock-align 1`校准＋sleep-until-tick | 已测试：原生16p/32p/64p历史记录 | 不支持 | **已测试：六模式三开、lead1000000us、30轮；full另有timer0**；TileXR尾部mailbox＋Gloo CPU、不建HCCL；默认提前量的历史deadline失败未归因 | 见关联op-mode；本项不单独计算百分比 |
| `--align-mode at-first/every` | 已测试：融合launch前；不是kernel内部阶段屏障 | 不支持 | **已测试：full at-first/every、五裁剪at-first三开**；*五裁剪every没测试已实现*；不提供内部阶段屏障 | 见关联op-mode；本项不单独计算百分比 |
| `--align-mode dispatch/combine/dispatch-combine` | 已测试：DeepEP分步API边界 | 不支持 | 不支持 | 不适用 |
| `--clock-align-lead-us`非默认值 | 没测试已实现：默认200000us已有测试 | 不支持 | **已测试：22/23六模式三开，1000000us**；*其他非默认值没测试已实现*；默认200000us的历史范围见证据 | 见关联op-mode；本项不单独计算百分比 |
| 共同rank0时间坐标、offset/release校验 | 已测试：原生clock路径 | 不支持 | **已测试：六模式native timer＋clock＋phase共同导出，各rank参考一致**；原始cycle保留rank本地值，另附rank0映射 | 见关联op-mode；本项不单独计算百分比 |
| worker `--dispatch-phase-dir`原始阶段NPY | 没测试已实现：仅原生Hcomm URMA Dispatch EP64实验；不同于timer | 不支持 | **已测试：六模式，每模式16份NPY/JSON，无丢失** | 见关联op-mode；本项不单独计算百分比 |
| TileXR六模式设备phase trace / `--dispatch-phase-trace` | 不支持 | 不支持 | **已测试：六模式原始launcher端到端，默认关闭/显式开启** | 见关联op-mode；本项不单独计算百分比 |
| 常规msprof kernel CSV采样 | 已测试：原生路径 | 不支持：adapter功能测试不采集 | 不支持：当前不采集 | 不适用 |
| 每step stream-event计时 | 已测试：原生DeepEP分步 | 不支持 | **已测试：五种裁剪模式，准备与JIT在event外**；仅功能轮次 | 见关联op-mode；本项不单独计算百分比 |
| 30轮逐rank极差、最慢rank、P50/P95/P99 | 已测试：原生PMU/分步汇总 | 不支持 | **已测试：六模式三开的10+30配对及独立重算；full另有四种timer/clock组合** | 见关联op-mode；本项不单独计算百分比 |
| 独立每peer带宽、并发链路测量 | 不支持 | 不支持 | 不支持 | 不适用 |

## 配置范围、正确性和生命周期

| 能力/参数 | 原生旧入口 | PR2 TileXR MTE | PR3 TileXR URMA | 相对原生旧入口性能 |
| --- | --- | --- | --- | --- |
| EP16双机各8卡 | 已测试 | 已测试 | **已测试：full** | 见关联op-mode；本项不单独计算百分比 |
| EP8/32/64 | 已测试：相应原生路径，非任意组合 | 没测试已实现：需构建匹配的离线variant，现有记录仅EP16 | 不支持：Dispatch实验明确限制双机EP16 | 不适用 |
| BS32 | 已测试 | 已测试 | **已测试：full** | 见关联op-mode；本项不单独计算百分比 |
| BS64/128/256/512/1024 | 已测试：对应原生报告 | 已测试：六档full | **已测试：URMA full，9f3ab4a，16rank×3轮/档**；*裁剪模式没测试已实现，须满足ring容量* | 见关联op-mode；本项不单独计算百分比 |
| H5120/I2304、E384/topk6/shared1 | 已测试 | 已测试 | **已测试：full** | 见关联op-mode；本项不单独计算百分比 |
| 其他H/I/E/topk/shared模型参数 | 没测试已实现：具体历史边界见原生报告 | 已测试：小形状解析用例；任意新variant须重建 | *没测试已实现：worker参数及约束，不代表任意形状均可用* | 见关联op-mode；本项不单独计算百分比 |
| `--routing balanced` | 已测试 | 已测试 | **已测试：full** | 见关联op-mode；本项不单独计算百分比 |
| `--routing uniform/skew` | 没测试已实现：具体历史记录未逐组合确认 | 没测试已实现 | **已测试：full BS32、9f3ab4a，16rank×3轮**；*裁剪模式没测试已实现* | 见关联op-mode；本项不单独计算百分比 |
| `--LL 1` | 已测试 | 已测试 | **已测试：full** | 见关联op-mode；本项不单独计算百分比 |
| `--LL 0` / low-latency auto | 已测试：部分原生边界 | 已测试：LL0解析用例；auto不支持 | 不支持：要求显式LL1 | 不适用 |
| BF16输出 | 已测试 | 已测试 | **已测试：full** | 见关联op-mode；本项不单独计算百分比 |
| FP32输出 / RMSNorm | 已测试：原生部分LL0边界 | 不支持 | 不支持 | 不适用 |
| 空rank / tokens=0 | 已测试：原生worker边界 | 已测试：解析用例；launcher不接受0 | *没测试已实现：worker可传0*；launcher不接受0 | 见关联op-mode；本项不单独计算百分比 |
| 输出有限值、0/1/0重复一致性、expert counts | 已测试 | 已测试 | **已测试：full** | 见关联op-mode；本项不单独计算百分比 |
| 同输入MTE Combine逐元素精确对拍 | 已测试：原生对照的对应路径 | 不支持：当前adapter仅重复一致性/解析参考 | **已测试：full，16rank×3轮** | 见关联op-mode；本项不单独计算百分比 |
| 独立数学参考 | 已测试：相应原生baseline配置；不覆盖任意形状 | 已测试：小形状解析用例，非生产shared配置 | 不支持：当前full参考只隔离Combine，不验证Dispatch数学独立性 | 不适用 |
| 裁剪模式有效行/元数据/scale对拍 | 不支持：原生分步为不同DeepEP协议 | 不支持 | **已测试：五种裁剪，按源rank/route排序，目标区清毒**；no-combine核对真实送达值及最终输出 | 见关联op-mode；本项不单独计算百分比 |
| URMA发送行数对路由精确核对 | 已测试：原生对应记录 | 不支持 | **已测试：full、combine、no-dispatch、dispatch-combine**；BS32每rank跨机96行 | 见关联op-mode；本项不单独计算百分比 |
| ring容量溢出拒绝与区间外恢复 | 已测试：原生no-dispatch | 不支持 | *没测试已实现：五裁剪模式集体拒绝，不读覆盖数据* | 见关联op-mode；本项不单独计算百分比 |
| 同步、销毁、无本轮PID、前后设备idle | 已测试：对应原生记录 | 已测试 | **已测试：六模式，各次后查16卡idle，本轮lease退出**；后续其他任务占用不算本轮残留 | 见关联op-mode；本项不单独计算百分比 |

## 入口和产物

| 能力/参数 | 原生旧入口 | PR2 TileXR MTE | PR3 TileXR URMA | 相对原生旧入口性能 |
| --- | --- | --- | --- | --- |
| `tests/test_mega_moe.py`直接worker | 已测试 | 已测试 | **已测试：六模式，BS32、16p** | 见关联op-mode；本项不单独计算百分比 |
| `scripts/launch_megamoe_ep64.sh`统一多机入口 | 已测试：对应原生部署 | 已测试：16p六档 | **已测试：5e18c35六模式auto＋phase trace**；full/no-combine另测显式urma-v0 | 见关联op-mode；本项不单独计算百分比 |
| `pull_and_run_megamoe_ep64.sh`先git pull再launch | 已测试：历史入口 | 没测试已实现 | *没测试已实现*；固定候选复现应使用不pull的launch入口 | 见关联op-mode；本项不单独计算百分比 |
| `--hosts/--num-processes/--port/--timeout` | 已测试 | 已测试 | **已测试：原始launcher六模式，EP16双机各8卡** | 见关联op-mode；本项不单独计算百分比 |
| `--repo/--env-file/--python`与固定commit打包分发 | 已测试 | 已测试 | **已测试：原始launcher六模式，固定候选打包及两机导入** | 见关联op-mode；本项不单独计算百分比 |
| `--tilexr-source/--tilexr-install/--tilexr-domain` | 不支持 | 已测试 | **已测试：六模式** | 见关联op-mode；本项不单独计算百分比 |
| `--tilexr-rounds`默认3 | 不支持 | 已测试：3轮 | **已测试：full 3轮**；*其他轮数没测试已实现* | 见关联op-mode；本项不单独计算百分比 |
| `--samples-dir`逐rank JSON | 已测试 | 已测试 | **已测试：六模式，裁剪模式每rank三份sample** | 见关联op-mode；本项不单独计算百分比 |
| 六模式stage记录与缺rank/错stage拒绝 | 不支持 | 不支持 | **已测试：NPU六模式正向汇总**；缺rank/错stage拒绝仅CPU已测试，未做NPU故障注入 | 见关联op-mode；本项不单独计算百分比 |
| `/opt/deepgemm-ep64`受限wrapper/容器执行 | 已测试：历史原生部署 | 不支持：走普通SSH入口 | 不支持：TileXR入口绕开该wrapper | 不适用 |
| 公共Python `SymmBuffer`高层API直接选新TileXR模式 | 不支持 | 不支持：独立TileXR adapter | 不支持：本轮通过专用worker及私有_C桥接 | 不适用 |
| `--skip-baseline` / DeepEP参考开关 | 已测试：原生路径 | 不支持：不调用DeepEP baseline | 不支持：不调用DeepEP baseline，full的MTE对拍仍执行 | 不适用 |
| `--skip-correctness/--num-correctness-tests` | 已测试：原生语义；no-dispatch仍强制至少3轮 | 不支持：不控制TileXR轮数，用tilexr-rounds且强制校验 | 不支持：不控制TileXR轮数，用tilexr-rounds且强制校验 | 不适用 |

## 证据与当前进度

- **22/23六模式三开及正式采样全部通过**：固定候选`0e590ce`，`cap16-*-all-20261208-*`六组。每组16rank×3轮正确性、10预热＋30正式，timer1/clock1/phase1、lead1000000us；full使用every，五裁剪使用at-first。每组54条共同参考时间记录一致，16份原生timer CSV及16份完整phase NPY；全部统计独立重算与launcher输出一致，full/no-dispatch还核对了30轮Combine包络。六组均退出0、无强杀、前后16卡idle。历史默认提前量deadline失败保留，不宣称已定位或修复。

- **22/23 full完整计时组合通过**：候选`0e590ce`，`cap16-full-all-20261208-102605`，BS32、timer1/clock1/phase1、align every、lead1000000us、measure-timer及measure-combine。16rank正确性通过、16份v4 timer CSV、16份完整phase NPY；54次共同参考记录一致，10预热＋30正式共480个stream-event样本及Combine包络独立重算与launcher汇总一致；前后16卡idle、无强杀。该提前量结果不替代默认提前量的验证。
- **22/23四种裁剪基础功能通过**：`modes16-bind-20261208-094056`，候选df91146，dispatch/combine/no-combine/no-dispatch各16rank×3轮、timer0/clock0，逐组退出0且后查16卡idle。dispatch-combine随后遇到启动控制连接问题，并按用户要求跳过；本机对这一次不计通过，保留历史a5-8通过记录。
- [22/23最新能力验证归档](megamoe/results/tilexr-a531-capabilities-validation.json)保存六组固定候选、入口、产物、独立校验及前后检查。PR1/PR3性能复测将在该矩阵同步后开始；当前没有迁移性能接近或额外开销的结论。

- **a5-31-22/23新环境full通过**：`df91146`、`full16-bind-20261208-031913`，TileXR URMA Dispatch＋URMA v0 Combine，16rank×3轮、BS32、timer0/clock0、无phase trace/正式采样；launcher与两节点退出0、精确MTE对拍/计数/发送行数通过、前后16卡idle、无本轮残留、两机锁已释放。[使用README](pr3/README.md)和[实测归档](megamoe/results/tilexr-a531-full16-validation.json)包含共享工具链、Gloo接口、各主机RootInfo和失败历史。本机对其余模式及计时开关组合未测试。

- 原生历史范围：[使用与数据](megamoe/README.md)、[64p端口报告](megamoe/urma-ports-64p.md)。
- PR2 MTE路径：[16p解析及六档验证](megamoe-tilexr.md)。
- PR3 URMA full：候选 `0076e67`；运行 `dispatch16-20261207-145357`，16rank×3轮，两节点exit0，MTE Combine精确对拍、每rank96行、前后16卡idle。仅BS32功能结论，无本轮性能数值。
- 五裁剪模式首轮并行实测：固定候选 `2208004`，运行 `mode-matrix-20261207-161514`。24/27测dispatch与no-combine，21/22测combine与no-dispatch，23/28测dispatch-combine；各模式16rank×3轮。dispatch、combine、no-dispatch、dispatch-combine两端exit0、48份sample/模式；no-combine两端exit1，routed_output精确对拍约25%不一致。所有组后查idle。
- phase trace候选 `3ef3b5b`：六个trace kernel编译通过；`mode-matrix-20261207-162942`与`mode-matrix-20261207-163302`的full、dispatch、combine、no-dispatch、dispatch-combine各16rank×3轮及额外trace通过，合计80份原始NPY与JSON、无丢失记录、后查idle。no-combine完整入口另由下述5e18c35通过。该历史候选不支持原生GM timer和clock，后续已另行接通；phase trace不代替timer。
- 配置扩展候选 `9f3ab4a`：`mode-matrix-20261207-163720`，23/28双机full的balanced BS64/128/256/512/1024、uniform/skew BS32均两端exit0、每档16rank×3轮，精确MTE对照、计数及发送行数通过，各次后查idle。没有裁剪模式大BS或正式性能结论。
- `no-combine`诊断：旧参考full末态routed/shared源区快照与真实消费值不一致，原因未确定；`3f9d5f8`改用full实际逐route送达值及最终输出零容差核对，worker16rank×3轮与trace通过，但控制器汇总因错误导入运行环境失败。`5e18c35`已修正纯策略导入并完成以下完整入口回归；失败记录保留，不将源快照差异描述为已归因。
- 原始launcher复测：`5e18c35`、`mode-matrix-20261207-165141/24-27`，显式urma-v0的no-combine/full均exit0，rank结果16/16、每rank3轮、trace16/16且complete、实际backend为tilexr-urma-v0、前后16卡idle。另一组23/28启动前发现占用，未启动新rank，不算该组通过。
- auto六模式：`5e18c35`、`mode-matrix-20261207-165553/24-27`，全部通过原始launcher、16rank×3轮及额外trace；每模式汇总均为 `combine_policy=auto`、`combine_backends=[mte]`，前后16卡idle、无超时强杀。测试结束后本轮lease退出；随后发现其他PR16任务接续占用，未干预。
- [紧凑验证结果](megamoe/results/tilexr-op-modes-16p-validation.json)：包含上述16组成功运行、320份rank/config记录及208份完整trace对应的固定候选、入口和远端路径，不包含正式性能数值。最新相关CPU检查20项通过，独立审阅通过。
- 新计时适配：`8823e63`、`timing-matrix-20261207-174528`，24/27 full timer1/clock0/phase0与21/22 full timer0/clock1/phase1均原始launcher exit0、16rank×3轮及额外捕获通过，前后16卡idle。timer导出16份CSV/JSON；phase导出16份NPY/JSON并有rank0映射。Host扩展和六模式timer-only/timer＋phase共12份设备产物编译通过。
- 正式计时候选 `3c103a0`：`timing-matrix-20261207-175132/21-22/full-c1t0`的10预热＋30正式、480样本、放行及配对汇总通过，前后16卡idle；24/27 full-c0t0主体通过，但后查发现其他64p任务占用，整项收尾不通过，不用作性能结论。
- 同候选full timer1/clock1/phase1/every/measure-combine曾失败：Gloo报`8 vs 0` collective size mismatch，其他rank的TileXR socket随之断开；设备后查idle，原因未定位，不能归因为资源冲突。真实ClockAlign CPU gather的16rank/54次相同collective序列检查通过（不使用NPU）。后续`5572aee`的`timing-matrix-20261207-182036/21-22/all-diagnostic`及无诊断hook的`timing-matrix-20261207-182447/21-22/full-all`均通过；历史错误仍未归因，不宣称已修复。
- `5572aee`、`timing-matrix-20261207-182447`：24/27的full-c0t0、full-c0t1和21/22的full-c1t0、full-all均exit0、每组16rank×30正式轮（480样本）、前后idle；timer1两组包含原生Combine包络。其后dispatch-all与full-auto在启动worker前因远端stage目录同分钟重名失败，未作为算子失败；`2d4de92`增加TileXR运行UUID并以双控制器CPU回归覆盖该碰撞。后续补测结果见下。
- `2d4de92`、`timing-matrix-20261207-183700`：dispatch三开在捕获阶段报rank6错过clock deadline，退出1且后查idle，未进入30轮通过统计；JIT已在clock callback之前，尚无证据将此次deadline归因于编译或占用。full-auto（MTE、lead300000）主体和16rank汇总退出0，但后查两机busy、归属未确认，整项不计通过。其余四裁剪模式未启动新计时实测。
- 按用户要求暂停后续NPU测试，先交付代码与CPU检查；实际使用的21/22/24/27已只读确认没有本轮worker或lease进程。最新37项CPU检查通过；[计时验证归档](megamoe/results/tilexr-timing-validation.json)含6组完整成功记录、其中4组正式采样共1920个rank样本，以及失败/不完整运行边界。正式分布由逐rank数据独立重算并与launcher汇总逐项一致；本轮不是性能收益对比。已归档运行目录约1.17GiB，共享盘剩余约283.7TiB（回收时快照）。
