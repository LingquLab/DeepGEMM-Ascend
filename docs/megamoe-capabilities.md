# PR3 能力矩阵

状态口径：**已测试**表示有匹配路径的NPU实测证据；**没测试已实现**表示代码及接口已接入，但没有匹配的实机通过记录；**不支持**表示未接入或入口明确拒绝。CPU测试、离线编译及其他后端的成功不等于本路径已测试。原生列的已测试包含继承的历史实测，不能作为PR3最新提交的全量硬件回归。

本表比较三条不同路径：原生HCCL/DeepEP入口；PR2 TileXR普通MTE离线adapter；PR3显式 `--comm-backend tilexr --dispatch-urma-write`。PR3的纯通信阶段仍复用迁移的URMA Dispatch和PR2 URMA v0 Combine调度，未替换为DeepEP。

## 算子模式与通信

| 能力/参数 | 原生旧入口 | PR2 TileXR MTE | PR3 TileXR URMA |
| --- | --- | --- | --- |
| `full` | 已测试：历史16p/32p/64p，见原生报告 | 已测试：16p六档 | 已测试：16p BS32×3轮，候选0076e67 |
| `dispatch` | 已测试：DeepEP API，非PR3 Dispatch | 不支持 | 已测试：16p BS32，候选2208004 |
| `combine` | 已测试：DeepEP API | 不支持 | 已测试：16p BS32，PR2 URMA v0调度＋TileXR队列 |
| `no-combine` | 不支持 | 不支持 | 已测试，未通过：输出精确对拍约25%不一致，待定位 |
| `no-dispatch` | 已测试：16p，MTE/URMA v0 | 不支持 | 已测试：16p BS32，准备数据恢复后GMM＋Combine |
| `dispatch-combine` | 已测试：DeepEP两API | 不支持 | 已测试：16p BS32，跳过GMM，区间外模拟专家输出 |
| `baseline`非融合八步 | 已测试：历史运行；输出标NOT_CHECKED | 不支持 | 不支持 |
| URMA WRITE Dispatch | 没测试已实现：迁移的原生Hcomm EP64 worker实验路径 | 不支持 | 已测试：16p BS32 full |
| MTE Combine对照 | 已测试 | 已测试 | 已测试：full同输入精确对拍 |
| URMA v0 Combine | 已测试：原生16p/64p等历史记录 | 不支持 | 已测试：16p BS32 full |
| `--combine-policy auto` | 已测试：原生形状策略 | 已测试：MTE | 没测试已实现：Dispatch实验固定选URMA v0，非原生V5策略 |
| `--combine-policy mte` | 已测试 | 已测试 | 已测试：旧PR3 full BS32对照路径 |
| `--combine-policy urma-v0` | 已测试 | 不支持 | 已测试：full及四种裁剪模式；no-combine未通过 |
| `--urma-ports 6/6+2` | 已测试：原生16p/64p端点对比 | 不支持 | 不支持；仅接受auto |
| POD Union/URMA V5 | 没测试已实现：原生full特定形状；no-dispatch不支持 | 不支持 | 不支持 |
| TileXR owns通信域、peer-memory、注册和SQ/CQ | 不支持：由原生HCCL/Hcomm持有 | 已测试：memory domain，无UDMA队列 | 已测试：full，shared-QP域 |
| Gloo只做控制/计数、不传算子payload | 不支持：不是原生数据通路约定 | 已测试 | 已测试：full |

## timer、clock、phase trace与计时

| 能力/参数 | 原生旧入口 | PR2 TileXR MTE | PR3 TileXR URMA |
| --- | --- | --- | --- |
| `--timer 0`关闭原生打点 | 已测试；普通full仍可做PMU采样 | 已测试：仅功能测试 | 已测试：full；不等于30轮PMU采样 |
| `--timer 1` / worker `--timer-dir` | 已测试：原生timer v4接口；部分归档为旧v3数据 | 不支持 | 不支持 |
| `--timer-warmups`及第11次trace导出 | 已测试：原生默认10次准备 | 不支持 | 不支持 |
| worker `--profile-timer`每个profiling sample打点 | 没测试已实现：原生普通kernel | 不支持 | 不支持 |
| `--measure-timer` 10预热＋30轮task PMU | 已测试：原生full/no-dispatch | 不支持 | 不支持 |
| `--measure-combine`原生combine包络 | 已测试：需timer1＋measure-timer | 不支持 | 不支持 |
| 原生v4 timer CSV/JSON | 已测试：原生路径；旧归档版本另标 | 不支持 | 不支持 |
| 原生逐事件GM timer | 已测试：沿用原生GM timer | 不支持 | 不支持 |
| Recorder新打点 | 不支持：本PR不引入Recorder | 不支持 | 不支持 |
| `--clock-align 0`关闭对齐 | 已测试 | 已测试 | 已测试：full |
| `--clock-align 1`校准＋sleep-until-tick | 已测试：原生16p/32p/64p历史记录 | 不支持 | 不支持 |
| `--align-mode at-first/every` | 已测试：融合launch前；不是kernel内部阶段屏障 | 不支持 | 不支持 |
| `--align-mode dispatch/combine/dispatch-combine` | 已测试：DeepEP分步API边界 | 不支持 | 不支持 |
| `--clock-align-lead-us`非默认值 | 没测试已实现：默认200000us已有测试 | 不支持 | 不支持 |
| 共同rank0时间坐标、offset/release校验 | 已测试：原生clock路径 | 不支持 | 不支持 |
| worker `--dispatch-phase-dir`原始阶段NPY | 没测试已实现：仅原生Hcomm URMA Dispatch EP64实验；不同于timer | 不支持 | 没测试已实现：原始NPY及阶段JSON，候选3ef3b5b |
| TileXR六模式设备phase trace / `--dispatch-phase-trace` | 不支持 | 不支持 | 没测试已实现：默认关闭，独立采集、阶段排除及溢出校验 |
| 常规msprof kernel CSV采样 | 已测试：原生路径 | 不支持：adapter功能测试不采集 | 不支持：当前不采集 |
| 每step stream-event计时 | 已测试：原生DeepEP分步 | 不支持 | 已测试：四种裁剪模式，准备与JIT在event外；no-combine未通过 |
| 30轮逐rank极差、最慢rank、P50/P95/P99 | 已测试：原生PMU/分步汇总 | 不支持 | 不支持：当前仅功能轮次/event原始值，无正式分布 |
| 独立每peer带宽、并发链路测量 | 不支持 | 不支持 | 不支持 |

## 配置范围、正确性和生命周期

| 能力/参数 | 原生旧入口 | PR2 TileXR MTE | PR3 TileXR URMA |
| --- | --- | --- | --- |
| EP16双机各8卡 | 已测试 | 已测试 | 已测试：full |
| EP8/32/64 | 已测试：相应原生路径，非任意组合 | 没测试已实现：需构建匹配的离线variant，现有记录仅EP16 | 不支持：Dispatch实验明确限制双机EP16 |
| BS32 | 已测试 | 已测试 | 已测试：full |
| BS64/128/256/512/1024 | 已测试：对应原生报告 | 已测试：六档full | 没测试已实现：有参数/布局；裁剪须满足ring容量 |
| H5120/I2304、E384/topk6/shared1 | 已测试 | 已测试 | 已测试：full |
| 其他H/I/E/topk/shared模型参数 | 没测试已实现：具体历史边界见原生报告 | 已测试：小形状解析用例；任意新variant须重建 | 没测试已实现：worker参数及约束，不代表任意形状均可用 |
| `--routing balanced` | 已测试 | 已测试 | 已测试：full |
| `--routing uniform/skew` | 没测试已实现：具体历史记录未逐组合确认 | 没测试已实现 | 没测试已实现；裁剪数据超ring集体拒绝 |
| `--LL 1` | 已测试 | 已测试 | 已测试：full |
| `--LL 0` / low-latency auto | 已测试：部分原生边界 | 已测试：LL0解析用例；auto不支持 | 不支持：要求显式LL1 |
| BF16输出 | 已测试 | 已测试 | 已测试：full |
| FP32输出 / RMSNorm | 已测试：原生部分LL0边界 | 不支持 | 不支持 |
| 空rank / tokens=0 | 已测试：原生worker边界 | 已测试：解析用例；launcher不接受0 | 没测试已实现：worker可传0；launcher不接受0 |
| 输出有限值、0/1/0重复一致性、expert counts | 已测试 | 已测试 | 已测试：full |
| 同输入MTE Combine逐元素精确对拍 | 已测试：原生对照的对应路径 | 不支持：当前adapter仅重复一致性/解析参考 | 已测试：full，16rank×3轮 |
| 独立数学参考 | 已测试：相应原生baseline配置；不覆盖任意形状 | 已测试：小形状解析用例，非生产shared配置 | 不支持：当前full参考只隔离Combine，不验证Dispatch数学独立性 |
| 裁剪模式有效行/元数据/scale对拍 | 不支持：原生分步为不同DeepEP协议 | 不支持 | 没测试已实现：按源rank/route排序、目标区清毒防旧数据误通过 |
| URMA发送行数对路由精确核对 | 已测试：原生对应记录 | 不支持 | 已测试：full，每rank跨机96行；新模式没测试已实现 |
| ring容量溢出拒绝与区间外恢复 | 已测试：原生no-dispatch | 不支持 | 没测试已实现：五裁剪模式集体拒绝，不读覆盖数据 |
| 同步、销毁、无本轮PID、前后设备idle | 已测试：对应原生记录 | 已测试 | 已测试：full；新模式没测试已实现 |

## 入口和产物

| 能力/参数 | 原生旧入口 | PR2 TileXR MTE | PR3 TileXR URMA |
| --- | --- | --- | --- |
| `tests/test_mega_moe.py`直接worker | 已测试 | 已测试 | 已测试：full；五裁剪模式没测试已实现 |
| `scripts/launch_megamoe_ep64.sh`统一多机入口 | 已测试：对应原生部署 | 已测试：16p六档 | 没测试已实现：新Dispatch开关、六模式透传与汇总尚未端到端上机 |
| `pull_and_run_megamoe_ep64.sh`先git pull再launch | 已测试：历史入口 | 没测试已实现 | 没测试已实现；固定候选复现应使用不pull的launch入口 |
| `--hosts/--num-processes/--port/--timeout` | 已测试 | 已测试 | 没测试已实现：统一launcher；独立编排full已测试 |
| `--repo/--env-file/--python`与固定commit打包分发 | 已测试 | 已测试 | 没测试已实现：新launcher组合；本轮外部构建/分发已测试 |
| `--tilexr-source/--tilexr-install/--tilexr-domain` | 不支持 | 已测试 | 已测试：full；新模式没测试已实现 |
| `--tilexr-rounds`默认3 | 不支持 | 已测试：3轮 | 已测试：full 3轮；其他轮数没测试已实现 |
| `--samples-dir`逐rank JSON | 已测试 | 已测试 | 已测试：full；裁剪sample JSON没测试已实现 |
| 六模式stage记录与缺rank/错stage拒绝 | 不支持 | 不支持 | 没测试已实现：已做CPU拒绝回归，不当作NPU通过 |
| `/opt/deepgemm-ep64`受限wrapper/容器执行 | 已测试：历史原生部署 | 不支持：走普通SSH入口 | 不支持：TileXR入口绕开该wrapper |
| 公共Python `SymmBuffer`高层API直接选新TileXR模式 | 不支持 | 不支持：独立TileXR adapter | 不支持：本轮通过专用worker及私有_C桥接 |
| `--skip-baseline` / DeepEP参考开关 | 已测试：原生路径 | 不支持：不调用DeepEP baseline | 不支持：不调用DeepEP baseline，full的MTE对拍仍执行 |
| `--skip-correctness/--num-correctness-tests` | 已测试：原生语义；no-dispatch仍强制至少3轮 | 不支持：不控制TileXR轮数，用tilexr-rounds且强制校验 | 不支持：不控制TileXR轮数，用tilexr-rounds且强制校验 |

## 证据与当前进度

- 原生历史范围：[使用与数据](megamoe/README.md)、[64p端口报告](megamoe/urma-ports-64p.md)。
- PR2 MTE路径：[16p解析及六档验证](megamoe-tilexr.md)。
- PR3 URMA full：候选 `0076e67`；运行 `dispatch16-20261207-145357`，16rank×3轮，两节点exit0，MTE Combine精确对拍、每rank96行、前后16卡idle。仅BS32功能结论，无本轮性能数值。
- 五裁剪模式首轮并行实测：固定候选 `2208004`，运行 `mode-matrix-20261207-161514`。24/27测dispatch与no-combine，21/22测combine与no-dispatch，23/28测dispatch-combine；各模式16rank×3轮。dispatch、combine、no-dispatch、dispatch-combine两端exit0、48份sample/模式；no-combine两端exit1，routed_output精确对拍约25%不一致。所有组后查idle。
- phase trace候选 `3ef3b5b` 已接入六模式，44项CPU通过；设备trace kernel编译与实测待完成。原生GM timer和clock仍不支持，phase trace不代替timer。
