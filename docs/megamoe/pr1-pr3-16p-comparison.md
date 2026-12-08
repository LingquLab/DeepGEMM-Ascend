# PR1与PR3：22/23双机16p性能复测

状态：能力补测已完成，性能对比准备中，尚无性能接近或额外开销的实测结论。本文先固定测量口径；执行后以实际成功组、原始数据和统计结果更新。

## 六档差异百分比

口径为`（PR3每轮最慢rank耗时的P50／原生同口径P50－1）×100%`，正数表示PR3更慢，负数表示更快。clock固定开启，timer0/1分列；相同策略、路由、模型、计时边界和完整重复数据齐备后再填数。

| op-mode | Combine策略 | timer | BS32 | BS64 | BS128 | BS256 | BS512 | BS1024 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| full | auto | 0 | 待复测 | 待复测 | 待复测 | 待复测 | 待复测 | 待复测 |
| full | auto | 1 | 待复测 | 待复测 | 待复测 | 待复测 | 待复测 | 待复测 |
| full | urma-v0 | 0 | 待复测 | 待复测 | 待复测 | 待复测 | 待复测 | 待复测 |
| full | urma-v0 | 1 | 待复测 | 待复测 | 待复测 | 待复测 | 待复测 | 待复测 |
| no-dispatch | auto | 0 | 待复测 | 待复测 | 待复测 | 待复测 | 待复测 | 待复测 |
| no-dispatch | auto | 1 | 待复测 | 待复测 | 待复测 | 待复测 | 待复测 | 待复测 |
| no-dispatch | urma-v0 | 0 | 待复测 | 待复测 | 待复测 | 待复测 | 待复测 | 待复测 |
| no-dispatch | urma-v0 | 1 | 待复测 | 待复测 | 待复测 | 待复测 | 待复测 | 待复测 |
| no-combine | 各抽样配置 | 0/1 | 无PR1基线 | 无PR1基线 | 无PR1基线 | 无PR1基线 | 无PR1基线 | 无PR1基线 |

## 固定环境与代码

- 主机：a5-31-22（177.31.22.1）、a5-31-23（177.31.23.1），每机设备0–7，各8个rank，合计16个rank。
- PR1：`727d369c4f47727694b3af98afc8296c82044e9b`；PR3代码候选：`0e590ce8378f595ebca4d6fbe8146faddc5b5f03`。后续能力矩阵提交仅修改文档和结果，不修改上述算子代码。
- 环境沿用[双机README](../pr3/README.md)的共享Python、CANN与RootInfo；每组前获取约定资源锁，检查16卡空闲，结束后检查进程和占用。复用已有匹配HCCL资格记录。
- PR1源码及kernel保持原样。外部驱动调用已有`MegaMoECase.run_fused`；PR3调用已有TileXR worker，不为对比添加PR1的no-combine功能。
- 固定H5120/I2304、E384、topk6、shared1、LL1、BF16、activation clamp10，使用相同生成函数和种子。每档活动容量与BS一致；PR1可按原实现复用更大的底层分配，分配方式差异会单列。

## 计划中的样本

所有性能组clock保持开启、phase trace关闭，timer分别为0和1。主表保留`--combine-policy auto`的原策略，EP16两侧均选择MTE Combine；另外显式抽样URMA v0，不改变auto行为。

| 组别 | 参数组合 | 比较范围 |
| --- | --- | --- |
| full主表 | balanced，BS32/64/128/256/512/1024 | PR1与PR3，timer0/1 |
| no-dispatch | balanced六档；uniform的32/128/256；skew的32/64/128，共12例 | PR1与PR3，timer0/1 |
| 显式URMA v0补充 | full/no-dispatch，各balanced BS32/64/128/256/512/1024，共12例 | PR1与PR3，timer0/1，记录实际端点配置 |
| no-combine | balanced的32/64/128/256/512；uniform的32/64/128/256；skew的32/64/128，共12例 | 仅PR3，timer0/1；PR1缺少同模式基线 |

PR1/PR3按A→B→B→A交叉顺序执行，各侧计划两组。两次重复反转形状顺序、平衡timer的先后顺序；no-combine计划做两组PR3重复。正式组每档10轮预热、30轮记录；方法校验的短smoke不纳入性能统计。配置受ring容量等已声明约束时，保留失败/不支持记录，不将其改为成功样本。

## 统一测量与正确性

PR1现有正式入口采用task PMU，PR3采用stream event，这两个历史数字不能直接作为本轮比值。外部对比统一使用PR3现有stream-event采样函数，通过各自已有的`before_launch`回调，在JIT与clock校准/放行之后记录起始event，所选融合launch之后记录结束event。

准备full、工作区恢复、控制同步、权重转换、参考校验均在event之外。两侧显式传入相同用途的expert统计缓冲区。event包络反映所选launch的流上耗时，包含提交空隙和kernel尾部，不解释成纯通信传输耗时。

首先校验功能结果；full检查有限值、重复输入一致性、expert counts，URMA场景补MTE精确对拍。no-dispatch与准备full精确对拍，PR3 no-combine沿用真实送达数据及输出重建参考。每轮正式结果继续核对，正确性失败不产生有效性能结论。

计划采用相同的300000µs提前量，先校验方法及deadline；如需调整，两侧相应组保持同一参数重新验证。能力矩阵中的1000000µs通过记录仅证明其实际测试配置。

每轮先在16个rank中取最慢值，再汇总两组共60轮的min/max/极差/P50/P95/P99；另统计同轮rank极差。保留每组统计，检查两次比较方向和波动，不仅比较所有rank混合后的中位数。报告列出绝对差值、百分比及timer开销，不预设“接近”的百分比阈值。

## 解释结果所需的边界

原生融合路径使用HCCL/Hcomm的SymmBuffer，DeepEP EPBuffer属于额外非融合baseline，本轮不混入该baseline。PR3还迁移了URMA WRITE Dispatch及相应kernel调度，因此full差异反映已测试路径整体，不能只按通信库名称归因。no-dispatch用于进一步观察GMM＋Combine；no-combine仅报告PR3分项，不用full减去Combine拼接不存在的PR1基线。

记录两侧实际端点宽度、队列回收方式和分配差异；显式URMA路径若端点配置不同，解释时单列该因素。timer沿用v4布局，但PR3部分poll细分槽未移植，逐事件边界不宣称与旧kernel完全等价。

本模型input为5280B/token，路由元数据另72B/token；Combine为10240B/route。每rank有7个同机peer与8个跨机peer，共120个无序卡对/240个方向，其中跨机64对/128方向。balanced时每跨机peer返回`3×BS/8`行、每rank跨机合计`3×BS`行；其他路由按实际计数记录。每rank启动32个AIC及64个AIV，Combine最多32个发送角色，实际活跃数量按计数记录。各rank在同轮双向发起，瞬时链路并发及独立每peer带宽未采集；CCU payload、Loop/MS/bank不适用。

临时驱动、输入计划、日志、逐rank原始样本及最终汇总统一保存在`/mnt/weight/c00996840/ai/tmp/tilexr-pr3-a531-20261207/`下；最终报告补实际路径、文件哈希和空间占用。
