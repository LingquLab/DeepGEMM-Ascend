# TileXR六模式计时支持

按能力矩阵中的适配方案扩展PR3；保留原CLI、Combine auto策略及原生后端行为，功能默认关闭。

- Clock：TileXR注册区尾部独立mailbox，借用peer映射；Gloo只交换CPU控制数据，沿用四时间戳拟合和设备sleep-until-tick。六模式各是单次融合launch，仅支持at-first/every；不提供kernel内部阶段屏障。
- GM timer：设备直接写原生v4 GM缓冲区，沿用分配、容量/版本校验、CSV和Perfetto JSON。与phase trace编译开关、缓冲区独立，可以同时开启；不从phase trace文件转换timer。支持kernel/metadata、GMM issue/wait和weight prologue、Dispatch receive issue/wait/sync、SwiGLU、Combine issue、归约和输出收尾。尚未移植的poll细分槽保持为空，不虚构事件；wait覆盖范围及边界依迁移kernel，不宣称旧kernel逐事件时长等价。
- Phase trace：保留已有额外独立采集；timer与phase同时开启时，第11次timer launch可同时捕获两种缓冲区。
- 正式计时：沿用`--measure-timer`，六模式10预热+30正式，明确标记`npu_stream_event`，不冒充task PMU。准备full、恢复/清毒、JIT预热、clock校准和放行等待在event之外；逐轮配对统计rank极差与最慢rank分布。
- Combine包络：`--measure-combine`仅full/no-dispatch，要求timer开启，复用原生GM timer包络；不解释为纯传输时间。

验收先覆盖full的timer/clock开关组合与phase独立/共同开启，再覆盖其他五模式的timer+clock+phase及正式采样。固定候选、实时空闲准入、持标准锁、有界超时、正常收尾；没测试的组合明确标注。`--profile-timer`/msprof采样仍未接入TileXR，入口继续拒绝。
