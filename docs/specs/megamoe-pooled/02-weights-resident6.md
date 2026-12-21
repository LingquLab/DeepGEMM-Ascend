# W resident6：6+6常驻、各AIV独立推进

本设计依据用户2026-12-19本轮明确批准的6+6优化目标。在权重模块分支实现，公共分支已检查至91d969b，现行公共v2仍是3+3。本入口不替代v2 `run_weights_pool`，也不修改其消费者。

## 调用与兼容边界

头文件 `weights/resident6.hpp` 定义 `Resident6Config`，magic=0x57523631（WR61）、version=1。独立设备入口 `run_resident6<Trace,ChunkK32>` 接收GM配置指针和池内local_id、审计用执行组编号。生产方仅需配置映射，不依赖固定某AIC绑定某AIV。

每层最多6个专家，每个专家固定占一个槽：slot=e。W1槽大小为2IH字节，W2槽大小IH字节，整块输出内存先排6个W1、再排6个W2。H5120/I2304时为135MiB+67.5MiB=202.5MiB；源FP4为101.25MiB；完整6专家总载荷303.75MiB。物理NZ布局与现有FP4字节转换保持相同，WSF仍由G读取，W不产生scale。

`Resident6Config::aiv_local_id[64]` 将参与AIV映射到连续池内序号，未分配者为kNone；本目标限制每个AIC执行组只选sub0，支持4/8/16/32 AIV。标准v2的3+3 `weight_slot(e)=e%3`、代次`1+e/3`以及Ready/Free[3]不适用于本入口。G若接入，需要显式选用resident6布局，不可把本配置传给标准v2入口。

## 独立推进与Ready

启动前，Host固定expert数量、active_experts位图和任务顺序，task=2e+layer。位图是全池一致的已确定决定；动态D就绪值不在各worker中独立采样。未知路由可以全部展开，已知空专家位图允许跳过载荷。

每个AIV复用K32连续行分片与K160双缓冲：完成本任务全部列块后排空MTE3并建立DDR可见性，然后对该任务独立128B `complete[task]`执行一次原子到达，立即进入后续任务。不会等待其他AIV或下一条协调命令。禁止使用跨任务单个累计计数器推断某任务完成。

W0同样参与展开与原子到达，并在自己的任务边界非阻塞检查最早未发布任务。只有 `complete[task]==workers`、且无Abort时才以统一设备原语发布 `ready[task]=epoch`。Ready按任务序号递增，可批量回收多个已完成任务。W0末尾才等待尚未完成的任务；全部Ready发布、数据可见后发布 `w_end=epoch`。

W1/W2的Ready分成12个128B信号槽。不同AIV允许同时执行不同任务，WReady仍必须等待该任务全部贡献者完成，不能将取消任务间屏障解释为提前发布数据就绪。输出槽在本次调用内不复用，因此G可任意延迟消费；本版本没有调用中Free回收/环绕。下一epoch必须在旧kernel及消费者真正退出后，由Host清零全部控制区；不能并发复用输出。

## 失败和停止

独立控制区提供abort_request、每worker错误槽、W0首错和WEnd。停止在任务边界及每N512列块检查，命中后排空已有工作，不伪造剩余Ready或WEnd。预发Abort及等待完成超时进入停止路径。W0是Ready、WEnd、first_error单发布者。此私有stop域须在G/D/S/C真实集成时接入公共Abort传播，不宣称已有五池故障联动。

## 测试与计时

独立设备二进制分为未插桩perf与边界trace；共用任务、数据、同步代码。模块timer只记录worker开始及完成，跨worker取min(begin)到max(end)，包括Ready/End收尾，排除Host启动、准备、回读与trace批量导出。Trace只记录W1/W2任务边界，任务内部不打点，结束后批量写出；它不作为未插桩性能验收。

功能测试逐字节验证12个常驻权重槽，包含完整6专家、空位图、L1/L0、预发Abort、多epoch、延迟最后worker。独立AIC只在功能轮次观察Ready后读每worker末条带的载荷样本；这不是GMM矩阵计算或整算子联调。

性能矩阵和实测结果写入results文档；不把理论带宽或单个最快样本写作验收均值。
