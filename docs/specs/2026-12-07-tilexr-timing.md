# TileXR七模式计时支持

按能力矩阵中的适配方案扩展PR3；保留原CLI、Combine auto策略及原生后端行为，功能默认关闭。

- 七模式：full、dispatch、combine、no-combine、no-dispatch、dispatch-combine、no-dispatch-combine。最后一种仅运行GMM，参考输入在区间外准备，被测阶段不发送通信payload。
- Clock：TileXR注册区尾部独立mailbox，借用peer映射；所有者提供同域Host all-gather回调，复用bootstrap交换1/2/2个int64标量。统一七模式入口中TileXR不创建Torch process group，计数及验证barrier也复用同域Host通信；原生验证使用已有HCCL。借用mailbox时须显式提供Host回调，原实验性默认Store交换已移除。沿用四时间戳拟合和设备sleep-until-tick。七模式各是单次融合launch，仅支持at-first；不提供kernel内部阶段屏障。every暂不支持，不启用、不测试，等待用户明确开放。
- GM timer：设备直接写原生v4 GM缓冲区，沿用分配、容量/版本校验、CSV和Perfetto JSON，不从phase trace文件转换timer。URMA的phase编译开关及设备缓冲区与GM timer独立，可以同时开启。支持kernel/metadata、GMM issue/wait和weight prologue、Dispatch receive issue/wait/sync、SwiGLU、Combine issue、归约和输出收尾。迁移kernel尚未移植的poll细分槽保持为空，不虚构事件；wait覆盖范围及边界依实现，不宣称旧kernel逐事件时长等价。
- Phase trace：URMA保留设备细分事件，标记`urma_device_phase`；MTE从原生v4 GM timer的真实事件和cycle生成96lane投影，标记`native_gm_timer_projection`，使用1000起的独立ID及名称字典。投影按真实记录数分配，原timer溢出则拒绝，不截断后声称完整。两者不是同粒度测量。timer1时与正常trace共享一次捕获；MTE timer0时单独分配临时timer，仅独立phase launch启用，正式采样仍传空timer。
- `--timer-warmups`：独立timer trace前的预热次数，默认10、随后导出第11次，可显式改为非负整数；普通launcher透传到worker，受限快照只接受默认值。不改变正式性能采样的轮数。
- 正式计时：沿用`--measure-timer`，七模式10预热+30正式，明确标记`npu_stream_event`，不冒充task PMU。准备full、恢复/清毒、JIT预热、clock校准和放行等待在event之外；逐轮配对统计rank极差与最慢rank分布。
- Combine包络：`--measure-combine`仅full/no-dispatch，要求timer开启，复用原生GM timer包络；不解释为纯传输时间。
- 裁剪重放：无Combine的模式在本轮kernel及结果检查完成后、计时区间外汇合，随后才能准备下一轮full或更新源输入。关闭Combine也关闭了原全peer退休等待，不能仅凭本卡stream完成便复用对端仍可能读取的源payload与fast metadata；clock0同样需要该边界。
- no-combine/仅GMM的参考：full仅保留本rank真实逐route delivery及最终输出。选中event结束后，首次区间外恢复combine-only控制，清NaN于route接收区、保留本次shared产出，以MTE Combine交付当前GMM结果。逐route和最终输出零容差通过后才缓存canonical routed/shared参考；冻结窗口后续每轮继续清毒、精确比较，变种子调用分别准备。验证用Combine不计入选中模式的event，也不覆盖其timer/phase缓冲。

验收先覆盖full的timer/clock开关组合与phase独立/共同开启，再覆盖其他六模式的timer+clock+phase及正式采样；MTE域、URMA Dispatch＋MTE Combine、URMA Dispatch＋URMA Combine分别记录。固定候选、实时空闲准入、持标准锁、有界超时、正常收尾；没测试的组合明确标注。ISSUE/轮询包络不代表硬件完成时间，公共收尾及GMM2/FIX等待不属于Combine传输。原DeepEP通信API没有融合GM timer，不能借新增裁剪的通过声称旧API具备该能力。`--profile-timer`/msprof采样仍未接入TileXR，入口继续拒绝。

Host控制要求各rank保持相同调用顺序和宽度。现SDK协议没有调用标签或长度协商，某rank局部异常后不能保证与其他rank正在进行的Host gather安全重同步；180000ms是socket收发超时，而非整个collective的统一截止时间。有界运行器仍须保存首错、限制清理时间并如实记录SDK清理未确认。
