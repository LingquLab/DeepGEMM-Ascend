# PR5 的 TileXR V0 Combine 合包

本改动将 PR43 V0 的连续返回布局、四行 WRITE、稀疏 CQE 和到达驱动归约适配到 PR5。Dispatch 继续使用 URMA WRITE；TileXR 建链、QP 数量、FullMesh/shared-QP 路由和 `peer % 32` 发送 owner 保持原实现。没有添加 NOP 或额外控制 WRITE WQE。

## 数据与队列

- 每个 source 根据自身实际 BS 决定返回布局。BS128–512 使用 compact return row，其他 BS 使用原 route/token 槽位。TileXR 接收端按 source 顺序存放同一 expert 的输入，使对应 GMM 输出连续；同一 source、expert 和 M-block 内最多四行合成一次 WRITE。不同 source 的 BS 可以不同。
- 合包时，每核 BS≤256 每个 WQE 提交一次 doorbell，BS>256 每两个 WQE 提交；区间外使用原来的64/32个 WQE 阈值。共享 SQ 的 Dispatch 交接、不同物理 SQ 切换和等待计算块仍可能提前提交。
- 普通 payload WQE 的 completion flag 为0。发送核检查当前已完成 block 中自己的后续行，在 block 尾部、切换物理 SQ、本卡 MTE 边界或队列压力边界，给最后一条未发布的 payload WQE 设置 `ORDERED_COMPLETION`，即 SO 加 completion。普通 doorbell 可以不产生 CQE；后续真实 payload 的 checkpoint 确认此前 SQ 前缀。批次为空时不会添加任何 WQE。
- CQ 回收用 `entryIdx` 推进 SQ tail，允许一个 CQE 确认多个 WRITE。CQ 消费数量、SQ 位置和发送行数分别计算；Dispatch 与 Combine 继续共用全局队列游标。

## 到达与生命周期

返回区使用两个固定容量 bank，由当前调用 epoch 选择。source 在发布 route record 前初始化对应返回行的 sentinel；归约前等待所有本地 metadata 核完成，避免将旧 bank 数据当作本轮结果。归约按 source metadata 找到实际返回行，检查各512B段的末尾标记，再通过既有 UB 流水进行读取和求和；非512B整行使用32B段。

最终 CQ 状态保存在寄存器中的 `DrainState`，归约复用 UB 时继续轮询。每个发送 owner 完成后发布本轮 epoch；所有 owner 完成后通过现有 peer-memory 控制地址发布最终 prefix。接收端仍等待所有 peer 退休，AIC 清完分布式控制字并汇合后才发布 `retired.epoch`，供下一轮复用。

裁剪模式在 event 之外初始化下一 bank，并在补齐 Combine 时复制本次 GMM 的 shared 输出。验证仍只比较最终输出。

工作区大小和部分偏移已改变。目标环境需要重建 Host 扩展与 JIT kernel，并重新创建所有 rank 的 buffer/descriptor；沿用原有分配、注册和建链流程。

## 验证与限制

当前环境没有 PyTorch、CANN 编译器或 NPU 工具。`python setup.py build_ext` 在导入 `torch` 时失败，尚未进入 Host/device 编译。没有进行 EP16/64 数值或性能实测。

已通过的 CPU 检查：

- 61项既有 Python 回归（在临时 venv 补齐 NumPy 后运行）。
- production TileXR 队列适配测试：多个 doorbell 仅最后 payload 请求 CQE、稀疏 CQE、同 SQ 别名、FullMesh 切换、Dispatch 交替、SQ 和 uint32 回绕、四行发送计数及 UB 复用后的非阻塞 drain。
- 返回布局测试：BS边界、字段上限、混合 source BS、空/skew source、M-block 边界、尾包和实际 owner 行覆盖。
- 既有 QP layout、window progress、POD schedule 的 C++ CPU 测试，以及 Python 语法和 diff 检查。

队列 CPU 测试使用本地 TileXR `TileXR-worktrees/reduce` 的真实头文件及其 CPU stub。stub 中的 DMA/event 是同步操作，不能证明 NPU 异步顺序。普通运行和 UBSan 通过。ASan 多次运行结果不稳定：既有通过，也出现无诊断栈的重复 `DEADLYSIGNAL` 和超时，原因未确定，不将 ASan 计为已通过的验证。

独立代码审阅发现的 metadata 发布和 cleanup/epoch 顺序问题已修正，复核未留下已确认缺陷。仍需在匹配 SDK/CANN 的目标环境完成设备编译、EP16/64 最终输出对拍、重复调用和无 timer 的性能比较。四行 payload 与 checkpoint 机制不构成性能收益承诺。
