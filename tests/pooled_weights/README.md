# FP4 权重展开模块独立验证

本目录独立编译 W 池的 vector-only 内核，并用模拟 G 消费者检查 GM 交接。`weights-default.o` 不带分片宏编译，用于核对默认 K128 入口。生产实现位于 `deep_gemm/include/deep_gemm/pooled/weights/`，复用现有 FP4→FP8 VF，不依赖 Dispatch、GMM、SwiGLU 或 Combine 的核号和内部实现。

目标为 Ascend A5/dav-3510、CANN 9.2.1。运行需要已配置的 CANN/驱动环境、ACL 库及一张确认空闲的指定卡。构建不启动 NPU；不需要安装 wheel 或导入算子扩展。

```bash
python3 tests/pooled_weights/build.py --cpu-only
python3 tests/pooled_weights/build.py --cann /usr/local/Ascend/cann-9.2.1

# 将设备号替换为本轮已确认空闲的指定卡，先做功能验证。
build/pooled-weights/weights-runner build/pooled-weights/weights-default.o 7 check

# 参数：对象、设备、perf、W worker 数、预热、正式轮次、轮转工作集数、原始 CSV。
build/pooled-weights/weights-runner build/pooled-weights/weights-default.o 7 perf 16 10 60 1 build/pooled-weights/hot.csv
build/pooled-weights/weights-runner build/pooled-weights/weights-default.o 7 perf 16 8 40 4 build/pooled-weights/rotate.csv
```

启动前在宿主环境检查所选卡的进程占用，只有明确空闲才运行；查询失败不能视为空闲。忙时按本会话约定每 60 秒再查。不使用资源锁、不停止其他负载、不 reset 设备。独立 ACL launcher 不替代外部占用检查；每次只运行一个测试进程。若任务被 kill，先确认自有进程退出，至少等待 900 秒再重试，保留前轮日志。

## 覆盖范围

CPU 合约检查覆盖 Req 的原始字节布局、两层地址域、最大容量与溢出拒绝、全部 256 种打包字节和符号零。

`check` 共有 69 项：W worker 数为 1/3/7/16，U=1/2/3；各配置检查 W1、W2、W1→W2 与 W1→W2→W1 两种复用序列、空 epoch。另检查非法 epoch、h、layer、expert、count、WFree、跳代和外部 Abort。功能形状为 H=1024、I=768、3 个本地专家，非法请求组为 H=1024、I=512、2 个本地专家。

模拟 G 使用额外两个 AIV，不属于 W 池；因此协议测试最多允许 62 个 W worker。一个消费者逐片检查全部 128 KiB 输出，另一个消费者延迟读取后再检查全部输出。仅模拟 G 写 WFree；同一槽须完成两个读者才可归还。测试在一个完整载荷已写出、Ready 尚未发布时扣住 W worker，检查 Ready/Done 未提前出现；各层切换后核对固定最大信号步长及旧层无效区域。未采用跨 K256 的多写者实现，因此该扣住点不是 K320 跨界贡献汇合测试。

功能检查还比较 Host 独立参考、只读源、输出外部 guard、W2 未覆盖尾部、精确代次与异常路径。真实 G/AIC 读取、五池并行以及跨 rank 通信不在本目录的通过声明内。

## 16 核开发配置

按用户指定，以 W 池 16 个 AIV core 为开发和联调目标，默认内部流水为 K128（双段）。核数仍是运行参数，功能验证保留小池和非整除分配用例；不把 32/64 核微基准最优点作为资源分配建议。模拟 G 的两个额外测试 AIV 不属于 W 池。

## 模块性能口径

本轮不设置 240 µs 或其他绝对时延验收门槛。输出中的 PASS 表示命令、结果/信号检查和计时采集正常完成，不表示性能达标；性能结论依据相同工作量下各候选的实测比较、波动和资源占用给出。

`perf` 固定 H=5120、I=2304、6 个本地专家的源存储、U=2、B=4；预发布两个请求：u=0 的 W1/expert 0，以及 u=1 的 W2/expert 1。一次共展开 270 个 N512×K256 片，读 16.875 MiB、写 33.75 MiB，共 50.625 MiB 载荷流量。这里没有重复展开全部 6 个专家。

每次取所有 W worker 的最早 begin 到最晚 end，worker 0 的 end 包含最终汇合等待，位于 WEnd 发布前。使用现有仓库 system-cycle 的 1000 cycles/µs 换算；这是模块设备体的跨 worker 时间范围，含请求发现、Ready/Done、私有调度和收尾，不含 Host 启动/读回，不是 profiler kernel duration 或完整 MegaMoE 端到端时延。计时不包含那次最终 WEnd 标量发布本身。

准备、数据上传及控制区初始化在设备计时前；第一轮写 poison，后续性能轮复用输出地址。每轮内核结束后读取控制及计时，初次/末次核对完整 payload。CSV 保留全部正式轮次，汇总 mean/median/min/max/P95、样本标准差和变异系数，不筛除慢轮。

sets=1 重复相同源/目标地址；sets>1 轮转独立分配。sets=4 的有效源/目标地址总量为 202.5 MiB。该场景没有测量 L2 命中率，不称为完全冷缓存；分配字节数包含未参与本轮请求的源和独立参考，不能用总分配量冒充有效流量。

这些是独立 W 模块微基准，允许逐次启动后同步读回。完整 MegaMoE 性能仍必须沿用用户指定的 AllReduce→一次 synchronize→20 次 exp→连续 30 次 MegaMoE、弃 5 留 25 的窗口，不能以这里的结果替代。

## 与 G 联调

公共 v1 的布局和待评审事项见 [W 模块设计](../../docs/specs/megamoe-pooled/02-weights.md) 及 [跨模块清单](../../docs/specs/megamoe-pooled/待确定项/02-weights.md)。内部选择见 [W 内部待确认](../../docs/specs/megamoe-pooled/02-weights-待确认.md)。

`contract.hpp` 是 W 私有适配视图，不是最终公共 Run ABI。Host 调用 `workspace_sizes(shape)` 校验形状并计算 W4/W8、Req、Ready 和私有空间容量。G/集成入口再将公共区域地址绑定到 Arguments，校验非空、容量、无危险别名、128 B 区域对齐、正 epoch、计数不回绕及稳定的池内 worker 映射。`validate_request` 供 Host 构造请求时使用；设备端也验证请求头、专家/层范围、count 与 WFree。

- 每个 W worker 使用唯一且连续的池内序号 `[0, workers)`，只调用一次 `run_worker<PartK>(args, worker)`；不要求物理 AIC/AIV 配对。集成 PoolMap 负责派发，启动规模必须让各启用池都有可前进资源。独立 perf 的 64-worker 配置只用于容量/带宽观察，不能直接作为五池分配建议。
- Args 和 W4 在调用内不可改；W8 用最大层步长。Req 仍是五个 uint32 头字段及 B 个 block ID，不增加公共字段。WSF 不传入 W，G 直接读原有 scale。
- `scratch` 为 U×workers×128 B，`timing` 为 workers×128 B，均由 W 独占，进入新 epoch 前在确认前轮退出后清零；不能借用别池 scratch。Timing 同时承载当前实现的私有首错与停止汇合信息，不能因关闭计时而省略。
- 公共信号按当前 v1 的 4 B 元素、128 B 数组首址绑定；初始 ReqReady/WReady/WDone/WFree/ReqEnd/WEnd 和 last_h 为 0，h 从 1 开始。非当前层的 WReady 可以保留旧 h。
- G 在 WFree=h−1 时写定 Req，按约定发布 ReqReady=h。W 全片写出可见后发布 WReady；全层排空后发布 WDone。G 结束所有读者的本层 GM 读取后才发布 WFree。W 不等待 G 的读者或 ReqEnd 才处理其他 u。
- G 写定 last_h 后发布 ReqEnd=epoch；W 结束所有最终请求并汇合 worker 后发布 WEnd。无请求槽 last_h=0；空 epoch 同样响应结束。
- 独立适配器的 ErrorRecord 为 5×uint32，own_abort 和 abort_words 是私有绑定。公共汇总提出的扩展 Error/Abort 格式尚未批准，不能直接把不同格式强转为此记录；待③统一定义后按共同结论接入。错误退出不伪造成功结束，Host 等待真实内核退出后才允许复用或释放。

当前实现的 bypass 控制写、DCache 观察和搬运排空已用于独立模拟端验证。真实 AIC 消费路径仍需共同 Probe；未完成前不宣称跨五池可见性已经验证。
