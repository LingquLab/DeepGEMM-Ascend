# 单卡测试：输入到达后的整理与完成发布

这个测试预先在一张 NPU 的 GM 中填好 fast-WQE inbox，使用32个 AIV1 将输入整理到 routed GM，并发布32份完成计数。适合隔离本地搬运与发布开销；不需要第二台机器、HCCL、TileXR 或实际 URMA 队列。

测试直接启动 CANN 9.3 / dav-3510 的独立混合 kernel：AIC 和 AIV0 立即返回，AIV1 按 `core, core+32, ...` 分摊每个最多256行的 M-block。沿用生产路径的16行 packet、独立 X/scale 区、三槽 UB 搬运流水、cache hint、路由信息写入以及四分片原子发布。它是使用相同搬运原语的 microbenchmark，没有运行完整融合 kernel。

## 构建与运行

在已有 CANN 9.3、C++编译器、NumPy、PyTorch 与 torch_npu 的 dav-3510 环境执行。构建不启动设备；运行时使用一张已空闲并按本地约定取得使用权的卡。

```bash
# 先 source 本机 CANN set_env.sh。
bash scripts/build_dispatch_recv_ready.sh /tmp/dispatch-recv-ready-build 5120

python3 tests/megamoe_dispatch_recv_ready.py \
  --build-dir /tmp/dispatch-recv-ready-build \
  --output /tmp/dispatch-recv-ready-result \
  --device 0 --hidden 5120 --sources 16 --experts 1 --rows-per-source 16
```

默认配置为16个模拟来源，每来源向一个本地专家贡献16行，组成一个256行 block；这是单卡内存中的模拟来源，不创建16个进程。每个 packet 占84480字节：16×5120字节 X，加16×160字节 scale。隐藏维度在构建时固定，运行参数必须匹配；输出和构建目录必须尚不存在。

`--mode` 选择接收策略，四种策略使用相同输入、输出布局和32核完成发布协议：

| 模式 | 每核的行归属 | 搬运粒度 |
| --- | --- | --- |
| `strided`（默认） | `core, core+32, ...` | 逐行 |
| `contiguous` | 连续8行为一任务，任务按32核轮转 | 仍逐行，用于隔离任务归属的影响 |
| `batch4` | 连续4行为一任务 | 同一packet内连续源行最多4行合并 |
| `batch8` | 连续8行为一任务 | 同一packet内连续源行最多8行合并 |

多packet并行通过静态任务归属实现，无中心抢任务队列。目标行不来自同一packet、来源slot不连续、遇到尾包或UB容量不足时缩小实际批量。X和scale分别进行二维DMA；scale在UB中保留对齐行步长。H5120下批量版本使用两个UB槽。短block可能减少活跃搬运核数，但所有32核仍贡献完成计数。结果记录实际行数、copy groups和batched rows，以核对批量路径是否生效。

例如 `--mode batch8 --trace-iterations 30 --graph-repeats 50` 另外采集设备执行图：一次图包含50次未打点kernel，正式样本除以50得到每kernel平均耗时，以减小主机提交间隙的影响。每次图重放前清输出和计数，结束后校验各分片计数为 `8×50`。`graph_distribution_us_per_kernel` 与普通单次launch的 `distribution_us` 分开保存；图内重复使用同一输入，不代表真实到达时延或完整融合算子性能。

`--counts counts.json` 可以代替均匀行数参数，文件内容是 `[source][local_expert]` 的非负整数矩阵。例如以下四个模拟来源向两个专家贡献不同的行数，并包含空专家来源和不足16行的尾包：

```json
[[17, 0], [0, 1], [5, 2], [2, 0]]
```

来源数量接受1/2/4/8/16/32/64，每项行数0～4096且全局非空。各来源的区域预留相同数量的 packet；区内按专家和 packet 顺序密排。`--row-order source`（默认）使同一专家的目标行按源rank、slot连续排列；`--row-order legacy` 对照原有均匀来源分条 / 不均匀来源互质步长置换。`source + contiguous` 对应[完整融合路径的新划分](dispatch-source-order.md)。

多个专家和较大行数会生成多个 block，按完整算子 ExpertCursor 的16行粒度均摊，而不是先填满256行再留小尾块；例如275行分成144、131行。每个 block 的物理步长保持256行，无效行保留毒值。此前归档结果使用当时的旧行顺序和分块方式，复测时应显式记录这两个参数。

## 计时与校验

默认10轮预热、30轮正式 stream-event 采样。inbox、专家前缀、行映射和参考在计时外准备。每轮重置输出与进度后，只计选定 kernel；逐字节校验 X/scale、路由权重/来源、无效行毒值和进度保护区均在 event 外。每个 block 必须有32个发布者，每个分片计数为8，包括没有有效行可搬的核。

正式采样不读细分时间戳；额外运行 trace kernel，记录每个 block、每个 AIV1 的五个边界：开始处理、搬运提交结束、DDR barrier 结束、MTE3 同步调用结束、完成计数提交结束。新增读钟将原 payload drain 拆成 `RecvDdrBarrier` 和 `RecvMte3Sync`，同步顺序不变。默认采集一次，`--trace-iterations 30` 可重复采集并逐轮校验，分别保存到 trace0001 等目录。生成：

- `result.json`：每轮正式耗时、Min/P50/P95/P99/Max、参数、校验结果和每核分段耗时。
- `receive.perfetto.json`：可在 Perfetto 打开的 copy issue、DDR barrier、MTE3 sync、publish issue 时间线。
- `core_cycles.npy`：原始 `[block, 32, 8]` 记录，前5列是1GHz cycle，后3列为实际行数、搬运组数、批量处理行数；离线导出仍接受此前的四列/五列记录。Host 与设备对象需同时重建，启动时检查新布局版本。

copy issue 段包含行映射读取、地址计算、UB credit 等待、X/scale 的 DMA 提交和路由写入。每核 trace 最后边界是原子操作提交，完整 stream event 还包含 kernel 结束前的 MTE3 排空，不能把二者当作同一个完成口径。

inbox 在各轮复用，不强制冷缓存。该结果不包含真实 URMA 写入后的缓存状态、到达检测、专家计数/前缀构建、生产调度器、GMM1 或并发 epilogue 的竞争。因此用于比较本地整理方案；候选优化仍需回到完整融合路径验证精度和端到端收益。

2026-12-16 已在 rack08os1 的 Ascend950DT device 0、CANN9.3.0、torch/torch_npu2.14.0 上完成设备/Host编译和五组实测：128行、256行、272行尾包、不均匀来源、六专家。各10轮预热＋30轮正式采样，150个样本校验通过，每例后及最终设备空闲。256行单次trace的 group 13 为搬运3.325µs、排空2.632µs、发布提交0.016µs；这些是单次核内trace，不能当作P50或与其他完整kernel的slice直接比较。[验收汇总](results/dispatch-recv-ready-20261216.json)。

细化版8ad98d0已在rack08os5/device0完成30次trace（960条核记录）及30轮正式采样，校验和退出后空闲检查通过。原drain累计时间的99.9484%位于DSB_DDR：核记录P50/P95为1.1645/2.47475µs，MTE3同步调用约0～1ns。MTE3区间测的是标量侧调用，不能作为DMA完成耗时；当前证据定位到GM访问完成屏障，尚未证明元数据cache line竞争。[细化验收](results/dispatch-recv-drain-20261216.json)。

2026-12-16，46f63f8在rack08os5/device0完成四模式正反序对照和16组额外正确性检查，全部通过。256行/H5120下，每模式60次设备图采样（每图50个未打点kernel）的每kernel平均耗时P50为：strided 7.709µs、contiguous 5.944µs、batch4 7.604µs、batch8 7.712µs。连续行归属、仍逐行搬运降低约22.89%；批量版本实际搬运组数减少4/8倍，但整体耗时基本持平。其他形状只作正确性验证，完整融合算子尚未验证该划分。[批量对照验收](results/dispatch-recv-batch-20261216.json)。
