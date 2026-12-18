# 稀疏 token-major 轮转 slot 的 AEEA 实验

本实验在现有稀疏接收区上比较密集 slot-major（A）与稀疏 token-major、按 token 轮转 slot（E）。产品 kernel 和 workspace 保持 `433b607cfbc9563b37839cf27f98e1d993003941` 的实现，只在测试准备阶段切换 source metadata 低 24 位目标行。

pod3 的58、59已经完成一批AEEA性能测试：A、E的P50分别为56.172μs、55.948μs。30个块中E有15个更慢，E−A配对差值中位数为+0.003μs、均值−0.077μs；本批没有观察到E相对A持续回退。数据从已完成的16个rank记录恢复导出，恢复阶段没有重跑NPU测试。

```text
A: row = slot * 256 + token
E: row = 2 * (token * 6 + (slot + token) % 6)
```

E 中每个 token 仍使用原来的六个偶数物理行，空洞、Shared 起点 3072 和两个 bank 的大小不变。token 1 的物理 slot 顺序为 s5/s0/s1/s2/s3/s4。按逻辑 slot 回读时使用同一行公式，以保持原始专家输出与逻辑 TopK 的对应关系。

本配方仅运行 MTE、LL1 combine-only push-only，关闭 reduce、Sentinel 探测和 restore。metadata 高 8 位目标 rank、源 payload、源地址、发送顺序和每条 10240B 搬运量在 A/E 间固定。完整 Combine 的接收读取仍使用产品原来的稀疏 token-major 公式，因此此配方不用于完整规约。

CrossZoneScript 分支为 `3f2664a2-9e7b-452b-91bf-c2214a0116e0`，脚本提交为 `8cfbf4d5`，入口为 [pod3_16/rotate_aeea1218.py](https://github.com/LingquLab/CrossZoneScript/blob/8cfbf4d5/pod3_16/rotate_aeea1218.py)，操作说明见同目录 `rotate_aeea1218.md`。继续复用已测的稀疏 push-only 快照和 Host 扩展，要求目标 kernel SHA256 为 `f02ed3d4ea0609c29f09d462cf97567a9fc4aefb7f0d645e49d01e3083c4d203`。

配置保持 EP16、BS256、H5120、I2304、Experts384、TopK6、Shared1、BF16、balanced，每专家 64 行；节点为 pod3 的 58/59，保留 `global_rank * 1024B` 窗口偏移。模式顺序 A/E/E/A，bank 顺序 0/1/0/1；10 个预热 block 后测量 30 个 block。每轮先取 16 个 rank 的最大 kernel 耗时，再分别统计 A/E；配对差值为块内两次 E 的均值减两次 A 的均值。

每个模式在每个 bank 上各有 30 个正式样本。首个预热 block 校验 64 次 rank payload，其中 32 次 E 检查奇数行空洞未被写入。正式计时不回读。结果保存到新目录 `D:/1-code/261209_mega/profiling/1218_pod3_rotate_aeea_ep16`，不覆盖之前的 ABBA。

## 当前验证范围

4项CPU回归通过，覆盖metadata映射、AEEA调度、配对统计及导出。CPU枚举确认固定发送rank到固定接收rank的route起始地址低16位数量为A=12、E=8，并验证E不改变每个token的物理地址集合；这些地址计数不作为硬件机制已经确定的证据。NPU性能与回读校验范围如下。既有A/B实测结果仍见[稀疏ABBA报告](combine-sentinel-cachefix-ep16-performance-2026-12-16.md#pod3稀疏token-major的push-only-abba性能)。

## 执行与恢复

实际性能来自任务 `pod3-rotate-aeea-perf1218`、iteration 2，脚本快照为 `01a526560af18a8e2007b040113098b1ffe10094`，其中测量实现与 `8cfbf4d52d844a436b0ed75bc22fc31b4a919360` 相同。首轮在预检后发现两台均忙，尚未启动case；第二轮在16张卡全部空闲、主机锁可用后启动。两台实际测试均持有 `/tmp/megamoe-eight-npu.lock`，没有终止任何进程，结束后临时挂载为0。途中用户要求转到pod2，Bridge任务随之取消；随后用户改回pod3，pod2未部署或启动新测试。

只读核对发现58、59的节点回执均为PASS，每台8个rank已经完整保存记录，且没有活动测试进程；但原控制器以1退出，没有写出完成标记，退出原因尚不能从汇总中确定。任务 [pod3-rotate-aeea-recover1218 的固定恢复脚本](https://github.com/LingquLab/CrossZoneScript/blob/e7ccaa5f3c05110789b640afc1486f2d2a2b0c0c/pod3_16/rotate_aeea_recover1218.py)重新校验了全部16个rank的160轮记录、源文件和配方哈希、二进制身份、payload/空洞结果及rank偏移证明，然后补写独立恢复回执、完成和进度标记并导出。恢复任务iteration 1返回PASS；没有重新启动NPU测试，原控制器失败状态和Bridge取消记录均保留。原控制器的结束时间为03:22:48.091 UTC。

## 计时和校验

10个预热AEEA块加30个正式块，共40次预热、120次计时launch；A、E各60个正式样本，每个布局/bank组合各30个。每轮均在计时外校准并对齐rank启动；正式样本先取16个rank的最大kernel耗时，再按模式统计。配对差值先在同一块内计算两次E均值减两次A均值，再统计30个差值，与两个模式的合并P50相减分开报告。

首个预热块完成64次rank payload校验，位差异和NaN均为0；其中32次E的rank检查确认奇数行空洞仍为NaN。reduce输出保持未写入，不验证reduced结果；正式计时轮不回读payload，本次没有采集profiling。2560条rank时钟误差界记录的P50为1.097μs、P95为2.904μs、最大2.973μs。

两个节点、全部rank的原生kernel SHA256均为 `f02ed3d4ea0609c29f09d462cf97567a9fc4aefb7f0d645e49d01e3083c4d203`，与之前稀疏ABBA一致；Host扩展仍为 `9c47095fda30729cdc631fa8eec7dfd433c1c6fa32176cebde491973a610f5cc`，本批没有重建。AEEA worker SHA256为 `062dd64e6e0d2c6afdc0d60d45b35525f53d7b5bfc40a02c984bb42eebcba138`。逻辑workspace为593496064B，routed区域3072行，bank为3328行、32.5MiB；A/E沿用相同初始化范围，Shared后缀起点3072及1KiB/rank偏移保持不变。

## 性能结果

| 模式 | 正式样本数 | P50（μs） | P95（μs） | 均值（μs） |
| --- | ---: | ---: | ---: | ---: |
| A：密集slot-major | 60 | 56.172 | 58.430 | 56.244 |
| E：稀疏token-major，轮转slot | 60 | 55.948 | 58.202 | 56.167 |

30个块的E−A配对差值中位数为+0.003251μs、均值−0.077233μs，范围−2.128至+2.490μs；块内相对差值中位数为+0.005929%。E更慢和更快的块各15个。合并P50之差为−0.223998μs，不能用这个差值代替配对差值中位数。

| bank | A P50（μs） | E P50（μs） |
| --- | ---: | ---: |
| 0 | 55.520 | 55.906 |
| 1 | 56.600 | 55.948 |

本批A/E的总体分布和块内配对结果接近，没有此前B相对A持续更慢的块排序。但这不是所有rank逐一完全相同：11个rank的E P50高于A、5个低于A，逐rankP50/P95保存在JSON。本批只有一个独立进程组，30个块不等于30次独立进程复测，不能据此认定统计等效、长期稳定或已经定位硬件原因。

历史稀疏ABBA的B P50为60.851μs，本批E为55.948μs，跨批次降低8.06%；A从56.466μs变为56.172μs，降低0.52%。两批原生二进制、Host扩展、workspace大小和节点相同，但使用不同进程组、分配和运行时间，本批没有同时测B，因此历史参考不代替同进程B/E对照。

## 结果位置

版本化汇总为 [2026-12-18-pod3-pushonly-rotate-aeea.json](results/2026-12-18-pod3-pushonly-rotate-aeea.json)，包含配置、源码与二进制身份、资源门禁、恢复过程、按bank及逐rank统计、配对分布和原始rank记录SHA256。完整原始数据保留在绿区：

- 根目录：`D:\1-code\261209_mega\profiling\1218_pod3_rotate_aeea_ep16`。
- 汇总：`perf-summary.json`；原始记录：`raw\perf-export01`。
- 服务器配方：`/home/cyj/combine32-compare/pod3rotate1218/ep16/recipe`。
- 调度及恢复回执：`/home/cyj/combine32-compare/pod3rotate1218/ep16/reports/perf`。

导出时两台均显示8卡占用；这是原测试完成后的快照，不据此判断计时阶段的占用。
