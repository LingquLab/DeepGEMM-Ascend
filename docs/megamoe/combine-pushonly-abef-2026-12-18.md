# 同进程 ABEF push-only 地址分布实验

pod3 的58/59已完成相同EP16配置的再次复测，启动前16卡空闲，实际测试持有两台主机的 `/tmp/megamoe-eight-npu.lock`。本批没有再出现毫秒级长尾，四模式最大值均低于65μs；30个block中E和F均全部快于B，F有23个block慢于E。E−B、F−B、F−E配对百分比中位数分别为−8.34%、−6.86%、+1.61%。版本化数据见[ABEF两批汇总](results/2026-12-18-pod3-pushonly-abef.json)。

在现有稀疏接收 bank 上，使用同一 EP16 进程组、同一次 workspace 分配和同一份二进制比较四种目标行映射：

| 模式 | source metadata 低24位目标行 |
| --- | --- |
| A | `slot * 256 + token` |
| B | `2 * (token * 6 + slot)` |
| E | `2 * (token * 6 + (slot + token) % 6)` |
| F | `2 * (token * 6 + (slot + token % 64) % 6)` |

F 保留每个 token 的六个偶数物理接收位置，只把轮转量改为每64个token重新开始。当前 balanced 路由中，同专家、同接收rank的四条route对应 `u/u+64/u+128/u+192`；E的轮转受这四组token影响，F的轮转只由u决定。CPU枚举得到B/E/F的单AIV地址低16位数量为1/8/8，同专家四个AIV为1/3/1；E/F的单AIV目标地址步长集合相同。计数按固定接收rank的route起始字节地址统计，不构成硬件机制已确定的证据。

产品 kernel 与 workspace 保持 `433b607cfbc9563b37839cf27f98e1d993003941`。测试仅在计时前切换metadata，保持高8位目标rank、源payload、源地址、发送顺序及每条10240B搬运量；关闭reduce、接收探测和restore。B/E/F使用同一组偶数行，奇数行为空洞；Shared起点3072、每bank3328行及两个bank合计65MiB保持不变。完整Combine的接收侧仍使用产品原映射，本配方仅用于push-only。

CrossZoneScript 分支为 `3f2664a2-9e7b-452b-91bf-c2214a0116e0`，脚本提交为 `11acc619`，入口为 [pod3_16/abef1218.py](https://github.com/LingquLab/CrossZoneScript/blob/11acc619/pod3_16/abef1218.py)，操作说明见同目录 `abef1218.md`。继续复用已测的Host扩展和push-only诊断快照，要求原生kernel SHA256为 `f02ed3d4ea0609c29f09d462cf97567a9fc4aefb7f0d645e49d01e3083c4d203`。

配置保持 pod3的58/59、EP16、BS256、H5120、I2304、Experts384、TopK6、Shared1、BF16、LL1、MTE、balanced、每专家64行，保留 `global_rank * 1024B` 窗口偏移及宿主机锁。每个block使用对称顺序：

```text
模式： A B E F F E B A
bank： 0 1 0 1 0 1 0 1
```

10个预热block后测量30个正式block，共320次launch。每种模式各60个正式样本，每个模式/bank组合各30个，各模式平均时间位置相同。先取每次launch的16rank最大延迟，再按block内每种模式的两次均值计算 E−B、F−E、F−B；A保留为同批基线。首个预热block准备128次rank payload校验及96次稀疏空洞检查；正式计时不回读。结果写入 `D:/1-code/261209_mega/profiling/1218_pod3_abef_ep16`，不覆盖既有结果。

此前AEEA实测及其恢复范围见[轮转slot报告](combine-pushonly-rotate-aeea-2026-12-18.md)。本ABEF实验在同一进程组内同时测量B/E/F，控制该历史比较中的进程组和workspace差异。

## 再次复测结果

任务 `pod3-abef-repeat1218`、iteration 1返回PASS，两台各8个rank均退出0，控制器于2026-12-18 07:33:44 UTC完成。07:31:49 UTC的正式启动前检查显示两台全部8卡空闲、主机锁可用；节点取得锁后再次检查占用，实际运行过程继承锁fd。清理步骤没有匹配到 `VLLMWorker_DP`，没有终止任何进程；导出时两台也均为8卡空闲。前后空闲快照不等于计时期间持续的占用观测。

以下均以每个launch的16rank最大kernel耗时统计，单位μs，每种模式60个正式样本，没有删除任何样本：

| 模式 | P50 | P95 | 均值 | 最大值 |
| --- | ---: | ---: | ---: | ---: |
| A：密集slot-major | 56.068 | 58.243 | 56.146 | 59.687 |
| B：稀疏token-major | 60.685 | 63.531 | 60.942 | 64.654 |
| E：按token轮转slot | 55.753 | 58.948 | 56.168 | 64.693 |
| F：按token%64轮转slot | 56.852 | 59.353 | 56.913 | 60.348 |

块内先分别对每个模式的两次launch取均值，再计算30组差值。百分比以块内被减模式均值为分母，不能用上表合并P50直接相减替代：

| 配对 | 差值中位数（μs） | 差值均值（μs） | 百分比中位数 | 前者更慢的block数 |
| --- | ---: | ---: | ---: | ---: |
| E−B | −5.111 | −4.775 | −8.34% | 0/30 |
| F−E | +0.889 | +0.745 | +1.61% | 23/30 |
| F−B | −4.172 | −4.029 | −6.86% | 0/30 |

| bank | A P50（μs） | B P50（μs） | E P50（μs） | F P50（μs） |
| --- | ---: | ---: | ---: | ---: |
| 0 | 55.468 | 60.670 | 55.445 | 56.693 |
| 1 | 56.627 | 60.928 | 56.255 | 56.929 |

本批E相对B的优势在全部30个block中出现，F也快于B，但多数block仍慢于E；A和E的总体均值接近。每个rank的P50/P95保存在JSON中，各rank的源payload、workspace和原生二进制身份不变。5120条时钟误差界记录的P50为1.095μs、P95为2.648μs、最大2.979μs。时钟误差界用于rank启动对齐，不能直接作为配对性能差值的置信区间。

首个预热block完成128次rank payload及96次稀疏空洞检查，16个rank偏移证明全部通过。reduce输出保持未写入，不验证完整规约；正式计时不回读payload，没有采集profiling。新一批复用同一原生kernel、Host扩展及TileXR库，没有重新构建。测试worker SHA256为 `460f8b217c96904c69480b9729da42af45112792d86566bd87e6a33b26b55af2`。

## 上一批长尾与执行记录

首个原始ABEF用例在两台预检通过后发生worker SIGKILL，没有保存rank记录；原失败case保留。在该失败时间窗口未查到OOM记录，SIGKILL来源未确定。随后独立批次 `pod3-abef-retest1218`、iteration 2于07:16:23 UTC完成，返回PASS，但保留了以下长尾，单位μs：

| 模式 | 上一批P50 | 上一批均值 | 上一批最大值 |
| --- | ---: | ---: | ---: |
| A | 56.325 | 167.098 | 6698.385 |
| B | 60.607 | 60.870 | 65.712 |
| E | 55.399 | 55.837 | 58.997 |
| F | 56.558 | 648.634 | 35559.334 |

上一批A/F的毫秒级极值来自节点59，E−B配对中位数为−7.47%，F−E为+2.41%，F−B为−6.22%；受F长尾影响，F−E与F−B的配对差值均值分别达到+592.798μs、+587.764μs。用户判断存在其他进程冲突并要求重新测量；现有回执未确定具体干扰来源。这些旧数据完整保留，并未作为异常点从原统计中删除。

再次复测使用独立进程组、workspace分配、端口63901和domain2901；测量worker和统计代码与上一批逐字节一致。固定执行快照为CrossZoneScript的 `1ac5e28d717904a6c6a17d528d719b16afb192ba`，入口为[abef_repeat1218.py](https://github.com/LingquLab/CrossZoneScript/blob/1ac5e28d717904a6c6a17d528d719b16afb192ba/pod3_16/abef_repeat1218.py)。仅更换配方、结果路径和协调标识，EP16配置、布局、320次launch、1KiB/rank偏移、native kernel和Host扩展不变。此前62/63只完成部署，没有在这两台运行本实验；60没有部署。

当前批次只有一个独立进程组，30个block不能视为30次独立进程复测。与上一批一致的中位数排序支持本次观察，但不构成长时间稳定性、统计等效或地址低位造成硬件冲突的证明。

## 结果位置

版本化[汇总JSON](results/2026-12-18-pod3-pushonly-abef.json)保存两批的完整模式分布和配对分布、本次按bank分布及逐rank P50/P95、配置与源码身份、启动门禁和校验范围。完整逐轮记录、逐block配对和身份文件保留在绿区：

- 再次复测根目录：`D:/1-code/261209_mega/profiling/1218_pod3_abef_repeat_ep16`，汇总 `perf-summary.json`，原始记录 `raw/perf-export01`。
- 上一批根目录：`D:/1-code/261209_mega/profiling/1218_pod3_abef_retry_ep16`，原始记录 `raw/perf-export01`。
- 本次服务器配方：`/home/cyj/combine32-compare/pod3abefrepeat1218/ep16/recipe`；回执位于同级 `reports/perf`。
