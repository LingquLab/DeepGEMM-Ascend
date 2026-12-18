# 同进程 ABEF push-only 地址分布实验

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

本次交付完成测试代码与CPU验证，尚未执行新的ABEF NPU测试，没有F的性能结论。此前AEEA实测及其恢复范围见[轮转slot报告](combine-pushonly-rotate-aeea-2026-12-18.md)，其中历史B/E跨批比较由本实验进一步控制。
