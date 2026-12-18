# 稀疏 token-major 轮转 slot 的 AEEA 实验

本实验在现有稀疏接收区上比较密集 slot-major（A）与稀疏 token-major、按 token 轮转 slot（E）。产品 kernel 和 workspace 保持 `433b607cfbc9563b37839cf27f98e1d993003941` 的实现，只在测试准备阶段切换 source metadata 低 24 位目标行。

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

本次只完成测试代码和 CPU 回归，尚未执行 AEEA 的 NPU 性能测试，没有新增性能数值。CPU 枚举确认固定发送 rank 到固定接收 rank 的 route 起始地址低 16 位数量为 A=12、E=8，并验证 E 不改变每个 token 的物理地址集合。既有 A/B 的实测结果仍见[稀疏 ABBA 报告](combine-sentinel-cachefix-ep16-performance-2026-12-16.md#pod3稀疏token-major的push-only-abba性能)。
