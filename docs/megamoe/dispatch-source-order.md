# 按源顺序整理 Dispatch 输入

TileXR fast-WQE Dispatch 可以将同一专家的输入按 `source rank → source slot` 顺序写入 GMM1 的 routed buffer。同一源 packet 的有效行在目标逻辑行中保持连续，跨源、M-block 或 ring 边界时拆段。短 packet 的预留无效行不会写入目标。

重建当前源码的 Host 扩展后，完整算子默认使用此布局。所有 rank 必须使用相同设置：

```bash
export DG_DISPATCH_SOURCE_CONTIGUOUS=1  # 新布局，默认
# 原有完整算子的启动命令和模型参数保持相同。
```

设为 `0` 可对照原来的均匀来源分条 / 不均匀来源互质步长置换，以及 `core, core+32, ...` 行归属。取值只接受 `0` 或 `1`。开关写入 JIT 源码，两个版本使用不同缓存键。工作区大小和 kernel 参数 ABI 相同；普通 MTE 和非 TileXR Dispatch 保持原路径。

使用统一多机 launcher 时，在各节点的 `--env-file` 中设置此变量；控制端 shell 的变量不会自动透传到远端 worker。

新布局中，专家内逻辑目标行 `r` 直接对应按源前缀拼接后的第 `r` 行。用源前缀定位 rank，减去此前来源的有效行数得到 slot。每个 AIV1 负责一段连续 8 行；满 256 行块使用全部 32 个 AIV1，短块按有效行数减少搬运核，但所有 32 个核仍发布完成计数。仍然使用三槽 UB 流水逐行搬运，尚未合并多行 DMA。

例如同一专家收到的有效行数为 `[17, 1, 5, 1]`：

```text
源 inbox（每个来源独立预留 packet）          目标专家输入的逻辑行
rank0: packet0[16行] packet1[1行+15空]  →  [0..16] rank0 slot0..16
rank1: packet0[1行+15空]               →  [17]    rank1 slot0
rank2: packet0[5行+11空]               →  [18..22] rank2 slot0..4
rank3: packet0[1行+15空]               →  [23]    rank3 slot0
```

X、scale、路由权重和 Combine 来源元数据使用同一目标行。发布的 `expert_src_m_stride=1` 同时供现有首块请求和反向映射使用。GMM1 的分块、ND→NZ 转换及按 N 切分的消费方式沿用原实现。

单卡验证使用[输入已到达的 microbenchmark](dispatch-recv-ready.md)：

```bash
python3 tests/megamoe_dispatch_recv_ready.py \
  --build-dir <build> --output <fresh-result> --device 0 \
  --counts <source-expert-counts.json> --row-order source --mode contiguous \
  --graph-repeats 50 --trace-iterations 10
```

将 `--row-order` 设为 `legacy`、`--mode` 设为 `strided` 得到旧方案对照；交叉组合可分别观察行顺序和任务归属的影响。microbenchmark 按完整算子 ExpertCursor 的 16 行粒度均摊 M-block，例如 275 行分成 144 和 131 行，各块物理步长仍为 256 行。

单卡测试排除了网络到达、生产调度器及 GMM/Combine 并发，不能据此判断完整算子收益。多卡验收应使用相同输入和权重，分别运行新旧布局，对照完整 MTE 结果，并覆盖 balanced、uniform、skew、多专家、尾块及重复换种子运行。只比较完整算子各 rank 最大耗时的分布；单卡图内每次 kernel 平均时间另行记录。

2026-12-16 在 rack08os5 的 Ascend950DT device0 / CANN9.3.0 上完成24组单卡验证，全部精确校验通过，最终设备空闲。每项合并60个设备图样本（每图50次未打点kernel）：不均匀256行旧方案P50为7.715µs，新方案5.785µs；均匀1024行分别为17.889µs、16.163µs。连续核归属的收益更稳定，仅改变行顺序没有稳定的额外收益。完整融合kernel的普通/phase入口在开关0和1下均编译成功，Host扩展构建及import成功；多卡完整算子尚未执行。[验收记录](results/dispatch-source-order-20261216.json)。
