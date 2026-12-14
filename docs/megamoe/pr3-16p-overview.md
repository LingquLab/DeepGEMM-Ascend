# PR #3 16p 验证与性能

此文件汇总 PR #3 的 16p 验证和性能数据。后续 16p 数据在此更新。[返回 32p 和 64p overview](https://github.com/LingquLab/DeepGEMM-Ascend/pull/3)

**缩写图例：** T0＝`--timer 0`，关闭算子内部打点；T1＝`--timer 1`，开启算子内部打点；C0＝`--clock-align 0`，关闭时钟对齐；C1＝`--clock-align 1`，开启时钟对齐。T与C是独立开关，`T0/T1/C1`表示分别运行“timer0＋clock1”和“timer1＋clock1”两组；耗时列`T0 / T1`也按这个顺序排列。timer关闭仍可通过NPU stream event采样整体耗时，不代表没有计时；clock仅使用at-first，every暂不支持。

## 16p｜双机对照

本节保留原16p固定版本范围；能力单元格不替代32p、64p的新窗口验收。同一op-mode只放一张P50表，不同候选和诊断样本用组号区分。

22/23各0–7，共16rank；H5120/I2304、E384/topk6/shared1、clamp10、LL1、balanced，FP8输入/SF、routed FP4/shared FP8权重、BF16输出，容量1024。C1/at-first/lead200000µs，10预热；表中每行均为同轮16rank最慢NPU stream event耗时的P50，单位µs。准备、校验、JIT和clock校准在event外。input5280B/token＋72B元数据、Combine10240B/route；32AIC/64AIV，实际活跃lane未采。逻辑15peer/rank、120无向对/240方向，跨机64对/128方向；实际瞬时并发和逐peer带宽未采，CCU payload/Loop/MS/bank不适用。

**样本组：** F1＝PR3 74c0eca、原生727d369，full同算法ABBA每侧60轮；F2＝PR6 ca648eb的原生URMA Dispatch扩展，ABBA每侧60轮。D1/D2/D3＝旧full诊断、仅T1，每配置60轮，引用此前原生参考、未在诊断窗同时重跑，不能充作新候选正式回归。P1/P2＝20f89ab六种非full配对，每侧30轮，分别为MTE/URMA6准备组；U＝BS128纯URMA Dispatch能力抽样，30轮、独立phase捕获，无原生配对。原生no-dispatch保留PR1冻结重放API，其余五种裁剪是新增融合入口。

### full｜完整融合

| 路径 / 样本组 | BS/rank | 原生 T0 / T1 P50（µs） | TileXR T0 / T1 P50（µs） | 差异 T0 / T1 |
| --- | --- | --- | --- | --- |
| F1 MTE/MTE | 32 | 186.577 / 191.246 | 186.263 / 190.650 | -0.17% / -0.31% |
| F1 MTE/URMA6 | 32 | 195.830 / 201.451 | 196.453 / 200.639 | +0.32% / -0.40% |
| F1 MTE/URMA6+2 | 32 | 195.372 / 201.213 | 196.643 / 200.421 | +0.65% / -0.39% |
| F2 URMA/URMA6 | 32 | 304.088 / 314.684 | 300.491 / 324.911 | -1.18% / +3.25% |
| D0 原生MTE/URMA6旧窗 | 32 | — / 201.332 | — | — |
| D1 2口逐WRITE CQE | 32 | — | — / 209.523 | — |
| D2 6口逐WRITE CQE | 32 | — | — / 206.735 | — |
| D3 6口批次诊断 | 32 | — | — / 200.576 | — |
| F1 MTE/MTE | 64 | 188.403 / 193.291 | 188.095 / 192.952 | -0.16% / -0.18% |
| F1 MTE/URMA6 | 64 | 197.509 / 203.066 | 201.011 / 203.854 | +1.77% / +0.39% |
| F1 MTE/URMA6+2 | 64 | 197.389 / 203.151 | 200.375 / 203.499 | +1.51% / +0.17% |
| F2 URMA/URMA6 | 64 | 368.418 / 384.141 | 376.122 / 391.433 | +2.09% / +1.90% |
| F1 MTE/MTE | 128 | 192.640 / 198.452 | 192.270 / 198.682 | -0.19% / +0.12% |
| F1 MTE/URMA6 | 128 | 201.697 / 206.928 | 207.888 / 212.870 | +3.07% / +2.87% |
| F1 MTE/URMA6+2 | 128 | 201.778 / 207.054 | 206.628 / 211.669 | +2.40% / +2.23% |
| F2 URMA/URMA6 | 128 | 384.799 / 398.520 | 393.624 / 407.272 | +2.29% / +2.20% |
| F1 MTE/MTE | 256 | 217.035 / 226.092 | 217.033 / 227.154 | -0.00% / +0.47% |
| F1 MTE/URMA6 | 256 | 221.601 / 232.010 | 224.426 / 235.094 | +1.27% / +1.33% |
| F1 MTE/URMA6+2 | 256 | 219.912 / 230.757 | 222.772 / 233.319 | +1.30% / +1.11% |
| F2 URMA/URMA6 | 256 | 432.640 / 452.171 | 452.655 / 467.765 | +4.63% / +3.45% |
| D0 原生MTE/URMA6旧窗 | 256 | — / 232.011 | — | — |
| D1 2口逐WRITE CQE | 256 | — | — / 278.325 | — |
| D2 6口逐WRITE CQE | 256 | — | — / 248.760 | — |
| D3 6口批次诊断 | 256 | — | — / 235.119 | — |
| F1 MTE/MTE | 512 | 337.409 / 344.350 | 336.174 / 343.855 | -0.37% / -0.14% |
| F1 MTE/URMA6 | 512 | 367.247 / 374.578 | 370.401 / 377.402 | +0.86% / +0.75% |
| F1 MTE/URMA6+2 | 512 | 357.851 / 364.971 | 361.207 / 368.415 | +0.94% / +0.94% |
| F2 URMA/URMA6 | 512 | 574.714 / 603.005 | 581.397 / 603.435 | +1.16% / +0.07% |
| D0 原生MTE/URMA6旧窗 | 512 | — / 374.642 | — | — |
| D1 2口逐WRITE CQE | 512 | — | — / 547.267 | — |
| D2 6口逐WRITE CQE | 512 | — | — / 433.013 | — |
| D3 6口批次诊断 | 512 | — | — / 377.129 | — |
| F1 MTE/MTE | 1024 | 655.197 / 662.364 | 646.362 / 652.780 | -1.35% / -1.45% |
| F1 MTE/URMA6 | 1024 | 673.254 / 680.075 | 676.185 / 681.748 | +0.44% / +0.25% |
| F1 MTE/URMA6+2 | 1024 | 654.815 / 661.406 | 658.252 / 663.668 | +0.52% / +0.34% |
| F2 URMA/URMA6 | 1024 | 811.902 / 834.333 | 825.219 / 849.312 | +1.64% / +1.80% |
| D0 原生MTE/URMA6旧窗 | 1024 | — / 679.956 | — | — |
| D1 2口逐WRITE CQE | 1024 | — | — / 986.373 | — |
| D2 6口逐WRITE CQE | 1024 | — | — / 764.587 | — |
| D3 6口批次诊断 | 1024 | — | — / 682.627 | — |

**备注** `F1` 为 PR3 的完整融合配对，`F2` 为 PR6 的 URMA Dispatch 配对。`D0` 为原生旧参考，`D1`、`D2` 为 2 口、6 口逐 WRITE 完成诊断，`D3` 为 6 口批次完成诊断。

### dispatch｜仅Dispatch

**B16：** 蓝区同URMA Dispatch诊断，718基础＋原生16p裁剪Host50f4＋公开批次/CQ退休writer3186354，SDK11e3d08；仅BS32/T0/C1/phase0，各侧30轮，非ABBA。原生实际15个六口通道；TileXR实际16六口＋32两口QP，Dispatch用QP0–14六口段，Combine仅区间外MTE准备。同首块MTE策略、容量1024/progress796。两侧清理确认；不替代32p、64p或未修改候选。[完整分布与配置](https://github.com/LingquLab/DeepGEMM-Ascend/blob/codex/pr3-tilexr-urma-dispatch/docs/megamoe/pr3-blue16-urma-dispatch-20261213.md)。

| 路径 / 样本组 | BS/rank | 原生 T0 / T1 P50（µs） | TileXR T0 / T1 P50（µs） | 差异 T0 / T1 |
| --- | --- | --- | --- | --- |
| P1 MTE/- | 32 | 50.657 / 54.768 | 49.828 / 54.959 | -1.63% / +0.35% |
| P2 MTE/- | 32 | 50.620 / 54.222 | 49.144 / 53.403 | -2.92% / -1.51% |
| B16 URMA/- | 32 | 186.312 / — | 197.486 / — | +6.00% / — |
| P1 MTE/- | 64 | 52.351 / 56.683 | 52.900 / 56.949 | +1.05% / +0.47% |
| P2 MTE/- | 64 | 52.647 / 56.618 | 52.437 / 57.150 | -0.40% / +0.94% |
| P1 MTE/- | 128 | 55.349 / 59.364 | 56.604 / 60.550 | +2.27% / +2.00% |
| P2 MTE/- | 128 | 55.687 / 60.387 | 55.753 / 59.943 | +0.12% / -0.74% |
| U URMA/- | 128 | 未配对 | 253.077 / 258.912 | — |
| P1 MTE/- | 256 | 75.040 / 76.712 | 65.357 / 70.242 | -12.90% / -8.43% |
| P2 MTE/- | 256 | 74.996 / 77.027 | 74.128 / 75.819 | -1.16% / -1.57% |
| P1 MTE/- | 512 | 129.737 / 131.922 | 110.950 / 113.845 | -14.48% / -13.70% |
| P2 MTE/- | 512 | 129.888 / 132.037 | 129.880 / 131.312 | -0.01% / -0.55% |
| P1 MTE/- | 1024 | 239.422 / 240.633 | 195.522 / 196.596 | -18.34% / -18.30% |
| P2 MTE/- | 1024 | 238.272 / 241.968 | 237.555 / 240.193 | -0.30% / -0.73% |

**备注** `P1`、`P2` 分别为 MTE、URMA6 准备组的双侧配对。`B16` 为蓝区 16p 双侧诊断，`U` 为 TileXR BS128 的 URMA Dispatch 抽样。

### no-combine｜Dispatch＋GMM

| 路径 / 样本组 | BS/rank | 原生 T0 / T1 P50（µs） | TileXR T0 / T1 P50（µs） | 差异 T0 / T1 |
| --- | --- | --- | --- | --- |
| P1 MTE/- | 32 | 184.913 / 186.619 | 183.895 / 186.734 | -0.55% / +0.06% |
| P2 MTE/- | 32 | 185.211 / 186.716 | 184.947 / 186.637 | -0.14% / -0.04% |
| P1 MTE/- | 64 | 185.895 / 188.459 | 186.007 / 188.331 | +0.06% / -0.07% |
| P2 MTE/- | 64 | 185.591 / 188.238 | 185.254 / 188.068 | -0.18% / -0.09% |
| P1 MTE/- | 128 | 189.871 / 192.791 | 189.530 / 192.981 | -0.18% / +0.10% |
| P2 MTE/- | 128 | 189.636 / 192.498 | 188.898 / 192.544 | -0.39% / +0.02% |
| P1 MTE/- | 256 | 210.957 / 216.134 | 211.394 / 216.974 | +0.21% / +0.39% |
| P2 MTE/- | 256 | 211.244 / 216.682 | 210.734 / 217.226 | -0.24% / +0.25% |
| P1 MTE/- | 512 | 318.494 / 322.315 | 317.274 / 322.218 | -0.38% / -0.03% |
| P2 MTE/- | 512 | 318.440 / 322.586 | 317.490 / 321.984 | -0.30% / -0.19% |
| P1 MTE/- | 1024 | 613.955 / 617.012 | 612.161 / 615.143 | -0.29% / -0.30% |
| P2 MTE/- | 1024 | 614.037 / 617.011 | 614.134 / 616.699 | +0.02% / -0.05% |

**备注** `P1`、`P2` 分别为 MTE、URMA6 准备组的双侧配对。

### no-dispatch-combine｜仅GMM

| 路径 / 样本组 | BS/rank | 原生 T0 / T1 P50（µs） | TileXR T0 / T1 P50（µs） | 差异 T0 / T1 |
| --- | --- | --- | --- | --- |
| P1 -/- | 32 | 181.668 / 184.582 | 181.407 / 184.623 | -0.14% / +0.02% |
| P2 -/- | 32 | 181.768 / 184.430 | 181.712 / 185.154 | -0.03% / +0.39% |
| P1 -/- | 64 | 184.086 / 187.105 | 183.985 / 187.166 | -0.05% / +0.03% |
| P2 -/- | 64 | 184.062 / 187.264 | 183.679 / 187.266 | -0.21% / +0.00% |
| P1 -/- | 128 | 190.168 / 193.524 | 189.501 / 193.284 | -0.35% / -0.12% |
| P2 -/- | 128 | 190.143 / 193.750 | 189.702 / 193.973 | -0.23% / +0.12% |
| P1 -/- | 256 | 209.232 / 222.722 | 209.564 / 223.877 | +0.16% / +0.52% |
| P2 -/- | 256 | 209.004 / 222.920 | 209.774 / 223.600 | +0.37% / +0.30% |
| P1 -/- | 512 | 316.414 / 319.992 | 316.154 / 319.577 | -0.08% / -0.13% |
| P2 -/- | 512 | 316.398 / 320.187 | 316.016 / 319.559 | -0.12% / -0.20% |
| P1 -/- | 1024 | 610.089 / 614.514 | 610.135 / 614.269 | +0.01% / -0.04% |
| P2 -/- | 1024 | 610.067 / 614.457 | 611.020 / 613.925 | +0.16% / -0.09% |

**备注** `P1`、`P2` 分别为 MTE、URMA6 准备组的双侧配对。`GMM` 为分组矩阵乘，`-/-` 表示两个通信阶段均关闭。

### no-dispatch｜GMM＋Combine

| 路径 / 样本组 | BS/rank | 原生 T0 / T1 P50（µs） | TileXR T0 / T1 P50（µs） | 差异 T0 / T1 |
| --- | --- | --- | --- | --- |
| P1 -/MTE | 32 | 188.664 / 190.901 | 187.583 / 190.544 | -0.57% / -0.19% |
| P2 -/URMA6 | 32 | 196.894 / 198.437 | 196.108 / 198.931 | -0.40% / +0.25% |
| P1 -/MTE | 64 | 187.779 / 193.168 | 189.725 / 192.815 | +1.04% / -0.18% |
| P2 -/URMA6 | 64 | 197.046 / 201.656 | 200.090 / 204.644 | +1.54% / +1.48% |
| P1 -/MTE | 128 | 192.065 / 199.141 | 194.551 / 198.932 | +1.29% / -0.10% |
| P2 -/URMA6 | 128 | 200.947 / 207.543 | 206.925 / 214.728 | +2.97% / +3.46% |
| P1 -/MTE | 256 | 218.475 / 229.095 | 217.751 / 233.847 | -0.33% / +2.07% |
| P2 -/URMA6 | 256 | 222.015 / 238.809 | 232.531 / 245.556 | +4.74% / +2.82% |
| P1 -/MTE | 512 | 338.256 / 342.927 | 337.774 / 342.532 | -0.14% / -0.12% |
| P2 -/URMA6 | 512 | 368.321 / 373.774 | 372.209 / 376.817 | +1.06% / +0.81% |
| P1 -/MTE | 1024 | 650.678 / 653.352 | 648.295 / 651.198 | -0.37% / -0.33% |
| P2 -/URMA6 | 1024 | 674.991 / 682.112 | 681.837 / 686.437 | +1.01% / +0.63% |

**备注** `P1`、`P2` 分别为 MTE、URMA6 准备组的双侧配对。`-/` 表示 Dispatch 阶段关闭。

### combine｜仅Combine

| 路径 / 样本组 | BS/rank | 原生 T0 / T1 P50（µs） | TileXR T0 / T1 P50（µs） | 差异 T0 / T1 |
| --- | --- | --- | --- | --- |
| P1 -/MTE | 32 | 31.063 / 42.447 | 30.319 / 42.325 | -2.40% / -0.29% |
| P2 -/URMA6 | 32 | 46.959 / 60.662 | 42.961 / 56.904 | -8.51% / -6.19% |
| P1 -/MTE | 64 | 32.078 / 44.482 | 32.366 / 46.505 | +0.90% / +4.55% |
| P2 -/URMA6 | 64 | 55.115 / 70.750 | 55.121 / 68.410 | +0.01% / -3.31% |
| P1 -/MTE | 128 | 49.182 / 54.449 | 48.615 / 54.542 | -1.15% / +0.17% |
| P2 -/URMA6 | 128 | 71.062 / 90.829 | 68.811 / 87.452 | -3.17% / -3.72% |
| P1 -/MTE | 256 | 88.368 / 90.067 | 86.590 / 89.062 | -2.01% / -1.12% |
| P2 -/URMA6 | 256 | 109.677 / 133.525 | 107.869 / 129.337 | -1.65% / -3.14% |
| P1 -/MTE | 512 | 165.655 / 166.583 | 162.319 / 164.944 | -2.01% / -0.98% |
| P2 -/URMA6 | 512 | 183.955 / 192.824 | 182.685 / 193.527 | -0.69% / +0.36% |
| P1 -/MTE | 1024 | 321.951 / 321.733 | 313.500 / 315.865 | -2.62% / -1.82% |
| P2 -/URMA6 | 1024 | 311.746 / 317.102 | 309.163 / 313.412 | -0.83% / -1.16% |

**备注** `P1`、`P2` 分别为 MTE、URMA6 准备组的双侧配对。`-/` 表示 Dispatch 阶段关闭。

### dispatch-combine｜Dispatch＋Combine

| 路径 / 样本组 | BS/rank | 原生 T0 / T1 P50（µs） | TileXR T0 / T1 P50（µs） | 差异 T0 / T1 |
| --- | --- | --- | --- | --- |
| P1 MTE/MTE | 32 | 77.569 / 77.275 | 77.057 / 77.020 | -0.66% / -0.33% |
| P2 MTE/URMA6 | 32 | 69.173 / 75.518 | 76.019 / 79.646 | +9.90% / +5.47% |
| P1 MTE/MTE | 64 | 80.560 / 80.630 | 80.376 / 80.730 | -0.23% / +0.12% |
| P2 MTE/URMA6 | 64 | 76.957 / 82.640 | 82.425 / 87.768 | +7.10% / +6.21% |
| P1 MTE/MTE | 128 | 91.378 / 91.619 | 89.579 / 90.869 | -1.97% / -0.82% |
| P2 MTE/URMA6 | 128 | 92.668 / 98.323 | 101.366 / 104.569 | +9.39% / +6.35% |
| P1 MTE/MTE | 256 | 145.748 / 145.726 | 138.744 / 141.067 | -4.81% / -3.20% |
| P2 MTE/URMA6 | 256 | 140.730 / 150.890 | 144.579 / 152.604 | +2.74% / +1.14% |
| P1 MTE/MTE | 512 | 270.889 / 272.164 | 257.109 / 259.087 | -5.09% / -4.80% |
| P2 MTE/URMA6 | 512 | 251.156 / 254.243 | 256.354 / 260.057 | +2.07% / +2.29% |
| P1 MTE/MTE | 1024 | 527.390 / 528.609 | 495.613 / 498.742 | -6.03% / -5.65% |
| P2 MTE/URMA6 | 1024 | 473.431 / 476.992 | 478.751 / 482.586 | +1.12% / +1.17% |

**备注** `P1`、`P2` 分别为 MTE、URMA6 准备组的双侧配对。

<details>
<summary>16p配置、能力、历史修复和失败边界</summary>

**原生16p full对照：** 已补HCCL/Hcomm与TileXR同候选配对数据，已完成配置与待测项分别标注；[完整报告](https://github.com/LingquLab/DeepGEMM-Ascend/blob/codex/pr3-ep8-urma63/docs/megamoe/pr6-native16-urma-full-20261212.md)。

### 当前验证状态

设备代码20f89ab修复无GMM调用的progress清理竞态；19项CPU、6组设备头检查及16p代表回归通过。两侧正式驱动不带watchdog，诊断组整体排除，不挑样本。原失败与修复证据见[非full报告](https://github.com/LingquLab/DeepGEMM-Ascend/blob/codex/pr3-tilexr-urma-dispatch/docs/megamoe/pr3-modes-fixed-16p-20261211.md)。

full正式性能固定74c0eca：三套同算法ABBA每侧每case60轮，另有两套URMA Dispatch参考各每case60轮；20f89ab不改变含GMM的full清理路径。原生16p无URMA Dispatch，不将不同Dispatch算法的差异称为纯后端开销。clock every不支持、不启用、不测试。

非full正式配对已严格验收 **12/12** 项（六模式×MTE/URMA6，每侧六BS×T0/T1/C1、每case30正式轮）。原生no-dispatch为PR1原API，其余五模式为新增原生融合裁剪；URMA6配置仍为MTE Dispatch，关闭Combine时仅区间外准备使用policy。

三profile各24case能力抽样已验收：七模式BS128/T0/T1/C1/phase1、四核心模式BS32/T0/T1/C0、full auto两档和timer-warmups3。原始URMA trace另经5349fac严格排除表重验；设备仍为20f89ab。未覆盖组合不扩大为已测试，clock every不支持、不测试。详见[能力抽样报告](https://github.com/LingquLab/DeepGEMM-Ascend/blob/codex/pr3-tilexr-urma-dispatch/docs/megamoe/pr3-capabilities-16p-20261212.md)。

#### 配置与来源：修复后full三套同算法对照均通过

代码74c0eca，原生727d369；22/23双机各0–7。MTE/MTE、MTE Dispatch＋URMA6、MTE Dispatch＋URMA6+2，各六BS×timer0/1、clock1/at-first，ABBA四组，双方每case60轮；69120个正式rank耗时样本，实际端口、clock、trace和跨后端输出SHA均验收通过。


单位µs，每轮16rank最慢值的P50。共同模型、input/AIV/peer口径见下方；本轮timer0/1均测、phase0、clock1、10预热＋30正式/组。严格保持三套配置各自的端口及AIV映射。其他未完成模式不扩大通过范围，clock every不测试。完整分布和timer增量见[正式报告](https://github.com/LingquLab/DeepGEMM-Ascend/blob/codex/pr3-tilexr-urma-dispatch/docs/megamoe/pr3-full-fixed-16p-20261211.md)。

### 当前修复与验收状态

先发布代码和已有数据，再开始新的实机回归。已将两轮诊断验证的端口与完成协议修复接入PR3：批次末尾有序CQE、匹配的完成计数与SQ frontier回收；MTE/URMA Dispatch均可使用该Combine队列适配。28项Python CPU、C++QP排列和四项设备头编译检查通过，74c0eca五项16p full冒烟通过；full五套配置完成，六种裁剪模式继续补测，PR保持Draft。

`--urma-ports auto/6/6+2`使用显式命令行参数。TileXR端口auto在EP16选择6口、EP64选择6+2；6+2按原生rank/AIV选择映射24个6口与8个2口发送角色，每个AIV的QP唯一。`--combine-policy auto`继续调用原形状策略，不固定URMA v0。

创建域时调用SDK接口核对实际生效的QP配置，结果记录端口与完成协议，验收拒绝不匹配数据。旧Host扩展在创建URMA域前报错，要求重建协议版本2的当前Host库。TileXR控制和校验复用同域Host bootstrap，不初始化Torch process group；原生保留HCCL。clock every继续暂不支持、不启用、不测试。

#### 配置与来源：已有诊断数据：不等同于新候选正式回归

D1/D2/D3来自两轮TileXR诊断；D0为此前727d369原生参考，未在诊断窗口同时重跑。已分为单侧行，不计算原生对TileXR百分比。单位µs，每轮16rank取最大耗时，再统计每配置60轮的P50。


诊断配置：177.31.22.1/177.31.23.1各0–7，共16rank，full、MTE Dispatch＋URMA v0 Combine，H5120/I2304、E384/topk6/shared1、LL1、balanced、clamp10、容量1024；FP8输入/SF、routed FP4/shared FP8权重、BF16输出；timer1、clock1/at-first、lead200000µs、phase0，10预热＋30正式。stream event在JIT与clock校准后开始，覆盖最终Host提交及kernel，准备与校验在区间外。

通信：input5280B/token、元数据另72B，Combine10240B/route；每rank64AIV，最多32个发送角色，实际活跃lane未采集。每rank15peer，120卡对/240方向，其中跨机64卡对/128方向；逻辑双向发起，瞬时并发及每peer带宽未采集。CCU payload、Loop/MS/bank不适用。八组退出0、输出指纹匹配原生、前后16卡idle；归档约1.69GiB，共享盘剩余约283TiB。

- [两项原因、单变量分布及源码位置](https://github.com/LingquLab/DeepGEMM-Ascend/blob/codex/pr3-tilexr-urma-dispatch/docs/megamoe/pr3-perf-diagnosis-20261211.md)
- [修复前六BS×timer0/1同路径正式数据](https://github.com/LingquLab/DeepGEMM-Ascend/blob/codex/pr3-tilexr-urma-dispatch/docs/megamoe/pr3-16p-mte-urma-full-20261211.md)
- [此前TileXR双URMA单侧记录及边界](https://github.com/LingquLab/DeepGEMM-Ascend/blob/codex/pr3-tilexr-urma-dispatch/docs/megamoe/pr3-16p-urma-full-20261211.md)
- [双机16p README](https://github.com/LingquLab/DeepGEMM-Ascend/blob/codex/pr3-tilexr-urma-dispatch/docs/pr3/README.md)

### URMA Dispatch额外full已完成

74c0eca的URMA Dispatch＋MTE Combine、URMA Dispatch＋URMA6两套六BS×T0/T1/C1各两组、每case60轮均通过，原生参考输出SHA一致、端口/clock/trace/资源收尾验收通过。原生16p无同Dispatch算法旧入口，差异仅作路径参考，详见[完整正式报告](https://github.com/LingquLab/DeepGEMM-Ascend/blob/codex/pr3-tilexr-urma-dispatch/docs/megamoe/pr3-full-fixed-16p-20261211.md)。

### 能力矩阵

仅按“原生旧入口 / TileXR”分列，MTE/URMA是参数组合。TileXR列中，**当前候选已实机验证**加粗，*已实现但未完成当前匹配实测*使用斜体；不支持保持普通字体。历史记录单列说明，不能代替新入口的验证。

本轮URMA6准备配置的dispatch曾在BS256/T0基础正确性的ring容量检查中间歇失败，后续两轮诊断未复现，根因尚未闭环；该失败组排除正式性能，保留原回执并整组重采。详见[失败与复现边界](https://github.com/LingquLab/DeepGEMM-Ascend/blob/codex/pr3-tilexr-urma-dispatch/docs/megamoe/pr3-modes-fixed-16p-20261211.md#dispatch--urma6准备配置的间歇容量检查失败)。单元格通过仅覆盖所列有限用例，不表示已证明长期稳定。

当前修正`20f89ab`针对无GMM调用的块数清理竞态：所有AIC在会合前缓存清理范围，之后core 0才可清零共享块数。**原失败BS512/T0、BS512/T1及full BS128/T0均完成16p三轮基础校验和10预热＋30正式，progress归零、原生参考SHA及前后空闲检查通过**；六BS正式配对已严格验收12/12项，计划内配对已结束。下方`74c0eca`的full正式数据和既有局部通过记录保留固定版本范围，不能代替新候选的全矩阵回归。此前输入缓存和发布协议试验均已撤回；不将原生新增裁剪失败等同于PR1已有full旧API失败。

性能差距已通过[端口与完成协议两轮16p对照定位](https://github.com/LingquLab/DeepGEMM-Ascend/blob/codex/pr3-tilexr-urma-dispatch/docs/megamoe/pr3-perf-diagnosis-20261211.md)。代码现已接入匹配端口及批次末尾CQE/SQ frontier回收，先发布再做实机回归。28项Python CPU、C++QP排列与4项设备头编译检查通过；74c0eca五项16p full冒烟通过，MTE/MTE、URMA6、URMA6+2三套正式ABBA已完成。full行已更新为三套修复后数据，其他行历史范围不扩为新代码全矩阵通过。

修复后full已完成三套同算法ABBA对照，以及URMA Dispatch＋MTE/URMA6两套各两组正式采样，均六BS×T0/T1/C1。原生16p无URMA Dispatch，后两套只作不同Dispatch算法参考。此前未修复版本的[同MTE Dispatch诊断](https://github.com/LingquLab/DeepGEMM-Ascend/blob/codex/pr3-tilexr-urma-dispatch/docs/megamoe/pr3-16p-mte-urma-full-20261211.md)与[不同Dispatch诊断](https://github.com/LingquLab/DeepGEMM-Ascend/blob/codex/pr3-tilexr-urma-dispatch/docs/megamoe/pr3-16p-urma-full-20261211.md)保留历史范围，不替代本轮数据。

此前在a5-31-22（177.31.22.1）和a5-31-23（177.31.23.1）各0–7、共16p，完成当前七项控制隔离与参考校验用例后，按用户要求停止测试。七项数值/控制来源验收通过；六项原控制器通过，第七项测试体退出0、独立资源后查安全，但原即时后查失败回执保留。该组用于功能调试，不纳正式性能对照，见[本组验证记录](https://github.com/LingquLab/DeepGEMM-Ascend/blob/codex/pr3-tilexr-urma-dispatch/docs/pr3/validation-16p-control.md)。

### 算子模式

下方各模式性能小表并列原生、TileXR绝对耗时与百分比，均来自同一批已验收样本；每列的T0/T1为timer0/1，单位µs。每轮取 16 rank 中最慢值，再统计 P50；full 每侧60轮，非full每侧30轮。clock1/at-first、10轮预热、phase0，BS均为每rank token数；不能将两个单元格的T0/T1当作不同后端。原生新增裁剪的标注保留，不将其称为已有旧API。

共同配置为22/23各0–7，H5120/I2304、E384/topk6/shared1、clamp10、LL1、balanced、BF16输出、FP8输入/SF与routed FP4/shared FP8权重，最大分配容量1024。计时为选中融合launch的stream event，准备、校验、JIT和clock校准在区间外。input5280B/token、另72B元数据；Combine10240B/route。每卡32AIC/64AIV，最多32个Combine发送角色，实际活跃lane未采集；通信模式每rank15peer、120无向卡对/240方向，其中跨机64对/128方向，逻辑双向、瞬时并发和每peer带宽未采集。仅GMM的被测区间无通信payload；CCU payload、Loop/MS/bank不适用。完整极值、P95、rank极差和失败边界保留在各行链接的报告中。

| 能力/参数 | 原生旧入口 | TileXR | 性能明细 |
| --- | --- | --- | --- |
| `full` | **PR1 MTE Dispatch下MTE/MTE、URMA6、URMA6+2三套六BS/T0/T1/C1各60轮通过** | **修复版同三套配置全部通过，跨后端逐rank SHA一致**；**URMA Dispatch＋MTE/URMA6两套full六BS×T0/T1/C1、每case60轮通过**（原生16p无同Dispatch算法基线） | [绝对耗时与差异](https://github.com/LingquLab/DeepGEMM-Ascend/blob/codex/pr3-tilexr-urma-dispatch/docs/megamoe-capabilities.md#full-性能) |
| `dispatch` | **新增原生融合阶段裁剪；非已有旧API**；原DeepEP通信API另计；已完成MTE、URMA6配对 | **MTE、URMA6六BS×T0/T1/C1，每case30轮，正确性、timer/clock及收尾验收通过**；**另有URMA Dispatch：BS128/T0/T1/C1/phase1各30轮通过**；*其余BS纯URMA Dispatch未测* | [绝对耗时与差异](https://github.com/LingquLab/DeepGEMM-Ascend/blob/codex/pr3-tilexr-urma-dispatch/docs/megamoe-capabilities.md#dispatch-性能) |
| `combine` | **新增原生融合阶段裁剪；非已有旧API**；原DeepEP通信API另计；已完成MTE、URMA6配对 | **MTE、URMA6六BS×T0/T1/C1，每case30轮，正确性、timer/clock及收尾验收通过** | [绝对耗时与差异](https://github.com/LingquLab/DeepGEMM-Ascend/blob/codex/pr3-tilexr-urma-dispatch/docs/megamoe-capabilities.md#combine-性能) |
| `no-combine` | **新增原生融合阶段裁剪；非已有旧API**；已完成MTE、URMA6配对 | **MTE、URMA6六BS×T0/T1/C1，每case30轮，正确性、timer/clock及收尾验收通过** | [绝对耗时与差异](https://github.com/LingquLab/DeepGEMM-Ascend/blob/codex/pr3-tilexr-urma-dispatch/docs/megamoe-capabilities.md#no-combine-性能) |
| `no-dispatch` | **PR1原no-dispatch冻结重放API**；已完成MTE、URMA6配对 | **MTE、URMA6六BS×T0/T1/C1，每case30轮，正确性、timer/clock及收尾验收通过** | [绝对耗时与差异](https://github.com/LingquLab/DeepGEMM-Ascend/blob/codex/pr3-tilexr-urma-dispatch/docs/megamoe-capabilities.md#no-dispatch-性能) |
| `dispatch-combine` | **新增原生融合阶段裁剪；非已有旧API**；原DeepEP通信API另计；已完成MTE、URMA6配对 | **MTE、URMA6六BS×T0/T1/C1，每case30轮，正确性、timer/clock及收尾验收通过** | [绝对耗时与差异](https://github.com/LingquLab/DeepGEMM-Ascend/blob/codex/pr3-tilexr-urma-dispatch/docs/megamoe-capabilities.md#dispatch-combine-性能) |
| `no-dispatch-combine` | **新增原生融合阶段裁剪；非已有旧API**；已完成MTE、URMA6配对 | **MTE、URMA6六BS×T0/T1/C1，每case30轮，正确性、timer/clock及收尾验收通过** | [绝对耗时与差异](https://github.com/LingquLab/DeepGEMM-Ascend/blob/codex/pr3-tilexr-urma-dispatch/docs/megamoe-capabilities.md#no-dispatch-combine-性能) |
| `baseline`非融合八步 | 原有DeepEP/GMM入口保留 | 不支持 | 不适用 |

**备注** `BS` 为每 rank 的批大小。`API` 为编程接口，`SHA` 为摘要指纹。

历史五组参数×七模式共35组合、各16rank×三轮的记录保留；本轮控制与参考实现已变，不能将历史结果扩为当前全矩阵通过。

### 各模式性能明细

**路径图例：** `Dispatch/Combine`只表示被测mode实际执行的通信引擎。关闭的阶段一律记为`-`：`no-dispatch`为`-/MTE`或`-/URMA6`，`no-combine`为`MTE/-`，仅GMM为`-/-`，纯dispatch为`MTE/-`或`URMA/-`。样本组P1/P2分别对应原报告中MTE组、URMA6组的区间外参考准备与采样批次，仅用于区分既有数据，不表示被裁阶段仍在通信。区间外准备、clock与控制校验另计。

以下均引用已有验收记录，不新增或替换样本。PR3双机16p与PR6单机8p分开列出，开关和轮数按各段说明，不能跨段混用。每行列出timer0/1两种配置的P50绝对耗时与差异，单位µs，正差表示TileXR更慢。full为原生旧API；no-dispatch为PR1冻结重放API；其余五模式为新增原生融合裁剪。

#### 配置与来源：full 性能


[完整分布、P95、rank极差及验证边界](https://github.com/LingquLab/DeepGEMM-Ascend/blob/codex/pr3-tilexr-urma-dispatch/docs/megamoe/pr3-full-fixed-16p-20261211.md)。

#### 配置与来源：URMA Dispatch full：原生通信域与TileXR对照（EP16，PR6扩展）

**对应样本组补齐了原生HCCL/Hcomm通信域的16p URMA Dispatch full，与TileXR使用同一候选ca648eb对照。** Native API的EP16规模校验、双URMA和timer入口在PR6扩展中开放，不是把PR1已有旧API重新命名为URMA基线。两侧保留相同融合调度及首块MTE策略；下方数值与旧74c0eca单侧记录分开，不混用候选。

22/23各0–7，full，BS32–1024，H5120/I2304、E384/topk6/shared1、clamp10、LL1、balanced、BF16输出，最大分配1024。T0/T1分别为timer0/1，C1/at-first、lead200000µs、phase0，四组ABBA各10预热＋30正式，每侧60轮；NPU stream event取每轮16rank最慢耗时后统计P50。准备、建域、JIT、clock校准和校验在event外。上方同模式表仅列已完成整套ABBA的配置，正确性、独立原生输出参考、端口、timer/clock及纳入统计组的前后16卡idle均通过。


正数表示TileXR更慢；这是full时延差，不是单独建域成本或纯Dispatch带宽。组间曾等待外部资源锁，组P50与完整尾部均保留；未锁频/采功耗，不能将全部差异归因于通信域。input5280B/token＋72B元数据，Combine10240B/route；32AIC/64AIV、最多32个Combine发送角色，实际活跃lane未采。Dispatch每rank15peer、全局120卡对/240方向；URMA Combine跨机8peer/rank、64卡对/128方向，同机仍MTE；逻辑双向，瞬时并发及每peer带宽未采，CCU payload、Loop/MS/bank不适用。

[新候选完整P95/极值、组间漂移、计时边界与归档](https://github.com/LingquLab/DeepGEMM-Ascend/blob/codex/pr3-ep8-urma63/docs/megamoe/pr6-native16-urma-full-20261212.md)。旧PR3 74c0eca的URMA Dispatch单侧结果保留在[历史full报告](https://github.com/LingquLab/DeepGEMM-Ascend/blob/codex/pr3-tilexr-urma-dispatch/docs/megamoe/pr3-full-fixed-16p-20261211.md)，不当作本轮原生配对。

URMA/MTE当前仅完成BS32/T0冒烟，六BS正式配对尚未完成：首次原生组在HCCL预热阶段报AICPU初始化异常，尚未进入full；保留原回执并继续诊断，不把该配置标为正式性能通过。

#### 配置与来源：dispatch 性能


[完整分布、P95、rank极差及验证边界](https://github.com/LingquLab/DeepGEMM-Ascend/blob/codex/pr3-tilexr-urma-dispatch/docs/megamoe/pr3-modes-fixed-16p-20261211.md)。

#### 配置与来源：URMA Dispatch：纯dispatch能力抽样（PR3，EP16）

以下确实只执行URMA Dispatch，被测launch不执行Combine；URMA Combine策略只用于区间外准备。BS128、T0/T1/C1、phase1、每case16rank×30正式轮，代码20f89ab；模型和event口径同EP16能力抽样。原生16p本次仅补full，尚无纯dispatch同算法入口和配对，因此本行没有原生配对百分比，其他五档BS的纯URMA Dispatch尚未补测。


[纯URMA Dispatch及其余七模式的能力抽样证据](https://github.com/LingquLab/DeepGEMM-Ascend/blob/codex/pr3-tilexr-urma-dispatch/docs/megamoe/pr3-capabilities-16p-20261212.md)。

#### 配置与来源：combine 性能


[完整分布、P95、rank极差及验证边界](https://github.com/LingquLab/DeepGEMM-Ascend/blob/codex/pr3-tilexr-urma-dispatch/docs/megamoe/pr3-modes-fixed-16p-20261211.md)。

#### 配置与来源：no-combine 性能


[完整分布、P95、rank极差及验证边界](https://github.com/LingquLab/DeepGEMM-Ascend/blob/codex/pr3-tilexr-urma-dispatch/docs/megamoe/pr3-modes-fixed-16p-20261211.md)。

#### 配置与来源：no-dispatch 性能


[完整分布、P95、rank极差及验证边界](https://github.com/LingquLab/DeepGEMM-Ascend/blob/codex/pr3-tilexr-urma-dispatch/docs/megamoe/pr3-modes-fixed-16p-20261211.md)。

#### 配置与来源：dispatch-combine 性能


[完整分布、P95、rank极差及验证边界](https://github.com/LingquLab/DeepGEMM-Ascend/blob/codex/pr3-tilexr-urma-dispatch/docs/megamoe/pr3-modes-fixed-16p-20261211.md)。

#### 配置与来源：no-dispatch-combine 性能


[完整分布、P95、rank极差及验证边界](https://github.com/LingquLab/DeepGEMM-Ascend/blob/codex/pr3-tilexr-urma-dispatch/docs/megamoe/pr3-modes-fixed-16p-20261211.md)。

### 通信及模型参数

| 能力/参数 | 原生旧入口 | TileXR |
| --- | --- | --- |
| 默认MTE Dispatch＋MTE Combine | 原生kernel保留 | **full六BS/T0/T1/C1正式通过**；**非full已完成：no-combine、no-dispatch、no-dispatch-combine、dispatch、combine、dispatch-combine**；其余按模式行标注 |
| MTE Dispatch＋`--combine-policy urma-v0` | **PR1 full六BS/T0/T1、clock1已测** | **原MTE融合调度＋TileXR shared-QP Combine，EP16 full六BS/T0/T1、clock1已测**；*其他模式与EP64已实现未测* |
| `--dispatch-urma-write` | 原生EP64实验入口保留；**PR6新增EP16 full与TileXR同候选ABBA通过**，不冒充PR1已有旧API | **TileXR持有队列和注册的URMA WRITE Dispatch：full六BS/T0/T1/C1、七模式BS128/T0/T1/C1/phase1通过**；其他BS的非full URMA Dispatch未测 |
| URMA Dispatch＋MTE Combine（`URMA/MTE`） | **PR6原生16p BS32/T0冒烟通过**；*六BS正式配对未完成，HCCL预热异常诊断中* | **full六BS×T0/T1/C1各60轮通过**；auto的BS32/T0、BS512/T1/C1各30轮能力抽样通过 |
| URMA Dispatch＋URMA Combine（`URMA/URMA6`） | **PR6扩展：原生16p full六BS×T0/T1/C1同算法ABBA通过** | **full六BS×T0/T1/C1各60轮通过**；**七模式BS128/T0/T1/C1/phase1能力抽样通过**，被裁阶段不实际执行 |
| 纯URMA Dispatch（`URMA/-`） | 本轮原生16p仅补full；纯dispatch未配对 | **dispatch模式BS128/T0/T1/C1/phase1各30轮通过**；*其余五BS未测* |
| `--combine-policy mte` | 原逻辑保留 | **MTE Dispatch七模式六BS/T0/T1/C1配对通过；URMA Dispatch的full六BS/T0/T1/C1通过**；URMA Dispatch其余模式＋MTE Combine组合未测 |
| `--combine-policy urma-v0` | 原full/no-dispatch保留Hcomm队列；新增裁剪另计 | **MTE Dispatch七模式六BS/T0/T1/C1、URMA Dispatch七模式BS128/T0/T1/C1/phase1通过**；关闭Combine时policy仅在区间外准备使用 |
| `--combine-policy auto` | 原EP/形状策略保留 | **三profile的full BS32/T0、BS512/T1、C1通过，EP16按原策略选择MTE Combine，不固定URMA** |
| 关闭通信阶段时的policy | 新增裁剪也跳过相应阶段 | **关闭的阶段不在被测kernel发送payload**；准备、验证与clock仍可在event外通信 |
| `--urma-ports auto/6/6+2` | **full显式6/6+2六BS/T0/T1/C1正式通过**，原生auto逻辑保留 | **full显式6/6+2六BS/T0/T1/C1正式通过；EP16 auto端口6的BS32/T0冒烟通过**；*no-dispatch显式覆盖、EP64未测；auto后端策略未改* |
| POD Union/V5 | 原full已有范围 | 不支持；不将原策略选中的V5静默降级为v0 |
| EP8/16/64 | 原full/no-dispatch保留原有支持范围 | **EP16保留上述有限用例实测**；*EP8 MTE和EP64 MTE/URMA已按实际rank数适配，CPU检查通过，C++/设备编译及实机未测*；不支持EP8 URMA Dispatch |
| EP32、LL0、RMSNorm/FP32输出 | 原full/no-dispatch保留原有支持范围 | 不支持；统一阶段入口仍限定LL1、BF16 |
| H5120/I2304、E384/topk6/shared1、clamp10、balanced | 原入口保留 | **本轮七项用例均采用该配置** |
| BS32～1024 | 原有范围保留 | **full五套配置及以下非full六BS×T0/T1/C1配对通过：MTE：no-combine、no-dispatch、no-dispatch-combine、dispatch、combine、dispatch-combine；URMA6：no-combine、no-dispatch、no-dispatch-combine、dispatch、combine、dispatch-combine**；其他未完成组合不扩大范围 |
| uniform/skew及其他合法模型配置 | 原有入口按原约束处理 | *接口已实现，本轮未测；裁剪仍须满足ring容量guard* |

**备注** `EP` 为专家并行规模，`LL0` 为关闭低延迟模式。`URMA6`、`URMA6+2` 为六口、六口加两口配置。

### timer、clock、phase trace与计时

| 能力/参数 | 原生旧入口 | TileXR |
| --- | --- | --- |
| `--timer 0` | 原full/no-dispatch及新增融合裁剪可独立开关；原DeepEP通信API不提供融合GM timer | **full五套配置与上述已完成非full配对通过**；*其他组合按模式行继续补测* |
| `--timer 1` | 原full/no-dispatch及新增融合裁剪可独立开关；原DeepEP通信API不提供融合GM timer | **full五套配置与上述已完成非full配对通过**；*其他组合按模式行继续补测* |
| timer CSV/Perfetto JSON | 原v4协议保留 | **full五套配置、已完成非full配对的T1逐rank文件已核验非空并解码**；*其他路径未测* |
| `--timer-warmups` | 普通launcher/worker可配置，默认10；受限快照仅默认值 | **默认10及三profile抽样值3均已测，后者trace_launch=4；正式仍10预热＋30轮** |
| `--clock-align 0` | 保留原有行为 | **MTE/URMA Dispatch下full、no-dispatch、no-combine、仅GMM，BS32×T0/T1均通过**；其他组合未测 |
| `--clock-align 1` | 原生HCCL路径保留 | **full五套配置与上述已完成非full配对通过，全rank共同参考已核对；同域Host bootstrap及借用mailbox校准** |
| `--align-mode at-first` | 每轮首个被测launch前对齐 | **本轮融合首launch对齐通过** |
| `--align-mode every` | 暂不支持，入口禁用 | 暂不支持；不启用、不测试，等待用户后续明确开放，不列入补测计划 |
| `--dispatch-phase-trace` | **新增原生MTE融合入口七模式BS128/T0/T1/C1通过**；未修改PR1普通旧入口不提供 | **MTE/URMA七模式BS128/T0/T1/C1通过，逐rank96lane、无丢失及阶段排除验收；T0为独立trace捕获**；MTE投影与URMA细分事件不同粒度 |
| clock开启后的trace坐标 | 原timer支持rank0映射 | **上述T1/C1用例通过，原始cycle保留rank-local并附rank0映射** |
| `--measure-timer` | 原full/no-dispatch默认为task PMU，本轮使用共同event包装；新增裁剪为event；DeepEP通信API保留step event | **full五套六BS/T0/T1每case60轮，以及已完成非full配对每case30轮event通过**；*其他组合未测* |
| `--measure-combine` | **原full/no-dispatch及新增combine/dispatch-combine已测**；需T1和measure-timer | **full、no-dispatch、combine、dispatch-combine的T1逐轮包络已测；MTE/URMA抽样通过**；包含等待和重叠，非纯传输 |
| `--profile-timer`、msprof kernel CSV | 原入口保留 | 不支持 |

**备注** `T0/T1` 为内部打点关闭、开启，`C0/C1` 为时钟对齐关闭、开启。`CSV`、`JSON` 为记录导出格式。

计时区间只包选中的融合launch及最终Host提交间隙；full准备、恢复/清毒、JIT、clock校准/sleep、组合参考和结果核对在event外。stream event不能与task PMU混用。无Combine阶段在每轮检查后经控制通道汇合，随后才允许复用源输入与fast metadata。

MTE phase使用真实v4事件/cycle、1000起的独立ID及名称字典、按记录数分配；原timer溢出拒绝导出。timer0的临时phase缓冲仅用于独立捕获，正式采样仍传空timer；CPU隔离检查通过，七模式BS128/T0/T1/C1实机组合已通过，详见[能力抽样](https://github.com/LingquLab/DeepGEMM-Ascend/blob/codex/pr3-tilexr-urma-dispatch/docs/megamoe/pr3-capabilities-16p-20261212.md)。

### 验证与停止状态

本次隔离前，Gloo/Store混用、唯一端口以及只替换clock的候选都出现过间歇Gloo异常。统一入口现在将测试计数、barrier和参考交换也隔离到TileXR Host或HCCL，未改算子kernel。当前有限用例通过不等于已定位旧Gloo根因，也不证明任意长序列稳定性。

原生旧DeepEP三通信API、历史35个基础组合和旧MTE60轮数据均保留原范围。no-combine跨轮不一致已定位为无GMM调用的progress清理竞态，并由20f89ab修复；当前组合参考使用真实送达值和最终输出，不把临时区末态当作正确结果。

本轮NPU测试已结束并停止后续启动：六种非full模式12/12配对、三profile共72/72能力抽样均已严格验收。每组退出与收尾通过，最终两机各8卡idle，无本轮PID、监听或持锁；源码、Host产物、两机JIT、SDK头文件/实际库及日志/results已归档。原间歇ring失败继续保留，未宣称根因已关闭或长期稳定。未覆盖参数继续按单元格标注；clock every不支持、不测试。

- [本组16p验证记录](https://github.com/LingquLab/DeepGEMM-Ascend/blob/codex/pr3-tilexr-urma-dispatch/docs/pr3/validation-16p-control.md)
- [双机16p README](https://github.com/LingquLab/DeepGEMM-Ascend/blob/codex/pr3-tilexr-urma-dispatch/docs/pr3/README.md)
- [历史性能与本轮边界](https://github.com/LingquLab/DeepGEMM-Ascend/blob/codex/pr3-tilexr-urma-dispatch/docs/megamoe/pr1-pr3-16p-comparison.md)
- [阶段实现与参考机制](https://github.com/LingquLab/DeepGEMM-Ascend/blob/codex/pr3-tilexr-urma-dispatch/docs/tilexr-dispatch.md)

[本轮能力抽样详细数据与范围](https://github.com/LingquLab/DeepGEMM-Ascend/blob/codex/pr3-tilexr-urma-dispatch/docs/megamoe/pr3-capabilities-16p-20261212.md)。

</details>
