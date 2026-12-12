# PR3 双机16p能力抽样验收

设备源码固定`20f89ab59286f58e85fcc170ba7f13ae2b44d1b7`；原始URMA trace另以`5349fac`排除表重新验收。测试机器为a5-31-22（177.31.22.1）和a5-31-23（177.31.23.1），各0–7。三profile各24case，合计72case、每case16rank×30正式，共34,560个正式rank样本。

## 覆盖范围

本轮实际入口为固定guard_context_worker.py调用仓库tests/megamoe_tilexr_dispatch.test，再提交_C.fp8_fp4_mega_moe；参数与下表逐case对应。异常上下文仅在Domain退出的ring错误分支采集，成功计时窗口不新增操作。

- 七个op-mode：BS128、timer0/1、clock1、phase1；三profile均检查真实执行阶段、输出参考、trace完整性和被裁阶段缺席。
- full、no-dispatch、no-combine、no-dispatch-combine：BS32、timer0/1、clock0、phase0；验证clock与timer独立。
- full auto：BS32/timer0及BS512/timer1、clock1；EP16仍按原策略选MTE Combine，不固定URMA。TileXR URMA profile的这两项为URMA Dispatch＋MTE Combine。
- T1使用timer-warmups=3，trace_launch=4；正式采样仍10预热＋30正式。T0 phase捕获使用独立缓冲，正式T0采样不打开GM timer。
- MTE phase为真实原生v4事件的native_gm_timer_projection；URMA为urma_device_phase，两者事件粒度不同。每rank核对96lane、complete=true、dropped=0、原始.npy与元数据相符。
- 无GMM调用核对progress/count退休为0；含GMM核对冻结参考SHA，无GMM使用per-route-ones。full/no-combine/仅GMM的准备和参考在计时区间外。原生profile为PR3新增融合入口，不冒充未修改PR1已有API。
- 双端退出0、无强杀、收尾确认；各组前后16卡idle。TileXR同域Host bootstrap，原生HCCL；clock every不支持、不启用、不测试。

公共模型：H5120/I2304、E384/topk6/shared1、LL1、balanced、最大分配容量1024、每case布局容量=BS、clamp10，FP8输入/SF、routed FP4/shared FP8权重、BF16输出，无RMSNorm。input5280B/token＋72B元数据，Combine10240B/route；32AIC/64AIV，最多32发送角色，实际活跃lane未采。含通信阶段的16rank为15peer/rank、120无向对/240方向，跨机64对/128方向，逻辑双向；瞬时并发及每peer带宽未采。仅GMM被测区间无通信，区间外准备仍有通信。CCU payload/Loop/MS/bank不适用。

## 能力抽样耗时

统一NPU stream event，仅包选中融合launch及最终Host提交间隙；JIT、clock校准/sleep、准备和校验在区间外。每轮取16rank最慢值，再统计30轮。以下为能力抽样，不替代六BS正式配对或full ABBA。

| 配置 | op-mode | BS | timer/clock/phase | Combine策略 | 最慢rank Min / P50 / P95 / Max（µs） | 同轮rank极差P50（µs） |
| --- | --- | ---: | --- | --- | --- | ---: |
| 新增原生MTE融合入口 | full | 512 | 1/1/0 | auto | 344.759 / 345.512 / 351.441 / 354.162 | 1.853 |
| 新增原生MTE融合入口 | full | 32 | 0/1/0 | auto | 185.583 / 186.843 / 189.141 / 190.500 | 1.493 |
| 新增原生MTE融合入口 | no-dispatch-combine | 32 | 1/0/0 | mte | 207.603 / 209.271 / 213.244 / 237.213 | 8.498 |
| 新增原生MTE融合入口 | no-dispatch-combine | 32 | 0/0/0 | mte | 205.236 / 206.597 / 213.448 / 1861.028 | 8.551 |
| 新增原生MTE融合入口 | no-combine | 32 | 1/0/0 | mte | 225.299 / 232.089 / 237.967 / 243.017 | 24.004 |
| 新增原生MTE融合入口 | no-combine | 32 | 0/0/0 | mte | 221.169 / 226.653 / 236.043 / 238.779 | 21.251 |
| 新增原生MTE融合入口 | no-dispatch | 32 | 1/0/0 | mte | 231.189 / 238.366 / 248.713 / 279.932 | 29.567 |
| 新增原生MTE融合入口 | no-dispatch | 32 | 0/0/0 | mte | 227.345 / 236.480 / 256.703 / 335.632 | 30.417 |
| 新增原生MTE融合入口 | full | 32 | 1/0/0 | mte | 221.609 / 234.237 / 282.519 / 290.271 | 25.076 |
| 新增原生MTE融合入口 | full | 32 | 0/0/0 | mte | 214.098 / 226.801 / 240.811 / 251.728 | 22.674 |
| 新增原生MTE融合入口 | no-dispatch-combine | 128 | 1/1/1 | mte | 193.001 / 193.541 / 194.274 / 198.425 | 1.507 |
| 新增原生MTE融合入口 | no-dispatch-combine | 128 | 0/1/1 | mte | 189.577 / 190.443 / 190.928 / 193.174 | 2.229 |
| 新增原生MTE融合入口 | dispatch-combine | 128 | 1/1/1 | mte | 90.593 / 91.572 / 93.150 / 94.144 | 1.589 |
| 新增原生MTE融合入口 | dispatch-combine | 128 | 0/1/1 | mte | 89.331 / 91.315 / 93.019 / 93.488 | 1.786 |
| 新增原生MTE融合入口 | no-combine | 128 | 1/1/1 | mte | 191.693 / 192.639 / 193.357 / 193.838 | 2.575 |
| 新增原生MTE融合入口 | no-combine | 128 | 0/1/1 | mte | 188.497 / 189.758 / 191.406 / 193.483 | 2.878 |
| 新增原生MTE融合入口 | no-dispatch | 128 | 1/1/1 | mte | 198.423 / 199.422 / 202.928 / 204.283 | 1.810 |
| 新增原生MTE融合入口 | no-dispatch | 128 | 0/1/1 | mte | 194.830 / 195.559 / 196.406 / 196.479 | 1.730 |
| 新增原生MTE融合入口 | combine | 128 | 1/1/1 | mte | 51.963 / 54.401 / 61.152 / 62.719 | 1.552 |
| 新增原生MTE融合入口 | combine | 128 | 0/1/1 | mte | 48.317 / 48.978 / 56.390 / 61.292 | 1.951 |
| 新增原生MTE融合入口 | dispatch | 128 | 1/1/1 | mte | 58.962 / 60.176 / 61.880 / 63.057 | 4.505 |
| 新增原生MTE融合入口 | dispatch | 128 | 0/1/1 | mte | 54.225 / 55.543 / 56.575 / 56.680 | 4.043 |
| 新增原生MTE融合入口 | full | 128 | 1/1/1 | mte | 197.477 / 198.127 / 199.865 / 200.589 | 2.653 |
| 新增原生MTE融合入口 | full | 128 | 0/1/1 | mte | 191.188 / 192.357 / 194.756 / 195.626 | 1.491 |
| TileXR MTE | full | 512 | 1/1/0 | auto | 342.486 / 343.571 / 351.553 / 354.833 | 1.971 |
| TileXR MTE | full | 32 | 0/1/0 | auto | 185.220 / 186.358 / 188.975 / 190.659 | 1.588 |
| TileXR MTE | no-dispatch-combine | 32 | 1/0/0 | mte | 214.649 / 220.296 / 229.014 / 239.984 | 19.881 |
| TileXR MTE | no-dispatch-combine | 32 | 0/0/0 | mte | 210.247 / 216.197 / 235.620 / 263.333 | 17.316 |
| TileXR MTE | no-combine | 32 | 1/0/0 | mte | 297.584 / 355.734 / 375.698 / 379.224 | 151.634 |
| TileXR MTE | no-combine | 32 | 0/0/0 | mte | 305.573 / 352.224 / 380.395 / 434.965 | 147.588 |
| TileXR MTE | no-dispatch | 32 | 1/0/0 | mte | 307.364 / 374.453 / 524.843 / 593.649 | 166.679 |
| TileXR MTE | no-dispatch | 32 | 0/0/0 | mte | 317.221 / 391.862 / 498.925 / 544.983 | 185.175 |
| TileXR MTE | full | 32 | 1/0/0 | mte | 340.677 / 380.029 / 395.375 / 451.918 | 171.910 |
| TileXR MTE | full | 32 | 0/0/0 | mte | 317.479 / 360.087 / 460.448 / 530.438 | 156.243 |
| TileXR MTE | no-dispatch-combine | 128 | 1/1/1 | mte | 192.663 / 193.210 / 194.240 / 196.710 | 1.524 |
| TileXR MTE | no-dispatch-combine | 128 | 0/1/1 | mte | 189.181 / 189.584 / 190.363 / 190.660 | 1.411 |
| TileXR MTE | dispatch-combine | 128 | 1/1/1 | mte | 88.796 / 89.991 / 90.651 / 91.441 | 1.381 |
| TileXR MTE | dispatch-combine | 128 | 0/1/1 | mte | 88.965 / 89.849 / 91.735 / 91.791 | 1.780 |
| TileXR MTE | no-combine | 128 | 1/1/1 | mte | 191.788 / 192.835 / 193.883 / 197.358 | 2.742 |
| TileXR MTE | no-combine | 128 | 0/1/1 | mte | 187.615 / 188.610 / 190.398 / 192.635 | 2.085 |
| TileXR MTE | no-dispatch | 128 | 1/1/1 | mte | 197.969 / 198.516 / 199.507 / 199.826 | 1.599 |
| TileXR MTE | no-dispatch | 128 | 0/1/1 | mte | 194.106 / 194.870 / 196.176 / 199.451 | 1.767 |
| TileXR MTE | combine | 128 | 1/1/1 | mte | 51.685 / 53.462 / 58.263 / 61.246 | 1.832 |
| TileXR MTE | combine | 128 | 0/1/1 | mte | 47.967 / 48.548 / 59.623 / 60.591 | 2.161 |
| TileXR MTE | dispatch | 128 | 1/1/1 | mte | 59.162 / 60.160 / 61.725 / 64.398 | 3.528 |
| TileXR MTE | dispatch | 128 | 0/1/1 | mte | 54.594 / 56.265 / 57.860 / 58.300 | 5.150 |
| TileXR MTE | full | 128 | 1/1/1 | mte | 197.051 / 199.056 / 201.858 / 202.975 | 3.192 |
| TileXR MTE | full | 128 | 0/1/1 | mte | 191.850 / 192.721 / 194.212 / 197.194 | 1.741 |
| TileXR URMA Dispatch＋URMA Combine | full | 512 | 1/1/0 | auto | 576.885 / 592.884 / 608.722 / 618.778 | 8.775 |
| TileXR URMA Dispatch＋URMA Combine | full | 32 | 0/1/0 | auto | 290.035 / 295.221 / 310.313 / 315.633 | 3.463 |
| TileXR URMA Dispatch＋URMA Combine | no-dispatch-combine | 32 | 1/0/0 | urma-v0 | 220.515 / 225.753 / 262.285 / 274.670 | 16.174 |
| TileXR URMA Dispatch＋URMA Combine | no-dispatch-combine | 32 | 0/0/0 | urma-v0 | 209.111 / 214.592 / 238.892 / 257.274 | 16.105 |
| TileXR URMA Dispatch＋URMA Combine | no-combine | 32 | 1/0/0 | urma-v0 | 404.346 / 465.100 / 526.513 / 705.726 | 157.762 |
| TileXR URMA Dispatch＋URMA Combine | no-combine | 32 | 0/0/0 | urma-v0 | 381.826 / 432.652 / 554.300 / 665.122 | 129.180 |
| TileXR URMA Dispatch＋URMA Combine | no-dispatch | 32 | 1/0/0 | urma-v0 | 328.689 / 380.682 / 403.698 / 405.177 | 161.628 |
| TileXR URMA Dispatch＋URMA Combine | no-dispatch | 32 | 0/0/0 | urma-v0 | 304.503 / 364.254 / 426.921 / 518.446 | 146.868 |
| TileXR URMA Dispatch＋URMA Combine | full | 32 | 1/0/0 | urma-v0 | 447.474 / 499.971 / 530.635 / 537.545 | 150.144 |
| TileXR URMA Dispatch＋URMA Combine | full | 32 | 0/0/0 | urma-v0 | 421.633 / 486.725 / 630.337 / 868.282 | 162.047 |
| TileXR URMA Dispatch＋URMA Combine | no-dispatch-combine | 128 | 1/1/1 | urma-v0 | 193.922 / 194.743 / 195.304 / 195.620 | 2.115 |
| TileXR URMA Dispatch＋URMA Combine | no-dispatch-combine | 128 | 0/1/1 | urma-v0 | 189.254 / 190.166 / 192.621 / 194.721 | 1.852 |
| TileXR URMA Dispatch＋URMA Combine | dispatch-combine | 128 | 1/1/1 | urma-v0 | 286.103 / 287.868 / 291.387 / 292.054 | 1.304 |
| TileXR URMA Dispatch＋URMA Combine | dispatch-combine | 128 | 0/1/1 | urma-v0 | 275.003 / 278.001 / 282.595 / 283.696 | 1.812 |
| TileXR URMA Dispatch＋URMA Combine | no-combine | 128 | 1/1/1 | urma-v0 | 354.174 / 365.047 / 376.871 / 378.898 | 38.765 |
| TileXR URMA Dispatch＋URMA Combine | no-combine | 128 | 0/1/1 | urma-v0 | 342.884 / 354.661 / 365.357 / 369.697 | 37.273 |
| TileXR URMA Dispatch＋URMA Combine | no-dispatch | 128 | 1/1/1 | urma-v0 | 213.323 / 214.988 / 216.468 / 216.810 | 3.446 |
| TileXR URMA Dispatch＋URMA Combine | no-dispatch | 128 | 0/1/1 | urma-v0 | 208.254 / 209.683 / 210.614 / 213.103 | 3.223 |
| TileXR URMA Dispatch＋URMA Combine | combine | 128 | 1/1/1 | urma-v0 | 86.708 / 88.662 / 90.067 / 90.291 | 1.696 |
| TileXR URMA Dispatch＋URMA Combine | combine | 128 | 0/1/1 | urma-v0 | 69.300 / 69.980 / 71.104 / 71.307 | 2.094 |
| TileXR URMA Dispatch＋URMA Combine | dispatch | 128 | 1/1/1 | urma-v0 | 256.467 / 258.912 / 261.691 / 271.467 | 8.785 |
| TileXR URMA Dispatch＋URMA Combine | dispatch | 128 | 0/1/1 | urma-v0 | 250.115 / 253.077 / 256.041 / 256.769 | 7.869 |
| TileXR URMA Dispatch＋URMA Combine | full | 128 | 1/1/1 | urma-v0 | 393.658 / 410.692 / 419.215 / 422.572 | 4.384 |
| TileXR URMA Dispatch＋URMA Combine | full | 128 | 0/1/1 | urma-v0 | 379.643 / 388.859 / 404.827 / 412.612 | 4.329 |

## 同MTE算法的抽样配对

原生与TileXR均MTE Dispatch＋MTE Combine；以下按相同case配对，每侧30轮，但为先后独立窗口，并非ABBA。URMA profile改变算法，不计算纯后端开销。

| op-mode | BS | timer/clock/phase | 原生P50（µs） | TileXR P50（µs） | 差异 |
| --- | ---: | --- | ---: | ---: | ---: |
| full | 512 | 1/1/0 | 345.512 | 343.571 | -0.56% |
| full | 32 | 0/1/0 | 186.843 | 186.358 | -0.26% |
| no-dispatch-combine | 32 | 1/0/0 | 209.271 | 220.296 | +5.27% |
| no-dispatch-combine | 32 | 0/0/0 | 206.597 | 216.197 | +4.65% |
| no-combine | 32 | 1/0/0 | 232.089 | 355.734 | +53.27% |
| no-combine | 32 | 0/0/0 | 226.653 | 352.224 | +55.40% |
| no-dispatch | 32 | 1/0/0 | 238.366 | 374.453 | +57.09% |
| no-dispatch | 32 | 0/0/0 | 236.480 | 391.862 | +65.71% |
| full | 32 | 1/0/0 | 234.237 | 380.029 | +62.24% |
| full | 32 | 0/0/0 | 226.801 | 360.087 | +58.77% |
| no-dispatch-combine | 128 | 1/1/1 | 193.541 | 193.210 | -0.17% |
| no-dispatch-combine | 128 | 0/1/1 | 190.443 | 189.584 | -0.45% |
| dispatch-combine | 128 | 1/1/1 | 91.572 | 89.991 | -1.73% |
| dispatch-combine | 128 | 0/1/1 | 91.315 | 89.849 | -1.61% |
| no-combine | 128 | 1/1/1 | 192.639 | 192.835 | +0.10% |
| no-combine | 128 | 0/1/1 | 189.758 | 188.610 | -0.60% |
| no-dispatch | 128 | 1/1/1 | 199.422 | 198.516 | -0.45% |
| no-dispatch | 128 | 0/1/1 | 195.559 | 194.870 | -0.35% |
| combine | 128 | 1/1/1 | 54.401 | 53.462 | -1.73% |
| combine | 128 | 0/1/1 | 48.978 | 48.548 | -0.88% |
| dispatch | 128 | 1/1/1 | 60.176 | 60.160 | -0.03% |
| dispatch | 128 | 0/1/1 | 55.543 | 56.265 | +1.30% |
| full | 128 | 1/1/1 | 198.127 | 199.056 | +0.47% |
| full | 128 | 0/1/1 | 192.357 | 192.721 | +0.19% |

## 证据与边界

共享归档根：`/mnt/weight/c00996840/ai/tmp/pr3-full-fix-232163e-20261211`。`caps-collected.json`包含分布、每轮rank极差和校验器版本/SHA。原始JSON、CSV、npy、bulk日志不提交Git。

- 新增原生MTE融合入口：`/mnt/weight/c00996840/ai/tmp/pr3-full-fix-232163e-20261211/caps-native-mte-20261212-031131`。
- TileXR MTE：`/mnt/weight/c00996840/ai/tmp/pr3-full-fix-232163e-20261211/caps-tilexr-mte-20261212-031743`。
- TileXR URMA Dispatch＋URMA Combine：`/mnt/weight/c00996840/ai/tmp/pr3-full-fix-232163e-20261211/caps-tilexr-urma-20261212-032157`。

分配空间快照（2026-12-12T03:51:19.863412+08:00）：共享根16.117 GiB；full 3.332、非full模式 3.003、能力抽样 6.199、最终归档 2.088、诊断/准备 1.459、根文件 0.036 GiB。共享剩余281.886 TiB，实验根只计一次。

无GMM的URMA排除表已补齐GMM输入等待、SwiGLU、GMM2 FIX、metadata及首个GMM1事件；公共20/23收尾保留，no-dispatch的7/60输入等待允许。尚未逐lane要求公共清理事件或逐记录检查其完全处于lane起止包络，不能把现有验收扩大为全部trace语义已证明。

完整六BS配对见[非full正式报告](pr3-modes-fixed-16p-20261211.md)，full三套同算法ABBA见[full正式报告](pr3-full-fixed-16p-20261211.md)。
