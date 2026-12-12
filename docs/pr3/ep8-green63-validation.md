# PR3：绿区 63 单机 8p 验证

单机 8 卡的原生 Hcomm 与 TileXR 双 URMA full 均已通过。四种通信组合的 BS32 三轮输出精确一致，双 URMA 另完成 BS32–1024 的 ABBA 正式性能对照。TileXR 的 full P50 比原生高 2.5%–10.7%，不能据此称为性能完全相同。完整参数、P95 和采样边界见[性能报告](../megamoe/pr3-ep8-full-20261212.md)。

## 候选与环境

- 设备实测提交：`9f82471ad74823f8d592e51c6ba6b4d38b98ac80`；任务 `green63-ep8-retired-queue-full-perf-20261212`，iteration 1，终态 PASS。
- 主机：`141.62.19.63`，设备 0–7；按本次要求在 `deepep_pr3_8p_63_rdma` 容器测试，基础镜像为用户提供的 `deepep_test:zzy`。原容器 `deepep_pr3_8p_63` 已停止并保留。
- 独立环境：`/home/c00996840/ai/pr3-ep8-compare63-20261212-r8`，含 `source/`、`venv/`、`wheels/`、`runtime-rdma.env.sh` 和结果摘要。
- Python 3.12.16、Torch 2.10.0+cpu、torch_npu、CANN 9.2.1；加载宿主真实驱动，不使用 devlib stub。TileXR 固定源码 `365cb557d05ffa9d94e5d04b41596d08a3df0385`。
- 设备构建叠加两项绿区本地 CANN 兼容补丁：`csrc/apis/aclnn.hpp` 对可选 SYRK API/绑定加保护，`deep_gemm/__init__.py` 去掉相应导入。两项补丁不在本 PR，设备证据应理解为“上述提交＋本地兼容补丁”。
- 实测后合入 PR3 至 `bf0ad8142ccf0fd2f4b5d52010600de438240d3e` 的更新只涉及文档及无 GMM 模式 trace 校验；本分支随后仅补充原生 EP8 至少三轮的参数校验、CPU 回归和报告。实测提交之后未修改 full kernel、通信数据面或正式采样实现。

## 实现与故障修复

EP8 显式使用 `--dispatch-urma-write --combine-policy urma-v0` 时，从首块起通过 URMA inbox 接收非自身来源，关闭首块 MTE 捷径；Combine 对同机另外七个 peer 提交 URMA WRITE。TileXR auto/6 使用 40 个六端口 QP，EP8 的 6+2 仍被拒绝。EP16/64 的跨机 peer 规则保持原有语义，本次未做其设备回归。

为完成同路径对照，本分支新增原生 EP8 双 URMA 入口：Dispatch 使用 Hcomm TokenWriter，Combine 使用原生 Jetty，两阶段持有独立队列。原来的原生 URMA Dispatch 入口只允许 EP64 且配 MTE Combine，因此本报告的原生 EP8 基线属于本分支新增适配。

原生重复运行此前出现 507015／AIV 异常。隔离探针确认初始化、WQE 准备及实际 payload/ready 传输成功，随后发现 `TokenWriter::can_track_pending_batches` 错误要求 SQ head 与 tail 相等。当前 Hcomm 的 tail 可表示最后完成槽位，而 head 是下一提交位置；本路径每个 WRITE 都请求 CQE，应以 CQ 全部退休判断跨轮重用。修复保留队列指针、深度及容量检查，不改写供应商游标。另为 peer-owner 模式预留独立 512 字节 UB scratch，避免与打包缓冲重叠；多段发送使用公开 `MakeBatchHandle`／`WriteNbi`／`BatchCommit` 接口。

## 四模式功能验收

共同参数：单机 8 rank、BS32/rank、H5120/I2304、E384、topk6、shared1、clamp10、FP8 激活／FP4 权重／BF16 输出、无 RMSNorm、LL1、balanced、full、timer0/clock0，每模式三轮。

| 模式 | 控制与校验 | 结果 |
| --- | --- | --- |
| TileXR MTE/MTE | 同域 Host bootstrap | PASS |
| 原生 URMA/MTE | HCCL | PASS |
| TileXR URMA/URMA | 同域 Host bootstrap | PASS |
| 原生 URMA/URMA | HCCL | PASS |

三轮覆盖有限值、expert counts、重复种子输出及 URMA Combine 对 MTE Combine 的零容差对拍；四模式输出精确一致。两个双 URMA 模式每 rank 的实际 Combine 传输均为 168 行，与路由推导一致。balanced EP8 必须有非零传输，零传输不能验收为 URMA 通过。

TileXR 未初始化 Torch process group；原生使用 HCCL，均未创建 Gloo。实际记录核对：TileXR 为 40 个六端口、0 个二端口 QP；原生 Dispatch 7 队列、Combine 32 队列，实际 endpoint widths 均为 `[6]`。每模式和每性能组前后设备 0–7 均为 idle，worker 与通信资源收尾通过。

日志根目录为 `/home/c00996840/ai/pr3-green63-runs/`：

| 模式 | 子目录 |
| --- | --- |
| TileXR MTE/MTE | `ep8-compare-smoke-20261211-170458-5c1a45f3/tilexr-mte-mte` |
| 原生 URMA/MTE | `ep8-compare-smoke-20261211-170522-b277ce36/native-urma-mte` |
| TileXR URMA/URMA | `ep8-compare-smoke-20261211-170551-eedf389d/tilexr-urma-urma` |
| 原生 URMA/URMA | `ep8-compare-smoke-20261211-170631-ff45ad41/native-urma-urma` |

汇总为候选环境下的 `latest-smoke.json`。服务端目录时间保留原始 12 月 11 日时间戳，本报告按用户侧 12 月 12 日日期归档。

## 环境适配与保留证据

早期 TileXR shared-QP 初始化返回 -7，首错为 RootInfo EID 解析失败。新版 `mindcluster-tools` 每卡附带一个 `IPV4` 项，固定 SDK 将其视作 EID；只在任务副本中移除 8 个 IPv4 项，保留全部 72 个 EID 的值、顺序及拓扑，未改写系统配置。经同一 SDK CPU 解析器对照，原配置失败，适配后 8 设备、每设备 9 EID 和六端口路由通过。

生效文件：`/home/c00996840/ai/pr3-ep8-urma63-20261211/rootinfo/host63.json`，SHA-256 `47384ada6bbe72e6b9c68ab220e53ec1ad764d74ad359bb2c65a7f30709c3ceb`。

原生 HCCL 首次错误 19 与容器缺失 RDMA 设备及 provider 有关。新容器映射 uverbs0–7、rdma_cm，并只读使用宿主 hrn5 provider；任务目录内补齐 `libibv_extend.so.4`，未替换系统库。八个 hrn5 设备均完成枚举与打开/关闭检查。原始失败日志、旧环境和原容器均保留；未重置设备或终止其他任务。

## 验证边界

PR3 早期候选的 MTE/MTE 已有容器通过记录，不能把本次 EP8 URMA 缺口描述为 PR3 全部模式不可用。当前 r8 的双 URMA 通过依赖本分支修复；最新 PR3 head 未在该容器单独复测。CANN 本地兼容补丁属于环境适配，与 EP8 功能补丁分别记录。

设备证据限上述单机 8p、full、六端口、timer0/clock0、BS32 功能及 BS32–1024 正式性能。没有验证本分支的 16p/64p 设备回归、其他阶段模式、timer1/clock1、EP8 6+2 或长期稳定性。最终交付另通过 56 项 Python CPU 检查及 C++ QP/peer 回归；CPU 结果不能扩大设备通过范围。
