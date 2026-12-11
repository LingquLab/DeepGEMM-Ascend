# PR3：绿区 63 单机 8p 验证

目标是在 `141.62.19.63` 的 `deepep_pr3_8p_63` 容器验证 Dispatch/Combine 的 MTE/MTE 和 URMA/URMA。仅使用设备 0–7，不运行多机测试。

## MTE/MTE 基础验证

最终已在 URMA 适配候选 `6f3c6e2666ec88c7445181996acae872a20dc74c` 的同一独立环境中复核 MTE/MTE：BS32、timer0/clock0，8 rank × 3 轮全部通过，前后 8 卡空闲，控制使用 `tilexr-bootstrap`，未初始化 Torch 进程组，通信域和进程正常收尾。最终运行目录为 `/home/c00996840/ai/pr3-green63-runs/mte8-final-20261211-121310-c97c65f7`。因此最终 MTE/MTE 和 URMA/URMA 的设备证据来自同一代码候选及同一容器环境。

2026-12-11，基础候选 `173bb19e153d69b1e3c2662076869a4f40896c37` 加本地 CANN 兼容补丁完成 MTE/MTE：BS32、H5120/I2304、E384/topk6/shared1、BF16、LL1、balanced、timer0/clock0，8 rank × 3 轮通过有限值、重复输出和 expert counts 校验。控制后端为 `tilexr-bootstrap`，未初始化 Torch 进程组，前后 8 卡均空闲。运行目录为 `/home/c00996840/ai/pr3-green63-runs/mte8-20261211-112233-e49cf4f0`。

运行环境为 Python 3.12.16、Torch 2.10.0+cpu、CANN 9.2.1 和宿主真实驱动挂载；TileXR 固定源码 `365cb557d05ffa9d94e5d04b41596d08a3df0385` 在容器内构建，已验证加载及 Host bootstrap 导出。Host 构建和 MTE 通过不代表 UDMA 数据面已通过。

## URMA/URMA 实机验证

候选 `6f3c6e2666ec88c7445181996acae872a20dc74c` 加相同 CANN 兼容补丁在上述容器完成 BS32、timer0/clock0 的 full 验证，其他模型参数与基础验证相同。8 rank × 3 轮通过有限值、重复输出、expert counts、URMA Combine 与 MTE Combine 的逐元素精确对拍；每个 rank 的实际 URMA 行数均为 168，与本轮路由推导一致。控制使用 `tilexr-bootstrap`，未初始化 Torch 进程组，前后 8 卡空闲，通信域与进程正常收尾。

成功运行目录：`/home/c00996840/ai/pr3-green63-runs/urma8-20261211-120913-481aa085`。独立候选环境为 `/home/c00996840/ai/pr3-ep8-urma63-20261211/venv`，环境文件为同目录下的 `runtime.env.sh`，源码保留在 `source/`。该独立环境没有覆盖基础 MTE wheel。

首次 shared-QP 初始化返回 -7 的失败目录仍保留：`/home/c00996840/ai/pr3-green63-runs/urma8-20261211-115126-26a3e01a`。SDK 首错为 RootInfo EID 解析失败；所需 22 项 RA 符号和 2 项 TSD 符号均存在，真实驱动库加载正确。新版 `mindcluster-tools` 的输出每卡附带一个 `IPV4` 地址，固定 SDK 将所有 `addr` 项都当作 EID。仅在容器任务副本中移除这 8 个 IPv4 项，72 个合法 EID 的值和顺序均保持不变；原始副本与拓扑文件均保留，没有改写系统配置。

转换前后的 RootInfo 通过同一固定 SDK 的原生 CPU 解析器对照：原配置复现失败，转换后 8 个设备、每设备 9 个 EID 和 8 条六端口路由均通过。生效文件为 `rootinfo/host63.json`，SHA-256 为 `47384ada6bbe72e6b9c68ab220e53ec1ad764d74ad359bb2c65a7f30709c3ceb`；重新生成原始 RootInfo 后仍须进行相同的 EID 格式适配。

## EP8 URMA 适配与验收

显式 `--dispatch-urma-write --combine-policy urma-v0` 时，EP8 从首块起通过 URMA inbox 接收非自身来源，不使用首块 MTE 捷径；Combine 为同机另外七个 peer 提交 URMA WRITE。EP16/64 继续只对跨机 peer 使用 URMA Combine，原生 HCCL 路径的 peer 选择保持不变。

验收必须同时满足：launcher 退出 0、8 份 rank 记录完整、三轮正确性和资源销毁通过、URMA Combine 与 MTE Combine 精确对拍、实际 URMA 行数与路由推导一致。balanced 的 EP8 用例还要求非零 URMA 行数，零传输不得标为 URMA 通过；控制仍复用 TileXR Host bootstrap，不初始化 Gloo。

45 项 Python CPU 回归与 C++ peer 规则检查通过；本轮设备证据限上述单机 8p、BS32、三轮功能校验。尚未验证其他 BS、timer/clock 组合、性能矩阵、长稳或本次改动在 16p/64p 上的设备回归，不将有限用例通过描述为长期稳定。

## 与 PR3 最新协议集成的边界

提交 PR 时，目标分支已新增 `232163eb3af0d3e532e3f722f3a401eb3bee0c05` 的端口与批次完成协议。独立修复分支同步该基线，保留批次末尾有序 CQE、SQ frontier 回收及运行时端口数量核对；EP8 的 auto/6 使用 40 个六端口 QP，6+2 仍未开放。

集成后 49 项 Python CPU 回归和 C++ QP/peer 规则检查通过。上述 `6f3c6e2` 的设备实测对应集成前协议，不作为新批次完成协议的设备通过证据；当前集成候选仍需补充单机 8p MTE/MTE 与 URMA/URMA 实机复核，因此以草稿 PR 提交。

## 单机 8p 原生双 URMA 性能对照（待实机）

冲突合并提交为 `e1d47d1`。为比较真正的 URMA Dispatch/Combine，新增原生 EP8 双阶段入口：Dispatch 沿用 Hcomm TokenWriter，Combine 复用原生 Jetty；两阶段各自持有独立队列。原生 API 原先只允许 EP64 Dispatch URMA + MTE Combine，不能把旧入口称为单机双 URMA 基线。

比较使用相同融合调度、EP8 从首块起 URMA inbox、六端口、批次末尾有序 CQE、SQ frontier 回收；分别核对实际端点宽度。原生控制使用 HCCL，TileXR 使用同域 Host bootstrap。正式计时采用 timer0/clock0 的 NPU stream event，每组 10 轮预热 + 30 轮采样，按轮取八个 rank 最大耗时统计 P50/P95；JIT、控制通信和参考校验置于计时区间外。

先完成两个后端 full 正确性和非零传输验证，再按 ABBA 顺序采样。当前仅有 CPU 回归证据；原生 EP8 扩展和冲突合并后的功能、性能均待本轮实机验证，不能引用旧 `6f3c6e2` 结果代替。
