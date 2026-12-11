# PR3：绿区 63 单机 8p 验证

目标是在 `141.62.19.63` 的 `deepep_pr3_8p_63` 容器验证 Dispatch/Combine 的 MTE/MTE 和 URMA/URMA。仅使用设备 0–7，不运行多机测试。

## 当前证据

2026-12-11，基础候选 `173bb19e153d69b1e3c2662076869a4f40896c37` 加本地 CANN 兼容补丁完成 MTE/MTE：BS32、H5120/I2304、E384/topk6/shared1、BF16、LL1、balanced、timer0/clock0，8 rank × 3 轮通过有限值、重复输出和 expert counts 校验。控制后端为 `tilexr-bootstrap`，未初始化 Torch 进程组，前后 8 卡均空闲。运行目录为 `/home/c00996840/ai/pr3-green63-runs/mte8-20261211-112233-e49cf4f0`。

运行环境为 Python 3.12.16、Torch 2.10.0+cpu、CANN 9.2.1 和宿主真实驱动挂载；TileXR 固定源码 `365cb557d05ffa9d94e5d04b41596d08a3df0385` 在容器内构建，已验证加载及 Host bootstrap 导出。Host 构建和 MTE 通过不代表 UDMA 数据面已通过。

## EP8 URMA 适配与验收

显式 `--dispatch-urma-write --combine-policy urma-v0` 时，EP8 从首块起通过 URMA inbox 接收非自身来源，不使用首块 MTE 捷径；Combine 为同机另外七个 peer 提交 URMA WRITE。EP16/64 继续只对跨机 peer 使用 URMA Combine，原生 HCCL 路径的 peer 选择保持不变。

验收必须同时满足：launcher 退出 0、8 份 rank 记录完整、三轮正确性和资源销毁通过、URMA Combine 与 MTE Combine 精确对拍、实际 URMA 行数与路由推导一致。balanced 的 EP8 用例还要求非零 URMA 行数，零传输不得标为 URMA 通过；控制仍复用 TileXR Host bootstrap，不初始化 Gloo。

当前 EP8 peer 选择和结果验收的 CPU 回归已通过，URMA/URMA 的候选构建与实机结果尚未取得，不据此声明设备验证成功或长期稳定。
