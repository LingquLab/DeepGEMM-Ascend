# 原生 URMA 使用 Host 控制交换

`--native-control host` 让原生 URMA Dispatch 的 full 测试通过 CPU TCPStore 交换校验数据、屏障、clock 标量和 URMA endpoint 描述符。它跳过测试前的 HCCL all-reduce 预热，也替换原生队列 bootstrap 中的 HCCL all-gather 算子。

数据通路仍使用原生 HCCL/Hcomm 通信域、内存注册、peer 映射和 URMA 队列，不会替换为 TileXR owner。创建原生 HCCL 通信域仍然需要 HCCL Host API；本选项不表示移除了 HCCL 依赖。默认 `--native-control hccl` 保持原行为，TileXR 后端继续使用同域 Host bootstrap，不创建 Gloo。

## 启动

先按 [双机指南](README.md)准备匹配的 Host 扩展及工具链，再在 node0 执行。以下 Bash 命令使用指南中的 `WORK`、`REPO` 和 `PYTHON`：

```bash
bash "$REPO/scripts/launch_megamoe_ep64.sh" \
  --hosts 177.31.22.1 177.31.23.1 --num-processes 8 \
  --repo "$REPO" --env-file "$WORK/env-bind.sh" --python "$PYTHON" \
  --comm-backend hccl --native-control host --dispatch-urma-write \
  --op-mode full --combine-policy urma-v0 --urma-ports 6 \
  --num-tokens 32 --routing balanced --LL 1 \
  --timer 1 --timer-warmups 3 --clock-align 1 --align-mode at-first \
  --clock-align-lead-us 200000 --measure-timer --measure-combine \
  --tilexr-rounds 3 --port 59122 --timeout 900
```

`--combine-policy mte` 可选择 MTE Combine；`auto` 保留原形状选择，不固定成 URMA。Host 控制选项目前仅向原生 URMA Dispatch 的 full 入口开放，原生规模限制仍由已有入口校验。其他 op-mode、普通高层 Python API 不据此获得 Host 控制能力。clock every 不开放、不测试。

旧 Host 扩展缺少版本标记时会在创建资源前报错，必须重新构建。原生 Dispatch/Combine 的实际记录须为 `bootstrap_backend=host`，校验控制来源为 `native-host-bootstrap`；不会自动退回 HCCL collective 或 Gloo。clock 借用同一原生注册分配的专用尾部 mailbox，结果中的控制来源也应为 `native-host-bootstrap`。

## 控制与收尾

Host 数据按相同调用序号和每 rank 相同字节宽度交换，长度和数据均设置有界等待。TCPStore 显式使用经典实现，与既有原生 tcp 入口一致。正常退出时，所有客户端完成最后一次 Store 操作后通知 rank0，由 rank0 等待客户端完成，避免服务端提前关闭。失败时保留首错，由运行器有界收尾本轮进程；不清理外部任务或自动 reset。

建域、Host 交换、参考校验和 clock 校准都在 full stream-event 区间外，但仍有墙钟成本和轮间影响。该路径的新数据应单独记录候选和控制方式，不能与此前 HCCL 控制采样直接合并统计。

## 验证状态

2026-12-12，候选 `3991363c97c602963b335b8d144189d251069bac` 分别在蓝区22号（`177.31.22.1`）单机8p、22/23号（另 `177.31.23.1`）双机16p完成下表每一种 full 组合，均每机设备0–7、一卡一rank。H5120/I2304、E384/topk6/shared1、clamp10、LL1、balanced、FP8激活及SF、routed FP4/shared FP8权重、BF16输出，最大分配1024、当前布局容量32；clock1/at-first/lead200000µs、phase0、timer-warmups3。

| Dispatch / Combine | BS/rank | timer | 正式轮数 | 结果 |
| --- | ---: | ---: | ---: | --- |
| URMA / MTE | 32 | 0 | 每规模30 | 已测试：8p/16p正确性、clock与收尾 |
| URMA / MTE | 32 | 1 | 每规模30 | 已测试：8p/16p另验GM timer CSV/Perfetto |
| URMA / URMA6 | 32 | 0 | 每规模30 | 已测试：8p/16p原生Host队列及传输行数 |
| URMA / URMA6 | 32 | 1 | 每规模30 | 已测试：8p/16p正确性、timer、clock与收尾 |

每项先做三次功能调用，再做10轮预热和30轮正式stream-event采样；8p共960个、16p共1920个正式rank样本。实际输出int16位模式及SHA逐rank对照已保存的独立参考：8p为 `c02e87e` EP8 NativeDomain MTE/MTE，16p为PR1 `727d369` EP16非URMA full；每轮继续精确校验。另验有限值、重复种子和expert counts，未新增独立数学基线。双URMA逐rank实际Combine发送量为8p的168行、16p的96行；Dispatch分别为7/15个六端口队列，Combine均为32个六端口队列。各rank clock参考一致，控制来源均为 `native-host-bootstrap`。EP16保留既有首块MTE策略，同机Combine仍有MTE路径，不声称所有数据从首块起完全走URMA。

两组均退出0，无强杀，本轮进程清理确认，分别前后8/16卡idle；严格验收包括实际npy、timer文件和队列bootstrap来源。未提交HCCL测试collective；原生域初始化、注册和队列资源仍依赖HCCL/Hcomm Host API。37项CPU契约检查、两机16rank各500次Host数据交换及最终屏障/退出协议均通过。此前Store交换失败实验与环境准备失败回执保留，修复后通过不代表长期稳定或故障恢复已验证。

Host扩展来自 `1cc9bfc` 构建，SHA256为 `6c603a6bfe2c3ba4decfbc63197c6b6912f685ea02eb332076fb43d0ac12cd34`；与实测候选逐文件核对99个C++/设备源码文件完全一致，仅Python控制实现变更，复用该Host二进制。四组原生设备目标编译及两机导入通过；不是声称又执行了一次Host编译。

实验根目录：`/mnt/weight/c00996840/ai/tmp/pr6-nativehost-3991363-20261212`。8p日志/results为其下 `host8-smoke-20261212-183640`，16p为 `host-smoke-20261212-184254`；严格汇总分别为 `host8-collected.json`、`host16-collected.json`。实际入口为对应 `/tmp/c00996840/` 实验根目录的 `worker8.py`、`worker.py`，直接调用仓库 `megamoe_tilexr_dispatch.test` 与原生 `_C` 接口。临时驱动额外核对独立参考，并将Python HCCL collective接口设为报错，防止静默回退。

本表是新Host控制路径在每种规模的单组功能及采样验证，不是原生/TileXR正式性能对照；不与旧HCCL控制ABBA合并统计。Host控制下的六BS、其他op-mode、phase trace和长稳未测试。clock every仍不开放。本轮后台任务已完成，没有后续NPU启动队列。

18:49–18:50归档后查：本轮worker/控制器均无残留，整机及八个step锁均可获取；22号已被新外部 `alltoall_matmul.py` 任务重新占用，23号8卡空闲，未干预。原始采样结束时两组后查均空闲，不能将随后外部占用改写成原失败。共享归档分配约117.29MiB，包含源码/Host包、两规模结果、JIT及设备日志；共享剩余约281.75TiB，只统计一次。
