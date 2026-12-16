# Sentinel 接收读取正确性定位（2026-12-16）

`5eea22992428c920b7a62dde1afab853c5a47486` 修复了 Sentinel 接收读取丢失初始化标记的问题，并通过 EP32、BS256、MTE、balanced 路由的两次独立冷启动回归。性能测试保持暂停。

## 现象与定位

TileXR 式规约版本 `c6b9053535e338f7173e74f3f0a4aa84900bfc06` 在零 warmup 的第一轮发生输出错误。典型错误集中在一个512B Packet：前384B包含192个BF16 NaN，后128B为有限值。诊断版本 `84701859383cb437dfc53c49bba1b6b2a2117ebc` 在payload搬入UB、执行Vector转换前记录到 `[0x7fc0, 0x7fc0, 0x7fc0, 0]`，该Packet最后两个BF16均为0；此时就绪位图已包含全部6条route。

随后在 Ascend 950、CANN 9.2.1 上运行无发送方对照。初始化、地址和形状保持一致，不运行通信、规约或尾值恢复；每种模式独立重新初始化并检查全部输入为 `0x7fc0`，探测模式连续读取两遍256个token，三次重复交错排列执行顺序。

| 模式 | 三次实验结束时丢失的Packet尾值数 | 第一遍/第二遍观测 |
| --- | --- | --- |
| 不执行探测 | 0 / 0 / 0 | 初始化保持不变 |
| 原函数 `NOTALLOC_DROP`（枚举6） | 286 / 432 / 164 | 第一遍均为Sentinel；第二遍分别读到相同数量的0 |
| 仅改为 `NORMAL_FIRST_VICTIM`（枚举0） | 0 / 0 / 0 | 两遍均保持Sentinel |

实验直接证明：DROP读取会使已初始化的尾值丢失。结合缓存模式语义，机制解释是尚未写回的初始化缓存被丢弃，后续读取暴露旧零值；实验未直接观测硬件dirty位。

单个尾值变成0后，会满足“与Sentinel不同”的Packet到达判据。真实通信中，其余Packet到达即可使route提前就绪，规约可能搬入尚未覆盖的初始化NaN。无发送方实验本身没有产生整条route或整个token的错误就绪，不能把尾值丢失数量解释成错误就绪route数量。

## 最小修复

相对 `c6b9053`，原生kernel仅有两处接收读取变更：

- `mega_moe.hpp::detect_sentinel_slots`：2B跨步哨兵读取改用 `NORMAL_FIRST_VICTIM`。
- `sentinel_reduce.hpp::sentinel_reduce_token`：完整BF16 route的GM→UB读取改用 `NORMAL_FIRST_VICTIM`，覆盖Routed及Shared输入。

两处读取均需保留可能尚未写回的输入。发送、restore、512B Packet/2B Sentinel布局、双bank、UB缓冲和规约顺序保持原实现。`8470185` 的Scalar诊断和事件65–67已从最终代码撤下。独立代码复核未发现阻断问题。

## 修复后验证

绿区任务 `pod2-sentinel-correctness1216`、iteration 5 验证固定代码 `5eea229`；四台节点65–68的原生kernel文件均与该提交一致。四机扩展构建及导入通过，扩展SHA256均为 `a826f6120b763e7882a56e6622677ec0d00d8eb740c2f1a9be566b5e1130be9c`。

配置为 EP32、BS256、MTE、balanced，H5120、I2304、E384、TopK6、Shared1、BF16、LL1 combine-only。两次测试分别创建全新进程及工作区，每次零warmup、四轮；逐轮进行所有rank的输出位比较、NaN检查和Routed尾值恢复检查，bank顺序为 `[0, 1, 0, 1]`，关闭phase trace。

| 独立运行 | rank数 × 检查轮数 | 输出位差异 | 输出NaN | 尾值恢复错误 |
| --- | --- | --- | --- | --- |
| cold1 | 32 × 4 | 0 | 0 | 0 |
| cold2 | 32 × 4 | 0 | 0 | 0 |

共256次rank逐轮检查通过，覆盖首次初始化、真实跨机写入可见性、两个bank分别首次使用及复用。退出后四台节点临时镜像挂载均为0。

正式benchmark脚本保持原SHA256 `08038a7bdd56a2a2e8e876e75f7766d0be2b0ecead26241806994df3088bc56f`。本次独立正确性脚本对每轮校验，加入全rank失败标志及失败Packet快照，SHA256为 `50f13688cd15aa4287a90dd8d4c32d625040e8c01bd3696e777ca1289b831e6c`；它不用于性能采样。蓝区 `python3 tests/test_megamoe_timer_cpu.py -q` 的11项检查通过。

验证边界为上述EP32 MTE配置。未运行修复后的URMA、完整GEMM融合调用或性能测试，历史warm profiling也不能替代本次冷启动正确性结果。

绿区保留的证据：

- 无发送方对照：`D:\1-code\261209_mega\profiling\1216_sentinel_correctness\no-producer-controls-results.json`。
- 修复构建及正确性结果：`D:\1-code\261209_mega\profiling\1216_sentinel_correctness\cachefix\build-receipt.json` 和 `correctness-results.json`。
- 节点逐轮输出及失败保留逻辑：`/home/cyj/combine32-compare/sentinel-32p-bs256-tilexr1216-cachefix-cold{1,2}-mte/node{0,1,2,3}`。
