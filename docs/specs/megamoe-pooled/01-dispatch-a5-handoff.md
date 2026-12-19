# ① Dispatch 模块 Ascend A5 实机验证交接文档

> **用途**：供后续对话在 Ascend A5 实机环境（或跨区实机验证会话）直接接手完成 Dispatch 模块的 `bisheng` 编译、单卡功能与冷/热 L2 性能测试、`PhaseTrace` 发送/接收侧瓶颈定位、以及多卡通信验证。

---

## 1. 当前代码基线与分支状态

- **仓库**：`https://github.com/LingquLab/DeepGEMM-Ascend.git`
- **本地仓库目录**：`C:\Hapi_file\MegoMoe\DeepGEMM-Ascend`
- **开发分支**：`codex/megamoe-pooled-dispatch`（当前仅本地提交，未推送远端；**严禁直接修改或覆盖 `codex/megamoe-pooled-dev`**）
- **公共基线**：已基于 `origin/codex/megamoe-pooled-dev`（`651d025`，v2 定稿 `MM-001`~`MM-016` + 阶段 0 公共头 `common.hpp`）完成 rebase
- **当前分支提交序列**：
  - `8582742` `feat(megamoe-pooled): add non-intrusive PhaseTrace-compatible Send/Recv profiling for Dispatch`
  - `23e4da9` `feat(megamoe-pooled): implement v2 Dispatch pool and WSL host verification suite`
  - `f48ce96` `docs(megamoe-pooled): complete implementation-ready dispatch detailed design and open items`
- **模块隔离保证**：未改动任何阶段 0 公共头文件（`common.hpp`/`constants.hpp`/`types.hpp`/`layout.hpp`/`sync.hpp`/`entry.hpp`）及其他四个模块的任何文件。

### 1.1 本分支交付文件清单（共 13 个文件）

| 类别 | 仓库相对路径 | 职责 |
|---|---|---|
| 核心实现 | `deep_gemm/include/deep_gemm/megamoe_pooled/dispatch/trace.hpp` | `PhaseTrace` 兼容零开销 Send/Recv 打点、C++ 汇总与 Chrome JSON 导出 |
| 核心实现 | `deep_gemm/include/deep_gemm/megamoe_pooled/dispatch/config.hpp` | D 池私有 GM 布局（`d_send_staging`/`d_recv_inbox`）、线格式打包与 Host 校验 `validate_dispatch_config` |
| 核心实现 | `deep_gemm/include/deep_gemm/megamoe_pooled/dispatch/engine.hpp` | Host/Device 共用 Stage 0~4 状态机（`Engine<IO, kEnableTrace>`）与非阻塞协同循环 |
| 核心实现 | `deep_gemm/include/deep_gemm/megamoe_pooled/dispatch/transport.hpp` | A5 设备侧 3-stage UB 批量 MTE2/MTE3 流水与 TileXR UDMA SQ/CQ 队列（条件编译守卫） |
| 核心实现 | `deep_gemm/include/deep_gemm/megamoe_pooled/dispatch/dispatch.hpp` | 标准 v2 入口 `run_dispatch_pool`、`run_dispatch_pool_traced` 与 `DeviceIO` |
| 离线解码 | `deep_gemm/mega/dispatch_pooled_trace.py` | `PhaseTrace` 二进制解码、Send/Recv 包络、6 项 TTFB 汇总与 Perfetto/Chrome JSON 导出 |
| 测试与实机入口 | `tests/megamoe_pooled/test_dispatch.cpp` | 10 组 Host 多线程/多 rank 功能、并发、边界、打点与异常单测 |
| 测试与实机入口 | `tests/megamoe_pooled/run_dispatch.sh` | WSL 一键验证脚本（11 头检查 + Stage 0 + O2 + Python 解码 + ASan/UBSan + TSan） |
| 测试与实机入口 | `tests/megamoe_pooled/dispatch_snapshot.asc` | Ascend A5 独立核函数（含零开销 `dispatch_snapshot_kernel` 与打点 `dispatch_snapshot_traced_kernel`） |
| 测试与实机入口 | `tests/megamoe_pooled/dispatch_snapshot_host.cpp` | Ascend A5 单卡实机验证、热态计时与独立打点采集 Host Harness |
| 文档 | `docs/specs/megamoe-pooled/01-dispatch.md` | v2 详细设计文档（含 §9 无侵入 Send/Recv 打点设计） |
| 文档 | `docs/specs/megamoe-pooled/01-dispatch-internal-open-items.md` | 模块内部待确认项（I1~I10） |
| 文档 | `docs/specs/megamoe-pooled/01-dispatch-validation.md` | 当前验证报告与上下游联调接口说明（实机跑完后需在此回填 A5 实测结果） |

---

## 2. 已完成（WSL Host）与待实机完成（Ascend A5）边界

| 阶段 / 事项 | 状态 | 说明 |
|---|---|---|
| 设计冲突 Review 与 v2 详细设计 | **已完成** | 已对齐 `MM-001`~`MM-016`（128 B 隔离、`ExpertBlockCount`、shared 双零拷贝、紧凑 `return_id`、64 位 `topk_idx`、`PeerAbort` 方案 A） |
| WSL Host 编译与正确性验证 | **已完成** | `bash tests/megamoe_pooled/run_dispatch.sh` 全绿：11 头自包含、Stage 0、`test_dispatch.cpp` 10/10（`-O2` / ASan+UBSan / TSan 零竞态）、Python 解码器 |
| Ascend A5 `bisheng` 编译验证 | **待实机执行** | 本地 WSL 无 `bisheng` / CANN / A5 NPU |
| Ascend A5 单卡正确性与冷/热 L2 性能 | **待实机执行** | 需在 `dav-3510` 实机跑完功能核对及 `N_D` / `K_rows` / L2 冷热扫描 |
| Ascend A5 `PhaseTrace` Send/Recv 实机打点 | **待实机执行** | 需在实机跑 `dispatch_snapshot_traced_kernel` 并导出 Chrome/Perfetto JSON 分析瓶颈 |
| 8 卡机内 / 64 卡跨机通信与后端选型 | **待实机执行** | 对比 `kMte`（机内一跳直拉/直写）与 `kTileXrUrma`（独立 SQ/CQ），验证 `SQ/CQ` 互斥与 `PeerAbort` |

---

## 3. Ascend A5 实机编译与运行命令（可直接复用）

### 3.1 环境前置检查

进入 Ascend A5 实机后，先确认环境变量、CANN 工具链与空闲 NPU（避免占卡冲突）：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh   # 按实机实际 CANN 路径调整
echo "ASCEND_HOME_PATH=${ASCEND_HOME_PATH}"
which bisheng ld.lld g++ python3
npu-smi info
```

若远端机器尚未同步本分支代码，可先在本地将 `codex/megamoe-pooled-dispatch` 推送至远端，或在实机拉取对应补丁/分支后确认 `git rev-parse --short HEAD` 为 `8582742`（或包含本交接文档的最新提交）。

### 3.2 单卡编译命令（`dav-3510` + CANN 9.3.0，参照 `tests/megamoe_pooled/README.md`）

```bash
cd /path/to/DeepGEMM-Ascend

# 1. 编译 A5 设备侧核函数（同时编译 dispatch_snapshot_kernel 与 dispatch_snapshot_traced_kernel）
#    注：不带 TileXR 路径时 transport.hpp 自动通过 __has_include 关闭 UDMA 路径，单卡无外部依赖
export CCC_OVERRIDE_OPTIONS=+-U__cpp_concepts
bisheng -O2 --npu-arch=dav-3510 --cce-aicore-only \
  -mllvm -enable-hiipu-vf-loop-unroll \
  -mllvm -cce-aicore-dcpreload-args=false \
  --cce-disable-vf-stack-reserved-ubuf \
  -Wno-deprecated-declarations \
  -std=c++20 \
  -Ideep_gemm/include \
  -I"${ASCEND_HOME_PATH}/aarch64-linux/asc/include/adv_api" \
  -c tests/megamoe_pooled/dispatch_snapshot.asc \
  -o /tmp/dispatch_snapshot.rel.o

ld.lld -m aicorelinux -Ttext 0 --no-mmap-output-file \
  /tmp/dispatch_snapshot.rel.o \
  -o /tmp/dispatch_snapshot.o

# 2. 编译 Host 运行器
g++ -std=c++20 -O2 -Wall -Wextra \
  -Ideep_gemm/include -I"${ASCEND_HOME_PATH}/include" \
  tests/megamoe_pooled/dispatch_snapshot_host.cpp \
  -L"${ASCEND_HOME_PATH}/lib64" -lascendcl \
  -o /tmp/dispatch_snapshot_host
```

> 若在实机上需要同时编译 TileXR UDMA 发送路径（多卡测试），仅需在 `bisheng` 命令追加 `-I"${TILEXR_INC_DIR}"`（包含 `<tilexr/comm/udma/device/api.h>`），`transport.hpp` 会自动启用 `DG_DISPATCH_HAS_TILEXR_UDMA=1`。

### 3.3 单卡运行与独立打点采集命令

`dispatch_snapshot_host` 参数格式：
```text
/tmp/dispatch_snapshot_host <dispatch_snapshot.o> [device_id=0] [N_D=8] [T=256] [P=6] [E=6] [F=1] [warmup=5] [iters=20] [trace_prefix]
```

```bash
# 示例 1：最小烟测（验证 RouteReady=7, DEnd=7, nblocks 正确）
/tmp/dispatch_snapshot_host /tmp/dispatch_snapshot.o 0 4 1 1 1 0 3 10

# 示例 2：联调主形状（H=5120, I=2304, P=6, E=6, F=1, T=256, N_D=8），热态计时 + 独立打点轮
/tmp/dispatch_snapshot_host /tmp/dispatch_snapshot.o 0 8 256 6 6 1 10 30 /tmp/dispatch_t256_nd8

# 示例 3：使用 Python 解码器核查魔数、完整性并生成 Perfetto/Chrome 时间线
python3 deep_gemm/mega/dispatch_pooled_trace.py /tmp/dispatch_t256_nd8.bin \
  --workers 8 --capacity 1024 \
  --summary-out /tmp/dispatch_t256_nd8.summary.json \
  --chrome-out /tmp/dispatch_t256_nd8.py.chrome.json
```

---

## 4. Ascend A5 实机五步验证与调优清单

### Step 1：A5 `bisheng` 编译排障（最先完成）
重点确认以下设备侧代码在真实 `bisheng` 下零报错、零隐式栈溢 UB：
- `deep_gemm/include/deep_gemm/megamoe_pooled/dispatch/transport.hpp`：
  - `copy_gm_to_ub` / `copy_ub_to_gm` 2D stride 参数与 `kWriteThroughShare`（mode 12）重载匹配；
  - `asc_atomic_add` 在 `dispatch.hpp` 中对 `__gm__ uint32_t*` 的参数类型匹配（若实机 CANN 头文件要求 `int32_t*` 或特定重载，仅修改 `DeviceIO::atomic_add_ctrl` 与 `DeviceIO::atomic_add_src_expert_count` 两处即可）；
  - 确认 UB 静态偏移总计 84 KiB < 256 KiB 且无栈溢出（`--cce-disable-vf-stack-reserved-ubuf`）；
  - `Engine::emit_shared_block_payload` 与 `Engine::step_emit_nonblocking` 中局部 `RowDesc rows[kBlockM]`（2,560 B）在 scalar 栈上是否需要改为直接写 `ub_row_buf` 或逐行写 GM（如 `bisheng` 报栈帧过大，建议在 `DeviceIO::write_block_and_rows` 改为直接流式写出或使用 `kUbRowBufOff`，可同时提升写 `Row` 吞吐）。

### Step 2：单卡实机功能逐字节验收（扩展 `dispatch_snapshot_host.cpp` 或新增核验选项）
在 `R=1` 实机上回拷以下 GM 区域到 Host 并逐字节核对：
- [ ] `README.md` 共同验收样例：`R=1, E=1, T=1, P=1, F=0, B=1, H=5120, I=2304, epoch=7`（`Expect[0]=1`, `ReturnMap[0,0]=0`, `Block[0]=(7,0,0,0,0,1)`, `Row[0,0]=(0,0,0,0,0.5f)`, `ExpertBlockCount[0]=(1,7)`, `PlanReady=XReady=1`, `nblocks=1`, `RouteReady=DEnd=7`）；
- [ ] `X1` / `SF1` 与源 `input_x` / `input_x_sf` 逐字节完全一致（验证 3-stage UB 4-Row 批量搬运与非连续行搬运无错位）；
- [ ] `F=1` 与 `F=2` 下预填 `X1`/`SF1` 哨兵字节 `0xA5`，确认 shared 块跳过拷贝（`MM-012`）；
- [ ] `T=129` 尾块（128 + 1）及空专家（`ExpertBlockCount[e] = (0, epoch)`）；
- [ ] 连续多轮（`epoch=7 → 12 → 19`）仅清零 `local_signal_zero_begin..end`（不清零 `d_send_staging`/`d_recv_inbox`），验证 epoch-stamped barrier 复用正常；
- [ ] `B=1` 与模拟 C 核（同一 kernel 内额外启动 1 个 Mock C AIV 延迟写 `Free[0]=g`）验证槽位复用不覆写、无死锁。

### Step 3：单卡实机性能扫描（区分 L2 热数据与 L2 冷数据）
> **严格计时纪律**：计时轮必须调用零开销 `dispatch_snapshot_kernel`（`kEnableTrace=false`），严禁将打点轮纳入耗时统计。

建议扫描矩阵（`H=5120, I=2304, P=6, E=6, F=1`，`warmup >= 10`, `iters >= 30`）：
- **资源规模 `N_D`**：`{4, 8, 12, 16}`
- **输入批量 `T`**：`{64, 128, 256, 512, 1024}`
- **L2 状态对比**：
  - **L2 热数据（Hot L2）**：复用同一份 `d_x`/`d_sf`/`d_ws` 连续发射（当前 `dispatch_snapshot_host.cpp` 默认行为）；
  - **L2 冷数据（Cold L2）**：每轮发射前在流上刷一块 `>= 256 MiB`（2× A5 128 MiB L2）的独立 `aclrtMemset` 或拷贝大缓冲驱逐 L2，或轮换多组独立的 `(d_x, d_sf, d_ws)` 缓冲池，确保真实 HBM 带宽测算。
- **内部优化消融（对应 `01-dispatch-internal-open-items.md` I6）**：
  - `K_rows ∈ {1, 2, 4}`（`transport.hpp` 中 `max_k_rows` 上限）
  - 2-stage vs 3-stage UB 流水（`kNumPullStages`）
  - `write_block_and_rows`：当前逐 4 B `asc_store_dev` vs UB 组装整块 `Row[128]`（2560 B）单次 `copy_ub_to_gm` MTE3 写出（**实机上极可能是单卡重点优化收益点！**）

### Step 4：独立 `PhaseTrace` 实机打点分析与调优定位
对关键形状跑一次 `dispatch_snapshot_traced_kernel`（`trace_prefix` 非空），用 `deep_gemm/mega/dispatch_pooled_trace.py` 解码并重点看以下瓶颈判据：

| 现象（来自 `.summary.json` / `.chrome.json`） | 根因定位 | 针对性优化方向 |
|---|---|---|
| `Stage1RouteScan` 偏长或 `PoolBarrierWait` 在 phase 2 偏长 | Stage 1 标量逐元素 `asc_load_dev` 读 `topk_idx` 或专家原子争用 | 改为批量 UB MTE2 载入 `topk_idx`/`topk_weights` 或 SIMT 扫描（I2） |
| `RecvPlanEmit` 偏长 | 逐 4 B `asc_store_dev` 写 `Row[128]`（640 次标量写） | 改在 `kUbRowBufOff` 连续组装后单次 MTE3 `copy_ub_to_gm` 写出（降为 1 次 DMA） |
| `RecvPayloadCopy` 偏长 | MTE2/MTE3 流水未打满或非连续行过多 | 调整 `K_rows`、L2 cache mode（`NOTALLOC_DROP` vs `NORMAL_LAST_VICTIM`）、`N_D` |
| 多卡 `RecvCountWait` 偏长 | 对端慢源计数迟到或 Stage 2 串行发包 | 核查 `SendMetaIssue`/`SendCountIssue` 发射时序与旋转 peer 顺序 |
| 多卡 `RecvInboxWait` 偏长且 `SendPayloadBatch` 早结束 | 纯网络在途 RTT / Incast | 评估小 batch 切 `MteDirectPull`、大 batch 启 `HybridFirstWaveMte`（首波 MTE + 背景 Fast-WQE，I8） |
| 多卡 `SendSqBackpressure` 出现 | SQ/CQ 深度不足或 CQE 回收频率低 | 增大 `queue_depth` 或在批次内增加非阻塞 `poll()` |
| `RecvFreeWait` 偏长 | 下游 C 池消费慢或 `B` 偏小 | 增大初版 `B`（`MM-007` 方案 7A）并联合 Combine 排查 `Free` 发布延迟 |
| `Stage4SendDrain` 偏长 | 尾包发送或 CQE 回收晚于本地接收完成 | 调整发送批大小与 Doorbell 合并阈值（I3） |

### Step 5：多卡实机通信验证（8 卡 / 16 卡 / 32 卡 / 64 卡）
单卡验收与优化完成后，按 `README.md §6.1` 阶段 4 推进多卡验证。本模块原生支持任意 `1 ≤ R ≤ 256`（含 **8 卡单机、16 卡 2×8 机、32 卡 4×8 机、64 卡 8×8 机**），且 `DeviceIO` 单 D-AIV 支持同时持有最多 `kMaxDataQueuesPerWorker = 4` 套独立物理数据 SQ/CQ（例如同核同时挂跨机 Network QP 与独立机内 FullMesh QP，或按 peer 分配独立 QP）：

| 部署规模 | 物理拓扑 | 样例 `E=384` 时 `L` | 推荐 `N_D` | `inbox_payload` 估算（`H=5120, P=6`） | 推荐通信后端组合 |
|---|---|---:|---:|---|---|
| **8 卡** | 1×8 单机 | 48 | 8 ~ 12 | `Tmax=256`: 62 MiB；`Tmax=1024`: 248 MiB | `kMte`（初版默认）vs 独立 FullMesh `kTileXrUrma` |
| **16 卡** | 2×8 跨机 | 24 | 12 ~ 16 | `Tmax=256`: 124 MiB；`Tmax=1024`: 495 MiB | 机内 7 peer 走 `kMte`/FullMesh QP + 跨机 8 peer 走 Network QP |
| **32 卡** | 4×8 跨机 | 12 | 12 ~ 16 | `Tmax=256`: 247 MiB；`Tmax=1024`: 990 MiB | 机内 7 peer 走 `kMte`/FullMesh QP + 跨机 24 peer 走 Network QP |
| **64 卡** | 8×8 跨机 | 6 | 12 ~ 16 | `Tmax=256`: 495 MiB；`Tmax=1024`: 1.93 GiB | 同上；大 batch 进一步评估 `HybridFirstWaveMte`（I3/I8） |

多卡验收必查项：
1. 核对 `CommChannelDesc`：D 与 C 物理 SQ/CQ 集合分别互斥（`MM-009`），`explicit_payload_base == 1`，单核独立数据 QP 数 `≤ 4`，本地发送源注册检查通过（`MM-014`）；
2. 8 卡/16 卡/32 卡同口径对比 `kMte`（机内）与独立 FullMesh `kTileXrUrma`（对应 I4）；
3. 16 卡/32 卡/64 卡跨机引入 `fc42878` Zero-Copy 2-Row/4-SGE Fast-WQE 与 `391685e` 首波优先 Pull + 按 SQ 分组背景批（对应 I3/I8）；
4. 实机验证空 rank（`T[r]=0`）代算远端大 `token`、`epoch=7` 跨轮复用及 `DEnd` 前 D 广播 `PeerAbort` 退出。

---

## 5. 实机验证需注意的潜在坑点

1. **禁止修改公共头文件**：若实机发现 `common.hpp`/`entry.hpp` 存在问题，记录复现证据提交给 ③ GMM 统一评审，不在本分支私改。
2. **首次创建 workspace 时须清零 `d_send_staging`/`d_recv_inbox`**（`aclrtMemset` 整块 `d_ws`），后续多轮只需清零 `[local_signal_zero_begin, local_signal_zero_begin + local_signal_zero_bytes)` 并递增 `run.epoch`。
3. **Kernel 启动 `block_dim`**：`dispatch_pooled_kernel` 按 `block_idx`（AIC 0..31）与 `2 * block_idx + sub_block_id`（AIV 0..63）查 `PoolMap`，因此 Host 启动 `block_dim` 必须覆盖 `PoolMap` 中活跃 AIV 对应的物理核号（最简固定 `block_dim = 32`）。
4. **`DeviceIO::write_block_and_rows` 性能提示**：当前初版 `DeviceIO::write_block_and_rows` 为保稳先采用了标量 `DeviceMemOps::store32` 逐字段写出 `BlockDesc` 与 `RowDesc`；实机若 `RecvPlanEmit` 成为瓶颈，优先将其优化为 UB（`kUbBlockBufOff` / `kUbRowBufOff`）单次 MTE3 `copy_ub_to_gm` + `release_signal_after_mte3`。
5. **诚实记录实测数据**：所有回填至 `01-dispatch-validation.md` 的性能数据必须注明：**测试机器/NPU 型号、CANN 版本、输入 Shape（`R/E/L/T/P/F/H/I/B`）、`N_D`、L2 冷/热状态、warmup 次数、iters 次数、计时范围（stream event / host wall / cycle）**，禁止将理论估算或 WSL Host 耗时充当 A5 实测结果。

---

## 6. 实机验证完成后的交付回填清单

实机验证与调优结束后，请在同一分支 `codex/megamoe-pooled-dispatch` 上完成以下动作：
1. 将实机发现并修复的 `bisheng`/A5 优化改动保留在 `deep_gemm/include/deep_gemm/megamoe_pooled/dispatch/` 与 `tests/megamoe_pooled/`，并在 WSL 复跑 `bash tests/megamoe_pooled/run_dispatch.sh` 确认 Host 单测与 sanitizer 仍全绿；
2. 将 A5 实机正确性结果、冷/热 L2 性能对比表、以及 `PhaseTrace` Send/Recv 瓶颈分析报告补充至 `docs/specs/megamoe-pooled/01-dispatch-validation.md`；
3. 更新 `docs/specs/megamoe-pooled/01-dispatch-internal-open-items.md` 中已完成实测的 I1~I9 状态；
4. 同步远端最新 `origin/codex/megamoe-pooled-dev`（确保无冲突），清理任何临时 `.o`/`.bin`/`.json` 产物，提交并推送 `codex/megamoe-pooled-dispatch` 发起合入评审。
