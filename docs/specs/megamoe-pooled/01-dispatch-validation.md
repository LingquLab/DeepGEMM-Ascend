# ① Dispatch 模块验证报告与上下游联调说明（v2）

- **模块**：① Dispatch 数据传输模块（D 池，AIV）
- **基线提交**：基于 `origin/codex/megamoe-pooled-dev`（`651d025`，含 v2 定稿 `MM-001`~`MM-016` 与阶段 0 公共头 `common.hpp`）
- **代码位置**：
  - `deep_gemm/include/deep_gemm/megamoe_pooled/dispatch/trace.hpp`
  - `deep_gemm/include/deep_gemm/megamoe_pooled/dispatch/config.hpp`
  - `deep_gemm/include/deep_gemm/megamoe_pooled/dispatch/engine.hpp`
  - `deep_gemm/include/deep_gemm/megamoe_pooled/dispatch/transport.hpp`
  - `deep_gemm/include/deep_gemm/megamoe_pooled/dispatch/dispatch.hpp`
  - `deep_gemm/mega/dispatch_pooled_trace.py`
- **测试位置**：
  - `tests/megamoe_pooled/test_dispatch.cpp`
  - `tests/megamoe_pooled/run_dispatch.sh`
  - `tests/megamoe_pooled/dispatch_snapshot.asc`
  - `tests/megamoe_pooled/dispatch_snapshot_host.cpp`

---

## 一、与远端 v2 公共协议冲突排查与评审结论

| 核查项 | 检查结果与处理方式 |
|---|---|
| 公共头文件唯一性（`MM-013`） | 旧设计草案曾拟临时定义 `dispatch_types.hpp` 与 4 B/24 B 步长宏；现已全部移除，严格 `#include <deep_gemm/megamoe_pooled/common.hpp>`，零私有 ABI 副本，且落位至规范子目录 `megamoe_pooled/dispatch/`。 |
| `ExpertBlockCount[0..L-1]` 发布（`MM-016`） | 旧设计草案遗漏该字段；现已在 Stage 2 源计数归约完成后立即按 128 B `ExpertBlockCountSlot` 发布（`count` → `DSB_DDR` → `ready_epoch = epoch`，含 0 行空专家），第一时间解耦 W 池空专家跳过与 G 池整专家释放。 |
| Shared 双零拷贝（`MM-012`） | 旧设计草案初版默认拷贝 shared 到 `X1/SF1`；现已严格按 v2 定稿在 Stage 1b 优先发射 shared 块并完全跳过 `X1/SF1` 搬运，发 `PlanReady` 后直发 `XReady`。 |
| 私有区非清零与跨轮复用（`MM-006`） | 审出 `d_send_staging` 与 `d_recv_inbox` 位于 `zero_local_signals_host` 范围之外；通过在 `d_send_staging` 内采用 64 位 `(epoch, phase)` 每核 128 B Barrier 与 Stage 0 并行复位，以及 `inbox_counts`/`inbox_chunk_ready` 带 `epoch` 标签，实现跨轮免清零安全复用。 |
| 紧凑 `return_id` 与 64 位校验（`MM-011`） | 支持缺省 `p * Tmax + t`（8 B 紧凑元数据）与紧凑递增 `return_id`（`kFlagCompactReturnId`，16 B 扩展元数据）双模式；强制按 64 位读取 `topk_idx`，精准拦截高 32 位非零越界；远端行严格按 `Tmax`（绝不按本地 `T[r]`）校验。 |
| 建议反馈给公共入口（非阻塞） | 公共 `entry.hpp::validate_run_config_status` 仅在 `F > 0` 时校验 `input_x`/`input_x_sf` 非空，且仅校验 C 的 `kAbortControl` 全 rank 连通；Dispatch 已在 `dispatch::validate_dispatch_config` 中补充 `T[r] > 0` 输入指针校验、`pool_size[kD] >= 1`、私有区字节下限及 D 侧发送源注册与 `kAbortControl` 校验，未修改公共 `entry.hpp`。另 `RunConfig::flags` 的 `kFlagCompactReturnId`（bit 0）建议后续由 ③ GMM 在 `constants.hpp` 统一登记位号。 |

---

## 二、WSL / Host 编译与正确性验证结果（实测）

- **测试环境**：WSL2 Linux 6.18.58 x86_64，`g++ (Ubuntu 11.x)`，`-std=c++20 -Wall -Wextra -Werror`
- **执行命令**：`bash tests/megamoe_pooled/run_dispatch.sh`

| 验证项 | 编译选项 | 结果 | 覆盖范围 |
|---|---|---|---|
| 11 个头文件自包含检查 | `g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsyntax-only` | **PASS** | 6 个 Stage 0 公共头 + 5 个 Dispatch 模块头（含 `trace.hpp`） |
| Stage 0 布局回归 | `test_common_layout.cpp` (`-O2 -Wall -Wextra -Werror`) | **PASS** | ABI 尺寸/偏移、RegionTable 无重叠、`validate_run_config` |
| Dispatch 全量功能与打点测试（O2） | `test_dispatch.cpp` (`-O2 -Wall -Wextra -Werror -pthread`) | **PASS (11/11)** | 见下表（含 16/32 卡拓扑、单核多 QP、Send/Recv 打点） |
| Python `PhaseTrace` 解码校验 | `python3 deep_gemm/mega/dispatch_pooled_trace.py` | **PASS** | 魔数/schema 校验、Send/Recv 包络、TTFB 与 Chrome JSON 导出 |
| AddressSanitizer + UBSan | `test_dispatch.cpp` (`-O1 -g -fsanitize=address,undefined`) | **PASS (11/11)** | 越界、空指针、`P=32` 移位 UB、内存安全 |
| ThreadSanitizer | `test_dispatch.cpp` (`-O1 -g -fsanitize=thread`, `setarch -R`) | **PASS (11/11)** | 多核并发、`N_D=1..8`、`R=1..32`、无数据竞争 |

### 11 组测试用例明细
1. `test_common_acceptance_example`：`README.md` 共同验收样例（`R=1, E=1, T=1, P=1, F=0, B=1, H=5120, I=2304, epoch=7`）。
2. `test_duplicate_expert_and_skip_neg1`：`TopK=[13, -1, 13]`，`Expect=0b101`，插桩验证位置 1 权重绝对不被读取。
3. `test_compact_return_id_and_p32`：`P=32` 全有效（`Expect=0xffffffffu`）与 `R=1/4` 非默认紧凑 `return_id`（16 B 线元数据）。
4. `test_129_rows_tail_and_b1_hold_free`：129 行拆 128+1、`ExpertBlockCount=2`；`B=1` 扣住 `Free[0]=0` 20 ms 确认槽 0 零覆写，再测大 `B=8` 平铺。
5. `test_shared_zero_copy_f1_and_f2`：`F=1/2` 均只生成 1 组 shared 块；向 `X1`/`SF1` 预填 `0xA5` 哨兵证实零字节改动（`MM-012`）。
6. `test_zero_tokens_remote_and_all_empty`：`T[0]=0`（空指针）代算远端大 `token=19` 且无空 shared 块；全空集群 `nblocks=0`、`ExpertBlockCount` 全 0 正常发 `DEnd`。
7. `test_multirank_concurrency_and_deadlock_freedom`：`R=4`、`N_D∈{1,4,8}`、`B∈{1,2,4}`、`F=1`、含空专家与 `alpha=0.0f`、延迟/乱序 `Free` 与远端延迟注入，零死锁且逐字节校验通过。
8. `test_multi_round_reuse_and_cumulative_stats`：同 workspace 连续 3 轮（`epoch=7 → 12 → 19`）仅清零局部信号、不清零 `d_send_staging`/`d_recv_inbox`，验证 `[T[r], Tmax)` 尾部不触碰且累计统计准确。
9. `test_errors_aborts_and_config_validation`：64 位非法 `topk_idx`（含 `0x1_00000000` / `0x1_FFFFFFFF` / `-2` / `E`）、`src_slot_cap` 超限、多卡 `PeerAbort` 广播、外部池 `Abort` 触发转发、传输错误注入及 `validate_dispatch_config` 负向拦截。
10. `test_dispatch_trace_send_recv_and_zero_overhead`：编译期关闭零开销静态断言、多卡延迟发送/延迟 `Free` 下的全量 Send/Recv `PhaseTrace` 采集（`kPhaseTraceMagic` 校验、`dropped==0`、`start<=begin<=end<=stop`、Send/Recv 包络与 TTFB 锚点）、`B=1` 扣住 `Free[0]` 15 ms 仅生成 1 条合并 `kRecvFreeWait` 记录（零刷屏）、以及二进制导出与 Python 解码器联动验证。
11. `test_16_and_32_rank_topologies`：`R=16`（2×8，`N_D=4`）与 `R=32`（4×8，`N_D=2`）跨机全量逐字节验证（含空 rank `T=0` 与 `-1` 跳过），以及 `R=32, N_D=16` 单核多物理 QP（FullMesh QP + Network QP 共存放行，超 `kMaxDataQueuesPerWorker=4` 拦截）校验。

---

## 三、Ascend A5 实机性能测试状态声明（未实测部分明确标记）

- **本地 WSL 环境无 Ascend NPU 与 `bisheng` 编译器**，因此 `dispatch_snapshot.asc` / `dispatch_snapshot_host.cpp` 的 Ascend A5 实机编译、单卡冷/热 L2 带宽扫描（`N_D ∈ {4, 8, 12, 16}`、`K_rows ∈ {1, 2, 4}`）以及 8 卡/64 卡多机通信后端消融（`kMte` vs `kTileXrUrma`）**尚未在 Ascend A5 实机执行**，本文档不包含任何估算的微秒级实测耗时。
- A5 实机测试命令已固化于 `tests/megamoe_pooled/dispatch_snapshot_host.cpp` 文件头部注释中，接入 A5 环境后可直接编译执行并记录预热次数、正式轮数、冷/热 L2 与耗时分布。

---

## 四、与上下游模块（W / G / S / C）联调接口说明

1. **Host 启动顺序**：
   - 使用 `dispatch::recommended_dispatch_private_sizes(shape, compact_return_id)` 填充 `PoolPrivateSizes::d_send_staging_bytes` 与 `d_recv_inbox_bytes`，再调用公共 `build_region_table(shape, priv, run.regions)`；
   - 启动前调用 `dispatch::validate_dispatch_config(run, require_comm_table)`（内部自动先调用公共 `validate_run_config`）；
   - 仅在新建 workspace 时清零一次 `d_send_staging`/`d_recv_inbox`（`reset_dispatch_private_host`），后续每轮只需按 `MM-006` 调用 `zero_local_signals_host` 并递增 `run.epoch`。
2. **设备侧接入**：
   - `#include <deep_gemm/megamoe_pooled/dispatch/dispatch.hpp>`，将 `run_dispatch_pool` 传入 `entry.hpp` 的 `dispatch_pooled_kernel(run, run_dispatch_pool, ...)` 即可接入五池统一入口。
3. **下游依赖信号契约**：
   - **② Weights & ③ GMM**：等待 `ExpertBlockCount[e].ready_epoch == epoch` 获取各本地 routed 专家块数 `count`（空专家为 0）；
   - **③ GMM1 / ④ SwiGLU / ⑤ Combine**：等待 `PlanReady[s] == g` 后读取 `Block[s]` 与 `Row[s, 0..valid-1]`；G1 等待 `XReady[s] == g` 后读取 `X1/SF1`（`kind == kShared` 时直接按 `Block.first` 读取只读 `input_x`/`input_x_sf`）；
   - **⑤ Combine**：等待 `RouteReady == epoch` 后读取 `[0, T[r])` 范围的 `Expect`/`ReturnMap`（只认 `ReturnMap` 与 `Row.return_id`，兼容默认与紧凑模式）；释放槽 `s` 时写 `block_free[s] = g`；
   - **退出与异常**：收到 `DEnd == epoch` 后读 `nblocks` 核对总块数；`DEnd` 后若发生异常，由 C 接管跨 rank `PeerAbort` 广播。
