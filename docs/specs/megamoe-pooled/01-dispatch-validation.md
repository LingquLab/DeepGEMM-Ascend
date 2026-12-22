# ① Dispatch 模块验证报告与上下游联调说明（v2）

## 独立交付状态

2026-12-21 在融合分支 `99f2e41` 基础上验证专家组内轮转与 MTE 游标，22 组 Host 用例通过。运行 [独立测试脚本](../../../tests/megamoe_pooled/run_dispatch.sh) 无需其他四池或 NPU。设备端验收见 [A5 编译与复测](01-dispatch-a5-handoff.md)。

| 验收项 | Host 证据 | 尚需实机或联调验证 |
| --- | --- | --- |
| 数据正确性 | 从 TopK 独立构造预期路由集合，核对行身份、权重位模式、块覆盖、X1/SF1 字节和 shared 哨兵 | A5 上 SIMT 发包、远端落点和跨引擎可见性 |
| 接口与回收 | Engine 配合 HostIO 和 MockConsumer 检查 PlanReady、XReady、RouteReady、ExpertBlockCount、Free、DEnd 及异常退出 | 真 GDone、CEnd、跨池 Abort 和五池 B=1 闭环 |
| 通信与容量 | EP64 逐 rank 检查通信表、队列冲突与布局。两 rank 强制单专家 3072 行容量，验证满载及超限 | 真实 QP 分配、CQ 背压、多专家合计超过单来源 inbox 容量的保护 |
| 性能 | Trace 导出及解码，检查事件顺序 | 固定混合、固定全 URMA、Auto 的同版本 A5 对比，含 16 核 BS=1024 |

## EP64 按 BS 选择机内传输（2026-12-21，待 A5 验证）

多卡 Host 支持 `--backend urma --intra-node auto --urma-min-bs 512`。固定 16 个 D AIV 时，建议先用 512 作为实验阈值。低于阈值时机内走 MTE、跨机走 URMA，达到阈值后两者都走 URMA。保留固定 `--intra-node mte` 和 `--intra-node urma` 做对照。默认行为不启用自动切换。

### 选择依据

历史提交 `7eac99e` 在 8 机 64 卡 Ascend 950DT、CANN 9.3.0.P257 上使用均衡路由，E=384、P=6、H=5120、I=2304、F=1、N_D=16。时钟对齐，预热 10 轮，测量 20 轮。下表为关闭追踪的独立 Dispatch 内核耗时，单位 μs。每轮取最慢 rank 后计算 P50。历史记录未区分 L2 冷热。

| 每卡 BS | 混合 mean | 全 URMA mean | 混合最慢卡 P50 | 全 URMA 最慢卡 P50 |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 80.10 | 81.42 | 89.01 | 89.87 |
| 256 | 109.31 | 109.97 | 120.51 | 122.82 |
| 512 | 156.36 | 155.94 | 171.10 | 169.47 |
| 1024 | 247.35 | 未记录 | 260.21 | 未记录 |

512 是记录中全 URMA 首次同时领先的采样点。平均差仅 0.42 μs，尚未证明优于测量波动。1024 的 239.94 μs 来自 32 核，不能用于确定 16 核阈值。

### 设计评审与集成

1. **决策位置**。由 Host 调用 `dispatch/channel_policy.hpp` 的 `IntraNodePolicy::fullmesh(scheduled_bs)`。输入取全组约定的本轮每卡 BS，空 rank 也使用同一个值。本地有效行数仍写入 `run.shape.num_tokens`。多卡测试在初始化前核对各 rank 的模式、阈值、核数和扫点序列。非均匀生产调用需由入口提供各 rank 共同认可的 BS，未约定时保留固定模式。
2. **通信表**。当 `Tmax` 可达阈值时，初始化一次 TileXR FullMesh 和跨机资源，保留两张只读表。混合表仅将同机 D 输入项替换为 peer memory 的显式基址，清除其 QP 信息，保留 inbox 偏移和 owner。跨机及 D/C Abort 项不变。每次在前轮排空后、下轮启动前选择 `RunConfig.comm_channels_ptr`，不在设备热路径切换，表和注册区存活到使用者全部退出。
3. **公共接口**。现有描述符足够，保持 `RunConfig`、GM 布局、协议版本和核数可配置性。跨机物理 SQ/CQ 号要与 TileXR 实际分配的旋转 QP 一致。五池入口需按真实拓扑识别同机 peer，对两张完整表分别验证 D/C 物理 SQ 和 CQ 互斥，保留 C 返回和控制通道。独立测试假设每机连续 8 个 rank。
4. **上下游**。D 发布 `PlanReady` 后消费者才能读取块计划，routed 数据等 `XReady`，shared 通过 `Block.first` 直读输入。空专家也须发布 `ExpertBlockCount`。C 完成槽内读取后发布 `Free`，D 完成收发和源读排空后发布 `DEnd`。模式切换不改变这些时序。EP64 每来源 inbox 默认上限 3072 行，1024 均衡测试不能替代极端偏斜路由的容量与 Abort 验证。

### 合入与回归

- 已用 Dispatch `6e4e9a0` 与公共分支 `2b900a3` 的临时合并树叠加本次改动验证。WSL 下公共布局、15 项 Dispatch 主机用例、Trace 解码、ASan/UBSan 和 TSan 通过。覆盖阈值两侧、512 等号、自定义阈值、切回混合、跨机与控制描述符隔离。双进程启动测试能拒绝阈值、BS 顺序及长度不一致。CANN 9.2.3 下多卡 Host 和 `dav-3510` 设备对象均编译链接通过。
- 待测 A5 EP64。分别使用固定混合、固定全 URMA 和 auto，位置参数 `N_D=16 Tmax=1024`，指定 `--t-list 32,64,128,256,320,384,448,511,512,513,1024,256 --clock-align 1 --warmup 10 --iters 20`。先跑 `--phase trace` 校验空卡及跨轮复用，再用独立 domain 跑 `--phase msprof`。分别记录复用输入和冷缓存条件，报告最慢卡 P50/P95、首个 routed 块和 DEnd。auto 要与同档固定配置比较，单独核查 1024 的纯 URMA 16 核结果。
- 模块分支通过 A5 独立验收后按总体设计 §6 交付阶段 1 通信批次。公共分支已有阶段 2 W/G/S，阶段 3 再接入 D/C 单卡闭环，阶段 4 联调跨卡。当前只接通独立多卡 Host，五池入口尚未接入自动策略。

## 原始验证记录

- **模块**：① Dispatch 数据传输模块（D 池，AIV）
- **初始公共基线**：基于 `origin/codex/megamoe-pooled-dev`（`651d025`，含 v2 定稿 `MM-001`~`MM-016` 与阶段 0 公共头 `common.hpp`）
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
  - `tests/megamoe_pooled/dispatch_multirank_host.cpp`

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

- **测试环境**：WSL2 Linux 6.18.58.1 x86_64，Ubuntu g++ 11.4.0，Python 3.10.12，`-std=c++20 -Wall -Wextra -Werror`
- **执行命令**：`bash tests/megamoe_pooled/run_dispatch.sh`

| 验证项 | 编译选项 | 结果 | 覆盖范围 |
|---|---|---|---|
| 12 个头文件自包含检查 | `g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsyntax-only` | **PASS** | 6 个公共头及 6 个 Dispatch 头，含 `channel_policy.hpp` |
| Stage 0 布局回归 | `test_common_layout.cpp` (`-O2 -Wall -Wextra -Werror`) | **PASS** | ABI 尺寸/偏移、RegionTable 无重叠、`validate_run_config` |
| Dispatch 功能与打点 | `test_dispatch.cpp` (`-O2 -Wall -Wextra -Werror -pthread`) | **PASS (22/22)** | CPU 多线程模拟、描述符和布局检查 |
| Python `PhaseTrace` 解码校验 | `python3 deep_gemm/mega/dispatch_pooled_trace.py` | **PASS** | 魔数/schema 校验、Send/Recv 包络、TTFB 与 Chrome JSON 导出 |
| AddressSanitizer + UBSan | `test_dispatch.cpp` (`-O1 -g -fsanitize=address,undefined`) | **PASS (22/22)** | 本轮未报告越界、非法移位或其他未定义行为 |
| ThreadSanitizer | `test_dispatch.cpp` (`-O1 -g -fsanitize=thread`, `setarch -R`) | **PASS (22/22)** | 本轮模拟线程未报告数据竞争 |

### 22 组测试用例明细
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
12. `test_arrival_before_slow_count` 检查计数到达较慢时的接收进度。
13. `test_mte_pure_write_multiround_and_trace` 检查 MTE 纯写协议、多轮复用及收发打点。
14. `test_batch_protocol` 检查 SIMT 尾部掩码、批处理及元数据。
15. `test_fast_wqe_bit_layout_and_channel_abi` 检查 WQE 字段、奇数尾行、队列回绕和通道布局。
16. `test_ep64_inbox_layout` 计算 E=384、P=6、H=5120、I=2304、F=1、B=84 的布局。覆盖 Tmax=32/64/128/256/511/512/513/1024，检查 X、SF、Ready 区间和 2 GiB 注册预算。只计算偏移和字节数。
17. `test_ep64_auto_channels` 在 64 个逻辑 rank 上分别构造 16 核通信表，末 rank 本地 T=0。阈值 512 前后和回到 256 时核对 7 个机内 peer、56 个跨机 peer 和 D/C 控制描述符。分别注入 C 返回队列与机内 D 的 SQ 或 CQ 重号，检查全 URMA 拒绝和混合模式放行。
18. `test_zero_copy_sf_wqe` 枚举 1～32 行共 528 次行检查，核对离散源 token、连续目标、160 B 长度、尾组空 SGE、Meta 与 Ready。
19. `test_skew_capacity_abort` 用 R=2、Tmax=513、P=6、H=1024、N_D=4、B=2 固定单专家容量 3072。向无本地输入的 rank 发送 3072 行产生 24 块。再单独发送 3073 行，检查容量错误、源 Abort、对端 PeerAbort 和两端未发布 DEnd。
20. `test_seeded_route_reuse` 用固定种子 20261221 运行 8 轮，轮换空 rank、改变每卡 T、路由、权重、远端送达和 Free 延迟。第一轮集中到专家 0，复用工作区时仅清本地信号。

21. `test_weight_round_send_order` 核对 64 个来源、1～16 个本地专家的排列和逆映射。四个 rank 各有六个专家时，对固定前缀和按到达成块两条路径分别验证 B=1、16 的数据与路由身份。
22. `test_mte_send_cursor` 枚举六个专家的 63 种非空掩码，按 4 行和 32 行分批，逐行核对跨组、空专家和批次边界处的游标。

五池 CPU 集成测试 4 组通过。WSL 使用 CANN 9.2.3 编译并链接了带和不带 TileXR 的 `dispatch_snapshot.asc` 及带 TileXR 的 `full5_profiled_npu.asc`。游标测试在 Host 验证索引计算，SIMT 执行、UB 可见性和时延仍需 A5 实测。

此前 WSL 使用 CANN 9.2.3。带 TileXR 和不带 TileXR 头文件的 `dav-3510` 编译链接均通过，单卡、多卡 Host 程序均链接成功。CPU 模拟另做了 3,200 组 WQE 逐字对比、1,026 组元数据打包对比和 10,000 组混合路径边界对比。这些检查不覆盖设备端可见性、实际队列背压或时延。

---

## 三、历史 A5 实测结果（单卡、8 卡和 64 卡）

以下数据对应各节标注的旧实现。当前 16 核固定模式参考见文首，Auto 的设备端结果待按 [实机复测说明](01-dispatch-a5-handoff.md) 采集。

### 3.1 实机测试环境与构建信息
- **测试集群**：绿区 EP64 集群 B（跳板机 `7.221.134.132:8120` → 8 台计算节点 `7.248.102.57`–`.64`，每机 8 卡 `Ascend950DT` 98 GB HBM，驱动 `25.1.rc5`）
- **容器与工具链**：`deepep_test`，CANN `9.3.0.P257`（同时验证 CANN `9.2.1` + TileXR UDMA 头文件编译通过），`bisheng`（clang 15.0.5，`--npu-arch=dav-3510 --cce-aicore-only -O2 -std=c++20`）+ `ld.lld -m aicorelinux`，宿主 `/usr/bin/g++ -O2 -std=c++20`
- **关键实机适配与修复**（全部限定于 Dispatch 模块与测试宿主，未修改任何 Stage 0 公共头）：
  1. `dispatch_snapshot.asc` 入口由 `__global__ __aicore__` 修正为 `__global__ __mix__(1, 2)`，配合 AIC 空守卫确保 `bisheng` 生成真 MIX 1:2 ELF（同时含 `.Mix_Kernel_Type_*_mix_aic` 与 `*_mix_aiv`），`blockDim=32` 正确拉起 64 AIV（`sub_block_id ∈ {0, 1}`）。
  2. `dispatch/config.hpp` 新增 `detail::mul_u64_safe` 32 位拆分乘法溢出检查，避免 LLVM 降级为 CCE AI Core 未定义符号 `__multi3`。
  3. `dispatch_snapshot_host.cpp` 改用 `aclrtLaunchKernelWithHostArgs`（规避 `aclrtLaunchKernel` 传栈地址引发 `ACL error 507035 / errcode 264`）、支持 `--verify`（6-case 逐字节校验含 `B=1` Mock C 复用）与单进程 `--sweep`（避免反复 `aclrtSetDevice` 15.5 s 初始化开销），并区分 Hot-L2 与 256 MiB flush Cold-L2。

### 3.2 单卡 6-Case 逐字节正确性验证（`7.248.102.58:0`，CANN `9.3.0.P257`）
独立内核（`dispatch_snapshot.o`）与 TileXR UDMA 编译内核（`dispatch_snapshot_tilexr.o`）均 **6/6 PASS**：
1. `case1_common_acceptance_T1_E1_P1_F0_B1`（`N_D=1, T=1, P=1, E=1, F=0, B=1, ep=7`）：**PASS**
2. `case2_main_shape_T256_P6_E6_F1_sentinel`（`N_D=8, T=256, P=6, E=6, F=1, B=32`，含 `0xA5` Shared 零拷贝哨兵）：**PASS**
3. `case3_shared_F2_zero_copy_sentinel`（`N_D=8, T=128, P=4, E=4, F=2, B=16`，`F=2` 仅 1 组 Shared 块且 `X1/SF1` 零改动）：**PASS**
4. `case4_tail_T129_and_empty_experts`（`N_D=8, T=129, P=1, E=6, F=1, B=8`，128+1 尾块 + 空专家 + `-1` 跳过）：**PASS**
5. `case5_multi_round_reuse_ep7_12_19`（`N_D=8, T=130, P=6, E=6, F=1, B=24`，同 workspace 连续 3 轮 `ep=7→12→19` 免清零私有区复用）：**PASS**
6. `b1_mock_c_slot_reuse`（`B=1`，Mock C AIV 延迟释放 `Free[0]=g`，连续复用 6 块零覆写 `mismatch=0`）：**PASS**

### 3.3 单卡性能基线与调优对比（`7.248.102.58:0`，`H=5120, I=2304, P=6, E=6, F=1`，`warmup=10, iters=30`，无打点独立计时，ACL Event `p50` 单位 `us`）

- **基线（`e297f5f`）**：标量 `LD_DEV`/`ST_DEV` 逐项扫描路由、写 `BlockDesc`/`RowDesc`、复制本地 `inbox_meta`、以及每核标量加载 `RunConfig`。
- **优化 v1（`c2e6594`）**：`DeviceIO` UB 批量化——① `stage1_scan_routes_ub` 以 `K_tok≤64` 瓦片 MTE2 批量读 `topk_idx`/`topk_weights`、UB 局部专家直方图（原子操作由 `T*P` 降至每瓦片每触及专家 1 次）+ 32 B 对齐 UB 打包 MTE3 突发写 `src_routes`/`expect`/`return_map`；② `copy_local_src_routes_to_inbox` MTE2/MTE3 批量转换；③ `load_local_inbox_meta_batch` + `write_block_and_rows` UB MTE3 突发写 `BlockDesc`/`RowDesc`。
- **优化 v2（`2610997`）**：在 v1 基础上将 `dispatch_snapshot.asc` 入口 `load_run_config_gm` 改为 AIV MTE2 突发加载（经 L2），消除 96 核同址 DDR 标量读造成的 `148 us` 启动偏斜（`Stage0Reset span` 从 `148.27 us` 降至 `0.17 us`）。

| 配置（`P=6, E=6, F=1`） | 基线 Hot / Cold (`us`) | 优化 v1 Hot / Cold (`us`) | 优化 v2 Hot / Cold (`us`) | 总加速比（Hot / Cold） |
|---|---|---|---|---|
| `N_D=4, T=256`（14 块） | 894.72 / 896.41 | 400.45 / 400.35 | **149.96 / 150.44** | **5.97× / 5.96×** |
| `N_D=8, T=256`（14 块） | 777.73 / 775.08 | 359.65 / 362.93 | **110.86 / 111.01** | **7.02× / 6.98×** |
| `N_D=12, T=256`（14 块） | 714.02 / 708.71 | 346.94 / 345.24 | **94.07 / 93.84** | **7.59× / 7.55×** |
| `N_D=16, T=256`（14 块） | 720.42 / 716.32 | 349.23 / 352.05 | **97.34 / 97.52** | **7.40× / 7.35×** |
| `N_D=8, T=64`（7 块） | 463.10 / 462.18 | 320.66 / 324.04 | **67.57 / 68.22** | **6.85× / 6.77×** |
| `N_D=8, T=128`（7 块） | 589.73 / 582.41 | 350.64 / 350.06 | **80.14 / 79.64** | **7.36× / 7.31×** |
| `N_D=8, T=512`（28 块） | 1264.50 / 1263.18 | 407.68 / 410.94 | **158.15 / 158.13** | **8.00× / 7.99×** |
| `N_D=8, T=1024`（56 块） | 2077.23 / 2080.74 | 522.89 / 523.52 | **275.93 / 276.48** | **7.53× / 7.53×** |

#### 单卡独立 `PhaseTrace` 分阶段对比（`N_D=8`，Hot-L2，仅单独采痕、未计入上表计时）
| 阶段指标 | `T=256` 基线 (`us`) | `T=256` 优化 v2 (`us`) | `T=1024` 基线 (`us`) | `T=1024` 优化 v2 (`us`) |
|---|---|---|---|---|
| `kernel` 总跨度（`DEnd`） | 667.77 | **103.31** | 1936.91 | **266.44** |
| `Stage0Reset span`（核启动偏斜） | 137.48 | **0.17** | 116.41 | **1.03** |
| `Stage1RouteScan span` | 245.54 | **25.61**（9.6×） | 1042.83 | **82.63**（12.6×） |
| `SharedBlockEmit mean`（每块） | 47.24 | **2.12**（22.3×） | 50.39 | **2.29**（22.0×） |
| `RecvPlanEmit mean`（每块） | 66.26 | **10.66**（6.2×） | 66.14 | **10.56**（6.3×） |
| `RecvPayloadCopy mean`（每 640 KB 块） | 14.89 | **8.11**（1.8×） | 14.77 | **7.72**（1.9×） |
| `TTFB: RouteReady / FirstRoutedX` | 386.97 / 573.38 | **31.41 / 75.42** | 1162.64 / 1486.11 | **88.34 / 143.81** |

- **单卡 `N_D` 拐点结论**：`T=256` 下 `N_D=12` 最优（`93.84 us` Cold / `94.07 us` Hot），`N_D=16` 略升至 `97.34 us`（14 块并行度饱和后 barrier 开销微增）；`Hot` 与 `Cold L2` 差异 `< 1 us`（说明主要受限于同步与单块元数据/HBM 顺序流）。

### 3.4 多卡实机验证与调优（8 卡单机 & 64 卡 8 机 EP64，HCCL UBMEM `CommBackend::kMte`）

- **测试宿主**：`tests/megamoe_pooled/dispatch_multirank_host.cpp`（纯 C++ + `-lascendcl -lhccl -lhcomm -lc_sec`，经 `HcclCommMemReg` + `HcclChannelAcquire(COMM_ENGINE_AIV)` + `HcclChannelGetRemoteMems` 获取全 rank UBMEM 远端 VA，配置 `kDispatchInput` / `kAbortControl(kD/kC)` 通道表并调用 `validate_dispatch_config(run, true)`）。
- **正确性覆盖（8 卡 `R=8, E=48` 于 `7.248.102.58`，64 卡 `R=64, E=384` 于 `7.248.102.57`–`.64`）**：
  - 均衡跨 rank 路由 + 末 rank 空输入（`T[R-1]=0`）+ 连续 3 轮复用（`ep=7→12→19`，不清空私有区）+ `0xA5` Shared 零拷贝哨兵 + 全量 `BlockDesc`/`RowDesc`/`X1`/`SF1` 跨卡逐字节核对：
  - **8 卡（`R=8, E=48`）**：`total_err=0 -> PASS`
  - **64 卡（`R=64, E=384`，8 节点 `NODE_0..7_RC=0`）**：`total_err=0 -> PASS`
- **多卡通信发送调优（`3464830`）**：
  - `send_peer_meta`（`kMte`）：由逐行标量 `LD_DEV`/`ST_DEV` + 每专家 `DSB_DDR` 改为 UB 打包 MTE3 突发写远端 UBMEM；
  - `try_send_peer_payload_row`（`kMte`）：由每行 2 次 `mte_copy_bytes`（每行 2 次 `DSB_DDR` 远端阻塞）改为双槽 ping-pong UB MTE2/MTE3 流水线，并在 `send_peer_chunk_ready` 处按 16 行 batch 统一执行 1 次 `pipe_fence(MTE3→S)` + `DSB_DDR`。

| 拓扑与形状（`N_D=8, P=6, F=1`，`warmup=5, iters=20`，跨卡最大 ACL Event `p50 / p95`） | 多卡基线 `p50 / p95` (`us`) | 发送优化后（`3464830`）`p50 / p95` (`us`) | 加速比 |
|---|---|---|---|
| **8 卡单机**（`R=8, E=48, T=64`） | 340.71 / 369.85 | **234.76 / 272.95** | **1.45×** |
| **8 卡单机**（`R=8, E=48, T=128`） | 579.78 / 615.06 | **358.65 / 368.29** | **1.62×** |
| **8 卡单机**（`R=8, E=48, T=256`） | 1027.39 / 1058.24 | **569.24 / 605.19** | **1.80×** |
| **64 卡 8 机**（`R=64, E=384, T=64`） | 2281.69 / 2341.68 | **1909.68 / 1958.54** | **1.19×** |
| **64 卡 8 机**（`R=64, E=384, T=128`） | 2983.64 / 3058.99 | **2214.62 / 2344.74** | **1.35×** |
| **64 卡 8 机**（`R=64, E=384, T=256`） | 4336.94 / 4387.40 | **2899.21 / 2958.59** | **1.50×** |

- **多卡独立 `PhaseTrace` 观察（`T=256, N_D=8, rank=0`）**：
  - 8 卡优化前后：`SendMetaIssue mean` `21.51 → 2.12 us`（**10.1×**），`SendPayloadBatch mean` `49.07 → 21.13 us`（**2.32×**），`FirstRoutedX` TTFB `435.89 → 242.30 us`。
  - 64 卡优化前后：`SendMetaIssue mean` `10.20 → 2.82 us`（**3.62×**），`SendPayloadBatch span` `2395.18 → 1202.95 us`（**1.99×**），`FirstRoutedX` TTFB `2150.19 → 1779.39 us`。
  - **未实测项明确声明**：多机 `kTileXrUrma` 运行时通道建链与 `kMte` 实机对比、以及 `N_D=16` 下 64 卡扫描留待下一轮接入 TileXR Bootstrap 宿主后补充，本文档不作估算。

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
