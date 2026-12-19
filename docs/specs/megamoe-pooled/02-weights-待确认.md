# ② FP4 权重展开：v2 接口对齐审查与待确认事项

开发分支：`codex/megamoe-pooled-weights`  
对标公共分支基线：`origin/codex/megamoe-pooled-dev`（`651d025`，含 `MM-001`~`MM-016` 定稿、Stage 0 `common.hpp` 及 `651d025` 取消 A1 行级流式放行）  
审查日期：2026-12-19

本文件分三部分维护：
1. **跨模块接口阻塞项与方案漏洞（`W-V2-C1`~`W-V2-C8`）**：需与 ③ GMM（公共头文件维护方）及 ① Dispatch 共同确认，必要时通过公共分支小修 PR 补齐 `common.hpp` 与文档；W 不私自修改公共 ABI。
2. **W 模块内部待定与验证项（`W-V2-I1`~`W-V2-I6`）**：在 W 模块内部实现与阶段 1/2 实测中闭环，不要求上下游改动公共协议。
3. **v1 历史事项归档**：记录原 v1 `W-I1`~`W-I8` 的处理去向，避免历史口径混淆。

---

## 一、v2 跨模块接口审查：不明确点与方案漏洞（需 ③/① 联合确认）

| 编号 | 级别 | 问题位置 | 具体问题与风险分析 | 建议修复 / 确认方案 |
|---|---|---|---|---|
| **W-V2-C1** | **阻塞（P0）** | `types.hpp` (`PoolPrivateSizes` / `RegionTable`)、`layout.hpp` (`build_region_table`)、`README.md` §7.2 | `PoolPrivateSizes` 与 `RegionTable` 仅包含 `g_private`、`c_private_progress`、`c_send_staging`、`d_send_staging`、`d_recv_inbox`、`c_return_ctrl`，**完全没有为 W 池（及 S 池）分配私有区 `w_private`**。同时 `README.md` §7.2 严禁设备侧静态可变全局变量，且 W 池 16 个 AIV 可能跨 locality domain 映射，无法使用硬件全局核同步。没有 `w_private`，W 多核无法完成槽内全员汇合（发 `WReady` 前）、空专家决策广播、worker 私有错误汇总及 `WEnd` 退出汇合。 | 由 ③ 在 `PoolPrivateSizes` 新增 `w_private_bytes`（可选同时评估 `s_private_bytes`），在 `RegionTable` 的 `local_signal_zero` 区间内新增 `RegionEntry w_private`（128 B 对齐，每轮入口清零），并纳入 `validate_region_table_non_overlap` 检查。16 核下 W 仅需约 `4.1 KiB`（不含可选微基准计时）。 |
| **W-V2-C2** | **已收口（P0 必改）** | `entry.hpp` (`validate_run_config_status` / `validate_pool_map`) | 1. `validate_run_config_status` 校验了 `wsf_l1 == 0 \|\| wsf_l2 == 0`，但**漏校验 `cfg.w4_l1 == 0 \|\| cfg.w4_l2 == 0`** 及其 128 B 对齐；漏传时设备侧直接空指针访存崩溃。<br>2. `validate_pool_map` 强制 `pool_size[G] >= 1` 却允许 `pool_size[W] == 0`，全五池运行会漏检死锁，单模块不启 AIC 自测又会被拦截。 | **已拍板低成本收口方案**：<br>1. 在 `validate_run_config_status` 补 `w4_l1`/`w4_l2` 非空及 128 B 对齐校验（对齐旧版 `check_weights` 成对校验实践）。<br>2. 给 `validate_pool_map` 增加 `uint32_t required_pool_mask` 参数（全五池默认 5 池全必开，Stage 1 单模块测试仅要求被测池与用到的 Mock 池非零即可）。 |
| **W-V2-C3** | **严重协议漏洞（P0，GMM 分支代码已对齐，待同步公共文档）** | `02-weights.md` vs `03-gmm.md` vs `方案细化待定文档.md` (`MM-016`) + `sync.hpp` (`acquire_signal_eq`) | **空专家处理存在公共文档自相矛盾与确定性死锁漏洞**：`02-weights.md` 要求 G 对空专家先等 `WReady == 1` 再发 `WFree`、W 对 `e >= 3` 跳过搬运仍发 `WReady`；但 `03-gmm.md` 写“空专家直接发 `W1Free`/`W2Free`”，`方案细化待定文档.md` 写“或由 G 直接发释放”，未写明 G 必先等 `WReady[slot] == round`。<br>**核对进展**：已核对 `origin/codex/megamoe-pooled-gmm` 的 `gmm_scheduler.hpp`，GMM 代码实现已采用严格 1:1 锁步（对空专家亦先等 `WReady[slot] == round` 再发 `WFree[slot] = round`），只需将公共文档补齐一致。 | 在 `03-gmm.md`、`02-weights.md`、`README.md` 和 `方案细化待定文档.md` 中**统一冻结 1:1 严格乒乓锁步不变量**：<br>① 对任意 `e ∈ [0, L)`（含空专家），W 先等 `WFree[slot] == round - 1`（`round > 1`），展开或跳过搬运后**始终发布 `WReady[slot] = round`**；<br>② G 对任意 `e ∈ [0, L)`（含 `ExpertBlockCount[e] == 0`）均先等 `WReady[slot] == round`，再发布 `WFree[slot] = round`；<br>③ W 对尚未开工且已见 `ready_epoch == epoch && count == 0` 的 `e < 3` 同样跳过搬运直接发 `WReady[slot] = 1`。 |
| **W-V2-C4** | **明确性缺失（P1，object_id 已与 GMM 对齐）** | `types.hpp` (`RunConfig`)、`constants.hpp` (`ErrorCode` / `ObjectKind`)、`sync.hpp` | 1. `ErrorCode::kWaitTimeout = 5` 已定义，但 **`RunConfig` 中没有 `timeout_cycles` 字段**。<br>2. `ObjectKind::kWeightSlot = 2` 的 `object_id` 编码：`origin/codex/megamoe-pooled-gmm` 已使用 `layer * 3 + slot`（`W1Pool[0..2] = 0..2`、`W2Pool[0..2] = 3..5`），需写入公共头文件固定。<br>3. `sync.hpp` 缺少 `ExpertBlockCountSlot` 的统一读取原语，且 `publish_pool_error_and_abort` 写完 `abort_sig`/`local_stop` 后未附带 `DSB_DDR`。 | 1. 在 `RunConfig` 增加 `uint64_t timeout_cycles`（`0` 表示关闭超时或使用默认值），并在 `constants.hpp` 固定 `W1Pool[0..2] = 0..2`、`W2Pool[0..2] = 3..5`。<br>2. 在 `sync.hpp` 补充 `try_acquire_expert_block_count` 并在 `publish_pool_error_and_abort` 末尾补 `DSB_DDR`。 |
| **W-V2-C5** | **接口缺口（P1 必改）** | `layout.hpp`、`README.md` §7.3 | `layout.hpp` 已提供 `K256` 粒度的 `w1_pool_slice_byte_offset`/`w2_pool_slice_byte_offset` 与专家级 `w4_l1_expert_byte_offset`/`w4_l2_expert_byte_offset`，但**缺少 `W4` 与 `K32` 条带级偏移辅助函数**，W 按 `K32` 均分行维切分（如 GMM1 320 行/核）时无法直接复用 `layout.hpp`。 | 在 `layout.hpp` 补充 `w4_k32_slice_byte_offset`、`w_pool_k32_slice_byte_offset`、`w4_tile_byte_offset`、`w4_l1_slice_byte_offset`、`w4_l2_slice_byte_offset`，并在 `test_common_layout.cpp` 中增加字节级校验。 |
| **W-V2-C6** | **文档/代码不一致（P1 必改）** | `02-weights.md`、`layout.hpp` (`validate_shape`)、`方案细化待定文档.md` | 1. `02-weights.md` 写“`L == 0` 或无路由时同样正常结束”，但 `layout.hpp` `validate_shape` 拒绝 `num_experts == 0`。<br>2. `方案细化待定文档.md` 附录表 `PlanReady` 一行仍残留 v1 文案“G 识别专家发 W1 请求”。<br>（注：沿 `K` 维切分已通过 `K32` 条带粒度在 `02-weights.md` §4.3 闭环，GMM1 严格 320 行/核、GMM2 160/128 行/核，不再存在文档冲突。） | 1. 明确 `L == 0` 由 Host 拒绝启动、设备侧仅作防御性退出；无路由指 `ExpertBlockCount[0..L-1]` 全 0。<br>2. 清理公共文档附录残留的 v1 措辞。 |
| **W-V2-C7** | **已收口（P1 必改）** | `entry.hpp` (`run_weights_pool` / `dispatch_pooled_kernel`)、`types.hpp` (`RunConfig`) | 1. `sizeof(RunConfig)` 超过 2 KiB，CCE 编译器禁止从 `__gm__` lvalue 直接聚合拷贝结构体。<br>2. `entry.hpp` 将 5 个池入口声明为非 `inline` 函数；核对 GMM/Combine 分支均已采用头文件 `inline __aicore__` 实现。 | **已拍板沿用旧版 DeepGEMM 经验收口**：<br>1. 五池统一走**单 TU 头文件内联编译**（`inline __aicore__`），不走多 `.rel.o` 跨翻译单元链接。<br>2. 保留 `run_weights_pool(const RunConfig&, ...)` 与现有 `dispatch_pooled_kernel` 兼容，同时提供 `__gm__ const RunConfig*` 重载；设备侧进入后仅标量读取本池所需字段到轻量局部结构，避免 2 KiB 栈拷贝与 CCE 聚合拷贝限制。 |
| **W-V2-C8** | **跨引擎验证边界（P2）** | `tests/megamoe_pooled/visibility_probe_stage0.asc`、`sync.hpp` | Stage 0 Probe 2a 验证了“单 AIV (`MTE3 -> PIPE_S` + `DSB_DDR`) → 单 AIC (`MTE2`)”，但 v2 实际运行中 W 池是**跨 domain 的 16 个 AIV 并发写同一槽 → 各自 `release_signal_after_mte3` 写 `w_private` → worker 0 `acquire_signal_eq` 汇合 → worker 0 `release_signal_after_pipe_s` 发布 `WReady` → 32 AIC 并发 `MTE2` 读取**，存在一级“多 AIV 写者经由协调者 AIV 传递到 AIC”的传递可见性链条，尚未在 A5 实机探针覆盖。 | 在阶段 2（或扩展 Stage 0 探针）补测“跨 domain 多 AIV 并发写不同子片 → worker 0 汇合发 `WReady` → 跨域 AIC `MTE2` 校验全片字节”，验证传递可见性无遗漏。 |

---

## 二、v2 W 模块内部待确认与调优事项（W 池内闭环）

| 编号 | 内部事项 | 当前方案与验证标准 |
|---|---|---|
| **W-V2-I1** | 沿 `K` 维按 `K32` 条带均分与列块遍历 | 默认沿 `K` 维按 `K32` 条带均分给 `pool_size` 个 worker（16 核下 GMM1 严格 `10 × K32` = 320 行/核，GMM2 为 `5/4 × K32` = 160/128 行/核），每核遍历全列 `n = 0..N/512-1`。阶段 1/2 对比 `K32` 行切分与 2D 切分在实机带宽与耗时上的差异。 |
| **W-V2-I2** | 跨列连续双缓冲流水（`max=K128` 192 KiB / `max=K160` 240 KiB） | 相比 v1 每 `K256` 片一次 `MTE3 -> PIPE_S` + `DSB_DDR` + GM 写，v2 在单槽内跨 chunk 与跨列连续双缓冲，仅在槽末尾执行 1 次 `MTE3 -> PIPE_S`。默认 `max=K128`（192 KiB 安全预算），保留 `max=K160`（240 KiB，GMM1 每列 `2 × K160` 零尾片）与 `max=K64` 对照模板；需单独核对 4 组私有 PipeEvent 配对及中途 `Abort` 排空路径。 |
| **W-V2-I3** | 初始 6 槽与稳态选槽优先级 | 默认按 `(expert_id ASC, layer ASC)` 选槽（`W1[0] → W2[0] → W1[1] → W2[1] → W1[2] → W2[2]`），保证早专家最快走通 G1→S→G2 且 W1 不被同专家 W2 饿死。阶段 2 与真实 G+S 联调时，对比 `W1[0]→W1[1]→W2[0]`（尤其 `F=0` 无 shared 场景）的端到端延迟。 |
| **W-V2-I4** | `WFree` 与 `poll_any_stop` 轮询退避策略 | `poll_any_stop` 在 EP64 下每次遍历 `1 + 5 + 64 = 70` 个无缓存 GM 信号。拟采用“协调者 `local_id == 0` 带 `backoff(64)` 轮询 `WFree` 与 `poll_any_stop` 并镜像到 `CoordinatorSlot`，其余 worker 仅退避轮询 `CoordinatorSlot` + 低频兜底查 `LocalStop`”，防止控制面抢占 GM 带宽。 |
| **W-V2-I5** | L2 缓存提示与多池竞争消融 | 初版沿用 `NOTALLOC_KEEP`（读 `W4`）+ `NORMAL_FIRST_VICTIM`（写 `WPool`），保证正确性不依赖 L2 驻留（`MM-004`）。阶段 2/3 与真实 G/S/D/C 并行后再做 `WPool` 写策略消融。 |
| **W-V2-I6** | 旧 v1 代码清理与阶段 1 测试迁移 | 待本分支同步 `origin/codex/megamoe-pooled-dev` 及 `W-V2-C1`~`W-V2-C5` 结论落地后，移除旧 v1 的 `deep_gemm/include/deep_gemm/pooled/weights/` 与 `tests/pooled_weights/`，在新路径 `deep_gemm/include/deep_gemm/megamoe_pooled/weights/` 与 `tests/megamoe_pooled/` 完成阶段 1 验收。 |

---

## 三、原 v1 内部待确认事项（2026-12-18）归档去向

| 原编号 | v1 事项 | v2 归档去向 |
|---|---|---|
| W-I1 | 16 AIV 核数与按 K256 片分配 | 16 AIV 开发配置沿用；槽内切分升级为 `W-V2-I1`（沿 `K` 维按 `K32` 条带均分：GMM1 严格 320 行/核，GMM2 160/128 行/核）。 |
| W-I2 | K256 / K128 / K64 流水选择 | 沿用 K128 为默认开发配置（K64/K256 保留对照），并升级为 `W-V2-I2` 槽内连续双缓冲。v1 实测报告保留于 [results/02-weights-20261218.md](results/02-weights-20261218.md) 仅作历史参考。 |
| W-I3 | `Req` 槽发现与 `WDone` 汇合 | `Req` 与 `WDone` 已随 `MM-016` 废弃；转为 3+3 固定槽协调者模式（依赖 `W-V2-C1` `w_private` 与 `W-V2-I3`）。 |
| W-I4 | L2 缓存提示与工作集口径 | 转为 `W-V2-I5`，服从 `MM-004` 协议解耦原则。 |
| W-I5 | UB 分区与 event ID 排空 | 转为 `W-V2-I2`（新增跨子片复用的 `PIPE_V -> PIPE_MTE2` 与 `PIPE_MTE3 -> PIPE_V` 配对检查）。 |
| W-I6 | v1 模拟 G 检查顺序修正 | 已在 v1 关闭；v2 阶段 1 将使用公共 `mock_gmm_pool` 严格按 1:1 `WReady`/`WFree` 乒乓验证。 |
| W-I7 | 首错汇总、超时与计时边界 | 公共 `Error[5]`/`Abort[5]` 已由 `MM-005` 冻结；超时字段与 `object_id` 编码缺口升级为跨模块事项 `W-V2-C4`。 |
| W-I8 | 独立测试与性能报告 | 转为 `W-V2-I6` 与阶段 1/2 验收计划，v1 报告仅作历史内核基线。 |
