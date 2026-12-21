# ② FP4 权重展开 · 固定 3+3 双权重池主动预展开

[总设计与 GM 信号表](README.md) · v2 定稿对齐版（基线 `origin/codex/megamoe-pooled-dev@651d025`，`MM-001`~`MM-016` + Stage 0 `common.hpp`） · W 池负责人

直接对接 [GMM](03-gmm.md)，并读取 [Dispatch](01-dispatch.md) 发布的 `ExpertBlockCount` 以跳过已确认为 0 行的空专家。

> 2026-12-19 新增用户授权的单模块6+6常驻优化，见[独立版本设计](02-weights-resident6.md)和[单卡验证报告](results/02-weights-resident6-20261219.md)。该入口不替代本文件公共v2 3+3协议，尚未接入真实GMM。

## 1. 交付边界与核心机制（`MM-008`/`MM-016`）

> **合入与分支迁移约束**：本分支旧提交 `17070d9` 基于已废弃的 v1 动态 `Req` 协议与私有 `contract.hpp`，禁止直接合入 `codex/megamoe-pooled-dev`。Stage 0 公共头文件 `deep_gemm/include/deep_gemm/megamoe_pooled/common.hpp` 已在公共分支落地（`19c7d2c` / `651d025`）。W 模块需基于最新 `codex/megamoe-pooled-dev` 复用内部已验证的 K128 FP4→FP8 UB 展开内核，按下方 v2 协议以单 TU 头文件内联方式实现 `run_weights_pool` 并进入阶段 1 合入（见 [README §6、§7](README.md)）。

v2 取消原 v1 的“G 临时写 `Req[u]` → W 被动接单 → 按片发 `WReady[u,n,k]` + `WDone[u]`”模式。W 池与 G 池遵守固定静态约定：

1. **固定 6 个物理权重槽（W1/W2 独立分池）**：
   - `W1Pool[0..2]`：3 槽专供 GMM1，每槽固定 `2 × I × H` 字节（样例 `H=5120, I=2304` 下 22.5 MiB × 3 = 67.5 MiB）；
   - `W2Pool[0..2]`：3 槽专供 GMM2，每槽固定 `I × H` 字节（样例下 11.25 MiB × 3 = 33.75 MiB）；合计 101.25 MiB。
2. **启动即按本地专家号递增主动预展开**：共享专家权重为预处理 FP8，不经过 W 池、不占 3+3 槽（由 G 直读并最先算）。算子启动后，W 池不等路由到达、不等 G 下单，直接按本地 routed 专家号 `e = 0, 1, ..., L-1` 映射 `slot = weight_slot(e) = e % 3`、`round = weight_round(e) = 1 + e / 3`，先将前 `min(3, L)` 个专家预填进 `W1Pool` 和 `W2Pool`（内部调度优先保证当前急需的 W1 不被 W2 饿死）。
3. **整专家消费完才换槽**：专家 `e` 填入后一直驻留，直到 G 确认该专家全部行块消费完毕并发布 `W1Free[slot] = round` 或 `W2Free[slot] = round`，W 才覆写该槽填充专家 `e + 3`（下一轮 `round + 1`）。
4. **整槽就绪与正交并发**：公共分支 `651d025` 已取消按 `K256` 行流式放行（原 A1 方案），初版与终版统一采用**整槽就绪**。G 池 AIC 看到整槽信号后沿 `N512` 列并发消费；W 池多核沿 **`K`（行）维按最小物理分形 `K32`（32 行）均分切分**并遍历各 `N512` 列块（16 核下 GMM1 严格 `320` 行/核，GMM2 为 `160/128` 行/核，全员满载且与 `MM-016` 正交并行定义一致）。

| 权重池 | 整层 K（行） | 整层 N（列） | `N/512` 列数 | `K/32` 条带数 | 槽数 | 单槽字节（样例 `H=5120, I=2304`） |
|---|---:|---:|---:|---:|---:|---:|
| `W1Pool[3]`（GMM1） | `H`（5120） | `2I`（4608） | 9 | 160（16 核均分 10 条 = 320 行/核） | 3 | `2 × I × H` = 22.5 MiB |
| `W2Pool[3]`（GMM2） | `I`（2304） | `H`（5120） | 10 | 72（16 核分 5/4 条 = 160/128 行/核） | 3 | `I × H` = 11.25 MiB |

## 2. GM 数据与数值约定

| 对象 | 物理次序、步长与访问权 | `common.hpp` 接口 |
|---|---|---|
| `W4[layer, expert]` | 外部只读，按 `uint8` 解释打包字节，物理视图 `[N/512, K/32, 512, 16]` | `run.w4_l1`、`run.w4_l2`、`w4_l1_expert_byte_offset`、`w4_l2_expert_byte_offset` |
| `W1Pool[slot]` / `W2Pool[slot]` | W 写、G 读，`E4M3FN[N/512, K/32, 512, 32]`，片 `(n, k)` 相对槽基址 64 位偏移恒为 `(n × K + 256 × k) × 512`（128 KiB 连续） | `regions.w1_pool`、`regions.w2_pool`、`w1_pool_slice_byte_offset`、`w2_pool_slice_byte_offset`、`weight_tile_byte_offset` |
| `WSF[layer, expert]` | 由 G 直接读取 `int16[N/512, K/64, 512]`，W 不读写也不产生第二份 scale | `run.wsf_l1`、`run.wsf_l2`（W 不访问） |
| `ExpertBlockCount[e]` | D 写、G/W 只读，128 B 隔离 `ExpertBlockCountSlot{count, ready_epoch}` | `regions.expert_block_count`、`expert_count_slot_ptr` |
| `W1Ready[3]` / `W2Ready[3]` | W 唯一写、G 读，128 B 隔离 `SignalSlot`，值域为 `round = 1 + e / 3` | `regions.w1_ready`、`regions.w2_ready`、`signal_ptr` |
| `W1Free[3]` / `W2Free[3]` | G 唯一写、W 读，128 B 隔离 `SignalSlot`，值域为 `round = 1 + e / 3` | `regions.w1_free`、`regions.w2_free`、`signal_ptr` |
| `WEnd` | W 唯一写、入口读，128 B 隔离 `SignalSlot`，值为 `run.epoch` | `regions.w_end`、`signal_ptr` |
| `Error[5]` / `Abort[5]` / `LocalStop` / `PeerAbort[R]` | 128 B 隔离，W 池固定 `PoolId::kWeights`（1）；仅 W 池唯一发布者写 `Error[1]`/`Abort[1]`/`LocalStop` | `poll_any_stop`、`publish_pool_error` |

以片 `n`、片内通道 `c` 和 `K` 方向元素 `d` 为例，输入索引为 `[n, d/32, c, (d%32)/2]`（偶 `d` 取低 4 位、奇 `d` 取高 4 位），输出索引为 `[n, d/32, c, d%32]`。GMM1 的 gate/up 排列已由预处理完成，展开保持原序。

4 位编码 `v` 对应的 FP8 输出字节为 `((v & 8) << 4) | ((v & 7) << 2)`（E2M1 数值除以 64）。外部预处理已给普通权重 scale 指数加 6，特殊值 255 保留；W 与 G 均不得再次补偿。验收覆盖正负零及全部 16 种编码（256 种打包字节）。

## 3. 发布、复用门铃、空专家与退出协议（`MM-001`/`MM-002`/`MM-005`/`MM-006`/`MM-015`）

所有跨池信号按 **128 B 隔离步长**（`kSignalStrideBytes = 128`），统一调用 `sync.hpp` 原语：发布前汇合 `PIPE_MTE3 -> PIPE_S` + `DSB_DDR` + `asc_store_dev`（`release_signal_after_mte3` / `release_signal_after_pipe_s`）；接收方通过 `acquire_signal_eq`（`asc_load_dev == expected` + `DSB_DDR`）精确观察代次。禁止普通指针赋值 + `dcci` 或裸 `volatile` 轮询。

1. **统一整槽就绪发布**：单槽内专家 `e` 的全部 `(n, k)` 片由 W 池多核并发写完、所有 worker 排空 `PIPE_MTE3 -> PIPE_S` 并在池内汇合后，由单一发布者（`local_id == 0`）发布 1 个整槽信号 `W1Ready[slot] = round`（或 `W2Ready[slot] = round`）。全池固定 12 个 128 B 权重槽信号，无按 `K256` 行细粒度信号。
2. **发布后允许访问集合与门铃规则（`MM-015`）**：发布第 `round` 轮就绪信号前，W 必须结束全部 worker 对该槽 `W1Pool[slot]` / `W2Pool[slot]` 的写入和在途搬运；发布后严禁再读写该槽权重或重发旧信号，**仅允许只读轮询对应的 `W1Free[slot]` / `W2Free[slot]` 门铃**。只有观察到 `W1Free[slot] == round`（或 `W2Free[slot] == round`）后，才允许覆写该槽填充专家 `e + 3`（下一轮 `round + 1`）。
3. **空专家 1:1 乒乓锁步规则（需与 G 联合确认闭环，见审查项 `W-V2-C3`）**：
   - W 对任意轮次 `round > 1` 必须先等到 `WFree[slot] == round - 1`；
   - 开始处理专家 `e` 前，由协调者（`local_id == 0`）采样一次 `ExpertBlockCount[e]`（`acquire_signal_eq(&slot->ready_epoch, epoch)` 后以 `DeviceMemOps::load32(&slot->count)` 读 `count`）并向全池广播“展开或跳过”决策，保证池内所有 worker 视图一致；
   - 若已确认 `ready_epoch == epoch && count == 0`（无论 `e >= 3` 或尚未开工的 `e < 3`），W 跳过 FP4→FP8 数据搬运，直接发布 `WReady[slot] = round`；否则执行全槽展开、池内汇合后再发布 `WReady[slot] = round`；
   - **关键不变量**：G 即使观察到 `ExpertBlockCount[e] == 0`，也**必须先等到 `WReady[slot] == round` 再发布 `WFree[slot] = round`**，绝不能跳过等 `WReady` 直接连续写 `WFree[slot] = round` 与 `round + 1`，否则在 `acquire_signal_eq` 精确相等语义下会覆盖旧轮释放信号导致死锁，或与在途 MTE3 写发生竞争。
4. **正常退出**：当 `e + 3 >= L` 时该槽不再覆写，W 不等待最后一批专家的 `W1Free`/`W2Free`。全部 `L` 个本地 routed 专家的 W1 与 W2 均已发布 `WReady`、全池 worker 写入排空并汇合后，由 `local_id == 0` 发布 `WEnd = epoch`。若防御性遇到 `L == 0`（当前 `validate_shape` 拒绝 `num_experts == 0`，见 `W-V2-C6`），直接汇合并发布 `WEnd = epoch`。
5. **异常与中止**：所有 `WFree` 等待点、池内汇合等待点及任务切片间隔均检查停止信号（`poll_any_stop(run)` 覆盖 `LocalStop`、`Abort[5]`、`PeerAbort[R]`）。命中异常或外部中止后，各 worker 立即停领新任务、排空自身已发 MTE2/MTE3、不发布伪造的 `WReady` 或 `WEnd`；错误明细写入私有槽后由唯一发布者（`local_id == 0`）调用 `publish_pool_error` 写 `Error[1]` 并发布 `Abort[1] = epoch` 与 `LocalStop = epoch`。

## 4. 模块内部详细设计（v2 适配方案）

### 4.1 代码落位、调用入口与资源边界

- **目录、编译与头文件约束（沿用旧版 DeepGEMM 单 TU 头文件内联经验，收口 `W-V2-C7`）**：遵守 `README.md` §6.2 与 §7.1，W 模块实现位于 `deep_gemm/include/deep_gemm/megamoe_pooled/weights/`，唯一公共依赖为 `#include <deep_gemm/megamoe_pooled/common.hpp>`，采用 **单 TU header-only `inline __aicore__` 编译形态**（与仓库既有 `deep_gemm/include/deep_gemm/mega_moe.hpp` 保持一致，不走多 `.rel.o` 跨翻译单元链接），不保留旧 `deep_gemm/pooled/weights/contract.hpp` 等私有协议副本，不使用设备侧静态可变全局变量。
- **标准池入口与低成本传参（收口 `W-V2-C7`）**：实现 `entry.hpp` 声明的 `inline __aicore__ void run_weights_pool(const RunConfig& run, uint32_t local_id, uint32_t pool_size)`（与 GMM/Combine 的单 TU 内联实现对齐，可直接接入 `dispatch_pooled_kernel`），同时提供 `__gm__ const RunConfig*` 重载入口；设备侧进入后仅显式标量读取本池所需的 `epoch`、`shape`、`w4_l1`/`w4_l2` 与相关 `RegionEntry` 字段到轻量局部计划结构（约 160 B），避免 2 KiB 栈拷贝与 CCE 禁止从 `__gm__` lvalue 聚合拷贝的限制。不假定物理 AIC/AIV 核号、固定起始核号或同 locality domain（`make_pool_map` 分配下 W 的 16 个 AIV 可能横跨 domain 0 与 domain 1）。
- **Host 启动校验口径（收口 `W-V2-C2`）**：`validate_run_config_status` 补齐 `w4_l1`/`w4_l2` 非空及 128 B 对齐校验；`validate_pool_map` 增加 `uint32_t required_pool_mask` 参数——全五池运行默认要求 `D/W/G/S/C` 全部 `>= 1`，阶段 1 单模块测试仅要求被测池及启用的 Mock 池 `>= 1`。
- **默认配置与通用性**：默认采用实测最优的 **16 个不同 AIC 对应的 AIV0（推荐双域均衡 `AIC 0..7 + 16..23`）、连续双缓冲 `K160`（`kDefaultMaxChunkK32 = 5u`，240 KiB UB）**，同时支持 `1 <= pool_size <= 64` 任意配置（覆盖 `1, 3, 7, 16` 等非整除核数），保留 `K128`（192 KiB UB）与 `K64` 对照模板路径。
- **片上资源**：W 仅使用 AIV 向量与搬运资源，不占用 AIC、L1、L0A/B/C。默认 K160 每核 UB 数据暂存 240 KiB（`<= 256 KiB`，已在 `dav-3510` 实机编译与单卡验证通过；K128 备选为 192 KiB），内部 PipeEvent ID 完全模块私有。

### 4.2 W 池私有状态区 `w_private`（方案 A 已于 `59a8eee` 获批，待 ③ 统一落地 `dev`）

因 `README.md` §7.2 严禁设备侧可变全局变量，且 W 池多核需跨 locality domain 完成槽级汇合、空专家决策广播、首错上报与退出协调，W 池在 `RegionTable` 中拥有独立私有区 `w_private`（由 `PoolPrivateSizes::w_private_bytes` 声明，归入 `local_signal_zero` 每轮清零范围，128 B 对齐）：

| 子区域 | 尺寸与隔离 | 写方 → 读方 | 用途 |
|---|---|---|---|
| `CoordinatorSlot` | 1 × 128 B | `local_id == 0` → 全体 W worker | 发布当前激活槽命令 `(step_seq, cmd_kind, layer_idx, expert, slot, round, stop_epoch)`；末槽直接下发 `kCmdExpandAndFinish` 合并退出 |
| `BarrierDoneCount`（复用 `WorkerDoneSlot[0]`） | 1 × 128 B | worker `1..pool_size-1`（`asc_atomic_add`）→ `local_id == 0` | 独立 128 B 隔离单字到达计数器，避免 15 槽顺序轮询；到达 `expand_seq × (pool_size - 1)` 后立即发布 `WReady`（末槽紧随同一次 `DSB_DDR` 融合发布 `WEnd`，将退出尾耗压至 `0.10 µs`） |
| `WorkerDoneSlot[1..pool_size-1]` | `(pool_size - 1)` × 128 B | worker `i` → 诊断记录 | 记录各 worker 退出 `exit_epoch` |
| `WorkerErrorSlot[pool_size]` | `pool_size` × 128 B | worker `i` → `local_id == 0` | worker `i` 发现异常/超时时先写明细再发布 `err_epoch = epoch`；由 `local_id == 0` 汇总首错并唯一调用 `publish_pool_error` |
| `WorkerTimingSlot[pool_size]`（可选） | `pool_size` × 128 B | worker `i` → Host（单模块微基准） | 仅独立微基准开启，记录 `begin_cycle, end_cycle, expanded_bytes, k32_strips` 及物理核审计信息 |

以 16 个 W worker 计，核心运行期 `w_private` 仅占 `(1 + 2 × 16) × 128 B = 4,224 B`（约 4.1 KiB），开启微基准计时为 `6,272 B`。

### 4.3 跨槽调度顺序与槽内任务切分

1. **全池协作单槽推进**：由于公共信号已统一为整槽 `W1Ready[slot]` / `W2Ready[slot]`，全体 `pool_size` 个 W worker 集中协作完成当前优先级最高的 1 个待填槽，最短化单槽首就绪延迟并保持池内汇合结构简单。
2. **槽优先级调度（协调者 `local_id == 0` 决策）**：
   - 维护 6 条逻辑轨：`W1[0..2]` 与 `W2[0..2]`，每条轨记录下一个待填专家 `next_e`（初值 `slot`，每次推进 `+3`，直到 `next_e >= L`）。
   - 一条轨处于“可填（runnable）”状态的条件：`round == 1`（直接可填），或 `round > 1` 且已观察到 `WFree[slot] == round - 1`（`acquire_signal_eq`）。若观察到 `free_val > round - 1`（且非 0），立即上报 `ErrorCode::kGenerationError`。
   - **选槽策略**：在全部可填轨中，按 **`(next_e ASC, layer ASC)`** 选取最小键值的轨。
     - 启动 `L = 6` 时的初始序列为 `(e=0, W1) → (e=0, W2) → (e=1, W1) → (e=1, W2) → (e=2, W1) → (e=2, W2)`：确保 `W1[0]` 最先就绪、`W2[0]` 紧随其后掩盖在 G1(e=0) 与 SwiGLU(e=0) 窗口内，且同一专家绝不发生 W2 饿死 W1；
     - 稳态回绕时，较早专家的 W2（`e2 < e1`）优先于更晚专家的 W1（`e1`），促使早专家尽快结束 G2 并释放 `Free[s]` / `W2Free`；
     - 若阶段 2 实测（`F = 0` 无 shared 场景）表明先连填 `W1[0], W1[1]` 再填 `W2[0]` 更优，只需调整协调者内部选槽权重，不改任何公共协议。
   - **等待轮询防总线风暴**：若当前无可填轨（所有未完成轨均在等 `WFree`），由 `local_id == 0` 以退避间隔（`DeviceMemOps::backoff(64)`）轮询 6 条未完成轨的 `WFree`、各 worker 私有错误槽与 `poll_any_stop(run)`；其余 `pool_size - 1` 个 worker 仅带退避轮询 `CoordinatorSlot` 单字（并低频兜底检查 `LocalStop`），避免 EP64 下 16 核并发轮询 `1 + 5 + 64 = 70` 个无缓存 GM 信号造成总线拥塞。
3. **槽内任务切分（按 `K` 行维以 `K32` 条带均分，完全对齐 `MM-016` 正交并行）**：
   - 权重矩阵逻辑形状为 `B[K, N]`，物理布局为 `W4[N/512, K/32, 512, 16]` 与 `WPool[N/512, K/32, 512, 32]`，`K/32` 为物理连续内维，每条 `K32`（32 行 × 512 列 = 16,384 元素）在 `W4` 中占 `8 KiB`、在 `WPool` 中占 `16 KiB`（均为 128 B / 32 B 对齐，且满足 `vf_cast_fp4_to_fp8_scaled` 对 2048 元素整除的静态约束）。
   - 因为 v2（`651d025`）取消了逐片 `K256` 放行并统一为整槽 `W1Ready`/`W2Ready`，沿 `K` 维按 `K32` 切分不再存在跨 `K256` 边界的多写者同步问题。
   - **统一分配公式（适用任意 `1 <= pool_size <= 64` 与任意合法 `H/I`）**：
     - 设当前层 `total_k32 = K / 32`（GMM1 为 `5120 / 32 = 160`，GMM2 为 `2304 / 32 = 72`）；
     - Worker `local_id` 沿 `K`（行）维领取连续 `K32` 条带区间 `[k32_begin, k32_end)`：
       - `k32_begin = (total_k32 × local_id) / pool_size`
       - `k32_end   = (total_k32 × (local_id + 1)) / pool_size`
     - 每个 worker 遍历全部列块 `n = 0 .. N/512 - 1`，在每个列块 `n` 内连续搬运并展开 `[k32_begin, k32_end)` 共 `k32_count = k32_end - k32_begin` 条 `K32`；当 `k32_count == 0`（如极小 shape 下 `total_k32 < pool_size`）时，该 worker 直接写 `done_step = step_seq` 参与汇合。

   | 层（样例 `H=5120, I=2304`，16 AIV） | 权重 `[K, N]` | `K/32` 条带数 | 16 核沿 `K` 维分配 | 每列块 `n` 连续搬运量 | 均衡度 |
   |---|---:|---:|---|---|---|
   | **GMM1**（占总流量 2/3） | `5120 × 4608`（9 列） | `160` | **每核严格 `10 × K32` = 320 行** | 读 `80 KiB` / 写 `160 KiB`（× 9 列） | **1.000×（绝对均分）** |
   | **GMM2**（占总流量 1/3） | `2304 × 5120`（10 列） | `72` | **8 核 `5 × K32`（160 行）+ 8 核 `4 × K32`（128 行）** | 读 `32~40 KiB` / 写 `64~80 KiB`（× 10 列） | **1.111×（16 核满载，0 闲置）** |

   > 注：GMM2 `2304 / 16 = 144` 行不是 32 的倍数，无法在 `K32` 分形 `[512, 32]` 内部拆成 16 行（最内维拆半会破坏 32 B MTE3 对齐并产生相邻写伪共享），因此 `K32` 是沿 `K` 维切分的最小物理合法粒度。

### 4.4 寻址公式与跨列连续双缓冲流水（v2 性能升级点）

设当前任务 `(layer, expert, slot, round)`，`K = (layer == 1) ? H : I`，`N = (layer == 1) ? 2 * I : H`，`n_count = N / 512`。对于列块 `n ∈ [0, n_count)` 与起始条带 `k32 ∈ [k32_begin, k32_end)`，64 位源/目标偏移全部通过 `common.hpp` 的 `K32` 偏移函数计算（不手算步长）：
- 源偏移：`w4_expert_base + (n × K + 32 × k32) × 256`（由 `layout.hpp` 提供 `w4_k32_slice_byte_offset(n, k32, K)`，单条 `K32` 为 `8 KiB`）；
- 目标偏移：`slot × slot_bytes + (n × K + 32 × k32) × 512`（由 `layout.hpp` 提供 `w_pool_k32_slice_byte_offset(slot, n, k32, K, slot_bytes)`，单条 `K32` 为 `16 KiB`；当 `k32 = 8 × k_blk` 时与 `w_pool_slice_byte_offset` 恒等）。

**从 v1 到 v2 的关键流水升级**：
- 在 v1 中，每展开 1 个 `K256` 片都必须 `PIPE_MTE3 -> PIPE_S` + `DSB_DDR` 并写一次 GM `WReady[u,n,k]`，片间无法重叠且全层产生 180/90 次 GM 同步与标量写；
- 在 v2 中，整槽仅在末尾发 1 次 `WReady[slot] = round`，因此每个 worker 可在自己的 `n ∈ [0, n_count)` × `k32 ∈ [k32_begin, k32_end)` 序列上运行**跨 chunk 与跨列块连续双缓冲流水（`buf = step & 1`）**：
  - 将每列块内的 `k32_count` 条 `K32` 贪心拆分为连续 chunk，每 chunk 为 `c ∈ [1, kMaxChunkK32]` 条 `K32`（`c × 8 KiB` 读、`c × 16 KiB` 写），调用编译期特化的 `vf_cast_fp4_to_fp8_scaled<c * 512 * 32>` 零余数展开；
  - **默认 240 KiB 配置（`kMaxChunkK32 = 5`，即最大 `K160`，已实测通过且比 K128 快 13%~14%）**：`packed[0..1]` 各 `40 KiB`、`expanded[0..1]` 各 `80 KiB`（共 `240 KiB <= 256 KiB`），GMM1 每列刚好 `2 × K160`（18 步/核，零尾片）、GMM2 每列刚好 `1 × K160` 或 `1 × K128`（10 步/核，零尾片），搬运次数最少；
  - **备选 192 KiB 配置（`kMaxChunkK32 = 4`，即最大 `K128`）**：分配 `packed[0..1]`（各 `32 KiB`）与 `expanded[0..1]`（各 `64 KiB`），总计 `192 KiB`：GMM1 每列拆为 `K128 + K128 + K64`（27 步/核），GMM2 每列拆为 `K128 + K32` 或 `K128`；
  - 环内严格配对 4 组私有事件：`PIPE_MTE2 -> PIPE_V`、`PIPE_V -> PIPE_MTE2`、`PIPE_V -> PIPE_MTE3`、`PIPE_MTE3 -> PIPE_V`，跨列块 `n → n+1` 不断流，循环结束无条件消费尾部 4 个令牌保证 1:1 平衡；
  - 每完成 1 列 `n` 检查一次 `stop_epoch` / `LocalStop` 响应快速中止；
  - 仅在完成本核全部列块后执行 **1 次** `PIPE_MTE3 -> PIPE_S` + `DSB_DDR` 并对隔离单字计数器执行 `asc_atomic_add(..., 1u)`；`local_id == 0` 轮询该单字到达 `expand_seq × (pool_size - 1)` 后发布整槽 `WReady[slot] = round`，末槽直接融合发布 `WEnd = epoch`。

GMM1 离线重排前后 GM 布局与单核 AIV 输入/输出映射示意图见 [gmm1-weight-layout-aiv-mapping.drawio](gmm1-weight-layout-aiv-mapping.drawio)。

| 内部流水候选 | UB 数据量 | 16 核下每列 chunk 划分（GMM1 320 行 / GMM2 160,128 行） | 定位 |
|---|---:|---|---|
| **连续双缓冲 `max=K160`（默认）** | `2 × (40 + 80) = 240 KiB` | GMM1: `160+160`；GMM2: `160` / `128` | **默认交付配置**，零尾片、搬运次数最少，实测 3+3 满槽 `121.70 µs`（`1308.6 GB/s`） |
| 连续双缓冲 `max=K128`（对照） | `2 × (32 + 64) = 192 KiB` | GMM1: `128+128+64`；GMM2: `128+32` / `128` | 低 UB 预算对照配置，实测 3+3 满槽 `140.95 µs`（`1129.8 GB/s`） |
| 连续双缓冲 `max=K64`（对照） | `2 × (16 + 32) = 96 KiB` | GMM1: `5 × 64`；GMM2: `64+64+32` / `64+64` | 极小 UB 占用对照候选 |

缓存模式按 `MM-004` 与协议解耦：初版沿用已验证的 `NOTALLOC_KEEP`（读只读 `W4`）与 `NORMAL_FIRST_VICTIM`（写 `W1Pool`/`W2Pool`），端到端跑通后再与 G 联合做 L2 命中率消融实验。

## 5. 分阶段独立验证与联调计划（对齐 `README.md` §6）

1. **阶段 0 补齐核对**：与 ③ 共同确认 `w_private`、Host 校验补漏、`w4` 偏移辅助函数及空专家锁步规则后，合入并运行 `tests/megamoe_pooled/test_common_layout.cpp`。
2. **阶段 1（W 单模块独立验收，落位 `tests/megamoe_pooled/`）**：
   - CPU 合约测试：校验 `w4`/`W1Pool`/`W2Pool` 64 位偏移、256 种打包字节展开（含正负零）与 `L = 1, 2, 3, 6, 7` 轮次映射；
   - NPU 单卡独立测试（通过 `dispatch_pooled_kernel` + `mock_gmm_pool` + 静态 `ExpertBlockCount` 快照）：
     - 覆盖 `L = 1`、`L = 6`（2 轮复用）、`L = 7`（非 3 的倍数）与全部 256 种字节，逐字节校验 `W1Pool` 和 `W2Pool` 输出且源 `W4` 未改写；
     - 覆盖 `pool_size ∈ {1, 3, 7, 16}` 及跨 domain `PoolMap` 映射；
     - 模拟 G 延迟释放 `W1Free[0]`、`W2Free[1]`，验证 W 绝不提前覆写专家 `0`/`1`，同时其余已释放槽可独立推进至专家 `3`/`4`/`5`；
     - 注入前 3 位（如 `e = 0, 1`）、后 3 位（如 `e = 3, 4`）及连续同槽（`e = 0` 且 `e = 3`）的 0 行空专家，核对代次严格单调、1:1 锁步不死锁、正常发 `WEnd`；
     - 在等待 `W1Free`/`W2Free` 与展开中途分别注入本地 `Abort` 与对端 `PeerAbort`，验证立即排空退出、不伪造 `WReady`/`WEnd`；注入非法 `WFree` 跳代验证唯一发布者写 `Error[1]` 与 `Abort[1]`；
     - 性能微基准记录全 6 专家（`303.75 MiB`）与单对 W1/W2（`50.625 MiB`）固定地址/轮转工作集耗时，明确区分模块设备时间与完整算子端到端耗时，不设置 240 µs 单模块门槛。
3. **阶段 2（单卡 `W + G + S` 实核串联）**：验证跨 domain 多 AIV 写入 → worker 0 汇合发布 `W1Ready`/`W2Ready` → 32 AIC 并发 `MTE2` 消费 → `AIC(MTE2 -> PIPE_S)` 读退役发 `W1Free`/`W2Free` 的真机跨引擎可见性，覆盖 `L = 6/7` 槽轮转与空专家。

## 6. 本轮 v2 实测结果与历史 v1 基线

- **v2 阶段 1 实测已通过（2026-12-19，`a5-31221` 空闲 NPU 4，16 × 不同 AIC 的 AIV0 双域均衡，默认 `K160`）**：
  - 本机 CPU `test_common_layout` 与 `test_weights_cpu`（含 ASan+UBSan、ThreadSanitizer 零数据竞争）全绿；
  - Ascend A5 单卡全部 9 项功能检查（K160 与 K128）100% 逐字节通过；
  - K160 实测：稳态单专家 GMM1 **`19.15 µs`**、GMM2 **`14.62 µs`**、`WEnd_tail` **`0.10 µs`**；3+3 满槽预填（`101.25 MiB` 写出 / `151.875 MiB` 总读写）固定地址 **`121.70 µs`**（`1308.6 GB/s`）、4 集轮转（`607.5 MiB`）**`125.45 µs`**（`1269.4 GB/s`）；全 6 专家（`303.75 MiB`）**`221.93 µs`**（`1435.1 GB/s`）。完整数据与边界见 [v2 单卡验证与实测报告](results/02-weights-v2-20261219.md)。
- **历史 v1 基线说明**：本分支早先提交 `17070d9` 在旧 v1 动态 `Req` 协议下记录了 270 片（`50.625 MiB`）16 核 K128 均值 `177.41 µs`（[v1 报告](results/02-weights-20261218.md)），仅保留为历史参考，不作为 v2 验收证据。

## 7. v2 接口对齐审查结论索引

按公共分支 `origin/codex/megamoe-pooled-dev@651d025`（含 Stage 0 公共头文件）完成全量核对后，**v2 主架构（固定 3+3 权重池 + W 主动预展开 + 整槽就绪 + 整专家释放）无大架构分歧**；全部 8 项跨模块补齐项（`W-V2-C1`~`W-V2-C8`）均已收敛为确定的低成本落地口径（其中 `W-V2-C2` 与 `W-V2-C7` 已按旧版 DeepGEMM 单 TU 头文件内联、`__gm__ const RunConfig*` 传参及 `required_pool_mask` 校验口径收口），详单见 [02-weights-待确认.md](02-weights-待确认.md)。开工前由 ③ 协同落地的首要三项为：

1. **`W-V2-C1`（必改补漏）**：在 Stage 0 `RegionTable` / `PoolPrivateSizes`（`local_signal_zero` 内）补齐 W 池私有区 `w_private`（16 核约 `4.1 KiB`）；
2. **`W-V2-C3`（必改防死锁）**：在 `03-gmm.md` 与 `方案细化待定文档.md` 统一锁定空专家 1:1 乒乓规则——G 对空专家也必须先等 `WReady[slot] == round` 再发 `WFree[slot] = round`；
3. **`W-V2-C2` / `W-V2-C7`（已按旧版经验收口）**：`entry.hpp` 补齐 `w4_l1`/`w4_l2` 非空对齐校验与 `required_pool_mask` 参数，池入口采用单 TU 头文件 `inline __aicore__` 并传 `__gm__ const RunConfig*`。
