# MegaMoE L2 Cache 与数据搬运拟采纳优化清单

- **分支**：`cbh/megamoe-pooled-dev`
- **基准配置**：Ascend 950DT（CANN 9.3.0），`BS=1024, L=6, F=1, H=5120, I=2304`（56 个 128-token 包 = 8 共享 + 48 路由，共 1064 个 GMM tile）
- **参考天花板**：单卡纯 `Pool G` 100% L2 驻留上限 ACL `606 ~ 610 us`（32-AIC 有效计算 `572.7 us`）；单卡 4 池（`D+W+G+S`）优化前基线 Cold-L2 约 `692.8 ~ 695.0 us`。

---

## 一、拟采纳优化总览

| 编号 | 优化点 | 开关（`--gmm-opt`） | 代码状态 | 单卡实测效果（Cold-L2） | 适用规模与待验证项 |
|---|---|---|---|---|---|
| **1** | **SwiGLU 读 `GU` 直接 `NOTALLOC_DROP`** | 默认开启（无开关） | **已提交推送**（`8f31a97`） | 省 `63 MiB` 脏行写回 GM；`Base` 快 `2.9 us`，`L2Win3` 快 `4.4 us`（p95 快 `10.8 us`） | 全规模通用（单卡 / EP8~EP64），直接保留 |
| **2** | **3 专家 L2 滑动窗口（`L2Win3`）** | bit 17 + bit 18（组合值 `393955`） | **已提交推送**（`52a60ae`） | 将 L2 内同时驻留的路由权重限制在 `<= 3` 个专家，避免 `Pool W` 过早冲刷 L2 | 待多机冷 L2 环境下与基线 `737` 对比 |
| **3** | **路由权重零原子 `NOTALLOC_DROP`** | bit 20（`1048576`），可选 bit 21 门控（`2097152`） | **已提交推送**（`8f31a97`） | 投毒 HBM 双 epoch Golden 精度 PASS；单卡因 8 个 token 包同时就绪导致命中率偏低 | **重点待多机 EP32 / EP64 实测**（token 包分批到达，最后一片自然命中，最多省 `244 MiB` 权重写回） |
| **4** | **Token 包零拷贝分段直读（`ZeroCopyX1`）** | bit 22（`4194304`） | **已提交推送**（`52a7841`，分段上限 `<= 4`） | 彻底跳过 `62.4 MiB` `X1` 拼包拷贝（`regions.x1` 写 `0 B`）；**1~4 段稳定快 `6.1 ~ 8.5 us`**；`> 4` 段自动回退原拼包路径 | **单卡 / EP16 / EP32（每包 `<= 4` 段）**；EP64（`> 4` 段）自动回退 |
| **5** | **调度核异步 L2 预热（`ZeroCopyPrewarm`）** | bit 23（`8388608`，可配合 bit 22 或单独开启） | **已提交推送** | 复用外部 GMM 调度 AIV 空闲 `PIPE_MTE2`，每次调度迭代最多非阻塞发 1 条 `60 KiB` 读指令，提前把接下来 `<= 4` 个包的源地址（或回退 `regions.x1`）及 `SF1` 拉进共享 L2，0 脏行、0 等待 | **重点待多机 EP16 / EP32 / EP64 / EP128 实测**（RDMA 写入 HBM 的冷 `d_recv_inbox` 提前拉热进 L2） |

---

## 二、逐项详细说明

### 1. SwiGLU 读 `GU` 直接 `NOTALLOC_DROP`（已落地，默认开启）
- **改动位置**：`deep_gemm/include/deep_gemm/megamoe_pooled/swiglu/swiglu_kernel.hpp`
- **原理**：GMM1 写出的中间结果 `GU`（`128 × 512 × 2 B`，整轮共 `63 MiB`）每个 slice 只被唯一的 SwiGLU AIV 读取一次，且按 128 B cache line 严格隔离。将 SwiGLU 读取 `GU` 的 L2 提示从 `NORMAL_FIRST_VICTIM` 改为 `NOTALLOC_DROP` 后，读完立即丢弃脏行，不再把无用的中间结果写回 GM，也不会继续占用 L2 容量。
- **验证结果**：
  - 本地 CPU 回归（`test_swiglu_cpu` / `test_full5_cpu`）与 NPU 投毒 HBM Golden 校验全部 PASS。
  - 单卡 Cold-L2：`Base (737)` 从 `692.8 us` 降至 `~689.9 us`（`-2.9 us`）；`L2Win3 (393955)` 从 `695.0 us` 降至 `~688.4 ~ 690.6 us`（`-4.4 us`，p95 `-10.8 us`）。
- **后续动作**：已合入默认路径，多机回归时确认精度无异常即可。

---

### 2. 3 专家 L2 滑动窗口（`L2Win3`）
- **改动位置**：`deep_gemm/include/deep_gemm/megamoe_pooled/gmm/gmm_scheduler.hpp`、`weights/`
- **开关**：`--gmm-opt 393955`（在 `Base = 737` 基础上开启 bit 1 = 动态 L2 淘汰、bit 17 = `131072`、bit 18 = `262144`）。
- **原理**：单个路由专家的 `W1 + W2` 约 `35 MiB`，6 个专家合计 `210 MiB` 超过 L2 容量。通过 `publish_l2_window_free` 按专家退出节奏放行 `Pool W` 解压，使 L2 中同时驻留的专家权重严格不超过 3 个（`~105 MiB`），避免后序专家解压把当前正在计算的权重挤出 L2。
- **多机待测项**：在 EP8 / EP16 / EP32 / EP64 下对比 `737` 与 `393955` 的均值与 p95 延迟，观察权重槽切换是否出现等待气泡。

---

### 3. 路由权重零原子 `NOTALLOC_DROP`（重点待多机验证）
- **改动位置**：
  - `deep_gemm/include/deep_gemm/megamoe_pooled/gmm/gmm_scheduler.hpp`（`GmmTaskFlags::kSafeWeightDrop`、`kFlagGmmWeightDrop`、`kFlagGmmWeightDropGate`）
  - `deep_gemm/include/deep_gemm/megamoe_pooled/gmm/gmm_kernel.hpp`（命中 `kSafeWeightDrop` 时对 `W1Pool` / `W2Pool` 使用 `NOTALLOC_DROP`，权重 scale 保持 `wsf_l2_hint`）
- **开关**：
  - bit 20（`1048576`）：开启零原子权重丢弃；
  - bit 21（`2097152`）：可选，与 bit 20 搭配使用，调度器将每个 `(expert, layer)` 的最后 1 个 token 包延后到前序所有包全部退场后再派发，以提高 `kSafeWeightDrop` 命中率。
- **原理**：`Pool W` 解压出的 `W1Pool` / `W2Pool` 均为 L2 脏行，若前序 token 包尚未读完就丢弃脏行会导致读回旧 HBM 数据。调度器在派发某专家最后 1 个 token 包时，直接检查已有的 `w1_retired_blocks` / `w2_retired_blocks`（零新增原子操作）：仅当 `prev_retired + 1 >= total_blocks`（说明前序所有包已全部读完退场）时才打上 `kSafeWeightDrop` 标记，由 AIC 读完该包后直接丢弃权重脏行，省去写回 GM 流量（最多 `244 MiB`）。
- **验证结果与多机待测项**：
  - 单卡投毒 `W1Pool`/`W2Pool`（`0xaa`）双 epoch Golden 校验 PASS（`max_rel = 0.007812`）。
  - 单卡上因全部 8 个 token 包同时就绪、末尾几包并发执行，仅靠 bit 20 时命中率较低；真实多机（EP32 / EP64）下 token 包随网络分批到达，命中率会自然升高。
  - **多机需测指标**：对比 `L2Win3`、`L2Win3 + bit 20`、`L2Win3 + bit 20 + bit 21` 的耗时及 `kSafeWeightDrop` 实际命中率。

---

### 4. Token 包零拷贝分段直读（`ZeroCopyX1`）
- **改动位置**：
  - `deep_gemm/include/deep_gemm/megamoe_pooled/constants.hpp`（`kFlagGmmZeroCopyX1 = 1u << 22`、`kMaxZeroCopyX1Segs = 4u`）
  - `deep_gemm/include/deep_gemm/megamoe_pooled/types.hpp`（复用 `BlockSlot` 原 128 B 内保留字节存放 4 段描述表，不改变 ABI 大小）
  - `deep_gemm/include/deep_gemm/megamoe_pooled/dispatch/transport.hpp`、`dispatch.hpp`（合并连续段，只拷贝 `20 KiB/block` 的 `SF1`，完全跳过 `X1` 拷贝；超过 4 段自动回退）
  - `deep_gemm/include/deep_gemm/megamoe_pooled/gmm/gmm_kernel.hpp`（AIC 在 K 循环中按 `dst_m * 32B` 偏移分段调用 `asc_copy_gm2l1_nd2nz` 直接从 `d_recv_inbox` 或 `input_x` 读入 L1A Fractal NZ）
- **开关**：bit 22（`4194304`），默认关闭，运行时按需打开。
- **单卡实测数据（Ascend 950DT，投毒 `regions.x1 = 0xaa` 双 epoch Golden 全部 PASS，`x1_written = 0 B`）**：
  - **1 段连续**（`BS=1024, F=1`, 56 blks）：`Base` `690.16 → 681.62 us`（**`-8.54 us`**），`L2Win3` `692.83 → 688.14 us`（**`-4.69 us`**）。
  - **4 段切分**（`4×32`，对应 EP32）：
    - `F=0`（48 routed blks）：`Base` `651.24 → 644.04 us`（**`-7.20 us`**），`L2Win3` `647.11 → 640.18 us`（**`-6.93 us`**）；
    - `F=1`（`T=2048`, 16 共享 + 48 路由）：`Base` `-1.16 us`，`L2Win3` 均耗持平、p95 降 `10.7 us`。
  - **6~8 段不均匀**（对应 EP64）：`6` 段开始劣化（`+1.7 ~ +5.3 us`），`8` 段劣化 `+8.5 ~ +12.2 us`（AIC 发射过多小粒度 `nd2nz` 指令加剧 MTE2 仲裁开销），因此已将安全上限收紧为 `kMaxZeroCopyX1Segs = 4u`，超过 4 段自动回退。
- **多机待测项**：
  - 多机 EP16 / EP32 下实测零拷贝省掉 `d_recv_inbox → x1` 的 `62.4 MiB` 搬运对 `XReady` 关键路径和端到端耗时的真实收益（注意：多卡 `split32` 默认 `DG_SPLIT32_WQE_MODE=1` 为 interleaved 布局，已在 `BlockSlot::x1_inbox_row_stride` 中支持 `H + sf_bytes = 5280 B` 步长直读，需在多机上做一次 Golden 精度校验）。

---

## 三、多机验证推荐 `--gmm-opt` 组合矩阵

> 说明：以下数值均基于 `Base = 737` 和 `L2Win3 = 393955` 叠加，SwiGLU `GU` DROP 已默认开启。

| 组合名称 | `--gmm-opt` 数值 | 包含的优化 | 建议测试规模 |
|---|---:|---|---|
| 基线 | `737` | SwiGLU `GU` DROP（默认） | 全规模对照 |
| 3 专家 L2 窗口 | `393955` | `GU` DROP + `L2Win3` | EP8 / EP16 / EP32 / EP64 |
| 3 专家窗口 + 权重 DROP | `1442531` | `393955 \| (1<<20)` | **EP32 / EP64 必测** |
| 3 专家窗口 + 权重 DROP + 尾包门控 | `3539683` | `393955 \| (1<<20) \| (1<<21)` | **EP32 / EP64 必测** |
| 基线 + Token 零拷贝 | `4195041` | `737 \| (1<<22)` | 单卡 / EP16 / EP32 |
| 3 专家窗口 + 权重 DROP + Token 零拷贝 | `5636835` | `393955 \| (1<<20) \| (1<<22)` | **EP16 / EP32 全叠加必测** |
| 全开（含尾包门控） | `7733987` | `393955 \| (1<<20) \| (1<<21) \| (1<<22)` | **EP16 / EP32 全叠加对照** |
| 3 专家窗口 + 权重 DROP + 零拷贝 + 调度核预热 | `14025443` | `393955 \| (1<<20) \| (1<<22) \| (1<<23)` | **EP16 / EP32 / EP128 冷 inbox 必测** |
| 3 专家窗口 + 权重 DROP + 调度核预热（不走零拷贝） | `9831139` | `393955 \| (1<<20) \| (1<<23)` | **EP64 / EP128（>4 段场景）对照** |
| 全开（含尾包门控 + 调度核预热） | `16122595` | `393955 \| (1<<20) \| (1<<21) \| (1<<22) \| (1<<23)` | **全功能叠加对照** |

---

## 四、已验证但暂不采纳的实验方向（避坑记录）

1. **`X1 / X2` 改为 Write-Back（`NORMAL_LAST_VICTIM` / `NORMAL_FIRST_VICTIM`）**：
   - 因 `X1` / `X2` 为多消费者（被 9/10 个 N-tile 并发读取）不能 `NOTALLOC_DROP`，改 Write-Back 后产生 `47.4 MiB` 脏行，单卡 `L2Win3` 反慢 `+2.0 ~ +2.2 us`，已放弃，继续保留 `kWriteThroughShare`。
2. **每 `(layer, expert, n_tile)` 细粒度原子计数权重 DROP**：
   - 需增加 912 次全局原子加和 64 KiB 控制头，复杂度高且收益不优于零原子版本，已由优化点 3 替代。
3. **5 MB（8 槽）L2 Token 预取环（由 SwiGLU 空闲核兼职，`--gmm-opt` bit 23 = `8388608`）**：
   - 单卡已通过 1/8/128 段投毒 Golden 校验，但由 SwiGLU 核兼职搬运会轻微抢占 SwiGLU 算力（标准单卡 `Base` `+1.1 us`、`L2Win3` `+5.2 us`），且 5 MB 环写回 L2 与直写 GM 耗时几乎无差（`< 0.6 us`）。当前暂不推荐采纳；若后续 EP64 明确需要消除 8 段不连续搬运压力，再评估由空闲 `Pool D`（非融合）或 `Pool W`（融合 `split32`）核承担。

---

## 五、后续性能排查备忘

单卡 4 池在消掉 `X1` 拷贝和 `GU` 写回后耗时约 `681 ~ 689 us`，距离单卡纯 `Pool G` L2 驻留上限（`606 ~ 610 us`）仍有约 **`~75 us`** 差距。已确认该差距**不在 `X1` 搬运上**，下一步重点排查：
1. `Pool W` 并发解压写 `244 MiB` 权重对 L2 / HBM / NoC 带宽的争抢（导致 AIC `K0` 加载变慢）；
2. 4 池并发下 AIC `Fixpipe` 写出 `GU` / `Z` 停顿增加（`0.30 us/tile → 2.4 us/tile`）的根因。
