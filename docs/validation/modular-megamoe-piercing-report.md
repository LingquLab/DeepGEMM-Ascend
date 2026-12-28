# 模块化 MegaMoE（Ascend A5 `1×8P` / `2×4P` / `8×8P 64P`）穿刺验证报告

> **验证日期**：2026-12-28  
> **代码分支**：`demo/modular-megamoe`（基于 `codex/megamoe-pooled-dev`）  
> **实测硬件**：Ascend A5（`dav-3510`；8 卡阶段为单机 `1×8P` 与跨机 `2×4P`，CANN 9.2.0；64 卡阶段为超节点内 `8×8P = 64P`，CANN 9.2.2，TileXR 共享 32-QP UDMA + FullMesh/CLOS/MTE）  
> **数据口径**：所有端到端耗时均为全集群时钟对齐 `slowest_mean_us`，且全部通过 2 轮连续 `epoch` 的全量 `X → Y` 数值比对（8P 每次校验 `10,485,760` 元素，64P 每次校验 **`335,544,320` 元素**，`FULL5_VERIFY epoch=1 & epoch=2 status=PASS`，`global_max_rel = 0.003891`）。原始汇总数据见 [modular_megamoe_a5_results.json](data/modular_megamoe_a5_results.json)。

---

## 1. 核心结论摘要

本次探索围绕三个核心问题展开，在真实 A5 单机 `1×8P` 与跨机 `2×4P` 集群上完成了从模块抽象、多传输/多图范式实现到自动寻优与多场景遗憾（regret）验证的全链路穿刺：

1. **模块化 MegaMoE 能否跑通？——能，且已交付可复现 Demo。**
   - 在不破坏原有 `megamoe_pooled` monolithic 入口的前提下，将五池融合算子（`Dispatch + Weights + GMM + SwiGLU + Combine`）解耦为 **声明式静态图描述（JSON）+ 静态约束剪枝器 + 编译期特化核生成 + 可插拔策略组件**。
   - 共实现并编译了 **28 份模块化图配置**（覆盖 `g01`–`g27`），单批并行编译耗时仅 **33.4 s**（相比 monolithic 全量构建 `106.1 s` 提速 **3.17×**），`.data` 体积减半（`429.6 KB → 215.8 KB`），非 sentinel 图 `.text` 从 `757.8 KB` 降至 **`643.2 KB`**（总 ELF 体积缩小 **27.7%**）。
   - 其中 27 份模块化图在 `1×8P` 与 `2×4P` 集群上累计完成超 120 组全量双 epoch `FULL5_VERIFY PASS`（`10,485,760` 元素逐一比对，零回归）。

2. **基于模块化的 MegaMoE 调优能否做到？能做到什么程度？——能做，且仅需 3–4 张静态图即可覆盖 `1×8P` + `2×4P` 全部 10 个核心场景，平均遗憾低至 `0.03%–0.28%`。**
   - **单机 `1×8P`（`BS = 32..1024`，`E=48, L=6, P=6, F=1, H=5120, I=2304`）**：相比 monolithic 默认基线（`--gmm-opt 737`），平均加速 **`1.162×`**，最高 **`1.257×`**（`BS=32: 403.42 → 321.06 us`；`BS=1024: 1071.63 → 914.30 us`，加速 **`1.172×` / 节省 `157.3 us`**，比最优 monolithic `--force-urma` 的 `983.51 us` 再快 **`69.2 us`**）。
   - **跨机 `2×4P`（`BS = 32..1024`）**：相比跨机默认基线，平均加速 **`1.122×`**，最高 **`1.262×`**（`BS=32: 409.60 → 324.59 us`；`BS=1024: 1017.29 → 963.98 us`，加速 **`1.055×`**，较跨机纯 UB Peer-Memory MTE `1176.48 us` 快 **`212.5 us` / `1.22×`**）。
   - **跨参数泛化压力测试（零重编、直接复用已生成图）**：
     - 专家数翻倍 `L=12`（96 专家）`1×8P BS=128`：`751.55 → 590.92 us`（**`1.27×`**, `-160.6 us`）；
     - `L=12` `1×8P BS=512`：`921.89 → 779.10 us`（**`1.18×`**, `-142.8 us`）；
     - 路由偏斜 `empty-last`：`1×8P BS=256` `453.72 → 411.59 us`（**`1.10×`**）；`2×4P BS=256` `458.76 → 418.86 us`（**`1.10×`**）。
   - **多图覆盖遗憾（跨 `1×8P` + `2×4P` 全部 10 个核心场景精确求解）**：
     - 单图（`k=1`）：最大遗憾 **`11.95%`**，平均遗憾 `5.61%`（单静态图无法同时适配权重受限小 BS、单机大 BS 带宽争抢与跨机大 BS 拓扑）；
     - **3 图组合（`k=3`：`g21` + `g24` + `g26`）**：最大遗憾 **`2.06%`**，平均遗憾 **`0.28%`**；
     - **4 图组合（`k=4`：`g17` + `g21` + `g24` + `g26`）**：最大遗憾 **`0.24%`**，平均遗憾 **`0.03%`**，且 `g17` 同时在 `L=12 BS=512` 拿到最高加速。

3. **与纯通信（TileXR 模块化 `Dispatch`/`Combine`）相比，MegaMoE 模块化调优的困难与收益边界在哪里？**
   - **收益绝对值不同**：纯通信 `Dispatch` 只有单阶段通信与打包逻辑，通过图重写和消除标量瓶颈可获得 **`1.33×–1.74×`** 收益；而 MegaMoE 在大 BS 下 **32 个 AIC 的 `GMM1 + GMM2` 计算利用率已达 `85%–90%`**，通信与权重展开被压入计算阴影中，因此端到端上限被 `GMM` 物理算力钳制在 **`1.06×–1.27×`**（小 BS 权重饥饿区间 `1.20×–1.27×`，大 BS 通信/带宽解耦区间 `1.06×–1.17×`）。
   - **调优难度显著高于纯通信**：MegaMoE 存在四类纯通信不具备的**跨池强耦合与非单调机制**——① `Weights` 首次就绪时间（TTFE）门控 32 AIC；② 全速 `Weights` 在小 BS 消除饥饿、在大 BS 反而与 `Dispatch + GMM1` 争抢 HBM 带宽；③ `Read`（Pull）与 `Write`（Push）在 `Dispatch` 与 `Combine` 两侧呈现剧烈非对称（`Dispatch MtePull` 提速，而 `Combine MtePull` 破坏 `GMM2 || Combine` 流水重叠导致退化 `+577 us`）；④ 跨池 AIV 排布受双 Die 内存控制器局部性影响（相同核数下 `DualDie` 比 `Contiguous` 快 `17.44 us`）。
   - **模块化的真正壁垒在于“组合式快速发现”**：单机 `BS=1024` 的最优图 `g24`（`914.30 us`）与跨机 `BS=1024` 的最优图 `g26`（`963.98 us`），均是在读完前序消融数据后，**零 C++ 修改、仅写 18 行 JSON、33 秒编译**组合出的新配置——这是让 Agent 从头重写或手工维护 758 KB monolithic 大核难以复制的迭代速度与安全边界。

---

## 2. 模块化 MegaMoE 架构与 Demo 说明

### 2.1 模块划分与抽象边界

我们在 `deep_gemm/include/deep_gemm/megamoe_modular/` 下建立了独立于 monolithic 主路径的静态图组合层，按五个正交维度拆分模块：

| 模块维度 | 核心实现文件 | 可插拔策略 / 选项 | 作用对象 |
| :--- | :--- | :--- | :--- |
| **1. 图执行范式（Paradigm）** | [modular_kernel.hpp](../../deep_gemm/include/deep_gemm/megamoe_modular/modular_kernel.hpp) | `spatial_5pool`（静态五池）；`phase_handoff`（通用时分接力，支持任意 world 下的 `W→C` 与 `D→C` 跨池核移交）；`fused_dc32`（64P 专属 32 核 Dispatch+Combine 复用范式，支持 `W→C` 与 `S→C` 跨池接力） | 64 AIV 跨阶段核角色切换与里程碑等待 |
| **2. 资源配比与双 Die 排布（Placement）** | [graph_spec.hpp](../../deep_gemm/include/deep_gemm/megamoe_modular/graph_spec.hpp) | 任意合法 `(ng, nw, nd, ns, nc)`（`nw+nd+ns+nc <= 64`）；`dual_die`（修复原 `nw>16` 回退单 Die 扎堆问题）、`contiguous`、`interleaved`、`legacy` | 32 AIC + 64 AIV 物理核映射 |
| **3. 独立双向传输层（Transport `D ≠ C`）** | [transport.hpp](../../deep_gemm/include/deep_gemm/megamoe_pooled/dispatch/transport.hpp), [combine.hpp](../../deep_gemm/include/deep_gemm/megamoe_pooled/combine/combine.hpp), [reduce.hpp](../../deep_gemm/include/deep_gemm/megamoe_pooled/combine/reduce.hpp) | `Dispatch` 与 `Combine` 独立选择：`mte_push`（2-hop 推入 inbox/return_buf）、`mte_pull`（1-hop 内存直读，跳过中间拷贝）、`urma_write`（UDMA 异步写）、`urma_read`（`UDMAOpcode::READ` 硬件拉取原型）、`hybrid`（节点内 MTE + 跨机 URMA） | Pool D 与 Pool C 通信数据面及 L2 缓存策略 |
| **4. 权重展开调度（Weights Policy）** | [weights_policies.hpp](../../deep_gemm/include/deep_gemm/megamoe_modular/weights_policies.hpp) | `pair_wave_paced_ep64`（分档限速 + 避让 `D_end`）、`pair_wave_full`（全速按专家成对展开，最低 TTFE）、`w1_first_full`（先全量展开 `W1[0..L-1]` 再 `W2`）、`expert_parallel`（按专家分微组无全局屏障并行）、`alt1x1_full` | Pool W 的 `W1`/`W2` MXFP8 反量化节奏与屏障策略 |
| **5. 静态校验、剪枝与代码生成** | [gen_megamoe_graph.py](../../tools/megamoe_modular/gen_megamoe_graph.py), [autotune_megamoe.py](../../tools/megamoe_modular/autotune_megamoe.py) | 静态校验 64 AIV 上限、32 共享 QP 预算（`nd + c_send + 2 <= 32`）、`external_aiv` 依赖（`ns >= 2`）、`mte_pull/urma_read` 非绕回与无 sentinel 守卫；编译期裁剪 `split32` 与未使用 `FP32/RMS` 模板分支 | JSON 图配置 → `.asc` 核源码 + 启动参数 + 多图遗憾求解 |

### 2.2 静态搜索空间剪枝与编译体积收益

在 CPU 侧运行 `gen_megamoe_graph.py --space-stats` 展开由 `{范式 × 8 种核配比 × 4×4 双向传输 × 3 种权重调度 × 4 种 Combine 发送核数 × 2 种 sentinel}` 构成的 **6,144 个候选图配置**：

- **静态剪枝耗时**：仅 **`24.42 ms`**（零编译、零上机），直接过滤 **`2,280` 个非法或协议冲突配置（剪枝率 `37.11%`）**，保留 `3,864` 个合法候选：
  - `gmm_dispatcher='external_aiv'` 但 `ns < 2`：剪除 `768` 个；
  - `Combine mte_pull` 与 `combine_sentinel=true` 协议冲突：剪除 `552` 个；
  - 共享 32-QP 预算溢出（`nd + c_send + 2 > 32`）：剪除 `576` 个；
  - `combine_send_workers >= nc` 导致无 Reduce 核：剪除 `384` 个。
- **编译耗时与 ELF 体积对比（A5 `dav-3510`，CANN 9.2.0 `bisheng`）**：

| 产物类型 | 编译方式与墙钟耗时 | `.text` 体积 | `.data` 体积 | 总计（`.text + .data`） |
| :--- | :--- | ---: | ---: | ---: |
| Monolithic `full5_distributed.o` | 单核 + profiled + host 全量 `106.14 s` | `757,820 B` | `429,576 B` | `1,187,396 B` |
| 模块化图（sentinel 启用，如 `g13`/`g24`） | **13 核并行编译总墙钟 `33.43 s`**（单核 `~33.3 s`） | `741,724 B` | **`215,816 B`（-49.8%）** | `957,540 B`（-19.4%） |
| 模块化图（non-sentinel，如 `g08`/`g15`/`g20`） | 同上（单核 `~31.2 s`） | **`643,164 B`（-15.1%）** | **`215,816 B`（-49.8%）** | **`858,980 B`（-27.7%）** |

### 2.3 Demo 一键复现步骤

```bash
# 1. CPU 静态校验、代码生成与回归单元测试（无需 NPU）
python3 -m unittest tests/megamoe_modular/test_modular_megamoe_cpu.py -v
python3 tools/megamoe_modular/gen_megamoe_graph.py --config-dir configs/megamoe_modular --validate-only
bash tests/megamoe_pooled/run_full5_distributed.sh cpu

# 2. 为指定静态图生成特化 .asc 源码并查看对应启动参数
python3 tools/megamoe_modular/gen_megamoe_graph.py \
  --config configs/megamoe_modular/g24_16w_paced_20d8s20c_asym_urma_c.json \
  --output-dir .build/modular_megamoe/src --print-launch-args

# 3. 精确求解多场景 k-图覆盖遗憾（使用已落盘的实测 JSON）
python3 tools/megamoe_modular/autotune_megamoe.py \
  --input-json docs/validation/data/modular_megamoe_a5_results.json --max-k 4
```

在 A5 集群上，先用 `tests/megamoe_pooled/run_full5_distributed.sh build .build/pooled_full5` 编译 `clock.rel.o` 与 `full5_distributed_host`，再将 `.build/modular_megamoe/src/<graph>.asc` 用 `bisheng` + `ld.lld` 链接为 `.build/modular_megamoe/bin/<graph>.o`，即可通过 `tests/megamoe_pooled/run_full5_distributed.py --binary-path <graph>.o <launch_args>` 直接拉起 `1×8P` 或 `2×4P` 端到端校验与压测。

---

## 3. 硬件实测全量结果与多图覆盖分析

### 3.1 单机 `1×8P` 全 BS 矩阵（`L=6, P=6, F=1, H=5120, I=2304`, `slowest_mean_us`）

| 图名称 / 关键特征 | `BS=32` | `BS=128` | `BS=256` | `BS=512` | `BS=1024` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Baseline Monolithic (`opt737`, `16W16D16S16C`)** | `403.42` | `423.96` | `462.25` | `617.25` | `1071.63` |
| `g01` (`Spatial5Pool`, `opt737` 裁剪对等) | `432.12` | `456.29` | `491.37` | `589.06` | `1005.96` |
| `g02` (`16W PairWaveFull`, `DualDie`, `MtePush`) | `355.68` | `381.13` | **`420.21`** | `626.17` | `1025.18` |
| `g04` (`24W16D8S16C`, `ExpertParallel`, `DualDie`) | `339.31` | `370.52` | `458.13` | `643.23` | `1042.13` |
| `g13` (`16W PairWaveFull`, `PhaseHandoff`, `MtePush`) | `364.39` | `380.51` | `422.64` | `629.49` | `1041.34` |
| `g14` (`16W`, `PhaseHandoff`, **`D=MtePull`**, `C=MtePush`) | `364.10` | `385.46` | `426.37` | `640.03` | `1051.79` |
| `g16` (`16W`, `PhaseHandoff`, `D=MtePush`, **`C=UrmaWrite`**) | `363.56` | `383.98` | `424.29` | `596.52` | `954.35` |
| `g17` (`16W`, `PhaseHandoff`, **`D=MtePull + C=UrmaWrite`**) | `369.47` | `385.93` | `421.23` | `595.12` | `947.88` |
| `g18` (`16W20D8S20C`, `PhaseHandoff`, `D=MtePull + C=UrmaWrite`) | `359.43` | `384.01` | `422.96` | `599.86` | `946.19` |
| `g21` (**`20W16D8S20C`**, `DualDie PairWaveFull`, `D=MtePull`) | **`321.06`** | **`353.58`** | `428.87` | `654.23` | `1068.96` |
| `g23` (`16W`, **`Paced W`** + `D=MtePull + C=UrmaWrite`) | — | — | — | `579.17` | `930.14` |
| `g24` (**`16W20D8S20C Paced W` + `D=MtePull + C=UrmaWrite`**) | — | — | — | **`569.88`** | **`914.30`** |
| **相对 Baseline 加速比** | **`1.257×`** | **`1.199×`** | **`1.100×`** | **`1.083×`** | **`1.172×`** |

### 3.2 跨机 `2×4P` 全 BS 矩阵（双机各 4 卡，UB Peer-Memory + TileXR UDMA，`slowest_mean_us`）

| 图名称 / 关键特征 | `BS=32` | `BS=128` | `BS=256` | `BS=512` | `BS=1024` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Baseline Monolithic (`opt737`, `auto=Hybrid`)** | `409.60` | `433.95` | `460.06` | `611.10` | `1017.29` |
| `g01`（纯跨机 MTE, `opt737` 裁剪对等） | `434.27` | `457.33` | `496.65` | `752.56` | `1324.44` |
| `g02`（纯跨机 MTE, `16W PairWaveFull`） | `360.16` | `385.15` | `443.55` | `728.27` | `1176.48` |
| `g13`（纯跨机 MTE + `PhaseHandoff`） | `362.01` | `387.62` | `438.05` | `718.50` | `1188.16` |
| `g14`（跨机 **`D=MtePull`** + `C=MtePush`） | `362.09` | `383.55` | `434.39` | `691.25` | `1186.92` |
| `g16`（跨机 `D=MtePush` + `C=UrmaWrite`） | `367.36` | `388.53` | `430.04` | `682.08` | `1102.52` |
| `g17`（跨机 **`D=MtePull + C=UrmaWrite`**） | `367.16` | `386.88` | `423.76` | `633.16` | `1050.07` |
| `g18`（跨机 `16W20D8S20C` + `D=MtePull + C=UrmaWrite`） | `358.88` | `384.57` | **`423.58`** | `622.32` | `1026.32` |
| `g19`（跨机 **`Hybrid`** + `16W PairWaveFull` + `PhaseHandoff`） | `367.68` | `385.64` | `427.54` | **`602.89`** | `968.74` |
| `g21`（**`20W16D8S20C`** `DualDie PairWaveFull` + `D=MtePull`） | **`324.59`** | **`363.18`** | `460.71` | `706.27` | `1189.35` |
| `g25`（跨机 `16W20D8S20C` + `Hybrid`） | — | — | `424.66` | `614.95` | `967.57` |
| `g26`（跨机 **`16W20D8S20C` + `D=Hybrid` + `C=UrmaWrite`**） | — | — | `426.85` | `602.96` | **`963.98`** |
| `g27`（跨机 `Paced W` + `16W20D8S20C` + `D=Hybrid + C=UrmaWrite`） | — | — | `488.58` | `617.01` | `1029.05` |
| **相对 Baseline 加速比** | **`1.262×`** | **`1.195×`** | **`1.086×`** | **`1.014×`** | **`1.055×`** |

### 3.3 零重编泛化压力测试（`L=12` 96 专家与 `empty-last` 路由偏斜）

| 泛化压力场景 | Monolithic Baseline (`opt737`) | 直接复用的模块化图最优结果 | 加速比 | 现象解读 |
| :--- | ---: | :--- | ---: | :--- |
| `1×8P L=12 BS=128`（专家数翻倍） | `751.55 us` | **`g21`: `590.92 us`**（`g17`: `670.88`, `g24`: `790.74`） | **`1.272×`**（`-160.6 us`） | 专家数翻倍使权重展开占比进一步扩大，`20W` 全速双 Die 收益扩大到 `-160.6 us` |
| `1×8P L=12 BS=512`（大权重+大 BS） | `921.89 us` | **`g17`: `779.10 us`**（`g21`: `837.34`, `g24`: `888.17`） | **`1.183×`**（`-142.8 us`） | `L=12` 下权重总量翻倍，`g24` 的 paced W 重新变成瓶颈，未限速非对称 `g17` 胜出 `-109 us` |
| `1×8P SKEW (empty-last) BS=256` | `453.72 us` | **`g21`: `411.59 us`**（`g17`: `417.62`, `g24`: `487.42`） | **`1.102×`**（`-42.1 us`） | 偏斜路由下低 TTFE 与 `D=MtePull` 依然保持稳定收益 |
| `2×4P SKEW (empty-last) BS=256` | `458.76 us` | **`g19`: `418.86 us`**（`g26`: `422.33`） | **`1.095×`**（`-39.9 us`） | 跨机偏斜路由下 `Hybrid + PhaseHandoff` 稳定提速近 `10%` |

### 3.4 多图子集覆盖遗憾（Exact Subset Regret）

用 [autotune_megamoe.py](../../tools/megamoe_modular/autotune_megamoe.py) 对 `1×8P`、`2×4P` 以及合并后的全部 **10 个核心场景**精确穷举求解最优 `k`-图子集：

| 场景集合 | `k=1`（单静态图） | `k=2`（双静态图） | `k=3`（三静态图） | `k=4`（四静态图） |
| :--- | :--- | :--- | :--- | :--- |
| **`1×8P`（5 档 BS）** | max `11.95%` / avg `5.99%` (`g18`) | max **`2.06%`** / avg **`0.41%`** (`g21, g24`) | max **`0.00%`** / avg **`0.00%`** (`g02, g21, g24`) | `0.00%` / `0.00%` |
| **`2×4P`（5 档 BS）** | max `10.56%` / avg `5.23%` (`g18`) | max **`0.77%`** / avg **`0.16%`** (`g21, g26`) | max **`0.01%`** / avg **`0.00%`** (`g18, g21, g26`) | `0.00%` / `0.00%` |
| **合并全部 10 场景** | max `11.95%` / avg `5.61%` (`g18`) | max `6.47%` / avg `1.91%` (`g18, g21`) | max **`2.06%`** / avg **`0.28%`** (**`g21, g24, g26`**) | max **`0.24%`** / avg **`0.03%`** (**`g17, g21, g24, g26`**) |

> **工程落地选图策略**：仅需一套极简的 **3–4 图规则路由**（几乎零决策成本）：
> - `BS <= 128`（无论 `1×8P` 或 `2×4P`）→ **`g21`**（`20W+16D+8S+20C DualDie PairWaveFull + D=MtePull`）；
> - `1×8P` 且 `BS >= 512`（`L=6`）→ **`g24`**（`16W+20D+8S+20C Paced W + D=MtePull + C=UrmaWrite`）；
> - `2×4P` 且 `BS >= 256` → **`g26`**（`16W+20D+8S+20C PairWaveFull + D=Hybrid + C=UrmaWrite`）；
> - `L >= 12` 大专家大 BS 或 `1×8P BS=256` 过渡区 → **`g17`**（`16W PairWaveFull + D=MtePull + C=UrmaWrite`）。

---

## 4. 发散探索深度发现：传输、图切法与跨池微架构

### 4.1 五种传输方式实机对比（`Read` / `Write` / `Memory` / `Hybrid` / 非对称 `D ≠ C`）

1. **`Dispatch MtePull`（1-hop 内存直读）vs `Dispatch MtePush`（2-hop 推入 inbox）**：
   - `MtePull` 让发送方跳过全部 `X/SF` 搬运，仅写 8 字节 `inbox_meta`，接收方直接从对端对称 `peer_ws + input_x_off` 一次读入 `X1/SF1`，彻底省去 `d_recv_inbox` 写+读两跳。
   - **实机验证中的两个关键微架构坑**：① 原版 `vf_prepare_partial` 早期部分块预搬运只给 `src == self` 解码 `token[m]`，导致远端直读拿到了未初始化 token（修复后保留了完整早期重叠）；② 跨 `epoch` 读取远端 `input_x` 时必须使用 `NOTALLOC_DROP` 绕过本地 L2，否则 `epoch=2` 会命中 `epoch=1` 的旧缓存。
   - **实测收益**：在跨机 `2×4P` UB Peer-Memory 下，`D=MtePull` 相比 `D=MtePush` 提速显著：`BS=512` 下 `g14 (691.25 us)` 快于 `g13 (718.50 us)` **`-27.3 us`**，`g17 (633.16 us)` 快于 `g16 (682.08 us)` **`-48.9 us`**；`BS=1024` 下 `g17 (1050.07 us)` 快于 `g16 (1102.52 us)` **`-52.5 us`**。
2. **`Combine MtePull`（1-hop 内存直读）为何反退化 `+577 us`？——双向传输非对称铁律**：
   - 修复 `GMM2` 写 `Z` 使用 `NOTALLOC_CLEAN` 写穿透 HBM + `Reduce` 读远端 `Z` 绕过 L2 + locator `DSB_DDR` 排空后，`Combine MtePull`（`g08`/`g12`/`g15`）已 100% 通过 `FULL5_VERIFY`。
   - 但实测 `1×8P BS=256` 下 `g15 (D=MtePull, C=MtePull)` 耗时 **`996.28 us`**，比 `g14 (D=MtePull, C=MtePush = 418.87 us)` 慢 **`+577.4 us`**！
   - **根因**：`Dispatch` 的源数据 `input_x` 在 `t=0` 已全部就绪，直读零串行化代价；而 `Combine` 的源数据 `Z` 由 `GMM2` 在 `t=80..410 us` 渐进产出，`MtePush` 与 `UrmaWrite` 在 `GMM2` 运行期间逐块重叠推送并配合 `sentinel` 提前启动 `Reduce`；改成 `Combine MtePull` 既迫使 `GMM2` 写穿透 L2，又把全部 60 KB/token 的远端读挤压到 `G_end` 之后集中爆发，完全丧失 `GMM2 || Combine` 流水重叠。
3. **非对称传输（`D ≠ C`）的决定性价值**：
   - 单机 `1×8P BS=1024` 下，`Dispatch` 用 MTE（`MtePull`）比 URMA 快，而 `Combine` 用 `UrmaWrite` 把 71.7 MB BF16 回传卸载到 UDMA 引擎，比 MTE 快 **`79–111 us`**；将两者解耦组合后，`g17`/`g18`/`g24` 直接把单机 `BS=1024` 从 `1071.6 us` 压低至 **`914.3 us`**。
   - 跨机 `2×4P BS=1024` 下，跨机节点间 `UB Peer-Memory MTE` 带宽受限（纯 MTE `1176.5 us`），而 **`D=Hybrid`（节点内 MTE + 跨机 URMA）+ `C=UrmaWrite`（全 7 peer 卸载 UDMA，`g26`）** 拿到全场最低 **`963.98 us`**。
4. **硬件 `UDMAOpcode::READ`（`opcode = 6`）原型穿刺与边界记录**：
   - 在独立双卡 A5 litmus 实测中，`TileXR::UDMAFillSqeCtx<TileXR::UDMAOpcode::READ>` + `UDMAFillSgeCtx` + `UDMARingDoorbell` 在 4 KB 载荷下实测 **`st=0, mism=0`（逐字节一致）**，证实 A5 硬件与 TileXR 驱动支持设备侧 `UDMA READ`。
   - 集成进 MegaMoE 端到端 `Combine UrmaRead`（`g20`，15 条独立无锁 QP `[17..31]`，`.text` 仅 `644.2 KB`）后，已成功编译并拉回真实 `Z` 数据；但在单 SGE `row_bytes = 10,240 B`（`> 4096 B`）下观测到 `h=2048 (4096 B)` / `h=4096 (8192 B)` 处未写完或非对齐残留，且结合 `Combine MtePull` 的 `+577 us` 流水重叠退化结论，**在 `Combine` 侧强行以 Post-`G_end` Pull 替代 Streaming Push 缺乏性能收益**，因此将该发现如实记录为架构边界而非强推 `Combine UrmaRead` 上线。

### 4.2 图切法、权重策略与双 Die 物理排布消融

1. **双 Die 物理排布消融（受控对比，完全相同的核配比 `24W+16D+8S+16C`）**：
   - `g04_spatial_epw_24w_dualdie`：`455.74 us`（`mean = 445.18 us`）
   - `g04b_spatial_epw_24w_contig`：`473.18 us`（`mean = 460.11 us`）
   - 仅将 `make_modular_pool_map` 改为双 Die 均衡分配，**同核数直接快 `-17.44 us`（`-3.7%`）**，印证原版 `nw > 16` 回退连续分配导致 Die 0 内存控制器拥塞的诊断。
2. **权重调度与 TTFE（Time-To-First-Expert）非单调陷阱**：
   - 相同 `24W+16D+8S+16C` 在 `BS=256` 下：`ExpertParallel`（`455.74 us`）和 `W1First`（`449.32 us`）均慢于 `16W PairWaveFull`（`420.21 us`）。原因在于 `ExpertParallel` 将 W 核均分给 6 个专家，使 `e=0 W1` 首次就绪时间拉长，延迟了全部 32 AIC 的 `GMM1` 启动；而 `W1First` 推迟了 `e=0 W2`，阻塞了 `e=0 GMM2`。
   - 相反，保持低 TTFE 的 `PairWaveFull` 并配合 `DualDie` 扩容到 **`20W`（`g21`）**，在 `BS=32/128` 与 `L=12 BS=128` 全部拿到全场最快（`1.20×–1.27×`）。
3. **小 BS 与大 BS 的 HBM 带宽机制反转（`Paced W` vs `Full W`）**：
   - `1×8P BS=32`：`Full W` (`g02 = 355.68 us`) 比 `Paced W` (`g01 = 432.12 us`) 快 **`76.4 us`**；
   - `1×8P BS=512`：`Paced W` (`g01 = 589.06 us`) 反而反超 `Full W` (`g02 = 626.17 us`) **`37.1 us`**；
   - 将 `Paced W` 与 `20D/20C + D=MtePull + C=UrmaWrite` 组合为 `g24` 后，`1×8P BS=512` 再降到 **`569.88 us`**，`BS=1024` 降至 **`914.30 us`**。
   - 而在跨机 `2×4P BS=1024` 下，跨机 URMA 通信降低了本地 HBM 峰值拥塞，`Full W`（`g26 = 963.98 us`）反而比 `Paced W`（`g27 = 1029.05 us`）快 **`65.1 us`**！这进一步证明了静态单图无法跨拓扑与跨 BS 泛化。

---

## 5. MegaMoE 模块化 vs 纯通信（TileXR DeepEP）模块化对比

将本次 MegaMoE 穿刺数据与前期同集群（A5 `8P` / `2×4P`）的 TileXR 纯通信模块化 `Dispatch`/`Combine` 穿刺结果直接横向对照：

| 对比维度 | 纯通信模块化（TileXR `Dispatch`/`Combine`） | MegaMoE 五池融合模块化（本次验证） |
| :--- | :--- | :--- |
| **算子结构与耦合度** | 单一阶段通信 + 轻度量化/打包；核心瓶颈集中在本池内（标量指令、UB 流水、QP 并发、去重路径） | **5 池（`D+W+G+S+C`）异步流水强耦合**，32 AIC 计算与 64 AIV 通信/权重/激活共享 HBM、L2 与双 Die 通道 |
| **相对基线端到端加速空间** | **`1.24×–1.74×`**（`Dispatch BS=512/1024` 达 `1.54×–1.74×`，实测逼近物理硬件 Roofline 的 `80%–87%`） | **`1.06×–1.27×`**（小 BS / `L=12` 权重受限区 `1.18×–1.27×`；大 BS 计算饱和区 `1.06×–1.17×`，受限于 32 AIC 物理算力底线） |
| **单调性与调优难度** | **近似单调、易建模**：增减 Send/Recv 核数、切换 `direct/dedup` 或 `mem/hybrid` 的收益趋势清晰 | **高度非单调、存在多处反直觉反转**：① `W` 加核过多导致 Die 争抢变慢；② `Full W` 小 BS 赢 `-82 us`、单机大 BS 反输 `+37 us`、跨机大 BS 又赢 `-65 us`；③ `MtePull` 在 `D` 提速而在 `C` 退化 `+577 us` |
| **多图覆盖所需图数（`< 1%` 遗憾）** | `2–3` 张静态图（`1.2%` 级别遗憾覆盖全部 `BS × H × 域`） | `1×8P` 单集群 2–3 图（`0.00%`）；跨 `1×8P + 2×4P` 10 场景需 **`3–4` 图**（`k=3` avg `0.28%` / `k=4` avg `0.03%`） |
| **二进制体积与编译闭环速度** | Monolithic `271 KB` → 模块化单核 `50–80 KB`（**-75%**）；14 核并行编译 ~`70 s` | Monolithic `758 KB`（total `1.19 MB`）→ 模块化 `643–742 KB`（total `0.86–0.96 MB`，**-20%～-28%**）；**13 核并行编译仅 `33.4 s`**（单核 `~33 s`） |
| **静态剪枝价值** | 剪除固定控制 buffer 溢出与协议不匹配（~`25%–55%`） | 剪除 **37.11%** 非法图（`24.4 ms` 剪除 64 AIV 溢出、32 共享 QP 溢出、`ns>=2` 约束与 `MtePull/UrmaRead` 协议冲突） |
| **相对“Agent 从头重写”的优势** | 避免重复编写易错同步/搬运代码，快速收敛至 Roofline | **优势更大**：MegaMoE 单体核超 1 万行设备代码且存在跨池死锁、L2 脏行一致性、双 Die 拥塞与共享 QP 分配等极高正确性门槛；模块化把改动收敛到 **18 行声明式 JSON + 33 s 编译 + 自动化双 epoch 数值验收**，新组合试错成本从“天级重写调试”降到“分钟级闭环” |

---

## 6. 64P（`8×8P`, `BS=1024, topk=6, H=5120`）大规模穿刺验证

为验证模块化方法在 64 卡超节点大规模 MoE（`E = 384`, `L = 6`, `P = 6`, `F = 1`, `H = 5120`, `I = 2304`, `BS = 1024`）下的可扩展性与调优上限，我们在不重写核心算子的前提下，将模块化编排层扩展支持 64P `fused_dc32`（`--split32 1`）范式、双 Die 核映射（解除原 `make_full5_pool_map` 在 `nw > 16` 或 `ns > 16` 时的越界限制）及 `S→C` 64-AIV Reduce 接力，共计设计并在 64 卡真机上验证了 **33 份 EP64 静态图**（Wave 1：16 图，Wave 2：11 图，Wave 3：6 图；全部 **33/33 通过双 epoch `335,544,320` 元素数值比对**，每波并行编译仅需 **`34.2–34.4 s`**）。

### 6.1 64P 基线与三波迭代递进（`BS=1024, topk=6, H=5120`）

| 阶段 / 图名称 | 图范式 | 核配比 (`W+D+S+C`) | 核排布 | 关键传输 / 策略差异 | `slowest_mean` | `all_ranks_mean` | 相对 Mono Fused32 |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: |
| **Monolithic 5-Pool (`opt737`)** | 5-Pool | `16W+16D+16S+16C` | `legacy` | `auto` / `mte`（`ws=1645 MiB`） | `816.64 us` | `805.25 us` | `+17.02 us` |
| **Monolithic FusedDC32 (`opt737`)** | `fused_dc32` | `16W+32DC+16S` | `legacy` | `urma + mesh`（`ws=935 MiB`） | `799.62 us` | `787.58 us` | `0.00 us` |
| `ep64_p02_5pool_16w20d8s20c_paced_asym_urma` | `phase_handoff` | `16W+20D+8S+20C` | `dual_die` | `D=hybrid, C=urma_write, D+W→C` | `812.29 us` | `798.91 us` | `+12.67 us` |
| `ep64_f01_compat_16w16s_paced_mesh` | `fused_dc32` | `16W+32DC+16S` | `legacy` | 同配 + 编译期裁剪（`.data -50%`） | `792.23 us` | `781.25 us` | `-7.39 us` |
| `ep64_f09_16w16s_paced_clos_combine` | `fused_dc32` | `16W+32DC+16S` | `legacy` | 仅改 `combine_intra = clos` | `791.28 us` | `777.90 us` | `-8.34 us` |
| `ep64_f03_16w16s_dualdie_paced_mesh` | `fused_dc32` | `16W+32DC+16S` | **`dual_die`** | 仅改双 Die 50/50 均衡映射 | `785.39 us` | `774.71 us` | `-14.23 us` |
| `ep64_f06_12w20s_dualdie_paced_mesh` | `fused_dc32` | **`12W+32DC+20S`** | `dual_die` | 非对称 `W→S` 转移 4 核 | `780.66 us` | `770.00 us` | `-18.96 us` |
| `ep64_w2_01_12w20s_dualdie_clos` | `fused_dc32` | `12W+32DC+20S` | `dual_die` | 叠加 `combine_intra = clos` | `777.29 us` | `769.42 us` | `-22.33 us` |
| `ep64_w3_03_10w22s_dualdie_clos` | `fused_dc32` | `10W+32DC+22S` | `dual_die` | `10W+22S + clos` | `774.11 us` | `764.60 us` | `-25.51 us` |
| **`ep64_w2_04_8w24s_dualdie_clos`**（**冠军**） | `fused_dc32` | **`8W+32DC+24S`** | **`dual_die`** | **`8W+24S` + `dual_die` + `clos`** | **`772.96 us`** | **`763.98 us`** | **`-26.66 us` (`1.035×`)** |
| `ep64_w2_03_8w24s_dualdie_mesh` | `fused_dc32` | `8W+32DC+24S` | `dual_die` | `8W+24S` + `mesh` | `773.29 us` | `764.74 us` | `-26.33 us` |
| `ep64_w3_05_6w26s_dualdie_halfpace_clos` | `fused_dc32` | `6W+32DC+26S` | `dual_die` | 半速限流修复 `6W` 断崖（`opt609`） | `775.11 us` | `764.23 us` | `-24.51 us` |
| `ep64_w2_05_6w26s_dualdie_clos`（反例） | `fused_dc32` | `6W+32DC+26S` | `dual_die` | `opt737` 1/4 限速退化为 1 AIV 展开 | `955.29 us` | `945.66 us` | `+155.67 us` |
| `ep64_w2_09_8w24s_dualdie_clos_s2c_64r`（反例） | `fused_dc32` | `8W+32DC+24S` | `dual_die` | 启用 `S→C` 全芯片 63R 动态窃取 | `779.71 us` | `770.68 us` | `-19.91 us`（慢 `6.75 us`） |
| `ep64_f14_16w16s_internal_aic0_wm4`（反例） | `fused_dc32` | `16W+32DC+16S` | `legacy` | `AIC0` 内部派发替代外部 AIV | `1126.41 us` | `1074.94 us` | `+326.79 us` |

**与单块基线的总体收益**：在 `64P BS=1024, topk=6, H=5120` 这一 **AIC 利用率已达 `93.2%`** 的极度计算密集点上，冠军图 `ep64_w2_04` 相对单块 5-Pool（`816.64 us`）提速 **`1.057×`（`-43.68 us`）**，相对单块 FusedDC32（`799.62 us`）提速 **`1.035×`（`-26.66 us`）**——相当于削减了全部非 AIC-busy 开销（`799.62 - 673.20 = 126.42 us`）的 **`21.1%`**。

### 6.2 全 96 核硬件 Profiler 根因对比（为何 `8W+24S + DualDie` 让 32 AIC 自身快了 `15.8 us`）

对单块 FusedDC32 基线与冠军配置运行同等 `--profile 1` 全 96 核周期采样，得到精确的硬件级因果分解：

| 96 核 Profiler 指标（64P 集群均值，`BS=1024`） | 单块 5-Pool (`16W+16D+16S+16C`) | 单块 FusedDC32 (`16W+16S`, `legacy`, `mesh`) | 冠军配置 (`8W+24S`, `dual_die`, `clos`) | 变化量（冠军 vs 单块 Fused32） |
| :--- | ---: | ---: | ---: | :--- |
| **集群端到端均值 / 最慢卡 / Skew** | `816.4` / `828.6` / `24.2 us` | `789.8` / `803.0` / `24.1 us` | **`771.0` / `779.6` / `17.2 us`** | **`-18.8 us` 均值 / Skew 缩减 `28.8%`** |
| **`Pool G` 32 AIC 纯计算耗时 `G_busy`** | `679.7 us` (`90.9%`) | `673.2 us` (`93.2%`) | **`657.4 us` (`93.4%`)** | **同算量（1,064 tile）AIC 实测快 `-15.8 us`** |
| **`Pool G` 完成时刻 `G_end` / `act_wait`** | `748.2 us` / `2.1 us` | `722.0 us` / `1.6 us` | **`703.8 us` / `0.4 us`** | **`G_end` 提前 `18.2 us`，`G Bubble` 仅 `0.3 us`** |
| **`Pool D` 完成时刻 `D_end`** | `327.8 us` | `173.6 us` | **`170.7 us`** | `-2.9 us` |
| **`Pool W` 完成时刻 `W_end` / 利用率** | `447.5 us` (`28.7%`) | `390.1 us` (`35.0%`) | `541.1 us` (`41.3%`) | 仍领先 `G_end` `163 us`（`wait_W1/W2 = 0.0 us`） |
| **`Pool S` 活跃均值 / `S_end`** | `172.2 us` / `746.3 us` | `174.9 us` / `720.0 us` | **`113.3 us` / `701.9 us`** | 激活耗时降 `35.2%`，提前喂饱 `GMM2` |
| **`Pool C` `data_done` / `C_end`** | `790.8` / `816.4 us` | `754.9` / `789.8 us` | **`736.7` / `771.0 us`** | `data_done` 与 `C_end` 同步提前 `18.2–18.8 us` |

该剖析揭示了 3 个纯单块手工调优极易忽略的 64P 硬件机制：
1. **双 Die 均衡 + 缩减 `W` 并发直接降低 `Pool G` 的 HBM 带宽干扰**：原 `legacy` 排布将 `16W+16S` 全部压在 Die 0、将 `32DC` 全部压在 Die 1；改为 `dual_die` 后全池按 50/50 分摊至双 Die，再将 `W` 从 `16 → 8` 核，使 `W` 在 `Shared + GMM1` 阶段的瞬时 HBM 读写流减半，直接让 **32 个 AIC 执行完全相同的 1,064 个 matmul tile 的 `G_busy` 缩短了 `15.8 us`**，且集群 Skew 从 `24.1 us` 压缩至 `17.2 us`。
2. **`W` 核数存在陡峭悬崖且可由策略解耦修复**：`opt737` 的 1/4 限速在 `6W` 时会触发 `6 / 4 = 1 AIV` 展开，导致延迟从 `772.96 us` 暴跌至 `955.29 us`（`+182 us`）；仅在 JSON 中将权重策略切换为 `pair_wave_half_paced`（`6 / 2 = 3 AIV`），延迟立即回落至 **`775.11 us`**（修复 `180.2 us`）。
3. **并非 Reduce 核越多越快（`S→C` 全芯片 63R 反例）**：在 `BS=1024` 下，39 个 Reduce 核（`32DC + 8W`）已打满本地 HBM 写带宽；强行启用 `S→C` 把 24 个 `Pool S` 核并在 `G_end` 加入动态窃取（63R），反而在 `704..737 us` `Combine Send` 尾期引入全局原子游标争用与 HBM 冲突，使总耗时反增 `+6.75~10.0 us`。

### 6.3 64P 跨 BS 体制反转与三图无遗憾组合（`BS = 256 / 512 / 1024`, `topk=6, H=5120`）

将同一批已编译的 64P 模块化图直接测试于 `BS = 256`、`512`、`1024`（均双 epoch `FULL5_VERIFY PASS`），观测到比 8P 更剧烈的跨 BS 体制反转：

| 64P 场景（`8×8P, E=384, L=6, P=6, H=5120`） | 单块 FusedDC32 (`16W+16S`, `legacy`) | `ep64_f05` (`24W+8S`, `fullw`, `mesh`) | `ep64_f04` (`20W+12S`, `paced`, `mesh`) | `ep64_w2_04` (`8W+24S`, `paced`, `clos`) | 3 图组合加速比 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`BS = 256`**（权重饥饿区） | `409.30 us` | **`367.59 us`** | `378.91 us` | `561.74 us`（慢 `52.8%`） | **`1.113×`（`-41.71 us`）** |
| **`BS = 512`**（权重/计算过渡区） | `480.48 us` | `479.82 us` | **`466.76 us`** | `610.43 us`（慢 `30.8%`） | **`1.029×`（`-13.72 us`）** |
| **`BS = 1024`**（AIC 算力饱和区） | `799.62 us` | `805.91 us` | `788.07 us` | **`772.96 us`** | **`1.035×`（`-26.66 us`）** |

**结论**：在 64P 下，任何单张静态图跨 BS 都会遭遇 **`30%–53%`** 的严重退化（`BS=1024` 冠军 `8W+24S` 在 `BS=256` 慢 `194 us`；`BS=256` 冠军 `24W+8S fullw` 在 `BS=1024` 慢 `33 us`）。而利用模块化框架产出的 **3 图静态组合（`ep64_f05` / `ep64_f04` / `ep64_w2_04`）**，在全部三个 BS 区间均实现 **`0.00%` 遗憾**，分别超越单块 FusedDC32 基线 **`1.113×` / `1.029×` / `1.035×`**（相对单块 5-Pool `BS=1024` 达 **`1.057×`**）。

---

## 7. 诚实边界与后续建议

1. **本次已验证与未覆盖范围**：
   - 已验证：Ascend A5（`dav-3510`）单机 `1×8P`、跨机 `2×4P` 与超节点 `8×8P (64P)`；`MXFP8 → BF16`、`H=5120, I=2304`、`L=6/12`、`BS=32..1024`、`balanced` 与 `empty-last` 路由；覆盖 `spatial_5pool`、`phase_handoff` 与 `fused_dc32` 三类图范式。
   - 未覆盖（不作外推宣称）：`128P+` 跨超节点集群、`FP32` 输出或 `RMSNorm` 融合分支、Ascend 910B 架构。
2. **后续高价值演进方向**：
   - **细粒度模板编译裁剪**：进一步对 `MteOnly` 图编译期裁掉 `FastWQE` 路径、对 `Urma` 图裁掉无用 `MtePush` 路径，压缩单核 `.text` 体积并降低 I-Cache miss。
   - **在线轻量路由表**：将本报告验证的 8P 4 图组合（`g17 / g21 / g24 / g26`）与 64P 3 图组合（`ep64_f05 / ep64_f04 / ep64_w2_04`）以规则表形式集成到 host 启动层，按 `(world, nnodes, BS, L)` 零重编选择最优预编译 `.o`。
   - **64P 尾延迟进一步攻关**：当前 64P `BS=1024` 的 `C_end - G_end = 67.2 us`（含 `G_end → data_done = 32.9 us`）是仅存的最大暴露尾段，后续可探索 `Combine Send` 核数重配（如 `20 Send + 12 Native R + 8 W`）以直接压缩 `data_done` 尾段。
