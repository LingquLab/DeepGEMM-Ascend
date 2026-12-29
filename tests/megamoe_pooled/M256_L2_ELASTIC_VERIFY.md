# MegaMoE v2：M128 vs M256 对比 & 双半区 L2 亲和零空泡弹性调度（A5 实机验证手册）

适用分支：`codex/megamoe-pooled-m256-l2-elastic`（基于 `origin/codex/megamoe-pooled-dev` `1a4c127`）

## 1. 功能与控制位总览

| 维度 | 选项 / 宏 | `RunConfig::reserved` 位 | 说明 |
|---|---|---:|---|
| **实验 1：Tile 形态** | `--gmm-tile m128n512` | 默认（无额外位） | Baseline `M128×N512` |
| | `--gmm-tile m256n256` | `bit 12` (`4096`, `kOptGmmM256N256Bit`) | **方案 A**：动态 `2×M128 -> M256×N256` 权重复用 + 奇数尾块自动回落 `M128×N512` |
| | `--gmm-tile native_m256n256` | 编译期 `-DDEEP_GEMM_POOLED_BLOCK_M=256u -DDEEP_GEMM_POOLED_BLOCK_N=256u` | **原生 `M256×N256`**（含纯 SIMD 2-row-packed N256 SwiGLU 与 `kActsPerK=2` 同步） |
| **实验 2：双半区 L2 调度** | `--l2-mode baseline` (`E2-0`) | `0` | 基线（Pool W 全 N-block K32 分片 + 全核自由偷取） |
| | `--l2-mode strict` (`E2-1`) | `bit 13` (`8192`, `kOptL2HalfStrictBit`) | 严格半区隔离（验证跨半区=0% 及静态固定半区的空泡代价） |
| | `--l2-mode elastic` (`E2-2`) | `bit 14` (`16384`, `kOptL2HalfElasticBit`) | **零空泡双半区弹性调度**：连续 N-split + `NORMAL_LAST_VICTIM` + 1-warp SIMT 无原子半区到达 + 独立 `WReady_dom0/1` + 闭环动态 `split_n` + `min(d0,d1)` 解耦准入 + 3 级弹性回落（Home -> Shared 干净偷取 -> `peer>=4` 受控 `FIRST_VICTIM` 尾部偷取） |
| | `--l2-mode elastic-win` (`E2-3`) | `bit 14 \| bit 15` (`49152`) | `E2-2` + L2 滑窗流控（`K_win=2`，通过 `WFree[e-2]` 抑制工作集超 64 MiB/半区）+ SwiGLU 按 N 半区对齐 |
| **路由分布** | `--route balanced \| skewed \| single-hot` | Host 侧构造 | 覆盖均匀、50%/25%/25% 偏斜含尾块、以及单热点大 M 极端场景 |

---

## 2. 第一阶段：3 池（W+G+S）单卡快速构建与验证（优先执行）

先确认 CANN 环境已加载并用 `npu-smi info` 找到空闲 A5 NPU（例如 `<DEV_ID>=0`）：

```bash
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest   # 按实际环境调整

# 1) 编译两套 WGS 实核（wgs_m128n512 同时支持 baseline & 方案A；wgs_native_m256n256 为原生 M256xN256）
bash tests/megamoe_pooled/run_m256_l2_experiments.sh build

# 2) 全矩阵功能正确性冒烟（--verify 1 逐元素对比 CPU 黄金参考，覆盖 3 种 Tile x 4 种 L2 模式 + skewed/single-hot）
bash tests/megamoe_pooled/run_m256_l2_experiments.sh smoke <DEV_ID>
```

**冒烟通过标准**：
- 所有组合输出 `status=PASS` 且零 `FAIL` / 零 `ACL error`；
- `E2-1 strict` 组 `WGS_L2_UTIL` 中 `cross_rt=0 (0.00%)`；
- `E2-2 elastic` / `E2-3 elastic-win` 组在 `balanced` 下 `cross_pct` 接近 `0%`（单热点/偏斜尾块允许极少量 `FIRST_VICTIM` 受控偷取消除尾泡，且 `half_skew_us` 明显小于 `strict`）。

---

## 3. 第二阶段：运行实验 1 & 实验 2 完整基准

```bash
# 实验 1：M128xN512 vs 方案A M256xN256 vs 原生 M256xN256
#   覆盖 T ∈ {128, 256, 512, 1024, 2048} x route ∈ {balanced, skewed, single-hot}
bash tests/megamoe_pooled/run_m256_l2_experiments.sh exp1 <DEV_ID>

# 实验 2：双半区 L2 亲和与零空泡弹性调度 4 组消融 (baseline / strict / elastic / elastic-win)
#   覆盖 3 种 Tile x 3 种路由 (T=1024) + T=256/2048 single-hot 任意 M 边界
bash tests/megamoe_pooled/run_m256_l2_experiments.sh exp2 <DEV_ID>
```

结果与自动汇总的 Markdown 表格位于 `.build/m256_l2/results_<timestamp>/`：
- `exp1_summary.md`：实验 1 耗时（ColdL2 / HotL2 `mean` & `p50`）、GMM wall、AIC 利用率（`aic_util_pct`）、有效行率（`row_eff_pct`）对比表；
- `exp2_summary.md`：实验 2 4 组消融表，重点对比：
  - `ColdL2 mean/p50` 端到端收益；
  - `dom0_busy_us` vs `dom1_busy_us` 与 `half_skew_us`（验证弹性调度消除 `strict` 带来的半区空泡）；
  - `cross_rt / total (cross_pct)` 与 `sh_steals`（验证跨半区脏读比例从 ~50% 降至 <3%）；
- `prof_exp*/chrome_trace_*.json`：可直接用 Perfetto (`ui.perfetto.dev`) 打开核对双半区 AIC / W / S 时间线。

如需快速单跑某一组配置：
```bash
# 例：单跑原生 M256xN256 + E2-3 elastic-win + skewed T=1024
.build/m256_l2/wgs_native_m256n256/wgs_host \
  --bench-bin .build/m256_l2/wgs_native_m256n256/wgs_bench.o \
  --prof-bin  .build/m256_l2/wgs_native_m256n256/wgs_prof.o \
  --device <DEV_ID> --tokens 1024 --experts 384 --ranks 64 --topk 6 --shared 1 \
  --hidden 5120 --intermediate 2304 --block-slots 76 --ng 32 --nw 16 --ns 16 \
  --pool-map paired --gmm-opt 737 --gmm-tile native_m256n256 \
  --l2-mode elastic-win --route skewed --verify 1 --warmup 10 --iters 30
```

---

## 4. 第三阶段：全五池（Full5: D+W+G+S+C）构建与联调

3 池验证通过后，编译并验证全五池分布式二进制（同时支持 `M128×N512` 与原生 `M256×N256`）：

```bash
export TILEXR_PREFIX=/path/to/tilexr   # 或设置 TILEXR_INCLUDE_DIR 与 TILEXR_LIBRARY_DIR

# 1) 编译两套 Full5 实核与 Host Runner
bash tests/megamoe_pooled/run_m256_l2_experiments.sh build-full5

# 2) 单机 EP8 端到端 X -> Y 精度与耗时对比（示例）
#   --gmm-opt 组合说明（在原有 737 基础上按位叠加）：
#     baseline            : 737
#     E2-2 elastic        : 737 + 16384       = 17121
#     E2-3 elastic-win    : 737 + 16384+32768 = 49889
#     方案A + E2-2        : 737 + 4096+16384  = 21217
#     方案A + E2-3        : 737 + 4096+49152  = 53985
#   注：开启 bit13/14 时 full5_distributed_host 自动将 Pool W/S/D/C 均衡分配至 DDie0 & DDie1。

# (a) Full5 M128xN512 + E2-3 elastic-win
python3 tests/megamoe_pooled/run_full5_distributed.py \
  --build-dir .build/m256_l2/full5_m128n512 \
  --nnodes 1 --node-rank 0 --master-addr 127.0.0.1 \
  --tokens 1024 --local-experts 6 --shared 1 \
  --gmm-opt 49889 --verify 1 --warmup 5 --iterations 20

# (b) Full5 方案A (M256xN256) + E2-3 elastic-win
python3 tests/megamoe_pooled/run_full5_distributed.py \
  --build-dir .build/m256_l2/full5_m128n512 \
  --nnodes 1 --node-rank 0 --master-addr 127.0.0.1 \
  --tokens 1024 --local-experts 6 --shared 1 \
  --gmm-opt 53985 --verify 1 --warmup 5 --iterations 20

# (c) Full5 原生 M256xN256 + E2-3 elastic-win
python3 tests/megamoe_pooled/run_full5_distributed.py \
  --build-dir .build/m256_l2/full5_native_m256n256 \
  --nnodes 1 --node-rank 0 --master-addr 127.0.0.1 \
  --tokens 1024 --local-experts 6 --shared 1 \
  --gmm-opt 49889 --verify 1 --warmup 5 --iterations 20
```

## 5. 编译排错速查（A5 `bisheng` `dav-3510`）

1. **UB 栈预留**：`wgs_ep64_*.asc` 与 `full5_*.asc` 均引入了 1-warp SIMT VF，**不要**传 `--cce-disable-vf-stack-reserved-ubuf`（脚本已自动省略）。
2. **`bisheng` 核函数栈对齐**：所有新加共享状态均放在 `GmmPoolHeader` / `GmmPoolHeader2B`（GM 128B 隔离）与 `__ubuf__` 中，未向设备栈结构体添加 `alignas(>8)`。
3. **如开启 `msprof` 硬件 L2 指标采集**：重点核对 `l2_read_hit_rate`、`l2_write_hit_rate` 与跨 Die 流量（验证 `E2-2/E2-3` 下 `CopyBack` 与跨半区读显著下降）。
