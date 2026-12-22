# MegaMoE v2 全五池（D+W+G+S+C）多机分布式验证与基准说明（EP8 / EP16 / EP32 / EP64）

本套脚本用于直接在 Ascend A5 多卡/多机集群（支持 1–32 台机器、每机 8 卡，涵盖 **8P / 16P / 24P / 32P / 64P / ... / 256P**）上构建、端到端验证和压测**完整五池单核融合算子**（`① Dispatch + ② Weights + ③ GMM + ④ SwiGLU + ⑤ Combine`，96 核零空闲，零 Mock）。

- **零外部框架依赖**：仅依赖 CANN 9.3.0 + TileXR 核心 SDK（`include/tilexr/` 与 `lib64/libtile-comm.so`）+ Python 3 标准库，无需 Torch、MPI 或 HCCL。
- **单域 32-QP 严格隔离**：每卡建立 1 个 32-QP TileXR 共享域，物理 SQ/CQ 在 `Pool D`（`QP 0..N_D`）与 `Pool C`（`QP N_D+1 .. N_D+1+senders`）间严格不交（`SQ_D ∩ SQ_C = ∅`，`CQ_D ∩ CQ_C = ∅`），启动前自动通过 `validate_run_config(kAllPoolsMask)` + `dispatch::validate_dispatch_launch` + `combine::validate` 三重校验。
- **跨卡端到端数学验证**：无需跨机传输权重，每张卡以全局专家号 `e = dst_rank * L + le` 构造确定性混合正负符号 FP4 权重，运行真实五池 MXFP8×FP4 计算与跨机通信，并在 Host 端毫秒级逐元素校对全部 `T × H` 输出 `Y`（连跑 2 个 epoch 同步验证跨轮 workspace 复用）。
- **硬件时钟对齐与计时**：内置 `pooled_clock_sample` / `pooled_clock_release` 硬件起跑线对齐，按每轮最慢 rank 统计 `slowest_mean_us / p50 / p95` 与全卡均值，并支持 `--cold-l2 1`（256 MiB 刷清 L2）与 `--msprof-dir` 采集。

---

## 1. 在每台机器上构建（相同源码、相同产物路径）

```bash
source /path/to/CANN/set_env.sh
export TILEXR_PREFIX=/path/to/TileXR/install
bash tests/megamoe_pooled/run_full5_distributed.sh build
```

普通版和 profiling 版都使用 Combine V8（R3、F1、S6、WQE32）。五池 Host 在建域前将
`TILEXR_UDMA_SHARED_QP_COUNT` 设为 32，并支持 `--qp-ports auto|six` 两种网络口策略：
- `--qp-ports auto`（默认）：`world < 32` 时 32 条 QP 全走 6-port；`world >= 32`（32P/64P）时
  Pool D 与 Pool C 各自按 **3:1（6-port : 2-port）** 独立切分并按 rank 轮转（默认 `N_D=16, C_send=8` 时
  `d_split=12:4, c_split=6:2`，`six_port_qps=26, two_port_qps=6`），吃满 6+2 全部 8 个物理口；
- `--qp-ports six`：全规模强制全部 32 条共享 QP 走 6-port（`six_port_qps=32, two_port_qps=0`），便于同集群 A/B 对比。
启动时若 TileXR SDK 导出 `TileXRUDMAGetSharedQpPortCounts` 会自动回读校验并打印 `[TILEXR-PORTS]`。

默认产物位于 `.build/pooled_full5/`：
- `full5_distributed.o`（`full5_stage4_npu.asc` + `combine_clock.asc`，零开销纯计时/验证版）
- `full5_distributed_profiled.o`（`full5_profiled_npu.asc` + `combine_clock.asc`，全五池 96 核统一打点版）
- `full5_distributed_host`（原生 C++20 + ACL + TileXR 多卡 Host Runner）

仅在开发机无 NPU 环境做启动器回归：
```bash
bash tests/megamoe_pooled/run_full5_distributed.sh cpu
```

---

## 2. 启动命令模板

### 2.1 单机 8P（EP8）快速验证与基准
```bash
python3 tests/megamoe_pooled/run_full5_distributed.py \
  --nnodes 1 --node-rank 0 --tokens 256 --local-experts 6 --shared 1 \
  --verify 1 --warmup 2 --iterations 10 --clock-align 1
```

### 2.2 4 机 32P（EP32，384 专家 `L=12` 或 192 专家 `L=6`）

将 `<MASTER_IP>` 替换为 0 号机的集群可达 IPv4；在 4 台机器上分别设置 `--node-rank 0 / 1 / 2 / 3` 同时启动（每轮换新测试可用不同 `--domain` 避免端口占用，实际监听端口为 `master-port + domain`）：

```bash
# 32P, E=384 (L=12), BS=1024, TopK=6, F=1 (共享专家), 先做 2 轮全量精度验证再跑 10 轮计时
python3 tests/megamoe_pooled/run_full5_distributed.py \
  --nnodes 4 --node-rank "${NODE_RANK}" \
  --master-addr "<MASTER_IP>" --master-port 29700 --domain 0 \
  --tokens 1024 --local-experts 12 --topk 6 --shared 1 \
  --verify 1 --warmup 3 --iterations 13 --clock-align 1 --cold-l2 1 --timeout 300
```

若要测无共享专家（`F=0`）或小 `BS=32/256`：
```bash
python3 tests/megamoe_pooled/run_full5_distributed.py \
  --nnodes 4 --node-rank "${NODE_RANK}" \
  --master-addr "<MASTER_IP>" --master-port 29700 --domain 1 \
  --tokens 1024 --local-experts 12 --topk 6 --shared 0 \
  --verify 1 --warmup 3 --iterations 13 --clock-align 1 --cold-l2 1 --timeout 300
```

### 2.3 8 机 64P（EP64，384 专家 `L=6`）

在 8 台机器上分别设置 `NODE_RANK=0..7`：

```bash
# 64P, E=384 (L=6), BS=1024, TopK=6, F=1, 冷 L2 硬件对齐基准 + 端到端精度验证
python3 tests/megamoe_pooled/run_full5_distributed.py \
  --nnodes 8 --node-rank "${NODE_RANK}" \
  --master-addr "<MASTER_IP>" --master-port 29700 --domain 2 \
  --tokens 1024 --local-experts 6 --topk 6 --shared 1 \
  --verify 1 --warmup 5 --iterations 25 --clock-align 1 --cold-l2 1 --timeout 300
```

### 2.4 开启全五池 96 核硬件 cycle 打点（32P/64P 性能瓶颈分析，推荐）

只需在原 32P / 64P 命令中追加 **`--profile 1`**（无需改代码或单独编别的目标，`build` 已自动生成 `full5_distributed_profiled.o`）：

```bash
# 32P 性能瓶颈分析（最后一轮自动采集全五池 96 核打点，--profile 0 时保持零开销）
python3 tests/megamoe_pooled/run_full5_distributed.py \
  --nnodes 4 --node-rank "${NODE_RANK}" \
  --master-addr "<MASTER_IP>" --master-port 29700 --domain 4 \
  --tokens 1024 --local-experts 12 --topk 6 --shared 1 \
  --verify 0 --warmup 3 --iterations 13 --clock-align 1 --cold-l2 1 \
  --profile 1 --timeout 300
```

打点产物（默认保存在本轮日志目录 `<log_dir>/profile/`，也可用 `--profile-dir` 指定）：
- **`rank_0.log`**：直接打印全集群均值 + **最慢 rank 与最快 rank 的完整五池时间线与 5 段关键路径拆解**：
  - `Pool D`：`route_ready`、`first_shared_x`、`first_routed_x`、`d_end`、`send_env`、`recv_copy`、`wait_free`（立即判断 Dispatch 首块延迟与是否被 Combine `Free` 反压）；
  - `Pool W`：`first_ready`、`last_ready`、`expand_mean/max`、`wait_wfree`、`util%`（判断权重展开是否卡 GMM）；
  - `Pool G`：32 AIC 的 `first_tile`、`first_g2`、`last_tile`、`busy`（`g1 / g2 / sh`）、`aic_util%`、`act_wait`、`fix_sync`（判断 Cube 利用率及是否被 SwiGLU 阻塞）；
  - `Pool S`：`first_gu`、`last_act`、`active_mean/max`、`util%`、`slices`；
  - `Pool C`：`first_send`、`data_done`、`notify_done`、`first_reduce`、`reduce_done`、`c_end`；
  - **5 段关键路径拆解**：`D->G startup` / `Compute span` / `G->C send` / `C net wait (notify->all RankReady)` / `C reduce+end`。
- **`profile_cluster_summary.json`**（0 号机）：全 32 / 64 张卡的结构化打点指标，便于快速定位慢卡。
- **`chrome_trace_slowest_rank<r>.json` / `chrome_trace_rank0_rank0.json`**：Chrome Trace / Perfetto 格式（直接拖入 `ui.perfetto.dev` 可视化查看全部 96 核泳道甘特图）。

### 2.5 配合 `msprof` 采集纯核函数耗时（跳过 Host 精度校验）
```bash
python3 tests/megamoe_pooled/run_full5_distributed.py \
  --nnodes 8 --node-rank "${NODE_RANK}" \
  --master-addr "<MASTER_IP>" --master-port 29700 --domain 3 \
  --tokens 1024 --local-experts 6 --topk 6 --shared 0 \
  --verify 0 --warmup 5 --iterations 25 --clock-align 1 \
  --msprof-dir "/tmp/full5_ep64_prof/node${NODE_RANK}"
```

### 2.6 先做 `--dry-run` 预检参数与 rank 映射（无需 NPU）
```bash
python3 tests/megamoe_pooled/run_full5_distributed.py --dry-run \
  --nnodes 8 --node-rank 7 --master-addr 192.0.2.10 --tokens 1024 --local-experts 6
```

---

## 3. 常用可调参数一览

| 参数 | 默认值 | 说明 |
|---|---:|---|
| `--nnodes` / `--node-rank` | `1` / `0` | 机器数（`1..32`：`4=32P`, `8=64P`）及本机编号 |
| `--local-ranks` | `8` | 每机卡数（`1..8`，标准 8 卡机保持 `8`） |
| `--device-ids` | 自动 `0..local-ranks-1` | 可选物理 NPU 卡号列表（如 `4,5,6,7`），直接通过 `--device-id` 传给 `aclrtSetDevice` |
| `--tokens` / `--tmax` | `256` / `0` | 每卡输入 token 数（`BS`）；`--tmax 0` 自动取 `max(tokens, 64)` |
| `--local-experts` | `6` | 每卡路由专家数 `L`（总专家 `E = world × L`；32P/384E 用 `12`，64P/384E 用 `6`） |
| `--topk` / `--shared` | `6` / `1` | `P`（`1..32`）与共享专家数 `F`（`0/1/2`） |
| `--block-slots` | `0` | 环槽数 `B`；`0` 自动按负载均衡足量分配，显式传如 `16` 可压测环形复用反压 |
| `--ng/--nw/--nd/--ns/--nc` | `32/16/16/16/16` | 五池核分配（需满足 `nw+nd+ns+nc <= 64` 且 `nd + c_send + 2 <= 32`） |
| `--route` | `balanced` | `balanced`（全集群均匀路由）或 `empty-last`（末 rank `T=0` 空输入校验） |
| `--intra-node` | `mte` | 机内通道后端：`mte`（默认 UBMEM/HCCS）或 `urma`（FullMesh） |
| `--batch-metadata` | `auto` | Dispatch 批量元数据开关：`auto` 根据 `peerMems` 自动开启或降级 |
| `--verify` | `1` | `1` 在计时前执行 2 个 epoch 的全元素 `X->Y` 精度+复用验证；`0` 跳过 |
| `--cold-l2` | `0` | `1` 在每轮计时前刷清 256 MiB HBM 缓冲以模拟冷 L2 |
| `--profile` / `--profile-dir` | `0` / `<log_dir>/profile` | `1` 开启全五池 96 核统一 cycle 打点并输出关键路径报告 + JSON + Perfetto 甘特图 |
| `--fp32` / `--rms` | 关闭 | 开启 FP32 输出 / Combine 融合 RMSNorm |
| `--force-urma` | 关闭 | 强制机内 peer 也走跨机 32-QP URMA 路径（便于单机自验多机 32-QP Fast-WQE + Combine URMA） |

---

## 4. Ascend A5 实机多卡实测记录（`a5-31221` NPUs 4–7 / CANN `9.3.0.P257` / TileXR 32-QP）

| 场景 | 通信路径 | 2-Epoch 全量精度校验 | 硬件对齐最慢 rank mean / p50 |
|---|---|---|---:|
| `EP4` `BS=256 L=6 F=1 RMS=1` (`96c`) | 机内 MTE (`flags=0x10`) | PASS（`5,242,880` elems，`max_rel=0.00814`） | `539.52 us` / `541.67 us` |
| `EP4` `BS=1024 L=12 F=0 Cold-L2` (`96c`) | 机内 MTE (`flags=0x10`) | PASS（`20,971,520` elems，`max_rel=0.00389`） | `1679.52 us` / `1683.63 us` |
| `EP4` `BS=64 L=6 F=2 empty-last FP32` (`96c`) | 机内 MTE (`flags=0x10`) | PASS（`983,040` elems，`max_rel=0.000000`） | PASS（含 `rank 3 T=0`） |
| `EP4` `BS=256 L=6 F=1` (`--force-urma`, `96c`) | **跨机同源 32-QP URMA**（`flags=0x1c`：Dispatch Fast-WQE + UrmaPeerMemMeta + Combine URMA） | PASS（`5,242,880` elems，`max_rel=0.00389`） | `504.74 us` / `508.08 us` |

---

## 5. 结果判读

- 每台机器上启动器会在 `<build-dir>/logs/full5-node<N>-<timestamp>/` 保存 `launch.json`、`rank_<r>.log` 和 `result.json`。
- **所有节点**均需输出 `"status": "PASS"`（且每张卡日志中出现唯一 `POOLED_FULL5_PASS rank=<r> world=<W> iterations=<N>`）才算本次多机运行通过。
- `rank_0.log` 与 0 号机输出 JSON 的 `summary` 字段包含关键汇总行：
  - `FULL5_CONFIG ...`：拓扑、shape、核配比、workspace/对称内存占用（MiB）与开启的 flags；
  - `FULL5_VERIFY epoch=1/2 status=PASS total_checked_elems=... global_max_rel=...`：全集群端到端精度校验汇总；
  - `FULL5_BENCH_SUMMARY ... slowest_mean_us=... slowest_p50_us=... slowest_p95_us=... all_ranks_mean_us=...`：以每轮最慢 rank 为口径的多卡端到端真实耗时。
