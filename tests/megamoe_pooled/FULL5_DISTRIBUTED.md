# MegaMoE v2 全五池（D+W+G+S+C）多机分布式验证与基准说明（EP8 / EP16 / EP32 / EP64）

本套脚本用于直接在 Ascend A5 多卡/多机集群（支持 1–32 台机器、每机 8 卡，涵盖 **8P / 16P / 24P / 32P / 64P / ... / 256P**）上构建、端到端验证和压测**完整五池单核融合算子**（`① Dispatch + ② Weights + ③ GMM + ④ SwiGLU + ⑤ Combine`，96 核零空闲，零 Mock）。

- **零外部框架依赖**：仅依赖 CANN 9.3.0 + TileXR 核心 SDK（`include/tilexr/` 与 `lib64/libtile-comm.so`）+ Python 3 标准库，无需 Torch、MPI 或 HCCL。
- **队列归属**  每卡建立一个含 32 条 CLOS QP 的 TileXR 共享域。独立 D/C 使用互不相交的物理 SQ/CQ。Split32 在 D 完成排空和同步后把同一组核和部分队列交给 C，同一阶段内仍保证独占写入。
- **跨卡端到端数学验证**：无需跨机传输权重，每张卡以全局专家号 `e = dst_rank * L + le` 构造确定性混合正负符号 FP4 权重，运行真实五池 MXFP8×FP4 计算与跨机通信，并在 Host 端毫秒级逐元素校对全部 `T × H` 输出 `Y`（连跑 2 个 epoch 同步验证跨轮 workspace 复用）。
- **硬件时钟对齐与计时**：内置 `pooled_clock_sample` / `pooled_clock_release` 硬件起跑线对齐，按每轮最慢 rank 统计 `slowest_mean_us / p50 / p95` 与全卡均值，并支持 `--cold-l2 1`（256 MiB 刷清 L2）与 `--msprof-dir` 采集。

---

## 1. 在每台机器上构建（相同源码、相同产物路径）

```bash
source /path/to/CANN/set_env.sh
export TILEXR_PREFIX=/path/to/TileXR/install
bash tests/megamoe_pooled/run_full5_distributed.sh build
```

普通版和 profiling 版都使用 Combine V8。五池 Host 将 `TILEXR_UDMA_SHARED_QP_COUNT` 设为 32。
`--qp-ports` 独立于 D/C 的核分配方式。

| 模式 | 共享域 | D 使用的 CLOS QP | C 发送使用的 CLOS QP |
|---|---|---|---|
| `mixed`，Split32 | 24 条六端口，8 条两端口 | 16 + 8 | 12 + 4，复用已排空的 D 队列 |
| `mixed`，独立 16D + 16C | 26 条六端口，6 条两端口 | 12 + 4 | 6 + 2 |
| `six` | 32 条六端口 | 全部六端口 | 全部六端口 |

`auto` 在 Split32 或多机时选择 `mixed`，单机独立 D/C 默认选择 `six`。
Split32 需要每机 8 卡、1–8 台机器、每卡最多 16 个路由专家及可用的 TileXR FullMesh。
32 表示复用的 AIV 数量。D 用 16 TX + 16 RX，C 用 16 Send + 16 Reduce。
机内 FullMesh 的 7 条 QP 单独计数。采用默认 mesh 时，8P 只验证机内收发和核复用，
16P 起才能比较 `mixed` 与 `six` 的跨机表现。每个 8 卡远端节点在 D 上分配 6 个主队列目标和 2 个次队列目标。
这描述了目标分配，实际字节占比还取决于路由分布。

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

### 2.1 单机 8P 和双机 16P 的 BS1024 对照

先在每台机器用相同提交构建 M128/N512 和 M256/N256。脚本末尾追加 `--dry-run` 可检查参数。

```bash
t=tests/megamoe_pooled
POOLED_BLOCK_M=128 POOLED_BLOCK_N=512 bash "$t/run_full5_distributed.sh" build .build/m128
POOLED_BLOCK_M=256 POOLED_BLOCK_N=256 bash "$t/run_full5_distributed.sh" build .build/m256

# 单机
bash "$t/run_pooled_1024.sh" .build/m128 .build/m256

# 双机分别设置 NODE_RANK=0 和 NODE_RANK=1，MASTER_ADDR 为第一台机器的 IPv4
NNODES=2 NODE_RANK="$NODE_RANK" MASTER_ADDR="$MASTER_ADDR" \
    bash "$t/run_pooled_1024.sh" .build/m128 .build/m256
```

每卡固定 1024 tokens、TopK 6、6 个本地路由专家和 1 个共享专家。8P 共 48 个路由专家，
16P 共 96 个。每组执行两轮全量输出校验、一轮预热和十一轮冷 L2 计时。
多机比较需要所有节点通过，并记录 rank 0 的端口回读和每轮最慢 rank 的耗时。
第三个目录可传入 dev M128 构建，追加独立 D/C 的同配置对照。

#### 统一 WSG 的任务环和完成页

`--wsg-unified 1` 借用最后一个 S AIV。调度核每轮用 32 个 SIMT 线程回收 G、W、S
的累计完成序号，按序号展开本轮新增的任务，按 block 和阶段归并完成掩码。
每个 G1 tile 完成即可进入对应域的 S 队列。标量负责 block 准入、FIFO 和两域的区间预留。
SIMT 按各核的在途深度计算分配顺序，生成 G、S、W 任务字，直接写各核独占的 GM 槽。
首轮、部分空闲和尾部排空使用相同的分配器。

在 32 个 G 核、S 可提前发布至少四个共享块、每域首轮能填满 16 个 AIC 时，
Wave-0 让各 AIC 按域内逻辑编号直接读取共享输入，执行序号 1 的共享 GMM1。
统一调度核按同一顺序登记首轮，AIC 从序号 2 开始取环，完成信号仍按序号 1 起算。
设置 `gmm-opt` 的 bit 9 或 bit 10 关闭此自启路径。其余任务的准入、排空规则不变。

| GM 区域 | 每个工作核预留 | 每核有效内容 | 64 个索引的总空间 |
|---|---:|---|---:|
| 任务环 | 128 B | 8 个 8 B 任务字，字内含队列代次 | 8 KiB |
| 完成页 | 32 B | 一个 4 B 累计完成序号 | 2 KiB |

两段分别位于 `g_private` 第 104 和第 72 行，每行 128 B。索引 0～31 属于 G，32～47
属于 W，48～63 属于 S。32G、16W、15S 时最后一个索引空置。G 的在途上限为 M128
每核 5 项、M256 每核 3 项，S 每核 2 项，W 每核 1 项。任务区与完成区分开布局。
另有最多 128 个 8 B 输入就绪字，按 block 槽索引，位于第 88 行起。
最终完成 X 的生产者提交对应的输入字，保留其他消费者使用的 PlanReady 和 XReady。

默认 SIMT 只探测有在途任务的核。`--wsg-mte2 1` 先将当前 2 KiB 完成页搬到 UB，
等待 MTE2 完成后用同一套 SIMT 逻辑处理。两种读取均只处理超过 seen 且不超过 tail 的连续前缀。
每核单独发布序号，允许同页内看到不同时间的进度。工作区沿用原大小，每次启动前需清零本地信号。
五池入口让调度核和 Dispatch 在各自 AIV 上复用同一个静态 UB 窗口。

统一 W 的 64 位任务字用两个 14 位下标表示域内连续的 N×K32 区间，左闭右开。
W 按所在物理域切分，所有参与核均提交完成序号后才发布该专家对应层的就绪信号。
N256 每次最多处理 10 个 K32，N512 每次最多 5 个。两者双缓冲均占 240 KiB UB。
N256 的 SwiGLU 每个 tile 处理 64 行，奇数尾行单独计算。

单卡对照可用 M128 的 `--w-pace-cyc 512 --w-pace-flags 1` 或 M256 的
`--w-pace-cyc 171 --w-pace-flags 1`，分别对应每个 W 核约 16 或 24 GB/s 的目标读带宽。
若已有其他标志位，请把 bit 0 合并到原位掩码。此位使 W1 专家 0 免于限速。
五池的默认限速周期仍为 0，跨机时需单独测量。

调试见 [Stage 2 单卡三池对照测试](README.md#43-单卡调试统一调度核bs1024)。

#### 单镜像任务队列

在 `run_full5_distributed.py` 上加 `--task-mirror 1` 启用，默认关闭。该开关设置
`w_pace_flags` 的 bit 14（16384），仅用于非统一的 SPSC-1W，可叠加 `--gmm2-fifo 1`。
bit 12 的 SIMT scatter 与 MTE3 发布互斥。完成序号沿用原来的独立 128 B 行和读取策略。

调度 AIV 在 UB 中维护一份 `uint64_t tasks[64][8]`。按核依次排列 G 的 32 行、W 和 S 各 16 行。
每核 8 个任务槽连续占 64 B。SPSC-1W 只使用 G 行。GM 地址取 `g_private` 第 104 行
起向上对齐到 512 B 的首地址，完整 4 KiB 落在原任务区内。队列更新不需要从 GM 读回。
调度核使用 4,096 B 镜像和最多 576 B 的状态缓冲。五池入口让互斥的 Dispatch 和调度角色
复用同一个静态 UB 窗口，每个 AIV 使用本核的存储。
普通轮次有任务字变化时统一提交一次 4 KiB MTE3 写回，空轮跳过。启动批次和停机哨兵也走同一
发布路径。下一轮可以先探测状态，重新修改镜像前等上次搬运完成。退出前也会排空搬运。

该实验依赖目标平台对 512 B 对齐整块写的可见性保证。消费者仍按任务字高 8 位的代次
判断是否可读，每条 64 bit 任务字必须完整可见。各核独立推进，无需 4 KiB 同时可见。
部署到其他平台前需核对可见性条件。

下面的同机对照使用每卡 BS1024 的 SPSC-1W，保持分块和其他参数相同。

```bash
for mirror in 0 1; do
  python3 tests/megamoe_pooled/run_full5_distributed.py \
    --build-dir "$build" --tokens 1024 --split32 1 --qp-ports mixed \
    --combine-intra mesh --combine-ready-ring 1 --wsg-unified 0 \
    --task-mirror "$mirror" --verify 1 --warmup 2 --iterations 12 --cold-l2 1
done
```

#### GMM2 固定水线 FIFO 对照

统一 WSG 始终执行 FIFO。非统一 SPSC-1W 通过 `--gmm2-fifo 1` 设置
`w_pace_flags` 的 bit 13（8192）启用，可在同一份二进制上比较。M128 和 M256 均保留 3 个路由 block。

- 调度器观察到整个 block 的 SwiGLU 和对应的 W2 都已完成时才入队。SPSC-1W
  检查所有切片的代次，开启 bit 5 时检查整块计数。WSG 检查整块切片完成掩码。
  同一轮发现的多个 block 按本地专家号、槽号升序入队。
- 3 个 Ready 时保留全部，4 个时放行队首 1 个，6 个时放行最早 3 个。
  GMM1 暂时缺任务时仍保留水线。两个域按 FIFO 顺序下发路由 GMM2 的 tile，
  各 AIC 可以并行执行，完成顺序可能不同。
- 收到 DEnd 且最后一个 GMM1 tile 已下发后，水线降为 0，此后新就绪的 block
  也直接放行。共享专家 GMM2 仍走原有尾部逻辑，不计入这 3 个。
- 使用默认的完整激活存储和自动 block 槽数。固定顺序的 WPool Ring 在首次复用
  W2 槽位之前先发完其余 W1，防止保留的 GMM2 阻塞后续 GMM1。动态独立调度
  W1、W2 的路径维持原顺序。

以下命令在每台机器各运行一次。两机使用相同的 `MASTER_ADDR` 和不同的 `NODE_RANK`。
将构建目录换成 `.build/m256` 可测 M256。

```bash
for fifo in 0 1; do
    python3 tests/megamoe_pooled/run_full5_distributed.py --build-dir .build/m128 \
        --nnodes 2 --node-rank "$NODE_RANK" --master-addr "$MASTER_ADDR" --master-port "$((39400 + fifo))" \
        --tokens 1024 --split32 1 --qp-ports mixed --combine-intra mesh --combine-ready-ring 1 \
        --verify 1 --iterations 34 --warmup 1 --cold-l2 1 --gmm2-fifo "$fifo"
done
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
| `--ng/--nw/--nd/--ns/--nc` | `32/16/16/16/16` | 独立核池需满足 `nw+nd+ns+nc <= 64` 且 `nd + c_send + 2 <= 32` |
| `--split32` | `0` | 设为 `1` 自动选用 `nd=32, nc=0`，要求 `nw+ns <= 32`，有共享专家时需用 `--shared-emit swiglu` |
| `--qp-ports` | `auto` | 可指定 `mixed` 或 `six`，适用于独立 D/C 和 Split32 |
| `--route` | `balanced` | `balanced`（全集群均匀路由）或 `empty-last`（末 rank `T=0` 空输入校验） |
| `--intra-node` | `auto` | 可选 `mte` 或 `urma`，Split32 的 D 必须使用 FullMesh |
| `--combine-intra` | 根据核分配选择 | 独立 C 默认 `mte`，Split32 默认 `mesh`，也可指定 `clos` |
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
