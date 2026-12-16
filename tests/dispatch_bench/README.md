# PR3 Dispatch 首波测试方案（待确认）

**首波以 Routed GMM1 的 Block 0 和 Block 1 为目标。** 每块 18 个 N-block，保留两个块各自的完成时间。最终要判断在 Shared GMM1 结束时，哪些 rank 还缺哪一行，延迟来自构造、提交、链路、轮询还是搬运。

[148 行默认矩阵](cases.csv) · [用例定义](matrix.py) · [路由和分包](plan.py) · [设备代码](../../deep_gemm/include/deep_gemm/ep64_dispatch/dispatch_probe.hpp) · [执行器](runner.py) · [逐包分析](analyze.py)

## 先确认三个取舍

1. **先选 WQE 构造，再选发送核数。** 在相同布局上比较每批固定成本和每条增量。换 SGL 后按有效行数归一化，同时看最慢发送核首批可提交时间。默认标量和 SIMT 只是候选，建议先跑 A、AS，再带入 B。
2. **双机复现每源 56 条逻辑边。** 每个远端物理 peer 承接 7 个独立分区。可以初筛构造、QP、SO 和 SGL，但交换网络竞争、跨机尾包以 64 卡结果为准。
3. **I 组运行完整 PR3，其余为隔离实验。** 微基准用预计算的 balanced 任务表，把路由寻址与 WQE 生成分开。E/F 开启 Shared 时执行原 AIC 的 Shared GMM1 和 FIX，输入权重为合成数据。微基准不执行 Routed GMM1、SwiGLU、Combine，不据此宣称融合算子提速。下一轮融合验证再看实际 AIC 开始计算和端到端时间。

## 1. 固定条件和判据

基线为 [DeepGEMM-Ascend 3d61c92](https://github.com/LingquLab/DeepGEMM-Ascend/tree/3d61c92ce0d9011414dd328b827551fb6f911b56)，参考 [TileXR PR268 365cb557](https://github.com/LingquLab/TileXR/blob/365cb557d05ffa9d94e5d04b41596d08a3df0385/src/moonep/dispatch/urma/kernels/tilexr_moonep_dispatch_kernel.cpp#L858-L920)。目标为 A5 / dav-3510。H5120，I2304，E384，TopK6，Shared1，X 为 5120 B，SF 为 160 B，随包信息为 4 B 权重位串和 4 B Combine 行坐标。

| BS | 目的端首波 | 每个有效跨机 peer 的首波输入 | 基线每源首波 WQE |
|---:|---|---|---:|
| 32 | expert 0 和 1 | 偶数源各 1 行，奇数源 0 行 | 336 / 0 |
| 64 | expert 0 和 1 | 各 1 行 | 336 |
| 128 | expert 0 和 1 | 各 2 行 | 448 |
| 256 | expert 0 和 1 | 各 4 行 | 672 |
| 512 | expert 0 的两个 M-block | 同一包 8 行，前后各 4 行 | 560 |

以上为 EP64 balanced。BS32 每源只有 192 条路由，偶数源覆盖目的地的本地 expert 0、1、2，奇数源覆盖 3、4、5。跨机 payload 只计 56 个 peer，机内及 self 由接收侧直接读。I 组按真实 EP16 路由，64 token 时每个目的 expert 收 16 行。

- 正确性优先。检查提交后的模拟描述符、打包区、接收搬运区、远端 inbox、Metadata 计数、队列返回码及完整算子输出。失败、门铃兜底、缺 rank、缺轮次都不能算成有效性能结果。
- 默认预热 10 次，正式采样 50 次，独立诊断 3 次。I 组两套输入交替，分别与 mode 0 的输出逐元素比对。分析时先取每轮最慢 rank，再取 P50、P95、最大值。多次复核时可用 200 轮、20 次诊断。3 次诊断仅用于定位，不能据此估计 P99。
- 首波报告分别列出 Block 0 和 Block 1 的最后搬运完成包。E/F 对照 Shared 完成和 Metadata 完成，按最晚时间判断窗口覆盖。BS32 仅 18 个 AIC 有 Shared 任务，不能把其他核等待算作被计算掩盖。
- 干扰从相邻档的差值判断，先重复零流量基线估计波动。建议将连续两档超出基线波动且 P50、P95 同方向变化的位置作为候选拐点，邻近档再复测。没有预设最优 QP、发送核或时延。

## 2. 用例清单

| 资源 | 组 | 数量 | 变量与对照 |
|---|---|---:|---|
| 单卡 | A | 24 | 四种构造 × 1、6、12、24、48、64 条 WQE，单核两个虚拟 peer |
| 单卡 | AS | 16 | S1～S4 × 1、2、4、8 行，包括不足整组的尾包 |
| 单卡 | B | 18 | 两个构造候选 × BS64、256、512 × 8、16、32 发送核 |
| 单卡 | C | 9 | BS32、128、512 × C0 普通发布、C1 前两个 expert 先发、C2 优先且合并本地描述符 |
| 单卡 | D | 9 | BS32、128、512 × 8、16、32 接收核，预填 Inbox |
| 单卡 | E | 12 | BS32、64，各 6 组 Shared 干扰 |
| 单机 8 卡 | F | 12 | BS32、64，各 6 组机内访问与发送构造干扰 |
| 双机 16 卡 | G | 6 | 6 口 QP / 2 口 QP / 核数依次为 24/8/32、16/8/24、16/8/16、12/4/16、8/8/16、8/4/8 |
| 双机 16 卡 | GS | 6 | BS32、256 × S0 和两个 SGL 候选 |
| 双机 16 卡 | H | 6 | BS64、256 × 每包 SO、每逻辑 peer 合并 SO、分段 Sentinel |
| 双机 16 卡 | I | 4 | 原 retire、SIMT 预检、上一轮完整 Combine、Combine 加 rank 1 交替延迟 2 ms |
| EP64 | J | 6 | BS32、64、512 × 原前两个非空包、按 Block 0+1 消费 |
| EP64 | K | 4 | BS64，先发后收、按块交替、16 发 16 收、16 发后加入第二块接收 |
| EP64 | L | 5 | BS32 奇数源并发 0、28、56、112、168 行，偶数源保持首波 |
| EP64 | M | 3 | BS32，立即 DB、等待本地首波 Metadata 发布、等待本地首波远端包可见 |
| EP64 | N | 8 | BS32、256 × 无后台、后台构造、后台写 SQ、后台立即提交 |

共 88 + 12 + 22 + 26 = **148**。E0～E5 依次为 Shared 单独、加 Metadata、加构造、加搬运、加 Metadata 与构造、四者并发。F0～F5 依次为 Metadata、机内 MTE、两者并发、Metadata 加构造、三者并发、再加 Shared。F 直接读同机 7 个 peer，跨机 SQ 使用模拟区。

### 构造和传输布局

| 编号 | 设备行为 |
|---|---|
| A0 | 用 TileXR 的 Clear、FillSqe、FillSge 标量逐条构造 |
| A1 | 两槽 peer 模板缓存，命中时复制 48 B 头并修补动态字段 |
| A2 | 256 线程，每 32 lane 一条 WQE，先独立 Pack 再批量填写 UB |
| A3 | 256 线程，每 16 lane 一条 WQE，同一 VF 完成 SF/Metadata Pack 和描述符 |
| S0 | 每行一个 X WRITE，加一条 SF WRITE，单行直接引用 SF，多行先打包 |
| S1 | 一条 WRITE 引用 X、原始 SF 两个 SGE |
| S2 | X 和 168 B 的 SF + Metadata，两个 SGE |
| S3 | 最多两个 X 加一个小数据区，三个 SGE |
| S4 | 最多三个 X 加一个小数据区，四个 SGE |

沿用 PR3 的 `world + 32` 条共享 QP，前 `world` 条预留。双机和 EP64 都显式启用 6+2 端口模式，后 32 条按六口 24 条、两口 8 条分配。发送、回收和日志使用物理编号 `world + slot`，双机为 16～47，EP64 为 64～95。切换到本分支后需重建 Host 扩展。

SQE 48 B，SGE 16 B。一个 SGE 占一个 64 B BB，2～4 个 SGE 占两个 BB。头在 UB 内构造，MTE3 处理跨环发布，完成后再敲门铃。一个批次由一个发送核独占一个 QP，末条申请完成，最终按 SQ frontier 回收。单卡模拟 EID、token 和 SQ，不提交真实队列。A 组测纯构造，A3 在该组没有额外 SF 工作。

GS 在 BS32 对 S3/S4 把同一目的 peer 的 expert 0 和 1 合为一条数据 WQE 和一条 Ready。偶数源预计从 336 WQE / 336 BB 降至 112 WQE / 168 BB。这个对照同时改变分包与 Ready 数，结合 AS 和 H 才能拆解原因。S0、S1 的路由元数据由预排任务表提供，S2～S4 额外验证随包字节。SGL 跨大小比较时应统计构造加打包、SQ 字节、每有效行总成本。

### 重点实验的解释边界

- C/E/F/N 的 Metadata 采用隔离版 SIMT 统计与发布，输入用真实 balanced 路由表。发送侧有独立预排任务，避免等待 Metadata 造成混淆。单卡用本地映射，单机把 64 个逻辑目标折叠到 8 卡。该实验不包括原内核完整的目的端 count 汇总和全局调度。
- H 的 Sentinel 只用于合成数据，每个 32 B 段末字非零，预先清零并在发送后校验内容。合法 FP8/SF 可能与标记碰撞，正式协议需另外证明可见性及跨轮复用安全。每包 SO 为默认对照。
- I 由 DG_DISPATCH_RETIRE_MODE 选择，0 为原路径，1 在 AIV0 首个 warp 并行探测并借用 prefix 高位，未命中回退，2 仅在 full 连续调用且上一轮 epoch、inbox 偏移、每源字节与包数一致时复用。现阶段不把 I2 当作已验证的默认路径。I3 测主机延迟引入的错位，不能代替乱序、shape 切换和故障压力验证。
- J 的 prefix 可能包含首波之外的包。分析首波时只统计消费者所需的数据。K 的交替以块为粒度，K3 的后半段用 32 核接收 Block 1。L 的流量为每个奇数源的额外行数，用 --rotation 改变半覆盖的目的地。默认 M 使用 112 行，可按 L 组结果覆盖。
- N 的 build 和 publish 在首波远端可见后补交后台数据，保证 SQ 被正常回收。比较首波和 Metadata 时间，不能只比较包含补交和 CQ 的总时间。M/N 的等待上限约 1 ms，触发后提交并判本轮无效。发送进展不依赖远端等待中的后台包。

## 3. 构建与执行

在仓库根目录操作。Python 3.10+，本地矩阵和分析只依赖标准库。实际运行需匹配的 CANN、torch、torch_npu、DeepGEMM Host 扩展和 TileXR 头文件，多卡还需同版本 libtile-comm.so。先在目标容器编译一次扩展，保持全部节点的源码、编译参数、头文件绝对路径和 wheel 一致。下列命令是确认后的执行步骤。

```bash
git submodule update --init --recursive
python tests/dispatch_bench/test_host.py -v
python tests/dispatch_bench/runner.py --world 64 --groups J,K,L,M,N
bash tests/dispatch_bench/compile.sh "$TILEXR/include" /tmp/pr3-probe-objects
python setup.py build_ext --inplace
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export DG_JIT_CACHE_DIR=/tmp/dg-pr3-3d61c92-tilexr365cb557
```

离线脚本只实例化四个构造器和三种 retire，需先加载 CANN 环境。独立 .o 用于编译检查。实际运行走 DeepJIT，JIT 缓存按版本、工具链、目标、源码与参数隔离。修改头文件时应换缓存目录。运行器在每节点 local rank 0 预热本组构造器，随后各进程加载，同一个进程保留一个通信域和一组预注册 QP。I 使用完整算子单独实例化。矩阵按具体算法改变编译键，其他用例通过运行参数变化。不要将不同 rank 的日志写入同名旧文件。

单卡命令示例。省略 --run 时只打印配置。

```bash
B=tests/dispatch_bench
python "$B/runner.py" --run --include "$TILEXR/include" --groups A,AS --output results/local-a
python "$B/runner.py" --run --include "$TILEXR/include" --groups B,C,D,E --builders 0 2 --output results/local-b
python "$B/analyze.py" results/local-a
```

多机每节点运行以下命令，使用相同 MASTER_ADDR、MASTER_PORT、独立通信域编号和按节点递增的 NODE_RANK。NNODES 为 1、2、8，分别对应组 F、G/GS/H/I、J/K/L/M/N。建议先用 --ids G-0 或 --ids J-consumer-64 和 --warmups 1 --samples 2 --traces 1 做冒烟。没有配置组时执行当前规模的全部用例。

```bash
torchrun --nnodes "$NNODES" --node-rank "$NODE_RANK" --nproc-per-node 8 \
  --master-addr "$MASTER_ADDR" --master-port "$MASTER_PORT" \
  tests/dispatch_bench/runner.py --run --include "$TILEXR/include" \
  --install "$TILEXR_INSTALL" --output "$RESULTS" --domain 40 --lead-us 10000
python tests/dispatch_bench/analyze.py "$RESULTS"
```

分析目录内需有全部 rank 的 JSONL。可通过 --builders 0 2、--layouts 2 3、--background 112、--qps 24 8 指定上轮筛选结果。默认值仅用于展开矩阵。时钟对齐超时可提高 --lead-us，沿用同一批次一致的参数。I 组使用本地 NPU Event 统计 full 耗时，单独确认结果。测量程序在不同规模间分别启动，一次启动复用本规模的通信域。

## 4. 数据与归因

| 输出 | 用法 |
|---|---|
| rankNNNN.jsonl | 每轮局部时间、时钟偏移与误差、用例配置、验证标记。原始诊断中 metadata_vf 的第 3 和第 4 列分别是 VF 内统计完成、优先发布完成的相对 cycle，不能直接与系统 cycle 相减 |
| summary.csv | 每轮取最慢 rank 后的 P50、P95、最大耗时。微基准从设备工作开始到本地收尾，I 组是完整算子 Event |
| stages.csv | 每个 rank 的 Shared、Metadata、暴露时间和 CQ 回收前时间 |
| batches.csv | 每核、每 QP 的初始化、Pack、构造、发布、门控等待、提交。A3 的 Pack 计入构造。模拟 SQ 的 commit 不含实际 DB |
| packets.csv | 用 case、轮次、源、目的、虚拟 peer、expert 关联发送和接收，区分同机 MTE 与跨机 URMA |
| tails.csv | 每个目的 rank 和 Block 的最后搬运完成包，可按 src、dst、QP、发送核、接收核统计频率 |

在同一轮内用系统计数器加各 rank 校准偏移。若误差上界之和为 ε，发送提交观察点为 D，上一次未到为 L，首次看到 Ready 为 H，则报告的观察区间为 [L−D−ε, H−D+ε]。首次即命中时下界留空。同一批包共享 D，D 在 Doorbell 指令之后采样。该区间包含排队、接收线程调度及探测开销。MTE 只有搬运时间。最后搬运完成者也可能是接收排队最长者，不能据此断言网络最慢。BS512 在第 4 行和第 8 行分别记完成点。预排路由下的首波完成取搬运结束，未包含生产算子的 kDispatched 发布。

## 5. 本地核验与待验范围

已在 Windows + WSL、CANN 9.2.3、dav-3510、TileXR 365cb557 头文件上离线编译链接四种 WQE 构造器和三种 retire 完整内核。CPU 测试覆盖默认矩阵、balanced 路由对照、收发配对、BB 和队列归属、首波包数及跨时钟时间戳。尚未运行 NPU、Host 扩展加载、真实队列回绕或链路性能测试。正式采样前先验证小规模收发、跨环、CQ 和多轮输出，再扩大规模。
