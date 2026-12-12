# MegaMoE 分步测试、时钟对齐与性能数据

这组脚本用于运行完整 fused MegaMoE、单独观察 DeepEP dispatch/combine，以及分析每轮各 rank 的耗时分布。默认执行完整融合路径，时钟对齐默认关闭。

本页记录已测的 **32p、BS32/rank** 数据：full 内部 combine 包络与独立 combine 各有960个正式样本。两组使用不同输入内容、就绪条件、计时边界和缓存策略，不能据此计算融合加速比。早期64p初始化失败后，本次已完成URMA v0的64p六口/6+2口对比，见[64p报告](urma-ports-64p.md)。

## 环境与启动条件

以下命令在已载入 CANN 环境的 **Linux 测试主机**上执行。先按[仓库安装说明](../../README.md#quick-start)编译安装当前版本的 DeepGEMM，保留匹配的源码、kernel 头文件与 `_C` 扩展。

- 已验证的栈为 Ascend 950/A5、CANN 9.3.0、驱动25.1.rc5、Python3.12、torch2.12.0、torch_npu2.12.0.post2。
- `dispatch/combine/dispatch-combine/baseline` 需要提供 `EPBuffer` 的 [DeepEP-Ascend](https://github.com/deepseek-ai/DeepEP-Ascend)。本次依赖固定 `4dfccac4fc345519427e1019557301c9e59e9c76`；只有包名为 `deep_ep` 不代表接口兼容。`baseline` 还需要兼容的 TileLang。
- 多机入口由 `--hosts` 的第一台机器执行；每台默认使用八张卡。主节点需可非交互 SSH 登录其余节点，并可通过 SCP 收集文件；各节点须有兼容的环境，以及相同绝对路径的可写运行缓存。脚本分发主节点已提交的源码快照和扩展，远端无需另行切换 Git 分支。
- 开始前确认所有参与卡空闲并取得约定的资源锁；单次空闲查询不代表持续独占。设置有界超时，失败后只清理本轮进程。
- 下列示例针对普通宿主机入口。自动检测到 `/opt/deepgemm-ep64` 固定部署时会复用其 wrapper；旧的受限 wrapper 不接受新增分步参数。容器模式尚未建立本页性能结论。

## 多机脚本使用方法

在四台主机各使用八卡，即32p。将主机、仓库、环境文件和结果目录占位符替换为实际值；环境文件在各节点分别 source。

```bash
repo='/absolute/path/to/DeepGEMM-Ascend'
env_file='/absolute/path/to/env.sh'
results='/absolute/path/to/results'
hosts=('<node0-ip>' '<node1-ip>' '<node2-ip>' '<node3-ip>')
common=(--hosts "${hosts[@]}" --num-processes 8 --repo "$repo"
        --env-file "$env_file" --python python3 --bs 32 --LL 1)
entry="$repo/scripts/pull_and_run_megamoe_ep64.sh"
mkdir -p "$results"
cd "$results"

# 完整融合链路，关闭时钟对齐，采集原有 PMU 耗时。
bash "$entry" "${common[@]}" --op-mode full --timer 0 --clock-align 0

# full：每轮开始前对齐，额外记录内部 combine 的30轮原生时间包络。
bash "$entry" "${common[@]}" \
  --op-mode full --timer 1 --measure-timer --measure-combine \
  --clock-align 1 --align-mode at-first

# 仅去掉 dispatch，保留 full 融合计算和 combine；输入由计时外一次真实 full 准备。
bash "$entry" "${common[@]}" \
  --op-mode no-dispatch --combine-policy mte --timer 1 --measure-timer --measure-combine \
  --clock-align 1 --align-mode at-first

# 仅 dispatch；输入准备不计入该 API 区间。
bash "$entry" "${common[@]}" \
  --op-mode dispatch --clock-align 1 --align-mode dispatch

# 仅 combine；在采样外先准备 dispatch handle 与 BF16 模拟专家输出。
bash "$entry" "${common[@]}" \
  --op-mode combine --clock-align 1 --align-mode combine

# dispatch -> combine；两个通信 API 分别对齐，不执行专家 GEMM/SwiGLU。
bash "$entry" "${common[@]}" \
  --op-mode dispatch-combine --clock-align 1 --align-mode dispatch-combine

# 原非融合链路，每轮首个被测step前对齐。
bash "$entry" "${common[@]}" \
  --op-mode baseline --clock-align 1 --align-mode at-first
```

`pull_and_run_megamoe_ep64.sh` 会先执行 `git pull --ff-only`，再进入 launcher。需要固定提交复现时，先检出指定版本，将 `entry` 改为 `scripts/launch_megamoe_ep64.sh`，它使用同一 runner 而不主动拉取。运行前后记录 HEAD；多机打包只包括已提交文件。

`--bs` 与 `--num-tokens` 等价。不传时，默认每 rank 依次运行32/64/128/256/512/1024六档。EP规模由 `主机数 × --num-processes` 决定，脚本名中的 ep64 不会强制使用64卡。`--port` 指定空闲的 rendezvous 端口，`--timeout` 控制每节点 worker 的秒级超时。

### 本次32p数据的逐节点启动方式

本次数据由编排器在四台主机并发启动下面的 worker 入口，模型和采样逻辑与集群脚本透传到的入口相同。每台的 `RANK` 分别为0～3；**这里 `WORLD_SIZE=4` 表示节点数**，脚本在每节点生成八个进程，形成32个全局 rank。

```bash
source '/absolute/path/to/env.sh'
repo='/absolute/path/to/DeepGEMM-Ascend'
results='/absolute/path/to/results'
export MASTER_ADDR='<node0-ip>'
export MASTER_PORT=49301
export WORLD_SIZE=4
export RANK=0  # 其余三台分别改为1、2、3。
node=$(printf 'node%02d' "$RANK")
worker_common=(--num-processes 8 --hidden 5120 --intermediate-hidden 2304
               --num-experts 384 --num-topk 6 --num-tokens 32
               --num-shared-experts 1 --activation-clamp 10 --routing balanced)

python3 "$repo/tests/test_mega_moe.py" "${worker_common[@]}" \
  --op-mode full --clock-align 1 --align-mode at-first \
  --skip-baseline --skip-prof --timer-dir "$results/full/$node" \
  --measure-timer --measure-combine

# 上一组在所有节点结束后，再同步启动本组，并使用另一空闲端口。
export MASTER_PORT=49311
python3 "$repo/tests/test_mega_moe.py" "${worker_common[@]}" \
  --op-mode combine --clock-align 1 --align-mode combine \
  --samples-dir "$results/combine/$node"
```

多机 runner 会自动收集和汇总。直接启动 worker 时，先将四台机器的输出收集到同一个结果根目录，保持上述 `full/nodeNN`、`combine/nodeNN` 结构，再在主节点执行一次：

```bash
python3 - "$repo" "$results" <<'PY'
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

repo, results = map(Path, sys.argv[1:])
spec = importlib.util.spec_from_file_location('megamoe_report', repo / 'scripts/run_megamoe_ep64.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
args = SimpleNamespace(hosts=['node0', 'node1', 'node2', 'node3'], num_processes=8,
    num_tokens=[32], clock_align=1, low_latency=1, routing='balanced',
    op_mode='full', align_mode='at-first', timer=1, measure_timer=True, measure_combine=True)
runner.verify(args, results / 'full')
args.op_mode, args.align_mode = 'combine', 'combine'
args.timer, args.measure_timer, args.measure_combine = 0, False, False
runner.verify_steps(args, results / 'combine')
PY
```

此处 `hosts` 的四个标签只用于汇总时确定节点数，不会发起 SSH。full 核对会将 PMU timeline 归档到 `msprof_json`，因此不要重复执行同一次归档核对。下文提交的CSV和JSON为本次已经核对的结果。

## 模式与开关

| 参数 | 默认值 | 行为 |
| --- | --- | --- |
| `--op-mode` | `full` | 选择完整融合、非融合或通信 API 路径，见下表 |
| `--urma-ports` | `auto` | auto保留上游端点选择；6固定6口端点；6+2固定两端点并按3:1分配AIV，需urma-v0 |
| `--combine-policy` | `auto` | auto沿用上游EP64/BS策略；mte固定MTE；urma-v0固定无POD的URMA v0 |
| `--clock-align` | `0` | 只接受0/1；0关闭所有对齐，1按 align-mode 校准并定时放行 |
| `--align-mode` | `at-first` | 选择每轮调用链内的对齐位置，见下表 |
| `--clock-align-lead-us` | `200000` | 跨 rank 校准后，为排队定时放行预留的微秒数 |
| `--timer` | `0` | full/no-dispatch 的原生打点开关；1导出第11次准备调用的 trace |
| `--measure-timer` | 关闭 | full/no-dispatch 额外做10轮预热与30轮正式 PMU 采样，支持 timer=0/1 |
| `--measure-combine` | 关闭 | 记录融合 combine 包络；必须同时指定 full或no-dispatch、timer=1、measure-timer |

| `--op-mode` | 正式采样内容 |
| --- | --- |
| `full` | 原始 `mega_moe_impl`：dispatch、routed/shared GEMM、SwiGLU/量化、combine 在同一 kernel 中流水执行 |
| `no-dispatch` | 计时外一次真实 full 准备 routed 输入和 metadata，正式运行同一融合 kernel 的无 dispatch 特化，保留 routed/shared 计算和 combine |
| `dispatch` | DeepEP dispatch；采样外进行数据准备与校验 |
| `combine` | DeepEP combine；采样外执行一次 dispatch，准备可复用 handle 与模拟输出 |
| `dispatch-combine` | DeepEP dispatch、combine；两步之间按新接收布局准备模拟 BF16 输出，这段准备不计入两个 API 区间 |
| `baseline` | dispatch → routed Linear1 → SwiGLU/量化 → Linear2 → shared Linear1 → SwiGLU/量化 → Linear2 → combine |

shared 分支只在模型配置启用时存在。非融合模式当前使用 BF16 输出，不支持融合 timer/measure-timer、RMSNorm 或 FP32 输出。通信模式检查源 token、expert 归属、数据通道和归并；baseline 只采样，结果标为 `NOT_CHECKED`。

| `--align-mode` | 每轮对齐位置 |
| --- | --- |
| `dispatch` | 仅 dispatch 前 |
| `combine` | 仅 combine 前 |
| `dispatch-combine` | dispatch、combine 各自之前 |
| `every` | 暂不支持，入口禁用；不启用、不测试，等待用户明确开放 |
| `at-first` | 首个被测 step 前一次，每轮重新计数 |

`--clock-align 0`时可用位置不产生校准或sleep，every仍不接受。目标step不存在时，不自动改为其他位置。例如combine-only的at-first对齐combine，而`--op-mode combine --align-mode dispatch`没有匹配目标。full/no-dispatch只有一个launch边界，开启对齐时只接受at-first，在该launch前对齐；不能通过Python参数在融合kernel内插入阶段屏障。校准不等于普通barrier，release验证失败会报错。

### TileXR URMA Dispatch 的注册容量

URMA Dispatch 的布局可能大于普通 MTE 布局。`--allocation-capacity` 同时影响各个
BS 的预分配容量；布局和 clock mailbox 都必须落在同一有效注册区内，此外还需保留
TileXR 的 4 MiB flag 区。超过默认 2044 MiB 数据区时，测试入口调用 SDK 的
`TileXRCommInitRankWithSharedQpDomainSize`，按完整 workspace 向上取整到 MiB；
旧 SDK 缺少该接口时明确报错，不继续建链。超过 4091 MiB 数据区会提前拒绝，
因为当前 UDMA 注册长度为 `uint32_t`。这些容量检查不代替实际远端范围检查和实机校验。
结果的 `domain_registration` 记录 workspace、数据区 MiB 数和含 flag 的注册字节数。

### no-dispatch 的准备与限制

同步后的上游为 `baimangmang3/DeepGEMM-Ascend-public@c69b0da`，当前使用timer v4；本页归档的MTE/v3版16p/32p数据是rebase前历史实测；下面另列当前基线URMA v0的16p功能验证，不混用两批证据。

上游 `--combine-policy auto` 在标准EP64 Flash配置的BS256选择URMA v0、BS512/1024选择URMA V5，其余默认档位走MTE。`no-dispatch` 支持MTE和无POD调度的URMA v0，显式使用 `--combine-policy mte` 或 `--combine-policy urma-v0`；full对照使用相同参数。POD Union/V5仍不支持，选择到该组合时在分配和建链前报错，不自动切换后端。

该模式不会拆成七个独立 API。每个输入先在采样外完成一次真实 full，保留原生 dispatch 产生的 routed FP8 输入、scale、route weight、来源与目的地 metadata；随后连续运行 no-dispatch，逐元素比较同后端full输出，并核对累计expert统计；次数由worker参数 `--num-correctness-tests` 指定，默认10且至少执行3轮。校验不随 `--skip-baseline` 或 `--skip-correctness` 关闭。每个 rank 保存 `rankXXXX_no_dispatch.json`。

每轮正式 launch 前等待上一轮完成、执行全组 barrier，并恢复 routed block 数与分片输入就绪计数。上述操作、一次性 full 准备、JIT 编译和 clock-align 都不计入融合 task 的 PMU/native timer 区间。原生 trace 中不应包含 `AIV_METADATA` 或 `AIV_DISPATCH_*`，导出时会检查。

输入采用原环形缓冲区复用，**实际 routed blocks 不得超过 ring capacity**；否则全组报错，不切换 baseline，也不读取被覆盖的输入。默认 H5120/I2304、EP16/32/64、balanced 六档满足此容量条件，偏斜路由或其他配置需以实际计数为准。改变输入、路由、token数、low_latency、combine后端或共享scratch布局后必须重新full并准备。Python API 为 `sym_buffer.prepare_no_dispatch()` 后调用 `fp8_fp4_mega_moe(..., no_dispatch=True)`；该调用要求各 rank 顺序一致。

该模式改变了输入就绪时间和缓存状态，且保留融合流水重叠。full与no-dispatch的总耗时差不能直接解释为独立dispatch的耗时。对齐仅接受`at-first`，在每轮融合launch前一次，默认关闭。

### no-dispatch 使用URMA v0

在普通宿主机入口显式选择 `--combine-policy urma-v0`，即可让full和no-dispatch使用相同的URMA v0 combine。支持EP8/16/32/64、LL=1（worker也接受auto并在该后端使用LL），每rank最多4096 token，并保留上述ring容量限制。auto策略不变，不会为no-dispatch自动避开V5。

```bash
# 首节点执行，两个节点各8卡；其余路径参数同前面的common示例。
bash "$entry" "${common[@]}" --op-mode no-dispatch \
  --combine-policy urma-v0 --clock-align 1 --align-mode at-first \
  --timer 1 --measure-timer --measure-combine

# 使用相同URMA后端的完整融合对照。
bash "$entry" "${common[@]}" --op-mode full \
  --combine-policy urma-v0 --clock-align 1 --align-mode at-first \
  --timer 1 --measure-timer --measure-combine
```

URMA通道在分片JIT前由各rank共同建立。一次计时外full产生真实routed输入；每轮no-dispatch仍使用原有Jetty的SQ head/tail、doorbell及CQ退休协议，不重置通道、不跳过完成等待。输入metadata/progress的恢复仍位于计时和时钟放行之前。

每rank的 `rankXXXX_no_dispatch.json` 额外记录 `combine_backend`、`urma_expected_rows`、`full_urma_rows` 及逐轮 `no_dispatch_urma_rows`。验证将原生32个AIV1 lane的URMA WRITE行数求和，并与来源位于其他主机的路由数比较；单机EP8则计算所有非本rank的路由。各lane在调用前写为-1，缺失写回、错误行数或后端不匹配均报错。行数检查在采样外，不加入正式kernel耗时。

Python API先集体调用 `sym_buffer.prepare_combine_urma(rank_hosts)`，使用 `combine_urma=True` 跑full，然后 `sym_buffer.prepare_no_dispatch()`，再以相同后端和LL配置传入 `no_dispatch=True`。共享buffer与通道的生命周期继续由原句柄管理。

本轮在两台宿主机各8卡验证URMA v0：

| 测试 | 每rank token数 | 时钟对齐 | 连续重放/用例 | rank/用例数 | 结果 |
| --- | --- | --- | ---: | ---: | --- |
| BS32原生trace | 32 | 关闭 | 3 | 16 | 输出、累计expert及URMA行数一致；16份v4 trace无dispatch事件 |
| 默认六档及边界 | 0、17、32、64、128、256、512、1024 | 开启，at-first | 10 | 128 | 每轮输出与同URMA后端full逐元素一致，URMA行数一致 |
| 连续复用 | 1024 | 关闭 | 128 | 16 | 每轮输出与同后端full一致，发送行数一致，正常退出 |

公共配置为H5120/I2304、E384、topk6、shared1、clamp10、balanced、LL1、BF16、RMSNorm关闭、CANN9.3.0/驱动25.1.rc5/torch2.12.0。每rank的BS32跨主机URMA写回为96行，BS1024为3072行；每行10240B，均为正确性诊断，未测本轮带宽或正式性能。合计3376次rank重放全部通过。[3536行逐lane原始计数CSV](results/16p-no-dispatch-urma-v0-rows.csv)包含full准备调用，[验证摘要JSON](results/16p-no-dispatch-urma-v0-validation.json)保留矩阵、版本哈希和范围。

本轮34项Python CPU测试及CANN host构建通过；EP16/EP64的no-dispatch URMA v0 kernel离线编译通过。两节点本轮测试退出0、资源锁释放、16卡占用后查为空。EP8单机、32p/64p尚未实测；128轮复用通过不单独证明SQ/CQ恰好在某个位置回绕。POD Union/V5仍未适配，输出一致性参考为同后端full，未建立独立数学参考。

### 选择URMA v0的6口或6+2口

将 `--urma-ports 6` 或 `--urma-ports 6+2` 与 `--op-mode no-dispatch --combine-policy urma-v0` 组合使用。`auto` 为默认值，保留上游策略：EP32/64双端点，EP8/16选首个CTP端点。显式6口按HCCL rank graph的 `ENDPOINT_ATTR_BW_COEFF=6` 选择，6+2分别选择6和2；缺少匹配链路时直接报错。显式模式会交换对端实际选中的端点及监听端口。

```bash
# 固定相同机器、BS和时钟配置，仅替换最后一项做对照。
bash "$entry" "${common[@]}" --op-mode no-dispatch --combine-policy urma-v0 \
  --clock-align 1 --align-mode at-first --timer 1 --measure-timer --measure-combine \
  --urma-ports 6
bash "$entry" "${common[@]}" --op-mode no-dispatch --combine-policy urma-v0 \
  --clock-align 1 --align-mode at-first --timer 1 --measure-timer --measure-combine \
  --urma-ports 6+2
```

6口模式让32个AIV1的发送队列都使用6口端点。6+2模式沿用上游的rank交错规则：每rank24个AIV1分配给6口、8个分配给2口；具体生效的发送lane数量受token数限制。该划分不增加AIV，GEMM、reduce、数据内容和WQE协议保持相同。

`rankXXXX_no_dispatch.json` 保存实际 `urma_info.endpoint_widths`（应分别为 `[6]` 和 `[6,2]`）及逐lane发送行数；正式 `rankXXXX_combine_samples.json` 中的每轮 `urma_rows` 也保留32个发送lane的原生计数。对比时核对两路实际写回行数，不能只根据参数名声称端口已使用。相同活动buffer不支持中途改端口配置；每组实验重启worker建链。

combine主指标仍为原生timer包络，从最早push/reduce issue至最晚output-sync；包含等待、归并、排空及重叠计算，不是纯URMA传输时间。各模式保留每rank10轮预热、30轮正式样本；推荐按6、6+2、6+2、6的顺序交叉运行并分别保留各批次结果。

16p四组交叉采样结果见[6口与6+2口对比](urma-ports.md)：大三档combine包络在两次对照中均缩短，小三档基本持平；该报告包含具体参数、计时边界与原始样本。

最新64p对比见[64p六口与6+2口报告](urma-ports-64p.md)：四组均正常完成，完整分位数、同轮极差、初始化顺序与共享环境边界单独记录。

## 同步后的通信后端

当前基线为 fork 上游 `baimangmang3/DeepGEMM-Ascend-public` 的 `develop/main@c69b0da`。融合 MegaMoE 和独立 DeepEP API 是两套实现，不能只根据算子名字判断传输方式。

| 路径 | token payload 传输 |
| --- | --- |
| `full` 的 dispatch | `advance_dispatch_pull` 用MTE2从映射的远端UBMEM读取FP8数据/scale，再用MTE3写本地routed ring；没有显式URMA WRITE/SQ提交 |
| `full` 的MTE combine | MTE2读取本地BF16专家输出，MTE3写回来源rank的UBMEM combine槽 |
| `full` 的URMA combine | AIV构造WRITE WQE，写入SQ并更新doorbell，以CQE确认完成，随后仍由原融合reduce汇总；同机/未配置CTP的peer使用原MTE分支 |
| `--op-mode dispatch/combine/dispatch-combine` | 调用外部DeepEP-Ascend的`EPBuffer`；已固定依赖`4dfccac`的dispatch/combine都有URMA SQE/Jetty路径，与融合combine的后端开关无关 |

标准Flash配置要求EP64、每节点8rank、H5120/I2304、E384、topk6、shared1，且LL不为0。在此条件下，`--combine-policy auto` 对BS256选择URMA v0，对BS512/1024选择URMA V5，对BS32/64/128选择MTE；其他形状或LL0选择MTE。`--combine-policy mte` 显式固定原MTE后端；`--combine-policy urma-v0` 对full/no-dispatch固定无POD的URMA v0，不受标准EP64自动策略的BS门槛限制。Python API还可以集体调用 `SymmBuffer.prepare_combine_urma(rank_hosts)` 后传 `combine_urma=True`，底层支持EP8/16/32/64的LL调用。

URMA host路径通过HCCL rank graph选择 `COMM_PROTOCOL_UBC_CTP`，由Hcomm创建endpoint、注册内存并建立通道；不使用TileXR通信域。即使combine payload选择URMA，metadata、ready控制及同机传输仍有UBMEM/MTE路径，不能据此绕过SymmBuffer/HCCL初始化。

关键代码：[后端选择策略](../../deep_gemm/mega/pod_union_policy.py)、[Python入口](../../deep_gemm/mega/inference.py)、[host建链](../../csrc/backends/urma.hpp)、[融合dispatch/combine](../../deep_gemm/include/deep_gemm/mega_moe.hpp)、[URMA WQE/SQ/CQ](../../deep_gemm/include/deep_gemm/comm/urma.hpp)。

## 输入和计时边界

本次 full 使用上游 DeepGEMM 的 SymmBuffer/HCCL 注册和 UBMEM peer 读写；独立 combine 使用 DeepEP，均未使用 TileXR 通信域。

| 项目 | full 内部 combine | 独立 combine |
| --- | --- | --- |
| routed 数据 | 真实 Linear2 结果，包含此前在激活阶段施加的路由权重 | dispatch 收到的源 token 编码数据直接转换为 BF16，没有专家计算 |
| shared 数据 | 真实 shared Linear2 结果 | 同形状全零 bias |
| 输入就绪 | tile 随流水逐步产生，后续 tile/shared 结果可能仍在计算 | 全部提前准备，之后重复使用 |
| 布局 | MegaMoE 内部 ring/combine_input 布局 | DeepEP expanded 布局 |
| 计时 | 原生 timer：最早 push/reduce issue 至最晚 AIV output-sync 结束的包络 | 当前 stream 的 API event：起始 event 在对齐 sleep 之后 |
| timer与缓存 | timer=1；PMU采样沿用默认逐轮 L2 flush/同步配置 | timer=0；分步路径不额外 flush L2 |

逻辑形状、BF16数据类型、balanced路由配置和有效传输量相同，真实输入数值与就绪条件不同。full 包络包含等待、归并、输出排空及可能的重叠计算；独立 API 区间包含其内部操作和可能的 Host 提交间隙。两者均不是纯网络时间，也不能将并行 AIV 的耗时相加。更小的独立读数尚不能归因于数据数值，当前也没有拆分各因素的贡献。

## 已测32p数据

采样代码版本：`e4013a6`；运行时三个 Python 文件已与该提交核对。32p使用四台主机各设备0～7，模型 H/I=5120/2304、E384、top-k6、shared1、balanced、clamp10、BF16输出，BS32/rank，共1024个原始token。两组均开启 clock-align，lead=200000微秒；每组10轮预热、30轮正式采样，共32×30=960个正式样本，保留所有慢样本。采样期间按10秒配置保持占用轮询。

full 在正式测量流程前另有10次准备和第11次原生 trace 导出；本页统计只取后续 PMU 测量流程的30轮正式样本。

| 通信字段 | 本次口径 |
| --- | --- |
| 模型input/token | FP8数据5120B＋scale160B，共5280B；路由索引/权重另72B |
| combine有效数据/route | BF16专家输出10240B，不含协议元数据；shared结果留在本rank |
| peer与方向 | 每rank31个远端peer；496个无向卡对、992个有向逻辑传输方向 |
| 并发 | 同轮各rank并发，包含双向传输；同时在途方向数未采集 |
| 每peer数据 | 按路由配置计算每方向6行，即61440B/forward；不是抓包结果 |
| AIV/卡 | full启动64个AIV lane；timer观测push活跃16、reduce活跃32，角色有重叠，不能相加；独立算子实际AIV数量未采集 |
| CCU payload、Loop、MS、bank | 被测combine数据路径不直接使用CCU，均不适用 |
| 每peer带宽 | 未采集，不由本地计时推算逐peer带宽 |

全部 rank/iteration 样本的耗时分布，单位为微秒：

| 指标 | Min | P50 | P95 | Max |
| --- | ---: | ---: | ---: | ---: |
| full / at-first：内部combine原生包络 | 61.545 | 63.361 | 64.492 | 67.206 |
| combine / combine：DeepEP API event | 42.109 | 45.691 | 48.402 | 50.440 |
| full整kernel PMU，含原生timer开销 | 108.388 | 110.287 | 112.134 | 114.663 |

按组内相同 iteration 计算的跨rank `max-min` 极差，单位为微秒：

| 指标 | Min | P50 | P95 | Max |
| --- | ---: | ---: | ---: | ---: |
| full内部combine | 1.344 | 2.105 | 2.571 | 2.738 |
| 独立combine | 1.885 | 3.679 | 4.425 | 4.474 |

两组独立运行，不能按跨组 iteration 编号配成同一批调用。P50读数相差约17.67微秒，但输入、就绪时刻、实现、timer和L2条件不同，不构成同条件性能回退或加速结论。

原始数据：[1920行样本CSV](results/32p-bs32-samples.csv)、[完整摘要JSON](results/32p-bs32-summary.json)、[运行文件版本核对](results/32p-source.json)。CSV的 `full` 行表示原生combine包络，`combine` 行表示独立API event；duration_us单位为微秒。

## no-dispatch 的16p验证

两台宿主机各八卡，H5120/I2304、E384、topk6、shared1、clamp10、balanced、BS32/rank、LL1、BF16、RMSNorm关闭，CANN9.3.0/驱动25.1.rc5/torch2.12.0。`timer=1, clock-align=0`；每rank10轮采样预热、30轮正式采样，共480个样本。此前另有full准备、三轮输出/累计expert校验及11次timer准备调用，均不属于这30轮。

| 通信配置 | 口径 |
| --- | --- |
| input/份 | 原始FP8数据和scale为5280B/token；route元数据另72B/token |
| combine有效数据 | 10240B/route；每远端peer每forward12行，即122880B；不含协议元数据，shared留本rank |
| 参与卡、对端与方向 | 16rank、每rank15个远端peer、120个无向卡对、240个有向逻辑方向；同轮双向并发，实际同时在途方向数未采集 |
| AIV | 每卡64个lane；本配置push活跃8、reduce活跃32，角色有重叠，不能相加 |
| CCU payload、Loop、MS、bank | 原生UBMEM路径，不直接使用CCU，均不适用 |
| 每peer带宽 | 未采集，不从本地耗时推算 |
| 计时 | 整kernel为PMU task，含timer开销；combine为原生首末事件包络，包含流水等待和重叠；均排除计时外full准备、每轮同步/状态恢复与对齐 |

单位为微秒，统计全部rank和正式iteration：

| 指标 | Min | P50 | P95 | Max |
| --- | ---: | ---: | ---: | ---: |
| no-dispatch整kernel PMU | 187.500 | 222.251 | 339.156 | 788.306 |
| no-dispatch内部combine包络 | 139.867 | 175.137 | 292.444 | 741.532 |

上述16p数据与本页32p数据的规模、对齐条件不同，不能直接相减归因。原始结果见[480行样本CSV](results/16p-no-dispatch-bs32-samples.csv)和[配置、输出校验与分布JSON](results/16p-no-dispatch-bs32-summary.json)。16rank连续三轮输出与准备它的full逐元素一致，累计expert计数一致，16份timer均无metadata/dispatch事件，两个节点退出0，runner核对通过。

另在16p上开启 `clock-align=1, align-mode=at-first`，验证默认六档及0、17token：128份rank/用例输出和累计expert校验全部通过。该结果是同输入full一致性回归，不替代独立数学参考验证。历史版本曾在LL0下以0/17token、shared0/1、RMSNorm开启、FP32输出、clock1/every核对64份rank/用例结果，全部通过；every当前已禁用，该历史记录不构成继续启用或复测授权。[验证矩阵与记录](results/16p-no-dispatch-validation.json)保留具体边界。

## 结果文件与验证范围

多机 runner 在启动目录创建 `megamoe_ep<实际rank数>_timer<0或1>_...`，并保存：

| 文件 | 内容 |
| --- | --- |
| `config.json`、`code_sync.json`、`package.log` | 参数、实际提交/分发状态、扩展准备日志 |
| `nodeNN.log`、`nodeNN/case.../rankXXXX_msprof.csv` | 节点日志及每rank正式PMU样本 |
| `rankXXXX_no_dispatch.json` | no-dispatch与同输入full的重复输出/统计校验、routed block数 |
| `rankXXXX_timer.csv/.json` | full/no-dispatch原生v4打点（归档实测为旧基线v3）和可选共同参考时钟 |
| `rankXXXX_clock_samples.json` | full正式采样的逐轮clock记录 |
| `rankXXXX_combine_samples.json`、`combine_distributions.json` | full内部combine的逐轮包络与跨rank分布 |
| `rankXXXX_steps.json`、`step_distributions.json` | 非融合/通信API逐轮event耗时与对齐位置、分布 |
| `kernel_distributions.json`、`rank_max_percentiles.csv` | full测量模式的kernel分布，或默认timer=0的逐轮最慢rank分位数 |

已完成的硬件验证：16p的8组分步/对齐矩阵；原脚本16p通信组合六档；32p BS32的上述两组。32p各节点退出0、时钟记录核对通过，独立combine通过数据与归并校验；full默认skip-baseline，没有建立32p完整数学参考对照。日志中的 `SKIP` 对应旧correctness/常规prof开关，timer/measure-timer仍实际运行。

早期64p尝试曾在SymmBuffer/HCCL barrier失败，官方基线也曾返回retcode4并超时；这是历史诊断，不是当前64p结果。当前已完成统一初始化版本的64p URMA v0端口对比，见[64p报告](urma-ports-64p.md)，仍不把32p通过当作早期故障的归因依据。32p数据也不覆盖本轮六档容量、RMSNorm、FP32、容器或TileXR后端。

校准协议与原生打点细节见[时钟对齐说明](../megamoe-clock-align.md)。
