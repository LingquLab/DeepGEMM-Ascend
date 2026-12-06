# MegaMoE 算子前时钟对齐

保持原生 MegaMoE kernel、打点位置和 v4 timer，提供可选的设备时钟校准和定时放行。分步脚本的完整用法、32p性能和原始样本见 [MegaMoE 使用及性能 README](megamoe/README.md)。本PR保留默认关闭，需要显式开启：

```bash
bash scripts/pull_and_run_megamoe_ep64.sh --timer 1 --clock-align 1
```

调用路径为入口脚本 → 集群 runner → `tests/test_mega_moe.py` → `fp8_fp4_mega_moe`。时钟对齐覆盖融合算子的性能采样、正确性主调用和 timer 采集。普通启动可用 `--clock-align 0` 关闭对齐。默认测试配置仍为 H/I=5120/2304、E384、top6、共享专家1、balanced、low-latency、FP8输入/FP4 routed权重/BF16输出。

## 对齐位置与通信分步测试

`--clock-align` 保持 `0/1`，默认 `0` 关闭全部对齐。`--align-mode` 仅选择位置，默认 `at-first`；开启后仍使用跨 rank 校准与 sleep-until-tick，不用普通 barrier 代替设备时钟对齐。

| `--align-mode` | 每轮被测调用链的对齐位置 |
| --- | --- |
| `dispatch` | 仅 dispatch API 之前 |
| `combine` | 仅 combine API 之前 |
| `dispatch-combine` | dispatch、combine 各自之前 |
| `every` | 每个被测 API step 之前 |
| `at-first` | 第一个被测 step 之前一次；下一轮重新计数 |

目标 step 不存在时不会执行对齐，也不会自动改为首步对齐。例如 combine-only 的 `at-first` 对齐 combine，`dispatch` 则没有对齐位置。`--clock-align 0` 时，各种 align-mode 都不产生校准、sleep 或额外对齐事件。

`--op-mode full` 是原有融合链路，默认行为保持不变。它只有一个 `mega_moe_impl` launch 边界，开启对齐时只接受 `at-first/every`，两者均在该 launch 前对齐。不能通过 Python 参数在融合 kernel 内插入 dispatch/combine 阶段屏障。

其他 op-mode 使用 DeepEP-Ascend 的独立 `EPBuffer` API，要求当前 `deep_ep` 提供该接口：

| `--op-mode` | 正式采样的 step |
| --- | --- |
| `dispatch` | dispatch |
| `combine` | combine；提前在采样外做一次 dispatch，准备 handle 与 BF16 模拟输入 |
| `dispatch-combine` | dispatch → combine；按新接收布局准备模拟专家输出，不执行 GEMM/SwiGLU |
| `baseline` | dispatch → routed Linear1 → routed SwiGLU/量化 → routed Linear2 → shared Linear1 → shared SwiGLU/量化 → shared Linear2 → combine |

shared 分支仅在配置启用 shared expert 时存在。非融合模式当前使用 BF16 输出，不支持融合 kernel 的 timer/measure-timer 或 RMSNorm。通信模式使用可验证的源 token 编码，检查接收的 expert/token、完整 payload，以及 combine 归并结果；baseline 模式仅采样，结果标记为 `NOT_CHECKED`，不据此声称完整模型正确性通过。

示例：在两台已确认空闲的宿主机上分别使用八张卡，以下命令由第一台主机执行：

```bash
# 仅测 dispatch，并在 dispatch 前对齐。
bash scripts/pull_and_run_megamoe_ep64.sh \
  --hosts '<node0-ip>' '<node1-ip>' --num-processes 8 \
  --op-mode dispatch --clock-align 1 --align-mode dispatch

# 仅测 combine；准备阶段 dispatch 不计时、不对齐。
bash scripts/pull_and_run_megamoe_ep64.sh \
  --hosts '<node0-ip>' '<node1-ip>' --num-processes 8 \
  --op-mode combine --clock-align 1 --align-mode combine

# 通信两步各自对齐，或把 clock-align 改为 0 做关闭对照。
bash scripts/pull_and_run_megamoe_ep64.sh \
  --hosts '<node0-ip>' '<node1-ip>' --num-processes 8 \
  --op-mode dispatch-combine --clock-align 1 --align-mode dispatch-combine

# 完整非融合调用链，每个 API step 前对齐。
bash scripts/pull_and_run_megamoe_ep64.sh \
  --hosts '<node0-ip>' '<node1-ip>' --num-processes 8 \
  --op-mode baseline --clock-align 1 --align-mode every
```

分步测试先完成一次不对齐的编译/准备与通信校验，再做10轮预热和30轮正式采样。使用当前 NPU stream 的 event 包围各 API；起始 event 排在 sleep 之后，步骤间的类型转换、校准和等待不计入单步区间。API 内部的分桶、分配、搬运、归并及可能的 Host 提交间隙仍属于该区间；它不等于纯网络传输时间或只包含 kernel 的 PMU 时间。

每 rank 输出 `rankXXXX_steps.json`，保存逐轮 step 耗时、对齐位置和 release 元数据。`selected_step_sum_us` 是本 rank 所选 step 耗时之和，排除 step 间准备与对齐，不是整条链的墙钟耗时。集群 `step_distributions.json` 按相同 iteration 汇总各 step 的最小/最大耗时及 rank 极差，并核对每个对齐 step 的跨 rank reference。默认 full 模式继续使用原有 PMU/timer 输出。

DeepEP-Ascend 的 Ascend EP API 在当前 stream 执行，因此可以等待同一 stream 上的定时放行。测试其他 DeepEP 后端前应重新核实通信 stream 的依赖关系；不能把该分步结果解释成 MegaMoE 融合 kernel 或 TileXR 内部通信的耗时。固定命令格式的受限部署不接受新增模式，应使用支持参数透传的普通宿主机入口。

## 放行位置与时间映射

独立的 HCCL SymmBuffer mailbox 用于校准，采用64组四时间戳样本中的有效最小RTT估计本卡到rank0偏移。所有rank使用共同reference，将放行时刻取整到rank0的1ms tick。默认预留200000 μs，可通过 `--clock-align-lead-us` 调整。

native 在JIT编译完成后调用 `before_launch`。回调先等待当前stream上的输入准备和timer清零完成，执行校准，再在当前stream排队sleep-until-tick，紧接融合launch。JIT冷编译及timer清零不会落在定时放行之后。组内所有rank必须以相同顺序调用；校准超时或错过deadline会报错，不把失效对齐当作成功。

沿用原 `allocate_timer(device)`、原生v4缓冲布局及逐事件GM打点。测试helper在每次timer-on调用前清零原buffer；timer-off传None，仍走原无打点编译特化。设备端timer不作修改。

CSV保留本地cycle，JSON根据校准偏移映射到共同rank0 tick参考系，并保存offset、估计误差界和release记录。校准后release时间戳极差不能直接解释成物理跨卡时钟精度。未开启clock时，trace保持原rank-relative坐标。

## 性能采样与统计

原 `--timer 1` 保留10次准备及第11次trace导出。显式追加 `--measure-timer` 后，再做10轮采样预热和30轮正式PMU采样：

```bash
bash scripts/pull_and_run_megamoe_ep64.sh \
  --timer 1 --measure-timer --clock-align 0
bash scripts/pull_and_run_megamoe_ep64.sh \
  --timer 1 --measure-timer --clock-align 1
```

两组固定相同timer、输入、机器、barrier、L2 flush和PMU设置，仅切换clock；建议按off/on/on/off交叉运行，保留所有慢样本。timer=0同样支持 `--measure-timer` 和独立clock开关。PMU只选择 `mega_moe_impl` 的完整task duration，包含原timer尾部flush，排除校准、sleep及host等待；这不是含提前等待的端到端耗时。

每rank原始数据写入 `rankXXXX_msprof.csv`，正式采样的clock元数据写入 `rankXXXX_clock_samples.json`。`kernel_distributions.json` 保存同轮所有rank的max-min极差、最慢rank及全rank样本分布，包含min/max/P50/P95。开启clock时逐轮核对所有rank的reference一致。BS是每rank token数，总BS为其乘实际EP数。

### 融合 combine 的时间分布

显式追加 `--measure-combine` 可保存原生 timer 的逐轮 combine 记录；它默认关闭，支持 `--op-mode full` 或 `no-dispatch`，均需 `--timer 1 --measure-timer`。原生 kernel、打点和当前 v4 缓冲布局保持不变。采样只读取每个 lane 的少量首末计数，避免每轮将完整约204MiB的timer缓冲复制到Host。

```bash
bash scripts/pull_and_run_megamoe_ep64.sh \
  --op-mode full --timer 1 --measure-timer --measure-combine \
  --clock-align 1 --align-mode at-first
```

`rankXXXX_combine_samples.json` 保存30轮正式记录及对齐信息。主指标 `combine_envelope_us` 从本 rank 最早的 combine push/reduce issue 开始，到最晚的 AIV output-sync 结束；它覆盖流水中等待、归并和输出排空，也可能包含重叠计算。各事件族另存首末跨度和活跃 lane 数，不将并行 AIV 耗时相加。计时版本、计数溢出、缺失事件或非法时间范围会报错。

集群 `combine_distributions.json` 按相同 iteration 汇总各 rank 的极差、最慢 rank 和全部样本分布。这是融合路径中的时间包络，不能等同于独立 DeepEP combine API 的 stream-event 区间或纯网络传输时间。full 的 PMU 采样沿用 `bench_msprof` 的默认 L2 flush/同步配置，分步模式当前不额外 flush L2；跨模式比较时应同时注明 timer、缓存和计时边界，不能直接据此计算加速比。

## EP64 部署

180 部署对远端 worker 使用固定命令格式。所有 rank 从同一 Git 快照的 `tests/ep64-clock-align.default` 读取默认值，本PR当前为 `0`，保留默认关闭约定；开启对齐需使用匹配的 `1` 测试快照。在测试 checkout 运行 `bash scripts/launch_megamoe_ep64.sh --timer 1 --routing balanced` 即可。该部署使用 LL 模式、200000 微秒提前量和原生 timer；自定义提前量与额外的 `--measure-timer` 采样需使用支持这些参数的部署。

本分支保留 URMA V5 的 timer v4、tile tag 和物理核轨道；校准只改变 JSON 的时间坐标，CSV 仍保留本地 cycle。
历史 v3 部署与本分支不能混用 timer buffer 或解码器，更新时须使用同版本的扩展、JIT 头文件和 Python 模块。

`--op-mode no-dispatch` 保留 full 融合实现，计时外准备真实 routed 输入并恢复每轮就绪状态，仅去掉 metadata dispatch 和远端输入 pull。容量、输出校验及计时边界见 [no-dispatch 说明](megamoe/README.md#no-dispatch-的准备与限制)。
