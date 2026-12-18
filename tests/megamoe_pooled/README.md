# MegaMoE v2 GMM 模块独立测试与 Ascend A5 探针/基准说明

本目录包含 ③ GMM 模块与公共头 `common.hpp` 的独立验证程序，分为 **CPU 布局/协议/数值单测** 与 **Ascend A5 单卡实机探针与性能基准** 两部分。

## 1. 本地 CPU 单测（已实测通过）

在任意支持 C++20 的 Linux 主机执行：

```bash
# 1) 公共头（6 文件分层 common.hpp）字节级布局、RegionTable 边界与 validate_run_config 负向单测
g++ -std=c++20 -O2 -Wall -Wextra -Werror -Ideep_gemm/include \
  tests/megamoe_pooled/test_common_layout.cpp -o /tmp/test_common_layout
/tmp/test_common_layout

# 2) GMM 独立功能、数值精度、协议并发、3+3 权重池轮转与错误/Abort 注入测试
g++ -std=c++20 -O2 -pthread -Wall -Wextra -Werror -Ideep_gemm/include \
  tests/megamoe_pooled/test_gmm_cpu.cpp -o /tmp/test_gmm_cpu
/tmp/test_gmm_cpu
```

可选消毒器验证（已实测零报错）：

```bash
g++ -std=c++20 -O1 -g -pthread -fsanitize=address,undefined -Ideep_gemm/include \
  tests/megamoe_pooled/test_common_layout.cpp -o /tmp/test_common_asan && /tmp/test_common_asan
g++ -std=c++20 -O1 -g -pthread -fsanitize=thread -Ideep_gemm/include \
  tests/megamoe_pooled/test_gmm_cpu.cpp -o /tmp/test_gmm_tsan && /tmp/test_gmm_tsan
```

### CPU 已验证清单

| 类别 | 覆盖项 | 状态 |
|---|---|---|
| `common.hpp` 结构体与偏移 | `SignalSlot`/`BlockSlot`/`ExpertBlockCountSlot`/`ErrorSlot` 128 B 隔离、`RowDesc` 20 B、`MM-003` (`X2=596735 B`, `SF2=27394 B`)、`W1Pool=22.5 MiB`、`W2Pool=11.25 MiB`、`RegionTable` 零重叠与 `local_signal_zero` 排除跨卡区 | 已在 CPU 通过（含 ASan/UBSan） |
| `validate_run_config` 负向校验 | 版本/epoch/shape 越界、`P*Tmax>=2^31`、旧版 24-bit 溢出、`PoolMap` 冲突、128 B 越界/重叠、SQ/CQ 同域冲突与跨域放行、隐式偏移拒绝、空 rank 缺失 C abort 控制通道、`N_G ∈ {1,2,4,8,16,32}` | 已在 CPU 通过 |
| `README.md §6` 共同验收样例 | 样例 #1 全零（`SF2=0x6969`、`GDone=1`、`W1Free=W2Free=1`、`GEnd=7`）；样例 #2 单位通道 `alpha=0.5, clamp=7`（`GU=1.0`, `Z[0,0]=0.375` 其余全零） | 已在 CPU 通过 |
| 数值与布局 | 随机 MXFP8 × FP4（含 16 种 nibble 与非均匀 UE8M0）、`F=2` 固定 `Jmax` 步长、共享专家零拷贝直读、`valid ∈ {1, 15, 17, 64, 128}` 尾块未触碰 `[valid, 128)`、`N_G=8/B=2` 乱序 `ActReady` 与 `N_G=1/B=1` 逐位一致 | 已在 CPU 通过（含 TSan） |
| 协议边界与容错 | `L=7` 3+3 池轮转、连续空专家（`e=0, 3` 同槽空）锁步推进、扣留单切片 `ActReady` 零提前发布 `ZReady`、纯共享调用、空 rank、9 项错误/Abort/`PeerAbort` 注入零伪造信号 | 已在 CPU 通过（含 TSan） |

## 2. Ascend A5 单卡探针与性能基准（已实机验证通过）

> **实测环境**：`a5-31211` 仅 CPU 编译（CANN 9.3.0 / `bisheng` 15.0.5 / `dav-3510`），`a5-31231` 空闲单卡 NPU 0 执行。

### 编译命令（Ascend A5 `dav-3510` + CANN 9.3.0）

```bash
# 1) 编译并链接 Ascend A5 设备端核函数（MM-002 探针 + GMM 独立核）
export CCC_OVERRIDE_OPTIONS=+-U__cpp_concepts
bisheng -O2 --npu-arch=dav-3510 --cce-aicore-only \
  -mllvm -enable-hiipu-vf-loop-unroll \
  -mllvm -cce-aicore-dcpreload-args=false \
  --cce-disable-vf-stack-reserved-ubuf \
  -Wno-deprecated-declarations \
  -std=c++20 \
  -Ideep_gemm/include \
  -I"${ASCEND_HOME_PATH}/aarch64-linux/asc/include/adv_api" \
  -c tests/megamoe_pooled/gmm_npu_probe_bench.asc \
  -o /tmp/gmm_npu_probe_bench.rel.o

ld.lld -m aicorelinux -Ttext 0 --no-mmap-output-file \
  /tmp/gmm_npu_probe_bench.rel.o \
  -o /tmp/gmm_npu_probe_bench.o

# 2) 编译 Host ACL 驱动（需使用目标机匹配的动态链接器 /lib/ld-linux-aarch64.so.1）
g++ -std=c++20 -O2 \
  -Ideep_gemm/include -I"${ASCEND_HOME_PATH}/include" \
  tests/megamoe_pooled/gmm_npu_probe_bench_host.cpp \
  -L"${ASCEND_HOME_PATH}/lib64" -lascendcl \
  -o /tmp/gmm_npu_probe_bench_host
```

### 运行命令（先确认目标卡空闲）

```bash
# 先跑 MM-002 跨引擎可见性与 AIC PIPE_MTE2->PIPE_S 读退役探针（1000 轮）
/tmp/gmm_npu_probe_bench_host /tmp/gmm_npu_probe_bench.o 0 probe

# 再跑完整探针 + 单卡热/冷 L2（256 MiB flush）与 N_G ∈ {8,16,32}、Opt-3/Opt-4 消融基准
# （每组配置默认 20 轮预热 + 50 轮 ACL event 计时）
/tmp/gmm_npu_probe_bench_host /tmp/gmm_npu_probe_bench.o 0 all
```

### 实测记录（Ascend A5 `dav-3510` / CANN 9.3.0 / `a5-31231` NPU 0）

| 项 | 测试环境 / CANN / 芯片 | Shape (`H, I, L, F, blocks`) | `N_G` | L2 状态 | 开关 (`Opt-3/Opt-4`) | 预热/计时轮数 | 实测结果 |
|---|---|---|---|---|---|---|---|
| Probe 1a (`FIX -> AIV`, 带 barrier) | `a5-31231` NPU 0 / CANN 9.3.0 / `dav-3510` | 16×16 BF16，跨域 `AIC0 -> AIV32` | 1 | - | - | 1000 轮 | `rounds=1000/1000, failures=0` (**PASS**) |
| Probe 1b (`FIX -> AIV`, 无 barrier 反例) | `a5-31231` NPU 0 / CANN 9.3.0 / `dav-3510` | 16×16 BF16，跨域 `AIC0 -> AIV32` | 1 | - | - | 1000 轮 | `failures=1, first_fail_round=1, first_obs=0x4280` (**OBSERVED_RACE_AS_EXPECTED**) |
| Probe 2a (`MTE3 -> AIC MTE2 -> PIPE_S`, 带 barrier) | `a5-31231` NPU 0 / CANN 9.3.0 / `dav-3510` | 128 KiB，跨域 `AIV32 -> AIC0` | 1 | - | - | 1000 轮 | `rounds=1000/1000, failures=0` (**PASS**) |
| Probe 2b (`MTE3 -> AIC MTE2`, 无 `PIPE_MTE2->PIPE_S` 反例) | `a5-31231` NPU 0 / CANN 9.3.0 / `dav-3510` | 128 KiB，跨域 `AIV32 -> AIC0` | 1 | - | - | 1000 轮 | `rounds=1000/1000, failures=0` (**OBSERVED_NO_RACE**) |
| GMM 单卡基准（热 L2） | `a5-31231` NPU 0 / CANN 9.3.0 / `dav-3510` | `5120, 2304, 3, 1, 7` (133 tiles) | 8 | 热 L2 | `0/0` | 20 / 50 | `mean=410.70 us, p50=411.00 us, p95=413.68 us, GEnd=7, err=0`（优化前 `619.32 us`，**1.51×**） |
| GMM 单卡基准（冷 L2） | `a5-31231` NPU 0 / CANN 9.3.0 / `dav-3510` | `5120, 2304, 3, 1, 7` (133 tiles) | 8 | 冷 L2 (256 MiB) | `0/0` | 20 / 50 | `mean=405.22 us, p50=405.78 us, p95=408.47 us, GEnd=7, err=0`（优化前 `614.11 us`，**1.52×**） |
| GMM 单卡基准（热 L2） | `a5-31231` NPU 0 / CANN 9.3.0 / `dav-3510` | `5120, 2304, 3, 1, 7` (133 tiles) | 16 | 热 L2 | `0/0` | 20 / 50 | `mean=238.54 us, p50=239.73 us, p95=243.23 us, GEnd=7, err=0`（优化前 `681.06 us`，**2.86×**） |
| GMM 单卡基准（冷 L2） | `a5-31231` NPU 0 / CANN 9.3.0 / `dav-3510` | `5120, 2304, 3, 1, 7` (133 tiles) | 16 | 冷 L2 (256 MiB) | `0/0` | 20 / 50 | `mean=234.10 us, p50=236.27 us, p95=238.28 us, GEnd=7, err=0`（优化前 `675.78 us`，**2.89×**） |
| GMM 单卡基准（热 L2） | `a5-31231` NPU 0 / CANN 9.3.0 / `dav-3510` | `5120, 2304, 3, 1, 7` (133 tiles) | 32 | 热 L2 | `0/0` | 20 / 50 | `mean=155.06 us, p50=159.30 us, p95=162.72 us, GEnd=7, err=0`（优化前 `881.92 us`，**5.69×**） |
| GMM 单卡基准（冷 L2） | `a5-31231` NPU 0 / CANN 9.3.0 / `dav-3510` | `5120, 2304, 3, 1, 7` (133 tiles) | 32 | 冷 L2 (256 MiB) | `0/0` | 20 / 50 | `mean=148.89 us, p50=145.87 us, p95=157.42 us, GEnd=7, err=0`（优化前 `877.05 us`，**5.89×**） |
| Opt-3/Opt-4 消融 | `a5-31231` NPU 0 / CANN 9.3.0 / `dav-3510` | `5120, 2304, 3, 1, 7` (133 tiles) | 32 | 热 L2 | `0/1` | 20 / 50 | `mean=158.37 us, p50=158.21 us, p95=160.93 us, GEnd=7, err=0`（优化前 `875.90 us`，**5.53×**） |
| Opt-3/Opt-4 消融 | `a5-31231` NPU 0 / CANN 9.3.0 / `dav-3510` | `5120, 2304, 3, 1, 7` (133 tiles) | 32 | 热 L2 | `1/0` | 20 / 50 | `mean=146.63 us, p50=146.49 us, p95=148.16 us, GEnd=7, err=0`（优化前 `881.78 us`，**6.01×**） |
| Opt-3/Opt-4 消融 | `a5-31231` NPU 0 / CANN 9.3.0 / `dav-3510` | `5120, 2304, 3, 1, 7` (133 tiles) | 32 | 热 L2 | `1/1` | 20 / 50 | `mean=157.33 us, p50=157.05 us, p95=159.67 us, GEnd=7, err=0`（优化前 `875.84 us`，**5.57×**） |

### 实机调试与调度优化记录

1. **实机修复（`gmm_scheduler.hpp`，`cb0e436`）**：
   - SPSC 队列项 `ch.inbox[]`/`ch.done[]` 改为逐字段设备一致读写，并补充 `dispatch_block_layer` lambda 的 `__aicore__` 标注；
   - 修复 `inbox_tail`/`done_head` 普通缓存读与 `ST_DEV` 混用导致的 L1D 脏读问题，并在 `init()` 中显式清零 `experts[0..L-1]`；
   - 移除 AIC 栈局部变量 `GmmTask`/`GmmDoneRecord` 上的 `alignas(32)`，规避 Bisheng 15.0.5 将 `alignas(32)` 栈变量放在 8B 对齐偏移却用 `OR.b64` 计算成员偏移的编译器 Bug（保持 `sizeof == 64` 及 `GmmWorkerChannel` 内 64B/128B 对齐）。
2. **调度器优化（`gmm_scheduler.hpp`）**：
   - **零 `LD_DEV` `pick_worker()` 与本地 shadow 指针**：去掉每 tile 遍历 `N_G` 个 worker 的 `2 × N_G` 次非缓存 `LD_DEV`，使用 Worker 0 私有 L1D 缓存的 `inbox_tail_shadow[]`/`done_head_shadow[]`，并在 `drain_completions()` 中跳过空闲 worker、移除无人读取的 `done_head` `DSB_DDR + ST_DEV`；
   - **3 × 64-bit `GmmTask` 打包与 FIFO 完成零载荷快路径**：将 `GmmTask` 压缩至 3 次 `ST_DEV.b64`/`LD_DEV.b64`；利用 SPSC 严格 FIFO 特性在 Worker 0 本地 `sent_meta[w][idx]` 缓存 `{slot, gen, layer}`，无错完成时仅写 1 次 `done_tail = (cnt << 1) | sticky_err`，有错时通过粘性 bit-0 回退完整 `GmmDoneRecord`；
   - **按 block 批量 `DSB_DDR` + `ActReady` 死扫描裁剪**：`dispatch_block_layer()` 批量 staging 最多 16 个 tile 后统一发 1 次 `DSB_DDR`；`N_G >= 16` 时跳过仅用于 `allow_worker0` 的 `all_act_ready(1..A-1)` 63 次冷 `LD_DEV` 扫描，worker 消费端缓存 `known_tail`；
   - **按核数分工与自适应队列深度**：`N_G >= 16` 时 Worker 0 专职零停顿调度且 worker 队列深度 `2`（消除跨 wave 队头阻塞）；`1 < N_G < 16` 时队列深度 `4` 且 Worker 0 限流 `inflight <= 1`；
   - **实测效果**：`N_G=32` 设备端计算跨度从 `829,704 cyc` 压降至 `128,330 cyc`（**6.47×**），单 tile 派发间隔从 ~5,070 cyc 降至 ~200 cyc（**~25×**），且消融结果显示 Opt-3（`l2_evict=1`）带来稳定 `-8.4 us` 收益（`155.06 → 146.63 us`）。
