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

## 2. Ascend A5 单卡探针与性能基准（待 A5 实机执行）

> **状态声明**：当前开发环境为无 NPU 的 x86_64 CPU 主机，以下 Ascend A5 Bisheng 编译、跨引擎可见性探针与单卡性能基准尚未在真实 A5 硬件上执行；请切换到配备 CANN 9.2.1 与 Ascend A5（`dav-3510`）的空闲单卡环境运行并回填实测数据。

### 编译命令（Ascend A5 + CANN 9.2.1）

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_HOME_PATH="${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}"

# 1) 编译 Ascend A5 设备端核函数（MM-002 探针 + GMM 独立核）
bisheng -O2 --npu-arch=dav-3510 --cce-aicore-only -std=c++20 \
  -Ideep_gemm/include \
  tests/megamoe_pooled/gmm_npu_probe_bench.asc \
  -c -o /tmp/gmm_npu_probe_bench.o

# 2) 编译 Host ACL 驱动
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

### 实测记录模板（A5 跑完后填入）

| 项 | 测试环境 / CANN / 芯片 | Shape (`H, I, L, F, blocks`) | `N_G` | L2 状态 | 开关 (`Opt-3/Opt-4`) | 预热/计时轮数 | 实测结果 |
|---|---|---|---|---|---|---|---|
| Probe 1 (`FIX -> AIV`) | 待填 | 16×16 BF16，跨域 `AIC0 -> AIV32` | 1 | - | - | 1000 轮 | 待 A5 实测 |
| Probe 2 (`MTE3 -> AIC MTE2 -> PIPE_S`) | 待填 | 128 KiB，跨域 `AIV32 -> AIC0` | 1 | - | - | 1000 轮 | 待 A5 实测 |
| GMM 单卡基准（热 L2） | 待填 | `5120, 2304, 3, 1, 7` | 8 / 16 / 32 | 热 L2 | `0/0` | 20 / 50 | 待 A5 实测 |
| GMM 单卡基准（冷 L2） | 待填 | `5120, 2304, 3, 1, 7` | 8 / 16 / 32 | 冷 L2 (256 MiB) | `0/0` | 20 / 50 | 待 A5 实测 |
| Opt-3/Opt-4 消融 | 待填 | `5120, 2304, 3, 1, 7` | 32 | 热 L2 | `1/0`, `0/1`, `1/1` | 20 / 50 | 待 A5 实测 |
