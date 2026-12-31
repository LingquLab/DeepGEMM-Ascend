# MegaMoE v2 阶段 0（公共底座与跨引擎可见性探针）验证说明

## Dispatch 独立回归

在仓库根目录用 Linux 或 WSL 运行 `bash tests/megamoe_pooled/run_dispatch.sh`。需要 Bash、支持 C++20 和 ASan/UBSan/TSan 的 g++、Python 3 和可运行 `setarch -R` 的环境。无需 CANN、TileXR、NPU 或其他四池的实现。

脚本依次检查头文件、公共布局、20 组 Dispatch 测试、Trace 解码、ASan/UBSan 和 TSan。退出码应为 0，末行应为 `ALL Dispatch WSL verification checks PASSED.`。脚本使用固定的 `/tmp/test_dispatch*` 文件，同一环境请串行运行。

[验证范围与联调协议](../../docs/specs/megamoe-pooled/01-dispatch-validation.md) · [A5 单卡与 EP64 复测步骤](../../docs/specs/megamoe-pooled/01-dispatch-a5-handoff.md)

## Combine 独立回归

Combine 已收敛为历史 V8 的 R3 + F1 + S6、WQE32。普通、D6 和 D5 模式使用
`run_combine_profile.py --help` 查看构建、采集和汇总命令，含设备占用监控；
详细命令见 [多机说明](COMBINE_DISTRIBUTED.md)。

Combine v2 回归与设备快照入口已加入本目录。运行
`bash tests/megamoe_pooled/run_combine.sh cpu` 或 `sanitize` 验证公共协议；
目标环境设置 `ASCEND_HOME_PATH`、`TILEXR_INCLUDE_DIR` 后运行 `compile` 或
`device DEVICE`。完整覆盖范围、集成条件和未测项见
[Combine 验证记录](../../docs/specs/megamoe-pooled/05-combine-validation.md)。

新 pooled Combine 的独立多机 Host Runner 支持每机 8 卡、1–32 台，包括 EP24 等
非 power-of-two 配置。构建、EP8/EP16 启动命令、参数和校验范围见
[独立多机测试说明](COMBINE_DISTRIBUTED.md)。

本目录包含五模块共用的阶段 0 底座验收程序：

1. **字节级布局与启动校验单测**：[test_common_layout.cpp](test_common_layout.cpp)
2. **Ascend A5 跨引擎可见性与读退役探针（`MM-002`）**：[visibility_probe_stage0.hpp](visibility_probe_stage0.hpp)、[visibility_probe_stage0.asc](visibility_probe_stage0.asc)、[visibility_probe_stage0_host.cpp](visibility_probe_stage0_host.cpp)

## 1. 公共头分层布局单测（CPU，已实测通过）

```bash
# 6 个分层头文件自包含语法检查
for h in constants.hpp types.hpp layout.hpp sync.hpp entry.hpp common.hpp; do
  echo "#include <deep_gemm/megamoe_pooled/$h>" | \
    g++ -std=c++20 -O2 -Wall -Wextra -Werror -Ideep_gemm/include -x c++ -fsyntax-only -
done

# 字节级 ABI、RegionTable 零重叠与 validate_run_config 全量正/负向单测
g++ -std=c++20 -O2 -Wall -Wextra -Werror -Ideep_gemm/include \
  tests/megamoe_pooled/test_common_layout.cpp -o /tmp/test_common_layout
/tmp/test_common_layout
```

覆盖项：
- `SignalSlot` / `BlockSlot` / `ExpertBlockCountSlot` / `ErrorSlot` 128 B 隔离与 `RowDesc` 20 B 紧凑布局；
- `MM-003` 固定 `Jmax` 偏移（`I=2304, F=2` 下 `X2=596735 B`、`SF2=27394 B`）、3+3 权重池偏移、`checked_return_tile_offset`、`compute_workspace_layout`；
- `zero_local_signals_host` 严格排除 `peer_abort` / `return_buf` / `c_return_ctrl` / `d_recv_inbox`（`MM-006`）；
- `validate_run_config` 正/负向校验：版本/epoch/shape/`P*Tmax < 2^31`/旧 24-bit 溢出、`PoolMap` 核号冲突、区域对齐与重叠、按 `(device, domain)` 校验 `SQ_D ∩ SQ_C = ∅` 与 `CQ_D ∩ CQ_C = ∅`、跨 domain 同号放行、`CommBackend::kMte`（机内纯 MTE 拷贝不占 QP）放行、隐式基址拒绝与空 rank C abort 控制通道连通性。

## 2. Ascend A5 跨引擎可见性探针（`MM-002`）

### 编译与运行命令（Ascend A5 `dav-3510` + CANN 9.3.0）

```bash
export CCC_OVERRIDE_OPTIONS=+-U__cpp_concepts
bisheng -O2 --npu-arch=dav-3510 --cce-aicore-only \
  -mllvm -enable-hiipu-vf-loop-unroll \
  -mllvm -cce-aicore-dcpreload-args=false \
  --cce-disable-vf-stack-reserved-ubuf \
  -Wno-deprecated-declarations \
  -std=c++20 \
  -Ideep_gemm/include \
  -I"${ASCEND_HOME_PATH}/aarch64-linux/asc/include/adv_api" \
  -c tests/megamoe_pooled/visibility_probe_stage0.asc \
  -o /tmp/visibility_probe_stage0.rel.o

ld.lld -m aicorelinux -Ttext 0 --no-mmap-output-file \
  /tmp/visibility_probe_stage0.rel.o \
  -o /tmp/visibility_probe_stage0.o

g++ -std=c++20 -O2 \
  -Ideep_gemm/include -I"${ASCEND_HOME_PATH}/include" \
  tests/megamoe_pooled/visibility_probe_stage0_host.cpp \
  -L"${ASCEND_HOME_PATH}/lib64" -lascendcl \
  -o /tmp/visibility_probe_stage0_host

/tmp/visibility_probe_stage0_host /tmp/visibility_probe_stage0.o 0
```

### 同等逻辑在 Ascend A5 实机观测记录（`a5-31231` NPU 0 / CANN 9.3.0 / `dav-3510`）

> 注：以下实测记录来自 `codex/megamoe-pooled-gmm`（`cb0e436`）对同一组探针核函数逻辑在 `a5-31231` NPU 0 的实机运行；独立拆分后的 `visibility_probe_stage0.asc` 仅去掉了阶段 1 基准入口，设备侧探针主体保持一致（后续接入 A5 实机可再次复跑确认）。

| 探针 | 跨域路径 | 轮数 | 实测结果 |
|---|---|---:|---|
| Probe 1a (`AIC PIPE_FIX -> AIV MTE2`, 带 barrier) | `AIC 0 (domain 0) -> AIV 32 (domain 1)` | 1000 | `rounds=1000/1000, failures=0` (**PASS**) |
| Probe 1b (`AIC PIPE_FIX -> AIV MTE2`, 无 barrier 反例) | `AIC 0 (domain 0) -> AIV 32 (domain 1)` | 1000 | `failures=1, first_fail_round=1, first_obs=0x4280` (**OBSERVED_RACE_AS_EXPECTED**) |
| Probe 2a (`AIV MTE3 -> AIC MTE2 -> PIPE_S`, 带 barrier) | `AIV 32 (domain 1) -> AIC 0 (domain 0)` | 1000 | `rounds=1000/1000, failures=0` (**PASS**) |
| Probe 2b (`AIV MTE3 -> AIC MTE2`, 无 `PIPE_MTE2->PIPE_S` 反例) | `AIV 32 (domain 1) -> AIC 0 (domain 0)` | 1000 | `rounds=1000/1000, failures=0` (**OBSERVED_NO_RACE**) |

---

## 3. 阶段 1 单模块验证（③ GMM / ② Weights / ④ SwiGLU）

```bash
# ③ GMM CPU 全量协议/精度/故障单测
g++ -std=c++20 -O2 -pthread -Wall -Wextra -Werror -Ideep_gemm/include \
  tests/megamoe_pooled/test_gmm_cpu.cpp -o /tmp/test_gmm_cpu && /tmp/test_gmm_cpu

# ② Weights v2 CPU 全量协议/并发/锁步单测
g++ -std=c++20 -O2 -pthread -Wall -Wextra -Werror -Ideep_gemm/include \
  tests/megamoe_pooled/test_weights_cpu.cpp -o /tmp/test_weights_cpu && /tmp/test_weights_cpu

# ④ SwiGLU CPU 全量协议/F=2/B=1 槽复用单测
g++ -std=c++20 -O2 -pthread -Wall -Wextra -Werror -Ideep_gemm/include \
  tests/megamoe_pooled/test_swiglu_cpu.cpp -o /tmp/test_swiglu_cpu && /tmp/test_swiglu_cpu
```

## 4. 阶段 2 单卡三池串联验证（② W + ③ G + ④ S）

实测报告见 [stage2-wgs-20261219.md](../../docs/specs/megamoe-pooled/results/stage2-wgs-20261219.md)。

### 4.1 CPU 多线程三池联调（`-O2` / `ASan+UBSan` / `TSan`）

```bash
g++ -std=c++20 -O2 -pthread -Wall -Wextra -Werror -Ideep_gemm/include \
  tests/megamoe_pooled/test_wgs_cpu.cpp -o /tmp/test_wgs_cpu && /tmp/test_wgs_cpu

g++ -std=c++20 -O1 -g -pthread -fsanitize=address,undefined -Wall -Wextra -Werror -Ideep_gemm/include \
  tests/megamoe_pooled/test_wgs_cpu.cpp -o /tmp/test_wgs_asan && /tmp/test_wgs_asan

g++ -std=c++20 -O1 -g -pthread -fsanitize=thread -Wall -Wextra -Werror -Ideep_gemm/include \
  tests/megamoe_pooled/test_wgs_cpu.cpp -o /tmp/test_wgs_tsan && /tmp/test_wgs_tsan
```

### 4.2 Ascend A5 单卡实核联调与基准（`dav-3510` + CANN 9.3.0）

```bash
export CCC_OVERRIDE_OPTIONS=+-U__cpp_concepts
bisheng -O2 --npu-arch=dav-3510 --cce-aicore-only \
  -mllvm -enable-hiipu-vf-loop-unroll \
  -mllvm -cce-aicore-dcpreload-args=false \
  --cce-disable-vf-stack-reserved-ubuf \
  -Wno-deprecated-declarations -std=c++20 \
  -Ideep_gemm/include -I"${ASCEND_HOME_PATH}/aarch64-linux/asc/include/adv_api" \
  -c tests/megamoe_pooled/wgs_stage2_npu.asc -o /tmp/wgs_stage2_npu.rel.o

ld.lld -m aicorelinux -Ttext 0 --no-mmap-output-file \
  /tmp/wgs_stage2_npu.rel.o -o /tmp/wgs_stage2_npu.o

g++ -std=c++20 -O2 -Ideep_gemm/include -I"${ASCEND_HOME_PATH}/include" \
  tests/megamoe_pooled/wgs_stage2_npu_host.cpp \
  -L"${ASCEND_HOME_PATH}/lib64" -lascendcl -o /tmp/wgs_stage2_npu_host

# 先用 ascendc-npu-status 确认目标 NPU 空闲，再执行 func / bench / all
/tmp/wgs_stage2_npu_host /tmp/wgs_stage2_npu.o <idle_dev_id> all
```

### 4.3 单卡调试统一调度核（BS1024）

用上面的二进制单独选择 `unified`。默认 M128×N512。测 M256×N256 时，给
`bisheng` 和 `g++` 同时添加 `-DDEEP_GEMM_POOLED_BLOCK_M=256 -DDEEP_GEMM_POOLED_BLOCK_N=256` 并重新编译。

```bash
/tmp/wgs_stage2_npu_host /tmp/wgs_stage2_npu.o <idle_dev_id> unified
```

主机预置 PlanReady、XReady、64 位输入就绪字、DEnd 和专家计数，每个 block 各占一个槽位。
仅启动 32 个 G、16 个 W、15 个 S 和 1 个统一调度核，无需启动 D、C 或通信库。
H=5120、I=2304，6 个路由专家、top-k=6、1 个共享专家。`unified` 模式下每个专家各有
1024 行。`skewed` 模式用两个逻辑来源模拟偏斜，路由专家行数为 2048、0、1024、1024、
1024、1024，仍在单卡执行。两个模式均启用 GMM2 固定水线 FIFO。

程序交替运行 SIMT 直读和当轮 MTE2 读取完成页两种实现。可在模式之后传入同一分块的
重构前 `wgs_stage2_npu.o`，其中需包含 `megamoe_pooled_wgs_unified` 入口。
此时程序以旧二进制为独立参考，否则以当前 SIMT 直读为参考。

```bash
/tmp/wgs_stage2_npu_host /tmp/wgs_stage2_npu.o "$DEVICE" unified "$REFERENCE_OBJ"
/tmp/wgs_stage2_npu_host /tmp/wgs_stage2_npu.o "$DEVICE" skewed "$REFERENCE_OBJ"
```

每种实现预热 4 次，计时 32 次。每次检查 WEnd、GEnd、SEnd、所有 GDone 和异常标志。
首次预热和最后一次采样先覆盖 Z，再将所有有效 BF16 元素与参考结果逐位比较。
`WGS_US` 仅统计三池联合内核的 ACL Event 时间，单位为微秒，恢复信号、清缓存和回读在计时区间外完成。
该时间包含计算与调度的重叠，不能直接用作调度 AIV 的单轮耗时。

#### 阶段一分项对照

`stage1` 和 `stage1-skewed` 使用相同的均衡和偏斜负载，改由 S 实际发布共享块，
主机只预置路由块。按 [TileXR gsw-ideal](https://github.com/LingquLab/TileXR/tree/9dd06259a8d4b7dd998d559e6bcb855ec8ee508b/examples/gsw_ideal)
单调度核的分配方式，物理 AIV 1 负责调度，3、7、…、63 负责 W，5、9、…、61 负责 S。
AIV0 子核留空。G 仍用 32 个 AIC。此分配与五池 Split32 的平衡布局一致。

```bash
for mode in stage1 stage1-skewed stage1-tail; do
    /tmp/wgs_stage2_npu_host /tmp/wgs_stage2_npu.o "$DEVICE" "$mode" \
        "$PREVIOUS_OBJ" "$WAVE0_OBJ" "$PAIRED_OBJ"
done
```

可从右向左省略最多三个对照文件。它们必须与当前分块匹配，并使用 32 B 完成槽和 8 B
输入就绪字。旧版 `unified` 模式的可选对照文件使用更早的 64 B 完成槽布局，两者不能混用。
输出第一项作为逐位对照。省略全部对照文件时只能检查当前实现内部一致性。

| 输出名 | 相对前一阶段的变化 |
|---|---|
| previous | 改动前的内核与原单卡核位置 |
| map | 只改变核位置，沿用 previous 内核 |
| wave0 | AIC 自启第一项共享 GMM1，调度核统一登记完成 |
| paired | N256 双行 SwiGLU，TileM=64。N512 跳过这一项 |
| w16 | 域内连续 N×K32 切分，16 个 W 同时工作。N256 使用 K320，N512 沿用 K160 |
| pace* | 基于 w16 扫描单核目标读带宽。W1 专家 0 不限速，后续按核错相 |

`stage1-tail` 保持 BS1024 和路由行总数，拆分三对专家的尾块，覆盖 1、63、65 行、
逐行变化的 alpha 和不能精确转换为 BF16 的裁剪值 6.91。比较 Z 时仅忽略各块的无效填充行。
这组用例增加了三个 block，耗时应在同一模式内比较。

---

## 5. 阶段 3 四池联调（① D + ② W + ③ G + ④ S，Mock Free）

### 5.1 CPU 多线程四池联调（`-O2` / `ASan+UBSan` / `TSan`）

```bash
g++ -std=c++20 -O2 -pthread -Wall -Wextra -Werror -Ideep_gemm/include \
  tests/megamoe_pooled/test_dwgs_cpu.cpp -o /tmp/test_dwgs_cpu && /tmp/test_dwgs_cpu

g++ -std=c++20 -O1 -g -pthread -fsanitize=address,undefined -Wall -Wextra -Werror -Ideep_gemm/include \
  tests/megamoe_pooled/test_dwgs_cpu.cpp -o /tmp/test_dwgs_asan && /tmp/test_dwgs_asan

g++ -std=c++20 -O1 -g -pthread -fsanitize=thread -Wno-tsan -Wall -Wextra -Werror -Ideep_gemm/include \
  tests/megamoe_pooled/test_dwgs_cpu.cpp -o /tmp/test_dwgs_tsan && /tmp/test_dwgs_tsan
```

### 5.2 Ascend A5 单卡四池实核联调（`dav-3510` + CANN 9.3.0）

> 注意：引入 Dispatch 的 SIMT VF 后，**不要**传 `--cce-disable-vf-stack-reserved-ubuf`，保持默认 UB 栈预留即可让 `D + W + G + S` 统一编译通过。

```bash
export CCC_OVERRIDE_OPTIONS=+-U__cpp_concepts
bisheng -O2 --npu-arch=dav-3510 --cce-aicore-only \
  -mllvm -enable-hiipu-vf-loop-unroll \
  -mllvm -cce-aicore-dcpreload-args=false \
  -Wno-deprecated-declarations -std=c++20 \
  -Ideep_gemm/include -I"${ASCEND_HOME_PATH}/aarch64-linux/asc/include/adv_api" \
  -c tests/megamoe_pooled/dwgs_stage3_npu.asc -o /tmp/dwgs_stage3_npu.rel.o

ld.lld -m aicorelinux -Ttext 0 --no-mmap-output-file \
  /tmp/dwgs_stage3_npu.rel.o -o /tmp/dwgs_stage3_npu.o

g++ -std=c++20 -O2 -Ideep_gemm/include -I"${ASCEND_HOME_PATH}/include" \
  tests/megamoe_pooled/dwgs_stage3_npu_host.cpp \
  -L"${ASCEND_HOME_PATH}/lib64" -lascendcl -o /tmp/dwgs_stage3_npu_host

/tmp/dwgs_stage3_npu_host /tmp/dwgs_stage3_npu.o <idle_dev_id> all
```

---

## 6. 阶段 4 全五池完整算子联调（① D + ② W + ③ G + ④ S + ⑤ C，零 Mock）

### 6.1 CPU 多线程五池端到端联调（`-O2` / `ASan+UBSan` / `TSan`）

```bash
g++ -std=c++20 -O2 -pthread -Wall -Wextra -Werror -Ideep_gemm/include \
  tests/megamoe_pooled/test_full5_cpu.cpp -o /tmp/test_full5_cpu && /tmp/test_full5_cpu

g++ -std=c++20 -O1 -g -pthread -fsanitize=address,undefined -Wall -Wextra -Werror -Ideep_gemm/include \
  tests/megamoe_pooled/test_full5_cpu.cpp -o /tmp/test_full5_asan && /tmp/test_full5_asan

g++ -std=c++20 -O1 -g -pthread -fsanitize=thread -Wno-tsan -Wall -Wextra -Werror -Ideep_gemm/include \
  tests/megamoe_pooled/test_full5_cpu.cpp -o /tmp/test_full5_tsan && /tmp/test_full5_tsan
```

覆盖项：
- README §6 示例 #1/#2 端到端 `X -> Y` 输出校验与五池 `End == epoch` 收敛；
- `B=1` 由真实 Combine 驱动的 `Free` 环形复用、`L=7`、`F=2`、BF16+FP32+RMSNorm、多 epoch (`7 -> 12 -> 19`) 复用；
- `R=4` 多 rank（含空 rank `T=0`）全五池端到端 `output_y` 校验；
- 2-rank 全五池 pre-`DEnd` Abort 广播与干净退出（`DEnd=WEnd=SEnd=GEnd=CEnd=0`）。

### 6.2 Ascend A5 96 核全五池实核联调与基准（`32G + 16W + 16D + 16S + 16C`，`dav-3510` + CANN 9.3.0）

```bash
export CCC_OVERRIDE_OPTIONS=+-U__cpp_concepts
bisheng -O2 --npu-arch=dav-3510 --cce-aicore-only \
  -mllvm -enable-hiipu-vf-loop-unroll \
  -mllvm -cce-aicore-dcpreload-args=false \
  -Wno-deprecated-declarations -std=c++20 \
  -Ideep_gemm/include -I"${TILEXR_INCLUDE_DIR}" \
  -I"${ASCEND_HOME_PATH}/aarch64-linux/asc/include/adv_api" \
  -c tests/megamoe_pooled/full5_stage4_npu.asc -o /tmp/full5_stage4_npu.rel.o

ld.lld -m aicorelinux -Ttext 0 --no-mmap-output-file \
  /tmp/full5_stage4_npu.rel.o -o /tmp/full5_stage4_npu.o

g++ -std=c++20 -O2 -Ideep_gemm/include -I"${ASCEND_HOME_PATH}/include" \
  tests/megamoe_pooled/full5_stage4_npu_host.cpp \
  -L"${ASCEND_HOME_PATH}/lib64" -lascendcl -o /tmp/full5_stage4_npu_host

/tmp/full5_stage4_npu_host /tmp/full5_stage4_npu.o <idle_dev_id> all
```

### 6.3 Ascend A5 实机实测记录（`a5-31221` NPU 7 / CANN `9.3.0.P257` / `dav-3510`）

| 阶段 / 场景 | 核分配 | Cold L2 (256 MiB) mean | p50 | Hot L2 mean | 功能 / 精度 |
|---|---|---:|---:|---:|---|
| Stage 3 (`D+W+G+S`) `BS=256 L=6 F=1` | `32G+16W+12D+18S` | `314.07 us` | `313.50 us` | `317.84 us` | 5/5 PASS (`max_rel=0.00633`) |
| Stage 3 (`D+W+G+S`) `BS=1024 L=6 F=0` | `32G+16W+16D+18S` | `679.69 us` | `679.63 us` | `681.87 us` | 5/5 PASS |
| Stage 3 (`D+W+G+S`) `BS=1024 L=6 F=1` | `32G+16W+16D+18S` | `729.43 us` | `729.40 us` | `732.97 us` | 5/5 PASS |
| Stage 4 (`D+W+G+S+C`) `BS=256 L=6 F=1 B=16` | `32G+16W+16D+16S+16C` (96c) | `388.72 us` | `390.56 us` | `392.70 us` | 5/5 PASS (`max_rel=0.00762`) |
| Stage 4 (`D+W+G+S+C`) `BS=1024 L=6 F=0 B=52` | `32G+16W+16D+16S+16C` (96c) | `887.38 us` | `886.65 us` | `891.04 us` | 5/5 PASS |
| Stage 4 (`D+W+G+S+C`) `BS=1024 L=6 F=1 B=60` | `32G+16W+16D+16S+16C` (96c) | `1045.63 us` | `1044.16 us` | `1047.66 us` | 5/5 PASS |
| Stage 4 (`D+W+G+S+C`) `BS=1024 L=6 F=1 B=16 ring` | `32G+16W+16D+16S+16C` (96c) | `1323.04 us` | `1328.25 us` | `1326.50 us` | 5/5 PASS |

### 6.4 多卡 / 多机全五池分布式测试（EP8 / EP16 / EP32 / EP64 / ... / EP256）

原生多机构建、启动器、32P/64P 启动命令及 `a5-31221` 实测记录见 [FULL5_DISTRIBUTED.md](FULL5_DISTRIBUTED.md)：

```bash
# 构建全五池核函数 + 硬件时钟对齐 + 原生 TileXR Host Runner
bash tests/megamoe_pooled/run_full5_distributed.sh build

# 4 机 32P (E=384, L=12) / 8 机 64P (E=384, L=6) 启动器
python3 tests/megamoe_pooled/run_full5_distributed.py --nnodes 4 --node-rank "$NODE_RANK" \
  --master-addr "<MASTER_IP>" --tokens 1024 --local-experts 12 --shared 1 --cold-l2 1
```


