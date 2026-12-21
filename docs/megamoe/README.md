# MegaMoE 构建、运行与排障

本指南用于在 Ascend 950/A5 上运行 DeepGEMM MegaMoE，先完成小范围功能校验，再按需启用通信阶段或计时。使用原生 HCCL 通信域，或由 TileXR 提供 peer-memory、Host bootstrap 和 URMA 队列；计算与阶段 kernel 均来自本仓。

以下命令在 Linux 测试主机的 Bash 中执行。模型接入和 POD wheel 另见 [POD 指南](../megamoe-pod-inference.md)；模式与限制见[能力说明](../megamoe-capabilities.md)。

## 1. 准备匹配的源码与环境

使用包含本 PR 适配的当前 checkout。`tilexr/main` 是集成目标；PR 尚未合入时，可检出 PR1 源分支 `codex/megamoe-comm-step-align`。所有节点记录并使用相同 DeepGEMM 提交、Host 扩展、JIT 头文件及 Python 包。

- 需要 CANN 9.2.2+（`batched_syrk` 为可选，需 CANN 9.3+ 提供 `aclnnop/aclnn_gemm_syrk.h`）、torch/torch_npu、GCC 12+（自带 C++20 `<format>` 与 `elfutils/libdwfl.h` 编译期兼容层；GCC 13+ 优先使用标准库 `<format>`），以及 Deep-JIT 的构建依赖。已用 Python 3.11/3.12、torch/torch_npu 2.12 以及 CANN 9.2.2 / CANN 9.3 P257 做过功能抽样；版本名相同仍需核对实际加载库。
- 本仓源码测试使用 `import deep_gemm`；POD wheel 使用 `deep_gemm_pod`，按 POD 指南接入模型，不混用两套包的安装方式。
- 源码包导入不再强依赖 TileLang（仅调用 `tf32_hc_prenorm_gemm` 或非 `--skip-baseline` 对比时才需要）。原生 `full` 的 DeepEP 独立参考还需要提供 `EPBuffer` 的 DeepEP-Ascend；仅装同名 `deep_ep` 包不代表接口兼容。
- TileXR 路径使用 [TileXR main](https://github.com/LingquLab/TileXR/tree/main) 的核心 SDK，不依赖 PR268 或独立 MegaMoE adapter。只需提供安装目录 `--tilexr-install`，JIT 从其 `include/` 读取 Device API；`--tilexr-source` 仅为旧命令兼容保留。当前验证基线为合入 PR279 后的 [main `2fc73dd`](https://github.com/LingquLab/TileXR/commit/2fc73dd7092f50abd35ef29c0dab6368c7768152)。升级 SDK 后重新核对 Host 接口与布局，不能只替换一个动态库。

在任务专属 checkout 中准备开发构建。`develop.sh` 会重建该 checkout 的 `build/` 和 `dist/`：

```bash
cd /path/to/DeepGEMM-Ascend
git rev-parse HEAD
git submodule update --init --recursive -- third-party/deep-jit third-party/magic_enum
source /path/to/cann/set_env.sh
bash develop.sh
python3 -c 'import deep_gemm; print(deep_gemm.__file__, deep_gemm._C.__file__)'
```

TileXR 只需构建核心通信库，单独的 MegaMoE 离线 adapter 不是此入口的依赖：

```bash
source /path/to/cann/set_env.sh
cmake -S /path/to/TileXR -B /path/to/sdk-build \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/path/to/sdk-install \
  -DCMAKE_INSTALL_LIBDIR=lib64 -DTILEXR_BUILD_UNITEST=OFF \
  -DTILEXR_BUILD_EP=OFF -DTILEXR_BUILD_COLLECTIVES=OFF \
  -DTILEXR_BUILD_DIAGNOSTICS=OFF -DBUILD_TESTING=OFF
cmake --build /path/to/sdk-build -j4
cmake --install /path/to/sdk-build
```

两端各自加载完整 CANN 环境，保留驱动库路径，并补充 SDK 的 `lib64`。核对 `ASCEND_HOME_PATH`、`ASCEND_AICPU_PATH`、`libhccl.so`、`libhcomm.so`、`libra.so`、`libtsdclient.so` 及配套 `libccl_kernel.so` 的实际路径和 SHA256。不要将链接用的 `devlib` 加入运行时库搜索路径。

## 2. 准备设备、网络和结果目录

当前 MegaMoE 统一入口要求每机8个 rank；单机8P或双机16P可作为起点。TileXR 核心库的双机两卡初始化用例不等价于 MegaMoE 支持每机一卡或四卡。

先查询全部目标卡的进程占用，并取得任务约定的设备锁；查询失败不能当作空闲。各节点使用独立日志目录，启动器设置有界超时并只管理本轮 PID。通信失败后先保存首错和清理返回值，不停止其他任务，不自动 reset。

控制网络须双向可达；原生路径按实际路由设置 `HCCL_SOCKET_IFNAME`，必要时显式设置各机的 `HCCL_IF_IP`。TileXR bootstrap 使用相同的主节点地址和起始端口，端口加通信域及配置索引不能超过65535，且须避开并发任务。

URMA 需要每台机器自己的 RootInfo。默认文件不存在时，用平台已有的生成器输出到实验目录，例如：

```bash
mindcluster-tools rootinfo --output /path/to/results/rootinfo-$(hostname).json
export TILEXR_UDMA_ROOTINFO_PATH=/path/to/results/rootinfo-$(hostname).json
```

这属于 SDK 必需的路径配置。检查所有选定 device 能映射到正确的 local_id、EID及请求的6口/2口宽度；不能复制另一节点的地址或虚构 EID。系统默认配置无需被覆盖。

## 3. 先跑 TileXR full MTE

两台机器分别启动一个命令，每台生成8个 worker。`WORLD_SIZE` 在这个测试入口中表示**节点数**，不是最终 rank 数。单机8P时设置为1、`RANK=0`；双机16P时两端分别设置 `RANK=0/1`。

```bash
cd /path/to/DeepGEMM-Ascend
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export WORLD_SIZE=2
export RANK=0                 # 另一节点改为1
export MASTER_ADDR='<node0-ip>'
export MASTER_PORT=26901
export LD_LIBRARY_PATH=/path/to/sdk-install/lib64:${LD_LIBRARY_PATH:-}
RESULTS=/path/to/results/mte-smoke

common=(--comm-backend tilexr --num-processes 8
  --tilexr-install /path/to/sdk-install
  --hidden 5120 --intermediate-hidden 2304 --num-experts 384
  --num-topk 6 --num-shared-experts 1 --activation-clamp 10
  --routing balanced --low-latency 1 --out-dtype bfloat16
  --tilexr-rounds 3 --clock-align 0 --align-mode at-first
  --skip-baseline --skip-prof)

python3 tests/test_mega_moe.py "${common[@]}" \
  --op-mode full --combine-policy mte --num-tokens 32 \
  --tilexr-domain 40 --samples-dir "$RESULTS/node$RANK"
```

两端参数须一致，只改变节点序号及节点专属路径。该入口通过 `megamoe_tilexr_dispatch.test` 使用 `RankInfo` 和同域 Host bootstrap，不创建 HCCL/Gloo 进程组；不要在外层脚本额外预热 HCCL 或加 HCCL barrier。三轮按seed0、seed1、seed0检查有限输出、重复性和专家计数，不等价于完整独立数学参考。

## 4. 再启用 URMA 或单独阶段

前一项在全部节点正常退出后，更换结果目录并同步启动下一项。下例继续使用上一节的 `common`：

```bash
# 双机16P：MTE Dispatch + URMA6 Combine。
RESULTS=/path/to/results/urma-full
python3 tests/test_mega_moe.py "${common[@]}" \
  --op-mode full --combine-policy urma-v0 --urma-ports 6 --num-tokens 512 \
  --tilexr-domain 60 --samples-dir "$RESULTS/node$RANK"

# 仅 Dispatch，MTE。
RESULTS=/path/to/results/dispatch
python3 tests/test_mega_moe.py "${common[@]}" \
  --op-mode dispatch --combine-policy mte --num-tokens 128 \
  --tilexr-domain 80 --samples-dir "$RESULTS/node$RANK"

# 仅 Combine，EP16 的 auto 端口策略选择6口。
RESULTS=/path/to/results/combine
python3 tests/test_mega_moe.py "${common[@]}" \
  --op-mode combine --combine-policy urma-v0 --num-tokens 128 \
  --tilexr-domain 100 --samples-dir "$RESULTS/node$RANK"
```

显式 `--urma-ports 6/6+2` 目前只被 CLI 的 `full/no-dispatch` 接受；不能直接复制到 `combine` 子阶段命令。EP8 的 TileXR Combine 使用 MTE，当前 URMA Combine 端口入口要求跨机且world大于8。full URMA 还会比较同一 TileXR 域中的 MTE Combine参考和发送行数。

七种融合阶段、纯通信模拟输入及冻结重放的含义见[阶段与排障说明](../tilexr-dispatch.md)。Dispatch 使用本仓 MTE 实现；URMA 仅用于 Combine。

## 5. 原生路径与 CLI 同名模式

原生 full 保留 HCCL communicator、对称内存注册及原生通信 API。准备兼容的 DeepEP 独立参考后，两机按同样的 `WORLD_SIZE/RANK/MASTER_*` 设置执行：

```bash
cd /path/to/DeepGEMM-Ascend
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python3 tests/test_mega_moe.py \
  --comm-backend hccl --num-processes 8 \
  --hidden 5120 --intermediate-hidden 2304 --num-experts 384 \
  --num-topk 6 --num-shared-experts 1 --activation-clamp 10 \
  --routing balanced --low-latency 1 --out-dtype bfloat16 \
  --op-mode full --combine-policy mte --num-tokens 32 \
  --num-correctness-tests 3 --clock-align 0 --skip-prof \
  --samples-dir /path/to/results/native-full/node$RANK
```

改为 full URMA 时使用 `--combine-policy urma-v0 --urma-ports 6 --num-tokens 512`。不能用 `--skip-baseline` 后没有执行独立正确性检查的日志，替代原生 full 数值验收。

**原生 CLI 的 `dispatch/combine/dispatch-combine/baseline` 仍是 DeepEP 分步路径。** 原生融合裁剪的 Dispatch/Combine 校验使用 [`NativeDomain`](../../tests/megamoe_domains.py) 与 [`run_mode`](../../tests/megamoe_tilexr_modes.py)；它们也用于阶段调试，但不能只将上一节命令的后端改成 `hccl` 就声称运行了原生融合裁剪。

## 6. 收集与判断结果

保留每rank结果、完整参数、源码/Host扩展/SDK哈希、CANN库路径和退出状态。逐rank检查配置数量、所有轮次的正确性、实际通信策略、控制后端及域销毁；单条 `PASS` 或进程退出不能替代全部检查。

TileXR 七模式记录通常写为 `rankXXXX_tilexr_dispatch.json`。full检查输出、重复性和计数；裁剪模式应记录实际阶段与 `correctness=PASS`。内存已释放或卡空闲只是收尾证据的一部分，还要保留注销、通信域及进程组清理状态。

本版本已对8P/16P做过有限功能抽样，具体边界见[能力说明](../megamoe-capabilities.md)。本目录只保留运行与排障指南，不提供历史性能基线。新实验的结果写入实验目录，切勿用旧版本、不同控制通信或不同准备窗口的数据直接计算加速比。

## 7. 快速定位失败

| 首个失败边界 | 优先核对 |
| --- | --- |
| `import deep_gemm` 或 Host 扩展加载失败 | Python ABI、torch/torch_npu、C++标准库、实际 `_C` 路径与源码提交 |
| TileXR 初始化 `-7` 且缺少 Bind/Unbind | 核对实际SDK与CANN库。main自PR279起移除UDMA未使用接口的加载依赖；更早的SDK可能因此返回-7，应更新并重新核验 |
| `RaInit=328002` | 同进程 RA 已有 owner；独立 TileXR 不应先运行 HCCL，共存场景才显式配置SDK的RA附着模式 |
| RootInfo/EID/端口选择失败 | 节点自己的文件、device映射、拓扑、6口/2口选择和SDK实际读取路径 |
| HCCL/AICPU `RunAicpuEpMemTableInit` 失败 | 完整CANN环境、AICPU包及实际库匹配；保存首个plog，不只延长超时或盲目重试 |
| 仅裁剪模式错误 | 当前bank、sentinel、shared输出视图、退休计数和准备/重放边界 |
| Host bootstrap 超时 | 各rank调用顺序/字节宽度、首个异常rank、地址/端口与SDK清理状态 |

HCCL前置故障时可先独立验证TileXR，计算kernel不变；这不证明原生路径或HCCL共存通过，也不排除基础运行时使用AICPU。SDK内部接口、控制顺序及kernel来源的进一步检查见[排障说明](../tilexr-dispatch.md)。
