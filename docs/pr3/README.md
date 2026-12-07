# PR3：使用 TileXR 通信域运行 MegaMoE

本指南用于双机各8卡、EP16的实验路径：TileXR负责通信域、peer-memory注册和SQ/CQ，DeepGEMM运行迁移的URMA WRITE Dispatch、GMM及Combine。建议先运行关闭打点和时钟对齐的BS32 `full`，确认正确性和收尾后再开启其他能力。

完整支持范围见[能力矩阵](../megamoe-capabilities.md)，实现和正确性口径见[TileXR Dispatch说明](../tilexr-dispatch.md)。本路径不修改PR2和TileXR PR268的稳定子模块固定。

## 依赖与准备

- 两台Ascend950/A5主机，各使用设备0–7；当前仅支持EP16、LL1、BF16。两端须有相互可达的SSH、控制网络及可用的跨机UDMA链路。
- 两端准备兼容的CANN 9.3开发环境、驱动、Python、PyTorch和torch_npu。Host扩展构建需要支持C++20和`<format>`的编译器、pybind11及Deep-JIT所需的elfutils开发文件。
- 使用匹配的[TileXR PR268](https://github.com/LingquLab/TileXR/pull/268)源码和通信库；本轮部署沿用固定源码`365cb557d05ffa9d94e5d04b41596d08a3df0385`。适配镜像了内部通信布局，不保证任意TileXR版本兼容。
- DeepGEMM包声明了TileLang依赖，`import deep_gemm`会加载HC prenorm的TileLang实现；即使不跑baseline，也需要兼容的TileLang Ascend包。本路径的融合kernel使用Ascend C＋Deep-JIT，TileXR通信域本身不要求TileLang。
- 正式启动前确认16卡空闲，并取得两端约定的设备资源锁；不终止其他任务。已有匹配环境的官方HCCL Test资格记录应复用，不能将其他机器上的通过当成本机资格。

在Linux构建主机准备源码，以下命令均为Bash。`WORK`使用双机可访问的实验目录；使用非共享盘时，须向另一端同步源码、安装目录和环境文件，并保持绝对路径一致。

```bash
WORK=/mnt/weight/c00996840/ai/tmp/tilexr-pr3-a531-20261207
mkdir -p "$WORK"
git clone https://github.com/LingquLab/DeepGEMM-Ascend.git "$WORK/DeepGEMM-Ascend"
git -C "$WORK/DeepGEMM-Ascend" fetch origin pull/3/head
git -C "$WORK/DeepGEMM-Ascend" checkout --detach FETCH_HEAD
git -C "$WORK/DeepGEMM-Ascend" submodule update --init third-party/deep-jit third-party/magic_enum

git clone https://github.com/LingquLab/TileXR.git "$WORK/TileXR"
git -C "$WORK/TileXR" fetch origin pull/268/head
git -C "$WORK/TileXR" checkout 365cb557d05ffa9d94e5d04b41596d08a3df0385
git -C "$WORK/TileXR" submodule update --init 3rdparty/spdlog
```

创建`$WORK/env.sh`，在两端分别校验其中的路径。它只配置工具链、库和缓存，timer/clock等功能仍由命令行开关控制：

```bash
# env.sh示例；替换为两端实际可用的CANN和Python环境。
source /opt/dsv41/cann93/cann-9.3.0.P257/set_env.sh
export PATH=/root/miniconda3/envs/lbx/bin:$PATH
export LD_LIBRARY_PATH=/mnt/weight/c00996840/ai/tmp/tilexr-pr3-a531-20261207/install/lib64:$ASCEND_HOME_PATH/tools/hcc/aarch64-target-linux-gnu/lib64:$ASCEND_HOME_PATH/lib64:/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:/root/miniconda3/envs/lbx/lib
export OMP_NUM_THREADS=1
export USE_LIBUV=0
export MAX_JOBS=2
```

构建TileXR核心通信库即可，不需要启用TileRelay、MoonEP或普通MegaMoE离线adapter：

```bash
source "$WORK/env.sh"
cmake -S "$WORK/TileXR" -B "$WORK/build" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$WORK/install" \
  -DTILEXR_BUILD_UNITEST=OFF -DTILEXR_BUILD_EP=OFF \
  -DTILEXR_BUILD_MEGA_MOE=OFF -DBUILD_TESTING=OFF
cmake --build "$WORK/build" -j4
cmake --install "$WORK/build"

REPO="$WORK/DeepGEMM-Ascend"
PYTHON=/root/miniconda3/envs/lbx/bin/python3
bash "$REPO/scripts/package_megamoe_run.sh" \
  "$REPO" "$(git -C "$REPO" rev-parse HEAD)" "$PYTHON"
```

如Host编译器缺少`<format>`，应在环境文件中指定具备完整C++20标准库的`CXX`，并配置该工具链与elfutils的头文件/链接路径；不要直接复用另一台主机上不存在的工具链绝对路径。

## 首次运行：full、URMA Dispatch＋URMA Combine

在node0（a5-31-22）运行统一launcher。第一台主机就是本地node0，因此必须从该主机执行；两端应能使用launcher传入的地址相互连接。可以先在`--hosts`中使用可解析的名称，也可改为各自可达的IP。

```bash
WORK=/mnt/weight/c00996840/ai/tmp/tilexr-pr3-a531-20261207
REPO="$WORK/DeepGEMM-Ascend"
PYTHON=/root/miniconda3/envs/lbx/bin/python3
source "$WORK/env.sh"
mkdir -p "$WORK/a5/full"
cd "$WORK/a5/full"
set -o pipefail
bash "$REPO/scripts/launch_megamoe_ep64.sh" \
  --hosts a5-31-22 a5-31-23 --num-processes 8 \
  --repo "$REPO" --env-file "$WORK/env.sh" --python "$PYTHON" \
  --comm-backend tilexr --dispatch-urma-write --op-mode full \
  --tilexr-source "$WORK/TileXR" --tilexr-install "$WORK/install" \
  --tilexr-domain 60 --tilexr-rounds 3 \
  --num-tokens 32 --routing balanced --LL 1 \
  --combine-policy urma-v0 --timer 0 --clock-align 0 \
  --port 59122 --timeout 900 2>&1 | tee launcher.log
```

脚本名包含`ep64`，但实际world size由主机数×每机进程数确定，这里是16p。launcher固定H5120/I2304、E384/topk6/shared1；`--num-tokens`表示每rank token数。

`--combine-policy auto`保留原有形状策略，EP16会选择MTE；测试URMA Combine须显式传`urma-v0`。两种策略的Dispatch均为迁移的URMA Dispatch，不能把auto的成功描述为URMA Combine已通过。

## 切换模式和打点

| `--op-mode` | 被测阶段 |
| --- | --- |
| `dispatch` | 仅Dispatch |
| `combine` | 仅Combine |
| `no-combine` | Dispatch＋GMM |
| `no-dispatch` | GMM＋Combine |
| `dispatch-combine` | Dispatch＋Combine |
| `full` | Dispatch＋GMM＋Combine |

裁剪模式在被测区间外准备参考数据、恢复工作区及核对结果；纯通信模式模拟专家输出，不代表真实GMM计算。大BS裁剪模式须满足ring容量，不能直接将full的大BS通过范围推广过去。

在首次命令上按需修改或追加以下独立开关，默认均关闭：

| 参数 | 用途与边界 |
| --- | --- |
| `--timer 1` | 原生v4 GM逐事件timer；默认10次预热后导出第11次CSV/Perfetto JSON。部分poll细分槽未移植，非旧kernel逐事件等价测量 |
| `--clock-align 1 --align-mode at-first` | 借用TileXR尾部mailbox校准并定时放行；Gloo仅交换CPU控制数据，不新建HCCL域 |
| `--clock-align-lead-us 200000` | 放行提前量，范围1000～10000000us；不会自动重试错过deadline的调用 |
| `--dispatch-phase-trace` | 额外设备阶段NPY/JSON；与timer缓冲区独立，可同时开启 |
| `--measure-timer` | 额外10次预热＋30轮正式stream-event采样，导出逐轮rank极差和最慢rank分布；不是task PMU |
| `--measure-combine` | 仅full/no-dispatch，要求timer1及measure-timer；原生GM包络包含等待与流水重叠，不是纯传输时间 |

`at-first/every`都只在选中融合launch前执行对齐，不提供kernel内部阶段屏障。`--profile-timer`、msprof kernel CSV、EP32/64和6/6+2端点选择尚不支持。裁剪模式的新timer/clock组合存在未测试与未通过项，开启前请查能力矩阵。

## 日志、结果与通过条件

launcher在当前目录创建带唯一后缀的`megamoe_ep16_timer*`目录，包含打包日志、各node日志、rank结果及`tilexr_summary.json`；正式采样另有`tilexr_distributions.json`，timer和phase产物位于各node/case子目录。远端stage位于源码的`.megamoe-runs/`，日志与结果回收后再做清理。

至少同时确认：launcher退出0、16rank齐全、正确性验证通过、开启的trace完整，并在两端检查本轮worker退出与设备占用。仅看到通信域初始化成功、Host构建成功或单个rank输出，均不表示算子已跑通。

## a5-31-22/23部署记录

2026-12-07，候选`df91146`：a5-31-23可SSH连接、设备0–7无运行进程，Python3.12／torch2.10.0+cpu／torch_npu2.10.0.post7／TileLang0.1.15导入通过；使用CANN9.3.0.P257构建独立TileXR通信库及PR3 Host扩展成功，打包快照的`deep_gemm`导入和`libtile-comm.so`动态加载均退出0。未修改所引用的既有Python环境。

实验目录为上述`WORK`；`$WORK/TileXR`软链接到已有固定源码归档`/mnt/weight/c00996840/ai/tmp/tilexr-pr268-pr1-20261207/source`。部署使用独立`env.sh`、Host编译器wrapper、`install/`和`code/`，不覆盖此前a5-8的部署目录。构建日志为`tilexr-build.log`、`deepgemm-build.log`，准备回执为`prepare-result.json`；目录实际分配约67.5MiB，共享盘剩余约283.7TiB（准备回执时快照）。

a5-31-22（177.31.22.1）直连曾短暂返回主机名`rack08os2`，但后续检查再次断连；直连及经a5-jump、a5-31-23跳转的其他尝试均超时，23号到22号的三次有界重试也超时。**本机对的16p尚未启动、尚未验证通过**。此前a5-8双机的功能与计时结果仅证明能力矩阵中列明的环境，不能代替本次验证。SSH稳定恢复后还需核对22号的CANN/Python路径、双向连接、16卡实时占用和资源锁，随后执行上述full命令；本次Host构建成功不代表设备JIT或跨机通信通过。

[准备回执](../megamoe/results/tilexr-a531-prepare.json)保留候选、快照、构建/导入状态与空间占用；本次仅完成Host准备，无本轮NPU worker或持有中的设备锁。入口相关12项CPU检查及launcher `--help`检查通过。
