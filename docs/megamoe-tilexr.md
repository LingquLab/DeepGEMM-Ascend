# 使用 TileXR 通信域测试完整 MegaMoE

`scripts/launch_megamoe_ep64.sh --comm-backend tilexr` 使用 TileXR 创建通信域、分配并映射 peer-memory，然后通过 TileXR Host adapter 启动 DeepGEMM 完整离线 fused kernel。包含 routed dispatch/pull、Linear1、SwiGLU、Linear2、combine 以及 shared expert 计算。Gloo 仅承担 CPU barrier 和独立路由计数校验，不传输算子的输入、权重或输出。

默认 `--comm-backend hccl` 保留原测试行为。TileXR 路径不构造 `deep_gemm.SymmBuffer` 或 DeepEP baseline，也不初始化 HCCL process group。当前支持 BF16、MTE peer-memory、LL 0/1；timer、clock、RMSNorm、no-dispatch 和 URMA 组合显式拒绝，不能将其结果解释为这些能力已验证。

## 准备

所有节点需要一致的 DeepGEMM 候选、Python/CANN 环境、TileXR 源码和安装路径。使用 TileXR PR268 的适配器，将 `3rdparty/deepgemm-ascend` 切到本 PR 所基于的 PR1 分支 `codex/megamoe-comm-step-align`，并固定提交。默认参数对应 `examples/mega_moe/ep16_variants.json` 的六档生产形状：EP16、H/I=5120/2304、E=384、top-k=6、shared=1、BF16、LL=1。

```bash
# 在 TileXR 源码目录执行；CANN 环境已加载。
git -C 3rdparty/deepgemm-ascend fetch origin codex/megamoe-comm-step-align
git -C 3rdparty/deepgemm-ascend checkout c1b661a189ce4d8fdd9d7ad542db71b13a30dea5
cmake -S . -B build-megamoe \
  -DCMAKE_INSTALL_PREFIX="$PWD/install-megamoe" \
  -DTILEXR_BUILD_UNITEST=OFF -DBUILD_TESTING=OFF \
  -DTILEXR_BUILD_MEGA_MOE=ON \
  -DTILEXR_MEGA_MOE_VARIANTS="$PWD/examples/mega_moe/ep16_variants.json"
cmake --build build-megamoe -j4
cmake --install build-megamoe
```

测试会核对安装 manifest 的全部 DeepGEMM include 哈希、每个形状及 ELF SHA256。旧安装或缺少配置时立即失败；更换 kernel 头文件后必须重建。工具链需要兼容头时，显式传入 TileXR 的 `TILEXR_MEGA_MOE_COMPILER_INCLUDES`，不要修改系统头文件。

## 双机16p入口

以下为 Linux 测试主机上的命令。先确认两机设备0–7均空闲，首节点在本地执行；两机SSH及共享或同步后的绝对路径必须可用。

```bash
bash scripts/launch_megamoe_ep64.sh \
  --comm-backend tilexr \
  --hosts "$NODE0_IP" "$NODE1_IP" --num-processes 8 \
  --repo "$PWD" --env-file "$RUN_ENV" --python "$WORKER_PYTHON" \
  --tilexr-source "$TILEXR_SOURCE" --tilexr-install "$TILEXR_INSTALL" \
  --tilexr-domain 40 --tilexr-rounds 3 \
  --op-mode full --combine-policy mte --LL 1 \
  --timer 0 --clock-align 0 --timeout 900
```

`--tilexr-source/install` 为绝对路径。`--tilexr-domain` 默认40，每档配置递增；bootstrap 使用首节点地址和 `--port + domain`，端口不能冲突或超过65535。原 runner 负责固定候选打包、构建扩展、分发和有界启动。本模式不经过只允许原生后端的已部署 `/opt/deepgemm-ep64` wrapper。

## 结果与验证边界

每个 rank 输出 `nodeXX/rankXXXX_tilexr.json`，总控汇总为 `tilexr_summary.json`。默认六档、每档三轮，种子按0/1/0变化，检查整个输出有限值、同输入重复结果与原有 `check_output` 容差一致、跨 rank 独立统计的累计 expert 计数，以及 adapter 同步和销毁成功。日志保存在同一运行目录。

这是一项完整算子流程和复用验证，**不是独立数值参考或性能测量**；结果明确记录 `numerical_reference=false`。不得把重复一致性描述为独立数学正确性，也不能将本模式的 `--timer 0` 理解为原后端的30轮 PMU 采样。独立数学正确性应另外运行 TileXR 的对角权重解析用例；正式性能测试需要单独定义测量边界。

## 已完成的双机16p验证

当前PR2已rebase到PR1最新提交 `727d369c4f47727694b3af98afc8296c82044e9b`，保留原生HCCL SymmBuffer首次分配前的预热修正。TileXR分支不构造该SymmBuffer；kernel头文件、C++扩展及权重转换函数未变化。rebase后CPU契约、原分步和no-dispatch/HCCL预热顺序回归通过，未为这次仅涉及原生HCCL构造路径的同步重复运行NPU；下文保留实际执行候选与证据。

实测候选为 `7a9f0819d065fe1f2aa6f5e0350e8c81eb53a761`，基于 PR1 的 `c1b661a189ce4d8fdd9d7ad542db71b13a30dea5`。使用蓝区 `a5-8-24` 与 `a5-8-27`，每机设备0–7，Ascend950DT、CANN 9.3、Python 3.12、torch 2.12.0+cpu、torch_npu 2.12.0.post2。TileXR 从 PR268 的 `cf134137aee4a939c26b5d60aa4cb4ac647bf9c2` 适配，子模块固定 PR1；解析测试扩展支持16p，设备端计算与通信 kernel 未改写。

| 验证 | 配置 | 结果 |
| --- | --- | --- |
| 独立解析参考 | H/I=512/512，E=32，top-k=2，shared=0，LL=0/1；每rank tokens=0/1/17/257及rank0空输入；各连续3轮 | 16个rank结果文件，160项rank用例、480次rank launch，输出零容差及累计expert计数全部通过；两端退出0 |
| 原脚本完整流程 | H/I=5120/2304，E=384，top-k=6，shared=1，BF16，LL=1，balanced，clamp=10；BS32/64/128/256/512/1024，各3轮 | 96项rank用例、288次rank launch；整个输出有限值、同输入重复一致性及独立expert计数全部通过；入口退出0 |
| 生命周期与资源 | TileXR adapter同步、plan销毁、communicator销毁；标准双机锁 | 正常完成，无强杀；16卡前后均空闲，无本轮残留PID，两机锁均已释放并确认可获取 |

生产测试通过原 `scripts/launch_megamoe_ep64.sh --comm-backend tilexr --op-mode full --combine-policy mte --LL 1 --timer 0 --clock-align 0` 执行，`--tilexr-domain 40 --tilexr-rounds 3`。未运行HCCL或DeepEP数值对照，未做64p或性能测量。解析用例的数学正确性不扩大为生产shared配置的独立数值参考结论。

证据保存在两机可见的实验目录 `/mnt/weight/c00996840/ai/tmp/tilexr-pr268-pr1-20261207`：

- `verified-result.json`：候选、两阶段计数、退出与前后查摘要。
- `run16-20261207-110750/summary.json`：标准锁内的预检、退出和后查。
- `run16-20261207-110750/analytic.rank*.json`：16个解析参考结果。
- `run16-20261207-110750/megamoe_ep16_timer0_12071108/tilexr_summary.json`：六档生产96项rank结果。
- 同一试验目录下的两端analytic日志、`production.log`和`node00.log`/`node01.log`保留实际入口及通信初始化记录。

离线安装manifest固定PR1 revision，全部include SHA256为 `02e2cbd5f9a3f3bcdcab9e0829df6dcadb2aedc68e542a4fafc0f399cb55daab`；每个ELF另有SHA256。结果回收时实验目录分配247820 KiB，其中本轮试验1616 KiB；共享盘剩余311934830510080 B，按共享目录统计一次。
