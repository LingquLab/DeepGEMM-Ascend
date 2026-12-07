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
