# Pooled Combine 绿区连接与 EP16 测试交接

## 当前 V8 收敛代码

当前 Combine 固定 R3 + F1 + S6、WQE32，已移除 V0–V9 实验开关和 B4/M2。
两端加载下文 CANN/SDK 后，使用 `run_combine_profile.py build/run --mode plain|light|full`；
完整命令见 [当前测试说明](../../tests/megamoe_pooled/COMBINE_DISTRIBUTED.md#普通轻量和完整采集入口)。
普通版 30/10、D6/D5 13/3，继续逐轮校准、原生校验及逐轮 rank 最大值统计。
占用检查与 PID 监控已接入本地 profiler，原始观测保存在 `occupancy.json`；无效采样
需两端协调重测。低层启动器仍可用于其他 Shape 和规模。

以下固定版本的实验脚本和历史结果保留其原始提交语义。旧 wrapper 依赖已删除的
版本表和六开关 manifest，不能直接调用当前 profiler；复现 V0–V9 应使用 `0e5cfd6`。

2026-12-21，准确提交 `b45a6f4` 已在 `.61/.62` 完成两端 plain 重编及 30/10
性能验证：P50 **189.2425 us**、Mean **189.3624 us**、P95 **190.743 us**。
480 rank-round 校验通过；内置占用监控的 624 次设备观测无额外 PID、未知
状态或监控错误。首次性能请求在 PRELAUNCH 因占用查询不确定被拒绝，没有
启动 NPU；只读诊断和重新检查空闲后，iteration 2 的测量 attempt 1 接受。
本轮只测普通版，历史 V8 的 189.557 us 仍属于 `378ec1b`，差值仅作历史参考。
[当前实测](../specs/megamoe-pooled/05-combine-validation.md#b45a6f4-consolidated-v8-plain-pass-2026-12-21)。

## 历史 V4 基线组合补测

准确候选 `378ec1b` 最终在 `.61/.62` 完成
V4/V8/V9/V7 四组普通版补测。每组正式 20 次，以 V4 为基线，V7 最快：
P50 **188.9135 us**，较 V4 **190.6035 us** 低 **0.89%**。V8 为
**189.557 us（−0.55%）**，V9 为 **191.923 us（+0.69%）**。
接受的性能请求为 iteration 2，四组均接受 attempt 1；全部 16 rank 正确性通过，
正常退出，无清理错误或本任务残留。1864 次设备观测未发现额外 PID 或未知状态。
最初请求取消前尚未启动 NPU，退出核查通过；没有执行 `.57/.58` 部署或测试。

固定 EP16、BS256/rank、H5120、TopK6、BF16、16 AIV、R3=1、M2=0、WQE32、
逐轮时钟同步。选择 V4（F1）、V8（F1+S6）、V9（F1+B4）、V7（三项全开），
两端使用原生 `build --variants v4 v8 v9 v7`，六个开关和对应哈希均核对一致。
普通版每组 30/10；原生汇总显式传 `--baseline v4`。本轮只跑四组普通版。
[命令说明](../../tests/megamoe_pooled/COMBINE_DISTRIBUTED.md#以-v4-为基线补测组合)。

操作层每组前等待两端设备 0–7 全部 idle，再并发调用未修改的 `run_phase`；
运行中周期查询进程，以 worker 祖先关系识别归属。额外 PID 或未知状态使该次
性能作废，随后重新等空闲。本轮实际采集没有触发作废，全部 attempt 1 接受。
周期观测不代表独占；小幅组合差值还需要独立重复确认。完整证据见
[本轮实测](../specs/megamoe-pooled/05-combine-validation.md#378ec1b-v4-v8-v9-v7-f1-combinations-pass-2026-12-21)。

## 历史 F1、S6、B4 单项对照

准确提交 `a5b9d33` 在同一对机器完成过五组及最快 V7 D6。普通 V7 P50
189.243 us，相对当批 V1 低 3.10%；D6 P50 191.1775 us。下述内容归属该历史提交。

固定 EP16、BS256/rank、H5120、TopK6、BF16、16 AIV、WQE32、逐轮时钟同步。
所有组 R3=1、M2=0；V1 关闭三个新开关，V4/V5/V6 分别仅开 F1/S6/B4，
V7 全开。两端执行原生统一 build，各自生成五套 Host/device；清单及原生输出
校验全部六项开关，两端对应二进制哈希一致。

普通版每组 30/10，D6 以 `--light v7` 自动构建，使用 13/3。
[原生命令说明](../../tests/megamoe_pooled/COMBINE_DISTRIBUTED.md#f1s6b4-单项和组合对照)。
CLI 本身不预留设备或检测并发。操作层每组前等待两端设备 0–7 全部 idle，
逐组调用未修改的 `run_phase`，期间以父子关系识别本任务 PID；额外或未知进程
使该尝试作废，等空闲后重试该组。本轮所有首次尝试被接受。原生 `summary`
仅汇总接受报告，基线为 V1，统计与独立复算一致。监控是周期观测，不代表独占。
[完整实测及限制](../specs/megamoe-pooled/05-combine-validation.md#a5b9d33-f1-s6-b4-and-fastest-v7-light-pass-2026-12-21)。

## 历史 V0 到 V3 对照

固定 EP16、BS256/rank、H5120、TopK6、BF16、16 AIV、逐轮时钟同步。
同一提交内分别使用 `(R3,M2,WQE)=(0,0,32)、(1,0,32)、(0,1,32)、(0,0,64)`。
在历史 `a1c7be3` 中两端各执行一次 `python3 tests/megamoe_pooled/run_combine_variants.py build`，生成四套产物。
普通版每组 `30/10`，最快版本以 `--light v1` 自动编译对应 D6，使用 `13/3`。
完整命令与参数见[历史 Runner 指南](https://github.com/LingquLab/DeepGEMM-Ascend/blob/a1c7be3d7a24a87c08a838880aad4ff231809bf0/tests/megamoe_pooled/COMBINE_DISTRIBUTED.md#v0-到-v3-统一对照)。

统一 CLI 本身不提供资源独占或并发进程检测。本轮操作层每组前等待两端全部设备
idle，再逐组调用未修改的 `run_phase`；运行期间采样设备 0–7 的进程，通过父子关系
区分本组进程。发现额外 PID 或无法判定的观测则整组作废，等待空闲后重试该组。
原生 `summary` CLI 仅接收各组接受的两端报告，结果与独立复算一致。
采样是周期观测，不代表独占资源；详细结果与限制见
[本轮验证](../specs/megamoe-pooled/05-combine-validation.md#a1c7be3-v0-v3-and-fastest-v1-light-pass-2026-12-21)。

## 单版本短测入口

固定 EP16、BS256、H5120、TopK6、BF16、16 AIV 和 32 条 WQE，`--clock-align-mode each`。普通版使用 `--iterations 30 --warmup 10`，逐轮正确性校验，统计 20 轮最大 rank 耗时的 P50 和均值。对照 `c9ff990` 历史 P50 为 214.406 μs。

需要阶段诊断时以 `COMBINE_TRACE=light` 构建，传 `--build-dir .build/pooled_combine_light --iterations 13 --warmup 3`，仅采集 `pooled_combine_snapshot_light`。每轮校准并放行，正式 10 轮应保留 2560 条 `COMBINE_TRACE_LIGHT`，每 AIV 128 B。按轻量字段解析，详见[多机测试说明](../../tests/megamoe_pooled/COMBINE_DISTRIBUTED.md)。

## 历史逐轮对齐入口

先在相同机器上用 `57665ca` 采集旧内核逐轮对齐基线，再重建本轮优化版本。普通版传 `--iterations 60 --warmup 10 --clock-align 1 --clock-align-mode each`，trace 传 `--iterations 53 --warmup 3 --clock-align 1 --clock-align-mode each`。每卡应有 50 条 COMBINE_CLOCK，trace 的 rank 0 另有 50 条 COMBINE_START。以 rank 和 epoch 对应时钟模型。msprof 仅取同名 Combine 入口，排除校准和放行算子。默认预留时间会额外占用约 10 秒，计入 launcher 超时。

该历史版本默认 32 条 WQE，64 条实验需在历史代码上设置 `COMBINE_WQE_BATCH=64` 重编。新 trace 保留 512 B 记录，diagnostics 有 16 项。复用历史脚本时需更新提交号、字段和时钟条数断言。详见[多机测试说明](../../tests/megamoe_pooled/COMBINE_DISTRIBUTED.md)。

## 历史 29637e1 入口

该历史脚本固定 `29637e1`，重新构建普通版和 trace 版的 Host 与设备二进制，
核对每 AIV 512 B、每目标 128 B 时间戳和逐发送 rank 的 Ready 命中记录。
普通版显式传 `--iterations 60 --warmup 10 --clock-align 1`，Trace 显式传
`--iterations 53 --warmup 3 --clock-align 1`，各保留 50 轮。启动器的 `--warmup`
默认 0，只在离线分析丢弃预热不能代替传参，否则会在第一轮预热前对齐。

该提交仅在首个正式 epoch 前校准并定时放行一次，要求 rank 0 与各卡有双向可写的 IPC 映射。msprof 按 Combine 入口名筛选，去掉两个时钟算子后再按 epoch 丢弃预热。每卡核对一次 `COMBINE_CLOCK`，trace 另核对 rank 0 的逐轮 `COMBINE_START`。详见[测试说明](../../tests/megamoe_pooled/COMBINE_DISTRIBUTED.md)。

## 从哪里开始

1. 阅读当前安装的 `cross-zone-development`、`ascendc-npu-status` 技能；修改
   AscendC 时使用最新 LingquLab AscendC 技能，运行失败时使用 `ascendc-runtime-debug`。
2. 让绿区 Bridge 绑定**当前 HAPI 会话**，等该会话收到真实 OPEN。
3. 取得下文已成功运行的操作脚本包，并发布到当前会话 UUID 同名分支。
4. 当前收敛代码使用上述三模式 profiler 和内置占用监控。历史 `378ec1b` 的
   V4/V8/V9/V7 组合脚本只在该历史版本上使用；当前源码的构建清单和报告格式已简化。
5. 只有两端全部 rank 通过、进程正常退出且无本任务残留，才能报告 EP16 通过。

业务入口说明见 [Runner 指南](../../tests/megamoe_pooled/COMBINE_DISTRIBUTED.md)，
结果证据见 [验证记录](../specs/megamoe-pooled/05-combine-validation.md)。

## 机器、路径和 SSH

| 项目 | 已验证值 |
|---|---|
| 业务仓库 | `https://github.com/LingquLab/DeepGEMM-Ascend.git` |
| 开发分支 | `codex/megamoe-pooled-combine` |
| 本轮蓝区仓库 | `/data/cyj/mega/DeepGEMM-Ascend` |
| 绿区 Windows 工作目录 | `D:\1-code\261219_combine_16aiv` |
| 绿区 Bridge 启动目录 | `C:\Users\c00838614\.codex\plugins\cache\lingqulab\cross-zone-development\1.0.2` |
| 跳板 SSH | **`root@7.221.134.132:8120`** |
| 绿区已有私钥路径 | `C:\Users\c00838614\.ssh\codex_tilexr_ep_demo_ed25519` |
| 当前节点 0 | `root@7.248.102.61:22`；global rank 0–7，device 0–7 |
| 当前节点 1 | `root@7.248.102.62:22`；global rank 8–15，device 0–7 |
| 两端工作根目录 | `/home/cyj` |
| 硬件 / 架构 | 每端 8 张 `Ascend950DT`，Linux `aarch64` |
| CANN | `/usr/local/Ascend/cann-9.2.0`；别名 `ascend-toolkit/latest`、`cann` |
| 驱动元数据 | `26.3.0.b061` |
| 已安装 TileXR SDK | `/home/cyj/combine32-compare/install`，下有 `include/`、`lib64/` |
| RootInfo | 各节点自己的 `/etc/hccl_rootinfo.json`，关联拓扑文件已验证存在 |
| profiler | `/usr/local/Ascend/cann-9.2.0/tools/profiler/bin/msprof` |

绿区使用指定私钥登录跳板，再由**跳板自己的 SSH 身份**连接 POD3。不要假定
把两跳都改成绿区身份的 ProxyJump 与此等价。私钥只在绿区读取，不输出内容或复制
到仓库/目标机。此前跳板端口 22、用户名 `c00838614` 均未成功；正确值是 root、8120。

绿区 Git Bash 单次连通性检查（`.62` 同理替换末级地址）：

```bash
task_ssh_key=/c/Users/c00838614/.ssh/codex_tilexr_ep_demo_ed25519
ssh -T -p 8120 -i "$task_ssh_key" -o IdentitiesOnly=yes \
  -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=8 \
  root@7.221.134.132 \
  'ssh -T -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=8 root@7.248.102.61 true'
```

历史环境核查覆盖 POD3 `.57`–`.64`；当前 `b45a6f4` 沿用 `.61/.62`，仅部署并测试该对机器。
其他节点的环境核查不能代替本轮源码部署和 NPU 测试结果。
已部署的 `.61`–`.64` 没有 Git。
`/home/cyj/TileXR` 是源码目录，不能代替已安装 SDK。已核对节点的
`libtile-comm.so` SHA256 为
`ce5567f8e3d117a7b443095f49a37917ebcc0450d4ceb094c0afed3b6619104b`；
未记录这个安装包的源码 commit，不要宣称它就是当前 TileXR main。

## 连接当前 HAPI 会话

绿区操作人员从授权工作目录运行：

```bash
cd /d/1-code/261219_combine_16aiv
bash /c/Users/c00838614/.codex/plugins/cache/lingqulab/cross-zone-development/1.0.2/start-bridge.sh \
  open '<当前 HAPI 会话 URL 或 UUID>'
```

2026-12-20 已收到真实 Bridge 1.0.2 OPEN，能力包含 `exec.git-session.v1`、
`send.codex-command.v1`、`send.agy-command.v1`。蓝区发送器为 0.9.11，优先用
`cross-zone-send - <<'EOF'`，请求 JSON 正文必须直接出现在命令中；其
`validated <digest>` 仅代表本地校验，绿区收到请求以 ACK/PROGRESS/RESULT 为据。
旧 Bridge 0.9.1 仅支持聊天 final 中的独立 `CROSS_ZONE` JSON，不能混用发送方式
重复投递同一任务。

绿区插件源码来自 LingquLab/harness 固定提交
`e0afe1274335156b5b2093ac944db0458070e523` 的 `plugins/cross-zone-development`。
用户选择将配置、`.state` 和 `.cac` 迁入 1.0.2，删除旧版代码；手动替换缓存目录
不等于更新插件管理器的安装登记。任务执行中不要移动状态目录或更换 Bridge。

历史会话 UUID 为 `0129d30c-f09a-4217-883b-ff99ed6b1ebf`，也是脚本来源分支名。
**新 agent 不应把新 Bridge 绑定到这个旧会话**，也不粘贴历史 OPEN 冒充连接。
`/sessions/<id>` 是 HAPI 会话引用，不是本地文件。

## 操作脚本包与固定版本

脚本在 [LingquLab/CrossZoneScript](https://github.com/LingquLab/CrossZoneScript)，
当前 `b45a6f4` 构建固定在
[`bb59ef040248fc490bc71c6e2f69dacf32e58718`](https://github.com/LingquLab/CrossZoneScript/tree/bb59ef040248fc490bc71c6e2f69dacf32e58718)
的 `combine_b45a6f4_prepare.py`；普通版采集固定在
[`fb1c3a30ce2ea1b4cc21f877f947afb8771ecded`](https://github.com/LingquLab/CrossZoneScript/tree/fb1c3a30ce2ea1b4cc21f877f947afb8771ecded)
的 `combine_b45a6f4_profile.py`（配套 `combine_b45a6f4_collect.py`）。
只读占用诊断固定在
[`21c64c6b3f38f96d584ac78ab0b274b5bfa3d807`](https://github.com/LingquLab/CrossZoneScript/tree/21c64c6b3f38f96d584ac78ab0b274b5bfa3d807)
的 `combine_b45a6f4_occupancy_diagnostic.py`。当前采集读取原生 profiler 的
占用证据及简化后的 manifest；不使用历史六开关格式。

历史 `378ec1b` 的构建及接受的普通版采集固定在
[`a07149c50d0a9a3574f509f155f86899531d55be`](https://github.com/LingquLab/CrossZoneScript/tree/a07149c50d0a9a3574f509f155f86899531d55be)，
入口为 `combine_f1_combinations_variants_prepare.py` 和
`combine_f1_combinations_variants_clean.py`。退出核查固定在
[`7059e2f10adf57f2cbaa940e8bb106434fa249b1`](https://github.com/LingquLab/CrossZoneScript/tree/7059e2f10adf57f2cbaa940e8bb106434fa249b1)
的 `combine_6162_f1_stop_status.py`。该包还包含未执行的 `.57/.58` 适配入口，
不能把文件存在当作已部署或已测试。

历史 `a5b9d33` 三次实际执行均固定在完整操作包
[`0d0246f72e21fac0d5c6d0e5b7e2066dff60a380`](https://github.com/LingquLab/CrossZoneScript/tree/0d0246f72e21fac0d5c6d0e5b7e2066dff60a380)。
准备、普通版和 D6 入口分别为 `combine_a5b9d33_variants_prepare.py`、
`combine_a5b9d33_variants_clean.py`、`combine_a5b9d33_fastest_light.py`；三次 exit 0，
事件身份见数值证据。普通版 run 为 `combine-6162-a5b9d33-clean-780c721c5de4`，
D6 为该 run 加 `-light`，接受 attempt 1；三项新增开关也在 manifest 和原生输出中校验。

历史 `a1c7be3` 完整操作包为
[`e1133cb3de1d4b5491eaf2eeb1518604ada37772`](https://github.com/LingquLab/CrossZoneScript/tree/e1133cb3de1d4b5491eaf2eeb1518604ada37772)。
准备 pin 为 `90044c883b112bf0ae8de9f1c4102d0aab6221be`，接受的普通版重测 pin 为
`20891cb197383e719de2d045f9a0caccc35c147c`。首轮未加期间观测的批次已排除，
不可把其 PASS 作为本轮性能结论。操作入口固定此次候选、run 与排除记录，恢复时先读保存汇总。
历史 `00d682d` 完整操作包为
[`429425283bf5d9a594ada7c056a597b6b0af8ba0`](https://github.com/LingquLab/CrossZoneScript/tree/429425283bf5d9a594ada7c056a597b6b0af8ba0)，
准备 pin 为 `bbbfd17ad4e4b0fe7295b20d51f8990f2d307400`。固定候选、模式、参数及依赖，
不是任意版本的通用入口。历史 `57665ca` / `c9ff990` 完整快照为
[`ae34c38befcf07465685dee96da1cd86696a69f7`](https://github.com/LingquLab/CrossZoneScript/tree/ae34c38befcf07465685dee96da1cd86696a69f7)。
不要依赖本轮蓝区 `/tmp`；下列模块相互 import，需要保留依赖包。
历史对照准备 / 成功采样 pin 分别为 `3d40252ff63176f0edda48f3979dde6c44eb0678` /
`50bb380e5d32ad36e88217fff66b2d22cc238786`，优化版为
`702dcb06fafd6b95d4447b4bff4e28b8e4de7556` / `ae34c38befcf07465685dee96da1cd86696a69f7`。
只读对比 pin 为 `0e4f25765e5db8305ee6ee77d0f07706df1d3a26`。
历史 `29637e1` 在 `.61/.62` 的准备 pin 为
`6b56d0dc407ff599aaa2fc539f7dcac88e7b7fc8`，实际采样 pin 为
`8ea9126706ed2c4e8bba155430a4d3949e1da812`。完整包另含已通过的只读后分析。
历史基线模块以及 `.62/.63`、`.59/.61` 的部署和三阶段采样也已通过。
`072162a` 实际 NPU 执行 pin 为 `d236b1b7ea9c3fa1876e4f1a514b3440c41eb04b`；
历史 `92bb096` 采样 pin 为
`d64db050929caa6d61282a278c76e3a3334ca303`，`f874482` 为
`b5f5b2704cc47c79bb7993c382a08894f0331316`。
复测仍以本次对应 RESULT 为准，不能把脚本发布或构建成功视为 NPU 测试通过。

| 文件 | 用途 / 注意事项 |
|---|---|
| `combine_f1_combinations_variants_prepare.py` | 固定 `378ec1b` 与 `.61/.62`，只构建 V4/V8/V9/V7，核对全部开关和对应哈希 |
| `combine_f1_combinations_variants_clean.py` / `combine_f1_combinations_conflict_watch.py` | 逐组等空闲并监控进程；本轮接受 iteration 2，各组 attempt 1 |
| `combine_f1_combinations_variants_collect.py` / `combine_f1_combinations_variants_summary.py` | 核对六开关、样本、正确性与逐轮模型，原生 summary 显式以 V4 为基线 |
| `combine_6162_f1_stop_status.py` | 只读核查取消请求的原生/worker 进程及保存进度；本轮确认 PRELAUNCH、未启动 NPU、无残留 |
| `combine_a5b9d33_variants_prepare.py` | 固定新候选和 `.61/.62`，原生统一 build，核对五组全部开关与哈希；不启动 NPU |
| `combine_a5b9d33_variants_clean.py` / `combine_a5b9d33_conflict_watch.py` | 每组空闲检查及进程观测，受干扰仅重试该组；本轮五组首次均接受 |
| `combine_a5b9d33_variants_collect.py` / `combine_a5b9d33_variants_summary.py` | 原生六开关、样本及每轮时钟校验，再执行原生 summary，相对 V1 汇总 |
| `combine_a5b9d33_fastest_light.py` / `combine_a5b9d33_light_collect.py` | 绑定本次普通版最快版本，动态校验 D6 端口、三项新开关和轻量记录；本轮为 V7 / 29945 |
| `combine_a1c7be3_variants_prepare.py` | 固定 `.61/.62`、准确候选，调用统一 build，核对四套开关与两端产物哈希 |
| `combine_a1c7be3_variants_clean.py` | 每组重新等待空闲；调用原 run_phase，作废并重试出现额外 PID 或未知观测的组，仅汇总接受样本 |
| `combine_a1c7be3_conflict_watch.py` | 只读观测设备 0–7，以本组父子进程关系识别 PID；保留轮询间隔与未知状态 |
| `combine_a1c7be3_variants_collect.py` | 校验原生构建开关、每轮 PASS、官方样本、时钟模型与单组日志 |
| `combine_a1c7be3_variants_profile.py` | 首轮批次已排除；当前重测仅复用其中的原生 summary CLI 辅助函数 |
| `combine_a1c7be3_fastest_light.py` / `combine_a1c7be3_light_collect.py` | 绑定接受的普通版汇总及最快版本，自动构建 D6；同样观测冲突并作废重试 |
| `combine_00d682d_light_prepare.py` | 固定 `.61/.62` 和准确 `00d682d`，仅重编 plain/light 两模式 Host/device，核对 WQE32、128 B 及两端哈希 |
| `combine_00d682d_light_wait_profile.py` / `combine_00d682d_light_profile.py` | 有界空闲等待；仅运行普通版 30/10、轻量版 13/3，原生逐轮校验 |
| `combine_00d682d_light_analyze.py` | 精确入口名筛选，校验 128 B 轻量阶段、行/token 覆盖和时间尺度 |
| `combine_00d682d_light_clock_merge.py` | 逐 epoch 模型合并，核对全部 10 条原生 COMBINE_START，无 Ready 矩阵分析 |
| `combine_deploy_ep16.py` | 双跳 SSH、源码 tar 部署、manifest 校验；其独立 main 默认旧 revision，勿直接当最新部署入口 |
| `combine_build_runner.py` | CANN/SDK 查找和 device/Host 四阶段构建；其 main 单独只处理 `.61` |
| `combine_ep16_readiness.py` | 两端占用、健康、SDK、RootInfo、端口检查 |
| `combine_npu_status.py` | 随包固定版本的 LingquLab 占用检查器 |
| `combine_ep16_wait.py` | 检查两端设备 0–7，每 5 秒轮询、最多等 120 秒，不终止其他任务 |
| `combine_ep16_correctness.py` | `args.revision` 指定候选；双端部署/构建、比对二进制哈希，空闲后立即并发跑 T=8、两个 epoch |
| `combine_ep16_run_prepared.py` | 本轮恢复辅助入口，依赖同会话“已构建但尚未启动”的汇总，不是新会话通用入口 |
| `combine_ep16_perf_preflight.py` | 验证已部署 `30734fb`、产物、msprof、端口，生成会话内前置检查 JSON |
| `combine_ep16_perf.py` | 固定复测 EP16 / 每 rank BS256 / H5120 / TopK6，先正确性门禁再 profiling |
| `combine_ep16_perf_analyze.py` | 解析指定 kernel 官方 CSV，严格核对样本数并计算统计 |
| `combine_6364_trace_prepare.py` | 可复用的打点构建代码，不启动 NPU；其独立入口默认 `.63/.64` |
| `combine_6364_trace_analyze.py` | 核对 trace 身份、顺序、工作量、时间尺度，并按 rank/epoch 对齐官方耗时 |
| `combine_6263_prepare.py` | 历史 `.62/.63` 独立快照、普通版/打点版构建和两端哈希检查 |
| `combine_6263_profile.py` | 历史 `.62/.63` 正确性、普通版基线、分阶段采样，逐阶段检查空闲并保存结果 |
| `combine_5961_environment.py` | 可复用环境、健康、SDK、RootInfo、profiler、磁盘和端口核查；不把编译可用当作设备空闲 |
| `combine_5961_prepare.py` | 历史 `.59/.61` 完整 LF 快照及普通版/打点版构建 |
| `combine_5961_profile.py` | 历史 `f874482` 三阶段采样；每阶段先检查设备空闲 |
| `combine_5961_wait_pair.py` | 不启动 NPU，最多进行三轮有界空闲检查，逐轮保存观察结果 |
| `combine_pod3_92bb_prepare.py` | 固定 `92bb096`；核查 POD3 八台，选同环境两台并重编 Host/device，核对 256 B / 16 字段 |
| `combine_pod3_92bb_wait_profile.py` | 固定候选的有界空闲等待及三阶段入口；依赖同会话准备文件 |
| `combine_pod3_92bb_profile.py` | 使用已选两台运行正确性、普通版、256 B 诊断，逐阶段空闲检查 |
| `combine_92bb_trace_analyze.py` | 与旧分析模块组合，增加 16 项明细校验，区分计数、耗时和绝对时间戳 |
| `combine_92bb_saved_analysis.py` | 只读已完成 `e9317e841fd8` 汇总，复算慢轮次及 Ready 观测计数；不启动 NPU |
| `combine_pod3_072162a_prepare.py` | 固定 `072162a`；POD3 选择和两种 Host/device 构建，核对 384 B AIV、128 B ReadyStamp 及两组 16 项字段 |
| `combine_pod3_072162a_wait_profile.py` | 历史候选的有界空闲等待和三阶段入口；依赖同会话准备文件 |
| `combine_pod3_072162a_profile.py` | 正确性、普通版、384 B 诊断；保留同一 trace 轮次最慢 rank 的本地里程碑 |
| `combine_072162a_trace_analyze.py` | 校验 progress、逐目标 Ready、门铃/CQ/SendDone 顺序；分别处理计数、耗时和绝对时刻 |
| `combine_072162a_saved_analysis.py` | 只读已完成 `aad584a91946` 汇总，复核基线分布和慢轮次，不启动 NPU |
| `combine_pod3_29637e1_prepare.py` | 历史候选的 POD3 选择、普通版/Trace Host/device 重编，核对 512 B ABI 和时钟算子 |
| `combine_pod3_29637e1_wait_profile.py` | 有界空闲等待后进入三阶段；依赖本会话准备文件 |
| `combine_pod3_29637e1_profile.py` | 显式 warmup/clock-align；正确性 2 轮、普通版 60/10、Trace 53/3，每阶段空闲检查 |
| `combine_29637e1_trace_analyze.py` | 校验 512 B 字段、逐源 Ready 观测、初始化分解和本地阶段时间 |
| `combine_29637e1_clock_analyze.py` | 校验各卡唯一 COMBINE_CLOCK、Host warmup 标记和轮数 |
| `combine_29637e1_clock_merge.py` | 合并 16 卡模型，与全部 50 条 COMBINE_START 交叉核对；保留负时间差 |
| `combine_29637e1_saved_analysis.py` | 只读已完成 `82645692835e` 汇总和所选 Host 日志，不启动 NPU |
| `combine_pod3_57665ca_each_prepare.py` | 历史对照候选，POD3 选择、LF 部署和两模式 Host/device 重编；不启动 NPU |
| `combine_pod3_57665ca_each_wait_profile.py` / `combine_pod3_57665ca_each_profile.py` | 对照版有界等待和正确性、普通版、Trace 三阶段 |
| `combine_pod3_c9ff990_each_prepare.py` | 先验证对照已全部 PASS，再锁定同一对机器重编优化版 |
| `combine_pod3_c9ff990_each_wait_profile.py` / `combine_pod3_c9ff990_each_profile.py` | 优化版三阶段；核对同一对机器、each 参数及 16 项诊断 |
| `combine_each_clock_analyze.py` / `combine_each_clock_merge.py` | 每卡每正式 epoch 校准、放行及 Host 记录；逐 epoch 合并时钟模型 |
| `combine_c9ff990_trace_analyze.py` | D5、路径耗时、门铃/WQE、排空分类和首末 WQE 校验 |
| `combine_each_occupancy_diagnostic.py` | 只读排查历史 `.61/.62` 占用未知状态；不启动 NPU |
| `combine_c9ff990_retry_after_probe.py` | 历史恢复入口，先只读复查 `.61/.62`；状态可判定后仍执行原空闲等待和三阶段门禁 |
| `combine_each_comparison.py` | 只读已完成的两版汇总，复算全部样本；固定本轮对照 run，后续 run 须适配 |

历史 `combine_ep16_perf.py` 固定引用已测 `30734fb` 目录和产物哈希。测试新代码或其他 Shape 时，
在蓝区修改参数、路径、哈希及样本期望，发布新脚本 SHA；不能沿用旧版本后声称新提交通过。

### 在新会话发布脚本

按当前跨区技能的 session-scripts 规则操作。可以浅 fetch 固定快照并审阅：

```bash
task_script_checkout=$(mktemp -d)
git -C "$task_script_checkout" init --quiet
git -C "$task_script_checkout" config --local user.name Codex
git -C "$task_script_checkout" config --local user.email codex@openai.com
git -C "$task_script_checkout" remote add origin https://github.com/LingquLab/CrossZoneScript.git
git -C "$task_script_checkout" fetch --depth=1 origin ae34c38befcf07465685dee96da1cd86696a69f7
git -C "$task_script_checkout" switch --detach FETCH_HEAD
```

发布分支名必须是**当前 HAPI UUID**。若该分支不存在，可普通 push 已审阅快照到
该分支，仍 pin 同一 SHA；若已存在，先读取并保留其变更，复制需要的模块后提交、
普通 push。不要 force push 或覆盖其他会话。CrossZoneScript 操作直接遵循跨区
技能，不加载 superpowers 工作流。也可用技能的 publish-session-script 工具；
完整历史 clone 曾很慢，浅 fetch 可避免这一问题。

确认当前会话分支尚不存在时，发布命令为：

```bash
task_hapi_uuid='<当前 HAPI UUID>'
git -C "$task_script_checkout" push origin "HEAD:refs/heads/$task_hapi_uuid"
```

下例仅说明协议形状，**不是待执行消息**。新会话先执行 preflight，PASS 后再发 perf：

````text
CROSS_ZONE
```json
{
  "protocol": "cross-zone/v3",
  "type": "EXEC",
  "event_id": "blue-ep16-perf-preflight-unique-1",
  "task_id": "ep16-perf-preflight-new-run",
  "iteration": 1,
  "execution": {
    "git": "session",
    "commit": "<已发布到当前会话分支的完整脚本 SHA>",
    "entry": "combine_ep16_perf_preflight.py",
    "args": {}
  },
  "execution_timeout_seconds": 150,
  "ai_review": false
}
```
````

第二条使用新的 task/event ID，入口改为 `combine_ep16_perf.py`，执行上限 2100 秒。
两条顺序执行且在同一会话中，perf 需要第一条生成的
`combine-ep16-perf-preflight.json`；不能拿历史成功文件代替当前检查。

新代码正确性入口为 `combine_ep16_correctness.py`，
`args={"revision":"<已推送的完整业务 SHA>"}`，执行上限 1500 秒。
`revision` 属于脚本参数，不放 EXEC 顶层。当前包验证该完整 commit 位于所选
业务分支的历史上，并导出该 commit；分支继续推进也不改变已指定候选。
旧包 `68ed13d` 的部署器仍要求等于分支 tip，不要混用旧部署行为。

### 历史 57665ca → c9ff990：相同机器上的逐轮对齐对比

准确候选为 `57665cac19a30792517a14469317aa35250eff8a` 和
`c9ff990497a45de5e06e658488e5e6767f80e101`。发布上述完整包至当前会话 UUID
分支后，按以下顺序发 EXEC，均在 `execution.args.revision` 填对应的完整 SHA，
使用新的 task/event ID，并等待每一步 RESULT PASS：

1. `combine_pod3_57665ca_each_prepare.py`，2100 秒；选择 POD3 两台并重编两模式。
2. `combine_pod3_57665ca_each_wait_profile.py`，4200 秒；有界等待空闲并完成对照三阶段。
3. `combine_pod3_c9ff990_each_prepare.py`，2100 秒；核对对照完整 PASS，沿用其机器。
4. `combine_pod3_c9ff990_each_wait_profile.py`，4200 秒；同参数完成优化版三阶段。

本轮实际机器为 `.61/.62`，master `.61`、domain 0。对照端口为
29902/29903/29904，优化版为 29912/29913/29914。两端快照分别为
`/home/cyj/DeepGEMM-Ascend-combine-57665cac19a3-pod3-lf` 和
`/home/cyj/DeepGEMM-Ascend-combine-c9ff990497a4-pod3-lf`。对应 Host/device
哈希一致，见[本轮验证记录](../specs/megamoe-pooled/05-combine-validation.md#57665ca-versus-c9ff990-ep16-with-per-epoch-clock-alignment-pass-2026-12-21)。
对照设备 ELF 与 `29637e1` 相同；旧内核为固定 16 条 WQE，优化版显式构建 32 条。
本轮没有运行优化版 64 条 WQE。

Shape 为 EP16、每 rank BS256、H5120、TopK6、BF16、16 AIV、Shared=0、RMS 关闭。
正确性传 iterations=2 / warmup=0；普通版 60/10；Trace 53/3；三阶段均显式
`--clock-align 1 --clock-align-mode each`。普通版和 Trace 各保留 50 轮；每卡
分别核对 epochs 11–60 / 4–53 的 50 条校准记录，按本轮模型合并时钟，排除
msprof 的两个时钟算子后再丢弃预热。不能改回首轮模型或仅在离线分析中弃预热。

两版 Trace 都为每 AIV 512 B，另含每目标 128 B 和每 AIV 128 B 的 Ready 观测，
每 rank 每轮共 12288 B；对照 diagnostics 为 7 项，优化版为 16 项。
每版全部 13568 条 AIV 记录、13568 个目标时间戳、108544 个逐源观测通过，
保留 12800 条 AIV 记录。正确性 32、普通版 960、Trace 848 个 rank-round 均通过。

两版首次采样均因占用未知在启动前停止，未启动 NPU；恢复时复用已构建产物，
未重置设备或结束其他任务。对照第 2 次用原入口成功。优化版第 2 次用
`combine_c9ff990_retry_after_probe.py` 先做新的只读探针，再调用原等待入口，
每阶段仍须全部 idle。这个恢复入口固定历史 `.61/.62`；新机器对须先适配并发布新 pin。
状态未知继续停止，不把恢复诊断 PASS 当成性能 PASS。

绿区完整保存 `combine-pod3-57665ca-each-performance-summary.json` 和
`combine-pod3-c9ff990-each-performance-summary.json`，及各自 prepared、availability
文件。两端原始根目录为 `/home/cyj/` 下的：

- `combine-pod3-57665ca-each-bs256-profile-72ecee3403a6`
- `combine-pod3-c9ff990-each-bs256-profile-175f97d0b83d`

每个根目录保留分阶段回执、node-summary、rank 日志和 profiler raw/CSV。
只读 `combine_each_comparison.py` 复核了每版每模式的 800 个样本，写出
`combine-each-57665ca-c9ff990-comparison.json`；不启动 NPU。恢复时先读回执和
完成结果，不重复运行已完成阶段。换候选或新的 run，须适配固定身份并发布新 pin。

### 历史 29637e1：显式预热、512 B Trace 和单次时钟对齐

候选固定为 `29637e1ede7603d8071837ef9b5969e3b26c03c1`。将上述完整脚本包发布到
当前会话 UUID 分支后，按顺序发送两个 EXEC；`execution.args.revision` 均填该完整
候选 SHA，使用不同 task/event ID，准备 RESULT PASS 后才发送采样：

1. `combine_pod3_29637e1_prepare.py`，执行上限 2100 秒。核查 POD3 八台，选
   匹配环境的两台，导出完整 LF 源码，重编两种模式的 Host/device；不启动 NPU。
2. `combine_pod3_29637e1_wait_profile.py`，执行上限 4200 秒。读取刚生成的
   `combine-pod3-29637e1-prepared.json`，最多三次有界空闲等待，各 120 秒，
   状态不确定则停止；每阶段启动前再检查两端全部设备。

本轮 `.59` busy，实际选择 `.61/.62`。两端快照为
`/home/cyj/DeepGEMM-Ascend-combine-29637e1ede76-pod3-lf`，普通版 Host/device
分别为 147896/103712 B，Trace 为 149544/96232 B，对应哈希一致，见
[本轮验证记录](../specs/megamoe-pooled/05-combine-validation.md#29637e1-ep16-with-explicit-warmup-and-one-time-clock-alignment-pass-2026-12-20)。
node 0 / master 为 `.61`，node 1 为 `.62`，domain 0，端口依次为
29882/29883/29884。Shape 为 EP16、每 rank BS256、H5120、TopK6、BF16、
16 AIV、Shared=0、RMS 关闭。

| 阶段 | iterations / 显式 warmup | clock-align | 正式采样数 |
|---|---|---:|---:|
| correctness | 2 / 0 | 1 | 32 个 rank-round |
| baseline | 60 / 10 | 1 | 50 个逐轮 16 rank 最大值 |
| trace | 53 / 3 | 1 | 50 个逐轮 16 rank 最大值 |

三阶段全部通过。解析器验证每卡每阶段唯一 `COMBINE_CLOCK`，分别在 epoch
1/11/4 校准并定时放行；核对 Host 预热标记和全部 50 条逐轮 `COMBINE_START`。
msprof 只取命名 Combine 入口，排除两个时钟算子。双向 rank-0 IPC 邮箱交换与
放行在这对机器上实际通过；一次对齐只控制首个正式 epoch，后续不再定时放行。

Trace 每 rank 每轮输出 `16*512 + 16*128 + 16*128 = 12288 B`，最后一项为
每 AIV 按发送 rank 排列的 Ready 观测；16 项 detail、16 项 progress、7 项
诊断字段均须用新解析器。检查全部 13568 条 AIV 记录、13568 个目标时间戳及
108544 个逐源观测，弃预热后保留 12800 条 AIV 记录。不能混用旧 Host/device。

完整汇总在绿区 `combine-pod3-29637e1-performance-summary.json`，另有准备文件、
`combine-pod3-29637e1-availability.json` 和只读 `combine-29637e1-post-analysis.json`。
两端日志根目录均为 `/home/cyj/combine-pod3-29637e1-bs256-profile-82645692835e`，
保留分阶段回执、node-summary、rank 日志及 profiler raw/CSV。恢复时先读这些
证据，避免重复启动已完成阶段。脚本固定候选和 Shape，换提交需适配并发布新 pin。

校正模型采用 `local_tick + offset_tick`，初始误差不包含后续漂移。逐源 Ready
提交戳位于调用返回后，观测含轮询延迟；校正后负差仍须保留，不能当作网络时延。
Host steady-clock 只在同一主机内比较，不与设备时钟直接拼接。结果解释见下节。

### 历史 072162a：384 B AIV 与逐目标 Ready 时间戳

候选固定为 `072162acc8091eacebc7081e7332d9e5f0fbdb29`。将上面的完整脚本包
发布到当前会话 UUID 分支后，依次发送两个 EXEC，在 `execution.args.revision`
填同一完整候选 SHA；使用不同 task/event ID，等待准备 RESULT PASS 后再发采样：

1. `combine_pod3_072162a_prepare.py`，执行上限 2100 秒。核查 POD3 八台，选择
   匹配环境的两台，导出 LF 源码并重编普通版、打点版的 Host 和设备端，不启动 NPU。
2. `combine_pod3_072162a_wait_profile.py`，执行上限 4200 秒。读取刚生成的
   `combine-pod3-072162a-prepared.json`，有界等待空闲，并在每阶段启动前重新检查。

本轮选择 `.59/.61`，两端快照为
`/home/cyj/DeepGEMM-Ascend-combine-072162acc809-pod3-lf`。普通版 Host/device
分别为 82040/61192 B，打点版为 148576/74368 B，两端对应哈希一致，完整哈希见
[验证记录](../specs/megamoe-pooled/05-combine-validation.md#072162a-target-performance-and-384-b-progress-profiling-pass-2026-12-20)。
node 0 / master 为 `.59`，node 1 为 `.61`，domain 0，三个阶段端口依次
29872/29873/29874。Shape 保持 EP16、每 rank BS256、H5120、TopK6、BF16、
16 AIV、Shared=0、RMS 关闭。正确性 2 轮；普通版 60 轮弃 10；Trace 13 轮弃 3。

三阶段均通过、无本任务残留。完整汇总在绿区
`combine-pod3-072162a-performance-summary.json`，空闲观察在
`combine-pod3-072162a-availability.json`。两端日志根目录均为
`/home/cyj/combine-pod3-072162a-bs256-profile-aad584a91946`，保留各阶段回执、
node-summary、rank 日志、profiler raw/CSV。恢复时先读这些证据，不重复启动已完成阶段。

新解析器使用第三组 `progress` 和顶层 `ready_submit_ticks`。每轮分配
`16*384 + 16*128 = 8192 B` Trace 输出。GM SlotTask 三项历史计数必须为 0；
待回收峰值不超过 16；Ready 目标按 Send worker 分片，时间位于本核 DataDone
和 NotifyDone 之间。AIV 记录与每目标时间戳必须使用匹配的新 Host/device。
新脚本仍固定候选和 Shape，后续候选须审阅适配并发布新 pin，不能只换 args。

分析时间戳时只在同一 rank、同一 trace epoch 内相减。URMA Ready 提交记录入队
成功，不能直接解释为对端可见时刻；CQ 里程碑包含本地推进和观测延迟。D1 Send
detail 在 DataDone 停止累计，D3 各停止位置次数覆盖全程；两者口径不同。
普通版 epoch 30 的 2.539 ms 慢轮没有在独立十轮 Trace 中复现，不能用相同 epoch
编号跨两次运行拼接原因。字段含义和数值证据见 Runner 指南及下方结果。

### 历史 92bb096：POD3 选择、构建及空闲后采样

候选固定为 `92bb096ab0887f9480bdfb547a0ca9a91627f0ce`。从上述完整脚本包
发布到当前会话后，依次发送两个 EXEC，均在 `execution.args.revision` 填完整
候选 SHA；使用不同 task/event ID。第二个必须等待第一个 RESULT PASS：

1. `combine_pod3_92bb_prepare.py`，执行上限 2100 秒。核查 `.57`–`.64` 的环境，
   优先选匹配环境的空闲对；全部忙时可以先准备既有 `.59/.61`。不启动 NPU，
   导出 LF 源码并分别重编普通版、打点版的 Host 和设备端。
2. `combine_pod3_92bb_wait_profile.py`，执行上限 4200 秒。读取本会话刚生成的
   `combine-pod3-92bb096-prepared.json`，最多三轮有界空闲等待，每轮最多
   120 秒；状态不确定时停止。进入三阶段流程后，每阶段启动前再检查空闲。

脚本固定候选、Shape 和输出模式，不能仅传入其他 SHA 就声称已适配新版。
后续修改须在蓝区核对 ABI、参数、哈希和解析器，发布新的脚本 pin。不要在已有
部署目录内混入旧 Host 或旧 trace kernel；128 B 与 256 B 记录不能混用。

本轮两端快照：`/home/cyj/DeepGEMM-Ascend-combine-92bb096ab088-pod3-lf`。
普通版 `.build/pooled_combine`；打点版 `.build/pooled_combine_trace`。产物哈希见
[验证记录](../specs/megamoe-pooled/05-combine-validation.md#92bb096-target-performance-and-256-b-detail-profiling-pass-2026-12-20)。
普通版 Host/device 为 82040/65544 B，打点版为 82608/90600 B，两端对应哈希一致。

实际选择 `.59` 为 node 0 / master，`.61` 为 node 1，domain 0，三阶段端口
29862/29863/29864。Shape 仍为 EP16、每 rank BS256、H5120、TopK6、BF16、
16 AIV、Shared=0、RMS 关闭。正确性 2 轮；普通版 60 轮弃 10；打点版 13 轮弃 3。
三阶段全部通过且无本任务残留。

绿区完整汇总：`combine-pod3-92bb096-performance-summary.json`，空闲观察：
`combine-pod3-92bb096-availability.json`。两端原始日志根目录：
`/home/cyj/combine-pod3-92bb096-bs256-profile-e9317e841fd8`，包含三个阶段的回执、
`node-summary.json`、rank 日志和各 rank 的 profiler raw/CSV。
新会话先核对这些证据，不能为了恢复摘要而重复启动已完成的测试。

该版解析器还校验 16 项 `detail`：时间字段按 1000 tick/us，次数字段不换算；
`last_rank_ready_tick` 是本地绝对时刻，需先减本轮 origin，不能直接视为耗时。
`slot_scan` 含子调用，不能与 Stop、Row、SlotTask 等相加。最后观察的 Ready
来源受遍历顺序影响，不能视为同步到达顺序。完整字段定义见 Runner 指南。

### 历史 f874482：.59/.61 的完整流程

本轮已测候选为 `f874482cffa6406d118b50a528e9ddab43654daf`。先运行
`combine_5961_prepare.py`，`args={"revision":"<待验证的完整业务 SHA>"}`，执行上限
1800 秒。环境核查不分配 NPU；源码部署和编译可以在设备 busy 时完成。
`.59/.61` 已确认均为 aarch64 / Ascend950DT / CANN 9.2.0，使用同一已安装
TileXR SDK，各自 RootInfo 和 profiler 能力检查通过。

本轮完整快照为 `/home/cyj/DeepGEMM-Ascend-combine-f874482cffa6-5961-lf`。
准备文件是 `combine-5961-prepared.json`，两端对应产物一致：

| 模式 | `combine.o` 字节数 / SHA256 | Host 可执行文件 SHA256 |
|---|---|---|
| 普通版 | 61200 / `ddc59e2f93fd517e33fc8f3b7491aa31ae7d65e662002537cd9f0e2f908a544d` | `716c196e8154c187aef0e70b08e2e330ac716abc5a000a8c28fe4753e3638b4b` |
| 打点版 | 65712 / `a70327f9effddc37fab6563a0f878cf45963c8df0d06f8b42d230aa91721c27f` | `1c2e4c98afe8bee9a9e5f847f6a8364fbb1db7b97437df54d9103e026a14a749` |

准备 PASS 后运行 `combine_5961_profile.py`，传入同一完整业务 SHA，执行上限
3600 秒。节点 0 在 `.59`，节点 1 在 `.61`；domain 0；correctness/baseline/trace
端口分别为 29852/29853/29854。Shape 为 EP16、每 rank BS256、H5120、TopK6、
BF16、16 AIV、Shared=0、RMS 关闭；轮数、预热和 profiler 参数与下方旧流程相同。
每阶段确认两端设备 0–7 全部 idle 后才并发启动。

首次采样请求因 `.59` busy 在启动前停止，没有分配 NPU。随后只读等待确认两端
全部 idle，第 2 轮采样请求的三阶段全部通过。该次结果保存在
`combine-5961-performance-summary.json`，两端日志根目录均为
`/home/cyj/combine-5961-bs256-profile-344239521bb2`，包含
`correctness/`、`baseline/`、`trace/`。恢复或新会话应先读这些结果及对应回执，
不能将启动前的占用阻塞记成 NPU 正确性失败。

### 历史 .62/.63 的完整流程

该轮已测候选为 `e62965095c58f77f7922f2ac360677d163002999`。准备新候选时，先运行
`combine_6263_prepare.py`，`args={"revision":"<待验证的完整业务 SHA>"}`，
执行上限 1500 秒。它在两端部署完整 tracked 快照到含候选 SHA 前 12 位的
`/home/cyj/DeepGEMM-Ascend-combine-<sha12>-6263-lf`，分别构建
`.build/pooled_combine` 和 `.build/pooled_combine_trace`，验证两端各自对应产物
及 SDK 库一致，生成会话内的 `combine-6263-prepared.json`，不启动 NPU。
该轮实际目录为 `/home/cyj/DeepGEMM-Ascend-combine-e62965095c58-6263-lf`。
复测已部署候选优先核对并复用原产物及准备文件；不要覆盖已含构建结果的旧快照目录。

该轮实际构建已在两端通过，对应产物哈希如下。普通版设备 ELF 与历史基线相同；
该轮 Host 哈希单独记录，不能把整个构建误写成与历史产物逐字节一致。

| 模式 | `combine.o` SHA256 | Host 可执行文件 SHA256 |
|---|---|---|
| 普通版 | `440106ccff57711592faa0db9c2fc829673a89fae6f112fbf271194bae80c313` | `716c196e8154c187aef0e70b08e2e330ac716abc5a000a8c28fe4753e3638b4b` |
| 打点版 | `cc5e2f3a0e5341bcb628da61fba1e45f88ec2c984dd791cdf524309853803caa` | `1c2e4c98afe8bee9a9e5f847f6a8364fbb1db7b97437df54d9103e026a14a749` |

准备 PASS 后运行 `combine_6263_profile.py`，传入同一业务 SHA，执行上限
3600 秒。每阶段先检查两端设备 0–7，busy 每五秒重查、最多 120 秒，未全员
idle 则停止，不抢占其他任务。节点 0 在 `.62`，节点 1 在 `.63`，domain 0。

| 阶段 | 端口 | 轮数和采样 | msprof |
|---|---:|---|---|
| `correctness` | 29842 | 两轮，每 rank 逐轮校验 | 不启用 |
| `baseline` | 29843 | 普通入口 60 轮，丢前 10、留后 50 | task-time on、ai-core off、aicpu off |
| `trace` | 29844 | 打点入口 13 轮，丢前 3、留后 10 | task-time on、ai-core on、PipeUtilization、aicpu off |

报告保存在绿区 `combine-6263-performance-summary.json`。目标机路径为
`/home/cyj/combine-6263-bs256-profile-<nonce>/<阶段>/`，每阶段含
`receipt.json`、`node-summary.json`、`ranks/node*/`；有 profiler 的阶段另含
`profiler/rank-<全局 rank>/`。每阶段完成即更新汇总，失败后保留已完成阶段，
恢复时先读它们，不能为了拿结果重跑已完成的阶段。

普通入口的 Task Duration 才是本轮性能基线。诊断入口额外记录每 AIV 的阶段
事件和调用累计时间，且启用了流水线指标；两者时间差包含打点和采集开销，
不能当成纯打点开销或新版算法性能变化。950DT 原始计数按 1000 tick/us 换算，
分析器还核对同轮打点总跨度 / msprof Task Duration 在 0.8–1.1 范围内；
时间尺度校验失败时保留失败结果，不放宽阈值强行输出阶段结论。

## 已测版本、部署与本地启动

历史 `.61/.62` 均保留 `/home/cyj/DeepGEMM-Ascend-combine-30734fba0783`，有
`.combine-deployment.json` 和 `.build/pooled_combine/` 产物。完整已测代码 SHA：
`30734fba0783ca100ed870a3d8d99407ce8a6bc3`。这是历史基线，不代表当前分支 tip。
历史诊断候选 `e62965095c58f77f7922f2ac360677d163002999` 包含独立打点入口，
`f874482cffa6406d118b50a528e9ddab43654daf` 保持原 128 B 打点格式；
`92bb096ab0887f9480bdfb547a0ca9a91627f0ce` 扩展至 256 B；
`072162acc8091eacebc7081e7332d9e5f0fbdb29` 为 384 B 加每目标 128 B；
`29637e1ede7603d8071837ef9b5969e3b26c03c1` 起为 512 B，另含逐源 Ready 观测。
历史对照 `57665ca` 为每正式轮对齐，优化版 `c9ff990` 保持 512 B 并扩充至 16 项诊断。
历史 `00d682d` 只测普通和轻量版；轻量记录为 128 B，每 rank 每轮共 2048 B，
不分配完整 Trace 的 Ready 时间戳和观测矩阵。
当前 `a1c7be3` 测四个普通配置及最快 V1 的轻量版；记录格式保持 128 B。
每个候选的 Host 和设备端均已同步重编，格式不能混用。
每次验证须记录实际运行的候选；文档提交本身不构成新一轮 NPU 验证。

| 产物 | 字节数 | SHA256 |
|---|---:|---|
| `combine.o` | 60240 | `440106ccff57711592faa0db9c2fc829673a89fae6f112fbf271194bae80c313` |
| `combine_distributed_host` | 82008 | `c5e7a7aeb452dc52a3c8384ac5973e4da6479398bae3a069945b5df1ca578dd0` |

部署由绿区导出指定提交的 tar，经跳板传输，在 `/home/cyj` 临时目录安全解包、
逐文件校验后重命名到带 SHA 的目录，无需目标机 Git 或安装依赖。Windows 导出
必须显式使用 `git -c core.autocrlf=false -c core.eol=lf archive ...`，否则
`git archive` 会把 shell 文件转换为 CRLF，目标端出现 `invalid option name`。
本轮已用 LF 快照修复并完成实际构建。不覆盖已有用户
内容。部署器严格检查文件集合，已有 build/log 的目录可能因额外文件被拒绝；
用新 SHA 目录或只读校验原目录，不删除额外文件强行通过。

目标机本地环境示例：

```bash
task_cann_root=/usr/local/Ascend/ascend-toolkit/latest
task_cann_env="$task_cann_root/set_env.sh"
if [[ ! -f "$task_cann_env" ]]; then
  task_cann_env="$(dirname "$task_cann_root")/set_env.sh"
fi
source "$task_cann_env"
export TILEXR_PREFIX=/home/cyj/combine32-compare/install
export LD_LIBRARY_PATH="$TILEXR_PREFIX/lib64:${LD_LIBRARY_PATH:-}"
export TILEXR_UDMA_ROOTINFO_PATH=/etc/hccl_rootinfo.json
cd /home/cyj/DeepGEMM-Ascend-combine-30734fba0783
```

新部署目录构建命令是 `bash tests/megamoe_pooled/run_combine_distributed.sh build`。
复测历史基线直接用哈希验证过的原产物，不覆盖历史二进制。构建命令不启动 NPU。
两端使用匹配 SDK，不把 CANN devlib 占位库用于运行。RootInfo 必须对应本机，
不能复制另一端的 EID 配置。

复测历史基线时，先检查 `.61/.62` 的设备 0–7。健康 OK 不等于空闲；busy 可按已有检查器有界等
120 秒，unknown 不能当 idle。本轮曾在检查空闲后的构建期间重新遇到占用，因此
脚本改为**构建完成后等待空闲，立即并发启动**。不重置硬件或结束其他任务来抢卡。

历史 `.61/.62` 基线的节点 0 正确性命令如下，节点 1 **同时**执行并改 `--node-rank 1`：

```bash
python3 tests/megamoe_pooled/run_combine_distributed.py \
  --nnodes 2 --node-rank 0 --master-addr 7.248.102.61 --master-port 29822 \
  --tokens 256 --topk 6 --hidden 5120 --aivs 16 --iterations 2 --timeout 600
```

端口使用前检查可用性；domain 默认 0，实际端口为 `master-port + domain`。
本机启动器不会通过 SSH 启动另一端，不能等待节点 0 完成才启动节点 1。

这是 `run_combine_pool` 的独立 C-only 入口，BS256 为每 rank 256 token、全局
4096 token；BF16、Shared=0、RMS 关闭。URMA 用 Z 直发，同机用实际 IPC/MTE；
每 Send AIV 独占数据 QP，S0 另有 Abort QP，使用 32-QP profile。Host 使用
TileXR 自有注册内存并显式跳过 4 MiB flag 前缀。不要用旧
`tests/test_mega_moe.py --op-mode combine` 代替新 pooled Runner。

每端八个进程退出 0，各 rank 输出本次唯一匹配的
`POOLED_COMBINE_PASS rank=<r> world=16 iterations=<n>`，且 `ROUND_PASS` 覆盖
全部 epoch，才算本端通过；还要核对 `result.json` 和无本任务残留。单端
`scope=local_node` PASS 不是 EP16 PASS。Runner 校验 Return/poison、Y/guard、
Ready、Free、各核完成信号、CEnd、无 Abort；跨 rank 退休后才复用 workspace。

## 性能口径、结果与日志

当前 `b45a6f4` plain，正式 20 次，逐轮 16 rank 最大同名 task duration：
P50 **189.2425 us**、Mean **189.3624 us**、P95 **190.743 us**。时钟算子、
校准等待和 Host 工作不在该指标中；它不是 collective 的物理 wall time。
[完整报告](../specs/megamoe-pooled/05-combine-validation.md#b45a6f4-consolidated-v8-plain-pass-2026-12-21)、
[数值 JSON](results/combine-ep16-bs256-6162-b45a6f4-plain-20261221.json)、
[逐轮耗时图](results/combine-ep16-bs256-6162-b45a6f4-plain-performance.svg)。

有效 run 为 `combine-6162-b45a6f4-plain-220ad612d19b`，准确快照为
`/home/cyj/DeepGEMM-Ascend-combine-b45a6f449275-6162-profile-lf`。产物在其
`.build/pooled_combine_profile/plain/`；两端原生日志分别在同级
`node0-vtymcx94/`、`node1-m_h0ldli/`，含 node JSON、plain 占用观测及 rank CSV。
外层日志在 `/home/cyj/<run>/attempt1-node<n>/`，`.61` 的
`/home/cyj/<run>/native-summary/` 保存汇总输入输出。master `.61`、端口
29930、domain 0。两端正常退出，无清理错误或本任务残留。

绿区保存 `combine-6162-b45a6f4-profile-prepared.json`、
`combine-6162-b45a6f4-plain-summary.json`（iteration 2 的有效结果）和
`combine-6162-b45a6f4-occupancy-diagnostic.json`（含首次启动前阻塞的门控记录）。
任务已结束；恢复时读取保存回执，不重复采集。

### 历史 378ec1b 组合补测

历史 `378ec1b`，四组各正式 20 次，单位 us，先取同一 epoch 的 16 rank
最大同名 msprof Combine task duration，再统计：

| 配置 | P50 | Mean | P95 | P50 相对 V4 |
|---|---:|---:|---:|---:|
| V4 / F1 | 190.6035 | 190.81905 | 191.998 | 0% |
| V8 / F1+S6 | 189.557 | 189.40505 | 190.440 | −0.55% |
| V9 / F1+B4 | 191.923 | 192.1712 | 194.273 | +0.69% |
| **V7 / 三项组合** | **188.9135** | **188.95715** | **190.051** | **−0.89%** |

S6 加到 F1，P50 少 1.0465 us；B4 加到 F1，多 1.3195 us。
B4 加到 F1+S6，P50 少 0.6435 us（0.34%）。V7 本轮仍最快，但领先 V8 很小；
仅一次顺序窗口，不能断言稳定收益或将单项效果相加归因。
[完整报告](../specs/megamoe-pooled/05-combine-validation.md#378ec1b-v4-v8-v9-v7-f1-combinations-pass-2026-12-21)、
[数值 JSON](results/combine-ep16-bs256-6162-378ec1b-f1-combinations-20261221.json)、
[性能及组合差值图](results/combine-ep16-bs256-6162-378ec1b-f1-combinations-performance.svg)。

普通版 run 为 `combine-6162-f1_combinations-clean-3657768284df`，所有采集组
均接受 attempt 1；1864 次设备观测无额外 PID、未知状态或监控错误，最大实际
轮询间隔小于 1.582 秒。退出及全部 1920 rank-round 校验通过。
准确快照为 `/home/cyj/DeepGEMM-Ascend-combine-378ec1bc55bc-6162-f1-combinations-lf`。
原生日志 / CSV 在其 `.build/pooled_combine/variants/`，精确路径见 JSON；
外层观测及回执在 `/home/cyj/<run>/<variant>-attempt1-node<n>/`，`.61` 的
`/home/cyj/<run>/native-summary/` 保存汇总输入和输出。端口为 29934、29938、
29939、29937，domain 0、master `.61`。

最初性能 iteration 1 返回 CANCELLED，退出核查确认旧 run `646c691633ee` 尚未
启动 NPU、无完成组或残留；本轮有效结果属于 iteration 2，不重复或混用旧请求。
绿区保存 `combine-6162-f1_combinations-variants-prepared.json`、
`combine-6162-f1_combinations-variants-clean-summary.json` 和
`combine-6162-f1-combinations-stop-status.json`。任务已结束，恢复时读取完成回执。

### 历史 a5b9d33 单项对照

历史 `a5b9d33`，每组 20 个正式轮次，单位 us，先取逐轮 16 rank 最大同名
msprof Combine task duration，再计算统计。时钟算子及校准等待不在样本内。

| 配置 | P50 | Mean | P95 | P50 相对 V1 |
|---|---:|---:|---:|---:|
| V1 | 195.2885 | 195.25725 | 197.262 | 0% |
| V4 / F1 | 190.8685 | 190.967 | 192.719 | −2.26% |
| V5 / S6 | 194.690 | 194.7073 | 195.843 | −0.31% |
| V6 / B4 | 197.155 | 196.96355 | 198.083 | +0.96% |
| **V7 / 三项组合** | **189.243** | **189.3484** | **190.655** | **−3.10%** |

V7 D6 正式 10 次：P50 **191.1775 us**、Mean **191.3341 us**、P95 / Max
**192.679 us**，相对普通 V7 P50 +1.02%。二进制、profiler 和窗口不同，不能将
差值单独归因于打点；nearest-rank P95 在十次时等于最大值。每组只有一个顺序
窗口，S6 的小幅变化不建立稳定收益，也不能由单项推断未测组合。

普通版 2304 次、D6 592 次设备观测，合计 2896；均无额外 PID、未知状态或监控
错误，全部设备观测到本组进程，最大实际轮询间隔小于 1.311 秒。全部六组第 1 次
被接受，无本轮排除尝试。正式 D6 保留 2560 条记录，完整检查 3328 条，128 B/AIV。
rank 11 的 Reduce active 平均 26.6424 us、尾段 5.0336 us；只测 V7 D6，
不能将历史 V1 阶段当成同批消融。完整数据和图见：
[报告](../specs/megamoe-pooled/05-combine-validation.md#a5b9d33-f1-s6-b4-and-fastest-v7-light-pass-2026-12-21)、
[JSON](results/combine-ep16-bs256-6162-a5b9d33-variants-20261221.json)、
[性能图](results/combine-ep16-bs256-6162-a5b9d33-variants-performance.svg)、
[V7 阶段图](results/combine-ep16-bs256-6162-a5b9d33-variants-v7-light-stages.svg)。

准确快照 `/home/cyj/DeepGEMM-Ascend-combine-a5b9d33a4d06-6162-variants-lf`，
rank 日志 / CSV 留在 `.build/pooled_combine/variants/` 下；逐组精确路径见 JSON。
外层回执和观测在 `/home/cyj/combine-6162-a5b9d33-clean-780c721c5de4/` 及其
`-light-attempt1` 目录；`.61` 的 `native-summary/` 保存原生汇总输入输出。
普通版端口 29931、29934–29937，D6 为 29945。绿区保存
`combine-6162-a5b9d33-variants-prepared.json`、
`combine-6162-a5b9d33-variants-clean-summary.json`、
`combine-6162-a5b9d33-fastest-light-summary.json`。本轮已结束，恢复时先读保存回执，
不要为取回输出重复已完成的 NPU 工作。

### 历史 a1c7be3 对照

历史 `a1c7be3` 的有效结果如下，单位 us，均为正式 epoch 内 16 rank 最大耗时：

| 配置 | P50 | Mean | P95 | P50 相对 V0 |
|---|---:|---:|---:|---:|
| V0 / R3=0、M2=0、WQE32 | 214.590 | 214.7295 | 217.207 | 0% |
| V1 / R3=1、M2=0、WQE32 | 195.052 | 195.41735 | 197.159 | −9.10% |
| V2 / R3=0、M2=1、WQE32 | 213.1455 | 213.5392 | 216.001 | −0.67% |
| V3 / R3=0、M2=0、WQE64 | 221.5285 | 221.47975 | 223.959 | +3.23% |

V1 是本轮最快配置，约 1.10017× 加速。V2 变化较小，本轮单次顺序对照不能证明稳定收益。
最快 V1 的轻量版 P50 **197.4255 us**、Mean **197.6018 us**、P95 / Max **199.664 us**，
较同版普通 P50 高 1.22%；二进制和 profiler 设置不同，差值不是纯打点开销。
10 个样本的 nearest-rank P95 等于最大值。详见
[验证记录](../specs/megamoe-pooled/05-combine-validation.md#a1c7be3-v0-v3-and-fastest-v1-light-pass-2026-12-21)、
[数值证据](results/combine-ep16-bs256-6162-a1c7be3-variants-20261221.json)、
[性能图](results/combine-ep16-bs256-6162-a1c7be3-variants-performance.svg)和
[V1 阶段图](results/combine-ep16-bs256-6162-a1c7be3-variants-v1-light-stages.svg)。

接受的普通版 run 为 `combine-6162-a1c7be3-clean-8862a41efb88`，V0 接受第 2 次，
其他三组接受第 1 次；轻量版接受第 2 次。普通版 1792 次设备观测、轻量版 776 次，
均无额外 PID 或未知状态，所有设备均观测到本组进程，实际最大轮询间隔小于 1.325 秒。
首轮 `bc89a357de99` 整批按用户报告排除；重测 V0 第一次和轻量版第一次分别观测到
每端 8 / 16 个额外 PID，均已作废并等待后重测。

准确源码目录为 `/home/cyj/DeepGEMM-Ascend-combine-a1c7be3d7a24-6162-variants-lf`，
实际 rank 日志 / CSV 位于其 `.build/pooled_combine/variants/` 下，接受的各组路径见 JSON。
外层回执和进程观测位于 `/home/cyj/combine-6162-a1c7be3-clean-8862a41efb88/`
及其 `-light-attempt1` / `-light-attempt2` 目录。绿区保留
`combine-6162-a1c7be3-variants-{prepared,clean-summary}.json`、
`combine-6162-a1c7be3-excluded-runs.json` 和 `combine-6162-a1c7be3-fastest-light-summary.json`。
本轮测试已完成，恢复时先读取这些汇总和回执。Master 为 `.61`、domain 0，端口 29930–29934。

历史 `00d682d` / `.61/.62` / each / WQE32 的普通版 30/10 和轻量版 13/3 均通过。
普通版正式 20 个逐轮最大值：P50 **231.411 us**、平均 **231.2982 us**、P95
**232.047 us**、最大 **232.492 us**；轻量版正式 10 个：P50 **238.2805 us**、
平均 **239.1625 us**、P95 / 最大 **248.219 us**。轻量版 P50 相差 **+6.8695 us / 2.97%**，
两种 profiler 配置不同，不能据此单独测定打点开销。P95 使用 nearest rank，10 次时等于最大值。
历史 `c9ff990` 普通版 50 次 P50 为 214.406 us，本轮高 7.93%；旧版未重测，
不同窗口和样本数不能提供本轮受控 A/B 或单项优化归因。

轻量版全部 3328 条 AIV 记录通过，正式保留 2560 条；每 Send AIV 192 行、每 Reduce
AIV 32 token。rank 3 的 Send initialized→DataDone 平均 **142.009 us**，Reduce
门控 **169.653 us**、活动区间 **49.344 us**。轻量模式没有 Stop/CQ 或 Ready 来源诊断。
普通 / 轻量版分别核对 320 / 160 个逐轮时钟模型，全部 10 条轻量 COMBINE_START
一致。模型校正后的入口偏差中位 0.101 us，不能作为物理同步精度；校准半宽最大 3.105 us。

完整记录见[本轮验证](../specs/megamoe-pooled/05-combine-validation.md#00d682d-ep16-plain-and-light-trace-pass-2026-12-21)、
[数值证据](results/combine-ep16-bs256-6162-00d682d-light-20261221.json)、
[性能图](results/combine-ep16-bs256-6162-00d682d-light-performance.svg)和
[16 AIV 阶段图](results/combine-ep16-bs256-6162-00d682d-light-stages.svg)。
两端原始日志和 profiler 在
`/home/cyj/combine-6162-00d682d-bs256-light-114521f36b5b/{baseline,light}/`，
准确源码目录为 `/home/cyj/DeepGEMM-Ascend-combine-00d682d6f857-6162-light-lf`。
绿区保留 `combine-6162-00d682d-light-{prepared,availability,performance-summary}.json`。
Master 为 `.61`、domain 0，普通 / 轻量端口为 29922 / 29923。成功采样为
`combine-6162-00d682d-light-profile-20261221` iteration 1；恢复时先读完成汇总和回执，
不为取数重跑。准备时 busy 不影响编译；每阶段真正启动前仍要求两端全部设备 idle，
状态未知则停止。

历史 `.61/.62` / each：先 `57665ca`，后 `c9ff990`，全部 16 rank 和三阶段通过。
普通版 P50 **257.529 → 214.406 us**，平均 **257.414 → 214.607 us**，P95
**258.933 → 216.027 us**，最大 **259.314 → 218.763 us**；P50 耗时下降
**16.74%**、约 **1.20×** 加速。Trace P50 **270.311 → 266.387 us**，改善 1.45%。
两种模式均按相同显式参数采样，各保留 50 个逐轮 16 rank 最大值，只读复算一致。

rank 3 的每 Send AIV 非空 MTE 排空 **12 → 3 次**、排空累计 **28.098 → 6.601 us**；
优化版记录 **96 条数据 WQE / 3 次门铃**，pending 峰值 **6 → 8**。Trace 中 Stop
累计 **51.396 → 66.665 us**，Reduce 阶段 **49.200 → 51.287 us**；不能据这些
观测断言所有优化项各自加速。Trace 与普通版的 P50 间距扩大，不能把 Trace 当作
未插桩基线或将差值全归为纯打点开销。详细结果见
[数值证据](results/combine-ep16-bs256-6162-57665ca-c9ff990-each-20261221.json)、
[性能图](results/combine-ep16-bs256-6162-57665ca-c9ff990-each-performance.svg)和
[rank 3 Trace 图](results/combine-ep16-bs256-6162-57665ca-c9ff990-each-profiling.svg)。

历史 once 模式 `.61/.62` 的 `29637e1`：普通版 P50 **334.851 us**、平均 **372.57948 us**、
P95 **630.613 us**、最大 **869.927 us**；Trace P50 **348.7395 us**。两种模式
各保留 50 个逐轮 16 rank 最大值，全部 16 rank 和三阶段校验通过，无本任务残留。
相对上一轮 463.7125 us 的 P50 观察下降 27.79%，但机器组合、显式预热和时钟协议
发生变化，不能归因为单项代码加速。

Trace 首个正式轮入口偏差为模型估计 0.106 us，后续 49 轮中位偏差 104.166 us，
最大 483.260 us。入口偏差与逐轮最大耗时相关系数 0.996381。epoch 31 的 rank 0
较晚进入设备，其 Host 启动调用耗时 435.271 us，自己的 kernel 仅 256.259 us；
较早进入的 rank 3 等待它的 Ready。证据定位到 Host 启动/设备入口边界，尚不能
区分 Runtime、OS 调度或设备队列内部原因，也不能将长尾全部归因于传输。

Trace 初始校准误差半宽最大约 2.8 us，后续漂移未测，放行偏差 0.001 us 不是物理同步
精度保证。跨卡 Ready 时间差含提交打点和观测语义，保留的负差不能作网络时延。
详细数据见[本轮数值证据](results/combine-ep16-bs256-6162-29637e1-20261220.json)、
[阶段与调用图](results/combine-ep16-bs256-6162-29637e1-stage-timeline.svg)和
[Host / 校正设备时间线](results/combine-ep16-bs256-6162-29637e1-clock-timeline.svg)。

历史 `.59/.61` 的 `072162a`：普通版 P50 **463.7125 us**、平均 **569.99078 us**、
P95 **982.058 us**、最大 **2538.889 us**，保留 50 个逐轮 16 rank 最大值。
trace P50 **471.934 us**，全部 3328 条 AIV 记录及 3328 个目标时间戳通过，
保留 2560 条 AIV 记录。相对同机上一版 P50 观察下降 28.79%，但最大值更高；
50 轮中一轮超过 1 ms，该轮十五个 rank 均超过 1 ms，原因未定。

rank 2 的 Send 阶段平均 194.581 us，其中完整 Stop 轮询 84.228 us；
Ready 门控中位等待 332.542 us，与 Send 并行；Reduce 阶段 52.458 us。
Reduce 调用累计降至 4.437 us 涉及停止检查移出调用，不能当成纯计算耗时。
本地最后门铃到 CQ 观测平均 36.120 us，CQ 到最后 SendDone 6.515 us；不是
纯网络延迟。详细结果见[本轮数值证据](results/combine-ep16-bs256-5961-072162a-20261220.json)
和[时间线及本地里程碑图](results/combine-ep16-bs256-5961-072162a-stage-timeline.svg)。

历史 `.59/.61` 的 `92bb096` 结果：普通版 P50 **651.1665 us**、平均
**717.33674 us**、P95 **1054.448 us**、最大 **1351.907 us**，保留 50 个逐轮
16 rank 最大值。trace P50 为 **667.089 us**，2560 条保留记录及 16 项明细校验通过，
时间跨度中位比值范围 0.995051–0.996192。相对同机上一轮 P50 观察下降 39.47%，
但 50 轮中 3 轮超过 1 ms，最大值更高，不能描述为尾延迟全面改善。

rank 2 的 Send 阶段平均 305.555 us，其中完整 Stop/Abort 轮询累计 167.537 us
（约 54.83%）；Row 元数据约 10.730 us。`slot_scan` 平均 211.802 us，包含子调用。
Ready 门控中位等待 438.535 us，与 Send 并行；Reduce 阶段约 143.804 us。
原始数据和解释范围见[最新数值证据](results/combine-ep16-bs256-5961-92bb096-20261220.json)
及[阶段与明细图](results/combine-ep16-bs256-5961-92bb096-stage-timeline.svg)。
上轮与本轮是同机、不同采样窗口，没有交错 A/B 或逐项消融。

历史 `.59/.61` 的 `f874482` 结果：普通版 P50 **1075.8625 us**、平均
**1079.48972 us**、P95 **1117.863 us**、最大 **1159.003 us**，保留 50 轮逐轮
16 rank 最大耗时；trace P50 为 **1082.802 us**，保留 10 轮。两者采样窗口和
profiler 设置不同，不视为单独校准的插桩开销。三阶段全部通过，保留 2560 条
AIV 阶段记录，计时跨度与官方 Task Duration 的逐 rank 中位比值为 0.998225–0.998638。

相对旧 `.62/.63` / `e629650`，普通版中位耗时观察上低 32.56%，但机器组合
不同，不是严格同机 A/B。rank 3 的 Send 数据阶段中位数由 1093.380 变为
696.572 us，Reduce Ready 等待由 1254.885 变为 847.452 us，Reduce 阶段由
257.390 变为 141.922 us；这些并行区间不能相加。Reduce 调用累计均值仍约
76.8 us，调用外区间缩短到约 65.3 us；Send 调用外仍约 617.4 us，需进一步细分。

完整报告见验证记录末尾，另保留本轮[数值证据](results/combine-ep16-bs256-5961-f874482-20261220.json)
和 [16 AIV 时间线](results/combine-ep16-bs256-5961-f874482-stage-timeline.svg)。

`combine_ep16_perf.py` 先跑 BS256 两轮正确性门禁，再用官方 msprof 分别包装
每个 native rank，参数 `--task-time=on --ai-core=off --aicpu=off`，每 rank
独立输出目录。每端八进程并发，每 rank 60 轮且逐轮校验；无需改 kernel。
CSV 未自动生成时调用官方 `msprof --export=on`。

只解析 `op_summary*.csv` 中 `pooled_combine_snapshot` 的 `Task Duration(us)`。
要求每 rank 恰有 60 个任务，按开始时间排序、丢弃前 10 个、保留后 50 个；
每轮取 16 rank 最大值，主要统计来自这 50 个最大值。P95 用 nearest-rank。
不要用 Host wall time、launcher 总时长或单 rank 平均值替代。

| EP16 / 每 rank BS256 / H5120 / TopK6，2026-12-19 | 每轮 16 rank 最大 Task Duration |
|---|---:|
| P50 | 1623.321 us |
| 平均 | 1656.684 us |
| P95 | 1907.205 us |
| 最大 | 1929.107 us |

2026-12-20 在 `.62/.63`、业务候选 `e62965095c58f77f7922f2ac360677d163002999`
上完成同一 Shape 的新基线：P50 **1595.223 us**，平均 **1642.062 us**，
P95 **2049.523 us**，最大 **2256.808 us**，50 个逐轮 rank 最大值。
同轮独立 trace 构建的 P50 为 1604.338 us（10 个逐轮最大值），比普通版中位数
高约 0.57%；采样窗口和 profiler 设置不同，不视为单独校准的插桩开销。

诊断记录校验通过，保留 2560 条 AIV 记录，计时跨度与官方耗时的逐 rank
中位比值为 0.998877–0.999090。rank 3 的阶段中位数：Send 初始化完成至
DataDone 1093.380 us；Reduce 等待 Ready 1254.885 us；Reduce 阶段
257.390 us。Send 与 Reduce 等待互相重叠，不能相加。Send 阶段平均约
1015.643 us 位于已计时的发送提交、队列 service、MTE drain 调用之外；
msprof 的 AIV Scalar 比例约 99%。这提示继续细分标量控制/GM 读取路径，
不是证明该时间全部消耗在 URMA 或某个特定轮询函数。

新结果根目录（两端各自保留）：
`/home/cyj/combine-6263-bs256-profile-a1089f4b6d73/`，子目录为
`correctness/`、`baseline/`、`trace/`。完整统计、范围和解释见验证记录；
另保留[选取的数值证据](results/combine-ep16-bs256-6263-20261220.json)和
[16 AIV 时间线](results/combine-ep16-bs256-6263-stage-timeline.svg)。

16 rank 的门禁和全部 960 个 profiled rank-round 均通过。本口径排除 Host 准备、
拷贝、校验、启动，保留 kernel 内通信/等待，不是统一时钟的跨设备端到端时长。
每轮重置/上传、全局退休，是预加载 Mock D/G 的独立 Combine，不覆盖真实 GMM
并发或动态 ring 填充；未做版本性能对比或 profiler 开销校准。

两端均保留日志根目录 `/home/cyj/combine-ep16-bs256-perf-d138999925e1`：

- `correctness/`：门禁的 rank 日志和 `node-summary.json`。
- `profile/ranks/node*/`：`launch.json`、`result.json`、`rank_*.log`。
- `profile/profiler/rank-<global-rank>/`：官方 raw/CSV 数据。
- `profile/node-summary.json`：每 rank 的 50 个原始耗时和统计。

此前 T=8 正确性日志在两端
`/home/cyj/combine-ep16-correctness-30734fba0783-8c5253f4c29b`。
历史绿区会话另存 `combine-ep16-performance-summary.json`，含跨节点合并样本；
新会话没有该文件时读取目标机保留结果，不伪造同名成功汇总。

## 已知故障和恢复

| 问题 | 处理方式 |
|---|---|
| 跳板超时 | 先核对 root、8120、指定私钥；端口 22 超时不证明私钥有误 |
| 找不到 TileXR SDK | 用 `/home/cyj/combine32-compare/install`，不是只查源码目录 |
| SQ/CQ 冲突误报 | `30734fb` 已修复：shared-QP 的 wqn/cqn 可全为 0，按实际缓冲区/控制地址映射身份；不要删独占校验 |
| GM/普通引用编译失败 | 保留现有 GM-qualified 地址/队列 helper 和入口 RunConfig 局部 POD 拷贝修复 |
| 双跳引号 EOF | 复用 deploy.remote；长 Python 走 stdin 帧：十进制字节数、换行、UTF-8 代码、可选 tar，不嵌入 SSH argv |
| EXEC 非零且 stdout 未返回 | 输出留绿区，先读保存证据；失败用短结构化 stderr、保持非零退出，不把业务失败改为 PASS |
| 安静或没有 ACK | 本轮默认只回最终 RESULT；不代表没执行，不能重发启动 |
| 超时/断线/导出失败 | 先读 receipt、日志和本任务进程状态，确认前次影响，再决定后续；不盲重放部署或 NPU 测试 |
| Hub messages/events 持续 HTTP 302 | 已见目标 `/proxycontrolwarn/httpwarning_2970.html`；浏览器可达不能证明 API 正常。Bridge 1.0.2 含对应提示确认处理，升级后以真实 OPEN 和执行 RESULT 验证恢复 |
| 打点身份/顺序校验失败 | 早期本地 Record 聚合对象的导出得到重复计时值；只改为退休时 typed store 仍失败。`e629650` 改为每 AIV 向私有 GM 槽直接记录阶段事件，已通过 `.61` EP8 自检，不能引用旧失败记录推断耗时 |

Bridge 在绿区会话目录的 `runs/<task_id>/<iteration>/execution/` 保存
`execution.json`、`stdout.log`、`stderr.log`、`script-source.json`。恢复先读这些
具体文件或目标 receipt/summary，返回有界结构化证据。direct 成功需退出 0、
有界 UTF-8 stdout、空 stderr；失败 stderr 控制在约 3 KiB，详细日志留绿区。
不导出完整环境、RootInfo、私钥或大量原始日志。

用户另授权清理 `.63` 的 `/home/cyj`。2026-12-20 已移除四份失败的旧任务
源码/构建副本：`79e43c38a706`、`79e43c38a706-lf`、`8dba15f0ce95-lf`、
`e51868ada6c3-lf`，均位于 `DeepGEMM-Ascend-combine-` 前缀目录下。
删除前核对 manifest、源码、无活动引用，并把清理清单及构建证据保存在
`/home/cyj/combine-cleanup-evidence-20261220-1797737954`。
当时可用空间增加 38,490,112 B（约 36.7 MiB）；这不是当前剩余空间值。
成功基线、SDK 和其他用户任务未作为清理对象。授权路径内未发现单个分配空间
超过 64 MiB 的文件，不据此推断根盘的其余占用，也不扩展清理范围。

每次新 task/event ID；同一 task 的下一 iteration 必须等前次结束。EXEC 不加
`target`、`repository`、`workdir` 或顶层 `revision`。旧聊天协议使用完整独立
final 消息，不在 JSON 前后附说明。新版发送器也不能用 `cross-zone-send - < 文件`；
长脚本走 Git 快照。测试/构建使用有界前台执行，不启动 HAPI 后台 job。

蓝区还存在无关未跟踪旧草稿：
`deep_gemm/include/deep_gemm/megamoe_pooled/combine/{local,progress,snapshot}.hpp`
和 `tests/pooled_combine/`。保留它们，不 `git add .`，不拿旧 draft benchmark
替代新 Runner，也不因本任务清理删除它们。
