# Pooled Combine 绿区连接与 EP16 测试交接

更新于 2026-12-19。本轮 EP16 正确性和 BS256 性能测试均已完成，没有本任务
残留测试进程或待恢复执行。接手 agent 可按本文重新连接并启动新的测试；
历史连通性、占用状态和部署目录仍需在启动前核实。

## 从哪里开始

1. 阅读当前安装的 `cross-zone-development`、`ascendc-npu-status` 技能；修改
   AscendC 时使用最新 LingquLab AscendC 技能，运行失败时使用 `ascendc-runtime-debug`。
2. 让绿区 Bridge 绑定**当前 HAPI 会话**，等该会话收到真实 OPEN。
3. 取得下文已成功运行的操作脚本包，并发布到当前会话 UUID 同名分支。
4. 复测 BS256 基线：依次执行 `combine_ep16_perf_preflight.py`、
   `combine_ep16_perf.py`。测试新提交：使用 `combine_ep16_correctness.py`。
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
| 绿区 Bridge 插件 | `C:\Users\c00838614\.codex\plugins\cache\lingqulab\cross-zone-development\0.9.1` |
| 跳板 SSH | **`root@7.221.134.132:8120`** |
| 绿区已有私钥路径 | `C:\Users\c00838614\.ssh\codex_tilexr_ep_demo_ed25519` |
| 节点 0 | `root@7.248.102.61:22`；global rank 0–7，device 0–7 |
| 节点 1 | `root@7.248.102.62:22`；global rank 8–15，device 0–7 |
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

POD3 `.57`–`.64` 均曾连通，本轮只使用 `.61/.62`。两端没有 Git。
`/home/cyj/TileXR` 是源码目录，不能代替已安装 SDK。两端已验证的
`libtile-comm.so` SHA256 为
`ce5567f8e3d117a7b443095f49a37917ebcc0450d4ceb094c0afed3b6619104b`；
未记录这个安装包的源码 commit，不要宣称它就是当前 TileXR main。

## 连接当前 HAPI 会话

绿区操作人员从授权工作目录运行：

```bash
cd /d/1-code/261219_combine_16aiv
bash /c/Users/c00838614/.codex/plugins/cache/lingqulab/cross-zone-development/0.9.1/start-bridge.sh \
  open '<当前 HAPI 会话 URL 或 UUID>'
```

插件升级后使用实际安装路径和对应技能。本轮 Bridge 0.9.1 的 OPEN 声明
`exec.git-session.v1`，没有 `send.codex-command.v1`，因此通过独立 final 消息的
`CROSS_ZONE` JSON 发 EXEC，结束 turn 后等待 Bridge 以 user 消息返回 RESULT。
新 Bridge 如果提供命令发送能力，按当前技能优先使用 `cross-zone-send`。

历史会话 UUID 为 `0129d30c-f09a-4217-883b-ff99ed6b1ebf`，也是脚本来源分支名。
**新 agent 不应把新 Bridge 绑定到这个旧会话**，也不粘贴历史 OPEN 冒充连接。
`/sessions/<id>` 是 HAPI 会话引用，不是本地文件。

## 已成功运行的操作脚本包

脚本在 [LingquLab/CrossZoneScript](https://github.com/LingquLab/CrossZoneScript)，
完整快照为
[`7ae06b763ee2fdd6d547962db30edf4bbdd8b95f`](https://github.com/LingquLab/CrossZoneScript/tree/7ae06b763ee2fdd6d547962db30edf4bbdd8b95f)。
不要依赖本轮蓝区 `/tmp`；下列模块相互 import，需要保留依赖包。

| 文件 | 用途 / 注意事项 |
|---|---|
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

性能脚本固定引用已测 `30734fb` 目录和产物哈希。测试新代码或其他 Shape 时，
在蓝区修改参数、路径、哈希及样本期望，发布新脚本 SHA；不能沿用旧版本后声称新提交通过。

### 在新会话发布脚本

按当前跨区技能的 session-scripts 规则操作。可以浅 fetch 固定快照并审阅：

```bash
task_script_checkout=$(mktemp -d)
git -C "$task_script_checkout" init --quiet
git -C "$task_script_checkout" config --local user.name Codex
git -C "$task_script_checkout" config --local user.email codex@openai.com
git -C "$task_script_checkout" remote add origin https://github.com/LingquLab/CrossZoneScript.git
git -C "$task_script_checkout" fetch --depth=1 origin 7ae06b763ee2fdd6d547962db30edf4bbdd8b95f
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
`revision` 属于脚本参数，不放 EXEC 顶层。部署器当前要求候选等于业务分支远端
tip；传历史非 tip 提交会被拒绝，需明确调整部署逻辑或复用已验证产物。

## 已测版本、部署与本地启动

两端均保留 `/home/cyj/DeepGEMM-Ascend-combine-30734fba0783`，有
`.combine-deployment.json` 和 `.build/pooled_combine/` 产物。完整已测代码 SHA：
`30734fba0783ca100ed870a3d8d99407ce8a6bc3`。交接前分支 HEAD
`baef2031e0d63c826b7591aa6e722dd119f20a4b` 及本交接新增提交仅更新文档。
不要把文档版本误写成重新跑过的代码版本。

| 产物 | 字节数 | SHA256 |
|---|---:|---|
| `combine.o` | 60240 | `440106ccff57711592faa0db9c2fc829673a89fae6f112fbf271194bae80c313` |
| `combine_distributed_host` | 82008 | `c5e7a7aeb452dc52a3c8384ac5973e4da6479398bae3a069945b5df1ca578dd0` |

部署由绿区导出指定提交的 tar，经跳板传输，在 `/home/cyj` 临时目录安全解包、
逐文件校验后重命名到带 SHA 的目录，无需目标机 Git 或安装依赖。不覆盖已有用户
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

先检查 `.61/.62` 的设备 0–7。健康 OK 不等于空闲；busy 可按已有检查器有界等
120 秒，unknown 不能当 idle。本轮曾在检查空闲后的构建期间重新遇到占用，因此
脚本改为**构建完成后等待空闲，立即并发启动**。不重置硬件或结束其他任务来抢卡。

节点 0 的 BS256 两轮正确性命令如下，节点 1 **同时**执行并改 `--node-rank 1`：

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

Bridge 在绿区会话目录的 `runs/<task_id>/<iteration>/execution/` 保存
`execution.json`、`stdout.log`、`stderr.log`、`script-source.json`。恢复先读这些
具体文件或目标 receipt/summary，返回有界结构化证据。direct 成功需退出 0、
有界 UTF-8 stdout、空 stderr；失败 stderr 控制在约 3 KiB，详细日志留绿区。
不导出完整环境、RootInfo、私钥或大量原始日志。

每次新 task/event ID；同一 task 的下一 iteration 必须等前次结束。EXEC 不加
`target`、`repository`、`workdir` 或顶层 `revision`。旧聊天协议使用完整独立
final 消息，不在 JSON 前后附说明。新版发送器也不能用 `cross-zone-send - < 文件`；
长脚本走 Git 快照。测试/构建使用有界前台执行，不启动 HAPI 后台 job。

蓝区还存在无关未跟踪旧草稿：
`deep_gemm/include/deep_gemm/megamoe_pooled/combine/{local,progress,snapshot}.hpp`
和 `tests/pooled_combine/`。保留它们，不 `git add .`，不拿旧 draft benchmark
替代新 Runner，也不因本任务清理删除它们。
