# MegaMoE Sentinel no-sync 双机 16P Combine-only

## 脚本用法

`run-case.sh` 在每台节点上检查 8 张 NPU 的进程占用并持有测试锁，再用 `bench.py` 启动 8 个 rank。脚本通过 TileXR 建立通信域，为 Combine 准备专家输出和路由元数据，以 BS32 运行 10 轮预热和 30 轮测量。Sentinel 用例显式启用哨兵并交替使用两个接收 bank。 [run-case.sh](../../scripts/profiling/combine_only/run-case.sh) · [bench.py](../../scripts/profiling/combine_only/bench.py)

### 准备两台节点

每台节点准备 8 张 Ascend 950DT、可互通的通信网卡、CANN、Python 及配套的 torch 和 torch-npu。TileXR 的源码和安装目录需匹配。设置 `$GLOO_SOCKET_IFNAME` 为双机通信网卡，并通过环境脚本设置 CANN 和 TileXR 所需的运行时环境。

加载编译环境后，从仓库根目录执行下列命令。`$RESULT`、`$TILEXR_SOURCE` 和 `$TILEXR_INSTALL` 都使用绝对路径。`$RESULT` 是新建的测试目录。两台节点各准备一份相同版本的快照，也可以在一台节点打包后把归档复制到另一台。

```bash
repo="$PWD"
mkdir -p "$RESULT"
for variant in pr3-package sentinel; do
    case "$variant" in
        pr3-package) revision=2e382568da63fe28f45f4397949465a0d20980e1; work="$RESULT/pr3-work" ;;
        sentinel) revision=da1d751331e2d0ae9309a93a81076ac10b59be59; work="$RESULT/sentinel-work" ;;
    esac
    snapshot=$(bash scripts/package_megamoe_run.sh "$repo" "$revision" "$(command -v python3)" "$RESULT/packages")
    mkdir "$RESULT/$variant"
    tar -xzf "$snapshot.tar.gz" -C "$RESULT/$variant"
    mkdir -p "$work/TileXR/include"
    ln -s "$TILEXR_INSTALL" "$work/install"
    ln -s "$TILEXR_SOURCE/include/tilexr" "$work/TileXR/include/tilexr"
    ln -s "$RESULT/$variant/deep_gemm/include/deep_gemm" "$work/TileXR/include/deep_gemm"
done
```

调用脚本时，两台机器使用相同的 `$MEGAMOE_MASTER_ADDR`（节点 0 的通信地址）、用例名、端口和通信域。节点 0 的 `$NODE_RANK` 设为 0，节点 1 设为 1。已加载运行环境时可省略 `$MEGAMOE_ENV_FILE`。

```bash
MEGAMOE_MASTER_ADDR="$MASTER_ADDR" MEGAMOE_ENV_FILE="$ENV_FILE" \
    bash scripts/profiling/combine_only/run-case.sh "$RESULT" "$NODE_RANK" sentinel-urma 59913 293
```

| 用例名 | 代码快照 | 后端 | 示例端口 | 示例通信域 |
| --- | --- | --- | ---: | ---: |
| pr3-mte | PR3 | MTE | 59910 | 290 |
| sentinel-mte | Sentinel no-sync | MTE | 59911 | 291 |
| pr3-urma | PR3 | URMA v0 | 59912 | 292 |
| sentinel-urma | Sentinel no-sync | URMA v0 | 59913 | 293 |

每组各节点的结果保存在 `$RESULT/<用例>/node<节点 rank>/`。重测时可使用新目录，或给用例名增加中间标识，例如 `sentinel-repeat-urma`。保留 `pr3-` 或 `sentinel-` 前缀来选代码版本，保留 `-urma` 后缀来选 URMA。

- `run.log` 和 `exit` 分别记录节点日志和退出码。
- `rankXX.json` 记录每轮的 NPU Event 延迟、bank、epoch 和时钟对齐信息。URMA 用例还记录实际与预期跨机发送行数。
- `rankXX-phase.npy` 和 `rankXX-phase.json` 保存最后一轮的原生 phase trace 和时钟对齐元数据。

当前性能脚本省略逐轮 CPU 参考值计算、输出回读对拍和哨兵恢复回读。它在每轮生成专家输出、执行 rank barrier，并对齐 NPU 时钟。NPU Event 在对齐放行后记录 Combine 的单次执行时间。

## 16P 实验记录

2026-12-12 完成 PR3 MTE、PR3 URMA 和 Sentinel MTE，2026-12-14 补完 Sentinel URMA。双机各用 8 张 Ascend 950DT，运行环境为 CANN 9.3.0、Python 3.12.14、torch 2.12.0+cpu 和 torch-npu 2.12.0.post2。TileXR 基于 PR268 的 `365cb557`。PR3 使用 `2e38256`，Sentinel no-sync 使用 `da1d751`。测试参数为 H5120、I2304、E384、TopK6、Shared1、BF16 和均衡路由。

每组共校验 640 条 rank 记录，覆盖 10 轮预热及 30 轮测量。四组均无输出不匹配或 NaN。两组 Sentinel 的 2B 哨兵恢复均通过检查，两组 URMA 每轮每 rank 均跨机发送 96 行。延迟统计汇总 16 个 rank 的 464 个样本，排除了最后一轮 profiling。

| 版本 | 后端 | P50（μs） | P95（μs） | 最大值（μs） | Perfetto 文件名 |
| --- | --- | ---: | ---: | ---: | --- |
| PR3 `2e38256` | MTE | 29.311 | 30.402 | 30.916 | `pr3-mte.trace.json` |
| Sentinel no-sync `da1d751` | MTE | 26.814 | 27.754 | 31.232 | `sentinel-mte.trace.json` |
| PR3 `2e38256` | URMA v0 | 127.781 | 130.556 | 131.381 | `pr3-urma.trace.json` |
| Sentinel no-sync `da1d751` | URMA v0 | 124.169 | 128.749 | 22,764,035.156 | `sentinel-urma.trace.json` |

Sentinel URMA 在轮次索引 33 时，16 个 rank 都测到约 22.76 秒。表中保留了这轮样本。其余未开启 profiling 的测量轮最大值为 131.882 μs。四份 trace 均来自各自最后一轮，异常轮未采集 phase trace，原因待定位。

上述结果来自仍逐轮对拍和回读哨兵的实验脚本。当前脚本删除回读后尚未重新测量。历史记录中正常相邻轮次的时钟放行点间隔约 222 ms。
