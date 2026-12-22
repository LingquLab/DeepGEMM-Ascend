# EP32 / BS1024 / TopK6 / 单卡 6 专家 Combine-Only 实测（8+8）

基于 `codex/megamoe-pooled-combine`（基础提交 `1827f4935b97df298afcaa0df541cbb6e7c0aab2`）完成 32P、BS1024 与单卡多专家适配后，在 4 机 32 张 Ascend950DT 上完成 8+8 核数配置的性能模式（`plain`）和 Profiling 模式（`d7`）实测，全部 32 rank 正确性校验与占用监控均通过。

## 环境与统计口径

- 分支：`codex/megamoe-pooled-combine`；实现：`pooled-combine-i5`（默认开启 I5 Peer 模板复用）。
- 硬件与工具链：4 节点 × 8 张 Ascend950DT（32P，超平面网络），CANN `9.2.2`，TileXR SDK `tilexr-sdk-2018be38c187`。
- 负载配置：EP32（`nnodes=4`），单卡 6 专家（`num_experts=192`，每卡 48 个 routed block），BS1024/rank（全局 32768 token），TopK6，H5120，BF16，Shared=0，RMS 关，16 AIV（8 Send + 8 Reduce），WQE32，全宽归约，逐轮时钟对齐（`clock-align-mode=each`）。
- 统计方式：`plain` 为 10 轮预热 + 20 轮正式（`--ai-core=off`）；`d7` 为 3 轮预热 + 10 轮正式（`--ai-core=on --aic-metrics=PipeUtilization`）。按精确 Combine 入口名筛选，各 rank 按启动时间排序并丢弃预热轮后，每轮取 32 rank 最大 `msprof Task Duration(us)` 计算 P50 / Mean / P95 / Stddev，排除时钟算子与 Host 会合。

## Kernel 性能总览（μs）

| Send+Reduce | 模式 | 正式轮数 | P50 | Mean | Min | P95 | Max | Stddev | `first_us` | `setup_host_us` | `setup_device_us` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8+8 | `plain` | 20 | **832.479** | **832.518** | 829.969 | 834.935 | 836.480 | 1.439 | 1026.432 | 632.417 | 58.408 |
| 8+8 | `d7` | 10 | **857.557** | **857.938** | 856.947 | 861.407 | 861.407 | 1.251 | 1094.768 | 1006.269 | 55.689 |

- 有效载荷估算（`plain` P50 = `832.479 us`）：每 rank 发送 `1024 × 6 × 5120 × 2 B = 62.91 MB`，其中跨机 URMA 占 `24/32 = 75%`（`47.19 MB`），对应单卡总发送有效带宽约 `75.57 GB/s`，跨机 URMA 单向有效带宽约 `56.68 GB/s`。
- `d7` 相对 `plain` P50 差值 `+25.078 us`（`+3.01%`）；两者采样窗口、轮次和 `msprof` 参数不同，不能视为纯打点开销。

## D7 阶段拆解（8+8，μs）

| 指标 | 样本数 | Min | Mean | P50 | P95 |
|---|---:|---:|---:|---:|---:|
| `send.init`（总初始化） | 2560 | 5.935 | 6.601 | 6.592 | 6.981 |
| `send.config` / `send.io` / `send.peers` | 2560 | 3.897 / 0.195 / 1.571 | 4.235 / 0.203 / 1.987 | 4.208 / 0.202 / 1.960 | 4.492 / 0.208 / 2.316 |
| **`send.data`** | 2560 | 627.952 | **666.585** | **668.700** | 692.816 |
| `send.init_to_first_wqe` | 2560 | 10.024 | 12.379 | 12.155 | 15.275 |
| `send.first_wqe_to_db` | 2560 | 17.219 | 26.118 | 25.052 | 33.579 |
| **`send.db_span`**（首末数据门铃跨度） | 2560 | 544.966 | 596.273 | **599.320** | 627.349 |
| `send.last_db_to_cqe` | 2560 | 10.858 | 19.305 | 21.313 | 25.598 |
| `send.last_cqe_to_data_done` | 2560 | 9.918 | 12.511 | 12.474 | 15.094 |
| `send.gather`（卡内 Send 汇合） | 2560 | 0.674 | 17.575 | 12.497 | 42.385 |
| `send.notify`（Ready 通知） | 2560 | 22.204 | 25.044 | 24.922 | 27.065 |
| `data0.sq_copy` / `data0.doorbell` / `data0.db_to_cqe` | 2560 | 0.153 / 0.003 / 19.074 | 0.351 / 0.004 / 53.696 | 0.203 / 0.004 / 55.477 | 1.765 / 0.004 / 62.909 |
| `ready.db_to_cqe` | 2560 | 5.798 | 7.711 | 7.470 | 9.544 |
| `reduce.init` | 2560 | 4.538 | 5.159 | 5.179 | 5.461 |
| `reduce.ready_spread` | 2560 | 28.028 | 37.716 | 37.337 | 44.512 |
| `reduce.local_last_db_to_all_ready` | 2560 | 38.129 | 68.734 | 69.052 | 88.045 |
| `remote.last_data_db_to_all_ready` | 61440 | 36.473 | 68.734 | 69.501 | 87.712 |
| `remote.ready_db_to_seen` | 61440 | 1.112 | 5.650 | 5.602 | 9.152 |
| `remote.clock_halfwidth` | 61440 | 1.374 | 3.875 | 3.683 | 4.968 |
| `reduce.ready_to_prefetch` / `ready_to_emit` | 2560 | 2.471 / 3.123 | 3.042 / 4.184 | 3.037 / 4.235 | 3.437 / 4.970 |
| **`reduce.ready_to_done`** | 2560 | 109.177 | **114.959** | **114.996** | 117.909 |
| `reduce.active_per_token` | 2560 | 0.831 | 0.874 | 0.875 | 0.897 |

### Rank 0 `msprof PipeUtilization`（正式 10 轮中位数）

- `Task Duration`: `851.721 us`；`aiv_time`: `851.420 us`
- `aiv_scalar_ratio`: `94.7%`（`806.156 us`）
- `aiv_mte2_ratio`: `10.4%`（`88.776 us`）
- `aiv_mte3_ratio`: `7.7%`（`65.276 us`）
- `aiv_vec_ratio`: `4.1%`（`34.637 us`）
- `aiv_icache_miss_rate`: `0.5%`

### 关键观察

1. **Send 侧主导端到端耗时**：8+8 配置下 `send.data` P50 为 `668.70 us`（约占 78%），而 `reduce.ready_to_done` 仅 `115.00 us`（每 Reduce 核 128 token，`0.875 us/token`）。相比 BS256，BS1024 的 Send 数据推进占比更高，后续可进一步对比 `10+6`、`12+4` 核数配比。
2. **I5 Peer 模板复用有效**：32P 场景下 `send.peers` P50 仅 `1.96 us`，`send.init` 整体 `6.59 us`。
3. **跨卡尾差来源**：10 轮最慢 rank 的最后到达来源 `last_source` 均落在各节点的 `local_rank=0`（rank 0 / 16 / 24），同时卡内 `send.gather` P95 达 `42.39 us`，体现不同 Send 核之间完成时间存在一定不均衡。

## 构建哈希与复测命令

- `plain`：`combine.o` `6286d1d769bf95a632114a8935efefbaae36b3b1b844a65aad129b7d250a07bd`；`combine_distributed_host` `bc2c24307967d81d3584e895b776826c3e4daca96deef3d1f4e291c12184ec9b`
- `d7`：`combine.o` `10a8403d447d3e5fb99e626bb697635879c758e4e3e17866a9c2cc09d22e3f4c`；`combine_distributed_host` `ce0536dd927033665727a4c20549a830f36d87565f64e6cba8e045542c98f4a8`

```bash
source /usr/local/Ascend/cann-9.2.2/set_env.sh
export TILEXR_PREFIX=/path/to/tilexr-sdk
export COMBINE_SEND_WORKERS=0 COMBINE_SLICE_CHANNELS=0
python3 tests/megamoe_pooled/run_combine_profile.py build --mode plain
python3 tests/megamoe_pooled/run_combine_profile.py build --mode d7

# 4 个节点分别设 NODE_RANK=0..3，MASTER_ADDR 设为节点 0 的 IPv4
python3 tests/megamoe_pooled/run_combine_profile.py run "$NODE_RANK" "$MASTER_ADDR" \
  --nnodes 4 --tokens 1024 --topk 6 --hidden 5120 --local-experts 6 --aivs 16 --mode plain
python3 tests/megamoe_pooled/run_combine_profile.py run "$NODE_RANK" "$MASTER_ADDR" \
  --nnodes 4 --tokens 1024 --topk 6 --hidden 5120 --local-experts 6 --aivs 16 --mode d7
python3 tests/megamoe_pooled/run_combine_profile.py summary node0.json node1.json node2.json node3.json
```

- 选定数值证据：[ep32-bs1024-e6-selected-evidence.json](ep32-bs1024-e6-selected-evidence.json)
- HAPI 回执：`ep32-run-plain` (`green-873e85cd4d164432ba8feeb732956c67`)、`ep32-run-d7` (`green-cf4711848cfe4ba28ffb98de21068b00`)、`ep32-relaunch-train` (`green-79eff094dd24413e950c006aeaf00e1d`)。
