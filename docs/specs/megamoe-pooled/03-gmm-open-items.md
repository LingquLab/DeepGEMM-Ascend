# ③ GMM 模块内部实现待确认项（v2 定稿对齐版）

- **模块**：③ GMM（G 池，AIC；兼公共头 `common.hpp` 维护方）
- **适用范围**：全部 16 项跨模块公共决策（`MM-001`~`MM-016`）已在 `codex/megamoe-pooled-dev`（`8b61894`）终审定稿，详见 [方案细化待定文档](方案细化待定文档.md) 与 [总设计 v2](README.md)。本文件仅保留**只影响 ③ GMM 内部实现及公共头局部细节、不改变 v2 跨模块协议**的确认项。
- **详细设计正文**：见 [03-gmm.md](03-gmm.md)。

---

## 1. 模块内部待确认项清单

| 编号 | 级别 | 待确认项 | 推荐方案 | 备选方案与权衡 |
|---|---|---|---|---|
| I-01 | P1 | `ExpertBlockCount[L]`（128 B 槽）的就绪编码方式 | 槽内前 8 B 放 `{uint32_t count; uint32_t ready_epoch;}`：D 先写 `count`（含 0）→ `DSB_DDR` → `asc_store_dev(&ready_epoch, epoch)`，G/W 观察 `ready_epoch == epoch` 即读 `count` | 用单字 `uint32_t` 的高位 bit31 作为到达位（需掩码，且跨 epoch 必须严格清零） |
| I-02 | P1 | 多 AIC 调度架构 | **协作式 Try-Lock 状态机 + 双 Locality Domain 亲和队列 + 空闲窃取**（全 AIC 参与计算，无专用核浪费，支持 `N_G ∈ [1, 32]`，单状态机严格保证 3+3 槽 `WReady→WFree` 乒乓步进） | 专用 1 AIC 调度 + 31 AIC 计算（损失 3.1% 算力且 `N_G=1` 需特判） |
| I-03 | P1 | `common.hpp` 是否预留终版 A1 行信号区 | **✅ 已拍板：初版仅按 A2 实现（`W1Ready[3]`/`W2Ready[3]`/`W1Free[3]`/`W2Free[3]`），不做 A1 预留**，待初版结果出来后再评估方案演进 | — |
| I-04 | P1 | 空专家的 `W1Free`/`W2Free` 步进策略 | 无论 `ExpertBlockCount[e]` 是否为 0，G 一律等 `W{layer}Ready[slot] == round` 到达后再发 `W{layer}Free[slot] = round`，杜绝连续空专家（如 `e=0` 与 `e=3` 均空）覆盖旧代次导致 W 卡死 | 若允许不等就绪直接发释放，需改为“单调 `>=` 比较”而非 v2 的精确相等 |
| I-05 | P2 | 首版内部优化开关 | 默认开启 **Shared 优先 + 双 Domain 亲和队列**（`Opt-1`）与 **GMM2 固定升序 K 累加**；**动态 L2 提示**（`Opt-3`）与 **延迟 Fixpipe 发布**（`Opt-4`）做编译/运行期开关留待 A5 实机消融 | 全部先走最简同步基线再逐项加优化 |
| I-06 | P2 | **Opt-5**（同专家 2-Block N256 L1B 复用）推进节奏 | 单块 N512 路径在 A5 实机跑通后，先写独立最小化 Demo 实测 `N256` 2D DMA 复用吞吐收益，确认正收益再合入主路径 | 首版直接实现双路径（复杂度较高） |
| I-07 | P2 | 设备侧细分计时方案 | 参考 TileXR [phase_trace.hpp](../../../deep_gemm/include/deep_gemm/ep64_dispatch/phase_trace.hpp) 实现编译期可选（默认关闭零开销）的每 AIC 无锁事件追踪 | 复用既有 `mega_moe_timer_device.hpp`（需改造原 1+2 绑定槽位） |

---

## 2. 建议开工顺序（供确认）

因五模块均依赖 ③ 优先冻结公共头文件（见 `README.md §6` 与 `MM-013`），建议按以下顺序推进实现：
1. **第一步（优先交付公共基础）**：实现 `deep_gemm/include/deep_gemm/megamoe_pooled/common.hpp` 及五池共用的字节级布局/校验 CPU 单测 `tests/megamoe_pooled/test_common_layout_cpu.cpp`（并可尽早合入 `codex/megamoe-pooled-dev` 解除其余四池联调阻塞）。
2. **第二步（GMM 核心与模拟验证）**：实现 `gmm_scheduler.hpp`、`gmm_kernel.hpp` 及多线程 CPU 功能/协议/边界测试 `tests/megamoe_pooled/test_gmm_cpu.cpp`（覆盖 `README.md` 两个共同验收样例、对角权重零容差、随机非均匀 scale、3+3 槽轮转、连续空专家、shared 零拷贝、`F=2`、`B=1` 与大 `B`、异常注入）。
3. **第三步（Ascend A5 实机探针与性能基准）**：提供 `tests/megamoe_pooled/gmm_npu_probe_bench.asc` 及 Host 驱动，待接入 A5 实机运行可见性探针（`MM-002`）及冷/热 L2 性能扫描。
