# ④ SwiGLU 模块评审结果与公共待确定项

对应基线：`docs/specs/megamoe-pooled/README.md`、`04-swiglu.md`（v1，提交 `b461f58`）
评审方：④ SwiGLU（S 池）

**原则说明**：多核调度去重（避免重复轮询 `PlanReady[s]` 触发代次跳变误报）、`Row[s,m]` 20 B AoS 连续读取与 UB 提取、`TILE_M` 解耦三流水、`nblocks == 0` 空块核对等均在 S 模块内部闭环，不请求改动公共接口。以下仅列出影响跨模块读写正确性或需要上下游共同锁定的公共待确定项与同步边界。

---

## 一、公共待确定项（需项目负责人与相关模块共同确认）

### 1. 信号数组步长与跨核/跨引擎可见性指令规范（涉及全体五池）

- **现状与风险**：
  - `README.md` §5.1 规定 `GUReady[B, Amax]`、`ActReady[B, Amax]`、`ZReady[B, O]` 等信号为“单独对齐的 32 位 GM 字，按下标顺序紧排”（步长 4 B）。
  - Ascend A5 标量 D-Cache 行宽为 64 B、L2 Cache sector 为 128 B。当两个 AIV 并发写同一行块相邻片 `ActReady[s, 0]` 与 `ActReady[s, 1]`（或两 AIC 写相邻 `GUReady[s, a]`）时，若某核使用了普通标量写 + `dcci` 刷写整行，会覆盖同 cache line 内的邻居信号，导致下游死锁。
  - 同时，现有路径通过 `L0C -> UB` 直传，`v1` 新增了 **AIC `FIX -> GM (GU)` → AIV `MTE2/MTE3 (S)` → AIC `MTE2 (X2/SF2)`** 跨引擎路径，需锁定具体的 release/acquire 指令序列。
- **建议修改 / 锁定方案（二选一）**：
  - **方案 A（推荐）**：将多核并发写的高频二维信号（`GUReady`、`ActReady`、`ZReady`、`WReady`）每个信号字对齐到 `64 B` 或 `128 B`（参照现有 `layout::Buffer<uint32_t, kL2SectorBytes>`），从物理地址上消除跨核伪共享（以样例 `B=16, Amax=18` 计仅增加约 36 KiB GM）。
  - **方案 B（若保持 4 B 紧排）**：在公共头文件和同步原语中强制规定：
    1. 所有信号写方必须先等待对应 `PIPE_MTE3`（或 AIC `PIPE_FIX`）与 `PIPE_MTE2` 读完成汇合到 `PIPE_S`，执行 `asc_sync_data_barrier(DSB_DDR)`，再调用 `asc_store_dev(sig_ptr, val)`（32 位直写，禁止使用普通赋值或 `dcci`）；
    2. 所有信号读方必须使用 `asc_load_dev(sig_ptr)` 轮询，观察到预期代次后执行 `asc_sync_data_barrier(DSB_DDR)`，再发射后续 `MTE2` 加载；
    3. 上述 `AIC(FIX) ↔ AIV(MTE2/MTE3) ↔ AIC(MTE2)` 指令组合需在 Ascend A5 实机上做最小化 Probe 校验。

### 2. `F=2` 混合模式下 `X2` 与 `SF2` 物理步长的显式锁定（涉及 ③ GMM ↔ ④ SwiGLU）

- **现状与风险**：
  - `README.md` §4.2 规定 `X2` 为 `E4M3FN[B, 128, Jmax]`、`SF2` 为 `int16[B, Jmax/64, 128]`，“shared 和 routed 共用物理步长”。
  - `04-swiglu.md` 说明了“尾块的 SF2 步长仍是 128”，`03-gmm.md` 未显式写出 routed 块在 `F=2`（`J = I = Jmax/2`）时的 `X2` 行步长和 `SF2` 块间步长，联调时易误用 `J` 替代 `Jmax`。
- **建议锁定**：
  - 在公共布局头文件及 `03-gmm.md`、`04-swiglu.md` 中显式约定任意块 `s` 的字节偏移计算公式：
    - `X2(s, m, 256*a + c)` 字节偏移 = `((s * 128 + m) * Jmax + 256 * a + c)`（`X2` 行步长恒为 `Jmax` 字节）；
    - `SF2(s, 4*a + p, m)` 元素偏移 = `((s * (Jmax / 64) + 4 * a + p) * 128 + m)` 个 `int16`（pair 步长恒为 `128` 个 `int16`，块步长恒为 `(Jmax / 64) * 128` 个 `int16`）；
    - routed 块仅读写前 `A = I / 256` 片，尾部 `[A, Amax)` 片不读不写。

### 3. `GU`、`X2`、`SF2` 跨模块 L2 Cache 策略约定（涉及 ③ GMM ↔ ④ SwiGLU）

- **现状与风险**：
  - 样例规模下 `GU` 单块有效容量达 `1.125 MiB`（`A=9`），`X2 + SF2` 单块为 `306 KiB`（`F≤1`）。若生产方绕过 L2 或消费方长期保留一次性数据，会引发额外 HBM 往返或将权重挤出 128 MiB L2 Cache。
- **建议锁定**（待实机消融后定值）：
  - `GU`（GMM1 单写、S 单读）：GMM1 写 `GU` 优先采用保留 L2 的缓存模式（如 `NORMAL_LAST_VICTIM`），S 消费 `GU` 时采用读后不保留或低优先级模式（`NOTALLOC_DROP` / `NORMAL_FIRST_VICTIM`）。
  - `X2` / `SF2`（S 写完即交 GMM2 多个输出片读取）：沿用现有 `kWriteThroughShare`（`asc_store_l2_cache_mode(12)`）或 `NORMAL_LAST_VICTIM`，GMM2 读采用 `NORMAL_LAST_VICTIM`。

### 4. `Error[pool]` 与 `Abort[pool]` 公共定义及轮询退出约定（涉及全体五池，由 ③ 提供公共定义）

- **现状与风险**：
  - `README.md` §5.4 规定各等待点均须响应本地和对端 `Abort`，且每池有独立 `Error[pool]`，但目前公共结构体偏移、位宽与清零时机尚未给出头文件定义。
- **建议确认**：
  - 由 ③ 在公共头文件统一定义 `Error[5]`、`Abort[5]` 的字段布局、字节偏移和初始清零约定；各池所有阻塞轮询点（S 侧包括 `PlanReady`、`GUReady`、`DEnd`）定期检查任意池 `Abort` 标志，命中后停止领新任务、等待本核在途 `MTE2/MTE3` 排空后退出。

---

## 二、SwiGLU 与上下游同步协议及边界定稿方案

在不改动现有 v1 公共字段的前提下，S 与 ① Dispatch（D）、③ GMM1（G1）、③ GMM2（G2）按以下边界与协议协同：

### 1. 数据与职责边界

| 交互边界 | 读/写数据 | 边界承诺 |
|---|---|---|
| **D → S** | 读 `Block[s]`、`Row[s, 0..valid-1].alpha`、`nblocks` | S 仅在 `PlanReady[s]==g` 后读元数据；`kind==1`（shared）跳过 `Row`；不修改描述符、不写 `Free[s]` |
| **G1 → S** | 读 `GU[s, a, 0..valid-1, 0..511]` | S 等 `PlanReady[s]==g` 且 `GUReady[s,a]==g` 后仅读有效行，不修改 `GU`，支持各 `a` 乱序到达 |
| **S → G2** | 写 `X2[s, 0..valid-1, 256a..256a+255]`、`SF2[s, 4a+0..3, 0..valid-1]` | S 在同片全部 `X2` 与 `SF2` 均对 G2 可见、且结束本片对 `GU` 与 `Row` 的读取后，发布 `ActReady[s, a] = g` |
| **S ↔ W/C** | 无直接交互 | S 不发块级完成信号；当 `b` 的全部 `A` 个 `ActReady[s, a] = g` 发出后，S 对槽 `s` 本代访问即彻底终止 |

### 2. S 池单块到片级推进流程

1. **块发现（S 池内闭环去重）**：S 池内部由单一块发现者按逻辑块 `b`（`s = b % B`, `g = 1 + b / B`）用 `asc_load_dev` 轮询 `PlanReady[s] == g`，经 `DSB_DDR` 后读取校验 `Block[s]`，将其拆分为 `A = (kind ? F * I : I) / 256` 个片任务写入 S 池内部任务队列，供池内所有 AIV 并行消费。其余 AIV 不直接轮询 `PlanReady[s]`，从而在 `B=1` 复用时避免慢核误判跨代跳过。
2. **片计算与发布**：任意 AIV 领取 `(b, s, g, kind, valid, a)` 后，轮询 `asc_load_dev(&GUReady[s, a]) == g` → `DSB_DDR` → 分 tile（如 `TILE_M=32`）解耦流水读 `GU` / 计算 SwiGLU+MXFP8 / 写 `X2` 与 `SF2` → `MTE2` 与 `MTE3` 汇合到 `PIPE_S` → `DSB_DDR` → `asc_store_dev(&ActReady[s, a], g)`。
3. **块计数与退出**：每个逻辑块最后一片完成时，在 S 池内部原子递增 `completed_blocks`。当发现者观察到 `asc_load_dev(&DEnd) == epoch` 并读取 `nblocks` 后，全池等待 `completed_blocks == nblocks`（`nblocks == 0` 直接通过），汇合并确认无在途访存后，由单一核执行 `DSB_DDR` + `asc_store_dev(&SEnd, epoch)`。

---

## 三、2026-12-19：v2 定稿后补充评审结论（`S-V2-01` 已批准，纳入 `MM-017`）

**负责人决定（2026-12-19）**：已批准 ④ SwiGLU 提出的 `S-V2-01`（在 `PoolPrivateSizes`/`RegionTable` 新增默认 128 B 的 `s_private` 私有同步槽并纳入 `local_signal_zero_range` 自动清零），要求由 **③ GMM 与 `W-V2-01`（`w_private`）合并在同一次阶段 0b 公共头补丁中统一落地**（见 [MM-017](../方案细化待定文档.md#mm-017) 与 [README §6.1](../README.md)）。阶段 0b 合入 `codex/megamoe-pooled-dev` 后，② W、③ G、④ S 立即优先合入并推进阶段 2 单卡三池联合验证。
