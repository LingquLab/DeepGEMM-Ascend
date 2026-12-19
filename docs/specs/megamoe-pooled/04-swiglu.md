# ④ SwiGLU · 从 gate/up 到 GMM2 输入

[总设计与 GM 信号表](README.md) · v2 定稿（`MM-001`~`MM-016`） · S 池负责人

直接对接 [Dispatch](01-dispatch.md) 和 [GMM](03-gmm.md)。

## 交付边界

S 读取 GMM1 的 BF16 输出及 D 写入的逐行系数，完成激活、加权和 MXFP8 量化。**整个算子仅在 S 中乘一次 routed 路由权重。** S 保留行号和中间通道顺序，不处理权重展开、专家路由或返回归约。S 的一个交付单元是 `(epoch, r, b, a)`，包含该片所有有效行。

## 输入输出对照与物理步长（`MM-001`/`MM-003`）

令 `s = b % B`，`g = 1 + floor(b / B)`，`a ∈ [0, J/256)`，`m ∈ [0, valid)`，`c ∈ [0, 256)`，`p ∈ [0, 4)`。`J` 对 routed 为 `I`，对 shared 为 `F×I`，`Jmax = max(I, F×I)`。

| GM 字段 | 物理布局与访问含义 |
|---|---|
| `Block[s]`、`Row[s,m]` | `Block[s]` 按 **128 B 隔离**，`Row[s,m]` 保持 **20 B 紧凑排列**（`Row_base + 2560*s`）。`PlanReady=g` 后取得 `kind`、`valid`；routed 读 `Row.alpha`，`shared`（`kind==1`）跳过 `Row` |
| `GU[s,a,m,c]` | GMM1 写入的 BF16 gate |
| `GU[s,a,m,256+c]` | GMM1 写入的 BF16 up，与 gate 同一通道，共用 `GUReady[s,a]`（128 B 隔离） |
| `X2[s,m,256a+c]` | S 写出的 E4M3FN 激活，**物理行步长恒为 `Jmax` 字节** |
| `SF2[s,4a+p,m]` | S 写出的 `int16`，pair 步长恒为 128 个 `int16`，块步长恒为 `(Jmax/64)×128` 个 `int16` |

64 位精确字节偏移公式（`MM-003`，无论 `F=1/2` 或尾块 `valid<128`，一律按 `Jmax` 计算，routed 不读写 `[I/256, Jmax/256)` 尾部）：
```text
X2(s, m, 256*a + c) = ((s * 128 + m) * Jmax + 256 * a + c)
SF2(s, 4*a + p, m)  = ((s * (Jmax / 64) + 4 * a + p) * 128 + m) * 2
```

## 数值约定

沿用当前 `vf_swiglu_quant` 语义。clamp 上限 `Lc` 使用 host 经 BF16 舍入的非负值，未指定取正无穷。两路 BF16 转 FP32 后按下式计算：

```text
gate = min(gate_in, Lc)
up   = max(-Lc, min(up_in, Lc))
v    = gate / (1 + exp(-gate)) × up
z    = v × alpha     routed
z    = v             shared
```

gate 只限制上界。先加权再求量化尺度。每行按连续 32 通道独立取 `amax = max(abs(z))`，数学尺度为 `2^ceil(log2(max(amax, 1e-4)/448))`。UE8M0 编码及指数上限沿用基线。用该尺度除 `z` 后按最近舍入、饱和转 E4M3FN。每 64 通道打包为一个 `int16`，前 32 通道指数在低字节，后 32 在高字节。全零组仍须写合法尺度。S 不做 FP4 权重的指数补偿。缓存策略不进入跨池协议（`MM-004`），初版写 `X2`/`SF2` 可沿用已有 `kWriteThroughShare` 路径，终版在内部独立做 L2 消融。

## 就绪、释放、异常与结束（`MM-002`/`MM-005`/`MM-006`/`MM-007`）

所有独立信号均按 **128 B 隔离**，统一调用 ③ 提供的 `release/acquire` 原语：

1. **块发现与去重**：S 池内部自行保证任务发现不因慢核看到槽翻代而误判跳代（如单一逻辑发现者快照 `Block[s]` 分发片任务给池内所有 AIV）；所有等待点（`PlanReady`、`GUReady`、`DEnd`）定期检查本地 `Abort[5]` 与对端 `PeerAbort[R]`，命中后停领新任务、排空在途 `MTE2`/`MTE3` 并上报停止。
2. **片计算与发布**：观察同代 `PlanReady[s]==g` 和 `GUReady[s,a]==g` → `DSB_DDR` → 只读 `[0, valid)` 内数据计算写 `X2` 与 4 组 `SF2` pair → 等待本片 `PIPE_MTE3 -> PIPE_S`（写完 `X2`/`SF2`）与 `PIPE_MTE2 -> PIPE_S`（读完 `GU`/`Row` 退役）→ `DSB_DDR` → `asc_store_dev(&ActReady[s,a], g)`。只写数据、只写 scale 或只完成部分行均不得发布。
3. **脱手与退出**：`ActReady` 即该片消费完成证明。发完本块最后一片前必须保存好退出计数，之后彻底不再访问该代 `Block`、`GU`、`Row`。S 不另发块完成信号，也不写 `GDone` 或 `Free`。收到 `DEnd` 并核对 `completed_blocks == nblocks`（`nblocks == 0` 直接通过）且排空在途访存后，由单一发布者写 `SEnd = epoch`。

## 独立验收

- 采用正负 gate、超界 up、`alpha` 为 0/1/非单位值及 shared，逐字节对照基线 FP8 与 scale；给相邻 32 通道组不同峰值检验高低字节序。
- 测 `I=2304, F=2` 下 `s=1, m=1, a=8, c=255, p=3` 精确偏移为 `596,735 B`（`X2`）和 `27,394 B`（`SF2`），交替跑 shared（18 片）和 routed（9 片 + `valid=1` 尾块）验证不越界。
- 乱序输入 `a`、推迟 `SF2` 写入，确认下游不读半份结果；注入 `Abort` 与 `nblocks=0` 验证安全退出。
