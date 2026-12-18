# ④ SwiGLU · 从 gate/up 到 GMM2 输入

[总设计与 GM 信号表](README.md) · v1 · S 池负责人

直接对接 [Dispatch](01-dispatch.md) 和 [GMM](03-gmm.md)。

## 交付边界

S 读取 GMM1 的 BF16 输出及 D 写入的逐行系数，完成激活、加权和 MXFP8 量化。**整个算子仅在 S 中乘一次 routed 路由权重。** S 保留行号和中间通道顺序，不处理权重展开、专家路由或返回归约。S 的一个交付单元是 `(epoch,r,b,a)`，包含该片所有有效行。

## 输入输出对照

令 s=b%B，g=1+floor(b/B)，a∈[0,J/256)，m∈[0,valid)，c∈[0,256)。J 对 routed 为 I，对 shared 为 F×I。

| GM 字段 | 访问与含义 |
|---|---|
| `Block[s]、Row[s,m]` | D 写。PlanReady=g 后取得 kind、valid 和 FP32 alpha。不能以全局 token 下标替代块内行号 |
| `GU[s,a,m,c]` | GMM1 写入的 BF16 gate |
| `GU[s,a,m,256+c]` | GMM1 写入的 BF16 up，与 gate 同一通道。二者共同使用 GUReady[s,a] |
| `X2[s,m,256a+c]` | S 写出的 E4M3FN 激活，行步长 Jmax 个字节 |
| `SF2[s,4a+p,m]` | S 写出的 int16，p∈[0,4)。同一 scale pair 的相邻行连续，pair 步长固定为 128 个 int16 |

例如 a=2 时，S 读 GU 的第 2 片，写 X2 通道 [512,768) 和 SF2 的 pair [8,12)。GMM2 在 K 方向直接使用这 256 列。尾块的 SF2 步长仍是 128。

## 数值约定

沿用当前 `vf_swiglu_quant` 语义。clamp 上限 Lc 使用 host 经 BF16 舍入的非负值，未指定取正无穷。两路 BF16 转 FP32 后按下式解释。

```text
gate = min(gate_in, Lc)
up   = max(-Lc, min(up_in, Lc))
v    = gate / (1 + exp(-gate)) × up
z    = v × alpha     routed
z    = v             shared
```

gate 只限制上界。先加权再求量化尺度。每行按连续 32 通道独立取 `amax=max(abs(z))`，数学尺度为 `2^ceil(log2(max(amax,1e-4)/448))`。UE8M0 编码及指数上限沿用基线。用该尺度除 z 后按最近舍入、饱和转 E4M3FN。每 64 通道打包为一个 int16，前 32 通道的指数在低字节，后 32 在高字节。全零组仍须写合法尺度。S 不做 FP4 权重的指数补偿。

## 就绪、释放与结束

1. 观察同代 PlanReady 和 `GUReady[s,a]=g`。只读 [0,valid) 内数据，其他 a 可以尚未到达。每个 b 的有效 a 由本块 kind 推导。
2. 同一片的全部 X2 以及对应四组 SF2 pair 都对 G 可见，且 S 已结束该片对 Row 和 GU 的访问后，才发 `ActReady[s,a]=g`。只写数据、只写 scale 或只完成部分行均不得发布。
3. ActReady 也是该片的消费完成证明。处理完最后一片后不能再访问本代行块。S 不写 GDone 或 Free。收到 DEnd 并核对每个 b 对应的有效片后发 SEnd，核对进度不得依赖已被覆盖的旧 Block。

## 独立验收

采用正负 gate、超界 up、alpha 为 0、1、非单位值及 shared，分别对照基线激活和 FP8、scale 字节。给相邻 32 通道组不同峰值以发现高低字节互换。令 valid=1、127、128 并打乱 a 的输入顺序。刻意推迟 SF2 发布，验证下游不会观察到半份结果。
