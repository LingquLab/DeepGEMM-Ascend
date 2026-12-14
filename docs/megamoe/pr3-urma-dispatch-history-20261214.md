# PR3 URMA Dispatch 历史归档

汇总截至 2026-12-14 从 PR #3 Overview 归档的 URMA Dispatch 实测、配套原生参考、阶段追踪和失败记录。

## 32p｜四机 E384

A组full主矩阵固定测试候选718e93f、SDK365cb、Host wheel SHA以报告为准。H5120/I2304/E384/topk6/shared1、clamp10、LL1、balanced、FP8输入/SF、routed FP4/shared FP8权重、BF16输出，无RMSNorm，分配容量1024。T0/T1分别表示timer0/1，clock1/at-first/lead200000µs。原生为当前候选已有full接口与HCCL控制；TileXR使用同域Host bootstrap，无Gloo。

每窗口10预热+30正式，原生A1→TileXR B1→B2→原生A2，各侧合并60轮；同轮先取32rank最大耗时，再统计P50，单位µs，差异=(TileXR/原生−1)×100%，正值表示TileXR更慢。计时为NPU stream event，准备、JIT、clock校准及校验在区间外，包含最终Host提交间隙和kernel尾部；全部正式样本保留。

input5280B/token、另72B route元数据，Combine10240B/route；配置32AIC/64AIV，实际活跃lane未采。balanced逻辑31peer/rank、496无向对/992方向，其中跨机24peer/rank、384对/768方向；逻辑双向并发，瞬时在途方向和逐peer带宽未采。CCU payload/Loop/MS/bank不适用。

**样本组：** A/A-MTE/A-6/A-6+2＝SDK365cb、候选718e93f；full为每侧60轮ABBA，非full为每侧30轮配对，A-MTE/A-6/A-6+2区分MTE/6口/6+2的Combine或区间外准备。关闭的通信阶段在路径列记为`-`，准备策略不代表区间内仍在通信。原生no-dispatch沿用原冻结重放API，其他五项为新增裁剪。

**独立记录组：** R＝SDK11e3d08的URMA WRITE窗口，P＝独立phase捕获，I＝MTE准备隔离；SDK365cb原生旧窗单独列示。全部R/P/I分行保留绝对耗时，不作为配对，不发布百分比。BS128的P为独立URMA phase捕获窗口，T0正式采样仍关闭timer；四种已补齐模式的BS128也标P。I＝BS1024 MTE准备隔离窗口，不能充作六口准备策略通过。R/P/I均非ABBA；R的dispatch-combine BS1024复用已通过独立隔离窗。UDMA payload含map/header/padding，实际字节未采，不能用input代替。

**单侧记录：** R-N/P-N/I-N为原生历史窗，R-X/P-X/I-X为TileXR独立窗；两者分行，不计算百分比。含Dispatch时前者为MTE、后者为URMA WRITE。其余模式也因SDK、准备或独立phase窗口不匹配而分行。32p尚无原生URMA Dispatch性能配对。

每轮取 32 个 rank 中最慢的 NPU stream event 耗时。表内为 P50，单位 µs，T0/T1 依次对应内部 timer 关闭和开启。

### full｜完整融合

| 路径 / 样本组 | BS/rank | 原生 T0 / T1 P50（µs） | TileXR T0 / T1 P50（µs） | 差异 T0 / T1 |
| --- | --- | --- | --- | --- |
| R-N MTE/URMA6 旧窗 | 32 | 123.662 / 131.145 | — | — |
| R-X URMA/URMA6 独立窗 | 32 | — | 227.414 / 243.212 | — |
| R-N MTE/URMA6 旧窗 | 64 | 128.472 / 136.367 | — | — |
| R-X URMA/URMA6 独立窗 | 64 | — | 244.702 / 258.920 | — |
| R-N MTE/URMA6 旧窗 | 128 | 143.529 / 154.137 | — | — |
| R-X URMA/URMA6 独立窗 | 128 | — | 267.823 / 282.970 | — |
| P-N MTE/URMA6 旧窗 | 128 | 143.529 / 154.137 | — | — |
| P-X URMA/URMA6 独立窗 | 128 | — | 269.496 / 281.040 | — |
| R-N MTE/URMA6 旧窗 | 256 | 219.100 / 227.770 | — | — |
| R-X URMA/URMA6 独立窗 | 256 | — | 344.391 / 355.620 | — |
| R-N MTE/URMA6 旧窗 | 512 | 401.655 / 409.452 | — | — |
| R-X URMA/URMA6 独立窗 | 512 | — | 496.935 / 509.058 | — |
| R-N MTE/URMA6 旧窗 | 1024 | 752.614 / 760.893 | — | — |
| R-X URMA/URMA6 独立窗 | 1024 | — | 788.368 / 799.679 | — |

### dispatch｜仅Dispatch

| 路径 / 样本组 | BS/rank | 原生 T0 / T1 P50（µs） | TileXR T0 / T1 P50（µs） | 差异 T0 / T1 |
| --- | --- | --- | --- | --- |
| R-N MTE/- 旧窗 | 32 | 34.135 / 36.710 | — | — |
| R-X URMA/- 独立窗 | 32 | — | 155.226 / 152.770 | — |
| R-N MTE/- 旧窗 | 64 | 39.120 / 41.879 | — | — |
| R-X URMA/- 独立窗 | 64 | — | 152.224 / 157.465 | — |
| P-N MTE/- 旧窗 | 128 | 57.671 / 60.705 | — | — |
| P-X URMA/- 独立窗 | 128 | — | 170.552 / 172.237 | — |
| R-N MTE/- 旧窗 | 256 | 97.859 / 99.910 | — | — |
| R-X URMA/- 独立窗 | 256 | — | 203.791 / 204.822 | — |
| R-N MTE/- 旧窗 | 512 | 178.067 / 180.351 | — | — |
| R-X URMA/- 独立窗 | 512 | — | 266.989 / 268.949 | — |
| R-N MTE/- 旧窗 | 1024 | 341.431 / 344.349 | — | — |
| R-X URMA/- 独立窗 | 1024 | — | 399.189 / 408.026 | — |
| I-N MTE/- 旧窗 | 1024 | 342.710 / 343.306 | — | — |
| I-X URMA/- 独立窗 | 1024 | — | 602.518 / 604.959 | — |

### no-combine｜Dispatch＋GMM

| 路径 / 样本组 | BS/rank | 原生 T0 / T1 P50（µs） | TileXR T0 / T1 P50（µs） | 差异 T0 / T1 |
| --- | --- | --- | --- | --- |
| R-N MTE/- 旧窗 | 32 | 102.984 / 105.181 | — | — |
| R-X URMA/- 独立窗 | 32 | — | 210.142 / 221.449 | — |
| R-N MTE/- 旧窗 | 64 | 106.153 / 109.012 | — | — |
| R-X URMA/- 独立窗 | 64 | — | 227.815 / 233.689 | — |
| P-N MTE/- 旧窗 | 128 | 117.692 / 121.197 | — | — |
| P-X URMA/- 独立窗 | 128 | — | 249.150 / 254.838 | — |
| R-N MTE/- 旧窗 | 256 | 180.195 / 182.528 | — | — |
| R-X URMA/- 独立窗 | 256 | — | 308.222 / 315.740 | — |
| R-N MTE/- 旧窗 | 512 | 332.980 / 335.856 | — | — |
| R-X URMA/- 独立窗 | 512 | — | 434.871 / 443.031 | — |
| R-N MTE/- 旧窗 | 1024 | 657.887 / 660.923 | — | — |
| R-X URMA/- 独立窗 | 1024 | — | 711.428 / 713.807 | — |
| I-N MTE/- 旧窗 | 1024 | 657.178 / 658.903 | — | — |
| I-X URMA/- 独立窗 | 1024 | — | 831.751 / 829.466 | — |

### no-dispatch-combine｜仅GMM

| 路径 / 样本组 | BS/rank | 原生 T0 / T1 P50（µs） | TileXR T0 / T1 P50（µs） | 差异 T0 / T1 |
| --- | --- | --- | --- | --- |
| P-N -/- 旧窗 | 128 | 110.769 / 118.352 | — | — |
| P-X -/- 独立窗 | 128 | — | 110.730 / 119.416 | — |

**G-X 新窗：** E384、BS32/64/256/512/1024，T0/T1/C1/at-first/phase关闭，每case10预热＋30正式轮；取每轮32rank最大NPU stream-event耗时的P50，单位µs。本模式区间内仅GMM；URMA6 Dispatch/Combine仅用于区间外参考准备，实际六口widths=[6]。原生旧窗不配对、不计算百分比。32rank参考与最终cleanup通过，run `659a1f13fd`；BS128仍为P-X旧独立窗。共用模型、input/payload、AIV及拓扑说明沿用本节，实际通信payload/每peer带宽未采，CCU Loop/MS/bank不适用。

### no-dispatch｜GMM＋Combine

| 路径 / 样本组 | BS/rank | 原生 T0 / T1 P50（µs） | TileXR T0 / T1 P50（µs） | 差异 T0 / T1 |
| --- | --- | --- | --- | --- |
| R-N -/URMA6 旧窗 | 32 | 114.680 / 118.337 | — | — |
| R-X -/URMA6 独立窗 | 32 | — | 117.917 / 122.079 | — |
| R-N -/URMA6 旧窗 | 64 | 116.911 / 123.518 | — | — |
| R-X -/URMA6 独立窗 | 64 | — | 124.894 / 131.417 | — |
| P-N -/URMA6 旧窗 | 128 | 132.430 / 145.158 | — | — |
| P-X -/URMA6 独立窗 | 128 | — | 141.457 / 150.656 | — |
| R-N -/URMA6 旧窗 | 256 | 214.476 / 221.019 | — | — |
| R-X -/URMA6 独立窗 | 256 | — | 219.347 / 224.160 | — |
| R-N -/URMA6 旧窗 | 512 | 402.229 / 412.741 | — | — |
| R-X -/URMA6 独立窗 | 512 | — | 404.242 / 411.829 | — |
| R-N -/URMA6 旧窗 | 1024 | 694.355 / 698.286 | — | — |
| R-X -/URMA6 独立窗 | 1024 | — | 699.228 / 704.318 | — |

### combine｜仅Combine

| 路径 / 样本组 | BS/rank | 原生 T0 / T1 P50（µs） | TileXR T0 / T1 P50（µs） | 差异 T0 / T1 |
| --- | --- | --- | --- | --- |
| P-N -/URMA6 旧窗 | 128 | 90.377 / 104.666 | — | — |
| P-X -/URMA6 独立窗 | 128 | — | 91.681 / 88.856 | — |
| P-X -/URMA6 补测独立窗 | 32 | — | 39.637 / — | — |
| P-X -/URMA6 补测独立窗 | 64 | — | 56.978 / 61.863 | — |
| P-X -/URMA6 补测独立窗 | 256 | — | 131.864 / 140.614 | — |
| P-X -/URMA6 补测独立窗 | 512 | — | 210.824 / 212.044 | — |
| P-X -/URMA6 补测独立窗 | 1024 | — | 386.299 / 388.698 | — |
| P-X -/URMA6 修复候选独立窗 | 32 | — | — / 47.900 | — |
| E384 URMA6 timer诊断 | 32 | 既有参考保留 | BS32/T1 修复候选独立验收通过 | 原失败保留，根因未关闭 |

**补测历史。** 原有覆盖为 62/72 项，余下 10 项为 Combine 的 BS32、64、256、512、1024 各 T0 和 T1。旧窗在 BS32/T1 因 GM 计时字段的校验失败而退出，清理状态未确认。后续按独立窗口补齐其余 9 项，再诊断 BS32/T1。


**E384诊断第1轮启动前FAIL（保留）：** 生成诊断worker时，文本替换破坏了内嵌字符串，SyntaxError发生在本地编译阶段；未创建active-window、未启动NPU，不是设备或算子失败。蓝侧已用实际worker复现并修复，仅嵌入记录函数，取消对内嵌源码的再次文本替换；3项检查通过，包含实际生成worker及内嵌模块编译、异常原样保留和正确结果不变。现在准备独立第2轮相同有界诊断，仍保留原timer校验、BS32/T0,T1/C1/at-first/phase关闭、Host最多300秒及启动前资源/锁检查。诊断不计入62/72进度。原始失败事件 `green-764d38dc0ab24e87863d11afbbd00fb7`。


**E384诊断第2轮首错已定位（原FAIL保留）：** run `95e7b6b115`的BS32/T0已有完整32rank记录、每rank30轮正确性通过和逐case清理标记；T1在独立trace导出阶段，`timer.export_trace→decode`首先发现rank13/14的lane49起始cycle分别为213207046683285/213207094186266、结束cycle均0，T1 benchmark为0。其他rank后续在barrier报HostAllGather -4，四节点约306秒后exit124，最终cleanup=false、清理文件0，整窗不计性能。03:44:21 UTC+8后查32卡空闲、目标/设备进程及控制器0；这不改写原cleanup。没有combine collector失败文件，是因为trace decoder更早拒绝，不能据此判timer正常。目标容器timer头与蓝侧哈希已核对一致，CANN9.2.1提供相关接口；下一步在私有package/JIT缓存验证timer写回屏障，仍是待验证假设，不放宽decoder、不覆盖安装包。证据事件 `green-3775a36884c94f28a21148db8717c4ea`。


**E384隔离DDR写回候选（第3轮执行前方案，尚未验收）：** 目标timer头SHA `6e8b139e…`与蓝侧一致，CANN9.2.1头文件确认标量store与DSB_DDR接口，CPU只读取证未启动NPU。第3轮仅在任务私有package副本中，在启用timer的flush末尾新增一处`asc_sync_data_barrier(DSB_DDR)`；候选头SHA `e4d52b49…`，基线仍718/72d，Host扩展仍219437f6，不覆盖安装包。每个rank核验副本路径、候选头及Host扩展哈希，回读原安装头未修改；使用独立JIT缓存避免污染基线。T0关闭timer特化、decoder、数值校验和计时边界不改。本地5项检查只证明源码生成、组成worker编译及隔离约束，尚不证明CANN实机编译或修复通过。第3轮仍仅E384/32p/65–68、Combine URMA6、BS32/T0,T1/C1/at-first、phase关闭、10预热30正式、Host最多300秒，启动前复核资源和锁。原FAIL/cleanup=false及T0片段保留，候选不计正式进度，根因尚未关闭；另配套8分钟只读检查点。


**E384 已验收 72/72 项。** BS32/T1 修复候选以 10 轮预热、30 轮正式采样通过独立验收。32 个 rank 核对了候选头文件身份，四节点确认清理完成。最慢 rank 的 P50 为 47.900 µs，P95 为 48.995 µs。测试使用 718 基线加私有计时头文件 `7219a5eda9ac`，移除 `open()` 对结束字段的重复清零。该行采用修复候选版本，计入验收覆盖。历史故障显示结束时钟偶发丢失，本次验收未复现，设备写回机制仍待确认。

**E384 第4轮诊断记录。** 在 rank 27 的 lane 76、82 复现结束时钟为0，整块复制与索引读取一致，两个 lane 的输出同步结束时钟和计时器版本号均存在。四节点退出码均为124，清理状态未确认。后查32卡空闲，控制器为0。

**先前安排：暂缓E384 Combine BS32/T1，最后定位；先补其余9项。** 用户已明确要求跳过当前失败case。按BS32/64/256/512/1024的T0，再BS64/256/512/1024的T1顺序，每case独立窗口、每窗终态反馈；失败不计PASS，前窗资源归属未核清则停止后续启动。首窗仅BS32/T0，复用原718/72d基线与原worker b43e456d，不带实验DDR屏障overlay；固定E384/32p/65–68、URMA6/C1/at-first、phase关闭、10预热30正式、Host最多600秒，启动前实时资源/原逐卡锁核查，另配8分钟只读检查点。旧诊断T0虽有完整32rank正确性片段，但未独立整窗验收，因此不直接计入62/72。第3轮已确认T1在私有overlay的timer.export_trace→decode复现rank25/lane49 first=215521648888592、last=0，随后HostAllGather -4、四节点124、最终cleanup=false均保留。后查32卡空闲、目标/设备进程及控制器0。补查现已确认四节点32rank候选身份一致、候选头e4d52b49、原头6e8b139e及Host扩展219437f6匹配，原安装包未改；该屏障候选未解决本用例，根因仍未关闭。先前收尾路径和缩进错误独立保留，不再为此继续诊断或重跑BS32/T1。

### dispatch-combine｜Dispatch＋Combine

| 路径 / 样本组 | BS/rank | 原生 T0 / T1 P50（µs） | TileXR T0 / T1 P50（µs） | 差异 T0 / T1 |
| --- | --- | --- | --- | --- |
| R-N MTE/URMA6 旧窗 | 32 | 65.697 / 71.898 | — | — |
| R-X URMA/URMA6 独立窗 | 32 | — | 171.590 / 169.703 | — |
| R-N MTE/URMA6 旧窗 | 64 | 78.852 / 84.759 | — | — |
| R-X URMA/URMA6 独立窗 | 64 | — | 173.131 / 177.778 | — |
| P-N MTE/URMA6 旧窗 | 128 | 115.397 / 118.197 | — | — |
| P-X URMA/URMA6 独立窗 | 128 | — | 205.646 / 207.658 | — |
| R-N MTE/URMA6 旧窗 | 256 | 187.823 / 193.181 | — | — |
| R-X URMA/URMA6 独立窗 | 256 | — | 284.483 / 284.379 | — |
| R-N MTE/URMA6 旧窗 | 512 | 343.678 / 350.543 | — | — |
| R-X URMA/URMA6 独立窗 | 512 | — | 418.002 / 421.076 | — |
| R-N MTE/URMA6 旧窗 | 1024 | 671.924 / 682.405 | — | — |
| R-X URMA/URMA6 独立窗 | 1024 | — | 714.037 / 713.769 | — |

### phase能力补充｜记录数，非耗时表

TileXR侧六口URMA、BS128、七模式×T0/T1/C1共14项全部通过，每项32rank、10预热＋30正式轮。phase来源为`urma_device_phase`，每rank96lane，记录完整、dropped=0、阶段排除通过，使用rank0对齐坐标；逐rank phase文件和元数据经worker及Host重复核验。full两档输出匹配已有原生MTE/MTE BS128指纹，四机最终cleanup确认、occupancy_after均idle。

固定候选718e93f、扩容SDK11e3d08、Python测试源码5823b5e、worker5658e5f。H5120/I2304/E384/topk6/shared1、clamp10、LL1、balanced、BF16输出、分配容量1024，C1/at-first/lead200000µs；TileXR同域Host bootstrap，无Gloo。显式开启phase，独立捕获trace；T0正式采样timer仍关闭。仅被测模式的阶段在计时区间执行，区间外full准备和URMA域配置仍保留。

| 模式 | T0每rank记录数范围 | T1每rank记录数范围 |
| --- | ---: | ---: |
| full | 7918–7997 | 7937–7999 |
| no-combine | 6958–7022 | 6938–7016 |
| no-dispatch | 4718–4718 | 4718–4718 |
| no-dispatch-combine | 3758–3758 | 3758–3758 |
| dispatch | 3121–3162 | 3125–3157 |
| combine | 1056–1056 | 1056–1056 |
| dispatch-combine | 4083–4119 | 4087–4120 |

**备注** `T0/T1` 为内部打点关闭、开启。这里统计每个 rank 的阶段追踪记录数。

这是TileXR六口、单BS的phase能力抽样，没有原生phase配对，不是ABBA或性能提升证明；不扩大为其他BS、6+2、MTE Combine、长期稳定性或根因闭环。既有两次6+2失败及MTE Combine失败均保留。

[phase验收JSON](https://github.com/LingquLab/DeepGEMM-Ascend/blob/codex/pr3-tilexr-urma-dispatch/docs/megamoe/results/pr3-green32-urma-raw-phase-20261213.json)保留14项记录范围及固定版本；未扩充原生旧API。

## 64p｜原生 URMA Dispatch 诊断

| 阶段 / 实际路径 | 范围 | 实际结果 / 当前动作 | 本轮启动证据 | 新增有效性能项 |
| --- | --- | --- | --- | --- |
| 原生URMA/MTE，原718 | BS32/T0/C1 | FAIL/JIT：Hcomm缺少write_nbi；0 benchmark | 进程已启动，Dispatch kernel未编译成功 | 0 |
| 公开批次API/CQ退休候选 | 64p/BS32融合实例 | 两候选CPU编译PASS，CANN9.2.1 | 否，仅CPU编译 | 0 |
| 原生URMA/MTE隔离候选，第3轮 | BS32/T0/C1 | Host就绪拒绝：57 ready，58–63资源不可用，64卡7 busy | 已核对无release、未启动NPU | 0 |
| 原生URMA/MTE隔离候选，第4轮续排 | BS32/T0/C1 | FAIL，八机退出码 1，HcclAllreduce 报错，采样 0 项，清理状态未确认 | 工作进程已启动，被测 Dispatch kernel 执行边界待确认 | 0 |

**真实URMA Dispatch诊断：** 原718的URMA/MTE BS32/T0/C1在JIT因缺少`write_nbi`失败，0 benchmark、cleanup未确认。公开批次API/CQ退休候选已通过64p融合kernel CPU编译；隔离writer3186354的第3轮已核对无release/无NPU启动；第4轮run eabf73e96f八机HcclAllreduce失败、0 benchmark、最终cleanup未确认。已取得MegaMoE初始化同步至HcclAllreduce的栈帧；具体首因仍需完整错误上下文，不能归因为URMA Dispatch性能或端口错误。64p 本轮于北京时间 08:00 结束等待，HCCL 首因保持待核实。本Host的原生64p URMA Dispatch暂只支持MTE Combine/T0，尚无URMA/URMA6匹配基线；不拿下表MTE Dispatch记录替代，不算配对百分比。[诊断明细](https://github.com/LingquLab/DeepGEMM-Ascend/blob/codex/pr3-tilexr-urma-dispatch/docs/megamoe/results/pr3-green64-native-urma-dispatch-diagnostic-20261213.json)。

后续对 .57、.58、.64 的只读回查确认，第 4 轮异常在创建原生 URMA SymmBuffer 时的 NPU 同步处报告，早于 Dispatch kernel 提交。

## 8p｜PR6 单机扩展

**这是PR6的单机EP8扩展数据，不是PR3原生16p旧API对照。** 两侧均执行URMA Dispatch＋URMA v0 Combine：原生为新增Hcomm TokenWriter Dispatch＋Jetty Combine，TileXR使用同一融合调度及shared-QP域。仅full、T0/C0、phase0；原生A1→TileXR B1→TileXR B2→原生A2，每组10预热＋30正式，每侧合并60轮，stream event取每轮8rank最大值后统计P50。

实测9f82471加两项本地CANN兼容补丁；绿区141.62.19.63、容器deepep_pr3_8p_63_rdma、设备0–7、CANN9.2.1、TileXR365cb557。H5120/I2304、E384/topk6/shared1、clamp10、LL1、balanced、FP8激活/FP4权重/BF16输出、最大分配1024，无RMSNorm。控制分别为HCCL与同域TileXR Host bootstrap，无Gloo；跨后端输出精确一致，前后八卡idle、收尾通过。

| BS/rank | 原生 URMA/URMA6 P50（µs） | TileXR URMA/URMA6 P50（µs） | 差异 |
| ---: | ---: | ---: | ---: |
| 32 | 625.579 | 641.351 | +2.52% |
| 64 | 660.477 | 699.282 | +5.88% |
| 128 | 647.362 | 670.601 | +3.59% |
| 256 | 686.218 | 727.403 | +6.00% |
| 512 | 875.820 | 969.887 | +10.74% |
| 1024 | 1326.548 | 1381.728 | +4.16% |

**备注** `BS/rank` 为每 rank 的批大小。`URMA/URMA6` 表示 URMA Dispatch 加六口 URMA Combine，`P50` 为每轮最慢 rank 耗时的中位数。

本组P95差异为+3.12%～+46.33%，BS512的P50差距最大；未定时同步放行、未记录锁频/功耗轨迹，不能将尾部差异全部归因于通信域。不是纯Dispatch传输耗时，也没有把蓝区新抽样与这份旧绿区ABBA混在一起。input5280B/token＋72B元数据，Combine10240B/route；32AIC/64AIV、最多32个Combine发送角色，实际活跃lane未采集。每rank7peer、全局28无向卡对/56方向，逻辑双向；瞬时并发及每peer带宽未采集，CCU payload、Loop/MS/bank不适用。

[PR6完整P95/P99、极值与原始证据位置](https://github.com/LingquLab/DeepGEMM-Ascend/blob/284702e3e0f23c5b6dee7af85262f76acd5f0071/docs/megamoe/pr3-ep8-full-20261212.md)。原生URMA Dispatch的纯dispatch配对性能尚无本组记录，不能把full当作纯dispatch。

16p 同算法诊断和其他历史窗口见[16p 验证与性能](pr3-16p-overview.md)。
