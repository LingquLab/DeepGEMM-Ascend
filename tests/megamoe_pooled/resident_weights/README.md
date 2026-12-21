# Resident6 W模块独立验证

这是明确版本化的W 6+6模块入口，不是标准v2 3+3入口或完整MegaMoE。使用同一NZ布局和FP4→FP8基础实现，各AIV独立推进，完成状态按任务独立计数，W0保持Ready/End单发布者。

加载目标CANN进程环境后离线编译：

```bash
python3 tests/megamoe_pooled/resident_weights/build.py --cann "$ASCEND_HOME_PATH" --out /tmp/resident6-build
```

只在事先查询确认空闲的A5单卡运行，调用例子：

```bash
mkdir -p /tmp/resident6-check /tmp/resident6-hot /tmp/resident6-trace
/tmp/resident6-build/resident-runner /tmp/resident6-build/resident-perf.o 6 16 check 0 1 1 /tmp/resident6-check 1
/tmp/resident6-build/resident-runner /tmp/resident6-build/resident-perf.o 6 16 perf 20 100 1 /tmp/resident6-hot 0
/tmp/resident6-build/resident-runner /tmp/resident6-build/resident-trace.o 6 16 trace 20 1 1 /tmp/resident6-trace 0
```

最后参数为是否启用AIC Ready可见性探针。性能/trace必须关闭。workers支持4/8/16/32，各AIC执行组只选sub0，双域均衡。

check运行12个实际调用：完整6专家、间隔空专家、L1、L0、预发Abort、延迟最后worker，各两epoch。输出所有驻留槽做Host逐字节校验；Ready之后实际AIC读取每worker的末条带样本进行设备侧检查。

perf生成全部原始samples.csv，包含device cycle原值；4工作集轮换使用perf 12 80 4。计时边界为W模块device span，包括W0完成和Ready/End，排除Host准备与回读。不是标准整算子的AllReduce/exp/30调用窗口。

trace生成trace.bin，16核时仅192段W1/W2边界，结束后批量写出；读取原始cycle后生成Chrome Trace JSON时省略displayTimeUnit字段，ts/dur均为微秒。trace包含单个预热后step，不用来验收未插桩性能。

源码、设备二进制、原始CSV与trace文件应保存SHA256；不得重置设备、停止其他负载、用失败查询当作空闲或挑选样本。

本轮已验证的[原始性能CSV和单step trace JSON](../../../docs/specs/megamoe-pooled/results/weights-resident6-20261219/README.md)随模块分支保存，并附SHA256清单及源码/二进制身份。
