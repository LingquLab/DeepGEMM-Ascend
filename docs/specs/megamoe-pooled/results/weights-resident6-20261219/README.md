# Resident6 实测证据

对应基线 d341b2ad8483b7adde0c275f4d12dddffc4f7365 上的 WR61/version1 单模块实现。环境：a5-31211/device6，Ascend950DT，CANN 9.3.0.P257。完整6专家、H5120/I2304、K160、6+6常驻槽；每AIC执行组仅AIV0，双域均衡。

- `hot-w{4,8,16,32}.csv`：未插桩版本，固定1工作集，预热20次、正式100次。
- `rotate-w{4,8,16,32}.csv`：未插桩版本，轮换4工作集，预热12次、正式80次。轮换不等同于经PMU证明的严格L2冷。
- `trace-w{4,8,16,32}.json`：独立trace二进制，预热20次后仅第21次调用；仅W1/W2任务边界，结束后集中写出。可导入Edge/Chrome tracing，ts/dur单位为微秒；不含displayTimeUnit=us。
- `summary.json`：完整统计、任务交接重叠、源码/二进制身份。路径已改为本目录相对路径，原始CSV及trace内容逐字节保留。
- `SHA256SUMS`：原始CSV、trace和统计文件的SHA256，可在本目录运行 `sha256sum -c SHA256SUMS`。

模块device span包括Ready/End收尾，排除Host及trace批量导出。Trace不参与180µs验收；未运行真实GMM或完整MegaMoE。48个功能调用及720个正式性能样本均已验证；完整原始日志和设备原始trace.bin保留在本轮本地归档 `/users/linzhen/workspace/artifacts/weights-resident6-20261219-v01/`。

[性能报告](../02-weights-resident6-20261219.md) · [接口与设计](../../02-weights-resident6.md) · [独立构建和运行说明](../../../../../tests/megamoe_pooled/resident_weights/README.md)
