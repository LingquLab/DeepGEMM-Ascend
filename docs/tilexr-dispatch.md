# TileXR 通信域下的实验性 URMA WRITE Dispatch

该入口在双机16卡上使用 TileXR 的 shared-QP 通信域、注册内存和 UDMA 队列运行 DeepGEMM Dispatch kernel。沿用原 Dispatch 打包、调度与融合计算，Combine 使用 MTE。功能默认关闭，当前 BS32 的16p三轮功能检查已通过。

## 启动入口

安装 DeepGEMM 扩展和匹配的 TileXR 构建后，在两台主机各运行一次下列命令。`RANK` 为节点序号0或1，`WORLD_SIZE=2` 表示节点数，每节点启动8个进程。两机使用相同的 `MASTER_ADDR`、`MASTER_PORT` 和模型配置。

```bash
export WORLD_SIZE=2
# 在每台机器设置 RANK、MASTER_ADDR、MASTER_PORT。
python tests/test_mega_moe.py \
  --comm-backend tilexr --dispatch-urma-write \
  --tilexr-source <tilexr-source> --tilexr-install <tilexr-install> \
  --tilexr-domain 60 --tilexr-rounds 3 --num-processes 8 \
  --hidden 5120 --intermediate-hidden 2304 --num-experts 384 \
  --num-topk 6 --num-shared-experts 1 --num-tokens 32 \
  --activation-clamp 10 --routing balanced --low-latency 1 \
  --combine-policy mte --clock-align 0 --skip-baseline --skip-prof \
  --samples-dir <results>
```

这里的入口是 `tests/test_mega_moe.py`；`scripts/launch_megamoe_ep64.sh` 尚未透传这个实验性 Dispatch 开关。原有普通 TileXR MTE Dispatch 路径的通过记录不能验证本入口。

测试使用 Gloo 交换控制信息与汇总 expert counts，不创建 HCCL SymmBuffer。适配内部启用 TileXR communicator-owned peer-memory 注册模式，TileXR 持有底层分配与注册，DeepGEMM 借用 payload 工作区；每个 peer owner 使用独立 QP。WQE 在 UB 组装后经 MTE3 写入 SQ，等待发布完成后敲门铃，再按实际 SQ head 回收 CQ。

## 检查范围与限制

三轮输入种子依次为0、1、0，检查输出有限值、重复输入输出一致性和独立汇总的 expert counts。尚无独立数学参考或 MTE 数值对照，因此即使这些检查通过，也不足以宣称完整数值正确性。

该入口仅支持 EP16、低延迟模式、BF16 输出与 MTE Combine，不支持 timer、clock、phase trace 或正式性能测量。Host 桥临时镜像 TileXR 的通信参数与注册信息布局，必须配合匹配版本使用；这不是稳定的跨版本 ABI。

## 当前验证状态

- 42项 CPU 检查通过；native Host 扩展构建通过；CANN 9.3.0、dav-3510 的 EP16 `.asc` kernel 编译通过。
- 首轮 BS32 实测：16个 TileXR UDMA 域初始化成功，进入 Dispatch kernel 后 local wait timeout，异步同步报告 `507015`。首轮未通过；退出后16卡空闲，但同步失败，不能宣称设备侧资源完整释放。
- 修正远端注册 VA，并将 SQ 发布改为 UB→MTE3，保留原始错误与收尾错误。随后 Host 的注册范围检查发现尚未启用 TileXR peer-memory 注册，已补齐该配置。
- 相同双机16卡的官方 HCCL Test（`aiv_only`，4096B，1轮预热、2轮正式、`-c 2`）退出0并输出 `check_result: success`。前一次失败由试验脚本把 `HCCL_CONNECT_TIMEOUT` 错设为30秒引起；按当前 CANN 的合法下限改为120秒后检查通过，不把参数错误归因于机器通信故障。
- 修正版 BS32、H5120/I2304、E384/topk6/shared1、balanced、LL1、BF16、clock关闭：两节点退出0，16份rank结果均完成三轮，有限值、重复一致性、expert counts和正常收尾检查通过；前后16卡空闲，未触发外层超时强杀。
- 六档扩展在启动前因其他任务持锁退出，未启动新rank。当前通过范围仅为 BS32，尚无独立数值参考和性能结论，PR 保持草稿。

迁移来源为原 fork PR16 的独立 Dispatch 提交；原生 EP64 Hcomm 路径说明见 [URMA WRITE Dispatch](ep64-urma-dispatch.md)。
