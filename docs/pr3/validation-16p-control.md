# PR3：统一控制与组合参考的16p验证

本组用于验证移除Gloo tensor通信后的七模式控制入口及no-combine/仅GMM组合参考，按用户要求完成本组后停止测试。数值与计时功能验收通过不等于所有控制器原回执通过，也不作为正式性能对照。

## 配置与机制

主机a5-31-22（177.31.22.1）、a5-31-23（177.31.23.1），各设备0–7、每机8进程，共16rank。H5120/I2304、E384/topk6/shared1、BF16、LL1、clamp10、balanced，容量1024、progress跨度796；clock开启时lead200000µs。所有用例phase0，功能轮种子0/1/0；显式measure的五组另采10预热＋30正式。

TileXR使用RankInfo及同域Host bootstrap，不初始化Torch process group；原生新裁剪只初始化HCCL。NC/仅GMM的首次产出在event后组合MTE Combine，route接收区先NaN、shared保留，逐route和最终输出精确对full后缓存canonical参考；冻结窗口后续每轮仍清毒并精确比对。参考调用不进入所选模式event，不覆盖其timer/phase缓冲。

## 七项验收

| 用例 | 后端/Combine policy | 模式 | BS | timer/clock | 正式采样 | 数值与控制检查 | 原控制器回执 |
| --- | --- | --- | ---: | --- | --- | --- | --- |
| urma-full32-t0-c1 | tilexr-urma / urma-v0 | full | 32 | 0/1 | 10+30通过 | 16rank通过 | 通过 |
| urma-ndp128-t0-c1 | tilexr-urma / urma-v0 | no-dispatch | 128 | 0/1 | 10+30通过 | 16rank通过 | 通过 |
| mte-nc32-t0-c0 | tilexr-mte / mte | no-combine | 32 | 0/0 | 未请求；三轮功能event | 16rank通过 | 通过 |
| mte-gmm1024-t1-c1 | tilexr-mte / mte | no-dispatch-combine | 1024 | 1/1 | 10+30通过 | 16rank通过 | 通过 |
| urma-nc128-t1-c1 | tilexr-urma / urma-v0 | no-combine | 128 | 1/1 | 10+30通过 | 16rank通过 | 通过 |
| native-nc32-t0-c0 | native / mte | no-combine | 32 | 0/0 | 未请求；三轮功能event | 16rank通过 | 通过 |
| native-gmm1024-t1-c1 | native / mte | no-dispatch-combine | 1024 | 1/1 | 10+30通过 | 16rank通过 | 失败：即时资源后查；独立后验见下 |

共112份逐rank记录完成离线验收；五组共2400份正式rank耗时样本仅用于验证计时功能。TileXR五组均确认process group未初始化、validation_control为tilexr-bootstrap；其中clock开启的四组另核对clock来源为tilexr-bootstrap。原生两组validation_control为HCCL，仅GMM的clock开启用例另核对HCCL时钟来源。T1按默认10次预热后导出第11次原生v4 timer，数据/协议解码通过。本轮未开启phase、非默认warmups或measure-combine，不能据此将这些组合标成已测试。

## 第七项资源回执边界

原生仅GMM1024/T1/C1两端worker均退出0，数值、三轮变种子与10+30计时检查通过。原控制器立即后查发现PID3495443/3495444，保留原summary为failed。两PID不在本组任何owned登记中，归属未确认，不能称为本轮会计延迟；随后自行消失，未干预。

独立后查于08:54确认两机无本轮PID/start残留、原端口无监听、16卡均idle、全部约定锁可取。该补证说明最终资源状态安全，没有覆盖或改写原失败回执；第七项不纳正式性能对照，无法据此排除共享占用对采样的影响。其余六项原控制器均通过。

## 版本与证据

- 运行基础源码cb9daf4、Python基线d513d45，加本次未提交时打包的十文件候选；上传PR前逐文件SHA与候选manifest匹配。未更换kernel、Host扩展或SDK。
- Host扩展SHA256 `8d951a310505601f2ec86f6169cab401ac54f11ef711f106d01a1951c11f09b8`；SDK `00369a8b61bddaed5e3339c59994ffa4d6925e91852569de83877623f247c334`，TileXR源码365cb557d05ffa9d94e5d04b41596d08a3df0385。
- Ascend950DT、CANN9.3.0/B036、driver25.1.rc5、firmware9.2.0.111.200、Python3.12.14、torch2.12.0+cpu、torch_npu2.12.0.post2。
- 共享根目录 `/mnt/weight/c00996840/ai/tmp/pr3-seven-20261209`；每项按a5/a5-23保留日志/results、summary和独立inspection。验收文件 `no-gloo-probe-acceptance.json`，原链回执 `no-gloo-probe-series-original.json`，候选 `no-gloo-probe-overlay.json/.tar`；原始JSON及bulk日志不提交仓库。

- urma-full32-t0-c1：`no-gloo-probe-urma-full32-t0-c1-20261209-084354`
- urma-ndp128-t0-c1：`no-gloo-probe-urma-ndp128-t0-c1-20261209-084448`
- mte-nc32-t0-c0：`no-gloo-probe-mte-nc32-t0-c0-20261209-084533`
- mte-gmm1024-t1-c1：`no-gloo-probe-mte-gmm1024-t1-c1-20261209-084614`
- urma-nc128-t1-c1：`no-gloo-probe-urma-nc128-t1-c1-20261209-084729`
- native-nc32-t0-c0：`no-gloo-probe-native-nc32-t0-c0-20261209-084850`
- native-gmm1024-t1-c1：`no-gloo-probe-native-gmm1024-t1-c1-20261209-085055`

## 收尾

所有后续长链已通过STOP/DONE marker禁用，本组之后停止NPU测试。最终两机快照分别为09:12:36与09:13:11（各机壁钟）：所有已登记PID/start均无本轮残留，已知测试及待发运行器进程为空，14个本组端口无监听；22的9个标准锁、23的17个标准及发现锁均可非阻塞取得并释放，16卡全部idle。该快照与第七项原即时后查分别保留。

共享归档`no-gloo-current-group-final.tar.gz`已完成，647个成员、13,397,939 bytes，SHA256为`4c632f388a539668f5995d6a2fd3c59d286a581f3fc4fa8ea2b50ff9d3dafba8`。最终资源、环境、manifest与源字节已核对；源码/十文件SHA、Host扩展与SDK二进制均随归档保留。

以下为共享文件系统实际分配空间，只统计一次；本组目录、最终目录与tar均已计入实验总量，不能重复相加：

| 分项 | 实际du |
| --- | ---: |
| 整个`pr3-seven-20261209`实验 | 3,912,760KiB（约3.73GiB） |
| 当前七个原始run合计 | 60,508KiB（约59.1MiB） |
| 最终归档目录 | 53,156KiB（约51.9MiB） |
| 其中a5 / a5-23 | 20,196 / 20,900KiB |
| 其中source / binary | 404 / 9,988KiB |
| 压缩tar分配空间 | 13,088KiB（约12.8MiB） |

共享剩余310,429,167,124,480 bytes，`df`约283T可用、总计350T。能力矩阵继续保留未测项；本次停止后没有待启动NPU任务。
