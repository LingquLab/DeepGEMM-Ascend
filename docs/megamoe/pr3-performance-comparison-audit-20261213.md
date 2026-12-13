# PR3性能对照口径审计（2026-12-13）

原overview将32p原生MTE Dispatch与TileXR URMA Dispatch放在同一行计算百分比，属于对照口径错误，已撤回。单侧正确性、完整采样和cleanup通过仍保留，不等于两侧可以进行后端性能比较。

| 范围 | 核验发现 | 处理 |
| --- | --- | --- |
| 16p F1 full三策略 | 两侧均MTE Dispatch，同Combine/端口、开关、轮数与统计口径；原生727d369、TileXR74c0eca有各自版本绑定 | 保留已验收的同路径ABBA，不能解释为单独建域开销 |
| 16p F2 PR6 | 同候选ca648eb，两侧均URMA Dispatch＋URMA6 Combine，同首块MTE策略；T0/T1/C1，完整ABBA | 保留真正双URMA配对；不是PR1旧API或纯Dispatch数据 |
| 16p P1/P2六种裁剪 | 被测阶段路径一致；no-dispatch为旧冻结重放API，其余为新增阶段裁剪；准备策略、30轮单窗已标明 | 保留各自配置配对，不混合准备组，不把URMA准备标签当区间内URMA Dispatch |
| 16p U纯URMA Dispatch | 只有TileXR能力窗口 | 保持单侧，差异为空 |
| 16p旧173bb19 URMA full | 原生MTE Dispatch，TileXR URMA Dispatch | 撤回跨算法百分比，拆为独立记录 |
| 16p旧b583b25 MTE/URMA full | Dispatch相同但端口及完成策略不匹配，旧六口/两口问题已在后续诊断确认 | 撤回后端配对百分比，保留独立配置与原始样本 |
| 16p D1/D2/D3 | 原生参考未在诊断窗重跑，D1还有两口/六口差异 | overview拆开单侧；端口/CQE的TileXR单变量实验仅按原实验解释 |
| 32p A主矩阵及18种阶段配置 | 两侧被测路径、Combine/端口、T0/T1/C1一致；full为ABBA，非full为各侧30轮 | 保留同配置配对，窗口和入口差异继续注明 |
| 32p R/P/I | 含Dispatch时MTE对URMA；所有模式另有SDK365cb/11e3d08、准备或独立phase窗口差异 | 全部分行保留绝对耗时；撤回百分比，不只处理BS32或full |
| 32p auto能力 | 两侧实际宽度均[6,2]；一窗复用重验有原退出码缺口 | 仅保持有限能力证据，不新增性能行，不改写原FAIL |
| 64p | 已通过的14个case为原生MTE Dispatch＋URMA6/6+2 Combine；TileXR两窗失败 | 保留原生单侧绝对值，失败窗不纳入配对，不计算差异 |
| 8p PR6附录 | 两侧均URMA/URMA6、同融合调度，T0/C0完整ABBA | 独立规模保留，不能与16/32/64p C1混合 |

核验依据为各报告配置、固定worker/调用路径、归档摘要和机器可读结果；本次审计没有重跑NPU。历史测量与失败回执不删除，撤回的是派生的跨配置后端性能结论。两份32p派生JSON将旧百分比移到`retired_cross_configuration_percent`并标记`paired_comparison_eligible=false`，防止继续当有效配对生成表格。

overview维持16p、32p、64p分区及同p同op-mode合表。每行同时有两侧数值和百分比时，必须具备同路径、同端口策略、相同计时/统计及已验收配置；否则只列单侧记录。旧版本不能替代新候选验收，phase捕获窗口不能冒充phase关闭窗口，输出指纹相同不能证明性能配置相同。

发布后回读正文及远端文件，并检查服务端GFM表格结构、中文、单位和行列绑定。浏览器此前被拒绝，未重试或绕过；本次没有浏览器目视验收证据。
