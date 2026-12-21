# Copyright (c) 2026, DeepGEMM Ascend contributors.
"""功能：用 NPU stream event 采样单次 launch，并按同一轮配对各 rank 的耗时。
调用关系：timing 模块提供准备、提交和校验回调；结果校验模块调用统计函数生成分布。
资源与生命周期：每轮保留 context 和输出，执行 synchronize 与结果校验后丢弃引用；
event 区间从 ready callback 开始，到 launch 返回后的 end event 结束。
"""
from collections.abc import Mapping
import math


TIMING = 'npu_stream_event'
WARMUPS = 10
ITERATIONS = 30


def sample_launch(launch, *, prepare=None, before_launch=None, after_launch=None, synchronize=None,
                  event_factory=None, warmups=WARMUPS, iterations=ITERATIONS, defer_ready=False):
    """采样当前 NPU stream 中 launch(context) 提交的工作，返回微秒结果。

    每轮先执行 prepare()，其返回值作为 context 传给 before_launch 和 launch。
    准备、clock 校准/等待及参考校验应在 prepare/before_launch 中完成，均在起始
    event 之前。launch 只能提交所选 kernel，不能在其中夹带准备或参考算子。
    context 和 launch 返回值保活到本轮 synchronize 完成；各轮完成后才开始下一轮。
    回调应使用当前 stream，before_launch 入队的等待在同一 stream 的起始 event 前。

    event_factory 和 synchronize 默认延迟取 torch.npu；可注入 CPU 假实现检查契约。
    """
    if type(warmups) is not int or warmups < 0 or type(iterations) is not int or iterations < 1:
        raise ValueError('warmups 必须为非负整数，iterations 必须为正整数')
    if event_factory is None or synchronize is None:
        import torch
        if event_factory is None:
            event_factory = lambda: torch.npu.Event(enable_timing=True)
        if synchronize is None:
            synchronize = torch.npu.current_stream().synchronize
    samples = []
    for index in range(warmups + iterations):
        context = prepare() if prepare is not None else None
        measured = index >= warmups
        if measured:
            start, end = event_factory(), event_factory()
        ready_calls = 0

        def ready():
            nonlocal ready_calls
            ready_calls += 1
            if ready_calls != 1:
                raise RuntimeError('每轮必须恰好调用一次计时ready callback')
            if before_launch is not None:
                before_launch(context)
            if measured:
                start.record()

        if defer_ready:
            # native JIT入口在编译后、提交kernel前调用ready，clock及event不计入编译。
            result = launch(context, ready)
        else:
            ready()
            result = launch(context)
        if ready_calls != 1:
            raise RuntimeError('native入口未调用计时ready callback')
        if measured:
            end.record()
        synchronize()
        if after_launch is not None:
            after_launch(context, result)
        if measured:
            duration = float(start.elapsed_time(end)) * 1000
            if not math.isfinite(duration) or duration <= 0:
                raise ValueError(f'无效的 NPU stream event 耗时: {duration}')
            samples.append(dict(iteration=index - warmups + 1, duration_us=duration))
        # 不跨轮保留输出或准备资源，避免正式采样随轮数增加HBM占用。
        del result, context
    return dict(timing=TIMING, warmups=warmups, measured=iterations, samples=samples)


def distribution(values):
    """线性插值分位数，与原 runner 的 P50/P95 口径一致，补齐 P99 和极差。"""
    ordered = sorted(values)
    if not ordered or any(not math.isfinite(value) for value in ordered):
        raise ValueError('统计样本必须非空且全部有限')

    def percentile(q):
        index = q * (len(ordered) - 1)
        low, high = math.floor(index), math.ceil(index)
        return ordered[low] + (index - low) * (ordered[high] - ordered[low])

    return dict(count=len(ordered), min=ordered[0], max=ordered[-1],
                range=ordered[-1] - ordered[0], p50=percentile(.5),
                p95=percentile(.95), p99=percentile(.99))


def summarize_rank_samples(records, expected_ranks, *, warmups=WARMUPS, iterations=ITERATIONS, timing=TIMING):
    """records 为 {整数rank: sample_launch结果}，严格配对每个 rank 的同一轮。

    expected_ranks 为参与rank总数，要求0..expected_ranks-1全部存在。拒绝缺rank、
    非event计时、预热/正式轮数不一致、轮号缺失/重复/乱序和非正有限耗时。
    """
    if type(expected_ranks) is not int or expected_ranks < 1:
        raise ValueError('expected_ranks 必须为正整数')
    if (not isinstance(records, Mapping) or any(type(rank) is not int for rank in records) or
            set(records) != set(range(expected_ranks))):
        raise ValueError('rank 集合不完整，必须包含全部0..expected_ranks-1')
    durations_by_rank = []
    expected_iterations = list(range(1, iterations + 1))
    for rank in range(expected_ranks):
        record = records[rank]
        if (record.get('timing') != timing or record.get('warmups') != warmups or
                record.get('measured') != iterations):
            raise ValueError(f'rank {rank} 的计时类型或预热/正式轮数不一致')
        samples = record['samples']
        if [row['iteration'] for row in samples] != expected_iterations:
            raise ValueError(f'rank {rank} 的 iteration 缺失、重复或顺序不一致')
        durations = [float(row['duration_us']) for row in samples]
        if any(not math.isfinite(value) or value <= 0 for value in durations):
            raise ValueError(f'rank {rank} 的 duration_us 必须为正有限值')
        durations_by_rank.append(durations)
    paired = []
    for index in range(iterations):
        durations = [row[index] for row in durations_by_rank]
        fastest, slowest = min(durations), max(durations)
        paired.append(dict(iteration=index + 1, min_us=fastest, max_us=slowest,
                           range_us=slowest - fastest, fastest_rank=durations.index(fastest),
                           slowest_rank=durations.index(slowest)))
    return dict(timing=timing, ranks=expected_ranks, warmups=warmups, measured=iterations,
                iterations=paired,
                all_rank_duration_us=distribution([x for row in durations_by_rank for x in row]),
                rank_range_us=distribution([row['range_us'] for row in paired]),
                slowest_rank_us=distribution([row['max_us'] for row in paired]))
