# Copyright (c) 2026, DeepGEMM Ascend contributors.
"""功能：为分步 MegaMoE 选择 clock 对齐位置，并在调用前后记录当前 stream 的 event。
调用关系：非融合 baseline 与通信测试共用 StepRunner；clock 和 event factory 由调用方提供。
资源与生命周期：每轮 begin 重置记录；调用方须在 finish 读取耗时前同步对应 stream。
"""

from contextlib import nullcontext


# every暂不开放；待用户明确开放后再恢复入口及验证。
ALIGN_MODES = ('dispatch', 'combine', 'dispatch-combine', 'at-first')
OP_MODES = ('full', 'no-dispatch', 'no-combine', 'no-dispatch-combine', 'baseline', 'dispatch', 'combine', 'dispatch-combine')
FUSED_MODES = ('full', 'no-dispatch')


class StepRunner:
    """每轮显式 begin；只给被选中的 API 对齐，不将准备操作加入被测 step。"""

    def __init__(self, clock=None, align_mode='at-first', event_factory=None):
        if align_mode not in ALIGN_MODES:
            raise ValueError(f'未知 align-mode：{align_mode}')
        self.clock, self.align_mode = clock, align_mode
        self.event_factory = event_factory
        self.begin()

    def begin(self):
        self.records = []

    def run(self, name, function, *args, **kwargs):
        selected = (self.align_mode == 'at-first' and not self.records or
                    self.align_mode == name or
                    self.align_mode == 'dispatch-combine' and name in ('dispatch', 'combine'))
        context = self.clock.launch(name) if self.clock is not None and selected else nullcontext((None, None))
        with context as (alignment, before_launch):
            if before_launch is not None:
                before_launch()
            start = self.event_factory() if self.event_factory else None
            end = self.event_factory() if self.event_factory else None
            if start is not None:
                start.record()
            result = function(*args, **kwargs)
            if end is not None:
                end.record()
        self.records.append((name, start, end, alignment))
        return result

    def finish(self):
        """调用方先同步当前 stream，再读取本轮全部 event；关闭计时时不产生 event。"""
        return [dict(step=name, duration_us=start.elapsed_time(end) * 1000 if start else None,
                     clock_alignment=alignment) for name, start, end, alignment in self.records]
