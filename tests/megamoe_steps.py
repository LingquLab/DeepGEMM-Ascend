# Copyright (c) 2026, DeepGEMM Ascend contributors.
"""为非融合 MegaMoE 的 API step 选择对齐位置并记录当前 stream 的 event 区间。"""

from contextlib import nullcontext


ALIGN_MODES = ('dispatch', 'combine', 'dispatch-combine', 'every', 'at-first')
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
        selected = (self.align_mode == 'every' or
                    self.align_mode == 'at-first' and not self.records or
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
