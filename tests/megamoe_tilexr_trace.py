# Copyright (c) 2026, DeepGEMM Ascend contributors.
"""导出原生Dispatch phase trace，核对头部、容量及被裁剪阶段的事件缺席。"""
import json
from pathlib import Path


def export_trace(trace, path, mode, clock_alignment=None):
    import numpy as np
    array = trace.cpu().numpy()
    capacity = array.shape[1] - 2
    events = set()
    dropped = 0
    for lane in array:
        count, lost, start, stop, _, magic = map(int, lane[0, :6])
        if magic != 0x44474D4D54524333 or not 0 <= count <= capacity or stop < start or lost < 0:
            raise AssertionError('phase trace头部或计数无效')
        rows = lane[1:count + 1]
        if np.any(rows[:, 1] < rows[:, 0]):
            raise AssertionError('phase trace结束cycle早于开始cycle')
        events.update(map(int, rows[:, 2]))
        dropped += lost
    forbidden = set()
    if mode in ('dispatch', 'combine', 'dispatch-combine'):
        forbidden.update((4, 5, 6, 18, 19, 21))
    if mode in ('combine', 'no-dispatch', 'no-dispatch-combine'):
        forbidden.update((2, 3, 9, 10, 25, *range(27, 37), 37, 38, 41, 42, 44, 45, 46, 47,
                          52, 53, 54, 55, 56, 57, 58, 59, 61))
    if mode in ('dispatch', 'no-combine', 'no-dispatch-combine'):
        forbidden.update((13, 14, 15, 16, 17, 26))
    if events & forbidden:
        raise AssertionError(f'phase trace含被裁剪阶段事件: {sorted(events & forbidden)}')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as output:
        np.save(output, array, allow_pickle=False)
    result = dict(op_mode=mode, file=path.name, lanes=len(array), capacity=capacity,
                  records=int(array[:, 0, 0].sum()), dropped=dropped, events=sorted(events),
                  stage_exclusion='PASS', complete=dropped == 0, clock_coordinates='rank-local',
                  clock_alignment=clock_alignment,
                  aligned_clock_coordinates='rank0' if clock_alignment else None)
    path.with_suffix('.json').write_text(json.dumps(result, indent=2))
    return result
