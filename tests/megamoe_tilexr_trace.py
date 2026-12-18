# Copyright (c) 2026, DeepGEMM Ascend contributors.
"""导出URMA原始phase或MTE原生GM timer投影，分别验证被裁剪阶段缺席。"""
import json
from pathlib import Path

MAGIC = 0x44474D4D54524333


def export_native_events(events, path, mode, clock_alignment=None):
    """保留原生timer的真实事件与cycle，不伪造URMA细分事件或截断记录。"""
    import numpy as np
    from megamoe_tilexr_modes import MODES
    stages = MODES[mode]
    names = sorted({row[3] for row in events})
    forbidden = set()
    if 'dispatch' not in stages:
        forbidden.add('AIV_METADATA')
        forbidden.update(name for name in names if name.startswith('AIV_DISPATCH_'))
    if 'gmm' not in stages:
        forbidden.update(name for name in names if 'GMM' in name or 'SWIGLU' in name)
        forbidden.update(('AIC_METADATA_WAIT', 'AIV_COMBINE_WAIT'))
    if 'combine' not in stages:
        # COMBINE_WAIT是GMM2/FIX等待，END/OUTPUT_SYNC属于公共收尾，不能禁用。
        forbidden.update(('AIV_COMBINE_SYNC', 'AIV_COMBINE_DOORBELL', 'AIV_COMBINE_ISSUE', 'AIV_REDUCE_ISSUE',
                          'AIV_FINAL_REDUCE_POLL', 'AIV_FINAL_CROSS_RANK_WAIT'))
    if set(names) & forbidden:
        raise AssertionError(f'phase trace含被裁剪阶段事件: {sorted(set(names) & forbidden)}')
    if not events:
        raise AssertionError('原生timer没有事件')
    # 使用独立命名空间；ID由名称确定，不能随某次捕获缺席的事件变化。
    from deep_gemm.mega.timer import DETAILS, FIXED_NAMES, DYNAMIC_NAMES, LANES, N_CORE_COUNT
    event_names = {str(1000 + index): name for index, name in enumerate(FIXED_NAMES + DYNAMIC_NAMES)}
    event_names.update({str(2000 + key): name for key, (name, _) in DETAILS.items()})
    ids = {name: int(event_id) for event_id, name in event_names.items()}
    per_lane = [[] for _ in range(N_CORE_COUNT)]
    for _, core, lane, family, index, begin, end, tile, rows in events:
        per_lane[core * len(LANES) + LANES.index(lane)].append(
            (begin, end, ids[family], index, -1 if tile is None else tile, -1 if rows is None else rows, 0, 0))
    capacity = max(map(len, per_lane))
    array = np.zeros((N_CORE_COUNT, capacity + 2, 8), dtype=np.int64)
    for lane, records in enumerate(per_lane):
        envelopes = [row for row in records if row[2] == ids['KERNEL_TIMING']]
        if len(envelopes) != 1:
            raise AssertionError(f'原生timer lane {lane} 缺少唯一kernel包络')
        begin, end = envelopes[0][:2]
        array[lane, 0, :6] = (len(records), 0, begin, end, 1, MAGIC)
        array[lane, 1:len(records) + 1] = records
    return _write_trace(array, path, mode, clock_alignment,
                        source='native_gm_timer_projection', event_names=event_names,
                        timing_semantics='scalar issue/poll envelopes; not hardware completion',
                        tile_tags='native bounded sidecar; missing tags use -1',
                        record_columns=['start_cycle', 'end_cycle', 'event_id', 'local_index',
                                        'routed_tile', 'dispatch_rows', 'reserved0', 'reserved1'])


def export_native_trace(raw, path, mode, rank=0, clock_alignment=None):
    from deep_gemm.mega.timer import decode
    return export_native_events(decode(raw, rank), path, mode, clock_alignment)


def _write_trace(array, path, mode, clock_alignment, **metadata):
    import numpy as np
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as output:
        np.save(output, array, allow_pickle=False)
    result = dict(op_mode=mode, file=path.name, lanes=len(array), capacity=array.shape[1] - 2,
                  records=int(array[:, 0, 0].sum()), dropped=int(array[:, 0, 1].sum()),
                  events=sorted({int(row[2]) for lane in array for row in lane[1:int(lane[0, 0]) + 1]}),
                  stage_exclusion='PASS', complete=not bool(array[:, 0, 1].sum()),
                  clock_coordinates='rank-local', clock_alignment=clock_alignment,
                  aligned_clock_coordinates='rank0' if clock_alignment else None, **metadata)
    path.with_suffix('.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result


def _dispatch_tail(array):
    """Compare rank-local AIV1 completion stamps without assuming core == source."""
    from collections import defaultdict
    sync = defaultdict(dict)
    waits = defaultdict(int)
    peers = defaultdict(set)
    inbox = defaultdict(int)
    for lane_idx, lane in enumerate(array):
        core, kind = divmod(lane_idx, 3)
        if kind == 1:
            continue
        rows = lane[1:int(lane[0, 0]) + 1]
        for row in rows:
            event = int(row[2])
            if event not in (10, 42, 60, 79):
                continue
            start, end, _, tile, peer = map(int, row[:5])
            if event == 60:  # AIC: task holds the task index, detail0 is the tile.
                waits[peer] = max(waits[peer], end - start)
            elif event == 10:
                sync[tile][core] = end
            elif event == 42:
                inbox[tile, core] += end - start
            else:
                peers[tile, core].add(peer)
    result = []
    for tile, stamps in sorted(sync.items()):
        if len(stamps) != 32:
            continue
        times = sorted(stamps.values())
        last = [c for c, t in sorted(stamps.items()) if t == times[-1]]
        result.append(dict(tile=tile, sync_gap_cycles={str(i): times[-1] - times[i-1] for i in (1, 16, 28, 31)},
                           last=[dict(core=c, sources=sorted(peers[tile, c]), inbox_cycles=inbox[tile, c])
                                 for c in last], max_input_wait_cycles=waits[tile]))
    return result


def export_trace(trace, path, mode, clock_alignment=None):
    import numpy as np
    array = trace.cpu().numpy()
    capacity = array.shape[1] - 2
    events = set()
    for lane in array:
        count, lost, start, stop, _, magic = map(int, lane[0, :6])
        if magic != MAGIC or not 0 <= count <= capacity or stop < start or lost < 0:
            raise AssertionError('phase trace头部或计数无效')
        rows = lane[1:count + 1]
        if np.any(rows[:, 1] < rows[:, 0]):
            raise AssertionError('phase trace结束cycle早于开始cycle')
        events.update(map(int, rows[:, 2]))
    forbidden = set()
    if mode in ('dispatch', 'combine', 'dispatch-combine'):
        # 输入等待也属于GMM；20/23是所有模式共有的退休与通信排空。
        forbidden.update((4, 5, 6, 7, 8, 11, 12, 18, 19, 21, 22, 24, 48, 49, 50, 51, 60))
    if mode in ('combine', 'no-dispatch', 'no-dispatch-combine'):
        forbidden.update((2, 3, 9, 10, 25, *range(27, 37), 37, 38, 41, 42, 44, 45, 46, 47,
                          52, 53, 54, 55, 56, 57, 58, 59, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 76, 77, 78, 79))
    if mode in ('dispatch', 'no-combine', 'no-dispatch-combine'):
        forbidden.update((13, 14, 15, 16, 17, 26, 75))
    if events & forbidden:
        raise AssertionError(f'phase trace含被裁剪阶段事件: {sorted(events & forbidden)}')
    return _write_trace(array, path, mode, clock_alignment, source='urma_device_phase',
                        dispatch_tail=_dispatch_tail(array) if 10 in events and not array[:, 0, 1].any() else [],
                        event_names={'62': 'DispatchWqeBuild', '63': 'DispatchSqPublish', '64': 'DispatchDoorbell',
                                     '65': 'DispatchBatch', '66': 'DispatchReadyProbe', '67': 'DispatchReadyHit',
                                     '68': 'DispatchSourceReady', '69': 'DispatchSendDone',
                                     '70': 'DispatchSendBegin', '71': 'DispatchRecvBegin',
                                     '72': 'DispatchSourceWait', '73': 'DispatchRecordRetry',
                                     '74': 'DispatchMteWrite', '75': 'CombineDoorbell',
                                     '76': 'DispatchSetup', '77': 'DispatchRetireProbe',
                                     '78': 'DispatchPullSetup', '79': 'DispatchPullRow'})
