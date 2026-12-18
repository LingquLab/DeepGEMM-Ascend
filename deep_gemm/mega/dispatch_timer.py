# Copyright (c) 2026, DeepGEMM Ascend contributors.
"""分配、解码原生 MegaMoE timer，并提取融合 combine 的逐轮时间包络。"""

import argparse
from array import array
import csv
import json
from pathlib import Path
import sys


# Keep in sync with include/deep_gemm/ep64_dispatch/timer_layout.hpp.
TIMER_PROTOCOL_VERSION = 5
FIXED_NAMES = [
    'KERNEL_TIMING', 'AIV_METADATA', 'AIC_METADATA_WAIT', 'AIC_END_SYNC',
    'AIV_FINAL_CROSS_RANK_WAIT', 'AIV_OUTPUT_SYNC', 'AIV_FINAL_REDUCE_POLL',
]
DYNAMIC_NAMES = [
    'AIV_DISPATCH_WAIT', 'AIV_DISPATCH_ISSUE', 'AIV_DISPATCH_SYNC',
    'AIV_GMM1_PROLOGUE_ISSUE', 'AIV_GMM2_PROLOGUE_ISSUE', 'AIC_GMM1_WAIT',
    'AIC_GMM2_WAIT', 'AIC_GMM1_ISSUE', 'AIC_GMM2_ISSUE', 'AIC_SHARED_GMM1_ISSUE',
    'AIC_SHARED_GMM2_ISSUE', 'AIV_SWIGLU_ISSUE', 'AIV_SHARED_SWIGLU_ISSUE',
    'AIV_COMBINE_WAIT', 'AIV_SHARED_GMM2_WAIT', 'AIV_COMBINE_ISSUE', 'AIV_REDUCE_ISSUE',
    'AIV1_SCHED_POLL',
    'AIV_DISPATCH_BLOCK',
]
MAX_DYNAMIC_ITER = 8192
N_CORE_COUNT = 96
COUNTERS_PER_CORE = ((len(FIXED_NAMES) + len(DYNAMIC_NAMES) * MAX_DYNAMIC_ITER) * 2 + 15) // 16 * 16
DYNAMIC_ITER_PER_CORE = (len(DYNAMIC_NAMES) + 15) // 16 * 16
N_TIMING_COUNTER = N_CORE_COUNT * COUNTERS_PER_CORE
N_TIMING_COUNT_END = N_TIMING_COUNTER + N_CORE_COUNT * DYNAMIC_ITER_PER_CORE
MAX_TAGGED_ITER = 256
TAG_FAMILIES = ('AIV_DISPATCH_WAIT', 'AIV_DISPATCH_ISSUE', 'AIV_DISPATCH_SYNC', 'AIC_GMM1_ISSUE', 'AIV_DISPATCH_BLOCK')
TAGS_PER_CORE = len(TAG_FAMILIES) * MAX_TAGGED_ITER
DISPATCH_BASE = N_TIMING_COUNT_END + N_CORE_COUNT * TAGS_PER_CORE
DISPATCH_CAPACITY = 4096
DISPATCH_WORDS = 7
DISPATCH_STRIDE = 16 + DISPATCH_CAPACITY * DISPATCH_WORDS
TOTAL_BUFFER_SIZE = DISPATCH_BASE + N_CORE_COUNT // 3 * 2 * DISPATCH_STRIDE
# Phase ID -> native family and payload fields, in device order.
DETAILS = {
    14: ('AIV_COMBINE_SYNC', 'tile reserved completed_blocks'),
    38: ('AIV_DISPATCH_PACK', 'expert peer rows batch'),
    42: ('AIV_DISPATCH_INBOX_WAIT', 'tile peer ready_slot'),
    58: ('AIV_DISPATCH_CHUNK_POST', 'sender batch head first_batch'),
    62: ('AIV_DISPATCH_WQE_BUILD', 'head jobs bb ranges'),
    63: ('AIV_DISPATCH_SQ_PUBLISH', 'head jobs bb wait_mte3'),
    64: ('AIV_DISPATCH_DOORBELL', 'previous_head head completions route'),
    75: ('AIV_COMBINE_DOORBELL', 'previous_head head rows route'),
    65: ('AIV_DISPATCH_BATCH', 'batch peer rows heads'),
    66: ('AIV_DISPATCH_READY_PROBE', 'batch peer hit sample'),
    67: ('AIV_DISPATCH_READY_HIT', 'tile peer batch src_slot'),
    68: ('AIV_DISPATCH_SOURCE_READY', 'batch peer rows expert'),
    69: ('AIV_DISPATCH_SEND_DONE', 'sender batches head'),
    70: ('AIV_DISPATCH_SEND_BEGIN', 'sender batches head'),
    71: ('AIV_DISPATCH_RECV_BEGIN', 'tile'),
    72: ('AIV_DISPATCH_SOURCE_WAIT', 'batch peer expert'),
    73: ('AIV_DISPATCH_RECORD_RETRY', 'tile peer src_slot'),
    74: ('AIV_DISPATCH_MTE_WRITE', 'batch peer rows expert'),
    76: ('AIV_DISPATCH_SETUP', 'sender ranks mesh_peer'),
    77: ('AIV_DISPATCH_RETIRE_PROBE', 'batch peer hit'),
    78: ('AIV_DISPATCH_PULL_SETUP', 'tile expert first_row valid_rows'),
    79: ('AIV_DISPATCH_PULL_ROW', 'tile peer batch row_info'),
}
VERSION_OFFSET = COUNTERS_PER_CORE - 1
CYCLES_PER_US = 1000  # asc_get_system_cycle uses the 1 GHz system counter.

LANES = ('AIC', 'AIV0', 'AIV1')
AIV0_ONLY = {'AIV_METADATA', 'AIV_GMM1_PROLOGUE_ISSUE', 'AIV_GMM2_PROLOGUE_ISSUE'}
AIV_BOTH = {'AIV_REDUCE_ISSUE', 'AIV_FINAL_CROSS_RANK_WAIT', 'AIV_OUTPUT_SYNC', 'AIV_FINAL_REDUCE_POLL'}
ENVELOPES = {'KERNEL_TIMING', 'AIV1_SCHED_POLL', 'AIV_FINAL_REDUCE_POLL'}
COMBINE_FAMILIES = ('AIV_COMBINE_ISSUE', 'AIV_REDUCE_ISSUE', 'AIV_COMBINE_WAIT')


def summarize_combine_rows(rows, rank=0):
    """汇总各 lane 的首/末事件；时间包络包含流水重叠，不将 AIV 时间相加。"""
    starts, outputs = [], []
    families = {name: [] for name in COMBINE_FAMILIES}
    for lane, row in enumerate(rows):
        version, first, last, output_start, output_end, *dynamic = row
        if version != TIMER_PROTOCOL_VERSION or not 0 < first <= last:
            raise ValueError(f'rank {rank} lane {lane}: invalid native combine timer')
        if output_start or output_end:
            if not first <= output_start <= output_end <= last:
                raise ValueError(f'rank {rank} lane {lane}: invalid output sync range')
            outputs.append(output_end)
        for index, name in enumerate(COMBINE_FAMILIES):
            count, begin, end = dynamic[3 * index:3 * index + 3]
            if not 0 <= count <= MAX_DYNAMIC_ITER:
                raise ValueError(f'rank {rank} lane {lane}: invalid {name} count')
            if count:
                if not first <= begin <= end <= last:
                    raise ValueError(f'rank {rank} lane {lane}: invalid {name} range')
                families[name].append((count, begin, end))
                if name != 'AIV_COMBINE_WAIT':
                    starts.append(begin)
    if not starts or not outputs or max(outputs) < min(starts):
        raise ValueError(f'rank {rank}: missing combine issue/reduction/output completion')
    return dict(rank=rank, timer_protocol=TIMER_PROTOCOL_VERSION,
        combine_envelope_us=(max(outputs) - min(starts)) / CYCLES_PER_US,
        first_cycle=min(starts), last_cycle=max(outputs),
        families={name: dict(active_lanes=len(values), events=sum(v[0] for v in values),
            span_us=(max(v[2] for v in values) - min(v[1] for v in values)) / CYCLES_PER_US
            if values else None) for name, values in families.items()})


def collect_combine_sample(timer, rank=0):
    """只复制少量首/末计数，避免每轮将完整约204MiB的timer复制到Host。"""
    import torch

    lanes = torch.arange(N_CORE_COUNT, dtype=torch.int64, device=timer.device)
    bases = lanes * COUNTERS_PER_CORE
    fixed = FIXED_NAMES.index('AIV_OUTPUT_SYNC') * 2
    columns = [timer.index_select(0, bases + offset) for offset in
               (VERSION_OFFSET, 0, 1, fixed, fixed + 1)]
    for name in COMBINE_FAMILIES:
        event_type = DYNAMIC_NAMES.index(name)
        count = timer.index_select(0, N_TIMING_COUNTER + lanes * DYNAMIC_ITER_PER_CORE + event_type)
        begin = bases + 2 * (len(FIXED_NAMES) + event_type * MAX_DYNAMIC_ITER)
        columns.extend((count, timer.index_select(0, begin),
                        timer.index_select(0, begin + 2 * (count - 1).clamp(min=0, max=MAX_DYNAMIC_ITER - 1) + 1)))
    return summarize_combine_rows(torch.stack(columns, dim=1).cpu().tolist(), rank)


def allocate_timer(device):
    import torch

    return torch.zeros(TOTAL_BUFFER_SIZE, dtype=torch.int64, device=device)


def category(family):
    if family.endswith('_ISSUE'):
        return 'issue'
    if family.endswith('_WAIT'):
        return 'native_wait'
    if family.endswith('_SYNC'):
        return 'native_sync'
    if family.endswith('_POLL'):
        return 'poll_envelope'
    return 'scalar_envelope'


def decode(raw, rank=0, *, details=None):
    if len(raw) != TOTAL_BUFFER_SIZE:
        raise ValueError(f'rank {rank}: expected {TOTAL_BUFFER_SIZE} int64 values for timer v{TIMER_PROTOCOL_VERSION}, got {len(raw)}')
    events = []
    for lane in range(N_CORE_COUNT):
        core, lane_idx = divmod(lane, len(LANES))
        base = lane * COUNTERS_PER_CORE
        count_base = N_TIMING_COUNTER + lane * DYNAMIC_ITER_PER_CORE
        version = int(raw[base + VERSION_OFFSET])
        if version != TIMER_PROTOCOL_VERSION:
            raise ValueError(f'rank {rank} lane {lane}: timer version {version}, expected {TIMER_PROTOCOL_VERSION}; '
                             'check that the kernel finished and the wheel/JIT headers match the decoder')
        first, last = int(raw[base]), int(raw[base + 1])
        if not 0 < first <= last:
            raise ValueError(f'rank {rank} lane {lane}: invalid kernel clock range {first}, {last}')

        def record(family, index, slot, optional=False):
            start, end = int(raw[base + slot * 2]), int(raw[base + slot * 2 + 1])
            if optional and start == end == 0:
                return
            if not first <= start <= end <= last:
                raise ValueError(f'rank {rank} lane {lane}: invalid {family}[{index}] range {start}, {end}')
            if family.startswith('AIC_'):
                allowed = (0,)
            elif family in AIV0_ONLY:
                allowed = (1,)
            elif family in AIV_BOTH:
                allowed = (1, 2)
            elif family.startswith(('AIV_', 'AIV1_')):
                allowed = (2,)
            else:
                allowed = (0, 1, 2)
            if lane_idx not in allowed:
                raise ValueError(f'rank {rank} lane {lane}: unexpected event {family}')
            tile, rows = None, None
            if family in TAG_FAMILIES and 0 <= index < MAX_TAGGED_ITER:
                tag = int(raw[N_TIMING_COUNT_END + lane * TAGS_PER_CORE
                              + TAG_FAMILIES.index(family) * MAX_TAGGED_ITER + index])
                if family in ('AIV_DISPATCH_BLOCK', 'AIV_DISPATCH_ISSUE'):
                    tile, rows = (tag >> 32) - 1, tag & 0xffffffff
                    if tile < 0 or not 0 < rows <= 256:
                        raise ValueError(f'rank {rank} lane {lane}: invalid receive block tag {tag}')
                elif tag < 2 or (family != 'AIV_DISPATCH_ISSUE' and tag & 1):
                    raise ValueError(f'rank {rank} lane {lane}: missing or invalid {family}[{index}] tile tag {tag}')
                else:
                    tile = (tag >> 1) - 1
            events.append((rank, core, LANES[lane_idx], family, index, start, end, tile, rows))

        for slot, family in enumerate(FIXED_NAMES):
            record(family, -1, slot, optional=slot != 0)
        # Each routed Linear1 task emits a wait and an issue on the same AIC.
        # Reuse its existing tile tag without changing the device buffer.
        waits = []
        for event_type, family in enumerate(DYNAMIC_NAMES):
            count = int(raw[count_base + event_type])
            if not 0 <= count <= MAX_DYNAMIC_ITER:
                raise ValueError(f'rank {rank} lane {lane}: {family} count {count} exceeds capacity '
                                 f'{MAX_DYNAMIC_ITER} or is invalid; refusing a truncated trace')
            offset = len(FIXED_NAMES) + event_type * MAX_DYNAMIC_ITER
            if family == 'AIC_GMM1_WAIT':
                waits = range(len(events), len(events) + count)
            for index in range(count):
                record(family, index, offset + index)
                if family == 'AIC_GMM1_ISSUE' and count == len(waits):
                    w = waits[index]
                    if events[w][6] <= events[-1][5]:
                        events[w] = (*events[w][:7], events[-1][7], None)
        if lane_idx == 0:
            continue
        stream = DISPATCH_BASE + (2 * core + lane_idx - 1) * DISPATCH_STRIDE
        count = int(raw[stream])
        if not 0 <= count <= DISPATCH_CAPACITY:
            raise ValueError(f'rank {rank} lane {lane}: detail count {count}, refusing a truncated trace')
        indices = {}
        for i in range(count):
            pos = stream + 16 + DISPATCH_WORDS * i
            start, end, event_id, *payload = (int(raw[pos + j]) for j in range(DISPATCH_WORDS))
            if (event_id not in DETAILS or lane_idx != (1 if event_id == 66 else 2)
                    or not first <= start <= end <= last):
                raise ValueError(f'rank {rank} lane {lane}: invalid detail {event_id} at index {i}')
            family, fields = DETAILS[event_id]
            args = dict(zip(fields.split(), payload))
            if event_id in (64, 75):
                group, index = divmod(args.pop('route'), 1 << 32)
                if group == 1:
                    args.update(transport='fullmesh', peer=index, qp=index % 8)
                elif group in (2, 6):
                    args.update(transport='network', ports=group, qp=index)
                elif group:
                    raise ValueError(f'Invalid doorbell route group {group}')
            if event_id == 79:
                info = args.pop('row_info')
                kind = info >> 32
                if not 0 <= kind <= 3:
                    raise ValueError(f'Invalid Dispatch Ready state {kind}')
                args.update(row=info & 0xffff, src_slot=(info >> 16) & 0xffff,
                            ready=('self', 'first_hit', 'reuse', 'after_miss')[kind])
            if event_id == 65:
                heads = args.pop('heads')
                args.update(previous_head=(heads >> 32) & 0xffffffff, head=heads & 0xffffffff)
            index = indices.get(family, 0)
            indices[family] = index + 1
            if details is not None:
                details[len(events)] = dict(phase_id=event_id, **args)
            events.append((rank, core, LANES[lane_idx], family, index, start, end,
                           args.get('tile'), args.get('rows')))
    return events


def export_trace(raw, directory, rank=0, clock_alignment=None):
    """Write a lossless cycle CSV and compact Chrome/Perfetto JSON for one rank."""
    details = {}
    events = decode(raw, rank, details=details)
    offset = clock_alignment['offset_cycles'] if clock_alignment else 0
    origin = clock_alignment['reference_cycle'] if clock_alignment else min(event[5] for event in events)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    stem = f'rank{rank:04d}_timer'
    with (directory / f'{stem}.csv').open('w', encoding='utf-8', newline='') as out:
        writer = csv.writer(out)
        writer.writerow(('rank', 'core', 'lane', 'family', 'local_index', 'start_cycle', 'end_cycle',
                         'routed_tile', 'dispatch_rows', 'category', 'phase_id', 'peer', 'batch', 'details'))
        for i, event in enumerate(events):
            args = details.get(i, {})
            writer.writerow((*event, category(event[3]), args.get('phase_id'), args.get('peer'),
                             args.get('batch'), json.dumps(args, separators=(',', ':')) if args else ''))

    with (directory / f'{stem}.json').open('w', encoding='utf-8') as out:
        # Stream JSON records: don't keep a second full list of Python event objects.
        out.write('{"traceEvents":[')
        for lane in range(N_CORE_COUNT):
            core, lane_idx = divmod(lane, len(LANES))
            label = ('AIC_0', 'AIV_0', 'AIV_1')[lane_idx]
            for name, args in (('thread_name', {'name': f'group_{core:02d}_{label}'}),
                               ('thread_sort_index', {'sort_index': lane})):
                json.dump(dict(ph='M', name=name, pid=rank, tid=lane, args=args), out, separators=(',', ':'))
                out.write(',')
        for i, (_, core, lane, family, index, start, end, tile, rows) in enumerate(events):
            if i:
                out.write(',')
            name = family if index < 0 else f'{family}_{index}'
            tid = core * len(LANES) + LANES.index(lane)
            duration = (end - start) / CYCLES_PER_US
            event = dict(ph='X', name=name, cat=category(family), pid=rank, tid=tid,
                         ts=(start + offset - origin) / CYCLES_PER_US)
            if i in details:
                event['args'] = details[i]
            if start == end and i in details:
                event.update(ph='i', s='t')
            elif family in ENVELOPES:
                # 包络与实际工作重叠，用同轨标记保留区间，避免查看器再堆一层泳道。
                event.update(ph='i', s='t', args={'duration_us': duration})
            else:
                event['dur'] = duration
            if tile is not None:
                event.setdefault('args', {})['routed_tile'] = tile
                if rows is not None:
                    event['args']['dispatch_rows'] = rows
            json.dump(event, out, separators=(',', ':'))
        out.write('],"metadata":')
        json.dump(dict(timer_protocol=TIMER_PROTOCOL_VERSION, cycles_per_us=CYCLES_PER_US,
                       origin_cycle=origin, clock_alignment=clock_alignment,
                       kernel_span_us=(max(event[6] for event in events if event[3] == 'KERNEL_TIMING') -
                                       min(event[5] for event in events if event[3] == 'KERNEL_TIMING')) / CYCLES_PER_US,
                       envelopes='Thread markers carry the full interval in args.duration_us',
                       clock='rank0-calibrated' if clock_alignment else 'rank-relative; not synchronized across ranks',
                       issue='Scalar command issue, not hardware completion',
                       poll='Scalar polling envelopes can include useful work; gaps are not proof of idle hardware',
                       dispatch_sync='payload drain and progress submission; GMM1 issue marks consumer observation',
                       tags=f'Rank-local routed M-tile; first {MAX_TAGGED_ITER} records per tagged family/lane',
                       index='sequence within this lane and event family, not a global tile ID'),
                  out, separators=(',', ':'))
        out.write('}\n')
    return len(events)


def main():
    parser = argparse.ArgumentParser(description='Decode a little-endian int64 timer buffer without an NPU')
    parser.add_argument('raw', type=Path, help='raw snapshot, e.g. timer.cpu().numpy().tofile(path)')
    parser.add_argument('--out-dir', required=True, type=Path)
    parser.add_argument('--rank', default=0, type=int)
    args = parser.parse_args()
    if args.raw.stat().st_size != TOTAL_BUFFER_SIZE * 8:
        parser.error(f'expected exactly {TOTAL_BUFFER_SIZE * 8} bytes for protocol v{TIMER_PROTOCOL_VERSION}')
    raw = array('q')
    with args.raw.open('rb') as stream:
        raw.fromfile(stream, TOTAL_BUFFER_SIZE)
    if sys.byteorder != 'little':
        raw.byteswap()
    print(f'{export_trace(raw, args.out_dir, args.rank)} events written to {args.out_dir}')


if __name__ == '__main__':
    main()
