"""Allocate and decode native MegaMoE traces. The decoder does not require torch."""

import argparse
from array import array
import csv
import json
from pathlib import Path
import sys


# Keep in sync with include/deep_gemm/mega_moe_timer.hpp.
TIMER_PROTOCOL_VERSION = 5
FIXED_NAMES = [
    'KERNEL_TIMING', 'AIV_METADATA', 'AIC_METADATA_WAIT', 'AIC_END_SYNC',
    'AIV_FINAL_CROSS_RANK_WAIT', 'AIV_OUTPUT_SYNC',
]
DYNAMIC_NAMES = [
    'AIV_DISPATCH_WAIT', 'AIV_DISPATCH_ISSUE', 'AIV_DISPATCH_SYNC',
    'AIV_GMM1_PROLOGUE_ISSUE', 'AIV_GMM2_PROLOGUE_ISSUE', 'AIC_GMM1_WAIT',
    'AIC_GMM2_WAIT', 'AIC_GMM1_ISSUE', 'AIC_GMM2_ISSUE', 'AIC_SHARED_GMM1_ISSUE',
    'AIC_SHARED_GMM2_ISSUE', 'AIV_SWIGLU_ISSUE', 'AIV_SHARED_SWIGLU_ISSUE',
    'AIV_COMBINE_WAIT', 'AIV_SHARED_GMM2_WAIT', 'AIV_COMBINE_ISSUE', 'AIV_REDUCE_ISSUE',
    'AIV_COMBINE_LOAD_ISSUE', 'AIV_COMBINE_QUANT_ISSUE', 'AIV_COMBINE_PUSH_ISSUE',
    'AIV_COMBINE_RECV_ISSUE', 'AIV_COMBINE_DEQUANT_REDUCE_ISSUE', 'AIV_COMBINE_WRITEBACK_ISSUE',
    'AIV_COMBINE_QUANT_READY_WAIT', 'AIV_COMBINE_QUANT_VECTOR',
    'AIV_COMBINE_REDUCE_READY_WAIT', 'AIV_COMBINE_REDUCE_VECTOR',
]
MAX_DYNAMIC_ITER = 8192
N_CORE_COUNT = 96
COUNTERS_PER_CORE = ((len(FIXED_NAMES) + len(DYNAMIC_NAMES) * MAX_DYNAMIC_ITER) * 2 + 15) // 16 * 16
DYNAMIC_ITER_PER_CORE = (len(DYNAMIC_NAMES) + 15) // 16 * 16
N_TIMING_COUNTER = N_CORE_COUNT * COUNTERS_PER_CORE
TOTAL_BUFFER_SIZE = N_TIMING_COUNTER + N_CORE_COUNT * DYNAMIC_ITER_PER_CORE
VERSION_OFFSET = COUNTERS_PER_CORE - 1
CYCLES_PER_US = 1000  # asc_get_system_cycle uses the 1 GHz system counter.

LANES = ('AIC', 'AIV0', 'AIV1')
AIV0_ONLY = {'AIV_METADATA', 'AIV_GMM1_PROLOGUE_ISSUE', 'AIV_GMM2_PROLOGUE_ISSUE'}
AIV_BOTH = {
    'AIV_REDUCE_ISSUE', 'AIV_FINAL_CROSS_RANK_WAIT', 'AIV_OUTPUT_SYNC',
    'AIV_COMBINE_RECV_ISSUE', 'AIV_COMBINE_DEQUANT_REDUCE_ISSUE', 'AIV_COMBINE_WRITEBACK_ISSUE',
    'AIV_COMBINE_REDUCE_READY_WAIT', 'AIV_COMBINE_REDUCE_VECTOR',
}
COMBINE_TRACKS = {
    'AIV_COMBINE_LOAD_ISSUE': (1, 'sender load'),
    'AIV_COMBINE_QUANT_READY_WAIT': (2, 'sender readiness'),
    'AIV_COMBINE_QUANT_ISSUE': (3, 'quantize issue'),
    'AIV_COMBINE_QUANT_VECTOR': (4, 'quantize completion'),
    'AIV_COMBINE_PUSH_ISSUE': (5, 'matrix-row send'),
    'AIV_COMBINE_RECV_ISSUE': (6, 'receiver load'),
    'AIV_COMBINE_REDUCE_READY_WAIT': (7, 'receiver readiness'),
    'AIV_COMBINE_DEQUANT_REDUCE_ISSUE': (8, 'dequantize/reduce issue'),
    'AIV_COMBINE_REDUCE_VECTOR': (9, 'reduce completion'),
    'AIV_COMBINE_WRITEBACK_ISSUE': (10, 'output writeback'),
}


def allocate_timer(device):
    import torch

    return torch.zeros(TOTAL_BUFFER_SIZE, dtype=torch.int64, device=device)


def category(family):
    if family.endswith('_VECTOR'):
        return 'diagnostic_vector_completion'
    if family.endswith('_ISSUE'):
        return 'issue'
    if family.endswith('_WAIT'):
        return 'native_wait'
    if family.endswith('_SYNC'):
        return 'native_sync'
    return 'scalar_envelope'


def decode(raw, rank=0):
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
            elif family.startswith('AIV_'):
                allowed = (2,)
            else:
                allowed = (0, 1, 2)
            if lane_idx not in allowed:
                raise ValueError(f'rank {rank} lane {lane}: unexpected event {family}')
            events.append((rank, core, LANES[lane_idx], family, index, start, end))

        for slot, family in enumerate(FIXED_NAMES):
            record(family, -1, slot, optional=slot != 0)
        for event_type, family in enumerate(DYNAMIC_NAMES):
            count = int(raw[count_base + event_type])
            if not 0 <= count <= MAX_DYNAMIC_ITER:
                raise ValueError(f'rank {rank} lane {lane}: {family} count {count} exceeds capacity '
                                 f'{MAX_DYNAMIC_ITER} or is invalid; refusing a truncated trace')
            offset = len(FIXED_NAMES) + event_type * MAX_DYNAMIC_ITER
            for index in range(count):
                record(family, index, offset + index)
    return events


def export_trace(raw, directory, rank=0):
    """Write a lossless cycle CSV and compact Chrome/Perfetto JSON for one rank."""
    events = decode(raw, rank)
    origin = min(event[-2] for event in events)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    stem = f'rank{rank:04d}_timer'
    with (directory / f'{stem}.csv').open('w', encoding='utf-8', newline='') as out:
        writer = csv.writer(out)
        writer.writerow(('rank', 'core', 'lane', 'family', 'local_index', 'start_cycle', 'end_cycle', 'category'))
        for event in events:
            writer.writerow((*event, category(event[3])))

    with (directory / f'{stem}.json').open('w', encoding='utf-8') as out:
        # Stream JSON records: don't keep a second full list of Python event objects.
        out.write('{"traceEvents":[')
        for lane in range(N_CORE_COUNT):
            core, lane_idx = divmod(lane, len(LANES))
            json.dump(dict(ph='M', name='thread_name', pid=rank, tid=lane,
                           args={'name': f'{LANES[lane_idx]} {core:02d}'}), out, separators=(',', ':'))
            out.write(',')
        tracks = sorted({(core * len(LANES) + LANES.index(lane), *COMBINE_TRACKS[family])
                         for _, core, lane, family, *_ in events if family in COMBINE_TRACKS})
        for lane, slot, label in tracks:
            core, lane_index = divmod(lane, len(LANES))
            json.dump(dict(ph='M', name='thread_name', pid=rank, tid=lane + slot * N_CORE_COUNT,
                           args={'name': f'{LANES[lane_index]} {core:02d} · {label}'}), out, separators=(',', ':'))
            out.write(',')
        for i, (_, core, lane, family, index, start, end) in enumerate(events):
            if i:
                out.write(',')
            name = family if index < 0 else f'{family}_{index}'
            track = COMBINE_TRACKS.get(family, (0, ''))[0]
            json.dump(dict(ph='X', name=name, cat=category(family), pid=rank,
                           tid=core * len(LANES) + LANES.index(lane) + track * N_CORE_COUNT,
                           args=dict(event_family=family, lane_iteration=index) if track else {},
                           ts=(start - origin) / CYCLES_PER_US,
                           dur=(end - start) / CYCLES_PER_US), out, separators=(',', ':'))
        out.write('],"metadata":')
        json.dump(dict(timer_protocol=TIMER_PROTOCOL_VERSION, cycles_per_us=CYCLES_PER_US,
                       origin_cycle=origin, clock='rank-relative; not synchronized across ranks',
                       issue='Scalar command issue, not hardware completion',
                       vector_completion='Diagnostic PIPE_V -> PIPE_S wait after draining dependencies; serializes overlap',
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
