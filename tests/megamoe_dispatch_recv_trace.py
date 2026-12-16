"""Export Dispatch receive phases to Perfetto and per-block summaries without an NPU."""
import argparse
import json
from pathlib import Path

MAGIC = 0x44474D4D54524333
# Keep IDs in sync with ep64_dispatch/phase_trace.hpp; existing IDs are unchanged.
NAMES = {7: 'Gmm1InputWait', 42: 'DispatchWriteInboxWait',
         48: 'FirstGmm1XIssue', 49: 'FirstGmm1XWait', 50: 'FirstGmm1Mmad',
         62: 'DispatchRecvBlock', 63: 'DispatchRecvCopyIssue',
         64: 'DispatchRecvPayloadDrain', 65: 'DispatchRecvPublishIssue'}
TRACKS = {62: 0, 42: 1, 63: 2, 64: 3, 65: 4, 7: 5, 48: 5, 49: 6, 50: 7}
LABELS = ('AIV1_RecvBlock', 'AIV1_InboxWait', 'AIV1_CopyIssue', 'AIV1_PayloadDrain',
          'AIV1_PublishIssue', 'AIC_Input', 'AIC_XWait', 'AIC_FirstMmad')
SEMANTICS = {
    'block': 'First valid block visit through local progress submission; includes scheduler turns and trace overhead.',
    'inbox_wait': 'First failed epoch check to successful observation; may overlap useful scheduler work.',
    'copy_issue': 'UB credit waits, X/SF DMA submission and route stores; not isolated DMA duration.',
    'payload_drain': 'Existing DDR barrier and MTE3 synchronization before progress submission.',
    'publish_issue': 'Progress atomic submission; not completion/visibility of the atomic.',
    'other': 'Unattributed block time, including metadata, indexing, scheduling and instrumentation.',
    'cross_lane': 'Raw rank-local system cycles; publish submission order is not counter visibility order.',
}


def union_cycles(intervals, begin, end):
    """Clip and merge spans so nested/overlapping measurements are never added twice."""
    merged_end, total = begin, 0
    for left, right in sorted(intervals):
        left, right = max(begin, left), min(end, right)
        if right > max(left, merged_end):
            total += right - max(left, merged_end)
            merged_end = right
    return total


def export_recv_trace(array, path, rank=0, clock_alignment=None):
    import numpy as np
    array = np.asarray(array)
    if array.ndim != 3 or array.shape[0] != 96 or array.shape[2] != 8 or array.shape[1] < 2:
        raise ValueError('expected 96-lane phase trace [96, capacity+2, 8]')
    records = []
    for lane, data in enumerate(array):
        count, dropped, start, stop, _, magic = map(int, data[0, :6])
        if magic != MAGIC or not 0 <= count <= len(data) - 2 or not 0 < start <= stop:
            raise ValueError(f'lane {lane}: invalid phase trace header')
        if dropped:
            raise ValueError(f'lane {lane}: dropped records; refusing partial timing attribution')
        for row in data[1:count + 1]:
            begin, end, event, block, d0, d1, flags = map(int, row[:7])
            if not start <= begin <= end <= stop:
                raise ValueError(f'lane {lane}: event outside lane clock range')
            if event in NAMES:
                expected_lane = 2 if event in (42, 62, 63, 64, 65) else 0
                if lane % 3 != expected_lane:
                    raise ValueError(f'lane {lane}: unexpected {NAMES[event]}')
                records.append((lane // 3, begin, end, event, block, d0, d1, flags))
    if not any(row[3] == 62 for row in records):
        raise ValueError('no DispatchRecvBlock records; rebuild the instrumented kernel and enable phase trace')

    by_block_core, waits = {}, {}
    for row in records:
        if row[3] in (42, 63, 64, 65):
            by_block_core.setdefault((row[0], row[4]), []).append(row)
        elif row[3] == 7:
            waits.setdefault(row[5], []).append(dict(core=row[0], task=row[4], duration_us=(row[2]-row[1])/1000))
    blocks, envelopes = {}, {}
    for core, begin, end, event, block, expert, rows, valid_m in records:
        if event != 62:
            continue
        key = (core, block)
        if key in envelopes or not 0 < valid_m <= 256 or rows != len(range(core, valid_m, 32)):
            raise ValueError(f'core {core} block {block}: invalid/duplicate receive envelope or row count')
        envelopes[key] = (begin, end)
        entry = blocks.setdefault(block, dict(block=block, expert=expert, valid_m=valid_m, cores=[]))
        if (entry['expert'], entry['valid_m']) != (expert, valid_m):
            raise ValueError(f'block {block}: inconsistent expert/valid_m across cores')
        stages = {stage: [(r[1], r[2]) for r in by_block_core.get(key, ()) if r[3] == event_id]
                  for stage, event_id in (('inbox_wait', 42), ('copy_issue', 63),
                                          ('payload_drain', 64), ('publish_issue', 65))}
        local = dict(core=core, rows=rows, begin_cycle=begin, end_cycle=end, block_us=(end-begin)/1000)
        for stage, spans in stages.items():
            local[f'{stage}_us'] = union_cycles(spans, begin, end) / 1000
        covered = union_cycles([span for spans in stages.values() for span in spans], begin, end)
        local['other_us'] = (end - begin - covered) / 1000
        publications = stages['publish_issue']
        local['publish_issue_end_cycle'] = max((right for _, right in publications), default=None)
        entry['cores'].append(local)
    for entry in blocks.values():
        entry['cores'].sort(key=lambda row: row['core'])
        entry['all_32_cores_recorded'] = len(entry['cores']) == 32
        ends = [(row['publish_issue_end_cycle'], row['core']) for row in entry['cores']
                if row['publish_issue_end_cycle'] is not None]
        entry['latest_publish_submission_core'] = max(ends)[1] if ends else None
        entry['publish_submission_spread_us'] = (max(ends)[0] - min(ends)[0]) / 1000 if ends else None
        entry['gmm1_input_waits'] = waits.get(entry['block'], [])

    origin = clock_alignment['reference_cycle'] if clock_alignment else int(array[:, 0, 2].min())
    offset = clock_alignment['offset_cycles'] if clock_alignment else 0
    events = [dict(ph='M', name='thread_name', pid=rank, tid=core*len(LABELS)+track,
                   args=dict(name=f'group_{core:02d}_{label}'))
              for core in range(32) for track, label in enumerate(LABELS)]
    for core, begin, end, event, block, d0, d1, flags in records:
        args = dict(block=block)
        if event == 62:
            args.update(expert=d0, rows=d1, valid_m=flags)
        elif event == 63:
            args.update(source_rank=d0, source_slot=d1, m_row=flags)
        elif event == 42:
            args.update(source_rank=d0, packet=d1)
        elif event == 7:
            args.update(task=block, block=d0)
        elif event in (48, 49, 50):
            args = dict(task=block, detail0=d0, detail1=d1, flags=flags)
        events.append(dict(ph='X', name=NAMES[event], cat='receive_envelope' if event in (42, 62)
                           else 'receive_phase', pid=rank, tid=core*len(LABELS)+TRACKS[event],
                           ts=(begin+offset-origin)/1000, dur=(end-begin)/1000, args=args))
    path = Path(path)
    perfetto = path.with_suffix('.recv.perfetto.json')
    summary = path.with_suffix('.recv.summary.json')
    result = dict(rank=rank, cycles_per_us=1000, semantics=SEMANTICS,
                  complete=all(b['all_32_cores_recorded'] for b in blocks.values()),
                  clock_alignment=clock_alignment, blocks=[blocks[b] for b in sorted(blocks)])
    with perfetto.open('x') as output:
        json.dump(dict(traceEvents=events, metadata=dict(semantics=SEMANTICS)), output)
    with summary.open('x') as output:
        json.dump(result, output, indent=2)
    return dict(perfetto=perfetto.name, summary=summary.name, blocks=len(blocks), complete=result['complete'])


def main():
    import numpy as np
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path, help='rank*_dispatch_phase.npy')
    parser.add_argument('--rank', type=int, required=True)
    args = parser.parse_args()
    sidecar = args.trace.with_suffix('.json')
    metadata = json.loads(sidecar.read_text()) if sidecar.exists() else {}
    print(json.dumps(export_recv_trace(np.load(args.trace, allow_pickle=False), args.trace,
                                      args.rank, metadata.get('clock_alignment')), indent=2))


if __name__ == '__main__':
    main()
