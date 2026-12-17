"""Export the supplied standalone benchmark's native core0 counters as trace JSON."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics


STAGES = ('init', 'check', 'move', 'publish')
CYCLES_PER_US = 1000


def describe(values):
    values = list(values)
    assert values and all(math.isfinite(x) and x >= 0 for x in values)
    ordered = sorted(values)
    def percentile(q):
        at = (len(ordered) - 1) * q
        lower = int(at)
        return ordered[lower] + (ordered[min(lower + 1, len(ordered) - 1)] - ordered[lower]) * (at - lower)
    mean = statistics.mean(values)
    deviation = statistics.stdev(values) if len(values) > 1 else 0.
    return dict(count=len(values), mean=mean, median=statistics.median(values), min=min(values), max=max(values),
        p95=percentile(.95), p99=percentile(.99), standard_deviation=deviation,
        standard_deviation_ddof=1, coefficient_of_variation=deviation / mean if mean else None)


def export(csv_path, output, variant, device, host, repetitions, provenance=None):
    with csv_path.open(newline='') as stream:
        rows = [{key: int(value) for key, value in row.items()} for row in csv.DictReader(stream)]
    assert len(rows) == repetitions and repetitions > 0
    events = []
    for index, row in enumerate(rows):
        assert row['sample'] == index and row['rows'] == 8 and row['ready'] == 1 and row['progress'] == 256
        assert row['total_cycles'] > 0 and all(row[name + '_cycles'] >= 0 for name in STAGES)
        assert sum(row[name + '_cycles'] for name in STAGES) == row['total_cycles']
        # Each sample is an independent relative clock. Do not fabricate gaps between host submissions.
        events.append(dict(ph='M', name='process_name', pid=index, args={'name': f'sample_{index}'}))
        elapsed = 0
        for name in STAGES:
            events.append(dict(ph='X', name=name, pid=index, tid=0,
                ts=elapsed / CYCLES_PER_US, dur=row[name + '_cycles'] / CYCLES_PER_US,
                args=dict(core=0, sample=index, cycles=row[name + '_cycles'])))
            elapsed += row[name + '_cycles']
        events.append(dict(ph='i', s='t', name='complete_recv_block', pid=index, tid=0, ts=0,
            args=dict(duration_us=row['total_cycles'] / CYCLES_PER_US, core=0, rows=8)))
    metadata = dict(variant=variant, host=host, device=device, samples=repetitions,
        measured_core=0, launched_cores=32, rows_per_core=8, block_rows=256,
        token_bytes=5120, sf_bytes=80, fixture_layout='supplied AoS 5200B; production SF is 160B',
        timer='native system cycle counter', cycles_per_us=CYCLES_PER_US,
        clock_scope='each sample starts at zero; no alignment between launches',
        inbox_prearrived=True, communication_wait_included=False, initialization='simplified supplied fixture',
        measurement='device recv-block body; host waits and full kernel duration are not measured',
        synchronization='standalone harness synchronizes between calls, outside the measured device interval',
        correctness='initial byte pattern and fresh post-run nonperiodic pattern; ready/rows/progress checked every sample',
        source_csv_sha256=hashlib.sha256(csv_path.read_bytes()).hexdigest(), provenance=provenance or {})
    result = dict(status='PASS', metadata=metadata,
        stages_us={name: describe(row[name + '_cycles'] / CYCLES_PER_US for row in rows)
            for name in (*STAGES, 'total')}, kernel_details=[],
        scope='Single-card prearrived fixture; not EP64 communication or complete MegaMoE latency')
    output.mkdir(parents=True, exist_ok=True)
    (output / 'trace.json').write_text(json.dumps(dict(traceEvents=events, metadata=metadata)) + '\n')
    (output / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('csv', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--variant', choices=('baseline', 'optimized'), required=True)
    parser.add_argument('--device', type=int, required=True)
    parser.add_argument('--host', required=True)
    parser.add_argument('--repetitions', type=int, required=True)
    parser.add_argument('--provenance', type=Path)
    args = parser.parse_args()
    provenance = json.loads(args.provenance.read_text()) if args.provenance else None
    result = export(args.csv, args.output, args.variant, args.device, args.host, args.repetitions, provenance)
    print(json.dumps(dict(status=result['status'], total_us=result['stages_us']['total'])))
