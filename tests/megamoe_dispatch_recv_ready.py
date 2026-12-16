"""Single-NPU benchmark of already-arrived inbox -> routed GM -> progress publication."""
import argparse
import ctypes as ct
import hashlib
import json
import math
from pathlib import Path

import numpy as np

MODES = ('strided', 'contiguous', 'batch4', 'batch8')
OWNER_ROWS = (1, 8, 4, 8)


def owned_rows(valid, core, owner_rows=1):
    return [m for start in range(core * owner_rows, valid, 32 * owner_rows)
            for m in range(start, min(start + owner_rows, valid))]


def make_case(counts, hidden=5120, topk=6, row_order='source'):
    """Build source/expert/packet layout and the receiver's logical row permutation on CPU."""
    if row_order not in ('legacy', 'source'):
        raise ValueError('row_order must be legacy or source')
    counts = np.asarray(counts)
    if (counts.ndim != 2 or counts.dtype.kind not in 'iu' or counts.shape[0] not in (1, 2, 4, 8, 16, 32, 64)
            or counts.shape[1] < 1 or np.any(counts < 0) or np.any(counts > 4096) or not counts.any()):
        raise ValueError('counts must be a nonempty integer [sources, experts] matrix, 0..4096 per entry')
    if not 512 <= hidden <= 16384 or hidden % 512 or not 1 <= topk <= 32:
        raise ValueError('hidden must be a multiple of 512 in 512..16384; topk must be 1..32')
    sources, experts = counts.shape
    chunks = (counts + 15) // 16
    prefixes = np.cumsum(chunks, axis=1) - chunks
    packets = int(chunks.sum(axis=1).max())
    capacity = int(counts.max())
    sf_bytes = hidden // 64 * 2
    sf_stride = (sf_bytes + 31) // 32 * 32
    sf_offset = (16 * hidden + 511) // 512 * 512
    packet_bytes = sf_offset + 16 * sf_stride
    inbox = np.full((sources * packets, packet_bytes), 0xcd, dtype=np.uint8)
    for source in range(sources):
        for expert in range(experts):
            for slot in range(int(counts[source, expert])):
                packet = source * packets + int(prefixes[source, expert]) + slot // 16
                seed = source * 17 + expert * 31 + slot * 7
                inbox[packet, (slot % 16)*hidden:(slot % 16+1)*hidden] = (
                    np.arange(hidden, dtype=np.uint32) + seed) % 256
                scales = ((np.arange(sf_bytes, dtype=np.uint32) + seed * 3) % 256).astype(np.uint8)
                offset = sf_offset + slot % 16 * sf_stride
                inbox[packet, offset:offset+sf_bytes] = scales

    block_maps, valid_rows = [], []
    for expert in range(experts):
        total = int(counts[:, expert].sum())
        if not total:
            continue
        ends = counts[:, expert].cumsum()
        uniform = bool(np.all(counts[:, expert] == counts[0, expert]))
        stride = max(1, math.ceil(total / int(np.count_nonzero(counts[:, expert]))))
        while math.gcd(stride, total) != 1:
            stride += 1
        # Match ExpertCursor: distribute 16-row fractions across M-blocks.
        num_blocks = math.ceil(total / 256)
        fracs, larger = divmod(math.ceil(total / 16), num_blocks)
        first = 0
        for block in range(num_blocks):
            valid = min((fracs + (block < larger)) * 16, total - first)
            mapping = np.zeros((256, 4), dtype=np.int64)
            for m in range(valid):
                row = first + m
                if row_order == 'source':
                    index = row
                elif uniform:
                    quota, per_source = 256 // sources, total // sources
                    turn, offset = divmod(row, 256)
                    width = min(quota, per_source - turn * quota)
                    index = offset // width * per_source + turn * quota + offset % width
                else:
                    index = row * stride % total
                source = int(np.searchsorted(ends, index, side='right'))
                slot = index - (int(ends[source-1]) if source else 0)
                weight = np.float32(.25 + source / 128)
                weight_bits = int(weight.view(np.uint32))
                metadata = (weight_bits << 32) | (slot * topk + expert % topk)
                mapping[m] = source, slot, prefixes[source, expert], metadata
            block_maps.append(mapping)
            valid_rows.append(valid)
            first += valid
    mapping = np.stack(block_maps)
    blocks = len(mapping)
    expected_x = np.full((blocks, 256, hidden), 0xa5, dtype=np.uint8)
    expected_sf = np.full((blocks, 256, sf_bytes), 0xa5, dtype=np.uint8)
    expected_weights = np.full((blocks, 256), 0xdeadbeef, dtype=np.uint32)
    expected_metadata = np.full((blocks, 256), 0xdeadbeef, dtype=np.uint32)
    for block, valid in enumerate(valid_rows):
        for m in range(valid):
            source, slot, prefix, metadata = map(int, mapping[block, m])
            packet = source * packets + prefix + slot // 16
            offset = sf_offset + slot % 16 * sf_stride
            expected_x[block, m] = inbox[packet, slot % 16 * hidden:(slot % 16+1)*hidden]
            expected_sf[block, m] = inbox[packet, offset:offset+sf_bytes]
            route = metadata & 0xffffffff
            expected_weights[block, m] = metadata >> 32
            expected_metadata[block, m] = route % topk * capacity + route // topk | source << 24
    return dict(inbox=inbox, mapping=mapping, valid_rows=np.asarray(valid_rows, dtype=np.int32),
                expected_x=expected_x, expected_sf=expected_sf, expected_weights=expected_weights,
                expected_metadata=expected_metadata, packets=packets, capacity=capacity,
                packet_bytes=packet_bytes, sf_offset=sf_offset, sf_stride=sf_stride,
                payload_bytes=sum(valid_rows)*(hidden+sf_bytes))


class Args(ct.Structure):
    _fields_ = [(name, ct.c_void_p) for name in
                ('inbox', 'map', 'rows', 'x', 'sf', 'weights', 'metadata', 'progress', 'times')] + [
                    (name, ct.c_uint32) for name in ('blocks', 'packets', 'capacity', 'topk')]


def export_timings(times, valid_rows, directory, owner_rows=1):
    if times.ndim != 3 or times.shape[:2] != (len(valid_rows), 32) or times.shape[2] not in (4, 5, 8):
        raise ValueError('expected [block, 32, 4, 5 or 8] timing records')
    phases = (('RecvCopyIssue', 'RecvDdrBarrier', 'RecvMte3Sync', 'RecvPublishIssue')
              if times.shape[2] >= 5 else ('RecvCopyIssue', 'RecvPayloadDrain', 'RecvPublishIssue'))
    clocks = times[..., :len(phases)+1]
    if np.any(clocks <= 0) or np.any(np.diff(clocks, axis=2) < 0):
        raise ValueError('invalid per-core timestamps')
    events, blocks = [], []
    origin = int(clocks.min())
    for core in range(32):
        for phase, name in enumerate(phases):
            events.append(dict(ph='M', name='thread_name', pid=0, tid=core*len(phases)+phase,
                               args=dict(name=f'group_{core:02d}_AIV1_{name}')))
    for block, valid in enumerate(valid_rows):
        cores = []
        for core, stamps in enumerate(times[block]):
            local = dict(core=core, rows=len(owned_rows(int(valid), core, owner_rows)))
            if times.shape[2] == 8:
                rows, groups, batched = map(int, stamps[5:8])
                if rows != local['rows'] or not 0 <= batched <= rows or not 0 <= groups <= rows or bool(groups) != bool(rows):
                    raise ValueError(f'core {core}: invalid work counters')
                local.update(copy_groups=groups, batched_rows=batched)
            for phase, name in enumerate(phases):
                begin, end = map(int, stamps[phase:phase+2])
                local[name+'_us'] = (end-begin)/1000
                events.append(dict(ph='X', name=name, pid=0, tid=core*len(phases)+phase, cat='post_arrival',
                    ts=(begin-origin)/1000, dur=(end-begin)/1000, args=dict(block=block, rows=local['rows'])))
            cores.append(local)
        blocks.append(dict(block=block, valid_m=int(valid), cores=cores))
    np.save(directory / 'core_cycles.npy', times, allow_pickle=False)
    (directory / 'receive.perfetto.json').write_text(json.dumps(dict(traceEvents=events)))
    return blocks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--hidden', type=int, default=5120)
    parser.add_argument('--sources', type=int, default=16)
    parser.add_argument('--experts', type=int, default=1)
    parser.add_argument('--rows-per-source', type=int, default=16)
    parser.add_argument('--counts', type=Path, help='JSON integer [source, local_expert] counts; overrides uniform counts')
    parser.add_argument('--warmups', type=int, default=10)
    parser.add_argument('--iterations', type=int, default=30)
    parser.add_argument('--trace-iterations', type=int, default=1)
    parser.add_argument('--mode', choices=MODES, default='strided')
    parser.add_argument('--row-order', choices=('legacy', 'source'), default='source',
                        help='source preserves source-rank/slot order inside each expert, as the fused path now does')
    parser.add_argument('--graph-repeats', type=int, default=0,
                        help='Additionally time a captured sequence of N kernels and report per-kernel duration')
    args = parser.parse_args()
    if args.warmups < 0 or args.iterations < 1 or args.trace_iterations < 1 or not 0 <= args.graph_repeats <= 1000:
        parser.error('warmups must be nonnegative; iterations and trace-iterations must be positive')
    counts = (json.loads(args.counts.read_text()) if args.counts else
              np.full((args.sources, args.experts), args.rows_per_source, dtype=np.int64))
    case = make_case(counts, args.hidden, row_order=args.row_order)
    args.output.mkdir(parents=True, exist_ok=False)
    import torch
    import torch_npu  # noqa: F401
    from megamoe_tilexr_measure import sample_launch, distribution
    torch.npu.set_device(args.device)
    library = ct.CDLL(str((args.build_dir / 'host.so').resolve()))
    library.dispatch_recv_hidden.restype = ct.c_uint32
    if library.dispatch_recv_hidden() != args.hidden:
        raise ValueError('hidden differs from compiled kernel; rebuild the artifact')
    library.dispatch_recv_timing_columns.restype = ct.c_uint32
    if library.dispatch_recv_timing_columns() != 8:
        raise ValueError('timing layout differs from compiled kernel; rebuild the artifact')
    library.dispatch_recv_open.argtypes = (ct.c_char_p, ct.POINTER(ct.c_void_p))
    library.dispatch_recv_launch.argtypes = (ct.c_void_p, ct.c_uint64, ct.POINTER(Args), ct.c_int, ct.c_int)
    library.dispatch_recv_close.argtypes = (ct.c_void_p,)
    context = ct.c_void_p()
    graph = None
    def check(status):
        if status: raise RuntimeError(f'Dispatch receive ACL status {status}')
    check(library.dispatch_recv_open(str((args.build_dir / 'kernel.o').resolve()).encode(), ct.byref(context)))
    try:
        device = f'npu:{args.device}'
        inbox = torch.from_numpy(case['inbox']).to(device)
        mapping = torch.from_numpy(case['mapping']).to(device)
        rows = torch.from_numpy(case['valid_rows']).to(device)
        x = torch.empty(case['expected_x'].shape, dtype=torch.uint8, device=device)
        sf = torch.empty((len(rows), 256, args.hidden//64), dtype=torch.int16, device=device)
        weights = torch.empty((len(rows), 256), dtype=torch.int32, device=device)
        metadata = torch.empty_like(weights)
        progress = torch.empty(len(rows)*4+8, dtype=torch.int32, device=device)
        times = torch.zeros((len(rows), 32, 8), dtype=torch.int64, device=device)
        mode = MODES.index(args.mode)
        launch_args = Args(*(tensor.data_ptr() for tensor in
            (inbox, mapping, rows, x, sf, weights, metadata, progress, times)),
            len(rows), case['packets'], case['capacity'], 6)
        torch.npu.synchronize()
        def prepare():
            progress.zero_()
            x.fill_(0xa5)
            sf.view(torch.uint8).fill_(0xa5)
            weights.fill_(-559038737)  # 0xdeadbeef, int32
            metadata.fill_(-559038737)
        def launch(_context=None, traced=0):
            check(library.dispatch_recv_launch(context, torch.npu.current_stream().npu_stream,
                                               ct.byref(launch_args), traced, mode))
        def validate(_context=None, _result=None, publishers=8):
            for tensor, key, dtype in ((x, 'expected_x', np.uint8), (sf, 'expected_sf', np.uint8),
                                       (weights, 'expected_weights', np.uint32),
                                       (metadata, 'expected_metadata', np.uint32)):
                actual = tensor.cpu().numpy().view(dtype).reshape(case[key].shape)
                if not np.array_equal(actual, case[key]):
                    raise AssertionError(f'post-arrival {key} mismatch, including padding')
            counters = progress.cpu().numpy()
            if not np.all(counters[:len(rows)*4] == publishers) or counters[len(rows)*4:].any():
                raise AssertionError(f'expected {publishers} contributions per shard and untouched progress guards')
        measured = sample_launch(launch, prepare=prepare, after_launch=validate,
                                 warmups=args.warmups, iterations=args.iterations)
        graph_measurement = None
        graph_distribution = None
        if args.graph_repeats:
            prepare()
            torch.npu.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                for _ in range(args.graph_repeats):
                    launch()
            graph_measurement = sample_launch(lambda _: graph.replay(), prepare=prepare,
                after_launch=lambda context, result: validate(context, result, 8 * args.graph_repeats),
                warmups=args.warmups, iterations=args.iterations)
            graph_distribution = distribution([s['duration_us'] / args.graph_repeats
                                               for s in graph_measurement['samples']])
        traces = []
        for index in range(args.trace_iterations):
            prepare()
            launch(traced=1)
            torch.npu.synchronize()
            validate()
            destination = args.output if args.trace_iterations == 1 else args.output / f'trace{index+1:04d}'
            destination.mkdir(exist_ok=True)
            blocks = export_timings(times.cpu().numpy(), case['valid_rows'], destination, OWNER_ROWS[mode])
            traces.append(dict(iteration=index+1, directory=destination.name, blocks=blocks))
        result = dict(benchmark='single_npu_post_arrival', mode=args.mode, owner_rows=OWNER_ROWS[mode], row_order=args.row_order,
                      device=args.device, hidden=args.hidden,
                      artifacts={name: hashlib.sha256((args.build_dir / name).read_bytes()).hexdigest()
                                 for name in ('kernel.o', 'host.so')},
                      torch_version=torch.__version__, torch_npu_version=torch_npu.__version__,
                      counts=np.asarray(counts).tolist(), packet_bytes=case['packet_bytes'],
                      valid_rows=case['valid_rows'].tolist(), payload_bytes=case['payload_bytes'],
                      correctness='PASS', measurement=measured,
                      distribution_us=distribution([s['duration_us'] for s in measured['samples']]),
                      graph_repeats=args.graph_repeats, graph_measurement=graph_measurement,
                      graph_distribution_us_per_kernel=graph_distribution,
                      trace_blocks=traces[0]['blocks'], trace_samples=traces, semantics=dict(
                          input='Prefilled local GM inbox; same allocation reused; cache state is not forced cold.',
                          excluded='URMA, arrival polling, count/prefix and row-map construction, scheduler, AIC/GMM.',
                          included='Address resolution, X/SF staging, route stores, sharded progress atomics and final MTE3 drain.',
                          timing='Stream event measures untraced kernel; five cycle stamps plus rows/groups/batched_rows counters from separate trace launches.',
                          drain='DdrBarrier and Mte3Sync are consecutive parts of the previous PayloadDrain span.',
                          publication='Per-core trace ends at atomic submission; stream event includes final retirement.',
                          comparison='Microbenchmark of matching copy primitives, not a replacement for fused-kernel validation.'))
        (args.output / 'result.json').write_text(json.dumps(result, indent=2))
        print(json.dumps(result['distribution_us'], indent=2))
    finally:
        torch.npu.synchronize()
        graph = None  # Release captured function references before unloading the binary.
        check(library.dispatch_recv_close(context))


if __name__ == '__main__':
    main()
