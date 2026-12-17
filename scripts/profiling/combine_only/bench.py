"""Measure Combine latency and capture its native phase trace."""
import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import sys

import torch
import torch.distributed as dist


def worker(local_rank, args):
    sys.path[:0] = [str(args.snapshot), str(args.snapshot / 'tests')]
    import deep_gemm
    from megamoe_tilexr_trace import export_trace
    from megamoe_tilexr_dispatch import DispatchDomain
    from test_mega_moe import balanced_route_ids, make_npu_fp4, make_npu_fp8

    assert Path(deep_gemm._C.__file__).resolve().parent == args.snapshot / 'deep_gemm'
    rank = int(os.environ['RANK']) * 8 + local_rank
    world, tokens, hidden, intermediate, experts, topk, shared = 16, 32, 5120, 2304, 384, 6, 1
    local_experts = experts // world
    torch.set_num_threads(1)
    torch.npu.set_device(local_rank)
    os.environ['TILEXR_COMM_ID'] = f'{args.master}:{args.port}'
    dist.init_process_group('gloo', init_method=f'tcp://{args.master}:{args.port}',
                            rank=rank, world_size=world, timeout=timedelta(seconds=180))
    try:
        # The existing launch ABI validates weight geometry even when GMM is compiled out.
        weights = deep_gemm.transform_weights_for_mega_moe(
            make_npu_fp4((local_experts, 2 * intermediate, hidden), 20000 + rank),
            make_npu_fp4((local_experts, hidden, intermediate), 21000 + rank))
        shared_weights = deep_gemm.transform_weights_for_mega_moe(
            make_npu_fp8((2 * intermediate, hidden), 24000),
            make_npu_fp8((hidden, intermediate), 25000))
        routes = [balanced_route_ids(tokens, topk, experts, world, source) for source in range(world)]
        buckets = [[] for _ in range(local_experts)]
        for source, table in enumerate(routes):
            for token, row in enumerate(table):
                for slot, expert in enumerate(row):
                    if expert // local_experts == rank:
                        buckets[expert % local_experts].append((source, token, slot))
        rows_per_expert = world * tokens * topk // experts
        assert rows_per_expert <= 256 and all(len(rows) == rows_per_expert for rows in buckets)
        with DispatchDomain(dist.group.WORLD, args.work / 'install', args.work / 'TileXR/include',
                            (experts, tokens, topk, hidden, intermediate, shared),
                            args.domain, args.urma, clock_align=True, **({"combine_sentinel": True} if args.sentinel else {})) as domain:
            state = deep_gemm._C._tilexr_stage_views(domain.handle, experts, tokens, topk,
                                                    hidden, intermediate, shared)
            inputs = domain.slice_inputs(domain.handle)
            buffer = domain.buffer
            assert state['ring_blocks'] >= local_experts
            # The registered layout places token_dst_metadata immediately after shared_l2_acts.sf,
            # rounded up to kNumBufferAlignmentBytes=512. The first uint64 is dispatch_epoch.
            metadata_offset = (inputs[7].data_ptr() - buffer.data_ptr() + inputs[7].nbytes + 511) // 512 * 512
            dst_metadata = buffer[metadata_offset:metadata_offset + tokens * topk * 4].view(torch.int32)
            combine_offset = state['combine_input'].data_ptr() - buffer.data_ptr()
            token_major = bool(state.get('combine_token_major', False))
            route_stride = int(state.get('combine_route_stride', 1))
            routed_rows = int(state.get('combine_routed_rows', topk * tokens))
            bank_elems = int(state.get('combine_bank_elems', (routed_rows + (tokens if shared else 0)) * hidden))
            bank_bytes = bank_elems * 2
            num_banks = 2 if args.sentinel else 1
            banks = buffer[combine_offset:combine_offset + num_banks * bank_bytes].view(torch.bfloat16).reshape(num_banks, bank_elems // hidden, hidden)
            # Routed 的有效行跳过空洞，再恢复为逻辑 [bank, slot, token, hidden] 视图。
            routed_banks = banks[:, :routed_rows:route_stride]
            if token_major:
                routed_banks = routed_banks.view(num_banks, tokens, topk, hidden).transpose(1, 2)
            else:
                routed_banks = routed_banks.view(num_banks, topk, tokens, hidden)
            if args.sentinel:
                assert (banks.view(torch.int16) == 0x7fc0).all().item()
            local_routes = torch.tensor(routes[rank], dtype=torch.int64)
            dst_metadata.copy_(((local_routes // local_experts) << 24 | (local_routes % local_experts)).reshape(-1).to(torch.int32))
            inputs[2].copy_(local_routes)
            inputs[3].fill_(1)
            indices = torch.arange(hidden, dtype=torch.int32)
            records = []
            phase = torch.zeros(deep_gemm._C.get_dispatch_phase_trace_shape(1024),
                                dtype=torch.int64, device='npu')
            for iteration in range(args.warmups + args.rounds):
                bank = iteration % num_banks
                shared_values = ((rank * 2 + torch.arange(tokens)[:, None] + indices + iteration * 3) % 17 - 8).to(torch.bfloat16)
                expected_cross_host = 0
                for expert, rows in enumerate(buckets):
                    src = torch.tensor(rows, dtype=torch.int32)
                    source, token, slot = src.unbind(1)
                    values = ((source[:, None] * 3 + token[:, None] * 5 + slot[:, None] * 7
                               + rank * 13 + iteration * 11 + indices) % 31 - 15).to(torch.bfloat16)
                    start = expert * 256
                    state['routed_output'][start:start + len(rows)].copy_(values)
                    combine_rows = (token * topk + slot) * route_stride if token_major else slot * tokens + token
                    state['source_metadata'][start:start + len(rows)].copy_((source << 24) | combine_rows)
                    state['prefixes'][expert, :world].copy_(torch.bincount(source.to(torch.int64), minlength=world).cumsum(0).to(torch.int32))
                    expected_cross_host += int(((source // 8) != (rank // 8)).sum())
                # Set producer-complete controls and already-computed shared output for the active bank.
                state['count'].fill_(local_experts * (1 << 24) + local_experts)
                state['progress'][0, 1:1+local_experts, :, 0].fill_(8)
                state['progress'][2, 0, 0, 0] = hidden // 256
                if not args.sentinel:
                    routed_banks[bank].fill_(float("nan"))
                banks[bank, routed_rows:routed_rows + tokens].copy_(shared_values)
                buffer[:8].view(torch.int64).fill_(iteration + 1)
                output = torch.full((tokens, hidden), float('nan'), dtype=torch.bfloat16, device='npu')
                stats = torch.zeros(local_experts, dtype=torch.int32, device='npu')
                torch.npu.synchronize()
                dist.barrier()
                measured = iteration >= args.warmups
                start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
                if iteration == 0:
                    print(f'COMBINE_ONLY_LAUNCH rank={rank} sentinel={args.sentinel} urma={args.urma}', flush=True)
                capture_trace = iteration == 0 or iteration == args.warmups + args.rounds - 1
                with domain.clock.launch('combine') as (alignment, before):
                    def ready():
                        before()
                        start.record()
                    deep_gemm._C.fp8_fp4_mega_moe(output, *weights, *shared_weights, stats, domain.handle,
                        domain.handle.buffer_ptrs, rank, tokens, experts, topk, hidden, intermediate, shared,
                        (1, 1, 32), 'swiglu', 10.0, True, None, None, True, None, args.urma,
                        0, ready, False, phase if capture_trace else None, 'combine')
                    end.record()
                    torch.npu.synchronize()
                duration = float(start.elapsed_time(end)) * 1000
                record = dict(rank=rank, round=iteration, bank=bank, tokens=tokens,
                              combine_token_major=token_major, combine_route_stride=route_stride,
                              combine_bank_elems=bank_elems,
                              measured=measured, duration_us=duration,
                              stats_sum=int(stats.sum().item()),
                              epoch=int(buffer[128:136].view(torch.int64).item()), alignment=alignment)
                if args.urma:
                    record['urma_rows'] = int(domain.handle.combine_urma_rows.sum().item())
                    record['expected_urma_rows'] = expected_cross_host
                if iteration == args.warmups + args.rounds - 1:
                    trace_path = args.output / f'rank{rank:02d}-phase.npy'
                    phase_info = export_trace(phase, trace_path, 'combine', clock_alignment=alignment)
                    if not phase_info['complete'] or not phase_info['records']:
                        raise RuntimeError(f'Incomplete phase trace: {phase_info}')
                records.append(record)
                if iteration == 0 or iteration == args.warmups + args.rounds - 1:
                    print(json.dumps(record), flush=True)
            (args.output / f'rank{rank:02d}.json').write_text(json.dumps(records) + '\n')
            state = inputs = buffer = banks = routed_banks = dst_metadata = None
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--master', default='177.31.22.1')
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--domain', type=int, required=True)
    parser.add_argument('--rounds', type=int, default=30)
    parser.add_argument('--warmups', type=int, default=10)
    parser.add_argument('--sentinel', action='store_true')
    parser.add_argument('--urma', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.multiprocessing.spawn(worker, args=(args,), nprocs=8)
