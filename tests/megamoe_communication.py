# Copyright (c) 2026, DeepGEMM Ascend contributors.
"""功能：构造可校验的 token 数据，单独运行 DeepEP Dispatch/Combine 并记录 step event。
调用关系：由 test_mega_moe 的通信模式调用，使用 EPBuffer 和 StepRunner；准备与结果检查
位于被测 step 之外。
资源与生命周期：每个 case 创建 EPBuffer 和 HCCL 参考 group；destroy 先同步设备，再调用
buffer 销毁，并在 finally 中调用参考 group 的销毁。
"""

from collections import Counter
import json

from megamoe_steps import StepRunner


class CommunicationCase:
    def __init__(self, group, hidden, experts, topk, tokens, shared, routing, make_topk):
        import torch
        import torch.distributed as dist
        import deep_ep
        import deep_gemm

        self.group, self.hidden, self.experts = group, hidden, experts
        self.tokens, self.topk = tokens, topk
        self.reference_group = dist.new_group(backend='hccl')
        self.ep_buffer = None
        try:
            self.ep_buffer = deep_ep.EPBuffer(
                self.reference_group, num_max_tokens_per_rank=max(tokens, 1), hidden=hidden,
                num_topk=topk, use_fp8_dispatch=True, allow_multiple_reduction=True, explicitly_destroy=True)
            self.alignment = deep_gemm.get_theoretical_mk_alignment_for_contiguous_layout()
            # 以八进制编码源 rank/token；FP8 数字与最多 topk 次 BF16 求和均可精确验证。
            ids = torch.arange(tokens, dtype=torch.int64, device='cpu') + group.rank() * max(tokens, 1)
            digits = (ids[:, None] // (8 ** torch.arange(8, device='cpu'))) % 8
            values = digits.repeat(1, (hidden + 7) // 8)[:, :hidden].to(torch.bfloat16).to('npu')
            sf = torch.full((tokens, hidden // 32), 127, dtype=torch.uint8, device='npu').view(torch.int16)
            self.x = values.to(torch.float8_e4m3fn), sf
            self.indices, self.weights = make_topk(tokens, topk, experts, 23000 + group.rank(),
                routing=routing, num_ranks=group.size(), rank_idx=group.rank())
            valid = ((self.indices >= 0) & (self.indices < experts)).sum(dim=1)
            self.expected = values * valid[:, None]
            self.bias = torch.zeros_like(values) if shared else None
            routes = torch.empty((group.size() * tokens, topk), dtype=torch.int64, device='npu')
            dist.all_gather_into_tensor(routes, self.indices.contiguous(), group=group)
            self.routes = routes.cpu()
            self.latest = self.dispatch()
            self.check_dispatch()
            self.prepare_combine()
        except BaseException:
            self.destroy()
            raise

    def dispatch(self):
        return self.ep_buffer.dispatch(self.x, topk_idx=self.indices, topk_weights=self.weights,
            num_experts=self.experts, expert_alignment=self.alignment, do_cpu_sync=True,
            do_expand=True, do_zero_padding=True, use_tma_aligned_col_major_sf=True)

    def prepare_combine(self):
        import torch
        self.combine_input = self.latest[0][0].to(torch.bfloat16)

    def combine(self):
        return self.ep_buffer.combine(self.combine_input, handle=self.latest[3], bias=self.bias)[0]

    def run(self, mode, steps):
        if mode in ('dispatch', 'dispatch-combine'):
            self.latest = steps.run('dispatch', self.dispatch)
        if mode == 'dispatch-combine':
            # 新 dispatch 的 expanded slot 顺序可以变化，不能给新 handle 配旧 payload。
            self.prepare_combine()
        if mode in ('combine', 'dispatch-combine'):
            return steps.run('combine', self.combine)

    def check_dispatch(self):
        import torch
        data, handle = self.latest[0][0], self.latest[3]
        ends = handle.psum_num_recv_tokens_per_expert.cpu().tolist()
        counts = handle.num_unaligned_recv_tokens_per_expert.cpu().tolist()
        local_experts = self.experts // self.group.size()
        for expert, (end, count) in enumerate(zip(ends, counts)):
            target = self.group.rank() * local_experts + expert
            expected = torch.where(self.routes == target)[0].tolist()
            if count != len(expected):
                raise AssertionError(f'expert {target} 接收数不一致：{count} != {len(expected)}')
            rows = data[end - count:end].to(torch.bfloat16)
            digits = rows[:, :8].cpu().to(torch.int64)
            actual = (digits * (8 ** torch.arange(8, device='cpu'))).sum(dim=1).tolist()
            if Counter(actual) != Counter(expected):
                raise AssertionError(f'expert {target} 接收的源 token 不一致')
            repeated = rows[:, :8].repeat(1, (self.hidden + 7) // 8)[:, :self.hidden]
            torch.testing.assert_close(rows, repeated, rtol=0, atol=0)

    def destroy(self):
        import torch
        import torch.distributed as dist
        try:
            if self.ep_buffer is not None:
                torch.npu.synchronize()
                self.ep_buffer.destroy()
                self.ep_buffer = None
        finally:
            dist.destroy_process_group(self.reference_group)


def test_steps(rank, world, group, args, case_type, make_topk):
    import torch
    import torch.distributed as dist
    import deep_ep
    from deep_gemm.mega.clock_align import ClockAlign

    clock = None
    steps = StepRunner(clock, args.align_mode, lambda: torch.npu.Event(enable_timing=True))
    try:
        if not hasattr(deep_ep, 'EPBuffer'):
            raise RuntimeError('分步模式需要提供 EPBuffer 的 DeepEP-Ascend；当前 deep_ep 版本不兼容')
        dist.all_reduce(torch.ones(1, dtype=torch.int32, device='npu'), group=group)
        torch.npu.synchronize()
        clock = ClockAlign(group, args.clock_align_lead_us) if args.clock_align else None
        for case_index, config in enumerate(args.configs, 1):
            (hidden, intermediate), experts, topk, tokens, shared, capacity, clamp = config
            case = None
            try:
                if args.op_mode == 'baseline':
                    case = case_type(group, hidden, intermediate, experts, topk, max(tokens, 1), shared,
                        activation_clamp=clamp, with_baseline=True, routing=args.routing)
                    case.create_inputs(tokens)
                    forward = lambda: case.run_baseline(step_runner=steps)
                else:
                    case = CommunicationCase(group, hidden, experts, topk, tokens, shared, args.routing, make_topk)
                    forward = lambda: case.run(args.op_mode, steps)
                # 首轮编译、buffer 准备和数据校验不参与对齐或正式采样。
                steps.clock = None
                steps.begin()
                output = forward()
                torch.npu.synchronize()
                if args.op_mode != 'baseline':
                    if args.op_mode != 'combine':
                        case.check_dispatch()
                    if output is not None:
                        torch.testing.assert_close(output, case.expected, rtol=0, atol=0)
                dist.barrier(group)
                steps.clock = clock
                samples = []
                for iteration in range(40):
                    steps.begin()
                    output = forward()
                    torch.npu.synchronize()
                    rows = steps.finish()
                    if iteration >= 10:
                        samples.append(dict(iteration=iteration - 9, steps=rows,
                                            selected_step_sum_us=sum(row['duration_us'] for row in rows)))
                if args.op_mode != 'baseline':
                    if args.op_mode != 'combine':
                        case.check_dispatch()
                    if output is not None:
                        torch.testing.assert_close(output, case.expected, rtol=0, atol=0)
                evidence = dict(rank=rank, world_size=world, op_mode=args.op_mode,
                    clock_align=bool(args.clock_align), align_mode=args.align_mode,
                    timing='npu_stream_event', warmups=10, measured=30,
                    tokens_per_rank=tokens, hidden=hidden, intermediate_hidden=intermediate,
                    experts=experts, topk=topk, shared=shared,
                    correctness='PASS' if args.op_mode != 'baseline' else 'NOT_CHECKED', samples=samples)
                if args.samples_dir:
                    directory = args.samples_dir / f'case{case_index:03d}_bs{tokens}_shared{shared}'
                    directory.mkdir(parents=True, exist_ok=True)
                    (directory / f'rank{rank:04d}_steps.json').write_text(json.dumps(evidence, indent=2) + '\n')
                if rank == 0:
                    print(f'{args.op_mode}: BS={tokens}, {world} ranks, 30 轮 step event 采样完成', flush=True)
            finally:
                if case is not None:
                    case.destroy()
                torch.npu.empty_cache()
    finally:
        steps.clock = None
        del clock
        dist.destroy_process_group()
