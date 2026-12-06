"""融合 no-dispatch 的环形输入复用契约；准备和恢复均位于被测 kernel 之外。"""


def replay_block_count(expert_counts, ring_blocks):
    blocks = sum((count + 255) // 256 for count in expert_counts)
    if blocks > ring_blocks:
        raise ValueError(f'no-dispatch routed blocks={blocks} 超出 ring capacity={ring_blocks}；输入已发生覆盖')
    return blocks


class PreparedNoDispatch:
    def __init__(self, buffer):
        import torch
        import torch.distributed as dist
        from .. import _C

        if buffer._last_full is None:
            raise RuntimeError('prepare_no_dispatch 必须紧接同一输入和布局的一次 full 调用')
        if buffer._union_sync_mode or buffer._last_full[2]:
            raise ValueError('no-dispatch 当前仅支持原MTE路径；请显式使用 --combine-policy mte，full对照也使用相同配置')
        torch.npu.synchronize()
        dist.barrier(buffer.group)
        prefixes, self.count, progress, ring = _C._mega_moe_no_dispatch_views(
            buffer.handle, buffer.num_experts, buffer.num_max_tokens_per_rank, buffer.num_topk,
            buffer.hidden, buffer.intermediate_hidden, buffer.num_shared_experts)
        counts = prefixes[:, buffer.group.size() - 1].cpu().tolist()
        blocks = sum((count + 255) // 256 for count in counts)
        overflow = torch.tensor([int(blocks > ring)], dtype=torch.int32, device=buffer.buffer.device)
        dist.all_reduce(overflow, op=dist.ReduceOp.MAX, group=buffer.group)
        if overflow.item():
            raise ValueError(f'no-dispatch 至少一个 rank 的 routed 输入超出 ring 容量；本 rank blocks={blocks}, capacity={ring}')
        self.blocks = replay_block_count(counts, ring)
        self.signature = buffer._last_full
        shared_blocks = (self.signature[0] + 255) // 256 if buffer.num_shared_experts else 0
        # 每个 128B sector 只有首个 uint32 是 counter；每 shard 由8个 AIC发布。
        self.dispatched = progress[shared_blocks:shared_blocks + blocks, :, 0]
        self.packed_count = min(buffer.num_experts // buffer.group.size(), 32) * (1 << 24) + blocks

    def restore(self, buffer, signature):
        import torch
        import torch.distributed as dist

        if signature != self.signature:
            raise ValueError('no-dispatch 的 token 数与 low_latency 必须与准备它的 full 一致')
        # 本地 cleanup 完成、所有rank的上一轮 combine 退休后再发布下一轮输入。
        torch.npu.synchronize()
        dist.barrier(buffer.group)
        self.count.fill_(self.packed_count)
        self.dispatched.fill_(8)
