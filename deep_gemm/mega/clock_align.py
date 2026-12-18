"""功能：采集 rank 间时钟样本、估计 offset，并在当前 NPU stream 上排队定时等待。
调用关系：融合与分步测试通过 launch context 获取回调，借助 _C kernel 和控制通信交换时间戳。
资源与生命周期：ClockAlign 保留样本、release Tensor 和 mailbox；借用 TileXR mailbox 时，
communicator 由外部 owner 持有。各 rank 须按相同顺序调用 launch。
"""

from contextlib import contextmanager

from .timer import CYCLES_PER_US


def estimate_offset(rows):
    """从四时间戳样本中选有效 RTT 最小的一轮，返回本卡到 rank 0 的偏移。"""
    candidates = []
    for t0, t1, t2, t3 in rows:
        if min(t0, t1, t2, t3) <= 0 or t3 < t0 or t2 < t1:
            continue
        rtt = (t3 - t0) - (t2 - t1)
        if rtt >= 0:
            offset = (t1 - t0) + (t2 - t3)
            candidates.append((rtt, offset))
    if not rows or min(rows[-1]) <= 0 or len(candidates) * 4 < len(rows) * 3:
        return None
    rtt, offset = min(candidates, key=lambda sample: sample[0])
    return (offset // 2 if offset >= 0 else -(-offset // 2)), (rtt + 1) // 2


class ClockAlign:
    """各rank同序调用launch；借用mailbox时由所有者提供Host all-gather。"""

    def __init__(self, group, lead_us, *, mailboxes=None, host_all_gather=None):
        import torch
        from .. import _C

        if not 1_000 <= lead_us <= 10_000_000:
            raise ValueError('clock-align lead must be in [1000, 10000000] us')
        self.group, self.lead_us = group, lead_us
        self.rank, self.world = group.rank(), group.size()
        device = torch.device('npu', torch.npu.current_device())
        self.cpu_control = mailboxes is not None
        self.host_all_gather = host_all_gather
        if host_all_gather is not None and not self.cpu_control:
            raise ValueError('Host clock gather requires borrowed mailboxes')
        if self.cpu_control:
            if host_all_gather is None:
                raise ValueError('borrowed clock mailboxes require Host all-gather')
            if (mailboxes.buffer.device != device or
                    mailboxes.buffer.numel() != self.world * _C._clock_align_mailbox_bytes or
                    len(mailboxes.buffer_ptrs) != self.world or
                    mailboxes.buffer.data_ptr() != mailboxes.buffer_ptrs[self.rank]):
                raise ValueError('borrowed clock mailboxes do not match the local rank and device')
            self.mailboxes = mailboxes
        else:
            comm = group._get_backend(device).get_hccl_comm_name(self.rank)
            self.mailboxes = _C.SymmBuffer(self.rank, self.world, comm, self.world * _C._clock_align_mailbox_bytes)
        self.samples = torch.empty((_C._clock_align_samples, 4), dtype=torch.int64, device=device)
        self.release = torch.empty(2, dtype=torch.int64, device=device)
        _C._clock_align_warmup()

    def _gather(self, values):
        if self.cpu_control:
            return self.host_all_gather(values)
        import torch
        import torch.distributed as dist
        device = self.samples.device
        local = torch.tensor(values, dtype=torch.int64, device=device)
        peers = torch.empty((self.world * len(values),), dtype=local.dtype, device=local.device)
        dist.all_gather_into_tensor(peers, local, group=self.group)
        return peers.view(self.world, len(values)).cpu().tolist()

    @contextmanager
    def launch(self, operation):
        import torch
        import torch.distributed as dist
        from .. import _C

        info = {}
        launched = False

        def before_launch():
            nonlocal launched
            if launched:
                raise RuntimeError('one clock-align context requires exactly one fused launch')
            launched = True
            self.mailboxes.buffer.zero_()
            self.samples.zero_()
            torch.npu.current_stream().synchronize()
            if self.cpu_control:
                self._gather((0,))
            else:
                dist.barrier(self.group)
            _C._clock_align_sample(self.mailboxes, self.rank, self.samples)
            rows = self.samples.cpu().tolist()
            model = estimate_offset(rows)
            # 取拟合结束后的设备时间，为后续 host gather 和异步提交预留时间。
            _C._clock_align_sleep_until(0, self.release)
            local_cycle = int(self.release[1].item())
            ranks = self._gather((int(model is not None), local_cycle))
            failed = [rank for rank, (ok, _) in enumerate(ranks) if not ok]
            if failed:
                raise RuntimeError(f'{operation}: clock calibration failed on ranks {failed}')
            offset, error_bound = model
            # 对齐到 rank0 的整毫秒 tick，避免各 rank 单独选择 deadline。
            tick = 1000 * CYCLES_PER_US
            reference_cycle = ((ranks[0][1] + self.lead_us * CYCLES_PER_US + tick - 1) // tick) * tick
            control = 'tilexr-bootstrap' if self.cpu_control else 'hccl'
            info.update(control_backend=control, reference_cycle=reference_cycle, offset_cycles=offset, error_bound_cycles=error_bound,
                        tick_cycles=tick)
            _C._clock_align_sleep_until(reference_cycle - offset, self.release)

        yield info, before_launch
        if not launched:
            raise RuntimeError('clock-align callback was not called')

        offset, reference_cycle = info['offset_cycles'], info['reference_cycle']
        entered, released = self.release.cpu().tolist()
        observed = self._gather((entered + offset, released + offset))
        failed = [rank for rank, (start, end) in enumerate(observed) if not start < reference_cycle <= end]
        if failed:
            raise RuntimeError(f'{operation}: missed clock-align deadline on ranks {failed}')
        info['release_cycle'] = released + offset
        info['release_skew_cycles'] = max(row[1] for row in observed) - min(row[1] for row in observed)
