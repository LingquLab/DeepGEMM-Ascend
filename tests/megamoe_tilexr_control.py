# Copyright (c) 2026, DeepGEMM Ascend contributors.
"""验证通信使用已有TileXR Host域或HCCL；不另建Gloo tensor通信域。"""
import ctypes as ct
import struct


def _host_function(domain):
    # 当前固定SDK365cb尚未在api.h声明该入口，导出为以下C++符号。
    # 新SDK若公开相同C接口，优先使用公开名；不改变参数布局。
    names = ('TileXRCommHostAllGatherTimeout', '_Z30TileXRCommHostAllGatherTimeoutPvPKvmS_j')
    function = next((getattr(domain.library, name) for name in names if hasattr(domain.library, name)), None)
    if function is None:
        raise RuntimeError('TileXR SDK缺少匹配的HostAllGatherTimeout接口')
    function.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_uint32]
    function.restype = ct.c_int
    return function


class RankInfo:
    def __init__(self, rank, world):
        self._rank, self._world = rank, world

    def rank(self): return self._rank
    def size(self): return self._world


class TileXRHostControl:
    backend = 'tilexr-bootstrap'

    def __init__(self, domain):
        self.domain = domain
        self.function = _host_function(domain)
        self.world = domain.group.size()

    def gather_bytes(self, payload):
        if not self.domain.comm.value:
            raise RuntimeError('TileXR Host控制域已关闭')
        send = ct.create_string_buffer(payload)
        received = ct.create_string_buffer(self.world * len(payload))
        status = self.function(self.domain.comm, send, len(payload), received, 180000)
        if status:
            raise RuntimeError(f'TileXR HostAllGather失败: {status}')
        return received.raw

    def gather_ints(self, values):
        width = len(values)
        fmt = '<' + 'q' * width
        payload = struct.pack(fmt, *values)
        data = self.gather_bytes(payload)
        return [list(struct.unpack_from(fmt, data, rank * len(payload))) for rank in range(self.world)]

    def barrier(self):
        self.gather_ints((0,))

    def all_gather(self, tensor):
        import torch
        local = tensor.detach().contiguous()
        if local.device.type != 'cpu':
            raise ValueError('Host验证交换需要CPU tensor')
        data = self.gather_bytes(local.view(torch.uint8).numpy().tobytes())
        result = torch.frombuffer(bytearray(data), dtype=local.dtype).reshape(self.world, *local.shape)
        return list(result.unbind(0))

    def all_reduce(self, tensor, reduction='sum'):
        import torch
        values = torch.stack(self.all_gather(tensor))
        tensor.copy_(values.amax(dim=0) if reduction == 'max' else values.sum(dim=0))


class NativeControl:
    backend = 'hccl'

    def __init__(self, group):
        self.group = group

    def barrier(self):
        import torch.distributed as dist
        dist.barrier(self.group)

    def all_gather(self, tensor):
        import torch
        import torch.distributed as dist
        local = tensor.to('npu')
        result = [torch.empty_like(local) for _ in range(self.group.size())]
        dist.all_gather(result, local, group=self.group)
        return [row.cpu() for row in result]

    def all_reduce(self, tensor, reduction='sum'):
        import torch.distributed as dist
        local = tensor.to('npu')
        dist.all_reduce(local, op=dist.ReduceOp.MAX if reduction == 'max' else dist.ReduceOp.SUM, group=self.group)
        tensor.copy_(local.cpu())


class NativeHostControl(TileXRHostControl):
    """复用CPU张量序列化；数据经TCPStore，不创建TileXR数据域或HCCL算子。"""
    backend = 'native-host-bootstrap'

    def __init__(self, group, store):
        self.group, self.store, self.world = group, store, group.size()
        self.sequence = 0

    def gather_bytes(self, payload):
        prefix = f'deepgemm-native-host/{self.sequence}'
        self.sequence += 1
        rank = self.group.rank()
        self.store.set(f'{prefix}/{rank}/size', str(len(payload)))
        sizes = [f'{prefix}/{r}/size' for r in range(self.world)]
        raw_widths = self.store.multi_get(sizes)
        if any(not value.isdigit() for value in raw_widths):
            raise RuntimeError(f'Native Host bootstrap invalid size at {prefix}, rank {rank}: {raw_widths!r}')
        widths = [int(value) for value in raw_widths]
        if any(width != len(payload) for width in widths):
            raise ValueError(f'Native Host bootstrap byte widths differ: {widths}')
        self.store.set(f'{prefix}/{rank}/data', payload)
        keys = [f'{prefix}/{r}/data' for r in range(self.world)]
        values = self.store.multi_get(keys)
        if any(len(value) != len(payload) for value in values):
            raise RuntimeError(f'Native Host bootstrap invalid payload at {prefix}, rank {rank}')
        return b''.join(values)

    def finish(self):
        """最后一次Store操作：rank0等所有客户端结束后才允许关闭服务端。"""
        from datetime import timedelta
        prefix = 'deepgemm-native-host/finished'
        self.store.set(f'{prefix}/{self.group.rank()}', '1')
        if self.group.rank() == 0:
            self.store.wait([f'{prefix}/{rank}' for rank in range(self.world)], timedelta(seconds=180))


def initialize_native_group(rank, world, address, port, *, host_control=False):
    import torch
    import torch.distributed as dist
    from datetime import timedelta
    if host_control:
        import deep_gemm
        if getattr(deep_gemm._C, '_native_host_bootstrap_version', 0) != 1:
            raise RuntimeError('Native Host bootstrap需要重建匹配的Host扩展')
        # 与既有原生tcp://入口使用的经典TCPStore一致，避免直接构造默认启用libuv。
        store = dist.TCPStore(address, port, world, rank == 0,
            timeout=timedelta(seconds=180), use_libuv=False)
        try:
            dist.init_process_group('hccl', store=store, rank=rank, world_size=world,
                                    timeout=timedelta(seconds=300))
            group = dist.group.WORLD
            control = NativeHostControl(group, store)
            # 显式创建原生HCCL域；不靠一个collective算子触发lazy初始化。
            group._get_backend(torch.device('npu')).get_hccl_comm_name(rank)
            torch.npu.synchronize()
            control.barrier()
            return group, control
        except BaseException as error:
            if dist.is_initialized():
                try:
                    dist.destroy_process_group()
                except BaseException as cleanup:
                    error.add_note(f'Native Host初始化失败后的HCCL域清理失败: {cleanup}')
            raise
    dist.init_process_group('hccl', init_method=f'tcp://{address}:{port}', rank=rank, world_size=world,
                            timeout=timedelta(seconds=300))
    return dist.group.WORLD, None


def clock_host_all_gather(domain):
    return TileXRHostControl(domain).gather_ints
