# Copyright (c) 2026, DeepGEMM Ascend contributors.
"""借用当前TileXR域的Host all-gather交换clock标量，不创建控制通信域。"""
import ctypes as ct


def clock_host_all_gather(domain):
    # 当前固定SDK365cb尚未在api.h声明该入口，导出为以下C++符号。
    # 新SDK若公开相同C接口，优先使用公开名；不改变参数布局。
    names = ('TileXRCommHostAllGatherTimeout', '_Z30TileXRCommHostAllGatherTimeoutPvPKvmS_j')
    function = next((getattr(domain.library, name) for name in names if hasattr(domain.library, name)), None)
    if function is None:
        raise RuntimeError('TileXR SDK缺少匹配的HostAllGatherTimeout接口')
    function.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_uint32]
    function.restype = ct.c_int
    world = domain.group.size()

    def gather(values):
        if not domain.comm.value:
            raise RuntimeError('TileXR clock控制域已关闭')
        width = len(values)
        send = (ct.c_int64 * width)(*values)
        received = (ct.c_int64 * (world * width))()
        status = function(domain.comm, send, ct.sizeof(send), received, 180000)
        if status:
            raise RuntimeError(f'TileXR clock HostAllGather失败: {status}')
        return [list(received[rank * width:(rank + 1) * width]) for rank in range(world)]

    return gather
