# Copyright (c) 2026, DeepGEMM Ascend contributors.
# TileXR shared-QP fast-WQE Dispatch and URMA v0 Combine.
import ctypes as ct
import hashlib
from pathlib import Path
import os


class DispatchDomain:
    def __init__(self, group, prefix, include, config, domain, combine_urma, *, clock_align=False, lead_us=200000,
                 allocation_capacity=0, dispatch_urma=True, urma_ports='auto'):
        import deep_gemm
        import torch
        from megamoe_tilexr import tilexr_combine_port_policy
        policy = tilexr_combine_port_policy(group.size(), urma_ports) if combine_urma else None
        if combine_urma and getattr(deep_gemm._C, '_tilexr_combine_protocol_version', 0) != 2:
            raise RuntimeError('TileXR批次Combine需要重建当前源码的Host扩展，不能复用旧Host库')
        if dispatch_urma and getattr(deep_gemm._C, '_tilexr_fast_wqe_version', 0) != 1:
            raise RuntimeError('TileXR fast-WQE Dispatch 需要重建当前源码的 Host 扩展')
        self.comm = ct.c_void_p()
        self.library = ct.CDLL(str(prefix / 'lib64/libtile-comm.so'), mode=ct.RTLD_GLOBAL)
        self.library.TileXRCommDestroy.argtypes = [ct.c_void_p]
        self.library.TileXRCommInitRankWithSharedQpDomain.argtypes = [ct.c_int, ct.c_int, ct.c_int, ct.POINTER(ct.c_void_p)]
        self.group, self.handle = group, None
        self.combine_urma = combine_urma
        self.transport_info = None
        self.descriptors = self.channels = None
        self.combine_descriptors = None
        self.clock = self.mailboxes = self.control = None
        self._closed = False
        from megamoe_domains import workspace_layout, close_after_error
        self.bytes, self.slice_inputs, prime, self.allocation_capacity = workspace_layout(
            group, config, allocation_capacity, dispatch=dispatch_urma, fast_wqe=dispatch_urma)
        sector = deep_gemm._C._clock_align_mailbox_bytes
        mailbox_offset = (self.bytes + sector - 1) // sector * sector
        mailbox_bytes = group.size() * sector
        if clock_align:
            self.bytes = mailbox_offset + mailbox_bytes
        # Dispatch和Combine分阶段复用从world起的32个QP，每核独占一个。
        os.environ['TILEXR_ENABLE_UDMA'] = '1'
        os.environ['TILEXR_UDMA_SHARED_QP_COUNT'] = str(group.size() + 32)
        os.environ['TILEXR_UDMA_USE_PEER_MEM'] = '1'
        if policy:
            if os.environ.get('TILEXR_UDMA_QP_ROUTE_SPEC'):
                raise ValueError('显式QP_ROUTE_SPEC与--urma-ports冲突，请通过命令行选择端口策略')
            os.environ['TILEXR_UDMA_SHARED_QP_SIX_PORT_COUNT'] = str(policy['six_port_qps'])
        else:
            os.environ['TILEXR_UDMA_SHARED_QP_SIX_PORT_COUNT'] = str(group.size() + 32)
        try:
            status = self.library.TileXRCommInitRankWithSharedQpDomain(domain, group.size(), group.rank(), ct.byref(self.comm))
            if status: raise RuntimeError(f'TileXR shared QP domain init failed: {status}')
            from megamoe_tilexr_control import TileXRHostControl
            self.control = TileXRHostControl(self)
            if policy:
                query = self.library.TileXRUDMAGetSharedQpPortCounts
                query.argtypes = [ct.c_void_p, ct.POINTER(ct.c_uint32), ct.POINTER(ct.c_uint32)]
                query.restype = ct.c_int
                six, two = ct.c_uint32(), ct.c_uint32()
                status = query(self.comm, ct.byref(six), ct.byref(two))
                if status or (six.value, two.value) != (policy['six_port_qps'], policy['two_port_qps']):
                    raise RuntimeError(f'TileXR端口配置未生效: status={status}, six={six.value}, two={two.value}')
                self.transport_info = dict(policy, six_port_qps=six.value, two_port_qps=two.value,
                    completion_policy='batch-ordered-cqe-sq-frontier', protocol_version=2,
                    combine_qp_begin=group.size(), combine_qp_end=group.size() + 31)
            bridge = deep_gemm._C._tilexr_dispatch_domain(self.library._handle, self.comm.value, self.bytes, group.rank())
            self.descriptors, self.channels = bridge['descriptors'], bridge['channels']
            self.combine_descriptors = bridge['combine_descriptors']
            self.handle = deep_gemm._C._tilexr_dispatch_buffer(
                group.rank(), bridge['peers'], self.bytes, self.channels.data_ptr() if dispatch_urma else 0, str(include),
                self.combine_descriptors.data_ptr() if combine_urma else 0)
            if policy:
                self.handle.tilexr_combine_port_mode = policy['port_mode']
            prime(self.handle)
            self.buffer = self.handle.buffer
            if clock_align:
                from deep_gemm.mega.clock_align import ClockAlign
                self.mailboxes = deep_gemm._C._tilexr_clock_mailboxes(self.handle, mailbox_offset, mailbox_bytes)
                self.clock = ClockAlign(group, lead_us, mailboxes=self.mailboxes,
                                        host_all_gather=self.control.gather_ints)
            torch.npu.synchronize()
            self.control.barrier()
        except BaseException as error:
            close_after_error(self, error)
            raise

    def close(self):
        if self._closed: return
        import torch
        torch.npu.synchronize()
        self.clock = self.mailboxes = self.control = None
        self.handle = None
        self.buffer = None
        self.descriptors = self.channels = None
        self.combine_descriptors = None
        if self.comm.value:
            status = self.library.TileXRCommDestroy(self.comm)
            if status: raise RuntimeError(f'TileXR domain destroy failed: {status}')
            self.comm = ct.c_void_p()
        self._closed = True

    def __enter__(self): return self
    def __exit__(self, kind, error, traceback):
        if error is not None:
            # 原始Python错误必须早于TileXR/Gloo收尾输出，避免对端断连掩盖首错。
            import traceback as traceback_module
            traceback_module.print_exception(kind, error, traceback)
        try:
            self.close()
        except BaseException as cleanup_error:
            if error is None: raise
            error.add_note(f'TileXR Dispatch收尾失败，保留原错误与资源: {cleanup_error}')
            error.resources = self
        return False

