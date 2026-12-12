# Copyright (c) 2026, DeepGEMM Ascend contributors.
"""同一原生MTE kernel的两种workspace owner；URMA Dispatch仍使用独立实现。"""
import ctypes as ct


def close_after_error(domain, error):
    # 先保存首错；通信域销毁也可能等待其他rank，不能等收尾后才打印。
    import traceback
    traceback.print_exception(type(error), error, error.__traceback__)
    try:
        domain.close()
    except BaseException as cleanup:
        error.add_note(f'通信域收尾失败，保留原错误和资源: {cleanup}')
        error.resources = domain


def workspace_layout(group, config, allocation_capacity=0, *, dispatch=False):
    """与原入口共享最大批次容量，保留各case自己的布局配置及progress跨度。"""
    import deep_gemm
    e, capacity, k, h, i, shared = config
    allocation_capacity = max(capacity, allocation_capacity)
    def layout(tokens):
        return deep_gemm._C.get_symm_buffer_size_for_mega_moe(
            group.size(), e, tokens, k, h, i, 'fp8xfp4', 'swiglu', shared, 0, dispatch)
    size, prime = layout(allocation_capacity)
    return size, layout(capacity)[1], prime, allocation_capacity


class MteDomain:
    def __init__(self, group, prefix, include, config, domain, combine_urma, *, clock_align=False, lead_us=200000,
                 allocation_capacity=0):
        import torch
        import deep_gemm
        if combine_urma:
            raise ValueError('普通TileXR MTE域不提供URMA队列，请使用 --dispatch-urma-write')
        self.group, self.combine_urma = group, False
        self.handle = self.buffer = self.clock = self.mailboxes = self.control = None
        self.comm = ct.c_void_p()
        self.library = ct.CDLL(str(prefix / 'lib64/libtile-comm.so'), mode=ct.RTLD_GLOBAL)
        self.library.TileXRCommInitRankMemoryDomainWithSize.argtypes = [ct.c_int] * 4 + [ct.POINTER(ct.c_void_p)]
        self.library.TileXRCommDestroy.argtypes = [ct.c_void_p]
        self.bytes, self.slice_inputs, prime, self.allocation_capacity = workspace_layout(group, config, allocation_capacity)
        sector = deep_gemm._C._clock_align_mailbox_bytes
        offset = (self.bytes + sector - 1) // sector * sector
        if clock_align:
            self.bytes = offset + group.size() * sector
        try:
            status = self.library.TileXRCommInitRankMemoryDomainWithSize(
                domain, (self.bytes + (1 << 20) - 1) // (1 << 20), group.size(), group.rank(), ct.byref(self.comm))
            if status:
                raise RuntimeError(f'TileXR memory domain init failed: {status}')
            from megamoe_tilexr_control import TileXRHostControl
            self.control = TileXRHostControl(self)
            peers = deep_gemm._C._tilexr_mte_domain(self.library._handle, self.comm.value, self.bytes, group.rank())
            self.handle = deep_gemm._C._tilexr_dispatch_buffer(group.rank(), peers, self.bytes, 0, '', 0)
            prime(self.handle)
            self.buffer = self.handle.buffer
            if clock_align:
                from deep_gemm.mega.clock_align import ClockAlign
                self.mailboxes = deep_gemm._C._tilexr_clock_mailboxes(self.handle, offset, group.size() * sector)
                self.clock = ClockAlign(group, lead_us, mailboxes=self.mailboxes,
                                        host_all_gather=self.control.gather_ints)
            torch.npu.synchronize()
            self.control.barrier()
        except BaseException as error:
            close_after_error(self, error)
            raise

    def close(self):
        import torch
        torch.npu.synchronize()
        self.clock = self.mailboxes = self.control = self.handle = self.buffer = None
        if self.comm.value:
            status = self.library.TileXRCommDestroy(self.comm)
            if status:
                raise RuntimeError(f'TileXR memory domain destroy failed: {status}')
            self.comm = ct.c_void_p()

    def __enter__(self):
        return self

    def __exit__(self, kind, error, traceback):
        if error is not None:
            import traceback as traceback_module
            traceback_module.print_exception(kind, error, traceback)
        try:
            self.close()
        except BaseException as cleanup:
            if error is None:
                raise
            error.add_note(f'通信域收尾失败: {cleanup}')
            error.resources = self
        return False


class NativeDomain:
    def __init__(self, group, prefix, include, config, domain, combine_urma, *, clock_align=False, lead_us=200000,
                 hccl_group=None, allocation_capacity=0, dispatch_urma=False, urma_ports='auto', host_control=None):
        import torch
        import deep_gemm
        import torch.distributed as dist
        if host_control is not None and getattr(deep_gemm._C, '_native_host_bootstrap_version', 0) != 1:
            raise RuntimeError('Native Host bootstrap需要重建匹配的Host扩展')
        self.group, self.combine_urma = group, combine_urma
        self.transport_info = None
        self.owns_hccl = hccl_group is None
        self.hccl = dist.new_group(backend='hccl') if self.owns_hccl else hccl_group
        from megamoe_tilexr_control import NativeControl
        self.control = host_control if host_control is not None else NativeControl(self.hccl)
        self.handle = self.buffer = self.clock = self.mailboxes = None
        try:
            if host_control is None:
                # 默认保留PR1首次SymmBuffer前的HCCL预热。
                dist.all_reduce(torch.ones(1, dtype=torch.int32, device='npu'), group=self.hccl)
            torch.npu.synchronize()
            name = self.hccl._get_backend(torch.device('npu')).get_hccl_comm_name(group.rank())
            if host_control is not None:
                self.control.barrier()
            self.bytes, self.slice_inputs, prime, self.allocation_capacity = workspace_layout(
                group, config, allocation_capacity, dispatch=dispatch_urma)
            native_options = {'host_all_gather': self.control.gather_bytes} if host_control is not None else {}
            if host_control is not None and clock_align:
                sector = deep_gemm._C._clock_align_mailbox_bytes
                mailbox_offset = (self.bytes + sector - 1) // sector * sector
                mailbox_bytes = group.size() * sector
                self.bytes = mailbox_offset + mailbox_bytes
            self.handle = deep_gemm._C.SymmBuffer(group.rank(), group.size(), name, self.bytes, dispatch_urma, **native_options)
            prime(self.handle)
            self.buffer = self.handle.buffer
            self.buffer.zero_()
            if combine_urma:
                from megamoe_tilexr import tilexr_combine_port_policy
                policy = tilexr_combine_port_policy(group.size(), urma_ports)
                hosts = [] if group.size() == 8 else [rank // 8 for rank in range(group.size())]
                self.handle.prepare_combine_urma(hosts, policy['port_mode'], **native_options)
                info = self.handle.combine_urma_info
                if host_control is not None and info.get('bootstrap_backend') != 'host':
                    raise RuntimeError('原生Combine未使用Host bootstrap，拒绝回退HCCL算子')
                if info['endpoint_widths'] != policy['endpoint_widths']:
                    raise RuntimeError(f'原生Combine实际端口不匹配: {info}')
                self.transport_info = dict(requested=urma_ports, port_mode=policy['port_mode'],
                    endpoint_widths=info['endpoint_widths'], completion_policy='batch-ordered-cqe-sq-frontier',
                    protocol_version=2, native_combine=info)
            if dispatch_urma:
                dispatch_info = self.handle.dispatch_urma_info
                if host_control is not None and dispatch_info.get('bootstrap_backend') != 'host':
                    raise RuntimeError('原生Dispatch未使用Host bootstrap，拒绝回退HCCL算子')
                if dispatch_info['endpoint_widths'] != [6]:
                    raise RuntimeError(f'原生Dispatch实际端口不匹配: {dispatch_info}')
                if self.transport_info is None:
                    self.transport_info = {}
                self.transport_info['native_dispatch'] = dispatch_info
            if clock_align:
                from deep_gemm.mega.clock_align import ClockAlign
                if host_control is not None:
                    self.mailboxes = deep_gemm._C._native_clock_mailboxes(self.handle, mailbox_offset, mailbox_bytes)
                    self.clock = ClockAlign(group, lead_us, mailboxes=self.mailboxes,
                                            host_all_gather=self.control.gather_ints,
                                            control_backend=self.control.backend)
                else:
                    self.clock = ClockAlign(self.hccl, lead_us)
            torch.npu.synchronize()
            self.control.barrier()
        except BaseException as error:
            close_after_error(self, error)
            raise

    def close(self):
        import torch
        import torch.distributed as dist
        torch.npu.synchronize()
        self.clock = self.mailboxes = self.control = self.handle = self.buffer = None
        if self.hccl is not None and self.owns_hccl:
            dist.destroy_process_group(self.hccl)
        self.hccl = None

    __enter__ = MteDomain.__enter__
    __exit__ = MteDomain.__exit__
