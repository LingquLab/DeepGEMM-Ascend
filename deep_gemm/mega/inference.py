"""功能：创建或复用 MegaMoE 对称 buffer、转换权重布局，并调用融合推理入口。
调用关系：向上提供 Python inference API，向下调用 _C 的 workspace、URMA 准备和 JIT 入口；
no-dispatch 重放由 no_dispatch 模块恢复就绪状态。
资源与生命周期：根 buffer 与共享配置 view 持有同一 handle；数据切片借用内存，访问期间
须保留 owner。destroy 丢弃本对象引用，HCCL 注册内存仍由进程内 pool 保留。
"""

from collections import Counter
from pathlib import Path

import torch
import torch.distributed as dist

from .. import _C

BLOCK_N = _C._mega_moe_block_n


def _urma_rank_hosts(hosts):
    counts = Counter(hosts)
    if len(counts) == 1:
        return [] if len(hosts) == 8 else None
    if len(set(counts.values())) != 1:
        return None
    per_host = next(iter(counts.values()))
    if per_host & (per_host - 1):
        return None
    ids = {host: index for index, host in enumerate(counts)}
    return [ids[host] for host in hosts]


class SymmBuffer:
    """Shared storage for MegaMoE UBMEM pull/push.

    input_dtype selects routed weight preparation and intermediate tensor views.
    Use torch.int8 for two packed MXFP4 E2M1 values per byte, or
    torch.float8_e4m3fn for MXFP8. All ranks must select the same format.
    Prepare weights from their original tensors with buffer.transform_weights().

    Routed input, intermediate and output buffers use separate rings with the same block capacity

    Each topk_idx entry is an expert in [0, num_experts) or -1 for an ignored route.
    Ignored routes do not contribute, regardless of their topk_weights value.
    Shape and capacity attributes describe the C++ layout and must not be modified.
    Registered allocations stay in the pool until process exit; destroy() does not free HBM.
    Allocation order and buffer/handle owner lifetimes must match across ranks.
    Use base to share one allocation across sequential configurations.
    LL Combine uses URMA V0. Each root prepares channels collectively before graph capture.
    Views share the root handle and its channels.
    Data views borrow memory: keep a SymmBuffer owner alive until all accesses complete.
    Views become invalid when the last owner releases its lease, even if the views are retained
    """

    def __init__(self, group: dist.ProcessGroup,
                 num_experts: int,
                 num_max_tokens_per_rank: int, num_topk: int,
                 hidden: int, intermediate_hidden: int,
                 num_shared_experts: int = 0,
                 mma_type: str = 'fp8xfp4',
                 activation: str = 'swiglu',
                 base: 'SymmBuffer | None' = None,
                 *, input_dtype: torch.dtype | None = None, urma_ports: str = 'auto',
                 union_port_ids=None, union_sync=None, dispatch_urma_write: bool | None = None):
        assert mma_type == 'fp8xfp4', 'Ascend MegaMoE currently supports only fp8xfp4'
        assert activation == 'swiglu', 'Ascend MegaMoE currently supports only swiglu'
        if input_dtype is None:
            input_dtype = base.input_dtype if base is not None else torch.float8_e4m3fn
        if input_dtype not in (torch.int8, torch.float8_e4m3fn):
            raise ValueError('Expected packed MXFP4 int8 or float8_e4m3fn activations')
        mma_type = 'fp4xfp4' if input_dtype == torch.int8 else 'fp8xfp4'
        if base is not None:
            if dispatch_urma_write is not None and base.dispatch_urma_write != dispatch_urma_write:
                raise ValueError('Dispatch mode must match the base buffer')
            dispatch_urma_write = base.dispatch_urma_write
        dispatch_urma_write = bool(dispatch_urma_write)
        if dispatch_urma_write and group.size() != 64:
            raise ValueError('Dispatch URMA WRITE requires EP64')
        if dispatch_urma_write and input_dtype != torch.float8_e4m3fn:
            raise ValueError('URMA Dispatch requires MXFP8 input')
        self.dispatch_urma_write = dispatch_urma_write
        self.group = group
        self.num_experts = num_experts
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.num_topk = num_topk
        self.hidden = hidden
        self.intermediate_hidden = intermediate_hidden
        self.num_shared_experts = num_shared_experts
        self.input_dtype = input_dtype
        self.mma_type = mma_type
        self.activation = activation
        self._last_full = None
        self._no_dispatch = None
        self._union_sync_mode = 0
        if urma_ports not in ('auto', '6', '6+2'):
            raise ValueError('URMA ports 必须是 auto、6 或 6+2')
        if base is not None and urma_ports != 'auto' and urma_ports != base._urma_ports:
            raise ValueError('视图的 URMA 端口配置必须与 base 一致')
        self._urma_ports = base._urma_ports if base is not None else urma_ports

        if base is not None and (base.x is None or base.input_dtype != input_dtype):
            raise ValueError("A view must use the activation dtype of its base buffer")
        if union_sync is not None or union_port_ids is not None:
            raise ValueError('当前上游仅支持无 POD Union 的工作区')
        self._union_port_ids = None
        num_bytes, slice_input_buffers = _C.get_symm_buffer_size_for_mega_moe(
            group.size(), num_experts, num_max_tokens_per_rank, num_topk,
            hidden, intermediate_hidden, mma_type, activation, num_shared_experts, 0, dispatch_urma_write)
        if base is None:
            rank_idx = group.rank()
            # Finish lazy HCCL/AICPU initialization before registering peer memory.
            # The first collective must not race with UBMEM channel setup on EP64.
            if group.size() > 1:
                ready = torch.zeros(1, dtype=torch.int32, device=torch.device('npu', torch.npu.current_device()))
                dist.all_reduce(ready, group=group)
                torch.npu.synchronize()
            self.handle = _C.SymmBuffer(rank_idx, group.size(),
                                        group._get_backend(torch.device('npu')).get_hccl_comm_name(rank_idx),
                                        num_bytes, dispatch_urma_write)
            self.buffer = self.handle.buffer
        else:
            assert base.buffer is not None and base.handle is not None and base.group is group, 'Cannot reuse an invalid symmetric buffer'
            assert num_bytes <= base.buffer.nbytes, f'Requires {num_bytes} bytes, but the base buffer has {base.buffer.nbytes}'
            # Shared scratch must be used in order, with inputs refilled for each layout
            self.buffer = base.buffer
            self.handle = base.handle

        (self.x, self.x_sf, self.topk_idx, self.topk_weights,
         self.shared_l1_acts, self.shared_l1_acts_sf, self.shared_l2_acts, self.shared_l2_acts_sf,
         self.l1_acts, self.l1_acts_sf, self.l2_acts, self.l2_acts_sf,
         self._expert_recv_count, self.x_A4, self.x_A4_sf) = slice_input_buffers(self.handle)
        self._combine_urma_rows = None if base is None else base._combine_urma_rows
        if base is None:
            if not dispatch_urma_write and group.size() in (8, 16, 32, 64):
                # A kernel boot ID identifies the host even with per-container hostnames.
                hosts = [None] * group.size()
                dist.all_gather_object(hosts, Path('/proc/sys/kernel/random/boot_id').read_text().strip(), group=group)
                rank_hosts = _urma_rank_hosts(hosts)
                if rank_hosts is not None:
                    self._combine_urma_rows = self.handle._prepare_combine_urma(
                        rank_hosts, {'auto': 0, '6': 6, '6+2': 8}[self._urma_ports])
            torch.npu.synchronize()
            dist.barrier(group)

    def destroy(self) -> None:
        """Drop this owner's references; views require another live owner of the allocation."""
        self._no_dispatch = None
        self._last_full = None
        self.handle = None
        self.buffer = None
        self._combine_urma_rows = None
        self.group = None
        self.x = self.x_sf = self.x_A4 = self.x_A4_sf = None
        self.topk_idx = self.topk_weights = None
        self.shared_l1_acts = self.shared_l1_acts_sf = None
        self.shared_l2_acts = self.shared_l2_acts_sf = None
        self.l1_acts = self.l1_acts_sf = None
        self.l2_acts = self.l2_acts_sf = None
        self._expert_recv_count = None

    @property
    def expert_recv_count(self) -> torch.Tensor:
        return self._expert_recv_count

    def mhc_outputs(self, num_tokens: int, *, use_a4: bool = False):
        """Row-major mHC outputs backed by this buffer. Forward y_fp4 as MegaMoE y_fp4."""
        if not 0 <= num_tokens <= self.num_max_tokens_per_rank:
            raise ValueError("num_tokens exceeds the symmetric buffer capacity")
        return dict(y_fp8=self.x[:num_tokens], y_fp8_routed_sf=self.x_sf[:num_tokens],
                    y_fp4=self.x_A4[:num_tokens] if use_a4 else None,
                    y_routed_sf=self.x_A4_sf[:num_tokens] if use_a4 else None)

    def transform_weights(self, l1_weights, l2_weights):
        """Prepare routed or shared weights for the dtype of this buffer."""
        return transform_weights_for_mega_moe(l1_weights, l2_weights, input_dtype=self.input_dtype)

    def prepare_combine_urma(self, rank_hosts: list[int] | None = None, *, ports: str = 'auto') -> torch.Tensor:
        """Collectively prepare LL Combine channels. For multi-host EP, pass the same host-ID list on all ranks.

        Hosts must have equal rank counts. Local EP8 may omit the list to use the intra-host CTP path.
        ports为auto（原选择）、6或6+2；同一活动buffer不能改端口配置。
        """
        assert self.handle is not None
        if self.dispatch_urma_write:
            raise ValueError('Native Dispatch URMA WRITE requires Combine MTE')
        if ports not in ('auto', '6', '6+2'):
            raise ValueError('URMA ports 必须是 auto、6 或 6+2')
        if ports == 'auto':
            ports = self._urma_ports
        rows = self.handle.prepare_combine_urma([] if rank_hosts is None else rank_hosts,
                                               {'auto': 0, '6': 6, '6+2': 8}[ports])
        dist.barrier(self.group)
        self._combine_urma_rows = rows
        return rows

    @property
    def num_bytes(self) -> int:
        return self.buffer.nbytes

    def prepare_no_dispatch(self) -> None:
        """一次真实 full 完成后冻结 routed 输入及metadata，供融合 no-dispatch 重复运行。

        各rank必须共同调用。输入、路由、容量、low_latency及共享scratch布局不得改变；
        routed blocks 超出ring容量时全组报错。改变输入后须重新 full 并准备。
        """
        from .no_dispatch import PreparedNoDispatch
        self._no_dispatch = PreparedNoDispatch(self)


def _transform_weight_nz(t: torch.Tensor, native_a4: bool) -> torch.Tensor:
    # FP4 uses 16 packed bytes per K32 group; FP8 uses 32
    shape = t.shape
    num_packed_cols = 16 if t.dtype == torch.int8 and not native_a4 else 32
    blocks = t.view(torch.uint8).reshape(
        *shape[:-2], shape[-2], shape[-1] // num_packed_cols, num_packed_cols)
    return blocks.transpose(-3, -2).contiguous().view(shape).view(t.dtype)


def _interleave_weights(t: torch.Tensor) -> torch.Tensor:
    # N512 packs gate256/up256 together in both data and scale factors.
    assert t.dim() in (2, 3)
    dtype = t.dtype
    if dtype == torch.float8_e4m3fn:
        t = t.view(torch.uint8)
    *batch, n, k = t.shape
    half = n // 2
    gran = BLOCK_N // 2
    assert n % 2 == 0 and half % gran == 0
    num_n_blocks = half // gran
    gate = t[..., :half, :].reshape(*batch, num_n_blocks, gran, k)
    up = t[..., half:, :].reshape(*batch, num_n_blocks, gran, k)
    return torch.stack((gate, up), dim=-3).reshape(*batch, num_n_blocks, BLOCK_N, k).view(dtype)


def _reshape_weights(t: torch.Tensor) -> torch.Tensor:
    assert t.dim() in (2, 3)
    *batch, n, k = t.shape
    assert n % BLOCK_N == 0
    return t.reshape(*batch, n // BLOCK_N, BLOCK_N, k)


def _scale_fp4_weight_sf(sf: torch.Tensor) -> torch.Tensor:
    # Internal dequant emits FP4 values divided by 64, so compensate once in the weight layout
    exponent_bias = 6
    max_finite_exponent = 254
    exponent = sf.view(torch.uint8)
    valid = (exponent <= max_finite_exponent - exponent_bias) | (exponent == 255)
    if not valid.all().item():
        raise ValueError('FP4 weight scale exponent must be 0..248 or 255')
    # Exponent 0 represents 2^-127; only 255 is a special value
    exponent = torch.where(exponent == 255, exponent, exponent + exponent_bias)
    return exponent.contiguous().view(torch.int16)


def transform_weights_for_mega_moe(
    l1_weights: tuple[torch.Tensor, torch.Tensor],
    l2_weights: tuple[torch.Tensor, torch.Tensor],
    activation: str = 'swiglu', *, input_dtype: torch.dtype = torch.float8_e4m3fn
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """Transform routed FP4 or shared FP8 (weight, scale) pairs"""
    assert activation == 'swiglu', f'Only `swiglu` activation is supported, got `{activation}`'
    assert isinstance(l1_weights, tuple) and isinstance(l2_weights, tuple), 'Ascend MegaMoE requires FP4/FP8 weight-scale pairs'
    assert len(l1_weights) == len(l2_weights) == 2
    l1_w, l1_sf = l1_weights
    l2_w, l2_sf = l2_weights
    assert l1_w.shape[:-2] == l1_sf.shape[:-2] and l1_w.size(-2) == l1_sf.size(-2)
    assert l2_w.shape[:-2] == l2_sf.shape[:-2] and l2_w.size(-2) == l2_sf.size(-2)
    assert l1_w.dtype == l2_w.dtype
    assert l1_w.dtype in (torch.int8, torch.float8_e4m3fn)
    assert l1_sf.dtype == l2_sf.dtype == torch.int16
    assert l1_w.size(-1) * (2 if l1_w.dtype == torch.int8 else 1) == l1_sf.size(-1) * 64
    assert l2_w.size(-1) * (2 if l2_w.dtype == torch.int8 else 1) == l2_sf.size(-1) * 64
    l1_w = _interleave_weights(l1_w)
    l1_sf = _interleave_weights(l1_sf).transpose(-1, -2).contiguous()
    l2_w = _reshape_weights(l2_w)
    l2_sf = _reshape_weights(l2_sf).transpose(-1, -2).contiguous()
    if input_dtype not in (torch.int8, torch.float8_e4m3fn):
        raise ValueError("Unsupported MegaMoE input dtype")
    native_a4 = input_dtype == torch.int8
    l1_w, l2_w = _transform_weight_nz(l1_w, native_a4), _transform_weight_nz(l2_w, native_a4)
    if l1_w.dtype == torch.int8 and not native_a4:
        l1_sf = _scale_fp4_weight_sf(l1_sf)
        l2_sf = _scale_fp4_weight_sf(l2_sf)
    return (l1_w, l1_sf), (l2_w, l2_sf)


def fp8_fp4_mega_moe(y: torch.Tensor,
                     l1_weights: tuple[torch.Tensor, torch.Tensor],
                     l2_weights: tuple[torch.Tensor, torch.Tensor],
                     sym_buffer: SymmBuffer,
                     shared_l1_weights: tuple[torch.Tensor, torch.Tensor] | None = None,
                     shared_l2_weights: tuple[torch.Tensor, torch.Tensor] | None = None,
                     cumulative_local_expert_recv_stats: torch.Tensor | None = None,
                     recipe: tuple[int, int, int] = (1, 1, 32),
                     activation: str = 'swiglu',
                     activation_clamp: float | None = None,
                     fast_math: bool = True,
                     rms_weight: torch.Tensor | None = None,
                     *, rms_eps: float | None = None,
                     low_latency: bool | None = None,
                     timer: torch.Tensor | None = None,
                     combine_urma: bool | None = None,
                     before_launch=None,
                     no_dispatch: bool = False,
                     y_fp4: torch.Tensor | None = None,
                     dispatch_phase_trace: torch.Tensor | None = None) -> None:
    """Combine into BF16/FP32 y, optionally applying FP32 RMSNorm with matching rms_weight.

    x and x_sf in sym_buffer contain MXFP8 activations and their scales.
    Passing packed int8 y_fp4 selects routed A4W4. Populate sym_buffer.x_A4_sf
    with its independent packed scales. Using sym_buffer.x_A4 avoids a copy.
    Shared experts always consume x and x_sf. Prepare routed weights for the
    selected mode and use the same mode on every rank.

    If `low_latency` is specified, all ranks in the group must pass the same value;
    `low_latency=True` requires `y.size(0) <= 4096` with unique experts per token.
    Pass a rank-local buffer from `deep_gemm.mega.timer.allocate_timer(y.device)`
    to record a pipeline trace. Keep it alive until stream completion.
    Explicit and automatically selected LL use URMA V0 on EP8/16/32/64.
    Non-LL uses MTE. Other group sizes support non-LL only.
    `before_launch` runs after JIT compilation and immediately before the fused
    launch, allowing a caller to enqueue clock alignment on the current stream.
    `no_dispatch=True` 复用 prepare_no_dispatch 冻结的输入；每轮在launch/对齐前
    同步上一轮并恢复本地就绪状态，不执行metadata dispatch或远端输入pull。
    可与combine_urma=True组合使用URMA v0，但不支持POD Union/V5；准备full与重放后端须一致。
    """
    assert sym_buffer.buffer is not None and sym_buffer.handle is not None
    if sym_buffer.dispatch_urma_write:
        if low_latency is not True:
            raise ValueError('Dispatch URMA WRITE requires low_latency=True')
        if combine_urma:
            raise ValueError('Native Dispatch URMA WRITE requires Combine MTE; use the TileXR owner for URMA Combine')
        if timer is not None:
            raise ValueError('Dispatch timer requires the TileXR owner and dispatch_timer.allocate_timer')
    elif dispatch_phase_trace is not None:
        raise ValueError('dispatch_phase_trace requires Dispatch URMA WRITE')
    if combine_urma is None:
        combine_urma = low_latency is not False and sym_buffer._combine_urma_rows is not None
    signature = (y.size(0), low_latency, combine_urma)
    if no_dispatch and sym_buffer._union_sync_mode:
        raise ValueError('no-dispatch 不支持POD Union/V5；请显式使用 --combine-policy mte 或 urma-v0')
    if no_dispatch and not _C.get_dry_run():
        if sym_buffer._no_dispatch is None:
            raise RuntimeError('no-dispatch 需要先运行 full，再调用 SymmBuffer.prepare_no_dispatch()')
        sym_buffer._no_dispatch.restore(sym_buffer, signature)
    elif not no_dispatch and not _C.get_dry_run():
        sym_buffer._no_dispatch = None
        sym_buffer._last_full = signature
    _C.fp8_fp4_mega_moe(
        y,
        l1_weights, l2_weights,
        shared_l1_weights, shared_l2_weights,
        cumulative_local_expert_recv_stats,
        sym_buffer.handle,
        sym_buffer.handle.buffer_ptrs, sym_buffer.group.rank(),
        sym_buffer.num_max_tokens_per_rank,
        sym_buffer.num_experts, sym_buffer.num_topk,
        sym_buffer.hidden, sym_buffer.intermediate_hidden, sym_buffer.num_shared_experts,
        recipe,
        activation, activation_clamp,
        fast_math,
        rms_weight, rms_eps, low_latency, timer, combine_urma, sym_buffer._union_sync_mode, before_launch, no_dispatch, y_fp4=y_fp4, dispatch_phase_trace=dispatch_phase_trace
    )
