"""功能：检查 no-dispatch 的逐 expert block 计数、ring 容量边界及原生 wrapper 参数转发。
调用关系：由 unittest 运行，直接加载 no_dispatch 并提取 inference 的函数，以替身检查
HCCL 初始化与内存注册的调用顺序；不启动 NPU kernel。
"""
import importlib.util
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

spec = importlib.util.spec_from_file_location('no_dispatch',
    Path(__file__).resolve().parents[1] / 'deep_gemm/mega/no_dispatch.py')
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)


class NoDispatchTests(unittest.TestCase):
    def test_wrapper_preserves_upstream_backend_default_and_fp4_argument(self):
        import ast
        from types import SimpleNamespace
        source = Path(__file__).resolve().parents[1] / 'deep_gemm/mega/inference.py'
        function = next(n for n in ast.parse(source.read_text(encoding='utf-8')).body
                        if isinstance(n, ast.FunctionDef) and n.name == 'fp8_fp4_mega_moe')
        for arg in function.args.args + function.args.kwonlyargs:
            arg.annotation = None
        function.returns = None
        calls = []
        scope = dict(_C=SimpleNamespace(get_dry_run=lambda: False,
                                       fp8_fp4_mega_moe=lambda *args, **kwargs: calls.append((args, kwargs))))
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), 'exec'), scope)
        buffer = SimpleNamespace(buffer=object(), handle=SimpleNamespace(buffer_ptrs=[1] * 8),
            group=SimpleNamespace(rank=lambda: 0), num_max_tokens_per_rank=32,
            num_experts=384, num_topk=6, hidden=5120, intermediate_hidden=2304, num_shared_experts=1,
            _combine_urma_rows=object(), _union_sync_mode=0, _no_dispatch=None, dispatch_urma_write=False)
        y = SimpleNamespace(size=lambda _: 32)
        fp4 = object()
        scope['fp8_fp4_mega_moe'](y, None, None, buffer, y_fp4=fp4)
        self.assertTrue(calls[-1][0][-4])
        self.assertIs(calls[-1][1]['y_fp4'], fp4)
        scope['fp8_fp4_mega_moe'](y, None, None, buffer, low_latency=False)
        self.assertFalse(calls[-1][0][-4])
        scope['fp8_fp4_mega_moe'](y, None, None, buffer, low_latency=True, combine_urma=False)
        self.assertFalse(calls[-1][0][-4])

    def test_new_allocation_initializes_hccl_before_peer_registration(self):
        source = Path(__file__).resolve().parents[1] / 'deep_gemm/mega/inference.py'
        cls = next(n for n in ast.parse(source.read_text(encoding='utf-8')).body
                   if isinstance(n, ast.ClassDef) and n.name == 'SymmBuffer')
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '__init__')
        for arg in method.args.args + method.args.kwonlyargs:
            arg.annotation = None
        method.returns = None
        events = []
        allocation = SimpleNamespace(nbytes=256)
        def register(*args):
            events.append('register')
            return SimpleNamespace(buffer=allocation)
        group = SimpleNamespace(size=lambda: 2, rank=lambda: 0,
            _get_backend=lambda device: SimpleNamespace(get_hccl_comm_name=lambda rank: 'group'))
        scope = dict(torch=SimpleNamespace(int32=object(), int8=object(), float8_e4m3fn=object(), dtype=object(), device=lambda *args: 'npu',
            zeros=lambda *args, **kwargs: object(),
            npu=SimpleNamespace(current_device=lambda: 0, synchronize=lambda: events.append('sync'))),
            dist=SimpleNamespace(all_reduce=lambda *args, **kwargs: events.append('collective'),
                                 barrier=lambda *args: events.append('barrier')),
            _C=SimpleNamespace(SymmBuffer=register,
                get_symm_buffer_size_for_mega_moe=lambda *args: (256, lambda handle: (object(),) + (None,) * 14)))
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), 'exec'), scope)
        owner = SimpleNamespace()
        scope['_urma_rank_hosts'] = lambda hosts: None
        scope['__init__'](owner, group, 384, 32, 6, 5120, 2304)
        self.assertLess(events.index('collective'), events.index('register'))
        self.assertEqual(events[:2], ['collective', 'sync'])
        events.clear()
        scope['__init__'](SimpleNamespace(), group, 384, 32, 6, 5120, 2304, base=owner)
        self.assertEqual(events, [])

    def test_each_expert_has_its_own_tail_block(self):
        self.assertEqual(replay.replay_block_count([1, 255, 256, 257, 0], 5), 5)

    def test_empty_rank_has_no_routed_blocks(self):
        self.assertEqual(replay.replay_block_count([0] * 24, 48), 0)

    def test_exact_capacity_and_overflow(self):
        self.assertEqual(replay.replay_block_count([256] * 48, 48), 48)
        with self.assertRaisesRegex(ValueError, 'blocks=49.*capacity=48'):
            replay.replay_block_count([256] * 49, 48)

    def test_default_ep16_to_ep64_balanced_shapes_fit(self):
        for ranks in (16, 32, 64):
            for tokens in (32, 64, 128, 256, 512, 1024):
                counts = [tokens * 6 * ranks // 384] * (384 // ranks)
                self.assertLessEqual(replay.replay_block_count(counts, 48), 48)


if __name__ == '__main__':
    unittest.main()
