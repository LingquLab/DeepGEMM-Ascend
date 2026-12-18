"""功能：检查 Combine backend 策略、rank 到 host 的映射，以及批次扫描时 base workspace 的复用。
调用关系：由 unittest 运行，直接加载策略并提取原生测试与 inference 代码，用替身替换
buffer 和 kernel 调用；不创建真实通信资源。
"""

import ast
import importlib.util
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace
import unittest


TEST_DIR = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('policy', TEST_DIR.parent / 'deep_gemm/mega/pod_union_policy.py')
policy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(policy)

class FlashCombinePolicyTests(unittest.TestCase):
    def test_rank_topology(self):
        path = TEST_DIR.parent / 'deep_gemm/mega/inference.py'
        tree = ast.parse(path.read_text(encoding='utf-8'))
        helper = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_urma_rank_hosts')
        scope = dict(Counter=Counter)
        exec(compile(ast.Module(body=[helper], type_ignores=[]), str(path), 'exec'), scope)
        rank_hosts = scope['_urma_rank_hosts']
        self.assertEqual(rank_hosts(['local'] * 8), [])
        self.assertEqual(rank_hosts([42, 17] * 8), [0, 1] * 8)
        self.assertIsNone(rank_hosts(['local'] * 16))
        self.assertIsNone(rank_hosts([0] * 7 + [1] * 9))

    def test_ll_matrix_reuses_one_v0_workspace(self):
        source = (TEST_DIR / 'test_mega_moe.py').read_text(encoding='utf-8')
        main = next(node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name == 'test')
        roots, observed, prepared = [], [], []
        group = object()

        class Buffer:
            def __init__(self, group, experts, capacity, topk, hidden, intermediate,
                         num_shared_experts, base=None, *, union_sync=None, union_port_ids=None, urma_ports='auto'):
                self.sync = base.sync if base else union_sync
                self.capacity = capacity
                self._combine_urma_rows = None
                if base is None:
                    roots.append((self.sync, capacity))
                    self.port_ids = union_port_ids
                else:
                    assert base.capacity >= capacity

            def prepare_combine_urma(self, hosts, *, ports='auto'):
                prepared.append((self.sync, tuple(hosts)))
                if self.sync:
                    assert self.port_ids == hosts

            def destroy(self):
                pass

        class Case:
            def __init__(self, group, hidden, intermediate, experts, topk, capacity, shared, *, base, **kwargs):
                self.buffer = Buffer(group, experts, capacity, topk, hidden, intermediate, shared, base)

            def create_inputs(self, tokens):
                self.tokens = tokens

            def run_fused(self, **kwargs):
                pass

            def destroy(self):
                self.buffer.destroy()

        native = SimpleNamespace(
            get_symm_buffer_size_for_mega_moe=lambda _ep, _experts, capacity, *args: (capacity, None),
            set_dry_run=lambda _: None)
        scope = dict(
            select_pod_union_flash_policy=policy.select_pod_union_flash_policy,
            FUSED_MODES=('full', 'no-dispatch'),
            init_dist=lambda *_: (0, 64, group),
            deep_gemm=SimpleNamespace(_C=native, SymmBuffer=Buffer),
            dist=SimpleNamespace(barrier=lambda _: None, destroy_process_group=lambda: None),
            torch=SimpleNamespace(npu=SimpleNamespace(empty_cache=lambda: None)),
            groupby=groupby, MegaMoECase=Case, dist_print=lambda *args, **kwargs: None,
            benchmark=lambda case, *args, **kwargs: observed.append(
                (case.tokens, case.buffer.sync, kwargs["low_latency"])))
        exec(compile(ast.Module(body=[main], type_ignores=[]), 'test_mega_moe.py', 'exec'), scope)
        args = SimpleNamespace(
            comm_backend='hccl',
            num_processes=8, low_latency=True, combine_policy='auto', urma_ports='auto', profile_timer=False, timer_dir=None, op_mode='full',
            clock_align=False, skip_baseline=True, routing='uniform', rms_norm=False, rms_eps=None,
            out_dtype='bf16', skip_correctness=True, skip_prof=False, samples_dir=None,
            skip_baseline_timing=True, measure_timer=False,
            configs=[((5120, 2304), 384, 6, bs, 1, None, 10.0) for bs in (32, 64, 128, 256, 512, 1024)])
        scope['torch'].bf16 = object()
        with redirect_stdout(StringIO()):
            scope['test'](0, args)
        self.assertEqual(roots, [(None, 1024)])
        self.assertEqual(observed, [(bs, None, True) for bs in (32, 64, 128, 256, 512, 1024)])

    def test_explicit_urma_v0_does_not_enable_pod_union(self):
        for ep in (8, 16, 32, 64):
            for tokens in (0, 17, 32, 256, 512, 1024, 4096):
                selected = policy.select_pod_union_flash_policy(tokens, ep=ep, local_ranks=8,
                    hidden=5120, intermediate_hidden=2304, experts=384, topk=6, shared=1,
                    low_latency=True, force_urma_v0=True)
                self.assertTrue(selected.combine_urma)
                self.assertIsNone(selected.union_sync)

    def test_explicit_urma_v0_rejects_unsupported_calls(self):
        config = dict(ep=16, local_ranks=8, hidden=5120, intermediate_hidden=2304,
                      experts=384, topk=6, shared=1, low_latency=True, force_urma_v0=True)
        for changes, tokens in (({'ep': 4}, 32), ({'low_latency': False}, 32), ({}, 4097)):
            with self.subTest(changes=changes, tokens=tokens), self.assertRaises(ValueError):
                policy.select_pod_union_flash_policy(tokens, **(config | changes))


if __name__ == '__main__':
    unittest.main()
