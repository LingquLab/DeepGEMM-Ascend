# Copyright (c) 2026, DeepGEMM Ascend contributors.
# 无 NPU 的来源校验与入口拒绝测试，防止静默运行错误后端或旧 kernel。
import hashlib
import importlib.util
import importlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from types import ModuleType

from megamoe_tilexr import check_install, verify_dispatch_modes, dispatch_combine_policy, validate_topology, tilexr_combine_port_policy


class TileXRContract(unittest.TestCase):
    def test_dispatch_and_combine_transport_defaults(self):
        import argparse
        from megamoe_tilexr import resolve_dispatch_transport
        parser = argparse.ArgumentParser()
        for world in (8, 16, 32, 64, 128):
            args = SimpleNamespace(comm_backend='tilexr', dispatch_urma_write=None,
                                   intra_node_transport='urma', intra_node_combine_transport=None,
                                   combine_policy='auto')
            fast = resolve_dispatch_transport(args, world, parser)
            self.assertEqual(fast, world in (16, 32, 64))
            self.assertEqual(args.dispatch_urma_write, fast)
            self.assertEqual(args.intra_node_combine_transport, 'mte' if fast else None)
        for dispatch in ('urma', 'mte'):
            for combine in ('urma', 'mte'):
                args.intra_node_transport = dispatch
                args.intra_node_combine_transport = combine
                args.dispatch_urma_write = True
                self.assertTrue(resolve_dispatch_transport(args, 32, parser))
                self.assertEqual((args.intra_node_transport, args.intra_node_combine_transport), (dispatch, combine))

    def test_dispatch_default_experts(self):
        from megamoe_tilexr import default_experts
        self.assertEqual(default_experts(32, 'tilexr', True), 192)
        for world, backend, urma in [(64, 'tilexr', True), (16, 'tilexr', True),
                                     (32, 'hccl', True), (32, 'tilexr', False)]:
            self.assertEqual(default_experts(world, backend, urma), 384)

    def test_combine_port_policy_preserves_lane_counts_and_explicit_override(self):
        for world, ports, mode, six, two in ((16,'auto',6,48,0),(16,'6',6,48,0),(16,'6+2',8,40,8),
                                            (32,'auto',8,56,8),(32,'6',6,64,0),(32,'6+2',8,56,8),
                                            (64,'auto',8,88,8),(64,'6',6,96,0),(64,'6+2',8,88,8)):
            with self.subTest(world=world,ports=ports):
                policy=tilexr_combine_port_policy(world,ports)
                self.assertEqual((policy['port_mode'],policy['six_port_qps'],policy['two_port_qps']),(mode,six,two))
                self.assertEqual(policy['qp_count'],six+two)
        for world, ports in ((8,'auto'),(24,'auto'),(128,'auto'),(16,'2')):
            with self.assertRaises(ValueError):tilexr_combine_port_policy(world,ports)

    def test_fast_dispatch_defaults_and_mte_control(self):
        args = SimpleNamespace(comm_backend='tilexr', dispatch_urma_write=True,
                               num_processes=8, low_latency=True, combine_policy='auto')
        for world in (16, 32, 64):
            for bs in (32, 64, 128, 256, 512, 1024):
                config = ((5120, 2304), 192 if world == 32 else 384, 6, bs, 1, None, 10)
                args.combine_policy = 'auto'
                self.assertTrue(dispatch_combine_policy(args, config, world))
                args.combine_policy = 'mte'
                self.assertFalse(dispatch_combine_policy(args, config, world))
                policy = tilexr_combine_port_policy(world, 'auto', fast_dispatch=True)
                self.assertEqual((policy['six_port_qps'], policy['two_port_qps']), (world + 24, 8))

    def test_old_host_extension_is_rejected_before_creating_a_domain(self):
        from megamoe_tilexr_dispatch import DispatchDomain
        group=SimpleNamespace(size=lambda:16)
        with patch.dict(sys.modules,{'deep_gemm':SimpleNamespace(_C=SimpleNamespace()),'torch':SimpleNamespace()}):
            with self.assertRaisesRegex(RuntimeError,'重建'):
                DispatchDomain(group,Path('/missing'),Path('/missing'),(),60,True)
            with self.assertRaisesRegex(RuntimeError, 'fast-WQE'):
                DispatchDomain(group,Path('/missing'),Path('/missing'),(),60,False)

    def test_comparison_rejects_unmatched_transport_configuration(self):
        args=SimpleNamespace(hosts=['node0','node1'],num_processes=8,num_tokens=[32],low_latency=True,
            comm_backend='tilexr',combine_policy='urma-v0',urma_ports='6',op_mode='full',tilexr_rounds=3)
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            for rank in range(16):
                node=root/f'node{rank//8:02d}';node.mkdir(exist_ok=True)
                transport=dict(tilexr_combine_port_policy(16,'6'),completion_policy='batch-ordered-cqe-sq-frontier',protocol_version=2)
                row=dict(rank=rank,world_size=16,tokens_per_rank=32,op_mode='full',rounds=3,
                    cleanup_completed=True,validation_control='tilexr-bootstrap',dispatch='tilexr-mte',
                    combine='tilexr-urma-v0',finite_output='PASS',repeated_output='PASS',expert_counts='PASS',
                    mte_combine_reference='PASS',transport_info=transport,clock_align=False)
                (node/f'rank{rank:04d}_tilexr_dispatch.json').write_text(json.dumps([row]))
            verify_dispatch_modes(args,root)
            file=root/'node00/rank0000_tilexr_dispatch.json';[row]=json.loads(file.read_text())
            row['transport_info']['six_port_qps']=16
            file.write_text(json.dumps([row]))
            with self.assertRaisesRegex(RuntimeError,'端口或完成协议'):
                verify_dispatch_modes(args,root)

    def test_default_ep32_rejects_fullmesh_combine_and_old_host(self):
        args = SimpleNamespace(hosts=['a', 'b', 'c', 'd'], num_processes=8, num_tokens=[32],
                               low_latency=True, comm_backend='tilexr', dispatch_urma_write=True,
                               combine_policy='auto', op_mode='full', tilexr_rounds=3)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rank in range(32):
                node = root / f'node{rank // 8:02d}'
                node.mkdir(exist_ok=True)
                transport = dict(tilexr_combine_port_policy(32, fast_dispatch=True),
                                 intra_node_transport='urma', intra_node_combine_transport='mte',
                                 fullmesh_connected=7, fullmesh_mask=255 ^ (1 << (rank % 8)),
                                 dispatch_qp_begin=32, dispatch_qp_end=63, fast_wqe_version=4,
                                 completion_policy='batch-ordered-cqe-sq-frontier', protocol_version=2)
                row = dict(rank=rank, world_size=32, tokens_per_rank=32, op_mode='full', rounds=3,
                           cleanup_completed=True, validation_control='tilexr-bootstrap',
                           dispatch='tilexr-udma-write', combine='tilexr-urma-v0', finite_output='PASS',
                           repeated_output='PASS', expert_counts='PASS', mte_combine_reference='PASS',
                           transport_info=transport, clock_align=False)
                path = node / f'rank{rank:04d}_tilexr_dispatch.json'
                path.write_text(json.dumps([row]))
            verify_dispatch_modes(args, root)
            for key, value in [('intra_node_combine_transport', 'urma'), ('fast_wqe_version', 3)]:
                row['transport_info'] = dict(transport, **{key: value})
                path.write_text(json.dumps([row]))
                with self.assertRaisesRegex(RuntimeError, '端口或完成协议'):
                    verify_dispatch_modes(args, root)

    def test_explicit_ports_reach_resource_checks_for_both_dispatch_paths(self):
        runner=Path(__file__).resolve().parents[1]/'scripts/run_megamoe_ep64.py'
        for dispatch in (['--no-dispatch-urma-write'],['--dispatch-urma-write']):
            for ports in ('6','6+2'):
                result=subprocess.run([sys.executable,str(runner),'--comm-backend','tilexr',*dispatch,
                    '--combine-policy','urma-v0','--urma-ports',ports,'--op-mode','full','--LL','1',
                    '--tilexr-source',str(runner.parent.resolve()),'--tilexr-install',str(runner.parent.resolve()),
                    '--hosts','same-node','same-node'],text=True,capture_output=True)
                self.assertEqual(result.returncode,2)
                self.assertIn('check host list',result.stderr)

    def test_supported_topologies_and_transport_are_checked_before_domain_init(self):
        for world, urma in ((8, False), (16, False), (16, True), (32, False), (32, True),
                            (64, False), (64, True), (128, False)):
            with self.subTest(world=world, urma=urma):
                validate_topology(world, 8, urma)
        for world, local_ranks, urma in ((8, 8, True), (24, 8, False), (16, 4, False),
                                        (0, 8, False), (1, 8, False), (256, 8, False), (128, 8, True)):
            with self.subTest(world=world, local_ranks=local_ranks, urma=urma):
                with self.assertRaises(ValueError):
                    validate_topology(world, local_ranks, urma)

    def test_host_reference_exchange_uses_exact_byte_length(self):
        import ctypes as ct
        from megamoe_tilexr_control import TileXRHostControl
        class Gather:
            def __call__(self, comm, send, size, received, timeout):
                payload = send.raw[:size] * 2
                ct.memmove(received, payload, len(payload))
                return 0
        domain = SimpleNamespace(library=SimpleNamespace(TileXRCommHostAllGatherTimeout=Gather()),
                                 comm=ct.c_void_p(11), group=SimpleNamespace(size=lambda: 2))
        control = TileXRHostControl(domain)
        self.assertEqual(control.gather_bytes(b'\0\xff\x01'), b'\0\xff\x01\0\xff\x01')

    def test_clock_host_gather_preserves_signed_values_and_domain_lifetime(self):
        import ctypes as ct
        import struct
        from megamoe_tilexr_control import clock_host_all_gather
        class Gather:
            status = 0
            calls = 0
            def __call__(self, comm, send, size, received, timeout):
                self.calls += 1
                self_values = list(struct.unpack('<' + 'q' * (size // 8), send.raw[:size]))
                self.last = (comm.value, size, timeout)
                values = self_values + [value + 1 for value in self_values]
                encoded = struct.pack('<' + 'q' * len(values), *values)
                ct.memmove(received, encoded, len(encoded))
                return self.status
        for symbol in ('TileXRCommHostAllGatherTimeout', '_Z30TileXRCommHostAllGatherTimeoutPvPKvmS_j'):
            with self.subTest(symbol=symbol):
                function = Gather()
                domain = SimpleNamespace(library=SimpleNamespace(**{symbol: function}),
                                         comm=ct.c_void_p(11), group=SimpleNamespace(size=lambda: 2))
                gather = clock_host_all_gather(domain)
                self.assertEqual(gather((2**48, -7)), [[2**48, -7], [2**48 + 1, -6]])
                self.assertEqual(function.last, (11, 16, 180000))
                function.status = 9
                with self.assertRaisesRegex(RuntimeError, '9'):
                    gather((1,))
                domain.comm = ct.c_void_p()
                with self.assertRaisesRegex(RuntimeError, '已关闭'):
                    gather((1,))
                self.assertEqual(function.calls, 2)
        with self.assertRaisesRegex(RuntimeError, '缺少'):
            clock_host_all_gather(SimpleNamespace(library=SimpleNamespace()))

    def test_clock_host_gather_does_not_enter_default_store(self):
        package = ModuleType('clock_host_unit_pkg')
        package.__path__ = [str(Path(__file__).resolve().parents[1] / 'deep_gemm/mega')]
        fake_torch = ModuleType('torch')
        fake_torch.__path__ = []
        fake_dist = ModuleType('torch.distributed')
        fake_torch.distributed = fake_dist
        with patch.dict(sys.modules, {'clock_host_unit_pkg': package, 'torch': fake_torch,
                                      'torch.distributed': fake_dist}):
            cls = importlib.import_module('clock_host_unit_pkg.clock_align').ClockAlign
            clock = cls.__new__(cls)
            clock.cpu_control = True
            clock.host_all_gather = lambda values: [list(values), [3, 4]]
            self.assertEqual(clock._gather((1, 2)), [[1, 2], [3, 4]])

    def test_borrowed_clock_requires_explicit_host_control(self):
        root = Path(__file__).resolve().parents[1] / 'deep_gemm'
        package = ModuleType('clock_control_unit_pkg')
        package.__path__ = [str(root)]
        package._C = SimpleNamespace()
        mega = ModuleType('clock_control_unit_pkg.mega')
        mega.__path__ = [str(root / 'mega')]
        fake_torch = ModuleType('torch')
        fake_torch.device = lambda *args: None
        fake_torch.npu = SimpleNamespace(current_device=lambda: 0)
        with patch.dict(sys.modules, {'clock_control_unit_pkg': package, 'clock_control_unit_pkg.mega': mega,
                                      'torch': fake_torch}):
            cls = importlib.import_module('clock_control_unit_pkg.mega.clock_align').ClockAlign
            with self.assertRaisesRegex(ValueError, 'Host all-gather'):
                cls(SimpleNamespace(rank=lambda: 0, size=lambda: 2), 200000, mailboxes=object())

    def test_cleanup_failure_keeps_the_primary_error(self):
        from megamoe_domains import close_after_error
        class Domain:
            def close(self):
                raise RuntimeError('cleanup failed')
        domain = Domain()
        primary = ValueError('launch failed')
        close_after_error(domain, primary)
        self.assertIs(primary.resources, domain)
        self.assertIn('cleanup failed', primary.__notes__[0])

    def test_parallel_controllers_do_not_share_a_remote_stage_name(self):
        import os
        runner = Path(__file__).resolve().parents[1] / 'scripts/run_megamoe_ep64.py'
        spec = importlib.util.spec_from_file_location('tilexr_runner_cpu', runner)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            argv = [str(runner), '--comm-backend', 'tilexr', '--dispatch-urma-write',
                    '--hosts', 'node0', 'node1', '--num-tokens', '32',
                    '--tilexr-source', str(root), '--tilexr-install', str(root)]
            previous = Path.cwd()
            names = []
            try:
                with patch.object(sys, 'argv', argv), patch.object(module.time, 'strftime', return_value='01011234'), \
                        patch.object(module.signal, 'signal'), patch.object(module, 'prepare_code', return_value=root), \
                        patch.object(module, 'launch'), patch.object(module, 'verify'), \
                        patch.dict(os.environ, {'MEGAMOE_EP64_RESTRICTED_SSH': '0'}):
                    for name in ('controller0', 'controller1'):
                        cwd = root / name
                        cwd.mkdir()
                        os.chdir(cwd)
                        module.main()
                        names.append(next(cwd.glob('megamoe*')).name)
            finally:
                os.chdir(previous)
            self.assertNotEqual(names[0], names[1])

    def test_auto_uses_the_original_shape_policy_and_never_forces_urma_v0(self):
        args = SimpleNamespace(num_processes=8, low_latency=True, combine_policy='auto')
        for tokens in (32, 64, 128, 256, 512, 1024):
            config = ((5120, 2304), 384, 6, tokens, 1, None, 10)
            self.assertFalse(dispatch_combine_policy(args, config, 16))
        config = ((5120, 2304), 384, 6, 256, 1, None, 10)
        self.assertTrue(dispatch_combine_policy(args, config, 64))
        with self.assertRaisesRegex(ValueError, 'POD Union/V5'):
            dispatch_combine_policy(args, ((5120, 2304), 384, 6, 512, 1, None, 10), 64)
        args.combine_policy = 'urma-v0'
        self.assertTrue(dispatch_combine_policy(args, config, 16))
    def test_dispatch_tail_uses_physical_lane_and_records_tied_sources(self):
        import numpy as np
        from megamoe_tilexr_trace import _dispatch_tail
        array = np.zeros((96, 5, 8), dtype=np.int64)
        for c in range(32):
            lane = array[3*c + 2]
            lane[0, 0] = 3
            lane[1, :5] = (10, 15, 42, 3, (c + 1) % 32)
            lane[2, :5] = (16, 16, 79, 3, (c + 1) % 32)
            lane[3, :4] = (20, 25 + min(30, c), 10, 3)
        array[0, 0, 0] = 1
        array[0, 1, :5] = (2, 60, 60, 9, 3)
        tail, = _dispatch_tail(array)
        self.assertEqual(tail['last'], [dict(core=30, sources=[31], inbox_cycles=5),
                                        dict(core=31, sources=[0], inbox_cycles=5)])
        self.assertEqual(tail['sync_gap_cycles'], {'1': 30, '16': 15, '28': 3, '31': 0})
        self.assertEqual(tail['max_input_wait_cycles'], 58)

    def test_phase_trace_rejects_events_from_an_excluded_stage(self):
        import numpy as np
        from megamoe_tilexr_trace import export_trace
        class Trace:
            def __init__(self, array): self.array = array
            def cpu(self): return self
            def numpy(self): return self.array
        array = np.zeros((2, 6, 8), dtype=np.int64)
        array[:, 0, :6] = (1, 0, 100, 200, 1, 0x44474D4D54524333)
        array[:, 1, :3] = (110, 120, 13)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            record = export_trace(Trace(array), root / 'combine.npy', 'combine')
            self.assertTrue(record['complete'])
            self.assertEqual(record['stage_exclusion'], 'PASS')
            for event in (*range(62, 70), 78, 79):
                array[:, 1, 2] = event
                result = export_trace(Trace(array), root / f'{event}.npy', 'dispatch')
                self.assertIn(str(event), result['event_names'])
                with self.assertRaisesRegex(AssertionError, '被裁剪阶段'):
                    export_trace(Trace(array), root / 'invalid.npy', 'no-dispatch')
            for mode in ('dispatch', 'combine', 'dispatch-combine'):
                for event in (4, 5, 6, 7, 8, 11, 12, 18, 19, 21, 22, 24, 48, 49, 50, 51, 60):
                    with self.subTest(mode=mode, event=event):
                        array[:, 1, 2] = event
                        with self.assertRaisesRegex(AssertionError, '被裁剪阶段'):
                            export_trace(Trace(array), root / 'invalid.npy', mode)
                for event in (20, 23):
                    array[:, 1, 2] = event
                    export_trace(Trace(array), root / f'{mode}-{event}.npy', mode)
            for event in (7, 60):
                array[:, 1, 2] = event
                export_trace(Trace(array), root / f'no-dispatch-{event}.npy', 'no-dispatch')

    def test_mode_results_cannot_claim_a_different_stage_or_skip_a_rank(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(comm_backend='tilexr', hosts=['node0', 'node1'], num_processes=1, num_tokens=[32],
                                   tilexr_rounds=3, op_mode='dispatch', combine_policy='mte', low_latency=True)
            for rank in range(2):
                folder = root / f'node{rank:02d}'
                folder.mkdir()
                record = dict(rank=rank, world_size=2, tokens_per_rank=32, op_mode='dispatch',
                              rounds=3, cleanup_completed=True, correctness='PASS', dispatch='tilexr-udma-write', combine='mte',
                              validation_control='tilexr-bootstrap', samples=[
                                  dict(op_mode='dispatch', executed_stages=['dispatch'], correctness='PASS', duration_us=1)
                                  for _ in range(3)])
                (folder / f'rank{rank:04d}_tilexr_dispatch.json').write_text(json.dumps([record]))
            verify_dispatch_modes(args, root)
            target = root / 'node01/rank0001_tilexr_dispatch.json'
            records = json.loads(target.read_text())
            records[0]['validation_control'] = 'gloo'
            target.write_text(json.dumps(records))
            with self.assertRaisesRegex(RuntimeError, '来源不一致'):
                verify_dispatch_modes(args, root)
            records[0]['validation_control'] = 'tilexr-bootstrap'
            records[0]['samples'][0]['executed_stages'] = ['dispatch', 'gmm']
            target.write_text(json.dumps(records))
            with self.assertRaisesRegex(RuntimeError, '阶段校验失败'):
                verify_dispatch_modes(args, root)
            target.unlink()
            with self.assertRaises(FileNotFoundError):
                verify_dispatch_modes(args, root)

    def test_source_config_and_binary_must_all_match(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            include = root / 'source/deep_gemm/include'
            include.mkdir(parents=True)
            header = include / 'kernel.hpp'
            header.write_bytes(b'candidate')
            digest = hashlib.sha256(b'kernel.hpp\0candidate').hexdigest()
            kernels = root / 'install/lib64/tilexr/kernels'
            kernels.mkdir(parents=True)
            binary = kernels / 'kernel.o'
            binary.write_bytes(b'elf')
            config = {'num_ranks': 16}
            manifest = {'upstream': {'include_sha256': digest}, 'variants': [
                {'config': config, 'file_name': binary.name,
                 'sha256': hashlib.sha256(binary.read_bytes()).hexdigest()}]}
            (kernels / 'mega_moe_manifest.json').write_text(json.dumps(manifest))
            check_install(root / 'source', root / 'install', [config])
            with self.assertRaisesRegex(RuntimeError, '未安装'):
                check_install(root / 'source', root / 'install', [{'num_ranks': 8}])
            binary.write_bytes(b'changed')
            with self.assertRaisesRegex(RuntimeError, 'ELF'):
                check_install(root / 'source', root / 'install', [config])
            header.write_bytes(b'changed')
            with self.assertRaisesRegex(RuntimeError, 'include'):
                check_install(root / 'source', root / 'install', [config])

    def test_requested_phase_trace_cannot_be_missing_or_dropped(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            node = root / 'node00'
            node.mkdir()
            args = SimpleNamespace(comm_backend='tilexr', hosts=['node0'], num_processes=1, num_tokens=[32], tilexr_rounds=1,
                                   op_mode='dispatch', combine_policy='mte', low_latency=True, dispatch_phase_trace=True,
                                   dispatch_urma_write=True)
            trace = dict(op_mode='dispatch', stage_exclusion='PASS', complete=True, dropped=0,
                         lanes=96, records=1, file='rank0000_dispatch_phase.npy', source='urma_device_phase')
            record = dict(rank=0, world_size=1, tokens_per_rank=32, op_mode='dispatch', rounds=1,
                          cleanup_completed=True, correctness='PASS', dispatch='tilexr-udma-write', combine='mte', phase_trace=trace,
                          validation_control='tilexr-bootstrap', samples=[
                              dict(op_mode='dispatch', executed_stages=['dispatch'], correctness='PASS', duration_us=1)])
            path = node / 'rank0000_tilexr_dispatch.json'
            path.write_text(json.dumps([record]))
            with self.assertRaisesRegex(RuntimeError, 'phase trace'):
                verify_dispatch_modes(args, root)
            destination = node / 'phase-trace/case000_bs32' / trace['file']
            destination.parent.mkdir(parents=True)
            destination.write_bytes(b'raw-trace')
            destination.with_suffix('.json').write_text(json.dumps(trace))
            verify_dispatch_modes(args, root)
            trace.update(dropped=1, complete=False)
            path.write_text(json.dumps([record]))
            destination.with_suffix('.json').write_text(json.dumps(trace))
            with self.assertRaisesRegex(RuntimeError, 'phase trace'):
                verify_dispatch_modes(args, root)

    def test_incompatible_options_fail_before_packaging_or_launch(self):
        runner = Path(__file__).resolve().parents[1] / 'scripts/run_megamoe_ep64.py'
        for extra in (['--timer', '1'], ['--clock-align', '1'], ['--op-mode', 'no-dispatch'],
                      ['--combine-policy', 'urma-v0'], ['--tilexr-domain', '0']):
            with self.subTest(extra=extra):
                result = subprocess.run([sys.executable, str(runner), '--comm-backend', 'tilexr', *extra],
                                        text=True, capture_output=True)
                self.assertEqual(result.returncode, 2)
                self.assertIn('TileXR', result.stderr)

    def test_seven_modes_accept_mte_and_urma_phase_before_resource_checks(self):
        runner = Path(__file__).resolve().parents[1] / 'scripts/run_megamoe_ep64.py'
        for mode in ('full', 'dispatch', 'combine', 'no-combine', 'no-dispatch', 'dispatch-combine', 'no-dispatch-combine'):
            for dispatch, policy in ((['--no-dispatch-urma-write'], 'mte'), (['--no-dispatch-urma-write'], 'urma-v0'), ([], 'urma-v0')):
                with self.subTest(mode=mode, dispatch=dispatch, policy=policy):
                    result = subprocess.run([sys.executable, str(runner), '--comm-backend', 'tilexr',
                        *dispatch, '--combine-policy', policy, '--op-mode', mode, '--timer', '1', '--clock-align', '1',
                        '--measure-timer', '--dispatch-phase-trace', '--num-tokens', '32',
                        '--tilexr-source', str(runner.parent.resolve()), '--tilexr-install', str(runner.parent.resolve()),
                        '--hosts', 'same-node', 'same-node'], text=True, capture_output=True)
                    self.assertEqual(result.returncode, 2)
                    self.assertIn('check host list', result.stderr)

    def test_native_phase_preserves_cycles_names_and_stage_exclusion(self):
        import numpy as np
        from test_megamoe_timer_cpu import Raw, timer
        from megamoe_tilexr_trace import export_native_trace, export_native_events
        raw = Raw()
        raw.event(2, 'AIV_COMBINE_WAIT', 2000, 3000)
        raw.event(2, 'AIV_SWIGLU_ISSUE', 3200, 3300)
        # 公共收尾即使仅GMM也存在；不能当作Combine通信。
        raw.data[2 * timer.COUNTERS_PER_CORE + timer.FIXED_NAMES.index('AIV_OUTPUT_SYNC') * 2] = 4000
        raw.data[2 * timer.COUNTERS_PER_CORE + timer.FIXED_NAMES.index('AIV_OUTPUT_SYNC') * 2 + 1] = 5000
        with patch.dict(sys.modules, {'deep_gemm.mega.timer': timer}), TemporaryDirectory() as tmp:
            root = Path(tmp)
            record = export_native_trace(raw, root / 'gmm.npy', 'no-dispatch-combine',
                                         clock_alignment={'offset_cycles': 20, 'reference_cycle': 1000})
            array = np.load(root / 'gmm.npy', allow_pickle=False)
            self.assertEqual(record['source'], 'native_gm_timer_projection')
            self.assertEqual(record['records'], 99)
            self.assertEqual(record['aligned_clock_coordinates'], 'rank0')
            self.assertEqual(list(array[2, 2, :2]), [4000, 5000])
            self.assertEqual(record, json.loads((root / 'gmm.json').read_text()))
            wait_only = Raw()
            wait_only.event(2, 'AIV_COMBINE_WAIT', 2000, 3000)
            with self.assertRaisesRegex(AssertionError, 'AIV_COMBINE_WAIT'):
                export_native_trace(wait_only, root / 'not-gmm.npy', 'combine')
            raw.event(2, 'AIV_COMBINE_ISSUE', 3500, 3700)
            with self.assertRaisesRegex(AssertionError, '被裁剪阶段'):
                export_native_trace(raw, root / 'bad.npy', 'no-dispatch-combine')
            raw.event(2, 'AIV_COMBINE_ISSUE', 3500, 3700, count=timer.MAX_DYNAMIC_ITER + 1)
            with self.assertRaisesRegex(ValueError, 'capacity'):
                export_native_trace(raw, root / 'overflow.npy', 'full')
            events = timer.decode(Raw())
            events += [(0, 0, 'AIV1', 'AIV_SWIGLU_ISSUE', i, 2000, 3000, None, None)
                       for i in range(5000)]
            large = export_native_events(events, root / 'large.npy', 'no-dispatch-combine')
            self.assertEqual(large['capacity'], 5001)
            self.assertEqual(large['records'], 5096)
            self.assertTrue(large['complete'])


if __name__ == '__main__':
    unittest.main()
