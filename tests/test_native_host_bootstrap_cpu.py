"""Native Host控制的二进制协议与不调用HCCL测试算子的契约。"""
from pathlib import Path
import struct
import subprocess
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from megamoe_tilexr_control import NativeHostControl, RankInfo, initialize_native_group
from megamoe_domains import NativeDomain


class PeerStore:
    def __init__(self, peer):
        self.peer, self.local = peer, {}

    def set(self, key, value):
        self.local[key] = value.encode() if isinstance(value, str) else value

    def wait(self, keys, timeout):
        pass

    def get(self, key):
        if key in self.local:
            return self.local[key]
        return str(len(self.peer)).encode() if key.endswith('/size') else self.peer

    def multi_get(self, keys):
        return [self.get(key) for key in keys]


class NativeHostBootstrapTest(unittest.TestCase):
    def test_native_host_cli_reaches_resource_checks(self):
        runner=Path(__file__).resolve().parents[1]/'scripts/run_megamoe_ep64.py'
        result=subprocess.run([sys.executable,str(runner),'--comm-backend','hccl','--native-control','host',
            '--dispatch-urma-write','--combine-policy','urma-v0','--urma-ports','6','--op-mode','full',
            '--LL','1','--timer','1','--clock-align','1','--hosts','same-node','same-node'],capture_output=True,text=True)
        self.assertEqual(result.returncode,2)
        self.assertIn('check host list',result.stderr)

    def test_binary_exchange_preserves_zero_and_non_utf8_bytes(self):
        control = NativeHostControl(RankInfo(0, 2), PeerStore(b'\xff\x00'))
        self.assertEqual(control.gather_bytes(b'\x00\xfe'), b'\x00\xfe\xff\x00')
        control.store.peer = struct.pack('<q', -7)
        self.assertEqual(control.gather_ints((42,)), [[42], [-7]])

    def test_mismatched_byte_widths_are_rejected(self):
        control = NativeHostControl(RankInfo(0, 2), PeerStore(b'wrong-width'))
        with self.assertRaisesRegex(ValueError, 'byte widths'):
            control.gather_bytes(b'xx')

    def test_finish_keeps_server_until_all_client_work_is_done(self):
        for rank in (0, 1):
            store = SimpleNamespace(set=Mock(), wait=Mock())
            NativeHostControl(RankInfo(rank, 2), store).finish()
            store.set.assert_called_once_with(f'deepgemm-native-host/finished/{rank}', '1')
            self.assertEqual(store.wait.call_count, int(rank == 0))

    def modules(self, version=1):
        torch = ModuleType('torch'); torch.__path__ = []
        dist = ModuleType('torch.distributed'); torch.distributed = dist
        torch.device = lambda _: 'npu'
        torch.npu = SimpleNamespace(synchronize=Mock())
        forbidden = Mock(side_effect=AssertionError('HCCL test operator was called'))
        dist.all_reduce = dist.all_gather = dist.barrier = forbidden
        group = SimpleNamespace(rank=lambda: 0, size=lambda: 16,
            _get_backend=lambda _: SimpleNamespace(get_hccl_comm_name=Mock(return_value='native-comm')))
        dist.new_group = Mock(return_value=group)
        dist.group = SimpleNamespace(WORLD=group)
        dist.init_process_group = Mock()
        dist.TCPStore = Mock(return_value=PeerStore(struct.pack('<q', 0)))
        deep_gemm = ModuleType('deep_gemm'); deep_gemm.__path__ = []
        handle = SimpleNamespace(buffer=SimpleNamespace(zero_=Mock()),
            dispatch_urma_info={'endpoint_widths': [6], 'queue_count': 15, 'bootstrap_backend': 'host'},
            combine_urma_info={'endpoint_widths': [6], 'queue_count': 32, 'bootstrap_backend': 'host'},
            prepare_combine_urma=Mock())
        native = deep_gemm._C = SimpleNamespace(_native_host_bootstrap_version=version,
            _clock_align_mailbox_bytes=512, SymmBuffer=Mock(return_value=handle),
            _native_clock_mailboxes=Mock(return_value=object()))
        clock_module = ModuleType('deep_gemm.mega.clock_align');clock_module.ClockAlign=Mock()
        modules = {'torch': torch, 'torch.distributed': dist, 'deep_gemm': deep_gemm,
                   'deep_gemm.mega.clock_align': clock_module}
        return modules, group, dist, native, handle, clock_module, forbidden

    def test_group_initialization_uses_explicit_host_store(self):
        modules, group, dist, native, handle, clock, forbidden = self.modules()
        with patch.dict(sys.modules, modules):
            created, control = initialize_native_group(0, 16, 'localhost', 12345, host_control=True)
        self.assertIs(created, group)
        self.assertEqual(control.backend, 'native-host-bootstrap')
        self.assertIs(dist.init_process_group.call_args.kwargs['store'], control.store)
        self.assertIs(dist.TCPStore.call_args.kwargs['use_libuv'], False)
        forbidden.assert_not_called()

    def test_native_domain_keeps_native_owner_and_host_queue_bootstrap(self):
        for combine in (False, True):
            with self.subTest(combine=combine):
                modules, group, dist, native, handle, clock, forbidden = self.modules()
                control = SimpleNamespace(backend='native-host-bootstrap', barrier=Mock(),
                    gather_bytes=Mock(), gather_ints=Mock())
                with patch.dict(sys.modules, modules), patch('megamoe_domains.workspace_layout',
                        return_value=(1024, Mock(), Mock(), 1024)):
                    domain = NativeDomain(group, Path('/unused'), Path('/unused'),
                        (384, 32, 6, 5120, 2304, 1), 40, combine,
                        hccl_group=group, dispatch_urma=True, urma_ports='6',
                        clock_align=True, host_control=control)
                    self.assertIs(domain.handle, handle)
                    self.assertIs(native.SymmBuffer.call_args.kwargs['host_all_gather'], control.gather_bytes)
                    if combine:
                        self.assertIs(handle.prepare_combine_urma.call_args.kwargs['host_all_gather'], control.gather_bytes)
                    self.assertIs(clock.ClockAlign.call_args.kwargs['host_all_gather'], control.gather_ints)
                    self.assertEqual(clock.ClockAlign.call_args.kwargs['control_backend'], 'native-host-bootstrap')
                    native._native_clock_mailboxes.assert_called_once_with(handle, 1024, 16 * 512)
                    domain.close()
                forbidden.assert_not_called()

    def test_initialization_failure_releases_group_and_preserves_first_error(self):
        modules, group, dist, native, handle, clock, forbidden = self.modules()
        group._get_backend = Mock(side_effect=RuntimeError('native init failed'))
        dist.is_initialized = Mock(return_value=True)
        dist.destroy_process_group = Mock(side_effect=RuntimeError('cleanup failed'))
        with patch.dict(sys.modules, modules):
            with self.assertRaisesRegex(RuntimeError, 'native init failed') as raised:
                initialize_native_group(0, 16, 'localhost', 12345, host_control=True)
        dist.destroy_process_group.assert_called_once_with()
        self.assertIn('cleanup failed', raised.exception.__notes__[0])
        forbidden.assert_not_called()

    def test_old_host_extension_is_rejected_before_group_creation(self):
        modules, group, dist, native, handle, clock, forbidden = self.modules(version=0)
        with patch.dict(sys.modules, modules):
            with self.assertRaisesRegex(RuntimeError, 'Host扩展'):
                NativeDomain(group, Path('/unused'), Path('/unused'), (), 40, False,
                             host_control=SimpleNamespace())
        dist.new_group.assert_not_called()


if __name__ == '__main__':
    unittest.main()
