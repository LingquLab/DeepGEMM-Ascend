"""功能：模拟原生 Domain 初始化，检查 buffer 清零后 prime 写入的 Combine sentinel 得以保留。
调用关系：由 unittest 运行，用替身替换 Torch、HCCL 和 _C，执行 megamoe_domains 的构造路径。
"""
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('domains', Path(__file__).with_name('megamoe_domains.py'))
domains = importlib.util.module_from_spec(spec)
spec.loader.exec_module(domains)


class DomainInitTests(unittest.TestCase):
    def test_native_domain_keeps_primed_combine_sentinel(self):
        buffer = SimpleNamespace(sentinel=123)
        buffer.zero_ = lambda: setattr(buffer, 'sentinel', 0)
        handle = SimpleNamespace(buffer=buffer)
        group = SimpleNamespace(size=lambda: 8, rank=lambda: 0,
            _get_backend=lambda _: SimpleNamespace(get_hccl_comm_name=lambda _: 'sample'))
        torch = ModuleType('torch')
        torch.__path__ = []
        torch.int32 = object()
        torch.ones = lambda *args, **kwargs: object()
        torch.device = lambda _: 'npu'
        torch.npu = SimpleNamespace(synchronize=lambda: None)
        dist = ModuleType('torch.distributed')
        dist.all_reduce = lambda *args, **kwargs: None
        torch.distributed = dist
        modules = {'torch': torch, 'torch.distributed': dist,
            'deep_gemm': SimpleNamespace(_C=SimpleNamespace(SymmBuffer=lambda *args: handle)),
            'megamoe_tilexr_control': SimpleNamespace(NativeControl=lambda _: SimpleNamespace(barrier=lambda: None))}
        layout = (128, None, lambda _: setattr(buffer, 'sentinel', -1), 32)
        with patch.dict(sys.modules, modules), patch.object(domains, 'workspace_layout', return_value=layout):
            domain = domains.NativeDomain(group, None, None, (384,32,6,5120,2304,1), 1, False, hccl_group=group)
            self.assertEqual(domain.buffer.sentinel, -1)


if __name__ == '__main__':
    unittest.main()
