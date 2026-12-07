# Copyright (c) 2026, DeepGEMM Ascend contributors.
# 无 NPU 的来源校验与入口拒绝测试，防止静默运行错误后端或旧 kernel。
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from megamoe_tilexr import check_install


class TileXRContract(unittest.TestCase):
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

    def test_incompatible_options_fail_before_packaging_or_launch(self):
        runner = Path(__file__).resolve().parents[1] / 'scripts/run_megamoe_ep64.py'
        for extra in (['--timer', '1'], ['--clock-align', '1'], ['--op-mode', 'no-dispatch'],
                      ['--combine-policy', 'urma-v0'], ['--tilexr-domain', '0']):
            with self.subTest(extra=extra):
                result = subprocess.run([sys.executable, str(runner), '--comm-backend', 'tilexr', *extra],
                                        text=True, capture_output=True)
                self.assertEqual(result.returncode, 2)
                self.assertIn('TileXR', result.stderr)


if __name__ == '__main__':
    unittest.main()
