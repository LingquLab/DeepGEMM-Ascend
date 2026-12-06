"""检查准备输入按expert分别补齐，且拒绝被ring覆盖的路由。"""
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('no_dispatch',
    Path(__file__).resolve().parents[1] / 'deep_gemm/mega/no_dispatch.py')
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)


class NoDispatchTests(unittest.TestCase):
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
