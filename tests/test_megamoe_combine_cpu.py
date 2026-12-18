# Copyright (c) 2026, DeepGEMM Ascend contributors.
"""功能：用合成 timer 行检查 Combine 首末事件包络、事件名称和无效记录的拒绝条件。
调用关系：由 unittest 运行，直接加载 mega/timer.py；无需 Torch 或 NPU。
"""

import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('combine_timer',
    Path(__file__).resolve().parents[1] / 'deep_gemm/mega/timer.py')
timer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(timer)


class CombineTests(unittest.TestCase):
    def test_envelope_uses_first_issue_and_final_output_completion(self):
        rows = [[timer.TIMER_PROTOCOL_VERSION, 1000, 8000, 7000, 7500, 3, 2000, 4000, 2, 4100, 6000, 2, 1500, 2200],
                [timer.TIMER_PROTOCOL_VERSION, 1100, 8100, 7600, 8000, 2, 1900, 4200, 1, 4300, 6500, 0, 0, 0]]
        result = timer.summarize_combine_rows(rows, 7)
        self.assertEqual(result['rank'], 7)
        self.assertEqual(result['combine_envelope_us'], 6.1)
        self.assertEqual(result['families']['AIV_COMBINE_BLOCK'],
                         dict(active_lanes=2, events=5, span_us=2.3))
        self.assertEqual(result['families']['AIV_REDUCE_ISSUE']['span_us'], 2.4)

    def test_combine_collect_families_match_native_counter_names(self):
        self.assertTrue(set(timer.COMBINE_FAMILIES).issubset(timer.DYNAMIC_NAMES))

    def test_incomplete_or_overflowed_native_timers_are_rejected(self):
        for row in ([0, 1000, 8000, 7000, 7500, 1, 2000, 4000, 0, 0, 0, 0, 0, 0],
                    [timer.TIMER_PROTOCOL_VERSION, 1000, 8000, 7000, 7500, 9000, 2000, 4000, 0, 0, 0, 0, 0, 0],
                    [timer.TIMER_PROTOCOL_VERSION, 1000, 8000, 7000, 8500, 1, 2000, 4000, 0, 0, 0, 0, 0, 0],
                    [timer.TIMER_PROTOCOL_VERSION, 1000, 8000, 7000, 7500, 0, 0, 0, 0, 0, 0, 0, 0, 0]):
            with self.subTest(row=row), self.assertRaises(ValueError):
                timer.summarize_combine_rows([row])


if __name__ == '__main__':
    unittest.main()
