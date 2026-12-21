# Copyright (c) 2026, DeepGEMM Ascend contributors.
"""功能：检查分步测试的对齐位置、event 顺序、逐轮重置及集群结果的拒绝条件。
调用关系：由 unittest 运行，以替身调用 StepRunner、通信 case 和 controller 校验函数；
无需 Torch 或 NPU。
"""

from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from megamoe_steps import ALIGN_MODES, StepRunner

NAMES = ['dispatch', 'routed-linear1', 'routed-swiglu', 'routed-linear2',
         'shared-linear1', 'shared-swiglu', 'shared-linear2', 'combine']
EXPECTED = {'dispatch': ['dispatch'], 'combine': ['combine'],
            'dispatch-combine': ['dispatch', 'combine'], 'at-first': ['dispatch']}


class Clock:
    def __init__(self):
        self.aligned = []

    @contextmanager
    def launch(self, name):
        def before():
            self.aligned.append(name)
        yield {'reference_cycle': 100, 'release_skew_cycles': 2}, before


class StepTests(unittest.TestCase):
    def test_communication_modes_keep_preparation_outside_step_measurement(self):
        from megamoe_communication import CommunicationCase
        for mode, expected in (
                ('dispatch', ['dispatch']), ('combine', ['combine']),
                ('dispatch-combine', ['dispatch', 'prepare', 'combine'])):
            with self.subTest(mode=mode):
                events = []
                fresh = object()
                class Case:
                    latest = None
                    def dispatch(self):
                        events.append('dispatch')
                        return fresh
                    def prepare_combine(self):
                        self.assert_fresh()
                        events.append('prepare')
                    def assert_fresh(self):
                        if self.latest is not fresh:
                            raise AssertionError('新 handle 必须对应新 dispatch 的 payload')
                    def combine(self):
                        events.append('combine')
                        return 'combined'
                runner = StepRunner()
                case = Case()
                output = CommunicationCase.run(case, mode, runner)
                self.assertEqual(events, expected)
                self.assertEqual([row['step'] for row in runner.finish()], [x for x in expected if x != 'prepare'])
                self.assertEqual(output, None if mode == 'dispatch' else 'combined')

    def test_alignment_targets_and_per_iteration_reset(self):
        for mode in ALIGN_MODES:
            with self.subTest(mode=mode):
                clock = Clock()
                runner = StepRunner(clock, mode)
                calls = []
                for _ in range(2):
                    runner.begin()
                    for name in NAMES:
                        self.assertEqual(runner.run(name, lambda value: calls.append(value) or value, name), name)
                    self.assertEqual([x['step'] for x in runner.finish()], NAMES)
                self.assertEqual(clock.aligned, EXPECTED[mode] * 2)
                self.assertEqual(calls, NAMES * 2)

    def test_clock_off_never_aligns_and_missing_targets_do_not_fallback(self):
        for mode in ALIGN_MODES:
            runner = StepRunner(None, mode)
            for name in NAMES:
                runner.run(name, lambda: None)
            self.assertTrue(all(row['clock_alignment'] is None for row in runner.finish()))
        clock = Clock()
        StepRunner(clock, 'combine').run('dispatch', lambda: None)
        self.assertEqual(clock.aligned, [])
        StepRunner(clock, 'at-first').run('combine', lambda: None)
        self.assertEqual(clock.aligned, ['combine'])

    def test_clock_callback_precedes_start_event_and_step(self):
        events = []
        class Event:
            def record(self):
                events.append('event')
            def elapsed_time(self, end):
                return .025
        class OrderedClock:
            @contextmanager
            def launch(self, name):
                yield {}, lambda: events.append('align')
        runner = StepRunner(OrderedClock(), event_factory=Event)
        runner.run('dispatch', lambda: events.append('dispatch'))
        self.assertEqual(events, ['align', 'event', 'dispatch', 'event'])
        self.assertEqual(runner.finish()[0]['duration_us'], 25)

    def test_step_verification_rejects_wrong_alignment_and_rank_reference(self):
        path = Path(__file__).resolve().parents[1] / 'scripts/run_megamoe_ep64.py'
        spec = importlib.util.spec_from_file_location('step_cluster_runner', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for enabled in (0, 1):
            for mode in ALIGN_MODES:
                with self.subTest(enabled=enabled, mode=mode), TemporaryDirectory() as directory:
                    output = Path(directory)
                    folder = output / 'node00/case001_bs32_shared1'
                    folder.mkdir(parents=True)
                    args = SimpleNamespace(hosts=['node0'], num_processes=2, num_tokens=[32],
                        op_mode='baseline', align_mode=mode, clock_align=enabled)
                    records = []
                    for rank in range(2):
                        samples = []
                        for iteration in range(1, 31):
                            steps = [dict(step=name, duration_us=10. + rank,
                                clock_alignment=dict(reference_cycle=1000 + iteration,
                                    release_skew_cycles=1) if enabled and name in EXPECTED[mode] else None)
                                for name in NAMES]
                            samples.append(dict(iteration=iteration, steps=steps,
                                                selected_step_sum_us=sum(x['duration_us'] for x in steps)))
                        data = dict(rank=rank, world_size=2, op_mode='baseline', align_mode=mode,
                            clock_align=bool(enabled), timing='npu_stream_event', tokens_per_rank=32,
                            warmups=10, measured=30, samples=samples)
                        records.append(data)
                        (folder / f'rank{rank:04d}_steps.json').write_text(json.dumps(data))
                    module.verify_steps(args, output)
                    result = json.loads((output / 'step_distributions.json').read_text())[0]
                    self.assertEqual(result['steps']['dispatch']['rank_range_us']['p50'], 1.)
                    second = records[1]
                    if enabled:
                        step = next(x for x in second['samples'][0]['steps'] if x['clock_alignment'])
                        step['clock_alignment']['reference_cycle'] += 1
                    else:
                        second['samples'][0]['steps'][0]['clock_alignment'] = {'reference_cycle': 1}
                    (folder / 'rank0001_steps.json').write_text(json.dumps(second))
                    with self.assertRaisesRegex(RuntimeError, 'clock'):
                        module.verify_steps(args, output)


if __name__ == '__main__':
    unittest.main()
