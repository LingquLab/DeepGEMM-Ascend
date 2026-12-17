import csv
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('recv_block_analysis', Path(__file__).parent / 'recv_block_bench/analyze.py')
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


class ReceiveBenchmarkAnalysisTest(unittest.TestCase):
    def write_samples(self, directory, *, ready=1, publish=1000):
        path = directory / 'samples.csv'
        with path.open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(('sample', 'total_cycles', 'init_cycles', 'check_cycles', 'move_cycles',
                             'publish_cycles', 'rows', 'ready', 'progress'))
            for sample in range(3):
                writer.writerow((sample, 10000 + sample * 1000, 1000, 2000, 6000 + sample * 1000,
                                 publish, 8, ready, 256))
        return path

    def test_native_samples_and_relative_trace(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            path = self.write_samples(directory)
            raw = path.read_bytes()
            result = analysis.export(path, directory / 'analysis', 'optimized', 7, 'test-fixture', 3)
            self.assertEqual(path.read_bytes(), raw)
            self.assertEqual(result['stages_us']['total']['mean'], 11)
            self.assertEqual(result['stages_us']['total']['standard_deviation'], 1)
            self.assertAlmostEqual(result['stages_us']['total']['p95'], 11.9)
            self.assertAlmostEqual(result['stages_us']['total']['coefficient_of_variation'], 1 / 11)
            trace = json.loads((directory / 'analysis/trace.json').read_text())
            blocks = [x for x in trace['traceEvents'] if x['name'] == 'complete_recv_block']
            self.assertEqual([x['args']['duration_us'] for x in blocks], [10, 11, 12])
            self.assertTrue(all(x['ts'] == 0 and x['tid'] == 0 for x in blocks))
            self.assertEqual(len({x['pid'] for x in blocks}), 3)
            self.assertFalse(result['metadata']['communication_wait_included'])
            self.assertEqual(result['metadata']['measured_core'], 0)

    def test_failed_readiness_cannot_be_exported(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            with self.assertRaises(AssertionError):
                analysis.export(self.write_samples(directory, ready=0), directory / 'out', 'baseline', 7, 'test', 3)
            self.assertFalse((directory / 'out/trace.json').exists())

    def test_missing_samples_and_inconsistent_envelopes_fail(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            with self.assertRaises(AssertionError):
                analysis.export(self.write_samples(directory), directory / 'out', 'baseline', 7, 'test', 4)
            with self.assertRaises(AssertionError):
                analysis.export(self.write_samples(directory, publish=2000), directory / 'out', 'baseline', 7, 'test', 3)


if __name__ == '__main__':
    unittest.main()
