"""Receive attribution, completion skew and partial-capture rejection without an NPU."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from megamoe_dispatch_recv_trace import export_recv_trace
from megamoe_tilexr_trace import export_trace


class Trace:
    def __init__(self, array): self.array = array
    def cpu(self): return self
    def numpy(self): return self.array


def capture(valid_m=128):
    data = np.zeros((96, 18, 8), dtype=np.int64)
    data[:, 0, :6] = (0, 0, 1000, 10000, 1, 0x44474D4D54524333)
    for core in range(32):
        rows = len(range(core, valid_m, 32))
        end = 6000 + core
        records = [(2000, 3000, 42, 0, 2, 17, 0),
                   (3100, 4000, 63, 0, 2, 0, core),
                   (5000, 5500, 64, 0, 0, 0, 0),
                   (5500, end, 65, 0, 0, 0, 0),
                   (1500, end + 100, 62, 0, 3, rows, valid_m)]
        data[3*core+2, 0, 0] = len(records)
        for index, record in enumerate(records, 1):
            data[3*core+2, index, :7] = record
    data[0, 0, 0] = 1
    data[0, 1, :7] = (1600, 7000, 7, 9, 0, 0, 0)
    return data


class ReceiveTraceTests(unittest.TestCase):
    def test_block_attribution_and_perfetto_clock_mapping(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'rank0007_dispatch_phase.npy'
            result = export_recv_trace(capture(), path, 7, dict(reference_cycle=1000, offset_cycles=200))
            summary = json.loads((path.parent / result['summary']).read_text())
            self.assertTrue(result['complete'])
            block = summary['blocks'][0]
            self.assertEqual(sum(row['rows'] for row in block['cores']), 128)
            self.assertEqual(block['latest_publish_submission_core'], 31)
            self.assertAlmostEqual(block['publish_submission_spread_us'], .031)
            local = block['cores'][0]
            self.assertEqual(local['inbox_wait_us'], 1.)
            self.assertEqual(local['copy_issue_us'], .9)
            self.assertEqual(local['payload_drain_us'], .5)
            self.assertEqual(local['publish_issue_us'], .5)
            self.assertEqual(local['other_us'], 1.7)
            self.assertEqual(block['gmm1_input_waits'], [dict(core=0, task=9, duration_us=5.4)])
            trace = json.loads((path.parent / result['perfetto']).read_text())
            copy = next(row for row in trace['traceEvents'] if row['name'] == 'DispatchRecvCopyIssue')
            self.assertEqual((copy['pid'], copy['ts'], copy['dur']), (7, 2.3, .9))
            self.assertEqual(copy['args'], dict(block=0, source_rank=2, source_slot=0, m_row=0))

    def test_overlap_is_not_added_twice_and_missing_cores_are_incomplete(self):
        data = capture()
        data[2, 2, :2] = (2500, 3500)  # Copy overlaps the wait envelope.
        data[95, 0, 0] = 0
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'partial.npy'
            result = export_recv_trace(data, path)
            self.assertFalse(result['complete'])
            local = json.loads((path.parent / result['summary']).read_text())['blocks'][0]['cores'][0]
            self.assertEqual(local['other_us'], 2.1)

    def test_bad_capture_never_produces_a_timing_report(self):
        for change in ('dropped', 'rows', 'timestamp', 'lane'):
            data = capture()
            if change == 'dropped': data[2, 0, 1] = 1
            elif change == 'rows': data[2, 5, 5] += 1
            elif change == 'timestamp': data[2, 2, 0] = 0
            else: data[0, 1, 2] = 63
            with self.subTest(change=change), TemporaryDirectory() as directory:
                with self.assertRaises(ValueError):
                    export_recv_trace(data, Path(directory) / 'invalid.npy')
                self.assertEqual(list(Path(directory).iterdir()), [])

    def test_new_phases_follow_dispatch_stage_exclusion(self):
        for event in (62, 63, 64, 65):
            data = capture()
            data[:, 0, 0] = 0
            data[2, 0, 0] = 1
            data[2, 1, 2] = event
            for mode in ('combine', 'no-dispatch', 'no-dispatch-combine'):
                with self.subTest(event=event, mode=mode), TemporaryDirectory() as directory:
                    with self.assertRaisesRegex(AssertionError, '被裁剪阶段'):
                        export_trace(Trace(data), Path(directory) / 'invalid.npy', mode)


if __name__ == '__main__':
    unittest.main()
