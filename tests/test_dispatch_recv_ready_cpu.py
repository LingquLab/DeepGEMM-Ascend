import ctypes as ct
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from megamoe_dispatch_recv_ready import Args, export_timings, make_case, owned_rows


class ReadyReceiveTests(unittest.TestCase):
    def test_source_order_keeps_each_expert_source_run_contiguous_and_preserves_routes(self):
        cases = ([[17, 0, 0], [0, 1, 0], [5, 2, 0], [2, 0, 0]],
                 [[257, 1], [1, 17], [0, 0], [17, 0]],
                 [[129], [129], [129], [129]])
        for counts in cases:
            with self.subTest(counts=counts):
                source_case = make_case(counts, hidden=512, row_order='source')
                legacy_case = make_case(counts, hidden=512, row_order='legacy')
                rows = [tuple(map(int, source_case['mapping'][b, m, :3]))
                        for b, valid in enumerate(source_case['valid_rows']) for m in range(int(valid))]
                matrix = np.asarray(counts)
                chunks = (matrix + 15) // 16
                prefixes = chunks.cumsum(axis=1) - chunks
                expected = [(s, slot, int(prefixes[s, e])) for e in range(matrix.shape[1])
                            for s in range(matrix.shape[0]) for slot in range(int(matrix[s, e]))]
                self.assertEqual(rows, expected)
                # Compare complete payloads and Combine destinations by source route,
                # independent of where either row order places that route.
                def routes(case):
                    return {tuple(map(int, case['mapping'][b, m, :3])):
                            (case['expected_x'][b, m].tobytes(), case['expected_sf'][b, m].tobytes(),
                             int(case['expected_weights'][b, m]), int(case['expected_metadata'][b, m]))
                            for b, valid in enumerate(case['valid_rows']) for m in range(int(valid))}
                self.assertEqual(routes(source_case), routes(legacy_case))

    def test_m_blocks_match_expert_cursor_fraction_distribution(self):
        case = make_case([[257], [1], [0], [17]], hidden=512, row_order='source')
        self.assertEqual(case['valid_rows'].tolist(), [144, 131])
        self.assertEqual(case['mapping'][0, 143, :2].tolist(), [0, 143])
        self.assertEqual(case['mapping'][1, 0, :2].tolist(), [0, 144])
        self.assertEqual(case['mapping'][1, 113, :2].tolist(), [1, 0])
        self.assertEqual(case['mapping'][1, 114, :2].tolist(), [3, 0])

    def test_packet_tails_and_row_permutation_cover_each_route_once(self):
        for counts in (np.full((16, 2), 17), np.array([[17, 0], [0, 1], [5, 2], [2, 0]])):
            with self.subTest(counts=counts.tolist()):
                case = make_case(counts)
                chunks = (counts + 15)//16
                prefixes = chunks.cumsum(axis=1)-chunks
                expected = {(s*case['packets']+int(prefixes[s, e])+slot//16, slot % 16)
                            for s, e in np.ndindex(counts.shape) for slot in range(int(counts[s, e]))}
                actual = []
                for block, valid in enumerate(case['valid_rows']):
                    for m in range(int(valid)):
                        source, slot, prefix, _ = map(int, case['mapping'][block, m])
                        packet = source*case['packets']+prefix+slot//16
                        actual.append((packet, slot % 16))
                        # Independent payload pattern check, not just a comparison with the same gather.
                        expert = next(e for e in range(counts.shape[1])
                                      if prefixes[source, e] == prefix and counts[source, e] > slot)
                        seed = source*17+expert*31+slot*7
                        self.assertEqual(int(case['expected_x'][block, m, 13]), (13+seed) % 256)
                        self.assertEqual(int(case['expected_sf'][block, m, 11]), (11+seed*3) % 256)
                    self.assertTrue(np.all(case['expected_x'][block, valid:] == 0xa5))
                    self.assertTrue(np.all(case['expected_metadata'][block, valid:] == 0xdeadbeef))
                self.assertEqual(len(actual), int(counts.sum()))
                self.assertEqual(set(actual), expected)
                self.assertEqual(len(actual), len(set(actual)))
                self.assertEqual(case['packet_bytes'], 84480)
                self.assertEqual(case['sf_stride'], 160)
                # Expert 0's final packet has one valid row; unused X slots retain the poison.
                if np.all(counts == 17):
                    self.assertTrue(np.all(case['inbox'][1, 5120:16*5120] == 0xcd))

    def test_short_block_keeps_all_32_publishers_but_only_one_copy_owner(self):
        case = make_case([[0], [1]])
        self.assertEqual(case['valid_rows'].tolist(), [1])
        self.assertEqual([len(range(c, 1, 32)) for c in range(32)], [1]+[0]*31)
        self.assertEqual(tuple(case['mapping'][0, 0, :2]), (1, 0))
        self.assertEqual(ct.sizeof(Args), 88)
        self.assertEqual(Args.blocks.offset, 72)

    def test_invalid_shapes_and_counts_are_rejected_on_cpu(self):
        for counts in ([], [[0]], [[-1]], [[1.5]], [[4097]], [[1]]*3):
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                make_case(counts)
        for hidden in (0, 256, 513, 16896):
            with self.assertRaises(ValueError): make_case([[1]], hidden)

    def test_trace_split_uses_consecutive_boundaries(self):
        stamps = np.tile(np.array([1000, 3000, 3500, 4000]), (1, 32, 1))
        with TemporaryDirectory() as directory:
            blocks = export_timings(stamps, [1], Path(directory))
            local = blocks[0]['cores'][0]
            self.assertEqual(local['RecvCopyIssue_us'], 2)
            self.assertEqual(local['RecvPayloadDrain_us'], .5)
            self.assertEqual(local['RecvPublishIssue_us'], .5)
            self.assertEqual(blocks[0]['cores'][1]['rows'], 0)
            events = json.loads((Path(directory)/'receive.perfetto.json').read_text())['traceEvents']
            copy = next(e for e in events if e['name'] == 'RecvCopyIssue')
            self.assertEqual((copy['ts'], copy['dur']), (0, 2))
        stamps[0, 0, 2] = 2000
        with TemporaryDirectory() as directory, self.assertRaises(ValueError):
            export_timings(stamps, [1], Path(directory))

    def test_ddr_and_mte3_split_retains_the_total_drain(self):
        stamps = np.tile(np.array([1000, 3000, 3200, 3500, 4000]), (1, 32, 1))
        with TemporaryDirectory() as directory:
            blocks = export_timings(stamps, [256], Path(directory))
            core = blocks[0]['cores'][13]
            self.assertEqual(core['RecvDdrBarrier_us'], .2)
            self.assertEqual(core['RecvMte3Sync_us'], .3)
            self.assertEqual(core['RecvDdrBarrier_us'] + core['RecvMte3Sync_us'], .5)
            trace = json.loads((Path(directory)/'receive.perfetto.json').read_text())
            self.assertEqual(sum(row.get('ph') == 'X' for row in trace['traceEvents']), 128)

    def test_contiguous_task_ownership_covers_full_and_tail_blocks(self):
        for valid in (1, 3, 16, 24, 128, 255, 256):
            for owner in (1, 4, 8):
                assigned = [row for core in range(32) for row in owned_rows(valid, core, owner)]
                self.assertEqual(sorted(assigned), list(range(valid)))
        self.assertEqual(owned_rows(256, 13, 8), list(range(104, 112)))
        self.assertEqual(owned_rows(256, 13), [13, 45, 77, 109, 141, 173, 205, 237])

    def test_batch_trace_reports_actual_copy_groups_and_rejects_lost_rows(self):
        stamps = np.tile(np.array([1000, 3000, 3200, 3500, 4000, 8, 1, 8]), (1, 32, 1))
        with TemporaryDirectory() as directory:
            blocks = export_timings(stamps, [256], Path(directory), owner_rows=8)
            core = blocks[0]['cores'][13]
            self.assertEqual((core['rows'], core['copy_groups'], core['batched_rows']), (8, 1, 8))
        stamps[0, 13, 5] = 7
        with TemporaryDirectory() as directory, self.assertRaisesRegex(ValueError, 'work counters'):
            export_timings(stamps, [256], Path(directory), owner_rows=8)


if __name__ == '__main__':
    unittest.main()
