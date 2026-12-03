"""CPU checks for the candidate-only launcher audit and profiler sample selection."""

import contextlib
import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import run_dispatch_pair_ep64 as runner


class TestDispatchPairRun(unittest.TestCase):
    def test_requested_matrix(self):
        self.assertEqual(runner.MATRIX, (
            (32, "balanced"), (64, "balanced"), (96, "balanced"), (128, "balanced"),
            (256, "balanced"), (512, "balanced"), (1024, "balanced"), (1024, "skew"),
        ))

    def test_duration_filters_and_sorts(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "kernel_details.csv"
            with path.open("w", newline="") as stream:
                out = csv.writer(stream)
                out.writerow(("Name", "Task Start Time(us)", "Task Duration(us)"))
                out.writerow(("HcclAllReduce", -1, 999))
                out.writerows(("mega_moe_impl", i, i + 1) for i in reversed(range(20)))
            self.assertEqual(runner.durations(path.parent), list(range(1, 21)))
            with path.open("a") as stream:
                stream.write("mega_moe_impl,0,1\n")
            with self.assertRaisesRegex(RuntimeError, "unique"):
                runner.durations(path.parent)

    def test_full_archive_required_and_reports_only_observed_pairs(self):
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            runner.save(root / "manifest.json", {"commit": "candidate"})
            for bs, routing in runner.MATRIX:
                for rank in range(64):
                    case = root / "nodes" / f"node_{rank // 8}" / runner.case_name(bs, routing)
                    case.mkdir(parents=True, exist_ok=True)
                    prefix = case / f"rank{rank:04d}"
                    runner.save(Path(f"{prefix}_perf.json"), dict(rank=rank, bs=bs, routing=routing,
                        commit="candidate", timer=False, trace_round=31, warmup_output_matches_timer=True,
                        duration_us=[999] * 10 + [100 + rank] * 10, trace_events=97))
                    rows = 2 if routing == "skew" and rank == 1 else 1
                    runner.save(Path(f"{prefix}_timer.json"), dict(metadata={"timer_protocol": 4},
                        traceEvents=[{"ph": "X", "name": "KERNEL_TIMING", "pid": rank}] * 96 +
                        [{"ph": "X", "name": "AIV_DISPATCH_ISSUE_0", "pid": rank,
                          "args": {"dispatch_rows": rows}}]))
                    trace_csv = Path(f"{prefix}_timer.csv")
                    trace_csv.write_text("family,dispatch_rows\n" + "KERNEL_TIMING,\n" * 96 +
                                         f"AIV_DISPATCH_ISSUE,{rows}\n")
            result = runner.audit(root)
            self.assertEqual(result["bs32_balanced"]["rank_max_mean_us"], 163)
            self.assertFalse(result["bs1024_balanced"]["paired_path_observed"])
            self.assertEqual(result["bs1024_skew"]["tagged_dispatch_pairs"], 1)
            trace_csv.unlink()
            with self.assertRaises(FileNotFoundError):
                runner.audit(root)


if __name__ == "__main__":
    unittest.main()
