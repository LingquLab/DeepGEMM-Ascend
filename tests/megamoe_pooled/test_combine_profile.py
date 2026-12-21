# Copyright (c) 2026, DeepGEMM Ascend contributors.
"""Checks for three-mode profiling, epoch statistics and occupancy gates."""

import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import combine_occupancy as occupancy
import run_combine_profile as profile


class ProfileTests(unittest.TestCase):
    def test_build_modes(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(profile, "ROOT", Path(tmp)), \
                patch.object(profile.subprocess, "run") as run, \
                patch.dict(os.environ, COMBINE_SEND_WORKERS="6", COMBINE_SLICE_CHANNELS="1024"), \
                contextlib.redirect_stdout(io.StringIO()):
            for mode, trace in (("plain", "0"), ("light", "light"), ("full", "1")):
                folder = profile.directory(mode)
                folder.mkdir()
                for file in ("combine.o", "combine_distributed_host"):
                    (folder / file).write_text(mode)
                profile.build(mode)
                args, kwargs = run.call_args
                self.assertEqual(Path(args[0][-1]), folder)
                self.assertEqual(kwargs["env"]["COMBINE_TRACE"], trace)
                manifest = json.loads((folder / "build.json").read_text())
                self.assertEqual(manifest["mode"], mode)
                self.assertEqual(manifest["settings"], {"send_workers": 6, "slice_channels": 1024})
                self.assertEqual(manifest["hashes"], profile.hashes(folder))

    def test_filter_sort_trim(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            csv = folder / "op_summary_0.csv"
            csv.write_text("Op Name,Task Start Time(us),Task Duration(us)\n"
                           "pooled_combine_snapshot,4,12\nclock_gate,1,999\n"
                           "pooled_combine_snapshot_light,2,999\n"
                           "pooled_combine_snapshot,2,111\npooled_combine_snapshot,3,10\n")
            self.assertEqual(profile.durations(folder, "pooled_combine_snapshot", 3, 1), [10, 12])
            with self.assertRaises(ValueError):
                profile.durations(folder, "pooled_combine_snapshot", 4, 1)
            with csv.open("a") as stream:
                stream.write("pooled_combine_snapshot,3,12\n")
            with self.assertRaises(ValueError):
                profile.durations(folder, "pooled_combine_snapshot", 4, 1)

    def test_epoch_maximum_before_statistics(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / f"node{i}.json" for i in range(2)]
            for mode, config in profile.MODES.items():
                count = config["iterations"] - config["warmup"]
                for node, path in enumerate(paths):
                    samples = {str(r): [1.] * count for r in range(8 * node, 8 * node + 8)}
                    samples[str(node * 8)] = ([10., 1.] if not node else [1., 12.]) * (count // 2)
                    report = dict(node=node, master="192.0.2.1", port=29930,
                                  implementation=profile.IMPLEMENTATION, mode=mode,
                                  settings={}, hashes={"combine.o": "matching"},
                                  kernel=config["kernel"], iterations=config["iterations"], warmup=config["warmup"],
                                  samples_us=samples, monitor={"performance_valid": True})
                    path.write_text(json.dumps(report))
                result = profile.summarize(paths)
                self.assertEqual((result["p50_us"], result["p95_us"], result["mean_us"]), (11., 12., 11.))
                self.assertEqual((result["samples"], result["mode"]), (count, mode))
                with self.assertRaises(ValueError):
                    profile.summarize(paths[:1] * 2)
                for field, bad in (("monitor", {"performance_valid": False}), ("hashes", {}),
                                   ("samples_us", {"8": [1.] * count}), ("kernel", "clock_gate")):
                    changed = {**report, field: bad}
                    paths[1].write_text(json.dumps(changed))
                    with self.assertRaises(ValueError):
                        profile.summarize(paths)
                    paths[1].write_text(json.dumps(report))

    def test_monitored_run_and_foreign_pid_rejection(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(profile, "ROOT", Path(tmp)):
            folder = profile.directory("plain")
            folder.mkdir()
            for file in ("combine.o", "combine_distributed_host"):
                (folder / file).write_text(file)
            (folder / "build.json").write_text(json.dumps(dict(
                implementation=profile.IMPLEMENTATION, mode="plain", settings={}, hashes=profile.hashes(folder))))

            def run(opts, plan):
                for process in plan["processes"]:
                    csv = opts.log_dir / f"prof_{process['rank']}" / "op_summary_0.csv"
                    csv.write_text("Op Name,Task Start Time(us),Task Duration(us)\n" + "".join(
                        f"pooled_combine_snapshot,{i},10\n" for i in range(30)))
                return 0

            for foreign in (False, True):
                def watch(owner_pid, stop, records):
                    devices = [{"device": i, "state": "busy", "pids": [i + 10],
                                "pid_kinds": {str(i + 10): "foreign" if foreign and not i else "owned"}}
                               for i in range(8)]
                    records.append({"monotonic": 1., "devices": devices})
                    stop.wait()

                root = Path(tmp) / str(foreign)
                args = SimpleNamespace(mode="plain", port=29930, node_rank=0,
                                       master_addr="192.0.2.1", dry_run=False)
                with patch.object(profile.launcher, "run", side_effect=run), \
                        patch.object(occupancy, "wait_idle", return_value=[]), \
                        patch.object(occupancy, "watch_phase", side_effect=watch):
                    if foreign:
                        with self.assertRaisesRegex(RuntimeError, "occupancy"):
                            profile.run_phase(args, root)
                    else:
                        report = profile.run_phase(args, root)
                        self.assertEqual(len(report["samples_us"]), 8)
                        self.assertEqual(report["samples_us"]["0"], [10.] * 20)
                monitor = json.loads((root / "plain/occupancy.json").read_text())
                self.assertEqual(monitor["summary"]["performance_valid"], not foreign)

    def test_three_mode_commands(self):
        for node in (0, 1):
            for mode, (port, iterations, warmup) in {
                    "plain": (29930, 30, 10), "light": (29931, 13, 3), "full": (29932, 13, 3)}.items():
                result = subprocess.run([sys.executable, profile.__file__, "run", str(node), "192.0.2.1",
                                         "--mode", mode, "--dry-run"], check=True, text=True, capture_output=True)
                row = json.loads(result.stdout)
                self.assertEqual(row["mode"], mode)
                self.assertEqual(len(row["plan"]["processes"]), 8)
                argv = row["plan"]["processes"][0]["argv"]
                for value in (str(port), str(iterations), str(warmup), "each"):
                    self.assertIn(value, argv)


class OccupancyTests(unittest.TestCase):
    def test_probe_and_idle_gate(self):
        for output, state in (("NPU ID : 0\n", "idle"), ("Process id : 12\n", "busy"),
                              ("unrecognized output", "indeterminate")):
            with patch.object(occupancy.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout=output)):
                self.assertEqual(occupancy.probe_device(0)["state"], state)
        with patch.object(occupancy, "probe_device", side_effect=lambda device: dict(device=device, state="idle", pids=[])):
            self.assertEqual(len(occupancy.wait_idle(timeout=0)), 1)
        for state in ("busy", "indeterminate"):
            with patch.object(occupancy, "probe_device", side_effect=lambda device: dict(device=device, state=state, pids=[])):
                with self.assertRaises(RuntimeError):
                    occupancy.wait_idle(timeout=0)

    def test_pid_identity_and_unknown_observations(self):
        with patch.object(occupancy, "process_identity", side_effect=lambda pid: {10: (20, 100), 20: (1, 200)}[pid]):
            known = {}
            self.assertEqual(occupancy.owner_kind(10, 20, known), "owned")
            self.assertEqual(known, {10: 100})
        with patch.object(occupancy, "process_identity", return_value=(1, 101)):
            self.assertEqual(occupancy.owner_kind(10, 20, known), "foreign")
        devices = [{"device": i, "state": "indeterminate", "pids": [], "pid_kinds": {}} for i in range(8)]
        self.assertFalse(occupancy.watch_summary([{"monotonic": 1., "devices": devices}])["performance_valid"])


if __name__ == "__main__":
    unittest.main()
