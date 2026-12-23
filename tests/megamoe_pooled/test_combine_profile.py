# Copyright (c) 2026, DeepGEMM Ascend contributors.
"""Checks for D7 and V8 profiling, epoch statistics and occupancy gates."""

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
import combine_timeline
import run_combine_profile as profile


class ProfileTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, COMBINE_SEND_WORKERS="0", COMBINE_SLICE_CHANNELS="0",
                         COMBINE_INTRA_URMA="0", COMBINE_QP_PORTS="auto")
        env.start()
        self.addCleanup(env.stop)

    def test_build_modes(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(profile, "ROOT", Path(tmp)), \
                patch.object(profile.subprocess, "run") as run, \
                patch.dict(os.environ, COMBINE_SEND_WORKERS="6", COMBINE_SLICE_CHANNELS="1024"), \
                contextlib.redirect_stdout(io.StringIO()):
            for mode, trace in (("plain", "0"), ("light", "light"), ("full", "1"),
                                ("d7", "d7"), ("d7-token", "d7-token")):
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

    def test_i5_build_and_setup(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(profile, "ROOT", Path(tmp)), \
                patch.object(profile.subprocess, "run"), contextlib.redirect_stdout(io.StringIO()):
            folder = profile.directory("plain")
            folder.mkdir()
            for file in ("combine.o", "combine_distributed_host"):
                (folder / file).write_text("I5")
            profile.build("plain")
            manifest = json.loads((folder / "build.json").read_text())
            self.assertNotIn("i5", manifest["settings"])
            self.assertEqual(profile.kernel_name("d7-token", manifest["settings"]),
                             "pooled_combine_snapshot_d7_token")
            log = folder / "rank_0.log"
            line = "COMBINE_PEER_SETUP rank=0 epoch=1 bytes=10280 setup_host_us=321.5\n"
            log.write_text(line)
            self.assertEqual(profile.setup_host_us(Path(tmp), 0), 321.5)
            log.write_text(line * 2)
            with self.assertRaises(ValueError):
                profile.setup_host_us(Path(tmp), 0)

    def test_i5_measurements(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / f"node{i}.json" for i in range(2)]
            for node, path in enumerate(paths):
                ranks = range(8 * node, 8 * node + 8)
                report = dict(node=node, master="192.0.2.1", port=29930,
                              implementation=profile.IMPLEMENTATION, mode="plain",
                              settings={"send_workers": 10}, hashes={"combine.o": "matching"},
                              kernel="pooled_combine_snapshot", iterations=30, warmup=10,
                              first_us={str(r): 20. + r for r in ranks},
                              setup_device_us={str(r): 50. + r for r in ranks},
                              setup_host_us={str(r): 200. + r for r in ranks},
                              samples_us={str(r): [10.] * 20 for r in ranks}, monitor={"performance_valid": True})
                path.write_text(json.dumps(report))
            result = profile.summarize(paths)
            self.assertEqual([result[k] for k in ("p50_us", "first_us", "setup_device_us", "setup_host_us")],
                             [10., 35., 65., 215.])
            del report["setup_device_us"]["9"]
            paths[1].write_text(json.dumps(report))
            with self.assertRaises(ValueError):
                profile.summarize(paths)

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
            for mode in ("plain", "light", "full"):
                config = profile.MODES[mode]
                count = config["iterations"] - config["warmup"]
                for node, path in enumerate(paths):
                    samples = {str(r): [1.] * count for r in range(8 * node, 8 * node + 8)}
                    samples[str(node * 8)] = ([10., 1.] if not node else [1., 12.]) * (count // 2)
                    report = dict(node=node, master="192.0.2.1", port=29930,
                                  implementation=profile.IMPLEMENTATION, mode=mode,
                                  settings={}, hashes={"combine.o": "matching"},
                                  kernel=config["kernel"], iterations=config["iterations"], warmup=config["warmup"],
                                  first_us={str(r): 10. for r in range(8 * node, 8 * node + 8)},
                                  setup_host_us={str(r): 20. for r in range(8 * node, 8 * node + 8)},
                                  setup_device_us={str(r): 5. for r in range(8 * node, 8 * node + 8)},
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
                    rank = process["rank"]
                    csv = opts.log_dir / f"prof_{rank}" / "op_summary_0.csv"
                    csv.write_text("Op Name,Task Start Time(us),Task Duration(us)\n"
                                   "pooled_combine_prepare_peers,0,5\n" + "".join(
                        f"pooled_combine_snapshot,{i + 1},10\n" for i in range(30)))
                    log = opts.log_dir / f"trace_{rank}" / f"rank_{rank}.log"
                    log.parent.mkdir(parents=True, exist_ok=True)
                    log.write_text(f"COMBINE_PEER_SETUP rank={rank} epoch=1 bytes=10280 setup_host_us=20\n")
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

    def test_d7_correlates_ready_and_clock_by_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "logs"
            path.mkdir()
            for rank in range(16):
                lines = [f"COMBINE_CLOCK rank={rank} epoch=1 reference=1 offset={rank * 10} error=2"]
                for worker in range(16):
                    peer = (rank + 8) % 16
                    mask = sum(1 << dst for dst in range(worker, 16, 10) if dst // 8 == peer // 8)
                    batches = [dict(ready_mask=mask, copy_begin=90, copy_done=95, db_begin=98,
                                    db_end=100, first_poll=101, cqe=102)] if mask else []
                    if worker < 10:
                        batches.insert(0, dict(index=0, ready_mask=0, first_built=7, last_built=11,
                                               copy_begin=14, copy_done=16, db_begin=17, db_end=18,
                                               first_poll=19, cqe=22))
                    row = dict(rank=rank, epoch=1, worker=worker, ticks=[1, 5, 6, 70, 110, 150, 210, 0, 230],
                               config_loaded=2, io_built=3, peers_done=4, all_data_done=80,
                               batch_count=len(batches), batches=batches, observed=[130] * 16,
                               reduce_tokens=42, reduce_emit=175, output_done=180, input_done=170)
                    lines.append("COMBINE_D7 " + json.dumps(row))
                (path / f"rank_{rank}.log").write_text("\n".join(lines))
            reports = [dict(settings={"send_workers": 10}, mode="d7-token", iterations=1, warmup=0,
                            samples_us={str(i): [i + 1] for i in ranks},
                            timeline=combine_timeline.collect(Path(tmp), ranks, 0, 1))
                       for ranks in (range(8), range(8, 16))]
            result = combine_timeline.summarize(reports)
            self.assertEqual(result["critical"][0]["slowest_rank"], 15)
            stats = result["intervals_us"]
            self.assertEqual(stats["send.init_to_first_wqe"]["mean"], .002)
            self.assertEqual(stats["remote.last_data_db_to_all_ready"]["min"], -.038)
            self.assertEqual(stats["remote.ready_db_to_seen"]["min"], -0.120)
            self.assertEqual(stats["remote.ready_db_to_seen"]["count"], 16 * 6 * 8)
            self.assertEqual(stats["reduce.ready_to_first_output"]["mean"], .05)
            reports[0]["timeline"][0]["workers"][0]["batches"].clear()
            with self.assertRaisesRegex(ValueError, "Ready doorbell"):
                combine_timeline.summarize(reports)
            with (path / "rank_0.log").open("a") as stream:
                stream.write("\n" + lines[-1])
            with self.assertRaises(ValueError):
                combine_timeline.collect(Path(tmp), [0], 0, 1)

    def test_mode_commands(self):
        for node in (0, 1):
            for mode, (port, iterations, warmup) in {
                    "plain": (29930, 30, 10), "light": (29931, 13, 3), "full": (29932, 13, 3),
                    "d7": (29933, 13, 3), "d7-token": (29934, 13, 3)}.items():
                result = subprocess.run([sys.executable, profile.__file__, "run", str(node), "192.0.2.1",
                                         "--mode", mode, "--dry-run"], check=True, text=True, capture_output=True)
                row = json.loads(result.stdout)
                self.assertEqual(row["mode"], mode)
                self.assertEqual(len(row["plan"]["processes"]), 8)
                argv = row["plan"]["processes"][0]["argv"]
                for value in (str(port), str(iterations), str(warmup), "each"):
                    self.assertIn(value, argv)
        # EP32 BS1024 TopK6 6 local experts dry-run (--intra-urma 1 and --qp-ports six)
        res32 = subprocess.run([sys.executable, profile.__file__, "run", "3", "192.0.2.1",
                                "--nnodes", "4", "--tokens", "1024", "--topk", "6",
                                "--local-experts", "6", "--mode", "d7", "--intra-urma", "1",
                                "--qp-ports", "six", "--dry-run"],
                               check=True, text=True, capture_output=True)
        row32 = json.loads(res32.stdout)
        self.assertEqual(row32["plan"]["world_size"], 32)
        self.assertEqual(row32["plan"]["intra_urma"], 1)
        self.assertEqual(row32["plan"]["qp_ports"], "six")
        argv32 = row32["plan"]["processes"][0]["argv"]
        for opt, val in (("--nnodes", "4"), ("--tokens", "1024"), ("--topk", "6"),
                         ("--local-experts", "6"), ("--intra-urma", "1"), ("--qp-ports", "six")):
            self.assertEqual(argv32[argv32.index(opt) + 1], val)

    def test_d7_intra_urma_correlates_same_node_peers(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "logs"
            path.mkdir()
            for rank in range(16):
                lines = [f"COMBINE_CLOCK rank={rank} epoch=1 reference=1 offset={rank * 10} error=2"]
                for worker in range(16):
                    mask = sum(1 << dst for dst in range(worker, 16, 8) if dst != rank) if worker < 8 else 0
                    batches = [dict(ready_mask=mask, copy_begin=90, copy_done=95, db_begin=98,
                                    db_end=100, first_poll=101, cqe=102)] if mask else []
                    if worker < 8:
                        batches.insert(0, dict(index=0, ready_mask=0, first_built=7, last_built=11,
                                               copy_begin=14, copy_done=16, db_begin=17, db_end=18,
                                               first_poll=19, cqe=22))
                    row = dict(rank=rank, epoch=1, worker=worker, ticks=[1, 5, 6, 70, 110, 150, 210 if worker else 0, 0, 230],
                               config_loaded=2, io_built=3, peers_done=4, all_data_done=80,
                               batch_count=len(batches), batches=batches, observed=[130] * 16,
                               reduce_tokens=0 if not worker else 42, reduce_emit=175, output_done=180, input_done=170)
                    lines.append("COMBINE_D7 " + json.dumps(row))
                (path / f"rank_{rank}.log").write_text("\n".join(lines))
            reports = [dict(settings={"send_workers": 8}, intra_urma=1, mode="d7", iterations=1, warmup=0,
                            samples_us={str(i): [i + 1] for i in ranks},
                            timeline=combine_timeline.collect(Path(tmp), ranks, 0, 1))
                       for ranks in (range(8), range(8, 16))]
            result = combine_timeline.summarize(reports)
            # Every rank correlates 15 non-self peers (including 7 same-node peers) across 8 dedicated reducers.
            self.assertEqual(result["intervals_us"]["remote.ready_db_to_seen"]["count"], 16 * 8 * 15)

    def test_full_timeline_summary_and_port_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "logs"
            path.mkdir()
            for rank in range(32):
                lines = [f"COMBINE_CLOCK rank={rank} epoch=1 reference=1 offset={rank * 5} error=2"]
                for worker in range(16):
                    sending = worker < 8
                    slot = (worker + rank) % 8
                    # Give 2-port workers (slot >= 6) a 20-tick longer CQE tail to verify split reporting.
                    cqe_tick = 260 if slot < 6 else 280
                    stamps = {str(p): 290 for p in range(worker, 32, 8)} if sending else {}
                    row = dict(
                        rank=rank, epoch=1, worker=worker,
                        ticks=[10, 20, 25, 285, 310, 320, 380 if worker else 0, 0, 390],
                        reduce_tokens=0 if not worker else 64,
                        progress=dict(last_data_wqe_tick=80 if sending else 0,
                                      last_data_cqe_tick=cqe_tick if sending else 0),
                        diagnostics=dict(config_loaded_tick=13, io_built_tick=15, peers_done_tick=18,
                                         first_data_wqe_tick=30 if sending else 0),
                        ready_submit_ticks=stamps,
                        ready_observed_ticks=[] if sending else [315] * 32,
                    )
                    lines.append("COMBINE_TRACE " + json.dumps(row))
                (path / f"rank_{rank}.log").write_text("\n".join(lines))
            reports = [dict(settings={"send_workers": 8}, intra_urma=0, qp_ports="auto", mode="full",
                            iterations=1, warmup=0, samples_us={str(i): [i + 1] for i in ranks},
                            full_timeline=combine_timeline.collect_full(Path(tmp), ranks, 0, 1))
                       for ranks in (range(0, 8), range(8, 16), range(16, 24), range(24, 32))]
            result = combine_timeline.summarize_full(reports)
            stats = result["intervals_us"]
            self.assertEqual(stats["send.db_span"]["p50"], .05)
            self.assertEqual(stats["send.entry_to_last_db"]["p50"], .07)
            self.assertEqual(stats["send.six_port_last_db_to_cqe"]["p50"], .18)
            self.assertEqual(stats["send.two_port_last_db_to_cqe"]["p50"], .20)
            self.assertEqual(stats["send.six_port_entry_to_last_cqe"]["count"], 32 * 6)
            self.assertEqual(stats["send.two_port_entry_to_last_cqe"]["count"], 32 * 2)
            self.assertEqual(stats["remote.ready_db_to_seen"]["count"], 32 * 8 * 24)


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
