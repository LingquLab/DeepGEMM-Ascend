#!/usr/bin/env python3
# Copyright (c) 2026, DeepGEMM Ascend contributors.
"""Unit tests for the full 5-pool distributed launcher (EP8 / EP32 / EP64)."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import run_full5_distributed as launcher


class Full5LauncherTest(unittest.TestCase):
    def test_gmm2_fifo(self):
        for flags in (0, 1393):
            args = launcher.parse_args(["--tokens", "1024", "--split32", "1", "--gmm2-fifo", "1",
                                        "--w-pace-flags", str(flags)])
            for proc in launcher.launch_plan(args)["processes"]:
                argv = proc["argv"]
                self.assertEqual(int(argv[argv.index("--w-pace-flags") + 1]), flags | 8192)
        self.assertEqual(launcher.parse_args([]).w_pace_flags, 0)

    def test_wsg_mte2(self):
        args = launcher.parse_args(["--wsg-unified", "1", "--wsg-mte2", "1"])
        for proc in launcher.launch_plan(args)["processes"]:
            argv = proc["argv"]
            self.assertEqual(int(argv[argv.index("--w-pace-flags") + 1]), 1 << 18)

    def test_task_mirror(self):
        args = launcher.parse_args(["--task-mirror", "1", "--gmm2-fifo", "1", "--w-pace-flags", "288"])
        for proc in launcher.launch_plan(args)["processes"]:
            argv = proc["argv"]
            self.assertEqual(int(argv[argv.index("--w-pace-flags") + 1]), 288 | 8192 | 16384)
        self.assertEqual(launcher.parse_args(["--task-mirror", "0"]).w_pace_flags, 0)

    def test_wsg_and_ready_ring_ep8(self):
        args = launcher.parse_args(["--wsg-unified", "1", "--combine-ready-ring", "1",
                                    "--w-pace-flags", "1393", "--s-pace-cyc", "120"])
        for proc in launcher.launch_plan(args)["processes"]:
            argv = proc["argv"]
            for key, value in (("--wsg-unified", "1"), ("--combine-ready-ring", "1"),
                               ("--w-pace-flags", "1393"), ("--s-pace-cyc", "120")):
                self.assertEqual(argv[argv.index(key) + 1], value)

    def test_empty_rank_metadata_protocol(self):
        for opts in (["--route", "empty-last"], ["--tokens", "0"]):
            plan = launcher.launch_plan(launcher.parse_args(opts))
            for proc in plan["processes"]:
                argv = proc["argv"]
                self.assertEqual(argv[argv.index("--batch-metadata") + 1], "0")
        explicit = launcher.parse_args(["--route", "empty-last", "--batch-metadata", "1"])
        self.assertEqual(explicit.batch_metadata, "1")

    def test_invalid_scheduler_combinations(self):
        for opts in (
            ["--wsg-unified", "1", "--block-slots", "129"],
            ["--wsg-unified", "1", "--local-experts", "17"],
            ["--wsg-unified", "1", "--ns", "1"],
            ["--w-pace-flags", "32768", "--gmm-opt", "8"],
            ["--w-pace-flags", "32", "--gmm-opt", "0"],
            ["--gmm2-fifo", "1", "--gmm-opt", "0"],
            ["--wsg-mte2", "1"],
            ["--wsg-unified", "1", "--task-mirror", "1"],
            ["--wsg-unified", "1", "--block-slots", "3"],
            ["--wsg-unified", "1", "--act-ring-slots", "8", "--gmm-opt", "0"],
            ["--w-pace-flags", "65536"],
            ["--w-pace-flags", "131072"],
            ["--task-mirror", "1", "--gmm-opt", "0"],
            ["--task-mirror", "1", "--w-pace-flags", "4096"],
            ["--w-pace-flags", "16384", "--ns", "1"],
            ["--w-pace-flags", "8192", "--block-slots", "3"],
            ["--gmm2-fifo", "1", "--act-ring-slots", "3", "--shared", "0", "--gmm-opt", "134217728"],
            ["--w-pace-cyc", "-1"],
            ["--act-ring-slots", "1", "--gmm-opt", "134217728", "--w-pace-flags", "1024"],
            ["--split32", "1", "--nnodes", "8", "--local-ranks", "4", "--master-addr", "192.0.2.10"],
        ):
            with self.subTest(opts=opts), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                launcher.parse_args(opts)

    def test_ep32_plan_384_experts(self):
        args = launcher.parse_args([
            "--nnodes", "4", "--node-rank", "2",
            "--master-addr", "192.0.2.10", "--master-port", "29700", "--domain", "3",
            "--tokens", "1024", "--local-experts", "12", "--shared", "1",
            "--warmup", "3", "--iterations", "10", "--cold-l2", "1", "--rms", "--dry-run",
        ])
        plan = launcher.launch_plan(args)
        self.assertEqual(plan["world_size"], 32)
        self.assertEqual(plan["total_experts"], 384)
        self.assertEqual(plan["bootstrap_port"], 29703)
        self.assertEqual([p["rank"] for p in plan["processes"]], list(range(16, 24)))
        argv0 = plan["processes"][0]["argv"]
        self.assertIn("--local-experts", argv0)
        self.assertIn("12", argv0)
        self.assertIn("--rms", argv0)
        self.assertIn("--cold-l2", argv0)

    def test_ep64_plan_384_experts_and_msprof(self):
        args = launcher.parse_args([
            "--nnodes", "8", "--node-rank", "7",
            "--master-addr", "192.0.2.10", "--tokens", "1024",
            "--local-experts", "6", "--verify", "0",
            "--msprof-dir", "/tmp/prof_ep64", "--dry-run",
        ])
        plan = launcher.launch_plan(args)
        self.assertEqual(plan["world_size"], 64)
        self.assertEqual(plan["total_experts"], 384)
        self.assertEqual([p["rank"] for p in plan["processes"]], list(range(56, 64)))
        self.assertEqual(plan["processes"][0]["argv"][0], "msprof")
        self.assertTrue(any("--output=/tmp/prof_ep64/rank_56" in tok for tok in plan["processes"][0]["argv"]))

    def test_rejects_loopback_multinode_and_qp_overflow(self):
        with self.assertRaises(SystemExit):
            launcher.parse_args(["--nnodes", "4", "--master-addr", "127.0.0.1"])
        with self.assertRaises(SystemExit):
            # 24 D + 1 D_abort + 8 C_send + 1 C_abort = 34 > 32 QPs
            launcher.parse_args(["--nd", "24", "--nc", "16", "--nw", "12", "--ns", "12"])
        with self.assertRaises(SystemExit):
            # Total AIV > 64
            launcher.parse_args(["--nw", "20", "--nd", "20", "--ns", "20", "--nc", "16"])

    def test_check_pass_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "rank_0.log"
            log.write_text("FULL5_VERIFY epoch=1 status=PASS\nPOOLED_FULL5_PASS rank=0 world=32 iterations=5\n", encoding="utf-8")
            self.assertTrue(launcher.check_pass(log, 0, 32, 5))
            self.assertFalse(launcher.check_pass(log, 0, 64, 5))
            self.assertFalse(launcher.check_pass(log, 1, 32, 5))

    def test_device_ids_and_force_urma(self):
        args = launcher.parse_args([
            "--nnodes", "1", "--local-ranks", "4", "--device-ids", "4,5,6,7",
            "--force-urma", "--profile", "1", "--profile-dir", "/tmp/prof_out", "--dry-run",
        ])
        plan = launcher.launch_plan(args)
        self.assertEqual(len(plan["processes"]), 4)
        self.assertEqual(plan["profile"], 1)
        for idx, dev in enumerate(("4", "5", "6", "7")):
            argv = plan["processes"][idx]["argv"]
            self.assertTrue(argv[argv.index("--binary") + 1].endswith("full5_distributed_profiled.o"))
            self.assertEqual(argv[argv.index("--device-id") + 1], dev)
            self.assertEqual(argv[argv.index("--profile") + 1], "1")
            self.assertEqual(argv[argv.index("--profile-dir") + 1], "/tmp/prof_out")
            self.assertIn("--force-urma", argv)

    def test_split32_world_and_port_modes(self):
        for nodes in range(1, 9):
            base = ["--nnodes", str(nodes), "--node-rank", str(nodes - 1), "--master-addr", "192.0.2.10",
                    "--local-ranks", "8", "--tokens", "1024", "--shared", "1", "--dry-run"]
            for mode in ("auto", "six", "mixed"):
                for select in (["--split32", "1"], ["--nd", "32", "--nc", "0"], []):
                    with self.subTest(nodes=nodes, mode=mode, select=select):
                        args = launcher.parse_args(base + ["--qp-ports", mode] + select)
                        plan = launcher.launch_plan(args)
                        self.assertEqual(plan["world_size"], 8 * nodes)
                        self.assertEqual(len(plan["processes"]), 8)
                        argv = plan["processes"][0]["argv"]
                        self.assertEqual(argv[argv.index("--qp-ports") + 1], mode)
                        if select:
                            self.assertEqual((args.nd, args.nc, args.split32), (32, 0, 1))
                            for key, value in (("--nd", "32"), ("--nc", "0"), ("--split32", "1"),
                                               ("--send-order", "flat"), ("--rank-cq", "0")):
                                self.assertEqual(argv[argv.index(key) + 1], value)
                        else:
                            self.assertEqual((args.nd, args.nc, args.split32), (16, 16, 0))

    def test_split32_limits(self):
        for extra in (["--nnodes", "9"], ["--local-ranks", "4"], ["--local-experts", "17"],
                      ["--nc", "16"], ["--nd", "16"]):
            with self.subTest(extra=extra), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                launcher.parse_args(["--master-addr", "192.0.2.10", "--split32", "1"] + extra)

    def test_w_rotate_and_spsc_1word_flags(self):
        # Default enables bit 27 1-word 64-bit SPSC + bit 28 SwiGLU-HalfA + bit 29 AutoL2(Z=NAC+StealNAK) + bit 31 Ring3 + w-rotate=8
        args_def = launcher.parse_args(["--nnodes", "1", "--local-ranks", "1", "--dry-run"])
        plan_def = launcher.launch_plan(args_def)
        argv_def = plan_def["processes"][0]["argv"]
        self.assertEqual(argv_def[argv_def.index("--gmm-opt") + 1], "3187397091")
        self.assertEqual(argv_def[argv_def.index("--w-rotate") + 1], "8")
        self.assertEqual(argv_def[argv_def.index("--w-rotate-gran") + 1], "2")

        # Explicit CLI override back to legacy defaults (--w-rotate 0, --gmm-opt 31183331)
        args_ovr = launcher.parse_args([
            "--nnodes", "1", "--local-ranks", "1",
            "--gmm-opt", "31183331", "--w-rotate", "0", "--dry-run",
        ])
        plan_ovr = launcher.launch_plan(args_ovr)
        argv_ovr = plan_ovr["processes"][0]["argv"]
        self.assertEqual(argv_ovr[argv_ovr.index("--gmm-opt") + 1], "31183331")
        self.assertEqual(argv_ovr[argv_ovr.index("--w-rotate") + 1], "0")
        self.assertNotIn("--w-rotate-gran", argv_ovr)

        # Explicit custom Ring2 + KeepZ + w-rotate=4 + out_fm_first tuning + wsg-unified=1
        args = launcher.parse_args([
            "--nnodes", "8", "--local-ranks", "8", "--master-addr", "192.0.2.10",
            "--split32", "1", "--send-order", "out_fm_first",
            "--gmm-opt", "2113655271", "--w-rotate", "4", "--w-rotate-gran", "3",
            "--w-rotate-fast-e0", "1", "--w-rotate-backoff", "1", "--wsg-unified", "1",
            "--w-pace-cyc", "585", "--w-pace-flags", "81", "--dry-run",
        ])
        plan = launcher.launch_plan(args)
        argv0 = plan["processes"][0]["argv"]
        self.assertEqual(argv0[argv0.index("--send-order") + 1], "out_fm_first")
        self.assertEqual(argv0[argv0.index("--gmm-opt") + 1], "2113655271")
        self.assertEqual(argv0[argv0.index("--w-rotate") + 1], "4")
        self.assertEqual(argv0[argv0.index("--w-rotate-gran") + 1], "3")
        self.assertEqual(argv0[argv0.index("--w-rotate-fast-e0") + 1], "1")
        self.assertEqual(argv0[argv0.index("--w-rotate-backoff") + 1], "1")
        self.assertEqual(argv0[argv0.index("--wsg-unified") + 1], "1")
        self.assertEqual(argv0[argv0.index("--w-pace-cyc") + 1], "585")
        self.assertEqual(argv0[argv0.index("--w-pace-flags") + 1], "81")
        self.assertNotIn("--wsg-unified", argv_def)
        self.assertNotIn("--w-pace-cyc", argv_def)

        # Static b-modulo --act-ring-slots cannot combine with WPool Ring2/3 under interleaved Dispatch
        err_buf = io.StringIO()
        with contextlib.redirect_stderr(err_buf), self.assertRaises(SystemExit):
            launcher.parse_args([
                "--nnodes", "8", "--node-rank", "0", "--local-ranks", "8",
                "--master-addr", "192.0.2.10",
                "--split32", "1", "--act-ring-slots", "32", "--dry-run",
            ])
        self.assertIn("--act-ring-slots", err_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
