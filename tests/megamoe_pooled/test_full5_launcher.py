#!/usr/bin/env python3
# Copyright (c) 2026, DeepGEMM Ascend contributors.
"""Unit tests for the full 5-pool distributed launcher (EP8 / EP32 / EP64)."""

import tempfile
import unittest
from pathlib import Path

import run_full5_distributed as launcher


class Full5LauncherTest(unittest.TestCase):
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

    def test_ep64_split32_fused_plan(self):
        args = launcher.parse_args([
            "--nnodes", "8", "--node-rank", "0", "--local-ranks", "8",
            "--master-addr", "192.0.2.10", "--tokens", "1024",
            "--local-experts", "6", "--shared", "1", "--split32", "1", "--dry-run",
        ])
        self.assertEqual(args.nd, 32)
        self.assertEqual(args.nc, 0)
        plan = launcher.launch_plan(args)
        argv0 = plan["processes"][0]["argv"]
        self.assertEqual(argv0[argv0.index("--nd") + 1], "32")
        self.assertEqual(argv0[argv0.index("--nc") + 1], "0")
        self.assertEqual(argv0[argv0.index("--split32") + 1], "1")
        self.assertEqual(argv0[argv0.index("--send-order") + 1], "out_fm_first")
        self.assertEqual(argv0[argv0.index("--rank-cq") + 1], "0")
        with self.assertRaises(SystemExit):
            launcher.parse_args(["--nnodes", "4", "--master-addr", "192.0.2.10", "--split32", "1"])

    def test_w_rotate_and_spsc_1word_flags(self):
        # Default enables 6-slot + bit 27 1-word 64b SPSC + bit 28 SwiGLU-HalfA + bit 29 AutoL2
        # + 16-AIV Pool W sbsr + 1 KiB small-grain W4 read + strict tail SharedGMM2
        args_def = launcher.parse_args(["--nnodes", "1", "--local-ranks", "1", "--dry-run"])
        plan_def = launcher.launch_plan(args_def)
        argv_def = plan_def["processes"][0]["argv"]
        self.assertEqual(argv_def[argv_def.index("--gmm-opt") + 1], "1039896835")
        self.assertEqual(argv_def[argv_def.index("--w-rotate") + 1], "0")
        self.assertEqual(argv_def[argv_def.index("--w-sbsr") + 1], "1")
        self.assertEqual(argv_def[argv_def.index("--w-read-grain") + 1], "3")
        self.assertEqual(argv_def[argv_def.index("--w-throttle-e1") + 1], "0")
        self.assertEqual(argv_def[argv_def.index("--tail-sh2") + 1], "2")
        self.assertNotIn("--w-rotate-gran", argv_def)

        # Explicit CLI override back to legacy defaults (--w-rotate 0, --w-sbsr 0, --tail-sh2 0)
        args_ovr = launcher.parse_args([
            "--nnodes", "1", "--local-ranks", "1",
            "--gmm-opt", "31183331", "--w-rotate", "0",
            "--w-sbsr", "0", "--w-read-grain", "0", "--tail-sh2", "0", "--dry-run",
        ])
        plan_ovr = launcher.launch_plan(args_ovr)
        argv_ovr = plan_ovr["processes"][0]["argv"]
        self.assertEqual(argv_ovr[argv_ovr.index("--gmm-opt") + 1], "31183331")
        self.assertEqual(argv_ovr[argv_ovr.index("--w-rotate") + 1], "0")
        self.assertEqual(argv_ovr[argv_ovr.index("--w-sbsr") + 1], "0")
        self.assertEqual(argv_ovr[argv_ovr.index("--w-read-grain") + 1], "0")
        self.assertEqual(argv_ovr[argv_ovr.index("--tail-sh2") + 1], "0")
        self.assertNotIn("--w-rotate-gran", argv_ovr)

        # Explicit custom Ring2 + KeepZ + w-rotate=4 + throttle-e1 tuning
        args = launcher.parse_args([
            "--nnodes", "1", "--local-ranks", "1",
            "--gmm-opt", "2113655271", "--w-rotate", "4", "--w-rotate-gran", "3",
            "--w-rotate-fast-e0", "1", "--w-rotate-backoff", "1",
            "--w-sbsr", "0", "--w-read-grain", "2", "--w-throttle-e1", "1",
            "--tail-sh2", "1", "--dry-run",
        ])
        plan = launcher.launch_plan(args)
        argv0 = plan["processes"][0]["argv"]
        self.assertEqual(argv0[argv0.index("--gmm-opt") + 1], "2113655271")
        self.assertEqual(argv0[argv0.index("--w-rotate") + 1], "4")
        self.assertEqual(argv0[argv0.index("--w-rotate-gran") + 1], "3")
        self.assertEqual(argv0[argv0.index("--w-rotate-fast-e0") + 1], "1")
        self.assertEqual(argv0[argv0.index("--w-rotate-backoff") + 1], "1")
        self.assertEqual(argv0[argv0.index("--w-sbsr") + 1], "0")
        self.assertEqual(argv0[argv0.index("--w-read-grain") + 1], "2")
        self.assertEqual(argv0[argv0.index("--w-throttle-e1") + 1], "1")
        self.assertEqual(argv0[argv0.index("--tail-sh2") + 1], "1")


if __name__ == "__main__":
    unittest.main()
