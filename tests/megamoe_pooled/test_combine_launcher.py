# Copyright (c) 2026, DeepGEMM Ascend contributors.
"""Exercise launcher rank plans and local process lifecycle without CANN/NPU."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest


LAUNCHER = Path(__file__).with_name("run_combine_distributed.py")


class LauncherTest(unittest.TestCase):
    def invoke(self, *arguments, env=None):
        return subprocess.run([sys.executable, str(LAUNCHER), *map(str, arguments)],
                              capture_output=True, text=True, timeout=12, env=env)

    def test_worlds_and_rank_arguments(self):
        for nodes in (1, 2, 3, 32):
            with self.subTest(nodes=nodes):
                result = self.invoke("--dry-run", "--nnodes", nodes, "--node-rank", nodes - 1,
                                     "--master-addr", "192.0.2.1", "--domain", 9,
                                     "--tokens", 0, "--topk", 32, "--hidden", 1024,
                                     "--shared", 2, "--aivs", 61, "--iterations", 3, "--fp32", "--rms")
                self.assertEqual(result.returncode, 0, result.stderr)
                plan = json.loads(result.stdout)
                self.assertEqual(plan["world_size"], nodes * 8)
                self.assertEqual(plan["bootstrap_port"], 29609)
                self.assertEqual([item["rank"] for item in plan["processes"]], list(range(nodes * 8 - 8, nodes * 8)))
                for local, item in enumerate(plan["processes"]):
                    command = item["argv"]
                    self.assertEqual(item["local_rank"], local)
                    for option, value in (("--nnodes", nodes), ("--node-rank", nodes - 1),
                                          ("--local-rank", local), ("--tokens", 0), ("--topk", 32),
                                          ("--hidden", 1024), ("--shared", 2), ("--aivs", 61),
                                          ("--iterations", 3), ("--domain", 9)):
                        self.assertEqual(command[command.index(option) + 1], str(value))
                    self.assertIn("--fp32", command)
                    self.assertIn("--rms", command)
        default = self.invoke("--dry-run")
        self.assertEqual(json.loads(default.stdout)["master_addr"], "127.0.0.1")

    def test_clock_at_measurement_boundary(self):
        result = self.invoke("--dry-run", "--iterations", 60, "--warmup", 10,
                             "--clock-align", 1, "--clock-align-lead-us", 50000)
        self.assertEqual(result.returncode, 0, result.stderr)
        for item in json.loads(result.stdout)["processes"]:
            command = item["argv"]
            for name, value in (("--iterations", 60), ("--warmup", 10),
                                ("--clock-align", 1), ("--clock-align-lead-us", 50000)):
                self.assertEqual(command[command.index(name) + 1], str(value))
        self.assertEqual(json.loads(result.stdout)["clock_align_mode"], "each")
        once = self.invoke("--dry-run", "--clock-align-mode", "once")
        for item in json.loads(once.stdout)["processes"]:
            argv = item["argv"]
            self.assertEqual(argv[argv.index("--clock-align-mode") + 1], "once")
        disabled = self.invoke("--dry-run", "--clock-align", 0)
        self.assertEqual(json.loads(disabled.stdout)["clock_align"], 0)
        # Default "auto" resolves to 1 (CLOS URMA) on 1-node 16-AIV and 2 (FullMesh URMA) on multi-node >=32-AIV.
        self.assertEqual(json.loads(disabled.stdout)["intra_urma"], 1)
        single = self.invoke("--dry-run", "--nnodes", 1, "--aivs", 32, "--intra-urma", "mesh", "--qp-ports", "mixed")
        self.assertEqual(single.returncode, 0, single.stderr)
        self.assertEqual(json.loads(single.stdout)["intra_urma"], 2)
        self.assertEqual(json.loads(single.stdout)["qp_ports"], "mixed")
        mesh_auto = self.invoke("--dry-run", "--nnodes", 2, "--master-addr", "192.0.2.1", "--aivs", 32)
        self.assertEqual(mesh_auto.returncode, 0, mesh_auto.stderr)
        plan_mesh = json.loads(mesh_auto.stdout)
        self.assertEqual(plan_mesh["intra_urma"], 2)
        for item in plan_mesh["processes"]:
            argv = item["argv"]
            self.assertEqual(argv[argv.index("--intra-urma") + 1], "2")
        intra_env = self.invoke("--dry-run", env={**os.environ, "COMBINE_INTRA_URMA": "1"})
        self.assertEqual(intra_env.returncode, 0, intra_env.stderr)
        plan_intra = json.loads(intra_env.stdout)
        self.assertEqual(plan_intra["intra_urma"], 1)
        for item in plan_intra["processes"]:
            argv = item["argv"]
            self.assertEqual(argv[argv.index("--intra-urma") + 1], "1")
        intra_cli = self.invoke("--dry-run", "--intra-urma", "0", env={**os.environ, "COMBINE_INTRA_URMA": "1"})
        self.assertEqual(json.loads(intra_cli.stdout)["intra_urma"], 0)
        mte_cli = self.invoke("--dry-run", "--intra-urma", "mte")
        self.assertEqual(json.loads(mte_cli.stdout)["intra_urma"], 0)
        self.assertEqual(json.loads(intra_cli.stdout)["qp_ports"], "auto")
        six_env = self.invoke("--dry-run", env={**os.environ, "COMBINE_QP_PORTS": "six"})
        self.assertEqual(six_env.returncode, 0, six_env.stderr)
        plan_six = json.loads(six_env.stdout)
        self.assertEqual(plan_six["qp_ports"], "six")
        for item in plan_six["processes"]:
            argv = item["argv"]
            self.assertEqual(argv[argv.index("--qp-ports") + 1], "six")
        auto_cli = self.invoke("--dry-run", "--qp-ports", "auto", env={**os.environ, "COMBINE_QP_PORTS": "six"})
        self.assertEqual(json.loads(auto_cli.stdout)["qp_ports"], "auto")

    def test_invalid_configuration(self):
        for arguments in (("--clock-align-mode", "bad"), ("--warmup", "-1"), ("--warmup", "2"), ("--clock-align", "2"),
                          ("--clock-align-lead-us", "999"), ("--clock-align-lead-us", "9000001"),
                          ("--nnodes", "0"), ("--nnodes", "33"), ("--node-rank", "-1"),
                          ("--node-rank", "1"), ("--nnodes", "2"),
                          ("--nnodes", "2", "--master-addr", "127.0.0.1"),
                          ("--master-addr", "0.0.0.0"), ("--master-addr", "::1"),
                          ("--master-port", "0"), ("--master-port", "65536"),
                          ("--master-port", "65535", "--domain", "1"), ("--domain", "-1"),
                          ("--tokens", "-1"), ("--topk", "0"), ("--topk", "33"),
                          ("--tokens", "4294967294"),
                          ("--hidden", "0"), ("--hidden", "1025"), ("--shared", "3"),
                          ("--hidden", "4294967296"),
                          ("--aivs", "0"), ("--aivs", "62"), ("--iterations", "0"),
                          ("--iterations", "4294967296"), ("--timeout", "0"), ("--timeout", "4294968"),
                          ("--intra-urma", "bad"), ("--intra-urma", "3"),
                          ("--intra-urma", "mesh"),
                          ("--nnodes", "2", "--master-addr", "192.0.2.1", "--aivs", "16", "--intra-urma", "mesh"),
                          ("--qp-ports", "bad")):
            with self.subTest(arguments=arguments):
                result = self.invoke("--dry-run", *arguments)
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)

    def fixture(self, root, body):
        build = root / "build"
        build.mkdir()
        (build / "combine.o").write_bytes(b"fake device binary")
        runner = build / "combine_distributed_host"
        runner.write_text("#!/usr/bin/env python3\n" + body, encoding="utf-8")
        runner.chmod(0o755)
        return build

    @unittest.skipUnless(os.name == "posix", "native launch requires a POSIX NPU host")
    def test_native_markers_and_fresh_logs(self):
        with tempfile.TemporaryDirectory(prefix="combine-launcher-") as temporary:
            root = Path(temporary)
            build = self.fixture(root, """import sys
args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
rank = int(args['--node-rank']) * 8 + int(args['--local-rank'])
print(f"POOLED_COMBINE_PASS rank={rank} world={int(args['--nnodes']) * 8} iterations={args['--iterations']}")
""")
            result = self.invoke("--build-dir", build, "--nnodes", 3, "--node-rank", 2,
                                 "--master-addr", "192.0.2.1")
            self.assertEqual(result.returncode, 0, result.stderr)
            passed = json.loads(result.stdout)
            self.assertEqual(passed["scope"], "local_node")
            self.assertEqual(passed["ranks"], list(range(16, 24)))
            self.assertEqual(len(list(Path(passed["log_dir"]).glob("rank_*.log"))), 8)
            # Previous success logs must not satisfy a fresh launch with no marker.
            (build / "combine_distributed_host").write_text("#!/usr/bin/env python3\n", encoding="utf-8")
            missing = self.invoke("--build-dir", build)
            self.assertEqual(missing.returncode, 1)
            failed = json.loads(missing.stderr)
            self.assertIn("PASS marker", failed["reason"])
            self.assertNotEqual(failed["log_dir"], passed["log_dir"])

    @staticmethod
    def running(pid):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        stat = Path(f"/proc/{pid}/stat")
        return not stat.exists() or stat.read_text().split()[2] != "Z"

    @unittest.skipUnless(sys.platform.startswith("linux"), "checks owned process groups using /proc")
    def test_failure_and_timeout_stop_owned_processes(self):
        for mode in ("failure", "timeout"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory(prefix="combine-launcher-") as temporary:
                root = Path(temporary)
                build = self.fixture(root, """import os, signal, subprocess, sys, time
args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
local = int(args['--local-rank'])
print('OWNED_PID', os.getpid(), flush=True)
if os.environ['COMBINE_LAUNCHER_TEST_MODE'] == 'failure' and local == 0:
    time.sleep(0.3)
    sys.exit(7)
signal.signal(signal.SIGTERM, signal.SIG_IGN)
if local == 1:
    child = subprocess.Popen([sys.executable, '-c', 'import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); time.sleep(60)'])
    print('OWNED_PID', child.pid, flush=True)
time.sleep(60)
""")
                start = time.monotonic()
                result = self.invoke("--build-dir", build, "--timeout", 1,
                                     env={**os.environ, "COMBINE_LAUNCHER_TEST_MODE": mode})
                self.assertLess(time.monotonic() - start, 8)
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                report = json.loads(result.stderr)
                self.assertIn("status 7" if mode == "failure" else "deadline", report["reason"])
                pids = []
                for path in Path(report["log_dir"]).glob("rank_*.log"):
                    pids.extend(int(line.split()[1]) for line in path.read_text().splitlines() if line.startswith("OWNED_PID "))
                self.assertGreaterEqual(len(pids), 8)
                try:
                    self.assertFalse(any(self.running(pid) for pid in pids), f"live owned children: {pids}")
                finally:
                    for pid in pids:
                        if self.running(pid):
                            os.kill(pid, signal.SIGKILL)


if __name__ == "__main__":
    unittest.main()
