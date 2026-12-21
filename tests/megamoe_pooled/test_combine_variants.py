# Copyright (c) 2026, DeepGEMM Ascend contributors.
"""CPU checks for variant isolation, profiling filters and EP16 reduction."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import subprocess
import sys
import unittest
from unittest.mock import patch

import run_combine_variants as variants


class VariantTests(unittest.TestCase):
    def test_build_selection(self):
        expected = {"v0": ("0", "0", "32"), "v1": ("1", "0", "32"),
                    "v2": ("0", "1", "32"), "v3": ("0", "0", "64"),
                    **{f"v{i}": ("1", "0", "32") for i in range(4, 10)}}
        optimizations = {"v0": ("0", "0", "0"), "v1": ("0", "0", "0"),
                         "v2": ("0", "0", "0"), "v3": ("0", "0", "0"),
                         "v4": ("1", "0", "0"), "v5": ("0", "1", "0"),
                         "v6": ("0", "0", "1"), "v7": ("1", "1", "1"),
                         "v8": ("1", "1", "0"), "v9": ("1", "0", "1")}
        with tempfile.TemporaryDirectory() as tmp, patch.object(variants, "ROOT", Path(tmp)), \
                patch.object(variants.subprocess, "run") as run, contextlib.redirect_stdout(io.StringIO()):
            for name, flags in expected.items():
                for light in (False, True):
                    folder = Path(tmp) / (name + ("_light" if light else ""))
                    folder.mkdir()
                    for file in ("combine.o", "combine_distributed_host"):
                        (folder / file).write_text(name)
                    variants.build(name, light)
                    args, kwargs = run.call_args
                    self.assertEqual(Path(args[0][-1]), folder)
                    env = kwargs["env"]
                    self.assertEqual(tuple(env["COMBINE_" + key] for key in ("R3", "M2", "WQE_BATCH")), flags)
                    self.assertEqual(env["COMBINE_TRACE"], "light" if light else "0")
                    self.assertEqual(env["COMBINE_SLICE_CHANNELS"], "0")
                    self.assertEqual(tuple(env["COMBINE_" + key] for key in ("F1", "S6", "B4")),
                                     optimizations[name])
                    manifest = json.loads((folder / "variant.json").read_text())
                    self.assertEqual(manifest["optimizations"], list(map(int, optimizations[name])))

    def test_filter_sort_trim(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            csv = folder / "op_summary_0.csv"
            csv.write_text("Op Name,Task Start Time(us),Task Duration(us)\n"
                           "pooled_combine_snapshot,4,12\nclock_gate,1,999\n"
                           "pooled_combine_snapshot_light,2,999\n"
                           "pooled_combine_snapshot,2,111\npooled_combine_snapshot,3,10\n")
            self.assertEqual(variants.durations(folder, variants.KERNEL, 3, 1), [10, 12])
            with self.assertRaises(ValueError):
                variants.durations(folder, variants.KERNEL, 4, 1)
            with csv.open("a") as stream:
                stream.write("pooled_combine_snapshot,3,12\n")
            with self.assertRaises(ValueError):
                variants.durations(folder, variants.KERNEL, 4, 1)

    def test_merge_epoch_max_before_median(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / f"node{i}.json" for i in range(2)]
            for node, path in enumerate(paths):
                phases = {}
                for name, flags in variants.VARIANTS.items():
                    samples = {str(r): [1.] * 20 for r in range(8 * node, 8 * node + 8)}
                    # Alternate the slowest node between consecutive epochs.
                    samples[str(node * 8)] = ([10., 1.] if not node else [1., 12.]) * 10
                    phases[name] = dict(flags=list(flags), optimizations=list(variants.OPTIMIZATIONS[name]),
                                        light=False, kernel=variants.KERNEL,
                                        iterations=30, warmup=10, samples_us=samples)
                path.write_text(json.dumps(dict(node=node, master="192.0.2.1", phases=phases)))
            with contextlib.redirect_stdout(io.StringIO()) as result:
                variants.compare(paths)
            v0 = json.loads(result.getvalue())["results"]["v0"]
            self.assertEqual((v0["p50_us"], v0["p95_us"], v0["mean_us"]), (11., 12., 11.))
            with self.assertRaises(ValueError):
                variants.compare(paths[:1] * 2)
            # A subset remains comparable to V1, and mismatched extra switches
            # are rejected even when the original R3/M2/WQE flags match.
            for path in paths:
                data = json.loads(path.read_text())
                data["phases"] = {k: v for k, v in data["phases"].items() if k in ("v1", "v6")}
                path.write_text(json.dumps(data))
            with contextlib.redirect_stdout(io.StringIO()) as result:
                variants.compare(paths)
            report = json.loads(result.getvalue())
            self.assertEqual(report["baseline"], "v1")
            self.assertEqual(set(report["results"]), {"v1", "v6"})
            data["phases"]["v6"]["optimizations"] = [1, 0, 1]
            paths[1].write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                variants.compare(paths)
            phases["v2"]["flags"] = [1, 1, 32]
            paths[1].write_text(json.dumps(dict(node=1, master="192.0.2.1", phases=phases)))
            with self.assertRaises(ValueError):
                variants.compare(paths)

    def test_f1_combination_summary(self):
        factors = {"v4": 1., "v8": .9, "v9": 1.1, "v7": .8}
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / f"node{i}.json" for i in range(2)]
            for node, path in enumerate(paths):
                phases = {}
                for name, factor in factors.items():
                    samples = {str(r): [factor] * 20 for r in range(8 * node, 8 * node + 8)}
                    samples[str(node * 8)] = [v * factor for v in ([10., 1.] if not node else [1., 12.]) * 10]
                    phases[name] = dict(flags=list(variants.VARIANTS[name]),
                                        optimizations=list(variants.OPTIMIZATIONS[name]), light=False,
                                        kernel=variants.KERNEL, iterations=30, warmup=10, samples_us=samples)
                path.write_text(json.dumps(dict(node=node, master="192.0.2.1", phases=phases)))
            with contextlib.redirect_stdout(io.StringIO()) as result:
                variants.compare(paths, baseline="v4")
            report = json.loads(result.getvalue())
            self.assertEqual((report["baseline"], report["fastest"]), ("v4", "v7"))
            self.assertEqual(list(report["results"]), list(factors))
            for name, factor in factors.items():
                self.assertAlmostEqual(report["results"][name]["p50_us"], 11 * factor)
                self.assertAlmostEqual(report["results"][name]["change_pct"], 100 * (factor - 1))
            data = json.loads(paths[1].read_text())
            data["phases"]["v8"]["optimizations"] = [1, 0, 1]
            paths[1].write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                variants.compare(paths, baseline="v4")

    def test_command_selection(self):
        for name in ("v4", "v5", "v6", "v7", "v8", "v9"):
            result = subprocess.run([sys.executable, str(Path(variants.__file__)), "run", "0", "192.0.2.1",
                                     "--variants", "v1", name, "--dry-run"],
                                    check=True, text=True, capture_output=True)
            rows = [json.loads(line) for line in result.stdout.splitlines()]
            self.assertEqual([row["variant"] for row in rows], ["v1", name])
            self.assertEqual(rows[1]["optimizations"], list(variants.OPTIMIZATIONS[name]))
            self.assertEqual(len(rows[1]["plan"]["processes"]), 8)
        result = subprocess.run([sys.executable, str(Path(variants.__file__)), "run", "1", "192.0.2.1",
                                 "--light", "v7", "--dry-run"],
                                check=True, text=True, capture_output=True)
        row = json.loads(result.stdout)
        self.assertEqual((row["variant"], row["optimizations"]), ("v7", [1, 1, 1]))

    def test_port_range_includes_all_light_variants(self):
        command = [sys.executable, str(Path(variants.__file__)), "run", "0", "192.0.2.1",
                   "--light", "v9", "--dry-run", "--port"]
        last_base = 65536 - 2 * len(variants.VARIANTS)
        result = subprocess.run([*command, str(last_base)], check=True, text=True, capture_output=True)
        self.assertEqual(json.loads(result.stdout)["plan"]["master_port"], 65535)
        result = subprocess.run([*command, str(last_base + 1)], text=True, capture_output=True)
        self.assertEqual(result.returncode, 2)


if __name__ == "__main__":
    unittest.main()
