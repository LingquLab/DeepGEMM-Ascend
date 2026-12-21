# Copyright (c) 2026, DeepGEMM Ascend contributors.
"""CPU checks for variant isolation, profiling filters and EP16 reduction."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import run_combine_variants as variants


class VariantTests(unittest.TestCase):
    def test_build_selection(self):
        expected = {"v0": ("0", "0", "32"), "v1": ("1", "0", "32"),
                    "v2": ("0", "1", "32"), "v3": ("0", "0", "64")}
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
                    phases[name] = dict(flags=list(flags), light=False, kernel=variants.KERNEL,
                                        iterations=30, warmup=10, samples_us=samples)
                path.write_text(json.dumps(dict(node=node, master="192.0.2.1", phases=phases)))
            with contextlib.redirect_stdout(io.StringIO()) as result:
                variants.compare(paths)
            v0 = json.loads(result.getvalue())["results"]["v0"]
            self.assertEqual((v0["p50_us"], v0["p95_us"], v0["mean_us"]), (11., 12., 11.))
            with self.assertRaises(ValueError):
                variants.compare(paths[:1] * 2)
            phases["v2"]["flags"] = [1, 1, 32]
            paths[1].write_text(json.dumps(dict(node=1, master="192.0.2.1", phases=phases)))
            with self.assertRaises(ValueError):
                variants.compare(paths)


if __name__ == "__main__":
    unittest.main()
