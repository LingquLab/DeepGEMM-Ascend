#!/usr/bin/env python3
# Copyright (c) 2026, DeepGEMM Ascend contributors.
"""模块化 MegaMoE 静态图校验器、代码生成与多图搜索空间剪枝 CPU 单元测试。"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools" / "megamoe_modular"))

import gen_megamoe_graph as gen  # noqa: E402


class TestModularMegaMoeGraph(unittest.TestCase):
    def test_builtin_configs_validate_and_render(self):
        for sub in ("megamoe_modular", "megamoe_modular_ep64"):
            cfg_dir = REPO_ROOT / "configs" / sub
            paths = sorted(cfg_dir.glob("*.json"))
            self.assertGreaterEqual(len(paths), 8)
            with tempfile.TemporaryDirectory() as td:
                for p in paths:
                    cfg = json.loads(p.read_text(encoding="utf-8"))
                    ok, errs = gen.validate_graph_config(cfg)
                    self.assertTrue(ok, f"{sub}/{p.name} failed: {errs}")
                    src = gen.render_asc(cfg)
                    self.assertIn("run_modular_megamoe_kernel", src)
                    self.assertIn("megamoe_pooled_full5_stage4", src)
                    args = gen.build_launch_args(cfg)
                    self.assertIn("--placement", args)
                    if cfg.get("paradigm") == "fused_dc32":
                        self.assertIn("--split32", args)
                        self.assertIn("DEEP_GEMM_MODULAR_PRUNE_SPLIT32 0", src)
                    (Path(td) / f"{cfg['name']}.asc").write_text(src, encoding="utf-8")

    def test_rejects_invalid_fused_dc32_resources(self):
        cfg = {
            "name": "bad_fused",
            "paradigm": "fused_dc32",
            "resources": {"ng": 32, "nw": 20, "nd": 32, "ns": 16, "nc": 0, "placement": "dual_die"},
        }
        ok, errs = gen.validate_graph_config(cfg)
        self.assertFalse(ok)
        self.assertTrue(any("nw + ns <= 32" in e for e in errs))

    def test_rejects_qp_budget_overflow(self):
        cfg = {
            "name": "bad_qp",
            "paradigm": "spatial_5pool",
            "resources": {"ng": 32, "nw": 12, "nd": 24, "ns": 8, "nc": 20, "placement": "dual_die"},
            "transport": {"dispatch": "urma_write", "combine": "urma_write"},
            "policies": {"weights": "pair_wave_full", "combine_send_workers": 8},
        }
        ok, errs = gen.validate_graph_config(cfg)
        self.assertFalse(ok)
        self.assertTrue(any("QP budget overflow" in e for e in errs))

    def test_rejects_aiv_sum_over_64(self):
        cfg = {
            "name": "bad_aiv",
            "paradigm": "spatial_5pool",
            "resources": {"ng": 32, "nw": 24, "nd": 20, "ns": 16, "nc": 16},
        }
        ok, errs = gen.validate_graph_config(cfg)
        self.assertFalse(ok)
        self.assertTrue(any("exceeds 64" in e for e in errs))

    def test_rejects_mte_pull_combine_with_sentinel_or_wrap(self):
        cfg = {
            "name": "bad_pull",
            "paradigm": "spatial_5pool",
            "resources": {"ng": 32, "nw": 16, "nd": 16, "ns": 16, "nc": 16},
            "transport": {"dispatch": "mte_pull", "combine": "mte_pull"},
            "policies": {"combine_sentinel": True, "allow_ring_wrap": True},
        }
        ok, errs = gen.validate_graph_config(cfg)
        self.assertFalse(ok)
        self.assertTrue(any("allow_ring_wrap" in e for e in errs))
        self.assertTrue(any("combine_sentinel=false" in e for e in errs))

    def test_rejects_external_aiv_with_ns1(self):
        cfg = {
            "name": "bad_ns",
            "paradigm": "spatial_5pool",
            "resources": {"ng": 32, "nw": 24, "nd": 23, "ns": 1, "nc": 16},
            "policies": {"gmm_dispatcher": "external_aiv"},
        }
        ok, errs = gen.validate_graph_config(cfg)
        self.assertFalse(ok)
        self.assertTrue(any("ns >= 2" in e for e in errs))

    def test_rejects_urma_read_qp_overflow(self):
        cfg = {
            "name": "bad_urma_read_qp",
            "paradigm": "phase_handoff",
            "resources": {"ng": 32, "nw": 16, "nd": 16, "ns": 16, "nc": 16},
            "transport": {"dispatch": "mte_pull", "combine": "urma_read"},
            "policies": {"combine_send_workers": 4, "combine_sentinel": False},
            "handoffs": {"w_to_c": "after_w_end", "d_to_c": "after_d_end"},
        }
        ok, errs = gen.validate_graph_config(cfg)
        self.assertFalse(ok)
        self.assertTrue(any("urma_read" in e and "QP overflow" in e for e in errs))

    def test_space_expansion_and_pruning_fast(self):
        st = gen.expand_and_prune_space()
        self.assertGreater(st["total_raw"], 1000)
        self.assertGreater(st["valid"], 0)
        self.assertGreater(st["pruned"], 0)
        self.assertLess(st["validate_ms"], 1000.0)


if __name__ == "__main__":
    unittest.main()
