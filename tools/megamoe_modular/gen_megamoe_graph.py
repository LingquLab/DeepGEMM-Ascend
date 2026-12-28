#!/usr/bin/env python3
# Copyright (c) 2026, DeepGEMM Ascend contributors.
"""模块化 MegaMoE 静态图校验器、搜索空间剪枝器与编译期特化 .asc 生成器。"""

import argparse
import itertools
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple


VALID_PARADIGMS = {"spatial_5pool", "phase_handoff", "fused_dc32"}
VALID_PLACEMENTS = {"dual_die", "contiguous", "interleaved", "legacy"}
VALID_TRANSPORTS = {"mte_push", "mte_pull", "urma_write", "urma_read", "hybrid"}
VALID_WEIGHTS_MODES = {"pair_wave_full", "pair_wave_paced_ep64", "pair_wave_half_paced", "alt1x1_full", "w1_first_full", "expert_parallel"}
VALID_GMM_DISP = {"external_aiv", "internal_aic0"}
VALID_HANDOFF_W = {"none", "after_w_end", "after_g_end", "after_s_end"}
VALID_HANDOFF_D = {"none", "after_d_end"}
VALID_HANDOFF_S = {"none", "after_g_end", "after_s_end"}
VALID_SHARED_EMIT = {"swiglu", "dispatch"}
VALID_SEND_ORDERS = {"out_fm_first", "in_first", "flat"}
VALID_COMBINE_INTRA = {"", "mte", "clos", "mesh"}
VALID_QP_PORTS = {"auto", "six"}

CPP_PARADIGM = {
    "spatial_5pool": "GraphParadigm::kSpatial5Pool",
    "phase_handoff": "GraphParadigm::kPhaseHandoff",
    "fused_dc32": "GraphParadigm::kFusedDC32",
}
CPP_WEIGHTS = {
    "pair_wave_full": "WeightsScheduleMode::kPairWaveFull",
    "pair_wave_paced_ep64": "WeightsScheduleMode::kPairWavePacedEp64",
    "pair_wave_half_paced": "WeightsScheduleMode::kPairWavePacedEp64",
    "alt1x1_full": "WeightsScheduleMode::kAlt1x1Full",
    "w1_first_full": "WeightsScheduleMode::kW1FirstFull",
    "expert_parallel": "WeightsScheduleMode::kExpertParallel",
}
CPP_GMM_DISP = {
    "external_aiv": "GmmDispatcherMode::kExternalAiv",
    "internal_aic0": "GmmDispatcherMode::kInternalAic0",
}
CPP_HANDOFF = {
    "none": "HandoffTrigger::kNone",
    "after_w_end": "HandoffTrigger::kAfterWEnd",
    "after_g_end": "HandoffTrigger::kAfterGEnd",
    "after_s_end": "HandoffTrigger::kAfterSEnd",
    "after_d_end": "HandoffTrigger::kAfterDEnd",
}


def resolve_combine_send(nc: int, override: int) -> int:
    if override > 0:
        return override
    if nc == 1:
        return 1
    return 8 if nc > 16 else nc // 2


def validate_graph_config(cfg: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """静态校验模块化 MegaMoE 图配置的资源、QP 预算、传输安全与阶段移交无环约束。"""
    errs: List[str] = []
    name = cfg.get("name", "")
    if not name or not all(ch.isalnum() or ch == "_" for ch in name):
        errs.append("name must be non-empty alphanumeric/underscore identifier")

    paradigm = cfg.get("paradigm", "spatial_5pool")
    if paradigm not in VALID_PARADIGMS:
        errs.append(f"invalid paradigm '{paradigm}'")

    res = cfg.get("resources", {})
    ng = int(res.get("ng", 32))
    nw = int(res.get("nw", 16))
    nd = int(res.get("nd", 16))
    ns = int(res.get("ns", 16))
    nc = int(res.get("nc", 16))
    placement = res.get("placement", "dual_die")

    is_fused = (paradigm == "fused_dc32")
    if not (1 <= ng <= 32):
        errs.append(f"resources.ng ({ng}) must be in [1, 32]")
    if is_fused:
        if nd != 32 or nc != 0:
            errs.append(f"fused_dc32 requires nd=32 and nc=0, got nd={nd}, nc={nc}")
        if nw < 1 or ns < 1 or nw + ns > 32:
            errs.append(f"fused_dc32 requires nw >= 1, ns >= 1, nw + ns <= 32, got nw={nw}, ns={ns}")
    else:
        for k, v in (("nw", nw), ("nd", nd), ("ns", ns), ("nc", nc)):
            if v < 1:
                errs.append(f"resources.{k} ({v}) must be >= 1")
    if nw + nd + ns + nc > 64:
        errs.append(f"AIV pool sum ({nw}+{nd}+{ns}+{nc}={nw+nd+ns+nc}) exceeds 64")
    if placement not in VALID_PLACEMENTS:
        errs.append(f"invalid placement '{placement}'")

    tr = cfg.get("transport", {})
    d_tr = tr.get("dispatch", "mte_push")
    c_tr = tr.get("combine", "mte_push")
    if d_tr not in VALID_TRANSPORTS:
        errs.append(f"invalid dispatch transport '{d_tr}'")
    if c_tr not in VALID_TRANSPORTS:
        errs.append(f"invalid combine transport '{c_tr}'")

    pol = cfg.get("policies", {})
    w_mode = pol.get("weights", "pair_wave_full")
    g_disp = pol.get("gmm_dispatcher", "external_aiv")
    shared_emit = pol.get("shared_emit", "swiglu")
    w_chunk = int(pol.get("weights_max_chunk_k32", 4))
    c_send_override = int(pol.get("combine_send_workers", 0))
    c_sentinel = bool(pol.get("combine_sentinel", c_tr not in ("mte_pull", "urma_read")))
    c_pre_gend = bool(pol.get("combine_sentinel_pre_gend", True))
    gmm2_wm = int(pol.get("gmm2_watermark_hi", 2))
    allow_ring_wrap = bool(pol.get("allow_ring_wrap", False))

    if w_mode not in VALID_WEIGHTS_MODES:
        errs.append(f"invalid weights policy '{w_mode}'")
    if g_disp not in VALID_GMM_DISP:
        errs.append(f"invalid gmm_dispatcher '{g_disp}'")
    if shared_emit not in VALID_SHARED_EMIT:
        errs.append(f"invalid shared_emit '{shared_emit}'")
    if not (1 <= w_chunk <= 5):
        errs.append(f"weights_max_chunk_k32 ({w_chunk}) must be in [1, 5]")
    if g_disp == "external_aiv" and ns < 2:
        errs.append(f"gmm_dispatcher='external_aiv' requires ns >= 2, got ns={ns}")
    if not (1 <= gmm2_wm <= 8):
        errs.append(f"gmm2_watermark_hi ({gmm2_wm}) must be in [1, 8]")

    if not is_fused:
        if c_send_override < 0 or c_send_override > 15:
            errs.append(f"combine_send_workers ({c_send_override}) must be in [0, 15]")
        c_send = resolve_combine_send(nc, c_send_override)
        if c_send < 1 or c_send >= nc:
            errs.append(f"combine_send_workers ({c_send}) must satisfy 1 <= c_send < nc ({nc})")

        # 32 共享 QP 预算硬校验：D data [0..nd-1] + D abort [1] + C send [c_send] + C abort [1] <= 32
        qp_need = nd + 1 + c_send + 1
        if qp_need > 32:
            errs.append(f"QP budget overflow: nd({nd}) + c_send({c_send}) + 2 = {qp_need} > 32")
    else:
        c_send = 16
        qp_need = 32
        send_order = pol.get("send_order", "out_fm_first")
        c_intra = tr.get("combine_intra", "mesh")
        if send_order not in VALID_SEND_ORDERS:
            errs.append(f"invalid send_order '{send_order}'")
        if c_intra not in VALID_COMBINE_INTRA:
            errs.append(f"invalid combine_intra '{c_intra}'")
    qp_ports = tr.get("qp_ports", "auto")
    if qp_ports not in VALID_QP_PORTS:
        errs.append(f"invalid qp_ports '{qp_ports}'")

    # 1-hop Combine MtePull / UrmaRead 安全性静态守卫
    if c_tr in ("mte_pull", "urma_read"):
        if allow_ring_wrap:
            errs.append(f"combine transport '{c_tr}' requires non-wrapping block slots (allow_ring_wrap=false)")
        if c_sentinel:
            errs.append(f"combine transport '{c_tr}' requires combine_sentinel=false (locator-then-pull protocol)")
    if c_tr == "urma_read":
        ho = cfg.get("handoffs", {})
        w_ho_tmp = ho.get("w_to_c", "after_w_end")
        d_ho_tmp = ho.get("d_to_c", "after_d_end" if paradigm == "phase_handoff" else "none")
        eff_c = nc + (nw if w_ho_tmp != "none" else 0) + (nd if d_ho_tmp != "none" else 0)
        read_workers = max(0, eff_c - 1)
        if qp_need + read_workers > 32:
            errs.append(
                f"combine transport 'urma_read' dedicated QP overflow: "
                f"base_qps({qp_need}) + read_workers({read_workers}) = {qp_need + read_workers} > 32"
            )

    # 阶段移交边校验
    ho = cfg.get("handoffs", {})
    w_ho = ho.get("w_to_c", "after_g_end" if is_fused else "after_w_end")
    d_ho = ho.get("d_to_c", "after_d_end" if paradigm == "phase_handoff" else "none")
    s_ho = ho.get("s_to_c", "none")
    if w_ho not in VALID_HANDOFF_W:
        errs.append(f"invalid handoffs.w_to_c '{w_ho}'")
    if d_ho not in VALID_HANDOFF_D:
        errs.append(f"invalid handoffs.d_to_c '{d_ho}'")
    if s_ho not in VALID_HANDOFF_S:
        errs.append(f"invalid handoffs.s_to_c '{s_ho}'")
    if paradigm == "spatial_5pool" and d_ho != "none":
        errs.append("handoffs.d_to_c requires paradigm='phase_handoff'")
    if not is_fused and s_ho != "none":
        errs.append("handoffs.s_to_c currently requires paradigm='fused_dc32'")

    base_c = 32 if is_fused else nc
    total_c = base_c + (nw if w_ho != "none" else 0) + (ns if (is_fused and s_ho != "none") else 0) + (0 if is_fused else (nd if d_ho != "none" else 0))
    if total_c > 64:
        errs.append(f"effective Combine workers ({total_c}) exceeds 64 AIVs")
    if not is_fused and (w_ho != "none" or d_ho != "none") and nc < 2:
        errs.append("handoff to Combine requires nc >= 2")

    prune = cfg.get("compile_prune", {})
    if prune.get("only_bf16_no_rms", True) and (cfg.get("output_fp32", False) or cfg.get("enable_rms", False)):
        errs.append("compile_prune.only_bf16_no_rms conflicts with output_fp32/enable_rms")
    _ = c_pre_gend
    return (len(errs) == 0), errs


def compute_gmm_opt_mask(cfg: Dict[str, Any]) -> int:
    pol = cfg.get("policies", {})
    w_mode = pol.get("weights", "pair_wave_full")
    g_disp = pol.get("gmm_dispatcher", "external_aiv")
    mask = 0
    if pol.get("deferred_fix", True):
        mask |= 1
    if pol.get("l2_evict", False):
        mask |= 2
    if g_disp == "internal_aic0":
        mask |= 8
    if w_mode == "pair_wave_paced_ep64":
        mask |= (32 | 64 | 128)
    elif w_mode == "pair_wave_half_paced":
        mask |= (32 | 64)
    elif w_mode == "alt1x1_full":
        mask |= 16
    if pol.get("gmm2_wm2", True):
        mask |= 512
    if pol.get("gmm1_cap2", False):
        mask |= 1024
    return mask


def render_asc(cfg: Dict[str, Any]) -> str:
    ok, errs = validate_graph_config(cfg)
    if not ok:
        raise ValueError(f"Invalid MegaMoE modular graph '{cfg.get('name')}': " + "; ".join(errs))

    name = cfg["name"]
    paradigm = cfg.get("paradigm", "spatial_5pool")
    tr = cfg.get("transport", {})
    d_tr = tr.get("dispatch", "mte_push")
    c_tr = tr.get("combine", "mte_push")
    pol = cfg.get("policies", {})
    ho = cfg.get("handoffs", {})
    prune = cfg.get("compile_prune", {})

    w_mode = pol.get("weights", "pair_wave_full")
    g_disp = pol.get("gmm_dispatcher", "external_aiv")
    w_chunk = int(pol.get("weights_max_chunk_k32", 4))
    gmm2_wm = int(pol.get("gmm2_watermark_hi", 2))
    c_sentinel = 1 if bool(pol.get("combine_sentinel", c_tr not in ("mte_pull", "urma_read"))) else 0
    c_pre_gend = 1 if bool(pol.get("combine_sentinel_pre_gend", True)) else 0
    w_ho = ho.get("w_to_c", "after_g_end" if paradigm == "fused_dc32" else "after_w_end")
    d_ho = ho.get("d_to_c", "after_d_end" if paradigm == "phase_handoff" else "none")
    s_ho = ho.get("s_to_c", "none")
    prune_split32 = 0 if paradigm == "fused_dc32" else (1 if bool(prune.get("prune_split32", True)) else 0)
    only_bf16 = 1 if bool(prune.get("only_bf16_no_rms", True)) else 0
    d_mte_pull = 1 if d_tr == "mte_pull" else 0
    c_mte_pull = 1 if c_tr == "mte_pull" else 0
    c_urma_read = 1 if c_tr == "urma_read" else 0

    return f"""// Auto-generated by tools/megamoe_modular/gen_megamoe_graph.py from {name}.json
// Paradigm: {paradigm} | Transport: D={d_tr}, C={c_tr} | Weights: {w_mode}

#define DEEP_GEMM_MODULAR_PRUNE_SPLIT32 {prune_split32}
#define DEEP_GEMM_MODULAR_ONLY_BF16_NORMS {only_bf16}
#define DEEP_GEMM_MODULAR_DISPATCH_MTE_PULL {d_mte_pull}
#define DEEP_GEMM_MODULAR_COMBINE_MTE_PULL {c_mte_pull}
#define DEEP_GEMM_MODULAR_COMBINE_URMA_READ {c_urma_read}
#define DEEP_GEMM_COMBINE_SENTINEL_REDUCE {c_sentinel}
#define DEEP_GEMM_COMBINE_SENTINEL_PRE_GEND {c_pre_gend}
#define MEGAMOE_POOLED_GMM2_WATERMARK_HI {gmm2_wm}u

#include <deep_gemm/megamoe_modular/modular_kernel.hpp>

using GraphSpec_{name} = deep_gemm::megamoe_modular::MegaMoeGraphSpec<
    deep_gemm::megamoe_modular::{CPP_PARADIGM[paradigm]},
    deep_gemm::megamoe_modular::{CPP_WEIGHTS[w_mode]},
    deep_gemm::megamoe_modular::{CPP_GMM_DISP[g_disp]},
    deep_gemm::megamoe_modular::{CPP_HANDOFF[w_ho]},
    deep_gemm::megamoe_modular::{CPP_HANDOFF[d_ho]},
    deep_gemm::megamoe_modular::{CPP_HANDOFF[s_ho]},
    {w_chunk}u,
    false>;

extern "C" __global__ __mix__(1, 2) void megamoe_pooled_full5_stage4(
    deep_gemm::megamoe_pooled::RunConfig run
) {{
    deep_gemm::megamoe_modular::run_modular_megamoe_kernel<GraphSpec_{name}>(run);
}}
"""


def build_launch_args(cfg: Dict[str, Any]) -> List[str]:
    res = cfg.get("resources", {})
    tr = cfg.get("transport", {})
    pol = cfg.get("policies", {})
    ho = cfg.get("handoffs", {})
    paradigm = cfg.get("paradigm", "spatial_5pool")
    is_fused = (paradigm == "fused_dc32")
    w_ho = ho.get("w_to_c", "after_g_end" if is_fused else "after_w_end")
    d_ho = ho.get("d_to_c", "after_d_end" if paradigm == "phase_handoff" else "none")
    s_ho = ho.get("s_to_c", "none")
    args = [
        "--ng", str(res.get("ng", 32)),
        "--nw", str(res.get("nw", 16)),
        "--nd", str(res.get("nd", 32 if is_fused else 16)),
        "--ns", str(res.get("ns", 16)),
        "--nc", str(res.get("nc", 0 if is_fused else 16)),
        "--placement", str(res.get("placement", "legacy" if is_fused else "dual_die")),
        "--shared-emit", str(pol.get("shared_emit", "swiglu")),
        "--gmm-opt", str(compute_gmm_opt_mask(cfg)),
        "--w-handoff", "0" if w_ho == "none" else "1",
        "--d-handoff", "1" if (not is_fused and d_ho != "none") else "0",
        "--s-handoff", "1" if (is_fused and s_ho != "none") else "0",
    ]
    if is_fused:
        args.extend([
            "--split32", "1",
            "--intra-node", "urma",
            "--combine-intra", str(tr.get("combine_intra", "mesh")),
            "--send-order", str(pol.get("send_order", "out_fm_first")),
            "--rank-cq", str(int(pol.get("rank_cq", 1))),
        ])
    else:
        args.extend([
            "--dispatch-transport", str(tr.get("dispatch", "mte_push")),
            "--combine-transport", str(tr.get("combine", "mte_push")),
        ])
        c_send = int(pol.get("combine_send_workers", 0))
        if c_send > 0:
            args.extend(["--combine-send-workers", str(c_send)])
    qp_ports = tr.get("qp_ports", "auto")
    if qp_ports != "auto":
        args.extend(["--qp-ports", qp_ports])
    return args


def expand_and_prune_space() -> Dict[str, Any]:
    """展开完整 MegaMoE 声明式搜索空间并统计静态剪枝效率。"""
    t0 = time.perf_counter()
    paradigms = ["spatial_5pool", "phase_handoff"]
    core_splits = [
        (16, 16, 16, 16), (24, 16, 8, 16), (24, 12, 8, 20), (18, 16, 8, 22),
        (12, 24, 8, 20), (20, 20, 8, 16), (28, 20, 8, 8), (24, 24, 1, 15),
    ]
    d_transports = ["mte_push", "mte_pull", "urma_write", "hybrid"]
    c_transports = ["mte_push", "mte_pull", "urma_write", "hybrid"]
    w_modes = ["pair_wave_full", "w1_first_full", "expert_parallel"]
    c_sends = [2, 4, 8, 12]
    sentinels = [True, False]

    total = 0
    valid = 0
    reasons: Dict[str, int] = {}
    for par, (nw, nd, ns, nc), dt, ct, wm, cs, sent in itertools.product(
        paradigms, core_splits, d_transports, c_transports, w_modes, c_sends, sentinels
    ):
        total += 1
        cfg = {
            "name": f"cand_{total}",
            "paradigm": par,
            "resources": {"ng": 32, "nw": nw, "nd": nd, "ns": ns, "nc": nc, "placement": "dual_die"},
            "transport": {"dispatch": dt, "combine": ct},
            "policies": {"weights": wm, "gmm_dispatcher": "external_aiv", "combine_send_workers": cs, "combine_sentinel": sent},
            "handoffs": {"w_to_c": "after_w_end", "d_to_c": "after_d_end" if par == "phase_handoff" else "none"},
        }
        ok, errs = validate_graph_config(cfg)
        if ok:
            valid += 1
        else:
            key = errs[0]
            reasons[key] = reasons.get(key, 0) + 1
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "total_raw": total,
        "valid": valid,
        "pruned": total - valid,
        "prune_ratio": round((total - valid) / max(total, 1), 4),
        "validate_ms": round(dt_ms, 2),
        "top_prune_reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1])[:8]),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path)
    ap.add_argument("--config-dir", type=Path)
    ap.add_argument("--output-dir", type=Path)
    ap.add_argument("--validate-only", action="store_true")
    ap.add_argument("--space-stats", action="store_true")
    ap.add_argument("--print-launch-args", action="store_true")
    args = ap.parse_args(argv)

    if args.space_stats:
        print(json.dumps(expand_and_prune_space(), indent=2, ensure_ascii=False))
        return 0

    configs: List[Path] = []
    if args.config:
        configs.append(args.config)
    if args.config_dir:
        configs.extend(sorted(args.config_dir.glob("*.json")))
    if not configs:
        ap.error("provide --config, --config-dir, or --space-stats")

    failed = 0
    for path in configs:
        cfg = json.loads(path.read_text(encoding="utf-8"))
        ok, errs = validate_graph_config(cfg)
        if not ok:
            print(f"FAIL {path.name}: {errs}", file=sys.stderr)
            failed += 1
            continue
        if args.print_launch_args:
            print(f"{cfg['name']}: {' '.join(build_launch_args(cfg))}")
        if not args.validate_only and args.output_dir is not None:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            out_asc = args.output_dir / f"{cfg['name']}.asc"
            out_asc.write_text(render_asc(cfg), encoding="utf-8")
    if failed:
        return 1
    if args.validate_only:
        print(f"VALIDATED {len(configs)} modular MegaMoE static-graph configs cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
