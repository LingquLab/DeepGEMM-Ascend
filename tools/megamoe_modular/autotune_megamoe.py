#!/usr/bin/env python3
# Copyright (c) 2026, DeepGEMM Ascend contributors.
"""模块化 MegaMoE 多场景自动调优与精确 k-图子集遗憾（Regret）求解器。"""

import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple


def compute_multi_graph_regret(
    scenarios: List[str],
    results: Dict[str, Dict[str, float]],
    max_k: int = 4,
) -> Dict[str, Any]:
    """给定 {scenario: {graph_name: latency_us}}，穷举求解最优 k-图子集及其最大/平均相对遗憾。"""
    valid_scenarios = [s for s in scenarios if results.get(s)]
    all_graphs = sorted({g for s in valid_scenarios for g in results[s].keys()})
    oracle = {s: min(results[s].values()) for s in valid_scenarios}
    oracle_winner = {s: min(results[s].items(), key=lambda kv: kv[1])[0] for s in valid_scenarios}

    subsets: Dict[str, Any] = {}
    for k in range(1, min(max_k, len(all_graphs)) + 1):
        best_tuple = None
        best_key: Tuple[float, float] = (1e9, 1e9)
        best_detail: Dict[str, Any] = {}
        for comb in itertools.combinations(all_graphs, k):
            regrets = []
            picks = {}
            feasible = True
            for s in valid_scenarios:
                avail = [(g, results[s][g]) for g in comb if g in results[s]]
                if not avail:
                    feasible = False
                    break
                pick_g, pick_v = min(avail, key=lambda kv: kv[1])
                reg = (pick_v - oracle[s]) / oracle[s] * 100.0
                regrets.append(reg)
                picks[s] = {"graph": pick_g, "us": round(pick_v, 2), "regret_pct": round(reg, 2)}
            if not feasible:
                continue
            max_r = max(regrets)
            avg_r = sum(regrets) / len(regrets)
            key = (round(max_r, 4), round(avg_r, 4))
            if key < best_key:
                best_key = key
                best_tuple = comb
                best_detail = {
                    "graphs": list(comb),
                    "max_regret_pct": round(max_r, 2),
                    "avg_regret_pct": round(avg_r, 2),
                    "picks": picks,
                }
        if best_tuple is not None:
            subsets[f"k={k}"] = best_detail

    return {
        "num_scenarios": len(valid_scenarios),
        "num_graphs": len(all_graphs),
        "oracle": {s: {"graph": oracle_winner[s], "us": round(oracle[s], 2)} for s in valid_scenarios},
        "unique_oracle_winners": sorted(set(oracle_winner.values())),
        "subsets": subsets,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-json", type=Path, required=True,
                    help="JSON file with {'scenarios': [...], 'results': {scenario: {graph: us}}}")
    ap.add_argument("--max-k", type=int, default=4)
    ap.add_argument("--output-json", type=Path)
    args = ap.parse_args(argv)

    data = json.loads(args.input_json.read_text(encoding="utf-8"))
    scenarios = data.get("scenarios") or list(data["results"].keys())
    summary = compute_multi_graph_regret(scenarios, data["results"], max_k=args.max_k)
    text = json.dumps(summary, indent=2, ensure_ascii=False)
    print(text)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
