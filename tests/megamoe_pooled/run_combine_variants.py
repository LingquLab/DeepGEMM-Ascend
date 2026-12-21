#!/usr/bin/env python3
# Copyright (c) 2026, DeepGEMM Ascend contributors.
"""Isolated EP16 Combine builds and per-rank msprof runs. Invoke on both hosts."""

import argparse
import csv
from decimal import Decimal, InvalidOperation
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile

import run_combine_distributed as launcher


# (R3, M2, WQE batch). Pin every switch, including the default R3.
VARIANTS = {"v0": (0, 0, 32), "v1": (1, 0, 32), "v2": (0, 1, 32), "v3": (0, 0, 64),
            "v4": (1, 0, 32), "v5": (1, 0, 32), "v6": (1, 0, 32), "v7": (1, 0, 32),
            "v8": (1, 0, 32), "v9": (1, 0, 32)}
# F1 / S6 / B4. Always pin all switches, including inherited environments.
OPTIMIZATIONS = {"v0": (0, 0, 0), "v1": (0, 0, 0), "v2": (0, 0, 0), "v3": (0, 0, 0),
                 "v4": (1, 0, 0), "v5": (0, 1, 0), "v6": (0, 0, 1), "v7": (1, 1, 1),
                 "v8": (1, 1, 0), "v9": (1, 0, 1)}
DEFAULT_VARIANTS = ("v1", "v4", "v5", "v6", "v7")
BUILD = Path(__file__).with_name("run_combine_distributed.sh").resolve()
ROOT = launcher.DEFAULT_BUILD_DIR / "variants"
KERNEL = "pooled_combine_snapshot"


def directory(name, light):
    return ROOT / (name + ("_light" if light else ""))


def hashes(folder):
    return {file: hashlib.sha256((folder / file).read_bytes()).hexdigest()
            for file in ("combine.o", "combine_distributed_host")}


def build(name, light=False):
    r3, m2, batch = VARIANTS[name]
    folder = directory(name, light)
    f1, s6, b4 = OPTIMIZATIONS[name]
    env = dict(os.environ, COMBINE_R3=str(r3), COMBINE_M2=str(m2), COMBINE_WQE_BATCH=str(batch),
               COMBINE_SLICE_CHANNELS="0", COMBINE_TRACE="light" if light else "0",
               COMBINE_F1=str(f1), COMBINE_S6=str(s6), COMBINE_B4=str(b4))
    print(f"Build {name} R3={r3} M2={m2} WQE={batch} F1={f1} S6={s6} B4={b4} light={light}", flush=True)
    subprocess.run(["bash", str(BUILD), "build", str(folder)], check=True, env=env)
    (folder / "variant.json").write_text(json.dumps(
        {"variant": name, "flags": [r3, m2, batch], "optimizations": [f1, s6, b4],
         "light": light, "hashes": hashes(folder)}, indent=2) + "\n")


def durations(folder, kernel, total, warmup):
    """Rank-local timestamps order launches. Clocks never enter the sample set."""
    files = sorted(folder.rglob("op_summary*.csv"))
    if not files:
        for project in folder.glob("PROF_*"):
            subprocess.run(["msprof", "--export=on", "--type=text", f"--output={project}"], check=True)
        files = sorted(folder.rglob("op_summary*.csv"))
    rows = []
    for path in files:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for raw in csv.DictReader(stream):
                row = {k.strip().lower(): (v or "").strip() for k, v in raw.items() if k}
                if not any(row.get(field) == kernel for field in ("name", "op name", "kernel name", "op type")):
                    continue
                start = Decimal(row["task start time(us)"])
                duration = float(row["task duration(us)"])
                if not start.is_finite() or not math.isfinite(duration) or duration <= 0:
                    raise ValueError(f"Invalid task timing in {path}")
                rows.append((start, duration))
    if len(rows) != total or len({start for start, _ in rows}) != total:
        raise ValueError(f"{folder} expected {total} distinct {kernel} tasks, found {len(rows)}")
    return [value for _, value in sorted(rows)[warmup:]]


def run_phase(args, name, root):
    light = args.light is not None
    folder = directory(name, light)
    total, warmup = (13, 3) if light else (30, 10)
    port = args.port + list(VARIANTS).index(name) + (len(VARIANTS) if light else 0)
    opts = launcher.parse_args(["--nnodes", "2", "--node-rank", str(args.node_rank),
        "--master-addr", args.master_addr, "--master-port", str(port), "--build-dir", str(folder),
        "--tokens", "256", "--topk", "6", "--hidden", "5120", "--aivs", "16", "--timeout", "600",
        "--iterations", str(total), "--warmup", str(warmup), "--clock-align", "1", "--clock-align-mode", "each"])
    plan = launcher.launch_plan(opts)
    opts.log_dir = root / name
    for item in plan["processes"]:
        output = opts.log_dir / f"prof_{item['rank']}"
        flags = ["--ai-core=on", "--aic-metrics=PipeUtilization"] if light else ["--ai-core=off"]
        item["argv"] = ["msprof", f"--output={output}", "--task-time=on", "--aicpu=off", *flags, *item["argv"]]
        if not args.dry_run:
            output.mkdir(parents=True)
    if args.dry_run:
        print(json.dumps({"variant": name, "flags": VARIANTS[name], "optimizations": OPTIMIZATIONS[name], "plan": plan}))
        return
    manifest = json.loads((folder / "variant.json").read_text())
    if manifest != {"variant": name, "flags": list(VARIANTS[name]), "optimizations": list(OPTIMIZATIONS[name]),
                    "light": light, "hashes": hashes(folder)}:
        raise ValueError(f"Rebuild {folder} before profiling")
    print(f"Run {name} on node {args.node_rank} port {port}", flush=True)
    if launcher.run(opts, plan):
        raise RuntimeError(f"Failed {name} on node {args.node_rank}")
    kernel = KERNEL + ("_light" if light else "")
    samples = {str(i["rank"]): durations(opts.log_dir / f"prof_{i['rank']}", kernel, total, warmup)
               for i in plan["processes"]}
    return {**manifest, "kernel": kernel, "port": port, "iterations": total, "warmup": warmup,
            "samples_us": samples}


def compare(paths, baseline="v1"):
    reports = sorted((json.loads(p.read_text()) for p in paths), key=lambda r: r["node"])
    if [r["node"] for r in reports] != [0, 1] or reports[0]["master"] != reports[1]["master"]:
        raise ValueError("Expected reports for nodes 0 and 1 from one pair")
    names = reports[0]["phases"].keys()
    if set(names) != set(reports[1]["phases"]) or baseline not in names or not names:
        raise ValueError("Expected matching phase sets containing the selected baseline")
    result = {}
    for name in names:
        flags = VARIANTS[name]
        a, b = (r["phases"][name] for r in reports)
        if (a["flags"] != list(flags) or a["optimizations"] != list(OPTIMIZATIONS[name]) or a["light"] or a["kernel"] != KERNEL or
                a["iterations"] != 30 or a["warmup"] != 10 or
                any(a[k] != b[k] for k in a if k != "samples_us")):
            raise ValueError(f"Different builds or measurement settings for {name}")
        samples = []
        for node, phase in enumerate((a, b)):
            for rank in range(node * 8, node * 8 + 8):
                values = phase["samples_us"][str(rank)]
                if len(values) != 20 or not all(math.isfinite(x) and x > 0 for x in values):
                    raise ValueError(f"Invalid {name} rank {rank} samples")
                samples.append(values)
        maxima = [max(epoch) for epoch in zip(*samples)]
        result[name] = {"p50_us": statistics.median(maxima), "mean_us": statistics.mean(maxima),
                        "p95_us": sorted(maxima)[math.ceil(.95 * len(maxima)) - 1]}
    for stats in result.values():
        stats["change_pct"] = 100 * (stats["p50_us"] / result[baseline]["p50_us"] - 1)
    print(json.dumps({"baseline": baseline, "results": result, "fastest": min(result, key=lambda k: result[k]["p50_us"])}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    build_parser = commands.add_parser("build", help="build selected plain Host/device pairs")
    build_parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=DEFAULT_VARIANTS)
    run = commands.add_parser("run", help="profile selected plain variants or one light trace")
    run.add_argument("node_rank", type=int, choices=(0, 1))
    run.add_argument("master_addr")
    port_count = 2 * len(VARIANTS)
    run.add_argument("--port", type=int, default=29930, help=f"base port; reserve {port_count} ports from this value")
    run.add_argument("--variants", nargs="+", choices=VARIANTS)
    run.add_argument("--light", choices=VARIANTS, help="build and profile D6 for this variant only")
    run.add_argument("--dry-run", action="store_true")
    summary = commands.add_parser("summary")
    summary.add_argument("reports", type=Path, nargs=2)
    summary.add_argument("--baseline", choices=VARIANTS, default="v1")
    args = parser.parse_args()
    if args.action == "build":
        for name in dict.fromkeys(args.variants):
            build(name)
    elif args.action == "summary":
        compare(args.reports, args.baseline)
    else:
        if args.light and args.variants:
            parser.error("--light and --variants are mutually exclusive")
        if not 1 <= args.port <= 65536 - port_count:
            parser.error(f"base port must be between 1 and {65536 - port_count}")
        root = ROOT
        if not args.dry_run:
            if not shutil.which("msprof"):
                parser.error("load CANN and add msprof to PATH")
            if args.light:
                build(args.light, True)
            ROOT.mkdir(parents=True, exist_ok=True)
            root = Path(tempfile.mkdtemp(prefix=f"node{args.node_rank}-", dir=ROOT))
            print(f"Logs {root}", flush=True)
        phases = {}
        for name in ([args.light] if args.light else dict.fromkeys(args.variants or DEFAULT_VARIANTS)):
            phases[name] = run_phase(args, name, root)
        if not args.dry_run:
            path = root / f"node{args.node_rank}.json"
            path.write_text(json.dumps({"node": args.node_rank, "master": args.master_addr, "phases": phases},
                                       indent=2) + "\n")
            print(f"Report {path}")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError, InvalidOperation, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
