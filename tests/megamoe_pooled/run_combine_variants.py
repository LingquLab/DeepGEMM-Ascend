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
VARIANTS = {"v0": (0, 0, 32), "v1": (1, 0, 32), "v2": (0, 1, 32), "v3": (0, 0, 64)}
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
    env = dict(os.environ, COMBINE_R3=str(r3), COMBINE_M2=str(m2), COMBINE_WQE_BATCH=str(batch),
               COMBINE_SLICE_CHANNELS="0", COMBINE_TRACE="light" if light else "0")
    print(f"Build {name} R3={r3} M2={m2} WQE={batch} light={light}", flush=True)
    subprocess.run(["bash", str(BUILD), "build", str(folder)], check=True, env=env)
    (folder / "variant.json").write_text(json.dumps(
        {"variant": name, "flags": [r3, m2, batch], "light": light, "hashes": hashes(folder)}, indent=2) + "\n")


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
    port = args.port + (4 if light else list(VARIANTS).index(name))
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
        print(json.dumps({"variant": name, "flags": VARIANTS[name], "plan": plan}))
        return
    manifest = json.loads((folder / "variant.json").read_text())
    if manifest != {"variant": name, "flags": list(VARIANTS[name]), "light": light, "hashes": hashes(folder)}:
        raise ValueError(f"Rebuild {folder} before profiling")
    print(f"Run {name} on node {args.node_rank} port {port}", flush=True)
    if launcher.run(opts, plan):
        raise RuntimeError(f"Failed {name} on node {args.node_rank}")
    kernel = KERNEL + ("_light" if light else "")
    samples = {str(i["rank"]): durations(opts.log_dir / f"prof_{i['rank']}", kernel, total, warmup)
               for i in plan["processes"]}
    return {**manifest, "kernel": kernel, "port": port, "iterations": total, "warmup": warmup,
            "samples_us": samples}


def compare(paths):
    reports = sorted((json.loads(p.read_text()) for p in paths), key=lambda r: r["node"])
    if [r["node"] for r in reports] != [0, 1] or reports[0]["master"] != reports[1]["master"]:
        raise ValueError("Expected reports for nodes 0 and 1 from one pair")
    result = {}
    for name, flags in VARIANTS.items():
        a, b = (r["phases"][name] for r in reports)
        if (a["flags"] != list(flags) or a["light"] or a["kernel"] != KERNEL or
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
        stats["change_pct"] = 100 * (stats["p50_us"] / result["v0"]["p50_us"] - 1)
    print(json.dumps({"results": result, "fastest": min(result, key=lambda k: result[k]["p50_us"])}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("build", help="build all four plain Host/device pairs")
    run = commands.add_parser("run", help="profile all four plain variants or one light trace")
    run.add_argument("node_rank", type=int, choices=(0, 1))
    run.add_argument("master_addr")
    run.add_argument("--port", type=int, default=29930, help="first of five bootstrap ports")
    run.add_argument("--light", choices=VARIANTS, help="build and profile D6 for this variant only")
    run.add_argument("--dry-run", action="store_true")
    commands.add_parser("summary").add_argument("reports", type=Path, nargs=2)
    args = parser.parse_args()
    if args.action == "build":
        for name in VARIANTS:
            build(name)
    elif args.action == "summary":
        compare(args.reports)
    else:
        if not 1 <= args.port <= 65531:
            parser.error("base port must be between 1 and 65531")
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
        for name in ([args.light] if args.light else VARIANTS):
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
