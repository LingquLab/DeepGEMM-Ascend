#!/usr/bin/env python3
# Copyright (c) 2026, DeepGEMM Ascend contributors.
"""Build/profile consolidated Combine and D7 timelines on EP16."""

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
import threading

import combine_occupancy as occupancy
import combine_timeline
import run_combine_distributed as launcher


MODES = {
    "plain": {"trace": "0", "kernel": "pooled_combine_snapshot", "iterations": 30, "warmup": 10},
    "light": {"trace": "light", "kernel": "pooled_combine_snapshot_light", "iterations": 13, "warmup": 3},
    "full": {"trace": "1", "kernel": "pooled_combine_snapshot_trace", "iterations": 13, "warmup": 3},
    "d7": {"trace": "d7", "kernel": "pooled_combine_snapshot_d7", "iterations": 13, "warmup": 3},
    "d7-token": {"trace": "d7-token", "kernel": "pooled_combine_snapshot_d7_token", "iterations": 13, "warmup": 3},
}
BUILD = Path(__file__).with_name("run_combine_distributed.sh").resolve()
ROOT = launcher.DEFAULT_BUILD_DIR.parent / "pooled_combine_profile"
IMPLEMENTATION = "pooled-combine-i5"


def directory(mode):
    return ROOT / mode


def kernel_name(mode, settings):
    return MODES[mode]["kernel"]


def hashes(folder):
    return {name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
            for name in ("combine.o", "combine_distributed_host")}


def build(mode):
    folder = directory(mode)
    settings = {name: int(os.environ.get("COMBINE_" + name.upper(), "0"))
                for name in ("send_workers", "slice_channels")}
    env = dict(os.environ, COMBINE_TRACE=MODES[mode]["trace"])
    print(f"Build {mode}", flush=True)
    subprocess.run(["bash", str(BUILD), "build", str(folder)], check=True, env=env)
    (folder / "build.json").write_text(json.dumps(
        {"implementation": IMPLEMENTATION, "mode": mode, "settings": settings, "hashes": hashes(folder)},
        indent=2) + "\n")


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


def setup_host_us(folder, rank):
    logs = list(folder.glob(f"*/rank_{rank}.log"))
    if len(logs) != 1:
        raise ValueError(f"Expected one peer setup log for rank {rank}")
    rows = [line for line in logs[0].read_text(errors="replace").splitlines()
            if line.startswith("COMBINE_PEER_SETUP ")]
    if len(rows) != 1:
        raise ValueError(f"Expected one peer setup for rank {rank}")
    fields = dict(item.split("=") for item in rows[0].split()[1:])
    value = float(fields["setup_host_us"])
    if int(fields["rank"]) != int(rank) or fields["epoch"] != "1" or not math.isfinite(value) or value <= 0:
        raise ValueError(f"Invalid peer setup for rank {rank}")
    return value


def run_phase(args, root):
    mode = args.mode
    config = MODES[mode]
    folder = directory(mode)
    port = args.port + list(MODES).index(mode)
    nnodes = getattr(args, "nnodes", 2)
    tokens = getattr(args, "tokens", 256)
    topk = getattr(args, "topk", 6)
    hidden = getattr(args, "hidden", 5120)
    local_experts = getattr(args, "local_experts", 1)
    aivs = getattr(args, "aivs", 16)
    iterations = getattr(args, "iterations", None)
    if iterations is None:
        iterations = config["iterations"]
    warmup = getattr(args, "warmup", None)
    if warmup is None:
        warmup = config["warmup"]
    clock_align = getattr(args, "clock_align", 1)
    intra_urma = getattr(args, "intra_urma", None)
    if intra_urma is None:
        raw_intra = os.environ.get("COMBINE_INTRA_URMA", "0").strip() or "0"
        if raw_intra not in ("0", "1"):
            raise ValueError("COMBINE_INTRA_URMA must be 0 or 1")
        intra_urma = int(raw_intra)
    qp_ports = getattr(args, "qp_ports", None)
    if qp_ports is None:
        raw_ports = os.environ.get("COMBINE_QP_PORTS", "auto").strip() or "auto"
        if raw_ports not in ("auto", "six"):
            raise ValueError("COMBINE_QP_PORTS must be auto or six")
        qp_ports = raw_ports
    timeout = getattr(args, "timeout", 600)
    opts = launcher.parse_args(["--nnodes", str(nnodes), "--node-rank", str(args.node_rank),
        "--master-addr", args.master_addr, "--master-port", str(port), "--build-dir", str(folder),
        "--tokens", str(tokens), "--topk", str(topk), "--hidden", str(hidden),
        "--local-experts", str(local_experts), "--aivs", str(aivs), "--timeout", str(timeout),
        "--iterations", str(iterations), "--warmup", str(warmup),
        "--clock-align", str(clock_align), "--clock-align-mode", "each",
        "--intra-urma", str(intra_urma), "--qp-ports", qp_ports])
    plan = launcher.launch_plan(opts)
    opts.log_dir = root / mode
    for item in plan["processes"]:
        output = opts.log_dir / f"prof_{item['rank']}"
        metrics = ["--ai-core=on", "--aic-metrics=PipeUtilization"] if mode != "plain" else ["--ai-core=off"]
        item["argv"] = ["msprof", f"--output={output}", "--task-time=on", "--aicpu=off", *metrics, *item["argv"]]
        if not args.dry_run:
            output.mkdir(parents=True)
    if args.dry_run:
        print(json.dumps({"mode": mode, "plan": plan}))
        return
    manifest = json.loads((folder / "build.json").read_text())
    if (manifest["implementation"] != IMPLEMENTATION or manifest["mode"] != mode or
            manifest["hashes"] != hashes(folder)):
        raise ValueError(f"Rebuild {folder} before profiling")

    for name in ("send_workers", "slice_channels"):
        value = os.environ.get("COMBINE_" + name.upper())
        if value is not None and int(value) != manifest["settings"].get(name, 0):
            raise ValueError(f"Rebuild {folder} with {name}={value} before profiling")

    preflight = occupancy.wait_idle()
    records = []
    stop = threading.Event()
    watcher = threading.Thread(target=occupancy.watch_phase, args=(os.getpid(), stop, records))
    watcher.start()
    try:
        status = launcher.run(opts, plan)
    finally:
        stop.set()
        watcher.join()
        monitor = occupancy.watch_summary(records)
        (opts.log_dir / "occupancy.json").write_text(json.dumps(
            {"preflight": preflight, "samples": records, "summary": monitor}, indent=2) + "\n")
    if status:
        raise RuntimeError(f"Failed {mode} on node {args.node_rank}")
    if not monitor["performance_valid"]:
        raise RuntimeError(f"Invalid occupancy observations; see {opts.log_dir / 'occupancy.json'}")
    kernel = kernel_name(mode, manifest["settings"])
    all_samples = {str(item["rank"]): durations(opts.log_dir / f"prof_{item['rank']}", kernel,
                                               iterations, 0)
                   for item in plan["processes"]}
    samples = {rank: values[warmup:] for rank, values in all_samples.items()}
    report = {**manifest, "node": args.node_rank, "nnodes": nnodes, "master": args.master_addr, "port": port,
              "tokens": tokens, "topk": topk, "hidden": hidden, "local_experts": local_experts,
              "aivs": aivs, "clock_align": clock_align, "intra_urma": intra_urma, "qp_ports": qp_ports,
              "kernel": kernel, "iterations": iterations, "warmup": warmup,
              "first_us": {rank: values[0] for rank, values in all_samples.items()},
              "samples_us": samples, "monitor": monitor}
    report["setup_host_us"] = {rank: setup_host_us(opts.log_dir, rank) for rank in samples}
    report["setup_device_us"] = {rank: durations(opts.log_dir / f"prof_{rank}",
                                                 "pooled_combine_prepare_peers", 1, 0)[0]
                                 for rank in samples}
    if mode.startswith("d7"):
        report["timeline"] = combine_timeline.collect(opts.log_dir, map(int, samples),
                                                       warmup, iterations, aivs=aivs)
    elif mode == "full":
        report["full_timeline"] = combine_timeline.collect_full(opts.log_dir, map(int, samples),
                                                                warmup, iterations, aivs=aivs)
    return report


def summarize(paths):
    reports = sorted((json.loads(p.read_text()) for p in paths), key=lambda r: r["node"])
    nnodes = reports[0].get("nnodes", len(reports)) if reports else 0
    if not reports or len(reports) != nnodes or [r["node"] for r in reports] != list(range(nnodes)):
        raise ValueError(f"Expected reports for nodes 0..{nnodes - 1}")
    a = reports[0]
    keys = ("implementation", "mode", "master", "port", "settings", "hashes", "kernel", "iterations", "warmup")
    opt_keys = ("nnodes", "tokens", "topk", "hidden", "local_experts", "aivs", "clock_align",
                "intra_urma", "qp_ports")
    for b in reports[1:]:
        if any(a[key] != b[key] for key in keys) or any(a.get(key) != b.get(key) for key in opt_keys):
            raise ValueError("Different builds or measurement settings")
    if a["implementation"] != IMPLEMENTATION:
        raise ValueError("Different builds or measurement settings")
    if a["kernel"] != kernel_name(a["mode"], a["settings"]) or a["iterations"] <= a["warmup"] or a["warmup"] < 0:
        raise ValueError("Unexpected measurement settings")
    count = a["iterations"] - a["warmup"]
    ranks = []
    for node, report in enumerate(reports):
        if not report["monitor"]["performance_valid"]:
            raise ValueError("Report contains invalid occupancy observations")
        if set(report["samples_us"]) != {str(r) for r in range(node * 8, node * 8 + 8)}:
            raise ValueError("Expected exactly eight local rank sample lists")
        for rank in range(node * 8, node * 8 + 8):
            values = report["samples_us"][str(rank)]
            if len(values) != count or not all(math.isfinite(v) and v > 0 for v in values):
                raise ValueError(f"Invalid rank {rank} samples")
            ranks.append(values)
    maxima = [max(epoch) for epoch in zip(*ranks)]
    result = {"implementation": IMPLEMENTATION, "mode": a["mode"], "nnodes": nnodes, "world_size": nnodes * 8,
            "tokens": a.get("tokens", 256), "topk": a.get("topk", 6), "hidden": a.get("hidden", 5120),
            "local_experts": a.get("local_experts", 1), "aivs": a.get("aivs", 16),
            "intra_urma": a.get("intra_urma", 0), "qp_ports": a.get("qp_ports", "auto"), "samples": count,
            "epoch_maxima_us": maxima, "min_us": min(maxima), "p50_us": statistics.median(maxima),
            "mean_us": statistics.mean(maxima), "p95_us": sorted(maxima)[math.ceil(.95 * count) - 1],
            "max_us": max(maxima), "stddev_us": statistics.pstdev(maxima)}
    result["settings"] = a["settings"]
    # The default implementation records setup and first invocation
    # separately from the steady-state sample set.
    metrics = ("first_us", "setup_host_us", "setup_device_us")
    for metric in metrics:
        for report in reports:
            if (set(report.get(metric, {})) != set(report["samples_us"]) or
                    not all(math.isfinite(v) and v > 0 for v in report[metric].values())):
                raise ValueError(f"Missing or invalid {metric}")
        result[metric] = max(max(r[metric].values()) for r in reports)
    if a["mode"].startswith("d7"):
        result.update(combine_timeline.summarize(reports))
    elif a["mode"] == "full" and all("full_timeline" in r for r in reports):
        result.update(combine_timeline.summarize_full(reports))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    build_parser = commands.add_parser("build", help="build one Host/device mode")
    build_parser.add_argument("--mode", choices=MODES, default="plain")
    run = commands.add_parser("run", help="profile one mode with occupancy monitoring")
    run.add_argument("node_rank", type=int)
    run.add_argument("master_addr")
    run.add_argument("--nnodes", type=int, default=2)
    run.add_argument("--tokens", type=int, default=256)
    run.add_argument("--topk", type=int, default=6)
    run.add_argument("--hidden", type=int, default=5120)
    run.add_argument("--local-experts", type=int, default=1)
    run.add_argument("--aivs", type=int, default=16)
    run.add_argument("--iterations", type=int)
    run.add_argument("--warmup", type=int)
    run.add_argument("--clock-align", type=int, choices=(0, 1), default=1)
    run.add_argument("--intra-urma", type=int, choices=(0, 1), default=None,
                     help="route same-node peers over TileXR URMA (defaults to COMBINE_INTRA_URMA or 0)")
    run.add_argument("--qp-ports", choices=("auto", "six"), default=None,
                     help="cross-node QP port split: auto (6+2 on world>=32) or six (all 6-port)")
    run.add_argument("--timeout", type=int, default=600)
    run.add_argument("--mode", choices=MODES, default="plain")
    run.add_argument("--port", type=int, default=29930, help="base of five mode ports")
    run.add_argument("--dry-run", action="store_true")
    commands.add_parser("summary").add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args()
    if args.action == "build":
        build(args.mode)
    elif args.action == "summary":
        print(json.dumps(summarize(args.reports), indent=2))
    else:
        if not 1 <= args.nnodes <= 32 or not 0 <= args.node_rank < args.nnodes:
            parser.error("require 1 <= nnodes <= 32 and 0 <= node_rank < nnodes")
        if not 1 <= args.port <= 65535 - list(MODES).index(args.mode):
            parser.error("base port plus mode offset must fit a TCP port")
        if not args.dry_run and (not shutil.which("msprof") or not shutil.which("npu-smi")):
            parser.error("load CANN and add msprof and npu-smi to PATH")
        root = ROOT
        if not args.dry_run:
            ROOT.mkdir(parents=True, exist_ok=True)
            root = Path(tempfile.mkdtemp(prefix=f"node{args.node_rank}-", dir=ROOT))
            print(f"Logs {root}", flush=True)
        report = run_phase(args, root)
        if not args.dry_run:
            path = root / f"node{args.node_rank}.json"
            path.write_text(json.dumps(report, indent=2) + "\n")
            print(f"Report {path}")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError, InvalidOperation, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
