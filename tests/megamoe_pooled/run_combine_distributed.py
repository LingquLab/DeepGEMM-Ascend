#!/usr/bin/env python3
# Copyright (c) 2026, DeepGEMM Ascend contributors.
"""Launch eight native pooled Combine ranks on one NPU host and retain logs.

Run once per host with the same case and bootstrap address. The native Host
runner owns ACL/TileXR resources; this launcher owns only its local subprocesses.
"""

import argparse
from datetime import datetime, timezone
import ipaddress
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time


LOCAL_RANKS = 8
MAX_U32 = (1 << 32) - 1
DEFAULT_BUILD_DIR = Path(__file__).resolve().parents[2] / ".build" / "pooled_combine"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nnodes", type=int, default=1, help="number of hosts, 1 through 32")
    parser.add_argument("--node-rank", type=int, default=0, help="this host's index, starting at zero")
    parser.add_argument("--master-addr", help="rank-zero host IPv4 address; defaults to 127.0.0.1 for one host")
    parser.add_argument("--master-port", type=int, default=29600, help="TileXR bootstrap base port")
    parser.add_argument("--domain", type=int, default=0, help="TileXR domain added to the base port")
    parser.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD_DIR)
    parser.add_argument("--log-dir", type=Path, help="parent directory for a fresh run's rank logs")
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--topk", type=int, default=6)
    parser.add_argument("--hidden", type=int, default=5120)
    parser.add_argument("--local-experts", type=int, default=1)
    parser.add_argument("--shared", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--aivs", type=int, default=16, help="C-pool AIV count, 1 through 61")
    parser.add_argument("--iterations", type=int, default=2, help="total rounds including warmup")
    parser.add_argument("--warmup", type=int, default=0, help="rounds before the first measured launch")
    parser.add_argument("--clock-align", type=int, choices=(0, 1), default=1,
                        help="enable device clock calibration and release")
    parser.add_argument("--clock-align-mode", choices=("each", "once"), default="each",
                        help="gate each measured launch or only the first one")
    parser.add_argument("--clock-align-lead-us", type=int, default=200000)
    parser.add_argument("--intra-urma", choices=("auto", "0", "mte", "1", "clos", "2", "mesh"), default=None,
                        help="same-node transport: auto (default: FullMesh 7x1 URMA on nnodes>=2 & aivs>=32, else CLOS URMA), 2/mesh, 1/clos, or 0/mte (defaults to COMBINE_INTRA_URMA or auto)")
    parser.add_argument("--qp-ports", choices=("auto", "mixed", "six"), default=None,
                        help="cross-node QP port split: auto (mixed on multiple nodes), mixed (6+2) or six (all 6-port); defaults to COMBINE_QP_PORTS or auto")
    parser.add_argument("--timeout", type=int, default=180, help="positive integer seconds for this node's launch")
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--rms", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="print the eight rank commands without launching")
    args = parser.parse_args(argv)
    if not 1 <= args.nnodes <= 32:
        parser.error("--nnodes must be between 1 and 32 (8 through 256 NPUs)")
    if not 0 <= args.node_rank < args.nnodes:
        parser.error("--node-rank must be in [0, nnodes)")
    if args.master_addr is None:
        if args.nnodes != 1:
            parser.error("--master-addr is required for multiple hosts")
        args.master_addr = "127.0.0.1"
    try:
        master = ipaddress.IPv4Address(args.master_addr)
    except ipaddress.AddressValueError:
        parser.error("--master-addr must be an IPv4 address")
    if master.is_unspecified or master.is_multicast or (args.nnodes > 1 and master.is_loopback):
        parser.error("--master-addr must be a reachable unicast address; multiple hosts cannot use loopback")
    args.master_addr = str(master)
    if not 1 <= args.master_port <= 65535 or not 0 <= args.domain <= 65535 - args.master_port:
        parser.error("--master-port must be in [1, 65535] and port + domain must fit in 65535")
    if not 0 <= args.tokens <= MAX_U32 - 2 or not 1 <= args.topk <= 32:
        parser.error("--tokens must be in [0, UINT32_MAX-2] and --topk must be in [1, 32]")
    if not 0 < args.hidden <= MAX_U32 or args.hidden % 1024:
        parser.error("--hidden must be a positive uint32 multiple of 1024")
    if not 1 <= args.local_experts <= 512:
        parser.error("--local-experts must be in [1, 512]")
    if not 1 <= args.aivs <= 61:
        parser.error("--aivs must be in [1, 61]; other pool placeholders use three AIVs")
    if not 0 < args.iterations <= MAX_U32 or not 0 < args.timeout <= MAX_U32 // 1000:
        parser.error("--iterations must be a positive uint32; --timeout must fit uint32 milliseconds")
    if not 0 <= args.warmup < args.iterations or not 1000 <= args.clock_align_lead_us <= 9000000:
        parser.error("require 0 <= warmup < iterations and 1000 <= clock-align-lead-us <= 9000000")
    if args.intra_urma is None:
        raw_intra = os.environ.get("COMBINE_INTRA_URMA", "auto").strip() or "auto"
        if raw_intra not in ("auto", "0", "mte", "1", "clos", "2", "mesh"):
            parser.error("COMBINE_INTRA_URMA must be auto, 0/mte, 1/clos, or 2/mesh")
        args.intra_urma = raw_intra
    if args.intra_urma in ("0", "mte"):
        args.intra_urma = 0
    elif args.intra_urma in ("1", "clos"):
        args.intra_urma = 1
    elif args.intra_urma in ("2", "mesh"):
        if args.aivs < 32:
            parser.error("--intra-urma mesh requires --aivs >= 32")
        args.intra_urma = 2
    else:
        args.intra_urma = 2 if (args.nnodes >= 2 and args.aivs >= 32) else 1
    if args.qp_ports is None:
        raw_ports = os.environ.get("COMBINE_QP_PORTS", "auto").strip() or "auto"
        if raw_ports not in ("auto", "mixed", "six"):
            parser.error("COMBINE_QP_PORTS must be auto, mixed or six")
        args.qp_ports = raw_ports
    args.build_dir = args.build_dir.expanduser().resolve()
    if args.log_dir is not None:
        args.log_dir = args.log_dir.expanduser().resolve()
    return args


def launch_plan(args):
    binary = args.build_dir / "combine.o"
    runner = args.build_dir / "combine_distributed_host"
    processes = []
    for local_rank in range(LOCAL_RANKS):
        command = [str(runner), "--binary", str(binary)]
        for option, value in (
            ("nnodes", args.nnodes), ("node-rank", args.node_rank),
            ("local-rank", local_rank), ("master-addr", args.master_addr),
            ("master-port", args.master_port), ("domain", args.domain),
            ("tokens", args.tokens), ("topk", args.topk), ("hidden", args.hidden),
            ("local-experts", args.local_experts),
            ("shared", args.shared), ("aivs", args.aivs),
            ("iterations", args.iterations), ("timeout", args.timeout),
            ("warmup", args.warmup), ("clock-align", args.clock_align),
            ("clock-align-lead-us", args.clock_align_lead_us), ("clock-align-mode", args.clock_align_mode),
            ("intra-urma", args.intra_urma), ("qp-ports", args.qp_ports),
        ):
            command.extend(("--" + option, str(value)))
        if args.fp32:
            command.append("--fp32")
        if args.rms:
            command.append("--rms")
        processes.append({"local_rank": local_rank, "rank": args.node_rank * LOCAL_RANKS + local_rank,
                          "argv": command})
    return {"nnodes": args.nnodes, "node_rank": args.node_rank,
            "world_size": args.nnodes * LOCAL_RANKS,
            "master_addr": args.master_addr, "master_port": args.master_port,
            "domain": args.domain, "bootstrap_port": args.master_port + args.domain,
            "iterations": args.iterations, "warmup": args.warmup, "clock_align": args.clock_align,
            "clock_align_mode": args.clock_align_mode, "clock_align_lead_us": args.clock_align_lead_us,
            "intra_urma": args.intra_urma, "qp_ports": args.qp_ports, "processes": processes}


def stop_processes(processes):
    """Bound cleanup to process groups created by this launcher."""
    errors = []
    for process in processes:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 1.0
    while any(process.poll() is None for process in processes) and time.monotonic() < deadline:
        time.sleep(0.05)
    # Signal every owned group: a child can exit while a descendant remains.
    for process in processes:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 2.0
    for process in processes:
        try:
            process.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            errors.append(f"process {process.pid} did not terminate")
    return errors


def check_pass(path, rank, world, iterations):
    expected = f"POOLED_COMBINE_PASS rank={rank} world={world} iterations={iterations}"
    with path.open(encoding="utf-8", errors="replace") as log:
        return sum(line.rstrip("\r\n") == expected for line in log) == 1


def run(args, plan):
    if os.name != "posix":
        raise RuntimeError("run the native launcher on the Linux NPU host; --dry-run works without it")
    runner, binary = args.build_dir / "combine_distributed_host", args.build_dir / "combine.o"
    if not runner.is_file() or not os.access(runner, os.X_OK) or not binary.is_file():
        raise RuntimeError("build combine_distributed_host and combine.o first using run_combine_distributed.sh")
    log_parent = args.log_dir if args.log_dir is not None else args.build_dir / "logs"
    log_parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    directory = Path(tempfile.mkdtemp(prefix=f"node{args.node_rank}-{stamp}-", dir=log_parent))
    (directory / "launch.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    processes, logs, paths = [], [], []
    deadline = time.monotonic() + args.timeout
    try:
        for item in plan["processes"]:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"node launch exceeded {args.timeout} second deadline")
            path = directory / f"rank_{item['rank']}.log"
            log = path.open("wb")
            logs.append(log)
            paths.append(path)
            env = {**os.environ, "RANK": str(item["rank"]), "RANK_SIZE": str(plan["world_size"])}
            processes.append(subprocess.Popen(item["argv"], stdin=subprocess.DEVNULL, stdout=log,
                                              stderr=subprocess.STDOUT, env=env, start_new_session=True))
        while True:
            codes = [process.poll() for process in processes]
            for item, code in zip(plan["processes"], codes):
                if code is not None and code != 0:
                    raise RuntimeError(f"rank {item['rank']} exited with status {code}")
            if time.monotonic() >= deadline:
                raise TimeoutError(f"node launch exceeded {args.timeout} second deadline")
            if all(code is not None for code in codes):
                for item, path in zip(plan["processes"], paths):
                    if not check_pass(path, item["rank"], plan["world_size"], args.iterations):
                        raise RuntimeError(f"rank {item['rank']} has no unique matching final PASS marker")
                result = {"status": "PASS", "scope": "local_node", "node_rank": args.node_rank,
                          "world_size": plan["world_size"], "iterations": args.iterations,
                          "ranks": [item["rank"] for item in plan["processes"]], "log_dir": str(directory)}
                break
            time.sleep(0.05)
    except (OSError, RuntimeError, KeyboardInterrupt) as error:
        result = {"status": "FAIL", "scope": "local_node", "node_rank": args.node_rank,
                  "reason": str(error) or "interrupted", "log_dir": str(directory)}
        cleanup_errors = stop_processes(processes)
        if cleanup_errors:
            result["cleanup_errors"] = cleanup_errors
    finally:
        for log in logs:
            log.close()
    (directory / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result), file=sys.stdout if result["status"] == "PASS" else sys.stderr)
    return 0 if result["status"] == "PASS" else 1


def main(argv=None):
    args = parse_args(argv)
    plan = launch_plan(args)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0

    def interrupted(_signum, _frame):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        return run(args, plan)
    except (OSError, RuntimeError) as error:
        print(str(error), file=sys.stderr)
        return 1
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    sys.exit(main())
