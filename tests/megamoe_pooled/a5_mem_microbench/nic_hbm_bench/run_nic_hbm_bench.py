#!/usr/bin/env python3
"""Multi-rank launcher & Markdown report generator for Ascend A5 NIC-vs-HBM Microbenchmark.

Examples:
  # 1. Single-node 2P quick test (NPUs 0,1 via 32-QP URMA):
  python3 run_nic_hbm_bench.py --nnodes 1 --node-rank 0 --local-ranks 2 --device-ids 0,1 --suite quick

  # 2. Single-node 2P full fine-grained sweep + MegaMoE e0 5280B:
  python3 run_nic_hbm_bench.py --nnodes 1 --node-rank 0 --local-ranks 2 --device-ids 0,1 --suite full

  # 3. Single-node 8P full-card saturation (all 8 NPUs in 4 pairs):
  python3 run_nic_hbm_bench.py --nnodes 1 --node-rank 0 --local-ranks 8 --suite quick

  # 4. 2-node cross-node optical CLOS NIC test (run identically on node 0 & node 1):
  python3 run_nic_hbm_bench.py --nnodes 2 --node-rank ${NODE_RANK} --local-ranks 2 \
      --master-addr <NODE0_IP> --master-port 29800 --suite full
"""

import argparse
import csv
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys


def csv_to_markdown(csv_path: Path, md_path: Path, header_note: str):
    rows = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
    with md_path.open("w", encoding="utf-8") as out:
        out.write("# Ascend A5 NIC-vs-HBM 访存带宽争抢量化测试报告\n\n")
        out.write(f"> {header_note}\n\n")
        out.write("| Group | Case | Dir | QP | MsgB | Side | AIV Probe | Ac | AIC | NIC p50 (us) | NIC p95 (us) | Post (us) | CQE (us) | NIC BW (GB/s) | TX Int (GB/s) | RX Int (GB/s) | Slowdown |\n")
        out.write("| :--- | :--- | :--- | ---: | ---: | :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n")
        for r in rows:
            tx_int = float(r["tx_int_aiv_gbps"]) + float(r["tx_int_aic_gbps"])
            rx_int = float(r["rx_int_aiv_gbps"]) + float(r["rx_int_aic_gbps"])
            post_us = r.get("nic_post_p50_us", "-")
            cqe_us = r.get("nic_cqe_p50_us", "-")
            out.write(
                f"| {r['group']} | `{r['case_name']}` | {r['traffic']} | {r['nic_qps']} | {r['msg_bytes']} | "
                f"{r['int_side']} | {r['int_aiv_probe']} | {r['int_aiv_cores']} | {r['int_aic_kind']} | "
                f"{r['nic_p50_us']} | {r['nic_p95_us']} | {post_us} | {cqe_us} | **{r['nic_bw_gbps']}** | "
                f"{tx_int:.1f} | {rx_int:.1f} | **{float(r['nic_slowdown_pct']):+.1f}%** |\n"
            )


def main():
    script_dir = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nnodes", type=int, default=1)
    ap.add_argument("--node-rank", type=int, default=0)
    ap.add_argument("--local-ranks", type=int, default=2, help="even number for 1-node (2/4/8), 1..8 for multi-node")
    ap.add_argument("--device-ids", default="", help="comma-separated physical NPU IDs, e.g. 0,1 or 4,5,6,7")
    ap.add_argument("--master-addr", default="127.0.0.1")
    ap.add_argument("--master-port", type=int, default=29800)
    ap.add_argument("--domain", type=int, default=0)
    ap.add_argument("--transport", choices=("clos", "mesh"), default="clos")
    ap.add_argument("--qp-ports", choices=("auto", "six"), default="auto")
    ap.add_argument("--suite", choices=("quick", "full", "e0"), default="quick")
    ap.add_argument("--wqe-store", choices=("wt", "notalloc"), default="wt",
                    help="SQ ring store L2 cache mode: wt (kWriteThroughShare) or notalloc (NOTALLOC_CLEAN)")
    ap.add_argument("--nic-qps", type=int, default=8)
    ap.add_argument("--total-mb", type=int, default=32)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--trials", type=int, default=7)
    ap.add_argument("--cold-l2", type=int, choices=(0, 1), default=1)
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--build-dir", type=Path, default=script_dir / "build")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--tag", default="nic_hbm")
    ap.add_argument("--skip-build", action="store_true")
    args = ap.parse_args()

    world = args.nnodes * args.local_ranks
    if world < 2 or (world % 2) != 0:
        ap.error(f"world_size (nnodes * local_ranks = {world}) must be even and >= 2")

    if args.device_ids:
        dev_ids = [int(x.strip()) for x in args.device_ids.split(",") if x.strip()]
        if len(dev_ids) != args.local_ranks:
            ap.error(f"--device-ids count ({len(dev_ids)}) must equal --local-ranks ({args.local_ranks})")
    else:
        dev_ids = list(range(args.local_ranks))

    if not args.skip_build:
        subprocess.run(["bash", str(script_dir / "build.sh"), str(args.build_dir)], check=True)

    host_bin = args.build_dir / "nic_hbm_bench_host"
    kern_bin = args.build_dir / "nic_hbm_bench.o"
    if not host_bin.exists() or not kern_bin.exists():
        sys.exit(f"Missing build artifacts in {args.build_dir}; run build.sh first.")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.out_dir or (script_dir / "results" / f"{args.tag}_{args.transport}_{world}p_{ts}")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "nic_hbm_results.csv"
    out_md = out_dir / "nic_hbm_results.md"

    procs = []
    log_files = []
    for lr in range(args.local_ranks):
        global_rank = args.node_rank * args.local_ranks + lr
        cmd = [
            str(host_bin),
            "--binary", str(kern_bin),
            "--nnodes", str(args.nnodes),
            "--node-rank", str(args.node_rank),
            "--local-ranks", str(args.local_ranks),
            "--local-rank", str(lr),
            "--device-id", str(dev_ids[lr]),
            "--master-addr", args.master_addr,
            "--master-port", str(args.master_port),
            "--domain", str(args.domain),
            "--transport", args.transport,
            "--qp-ports", args.qp_ports,
            "--suite", args.suite,
            "--wqe-store", args.wqe_store,
            "--nic-qps", str(args.nic_qps),
            "--total-mb", str(args.total_mb),
            "--warmup", str(args.warmup),
            "--trials", str(args.trials),
            "--cold-l2", str(args.cold_l2),
            "--timeout", str(args.timeout),
        ]
        if global_rank == 0:
            cmd += ["--out-csv", str(out_csv)]

        log_p = out_dir / f"rank_{global_rank}.log"
        lf = log_p.open("w", encoding="utf-8")
        log_files.append((global_rank, log_p, lf))
        # Stream rank 0 to stdout as well as log file
        if global_rank == 0:
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        else:
            p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, text=True)
        procs.append((global_rank, p, lf))

    # Mirror rank 0 live output
    if procs and procs[0][0] == 0:
        _, p0, lf0 = procs[0]
        assert p0.stdout is not None
        for line in p0.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lf0.write(line)
            lf0.flush()

    failed = []
    for gr, p, lf in procs:
        rc = p.wait()
        lf.close()
        if rc != 0:
            failed.append((gr, rc))

    if failed:
        print(f"\n[ERROR] Ranks failed: {failed}. Inspect logs in {out_dir}", file=sys.stderr)
        for gr, rc in failed:
            lp = out_dir / f"rank_{gr}.log"
            if lp.exists():
                print(f"--- tail {lp} ---", file=sys.stderr)
                print(lp.read_text(encoding="utf-8", errors="replace")[-2000:], file=sys.stderr)
        sys.exit(1)

    if args.node_rank == 0 and out_csv.exists():
        note = (
            f"world={world} ({args.nnodes}N x {args.local_ranks}P), transport={args.transport}, "
            f"wqe_store={args.wqe_store}, suite={args.suite}, nic_qps={args.nic_qps}, "
            f"bulk={args.total_mb} MiB, cold_l2={args.cold_l2}, trials={args.trials}"
        )
        csv_to_markdown(out_csv, out_md, note)
        print(f"\nDONE!\n  CSV : {out_csv}\n  MD  : {out_md}")


if __name__ == "__main__":
    main()
