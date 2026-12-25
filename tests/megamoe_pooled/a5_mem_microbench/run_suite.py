#!/usr/bin/env python3
"""Run Ascend A5 single-NPU memory contention microbenchmark suite and format Markdown tables."""

import argparse
import csv
import io
import re
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path


def check_npu_idle(device_id: int) -> bool:
    """Use Ascend A5 single-column npu-smi regex (avoids M12 train.py false-clean bug)."""
    try:
        out = subprocess.check_output(["npu-smi", "info"], text=True, stderr=subprocess.STDOUT)
    except Exception as exc:
        print(f"[WARN] Could not run npu-smi info: {exc}", file=sys.stderr)
        return True

    # Ascend A5 process line format: | <npu_id> | <pid> | <process_name> | <mem_mb> | ...
    busy = []
    pat = re.compile(r"^\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*([^|]+?)\s*\|\s*(\d+)\s*\|")
    for line in out.splitlines():
        m = pat.match(line.strip())
        if m and int(m.group(1)) == device_id:
            busy.append((m.group(2), m.group(3).strip(), m.group(4)))
    if busy:
        print(f"[ERROR] NPU device {device_id} is NOT idle! Running processes: {busy}", file=sys.stderr)
        print("        Aborting to avoid M12 background contention (pass --force to override).", file=sys.stderr)
        return False
    return True


def format_markdown(csv_text: str, device_id: int, step_arg: str, trials: int) -> str:
    reader = csv.DictReader(io.StringIO(csv_text))
    by_step = defaultdict(list)
    for row in reader:
        by_step[row["step"]].append(row)

    lines = [
        f"# Ascend A5 单卡访存与缓存竞争微基准测试报告",
        "",
        f"- 时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 设备：`NPU {device_id}` | 运行步骤：`--step {step_arg}` | 每点重复：`trials={trials}`",
        "",
    ]

    cols = [
        ("case_name", "Case"),
        ("dut_cores", "DUT核"),
        ("dut_mode", "模式"),
        ("cold_l2", "冷L2"),
        ("int_probe", "干扰探针"),
        ("int_cores", "干扰核"),
        ("int_bw_gbps", "干扰实测(GB/s)"),
        ("dut_p50_us", "p50(us)"),
        ("dut_p95_us", "p95(us)"),
        ("core_skew_us", "核极差(us)"),
        ("dut_bw_gbps", "DUT带宽(GB/s)"),
        ("aux_a_us", "AuxA(us)"),
        ("aux_b_us", "AuxB(us)"),
        ("delta_vs_base_us", "Δ(us)"),
        ("slowdown_pct", "掉速(%)"),
    ]

    for step_name, rows in by_step.items():
        lines.append(f"## {step_name}")
        lines.append("")
        lines.append("| " + " | ".join(label for _, label in cols) + " |")
        lines.append("| " + " | ".join("---" for _ in cols) + " |")
        for r in rows:
            lines.append("| " + " | ".join(r.get(k, "") for k, _ in cols) + " |")
        lines.append("")

    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Ascend A5 single-NPU memory microbenchmark suite")
    parser.add_argument("--build-dir", default=".build", help="Directory containing mem_microbench.o and host binary")
    parser.add_argument("--device", type=int, default=0, help="Target NPU device ID")
    parser.add_argument("--step", default="all",
                        choices=["all", "0", "0c", "1", "2", "3", "4", "4d", "5", "6"],
                        help="Step to run")
    parser.add_argument("--trials", type=int, default=15, help="Measured trials per point")
    parser.add_argument("--out-dir", default="results", help="Directory to write CSV and Markdown report")
    parser.add_argument("--force", action="store_true", help="Skip npu-smi idle check")
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    build_dir = (script_dir / args.build_dir) if not Path(args.build_dir).is_absolute() else Path(args.build_dir)
    host_bin = build_dir / "mem_microbench_host"
    kernel_o = build_dir / "mem_microbench.o"

    if not host_bin.is_file() or not kernel_o.is_file():
        print(f"[ERROR] Missing build outputs in {build_dir}. Run ./build.sh first.", file=sys.stderr)
        return 1

    if not args.force and not check_npu_idle(args.device):
        return 2

    cmd = [str(host_bin), str(kernel_o), str(args.device), "--step", args.step, "--trials", str(args.trials)]
    print(f"[RUN] {' '.join(cmd)}", file=sys.stderr)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        return proc.returncode

    out_dir = (script_dir / args.out_dir) if not Path(args.out_dir).is_absolute() else Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = out_dir / f"a5_mem_bench_step{args.step}_{ts}.csv"
    md_path = out_dir / f"a5_mem_bench_step{args.step}_{ts}.md"

    csv_path.write_text(proc.stdout, encoding="utf-8")
    md_text = format_markdown(proc.stdout, args.device, args.step, args.trials)
    md_path.write_text(md_text, encoding="utf-8")

    print(f"[SAVED] CSV: {csv_path}", file=sys.stderr)
    print(f"[SAVED] MD : {md_path}", file=sys.stderr)
    print(md_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
