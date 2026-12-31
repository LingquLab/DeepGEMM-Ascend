#!/usr/bin/env python3
# Copyright (c) 2026, DeepGEMM Ascend contributors.
"""Launch native FULL 5-POOL (D+W+G+S+C) MegaMoE v2 ranks on one NPU host.

Run once per host with identical shape/benchmark arguments and bootstrap address:
  - EP8  (1 node  x 8 NPUs): --nnodes 1 --node-rank 0
  - EP16 (2 nodes x 8 NPUs): --nnodes 2 --node-rank 0..1 --master-addr <IP0>
  - EP32 (4 nodes x 8 NPUs): --nnodes 4 --node-rank 0..3 --master-addr <IP0>
  - EP64 (8 nodes x 8 NPUs): --nnodes 8 --node-rank 0..7 --master-addr <IP0>

No Torch, MPI, or HCCL required; uses Python 3 standard library + native ACL/TileXR binary.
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


MAX_U32 = (1 << 32) - 1
GMM2_FIFO = 1 << 13
TASK_MIRROR = 1 << 14
WSG_BULK_DONE = 1 << 18
DEFAULT_BUILD_DIR = Path(__file__).resolve().parents[2] / ".build" / "pooled_full5"


def combine_send_workers(nc: int) -> int:
    if nc == 1:
        return 1
    return 8 if nc > 16 else nc // 2


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nnodes", type=int, default=1, help="number of hosts, 1..32 (4=32P, 8=64P)")
    parser.add_argument("--node-rank", type=int, default=0, help="this host's index, 0..nnodes-1")
    parser.add_argument("--local-ranks", type=int, default=8, help="NPUs per host, 1..8 (default 8)")
    parser.add_argument("--device-ids", help="optional comma-separated physical NPU IDs (passed via --device-id)")
    parser.add_argument("--master-addr", help="rank-zero host IPv4 address (defaults to 127.0.0.1 for 1 node)")
    parser.add_argument("--master-port", type=int, default=29700, help="TileXR bootstrap base port")
    parser.add_argument("--domain", type=int, default=0, help="TileXR domain added to base port")
    parser.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD_DIR)
    parser.add_argument("--log-dir", type=Path, help="parent directory for this run's rank logs")

    # MoE shape parameters
    parser.add_argument("--tokens", type=int, default=256, help="BS per rank (e.g. 32, 256, 512, 1024)")
    parser.add_argument("--tmax", type=int, default=0, help="max tokens per rank (0 = max(tokens, 64))")
    parser.add_argument("--local-experts", type=int, default=6, help="L per rank (E = world * L; 6 for 64P/384E, 12 for 32P/384E)")
    parser.add_argument("--topk", type=int, default=6, help="P (1..32)")
    parser.add_argument("--shared", type=int, choices=(0, 1, 2), default=1, help="F shared experts (0, 1, 2)")
    parser.add_argument("--hidden", type=int, default=5120, help="H (multiple of 512)")
    parser.add_argument("--intermediate", type=int, default=2304, help="I (multiple of 256)")
    parser.add_argument("--block-slots", type=int, default=0, help="B ring slots (0 = auto generous sizing)")
    parser.add_argument("--route", choices=("balanced", "empty-last"), default="balanced")

    # 96-core 5-pool split (default 32G + 16W + 16D + 16S + 16C = 96 cores, 0 idle)
    parser.add_argument("--ng", type=int, default=32, help="Pool G AIC cores (1..32)")
    parser.add_argument("--nw", type=int, default=16, help="Pool W AIV cores")
    parser.add_argument("--nd", type=int, default=None, help="Pool D AIV cores (default 16, or 32 with --split32 1)")
    parser.add_argument("--ns", type=int, default=16, help="Pool S AIV cores")
    parser.add_argument("--nc", type=int, default=None, help="Pool C AIV cores (default 16, or 0 with --split32 1)")

    # Communication & verification & timing options
    parser.add_argument("--intra-node", choices=("auto", "mte", "urma"), default="auto",
                        help="auto (urma for tokens>=256 when FullMesh is ready, else mte) | mte | urma")
    parser.add_argument("--combine-intra", choices=("mte", "clos", "mesh"), default=None,
                        help="Combine intra-node transport (split32 supports mte, clos, or 7x1 FullMesh mesh)")
    parser.add_argument("--qp-ports", choices=("auto", "mixed", "six"), default="auto",
                        help="auto = mixed for Split32 or multiple nodes; mixed = 6+2 ports; six = only 6-port QPs")
    parser.add_argument("--batch-metadata", choices=("auto", "0", "1"), default="auto")
    parser.add_argument("--shared-emit", choices=("swiglu", "dispatch"), default="swiglu",
                        help="which pool emits early zero-copy shared blocks (swiglu fast-start or dispatch)")
    parser.add_argument("--split32", type=int, choices=(0, 1), default=0,
                        help="fuse 32-core split Dispatch (16TX+16RX) + Combine (16Send+16Reduce) on last 32 AIVs")
    parser.add_argument("--send-order", choices=("flat", "out_fm_first", "in_first"), default="flat",
                        help="split32 send order (default flat avoids WPool Ring3 2-phase stall)")
    parser.add_argument("--rank-cq", type=int, choices=(0, 1), default=0,
                        help="split32 Phase0->Phase1 rank_cq barrier (0=per_qp default, 1=rank_cq)")
    parser.add_argument("--verify", type=int, choices=(0, 1), default=1,
                        help="1 = run 2-epoch end-to-end X->Y verification before timing; 0 = timing only")
    parser.add_argument("--warmup", type=int, default=2, help="unmeasured benchmark warmup rounds")
    parser.add_argument("--iterations", type=int, default=5, help="total benchmark rounds including warmup")
    parser.add_argument("--clock-align", type=int, choices=(0, 1), default=1)
    parser.add_argument("--clock-align-mode", choices=("each", "once"), default="each")
    parser.add_argument("--clock-align-lead-us", type=int, default=200000)
    parser.add_argument("--cold-l2", type=int, choices=(0, 1), default=0,
                        help="1 = flush 256 MiB HBM buffer before each benchmark launch")
    parser.add_argument("--profile", type=int, choices=(0, 1), default=0,
                        help="1 = run unified 5-pool (D+W+G+S+C) hardware cycle profiler on final iteration")
    parser.add_argument("--gmm-opt", type=int, default=3187397091,
                        help="bitmask: 1=deferred_fix, 2=l2_evict, 4=auto_l2_keep_z, 8=disable_aiv_disp(AIC0), 16=w_alt1x1, 32=w_half_e2+, 64=w_wait_dend_e4+, 128=w_quarter_e23_w1e2_half, 256=legacy_gmm2_sched, 512=no_aic_self_start, 1024=no_zero_delay_shared, 2048=w_skip_expand(verify0), 4096=routed_over_shared, 8192=gmm1_cap4, 16384=w_full_smooth, 32768=skip_mte2_retire, 65536=balanced_dc32_poolmap, 131072=w_half_domain_n, 262144=g_strict_half_domain, 524288=parity_split_n, 1048576=g_routed_strict_only, 2097152=g_soft_tail_steal, 4194304=swiglu_gu_drop, 8388608=w_store_last_victim, 16777216=w_simt_barrier, 33554432=legacy_spsc, 67108864=g_safe_weight_drop, 134217728=g_spsc_1word64_d3, 268435456=swiglu_half_a, 536870912=auto_l2_znac_stealnak, 1073741824=w_ring2, 2147483648=w_ring3 (default 3187397091)")
    parser.add_argument("--gmm-tail-flush", type=int, choices=(0, 1), default=None,
                        help="override Opt 1 Routed->Shared immediate Fixpipe flush (host default 1)")
    parser.add_argument("--combine-prebuild", type=int, choices=(0, 1), default=None,
                        help="override Combine full-epoch UB WQE prebuild + gd_only scan (host default 1)")
    parser.add_argument("--combine-ro-noso", type=int, choices=(0, 1), default=None,
                        help="override Combine sentinel RO 0x01 + 0-SO + tail 0x2D NOP CQE (host default 1)")
    parser.add_argument("--combine-reduce-safe", type=int, choices=(0, 1), default=None,
                        help="override Combine Reduce safe fallback to 4B probe + fine tail chunks (host default 1)")
    parser.add_argument("--combine-fast-send", type=int, choices=(0, 1), default=None,
                        help="override Combine Send g_done_bitmap tight wait + single-block scalar patch (host default 1)")
    parser.add_argument("--combine-fast-finish", type=int, choices=(0, 1), default=None,
                        help="override Combine S0 SIMT block_free + lean finish + final-block GMM2 flush (host default 1)")
    parser.add_argument("--combine-ready-ring", type=int, choices=(0, 1), default=None,
                        help="override Batch 2/3 O6b 1-word c_ready_ring (host default 1; pass 0 for A/B)")
    parser.add_argument("--w-rotate", type=int, choices=(0, 4, 8), default=8,
                        help="Pool W half-domain baton-relay rotation: 0=off, 4=4-AIV active, 8=8-AIV active (default 8)")
    parser.add_argument("--w-rotate-gran", type=int, default=2,
                        help="Pool W baton-relay N512 columns per handoff [1..15] (default 2)")
    parser.add_argument("--w-rotate-fast-e0", type=int, choices=(0, 1), default=0,
                        help="1 = all W AIVs expand task 0 (W1[0]) before entering baton-relay rotation")
    parser.add_argument("--w-rotate-strict", type=int, choices=(0, 1), default=0,
                        help="1 = strict drain_writes + completion before baton handoff")
    parser.add_argument("--w-rotate-backoff", type=int, choices=(0, 1, 2, 3), default=0,
                        help="Pool W baton-relay poll backoff code: 0=64, 1=256, 2=512, 3=1024 cycles")
    parser.add_argument("--wsg-unified", type=int, choices=(0, 1), default=0,
                        help="1 = enable unified 1-AIV SIMT scheduler for W+S+G (kWsgPaceFlagUnifiedSched)")
    parser.add_argument("--wsg-mte2", type=int, choices=(0, 1), default=0,
                        help="1 = read the current 2 KiB completion page with MTE2 in unified WSG")
    parser.add_argument("--task-mirror", type=int, choices=(0, 1), default=0,
                        help="1 = publish one worker-major 4 KiB UB task mirror via MTE3")
    parser.add_argument("--gmm2-fifo", type=int, choices=(0, 1), default=0,
                        help="1 = retain three fully ready routed GMM2 blocks until all GMM1 tiles are issued")
    parser.add_argument("--w-pace-cyc", type=int, default=0,
                        help="Pool W K32 pacing period in cycles (1 GHz; 0=off, e.g. 585 for 14 GB/s)")
    parser.add_argument("--s-pace-cyc", type=int, default=0,
                        help="Pool S GU-tile pacing period in cycles (1 GHz; 0=off)")
    parser.add_argument("--w-pace-flags", type=int, default=0,
                        help="bitmask: 1=fastE0, 2=W1 first victim, 16=flat W, 32=block ActReady, "
                             "64=depth 4 and early shutdown, 256=SIMT poll, 1024=tail shared G2, "
                             "2048=shared steal, 4096=SIMT push, 8192=GMM2 FIFO, "
                             "16384=4 KiB task mirror, 32768=unified WSG, "
                             "262144=WSG MTE2 completion page")
    parser.add_argument("--act-ring-slots", type=int, default=0,
                        help="0 = full B slots; >0 = compact activation ring mod act_ring_slots")
    parser.add_argument("--profile-dir", type=Path,
                        help="directory for cluster summary & Perfetto Chrome Trace JSONs (default: <run_log_dir>/profile)")
    parser.add_argument("--timeout", type=int, default=300, help="per-node timeout in seconds")
    parser.add_argument("--fp32", action="store_true", help="FP32 output_y instead of BF16")
    parser.add_argument("--rms", action="store_true", help="enable Combine fused RMSNorm")
    parser.add_argument("--force-urma", action="store_true",
                        help="force cross-node 32-QP URMA path even for same-node peers (self-test)")
    parser.add_argument("--msprof-dir", type=Path, help="optional directory to wrap each rank with msprof")
    parser.add_argument("--dry-run", action="store_true", help="print launch plan JSON without executing")

    args = parser.parse_args(argv)
    if not 1 <= args.nnodes <= 32:
        parser.error("--nnodes must be in [1, 32]")
    if not 1 <= args.local_ranks <= 8:
        parser.error("--local-ranks must be in [1, 8]")
    world = args.nnodes * args.local_ranks
    if world > 256:
        parser.error("nnodes * local-ranks must be <= 256")
    if not 0 <= args.node_rank < args.nnodes:
        parser.error("--node-rank must be in [0, nnodes)")
    if args.master_addr is None:
        if args.nnodes != 1:
            parser.error("--master-addr is required when --nnodes > 1")
        args.master_addr = "127.0.0.1"
    try:
        master = ipaddress.IPv4Address(args.master_addr)
    except ipaddress.AddressValueError:
        parser.error("--master-addr must be an IPv4 address")
    if master.is_unspecified or master.is_multicast or (args.nnodes > 1 and master.is_loopback):
        parser.error("--master-addr must be a reachable unicast IPv4 address for multi-host runs")
    args.master_addr = str(master)
    if not 1 <= args.master_port <= 65535 or not 0 <= args.domain <= 65535 - args.master_port:
        parser.error("--master-port + --domain must fit in [1, 65535]")
    if not 0 <= args.tokens <= MAX_U32:
        parser.error("--tokens out of uint32 range")
    if args.tmax != 0 and args.tmax < args.tokens:
        parser.error("--tmax must be 0 or >= --tokens")
    if not 1 <= args.local_experts <= 512:
        parser.error("--local-experts must be in [1, 512]")
    if not 1 <= args.topk <= 32 or args.topk > world * args.local_experts:
        parser.error("--topk must be in [1, min(32, world * local-experts)]")
    if not 1 <= args.w_rotate_gran <= 15:
        parser.error("--w-rotate-gran must be in [1, 15]")
    if args.hidden <= 0 or args.hidden % 512 != 0:
        parser.error("--hidden must be a positive multiple of 512")
    if args.intermediate <= 0 or args.intermediate % 256 != 0:
        parser.error("--intermediate must be a positive multiple of 256")
    if not 1 <= args.ng <= 32:
        parser.error("--ng must be in [1, 32]")
    if args.nd is None:
        args.nd = 32 if args.split32 else 16
    if args.nc is None:
        args.nc = 0 if args.split32 else 16
    fused_dc32 = bool(args.split32 or (args.nd == 32 and args.nc == 0))
    if fused_dc32:
        args.split32 = 1
        if args.local_ranks != 8:
            parser.error("Split32 requires 8 ranks per node")
        if world > 64 or args.local_experts > 16:
            parser.error("--split32 requires 1..8 nodes and at most 16 local experts")
        if args.nd != 32 or args.nc != 0:
            parser.error("--split32 fused D+C requires --nd 32 and --nc 0")
        if args.nw < 1 or args.ns < 1 or (args.nw + args.ns) > 32:
            parser.error("--split32 fused D+C requires nw >= 1, ns >= 1, and nw + ns <= 32")
        if args.shared > 0 and args.shared_emit != "swiglu":
            parser.error("--split32 with --shared > 0 requires --shared-emit swiglu")
    else:
        if any(x < 1 for x in (args.nw, args.nd, args.ns, args.nc)) or (args.nw + args.nd + args.ns + args.nc) > 64:
            parser.error("require nw,nd,ns,nc >= 1 and nw + nd + ns + nc <= 64")
        c_send = combine_send_workers(args.nc)
        if args.nd + 1 + c_send + 1 > 32:
            parser.error(f"nd ({args.nd}) + c_send ({c_send}) + 2 exceeds 32 shared TileXR QPs")
    if any(v < 0 or v > MAX_U32 for v in (args.w_pace_cyc, args.s_pace_cyc, args.w_pace_flags)):
        parser.error("pacing periods and flags must be unsigned 32-bit integers")
    if args.batch_metadata == "auto" and (args.route == "empty-last" or args.tokens == 0):
        args.batch_metadata = "0"
    unified = args.wsg_unified or (args.w_pace_flags & (1 << 15))
    if args.wsg_mte2:
        args.w_pace_flags |= WSG_BULK_DONE
    if args.w_pace_flags & WSG_BULK_DONE and not unified:
        parser.error("MTE2 completion polling requires unified WSG")
    if args.w_pace_flags & ((1 << 16) | (1 << 17)):
        parser.error("bits 16 and 17 were removed. Unified WSG always uses SIMT for issue and retirement")
    if args.task_mirror:
        args.w_pace_flags |= TASK_MIRROR
    if unified and args.w_pace_flags & TASK_MIRROR:
        parser.error("unified WSG publishes directly to worker rings")
    if (args.w_pace_flags & TASK_MIRROR) and (args.w_pace_flags & 4096):
        parser.error("MTE3 task mirror and SIMT push select different task publishers")
    if args.gmm2_fifo:
        args.w_pace_flags |= GMM2_FIFO
    if unified or args.w_pace_flags & GMM2_FIFO:
        if args.act_ring_slots or 0 < args.block_slots <= 3:
            parser.error("GMM2 FIFO requires full activation storage and at least four block slots")
    if unified or args.act_ring_slots or (args.w_pace_flags & (32 | GMM2_FIFO | TASK_MIRROR)):
        if args.gmm_opt & 8 or args.ns < 2 or args.local_experts > 16 or args.block_slots > 128:
            parser.error("WSG and one-word task options require an external dispatcher, L <= 16, B <= 128")
        if unified and (args.nw > 16 or args.ns > 16):
            parser.error("Unified WSG requires nw and ns <= 16")
        if not unified and not (args.gmm_opt & (1 << 27)):
            parser.error("one-word task options require SPSC-1W or unified WSG")
    if args.act_ring_slots < 0 or (args.block_slots and args.act_ring_slots > args.block_slots):
        parser.error("--act-ring-slots must fit the block slots")
    if args.act_ring_slots > 0 and (args.gmm_opt & ((1 << 30) | (1 << 31))) != 0:
        parser.error("--act-ring-slots cannot be combined with WPool Ring2/3 under interleaved distributed Dispatch")
    if args.act_ring_slots and args.shared:
        if args.shared_emit != "swiglu" or not (args.w_pace_flags & 1024) or args.act_ring_slots < 2:
            parser.error("--act-ring-slots with shared experts requires SwiGLU emission, "
                         "tail shared G2 (1024), and space for routed blocks")
    if args.combine_intra == "mesh" and not fused_dc32:
        parser.error("--combine-intra mesh requires --split32 1")
    if not 1 <= args.iterations <= MAX_U32 or not 0 <= args.warmup < args.iterations:
        parser.error("require 0 <= warmup < iterations")
    if not 1000 <= args.clock_align_lead_us <= 9000000:
        parser.error("--clock-align-lead-us must be in [1000, 9000000]")
    if not 1 <= args.timeout <= MAX_U32 // 1000:
        parser.error("--timeout out of range")
    if args.device_ids is not None:
        ids = [tok.strip() for tok in args.device_ids.split(",") if tok.strip()]
        if len(ids) != args.local_ranks or any(not tok.isdigit() for tok in ids) or len(set(ids)) != len(ids):
            parser.error("--device-ids must list exactly --local-ranks unique non-negative integer NPU IDs")
        args.device_ids = ",".join(ids)
    args.build_dir = args.build_dir.expanduser().resolve()
    if args.log_dir is not None:
        args.log_dir = args.log_dir.expanduser().resolve()
    if args.msprof_dir is not None:
        args.msprof_dir = args.msprof_dir.expanduser().resolve()
    if args.profile_dir is not None:
        args.profile_dir = args.profile_dir.expanduser().resolve()
    return args


def launch_plan(args, resolved_profile_dir=None):
    binary = args.build_dir / ("full5_distributed_profiled.o" if args.profile else "full5_distributed.o")
    runner = args.build_dir / "full5_distributed_host"
    world = args.nnodes * args.local_ranks
    processes = []
    dev_list = [int(x) for x in args.device_ids.split(",")] if args.device_ids is not None else list(range(args.local_ranks))
    for local_rank in range(args.local_ranks):
        global_rank = args.node_rank * args.local_ranks + local_rank
        dev_id = dev_list[local_rank]
        cmd = [str(runner), "--binary", str(binary)]
        for opt, val in (
            ("nnodes", args.nnodes), ("node-rank", args.node_rank),
            ("local-ranks", args.local_ranks), ("local-rank", local_rank),
            ("device-id", dev_id),
            ("master-addr", args.master_addr), ("master-port", args.master_port),
            ("domain", args.domain), ("tokens", args.tokens), ("tmax", args.tmax),
            ("local-experts", args.local_experts), ("topk", args.topk),
            ("shared", args.shared), ("hidden", args.hidden),
            ("intermediate", args.intermediate), ("block-slots", args.block_slots),
            ("route", args.route), ("ng", args.ng), ("nw", args.nw),
            ("nd", args.nd), ("ns", args.ns), ("nc", args.nc),
            ("intra-node", args.intra_node), ("qp-ports", args.qp_ports), ("batch-metadata", args.batch_metadata),
            ("verify", args.verify), ("warmup", args.warmup),
            ("iterations", args.iterations), ("clock-align", args.clock_align),
            ("clock-align-mode", args.clock_align_mode),
            ("clock-align-lead-us", args.clock_align_lead_us),
            ("cold-l2", args.cold_l2), ("profile", args.profile), ("gmm-opt", args.gmm_opt),
            ("w-rotate", args.w_rotate), ("timeout", args.timeout),
        ):
            cmd.extend((f"--{opt}", str(val)))
        pdir = resolved_profile_dir if resolved_profile_dir is not None else args.profile_dir
        if args.profile and pdir is not None:
            cmd.extend(("--profile-dir", str(pdir)))
        if args.w_rotate:
            cmd.extend([
                "--w-rotate-gran", str(args.w_rotate_gran),
                "--w-rotate-fast-e0", str(args.w_rotate_fast_e0),
                "--w-rotate-strict", str(args.w_rotate_strict),
                "--w-rotate-backoff", str(args.w_rotate_backoff),
            ])
        if args.wsg_unified:
            cmd.extend(["--wsg-unified", str(args.wsg_unified)])
        if args.w_pace_cyc:
            cmd.extend(["--w-pace-cyc", str(args.w_pace_cyc)])
        if args.s_pace_cyc:
            cmd.extend(["--s-pace-cyc", str(args.s_pace_cyc)])
        if args.w_pace_flags:
            cmd.extend(["--w-pace-flags", str(args.w_pace_flags)])
        if args.act_ring_slots:
            cmd.extend(["--act-ring-slots", str(args.act_ring_slots)])
        if args.shared_emit != "swiglu":
            cmd.extend(["--shared-emit", args.shared_emit])
        if args.split32:
            cmd.extend(["--split32", str(args.split32), "--send-order", args.send_order, "--rank-cq", str(args.rank_cq)])
        if args.fp32:
            cmd.append("--fp32")
        if args.rms:
            cmd.append("--rms")
        if args.force_urma:
            cmd.append("--force-urma")
        if args.combine_intra is not None:
            cmd.extend(["--combine-intra", args.combine_intra])
        if args.gmm_tail_flush is not None:
            cmd.extend(["--gmm-tail-flush", str(args.gmm_tail_flush)])
        if args.combine_prebuild is not None:
            cmd.extend(["--combine-prebuild", str(args.combine_prebuild)])
        if args.combine_ro_noso is not None:
            cmd.extend(["--combine-ro-noso", str(args.combine_ro_noso)])
        if args.combine_reduce_safe is not None:
            cmd.extend(["--combine-reduce-safe", str(args.combine_reduce_safe)])
        if args.combine_fast_send is not None:
            cmd.extend(["--combine-fast-send", str(args.combine_fast_send)])
        if args.combine_fast_finish is not None:
            cmd.extend(["--combine-fast-finish", str(args.combine_fast_finish)])
        if args.combine_ready_ring is not None:
            cmd.extend(["--combine-ready-ring", str(args.combine_ready_ring)])

        if args.msprof_dir is not None:
            prof_out = args.msprof_dir / f"rank_{global_rank}"
            argv = [
                "msprof", "--ai-core=off", "--task-time=l0",
                f"--output={prof_out}",
                f"--application={' '.join(cmd)}",
            ]
        else:
            argv = cmd
        processes.append({"local_rank": local_rank, "rank": global_rank, "argv": argv})

    return {
        "nnodes": args.nnodes,
        "node_rank": args.node_rank,
        "local_ranks": args.local_ranks,
        "world_size": world,
        "total_experts": world * args.local_experts,
        "master_addr": args.master_addr,
        "master_port": args.master_port,
        "domain": args.domain,
        "bootstrap_port": args.master_port + args.domain,
        "tokens": args.tokens,
        "local_experts": args.local_experts,
        "topk": args.topk,
        "shared": args.shared,
        "cores": {"G": args.ng, "W": args.nw, "D": args.nd, "S": args.ns, "C": args.nc},
        "verify": args.verify,
        "warmup": args.warmup,
        "iterations": args.iterations,
        "cold_l2": args.cold_l2,
        "profile": args.profile,
        "clock_align": args.clock_align,
        "processes": processes,
    }


def stop_processes(processes):
    errors = []
    for proc in processes:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 1.5
    while any(proc.poll() is None for proc in processes) and time.monotonic() < deadline:
        time.sleep(0.05)
    for proc in processes:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 2.0
    for proc in processes:
        try:
            proc.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            errors.append(f"process {proc.pid} did not terminate")
    return errors


def check_pass(path: Path, rank: int, world: int, iterations: int) -> bool:
    expected = f"POOLED_FULL5_PASS rank={rank} world={world} iterations={iterations}"
    with path.open(encoding="utf-8", errors="replace") as log:
        return sum(line.rstrip("\r\n") == expected for line in log) == 1


def extract_rank0_summary(path: Path):
    summary = {}
    if not path.is_file():
        return summary
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith(("FULL5_CONFIG ", "FULL5_VERIFY ", "FULL5_BENCH_SUMMARY ")):
            key = line.split(" ", 1)[0]
            summary.setdefault(key, []).append(line)
    return summary


def run(args, plan):
    if os.name != "posix":
        raise RuntimeError("run the native launcher on a Linux NPU host; --dry-run works anywhere")
    runner = args.build_dir / "full5_distributed_host"
    binary = args.build_dir / ("full5_distributed_profiled.o" if args.profile else "full5_distributed.o")
    if not runner.is_file() or not os.access(runner, os.X_OK) or not binary.is_file():
        raise RuntimeError(f"build {runner.name} and {binary.name} first with run_full5_distributed.sh")

    log_parent = args.log_dir if args.log_dir is not None else args.build_dir / "logs"
    log_parent.mkdir(parents=True, exist_ok=True)
    if args.msprof_dir is not None:
        args.msprof_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    directory = Path(tempfile.mkdtemp(prefix=f"full5-node{args.node_rank}-{stamp}-", dir=log_parent))
    if args.profile:
        pdir = args.profile_dir if args.profile_dir is not None else (directory / "profile")
        pdir.mkdir(parents=True, exist_ok=True)
        plan = launch_plan(args, resolved_profile_dir=pdir)
    (directory / "launch.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

    processes, logs, paths = [], [], []
    deadline = time.monotonic() + args.timeout
    try:
        for item in plan["processes"]:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"node launch exceeded {args.timeout}s deadline")
            path = directory / f"rank_{item['rank']}.log"
            log = path.open("wb")
            logs.append(log)
            paths.append(path)
            env = {
                **os.environ,
                "RANK": str(item["rank"]),
                "LOCAL_RANK": str(item["local_rank"]),
                "RANK_SIZE": str(plan["world_size"]),
                "WORLD_SIZE": str(plan["world_size"]),
            }
            processes.append(subprocess.Popen(
                item["argv"], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                env=env, start_new_session=True,
            ))

        while True:
            codes = [proc.poll() for proc in processes]
            for item, code in zip(plan["processes"], codes):
                if code is not None and code != 0:
                    raise RuntimeError(f"rank {item['rank']} exited with status {code} (see {directory}/rank_{item['rank']}.log)")
            if time.monotonic() >= deadline:
                raise TimeoutError(f"node launch exceeded {args.timeout}s deadline")
            if all(code is not None for code in codes):
                for item, path in zip(plan["processes"], paths):
                    if not check_pass(path, item["rank"], plan["world_size"], args.iterations):
                        raise RuntimeError(f"rank {item['rank']} missing unique final PASS marker")
                result = {
                    "status": "PASS",
                    "scope": "local_node",
                    "node_rank": args.node_rank,
                    "world_size": plan["world_size"],
                    "iterations": args.iterations,
                    "ranks": [item["rank"] for item in plan["processes"]],
                    "log_dir": str(directory),
                }
                if args.node_rank == 0:
                    result["summary"] = extract_rank0_summary(directory / "rank_0.log")
                break
            time.sleep(0.05)
    except (OSError, RuntimeError, TimeoutError, KeyboardInterrupt) as error:
        result = {
            "status": "FAIL",
            "scope": "local_node",
            "node_rank": args.node_rank,
            "reason": str(error) or "interrupted",
            "log_dir": str(directory),
        }
        cleanup_errors = stop_processes(processes)
        if cleanup_errors:
            result["cleanup_errors"] = cleanup_errors
    finally:
        for log in logs:
            log.close()

    (directory / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), file=sys.stdout if result["status"] == "PASS" else sys.stderr)
    return 0 if result["status"] == "PASS" else 1


def main(argv=None):
    args = parse_args(argv)
    plan = launch_plan(args)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0

    def interrupted(_signum, _frame):
        raise KeyboardInterrupt

    prev = signal.signal(signal.SIGTERM, interrupted)
    try:
        return run(args, plan)
    except (OSError, RuntimeError) as error:
        print(str(error), file=sys.stderr)
        return 1
    finally:
        signal.signal(signal.SIGTERM, prev)


if __name__ == "__main__":
    sys.exit(main())
