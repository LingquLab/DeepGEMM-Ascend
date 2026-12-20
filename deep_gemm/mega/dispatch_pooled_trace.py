# Copyright (c) 2026, DeepGEMM Ascend contributors.
"""Decoder and Chrome/Perfetto exporter for MegaMoE v2 pooled Dispatch PhaseTrace.

Compatible with DeepGEMM-Ascend PhaseTrace binary layout:
  - magic  = 0x44474D4D54524333 ("DGMMTRC3")
  - schema = 0x4449535054524331 ("DISPTRC1")
  - shape  = (num_workers, lane_rows, 8) uint64_t, where lane_rows = (capacity + 3) & ~1
  - row 0: [count, dropped, start_cycle, stop_cycle, meta, magic, schema, capacity]
  - row 1..count: [begin, end, event_id, task, detail0, detail1, side_flags, 0]
"""

import argparse
import json
import struct
from pathlib import Path

MAGIC = 0x44474D4D54524333
SCHEMA = 0x4449535054524331
WORDS_PER_ROW = 8
CYCLES_PER_US = 1000.0  # Ascend A5 1 GHz asc_get_system_cycle()

SIDE_NAMES = {
    0: "Lifecycle",
    1: "Meta",
    2: "Shared",
    3: "Send",
    4: "Recv",
}

EVENT_NAMES = {
    1: "Stage0Reset",
    2: "PoolBarrierWait",
    10: "Stage1RouteScan",
    11: "RouteReadyPublish",
    12: "FusedRouteMetaCount",
    20: "SharedBlockEmit",
    30: "SendMetaIssue",
    31: "SendCountIssue",
    32: "SendPeerFlush",
    33: "SendPayloadBatch",
    34: "SendSqBackpressure",
    35: "SendCqPoll",
    36: "Stage4SendDrain",
    37: "SendWave0",
    38: "SendReadyIssue",
    39: "SendDoorbell",
    40: "RecvCountWait",
    41: "RecvExpertPlanPub",
    42: "RecvBlockEnvelope",
    43: "RecvFreeWait",
    44: "RecvPlanEmit",
    45: "RecvInboxWait",
    46: "RecvPayloadCopy",
    47: "RecvReadyObserved",
    48: "RecvArrivalWait",
    49: "RecvBlockSelect",
    52: "RecvProgress",
    53: "RecvEarlyIssue",
    51: "RecvBlockBatch",
    50: "DEndPublish",
}


def lane_stride_words(lane_capacity: int) -> int:
    rows = (lane_capacity + 3) & ~1
    return rows * WORDS_PER_ROW


def decode_buffer(raw_bytes: bytes, num_workers: int, lane_capacity: int,
                  clock_alignment: dict | None = None) -> dict:
    stride_words = lane_stride_words(lane_capacity)
    expected_bytes = num_workers * stride_words * 8
    if len(raw_bytes) < expected_bytes:
        raise ValueError(f"trace buffer too short: got {len(raw_bytes)} B, need {expected_bytes} B")

    offset_cycles = int(clock_alignment["offset_cycles"]) if clock_alignment else 0
    ref_cycle = int(clock_alignment["reference_cycle"]) if clock_alignment else None

    lanes = []
    all_events = []
    total_dropped = 0
    kernel_begin = None
    kernel_end = 0
    send_begin, send_end = None, 0
    recv_begin, recv_end = None, 0

    for w in range(num_workers):
        base_off = w * stride_words * 8
        hdr = struct.unpack_from("<8Q", raw_bytes, base_off)
        count, dropped, start, stop, meta, magic, schema, cap = hdr
        if magic != MAGIC or schema != SCHEMA:
            raise ValueError(f"worker {w}: invalid magic/schema ({hex(magic)}, {hex(schema)})")
        if count > lane_capacity or start == 0 or stop < start:
            raise ValueError(f"worker {w}: invalid header count={count} start={start} stop={stop}")

        total_dropped += dropped
        s_adj = start + offset_cycles
        e_adj = stop + offset_cycles
        kernel_begin = s_adj if kernel_begin is None else min(kernel_begin, s_adj)
        kernel_end = max(kernel_end, e_adj)

        epoch = (meta >> 32) & 0xFFFFFFFF
        rank = (meta >> 16) & 0xFFFF
        lanes.append(dict(worker=w, rank=rank, epoch=epoch, count=count, dropped=dropped,
                          start_cycle=s_adj, stop_cycle=e_adj))

        for i in range(1, count + 1):
            row = struct.unpack_from("<8Q", raw_bytes, base_off + i * 64)
            b, e, ev_id, task, d0, d1, side, _ = row
            if not (start <= b <= e <= stop):
                raise ValueError(f"worker {w} rec {i}: out-of-range [{b}, {e}] vs [{start}, {stop}]")
            b_adj = b + offset_cycles
            e_adj = e + offset_cycles
            if side == 3:
                send_begin = b_adj if send_begin is None else min(send_begin, b_adj)
                send_end = max(send_end, e_adj)
            elif side == 4:
                recv_begin = b_adj if recv_begin is None else min(recv_begin, b_adj)
                recv_end = max(recv_end, e_adj)
            all_events.append(dict(
                worker=w,
                rank=rank,
                event_id=ev_id,
                name=EVENT_NAMES.get(ev_id, f"Event_{ev_id}"),
                side=SIDE_NAMES.get(side, "Other"),
                side_id=side,
                begin_cycle=b_adj,
                end_cycle=e_adj,
                dur_cycles=e_adj - b_adj,
                task=task,
                detail0=d0,
                detail1=d1,
            ))

    origin = ref_cycle if ref_cycle is not None else (kernel_begin or 0)
    by_event = {}
    for ev in all_events:
        st = by_event.setdefault(ev["name"], dict(count=0, sum_cycles=0, max_cycles=0,
                                                  first_begin=ev["begin_cycle"], last_end=ev["end_cycle"]))
        st["count"] += 1
        st["sum_cycles"] += ev["dur_cycles"]
        st["max_cycles"] = max(st["max_cycles"], ev["dur_cycles"])
        st["first_begin"] = min(st["first_begin"], ev["begin_cycle"])
        st["last_end"] = max(st["last_end"], ev["end_cycle"])

    # Each lane is append-only. Count rows at actual XReady and track the
    # in-progress RX cursor separately. Neither counter estimates hardware ACKs.
    doorbells = []
    published = [0] * num_workers
    previous = {}
    for ev in all_events:
        worker = ev["worker"]
        if ev["name"] == "RecvPayloadCopy":
            published[worker] += ev["detail1"]
        if ev["name"] != "SendDoorbell":
            continue
        sq = ev["task"]
        cycle = ev["end_cycle"]
        issued = published[worker] + (ev["detail0"] >> 32)
        db = dict(worker=worker, sq=sq, cycle=cycle, head=ev["detail0"] & 0xFFFFFFFF,
                  payload_bytes=ev["detail1"])
        for key, prefix in ((worker, "worker"), ((worker, sq), "sq")):
            if key in previous:
                last, prev_issued, prev_published = previous[key]
                db[prefix + "_gap_us"] = (cycle - last) / CYCLES_PER_US
                db[prefix + "_rx_issued_rows"] = issued - prev_issued
                db[prefix + "_rx_published_rows"] = published[worker] - prev_published
            previous[key] = cycle, issued, published[worker]
        doorbells.append(db)

    # A transport batch can straddle expert blocks. Keep its observations per consumer.
    dependencies = {}
    selected = {ev["task"]: ev["detail0"] for ev in all_events if ev["name"] == "RecvBlockSelect"}
    observed = {(ev["task"], ev["detail0"], ev["detail1"]): ev["end_cycle"]
                for ev in all_events if ev["name"] == "RecvProgress"}
    for ev in all_events:
        if ev["name"] in ("RecvReadyObserved", "RecvBlockBatch"):
            block, src, batch = ev["task"], ev["detail0"], ev["detail1"]
            cycle = ev["end_cycle"] if ev["name"] == "RecvReadyObserved" else observed.get(
                (selected.get(block), src, batch))
            dependencies.setdefault(block, []).append(dict(
                src_rank=src, batch_id=batch,
                observed_us=(cycle - origin) / CYCLES_PER_US if cycle is not None else None,
            ))

    routed = sorted((ev["end_cycle"] - origin) / CYCLES_PER_US
                    for ev in all_events if ev["name"] == "RecvPayloadCopy")

    def ttfb_us(name: str):
        ends = [ev["end_cycle"] for ev in all_events if ev["name"] == name]
        return (min(ends) - origin) / CYCLES_PER_US if ends else None

    return dict(
        valid=True,
        complete=(total_dropped == 0),
        num_workers=num_workers,
        total_records=len(all_events),
        total_dropped=total_dropped,
        origin_cycle=origin,
        kernel_span_us=((kernel_end - kernel_begin) / CYCLES_PER_US) if kernel_begin is not None else 0.0,
        send_envelope_us=((send_end - send_begin) / CYCLES_PER_US) if send_begin is not None else 0.0,
        recv_envelope_us=((recv_end - recv_begin) / CYCLES_PER_US) if recv_begin is not None else 0.0,
        ttfb_us=dict(
            RouteReady=ttfb_us("RouteReadyPublish"),
            FirstSharedXReady=ttfb_us("SharedBlockEmit"),
            FirstExpertBlockCount=ttfb_us("RecvExpertPlanPub"),
            FirstRoutedPlanReady=ttfb_us("RecvPlanEmit"),
            FirstDoorbell=ttfb_us("SendDoorbell"),
            FirstSendReadyIssue=ttfb_us("SendReadyIssue"),
            FirstRecvReadyObserved=ttfb_us("RecvProgress" if observed else "RecvReadyObserved"),
            FirstRoutedBlockSelect=ttfb_us("RecvBlockSelect"),
            FourthRoutedXReady=routed[3] if len(routed) >= 4 else None,
            FirstRoutedXReady=ttfb_us("RecvPayloadCopy"),
            DEnd=ttfb_us("DEndPublish"),
        ),
        ready_by_routed_block=dependencies,
        doorbells=doorbells,
        event_summary={
            k: dict(
                count=v["count"],
                sum_us=round(v["sum_cycles"] / CYCLES_PER_US, 3),
                mean_us=round((v["sum_cycles"] / v["count"]) / CYCLES_PER_US, 3),
                max_us=round(v["max_cycles"] / CYCLES_PER_US, 3),
                span_us=round((v["last_end"] - v["first_begin"]) / CYCLES_PER_US, 3),
            )
            for k, v in by_event.items()
        },
        lanes=lanes,
        events=all_events,
    )


def export_chrome_json(decoded: dict, out_path: Path) -> None:
    origin = decoded["origin_cycle"]
    chrome = []
    for ev in decoded["events"]:
        chrome.append(dict(
            name=ev["name"],
            cat=ev["side"],
            ph="X",
            pid=ev["side_id"],
            tid=ev["worker"],
            ts=round((ev["begin_cycle"] - origin) / CYCLES_PER_US, 3),
            dur=round(ev["dur_cycles"] / CYCLES_PER_US, 3),
            args=dict(rank=ev["rank"], task=ev["task"], detail0=ev["detail0"], detail1=ev["detail1"]),
        ))
    out_path.write_text(json.dumps({"traceEvents": chrome}, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Decode pooled Dispatch PhaseTrace binary dump.")
    parser.add_argument("trace_bin", type=Path)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--capacity", type=int, default=1024)
    parser.add_argument("--chrome-out", type=Path, default=None)
    parser.add_argument("--summary-out", type=Path, default=None)
    args = parser.parse_args()

    decoded = decode_buffer(args.trace_bin.read_bytes(), args.workers, args.capacity)
    summary = {k: v for k, v in decoded.items() if k != "events"}
    print(json.dumps(summary, indent=2))
    if args.summary_out:
        args.summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if args.chrome_out:
        export_chrome_json(decoded, args.chrome_out)
    return 0 if decoded["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
