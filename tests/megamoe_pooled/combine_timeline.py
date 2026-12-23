# Copyright (c) 2026, DeepGEMM Ascend contributors.
"""D7 EP16 timelines. All subtraction is in device ticks before conversion to us."""

from collections import defaultdict
import json
import math
import statistics


def collect(folder, ranks, warmup, iterations, aivs=16):
    """Keep raw, correlated records portable with the two node reports."""
    rows = []
    for rank in ranks:
        paths = list(folder.glob(f"*/rank_{rank}.log"))
        if len(paths) != 1:
            raise ValueError(f"Expected one D7 log for rank {rank}")
        clocks, workers = {}, defaultdict(dict)
        for line in paths[0].read_text(errors="replace").splitlines():
            if line.startswith("COMBINE_CLOCK "):
                clock = dict((k, int(v)) for k, v in (item.split("=") for item in line.split()[1:]))
                if clock["rank"] != rank or clock["epoch"] in clocks or clock["error"] < 0:
                    raise ValueError("Invalid D7 clock identity")
                clocks[clock["epoch"]] = clock
            elif line.startswith("COMBINE_D7 "):
                row = json.loads(line.split(" ", 1)[1])
                group = workers[row["epoch"]]
                if row["rank"] != rank or row["worker"] in group or row["batch_count"] != len(row["batches"]):
                    raise ValueError("Invalid D7 worker or batch identity")
                group[row["worker"]] = row
        formal = range(warmup + 1, iterations + 1)
        if set(clocks) != set(formal) or set(workers) != set(range(1, iterations + 1)):
            raise ValueError(f"Incomplete D7 clock or trace for rank {rank}")
        for epoch, group in sorted(workers.items()):
            if set(group) != set(range(aivs)):
                raise ValueError(f"Incomplete D7 workers for rank {rank}, epoch {epoch}")
            if epoch > warmup:
                rows.append({"clock": clocks[epoch], "workers": [group[i] for i in range(aivs)]})
    return rows


def intervals(group, senders, token_probe, world=16, intra_urma=False):
    """Match destination observations to the actual source SQ and Ready batch."""
    if set(group) != set(range(world)) or len({r["clock"]["reference"] for r in group.values()}) != 1:
        raise ValueError("Incomplete or mismatched D7 clock group")
    # Use a rank-wide data boundary: any Send worker can return rows to
    # the destination, whereas Ready ownership is assigned by rank % senders.
    last_db = {}
    for rank, record in group.items():
        bells = [b["db_end"] for w in record["workers"][:senders]
                 for b in w["batches"] if not b["ready_mask"]]
        last_db[rank] = max(bells)
    for rank, record in group.items():
        for w in record["workers"]:
            entry, init, _, data, notified, first, done, _, _ = w["ticks"]
            sending = w["worker"] < senders
            role = "send" if sending else "reduce"
            yield role + ".init", init - entry
            yield role + ".config", w["config_loaded"] - entry
            yield role + ".io", w["io_built"] - w["config_loaded"]
            yield role + ".peers", w["peers_done"] - w["io_built"]
            if sending:
                yield "send.data", data - init
                yield "send.gather", w["all_data_done"] - data
                yield "send.notify", notified - w["all_data_done"]
                batches = [b for b in w["batches"] if not b["ready_mask"]]
                if batches:
                    a, z = batches[0], batches[-1]
                    for name, tick in (("first_wqe", a["first_built"]), ("last_wqe", z["last_built"]),
                                       ("first_db", a["db_end"]), ("last_db", z["db_end"]),
                                       ("first_cqe", a["cqe"]), ("last_cqe", z["cqe"])):
                        yield "send.entry_to_" + name, tick - entry
                        yield "send.init_to_" + name, tick - init
                    yield "send.first_db_call", a["db_end"] - a["db_begin"]
                    yield "send.last_db_call", z["db_end"] - z["db_begin"]
                    yield "send.first_wqe_to_db", a["db_end"] - a["first_built"]
                    yield "send.db_span", z["db_end"] - a["db_end"]
                    yield "send.last_db_to_cqe", z["cqe"] - z["db_end"]
                    yield "send.last_cqe_to_data_done", data - z["cqe"]
                for b in w["batches"]:
                    kind = "ready" if b["ready_mask"] else f"data{b['index']}"
                    yield kind + ".sq_copy", b["copy_done"] - b["copy_begin"]
                    yield kind + ".doorbell", b["db_end"] - b["db_begin"]
                    if b["ready_mask"]:
                        yield "send.gather_to_ready_db", b["db_end"] - w["all_data_done"]
                    yield kind + ".db_to_poll", b["first_poll"] - b["db_end"]
                    yield kind + ".db_to_cqe", b["cqe"] - b["db_end"]
                continue

            observed = w["observed"]
            last = max(observed)
            yield "reduce.ready_spread", last - min(observed)
            yield "reduce.local_last_db_to_all_ready", last - last_db[rank]
            yield "reduce.ready_to_prefetch", first - last
            yield "reduce.ready_to_emit", w["reduce_emit"] - last
            yield "reduce.ready_to_done", done - last
            yield "reduce.all_ready_to_done", max(x["ticks"][6] for x in record["workers"] if x["ticks"][6]) - last
            collab_done = [x["ticks"][6] for x in record["workers"][1:senders] if x["ticks"][6]]
            if collab_done:
                yield "reduce.collab_ready_to_done", max(collab_done) - last
            yield "reduce.active_per_token", (done - first) / w["reduce_tokens"]
            if token_probe:
                yield "reduce.prefetch_to_input_done", w["input_done"] - first
                yield "reduce.ready_to_first_output", w["output_done"] - last
            for source, tick in enumerate(observed):
                if (source == rank) if intra_urma else (source // 8 == rank // 8):
                    continue
                sender = group[source]["workers"][rank % senders]
                ready = [b for b in sender["batches"] if b["ready_mask"] & (1 << rank)]
                if len(ready) != 1:
                    raise ValueError("Missing or ambiguous Ready doorbell")
                src, dst = group[source]["clock"], record["clock"]
                # Keep negative deltas: clock and observation uncertainty can dominate.
                correction = dst["offset"] - src["offset"]
                yield "remote.clock_halfwidth", dst["error"] + src["error"]
                yield "remote.last_data_db_to_all_ready", last + correction - last_db[source]
                yield "remote.ready_db_to_seen", tick + correction - ready[0]["db_end"]
                yield "remote.ready_db_to_all_ready", last + correction - ready[0]["db_end"]


def summarize(reports):
    a = reports[0]
    epochs = defaultdict(dict)
    samples = {}
    for report in reports:
        samples.update(report["samples_us"])
        for row in report["timeline"]:
            clock = row["clock"]
            group = epochs[clock["epoch"]]
            if clock["rank"] in group:
                raise ValueError("Duplicate D7 rank")
            group[clock["rank"]] = row
    if set(epochs) != set(range(a["warmup"] + 1, a["iterations"] + 1)):
        raise ValueError("Missing D7 epoch")
    durations, critical = defaultdict(list), []
    senders = a["settings"]["send_workers"] or 8
    world = len(samples)
    intra_urma = bool(a.get("intra_urma", a["settings"].get("intra_urma", 0)))
    for epoch, group in sorted(epochs.items()):
        for name, ticks in intervals(group, senders, a["mode"] == "d7-token",
                                     world=world, intra_urma=intra_urma):
            durations[name].append(ticks / 1000)
        index = epoch - a["warmup"] - 1
        rank = max(group, key=lambda r: samples[str(r)][index])
        worker = max(group[rank]["workers"][senders:], key=lambda w: w["ticks"][6])
        critical.append({"epoch": epoch, "slowest_rank": rank, "last_reducer": worker["worker"],
                         "last_source": worker["observed"].index(max(worker["observed"]))})
    return {"critical": critical, "intervals_us": {
        name: {"count": len(seq), "min": min(seq), "mean": statistics.mean(seq),
               "p50": statistics.median(seq), "p95": sorted(seq)[math.ceil(.95 * len(seq)) - 1]}
        for name, seq in durations.items()}}


def collect_full(folder, ranks, warmup, iterations, aivs=16):
    """Collect COMBINE_TRACE (full) + optional COMBINE_CLOCK records per rank."""
    rows = []
    for rank in ranks:
        paths = list(folder.glob(f"*/rank_{rank}.log"))
        if len(paths) != 1:
            raise ValueError(f"Expected one full trace log for rank {rank}")
        clocks, workers = {}, defaultdict(dict)
        for line in paths[0].read_text(errors="replace").splitlines():
            if line.startswith("COMBINE_CLOCK "):
                clock = dict((k, int(v)) for k, v in (item.split("=") for item in line.split()[1:]))
                if clock["rank"] != rank or clock["epoch"] in clocks or clock["error"] < 0:
                    raise ValueError("Invalid full trace clock identity")
                clocks[clock["epoch"]] = clock
            elif line.startswith("COMBINE_TRACE "):
                row = json.loads(line.split(" ", 1)[1])
                group = workers[row["epoch"]]
                if row["rank"] != rank or row["worker"] in group:
                    raise ValueError("Invalid full trace worker identity")
                group[row["worker"]] = row
        if set(workers) != set(range(1, iterations + 1)):
            raise ValueError(f"Incomplete full trace epochs for rank {rank}")
        for epoch, group in sorted(workers.items()):
            if set(group) != set(range(aivs)):
                raise ValueError(f"Incomplete full trace workers for rank {rank}, epoch {epoch}")
            if epoch > warmup:
                rows.append({"rank": rank, "epoch": epoch, "clock": clocks.get(epoch),
                             "workers": [group[i] for i in range(aivs)]})
    return rows


def intervals_full(group, senders, world=16, intra_urma=False, qp_ports="auto"):
    """Derive D7-equivalent + 6-port/2-port timeline intervals from full COMBINE_TRACE logs."""
    if set(group) != set(range(world)):
        raise ValueError("Incomplete full trace rank group")
    has_clock = (all(r.get("clock") is not None for r in group.values()) and
                 len({r["clock"]["reference"] for r in group.values()}) == 1)
    mixed_ports = qp_ports == "auto" and world >= 32 and senders >= 4
    two_workers = senders // 4 if mixed_ports else 0
    six_workers = senders - two_workers
    last_db = {}
    for rank, record in group.items():
        bells = [w["progress"]["last_data_wqe_tick"] for w in record["workers"][:senders]
                 if w["progress"].get("last_data_wqe_tick", 0)]
        last_db[rank] = max(bells) if bells else 0
    for rank, record in group.items():
        for w in record["workers"]:
            entry, init, _, data, notified, first, done, _, _ = w["ticks"]
            diag = w["diagnostics"]
            prog = w["progress"]
            sending = w["worker"] < senders
            role = "send" if sending else "reduce"
            yield role + ".init", init - entry
            yield role + ".config", diag["config_loaded_tick"] - entry
            yield role + ".io", diag["io_built_tick"] - diag["config_loaded_tick"]
            yield role + ".peers", diag["peers_done_tick"] - diag["io_built_tick"]
            if sending:
                yield "send.data", data - init
                yield "send.notify", notified - data
                first_db = diag.get("first_data_wqe_tick", 0)
                last_wqe = prog.get("last_data_wqe_tick", 0)
                last_cqe = prog.get("last_data_cqe_tick", 0)
                if first_db and last_wqe and last_cqe:
                    yield "send.entry_to_first_db", first_db - entry
                    yield "send.init_to_first_db", first_db - init
                    yield "send.entry_to_last_db", last_wqe - entry
                    yield "send.init_to_last_db", last_wqe - init
                    yield "send.entry_to_last_cqe", last_cqe - entry
                    yield "send.init_to_last_cqe", last_cqe - init
                    yield "send.db_span", last_wqe - first_db
                    yield "send.last_db_to_cqe", last_cqe - last_wqe
                    yield "send.last_cqe_to_data_done", data - last_cqe
                    if mixed_ports:
                        slot = (w["worker"] + rank) % senders
                        plane = "six_port" if slot < six_workers else "two_port"
                        yield f"send.{plane}_entry_to_last_cqe", last_cqe - entry
                        yield f"send.{plane}_last_db_to_cqe", last_cqe - last_wqe
                stamps = w.get("ready_submit_ticks", {})
                if stamps:
                    first_ready = min(stamps.values())
                    yield "send.data_done_to_first_ready", first_ready - data
                    yield "send.first_ready_to_notify_done", notified - first_ready
                continue

            observed = w.get("ready_observed_ticks", [])
            if not observed:
                continue
            last = max(observed)
            yield "reduce.ready_spread", last - min(observed)
            if last_db[rank]:
                yield "reduce.local_last_db_to_all_ready", last - last_db[rank]
            if first:
                yield "reduce.ready_to_prefetch", first - last
            yield "reduce.ready_to_done", done - last
            yield "reduce.all_ready_to_done", max(x["ticks"][6] for x in record["workers"] if x["ticks"][6]) - last
            collab_done = [x["ticks"][6] for x in record["workers"][1:senders] if x["ticks"][6]]
            if collab_done:
                yield "reduce.collab_ready_to_done", max(collab_done) - last
            if w.get("reduce_tokens"):
                yield "reduce.active_per_token", (done - first) / w["reduce_tokens"]
            if has_clock:
                for source, tick in enumerate(observed):
                    if (source == rank) if intra_urma else (source // 8 == rank // 8):
                        continue
                    sender = group[source]["workers"][rank % senders]
                    ready_tick = sender.get("ready_submit_ticks", {}).get(str(rank), 0)
                    if not ready_tick:
                        continue
                    src_clk, dst_clk = group[source]["clock"], record["clock"]
                    correction = dst_clk["offset"] - src_clk["offset"]
                    yield "remote.clock_halfwidth", dst_clk["error"] + src_clk["error"]
                    if last_db[source]:
                        yield "remote.last_data_db_to_all_ready", last + correction - last_db[source]
                    yield "remote.ready_db_to_seen", tick + correction - ready_tick
                    yield "remote.ready_db_to_all_ready", last + correction - ready_tick


def summarize_full(reports):
    a = reports[0]
    epochs = defaultdict(dict)
    samples = {}
    for report in reports:
        samples.update(report["samples_us"])
        for row in report["full_timeline"]:
            group = epochs[row["epoch"]]
            if row["rank"] in group:
                raise ValueError("Duplicate full trace rank")
            group[row["rank"]] = row
    if set(epochs) != set(range(a["warmup"] + 1, a["iterations"] + 1)):
        raise ValueError("Missing full trace epoch")
    durations, critical = defaultdict(list), []
    senders = a["settings"].get("send_workers") or 8
    world = len(samples)
    intra_urma = bool(a.get("intra_urma", a["settings"].get("intra_urma", 0)))
    qp_ports = a.get("qp_ports", "auto")
    for epoch, group in sorted(epochs.items()):
        for name, ticks in intervals_full(group, senders, world=world,
                                          intra_urma=intra_urma, qp_ports=qp_ports):
            durations[name].append(ticks / 1000)
        index = epoch - a["warmup"] - 1
        rank = max(group, key=lambda r: samples[str(r)][index])
        worker = max(group[rank]["workers"][senders:], key=lambda w: w["ticks"][6])
        obs = worker.get("ready_observed_ticks", [])
        critical.append({"epoch": epoch, "slowest_rank": rank, "last_reducer": worker["worker"],
                         "last_source": obs.index(max(obs)) if obs else -1})
    return {"critical": critical, "intervals_us": {
        name: {"count": len(seq), "min": min(seq), "mean": statistics.mean(seq),
               "p50": statistics.median(seq), "p95": sorted(seq)[math.ceil(.95 * len(seq)) - 1]}
        for name, seq in durations.items()}}
