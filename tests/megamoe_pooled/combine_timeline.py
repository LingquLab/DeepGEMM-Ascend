# Copyright (c) 2026, DeepGEMM Ascend contributors.
"""D7 EP16 timelines. All subtraction is in device ticks before conversion to us."""

from collections import defaultdict
import json
import math
import statistics


def collect(folder, ranks, warmup, iterations):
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
            if set(group) != set(range(16)):
                raise ValueError(f"Incomplete D7 workers for rank {rank}, epoch {epoch}")
            if epoch > warmup:
                rows.append({"clock": clocks[epoch], "workers": [group[i] for i in range(16)]})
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
