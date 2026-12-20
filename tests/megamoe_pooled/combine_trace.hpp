#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// Test-only observer of the existing Engine/DeviceIO. Each AIV has a private
// record; its events and counters do not participate in the pool protocol.
#include <cstdint>
#include <cstddef>

namespace pooled_combine_trace {
enum Point : uint32_t { entry, initialized, first_send, data_done, notify_done,
                        first_reduce, reduce_done, c_end, exit, point_count };
enum Work : uint32_t { send_submit, queue_service, mte_drain, reduce_call, work_count };
enum Detail : uint32_t {
    peer_init_ticks, stop_poll_ticks, local_stop_ticks, row_metadata_ticks,
    slot_scan_ticks, task_load_store_ticks, stop_poll_count, local_stop_count,
    row_batches, slot_scan_count, task_load_count, task_store_count,
    cq_poll_count, cq_retired_count, last_rank_ready_tick, last_ready_rank, detail_count
};
#ifndef __CCE__
inline constexpr const char* detail_names[] = {
    "peer_init_ticks", "stop_poll_ticks", "local_stop_ticks", "row_metadata_ticks",
    "slot_scan_ticks", "task_load_store_ticks", "stop_poll_count", "local_stop_count",
    "row_batches", "slot_scan_count", "task_load_count", "task_store_count",
    "cq_poll_count", "cq_retired_count", "last_rank_ready_tick", "last_ready_rank"
};
static_assert(sizeof(detail_names) / sizeof(*detail_names) == detail_count);
#endif
struct alignas(128) Record {
    uint64_t ticks[point_count];
    uint64_t work[work_count];
    uint32_t epoch, rank, worker, send_rows, reduce_tokens, reserved;
    uint64_t detail[detail_count];
};
static_assert(offsetof(Record, detail) == 128 && sizeof(Record) == 256);

inline bool valid(const Record& r, uint32_t epoch, uint32_t rank, uint32_t worker,
                  bool sender, bool reducer, uint32_t ranks) {
    if (r.epoch != epoch || r.rank != rank || r.worker != worker || !r.ticks[entry] ||
        r.ticks[initialized] < r.ticks[entry] || r.ticks[exit] < r.ticks[initialized]) return false;
    if (sender && (r.ticks[data_done] < r.ticks[initialized] ||
                   r.ticks[notify_done] < r.ticks[data_done] ||
                   r.ticks[exit] < r.ticks[notify_done])) return false;
    if (r.send_rows && (!sender || r.ticks[first_send] < r.ticks[initialized] ||
                        r.ticks[data_done] < r.ticks[first_send])) return false;
    if (reducer && (r.ticks[reduce_done] < r.ticks[initialized] ||
                    r.ticks[exit] < r.ticks[reduce_done])) return false;
    if (r.reduce_tokens && (!reducer || r.ticks[first_reduce] < r.ticks[initialized] ||
                            r.ticks[reduce_done] < r.ticks[first_reduce])) return false;
    if (worker == 0u && (r.ticks[c_end] < r.ticks[initialized] || r.ticks[exit] < r.ticks[c_end])) return false;
    for (uint32_t i = 0; i < work_count; ++i)
        if (r.work[i] > r.ticks[exit] - r.ticks[entry]) return false;
    const auto* d = r.detail;
    if (d[peer_init_ticks] > r.ticks[initialized] - r.ticks[entry] ||
        d[cq_retired_count] > d[cq_poll_count] || d[task_store_count] > d[task_load_count] ||
        d[row_batches] > d[task_load_count] || d[task_load_count] > d[slot_scan_count]) return false;
    if (r.send_rows && (!d[row_batches] || !d[stop_poll_count])) return false;
    for (uint32_t i = stop_poll_ticks; i <= task_load_store_ticks; ++i)
        if (d[i] > r.ticks[exit] - r.ticks[entry]) return false;
    if (reducer && (d[last_ready_rank] >= ranks || d[last_rank_ready_tick] < r.ticks[initialized] ||
                    d[last_rank_ready_tick] > r.ticks[r.reduce_tokens ? first_reduce : reduce_done])) return false;
    return true;
}

#ifdef __CCE__
namespace p = deep_gemm::megamoe_pooled;
namespace c = p::combine;

template <typename Out, bool RMS>
struct Observer : c::DeviceIO<Out, RMS> {
    using Base = c::DeviceIO<Out, RMS>;
    __gm__ uint64_t* trace_words;
    uint32_t senders, workers;
    uint32_t send_rows = 0, reduce_tokens = 0;
    uint64_t send_ticks = 0, service_ticks = 0, mte_ticks = 0, reduce_ticks = 0;
    uint64_t init_time = 0, full_time = 0, local_time = 0, row_time = 0, task_time = 0;
    uint64_t slot_start = 0, slot_time = 0, ready_tick = 0;
    uint64_t full_calls = 0, local_calls = 0, batches = 0, scans = 0, loads = 0, stores = 0;
    uint64_t polls = 0, completions = 0;
    uint32_t ready_peer = p::kNone;
    bool sent = false, reducing = false, data_finished = false;
    __aicore__ Observer(const p::RunConfig& run, uint32_t id, uint32_t size, __gm__ Record* output)
        : Base(run, id, size),
          trace_words(reinterpret_cast<__gm__ uint64_t*>(reinterpret_cast<uint64_t>(output) + uint64_t{id} * sizeof(Record))),
          senders(c::groups(size).send), workers(size) {}
    __aicore__ static uint64_t now() { return p::DeviceMemOps::now_cycle(); }
    __aicore__ void mark(Point point, uint64_t tick) { p::DeviceMemOps::store64(trace_words + point, tick); }
    __aicore__ void initialize() {
        const auto start = now();
        Base::initialize();
        init_time = now() - start;
    }
    __aicore__ bool stopped() {
        if (Base::id >= senders || data_finished) return Base::stopped();
        const auto start = now();
        const bool result = Base::stopped();
        full_time += now() - start;
        ++full_calls;
        return result;
    }
    __aicore__ bool local_stopped() {
        const auto start = now();
        const bool result = Base::local_stopped();
        local_time += now() - start;
        ++local_calls;
        return result;
    }
    __aicore__ void begin_slot() { if (!data_finished) slot_start = now(); }
    __aicore__ void end_slot() {
        if (!data_finished) { slot_time += now() - slot_start; ++scans; }
    }
    __aicore__ void observed_ready(uint32_t peer) {
        if (workers == 1u || Base::id >= senders) { ready_tick = now(); ready_peer = peer; }
    }
    __aicore__ void prepare_rows(uint32_t s, uint32_t begin, uint32_t end) {
        const auto start = now();
        Base::prepare_rows(s, begin, end);
        row_time += now() - start;
        ++batches;
    }
    __aicore__ p::RowDesc row(uint32_t s, uint32_t m) {
        const auto start = now();
        const auto value = Base::row(s, m);
        row_time += now() - start;
        return value;
    }
    __aicore__ c::SlotTask task(uint32_t s, uint32_t worker) {
        const auto start = now();
        const auto value = Base::task(s, worker);
        task_time += now() - start;
        ++loads;
        return value;
    }
    __aicore__ void set_task(uint32_t s, uint32_t worker, const c::SlotTask& value) {
        const auto start = now();
        Base::set_task(s, worker, value);
        task_time += now() - start;
        ++stores;
    }
    __aicore__ bool send(uint32_t s, uint32_t m, const p::RowDesc& row, bool shared, uint64_t& goal) {
        const auto start = now();
        if (!sent) { mark(first_send, start); sent = true; }
        const bool result = Base::send(s, m, row, shared, goal);
        send_ticks += now() - start;
        if (result) ++send_rows;
        return result;
    }
    __aicore__ void service() {
        if (Base::id < senders && !data_finished) {
            const auto start = now();
            const uint32_t before = Base::data.cq_tail + Base::control.cq_tail;
            polls += Base::service();
            completions += static_cast<uint32_t>(Base::data.cq_tail + Base::control.cq_tail - before);
            service_ticks += now() - start;
        } else Base::service();
    }
    __aicore__ void drain_mte() {
        const auto start = now();
        Base::drain_mte();
        mte_ticks += now() - start;
    }
    __aicore__ bool reduce(uint32_t token, const uint32_t* ids, uint32_t count) {
        const auto start = now();
        if (!reducing) { mark(first_reduce, start); reducing = true; }
        const bool result = Base::reduce(token, ids, count);
        reduce_ticks += now() - start;
        if (result) ++reduce_tokens;
        return result;
    }
    __aicore__ void private_store(uint64_t index, uint32_t value) {
        Base::private_store(index, value);
        if (value != Base::run.epoch) return;
        if (Base::id < senders && index == Base::p.data_done + Base::id) {
            mark(data_done, now()); data_finished = true;
        } else if (Base::id < senders && index == Base::p.notify_done + Base::id) mark(notify_done, now());
        else if ((workers == 1u || Base::id >= senders) &&
                 index == Base::p.reduce_done + (workers == 1u ? 0u : Base::id - senders))
            mark(reduce_done, now());
    }
    __aicore__ void store(const p::RegionEntry& region, uint64_t index, uint32_t value) {
        Base::store(region, index, value);
        if (region.offset == Base::run.regions.c_end.offset && value == Base::run.epoch)
            mark(c_end, now());
    }
    __aicore__ void put(Detail index, uint64_t value) {
        p::DeviceMemOps::store64(trace_words + offsetof(Record, detail) / sizeof(uint64_t) + index, value);
    }
    __aicore__ void finish_trace() {
        mark(exit, now());
        p::DeviceMemOps::store64(trace_words + point_count + send_submit, send_ticks);
        p::DeviceMemOps::store64(trace_words + point_count + queue_service, service_ticks);
        p::DeviceMemOps::store64(trace_words + point_count + mte_drain, mte_ticks);
        p::DeviceMemOps::store64(trace_words + point_count + reduce_call, reduce_ticks);
        auto* metadata = reinterpret_cast<__gm__ uint32_t*>(trace_words + point_count + work_count);
        p::DeviceMemOps::store32(metadata, Base::run.epoch);
        p::DeviceMemOps::store32(metadata + 1, Base::run.shape.rank);
        p::DeviceMemOps::store32(metadata + 2, Base::id);
        p::DeviceMemOps::store32(metadata + 3, send_rows);
        p::DeviceMemOps::store32(metadata + 4, reduce_tokens);
        p::DeviceMemOps::store32(metadata + 5, 0u);
        put(peer_init_ticks, init_time);
        put(stop_poll_ticks, full_time);
        put(local_stop_ticks, local_time);
        put(row_metadata_ticks, row_time);
        put(slot_scan_ticks, slot_time);
        put(task_load_store_ticks, task_time);
        put(stop_poll_count, full_calls);
        put(local_stop_count, local_calls);
        put(row_batches, batches);
        put(slot_scan_count, scans);
        put(task_load_count, loads);
        put(task_store_count, stores);
        put(cq_poll_count, polls);
        put(cq_retired_count, completions);
        put(last_rank_ready_tick, ready_tick);
        put(last_ready_rank, ready_peer);
        p::DeviceMemOps::barrier_ddr();
    }
};

template <typename Out, bool RMS>
__aicore__ inline void run(const p::RunConfig& config, uint32_t id, uint32_t workers,
                           __gm__ Record* output, uint64_t entry_tick) {
    // Follow the existing PipelineTimer's flat GM stores. Keep no local
    // over-aligned aggregate whose address crosses observer/engine calls.
    Observer<Out, RMS> io(config, id, workers, output);
    io.initialize();
    c::Engine<Observer<Out, RMS>> engine(io, id, workers);
    io.mark(entry, entry_tick);
    io.mark(initialized, p::DeviceMemOps::now_cycle());
    const uint64_t start = p::DeviceMemOps::now_cycle();
    uint64_t stop_at = 0;
    // Same bounded driver policy as combine::run; Engine and transport are reused.
    for (;;) {
        if (engine.step() != c::Progress::pending) break;
        const auto elapsed = p::DeviceMemOps::now_cycle() - start;
        if (elapsed > c::kWaitCycles && !stop_at) {
            if (engine.on_wait_timeout() == c::Progress::complete) break;
            stop_at = elapsed;
        }
        if (stop_at && elapsed - stop_at > c::kWaitCycles) break;
    }
    io.finish_trace();
}

__aicore__ inline void launch(const p::RunConfig& config, uint32_t id, uint32_t workers,
                              __gm__ Record* output, uint64_t start) {
    if (config.output_is_fp32) {
        if (config.enable_rms_norm) run<float, true>(config, id, workers, output, start);
        else run<float, false>(config, id, workers, output, start);
    } else {
        if (config.enable_rms_norm) run<bfloat16_t, true>(config, id, workers, output, start);
        else run<bfloat16_t, false>(config, id, workers, output, start);
    }
}
#endif
}  // namespace pooled_combine_trace
