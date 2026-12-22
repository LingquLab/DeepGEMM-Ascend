#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// Test-only observer of the existing Engine/DeviceIO. Each AIV has a private
// record; its events and counters do not participate in the pool protocol.
#include <cstdint>
#include <cstddef>
#ifdef DEEP_GEMM_COMBINE_D7
#include <deep_gemm/megamoe_pooled/combine/timeline.hpp>
#endif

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
enum Metric : uint32_t {
    stop_step, stop_segment, stop_ack, stop_free, stop_notify, stop_reduce, stop_finish,
    reduce_stop_ticks, reduce_local_count, submitted_blocks, bypass_blocks, peak_pending,
    nonempty_drains, last_data_wqe_tick, last_data_cqe_tick, last_ack_tick, metric_count
};
enum Diagnostic : uint32_t {
    config_loaded_tick, io_built_tick, peers_done_tick, first_poll_tick, last_poll_tick,
    inner_polls, inner_cqes, first_data_wqe_tick, data_doorbells, data_wqes,
    mte_send_ticks, urma_send_ticks, window_drains, wait_drains, pressure_drains, abort_drains,
    diagnostic_count
};
struct alignas(128) ReadyStamp { uint64_t tick; };
#ifndef __CCE__
inline constexpr const char* diagnostic_names[] = {
    "config_loaded_tick", "io_built_tick", "peers_done_tick", "first_poll_tick", "last_poll_tick",
    "inner_polls", "inner_cqes", "first_data_wqe_tick", "data_doorbells", "data_wqes",
    "mte_send_ticks", "urma_send_ticks", "window_drains", "wait_drains", "pressure_drains", "abort_drains"
};
static_assert(sizeof(diagnostic_names) / sizeof(*diagnostic_names) == diagnostic_count);
inline constexpr const char* metric_names[] = {
    "stop_step", "stop_segment", "stop_ack", "stop_free", "stop_notify", "stop_reduce", "stop_finish",
    "reduce_stop_ticks", "reduce_local_count", "submitted_blocks", "bypass_blocks", "peak_pending",
    "nonempty_drains", "last_data_wqe_tick", "last_data_cqe_tick", "last_ack_tick"
};
static_assert(sizeof(metric_names) / sizeof(*metric_names) == metric_count);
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
    uint64_t metrics[metric_count];
    uint64_t diagnostics[diagnostic_count];
};
static_assert(offsetof(Record, detail) == 128 && offsetof(Record, metrics) == 256 &&
              offsetof(Record, diagnostics) == 384 && sizeof(Record) == 512);

inline bool valid_ready(const Record& r, const ReadyStamp& stamp) {
    return stamp.tick && stamp.tick >= r.ticks[initialized] && stamp.tick <= r.ticks[notify_done];
}
// D6: a separate binary writes just stage markers and coverage counts.
struct alignas(128) LightRecord {
    uint64_t ticks[point_count];
    uint32_t epoch, rank, worker, send_rows, reduce_tokens;
};
static_assert(sizeof(LightRecord) == 128 && offsetof(LightRecord, epoch) == point_count * 8u);
#ifdef DEEP_GEMM_COMBINE_D7
struct alignas(128) Output {
    uint64_t ticks[point_count];
    uint32_t epoch, rank, worker, send_rows, reduce_tokens;
    deep_gemm::megamoe_pooled::combine::Timeline timeline;
};
static_assert(offsetof(Output, epoch) == point_count * 8u);
#elif defined(DEEP_GEMM_COMBINE_TRACE_LIGHT)
using Output = LightRecord;
#else
using Output = Record;
#endif

template<class R>
inline bool valid_stages(const R& r, uint32_t epoch, uint32_t rank, uint32_t worker,
                         bool sender, bool reducer) {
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
    return true;
}

#if defined(DEEP_GEMM_COMBINE_D7) && !defined(__CCE__)
inline bool valid_timeline(const Output& r, uint32_t world, uint32_t senders,
                           uint32_t expected_wqes, bool token_probe, bool intra_urma = false) {
    namespace c = deep_gemm::megamoe_pooled::combine;
    if (!world || world > c::kTracePeers) return false;
    const auto& d = r.timeline;
    const auto* t = r.ticks;
    if (!(t[entry] <= d.config_loaded && d.config_loaded <= d.io_built &&
          d.io_built <= d.peers_done && d.peers_done <= t[initialized])) return false;
    if (r.worker >= senders) {
        if (d.batches || d.all_data_done || !r.reduce_tokens) return false;
        for (uint32_t peer = 0; peer < world; ++peer)
            if (d.observed[peer] < t[initialized] || d.observed[peer] > t[first_reduce]) return false;
        for (uint32_t peer = world; peer < c::kTracePeers; ++peer)
            if (d.observed[peer]) return false;
        if (d.reduce_emit < t[first_reduce] || d.reduce_emit > t[reduce_done]) return false;
        if (!token_probe) return !d.input_done && !d.output_done;
        return t[first_reduce] <= d.input_done && d.input_done <= d.reduce_emit &&
               d.reduce_emit <= d.output_done && d.output_done <= t[reduce_done];
    }
    const bool piggyback = senders > 1u && senders <= c::kMaxPiggybackSenders;
    if (d.batches > c::kTraceBatches || d.all_data_done < t[data_done] ||
        d.all_data_done > t[notify_done]) return false;
    uint64_t ready = 0, rows = 0, last_db = 0, last_cqe = 0;
    for (uint32_t i = 0; i < d.batches; ++i) {
        const auto& b = d.batch[i];
        const auto lo = (b.ready_mask && !piggyback) ? d.all_data_done : t[first_send];
        const auto hi = b.ready_mask ? t[notify_done] : t[data_done];
        if (!b.rows || b.rows > c::kMaxDoorbellWqes || b.retired != b.rows ||
            b.first_built < last_db || b.cqe < last_cqe ||
            !(lo <= b.first_built && b.first_built <= b.last_built && b.last_built <= b.copy_begin &&
              b.copy_begin <= b.copy_done && b.copy_done <= b.db_begin && b.db_begin <= b.db_end &&
              b.db_end <= b.first_poll && b.first_poll <= b.cqe && b.cqe <= hi)) return false;
        last_db = b.db_end;
        last_cqe = b.cqe;
        if (!b.ready_mask) rows += b.rows;
        else {
            if (!piggyback && ((ready & b.ready_mask) ||
                static_cast<uint64_t>(__builtin_popcountll(b.ready_mask)) != b.rows))
                return false;
            ready |= b.ready_mask;
        }
    }
    uint64_t remote_owned = 0, remote_all = 0;
    for (uint32_t peer = 0; peer < world; ++peer) {
        const bool mine = peer % senders == r.worker;
        const bool local = intra_urma ? (peer == r.rank) : (peer / 8u == r.rank / 8u);
        if (!local) {
            remote_all |= uint64_t{1} << peer;
            if (mine) remote_owned |= uint64_t{1} << peer;
        }
        const auto stamp = d.ready_sent[peer];
        if (mine && local) {
            const auto lo = piggyback ? t[initialized] : d.all_data_done;
            if (stamp < lo || stamp > t[notify_done]) return false;
        } else if (stamp) return false;
    }
    for (uint32_t peer = world; peer < c::kTracePeers; ++peer)
        if (d.ready_sent[peer]) return false;
    const bool ready_ok = (ready == remote_owned) || (piggyback && ready == remote_all);
    return rows == expected_wqes && ready_ok;
}
#endif

inline bool valid(const Record& r, uint32_t epoch, uint32_t rank, uint32_t worker,
                  bool sender, bool reducer, uint32_t ranks) {
    if (!valid_stages(r, epoch, rank, worker, sender, reducer)) return false;
    for (uint32_t i = 0; i < work_count; ++i)
        if (r.work[i] > r.ticks[exit] - r.ticks[entry]) return false;
    const auto* d = r.detail;
    if (d[peer_init_ticks] > r.ticks[initialized] - r.ticks[entry] ||
        d[cq_retired_count] > d[cq_poll_count] || d[task_store_count] || d[task_load_count] ||
        d[task_load_store_ticks] || d[row_batches] > d[slot_scan_count]) return false;
    const auto* z = r.diagnostics;
    if (z[config_loaded_tick] < r.ticks[entry] || z[io_built_tick] < z[config_loaded_tick] ||
        z[peers_done_tick] < z[io_built_tick] || z[peers_done_tick] > r.ticks[initialized] ||
        z[inner_cqes] > z[inner_polls] || z[inner_polls] > d[cq_poll_count] ||
        z[inner_cqes] > d[cq_retired_count]) return false;
    if (d[cq_poll_count] && (z[first_poll_tick] < r.ticks[initialized] ||
        z[last_poll_tick] < z[first_poll_tick] || z[last_poll_tick] > r.ticks[data_done])) return false;
    const auto* m = r.metrics;
    if (m[bypass_blocks] > m[submitted_blocks] || m[peak_pending] > m[submitted_blocks] ||
        m[nonempty_drains] > d[slot_scan_count] || m[stop_ack] > m[submitted_blocks] ||
        m[reduce_stop_ticks] > r.ticks[exit] - r.ticks[entry] ||
        m[reduce_local_count] > r.reduce_tokens * 2u + 1u)
        return false;
    if (z[data_wqes] > r.send_rows || z[data_doorbells] > z[data_wqes] ||
        (z[data_wqes] != 0) != (z[data_doorbells] != 0) ||
        (z[data_doorbells] != 0) != (z[first_data_wqe_tick] != 0) ||
        (z[first_data_wqe_tick] != 0) != (m[last_data_wqe_tick] != 0) ||
        (z[first_data_wqe_tick] && (z[first_data_wqe_tick] < r.ticks[initialized] ||
         z[first_data_wqe_tick] > m[last_data_wqe_tick])) ||
        z[mte_send_ticks] + z[urma_send_ticks] > r.work[send_submit] ||
        z[window_drains] + z[wait_drains] + z[pressure_drains] + z[abort_drains] > m[nonempty_drains])
        return false;
    if (m[submitted_blocks] && (!sender || !m[last_ack_tick])) return false;
    if ((m[last_data_wqe_tick] != 0) != (m[last_data_cqe_tick] != 0) ||
        m[last_data_wqe_tick] > m[last_data_cqe_tick] || m[last_data_cqe_tick] > m[last_ack_tick]) return false;
    for (uint32_t i = last_data_wqe_tick; i <= last_ack_tick; ++i)
        if (m[i] && (m[i] < r.ticks[initialized] || m[i] > r.ticks[data_done])) return false;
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
static_assert(static_cast<uint32_t>(c::StopSite::finish) == stop_finish);

#ifdef DEEP_GEMM_COMBINE_TRACE_LIGHT
template <typename Out, bool RMS>
struct Observer : c::DeviceIO<Out, RMS> {
    using Base = c::DeviceIO<Out, RMS>;
    __gm__ uint64_t* words;
    uint32_t send_rows = 0, reduce_tokens = 0;
    bool sending = false, reducing = false;

    __aicore__ Observer(const p::RunConfig& run, uint32_t id, uint32_t size, __gm__ Output* output)
        : Base(run, id, size),
          words(reinterpret_cast<__gm__ uint64_t*>(reinterpret_cast<uint64_t>(output) + uint64_t{id} * sizeof(Output))) {
#ifdef DEEP_GEMM_COMBINE_D7
        Base::data.trace.out = Base::reducer.timeline = &output[id].timeline;
#endif
    }
#ifdef DEEP_GEMM_COMBINE_D7
    __aicore__ __gm__ c::Timeline* timeline() { return Base::data.trace.out; }
    __aicore__ void observed_ready(uint32_t peer) {
        // S0 also checks Ready during finalization. Only record Reduce observations.
        if (!Base::peer_channels.entries)
            p::DeviceMemOps::store64(timeline()->observed + peer, p::DeviceMemOps::now_cycle());
    }
    __aicore__ bool notify(uint32_t peer, bool abort) {
        const auto before = Base::data.issued;
        const bool posted = Base::notify(peer, abort);
        if (posted && !abort && before == Base::data.issued)
            p::DeviceMemOps::store64(timeline()->ready_sent + peer, p::DeviceMemOps::now_cycle());
        return posted;
    }
    __aicore__ void store_ready_word(uint32_t rank, uint32_t word, uint32_t value) {
        Base::store_ready_word(rank, word, value);
        const uint32_t senders = c::groups(Base::run.pool_map.pool_size[static_cast<uint32_t>(p::PoolId::kC)]).send;
        if (rank % senders == Base::id)
            p::DeviceMemOps::store64(timeline()->ready_sent + rank, p::DeviceMemOps::now_cycle());
    }
    __aicore__ bool notify_mte_peer_all(uint32_t peer, uint32_t word_base = 0u) {
        const bool posted = Base::notify_mte_peer_all(peer, word_base);
        if (posted && word_base == 0u)
            p::DeviceMemOps::store64(timeline()->ready_sent + peer, p::DeviceMemOps::now_cycle());
        return posted;
    }
#endif
    __aicore__ void mark(Point point, uint64_t tick) { p::DeviceMemOps::store64(words + point, tick); }
    __aicore__ bool send(uint32_t s, uint32_t m, const p::RowDesc& row, bool shared, uint64_t& goal) {
        if (!sending) { mark(first_send, p::DeviceMemOps::now_cycle()); sending = true; }
        const bool posted = Base::send(s, m, row, shared, goal);
        send_rows += posted;
        return posted;
    }
    __aicore__ bool send_prepared_batch(const c::PreparedBlock* batch, uint32_t count,
                                        uint64_t* block_goals, bool defer_mte = false) {
        if (!sending) { mark(first_send, p::DeviceMemOps::now_cycle()); sending = true; }
        uint32_t total_rows = 0u, urma_count = 0u, mte_count = 0u;
        uint64_t vf_start = 0u, vf_end = 0u;
        bool did_defer = false;
        if (!Base::run_simt_prepare_batch(batch, count, total_rows, urma_count, mte_count,
                                          block_goals, vf_start, vf_end, defer_mte, did_defer))
            return false;
        send_rows += total_rows;
        if (urma_count) Base::flush_simt_urma(urma_count, vf_start, vf_end);
        if (mte_count && !did_defer) Base::submit_simt_mte(mte_count);
        return true;
    }
    __aicore__ int32_t send_wave(const c::PreparedBlock* items, uint32_t count, uint32_t wave,
                                 uint32_t& urma_out, uint32_t& mte_out) {
        if (!sending) { mark(first_send, p::DeviceMemOps::now_cycle()); sending = true; }
        const int32_t rc = Base::send_wave(items, count, wave, urma_out, mte_out);
        if (rc > 0) send_rows += urma_out + mte_out;
        return rc;
    }
    __aicore__ void start_reduce() {
        if (!reducing) { mark(first_reduce, p::DeviceMemOps::now_cycle()); reducing = true; }
    }
    __aicore__ void prefetch(uint32_t stage, uint32_t token, const uint32_t* ids, uint32_t count) {
#ifdef DEEP_GEMM_COMBINE_D7_TOKEN
        const bool first = !reducing;
#endif
        start_reduce();
        Base::prefetch(stage, token, ids, count);
#ifdef DEEP_GEMM_COMBINE_D7_TOKEN
        if (first) {
            c::fence<PIPE_MTE2, PIPE_S>(4u);
            p::DeviceMemOps::store64(&timeline()->input_done, p::DeviceMemOps::now_cycle());
        }
#endif
    }
    __aicore__ bool reduce(uint32_t token, const uint32_t* ids, uint32_t count) {
        start_reduce();
        const bool done = Base::reduce(token, ids, count);
#ifdef DEEP_GEMM_COMBINE_D7_TOKEN
        if (done && !reduce_tokens) {
            c::fence<PIPE_MTE3, PIPE_S>(4u);
            p::DeviceMemOps::store64(&timeline()->output_done, p::DeviceMemOps::now_cycle());
        }
#endif
        reduce_tokens += done;
        return done;
    }
    __aicore__ void private_store(uint64_t index, uint32_t value) {
        Base::private_store(index, value);
        if (index < Base::p.data_done || value != Base::run.epoch) return;
        if (index < Base::p.notify_done) mark(data_done, p::DeviceMemOps::now_cycle());
        else if (index < Base::p.mte_done) mark(notify_done, p::DeviceMemOps::now_cycle());
        else if (index >= Base::p.reduce_done && index < Base::p.errors) mark(reduce_done, p::DeviceMemOps::now_cycle());
    }
    __aicore__ void store(const p::RegionEntry& region, uint64_t index, uint32_t value) {
        Base::store(region, index, value);
        if (region.offset == Base::run.regions.c_end.offset && value == Base::run.epoch)
            mark(c_end, p::DeviceMemOps::now_cycle());
    }
    __aicore__ void finish_trace() {
        mark(exit, p::DeviceMemOps::now_cycle());
#ifdef DEEP_GEMM_COMBINE_D7
        p::DeviceMemOps::store64(&timeline()->batches, Base::data.trace.posted);
#endif
        auto* metadata = reinterpret_cast<__gm__ uint32_t*>(words + point_count);
        p::DeviceMemOps::store32(metadata, Base::run.epoch);
        p::DeviceMemOps::store32(metadata + 1, Base::run.shape.rank);
        p::DeviceMemOps::store32(metadata + 2, Base::id);
        p::DeviceMemOps::store32(metadata + 3, send_rows);
        p::DeviceMemOps::store32(metadata + 4, reduce_tokens);
        p::DeviceMemOps::barrier_ddr();
    }
};
#else
template <typename Out, bool RMS>
struct Observer : c::DeviceIO<Out, RMS> {
    using Base = c::DeviceIO<Out, RMS>;
    __gm__ uint64_t* trace_words;
    __gm__ ReadyStamp* ready_stamps;
    uint32_t senders, workers;
    uint32_t send_rows = 0, reduce_tokens = 0;
    uint64_t send_ticks = 0, service_ticks = 0, mte_ticks = 0, reduce_ticks = 0;
    uint64_t init_time = 0, full_time = 0, local_time = 0, row_time = 0;
    uint64_t slot_start = 0, slot_time = 0, ready_tick = 0;
    uint64_t full_calls = 0, local_calls = 0, batches = 0, scans = 0;
    uint64_t metrics[metric_count]{};
    uint64_t diagnostics[diagnostic_count]{};
    uint64_t polls = 0, completions = 0;
    uint32_t ready_peer = p::kNone;
    bool sent = false, reducing = false, data_finished = false;
    __aicore__ Observer(const p::RunConfig& run, uint32_t id, uint32_t size, __gm__ Record* output)
        : Base(run, id, size),
          trace_words(reinterpret_cast<__gm__ uint64_t*>(reinterpret_cast<uint64_t>(output) + uint64_t{id} * sizeof(Record))),
          ready_stamps(reinterpret_cast<__gm__ ReadyStamp*>(reinterpret_cast<uint64_t>(output) + uint64_t{size} * sizeof(Record))),
          senders(c::groups(size).send), workers(size) {}
    __aicore__ static uint64_t now() { return p::DeviceMemOps::now_cycle(); }
    __aicore__ void mark(Point point, uint64_t tick) { p::DeviceMemOps::store64(trace_words + point, tick); }
    __aicore__ void initialize(__gm__ c::CachedPeer* table) {
        const auto start = now();
        Base::initialize(table);
        init_time = now() - start;
    }
    __aicore__ bool stopped(c::StopSite site = c::StopSite::step) {
        const auto start = now();
        const bool result = Base::stopped();
        const auto elapsed = now() - start;
        ++metrics[static_cast<uint32_t>(site)];
        if (site == c::StopSite::reduce) metrics[reduce_stop_ticks] += elapsed;
        else if (Base::id < senders && !data_finished) {
            full_time += elapsed;
            ++full_calls;
        }
        return result;
    }
    __aicore__ bool local_stopped(bool for_reduce = false) {
        const auto start = now();
        const bool result = Base::local_stopped(for_reduce);
        const auto elapsed = now() - start;
        if (for_reduce) {
            metrics[reduce_stop_ticks] += elapsed;
            ++metrics[reduce_local_count];
        } else {
            local_time += elapsed;
            ++local_calls;
        }
        return result;
    }
    __aicore__ void begin_slot() { if (!data_finished) slot_start = now(); }
    __aicore__ void end_slot() {
        if (!data_finished) { slot_time += now() - slot_start; ++scans; }
    }
    __aicore__ void observed_ready(uint32_t peer) {
        if (reducing) return;
        ready_tick = now();
        ready_peer = peer;
        const uint32_t ranks = Base::run.shape.num_ranks;
        auto* matrix = reinterpret_cast<__gm__ uint64_t*>(ready_stamps + ranks);
        p::DeviceMemOps::store64(matrix + Base::id * ((ranks + 15u) & ~15u) + peer, ready_tick);
    }
    __aicore__ void prepare_rows(uint32_t s, uint32_t begin, uint32_t end) {
        const auto start = now();
        Base::prepare_rows(s, begin, end);
        row_time += now() - start;
        ++batches;
    }
    __aicore__ void prepare_rows_batch(const c::PreparedBlock* items, uint32_t count) {
        const auto start = now();
        Base::prepare_rows_batch(items, count);
        row_time += now() - start;
        for (uint32_t i = 0; i < count; ++i) {
            if (items[i].begin < items[i].end) { ++batches; break; }
        }
    }
    __aicore__ void prepare_wave_rows(const c::PreparedBlock* items, uint32_t count) {
        const auto start = now();
        Base::prepare_wave_rows(items, count);
        row_time += now() - start;
        if (count) ++batches;
    }
    __aicore__ p::RowDesc row(uint32_t s, uint32_t m) {
        const auto start = now();
        const auto value = Base::row(s, m);
        row_time += now() - start;
        return value;
    }
    __aicore__ void submitted_block(bool bypass, uint32_t pending) {
        ++metrics[submitted_blocks];
        if (bypass) ++metrics[bypass_blocks];
        if (pending > metrics[peak_pending]) metrics[peak_pending] = pending;
    }
    __aicore__ bool notify(uint32_t peer, bool abort) {
        const bool posted = Base::notify(peer, abort);
        if (posted && !abort) p::DeviceMemOps::store64(&ready_stamps[peer].tick, now());
        return posted;
    }
    __aicore__ void store_ready_word(uint32_t rank, uint32_t word, uint32_t value) {
        Base::store_ready_word(rank, word, value);
        if (rank % senders == Base::id) p::DeviceMemOps::store64(&ready_stamps[rank].tick, now());
    }
    __aicore__ bool notify_mte_peer_all(uint32_t peer, uint32_t word_base = 0u) {
        const bool posted = Base::notify_mte_peer_all(peer, word_base);
        if (posted && word_base == 0u) p::DeviceMemOps::store64(&ready_stamps[peer].tick, now());
        return posted;
    }
    __aicore__ bool post_piggyback_ready(uint32_t& cursor, uint32_t word_base = 0u) {
        const uint32_t before = cursor;
        const bool done = Base::post_piggyback_ready(cursor, word_base);
        if (word_base == 0u && cursor > before) {
            const auto tick = now();
            for (uint32_t k = before; k < cursor; ++k) {
                if (k != Base::run.shape.rank && !Base::is_mte_peer(k) && (k % senders == Base::id))
                    p::DeviceMemOps::store64(&ready_stamps[k].tick, tick);
            }
        }
        return done;
    }
    __aicore__ void record_commit(uint32_t before) {
        const uint32_t rows = Base::data.committed - before;
        if (!rows) return;
        const auto tick = now();
        if (!diagnostics[data_doorbells]) diagnostics[first_data_wqe_tick] = tick;
        ++diagnostics[data_doorbells];
        diagnostics[data_wqes] += rows;
        metrics[last_data_wqe_tick] = tick;
    }
    __aicore__ void flush_data(uint32_t threshold) {
        const auto before = Base::data.committed;
        Base::flush_data(threshold);
        record_commit(before);
    }
    __aicore__ bool send(uint32_t s, uint32_t m, const p::RowDesc& row, bool shared, uint64_t& goal) {
        const auto start = now();
        if (!sent) { mark(first_send, start); sent = true; }
        const uint32_t committed = Base::data.committed;
        const bool result = Base::send(s, m, row, shared, goal);
        record_commit(committed);
        const auto elapsed = now() - start;
        send_ticks += elapsed;
        if (result) {
            ++send_rows;
            diagnostics[goal ? urma_send_ticks : mte_send_ticks] += elapsed;
        }
        return result;
    }
    __aicore__ bool send_prepared_batch(const c::PreparedBlock* batch, uint32_t count,
                                        uint64_t* block_goals, bool defer_mte = false) {
        const auto start = now();
        if (!sent) { mark(first_send, start); sent = true; }
        if (Base::data.staged) flush_data(1u);
        uint32_t total_rows = 0u, urma_count = 0u, mte_count = 0u;
        uint64_t vf_start = 0u, vf_end = 0u;
        bool did_defer = false;
        if (!Base::run_simt_prepare_batch(batch, count, total_rows, urma_count, mte_count,
                                          block_goals, vf_start, vf_end, defer_mte, did_defer))
            return false;
        send_rows += total_rows;
        if (urma_count) {
            const uint32_t before = Base::data.committed;
            Base::flush_simt_urma(urma_count, vf_start, vf_end);
            record_commit(before);
        }
        const auto after_urma = now();
        const auto urma_elapsed = after_urma - start;
        send_ticks += urma_elapsed;
        diagnostics[urma_send_ticks] += urma_elapsed;
        if (mte_count && !did_defer) {
            Base::submit_simt_mte(mte_count);
            const auto mte_elapsed = now() - after_urma;
            send_ticks += mte_elapsed;
            diagnostics[mte_send_ticks] += mte_elapsed;
        }
        return true;
    }
    __aicore__ int32_t send_wave(const c::PreparedBlock* items, uint32_t count, uint32_t wave,
                                 uint32_t& urma_out, uint32_t& mte_out) {
        const auto start = now();
        if (!sent) { mark(first_send, start); sent = true; }
        if (Base::data.staged) flush_data(1u);
        const int32_t rc = Base::send_wave(items, count, wave, urma_out, mte_out);
        if (rc > 0) {
            const auto tick = now();
            const auto elapsed = tick - start;
            send_ticks += elapsed;
            diagnostics[urma_send_ticks] += elapsed;
            send_rows += urma_out + mte_out;
            if (urma_out) {
                if (!diagnostics[data_doorbells]) diagnostics[first_data_wqe_tick] = tick;
                ++diagnostics[data_doorbells];
                diagnostics[data_wqes] += urma_out;
                metrics[last_data_wqe_tick] = tick;
            }
            if (wave + 1u == c::kNumWaves) {
                for (uint32_t k = 0u; k < Base::run.shape.num_ranks; ++k) {
                    if (k != Base::run.shape.rank && !Base::is_mte_peer(k) && (k % senders == Base::id))
                        p::DeviceMemOps::store64(&ready_stamps[k].tick, tick);
                }
            }
        }
        return rc;
    }
    __aicore__ void count_polls(bool inner, uint32_t budget = c::kCqPollBudget) {
        const auto before = Base::data.cq_tail;
        const auto start = now();
        const auto attempts = c::poll_completions(Base::data, budget);
        if (!attempts) return;
        const uint32_t retired = Base::data.cq_tail - before;
        polls += attempts;
        completions += retired;
        if (!diagnostics[first_poll_tick]) diagnostics[first_poll_tick] = start;
        diagnostics[last_poll_tick] = start;
        if (inner) {
            diagnostics[inner_polls] += attempts;
            diagnostics[inner_cqes] += retired;
        }
        if (retired) metrics[last_data_cqe_tick] = now();
    }
    __aicore__ void poll_data() {
        const auto start = now();
        count_polls(true);
        service_ticks += now() - start;
    }
    __aicore__ void poll_data_tail() {
        const auto start = now();
        count_polls(false, 32u);
        service_ticks += now() - start;
    }
    __aicore__ void service() {
        if (Base::id < senders && !data_finished) {
            const auto start = now();
            const auto committed = Base::data.committed;
            Base::data.flush();
            record_commit(committed);
            Base::control.flush();
            count_polls(false);
            c::poll_completions(Base::control);
            service_ticks += now() - start;
        } else Base::service();
    }
    __aicore__ void drain_mte(c::DrainReason why) {
        const auto start = now();
        ++metrics[nonempty_drains];
        if (why == c::DrainReason::window) ++diagnostics[window_drains];
        if (why == c::DrainReason::wait) ++diagnostics[wait_drains];
        if (why == c::DrainReason::pressure) ++diagnostics[pressure_drains];
        if (why == c::DrainReason::abort) ++diagnostics[abort_drains];
        Base::drain_mte(why);
        mte_ticks += now() - start;
    }
    __aicore__ void drain_mte_wave(uint32_t wave) {
        const auto start = now();
        ++metrics[nonempty_drains];
        Base::drain_mte_wave(wave);
        mte_ticks += now() - start;
    }
    __aicore__ void prefetch(uint32_t stage, uint32_t token, const uint32_t* ids, uint32_t count) {
        const auto start = now();
        if (!reducing) { mark(first_reduce, start); reducing = true; }
        Base::prefetch(stage, token, ids, count);
        reduce_ticks += now() - start;
    }
    __aicore__ bool reduce(uint32_t token, const uint32_t* ids, uint32_t count) {
        const auto start = now();
        if (!reducing) { mark(first_reduce, start); reducing = true; }
        const bool result = Base::reduce(token, ids, count);
        reduce_ticks += now() - start;
        if (result) ++reduce_tokens;
        return result;
    }
    __aicore__ void private_store_relaxed(uint64_t index, uint32_t value) {
        Base::private_store_relaxed(index, value);
        if (index < Base::p.data_done) metrics[last_ack_tick] = now();
    }
    __aicore__ void private_store(uint64_t index, uint32_t value) {
        Base::private_store(index, value);
        if (index < Base::p.data_done) metrics[last_ack_tick] = now();
        if (value != Base::run.epoch) return;
        if (Base::id < senders && index == Base::p.data_done + Base::id) {
            mark(data_done, now()); data_finished = true;
        } else if (Base::id < senders && index == Base::p.notify_done + Base::id) mark(notify_done, now());
        else if (index >= Base::p.reduce_done && index < Base::p.errors)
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
        put(task_load_store_ticks, 0);
        put(stop_poll_count, full_calls);
        put(local_stop_count, local_calls);
        put(row_batches, batches);
        put(slot_scan_count, scans);
        put(task_load_count, 0);
        put(task_store_count, 0);
        put(cq_poll_count, polls);
        put(cq_retired_count, completions);
        put(last_rank_ready_tick, ready_tick);
        put(last_ready_rank, ready_peer);
        for (uint32_t i = 0; i < metric_count; ++i)
            p::DeviceMemOps::store64(trace_words + offsetof(Record, metrics) / sizeof(uint64_t) + i, metrics[i]);
        for (uint32_t i = 0; i < diagnostic_count; ++i)
            p::DeviceMemOps::store64(trace_words + offsetof(Record, diagnostics) / sizeof(uint64_t) + i, diagnostics[i]);
        p::DeviceMemOps::barrier_ddr();
    }
};
#endif

template <typename Out, bool RMS>
__aicore__ inline void run(const p::RunConfig& config, uint32_t id, uint32_t workers,
                           __gm__ Output* output, uint64_t entry_tick, __gm__ c::CachedPeer* table) {
    // Follow the existing PipelineTimer's flat GM stores. Keep no local
    // over-aligned aggregate whose address crosses observer/engine calls.
#ifdef DEEP_GEMM_COMBINE_D7
    const auto loaded = p::DeviceMemOps::now_cycle();
    Observer<Out, RMS> io(config, id, workers, output);
    const auto built = p::DeviceMemOps::now_cycle();
    io.initialize(table);
    const auto peers_done = p::DeviceMemOps::now_cycle();
#elif defined(DEEP_GEMM_COMBINE_TRACE_LIGHT)
    Observer<Out, RMS> io(config, id, workers, output);
    io.initialize(table);
#else
    const auto loaded = p::DeviceMemOps::now_cycle();
    Observer<Out, RMS> io(config, id, workers, output);
    io.diagnostics[config_loaded_tick] = loaded;
    io.diagnostics[io_built_tick] = p::DeviceMemOps::now_cycle();
    io.initialize(table);
    io.diagnostics[peers_done_tick] = p::DeviceMemOps::now_cycle();
#endif
    c::Engine<Observer<Out, RMS>> engine(io, id, workers);
    io.mark(entry, entry_tick);
    io.mark(initialized, p::DeviceMemOps::now_cycle());
#ifdef DEEP_GEMM_COMBINE_D7
    p::DeviceMemOps::store64(&io.timeline()->config_loaded, loaded);
    p::DeviceMemOps::store64(&io.timeline()->io_built, built);
    p::DeviceMemOps::store64(&io.timeline()->peers_done, peers_done);
#endif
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
                              __gm__ Output* output, uint64_t start, __gm__ c::CachedPeer* table) {
    if (config.output_is_fp32) {
        if (config.enable_rms_norm) run<float, true>(config, id, workers, output, start, table);
        else run<float, false>(config, id, workers, output, start, table);
    } else {
        if (config.enable_rms_norm) run<bfloat16_t, true>(config, id, workers, output, start, table);
        else run<bfloat16_t, false>(config, id, workers, output, start, table);
    }
}
#endif
}  // namespace pooled_combine_trace
