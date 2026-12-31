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
    return stamp.tick && stamp.tick >= r.ticks[data_done] && stamp.tick <= r.ticks[notify_done];
}
// D6: a separate binary writes just stage markers and coverage counts.
struct alignas(128) LightRecord {
    uint64_t ticks[point_count];
    uint32_t epoch, rank, worker, send_rows, reduce_tokens;
};
static_assert(sizeof(LightRecord) == 128 && offsetof(LightRecord, epoch) == point_count * 8u);

// Fine-grained per-worker Combine timeline events (allocated externally only
// in five-pool --profile 1 Full5ProfileBuffer; zero cost for --profile 0 and
// standalone Combine).
inline constexpr uint32_t kCombineTraceCapPerWorker = 512u;

enum class CombineTraceKind : uint32_t {
    kNone = 0u,
    kInit = 1u,
    kSendBatch = 2u,
    kSendShared = 3u,
    kSendScalar = 4u,
    kDrainMte = 5u,
    kTailWait = 6u,
    kNotifyReady = 7u,
    kResetBank = 8u,
    kClaimMeta = 9u,
    kPreArrivalWait = 10u,
    kSentinelWait = 11u,
    kReduceHit = 12u,
    kReduceMiss = 13u,
    kCEndWait = 14u,
};

struct alignas(32) CombineTraceEvent {
    uint64_t begin_cycle;
    uint64_t end_cycle;
    uint32_t kind;
    uint32_t arg0;
    uint32_t arg1;
    uint32_t pad;
};
static_assert(sizeof(CombineTraceEvent) == 32u);

struct alignas(128) CombineWorkerTrace {
    uint32_t count;
    uint32_t overflow;
    uint32_t reserved[30];
    CombineTraceEvent events[kCombineTraceCapPerWorker];
};
static_assert(sizeof(CombineWorkerTrace) % 128u == 0u);

struct alignas(128) CombineTraceBuffer {
    CombineWorkerTrace workers[64];
};
#ifdef DEEP_GEMM_COMBINE_TRACE_LIGHT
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
struct Observer : c::DeviceIO {
    using Base = c::DeviceIO;
    __gm__ uint64_t* words;
    __gm__ CombineWorkerTrace* wt = nullptr;
    uint32_t ev_count = 0u, ev_overflow = 0u;
    uint32_t send_rows = 0, reduce_tokens = 0;
    bool sending = false, reducing = false;
    uint64_t data_done_tick = 0u, notify_done_tick = 0u, reduce_done_tick = 0u;
    bool tail_wait_active = false;
    uint64_t tail_wait_t0 = 0u, tail_wait_t1 = 0u;
    uint32_t tail_wait_polls = 0u;
    bool pre_wait_active = false;
    uint64_t pre_wait_t0 = 0u, pre_wait_t1 = 0u;
    uint32_t pre_wait_cnt = 0u;
    bool sent_wait_active = false;
    uint64_t sent_wait_t0 = 0u, sent_wait_t1 = 0u;
    uint32_t sent_wait_cnt = 0u;
    uint64_t reduce_step_t0 = 0u;
    uint32_t sentinel_launch_cnt[2]{0u, 0u};

    __aicore__ Observer(const p::RunConfig& run, uint32_t id, uint32_t size, __gm__ Output* output,
                        __gm__ CombineTraceBuffer* events_buf = nullptr)
        : Base(run, id, size),
          words(reinterpret_cast<__gm__ uint64_t*>(reinterpret_cast<uint64_t>(output) + uint64_t{id} * sizeof(Output))),
          wt((events_buf != nullptr && id < 64u) ? &events_buf->workers[id] : nullptr) {}

    __aicore__ static uint64_t now() { return p::DeviceMemOps::now_cycle(); }
    __aicore__ void mark(Point point, uint64_t tick) { p::DeviceMemOps::store64(words + point, tick); }
    __aicore__ void emit_event(uint64_t t0, uint64_t t1, CombineTraceKind kind,
                               uint32_t arg0 = 0u, uint32_t arg1 = 0u) {
        if (wt == nullptr || t1 < t0) return;
        if (ev_count < kCombineTraceCapPerWorker) {
            auto& ev = wt->events[ev_count];
            p::DeviceMemOps::store64(&ev.begin_cycle, t0);
            p::DeviceMemOps::store64(&ev.end_cycle, t1);
            p::DeviceMemOps::store32(&ev.kind, static_cast<uint32_t>(kind));
            p::DeviceMemOps::store32(&ev.arg0, arg0);
            p::DeviceMemOps::store32(&ev.arg1, arg1);
            p::DeviceMemOps::store32(&ev.pad, 0u);
            ++ev_count;
        } else {
            ++ev_overflow;
        }
    }
    __aicore__ void flush_tail_wait() {
        if (!tail_wait_active) return;
        emit_event(tail_wait_t0, tail_wait_t1, CombineTraceKind::kTailWait, tail_wait_polls, 0u);
        tail_wait_active = false;
        tail_wait_polls = 0u;
    }
    __aicore__ void flush_reduce_waits() {
        if (pre_wait_active) {
            emit_event(pre_wait_t0, pre_wait_t1, CombineTraceKind::kPreArrivalWait, pre_wait_cnt, 0u);
            pre_wait_active = false;
            pre_wait_cnt = 0u;
        }
        if (sent_wait_active) {
            emit_event(sent_wait_t0, sent_wait_t1, CombineTraceKind::kSentinelWait, sent_wait_cnt, 0u);
            sent_wait_active = false;
            sent_wait_cnt = 0u;
        }
    }
    __aicore__ void initialize(__gm__ c::CachedPeer* table) {
        const auto t0 = wt != nullptr ? now() : 0u;
        Base::initialize(table);
        if (wt != nullptr) emit_event(t0, now(), CombineTraceKind::kInit, Base::id, Base::workers);
    }
    __aicore__ bool send(uint32_t s, uint32_t m, const p::RowDesc& row, bool shared, uint64_t& goal,
                         uint64_t* mesh_goal = nullptr, uint32_t seg_begin = 0u, uint32_t seg_end = p::kBlockM) {
        flush_tail_wait();
        const auto t0 = now();
        if (!sending) { mark(first_send, t0); sending = true; }
        const bool posted = Base::send(s, m, row, shared, goal, mesh_goal, seg_begin, seg_end);
        if (posted) {
            ++send_rows;
            if (wt != nullptr)
                emit_event(t0, now(), shared ? CombineTraceKind::kSendShared : CombineTraceKind::kSendScalar, s, m);
        }
        return posted;
    }
    __aicore__ bool send_prepared_batch(const c::PreparedBlock* batch, uint32_t count,
                                        uint32_t* block_goals, bool defer_mte = false,
                                        uint32_t* mesh_goals = nullptr) {
        flush_tail_wait();
        const auto t0 = now();
        if (!sending) { mark(first_send, t0); sending = true; }
        uint32_t total_rows = 0u, urma_count = 0u, mte_count = 0u, mesh_count = 0u;
        bool did_defer = false, clos_cqe = true, mesh_cqe = true;
        if (!Base::run_simt_prepare_batch(batch, count, total_rows, urma_count, mte_count,
                                          block_goals, defer_mte, did_defer,
                                          &mesh_count, mesh_goals, &clos_cqe, &mesh_cqe))
            return false;
        const uint32_t rows_sent = urma_count + mte_count + mesh_count;
        send_rows += rows_sent;
        Base::flush_simt_pair(urma_count, mesh_count, clos_cqe, mesh_cqe);
        if (mte_count && !did_defer) Base::submit_simt_mte(mte_count);
        if (wt != nullptr) {
            bool any_shared = false;
            for (uint32_t k = 0u; k < count; ++k) {
                if (batch[k].kind != 0u && batch[k].end > batch[k].begin) { any_shared = true; break; }
            }
            emit_event(t0, now(),
                       any_shared ? CombineTraceKind::kSendShared : CombineTraceKind::kSendBatch,
                       count ? batch[0].block : 0u, rows_sent);
        }
        return true;
    }
    __aicore__ bool send_prebuilt_batch(const c::PreparedBlock* batch, uint32_t count,
                                        const c::PrebuiltBlockMeta* metas,
                                        uint32_t* block_goals, bool defer_mte,
                                        uint32_t* mesh_goals) {
        flush_tail_wait();
        const auto t0 = now();
        if (!sending) { mark(first_send, t0); sending = true; }
        uint32_t rows_sent = 0u;
        if (!Base::send_prebuilt_batch(batch, count, metas, block_goals, defer_mte,
                                       mesh_goals, &rows_sent))
            return false;
        send_rows += rows_sent;
        if (wt != nullptr) {
            emit_event(t0, now(), CombineTraceKind::kSendBatch,
                       count ? batch[0].block : 0u, rows_sent);
        }
        return true;
    }
    __aicore__ void drain_mte(c::DrainReason why) {
        flush_tail_wait();
        const auto t0 = wt != nullptr ? now() : 0u;
        Base::drain_mte(why);
        if (wt != nullptr) emit_event(t0, now(), CombineTraceKind::kDrainMte, static_cast<uint32_t>(why), 0u);
    }
    __aicore__ void poll_data_tail() {
        const auto t0 = (wt != nullptr && !reducing) ? now() : 0u;
        Base::poll_data_tail();
        if (wt != nullptr && !reducing) {
            const auto t1 = now();
            if (!tail_wait_active) {
                tail_wait_active = true;
                tail_wait_t0 = t0;
                tail_wait_polls = 0u;
            }
            tail_wait_t1 = t1;
            ++tail_wait_polls;
        }
    }
    __aicore__ void reset_inactive_bank(uint32_t reduce_id, uint32_t num_reducers) {
        flush_tail_wait();
        flush_reduce_waits();
        const auto t0 = wt != nullptr ? now() : 0u;
        Base::reset_inactive_bank(reduce_id, num_reducers);
        if (wt != nullptr) emit_event(t0, now(), CombineTraceKind::kResetBank, reduce_id, num_reducers);
    }
    __aicore__ void prepare_sentinel_meta(uint32_t begin, uint32_t count) {
        flush_tail_wait();
        flush_reduce_waits();
        reduce_step_t0 = 0u;
        const auto t0 = wt != nullptr ? now() : 0u;
        Base::prepare_sentinel_meta(begin, count);
        if (wt != nullptr) emit_event(t0, now(), CombineTraceKind::kClaimMeta, begin, count);
    }
    __aicore__ bool preload_full_sentinel_meta() {
        flush_tail_wait();
        flush_reduce_waits();
        reduce_step_t0 = 0u;
        const auto t0 = wt != nullptr ? now() : 0u;
        const bool ok = Base::preload_full_sentinel_meta();
        if (ok && wt != nullptr) emit_event(t0, now(), CombineTraceKind::kClaimMeta, 0u, Base::run.shape.num_tokens);
        return ok;
    }
    __aicore__ void prepare_token_meta(uint32_t begin, uint32_t count) {
        flush_tail_wait();
        flush_reduce_waits();
        reduce_step_t0 = 0u;
        const auto t0 = wt != nullptr ? now() : 0u;
        Base::prepare_token_meta(begin, count);
        if (wt != nullptr) emit_event(t0, now(), CombineTraceKind::kClaimMeta, begin, count);
    }
    __aicore__ void sentinel_pre_arrival_backoff() {
        reduce_step_t0 = 0u;
        if (sent_wait_active) {
            emit_event(sent_wait_t0, sent_wait_t1, CombineTraceKind::kSentinelWait, sent_wait_cnt, 0u);
            sent_wait_active = false;
            sent_wait_cnt = 0u;
        }
        const auto t0 = wt != nullptr ? now() : 0u;
        Base::sentinel_pre_arrival_backoff();
        if (wt != nullptr) {
            const auto t1 = now();
            if (!pre_wait_active) {
                pre_wait_active = true;
                pre_wait_t0 = t0;
                pre_wait_cnt = 0u;
            }
            pre_wait_t1 = t1;
            ++pre_wait_cnt;
        }
    }
    __aicore__ void sentinel_handoff_backoff() {
        reduce_step_t0 = 0u;
        if (sent_wait_active) {
            emit_event(sent_wait_t0, sent_wait_t1, CombineTraceKind::kSentinelWait, sent_wait_cnt, 0u);
            sent_wait_active = false;
            sent_wait_cnt = 0u;
        }
        const auto t0 = wt != nullptr ? now() : 0u;
        Base::sentinel_handoff_backoff();
        if (wt != nullptr) {
            const auto t1 = now();
            if (!pre_wait_active) {
                pre_wait_active = true;
                pre_wait_t0 = t0;
                pre_wait_cnt = 0u;
            }
            pre_wait_t1 = t1;
            ++pre_wait_cnt;
        }
    }
    __aicore__ void sentinel_backoff() {
        reduce_step_t0 = 0u;
        if (pre_wait_active) {
            emit_event(pre_wait_t0, pre_wait_t1, CombineTraceKind::kPreArrivalWait, pre_wait_cnt, 0u);
            pre_wait_active = false;
            pre_wait_cnt = 0u;
        }
        const auto t0 = wt != nullptr ? now() : 0u;
        Base::sentinel_backoff();
        if (wt != nullptr) {
            const auto t1 = now();
            if (!sent_wait_active) {
                sent_wait_active = true;
                sent_wait_t0 = t0;
                sent_wait_cnt = 0u;
            }
            sent_wait_t1 = t1;
            ++sent_wait_cnt;
        }
    }
    __aicore__ void reduce_tail_backoff() {
        reduce_step_t0 = 0u;
        if (pre_wait_active) {
            emit_event(pre_wait_t0, pre_wait_t1, CombineTraceKind::kPreArrivalWait, pre_wait_cnt, 0u);
            pre_wait_active = false;
            pre_wait_cnt = 0u;
        }
        const auto t0 = wt != nullptr ? now() : 0u;
        Base::reduce_tail_backoff();
        if (wt != nullptr) {
            const auto t1 = now();
            if (!sent_wait_active) {
                sent_wait_active = true;
                sent_wait_t0 = t0;
                sent_wait_cnt = 0u;
            }
            sent_wait_t1 = t1;
            ++sent_wait_cnt;
        }
    }
    __aicore__ bool probe_sentinel_mask(uint64_t pending_mask, uint64_t& ready_mask,
                                        bool parallel = true) {
        reduce_step_t0 = 0u;
        return Base::probe_sentinel_mask(pending_mask, ready_mask, parallel);
    }
    __aicore__ void sentinel_startup_backoff() {
        reduce_step_t0 = 0u;
        const auto t0 = wt != nullptr ? now() : 0u;
        Base::sentinel_startup_backoff();
        if (wt != nullptr) emit_event(t0, now(), CombineTraceKind::kPreArrivalWait, 1u, 1u);
    }
    __aicore__ void start_reduce() {
        if (!reducing) { flush_tail_wait(); mark(first_reduce, now()); reducing = true; }
    }
    __aicore__ void prefetch(uint32_t stage, uint32_t token, const uint32_t* ids, uint32_t count) {
        flush_reduce_waits();
        if (wt != nullptr && reduce_step_t0 == 0u) reduce_step_t0 = now();
        start_reduce();
        Base::prefetch(stage, token, ids, count);
    }
    __aicore__ bool reduce(uint32_t token, const uint32_t* ids, uint32_t count) {
        flush_reduce_waits();
        const auto t0 = (wt != nullptr) ? (reduce_step_t0 ? reduce_step_t0 : now()) : 0u;
        start_reduce();
        const bool done = Base::reduce(token, ids, count);
        if (wt != nullptr) {
            emit_event(t0, now(), CombineTraceKind::kReduceHit, token, count);
            reduce_step_t0 = 0u;
        }
        reduce_tokens += done;
        return done;
    }
    __aicore__ uint32_t reduce_sentinel_launch(uint32_t token, const uint32_t* ids, uint32_t count) {
        flush_reduce_waits();
        if (wt != nullptr && reduce_step_t0 == 0u) reduce_step_t0 = now();
        start_reduce();
        const uint32_t out = Base::reduce_sentinel_launch(token, ids, count);
        if (out < 2u) sentinel_launch_cnt[out] = count;
        return out;
    }
    __aicore__ bool reduce_sentinel_commit(uint32_t token, uint32_t out) {
        const bool done = Base::reduce_sentinel_commit(token, out);
        if (wt != nullptr) {
            const auto t1 = now();
            const auto t0 = reduce_step_t0 ? reduce_step_t0 : t1;
            emit_event(t0, t1, done ? CombineTraceKind::kReduceHit : CombineTraceKind::kReduceMiss,
                       token, out < 2u ? sentinel_launch_cnt[out] : 0u);
            reduce_step_t0 = t1;
        }
        reduce_tokens += done;
        return done;
    }
    __aicore__ void finish_reduce() {
        flush_reduce_waits();
        reduce_step_t0 = 0u;
        Base::finish_reduce();
    }
    __aicore__ void private_store(uint64_t index, uint32_t value) {
        Base::private_store(index, value);
        if (index < Base::p.data_done || value != Base::run.epoch) return;
        if (index < Base::p.notify_done) {
            flush_tail_wait();
            data_done_tick = now();
            mark(data_done, data_done_tick);
        } else if (index < Base::p.reduce_done) {
            notify_done_tick = now();
            mark(notify_done, notify_done_tick);
            if (wt != nullptr) {
                const uint64_t span_begin = data_done_tick ? data_done_tick
                                                           : (reducing ? reduce_done_tick : 0u);
                if (span_begin && notify_done_tick >= span_begin)
                    emit_event(span_begin, notify_done_tick, CombineTraceKind::kNotifyReady, 0u, 0u);
                if (reduce_step_t0 != 0u && notify_done_tick > reduce_step_t0)
                    reduce_step_t0 = notify_done_tick;
            }
        } else if (index < Base::p.errors) {
            flush_reduce_waits();
            reduce_step_t0 = 0u;
            reduce_done_tick = now();
            mark(reduce_done, reduce_done_tick);
        }
    }
    __aicore__ void store(const p::RegionEntry& region, uint64_t index, uint32_t value) {
        Base::store(region, index, value);
        if (region.offset == Base::run.regions.c_end.offset && value == Base::run.epoch) {
            const auto t = now();
            mark(c_end, t);
            if (wt != nullptr && Base::id == 0u && notify_done_tick && t >= notify_done_tick)
                emit_event(notify_done_tick, t, CombineTraceKind::kCEndWait, 0u, 0u);
        }
    }
    __aicore__ void finish_trace() {
        flush_tail_wait();
        flush_reduce_waits();
        mark(exit, now());
        auto* metadata = reinterpret_cast<__gm__ uint32_t*>(words + point_count);
        p::DeviceMemOps::store32(metadata, Base::run.epoch);
        p::DeviceMemOps::store32(metadata + 1, Base::run.shape.rank);
        p::DeviceMemOps::store32(metadata + 2, Base::id);
        p::DeviceMemOps::store32(metadata + 3, send_rows);
        p::DeviceMemOps::store32(metadata + 4, reduce_tokens);
        if (wt != nullptr) {
            p::DeviceMemOps::barrier_ddr();
            p::DeviceMemOps::store32(&wt->count, ev_count);
            p::DeviceMemOps::store32(&wt->overflow, ev_overflow);
        }
        p::DeviceMemOps::barrier_ddr();
    }
};
#else
struct Observer : c::DeviceIO {
    using Base = c::DeviceIO;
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
          senders(c::groups(size, run.flags).send), workers(size) {}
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
    __aicore__ bool send(uint32_t s, uint32_t m, const p::RowDesc& row, bool shared, uint64_t& goal,
                         uint64_t* mesh_goal = nullptr, uint32_t seg_begin = 0u, uint32_t seg_end = p::kBlockM) {
        const auto start = now();
        if (!sent) { mark(first_send, start); sent = true; }
        const uint32_t committed = Base::data.committed;
        const bool result = Base::send(s, m, row, shared, goal, mesh_goal, seg_begin, seg_end);
        record_commit(committed);
        const auto elapsed = now() - start;
        send_ticks += elapsed;
        if (result) {
            ++send_rows;
            const bool net = goal != 0u || (mesh_goal && *mesh_goal != 0u);
            diagnostics[net ? urma_send_ticks : mte_send_ticks] += elapsed;
        }
        return result;
    }
    __aicore__ bool send_prepared_batch(const c::PreparedBlock* batch, uint32_t count,
                                        uint32_t* block_goals, bool defer_mte = false,
                                        uint32_t* mesh_goals = nullptr) {
        const auto start = now();
        if (!sent) { mark(first_send, start); sent = true; }
        if (Base::data.staged) flush_data(1u);
        uint32_t total_rows = 0u, urma_count = 0u, mte_count = 0u, mesh_count = 0u;
        bool did_defer = false, clos_cqe = true, mesh_cqe = true;
        if (!Base::run_simt_prepare_batch(batch, count, total_rows, urma_count, mte_count,
                                          block_goals, defer_mte, did_defer,
                                          &mesh_count, mesh_goals, &clos_cqe, &mesh_cqe))
            return false;
        send_rows += urma_count + mte_count + mesh_count;
        {
            const uint32_t before = Base::data.committed;
            Base::flush_simt_pair(urma_count, mesh_count, clos_cqe, mesh_cqe);
            if (urma_count) record_commit(before);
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
    __aicore__ bool send_prebuilt_batch(const c::PreparedBlock* batch, uint32_t count,
                                        const c::PrebuiltBlockMeta* metas,
                                        uint32_t* block_goals, bool defer_mte,
                                        uint32_t* mesh_goals) {
        const auto start = now();
        if (!sent) { mark(first_send, start); sent = true; }
        const uint32_t before = Base::data.committed;
        uint32_t rows_sent = 0u;
        if (!Base::send_prebuilt_batch(batch, count, metas, block_goals, defer_mte,
                                       mesh_goals, &rows_sent))
            return false;
        send_rows += rows_sent;
        if (Base::data.committed != before) record_commit(before);
        const auto elapsed = now() - start;
        send_ticks += elapsed;
        diagnostics[urma_send_ticks] += elapsed;
        return true;
    }
    __aicore__ void count_polls(bool inner, uint32_t budget = c::kCqPollBudget) {
        const auto before = Base::data.cq_tail;
        const auto start = now();
        const auto attempts = c::poll_completions(Base::data, budget);
        if (Base::has_fullmesh()) (void)c::poll_completions(Base::mesh, budget);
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
            if (Base::has_fullmesh()) Base::mesh.flush();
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
    __aicore__ uint32_t reduce_sentinel_launch(uint32_t token, const uint32_t* ids, uint32_t count) {
        const auto start = now();
        if (!reducing) { mark(first_reduce, start); reducing = true; }
        const uint32_t out = Base::reduce_sentinel_launch(token, ids, count);
        reduce_ticks += now() - start;
        return out;
    }
    __aicore__ bool reduce_sentinel_commit(uint32_t token, uint32_t out) {
        const auto start = now();
        const bool result = Base::reduce_sentinel_commit(token, out);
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

__aicore__ inline void run(const p::RunConfig& config, uint32_t id, uint32_t workers,
                           __gm__ Output* output, uint64_t entry_tick, __gm__ c::CachedPeer* table = nullptr,
                           __gm__ CombineTraceBuffer* events_buf = nullptr) {
    // Follow the existing PipelineTimer's flat GM stores. Keep no local
    // over-aligned aggregate whose address crosses observer/engine calls.
#ifdef DEEP_GEMM_COMBINE_TRACE_LIGHT
    Observer io(config, id, workers, output, events_buf);
    io.initialize(table);
#else
    (void)events_buf;
    const auto loaded = p::DeviceMemOps::now_cycle();
    Observer io(config, id, workers, output);
    io.diagnostics[config_loaded_tick] = loaded;
    io.diagnostics[io_built_tick] = p::DeviceMemOps::now_cycle();
    io.initialize(table);
    io.diagnostics[peers_done_tick] = p::DeviceMemOps::now_cycle();
#endif
    c::Engine<Observer> engine(io, id, workers);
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
                              __gm__ Output* output, uint64_t start, __gm__ c::CachedPeer* table = nullptr,
                              __gm__ CombineTraceBuffer* events_buf = nullptr) {
    run(config, id, workers, output, start, table, events_buf);
}
#endif
}  // namespace pooled_combine_trace
