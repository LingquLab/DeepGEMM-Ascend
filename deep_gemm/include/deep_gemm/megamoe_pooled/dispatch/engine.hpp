#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// MegaMoE v2 Dispatch pool core state machine (Host/Device shared via IO policy).
// Implements Stage 0..4, 64-bit topk_idx validation, default & compact return_id,
// shared zero-copy (MM-012), ExpertBlockCount (MM-016), optional stats (MM-010),
// non-blocking Send/Recv/Shared cooperative loop (MM-013), PeerAbort Scheme A (MM-006),
// and compile-time zero-overhead Send/Recv cycle tracing (dispatch/trace.hpp).

#include <cstdint>
#include <type_traits>

#include <deep_gemm/megamoe_pooled/dispatch/config.hpp>

namespace deep_gemm::megamoe_pooled::dispatch {

template <typename T, typename = void>
struct HasUbBatch {
    static constexpr bool value = false;
};

template <typename T>
struct HasUbBatch<T, std::void_t<decltype(T::kSupportsUbBatch)>> {
    static constexpr bool value = T::kSupportsUbBatch;
};

template <typename T, typename = void>
struct HasFusedStage12a {
    static constexpr bool value = false;
};

template <typename T>
struct HasFusedStage12a<T, std::void_t<decltype(T::kSupportsFusedStage12a)>> {
    static constexpr bool value = T::kSupportsFusedStage12a;
};

template <typename T, typename = void>
struct HasBatchedStage2 {
    static constexpr bool value = false;
};

template <typename T>
struct HasBatchedStage2<T, std::void_t<decltype(T::kSupportsBatchedStage2)>> {
    static constexpr bool value = T::kSupportsBatchedStage2;
};

template <typename T, typename = void>
struct HasFastWqeSend {
    static constexpr bool value = false;
};

template <typename T>
struct HasFastWqeSend<T, std::void_t<decltype(T::kSupportsFastWqeSend)>> {
    static constexpr bool value = T::kSupportsFastWqeSend;
};

template <typename T, typename = void>
struct HasSimtStage2b {
    static constexpr bool value = false;
};

template <typename T>
struct HasSimtStage2b<T, std::void_t<decltype(T::kSupportsSimtStage2b)>> {
    static constexpr bool value = T::kSupportsSimtStage2b;
};

template <typename T, typename = void>
struct HasSimtEmit {
    static constexpr bool value = false;
};

template <typename T>
struct HasSimtEmit<T, std::void_t<decltype(T::kSupportsSimtEmit)>> {
    static constexpr bool value = T::kSupportsSimtEmit;
};

template <typename T, bool = HasFastWqeSend<T>::value>
struct FastSendStateOf {
    struct Type {};
};

template <typename T>
struct FastSendStateOf<T, true> {
    using Type = typename T::FastWqeSendState;
};

template <typename IO, bool kEnableTrace = false>
class Engine {
public:
    __aicore__ Engine(
        const RunConfig& run, uint32_t local_id, uint32_t pool_size, IO& io,
        __gm__ uint64_t* external_trace_buf = nullptr, uint32_t external_trace_cap = 0u
    )
        : run_(run),
          local_id_(local_id),
          pool_size_(pool_size),
          io_(io),
          compact_rid_(is_compact_return_id(run)),
          external_trace_buf_(external_trace_buf),
          external_trace_cap_(external_trace_cap) {}

    __aicore__ void run() {
        if (pool_size_ == 0u || local_id_ >= pool_size_) return;

        const uint32_t in_ws_trace_cap =
            (external_trace_buf_ == nullptr && is_trace_enabled(run_))
                ? (io_.trace_lane_capacity_override() > 0u ? io_.trace_lane_capacity_override()
                                                           : kDefaultTraceLaneCapacity)
                : 0u;

        layout_ = compute_private_layout(
            run_.shape, compact_rid_,
            io_.src_slot_cap_override(),
            io_.recv_slot_cap_override(),
            io_.send_staging_rows_override(),
            io_.payload_batch_rows(),
            in_ws_trace_cap,
            pool_size_);
        if (!layout_.ok ||
            run_.regions.d_send_staging.bytes < layout_.send_staging_total_bytes ||
            run_.regions.d_recv_inbox.bytes < layout_.recv_inbox_total_bytes) {
            fail(ErrorCode::kInsufficientCapacity, ObjectKind::kNone, 0u,
                 static_cast<uint32_t>(layout_.send_staging_total_bytes),
                 static_cast<uint32_t>(run_.regions.d_send_staging.bytes));
            handle_abort_and_exit();
            return;
        }

        if constexpr (kEnableTrace) {
            __gm__ uint64_t* tbuf = external_trace_buf_;
            uint32_t tcap = external_trace_cap_;
            if (tbuf == nullptr && layout_.trace_lane_capacity > 0u) {
                tbuf = region_ptr<uint64_t>(
                    run_.workspace_base, run_.regions.d_send_staging, layout_.trace_buf_off);
                tcap = layout_.trace_lane_capacity;
            }
            trace_.open(tbuf, local_id_, tcap, run_.epoch, run_.shape.rank, pool_size_);
        }

        const uint32_t total_shared_blocks =
            (run_.shape.num_shared_experts > 0u && run_.shape.num_tokens > 0u)
                ? ceil_div_u32(run_.shape.num_tokens, kBlockM)
                : 0u;
        total_shared_blocks_ = total_shared_blocks;
        const uint32_t early_shared_cap = compute_early_shared_cap(total_shared_blocks);

        // Fast-start (MM-012): Emit zero-copy shared blocks immediately at kernel entry
        // before peer-table loading and route scanning so 32 AICs wake up at t ~ 2 us.
        if (early_shared_cap > 0u) {
            if (!stage1b_emit_early_shared(early_shared_cap)) {
                handle_abort_and_exit();
                return;
            }
        }
        if constexpr (requires(IO& io) { io.init_peer_table(); }) {
            io_.init_peer_table();
        }

        bool use_fused = false;
        if constexpr (HasFusedStage12a<IO>::value) {
            use_fused = io_.can_use_fused_stage12a(layout_);
        }

        typename FastSendStateOf<IO>::Type fast_send;
        bool fast_send_ready = false;
        if constexpr (requires(IO& io) { io.enable_arrival_blocks(); }) {
            arrivals_ = io_.enable_arrival_blocks();
        }

        if (batch_metadata(run_) && (!use_fused || !arrivals_ || layout_.src_slot_cap != layout_.recv_slot_cap ||
            layout_.recv_slot_cap < layout_.recv_payload_rows_per_src || layout_.payload_batch_rows != kDefaultPayloadBatchRows)) {
            fail(ErrorCode::kInvalidParamOrRoute, ObjectKind::kNone, local_id_, 1u, 0u);
            handle_abort_and_exit();
            return;
        }

        // Stage 0: Reset per-epoch private state in d_send_staging.
        // On fused SIMT path, Stage 1+2a does not touch kCtrl* or src_expert_count, so
        // pool_barrier(1u) is completely eliminated!
        {
            const uint64_t t0 = trace_.now();
            stage0_reset_private(use_fused, total_shared_blocks, early_shared_cap);
            if constexpr (kEnableTrace) {
                trace_.end(TraceEvent::kStage0Reset, t0, 0u, run_.shape.num_experts, 0u, kTraceSideLifecycle);
            }
        }
        if (!use_fused) {
            if (!pool_barrier(1u)) {
                handle_abort_and_exit();
                return;
            }
        }

        if (use_fused) {
            // Fused SIMT Stage 1 + Stage 2a (pure WRITE: MTE & URMA Peer-Mem Meta):
            // Zero GM atomics, zero pool_barrier(1u), zero pool_barrier(2u)!
            if constexpr (HasFusedStage12a<IO>::value) {
                const uint64_t t0 = trace_.now();
                ErrorCode err_code = ErrorCode::kInvalidParamOrRoute;
                ObjectKind err_kind = ObjectKind::kNone;
                uint32_t err_obj_id = 0u, err_expected = 0u, err_observed = 0u;
                if (!io_.stage1_and_stage2a_fused_ub(
                        layout_, run_.epoch,
                        err_code, err_kind, err_obj_id, err_expected, err_observed)) {
                    if (!io_.stopped()) {
                        fail(err_code, err_kind, err_obj_id, err_expected, err_observed);
                    }
                    handle_abort_and_exit();
                    return;
                } else if constexpr (kEnableTrace) {
                    // Routing and metadata stores interleave in one VF. Only its envelope is timed.
                    trace_.end(TraceEvent::kFusedRouteMetaCount, t0, run_.shape.num_tokens,
                               run_.shape.num_topk, io_.owned_remote_peers, kTraceSideMeta);
                }
            }
            // Publish this worker's Stage-1 completion tag; workers 1..pool_size-1 proceed
            // immediately without waiting at pool_barrier(2u).
            io_.store_barrier_tag(layout_, local_id_, pack_barrier_tag(run_.epoch, 2u));
            if (local_id_ == 0u) {
                route_pending_ = true;
                advance_route_ready();
                while (!arrivals_ && route_pending_) {
                    if (io_.stopped()) {
                        handle_abort_and_exit();
                        return;
                    }
                    advance_route_ready();
                }
            }
        } else {
            // Stage 1: Parallel 64-bit route scan, Expect/ReturnMap, source bucketing.
            stage1_scan_routes();
            if (!pool_barrier(2u)) {
                handle_abort_and_exit();
                return;
            }
            if (has_local_error_ || io_.stopped()) {
                handle_abort_and_exit();
                return;
            }
            if (local_id_ == 0u) {
                const uint64_t t0 = trace_.now();
                io_.publish_route_ready(run_.epoch);
                if constexpr (kEnableTrace) {
                    trace_.end(TraceEvent::kRouteReadyPublish, t0, run_.epoch, 0u, 0u, kTraceSideMeta);
                }
            }

            // Stage 2: Exchange counts and wire metadata.
            if (!stage2a_send_metadata_and_counts()) {
                handle_abort_and_exit();
                return;
            }
        }

        uint32_t total_routed_blocks = 0u;
        // Fixed-prefix kernels can overlap the first transfer with count exchange.
        // Dynamic kernels go directly to cooperative send / arrival probing.
        if constexpr (HasFastWqeSend<IO>::value) {
            fast_send_ready = io_.init_fast_wqe_send(layout_, fast_send);
            if (batch_metadata(run_) && !fast_send_ready) {
                fail(ErrorCode::kTransportFailure, ObjectKind::kCommQueue, local_id_, 1u, 0u);
                handle_abort_and_exit();
                return;
            }
            if (!arrivals_ && fast_send_ready && !fast_send.done) {
                const uint64_t t = trace_.now();
                uint32_t q = 0u, nr = 0u, rows = 0u;
                bool bp = false;
                io_.step_fast_wqe_send_nonblocking(layout_, fast_send, trace_, q, nr, rows, bp);
                if (io_.transport_error()) {
                    fail(ErrorCode::kTransportFailure, ObjectKind::kCommQueue, local_id_, 0u, io_.transport_error());
                    handle_abort_and_exit();
                    return;
                }
                if constexpr (kEnableTrace) trace_.end(TraceEvent::kSendWave0, t, q, nr, rows, kTraceSideSend);
            }
        }
        if (arrivals_) {
            init_arrivals(total_shared_blocks, use_fused);
        } else {
            if (!stage2b_wait_counts_and_publish_plans() || !pool_barrier(3u)) {
                handle_abort_and_exit();
                return;
            }
            total_routed_blocks = build_local_routed_plan();
            if constexpr (HasSimtEmit<IO>::value) io_.cache_stage3_tables_ub(layout_);
        }

        // Stage 3: Non-blocking cooperative Send / Recv-Emit / Remaining-Shared loop.
        if (!stage3_cooperative_loop(total_shared_blocks, total_routed_blocks, fast_send, fast_send_ready)) {
            handle_abort_and_exit();
            return;
        }

        // Stage 4: Drain all outgoing send queues, finalize nblocks & publish DEnd.
        if (!stage4_drain_and_finish(total_shared_blocks, total_routed_blocks)) {
            handle_abort_and_exit();
            return;
        }

        trace_.close();
    }

private:
    struct PendingBlock {
        bool active = false;
        bool is_shared = false;
        bool plan_published = false;
        uint32_t b = 0u;
        uint32_t s = 0u;
        uint32_t g = 0u;
        uint32_t expert = kNone;
        uint32_t first = 0u;
        uint32_t valid = 0u;
        uint32_t remote_rows = 0u;
        uint32_t ready_row = 0u;
        uint32_t segments = 0u;

        // Per-row decoded metadata for routed block payload phase (scalar fallback only;
        // left uninitialized to avoid 1.5 KiB GM-stack zeroing before SendPayloadBatch).
        uint32_t row_src[kBlockM];
        uint32_t row_token[kBlockM];
        uint32_t row_payload_seq[kBlockM];

        PendingTraceState<kEnableTrace> ts{};
    };

    struct SendCursor {
        bool done = false;
        uint32_t peer_step = 0u;  // 0 .. R-2 (skipping self)
        uint32_t peer_rank = 0u;
        bool peer_initialized = false;
        uint32_t e_local = 0u;
        uint32_t row_in_expert = 0u;
        uint32_t src_row_seq = 0u;
        uint32_t batch_id = 0u;
        uint32_t rows_in_batch = 0u;
        uint32_t cur_expert_count = 0u;

        SendTraceState<kEnableTrace> ts{};
    };

    __aicore__ uint32_t compute_early_shared_cap(uint32_t total_shared_blocks) const {
        if (total_shared_blocks == 0u) return 0u;
        const uint32_t B = run_.shape.num_block_slots;
        if (B >= total_shared_blocks) {
            return total_shared_blocks;
        }
        const uint32_t half = B / 2u;
        return half > 0u ? half : 1u;
    }

    __aicore__ void fail(
        ErrorCode code, ObjectKind obj_kind, uint32_t obj_id, uint32_t expected, uint32_t observed
    ) {
        has_local_error_ = true;
        ErrorRecord rec{};
        rec.epoch = run_.epoch;
        rec.code = static_cast<uint32_t>(code);
        rec.object_kind = static_cast<uint32_t>(obj_kind);
        rec.object_id = obj_id;
        rec.expected = expected;
        rec.observed = observed;
        rec.origin_rank = run_.shape.rank;
        rec.origin_pool = static_cast<uint32_t>(PoolId::kD);
        io_.record_worker_error(layout_, local_id_, rec);
        if (io_.atomic_add_ctrl(layout_, kCtrlErrorClaimed, 1u) == 0u) {
            io_.publish_error_and_abort(rec);
        }
    }

    bool route_pending_ = false;
    uint32_t next_tag_ = 0u;

    __aicore__ void advance_route_ready() {
        if constexpr (requires(IO& io) { io.all_barrier_tags_reached(layout_, 2u); }) {
            if (!io_.all_barrier_tags_reached(layout_, 2u)) return;
        } else {
            while (next_tag_ < pool_size_) {
                const uint64_t tag = io_.load_barrier_tag(layout_, next_tag_);
                if (barrier_tag_epoch(tag) != run_.epoch || barrier_tag_phase(tag) < 2u) return;
                ++next_tag_;
            }
        }
        route_pending_ = false;
        const uint64_t t0 = trace_.now();
        io_.publish_route_ready(run_.epoch);
        if constexpr (kEnableTrace) {
            trace_.end(TraceEvent::kRouteReadyPublish, t0, run_.epoch, 0u, 0u, kTraceSideMeta);
        }
    }

    __aicore__ bool pool_barrier(uint32_t phase) {
        io_.barrier_ddr();
        io_.store_barrier_tag(layout_, local_id_, pack_barrier_tag(run_.epoch, phase));
        uint64_t wait_begin = 0ull;
        uint32_t wait_iters = 1u;
        uint32_t next_w = 0u;
        for (;;) {
            bool all_done = false;
            if constexpr (requires(IO& io) { io.all_barrier_tags_reached(layout_, phase); }) {
                all_done = io_.all_barrier_tags_reached(layout_, phase);
            } else {
                while (next_w < pool_size_) {
                    const uint64_t tag = io_.load_barrier_tag(layout_, next_w);
                    if (barrier_tag_epoch(tag) != run_.epoch || barrier_tag_phase(tag) < phase) break;
                    ++next_w;
                }
                all_done = (next_w == pool_size_);
            }
            if (all_done) {
                io_.barrier_ddr();
                if constexpr (kEnableTrace) {
                    if (wait_begin != 0ull) {
                        trace_.end(TraceEvent::kPoolBarrierWait, wait_begin, phase, pool_size_,
                                   wait_iters - 1u, kTraceSideLifecycle);
                    }
                }
                return !io_.local_abort_active();
            }
            if constexpr (kEnableTrace) {
                if (wait_begin == 0ull) wait_begin = trace_.now();
            }
            if ((wait_iters & 15u) == 0u && io_.stopped()) {
                if constexpr (kEnableTrace) {
                    if (wait_begin != 0ull) {
                        trace_.end(TraceEvent::kPoolBarrierWait, wait_begin, phase, pool_size_,
                                   wait_iters, kTraceSideLifecycle);
                    }
                }
                return false;
            }
            if constexpr (requires(IO& io) { io.help_copy(layout_); }) {
                const uint32_t max_owners = run_.shape.local_experts() < kMaxParallelOwners
                    ? run_.shape.local_experts() : kMaxParallelOwners;
                if (phase == 5u && (local_id_ >= max_owners || wait_iters >= 2u)) {
                    if (io_.help_copy(layout_)) {
                        ++wait_iters;
                        continue;
                    }
                }
            }
            if (phase != 5u) {
                io_.poll_send_queues();
                if (io_.transport_error() != 0u) {
                    fail(ErrorCode::kTransportFailure, ObjectKind::kCommQueue, local_id_, 0u, io_.transport_error());
                    return false;
                }
            }
            ++wait_iters;
            io_.backoff();
        }
    }

    __aicore__ void handle_abort_and_exit() {
        if constexpr (HasFastWqeSend<IO>::value) io_.close_payload();
        // MM-006 Scheme A: Before DEnd, D broadcasts PeerAbort[r]=epoch for local aborts.
        if (run_.shape.num_ranks > 1u && io_.local_abort_active()) {
            io_.broadcast_peer_abort(run_.epoch);
        }
        // Best-effort bounded drain of any in-flight D queues; never forge Ready/DEnd.
        io_.drain_on_abort();
        trace_.close();
    }

    // -------------------------------------------------------------------------
    // Stage 0: Reset per-epoch private state
    // -------------------------------------------------------------------------

    __aicore__ void stage0_reset_private(
        bool skip_src_counts, uint32_t total_shared_blocks, uint32_t early_shared_cap
    ) {
        io_.clear_worker_error(layout_, local_id_);

        if (!skip_src_counts) {
            const uint32_t E = run_.shape.num_experts;
            const uint32_t e_begin = (E * local_id_) / pool_size_;
            const uint32_t e_end = (E * (local_id_ + 1u)) / pool_size_;
            for (uint32_t e = e_begin; e < e_end; ++e) {
                io_.store_src_expert_count(layout_, e, 0u);
            }
        }

        if (local_id_ == 0u) {
            for (uint32_t c = 0u; c < kNumCtrlScalars; ++c) {
                io_.store_ctrl(layout_, static_cast<CtrlScalarId>(c), 0u);
            }
            io_.store_ctrl(layout_, kCtrlNextBlockB, early_shared_cap);
            io_.store_ctrl(layout_, kCtrlTotalSharedBlocks, total_shared_blocks);
            io_.store_ctrl(layout_, kCtrlSharedCursor, early_shared_cap);
        }
    }

    // -------------------------------------------------------------------------
    // Stage 1: 64-bit route scan, Expect/ReturnMap, source bucketing
    // -------------------------------------------------------------------------

    __aicore__ void stage1_scan_routes() {
        const uint32_t T = run_.shape.num_tokens;
        if (T == 0u) return;

        const uint64_t t0 = trace_.now();
        const uint32_t Tmax = run_.shape.num_max_tokens_per_rank;
        const uint32_t P = run_.shape.num_topk;
        const uint32_t E = run_.shape.num_experts;
        const uint64_t max_rids = static_cast<uint64_t>(P) * Tmax;

        const uint32_t t_begin = (T * local_id_) / pool_size_;
        const uint32_t t_end = (T * (local_id_ + 1u)) / pool_size_;
        uint32_t valid_routes = 0u;

        if constexpr (HasUbBatch<IO>::value) {
            if (E <= 4096u && P > 0u && P <= kMaxTopk) {
                ErrorCode err_code = ErrorCode::kInvalidParamOrRoute;
                ObjectKind err_kind = ObjectKind::kNone;
                uint32_t err_obj_id = 0u, err_expected = 0u, err_observed = 0u;
                if (!io_.stage1_scan_routes_ub(layout_, t_begin, t_end, compact_rid_, valid_routes,
                                               err_code, err_kind, err_obj_id, err_expected, err_observed)) {
                    fail(err_code, err_kind, err_obj_id, err_expected, err_observed);
                    return;
                }
                if constexpr (kEnableTrace) {
                    trace_.end(TraceEvent::kStage1RouteScan, t0, t_end - t_begin, valid_routes, 0u,
                               kTraceSideMeta);
                }
                return;
            }
        }

        for (uint32_t t = t_begin; t < t_end; ++t) {
            if (io_.stopped()) return;
            uint32_t mask = 0u;
            for (uint32_t p = 0u; p < P; ++p) {
                const uint64_t flat_tp = static_cast<uint64_t>(t) * P + p;
                const int64_t e = io_.load_topk_idx(flat_tp);
                if (e == -1) {
                    // MUST NOT read topk_weights[t, p] when e == -1.
                    io_.store_return_map(flat_tp, kNone);
                    continue;
                }
                if (e < 0 || static_cast<uint64_t>(e) >= static_cast<uint64_t>(E)) {
                    fail(ErrorCode::kInvalidParamOrRoute, ObjectKind::kNone,
                         static_cast<uint32_t>(flat_tp), E, static_cast<uint32_t>(e));
                    return;
                }

                mask |= (uint32_t{1} << p);  // Safe for p in [0, 31]

                uint32_t rid = 0u;
                if (compact_rid_) {
                    rid = io_.atomic_add_ctrl(layout_, kCtrlCompactRidCursor, 1u);
                } else {
                    rid = p * Tmax + t;
                }
                if (static_cast<uint64_t>(rid) >= max_rids) {
                    fail(ErrorCode::kInsufficientCapacity, ObjectKind::kReturnSlot,
                         static_cast<uint32_t>(flat_tp), static_cast<uint32_t>(max_rids), rid);
                    return;
                }
                io_.store_return_map(flat_tp, rid);

                const uint32_t alpha_bits = io_.load_topk_weight_bits(flat_tp);
                const uint32_t exp_u32 = static_cast<uint32_t>(e);
                const uint32_t slot = io_.atomic_add_src_expert_count(layout_, exp_u32, 1u);
                if (slot >= layout_.src_slot_cap) {
                    fail(ErrorCode::kInsufficientCapacity, ObjectKind::kNone,
                         exp_u32, layout_.src_slot_cap, slot + 1u);
                    return;
                }
                const SrcRouteEntry entry{static_cast<uint32_t>(flat_tp), rid, alpha_bits, t};
                io_.store_src_route(layout_, exp_u32, slot, entry);
                ++valid_routes;
            }
            io_.store_expect(t, mask);
        }

        if constexpr (kEnableTrace) {
            if (t_end > t_begin) {
                trace_.end(TraceEvent::kStage1RouteScan, t0, t_begin, t_end - t_begin,
                           valid_routes, kTraceSideMeta);
            }
        }
    }

    // -------------------------------------------------------------------------
    // Stage 1b: Early zero-copy shared block emission (MM-012)
    // -------------------------------------------------------------------------

    __aicore__ bool emit_shared_block_blocking_free(uint32_t shared_idx, uint32_t b) {
        const uint32_t B = run_.shape.num_block_slots;
        const uint32_t s = block_slot(b, B);
        const uint32_t g = block_gen(b, B);
        const uint32_t first = shared_idx * kBlockM;
        const uint32_t rem = run_.shape.num_tokens - first;
        const uint32_t valid = rem < kBlockM ? rem : kBlockM;

        uint64_t wait_begin = 0ull;
        uint32_t wait_iters = 0u;
        while (!io_.acquire_block_free(s, g - 1u)) {
            if (io_.stopped()) return false;
            if constexpr (kEnableTrace) {
                if (wait_begin == 0ull) wait_begin = trace_.now();
                ++wait_iters;
            }
            io_.backoff();
        }
        if constexpr (kEnableTrace) {
            if (wait_begin != 0ull) {
                trace_.end(TraceEvent::kRecvFreeWait, wait_begin, b, s, wait_iters, kTraceSideRecv);
            }
        }
        emit_shared_block_payload(b, s, g, first, valid);
        return true;
    }

    __aicore__ void emit_shared_block_payload(
        uint32_t b, uint32_t s, uint32_t g, uint32_t first, uint32_t valid
    ) {
        const uint64_t t0 = trace_.now();
        if constexpr (HasSimtEmit<IO>::value) {
            io_.emit_shared_block_plan_ub(s, b, first, valid, run_.epoch);
        } else {
            BlockDesc desc{};
            desc.epoch = run_.epoch;
            desc.b = b;
            desc.kind = static_cast<uint32_t>(BlockKind::kShared);
            desc.expert = kNone;
            desc.first = first;
            desc.valid = valid;

            RowDesc rows[kBlockM];
            for (uint32_t m = 0u; m < valid; ++m) {
                rows[m].src_rank = run_.shape.rank;
                rows[m].token = first + m;
                rows[m].topk_pos = kNone;
                rows[m].return_id = kNone;
                rows[m].alpha = 1.0f;
            }
            io_.write_block_and_rows(s, desc, rows, valid);
        }
        io_.publish_plan_ready(s, g);
        // MM-012: Shared blocks skip X1/SF1 copy completely and publish XReady directly.
        io_.publish_x_ready(s, g);
        if constexpr (kEnableTrace) {
            trace_.end(TraceEvent::kSharedBlockEmit, t0, b, s, valid, kTraceSideShared);
        }
    }

    __aicore__ bool stage1b_emit_early_shared(uint32_t early_shared_cap) {
        for (uint32_t s_idx = local_id_; s_idx < early_shared_cap; s_idx += pool_size_) {
            if (!emit_shared_block_blocking_free(s_idx, s_idx)) return false;
        }
        return true;
    }

    // -------------------------------------------------------------------------
    // Stage 2: Cross-rank metadata & count exchange, ExpertBlockCount, stats
    // -------------------------------------------------------------------------

    __aicore__ bool stage2a_send_metadata_and_counts() {
        if constexpr (HasBatchedStage2<IO>::value) {
            const uint64_t t0 = trace_.now();
            uint32_t owned_peers = 0u;
            uint32_t remote_routes = 0u;
            uint64_t t_meta_end = 0ull, t_cnt_end = 0ull;
            ErrorCode err_code = ErrorCode::kTransportFailure;
            ObjectKind err_kind = ObjectKind::kCommQueue;
            uint32_t err_obj_id = 0u, err_expected = 0u, err_observed = 0u;
            if (!io_.template stage2_send_owned_peers_ub<kEnableTrace>(
                    layout_, run_.epoch, owned_peers, remote_routes, t_meta_end, t_cnt_end,
                    err_code, err_kind, err_obj_id, err_expected, err_observed)) {
                if (!io_.stopped()) {
                    fail(err_code, err_kind, err_obj_id, err_expected, err_observed);
                }
                return false;
            }
            if constexpr (kEnableTrace) {
                if (owned_peers > 0u) {
                    trace_.record(TraceEvent::kSendMetaIssue, t0, t_meta_end, owned_peers,
                                  run_.shape.local_experts(), remote_routes, kTraceSideSend);
                    trace_.record(TraceEvent::kSendCountIssue, t_meta_end, t_cnt_end, owned_peers,
                                  run_.shape.local_experts(), remote_routes, kTraceSideSend);
                }
            }
            return true;
        }

        const uint32_t R = run_.shape.num_ranks;
        const uint32_t r = run_.shape.rank;
        const uint32_t L = run_.shape.local_experts();

        // 2a-1: Self-rank (dst == r) local metadata & counts split across all workers.
        for (uint32_t e_local = local_id_; e_local < L; e_local += pool_size_) {
            if (io_.stopped()) return false;
            const uint32_t e_global = r * L + e_local;
            const uint32_t cnt = io_.load_src_expert_count(layout_, e_global);
            if (cnt > layout_.recv_slot_cap) {
                fail(ErrorCode::kInsufficientCapacity, ObjectKind::kNone,
                     e_local, layout_.recv_slot_cap, cnt);
                return false;
            }
            if constexpr (HasUbBatch<IO>::value) {
                if (cnt > 0u) {
                    io_.copy_local_src_routes_to_inbox(layout_, e_local, e_global, r, cnt, run_.epoch);
                }
            } else {
                for (uint32_t k = 0u; k < cnt; ++k) {
                    const SrcRouteEntry entry = io_.load_src_route(layout_, e_global, k);
                    io_.store_local_inbox_meta(layout_, e_local, r, k, entry, run_.epoch);
                }
            }
            io_.barrier_ddr();
            io_.store_local_inbox_count(layout_, r, e_local, pack_epoch_count(run_.epoch, cnt));
        }

        // 2a-2: Remote ranks (dst != r) driven strictly by channel owner_worker_id (MM-009).
        if (R > 1u) {
            for (uint32_t step = 0u; step + 1u < R; ++step) {
                if (io_.stopped()) return false;
                const uint32_t peer = (r + 1u + step) % R;
                if (!io_.owns_dispatch_peer(peer)) continue;

                for (uint32_t e_local = 0u; e_local < L; ++e_local) {
                    if (io_.stopped()) return false;
                    const uint32_t e_global = peer * L + e_local;
                    const uint32_t cnt = io_.load_src_expert_count(layout_, e_global);
                    if (cnt > layout_.recv_slot_cap) {
                        fail(ErrorCode::kInsufficientCapacity, ObjectKind::kNone,
                             e_global, layout_.recv_slot_cap, cnt);
                        return false;
                    }
                    if (cnt > 0u) {
                        const uint64_t t_meta = trace_.now();
                        if (!io_.send_peer_meta(layout_, peer, e_local, e_global, cnt, run_.epoch)) {
                            if (!io_.stopped()) {
                                fail(ErrorCode::kTransportFailure, ObjectKind::kCommQueue,
                                     peer, 0u, io_.transport_error());
                            }
                            return false;
                        }
                        if constexpr (kEnableTrace) {
                            trace_.end(TraceEvent::kSendMetaIssue, t_meta, peer, e_local, cnt, kTraceSideSend);
                        }
                    }
                    {
                        const uint64_t t_cnt = trace_.now();
                        if (!io_.send_peer_count(layout_, peer, e_local, pack_epoch_count(run_.epoch, cnt))) {
                            if (!io_.stopped()) {
                                fail(ErrorCode::kTransportFailure, ObjectKind::kCommQueue,
                                     peer, 0u, io_.transport_error());
                            }
                            return false;
                        }
                        if constexpr (kEnableTrace) {
                            trace_.end(TraceEvent::kSendCountIssue, t_cnt, peer, e_local, cnt, kTraceSideSend);
                        }
                    }
                }
                {
                    const uint64_t t_fl = trace_.now();
                    io_.flush_peer_send(peer);
                    if constexpr (kEnableTrace) {
                        trace_.end(TraceEvent::kSendPeerFlush, t_fl, peer, 0u, L, kTraceSideSend);
                    }
                }
            }
        }
        return true;
    }

    __aicore__ bool stage2b_wait_counts_and_publish_plans() {
        if constexpr (HasSimtStage2b<IO>::value) {
            if (io_.can_use_simt_stage2b()) {
                const uint64_t t0 = trace_.now();
                ErrorCode err_code = ErrorCode::kInsufficientCapacity;
                ObjectKind err_kind = ObjectKind::kNone;
                uint32_t err_obj_id = 0u, err_expected = 0u, err_observed = 0u;
                if (!io_.stage2b_wait_counts_simt(
                        layout_, run_.epoch, err_code, err_kind, err_obj_id, err_expected, err_observed)) {
                    if (!io_.stopped()) {
                        fail(err_code, err_kind, err_obj_id, err_expected, err_observed);
                    }
                    return false;
                }
                if constexpr (kEnableTrace) {
                    if (local_id_ < run_.shape.local_experts()) {
                        trace_.end(TraceEvent::kRecvExpertPlanPub, t0, local_id_,
                                   run_.shape.local_experts(), run_.shape.num_ranks, kTraceSideRecv);
                    }
                }
                return true;
            }
        }

        const uint32_t R = run_.shape.num_ranks;
        const uint32_t L = run_.shape.local_experts();

        // 2b: Wait for all R source counts for each local expert owned by this worker,
        // publish ExpertBlockCount[e_local] (MM-016), and write optional stats (MM-010).
        for (uint32_t e_local = local_id_; e_local < L; e_local += pool_size_) {
            uint32_t prefix = 0u;
            io_.store_expert_src_prefix(layout_, e_local, 0u, 0u);
            for (uint32_t src = 0u; src < R; ++src) {
                uint64_t packed = io_.load_local_inbox_count(layout_, src, e_local);
                if (epoch_count_epoch(packed) != run_.epoch) {
                    uint64_t wait_begin = trace_.now();
                    uint32_t wait_iters = 0u;
                    for (;;) {
                        if ((wait_iters & 7u) == 0u && io_.stopped()) return false;
                        io_.poll_send_queues();
                        if (io_.transport_error() != 0u) {
                            fail(ErrorCode::kTransportFailure, ObjectKind::kCommQueue,
                                 local_id_, 0u, io_.transport_error());
                            return false;
                        }
                        packed = io_.load_local_inbox_count(layout_, src, e_local);
                        if (epoch_count_epoch(packed) == run_.epoch) {
                            if constexpr (kEnableTrace) {
                                trace_.end(TraceEvent::kRecvCountWait, wait_begin, src, e_local,
                                           wait_iters, kTraceSideRecv);
                            }
                            break;
                        }
                        ++wait_iters;
                        io_.backoff();
                    }
                }

                const uint32_t cnt = epoch_count_value(packed);
                if (cnt > layout_.recv_slot_cap) {
                    fail(ErrorCode::kInsufficientCapacity, ObjectKind::kNone,
                         e_local, layout_.recv_slot_cap, cnt);
                    return false;
                }
                prefix += cnt;
                io_.store_expert_src_prefix(layout_, e_local, src + 1u, prefix);

                if (run_.expert_recv_stats != 0u) {
                    io_.store_expert_recv_stat(src, e_local, cnt);
                }
            }
            // One acquire barrier per local expert after all R source counts have arrived.
            io_.barrier_ddr();

            const uint64_t t_pub = trace_.now();
            const uint32_t total_rows = prefix;
            const uint32_t num_blocks = ceil_div_u32(total_rows, kBlockM);
            const ExpertPlanEntry plan{total_rows, num_blocks, 0u, 0u};
            io_.store_expert_plan(layout_, e_local, plan);

            // MM-016: Immediately publish ExpertBlockCount[e_local] (including 0 for empty experts).
            io_.publish_expert_block_count(e_local, num_blocks, run_.epoch);

            // MM-010: Optional cumulative routed recv stats (added exactly once per epoch).
            if (run_.cumulative_local_expert_recv_stats != 0u) {
                io_.add_cumulative_recv_stat(e_local, static_cast<int32_t>(total_rows));
            }
            if constexpr (kEnableTrace) {
                trace_.end(TraceEvent::kRecvExpertPlanPub, t_pub, e_local, num_blocks, total_rows, kTraceSideRecv);
            }
        }
        return true;
    }

    __aicore__ uint32_t build_local_routed_plan() {
        const uint32_t L = run_.shape.local_experts();
        uint32_t running_blocks = 0u;
        cached_local_experts_ = (L <= kMaxCachedLocalExperts) ? L : 0u;
        for (uint32_t e_local = 0u; e_local < L; ++e_local) {
            const ExpertPlanEntry p = io_.load_expert_plan(layout_, e_local);
            if (e_local < cached_local_experts_) {
                cached_plan_base_[e_local] = running_blocks;
                cached_plan_blocks_[e_local] = p.num_blocks;
                cached_plan_rows_[e_local] = p.total_rows;
            }
            running_blocks += p.num_blocks;
        }
        return running_blocks;
    }

    // -------------------------------------------------------------------------
    // Stage 3: Non-blocking cooperative Send / Recv-Emit / Remaining-Shared
    // -------------------------------------------------------------------------

    __aicore__ bool step_send_nonblocking(SendCursor& sc) {
        if (sc.done) return false;
        const uint32_t R = run_.shape.num_ranks;
        if (R <= 1u) {
            sc.done = true;
            return false;
        }
        const uint32_t r = run_.shape.rank;
        const uint32_t L = run_.shape.local_experts();

        while (sc.peer_step + 1u < R) {
            if (!sc.peer_initialized) {
                sc.peer_rank = (r + 1u + sc.peer_step) % R;
                if (!io_.owns_dispatch_peer(sc.peer_rank) || !io_.peer_uses_push_payload(sc.peer_rank)) {
                    ++sc.peer_step;
                    continue;
                }
                sc.peer_initialized = true;
                sc.e_local = 0u;
                sc.row_in_expert = 0u;
                sc.src_row_seq = 0u;
                sc.batch_id = 0u;
                sc.rows_in_batch = 0u;
                const uint32_t send_shift = expert_send_shift(run_.shape.rank, L);
                sc.cur_expert_count =
                    (L > 0u) ? io_.load_src_expert_count(layout_, sc.peer_rank * L + send_pos_to_expert(0u, send_shift, L)) : 0u;
                if constexpr (kEnableTrace) {
                    sc.ts.batch_begin = 0ull;
                    sc.ts.backpressure_begin = 0ull;
                    sc.ts.backpressure_retries = 0u;
                }
            }

            const uint32_t send_shift = expert_send_shift(run_.shape.rank, L);
            // Advance past empty experts for this peer
            while (sc.e_local < L && sc.row_in_expert >= sc.cur_expert_count) {
                ++sc.e_local;
                sc.row_in_expert = 0u;
                if (sc.e_local < L) {
                    const uint32_t el = send_pos_to_expert(sc.e_local, send_shift, L);
                    sc.cur_expert_count = io_.load_src_expert_count(layout_, sc.peer_rank * L + el);
                }
            }

            if (sc.e_local >= L) {
                // Flush trailing partial batch chunk_ready if any rows were sent in current batch.
                if (sc.rows_in_batch > 0u) {
                    if (!io_.send_peer_chunk_ready(layout_, sc.peer_rank, sc.batch_id, run_.epoch)) {
                        if (io_.transport_error() != 0u) {
                            fail(ErrorCode::kTransportFailure, ObjectKind::kCommQueue,
                                 sc.peer_rank, 0u, io_.transport_error());
                        }
                        return false;
                    }
                    io_.flush_peer_send(sc.peer_rank);
                    if constexpr (kEnableTrace) {
                        const uint64_t issued = trace_.now();
                        trace_.record(TraceEvent::kSendReadyIssue, issued, issued, sc.peer_rank,
                                      sc.batch_id, kNone, kTraceSideSend);
                        trace_.record(TraceEvent::kSendPayloadBatch, sc.ts.batch_begin, issued, sc.peer_rank,
                                   sc.batch_id, sc.rows_in_batch, kTraceSideSend);
                        sc.ts.batch_begin = 0ull;
                    }
                    ++sc.batch_id;
                    sc.rows_in_batch = 0u;
                }
                ++sc.peer_step;
                sc.peer_initialized = false;
                return true;
            }

            // Push up to one payload batch (never waiting on local Free[s]!).
            bool made_progress = false;
            const uint32_t b_rows = effective_batch_rows(run_);
            while (sc.e_local < L && sc.rows_in_batch < b_rows) {
                while (sc.e_local < L && sc.row_in_expert >= sc.cur_expert_count) {
                    ++sc.e_local;
                    sc.row_in_expert = 0u;
                    if (sc.e_local < L) {
                        const uint32_t el = send_pos_to_expert(sc.e_local, send_shift, L);
                        sc.cur_expert_count =
                            io_.load_src_expert_count(layout_, sc.peer_rank * L + el);
                    }
                }
                if (sc.e_local >= L) break;

                if constexpr (kEnableTrace) {
                    if (sc.rows_in_batch == 0u && sc.ts.batch_begin == 0ull) {
                        sc.ts.batch_begin = trace_.now();
                    }
                }

                const uint32_t e_global = sc.peer_rank * L + send_pos_to_expert(sc.e_local, send_shift, L);
                const SrcRouteEntry entry = io_.load_src_route(layout_, e_global, sc.row_in_expert);
                const uint32_t token = entry.token_topk_idx / run_.shape.num_topk;
                if (!io_.try_send_peer_payload_row(layout_, sc.peer_rank, token, sc.src_row_seq)) {
                    if (io_.transport_error() != 0u) {
                        fail(ErrorCode::kTransportFailure, ObjectKind::kCommQueue,
                             sc.peer_rank, 0u, io_.transport_error());
                    } else if constexpr (kEnableTrace) {
                        if (sc.ts.backpressure_begin == 0ull) sc.ts.backpressure_begin = trace_.now();
                        ++sc.ts.backpressure_retries;
                    }
                    return made_progress;
                }
                if constexpr (kEnableTrace) {
                    if (sc.ts.backpressure_begin != 0ull) {
                        trace_.end(TraceEvent::kSendSqBackpressure, sc.ts.backpressure_begin, sc.peer_rank,
                                   sc.batch_id, sc.ts.backpressure_retries, kTraceSideSend);
                        sc.ts.backpressure_begin = 0ull;
                        sc.ts.backpressure_retries = 0u;
                    }
                }
                ++sc.row_in_expert;
                ++sc.src_row_seq;
                ++sc.rows_in_batch;
                made_progress = true;
            }

            if (sc.rows_in_batch == b_rows || sc.e_local >= L) {
                if (sc.rows_in_batch > 0u) {
                    if (!io_.send_peer_chunk_ready(layout_, sc.peer_rank, sc.batch_id, run_.epoch)) {
                        if (io_.transport_error() != 0u) {
                            fail(ErrorCode::kTransportFailure, ObjectKind::kCommQueue,
                                 sc.peer_rank, 0u, io_.transport_error());
                        }
                        return made_progress;
                    }
                    io_.flush_peer_send(sc.peer_rank);
                    if constexpr (kEnableTrace) {
                        const uint64_t issued = trace_.now();
                        trace_.record(TraceEvent::kSendReadyIssue, issued, issued, sc.peer_rank,
                                      sc.batch_id, kNone, kTraceSideSend);
                        trace_.record(TraceEvent::kSendPayloadBatch, sc.ts.batch_begin, issued, sc.peer_rank,
                                   sc.batch_id, sc.rows_in_batch, kTraceSideSend);
                        sc.ts.batch_begin = 0ull;
                    }
                    ++sc.batch_id;
                    sc.rows_in_batch = 0u;
                }
                if (sc.e_local >= L) {
                    ++sc.peer_step;
                    sc.peer_initialized = false;
                }
                return true;
            }
            return made_progress;
        }

        sc.done = true;
        return false;
    }

    __aicore__ bool locate_routed_task(
        uint32_t routed_idx, uint32_t& out_e_local, uint32_t& out_first, uint32_t& out_valid
    ) {
        const uint32_t L = run_.shape.local_experts();
        if (cached_local_experts_ == L) {
            for (uint32_t e_local = 0u; e_local < L; ++e_local) {
                const uint32_t base = cached_plan_base_[e_local];
                const uint32_t nblk = cached_plan_blocks_[e_local];
                if (routed_idx >= base && routed_idx < base + nblk) {
                    const uint32_t local_blk = routed_idx - base;
                    out_e_local = e_local;
                    out_first = local_blk * kBlockM;
                    const uint32_t rem = cached_plan_rows_[e_local] - out_first;
                    out_valid = rem < kBlockM ? rem : kBlockM;
                    return true;
                }
            }
            return false;
        }
        uint32_t running = 0u;
        for (uint32_t e_local = 0u; e_local < L; ++e_local) {
            const ExpertPlanEntry p = io_.load_expert_plan(layout_, e_local);
            if (routed_idx >= running && routed_idx < running + p.num_blocks) {
                const uint32_t local_blk = routed_idx - running;
                out_e_local = e_local;
                out_first = local_blk * kBlockM;
                const uint32_t rem = p.total_rows - out_first;
                out_valid = rem < kBlockM ? rem : kBlockM;
                return true;
            }
            running += p.num_blocks;
        }
        return false;
    }

    __aicore__ uint32_t src_expert_payload_base(uint32_t src_rank, uint32_t e_local) {
        const uint32_t L = run_.shape.local_experts();
        const uint32_t shift = expert_send_shift(src_rank, L);
        const uint32_t target_pos = expert_to_send_pos(e_local, shift, L);
        uint32_t base = 0u;
        for (uint32_t pos = 0u; pos < target_pos; ++pos) {
            const uint32_t prev = send_pos_to_expert(pos, shift, L);
            const uint64_t packed = io_.load_local_inbox_count(layout_, src_rank, prev);
            base += epoch_count_value(packed);
        }
        return base;
    }

    // One owner per expert. With tight/recycled slots, serialize into kWeightPoolSlots
    // chains and admit the next expert only after its predecessor's last block.
    // With generous B (MM-007 Scheme 7A), let all L <= kMaxParallelOwners experts run in parallel.
    __aicore__ void init_arrivals(uint32_t shared, bool fused) {
        const uint32_t L = run_.shape.local_experts();
        chain_ = (run_.shape.num_block_slots < shared + 2u * L) ||
                 (pool_size_ < kWeightPoolSlots) ||
                 (L > kMaxParallelOwners) ||
                 (L > pool_size_ * kWeightPoolSlots);
        const uint32_t limit = chain_ && L > kWeightPoolSlots ? kWeightPoolSlots : L;
        for (uint32_t e = local_id_; e < limit; e += pool_size_) active_experts_ |= 1u << e;
        const uint32_t cap = L < kMaxCachedLocalExperts ? L : kMaxCachedLocalExperts;
        for (uint32_t e = 0u; e < cap; ++e) {
            cached_plan_rows_[e] = kNone;
            cached_expert_base_b_[e] = kNone;
        }
        ctrl_ready_ = !fused || local_id_ == 0u;
        shared_done_ = shared == compute_early_shared_cap(shared);
    }

    __aicore__ bool try_resolve_expert_base_b(uint32_t e, uint32_t& out_base) {
        if (e < kMaxCachedLocalExperts && cached_expert_base_b_[e] != kNone) {
            out_base = cached_expert_base_b_[e];
            return true;
        }
        uint32_t base = total_shared_blocks_;
        if constexpr (requires(const IO& io, uint32_t& cnt) { io.acquire_expert_block_count(0u, 0u, cnt); }) {
            for (uint32_t k = 0u; k < e; ++k) {
                uint32_t cnt = 0u;
                if (!io_.acquire_expert_block_count(k, run_.epoch, cnt)) return false;
                base += cnt;
            }
        }
        if (e < kMaxCachedLocalExperts) cached_expert_base_b_[e] = base;
        out_base = base;
        return true;
    }

    __aicore__ bool claim_arrival(PendingBlock& pb) {
        const uint32_t choices = active_experts_ & ~visited_;
        if (!choices) visited_ = 0u;
        const uint32_t e = __builtin_ctz(choices ? choices : active_experts_);
        const uint32_t bit = 1u << e;
        visited_ |= bit;
        // Enforce deterministic ascending-expert order without deadlock when one worker owns
        // multiple experts: wait for smaller owned experts to publish ExpertBlockCount (or
        // finish completely in tight-slot chain_ mode) before pulling rows for e.
        const uint32_t lower_mask = active_experts_ & (bit - 1u);
        if (lower_mask != 0u) {
            if (chain_) return false;
            for (uint32_t m = lower_mask; m; m &= m - 1u) {
                const uint32_t k = __builtin_ctz(m);
                if (cached_plan_rows_[k] == kNone) return false;
            }
        }
        const bool init = !(initialized_ & bit);
        initialized_ |= bit;
        const uint32_t first = init ? 0u : cached_plan_base_[e];
        const uint32_t total = init ? kNone : cached_plan_rows_[e];
        const uint64_t begin = trace_.now();
        const ArrivalResult hit = io_.template probe_arrivals<kEnableTrace>(layout_, e, first, total, init);
        if (hit.overflow) {
            fail(ErrorCode::kInsufficientCapacity, ObjectKind::kNone, e, layout_.recv_slot_cap, hit.overflow);
            return false;
        }
        const uint64_t observed = trace_.now();
        if constexpr (kEnableTrace) io_.trace_progress(layout_, trace_, e, observed);
        cached_plan_rows_[e] = hit.total;
        cached_plan_base_[e] = first + hit.valid;
        if (total == kNone && hit.total != kNone) {
            const uint32_t blocks = ceil_div_u32(hit.total, kBlockM);
            io_.publish_expert_block_count(e, blocks, run_.epoch);
            if (run_.cumulative_local_expert_recv_stats)
                io_.add_cumulative_recv_stat(e, static_cast<int32_t>(hit.total));
            if constexpr (kEnableTrace)
                trace_.end(TraceEvent::kRecvExpertPlanPub, begin, e, blocks, hit.total, kTraceSideRecv);
        }
        if (first + hit.valid == hit.total) {
            active_experts_ &= ~bit;
            const uint32_t next = e + kWeightPoolSlots;
            if (chain_ && next < run_.shape.local_experts()) active_experts_ |= 1u << next;
        }
        if constexpr (kEnableTrace) {
            auto& ts = arrival_wait_[e];
            if (!hit.valid && first != hit.total) {
                if (!ts.inbox_wait_iters++) ts.inbox_wait_begin = begin;
            }
        }
        if (!hit.valid) return false;
        pb.active = true;
        pb.is_shared = false;
        pb.plan_published = false;
        pb.b = kNone;
        if constexpr (requires(IO& io) { io.claim_arrival_block(layout_); })
            pb.b = io_.claim_arrival_block(layout_);
        if (pb.b == kNone) {
            uint32_t base_b = 0u;
            if (try_resolve_expert_base_b(e, base_b)) {
                pb.b = base_b + (first / kBlockM);
            }
        }
        if (pb.b != kNone) {
            pb.s = block_slot(pb.b, run_.shape.num_block_slots);
            pb.g = block_gen(pb.b, run_.shape.num_block_slots);
        } else {
            pb.s = 0u;
            pb.g = 0u;
        }
        pb.expert = e;
        pb.first = first;
        pb.valid = hit.valid;
        pb.segments = hit.segments;
        if constexpr (kEnableTrace) {
            auto& ts = arrival_wait_[e];
            pb.ts = {};
            pb.ts.block_begin = ts.inbox_wait_iters ? ts.inbox_wait_begin : begin;
            if (ts.inbox_wait_iters) {
                trace_.record(TraceEvent::kRecvArrivalWait, ts.inbox_wait_begin, observed, pb.b,
                              e, ts.inbox_wait_iters, kTraceSideRecv);
                ts.inbox_wait_iters = 0u;
            }
            trace_.record(TraceEvent::kRecvBlockSelect, begin, observed, pb.b, e, hit.segments, kTraceSideRecv);
            pb.remote_rows = hit.valid;
            for (uint32_t j = 0u; j < hit.segments; ++j) {
                const auto seg = io_.arrival_segment(j);
                const uint32_t end = j + 1u < hit.segments ? io_.arrival_segment(j + 1u).dst_row : hit.valid;
                const uint32_t n = end - seg.dst_row;
                if (seg.src == run_.shape.rank) {
                    pb.remote_rows -= n;
                    continue;
                }
                const uint32_t b_rows = effective_batch_rows(run_);
                const uint32_t last = (seg.payload_row + n - 1u) / b_rows;
                for (uint32_t batch = seg.payload_row / b_rows; batch <= last; ++batch)
                    trace_.record(TraceEvent::kRecvBlockBatch, observed, observed, pb.b, seg.src, batch, kTraceSideRecv);
            }
        }
        return true;
    }

    __aicore__ bool claim_next_emit_task(
        PendingBlock& pb, uint32_t total_shared_blocks, uint32_t total_routed_blocks,
        bool& prefer_shared, bool& no_more_emit_work
    ) {
        const uint32_t B = run_.shape.num_block_slots;
        // Fused workers can reach here before worker 0 resets the shared counters.
        // Observe only its existing tag. A miss yields to send/CQ instead of spinning.
        if (!ctrl_ready_) {
            if (barrier_tag_epoch(io_.load_barrier_tag(layout_, 0u)) != run_.epoch) return false;
            io_.barrier_ddr();
            ctrl_ready_ = true;
        }
        // Always claim remaining shared blocks (b = s_idx < total_shared_blocks) before
        // routed blocks (b >= total_shared_blocks) so tight-slot B=1 wraparound never deadlocks.
        if (!shared_done_) {
            if (io_.load_ctrl(layout_, kCtrlSharedCursor) < total_shared_blocks) {
                const uint32_t s_idx = io_.atomic_add_ctrl(layout_, kCtrlSharedCursor, 1u);
                if (s_idx < total_shared_blocks) {
                    const uint32_t b = s_idx;
                    const uint32_t first = s_idx * kBlockM;
                    const uint32_t rem = run_.shape.num_tokens - first;
                    pb.active = true;
                    pb.is_shared = true;
                    pb.plan_published = false;
                    pb.b = b;
                    pb.s = block_slot(b, B);
                    pb.g = block_gen(b, B);
                    pb.expert = kNone;
                    pb.first = first;
                    pb.valid = rem < kBlockM ? rem : kBlockM;
                    pb.remote_rows = 0u;
                    if constexpr (kEnableTrace) {
                        pb.ts = PendingTraceState<true>{};
                        pb.ts.block_begin = trace_.now();
                    }
                    prefer_shared = false;
                    return true;
                }
            }
            shared_done_ = true;
        }
        (void)prefer_shared;
        if constexpr (requires(IO& io) { io.enable_arrival_blocks(); }) {
            if (arrivals_) {
                if (active_experts_ && claim_arrival(pb)) {
                    return true;
                }
                if (has_local_error_) return false;
                no_more_emit_work = !active_experts_;
                return false;
            }
        }
        if (io_.load_ctrl(layout_, kCtrlRoutedCursor) < total_routed_blocks) {
            const uint32_t r_idx = io_.atomic_add_ctrl(layout_, kCtrlRoutedCursor, 1u);
            if (r_idx < total_routed_blocks) {
                uint32_t e_local = 0u, first = 0u, valid = 0u;
                if (!locate_routed_task(r_idx, e_local, first, valid)) {
                    fail(ErrorCode::kInvalidParamOrRoute, ObjectKind::kLogicalBlock,
                         r_idx, total_routed_blocks, r_idx);
                    return false;
                }
                const uint32_t b = total_shared_blocks + r_idx;
                pb.active = true;
                pb.is_shared = false;
                pb.ready_row = 0u;
                pb.plan_published = false;
                pb.b = b;
                pb.s = block_slot(b, B);
                pb.g = block_gen(b, B);
                pb.expert = e_local;
                pb.first = first;
                pb.valid = valid;
                pb.remote_rows = 0u;
                if constexpr (kEnableTrace) {
                    pb.ts = PendingTraceState<true>{};
                    pb.ts.block_begin = trace_.now();
                }
                return true;
            }
        }
        no_more_emit_work = !active_experts_;
        return false;
    }

    __aicore__ bool step_emit_nonblocking(PendingBlock& pb, bool interleave = false) {
        if (!pb.active) return false;

        // Shared block: non-blocking Free check -> Block/Row -> PlanReady -> XReady (zero-copy).
        if (pb.is_shared) {
            if (!io_.acquire_block_free(pb.s, pb.g - 1u)) {
                if constexpr (kEnableTrace) {
                    if (pb.ts.free_wait_begin == 0ull) pb.ts.free_wait_begin = trace_.now();
                    ++pb.ts.free_wait_iters;
                }
                return false;
            }
            if constexpr (kEnableTrace) {
                if (pb.ts.free_wait_begin != 0ull) {
                    trace_.end(TraceEvent::kRecvFreeWait, pb.ts.free_wait_begin, pb.b, pb.s,
                               pb.ts.free_wait_iters, kTraceSideRecv);
                    pb.ts.free_wait_begin = 0ull;
                    pb.ts.free_wait_iters = 0u;
                }
            }
            emit_shared_block_payload(pb.b, pb.s, pb.g, pb.first, pb.valid);
            pb.active = false;
            return true;
        }

        // Routed block Phase A: wait for deterministic b (if deferred) and Free[s]==g-1,
        // decode metadata, emit Block/Row & PlanReady.
        if (!pb.plan_published) {
            if (pb.b == kNone) {
                uint32_t base_b = 0u;
                if (!try_resolve_expert_base_b(pb.expert, base_b)) return false;
                pb.b = base_b + (pb.first / kBlockM);
                pb.s = block_slot(pb.b, run_.shape.num_block_slots);
                pb.g = block_gen(pb.b, run_.shape.num_block_slots);
            }
            if (!io_.acquire_block_free(pb.s, pb.g - 1u)) {
                if constexpr (kEnableTrace) {
                    if (pb.ts.free_wait_begin == 0ull) pb.ts.free_wait_begin = trace_.now();
                    ++pb.ts.free_wait_iters;
                }
                return false;
            }
            if constexpr (kEnableTrace) {
                if (pb.ts.free_wait_begin != 0ull) {
                    trace_.end(TraceEvent::kRecvFreeWait, pb.ts.free_wait_begin, pb.b, pb.s,
                               pb.ts.free_wait_iters, kTraceSideRecv);
                    pb.ts.free_wait_begin = 0ull;
                    pb.ts.free_wait_iters = 0u;
                }
            }

            const uint64_t t_plan = trace_.now();
            bool simt_emitted = false;
            if constexpr (HasSimtEmit<IO>::value) {
                if (io_.can_use_simt_emit()) {
                    ErrorCode err_code = ErrorCode::kInvalidParamOrRoute;
                    uint32_t err_obj_id = 0u, err_expected = 0u, err_observed = 0u;
                    if (!io_.emit_routed_block_plan_ub(
                            layout_, pb.s, pb.b, pb.expert, pb.first, pb.valid, run_.epoch,
                            err_code, err_obj_id, err_expected, err_observed)) {
                        fail(err_code, ObjectKind::kLogicalBlock, err_obj_id, err_expected, err_observed);
                        return false;
                    }
                    if (!arrivals_) pb.remote_rows = pb.valid;
                    io_.publish_plan_ready(pb.s, pb.g);
                    if constexpr (kEnableTrace) {
                        trace_.end(TraceEvent::kRecvPlanEmit, t_plan, pb.b, pb.s, pb.valid, kTraceSideRecv);
                    }
                    pb.plan_published = true;
                    simt_emitted = true;
                }
            }
            if (!simt_emitted) {
            const uint32_t R = run_.shape.num_ranks;
            const uint32_t P = run_.shape.num_topk;
            const uint32_t Tmax = run_.shape.num_max_tokens_per_rank;
            const uint64_t max_rids = static_cast<uint64_t>(P) * Tmax;

            BlockDesc desc{};
            desc.epoch = run_.epoch;
            desc.b = pb.b;
            desc.kind = static_cast<uint32_t>(BlockKind::kRouted);
            desc.expert = pb.expert;
            desc.first = pb.first;
            desc.valid = pb.valid;

            RowDesc rows[kBlockM];
            uint32_t cur_src = 0u;
            uint32_t cur_src_begin = 0u;
            uint32_t cur_src_end = arrivals_ ? 0u : io_.load_expert_src_prefix(layout_, pb.expert, 1u);
            uint32_t segment = 0u;
            uint32_t cur_src_payload_base = 0u;
            bool cur_src_base_valid = false;
            uint32_t remote_cnt = 0u;

            for (uint32_t m = 0u; m < pb.valid; ) {
                const uint32_t exp_row = pb.first + m;
                if constexpr (requires(IO& io) { io.arrival_segment(segment); }) {
                    if (arrivals_) {
                        const auto seg = io_.arrival_segment(segment++);
                        cur_src = seg.src;
                        cur_src_begin = exp_row - seg.local_row;
                        cur_src_end = pb.first + (segment < pb.segments
                            ? io_.arrival_segment(segment).dst_row : pb.valid);
                        cur_src_payload_base = seg.payload_row - seg.local_row;
                        cur_src_base_valid = true;
                    }
                }
                while (cur_src < R && exp_row >= cur_src_end) {
                    ++cur_src;
                    cur_src_begin = cur_src_end;
                    cur_src_end = (cur_src < R) ? io_.load_expert_src_prefix(layout_, pb.expert, cur_src + 1u)
                                                : cur_src_end;
                    cur_src_base_valid = false;
                }
                if (cur_src >= R) {
                    fail(ErrorCode::kInvalidParamOrRoute, ObjectKind::kLogicalBlock, pb.b, R, cur_src);
                    return false;
                }
                if (!cur_src_base_valid) {
                    cur_src_payload_base =
                        (cur_src != run_.shape.rank && io_.src_uses_push_payload(cur_src))
                            ? src_expert_payload_base(cur_src, pb.expert)
                            : 0u;
                    cur_src_base_valid = true;
                }

                const uint32_t local_idx = exp_row - cur_src_begin;
                const uint32_t rem_block = pb.valid - m;
                const uint32_t rem_src = cur_src_end - exp_row;
                const uint32_t run_len = (rem_block < rem_src) ? rem_block : rem_src;

                SrcRouteEntry decoded_buf[kBlockM];
                if constexpr (HasUbBatch<IO>::value) {
                    if (!io_.load_local_inbox_meta_batch(layout_, pb.expert, cur_src, local_idx, run_len,
                                                         Tmax, P, run_.epoch, decoded_buf)) {
                        fail(ErrorCode::kInvalidParamOrRoute, ObjectKind::kLogicalBlock,
                             pb.b, run_.epoch, local_idx);
                        return false;
                    }
                } else {
                    for (uint32_t k = 0u; k < run_len; ++k) {
                        if (!io_.load_local_inbox_meta(layout_, pb.expert, cur_src, local_idx + k,
                                                       Tmax, P, run_.epoch, decoded_buf[k])) {
                            fail(ErrorCode::kInvalidParamOrRoute, ObjectKind::kLogicalBlock,
                                 pb.b, run_.epoch, local_idx + k);
                            return false;
                        }
                    }
                }

                for (uint32_t k = 0u; k < run_len; ++k) {
                    const SrcRouteEntry& decoded = decoded_buf[k];
                    const uint32_t token = decoded.token_topk_idx / P;
                    const uint32_t topk_pos = decoded.token_topk_idx % P;
                    // MM-011: Validate remote token strictly against Tmax, NEVER local T[r]!
                    if (token >= Tmax || topk_pos >= P || static_cast<uint64_t>(decoded.return_id) >= max_rids) {
                        fail(ErrorCode::kInvalidParamOrRoute, ObjectKind::kLogicalBlock,
                             pb.b, Tmax, token);
                        return false;
                    }

                    const uint32_t rm = m + k;
                    rows[rm].src_rank = cur_src;
                    rows[rm].token = token;
                    rows[rm].topk_pos = topk_pos;
                    rows[rm].return_id = decoded.return_id;
                    rows[rm].alpha = bits_to_float(decoded.alpha_bits);

                    pb.row_src[rm] = cur_src;
                    pb.row_token[rm] = token;
                    pb.row_payload_seq[rm] = cur_src_payload_base + local_idx + k;
                    if (cur_src != run_.shape.rank) ++remote_cnt;
                }
                m += run_len;
            }
            pb.remote_rows = remote_cnt;

            io_.write_block_and_rows(pb.s, desc, rows, pb.valid);
            io_.publish_plan_ready(pb.s, pb.g);
            if constexpr (kEnableTrace) {
                trace_.end(TraceEvent::kRecvPlanEmit, t_plan, pb.b, pb.s, pb.valid, kTraceSideRecv);
            }
            pb.plan_published = true;
            }
            // Fall through immediately to check if payload is already ready!
        }

        // Routed block Phase B: check payload chunk readiness (non-blocking) -> copy X1/SF1 -> XReady.
        if (!arrivals_) {
            auto check_ready = [&](uint32_t src, uint32_t batch) __aicore__ {
                const bool hit = io_.acquire_inbox_chunk_ready(layout_, src, batch, run_.epoch);
                if constexpr (kEnableTrace) {
                    if (!hit) {
                        if (pb.ts.inbox_wait_iters++ == 0u) pb.ts.inbox_wait_begin = trace_.now();
                    } else {
                        const uint64_t observed = trace_.now();
                        if (pb.ts.inbox_wait_iters != 0u) {
                            const uint64_t key = (static_cast<uint64_t>(src) << 32u) | batch;
                            trace_.record(TraceEvent::kRecvInboxWait, pb.ts.inbox_wait_begin, observed,
                                          pb.b, key, pb.ts.inbox_wait_iters, kTraceSideRecv);
                            pb.ts.inbox_wait_iters = 0u;
                        }
                        trace_.record(TraceEvent::kRecvReadyObserved, observed, observed,
                                      pb.b, src, batch, kTraceSideRecv);
                    }
                }
                return hit;
            };
            bool simt_checked = false;
            if constexpr (HasSimtEmit<IO>::value) {
                if (io_.can_use_simt_emit()) {
                    if (!io_.check_routed_block_inbox_ready_ub(layout_, pb.valid, check_ready)) return false;
                    simt_checked = true;
                }
            }
            if (!simt_checked) {
                uint32_t last_src = kNone;
                uint32_t last_batch = kNone;
                for (uint32_t m = pb.ready_row; m < pb.valid; ++m) {
                    const uint32_t src = pb.row_src[m];
                    if (src != run_.shape.rank && io_.src_uses_push_payload(src)) {
                        const uint32_t batch_id = pb.row_payload_seq[m] / effective_batch_rows(run_);
                        if (src == last_src && batch_id == last_batch) continue;
                        last_src = src;
                        last_batch = batch_id;
                        if (!check_ready(src, batch_id)) {
                            pb.ready_row = m;
                            return false;
                        }
                    }
                }
            }
        }

        uint64_t t_copy = 0ull;
        if constexpr (kEnableTrace) {
            if (!pb.ts.copy_begin) pb.ts.copy_begin = trace_.now();
            t_copy = pb.ts.copy_begin;
        }
        if constexpr (HasSimtEmit<IO>::value) {
            if (io_.can_use_simt_emit()) {
                if (!io_.copy_routed_block_payload_ub(layout_, pb.s, pb.valid, interleave)) return true;
            } else {
                io_.copy_routed_block_payload(layout_, pb.s, pb.valid, pb.row_src, pb.row_token, pb.row_payload_seq);
            }
        } else {
            io_.copy_routed_block_payload(layout_, pb.s, pb.valid, pb.row_src, pb.row_token, pb.row_payload_seq);
        }
        io_.publish_x_ready(pb.s, pb.g);
        if constexpr (kEnableTrace) {
            const uint64_t t_done = trace_.now();
            const uint64_t slot_remote = (static_cast<uint64_t>(pb.s) << 16u) | pb.remote_rows;
            const uint64_t slot_exp = (static_cast<uint64_t>(pb.s) << 16u) | pb.expert;
            trace_.record(TraceEvent::kRecvPayloadCopy, t_copy, t_done, pb.b, slot_remote, pb.valid, kTraceSideRecv);
            trace_.record(TraceEvent::kRecvBlockEnvelope, pb.ts.block_begin, t_done, pb.b, slot_exp,
                          pb.valid, kTraceSideRecv);
        }
        pb.active = false;
        return true;
    }

    __aicore__ bool stage3_cooperative_loop(
        uint32_t total_shared_blocks, uint32_t total_routed_blocks,
        typename FastSendStateOf<IO>::Type& fast_send, bool fast_send_ready
    ) {
        SendCursor send_cursor{};
        PendingBlock pending;
        bool prefer_shared = false;  // Prioritize routed after Stage 1b early shared
        bool no_more_emit_work = false;
        uint32_t stop_check_tick = 1u;

        if constexpr (HasFastWqeSend<IO>::value) {
            const bool use_fast_wqe = fast_send_ready;
            if (use_fast_wqe) {
                send_cursor.done = true;
            }
            uint64_t fast_bp_begin = 0ull;
            uint32_t fast_bp_retries = 0u;

            while (route_pending_ || (use_fast_wqe ? !fast_send.done : !send_cursor.done) ||
                   pending.active || !no_more_emit_work) {
                if (has_local_error_) return false;
                if ((stop_check_tick++ & 31u) == 0u && io_.stopped()) return false;

                bool progressed = false;

                if (route_pending_) advance_route_ready();

                // 1. Send ALWAYS runs unconditionally (never blocked on local Free[s]!).
                if (use_fast_wqe) {
                    if (!fast_send.done) {
                        const uint64_t t_fw = trace_.now();
                        uint32_t fw_q = 0u, fw_nr = 0u, fw_rows = 0u;
                        bool fw_bp = false;
                        const bool fw_ok = io_.step_fast_wqe_send_nonblocking(
                            layout_, fast_send, trace_, fw_q, fw_nr, fw_rows, fw_bp);
                        if (fw_ok) {
                            progressed = true;
                            if constexpr (kEnableTrace) {
                                if (fast_bp_begin != 0ull) {
                                    trace_.end(TraceEvent::kSendSqBackpressure, fast_bp_begin, fw_q,
                                               0u, fast_bp_retries, kTraceSideSend);
                                    fast_bp_begin = 0ull;
                                    fast_bp_retries = 0u;
                                }
                                if (fw_rows > 0u) {
                                    trace_.end(TraceEvent::kSendPayloadBatch, t_fw, fw_q,
                                               fw_nr, fw_rows, kTraceSideSend);
                                }
                            }
                        } else if (fw_bp) {
                            if constexpr (kEnableTrace) {
                                if (fast_bp_begin == 0ull) fast_bp_begin = t_fw;
                                ++fast_bp_retries;
                            }
                        }
                    }
                } else if (!send_cursor.done) {
                    progressed |= step_send_nonblocking(send_cursor);
                    if (has_local_error_) return false;
                }

                if (route_pending_) advance_route_ready();
                // Fast SQs poll on credit pressure and at shutdown.
                if (!use_fast_wqe) io_.poll_send_queues();
                if (io_.transport_error() != 0u) {
                    fail(ErrorCode::kTransportFailure, ObjectKind::kCommQueue,
                         local_id_, 0u, io_.transport_error());
                    return false;
                }

                // 3. Claim / advance local emit task non-blockingly.
                if (!pending.active && !no_more_emit_work) {
                    if (claim_next_emit_task(pending, total_shared_blocks, total_routed_blocks,
                                             prefer_shared, no_more_emit_work)) {
                        progressed = true;
                    }
                    if (has_local_error_) return false;
                }
                if (pending.active) {
                    progressed |= step_emit_nonblocking(pending, use_fast_wqe && !fast_send.done);
                    if (has_local_error_) return false;
                }
                if (!route_pending_ && (use_fast_wqe ? fast_send.done : send_cursor.done) &&
                    !pending.active && no_more_emit_work) {
                    break;
                }

                if constexpr (requires(IO& io) { io.help_copy(layout_); }) {
                    if (!pending.active) progressed |= io_.help_copy(layout_);
                }
                if (!progressed) {
                    // An idle receiver must still observe an asynchronous CQ failure, but throttle
                    // CQ cache-line invalidation while actively polling arrivals.
                    if (use_fast_wqe && fast_send.done && (!active_experts_ || (stop_check_tick & 7u) == 0u)) {
                        io_.poll_send_queues();
                    }
                    io_.backoff();
                }
            }
            return true;
        }

        (void)fast_send;
        (void)fast_send_ready;
        while (!send_cursor.done || pending.active || !no_more_emit_work) {
            if (has_local_error_) return false;
            if ((stop_check_tick++ & 7u) == 0u && io_.stopped()) return false;

            bool progressed = false;

            // 1. Send ALWAYS runs unconditionally (never blocked on local Free[s]!).
            if (!send_cursor.done) {
                progressed |= step_send_nonblocking(send_cursor);
                if (has_local_error_) return false;
            }

            // 2. Poll outgoing CQ completions.
            io_.poll_send_queues();
            if (io_.transport_error() != 0u) {
                fail(ErrorCode::kTransportFailure, ObjectKind::kCommQueue,
                     local_id_, 0u, io_.transport_error());
                return false;
            }

            // 3. Claim / advance local emit task non-blockingly.
            if (!pending.active && !no_more_emit_work) {
                if (claim_next_emit_task(pending, total_shared_blocks, total_routed_blocks,
                                         prefer_shared, no_more_emit_work)) {
                    progressed = true;
                }
                if (has_local_error_) return false;
            }
            if (pending.active) {
                progressed |= step_emit_nonblocking(pending);
                if (has_local_error_) return false;
            }

            if (!progressed) {
                io_.backoff();
            }
        }
        return true;
    }

    // -------------------------------------------------------------------------
    // Stage 4: Drain outgoing send queues, publish nblocks & DEnd
    // -------------------------------------------------------------------------

    __aicore__ bool stage4_drain_and_finish(uint32_t total_shared_blocks, uint32_t total_routed_blocks) {
        {
            uint64_t drain_begin = 0ull;
            uint32_t drain_iters = 1u;
            while (!io_.all_send_queues_drained()) {
                if ((drain_iters & 15u) == 0u && io_.stopped()) return false;
                if constexpr (kEnableTrace) {
                    if (drain_begin == 0ull) drain_begin = trace_.now();
                }
                ++drain_iters;
                io_.poll_send_queues();
                if (io_.transport_error() != 0u) {
                    fail(ErrorCode::kTransportFailure, ObjectKind::kCommQueue,
                         local_id_, 0u, io_.transport_error());
                    return false;
                }
                if constexpr (requires(IO& io) { io.help_copy(layout_); }) {
                    if (io_.help_copy(layout_)) continue;
                }
                io_.backoff();
            }
            if constexpr (kEnableTrace) {
                if (drain_begin != 0ull) {
                    trace_.end(TraceEvent::kStage4SendDrain, drain_begin, local_id_, 0u, drain_iters, kTraceSideSend);
                }
            }
        }

        if (!pool_barrier(5u)) return false;
        if constexpr (HasFastWqeSend<IO>::value) io_.close_payload();
        if (has_local_error_) return false;

        if (local_id_ == 0u) {
            const uint64_t t0 = trace_.now();
            uint32_t total_blocks = total_shared_blocks;
            if (arrivals_) {
                if constexpr (requires(const IO& io, uint32_t& cnt) {
                    io.acquire_expert_block_count(0u, 0u, cnt);
                }) {
                    for (uint32_t e = 0u; e < run_.shape.local_experts(); ++e) {
                        uint32_t cnt = 0u;
                        if (io_.acquire_expert_block_count(e, run_.epoch, cnt)) total_blocks += cnt;
                    }
                }
            } else {
                total_blocks += total_routed_blocks;
            }
            io_.publish_nblocks_and_d_end(total_blocks, run_.epoch);
            if constexpr (kEnableTrace) {
                trace_.end(TraceEvent::kDEndPublish, t0, total_blocks, run_.epoch, 0u, kTraceSideLifecycle);
            }
        }
        return true;
    }

    static constexpr uint32_t kMaxCachedLocalExperts = 64u;

    __aicore__ static float bits_to_float(uint32_t bits) {
        union {
            uint32_t u;
            float f;
        } conv{bits};
        return conv.f;
    }

    const RunConfig& run_;
    uint32_t local_id_;
    uint32_t pool_size_;
    IO& io_;
    bool compact_rid_ = false;
    bool has_local_error_ = false;
    bool arrivals_ = false, chain_ = false, ctrl_ready_ = true, shared_done_ = false;
    uint32_t active_experts_ = 0u, visited_ = 0u, initialized_ = 0u;
    PendingTraceState<kEnableTrace> arrival_wait_[kEnableTrace ? kFastWqeMaxLocalExperts : 1u]{};
    uint32_t cached_local_experts_ = 0u;
    uint32_t total_shared_blocks_ = 0u;
    uint32_t cached_plan_base_[kMaxCachedLocalExperts];
    uint32_t cached_plan_blocks_[kMaxCachedLocalExperts];
    uint32_t cached_plan_rows_[kMaxCachedLocalExperts];
    uint32_t cached_expert_base_b_[kMaxCachedLocalExperts];
    __gm__ uint64_t* external_trace_buf_ = nullptr;
    uint32_t external_trace_cap_ = 0u;
    DispatchPrivateLayout layout_{};
    DispatchTrace<kEnableTrace> trace_{};
};

}  // namespace deep_gemm::megamoe_pooled::dispatch
