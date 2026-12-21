#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// Bounded Combine progress over the v2 GM protocol. The same state machine is
// used by the A5 adapter and delayed-transport CPU integration tests.
#include <deep_gemm/megamoe_pooled/combine/config.hpp>

namespace deep_gemm::megamoe_pooled::combine {
enum class Progress { pending, complete, stopped };
inline constexpr uint32_t kReduceTokensPerStep = 8u;
#if DEEP_GEMM_COMBINE_R3
inline constexpr uint32_t kPlansPerPoll = 4u;
#endif
inline constexpr uint32_t kSingleAivTokensPerStep = 4u;
inline constexpr uint32_t kPendingBlocks = 16u;
inline constexpr uint32_t kLookahead = 4u;
inline constexpr uint32_t kPollEveryBlocks = 4u;
inline constexpr uint32_t kNotifyBurst = 4u;
enum class DrainReason { window, wait, pressure, abort, tail };
enum class StopSite { step, segment, ack, free_slot, notify, reduce, finish };

struct CombinePushState {
    uint32_t block, next, end, kind;
    uint64_t completion;
    bool active;
};

struct PendingCompletion {
    uint64_t goal;
    uint32_t block;
};
inline constexpr uint32_t kFullStopInterval = 8u;

template <class IO>
struct Engine {
    IO& io;
    uint32_t id, workers;
    Groups g;
    PrivateLayout p;
    uint32_t next_token, next_peer, abort_peer = 0;
    CombinePushState push{};
    PendingCompletion pending[kPendingBlocks];
    uint32_t head = 0, pending_count = 0;
    uint32_t next_block = 0, high_water = 0, submitted = 0, probe_offset = 1;
    uint32_t release_cursor = 0;
    uint32_t hits[(kMaxRanks + 31u) / 32u]{};
    bool data_done = false, all_data_done = false, notified = false, releases_done = false;
    bool reduce_ready = false, reduced = false, failed = false;
#if DEEP_GEMM_COMBINE_B4
    BlockDesc row_lookahead{};
    bool row_lookahead_ready = false;
#endif
#if DEEP_GEMM_COMBINE_F1
    uint32_t notify_hits[(kMaxAIVCores + 31u) / 32u]{};
    uint32_t reduce_hits[(kMaxAIVCores + 31u) / 32u]{};
    uint32_t final_blocks = 0, final_free = 0;
    bool finish_started = false, final_notifies = false, final_reduces = false, final_ready = false;
#endif

    __aicore__ Engine(IO& adapter, uint32_t local_id, uint32_t pool_size)
        : io(adapter), id(local_id), workers(pool_size), g(groups(pool_size)),
          p(private_layout(io.run.shape.num_block_slots, pool_size, io.run.shape.num_ranks)),
          next_token(pool_size == 1 ? 0u : local_id - g.send), next_peer(local_id) {}

    __aicore__ void fail(ErrorCode code, ObjectKind kind, uint32_t obj,
                         uint32_t expected, uint32_t observed) {
        if (failed) return;
        failed = true;
        io.record_error({io.run.epoch, static_cast<uint32_t>(code), static_cast<uint32_t>(kind),
                         obj, expected, observed, io.run.shape.rank, static_cast<uint32_t>(PoolId::kC)});
    }

    // S0 can publish CEnd after another worker's pending step. Once that
    // worker has no outstanding obligations, S0 alone times out the final
    // rendezvous. A recheck alone would still race a subsequent CEnd store.
    __aicore__ Progress on_wait_timeout() {
        if (id != 0u && (reduced || (notified && releases_done))) {
            if (!failed && !io.stopped() && io.load(io.run.regions.c_end) == io.run.epoch)
                return Progress::complete;
            return Progress::pending;
        }
        fail(ErrorCode::kWaitTimeout, ObjectKind::kCommQueue, id, 0, 0);
        return Progress::pending;
    }

    __aicore__ bool all_private(uint64_t first, uint32_t count) {
        for (uint32_t i = 0; i < count; ++i)
            if (io.private_load(first + i) != io.run.epoch) return false;
        return true;
    }

    __aicore__ bool all_ready() {
        bool ready = true;
        for (uint32_t k = 0; k < io.run.shape.num_ranks; ++k) {
            const uint32_t bit = uint32_t{1} << (k % 32u);
            if (!(hits[k / 32u] & bit)) {
                if (io.load(io.run.regions.c_return_ctrl, k) != io.run.epoch) {
                    ready = false;
                    continue;
                }
                hits[k / 32u] |= bit;
                io.observed_ready(k);
            }
        }
        return ready;
    }

    __aicore__ uint32_t expected(uint32_t s, uint32_t blocks) const {
        return s < blocks ? 1u + (blocks - 1u - s) / io.run.shape.num_block_slots : 0u;
    }

#if DEEP_GEMM_COMBINE_F1
    __aicore__ bool collect_private(uint64_t first, uint32_t count, uint32_t* mask) {
        bool complete = true;
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t bit = uint32_t{1} << (i % 32u);
            if (mask[i / 32u] & bit) continue;
            if (io.private_load(first + i) == io.run.epoch) mask[i / 32u] |= bit;
            else complete = false;
        }
        return complete;
    }
    __aicore__ bool advance_finish() {
        if (!finish_started) {
            if (io.load(io.run.regions.d_end) != io.run.epoch) return false;
            final_blocks = io.nblocks();
            finish_started = true;
        }
        if (!final_notifies) final_notifies = collect_private(p.notify_done, g.send, notify_hits);
        if (!final_reduces) final_reduces = collect_private(p.reduce_done, g.reduce, reduce_hits);
        if (!final_ready) final_ready = all_ready();
        // DEnd fixes the final generation. Confirm each slot once, with a
        // bounded budget even when all slots have already been released.
        const uint32_t slots = io.run.shape.num_block_slots;
        for (uint32_t n = 0; n < kLookahead && final_free < slots; ++n) {
            if (io.load(io.run.regions.block_free, final_free) != expected(final_free, final_blocks)) break;
            ++final_free;
        }
        return final_notifies && final_reduces && final_ready && final_free == slots;
    }
#endif

    __aicore__ void scan_errors() {
#if DEEP_GEMM_COMBINE_S6
        uint32_t i = 0;
        for (; i + 4u <= workers; i += 4u) {
            const uint32_t a = io.error_epoch(i);
            const uint32_t b = io.error_epoch(i + 1u);
            const uint32_t c = io.error_epoch(i + 2u);
            const uint32_t d = io.error_epoch(i + 3u);
            const uint32_t epoch = io.run.epoch;
            const uint32_t hit = a == epoch ? i : b == epoch ? i + 1u :
                                 c == epoch ? i + 2u : d == epoch ? i + 3u : kNone;
            if (hit != kNone) { io.publish_error(io.error(hit)); return; }
        }
        for (; i < workers; ++i)
            if (io.error_epoch(i) == io.run.epoch) { io.publish_error(io.error(i)); return; }
#else
        for (uint32_t i = 0; i < workers; ++i) {
            const auto error = io.error(i);
            if (error.epoch == io.run.epoch) { io.publish_error(error); break; }
        }
#endif
    }

    // Retirement follows the MTE window fence and the block's data QP goal.
    __aicore__ bool acknowledge(uint32_t b) {
        const uint32_t slots = io.run.shape.num_block_slots;
        if (io.stopped(StopSite::ack)) return false;
        io.private_store(p.send_done(block_slot(b, slots), id, g), block_gen(b, slots));
        return true;
    }

    __aicore__ bool retire() {
        while (pending_count && io.completed(pending[head].goal)) {
            if (!acknowledge(pending[head].block)) return false;
            head = (head + 1u) % kPendingBlocks;
            --pending_count;
        }
        return true;
    }

    __aicore__ bool in_flight(uint32_t b) const {
        if (b >= high_water) return false;
        for (uint32_t i = 0; i < pending_count; ++i)
            if (pending[(head + i) % kPendingBlocks].block == b) return true;
        return false;
    }

    // The preferred cursor advances over blocks already submitted by a
    // lookahead probe. An old generation in the same slot is never retried.
    __aicore__ void probe(uint32_t s, bool preferred) {
        const auto& shape = io.run.shape;
        const uint32_t slots = shape.num_block_slots;
        // In-order fast path knows the required generation from the cursor.
        // Only probes and revisits need to distinguish a bypassed submission
        // from a previous generation awaiting Free.
        uint32_t wanted = block_gen(next_block, slots);
        if (!preferred || next_block < high_water) {
            const uint32_t ack = io.private_load(p.send_done(s, id, g));
            if (preferred && (ack >= wanted || in_flight(next_block))) {
                ++next_block;
                return;
            }
            if (!preferred) {
                if (ack == kNone) return;
                wanted = ack + 1u;
            }
        }
#if DEEP_GEMM_COMBINE_B4
        // A prefetched plan stays immutable until this owner acknowledges
        // that block. Reuse its acquire and descriptor, rather than doubling
        // the scalar metadata work merely to overlap the Row DMA.
        const bool cached = row_lookahead_ready &&
            row_lookahead.b == uint64_t{wanted - 1u} * slots + s;
        const uint32_t ready = cached ? wanted : io.load(io.run.regions.plan_ready, s);
#else
        const uint32_t ready = io.load(io.run.regions.plan_ready, s);
#endif
        if (ready < wanted) return;
        if (ready != wanted) {
            fail(ErrorCode::kGenerationError, ObjectKind::kLogicalBlock, s, wanted, ready);
            return;
        }
        const uint64_t b = uint64_t{ready - 1u} * slots + s;
        if (!preferred && (b < next_block || in_flight(static_cast<uint32_t>(b)))) return;
        const uint32_t done = io.load(io.run.regions.g_done, s);
        if (done > ready) {
            fail(ErrorCode::kGenerationError, ObjectKind::kLogicalBlock, s, ready, done);
            return;
        }
        if (done != ready) return;
#if DEEP_GEMM_COMBINE_B4
        const auto block = cached ? row_lookahead : io.block(s);
#else
        const auto block = io.block(s);
#endif
        if (b >= kNone || block.epoch != io.run.epoch || block.b != b || block.kind > 1u ||
            !block.valid || block.valid > kBlockM ||
            (block.kind == 0u ? block.expert >= shape.local_experts() :
                (!shape.num_shared_experts || block.expert != kNone ||
                 uint64_t{block.first} + block.valid > shape.num_tokens))) {
            fail(ErrorCode::kInvalidParamOrRoute, ObjectKind::kLogicalBlock, s, ready, block.b);
            return;
        }
        const auto segment = partition(block.valid, block.b, id, g.send);
        push = {block.b, segment.begin, segment.end, block.kind, 0u, true};
    }

    // False ends this burst on backpressure, a stop indication or an error.
#if DEEP_GEMM_COMBINE_B4
    __aicore__ void prefetch_next_rows(uint32_t limit) {
        if (!io.rows_enabled() || push.block + 1u >= limit) return;
        const uint32_t b = push.block + 1u, slots = io.run.shape.num_block_slots;
        const uint32_t s = block_slot(b, slots), gen = block_gen(b, slots);
        if (row_lookahead_ready && row_lookahead.b == b) return;
        // The current slot cannot hold two generations at once. Avoid even
        // probing it when B=1. Bypassed/in-flight blocks have no new work.
        if (s == block_slot(push.block, slots) ||
            (b < high_water && (in_flight(b) || io.private_load(p.send_done(s, id, g)) >= gen)) ||
            io.load(io.run.regions.plan_ready, s) != gen) return;
        const auto block = io.block(s);
        const auto& shape = io.run.shape;
        if (block.epoch != io.run.epoch || block.b != b || block.kind > 1u ||
            !block.valid || block.valid > kBlockM ||
            (block.kind == 0u ? block.expert >= shape.local_experts() :
                (!shape.num_shared_experts || block.expert != kNone ||
                 uint64_t{block.first} + block.valid > shape.num_tokens))) return;
        const auto segment = partition(block.valid, b, id, g.send);
        if (segment.begin < segment.end) {
            io.prefetch_rows(b, s, segment.begin, segment.end);
            row_lookahead = block;
            row_lookahead_ready = true;
        }
    }
#endif

    __aicore__ bool transfer(uint32_t limit = kNone) {
        const auto& shape = io.run.shape;
        auto& task = push;
        const uint32_t s = block_slot(task.block, shape.num_block_slots);
        const uint32_t first_unsent = task.next;
        // Resume only the unsent suffix. CQ-only retries and empty owners must
        // not touch Row. Restart the full stop cadence on every resume.
        if (first_unsent < task.end) {
#if DEEP_GEMM_COMBINE_B4
            io.prepare_rows(s, first_unsent, task.end, task.block);
            prefetch_next_rows(limit);
#else
            (void)limit;
            io.prepare_rows(s, first_unsent, task.end);
#endif
        }
        while (task.next < task.end) {
            const bool full = (task.next - first_unsent) % kFullStopInterval == 0u;
            if (full ? io.stopped(StopSite::segment) : io.local_stopped()) break;
            const auto row = io.row(s, task.next);
            const bool shared = task.kind != 0u;
            if (row.src_rank >= shape.num_ranks || row.token >= shape.num_max_tokens_per_rank ||
                (row.src_rank == shape.rank && row.token >= shape.num_tokens) ||
                (shared ? (row.src_rank != shape.rank || row.topk_pos != kNone || row.return_id != kNone) :
                    (row.topk_pos >= shape.num_topk ||
                     row.return_id >= uint64_t{shape.num_topk} * shape.num_max_tokens_per_rank))) {
                fail(ErrorCode::kInvalidParamOrRoute, ObjectKind::kReturnSlot, row.return_id,
                     shape.num_max_tokens_per_rank, row.token);
                break;
            }
            uint64_t completion = 0;
            if (io.send(s, task.next, row, shared, completion)) {
                ++task.next;
                if (completion > task.completion) task.completion = completion;
            } else break;
        }

        if (io.transport_error())
            fail(ErrorCode::kTransportFailure, ObjectKind::kCommQueue, id, 0, io.transport_error());
        if (failed || task.next != task.end) return false;
        const uint32_t b = task.block;
        // Queue even MTE-only owners while a window holds live stages.
        if (io.mte.idle() && io.completed(task.completion)) {
            if (!acknowledge(b)) return false;
        } else {
            pending[(head + pending_count) % kPendingBlocks] = {task.completion, b};
            ++pending_count;
        }
        io.submitted_block(b != next_block, pending_count);
        ++submitted;
        if (b >= high_water) high_water = b + 1u;
        if (b == next_block) ++next_block;
        task.active = false;
        // Inspect only committed data. Preserve any partial WQE batch and
        // leave the independent Abort budget to the outer service loop.
        if (pending_count && submitted % kPollEveryBlocks == 0u) {
            if (!io.mte.idle()) io.drain_mte(DrainReason::window);
            io.poll_data();
            if (io.transport_error()) {
                fail(ErrorCode::kTransportFailure, ObjectKind::kCommQueue, id, 0, io.transport_error());
                return false;
            }
            return retire();
        }
        return true;
    }

    __aicore__ void advance_push() {
        if (!retire()) return;
        const uint32_t slots = io.run.shape.num_block_slots;
        const bool ended = io.load(io.run.regions.d_end) == io.run.epoch;
        const uint32_t limit = ended ? io.nblocks() : kNone;
        if (ended && high_water > limit) {
            fail(ErrorCode::kGenerationError, ObjectKind::kLogicalBlock, id, limit, high_water);
            return;
        }
        const auto reason = push_burst(slots, limit);
        const bool live = !io.mte.idle();
        if (live) io.drain_mte(reason);
        if (reason == DrainReason::abort) return;
        io.flush_data(reason == DrainReason::wait ? 4u : 1u);
        if (live) retire();
    }

    __aicore__ DrainReason interruption() const {
        return failed || io.stopped(StopSite::step) ? DrainReason::abort : DrainReason::pressure;
    }

    __aicore__ DrainReason push_burst(uint32_t slots, uint32_t limit) {
        // Return to CQ/Abort service after a bounded burst, on backpressure,
        // or when the queue of outstanding completion goals is full.
        for (uint32_t i = 0; i < kPendingBlocks && pending_count < kPendingBlocks &&
             submitted < limit && !failed; ++i) {
            const uint32_t before = next_block;
            io.begin_slot();
            if (!push.active) probe(block_slot(next_block, slots), true);
            const bool proceed = !push.active || transfer(limit);
            io.end_slot();
            if (failed || !proceed) return interruption();
            if (before != next_block) { probe_offset = 1u; continue; }
            // Don't hold an MTE reference across a stalled preferred slot.
            if (!io.mte.idle()) {
                io.drain_mte(DrainReason::wait);
                if (!retire()) return DrainReason::abort;
            }
            io.flush_data(4u);
            // Rotate over every other slot even if the preferred block is
            // indefinitely delayed. A probe can only claim ack+1 in that slot.
            for (uint32_t j = 1; j < slots && j <= kLookahead && !failed &&
                 pending_count < kPendingBlocks && submitted < limit; ++j) {
                const uint32_t s = (uint64_t{before} + probe_offset) % slots;
                if (++probe_offset == slots) probe_offset = 1u;
                io.begin_slot();
                probe(s, false);
                const bool bypass_ok = !push.active || transfer(limit);
                io.end_slot();
                if (failed || !bypass_ok) return interruption();
            }
            if (submitted < limit && pending_count < kPendingBlocks) return DrainReason::wait;
            break;
        }
        return submitted == limit ? DrainReason::tail : DrainReason::pressure;
    }

    __aicore__ void release(uint32_t s) {
        const uint32_t freed = io.load(io.run.regions.block_free, s);
        const uint32_t wanted = freed + 1u;
        if (!wanted || io.load(io.run.regions.g_done, s) != wanted) return;
        for (uint32_t i = 0; i < g.send; ++i)
            if (io.private_load(p.send_done(s, i, g)) != wanted) return;
        if (!io.stopped(StopSite::free_slot)) io.store(io.run.regions.block_free, s, wanted);
    }

    __aicore__ void send_finish() {
        if (!data_done) {
            if (io.load(io.run.regions.d_end) != io.run.epoch) return;
            const uint32_t blocks = io.nblocks();
            // Exactly one submission per (slot,generation). All submitted
            // block IDs must be in [0,blocks) before using the count as proof.
            if (high_water > blocks || (push.active && push.block >= blocks)) {
                fail(ErrorCode::kGenerationError, ObjectKind::kLogicalBlock, id, blocks, high_water);
                return;
            }
            if (submitted != blocks || pending_count || push.active || !io.drained() ||
                io.stopped(StopSite::notify)) return;
            io.private_store(p.data_done + id, io.run.epoch);
            data_done = true;
        }
        if (!all_data_done) {
            if (!all_private(p.data_done, g.send)) return;
            all_data_done = true;
        }
        const uint32_t first = next_peer;
        for (uint32_t n = 0; n < kNotifyBurst && next_peer < io.run.shape.num_ranks; ++n) {
            if (io.stopped(StopSite::notify) || !io.notify(next_peer, false)) break;
            next_peer += g.send;
        }
        if (first != next_peer) io.flush_ready();
        if (next_peer >= io.run.shape.num_ranks && !notified && io.drained() &&
            !io.transport_error() && !io.stopped(StopSite::notify)) {
            io.private_store(p.notify_done + id, io.run.epoch);
            notified = true;
        }
    }

    __aicore__ void finish_releases() {
        if (!data_done || releases_done) return;
        const uint32_t blocks = io.nblocks();
        for (uint32_t s = id; s < io.run.shape.num_block_slots; s += g.send)
            if (io.load(io.run.regions.block_free, s) != expected(s, blocks)) return;
        releases_done = true;
    }

#if DEEP_GEMM_COMBINE_R3
    // Plans follow this worker's strided token order. The cache is written
    // only while waiting for RankReady, then consumed once across R1 batches.
    uint32_t planned = 0, plan_cursor = 0;

    template <class IdPtr>
    __aicore__ bool resolve_token(uint32_t token, IdPtr ids, uint32_t& count) {
#else
    // Only metadata is readable after RouteReady alone. The two plans
    // correspond to the two input stages of the full-width BF16 path.
    struct TokenPlan { uint32_t ids[6], count; };
    TokenPlan plans[2];
    bool plans_ready = false;

    __aicore__ bool resolve_token(uint32_t token, uint32_t* ids, uint32_t& count) {
#endif
        const auto& shape = io.run.shape;
        const uint32_t mask = io.expect(token);
        if (shape.num_topk < 32u && mask >> shape.num_topk) {
            fail(ErrorCode::kInvalidParamOrRoute, ObjectKind::kReturnSlot, token, 0, mask);
            return false;
        }
        count = 0;
        for (uint32_t k = 0; k < shape.num_topk; ++k) {
            if (!(mask & (uint32_t{1} << k))) continue;
            const uint32_t u = io.mapping(token, k);
            if (u >= uint64_t{shape.num_topk} * shape.num_max_tokens_per_rank) {
                fail(ErrorCode::kInvalidParamOrRoute, ObjectKind::kReturnSlot, token, 0, u);
                return false;
            }
            ids[count++] = u;
        }
        return true;
    }

#if DEEP_GEMM_COMBINE_R3
    __aicore__ void prepare_plans() {
        // next_token stays at the first owned token until the gate opens.
        uint64_t token = next_token + uint64_t{planned} * g.reduce;
        for (uint32_t i = 0; i < kPlansPerPoll && planned < kPlanCapacity &&
             token < io.run.shape.num_tokens; ++i, token += g.reduce) {
            if (io.local_stopped(true)) return;
            auto* dst = io.plan_cache() + planned;
            uint32_t count = 0;
            if (!resolve_token(static_cast<uint32_t>(token), dst->ids, count)) return;
            dst->count = count;
            ++planned;
        }
    }

    __aicore__ bool take_plan(uint32_t token, TokenPlan& plan) {
        if (plan_cursor == planned) return resolve_token(token, plan.ids, plan.count);
        const auto* src = io.plan_cache() + plan_cursor++;
        plan.count = src->count;
        for (uint32_t i = 0; i < plan.count; ++i) plan.ids[i] = src->ids[i];
        return true;
    }

#else
    __aicore__ bool prime_plans() {
        if (plans_ready) return true;
        for (uint32_t i = 0; i < 2; ++i) {
            const uint64_t token = uint64_t{next_token} + i * g.reduce;
            if (token >= io.run.shape.num_tokens) break;
            if (!resolve_token(static_cast<uint32_t>(token), plans[i].ids, plans[i].count)) return false;
        }
        plans_ready = true;
        return true;
    }

#endif
    __aicore__ bool reduce_pipelined() {
        // Each full batch consumes an even number of stages. Never issue
        // an input across the next batch's full Stop check.
        static_assert(kReduceTokensPerStep % 2u == 0u);
#if DEEP_GEMM_COMBINE_R3
        TokenPlan plans[2];
#else
        if (!prime_plans()) return false;
#endif
        for (uint32_t i = 0; i < kReduceTokensPerStep && next_token < io.run.shape.num_tokens; ++i) {
            if (io.local_stopped(true)) return false;
            const auto stage = i & 1u;
            auto& current = plans[stage];
#if DEEP_GEMM_COMBINE_R3
            if (!i) {
                if (!take_plan(next_token, current)) return false;
                io.prefetch(stage, next_token, current.ids, current.count);
            }
#else
            if (!i) io.prefetch(stage, next_token, current.ids, current.count);
#endif
            const uint64_t next = uint64_t{next_token} + g.reduce;
            if (i + 1u < kReduceTokensPerStep && next < io.run.shape.num_tokens) {
                auto& lookahead = plans[stage ^ 1u];
                const auto token = static_cast<uint32_t>(next);
#if DEEP_GEMM_COMBINE_R3
                if (!take_plan(token, lookahead)) return false;
#else
                if (i && !resolve_token(token, lookahead.ids, lookahead.count)) return false;
#endif
                io.prefetch(stage ^ 1u, token, lookahead.ids, lookahead.count);
            }
            if (!io.reduce(next_token, current.ids, current.count)) return false;
            next_token += g.reduce;
        }
#if !DEEP_GEMM_COMBINE_R3
        plans_ready = false;
#endif
        return true;
    }

    __aicore__ void reduce() {
        if (reduced) return;
        const auto& run = io.run;
        const bool pipeline = workers > 1u && run.shape.hidden == 5120u && run.shape.num_topk == 6u &&
            !run.shape.num_shared_experts && !run.output_is_fp32 && !run.enable_rms_norm &&
            (DEEP_GEMM_COMBINE_SLICE_CHANNELS == 0 || DEEP_GEMM_COMBINE_SLICE_CHANNELS == 5120);
        if (!reduce_ready) {
            if (io.load(run.regions.route_ready) != run.epoch) return;
#if DEEP_GEMM_COMBINE_R3
            if (!all_ready()) {
                if (pipeline) prepare_plans();
                return;
            }
            if (workers > 1u && io.stopped(StopSite::reduce)) return;
            if (planned) io.fence_plans();
#else
            if (pipeline && !prime_plans()) return;
            if (!all_ready() || (workers > 1u && io.stopped(StopSite::reduce))) return;
#endif
            reduce_ready = true;
        }
        if (workers == 1u && io.stopped(StopSite::reduce)) return;
        if (pipeline) {
            if (!reduce_pipelined()) return;
        } else {
            const uint32_t budget = workers == 1u ? kSingleAivTokensPerStep : kReduceTokensPerStep;
            for (uint32_t i = 0; i < budget && next_token < run.shape.num_tokens; ++i) {
                if (io.local_stopped(true)) return;
                uint32_t ids[kMaxTopk], count = 0;
                if (!resolve_token(next_token, ids, count) || !io.reduce(next_token, ids, count)) return;
                next_token += g.reduce;
            }
        }
        if (next_token >= io.run.shape.num_tokens) {
            io.finish_reduce();
            if (io.stopped(StopSite::reduce)) return;
            io.private_store(p.reduce_done + (workers == 1u ? 0u : id - g.send), io.run.epoch);
            reduced = true;
        }
    }

    __aicore__ Progress step() {
        io.service();
        if (io.transport_error())
            fail(ErrorCode::kTransportFailure, ObjectKind::kCommQueue, id, 0, io.transport_error());
        if (id == 0u) scan_errors();
        const bool batch = workers > 1u && id >= g.send && reduce_ready && !reduced;
        if (failed || io.stopped(batch ? StopSite::reduce : StopSite::step)) {
            if (id == 0u && io.load(io.run.regions.d_end) == io.run.epoch) {
                if (abort_peer < io.run.shape.num_ranks) {
                    if (io.notify(abort_peer, true)) ++abort_peer;
                }
            }
#if DEEP_GEMM_COMBINE_B4
            io.finish_rows();
#endif
            io.finish_reduce();
            // S0 must not exit between its last DEnd read and D handing off
            // abort responsibility. Keep checking the handoff on a local stop;
            // an aborted D that never publishes DEnd is handled by Host timeout.
            return io.drained() && (id != 0u || abort_peer == io.run.shape.num_ranks) ?
                Progress::stopped : Progress::pending;
        }
        if (io.load(io.run.regions.c_end) == io.run.epoch) {
#if DEEP_GEMM_COMBINE_B4
            io.finish_rows();
#endif
            return Progress::complete;
        }
        if (id < g.send) {
            if (!data_done) advance_push();
            // Free coordination is independent of the send cursor and CQ.
            const uint32_t slots = io.run.shape.num_block_slots;
            if (!failed && !releases_done && id < slots) {
                const uint32_t owned = 1u + (slots - 1u - id) / g.send;
                for (uint32_t j = 0; j < owned && j < kLookahead; ++j) {
                    release(id + release_cursor * g.send);
                    if (++release_cursor == owned) release_cursor = 0;
                }
            }
            if (!failed) {
                if (!notified) send_finish();
                finish_releases();
            }
        }
        if (!failed && (workers == 1u || id >= g.send) && !reduced) reduce();
        if (id == 0u && !failed && notified &&
#if DEEP_GEMM_COMBINE_F1
            advance_finish()) {
#else
            io.load(io.run.regions.d_end) == io.run.epoch &&
            all_private(p.notify_done, g.send) && all_private(p.reduce_done, g.reduce) && all_ready()) {
            const uint32_t blocks = io.nblocks();
            for (uint32_t s = 0; s < io.run.shape.num_block_slots; ++s)
                if (io.load(io.run.regions.block_free, s) != expected(s, blocks)) return Progress::pending;
#endif
            if (io.drained() && !io.stopped(StopSite::finish)) {
                io.store(io.run.regions.c_end, 0, io.run.epoch);
                return Progress::complete;
            }
        }
        return Progress::pending;
    }
};
}  // namespace deep_gemm::megamoe_pooled::combine
