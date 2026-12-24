#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// Bounded Combine progress over the v2 GM protocol. The same state machine is
// used by the A5 adapter and delayed-transport CPU integration tests.
#include <deep_gemm/megamoe_pooled/combine/config.hpp>

namespace deep_gemm::megamoe_pooled::combine {
enum class Progress { pending, complete, stopped };
inline constexpr uint32_t kReduceTokensPerStep = 96u;
inline constexpr uint32_t kReduceLocalStopInterval = 8u;
inline constexpr uint32_t kPlansPerPoll = 4u;
inline constexpr uint32_t kSingleAivTokensPerStep = 4u;
inline constexpr uint32_t kPendingBlocks = 64u;
inline constexpr uint32_t kLookahead = 4u;
inline constexpr uint32_t kPollEveryBlocks = 4u;
inline constexpr uint32_t kFirstWqeBatch = 8u;
inline constexpr uint32_t kNotifyBurst = 16u;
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
inline constexpr uint32_t kLocalStopInterval = 16u;
inline constexpr uint32_t kFullStopInterval = 128u;

template <class IO>
struct Engine {
    IO& io;
    uint32_t id, workers;
    Groups g;
    PrivateLayout p;
    uint32_t reduce_id, reduce_count;
    ReduceRange tokens;
    uint32_t next_token, next_peer, abort_peer = 0;
    CombinePushState push{};
    PendingCompletion pending[kPendingBlocks];
    uint32_t head = 0, pending_count = 0;
    uint32_t next_block = 0, high_water = 0, submitted = 0, probe_offset = 1;
    uint64_t ooo_mask[2]{};
    uint32_t release_cursor = 0, rows_since_stop = 0;
    uint32_t hits[(kMaxRanks + 31u) / 32u]{};
    bool data_done = false, all_data_done = false, ready_posted = false, notified = false, releases_done = false;
    bool reduce_ready = false, reduced = false, failed = false, collab_preplanned = false;
    bool all_ready_published = false, pool_stop_published = false;
    bool d_ended = false, first_data_flushed = false, notify_local_pass = false;
    uint32_t total_blocks = kNone;
    uint32_t data_done_hits[(kMaxAIVCores + 31u) / 32u]{};
    uint32_t notify_hits[(kMaxAIVCores + 31u) / 32u]{};
    uint32_t reduce_hits[(kMaxAIVCores + 31u) / 32u]{};
    uint32_t final_blocks = 0, final_free = 0;
    bool finish_started = false, final_notifies = false, final_reduces = false, final_ready = false;

    __aicore__ Engine(IO& adapter, uint32_t local_id, uint32_t pool_size)
        : io(adapter), id(local_id), workers(pool_size), g(groups(pool_size, io.run.flags)),
          p(private_layout(io.run.shape.num_block_slots, pool_size, io.run.shape.num_ranks, io.run.flags)),
          reduce_id(reduce_slot(local_id, pool_size, io.run.flags)), reduce_count(reduce_workers(pool_size)),
          tokens(reduce_range(local_id, pool_size, io.run.shape.num_tokens, io.run.flags)),
          next_token(tokens.begin), next_peer(local_id),
          reduced(reduce_id == kNone),
          notify_local_pass(local_id >= io.run.shape.num_ranks) {}

    __aicore__ void fail(ErrorCode code, ObjectKind kind, uint32_t obj,
                         uint32_t expected, uint32_t observed) {
        if (failed) return;
        failed = true;
        io.record_error({io.run.epoch, static_cast<uint32_t>(code), static_cast<uint32_t>(kind),
                         obj, expected, observed, io.run.shape.rank, static_cast<uint32_t>(PoolId::kC)});
        io.store(io.run.regions.c_private_progress, p.any_error, io.run.epoch);
    }

    // S0 can publish CEnd after another worker's pending step. Once that
    // worker has no outstanding obligations, S0 alone times out the final
    // rendezvous. A recheck alone would still race a subsequent CEnd store.
    __aicore__ Progress on_wait_timeout() {
        if (id != 0u && reduced && (id >= g.send || (notified && releases_done))) {
            if (!failed && !io.stopped() && io.load(io.run.regions.c_end) == io.run.epoch)
                return Progress::complete;
            return Progress::pending;
        }
        fail(ErrorCode::kWaitTimeout, ObjectKind::kCommQueue, id, 0, 0);
        return Progress::pending;
    }

    __aicore__ bool check_d_end() {
        if (d_ended) return true;
        if (io.load_relaxed(io.run.regions.d_end) != io.run.epoch) return false;
        io.acquire_barrier();
        total_blocks = io.load_relaxed(io.run.regions.nblocks);
        d_ended = true;
        return true;
    }

    __aicore__ bool all_private(uint64_t first, uint32_t count) {
        for (uint32_t i = 0; i < count; ++i)
            if (io.private_load_relaxed(first + i) != io.run.epoch) return false;
        io.acquire_barrier();
        return true;
    }

    __aicore__ bool worker_stopped(StopSite site) {
        if (workers > 1u && io.uses_aggregated_stop()) {
            if (id != 0u) {
                return io.local_stopped() ||
                       io.private_load_relaxed(p.pool_stop) == io.run.epoch;
            }
            const bool hit = io.stopped(site);
            if (hit && !pool_stop_published) {
                io.private_store(p.pool_stop, io.run.epoch);
                pool_stop_published = true;
            }
            return hit;
        }
        return io.stopped(site);
    }

    __aicore__ bool all_ready() {
        if (workers > 1u && io.uses_aggregated_ready()) {
            if (id != g.send) {
                if (io.private_load_relaxed(p.all_rank_ready) != io.run.epoch) return false;
                io.acquire_barrier();
                io.observed_ready(0u);
                return true;
            }
            if (all_ready_published) return true;
        }
        bool fast_ready = false;
        if (io.poll_all_ready_fast(fast_ready)) {
            if (!fast_ready) return false;
            io.acquire_barrier();
            if (workers > 1u && io.uses_aggregated_ready() && id == g.send) {
                io.private_store(p.all_rank_ready, io.run.epoch);
                all_ready_published = true;
            }
            io.observed_ready(0u);
            return true;
        }
        bool ready = true;
        for (uint32_t k = 0; k < io.run.shape.num_ranks; ++k) {
            const uint32_t bit = uint32_t{1} << (k % 32u);
            if (!(hits[k / 32u] & bit)) {
                if (io.load_relaxed(io.run.regions.c_return_ctrl, k) != io.run.epoch) {
                    ready = false;
                    continue;
                }
                hits[k / 32u] |= bit;
                io.observed_ready(k);
            }
        }
        if (ready) {
            io.acquire_barrier();
            if (workers > 1u && io.uses_aggregated_ready() && id == g.send) {
                io.private_store(p.all_rank_ready, io.run.epoch);
                all_ready_published = true;
            }
        }
        return ready;
    }

    __aicore__ uint32_t expected(uint32_t s, uint32_t blocks) const {
        return s < blocks ? 1u + (blocks - 1u - s) / io.run.shape.num_block_slots : 0u;
    }

    __aicore__ bool collect_private(uint64_t first, uint32_t count, uint32_t* mask,
                                    bool with_barrier = true) {
        bool complete = true;
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t bit = uint32_t{1} << (i % 32u);
            if (mask[i / 32u] & bit) continue;
            if (io.private_load_relaxed(first + i) == io.run.epoch) mask[i / 32u] |= bit;
            else complete = false;
        }
        if (complete && with_barrier) io.acquire_barrier();
        return complete;
    }
    __aicore__ bool advance_finish() {
        if (!finish_started) {
            if (!check_d_end()) return false;
            final_blocks = total_blocks;
            finish_started = true;
        }
        if (is_sentinel_reduce()) {
            // Stage 15E: Once all senders publish DataDone/NotifyDone and all
            // reducers publish ReduceDone, S0 alone bulk-writes final
            // block_free[0..slots-1] right before CEnd (eliminating 7-core
            // handoff, 47 per-slot barrier_ddr()s, and 48 block_free poll reads).
            if (!all_data_done) all_data_done = collect_private(p.data_done, g.send, data_done_hits, false);
            if (!final_notifies) final_notifies = collect_private(p.notify_done, g.send, notify_hits, false);
            if (!final_reduces) final_reduces = collect_private(p.reduce_done, reduce_count, reduce_hits, false);
            final_ready = true;
            if (all_data_done && final_notifies && final_reduces) {
                io.acquire_barrier();
                return true;
            }
            return false;
        }
        if (!final_notifies) final_notifies = collect_private(p.notify_done, g.send, notify_hits, false);
        if (!final_reduces) final_reduces = collect_private(p.reduce_done, reduce_count, reduce_hits, false);
        if (!final_ready) final_ready = all_ready();
        // DEnd fixes the final generation. Confirm all already-released slots
        // in one pass so S0 never stretches post-Reduce tail across steps.
        const uint32_t slots = io.run.shape.num_block_slots;
        while (final_free < slots &&
               io.load_relaxed(io.run.regions.block_free, final_free) == expected(final_free, final_blocks)) {
            ++final_free;
        }
        if (final_notifies && final_reduces && final_ready && final_free == slots) {
            io.acquire_barrier();
            return true;
        }
        return false;
    }

    __aicore__ void scan_errors() {
        if (workers > 1u && io.uses_aggregated_stop()) {
            if (io.private_load_relaxed(p.any_error) != io.run.epoch) return;
            io.acquire_barrier();
        }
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
    }

    // Retirement follows the MTE window fence and the block's data QP goal.
    __aicore__ void write_ack_relaxed(uint32_t b) {
        const uint32_t slots = io.run.shape.num_block_slots;
        io.private_store_relaxed(p.send_done(block_slot(b, slots), id, g), block_gen(b, slots));
    }
    __aicore__ bool acknowledge(uint32_t b) {
        if (worker_stopped(StopSite::ack)) return false;
        rows_since_stop = 0;
        io.release_barrier();
        write_ack_relaxed(b);
        return true;
    }

    __aicore__ bool retire(bool step_stop_clean = false) {
        if (!pending_count || !io.completed(pending[head].goal)) return true;
        if (step_stop_clean ? io.local_stopped() : worker_stopped(StopSite::ack)) return false;
        rows_since_stop = 0;
        io.release_barrier();
        while (pending_count && io.completed(pending[head].goal)) {
            write_ack_relaxed(pending[head].block);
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

    __aicore__ void advance_next_block() {
        ++next_block;
        ooo_mask[0] = (ooo_mask[0] >> 1u) | (ooo_mask[1] << 63u);
        ooo_mask[1] >>= 1u;
        while (ooo_mask[0] & 1u) {
            ++next_block;
            ooo_mask[0] = (ooo_mask[0] >> 1u) | (ooo_mask[1] << 63u);
            ooo_mask[1] >>= 1u;
        }
    }

    __aicore__ void mark_submitted(uint32_t b) {
        ++submitted;
        if (b >= high_water) high_water = b + 1u;
        if (b == next_block) {
            advance_next_block();
        } else if (b > next_block && b - next_block < kOooWindow) {
            const uint32_t d = b - next_block;
            ooo_mask[d >> 6u] |= uint64_t{1} << (d & 63u);
        }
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
            const uint32_t ack = io.private_load_relaxed(p.send_done(s, id, g));
            if (preferred && (ack >= wanted || in_flight(next_block))) {
                advance_next_block();
                return;
            }
            if (!preferred) {
                if (ack == kNone) return;
                wanted = ack + 1u;
            }
        }
        const uint32_t ready = io.load_relaxed(io.run.regions.plan_ready, s);
        if (ready < wanted) return;
        if (ready != wanted) {
            fail(ErrorCode::kGenerationError, ObjectKind::kLogicalBlock, s, wanted, ready);
            return;
        }
        const uint64_t b = uint64_t{ready - 1u} * slots + s;
        if (!preferred && (b < next_block || in_flight(static_cast<uint32_t>(b)))) return;
        const uint32_t done = io.load_relaxed(io.run.regions.g_done, s);
        if (done > ready) {
            fail(ErrorCode::kGenerationError, ObjectKind::kLogicalBlock, s, ready, done);
            return;
        }
        if (done != ready) return;
        io.acquire_barrier();
        const auto block = io.block(s);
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

    __aicore__ bool needs_window_drain() const {
        if (d_ended) {
            return total_blocks > io.run.shape.num_block_slots || total_blocks > kPendingBlocks;
        }
        const uint32_t slots = io.run.shape.num_block_slots;
        // Before DEnd, no block can wrap slot 0 until D reaches the final slot
        // (slots - 1) of generation 1. Keeping window-drain off while plan_ready
        // at slots - 1 is still 0 avoids unnecessary 4-block MTE stalls in
        // 5-pool streaming where B > nblocks (e.g., B=68, nblocks=48).
        return high_water >= slots || pending_count + kRowBatchBlocks >= kPendingBlocks ||
               io.load_relaxed(io.run.regions.plan_ready, slots - 1u) != 0u;
    }

    // In-order batch probe: amortize acquire_barrier(), parallel SIMT signal +
    // BlockDesc reads, and prepare_rows() MTE2 fence across up to
    // kRowBatchBlocks consecutive ready blocks that fit in the UB row cache
    // (e.g., 12 x 320 B = 3840 B <= 3968 B on EP32 8-Send).
    __aicore__ uint32_t probe_batch(uint32_t slots, uint32_t limit, uint32_t max_blocks,
                                    PreparedBlock* out) {
        const auto& shape = io.run.shape;
        if (next_block >= limit) return 0;
        if (max_blocks > kRowBatchBlocks) max_blocks = kRowBatchBlocks;
        if (max_blocks > slots) max_blocks = slots;
        if (limit != kNone && limit - next_block < max_blocks) max_blocks = limit - next_block;
        if (!max_blocks) return 0;

        const uint32_t first_slot = block_slot(next_block, slots);
        uint32_t ready_vals[kRowBatchBlocks]{};
        uint32_t done_vals[kRowBatchBlocks]{};
        const bool fast_ready = io.probe_ready_batch(first_slot, slots, max_blocks, ready_vals, done_vals);

        uint32_t ready_slots[kRowBatchBlocks]{};
        uint32_t ready_count = 0;
        for (uint32_t k = 0; k < max_blocks; ++k) {
            const uint32_t b = next_block + k;
            const uint32_t s = block_slot(b, slots);
            const uint32_t wanted = block_gen(b, slots);
            const uint32_t ready = fast_ready ? ready_vals[k] : io.load_relaxed(io.run.regions.plan_ready, s);
            if (ready < wanted) break;
            if (ready != wanted) {
                fail(ErrorCode::kGenerationError, ObjectKind::kLogicalBlock, s, wanted, ready);
                return 0;
            }
            const uint32_t done = fast_ready ? done_vals[k] : io.load_relaxed(io.run.regions.g_done, s);
            if (done > ready) {
                fail(ErrorCode::kGenerationError, ObjectKind::kLogicalBlock, s, ready, done);
                return 0;
            }
            if (done != ready) break;
            ready_slots[ready_count++] = s;
        }
        if (!ready_count) return 0;
        io.acquire_barrier();
        const bool fast_descs = io.prepare_blocks_batch(first_slot, slots, ready_count);
        uint32_t count = 0, ub_used = 0;
        for (uint32_t k = 0; k < ready_count; ++k) {
            const uint32_t b = next_block + k;
            const uint32_t s = ready_slots[k];
            const auto block = fast_descs ? io.block_cached(k) : io.block(s);
            if (b >= kNone || block.epoch != io.run.epoch || block.b != b || block.kind > 1u ||
                !block.valid || block.valid > kBlockM ||
                (block.kind == 0u ? block.expert >= shape.local_experts() :
                    (!shape.num_shared_experts || block.expert != kNone ||
                     uint64_t{block.first} + block.valid > shape.num_tokens))) {
                fail(ErrorCode::kInvalidParamOrRoute, ObjectKind::kLogicalBlock, s, block_gen(b, slots), block.b);
                return 0;
            }
            const auto segment = partition(block.valid, block.b, id, g.send);
            const uint32_t stride = ((segment.end - segment.begin) * sizeof(RowDesc) + 31u) & ~31u;
            if (count && ub_used + stride > kRowCacheBytes) break;
            out[count++] = {block.b, s, segment.begin, segment.end, block.kind, ub_used};
            ub_used += stride;
        }
        return count;
    }

    // Out-of-order SIMT batch probe (5-pool streaming fast path): when
    // next_block is stalled behind an earlier expert/wave (e.g., deferred
    // Shared GMM2 at b=0..7 on B=68), scan up to kOooWindow (128) logical
    // blocks in 1 SIMT warp, gather up to kRowBatchBlocks ready blocks, and
    // load their BlockDescs in parallel so OOO blocks stay on the 192T SIMT
    // VF + single-doorbell + deferred-MTE path.
    __aicore__ uint32_t probe_ooo_batch(uint32_t slots, uint32_t limit, uint32_t max_blocks,
                                        PreparedBlock* out, bool& probed_clean) {
        probed_clean = false;
        const auto& shape = io.run.shape;
        if (!io.supports_simt_batch() || next_block >= limit || !max_blocks ||
            high_water > next_block + kOooWindow) return 0;
        if (max_blocks > kRowBatchBlocks) max_blocks = kRowBatchBlocks;
        uint32_t window = slots < kOooWindow ? slots : kOooWindow;
        if (limit != kNone && limit - next_block < window) window = limit - next_block;
        if (!window) return 0;

        uint64_t ready_mask[2]{};
        bool any_bad = false;
        if (!io.probe_ooo_ready(block_slot(next_block, slots), slots, window,
                                block_gen(next_block, slots), ooo_mask, ready_mask, any_bad)) {
            return 0;
        }
        if (any_bad) return 0;
        probed_clean = true;
        if (!(ready_mask[0] | ready_mask[1])) return 0;

        uint32_t ready_blocks[kRowBatchBlocks]{};
        uint32_t ready_slots[kRowBatchBlocks]{};
        uint32_t ready_count = 0u;
        for (uint32_t w = 0u; w < 2u && ready_count < max_blocks; ++w) {
            const uint64_t m = ready_mask[w];
            if (!m) continue;
            const uint32_t base = w << 6u;
            for (uint32_t bit = 0u; bit < 64u && base + bit < window && ready_count < max_blocks; ++bit) {
                if (!(m & (uint64_t{1} << bit))) continue;
                const uint32_t b = next_block + base + bit;
                ready_blocks[ready_count] = b;
                ready_slots[ready_count] = block_slot(b, slots);
                ++ready_count;
            }
        }
        if (!ready_count) return 0;
        io.acquire_barrier();
        const bool fast_descs = io.prepare_blocks_list(ready_slots, ready_count);
        uint32_t count = 0u, ub_used = 0u;
        for (uint32_t k = 0u; k < ready_count; ++k) {
            const uint32_t b = ready_blocks[k];
            const uint32_t s = ready_slots[k];
            const auto block = fast_descs ? io.block_cached(k) : io.block(s);
            if (b >= kNone || block.epoch != io.run.epoch || block.b != b || block.kind > 1u ||
                !block.valid || block.valid > kBlockM ||
                (block.kind == 0u ? block.expert >= shape.local_experts() :
                    (!shape.num_shared_experts || block.expert != kNone ||
                     uint64_t{block.first} + block.valid > shape.num_tokens))) {
                fail(ErrorCode::kInvalidParamOrRoute, ObjectKind::kLogicalBlock, s, block_gen(b, slots), block.b);
                return 0;
            }
            const auto segment = partition(block.valid, block.b, id, g.send);
            const uint32_t stride = ((segment.end - segment.begin) * sizeof(RowDesc) + 31u) & ~31u;
            if (count && ub_used + stride > kRowCacheBytes) break;
            out[count++] = {block.b, s, segment.begin, segment.end, block.kind, ub_used};
            ub_used += stride;
        }
        return count;
    }

    // False ends this burst on backpressure, a stop indication or an error.
    __aicore__ bool transfer(bool rows_prepared = false) {
        const auto& shape = io.run.shape;
        auto& task = push;
        const uint32_t s = block_slot(task.block, shape.num_block_slots);
        const uint32_t first_unsent = task.next;
        const bool shared = task.kind != 0u;
        const uint32_t num_ranks = shape.num_ranks;
        const uint32_t self_rank = shape.rank;
        const uint32_t max_tokens = shape.num_max_tokens_per_rank;
        const uint32_t num_tokens = shape.num_tokens;
        const uint32_t num_topk = shape.num_topk;
        const uint64_t max_return_id = uint64_t{num_topk} * max_tokens;
        // Resume only the unsent suffix. CQ-only retries and empty owners must
        // not touch Row.
        if (!rows_prepared && first_unsent < task.end) {
            io.prepare_rows(s, first_unsent, task.end);
        }
        while (task.next < task.end) {
            if (rows_since_stop >= kFullStopInterval) {
                rows_since_stop = 0;
                if (worker_stopped(StopSite::segment)) break;
            } else if ((task.next - first_unsent) % kLocalStopInterval == 0u) {
                if (io.local_stopped()) break;
            }
            const auto row = io.row(s, task.next);
            const bool bad_route = row.src_rank >= num_ranks || row.token >= max_tokens ||
                (row.src_rank == self_rank && row.token >= num_tokens) ||
                (shared ? (row.src_rank != self_rank || row.topk_pos != kNone || row.return_id != kNone) :
                    (row.topk_pos >= num_topk || row.return_id >= max_return_id));
            if (bad_route) {
                fail(ErrorCode::kInvalidParamOrRoute, ObjectKind::kReturnSlot, row.return_id,
                     max_tokens, row.token);
                break;
            }
            uint64_t completion = 0;
            if (io.send(s, task.next, row, shared, completion)) {
                ++task.next;
                ++rows_since_stop;
                if (completion > task.completion) task.completion = completion;
                // Ramp-up: ring the initial URMA doorbell as soon as kFirstWqeBatch
                // WQEs are staged without adding a second pass over the block.
                if (!first_data_flushed && io.staged_data() >= kFirstWqeBatch) {
                    io.flush_data(kFirstWqeBatch);
                    first_data_flushed = true;
                }
            } else break;
        }
        if (io.transport_error())
            fail(ErrorCode::kTransportFailure, ObjectKind::kCommQueue, id, 0, io.transport_error());
        if (failed || task.next != task.end) return false;

        const uint32_t b = task.block;
        // Queue even MTE-only owners while a window holds live stages.
        if (io.mte_idle() && io.completed(task.completion)) {
            if (!acknowledge(b)) return false;
        } else {
            pending[(head + pending_count) % kPendingBlocks] = {task.completion, b};
            ++pending_count;
        }
        io.submitted_block(b != next_block, pending_count);
        mark_submitted(b);
        task.active = false;
        // Reclaim completed CQEs periodically without stalling MTE when no
        // slot reuse is needed (every 2*kPollEveryBlocks to match WQE64 cadence).
        // Full MTE window drain + retire runs only when ring reuse requires it.
        const bool window = needs_window_drain();
        const uint32_t poll_stride = window ? kPollEveryBlocks : 2u * kPollEveryBlocks;
        if (pending_count && submitted % poll_stride == 0u) {
            if (window && !io.mte_idle()) io.drain_mte(DrainReason::window);
            io.poll_data();
            if (io.transport_error()) {
                fail(ErrorCode::kTransportFailure, ObjectKind::kCommQueue, id, 0, io.transport_error());
                return false;
            }
            return window ? retire() : true;
        }
        return true;
    }

    __aicore__ void advance_push() {
        if (!retire()) return;
        const uint32_t slots = io.run.shape.num_block_slots;
        const bool ended = check_d_end();
        const uint32_t limit = ended ? total_blocks : kNone;
        if (ended && high_water > limit) {
            fail(ErrorCode::kGenerationError, ObjectKind::kLogicalBlock, id, limit, high_water);
            return;
        }
        const auto reason = push_burst(slots, limit);
        const bool live = !io.mte_idle();
        if (live) io.drain_mte(reason);
        if (reason == DrainReason::abort) return;
        io.flush_data(reason == DrainReason::wait ? 4u : 1u);
        if (live || reason == DrainReason::tail) retire();
    }

    __aicore__ DrainReason interruption() {
        return failed || worker_stopped(StopSite::step) ? DrainReason::abort : DrainReason::pressure;
    }

    __aicore__ DrainReason push_burst(uint32_t slots, uint32_t limit) {
        // Return to CQ/Abort service after a bounded burst, on backpressure,
        // or when the queue of outstanding completion goals is full.
        for (uint32_t i = 0; i < kPendingBlocks && pending_count < kPendingBlocks &&
             submitted < limit && !failed; ) {
            const uint32_t before = next_block;
            if (!push.active && (next_block >= high_water || io.supports_simt_batch())) {
                uint32_t budget = kPendingBlocks - i;
                if (kPendingBlocks - pending_count < budget) budget = kPendingBlocks - pending_count;
                if (limit - submitted < budget) budget = limit - submitted;
                const bool window = needs_window_drain();
                if (window) {
                    const uint32_t to_window = kPollEveryBlocks - (submitted % kPollEveryBlocks);
                    if (to_window < budget) budget = to_window;
                }
                // Ramp-up: launch the first 2 blocks immediately via SIMT VF
                // (one doorbell) without waiting for a full 12-block batch.
                // Scalar adapters keep single-block ramp-up for kFirstWqeBatch.
                if (!first_data_flushed && submitted < 2u) {
                    const uint32_t ramp = io.supports_simt_batch() ? kRampUpBlocks : 1u;
                    if (budget > ramp) budget = ramp;
                }
                PreparedBlock batch[kRowBatchBlocks];
                uint32_t count = 0u;
                bool ooo_clean = false;
                if (next_block >= high_water) {
                    // When SIMT OOO is available, peek g_done[next_block] in 1
                    // scalar load so 5-pool streaming misses jump directly into
                    // probe_ooo_batch() without wasting a 12-slot vf_probe_ready.
                    const bool head_ready = !io.supports_simt_batch() ||
                        io.load_relaxed(io.run.regions.g_done, block_slot(next_block, slots)) ==
                            block_gen(next_block, slots);
                    if (head_ready) {
                        count = probe_batch(slots, limit, budget, batch);
                    }
                }
                if (!failed && !count && io.supports_simt_batch()) {
                    count = probe_ooo_batch(slots, limit, budget, batch, ooo_clean);
                }
                if (failed) return interruption();
                if (count) {
                    if (io.supports_simt_batch()) {
                        if (rows_since_stop >= kFullStopInterval) {
                            rows_since_stop = 0;
                            if (worker_stopped(StopSite::segment)) return interruption();
                        } else if (io.local_stopped()) {
                            return interruption();
                        }
                    }
                    io.prepare_rows_batch(batch, count);
                    if (io.supports_simt_batch() && !failed) {
                        uint64_t block_goals[kRowBatchBlocks]{};
                        io.begin_slot();
                        const bool batched = io.send_prepared_batch(batch, count, block_goals, !window);
                        io.end_slot();
                        if (batched) {
                            if (io.transport_error()) {
                                fail(ErrorCode::kTransportFailure, ObjectKind::kCommQueue, id, 0,
                                     io.transport_error());
                                return interruption();
                            }
                            uint32_t total_rows = 0u;
                            for (uint32_t k = 0; k < count; ++k) {
                                const auto& item = batch[k];
                                total_rows += item.end - item.begin;
                                const uint64_t goal = block_goals[k];
                                if (goal) first_data_flushed = true;
                                const uint32_t b = item.block;
                                if (io.mte_idle() && io.completed(goal)) {
                                    if (!acknowledge(b)) return interruption();
                                } else {
                                    pending[(head + pending_count) % kPendingBlocks] = {goal, b};
                                    ++pending_count;
                                }
                                io.submitted_block(b != next_block, pending_count);
                                mark_submitted(b);
                            }
                            rows_since_stop += total_rows;
                            if (pending_count && (!window || submitted % kPollEveryBlocks == 0u)) {
                                if (window && !io.mte_idle()) io.drain_mte(DrainReason::window);
                                io.poll_data();
                                if (io.transport_error()) {
                                    fail(ErrorCode::kTransportFailure, ObjectKind::kCommQueue, id, 0,
                                         io.transport_error());
                                    return interruption();
                                }
                                if (window && !retire()) return interruption();
                            }
                            i += count;
                            probe_offset = 1u;
                            continue;
                        }
                    }
                    for (uint32_t k = 0; k < count; ++k) {
                        const auto& item = batch[k];
                        io.begin_slot();
                        push = {item.block, item.begin, item.end, item.kind, 0u, true};
                        if (item.begin < item.end) io.select_rows(item.slot, item.begin, item.end, item.ub_offset);
                        const bool proceed = transfer(true);
                        io.end_slot();
                        if (failed || !proceed) return interruption();
                    }
                    i += count;
                    probe_offset = 1u;
                    continue;
                }
                // Count a stalled probe for slot_scan_count accounting.
                io.begin_slot();
                io.end_slot();
                // When the 64-slot SIMT OOO scan confirmed zero ready blocks and
                // no blocks exist beyond the 64-slot horizon, return wait
                // immediately instead of falling into scalar kLookahead scans.
                if (ooo_clean) {
                    const uint32_t rem = limit != kNone ? (limit - next_block) : slots;
                    const bool all_covered = rem <= kOooWindow || slots <= kOooWindow ||
                        io.load_relaxed(io.run.regions.plan_ready,
                                        block_slot(next_block + kOooWindow, slots)) == 0u;
                    if (all_covered) {
                        if (!io.mte_idle()) {
                            io.drain_mte(DrainReason::wait);
                            if (!retire()) return DrainReason::abort;
                        }
                        io.flush_data(4u);
                        return DrainReason::wait;
                    }
                }
            } else {
                io.begin_slot();
                if (!push.active) probe(block_slot(next_block, slots), true);
                const bool proceed = !push.active || transfer(false);
                io.end_slot();
                if (failed || !proceed) return interruption();
                ++i;
                if (before != next_block) { probe_offset = 1u; continue; }
            }
            // Don't hold an MTE reference across a stalled preferred slot.
            if (!io.mte_idle()) {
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
                const bool bypass_ok = !push.active || transfer(false);
                io.end_slot();
                if (failed || !bypass_ok) return interruption();
            }
            if (submitted < limit && pending_count < kPendingBlocks) return DrainReason::wait;
            break;
        }
        return submitted == limit ? DrainReason::tail : DrainReason::pressure;
    }

    __aicore__ bool release(uint32_t s, bool& stop_checked) {
        const uint32_t freed = io.load_relaxed(io.run.regions.block_free, s);
        const uint32_t wanted = freed + 1u;
        if (!wanted || io.load_relaxed(io.run.regions.g_done, s) != wanted) return true;
        for (uint32_t i = 0; i < g.send; ++i)
            if (io.private_load_relaxed(p.send_done(s, i, g)) != wanted) return true;
        io.acquire_barrier();
        if (!stop_checked) {
            if (worker_stopped(StopSite::free_slot)) return false;
            rows_since_stop = 0;
            stop_checked = true;
        }
        io.store(io.run.regions.block_free, s, wanted);
        return true;
    }

    __aicore__ void release_owned_slots(uint32_t slots, bool& stop_checked) {
        if (releases_done || id >= slots) return;
        if (data_done && !all_data_done) {
            all_data_done = collect_private(p.data_done, g.send, data_done_hits);
        }
        if (data_done && all_data_done) {
            // Once all senders have published DataDone (with release barrier),
            // every slot's final generation is guaranteed retired across all
            // senders; skip 8x send_done & g_done scalar reads per slot.
            const uint32_t blocks = d_ended ? total_blocks : io.nblocks();
            bool stopped = false;
            for (uint32_t s = id; s < slots; s += g.send) {
                const uint32_t exp = expected(s, blocks);
                if (io.load_relaxed(io.run.regions.block_free, s) != exp) {
                    if (!stop_checked) {
                        if (worker_stopped(StopSite::free_slot)) { stopped = true; break; }
                        rows_since_stop = 0;
                        stop_checked = true;
                    }
                    io.store(io.run.regions.block_free, s, exp);
                }
            }
            if (!stopped) releases_done = true;
            return;
        }
        const uint32_t owned = 1u + (slots - 1u - id) / g.send;
        const uint32_t limit = data_done ? owned : (owned < kLookahead ? owned : kLookahead);
        for (uint32_t j = 0; j < limit; ++j) {
            if (!release(id + release_cursor * g.send, stop_checked)) break;
            if (++release_cursor == owned) release_cursor = 0;
        }
    }

    __aicore__ void send_finish(bool step_stop_clean = false) {
        if (!data_done) {
            if (!check_d_end()) return;
            const uint32_t blocks = total_blocks;
            // Exactly one submission per (slot,generation). All submitted
            // block IDs must be in [0,blocks) before using the count as proof.
            if (high_water > blocks || (push.active && push.block >= blocks)) {
                fail(ErrorCode::kGenerationError, ObjectKind::kLogicalBlock, id, blocks, high_water);
                return;
            }
            if (submitted != blocks || pending_count || push.active || !io.drained() ||
                (step_stop_clean ? io.local_stopped() : worker_stopped(StopSite::notify))) return;
            io.private_store(p.data_done + id, io.run.epoch);
            data_done = true;
        }
        if (is_sentinel_reduce()) {
            // In sentinel mode, receivers detect arrival directly from 512B-tail
            // 2B in-place sentinels, so skip the 64-peer Ready URMA broadcast.
            ready_posted = true;
            if (!notified && io.drained() && !io.transport_error() &&
                !(step_stop_clean ? io.local_stopped() : worker_stopped(StopSite::notify))) {
                io.private_store(p.notify_done + id, io.run.epoch);
                notified = true;
                // Stage 15D/15J: When this Send worker owns 0 Reduce tokens
                // (standalone, 15J-B PRE_GEND=1, or small T <= extra), publish
                // dummy ReduceDone right alongside NotifyDone so S1..S7 never
                // straggle past C_data_done. In 15J-A (PRE_GEND=0) 5-pool mode,
                // S1..S7 collaborate on tail tokens after C_data_done.
                const bool collab_5pool = !DEEP_GEMM_COMBINE_SENTINEL_PRE_GEND &&
                                          (io.load_relaxed(io.run.regions.w_end) == io.run.epoch);
                const bool skip_collab_reduce =
                    sentinel_reduce_range(id, workers, io.run.shape.num_tokens, collab_5pool, io.run.flags).count() == 0u;
                if (id > 0u && skip_collab_reduce && !reduced) {
                    io.private_store(p.reduce_done + reduce_id, io.run.epoch);
                    reduced = true;
                }
            }
            return;
        }
        if (!all_data_done) {
            bool done = collect_private(p.data_done, g.send, data_done_hits);
            for (uint32_t spin = 0u; !done && spin < 16u && !io.local_stopped(); ++spin) {
                done = collect_private(p.data_done, g.send, data_done_hits);
            }
            if (!done) return;
            all_data_done = true;
#ifdef DEEP_GEMM_COMBINE_D7
            io.mark_all_data_done();
#endif
        }
        const bool split_notify = io.uses_urma_first();
        if (next_peer < io.run.shape.num_ranks) {
            if (step_stop_clean ? io.local_stopped() : worker_stopped(StopSite::notify)) return;
            const uint32_t first = next_peer;
            bool posted_any = false;
            if (split_notify && !notify_local_pass) {
                uint32_t sent = 0;
                while (sent < kNotifyBurst && next_peer < io.run.shape.num_ranks) {
                    if (io.is_mte_peer(next_peer)) {
                        next_peer += g.send;
                        continue;
                    }
                    if (io.local_stopped() || !io.notify(next_peer, false)) break;
                    next_peer += g.send;
                    ++sent;
                }
                if (sent) { io.flush_ready(); posted_any = true; }
                if (next_peer >= io.run.shape.num_ranks) {
                    notify_local_pass = true;
                    next_peer = id;
                }
            }
            if (!split_notify || notify_local_pass) {
                uint32_t sent = 0;
                while (sent < kNotifyBurst && next_peer < io.run.shape.num_ranks) {
                    if (split_notify && !io.is_mte_peer(next_peer)) {
                        next_peer += g.send;
                        continue;
                    }
                    if (io.local_stopped() || !io.notify(next_peer, false)) break;
                    next_peer += g.send;
                    ++sent;
                }
                if (sent) posted_any = true;
                if (!split_notify && first != next_peer) io.flush_ready();
            }
            if (posted_any) step_stop_clean = false;
        }
        const bool all_peers_notified = next_peer >= io.run.shape.num_ranks &&
                                        (!split_notify || notify_local_pass);
        if (all_peers_notified) ready_posted = true;
        if (all_peers_notified && !notified && io.drained() &&
            !io.transport_error() &&
            !(step_stop_clean ? io.local_stopped() : worker_stopped(StopSite::notify))) {
            io.private_store(p.notify_done + id, io.run.epoch);
            notified = true;
        }
    }

    __aicore__ void finish_releases() {
        if (!data_done || releases_done) return;
        const uint32_t blocks = d_ended ? total_blocks : io.nblocks();
        for (uint32_t s = id; s < io.run.shape.num_block_slots; s += g.send)
            if (io.load_relaxed(io.run.regions.block_free, s) != expected(s, blocks)) return;
        io.acquire_barrier();
        releases_done = true;
    }

    // Plans follow this worker's strided token order. The cache is written
    // only while waiting for RankReady, then consumed once across R1 batches.
    uint32_t planned = 0, plan_cursor = 0;
    bool prefetch_primed = false;
    uint32_t prefetch_stage = 0;
    TokenPlan prefetched_plan{};

    // Stage 15B/15C: Dual-bank 512B-tail 2B in-place sentinel streaming Reduce state.
    struct SentinelItem {
        uint32_t token;
        uint32_t count;
        uint32_t ids[6];
        uint8_t probed;
    };
    SentinelItem sentinel_pending[kSentinelPendingWindow]{};
    uint64_t sentinel_pending_mask = 0u;
    uint64_t sentinel_routed_done_mask = 0u;
    uint32_t sentinel_cursor = 0u;
    uint32_t sentinel_remaining = 0u;
    uint32_t sentinel_scan_cursor = 0u;
    uint32_t sentinel_stage = 0u;
    uint32_t sentinel_streak = 0u;
    bool sentinel_initialized = false;
    bool sentinel_any_launched = false;

    template <class IdPtr>
    __aicore__ bool resolve_token(uint32_t token, IdPtr ids, uint32_t& count) {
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

    __aicore__ void prepare_plans() {
        // next_token stays at the first owned token until the gate opens.
        uint64_t token = next_token + uint64_t{planned} * tokens.stride;
        for (uint32_t i = 0; i < kPlansPerPoll && planned < kPlanCapacity &&
             token < tokens.end; ++i, token += tokens.stride) {
            if (io.local_stopped(true)) return;
            auto* dst = io.plan_cache() + planned;
            uint32_t count = 0;
            if (!resolve_token(static_cast<uint32_t>(token), dst->ids, count)) return;
            dst->count = count;
            ++planned;
        }
    }

    __aicore__ bool prepare_contiguous_plans() {
        if (planned >= kPlanCapacity || next_token + planned >= tokens.end) return true;
        const uint32_t remaining = tokens.end - (next_token + planned);
        const uint32_t space = kPlanCapacity - planned;
        const uint32_t batch = remaining < space ? remaining : space;
        if (io.local_stopped(true)) return false;
        const uint32_t start_token = next_token + planned;
        io.prepare_token_meta(start_token, batch);
        const auto& shape = io.run.shape;
        bool ok = true;
        for (uint32_t i = 0; i < batch; ++i) {
            if (i % kReduceLocalStopInterval == 0u && io.local_stopped(true)) { ok = false; break; }
            const uint32_t token = start_token + i;
            const uint32_t mask = io.expect_cached(i);
            if (shape.num_topk < 32u && mask >> shape.num_topk) {
                fail(ErrorCode::kInvalidParamOrRoute, ObjectKind::kReturnSlot, token, 0, mask);
                ok = false; break;
            }
            auto* dst = io.plan_cache() + planned + i;
            uint32_t count = 0;
            for (uint32_t k = 0; k < shape.num_topk; ++k) {
                if (!(mask & (uint32_t{1} << k))) continue;
                const uint32_t u = io.mapping_cached(i, k);
                if (u >= uint64_t{shape.num_topk} * shape.num_max_tokens_per_rank) {
                    fail(ErrorCode::kInvalidParamOrRoute, ObjectKind::kReturnSlot, token, 0, u);
                    ok = false; break;
                }
                dst->ids[count++] = u;
            }
            if (!ok) break;
            dst->count = count;
        }
        io.finish_token_meta();
        if (!ok) return false;
        planned += batch;
        return true;
    }

    __aicore__ bool take_plan(uint32_t token, TokenPlan& plan) {
        if (plan_cursor == planned) return resolve_token(token, plan.ids, plan.count);
        const auto* src = io.plan_cache() + plan_cursor++;
        plan.count = src->count;
        for (uint32_t i = 0; i < plan.count; ++i) plan.ids[i] = src->ids[i];
        return true;
    }

    __aicore__ bool reduce_pipelined() {
        // Keep the 2-stage MTE2/V double buffer primed continuously across
        // kReduceTokensPerStep boundaries. Stop/Abort paths drain any unused
        // prefetched stage via io.finish_reduce().
        static_assert(kReduceTokensPerStep % 2u == 0u);
        for (uint32_t i = 0; i < kReduceTokensPerStep && next_token < tokens.end; ++i) {
            if (i % kReduceLocalStopInterval == 0u && io.local_stopped(true)) return false;
            if (!prefetch_primed) {
                if (!take_plan(next_token, prefetched_plan)) return false;
                prefetch_stage = 0u;
                io.prefetch(prefetch_stage, next_token, prefetched_plan.ids, prefetched_plan.count);
                prefetch_primed = true;
            }
            const TokenPlan current = prefetched_plan;
            const uint32_t stage = prefetch_stage;
            const uint64_t next = uint64_t{next_token} + tokens.stride;
            if (next < tokens.end) {
                const auto token = static_cast<uint32_t>(next);
                if (!take_plan(token, prefetched_plan)) return false;
                prefetch_stage = stage ^ 1u;
                io.prefetch(prefetch_stage, token, prefetched_plan.ids, prefetched_plan.count);
            } else {
                prefetch_primed = false;
            }
            if (!io.reduce(next_token, current.ids, current.count)) return false;
            next_token += tokens.stride;
        }
        return true;
    }

    __aicore__ bool is_sentinel_reduce() const {
        return io.uses_sentinel_reduce();
    }

    __aicore__ bool is_reduce_pipeline() const {
        const auto& run = io.run;
        return workers > 1u && run.shape.hidden == 5120u && run.shape.num_topk == 6u &&
            !run.output_is_fp32 && !run.enable_rms_norm &&
            ub_plan(run.shape, false, false).q == run.shape.hidden;
    }

    __aicore__ bool should_prebuild_plans() const {
        // With shared experts (5-pool default F>=1), pre-building TokenPlans
        // before all_ready() competes with concurrent W/G/S HBM/L2 traffic and
        // lifts G_end (+4.5 us in Stage 14F ablation). Keep 2-stage MTE2/V
        // prefetch enabled after all_ready(), but skip pre-all_ready() prebuild.
        return !is_sentinel_reduce() && is_reduce_pipeline() && !io.run.shape.num_shared_experts;
    }

    __aicore__ uint32_t first_set_bit(uint64_t mask) const {
        uint32_t idx = 0u;
        while ((mask & 1ull) == 0ull) { mask >>= 1u; ++idx; }
        return idx;
    }

    __aicore__ bool defer_sentinel_item(const SentinelItem& item) {
        const uint64_t free_bits = ~sentinel_pending_mask;
        if (!free_bits) return false;
        const uint32_t idx = first_set_bit(free_bits);
        sentinel_pending[idx] = item;
        sentinel_pending_mask |= uint64_t{1} << idx;
        return true;
    }

    __aicore__ bool fill_sentinel_pending_batch() {
        if (sentinel_cursor >= tokens.end || ~sentinel_pending_mask == 0ull) return true;
        if (sentinel_any_launched) {
            io.finish_reduce();
            sentinel_stage = 0u;
            sentinel_any_launched = false;
        }
        const auto& shape = io.run.shape;
        while (sentinel_cursor < tokens.end && ~sentinel_pending_mask != 0ull) {
            if (io.local_stopped(true)) return false;
            const uint32_t chunk_begin = sentinel_cursor;
            const uint32_t avail = tokens.end - chunk_begin;
            const uint32_t chunk_len = avail < kSentinelMetaChunk ? avail : kSentinelMetaChunk;
            const uint32_t chunk_end = chunk_begin + chunk_len;
            io.prepare_token_meta(chunk_begin, chunk_len);
            bool ok = true;
            while (sentinel_cursor < chunk_end && ~sentinel_pending_mask != 0ull) {
                const uint32_t local_i = sentinel_cursor - chunk_begin;
                const uint32_t mask = io.expect_cached(local_i);
                if (shape.num_topk < 32u && mask >> shape.num_topk) {
                    fail(ErrorCode::kInvalidParamOrRoute, ObjectKind::kReturnSlot, sentinel_cursor, 0, mask);
                    ok = false;
                    break;
                }
                SentinelItem item{};
                item.token = sentinel_cursor;
                item.probed = 0u;
                uint32_t cnt = 0u;
                for (uint32_t k = 0u; k < shape.num_topk; ++k) {
                    if (!(mask & (uint32_t{1} << k))) continue;
                    const uint32_t u = io.mapping_cached(local_i, k);
                    if (u >= uint64_t{shape.num_topk} * shape.num_max_tokens_per_rank) {
                        fail(ErrorCode::kInvalidParamOrRoute, ObjectKind::kReturnSlot, sentinel_cursor, 0, u);
                        ok = false;
                        break;
                    }
                    item.ids[cnt++] = u;
                }
                if (!ok) break;
                item.count = cnt;
                defer_sentinel_item(item);
                sentinel_cursor += tokens.stride;
            }
            io.finish_token_meta();
            if (!ok) return false;
        }
        return true;
    }

    __aicore__ void run_sentinel_batch(const uint32_t* pending_idx, uint32_t count) {
        if (!count) return;
        sentinel_any_launched = true;
        const auto& first = sentinel_pending[pending_idx[0]];
        io.prefetch(sentinel_stage, first.token, first.ids, first.count);
        bool has_prev = false;
        uint32_t prev_out = 0u;
        uint32_t prev_idx = 0u;
        for (uint32_t i = 0u; i < count; ++i) {
            const uint32_t cur_idx = pending_idx[i];
            const auto& cur = sentinel_pending[cur_idx];
            const uint32_t cur_stage = sentinel_stage;
            if (i + 1u < count) {
                const auto& next = sentinel_pending[pending_idx[i + 1u]];
                io.prefetch(cur_stage ^ 1u, next.token, next.ids, next.count);
            }
            const uint32_t out = io.reduce_sentinel_launch(cur.token, cur.ids, cur.count);
            sentinel_stage = cur_stage ^ 1u;
            if (has_prev) {
                const auto& prev = sentinel_pending[prev_idx];
                const bool hit = io.reduce_sentinel_commit(prev.token, prev_out);
                if (hit) {
                    sentinel_pending_mask &= ~(uint64_t{1} << prev_idx);
                    --sentinel_remaining;
                    ++sentinel_streak;
                } else {
                    sentinel_streak = 0u;
                }
            }
            prev_out = out;
            prev_idx = cur_idx;
            has_prev = (out != kNone);
        }
        if (has_prev) {
            const auto& prev = sentinel_pending[prev_idx];
            const bool hit = io.reduce_sentinel_commit(prev.token, prev_out);
            if (hit) {
                sentinel_pending_mask &= ~(uint64_t{1} << prev_idx);
                --sentinel_remaining;
                ++sentinel_streak;
            } else {
                sentinel_streak = 0u;
            }
        }
    }

    __aicore__ void run_sentinel_routed_batch(const uint32_t* pending_idx, uint32_t count) {
        if (!count) return;
        sentinel_any_launched = true;
        const auto& first = sentinel_pending[pending_idx[0]];
        io.prefetch_routed(sentinel_stage, first.ids, first.count);
        bool has_prev = false;
        uint32_t prev_out = 0u;
        uint32_t prev_idx = 0u;
        bool any_committed = false;
        for (uint32_t i = 0u; i < count; ++i) {
            const uint32_t cur_idx = pending_idx[i];
            const auto& cur = sentinel_pending[cur_idx];
            const uint32_t cur_stage = sentinel_stage;
            if (i + 1u < count) {
                const auto& next = sentinel_pending[pending_idx[i + 1u]];
                io.prefetch_routed(cur_stage ^ 1u, next.ids, next.count);
            }
            const uint32_t out = io.reduce_sentinel_routed_launch(cur.ids, cur.count);
            sentinel_stage = cur_stage ^ 1u;
            if (has_prev) {
                const auto& prev = sentinel_pending[prev_idx];
                if (io.reduce_sentinel_routed_commit(prev.ids, prev_out)) {
                    sentinel_routed_done_mask |= (uint64_t{1} << prev_idx);
                    any_committed = true;
                }
            }
            prev_out = out;
            prev_idx = cur_idx;
            has_prev = (out != kNone);
        }
        if (has_prev) {
            const auto& prev = sentinel_pending[prev_idx];
            if (io.reduce_sentinel_routed_commit(prev.ids, prev_out)) {
                sentinel_routed_done_mask |= (uint64_t{1} << prev_idx);
                any_committed = true;
            }
        }
        if (any_committed) io.fence_routed_partial();
    }

    __aicore__ void run_sentinel_finalize_batch(const uint32_t* pending_idx, uint32_t count) {
        if (!count) return;
        sentinel_any_launched = true;
        const auto& first = sentinel_pending[pending_idx[0]];
        io.prefetch_shared_finalize(sentinel_stage, first.token, first.ids);
        bool has_prev = false;
        uint32_t prev_out = 0u;
        uint32_t prev_idx = 0u;
        for (uint32_t i = 0u; i < count; ++i) {
            const uint32_t cur_idx = pending_idx[i];
            const auto& cur = sentinel_pending[cur_idx];
            const uint32_t cur_stage = sentinel_stage;
            if (i + 1u < count) {
                const auto& next = sentinel_pending[pending_idx[i + 1u]];
                io.prefetch_shared_finalize(cur_stage ^ 1u, next.token, next.ids);
            }
            const uint32_t out = io.reduce_sentinel_finalize_launch(cur.token, cur.ids);
            sentinel_stage = cur_stage ^ 1u;
            if (has_prev) {
                const auto& prev = sentinel_pending[prev_idx];
                if (io.reduce_sentinel_commit(prev.token, prev_out)) {
                    const uint64_t bit = uint64_t{1} << prev_idx;
                    sentinel_routed_done_mask &= ~bit;
                    sentinel_pending_mask &= ~bit;
                    --sentinel_remaining;
                    ++sentinel_streak;
                } else {
                    sentinel_streak = 0u;
                }
            }
            prev_out = out;
            prev_idx = cur_idx;
            has_prev = (out != kNone);
        }
        if (has_prev) {
            const auto& prev = sentinel_pending[prev_idx];
            if (io.reduce_sentinel_commit(prev.token, prev_out)) {
                const uint64_t bit = uint64_t{1} << prev_idx;
                sentinel_routed_done_mask &= ~bit;
                sentinel_pending_mask &= ~bit;
                --sentinel_remaining;
                ++sentinel_streak;
            } else {
                sentinel_streak = 0u;
            }
        }
    }

    __aicore__ void reduce_sentinel() {
        const auto& run = io.run;
        if (!reduce_ready) {
            // Stage 15J: In 5-pool execution, trigger bank pre-clear & TokenPlan
            // batch load right at W_end (~440 us, ~300 us before G_end under PR #23)
            // instead of S_end (~740 us, only 2 us before G_end):
            //   - 15J-A (DEEP_GEMM_COMBINE_SENTINEL_PRE_GEND == 0, default):
            //     pre-clear inactive_bank & load plans at W_end, wait quietly for
            //     G_end (zero GMM overlap), start C_Reduce at G_end + 0 us, and let
            //     S1..S7 collaborate on tail tokens after C_data_done.
            //   - 15J-B (DEEP_GEMM_COMBINE_SENTINEL_PRE_GEND == 1):
            //     pre-clear inactive_bank at W_end and immediately begin streaming
            //     sentinel C_Reduce before G_end (overlapping with GMM2), with
            //     R0..R23 owning 100% of tokens interleaved and S1..S7 owning 0.
            // In standalone mode (w_end != epoch), gate on g_end as before and
            // preserve locked golden Stage 15E (10 us startup backoff, 0 collab).
            if (!sentinel_initialized) {
                const bool w_done = (io.load_relaxed(run.regions.w_end) == run.epoch);
                const bool g_done = (io.load_relaxed(run.regions.g_end) == run.epoch);
                if ((!w_done && !g_done) ||
                    io.load_relaxed(run.regions.route_ready) != run.epoch) {
                    io.sentinel_backoff();
                    return;
                }
                io.acquire_barrier();
                if (workers > 1u && worker_stopped(StopSite::reduce)) return;
                const bool collab_5pool = !DEEP_GEMM_COMBINE_SENTINEL_PRE_GEND && w_done;
                tokens = sentinel_reduce_range(id, workers, run.shape.num_tokens, collab_5pool, run.flags);
                next_token = tokens.begin;
                sentinel_cursor = tokens.begin;
                sentinel_remaining = tokens.count();
                sentinel_pending_mask = 0u;
                sentinel_routed_done_mask = 0u;
                sentinel_scan_cursor = 0u;
                sentinel_stage = 0u;
                sentinel_streak = 0u;
                sentinel_any_launched = false;
                if (sentinel_remaining > 0u && !fill_sentinel_pending_batch()) return;
                if (id >= g.send) {
                    if (!w_done && sentinel_remaining > 0u && sentinel_pending_mask) {
                        const uint32_t first_idx = first_set_bit(sentinel_pending_mask);
                        auto& first_item = sentinel_pending[first_idx];
                        if (!io.probe_token_coarse(first_item.token, first_item.ids,
                                                   first_item.count, first_item.probed)) {
                            io.sentinel_startup_backoff();
                        }
                    }
                    io.reset_inactive_bank(id - g.send, g.reduce);
                }
                sentinel_initialized = true;
                if (!w_done || g_done || DEEP_GEMM_COMBINE_SENTINEL_PRE_GEND) {
                    reduce_ready = true;
                }
            }
            if (!reduce_ready) {
                if (io.load_relaxed(run.regions.g_end) != run.epoch) {
                    io.sentinel_backoff();
                    return;
                }
                io.acquire_barrier();
                reduce_ready = true;
            }
        }

        if (sentinel_remaining > 0u) {
            if (io.local_stopped(true)) return;
            if (!fill_sentinel_pending_batch()) return;
            if (run.shape.num_shared_experts && io.supports_fp32_prereduce()) {
                // Stage 15M: Decouple 6-way routed FP32 pre-reduction from late
                // SharedGMM2 (~680..713 us) while keeping zero GMM modifications,
                // zero extra workspace bytes, and bit-exact FP32 precision.
                uint32_t fin_idx[kSentinelBatchLimit];
                uint32_t n_fin = 0u;
                uint64_t fin_mask = sentinel_routed_done_mask;
                while (fin_mask && n_fin < kSentinelBatchLimit) {
                    const uint32_t idx = first_set_bit(fin_mask);
                    fin_mask &= ~(uint64_t{1} << idx);
                    if (io.probe_shared_coarse(sentinel_pending[idx].token)) {
                        fin_idx[n_fin++] = idx;
                    }
                }
                if (n_fin > 0u) {
                    run_sentinel_finalize_batch(fin_idx, n_fin);
                } else {
                    uint32_t full_idx[kSentinelBatchLimit];
                    uint32_t pre_idx[kSentinelBatchLimit];
                    uint32_t n_full = 0u, n_pre = 0u;
                    const uint64_t unreduced_mask = sentinel_pending_mask & ~sentinel_routed_done_mask;
                    const bool speculative = sentinel_streak >= kSentinelBatchLimit && sentinel_routed_done_mask == 0u;
                    const uint32_t shift = sentinel_scan_cursor & 63u;
                    uint64_t rot = shift ? ((unreduced_mask >> shift) | (unreduced_mask << (64u - shift)))
                                         : unreduced_mask;
                    uint32_t last_idx = sentinel_scan_cursor;
                    while (rot && (n_full + n_pre) < kSentinelBatchLimit) {
                        const uint32_t bit = first_set_bit(rot);
                        rot &= ~(uint64_t{1} << bit);
                        const uint32_t idx = (bit + shift) & 63u;
                        last_idx = idx;
                        auto& item = sentinel_pending[idx];
                        if (speculative || io.probe_routed_coarse(item.ids, item.count, item.probed)) {
                            if (io.probe_shared_coarse(item.token)) {
                                full_idx[n_full++] = idx;
                            } else if (item.count >= 2u) {
                                pre_idx[n_pre++] = idx;
                            }
                        }
                    }
                    sentinel_scan_cursor = (last_idx + 1u) & 63u;
                    if (n_full > 0u) run_sentinel_batch(full_idx, n_full);
                    if (n_pre > 0u) run_sentinel_routed_batch(pre_idx, n_pre);
                    if (n_full == 0u && n_pre == 0u) {
                        if (DEEP_GEMM_COMBINE_SENTINEL_PRE_GEND &&
                            io.load_relaxed(run.regions.g_end) != run.epoch) {
                            for (uint32_t b = 0u; b < 4u; ++b) io.sentinel_backoff();
                        } else {
                            io.sentinel_backoff();
                        }
                        return;
                    }
                }
            } else {
                uint32_t ready_idx[kSentinelBatchLimit];
                uint32_t n = 0u;
                const bool speculative = sentinel_streak >= kSentinelBatchLimit;
                // Round-robin scan starting at sentinel_scan_cursor.
                const uint32_t shift = sentinel_scan_cursor & 63u;
                uint64_t rot = shift ? ((sentinel_pending_mask >> shift) | (sentinel_pending_mask << (64u - shift)))
                                     : sentinel_pending_mask;
                uint32_t last_idx = sentinel_scan_cursor;
                while (rot && n < kSentinelBatchLimit) {
                    const uint32_t bit = first_set_bit(rot);
                    rot &= ~(uint64_t{1} << bit);
                    const uint32_t idx = (bit + shift) & 63u;
                    last_idx = idx;
                    auto& item = sentinel_pending[idx];
                    if (speculative || io.probe_token_coarse(item.token, item.ids, item.count, item.probed)) {
                        ready_idx[n++] = idx;
                    }
                }
                sentinel_scan_cursor = (last_idx + 1u) & 63u;
                if (n > 0u) {
                    run_sentinel_batch(ready_idx, n);
                } else {
                    if (DEEP_GEMM_COMBINE_SENTINEL_PRE_GEND &&
                        io.load_relaxed(run.regions.g_end) != run.epoch) {
                        for (uint32_t b = 0u; b < 4u; ++b) io.sentinel_backoff();
                    } else {
                        io.sentinel_backoff();
                    }
                    return;
                }
            }
        }

        if (sentinel_remaining == 0u) {
            prefetch_primed = false;
            io.finish_reduce();
            sentinel_stage = 0u;
            sentinel_any_launched = false;
            if (worker_stopped(StopSite::reduce)) return;
            io.private_store(p.reduce_done + reduce_id, io.run.epoch);
            reduced = true;
            if (id > 0u && id < g.send && ready_posted && !notified) {
                if (!io.drained()) io.service();
                if (io.transport_error()) {
                    fail(ErrorCode::kTransportFailure, ObjectKind::kCommQueue, id, 0, io.transport_error());
                    return;
                }
                if (io.drained()) {
                    io.private_store(p.notify_done + id, io.run.epoch);
                    notified = true;
                }
            }
        }
    }

    __aicore__ void reduce() {
        if (reduced) return;
        if (is_sentinel_reduce()) {
            reduce_sentinel();
            return;
        }
        const auto& run = io.run;
        const bool pipeline = is_reduce_pipeline();
        if (!reduce_ready) {
            if (io.load_relaxed(run.regions.route_ready) != run.epoch) return;
            io.acquire_barrier();
            if (!all_ready()) {
                if (should_prebuild_plans()) prepare_plans();
                return;
            }
            if (workers > 1u && worker_stopped(StopSite::reduce)) return;
            if (pipeline && id < g.send && tokens.stride == 1u && next_token + planned < tokens.end) {
                if (!prepare_contiguous_plans()) return;
            }
            if (planned) io.fence_plans();
            reduce_ready = true;
        }
        if (workers == 1u && worker_stopped(StopSite::reduce)) return;
        if (pipeline) {
            if (!reduce_pipelined()) return;
        } else {
            const uint32_t budget = workers == 1u ? kSingleAivTokensPerStep : kReduceTokensPerStep;
            for (uint32_t i = 0; i < budget && next_token < tokens.end; ++i) {
                if (i % kReduceLocalStopInterval == 0u && io.local_stopped(true)) return;
                uint32_t ids[kMaxTopk], count = 0;
                if (!resolve_token(next_token, ids, count) || !io.reduce(next_token, ids, count)) return;
                next_token += tokens.stride;
            }
        }
        if (next_token >= tokens.end) {
            prefetch_primed = false;
            io.finish_reduce();
            if (worker_stopped(StopSite::reduce)) return;
            io.private_store(p.reduce_done + reduce_id, io.run.epoch);
            reduced = true;
            // S1..S7 may enter Reduce right after posting Ready doorbells before
            // retiring the Ready CQE. Retire Ready and publish NotifyDone right
            // after Reduce completes so S0 does not wait an extra step + full
            // PeerAbort scan before publishing CEnd on the slowest rank.
            if (id > 0u && id < g.send && ready_posted && !notified) {
                if (!io.drained()) io.service();
                if (io.transport_error()) {
                    fail(ErrorCode::kTransportFailure, ObjectKind::kCommQueue, id, 0, io.transport_error());
                    return;
                }
                if (io.drained()) {
                    io.private_store(p.notify_done + id, io.run.epoch);
                    notified = true;
                }
            }
        }
    }

    __aicore__ Progress step() {
        io.service();
        if (io.transport_error())
            fail(ErrorCode::kTransportFailure, ObjectKind::kCommQueue, id, 0, io.transport_error());
        if (id == 0u) scan_errors();
        const bool can_reduce = workers == 1u || id >= g.send || (id > 0u && ready_posted && io.mte_idle());
        const bool batch = workers > 1u && can_reduce && reduce_ready && !reduced;
        if (failed || worker_stopped(batch ? StopSite::reduce : StopSite::step)) {
            if (id == 0u && workers > 1u && io.uses_aggregated_stop() && !pool_stop_published) {
                io.private_store(p.pool_stop, io.run.epoch);
                pool_stop_published = true;
            }
            prefetch_primed = false;
            io.finish_reduce();
            if (!io.mte_idle()) io.drain_mte(DrainReason::abort);
            const bool ended = check_d_end();
            if (id == 0u && ended) {
                if (abort_peer < io.run.shape.num_ranks) {
                    if (io.notify(abort_peer, true)) ++abort_peer;
                }
            }
            // S0 must wait for DEnd handoff only when a local non-D pool aborted
            // before DEnd on a multi-rank run and no PeerAbort has arrived yet.
            // When R <= 1, D itself aborted (Abort[kD] == epoch), or any PeerAbort
            // is already visible (from a remote rank or D's abort broadcast), D
            // will never publish DEnd and abort broadcast is already handled.
            bool abort_done = (id != 0u) || (abort_peer == io.run.shape.num_ranks) ||
                              (io.run.shape.num_ranks <= 1u);
            if (!abort_done && !ended) {
                if (io.load(io.run.regions.abort_slots, static_cast<uint32_t>(PoolId::kD)) == io.run.epoch) {
                    abort_done = true;
                } else {
                    for (uint32_t r = 0u; r < io.run.shape.num_ranks; ++r) {
                        if (io.load(io.run.regions.peer_abort, r) == io.run.epoch) {
                            abort_done = true;
                            break;
                        }
                    }
                }
            }
            return io.drained() && abort_done ? Progress::stopped : Progress::pending;
        }
        rows_since_stop = 0;
        if (io.load_relaxed(io.run.regions.c_end) == io.run.epoch) {
            io.acquire_barrier();
            return Progress::complete;
        }
        if (id < g.send) {
            // StopSite::step just succeeded above; avoid redundant 32-rank
            // PeerAbort scans on the tail_wait -> data_done -> Ready path.
            bool step_stop_clean = true;
            const bool tail_wait = !data_done && d_ended && submitted == total_blocks &&
                                   !push.active && io.mte_idle();
            if (!data_done) {
                if (tail_wait) {
                    if (!io.drained()) io.poll_data_tail();
                    if (io.transport_error())
                        fail(ErrorCode::kTransportFailure, ObjectKind::kCommQueue, id, 0, io.transport_error());
                    else retire(step_stop_clean);
                    // One-shot TokenPlan prebuild on S1..S7 while waiting for
                    // URMA CQE drain (all blocks submitted and MTE idle, so
                    // kScratchBytes[0..1.6KB] and kPlanCacheOffset are free;
                    // zero all_ready polling so DDR/NIC wire is undisturbed).
                    if (!failed && id > 0u && !collab_preplanned && !reduced &&
                        should_prebuild_plans() && tokens.stride == 1u &&
                        next_token + planned < tokens.end &&
                        io.load_relaxed(io.run.regions.route_ready) == io.run.epoch) {
                        io.acquire_barrier();
                        if (prepare_contiguous_plans() || failed) collab_preplanned = true;
                    }
                } else {
                    step_stop_clean = false;
                    advance_push();
                }
            }
            // Prioritize DataDone/Ready publication before BlockFree checks once
            // all blocks are submitted so Free polling never delays RankReady.
            if (!failed && (tail_wait || data_done) && !notified) send_finish(step_stop_clean);
            // Free coordination is independent of the send cursor and CQ.
            // In sentinel mode, once a sender reaches data_done (so DEnd is
            // already fixed and no more ring recycling is needed), S0 alone
            // bulk-writes final block_free[0..slots-1] right before CEnd.
            const uint32_t slots = io.run.shape.num_block_slots;
            if (!failed && !releases_done && id < slots && !(is_sentinel_reduce() && data_done)) {
                bool stop_checked = step_stop_clean;
                release_owned_slots(slots, stop_checked);
            }
            if (!failed) {
                if (!notified) send_finish(false);
                if (is_sentinel_reduce()) {
                    if (id > 0u && data_done && notified && reduced) releases_done = true;
                } else {
                    finish_releases();
                }
            }
        }
        const bool ready_for_reduce = workers == 1u || id >= g.send || (id > 0u && ready_posted && io.mte_idle());
        if (!failed && ready_for_reduce && !reduced) reduce();
        if (id == 0u && !failed && notified && reduced) {
            const uint32_t slots = io.run.shape.num_block_slots;
            bool finish_ready = advance_finish();
            const uint32_t max_spins = is_sentinel_reduce() ? 512u : 64u;
            for (uint32_t spin = 0u; !finish_ready && spin < max_spins; ++spin) {
                if ((spin & 15u) == 0u &&
                    (io.local_stopped() ||
                     (workers > 1u && io.uses_aggregated_stop() &&
                      io.private_load_relaxed(p.any_error) == io.run.epoch))) {
                    break;
                }
                if (!is_sentinel_reduce() && !releases_done && id < slots) {
                    bool spin_stop_checked = true;
                    if (!all_data_done) all_data_done = collect_private(p.data_done, g.send, data_done_hits);
                    if (all_data_done) release_owned_slots(slots, spin_stop_checked);
                }
                finish_ready = advance_finish();
            }
            if (finish_ready && io.drained() && !worker_stopped(StopSite::finish)) {
                if (is_sentinel_reduce() && slots) {
                    const uint32_t q = final_blocks / slots;
                    const uint32_t r = final_blocks % slots;
                    for (uint32_t s = 0u; s < slots; ++s) {
                        io.store_relaxed(io.run.regions.block_free, s, q + (s < r ? 1u : 0u));
                    }
                    releases_done = true;
                    final_free = slots;
                }
                io.store(io.run.regions.c_end, 0, io.run.epoch);
                return Progress::complete;
            }
        }
        return Progress::pending;
    }
};
}  // namespace deep_gemm::megamoe_pooled::combine
