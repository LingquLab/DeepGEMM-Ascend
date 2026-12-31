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
    uint32_t seg_begin, seg_end;
    uint32_t completion, mesh_completion;
    bool active;
};

struct PendingCompletion {
    uint32_t goal;
    uint32_t mesh_goal;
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
    uint64_t submitted_bm[2]{};
    uint32_t release_cursor = 0, rows_since_stop = 0;
    uint32_t hits[(kMaxRanks + 31u) / 32u];
    bool data_done = false, all_data_done = false, ready_posted = false, notified = false, releases_done = false;
    bool reduce_ready = false, reduced = false, failed = false, collab_preplanned = false;
    bool all_ready_published = false, pool_stop_published = false;
    bool d_ended = false, first_data_flushed = false, notify_local_pass = false;
    bool shared_pre_skipped = false;
    bool blocks_cached = false, cached_valid_init = false, prebuild_attempted = false, prebuild_ready = false;
    uint16_t cached_block_valid[kOooWindow];
    uint8_t cached_block_kind[kOooWindow];
    PrebuiltBlockMeta prebuilt_meta[kOooWindow];
    uint32_t total_blocks = kNone;
    uint32_t data_done_hits[(kMaxAIVCores + 31u) / 32u];
    uint32_t notify_hits[(kMaxAIVCores + 31u) / 32u];
    uint32_t reduce_hits[(kMaxAIVCores + 31u) / 32u];
    uint32_t final_blocks = 0, final_free = 0, s0_wait_steps = 0;
    bool finish_started = false, final_notifies = false, final_reduces = false, final_ready = false;
    bool finish_masks_init = false, final_g_ended = false, borrowed_handoff_ready = true;
    uint64_t notify_pending_mask = 0ull, reduce_pending_mask = 0ull;

    __aicore__ Engine(IO& adapter, uint32_t local_id, uint32_t pool_size)
        : io(adapter), id(local_id), workers(pool_size), g(groups(pool_size, io.run.flags)),
          p(private_layout(io.run.shape.num_block_slots, pool_size, io.run.shape.num_ranks, io.run.flags)),
          reduce_id(reduce_slot(local_id, pool_size, io.run.flags, io.run.reserved)),
          reduce_count(reduce_workers(pool_size, io.run.flags, io.run.reserved)),
          tokens(reduce_range(local_id, pool_size, io.run.shape.num_tokens, io.run.flags)),
          next_token(tokens.begin), next_peer(local_id),
          reduced(reduce_id == kNone),
          notify_local_pass(local_id >= io.run.shape.num_ranks) {
        if (!io.uses_sentinel_reduce()) {
            for (uint32_t i = 0u; i < (kMaxRanks + 31u) / 32u; ++i) hits[i] = 0u;
        }
        if (local_id < g.send) {
            for (uint32_t i = 0u; i < (kMaxAIVCores + 31u) / 32u; ++i) {
                data_done_hits[i] = 0u;
            }
        }
        if (local_id == 0u) {
            for (uint32_t i = 0u; i < (kMaxAIVCores + 31u) / 32u; ++i) {
                notify_hits[i] = 0u;
                reduce_hits[i] = 0u;
            }
        }
    }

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
            // Stage 15E/16B: Once all senders publish DataDone, S0 immediately
            // bulk-writes final block_free[0..slots-1] (~25-30 us BEFORE red_done)
            // and polls ONE atomic counter (p.reduce_done_count == reduce_count)
            // instead of 31-47 serial uncached asc_load_dev reads, crushing
            // (c_end - red_done) from 7.5-11.0 us down to ~1.0-1.5 us!
            // Under FastFinish (P0-3), replace 32 serial data_done+notify_done
            // reads with 1 single atomic counter load (p.notify_done_count >= g.send).
            if (atomic_free_finish_enabled()) {
                if (!finish_masks_init) {
                    notify_pending_mask = (g.send >= 64u) ? ~0ull : ((uint64_t{1} << g.send) - 1ull);
                    reduce_pending_mask = (reduce_count >= 64u) ? ~0ull : ((uint64_t{1} << reduce_count) - 1ull);
                    finish_masks_init = true;
                }
                if (!final_notifies) {
                    if constexpr (requires { io.poll_private_pending_mask(0u, 0ull); }) {
                        notify_pending_mask = io.poll_private_pending_mask(p.notify_done, notify_pending_mask);
                        final_notifies = (notify_pending_mask == 0ull);
                    } else {
                        final_notifies = collect_private(p.notify_done, g.send, notify_hits, false);
                    }
                    if (final_notifies) all_data_done = true;
                }
            } else if (fast_finish_enabled()) {
                if (!final_notifies) {
                    final_notifies = (io.private_load_relaxed(p.notify_done_count) >= g.send);
                    if (final_notifies) all_data_done = true;
                }
            } else {
                if (!all_data_done) all_data_done = collect_private(p.data_done, g.send, data_done_hits, false);
                if (!final_notifies) final_notifies = collect_private(p.notify_done, g.send, notify_hits, false);
            }
            if (!final_g_ended) {
                final_g_ended =
                    !direct_shared_atomic_y() ||
                    (io.load_relaxed(io.run.regions.g_end) == io.run.epoch);
            }
            const bool g_ready_for_finish = final_g_ended;
            if (all_data_done && g_ready_for_finish && !releases_done) {
                io.acquire_barrier();
                const uint32_t slots = io.run.shape.num_block_slots;
                if (slots) {
                    const uint32_t q = final_blocks / slots;
                    const uint32_t r = final_blocks % slots;
                    if constexpr (requires { io.bulk_store_block_free(0u, 0u, 0u); }) {
                        io.bulk_store_block_free(slots, q, r);
                    } else {
                        for (uint32_t s = 0u; s < slots; ++s) {
                            io.store_relaxed(io.run.regions.block_free, s, q + (s < r ? 1u : 0u));
                        }
                    }
                    final_free = slots;
                }
                releases_done = true;
            }
            if (!final_reduces) {
                if (atomic_free_finish_enabled()) {
                    if constexpr (requires { io.poll_private_pending_mask(0u, 0ull); }) {
                        reduce_pending_mask = io.poll_private_pending_mask(p.reduce_done, reduce_pending_mask);
                        final_reduces = (reduce_pending_mask == 0ull);
                    } else {
                        final_reduces = collect_private(p.reduce_done, reduce_count, reduce_hits, false);
                    }
                } else {
                    final_reduces = (io.private_load_relaxed(p.reduce_done_count) >= reduce_count);
                }
            }
            final_ready = true;
            if (all_data_done && final_notifies && final_reduces && g_ready_for_finish) {
                // Under atomic_free_finish_enabled() with releases_done already true,
                // io.store(c_end) immediately executes DSB_DDR before storing c_end,
                // so skip a duplicate DSB_DDR here (~0.45 us saved on critical path).
                if (!(atomic_free_finish_enabled() && releases_done)) {
                    io.acquire_barrier();
                }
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
    __aicore__ bool can_skip_send_done_ack() const {
        return fast_finish_enabled() && is_sentinel_reduce() &&
               d_ended && total_blocks <= io.run.shape.num_block_slots;
    }
    __aicore__ void write_ack_relaxed(uint32_t b) {
        const uint32_t slots = io.run.shape.num_block_slots;
        io.private_store_relaxed(p.send_done(block_slot(b, slots), id, g), block_gen(b, slots));
    }
    __aicore__ bool acknowledge(uint32_t b) {
        if (worker_stopped(StopSite::ack)) return false;
        rows_since_stop = 0;
        if (!can_skip_send_done_ack()) {
            io.release_barrier();
            write_ack_relaxed(b);
        }
        return true;
    }

    __aicore__ bool retire(bool step_stop_clean = false) {
        if (!pending_count || !io.completed(pending[head].goal, pending[head].mesh_goal)) return true;
        if (step_stop_clean ? io.local_stopped() : worker_stopped(StopSite::ack)) return false;
        rows_since_stop = 0;
        const bool skip_ack = can_skip_send_done_ack();
        if (!skip_ack) io.release_barrier();
        while (pending_count && io.completed(pending[head].goal, pending[head].mesh_goal)) {
            if (!skip_ack) write_ack_relaxed(pending[head].block);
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
        if (b < kOooWindow) submitted_bm[b >> 6u] |= (uint64_t{1} << (b & 63u));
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
        const bool skip_shared = (block.kind != 0u) && direct_shared_atomic_y();
        const auto segment = skip_shared
            ? Segment{0u, 0u}
            : partition_block(block.valid, block.b, block.kind,
                              id, g.send, shape.num_ranks, io.run.flags);
        const bool fm_routed = io.has_fullmesh() && block.kind == 0u;
        const uint32_t eff_begin = fm_routed ? 0u : segment.begin;
        const uint32_t eff_end = fm_routed ? block.valid : segment.end;
        push = {block.b, eff_begin, eff_end, block.kind, segment.begin, segment.end, 0u, 0u, true};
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
            const bool skip_shared = (block.kind != 0u) && direct_shared_atomic_y();
            const auto segment = skip_shared
                ? Segment{0u, 0u}
                : partition_block(block.valid, block.b, block.kind,
                                  id, g.send, shape.num_ranks, io.run.flags);
            const bool fm = io.has_fullmesh();
            const uint32_t stride = skip_shared ? 0u
                : (fm ? static_cast<uint32_t>(kRowSlotBytes)
                      : (((segment.end - segment.begin) * sizeof(RowDesc) + 31u) & ~31u));
            if (!fm && count && ub_used + stride > kRowCacheBytes) break;
            out[count++] = {block.b, s, segment.begin, segment.end, block.kind, ub_used,
                            skip_shared ? 0u : block.valid};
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

        uint32_t ready_blocks[kRowBatchBlocks]{};
        uint32_t ready_slots[kRowBatchBlocks]{};
        uint32_t ready_count = 0u;
        const bool fast_scan = blocks_cached &&
            (((io.run.flags & kFlagCombinePrebuildWqe) != 0u) || fast_send_loop_enabled());

        bool used_bitmap = false;
        if (use_g_done_bitmap()) {
            uint64_t r0 = 0ull, r1 = 0ull;
            const uint64_t valid0 = (total_blocks >= 64u) ? ~0ull : ((uint64_t{1} << total_blocks) - 1ull);
            const uint64_t valid1 = (total_blocks <= 64u) ? 0ull
                : ((total_blocks >= 128u) ? ~0ull : ((uint64_t{1} << (total_blocks - 64u)) - 1ull));
            if constexpr (requires { io.load_g_done_bitmap(0u); }) {
                r0 = io.load_g_done_bitmap(0u) & valid0 & ~submitted_bm[0];
                if (valid1 != 0ull) r1 = io.load_g_done_bitmap(1u) & valid1 & ~submitted_bm[1];
            }
            if (r0 | r1) {
                probed_clean = true;
                used_bitmap = true;
                while (r0 != 0ull && ready_count < max_blocks) {
                    const uint32_t b = static_cast<uint32_t>(__builtin_ctzll(r0));
                    r0 &= (r0 - 1ull);
                    ready_blocks[ready_count] = b;
                    ready_slots[ready_count] = b;
                    ++ready_count;
                }
                while (r1 != 0ull && ready_count < max_blocks) {
                    const uint32_t b = 64u + static_cast<uint32_t>(__builtin_ctzll(r1));
                    r1 &= (r1 - 1ull);
                    ready_blocks[ready_count] = b;
                    ready_slots[ready_count] = b;
                    ++ready_count;
                }
            } else if (io.load_relaxed(io.run.regions.g_end) != io.run.epoch) {
                probed_clean = true;
                return 0;
            }
            // Self-healing fallback: if g_end is already published yet bitmap
            // reported 0 unsubmitted blocks, fall through to canonical g_done[].
        }
        if (!used_bitmap) {
            uint64_t ready_mask[2]{};
            bool any_bad = false;
            bool probed = false;
            if constexpr (requires {
                io.probe_ooo_ready(0u, 0u, 0u, 0u, ooo_mask, ready_mask, any_bad, false);
            }) {
                probed = io.probe_ooo_ready(block_slot(next_block, slots), slots, window,
                                            block_gen(next_block, slots), ooo_mask, ready_mask,
                                            any_bad, fast_scan);
            } else {
                probed = io.probe_ooo_ready(block_slot(next_block, slots), slots, window,
                                            block_gen(next_block, slots), ooo_mask, ready_mask, any_bad);
            }
            if (!probed) return 0;
            if (any_bad) return 0;
            probed_clean = true;
            if (!(ready_mask[0] | ready_mask[1])) return 0;

            for (uint32_t w = 0u; w < 2u && ready_count < max_blocks; ++w) {
                uint64_t m = ready_mask[w];
                const uint32_t base = w << 6u;
                while (m != 0ull && ready_count < max_blocks) {
                    const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(m));
                    m &= (m - 1ull);
                    if (base + bit >= window) break;
                    const uint32_t b = next_block + base + bit;
                    ready_blocks[ready_count] = b;
                    ready_slots[ready_count] = block_slot(b, slots);
                    ++ready_count;
                }
            }
        }
        if (!ready_count) return 0;
        io.acquire_barrier();
        if (fast_scan) {
            uint32_t count = 0u, ub_used = 0u;
            const bool fm = io.has_fullmesh();
            for (uint32_t k = 0u; k < ready_count; ++k) {
                const uint32_t b = ready_blocks[k];
                const uint32_t s = ready_slots[k];
                const uint32_t b_valid = cached_block_valid[b];
                const uint32_t b_kind = cached_block_kind[b];
                const bool skip_shared = (b_kind != 0u) && direct_shared_atomic_y();
                const auto segment = skip_shared
                    ? Segment{0u, 0u}
                    : partition_block(b_valid, b, b_kind,
                                      id, g.send, shape.num_ranks, io.run.flags);
                const uint32_t stride = skip_shared ? 0u
                    : (fm ? static_cast<uint32_t>(kRowSlotBytes)
                          : (((segment.end - segment.begin) * sizeof(RowDesc) + 31u) & ~31u));
                if (!fm && count && ub_used + stride > kRowCacheBytes) break;
                out[count++] = {b, s, segment.begin, segment.end, b_kind, ub_used,
                                skip_shared ? 0u : b_valid};
                ub_used += stride;
            }
            return count;
        }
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
            const bool skip_shared = (block.kind != 0u) && direct_shared_atomic_y();
            const auto segment = skip_shared
                ? Segment{0u, 0u}
                : partition_block(block.valid, block.b, block.kind,
                                  id, g.send, shape.num_ranks, io.run.flags);
            const bool fm = io.has_fullmesh();
            const uint32_t stride = skip_shared ? 0u
                : (fm ? static_cast<uint32_t>(kRowSlotBytes)
                      : (((segment.end - segment.begin) * sizeof(RowDesc) + 31u) & ~31u));
            if (!fm && count && ub_used + stride > kRowCacheBytes) break;
            out[count++] = {block.b, s, segment.begin, segment.end, block.kind, ub_used,
                            skip_shared ? 0u : block.valid};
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
            uint64_t completion = 0u, mesh_completion = 0u;
            if (io.send(s, task.next, row, shared, completion, &mesh_completion,
                        task.seg_begin, task.seg_end)) {
                ++task.next;
                ++rows_since_stop;
                const uint32_t c32 = static_cast<uint32_t>(completion);
                const uint32_t m32 = static_cast<uint32_t>(mesh_completion);
                if (c32 > task.completion) task.completion = c32;
                if (m32 > task.mesh_completion) task.mesh_completion = m32;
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
        if (io.mte_idle() && io.completed(task.completion, task.mesh_completion)) {
            if (!acknowledge(b)) return false;
        } else {
            pending[(head + pending_count) % kPendingBlocks] = {task.completion, task.mesh_completion, b};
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
        if (reason == DrainReason::tail) {
            if constexpr (requires { io.flush_unsignaled_cqe(); }) {
                io.flush_unsignaled_cqe();
            }
        }
        const bool skip_mid_mte_drain = (reason != DrainReason::tail && reason != DrainReason::abort) &&
                                        defer_mte_to_tail();
        const bool live = !io.mte_idle() && !skip_mid_mte_drain;
        if (live) io.drain_mte(reason);
        if (reason == DrainReason::abort) return;
        io.flush_data(reason == DrainReason::wait ? 4u : 1u);
        if (live || reason == DrainReason::tail) retire();
    }

    __aicore__ DrainReason interruption() {
        return failed || worker_stopped(StopSite::step) ? DrainReason::abort : DrainReason::pressure;
    }

    __aicore__ bool already_submitted(uint32_t b) const {
        if (b < next_block) return true;
        if (b - next_block < kOooWindow) {
            const uint32_t d = b - next_block;
            if ((ooo_mask[d >> 6u] & (uint64_t{1} << (d & 63u))) != 0ull) return true;
        }
        return in_flight(b);
    }

    __aicore__ bool can_cache_blocks_at_d_end(uint32_t slots) const {
        return d_ended && total_blocks <= slots && total_blocks <= kOooWindow;
    }

    __aicore__ bool can_skip_shared_before_g_done(uint32_t slots) const {
        return direct_shared_atomic_y() && can_cache_blocks_at_d_end(slots);
    }

    __aicore__ bool ded_reduce_enabled() const {
        return is_combine_ded_reduce(io.run);
    }
    __aicore__ uint32_t ded_reduce_mode() const {
        return is_combine_ded_reduce(io.run) ? combine_ded_reduce_mode(io.run.reserved) : 0u;
    }
    __aicore__ bool atomic_free_finish_enabled() const {
        return fast_finish_enabled() && ded_reduce_enabled();
    }
    __aicore__ bool send_early_reduce_enabled() const {
        return !ded_reduce_enabled() && is_sentinel_reduce() && id > 0u && id < g.send &&
               (io.run.flags & kFlagCombineSendEarlyReduce) != 0u;
    }
    __aicore__ bool reduce_safe_stream_enabled() const {
        return (io.run.flags & kFlagCombineReduceSafeStream) != 0u;
    }
    __aicore__ bool fast_send_loop_enabled() const {
        return (io.run.flags & kFlagCombineFastSendLoop) != 0u;
    }
    __aicore__ bool fast_finish_enabled() const {
        return (io.run.flags & kFlagCombineFastFinish) != 0u;
    }
    __aicore__ bool defer_mte_to_tail() const {
        if (!fast_send_loop_enabled() || !blocks_cached || needs_window_drain()) return false;
        if constexpr (requires { io.can_defer_mte_to_tail(); }) {
            return io.can_defer_mte_to_tail();
        }
        return false;
    }
    __aicore__ bool use_g_done_bitmap() const {
        if constexpr (requires { io.load_g_done_bitmap(0u); }) {
            return blocks_cached && fast_send_loop_enabled() &&
                   (io.run.regions.g_private.bytes >= kGmmDoneBitmapPrivateOffset + kSignalStrideBytes) &&
                   ((io.run.reserved & (1u << 27)) != 0u) &&
                   ((io.run.reserved & 8u) == 0u);
        } else {
            return false;
        }
    }

    __aicore__ bool poll_tail_send_finish() {
        if (data_done && notified) return true;
        if (failed || id == 0u || id >= g.send || !d_ended ||
            submitted != total_blocks || push.active || !io.mte_idle()) {
            return false;
        }
        if (!data_done) {
            if (!io.drained()) {
                if constexpr (requires { io.flush_unsignaled_cqe(); }) {
                    io.flush_unsignaled_cqe();
                }
                io.poll_data_tail();
            }
            if (io.transport_error()) {
                fail(ErrorCode::kTransportFailure, ObjectKind::kCommQueue, id, 0, io.transport_error());
                return false;
            }
            if (!retire(true)) return false;
        }
        if (!notified) send_finish(true);
        return data_done && notified;
    }

    // One-shot full-epoch WQE template prebuild at d_end (~170 us, inside the
    // ~40 us idle window before the first Routed GMM2 completes at ~210 us).
    __attribute__((noinline)) __aicore__ void prebuild_all_routed_blocks() {
        if constexpr (requires { io.supports_prebuild_cache(); }) {
            if (prebuild_attempted || !blocks_cached || !io.supports_prebuild_cache()) return;
            prebuild_attempted = true;
            const auto& shape = io.run.shape;
            const bool fm = io.has_fullmesh();
            uint32_t clos_used = 0u, mesh_used = 0u, mte_used = 0u;
            PreparedBlock chunk[kRowBatchBlocks];
            uint32_t cnt = 0u, ub_used = 0u, rows_in_chunk = 0u;
            auto flush_chunk = [&]() __aicore__ -> bool {
                if (!cnt) return true;
                io.prepare_rows_batch(chunk, cnt);
                const bool ok = io.prebuild_simt_chunk(chunk, cnt, clos_used, mesh_used,
                                                       mte_used, prebuilt_meta);
                cnt = 0u; ub_used = 0u; rows_in_chunk = 0u;
                return ok;
            };
            bool ok = true;
            for (uint32_t b = 0u; b < total_blocks; ++b) {
                if (already_submitted(b) || cached_block_kind[b] != 0u) {
                    prebuilt_meta[b].valid = 0u;
                    continue;
                }
                const uint32_t b_valid = cached_block_valid[b];
                const auto seg = partition_block(b_valid, b, 0u, id, g.send,
                                                 shape.num_ranks, io.run.flags);
                const uint32_t n = seg.end - seg.begin;
                if (!n && !fm) {
                    prebuilt_meta[b] = {0u, 0u, 0u, 0u, 0u, 0u, 1u};
                    continue;
                }
                const uint32_t stride = fm
                    ? static_cast<uint32_t>(kRowSlotBytes)
                    : ((n * static_cast<uint32_t>(sizeof(RowDesc)) + 31u) & ~31u);
                if (cnt == kRowBatchBlocks || rows_in_chunk + n > kSimtMaxRows ||
                    (!fm && cnt && ub_used + stride > kRowCacheBytes)) {
                    if (!flush_chunk()) { ok = false; break; }
                }
                chunk[cnt++] = {b, b, seg.begin, seg.end, 0u, ub_used, b_valid};
                ub_used += stride;
                rows_in_chunk += n;
            }
            if (ok) ok = flush_chunk();
            prebuild_ready = ok;
        }
    }

    // Step C1-Tail + d_end BlockDesc cache: once DEnd fixes total_blocks <= slots
    // (zero ring wraparound), validate all BlockDescs once, cache (valid, kind)
    // to eliminate per-batch 96T vf_load_block_descs_list, retire Shared blocks
    // early when direct_shared_atomic_y() is active, and trigger one-shot UB
    // WQE template prebuild when enabled (bit 10).
    __aicore__ void skip_early_shared_blocks(uint32_t slots) {
        if (blocks_cached || !can_cache_blocks_at_d_end(slots)) return;
        const auto& shape = io.run.shape;
        const bool skip_sh = direct_shared_atomic_y();
        if (!cached_valid_init) {
            for (uint32_t b = 0u; b < total_blocks; ++b) cached_block_valid[b] = 0u;
            cached_valid_init = true;
        }
        bool all_seen = true;
        bool acquired = false;
        for (uint32_t b = 0u; b < total_blocks; ++b) {
            if (cached_block_valid[b] != 0u) continue;
            const uint32_t ready = io.load_relaxed(io.run.regions.plan_ready, b);
            if (ready < 1u) {
                all_seen = false;
                continue;
            }
            if (ready != 1u) {
                fail(ErrorCode::kGenerationError, ObjectKind::kLogicalBlock, b, 1u, ready);
                return;
            }
            if (!acquired) {
                io.acquire_barrier();
                acquired = true;
            }
            const auto block = io.block(b);
            if (block.epoch != io.run.epoch || block.b != b || block.kind > 1u ||
                !block.valid || block.valid > kBlockM ||
                (block.kind == 0u ? block.expert >= shape.local_experts() :
                    (!shape.num_shared_experts || block.expert != kNone ||
                     uint64_t{block.first} + block.valid > shape.num_tokens))) {
                fail(ErrorCode::kInvalidParamOrRoute, ObjectKind::kLogicalBlock, b, 1u, block.b);
                return;
            }
            cached_block_valid[b] = static_cast<uint16_t>(block.valid);
            cached_block_kind[b] = static_cast<uint8_t>(block.kind);
            if (skip_sh && block.kind != 0u && !already_submitted(b)) {
                if (!can_skip_send_done_ack()) write_ack_relaxed(b);
                io.submitted_block(b != next_block, pending_count);
                mark_submitted(b);
            }
        }
        if (all_seen) {
            blocks_cached = true;
            if (skip_sh) shared_pre_skipped = true;
            prebuild_all_routed_blocks();
        }
    }

    __aicore__ DrainReason push_burst(uint32_t slots, uint32_t limit) {
        if (!blocks_cached && can_cache_blocks_at_d_end(slots)) {
            skip_early_shared_blocks(slots);
            if (failed) return interruption();
        }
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
                const bool use_fast_ooo = blocks_cached &&
                                          (((io.run.flags & kFlagCombinePrebuildWqe) != 0u) || fast_send_loop_enabled()) &&
                                          io.supports_simt_batch();
                if (!use_fast_ooo && next_block >= high_water) {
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
                // Tight inner wait loop on compact g_done_bitmap[2]: avoid exiting
                // push_burst -> advance_push -> step -> io.service on every empty poll.
                if (!failed && !count && ooo_clean && use_g_done_bitmap()) {
                    if (!io.mte_idle() && !defer_mte_to_tail()) {
                        io.drain_mte(DrainReason::wait);
                        if (!retire()) return DrainReason::abort;
                    }
                    bool has_cq = false;
                    if constexpr (requires { io.has_pending_cq(); }) {
                        has_cq = io.has_pending_cq();
                    }
                    if (!has_cq) {
                        for (uint32_t spin = 0u; spin < 64u; ++spin) {
                            if constexpr (requires { io.fast_send_backoff(); }) {
                                io.fast_send_backoff();
                            }
                            count = probe_ooo_batch(slots, limit, budget, batch, ooo_clean);
                            if (count) break;
                            if ((spin & 15u) == 15u && io.local_stopped()) return DrainReason::abort;
                        }
                    }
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
                    bool any_work = false;
                    if (prebuild_ready) {
                        bool all_prebuilt = true;
                        for (uint32_t k = 0u; k < count; ++k) {
                            const uint32_t b = batch[k].block;
                            if (b >= kOooWindow || !prebuilt_meta[b].valid) {
                                all_prebuilt = false;
                                break;
                            }
                            if (prebuilt_meta[b].clos_cnt || prebuilt_meta[b].mesh_cnt ||
                                prebuilt_meta[b].mte_cnt) {
                                any_work = true;
                                break;
                            }
                        }
                        if (!all_prebuilt) any_work = true;
                    } else {
                        for (uint32_t k = 0u; k < count; ++k) {
                            const auto& item = batch[k];
                            if (item.end > item.begin ||
                                (io.has_fullmesh() && item.kind == 0u && item.full_valid > 0u)) {
                                any_work = true;
                                break;
                            }
                        }
                    }
                    if (!any_work) {
                        for (uint32_t k = 0u; k < count; ++k) {
                            const uint32_t b = batch[k].block;
                            if (io.mte_idle() && io.completed(0u, 0u)) {
                                if (!acknowledge(b)) return interruption();
                            } else {
                                pending[(head + pending_count) % kPendingBlocks] = {0u, 0u, b};
                                ++pending_count;
                            }
                            io.submitted_block(b != next_block, pending_count);
                            mark_submitted(b);
                        }
                        i += count;
                        probe_offset = 1u;
                        continue;
                    }
                    bool batched = false;
                    uint32_t block_goals[kRowBatchBlocks]{};
                    uint32_t mesh_goals[kRowBatchBlocks]{};
                    if constexpr (requires { io.supports_prebuild_cache(); }) {
                        if (prebuild_ready && !failed) {
                            bool all_prebuilt = true;
                            for (uint32_t k = 0u; k < count; ++k) {
                                if (batch[k].block >= kOooWindow || !prebuilt_meta[batch[k].block].valid) {
                                    all_prebuilt = false;
                                    break;
                                }
                            }
                            if (all_prebuilt) {
                                io.begin_slot();
                                batched = io.send_prebuilt_batch(batch, count, prebuilt_meta,
                                                                 block_goals, !window, mesh_goals);
                                io.end_slot();
                            }
                        }
                    }
                    if (!batched) {
                        io.prepare_rows_batch(batch, count);
                        if (io.supports_simt_batch() && !failed) {
                            io.begin_slot();
                            batched = io.send_prepared_batch(batch, count, block_goals, !window, mesh_goals);
                            io.end_slot();
                        }
                    }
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
                            const uint32_t goal = block_goals[k];
                            const uint32_t mgoal = mesh_goals[k];
                            if (goal || mgoal) first_data_flushed = true;
                            const uint32_t b = item.block;
                            if (io.mte_idle() && io.completed(goal, mgoal)) {
                                if (!acknowledge(b)) return interruption();
                            } else {
                                pending[(head + pending_count) % kPendingBlocks] = {goal, mgoal, b};
                                ++pending_count;
                            }
                            io.submitted_block(b != next_block, pending_count);
                            mark_submitted(b);
                        }
                        rows_since_stop += total_rows;
                        const bool fast_scan = blocks_cached &&
                            (((io.run.flags & kFlagCombinePrebuildWqe) != 0u) || fast_send_loop_enabled());
                        bool has_cq = true;
                        if constexpr (requires { io.has_pending_cq(); }) {
                            has_cq = io.has_pending_cq();
                        }
                        const bool need_poll = window
                            ? (submitted % kPollEveryBlocks == 0u)
                            : (has_cq && (!fast_scan || pending_count >= 16u));
                        if (pending_count && need_poll) {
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
                    for (uint32_t k = 0; k < count; ++k) {
                        const auto& item = batch[k];
                        io.begin_slot();
                        const bool fm_routed = io.has_fullmesh() && item.kind == 0u;
                        const uint32_t eff_begin = fm_routed ? 0u : item.begin;
                        const uint32_t eff_end = fm_routed ? item.full_valid : item.end;
                        push = {item.block, eff_begin, eff_end, item.kind,
                                item.begin, item.end, 0u, 0u, true};
                        if (eff_begin < eff_end) {
                            io.select_rows(item.slot, eff_begin, eff_end, item.ub_offset);
                        }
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
                        if (!io.mte_idle() && !defer_mte_to_tail()) {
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
                if (!atomic_free_finish_enabled()) {
                    io.private_atomic_add(p.notify_done_count, 1u);
                }
                notified = true;
                // When this Send worker owns 0 Reduce tokens (standalone
                // w_end != epoch, or dynamic 5-pool pool already exhausted),
                // publish ReduceDone right alongside NotifyDone so S1..S(send-1)
                // never straggle past C_data_done.
                const bool collab_5pool = (io.load_relaxed(io.run.regions.w_end) == io.run.epoch);
                const bool dyn_5pool = collab_5pool && workers > 1u && g.reduce >= 16u;
                const bool skip_collab_reduce = dyn_5pool
                    ? (io.run.shape.num_tokens == 0u ||
                       (!sentinel_pending_mask &&
                        io.private_load_relaxed(p.all_rank_ready) >= io.run.shape.num_tokens))
                    : (sentinel_reduce_range(id, workers, io.run.shape.num_tokens,
                                             io.run.flags).count() == 0u);
                if (id > 0u && skip_collab_reduce && !reduced) {
                    publish_sentinel_reduce_done();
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

    // Stage 15B/15C/15Q/15U/18: Dual-bank 512B-tail 2B in-place sentinel streaming Reduce state.
    // Pending items live in UB via io.sentinel_cache() (kPlanCacheOffset, 0 GM stack spills).
    uint64_t sentinel_pending_mask = 0u;
    uint32_t sentinel_cursor = 0u;
    uint32_t sentinel_remaining = 0u;
    uint32_t sentinel_pending_count = 0u;
    uint32_t sentinel_scan_cursor = 0u;
    uint32_t sentinel_stage = 0u;
    uint32_t sentinel_streak = 0u;
    bool sentinel_initialized = false;
    bool sentinel_any_launched = false;
    bool sentinel_dynamic = false;
    bool sentinel_dyn_exhausted = false;
    bool sentinel_ever_hit = false;
    uint32_t sentinel_static_cursor = 0u;
    uint32_t sentinel_static_end = 0u;
    uint32_t sentinel_static_stride = 1u;
    uint8_t sentinel_shard_cur = 0u;
    uint8_t sentinel_shard_done_mask = 0u;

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

    __aicore__ bool direct_shared_atomic_y() const {
        return io.uses_gmm_direct_shared_atomic_y();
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
#if defined(__clang__) || defined(__GNUC__)
        return static_cast<uint32_t>(__builtin_ctzll(mask));
#else
        uint32_t idx = 0u;
        while ((mask & 1ull) == 0ull) { mask >>= 1u; ++idx; }
        return idx;
#endif
    }

    __aicore__ SentinelItem load_sentinel_item(uint32_t idx) const {
        const auto* src = io.sentinel_cache() + idx;
        SentinelItem item{};
        item.token = src->token;
        item.count = src->count;
        item.probed = src->probed;
        for (uint32_t k = 0u; k < item.count; ++k) item.ids[k] = src->ids[k];
        return item;
    }

    __aicore__ bool fill_sentinel_pending_batch() {
        const auto& shape = io.run.shape;
        auto* cache = io.sentinel_cache();
        if (sentinel_cursor >= tokens.end || ~sentinel_pending_mask == 0ull) return true;
        if (sentinel_any_launched) {
            io.finish_reduce();
            sentinel_stage = 0u;
            sentinel_any_launched = false;
        }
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
                const uint32_t idx = first_set_bit(~sentinel_pending_mask);
                auto* dst = cache + idx;
                dst->token = sentinel_cursor;
                dst->probed = 0u;
                dst->pad = 0u;
                uint32_t cnt = 0u;
                for (uint32_t k = 0u; k < shape.num_topk; ++k) {
                    if (!(mask & (uint32_t{1} << k))) continue;
                    const uint32_t u = io.mapping_cached(local_i, k);
                    if (u >= uint64_t{shape.num_topk} * shape.num_max_tokens_per_rank) {
                        fail(ErrorCode::kInvalidParamOrRoute, ObjectKind::kReturnSlot, sentinel_cursor, 0, u);
                        ok = false;
                        break;
                    }
                    dst->ids[cnt++] = u;
                }
                if (!ok) break;
                dst->count = static_cast<uint16_t>(cnt);
                sentinel_pending_mask |= uint64_t{1} << idx;
                ++sentinel_pending_count;
                sentinel_cursor += tokens.stride;
            }
            io.finish_token_meta();
            if (!ok) return false;
        }
        return true;
    }

    // Stage 15U/15V: Adaptive guided self-scheduling dynamic chunk claim into
    // disjoint UB [kSentinelMetaOffset, kScratchBytes) -> ZERO io.finish_reduce()
    // flush, ZERO GM stack spills, ZERO static head_start magic constants.
    // - Pre-data_done R (tail_stream == false): 16 -> 8 -> 4 tok chunks (<=24 pending,
    //   fits 1-warp SIMT probe without hoarding).
    // - tail_wait S / post-data_done S & R (tail_stream == true): adaptive single-shot
    //   fair share ceil(rem / active_reducers) clamped to [8, 32], shrinking to 4 tok
    //   in the final <=128-token tail so each worker runs ~1 long unbroken pipeline.
    __aicore__ bool populate_sentinel_range(uint32_t begin, uint32_t count, bool full_cached) {
        if (!full_cached) io.prepare_sentinel_meta(begin, count);
        const auto& shape = io.run.shape;
        auto* cache = io.sentinel_cache();
        bool ok = true;
        for (uint32_t i = 0u; i < count; ++i) {
            const uint32_t tok = begin + i;
            uint32_t mask = 0u;
            if constexpr (requires { io.full_sentinel_expect(0u); }) {
                mask = full_cached ? io.full_sentinel_expect(tok) : io.sentinel_expect_cached(i);
            } else {
                mask = io.sentinel_expect_cached(i);
            }
            if (shape.num_topk < 32u && mask >> shape.num_topk) {
                fail(ErrorCode::kInvalidParamOrRoute, ObjectKind::kReturnSlot, tok, 0, mask);
                ok = false;
                break;
            }
            const uint32_t idx = first_set_bit(~sentinel_pending_mask);
            auto* dst = cache + idx;
            dst->token = tok;
            dst->probed = 0u;
            dst->pad = 0u;
            uint32_t cnt = 0u;
            for (uint32_t k = 0u; k < shape.num_topk; ++k) {
                if (!(mask & (uint32_t{1} << k))) continue;
                uint32_t u = 0u;
                if constexpr (requires { io.full_sentinel_mapping(0u, 0u); }) {
                    u = full_cached ? io.full_sentinel_mapping(tok, k) : io.sentinel_mapping_cached(i, k);
                } else {
                    u = io.sentinel_mapping_cached(i, k);
                }
                if (u >= uint64_t{shape.num_topk} * shape.num_max_tokens_per_rank) {
                    fail(ErrorCode::kInvalidParamOrRoute, ObjectKind::kReturnSlot, tok, 0, u);
                    ok = false;
                    break;
                }
                dst->ids[cnt++] = u;
            }
            if (!ok) break;
            dst->count = static_cast<uint16_t>(cnt);
            sentinel_pending_mask |= uint64_t{1} << idx;
            ++sentinel_pending_count;
        }
        if (!full_cached) io.finish_token_meta();
        return ok;
    }

    __aicore__ bool populate_sentinel_strided(uint32_t begin, uint32_t stride, uint32_t count,
                                              bool full_cached) {
        if (full_cached && sentinel_pending_mask == 0ull && count > 0u && count <= 32u) {
            if constexpr (requires { io.populate_sentinel_strided_fast(0u, 1u, 1u); }) {
                if (io.populate_sentinel_strided_fast(begin, stride, count)) {
                    sentinel_pending_mask = (count == 32u)
                        ? 0xffffffffull
                        : ((uint64_t{1} << count) - 1ull);
                    sentinel_pending_count = count;
                    return true;
                }
            }
        }
        const auto& shape = io.run.shape;
        auto* cache = io.sentinel_cache();
        bool ok = true;
        for (uint32_t i = 0u; i < count; ++i) {
            const uint32_t tok = begin + i * stride;
            if (!full_cached) io.prepare_sentinel_meta(tok, 1u);
            uint32_t mask = 0u;
            if constexpr (requires { io.full_sentinel_expect(0u); }) {
                mask = full_cached ? io.full_sentinel_expect(tok) : io.sentinel_expect_cached(0u);
            } else {
                mask = io.sentinel_expect_cached(0u);
            }
            if (shape.num_topk < 32u && mask >> shape.num_topk) {
                if (!full_cached) io.finish_token_meta();
                fail(ErrorCode::kInvalidParamOrRoute, ObjectKind::kReturnSlot, tok, 0, mask);
                ok = false;
                break;
            }
            const uint32_t idx = first_set_bit(~sentinel_pending_mask);
            auto* dst = cache + idx;
            dst->token = tok;
            dst->probed = 0u;
            dst->pad = 0u;
            uint32_t cnt = 0u;
            for (uint32_t k = 0u; k < shape.num_topk; ++k) {
                if (!(mask & (uint32_t{1} << k))) continue;
                uint32_t u = 0u;
                if constexpr (requires { io.full_sentinel_mapping(0u, 0u); }) {
                    u = full_cached ? io.full_sentinel_mapping(tok, k) : io.sentinel_mapping_cached(0u, k);
                } else {
                    u = io.sentinel_mapping_cached(0u, k);
                }
                if (u >= uint64_t{shape.num_topk} * shape.num_max_tokens_per_rank) {
                    if (!full_cached) io.finish_token_meta();
                    fail(ErrorCode::kInvalidParamOrRoute, ObjectKind::kReturnSlot, tok, 0, u);
                    ok = false;
                    break;
                }
                dst->ids[cnt++] = u;
            }
            if (!full_cached) io.finish_token_meta();
            if (!ok) break;
            dst->count = static_cast<uint16_t>(cnt);
            sentinel_pending_mask |= uint64_t{1} << idx;
            ++sentinel_pending_count;
        }
        return ok;
    }

    __aicore__ bool claim_sentinel_dynamic_chunk(bool tail_stream, uint32_t max_pending_after) {
        if (sentinel_dyn_exhausted) return true;
        const uint32_t T = io.run.shape.num_tokens;
        if (sentinel_pending_count >= max_pending_after) return true;
        const uint32_t headroom = max_pending_after - sentinel_pending_count;
        const uint32_t free_slots = kSentinelPendingWindow - sentinel_pending_count;
        uint32_t cap = headroom < free_slots ? headroom : free_slots;
        bool full_cached = false;
        if constexpr (requires { io.has_full_sentinel_meta(); }) {
            full_cached = io.has_full_sentinel_meta();
        }
        if (!full_cached) {
            const uint32_t meta_cap = sentinel_meta_max_tokens(io.run.shape.num_topk);
            if (cap > meta_cap) cap = meta_cap;
        }
        if (!cap) return true;

        const uint32_t dmode = ded_reduce_mode();
        if (is_combine_ded_static(dmode)) {
            if (sentinel_static_cursor >= sentinel_static_end) {
                sentinel_dyn_exhausted = true;
                return true;
            }
            const uint32_t stride = sentinel_static_stride ? sentinel_static_stride : 1u;
            const uint32_t avail = 1u + (sentinel_static_end - 1u - sentinel_static_cursor) / stride;
            const uint32_t count = avail < cap ? avail : cap;
            const uint32_t begin = sentinel_static_cursor;
            sentinel_static_cursor += count * stride;
            if (sentinel_static_cursor >= sentinel_static_end) sentinel_dyn_exhausted = true;
            return stride == 1u
                ? populate_sentinel_range(begin, count, full_cached)
                : populate_sentinel_strided(begin, stride, count, full_cached);
        }

        if (dmode == kCombineDedReduceShard8) {
            constexpr uint8_t kAllShardsDone =
                static_cast<uint8_t>((1u << kCombineReduceShardCount) - 1u);
            for (uint32_t attempt = 0u; attempt < kCombineReduceShardCount; ++attempt) {
                if (sentinel_shard_done_mask == kAllShardsDone) {
                    sentinel_dyn_exhausted = true;
                    return true;
                }
                const uint32_t s = sentinel_shard_cur & (kCombineReduceShardCount - 1u);
                const uint8_t s_bit = static_cast<uint8_t>(1u << s);
                if ((sentinel_shard_done_mask & s_bit) != 0u) {
                    sentinel_shard_cur = static_cast<uint8_t>((s + 1u) & (kCombineReduceShardCount - 1u));
                    continue;
                }
                const uint32_t s_lo =
                    static_cast<uint32_t>((uint64_t{T} * s) / kCombineReduceShardCount);
                const uint32_t s_hi =
                    static_cast<uint32_t>((uint64_t{T} * (s + 1u)) / kCombineReduceShardCount);
                const uint32_t s_len = s_hi - s_lo;
                if (s_len == 0u) {
                    sentinel_shard_done_mask |= s_bit;
                    sentinel_shard_cur = static_cast<uint8_t>((s + 1u) & (kCombineReduceShardCount - 1u));
                    continue;
                }
                const uint32_t cur_est = io.private_load_relaxed(p.sentinel_shard_cursor + s);
                if (cur_est >= s_len) {
                    sentinel_shard_done_mask |= s_bit;
                    sentinel_shard_cur = static_cast<uint8_t>((s + 1u) & (kCombineReduceShardCount - 1u));
                    continue;
                }
                const uint32_t rem = s_len - cur_est;
                uint32_t req = (rem > 32u) ? 8u : ((rem > 12u) ? 4u : 2u);
                if (req > rem) req = rem;
                if (req > cap) req = cap;
                if (!req) return true;
                const uint32_t off = io.private_atomic_add(p.sentinel_shard_cursor + s, req);
                if (off >= s_len) {
                    sentinel_shard_done_mask |= s_bit;
                    sentinel_shard_cur = static_cast<uint8_t>((s + 1u) & (kCombineReduceShardCount - 1u));
                    continue;
                }
                const uint32_t count = (s_len - off < req) ? (s_len - off) : req;
                if (off + count >= s_len) {
                    sentinel_shard_done_mask |= s_bit;
                    sentinel_shard_cur = static_cast<uint8_t>((s + 1u) & (kCombineReduceShardCount - 1u));
                }
                if (sentinel_shard_done_mask == kAllShardsDone) sentinel_dyn_exhausted = true;
                return populate_sentinel_range(s_lo + off, count, full_cached);
            }
            if (sentinel_shard_done_mask == kAllShardsDone) sentinel_dyn_exhausted = true;
            return true;
        }

        const uint32_t cur_est = io.private_load_relaxed(p.all_rank_ready);
        if (cur_est >= T) {
            sentinel_dyn_exhausted = true;
            return true;
        }
        const uint32_t rem_est = T - cur_est;
        const uint32_t active = g.reduce + (g.send > 1u ? g.send - 1u : 0u);
        const bool safe_tail = reduce_safe_stream_enabled();
        const uint32_t fine_thresh = active * kSentinelDynFineTailTokens;
        uint32_t req = kSentinelDynEarlyChunkTokens;
        if (!tail_stream) {
            if (rem_est <= fine_thresh) req = kSentinelDynFineTailTokens;
            else if (rem_est <= kSentinelDynTailThreshold) req = kSentinelDynMinTailChunk;
        } else if (safe_tail) {
            // Finer dynamic tail chunks (max 12, min 4, ultra-fine 2) eliminate
            // 47-core hoarding when data_done publishes ~9.4 us earlier under RO/0-SO.
            if (rem_est <= fine_thresh) {
                req = 2u;
            } else {
                req = (rem_est + active - 1u) / active;
                if (req < 4u) req = 4u;
                if (req > 12u) req = 12u;
            }
        } else {
            if (rem_est <= fine_thresh) {
                req = kSentinelDynFineTailTokens;
            } else {
                // Pure 32-bit ceiling division (no 64-bit udiv / __multi3).
                req = (rem_est + active - 1u) / active;
                if (req < kSentinelDynMinTailChunk) req = kSentinelDynMinTailChunk;
                if (req > kSentinelDynMaxTailChunk) req = kSentinelDynMaxTailChunk;
            }
        }
        if (req > cap) req = cap;
        if (!req) return true;
        const uint32_t begin = io.private_atomic_add(p.all_rank_ready, req);
        if (begin >= T) {
            sentinel_dyn_exhausted = true;
            return true;
        }
        const uint32_t count = (T - begin < req) ? (T - begin) : req;
        const bool ok = populate_sentinel_range(begin, count, full_cached);
        if (begin + count >= T) sentinel_dyn_exhausted = true;
        return ok;
    }

    __aicore__ bool init_sentinel_state(bool w_done, bool from_tail_wait) {
        const auto& run = io.run;
        sentinel_dynamic = w_done && workers > 1u && g.reduce >= 16u;
        sentinel_dyn_exhausted = (run.shape.num_tokens == 0u);
        sentinel_ever_hit = false;
        sentinel_pending_mask = 0u;
        sentinel_pending_count = 0u;
        sentinel_scan_cursor = 0u;
        sentinel_stage = 0u;
        sentinel_streak = (w_done && id > 0u && id < g.send && data_done) ? kSentinelBatchLimit : 0u;
        sentinel_any_launched = false;
        sentinel_static_cursor = 0u;
        sentinel_static_end = 0u;
        sentinel_static_stride = 1u;
        sentinel_shard_cur = (reduce_id != kNone)
            ? static_cast<uint8_t>(reduce_id & (kCombineReduceShardCount - 1u))
            : 0u;
        sentinel_shard_done_mask = 0u;
        if (sentinel_dynamic) {
            tokens = {0u, run.shape.num_tokens, 1u};
            next_token = 0u;
            sentinel_cursor = run.shape.num_tokens;
            sentinel_remaining = run.shape.num_tokens;
            const uint32_t dmode = ded_reduce_mode();
            if (is_combine_ded_static(dmode) && id >= g.send && reduce_id != kNone && reduce_count > 0u) {
                // 1:1 equal strided static partition across all 47 dedicated Reduce cores
                // (16R + 16W + 15SwiGLU): tok = reduce_id + k * reduce_count.
                // Eliminates both contiguous token-ID arrival skew and 3:2 R/W vs SwiGLU imbalance.
                sentinel_static_cursor = reduce_id;
                sentinel_static_stride = reduce_count;
                sentinel_static_end = run.shape.num_tokens;
                if (sentinel_static_cursor >= sentinel_static_end) sentinel_dyn_exhausted = true;
            }
            const bool borrowed_fused_w =
                is_fused_dc32(run) && workers > kFusedDispatchCombinePoolSize &&
                id >= kFusedDispatchCombinePoolSize;
            const uint32_t static_init_cap = 32u;
            if (!from_tail_wait && id >= g.send) {
                if (borrowed_fused_w) {
                    // Stage 16A: Borrowed Pool W / Pool S helpers pre-initialize
                    // DeviceIO + Engine + UB expect/map + sentinel_cache right after
                    // Pool W / Pool S finishes (0 us critical-path startup lag), then
                    // gate probing until routed_tail_ready / g_end (zero GMM interference).
                    // Native R cores [g.send, 32) already cleared 100% of the inactive
                    // bank at W_end, so skip reset_inactive_bank.
                    sentinel_ever_hit = true;
                    if constexpr (requires { io.preload_full_sentinel_meta(); }) {
                        io.preload_full_sentinel_meta();
                    }
                    const uint32_t w_init_cap = is_combine_ded_static(dmode)
                        ? static_init_cap
                        : kSentinelDynMinTailChunk;
                    if (!sentinel_dyn_exhausted &&
                        !claim_sentinel_dynamic_chunk(false, w_init_cap))
                        return false;
                    if (is_combine_ded_static(dmode)) {
                        bool handoff_now = (io.load_relaxed(run.regions.g_end) == run.epoch) ||
                                           (io.private_load_relaxed(p.data_done) == run.epoch);
                        if constexpr (requires { io.routed_tail_ready(); }) {
                            if (io.routed_tail_ready()) handoff_now = true;
                        }
                        borrowed_handoff_ready = handoff_now;
                    } else {
                        borrowed_handoff_ready = true;
                    }
                } else {
                    const uint32_t reset_workers = sentinel_reset_workers(run, workers);
                    io.reset_inactive_bank(id - g.send, reset_workers);
                    if constexpr (requires { io.preload_full_sentinel_meta(); }) {
                        io.preload_full_sentinel_meta();
                    }
                    const uint32_t r_init_cap = is_combine_ded_static(dmode)
                        ? static_init_cap
                        : ((dmode == kCombineDedReduceShard8) ? 8u : kSentinelDynEarlyChunkTokens);
                    if (!sentinel_dyn_exhausted &&
                        !claim_sentinel_dynamic_chunk(false, r_init_cap))
                        return false;
                }
            } else if (id > 0u && id < g.send) {
                // Legacy collab mode (ded_reduce_mode == 0): S1..S(send-1) pre-claim
                // their first dynamic chunk and preload the 28 KiB UB metadata table.
                if constexpr (requires { io.preload_full_sentinel_meta(); }) {
                    io.preload_full_sentinel_meta();
                }
                const uint32_t init_cap =
                    ((send_early_reduce_enabled() && !data_done) || reduce_safe_stream_enabled())
                        ? kSentinelDynMinTailChunk
                        : kSentinelDynMaxTailChunk;
                if (send_early_reduce_enabled() && !data_done) {
                    sentinel_ever_hit = true;
                }
                if (!sentinel_dyn_exhausted &&
                    !claim_sentinel_dynamic_chunk(data_done, init_cap))
                    return false;
            }
        } else {
            tokens = sentinel_reduce_range(id, workers, run.shape.num_tokens, run.flags);
            next_token = tokens.begin;
            sentinel_cursor = tokens.begin;
            sentinel_remaining = tokens.count();
            if (sentinel_remaining > 0u && !fill_sentinel_pending_batch()) return false;
            if (!from_tail_wait && id >= g.send) {
                if (!w_done && sentinel_remaining > 0u && sentinel_pending_mask) {
                    const uint32_t first_idx = first_set_bit(sentinel_pending_mask);
                    auto first_item = load_sentinel_item(first_idx);
                    const uint8_t prev_probed = first_item.probed;
                    const bool ready = io.probe_token_coarse(first_item.token, first_item.ids,
                                                             first_item.count, first_item.probed);
                    if (first_item.probed != prev_probed)
                        io.sentinel_cache()[first_idx].probed = first_item.probed;
                    if (!ready) io.sentinel_startup_backoff();
                }
                io.reset_inactive_bank(id - g.send, g.reduce);
            }
        }
        sentinel_initialized = true;
        reduce_ready = true;
        return true;
    }

    __aicore__ void publish_sentinel_reduce_done() {
        if (reduced) return;
        // Release barrier inside private_store orders all output_y MTE3 writes
        // and reduce_done[reduce_id] before S0 polls reduce_done or reduce_done_count.
        io.private_store(p.reduce_done + reduce_id, io.run.epoch);
        if (!atomic_free_finish_enabled()) {
            io.private_atomic_add(p.reduce_done_count, 1u);
        }
        reduced = true;
    }

    __aicore__ uint32_t run_sentinel_batch(uint64_t batch_mask, uint32_t shift,
                                           bool speculative_mode, bool allow_fallback) {
        if (!batch_mask) return 0u;
        sentinel_any_launched = true;
        uint64_t rot = shift ? ((batch_mask >> shift) | (batch_mask << (64u - shift))) : batch_mask;
        uint32_t cur_bit = first_set_bit(rot);
        rot &= ~(uint64_t{1} << cur_bit);
        uint32_t cur_idx = (cur_bit + shift) & 63u;
        SentinelItem cur = load_sentinel_item(cur_idx);
        io.prefetch(sentinel_stage, cur.token, cur.ids, cur.count);
        bool has_prev = false;
        bool stop_after_next = false;
        uint32_t consecutive_misses = 0u;
        uint32_t batch_hits = 0u;
        uint32_t prev_out = 0u;
        uint32_t prev_idx = 0u;
        uint32_t prev_token = 0u;
        uint32_t launched = 0u;
        for (;;) {
            const uint32_t cur_stage = sentinel_stage;
            const bool will_continue = (rot != 0ull) && !stop_after_next;
            uint32_t next_idx = 0u;
            SentinelItem next{};
            if (will_continue) {
                const uint32_t next_bit = first_set_bit(rot);
                rot &= ~(uint64_t{1} << next_bit);
                next_idx = (next_bit + shift) & 63u;
                next = load_sentinel_item(next_idx);
                io.prefetch(cur_stage ^ 1u, next.token, next.ids, next.count);
            }
            const uint32_t out = io.reduce_sentinel_launch(cur.token, cur.ids, cur.count);
            sentinel_stage = cur_stage ^ 1u;
            if (has_prev) {
                const bool hit = io.reduce_sentinel_commit(prev_token, prev_out);
                if (hit) {
                    sentinel_pending_mask &= ~(uint64_t{1} << prev_idx);
                    if (sentinel_pending_count) --sentinel_pending_count;
                    if (!sentinel_dynamic && sentinel_remaining) --sentinel_remaining;
                    ++sentinel_streak;
                    ++batch_hits;
                    consecutive_misses = 0u;
                } else {
                    ++consecutive_misses;
                    if (allow_fallback) {
                        if (speculative_mode) {
                            if (consecutive_misses >= 2u) {
                                sentinel_streak = 0u;
                                stop_after_next = true;
                            }
                        } else {
                            sentinel_streak = 0u;
                        }
                    }
                }
                if (send_early_reduce_enabled() && (!data_done || !notified)) {
                    poll_tail_send_finish();
                    if (failed) return batch_hits;
                }
            }
            prev_out = out;
            prev_idx = cur_idx;
            prev_token = cur.token;
            has_prev = (out != kNone);
            sentinel_scan_cursor = (cur_idx + 1u) & 63u;
            ++launched;
            if (!will_continue) break;
            if ((launched & 7u) == 0u && io.local_stopped(true)) stop_after_next = true;
            cur_idx = next_idx;
            cur = next;
        }
        if (has_prev) {
            const bool hit = io.reduce_sentinel_commit(prev_token, prev_out);
            if (hit) {
                sentinel_pending_mask &= ~(uint64_t{1} << prev_idx);
                if (sentinel_pending_count) --sentinel_pending_count;
                if (!sentinel_dynamic && sentinel_remaining) --sentinel_remaining;
                ++sentinel_streak;
                ++batch_hits;
            } else if (allow_fallback) {
                ++consecutive_misses;
                if (!speculative_mode || consecutive_misses >= 2u) {
                    sentinel_streak = 0u;
                }
            }
            if (send_early_reduce_enabled() && (!data_done || !notified)) {
                poll_tail_send_finish();
            }
        }
        return batch_hits;
    }

    __aicore__ void reduce_sentinel() {
        const auto& run = io.run;
        if (!reduce_ready) {
            // 5-pool dynamic sentinel Reduce (Stage 15U/16A/18): native R cores
            // reset the inactive bank (or zero output_y when F == 1) at W_end and
            // begin anchor-probed pre-G_end streaming; S1..S(send-1) and borrowed
            // Pool W helpers join via atomic chunk stealing. Standalone (w_end !=
            // epoch) preserves static Stage 15E strided assignment.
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
                if (!init_sentinel_state(w_done, false)) return;
            }
        }

        if (!borrowed_handoff_ready) {
            bool handoff_now = false;
            for (uint32_t sp = 0u; sp < 16u; ++sp) {
                if constexpr (requires { io.routed_tail_ready(); }) {
                    if (io.routed_tail_ready()) { handoff_now = true; break; }
                }
                if (io.load_relaxed(run.regions.g_end) == run.epoch ||
                    io.private_load_relaxed(p.data_done) == run.epoch) {
                    handoff_now = true;
                    break;
                }
                if constexpr (requires { io.sentinel_handoff_backoff(); }) {
                    io.sentinel_handoff_backoff();
                } else {
                    io.sentinel_backoff();
                }
            }
            if (!handoff_now) return;
            io.acquire_barrier();
            borrowed_handoff_ready = true;
        }

        if (io.uses_shared_atomic_y() &&
            io.private_load_relaxed(p.output_y_zero_done) < sentinel_reset_workers(run, workers)) {
            io.sentinel_backoff();
            return;
        }
        if (sentinel_dynamic) {
            if (io.local_stopped(true)) return;
            const bool is_sender = (id > 0u && id < g.send);
            if (send_early_reduce_enabled() && (!data_done || !notified)) {
                poll_tail_send_finish();
                if (failed) return;
            }
            const bool safe_stream = reduce_safe_stream_enabled();
            const uint32_t dmode = ded_reduce_mode();
            auto check_zero_probe_ready = [&]() __aicore__ -> bool {
                if (is_sender) return data_done;
                if (id >= g.send) {
                    const uint32_t s_peer = (id - g.send) % g.send;
                    if ((io.private_load_relaxed(p.data_done + s_peer) == run.epoch) ||
                        (io.private_load_relaxed(p.data_done) == run.epoch)) {
                        return true;
                    }
                    // Promote to speculative zero-probe ping-pong (guarded by safe_stream
                    // 2-miss SIMT fallback) as soon as g_end flips after first hit,
                    // eliminating the ~4.6 us post-g_end / pre-dd probe gap on slowest cores.
                    if (is_combine_ded_static(dmode) && sentinel_ever_hit &&
                        (io.load_relaxed(run.regions.g_end) == run.epoch)) {
                        return true;
                    }
                }
                return false;
            };
            bool zero_probe_stream = check_zero_probe_ready();
            if (!zero_probe_stream) {
                // Pre-data_done early streaming on R/W/S:
                // Under ded_reduce static modes (2/3), all 21-22 strided tokens are
                // preloaded in UB and promote to speculative zero-probe ping-pong at
                // g_end (eliminating the ~4.6 us post-g_end / pre-dd probe gap).
                //   - R0..R15 pre-arrival fix: rotate 4-bit anchor across all pending
                //     tokens AND wake immediately on routed_tail_ready or shared
                //     first_arrival (p.all_rank_ready == epoch), eliminating +18 us
                //     R0_15 C_PreArrivalWait oversleep stragglers!
                //   - mode 2 (ded2_fix_par): 6-way parallel SIMT probe + probed cache always
                //   - mode 3 (ded3_fix_ser_pre_g): serial early-break + probed cache before
                //     g_end (zero SharedGMM2 HBM burst), 6-way parallel + zero-probe at g_end.
                const bool ded_static = is_combine_ded_static(dmode);
                const uint32_t pre_refill_wm = (dmode == kCombineDedReduceShard8)
                    ? 2u
                    : (ded_static ? 4u : kSentinelDynMinTailChunk);
                const uint32_t pre_max_pend = (dmode == kCombineDedReduceShard8)
                    ? 10u
                    : (ded_static ? 32u : (kSentinelDynEarlyChunkTokens + kSentinelDynMinTailChunk));
                const uint32_t max_pre_iters = safe_stream ? 8u : 1u;
                for (uint32_t pre_it = 0u; pre_it < max_pre_iters; ++pre_it) {
                    if (sentinel_pending_count <= pre_refill_wm && !sentinel_dyn_exhausted) {
                        if (!claim_sentinel_dynamic_chunk(false, pre_max_pend))
                            return;
                    }
                    if (sentinel_pending_mask == 0ull) {
                        if (sentinel_dyn_exhausted) break;
                        return;
                    }
                    const bool g_ended = (io.load_relaxed(run.regions.g_end) == run.epoch);
                    if (ded_static && !sentinel_ever_hit) {
                        bool arrived_any = (io.private_load_relaxed(p.all_rank_ready) == run.epoch);
                        if constexpr (requires { io.routed_tail_ready(); }) {
                            if (io.routed_tail_ready()) arrived_any = true;
                        }
                        if (arrived_any || g_ended) sentinel_ever_hit = true;
                    }
                    const uint32_t shift = sentinel_scan_cursor & 63u;
                    uint64_t probe_mask = sentinel_pending_mask;
                    if (!sentinel_ever_hit && !g_ended) {
                        const uint32_t anchor_limit =
                            (run.shape.num_shared_experts && !io.uses_shared_atomic_y()) ? 1u : 4u;
                        uint64_t rot = (ded_static && shift)
                            ? ((sentinel_pending_mask >> shift) | (sentinel_pending_mask << (64u - shift)))
                            : sentinel_pending_mask;
                        probe_mask = 0u;
                        uint32_t last_idx = shift;
                        for (uint32_t a = 0u; a < anchor_limit && rot != 0ull; ++a) {
                            const uint32_t bit = first_set_bit(rot);
                            rot &= ~(uint64_t{1} << bit);
                            const uint32_t idx = ded_static ? ((bit + shift) & 63u) : bit;
                            probe_mask |= uint64_t{1} << idx;
                            last_idx = idx;
                        }
                        if (ded_static) sentinel_scan_cursor = (last_idx + 1u) & 63u;
                    }
                    uint64_t ready_mask = 0u;
                    const bool use_par_probe =
                        (dmode != kCombineDedReduceStaticW32) || g_ended;
                    bool simt_ok = false;
                    if constexpr (requires { io.probe_sentinel_mask(0ull, ready_mask, true); }) {
                        simt_ok = io.probe_sentinel_mask(probe_mask, ready_mask, use_par_probe);
                    } else {
                        simt_ok = io.probe_sentinel_mask(probe_mask, ready_mask);
                    }
                    if (!simt_ok) {
                        // CPU fallback when SIMT VF is unavailable.
                        uint64_t rot = probe_mask;
                        auto* cache = io.sentinel_cache();
                        while (rot) {
                            const uint32_t idx = first_set_bit(rot);
                            rot &= ~(uint64_t{1} << idx);
                            auto item = load_sentinel_item(idx);
                            const uint8_t prev_probed = item.probed;
                            const bool ready = io.probe_token_coarse(item.token, item.ids, item.count, item.probed);
                            if (item.probed != prev_probed) cache[idx].probed = item.probed;
                            if (ready) ready_mask |= uint64_t{1} << idx;
                        }
                    }
                    if (ready_mask != 0ull) {
                        const bool was_first = !sentinel_ever_hit;
                        sentinel_ever_hit = true;
                        if (ded_static && was_first) {
                            io.private_store_relaxed(p.all_rank_ready, run.epoch);
                        }
                        if (was_first && simt_ok && probe_mask != sentinel_pending_mask) {
                            uint64_t full_ready = 0u;
                            bool full_ok = false;
                            if constexpr (requires { io.probe_sentinel_mask(0ull, full_ready, true); }) {
                                full_ok = io.probe_sentinel_mask(sentinel_pending_mask, full_ready, use_par_probe);
                            } else {
                                full_ok = io.probe_sentinel_mask(sentinel_pending_mask, full_ready);
                            }
                            if (full_ok) ready_mask = full_ready;
                        }
                        if (ready_mask != 0ull) {
                            run_sentinel_batch(ready_mask, shift, false, false);
                        }
                        if (sentinel_pending_mask == 0ull && sentinel_dyn_exhausted) break;
                        if (dmode != 0u && check_zero_probe_ready()) {
                            zero_probe_stream = true;
                            break;
                        }
                        if (pre_it + 1u < max_pre_iters) {
                            if (io.local_stopped(true)) return;
                            if (is_sender && send_early_reduce_enabled() && (!data_done || !notified)) {
                                poll_tail_send_finish();
                                if (failed || data_done) return;
                            }
                            continue;
                        }
                        return;
                    } else {
                        if (dmode != 0u && check_zero_probe_ready()) {
                            zero_probe_stream = true;
                            break;
                        }
                        if (!sentinel_ever_hit && !g_ended) {
                            io.sentinel_pre_arrival_backoff();
                        } else if (!g_ended && !(send_early_reduce_enabled() && !data_done)) {
                            io.sentinel_backoff();
                            io.sentinel_backoff();
                        } else {
                            io.sentinel_backoff();
                        }
                        if (send_early_reduce_enabled() && (!data_done || !notified)) {
                            poll_tail_send_finish();
                        }
                        return;
                    }
                }
                if (!zero_probe_stream && (sentinel_pending_mask != 0ull || !sentinel_dyn_exhausted)) {
                    return;
                }
            }
            if (zero_probe_stream) {
                // Stage 15V/16B post-data_done: stay inside reduce_sentinel() across
                // refills and run zero-probe speculative ping-pong (with safe_stream
                // 2-miss fallback to 1-warp 4B SIMT probe).
                if (dmode != 0u && sentinel_ever_hit && sentinel_streak < 2u) {
                    sentinel_streak = 2u;
                }
                const uint32_t refill_wm = (dmode == kCombineDedReduceShard8)
                    ? 2u
                    : (is_combine_ded_static(dmode)
                           ? 31u
                           : (safe_stream ? 4u : kSentinelDynTailRefillWatermark));
                const uint32_t max_pend = (dmode == kCombineDedReduceShard8)
                    ? 10u
                    : (is_combine_ded_static(dmode)
                           ? 32u
                           : (safe_stream ? 16u : kSentinelPendingWindow));
                uint32_t empty_spins = 0u;
                for (;;) {
                    if (sentinel_pending_count <= refill_wm && !sentinel_dyn_exhausted) {
                        if (!claim_sentinel_dynamic_chunk(true, max_pend)) return;
                    }
                    if (sentinel_pending_mask == 0ull) {
                        if (sentinel_dyn_exhausted) break;
                        if (io.local_stopped(true)) return;
                        continue;
                    }
                    const uint32_t shift = sentinel_scan_cursor & 63u;
                    uint32_t hits = 0u;
                    if (!safe_stream || sentinel_streak >= 2u) {
                        hits = run_sentinel_batch(sentinel_pending_mask, shift, true, safe_stream);
                    } else {
                        uint64_t ready_mask = 0u;
                        const bool simt_ok = io.probe_sentinel_mask(sentinel_pending_mask, ready_mask);
                        if (!simt_ok) {
                            uint64_t rot = sentinel_pending_mask;
                            auto* cache = io.sentinel_cache();
                            while (rot) {
                                const uint32_t idx = first_set_bit(rot);
                                rot &= ~(uint64_t{1} << idx);
                                auto item = load_sentinel_item(idx);
                                const uint8_t prev_probed = item.probed;
                                const bool ready = io.probe_token_coarse(item.token, item.ids, item.count, item.probed);
                                if (item.probed != prev_probed) cache[idx].probed = item.probed;
                                if (ready) ready_mask |= uint64_t{1} << idx;
                            }
                        }
                        if (ready_mask != 0ull) {
                            hits = run_sentinel_batch(ready_mask, shift, false, false);
                        }
                    }
                    if (hits > 0u) {
                        sentinel_ever_hit = true;
                        empty_spins = 0u;
                    } else if (safe_stream) {
                        sentinel_streak = 0u;
                    }
                    if (sentinel_pending_mask == 0ull) {
                        if (sentinel_dyn_exhausted) break;
                        if (io.local_stopped(true)) return;
                        continue;
                    }
                    if (sentinel_pending_count <= refill_wm && !sentinel_dyn_exhausted) {
                        if (io.local_stopped(true)) return;
                        continue;
                    }
                    if (hits == 0u) {
                        if (safe_stream) {
                            if (++empty_spins >= 16u || io.local_stopped(true)) return;
                            if constexpr (requires { io.reduce_tail_backoff(); }) {
                                io.reduce_tail_backoff();
                            } else {
                                io.sentinel_backoff();
                            }
                            continue;
                        }
                        io.sentinel_backoff();
                        return;
                    }
                    if (!safe_stream) return;
                }
            }
            sentinel_remaining = 0u;
        } else if (sentinel_remaining > 0u) {
            if (io.local_stopped(true)) return;
            if (!fill_sentinel_pending_batch()) return;
            const uint32_t shift = sentinel_scan_cursor & 63u;

            if (sentinel_remaining > 0u) {
                // Standalone (locked Stage 15E).
                const bool speculative = sentinel_streak >= kSentinelBatchLimit;
                uint64_t batch_mask = 0u;
                if (speculative) {
                    batch_mask = sentinel_pending_mask;
                } else {
                    uint32_t n = 0u;
                    uint64_t rot = shift ? ((sentinel_pending_mask >> shift) | (sentinel_pending_mask << (64u - shift)))
                                         : sentinel_pending_mask;
                    uint32_t last_idx = sentinel_scan_cursor;
                    auto* cache = io.sentinel_cache();
                    while (rot && n < kSentinelBatchLimit) {
                        const uint32_t bit = first_set_bit(rot);
                        rot &= ~(uint64_t{1} << bit);
                        const uint32_t idx = (bit + shift) & 63u;
                        last_idx = idx;
                        auto item = load_sentinel_item(idx);
                        const uint8_t prev_probed = item.probed;
                        const bool ready = io.probe_token_coarse(item.token, item.ids, item.count, item.probed);
                        if (item.probed != prev_probed) cache[idx].probed = item.probed;
                        if (ready) {
                            batch_mask |= uint64_t{1} << idx;
                            ++n;
                        }
                    }
                    sentinel_scan_cursor = (last_idx + 1u) & 63u;
                }
                if (batch_mask) {
                    run_sentinel_batch(batch_mask, shift, speculative, true);
                } else {
                    io.sentinel_backoff();
                    return;
                }
            }
        }

        if (sentinel_remaining == 0u) {
            prefetch_primed = false;
            if (ded_reduce_enabled()) {
                // Overlap final stop-flag DDR reads with PIPE_MTE3 output_y drain
                // on the slowest Reduce core (~0.35 us saved before reduce_done).
                const bool stopped_exit = worker_stopped(StopSite::reduce);
                io.finish_reduce();
                sentinel_stage = 0u;
                sentinel_any_launched = false;
                if (stopped_exit) return;
            } else {
                io.finish_reduce();
                sentinel_stage = 0u;
                sentinel_any_launched = false;
                if (worker_stopped(StopSite::reduce)) return;
            }
            publish_sentinel_reduce_done();
            if (send_early_reduce_enabled() && (!data_done || !notified)) {
                poll_tail_send_finish();
            } else if (id > 0u && id < g.send && ready_posted && !notified) {
                if (!io.drained()) io.service();
                if (io.transport_error()) {
                    fail(ErrorCode::kTransportFailure, ObjectKind::kCommQueue, id, 0, io.transport_error());
                    return;
                }
                if (io.drained()) {
                    io.private_store(p.notify_done + id, io.run.epoch);
                    if (!atomic_free_finish_enabled()) {
                        io.private_atomic_add(p.notify_done_count, 1u);
                    }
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
                    if (!atomic_free_finish_enabled()) {
                        io.private_atomic_add(p.notify_done_count, 1u);
                    }
                    notified = true;
                }
            }
        }
    }

    __aicore__ Progress step() {
        const bool s0_final_wait = fast_finish_enabled() && id == 0u && notified && reduced &&
                                   is_sentinel_reduce() && !failed;
        const bool tight_tail_entry = fast_finish_enabled() && is_sentinel_reduce() && !failed &&
                                      io.supports_simt_batch() && (id == 0u || reduced) &&
                                      !data_done && d_ended && submitted == total_blocks &&
                                      !push.active && io.mte_idle();
        if (id < g.send && !s0_final_wait && !tight_tail_entry) {
            io.service();
            if (io.transport_error())
                fail(ErrorCode::kTransportFailure, ObjectKind::kCommQueue, id, 0, io.transport_error());
        }
        if (id == 0u) scan_errors();
        const bool early_send_tail_pre = send_early_reduce_enabled() && !data_done && d_ended &&
                                         submitted == total_blocks && !push.active && io.mte_idle();
        const bool can_reduce = workers == 1u || id >= g.send ||
                                (id > 0u && (ready_posted || early_send_tail_pre) && io.mte_idle());
        const bool batch = workers > 1u && can_reduce && reduce_ready && !reduced;
        const bool s0_fast_stop = s0_final_wait && ((s0_wait_steps++ & 7u) != 7u);
        const bool step_stopped = s0_fast_stop
            ? (io.local_stopped(true) ||
               (workers > 1u && io.uses_aggregated_stop() &&
                io.private_load_relaxed(p.any_error) == io.run.epoch))
            : worker_stopped(batch ? StopSite::reduce : StopSite::step);
        if (failed || step_stopped) {
            if (id == 0u && workers > 1u && io.uses_aggregated_stop() && !pool_stop_published) {
                io.private_store(p.pool_stop, io.run.epoch);
                pool_stop_published = true;
            }
            prefetch_primed = false;
            io.finish_reduce();
            if (!io.mte_idle()) io.drain_mte(DrainReason::abort);
            if constexpr (requires { io.flush_unsignaled_cqe(); }) {
                io.flush_unsignaled_cqe();
            }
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
                    if (!io.drained()) {
                        if constexpr (requires { io.flush_unsignaled_cqe(); }) {
                            io.flush_unsignaled_cqe();
                        }
                        const bool tight_tail_poll = fast_finish_enabled() && is_sentinel_reduce() &&
                                                     io.supports_simt_batch() && (id == 0u || reduced);
                        if (tight_tail_poll) {
                            const uint32_t slots_now = io.run.shape.num_block_slots;
                            for (uint32_t tspin = 0u; tspin < 64u && !io.drained(); ++tspin) {
                                io.poll_data_tail();
                                if (io.transport_error() || io.drained()) break;
                                if (id == 0u && !releases_done && total_blocks <= slots_now &&
                                    io.load_relaxed(io.run.regions.g_end) == io.run.epoch) {
                                    io.acquire_barrier();
                                    if (slots_now) {
                                        const uint32_t q = total_blocks / slots_now;
                                        const uint32_t r = total_blocks % slots_now;
                                        if constexpr (requires { io.bulk_store_block_free(0u, 0u, 0u); }) {
                                            io.bulk_store_block_free(slots_now, q, r);
                                        } else {
                                            for (uint32_t s = 0u; s < slots_now; ++s) {
                                                io.store_relaxed(io.run.regions.block_free, s, q + (s < r ? 1u : 0u));
                                            }
                                        }
                                        final_free = slots_now;
                                    }
                                    final_blocks = total_blocks;
                                    releases_done = true;
                                }
                                if ((tspin & 15u) == 15u &&
                                    (io.local_stopped() ||
                                     (workers > 1u && io.uses_aggregated_stop() &&
                                      io.private_load_relaxed(p.any_error) == io.run.epoch))) {
                                    break;
                                }
                                if constexpr (requires { io.fast_send_backoff(); }) {
                                    io.fast_send_backoff();
                                }
                            }
                        } else {
                            io.poll_data_tail();
                        }
                    }
                    if (io.transport_error())
                        fail(ErrorCode::kTransportFailure, ObjectKind::kCommQueue, id, 0, io.transport_error());
                    else retire(step_stop_clean);
                    // One-shot UB plan / sentinel cache prebuild on S1..S(send-1)
                    // while waiting for URMA CQE drain (all blocks submitted and
                    // MTE idle, so kPlanCacheOffset and kScratchBytes are free;
                    // zero all_ready polling so DDR/NIC wire is undisturbed).
                    if (!failed && id == 0u && fast_finish_enabled() &&
                        is_sentinel_reduce() && !releases_done &&
                        total_blocks <= io.run.shape.num_block_slots &&
                        io.load_relaxed(io.run.regions.g_end) == io.run.epoch) {
                        // P0-2: Pool D/W/S/G are all finished once g_end == epoch and
                        // total_blocks <= slots (no ring wraparound). Pre-write final
                        // block_free[0..slots-1] inside S0's idle tail_wait so zero
                        // block_free stores are exposed after reduce_done on slowest rank!
                        io.acquire_barrier();
                        const uint32_t slots_now = io.run.shape.num_block_slots;
                        if (slots_now) {
                            const uint32_t q = total_blocks / slots_now;
                            const uint32_t r = total_blocks % slots_now;
                            if constexpr (requires { io.bulk_store_block_free(0u, 0u, 0u); }) {
                                io.bulk_store_block_free(slots_now, q, r);
                            } else {
                                for (uint32_t s = 0u; s < slots_now; ++s) {
                                    io.store_relaxed(io.run.regions.block_free, s, q + (s < r ? 1u : 0u));
                                }
                            }
                            final_free = slots_now;
                        }
                        final_blocks = total_blocks;
                        releases_done = true;
                    }
                    if (!failed && id > 0u && !reduced) {
                        if (is_sentinel_reduce()) {
                            if (!sentinel_initialized &&
                                io.load_relaxed(io.run.regions.w_end) == io.run.epoch &&
                                io.load_relaxed(io.run.regions.route_ready) == io.run.epoch) {
                                io.acquire_barrier();
                                init_sentinel_state(true, true);
                            }
                        } else if (!collab_preplanned && should_prebuild_plans() &&
                                   tokens.stride == 1u &&
                                   next_token + planned < tokens.end &&
                                   io.load_relaxed(io.run.regions.route_ready) == io.run.epoch) {
                            io.acquire_barrier();
                            if (prepare_contiguous_plans() || failed) collab_preplanned = true;
                        }
                    }
                } else {
                    step_stop_clean = false;
                    advance_push();
                    if (!failed && fast_finish_enabled() && !data_done &&
                        d_ended && submitted == total_blocks && !push.active && io.mte_idle() &&
                        (id == 0u || atomic_free_finish_enabled())) {
                        if (!io.drained()) {
                            if constexpr (requires { io.flush_unsignaled_cqe(); }) {
                                io.flush_unsignaled_cqe();
                            }
                            io.poll_data_tail();
                        }
                        if (io.transport_error())
                            fail(ErrorCode::kTransportFailure, ObjectKind::kCommQueue, id, 0, io.transport_error());
                        else retire(false);
                    }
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
            if (!failed && !releases_done && id < slots &&
                !(is_sentinel_reduce() && (data_done || can_skip_shared_before_g_done(slots)))) {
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
        const bool early_send_tail = send_early_reduce_enabled() && !data_done && d_ended &&
                                     submitted == total_blocks && !push.active && io.mte_idle();
        const bool ready_for_reduce = workers == 1u || id >= g.send ||
                                      (id > 0u && (ready_posted || early_send_tail) && io.mte_idle());
        if (!failed && ready_for_reduce && !reduced) reduce();
        // Step A3: In sentinel mode, non-S0 workers have zero post-reduce obligations
        // once reduce_done + atomic_add(reduce_done_count) (and notify_done for S1..S15)
        // are published. Exit immediately instead of polling S0's c_end broadcast.
        if (!failed && is_sentinel_reduce() && id > 0u && reduced) {
            if (id < g.send && data_done && notified) releases_done = true;
            if (id >= g.send || (data_done && notified && releases_done)) {
                return Progress::complete;
            }
        }
        if (id == 0u && !failed && notified && reduced) {
            const uint32_t slots = io.run.shape.num_block_slots;
            bool finish_ready = advance_finish();
            const uint32_t max_spins = is_sentinel_reduce() ? 4096u : 64u;
            const uint32_t stop_mask = is_sentinel_reduce() ? 63u : 15u;
            for (uint32_t spin = 0u; !finish_ready && spin < max_spins; ++spin) {
                if ((spin & stop_mask) == 0u &&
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
            const bool finish_stopped = is_sentinel_reduce()
                ? (io.local_stopped(true) ||
                   (workers > 1u && io.uses_aggregated_stop() &&
                    io.private_load_relaxed(p.any_error) == io.run.epoch))
                : worker_stopped(StopSite::finish);
            if (finish_ready && io.drained() && !finish_stopped) {
                if (is_sentinel_reduce() && !releases_done && slots) {
                    const uint32_t q = final_blocks / slots;
                    const uint32_t r = final_blocks % slots;
                    if constexpr (requires { io.bulk_store_block_free(0u, 0u, 0u); }) {
                        io.bulk_store_block_free(slots, q, r);
                    } else {
                        for (uint32_t s = 0u; s < slots; ++s) {
                            io.store_relaxed(io.run.regions.block_free, s, q + (s < r ? 1u : 0u));
                        }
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
