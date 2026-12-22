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
    uint32_t release_cursor = 0, rows_since_stop = 0;
    uint32_t hits[(kMaxRanks + 31u) / 32u]{};
    bool data_done = false, all_data_done = false, ready_posted = false, notified = false, releases_done = false;
    bool cross_ready_posted = false, mte_done_local = false, all_mte_done = false, local_ready_posted = false;
    bool wave_reduce_mode = false, wave_send_checked = false, wave_send_active = false, wave_ack_pending = false;
    bool wave_mte_local_done = false, wave_mte_all_done = false;
    bool wave_ready_flags[kNumWaves]{};
    bool reduce_ready = false, reduced = false, failed = false;
    bool d_ended = false, first_data_flushed = false, notify_local_pass = false;
    uint32_t total_blocks = kNone, piggyback_peer = 0u, mte_notify_peer = 0u;
    uint32_t cur_wave = 0u, wave_plan_wave = 0u, wave_plan_next = 0u, plans_fenced = 0u;
    uint32_t wave_issued = 0u, wave_mte_step = 0u, wave_mte_peer = 0u, wave_block_count = 0u;
    uint64_t wave_all_goal = 0u;
    PreparedBlock wave_blocks[kMaxWaveBlocks]{};
    uint32_t wave_hits[kNumWaves][(kMaxRanks + 31u) / 32u]{};
    uint32_t wave_mte_hits[kNumWaves][(kMaxAIVCores + 31u) / 32u]{};
    uint32_t data_done_hits[(kMaxAIVCores + 31u) / 32u]{};
    uint32_t mte_done_hits[(kMaxAIVCores + 31u) / 32u]{};
    uint32_t notify_hits[(kMaxAIVCores + 31u) / 32u]{};
    uint32_t reduce_hits[(kMaxAIVCores + 31u) / 32u]{};
    uint32_t final_blocks = 0, final_free = 0;
    bool finish_started = false, final_notifies = false, final_reduces = false, final_ready = false;

    __aicore__ Engine(IO& adapter, uint32_t local_id, uint32_t pool_size)
        : io(adapter), id(local_id), workers(pool_size), g(groups(pool_size)),
          p(private_layout(io.run.shape.num_block_slots, pool_size, io.run.shape.num_ranks)),
          reduce_id(reduce_slot(local_id, pool_size)), reduce_count(reduce_workers(pool_size)),
          tokens((wave_reduce_enabled(io.run.shape, pool_size) && adapter.ready_senders() > 1u)
                 ? wave_reduce_range(local_id, pool_size, io.run.shape.num_tokens,
                                     io.run.shape.num_max_tokens_per_rank, 0u)
                 : reduce_range(local_id, pool_size, io.run.shape.num_tokens)),
          next_token(tokens.begin), next_peer(local_id),
          wave_reduce_mode(wave_reduce_enabled(io.run.shape, pool_size) && adapter.ready_senders() > 1u),
          reduced(reduce_id == kNone), mte_notify_peer(local_id),
          wave_plan_next(tokens.begin) {}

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

    __aicore__ bool all_ready() {
        const uint32_t senders = io.ready_senders();
        bool fast_ready = false;
        if (io.poll_all_ready_fast(0u, senders, fast_ready)) {
            if (!fast_ready) return false;
            io.acquire_barrier();
            io.observed_ready(0u);
            return true;
        }
        bool ready = true;
        for (uint32_t k = 0; k < io.run.shape.num_ranks; ++k) {
            const uint32_t bit = uint32_t{1} << (k % 32u);
            if (!(hits[k / 32u] & bit)) {
                bool peer_ready = true;
                for (uint32_t w = 0u; w < senders; ++w) {
                    if (io.load_ready_word(k, w) != io.run.epoch) {
                        peer_ready = false;
                        break;
                    }
                }
                if (!peer_ready) {
                    ready = false;
                    continue;
                }
                hits[k / 32u] |= bit;
                io.observed_ready(k);
            }
        }
        if (ready) io.acquire_barrier();
        return ready;
    }

    __aicore__ bool wave_ready(uint32_t wave) {
        if (wave + 1u == kNumWaves) return all_ready();
        const uint32_t senders = io.ready_senders();
        const uint32_t wb = wave_ctrl_word_base(wave);
        bool fast_ready = false;
        if (io.poll_all_ready_fast(wb, senders, fast_ready)) {
            if (!fast_ready) return false;
            io.acquire_barrier();
            if (wave == 0u) io.observed_ready(0u);
            return true;
        }
        bool ready = true;
        for (uint32_t k = 0u; k < io.run.shape.num_ranks; ++k) {
            const uint32_t bit = uint32_t{1} << (k % 32u);
            if (!(wave_hits[wave][k / 32u] & bit)) {
                bool peer_ready = true;
                for (uint32_t w = 0u; w < senders; ++w) {
                    if (io.load_ready_word(k, wb + w) != io.run.epoch &&
                        io.load_ready_word(k, w) != io.run.epoch) {
                        peer_ready = false;
                        break;
                    }
                }
                if (!peer_ready) {
                    ready = false;
                    continue;
                }
                wave_hits[wave][k / 32u] |= bit;
                if (wave == 0u) io.observed_ready(k);
            }
        }
        if (ready) io.acquire_barrier();
        return ready;
    }

    __aicore__ uint32_t expected(uint32_t s, uint32_t blocks) const {
        return s < blocks ? 1u + (blocks - 1u - s) / io.run.shape.num_block_slots : 0u;
    }

    __aicore__ bool collect_private(uint64_t first, uint32_t count, uint32_t* mask) {
        bool complete = true;
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t bit = uint32_t{1} << (i % 32u);
            if (mask[i / 32u] & bit) continue;
            if (io.private_load_relaxed(first + i) == io.run.epoch) mask[i / 32u] |= bit;
            else complete = false;
        }
        if (complete) io.acquire_barrier();
        return complete;
    }
    __aicore__ bool advance_finish() {
        if (!finish_started) {
            if (!check_d_end()) return false;
            final_blocks = total_blocks;
            finish_started = true;
        }
        if (!final_notifies) final_notifies = collect_private(p.notify_done, g.send, notify_hits);
        if (!final_reduces) final_reduces = collect_private(p.reduce_done, reduce_count, reduce_hits);
        if (!final_ready) final_ready = reduce_ready || all_ready();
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
        if (io.stopped(StopSite::ack)) return false;
        rows_since_stop = 0;
        io.release_barrier();
        write_ack_relaxed(b);
        return true;
    }

    __aicore__ bool retire(bool step_stop_clean = false) {
        if (wave_ack_pending && io.mte_idle() && io.completed(wave_all_goal)) {
            if (step_stop_clean ? io.local_stopped() : io.stopped(StopSite::ack)) return false;
            rows_since_stop = 0;
            io.release_barrier();
            for (uint32_t k = 0u; k < wave_block_count; ++k) write_ack_relaxed(wave_blocks[k].block);
            wave_ack_pending = false;
        }
        if (!pending_count || !io.completed(pending[head].goal)) return true;
        if (step_stop_clean ? io.local_stopped() : io.stopped(StopSite::ack)) return false;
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
                ++next_block;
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
        return !d_ended || total_blocks > io.run.shape.num_block_slots || total_blocks > kPendingBlocks;
    }

    // In-order batch probe: amortize acquire_barrier() and prepare_rows() MTE2
    // fence across up to kRowBatchBlocks consecutive ready blocks that fit in
    // the UB row cache (e.g., 12 x 320 B = 3840 B <= 3968 B on EP32 8-Send).
    __aicore__ uint32_t probe_batch(uint32_t slots, uint32_t limit, uint32_t max_blocks,
                                    PreparedBlock* out) {
        const auto& shape = io.run.shape;
        if (max_blocks > kRowBatchBlocks) max_blocks = kRowBatchBlocks;
        if (max_blocks > slots) max_blocks = slots;
        uint32_t ready_slots[kRowBatchBlocks]{};
        uint32_t ready_count = 0;
        for (uint32_t k = 0; k < max_blocks; ++k) {
            const uint32_t b = next_block + k;
            if (b >= limit) break;
            const uint32_t s = block_slot(b, slots);
            const uint32_t wanted = block_gen(b, slots);
            const uint32_t ready = io.load_relaxed(io.run.regions.plan_ready, s);
            if (ready < wanted) break;
            if (ready != wanted) {
                fail(ErrorCode::kGenerationError, ObjectKind::kLogicalBlock, s, wanted, ready);
                return 0;
            }
            const uint32_t done = io.load_relaxed(io.run.regions.g_done, s);
            if (done > ready) {
                fail(ErrorCode::kGenerationError, ObjectKind::kLogicalBlock, s, ready, done);
                return 0;
            }
            if (done != ready) break;
            ready_slots[ready_count++] = s;
        }
        if (!ready_count) return 0;
        io.acquire_barrier();
        uint32_t count = 0, ub_used = 0;
        for (uint32_t k = 0; k < ready_count; ++k) {
            const uint32_t b = next_block + k;
            const uint32_t s = ready_slots[k];
            const auto block = io.block(s);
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
                if (io.stopped(StopSite::segment)) break;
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
        ++submitted;
        if (b >= high_water) high_water = b + 1u;
        if (b == next_block) ++next_block;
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

    __aicore__ bool try_start_wave_send(uint32_t slots) {
        if (!io.supports_wave_send() || !check_d_end()) return false;
        if (!total_blocks || total_blocks > kMaxWaveBlocks || total_blocks > slots) return false;
        for (uint32_t b = 0u; b < total_blocks; ++b) {
            if (io.load_relaxed(io.run.regions.plan_ready, b) != 1u ||
                io.load_relaxed(io.run.regions.g_done, b) != 1u) return false;
        }
        io.acquire_barrier();
        uint32_t ub_used = 0u, total_rows = 0u;
        for (uint32_t b = 0u; b < total_blocks; ++b) {
            const auto desc = io.block(b);
            if (desc.epoch != io.run.epoch || desc.b != b || desc.kind != 0u ||
                !desc.valid || desc.valid > kBlockM) return false;
            const auto seg = partition(desc.valid, desc.b, id, g.send);
            const uint32_t rows = seg.end - seg.begin;
            const uint32_t stride = (rows * sizeof(RowDesc) + 31u) & ~31u;
            if (total_rows + rows > kMaxWaveRows || ub_used + stride > kWaveRowCacheBytes) return false;
            wave_blocks[b] = {desc.b, b, seg.begin, seg.end, desc.kind, ub_used};
            ub_used += stride;
            total_rows += rows;
        }
        wave_block_count = total_blocks;
        io.prepare_wave_rows(wave_blocks, wave_block_count);
        wave_send_active = true;
        return true;
    }

    __aicore__ void advance_wave_send() {
        while (wave_issued < kNumWaves && !failed) {
            if (wave_issued > 0u && io.local_stopped()) return;
            io.begin_slot();
            uint32_t u = 0u, m = 0u;
            const int32_t rc = io.send_wave(wave_blocks, wave_block_count, wave_issued, u, m);
            io.end_slot();
            if (io.transport_error()) {
                fail(ErrorCode::kTransportFailure, ObjectKind::kCommQueue, id, 0, io.transport_error());
                return;
            }
            if (rc == 0) return;
            if (rc < 0) {
                if (wave_issued == 0u) {
                    wave_send_active = false;
                    return;
                }
                fail(ErrorCode::kTransportFailure, ObjectKind::kCommQueue, id, wave_issued, 0u);
                return;
            }
            ++wave_issued;
        }
        if (wave_issued == kNumWaves && !cross_ready_posted) {
            wave_all_goal = io.data_issued();
            wave_ack_pending = true;
            for (uint32_t k = 0u; k < wave_block_count; ++k) io.submitted_block(false, 1u);
            submitted = total_blocks;
            high_water = total_blocks;
            next_block = total_blocks;
            cross_ready_posted = true;
        }
        while (wave_issued == kNumWaves && wave_mte_step < kNumWaves && !failed) {
            const uint32_t v = wave_mte_step;
            const uint32_t wb = wave_ctrl_word_base(v);
            if (!wave_mte_local_done) {
                io.drain_mte_wave(v);
                if (io.local_stopped()) return;
                io.store_ready_word(io.run.shape.rank, wb + id, io.run.epoch);
                io.private_store(p.mte_done + uint64_t{v} * g.send + id, io.run.epoch);
                wave_mte_local_done = true;
            }
            if (!wave_mte_all_done) {
                if (!collect_private(p.mte_done + uint64_t{v} * g.send, g.send, wave_mte_hits[v])) return;
                wave_mte_all_done = true;
                wave_mte_peer = id;
            }
            while (wave_mte_peer < io.run.shape.num_ranks) {
                if (wave_mte_peer == io.run.shape.rank || !io.is_mte_peer(wave_mte_peer)) {
                    wave_mte_peer += g.send;
                    continue;
                }
                if (io.local_stopped() || !io.notify_mte_peer_all(wave_mte_peer, wb)) return;
                wave_mte_peer += g.send;
            }
            ++wave_mte_step;
            wave_mte_local_done = false;
            wave_mte_all_done = false;
        }
        if (wave_mte_step == kNumWaves) {
            mte_done_local = all_mte_done = local_ready_posted = ready_posted = true;
            retire();
        }
    }

    __aicore__ void advance_push() {
        if (!retire()) return;
        const uint32_t slots = io.run.shape.num_block_slots;
        if (wave_send_active) {
            advance_wave_send();
            return;
        }
        if (submitted == 0u && !wave_send_checked) {
            wave_send_checked = true;
            if (try_start_wave_send(slots)) {
                advance_wave_send();
                if (wave_send_active || failed) return;
            }
        }
        const bool ended = check_d_end();
        const uint32_t limit = ended ? total_blocks : kNone;
        if (ended && high_water > limit) {
            fail(ErrorCode::kGenerationError, ObjectKind::kLogicalBlock, id, limit, high_water);
            return;
        }
        const auto reason = push_burst(slots, limit);
        if (reason == DrainReason::abort) {
            if (!io.mte_idle()) io.drain_mte(DrainReason::abort);
            return;
        }
        // Per-sender Piggyback Ready: flush final data and append ordered
        // cross-node Ready WQEs BEFORE draining deferred MTE so Ready lands
        // immediately behind the final data WQE on the wire.
        if (reason == DrainReason::tail && ended && submitted == limit && !push.active &&
            io.ready_senders() > 1u && !cross_ready_posted && !failed) {
            io.flush_data(1u);
            if (!io.local_stopped() && io.post_piggyback_ready(piggyback_peer, 0u))
                cross_ready_posted = true;
            if (io.transport_error()) {
                fail(ErrorCode::kTransportFailure, ObjectKind::kCommQueue, id, 0, io.transport_error());
                return;
            }
        }
        const bool live = !io.mte_idle();
        if (live) io.drain_mte(reason);
        io.flush_data(reason == DrainReason::wait ? 4u : 1u);
        if (live || reason == DrainReason::tail) retire();
    }

    __aicore__ DrainReason interruption() const {
        return failed || io.stopped(StopSite::step) ? DrainReason::abort : DrainReason::pressure;
    }

    __aicore__ DrainReason push_burst(uint32_t slots, uint32_t limit) {
        // Return to CQ/Abort service after a bounded burst, on backpressure,
        // or when the queue of outstanding completion goals is full.
        for (uint32_t i = 0; i < kPendingBlocks && pending_count < kPendingBlocks &&
             submitted < limit && !failed; ) {
            const uint32_t before = next_block;
            if (!push.active && next_block >= high_water) {
                uint32_t budget = kPendingBlocks - i;
                if (kPendingBlocks - pending_count < budget) budget = kPendingBlocks - pending_count;
                if (limit - submitted < budget) budget = limit - submitted;
                if (needs_window_drain()) {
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
                const uint32_t count = probe_batch(slots, limit, budget, batch);
                if (failed) return interruption();
                if (count) {
                    io.prepare_rows_batch(batch, count);
                    if (io.supports_simt_batch() && !failed) {
                        if (rows_since_stop >= kFullStopInterval) {
                            rows_since_stop = 0;
                            if (io.stopped(StopSite::segment)) return interruption();
                        } else if (io.local_stopped()) {
                            return interruption();
                        }
                        const bool window = needs_window_drain();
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
                                io.submitted_block(false, pending_count);
                                ++submitted;
                                if (b >= high_water) high_water = b + 1u;
                                if (b == next_block) ++next_block;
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
                // Count a stalled in-order probe for slot_scan_count accounting.
                io.begin_slot();
                io.end_slot();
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
            if (io.stopped(StopSite::free_slot)) return false;
            rows_since_stop = 0;
            stop_checked = true;
        }
        io.store(io.run.regions.block_free, s, wanted);
        return true;
    }

    __aicore__ void send_finish(bool step_stop_clean = false) {
        if (io.ready_senders() > 1u) {
            if (!check_d_end()) return;
            const uint32_t blocks = total_blocks;
            if (high_water > blocks || (push.active && push.block >= blocks)) {
                fail(ErrorCode::kGenerationError, ObjectKind::kLogicalBlock, id, blocks, high_water);
                return;
            }
            if (submitted != blocks || push.active) return;
            if (!cross_ready_posted) {
                if (step_stop_clean ? io.local_stopped() : io.stopped(StopSite::notify)) return;
                io.flush_data(1u);
                if (io.post_piggyback_ready(piggyback_peer, 0u)) cross_ready_posted = true;
                if (io.transport_error()) {
                    fail(ErrorCode::kTransportFailure, ObjectKind::kCommQueue, id, 0, io.transport_error());
                    return;
                }
                step_stop_clean = false;
            }
            if (cross_ready_posted && !mte_done_local) {
                if (!io.mte_idle()) io.drain_mte(DrainReason::tail);
                if (step_stop_clean ? io.local_stopped() : io.stopped(StopSite::notify)) return;
                io.store_ready_word(io.run.shape.rank, id, io.run.epoch);
                io.private_store(p.mte_done + id, io.run.epoch);
                mte_done_local = true;
                step_stop_clean = false;
            }
            if (mte_done_local && !local_ready_posted) {
                if (!all_mte_done) {
                    if (!collect_private(p.mte_done, g.send, mte_done_hits)) return;
                    all_mte_done = true;
                }
                if (mte_notify_peer < io.run.shape.num_ranks) {
                    if (step_stop_clean ? io.local_stopped() : io.stopped(StopSite::notify)) return;
                    while (mte_notify_peer < io.run.shape.num_ranks) {
                        if (mte_notify_peer == io.run.shape.rank || !io.is_mte_peer(mte_notify_peer)) {
                            mte_notify_peer += g.send;
                            continue;
                        }
                        if (io.local_stopped() || !io.notify_mte_peer_all(mte_notify_peer, 0u)) break;
                        mte_notify_peer += g.send;
                    }
                    step_stop_clean = false;
                }
                if (mte_notify_peer >= io.run.shape.num_ranks) {
                    local_ready_posted = true;
                    ready_posted = true;
                }
            }
            if (ready_posted && !notified && !wave_ack_pending && !pending_count && io.drained() &&
                !io.transport_error() &&
                !(step_stop_clean ? io.local_stopped() : io.stopped(StopSite::notify))) {
                if (!data_done) {
                    io.private_store(p.data_done + id, io.run.epoch);
                    data_done = true;
#ifdef DEEP_GEMM_COMBINE_D7
                    io.mark_all_data_done();
#endif
                }
                io.private_store(p.notify_done + id, io.run.epoch);
                notified = true;
            }
            return;
        }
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
                (step_stop_clean ? io.local_stopped() : io.stopped(StopSite::notify))) return;
            io.private_store(p.data_done + id, io.run.epoch);
            data_done = true;
        }
        if (!all_data_done) {
            if (!collect_private(p.data_done, g.send, data_done_hits)) return;
            all_data_done = true;
#ifdef DEEP_GEMM_COMBINE_D7
            io.mark_all_data_done();
#endif
        }
        const bool split_notify = io.uses_urma_first();
        if (next_peer < io.run.shape.num_ranks) {
            if (step_stop_clean ? io.local_stopped() : io.stopped(StopSite::notify)) return;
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
            !(step_stop_clean ? io.local_stopped() : io.stopped(StopSite::notify))) {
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

    __aicore__ bool prepare_wave_plans() {
        const auto& shape = io.run.shape;
        while (wave_plan_wave < kNumWaves && planned < kPlanCapacity) {
            const auto r = wave_reduce_range(id, workers, shape.num_tokens,
                                             shape.num_max_tokens_per_rank, wave_plan_wave);
            if (wave_plan_next < r.begin) wave_plan_next = r.begin;
            if (wave_plan_next >= r.end) {
                ++wave_plan_wave;
                if (wave_plan_wave < kNumWaves)
                    wave_plan_next = wave_reduce_range(id, workers, shape.num_tokens,
                                                       shape.num_max_tokens_per_rank, wave_plan_wave).begin;
                continue;
            }
            const uint32_t remaining = r.end - wave_plan_next;
            const uint32_t space = kPlanCapacity - planned;
            const uint32_t batch = remaining < space ? remaining : space;
            if (io.local_stopped(true)) return false;
            io.prepare_token_meta(wave_plan_next, batch);
            bool ok = true;
            for (uint32_t i = 0u; i < batch; ++i) {
                if (i % kReduceLocalStopInterval == 0u && io.local_stopped(true)) { ok = false; break; }
                const uint32_t token = wave_plan_next + i;
                const uint32_t mask = io.expect_cached(i);
                if (shape.num_topk < 32u && mask >> shape.num_topk) {
                    fail(ErrorCode::kInvalidParamOrRoute, ObjectKind::kReturnSlot, token, 0, mask);
                    ok = false; break;
                }
                auto* dst = io.plan_cache() + planned + i;
                uint32_t count = 0u;
                for (uint32_t k = 0u; k < shape.num_topk; ++k) {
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
            wave_plan_next += batch;
        }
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

    __aicore__ void reduce() {
        if (reduced) return;
        const auto& run = io.run;
        const bool pipeline = workers > 1u && run.shape.hidden == 5120u && run.shape.num_topk == 6u &&
            !run.shape.num_shared_experts && !run.output_is_fp32 && !run.enable_rms_norm &&
            (DEEP_GEMM_COMBINE_SLICE_CHANNELS == 0 || DEEP_GEMM_COMBINE_SLICE_CHANNELS == 5120);
        if (wave_reduce_mode) {
            if (io.load_relaxed(run.regions.route_ready) != run.epoch) return;
            io.acquire_barrier();
            while (cur_wave < kNumWaves) {
                if (!wave_ready_flags[cur_wave]) {
                    if (!wave_ready(cur_wave)) {
                        if (pipeline) prepare_wave_plans();
                        return;
                    }
                    if (io.stopped(StopSite::reduce)) return;
                    wave_ready_flags[cur_wave] = true;
                    if (cur_wave + 1u == kNumWaves) reduce_ready = true;
                    if (pipeline) {
                        if (!prepare_wave_plans()) return;
                        if (planned > plans_fenced) {
                            io.fence_plans();
                            plans_fenced = planned;
                        }
                    }
                }
                if (next_token < tokens.end) {
                    if (pipeline) {
                        if (!reduce_pipelined()) return;
                    } else {
                        for (uint32_t i = 0u; i < kReduceTokensPerStep && next_token < tokens.end; ++i) {
                            if (i % kReduceLocalStopInterval == 0u && io.local_stopped(true)) return;
                            uint32_t ids[kMaxTopk], count = 0u;
                            if (!resolve_token(next_token, ids, count) || !io.reduce(next_token, ids, count)) return;
                            next_token += tokens.stride;
                        }
                    }
                    if (next_token < tokens.end) return;
                }
                prefetch_primed = false;
                io.finish_reduce();
                ++cur_wave;
                if (cur_wave < kNumWaves) {
                    tokens = wave_reduce_range(id, workers, run.shape.num_tokens,
                                               run.shape.num_max_tokens_per_rank, cur_wave);
                    next_token = tokens.begin;
                }
            }
            if (io.stopped(StopSite::reduce)) return;
            io.private_store(p.reduce_done + reduce_id, io.run.epoch);
            reduced = true;
            return;
        }
        if (!reduce_ready) {
            if (io.load_relaxed(run.regions.route_ready) != run.epoch) return;
            io.acquire_barrier();
            if (!all_ready()) {
                if (pipeline) prepare_plans();
                return;
            }
            if (workers > 1u && io.stopped(StopSite::reduce)) return;
            if (pipeline && id < g.send && tokens.stride == 1u && next_token + planned < tokens.end) {
                if (!prepare_contiguous_plans()) return;
            }
            if (planned) io.fence_plans();
            reduce_ready = true;
        }
        if (workers == 1u && io.stopped(StopSite::reduce)) return;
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
            if (io.stopped(StopSite::reduce)) return;
            io.private_store(p.reduce_done + reduce_id, io.run.epoch);
            reduced = true;
        }
    }

    __aicore__ Progress step() {
        io.service();
        if (io.transport_error())
            fail(ErrorCode::kTransportFailure, ObjectKind::kCommQueue, id, 0, io.transport_error());
        if (id == 0u) scan_errors();
        const bool can_reduce = workers == 1u || id >= g.send || (ready_posted && io.mte_idle());
        const bool batch = workers > 1u && can_reduce && reduce_ready && !reduced;
        if (failed || io.stopped(batch ? StopSite::reduce : StopSite::step)) {
            prefetch_primed = false;
            io.finish_reduce();
            if (!io.mte_idle()) io.drain_mte(DrainReason::abort);
            if (id == 0u && check_d_end()) {
                if (abort_peer < io.run.shape.num_ranks) {
                    if (io.notify(abort_peer, true)) ++abort_peer;
                }
            }
            // S0 must not exit between its last DEnd read and D handing off
            // abort responsibility. Keep checking the handoff on a local stop;
            // an aborted D that never publishes DEnd is handled by Host timeout.
            return io.drained() && (id != 0u || abort_peer == io.run.shape.num_ranks) ?
                Progress::stopped : Progress::pending;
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
            const bool wave_pending = wave_send_active && !ready_posted;
            const bool tail_wait = !data_done && !wave_pending && d_ended && submitted == total_blocks &&
                                   !push.active && io.mte_idle();
            if (!data_done) {
                if (tail_wait) {
                    if (!io.drained()) io.poll_data_tail();
                    if (io.transport_error())
                        fail(ErrorCode::kTransportFailure, ObjectKind::kCommQueue, id, 0, io.transport_error());
                    else retire(step_stop_clean);
                } else {
                    step_stop_clean = false;
                    advance_push();
                }
            }
            // Prioritize DataDone/Ready publication before BlockFree checks once
            // all blocks are submitted so Free polling never delays RankReady.
            const bool wave_active_mte = wave_send_active && !ready_posted;
            bool finish_ran = false;
            if (!failed && !notified && !wave_active_mte &&
                (tail_wait || data_done ||
                 (io.ready_senders() > 1u && d_ended && submitted == total_blocks && !push.active))) {
                send_finish(step_stop_clean);
                finish_ran = true;
            }
            // Free coordination is independent of the send cursor and CQ.
            const uint32_t slots = io.run.shape.num_block_slots;
            if (!failed && !releases_done && id < slots) {
                const uint32_t owned = 1u + (slots - 1u - id) / g.send;
                bool stop_checked = step_stop_clean;
                for (uint32_t j = 0; j < owned && j < kLookahead; ++j) {
                    if (!release(id + release_cursor * g.send, stop_checked)) break;
                    if (++release_cursor == owned) release_cursor = 0;
                }
            }
            if (!failed) {
                if (!notified && !finish_ran && !wave_active_mte) send_finish(false);
                finish_releases();
            }
        }
        const bool ready_for_reduce = workers == 1u || id >= g.send || (ready_posted && io.mte_idle());
        if (!failed && ready_for_reduce && !reduced) reduce();
        if (id == 0u && !failed && notified && advance_finish() && reduced) {
            if (io.drained() && !io.stopped(StopSite::finish)) {
                io.store(io.run.regions.c_end, 0, io.run.epoch);
                return Progress::complete;
            }
        }
        return Progress::pending;
    }
};
}  // namespace deep_gemm::megamoe_pooled::combine
