#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// Bounded Combine progress over the v2 GM protocol. The same state machine is
// used by the A5 adapter and delayed-transport CPU integration tests.
#include <deep_gemm/megamoe_pooled/combine/config.hpp>

namespace deep_gemm::megamoe_pooled::combine {
enum class Progress { pending, complete, stopped };
inline constexpr uint32_t kReduceTokensPerStep = 4u;
inline constexpr uint32_t kFullStopInterval = 8u;

template <class IO>
struct Engine {
    IO& io;
    uint32_t id, workers;
    Groups g;
    PrivateLayout p;
    uint32_t next_token, next_peer, abort_peer = 0, cursor = 0;
    uint32_t hits[(kMaxRanks + 31u) / 32u]{};
    bool data_done = false, notified = false, releases_done = false;
    bool reduce_ready = false, reduced = false, failed = false;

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

    __aicore__ void transfer(uint32_t s) {
        const auto& shape = io.run.shape;
        const auto& r = io.run.regions;
        const uint64_t ack_index = p.send_done(s, id, g);
        const uint32_t ack = io.private_load(ack_index);
        const uint32_t ready = io.load(r.plan_ready, s);
        if (ready <= ack) return;
        if (ready != ack + 1u || !ready) {
            fail(ErrorCode::kGenerationError, ObjectKind::kLogicalBlock, s, ack + 1u, ready);
            return;
        }
        const uint32_t done = io.load(r.g_done, s);
        if (done > ready) {
            fail(ErrorCode::kGenerationError, ObjectKind::kLogicalBlock, s, ready, done);
            return;
        }
        if (done != ready) return;
        auto task = io.task(s, id);
        const bool new_generation = task.generation != ready;
        if (new_generation) {
            const auto block = io.block(s);
            const uint64_t b = uint64_t{ready - 1u} * shape.num_block_slots + s;
            if (block.epoch != io.run.epoch || block.b != b || block.kind > 1u ||
                !block.valid || block.valid > kBlockM ||
                (block.kind == 0u ? block.expert >= shape.local_experts() :
                    (!shape.num_shared_experts || block.expert != kNone ||
                     uint64_t{block.first} + block.valid > shape.num_tokens))) {
                fail(ErrorCode::kInvalidParamOrRoute, ObjectKind::kLogicalBlock, s, ready, block.b);
                return;
            }
            const auto segment = partition(block.valid, block.b, id, g.send);
            task = {ready, segment.begin, segment.end, block.kind, 0u};
        }
        const uint32_t first_unsent = task.next;
        // Resume only the unsent suffix. CQ-only retries and empty owners must
        // not touch Row. Restart the full stop cadence on every resume.
        if (first_unsent < task.end) io.prepare_rows(s, first_unsent, task.end);
        while (task.next < task.end) {
            const bool full = (task.next - first_unsent) % kFullStopInterval == 0u;
            if (full ? io.stopped() : io.local_stopped()) break;
            const auto row = io.row(s, task.next);
            const bool shared = task.reserved != 0u;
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
        // Segment-local MTE must finish on normal, backpressure and error exits.
        // task.completion continues to track only the URMA frontier.
        io.drain_mte();
        if (io.transport_error())
            fail(ErrorCode::kTransportFailure, ObjectKind::kCommQueue, id, 0, io.transport_error());
        // A new generation also owns empty segments. Only a successful send
        // can advance the cursor or its URMA completion sequence thereafter.
        if (new_generation || task.next != first_unsent) io.set_task(s, id, task);
        if (!failed && task.next == task.end && io.completed(task.completion) && !io.stopped()) {
            // No Block/Row/Z access is permitted after this publication.
            io.private_store(ack_index, ready);
        }
    }

    __aicore__ void release(uint32_t s) {
        const uint32_t freed = io.load(io.run.regions.block_free, s);
        const uint32_t wanted = freed + 1u;
        if (!wanted || io.load(io.run.regions.g_done, s) != wanted) return;
        for (uint32_t i = 0; i < g.send; ++i)
            if (io.private_load(p.send_done(s, i, g)) != wanted) return;
        if (!io.stopped()) io.store(io.run.regions.block_free, s, wanted);
    }

    __aicore__ void send_finish() {
        if (io.load(io.run.regions.d_end) != io.run.epoch) return;
        const uint32_t blocks = io.nblocks();
        if (!data_done) {
            for (uint32_t s = 0; s < io.run.shape.num_block_slots; ++s) {
                const uint32_t need = expected(s, blocks);
                const uint32_t got = io.private_load(p.send_done(s, id, g));
                if (got > need) {
                    fail(ErrorCode::kGenerationError, ObjectKind::kLogicalBlock, s, need, got);
                    return;
                }
                if (got != need) return;
            }
            if (!io.drained() || io.stopped()) return;
            io.private_store(p.data_done + id, io.run.epoch);
            data_done = true;
        }
        if (!all_private(p.data_done, g.send) || io.stopped()) return;
        if (next_peer < io.run.shape.num_ranks) {
            if (io.notify(next_peer, false)) next_peer += g.send;
        } else if (!notified && io.drained()) {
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

    __aicore__ void reduce() {
        if (reduced) return;
        // Both gates are monotonic within this Engine's epoch.
        if (!reduce_ready) {
            if (io.load(io.run.regions.route_ready) != io.run.epoch || !all_ready()) return;
            reduce_ready = true;
        }
        // The reducer checks stop before every token. Bound the batch so that
        // even a single-AIV worker returns to queue and abort progress.
        for (uint32_t i = 0; i < kReduceTokensPerStep && next_token < io.run.shape.num_tokens; ++i) {
            uint32_t ids[kMaxTopk], count = 0;
            const uint32_t mask = io.expect(next_token);
            if (io.run.shape.num_topk < 32u && mask >> io.run.shape.num_topk) {
                fail(ErrorCode::kInvalidParamOrRoute, ObjectKind::kReturnSlot, next_token, 0, mask);
                return;
            }
            for (uint32_t k = 0; k < io.run.shape.num_topk; ++k) {
                if (!(mask & (uint32_t{1} << k))) continue;
                const uint32_t u = io.mapping(next_token, k);
                if (u >= uint64_t{io.run.shape.num_topk} * io.run.shape.num_max_tokens_per_rank) {
                    fail(ErrorCode::kInvalidParamOrRoute, ObjectKind::kReturnSlot, next_token, 0, u);
                    return;
                }
                ids[count++] = u;
            }
            if (!io.reduce(next_token, ids, count)) return;
            next_token += g.reduce;
        }
        if (next_token >= io.run.shape.num_tokens) {
            io.finish_reduce();
            if (io.stopped()) return;
            io.private_store(p.reduce_done + (workers == 1u ? 0u : id - g.send), io.run.epoch);
            reduced = true;
        }
    }

    __aicore__ Progress step() {
        io.service();
        if (io.transport_error())
            fail(ErrorCode::kTransportFailure, ObjectKind::kCommQueue, id, 0, io.transport_error());
        if (id == 0u) {
            for (uint32_t i = 0; i < workers; ++i) {
                const auto error = io.error(i);
                if (error.epoch == io.run.epoch) { io.publish_error(error); break; }
            }
        }
        if (failed || io.stopped()) {
            if (id == 0u && io.load(io.run.regions.d_end) == io.run.epoch) {
                if (abort_peer < io.run.shape.num_ranks) {
                    if (io.notify(abort_peer, true)) ++abort_peer;
                }
            }
            io.finish_reduce();
            // S0 must not exit between its last DEnd read and D handing off
            // abort responsibility. Keep checking the handoff on a local stop;
            // an aborted D that never publishes DEnd is handled by Host timeout.
            return io.drained() && (id != 0u || abort_peer == io.run.shape.num_ranks) ?
                Progress::stopped : Progress::pending;
        }
        if (io.load(io.run.regions.c_end) == io.run.epoch) return Progress::complete;
        if (id < g.send) {
            const uint32_t slots = io.run.shape.num_block_slots;
            if (!data_done) {
                for (uint32_t j = 0; j < slots && !failed && !io.stopped(); ++j) {
                    const uint32_t s = (cursor + j) % slots;
                    io.begin_slot();
                    transfer(s);
                    if (!failed && s % g.send == id && !io.stopped()) release(s);
                    io.end_slot();
                }
                cursor = (cursor + 1u) % slots;
            } else if (!releases_done) {
                for (uint32_t s = id; s < slots && !failed && !io.stopped(); s += g.send) {
                    io.begin_slot();
                    release(s);
                    io.end_slot();
                }
            }
            if (!failed && !io.stopped()) {
                if (!notified) send_finish();
                finish_releases();
            }
        }
        if (!failed && (workers == 1u || id >= g.send) && !reduced && !io.stopped()) reduce();
        if (id == 0u && !failed && !io.stopped() &&
            io.load(io.run.regions.d_end) == io.run.epoch &&
            all_private(p.notify_done, g.send) && all_private(p.reduce_done, g.reduce) && all_ready()) {
            const uint32_t blocks = io.nblocks();
            for (uint32_t s = 0; s < io.run.shape.num_block_slots; ++s)
                if (io.load(io.run.regions.block_free, s) != expected(s, blocks)) return Progress::pending;
            if (io.drained() && !io.stopped()) {
                io.store(io.run.regions.c_end, 0, io.run.epoch);
                return Progress::complete;
            }
        }
        return Progress::pending;
    }
};
}  // namespace deep_gemm::megamoe_pooled::combine
