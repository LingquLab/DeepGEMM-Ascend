#pragma once

#include <deep_gemm/ep64_dispatch/combine_tilexr.hpp>
#include <deep_gemm/ep64_dispatch/comm.hpp>
#include <deep_gemm/ep64_dispatch/dispatch_wqe.hpp>

namespace deep_gemm::ep64_dispatch {

struct DispatchCursor {
    uint64_t retired_mask = 0, probed_mask = 0;
    uint32_t batch = 0;
    uint32_t sent = 0; // Peer bits within the current core (at most two).
    uint8_t bg_step = 0; // Queue-grouped background step on FullMesh cores.
    bool done = false;
    bool started = false;
    uint64_t source_miss[2]{};
};

// Only advancing the producer index actually rings the doorbell. Deferred
// batches can already have been published under queue pressure.
template <bool kTrace>
__aicore__ inline void commit_dispatch(tilexr_combine::Jetty& jetty, uint32_t head,
                                      uint32_t completions, PhaseTrace<kTrace>& trace) {
    if constexpr (kTrace || PhaseTrace<kTrace>::kTimer) {
        const auto previous = jetty.state->committed_head;
        const auto begin = trace.now();
        jetty.commit_to(head, completions);
        const auto end = trace.now();
        if (previous != jetty.state->committed_head)
            trace.record(PhaseEvent::DispatchDoorbell, begin, end, previous, head, completions, jetty.route_tag());
    } else {
        jetty.commit_to(head, completions);
    }
}

template <const auto& kWorkspace, bool kTrace, class Retire>
__aicore__ inline void advance_fast_dispatch(
        DispatchCursor& cursor, tilexr_combine::Jetty& network, tilexr_combine::Jetty& mesh, __ubuf__ DispatchRange* ranges, __ubuf__ uint32_t* local_row,
        __gm__ uint8_t* buffer, __ubuf__ int64_t* offsets, uint32_t rank, uint32_t core,
        const layout::DispatchPlan& plan, uint64_t epoch, const Retire& retire, PhaseTrace<kTrace>& trace) {
    constexpr auto& cfg = kWorkspace.config;
    constexpr uint32_t ranks = cfg.num_ranks;
    constexpr uint32_t remote = layout::dispatch_remote_peer_count(ranks);
    constexpr uint32_t capacity = tilexr_combine::kBatchRows;
    constexpr uint32_t ordered = TileXR::TILEXR_UDMA_SQE_FLAG_STRONG_ORDER | 0x04U | 0x08U;
    constexpr uint32_t completion = TileXR::TILEXR_UDMA_SQE_FLAG_COMPLETION;
    static_assert(ranks <= 64 && remote <= 2 * kNumAICores);
    auto* active = &network;
    auto state = active->state;
    const auto routes = kWorkspace.expert_token_topk_idx.get_ptr(buffer);
    const uint64_t x = reinterpret_cast<uint64_t>(kWorkspace.input.acts.data.get_ptr(buffer));
    const uint64_t sf = reinterpret_cast<uint64_t>(kWorkspace.input.acts.sf.get_ptr(buffer));
    const uint64_t inbox = kWorkspace.dispatch_expert_inbox.offset + uint64_t{rank} * kWorkspace.dispatch_expert_peer_bytes;
    uint32_t nr = 0, jobs = 0, bb = 0;
    // Only single-peer lanes can extend the first DB across consumer batches.
    bool merge_first = cursor.batch == 0 && remote <= kNumAICores && plan.stripe_rows == 0;
    if constexpr (kTrace || PhaseTrace<kTrace>::kTimer) {
        if (!cursor.started) {
            cursor.started = true;
            const auto now = trace.now();
            trace.record(PhaseEvent::DispatchSendBegin, now, now, core, plan.count(), state->head);
        }
    }

    // Merge consecutive ranges into a VF. Wait for MTE3 before exposing any SQ prefix.
    const auto flush = [&]() __aicore__ {
        if (!bb) return;
        const auto start = trace.now();
        auto& jetty = *active;
        jetty.begin_stage(state->head - bb);
        asc_sync_data_barrier(DSB_UB);
        constexpr PipeEvent<PIPE_S, PIPE_V> ready{5};
        notify<PIPE_S, PIPE_V>(ready);
        wait<PIPE_S, PIPE_V>(ready);
        asc_vf_call<vf_build_fast_wqes<kWorkspace>>(
            dim3(layout::kDispatchSimtThreads, 1, 1), ranges, jetty.cache,
            reinterpret_cast<__ubuf__ uint64_t*>(jetty.scratch()), routes,
            x, sf, jobs, jetty.stage_head(), state->sq_depth, jetty.local_token_hi());
        constexpr PipeEvent<PIPE_V, PIPE_S> built_event{5};
        notify<PIPE_V, PIPE_S>(built_event);
        wait<PIPE_V, PIPE_S>(built_event);
        const auto built = trace.now();
        jetty.flush_stage_bb(bb);
        constexpr PipeEvent<PIPE_MTE3, PIPE_S> published{3};
        notify<PIPE_MTE3, PIPE_S>(published);
        wait<PIPE_MTE3, PIPE_S>(published);
        if constexpr (kTrace || PhaseTrace<kTrace>::kTimer) {
            const auto end = trace.now();
            trace.record(PhaseEvent::DispatchWqeBuild, start, built, jetty.stage_head(), jobs, bb, nr);
            trace.record(PhaseEvent::DispatchSqPublish, built, end, jetty.stage_head(), jobs, bb, 1);
        }
        bb = jobs = nr = 0;
    };
    const auto publish = [&]() __aicore__ {
        flush();
        commit_dispatch(*active, state->head, state->completions, trace);
    };

    // Retirement is monotonic within an epoch. Check it while AIV0 is
    // staging routes, retaining the metadata hint path for mode 1.
    const auto check_retired = [&](uint32_t peer, uint32_t batch) __aicore__ -> bool {
        const auto bit = 1ULL << peer;
        if (cursor.retired_mask & bit) return true;
        const auto start = trace.now();
        auto base = layout::SymBuffer::map(buffer, peer, offsets);
        const bool hit = epoch == 1 || asc_load_dev(&kWorkspace.retired.get_ptr(base)->epoch) >= epoch - 1;
        if (hit) cursor.retired_mask |= bit;
        if constexpr (kTrace || PhaseTrace<kTrace>::kTimer) {
            if (!(cursor.probed_mask & bit) || hit)
                trace.end(PhaseEvent::DispatchRetireProbe, start, batch, peer, hit);
            cursor.probed_mask |= bit;
        }
        return hit;
    };

    const auto process_step = [&](uint32_t step, uint32_t batch, bool& pending) __aicore__ {
        const uint32_t first = plan.begin(batch);
        const uint32_t bit = 1u << (step / kNumAICores);
        if (cursor.sent & bit) return;
        const uint32_t peer = layout::dispatch_rotated_peer(step, rank, ranks);

#if DG_DISPATCH_RETIRE_MODE != 1
        if (!check_retired(peer, batch)) {
            pending = true;
            return;
        }
#endif
        const uint32_t expert = peer * plan.local + first;
        auto src = kWorkspace.dispatch_expert_source.get_ptr(buffer, expert);
        const bool pair = plan.end(batch) == first + 2;
        auto next = pair ? kWorkspace.dispatch_expert_source.get_ptr(buffer, expert + 1) : src;
        if (asc_load_dev(&src->epoch) != epoch || (pair && asc_load_dev(&next->epoch) != epoch)) {
            if constexpr (kTrace || PhaseTrace<kTrace>::kTimer) {
                auto& miss = cursor.source_miss[step / kNumAICores];
                if (!miss) miss = trace.now();
            }
            pending = true;
            return;
        }
        if constexpr (kTrace || PhaseTrace<kTrace>::kTimer) {
            auto& miss = cursor.source_miss[step / kNumAICores];
            if (miss) {
                trace.end(PhaseEvent::DispatchSourceWait, miss, batch, peer, expert);
                miss = 0;
            }
        }
        asc_sync_data_barrier(DSB_DDR);
        const uint32_t prefix = asc_load_dev(&src->packet_prefix);
#if DG_DISPATCH_RETIRE_MODE == 1
        if (prefix & layout::kPeerRetiredBit) cursor.retired_mask |= 1ULL << peer;
        if (!check_retired(peer, batch)) {
            pending = true;
            return;
        }
#endif
        cursor.sent |= bit;
        const uint32_t n0 = asc_load_dev(&src->rows);
        const uint32_t rows = plan.rows(batch, n0 + (pair ? asc_load_dev(&next->rows) : 0u));
        if (!rows) return;
        const auto start = trace.now();
        if constexpr (kTrace || PhaseTrace<kTrace>::kTimer)
            trace.record(PhaseEvent::DispatchSourceReady, start, start, batch, peer, rows, expert);
        if (!network.has_peer(peer) || network.cache[peer].dispatch_mte) {
            assert(peer / 8 == rank / 8 && peer != rank);
            constexpr uint32_t stride = layout::dispatch_zc_row_stride(cfg.hidden);
            auto base = layout::SymBuffer::map(buffer, peer, offsets);
            auto dst = base + inbox + uint64_t{(prefix & ~layout::kPeerRetiredBit) + plan.offset(batch)} * stride;
            constexpr PipeEvent<PIPE_V, PIPE_MTE3> packed{6};
            constexpr PipeEvent<PIPE_MTE3, PIPE_S> written{3};
            for (uint32_t row = 0; row < rows; ++row) {
                asc_vf_call<vf_pack_intra_row<kWorkspace>>(
                    dim3(layout::kDispatchSimtThreads, 1, 1), local_row, routes, expert,
                    plan.offset(batch) + row, n0, reinterpret_cast<__gm__ uint32_t*>(x),
                    reinterpret_cast<__gm__ uint32_t*>(sf));
                notify<PIPE_V, PIPE_MTE3>(packed);
                wait<PIPE_V, PIPE_MTE3>(packed);
                copy_ub_to_gm(reinterpret_cast<__gm__ uint32_t*>(dst + uint64_t{row} * stride),
                              local_row, 1, stride / 4, stride, asc_store_l2_cache_mode::NOTALLOC_CLEAN);
                notify<PIPE_MTE3, PIPE_S>(written);
                wait<PIPE_MTE3, PIPE_S>(written);
            }
            asc_sync_data_barrier(DSB_DDR);
            asc_store_dev(kWorkspace.dispatch_chunk_ready.get_ptr(base, rank * plan.count() + batch), epoch);
            trace.end(PhaseEvent::DispatchMteWrite, start, batch, peer, rows, expert);
            return;
        }
        // Never mix WQEs from different SQs in one UB stage.
        auto* next_queue = peer == mesh.mesh_peer ? &mesh : &network;
        assert(peer / 8 != rank / 8 || next_queue == &mesh);
        if (active != next_queue) {
            publish();
            active = next_queue;
            state = active->state;
        }
        if (merge_first && !layout::fits_dispatch_prefix(jobs, bb, rows)) {
            if (bb) publish();
            merge_first = false;
        }
        const uint32_t head = state->head;
        uint32_t sent = 0;
        while (sent < rows) {
            // A UB flush alone never requires an extra SO. Checkpoint a
            // data fragment only when the SQ itself cannot fit the tail.
            const uint32_t used = state->head - state->start_head;
            assert(state->sq_depth > layout::kDispatchSqReserve + 3 && state->cq_depth >= 2);
            const uint32_t room = state->sq_depth - layout::kDispatchSqReserve - 1u;
            const uint32_t remaining = rows - sent;
            if (used + min(room, ((remaining + 1u) & ~1u) + 1u) > room ||
                state->completions - state->completed + 1 >= state->cq_depth) {
                publish();
                retire(*active);
            }
            const uint32_t free_bb = room - (state->head - state->start_head);
            const uint32_t n = min(remaining, (min(capacity, free_bb) - 1u) & ~1u);
            const bool final = n == remaining;
            const uint32_t data = (n + 1u) / 2u;
            const uint32_t needed = data * 2 + static_cast<uint32_t>(final);
            // Ring as soon as a full stage is copied to SQ. Each batch
            // keeps its own ordered Ready. No extra CQE for a UB split.
            if (bb + needed > capacity) {
                if (ranges[nr - 1].ready) publish();
                else flush();  // Do not expose a partial batch without a checkpoint.
            }
            auto& r = ranges[nr++];
            const uint32_t from = plan.offset(batch) + sent;
            r.inbox = inbox + uint64_t{(prefix & ~layout::kPeerRetiredBit) + from} * layout::dispatch_zc_row_stride(cfg.hidden);
            r.ready_dst = kWorkspace.dispatch_chunk_ready.offset + (uint64_t{rank} * plan.count() + batch) * kL2SectorBytes;
            r.epoch_addr = reinterpret_cast<uint64_t>(&src->epoch);
            r.peer = peer;
            r.first_expert = expert;
            r.first_rows = n0;
            r.row_begin = from;
            r.rows = n;
            r.bb_begin = bb;
            r.job_begin = jobs;
            jobs += data + static_cast<uint32_t>(final);
            r.job_end = jobs;
            r.ready = final;
            const bool checkpoint = final || ((remaining + 1u) & ~1u) + 1u > free_bb;
            r.flags = checkpoint ? ordered | completion : 0u;
            if (checkpoint) ++state->completions;
            bb += needed;
            state->head += needed;
            sent += n;
        }
        if constexpr (kTrace || PhaseTrace<kTrace>::kTimer) {
            trace.end(PhaseEvent::DispatchWritePack, start, first, peer, rows, batch);
            trace.end(PhaseEvent::DispatchBatch, start, batch, peer, rows,
                      (uint64_t{head} << 32) | state->head);
        }
    };

    // On FullMesh cores, group background batches (>= 1) by queue (all network
    // batches first, then all FullMesh batches) to avoid ping-ponging SQs and
    // splitting publish() calls across every batch.
    if (cursor.batch > 0 && mesh.mesh_peer != ~0u && core + kNumAICores < remote) {
        for (; cursor.bg_step < 2; ++cursor.bg_step) {
            const uint32_t step = core + static_cast<uint32_t>(cursor.bg_step) * kNumAICores;
            for (; cursor.batch < plan.count(); ++cursor.batch) {
                bool pending = false;
                process_step(step, cursor.batch, pending);
                if (pending) {
                    publish();
                    return;
                }
                cursor.sent = 0;
            }
            cursor.batch = 1;
        }
        publish();
        cursor.done = true;
        if constexpr (kTrace || PhaseTrace<kTrace>::kTimer) {
            const auto end = trace.now();
            trace.record(PhaseEvent::DispatchSendDone, end, end, core, plan.count(), state->committed_head);
        }
        return;
    }

    // Always finish a batch before advancing to the next. A delayed peer may
    // retry without re-posting any other peer already accepted in this batch.
    for (; cursor.batch < plan.count(); ++cursor.batch) {
        const uint32_t batch = cursor.batch;
        bool pending = false;
        for (uint32_t step = core; step < remote; step += kNumAICores)
            process_step(step, batch, pending);
        // Do not wait for a later source or probe another batch once the
        // first pair is larger than four rows. Limit lookahead to two batches.
        const bool extend = merge_first && bb && batch < 2 && batch + 1 < plan.count() &&
                            (batch != 0 || jobs <= 3) && layout::fits_dispatch_prefix(jobs, bb, 1);
        if (pending || ((batch == 0 || merge_first) && !extend)) {
            const auto begin = trace.now();
            const uint32_t previous = state->committed_head;
            const bool first_post = batch == 0 || merge_first;
            publish();
            if constexpr (kTrace || PhaseTrace<kTrace>::kTimer)
                if (previous != state->committed_head)
                    trace.end(PhaseEvent::DispatchExpertChunkPost, begin, core, batch, state->head, first_post);
        }
        if (pending) return;
        cursor.sent = 0;
        merge_first = extend;
        if (!merge_first && batch == 0 && core < remote && batch + 1 < plan.count()) {
            // The SQ is published. Give Pull one non-blocking turn before BG.
            ++cursor.batch;
            return;
        }
    }
    publish();
    cursor.done = true;
    if constexpr (kTrace || PhaseTrace<kTrace>::kTimer) {
        const auto end = trace.now();
        trace.record(PhaseEvent::DispatchSendDone, end, end, core, plan.count(), state->committed_head);
    }
}

} // namespace deep_gemm::ep64_dispatch
