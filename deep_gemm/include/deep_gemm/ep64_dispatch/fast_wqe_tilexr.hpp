#pragma once

#include <deep_gemm/ep64_dispatch/combine_tilexr.hpp>
#include <deep_gemm/ep64_dispatch/comm.hpp>

namespace deep_gemm::ep64_dispatch {

// 64-byte UB job descriptor consumed by the 16-lane SIMT WQE builder (W-5).
struct FastWqeJob {
    uint64_t dst_offset;
    uint64_t src[4];
    uint32_t bytes[4];
    uint16_t peer;
    uint16_t bb_off;
    uint16_t count;
    uint16_t flag;
};
static_assert(sizeof(FastWqeJob) == 64);

// 16-lane-per-WQE SIMT builder using UB-cached TileXR peer headers (W-5).
// Supports 1-SGE (1 BB, 8 active lanes) and 2/4-SGE (2 BB, 16 active lanes) zero-pack WRITEs.
__simt_vf__ __aicore__ __launch_bounds__(layout::kDispatchSimtThreads)
void vf_build_fast_wqes(__ubuf__ const FastWqeJob* jobs,
                        __ubuf__ const TileXRPeerCacheEntry* cache,
                        __ubuf__ uint64_t* wqe_ub,
                        uint32_t n_jobs,
                        uint32_t stage_head,
                        uint32_t sq_depth,
                        uint64_t local_token_hi) {
    constexpr uint32_t kWidth = 16;
    constexpr uint32_t kWorkers = layout::kDispatchSimtThreads / kWidth;
    const uint32_t lane = threadIdx.x % kWidth;
    const uint32_t sq_mask = sq_depth - 1u;
    for (uint32_t i = threadIdx.x / kWidth; i < n_jobs; i += kWorkers) {
        const auto& j = jobs[i];
        const uint32_t sge_num = j.count;
        const uint32_t active_lanes = sge_num == 1u ? 8u : 16u;
        if (lane < active_lanes) {
            const uint32_t h = stage_head + j.bb_off;
            const auto& entry = cache[j.peer];
            uint64_t v = 0;
            if (lane == 0u) {
                v = entry.word0_base | (h & sq_mask) |
                    (static_cast<uint64_t>(j.flag) << 16) |
                    (static_cast<uint64_t>((h & sq_depth) == 0u) << 31);
            } else if (lane == 1u) {
                v = entry.word1 + (static_cast<uint64_t>(sge_num - 1u) << 24);
            } else if (lane < 4u) {
                v = entry.eid[lane - 2u];
            } else if (lane == 4u) {
                v = entry.token_value;
            } else if (lane == 5u) {
                v = entry.remote_base + j.dst_offset;
            } else {
                const uint32_t sge_idx = (lane - 6u) >> 1;
                if (sge_idx < sge_num)
                    v = (lane & 1u) ? j.src[sge_idx] : (local_token_hi | static_cast<uint64_t>(j.bytes[sge_idx]));
            }
            wqe_ub[static_cast<uint32_t>(j.bb_off) * 8u + lane] = v;
        }
    }
    asc_threadfence();
}

enum class DispatchStage : uint32_t {
    kSendWave0 = 0,
    kStageBg1 = 1,
    kStageBg2 = 2,
    kWaitBg1 = 3,
    kWaitBg2 = 4,
    kDone = 5,
};

struct DispatchCursor {
    uint32_t peer_step;
    uint64_t retired_mask = 0;
    DispatchStage stage = DispatchStage::kSendWave0;
    uint32_t bg1_head = 0;
    uint32_t bg1_completions = 0;
    uint32_t bg2_head = 0;
    uint32_t bg2_completions = 0;
    bool done = false;
};

// Only advancing the producer index actually rings the doorbell. Deferred
// batches can already have been published under queue pressure.
template <bool kTrace>
__aicore__ inline void commit_dispatch(tilexr_combine::Jetty& jetty, uint32_t head,
                                      uint32_t completions, PhaseTrace<kTrace>& trace) {
    if constexpr (kTrace) {
        const auto previous = jetty.state->committed_head;
        const auto begin = trace.now();
        jetty.commit_to(head, completions);
        const auto end = trace.now();
        if (previous != jetty.state->committed_head)
            trace.record(PhaseEvent::DispatchDoorbell, begin, end, previous, head, completions);
    } else {
        jetty.commit_to(head, completions);
    }
}

template <const auto& kWorkspace, bool kTrace, class Retire>
__aicore__ inline void advance_fast_dispatch(
        DispatchCursor& cursor, tilexr_combine::Jetty& jetty, __ubuf__ FastWqeJob* jobs,
        __gm__ uint8_t* buffer, __ubuf__ int64_t* offsets,
        uint32_t rank, uint32_t core, uint32_t num_tokens, uint32_t num_first_wave_blocks,
        uint64_t epoch, const Retire& retire, PhaseTrace<kTrace>& trace) {
    if (cursor.stage >= DispatchStage::kWaitBg1) return;

    constexpr auto& config = kWorkspace.config;
    constexpr uint32_t ranks = config.num_ranks;
    constexpr uint32_t local_experts = config.num_experts / ranks;
    constexpr uint32_t kBatchBB = tilexr_combine::kBatchRows;
    constexpr uint32_t kRowStride = layout::dispatch_zc_row_stride(config.hidden);
    constexpr uint32_t kSfBytes = config.num_input_sf_pairs * sizeof(int16_t);
    constexpr uint16_t kOrderedFence = static_cast<uint16_t>(
        TileXR::TILEXR_UDMA_SQE_FLAG_STRONG_ORDER | 0x04U | 0x08U);
    constexpr uint16_t kCompletion = static_cast<uint16_t>(TileXR::TILEXR_UDMA_SQE_FLAG_COMPLETION);
    static_assert(ranks <= 64);

    const uint32_t wave0_experts = layout::dispatch_wave0_experts(local_experts, num_first_wave_blocks, num_tokens);
    const uint32_t bg1_end = layout::dispatch_bg1_end_expert(local_experts, wave0_experts);
    const uint32_t remote_peers = layout::dispatch_remote_peer_count(ranks);

    auto state = jetty.state;
    const uint64_t x_base = reinterpret_cast<uint64_t>(kWorkspace.input.acts.data.get_ptr(buffer));
    const uint64_t sf_base = reinterpret_cast<uint64_t>(kWorkspace.input.acts.sf.get_ptr(buffer));

    uint32_t n_jobs = 0;
    uint32_t pending_bb = 0;

    const auto flush_ub_jobs = [&](bool wait_mte3) __aicore__ {
        if (n_jobs == 0) return;
        const auto build_begin = kTrace ? trace.now() : 0;
        asc_sync_data_barrier(DSB_UB);
        constexpr PipeEvent<PIPE_S, PIPE_V> kJobsReady{5};
        notify<PIPE_S, PIPE_V>(kJobsReady);
        wait<PIPE_S, PIPE_V>(kJobsReady);
        asc_vf_call<vf_build_fast_wqes>(
            dim3(layout::kDispatchSimtThreads, 1, 1),
            jobs, state->peers, reinterpret_cast<__ubuf__ uint64_t*>(jetty.scratch()),
            n_jobs, jetty.stage_head(), state->sq_depth, jetty.local_token_hi());
        constexpr PipeEvent<PIPE_V, PIPE_S> kWqeBuilt{5};
        notify<PIPE_V, PIPE_S>(kWqeBuilt);
        wait<PIPE_V, PIPE_S>(kWqeBuilt);
        const auto built = kTrace ? trace.now() : 0;
        jetty.flush_stage_bb(pending_bb);
        if (wait_mte3) {
            constexpr PipeEvent<PIPE_MTE3, PIPE_S> kPublished{3};
            notify<PIPE_MTE3, PIPE_S>(kPublished);
            wait<PIPE_MTE3, PIPE_S>(kPublished);
        }
        if constexpr (kTrace) {
            const auto published = trace.now();
            const auto head = state->head - pending_bb;
            trace.record(PhaseEvent::DispatchWqeBuild, build_begin, built, head, n_jobs, pending_bb);
            trace.record(PhaseEvent::DispatchSqPublish, built, published, head, n_jobs, pending_bb, wait_mte3);
        }
        n_jobs = 0;
        pending_bb = 0;
    };

    const auto ensure_space = [&](uint32_t needed_bb, bool need_cqe) __aicore__ {
        const bool sq_full =
            state->head - state->start_head + needed_bb + layout::kDispatchSqReserve >= state->sq_depth or
            state->completions - state->completed + (need_cqe ? 2u : 1u) >= state->cq_depth;
        if (sq_full) {
            if (n_jobs > 0 and (jobs[n_jobs - 1].flag & kCompletion) == 0) {
                jobs[n_jobs - 1].flag |= kOrderedFence | kCompletion;
                ++state->completions;
            }
            flush_ub_jobs(true);
            commit_dispatch(jetty, state->head, state->completions, trace);
            retire();
        } else if (pending_bb + needed_bb > kBatchBB or n_jobs >= kBatchBB) {
            flush_ub_jobs(false);
        }
        if (n_jobs == 0)
            jetty.begin_stage(state->head);
    };

    const auto emit_job = [&](const FastWqeJob& tmpl) __aicore__ {
        const uint32_t bb = tmpl.count == 1u ? 1u : 2u;
        const bool need_cqe = (tmpl.flag & kCompletion) != 0;
        ensure_space(bb, need_cqe);
        auto* dst = jobs + n_jobs++;
        dst->dst_offset = tmpl.dst_offset;
        dst->src[0] = tmpl.src[0];
        dst->src[1] = tmpl.src[1];
        dst->src[2] = tmpl.src[2];
        dst->src[3] = tmpl.src[3];
        dst->bytes[0] = tmpl.bytes[0];
        dst->bytes[1] = tmpl.bytes[1];
        dst->bytes[2] = tmpl.bytes[2];
        dst->bytes[3] = tmpl.bytes[3];
        dst->peer = tmpl.peer;
        dst->bb_off = static_cast<uint16_t>(pending_bb);
        dst->count = tmpl.count;
        dst->flag = tmpl.flag;
        pending_bb += bb;
        state->head += bb;
        if (need_cqe) ++state->completions;
    };

    struct PendingReady {
        uint16_t peer;
        uint64_t dst_offset;
        uint64_t src_addr;
    };
    PendingReady readies[8];
    uint32_t n_readies = 0;

    const auto flush_readies = [&](bool commit_now, uint32_t batch_id) __aicore__ {
        if (n_readies > 0) {
            for (uint32_t i = 0; i < n_readies; ++i) {
                uint16_t flag = 0;
                if (i == 0u or i + 1u == n_readies) flag |= kOrderedFence;
                if (i + 1u == n_readies) flag |= kCompletion;
                FastWqeJob rj{};
                rj.dst_offset = readies[i].dst_offset;
                rj.src[0] = readies[i].src_addr;
                rj.bytes[0] = sizeof(uint64_t);
                rj.peer = readies[i].peer;
                rj.count = 1u;
                rj.flag = flag;
                emit_job(rj);
            }
            n_readies = 0;
        }
        const auto begin = trace.now();
        flush_ub_jobs(true);
        if (commit_now) {
            commit_dispatch(jetty, state->head, state->completions, trace);
            trace.end(PhaseEvent::DispatchExpertChunkPost, begin, core, batch_id, state->head, batch_id == 0u);
        }
    };

    // Process one batch per pass: Wave0 commits immediately; BG1 and BG2 stage into SQ without ringing DB.
    while (cursor.stage < DispatchStage::kWaitBg1) {
        const uint32_t batch = static_cast<uint32_t>(cursor.stage);
        const uint32_t e_begin = batch == 0u ? 0u : (batch == 1u ? wave0_experts : bg1_end);
        const uint32_t e_end = batch == 0u ? wave0_experts : (batch == 1u ? bg1_end : local_experts);

        if (e_begin < e_end) {
            for (; cursor.peer_step < remote_peers; cursor.peer_step += kNumAICores) {
                const uint32_t peer = layout::dispatch_rotated_peer(cursor.peer_step, rank, ranks);
                if (!jetty.has_peer(peer)) continue;

                // Ensure all experts in this (peer, batch) have published local source metadata.
                __gm__ layout::DispatchExpertSource* ready_source = nullptr;
                for (uint32_t e = e_begin; e < e_end; ++e) {
                    const uint32_t expert = peer * local_experts + e;
                    const auto source = kWorkspace.dispatch_expert_source.get_ptr(buffer, expert);
                    if (asc_load_dev(&source->epoch) != epoch) {
                        flush_readies(batch == 0u, batch);
                        return;
                    }
                    if (!ready_source) ready_source = source;
                }
                asc_sync_data_barrier(DSB_DDR);

#if DG_DISPATCH_RETIRE_MODE == 1
                if (ready_source and (asc_load_dev(&ready_source->packet_prefix) & layout::kPeerRetiredBit))
                    cursor.retired_mask |= 1ULL << peer;
#endif
                if (!(cursor.retired_mask & (1ULL << peer))) {
                    auto peer_base = layout::SymBuffer::map(buffer, peer, offsets);
                    if (asc_load_dev(&kWorkspace.retired.get_ptr(peer_base)->epoch) < epoch - 1) {
                        flush_readies(batch == 0u, batch);
                        return;
                    }
                    cursor.retired_mask |= 1ULL << peer;
                }

                const auto pack_begin = trace.now();
                const uint64_t peer_inbox_base = kWorkspace.dispatch_expert_inbox.offset +
                    uint64_t{rank} * kWorkspace.dispatch_expert_peer_bytes;
                bool has_carry = false;
                uint64_t carry_dst = 0, carry_x = 0, carry_sf = 0;
                uint32_t batch_rows = 0;

                for (uint32_t e = e_begin; e < e_end; ++e) {
                    const uint32_t expert = peer * local_experts + e;
                    const auto source = kWorkspace.dispatch_expert_source.get_ptr(buffer, expert);
                    const uint32_t rows = asc_load_dev(&source->rows);
                    if (rows == 0u) continue;
                    const uint32_t row_prefix = asc_load_dev(&source->packet_prefix) & ~layout::kPeerRetiredBit;
                    const auto routes = kWorkspace.expert_token_topk_idx.get_ptr(
                        buffer, uint64_t{expert} * config.num_src_slots_per_expert);
                    for (uint32_t r = 0; r < rows; ++r) {
                        const uint32_t token = asc_load_dev(routes + r) / config.num_topk;
                        const uint64_t row_dst = peer_inbox_base + uint64_t{row_prefix + r} * kRowStride;
                        const uint64_t src_x = x_base + uint64_t{token} * config.hidden;
                        const uint64_t src_sf = sf_base + uint64_t{token} * kSfBytes;
                        ++batch_rows;
                        if (!has_carry) {
                            carry_dst = row_dst;
                            carry_x = src_x;
                            carry_sf = src_sf;
                            has_carry = true;
                        } else {
                            FastWqeJob dj{};
                            dj.dst_offset = carry_dst;
                            dj.src[0] = carry_x;  dj.bytes[0] = config.hidden;
                            dj.src[1] = carry_sf; dj.bytes[1] = kSfBytes;
                            dj.src[2] = src_x;    dj.bytes[2] = config.hidden;
                            dj.src[3] = src_sf;   dj.bytes[3] = kSfBytes;
                            dj.peer = static_cast<uint16_t>(peer);
                            dj.count = 4u;
                            dj.flag = 0u;
                            emit_job(dj);
                            has_carry = false;
                        }
                    }
                }
                if (has_carry) {
                    FastWqeJob dj{};
                    dj.dst_offset = carry_dst;
                    dj.src[0] = carry_x;  dj.bytes[0] = config.hidden;
                    dj.src[1] = carry_sf; dj.bytes[1] = kSfBytes;
                    dj.peer = static_cast<uint16_t>(peer);
                    dj.count = 2u;
                    dj.flag = 0u;
                    emit_job(dj);
                }
                if (batch_rows > 0u) {
                    if (n_readies == 8u) flush_readies(batch == 0u, batch);
                    const uint64_t ready_slot = uint64_t{rank} * layout::kDispatchBatchesPerPeer + batch;
                    readies[n_readies++] = {
                        static_cast<uint16_t>(peer),
                        kWorkspace.dispatch_chunk_ready.offset + ready_slot * kL2SectorBytes,
                        reinterpret_cast<uint64_t>(&ready_source->epoch),
                    };
                    trace.end(PhaseEvent::DispatchWritePack, pack_begin, e_begin, peer, batch_rows, batch);
                }
            }
        }

        flush_readies(batch == 0u, batch);
        cursor.peer_step = core;
        if (batch == 0u) {
            cursor.stage = DispatchStage::kStageBg1;
        } else if (batch == 1u) {
            cursor.bg1_head = state->head;
            cursor.bg1_completions = state->completions;
            cursor.stage = DispatchStage::kStageBg2;
        } else {
            cursor.bg2_head = state->head;
            cursor.bg2_completions = state->completions;
            cursor.stage = DispatchStage::kWaitBg1;
        }
    }
}

template <bool kTrace>
__aicore__ inline void commit_staged_dispatch(DispatchCursor& cursor, tilexr_combine::Jetty& jetty,
                                              bool commit_bg1, bool commit_bg2, PhaseTrace<kTrace>& trace) {
    if (cursor.done) return;
    if (cursor.stage == DispatchStage::kWaitBg1 and commit_bg1) {
        commit_dispatch(jetty, cursor.bg1_head, cursor.bg1_completions, trace);
        cursor.stage = DispatchStage::kWaitBg2;
    }
    if (cursor.stage == DispatchStage::kWaitBg2 and commit_bg2) {
        commit_dispatch(jetty, cursor.bg2_head, cursor.bg2_completions, trace);
        cursor.stage = DispatchStage::kDone;
        cursor.done = true;
    }
}

} // namespace deep_gemm::ep64_dispatch
