#pragma once

#include <deep_gemm/ep64_dispatch/combine_tilexr.hpp>
#include <deep_gemm/ep64_dispatch/comm.hpp>

namespace deep_gemm::ep64_dispatch {

// SIMT warp-parallel SF packer: copies compact SF rows in GM while PIPE_S builds WQEs in UB.
template <const auto& kWorkspace>
__simt_vf__ __aicore__ __launch_bounds__(layout::kDispatchSimtThreads)
void vf_pack_dispatch_sf(__gm__ int16_t* sf_base,
                         __gm__ uint32_t* routes,
                         __gm__ uint8_t* sf_dst,
                         uint32_t count) {
    constexpr auto& kConfig = kWorkspace.config;
    constexpr uint32_t kWarp = comm::kNumThreadsPerWarp;
    constexpr uint32_t kNumWarps = layout::kDispatchSimtThreads / kWarp;
    constexpr uint32_t kSfBytes = kConfig.num_input_sf_pairs * sizeof(int16_t);
    constexpr uint32_t kSfStride = layout::dispatch_zc_sf_stride(kConfig.hidden);
    static_assert(kSfBytes % sizeof(uint64_t) == 0);
    constexpr uint32_t kSfU64 = kSfBytes / sizeof(uint64_t);

    const uint32_t warp_idx = threadIdx.x / kWarp;
    const uint32_t lane = threadIdx.x % kWarp;
    for (uint32_t r = warp_idx; r < count; r += kNumWarps) {
        uint32_t token = lane == 0 ? asc_ldcg(routes + r) / kConfig.num_topk : 0u;
        token = asc_shfl(token, 0);
        auto src_sf = reinterpret_cast<__gm__ uint64_t*>(sf_base + uint64_t{token} * kConfig.num_input_sf_pairs);
        auto dst_sf = reinterpret_cast<__gm__ uint64_t*>(sf_dst + uint64_t{r} * kSfStride);
        for (uint32_t u = lane; u < kSfU64; u += kWarp)
            asc_stcg(dst_sf + u, asc_ldcg(src_sf + u));
    }
    asc_threadfence();
}

// Each core issues its two passes before starting pull. The prefix index
// enumerates the first two nonempty packets per peer, including sparse experts.
struct DispatchCursor {
    uint32_t index;
    uint64_t retired_mask = 0;
    bool prefix = true;
    bool done = false;
};

template <const auto& kWorkspace, bool kTrace, class Retire>
__aicore__ inline void advance_fast_dispatch(
        DispatchCursor& cursor, tilexr_combine::Jetty& jetty, __gm__ uint8_t* buffer,
        __ubuf__ int64_t* offsets, uint32_t rank, uint32_t core, uint64_t epoch,
        const Retire& retire, PhaseTrace<kTrace>& trace) {
    constexpr auto& config = kWorkspace.config;
    constexpr uint32_t ranks = config.num_ranks, local = config.num_experts / ranks;
    constexpr uint32_t lanes = layout::dispatch_send_lanes(ranks, true);
    constexpr uint32_t capacity = tilexr_combine::kBatchRows;
    static_assert(ranks <= 64);
    static_assert(layout::dispatch_chunk_wqe_count(layout::kDispatchChunkRows) <= capacity);
    struct Ready {
        uint32_t peer;
        uint64_t offset;
        __gm__ uint64_t* source;
    };
    Ready ready[capacity / layout::dispatch_chunk_wqe_count(1)];
    uint32_t pending = 0;
    bool packing_sf = false;
    auto state = jetty.state;
    const auto flush = [&]() __aicore__ {
        if (!pending) return;
        const auto begin = trace.now();
        if (packing_sf) {
            constexpr PipeEvent<PIPE_V, PIPE_S> packed{0};
            notify<PIPE_V, PIPE_S>(packed);
            wait<PIPE_V, PIPE_S>(packed);
            packing_sf = false;
        }
        for (uint32_t i = 0; i < pending; ++i) {
            state->head = jetty.write_at(state->head, ready[i].peer, ready[i].offset, ready[i].source, 8);
            if (i == 0 or i + 1 == pending)
                jetty.mark_ready(i + 1 == pending);
        }
        jetty.flush_stage();
        constexpr PipeEvent<PIPE_MTE3, PIPE_S> published{3};
        notify<PIPE_MTE3, PIPE_S>(published);
        wait<PIPE_MTE3, PIPE_S>(published);
        jetty.commit();
        trace.end(PhaseEvent::DispatchExpertChunkPost, begin, core, pending, state->head, cursor.prefix);
        pending = 0;
    };

    const uint32_t limit = cursor.prefix ? 2 * ranks : config.num_experts * lanes;
    for (; cursor.index < limit; cursor.index += kNumAICores) {
        const uint32_t peer = cursor.prefix ? cursor.index % ranks : cursor.index / lanes % ranks;
        if (!jetty.has_peer(peer)) continue;
        const uint32_t first = cursor.prefix ? 0 : cursor.index / (lanes * ranks);
        const uint32_t end = cursor.prefix ? local : first + 1;
        for (uint32_t e = first; e < end; ++e) {
            const uint32_t expert = peer * local + e;
            const auto source = kWorkspace.dispatch_expert_source.get_ptr(buffer, expert);
            if (asc_load_dev(&source->epoch) != epoch) {
                flush();
                return;
            }
            asc_sync_data_barrier(DSB_DDR);
            const uint32_t total = asc_load_dev(&source->rows);
            const uint32_t raw_prefix = asc_load_dev(&source->packet_prefix);
#if DG_DISPATCH_RETIRE_MODE == 1
            if (raw_prefix & layout::kPeerRetiredBit)
                cursor.retired_mask |= 1ULL << peer;
            const uint32_t prefix = raw_prefix & ~layout::kPeerRetiredBit;
#else
            const uint32_t prefix = raw_prefix;
#endif
            const uint32_t chunks = layout::dispatch_chunk_count(total);
            const uint32_t warm = layout::dispatch_warm_chunks(prefix, chunks);
            uint32_t chunk;
            if (cursor.prefix) {
                const uint32_t wanted = cursor.index / ranks;
                if (wanted < prefix or wanted >= prefix + warm) continue;
                chunk = wanted - prefix;
            } else {
                chunk = warm + cursor.index % lanes;
            }
            if (chunk >= chunks) continue;
            if (!(cursor.retired_mask & (1ULL << peer))) {
                auto peer_base = layout::SymBuffer::map(buffer, peer, offsets);
                if (asc_load_dev(&kWorkspace.retired.get_ptr(peer_base)->epoch) < epoch - 1) {
                    flush();
                    return;
                }
                cursor.retired_mask |= 1ULL << peer;
            }
            do {
                const uint32_t row = chunk * layout::kDispatchChunkRows;
                const uint32_t count = min(layout::kDispatchChunkRows, total - row);
                const uint32_t needed = layout::dispatch_chunk_wqe_count(count);
                const auto full = [&]() __aicore__ {
                    return state->head - state->start_head + pending + needed + layout::kDispatchSqReserve >= state->sq_depth or
                           state->completions - state->completed + 1 >= state->cq_depth;
                };
                if (jetty.num_written_wqes + pending + needed > capacity or full()) {
                    flush();
                    if (full()) retire();
                }
                if (!pending) jetty.begin_stage(state->head);
                const auto begin = trace.now();
                const uint32_t packet = prefix + chunk;
                const uint64_t remote = rank * kWorkspace.dispatch_packets_per_source + packet;
                const uint64_t x_offset = kWorkspace.dispatch_expert_inbox.offset + remote * kWorkspace.dispatch_packet_bytes;
                const auto sf_offset = x_offset + layout::dispatch_zc_sf_offset(config.hidden);
                const auto routes = kWorkspace.expert_token_topk_idx.get_ptr(buffer,
                    uint64_t{expert} * config.num_src_slots_per_expert + row);
                const auto x = kWorkspace.input.acts.data.get_ptr(buffer);
                const auto sf = kWorkspace.input.acts.sf.get_ptr(buffer);
                const auto packed = kWorkspace.dispatch_expert_send.get_ptr(buffer,
                    (peer * kWorkspace.dispatch_packets_per_source + packet) * kWorkspace.dispatch_sf_packet_bytes);
                if (count > 1) {
                    asc_vf_call<vf_pack_dispatch_sf<kWorkspace>>(
                        dim3(layout::kDispatchSimtThreads, 1, 1), sf, routes, packed, count);
                    packing_sf = true;
                }
                for (uint32_t r = 0; r < count; ++r) {
                    const uint32_t token = asc_load_dev(routes + r) / config.num_topk;
                    state->head = jetty.write_at(state->head, peer, x_offset + uint64_t{r} * config.hidden,
                        x + uint64_t{token} * config.hidden, config.hidden);
                    if (count == 1)
                        state->head = jetty.write_at(state->head, peer, sf_offset,
                            sf + uint64_t{token} * config.num_input_sf_pairs, config.num_input_sf_pairs * sizeof(int16_t));
                }
                if (count > 1)
                    state->head = jetty.write_at(state->head, peer, sf_offset, packed,
                        count * layout::dispatch_zc_sf_stride(config.hidden));
                ready[pending++] = {peer, kWorkspace.dispatch_chunk_ready.offset + remote * kL2SectorBytes, &source->epoch};
                trace.end(PhaseEvent::DispatchWritePack, begin, expert, peer, count, chunk);
                if (cursor.prefix) break;
                chunk += lanes;
            } while (chunk < chunks);
            if (cursor.prefix) break;
        }
    }
    flush();
    cursor.done = !cursor.prefix;
    cursor.prefix = false;
    cursor.index = core;
}

} // namespace deep_gemm::ep64_dispatch
