#pragma once

#include <deep_gemm/ep64_dispatch/layout.hpp>
#include <deep_gemm/ep64_dispatch/tilexr_channel.hpp>

namespace deep_gemm::ep64_dispatch {

// The MTE comparison uses the same source-local route slots as URMA. AIV1
// borrows one push stage until Dispatch finishes, before Combine can start.
template <const auto& kWorkspace>
__simt_vf__ __aicore__ __launch_bounds__(layout::kDispatchSimtThreads)
void vf_pack_intra_row(__ubuf__ uint32_t* out, __gm__ uint32_t* routes, uint32_t expert,
                       uint32_t slot, uint32_t first_rows, __gm__ uint32_t* x, __gm__ uint32_t* sf) {
    constexpr auto& cfg = kWorkspace.config;
    constexpr uint32_t nx = cfg.hidden / 4, ns = cfg.num_input_sf_pairs / 2;
    static_assert((nx + ns) * 4 == layout::dispatch_zc_row_stride(cfg.hidden));
    static_assert((nx + ns) * 4 <= 2 * cfg.hidden);
    const bool second = slot >= first_rows;
    const uint32_t idx = (expert + second) * cfg.num_src_slots_per_expert + (second ? slot - first_rows : slot);
    const uint32_t token = asc_ldcg(routes + idx) / cfg.num_topk;
    for (uint32_t j = threadIdx.x; j < nx + ns; j += layout::kDispatchSimtThreads)
        out[j] = j < nx ? asc_ldcg(x + token * nx + j) : asc_ldcg(sf + token * ns + (j - nx));
    asc_threadfence();
}

// One range per peer/batch fragment. A pair may straddle the expert boundary.
// The scalar side never reads individual routes or writes per-row addresses.
struct DispatchRange {
    uint64_t inbox, ready_dst, epoch_addr;
    uint32_t peer, first_expert, first_rows, row_begin;
    uint32_t rows, bb_begin, job_begin, job_end, ready, flags;
};
static_assert(sizeof(DispatchRange) == 64);

template <const auto& kWorkspace>
__simt_vf__ __aicore__ __launch_bounds__(layout::kDispatchSimtThreads)
void vf_build_fast_wqes(__ubuf__ const DispatchRange* ranges,
                        __ubuf__ const TileXRPeerCacheEntry* cache,
                        __ubuf__ uint64_t* out, __gm__ uint32_t* routes,
                        uint64_t x, uint64_t sf, uint32_t jobs, uint32_t head,
                        uint32_t depth, uint64_t token_hi) {
    constexpr auto& cfg = kWorkspace.config;
    constexpr uint32_t sf_bytes = cfg.num_input_sf_pairs * sizeof(int16_t);
    constexpr uint32_t stride = layout::dispatch_zc_row_stride(cfg.hidden);
    constexpr uint32_t width = 16;
    const uint32_t lane = threadIdx.x % width;
    uint32_t range = 0;
    for (uint32_t i = threadIdx.x / width; i < jobs; i += layout::kDispatchSimtThreads / width) {
        while (i >= ranges[range].job_end) ++range;
        const auto& r = ranges[range];
        const uint32_t row = (i - r.job_begin) * 2;
        const bool last = i + 1 == r.job_end;
        const bool ready = last && r.ready;
        if (ready && lane >= 8) continue;
        const uint32_t count = ready ? 1u : (row + 1 < r.rows ? 4u : 2u);
        const uint32_t bb = r.bb_begin + row;
        const auto& peer = cache[r.peer];
        uint64_t v = 0;
        if (lane == 0) {
            const uint32_t h = head + bb;
            const uint64_t flags = last ? r.flags : 0;
            v = peer.word0_base | (h & (depth - 1)) | (flags << 16) |
                (static_cast<uint64_t>((h & depth) == 0) << 31);
        } else if (lane == 1) {
            v = peer.word1 + (static_cast<uint64_t>(count - 1) << 24);
        } else if (lane < 4) {
            v = peer.eid[lane - 2];
        } else if (lane == 4) {
            v = peer.token_value;
        } else if (lane == 5) {
            v = peer.remote_base + (ready ? r.ready_dst : r.inbox + uint64_t{row} * stride);
        } else if (ready) {
            v = lane == 6 ? token_hi | sizeof(uint64_t) : r.epoch_addr;
        } else if (lane < 6 + 2 * count) {
            const uint32_t sge = (lane - 6) / 2;
            if (lane & 1) {
                const uint32_t slot = r.row_begin + row + sge / 2;
                const bool second = slot >= r.first_rows;
                const uint64_t expert = r.first_expert + static_cast<uint32_t>(second);
                const uint64_t idx = expert * cfg.num_src_slots_per_expert + (second ? slot - r.first_rows : slot);
                const uint64_t token = asc_ldcg(routes + idx) / cfg.num_topk;
                v = (sge & 1) ? sf + token * sf_bytes : x + token * cfg.hidden;
            } else {
                v = token_hi | ((sge & 1) ? sf_bytes : cfg.hidden);
            }
        }
        out[bb * 8 + lane] = v;
    }
    asc_threadfence();
}

} // namespace deep_gemm::ep64_dispatch
