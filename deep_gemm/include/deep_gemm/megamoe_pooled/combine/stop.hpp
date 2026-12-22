#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// Cache addresses only. Each full check samples the same epoch words as
// any_abort_active(), including all pool and remote slots on a clean path.
#include <deep_gemm/megamoe_pooled/common.hpp>

namespace deep_gemm::megamoe_pooled::combine {
template<class MemOps>
struct StopSignals {
    __gm__ const uint32_t *local, *pools, *peers;
    uint32_t epoch, ranks;
    static constexpr uint32_t stride = kSignalStrideBytes / sizeof(uint32_t);
    __aicore__ explicit StopSignals(const RunConfig& r)
        : local(signal_ptr(r.workspace_base, r.regions.local_stop)),
          pools(signal_ptr(r.workspace_base, r.regions.abort_slots)),
          peers(signal_ptr(r.workspace_base, r.regions.peer_abort)),
          epoch(r.epoch), ranks(r.shape.num_ranks) {}

    __aicore__ bool local_only() const { return MemOps::load32(local) == epoch; }
    __aicore__ uint32_t four_mask(__gm__ const uint32_t* base) const {
        const uint32_t a = MemOps::load32(base);
        const uint32_t b = MemOps::load32(base + stride);
        const uint32_t c = MemOps::load32(base + 2u * stride);
        const uint32_t d = MemOps::load32(base + 3u * stride);
        return static_cast<uint32_t>(a == epoch) | static_cast<uint32_t>(b == epoch) |
               static_cast<uint32_t>(c == epoch) | static_cast<uint32_t>(d == epoch);
    }
    __aicore__ uint32_t group16(__gm__ const uint32_t* base) const {
        return four_mask(base) | four_mask(base + 4u * stride) |
               four_mask(base + 8u * stride) | four_mask(base + 12u * stride);
    }
    __aicore__ bool full() const {
        static_assert(kNumPools == 5u);
        const uint32_t local_hit = static_cast<uint32_t>(local_only()) |
            four_mask(pools) | static_cast<uint32_t>(MemOps::load32(pools + 4u * stride) == epoch);
        if (local_hit) return true;
        if (ranks == 8u) return (four_mask(peers) | four_mask(peers + 4u * stride)) != 0u;
        if (ranks == 16u) return group16(peers) != 0u;
        if (ranks == 32u) return (group16(peers) | group16(peers + 16u * stride)) != 0u;
        if (ranks == 64u) {
            const uint32_t lo = group16(peers) | group16(peers + 16u * stride);
            const uint32_t hi = group16(peers + 32u * stride) | group16(peers + 48u * stride);
            return (lo | hi) != 0u;
        }
        uint32_t i = 0;
        for (; i + 4u <= ranks; i += 4u)
            if (four_mask(peers + i * stride)) return true;
        for (; i < ranks; ++i)
            if (MemOps::load32(peers + i * stride) == epoch) return true;
        return false;
    }
};
}  // namespace deep_gemm::megamoe_pooled::combine
