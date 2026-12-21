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
    __aicore__ bool four(__gm__ const uint32_t* base) const {
        const uint32_t a = MemOps::load32(base);
        const uint32_t b = MemOps::load32(base + stride);
        const uint32_t c = MemOps::load32(base + 2u * stride);
        const uint32_t d = MemOps::load32(base + 3u * stride);
        return a == epoch || b == epoch || c == epoch || d == epoch;
    }
    template<uint32_t N>
    __aicore__ bool fixed() const {
        for (uint32_t i = 0; i < N; i += 4u)
            if (four(peers + i * stride)) return true;
        return false;
    }
    __aicore__ bool full() const {
        static_assert(kNumPools == 5u);
        if (local_only() || four(pools) || MemOps::load32(pools + 4u * stride) == epoch) return true;
        if (ranks == 8u) return fixed<8>();
#if defined(DEEP_GEMM_COMBINE_UNROLL_EP16) && DEEP_GEMM_COMBINE_UNROLL_EP16
        if (ranks == 16u) {
            // S3-A: independent groups. Always sample all sixteen peer slots.
            const bool a = four(peers);
            const bool b = four(peers + 4u * stride);
            const bool c = four(peers + 8u * stride);
            const bool d = four(peers + 12u * stride);
            return (a || b) || (c || d);
        }
#else
        if (ranks == 16u) return fixed<16>();
#endif
        if (ranks == 32u) return fixed<32>();
        uint32_t i = 0;
        for (; i + 4u <= ranks; i += 4u)
            if (four(peers + i * stride)) return true;
        for (; i < ranks; ++i)
            if (MemOps::load32(peers + i * stride) == epoch) return true;
        return false;
    }
};
}  // namespace deep_gemm::megamoe_pooled::combine
