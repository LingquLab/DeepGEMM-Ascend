#pragma once

#include <cstdint>

#if defined(__CCE__)
#define DG_SENTINEL_AICORE __aicore__
#else
#define DG_SENTINEL_AICORE
#endif

namespace deep_gemm::ep64_dispatch {

// Each stage holds the routes of one token. A free descriptor does not imply
// that its UB is writable: the caller must consume its MTE3 -> MTE2 empty credit.
struct SentinelPreloadStages {
    static constexpr uint32_t count = 2;
    static constexpr uint32_t invalid = ~uint32_t{0};
    struct Stage {
        uint32_t token = invalid;
        uint32_t issued = 0;
    } stages[count]{};
    uint32_t next_stage = 0;
    uint32_t loads_issued = 0;

    DG_SENTINEL_AICORE constexpr uint32_t find(uint32_t token) const {
        for (uint32_t s = 0; s < count; ++s)
            if (stages[s].token == token) return s;
        return invalid;
    }

    DG_SENTINEL_AICORE constexpr uint32_t acquire(uint32_t token, uint32_t valid, uint32_t ready) {
        if (const uint32_t s = find(token); s != invalid) return s;
        if (valid != 0 && (ready & valid) == 0) return invalid;
        // At most one incomplete token may retain UB across probes. Keep the
        // other stage available for a later, fully ready token to bypass it.
        if ((ready & valid) != valid)
            for (const auto& stage : stages)
                if (stage.token != invalid) return invalid;
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t s = (next_stage + i) % count;
            if (stages[s].token != invalid) continue;
            stages[s] = {token, 0};
            next_stage = (s + 1) % count;
            return s;
        }
        return invalid;
    }

    DG_SENTINEL_AICORE constexpr void release(uint32_t s) { stages[s] = {}; }

    // Pack valid inputs in original route-slot order, regardless of arrival.
    DG_SENTINEL_AICORE static constexpr uint32_t input_row(uint32_t valid, uint32_t route) {
        uint32_t row = 0;
        for (uint32_t i = 0; i < route; ++i) row += (valid >> i) & 1u;
        return row;
    }
};

}  // namespace deep_gemm::ep64_dispatch

#undef DG_SENTINEL_AICORE
