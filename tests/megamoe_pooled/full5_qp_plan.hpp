#pragma once

#include <cstdint>
#include <string_view>

namespace pooled_full5 {

inline constexpr uint32_t kSharedQps = 32u;

// Counts refer to CLOS queues. The seven same-node FullMesh queues have a separate domain.
struct QpPlan {
    uint32_t d_six, d_two, c_six, c_two;
    uint32_t six_port_qps, two_port_qps;
};

constexpr QpPlan qp_plan(std::string_view mode, bool fused, uint32_t nodes, uint32_t nd, uint32_t senders) {
    const bool mixed = mode == "mixed" || (mode == "auto" && (fused || nodes > 1u));
    // Split32 TX uses 16 primary and 8 secondary CLOS SQs. Combine reuses a
    // subset after the drain. Independent pools need disjoint allocations.
    const uint32_t d_total = fused ? 24u : nd;
    const uint32_t d_two = mixed ? (fused ? 8u : nd / 4u) : 0u;
    const uint32_t c_two = mixed ? senders / 4u : 0u;
    const uint32_t two = fused ? d_two : d_two + c_two;
    return {d_total - d_two, d_two, senders - c_two, c_two, kSharedQps - two, two};
}

}  // namespace pooled_full5
