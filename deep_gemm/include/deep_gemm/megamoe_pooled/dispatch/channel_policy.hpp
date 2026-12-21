// Copyright (c) 2026, DeepGEMM Ascend contributors.
#pragma once

#include <cstdint>
#include <deep_gemm/megamoe_pooled/common.hpp>

namespace deep_gemm::megamoe_pooled::dispatch {

// Host only. All ranks use the same scheduled BS, including ranks with zero local tokens.
struct IntraNodePolicy {
    enum class Mode { kMte, kUrma, kAuto };
    Mode mode = Mode::kMte;
    uint32_t urma_min_bs = 512u;

    constexpr bool fullmesh(uint32_t scheduled_bs) const {
        return mode == Mode::kUrma || (mode == Mode::kAuto && scheduled_bs >= urma_min_bs);
    }
};

// Keep the peer's inbox offsets, drop all QP state.
inline CommChannelDesc mte_dispatch_input(const CommChannelDesc& input, uint64_t peer_mem_base) {
    CommChannelDesc d{};
    d.owner_pool = input.owner_pool;
    d.direction = input.direction;
    d.peer_rank = input.peer_rank;
    d.owner_worker_id = input.owner_worker_id;
    d.backend = static_cast<uint32_t>(CommBackend::kMte);
    d.remote_reg_base = peer_mem_base;
    d.remote_reg_bytes = input.remote_reg_bytes;
    d.remote_active_offset = input.remote_active_offset;
    d.remote_active_bytes = input.remote_active_bytes;
    d.explicit_payload_base = 1u;
    return d;
}

inline void use_intra_node_mte(CommChannelDesc& d, bool same_node, uint64_t peer_mem_base) {
    if (same_node && d.owner_pool == static_cast<uint32_t>(PoolId::kD) &&
        d.direction == static_cast<uint32_t>(CommDirection::kDispatchInput)) {
        d = mte_dispatch_input(d, peer_mem_base);
    }
}

}  // namespace deep_gemm::megamoe_pooled::dispatch
