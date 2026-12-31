#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// All pools must select the same producer before consuming a private ring.
#include <deep_gemm/megamoe_pooled/layout.hpp>

namespace deep_gemm::megamoe_pooled {

inline constexpr uint32_t kUnifiedMaxBlocks = 128u;
inline constexpr uint32_t kUnifiedMaxExperts = 16u;
inline constexpr uint32_t kUnifiedMaxW = 16u;
inline constexpr uint32_t kUnifiedMaxS = 16u;
inline constexpr uint32_t kUnifiedMaxG = kMaxAICores;
__aicore__ inline bool spsc_1w_eligible(const RunConfig& cfg) {
    return ((cfg.reserved & 134217728u) != 0u) &&
           cfg.shape.num_block_slots > 0u && cfg.shape.num_block_slots <= 128u &&
           cfg.shape.local_experts() <= 16u;
}

__aicore__ inline bool external_gmm_dispatcher(const RunConfig& cfg) {
    return (cfg.reserved & 8u) == 0u &&
           cfg.pool_map.pool_size[static_cast<uint32_t>(PoolId::kS)] >= 2u;
}

// Also used by the GM weights-plan loader. Do not copy RunConfig to the stack.
template <typename Config>
__aicore__ inline bool unified_wsg_eligible(const Config& cfg) {
    if ((cfg.w_pace_flags & kWsgPaceFlagUnifiedSched) == 0u) return false;
    const uint32_t ng = cfg.pool_map.pool_size[static_cast<uint32_t>(PoolId::kG)];
    const uint32_t nw = cfg.pool_map.pool_size[static_cast<uint32_t>(PoolId::kW)];
    const uint32_t ns = cfg.pool_map.pool_size[static_cast<uint32_t>(PoolId::kS)];
    return (cfg.reserved & 8u) == 0u && cfg.regions.g_private.bytes >= 201ull * kSignalStrideBytes &&
           cfg.shape.num_block_slots > 0u && cfg.shape.num_block_slots <= kUnifiedMaxBlocks &&
           cfg.shape.num_ranks && cfg.shape.num_experts / cfg.shape.num_ranks <= kUnifiedMaxExperts &&
           ng >= 1u && ng <= kUnifiedMaxG && nw >= 1u && nw <= kUnifiedMaxW &&
           ns >= 2u && ns <= kUnifiedMaxS;
}

__aicore__ inline bool uses_one_word_dispatcher(const RunConfig& cfg) {
    return external_gmm_dispatcher(cfg) && (spsc_1w_eligible(cfg) || unified_wsg_eligible(cfg));
}

__aicore__ inline bool uses_ready_ring(const RunConfig& cfg) {
    return (cfg.flags_ext & kFlagExtCombineReadyRing) != 0u &&
           cfg.regions.g_private.bytes >= kCombineReadyRingMinGPrivateBytes &&
           uses_one_word_dispatcher(cfg);
}

// The compact ring must leave space for routed work while the shared tail is held.
__aicore__ inline bool valid_schedule(const RunConfig& cfg) {
    if ((cfg.w_pace_flags & kWsgPaceFlagUnifiedSched) && !unified_wsg_eligible(cfg)) return false;
    if ((cfg.w_pace_flags & 32u) && !uses_one_word_dispatcher(cfg)) return false;
    if (!cfg.act_ring_slots) return true;
    const auto& shape = cfg.shape;
    if (!uses_one_word_dispatcher(cfg) || cfg.act_ring_slots > shape.num_block_slots ||
        wpool_ring_slots(cfg.reserved) != 0u) return false;
    const uint32_t shared = compute_early_shared_blocks(
        shape.num_shared_experts, shape.num_max_tokens_per_rank, shape.num_block_slots);
    return !shared || ((cfg.w_pace_flags & 1024u) && cfg.act_ring_slots > shared &&
                      (cfg.flags & kFlagSwigluEmitEarlyShared) &&
                      shape.num_max_tokens_per_rank <= shared * kBlockM);
}

} // namespace deep_gemm::megamoe_pooled
