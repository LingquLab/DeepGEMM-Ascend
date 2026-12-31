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

// Unified WSG uses the otherwise idle SPSC status lines 72..103. No
// intersection with task words (104..167) or the Combine ring (200..215).
inline constexpr uint32_t kWsgDoneStride = 32u;
inline constexpr uint32_t kWsgDoneBytes = 64u * kWsgDoneStride;
inline constexpr uint32_t kUnifiedGDoneLine = 72u;
inline constexpr uint32_t kWsgInputOffset = kUnifiedGDoneLine * kSignalStrideBytes + kWsgDoneBytes;
inline constexpr uint32_t kWsgWBase = 32u;
inline constexpr uint32_t kWsgSBase = 48u;
inline constexpr uint32_t kWsgShared = 31u;

__aicore__ inline __gm__ uint32_t* wsg_done_ptr(uint64_t base, const RegionEntry& priv, uint32_t worker) {
    return reinterpret_cast<__gm__ uint32_t*>(static_cast<uintptr_t>(
        base + priv.offset + kUnifiedGDoneLine * kSignalStrideBytes + worker * kWsgDoneStride));
}

__aicore__ inline __gm__ uint64_t* wsg_input_ptr(uint64_t base, const RegionEntry& priv, uint32_t slot) {
    return reinterpret_cast<__gm__ uint64_t*>(static_cast<uintptr_t>(base + priv.offset + kWsgInputOffset)) + slot;
}

__aicore__ inline uint64_t wsg_pack_input(uint32_t gen, uint32_t expert, uint32_t first, uint32_t valid) {
    return (uint64_t{gen} << 48u) | (uint64_t{expert == kNone ? kWsgShared : expert} << 41u) |
           (uint64_t{valid} << 32u) | first;
}

// Fixed-order W producers can otherwise stall on W2Free for a retained
// block while G1 still needs a later W1. Keep the original order up to
// the first W2 slot reuse, then issue remaining W1 before remaining W2.
// Independent W1/W2 producers pass fifo_ring = 0.
__aicore__ inline void decode_weight_task(uint32_t t, uint32_t experts, bool alternating,
                                          uint32_t fifo_ring, uint32_t& layer, uint32_t& expert) {
    const uint32_t first_reuse = fifo_ring * 2u + (alternating ? 0u : (fifo_ring & 1u));
    if (fifo_ring && fifo_ring < experts && t >= first_reuse) {
        layer = t < experts + fifo_ring ? 0u : 1u;
        expert = t - (layer == 0u ? fifo_ring : experts);
    } else if (alternating) {
        layer = t & 1u;
        expert = t >> 1u;
    } else {
        const uint32_t base = (t >> 2u) * 2u;
        const uint32_t size = base + 2u <= experts ? 2u : 1u;
        const uint32_t offset = t & 3u;
        layer = offset < size ? 0u : 1u;
        expert = base + (layer == 0u ? offset : offset - size);
    }
}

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
    const bool unified = (cfg.w_pace_flags & kWsgPaceFlagUnifiedSched) != 0u;
    if ((cfg.w_pace_flags & kWsgPaceFlagBulkDone) && !unified) return false;
    if (unified) {
        const auto& shape = cfg.shape;
        if (!unified_wsg_eligible(cfg) || (cfg.w_pace_flags & kWsgPaceFlagTaskMirror) ||
            shape.a_routed() > 31u || shape.a_shared() > 32u || shape.num_z_slices() > 31u ||
            shape.hidden / kMxGroupSize >= 512u || shape.intermediate_hidden / kMxGroupSize >= 512u)
            return false;
    }
    if ((cfg.w_pace_flags & (32u | kWsgPaceFlagTaskMirror)) && !uses_one_word_dispatcher(cfg)) return false;
    if ((cfg.w_pace_flags & kWsgPaceFlagTaskMirror) && (cfg.w_pace_flags & 4096u)) return false;
    if (unified || (cfg.w_pace_flags & kWsgPaceFlagGmm2Fifo)) {
        // Retained G2 blocks must not hold credits needed by a later G1.
        if (!uses_one_word_dispatcher(cfg) || cfg.act_ring_slots != 0u ||
            cfg.shape.num_block_slots <= kGmm2FifoReserve) return false;
    }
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
