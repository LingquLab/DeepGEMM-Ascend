#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// MegaMoE v2 layered public header 1/6: read-only compile-time constants and enums.
// Maintained by ③ GMM; read-only across all five pools (README.md §7.1, §7.2).

#include <cstdint>

#include <deep_gemm/common.hpp>

namespace deep_gemm::megamoe_pooled {

// -----------------------------------------------------------------------------
// Protocol version and global cross-module geometry constants
// -----------------------------------------------------------------------------

inline constexpr uint32_t kProtocolVersion = 2u;
inline constexpr uint32_t kNone = 0xffffffffu;

#ifndef DEEP_GEMM_POOLED_BLOCK_M
#define DEEP_GEMM_POOLED_BLOCK_M 128u
#endif
#ifndef DEEP_GEMM_POOLED_BLOCK_N
#define DEEP_GEMM_POOLED_BLOCK_N 512u
#endif
#ifndef DEEP_GEMM_POOLED_BLOCK_K
#define DEEP_GEMM_POOLED_BLOCK_K 256u
#endif

inline constexpr uint32_t kBlockM = DEEP_GEMM_POOLED_BLOCK_M;
inline constexpr uint32_t kBlockN = DEEP_GEMM_POOLED_BLOCK_N;
inline constexpr uint32_t kBlockK = DEEP_GEMM_POOLED_BLOCK_K;

inline constexpr uint32_t kMxGroupSize = 32u;
inline constexpr uint32_t kMxSfDivisor = MX_SF_DIVISOR;  // 64

static_assert(kBlockM >= 16u && kBlockM % FRAC_MN == 0u, "kBlockM must be a positive multiple of 16");
static_assert(kBlockN >= 128u && kBlockN % 128u == 0u, "kBlockN must be a positive multiple of 128");
static_assert(kBlockK >= 64u && kBlockK % kMxSfDivisor == 0u, "kBlockK must be a positive multiple of 64");

inline constexpr uint32_t kNumPools = 5u;
inline constexpr uint32_t kMaxAICores = kNumAICores;  // 32
inline constexpr uint32_t kMaxAIVCores = kNumAIVs;    // 64
inline constexpr uint32_t kNumWeightPoolsPerLayer = 3u;
inline constexpr uint32_t kWeightPoolSlots = kNumWeightPoolsPerLayer;  // Alias (MM-016)
inline constexpr uint32_t kMaxTopk = 32u;
inline constexpr uint32_t kMaxSharedExperts = 2u;
inline constexpr uint32_t kMaxRanks = 256u;
inline constexpr uint32_t kMaxLocalExperts = 512u;

// Alignment and stride constants (MM-001, MM-005, MM-007, MM-016)
inline constexpr uint64_t kRegionAlignBytes = kL2SectorBytes;        // 128 B
inline constexpr uint64_t kSignalStrideBytes = kL2SectorBytes;       // 128 B
inline constexpr uint64_t kBlockDescStrideBytes = kL2SectorBytes;    // 128 B
inline constexpr uint64_t kBlockStrideBytes = kBlockDescStrideBytes; // Alias
inline constexpr uint64_t kErrorStrideBytes = kL2SectorBytes;        // 128 B
inline constexpr uint64_t kExpertCountStrideBytes = kL2SectorBytes;  // 128 B
inline constexpr uint64_t kRowDescBytes = 20u;                       // 20 B packed
inline constexpr uint64_t kRowBytes = kRowDescBytes;                 // Alias
inline constexpr uint64_t kRowSlotBytes = static_cast<uint64_t>(kBlockM) * kRowDescBytes;  // 2560 B

// -----------------------------------------------------------------------------
// Strong enumerations (MM-005, MM-009, MM-014)
// -----------------------------------------------------------------------------

enum class PoolId : uint32_t {
    kDispatch = 0u,
    kWeights = 1u,
    kGmm = 2u,
    kSwiglu = 3u,
    kCombine = 4u,
    // Concise aliases matching spec letters (D/W/G/S/C)
    kD = kDispatch,
    kW = kWeights,
    kG = kGmm,
    kS = kSwiglu,
    kC = kCombine,
    kDisabled = kNone,
};

inline constexpr uint32_t kWeightLayers = 2u;
inline constexpr uint32_t kAllPoolsMask = (1u << kNumPools) - 1u;
inline constexpr uint64_t kSwigluPrivateSyncBytes = kSignalStrideBytes;  // 128 B (MM-017 / S-V2-01)

// Optional RunConfig::flags bit 6: delegate Stage 1b early zero-copy shared block emission
// (b in [0, early_shared_blocks), g = 1) from Pool D (Dispatch) to Pool S (SwiGLU), so Pool D
// starts route scanning & network TX at t = 0 while idle Pool S cores publish BlockDesc/RowDesc
// + PlanReady/XReady before the first SharedGMM1 GUReady arrives.
inline constexpr uint32_t kFlagSwigluEmitEarlyShared = 1u << 6;

// Optional RunConfig::flags bit 7: fuse Pool D (32 AIV: 16 TX + 16 RX) and Pool C (32 AIV:
// kFusedCombineSendWorkers Send + kFusedCombineReduceWorkers Reduce) sequentially onto the
// last 32 AIV cores (AIV 32..63). Pool C has 0 dedicated AIVs in PoolMap; after Dispatch
// barrier_5 completes (all Dispatch SQ/CQ drained), cores [0, kFusedCombineSendWorkers) enter
// Combine Send (reusing drained QPs) and remaining cores enter Combine Reduce.
inline constexpr uint32_t kFlagFusedDispatchCombine32 = 1u << 7;
// Optional RunConfig::flags bit 8: unify task scheduling for W (16 AIV) + S (15 AIV) + G (32 AIC)
// onto the single borrowed GMM dispatcher AIV via a persistent 1-warp (32-lane) SIMT scheduler
// with UB SRAM state and 1-word 64-bit SPSC rings inside g_private (zero ABI breakage).
inline constexpr uint32_t kFlagUnifiedWsgSimtSched = 1u << 8;
// Optional RunConfig::flags bit 12: in fused split32 mode, reuse Dispatch's
// 7 drained intra-node TileXR FullMesh QPs (domain + 1000, owned 1:1 by
// Combine Send workers 8..14) for intra-node Combine traffic instead of MTE
// or shared CLOS QPs (zero IPC peerMems dependency, dedicated intra-node link).
inline constexpr uint32_t kFlagCombineFullmesh7x1 = 1u << 12;
inline constexpr uint32_t kFusedDispatchCombinePoolSize = 32u;
#ifndef DEEP_GEMM_FUSED_COMBINE_SEND_WORKERS
#define DEEP_GEMM_FUSED_COMBINE_SEND_WORKERS 16u
#endif
inline constexpr uint32_t kFusedCombineSendWorkers = DEEP_GEMM_FUSED_COMBINE_SEND_WORKERS;
inline constexpr uint32_t kFusedCombineReduceWorkers =
    kFusedDispatchCombinePoolSize - kFusedCombineSendWorkers;
static_assert(kFusedCombineSendWorkers >= 1u &&
              kFusedCombineSendWorkers < kFusedDispatchCombinePoolSize);

// Optional RunConfig::reserved (--gmm-opt) bits ported from megamoe-ring2-halfdom
// (assigned to unused bits 2 and 28..31 to avoid colliding with existing bits 0..27):
//   bit 2  (4)          : Keep Z=NORMAL_FIRST_VICTIM when kGmmOptAutoL2Cache is set (5-pool A/B)
//   bit 9  (512)        : Under bit 27 SPSC-1W, disable AIC autonomous Wave-0 SharedGMM1 (Scheme A only A/B)
//   bit 10 (1024)       : Under bit 27 SPSC-1W, disable zero-delay synthetic Early Shared (revert to polling PlanReady)
//   bit 28 (268435456)  : SwiGLU half-domain a-split matching GMM1 split_n (local-Die GU Close Hit)
//   bit 29 (536870912)  : Auto L2 policy (GMM2 Z=NOTALLOC_CLEAN unless bit 2 set; StealNAK=NOTALLOC_KEEP)
//   bit 30 (1073741824) : Lock-free WPool 2-slot ring (67.5 MiB) + w1_free/w2_free backpressure + tail-only SharedGMM2
//   bit 31 (2147483648) : Lock-free WPool 3-slot ring (101.25 MiB) + w1_free/w2_free backpressure + tail-only SharedGMM2
inline constexpr uint32_t kGmmOptAutoL2KeepZ            = 1u << 2;
inline constexpr uint32_t kGmmOptSpsc1WNoAicSelfStart   = 1u << 9;
inline constexpr uint32_t kGmmOptSpsc1WNoZeroDelayShared = 1u << 10;
inline constexpr uint32_t kGmmOptSwigluHalfDomA         = 1u << 28;
inline constexpr uint32_t kGmmOptAutoL2Cache            = 1u << 29;
inline constexpr uint32_t kGmmOptWPoolRing2             = 1u << 30;
inline constexpr uint32_t kGmmOptWPoolRing3             = 1u << 31;

__aicore__ constexpr uint32_t wpool_ring_slots(uint32_t reserved) {
    if ((reserved & kGmmOptWPoolRing2) != 0u) return 2u;
    if ((reserved & kGmmOptWPoolRing3) != 0u) return 3u;
    return 0u;
}

__aicore__ constexpr uint32_t compute_early_shared_blocks(
    uint32_t num_shared_experts, uint32_t num_tokens, uint32_t num_block_slots
) {
    if (num_shared_experts == 0u || num_tokens == 0u || num_block_slots == 0u) return 0u;
    const uint32_t total_shared = (num_tokens + kBlockM - 1u) / kBlockM;
    if (num_block_slots >= total_shared) return total_shared;
    const uint32_t half = num_block_slots / 2u;
    return half > 0u ? half : 1u;
}

// Activation ring slot mapping for GU / X2 / SF2:
//   - act_ring_slots == 0: identity mapping (returns physical block slot s).
//   - tail_shared_g2 (w_pace_flags bit 10 = 1024) with act_ring_slots > early_sh > 0:
//       dedicated slots [0, early_sh) for early shared blocks + compact ring [early_sh, act_ring_slots)
//       for routed blocks (e.g. 24A = 8 shared + 16 routed), keeping SharedGMM2 strictly at tail
//       without colliding with routed L2 working set.
//   - otherwise: flat b % act_ring_slots.
__aicore__ constexpr uint32_t megamoe_act_ring_slot(
    uint32_t b, uint32_t slot, uint32_t act_ring_slots, uint32_t early_sh, bool tail_shared_g2
) {
    if (act_ring_slots == 0u) return slot;
    if (tail_shared_g2 && early_sh > 0u && act_ring_slots > early_sh) {
        if (b < early_sh) return b;
        const uint32_t rring = act_ring_slots - early_sh;
        return early_sh + ((b - early_sh) % rring);
    }
    return b % act_ring_slots;
}

__aicore__ constexpr uint32_t megamoe_act_ring_prev_block(
    uint32_t b, uint32_t act_ring_slots, uint32_t early_sh, bool tail_shared_g2
) {
    if (act_ring_slots == 0u) return kNone;
    if (tail_shared_g2 && early_sh > 0u && act_ring_slots > early_sh) {
        if (b < early_sh) return kNone;
        const uint32_t rring = act_ring_slots - early_sh;
        const uint32_t rb = b - early_sh;
        return (rb >= rring) ? (b - rring) : kNone;
    }
    return (b >= act_ring_slots) ? (b - act_ring_slots) : kNone;
}

__aicore__ constexpr uint32_t pool_mask(PoolId pool) {
    return 1u << static_cast<uint32_t>(pool);
}

// Canonical ObjectKind::kWeightSlot object_id encoding: W1Pool[0..2]=0..2, W2Pool[0..2]=3..5.
__aicore__ constexpr uint32_t weight_slot_object_id(uint32_t layer_idx, uint32_t slot) {
    return layer_idx * kWeightPoolSlots + slot;
}

enum class BlockKind : uint32_t {
    kRouted = 0u,
    kShared = 1u,
};

enum class ErrorCode : uint32_t {
    kOk = 0u,
    kInvalidParamOrRoute = 1u,
    kInsufficientCapacity = 2u,
    kGenerationError = 3u,
    kTransportFailure = 4u,
    kWaitTimeout = 5u,
};

enum class ObjectKind : uint32_t {
    kNone = 0u,
    kLogicalBlock = 1u,
    kWeightSlot = 2u,
    kReturnSlot = 3u,
    kCommQueue = 4u,
};

enum class CommBackend : uint32_t {
    kLocalCopy = 0u,
    kMte = 1u,
    kUrma = 2u,
    kTileXrUrma = 3u,
};

enum class CommDirection : uint32_t {
    kDispatchInput = 0u,
    kCombineReturn = 1u,
    kAbortControl = 2u,
};

enum class AddressSpace : uint32_t {
    kLocalGm = 0u,
    kLocalRegisteredSend = 1u,
    kSymmetricPeer = 2u,
};

enum class ValidateStatus : uint32_t {
    kOk = 0u,
    kVersionMismatch = 1u,
    kInvalidEpoch = 2u,
    kInvalidShape = 3u,
    kCapacityOverflow = 4u,
    kInvalidPoolMap = 5u,
    kRegionMisaligned = 6u,
    kRegionOverlap = 7u,
    kNullPointer = 8u,
    kCommQueueConflict = 9u,
    kCommBoundsInvalid = 10u,
    kCommControlDisconnected = 11u,
    kInvalidStatsAlignment = 12u,
};

}  // namespace deep_gemm::megamoe_pooled
