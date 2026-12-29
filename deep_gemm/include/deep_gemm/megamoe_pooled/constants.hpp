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

// RunConfig::reserved (--gmm-opt) feature toggle bits (bits 0..10 used by legacy GMM/W tuning):
//   - bit 11 (2048):  reserved for W resident6 mode compatibility
//   - bit 12 (4096):  Scheme A 2-block (2xM128 -> M256xN256) weight-sharing GMM with M128xN512 fallback
//   - bit 13 (8192):  E2-1 static half-domain W<->AIC locality (strict_home_domain=true, no steal)
//   - bit 14 (16384): E2-2 elastic dual-half L2 affinity (decoupled half admission, per-half WReady,
//                     feedback-driven dynamic split_n(e), Shared elastic fill, controlled tail steal)
//   - bit 15 (32768): E2-3 L2 sliding-window W pacing (K_win=2 experts) + SwiGLU N-half alignment
inline constexpr uint32_t kOptWResident6Bit = 1u << 11;
inline constexpr uint32_t kOptGmmM256N256Bit = 1u << 12;
inline constexpr uint32_t kOptL2HalfStrictBit = 1u << 13;
inline constexpr uint32_t kOptL2HalfElasticBit = 1u << 14;
inline constexpr uint32_t kOptL2WindowSwigluHalfBit = 1u << 15;

// ABI-locked offsets inside GmmPoolHeader / GmmPoolHeader2B (RegionTable::g_private)
// so Pool W can read real-time per-domain backlog without circular header dependencies.
inline constexpr uint64_t kGmmHeaderPendingDom0Off = 6ull * kSignalStrideBytes;
inline constexpr uint64_t kGmmHeaderPendingDom1Off = 7ull * kSignalStrideBytes;
inline constexpr uint64_t kGmmHeaderStatLocalRoutedOff = 8ull * kSignalStrideBytes;
inline constexpr uint64_t kGmmHeaderStatCrossRoutedOff = 9ull * kSignalStrideBytes;
inline constexpr uint64_t kGmmHeaderStatSharedStealsOff = 10ull * kSignalStrideBytes;
inline constexpr uint64_t kGmmHeaderMinFeedbackBytes = 11ull * kSignalStrideBytes;

// Per-half WReady sub-word indices inside each 128 B w1_ready[e] / w2_ready[e] SignalSlot:
//   word 0 (offset 0):  legacy full-expert ready (1u)
//   word 1 (offset 4):  Domain 0 half-ready (1u)
//   word 2 (offset 8):  Domain 1 half-ready (1u)
//   word 3 (offset 12): published split_n + 1u (0u means default (n_blocks + 1u) / 2u)
inline constexpr uint32_t kWReadyWordFull = 0u;
inline constexpr uint32_t kWReadyWordDom0 = 1u;
inline constexpr uint32_t kWReadyWordDom1 = 2u;
inline constexpr uint32_t kWReadyWordSplitPlus1 = 3u;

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

__aicore__ constexpr uint32_t compute_early_shared_blocks(
    uint32_t num_shared_experts, uint32_t num_tokens, uint32_t num_block_slots
) {
    if (num_shared_experts == 0u || num_tokens == 0u || num_block_slots == 0u) return 0u;
    const uint32_t total_shared = (num_tokens + kBlockM - 1u) / kBlockM;
    if (num_block_slots >= total_shared) return total_shared;
    const uint32_t half = num_block_slots / 2u;
    return half > 0u ? half : 1u;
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
