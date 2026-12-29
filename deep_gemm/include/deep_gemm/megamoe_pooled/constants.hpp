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
// Optional RunConfig::flags bit 12: in fused split32 mode, reuse Dispatch's
// 7 drained intra-node TileXR FullMesh QPs (domain + 1000, owned 1:1 by
// Combine Send workers 8..14) for intra-node Combine traffic instead of MTE
// or shared CLOS QPs (zero IPC peerMems dependency, dedicated intra-node link).
inline constexpr uint32_t kFlagCombineFullmesh7x1 = 1u << 12;

// Optional RunConfig::reserved (--gmm-opt) bit 22 (4194304):
// Zero-copy segmented X1 gather for routed GMM1. When a routed block's X1 rows
// coalesce into <= kMaxZeroCopyX1Segs (4) contiguous runs in d_recv_inbox / input_x,
// Pool D records the segment table in BlockSlot and copies only SF1 (~20 KiB/block),
// skipping the X1 pack copy; Pool G AIC issues segmented asc_copy_gm2l1_nd2nz
// directly from d_recv_inbox / input_x into L1A NZ. Blocks with > 4 segments fall
// back cleanly to Pool D's normal X1 pack copy.
inline constexpr uint32_t kFlagGmmZeroCopyX1 = 1u << 22;
inline constexpr uint32_t kMaxZeroCopyX1Segs = 4u;

// Optional RunConfig::reserved (--gmm-opt) bit 23 (8388608):
// Non-blocking L2 pre-warm by the dedicated external GMM dispatcher AIV.
// Uses the dispatcher AIV's idle PIPE_MTE2 + UB to issue fire-and-forget GM->UB reads
// (NORMAL_LAST_VICTIM) on up to 4 upcoming routed GMM1 blocks (reading zero-copy source
// segments in d_recv_inbox/input_x when bit 22 hit, or regions.x1[s] otherwise, plus SF1).
// Pulls cold HBM tokens into shared L2 ahead of AIC with zero PIPE_MTE3 writes, zero dirty
// lines, and zero synchronization waits.
inline constexpr uint32_t kFlagGmmZeroCopyPrewarm = 1u << 23;

// Optional RunConfig::reserved (--gmm-opt) bit 24 (16777216):
// Same-Die whole-block affinity: assign all N-tiles (9 GMM1 / 10 GMM2) of block slot `s`
// to one AIC Die (`s & 1`: even slots -> Die 0 [AIC 0..15], odd slots -> Die 1 [AIC 16..31]),
// keeping each 128-token block's X1/X2 inside a single Die's 64 MiB L2 (Pass 1 stealing remains
// as tail fallback).
inline constexpr uint32_t kFlagGmmBlockDieAffinity = 1u << 24;

// Optional RunConfig::reserved (--gmm-opt) bit 25 (33554432):
// Same-Die whole-expert affinity: assign all blocks and all N-tiles of even routed experts
// (0, 2, 4, ...) to Die 0 and odd routed experts (1, 3, 5, ...) to Die 1, with dual-Die
// interleaved job publishing (shared blocks alternate by `s & 1`). Eliminates both cross-Die
// X1/X2 duplication and cross-Die routed weight duplication across the two 64 MiB L2 halves.
inline constexpr uint32_t kFlagGmmExpertDieAffinity = 1u << 25;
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
