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

// ABI v3 adds the extended Combine flags and W/S scheduling controls.
inline constexpr uint32_t kProtocolVersion = 3u;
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

inline constexpr uint32_t kGmm2BurstWatermark = kBlockM >= 256u ? 2u : 3u;
inline constexpr uint32_t kGmm2FifoReserve = 3u;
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
// Optional RunConfig::flags bit 13 (Step C1): when Stage 18 BF16 shared atomic-y
// is active (F==1, BF16, !RMSNorm, sentinel Reduce), Pool G SharedGMM2 writes
// directly to output_y via Fixpipe (copy_l0c_to_gm + asc_set_atomic_add_bfloat)
// once Combine finishes output_y zeroing, eliminating Combine's Z->output_y copy.
inline constexpr uint32_t kFlagGmmDirectSharedAtomicY = 1u << 13;
// Optional RunConfig::flags bit 14 (Step B1): wake borrowed Pool W Reduce helpers
// when Pool G enters pure local SharedGMM2 tail (routed_tail_ready == epoch,
// ~30 us before g_end) instead of waiting for g_end.
inline constexpr uint32_t kFlagEarlyPoolWReduce = 1u << 14;
// Optional RunConfig::flags bit 15 (Step B2 / Fixed P0): in sentinel mode, let
// S1..S15 enter dynamic Reduce immediately after submitting their last block
// and draining local MTE, polling URMA tail CQEs per token (~1 us) so data_done
// publishes with zero lag while hiding tail CQE wait behind Reduce work.
inline constexpr uint32_t kFlagCombineSendEarlyReduce = 1u << 15;
// (RunConfig::flags bits 16..25 are owned by weights/config.hpp kFlagWeightsRotate*.)
// Optional RunConfig::flags bit 26 (Opt 1): immediately flush PIPE_FIX & publish
// done_seq on the final Routed GMM2 -> SharedGMM2 handoff in SPSC-1W mode so
// Combine sees g_done[s] ~4-6 us earlier without waiting for SharedGMM2's early_flush_k.
inline constexpr uint32_t kFlagGmmTailFlushOnShared = 1u << 26;
// Optional RunConfig::flags bit 27: enable Combine full-epoch d_end 76 KiB UB
// WQE prebuild + single-signal gd_only OOO scan (bounded by kCombineMaxUBBytes = 220 KiB).
inline constexpr uint32_t kFlagCombinePrebuildWqe = 1u << 27;
// Optional RunConfig::flags bit 28: in Combine sentinel mode, emit Dispatch-style
// RO (0x01) + 0-SO / 0-CQE unsignaled data WQEs + merged tail 0x2D fencing NOP CQE.
inline constexpr uint32_t kFlagCombineRoUnsignaledWqe = 1u << 28;
// Optional RunConfig::flags bit 29: in Combine dynamic sentinel Reduce, enable
// safe fallback from zero-probe streaming to 1-warp 4B probe on consecutive misses
// + finer tail chunking (max 12, min 4, ultra-fine 2) to eliminate post-data_done
// 60 KB wasted HBM reads and 47-core hoarding.
inline constexpr uint32_t kFlagCombineReduceSafeStream = 1u << 29;
// Optional RunConfig::flags bit 30: in Combine Send, poll compact 128b g_done_bitmap
// in 1-2 scalar load64s with a tight inner wait loop inside push_burst() + scalar
// in-place WQE patch for single-block prebuilt tail batches (skipping 192T SIMT VF).
inline constexpr uint32_t kFlagCombineFastSendLoop = 1u << 30;
// Optional RunConfig::flags bit 31: 1-warp SIMT parallel block_free bulk write +
// lean S0 post-notified finish spin + targeted immediate Fixpipe flush on the final
// Routed GMM2 block of the last expert (covering both --shared 1 and --shared 0).
inline constexpr uint32_t kFlagCombineFastFinish = 1u << 31;
// Optional RunConfig::flags_ext bit 0 (Batch 2/3 O6b; RunConfig::flags bits 0..31
// are full): enable the 1-word 64-bit unidirectional c_ready_ring pushed by the
// SPSC 1W GMM AIV dispatcher inside unused g_private lines [200..215] (256 entries,
// B <= 128), replacing Combine Send's 128-slot vf_probe_ooo_ready + BlockDesc GM
// scans and feeding directly into kFlagCombinePrebuildWqe / SIMT batch send.
inline constexpr uint32_t kFlagExtCombineReadyRing = 1u << 0;

// RunConfig::w_pace_flags bit definitions (all 32 bits of RunConfig::flags are allocated):
//   bit  0 (1)    : fastE0 (skip W HBM pacing on W1[e=0])
//   bit  1 (2)    : w1_e0_first_victim (store W1[e=0] as NORMAL_FIRST_VICTIM to preserve SharedW1 L2)
//   bit  4 (16)   : flat_dom_w (1D contiguous Die-local K160 strip expansion in Pool W)
//   bit  5 (32)   : s_atomic_act (1-word atomic block_act_done + AIC skip K-loop ActReady)
//   bit  6 (64)   : fast_sched (SPSC-1W depth=4 + per-n_tile SafeWDrop + GMM2 priority + EarlyShutdown)
//   bit  8 (256)  : simt_poll (32-lane 1-warp SIMT parallel done_seq poll in SPSC-1W dispatcher)
//   bit 10 (1024) : tail_shared_g2 (StrictTailShG2 + SharedW last-reader L2 demote)
//   bit 11 (2048) : shared_steal (O(need) rotated idle-only peer steal)
//   bit 12 (4096) : simt_push (32-lane SIMT scatter push64)
//   bit 13 (8192) : FIFO for fully ready routed GMM2 blocks, retaining three until GMM1 issue ends
//   bit 14 (16384): single UB task mirror, publish 4 KiB via MTE3 (external one-word rings)
//   bit 15 (32768): unified_wsg_simt_sched (single borrowed AIV manages W+S+G via 1-word SPSC rings)
//   bit 18 (262144): copy the current completion page via MTE2 before SIMT retirement
inline constexpr uint32_t kWsgPaceFlagBulkDone = 1u << 18;
inline constexpr uint32_t kWsgPaceFlagGmm2Fifo = 1u << 13;
inline constexpr uint32_t kWsgPaceFlagTaskMirror = 1u << 14;
inline constexpr uint32_t kWsgPaceFlagUnifiedSched = 1u << 15;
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
