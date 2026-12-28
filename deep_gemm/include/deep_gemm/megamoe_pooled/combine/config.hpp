#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// C-private workspace/UB planning and launch checks. Public descriptors and
// offsets always come from common.hpp; no private cross-pool ABI is defined.
#include <deep_gemm/megamoe_pooled/common.hpp>

namespace deep_gemm::megamoe_pooled::combine {

#ifndef DEEP_GEMM_COMBINE_SEND_WORKERS
#define DEEP_GEMM_COMBINE_SEND_WORKERS 0
#endif
#ifndef DEEP_GEMM_COMBINE_SLICE_CHANNELS
#define DEEP_GEMM_COMBINE_SLICE_CHANNELS 0
#endif
#ifndef DEEP_GEMM_COMBINE_SENTINEL_REDUCE
#if defined(DEEP_GEMM_COMBINE_TRACE) && !defined(DEEP_GEMM_COMBINE_TRACE_LIGHT) && !defined(DEEP_GEMM_COMBINE_D7)
#define DEEP_GEMM_COMBINE_SENTINEL_REDUCE 0
#else
#define DEEP_GEMM_COMBINE_SENTINEL_REDUCE 1
#endif
#endif
// Stage 15J/15K/15O compile toggle for 5-pool sentinel Reduce start time:
//   1 (15J-B/15O, default): pre-clear inactive_bank at W_end and immediately begin
//                           streaming sentinel C_Reduce before G_end (overlapping with
//                           GMM2) on dedicated reducers, while S1..S(send-1) join after
//                           C_data_done on a static one-shot tail slice (31R tail, zero
//                           atomics, zero mid-stream finish_reduce flushes).
//   0 (15J-A):              pre-clear inactive_bank and load TokenPlans at W_end (~440 us),
//                           then wait quietly for G_end before starting C_Reduce (zero GMM
//                           overlap) and let S1..S(send-1) collaborate on tail tokens.
#ifndef DEEP_GEMM_COMBINE_SENTINEL_PRE_GEND
#define DEEP_GEMM_COMBINE_SENTINEL_PRE_GEND 1
#endif
#ifndef DEEP_GEMM_FUSED_COMBINE_BORROW_W
#define DEEP_GEMM_FUSED_COMBINE_BORROW_W 1
#endif
// Stage 17 (6+1 Split Routed+Shared Reduce): pre-reduce the 6 routed rows into
// a private FP32 accumulator on native R cores during W_end..G_end when
// num_shared_experts > 0, then add shared_out in Phase 2 (bit-exact).
#ifndef DEEP_GEMM_COMBINE_SPLIT_SHARED_REDUCE
#define DEEP_GEMM_COMBINE_SPLIT_SHARED_REDUCE 1
#endif
// Optional sentinel SIMT probe L2 cache hint toggle (0 = asc_ldcg NORMAL_FV,
// 1 = __ldg<L2_CACHE_HINT_NOTALLOC_KEEP, NON_CACHEABLE>,
// 2 = __ldg<L2_CACHE_HINT_NOTALLOC_CLEAN, NON_CACHEABLE>).
// Defaults to 1 when 6+1 split reduce is enabled so Phase-1 routed probing
// during W_end..G_end never pollutes GMM's L2 cache.
#ifndef DEEP_GEMM_COMBINE_SENTINEL_PROBE_L2_BYPASS
#if DEEP_GEMM_COMBINE_SPLIT_SHARED_REDUCE
#define DEEP_GEMM_COMBINE_SENTINEL_PROBE_L2_BYPASS 1
#else
#define DEEP_GEMM_COMBINE_SENTINEL_PROBE_L2_BYPASS 0
#endif
#endif
#ifndef DEEP_GEMM_COMBINE_SENTINEL_PRE_ARRIVAL_BACKOFF_CYCLES
#define DEEP_GEMM_COMBINE_SENTINEL_PRE_ARRIVAL_BACKOFF_CYCLES 10000u
#endif
inline constexpr uint8_t kSentinelModeFull = 0u;
inline constexpr uint8_t kSentinelModeRoutedToAcc = 1u;
inline constexpr uint8_t kSentinelModeAccPlusShared = 2u;
inline constexpr uint32_t kSentinelPendingWindow = 64u;
inline constexpr uint32_t kSentinelBatchLimit = 8u;
inline constexpr uint32_t kSentinelMetaChunk = 1024u;
// ~1.0 us quiet poll interval (asc_get_system_cycle is 1.0 GHz on Ascend 950DT;
// pre-arrival uses ~10 us with anchor-only SIMT probe to keep G_end untouched).
inline constexpr uint64_t kSentinelQuietBackoffCycles = 1000u;
inline constexpr uint64_t kSentinelPreArrivalBackoffCycles =
    DEEP_GEMM_COMBINE_SENTINEL_PRE_ARRIVAL_BACKOFF_CYCLES;
inline constexpr uint64_t kSentinelStartupBackoffCycles = 18000u;
inline constexpr uint32_t kWqeBatch = 64u;
inline constexpr uint32_t kQueueBytes = kWqeBatch * 64u;
inline constexpr uint32_t kCopyOffset = 2u * kQueueBytes;
inline constexpr uint32_t kScratchBytes = kCopyOffset + 4096u;
// Dedicated Send AIVs use only the first 32 B of the synchronous copy
// scratch for control. Single-AIV synchronous payloads need all 4096 B.
inline constexpr uint32_t kRowCacheOffset = kCopyOffset + 128u;
inline constexpr uint32_t kRowCacheBytes = kScratchBytes - kRowCacheOffset;
static_assert(kRowCacheOffset + kRowSlotBytes <= kScratchBytes);

// R3: dedicated Reduce workers can reuse the Send row area after the
// snapshot's RunConfig copy. The two input stages start at kScratchBytes.
struct TokenPlan { uint32_t ids[6], count; };
static_assert(sizeof(TokenPlan) == 28u);
inline constexpr uint32_t kPlanCacheOffset = kRowCacheOffset;
inline constexpr uint32_t kPlanCapacity = (kScratchBytes - kPlanCacheOffset) / sizeof(TokenPlan);
static_assert(kPlanCacheOffset % alignof(TokenPlan) == 0u && kPlanCapacity >= 32u);

// Stage 15Q/15U: UB-resident sentinel pending item reusing [kPlanCacheOffset, kScratchBytes)
// (3,968 B available):
// - [8320 .. 10368) = sentinel_cache[64] (64 x 32 B = 2,048 B)
// - [10368 .. 12288) = sentinel_meta scratch (1,920 B -> holds up to 64 tokens
//   of expect_mask + return_map without touching ub.input[0] at kScratchBytes,
//   eliminating io.finish_reduce() pipeline flushes on dynamic chunk refills!)
struct SentinelItem {
    uint32_t token;
    uint32_t ids[6];
    uint16_t count;
    uint8_t probed;
    uint8_t acc_ready;
};
static_assert(sizeof(SentinelItem) == 32u);
static_assert(kPlanCacheOffset % alignof(SentinelItem) == 0u);
inline constexpr uint32_t kSentinelMetaOffset =
    kPlanCacheOffset + kSentinelPendingWindow * sizeof(SentinelItem);
inline constexpr uint32_t kSentinelMetaBytes = kScratchBytes - kSentinelMetaOffset;
inline constexpr uint32_t kSentinelDynEarlyChunkTokens = 16u;
inline constexpr uint32_t kSentinelDynMaxTailChunk = 32u;
inline constexpr uint32_t kSentinelDynMinTailChunk = 8u;
inline constexpr uint32_t kSentinelDynFineTailTokens = 4u;
inline constexpr uint32_t kSentinelDynFineThreshold = 128u;
inline constexpr uint32_t kSentinelDynTailThreshold = 256u;
inline constexpr uint32_t kSentinelDynTailRefillWatermark = 8u;
static_assert(kSentinelMetaOffset % 32u == 0u);
static_assert(kSentinelMetaBytes >= 1920u);

struct CachedPeer {
    uint64_t header[6];  // header[0..4]: TileXR WRITE SQE; header[5]: validated remote ctrl_base
    uint64_t return_base;
    uint32_t backend, local_token;
};
static_assert(sizeof(CachedPeer) == 64u);
// Internal UB-only CachedPeer::backend tags for kFlagCombineFullmesh7x1:
// - kMeshBackendTag: this Send worker owns the dedicated FullMesh QP to this peer.
// - kMeshSkipTag: another Send worker (8..14) owns this intra-node peer's FullMesh QP
//   for data rows; entry->header[0..4] still holds a valid CLOS header for control notify.
inline constexpr uint32_t kMeshBackendTag = 0xffu;
inline constexpr uint32_t kMeshSkipTag = 0xfeu;
inline constexpr uint64_t kWaitCycles = 60000000000ull;

struct Groups {
    uint32_t send, reduce;
};
__aicore__ inline bool is_fused_dc32(uint32_t flags) {
    return (flags & kFlagFusedDispatchCombine32) != 0u;
}
__aicore__ inline bool is_fused_dc32(const RunConfig& run) {
    return is_fused_dc32(run.flags);
}
__aicore__ inline bool is_combine_fullmesh(uint32_t flags) {
    return (flags & (kFlagFusedDispatchCombine32 | kFlagCombineFullmesh7x1)) ==
           (kFlagFusedDispatchCombine32 | kFlagCombineFullmesh7x1);
}
__aicore__ inline bool is_combine_fullmesh(const RunConfig& run) {
    return is_combine_fullmesh(run.flags);
}
// Matches Split32 Dispatch's 7 FullMesh QP owner mapping (workers 8..14):
//   fm_lane = w - 8, fm_peer = (self & ~7) | (((self & 7) + 1 + fm_lane) & 7).
__aicore__ inline uint32_t fullmesh_owner_for_peer(uint32_t self_rank, uint32_t peer) {
    const uint32_t delta = ((peer & 7u) + 8u - (self_rank & 7u)) & 7u;
    return delta ? (8u + (delta - 1u)) : kNone;
}
__aicore__ inline uint32_t effective_pool_size(const RunConfig& run) {
    if (is_fused_dc32(run)) {
        return run.pool_map.pool_size[static_cast<uint32_t>(PoolId::kD)];
    }
    return run.pool_map.pool_size[static_cast<uint32_t>(PoolId::kC)];
}
__aicore__ inline Groups groups(uint32_t n, uint32_t flags = 0u) {
    if (!n || n > kMaxAIVCores) return {};
    if (n == 1u) return {1u, 1u};
    if (is_fused_dc32(flags) && n >= kFusedDispatchCombinePoolSize) {
        return kFusedCombineSendWorkers < n
            ? Groups{kFusedCombineSendWorkers, n - kFusedCombineSendWorkers}
            : Groups{};
    }
    const uint32_t s = DEEP_GEMM_COMBINE_SEND_WORKERS != 0 ?
        DEEP_GEMM_COMBINE_SEND_WORKERS : (n > 16u ? 8u : n / 2u);
    return s > 0u && s < n ? Groups{s, n - s} : Groups{};
}

// Dynamic cross-pool Combine Reduce helper sizing for 5-pool execution:
// - In fused 32-core Dispatch+Combine mode (kFlagFusedDispatchCombine32), the last
//   32 AIV cores transition from Dispatch into Combine (16 Send + 16 native Reduce).
//   When DEEP_GEMM_FUSED_COMBINE_BORROW_W == 1 (Stage 16A), idle Pool W AIVs join
//   AFTER G_end (zero GMM interference) as additional Reduce helpers [32, 32 + nw)
//   for 47R tail harvesting (15 S + 16 native R + 16 W).
// - In legacy 16D+16C mode, idle Pool W AIVs join after W_end (sentinel) or
//   S_end (non-sentinel) as dedicated Reduce helpers [nc, nc + nw).
__aicore__ inline uint32_t full5_combine_total_workers(uint32_t nc, uint32_t nw, uint32_t flags = 0u) {
    if (is_fused_dc32(flags)) {
        const uint32_t base = kFusedDispatchCombinePoolSize;
        if (DEEP_GEMM_FUSED_COMBINE_BORROW_W && nw >= 1u && base + nw <= kMaxAIVCores) {
            return base + nw;
        }
        return base;
    }
    if (nc >= 16u && nw >= 1u && nc + nw <= kMaxAIVCores &&
        groups(nc + nw, flags).send == groups(nc, flags).send) {
        return nc + nw;
    }
    return nc;
}
__aicore__ inline uint32_t full5_combine_total_workers(const RunConfig& run) {
    if (is_fused_dc32(run)) {
        const uint32_t base = effective_pool_size(run);
        const uint32_t nw = run.pool_map.pool_size[static_cast<uint32_t>(PoolId::kW)];
        if (DEEP_GEMM_FUSED_COMBINE_BORROW_W && nw >= 1u && base + nw <= kMaxAIVCores) {
            return base + nw;
        }
        return base;
    }
    return full5_combine_total_workers(
        run.pool_map.pool_size[static_cast<uint32_t>(PoolId::kC)],
        run.pool_map.pool_size[static_cast<uint32_t>(PoolId::kW)],
        run.flags);
}

struct ReduceRange {
    uint32_t begin, end, stride;
    __aicore__ uint32_t count() const {
        return begin < end ? 1u + (end - 1u - begin) / stride : 0u;
    }
};

// Collaborative Reduce (Stage 13C / 14): S0 (id == 0 when n > 1) stays
// dedicated to Send/Finish coordination so advance_finish() never waits on
// Reduce. Dedicated Reduce workers [g.send, n) own slots [0, g.reduce).
// When g.reduce <= g.send (including 16-AIV 8+8), keep the exact 9:8 weight
// (72 vs 64 on BS1024). When g.reduce > g.send (e.g. 24-AIV 8+16, 32-AIV 8+24),
// give each dedicated worker a fixed 4-token head-start matching S1..S7's ~3.1 us
// measured late entry after Stage 14B kNotifyBurst=16 + R0/S0 sync aggregation
// (was 9 tokens, which left 24 dedicated reducers +5.48 us behind S1..S7 on
// EP32 full_aiv32: 33.76 vs 28.28 us). Both groups finish within <0.5 us.
// Both groups take contiguous slices (stride == 1) for coalesced output_y writes
// and batch UB metadata prefetch.
inline constexpr uint32_t kDedicatedReduceHeadStartTokens = 4u;
__aicore__ inline uint32_t reduce_workers(uint32_t n) { return n <= 1u ? 1u : n - 1u; }
__aicore__ inline uint32_t reduce_slot(uint32_t id, uint32_t n, uint32_t flags = 0u) {
    if (n <= 1u) return 0u;
    if (id == 0u) return kNone;
    const auto g = groups(n, flags);
    return id >= g.send ? id - g.send : g.reduce + (id - 1u);
}
__aicore__ inline ReduceRange reduce_range(uint32_t id, uint32_t n, uint32_t num_tokens, uint32_t flags = 0u) {
    if (!num_tokens) return {0u, 0u, 1u};
    if (n <= 1u) return {0u, num_tokens, 1u};
    if (id == 0u) return {num_tokens, num_tokens, 1u};
    const auto g = groups(n, flags);
    if (!g.send || !g.reduce) return {num_tokens, num_tokens, 1u};
    const uint32_t collab = g.send - 1u;
    uint32_t split = num_tokens;
    if (collab && num_tokens > g.reduce) {
        if (g.reduce <= g.send) {
            const uint32_t weight_ded = 9u * g.reduce;
            const uint32_t weight_all = weight_ded + 8u * collab;
            split = static_cast<uint32_t>(
                (uint64_t{num_tokens} * weight_ded + (weight_all - 1u)) / weight_all);
        } else {
            const uint64_t extra = uint64_t{g.reduce} * kDedicatedReduceHeadStartTokens;
            if (num_tokens > extra) {
                const uint64_t rem = (uint64_t{num_tokens - extra} * collab) / (g.reduce + collab);
                split = num_tokens - static_cast<uint32_t>(rem);
            }
        }
    }
    if (id >= g.send) {
        const uint32_t slot = id - g.send;
        const uint32_t q = split / g.reduce, r = split % g.reduce;
        const uint32_t begin = slot * q + (slot < r ? slot : r);
        return {begin, begin + q + (slot < r ? 1u : 0u), 1u};
    }
    const uint32_t rem = num_tokens - split;
    const uint32_t c_id = id - 1u;
    const uint32_t q = rem / collab, r = rem % collab;
    const uint32_t begin = split + c_id * q + (c_id < r ? c_id : r);
    return {begin, begin + q + (c_id < r ? 1u : 0u), 1u};
}

// Stage 15R: Latin-square rotated token assignment for 5-pool R cores over
// [s_total, num_tokens) so g.reduce=16 never resonates with (rank % 16)
// balanced routing (eliminates slow-rank concentration on 1-2 R cores).
__aicore__ inline uint32_t sentinel_rotated_token(uint32_t s_total, uint32_t slot,
                                                  uint32_t g_reduce, uint32_t chunk) {
    uint32_t off = slot + (chunk % g_reduce);
    if (off >= g_reduce) off -= g_reduce;
    return s_total + chunk * g_reduce + off;
}
__aicore__ inline uint32_t sentinel_rotated_count(uint32_t s_total, uint32_t num_tokens,
                                                  uint32_t slot, uint32_t g_reduce) {
    if (s_total >= num_tokens || !g_reduce) return 0u;
    const uint32_t rem = num_tokens - s_total;
    const uint32_t full = rem / g_reduce;
    const uint32_t tail = rem % g_reduce;
    uint32_t off = slot + (full % g_reduce);
    if (off >= g_reduce) off -= g_reduce;
    return full + (off < tail ? 1u : 0u);
}

// Stage 15C/15H/15O/15P/15R/15T sentinel token assignment:
// - When dedicated reducers >= 16:
//   - Standalone (collab_5pool == false): give 100% of tokens to R0..R(g.reduce-1)
//     so late-entering S1..S(g.send-1) never straggle the critical path (bit-identical
//     to locked golden Stage 15E).
//   - 5-pool (collab_5pool == true, Stage 15T): uniform 1/(g.reduce + g.send - 1)
//     split across all Reduce workers (zero head_start magic constants, general
//     across any BS / F=0,1,2 / EP): S1..S(g.send-1) take earliest-arriving
//     contiguous prefix [0, s_total) and R0..R(g.reduce-1) take Latin-square
//     rotated suffix [s_total, num_tokens).
__aicore__ inline uint32_t sentinel_collab_prefix(uint32_t n, uint32_t num_tokens,
                                                  bool collab_5pool, uint32_t flags = 0u) {
    if (!collab_5pool || !num_tokens || n <= 1u) return 0u;
    const auto g = groups(n, flags);
    if (!g.send || g.reduce < 16u || g.send <= 1u) return 0u;
    const uint32_t collab = g.send - 1u;
    // Pure 32-bit math to avoid CCE __multi3 64-bit udiv lowering.
    return (num_tokens * collab) / (g.reduce + collab);
}
__aicore__ inline ReduceRange sentinel_reduce_range(uint32_t id, uint32_t n, uint32_t num_tokens,
                                                    bool collab_5pool = false,
                                                    uint32_t flags = 0u) {
    if (!num_tokens) return {0u, 0u, 1u};
    if (n <= 1u) return {0u, num_tokens, 1u};
    if (id == 0u) return {num_tokens, num_tokens, 1u};
    const auto g = groups(n, flags);
    if (!g.send || !g.reduce) return {num_tokens, num_tokens, 1u};
    if (g.reduce >= 16u) {
        const uint32_t s_total = sentinel_collab_prefix(n, num_tokens, collab_5pool, flags);
        const uint32_t collab = g.send - 1u;
        if (id >= g.send) {
            const uint32_t slot = id - g.send;
            const uint32_t begin = s_total + slot;
            return begin < num_tokens ? ReduceRange{begin, num_tokens, g.reduce}
                                      : ReduceRange{num_tokens, num_tokens, 1u};
        }
        if (s_total == 0u) return {num_tokens, num_tokens, 1u};
        const uint32_t c_id = id - 1u;
        const uint32_t q = s_total / collab, r = s_total % collab;
        const uint32_t begin = c_id * q + (c_id < r ? c_id : r);
        return {begin, begin + q + (c_id < r ? 1u : 0u), 1u};
    }
    const uint32_t slot = reduce_slot(id, n, flags);
    const uint32_t total = reduce_workers(n);
    return slot < num_tokens ? ReduceRange{slot, num_tokens, total}
                             : ReduceRange{num_tokens, num_tokens, 1u};
}

struct Segment { uint32_t begin, end; };
__aicore__ inline Segment partition(uint32_t valid, uint32_t b, uint32_t id, uint32_t n) {
    const uint32_t q = valid / n, rem = valid % n;
    // Rotate starting worker every block even when valid % n == 0 so
    // contiguous 16-row segments balance MTE and URMA rows across all Send
    // workers on EP32/EP64 while keeping prepare_rows() compact (320 B/block).
    const uint32_t first = b % n;
    const uint32_t i = (id + n - first) % n;
    const uint32_t begin = i * q + (i < rem ? i : rem);
    return {begin, begin + q + (i < rem ? 1u : 0u)};
}
// Stage 16E: Under kFlagCombineFullmesh7x1, FullMesh owners (w in 8..14) send
// 1/num_ranks of every routed block on their dedicated FullMesh QP. Weight
// non-FM workers by num_ranks and FM workers by (num_ranks - n) (exact 4:3 on
// EP64 16S, total weight n*(num_ranks - 7) = 16*57) so every Send worker
// transmits the exact same expected row count (valid / n) while keeping shared
// blocks (kind != 0, all self-MTE) evenly partitioned.
__aicore__ inline Segment partition_fullmesh(uint32_t valid, uint32_t b,
                                             uint32_t id, uint32_t n, uint32_t num_ranks) {
    if (!valid || !n) return {0u, 0u};
    if (num_ranks <= n || n < 15u) return partition(valid, b, id, n);
    const uint32_t non_fm = n - 7u;
    const uint32_t total_w = n * (num_ranks - 7u);
    // O(1) two-group split: 9 non-FM workers share [0, split) evenly with total
    // weight (n-7)*R; 7 FM workers share [split, valid) evenly with total weight
    // 7*(R-n). Alternate front/back on odd/even b to eliminate row-order bias.
    const uint32_t split = (valid * non_fm * num_ranks + ((b * 37u) % total_w)) / total_w;
    const bool flip = (b & 1u) != 0u;
    if (id >= 8u && id <= 14u) {
        const auto seg = partition(valid - split, b, id - 8u, 7u);
        const uint32_t off = flip ? 0u : split;
        return {off + seg.begin, off + seg.end};
    }
    const uint32_t slot = id < 8u ? id : (id - 7u);
    const auto seg = partition(split, b, slot, non_fm);
    const uint32_t off = flip ? (valid - split) : 0u;
    return {off + seg.begin, off + seg.end};
}
__aicore__ inline Segment partition_block(uint32_t valid, uint32_t b, uint32_t kind,
                                          uint32_t id, uint32_t n,
                                          uint32_t num_ranks, uint32_t flags) {
    if (kind == 0u && is_combine_fullmesh(flags)) {
        return partition_fullmesh(valid, b, id, n, num_ranks);
    }
    return partition(valid, b, id, n);
}

// Reserved for compatibility with workspace images prepared before S1.
// Send progress now lives entirely in the worker's Engine.
struct SlotTask {
    uint32_t generation, next, end, reserved;
    uint64_t completion;
};

struct PeerChannelIndex {
    uint32_t data, abort;
};
static_assert(sizeof(PeerChannelIndex) == 8u);

struct PrivateLayout {
    uint64_t data_done, notify_done, reduce_done, errors, all_rank_ready, pool_stop, any_error,
             reduce_done_count, tasks;
    uint64_t peer_channels, peer_channel_stride;
    uint64_t routed_acc_epoch, routed_acc, routed_acc_bytes, zero_bytes, bytes;
    __aicore__ uint64_t send_done(uint32_t s, uint32_t i, Groups g) const {
        return uint64_t{s} * g.send + i;
    }
};
__aicore__ inline uint64_t routed_acc_row_stride_bytes(uint32_t hidden) {
    const uint64_t raw = uint64_t{hidden} * sizeof(float);
    return (raw + kCombineReturnRowAlignBytes - 1u) & ~(uint64_t{kCombineReturnRowAlignBytes} - 1u);
}
__aicore__ inline uint64_t routed_acc_row_stride_elems(uint32_t hidden) {
    return routed_acc_row_stride_bytes(hidden) / sizeof(float);
}
__aicore__ inline PrivateLayout private_layout(
    uint32_t slots, uint32_t workers, uint32_t ranks, uint32_t flags = 0u
) {
    const auto g = groups(workers, flags);
    PrivateLayout p{};
    p.data_done = uint64_t{slots} * g.send;
    p.notify_done = p.data_done + g.send;
    p.reduce_done = p.notify_done + g.send;
    p.errors = p.reduce_done + reduce_workers(workers);
    p.all_rank_ready = p.errors + workers;
    p.pool_stop = p.all_rank_ready + 1u;
    p.any_error = p.pool_stop + 1u;
    p.reduce_done_count = p.any_error + 1u;
    p.tasks = (p.reduce_done_count + 1u) * kSignalStrideBytes;
    uint64_t bytes = 0;
    if (!checked_mul_u64(uint64_t{slots} * g.send, sizeof(SlotTask), bytes) ||
        !checked_add_u64(p.tasks, bytes, bytes) ||
        !checked_align_up_u64(bytes, kRegionAlignBytes, p.peer_channels) ||
        !checked_align_up_u64(uint64_t{ranks} * sizeof(PeerChannelIndex),
            kRegionAlignBytes, p.peer_channel_stride) ||
        !checked_mul_u64(g.send, p.peer_channel_stride, bytes) ||
        !checked_add_u64(p.peer_channels, bytes, p.bytes)) p.bytes = 0;
    p.zero_bytes = p.bytes;
    return p;
}
__aicore__ inline PrivateLayout private_layout(
    const ShapeConfig& s, uint32_t workers, uint32_t flags = 0u
) {
    PrivateLayout p = private_layout(s.num_block_slots, workers, s.num_ranks, flags);
    if (!p.bytes) return p;
    if (DEEP_GEMM_COMBINE_SPLIT_SHARED_REDUCE &&
        s.num_shared_experts != 0u && s.num_ranks > 1u && workers > 1u &&
        s.num_max_tokens_per_rank > 0u && s.hidden > 0u) {
        uint64_t epoch_end = 0u, total = 0u;
        const uint64_t epoch_bytes = uint64_t{s.num_max_tokens_per_rank} * sizeof(uint32_t);
        const uint64_t row_stride = routed_acc_row_stride_bytes(s.hidden);
        // Bound s.hidden <= 2^26 so uint32 * row_stride <= 2^60 cannot overflow uint64
        // and LLVM CCE never lowers checked_mul_u64 to __multi3 on dav-3510.
        const bool stride_ok = (s.hidden <= (1u << 26));
        const uint64_t acc_bytes = stride_ok
            ? (uint64_t{s.num_max_tokens_per_rank} * row_stride)
            : 0u;
        if (!stride_ok ||
            !checked_align_up_u64(p.bytes, kCombineReturnRowAlignBytes, p.routed_acc_epoch) ||
            !checked_add_u64(p.routed_acc_epoch, epoch_bytes, epoch_end) ||
            !checked_align_up_u64(epoch_end, kCombineReturnRowAlignBytes, p.routed_acc) ||
            !checked_add_u64(p.routed_acc, acc_bytes, total)) {
            p.bytes = 0u;
            p.zero_bytes = 0u;
            p.routed_acc_epoch = 0u;
            p.routed_acc = 0u;
            p.routed_acc_bytes = 0u;
            return p;
        }
        p.routed_acc_bytes = acc_bytes;
        p.zero_bytes = p.routed_acc;
        p.bytes = total;
    }
    return p;
}

struct UBPlan {
    uint32_t q, input[2], output[2], weight, square, used;
    uint32_t acc_out[2];
    bool ok;
};

// Send MTE uses hardware PipeEvent IDs [0, kMaxSendMteStages); IDs 5, 6, 7
// are reserved for synchronous mte_copy, Queue::flush, and metadata MTE2 loads.
inline constexpr uint32_t kMaxSendMteStages = 5u;
inline constexpr uint32_t kRowBatchBlocks = 12u;
inline constexpr uint32_t kOooWindow = 128u;
inline constexpr uint32_t kRampUpBlocks = 2u;
inline constexpr uint32_t kSimtThreads = 192u;
inline constexpr uint32_t kSimtWarps = kSimtThreads / 32u;
inline constexpr uint32_t kSimtMaxRows = kSimtThreads;
inline constexpr uint32_t kMaxDoorbellWqes = kSimtMaxRows;
inline constexpr uint32_t kMaxDeferredMteJobs = 384u;
inline constexpr uint32_t kDeferredMteBytes = kMaxDeferredMteJobs * 16u;
inline constexpr uint32_t kSentinelStatusOffset = kCopyOffset + 32u;
inline constexpr uint32_t kSimtStopResultOffset = kCopyOffset + 64u;
inline constexpr uint32_t kSimtReadyResultOffset = kCopyOffset + 96u;
static_assert(kSentinelStatusOffset + 32u <= kSimtStopResultOffset);
static_assert(kSimtStopResultOffset + 32u <= kSimtReadyResultOffset);
static_assert(kSimtReadyResultOffset + 32u <= kRowCacheOffset);

struct PreparedBlock {
    uint32_t block, slot, begin, end, kind, ub_offset, full_valid;
};

struct SimtMteJob {
    uint64_t src, dst;
};
static_assert(sizeof(SimtMteJob) == 16u);

struct alignas(64) SimtBatchHeader {
    uint64_t z_base, z_bytes;
    uint64_t self_return_base, return_bytes, return_bank_offset;
    uint64_t shared_out_base, shared_out_bytes;
    uint64_t max_return_id;
    uint32_t row_bytes, return_row_stride, num_ranks, self_rank, max_tokens, num_tokens, num_topk;
    uint32_t block_count, total_rows, start_head, uniform16;
    uint32_t slot[kRowBatchBlocks];
    uint32_t begin[kRowBatchBlocks];
    uint32_t kind[kRowBatchBlocks];
    uint32_t ub_offset[kRowBatchBlocks];
    uint32_t row_prefix[kRowBatchBlocks + 1u];
    uint32_t bad_flag, urma_count, mte_count, reserved;
    uint32_t block_urma_end[kRowBatchBlocks];
    uint32_t mesh_peer, mesh_start_head, mesh_count, mesh_overflow;
    uint32_t full_valid[kRowBatchBlocks];
    uint32_t mesh_ub_offset[kRowBatchBlocks];
    uint32_t block_mesh_end[kRowBatchBlocks];
};
static_assert(sizeof(SimtBatchHeader) <= 640u);

inline constexpr uint32_t kSimtHeaderOffset = 0u;
inline constexpr uint32_t kSimtScratchOffset = 640u;
inline constexpr uint32_t kSimtMteJobsOffset = 1664u;
inline constexpr uint32_t kSimtWqeOutOffset = 4736u;
inline constexpr uint32_t kSimtWorkspaceBytes = kSimtWqeOutOffset + kSimtMaxRows * 64u;
inline constexpr uint32_t kMeshRowCacheBytes = kRowBatchBlocks * static_cast<uint32_t>(kRowSlotBytes);
inline constexpr uint32_t kMeshWqeOutBytes = kSimtMaxRows * 64u;
static_assert(kSimtScratchOffset + (kSimtMaxRows + 48u) * sizeof(uint32_t) <= kSimtMteJobsOffset);
static_assert(kSimtMteJobsOffset + kSimtMaxRows * sizeof(SimtMteJob) == kSimtWqeOutOffset);
static_assert(kSimtWorkspaceBytes == 17024u && kSimtWorkspaceBytes % 64u == 0u);
static_assert(kMeshRowCacheBytes % 64u == 0u && kMeshWqeOutBytes % 64u == 0u);

struct SendUBPlan {
    uint32_t row_bytes, stride, buffer[kMaxSendMteStages], stages, peers, simt, deferred_mte;
    uint32_t mesh_rows, mesh_wqe_out, used;
    bool ok;
};
__aicore__ inline SendUBPlan send_ub_plan(uint32_t hidden, uint32_t ranks = 1u) {
    SendUBPlan p{};
    uint64_t row = 0, stride = 0, payload = 0, used = 0;
    if (!hidden || !checked_mul_u64(hidden, sizeof(uint16_t), row) ||
        !checked_align_up_u64(row, kRegionAlignBytes, stride) ||
        !checked_mul_u64(stride, 2u, payload) ||
        !checked_add_u64(kScratchBytes, payload, used) || used > UBSizeBytes) return p;
    p.row_bytes = static_cast<uint32_t>(row);
    p.stride = static_cast<uint32_t>(stride);
    p.buffer[0] = kScratchBytes;
    p.buffer[1] = kScratchBytes + p.stride;
    p.stages = 2u;
    const uint64_t peer_bytes = (ranks > 1u && ranks <= kMaxRanks) ? uint64_t{ranks} * sizeof(CachedPeer) : 0u;
    const uint64_t reserve = peer_bytes && peer_bytes <= UBSizeBytes - used ? peer_bytes : 0u;
    while (p.stages < kMaxSendMteStages && stride <= UBSizeBytes - used - reserve) {
        p.buffer[p.stages] = static_cast<uint32_t>(used);
        ++p.stages;
        used += stride;
    }
    p.used = static_cast<uint32_t>(used);
    if (peer_bytes && peer_bytes <= UBSizeBytes - used) {
        p.peers = p.used;
        p.used += static_cast<uint32_t>(peer_bytes);
        if (kSimtWorkspaceBytes <= UBSizeBytes - p.used) {
            p.simt = p.used;
            p.used += kSimtWorkspaceBytes;
            if (kDeferredMteBytes <= UBSizeBytes - p.used) {
                p.deferred_mte = p.used;
                p.used += kDeferredMteBytes;
                if (kMeshRowCacheBytes + kMeshWqeOutBytes <= UBSizeBytes - p.used) {
                    p.mesh_rows = p.used;
                    p.used += kMeshRowCacheBytes;
                    p.mesh_wqe_out = p.used;
                    p.used += kMeshWqeOutBytes;
                }
            }
        }
    }
    p.ok = true;
    return p;
}

// I5 standalone allocation: contiguous worker rows, then one binding word
// per sender. Zero means unpublished, kNone means all peers use MTE, and
// other values encode the first URMA peer + 1 (peer zero is valid).
struct PeerTable {
    uint32_t senders, ranks;
    __aicore__ uint32_t row_bytes() const { return ranks * sizeof(CachedPeer); }
    __aicore__ uint32_t offset(uint32_t worker) const { return worker * ranks; }
    __aicore__ uint32_t binding_offset() const { return senders * row_bytes(); }
    __aicore__ uint32_t bytes() const { return binding_offset() + senders * sizeof(uint32_t); }
    __aicore__ bool valid(uint32_t word, uint32_t self) const {
        return word == kNone || (word && word <= ranks && word - 1u != self);
    }
    __aicore__ __gm__ uint32_t* bindings(__gm__ CachedPeer* table) const {
        return reinterpret_cast<__gm__ uint32_t*>(table + offset(senders));
    }
};
__aicore__ inline PeerTable peer_table(const RunConfig& run) {
    const uint32_t n = effective_pool_size(run);
    if (n <= 1u || !send_ub_plan(run.shape.hidden, run.shape.num_ranks).peers) return {};
    return {groups(n, run.flags).send, run.shape.num_ranks};
}

__aicore__ inline UBPlan ub_plan(const ShapeConfig& s, bool fp32, bool rms,
                                 uint32_t forced_q = DEEP_GEMM_COMBINE_SLICE_CHANNELS) {
    UBPlan p{};
    const uint64_t h = s.hidden, d = fp32 ? 4u : 2u;
    const uint64_t k = s.num_topk + (s.num_shared_experts != 0u);
    const uint64_t fixed = 2u * h * d + (rms ? h * d + 256u : 0u);
    const uint64_t available = UBSizeBytes - kScratchBytes;
    if (!k || fixed >= available) return p;
    // A BF16 vector is 128 channels on the repository's dav-3510 C API path.
    const uint64_t maximum = ((available - fixed) / (4u * k) / 128u) * 128u;
    uint64_t q = maximum < h ? maximum : h;
    if (forced_q) {
        if (forced_q % 128u || forced_q > q) return p;
        q = forced_q;
    }
    if (!q) return p;
    p.q = static_cast<uint32_t>(q);
    p.input[0] = kScratchBytes;
    p.input[1] = p.input[0] + static_cast<uint32_t>(2u * k * q);
    p.output[0] = p.input[1] + static_cast<uint32_t>(2u * k * q);
    p.output[1] = p.output[0] + static_cast<uint32_t>(h * d);
    p.weight = p.output[1] + static_cast<uint32_t>(h * d);
    p.square = p.weight + static_cast<uint32_t>(rms ? h * d : 0u);
    p.used = p.square + (rms ? 256u : 0u);
    p.ok = p.used <= UBSizeBytes;
    if (p.ok && !fp32 && !rms && s.num_shared_experts != 0u && q == h && k >= 3u) {
        const uint64_t acc_row = h * sizeof(float);
        const uint64_t acc0 = (uint64_t{p.used} + 255u) & ~255ull;
        if (acc0 + 2u * acc_row <= UBSizeBytes) {
            p.acc_out[0] = static_cast<uint32_t>(acc0);
            p.acc_out[1] = static_cast<uint32_t>(acc0 + acc_row);
        }
    }
    return p;
}

__aicore__ inline bool sentinel_reduce_eligible(const RunConfig& run, uint32_t workers) {
    return DEEP_GEMM_COMBINE_SENTINEL_REDUCE &&
        workers > 1u && run.shape.num_ranks > 1u &&
        run.shape.num_topk <= 6u &&
        !run.output_is_fp32 && !run.enable_rms_norm &&
        ub_plan(run.shape, false, false).q == run.shape.hidden;
}

__aicore__ inline PoolPrivateSizes private_sizes(
    const ShapeConfig& s, uint32_t workers, uint32_t flags = 0u
) {
    PoolPrivateSizes p{};
    p.c_private_progress_bytes = private_layout(s, workers, flags).bytes;
    p.c_return_ctrl_bytes = uint64_t{s.num_ranks} * kSignalStrideBytes;
    // Immutable registered epoch words for Ready and PeerAbort, not Z staging.
    p.c_send_staging_bytes = uint64_t{groups(workers, flags).send} * kSignalStrideBytes;
    return p;
}

__aicore__ inline bool contains(uint64_t capacity, uint64_t off, uint64_t bytes) {
    return off <= capacity && bytes <= capacity - off;
}
// TileXR getters add a peer-dependent offset to each table base. A null base
// can therefore produce a non-null result. Check bases before computing entries.
template <class Info>
__aicore__ inline bool valid_udma_info(__gm__ const Info* info, uint32_t qp, uint32_t max_qps) {
    return info && qp < info->qpNum && info->qpNum <= max_qps &&
        info->sqPtr && info->scqPtr && info->memPtr;
}
template <class SQ, class CQ>
__aicore__ inline bool valid_queue_pair(__gm__ const SQ* sq, __gm__ const CQ* cq, uint32_t depth) {
    return sq && cq && sq->depth == depth;
}
template <class Remote>
__aicore__ inline bool valid_remote_memory(__gm__ const Remote* remote) {
    return remote && remote->eidAddr;
}
// Logical SQ counters wrap at uint32, while physical indices wrap at depth.
__aicore__ inline bool completion_span(uint32_t tail, uint32_t committed,
                                      uint32_t entry, uint32_t depth, uint32_t& delta) {
    if (!depth || !static_cast<uint32_t>(committed - tail) || committed - tail > depth) return false;
    delta = (entry % depth + depth - tail % depth) % depth + 1u;
    return delta <= committed - tail;
}
__aicore__ inline bool registered_source(__gm__ const CommChannelDesc& c, uint64_t address, uint64_t bytes) {
    uint64_t end = 0, base = 0;
    return contains(c.local_reg_bytes, c.local_src_offset, c.local_src_bytes) &&
        checked_add_u64(c.local_reg_base, c.local_reg_bytes, end) &&
        checked_add_u64(c.local_reg_base, c.local_src_offset, base) &&
        address >= base && contains(c.local_src_bytes, address - base, bytes);
}
__aicore__ inline bool remote_address(__gm__ const CommChannelDesc& c, bool control,
                                     uint64_t off, uint64_t bytes, uint64_t& address) {
    const uint64_t active = control ? c.remote_ctrl_offset : c.remote_active_offset;
    const uint64_t size = control ? c.remote_ctrl_bytes : c.remote_active_bytes;
    uint64_t end = 0;
    return contains(c.remote_reg_bytes, active, size) && contains(size, off, bytes) &&
        checked_add_u64(c.remote_reg_base, c.remote_reg_bytes, end) &&
        checked_add_u64(c.remote_reg_base, active, address) &&
        checked_add_u64(address, off, address);
}

#ifndef __CCE__
struct RemoteRegion {
    uint64_t begin, end;
};

// Normalize the advertised registration mapping before comparing regions:
// different registration bases/offsets may describe the same target bytes.
inline RemoteRegion remote_region(const CommChannelDesc& channel, bool control, uint64_t minimum_bytes) {
    const uint64_t bytes = control ? channel.remote_ctrl_bytes : channel.remote_active_bytes;
    uint64_t begin = 0;
    if (bytes < minimum_bytes || !remote_address(channel, control, 0, bytes, begin))
        throw std::invalid_argument("Combine remote region capacity or registration");
    if (control && begin % kSignalStrideBytes != 0u)
        throw std::invalid_argument("Combine remote control region not 128 B aligned");
    // remote_address checked the entire interval and the registration's end.
    return {begin, begin + bytes};
}

inline bool overlaps(RemoteRegion a, RemoteRegion b) {
    return a.begin < b.end && b.begin < a.end;
}

inline bool same_queue(const CommChannelDesc& a, const CommChannelDesc& b) {
    return a.device_id == b.device_id && a.domain_id == b.domain_id &&
        a.physical_sq_id == b.physical_sq_id && a.physical_cq_id == b.physical_cq_id &&
        a.queue_depth == b.queue_depth;
}

// Initialize a CPU-accessible workspace image after retirement, before the
// entry copies it to GM and announces writable. Never dereference a device
// allocation from Host. Device-only launchers perform the equivalent ACL reset.
inline void initialize_host_workspace(const RunConfig& run, void* host_workspace) {
    const uint32_t n = effective_pool_size(run);
    const auto g = groups(n, run.flags);
    const auto p = private_sizes(run.shape, n, run.flags);
    if (!host_workspace || !n || !g.send || !g.reduce || !p.c_private_progress_bytes ||
        run.regions.c_private_progress.bytes < p.c_private_progress_bytes ||
        run.regions.c_return_ctrl.bytes < p.c_return_ctrl_bytes ||
        run.regions.c_send_staging.bytes < p.c_send_staging_bytes)
        throw std::invalid_argument("Combine private workspace capacity");
    const auto host_base = reinterpret_cast<uintptr_t>(host_workspace);
    const auto layout = private_layout(run.shape, n, run.flags);
    std::memset(region_ptr<uint8_t>(host_base, run.regions.c_private_progress), 0,
                static_cast<size_t>(layout.zero_bytes));
    std::memset(region_ptr<uint8_t>(host_base, run.regions.c_return_ctrl), 0,
                static_cast<size_t>(p.c_return_ctrl_bytes));
    std::memset(region_ptr<uint8_t>(host_base, run.regions.c_send_staging), 0,
                static_cast<size_t>(p.c_send_staging_bytes));
    for (uint32_t i = 0; i < g.send; ++i)
        *signal_ptr(host_base, run.regions.c_send_staging, i) = run.epoch;
}

inline void validate(const RunConfig& run) {
    validate_run_config(run);
    const auto& s = run.shape;
    const uint32_t n = effective_pool_size(run);
    const auto g = groups(n, run.flags);
    if (!n || n > kMaxAIVCores || !g.send || !g.reduce ||
        g.send > n || (n > 1u && g.send >= n))
        throw std::invalid_argument("Combine Send/Reduce groups");
    const auto sizes = private_sizes(s, n, run.flags);
    if (!sizes.c_private_progress_bytes ||
        run.regions.c_private_progress.bytes < sizes.c_private_progress_bytes ||
        run.regions.c_return_ctrl.bytes < sizes.c_return_ctrl_bytes ||
        run.regions.c_send_staging.bytes < sizes.c_send_staging_bytes ||
        !ub_plan(s, run.output_is_fp32 != 0, run.enable_rms_norm != 0).ok ||
        (n > 1u && !send_ub_plan(s.hidden).ok))
        throw std::invalid_argument("Combine GM/UB capacity");
    const auto required = compute_workspace_layout(s, sizes);
    const RegionEntry actual[] = {run.regions.z, run.regions.row_desc, run.regions.block_desc,
        run.regions.expect_mask, run.regions.return_map, run.regions.return_buf, run.regions.shared_out,
        run.regions.plan_ready, run.regions.g_done, run.regions.block_free, run.regions.route_ready,
        run.regions.d_end, run.regions.c_end, run.regions.nblocks, run.regions.error_slots,
        run.regions.abort_slots, run.regions.local_stop, run.regions.peer_abort};
    const RegionEntry expected[] = {required.regions.z, required.regions.row_desc, required.regions.block_desc,
        required.regions.expect_mask, required.regions.return_map, required.regions.return_buf, required.regions.shared_out,
        required.regions.plan_ready, required.regions.g_done, required.regions.block_free, required.regions.route_ready,
        required.regions.d_end, required.regions.c_end, required.regions.nblocks, required.regions.error_slots,
        required.regions.abort_slots, required.regions.local_stop, required.regions.peer_abort};
    for (uint32_t i = 0; i < sizeof(actual) / sizeof(actual[0]); ++i)
        if (!required.ok || actual[i].bytes < expected[i].bytes)
            throw std::invalid_argument("Combine public region capacity");
    uint64_t output_end = 0;
    if ((s.num_tokens && (!run.output_y || run.output_y % (run.output_is_fp32 ? 4u : 2u))) ||
        !checked_add_u64(run.output_y, uint64_t{s.num_tokens} * s.hidden * (run.output_is_fp32 ? 4u : 2u), output_end) ||
        run.output_is_fp32 > 1u || run.enable_rms_norm > 1u ||
        (run.enable_rms_norm && (!run.rms_weight || !(run.rms_eps > 0.f))))
        throw std::invalid_argument("Combine output/RMS parameters");
    const auto* channels = reinterpret_cast<const CommChannelDesc*>(run.comm_channels_ptr);
    const bool fullmesh = is_combine_fullmesh(run);
    if (fullmesh && (s.num_ranks <= 8u || g.send < 15u || !send_ub_plan(s.hidden, s.num_ranks).mesh_wqe_out))
        throw std::invalid_argument("Combine FullMesh 7x1 requires >=15 senders, >8 ranks, and UB capacity");
    RemoteRegion peer_return[kMaxRanks]{}, peer_ready[kMaxRanks]{};
    const uint64_t control_bytes = uint64_t{s.num_ranks} * kSignalStrideBytes;
    for (uint32_t worker = 0; worker < g.send; ++worker) {
        const CommChannelDesc* queue = nullptr;
        const CommChannelDesc* mesh_queue = nullptr;
        for (uint32_t peer = 0; peer < s.num_ranks; ++peer) {
            if (peer == s.rank) continue;
            const CommChannelDesc* channel = nullptr;
            for (uint32_t i = 0; i < run.num_comm_channels; ++i) {
                const auto& c = channels[i];
                if (c.owner_pool == static_cast<uint32_t>(PoolId::kC) &&
                    c.direction == static_cast<uint32_t>(CommDirection::kCombineReturn) &&
                    c.owner_worker_id == worker && c.peer_rank == peer) {
                    if (channel) throw std::invalid_argument("Combine duplicate peer channel");
                    channel = &c;
                }
            }
            if (!channel)
                throw std::invalid_argument("Combine missing peer Return/Ready channel");
            const auto& c = *channel;
            const auto returns = remote_region(c, false, run.regions.return_buf.bytes);
            const auto ready = remote_region(c, true, control_bytes);
            if (overlaps(returns, ready))
                throw std::invalid_argument("Combine peer Return and RankReady overlap");
            if (worker == 0u) {
                peer_return[peer] = returns;
                peer_ready[peer] = ready;
            } else {
                if (returns.begin != peer_return[peer].begin || returns.end != peer_return[peer].end)
                    throw std::invalid_argument("Combine Send workers disagree on peer Return region");
                if (ready.begin != peer_ready[peer].begin || ready.end != peer_ready[peer].end)
                    throw std::invalid_argument("Combine Send workers disagree on peer RankReady region");
            }
            if (c.backend > static_cast<uint32_t>(CommBackend::kTileXrUrma))
                throw std::invalid_argument("Combine unsupported backend");
            if (comm_backend_uses_qp(c.backend)) {
                if (!c.channel_handle || !c.queue_depth ||
                    !registered_source(c, run.workspace_base + run.regions.z.offset, run.regions.z.bytes) ||
                    !registered_source(c, run.workspace_base + run.regions.c_send_staging.offset +
                        uint64_t{worker} * kSignalStrideBytes, 4))
                    throw std::invalid_argument("Combine Z/epoch source registration");
                const bool is_fm_peer = fullmesh &&
                    ((peer >> 3u) == (s.rank >> 3u)) &&
                    (worker == fullmesh_owner_for_peer(s.rank, peer));
                if (is_fm_peer) {
                    if (mesh_queue || (queue && c.domain_id == queue->domain_id))
                        throw std::invalid_argument("Combine FullMesh QP must use distinct domain");
                    mesh_queue = channel;
                } else {
                    if (queue && !same_queue(*queue, c))
                        throw std::invalid_argument("Combine Send data QP or SQ depth mismatch");
                    if (mesh_queue && c.domain_id == mesh_queue->domain_id)
                        throw std::invalid_argument("Combine FullMesh QP domain conflicts with CLOS");
                    queue = channel;
                }
            }
        }
    }
    const CommChannelDesc* abort_queue = nullptr;
    for (uint32_t peer = 0; peer < s.num_ranks; ++peer) {
        if (peer == s.rank) continue;
        const CommChannelDesc* abort = nullptr;
        for (uint32_t i = 0; i < run.num_comm_channels; ++i) {
            const auto& c = channels[i];
            if (c.owner_pool == static_cast<uint32_t>(PoolId::kC) &&
                c.direction == static_cast<uint32_t>(CommDirection::kAbortControl) && c.peer_rank == peer) {
                if (abort) throw std::invalid_argument("Combine duplicate abort channel");
                abort = &c;
            }
        }
        if (!abort || abort->owner_worker_id != 0u ||
            (comm_backend_uses_qp(abort->backend) && (!abort->channel_handle || !abort->queue_depth ||
                !registered_source(*abort, run.workspace_base + run.regions.c_send_staging.offset, 4))))
            throw std::invalid_argument("Combine S0 abort channel/source");
        const auto peer_abort = remote_region(*abort, true, control_bytes);
        if (overlaps(peer_abort, peer_return[peer]) || overlaps(peer_abort, peer_ready[peer]))
            throw std::invalid_argument("Combine peer PeerAbort overlaps Return or RankReady");
        if (abort->backend > static_cast<uint32_t>(CommBackend::kTileXrUrma))
            throw std::invalid_argument("Combine unsupported abort backend");
        if (comm_backend_uses_qp(abort->backend)) {
            if (abort_queue && !same_queue(*abort_queue, *abort))
                throw std::invalid_argument("Combine abort QP or SQ depth mismatch");
            abort_queue = abort;
        }
        for (uint32_t i = 0; i < run.num_comm_channels; ++i) {
            const auto& c = channels[i];
            if (comm_backend_uses_qp(c.backend) && comm_backend_uses_qp(abort->backend) &&
                c.device_id == abort->device_id && c.domain_id == abort->domain_id &&
                c.direction == static_cast<uint32_t>(CommDirection::kCombineReturn) &&
                (c.physical_sq_id == abort->physical_sq_id || c.physical_cq_id == abort->physical_cq_id))
                throw std::invalid_argument("Combine abort must have independent SQ and CQ");
        }
    }
}
#endif
}  // namespace deep_gemm::megamoe_pooled::combine
