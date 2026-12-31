#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// C-private workspace/UB planning and launch checks. Public descriptors and
// offsets always come from common.hpp; no private cross-pool ABI is defined.
#include <deep_gemm/megamoe_pooled/common.hpp>

namespace deep_gemm::megamoe_pooled::combine {

#ifndef DEEP_GEMM_COMBINE_SENTINEL_REDUCE
#if defined(DEEP_GEMM_COMBINE_TRACE) && !defined(DEEP_GEMM_COMBINE_TRACE_LIGHT)
#define DEEP_GEMM_COMBINE_SENTINEL_REDUCE 0
#else
#define DEEP_GEMM_COMBINE_SENTINEL_REDUCE 1
#endif
#endif
// Sentinel SIMT probe L2 cache hint toggle:
//   1 (default): __ldg<L2_CACHE_HINT_NOTALLOC_KEEP, L1CacheType::NON_CACHEABLE>
//                (avoids L2 allocation pollution from cold sentinel probes during GMM2)
//   0 (fallback): asc_ldcg (NORMAL_FV)
#ifndef DEEP_GEMM_COMBINE_SENTINEL_PROBE_L2_BYPASS
#define DEEP_GEMM_COMBINE_SENTINEL_PROBE_L2_BYPASS 1
#endif
inline constexpr uint32_t kSentinelPendingWindow = 64u;
inline constexpr uint32_t kSentinelBatchLimit = 8u;
inline constexpr uint32_t kSentinelMetaChunk = 1024u;
// ~1.0 us quiet poll interval (asc_get_system_cycle is 1.0 GHz on Ascend 950DT;
// pre-arrival uses ~10 us with anchor-only SIMT probe to keep G_end untouched).
inline constexpr uint64_t kSentinelQuietBackoffCycles = 1000u;
inline constexpr uint64_t kSentinelPreArrivalBackoffCycles = 10000u;
inline constexpr uint64_t kSentinelStartupBackoffCycles = 18000u;
inline constexpr uint32_t kWqeBatch = 64u;
inline constexpr uint32_t kQueueBytes = kWqeBatch * 64u;
inline constexpr uint32_t kCopyOffset = 2u * kQueueBytes;
inline constexpr uint32_t kScratchBytes = kCopyOffset + (kBlockM > 128u ? 8192u : 4096u);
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
// - [8320 .. 11392) = sentinel_cache[64] (64 x 48 B = 3,072 B, supports TopK <= 10)
// - [11392 .. 12288) = sentinel_meta scratch (896 B -> holds up to 32 tokens at TopK=6,
//   24 tokens at TopK=8, 20 tokens at TopK=10 without touching ub.input[0] at kScratchBytes,
//   eliminating io.finish_reduce() pipeline flushes on dynamic chunk refills!)
inline constexpr uint32_t kSentinelMaxTopk = 10u;
struct SentinelItem {
    uint32_t token;
    uint32_t ids[kSentinelMaxTopk];
    uint16_t count;
    uint8_t probed;
    uint8_t pad;
};
static_assert(sizeof(SentinelItem) == 48u);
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
static_assert(kSentinelMetaBytes >= 896u);
__aicore__ inline uint32_t sentinel_meta_max_tokens(uint32_t num_topk) {
    uint32_t n = kSentinelMetaBytes / (4u * (num_topk + 1u));
    if (n > kSentinelDynMaxTailChunk) n = kSentinelDynMaxTailChunk;
    while (n > 1u &&
           (((n * 4u + 31u) & ~31u) + ((n * num_topk * 4u + 31u) & ~31u)) > kSentinelMetaBytes) {
        --n;
    }
    return n ? n : 1u;
}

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
    return (flags & kFlagCombineFullmesh7x1) != 0u;
}
__aicore__ inline bool is_combine_fullmesh(const RunConfig& run) {
    return is_combine_fullmesh(run.flags);
}
__aicore__ inline bool is_combine_clos24(uint32_t flags) {
    return is_fused_dc32(flags) && is_combine_fullmesh(flags) &&
           ((flags & kFlagCombineClos24Qp) != 0u);
}
__aicore__ inline bool is_combine_clos24(const RunConfig& run) {
    return is_combine_clos24(run.flags);
}
// Matches Split32 Dispatch's 7 FullMesh QP owner mapping (workers 8..14):
//   fm_lane = w - 8, fm_peer = (self & ~7) | (((self & 7) + 1 + fm_lane) & 7).
__aicore__ inline uint32_t fullmesh_owner_for_peer(uint32_t self_rank, uint32_t peer) {
    const uint32_t delta = ((peer & 7u) + 8u - (self_rank & 7u)) & 7u;
    return delta ? (8u + (delta - 1u)) : kNone;
}

// 64P extended CLOS QP modes (selected via kFlagCombineClos24Qp + run.reserved[1:0],
// where bits [1:0] of run.reserved are explicitly cleared by host & unused by all pools):
//   - kTs20_75  (mode 1): 20-QP Token-Slot 75:25 (16x 6p @ 6 rows + 4x 2p [S1..S4] @ 8 rows)
//   - kTs20_80  (mode 2): 20-QP Token-Slot 80:20 (16x 6p @ 6.4 rows + 4x 2p [S1..S4] @ 6.4 rows)
//   - kFull24_2D(mode 3): Dispatch-style (peer, e_local) 2D Full-24 (16x 6p + 8x 2p [S1..S7,S15],
//                         exact 9/6 inter-cab buckets, <=9 distinct peers/2p QP, topology-agnostic)
enum class ClosMode : uint32_t {
    kOff16 = 0u,
    kTs20_75 = 1u,
    kTs20_80 = 2u,
    kFull24_2D = 3u,
};
inline constexpr uint32_t kCombineOptClosSubMask = 3u;
inline constexpr uint32_t kCombineOptClosSubTs20_75 = 0u;
inline constexpr uint32_t kCombineOptClosSubTs20_80 = 1u;
inline constexpr uint32_t kCombineOptClosSubFull24_2D = 2u;

#ifdef __CCE__
#define DG_COMBINE_SIMT_CALLEE __simt_callee__ __aicore__
#else
#define DG_COMBINE_SIMT_CALLEE
#endif

__aicore__ inline ClosMode combine_clos_mode(uint32_t flags, uint32_t reserved) {
    if (!is_combine_clos24(flags)) return ClosMode::kOff16;
    const uint32_t sub = reserved & kCombineOptClosSubMask;
    if (sub == kCombineOptClosSubTs20_75) return ClosMode::kTs20_75;
    if (sub == kCombineOptClosSubTs20_80) return ClosMode::kTs20_80;
    if (sub == kCombineOptClosSubFull24_2D) return ClosMode::kFull24_2D;
    return ClosMode::kOff16;
}
__aicore__ inline ClosMode combine_clos_mode(const RunConfig& run) {
    return combine_clos_mode(run.flags, run.reserved);
}
__aicore__ inline bool is_clos_ts20(ClosMode mode) {
    return mode == ClosMode::kTs20_75 || mode == ClosMode::kTs20_80;
}
__aicore__ inline bool is_clos_dual_worker(uint32_t id, ClosMode mode) {
    if (mode == ClosMode::kFull24_2D) return (id >= 1u && id <= 7u) || (id == 15u);
    if (is_clos_ts20(mode)) return id >= 1u && id <= 4u;
    return false;
}
__aicore__ inline uint32_t clos_dual_lane(uint32_t id, ClosMode mode) {
    if (mode == ClosMode::kFull24_2D) return id == 15u ? 7u : (id - 1u);
    return id - 1u;
}
__aicore__ inline uint32_t clos_single_lane(uint32_t id, ClosMode mode) {
    if (mode == ClosMode::kFull24_2D) return id == 0u ? 0u : (id - 7u);
    return id == 0u ? 0u : (id - 4u);  // 0 -> 0, 5..15 -> 1..11 (12 single-6p lanes)
}
__aicore__ inline uint32_t clos24_primary_qp(uint32_t self_rank, uint32_t worker) {
    return (worker + self_rank) & 15u;
}
__aicore__ inline uint32_t clos_secondary_qp(uint32_t self_rank, uint32_t worker, ClosMode mode) {
    const uint32_t lane = clos_dual_lane(worker, mode);
    const uint32_t mask = (mode == ClosMode::kFull24_2D) ? 7u : 3u;
    return 24u + ((lane + self_rank) & mask);
}
// Unused same-node peer slot on dual workers carrying the 2-port CLOS QP
// descriptor (same TileXR UDMAInfo domain, disjoint SQ/CQ [24..27] or [24..31]).
__aicore__ inline uint32_t clos24_anchor_peer(uint32_t self_rank) {
    return (self_rank & ~7u) | ((self_rank + 1u) & 7u);
}
__aicore__ inline uint32_t clos20_dual_6p_rows(uint32_t len, uint32_t b, ClosMode mode) {
    if (mode == ClosMode::kTs20_80) {
        return (len + (b & 1u)) >> 1u;  // exact 50:50 split (6.4 rows 6p + 6.4 rows 2p)
    }
    // kTs20_75: exact 6:8 = 3:4 split (on len=14: 6 rows 6p + 8 rows 2p)
    return (len * 3u + ((b & 1u) ? 6u : 0u)) / 7u;
}

struct Clos24Route2D {
    uint8_t worker;  // [0..15]
    uint8_t is_2p;   // 0 = primary 6p QP [0..15], 1 = secondary 2p QP [24..31]
};

// Dispatch-style (peer, e_local) 2D Full-24 router for cross-node peers on 64P:
//   - Inter-cab (32 peers x 6 experts = 192 buckets):
//       * 8 disjoint 4-peer groups: 1/group -> 2p QP (exact 6 buckets & ONLY 4 distinct
//         inter-cab peers per 2p QP across e=0..5, 0 rounding!);
//       * 3/group = 24 -> 16x 6p QPs with alternating +8 parity on e (exact 9 buckets
//         per 6p QP across e=0..5, 0 rounding!).
//   - Intra-cab remote (24 peers x 6 experts = 144 buckets):
//       * 6 disjoint 4-peer groups: 1/group -> 2p QP (exact 4..5 buckets & <=5 distinct
//         intra-cab peers per 2p QP); 3/group -> 16x 6p QPs (exact 6..7 buckets/QP).
//   - Total across 336 cross-node buckets: 16x 6p = 15..16 buckets each (75%),
//     8x 2p = 10..11 buckets each (25%, <=9 distinct peers/2p QP vs 56 in TS-24!).
#define DG_COMBINE_CLOS24_2D_ROUTE_BODY                                          \
    const uint32_t r = self_rank;                                                \
    const uint32_t e = e_local;                                                  \
    uint32_t q_lane = 0u;                                                        \
    bool is_2p = false;                                                          \
    if ((peer >> 5u) != (r >> 5u)) {                                             \
        const uint32_t s = (((peer >> 3u) & 3u) << 3u) | (peer & 7u);            \
        const uint32_t g = s >> 2u;                                              \
        const uint32_t u = s & 3u;                                               \
        const uint32_t pick = (e + g + (((r >> 4u) & 1u) << 1u)) & 3u;           \
        if (u == pick) {                                                         \
            is_2p = true;                                                        \
            q_lane = (g + r) & 7u;                                               \
        } else {                                                                 \
            const uint32_t idx3 = ((u + 4u - pick) & 3u) - 1u;                   \
            const uint32_t slot24 = g * 3u + idx3;                               \
            q_lane = (slot24 + ((e & 1u) << 3u) + r) & 15u;                      \
        }                                                                        \
    } else {                                                                     \
        const uint32_t other_node = (((peer >> 3u) + 4u - (r >> 3u)) & 3u) - 1u; \
        const uint32_t s = (other_node << 3u) | (peer & 7u);                     \
        const uint32_t g = s >> 2u;                                              \
        const uint32_t u = s & 3u;                                               \
        const uint32_t pick = (e + g + r) & 3u;                                  \
        if (u == pick) {                                                         \
            is_2p = true;                                                        \
            q_lane = (e * 6u + g + r) & 7u;                                      \
        } else {                                                                 \
            const uint32_t idx3 = ((u + 4u - pick) & 3u) - 1u;                   \
            const uint32_t t6 = e * 18u + g * 3u + idx3;                         \
            q_lane = (t6 + r) & 15u;                                             \
        }                                                                        \
    }                                                                            \
    if (is_2p) {                                                                 \
        const uint32_t dual_lane = (q_lane + 8u - (r & 7u)) & 7u;                \
        const uint32_t w = (dual_lane == 7u) ? 15u : (dual_lane + 1u);           \
        return {static_cast<uint8_t>(w), 1u};                                    \
    }                                                                            \
    const uint32_t w = (q_lane + 16u - (r & 15u)) & 15u;                         \
    return {static_cast<uint8_t>(w), 0u};

__aicore__ inline Clos24Route2D clos24_2d_route(
    uint32_t self_rank, uint32_t peer, uint32_t e_local
) {
    DG_COMBINE_CLOS24_2D_ROUTE_BODY
}

DG_COMBINE_SIMT_CALLEE inline Clos24Route2D clos24_2d_route_simt(
    uint32_t self_rank, uint32_t peer, uint32_t e_local
) {
    DG_COMBINE_CLOS24_2D_ROUTE_BODY
}
#undef DG_COMBINE_CLOS24_2D_ROUTE_BODY
__aicore__ inline uint32_t effective_pool_size(const RunConfig& run) {
    if (is_fused_dc32(run)) {
        return run.pool_map.pool_size[static_cast<uint32_t>(PoolId::kD)];
    }
    return run.pool_map.pool_size[static_cast<uint32_t>(PoolId::kC)];
}
__aicore__ inline Groups groups(uint32_t n, uint32_t flags = 0u) {
    if (!n || n > kMaxAIVCores) return {};
    if (n == 1u) return {1u, 1u};
    if ((is_fused_dc32(flags) || is_combine_fullmesh(flags)) && n >= kFusedDispatchCombinePoolSize) {
        return kFusedCombineSendWorkers < n
            ? Groups{kFusedCombineSendWorkers, n - kFusedCombineSendWorkers}
            : Groups{};
    }
    const uint32_t s = n > 16u ? 8u : n / 2u;
    return s > 0u && s < n ? Groups{s, n - s} : Groups{};
}

// Dynamic cross-pool Combine Reduce helper sizing for 5-pool execution:
// - In fused 32-core Dispatch+Combine mode (kFlagFusedDispatchCombine32), the last
//   32 AIV cores transition from Dispatch into Combine (16 Send + 16 native Reduce),
//   and idle Pool W AIVs join AFTER G_end (zero GMM interference) as additional
//   Reduce helpers [32, 32 + nw) for 47R tail harvesting (15 S + 16 native R + 16 W).
// - In legacy 16D+16C mode, idle Pool W AIVs join after W_end (sentinel) or
//   S_end (non-sentinel) as dedicated Reduce helpers [nc, nc + nw).
__aicore__ inline uint32_t full5_combine_total_workers(uint32_t nc, uint32_t nw, uint32_t flags = 0u) {
    if (is_fused_dc32(flags)) {
        const uint32_t base = kFusedDispatchCombinePoolSize;
        if (nw >= 1u && base + nw <= kMaxAIVCores) {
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
        if (nw >= 1u && base + nw <= kMaxAIVCores) {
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

// Static sentinel token assignment (used when dynamic 5-pool chunk stealing is
// not active: standalone Combine or small pools with g.reduce < 16):
// - When g.reduce >= 16 (standalone 32-AIV): R0..R(g.reduce-1) own 100% of
//   tokens (strided) so late-entering S1..S(g.send-1) never straggle.
// - When g.reduce < 16: all non-S0 Reduce workers share tokens strided.
__aicore__ inline ReduceRange sentinel_reduce_range(uint32_t id, uint32_t n, uint32_t num_tokens,
                                                    uint32_t flags = 0u) {
    if (!num_tokens) return {0u, 0u, 1u};
    if (n <= 1u) return {0u, num_tokens, 1u};
    if (id == 0u) return {num_tokens, num_tokens, 1u};
    const auto g = groups(n, flags);
    if (!g.send || !g.reduce) return {num_tokens, num_tokens, 1u};
    if (g.reduce >= 16u) {
        if (id >= g.send) {
            const uint32_t slot = id - g.send;
            return slot < num_tokens ? ReduceRange{slot, num_tokens, g.reduce}
                                     : ReduceRange{num_tokens, num_tokens, 1u};
        }
        return {num_tokens, num_tokens, 1u};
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
__aicore__ inline Segment partition_clos20_slice(uint32_t valid, uint32_t b, uint32_t id, ClosMode mode) {
    if (!valid || id >= 16u) return {0u, 0u};
    // 12 single-6p cores [0, 5..15] + 4 dual 6p+2p cores [1..4]:
    //   - kTs20_75 (9:7): valid=128 -> split=72 (6 rows/single) + 56 (14 rows/dual = 6 6p + 8 2p)
    //   - kTs20_80 (3:2): valid=128 -> split=76.8 (6.4 rows/single) + 51.2 (12.8 rows/dual = 6.4 6p + 6.4 2p)
    const uint32_t split = (mode == ClosMode::kTs20_80)
        ? ((valid * 3u + (b % 5u)) / 5u)
        : ((valid * 9u + ((b & 1u) ? 15u : 0u)) >> 4u);
    const bool flip = (b & 1u) != 0u;
    if (!is_clos_dual_worker(id, mode)) {
        const auto seg = partition(split, b, clos_single_lane(id, mode), 12u);
        const uint32_t off = flip ? (valid - split) : 0u;
        return {off + seg.begin, off + seg.end};
    }
    const auto seg = partition(valid - split, b, clos_dual_lane(id, mode), 4u);
    const uint32_t off = flip ? 0u : split;
    return {off + seg.begin, off + seg.end};
}
__aicore__ inline Segment partition_block(uint32_t valid, uint32_t b, uint32_t kind,
                                          uint32_t id, uint32_t n,
                                          uint32_t num_ranks, uint32_t flags,
                                          uint32_t reserved = 0u) {
    if (kind == 0u && n == 16u) {
        const ClosMode cm = combine_clos_mode(flags, reserved);
        if (is_clos_ts20(cm)) {
            return partition_clos20_slice(valid, b, id, cm);
        }
        if (cm == ClosMode::kFull24_2D) {
            return partition(valid, b, id, n);
        }
    }
    // Under kFlagCombineFastSendLoop (UB WQE prebuild + zero-copy scalar patch),
    // FM_S and NonFM_S have identical software send latency (~0.75 us/batch), so
    // 1:1 equal CLOS load across all 16 Send QPs eliminates NonFM_S's +33%
    // cross-node overload (-12 to -14 us on 64P). Keep 4:3 partition_fullmesh
    // only on the legacy software-bound path when FastSendLoop is disabled.
    if (kind == 0u && is_combine_fullmesh(flags) &&
        ((flags & kFlagCombineFastSendLoop) == 0u)) {
        return partition_fullmesh(valid, b, id, n, num_ranks);
    }
    return partition(valid, b, id, n);
}

struct PeerChannelIndex {
    uint32_t data, abort;
};
static_assert(sizeof(PeerChannelIndex) == 8u);

struct PrivateLayout {
    uint64_t data_done, notify_done, reduce_done, errors, all_rank_ready, pool_stop, any_error,
             reduce_done_count, output_y_zero_done, notify_done_count;
    uint64_t peer_channels, peer_channel_stride, bytes;
    __aicore__ uint64_t send_done(uint32_t s, uint32_t i, Groups g) const {
        return uint64_t{s} * g.send + i;
    }
};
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
    p.output_y_zero_done = p.reduce_done_count + 1u;
    p.notify_done_count = p.output_y_zero_done + 1u;
    const uint64_t signal_bytes = (p.notify_done_count + 1u) * kSignalStrideBytes;
    uint64_t bytes = 0;
    if (!checked_align_up_u64(signal_bytes, kRegionAlignBytes, p.peer_channels) ||
        !checked_align_up_u64(uint64_t{ranks} * sizeof(PeerChannelIndex),
            kRegionAlignBytes, p.peer_channel_stride) ||
        !checked_mul_u64(g.send, p.peer_channel_stride, bytes) ||
        !checked_add_u64(p.peer_channels, bytes, p.bytes)) p.bytes = 0;
    return p;
}

struct UBPlan {
    uint32_t q, input[2], output[2], weight, square, used;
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
    uint32_t block, slot, begin, end, kind, ub_offset, full_valid, expert;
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
    uint32_t bad_flag, urma_count, mte_count, shared_atomic_y;
    uint32_t block_urma_end[kRowBatchBlocks];
    uint32_t block_mte_end[kRowBatchBlocks];
    uint32_t mesh_peer, mesh_start_head, mesh_count, mesh_overflow;
    uint32_t full_valid[kRowBatchBlocks];
    uint32_t mesh_ub_offset[kRowBatchBlocks];
    uint32_t block_mesh_end[kRowBatchBlocks];
};
static_assert(sizeof(SimtBatchHeader) <= 640u);

struct alignas(64) PrebuiltPackHeader {
    uint32_t block_count, clos_total, mesh_total, clos_start_head, mesh_start_head;
    uint32_t clos_base_flag, clos_last_flag, mesh_base_flag, mesh_last_flag;
    uint32_t clos_src_off[kRowBatchBlocks];
    uint32_t clos_prefix[kRowBatchBlocks + 1u];
    uint32_t mesh_src_off[kRowBatchBlocks];
    uint32_t mesh_prefix[kRowBatchBlocks + 1u];
};
static_assert(sizeof(PrebuiltPackHeader) <= 640u);

struct PrebuiltBlockMeta {
    uint16_t clos_off, clos_cnt;
    uint16_t mesh_off, mesh_cnt;
    uint16_t mte_off, mte_cnt;
    uint8_t valid;
};

inline constexpr uint32_t kSimtHeaderOffset = 0u;
inline constexpr uint32_t kSimtScratchOffset = 640u;
inline constexpr uint32_t kSimtMteJobsOffset = 1664u;
inline constexpr uint32_t kSimtWqeOutOffset = 4736u;
inline constexpr uint32_t kSimtWorkspaceBytes = kSimtWqeOutOffset + kSimtMaxRows * 64u;
inline constexpr uint32_t kMeshRowCacheBytes = kRowBatchBlocks * static_cast<uint32_t>(kRowSlotBytes);
inline constexpr uint32_t kMeshWqeOutBytes = kSimtMaxRows * 64u;
// Ascend 950DT (dav-3510) SIMT-hybrid kernels (kernelVfType=4) cap total
// SIMT + dynamic UB at 224 KiB (229,376 B); keep Combine Send/Reduce UB within
// 220 KiB (225,280 B) to leave 4 KiB headroom for static SIMT shareMem across
// plain/light/full/profiled builds (prevents runtime EE1017 / ACL 507015).
inline constexpr uint32_t kCombineMaxUBBytes = 220u * 1024u;

// Full-epoch d_end UB WQE template cache (allocated only when <= kCombineMaxUBBytes):
// 768 CLOS WQEs (48 KiB) + 384 FullMesh WQEs (24 KiB) + 256 MTE jobs (4 KiB) = 76 KiB.
// H=5120, R=64: 211,584 B (206.6 KiB <= 220 KiB); H=5120, R=256: 223,872 B (218.6 KiB <= 220 KiB).
inline constexpr uint32_t kPrebuildMaxClosWqes = 768u;
inline constexpr uint32_t kPrebuildMaxMeshWqes = 384u;
inline constexpr uint32_t kPrebuildMaxMteJobs = 256u;
inline constexpr uint32_t kPrebuildClosBytes = kPrebuildMaxClosWqes * 64u;
inline constexpr uint32_t kPrebuildMeshBytes = kPrebuildMaxMeshWqes * 64u;
inline constexpr uint32_t kPrebuildMteBytes = kPrebuildMaxMteJobs * sizeof(SimtMteJob);
inline constexpr uint32_t kPrebuildArenaBytes = kPrebuildClosBytes + kPrebuildMeshBytes + kPrebuildMteBytes;
static_assert(kSimtScratchOffset + (kSimtMaxRows + 48u) * sizeof(uint32_t) <= kSimtMteJobsOffset);
static_assert(kSimtMteJobsOffset + kSimtMaxRows * sizeof(SimtMteJob) == kSimtWqeOutOffset);
static_assert(kSimtWorkspaceBytes == 17024u && kSimtWorkspaceBytes % 64u == 0u);
static_assert(kMeshRowCacheBytes % 64u == 0u && kMeshWqeOutBytes % 64u == 0u);
static_assert(kPrebuildArenaBytes % 64u == 0u);

struct SendUBPlan {
    uint32_t row_bytes, stride, buffer[kMaxSendMteStages], stages, peers, simt, deferred_mte;
    uint32_t mesh_rows, mesh_wqe_out, prebuild_clos, prebuild_mesh, prebuild_mte, peers_2p, used;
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
                    if (p.used <= kCombineMaxUBBytes &&
                        kPrebuildArenaBytes <= kCombineMaxUBBytes - p.used) {
                        p.prebuild_clos = p.used;
                        p.used += kPrebuildClosBytes;
                        p.prebuild_mesh = p.used;
                        p.used += kPrebuildMeshBytes;
                        p.prebuild_mte = p.used;
                        p.used += kPrebuildMteBytes;
                        if (peer_bytes <= kCombineMaxUBBytes - p.used) {
                            p.peers_2p = p.used;
                            p.used += static_cast<uint32_t>(peer_bytes);
                        }
                    }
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
                                 uint32_t forced_q = 0u) {
    UBPlan p{};
    const uint64_t h = s.hidden, d = fp32 ? 4u : 2u;
    const uint64_t k = s.num_topk + (s.num_shared_experts != 0u);
    // Reserve 2 x 256 B square-sum slots when RMSNorm is enabled so ping-pong
    // sentinel launch/commit overlaps two tokens without overwriting square[0/1].
    const uint64_t fixed = 2u * h * d + (rms ? h * d + 512u : 0u);
    const uint64_t available = kCombineMaxUBBytes - kScratchBytes;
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
    p.used = p.square + (rms ? 512u : 0u);
    p.ok = p.used <= kCombineMaxUBBytes;
    return p;
}

__aicore__ inline bool sentinel_reduce_eligible(const RunConfig& run, uint32_t workers) {
    return DEEP_GEMM_COMBINE_SENTINEL_REDUCE &&
        workers > 1u && run.shape.num_ranks > 1u &&
        run.shape.num_topk <= kSentinelMaxTopk &&
        ub_plan(run.shape, run.output_is_fp32 != 0u, run.enable_rms_norm != 0u).q == run.shape.hidden;
}

__aicore__ inline bool shared_atomic_y_eligible(const RunConfig& run, uint32_t workers) {
    return sentinel_reduce_eligible(run, workers) &&
        !run.output_is_fp32 && !run.enable_rms_norm &&
        run.shape.num_shared_experts == 1u;
}

__aicore__ inline bool gmm_direct_shared_atomic_y(const RunConfig& run, uint32_t workers) {
    return ((run.flags & kFlagGmmDirectSharedAtomicY) != 0u) &&
        shared_atomic_y_eligible(run, workers);
}

__aicore__ inline uint32_t sentinel_reset_workers(const RunConfig& run, uint32_t workers) {
    const auto g = groups(workers, run.flags);
    return (is_fused_dc32(run) && workers > kFusedDispatchCombinePoolSize)
        ? (kFusedDispatchCombinePoolSize - g.send)
        : g.reduce;
}

__aicore__ inline PoolPrivateSizes private_sizes(
    const ShapeConfig& s, uint32_t workers, uint32_t flags = 0u
) {
    PoolPrivateSizes p{};
    p.c_private_progress_bytes = private_layout(s.num_block_slots, workers, s.num_ranks, flags).bytes;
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
    std::memset(region_ptr<uint8_t>(host_base, run.regions.c_private_progress), 0,
                static_cast<size_t>(p.c_private_progress_bytes));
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
    const ClosMode clos_mode = combine_clos_mode(run);
    const bool clos24 = (clos_mode != ClosMode::kOff16);
    if (fullmesh && (s.num_ranks <= 8u || g.send < 15u || !send_ub_plan(s.hidden, s.num_ranks).mesh_wqe_out))
        throw std::invalid_argument("Combine FullMesh 7x1 requires >=15 senders, >8 ranks, and UB capacity");
    if (clos24 && (s.num_ranks != 64u || g.send != 16u || !send_ub_plan(s.hidden, s.num_ranks).peers_2p))
        throw std::invalid_argument("Combine 20/24-QP CLOS requires world=64, 16 Send workers, and peers_2p UB");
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
                const bool is_2p_peer = is_clos_dual_worker(worker, clos_mode) &&
                    (peer == clos24_anchor_peer(s.rank));
                if (is_fm_peer) {
                    if (mesh_queue || (queue && c.domain_id == queue->domain_id))
                        throw std::invalid_argument("Combine FullMesh QP must use distinct domain");
                    mesh_queue = channel;
                } else if (is_2p_peer) {
                    if (mesh_queue && !same_queue(*mesh_queue, c))
                        throw std::invalid_argument("Combine 24-QP secondary 2p SQ/CQ mismatch");
                    if (queue && (c.domain_id != queue->domain_id ||
                                  c.physical_sq_id == queue->physical_sq_id ||
                                  c.physical_cq_id == queue->physical_cq_id))
                        throw std::invalid_argument("Combine 24-QP secondary 2p must be disjoint from primary 6p");
                    mesh_queue = channel;
                } else {
                    if (queue && !same_queue(*queue, c))
                        throw std::invalid_argument("Combine Send data QP or SQ depth mismatch");
                    if (mesh_queue) {
                        if (is_clos_dual_worker(worker, clos_mode)) {
                            if (c.domain_id != mesh_queue->domain_id ||
                                c.physical_sq_id == mesh_queue->physical_sq_id ||
                                c.physical_cq_id == mesh_queue->physical_cq_id)
                                throw std::invalid_argument("Combine 24-QP primary 6p conflicts with secondary 2p");
                        } else if (c.domain_id == mesh_queue->domain_id) {
                            throw std::invalid_argument("Combine FullMesh QP domain conflicts with CLOS");
                        }
                    }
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
