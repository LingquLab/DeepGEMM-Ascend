#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// Ascend A5 device transport for MegaMoE v2 Dispatch pool:
// - 3-stage UB double/triple-buffered MTE2/MTE3 row pipeline (up to K_rows=4 contiguous rows)
// - Optional TileXR UDMA SQ/CQ queue manager (one owner worker per physical SQ/CQ, MM-009)
// - Independent abort control queue for pre-DEnd PeerAbort broadcast (MM-006 Scheme A)

#ifdef __CCE__

#include <cstdint>

#include <simt_api/common_functions.h>
#include <simt_api/device_functions.h>
#include <deep_gemm/ascend.hpp>
#include <deep_gemm/comm/tilexr_channel.hpp>
#include <deep_gemm/megamoe_pooled/dispatch/config.hpp>

#if defined(__has_include)
#if __has_include(<tilexr/comm/udma/device/api.h>)
#define DG_DISPATCH_HAS_TILEXR_UDMA 1
#include <tilexr/comm/udma/device/api.h>
#endif
#endif

#ifndef DG_DISPATCH_HAS_TILEXR_UDMA
#define DG_DISPATCH_HAS_TILEXR_UDMA 0
#endif

namespace deep_gemm::megamoe_pooled::dispatch {

// -----------------------------------------------------------------------------
// Parameterized UB layout (zero bare numeric offsets; total ~150 KiB <= 256 KiB UB)
// -----------------------------------------------------------------------------

__aicore__ constexpr uint32_t ub_align(uint32_t bytes, uint32_t align = kUbAlignBytes) {
    return (bytes + align - 1u) & ~(align - 1u);
}

inline constexpr uint32_t kWqeBbBytes = 64u;
inline constexpr uint32_t kUbWqeQueueSqes = 16u;
inline constexpr uint32_t kUbWqeQueueBytes = kUbWqeQueueSqes * kWqeBbBytes;
inline constexpr uint32_t kUbCopyScratchBytes = 4096u;
inline constexpr uint32_t kPullMaxCoalesceRows = 4u;
inline constexpr uint32_t kPullRowBudgetBytes = 5120u;
inline constexpr uint32_t kUbPullXStageBytes = kPullMaxCoalesceRows * kPullRowBudgetBytes;
inline constexpr uint32_t kUbPullSfStageBytes = 4096u;
inline constexpr uint32_t kNumPullStages = 3u;
inline constexpr uint32_t kNumFastWqeBufs = 2u;
inline constexpr uint32_t kFastWqeBufBytes = kFastWqeMaxBatchBbs * kWqeBbBytes;
// Persistent regions (valid across Stage 0..4)
inline constexpr uint32_t kUbWqeDataOff = 0u;
inline constexpr uint32_t kUbWqeAbortOff =
    ub_align(kUbWqeDataOff + kMaxDataQueuesPerWorker * kUbWqeQueueBytes);
inline constexpr uint32_t kUbPeerTableOff =
    ub_align(kUbWqeAbortOff + kUbWqeQueueBytes);
inline constexpr uint32_t kUbPeerSummaryOff =
    ub_align(kUbPeerTableOff + kMaxRanks * static_cast<uint32_t>(sizeof(UbPeerInfo)));
inline constexpr uint32_t kUbStopResOff = ub_align(kUbPeerSummaryOff + kUbAlignBytes);
inline constexpr uint32_t kUbFastWqePeerCacheOff =
    ub_align(kUbStopResOff + kUbAlignBytes);
struct alignas(16) UbRouteEntry {
    uint64_t wire_meta;  // pre-packed simt::pack_wire_meta_8b(token_topk_idx, alpha_bits)
    uint32_t token;
    uint32_t pad;
};
static_assert(sizeof(UbRouteEntry) == 16u);

// Compact 8 B TX route cache entry for Split32 (doubles kSplit32UbRouteCap 64 -> 128 at 0 UB cost).
struct alignas(8) Split32UbRouteEntry {
    uint32_t li;
    uint32_t token;
};
static_assert(sizeof(Split32UbRouteEntry) == 8u);

inline constexpr uint32_t kUbRouteCacheMaxExperts = 32u;
inline constexpr uint32_t kUbRouteCacheCap = 48u;  // 32 * 48 * 16 B = 24 KiB

inline constexpr uint32_t kUbFastWqePeerPrefOff =
    ub_align(kUbFastWqePeerCacheOff +
             kMaxRanks * static_cast<uint32_t>(sizeof(DispatchTileXRPeerCacheEntry)));
inline constexpr uint32_t kUbRouteCacheMapOff =
    ub_align(kUbFastWqePeerPrefOff +
             kMaxRanks * (kFastWqeMaxLocalExperts + 1u) * static_cast<uint32_t>(sizeof(uint32_t)));
inline constexpr uint32_t kUbRouteCacheOff =
    ub_align(kUbRouteCacheMapOff + kMaxFastExperts);
inline constexpr uint32_t kUbExpPrefixOff =
    ub_align(kUbRouteCacheOff +
             kUbRouteCacheMaxExperts * kUbRouteCacheCap * static_cast<uint32_t>(sizeof(UbRouteEntry)));
inline constexpr uint32_t kUbSrcPayloadBaseOff =
    ub_align(kUbExpPrefixOff +
             kFastWqeMaxLocalExperts * (kMaxRanks + 1u) * static_cast<uint32_t>(sizeof(uint32_t)));

// Stage 3 Emit & Copy scratch (disjoint from persistent tables)
inline constexpr uint32_t kUbRowSrcOff =
    ub_align(kUbSrcPayloadBaseOff +
             kMaxRanks * kFastWqeMaxLocalExperts * static_cast<uint32_t>(sizeof(uint32_t)));
inline constexpr uint32_t kUbRowTokenOff =
    ub_align(kUbRowSrcOff + kBlockM * static_cast<uint32_t>(sizeof(uint32_t)));
inline constexpr uint32_t kUbRowSeqOff =
    ub_align(kUbRowTokenOff + kBlockM * static_cast<uint32_t>(sizeof(uint32_t)));
inline constexpr uint32_t kUbRowBufOff =
    ub_align(kUbRowSeqOff + kBlockM * static_cast<uint32_t>(sizeof(uint32_t)));
inline constexpr uint32_t kUbBlockBufOff =
    ub_align(kUbRowBufOff + kBlockM * static_cast<uint32_t>(sizeof(RowDesc)));
inline constexpr uint32_t kUbCopyScratchOff =
    ub_align(kUbBlockBufOff + static_cast<uint32_t>(sizeof(BlockDesc)) * 2u);
// Large-H mte_copy_bytes reuses all of copy scratch while tokens are still live.
inline constexpr uint32_t kUbMtePushTokOff = ub_align(kUbCopyScratchOff + kUbCopyScratchBytes);
inline constexpr uint32_t kUbFastWqeScratchOff =
    ub_align(kUbMtePushTokOff + kMtePushMaxBatchRows * sizeof(uint32_t));
inline constexpr uint32_t kUbFastWqeRangesOff =
    ub_align(kUbFastWqeScratchOff + kNumFastWqeBufs * kFastWqeBufBytes);
inline constexpr uint32_t kUbPullXOff =
    ub_align(kUbFastWqeRangesOff +
             kFastWqeMaxRanges * static_cast<uint32_t>(sizeof(DispatchFastWqeRange)));
inline constexpr uint32_t kUbPullSfOff =
    ub_align(kUbPullXOff + kNumPullStages * kUbPullXStageBytes);
inline constexpr uint32_t kUbStage3End =
    ub_align(kUbPullSfOff + kNumPullStages * kUbPullSfStageBytes);

// MTE 3-stage coalesced write ring shared by TX and RX in issue order.
inline constexpr uint32_t kUbMtePushWindowOff = kUbPullXOff;
inline constexpr uint32_t kUbMtePushWindowBytes = kUbStage3End - kUbMtePushWindowOff;
inline constexpr uint32_t kUbMtePushStageBytes =
    (kUbMtePushWindowBytes / kMtePushStages) & ~(kUbAlignBytes - 1u);

// Stage 1/2a SIMT & fallback scratch aliased over Stage 3 Pull/Send buffers (never concurrent).
inline constexpr uint32_t kUbStage12BaseOff = kUbPullXOff;
inline constexpr uint32_t kUbSimtErrOff = kUbStage12BaseOff;
inline constexpr uint32_t kUbSimtOwnOff = ub_align(kUbSimtErrOff + kUbAlignBytes);
inline constexpr uint32_t kUbSimtCntOff = ub_align(kUbSimtOwnOff + kMaxFastExperts);
inline constexpr uint32_t kUbSimtMetaEnd =
    ub_align(kUbSimtCntOff + kMaxFastExperts * static_cast<uint32_t>(sizeof(uint32_t)));

// Stage 2a non-SIMT fallback scratch (aliased over Stage 3 Pull/Send window).
inline constexpr uint32_t kUbS2SrcChunk = 512u;
inline constexpr uint32_t kUbS2SrcOff = kUbStage12BaseOff;
inline constexpr uint32_t kUbS2MetaCap = 32768u;
inline constexpr uint32_t kUbS2MetaOff =
    ub_align(kUbS2SrcOff + kUbS2SrcChunk * static_cast<uint32_t>(sizeof(SrcRouteEntry)));
inline constexpr uint32_t kUbS2CntCap = 16384u;
inline constexpr uint32_t kUbS2CntOff = ub_align(kUbS2MetaOff + kUbS2MetaCap);
inline constexpr uint32_t kUbS2End = ub_align(kUbS2CntOff + kUbS2CntCap);

// Stage 1 compact_rid fallback scratch (aliased over Stage 3 Pull/Send window).
inline constexpr uint32_t kUbS1MaxTileTp = 1024u;
inline constexpr uint32_t kUbS1MaxTileTok = 64u;
inline constexpr uint32_t kUbS1IdxOff = kUbStage12BaseOff;
inline constexpr uint32_t kUbS1WgtOff =
    ub_align(kUbS1IdxOff + kUbS1MaxTileTp * static_cast<uint32_t>(sizeof(int64_t)));
inline constexpr uint32_t kUbS1RetOff =
    ub_align(kUbS1WgtOff + kUbS1MaxTileTp * static_cast<uint32_t>(sizeof(uint32_t)));
inline constexpr uint32_t kUbS1ExpOff =
    ub_align(kUbS1RetOff + kUbS1MaxTileTp * static_cast<uint32_t>(sizeof(uint32_t)));
inline constexpr uint32_t kUbS1CntOff =
    ub_align(kUbS1ExpOff + kUbS1MaxTileTok * static_cast<uint32_t>(sizeof(uint32_t)));
inline constexpr uint32_t kUbS1OffOff =
    ub_align(kUbS1CntOff + kMaxFastExperts * static_cast<uint32_t>(sizeof(uint32_t)));
inline constexpr uint32_t kUbS1TouchedOff =
    ub_align(kUbS1OffOff + kMaxFastExperts * static_cast<uint32_t>(sizeof(uint32_t)));
inline constexpr uint32_t kUbS1RoutesOff =
    ub_align(kUbS1TouchedOff + kUbS1MaxTileTp * static_cast<uint32_t>(sizeof(uint32_t)));
inline constexpr uint32_t kUbS1End =
    ub_align(kUbS1RoutesOff + kUbS1MaxTileTp * static_cast<uint32_t>(sizeof(SrcRouteEntry)));

inline constexpr uint32_t kUbDispatchWindowBytes =
    (kUbStage3End > kUbS1End ? (kUbStage3End > kUbS2End ? kUbStage3End : kUbS2End)
                             : (kUbS1End > kUbS2End ? kUbS1End : kUbS2End));
inline constexpr uint32_t kRouteTileMult = 4u;
inline constexpr uint32_t kRouteTileBytes = kRouteTileMult * kDispatchSimtMetaThreads * sizeof(uint64_t);
inline constexpr uint32_t kRouteWgtTileBytes = kRouteTileMult * kDispatchSimtMetaThreads * sizeof(uint32_t);
static_assert(kUbSimtMetaEnd + 2u * (kRouteTileBytes + kRouteWgtTileBytes) <= kUbStage3End);
inline constexpr uint32_t kInitPeerTileCh = 128u;
inline constexpr uint32_t kUbInitPeerChOff = kUbStage12BaseOff;
inline constexpr uint32_t kUbInitPeerAbortBaseOff =
    ub_align(kUbInitPeerChOff + kInitPeerTileCh * static_cast<uint32_t>(sizeof(CommChannelDesc)));
inline constexpr uint32_t kUbInitPeerAbortBytesOff =
    ub_align(kUbInitPeerAbortBaseOff + kMaxRanks * static_cast<uint32_t>(sizeof(uint64_t)));
inline constexpr uint32_t kUbInitPeerActEndOff =
    ub_align(kUbInitPeerAbortBytesOff + kMaxRanks * static_cast<uint32_t>(sizeof(uint64_t)));
inline constexpr uint32_t kUbInitPeerEnd =
    ub_align(kUbInitPeerActEndOff + kMaxRanks * static_cast<uint32_t>(sizeof(uint64_t)));
static_assert(kUbInitPeerEnd <= kUbDispatchWindowBytes);
inline constexpr uint32_t kMetaBufBytes = kFastWqeMaxRanges * kDefaultPayloadBatchRows * sizeof(uint64_t);
inline constexpr uint32_t kUbMetaOff = kUbRowSrcOff - kNumFastWqeBufs * kMetaBufBytes;
static_assert(kUbDispatchWindowBytes <= UBSizeBytes, "Dispatch UB window exceeds A5 UB capacity");

// -----------------------------------------------------------------------------
// Split32 (16 TX + 16 RX, 16+8+7) UB overlays (disjoint from legacy tables; zero UB growth)
// -----------------------------------------------------------------------------

// TX worker overlay (aliased over [kUbFastWqePeerCacheOff .. kUbMetaOff))
inline constexpr uint32_t kUbS32PeerCacheOff = kUbFastWqePeerCacheOff;
inline constexpr uint32_t kUbS32StaticTableOff =
    ub_align(kUbS32PeerCacheOff +
             kSplit32MaxSqsPerTx * kSplit32Ranks * static_cast<uint32_t>(sizeof(DispatchTileXRPeerCacheEntry)));
inline constexpr uint32_t kUbS32OwnMapOff =
    kUbS32StaticTableOff + static_cast<uint32_t>(offsetof(Split32TxStaticTable, own_map));
inline constexpr uint32_t kUbS32BucketInfoOff =
    kUbS32StaticTableOff + static_cast<uint32_t>(offsetof(Split32TxStaticTable, bucket_info));
inline constexpr uint32_t kUbS32GroupSpanOff =
    kUbS32StaticTableOff + static_cast<uint32_t>(offsetof(Split32TxStaticTable, group_span));
inline constexpr uint32_t kUbS32BucketCntOff =
    ub_align(kUbS32StaticTableOff + static_cast<uint32_t>(sizeof(Split32TxStaticTable)));
inline constexpr uint32_t kUbS32ErrOff =
    ub_align(kUbS32BucketCntOff + kSplit32MaxBuckets * static_cast<uint32_t>(sizeof(uint32_t)));
inline constexpr uint32_t kUbS32RangesOff = ub_align(kUbS32ErrOff + kUbAlignBytes);
inline constexpr uint32_t kUbS32RoutesOff =
    ub_align(kUbS32RangesOff + kFastWqeMaxRanges * static_cast<uint32_t>(sizeof(Split32WqeRange)));
static_assert(sizeof(Split32PeerCacheRaw) == sizeof(DispatchTileXRPeerCacheEntry),
              "Split32PeerCacheRaw must match DispatchTileXRPeerCacheEntry size");
inline constexpr uint32_t kUbS32ExpBaseOff =
    ub_align(kUbS32RoutesOff +
             kSplit32MaxBuckets * kSplit32UbRouteCap * static_cast<uint32_t>(sizeof(Split32UbRouteEntry)));
inline constexpr uint32_t kUbS32TxEnd =
    ub_align(kUbS32ExpBaseOff +
             ((kSplit32PackedInbox != 0u)
                  ? (kSplit32Ranks * kFastWqeMaxLocalExperts * static_cast<uint32_t>(sizeof(uint32_t)))
                  : 0u));
static_assert(kUbS32TxEnd <= kUbMetaOff, "Split32 TX UB tables overlap kUbMetaOff / CopyTask scratch");

// RX worker overlay (aliased over [kUbFastWqePeerCacheOff .. kUbMetaOff))
inline constexpr uint32_t kUbS32RxStateOff = kUbFastWqePeerCacheOff;
inline constexpr uint32_t kUbS32RxFinalOff =
    ub_align(kUbS32RxStateOff + kSplit32Ranks * static_cast<uint32_t>(sizeof(SourceProgress)));
inline constexpr uint32_t kUbS32RxSegOff =
    ub_align(kUbS32RxFinalOff + kSplit32Ranks * static_cast<uint32_t>(sizeof(uint32_t)));
inline constexpr uint32_t kUbS32RxResOff =
    ub_align(kUbS32RxSegOff + kBlockM * static_cast<uint32_t>(sizeof(ArrivalSegment)));
inline constexpr uint32_t kUbS32RxErrOff = ub_align(kUbS32RxResOff + kUbAlignBytes);
inline constexpr uint32_t kUbS32RxSelfRoutesOff = ub_align(kUbS32RxErrOff + kUbAlignBytes);
inline constexpr uint32_t kSplit32RxSelfUbCap = (kSplit32PackedInbox != 0u) ? 1024u : 512u;
inline constexpr uint32_t kUbS32RxEnd =
    ub_align(kUbS32RxSelfRoutesOff + kSplit32RxSelfUbCap * static_cast<uint32_t>(sizeof(UbRouteEntry)));
static_assert(kUbS32RxEnd <= kUbMetaOff, "Split32 RX UB tables overlap kUbMetaOff");

// Split32 helper chunk copy UB overlay (disjoint from kUbS32RxEnd and kUbStopResOff, fits inside kUbStage3End):
//   - Split32ChunkMeta at kUbS32CopyMetaOff (~29.2 KiB)
//   - Multi-stage copy buffer at kUbS32CopyBufOff (~30 KiB):
//       COPY_ROWS=4  -> 3 stages x 24,576 B =  73,728 B
//       COPY_ROWS=8  -> 3 stages x 42,240 B = 126,720 B
//       COPY_ROWS=16 -> 2 stages x 84,480 B = 168,960 B (all fit inside 213.8 KiB kUbStage3End!)
inline constexpr uint32_t kUbS32CopyMetaOff = ub_align(kUbS32RxEnd);
inline constexpr uint32_t kUbS32CopyBufOff =
    ub_align(kUbS32CopyMetaOff + static_cast<uint32_t>(sizeof(Split32ChunkMeta)));
inline constexpr uint32_t kSplit32CopyStageBytes =
    (kSplit32CopyRows <= kPullMaxCoalesceRows)
        ? kUbMtePushStageBytes
        : ub_align(kSplit32CopyRows * (kPullRowBudgetBytes + 160u));
inline constexpr uint32_t kUbS32CopyBufEnd =
    ub_align(kUbS32CopyBufOff + kSplit32CopyStages * kSplit32CopyStageBytes);
static_assert(kUbS32CopyBufEnd <= kUbStage3End,
              "Split32 helper copy UB buffer exceeds kUbStage3End");

// Stage-1 topk_idx/topk_weights double buffer inside [kUbPullXOff .. kUbStage3End] (never concurrent with PayloadRing)
inline constexpr uint32_t kUbS32TopkBufOff = kUbPullXOff;
static_assert(kUbS32TopkBufOff + 2u * (kRouteTileBytes + kRouteWgtTileBytes) <= kUbStage3End,
              "Split32 topk double buffer exceeds Stage3 window");

// 256-thread SIMT VF constructing Split32 expert-indexed Zero-Copy Fast-WQEs:
//   - 4-Row/4-SGE X-Only Data WQEs (1 BB for 1 row, 2 BBs for 2..4 rows)
//   - 4-Row/4-SGE Zero-Copy SF WQEs directly from registered input_x_sf (ZERO AIV SF GM copy!)
//   - 1-BB contiguous packed Meta WQE (reads topk_weights only for this wave's rows!)
//   - 1-BB 8-byte count-in-Ready WQE (from immutable ready_val_src, placed at range->ready_bb)
template <int = 0>
__simt_vf__ __aicore__ __launch_bounds__(kDispatchSimtWqeThreads)
void vf_build_split32_wqes(
    __ubuf__ const Split32WqeRange* ranges,
    __ubuf__ const DispatchTileXRPeerCacheEntry* cache,
    __ubuf__ const Split32UbRouteEntry* ub_routes,
    __ubuf__ uint64_t* out,
    __gm__ SrcRouteEntry* src_routes,
    __gm__ const uint32_t* topk_weights,
    uint32_t cap_per_exp,
    uint32_t local_experts,
    uint32_t hidden,
    uint32_t sf_bytes,
    uint64_t x_base,
    uint64_t sf_base,
    uint64_t meta_src_base,
    uint32_t jobs,
    uint32_t head,
    uint32_t sq_depth,
    uint64_t token_hi,
    uint64_t sf_src_base = 0u,
    __ubuf__ uint8_t* ub_sfm = nullptr
) {
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x) % kFastWqeLanesPerJob;
    constexpr uint32_t kFirstAddr = kFastWqeHeaderWords + kFastWqeWordsPerSge - 1u;
    uint32_t range = 0u;

    for (uint32_t i = static_cast<uint32_t>(threadIdx.x) / kFastWqeLanesPerJob; i < jobs;
         i += kDispatchSimtWqeThreads / kFastWqeLanesPerJob) {
        while (i >= ranges[range].job_end) ++range;
        auto* r = ranges + range;
        const uint32_t job_in_range = i - r->job_begin;
        const uint32_t rows = r->rows;
        const uint64_t exp_global = static_cast<uint64_t>(r->peer) * local_experts + r->e_local;
        const uint64_t flat_row0 = exp_global * cap_per_exp + r->row_begin;

        if constexpr (kSplit32WqeMode == 1u) {
            // Option 3-A: 2-token / 4-SGE interleaved [X0, SF0, X1, SF1] (always 2 BBs/WQE, zero tiny SF WQEs).
            const uint32_t data_jobs = (rows + 1u) >> 1u;
            const bool is_data = (rows > 0u) && (job_in_range < data_jobs);
            const bool is_meta = (rows > 0u) && (job_in_range == data_jobs);
            const bool is_ready = (rows == 0u) ? (job_in_range == 0u) : (job_in_range == data_jobs + 1u);
            const uint32_t row = job_in_range * 2u;
            const uint32_t count = is_data ? ((rows - row < 2u) ? (rows - row) : 2u) : 1u;
            const uint32_t sge_num = is_data ? (count * 2u) : 1u;

            uint32_t token = 0u;
            const bool is_addr_lane = (lane >= kFirstAddr) && (lane < kFirstAddr + 2u * 4u) &&
                                      (((lane - kFirstAddr) & 1u) == 0u);
            if (is_data && is_addr_lane) {
                const uint32_t sge_idx = (lane - kFirstAddr) >> 1u;  // 0=X0, 1=SF0, 2=X1, 3=SF1
                const uint32_t tok_off = sge_idx >> 1u;
                if (row + tok_off < rows) {
                    const uint32_t slot = r->row_begin + row + tok_off;
                    uint32_t li = 0u;
                    if (slot < kSplit32UbRouteCap) {
                        auto* uent = ub_routes + static_cast<uint32_t>(r->bucket) * kSplit32UbRouteCap + slot;
                        token = uent->token;
                        li = uent->li;
                    } else {
                        auto* entry = src_routes + exp_global * cap_per_exp + slot;
                        token = asc_ldcg(&entry->reserved);
                        li = asc_ldcg(&entry->token_topk_idx);
                    }
                    if ((sge_idx & 1u) == 0u) {
                        const uint32_t alpha = (topk_weights != nullptr) ? topk_weights[li] : 0u;
                        auto* gm_meta = reinterpret_cast<__gm__ uint64_t*>(
                            static_cast<uintptr_t>(meta_src_base + (flat_row0 + row + tok_off) * sizeof(uint64_t)));
                        asc_stcg(gm_meta, simt::pack_wire_meta_8b(li, alpha));
                    }
                }
            }
            if (is_ready && lane == 0u) {
                asc_stcg(reinterpret_cast<__gm__ uint64_t*>(static_cast<uintptr_t>(r->ready_src_addr)), r->ready_val);
            }
            if ((is_meta || is_ready) && lane >= kFastWqeWordsPerBb) continue;

            uint32_t bb = r->bb_begin + job_in_range * 2u;
            if (is_meta) bb = r->bb_begin + data_jobs * 2u;
            else if (is_ready) bb = r->ready_bb;

            auto* peer = cache + r->cache_idx;
            uint64_t word = 0ull;
            if (lane == 0u) {
                const uint32_t h = head + bb;
                const uint64_t fl = is_ready ? static_cast<uint64_t>(r->ready_flags) : kSplit32DataFlag;
                word = peer->word0_base | static_cast<uint64_t>(h & (sq_depth - 1u)) | (fl << 16u) |
                       (static_cast<uint64_t>((h & sq_depth) == 0u) << 31u);
            } else if (lane == 1u) {
                word = peer->word1 + (static_cast<uint64_t>(sge_num - 1u) << 24u);
            } else if (lane < 4u) {
                word = peer->eid[lane - 2u];
            } else if (lane == 4u) {
                word = peer->token_value;
            } else if (lane == 5u) {
                if (is_meta) word = peer->remote_base + r->meta_dst_rel;
                else if (is_ready) word = peer->remote_base + r->ready_dst_rel;
                else word = peer->remote_base + r->x_dst_rel +
                            static_cast<uint64_t>(row) * (hidden + sf_bytes);
            } else if (is_meta) {
                word = (lane == kFastWqeHeaderWords)
                           ? (token_hi | (static_cast<uint64_t>(rows) * sizeof(uint64_t)))
                           : (lane == kFastWqeHeaderWords + 1u ? (meta_src_base + flat_row0 * sizeof(uint64_t)) : 0ull);
            } else if (is_ready) {
                word = (lane == kFastWqeHeaderWords)
                           ? (token_hi | static_cast<uint64_t>(sizeof(uint64_t)))
                           : (lane == kFastWqeHeaderWords + 1u ? r->ready_src_addr : 0ull);
            } else if (lane < kFastWqeHeaderWords + kFastWqeWordsPerSge * sge_num) {
                const uint32_t sge_idx = (lane - kFastWqeHeaderWords) >> 1u;
                const bool is_sf_sge = (sge_idx & 1u) != 0u;
                const uint32_t elem_b = is_sf_sge ? sf_bytes : hidden;
                const uint64_t src_b = is_sf_sge ? sf_base : x_base;
                word = ((lane & 1u) != 0u) ? (src_b + static_cast<uint64_t>(token) * elem_b)
                                           : (token_hi | static_cast<uint64_t>(elem_b));
            }
            out[bb * kFastWqeWordsPerBb + lane] = word;
            continue;
        } else if constexpr (kSplit32WqeMode >= 2u) {
            // Option 3-B: MTE2->UB->MTE3 packed single 1-BB [SF+Meta] WQE + 2-SGE (mode 2) or 1-SGE (mode 3) X.
            constexpr uint32_t kRowsPerXJob = (kSplit32WqeMode == 2u) ? 2u : 1u;
            const uint32_t sf_meta_off = split32_sf_meta_off_bytes(sf_bytes);
            const uint32_t sf_meta_stride = split32_sf_meta_stride_bytes(sf_bytes);
            const uint32_t data_jobs = (kRowsPerXJob == 2u) ? ((rows + 1u) >> 1u) : rows;
            const bool is_data = (rows > 0u) && (job_in_range < data_jobs);
            const bool is_sfm = (rows > 0u) && (job_in_range == data_jobs);
            const bool is_ready = (rows == 0u) ? (job_in_range == 0u) : (job_in_range == data_jobs + 1u);
            const uint32_t row = job_in_range * kRowsPerXJob;
            const uint32_t count = is_data
                ? ((rows - row < kRowsPerXJob) ? (rows - row) : kRowsPerXJob)
                : 1u;

            uint32_t token = 0u;
            const bool is_addr_lane = (lane >= kFirstAddr) && (lane < kFirstAddr + 2u * kRowsPerXJob) &&
                                      (((lane - kFirstAddr) & 1u) == 0u);
            if (is_data && is_addr_lane) {
                const uint32_t sge = (lane - kFirstAddr) >> 1u;
                if (row + sge < rows) {
                    const uint32_t slot = r->row_begin + row + sge;
                    uint32_t li = 0u;
                    if (slot < kSplit32UbRouteCap) {
                        auto* uent = ub_routes + static_cast<uint32_t>(r->bucket) * kSplit32UbRouteCap + slot;
                        token = uent->token;
                        li = uent->li;
                    } else {
                        auto* entry = src_routes + exp_global * cap_per_exp + slot;
                        token = asc_ldcg(&entry->reserved);
                        li = asc_ldcg(&entry->token_topk_idx);
                    }
                    const uint32_t alpha = (topk_weights != nullptr) ? topk_weights[li] : 0u;
                    auto* ub_meta_p = reinterpret_cast<__ubuf__ uint64_t*>(
                        ub_sfm + static_cast<uint64_t>(r->sfm_ub_row0 + row + sge) * sf_meta_stride + sf_meta_off);
                    *ub_meta_p = simt::pack_wire_meta_8b(li, alpha);
                }
            }
            if (is_ready && lane == 0u) {
                asc_stcg(reinterpret_cast<__gm__ uint64_t*>(static_cast<uintptr_t>(r->ready_src_addr)), r->ready_val);
            }

            const bool is_1bb_x = is_data && (count == 1u);
            if ((is_1bb_x || is_sfm || is_ready) && lane >= kFastWqeWordsPerBb) continue;

            // Both 2-SGE (mode 2: 2 BBs per 2 rows, 1 BB for odd last row) and 1-SGE (mode 3: 1 BB/row)
            // occupy EXACTLY `rows` BBs for X data, followed by 1 BB for packed [SF+Meta]!
            uint32_t bb = r->bb_begin + row;
            if (is_sfm) bb = r->bb_begin + rows;
            else if (is_ready) bb = r->ready_bb;

            auto* peer = cache + r->cache_idx;
            uint64_t word = 0ull;
            if (lane == 0u) {
                const uint32_t h = head + bb;
                const uint64_t fl = is_ready ? static_cast<uint64_t>(r->ready_flags) : kSplit32DataFlag;
                word = peer->word0_base | static_cast<uint64_t>(h & (sq_depth - 1u)) | (fl << 16u) |
                       (static_cast<uint64_t>((h & sq_depth) == 0u) << 31u);
            } else if (lane == 1u) {
                word = peer->word1 + (static_cast<uint64_t>(count - 1u) << 24u);
            } else if (lane < 4u) {
                word = peer->eid[lane - 2u];
            } else if (lane == 4u) {
                word = peer->token_value;
            } else if (lane == 5u) {
                if (is_sfm) word = peer->remote_base + r->sf_dst_rel;
                else if (is_ready) word = peer->remote_base + r->ready_dst_rel;
                else word = peer->remote_base + r->x_dst_rel + static_cast<uint64_t>(row) * hidden;
            } else if (is_sfm) {
                word = (lane == kFastWqeHeaderWords)
                           ? (token_hi | (static_cast<uint64_t>(rows) * sf_meta_stride))
                           : (lane == kFastWqeHeaderWords + 1u ? (sf_src_base + flat_row0 * sf_meta_stride) : 0ull);
            } else if (is_ready) {
                word = (lane == kFastWqeHeaderWords)
                           ? (token_hi | static_cast<uint64_t>(sizeof(uint64_t)))
                           : (lane == kFastWqeHeaderWords + 1u ? r->ready_src_addr : 0ull);
            } else if (lane < kFastWqeHeaderWords + kFastWqeWordsPerSge * count) {
                word = ((lane & 1u) != 0u) ? (x_base + static_cast<uint64_t>(token) * hidden)
                                           : (token_hi | static_cast<uint64_t>(hidden));
            }
            out[bb * kFastWqeWordsPerBb + lane] = word;
            continue;
        }

        const uint32_t data_jobs = (rows + kFastWqeRowsPerJob - 1u) / kFastWqeRowsPerJob;
        const bool is_data = (rows > 0u) && (job_in_range < data_jobs);
        const bool is_sf = (rows > 0u) && (job_in_range >= data_jobs) && (job_in_range < 2u * data_jobs);
        const bool is_meta = (rows > 0u) && (job_in_range == 2u * data_jobs);
        const bool is_ready = (rows == 0u) ? (job_in_range == 0u) : (job_in_range == 2u * data_jobs + 1u);
        const uint32_t sub_job = is_sf ? (job_in_range - data_jobs) : job_in_range;
        const uint32_t row = sub_job * kFastWqeRowsPerJob;

        uint32_t token = 0u;
        const bool is_addr_lane = (lane >= kFirstAddr) && (lane < kFirstAddr + 2u * kFastWqeRowsPerJob) &&
                                  (((lane - kFirstAddr) & 1u) == 0u);
        if ((is_data || is_sf) && is_addr_lane) {
            const uint32_t sge = (lane - kFirstAddr) >> 1u;
            if (row + sge < rows) {
                const uint32_t slot = r->row_begin + row + sge;
                uint32_t li = 0u;
                if (slot < kSplit32UbRouteCap) {
                    auto* uent = ub_routes + static_cast<uint32_t>(r->bucket) * kSplit32UbRouteCap + slot;
                    token = uent->token;
                    li = uent->li;
                } else {
                    auto* entry = src_routes + exp_global * cap_per_exp + slot;
                    token = asc_ldcg(&entry->reserved);
                    li = asc_ldcg(&entry->token_topk_idx);
                }
                if (is_data) {
                    const uint32_t alpha = (topk_weights != nullptr) ? topk_weights[li] : 0u;
                    auto* gm_meta = reinterpret_cast<__gm__ uint64_t*>(
                        static_cast<uintptr_t>(meta_src_base + (flat_row0 + row + sge) * sizeof(uint64_t)));
                    asc_stcg(gm_meta, simt::pack_wire_meta_8b(li, alpha));
                }
            }
        }
        if (is_ready && lane == 0u) {
            asc_stcg(reinterpret_cast<__gm__ uint64_t*>(static_cast<uintptr_t>(r->ready_src_addr)), r->ready_val);
        }

        const bool is_1bb_vec = (is_data || is_sf) && (rows - row == 1u);
        if ((is_1bb_vec || is_meta || is_ready) && lane >= kFastWqeWordsPerBb) continue;

        const uint32_t data_bbs = fast_wqe_data_bbs(rows);
        uint32_t bb = r->bb_begin + sub_job * kFastWqeDataBbs;
        if (is_sf) bb = r->bb_begin + data_bbs + sub_job * kFastWqeDataBbs;
        else if (is_meta) bb = r->bb_begin + 2u * data_bbs;
        else if (is_ready) bb = r->ready_bb;

        auto* peer = cache + r->cache_idx;
        const uint32_t rem_rows = (is_data || is_sf) ? (rows - row) : 0u;
        const uint32_t count = (is_data || is_sf)
            ? (rem_rows < kFastWqeRowsPerJob ? rem_rows : kFastWqeRowsPerJob)
            : 1u;
        uint64_t word = 0ull;
        if (lane == 0u) {
            const uint32_t h = head + bb;
            const uint64_t fl = is_ready ? static_cast<uint64_t>(r->ready_flags) : kSplit32DataFlag;
            word = peer->word0_base | static_cast<uint64_t>(h & (sq_depth - 1u)) | (fl << 16u) |
                   (static_cast<uint64_t>((h & sq_depth) == 0u) << 31u);
        } else if (lane == 1u) {
            word = peer->word1 + (static_cast<uint64_t>(count - 1u) << 24u);
        } else if (lane < 4u) {
            word = peer->eid[lane - 2u];
        } else if (lane == 4u) {
            word = peer->token_value;
        } else if (lane == 5u) {
            if (is_sf) word = peer->remote_base + r->sf_dst_rel + static_cast<uint64_t>(row) * sf_bytes;
            else if (is_meta) word = peer->remote_base + r->meta_dst_rel;
            else if (is_ready) word = peer->remote_base + r->ready_dst_rel;
            else word = peer->remote_base + r->x_dst_rel + static_cast<uint64_t>(row) * hidden;
        } else if (is_meta) {
            word = (lane == kFastWqeHeaderWords)
                       ? (token_hi | (static_cast<uint64_t>(rows) * sizeof(uint64_t)))
                       : (lane == kFastWqeHeaderWords + 1u ? (meta_src_base + flat_row0 * sizeof(uint64_t)) : 0ull);
        } else if (is_ready) {
            word = (lane == kFastWqeHeaderWords)
                       ? (token_hi | static_cast<uint64_t>(sizeof(uint64_t)))
                       : (lane == kFastWqeHeaderWords + 1u ? r->ready_src_addr : 0ull);
        } else if (lane < kFastWqeHeaderWords + kFastWqeWordsPerSge * count) {
            const uint32_t elem_b = is_sf ? sf_bytes : hidden;
            const uint64_t src_b = is_sf ? sf_base : x_base;
            word = ((lane & 1u) != 0u) ? (src_b + static_cast<uint64_t>(token) * elem_b)
                                       : (token_hi | static_cast<uint64_t>(elem_b));
        }
        out[bb * kFastWqeWordsPerBb + lane] = word;
    }
    asc_threadfence();
}

// 256-thread SIMT VF constructing a batch of 4-Row/4-SGE X-Only URMA Fast-WQEs +
// either 1-BB contiguous packed-SF WQE (kZeroCopySf=false, large BS) or zero-copy 4-Row/4-SGE
// SF WQE directly from input_x_sf (kZeroCopySf=true, T<=128) + optional Meta + Ready WQE in UB.
template <bool kZeroCopySf = false>
__simt_vf__ __aicore__ __launch_bounds__(kDispatchSimtWqeThreads)
void vf_build_dispatch_fast_wqes(
    __ubuf__ const DispatchFastWqeRange* ranges,
    __ubuf__ const DispatchTileXRPeerCacheEntry* cache,
    __ubuf__ const uint32_t* peer_exp_prefix,
    __ubuf__ uint64_t* out,
    __gm__ SrcRouteEntry* src_routes,
    uint32_t src_slot_cap,
    uint32_t local_experts,
    uint32_t hidden,
    uint32_t sf_bytes,
    uint64_t x_base,
    uint64_t sf_base,
    uint32_t jobs,
    uint32_t head,
    uint32_t sq_depth,
    uint64_t token_hi, __ubuf__ uint64_t* meta, uint64_t src_base, uint64_t dst_delta,
    uint32_t rows_per_peer,
    uint64_t sf_src_base, uint64_t sf_dst_delta,
    uint32_t send_shift,
    __ubuf__ const uint8_t* ub_route_map = nullptr,
    __ubuf__ const UbRouteEntry* ub_routes = nullptr
) {
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x) % kFastWqeLanesPerJob;
    static_assert(kFastWqeMaxLocalExperts <= kFastWqeLanesPerJob);
    static_assert(kSimtWarpSize % kFastWqeLanesPerJob == 0u);
    constexpr uint32_t kJobMask = (1u << kFastWqeLanesPerJob) - 1u;
    constexpr uint32_t kFirstAddr = kFastWqeHeaderWords + kFastWqeWordsPerSge - 1u;
    const uint32_t job_base = static_cast<uint32_t>(threadIdx.x) % kSimtWarpSize - lane;
    const uint32_t pref_stride = local_experts + 1u;
    const uint32_t sf_u64 = sf_bytes / static_cast<uint32_t>(sizeof(uint64_t));
    uint32_t range = 0u;

    for (uint32_t i = static_cast<uint32_t>(threadIdx.x) / kFastWqeLanesPerJob; i < jobs;
         i += kDispatchSimtWqeThreads / kFastWqeLanesPerJob) {
        while (i >= ranges[range].job_end) ++range;
        auto* r = ranges + range;
        const uint32_t job_in_range = i - r->job_begin;
        const uint32_t data_jobs = (r->rows + kFastWqeRowsPerJob - 1u) / kFastWqeRowsPerJob;
        const uint32_t row = job_in_range * kFastWqeRowsPerJob;
        const bool is_data = (job_in_range < data_jobs);
        const bool last = (i + 1u == r->job_end);
        const bool is_sf = !kZeroCopySf && !is_data && (r->ready != 0u) && (job_in_range == data_jobs);
        const bool is_meta = !is_data && (r->meta_rows != 0u) &&
                             (job_in_range == (kZeroCopySf ? data_jobs : (data_jobs + 1u)));
        const bool is_ready = last && (r->ready != 0u);
        const uint32_t sf_rows = r->meta_rows != 0u
            ? r->meta_rows
            : (r->row_begin + r->rows - (r->row_begin / kDefaultPayloadBatchRows) * kDefaultPayloadBatchRows);
        const uint32_t prefix_rows = (r->ready != 0u && sf_rows > r->rows) ? (sf_rows - r->rows) : 0u;
        const uint32_t seq = r->row_begin - prefix_rows;
        auto* gm_meta = reinterpret_cast<__gm__ uint64_t*>(
            src_base + (uint64_t{r->peer} * rows_per_peer + seq) * sizeof(uint64_t));

        // Compare all expert ends in parallel for all 4 rows in this Data WQE.
        auto* pref = peer_exp_prefix + r->peer_slot * pref_stride;
        const uint32_t end = lane < local_experts ? pref[lane + 1u] : kNone;
        const uint32_t first = r->row_begin + row;
        const uint32_t m0 = asc_ballot(end <= first);
        const uint32_t m1 = asc_ballot(end <= first + 1u);
        const uint32_t m2 = asc_ballot(end <= first + 2u);
        const uint32_t m3 = asc_ballot(end <= first + 3u);

        uint32_t token = 0u;
        const bool is_addr_lane = (lane >= kFirstAddr) && (lane < kFirstAddr + 2u * kFastWqeRowsPerJob) &&
                                  (((lane - kFirstAddr) & 1u) == 0u);
        if (is_data && is_addr_lane) {
            const uint32_t sge = (lane - kFirstAddr) >> 1u;
            if (row + sge < r->rows) {
                const uint32_t mask = (sge == 0u) ? m0 : ((sge == 1u) ? m1 : ((sge == 2u) ? m2 : m3));
                const uint32_t pos = __popc((mask >> job_base) & kJobMask);
                const uint32_t el = send_pos_to_expert(pos, send_shift, local_experts);
                const uint32_t slot = first + sge - pref[pos];
                const uint64_t expert = static_cast<uint64_t>(r->peer) * local_experts + el;
                const uint8_t cmap = (ub_route_map != nullptr && expert < kMaxFastExperts)
                    ? ub_route_map[expert] : uint8_t{0xffu};
                if (cmap < kUbRouteCacheMaxExperts && slot < kUbRouteCacheCap) {
                    auto* uent = ub_routes + static_cast<uint32_t>(cmap) * kUbRouteCacheCap + slot;
                    token = uent->token;
                    if (r->meta_rows) asc_stcg(gm_meta + prefix_rows + row + sge, uent->wire_meta);
                } else {
                    auto* entry = src_routes + expert * src_slot_cap + slot;
                    token = asc_ldcg(&entry->reserved);
                    if (r->meta_rows) asc_stcg(gm_meta + prefix_rows + row + sge,
                        simt::pack_wire_meta_8b(asc_ldcg(&entry->token_topk_idx), asc_ldcg(&entry->alpha_bits)));
                }
            }
        }
        if constexpr (!kZeroCopySf) {
            // Coalesced SIMT SF packing into immutable batch_sf_src[peer, seq] (eliminates tiny 128B/160B SGEs).
            // Keep asc_shfl warp-uniform across both 16-lane jobs sharing a 32-lane warp.
            #pragma unroll
            for (uint32_t s = 0u; s < kFastWqeRowsPerJob; ++s) {
                const uint32_t tok_s = asc_shfl(token, job_base + kFirstAddr + 2u * s);
                if (is_data && row + s < r->rows) {
                    auto* src_sf_p = reinterpret_cast<__gm__ uint64_t*>(sf_base + uint64_t{tok_s} * sf_bytes);
                    auto* dst_sf_p = reinterpret_cast<__gm__ uint64_t*>(
                        sf_src_base + (uint64_t{r->peer} * rows_per_peer + first + s) * sf_bytes);
                    for (uint32_t u = lane; u < sf_u64; u += kFastWqeLanesPerJob) {
                        asc_stcg(dst_sf_p + u, asc_ldcg(src_sf_p + u));
                    }
                }
            }
        }
        // A split batch has only one metadata write. Rebuild its earlier rows
        // from immutable route entries, never from the live TopK arrays.
        if (is_meta) {
            for (uint32_t k = lane; k < prefix_rows; k += kFastWqeLanesPerJob) {
                const uint32_t pos = seq + k;
                uint32_t pos_idx = 0u;
                while (pref[pos_idx + 1u] <= pos) ++pos_idx;
                const uint32_t el = send_pos_to_expert(pos_idx, send_shift, local_experts);
                const uint32_t e_idx = r->peer * local_experts + el;
                const uint32_t slot = pos - pref[pos_idx];
                const uint8_t cmap = (ub_route_map != nullptr && e_idx < kMaxFastExperts)
                    ? ub_route_map[e_idx] : uint8_t{0xffu};
                if (cmap < kUbRouteCacheMaxExperts && slot < kUbRouteCacheCap) {
                    asc_stcg(gm_meta + k, ub_routes[static_cast<uint32_t>(cmap) * kUbRouteCacheCap + slot].wire_meta);
                } else {
                    auto* entry = src_routes + static_cast<uint64_t>(e_idx) * src_slot_cap + slot;
                    asc_stcg(gm_meta + k,
                        simt::pack_wire_meta_8b(asc_ldcg(&entry->token_topk_idx), asc_ldcg(&entry->alpha_bits)));
                }
            }
        }
        const bool is_1bb_data = is_data && (r->rows - row == 1u);
        if ((is_1bb_data || is_sf || is_meta || is_ready) && lane >= kFastWqeWordsPerBb) continue;

        const uint32_t data_bbs = fast_wqe_data_bbs(r->rows);
        const uint32_t ready_bb_off = r->ready >> 16u;
        uint32_t bb = r->bb_begin + job_in_range * kFastWqeDataBbs;
        if constexpr (kZeroCopySf) {
            if (is_meta) {
                bb = r->bb_begin + 2u * data_bbs;
            } else if (is_ready) {
                bb = (ready_bb_off != 0u)
                    ? (ready_bb_off - 1u)
                    : (r->bb_begin + 2u * data_bbs + (r->meta_rows != 0u ? 1u : 0u));
            }
        } else {
            if (is_sf) {
                bb = r->bb_begin + data_bbs;
            } else if (is_meta) {
                bb = r->bb_begin + data_bbs + 1u;
            } else if (is_ready) {
                bb = (ready_bb_off != 0u)
                    ? (ready_bb_off - 1u)
                    : (r->bb_begin + data_bbs + 1u + (r->meta_rows != 0u ? 1u : 0u));
            }
        }
        const uint64_t inbox_row0_base = r->inbox_rel - uint64_t{r->row_begin} * hidden;
        const uint64_t meta_src_addr = src_base + (uint64_t{r->peer} * rows_per_peer + seq) * sizeof(uint64_t);
        const uint64_t meta_dst_rel = inbox_row0_base + dst_delta + seq * sizeof(uint64_t);
        const uint64_t sf_src_addr = sf_src_base + (uint64_t{r->peer} * rows_per_peer + seq) * sf_bytes;
        const uint64_t sf_dst_rel = inbox_row0_base + sf_dst_delta + uint64_t{kZeroCopySf ? r->row_begin : seq} * sf_bytes;
        out[bb * kFastWqeWordsPerBb + lane] = build_fast_wqe_word<kZeroCopySf>(
            r, cache + r->peer, job_in_range, lane, head, sq_depth, token_hi,
            hidden, sf_bytes, x_base, sf_base, token,
            meta_src_addr, meta_dst_rel, sf_src_addr, sf_dst_rel, sf_rows, false);
        if constexpr (kZeroCopySf) {
            if (is_data) {
                const uint32_t bb_sf = r->bb_begin + data_bbs + job_in_range * kFastWqeDataBbs;
                out[bb_sf * kFastWqeWordsPerBb + lane] = build_fast_wqe_word<true>(
                    r, cache + r->peer, job_in_range, lane, head, sq_depth, token_hi,
                    hidden, sf_bytes, x_base, sf_base, token,
                    meta_src_addr, meta_dst_rel, sf_src_addr, sf_dst_rel, sf_rows, true);
            }
        }
    }
    asc_threadfence();
}

inline constexpr asc_store_l2_cache_mode kWriteThroughShare =
    static_cast<asc_store_l2_cache_mode>(12);

template <pipe_t From, pipe_t To>
__aicore__ __forceinline__ void pipe_fence(uint32_t event_id = 0u) {
    const PipeEvent<From, To> ev{event_id};
    notify<From, To>(ev);
    wait<From, To>(ev);
}

// Generic byte copy via UB scratch (used for MTE peer copies / registered send staging).
__aicore__ inline void mte_copy_bytes(
    __ubuf__ uint8_t* ub_base,
    uint64_t src_addr,
    uint64_t dst_addr,
    uint64_t total_bytes,
    asc_load_l2_cache_mode load_mode = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
    asc_store_l2_cache_mode store_mode = asc_store_l2_cache_mode::NOTALLOC_CLEAN
) {
    auto* ub = ub_base + kUbCopyScratchOff;
    for (uint64_t off = 0u; off < total_bytes; off += kUbCopyScratchBytes) {
        const uint32_t chunk = (total_bytes - off < kUbCopyScratchBytes)
                                   ? static_cast<uint32_t>(total_bytes - off)
                                   : kUbCopyScratchBytes;
        copy_gm_to_ub(ub, reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(src_addr + off)),
                      1u, chunk, chunk, load_mode);
        pipe_fence<PIPE_MTE2, PIPE_MTE3>(5u);
        copy_ub_to_gm(reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(dst_addr + off)),
                      ub, 1u, chunk, chunk, store_mode);
        pipe_fence<PIPE_MTE3, PIPE_MTE2>(5u);
    }
    pipe_fence<PIPE_MTE2, PIPE_S>(5u);
    pipe_fence<PIPE_MTE3, PIPE_S>(5u);
    asc_sync_data_barrier(DSB_DDR);
}

// Gather token/alpha pairs or replace the reserved word with the compact epoch.
template <bool kCompact>
__simd_vf__ inline void vf_pack_route_meta(__ubuf__ uint32_t* src, __ubuf__ uint32_t* dst,
                                          uint32_t rows, uint32_t epoch) {
    using namespace __cce_simd;
    constexpr uint32_t kSrcWords = sizeof(SrcRouteEntry) / sizeof(uint32_t);
    constexpr uint32_t kDstWords = (kCompact ? sizeof(WireRoute16) : sizeof(uint64_t)) / sizeof(uint32_t);
    constexpr uint32_t kWords = sizeof(vector_uint32_t) / sizeof(uint32_t);
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_uint32_t lane, field, bits, indices, patch;
    vector_bool replace;
    asc_arange(reinterpret_cast<vector_int32_t&>(lane), 0);
    asc_duplicate_scalar(bits, kDstWords - 1u);
    asc_and(field, lane, bits, all);
    if constexpr (kCompact) {
        asc_eq_scalar(replace, field, kDstWords - 1u, all);
        asc_duplicate_scalar(patch, epoch);
    } else {
        asc_mul_scalar(indices, lane, kSrcWords / kDstWords, all);
        asc_shiftleft_scalar(patch, field, __builtin_ctz(kWireArrivalBit), all);
        asc_duplicate_scalar(bits, kWireArrivalBit);
        asc_xor(patch, patch, bits, all);
    }
    uint32_t remaining = rows * kDstWords;
    for (uint32_t off = 0u; off < rows * kDstWords; off += kWords) {
        const auto mask = asc_update_mask_b32(remaining);
        vector_uint32_t words;
        if constexpr (kCompact) {
            asc_loadalign(words, src + off);
            asc_select(words, patch, words, replace);
        } else {
            asc_gather(words, src + off * (kSrcWords / kDstWords), indices, mask);
            asc_or(words, words, patch, mask);
        }
        asc_storealign(dst + off, words, mask);
    }
}

// A single-expert span needs one MTE2 burst and one vector gather per register.
template <int = 0>
__simd_vf__ inline void vf_route_tokens(__ubuf__ uint32_t* src, __ubuf__ uint32_t* dst, uint32_t rows) {
    using namespace __cce_simd;
    constexpr uint32_t kWords = sizeof(vector_uint32_t) / sizeof(uint32_t);
    constexpr uint32_t kStride = sizeof(SrcRouteEntry) / sizeof(uint32_t);
    constexpr uint32_t kToken = offsetof(SrcRouteEntry, reserved) / sizeof(uint32_t);
    vector_uint32_t indices, tokens;
    asc_arange(reinterpret_cast<vector_int32_t&>(indices), 0);
    asc_mul_scalar(indices, indices, kStride, asc_create_mask_b32(PAT_ALL));
    uint32_t remaining = rows;
    for (uint32_t i = 0u; i < rows; i += kWords) {
        const auto mask = asc_update_mask_b32(remaining);
        asc_gather(tokens, src + i * kStride + kToken, indices, mask);
        asc_storealign(dst + i, tokens, mask);
    }
}

// A batch can span several experts, including empty ones. Resolve rows in parallel.
// One Ready batch uses at most a warp of tokens, then one stride per four rows.
// The last active lane returns the next send position in the same UB allocation.
inline constexpr uint32_t kMteNextPos = kSimtWarpSize + kSimtWarpSize / kMtePushMaxPackRows;
static_assert(kMteNextPos < kMtePushMaxBatchRows);

template <int = 0>
__simt_vf__ __aicore__ __launch_bounds__(kSimtWarpSize)
void vf_route_tokens_scattered(__ubuf__ const uint32_t* pref, __gm__ SrcRouteEntry* routes,
                               __ubuf__ uint32_t* tokens, uint32_t L, uint32_t cap,
                               uint32_t first, uint32_t rows, __ubuf__ uint64_t* meta, uint32_t send_shift) {
    const uint32_t i = threadIdx.x;
    if (i >= rows) return;
    const uint32_t row = first + i;
    const uint32_t lo = payload_send_pos(pref, L, row);
    if (i + 1u == rows) tokens[kMteNextPos] = next_send_pos(lo, row + 1u, pref[lo + 1u]);
    const uint32_t el = send_pos_to_expert(lo, send_shift, L);
    auto* entry = routes + static_cast<uint64_t>(el) * cap + row - pref[lo];
    tokens[i] = asc_ldcg(&entry->reserved);
    if (meta) meta[i] = simt::pack_wire_meta_8b(asc_ldcg(&entry->token_topk_idx), asc_ldcg(&entry->alpha_bits));
}

// Find the longest positive arithmetic prefix per group. No access past the last token.
template <int = 0>
__simt_vf__ __aicore__ __launch_bounds__(kSimtWarpSize)
void vf_stride_prefix(__ubuf__ uint32_t* tokens, uint32_t rows) {
    const uint32_t lane = threadIdx.x;
    const uint32_t start = lane & ~3u;
    const uint32_t offset = lane - start;
    const uint32_t t = lane < rows ? tokens[lane] : 0u;
    const uint32_t t0 = asc_shfl(t, start);
    const uint32_t t1 = asc_shfl(t, start + 1u);
    const uint32_t delta = t1 - t0;
    const uint32_t hits = asc_ballot(lane < rows && t1 > t0 && t >= t0 && t - t0 == offset * delta);
    if (!offset && start < rows) {
        const uint32_t mask = (hits >> start) & 15u;
        tokens[32u + start / 4u] = __popc(mask & ~(mask + 1u));
    }
}

// One event pair per physical stage, independent of the transfer direction.
static_assert(kMtePushStages == kNumPullStages);
inline constexpr uint32_t kTxDone = kNumPullStages;
inline constexpr uint32_t kRxDone = kTxDone + 1u;
template <uint32_t kStages>
struct PayloadRingN {
    uint32_t next = 0u;
    uint32_t live = 0u;

    __aicore__ inline uint32_t acquire() {
        const uint32_t i = next;
        next = (i + 1u) % kStages;
        if (live == kStages) {
            wait<PIPE_MTE3, PIPE_MTE2>(PipeEvent<PIPE_MTE3, PIPE_MTE2>{0u}, i);
        } else {
            ++live;
        }
        return i;
    }

    __aicore__ inline void handoff(uint32_t i) {
        const PipeEvent<PIPE_MTE2, PIPE_MTE3> full{0u};
        notify<PIPE_MTE2, PIPE_MTE3>(full, i);
        wait<PIPE_MTE2, PIPE_MTE3>(full, i);
    }

    __aicore__ inline void release(uint32_t i) {
        notify<PIPE_MTE3, PIPE_MTE2>(PipeEvent<PIPE_MTE3, PIPE_MTE2>{0u}, i);
    }

    __aicore__ inline void close() {
        while (live) {
            --live;
            wait<PIPE_MTE3, PIPE_MTE2>(PipeEvent<PIPE_MTE3, PIPE_MTE2>{0u}, live);
        }
        next = 0u;
    }
};
using PayloadRing = PayloadRingN<kNumPullStages>;

__aicore__ inline void mte_push_peer_rows(
    PayloadRing& ring,
    __ubuf__ uint8_t* ub_base,
    __ubuf__ const uint32_t* peer_exp_prefix,
    const RunConfig& run,
    const DispatchPrivateLayout& layout,
    __gm__ SrcRouteEntry* src_routes,
    uint32_t peer,
    uint64_t remote_active_base,
    uint32_t row0,
    uint32_t n_rows,
    uint32_t& send_pos,
    bool emit_done_event = true,
    uint32_t meta_slot = 0u
) {
    if (n_rows == 0u) return;
    const uint32_t r = run.shape.rank;
    const uint32_t L = run.shape.local_experts();
    const uint32_t H = run.shape.hidden;
    const uint32_t sf_bytes = static_cast<uint32_t>(sf1_row_bytes(H));
    const uint32_t stride = static_cast<uint32_t>(layout.row_payload_stride);
    const uint64_t dst_x_base =
        remote_active_base + layout.inbox_payload_off +
        static_cast<uint64_t>(r) * layout.recv_payload_rows_per_src * H;
    const uint64_t dst_sf_base =
        remote_active_base + layout.inbox_sf_off +
        static_cast<uint64_t>(r) * layout.recv_payload_rows_per_src * sf_bytes;
    auto* pref = peer_exp_prefix + peer * (L + 1u);

    const bool fused_row = (H % kMteAlignBytes == 0u) && (sf_bytes % kMteAlignBytes == 0u) &&
                           (stride == H + sf_bytes && stride <= kUbMtePushStageBytes);
    uint32_t k_pack = fused_row ? (kUbMtePushStageBytes / stride) : 1u;
    if (k_pack > kMtePushMaxPackRows) k_pack = kMtePushMaxPackRows;
    if (k_pack == 0u) k_pack = 1u;

    auto* ub_src = reinterpret_cast<__ubuf__ uint32_t*>(ub_base + kUbCopyScratchOff);
    auto* ub_tok = reinterpret_cast<__ubuf__ uint32_t*>(ub_base + kUbMtePushTokOff);
    auto* routes = src_routes + static_cast<uint64_t>(peer) * L * layout.src_slot_cap;
    constexpr uint32_t kTokenEvent = 5u;

    const uint32_t send_shift = expert_send_shift(r, L);
    for (uint32_t chunk_off = 0u; chunk_off < n_rows; chunk_off += kSimtWarpSize) {
        const uint32_t cur_row0 = row0 + chunk_off;
        const uint32_t cur_n = (n_rows - chunk_off < kSimtWarpSize)
                                   ? (n_rows - chunk_off)
                                   : kSimtWarpSize;
        const uint32_t cur_end = cur_row0 + cur_n;

        // An empty position only forces the scattered path. SIMT skips any
        // number of equal prefix ends without a scalar walk or another fence.
        const uint32_t pos_end = pref[send_pos + 1u];
        const bool single = cur_end <= pos_end;
        const bool batched = batch_metadata(run);
        auto* meta = reinterpret_cast<__ubuf__ uint64_t*>(ub_base + kUbMetaOff) +
                     meta_slot * 32u;
        if (single) {
            const uint32_t el = send_pos_to_expert(send_pos, send_shift, L);
            const uint64_t offset = static_cast<uint64_t>(el) * layout.src_slot_cap + cur_row0 - pref[send_pos];
            send_pos = next_send_pos(send_pos, cur_end, pos_end);
            const uint32_t bytes = cur_n * sizeof(SrcRouteEntry);
            copy_gm_to_ub(ub_base + kUbCopyScratchOff, reinterpret_cast<__gm__ uint8_t*>(routes + offset),
                          1u, bytes, bytes, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
            pipe_fence<PIPE_MTE2, PIPE_V>(kTokenEvent);
            asc_vf_call<vf_route_tokens<>>(ub_src, ub_tok, cur_n);
        } else {
            asc_vf_call<vf_route_tokens_scattered<>>(
                dim3(kSimtWarpSize, 1, 1), pref, routes, ub_tok, L, layout.src_slot_cap, cur_row0, cur_n,
                batched ? meta : nullptr, send_shift);
        }
        const bool strides = batched && k_pack == 4u && cur_n > 1u;
        if (strides) asc_vf_call<vf_stride_prefix<>>(dim3(kSimtWarpSize, 1, 1), ub_tok, cur_n);
        pipe_fence<PIPE_V, PIPE_S>(kTokenEvent);
        if (!single) send_pos = ub_tok[kMteNextPos];
        if (batched) {
            if (single) {
                asc_vf_call<vf_pack_route_meta<false>>(ub_src, reinterpret_cast<__ubuf__ uint32_t*>(meta), cur_n, 0u);
                if (!fused_row) pipe_fence<PIPE_V, PIPE_MTE2>(kTokenEvent);  // scratch reuse
            }
            notify<PIPE_V, PIPE_MTE3>(PipeEvent<PIPE_V, PIPE_MTE3>{kTokenEvent});
        }

        if (!fused_row) {
            for (uint32_t i = 0u; i < cur_n; ++i) {
                const uint32_t tok = ub_tok[i];
                mte_copy_bytes(ub_base, run.input_x + static_cast<uint64_t>(tok) * H,
                               dst_x_base + static_cast<uint64_t>(cur_row0 + i) * H, H);
                mte_copy_bytes(ub_base, run.input_x_sf + static_cast<uint64_t>(tok) * sf_bytes,
                               dst_sf_base + static_cast<uint64_t>(cur_row0 + i) * sf_bytes, sf_bytes);
            }
        }

        for (uint32_t i = 0u; fused_row && i < cur_n; ) {
            const uint32_t pack_len = (cur_n - i < k_pack) ? (cur_n - i) : k_pack;
            const uint32_t in_st = ring.acquire();
            auto* ub_st = ub_base + kUbMtePushWindowOff + in_st * kUbMtePushStageBytes;
            auto* ub_sf = ub_st + k_pack * H;
            const uint32_t prefix = strides ? ub_tok[32u + i / 4u] : 0u;
            if (prefix >= 2u) {
                const uint32_t t = ub_tok[i];
                const uint64_t delta = ub_tok[i + 1u] - t;
                asc_copy_gm2ub_align(ub_st, reinterpret_cast<__gm__ uint8_t*>(run.input_x + uint64_t{t} * H),
                                     prefix, H, 0, 0, false, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
                                     delta * H, H);
                asc_copy_gm2ub_align(ub_sf,
                                     reinterpret_cast<__gm__ uint8_t*>(run.input_x_sf + uint64_t{t} * sf_bytes),
                                     prefix, sf_bytes, 0, 0, false, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
                                     delta * sf_bytes, sf_bytes);
            }
            for (uint32_t k = prefix; k < pack_len; ++k) {
                const uint32_t tok = ub_tok[i + k];
                copy_gm_to_ub(
                    ub_st + k * H,
                    reinterpret_cast<__gm__ uint8_t*>(
                        static_cast<uintptr_t>(run.input_x + static_cast<uint64_t>(tok) * H)),
                    1u, H, H, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                copy_gm_to_ub(
                    ub_sf + k * sf_bytes,
                    reinterpret_cast<__gm__ uint8_t*>(
                        static_cast<uintptr_t>(run.input_x_sf + static_cast<uint64_t>(tok) * sf_bytes)),
                    1u, sf_bytes, sf_bytes, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
            }
            ring.handoff(in_st);
            const uint32_t x_bytes = pack_len * H;
            const uint32_t s_bytes = pack_len * sf_bytes;
            copy_ub_to_gm(reinterpret_cast<__gm__ uint8_t*>(
                              static_cast<uintptr_t>(dst_x_base + static_cast<uint64_t>(cur_row0 + i) * H)),
                          ub_st, 1u, x_bytes, x_bytes, asc_store_l2_cache_mode::NOTALLOC_CLEAN);
            copy_ub_to_gm(reinterpret_cast<__gm__ uint8_t*>(
                              static_cast<uintptr_t>(dst_sf_base + static_cast<uint64_t>(cur_row0 + i) * sf_bytes)),
                          ub_sf, 1u, s_bytes, s_bytes, asc_store_l2_cache_mode::NOTALLOC_CLEAN);
            ring.release(in_st);
            i += pack_len;
        }
        if (batched) {
            const uint64_t dst = remote_active_base + layout.inbox_meta_off +
                (uint64_t{r} * L * layout.recv_slot_cap + cur_row0) * sizeof(uint64_t);
            const uint32_t bytes = cur_n * sizeof(uint64_t);
            wait<PIPE_V, PIPE_MTE3>(PipeEvent<PIPE_V, PIPE_MTE3>{kTokenEvent});
            copy_ub_to_gm(reinterpret_cast<__gm__ uint8_t*>(dst), reinterpret_cast<__ubuf__ uint8_t*>(meta),
                          1u, bytes, bytes, asc_store_l2_cache_mode::NOTALLOC_CLEAN);
        }
    }
    if (emit_done_event) notify<PIPE_MTE3, PIPE_S>(PipeEvent<PIPE_MTE3, PIPE_S>{kTxDone});
}

// True multi-stage asynchronous MTE2 || MTE3 UB pipeline copying valid routed rows into
// X1[s, 0..valid-1, :] and SF1[s, 0..valid-1, :].
// Local self-rank rows read local input_x/sf; all remote rows read local d_recv_inbox (pure WRITE/push).
template <
    uint32_t kMaxCoalesceRows = kPullMaxCoalesceRows,
    uint32_t kBufOff = kUbPullXOff,
    uint32_t kStageBytes = kUbMtePushStageBytes,
    typename RingT,
    typename RowArrPtr>
__aicore__ inline uint32_t mte_copy_routed_block_payload(
    RingT& ring, uint32_t m, uint32_t groups,
    __ubuf__ uint8_t* ub_base,
    const RunConfig& run,
    const DispatchPrivateLayout& layout,
    uint32_t slot,
    uint32_t valid,
    RowArrPtr row_src,
    RowArrPtr row_token,
    RowArrPtr row_payload_seq, __ubuf__ const uint32_t* segment_end = nullptr, uint32_t dst_row = 0u,
    bool flat_inbox_seq = false
) {
    const uint32_t H = run.shape.hidden;
    const uint32_t r = run.shape.rank;
    const uint32_t sf_bytes = static_cast<uint32_t>(sf1_row_bytes(H));
    const uint32_t capacity = kStageBytes / (H + sf_bytes);
    const uint32_t k_rows = capacity < kMaxCoalesceRows ? capacity : kMaxCoalesceRows;

    const uint64_t x1_slot_base = run.workspace_base + run.regions.x1.offset + x1_byte_offset(slot, dst_row, 0u, H);
    const uint64_t sf1_slot_base =
        run.workspace_base + run.regions.sf1.offset + sf1_elem_offset(slot, dst_row, 0u, H) * sizeof(int16_t);
    const uint64_t inbox_x_base =
        run.workspace_base + run.regions.d_recv_inbox.offset + layout.inbox_payload_off;
    const uint64_t inbox_sf_base =
        run.workspace_base + run.regions.d_recv_inbox.offset + layout.inbox_sf_off;

    const bool interleaved_inbox = flat_inbox_seq && (kSplit32WqeMode == 1u);
    const bool packed_sfm_inbox = flat_inbox_seq && (kSplit32WqeMode >= 2u);
    const uint32_t row_stride = H + sf_bytes;
    const uint32_t sf_meta_stride = split32_sf_meta_stride_bytes(sf_bytes);

    // Large-H fallback (H > kUbPullXStageBytes): row-by-row copy via mte_copy_bytes.
    if (!capacity || H > kUbPullXStageBytes || sf_bytes > kUbPullSfStageBytes ||
        (interleaved_inbox && ((H % kMteAlignBytes != 0u) || (sf_bytes % kMteAlignBytes != 0u)))) {
        for (; m < valid && groups; ++m, --groups) {
            const uint32_t src = row_src[m];
            const bool from_inbox = (src != r);
            uint64_t src_x = 0u;
            uint64_t src_sf = 0u;
            if (from_inbox) {
                const uint64_t row_idx = flat_inbox_seq
                    ? static_cast<uint64_t>(row_payload_seq[m])
                    : (static_cast<uint64_t>(src) * layout.recv_payload_rows_per_src + row_payload_seq[m]);
                if (interleaved_inbox) {
                    src_x = inbox_x_base + row_idx * row_stride;
                    src_sf = src_x + H;
                } else if (packed_sfm_inbox) {
                    src_x = inbox_x_base + row_idx * H;
                    src_sf = inbox_sf_base + row_idx * sf_meta_stride;
                } else {
                    src_x = inbox_x_base + row_idx * H;
                    src_sf = inbox_sf_base + row_idx * sf_bytes;
                }
            } else {
                src_x = run.input_x + static_cast<uint64_t>(row_token[m]) * H;
                src_sf = run.input_x_sf + static_cast<uint64_t>(row_token[m]) * sf_bytes;
            }
            const auto l2_ld = from_inbox ? asc_load_l2_cache_mode::NOTALLOC_DROP
                                          : asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
            mte_copy_bytes(ub_base, src_x, x1_slot_base + static_cast<uint64_t>(m) * H, H, l2_ld, kWriteThroughShare);
            mte_copy_bytes(ub_base, src_sf, sf1_slot_base + static_cast<uint64_t>(m) * sf_bytes, sf_bytes,
                           l2_ld, kWriteThroughShare);
        }
        return m;
    }

    if (interleaved_inbox) {
        // Option 3-A fast path: 1 contiguous MTE2 (run_len * 5280 B) -> 2 hardware-strided MTE3 writes!
        while (m < valid && groups) {
            --groups;
            const uint32_t pack_len = (valid - m < k_rows) ? (valid - m) : k_rows;
            const uint32_t in_st = ring.acquire();
            auto* ub_st = ub_base + kBufOff + in_st * kStageBytes;

            uint32_t off = 0u;
            while (off < pack_len) {
                const uint32_t cur = m + off;
                const uint32_t src = row_src[cur];
                const bool from_inbox = (src != r);
                const uint32_t max_run = pack_len - off;
                uint32_t run_len = 1u;
                if (from_inbox && segment_end != nullptr) {
                    const uint32_t end = segment_end[cur] < valid ? segment_end[cur] : valid;
                    run_len = (end - cur < max_run) ? (end - cur) : max_run;
                } else {
                    while (run_len < max_run && row_src[cur + run_len] == src) {
                        if (from_inbox ? row_payload_seq[cur + run_len] != row_payload_seq[cur] + run_len
                                       : row_token[cur + run_len] != row_token[cur] + run_len) break;
                        ++run_len;
                    }
                }
                if (from_inbox) {
                    const uint64_t row0_idx = static_cast<uint64_t>(row_payload_seq[cur]);
                    const uint32_t bytes = run_len * row_stride;
                    copy_gm_to_ub(ub_st + uint64_t{off} * row_stride,
                                  reinterpret_cast<__gm__ uint8_t*>(
                                      static_cast<uintptr_t>(inbox_x_base + row0_idx * row_stride)),
                                  1u, bytes, bytes, asc_load_l2_cache_mode::NOTALLOC_DROP);
                } else {
                    for (uint32_t k = 0u; k < run_len; ++k) {
                        const uint32_t tok = row_token[cur + k];
                        auto* dst_row_ub = ub_st + uint64_t{off + k} * row_stride;
                        copy_gm_to_ub(dst_row_ub,
                                      reinterpret_cast<__gm__ uint8_t*>(
                                          static_cast<uintptr_t>(run.input_x + uint64_t{tok} * H)),
                                      1u, H, H, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                        copy_gm_to_ub(dst_row_ub + H,
                                      reinterpret_cast<__gm__ uint8_t*>(
                                          static_cast<uintptr_t>(run.input_x_sf + uint64_t{tok} * sf_bytes)),
                                      1u, sf_bytes, sf_bytes, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                    }
                }
                off += run_len;
            }
            ring.handoff(in_st);
            asc_copy_ub2gm_align(
                reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(x1_slot_base + uint64_t{m} * H)),
                ub_st, pack_len, H, kWriteThroughShare, H, row_stride);
            asc_copy_ub2gm_align(
                reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(sf1_slot_base + uint64_t{m} * sf_bytes)),
                ub_st + H, pack_len, sf_bytes, kWriteThroughShare, sf_bytes, row_stride);
            ring.release(in_st);
            m += pack_len;
        }
        return m;
    }

    const bool sf_aligned = (sf_bytes % kMteAlignBytes == 0u);
    const uint32_t eff_k_rows = sf_aligned ? k_rows : 1u;
    while (m < valid && groups) {
        --groups;
        const uint32_t pack_len = (valid - m < eff_k_rows) ? (valid - m) : eff_k_rows;
        const uint32_t in_st = ring.acquire();
        auto* ub_x = ub_base + kBufOff + in_st * kStageBytes;
        auto* ub_sf = ub_x + k_rows * H;

        uint32_t off = 0u;
        while (off < pack_len) {
            const uint32_t cur = m + off;
            const uint32_t src = row_src[cur];
            const bool from_inbox = (src != r);
            const uint32_t max_run = pack_len - off;
            uint32_t run_len = 1u;
            if (from_inbox && segment_end != nullptr) {
                const uint32_t end = segment_end[cur] < valid ? segment_end[cur] : valid;
                run_len = (end - cur < max_run) ? (end - cur) : max_run;
            } else {
                while (run_len < max_run && row_src[cur + run_len] == src) {
                    if (from_inbox ? row_payload_seq[cur + run_len] != row_payload_seq[cur] + run_len
                                   : row_token[cur + run_len] != row_token[cur] + run_len) break;
                    ++run_len;
                }
            }
            const auto l2_ld = from_inbox ? asc_load_l2_cache_mode::NOTALLOC_DROP
                                          : asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
            uint64_t src_x0 = 0u;
            uint64_t src_sf0 = 0u;
            if (from_inbox) {
                const uint64_t row0_idx = flat_inbox_seq
                    ? static_cast<uint64_t>(row_payload_seq[cur])
                    : (static_cast<uint64_t>(src) * layout.recv_payload_rows_per_src + row_payload_seq[cur]);
                src_x0 = inbox_x_base + row0_idx * H;
                src_sf0 = inbox_sf_base + row0_idx * (packed_sfm_inbox ? sf_meta_stride : sf_bytes);
            } else {
                src_x0 = run.input_x + static_cast<uint64_t>(row_token[cur]) * H;
                src_sf0 = run.input_x_sf + static_cast<uint64_t>(row_token[cur]) * sf_bytes;
            }
            copy_gm_to_ub(ub_x + uint64_t{off} * H,
                          reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(src_x0)),
                          1u, run_len * H, run_len * H, l2_ld);
            if (from_inbox && packed_sfm_inbox) {
                // Hardware-strided 2D MTE2 strips the 32B Meta+pad tail directly into contiguous ub_sf!
                asc_copy_gm2ub_align(ub_sf + uint64_t{off} * sf_bytes,
                                     reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(src_sf0)),
                                     run_len, sf_bytes, 0, 0, false, l2_ld, sf_meta_stride, sf_bytes);
            } else {
                copy_gm_to_ub(ub_sf + uint64_t{off} * sf_bytes,
                              reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(src_sf0)),
                              1u, run_len * sf_bytes, run_len * sf_bytes, l2_ld);
            }
            off += run_len;
        }
        ring.handoff(in_st);
        const uint32_t x_bytes = pack_len * H;
        const uint32_t scale_bytes = pack_len * sf_bytes;
        const auto x1_store_mode = ((run.reserved & 524288u) != 0u)
            ? asc_store_l2_cache_mode::NOTALLOC_CLEAN
            : kWriteThroughShare;
        copy_ub_to_gm(reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(x1_slot_base + uint64_t{m} * H)),
                      ub_x, 1u, x_bytes, x_bytes, x1_store_mode);
        copy_ub_to_gm(reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(sf1_slot_base + uint64_t{m} * sf_bytes)),
                      ub_sf, 1u, scale_bytes, scale_bytes, x1_store_mode);
        ring.release(in_st);
        m += pack_len;
    }
    return m;
}

// Optional zero-copy X1 fast path (--gmm-opt bit 22 = kFlagGmmZeroCopyX1):
// Coalesces row_src/row_token/row_payload_seq[0..valid-1] into <= kMaxZeroCopyX1Segs
// contiguous runs in d_recv_inbox / input_x. On hit, writes the segment table into
// BlockSlot and copies ONLY SF1 (~20 KiB/block) into regions.sf1, eliminating the
// 640 KiB X1 pack copy & HBM write. Returns false (clearing x1_seg_count = 0) when
// disabled or when > kMaxZeroCopyX1Segs segments exist, falling back cleanly to X1 copy.
template <typename RingT, typename RowArrPtr>
__aicore__ inline bool mte_try_zero_copy_x1_and_copy_sf1(
    RingT& ring,
    __ubuf__ uint8_t* ub_base,
    const RunConfig& run,
    const DispatchPrivateLayout& layout,
    uint32_t slot,
    uint32_t valid,
    RowArrPtr row_src,
    RowArrPtr row_token,
    RowArrPtr row_payload_seq,
    bool flat_inbox_seq = false
) {
    if ((run.reserved & kFlagGmmZeroCopyX1) == 0u) return false;

    __gm__ BlockSlot* bslot = block_slot_ptr(run.workspace_base, run.regions, slot);
    const uint32_t H = run.shape.hidden;
    const uint32_t sf_bytes = (H / kMxSfDivisor) * static_cast<uint32_t>(sizeof(int16_t));
    const bool interleaved_inbox = flat_inbox_seq && (kSplit32WqeMode == 1u);
    const bool packed_sfm_inbox = flat_inbox_seq && (kSplit32WqeMode >= 2u);
    const uint32_t inbox_row_stride = interleaved_inbox ? (H + sf_bytes) : H;

    if (valid == 0u || valid > kBlockM ||
        (inbox_row_stride % kMteAlignBytes) != 0u ||
        (sf_bytes % kMteAlignBytes) != 0u) {
        DeviceMemOps::store32(&bslot->x1_seg_count, 0u);
        return false;
    }

    const uint64_t inbox_x_base =
        run.workspace_base + run.regions.d_recv_inbox.offset + layout.inbox_payload_off;
    const uint64_t inbox_sf_base = interleaved_inbox
        ? (inbox_x_base + H)
        : (run.workspace_base + run.regions.d_recv_inbox.offset + layout.inbox_sf_off);
    const uint32_t inbox_sf_stride = interleaved_inbox
        ? inbox_row_stride
        : (packed_sfm_inbox ? split32_sf_meta_stride_bytes(sf_bytes) : sf_bytes);
    const bool strided_inbox_sf = interleaved_inbox || packed_sfm_inbox;

    const uint32_t r = run.shape.rank;
    uint64_t segs[kMaxZeroCopyX1Segs];
    uint32_t nseg = 0u;
    uint32_t cur = 0u;
    while (cur < valid) {
        if (nseg >= kMaxZeroCopyX1Segs) {
            DeviceMemOps::store32(&bslot->x1_seg_count, 0u);
            return false;
        }
        const uint32_t src = row_src[cur];
        const bool from_inbox = (src != r);
        uint32_t run_len = 1u;
        if (from_inbox) {
            const uint32_t seq0 = row_payload_seq[cur];
            while (cur + run_len < valid &&
                   row_src[cur + run_len] == src &&
                   row_payload_seq[cur + run_len] == seq0 + run_len) {
                ++run_len;
            }
            const uint64_t row0_u64 = flat_inbox_seq
                ? static_cast<uint64_t>(seq0)
                : (static_cast<uint64_t>(src) * layout.recv_payload_rows_per_src + seq0);
            if (row0_u64 > 0xffffffffull) {
                DeviceMemOps::store32(&bslot->x1_seg_count, 0u);
                return false;
            }
            segs[nseg] = pack_x1_seg_desc(static_cast<uint32_t>(row0_u64), cur, run_len, true);
        } else {
            const uint32_t tok0 = row_token[cur];
            while (cur + run_len < valid &&
                   row_src[cur + run_len] == src &&
                   row_token[cur + run_len] == tok0 + run_len) {
                ++run_len;
            }
            segs[nseg] = pack_x1_seg_desc(tok0, cur, run_len, false);
        }
        ++nseg;
        cur += run_len;
    }

    DeviceMemOps::store64(&bslot->x1_inbox_base, inbox_x_base);
    DeviceMemOps::store32(&bslot->x1_inbox_row_stride, inbox_row_stride);
    for (uint32_t i = 0u; i < nseg; ++i) {
        DeviceMemOps::store64(&bslot->x1_segs[i], segs[i]);
    }
    DeviceMemOps::store32(&bslot->x1_seg_count, nseg);

    // Copy only SF1 (valid * sf_bytes, e.g. 20 KiB/block) into regions.sf1.
    const uint64_t sf1_slot_base =
        run.workspace_base + run.regions.sf1.offset + sf1_elem_offset(slot, 0u, 0u, H) * sizeof(int16_t);
    const auto sf1_store_mode = ((run.reserved & 524288u) != 0u)
        ? asc_store_l2_cache_mode::NOTALLOC_CLEAN
        : kWriteThroughShare;

    const uint32_t stage_rows = kUbMtePushStageBytes / sf_bytes;
    if (stage_rows == 0u) {
        for (uint32_t si = 0u; si < nseg; ++si) {
            const uint32_t row0 = x1_seg_row0(segs[si]);
            const uint32_t dst_m = x1_seg_dst_m(segs[si]);
            const uint32_t len = x1_seg_len(segs[si]);
            const bool from_inbox = x1_seg_from_inbox(segs[si]);
            const auto l2_ld = from_inbox ? asc_load_l2_cache_mode::NOTALLOC_DROP
                                          : asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
            for (uint32_t k = 0u; k < len; ++k) {
                const uint64_t src_sf = from_inbox
                    ? (inbox_sf_base + static_cast<uint64_t>(row0 + k) * inbox_sf_stride)
                    : (run.input_x_sf + static_cast<uint64_t>(row0 + k) * sf_bytes);
                mte_copy_bytes(ub_base, src_sf,
                               sf1_slot_base + static_cast<uint64_t>(dst_m + k) * sf_bytes,
                               sf_bytes, l2_ld, sf1_store_mode);
            }
        }
        return true;
    }

    uint32_t si = 0u;
    uint32_t seg_off = 0u;
    uint32_t m = 0u;
    while (m < valid) {
        const uint32_t pack_len = (valid - m < stage_rows) ? (valid - m) : stage_rows;
        const uint32_t in_st = ring.acquire();
        auto* ub_sf = ub_base + kUbPullXOff + in_st * kUbMtePushStageBytes;

        uint32_t filled = 0u;
        while (filled < pack_len) {
            const uint32_t row0 = x1_seg_row0(segs[si]);
            const uint32_t len = x1_seg_len(segs[si]);
            const bool from_inbox = x1_seg_from_inbox(segs[si]);
            const uint32_t avail = len - seg_off;
            const uint32_t take = (pack_len - filled < avail) ? (pack_len - filled) : avail;
            const auto l2_ld = from_inbox ? asc_load_l2_cache_mode::NOTALLOC_DROP
                                          : asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
            const uint64_t src_sf0 = from_inbox
                ? (inbox_sf_base + static_cast<uint64_t>(row0 + seg_off) * inbox_sf_stride)
                : (run.input_x_sf + static_cast<uint64_t>(row0 + seg_off) * sf_bytes);
            if (from_inbox && strided_inbox_sf) {
                asc_copy_gm2ub_align(
                    ub_sf + static_cast<uint64_t>(filled) * sf_bytes,
                    reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(src_sf0)),
                    take, sf_bytes, 0, 0, false, l2_ld, inbox_sf_stride, sf_bytes);
            } else {
                copy_gm_to_ub(
                    ub_sf + static_cast<uint64_t>(filled) * sf_bytes,
                    reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(src_sf0)),
                    1u, take * sf_bytes, take * sf_bytes, l2_ld);
            }
            filled += take;
            seg_off += take;
            if (seg_off == len) {
                ++si;
                seg_off = 0u;
            }
        }

        ring.handoff(in_st);
        const uint32_t scale_bytes = pack_len * sf_bytes;
        copy_ub_to_gm(
            reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(sf1_slot_base + uint64_t{m} * sf_bytes)),
            ub_sf, 1u, scale_bytes, scale_bytes, sf1_store_mode);
        ring.release(in_st);
        m += pack_len;
    }
    pipe_fence<PIPE_MTE3, PIPE_S>(kRxDone);
    return true;
}

// -----------------------------------------------------------------------------
// Optional TileXR UDMA SQ/CQ queue manager (single owner worker per physical QP)
// -----------------------------------------------------------------------------

#if DG_DISPATCH_HAS_TILEXR_UDMA

__aicore__ inline bool completion_span(
    uint32_t tail, uint32_t committed, uint32_t entry_idx, uint32_t depth, uint32_t& delta
) {
    const uint32_t inflight = committed - tail;
    if (depth == 0u || inflight == 0u || inflight > depth) return false;
    const uint32_t entry_mod = entry_idx % depth;
    const uint32_t tail_mod = tail % depth;
    const uint32_t dist = (entry_mod >= tail_mod) ? (entry_mod - tail_mod) : (depth - tail_mod + entry_mod);
    delta = dist + 1u;
    return delta <= inflight;
}

struct DispatchQueue {
    static constexpr uint32_t kBatch = kUbWqeQueueSqes;
    static constexpr uint32_t kWqeBytes = kWqeBbBytes;
    static constexpr uint32_t kEvFastWqeBase = 6u;

    __gm__ TileXR::UDMAInfo* info = nullptr;
    __gm__ TileXR::UDMAWQCtx* sq = nullptr;
    __gm__ TileXR::UDMACQCtx* cq = nullptr;
    __ubuf__ uint8_t* scratch = nullptr;
    uint64_t peer_cache_gm = 0u;
    uint64_t local_token_hi = 0u;
    uint64_t sq_buf_addr = 0u, sq_head_addr = 0u, sq_wqe_cnt_addr = 0u;
    bool has_fast_cache = false;
    uint32_t head = 0u, committed = 0u, tail = 0u, cq_tail = 0u, posted_cq = 0u, staged = 0u, last_cqe_head = 0u;
    uint32_t error = 0u, qp = 0u, domain = 0u, device = 0u, physical_sq = 0u, physical_cq = 0u;

    __aicore__ DispatchQueue() = default;
    __aicore__ explicit DispatchQueue(__ubuf__ uint8_t* ub_scratch)
        : scratch(ub_scratch) {}

    __aicore__ bool is_bound() const { return sq != nullptr; }
    __aicore__ bool matches(const CommChannelDesc& desc) const {
        return sq != nullptr &&
               domain == desc.domain_id && device == desc.device_id &&
               physical_sq == desc.physical_sq_id && physical_cq == desc.physical_cq_id;
    }

    __aicore__ uint32_t sq_depth() const {
        return sq != nullptr ? TileXR::TILEXR_UDMA_SQ_BB_COUNT : 0u;
    }
    __aicore__ uint32_t free_sq_bbs() const {
        if (sq == nullptr || TileXR::TILEXR_UDMA_SQ_BB_COUNT <= 2u) return 0u;
        const uint32_t inflight = head - tail;
        return (inflight + 2u < TileXR::TILEXR_UDMA_SQ_BB_COUNT)
                   ? (TileXR::TILEXR_UDMA_SQ_BB_COUNT - 2u - inflight)
                   : 0u;
    }
    __aicore__ uint32_t free_cq_slots() const {
        if (cq == nullptr || TileXR::TILEXR_UDMA_CQ_DEPTH <= 2u) return 0u;
        const uint32_t inflight = posted_cq - cq_tail;
        return (inflight + 2u < TileXR::TILEXR_UDMA_CQ_DEPTH)
                   ? (TileXR::TILEXR_UDMA_CQ_DEPTH - 2u - inflight)
                   : 0u;
    }

    __aicore__ bool bind(const CommChannelDesc& desc, bool allow_fast_wqe = false) {
        if (sq != nullptr) {
            if (domain != desc.domain_id || device != desc.device_id ||
                physical_sq != desc.physical_sq_id || physical_cq != desc.physical_cq_id) {
                error = TileXR::TILEXR_UDMA_STATUS_INVALID;
            }
            return error == 0u;
        }
        if (desc.channel_handle == 0u) { error = TileXR::TILEXR_UDMA_STATUS_INVALID; return false; }

        // Fast compact path: read pre-packed 128 B DispatchTileXRChannel (2 contiguous cache lines)
        // purely on PIPE_S so we eliminate all 6 dependent pointer chases (info -> sq -> cq)
        // WITHOUT issuing PIPE_MTE2 / pipe_fence<PIPE_MTE2, PIPE_S> that would stall behind
        // scan_tiles()'s multi-tile double-buffered MTE2 pipeline at BS >= 1024.
        if (allow_fast_wqe) {
            auto* fch = reinterpret_cast<__gm__ const DispatchTileXRChannel*>(
                static_cast<uintptr_t>(desc.channel_handle));
            if (fch->magic == kDispatchTileXRCompactMagic) {
                const uint64_t f_info = fch->info;
                const uint32_t f_qp = fch->qp;
                const uint64_t f_pc = fch->peer_cache;
                const uint64_t f_sq = fch->sq_ctx;
                const uint64_t f_cq = fch->cq_ctx;
                const uint64_t f_sbuf = fch->sq_buf_addr;
                const uint64_t f_shead = fch->sq_head_addr;
                const uint64_t f_stail = fch->sq_tail_addr;
                const uint64_t f_swqe = fch->sq_wqe_cnt_addr;
                const uint64_t f_cbuf = fch->cq_buf_addr;
                const uint64_t f_ctail = fch->cq_tail_addr;
                const uint64_t f_tok = fch->local_token_hi;
                const uint32_t f_sdep = fch->sq_depth;
                const uint32_t f_cdep = fch->cq_depth;
                if (f_info != 0u && f_sq != 0u && f_cq != 0u &&
                    f_sbuf != 0u && f_shead != 0u && f_stail != 0u &&
                    f_swqe != 0u && f_cbuf != 0u && f_ctail != 0u &&
                    f_sdep == TileXR::TILEXR_UDMA_SQ_BB_COUNT &&
                    (desc.queue_depth == 0xffffffffu || f_sdep == desc.queue_depth) &&
                    f_cdep == TileXR::TILEXR_UDMA_CQ_DEPTH) {
                    info = reinterpret_cast<__gm__ TileXR::UDMAInfo*>(static_cast<uintptr_t>(f_info));
                    qp = f_qp;
                    sq = reinterpret_cast<__gm__ TileXR::UDMAWQCtx*>(static_cast<uintptr_t>(f_sq));
                    cq = reinterpret_cast<__gm__ TileXR::UDMACQCtx*>(static_cast<uintptr_t>(f_cq));
                    sq_buf_addr = f_sbuf;
                    sq_head_addr = f_shead;
                    sq_wqe_cnt_addr = f_swqe;
                    local_token_hi = f_tok;
                    if (f_pc != 0u) {
                        peer_cache_gm = f_pc;
                        has_fast_cache = true;
                    }
                    TileXR::UDMADeviceQueueState mem;
                    head = committed = last_cqe_head = mem.Load(f_shead);
                    tail = mem.Load(f_stail);
                    cq_tail = posted_cq = mem.Load(f_ctail);
                    if (head != tail) { error = TileXR::TILEXR_UDMA_STATUS_INVALID; return false; }
                    domain = desc.domain_id;
                    device = desc.device_id;
                    physical_sq = desc.physical_sq_id;
                    physical_cq = desc.physical_cq_id;
                    return true;
                }
            }
        }

        auto* channel = reinterpret_cast<__gm__ tilexr::TileXRChannel*>(static_cast<uintptr_t>(desc.channel_handle));
        info = reinterpret_cast<__gm__ TileXR::UDMAInfo*>(static_cast<uintptr_t>(channel->info));
        qp = channel->qp;
        if (info == nullptr || qp >= info->qpNum) { error = TileXR::TILEXR_UDMA_STATUS_INVALID; return false; }
        sq = TileXR::UDMAGetWQCtx(info, desc.peer_rank, qp);
        cq = TileXR::UDMAGetSCQCtx(info, desc.peer_rank, qp);
        if (!sq->bufAddr || !sq->headAddr || !sq->tailAddr || !sq->dbAddr || !sq->wqeCntAddr ||
            sq->depth != TileXR::TILEXR_UDMA_SQ_BB_COUNT ||
            (desc.queue_depth != 0xffffffffu && sq->depth != desc.queue_depth) ||
            sq->baseBkShift != 6u || !cq->bufAddr || !cq->tailAddr || !cq->dbAddr ||
            cq->depth != TileXR::TILEXR_UDMA_CQ_DEPTH || cq->baseBkShift >= 32u ||
            (1u << cq->baseBkShift) < sizeof(TileXR::UDMACqeCtx)) {
            error = TileXR::TILEXR_UDMA_STATUS_INVALID;
            return false;
        }
        sq_buf_addr = sq->bufAddr;
        sq_head_addr = sq->headAddr;
        sq_wqe_cnt_addr = sq->wqeCntAddr;
        TileXR::UDMADeviceQueueState mem;
        head = committed = last_cqe_head = mem.Load(sq_head_addr);
        tail = mem.Load(sq->tailAddr);
        cq_tail = posted_cq = mem.Load(cq->tailAddr);
        if (head != tail) { error = TileXR::TILEXR_UDMA_STATUS_INVALID; return false; }
        local_token_hi = static_cast<uint64_t>(sq->localTokenId) << 32u;
        if (allow_fast_wqe) {
            auto* fch = reinterpret_cast<__gm__ DispatchTileXRChannel*>(static_cast<uintptr_t>(desc.channel_handle));
            const uint64_t magic = asc_load_dev(&fch->magic);
            if (magic == kDispatchTileXRFastMagic || magic == kDispatchTileXRCompactMagic) {
                const uint64_t pc = asc_load_dev(&fch->peer_cache);
                if (pc != 0u) {
                    peer_cache_gm = pc;
                    has_fast_cache = true;
                }
            }
        }
        domain = desc.domain_id;
        device = desc.device_id;
        physical_sq = desc.physical_sq_id;
        physical_cq = desc.physical_cq_id;
        return true;
    }

    __aicore__ void load_peer_cache_to_ub(__ubuf__ DispatchTileXRPeerCacheEntry* ub_cache, uint32_t num_ranks) const {
        if (!has_fast_cache || peer_cache_gm == 0u || num_ranks == 0u) return;
        const uint32_t bytes = num_ranks * static_cast<uint32_t>(sizeof(DispatchTileXRPeerCacheEntry));
        copy_gm_to_ub(reinterpret_cast<__ubuf__ uint8_t*>(ub_cache),
                      reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(peer_cache_gm)),
                      1u, bytes, bytes, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
        pipe_fence<PIPE_MTE2, PIPE_V>(2u);
    }

    __aicore__ void flush_fast_wqe_bbs(
        __ubuf__ uint8_t* fast_scratch, uint32_t buf_idx, uint32_t bb_count,
        uint32_t new_completions
    ) {
        const PipeEvent<PIPE_MTE3, PIPE_S> ev_done{kEvFastWqeBase + buf_idx};
        constexpr uint32_t kSqDepth = TileXR::TILEXR_UDMA_SQ_BB_COUNT;
        const uint32_t start = head & (kSqDepth - 1u);
        const uint32_t first = (bb_count < (kSqDepth - start)) ? bb_count : (kSqDepth - start);
        asc_copy_ub2gm_align(
            reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(sq_buf_addr + uint64_t{start} * kWqeBytes)),
            fast_scratch, 1u, first * kWqeBytes, kWriteThroughShare, first * kWqeBytes, first * kWqeBytes);
        if (first != bb_count) {
            const uint32_t bytes = (bb_count - first) * kWqeBytes;
            asc_copy_ub2gm_align(
                reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(sq_buf_addr)),
                fast_scratch + first * kWqeBytes, 1u, bytes, kWriteThroughShare, bytes, bytes);
        }
        notify<PIPE_MTE3, PIPE_S>(ev_done);
        head += bb_count;
        posted_cq += new_completions;
        if (new_completions > 0u) last_cqe_head = head;
    }

    __aicore__ bool has_unsignaled() const { return sq != nullptr && head != last_cqe_head; }

    __aicore__ void flush_cqe_nop(__ubuf__ uint8_t* nop_scratch, uint32_t buf_idx) {
        if (error != 0u || sq == nullptr || head == last_cqe_head) return;
        TileXR::UDMAClearWqeScratch(nop_scratch, kWqeBytes);
        auto* sqe = reinterpret_cast<__ubuf__ TileXR::UDMASqeCtx*>(nop_scratch);
        sqe->sqeBbIdx = head & (TileXR::TILEXR_UDMA_SQ_BB_COUNT - 1u);
        sqe->opcode = 0x11u;  // UDMA_OPCODE_NOP
        sqe->flag = TileXR::TILEXR_UDMA_SQE_FLAG_COMPLETION | 0x0du;  // hardware-validated fencing NOP CQE
        sqe->owner = ((head & TileXR::TILEXR_UDMA_SQ_BB_COUNT) == 0u) ? 1u : 0u;
        asc_sync_data_barrier(DSB_UB);
        pipe_fence<PIPE_S, PIPE_MTE3>(5u);
        flush_fast_wqe_bbs(nop_scratch, buf_idx, 1u, 1u);
        commit_fast_wqes(buf_idx);
    }

    // Only one reservation per AIV is outstanding. Retire it before reusing any
    // range, peer cache or scratch, even when the next reservation targets another SQ.
    __aicore__ void commit_fast_wqes(uint32_t buf_idx) {
        wait<PIPE_MTE3, PIPE_S>(PipeEvent<PIPE_MTE3, PIPE_S>{kEvFastWqeBase + buf_idx});
        asc_sync_data_barrier(DSB_DDR);
        TileXR::UDMADeviceQueueState mem;
        mem.Store(sq_head_addr, head);
        mem.Store(sq_wqe_cnt_addr, posted_cq);
        TileXR::UDMARingDoorbell(head, sq);
        committed = head;
    }

    // UB/URMA JFS SQE flag bits (matches urma_jfs_wr_flag_t: bit[1:0]=place_order, bit[2]=comp_order,
    // bit[3]=fence, bit[5]=complete_enable):
    static constexpr uint32_t kRelaxOrderFlags = 0x01u;                              // 0x01: RO
    static constexpr uint32_t kStrongOrderFlags =
        TileXR::TILEXR_UDMA_SQE_FLAG_STRONG_ORDER;                                   // 0x02: SO
    static constexpr uint32_t kCompletionFlags =
        TileXR::TILEXR_UDMA_SQE_FLAG_COMPLETION;                                     // 0x20: COMPLETION
    static constexpr uint32_t kRelaxCompletionFlags =
        TileXR::TILEXR_UDMA_SQE_FLAG_COMPLETION | kRelaxOrderFlags;                  // 0x21: RO | COMPLETION
    static constexpr uint32_t kStrongCompletionFlags =
        TileXR::TILEXR_UDMA_SQE_FLAG_ORDERED_COMPLETION;                             // 0x22: SO | COMPLETION
    static constexpr uint32_t kOrderedFlags =
        TileXR::TILEXR_UDMA_SQE_FLAG_STRONG_ORDER | 0x04u | 0x08u;
    static constexpr uint32_t kOrderedCompletionFlags =
        kOrderedFlags | TileXR::TILEXR_UDMA_SQE_FLAG_COMPLETION;

    __aicore__ void flush() {
        if (error != 0u) return;
        if (staged == 0u) return;
        auto* last = reinterpret_cast<__ubuf__ TileXR::UDMASqeCtx*>(scratch + (staged - 1u) * kWqeBytes);
        last->flag = TileXR::TILEXR_UDMA_SQE_FLAG_ORDERED_COMPLETION;
        asc_sync_data_barrier(DSB_UB);
        pipe_fence<PIPE_S, PIPE_MTE3>(6u);
        const uint32_t start = committed % sq->depth;
        const uint32_t first = staged < (sq->depth - start) ? staged : (sq->depth - start);
        asc_copy_ub2gm_align(
            reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(sq->bufAddr + uint64_t{start} * kWqeBytes)),
            scratch, 1u, first * kWqeBytes, kWriteThroughShare, first * kWqeBytes, first * kWqeBytes);
        if (first != staged) {
            const uint32_t bytes = (staged - first) * kWqeBytes;
            asc_copy_ub2gm_align(
                reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(sq->bufAddr)),
                scratch + first * kWqeBytes, 1u, bytes, kWriteThroughShare, bytes, bytes);
        }
        pipe_fence<PIPE_MTE3, PIPE_S>(6u);
        asc_sync_data_barrier(DSB_DDR);
        TileXR::UDMADeviceQueueState mem;
        mem.Store(sq->headAddr, head);
        mem.Store(sq->wqeCntAddr, ++posted_cq);
        TileXR::UDMARingDoorbell(head, sq);
        committed = head;
        last_cqe_head = head;
        staged = 0u;
    }

    __aicore__ bool write(const CommChannelDesc& desc, uint64_t src, uint64_t dst, uint32_t bytes) {
        if (error != 0u || !bind(desc)) return false;
        if (staged == kBatch) flush();
        if (head - tail >= sq->depth - 1u || posted_cq - cq_tail >= cq->depth - 1u) {
            flush();
            return false;
        }
        auto* channel = reinterpret_cast<__gm__ tilexr::TileXRChannel*>(static_cast<uintptr_t>(desc.channel_handle));
        if (channel->info != reinterpret_cast<uint64_t>(info) || channel->qp != qp ||
            channel->peer != desc.peer_rank) {
            error = TileXR::TILEXR_UDMA_STATUS_INVALID;
            return false;
        }
        auto* wqe = scratch + staged * kWqeBytes;
        TileXR::UDMAClearWqeScratch(wqe, kWqeBytes);
        TileXR::UDMAFillSqeCtx<TileXR::UDMAOpcode::WRITE>(
            reinterpret_cast<__ubuf__ TileXR::UDMASqeCtx*>(wqe),
            reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(dst)),
            TileXR::UDMAGetRemoteMemInfo(info, desc.peer_rank, qp), head, 0u);
        TileXR::UDMAFillSgeCtx(
            reinterpret_cast<__ubuf__ TileXR::UDMASgeCtx*>(wqe + sizeof(TileXR::UDMASqeCtx)),
            bytes, reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(src)), sq->localTokenId);
        ++head;
        ++staged;
        return true;
    }

    __aicore__ void poll() {
        if (sq == nullptr || error != 0u || tail == committed) return;
        uint32_t polled = 0u;
        while (tail != committed) {
            auto* entry = reinterpret_cast<__gm__ TileXR::UDMACqeCtx*>(
                static_cast<uintptr_t>(cq->bufAddr + uint64_t{1u << cq->baseBkShift} * (cq_tail % cq->depth)));
            TileXR::UDMACleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(entry), sizeof(*entry));
            const bool prev_owner = ((cq_tail / cq->depth) & 1u) != 0u;
            if ((entry->owner != 0u) == prev_owner) break;
            if (entry->status != 0u || entry->substatus != 0u) {
                error = (static_cast<uint32_t>(entry->status) << 8u) | entry->substatus;
                break;
            }
            uint32_t delta = 0u;
            if (!completion_span(tail, committed, entry->entryIdx, sq->depth, delta) || posted_cq == cq_tail) {
                error = TileXR::TILEXR_UDMA_STATUS_INVALID;
                break;
            }
            tail += delta;
            ++cq_tail;
            ++polled;
        }
        if (polled > 0u) {
            TileXR::UDMAPollCQUpdateInfo(cq_tail, tail, cq, sq);
            asc_sync_data_barrier(DSB_DDR);
        }
    }

    __aicore__ bool drained() const { return error == 0u && staged == 0u && tail == head; }
};

#else  // !DG_DISPATCH_HAS_TILEXR_UDMA

struct DispatchQueue {
    uint32_t error = 0u;
    uint32_t head = 0u;
    uint64_t local_token_hi = 0u;
    bool has_fast_cache = false;
    static constexpr uint32_t kRelaxOrderFlags = 0u;
    static constexpr uint32_t kStrongOrderFlags = 0u;
    static constexpr uint32_t kCompletionFlags = 0u;
    static constexpr uint32_t kRelaxCompletionFlags = 0u;
    static constexpr uint32_t kStrongCompletionFlags = 0u;
    static constexpr uint32_t kOrderedFlags = 0u;
    static constexpr uint32_t kOrderedCompletionFlags = 0u;
    __aicore__ DispatchQueue() = default;
    __aicore__ explicit DispatchQueue(__ubuf__ uint8_t*) {}
    __aicore__ bool is_bound() const { return false; }
    __aicore__ bool matches(const CommChannelDesc&) const { return false; }
    __aicore__ uint32_t sq_depth() const { return 0u; }
    __aicore__ uint32_t free_sq_bbs() const { return 0u; }
    __aicore__ uint32_t free_cq_slots() const { return 0u; }
    __aicore__ bool bind(const CommChannelDesc&, bool = false) { error = 1u; return false; }
    __aicore__ bool write(const CommChannelDesc&, uint64_t, uint64_t, uint32_t) {
        error = 1u;
        return false;
    }
    __aicore__ void flush() {}
    __aicore__ bool has_unsignaled() const { return false; }
    __aicore__ void flush_cqe_nop(__ubuf__ uint8_t*, uint32_t) {}
    __aicore__ void poll() {}
    __aicore__ bool drained() const { return error == 0u; }
};

#endif  // DG_DISPATCH_HAS_TILEXR_UDMA

}  // namespace deep_gemm::megamoe_pooled::dispatch

#endif  // __CCE__
