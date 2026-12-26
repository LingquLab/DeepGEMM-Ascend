#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// MegaMoE v2 Dispatch module configuration, private GM layout computation,
// wire metadata packing, and Host startup validation (MM-001..MM-016).

#include <cstddef>
#include <cstdint>

#include <deep_gemm/megamoe_pooled/common.hpp>
#include <deep_gemm/megamoe_pooled/dispatch/trace.hpp>

#ifndef __CCE__
#include <cstring>
#include <stdexcept>
#endif

namespace deep_gemm::megamoe_pooled::dispatch {

// -----------------------------------------------------------------------------
// Dispatch-internal constants & RunConfig::flags bits
// -----------------------------------------------------------------------------

// Optional RunConfig::flags bit 0: allocate dense unique return_id in [0, P*Tmax)
// instead of default p * Tmax + t, and transmit explicit 16 B wire metadata.
inline constexpr uint32_t kFlagCompactReturnId = 1u << 0;

// Optional RunConfig::flags bit 1: reserve & activate in-workspace Dispatch cycle trace
// at the tail of d_send_staging (zero overhead when bit is 0 or compile-time disabled).
inline constexpr uint32_t kFlagEnableTrace = 1u << 1;

// Optional RunConfig::flags bit 2: CommChannelDesc::channel_handle points to a 48 B
// DispatchTileXRChannel carrying a pre-packed peer_cache for SIMT 2-Row/4-SGE Fast-WQE.
inline constexpr uint32_t kFlagTileXRFastWqe = 1u << 2;

// Optional RunConfig::flags bit 3: URMA channels have UBMEM peer-mem accessible via
// the peer's kAbortControl(kD) remote_reg_base, allowing SIMT asc_stcg Stage 1+2a
// metadata/counts while payload uses URMA Fast-WQE (matches 391685e).
inline constexpr uint32_t kFlagUrmaPeerMemMeta = 1u << 3;

// All ranks must agree. Count advertises intervals only, Ready covers data AND metadata.
inline constexpr uint32_t kFlagBatchMetadata = 1u << 4;
__aicore__ inline bool batch_metadata(const RunConfig& run) {
    return (run.flags & kFlagBatchMetadata) != 0u;
}

// All ranks must agree. Use 4-row expert-wave Ready batches (batch_rows = 4) instead of 16,
// letting T=128 send 2-expert waves (e0..e1 -> e2..e3 -> e4..e5) across all peers first.
inline constexpr uint32_t kFlagSmallBatch4 = 1u << 5;
__aicore__ inline bool small_batch4(const RunConfig& run) {
    return (run.flags & kFlagSmallBatch4) != 0u;
}
__aicore__ inline uint32_t effective_batch_shift(const RunConfig& run) {
    return small_batch4(run) ? 2u : 4u;
}
__aicore__ inline uint32_t effective_batch_rows(const RunConfig& run) {
    return small_batch4(run) ? 4u : 16u;
}

// Optional RunConfig::flags bit 8: enable 32-core 16 TX + 16 RX (16+8+7 split-domain URMA,
// expert-indexed inbox with 64 B stride / 8 B wire count-in-Ready) fast path for 64P.
// (Bits 6..7 are reserved in constants.hpp for kFlagSwigluEmitEarlyShared & kFlagFusedDispatchCombine32.)
inline constexpr uint32_t kFlagSplit32Core16Tx16Rx = 1u << 8;

// Optional RunConfig::flags bits 9..10: two-phase 64P half16 send-order selector.
inline constexpr uint32_t kFlagSendOrderShift = 9u;
inline constexpr uint32_t kFlagSendOrderMask = 3u << kFlagSendOrderShift;

enum class SendOrderMode : uint32_t {
    kFlat = 0u,             // All 63 peers in Phase 0
    kHalf16OutFmFirst = 1u, // Option A: Phase 0 = FM(7) + external 32p (39p), Phase 1 = remaining 24p
    kHalf16InFirst = 2u,    // Option B: Phase 0 = internal 32p (31p), Phase 1 = external 32p (32p)
};

// Optional RunConfig::flags bit 11: disable Phase-0->Phase-1 rank_cq barrier (default 0 = enabled).
inline constexpr uint32_t kFlagDisableRankCqSync = 1u << 11;

__aicore__ constexpr uint32_t encode_send_order_flags(SendOrderMode mode) {
    return (static_cast<uint32_t>(mode) << kFlagSendOrderShift) & kFlagSendOrderMask;
}

__aicore__ inline bool is_split32_16tx16rx(const RunConfig& run) {
    return (run.flags & kFlagSplit32Core16Tx16Rx) != 0u;
}

__aicore__ inline SendOrderMode send_order_mode(const RunConfig& run) {
    const uint32_t raw = (run.flags & kFlagSendOrderMask) >> kFlagSendOrderShift;
    return raw <= static_cast<uint32_t>(SendOrderMode::kHalf16InFirst)
               ? static_cast<SendOrderMode>(raw)
               : SendOrderMode::kFlat;
}

__aicore__ inline bool is_rank_cq_sync_enabled(const RunConfig& run) {
    return (run.flags & kFlagDisableRankCqSync) == 0u;
}

inline constexpr uint32_t kSplit32PoolSize = 32u;
inline constexpr uint32_t kSplit32TxWorkers = 16u;
inline constexpr uint32_t kSplit32RxWorkers = 16u;
inline constexpr uint32_t kSplit32NumSqs = 31u;  // 16 six-port + 8 two-port + 7 fullmesh
inline constexpr uint32_t kSplit32MaxSqsPerTx = 2u;
inline constexpr uint32_t kSplit32MaxPeersPerSq = 8u;
inline constexpr uint32_t kSplit32Ranks = 64u;
inline constexpr uint32_t kSplit32ReadyStrideBytes = 64u;  // 64 B RX slot stride, 8 B wire payload
inline constexpr uint32_t kSplit32MaxBuckets = 64u;
inline constexpr uint32_t kSplit32UbRouteCap = 128u;       // 128 rows/bucket (8 B packed) = 8x BS1024 avg, 0 UB growth
inline constexpr uint32_t kSplit32MaxReadyValsPerWorker = 128u;
inline constexpr uint32_t kSplit32ReadyFinalBit = 1u << 31;
inline constexpr uint32_t kSplit32ReadyRowsMask = 0x7fffffffu;

// Compile-time Split32 ablation knobs (all default to 0 = baseline):
//   DG_SPLIT32_DEFER_E0_READY:
//     0 = e0 Doorbell emits Ready+SO immediately (baseline)
//     1 = e0 Doorbell sends Data+SF+Meta only (0 Ready / 0 SO); e0 Readys prepend e1 Doorbell tail
//         so a SINGLE SO(0x02) covers e0+e1 while e0 still ignites the wire immediately.
//     2 = like 1, plus e2..L-1 mid-phase split Doorbells defer Ready until the final Doorbell of the wave.
#ifndef DG_SPLIT32_DEFER_E0_READY
#define DG_SPLIT32_DEFER_E0_READY 0u
#endif
inline constexpr uint32_t kSplit32DeferE0Ready = static_cast<uint32_t>(DG_SPLIT32_DEFER_E0_READY);

//   DG_SPLIT32_WQE_MODE:
//     0 = 4-token/4-SGE X + 4-token/4-SGE SF + 1-BB Meta (legacy)
//     1 = 2-token/4-SGE [X0,SF0,X1,SF1] interleaved (5280B/row) + 1-BB Meta; zero tiny SF WQEs;
//         RX uses 1 contiguous MTE2 + 2 strided MTE3 writes (routed_x, routed_x_sf). (default best)
//     2 = MTE2->UB->MTE3 packed contiguous [SF(sf_bytes) + Meta(8B) + pad] (32B-aligned) sent as
//         ONE single 1-BB 1-SGE WQE + 2-token/2-SGE X WQEs.
//     3 = same MTE-packed single 1-BB [SF+Meta] WQE + 1-token/1-SGE X WQEs (zero SGL overhead).
#ifndef DG_SPLIT32_WQE_MODE
#define DG_SPLIT32_WQE_MODE 1u
#endif
inline constexpr uint32_t kSplit32WqeMode = static_cast<uint32_t>(DG_SPLIT32_WQE_MODE);

//   DG_SPLIT32_ORDER_MODE:
//     0 = Data=0x01(RO), Ready[0]=0x0E(SO|COMP|FENCE), Ready[1..]=0x01(RO), omit intermediate CQE
//     1 = Data=0x01(RO), Ready[0]=0x02(SO only),       Ready[1..]=0x01(RO), omit intermediate CQE
//     2 = Data=0x00,     Ready[0]=0x0E,                Ready[nr-1]=0x2E,    CQE every Doorbell (e3b3d85)
//     3 = Data=0x00,     Ready[0]=0x0E,                Ready[1..]=0x00,     omit intermediate CQE (d488a4e+noCQE)
//     4 = Data=0x01(RO), ALL Ready=0x02(SO, 0 fence),  tail CQE=0x22(CQE|SO)
//     5 = Data=0x01(RO), ALL Ready=0x06(SO|COMP, 0 fence), tail CQE=0x26(CQE|SO|COMP)
#ifndef DG_SPLIT32_ORDER_MODE
#define DG_SPLIT32_ORDER_MODE 0u
#endif
inline constexpr uint32_t kSplit32OrderMode = static_cast<uint32_t>(DG_SPLIT32_ORDER_MODE);
inline constexpr uint64_t kSplit32DataFlag =
    (kSplit32OrderMode == 2u || kSplit32OrderMode == 3u) ? 0ull : 1ull;

//   DG_SPLIT32_ANTI_INCAST:
//     0 = ascending peer order p=0..R-1 inside each SQ (legacy)
//     1 = ring-rotated peer order p=(self+step)%R inside each SQ
//     2 = XOR Latin-square peer order p=step^self (for power-of-2 R, staggers every 8p/16p/32p block; default)
#ifndef DG_SPLIT32_ANTI_INCAST
#define DG_SPLIT32_ANTI_INCAST 2u
#endif
inline constexpr uint32_t kSplit32AntiIncast = static_cast<uint32_t>(DG_SPLIT32_ANTI_INCAST);

//   DG_SPLIT32_RX_MODE:
//     0 = legacy Owner inline chunk-0 + static SPSC per-helper rings
//     1 = decoupled Producers + single global CAS work-stealing queue (diagnostic)
//     2 = decoupled Producers (UB-cached probe, zero inline copy, all chunks offloaded)
//         + zero-CAS per-helper SPSC rings starting TX helpers (w8..15) at b >= RX_ONLY_BLOCKS (default best)
//     3 = Owner inline chunk-0 + UB-cached probe + zero-CAS per-helper SPSC starting TX at RX_ONLY_BLOCKS
#ifndef DG_SPLIT32_RX_MODE
#define DG_SPLIT32_RX_MODE 2u
#endif
inline constexpr uint32_t kSplit32RxMode = static_cast<uint32_t>(DG_SPLIT32_RX_MODE);

//   DG_SPLIT32_RX_ONLY_BLOCKS:
//     Number of initial blocks routed exclusively to dedicated RX helpers in RX_MODE=2/3
//     before fanning out to TX helpers (starting with earliest-finishing w8..15).
#ifndef DG_SPLIT32_RX_ONLY_BLOCKS
#define DG_SPLIT32_RX_ONLY_BLOCKS 6u
#endif
inline constexpr uint32_t kSplit32RxOnlyBlocks = static_cast<uint32_t>(DG_SPLIT32_RX_ONLY_BLOCKS);

//   DG_SPLIT32_CHUNK_ROWS:
//     Rows per Split32 RX copy chunk (must divide kBlockM=128: 16, 32, 64, or 128).
#ifndef DG_SPLIT32_CHUNK_ROWS
#define DG_SPLIT32_CHUNK_ROWS 32u
#endif

//   DG_SPLIT32_COPY_ROWS:
//     Max coalesced rows per UB stage in Split32 helper chunk copy (4, 8, or 16).
//     4  = 3-stage 4-row pipeline (~24 KiB/stage)
//     8  = 3-stage 8-row pipeline (~42 KiB/stage, 126.7 KiB total, 2x larger bursts)
//     16 = 2-stage ping-pong 16-row pipeline (~84.5 KiB/stage, 169 KiB total, 4x fewer bursts)
#ifndef DG_SPLIT32_COPY_ROWS
#define DG_SPLIT32_COPY_ROWS 4u
#endif
inline constexpr uint32_t kSplit32CopyRows = static_cast<uint32_t>(DG_SPLIT32_COPY_ROWS);
static_assert(kSplit32CopyRows == 4u || kSplit32CopyRows == 8u || kSplit32CopyRows == 16u,
              "DG_SPLIT32_COPY_ROWS must be 4, 8, or 16");
inline constexpr uint32_t kSplit32CopyStages = (kSplit32CopyRows >= 16u) ? 2u : 3u;

//   DG_SPLIT32_E0_CLOS_FIRST:
//     0 = FM+6p workers (w8..14) ring sq1 (FullMesh) before sq0 (6p CLOS) on all waves (default)
//     1 = on Wave 0 (e0 only), w8..14 ring sq0 (6p CLOS) before sq1 (FullMesh) to remove e0 CLOS launch stagger
#ifndef DG_SPLIT32_E0_CLOS_FIRST
#define DG_SPLIT32_E0_CLOS_FIRST 0u
#endif
inline constexpr uint32_t kSplit32E0ClosFirst = static_cast<uint32_t>(DG_SPLIT32_E0_CLOS_FIRST);

//   DG_SPLIT32_TOPK_LAST_VICTIM:
//     0 = default NORMAL_FIRST_VICTIM for 48 KiB topk_idx MTE2 load (baseline)
//     1 = NORMAL_LAST_VICTIM for 48 KiB topk_idx MTE2 load
#ifndef DG_SPLIT32_TOPK_LAST_VICTIM
#define DG_SPLIT32_TOPK_LAST_VICTIM 0u
#endif
inline constexpr uint32_t kSplit32TopkLastVictim = static_cast<uint32_t>(DG_SPLIT32_TOPK_LAST_VICTIM);

//   DG_SPLIT32_X1_STORE_MODE:
//     MTE3 L2 cache mode for writing routed blocks into X1/SF1:
//     0 = kWriteThroughShare  (mode 12: L2 + HBM write-through, baseline)
//     1 = NORMAL_LAST_VICTIM  (pure Write-Back L2, high retention)
//     2 = NOTALLOC_CLEAN      (bypass L2 allocation, direct HBM write)
//     3 = NORMAL_FIRST_VICTIM (pure Write-Back L2, low retention)
//     4 = Tiered: e_local < 2 -> NORMAL_FIRST_VICTIM, e_local >= 2 -> NOTALLOC_CLEAN
#ifndef DG_SPLIT32_X1_STORE_MODE
#define DG_SPLIT32_X1_STORE_MODE 0u
#endif
inline constexpr uint32_t kSplit32X1StoreModeId = static_cast<uint32_t>(DG_SPLIT32_X1_STORE_MODE);

//   DG_SPLIT32_HIDE_STAGE_A:
//     0 = baseline entry sequence
//     1 = Split32UninitTag + t=0 back-to-back 3-DMA + enqueue PIPE_V route scan before Stage A scalar
#ifndef DG_SPLIT32_HIDE_STAGE_A
#define DG_SPLIT32_HIDE_STAGE_A 0u
#endif
inline constexpr uint32_t kSplit32HideStageA = static_cast<uint32_t>(DG_SPLIT32_HIDE_STAGE_A);

//   DG_SPLIT32_NO_HOT_ATOMICS:
//     0 = baseline rem_chunks atomic_add + kCtrlCopyBlocksPending atomic_add
//     1 = lock-free per-chunk done_flag[4] + per-slot rem_chunks drain (zero hot GM atomics)
#ifndef DG_SPLIT32_NO_HOT_ATOMICS
#define DG_SPLIT32_NO_HOT_ATOMICS 0u
#endif
inline constexpr uint32_t kSplit32NoHotAtomics = static_cast<uint32_t>(DG_SPLIT32_NO_HOT_ATOMICS);

//   DG_SPLIT32_PACKED_INBOX:
//     0 = fixed per-expert inbox [L, R, cap_per_exp] (legacy, ~992 MB @ EP64)
//     1 = same-src cross-expert contiguous inbox [R, cap_per_src]; 15-bit base_row rides inside
//         the existing 8 B count-in-Ready word (3x-6x smaller inbox, higher single-expert skew cap) (default)
#ifndef DG_SPLIT32_PACKED_INBOX
#define DG_SPLIT32_PACKED_INBOX 1u
#endif
inline constexpr uint32_t kSplit32PackedInbox = static_cast<uint32_t>(DG_SPLIT32_PACKED_INBOX);

//   DG_SPLIT32_PACKED_CAP_PER_SRC:
//     Per-source total inbox row capacity across all L experts when DG_SPLIT32_PACKED_INBOX=1
//     (1024 -> 3x smaller inbox + 2x single-expert skew cap; 512 -> 6x smaller inbox).
#ifndef DG_SPLIT32_PACKED_CAP_PER_SRC
#define DG_SPLIT32_PACKED_CAP_PER_SRC 1024u
#endif
inline constexpr uint32_t kSplit32PackedCapPerSrc = static_cast<uint32_t>(DG_SPLIT32_PACKED_CAP_PER_SRC);
static_assert(kSplit32PackedCapPerSrc > 0u && kSplit32PackedCapPerSrc <= 0x7fffu,
              "DG_SPLIT32_PACKED_CAP_PER_SRC must fit in 15-bit Ready base_row");

//   DG_SPLIT32_HOT_FIRST_ROWS:
//     First-chunk streaming Ready row cap for hot buckets (cnt > 2 * HOT_FIRST_ROWS) so RX & AIC
//     form Block 0 at ~25-27 us instead of stalling behind 80-124 rows. 0 disables; balanced (cnt<=32) untouched.
#ifndef DG_SPLIT32_HOT_FIRST_ROWS
#define DG_SPLIT32_HOT_FIRST_ROWS 16u
#endif
inline constexpr uint32_t kSplit32HotFirstRows = static_cast<uint32_t>(DG_SPLIT32_HOT_FIRST_ROWS);

inline constexpr uint64_t kDispatchTileXRFastMagic = 0x4447465751453034ULL;     // "DGFWQE04"
inline constexpr uint64_t kDispatchTileXRCompactMagic = 0x4447465751453035ULL;  // "DGFWQE05" (128 B compact QP)
inline constexpr uint32_t kSimtWarpSize = 32u;
inline constexpr uint32_t kDispatchSimtMetaThreads = 512u;
inline constexpr uint32_t kDispatchSimtWqeThreads = 256u;
inline constexpr uint32_t kDispatchSimtEmitThreads = kBlockM;
inline constexpr uint32_t kDispatchSimtPeerThreads = kMaxRanks;
inline constexpr uint32_t kMaxFastExperts = 4096u;
inline constexpr uint32_t kFastWqeMaxBatchBbs = 128u;
// Two complete 32-row batched ranges (2 * 19 = 38 BBs <= 40 at T=512; 2 * 15 = 30 BBs at T=256)
// so Wave 0 delivers 32/64 ranks immediately (all 6 experts form Block 0 and overlap copy with Wave 1!).
inline constexpr uint32_t kFastWqeWave0BatchBbs = 40u;
inline constexpr uint32_t kFastWqeMaxRanges = 32u;
inline constexpr uint32_t kFastWqeMaxLocalExperts = 16u;
inline constexpr uint32_t kFastWqeLanesPerJob = 16u;
inline constexpr uint32_t kFastWqeWordsPerBb = 8u;
inline constexpr uint32_t kFastWqeHeaderWords = 6u;
inline constexpr uint32_t kFastWqeWordsPerSge = 2u;
inline constexpr uint32_t kFastWqeSgesPerRow = 1u;  // X only; SF is packed per batch into 1 contiguous WQE
inline constexpr uint32_t kFastWqeRowsPerJob = 4u;
inline constexpr uint32_t kFastWqeRowWords = kFastWqeSgesPerRow * kFastWqeWordsPerSge;
inline constexpr uint32_t kFastWqeDataBbs = kFastWqeLanesPerJob / kFastWqeWordsPerBb;
inline constexpr uint32_t kFastWqeSfBbs = 1u;
inline constexpr uint32_t kFastWqeReadyBbs = 1u;
inline constexpr uint32_t kFastWqeMinBbs = kFastWqeDataBbs + kFastWqeSfBbs + kFastWqeReadyBbs;
inline constexpr uint32_t kBatchMinBbs = kFastWqeMinBbs + 1u;
inline constexpr uint32_t kFastWqeFirstWaveMergeJobs = 3u;
inline constexpr uint32_t kMtePushStages = 3u;
inline constexpr uint32_t kMtePushMaxPackRows = 4u;
inline constexpr uint32_t kMtePushMaxBatchRows = 128u;
inline constexpr uint32_t kUbAlignBytes = 64u;
inline constexpr uint32_t kMteAlignBytes = 32u;
inline constexpr uint32_t kCtrlSlotCountOff = 64u;
inline constexpr uint32_t kCtrlSlotEpochOff = 72u;
inline constexpr uint32_t kCtrlSlotAbortOff = 80u;
inline constexpr uint32_t kStopPollMask = 7u;
inline constexpr uint32_t kSimtWaitStopMask = 15u;
inline constexpr uint32_t kDefaultBackoffCycles = 16u;

inline constexpr uint32_t kPeerFlagOwned = 1u << 0;
inline constexpr uint32_t kPeerFlagPushPayload = 1u << 1;
inline constexpr uint32_t kPeerFlagUsesQp = 1u << 2;
inline constexpr uint32_t kPeerFlagPeerMemMeta = 1u << 3;
inline constexpr uint32_t kPeerFlagSelf = 1u << 4;

// UB-resident per-peer channel descriptor (48 B), initialized once via SIMT VF to eliminate
// all linear CommChannelDesc GM scans on hot paths.
struct alignas(16) UbPeerInfo {
    uint64_t remote_active_base;    // remote d_recv_inbox base for UBMEM/MTE write (0 if QP-only)
    uint64_t remote_active_offset;  // raw ch->remote_active_offset (for URMA Fast-WQE)
    uint64_t remote_reg_base;       // raw ch->remote_reg_base (for QP writes)
    uint32_t backend;
    uint32_t owner_worker_id;
    uint32_t ch_idx;                // index in run.comm_channels_ptr (kNone if none)
    uint32_t flags;                 // bitmask of kPeerFlag*
    uint32_t abort_ch_idx;          // index of kAbortControl(kD) channel (kNone if none)
    uint32_t pad;
};
static_assert(sizeof(UbPeerInfo) == 48u);

#ifdef __CCE__
#define DG_DISPATCH_SIMT_CALLEE __simt_callee__ __aicore__
#else
#define DG_DISPATCH_SIMT_CALLEE
#endif

// Packed [SF (sf_bytes) | Meta (8 B, 8B-aligned) | pad] layout used by DG_SPLIT32_WQE_MODE >= 2.
DG_DISPATCH_SIMT_CALLEE constexpr uint32_t split32_sf_meta_off_bytes(uint32_t sf_bytes) {
    return (sf_bytes + 7u) & ~7u;
}
DG_DISPATCH_SIMT_CALLEE constexpr uint32_t split32_sf_meta_stride_bytes(uint32_t sf_bytes) {
    return (split32_sf_meta_off_bytes(sf_bytes) + 8u + 31u) & ~31u;
}

// Pre-packed per-peer URMA WRITE WQE header fields (64 B, matches 391685e TileXRPeerCacheEntry).
struct alignas(64) DispatchTileXRPeerCacheEntry {
    uint64_t word0_base;    // valid<<28 | jetty<<29 | hint<<32 | (UDMAOpcode::WRITE=3)<<40
    uint64_t word1;         // tpn | (1<<24) | (tid<<32)
    uint64_t eid[2];        // 128-bit remote EID
    uint64_t token_value;   // remote token
    uint64_t remote_base;   // remote registered base VA (peer workspace / sym base)
    uint64_t bytes;         // remote registered bytes
    uint32_t dispatch_mte;  // 1 if intra-node MTE is preferred
    uint32_t flags;         // reserved / feature bits
};
static_assert(sizeof(DispatchTileXRPeerCacheEntry) == 64u);

// Binary-compatible superset of deep_gemm::tilexr::TileXRChannel (first 32 B identical).
// Host passes a device pointer to DispatchTileXRChannel in CommChannelDesc::channel_handle
// and sets kFlagTileXRFastWqe in RunConfig::flags to enable SIMT 2-Row/4-SGE Fast-WQE.
// When magic == kDispatchTileXRCompactMagic, bytes [48..127] carry pre-packed immutable
// SQ/CQ pointers & metadata so device bind() loads everything in one 128 B MTE2 burst.
struct DispatchTileXRChannel {
    uint64_t info;             // __gm__ TileXR::UDMAInfo* (network or fullmesh)
    uint64_t remote_base;      // remote workspace/sym base
    uint64_t bytes;            // remote registered bytes
    uint32_t peer;             // peer_rank
    uint32_t qp;               // qp index inside `info`
    uint64_t peer_cache;       // __gm__ DispatchTileXRPeerCacheEntry* (kMaxRanks entries for this QP slot)
    uint64_t magic;            // kDispatchTileXRFastMagic or kDispatchTileXRCompactMagic
    uint64_t sq_ctx;           // __gm__ TileXR::UDMAWQCtx*
    uint64_t cq_ctx;           // __gm__ TileXR::UDMACQCtx*
    uint64_t sq_buf_addr;      // sq->bufAddr
    uint64_t sq_head_addr;     // sq->headAddr
    uint64_t sq_tail_addr;     // sq->tailAddr
    uint64_t sq_wqe_cnt_addr;  // sq->wqeCntAddr
    uint64_t cq_buf_addr;      // cq->bufAddr
    uint64_t cq_tail_addr;     // cq->tailAddr
    uint64_t local_token_hi;   // static_cast<uint64_t>(sq->localTokenId) << 32u
    uint32_t sq_depth;         // sq->depth
    uint32_t cq_depth;         // cq->depth
};
static_assert(sizeof(DispatchTileXRChannel) == 128u);

// Align payload send order strictly with Pool W's serial consumption wave order
// (layout.hpp: consumption_wave_expert, 0 -> 1 -> 2 -> 3 -> 4 -> 5) so early batches
// feed ready weights first and automatically adapt to any kWeightPoolSlots / L change.
DG_DISPATCH_SIMT_CALLEE constexpr uint32_t expert_send_shift(uint32_t /*src_rank*/, uint32_t /*L*/) {
    return 0u;
}

// -----------------------------------------------------------------------------
// 64P half16 grouping & 16+8+7 deterministic (peer, e_local) -> (worker, sq, phase)
// Group 0: {0..15} U {32..47} ((r >> 4) & 1 == 0)
// Group 1: {16..31} U {48..63} ((r >> 4) & 1 == 1)
// -----------------------------------------------------------------------------

DG_DISPATCH_SIMT_CALLEE constexpr uint32_t half16_group(uint32_t r) {
    return (r >> 4u) & 1u;
}

DG_DISPATCH_SIMT_CALLEE constexpr bool same_node_8p(uint32_t r, uint32_t p) {
    return (r >> 3u) == (p >> 3u);
}

DG_DISPATCH_SIMT_CALLEE constexpr bool same_cabinet_32p(uint32_t r, uint32_t p) {
    return (r >> 5u) == (p >> 5u);
}

DG_DISPATCH_SIMT_CALLEE constexpr uint32_t peer_send_phase(SendOrderMode mode, uint32_t r, uint32_t p) {
    if (mode == SendOrderMode::kFlat) return 0u;
    if (mode == SendOrderMode::kHalf16OutFmFirst) {
        return (same_node_8p(r, p) || half16_group(r) != half16_group(p)) ? 0u : 1u;
    }
    return (half16_group(r) == half16_group(p)) ? 0u : 1u;
}

// Contiguous domain-local peer index for CLOS peers (!same_node_8p):
// - Intra-cabinet: [0..7] = same-half16 other node, [8..23] = other-half16 two nodes
// - Inter-cabinet: [0..15] = same-half16 two nodes, [16..31] = other-half16 two nodes
DG_DISPATCH_SIMT_CALLEE constexpr uint32_t split32_domain_peer_slot(uint32_t r, uint32_t p) {
    const uint32_t peer_node = p >> 3u;
    const uint32_t lane8 = p & 7u;
    const bool same_h16 = (half16_group(r) == half16_group(p));
    if (same_cabinet_32p(r, p)) {
        if (same_h16) return lane8;
        return 8u + ((peer_node & 1u) << 3u) + lane8;
    }
    return (same_h16 ? 0u : 16u) + ((peer_node & 1u) << 3u) + lane8;
}

struct Split32RouteTarget {
    uint8_t worker;   // TX worker id in [0..15]
    uint8_t sq_slot;  // 0 or 1 within TX worker
    uint8_t phase;    // 0 or 1
    uint8_t is_fm;    // 1 for same-node FullMesh, 0 for CLOS
};

// Map each (rank, peer, e_local) atomically to 1 of 31 SQs across 16 TX workers (balanced 6p+2p / 6p+FM pairing):
//   Workers 0..3  : sq0 = intra-cab 6-port (q6=0..3, 2.25p), sq1 = inter-cab 2-port (q2=0..3, 2.00p) -> 4.25p
//   Workers 4..7  : sq0 = inter-cab 6-port (q6=0..3, 3.00p), sq1 = intra-cab 2-port (q2=0..3, 1.50p) -> 4.50p
//   Workers 8..11 : sq0 = intra-cab 6-port (q6=4..7, 2.25p), sq1 = FullMesh 0..3    (1.00p)          -> 3.25p
//   Workers 12..14: sq0 = inter-cab 6-port (q6=4..6, 3.00p), sq1 = FullMesh 4..6    (1.00p)          -> 4.00p
//   Worker  15    : sq0 = inter-cab 6-port (q6=7,    3.00p)                                           -> 3.00p
// Guarantees exact 3:1 (6-port : 2-port) TX and RX traffic balance per phase and per expert,
// while reducing peak per-TX-core load from 5.25p to 4.50p with <=2 SQs/core.
DG_DISPATCH_SIMT_CALLEE constexpr Split32RouteTarget split32_route_target(
    SendOrderMode mode, uint32_t r, uint32_t p, uint32_t e_local
) {
    if (same_node_8p(r, p)) {
        const uint32_t fm_lane = (((p & 7u) + 8u - (r & 7u)) & 7u) - 1u;
        return Split32RouteTarget{static_cast<uint8_t>(8u + fm_lane), 1u, 0u, 1u};
    }
    const bool intra_cab = same_cabinet_32p(r, p);
    const uint32_t slot = split32_domain_peer_slot(r, p);
    const bool is_8p_group = intra_cab && (slot < 8u);
    const uint32_t gmask = is_8p_group ? 7u : 15u;
    const uint32_t local_s = is_8p_group ? slot : (intra_cab ? (slot - 8u) : (slot & 15u));
    const uint32_t y = (local_s + e_local + r) & gmask;
    const uint8_t ph = static_cast<uint8_t>(peer_send_phase(mode, r, p));
    if ((y & 3u) == 0u) {
        const uint32_t rot2 = is_8p_group ? (e_local * 2u) : e_local;
        const uint32_t q2 = ((y >> 2u) + rot2 + r) & 3u;
        const uint32_t w = intra_cab ? (4u + q2) : q2;
        return Split32RouteTarget{static_cast<uint8_t>(w), 1u, ph, 0u};
    }
    const uint32_t idx6 = (y >> 2u) * 3u + ((y & 3u) - 1u);
    // Offset same-half16 vs other-half16 by +4 SQs so EVERY single expert e_local independently
    // achieves exact 3:3:3:3:3:3:3:3 inter-cab (down from 4:2) and 2..3 intra-cab (down from 3:1)
    // balance, while preserving exact per-phase (9/SQ) and 6-expert totals.
    const uint32_t rot6 = is_8p_group
        ? (((e_local & 1u) * 4u) + (((e_local >> 1u) & 3u) == 0u ? 2u
                                   : (((e_local >> 1u) & 3u) == 2u ? 3u : 4u)))
        : (((half16_group(r) == half16_group(p)) ? 4u : 0u) + e_local * 4u);
    const uint32_t q6 = (idx6 + rot6 + r) & 7u;
    const uint32_t w = intra_cab
        ? ((q6 < 4u) ? q6 : (4u + q6))
        : ((q6 < 4u) ? (4u + q6) : (8u + q6));
    return Split32RouteTarget{static_cast<uint8_t>(w), 0u, ph, 0u};
}

inline constexpr uint32_t kSplit32PackedRowsMask = 0xffffu;
inline constexpr uint32_t kSplit32PackedBaseShift = 16u;
inline constexpr uint32_t kSplit32PackedBaseMask = 0x7fffu;

DG_DISPATCH_SIMT_CALLEE constexpr uint64_t pack_expert_ready_64(
    uint32_t epoch, uint32_t arrived_rows, bool is_final, uint32_t base_row = 0u
) {
    if constexpr (kSplit32PackedInbox != 0u) {
        return (static_cast<uint64_t>(epoch) << 32u) |
               (is_final ? static_cast<uint64_t>(kSplit32ReadyFinalBit) : 0ull) |
               (static_cast<uint64_t>(base_row & kSplit32PackedBaseMask) << kSplit32PackedBaseShift) |
               static_cast<uint64_t>(arrived_rows & kSplit32PackedRowsMask);
    }
    return (static_cast<uint64_t>(epoch) << 32u) |
           (is_final ? static_cast<uint64_t>(kSplit32ReadyFinalBit) : 0ull) |
           static_cast<uint64_t>(arrived_rows & kSplit32ReadyRowsMask);
}

DG_DISPATCH_SIMT_CALLEE constexpr uint32_t expert_ready_epoch(uint64_t packed) {
    return static_cast<uint32_t>(packed >> 32u);
}

DG_DISPATCH_SIMT_CALLEE constexpr bool expert_ready_final(uint64_t packed) {
    return (static_cast<uint32_t>(packed) & kSplit32ReadyFinalBit) != 0u;
}

DG_DISPATCH_SIMT_CALLEE constexpr uint32_t expert_ready_rows(uint64_t packed) {
    if constexpr (kSplit32PackedInbox != 0u) {
        return static_cast<uint32_t>(packed) & kSplit32PackedRowsMask;
    }
    return static_cast<uint32_t>(packed) & kSplit32ReadyRowsMask;
}

DG_DISPATCH_SIMT_CALLEE constexpr uint32_t expert_ready_base(uint64_t packed) {
    if constexpr (kSplit32PackedInbox != 0u) {
        return (static_cast<uint32_t>(packed) >> kSplit32PackedBaseShift) & kSplit32PackedBaseMask;
    }
    return 0u;
}

struct alignas(16) Split32BucketInfo {
    uint32_t peer;
    uint32_t e_local;
    uint32_t phase;
    uint16_t sq_slot;
    uint16_t cache_idx;
};
static_assert(sizeof(Split32BucketInfo) == 16u);

// 64 B raw peer cache slot (bit-identical to DispatchTileXRPeerCacheEntry) embedded in
// Split32TxStaticTable so each TX worker loads ONLY its <= 8 owned peers per SQ (1 KiB vs 8 KiB).
struct alignas(64) Split32PeerCacheRaw {
    uint64_t words[8];
};
static_assert(sizeof(Split32PeerCacheRaw) == 64u);

inline constexpr uint32_t kSplit32StaticTableMagic = 0x53333254u;  // "S32T"

// Host-precomputed immutable per-TX-worker routing table (depends only on static topology
// (mode, R, L, self, worker); reusable across unlimited rounds, T, and routing distributions).
struct alignas(64) Split32TxStaticTable {
    uint32_t magic;
    uint32_t mode;
    uint32_t num_ranks;
    uint32_t local_experts;
    uint32_t self_rank;
    uint32_t worker_id;
    uint32_t peer_cache_valid;
    uint32_t reserved[9];
    uint8_t own_map[kSplit32Ranks * kFastWqeMaxLocalExperts];
    Split32BucketInfo bucket_info[kSplit32MaxBuckets];
    uint32_t group_span[2u * kSplit32MaxSqsPerTx * kFastWqeMaxLocalExperts * 2u];
    Split32PeerCacheRaw peer_cache[kSplit32MaxSqsPerTx][kSplit32MaxPeersPerSq];
};
static_assert(sizeof(Split32TxStaticTable) == 3648u);

#ifndef __CCE__
inline void populate_split32_tx_static_tables(
    Split32TxStaticTable* out_tables,
    SendOrderMode mode,
    uint32_t R,
    uint32_t L,
    uint32_t self,
    const void* sq_peer_cache_flat = nullptr
) {
    const uint32_t num_phases = (mode == SendOrderMode::kFlat) ? 1u : 2u;
    const auto* flat_cache = static_cast<const Split32PeerCacheRaw*>(sq_peer_cache_flat);
    for (uint32_t w = 0u; w < kSplit32TxWorkers; ++w) {
        auto& tbl = out_tables[w];
        std::memset(&tbl, 0, sizeof(tbl));
        tbl.magic = kSplit32StaticTableMagic;
        tbl.mode = static_cast<uint32_t>(mode);
        tbl.num_ranks = R;
        tbl.local_experts = L;
        tbl.self_rank = self;
        tbl.worker_id = w;
        std::memset(tbl.own_map, 0xff, sizeof(tbl.own_map));
        uint32_t sq_peer_id[kSplit32MaxSqsPerTx][kSplit32MaxPeersPerSq] = {};
        uint32_t sq_peer_cnt[kSplit32MaxSqsPerTx] = {0u, 0u};
        bool cache_ok = (flat_cache != nullptr);
        bool e0_cache_ok = (flat_cache != nullptr);
        uint32_t cursor = 0u;
        for (uint32_t ph = 0u; ph < num_phases; ++ph) {
            for (uint32_t sq = 0u; sq < kSplit32MaxSqsPerTx; ++sq) {
                for (uint32_t el = 0u; el < L; ++el) {
                    const uint32_t start = cursor;
                    for (uint32_t step = 0u; step < R; ++step) {
                        uint32_t p = step;
                        if constexpr (kSplit32AntiIncast == 1u) {
                            p = (self + step) % R;
                        } else if constexpr (kSplit32AntiIncast == 2u) {
                            p = ((R & (R - 1u)) == 0u) ? (step ^ self) : ((self + step) % R);
                        }
                        if (p == self) continue;
                        const auto tgt = split32_route_target(mode, self, p, el);
                        if (tgt.worker == w && tgt.sq_slot == sq && tgt.phase == ph) {
                            uint32_t cidx = sq_peer_cnt[sq];
                            for (uint32_t k = 0u; k < sq_peer_cnt[sq]; ++k) {
                                if (sq_peer_id[sq][k] == p) {
                                    cidx = k;
                                    break;
                                }
                            }
                            if (cidx == sq_peer_cnt[sq]) {
                                if (cidx < kSplit32MaxPeersPerSq) {
                                    sq_peer_id[sq][cidx] = p;
                                    sq_peer_cnt[sq] = cidx + 1u;
                                    if (flat_cache != nullptr) {
                                        const uint32_t sq_idx = w * kSplit32MaxSqsPerTx + sq;
                                        if (sq_idx < kSplit32NumSqs) {
                                            tbl.peer_cache[sq][cidx] =
                                                flat_cache[static_cast<size_t>(sq_idx) * kSplit32Ranks + p];
                                        }
                                    }
                                } else {
                                    cache_ok = false;
                                    if (ph == 0u && el == 0u) e0_cache_ok = false;
                                }
                            }
                            if (cursor < kSplit32MaxBuckets) {
                                tbl.own_map[p * L + el] = static_cast<uint8_t>(cursor);
                                tbl.bucket_info[cursor] = Split32BucketInfo{
                                    p, el, ph, static_cast<uint16_t>(sq), static_cast<uint16_t>(cidx)};
                            }
                            ++cursor;
                        }
                    }
                    const uint32_t gidx = ((ph * kSplit32MaxSqsPerTx + sq) * L + el) * 2u;
                    tbl.group_span[gidx + 0u] = start;
                    tbl.group_span[gidx + 1u] = cursor;
                }
            }
        }
        if constexpr (kSplit32PackedInbox != 0u) {
            // Mark unowned experts strictly below the highest owned expert on each owned peer as 0xfe
            // (NEED_CNT) so TX scan skips ~96% of unowned experts instead of atomic-counting all 384!
            for (uint32_t p = 0u; p < R; ++p) {
                bool seen_owned = false;
                for (uint32_t step = 0u; step < L; ++step) {
                    const uint32_t el = L - 1u - step;
                    const uint32_t idx = p * L + el;
                    if (tbl.own_map[idx] < kSplit32MaxBuckets) {
                        seen_owned = true;
                    } else if (seen_owned) {
                        tbl.own_map[idx] = uint8_t{0xfeu};
                    }
                }
            }
        }
        // 2 = all peers embedded in tbl.peer_cache[sq]; 1 = Phase-0 e0 peers embedded (<=2/SQ, zero wait before db0!).
        tbl.peer_cache_valid = cache_ok ? 2u : (e0_cache_ok ? 1u : 0u);
    }
}
#endif

// 64 B WQE range descriptor for Split32 expert-indexed count-in-Ready path.
struct alignas(64) Split32WqeRange {
    uint64_t x_dst_rel;       // remote offset from peer_cache[cache_idx].remote_base to first X row
    uint64_t sf_dst_rel;      // remote offset to first SF row
    uint64_t meta_dst_rel;    // remote offset to first Meta entry
    uint64_t ready_dst_rel;   // remote offset to inbox_ready[e_local, r] (64 B stride)
    uint64_t ready_src_addr;  // local immutable 8 B GM slot holding pack_expert_ready_64(...)
    uint64_t ready_val;       // 64-bit (epoch, final, cumulative_rows)
    uint32_t peer;            // destination peer rank
    uint32_t e_local;         // destination local expert id
    uint32_t bucket;          // local UB bucket index [0..63]
    uint32_t row_begin;       // first row in this expert bucket covered by this range
    uint32_t rows;            // number of data rows in this range (0 for empty-expert Ready)
    uint32_t bb_begin;        // first BB index in UB WQE scratch [0..127] (for Data/SF/Meta)
    uint32_t ready_bb;        // BB index for 1-BB 8B Ready WQE (kNone if no Ready in this range)
    uint32_t job_begin;       // first SIMT job index
    uint32_t job_end;         // exclusive SIMT job index
    uint32_t ready_flags;     // SQE flags on Ready WQE (kOrderedFlags / kOrderedCompletionFlags / 0)
    uint32_t cache_idx;       // index into compact ub_cache [0..7] (or peer [0..63] on fallback)
    uint32_t sfm_ub_row0;     // row offset inside UB [SF+Meta] staging buffer (WQE_MODE >= 2)
};
static_assert(sizeof(Split32WqeRange) == 128u);
DG_DISPATCH_SIMT_CALLEE constexpr uint32_t send_pos_to_expert(uint32_t pos, uint32_t shift, uint32_t L) {
    if (shift == 0u) return consumption_wave_expert(pos, L);
    constexpr auto width = kWeightPoolSlots;
    const uint32_t end = L == 2u * width ? (pos < width ? width : L) : pos - pos % width + width;
    if (end > L) return pos;
    const uint32_t e = pos + shift;
    return e < end ? e : e - width;
}
DG_DISPATCH_SIMT_CALLEE constexpr uint32_t expert_to_send_pos(uint32_t expert, uint32_t shift, uint32_t L) {
    if (shift == 0u) return expert_to_consumption_pos(expert, L);
    return send_pos_to_expert(expert, kWeightPoolSlots - shift, L);
}

// Upper bound on the row skips empty experts, including at a round boundary.
template <typename Prefix>
DG_DISPATCH_SIMT_CALLEE inline uint32_t payload_send_pos(Prefix pref, uint32_t L, uint32_t row) {
    uint32_t lo = 0u, hi = L;
    while (lo + 1u < hi) {
        const uint32_t mid = (lo + hi) >> 1u;
        if (row >= pref[mid]) lo = mid;
        else hi = mid;
    }
    return lo;
}

DG_DISPATCH_SIMT_CALLEE constexpr uint32_t next_send_pos(uint32_t pos, uint32_t batch_end, uint32_t pos_end) {
    return pos + (batch_end == pos_end);
}

// A 1-SGE Data WQE occupies 1 BB (64 B) on TileXR UDMA; 2..4 SGEs occupy 2 BBs (128 B).
DG_DISPATCH_SIMT_CALLEE constexpr uint32_t fast_wqe_data_bbs(uint32_t rows) {
    const uint32_t full = rows / kFastWqeRowsPerJob;
    const uint32_t rem = rows % kFastWqeRowsPerJob;
    return full * kFastWqeDataBbs + (rem == 0u ? 0u : (rem == 1u ? 1u : kFastWqeDataBbs));
}

// Reserve the entire trailer (SF + optional Meta + Ready) even when SQ pressure forces a partial checkpoint.
__aicore__ constexpr uint32_t fit_data_rows(uint32_t room, uint32_t remaining, bool batched) {
    const uint32_t trailer = kFastWqeSfBbs + kFastWqeReadyBbs + static_cast<uint32_t>(batched);
    if (room < kFastWqeDataBbs + trailer) return 0u;
    const uint32_t cap = (room - trailer) / kFastWqeDataBbs * kFastWqeRowsPerJob;
    return remaining < cap ? remaining : cap;
}

// Data jobs use two BBs, optional metadata and Ready each use one.
struct alignas(64) DispatchFastWqeRange {
    uint64_t inbox_rel;      // remote offset from peer_cache[peer].remote_base to first payload row
    uint64_t ready_dst_rel;  // remote offset from peer_cache[peer].remote_base to chunk_ready[r, batch]
    uint64_t epoch_addr;     // local registered GM address holding uint32_t epoch
    uint32_t peer;           // destination peer_rank (index into peer_cache)
    uint32_t peer_slot;      // rank index into ub_peer_exp_prefix
    uint32_t row_begin;      // first src_row_seq for this peer covered by this range
    uint32_t rows;           // number of payload rows in this range (1..60)
    uint32_t bb_begin;       // first BB index in UB WQE scratch [0..63]
    uint32_t job_begin;      // first SIMT job index
    uint32_t job_end;        // exclusive SIMT job index (includes trailing ready job if ready != 0)
    uint32_t ready;          // 1 if trailing 1-BB chunk_ready WQE is emitted after data rows
    uint32_t flags;          // SQE flags on last WQE of this range (ordered | completion)
    uint32_t meta_rows;      // full batch length, including a previously posted prefix
};
static_assert(sizeof(DispatchFastWqeRange) == 64u);

__aicore__ inline bool is_tilexr_fast_wqe_enabled(const RunConfig& run) {
    return (run.flags & kFlagTileXRFastWqe) != 0u;
}

__aicore__ inline bool is_urma_peermem_meta_enabled(const RunConfig& run) {
    return (run.flags & kFlagUrmaPeerMemMeta) != 0u;
}

// Keep [src, expert, slot] capacity, addressed as [src, seq] on the wire.
// The self partition uses expert * cap + local_row (no remote Ready).
DG_DISPATCH_SIMT_CALLEE constexpr uint64_t batch_meta_index(uint32_t src, uint32_t L, uint32_t cap, uint64_t seq) {
    return static_cast<uint64_t>(src) * L * cap + seq;
}

// Pure C++ 4-Row/4-SGE X-Only + Packed-SF (or Zero-Copy 4-Row SF) Fast-WQE lane generator.
// Templated on pointer types so __ubuf__ address-space qualifiers are preserved verbatim under bisheng.
template <bool kZeroCopySf = false, typename RangePtr, typename PeerPtr>
DG_DISPATCH_SIMT_CALLEE inline uint64_t build_fast_wqe_word(
    RangePtr r,
    PeerPtr peer,
    uint32_t job_in_range,
    uint32_t lane,
    uint32_t head,
    uint32_t sq_depth,
    uint64_t token_hi,
    uint32_t hidden,
    uint32_t sf_bytes,
    uint64_t x_base,
    uint64_t sf_base,
    uint32_t token_for_sge,
    uint64_t meta_src = 0u, uint64_t meta_dst = 0u,
    uint64_t sf_src = 0u, uint64_t sf_dst = 0u, uint32_t sf_rows = 0u,
    bool emit_zc_sf = false
) {
    const uint32_t data_jobs = (r->rows + kFastWqeRowsPerJob - 1u) / kFastWqeRowsPerJob;
    const uint32_t row = job_in_range * kFastWqeRowsPerJob;
    const bool is_data = (job_in_range < data_jobs);
    const bool last = !emit_zc_sf && (r->job_begin + job_in_range + 1u == r->job_end);
    const bool is_sf = !kZeroCopySf && !is_data && (r->ready != 0u) && (job_in_range == data_jobs);
    const bool meta = !is_data && (r->meta_rows != 0u) &&
                      (job_in_range == (kZeroCopySf ? data_jobs : (data_jobs + 1u)));
    const bool is_ready = last && (r->ready != 0u);
    const uint32_t rem_rows = is_data ? (r->rows - row) : 0u;
    const uint32_t count = is_data
        ? (rem_rows < kFastWqeRowsPerJob ? rem_rows : kFastWqeRowsPerJob)
        : 1u;
    const uint32_t data_bbs = fast_wqe_data_bbs(r->rows);
    const uint32_t ready_bb_off = r->ready >> 16u;
    uint32_t bb = r->bb_begin + job_in_range * kFastWqeDataBbs;
    if constexpr (kZeroCopySf) {
        if (emit_zc_sf) {
            bb = r->bb_begin + data_bbs + job_in_range * kFastWqeDataBbs;
        } else if (meta) {
            bb = r->bb_begin + 2u * data_bbs;
        } else if (is_ready) {
            bb = (ready_bb_off != 0u)
                ? (ready_bb_off - 1u)
                : (r->bb_begin + 2u * data_bbs + (r->meta_rows != 0u ? 1u : 0u));
        }
    } else {
        if (is_sf) {
            bb = r->bb_begin + data_bbs;
        } else if (meta) {
            bb = r->bb_begin + data_bbs + 1u;
        } else if (is_ready) {
            bb = (ready_bb_off != 0u)
                ? (ready_bb_off - 1u)
                : (r->bb_begin + data_bbs + 1u + (r->meta_rows != 0u ? 1u : 0u));
        }
    }

    if (lane == 0u) {
        const uint32_t h = head + bb;
        const uint64_t fl = last ? static_cast<uint64_t>(r->flags) : 0ull;
        return peer->word0_base | static_cast<uint64_t>(h & (sq_depth - 1u)) | (fl << 16u) |
               (static_cast<uint64_t>((h & sq_depth) == 0u) << 31u);
    }
    if (lane == 1u) {
        return peer->word1 + (static_cast<uint64_t>(count - 1u) << 24u);
    }
    if (lane < 4u) {
        return peer->eid[lane - 2u];
    }
    if (lane == 4u) {
        return peer->token_value;
    }
    if (lane == 5u) {
        if (emit_zc_sf) return peer->remote_base + sf_dst + static_cast<uint64_t>(row) * sf_bytes;
        if (is_sf) return peer->remote_base + sf_dst;
        if (meta) return peer->remote_base + meta_dst;
        return peer->remote_base + (is_ready ? r->ready_dst_rel
                                             : (r->inbox_rel + static_cast<uint64_t>(row) * hidden));
    }
    if (is_sf) {
        if (lane == kFastWqeHeaderWords) return token_hi | (static_cast<uint64_t>(sf_rows) * sf_bytes);
        return lane == kFastWqeHeaderWords + 1u ? sf_src : 0ull;
    }
    if (meta) {
        if (lane == kFastWqeHeaderWords) return token_hi | (r->meta_rows * sizeof(uint64_t));
        return lane == kFastWqeHeaderWords + 1u ? meta_src : 0ull;
    }
    if (is_ready) {
        if (lane == kFastWqeHeaderWords) return token_hi | static_cast<uint64_t>(sizeof(uint32_t));
        if (lane == kFastWqeHeaderWords + 1u) return r->epoch_addr;
        return 0ull;
    }
    if (lane < kFastWqeHeaderWords + kFastWqeWordsPerSge * count) {
        if (emit_zc_sf) {
            if ((lane & 1u) != 0u) {
                return sf_base + static_cast<uint64_t>(token_for_sge) * sf_bytes;
            }
            return token_hi | static_cast<uint64_t>(sf_bytes);
        }
        if ((lane & 1u) != 0u) {
            return x_base + static_cast<uint64_t>(token_for_sge) * hidden;
        }
        return token_hi | static_cast<uint64_t>(hidden);
    }
    return 0ull;
}

// Bit 31 in 8 B default wire metadata marks valid route arrival.
inline constexpr uint32_t kWireArrivalBit = 1u << 31;
inline constexpr uint32_t kWireIdxMask = 0x7fffffffu;

// Default payload batch size (rows per chunk_ready signal) for cross-rank push.
inline constexpr uint32_t kDefaultPayloadBatchRows = 16u;

// A partial SQ submission must resume at the same chunk_ready boundary.
__aicore__ constexpr uint32_t payload_batch_remaining(uint32_t seq, uint32_t batch, uint32_t rows) {
    return rows - (seq - batch * rows);
}

// Maximum distinct physical data QPs (e.g. Network QP + FullMesh QP or per-peer QPs)
// owned by a single Dispatch AIV worker. Fits in 4 KiB UB (4 x 16 SQEs x 64 B).
inline constexpr uint32_t kMaxDataQueuesPerWorker = 4u;

// Control scalar slots (each isolated to kSignalStrideBytes = 128 B in d_send_staging).
enum CtrlScalarId : uint32_t {
    kCtrlNextBlockB = 0u,
    kCtrlRoutedCursor = 1u,
    kCtrlCompactRidCursor = 2u,
    kCtrlErrorClaimed = 3u,
    kCtrlPeerAbortSent = 4u,
    kCtrlTotalRoutedBlocks = 5u,
    kCtrlAnyCopyTaskOffered = 6u,
    kCtrlRouteDoneCount = 7u,
    kCtrlBarrier5DoneCount = 8u,
    kCtrlCopyBlocksPending = 9u,
    kCtrlWorkReserve = 10u,
    kCtrlWorkProd = 11u,
    kCtrlWorkClaim = 12u,
    kNumCtrlScalars = 13u,
};

// -----------------------------------------------------------------------------
// Internal POD structures (Host/Device shared)
// -----------------------------------------------------------------------------

struct SrcRouteEntry {
    uint32_t token_topk_idx;  // t * P + p (< 2^31)
    uint32_t return_id;       // < P * Tmax
    uint32_t alpha_bits;      // IEEE-754 FP32 bit pattern of topk_weights[t, p]
    uint32_t reserved;  // Source staging caches token t here. WireRoute16 replaces it with epoch.
};
static_assert(sizeof(SrcRouteEntry) == 16u);

// 16 B wire metadata used when kFlagCompactReturnId is enabled.
struct WireRoute16 {
    uint32_t token_topk_idx;
    uint32_t return_id;
    uint32_t alpha_bits;
    uint32_t epoch;
};
static_assert(sizeof(WireRoute16) == 16u);

inline constexpr uint32_t kArrivalRanks = 2u * kSimtWarpSize;
inline constexpr uint32_t kProbeWidth = [] {
    uint32_t width = 1u;
    while (width * 2u < kSimtWarpSize && width * 2u <= kBlockM / kDefaultPayloadBatchRows) width *= 2u;
    return width;
}();

__aicore__ constexpr uint32_t ready_prefix_bits(uint32_t mask) {
    return mask & ~(mask + 1u);
}

// Intrusive FIFO per SQ plus one MTE lane. A split batch stays at the head.
struct SendLanes {
    static constexpr uint32_t kMte = kMaxDataQueuesPerWorker;
    uint32_t head[kMte + 1u]{};
    uint32_t tail[kMte + 1u]{};
    uint32_t next[kMaxRanks];
    uint32_t active = 0u;
    uint32_t cursor = 0u;

    __aicore__ inline void append(uint32_t lane, uint32_t peer) {
        if (active & (1u << lane)) next[tail[lane]] = peer;
        else head[lane] = peer;
        tail[lane] = peer;
        active |= 1u << lane;
    }

    // Build the initial wave in two priority classes, then use FIFO rotation.
    __aicore__ inline void prepend(uint32_t lane, uint32_t peer) {
        if (active & (1u << lane)) next[peer] = head[lane];
        else tail[lane] = peer;
        head[lane] = peer;
        active |= 1u << lane;
    }

    __aicore__ inline void advance(uint32_t lane, bool more) {
        const uint32_t peer = head[lane];
        if (peer == tail[lane]) {
            if (!more) active &= ~(1u << lane);
        } else {
            head[lane] = next[peer];
            if (more) append(lane, peer);
        }
    }

    __aicore__ inline uint32_t choose(uint32_t available) {
        const uint32_t forward = available & (~0u << cursor);
        const uint32_t lane = __builtin_ctz(forward ? forward : available);
        cursor = lane + 1u;
        return lane;
    }
};

struct SourceProgress {
    uint32_t base, count, arrived, used;
};

struct ArrivalSegment {
    uint32_t src, local_row, payload_row, dst_row;
};

// A task holds up to 32 rows (1/4 block), split into DMA groups at source boundaries. GM task
// storage aliases the unused legacy peer-metadata staging area of the owner:
// 4 in-flight blocks x 4 tasks x 448 B = 7168 B + 4 x 128 B ring_rem = 7680 B <= 8192 B.
inline constexpr uint32_t kTaskRows = 32u;
inline constexpr uint32_t kMaxParallelOwners = kFastWqeMaxLocalExperts;
inline constexpr uint32_t kBlockTaskSlots = 4u;
inline constexpr uint32_t kAsyncCopyRingDepth = 4u;
inline constexpr uint32_t kTaskSlots = kAsyncCopyRingDepth * kBlockTaskSlots;

// Place arrival/recv expert owners on the half of Pool D opposite to intra-node MTE send
// (same-node peers map to peer % N_D), avoiding MTE send/recv contention on even nodes.
__aicore__ constexpr uint32_t arrival_owner_base(uint32_t rank, uint32_t pool_size, uint32_t local_experts) {
    return (pool_size >= 16u && local_experts <= pool_size / 2u && ((rank / 8u) & 1u) == 0u)
        ? (pool_size / 2u) : 0u;
}
struct alignas(64) CopyTask {
    uint64_t state;
    uint32_t begin, rows;
    uint32_t slot, gen;
    uint32_t ring_idx, pad0;
    uint32_t src[kTaskRows], token[kTaskRows], seq[kTaskRows];
};
static_assert(sizeof(CopyTask) == 448u && kTaskSlots <= kSimtWarpSize);

// Zero-CAS, Zero-VF, Per-Helper Direct-Assigned SPSC Ring for Split32 RX block copies:
//   - 32-deep global block ring (zero ring-full stall across 6 owners!)
//   - 8 chunks x 16 rows per 128-row block (owner + 7 dedicated RX helpers in parallel, ~2.2 us copy)
//   - Deterministic round-robin assignment: g_idx = b * 7 + j -> helper h = g_idx % num_helpers,
//     slot = g_idx / num_helpers. ZERO atomics/CAS on claim, ZERO shared cacheline contention!
inline constexpr uint32_t kSplit32ChunkRows = static_cast<uint32_t>(DG_SPLIT32_CHUNK_ROWS);
static_assert(kSplit32ChunkRows >= 16u && kSplit32ChunkRows <= kBlockM &&
              (kBlockM % kSplit32ChunkRows) == 0u &&
              (kSplit32ChunkRows * sizeof(uint32_t)) % kMteAlignBytes == 0u,
              "DG_SPLIT32_CHUNK_ROWS must divide kBlockM and keep 32B MTE2 slice alignment");
inline constexpr uint32_t kSplit32ChunksPerBlock = kBlockM / kSplit32ChunkRows;
inline constexpr uint32_t kSplit32OffloadChunks =
    (kSplit32ChunksPerBlock > 1u) ? (kSplit32ChunksPerBlock - 1u) : 0u;
inline constexpr uint32_t kSplit32JobRingDepth = 32u;
inline constexpr uint32_t kSplit32HelperRingDepth = 128u;
inline constexpr uint32_t kSplit32GlobalWorkRingCap = kSplit32PoolSize * kSplit32HelperRingDepth;  // 4096
inline constexpr uint64_t kSplit32DummyTicketPayload = ~uint64_t{0};

struct alignas(32) Split32ChunkMeta {
    uint32_t b;
    uint32_t slot;
    uint32_t gen;
    uint32_t valid;
    uint32_t owner_id;
    uint32_t e_local;
    uint32_t n_chunks;
    uint32_t pad;
    uint32_t row_src[kSplit32ChunkRows];
    uint32_t row_token[kSplit32ChunkRows];
    uint32_t row_seq[kSplit32ChunkRows];
};
static_assert(sizeof(Split32ChunkMeta) == 32u + 3u * kSplit32ChunkRows * sizeof(uint32_t));
static_assert((sizeof(Split32ChunkMeta) % kMteAlignBytes) == 0u);

struct alignas(64) Split32ChunkDoneLine {
    uint64_t tag;
    uint64_t pad[7];
};
static_assert(sizeof(Split32ChunkDoneLine) == 64u);

struct alignas(64) Split32BlockJob {
    // Cache line 0: remaining chunk counter (isolated on its own 64 B cache line)
    uint32_t rem_chunks;
    uint32_t pad0[15];
#if DG_SPLIT32_NO_HOT_ATOMICS
    // Independent 64 B cache lines for lock-free per-chunk completion tags (zero cross-core write contention)
    Split32ChunkDoneLine chunk_done[kSplit32ChunksPerBlock];
#endif
    // Per-chunk contiguous header + [row_src, row_token, row_seq]: 1 single MTE2 DMA!
    Split32ChunkMeta chunks[kSplit32ChunksPerBlock];
};
static_assert((sizeof(Split32BlockJob) % 64u) == 0u);

struct alignas(64) Split32TicketSlot {
    uint64_t stamp;    // (epoch << 32) | my_seq
    uint64_t payload;  // (job_idx << 8) | chunk_idx, or kSplit32DummyTicketPayload
    uint64_t pad[6];
};
static_assert(sizeof(Split32TicketSlot) == 64u);

DG_DISPATCH_SIMT_CALLEE constexpr uint64_t task_tag(uint32_t epoch, uint32_t b) {
    return (uint64_t{epoch} << 32u) | (uint64_t{b} << 2u);
}

__aicore__ constexpr uint32_t copy_task_count(uint32_t rows, uint32_t workers) {
    if (workers <= 1u) return 0u;
    // Keep at least one full group on the owner whenever work is exported.
    const uint32_t tasks = rows >= 2u * kTaskRows ? (rows - kTaskRows) / kTaskRows : 0u;
    const uint32_t limit = workers > kTaskSlots ? kTaskSlots : workers - 1u;
    return tasks < limit ? tasks : limit;
}

struct ArrivalResult {
    uint32_t total, valid, segments, overflow;
};

struct ExpertPlanEntry {
    uint32_t total_rows;
    uint32_t num_blocks;
    uint32_t block_base_idx;  // Starting routed block index [0, total_routed_blocks)
    uint32_t reserved;
};
static_assert(sizeof(ExpertPlanEntry) == 16u);

// -----------------------------------------------------------------------------
// Wire packing / unpacking helpers
// -----------------------------------------------------------------------------

__aicore__ constexpr uint64_t pack_barrier_tag(uint32_t epoch, uint32_t phase) {
    return (static_cast<uint64_t>(epoch) << 32u) | static_cast<uint64_t>(phase);
}

__aicore__ constexpr uint32_t barrier_tag_epoch(uint64_t tag) {
    return static_cast<uint32_t>(tag >> 32u);
}

__aicore__ constexpr uint32_t barrier_tag_phase(uint64_t tag) {
    return static_cast<uint32_t>(tag & 0xffffffffu);
}

__aicore__ constexpr uint64_t pack_epoch_count(uint32_t epoch, uint32_t count) {
    return (static_cast<uint64_t>(epoch) << 32u) | static_cast<uint64_t>(count);
}

__aicore__ constexpr uint32_t epoch_count_epoch(uint64_t packed) {
    return static_cast<uint32_t>(packed >> 32u);
}

__aicore__ constexpr uint32_t epoch_count_value(uint64_t packed) {
    return static_cast<uint32_t>(packed & 0xffffffffu);
}

__aicore__ constexpr uint64_t pack_wire_meta_8b(uint32_t token_topk_idx, uint32_t alpha_bits) {
    return (static_cast<uint64_t>(alpha_bits) << 32u) |
           static_cast<uint64_t>(kWireArrivalBit | (token_topk_idx & kWireIdxMask));
}

namespace simt {

DG_DISPATCH_SIMT_CALLEE constexpr uint32_t arrival_block_rows(uint32_t pending, uint32_t first, uint32_t total) {
    if (pending >= kBlockM) return kBlockM;
    return total != kNone && first + pending == total ? pending : 0u;
}

DG_DISPATCH_SIMT_CALLEE constexpr uint32_t append_rows(uint32_t selected, uint32_t pending,
                                                       uint32_t first, uint32_t total, bool partial) {
    const uint32_t complete = arrival_block_rows(selected + pending, first, total);
    return complete ? complete - selected : (partial ? pending : 0u);
}

DG_DISPATCH_SIMT_CALLEE constexpr uint32_t token_vote(uint32_t bits, uint32_t start, uint32_t p) {
    return (bits >> start) & (~0u >> (kSimtWarpSize - p));
}

DG_DISPATCH_SIMT_CALLEE constexpr uint32_t take_rows(uint32_t pos, uint32_t available, uint32_t valid) {
    const uint32_t room = pos < valid ? valid - pos : 0u;
    return available < room ? available : room;
}


DG_DISPATCH_SIMT_CALLEE constexpr uint64_t pack_epoch_count(uint32_t epoch, uint32_t count) {
    return (static_cast<uint64_t>(epoch) << 32u) | static_cast<uint64_t>(count);
}

DG_DISPATCH_SIMT_CALLEE constexpr uint32_t epoch_count_epoch(uint64_t packed) {
    return static_cast<uint32_t>(packed >> 32u);
}

DG_DISPATCH_SIMT_CALLEE constexpr uint32_t epoch_count_value(uint64_t packed) {
    return static_cast<uint32_t>(packed & 0xffffffffu);
}

DG_DISPATCH_SIMT_CALLEE constexpr uint64_t pack_wire_meta_8b(uint32_t token_topk_idx, uint32_t alpha_bits) {
    return (static_cast<uint64_t>(alpha_bits) << 32u) |
           static_cast<uint64_t>(kWireArrivalBit | (token_topk_idx & kWireIdxMask));
}

DG_DISPATCH_SIMT_CALLEE constexpr void unpack_wire_meta_8b(
    uint64_t rec, uint32_t& out_token_topk_idx, uint32_t& out_alpha_bits
) {
    out_token_topk_idx = static_cast<uint32_t>(rec) & kWireIdxMask;
    out_alpha_bits = static_cast<uint32_t>(rec >> 32u);
}

DG_DISPATCH_SIMT_CALLEE constexpr uint32_t ceil_div_u32(uint32_t a, uint32_t b) {
    return (a == 0u) ? 0u : ((a + b - 1u) / b);
}

}  // namespace simt

__aicore__ constexpr void unpack_wire_meta_8b(
    uint64_t rec, uint32_t& out_token_topk_idx, uint32_t& out_alpha_bits
) {
    out_token_topk_idx = static_cast<uint32_t>(rec) & kWireIdxMask;
    out_alpha_bits = static_cast<uint32_t>(rec >> 32u);
}

__aicore__ constexpr uint64_t sf1_row_bytes(uint32_t hidden) {
    return static_cast<uint64_t>(hidden / kMxSfDivisor) * sizeof(int16_t);
}

__aicore__ constexpr uint64_t row_payload_stride_bytes(uint32_t hidden) {
    return static_cast<uint64_t>(hidden) + sf1_row_bytes(hidden);
}

__aicore__ constexpr uint32_t ceil_div_u32(uint32_t a, uint32_t b) {
    return (a == 0u) ? 0u : (1u + (a - 1u) / b);
}

__aicore__ constexpr bool is_compact_return_id(const RunConfig& run) {
    return (run.flags & kFlagCompactReturnId) != 0u;
}

__aicore__ constexpr bool is_trace_enabled(const RunConfig& run) {
    return (run.flags & kFlagEnableTrace) != 0u;
}

// -----------------------------------------------------------------------------
// Private GM sub-layout inside d_send_staging and d_recv_inbox
// -----------------------------------------------------------------------------

struct DispatchPrivateLayout {
    bool ok = false;
    bool compact_return_id = false;
    bool split32_mode = false;

    uint32_t src_slot_cap = 0u;
    uint32_t recv_slot_cap = 0u;
    uint32_t payload_batch_rows = kDefaultPayloadBatchRows;
    uint32_t max_batches_per_src = 0u;
    uint32_t send_staging_rows = 0u;
    uint32_t recv_payload_rows_per_src = 0u;
    uint32_t trace_lane_capacity = 0u;
    uint32_t trace_num_lanes = 0u;
    uint64_t meta_entry_bytes = 8u;
    uint64_t row_payload_stride = 0u;

    // Offsets relative to regions.d_send_staging.offset
    uint64_t barrier_slots_off = 0u;
    uint64_t ctrl_scalars_off = 0u;
    uint64_t worker_errors_off = 0u;
    uint64_t host_layout_off = 0u;
    uint64_t src_expert_count_off = 0u;
    uint64_t src_expert_routes_off = 0u;
    uint64_t expert_plan_off = 0u;
    uint64_t expert_src_prefix_off = 0u;
    uint64_t batch_meta_src_off = 0u;
    uint64_t batch_sf_src_off = 0u;
    uint64_t phase0_done_off = 0u;
    uint64_t ready_val_src_off = 0u;
    uint64_t static_route_table_off = 0u;
    uint64_t split32_job_ring_off = 0u;
    uint64_t split32_ticket_ring_off = 0u;
    uint64_t meta_send_staging_off = 0u;
    uint64_t send_payload_staging_off = 0u;
    uint64_t trace_buf_off = 0u;
    uint64_t trace_buf_bytes = 0u;
    uint64_t send_staging_total_bytes = 0u;

    static constexpr uint64_t kMetaSendStagingPerWorkerBytes = 8192u;

    // Offsets relative to regions.d_recv_inbox.offset
    uint64_t inbox_counts_off = 0u;
    uint64_t inbox_meta_off = 0u;
    uint64_t inbox_payload_off = 0u;
    uint64_t inbox_sf_off = 0u;
    uint64_t inbox_chunk_ready_off = 0u;
    uint64_t recv_inbox_total_bytes = 0u;
};

// Host-precomputed DispatchPrivateLayout cached at a compile-time constant offset
// inside d_send_staging. Depends only on immutable startup shape/flags (NOT epoch or
// per-round num_tokens <= num_max_tokens_per_rank) and is never zeroed between rounds,
// eliminating per-core scalar compute_private_layout() at kernel entry.
inline constexpr uint64_t kDispatchHostLayoutMagic = 0x4447444C41593031ULL;  // "DGDLAY01"
inline constexpr uint64_t kDispatchHostLayoutFixedOff =
    static_cast<uint64_t>(kMaxAIVCores) * kSignalStrideBytes +
    static_cast<uint64_t>(kNumCtrlScalars) * kSignalStrideBytes +
    static_cast<uint64_t>(kMaxAIVCores) * kErrorStrideBytes;
static_assert((kDispatchHostLayoutFixedOff % kRegionAlignBytes) == 0u);

__aicore__ constexpr uint32_t dispatch_layout_compile_flags() {
    return (kSplit32WqeMode & 0xfu) |
           ((kSplit32PackedInbox & 0x1u) << 4u) |
           ((kSplit32HideStageA & 0x1u) << 5u) |
           ((kSplit32NoHotAtomics & 0x1u) << 6u) |
           ((kSplit32PackedCapPerSrc & 0x7fffu) << 8u);
}

struct alignas(64) HostCachedDispatchLayout {
    uint64_t magic = 0u;
    uint32_t num_ranks = 0u;
    uint32_t num_experts = 0u;
    uint32_t num_max_tokens_per_rank = 0u;
    uint32_t num_topk = 0u;
    uint32_t hidden = 0u;
    uint32_t compact_return_id = 0u;
    uint32_t split32_mode = 0u;
    uint32_t src_slot_cap_override = 0u;
    uint32_t recv_slot_cap_override = 0u;
    uint32_t send_staging_rows_override = 0u;
    uint32_t payload_batch_rows = 0u;
    uint32_t trace_lane_capacity = 0u;
    uint32_t trace_num_lanes = 0u;
    uint32_t compile_flags = 0u;
    DispatchPrivateLayout layout{};
};
static_assert((sizeof(HostCachedDispatchLayout) % kRegionAlignBytes) == 0u);

// Compile-time constant offset of Split32TxStaticTable[16] right after HostCachedDispatchLayout
// (when kSplit32HideStageA != 0 && R > 1 && split32_mode), allowing TX cores to fire
// Layout + StaticTable + 48 KiB topk_idx DMAs back-to-back at t=0 with zero intervening wait.
inline constexpr uint64_t kDispatchStaticTableFixedOff =
    kDispatchHostLayoutFixedOff + sizeof(HostCachedDispatchLayout);
static_assert((kDispatchStaticTableFixedOff % kRegionAlignBytes) == 0u);

template <typename CachedPtr>
__aicore__ inline bool host_dispatch_layout_matches_ptr(
    CachedPtr c,
    const ShapeConfig& s,
    bool compact_return_id,
    uint32_t src_slot_cap_override,
    uint32_t recv_slot_cap_override,
    uint32_t send_staging_rows_override,
    uint32_t payload_batch_rows,
    uint32_t trace_lane_capacity,
    uint32_t trace_num_lanes,
    bool split32_mode
) {
    const uint32_t eff_lanes = (trace_lane_capacity > 0u) ? trace_num_lanes : 0u;
    return c->magic == kDispatchHostLayoutMagic &&
           c->layout.ok &&
           s.rank < s.num_ranks &&
           s.num_block_slots > 0u &&
           s.num_tokens <= s.num_max_tokens_per_rank &&
           c->num_ranks == s.num_ranks &&
           c->num_experts == s.num_experts &&
           c->num_max_tokens_per_rank == s.num_max_tokens_per_rank &&
           c->num_topk == s.num_topk &&
           c->hidden == s.hidden &&
           c->compact_return_id == (compact_return_id ? 1u : 0u) &&
           c->split32_mode == (split32_mode ? 1u : 0u) &&
           c->src_slot_cap_override == src_slot_cap_override &&
           c->recv_slot_cap_override == recv_slot_cap_override &&
           c->send_staging_rows_override == send_staging_rows_override &&
           c->payload_batch_rows == payload_batch_rows &&
           c->trace_lane_capacity == trace_lane_capacity &&
           c->trace_num_lanes == eff_lanes &&
           c->compile_flags == dispatch_layout_compile_flags();
}

template <typename SrcLayoutPtr>
__aicore__ inline void copy_dispatch_private_layout_from(
    DispatchPrivateLayout& dst, SrcLayoutPtr src
) {
    dst.ok = src->ok;
    dst.compact_return_id = src->compact_return_id;
    dst.split32_mode = src->split32_mode;
    dst.src_slot_cap = src->src_slot_cap;
    dst.recv_slot_cap = src->recv_slot_cap;
    dst.payload_batch_rows = src->payload_batch_rows;
    dst.max_batches_per_src = src->max_batches_per_src;
    dst.send_staging_rows = src->send_staging_rows;
    dst.recv_payload_rows_per_src = src->recv_payload_rows_per_src;
    dst.trace_lane_capacity = src->trace_lane_capacity;
    dst.trace_num_lanes = src->trace_num_lanes;
    dst.meta_entry_bytes = src->meta_entry_bytes;
    dst.row_payload_stride = src->row_payload_stride;
    dst.barrier_slots_off = src->barrier_slots_off;
    dst.ctrl_scalars_off = src->ctrl_scalars_off;
    dst.worker_errors_off = src->worker_errors_off;
    dst.host_layout_off = src->host_layout_off;
    dst.src_expert_count_off = src->src_expert_count_off;
    dst.src_expert_routes_off = src->src_expert_routes_off;
    dst.expert_plan_off = src->expert_plan_off;
    dst.expert_src_prefix_off = src->expert_src_prefix_off;
    dst.batch_meta_src_off = src->batch_meta_src_off;
    dst.batch_sf_src_off = src->batch_sf_src_off;
    dst.phase0_done_off = src->phase0_done_off;
    dst.ready_val_src_off = src->ready_val_src_off;
    dst.static_route_table_off = src->static_route_table_off;
    dst.split32_job_ring_off = src->split32_job_ring_off;
    dst.split32_ticket_ring_off = src->split32_ticket_ring_off;
    dst.meta_send_staging_off = src->meta_send_staging_off;
    dst.send_payload_staging_off = src->send_payload_staging_off;
    dst.trace_buf_off = src->trace_buf_off;
    dst.trace_buf_bytes = src->trace_buf_bytes;
    dst.send_staging_total_bytes = src->send_staging_total_bytes;
    dst.inbox_counts_off = src->inbox_counts_off;
    dst.inbox_meta_off = src->inbox_meta_off;
    dst.inbox_payload_off = src->inbox_payload_off;
    dst.inbox_sf_off = src->inbox_sf_off;
    dst.inbox_chunk_ready_off = src->inbox_chunk_ready_off;
    dst.recv_inbox_total_bytes = src->recv_inbox_total_bytes;
}

namespace detail {

__aicore__ inline bool mul_u64_safe(uint64_t a, uint64_t b, uint64_t& out) {
    const uint64_t a_hi = a >> 32u;
    const uint64_t b_hi = b >> 32u;
    if (a_hi != 0u && b_hi != 0u) return false;
    const uint64_t a_lo = a & 0xffffffffull;
    const uint64_t b_lo = b & 0xffffffffull;
    const uint64_t p_lo = a_lo * b_lo;
    const uint64_t p_mid = a_hi * b_lo + b_hi * a_lo;
    if (p_mid > 0xffffffffull) return false;
    const uint64_t mid_shifted = p_mid << 32u;
    if (p_lo > ~uint64_t{0} - mid_shifted) return false;
    out = p_lo + mid_shifted;
    return true;
}

__aicore__ inline bool alloc_subregion(
    uint64_t& cursor, uint64_t count, uint64_t elem_bytes, uint64_t& out_off
) {
    uint64_t aligned_off = 0u;
    if (!checked_align_up_u64(cursor, kRegionAlignBytes, aligned_off)) return false;
    uint64_t bytes = 0u;
    if (!mul_u64_safe(count, elem_bytes, bytes)) return false;
    uint64_t next = 0u;
    if (!checked_add_u64(aligned_off, bytes, next)) return false;
    out_off = aligned_off;
    cursor = next;
    return true;
}

}  // namespace detail

__aicore__ inline DispatchPrivateLayout compute_private_layout(
    const ShapeConfig& s,
    bool compact_return_id = false,
    uint32_t src_slot_cap_override = 0u,
    uint32_t recv_slot_cap_override = 0u,
    uint32_t send_staging_rows_override = 0u,
    uint32_t payload_batch_rows = kDefaultPayloadBatchRows,
    uint32_t trace_lane_capacity = 0u,
    uint32_t trace_num_lanes = kMaxAIVCores,
    bool split32_mode = false
) {
    DispatchPrivateLayout l{};
    if (!validate_shape(s) || payload_batch_rows == 0u) return l;

    const uint64_t p_tmax = static_cast<uint64_t>(s.num_topk) * s.num_max_tokens_per_rank;
    if (p_tmax == 0u || p_tmax >= (uint64_t{1} << 31u)) return l;

    const uint64_t R = s.num_ranks;
    const uint64_t E = s.num_experts;
    const uint64_t L = s.local_experts();
    if (L == 0u) return l;

    const uint32_t raw_cap = static_cast<uint32_t>(p_tmax);
    // For large worlds (R >= 32, e.g. EP64 Tmax=1024), cap per-source total inbox capacity at
    // 3072 rows so d_recv_inbox stays ~1.0 GiB < TileXR 2 GiB limit.
    // In split32_mode:
    //   - Legacy (kSplit32PackedInbox == 0): each (e_local, src) gets cap_per_exp = 3072 / L (512 @ L=6).
    //   - Packed (kSplit32PackedInbox != 0): each src shares one contiguous [R, cap_per_src] inbox
    //     across all L experts (default cap_per_src = 1024 -> 3x smaller inbox & 2x single-expert cap).
    const uint32_t default_cap = split32_mode
        ? ((kSplit32PackedInbox != 0u)
               ? ((s.num_ranks >= 32u && raw_cap > kSplit32PackedCapPerSrc)
                      ? kSplit32PackedCapPerSrc
                      : raw_cap)
               : ((s.num_ranks >= 32u && raw_cap > 3072u / static_cast<uint32_t>(L))
                      ? (3072u / static_cast<uint32_t>(L))
                      : raw_cap))
        : ((s.num_ranks >= 32u && raw_cap > 3072u) ? 3072u : raw_cap);
    if (default_cap == 0u) return l;
    l.compact_return_id = compact_return_id;
    l.split32_mode = split32_mode;
    l.src_slot_cap = (src_slot_cap_override > 0u) ? src_slot_cap_override : default_cap;
    l.recv_slot_cap = (recv_slot_cap_override > 0u) ? recv_slot_cap_override : default_cap;
    l.payload_batch_rows = payload_batch_rows;
    l.meta_entry_bytes = compact_return_id ? sizeof(WireRoute16) : sizeof(uint64_t);
    l.row_payload_stride = row_payload_stride_bytes(s.hidden);

    // Multi-rank push inbox needs per-source payload capacity.
    l.recv_payload_rows_per_src = (R > 1u)
        ? (split32_mode
               ? ((kSplit32PackedInbox != 0u)
                      ? l.recv_slot_cap
                      : static_cast<uint32_t>(L * l.recv_slot_cap))
               : default_cap)
        : 0u;
    l.max_batches_per_src = (R > 1u) ? ceil_div_u32(l.recv_payload_rows_per_src, payload_batch_rows) : 0u;
    l.send_staging_rows = (R > 1u) ? send_staging_rows_override : 0u;
    l.trace_lane_capacity = trace_lane_capacity;
    l.trace_num_lanes = (trace_lane_capacity > 0u) ? trace_num_lanes : 0u;

    // 1. Sub-regions inside d_send_staging
    uint64_t c_send = 0u;
    if (!detail::alloc_subregion(c_send, kMaxAIVCores, kSignalStrideBytes, l.barrier_slots_off)) return l;
    if (!detail::alloc_subregion(c_send, kNumCtrlScalars, kSignalStrideBytes, l.ctrl_scalars_off)) return l;
    if (!detail::alloc_subregion(c_send, kMaxAIVCores, kErrorStrideBytes, l.worker_errors_off)) return l;
    if (!detail::alloc_subregion(c_send, 1u, sizeof(HostCachedDispatchLayout), l.host_layout_off)) return l;
    if constexpr (kSplit32HideStageA != 0u) {
        if (R > 1u && split32_mode) {
            if (!detail::alloc_subregion(c_send, kSplit32TxWorkers, sizeof(Split32TxStaticTable),
                                         l.static_route_table_off)) {
                return l;
            }
        }
    }
    if (!detail::alloc_subregion(c_send, E, sizeof(uint32_t), l.src_expert_count_off)) return l;

    uint64_t e_slots = 0u;
    if (!detail::mul_u64_safe(E, l.src_slot_cap, e_slots)) return l;
    if (!detail::alloc_subregion(c_send, e_slots, sizeof(SrcRouteEntry), l.src_expert_routes_off)) return l;
    if (!detail::alloc_subregion(c_send, L, sizeof(ExpertPlanEntry), l.expert_plan_off)) return l;

    uint64_t l_rp1 = 0u;
    if (!detail::mul_u64_safe(L, R + 1u, l_rp1)) return l;
    if (!detail::alloc_subregion(c_send, l_rp1, sizeof(uint32_t), l.expert_src_prefix_off)) return l;

    if (R > 1u) {
        // Each (peer, seq) or (peer, e_local, row) is immutable until DEnd.
        if (!compact_return_id && R <= kArrivalRanks && L <= kFastWqeMaxLocalExperts) {
            const uint64_t batch_rows_total = split32_mode ? (R * L * l.src_slot_cap) : (R * default_cap);
            if (!detail::alloc_subregion(c_send, batch_rows_total, sizeof(uint64_t), l.batch_meta_src_off)) return l;
            if (!split32_mode || kSplit32WqeMode >= 2u) {
                const uint64_t sf_elem_bytes = (split32_mode && kSplit32WqeMode >= 2u)
                    ? static_cast<uint64_t>(split32_sf_meta_stride_bytes(static_cast<uint32_t>(sf1_row_bytes(s.hidden))))
                    : sf1_row_bytes(s.hidden);
                if (!detail::alloc_subregion(c_send, batch_rows_total, sf_elem_bytes, l.batch_sf_src_off)) return l;
            }
        }
        if (split32_mode) {
            if (!detail::alloc_subregion(c_send, kSplit32TxWorkers, kSplit32ReadyStrideBytes, l.phase0_done_off)) return l;
            if (!detail::alloc_subregion(c_send,
                                         static_cast<uint64_t>(kSplit32TxWorkers) * kSplit32MaxReadyValsPerWorker,
                                         sizeof(uint64_t), l.ready_val_src_off)) {
                return l;
            }
            if constexpr (kSplit32HideStageA == 0u) {
                if (!detail::alloc_subregion(c_send, kSplit32TxWorkers, sizeof(Split32TxStaticTable),
                                             l.static_route_table_off)) {
                    return l;
                }
            }
            if (!detail::alloc_subregion(c_send, kSplit32JobRingDepth, sizeof(Split32BlockJob),
                                         l.split32_job_ring_off)) {
                return l;
            }
            if (!detail::alloc_subregion(c_send,
                                         static_cast<uint64_t>(kSplit32PoolSize) * kSplit32HelperRingDepth,
                                         sizeof(Split32TicketSlot), l.split32_ticket_ring_off)) {
                return l;
            }
        }
        if (!detail::alloc_subregion(c_send, kMaxAIVCores, DispatchPrivateLayout::kMetaSendStagingPerWorkerBytes,
                                     l.meta_send_staging_off)) {
            return l;
        }
    }
    if (!detail::alloc_subregion(c_send, l.send_staging_rows, l.row_payload_stride, l.send_payload_staging_off)) {
        return l;
    }
    if (l.trace_lane_capacity > 0u) {
        if (l.trace_num_lanes == 0u || l.trace_num_lanes > kMaxAIVCores) return l;
        const uint64_t tbytes = trace_buffer_bytes(l.trace_num_lanes, l.trace_lane_capacity);
        if (!detail::alloc_subregion(c_send, tbytes, 1u, l.trace_buf_off)) return l;
        l.trace_buf_bytes = tbytes;
    }
    if (!checked_align_up_u64(c_send, kRegionAlignBytes, l.send_staging_total_bytes)) return l;

    // 2. Sub-regions inside d_recv_inbox
    uint64_t c_recv = 0u;
    uint64_t r_l = 0u;
    if (!detail::mul_u64_safe(R, L, r_l)) return l;
    if (!split32_mode) {
        if (!detail::alloc_subregion(c_recv, r_l, sizeof(uint64_t), l.inbox_counts_off)) return l;
    }

    uint64_t meta_slots = 0u;
    if (split32_mode && kSplit32PackedInbox != 0u) {
        if (!detail::mul_u64_safe(R, l.recv_slot_cap, meta_slots)) return l;
    } else {
        if (!detail::mul_u64_safe(r_l, l.recv_slot_cap, meta_slots)) return l;
    }
    if (!detail::alloc_subregion(c_recv, meta_slots, l.meta_entry_bytes, l.inbox_meta_off)) return l;

    uint64_t r_payload_rows = 0u;
    if (!detail::mul_u64_safe(R, l.recv_payload_rows_per_src, r_payload_rows)) return l;
    if (split32_mode && kSplit32WqeMode == 1u) {
        // Interleaved [X (H bytes), SF (sf_bytes)] per row (5280 B/row at H=5120, 32B-aligned).
        if (!detail::alloc_subregion(c_recv, r_payload_rows, l.row_payload_stride, l.inbox_payload_off)) return l;
        l.inbox_sf_off = l.inbox_payload_off + s.hidden;
    } else if (split32_mode && kSplit32WqeMode >= 2u) {
        // Separated X + packed [SF (sf_bytes) | Meta (8 B) | pad] (192 B/row at H=5120, 32B-aligned).
        if (!detail::alloc_subregion(c_recv, r_payload_rows, s.hidden, l.inbox_payload_off)) return l;
        const uint64_t sfm_stride =
            static_cast<uint64_t>(split32_sf_meta_stride_bytes(static_cast<uint32_t>(sf1_row_bytes(s.hidden))));
        if (!detail::alloc_subregion(c_recv, r_payload_rows, sfm_stride, l.inbox_sf_off)) return l;
    } else {
        if (!detail::alloc_subregion(c_recv, r_payload_rows, s.hidden, l.inbox_payload_off)) return l;
        if (!detail::alloc_subregion(c_recv, r_payload_rows, sf1_row_bytes(s.hidden), l.inbox_sf_off)) return l;
    }

    if (split32_mode) {
        // 64 B isolated per-(e_local, src) 8 B count-in-Ready slots (6 * 64 * 64 B = 24 KiB).
        if (!detail::alloc_subregion(c_recv, r_l, kSplit32ReadyStrideBytes, l.inbox_chunk_ready_off)) return l;
    } else {
        uint64_t r_batches = 0u;
        if (!detail::mul_u64_safe(R, l.max_batches_per_src, r_batches)) return l;
        if (!detail::alloc_subregion(c_recv, r_batches, kSignalStrideBytes, l.inbox_chunk_ready_off)) return l;
    }

    if (!checked_align_up_u64(c_recv, kRegionAlignBytes, l.recv_inbox_total_bytes)) return l;

    l.ok = true;
    return l;
}

// -----------------------------------------------------------------------------
// Communication address & bounds helpers (MM-014 explicit payload base)
// -----------------------------------------------------------------------------

__aicore__ inline bool remote_address(
    const CommChannelDesc& ch, bool ctrl, uint64_t offset, uint64_t bytes, uint64_t& out_addr
) {
    if (ch.explicit_payload_base != 1u || ch.remote_reg_base == 0u) return false;
    const uint64_t area_off = ctrl ? ch.remote_ctrl_offset : ch.remote_active_offset;
    const uint64_t area_bytes = ctrl ? ch.remote_ctrl_bytes : ch.remote_active_bytes;
    uint64_t area_end = 0u;
    if (!checked_add_u64(area_off, area_bytes, area_end) || area_end > ch.remote_reg_bytes) return false;
    uint64_t rel_end = 0u;
    if (!checked_add_u64(offset, bytes, rel_end) || rel_end > area_bytes) return false;
    uint64_t reg_off = 0u;
    if (!checked_add_u64(area_off, offset, reg_off)) return false;
    return checked_add_u64(ch.remote_reg_base, reg_off, out_addr);
}

__aicore__ inline bool registered_source(const CommChannelDesc& ch, uint64_t addr, uint64_t bytes) {
    if (bytes == 0u) return true;
    if (ch.local_reg_base == 0u || addr < ch.local_reg_base) return false;
    uint64_t end = 0u;
    uint64_t reg_end = 0u;
    if (!checked_add_u64(addr, bytes, end)) return false;
    if (!checked_add_u64(ch.local_reg_base, ch.local_reg_bytes, reg_end)) return false;
    return end <= reg_end;
}

__aicore__ inline const CommChannelDesc* find_dispatch_channel(
    const RunConfig& run, CommDirection dir, uint32_t peer_rank
) {
    if (run.comm_channels_ptr == 0u || run.num_comm_channels == 0u) return nullptr;
    const auto* channels = reinterpret_cast<const CommChannelDesc*>(static_cast<uintptr_t>(run.comm_channels_ptr));
    for (uint32_t i = 0u; i < run.num_comm_channels; ++i) {
        const auto& c = channels[i];
        if (c.owner_pool == static_cast<uint32_t>(PoolId::kD) &&
            c.direction == static_cast<uint32_t>(dir) &&
            c.peer_rank == peer_rank) {
            return &c;
        }
    }
    return nullptr;
}

// -----------------------------------------------------------------------------
// Host startup validation & private-region reset helper
// -----------------------------------------------------------------------------

#ifndef __CCE__

inline PoolPrivateSizes recommended_dispatch_private_sizes(
    const ShapeConfig& shape,
    bool compact_return_id = false,
    uint32_t src_slot_cap = 0u,
    uint32_t recv_slot_cap = 0u,
    uint32_t send_staging_rows = 0u,
    uint32_t payload_batch_rows = kDefaultPayloadBatchRows,
    uint32_t trace_lane_capacity = 0u,
    uint32_t trace_num_lanes = kMaxAIVCores,
    bool split32_mode = false
) {
    PoolPrivateSizes priv{};
    const auto layout = compute_private_layout(
        shape, compact_return_id, src_slot_cap, recv_slot_cap, send_staging_rows,
        payload_batch_rows, trace_lane_capacity, trace_num_lanes, split32_mode);
    if (layout.ok) {
        priv.d_send_staging_bytes = layout.send_staging_total_bytes;
        priv.d_recv_inbox_bytes = layout.recv_inbox_total_bytes;
    }
    return priv;
}

inline bool populate_host_dispatch_layout(
    HostCachedDispatchLayout& out,
    const ShapeConfig& shape,
    bool compact_return_id = false,
    uint32_t src_slot_cap = 0u,
    uint32_t recv_slot_cap = 0u,
    uint32_t send_staging_rows = 0u,
    uint32_t payload_batch_rows = kDefaultPayloadBatchRows,
    uint32_t trace_lane_capacity = 0u,
    uint32_t trace_num_lanes = kMaxAIVCores,
    bool split32_mode = false
) {
    out = HostCachedDispatchLayout{};
    const auto l = compute_private_layout(
        shape, compact_return_id, src_slot_cap, recv_slot_cap, send_staging_rows,
        payload_batch_rows, trace_lane_capacity, trace_num_lanes, split32_mode);
    if (!l.ok || l.host_layout_off != kDispatchHostLayoutFixedOff) return false;
    out.magic = kDispatchHostLayoutMagic;
    out.num_ranks = shape.num_ranks;
    out.num_experts = shape.num_experts;
    out.num_max_tokens_per_rank = shape.num_max_tokens_per_rank;
    out.num_topk = shape.num_topk;
    out.hidden = shape.hidden;
    out.compact_return_id = compact_return_id ? 1u : 0u;
    out.split32_mode = split32_mode ? 1u : 0u;
    out.src_slot_cap_override = src_slot_cap;
    out.recv_slot_cap_override = recv_slot_cap;
    out.send_staging_rows_override = send_staging_rows;
    out.payload_batch_rows = payload_batch_rows;
    out.trace_lane_capacity = trace_lane_capacity;
    out.trace_num_lanes = (trace_lane_capacity > 0u) ? trace_num_lanes : 0u;
    out.compile_flags = dispatch_layout_compile_flags();
    out.layout = l;
    return true;
}

inline void reset_dispatch_private_host(void* workspace_base, const RegionTable& rt) {
    if (workspace_base == nullptr) return;
    auto* base = static_cast<uint8_t*>(workspace_base);
    if (rt.d_send_staging.bytes > 0u) {
        std::memset(base + rt.d_send_staging.offset, 0, static_cast<size_t>(rt.d_send_staging.bytes));
    }
    if (rt.d_recv_inbox.bytes > 0u) {
        std::memset(base + rt.d_recv_inbox.offset, 0, static_cast<size_t>(rt.d_recv_inbox.bytes));
    }
}

inline void validate_dispatch_config(
    const RunConfig& run,
    bool require_comm_table = true,
    uint32_t src_slot_cap = 0u,
    uint32_t recv_slot_cap = 0u,
    uint32_t send_staging_rows = 0u,
    uint32_t payload_batch_rows = kDefaultPayloadBatchRows,
    uint32_t trace_lane_capacity = 0u
) {
    validate_run_config(run, require_comm_table);

    const uint32_t d_workers = run.pool_map.pool_size[static_cast<uint32_t>(PoolId::kD)];
    if (d_workers == 0u || d_workers > kMaxAIVCores) {
        throw std::invalid_argument("Dispatch requires pool_size[kD] in [1, 64]");
    }

    const auto& s = run.shape;
    if (s.num_tokens > 0u) {
        if (run.input_x == 0u || run.input_x_sf == 0u || run.topk_idx == 0u || run.topk_weights == 0u) {
            throw std::invalid_argument("Dispatch input pointers must be non-null when num_tokens > 0");
        }
        uint64_t end = 0u;
        if (!checked_add_u64(run.input_x, static_cast<uint64_t>(s.num_tokens) * s.hidden, end) ||
            !checked_add_u64(run.input_x_sf, static_cast<uint64_t>(s.num_tokens) * sf1_row_bytes(s.hidden), end) ||
            !checked_add_u64(run.topk_idx, static_cast<uint64_t>(s.num_tokens) * s.num_topk * sizeof(int64_t), end) ||
            !checked_add_u64(run.topk_weights, static_cast<uint64_t>(s.num_tokens) * s.num_topk * sizeof(float), end)) {
            throw std::invalid_argument("Dispatch input pointer range overflow");
        }
    }

    const bool split32 = is_split32_16tx16rx(run);
    const uint32_t eff_trace_cap =
        (trace_lane_capacity > 0u) ? trace_lane_capacity
                                   : (is_trace_enabled(run) ? kDefaultTraceLaneCapacity : 0u);
    const auto layout = compute_private_layout(
        s, is_compact_return_id(run), src_slot_cap, recv_slot_cap, send_staging_rows,
        payload_batch_rows, eff_trace_cap, d_workers, split32);
    if (!layout.ok) {
        throw std::invalid_argument("Dispatch private layout overflow");
    }
    if (run.regions.d_send_staging.bytes < layout.send_staging_total_bytes ||
        run.regions.d_recv_inbox.bytes < layout.recv_inbox_total_bytes) {
        throw std::invalid_argument("Dispatch d_send_staging or d_recv_inbox smaller than required");
    }

    if (split32) {
        if (d_workers != kSplit32PoolSize || s.num_ranks != kSplit32Ranks ||
            s.local_experts() == 0u || s.local_experts() > kFastWqeMaxLocalExperts ||
            is_compact_return_id(run) || !is_tilexr_fast_wqe_enabled(run)) {
            throw std::invalid_argument("Split32 16TX+16RX mode requires N_D=32, R=64, L<=16, non-compact Fast-WQE");
        }
        if (!require_comm_table) return;
        if (run.num_comm_channels < kSplit32NumSqs) {
            throw std::invalid_argument("Split32 16TX+16RX mode requires 31 indexed SQ channels at [0..30]");
        }
        const auto* channels = reinterpret_cast<const CommChannelDesc*>(static_cast<uintptr_t>(run.comm_channels_ptr));
        for (uint32_t idx = 0u; idx < kSplit32NumSqs; ++idx) {
            const auto& c = channels[idx];
            const uint32_t w = idx / kSplit32MaxSqsPerTx;
            if (c.owner_pool != static_cast<uint32_t>(PoolId::kD) ||
                c.direction != static_cast<uint32_t>(CommDirection::kDispatchInput) ||
                c.owner_worker_id != w ||
                !comm_backend_uses_qp(c.backend) ||
                c.channel_handle == 0u || c.queue_depth < kBatchMinBbs + 2u) {
                throw std::invalid_argument("Split32 SQ channel layout invalid at index [0..30]");
            }
            uint64_t addr = 0u;
            if (!remote_address(c, false, 0u, layout.recv_inbox_total_bytes, addr)) {
                throw std::invalid_argument("Split32 SQ remote inbox bounds invalid");
            }
            if (!registered_source(c, run.workspace_base + run.regions.d_send_staging.offset,
                                   layout.send_staging_total_bytes)) {
                throw std::invalid_argument("Split32 d_send_staging not registered");
            }
            if (s.num_tokens > 0u) {
                if (!registered_source(c, run.input_x, static_cast<uint64_t>(s.num_tokens) * s.hidden) ||
                    !registered_source(c, run.input_x_sf,
                                       static_cast<uint64_t>(s.num_tokens) * sf1_row_bytes(s.hidden))) {
                    throw std::invalid_argument("Split32 input_x/input_x_sf not registered");
                }
            }
        }
        return;
    }

    if (batch_metadata(run) &&
        (is_compact_return_id(run) || s.num_ranks <= 1u || s.num_ranks > kArrivalRanks ||
         s.local_experts() > kFastWqeMaxLocalExperts || payload_batch_rows != kDefaultPayloadBatchRows ||
         layout.src_slot_cap != layout.recv_slot_cap || layout.recv_slot_cap < layout.recv_payload_rows_per_src)) {
        throw std::invalid_argument("Batch metadata requires dynamic blocks and full 8-byte source partitions");
    }
    if (!require_comm_table || s.num_ranks <= 1u) return;

    const auto* channels = reinterpret_cast<const CommChannelDesc*>(static_cast<uintptr_t>(run.comm_channels_ptr));
    struct QpKey {
        uint32_t dev;
        uint32_t dom;
        uint32_t sq;
        uint32_t cq;
    };
    QpKey worker_qps[kMaxAIVCores][kMaxDataQueuesPerWorker]{};
    uint32_t worker_qp_counts[kMaxAIVCores]{};

    for (uint32_t peer = 0u; peer < s.num_ranks; ++peer) {
        if (peer == s.rank) continue;

        const CommChannelDesc* data_ch = nullptr;
        const CommChannelDesc* abort_ch = nullptr;
        for (uint32_t i = 0u; i < run.num_comm_channels; ++i) {
            const auto& c = channels[i];
            if (c.owner_pool != static_cast<uint32_t>(PoolId::kD) || c.peer_rank != peer) continue;
            if (c.direction == static_cast<uint32_t>(CommDirection::kDispatchInput)) {
                if (data_ch != nullptr) throw std::invalid_argument("Dispatch duplicate peer data channel");
                data_ch = &c;
            } else if (c.direction == static_cast<uint32_t>(CommDirection::kAbortControl)) {
                if (abort_ch != nullptr) throw std::invalid_argument("Dispatch duplicate peer abort channel");
                abort_ch = &c;
            }
        }
        if (data_ch == nullptr) throw std::invalid_argument("Dispatch missing peer data channel");
        if (data_ch->backend > static_cast<uint32_t>(CommBackend::kTileXrUrma)) {
            throw std::invalid_argument("Dispatch unsupported data backend");
        }
        if (data_ch->owner_worker_id >= d_workers) {
            throw std::invalid_argument("Dispatch data channel owner_worker_id out of range");
        }
        uint64_t addr = 0u;
        if (!remote_address(*data_ch, false, 0u, layout.recv_inbox_total_bytes, addr)) {
            throw std::invalid_argument("Dispatch remote inbox bounds invalid");
        }
        if (batch_metadata(run)) {
            const bool supported = comm_backend_uses_qp(data_ch->backend)
                ? is_tilexr_fast_wqe_enabled(run) && is_urma_peermem_meta_enabled(run) &&
                  data_ch->queue_depth >= kBatchMinBbs + 2u && abort_ch &&
                  abort_ch->backend == static_cast<uint32_t>(CommBackend::kMte)
                : data_ch->backend == static_cast<uint32_t>(CommBackend::kMte) &&
                  data_ch->explicit_payload_base == 1u;
            if (!supported) throw std::invalid_argument("Batch metadata requires MTE push or registered Fast-WQE");
        }
        if (comm_backend_uses_qp(data_ch->backend)) {
            if (data_ch->channel_handle == 0u || data_ch->queue_depth == 0u) {
                throw std::invalid_argument("Dispatch QP channel missing handle or depth");
            }
            const bool staging_reg = registered_source(
                *data_ch,
                run.workspace_base + run.regions.d_send_staging.offset,
                layout.send_staging_total_bytes);
            if (!staging_reg) {
                throw std::invalid_argument("Dispatch d_send_staging not registered for QP backend");
            }
            if (s.num_tokens > 0u) {
                const bool x_reg =
                    registered_source(*data_ch, run.input_x, static_cast<uint64_t>(s.num_tokens) * s.hidden) &&
                    registered_source(*data_ch, run.input_x_sf,
                                      static_cast<uint64_t>(s.num_tokens) * sf1_row_bytes(s.hidden));
                if (!x_reg && (batch_metadata(run) || layout.send_staging_rows == 0u)) {
                    throw std::invalid_argument(
                        "Dispatch input_x/input_x_sf not registered and send_payload_staging is empty (MM-014)");
                }
            }
            // Track distinct physical QPs per worker (up to kMaxDataQueuesPerWorker, e.g. Network + FullMesh).
            const uint32_t w = data_ch->owner_worker_id;
            bool found_qp = false;
            for (uint32_t q = 0u; q < worker_qp_counts[w]; ++q) {
                const auto& k = worker_qps[w][q];
                if (k.dev == data_ch->device_id && k.dom == data_ch->domain_id &&
                    k.sq == data_ch->physical_sq_id && k.cq == data_ch->physical_cq_id) {
                    found_qp = true;
                    break;
                }
            }
            if (!found_qp) {
                if (worker_qp_counts[w] >= kMaxDataQueuesPerWorker) {
                    throw std::invalid_argument("Dispatch worker exceeds kMaxDataQueuesPerWorker distinct data QPs");
                }
                worker_qps[w][worker_qp_counts[w]++] =
                    QpKey{data_ch->device_id, data_ch->domain_id, data_ch->physical_sq_id, data_ch->physical_cq_id};
            }
        }

        if (abort_ch != nullptr) {
            if (abort_ch->backend > static_cast<uint32_t>(CommBackend::kTileXrUrma)) {
                throw std::invalid_argument("Dispatch unsupported abort backend");
            }
            if (abort_ch->owner_worker_id >= d_workers) {
                throw std::invalid_argument("Dispatch abort channel owner_worker_id out of range");
            }
            if (!remote_address(*abort_ch, true, static_cast<uint64_t>(s.rank) * kSignalStrideBytes, 4u, addr)) {
                throw std::invalid_argument("Dispatch abort channel remote PeerAbort bounds invalid");
            }
            if (comm_backend_uses_qp(abort_ch->backend)) {
                if (abort_ch->channel_handle == 0u || abort_ch->queue_depth == 0u) {
                    throw std::invalid_argument("Dispatch abort QP missing handle or depth");
                }
                if (comm_backend_uses_qp(data_ch->backend) &&
                    abort_ch->device_id == data_ch->device_id &&
                    abort_ch->domain_id == data_ch->domain_id &&
                    (abort_ch->physical_sq_id == data_ch->physical_sq_id ||
                     abort_ch->physical_cq_id == data_ch->physical_cq_id)) {
                    throw std::invalid_argument("Dispatch abort QP must not share SQ/CQ with data QP");
                }
            }
        }
    }
}

#endif  // !__CCE__

}  // namespace deep_gemm::megamoe_pooled::dispatch
