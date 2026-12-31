#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// MegaMoE v2 GMM pool decentralized lock-free Block-Job Ring scheduler and state machine.
//
// Design (aligned with MM-001..MM-017 and P0+P1 Ascend A5 performance optimization):
//   - Two-level decentralized dispatch eliminates single-core SPSC serialization:
//       * Worker 0 (or external AIV dispatcher) manages block-level lifecycle
//         (PlanReady/XReady/ExpertBlockCount/DEnd, full-L W1Ready/W2Ready, GDone, GEnd,
//         first-error publication) and publishes coarse GmmBlockJob entries.
//       * ALL N_G AIC cores (including AIC 0 when >= 2 jobs are active) claim N512 tiles
//         in parallel via 128 B isolated hardware atomic counters (claim_dom0 / claim_dom1),
//         preserving Dual Locality Domain L2 affinity with automatic cross-domain work stealing.
//   - Dual-layer deferred Fixpipe support (P1 / Opt-4): AicTileExecutor can attach
//     &job.done_tiles to PendingFix so PIPE_FIX retirement, GUReady/ZReady release, and
//     done_tiles atomic increment overlap behind the next tile's MTE2/MMA without ever
//     violating MM-002 (GDone/WFree wait until all tiles' PIPE_FIX + signals retire).
//   - Ring wraparound ABA safety: kGmmJobRingCap = 256 (0 wraparounds up to 128 blocks),
//     plus lazy per-worker cursor tracking when job_tail >= kGmmJobRingCap.

#include <cstddef>
#include <cstdint>

#include <deep_gemm/megamoe_pooled/common.hpp>
#include <deep_gemm/megamoe_pooled/wsg_unified_scheduler.hpp>

#ifdef __CCE__
#include <simt_api/asc_simt.h>
#endif

namespace deep_gemm::megamoe_pooled {

#ifdef __CCE__
// 1-warp (32-lane) SIMT parallel poll of all active AICs' atomic-free SPSC (done_seq, want_seq)
// packed as a single 64-bit word per 128 B slot.
// Only lanes set in active_mask issue a single 64-bit asc_ldcg; writes unpacked pairs to ub_out:
//   ub_out[lane]        = done_seq (low 32 bits)
//   ub_out[32u + lane]  = want_seq (high 32 bits)
__simt_vf__ __aicore__ __launch_bounds__(32) inline void vf_gmm_poll_spsc_status(
    __gm__ uint64_t* spsc_status_base, uint32_t active_mask, __ubuf__ uint32_t* ub_out
) {
    constexpr uint32_t kSigWords64 = static_cast<uint32_t>(kSignalStrideBytes / sizeof(uint64_t));
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
    uint64_t packed = 0ull;
    if (((active_mask >> lane) & 1u) != 0u) {
        packed = asc_ldcg(spsc_status_base + lane * kSigWords64);
    }
    ub_out[lane] = static_cast<uint32_t>(packed);
    ub_out[32u + lane] = static_cast<uint32_t>(packed >> 32u);
}

struct alignas(64) Spsc1WSimtPollUb {
    uint32_t prev_done[32];  // 128 B
    uint32_t push_lo[32];    // 128 B
    uint32_t push_hi[32];    // 128 B
    uint32_t push_idx[32];   // 128 B
    uint32_t chg_mask;       // 4 B
    uint32_t pad[15];
};
static_assert(sizeof(Spsc1WSimtPollUb) == 576u);

__simt_vf__ __aicore__ __launch_bounds__(32) inline void vf_spsc1w_simt_poll_init(
    __ubuf__ Spsc1WSimtPollUb* ub
) {
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
    ub->prev_done[lane] = 0u;
    if (lane == 0u) ub->chg_mask = 0u;
}

__simt_vf__ __aicore__ __launch_bounds__(32) inline void vf_spsc1w_simt_poll(
    uint64_t status_base, uint32_t active_mask, __ubuf__ Spsc1WSimtPollUb* ub
) {
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
    const bool act = ((active_mask >> lane) & 1u) != 0u;
    uint32_t cur = 0u;
    bool chg = false;
    if (act) {
        auto* const ptr = reinterpret_cast<__gm__ uint32_t*>(
            static_cast<uintptr_t>(status_base + static_cast<uint64_t>(lane) * kSignalStrideBytes));
        const uint32_t prev = ub->prev_done[lane];
        cur = asc_ldcg(ptr);
        chg = (cur > prev);
        if (chg) ub->prev_done[lane] = cur;
    }
    const uint32_t mask = asc_ballot(chg);
    if (lane == 0u) ub->chg_mask = mask;
}

__simt_vf__ __aicore__ __launch_bounds__(32) inline void vf_spsc1w_simt_push64(
    __gm__ uint64_t* ring64_base, uint32_t push_mask, __ubuf__ Spsc1WSimtPollUb* ub
) {
    constexpr uint32_t kRingStrideU64 = static_cast<uint32_t>(kSignalStrideBytes / sizeof(uint64_t));
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
    if (((push_mask >> lane) & 1u) != 0u) {
        const uint64_t word = static_cast<uint64_t>(ub->push_lo[lane]) |
                              (static_cast<uint64_t>(ub->push_hi[lane]) << 32u);
        asc_stcg(reinterpret_cast<__gm__ unsigned long int*>(
                     ring64_base + lane * kRingStrideU64 + ub->push_idx[lane]),
                 static_cast<unsigned long int>(word));
    }
}
#endif

inline constexpr uint32_t kGmmJobRingCap = 256u;
inline constexpr uint32_t kGmmJobRingMask = kGmmJobRingCap - 1u;
static_assert((kGmmJobRingCap & kGmmJobRingMask) == 0u);

// Single-ring bounded-admission watermark policy for Routed GMM1 -> SwiGLU -> GMM2 -> Combine:
//   - Shared GMM1 & Shared GMM2 always stay at Priority 1 (unchanged) so Dispatch startup
//     windows are completely filled with zero tail spillover.
//   - Routed jobs share the single lock-free FIFO ring (eliminating mid-block tearing and
//     per-step DDR claim scans), bounded to `routed_cap` in-flight blocks so GMM1 never
//     floods the ring ahead of GMM2.
//   - Once runnable Routed GMM2 blocks reach >= kGmm2WatermarkHi (default 3, ~30 N512 tiles),
//     the dispatcher enters a contiguous GMM2 burst (feeding Combine early with full W2 L2 reuse)
//     until the ready batch drains; after DEnd, <= 8 tail GMM1 blocks drain first to hide SwiGLU.
#ifndef MEGAMOE_POOLED_GMM2_WATERMARK_HI
#define MEGAMOE_POOLED_GMM2_WATERMARK_HI 3u
#endif
#ifndef MEGAMOE_POOLED_ROUTED_ACTIVE_CAP
#define MEGAMOE_POOLED_ROUTED_ACTIVE_CAP 0u
#endif

inline constexpr uint32_t kGmm2WatermarkHi = MEGAMOE_POOLED_GMM2_WATERMARK_HI;
inline constexpr uint32_t kRoutedActiveCapOverride = MEGAMOE_POOLED_ROUTED_ACTIVE_CAP;
static_assert(kGmm2WatermarkHi >= 1u);

enum class GmmTaskFlags : uint32_t {
    kNone = 0u,
    kIsLastWeightReader = 1u << 0,
    kIsCrossDomainSteal = 1u << 1,
    kSafeWeightDrop = 1u << 2,
    kAllActReady = 1u << 3,
};

inline constexpr uint32_t kSpscQueueDepth = 4u;
inline constexpr uint32_t kSpscQueueMask = kSpscQueueDepth - 1u;
inline constexpr uint32_t kSpscMaxInflight = 2u;
static_assert((kSpscQueueDepth & kSpscQueueMask) == 0u && kSpscQueueDepth > kSpscMaxInflight);

// Bit 27 (134217728): 1-Word 64-bit lock-free SPSC ring (8 x uint64_t inside spsc_slots[w][0].words[0..7],
// default depth = 3, 1 load64 pop. The producer uses store64 or an opt-in 4 KiB mirror.
inline constexpr uint32_t kSpsc1WQueueDepth = kUnifiedRingCap;
inline constexpr uint32_t kSpsc1WQueueMask = kSpsc1WQueueDepth - 1u;
inline constexpr uint32_t kSpsc1WMaxInflight = 3u;
inline constexpr uint32_t kSpsc1WLayerShutdown = 3u;
static_assert((kSpsc1WQueueDepth & kSpsc1WQueueMask) == 0u && kSpsc1WQueueDepth > kSpsc1WMaxInflight);
static_assert(kSpsc1WQueueDepth <= 16u, "1-word SPSC ring fits inside one 128B GmmSpscSlot");

// Avoid alignas(>8) on device stack structs (Bisheng 15.0.5 AIC stack alignment quirk).
struct GmmTask {
    uint32_t slot;        // Row-block slot s = b % B
    uint32_t gen;         // Generation g = 1 + b / B
    uint32_t b;           // Logical block id
    uint32_t layer;       // 1 = GMM1, 2 = GMM2
    uint32_t kind;        // 0 = routed, 1 = shared
    uint32_t expert;      // Local expert id [0, L), or kNone for shared
    uint32_t first;       // Shared local token start (MM-012) or routed expert first row
    uint32_t valid;       // Valid rows in [1, kBlockM]
    uint32_t n_tile;      // Output N512 tile index (a for GMM1, j for GMM2)
    uint32_t flags;       // GmmTaskFlags
    uint32_t reserved[6];
};
static_assert(sizeof(GmmTask) == 64u);

struct GmmDoneRecord {
    uint32_t slot;
    uint32_t gen;
    uint32_t layer;
    uint32_t n_tile;
    uint32_t err_code;      // ErrorCode::kOk if succeeded
    uint32_t err_obj_kind;  // ObjectKind
    uint32_t err_obj_id;
    uint32_t err_expected;
    uint32_t err_observed;
    uint32_t reserved[7];
};
static_assert(sizeof(GmmDoneRecord) == 64u);

struct GmmBlockJobMeta {
    uint32_t slot;
    uint32_t gen;
    uint32_t b;
    uint32_t expert;
    uint32_t first;
    uint32_t valid;
    uint32_t num_tiles;
    uint32_t split_n;
    uint32_t layer;     // 1 = GMM1, 2 = GMM2
    uint32_t kind;      // 0 = routed, 1 = shared
    uint32_t flags;     // GmmTaskFlags
    uint32_t allow_w0;  // 1 if worker 0 may execute tiles from this job without risking ActReady stall
};

static_assert(kBlockM <= 511u, "valid fits in 9 bits");

__aicore__ inline uint64_t pack_u32_pair(uint32_t lo, uint32_t hi) {
    return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32u);
}

inline constexpr uint32_t kGmmClaimDoneSentinel = 0x80000000u;

// 128 B cache-line-isolated block-layer job entry (512 B total: metadata + dom0 claim + dom1 claim + done).
// claim_dom0 is initialized to (kGmmClaimDoneSentinel - split_n); claim_dom1 to
// (kGmmClaimDoneSentinel - (num_tiles - split_n)). A single load32 >= kGmmClaimDoneSentinel
// skips exhausted jobs without reading words[0..2].
struct alignas(128) GmmBlockJob {
    uint64_t words[16];     // Line 0 (128 B): immutable packed GmmBlockJobMeta in words[0..2]
    SignalSlot claim_dom0;  // Line 1 (128 B): atomic tile claim for Domain 0 [0, split_n)
    SignalSlot claim_dom1;  // Line 2 (128 B): atomic tile claim for Domain 1 [split_n, num_tiles)
    SignalSlot done_tiles;  // Line 3 (128 B): atomic completed tile count [0, num_tiles]
};
static_assert(sizeof(GmmBlockJob) == 512u);

template <typename MemOps>
__aicore__ inline void store_block_job_meta(__gm__ GmmBlockJob* dst, const GmmBlockJobMeta& m) {
    const uint32_t meta = (m.valid & 0x1ffu) |
                          ((m.num_tiles & 0x7fu) << 9u) |
                          ((m.split_n & 0x7fu) << 16u) |
                          ((m.layer & 0x3u) << 23u) |
                          ((m.kind & 0x1u) << 25u) |
                          ((m.flags & 0xfu) << 26u) |
                          ((m.allow_w0 & 0x1u) << 30u);
    MemOps::store64(&dst->words[0], pack_u32_pair(m.slot, m.gen));
    MemOps::store64(&dst->words[1], pack_u32_pair(m.b, m.expert));
    MemOps::store64(&dst->words[2], pack_u32_pair(m.first, meta));
}

template <typename MemOps>
__aicore__ inline GmmBlockJobMeta load_block_job_meta(const __gm__ GmmBlockJob* src) {
    GmmBlockJobMeta m{};
    const uint64_t w0 = MemOps::load64(&src->words[0]);
    const uint64_t w1 = MemOps::load64(&src->words[1]);
    const uint64_t w2 = MemOps::load64(&src->words[2]);
    m.slot = static_cast<uint32_t>(w0);
    m.gen = static_cast<uint32_t>(w0 >> 32u);
    m.b = static_cast<uint32_t>(w1);
    m.expert = static_cast<uint32_t>(w1 >> 32u);
    m.first = static_cast<uint32_t>(w2);
    const uint32_t meta = static_cast<uint32_t>(w2 >> 32u);
    m.valid = meta & 0x1ffu;
    m.num_tiles = (meta >> 9u) & 0x7fu;
    m.split_n = (meta >> 16u) & 0x7fu;
    m.layer = (meta >> 23u) & 0x3u;
    m.kind = (meta >> 25u) & 0x1u;
    m.flags = (meta >> 26u) & 0xfu;
    m.allow_w0 = (meta >> 30u) & 0x1u;
    return m;
}

// 128 B isolated per-AIC SPSC task slot (written by AIV dispatcher, read by AIC w, zero atomics).
struct alignas(128) GmmSpscSlot {
    uint64_t words[16];
};
static_assert(sizeof(GmmSpscSlot) == 128u);

// 128 B isolated per-AIC SPSC status line (written ONLY by AIC w, read by AIV dispatcher):
//   - done_seq (offset 0): monotonically updated after Opt-4 deferred PIPE_FIX retires.
//   - want_seq (offset 4): written mid-tile (~4-5 us before tile end) to request JIT depth-2
//     prefetch of tile (want_seq + 1), eliminating eager 25 us tile trapping.
struct alignas(128) GmmSpscStatusSlot {
    uint32_t done_seq;
    uint32_t want_seq;
    uint32_t reserved[30];
};
static_assert(sizeof(GmmSpscStatusSlot) == 128u);
static_assert(sizeof(GmmSpscStatusSlot) == kSignalStrideBytes);
static_assert(offsetof(GmmSpscStatusSlot, done_seq) == 0u);
static_assert(offsetof(GmmSpscStatusSlot, want_seq) == 4u);

template <typename MemOps>
__aicore__ inline void store_spsc_slot(__gm__ GmmSpscSlot* dst, const GmmTask& t) {
    const uint32_t meta = (t.valid & 0x1ffu) |
                          ((t.n_tile & 0x7fu) << 9u) |
                          ((t.layer & 0x3u) << 16u) |
                          ((t.kind & 0x1u) << 18u) |
                          ((t.flags & 0xfu) << 19u);
    MemOps::store64(&dst->words[0], pack_u32_pair(t.slot, t.gen));
    MemOps::store64(&dst->words[1], pack_u32_pair(t.b, t.expert));
    MemOps::store64(&dst->words[2], pack_u32_pair(t.first, meta));
}

template <typename MemOps>
__aicore__ inline GmmTask load_spsc_slot(const __gm__ GmmSpscSlot* src) {
    GmmTask t{};
    const uint64_t w0 = MemOps::load64(&src->words[0]);
    const uint64_t w1 = MemOps::load64(&src->words[1]);
    const uint64_t w2 = MemOps::load64(&src->words[2]);
    t.slot = static_cast<uint32_t>(w0);
    t.gen = static_cast<uint32_t>(w0 >> 32u);
    t.b = static_cast<uint32_t>(w1);
    t.expert = static_cast<uint32_t>(w1 >> 32u);
    t.first = static_cast<uint32_t>(w2);
    const uint32_t meta = static_cast<uint32_t>(w2 >> 32u);
    t.valid = meta & 0x1ffu;
    t.n_tile = (meta >> 9u) & 0x7fu;
    t.layer = (meta >> 16u) & 0x3u;
    t.kind = (meta >> 18u) & 0x1u;
    t.flags = (meta >> 19u) & 0xfu;
    return t;
}

// Bit 27 (134217728): pack entire GmmTask + 8-bit non-zero ring epoch [1..255] into ONE uint64_t:
//   [0..8]   slot (9b, B <= 511)
//   [9..15]  gen (7b, gen <= 127)
//   [16..23] expert (8b, 255 = kNone)
//   [24..33] first_blk = first >> 7 (10b, exact for kBlockM = 128 aligned starts)
//   [34..42] valid (9b)
//   [43..49] n_tile (7b)
//   [50..51] layer (2b: 1=GMM1, 2=GMM2)
//   [52]     kind (1b: 0=routed, 1=shared)
//   [53..55] flags (3b: GmmTaskFlags)
//   [56..63] epoch8 = (((seq - 1) >> 3) % 255) + 1 (8b, strictly non-zero in [1..255])
__aicore__ inline uint32_t spsc_1w_epoch8(uint32_t seq) {
    // Exact (((seq - 1) >> 3) % 255) + 1 with ZERO integer division (safe on scalar AIC/AIV).
    const uint32_t g = (seq - 1u) >> 3u;
    uint32_t r = (g & 0xffu) + (g >> 8u);
    r = (r & 0xffu) + (r >> 8u);
    if (r == 255u) r = 0u;
    return r + 1u;
}

__aicore__ inline uint64_t pack_spsc_1w_u64(const GmmTask& t, uint32_t seq) {
    const uint64_t exp8 = (t.expert == kNone) ? 255ull : static_cast<uint64_t>(t.expert & 0xffu);
    const uint64_t ep8 = static_cast<uint64_t>(spsc_1w_epoch8(seq));
    return (static_cast<uint64_t>(t.slot & 0x1ffu)) |
           (static_cast<uint64_t>(t.gen & 0x7fu) << 9u) |
           (exp8 << 16u) |
           (static_cast<uint64_t>((t.first >> 7u) & 0x3ffu) << 24u) |
           (static_cast<uint64_t>(t.valid & 0x1ffu) << 34u) |
           (static_cast<uint64_t>(t.n_tile & 0x7fu) << 43u) |
           (static_cast<uint64_t>(t.layer & 0x3u) << 50u) |
           (static_cast<uint64_t>(t.kind & 0x1u) << 52u) |
           (static_cast<uint64_t>(t.flags & 0x7u) << 53u) |
           (ep8 << 56u);
}

__aicore__ inline uint64_t pack_spsc_1w_shutdown_u64(uint32_t seq) {
    const uint64_t ep8 = static_cast<uint64_t>(spsc_1w_epoch8(seq));
    return (static_cast<uint64_t>(kSpsc1WLayerShutdown) << 50u) | (ep8 << 56u);
}

__aicore__ inline void unpack_spsc_1w_u64(uint64_t w, uint32_t num_block_slots, GmmTask& t) {
    t.slot = static_cast<uint32_t>(w & 0x1ffu);
    t.gen = static_cast<uint32_t>((w >> 9u) & 0x7fu);
    const uint32_t exp8 = static_cast<uint32_t>((w >> 16u) & 0xffu);
    t.expert = (exp8 == 255u) ? kNone : exp8;
    const uint32_t raw_first_blk = static_cast<uint32_t>((w >> 24u) & 0x3ffu);
    t.valid = static_cast<uint32_t>((w >> 34u) & 0x1ffu);
    t.n_tile = static_cast<uint32_t>((w >> 43u) & 0x7fu);
    t.layer = static_cast<uint32_t>((w >> 50u) & 0x3u);
    t.kind = static_cast<uint32_t>((w >> 52u) & 0x1u);
    t.flags = static_cast<uint32_t>((w >> 53u) & 0x7u);
    t.first = raw_first_blk << 7u;
    t.b = (t.gen > 0u ? (t.gen - 1u) * num_block_slots : 0u) + t.slot;
}

// 128 B isolated per-worker error slot (written only on rare fault path, read by worker 0).
struct alignas(128) GmmWorkerErrorSlot {
    uint32_t has_err;
    uint32_t err_code;
    uint32_t err_obj_kind;
    uint32_t err_obj_id;
    uint32_t err_expected;
    uint32_t err_observed;
    uint32_t reserved[26];
};
static_assert(sizeof(GmmWorkerErrorSlot) == 128u);

enum class BlockTrackPhase : uint32_t {
    kFree = 0u,
    kWaitX = 1u,
    kReadyGmm1 = 2u,
    kGmm1Inflight = 3u,
    kReadyGmm2 = 4u,
    kGmm2Inflight = 5u,
};

struct BlockTrack {
    uint32_t expected_gen;  // Initialized lazily (0 -> treated as 1)
    uint32_t phase;         // BlockTrackPhase
    uint32_t b;
    uint32_t kind;
    uint32_t expert;
    uint32_t first;
    uint32_t valid;
    uint32_t next_n;        // Unused by decentralized ring, kept for layout stability
    uint32_t gu_done;
    uint32_t z_done;
    uint32_t all_act_seen;
    uint32_t reserved;
};
static_assert(sizeof(BlockTrack) == 48u);

struct ExpertTrack {
    uint32_t count_known;
    uint32_t total_blocks;
    uint32_t discovered_blocks;
    uint32_t w1_dispatched_blocks;
    uint32_t w2_dispatched_blocks;
    uint32_t w1_retired_blocks;
    uint32_t w2_retired_blocks;
    uint32_t reserved;
};
static_assert(sizeof(ExpertTrack) == 32u);

// Dispatcher-private shadow of each ring job (zero GM metadata re-reads on retirement / SPSC push).
struct GmmJobShadow {
    uint32_t slot;
    uint32_t gen;
    uint32_t b;
    uint32_t expert;
    uint32_t first;
    uint32_t valid;
    uint32_t layer;
    uint32_t num_tiles;
    uint32_t split_n;
    uint32_t retired;
    uint32_t kind;
    uint32_t flags;
    uint32_t spsc_next_d0;
    uint32_t spsc_next_d1;
    uint32_t spsc_done;
    uint32_t reserved;
};
static_assert(sizeof(GmmJobShadow) == 64u);

struct alignas(128) GmmPoolHeader {
    SignalSlot pool_shutdown;                    // 0 = active, 1 = normal exit, 2 = aborted
    SignalSlot job_tail;                         // Published monotonically by worker 0
    SignalSlot job_head;                         // Retired head published monotonically by worker 0
    SignalSlot worker_err_flag;                  // Non-zero when any worker recorded an error
    SignalSlot aborted_workers;                  // Count of peer workers drained on abort exit
    SignalSlot idle_diag;                        // Packed (rg1|rg2<<8|wx<<16|de<<24) for profiled idle cause
    SignalSlot tail_drain_flag;                  // 1 once final <=4 GMM2 tail wave remains (soft-tail steal gate)
    SignalSlot g_done_bitmap;                    // Isolated 128B line: compact gen-1 g_done[0..127] bitmap for Combine
    SignalSlot worker_cursor[kMaxAICores];       // Lazy worker scan_head (for wraparound ABA guard)
    SignalSlot spsc_push_seq[kMaxAICores];       // Atomic-free SPSC push seq (AIV dispatcher -> AIC w)
    GmmSpscStatusSlot spsc_status[kMaxAICores];  // Atomic-free SPSC (done_seq, want_seq) (AIC w -> AIV dispatcher)
    GmmSpscSlot spsc_slots[kMaxAICores][kSpscQueueDepth];  // Per-AIC 4-slot SPSC ring (16 KiB)
    GmmWorkerErrorSlot worker_err[kMaxAICores];  // Error details (fault path only)
    GmmBlockJob jobs[kGmmJobRingCap];            // Lock-free block-job ring (256 * 512 B = 128 KiB)
    // Worker-0 private persistent scheduler state follows in GM (zero-initialized before epoch):
    uint32_t initialized;
    uint32_t d_end_seen;
    uint32_t nblocks;
    uint32_t discovered_blocks;
    uint32_t completed_blocks;
    uint32_t aborted;
    uint32_t w_unknown[2];
    uint32_t num_workers;
    uint32_t job_head_shadow;
    uint32_t job_tail_shadow;
    uint32_t active_jobs;
    uint32_t active_routed_jobs;
    uint32_t gmm2_burst_active;
    uint32_t unknown_experts;
    uint32_t wait_x_count;
    uint32_t ready_gmm1_count;
    uint32_t ready_gmm2_count;
    uint32_t step_iter;
    uint8_t w_ready_seen[2][kMaxLocalExperts];
    GmmJobShadow job_shadow[kGmmJobRingCap];
};
static_assert(offsetof(GmmPoolHeader, g_done_bitmap) == kGmmDoneBitmapPrivateOffset,
              "GmmPoolHeader::g_done_bitmap offset must match kGmmDoneBitmapPrivateOffset");
static_assert(offsetof(GmmPoolHeader, spsc_slots) == 104u * kSignalStrideBytes,
              "c_ready_ring assumes spsc_slots starts at line 104 of GmmPoolHeader");
static_assert(sizeof(GmmPoolHeader::spsc_slots) >=
                  static_cast<size_t>((kCombineReadyRingLine - 104u) + 16u) * kSignalStrideBytes,
              "c_ready_ring lines [200..215] must fit inside spsc_slots");
static_assert(offsetof(GmmPoolHeader, pool_shutdown) == kUnifiedShutdownLine * kSignalStrideBytes);
static_assert(offsetof(GmmPoolHeader, worker_err_flag) == kUnifiedWorkerErrFlagLine * kSignalStrideBytes);
static_assert(offsetof(GmmPoolHeader, aborted_workers) == kUnifiedAbortedWorkersLine * kSignalStrideBytes);
static_assert(offsetof(GmmPoolHeader, tail_drain_flag) == kUnifiedTailDrainLine * kSignalStrideBytes);
static_assert(offsetof(GmmPoolHeader, spsc_status) == kUnifiedGDoneLine * kSignalStrideBytes);
static_assert(offsetof(GmmPoolHeader, spsc_slots) == kUnifiedGRingLine * kSignalStrideBytes);
static_assert(sizeof(GmmPoolHeader) >= 201u * kSignalStrideBytes);

// Required bytes for RegionTable::g_private given (B, L)
__aicore__ constexpr uint64_t gmm_private_bytes(uint32_t num_block_slots, uint32_t num_local_experts) {
    const uint64_t hdr = aligned(static_cast<uint64_t>(sizeof(GmmPoolHeader)), kRegionAlignBytes);
    const uint64_t blk = aligned(static_cast<uint64_t>(num_block_slots) * sizeof(BlockTrack), kRegionAlignBytes);
    const uint64_t exp = aligned(static_cast<uint64_t>(num_local_experts) * sizeof(ExpertTrack), kRegionAlignBytes);
    return hdr + blk + exp;
}

__aicore__ inline __gm__ GmmPoolHeader* gmm_header_ptr(const RunConfig& cfg) {
    return region_ptr<GmmPoolHeader>(cfg.workspace_base, cfg.regions.g_private, 0u);
}

__aicore__ inline __gm__ BlockTrack* gmm_block_tracks_ptr(const RunConfig& cfg) {
    const uint64_t hdr = aligned(static_cast<uint64_t>(sizeof(GmmPoolHeader)), kRegionAlignBytes);
    return region_ptr<BlockTrack>(cfg.workspace_base, cfg.regions.g_private, hdr);
}

__aicore__ inline __gm__ ExpertTrack* gmm_expert_tracks_ptr(const RunConfig& cfg) {
    const uint64_t hdr = aligned(static_cast<uint64_t>(sizeof(GmmPoolHeader)), kRegionAlignBytes);
    const uint64_t blk = aligned(static_cast<uint64_t>(cfg.shape.num_block_slots) * sizeof(BlockTrack), kRegionAlignBytes);
    return region_ptr<ExpertTrack>(cfg.workspace_base, cfg.regions.g_private, hdr + blk);
}

// -----------------------------------------------------------------------------
// Worker-0 block-level lifecycle manager (publishes coarse GmmBlockJobs)
// -----------------------------------------------------------------------------

template <typename MemOps>
class GmmDispatcher {
public:
    const RunConfig& cfg;
    __gm__ GmmPoolHeader* hdr;
    __gm__ BlockTrack* blocks;
    __gm__ ExpertTrack* experts;
    uint32_t B;
    uint32_t L;
    uint32_t A_routed;
    uint32_t A_shared;
    uint32_t O;
    static constexpr uint32_t kFastMaskSlots = 128u;
    uint32_t plan_scan_cursor = 0u;
    uint32_t next_b_slot = 0u;
    uint32_t next_b_gen = 1u;
    uint32_t abort_scan_cursor = 0u;
    uint32_t routed_gmm2_dispatched_ = 0u;
    bool external_dispatcher = false;
    bool use_spsc_ = false;
    bool tail_drain_published_ = false;
    // Compact SPSC dispatcher-private state (~672 B, zero alignas>8):
    uint32_t spsc_dom_cnt_[2] = {0u, 0u};
    uint32_t spsc_rr_[2] = {0u, 0u};
    uint32_t spsc_active_mask_ = 0u;
    uint8_t spsc_dom_aics_[2][kMaxAICores] = {};
    uint32_t spsc_push_shadow_[kMaxAICores] = {};
    uint32_t spsc_retired_shadow_[kMaxAICores] = {};
    uint32_t spsc_want_shadow_[kMaxAICores] = {};
    uint16_t spsc_slot_job_idx_[kMaxAICores][kSpscQueueDepth] = {};
    // Compact on-stack bitmasks & slot cache (~1.0 KiB, zero alignas>8) eliminate O(B) / O(L*B)
    // GM scalar scans of blocks[0..B-1] on every GmmDispatcher::step() when B <= kFastMaskSlots.
    uint64_t wait_x_mask_[2] = {0ull, 0ull};
    uint64_t sh_g1_mask_[2] = {0ull, 0ull};
    uint64_t sh_g2_mask_[2] = {0ull, 0ull};
    uint64_t rt_g1_mask_[2] = {0ull, 0ull};
    uint64_t rt_g2_mask_[2] = {0ull, 0ull};
    uint64_t w_ready_mask_[2] = {0ull, 0ull};
    uint32_t slot_gen_[kFastMaskSlots] = {};
    uint16_t slot_exp_[kFastMaskSlots] = {};
    uint8_t slot_all_act_[kFastMaskSlots] = {};

    __aicore__ static inline void mask_set(uint64_t m[2], uint32_t s) {
        if (s < kFastMaskSlots) m[s >> 6u] |= (1ull << (s & 63u));
    }
    __aicore__ static inline void mask_clr(uint64_t m[2], uint32_t s) {
        if (s < kFastMaskSlots) m[s >> 6u] &= ~(1ull << (s & 63u));
    }
    __aicore__ static inline bool mask_any(const uint64_t m[2]) {
        return (m[0] | m[1]) != 0ull;
    }
    __aicore__ void reset_fast_masks() {
        routed_gmm2_dispatched_ = 0u;
        tail_drain_published_ = false;
        use_spsc_ = external_dispatcher && ((cfg.reserved & 33554432u) != 0u);
        spsc_dom_cnt_[0] = spsc_dom_cnt_[1] = 0u;
        spsc_rr_[0] = spsc_rr_[1] = 0u;
        spsc_active_mask_ = 0u;
        for (uint32_t w = 0u; w < kMaxAICores; ++w) {
            spsc_push_shadow_[w] = 0u;
            spsc_retired_shadow_[w] = 0u;
            spsc_want_shadow_[w] = 0u;
            for (uint32_t k = 0u; k < kSpscQueueDepth; ++k) {
                spsc_slot_job_idx_[w][k] = 0u;
            }
        }
        if (use_spsc_) {
            // Note: spsc_push_seq[] and spsc_status[] live in rt.g_private inside
            // local_signal_zero_begin..bytes and are already zeroed by host before every epoch;
            // avoiding 64 uncached GM zero stores here eliminates +10.4 us g_first_tile delay.
            const uint32_t ng = cfg.pool_map.pool_size[static_cast<uint32_t>(PoolId::kG)];
            for (uint32_t phys = 0u; phys < kMaxAICores; ++phys) {
                if (cfg.pool_map.aic_pool[phys] != static_cast<uint32_t>(PoolId::kG)) continue;
                const uint32_t lid = cfg.pool_map.aic_local_id[phys];
                if (lid >= ng) continue;
                const uint32_t dom = phys / kNumAICoresPerDomain;
                if (dom < 2u && spsc_dom_cnt_[dom] < kMaxAICores) {
                    spsc_dom_aics_[dom][spsc_dom_cnt_[dom]++] = static_cast<uint8_t>(lid);
                }
            }
        }
        wait_x_mask_[0] = wait_x_mask_[1] = 0ull;
        sh_g1_mask_[0] = sh_g1_mask_[1] = 0ull;
        sh_g2_mask_[0] = sh_g2_mask_[1] = 0ull;
        rt_g1_mask_[0] = rt_g1_mask_[1] = 0ull;
        rt_g2_mask_[0] = rt_g2_mask_[1] = 0ull;
        w_ready_mask_[0] = w_ready_mask_[1] = 0ull;
        const uint32_t lim = (B < kFastMaskSlots) ? B : kFastMaskSlots;
        for (uint32_t s = 0u; s < lim; ++s) {
            slot_gen_[s] = 1u;
            slot_exp_[s] = 0u;
            slot_all_act_[s] = 0u;
        }
    }

    __aicore__ GmmDispatcher(const RunConfig& run_cfg)
        : cfg(run_cfg),
          hdr(gmm_header_ptr(run_cfg)),
          blocks(gmm_block_tracks_ptr(run_cfg)),
          experts(gmm_expert_tracks_ptr(run_cfg)),
          B(run_cfg.shape.num_block_slots),
          L(run_cfg.shape.local_experts()),
          A_routed(run_cfg.shape.a_routed()),
          A_shared(run_cfg.shape.a_shared()),
          O(run_cfg.shape.num_z_slices()) {}

    __aicore__ void init() {
        reset_fast_masks();
        const uint32_t ng = cfg.pool_map.pool_size[static_cast<uint32_t>(PoolId::kG)];
        hdr->num_workers = ng;
        for (uint32_t s = 0u; s < B; ++s) {
            blocks[s].expected_gen = 1u;
            blocks[s].phase = static_cast<uint32_t>(BlockTrackPhase::kFree);
            blocks[s].all_act_seen = 0u;
        }
        for (uint32_t e = 0u; e < L; ++e) {
            experts[e].count_known = 0u;
            experts[e].total_blocks = 0u;
            experts[e].discovered_blocks = 0u;
            experts[e].w1_dispatched_blocks = 0u;
            experts[e].w2_dispatched_blocks = 0u;
            experts[e].w1_retired_blocks = 0u;
            experts[e].w2_retired_blocks = 0u;
        }
        for (uint32_t layer = 0u; layer < 2u; ++layer) {
            hdr->w_unknown[layer] = L;
            for (uint32_t e = 0u; e < L; ++e) {
                hdr->w_ready_seen[layer][e] = 0u;
            }
        }
        hdr->d_end_seen = 0u;
        hdr->nblocks = 0u;
        hdr->discovered_blocks = 0u;
        hdr->completed_blocks = 0u;
        hdr->aborted = 0u;
        hdr->job_head_shadow = 0u;
        hdr->job_tail_shadow = 0u;
        hdr->active_jobs = 0u;
        hdr->active_routed_jobs = 0u;
        hdr->gmm2_burst_active = 0u;
        hdr->unknown_experts = L;
        hdr->wait_x_count = 0u;
        hdr->ready_gmm1_count = 0u;
        hdr->ready_gmm2_count = 0u;
        hdr->step_iter = 0u;
        MemOps::store32(&hdr->tail_drain_flag.value, 0u);
        hdr->initialized = 1u;
    }

    // Shared-First fast-start: initialize hdr + early shared slots [0..early_sh) first,
    // publish ready SharedGMM1 jobs immediately so 31 peer AICs wake up at t ~ 10-14 us,
    // then lazily finish initializing blocks[early_sh..B) & experts[0..L) while AICs compute.
    __aicore__ void init_fast_shared() {
        reset_fast_masks();
        const uint32_t ng = cfg.pool_map.pool_size[static_cast<uint32_t>(PoolId::kG)];
        hdr->num_workers = ng;
        hdr->d_end_seen = 0u;
        hdr->nblocks = 0u;
        hdr->discovered_blocks = 0u;
        hdr->completed_blocks = 0u;
        hdr->aborted = 0u;
        hdr->job_head_shadow = 0u;
        hdr->job_tail_shadow = 0u;
        hdr->active_jobs = 0u;
        hdr->active_routed_jobs = 0u;
        hdr->gmm2_burst_active = 0u;
        hdr->unknown_experts = L;
        hdr->wait_x_count = 0u;
        hdr->ready_gmm1_count = 0u;
        hdr->ready_gmm2_count = 0u;
        hdr->step_iter = 0u;
        MemOps::store32(&hdr->tail_drain_flag.value, 0u);

        const uint32_t total_sh = (cfg.shape.num_shared_experts > 0u && cfg.shape.num_tokens > 0u)
            ? ((cfg.shape.num_tokens + kBlockM - 1u) / kBlockM) : 0u;
        uint32_t early_sh = (total_sh == 0u) ? 0u : (B >= total_sh ? total_sh : (B >= 2u ? B / 2u : 1u));
        // Bit 12 (4096): Routed-over-Shared demotion caps cold-start fast-shared burst to 1 AIC wave
        // (e.g. 4 blocks = 36 tiles on 32 AICs, ~30 us) so early Routed blocks arriving at t~40-80 us
        // immediately preempt remaining Shared blocks instead of waiting behind all 8 SharedGMM1 blocks.
        if (((cfg.reserved & 4096u) != 0u) && ng > 1u && early_sh > 0u) {
            const uint32_t fast_sh_wave = (A_shared != 0u) ? ((ng + A_shared - 1u) / A_shared) : 1u;
            if (early_sh > fast_sh_wave) early_sh = fast_sh_wave;
        }

        for (uint32_t s = 0u; s < early_sh; ++s) {
            blocks[s].expected_gen = 1u;
            blocks[s].phase = static_cast<uint32_t>(BlockTrackPhase::kFree);
            blocks[s].all_act_seen = 0u;
        }

        auto try_publish_early_shared = [&]() __aicore__ -> bool {
            if (early_sh == 0u) return false;
            const uint32_t start_tail = hdr->job_tail_shadow;
            for (uint32_t s = 0u; s < early_sh; ++s) {
                auto& bt = blocks[s];
                if (bt.phase != static_cast<uint32_t>(BlockTrackPhase::kFree)) continue;
                if (MemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.plan_ready, s)) != 1u) continue;
                if (MemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.x_ready, s)) != 1u) continue;
                MemOps::barrier_ddr();
                auto* bslot = block_slot_ptr(cfg.workspace_base, cfg.regions, s);
                const uint32_t d_epoch = MemOps::load32(&bslot->desc.epoch);
                const uint32_t d_b = MemOps::load32(&bslot->desc.b);
                const uint32_t d_kind = MemOps::load32(&bslot->desc.kind);
                const uint32_t d_expert = MemOps::load32(&bslot->desc.expert);
                const uint32_t d_first = MemOps::load32(&bslot->desc.first);
                const uint32_t d_valid = MemOps::load32(&bslot->desc.valid);
                if (d_epoch != cfg.epoch || d_b != s || d_kind != static_cast<uint32_t>(BlockKind::kShared) ||
                    d_expert != kNone || d_valid == 0u || d_valid > kBlockM || d_first > cfg.shape.num_tokens ||
                    d_valid > cfg.shape.num_tokens - d_first) {
                    continue;
                }
                bt.b = d_b;
                bt.kind = d_kind;
                bt.expert = d_expert;
                bt.first = d_first;
                bt.valid = d_valid;
                bt.gu_done = 0u;
                bt.z_done = 0u;
                bt.phase = static_cast<uint32_t>(BlockTrackPhase::kGmm1Inflight);
                ++hdr->discovered_blocks;

                const uint32_t seq = hdr->job_tail_shadow;
                const uint32_t idx = seq & kGmmJobRingMask;
                const uint32_t split_n =
                    half_domain_split_n(A_shared, d_b, (cfg.reserved & 524288u) != 0u);
                auto& sh = hdr->job_shadow[idx];
                sh.slot = s;
                sh.gen = 1u;
                sh.b = d_b;
                sh.expert = kNone;
                sh.first = d_first;
                sh.valid = d_valid;
                sh.layer = 1u;
                sh.num_tiles = A_shared;
                sh.split_n = split_n;
                sh.retired = 0u;
                sh.kind = static_cast<uint32_t>(BlockKind::kShared);
                sh.flags = 0u;
                sh.spsc_next_d0 = 0u;
                sh.spsc_next_d1 = split_n;
                sh.spsc_done = 0u;
                if (!use_spsc_) {
                    GmmBlockJobMeta m{};
                    m.slot = s; m.gen = 1u; m.b = d_b; m.expert = kNone;
                    m.first = d_first; m.valid = d_valid;
                    m.num_tiles = A_shared; m.split_n = split_n;
                    m.layer = 1u; m.kind = static_cast<uint32_t>(BlockKind::kShared);
                    m.flags = 0u; m.allow_w0 = 1u;
                    auto& job = hdr->jobs[idx];
                    store_block_job_meta<MemOps>(&job, m);
                    MemOps::store32(&job.claim_dom0.value, kGmmClaimDoneSentinel - split_n);
                    MemOps::store32(&job.claim_dom1.value, kGmmClaimDoneSentinel - (A_shared - split_n));
                    MemOps::store32(&job.done_tiles.value, 0u);
                }
                hdr->job_tail_shadow = seq + 1u;
                ++hdr->active_jobs;
            }
            if (hdr->job_tail_shadow != start_tail) {
                if (use_spsc_) {
                    pump_spsc_queues();
                } else {
                    MemOps::barrier_ddr();
                    MemOps::store32(&hdr->job_tail.value, hdr->job_tail_shadow);
                }
                return true;
            }
            return false;
        };

        try_publish_early_shared();
        for (uint32_t s = early_sh; s < B; ++s) {
            blocks[s].expected_gen = 1u;
            blocks[s].phase = static_cast<uint32_t>(BlockTrackPhase::kFree);
            blocks[s].all_act_seen = 0u;
            if (((s - early_sh) & 7u) == 7u && hdr->discovered_blocks < early_sh) {
                try_publish_early_shared();
            }
        }
        if (hdr->discovered_blocks < early_sh) try_publish_early_shared();

        for (uint32_t e = 0u; e < L; ++e) {
            experts[e].count_known = 0u;
            experts[e].total_blocks = 0u;
            experts[e].discovered_blocks = 0u;
            experts[e].w1_dispatched_blocks = 0u;
            experts[e].w2_dispatched_blocks = 0u;
            experts[e].w1_retired_blocks = 0u;
            experts[e].w2_retired_blocks = 0u;
        }
        for (uint32_t layer = 0u; layer < 2u; ++layer) {
            hdr->w_unknown[layer] = L;
            for (uint32_t e = 0u; e < L; ++e) {
                hdr->w_ready_seen[layer][e] = 0u;
            }
        }
        // Bounded tight catch for SharedBlockEmit (t ~ 7-9 us) BEFORE entering the full
        // B-slot cold-L2 plan_ready[0..B-1] scan in poll_upstream_signals().
        if (early_sh > 0u && hdr->discovered_blocks < early_sh) {
            auto* const stop_sig = signal_ptr(cfg.workspace_base, cfg.regions.local_stop, 0u);
            auto* const dend_sig = signal_ptr(cfg.workspace_base, cfg.regions.d_end, 0u);
            for (uint32_t sp = 0u; sp < 64u && hdr->discovered_blocks < early_sh; ++sp) {
                try_publish_early_shared();
                if (hdr->discovered_blocks >= early_sh) break;
                if (MemOps::load32(stop_sig) == cfg.epoch || MemOps::load32(dend_sig) == cfg.epoch) break;
                MemOps::backoff(4u);
            }
        }
        hdr->initialized = 1u;
    }

    __aicore__ void trigger_abort(
        ErrorCode code, ObjectKind obj_kind, uint32_t obj_id, uint32_t expected, uint32_t observed
    ) {
        if (code != ErrorCode::kOk) {
            publish_pool_error_and_abort<MemOps>(cfg, PoolId::kG, code, obj_kind, obj_id, expected, observed);
        }
        hdr->aborted = 1u;
        MemOps::barrier_ddr();
        MemOps::store32(&hdr->pool_shutdown.value, 2u);
    }

    __aicore__ bool check_external_abort(bool force_full = false) {
        if (hdr->aborted != 0u) return true;
        if (MemOps::load32(&hdr->worker_err_flag.value) != 0u) {
            MemOps::barrier_ddr();
            for (uint32_t w = 0u; w < hdr->num_workers; ++w) {
                if (MemOps::load32(&hdr->worker_err[w].has_err) != 0u) {
                    MemOps::barrier_ddr();
                    trigger_abort(
                        static_cast<ErrorCode>(MemOps::load32(&hdr->worker_err[w].err_code)),
                        static_cast<ObjectKind>(MemOps::load32(&hdr->worker_err[w].err_obj_kind)),
                        MemOps::load32(&hdr->worker_err[w].err_obj_id),
                        MemOps::load32(&hdr->worker_err[w].err_expected),
                        MemOps::load32(&hdr->worker_err[w].err_observed));
                    return true;
                }
            }
        }
        if (MemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.local_stop, 0u)) == cfg.epoch) {
            trigger_abort(ErrorCode::kOk, ObjectKind::kNone, kNone, 0u, 0u);
            return true;
        }
        if (force_full) {
            if (any_abort_active<MemOps>(cfg)) {
                trigger_abort(ErrorCode::kOk, ObjectKind::kNone, kNone, 0u, 0u);
                return true;
            }
        } else if ((hdr->step_iter & 3u) == 0u) {
            // Incremental O(1) round-robin scan across Abort[5] + PeerAbort[R] so 64P/256P
            // never stalls AIC 0 for ~20 us scanning all 69 uncached DDR slots in one burst.
            const uint32_t ep = cfg.epoch;
            const uint32_t total = kNumPools + cfg.shape.num_ranks;
            const uint32_t n = (total < 4u) ? total : 4u;
            for (uint32_t i = 0u; i < n; ++i) {
                const uint32_t idx = abort_scan_cursor;
                abort_scan_cursor = (idx + 1u < total) ? (idx + 1u) : 0u;
                const uint32_t val = (idx < kNumPools)
                    ? MemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.abort_slots, idx))
                    : MemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.peer_abort, idx - kNumPools));
                if (val == ep) {
                    trigger_abort(ErrorCode::kOk, ObjectKind::kNone, kNone, 0u, 0u);
                    return true;
                }
            }
        }
        return false;
    }

    // Transition a fully completed ring job shadow (shared by decentralized ring & SPSC modes).
    __aicore__ void retire_job_shadow(uint32_t idx) {
        auto& sh = hdr->job_shadow[idx];
        sh.retired |= 1u;
        if (hdr->active_jobs > 0u) --hdr->active_jobs;
        if (sh.kind == static_cast<uint32_t>(BlockKind::kRouted) && hdr->active_routed_jobs > 0u) {
            --hdr->active_routed_jobs;
        }
        if (hdr->aborted != 0u || sh.slot >= B) return;
        auto& bt = blocks[sh.slot];
        if (bt.expected_gen != sh.gen) return;

        if (sh.layer == 1u) {
            if (bt.kind == static_cast<uint32_t>(BlockKind::kRouted)) {
                ++experts[bt.expert].w1_retired_blocks;
                mask_set(rt_g2_mask_, sh.slot);
            } else {
                mask_set(sh_g2_mask_, sh.slot);
            }
            bt.all_act_seen = 0u;
            if (sh.slot < kFastMaskSlots) slot_all_act_[sh.slot] = 0u;
            bt.phase = static_cast<uint32_t>(BlockTrackPhase::kReadyGmm2);
            ++hdr->ready_gmm2_count;
        } else if (sh.layer == 2u) {
            if (bt.kind == static_cast<uint32_t>(BlockKind::kRouted)) {
                ++experts[bt.expert].w2_retired_blocks;
            }
            // All O ZReady[s,j]=g and all PIPE_MTE2/PIPE_FIX retired before GDone[s]=g
            MemOps::barrier_ddr();
            MemOps::store32(signal_ptr(cfg.workspace_base, cfg.regions.g_done, sh.slot), sh.gen);
            ++hdr->completed_blocks;
            const uint32_t next_g = bt.expected_gen + 1u;
            bt.expected_gen = next_g;
            if (sh.slot < kFastMaskSlots) {
                slot_gen_[sh.slot] = next_g;
                slot_all_act_[sh.slot] = 0u;
            }
            bt.all_act_seen = 0u;
            bt.phase = static_cast<uint32_t>(BlockTrackPhase::kFree);
        }
    }

    // Retire completed SPSC tiles & observe JIT want_seq prefetch hints via ONE 1-warp (32-lane)
    // SIMT 64-bit asc_ldcg pass over spsc_status[0..N_G-1].
    // Zero GM atomics on AICs and zero GM reads of job.done_tiles on the AIV dispatcher!
    __aicore__ bool retire_spsc_completions() {
        bool progressed = false;
        const uint32_t active = spsc_active_mask_;
        if (active != 0u) {
            uint32_t done_vals[kMaxAICores];
            uint32_t want_vals[kMaxAICores];
#ifdef __CCE__
            if ASCEND_IS_AIV {
                auto* ub_out = reinterpret_cast<__ubuf__ uint32_t*>(0u);
                asc_vf_call<vf_gmm_poll_spsc_status>(
                    cce::dim3(32u),
                    reinterpret_cast<__gm__ uint64_t*>(&hdr->spsc_status[0].done_seq),
                    active, ub_out);
                asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID7);
                asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID7);
                asc_sync_data_barrier(DSB_UB);
                __asm__ __volatile__("" ::: "memory");
                uint32_t m = active;
                while (m != 0u) {
                    const uint32_t w = static_cast<uint32_t>(__builtin_ctz(m));
                    m &= (m - 1u);
                    done_vals[w] = ub_out[w];
                    want_vals[w] = ub_out[32u + w];
                }
            } else
#endif
            {
                uint32_t m = active;
                while (m != 0u) {
                    const uint32_t w = static_cast<uint32_t>(__builtin_ctz(m));
                    m &= (m - 1u);
                    done_vals[w] = MemOps::load32(&hdr->spsc_status[w].done_seq);
                    want_vals[w] = MemOps::load32(&hdr->spsc_status[w].want_seq);
                }
            }

            uint32_t m = active;
            while (m != 0u) {
                const uint32_t w = static_cast<uint32_t>(__builtin_ctz(m));
                m &= (m - 1u);
                const uint32_t obs_want = want_vals[w];
                if (obs_want > spsc_want_shadow_[w]) {
                    spsc_want_shadow_[w] = obs_want;
                    progressed = true;
                }
                const uint32_t obs = done_vals[w];
                if (obs > spsc_retired_shadow_[w]) {
                    while (spsc_retired_shadow_[w] < obs) {
                        ++spsc_retired_shadow_[w];
                        const uint32_t rseq = spsc_retired_shadow_[w];
                        const uint32_t jidx = static_cast<uint32_t>(spsc_slot_job_idx_[w][rseq & kSpscQueueMask]);
                        auto& sh = hdr->job_shadow[jidx];
                        ++sh.spsc_done;
                        progressed = true;
                        if ((sh.retired & 1u) == 0u && sh.spsc_done >= sh.num_tiles) {
                            retire_job_shadow(jidx);
                        }
                    }
                    if (spsc_retired_shadow_[w] >= spsc_push_shadow_[w]) {
                        spsc_active_mask_ &= ~(1u << w);
                    }
                }
            }
        }
        const uint32_t head = hdr->job_head_shadow;
        const uint32_t tail = hdr->job_tail_shadow;
        uint32_t new_head = head;
        while (new_head < tail && (hdr->job_shadow[new_head & kGmmJobRingMask].retired & 1u) != 0u) {
            ++new_head;
        }
        if (new_head != head) {
            hdr->job_head_shadow = new_head;
        }
        return progressed;
    }

    // Push unclaimed ring tiles directly into per-AIC SPSC queues (zero AIC GM atomics!):
    //   - Pass 1 (target_depth == 1): fill idle AICs (inflight == 0) immediately across both halves.
    //   - Pass 2 (target_depth == 2, JIT want_seq): push a depth-2 prefetch tile ONLY to AICs that
    //     explicitly signaled want_seq >= push_seq (~4-5 us before finishing their current tile),
    //     eliminating eager 25 us tile trapping while preserving 0 us inter-tile gaps & Opt-4 FixSync.
    //   - Cross-domain stealing is restricted to idle AICs (target_depth == 1) when allow_cross_steal.
    __aicore__ bool pump_spsc_queues(bool allow_cross_steal = true) {
        if (hdr->active_jobs == 0u || hdr->aborted != 0u) return false;
        const bool dual_half = (spsc_dom_cnt_[0] > 0u) && (spsc_dom_cnt_[1] > 0u);
        const bool strict_all = dual_half && ((cfg.reserved & 262144u) != 0u);
        const bool strict_routed = dual_half && !strict_all && ((cfg.reserved & 1048576u) != 0u);
        const bool soft_tail = (strict_all || strict_routed) && ((cfg.reserved & 2097152u) != 0u);
        const bool tail_open = soft_tail && tail_drain_published_;
        const bool allow_steal_routed = allow_cross_steal && ((!strict_all && !strict_routed) || tail_open);
        const bool allow_steal_shared = allow_cross_steal && ((!strict_all) || tail_open);

        auto try_pop_domain_tile = [&](uint32_t d, bool shared_only, bool is_steal,
                                       GmmTask& out_task, uint32_t& out_jidx) __aicore__ -> bool {
            const uint32_t head = hdr->job_head_shadow;
            const uint32_t tail = hdr->job_tail_shadow;
            for (uint32_t seq = head; seq < tail; ++seq) {
                const uint32_t idx = seq & kGmmJobRingMask;
                auto& sh = hdr->job_shadow[idx];
                if ((sh.retired & 3u) != 0u) continue;
                const bool d_open = (d == 0u) ? (sh.spsc_next_d0 < sh.split_n) : (sh.spsc_next_d1 < sh.num_tiles);
                if (!d_open) continue;
                if (shared_only && sh.kind != static_cast<uint32_t>(BlockKind::kShared)) continue;
                const uint32_t n_tile = (d == 0u) ? (sh.spsc_next_d0++) : (sh.spsc_next_d1++);
                if (sh.spsc_next_d0 >= sh.split_n && sh.spsc_next_d1 >= sh.num_tiles) {
                    sh.retired |= 2u;
                }
                out_task.slot = sh.slot;
                out_task.gen = sh.gen;
                out_task.b = sh.b;
                out_task.layer = sh.layer;
                out_task.kind = sh.kind;
                out_task.expert = sh.expert;
                out_task.first = sh.first;
                out_task.valid = sh.valid;
                out_task.n_tile = n_tile;
                out_task.flags = sh.flags | (is_steal ? static_cast<uint32_t>(GmmTaskFlags::kIsCrossDomainSteal) : 0u);
                out_jidx = idx;
                return true;
            }
            return false;
        };

        uint32_t pushed_mask = 0u;
        for (uint32_t target_depth = 1u; target_depth <= kSpscMaxInflight; ++target_depth) {
            for (uint32_t d = 0u; d < 2u; ++d) {
                const uint32_t cnt = spsc_dom_cnt_[d];
                if (cnt == 0u) continue;
                uint32_t pos = spsc_rr_[d];
                for (uint32_t step = 0u; step < cnt; ++step) {
                    const uint32_t w = static_cast<uint32_t>(spsc_dom_aics_[d][pos]);
                    const uint32_t next_pos = (pos + 1u < cnt) ? (pos + 1u) : 0u;
                    const uint32_t inflight = spsc_push_shadow_[w] - spsc_retired_shadow_[w];
                    const bool eligible = (target_depth == 1u)
                        ? (inflight == 0u)
                        : (inflight < target_depth && spsc_want_shadow_[w] >= spsc_push_shadow_[w]);
                    if (eligible) {
                        GmmTask task{};
                        uint32_t jidx = 0u;
                        bool got = try_pop_domain_tile(d, false, false, task, jidx);
                        if (!got && (target_depth == 1u || !dual_half)) {
                            if (allow_steal_routed) {
                                got = try_pop_domain_tile(d ^ 1u, false, true, task, jidx);
                            } else if (allow_steal_shared) {
                                got = try_pop_domain_tile(d ^ 1u, true, true, task, jidx);
                            }
                        }
                        if (!got) break;
                        const uint32_t next_seq = ++spsc_push_shadow_[w];
                        store_spsc_slot<MemOps>(&hdr->spsc_slots[w][next_seq & kSpscQueueMask], task);
                        spsc_slot_job_idx_[w][next_seq & kSpscQueueMask] = static_cast<uint16_t>(jidx);
                        spsc_active_mask_ |= (1u << w);
                        pushed_mask |= (1u << w);
                        spsc_rr_[d] = next_pos;
                    }
                    pos = next_pos;
                }
            }
        }
        if (pushed_mask != 0u) {
            MemOps::barrier_ddr();
            uint32_t m = pushed_mask;
            while (m != 0u) {
                const uint32_t w = static_cast<uint32_t>(__builtin_ctz(m));
                m &= (m - 1u);
                MemOps::store32(&hdr->spsc_push_seq[w].value, spsc_push_shadow_[w]);
            }
            return true;
        }
        return false;
    }

    // Retire completed block-layer jobs from [job_head_shadow .. job_tail_shadow).
    // Scans at most active_jobs (~8-16 entries, 10x fewer than per-tile polling).
    __aicore__ bool retire_completed_jobs() {
        if (use_spsc_) return retire_spsc_completions();
        bool progressed = false;
        const uint32_t head = hdr->job_head_shadow;
        const uint32_t tail = hdr->job_tail_shadow;
        for (uint32_t seq = head; seq < tail; ++seq) {
            const uint32_t idx = seq & kGmmJobRingMask;
            auto& sh = hdr->job_shadow[idx];
            if ((sh.retired & 1u) != 0u) continue;
            const uint32_t done = MemOps::load32(&hdr->jobs[idx].done_tiles.value);
            if (done < sh.num_tiles) continue;
            progressed = true;
            retire_job_shadow(idx);
        }
        uint32_t new_head = head;
        while (new_head < tail && (hdr->job_shadow[new_head & kGmmJobRingMask].retired & 1u) != 0u) {
            ++new_head;
        }
        if (new_head != head) {
            hdr->job_head_shadow = new_head;
            MemOps::store32(&hdr->job_head.value, new_head);
        }
        return progressed;
    }

    __aicore__ bool poll_upstream_signals() {
        bool progressed = false;
        if (hdr->unknown_experts != 0u) {
            for (uint32_t e = 0u; e < L; ++e) {
                if (experts[e].count_known != 0u) continue;
                auto* ec_slot = expert_count_slot_ptr(cfg.workspace_base, cfg.regions, e);
                const uint32_t rep = MemOps::load32(&ec_slot->ready_epoch);
                if (rep == cfg.epoch) {
                    MemOps::barrier_ddr();
                    const uint32_t cnt = MemOps::load32(&ec_slot->count);
                    experts[e].total_blocks = cnt;
                    experts[e].count_known = 1u;
                    --hdr->unknown_experts;
                    progressed = true;
                    if (experts[e].discovered_blocks > cnt) {
                        trigger_abort(ErrorCode::kInvalidParamOrRoute, ObjectKind::kLogicalBlock,
                                      e, cnt, experts[e].discovered_blocks);
                        return progressed;
                    }
                } else if (rep != 0u) {
                    trigger_abort(ErrorCode::kGenerationError, ObjectKind::kWeightSlot, e, cfg.epoch, rep);
                    return progressed;
                }
            }
        }

        const bool need_plan_poll = !(hdr->d_end_seen != 0u && hdr->discovered_blocks == hdr->nblocks);
        // 1. Frontier PlanReady probing: Pool D emits logical blocks monotonically (b = 0, 1, ...),
        //    so always probe up to 12 kFree slots inside the active frontier [next_b .. next_b + 15]
        //    instead of wrapping plan_scan_cursor across 50+ empty future slots.
        auto probe_plan_slot = [&](uint32_t s) __aicore__ -> bool {
            auto& bt = blocks[s];
            const uint32_t exp_g = bt.expected_gen;
            const uint32_t pr = MemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.plan_ready, s));
            if (pr == 0u || pr + 1u == exp_g) return true;
            if (pr != exp_g) {
                trigger_abort(ErrorCode::kGenerationError, ObjectKind::kLogicalBlock, s, exp_g, pr);
                return false;
            }
            MemOps::barrier_ddr();
            auto* bslot = block_slot_ptr(cfg.workspace_base, cfg.regions, s);
            const uint32_t d_epoch = MemOps::load32(&bslot->desc.epoch);
            const uint32_t d_b = MemOps::load32(&bslot->desc.b);
            const uint32_t d_kind = MemOps::load32(&bslot->desc.kind);
            const uint32_t d_expert = MemOps::load32(&bslot->desc.expert);
            const uint32_t d_first = MemOps::load32(&bslot->desc.first);
            const uint32_t d_valid = MemOps::load32(&bslot->desc.valid);

            const uint32_t expected_b = (exp_g - 1u) * B + s;
            if (d_epoch != cfg.epoch) {
                trigger_abort(ErrorCode::kGenerationError, ObjectKind::kLogicalBlock, expected_b, cfg.epoch, d_epoch);
                return false;
            }
            if (d_b != expected_b) {
                trigger_abort(ErrorCode::kInvalidParamOrRoute, ObjectKind::kLogicalBlock, s, expected_b, d_b);
                return false;
            }
            if (d_valid == 0u || d_valid > kBlockM || d_kind > 1u) {
                trigger_abort(ErrorCode::kInvalidParamOrRoute, ObjectKind::kLogicalBlock, d_b, kBlockM, d_valid);
                return false;
            }
            if (d_kind == static_cast<uint32_t>(BlockKind::kShared)) {
                if (cfg.shape.num_shared_experts == 0u || d_expert != kNone ||
                    d_first > cfg.shape.num_tokens || d_valid > cfg.shape.num_tokens - d_first) {
                    trigger_abort(ErrorCode::kInvalidParamOrRoute, ObjectKind::kLogicalBlock, d_b,
                                  cfg.shape.num_tokens, d_first + d_valid);
                    return false;
                }
            } else {
                if (d_expert >= L) {
                    trigger_abort(ErrorCode::kInvalidParamOrRoute, ObjectKind::kLogicalBlock, d_b, L, d_expert);
                    return false;
                }
                ++experts[d_expert].discovered_blocks;
                if (experts[d_expert].count_known != 0u &&
                    experts[d_expert].discovered_blocks > experts[d_expert].total_blocks) {
                    trigger_abort(ErrorCode::kInvalidParamOrRoute, ObjectKind::kLogicalBlock, d_b,
                                  experts[d_expert].total_blocks, experts[d_expert].discovered_blocks);
                    return false;
                }
            }
            bt.b = d_b;
            bt.kind = d_kind;
            bt.expert = d_expert;
            bt.first = d_first;
            bt.valid = d_valid;
            bt.gu_done = 0u;
            bt.z_done = 0u;
            bt.phase = static_cast<uint32_t>(BlockTrackPhase::kWaitX);
            if (s < kFastMaskSlots) {
                slot_exp_[s] = (d_kind == static_cast<uint32_t>(BlockKind::kRouted))
                    ? static_cast<uint16_t>(d_expert) : static_cast<uint16_t>(0xffffu);
                slot_all_act_[s] = 0u;
                slot_gen_[s] = exp_g;
                mask_set(wait_x_mask_, s);
            }
            ++hdr->wait_x_count;
            ++hdr->discovered_blocks;
            progressed = true;
            if (hdr->d_end_seen != 0u && hdr->discovered_blocks > hdr->nblocks) {
                trigger_abort(ErrorCode::kInvalidParamOrRoute, ObjectKind::kLogicalBlock, d_b,
                              hdr->nblocks, hdr->discovered_blocks);
                return false;
            }
            return true;
        };

        if (need_plan_poll && B > 0u) {
            // Advance frontier past already-discovered logical blocks (zero div/mod).
            uint32_t adv = 0u;
            while (adv < B) {
                const auto& bt = blocks[next_b_slot];
                if (bt.expected_gen > next_b_gen ||
                    (bt.expected_gen == next_b_gen && bt.phase != static_cast<uint32_t>(BlockTrackPhase::kFree))) {
                    if (++next_b_slot == B) {
                        next_b_slot = 0u;
                        ++next_b_gen;
                    }
                    ++adv;
                    continue;
                }
                break;
            }

            // Probe up to 12 kFree slots within the active frontier [next_b .. next_b + 15].
            const uint32_t max_win = (B < 16u) ? B : 16u;
            uint32_t cur_s = next_b_slot;
            uint32_t cur_g = next_b_gen;
            uint32_t free_probed = 0u;
            for (uint32_t checked = 0u; checked < max_win && free_probed < 12u; ++checked) {
                const auto& bt = blocks[cur_s];
                if (bt.phase == static_cast<uint32_t>(BlockTrackPhase::kFree) && bt.expected_gen == cur_g) {
                    ++free_probed;
                    if (!probe_plan_slot(cur_s)) return progressed;
                }
                if (++cur_s == B) {
                    cur_s = 0u;
                    ++cur_g;
                }
            }

            // Fallback sweep every 16 steps for any synthetic out-of-order block beyond +15.
            if (B > 16u && ((hdr->step_iter & 15u) == 15u)) {
                uint32_t fb_probed = 0u;
                uint32_t cur = plan_scan_cursor;
                for (uint32_t checked = 0u; checked < B && fb_probed < 4u; ++checked) {
                    const uint32_t s = cur;
                    cur = (cur + 1u < B) ? (cur + 1u) : 0u;
                    if (blocks[s].phase != static_cast<uint32_t>(BlockTrackPhase::kFree)) continue;
                    ++fb_probed;
                    if (!probe_plan_slot(s)) return progressed;
                }
                plan_scan_cursor = cur;
            }
        }

        // 2. Check XReady only for slots currently in kWaitX (O(popcount) via on-stack wait_x_mask_).
        if (hdr->wait_x_count != 0u) {
            if (B <= kFastMaskSlots) {
                for (uint32_t w = 0u; w < 2u; ++w) {
                    uint64_t rem = wait_x_mask_[w];
                    while (rem != 0ull) {
                        const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(rem));
                        rem &= (rem - 1ull);
                        const uint32_t s = (w << 6u) | bit;
                        const uint32_t exp_g = slot_gen_[s];
                        const uint32_t xr = MemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.x_ready, s));
                        if (xr == exp_g) {
                            MemOps::barrier_ddr();
                            mask_clr(wait_x_mask_, s);
                            blocks[s].phase = static_cast<uint32_t>(BlockTrackPhase::kReadyGmm1);
                            if (slot_exp_[s] == 0xffffu) {
                                mask_set(sh_g1_mask_, s);
                            } else {
                                mask_set(rt_g1_mask_, s);
                            }
                            --hdr->wait_x_count;
                            ++hdr->ready_gmm1_count;
                            progressed = true;
                        } else if (xr != 0u && xr + 1u != exp_g) {
                            trigger_abort(ErrorCode::kGenerationError, ObjectKind::kLogicalBlock,
                                          blocks[s].b, exp_g, xr);
                            return progressed;
                        }
                    }
                }
            } else {
                for (uint32_t s = 0u; s < B; ++s) {
                    auto& bt = blocks[s];
                    if (bt.phase != static_cast<uint32_t>(BlockTrackPhase::kWaitX)) continue;
                    const uint32_t exp_g = bt.expected_gen;
                    const uint32_t xr = MemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.x_ready, s));
                    if (xr == exp_g) {
                        MemOps::barrier_ddr();
                        bt.phase = static_cast<uint32_t>(BlockTrackPhase::kReadyGmm1);
                        --hdr->wait_x_count;
                        ++hdr->ready_gmm1_count;
                        progressed = true;
                    } else if (xr != 0u && xr + 1u != exp_g) {
                        trigger_abort(ErrorCode::kGenerationError, ObjectKind::kLogicalBlock, bt.b, exp_g, xr);
                        return progressed;
                    }
                }
            }
        }

        if (hdr->d_end_seen == 0u) {
            const uint32_t de = MemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.d_end, 0u));
            if (de == cfg.epoch) {
                MemOps::barrier_ddr();
                hdr->nblocks = MemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.nblocks, 0u));
                hdr->d_end_seen = 1u;
                progressed = true;
                if (hdr->discovered_blocks > hdr->nblocks) {
                    trigger_abort(ErrorCode::kInvalidParamOrRoute, ObjectKind::kLogicalBlock,
                                  0u, hdr->nblocks, hdr->discovered_blocks);
                    return progressed;
                }
            } else if (de != 0u) {
                trigger_abort(ErrorCode::kGenerationError, ObjectKind::kNone, 0u, cfg.epoch, de);
                return progressed;
            }
        }
        return progressed;
    }

    template <typename OnWeightEvt>
    __aicore__ bool advance_weight_pools_traced(OnWeightEvt&& on_evt) {
        bool progressed = false;
        const uint32_t w_ring = wpool_ring_slots(cfg.reserved);
        for (uint32_t layer = 0u; layer < 2u; ++layer) {
            if (hdr->w_unknown[layer] != 0u) {
                const auto& ready_reg = (layer == 0u) ? cfg.regions.w1_ready : cfg.regions.w2_ready;
                for (uint32_t e = 0u; e < L; ++e) {
                    if ((hdr->w_ready_seen[layer][e] & 1u) != 0u) continue;
                    const uint32_t wr = MemOps::load32(signal_ptr(cfg.workspace_base, ready_reg, e));
                    if (wr == 0u) continue;
                    if (wr != 1u) {
                        trigger_abort(ErrorCode::kGenerationError, ObjectKind::kWeightSlot,
                                      layer * L + e, 1u, wr);
                        return progressed;
                    }
                    MemOps::barrier_ddr();
                    hdr->w_ready_seen[layer][e] |= 1u;
                    if (e < 64u) w_ready_mask_[layer] |= (1ull << e);
                    --hdr->w_unknown[layer];
                    on_evt(layer == 0u ? 8u : 9u, e, 1u, e);
                    progressed = true;
                }
            }
            if (w_ring != 0u) {
                const auto& free_reg = (layer == 0u) ? cfg.regions.w1_free : cfg.regions.w2_free;
                for (uint32_t e = 0u; e < L; ++e) {
                    const uint8_t st = hdr->w_ready_seen[layer][e];
                    if ((st & 2u) != 0u || (st & 1u) == 0u) continue;
                    if (experts[e].count_known == 0u) continue;
                    const uint32_t retired = (layer == 0u) ? experts[e].w1_retired_blocks
                                                           : experts[e].w2_retired_blocks;
                    if (retired < experts[e].total_blocks) continue;
                    MemOps::barrier_ddr();
                    MemOps::store32(signal_ptr(cfg.workspace_base, free_reg, e), cfg.epoch);
                    hdr->w_ready_seen[layer][e] = static_cast<uint8_t>(st | 2u);
                    on_evt(layer == 0u ? 10u : 11u, e, 1u, e);
                    progressed = true;
                }
            }
        }
        return progressed;
    }

    __aicore__ bool advance_weight_pools() {
        return advance_weight_pools_traced([](uint32_t, uint32_t, uint32_t, uint32_t) __aicore__ {});
    }

    __aicore__ bool is_weight_ready_for_block(uint32_t layer_idx, uint32_t expert) const {
        if (expert < 64u) return (w_ready_mask_[layer_idx] & (1ull << expert)) != 0ull;
        return expert < L && (hdr->w_ready_seen[layer_idx][expert] & 1u) != 0u;
    }

    __aicore__ bool all_act_ready(uint32_t s, uint32_t g, uint32_t num_a, uint32_t start_a = 0u) const {
        const uint32_t Amax = cfg.shape.a_max();
        for (uint32_t a = start_a; a < num_a; ++a) {
            if (MemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.act_ready,
                                          act_ready_flat_idx(s, a, Amax))) != g) {
                return false;
            }
        }
        return true;
    }

    // Wraparound ABA safety guard: zero cost when job_tail < kGmmJobRingCap (256 jobs = 128 blocks)
    // or in SPSC mode (where AICs never touch hdr->jobs[]).
    __aicore__ bool can_push_job() const {
        const uint32_t tail = hdr->job_tail_shadow;
        if (tail - hdr->job_head_shadow >= kGmmJobRingCap) return false;
        if (use_spsc_ || tail < kGmmJobRingCap) return true;
        const uint32_t oldest_reused_seq = tail - kGmmJobRingCap;
        for (uint32_t w = 0u; w < hdr->num_workers; ++w) {
            if (MemOps::load32(&hdr->worker_cursor[w].value) <= oldest_reused_seq) return false;
        }
        return true;
    }

    // Count published jobs still having at least one unclaimed tile in the single FIFO ring
    // (both total and Routed-only in one pass). Cache bit 1 (0x2u) in job_shadow[idx].retired once
    // both domains are fully claimed so already-claimed executing / Opt-4 deferred-FixSync blocks
    // spend ZERO DDR loads on future steps and never starve the ring admission window.
    __aicore__ void count_unclaimed_jobs_pair(
        uint32_t& out_all, uint32_t& out_routed,
        uint32_t& out_routed_d0, uint32_t& out_routed_d1
    ) {
        uint32_t all_cnt = 0u;
        uint32_t routed_cnt = 0u;
        uint32_t rt_d0 = 0u;
        uint32_t rt_d1 = 0u;
        const uint32_t head = hdr->job_head_shadow;
        const uint32_t tail = hdr->job_tail_shadow;
        for (uint32_t seq = head; seq < tail; ++seq) {
            const uint32_t idx = seq & kGmmJobRingMask;
            auto& sh = hdr->job_shadow[idx];
            if ((sh.retired & 3u) != 0u) continue;
            bool d0_open = false;
            bool d1_open = false;
            if (use_spsc_) {
                d0_open = (sh.spsc_next_d0 < sh.split_n);
                d1_open = (sh.spsc_next_d1 < sh.num_tiles);
            } else {
                const auto* job = &hdr->jobs[idx];
                d0_open = MemOps::load32(&job->claim_dom0.value) < kGmmClaimDoneSentinel;
                d1_open = MemOps::load32(&job->claim_dom1.value) < kGmmClaimDoneSentinel;
            }
            if (d0_open || d1_open) {
                ++all_cnt;
                if (sh.kind == static_cast<uint32_t>(BlockKind::kRouted)) {
                    ++routed_cnt;
                    if (d0_open) ++rt_d0;
                    if (d1_open) ++rt_d1;
                }
            } else {
                sh.retired |= 2u;  // permanently claimed; skip on future steps
            }
        }
        out_all = all_cnt;
        out_routed = routed_cnt;
        out_routed_d0 = rt_d0;
        out_routed_d1 = rt_d1;
    }

    // Publish ready block-layer jobs into the single FIFO ring with ONE batched DSB_DDR + job_tail store:
    //   - Priority 1: Shared GMM1 & Shared GMM2 (unchanged from d8fe77f, fills Dispatch startup)
    //   - Priority 2/3: Routed GMM1 & GMM2 under bounded UNCLAIMED admission (`routed_cap`),
    //     ascending-expert locality, Wave-0 bridge cushion, expert-closing W1Free guard,
    //     and hysteresis watermark (kGmm2WatermarkHi).
    __aicore__ bool publish_ready_jobs() {
        if (hdr->ready_gmm1_count == 0u && hdr->ready_gmm2_count == 0u) return false;
        const uint32_t Amax = cfg.shape.a_max();
        const uint32_t start_tail = hdr->job_tail_shadow;
        uint32_t unclaimed_all = 0u;
        uint32_t routed_queued = 0u;
        uint32_t routed_queued_d0 = 0u;
        uint32_t routed_queued_d1 = 0u;
        if (hdr->num_workers <= 1u) {
            routed_queued = hdr->active_routed_jobs;
            routed_queued_d0 = routed_queued;
            routed_queued_d1 = routed_queued;
            unclaimed_all = hdr->active_jobs;
        } else {
            count_unclaimed_jobs_pair(unclaimed_all, routed_queued, routed_queued_d0, routed_queued_d1);
        }

        auto stage_block_job = [&](uint32_t s, uint32_t layer, uint32_t num_tiles, bool allow_w0) __aicore__ -> bool {
            if (!can_push_job()) return false;
            auto& bt = blocks[s];
            const bool is_routed = (bt.kind == static_cast<uint32_t>(BlockKind::kRouted));
            uint32_t task_flags = 0u;
            if (is_routed && experts[bt.expert].count_known != 0u) {
                const uint32_t prev_dispatched = (layer == 1u) ? experts[bt.expert].w1_dispatched_blocks
                                                               : experts[bt.expert].w2_dispatched_blocks;
                if (prev_dispatched + 1u >= experts[bt.expert].total_blocks) {
                    task_flags |= static_cast<uint32_t>(GmmTaskFlags::kIsLastWeightReader);
                    if ((cfg.reserved & 67108864u) != 0u) {
                        const uint32_t prev_retired = (layer == 1u) ? experts[bt.expert].w1_retired_blocks
                                                                    : experts[bt.expert].w2_retired_blocks;
                        if (prev_retired + 1u >= experts[bt.expert].total_blocks) {
                            task_flags |= static_cast<uint32_t>(GmmTaskFlags::kSafeWeightDrop);
                        }
                    }
                }
            }
            const uint32_t seq = hdr->job_tail_shadow;
            const uint32_t idx = seq & kGmmJobRingMask;
            // Alternate 5:4 / 4:5 across blocks (bt.b) so odd-tile GMM1 (e.g. M128 A_routed=9)
            // stays 50:50 balanced across dom0/dom1 even under skewed or single-hot routing
            // (only the single middle slice n=4 is shared across halves; all other 8/9 stay local).
            const uint32_t parity_key = bt.b;
            const uint32_t split_n =
                half_domain_split_n(num_tiles, parity_key, (cfg.reserved & 524288u) != 0u);

            auto& sh = hdr->job_shadow[idx];
            sh.slot = s;
            sh.gen = bt.expected_gen;
            sh.b = bt.b;
            sh.expert = bt.expert;
            sh.first = bt.first;
            sh.valid = bt.valid;
            sh.layer = layer;
            sh.num_tiles = num_tiles;
            sh.split_n = split_n;
            sh.retired = 0u;
            sh.kind = bt.kind;
            sh.flags = task_flags;
            sh.spsc_next_d0 = 0u;
            sh.spsc_next_d1 = split_n;
            sh.spsc_done = 0u;

            if (!use_spsc_) {
                GmmBlockJobMeta m{};
                m.slot = s;
                m.gen = bt.expected_gen;
                m.b = bt.b;
                m.expert = bt.expert;
                m.first = bt.first;
                m.valid = bt.valid;
                m.num_tiles = num_tiles;
                m.split_n = split_n;
                m.layer = layer;
                m.kind = bt.kind;
                m.flags = task_flags;
                m.allow_w0 = allow_w0 ? 1u : 0u;

                auto& job = hdr->jobs[idx];
                store_block_job_meta<MemOps>(&job, m);
                MemOps::store32(&job.claim_dom0.value, kGmmClaimDoneSentinel - split_n);
                MemOps::store32(&job.claim_dom1.value, kGmmClaimDoneSentinel - (num_tiles - split_n));
                MemOps::store32(&job.done_tiles.value, 0u);
            }

            hdr->job_tail_shadow = seq + 1u;
            ++hdr->active_jobs;
            ++unclaimed_all;
            if (is_routed) {
                ++hdr->active_routed_jobs;
                ++routed_queued;
                if (split_n > 0u) ++routed_queued_d0;
                if (num_tiles > split_n) ++routed_queued_d1;
                if (layer == 1u) {
                    ++experts[bt.expert].w1_dispatched_blocks;
                } else {
                    ++experts[bt.expert].w2_dispatched_blocks;
                    ++routed_gmm2_dispatched_;
                }
            }
            if (layer == 1u) {
                --hdr->ready_gmm1_count;
                bt.phase = static_cast<uint32_t>(BlockTrackPhase::kGmm1Inflight);
                if (is_routed) mask_clr(rt_g1_mask_, s);
                else mask_clr(sh_g1_mask_, s);
            } else {
                --hdr->ready_gmm2_count;
                bt.phase = static_cast<uint32_t>(BlockTrackPhase::kGmm2Inflight);
                if (is_routed) mask_clr(rt_g2_mask_, s);
                else mask_clr(sh_g2_mask_, s);
            }
            return true;
        };

        const bool fast_mask = (B <= kFastMaskSlots);

        auto count_routed_ready_gmm1 = [&]() __aicore__ -> uint32_t {
            if (fast_mask) {
                return static_cast<uint32_t>(__builtin_popcountll(rt_g1_mask_[0]) +
                                             __builtin_popcountll(rt_g1_mask_[1]));
            }
            uint32_t cnt = 0u;
            for (uint32_t s = 0u; s < B; ++s) {
                if (blocks[s].kind == static_cast<uint32_t>(BlockKind::kRouted) &&
                    blocks[s].phase == static_cast<uint32_t>(BlockTrackPhase::kReadyGmm1)) {
                    ++cnt;
                }
            }
            return cnt;
        };

        // Priority 1: Shared GMM1 (fills Dispatch cold start by default; demoted below Routed when
        // cfg.reserved bit 12 = 4096 so Routed RDMA starts earlier and local Shared overlaps Combine's
        // tail gap_g_to_c); Shared GMM2 runs at P1 only for single-worker or when block slots are tight.
        const bool more_blocks_coming = !(hdr->d_end_seen != 0u && hdr->discovered_blocks == hdr->nblocks);
        const uint32_t occupied_slots_pre =
            hdr->wait_x_count + hdr->ready_gmm1_count + hdr->ready_gmm2_count + hdr->active_jobs;
        const bool slots_tight_pre =
            more_blocks_coming && ((hdr->discovered_blocks >= B) || (B <= occupied_slots_pre + 4u));
        const bool demote_shared = ((cfg.reserved & 4096u) != 0u) && (hdr->num_workers > 1u);
        const bool shared_gmm1_p1 = (!demote_shared) || slots_tight_pre;
        const bool shared_gmm2_p1 = (hdr->num_workers <= 1u) || slots_tight_pre;

        auto try_stage_shared_gmm2 = [&](uint32_t s) __aicore__ -> bool {
            if (fast_mask) {
                if (slot_all_act_[s] != 0u) {
                    return stage_block_job(s, 2u, O, true);
                }
                const uint32_t exp_g = slot_gen_[s];
                const uint32_t a0 = MemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.act_ready,
                                                              act_ready_flat_idx(s, 0u, Amax)));
                if (a0 == exp_g) {
                    const bool all_ok = external_dispatcher ? true : all_act_ready(s, exp_g, A_shared, 1u);
                    if (all_ok) {
                        slot_all_act_[s] = 1u;
                        blocks[s].all_act_seen = 1u;
                    }
                    return stage_block_job(s, 2u, O, all_ok);
                }
                return true;
            }
            auto& bt = blocks[s];
            if (bt.all_act_seen != 0u) {
                return stage_block_job(s, 2u, O, true);
            }
            const uint32_t a0 = MemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.act_ready,
                                                          act_ready_flat_idx(s, 0u, Amax)));
            if (a0 == bt.expected_gen) {
                const bool all_ok = external_dispatcher ? true : all_act_ready(s, bt.expected_gen, A_shared, 1u);
                if (all_ok) bt.all_act_seen = 1u;
                return stage_block_job(s, 2u, O, all_ok);
            }
            return true;
        };

        if (cfg.shape.num_shared_experts != 0u && (shared_gmm1_p1 || shared_gmm2_p1)) {
            if (fast_mask) {
                if (shared_gmm1_p1 && mask_any(sh_g1_mask_)) {
                    bool ok = true;
                    for (uint32_t w = 0u; w < 2u && ok; ++w) {
                        uint64_t rem = sh_g1_mask_[w];
                        while (rem != 0ull) {
                            const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(rem));
                            rem &= (rem - 1ull);
                            if (!stage_block_job((w << 6u) | bit, 1u, A_shared, true)) {
                                ok = false;
                                break;
                            }
                        }
                    }
                }
                if (shared_gmm2_p1 && mask_any(sh_g2_mask_)) {
                    bool ok = true;
                    for (uint32_t w = 0u; w < 2u && ok; ++w) {
                        uint64_t rem = sh_g2_mask_[w];
                        while (rem != 0ull) {
                            const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(rem));
                            rem &= (rem - 1ull);
                            if (!try_stage_shared_gmm2((w << 6u) | bit)) {
                                ok = false;
                                break;
                            }
                        }
                    }
                }
            } else {
                for (uint32_t s = 0u; s < B; ++s) {
                    auto& bt = blocks[s];
                    if (bt.kind != static_cast<uint32_t>(BlockKind::kShared)) continue;
                    if (shared_gmm1_p1 && bt.phase == static_cast<uint32_t>(BlockTrackPhase::kReadyGmm1)) {
                        if (!stage_block_job(s, 1u, A_shared, true)) break;
                    } else if (shared_gmm2_p1 && bt.phase == static_cast<uint32_t>(BlockTrackPhase::kReadyGmm2)) {
                        if (!try_stage_shared_gmm2(s)) break;
                    }
                }
            }
        }

        // Priority 2/3: Routed GMM1 & Routed GMM2 under bounded UNCLAIMED admission + watermark.
        // Multi-worker smooth-feed policy (default when cfg.reserved bit 8 == 0):
        //   - Tighter GMM1 unclaimed queue cap (3, 2 with bit 10 = 1024, or full-wave min_wave_routed = 4
        //     with bit 13 = 8192) eliminates mid-run FIFO head-of-line blocking ahead of GMM2.
        //   - Early kickstart: first 2 Routed GMM2 blocks bypass watermark (wm=1) so Combine RDMA
        //     starts ~35 us earlier.
        //   - Tight tail drain (<= 4 Routed GMM1 AND no full GMM2 wave ready) eliminates 82-128 us
        //     pre-tail GMM2 freeze and 15-18 block tail avalanche while hiding final SwiGLU.
        //   - Bit 8 (256): restore legacy <=8 tail drain + cap=min_wave+2 + no kickstart (A/B).
        //   - Bit 9 (512): fine-grain watermark_hi = 2 (instead of default 3).
        //   - Bit 12 (4096): demote SharedGMM1 & SharedGMM2 below Routed (Routed-first + tail overlap).
        //   - Bit 13 (8192): set gmm1_cap = min_wave_routed (4 on 32 AICs) to avoid cap<=3 wave starvation.
        const bool smooth_gmm2 = (hdr->num_workers > 1u) && ((cfg.reserved & 256u) == 0u);
        const uint32_t wm_hi = (smooth_gmm2 && ((cfg.reserved & 512u) != 0u)) ? 2u : kGmm2WatermarkHi;
        const uint32_t min_wave_routed = (A_routed != 0u) ? ((hdr->num_workers + A_routed - 1u) / A_routed) : 1u;
        const uint32_t auto_routed_cap = (hdr->num_workers <= 1u) ? 1u : (min_wave_routed + 2u);
        const uint32_t routed_cap = (kRoutedActiveCapOverride != 0u) ? kRoutedActiveCapOverride : auto_routed_cap;
        uint32_t gmm1_cap = routed_cap;
        if (smooth_gmm2 && kRoutedActiveCapOverride == 0u) {
            if ((cfg.reserved & 8192u) != 0u) {
                gmm1_cap = min_wave_routed;
            } else {
                const uint32_t tight_cap = ((cfg.reserved & 1024u) != 0u) ? 2u : 3u;
                const uint32_t target_cap = external_dispatcher ? tight_cap : min_wave_routed;
                gmm1_cap = (min_wave_routed < target_cap) ? min_wave_routed : target_cap;
            }
        }

        uint32_t rt_g1_cnt = count_routed_ready_gmm1();
        const bool any_routed_ready = fast_mask
            ? (rt_g1_cnt != 0u || mask_any(rt_g2_mask_))
            : (rt_g1_cnt != 0u || hdr->ready_gmm2_count != 0u);

        if (routed_queued < routed_cap && any_routed_ready) {
            auto probe_runnable_routed_gmm2 = [&]() __aicore__ -> uint32_t {
                if (hdr->ready_gmm2_count == 0u) return 0u;
                uint32_t cnt = 0u;
                if (fast_mask) {
                    for (uint32_t w = 0u; w < 2u; ++w) {
                        uint64_t rem = rt_g2_mask_[w];
                        while (rem != 0ull) {
                            const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(rem));
                            rem &= (rem - 1ull);
                            const uint32_t s = (w << 6u) | bit;
                            if (!is_weight_ready_for_block(1u, slot_exp_[s])) continue;
                            if (slot_all_act_[s] != 0u) {
                                ++cnt;
                            } else if (MemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.act_ready,
                                                                 act_ready_flat_idx(s, 0u, Amax))) == slot_gen_[s]) {
                                if (external_dispatcher || all_act_ready(s, slot_gen_[s], A_routed, 1u)) {
                                    slot_all_act_[s] = 1u;
                                    blocks[s].all_act_seen = 1u;
                                }
                                ++cnt;
                            }
                        }
                    }
                    return cnt;
                }
                for (uint32_t s = 0u; s < B; ++s) {
                    auto& bt = blocks[s];
                    if (bt.kind != static_cast<uint32_t>(BlockKind::kRouted)) continue;
                    if (bt.phase != static_cast<uint32_t>(BlockTrackPhase::kReadyGmm2)) continue;
                    if (!is_weight_ready_for_block(1u, bt.expert)) continue;
                    if (bt.all_act_seen != 0u) {
                        ++cnt;
                    } else if (MemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.act_ready,
                                                         act_ready_flat_idx(s, 0u, Amax))) == bt.expected_gen) {
                        if (external_dispatcher || all_act_ready(s, bt.expected_gen, A_routed, 1u)) {
                            bt.all_act_seen = 1u;
                        }
                        ++cnt;
                    }
                }
                return cnt;
            };

            auto publish_routed_gmm2 = [&](uint32_t& io_runnable, uint32_t min_reserve) __aicore__ {
                if (hdr->ready_gmm2_count == 0u || io_runnable <= min_reserve) return;
                if (fast_mask) {
                    for (uint32_t e = 0u; e < L && mask_any(rt_g2_mask_) &&
                                          routed_queued < routed_cap &&
                                          io_runnable > min_reserve; ++e) {
                        if (!is_weight_ready_for_block(1u, e)) continue;
                        for (uint32_t w = 0u; w < 2u && routed_queued < routed_cap &&
                                              io_runnable > min_reserve; ++w) {
                            uint64_t rem = rt_g2_mask_[w];
                            while (rem != 0ull && routed_queued < routed_cap && io_runnable > min_reserve) {
                                const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(rem));
                                rem &= (rem - 1ull);
                                const uint32_t s = (w << 6u) | bit;
                                if (slot_exp_[s] != e) continue;
                                if (slot_all_act_[s] != 0u) {
                                    if (!stage_block_job(s, 2u, O, true)) return;
                                    if (io_runnable > 0u) --io_runnable;
                                } else {
                                    const uint32_t exp_g = slot_gen_[s];
                                    const uint32_t a0 = MemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.act_ready,
                                                                                  act_ready_flat_idx(s, 0u, Amax)));
                                    if (a0 == exp_g) {
                                        const bool all_ok = external_dispatcher ? true : all_act_ready(s, exp_g, A_routed, 1u);
                                        if (all_ok) {
                                            slot_all_act_[s] = 1u;
                                            blocks[s].all_act_seen = 1u;
                                        }
                                        if (!stage_block_job(s, 2u, O, all_ok)) return;
                                        if (io_runnable > 0u) --io_runnable;
                                    }
                                }
                            }
                        }
                    }
                    return;
                }
                for (uint32_t e = 0u; e < L && hdr->ready_gmm2_count != 0u &&
                                      routed_queued < routed_cap &&
                                      io_runnable > min_reserve; ++e) {
                    if (!is_weight_ready_for_block(1u, e)) continue;
                    for (uint32_t s = 0u; s < B && hdr->ready_gmm2_count != 0u &&
                                          routed_queued < routed_cap &&
                                          io_runnable > min_reserve; ++s) {
                        auto& bt = blocks[s];
                        if (bt.kind != static_cast<uint32_t>(BlockKind::kRouted)) continue;
                        if (bt.phase != static_cast<uint32_t>(BlockTrackPhase::kReadyGmm2)) continue;
                        if (bt.expert != e) continue;
                        if (bt.all_act_seen != 0u) {
                            if (!stage_block_job(s, 2u, O, true)) return;
                            if (io_runnable > 0u) --io_runnable;
                        } else {
                            const uint32_t a0 = MemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.act_ready,
                                                                          act_ready_flat_idx(s, 0u, Amax)));
                            if (a0 == bt.expected_gen) {
                                const bool all_ok = external_dispatcher ? true : all_act_ready(s, bt.expected_gen, A_routed, 1u);
                                if (all_ok) bt.all_act_seen = 1u;
                                if (!stage_block_job(s, 2u, O, all_ok)) return;
                                if (io_runnable > 0u) --io_runnable;
                            }
                        }
                    }
                }
            };

            // Under parity-alternating split_n (bit 19) + strict half-domain (bit 18 or bit 20),
            // allow GMM1 admission up to routed_cap whenever either half has < gmm1_cap unclaimed
            // blocks (e.g. at an e_even -> e_odd 5:4 -> 4:5 boundary where Half 1 drains e_even
            // first and immediately needs e_odd staged to avoid an inter-expert bubble).
            const bool parity_strict_admit =
                (hdr->num_workers > 1u) &&
                ((cfg.reserved & 524288u) != 0u) &&
                ((cfg.reserved & (262144u | 1048576u)) != 0u);
            auto can_stage_gmm1 = [&](uint32_t max_queued) __aicore__ -> bool {
                if (routed_queued < max_queued) return true;
                if (!parity_strict_admit) return false;
                const uint32_t min_dom =
                    (routed_queued_d0 < routed_queued_d1) ? routed_queued_d0 : routed_queued_d1;
                return (routed_queued < routed_cap) && (min_dom < max_queued);
            };

            auto publish_routed_gmm1_for_expert = [&](uint32_t e, uint32_t max_queued) __aicore__ {
                if (e >= L || rt_g1_cnt == 0u || !is_weight_ready_for_block(0u, e)) return;
                if (fast_mask) {
                    if (!mask_any(rt_g1_mask_)) return;
                    for (uint32_t w = 0u; w < 2u && can_stage_gmm1(max_queued) && rt_g1_cnt != 0u; ++w) {
                        uint64_t rem = rt_g1_mask_[w];
                        while (rem != 0ull && can_stage_gmm1(max_queued) && rt_g1_cnt != 0u) {
                            const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(rem));
                            rem &= (rem - 1ull);
                            const uint32_t s = (w << 6u) | bit;
                            if (slot_exp_[s] != e) continue;
                            if (!stage_block_job(s, 1u, A_routed, true)) return;
                            --rt_g1_cnt;
                        }
                    }
                    return;
                }
                for (uint32_t s = 0u; s < B && rt_g1_cnt != 0u &&
                                      can_stage_gmm1(max_queued); ++s) {
                    auto& bt = blocks[s];
                    if (bt.kind != static_cast<uint32_t>(BlockKind::kRouted)) continue;
                    if (bt.phase != static_cast<uint32_t>(BlockTrackPhase::kReadyGmm1)) continue;
                    if (bt.expert != e) continue;
                    if (!stage_block_job(s, 1u, A_routed, true)) return;
                    --rt_g1_cnt;
                }
            };

            uint32_t runnable_gmm2 = probe_runnable_routed_gmm2();

            // 2a. Multi-worker tail GMM1 drain: finish the final <= 4 Routed GMM1 blocks (~1 AIC wave)
            //     ahead of sub-watermark GMM2 so final SwiGLU (~15-20 us) hides behind the final
            //     GMM2 wave without freezing a ready GMM2 wave (legacy bit 8 restores <= 8).
            const bool multi_tail_drain =
                (hdr->num_workers > 1u && hdr->d_end_seen != 0u &&
                 rt_g1_cnt > 0u &&
                 (smooth_gmm2
                     ? (rt_g1_cnt <= 4u && hdr->gmm2_burst_active == 0u && runnable_gmm2 < wm_hi)
                     : (rt_g1_cnt <= 8u)));
            if (multi_tail_drain) {
                for (uint32_t e = 0u; e < L && rt_g1_cnt != 0u &&
                                      routed_queued < routed_cap; ++e) {
                    publish_routed_gmm1_for_expert(e, routed_cap);
                }
                hdr->gmm2_burst_active = 0u;
            }

            // 2b. Hysteresis watermark on runnable Routed GMM2 (enter at >= effective_wm_hi,
            //     stay in burst until ready batch drains to 0). First 2 Routed GMM2 blocks
            //     kickstart at wm=1 under smooth_gmm2 so Combine RDMA overlaps earlier.
            const uint32_t effective_wm_hi =
                (smooth_gmm2 && routed_gmm2_dispatched_ < 2u) ? 1u : wm_hi;
            if (!multi_tail_drain) {
                if (hdr->gmm2_burst_active == 0u) {
                    if (runnable_gmm2 >= effective_wm_hi) {
                        hdr->gmm2_burst_active = 1u;
                    }
                } else if (runnable_gmm2 == 0u) {
                    hdr->gmm2_burst_active = 0u;
                }

                if (hdr->gmm2_burst_active != 0u && routed_queued < routed_cap) {
                    publish_routed_gmm2(runnable_gmm2, 0u);
                    if (runnable_gmm2 == 0u) {
                        hdr->gmm2_burst_active = 0u;
                    }
                }
            }

            // 2c. Default (or after GMM2 burst drains): publish Routed GMM1 in ascending expert order.
            if (hdr->gmm2_burst_active == 0u && rt_g1_cnt != 0u &&
                can_stage_gmm1(gmm1_cap)) {
                for (uint32_t e = 0u; e < L && rt_g1_cnt != 0u &&
                                      can_stage_gmm1(gmm1_cap); ++e) {
                    publish_routed_gmm1_for_expert(e, gmm1_cap);
                }
            }

            // 2d. Fallback: if no more Routed GMM1 can fill gmm1_cap (waiting on Dispatch/W1 or tail),
            //     immediately publish any runnable Routed GMM2 to keep AICs 100% busy.
            if (runnable_gmm2 > 0u && routed_queued < routed_cap &&
                (routed_queued < gmm1_cap || rt_g1_cnt == 0u)) {
                publish_routed_gmm2(runnable_gmm2, 0u);
            }
        }

        // Priority 4 (multi-worker): Routed-first Shared GMM1 (when bit 12 = 4096) & Shared GMM2
        // gap-fill + tail wave packing:
        //   - Startup/mid-run: fills AICs only when no Routed work is queued (routed_queued == 0),
        //     bounded under demote_shared so arriving Routed blocks preempt within ~5-10 us.
        //   - Tail (DEnd seen && all Routed GMM1 dispatched): packs remaining SharedGMM1 BEFORE
        //     SharedGMM2 into underfilled tail waves so Shared SwiGLU finishes before SharedGMM2
        //     and local zero-RDMA Shared work hides Combine's 42-60 us gap_g_to_c tail.
        const bool any_sh_g1 = fast_mask ? mask_any(sh_g1_mask_) : (hdr->ready_gmm1_count != 0u);
        const bool any_sh_g2 = fast_mask ? mask_any(sh_g2_mask_) : (hdr->ready_gmm2_count != 0u);
        const bool need_p4_sh1 = (cfg.shape.num_shared_experts != 0u && !shared_gmm1_p1 && any_sh_g1);
        const bool need_p4_sh2 = (cfg.shape.num_shared_experts != 0u && !shared_gmm2_p1 && any_sh_g2);
        if (need_p4_sh1 || need_p4_sh2) {
            bool all_routed_gmm2_dispatched = (hdr->unknown_experts == 0u);
            if (all_routed_gmm2_dispatched) {
                for (uint32_t e = 0u; e < L; ++e) {
                    if (experts[e].w2_dispatched_blocks < experts[e].total_blocks) {
                        all_routed_gmm2_dispatched = false;
                        break;
                    }
                }
            }
            const bool all_routed_gmm1_done =
                (hdr->d_end_seen != 0u && hdr->discovered_blocks == hdr->nblocks &&
                 hdr->wait_x_count == 0u && rt_g1_cnt == 0u);
            // Step C1-Tail: When SharedGMM2 writes directly to output_y via Fixpipe
            // BF16 atomic-add (decoupled from Combine), additionally require all
            // staged Routed tiles to be claimed (`routed_queued == 0u`) before
            // entering SharedGMM2 tail so Shared tiles never jump ahead of Routed
            // tiles in the ring; optionally wake borrowed Pool W helpers early.
            const bool defer_shared_gmm2_tail =
                ((cfg.flags & kFlagGmmDirectSharedAtomicY) != 0u) &&
                cfg.shape.num_shared_experts == 1u &&
                !cfg.output_is_fp32 && !cfg.enable_rms_norm && cfg.output_y != 0u;
            const bool routed_tail_drained =
                all_routed_gmm2_dispatched && (routed_queued == 0u);
            if (defer_shared_gmm2_tail && routed_tail_drained &&
                ((cfg.flags & kFlagEarlyPoolWReduce) != 0u)) {
                MemOps::store32(routed_tail_ready_ptr(cfg.workspace_base, cfg.regions), cfg.epoch);
            }

            if (need_p4_sh1) {
                const uint32_t shared_gmm1_wave =
                    (A_shared != 0u) ? ((hdr->num_workers + A_shared - 1u) / A_shared) : 1u;
                const uint32_t sh1_gap_cap = external_dispatcher
                    ? (shared_gmm1_wave < 2u ? shared_gmm1_wave : 2u)
                    : shared_gmm1_wave;
                const uint32_t sh1_cap = all_routed_gmm2_dispatched
                    ? B
                    : (all_routed_gmm1_done ? shared_gmm1_wave : sh1_gap_cap);
                const bool tail_fill_sh1 = all_routed_gmm1_done && (unclaimed_all < shared_gmm1_wave);
                if (all_routed_gmm2_dispatched || tail_fill_sh1 ||
                    (routed_queued == 0u && unclaimed_all < sh1_cap)) {
                    if (fast_mask) {
                        bool ok = true;
                        for (uint32_t w = 0u; w < 2u && ok &&
                                              (all_routed_gmm2_dispatched || unclaimed_all < sh1_cap); ++w) {
                            uint64_t rem = sh_g1_mask_[w];
                            while (rem != 0ull && (all_routed_gmm2_dispatched || unclaimed_all < sh1_cap)) {
                                const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(rem));
                                rem &= (rem - 1ull);
                                if (!stage_block_job((w << 6u) | bit, 1u, A_shared, true)) {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                    } else {
                        for (uint32_t s = 0u; s < B && hdr->ready_gmm1_count != 0u &&
                                              (all_routed_gmm2_dispatched || unclaimed_all < sh1_cap); ++s) {
                            auto& bt = blocks[s];
                            if (bt.kind != static_cast<uint32_t>(BlockKind::kShared)) continue;
                            if (bt.phase != static_cast<uint32_t>(BlockTrackPhase::kReadyGmm1)) continue;
                            if (!stage_block_job(s, 1u, A_shared, true)) break;
                        }
                    }
                }
            }

            if (need_p4_sh2) {
                // Strictly defer SharedGMM2 until ALL Routed GMM2 blocks have been dispatched
                // (and all Routed tiles claimed under Step C1-Tail); small-B wraparound
                // deadlock escape is handled by slots_tight_pre at P1.
                const bool sh2_tail_ready = defer_shared_gmm2_tail
                    ? routed_tail_drained
                    : all_routed_gmm2_dispatched;
                if (sh2_tail_ready) {
                    if (fast_mask) {
                        bool ok = true;
                        for (uint32_t w = 0u; w < 2u && ok; ++w) {
                            uint64_t rem = sh_g2_mask_[w];
                            while (rem != 0ull) {
                                const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(rem));
                                rem &= (rem - 1ull);
                                if (!try_stage_shared_gmm2((w << 6u) | bit)) {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                    } else {
                        for (uint32_t s = 0u; s < B && hdr->ready_gmm2_count != 0u; ++s) {
                            auto& bt = blocks[s];
                            if (bt.kind != static_cast<uint32_t>(BlockKind::kShared)) continue;
                            if (bt.phase != static_cast<uint32_t>(BlockTrackPhase::kReadyGmm2)) continue;
                            if (!try_stage_shared_gmm2(s)) break;
                        }
                    }
                }
            }
        }

        if (hdr->job_tail_shadow != start_tail) {
            if (!use_spsc_) {
                MemOps::barrier_ddr();
                MemOps::store32(&hdr->job_tail.value, hdr->job_tail_shadow);
            }
            return true;
        }
        return false;
    }

    __aicore__ bool all_experts_released() const {
        if (hdr->w_unknown[0] != 0u || hdr->w_unknown[1] != 0u) return false;
        if (wpool_ring_slots(cfg.reserved) != 0u) {
            for (uint32_t e = 0u; e < L; ++e) {
                if ((hdr->w_ready_seen[0][e] & 2u) == 0u || (hdr->w_ready_seen[1][e] & 2u) == 0u) return false;
            }
        }
        return true;
    }

    template <typename OnWeightEvt>
    __aicore__ bool step_traced(bool& out_progressed, bool force_full_abort_scan, OnWeightEvt&& on_evt) {
        if (hdr->initialized == 0u) init();
        ++hdr->step_iter;
        const uint32_t target_aborted =
            external_dispatcher ? hdr->num_workers : (hdr->num_workers > 0u ? hdr->num_workers - 1u : 0u);
        bool progressed = retire_completed_jobs();
        // Low-latency JIT SPSC fast-pump: immediately feed idle / want_seq AICs from already-staged
        // home-domain jobs (<0.8 us) BEFORE running upstream DDR polls (never steals prematurely).
        if (use_spsc_ && hdr->active_jobs > 0u && hdr->aborted == 0u &&
            pump_spsc_queues(/*allow_cross_steal=*/false)) {
            progressed = true;
        }
        if (check_external_abort(force_full_abort_scan)) {
            out_progressed = true;
            return MemOps::load32(&hdr->aborted_workers.value) >= target_aborted;
        }
        if (poll_upstream_signals()) progressed = true;
        if (hdr->aborted != 0u) {
            out_progressed = true;
            return MemOps::load32(&hdr->aborted_workers.value) >= target_aborted;
        }
        if (advance_weight_pools_traced(on_evt)) progressed = true;
        if (hdr->aborted != 0u) {
            out_progressed = true;
            return MemOps::load32(&hdr->aborted_workers.value) >= target_aborted;
        }
        if (publish_ready_jobs()) progressed = true;
        if (!tail_drain_published_ &&
            hdr->d_end_seen != 0u &&
            hdr->discovered_blocks == hdr->nblocks &&
            hdr->wait_x_count == 0u &&
            hdr->ready_gmm1_count == 0u &&
            hdr->ready_gmm2_count == 0u &&
            (hdr->nblocks - hdr->completed_blocks) <= 4u) {
            tail_drain_published_ = true;
            MemOps::barrier_ddr();
            MemOps::store32(&hdr->tail_drain_flag.value, 1u);
        }
        if (use_spsc_ && pump_spsc_queues(/*allow_cross_steal=*/true)) progressed = true;
        out_progressed = progressed;

        if (hdr->d_end_seen != 0u &&
            hdr->completed_blocks == hdr->nblocks &&
            all_experts_released() &&
            hdr->active_jobs == 0u) {
            MemOps::barrier_ddr();
            MemOps::store32(signal_ptr(cfg.workspace_base, cfg.regions.g_end, 0u), cfg.epoch);
            MemOps::store32(&hdr->pool_shutdown.value, 1u);
            return true;
        }
        return false;
    }

    __aicore__ bool step(bool& out_progressed, bool force_full_abort_scan = false) {
        return step_traced(out_progressed, force_full_abort_scan,
                           [](uint32_t, uint32_t, uint32_t, uint32_t) __aicore__ {});
    }

    __aicore__ bool step() {
        bool ignored = false;
        return step(ignored, true);
    }
};

// Trait hook allowing Ascend A5 AicTileExecutor to defer job done_tiles atomic increment
// (decentralized ring) or plain done_seq store (SPSC zero-atomic mode) alongside PIPE_FIX.
template <typename TileExecutor, typename = void>
struct GmmExecutorDeferredDone {
    __aicore__ static inline bool try_attach_atomic(TileExecutor&, __gm__ uint32_t*) {
        return false;
    }
    __aicore__ static inline bool try_attach_store(TileExecutor&, __gm__ uint32_t*, uint32_t) {
        return false;
    }
};

// Trait hook for optional compile-time scheduler & idle-cause tracing (zero cost when disabled).
template <typename TileExecutor, typename = void>
struct GmmExecutorTraceHook {
    static constexpr bool kEnabled = false;
    __aicore__ static inline uint64_t now(const TileExecutor&) { return 0ull; }
    __aicore__ static inline void record(TileExecutor&, uint64_t, uint64_t, uint32_t, uint32_t, uint32_t, uint32_t) {}
};

// Trait hook allowing AicTileExecutor to run next-tile GM prefetch on PIPE_S while the current
// tile's final K-block MTE2/MMA is still draining in hardware (CPU mock executors fall back to 4-arg execute).
template <typename TileExecutor, typename = void>
struct GmmExecutorPrefetch {
    template <typename AbortFn, typename PrefetchFn>
    __aicore__ static inline void execute(
        TileExecutor& exec, const RunConfig& cfg, const GmmTask& task,
        GmmDoneRecord& rec, AbortFn&& should_abort, PrefetchFn&& /*prefetch_next*/
    ) {
        exec.execute(cfg, task, rec, should_abort);
    }
    template <typename AbortFn, typename WantNextFn, typename PrefetchFn>
    __aicore__ static inline void execute_jit(
        TileExecutor& exec, const RunConfig& cfg, const GmmTask& task,
        GmmDoneRecord& rec, AbortFn&& should_abort, WantNextFn&& on_want_next, PrefetchFn&& prefetch_next
    ) {
        exec.execute(cfg, task, rec, should_abort);
        on_want_next();
        prefetch_next();
    }
};

// -----------------------------------------------------------------------------
// Generic decentralized G-pool worker loop (shared by Ascend A5 AIC & Host CPU)
// -----------------------------------------------------------------------------

// Dedicated external (AIV) GMM dispatcher loop: frees all N_G AIC cores for 100% Cube compute
// while preserving dev's Shared-First fast-start, frontier PlanReady probe, unclaimed admission,
// tail<=8 drain, and Routed-first SharedGMM2 fill-in.
// -----------------------------------------------------------------------------
// Bit 27 (134217728): Dedicated All-Local 1-Word 64-bit Lock-Free SPSC Dispatcher
// Keeps all job/block/expert/AIC state on the single AIV (zero GM job_shadow/blocks/experts
// round-trips). Default push uses one store64 per tile. The mirror batches all pushes via MTE3.
// -----------------------------------------------------------------------------
struct Spsc1WActiveJob {
    uint32_t slot;
    uint32_t gen;
    uint32_t b;
    uint32_t expert;
    uint32_t first;
    uint32_t valid;
    uint32_t layer;
    uint32_t kind;
    uint32_t flags;
    uint16_t num_tiles;
    uint16_t split_n;
    uint16_t next_d0;
    uint16_t next_d1;
    uint16_t done_tiles;
    uint8_t active;
    uint8_t pad;
};

// Compact 128 B-isolated per-AIC 1-word SPSC ring view over hdr->spsc_slots (4 KiB total vs 16 KiB sparse).
__aicore__ inline __gm__ uint64_t* spsc_1w_ring_ptr(__gm__ GmmPoolHeader* hdr, uint32_t w) {
    return &reinterpret_cast<__gm__ GmmSpscSlot*>(&hdr->spsc_slots[0][0])[w].words[0];
}

// Scheme B (Zero-Delay SharedGMM1 Cold-Start):
// Under kFlagSwigluEmitEarlyShared, blocks b = 0..early_sh-1 (slot = b, gen = 1) are
// statically determined from RunConfig alone and read zero-copy input_x x pre-expanded shared_w1.
// Both AICs and the SPSC-1W Dispatcher run this exact pure-register mapping so:
//   - Scheme B (default under bit 27): each covered AIC immediately launches Wave-0 (seq = 1)
//     at t ~ 0.3-0.5 us without waiting for AIV startup, SwiGLU SharedBlockEmit, or 32-core push;
//     Dispatcher records aic_tail[w] = 1 and immediately pre-pushes seq = 2..3 into my_ring[1..2].
//   - Scheme A (bit 9 = 512): Dispatcher synthesizes early_sh without polling PlanReady/BlockDesc
//     and pushes seq = 1..3 via SPSC (isolates AIV startup + serial push vs SwiGLU emit).
//   - Baseline (bit 10 = 1024): reverts to polling PlanReady/XReady & reading BlockDesc.
__aicore__ inline uint32_t spsc_1w_zero_delay_shared_blocks(const RunConfig& cfg) {
    if (!spsc_1w_eligible(cfg)) return 0u;
    if ((cfg.flags & kFlagSwigluEmitEarlyShared) == 0u) return 0u;
    if ((cfg.reserved & kGmmOptSpsc1WNoZeroDelayShared) != 0u) return 0u;
    if (cfg.pool_map.pool_size[static_cast<uint32_t>(PoolId::kS)] == 0u) return 0u;
    if (cfg.shape.a_shared() == 0u) return 0u;
    const uint32_t ng = cfg.pool_map.pool_size[static_cast<uint32_t>(PoolId::kG)];
    if (ng == 0u || ng > kMaxAICores) return 0u;
    return compute_early_shared_blocks(
        cfg.shape.num_shared_experts, cfg.shape.num_tokens, cfg.shape.num_block_slots);
}

struct Spsc1WWave0Plan {
    uint32_t used_blocks;
    uint8_t w_dom[kMaxAICores];
    uint8_t has_task[kMaxAICores];
    uint8_t slot[kMaxAICores];
    uint8_t dom[kMaxAICores];
    uint16_t n_tile[kMaxAICores];
};

__aicore__ inline void spsc_1w_build_wave0_plan(
    const RunConfig& cfg, uint32_t early_sh, Spsc1WWave0Plan& plan
) {
    const uint32_t ng = cfg.pool_map.pool_size[static_cast<uint32_t>(PoolId::kG)];
    const uint32_t A_shared = cfg.shape.a_shared();
    plan.used_blocks = 0u;
    for (uint32_t w = 0u; w < kMaxAICores; ++w) {
        plan.w_dom[w] = 0u;
        plan.has_task[w] = 0u;
        plan.slot[w] = 0u;
        plan.dom[w] = 0u;
        plan.n_tile[w] = 0u;
    }
    uint32_t dom_cnt[2] = {0u, 0u};
    for (uint32_t phys = 0u; phys < kMaxAICores; ++phys) {
        if (cfg.pool_map.aic_pool[phys] != static_cast<uint32_t>(PoolId::kG)) continue;
        const uint32_t lid = cfg.pool_map.aic_local_id[phys];
        if (lid >= ng || lid >= kMaxAICores) continue;
        const uint32_t d = phys / kNumAICoresPerDomain;
        plan.w_dom[lid] = static_cast<uint8_t>(d < 2u ? d : 0u);
        ++dom_cnt[plan.w_dom[lid]];
    }
    const bool dual_half = (dom_cnt[0] > 0u && dom_cnt[1] > 0u);
    const bool parity_alt = (cfg.reserved & 524288u) != 0u;
    const bool strict_all = dual_half && ((cfg.reserved & 262144u) != 0u);

    static constexpr uint32_t kMaxWave0Blocks = 8u;
    const uint32_t w0_cap = (early_sh < kMaxWave0Blocks) ? early_sh : kMaxWave0Blocks;
    uint32_t split_n[kMaxWave0Blocks];
    uint32_t next_d0[kMaxWave0Blocks];
    uint32_t next_d1[kMaxWave0Blocks];
    for (uint32_t s = 0u; s < w0_cap; ++s) {
        const uint32_t sp = dual_half ? half_domain_split_n(A_shared, s, parity_alt)
                                      : (dom_cnt[0] > 0u ? A_shared : 0u);
        split_n[s] = sp;
        next_d0[s] = 0u;
        next_d1[s] = sp;
    }
    uint32_t cur_d0 = 0u;
    uint32_t cur_d1 = 0u;
    for (uint32_t w = 0u; w < ng; ++w) {
        uint32_t pick_dom = plan.w_dom[w];
        auto find_slot = [&](uint32_t d) __aicore__ -> uint32_t {
            uint32_t& cq = (d == 0u) ? cur_d0 : cur_d1;
            while (cq < w0_cap) {
                if ((d == 0u) ? (next_d0[cq] < split_n[cq]) : (next_d1[cq] < A_shared)) break;
                ++cq;
            }
            return cq;
        };
        uint32_t pick_s = find_slot(pick_dom);
        if (pick_s >= w0_cap && !strict_all) {
            pick_dom ^= 1u;
            pick_s = find_slot(pick_dom);
        }
        if (pick_s >= w0_cap) continue;
        const uint32_t nt = (pick_dom == 0u) ? next_d0[pick_s]++ : next_d1[pick_s]++;
        plan.has_task[w] = 1u;
        plan.slot[w] = static_cast<uint8_t>(pick_s);
        plan.dom[w] = static_cast<uint8_t>(pick_dom);
        plan.n_tile[w] = static_cast<uint16_t>(nt);
        if (pick_s + 1u > plan.used_blocks) plan.used_blocks = pick_s + 1u;
    }
}

// Match distribute<..., false>'s first depth level, ordered by logical
// worker ID within each physical domain (including permuted pool maps).
__aicore__ inline bool unified_wave0_task_for_worker(
    const RunConfig& cfg, uint32_t worker_id, GmmTask& task
) {
    if (!wsg::wave0_enabled(cfg) || worker_id >= kMaxAICores) return false;
    uint32_t left = 0u;
    for (uint32_t i = 0; i < kNumAICoresPerDomain; ++i)
        left |= 1u << cfg.pool_map.aic_local_id[i];
    const uint32_t bit = 1u << worker_id;
    const bool right = !(left & bit);
    uint32_t rank = __builtin_popcount((right ? ~left : left) & (bit - 1u));
    const uint32_t n = cfg.shape.a_shared();
    for (uint32_t s = 0; s < wsg::kFirstWindow; ++s) {
        const uint32_t split = half_domain_split_n(n, s, (cfg.reserved & 524288u) != 0u);
        const uint32_t count = right ? n - split : split;
        if (rank < count) {
            task = GmmTask{};
            task.slot = task.b = s;
            task.gen = task.layer = 1u;
            task.kind = static_cast<uint32_t>(BlockKind::kShared);
            task.expert = kNone;
            task.first = s * kBlockM;
            const uint32_t rem = cfg.shape.num_tokens - task.first;
            task.valid = rem < kBlockM ? rem : kBlockM;
            task.n_tile = (right ? split : 0u) + rank;
            return true;
        }
        rank -= count;
    }
    return false;
}

__aicore__ inline bool spsc_1w_wave0_task_for_worker(
    const RunConfig& cfg, uint32_t worker_id, GmmTask& out_task
) {
    if ((cfg.reserved & kGmmOptSpsc1WNoAicSelfStart) != 0u) return false;
    const uint32_t early_sh = spsc_1w_zero_delay_shared_blocks(cfg);
    if (early_sh == 0u) return false;
    const uint32_t ng = cfg.pool_map.pool_size[static_cast<uint32_t>(PoolId::kG)];
    if (worker_id >= ng || worker_id >= kMaxAICores) return false;

    Spsc1WWave0Plan plan{};
    spsc_1w_build_wave0_plan(cfg, early_sh, plan);
    if (plan.has_task[worker_id] == 0u) return false;

    const uint32_t s = plan.slot[worker_id];
    const uint32_t first = s * kBlockM;
    const uint32_t rem = cfg.shape.num_tokens - first;
    out_task = GmmTask{};
    out_task.slot = s;
    out_task.gen = 1u;
    out_task.b = s;
    out_task.layer = 1u;
    out_task.kind = static_cast<uint32_t>(BlockKind::kShared);
    out_task.expert = kNone;
    out_task.first = first;
    out_task.valid = rem < kBlockM ? rem : kBlockM;
    out_task.n_tile = plan.n_tile[worker_id];
    out_task.flags = (plan.dom[worker_id] != plan.w_dom[worker_id])
                         ? static_cast<uint32_t>(GmmTaskFlags::kIsCrossDomainSteal)
                         : 0u;
    return true;
}

template <typename MemOps>
__aicore__ inline void publish_gmm_worker_fault(const RunConfig& cfg) {
    auto* hdr = gmm_header_ptr(cfg);
    const uint32_t ng = cfg.pool_map.pool_size[static_cast<uint32_t>(PoolId::kG)];
    MemOps::barrier_ddr();
    for (uint32_t w = 0u; w < ng; ++w) {
        if (MemOps::load32(&hdr->worker_err[w].has_err) != 0u) {
            publish_pool_error_and_abort<MemOps>(
                cfg, PoolId::kG,
                static_cast<ErrorCode>(MemOps::load32(&hdr->worker_err[w].err_code)),
                static_cast<ObjectKind>(MemOps::load32(&hdr->worker_err[w].err_obj_kind)),
                MemOps::load32(&hdr->worker_err[w].err_obj_id),
                MemOps::load32(&hdr->worker_err[w].err_expected),
                MemOps::load32(&hdr->worker_err[w].err_observed));
            break;
        }
    }
}

struct Spsc1WPacedLocalState {
    static constexpr uint32_t kMaxBlk = 128u;
    static constexpr uint32_t kNtExpCap = 8u;
    static constexpr uint32_t kMaxNTile = 16u;
    uint16_t slot_act_target[kMaxBlk];
    ActivationCredits credits;
    uint8_t exp_nt_iss[2][kNtExpCap][kMaxNTile];
    uint8_t exp_nt_ret[2][kNtExpCap][kMaxNTile];
    uint8_t sh_nt_iss[2][kMaxNTile];
    uint8_t aic_slot_ntile[kMaxAICores][kSpsc1WQueueDepth];
    uint32_t rr_rot;
    uint32_t aic_shutdown_sent_mask;
};

template <bool kEnabled>
struct Spsc1WPacedStorage {
    Spsc1WPacedLocalState s;
};
template <>
struct Spsc1WPacedStorage<false> {};

template <typename MemOps, bool kEnablePacedExt, bool Mirror>
__attribute__((noinline)) __aicore__ void run_gmm_spsc_1w_dispatcher_worker_impl(
    const RunConfig& cfg, TaskScratchPtr scratch
) {
    auto* const hdr = gmm_header_ptr(cfg);
    const uint64_t ws_base = cfg.workspace_base;
    TaskRingPublisher<MemOps, Mirror> tasks{
        task_ring_ptr(ws_base, cfg.regions.g_private, kUnifiedGRingLine, Mirror ? kWsgPaceFlagTaskMirror : 0u),
        reinterpret_cast<decltype(TaskRingPublisher<MemOps, Mirror>::image)>(scratch)};
    tasks.init();
    const uint32_t ep = cfg.epoch;
    const uint32_t B = cfg.shape.num_block_slots;
    const uint32_t L = cfg.shape.local_experts();
    const uint32_t A_routed = cfg.shape.a_routed();
    const uint32_t A_shared = cfg.shape.a_shared();
    const uint32_t O = cfg.shape.num_z_slices();
    const uint32_t Amax = cfg.shape.a_max();
    const uint32_t ng = cfg.pool_map.pool_size[static_cast<uint32_t>(PoolId::kG)];
    const bool fast_act_done = kEnablePacedExt && ((cfg.w_pace_flags & 32u) != 0u);
    const bool fixed_fifo = (cfg.w_pace_flags & kWsgPaceFlagGmm2Fifo) != 0u;
    const bool fast_sched = kEnablePacedExt && ((cfg.w_pace_flags & 64u) != 0u);
    [[maybe_unused]] const bool use_simt_poll = !kEnablePacedExt || ((cfg.w_pace_flags & 256u) != 0u);
    const bool tail_shared_g2 = kEnablePacedExt && ((cfg.w_pace_flags & 1024u) != 0u);
    const bool shared_steal = kEnablePacedExt && ((cfg.w_pace_flags & 2048u) != 0u);
    [[maybe_unused]] const bool use_simt_push = !Mirror && kEnablePacedExt && ((cfg.w_pace_flags & 4096u) != 0u);
    const uint32_t act_ring_slots = kEnablePacedExt ? cfg.act_ring_slots : 0u;
    const uint32_t early_sh_cnt = kEnablePacedExt
        ? compute_early_shared_blocks(
              cfg.shape.num_shared_experts, cfg.shape.num_tokens, cfg.shape.num_block_slots)
        : 0u;
    const uint32_t depth = fast_sched ? 4u : kSpsc1WMaxInflight;

    // Cache region base pointers in local scalar registers so MemOps::load32/store64 memory
    // clobbers never reload cfg.regions.*.offset from private DDR stack across polls.
    const uint64_t base_plan_ready = ws_base + cfg.regions.plan_ready.offset;
    const uint64_t base_x_ready = ws_base + cfg.regions.x_ready.offset;
    const uint64_t base_block_desc = ws_base + cfg.regions.block_desc.offset;
    const uint64_t base_act_ready = ws_base + cfg.regions.act_ready.offset;
    const uint64_t base_w1_ready = ws_base + cfg.regions.w1_ready.offset;
    const uint64_t base_w2_ready = ws_base + cfg.regions.w2_ready.offset;
    const uint64_t base_w1_free = ws_base + cfg.regions.w1_free.offset;
    const uint64_t base_w2_free = ws_base + cfg.regions.w2_free.offset;
    GmmCompletionPublisher<MemOps> completion(cfg);
    const uint64_t base_g_end = ws_base + cfg.regions.g_end.offset;
    const uint64_t base_ec = ws_base + cfg.regions.expert_block_count.offset;
    const uint64_t base_d_end = ws_base + cfg.regions.d_end.offset;
    const uint64_t base_nblocks = ws_base + cfg.regions.nblocks.offset;
    const uint64_t base_local_stop = ws_base + cfg.regions.local_stop.offset;

    auto sig_ptr = [](uint64_t base, uint32_t idx) __aicore__ -> __gm__ uint32_t* {
        return reinterpret_cast<__gm__ uint32_t*>(
            static_cast<uintptr_t>(base + static_cast<uint64_t>(idx) * kSignalStrideBytes));
    };
    auto bdesc_u64 = [base_block_desc](uint32_t s) __aicore__ -> const __gm__ uint64_t* {
        return reinterpret_cast<const __gm__ uint64_t*>(
            static_cast<uintptr_t>(base_block_desc + static_cast<uint64_t>(s) * kBlockDescStrideBytes));
    };
    auto ec_ptr = [base_ec](uint32_t e) __aicore__ -> __gm__ ExpertBlockCountSlot* {
        return reinterpret_cast<__gm__ ExpertBlockCountSlot*>(
            static_cast<uintptr_t>(base_ec + static_cast<uint64_t>(e) * kExpertCountStrideBytes));
    };

    uint8_t w_dom[kMaxAICores] = {};
    uint32_t dom_cnt[2] = {0u, 0u};
    for (uint32_t phys = 0u; phys < kMaxAICores; ++phys) {
        if (cfg.pool_map.aic_pool[phys] != static_cast<uint32_t>(PoolId::kG)) continue;
        const uint32_t lid = cfg.pool_map.aic_local_id[phys];
        if (lid >= ng || lid >= kMaxAICores) continue;
        const uint32_t d = phys / kNumAICoresPerDomain;
        w_dom[lid] = static_cast<uint8_t>(d < 2u ? d : 0u);
        ++dom_cnt[w_dom[lid]];
    }
    const bool dual_half = (dom_cnt[0] > 0u && dom_cnt[1] > 0u);
    const bool parity_alt = (cfg.reserved & 524288u) != 0u;
    const bool strict_all = dual_half && ((cfg.reserved & 262144u) != 0u);
    const bool strict_routed = dual_half && !strict_all && ((cfg.reserved & 1048576u) != 0u);
    const bool soft_tail = (strict_all || strict_routed) && ((cfg.reserved & 2097152u) != 0u);
    const bool enable_safe_w_drop = (cfg.reserved & 67108864u) != 0u;
    const bool defer_shared_gmm2_tail =
        ((cfg.flags & kFlagGmmDirectSharedAtomicY) != 0u) &&
        cfg.shape.num_shared_experts == 1u &&
        !cfg.output_is_fp32 && !cfg.enable_rms_norm && cfg.output_y != 0u;
    const bool early_pool_w_reduce =
        defer_shared_gmm2_tail && ((cfg.flags & kFlagEarlyPoolWReduce) != 0u);
    const uint32_t w_ring = wpool_ring_slots(cfg.reserved);

    auto mset128 = [](uint64_t m[2], uint32_t s) __aicore__ { m[s >> 6u] |= (1ull << (s & 63u)); };
    auto mclr128 = [](uint64_t m[2], uint32_t s) __aicore__ { m[s >> 6u] &= ~(1ull << (s & 63u)); };
    auto mpop128 = [](const uint64_t m[2]) __aicore__ -> uint32_t {
        return static_cast<uint32_t>(__builtin_popcountll(m[0]) + __builtin_popcountll(m[1]));
    };

    static constexpr uint32_t kMaxBlk = 128u;
    static constexpr uint32_t kMaxExp = 16u;
    static constexpr uint32_t kNtExpCap = Spsc1WPacedLocalState::kNtExpCap;
    static constexpr uint32_t kMaxNTile = Spsc1WPacedLocalState::kMaxNTile;
    uint32_t blk_gen[kMaxBlk];
    uint32_t blk_b[kMaxBlk];
    uint32_t blk_first[kMaxBlk];
    uint16_t blk_valid[kMaxBlk];
    uint16_t blk_expert[kMaxBlk];
    uint8_t blk_kind[kMaxBlk];
    uint8_t blk_phase[kMaxBlk];
    Spsc1WPacedStorage<kEnablePacedExt> pst{};
    if constexpr (kEnablePacedExt) {
        pst.s.credits.init(act_ring_slots);
        pst.s.rr_rot = 0u;
        pst.s.aic_shutdown_sent_mask = 0u;
    }

    uint64_t wait_x_mask[2] = {0ull, 0ull};
    uint64_t sh_g1_mask[2] = {0ull, 0ull};
    uint64_t sh_g2_mask[2] = {0ull, 0ull};
    uint64_t rt_g1_exp[kMaxExp][2];
    uint64_t rt_g2_exp[kMaxExp][2];
    uint32_t rt_g1_exp_mask = 0u;
    uint32_t rt_g2_exp_mask = 0u;

    uint32_t exp_count_known[kMaxExp];
    uint32_t exp_total_blks[kMaxExp];
    uint32_t exp_w1_disp[kMaxExp];
    uint32_t exp_w2_disp[kMaxExp];
    uint32_t exp_w1_ret[kMaxExp];
    uint32_t exp_w2_ret[kMaxExp];
    uint32_t w1_ready_mask = 0u;
    uint32_t w2_ready_mask = 0u;

    static constexpr uint32_t kJobPoolCap = 64u;
    static constexpr uint32_t kJobPoolMask = kJobPoolCap - 1u;
    Spsc1WActiveJob jobs[kJobPoolCap];
    uint32_t job_tail = 0u;
    uint32_t cur_d0_q = 0u;
    uint32_t cur_d1_q = 0u;

    uint32_t aic_tail[kMaxAICores];
    uint32_t aic_done[kMaxAICores];
    uint16_t aic_slot_job[kMaxAICores][kSpsc1WQueueDepth];
    uint8_t aic_last_layer[kMaxAICores];
    uint16_t aic_last_slot[kMaxAICores];
    uint32_t aic_active_mask = 0u;
    uint32_t aic_need_mask = (ng >= 32u) ? 0xffffffffu : ((1u << ng) - 1u);
    for (uint32_t w = 0u; w < ng; ++w) {
        aic_tail[w] = 0u;
        aic_done[w] = 0u;
        aic_last_layer[w] = 0u;
        aic_last_slot[w] = 0xffffu;
    }

    uint32_t d_end_seen = 0u;
    uint32_t nblocks = 0u;
    uint32_t discovered = 0u;
    uint32_t completed_blocks = 0u;
    uint32_t gmm1_staged_blocks = 0u;
    Gmm2ReadyFifo fifo;
    bool sh_pre_pushed_done = false;
    uint32_t unknown_experts = L;
    uint32_t w1_unknown = L;
    uint32_t w2_unknown = L;
    uint32_t inflight_jobs = 0u;
    uint32_t unissued_d0 = 0u;
    uint32_t unissued_d1 = 0u;
    uint32_t next_b_slot = 0u;
    uint32_t next_b_gen = 1u;
    bool gmm2_burst = false;
    bool tail_drain_published = false;
    bool sh_tail_open = false;
    bool aborted = false;
    // --- Fast Wave-0 Cold-Start FIRST (before bulk state zeroing!) ---
    // Only compiled in kEnablePacedExt mode so default path stays lean with zero code bloat.
    uint32_t w0_init_end = 0u;
    const uint32_t early_sh = spsc_1w_zero_delay_shared_blocks(cfg);
    if constexpr (kEnablePacedExt) {
        if (early_sh == 0u) {
            uint32_t w0_n = 0u;
            const uint32_t max_w0 = (B < 4u) ? B : 4u;
            for (uint32_t s = 0u; s < max_w0; ++s) {
                if (MemOps::load32(sig_ptr(base_plan_ready, s)) == 1u &&
                    MemOps::load32(sig_ptr(base_x_ready, s)) == 1u) {
                    ++w0_n;
                } else {
                    break;
                }
            }
            if (w0_n > 0u && MemOps::load32(sig_ptr(base_local_stop, 0u)) != ep) {
                MemOps::barrier_ddr();
                w0_init_end = w0_n;
                for (uint32_t s = 0u; s < w0_n; ++s) {
                    const __gm__ uint64_t* bd = bdesc_u64(s);
                    const uint64_t w0 = MemOps::load64(bd + 0u);
                    const uint64_t w1 = MemOps::load64(bd + 1u);
                    const uint64_t w2 = MemOps::load64(bd + 2u);
                    blk_gen[s] = 1u;
                    pst.s.slot_act_target[s] = 0u;
                    blk_b[s] = static_cast<uint32_t>(w0 >> 32u);
                    blk_kind[s] = static_cast<uint8_t>(static_cast<uint32_t>(w1));
                    blk_expert[s] = static_cast<uint16_t>(static_cast<uint32_t>(w1 >> 32u));
                    blk_first[s] = static_cast<uint32_t>(w2);
                    blk_valid[s] = static_cast<uint16_t>(static_cast<uint32_t>(w2 >> 32u));
                    if (blk_kind[s] == static_cast<uint8_t>(BlockKind::kShared)) {
                        const uint32_t num_tiles = A_shared;
                        const uint32_t split_n = dual_half ? half_domain_split_n(num_tiles, blk_b[s], parity_alt)
                                                           : (dom_cnt[0] > 0u ? num_tiles : 0u);
                        auto& jb = jobs[job_tail];
                        jb.slot = s; jb.gen = 1u; jb.b = blk_b[s]; jb.expert = kNone;
                        jb.first = blk_first[s]; jb.valid = blk_valid[s];
                        jb.layer = 1u; jb.kind = static_cast<uint8_t>(BlockKind::kShared);
                        jb.flags = 0u; jb.num_tiles = static_cast<uint16_t>(num_tiles);
                        jb.split_n = static_cast<uint16_t>(split_n);
                        jb.next_d0 = 0u; jb.next_d1 = static_cast<uint16_t>(split_n);
                        jb.done_tiles = 0u; jb.active = 1u;
                        ++job_tail;
                        ++inflight_jobs;
                        unissued_d0 += split_n;
                        unissued_d1 += (num_tiles - split_n);
                        blk_phase[s] = 3u;
                        ++gmm1_staged_blocks;
                        if (fast_act_done) pst.s.slot_act_target[s] = static_cast<uint16_t>(num_tiles);
                    } else {
                        blk_phase[s] = 2u;
                    }
                }
                discovered = w0_n;
                next_b_slot = w0_n % B;
                next_b_gen = 1u + (w0_n / B);

                if (job_tail > 0u) {
                    const bool w0_can_steal_sh = !strict_all;
                    for (uint32_t w = 0u; w < ng; ++w) {
                        uint32_t pick_dom = w_dom[w];
                        uint32_t& cq = (pick_dom == 0u) ? cur_d0_q : cur_d1_q;
                        while (cq < job_tail) {
                            const auto& jb = jobs[cq];
                            if ((pick_dom == 0u) ? (jb.next_d0 < jb.split_n) : (jb.next_d1 < jb.num_tiles)) break;
                            ++cq;
                        }
                        uint32_t pick_q = cq;
                        if (pick_q >= job_tail && w0_can_steal_sh) {
                            pick_dom ^= 1u;
                            uint32_t& oq = (pick_dom == 0u) ? cur_d0_q : cur_d1_q;
                            while (oq < job_tail) {
                                const auto& jb = jobs[oq];
                                if ((pick_dom == 0u) ? (jb.next_d0 < jb.split_n) : (jb.next_d1 < jb.num_tiles)) break;
                                ++oq;
                            }
                            pick_q = oq;
                        }
                        if (pick_q < job_tail) {
                            auto& jb = jobs[pick_q];
                            const uint32_t n_tile = (pick_dom == 0u) ? jb.next_d0++ : jb.next_d1++;
                            if (fixed_fifo) fifo.on_push(jb);
                            if (pick_dom == 0u && unissued_d0 > 0u) --unissued_d0;
                            if (pick_dom == 1u && unissued_d1 > 0u) --unissued_d1;
                            GmmTask t{};
                            t.slot = jb.slot; t.gen = 1u; t.b = jb.b; t.layer = 1u;
                            t.kind = static_cast<uint32_t>(BlockKind::kShared);
                            t.expert = kNone; t.first = jb.first; t.valid = jb.valid;
                            t.n_tile = n_tile;
                            t.flags = (pick_dom != w_dom[w])
                                ? static_cast<uint32_t>(GmmTaskFlags::kIsCrossDomainSteal) : 0u;
                            tasks.store(kUnifiedGRingLine + w, 0, pack_spsc_1w_u64(t, 1u));
                            aic_slot_job[w][0] = static_cast<uint16_t>(pick_q);
                            pst.s.aic_slot_ntile[w][0] = static_cast<uint8_t>(n_tile);
                            aic_last_layer[w] = 1u;
                            aic_last_slot[w] = static_cast<uint16_t>(jb.slot);
                            aic_tail[w] = 1u;
                            aic_active_mask |= (1u << w);
                            if (1u >= depth) aic_need_mask &= ~(1u << w);
                        }
                    }
                }
            }
        }
    }

    tasks.flush();  // Wave-0
#ifdef __CCE__
    static_assert(sizeof(Spsc1WSimtPollUb) <= kTaskPollBytes);
    auto* const spsc_ub = reinterpret_cast<__ubuf__ Spsc1WSimtPollUb*>(scratch + kTaskMirrorBytes);
    {
        if (use_simt_poll) {
            asc_vf_call<vf_spsc1w_simt_poll_init>(cce::dim3(32u), spsc_ub);
        }
    }
#endif

    // Now initialize remaining arrays while all 32 AICs are already running Wave-0!
    for (uint32_t s = w0_init_end; s < B; ++s) {
        blk_gen[s] = 1u;
        blk_phase[s] = 0u;
        if constexpr (kEnablePacedExt) {
            pst.s.slot_act_target[s] = 0u;
        }
    }
    if constexpr (kEnablePacedExt) {
        if (tail_shared_g2) {
            for (uint32_t nt = 0u; nt < kMaxNTile; ++nt) {
                pst.s.sh_nt_iss[0][nt] = 0u;
                pst.s.sh_nt_iss[1][nt] = 0u;
            }
            // Account for Wave-0 shared tiles already issued before bulk init.
            for (uint32_t w = 0u; w < ng; ++w) {
                if (aic_tail[w] > 0u) {
                    const uint32_t nt = pst.s.aic_slot_ntile[w][0];
                    if (nt < kMaxNTile) ++pst.s.sh_nt_iss[0][nt];
                }
            }
        }
    }
    const uint32_t max_nt = (A_routed > O ? A_routed : O);
    const uint32_t nt_lim = (max_nt < kMaxNTile) ? max_nt : kMaxNTile;
    for (uint32_t e = 0u; e < L; ++e) {
        rt_g1_exp[e][0] = 0ull; rt_g1_exp[e][1] = 0ull;
        rt_g2_exp[e][0] = 0ull; rt_g2_exp[e][1] = 0ull;
        exp_count_known[e] = 0u;
        exp_total_blks[e] = 0u;
        exp_w1_disp[e] = 0u;
        exp_w2_disp[e] = 0u;
        exp_w1_ret[e] = 0u;
        exp_w2_ret[e] = 0u;
        if constexpr (kEnablePacedExt) {
            if (fast_sched && e < kNtExpCap) {
                for (uint32_t nt = 0u; nt < nt_lim; ++nt) {
                    pst.s.exp_nt_iss[0][e][nt] = 0u;
                    pst.s.exp_nt_iss[1][e][nt] = 0u;
                    pst.s.exp_nt_ret[0][e][nt] = 0u;
                    pst.s.exp_nt_ret[1][e][nt] = 0u;
                }
            }
        }
    }
    if constexpr (kEnablePacedExt) {
        // Register any routed blocks discovered in w0_init_end (when Block 0..3 were not shared).
        for (uint32_t s = 0u; s < w0_init_end; ++s) {
            if (blk_phase[s] == 2u && blk_kind[s] == static_cast<uint8_t>(BlockKind::kRouted)) {
                const uint32_t e = blk_expert[s];
                mset128(rt_g1_exp[e], s);
                rt_g1_exp_mask |= (1u << e);
            }
        }
    }

    auto stage_job = [&](uint32_t s, uint32_t layer) __aicore__ -> bool {
        const uint32_t q = job_tail;
        const uint32_t jidx = q & kJobPoolMask;
        if (q >= kJobPoolCap && jobs[jidx].active != 0u) return false;
        const bool is_routed = (blk_kind[s] == static_cast<uint8_t>(BlockKind::kRouted));
        const uint32_t num_tiles = (layer == 1u) ? (is_routed ? A_routed : A_shared) : O;
        const uint32_t parity_key = blk_b[s];
        const uint32_t split_n = dual_half ? half_domain_split_n(num_tiles, parity_key, parity_alt)
                                           : (dom_cnt[0] > 0u ? num_tiles : 0u);

        uint32_t flags = 0u;
        if (!fast_sched && is_routed && blk_expert[s] < kMaxExp && exp_count_known[blk_expert[s]] != 0u) {
            const uint32_t e = blk_expert[s];
            const uint32_t prev = (layer == 1u) ? exp_w1_disp[e] : exp_w2_disp[e];
            if (prev + 1u >= exp_total_blks[e]) {
                flags |= static_cast<uint32_t>(GmmTaskFlags::kIsLastWeightReader);
                if (enable_safe_w_drop) {
                    const uint32_t ret = (layer == 1u) ? exp_w1_ret[e] : exp_w2_ret[e];
                    if (ret + 1u >= exp_total_blks[e]) {
                        flags |= static_cast<uint32_t>(GmmTaskFlags::kSafeWeightDrop);
                    }
                }
            }
        }

        auto& jb = jobs[jidx];
        jb.slot = s;
        jb.gen = blk_gen[s];
        jb.b = blk_b[s];
        jb.expert = blk_expert[s];
        jb.first = blk_first[s];
        jb.valid = blk_valid[s];
        jb.layer = layer;
        jb.kind = blk_kind[s];
        jb.flags = flags;
        jb.num_tiles = static_cast<uint16_t>(num_tiles);
        jb.split_n = static_cast<uint16_t>(split_n);
        jb.next_d0 = 0u;
        jb.next_d1 = static_cast<uint16_t>(split_n);
        jb.done_tiles = 0u;
        jb.active = 1u;

        job_tail = q + 1u;
        ++inflight_jobs;
        unissued_d0 += split_n;
        unissued_d1 += (num_tiles - split_n);

        if (layer == 1u) {
            blk_phase[s] = 3u;
            ++gmm1_staged_blocks;
            if constexpr (kEnablePacedExt) {
                if (fast_act_done) {
                    pst.s.slot_act_target[s] = static_cast<uint16_t>(pst.s.slot_act_target[s] + num_tiles);
                }
            }
            if (is_routed) {
                const uint32_t e = blk_expert[s];
                mclr128(rt_g1_exp[e], s);
                if ((rt_g1_exp[e][0] | rt_g1_exp[e][1]) == 0ull) rt_g1_exp_mask &= ~(1u << e);
                ++exp_w1_disp[e];
            } else {
                mclr128(sh_g1_mask, s);
            }
        } else {
            blk_phase[s] = 5u;
            if (is_routed) {
                const uint32_t e = blk_expert[s];
                mclr128(rt_g2_exp[e], s);
                if ((rt_g2_exp[e][0] | rt_g2_exp[e][1]) == 0ull) rt_g2_exp_mask &= ~(1u << e);
                ++exp_w2_disp[e];
            } else {
                mclr128(sh_g2_mask, s);
            }
        }
        return true;
    };

    auto prepare_push_word = [&](uint32_t w, uint32_t chosen_q, uint32_t chosen_dom,
                                 uint32_t& out_ridx) __aicore__ -> uint64_t {
        const uint32_t jidx = chosen_q & kJobPoolMask;
        auto& jb = jobs[jidx];
        uint32_t n_tile = 0u;
        if (chosen_dom == 0u) {
            n_tile = jb.next_d0++;
            if (unissued_d0 > 0u) --unissued_d0;
        } else {
            n_tile = jb.next_d1++;
            if (unissued_d1 > 0u) --unissued_d1;
        }
        if (fixed_fifo) fifo.on_push(jb);
        GmmTask t{};
        t.slot = jb.slot; t.gen = jb.gen; t.b = jb.b; t.layer = jb.layer;
        t.kind = jb.kind; t.expert = jb.expert; t.first = jb.first;
        t.valid = jb.valid; t.n_tile = n_tile;
        uint32_t push_flags = jb.flags |
            ((chosen_dom != w_dom[w]) ? static_cast<uint32_t>(GmmTaskFlags::kIsCrossDomainSteal) : 0u);
        if constexpr (kEnablePacedExt) {
            if (tail_shared_g2 && jb.kind == static_cast<uint8_t>(BlockKind::kShared) &&
                early_sh_cnt > 0u && n_tile < kMaxNTile) {
                if (++pst.s.sh_nt_iss[jb.layer - 1u][n_tile] >= early_sh_cnt) {
                    push_flags |= static_cast<uint32_t>(GmmTaskFlags::kIsLastWeightReader);
                }
            } else if (fast_sched && jb.kind == static_cast<uint8_t>(BlockKind::kRouted) &&
                jb.expert < kNtExpCap && n_tile < kMaxNTile && exp_count_known[jb.expert] != 0u) {
                const uint32_t ly = jb.layer - 1u;
                const uint32_t e = jb.expert;
                if (++pst.s.exp_nt_iss[ly][e][n_tile] >= exp_total_blks[e]) {
                    push_flags |= static_cast<uint32_t>(GmmTaskFlags::kIsLastWeightReader);
                    if (enable_safe_w_drop && pst.s.exp_nt_ret[ly][e][n_tile] + 1u >= exp_total_blks[e]) {
                        push_flags |= static_cast<uint32_t>(GmmTaskFlags::kSafeWeightDrop);
                    }
                }
            }
        }
        t.flags = push_flags;

        const uint32_t seq = aic_tail[w] + 1u;  // 1-based monotonic seq matching done_seq
        const uint32_t ring_idx = (seq - 1u) & kSpsc1WQueueMask;
        out_ridx = ring_idx;
        aic_slot_job[w][ring_idx] = static_cast<uint16_t>(jidx);
        if constexpr (kEnablePacedExt) {
            pst.s.aic_slot_ntile[w][ring_idx] = static_cast<uint8_t>(n_tile);
        }
        aic_last_layer[w] = static_cast<uint8_t>(jb.layer);
        aic_last_slot[w] = static_cast<uint16_t>(jb.slot);
        aic_tail[w] = seq;
        aic_active_mask |= (1u << w);
        if (seq - aic_done[w] >= depth) aic_need_mask &= ~(1u << w);
        return pack_spsc_1w_u64(t, seq);
    };

    auto poll_upstream = [&]() __aicore__ {
        if (w1_unknown > 0u || w2_unknown > 0u) {
            bool w_newly_ready = false;
            for (uint32_t e = 0u; e < L; ++e) {
                const uint32_t bit = 1u << e;
                if ((w1_ready_mask & bit) == 0u &&
                    MemOps::load32(sig_ptr(base_w1_ready, e)) == 1u) {
                    w1_ready_mask |= bit;
                    --w1_unknown;
                    w_newly_ready = true;
                }
                if ((w2_ready_mask & bit) == 0u &&
                    MemOps::load32(sig_ptr(base_w2_ready, e)) == 1u) {
                    w2_ready_mask |= bit;
                    --w2_unknown;
                    w_newly_ready = true;
                }
            }
            if (w_newly_ready) MemOps::barrier_ddr();
        }
        if (unknown_experts > 0u) {
            uint32_t ready_em = 0u;
            for (uint32_t e = 0u; e < L; ++e) {
                if (exp_count_known[e] != 0u) continue;
                auto* ec = ec_ptr(e);
                if (MemOps::load32(&ec->ready_epoch) == ep) ready_em |= (1u << e);
            }
            if (ready_em != 0u) {
                MemOps::barrier_ddr();
                while (ready_em != 0u) {
                    const uint32_t e = static_cast<uint32_t>(__builtin_ctz(ready_em));
                    ready_em &= (ready_em - 1u);
                    auto* ec = ec_ptr(e);
                    exp_total_blks[e] = MemOps::load32(&ec->count);
                    exp_count_known[e] = 1u;
                    --unknown_experts;
                    if (exp_w1_ret[e] >= exp_total_blks[e]) {
                        MemOps::store32(sig_ptr(base_w1_free, e), ep);
                    }
                    if (exp_w2_ret[e] >= exp_total_blks[e]) {
                        MemOps::store32(sig_ptr(base_w2_free, e), ep);
                    }
                }
            }
        }
        if (d_end_seen == 0u) {
            if (MemOps::load32(sig_ptr(base_d_end, 0u)) == ep) {
                MemOps::barrier_ddr();
                nblocks = MemOps::load32(sig_ptr(base_nblocks, 0u));
                d_end_seen = 1u;
            }
        }
        if (d_end_seen == 0u || discovered < nblocks) {
            uint32_t batch_s[8];
            uint32_t batch_g[8];
            uint32_t batch_n = 0u;
            // Cap discovery batch to 4 when unissued tile backlog is low so Tile 1/2 pushes
            // reach AICs immediately after Wave-0 with zero post-Wave-0 idle bubble.
            const uint32_t batch_cap = (unissued_d0 < 16u || unissued_d1 < 16u) ? 4u : 8u;
            uint32_t scan_s = next_b_slot;
            uint32_t scan_g = next_b_gen;
            while (batch_n < batch_cap && (d_end_seen == 0u || discovered + batch_n < nblocks)) {
                if (blk_phase[scan_s] != 0u || blk_gen[scan_s] != scan_g) break;
                if (MemOps::load32(sig_ptr(base_plan_ready, scan_s)) != scan_g) break;
                batch_s[batch_n] = scan_s;
                batch_g[batch_n] = scan_g;
                ++batch_n;
                if (++scan_s == B) { scan_s = 0u; ++scan_g; }
            }
            if (batch_n > 0u) {
                MemOps::barrier_ddr();
                for (uint32_t bi = 0u; bi < batch_n; ++bi) {
                    const uint32_t s = batch_s[bi];
                    const uint32_t g = batch_g[bi];
                    const __gm__ uint64_t* bd = bdesc_u64(s);
                    const uint64_t w0 = MemOps::load64(bd + 0u);
                    const uint64_t w1 = MemOps::load64(bd + 1u);
                    const uint64_t w2 = MemOps::load64(bd + 2u);
                    blk_b[s] = static_cast<uint32_t>(w0 >> 32u);
                    blk_kind[s] = static_cast<uint8_t>(static_cast<uint32_t>(w1));
                    blk_expert[s] = static_cast<uint16_t>(static_cast<uint32_t>(w1 >> 32u));
                    blk_first[s] = static_cast<uint32_t>(w2);
                    blk_valid[s] = static_cast<uint16_t>(static_cast<uint32_t>(w2 >> 32u));
                    if (MemOps::load32(sig_ptr(base_x_ready, s)) == g) {
                        blk_phase[s] = 2u;
                        if (blk_kind[s] == static_cast<uint8_t>(BlockKind::kRouted)) {
                            const uint32_t e = blk_expert[s];
                            mset128(rt_g1_exp[e], s);
                            rt_g1_exp_mask |= (1u << e);
                        } else {
                            mset128(sh_g1_mask, s);
                        }
                    } else {
                        blk_phase[s] = 1u;
                        mset128(wait_x_mask, s);
                    }
                }
                discovered += batch_n;
                next_b_slot = scan_s;
                next_b_gen = scan_g;
            }
        }
        if ((wait_x_mask[0] | wait_x_mask[1]) != 0ull) {
            for (uint32_t w = 0u; w < 2u; ++w) {
                uint64_t m = wait_x_mask[w];
                while (m != 0ull) {
                    const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(m));
                    m &= (m - 1ull);
                    const uint32_t s = (w << 6u) + bit;
                    if (MemOps::load32(sig_ptr(base_x_ready, s)) == blk_gen[s]) {
                        mclr128(wait_x_mask, s);
                        blk_phase[s] = 2u;
                        if (blk_kind[s] == static_cast<uint8_t>(BlockKind::kRouted)) {
                            const uint32_t e = blk_expert[s];
                            mset128(rt_g1_exp[e], s);
                            rt_g1_exp_mask |= (1u << e);
                        } else {
                            mset128(sh_g1_mask, s);
                        }
                    }
                }
            }
        }
        // Batch 2/3 (O6b): When direct_shared_atomic_y defers SharedGMM2 to the tail and
        // DEnd fixes nblocks <= B (zero slot wraparound), pre-push all Shared blocks to
        // c_ready_ring once discovered so Combine Send retires them once with zero
        // duplicate submission.
        if (completion.ring && defer_shared_gmm2_tail && !sh_pre_pushed_done &&
            d_end_seen && nblocks <= B && discovered >= nblocks) {
            for (uint32_t s = 0u; s < nblocks; ++s) {
                if (blk_kind[s] == static_cast<uint8_t>(BlockKind::kShared))
                    completion.enqueue(s, blk_b[s], blk_valid[s], blk_kind[s]);
            }
            sh_pre_pushed_done = true;
        }
    };

    auto retire_aic_lane = [&](uint32_t w, uint32_t d) __aicore__ {
        while (aic_done[w] < d) {
            ++aic_done[w];
            const uint32_t rseq = aic_done[w];
            const uint32_t ridx = (rseq - 1u) & kSpsc1WQueueMask;
            auto& jb = jobs[aic_slot_job[w][ridx]];
            if constexpr (kEnablePacedExt) {
                const uint32_t nt = pst.s.aic_slot_ntile[w][ridx];
                if (fast_sched && jb.kind == static_cast<uint8_t>(BlockKind::kRouted) &&
                    jb.expert < kNtExpCap && nt < kMaxNTile) {
                    ++pst.s.exp_nt_ret[jb.layer - 1u][jb.expert][nt];
                }
            }
            ++jb.done_tiles;
            if (jb.done_tiles >= jb.num_tiles) {
                const uint32_t s = jb.slot;
                const bool is_routed = (jb.kind == static_cast<uint32_t>(BlockKind::kRouted));
                if (jb.layer == 1u) {
                    blk_phase[s] = 4u;
                    if (is_routed) {
                        const uint32_t e = jb.expert;
                        mset128(rt_g2_exp[e], s);
                        rt_g2_exp_mask |= (1u << e);
                        ++exp_w1_ret[e];
                        if (exp_count_known[e] != 0u && exp_w1_ret[e] >= exp_total_blks[e]) {
                            if (w_ring != 0u) MemOps::barrier_ddr();
                            MemOps::store32(sig_ptr(base_w1_free, e), ep);
                        }
                    } else {
                        mset128(sh_g2_mask, s);
                    }
                } else {
                    // AIC flush_pending() already executed DSB_DDR before publishing done_seq.
                    completion.complete(jb);
                    if constexpr (kEnablePacedExt) {
                        pst.s.credits.release(jb.b, act_ring_slots, early_sh_cnt, tail_shared_g2);
                    }
                    blk_phase[s] = 0u;
                    ++blk_gen[s];
                    ++completed_blocks;
                    if (is_routed) {
                        const uint32_t e = jb.expert;
                        ++exp_w2_ret[e];
                        if (exp_count_known[e] != 0u && exp_w2_ret[e] >= exp_total_blks[e]) {
                            if (w_ring != 0u) MemOps::barrier_ddr();
                            MemOps::store32(sig_ptr(base_w2_free, e), ep);
                        }
                    }
                }
                jb.active = 0u;
                --inflight_jobs;
            }
        }
        if (aic_done[w] == aic_tail[w]) {
            aic_active_mask &= ~(1u << w);
        }
    };

    auto harvest_done = [&]() __aicore__ -> bool {
        uint32_t scan = aic_active_mask;
        if (!scan) return false;
#ifdef __CCE__
        // Keep a single VF mailbox for paced and baseline dispatch. For one
        // or two active AICs, scalar loads cost less than launching a warp.
        const uint32_t rest = scan & (scan - 1u);
        const bool poll_warp = use_simt_poll && (rest & (rest - 1u)) != 0u;
        if (poll_warp) {
            asc_vf_call<vf_spsc1w_simt_poll>(cce::dim3(32u),
                reinterpret_cast<uint64_t>(&hdr->spsc_status[0].done_seq), scan, spsc_ub);
            asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID7);
            asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID7);
            asc_sync_data_barrier(DSB_UB);
            scan = spsc_ub->chg_mask;
        }
#endif
        bool any = false;
        while (scan != 0u) {
            const uint32_t w = static_cast<uint32_t>(__builtin_ctz(scan));
            scan &= scan - 1u;
            const uint32_t d =
#ifdef __CCE__
                poll_warp ? spsc_ub->prev_done[w] :
#endif
                MemOps::load32(&hdr->spsc_status[w].done_seq);
            if (d <= aic_done[w]) continue;
            retire_aic_lane(w, d);
            if (aic_tail[w] - aic_done[w] < depth) aic_need_mask |= (1u << w);
            any = true;
        }
        return any;
    };

    auto admit_jobs = [&]() __aicore__ {
        auto act_done = [&](uint32_t s) __aicore__ -> bool {
            const uint32_t base = act_ready_flat_idx(s, 0u, Amax);
            if constexpr (kEnablePacedExt) {
                if (fast_act_done) {
                    return MemOps::load32(sig_ptr(base_act_ready, base)) >= pst.s.slot_act_target[s];
                }
            }
            const uint32_t count = !fixed_fifo ? 1u :
                (blk_kind[s] == static_cast<uint8_t>(BlockKind::kRouted) ? A_routed : A_shared);
            for (uint32_t a = 0u; a < count; ++a) {
                if (MemOps::load32(sig_ptr(base_act_ready, base + a)) != blk_gen[s]) return false;
            }
            return true;
        };
        if (fixed_fifo) fifo.collect(rt_g2_exp_mask, rt_g2_exp, w2_ready_mask, act_done);

        constexpr uint32_t kMinHalfTiles = 32u;
        const bool need_d0 = (dom_cnt[0] > 0u) && (unissued_d0 < kMinHalfTiles);
        const bool need_d1 = (dom_cnt[1] > 0u) && (unissued_d1 < kMinHalfTiles);
        if (!need_d0 && !need_d1) return;

        auto can_stage_gmm1 = [&](uint32_t s) __aicore__ -> bool {
            if constexpr (!kEnablePacedExt) {
                (void)s;
                return true;
            } else {
                const uint32_t prev_b = megamoe_act_ring_prev_block(
                    blk_b[s], act_ring_slots, early_sh_cnt, tail_shared_g2);
                return pst.s.credits.available(prev_b, act_ring_slots, early_sh_cnt, tail_shared_g2);
            }
        };
        auto try_stage_from_mask_g1 = [&](uint64_t m[2]) __aicore__ -> bool {
            for (uint32_t w = 0u; w < 2u; ++w) {
                uint64_t bits = m[w];
                while (bits != 0ull) {
                    const uint32_t b = static_cast<uint32_t>(__builtin_ctzll(bits));
                    bits &= (bits - 1ull);
                    const uint32_t s = (w << 6u) + b;
                    if (can_stage_gmm1(s)) {
                        return stage_job(s, 1u);
                    }
                }
            }
            return false;
        };
        auto try_stage_from_mask_g2 = [&](uint64_t m[2]) __aicore__ -> bool {
            for (uint32_t w = 0u; w < 2u; ++w) {
                uint64_t bits = m[w];
                while (bits != 0ull) {
                    const uint32_t b = static_cast<uint32_t>(__builtin_ctzll(bits));
                    bits &= (bits - 1ull);
                    const uint32_t s = (w << 6u) + b;
                    if (act_done(s)) {
                        return stage_job(s, 2u);
                    }
                }
            }
            return false;
        };

        while (((dom_cnt[0] > 0u) && (unissued_d0 < kMinHalfTiles)) ||
               ((dom_cnt[1] > 0u) && (unissued_d1 < kMinHalfTiles))) {
            const uint32_t g2_elig = fixed_fifo ? 0u : (rt_g2_exp_mask & w2_ready_mask);
            const uint32_t g1_elig = rt_g1_exp_mask & w1_ready_mask;

            if (!fast_sched) {
                if (!gmm2_burst && g2_elig != 0u) {
                    uint32_t cnt = 0u, em = g2_elig;
                    while (em != 0u && cnt < kGmm2BurstWatermark) {
                        const uint32_t e = static_cast<uint32_t>(__builtin_ctz(em));
                        em &= (em - 1u);
                        cnt += mpop128(rt_g2_exp[e]);
                    }
                    if (cnt >= kGmm2BurstWatermark) gmm2_burst = true;
                } else if (gmm2_burst && g2_elig == 0u) {
                    gmm2_burst = false;
                }
            }

            bool staged = false;
            if (fixed_fifo && fifo.can_admit(d_end_seen != 0u, nblocks)) {
                if (!stage_job(fifo.next_slot(), 2u)) break;
                ++fifo.admitted;
                staged = true;
            } else if ((fast_sched || gmm2_burst) && g2_elig != 0u) {
                uint32_t em = g2_elig;
                while (em != 0u && !staged) {
                    const uint32_t e = static_cast<uint32_t>(__builtin_ctz(em));
                    em &= (em - 1u);
                    staged = try_stage_from_mask_g2(rt_g2_exp[e]);
                }
            }
            if (!staged && act_ring_slots != 0u && !tail_shared_g2 && (sh_g2_mask[0] | sh_g2_mask[1]) != 0ull) {
                staged = try_stage_from_mask_g2(sh_g2_mask);
            }
            if (!staged && g1_elig != 0u) {
                uint32_t em = g1_elig;
                while (em != 0u && !staged) {
                    const uint32_t e = static_cast<uint32_t>(__builtin_ctz(em));
                    em &= (em - 1u);
                    staged = try_stage_from_mask_g1(rt_g1_exp[e]);
                }
            }
            if (!staged && !fast_sched && g2_elig != 0u) {
                uint32_t em = g2_elig;
                while (em != 0u && !staged) {
                    const uint32_t e = static_cast<uint32_t>(__builtin_ctz(em));
                    em &= (em - 1u);
                    staged = try_stage_from_mask_g2(rt_g2_exp[e]);
                }
            }
            if (!staged && (sh_g1_mask[0] | sh_g1_mask[1]) != 0ull) {
                staged = try_stage_from_mask_g1(sh_g1_mask);
            }
            if (!staged && (sh_g2_mask[0] | sh_g2_mask[1]) != 0ull) {
                // Tail-only SharedGMM2:
                //   - Step C1-Tail (defer_shared_gmm2_tail): strictly wait for sh_tail_open (all Routed
                //     GMM2 dispatched & pushed) and publish routed_tail_ready for early Pool W Reduce.
                //   - tail_shared_g2 (w_pace_flags bit 10 = 1024, when !defer_shared_gmm2_tail): release
                //     SharedGMM2 as soon as all GMM1 blocks are staged (hiding final Routed GMM1+SwiGLU).
                //   - legacy: defer until all Routed GMM2 blocks have been dispatched.
                const bool more_blocks = !(d_end_seen != 0u && discovered == nblocks);
                const bool slots_tight =
                    more_blocks && ((discovered >= B) || ((discovered - completed_blocks) + 1u >= B));
                bool all_rt_g2_disp = sh_tail_open;
                if (!all_rt_g2_disp && unknown_experts == 0u) {
                    all_rt_g2_disp = true;
                    for (uint32_t e = 0u; e < L; ++e) {
                        if (exp_w2_disp[e] < exp_total_blks[e]) {
                            all_rt_g2_disp = false;
                            break;
                        }
                    }
                    if (all_rt_g2_disp && unissued_d0 == 0u && unissued_d1 == 0u) {
                        sh_tail_open = true;
                        if (early_pool_w_reduce) {
                            MemOps::store32(routed_tail_ready_ptr(ws_base, cfg.regions), ep);
                        }
                    }
                }
                const bool g1_tail_ready =
                    tail_shared_g2 && !defer_shared_gmm2_tail &&
                    (d_end_seen != 0u && gmm1_staged_blocks >= nblocks);
                const bool allow_sh2 =
                    slots_tight || g1_tail_ready || (defer_shared_gmm2_tail ? sh_tail_open : all_rt_g2_disp);
                if (allow_sh2) {
                    staged = try_stage_from_mask_g2(sh_g2_mask);
                }
            }
            if (!staged) break;
        }
    };

    auto push_tiles = [&]() __aicore__ -> bool {
        if (aic_need_mask == 0u) return false;
        while (cur_d0_q < job_tail) {
            if (jobs[cur_d0_q & kJobPoolMask].next_d0 < jobs[cur_d0_q & kJobPoolMask].split_n) break;
            ++cur_d0_q;
        }
        while (cur_d1_q < job_tail) {
            if (jobs[cur_d1_q & kJobPoolMask].next_d1 < jobs[cur_d1_q & kJobPoolMask].num_tiles) break;
            ++cur_d1_q;
        }
        if (cur_d0_q >= job_tail && cur_d1_q >= job_tail) return false;

        const bool all_gmm1_staged = (d_end_seen != 0u) && (gmm1_staged_blocks >= nblocks);
        if (all_gmm1_staged && !tail_drain_published) {
            tail_drain_published = true;
            MemOps::store32(&hdr->tail_drain_flag.value, 1u);
        }
        const bool tail_open = soft_tail && tail_drain_published;
        const bool can_steal_all = !dual_half || (!strict_all && !strict_routed) || tail_open;
        const bool can_steal_shared = dual_half && strict_routed && !tail_open;
        bool any_pushed = false;

        auto pick_from_dom = [&](uint32_t w, uint32_t dom, bool shared_only, bool g2_only) __aicore__ -> uint32_t {
            uint32_t& cq = (dom == 0u) ? cur_d0_q : cur_d1_q;
            while (cq < job_tail) {
                const auto& jb = jobs[cq & kJobPoolMask];
                if ((dom == 0u) ? (jb.next_d0 < jb.split_n) : (jb.next_d1 < jb.num_tiles)) break;
                ++cq;
            }
            if (cq >= job_tail) return 0xffffffffu;
            const uint32_t lookahead = g2_only ? 8u : 4u;
            const uint32_t lim = (cq + lookahead < job_tail) ? (cq + lookahead) : job_tail;
            uint32_t best_g2_q = 0xffffffffu;
            uint32_t best_g2_rem = 0xffffffffu;
            uint32_t first_ok = 0xffffffffu;
            uint32_t fallback = 0xffffffffu;
            for (uint32_t q = cq; q < lim; ++q) {
                const auto& jb = jobs[q & kJobPoolMask];
                const uint32_t rem = (dom == 0u) ? (jb.split_n - jb.next_d0) : (jb.num_tiles - jb.next_d1);
                if (rem == 0u) continue;
                if (shared_only && jb.kind != static_cast<uint32_t>(BlockKind::kShared)) continue;
                if (g2_only && jb.layer != 2u) continue;
                if (fixed_fifo && jb.layer == 2u && jb.kind == static_cast<uint8_t>(BlockKind::kRouted)) {
                    if (!fifo.is_front(jb.slot)) continue;
                    return q;
                }
                if (fallback == 0xffffffffu) fallback = q;
                if (jb.layer == 2u && aic_last_layer[w] == 1u &&
                    aic_last_slot[w] == static_cast<uint16_t>(jb.slot)) {
                    continue;
                }
                if (first_ok == 0xffffffffu) first_ok = q;
                // Batch 3 (O8): Finish-block-first priority for Routed GMM2 jobs so
                // an in-progress Routed block finishes all O tiles tightly and streams
                // to Combine immediately instead of stalling behind newer blocks.
                if (jb.layer == 2u && jb.kind == static_cast<uint32_t>(BlockKind::kRouted) &&
                    rem < best_g2_rem) {
                    best_g2_rem = rem;
                    best_g2_q = q;
                }
            }
            if (best_g2_q != 0xffffffffu) return best_g2_q;
            return (first_ok != 0xffffffffu) ? first_ok : fallback;
        };

        auto commit_pass_push = [&](uint32_t pass_mask, uint32_t last_w,
                                    uint32_t last_ridx, uint64_t last_word) __aicore__ {
            if constexpr (kEnablePacedExt) {
                if (pass_mask == 0u) return;
#ifdef __CCE__
                if (use_simt_push) {
                    if ((pass_mask & (pass_mask - 1u)) == 0u) {
                        tasks.store(kUnifiedGRingLine + last_w, last_ridx, last_word);
                    } else {
                        asc_sync_data_barrier(DSB_UB);
                        asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID6);
                        asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID6);
                        asc_vf_call<vf_spsc1w_simt_push64>(
                            cce::dim3(32u), spsc_1w_ring_ptr(hdr, 0u), pass_mask, spsc_ub);
                        asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID6);
                        asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID6);
                    }
                    return;
                }
#endif
            }
            (void)pass_mask; (void)last_w; (void)last_ridx; (void)last_word;
        };

        if constexpr (kEnablePacedExt) {
            if (shared_steal && dual_half) {
                for (uint32_t target_lvl = 0u; target_lvl < depth; ++target_lvl) {
                    if (cur_d0_q >= job_tail && cur_d1_q >= job_tail) break;
                    const uint32_t r = pst.s.rr_rot & 31u;
                    uint32_t rot = (r == 0u) ? aic_need_mask
                                             : ((aic_need_mask >> r) | (aic_need_mask << (32u - r)));
                    uint32_t pass_mask = 0u;
                    uint32_t last_w = 0u, last_ridx = 0u;
                    uint64_t last_word = 0ull;
                    while (rot != 0u) {
                        const uint32_t bit = static_cast<uint32_t>(__builtin_ctz(rot));
                        rot &= (rot - 1u);
                        const uint32_t w = (bit + r) & 31u;
                        if (aic_tail[w] - aic_done[w] != target_lvl) continue;
                        const uint32_t my_dom = w_dom[w];
                        uint32_t chosen_dom = my_dom;
                        uint32_t chosen_q = pick_from_dom(w, my_dom, false, false);
                        if (chosen_q == 0xffffffffu && target_lvl == 0u) {
                            chosen_dom = my_dom ^ 1u;
                            chosen_q = pick_from_dom(w, chosen_dom, false, !tail_open);
                        }
                        if (chosen_q == 0xffffffffu) continue;
                        pst.s.rr_rot = (w + 1u) & 31u;
                        uint32_t ridx = 0u;
                        const uint64_t word = prepare_push_word(w, chosen_q, chosen_dom, ridx);
#ifdef __CCE__
                        if (use_simt_push) {
                            spsc_ub->push_lo[w] = static_cast<uint32_t>(word);
                            spsc_ub->push_hi[w] = static_cast<uint32_t>(word >> 32u);
                            spsc_ub->push_idx[w] = ridx;
                            pass_mask |= (1u << w);
                            last_w = w; last_ridx = ridx; last_word = word;
                        } else
#endif
                        {
                            tasks.store(kUnifiedGRingLine + w, ridx, word);
                        }
                        any_pushed = true;
                    }
                    commit_pass_push(pass_mask, last_w, last_ridx, last_word);
                }
                return any_pushed;
            }
        }

        for (uint32_t target_lvl = 0u; target_lvl < depth; ++target_lvl) {
            if (cur_d0_q >= job_tail && cur_d1_q >= job_tail) break;
            uint32_t pass_mask = 0u;
            uint32_t last_w = 0u, last_ridx = 0u;
            uint64_t last_word = 0ull;
            uint32_t nm = aic_need_mask;
            while (nm != 0u) {
                const uint32_t w = static_cast<uint32_t>(__builtin_ctz(nm));
                nm &= (nm - 1u);
                if (aic_tail[w] - aic_done[w] != target_lvl) continue;
                const uint32_t my_dom = w_dom[w];
                uint32_t chosen_dom = my_dom;
                uint32_t chosen_q = pick_from_dom(w, my_dom, false, false);
                if (chosen_q == 0xffffffffu && (can_steal_all || can_steal_shared)) {
                    chosen_dom = my_dom ^ 1u;
                    chosen_q = pick_from_dom(w, chosen_dom, can_steal_shared, false);
                }
                if (chosen_q == 0xffffffffu) continue;
                uint32_t ridx = 0u;
                const uint64_t word = prepare_push_word(w, chosen_q, chosen_dom, ridx);
#ifdef __CCE__
                if constexpr (kEnablePacedExt) {
                    if (use_simt_push) {
                        spsc_ub->push_lo[w] = static_cast<uint32_t>(word);
                        spsc_ub->push_hi[w] = static_cast<uint32_t>(word >> 32u);
                        spsc_ub->push_idx[w] = ridx;
                        pass_mask |= (1u << w);
                        last_w = w; last_ridx = ridx; last_word = word;
                    } else {
                        tasks.store(kUnifiedGRingLine + w, ridx, word);
                    }
                } else
#endif
                {
                    tasks.store(kUnifiedGRingLine + w, ridx, word);
                }
                any_pushed = true;
            }
            commit_pass_push(pass_mask, last_w, last_ridx, last_word);
        }
        return any_pushed;
    };

    // Wave-0 cold-start (Scheme A/B when kFlagSwigluEmitEarlyShared is enabled; baseline path
    // already pushed tile 0 to all 32 AICs above before bulk state initialization).
    if (early_sh > 0u) {
        const uint32_t T = cfg.shape.num_tokens;
        for (uint32_t s = 0u; s < early_sh; ++s) {
            const uint32_t first = s * kBlockM;
            const uint32_t rem = T - first;
            blk_b[s] = s;
            blk_kind[s] = static_cast<uint8_t>(BlockKind::kShared);
            blk_expert[s] = static_cast<uint16_t>(kNone);
            blk_first[s] = first;
            blk_valid[s] = static_cast<uint16_t>(rem < kBlockM ? rem : kBlockM);
            blk_phase[s] = 2u;
            mset128(sh_g1_mask, s);
        }
        discovered = early_sh;
        next_b_slot = early_sh % B;
        next_b_gen = 1u + (early_sh / B);

        if ((cfg.reserved & kGmmOptSpsc1WNoAicSelfStart) == 0u) {
            Spsc1WWave0Plan plan{};
            spsc_1w_build_wave0_plan(cfg, early_sh, plan);
            for (uint32_t s = 0u; s < plan.used_blocks; ++s) {
                (void)stage_job(s, 1u);
            }
            for (uint32_t w = 0u; w < ng; ++w) {
                if (plan.has_task[w] == 0u) continue;
                const uint32_t s = plan.slot[w];
                auto& jb = jobs[s];
                if (plan.dom[w] == 0u) {
                    ++jb.next_d0;
                    if (unissued_d0 > 0u) --unissued_d0;
                } else {
                    ++jb.next_d1;
                    if (unissued_d1 > 0u) --unissued_d1;
                }
                if (fixed_fifo) fifo.on_push(jb);
                aic_slot_job[w][0] = static_cast<uint16_t>(s);
                if constexpr (kEnablePacedExt) {
                    pst.s.aic_slot_ntile[w][0] = static_cast<uint8_t>(plan.n_tile[w]);
                }
                aic_last_layer[w] = 1u;
                aic_last_slot[w] = static_cast<uint16_t>(s);
                aic_tail[w] = 1u;
                aic_active_mask |= (1u << w);
                if (1u >= depth) aic_need_mask &= ~(1u << w);
                if constexpr (kEnablePacedExt) {
                    if (tail_shared_g2 && plan.n_tile[w] < kMaxNTile) ++pst.s.sh_nt_iss[0][plan.n_tile[w]];
                }
            }
        }
        admit_jobs();
        tasks.wait();
        (void)push_tiles();
        tasks.flush();
    }
#ifdef __CCE__
    {
        if (use_simt_poll) {
            asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID7);
            asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID7);
            asc_sync_data_barrier(DSB_UB);
        }
    }
#endif

    uint32_t iter = 0u;
    uint32_t idle_spins = 0u;
    while (true) {
        if (w1_unknown > 0u || w2_unknown > 0u || unknown_experts > 0u ||
            d_end_seen == 0u || discovered < nblocks ||
            (wait_x_mask[0] | wait_x_mask[1]) != 0ull) {
            poll_upstream();
        }
        admit_jobs();
        tasks.wait();
        bool pushed = push_tiles();
        const bool harvested = harvest_done();
        if (harvested) {
            admit_jobs();
            if (push_tiles()) pushed = true;
        }

        // Early per-AIC shutdown sentinel (w_pace_flags bit 6): once all tiles of all blocks are
        // issued, push shutdown immediately so finished AICs exit without waiting for the straggler.
        if constexpr (kEnablePacedExt) {
            if (fast_sched && d_end_seen != 0u && discovered >= nblocks &&
                gmm1_staged_blocks >= nblocks && unissued_d0 == 0u && unissued_d1 == 0u &&
                (wait_x_mask[0] | wait_x_mask[1]) == 0ull &&
                (sh_g1_mask[0] | sh_g1_mask[1]) == 0ull &&
                (sh_g2_mask[0] | sh_g2_mask[1]) == 0ull &&
                rt_g1_exp_mask == 0u && rt_g2_exp_mask == 0u) {
                bool all_g2_staged = true;
                for (uint32_t s = 0u; s < B; ++s) {
                    if (blk_phase[s] == 3u || blk_phase[s] == 4u) { all_g2_staged = false; break; }
                }
                if (all_g2_staged) {
                    for (uint32_t w = 0u; w < ng; ++w) {
                        if (((pst.s.aic_shutdown_sent_mask >> w) & 1u) != 0u) continue;
                        if (aic_tail[w] - aic_done[w] < kSpsc1WQueueDepth - 1u) {
                            const uint32_t seq = aic_tail[w] + 1u;
                            tasks.store(kUnifiedGRingLine + w, (seq - 1u) & kSpsc1WQueueMask,
                                        pack_spsc_1w_shutdown_u64(seq));
                            pst.s.aic_shutdown_sent_mask |= (1u << w);
                        }
                    }
                }
            }
        }

        tasks.flush();
        if (d_end_seen != 0u && completed_blocks >= nblocks && inflight_jobs == 0u &&
            (w_ring == 0u || (unknown_experts == 0u && w1_unknown == 0u && w2_unknown == 0u))) {
            break;
        }
        if (harvested || pushed) {
            idle_spins = 0u;
        } else {
            ++idle_spins;
        }
        ++iter;
        const bool check_fault = ((idle_spins & 31u) == 31u) || ((iter & 255u) == 255u);
        if (check_fault) {
            if (MemOps::load32(&hdr->worker_err_flag.value) != 0u) {
                publish_gmm_worker_fault<MemOps>(cfg);
                aborted = true;
                break;
            }
            if (any_abort_active<MemOps>(cfg)) {
                aborted = true;
                break;
            }
        }
        if (!harvested && !pushed) {
#ifdef __CCE__
            // Batch 3 (O6a-tuned): Pace idle 32-lane SIMT polls (~0.25-0.5 us) so
            // the dispatcher AIV does not generate L2 snoop storms against 32 AICs.
            MemOps::backoff(idle_spins < 4u ? 256u : 512u);
#else
            MemOps::backoff(4u);
#endif
        }
    }

    tasks.wait();
    if (aborted) {
        MemOps::store32(&hdr->pool_shutdown.value, 2u);
        MemOps::barrier_ddr();
        while (MemOps::load32(&hdr->aborted_workers.value) < ng) {
            MemOps::backoff(8u);
        }
        return;
    }

    if (!tail_drain_published) {
        MemOps::store32(&hdr->tail_drain_flag.value, 1u);
    }
    MemOps::barrier_ddr();
    MemOps::store32(sig_ptr(base_g_end, 0u), ep);
    for (uint32_t w = 0u; w < ng; ++w) {
        if constexpr (kEnablePacedExt) {
            if (((pst.s.aic_shutdown_sent_mask >> w) & 1u) != 0u) continue;
        }
        const uint32_t seq = aic_tail[w] + 1u;
        tasks.store(kUnifiedGRingLine + w, (seq - 1u) & kSpsc1WQueueMask,
                    pack_spsc_1w_shutdown_u64(seq));
    }
    tasks.flush();
    tasks.wait();
    MemOps::store32(&hdr->pool_shutdown.value, 1u);
    MemOps::barrier_ddr();
}

template <typename MemOps>
__attribute__((noinline)) __aicore__ void run_gmm_spsc_1w_dispatcher_worker(
    const RunConfig& cfg, TaskScratchPtr scratch
) {
    constexpr uint32_t basic_flags = kWsgPaceFlagGmm2Fifo | kWsgPaceFlagTaskMirror;
    const bool basic = (cfg.w_pace_flags & ~basic_flags) == 0u && cfg.act_ring_slots == 0u;
    if (cfg.w_pace_flags & kWsgPaceFlagTaskMirror) {
        if (basic) run_gmm_spsc_1w_dispatcher_worker_impl<MemOps, false, true>(cfg, scratch);
        else run_gmm_spsc_1w_dispatcher_worker_impl<MemOps, true, true>(cfg, scratch);
    } else if (__builtin_expect(basic, 1)) {
        run_gmm_spsc_1w_dispatcher_worker_impl<MemOps, false, false>(cfg, scratch);
    } else {
        run_gmm_spsc_1w_dispatcher_worker_impl<MemOps, true, false>(cfg, scratch);
    }
}

template <typename MemOps>
__attribute__((noinline)) __aicore__ void run_gmm_legacy_dispatcher_worker(
    const RunConfig& cfg, bool publish_idle_diag
) {
    GmmDispatcher<MemOps> dispatcher(cfg);
    dispatcher.external_dispatcher = true;
    dispatcher.init_fast_shared();
    auto* hdr = dispatcher.hdr;
    uint32_t idle_spins = 0u;
    uint32_t last_idle_diag = 0xffffffffu;

    while (true) {
        bool progressed = false;
        const bool force_abort = (idle_spins >= 256u && ((idle_spins & 63u) == 0u));
        const bool done = dispatcher.step(progressed, force_abort);
        if (publish_idle_diag) {
            const uint32_t diag = (hdr->ready_gmm1_count & 0xffu) |
                                  ((hdr->ready_gmm2_count & 0xffu) << 8u) |
                                  ((hdr->wait_x_count & 0xffu) << 16u) |
                                  ((hdr->d_end_seen != 0u ? 1u : 0u) << 24u) |
                                  ((hdr->w_unknown[0] != 0u ? 1u : 0u) << 25u) |
                                  ((hdr->w_unknown[1] != 0u ? 1u : 0u) << 26u);
            if (diag != last_idle_diag) {
                last_idle_diag = diag;
                MemOps::store32(&hdr->idle_diag.value, diag);
            }
        }
        if (done) break;
        if (hdr->aborted != 0u) {
            MemOps::backoff(8u);
            continue;
        }
        if (!progressed) {
            ++idle_spins;
            MemOps::backoff(hdr->discovered_blocks == 0u ? 4u : (idle_spins < 16u ? 4u : 8u));
        } else {
            idle_spins = 0u;
        }
    }
}

template <typename MemOps>
__aicore__ inline void run_gmm_dispatcher_worker(
    const RunConfig& cfg, bool publish_idle_diag, TaskScratchPtr scratch
) {
    if (unified_wsg_eligible(cfg)) {
        const uint32_t ns_total = cfg.pool_map.pool_size[static_cast<uint32_t>(PoolId::kS)];
        const uint32_t ns_work = (ns_total > 1u) ? (ns_total - 1u) : 0u;
        run_unified_wsg_dispatcher<MemOps>(cfg, ns_work, scratch);
        if (MemOps::load32(&gmm_header_ptr(cfg)->worker_err_flag.value)) {
            publish_gmm_worker_fault<MemOps>(cfg);
        }
        return;
    }
    if (spsc_1w_eligible(cfg)) {
        run_gmm_spsc_1w_dispatcher_worker<MemOps>(cfg, scratch);
        return;
    }
    run_gmm_legacy_dispatcher_worker<MemOps>(cfg, publish_idle_diag);
}

// Standalone callers own their UB. Full5 passes its per-AIV Dispatch window.
template <typename MemOps>
__aicore__ inline void run_gmm_dispatcher_worker(
    const RunConfig& cfg, bool publish_idle_diag = false
) {
#ifdef __CCE__
    alignas(kTaskMirrorAlign) __ubuf__ uint8_t scratch[kTaskScratchBytes];
#else
    alignas(kTaskMirrorAlign) uint8_t scratch[kTaskScratchBytes];
#endif
    run_gmm_dispatcher_worker<MemOps>(cfg, publish_idle_diag, scratch);
}

template <typename MemOps, typename TileExecutor>
__attribute__((noinline)) __aicore__ void run_gmm_spsc_1w_worker(
    const RunConfig& cfg, uint32_t worker_id, TileExecutor& executor
) {
    auto* hdr = gmm_header_ptr(cfg);
    auto* local_stop_sig = signal_ptr(cfg.workspace_base, cfg.regions.local_stop, 0u);
    __gm__ uint64_t* my_ring = task_ring_ptr(
        cfg.workspace_base, cfg.regions.g_private, kUnifiedGRingLine + worker_id, cfg.w_pace_flags);
    __gm__ uint32_t* done_ptr = unified_wsg_eligible(cfg)
        ? wsg_done_ptr(cfg.workspace_base, cfg.regions.g_private, worker_id)
        : &hdr->spsc_status[worker_id].done_seq;
    const uint32_t B = cfg.shape.num_block_slots;

    uint32_t next_seq = 1u;
    bool have_prefetched = false;
    GmmTask cur_task{};
    uint32_t cur_seq = 0u;
    const bool unified = unified_wsg_eligible(cfg);
    if (unified ? unified_wave0_task_for_worker(cfg, worker_id, cur_task)
                : spsc_1w_wave0_task_for_worker(cfg, worker_id, cur_task)) {
        cur_seq = 1u;
        next_seq = 2u;
        have_prefetched = true;
    }
    uint32_t tiles_executed = 0u;
    uint32_t empty_spins = 0u;
    uint64_t idle_t0 = 0u;
    bool seen_first_tile = false;

    auto try_pop_1w = [&](GmmTask& out_task, uint32_t& out_seq) __aicore__ -> bool {
        const uint32_t ring_idx = (next_seq - 1u) & kSpsc1WQueueMask;
        const uint32_t exp_ep = spsc_1w_epoch8(next_seq);
        const uint64_t word = MemOps::load64(&my_ring[ring_idx]);
        if (static_cast<uint32_t>(word >> 56u) != exp_ep) return false;
        unpack_spsc_1w_u64(word, B, out_task);
        // Both unified and FIFO G2 jobs wait for every S slice to retire.
        // Keep the full ten-bit first-block field available in both modes.
        if ((unified || (cfg.w_pace_flags & kWsgPaceFlagGmm2Fifo)) && out_task.layer == 2u) {
            out_task.flags |= static_cast<uint32_t>(GmmTaskFlags::kAllActReady);
        }
        out_seq = next_seq;
        ++next_seq;
        return true;
    };

    auto record_worker_fault = [&](const GmmDoneRecord& rec) __aicore__ {
        if (worker_id < kMaxAICores && MemOps::load32(&hdr->worker_err[worker_id].has_err) == 0u) {
            auto& es = hdr->worker_err[worker_id];
            MemOps::store32(&es.err_code, rec.err_code);
            MemOps::store32(&es.err_obj_kind, rec.err_obj_kind);
            MemOps::store32(&es.err_obj_id, rec.err_obj_id);
            MemOps::store32(&es.err_expected, rec.err_expected);
            MemOps::store32(&es.err_observed, rec.err_observed);
            MemOps::barrier_ddr();
            MemOps::store32(&es.has_err, 1u);
            MemOps::store32(&hdr->worker_err_flag.value, 1u);
        }
    };

    while (true) {
        if (!have_prefetched) {
            if (!try_pop_1w(cur_task, cur_seq)) {
                executor.flush_pending();
                if constexpr (GmmExecutorTraceHook<TileExecutor>::kEnabled) {
                    if (seen_first_tile && idle_t0 == 0u) {
                        idle_t0 = GmmExecutorTraceHook<TileExecutor>::now(executor);
                    }
                }
                ++empty_spins;
                // Normal completion arrives in-band via kSpsc1WLayerShutdown in my_ring; throttle
                // shared pool_shutdown polling so 32 AICs never hammer one GM cache line at cold start.
                if ((empty_spins & 63u) == 63u) {
                    const uint32_t shut = MemOps::load32(&hdr->pool_shutdown.value);
                    if (shut != 0u) {
                        if (shut == 2u || !try_pop_1w(cur_task, cur_seq)) break;
                        empty_spins = 0u;
                        have_prefetched = true;
                    }
                }
                if (!have_prefetched) {
                    MemOps::backoff(tiles_executed == 0u ? 4u : 8u);
                    continue;
                }
            } else {
                empty_spins = 0u;
                have_prefetched = true;
            }
        }
        if (cur_task.layer == kSpsc1WLayerShutdown) break;

        if constexpr (GmmExecutorTraceHook<TileExecutor>::kEnabled) {
            if (idle_t0 != 0u) {
                const uint64_t idle_t1 = GmmExecutorTraceHook<TileExecutor>::now(executor);
                if (idle_t1 >= idle_t0 + 500u) {
                    GmmExecutorTraceHook<TileExecutor>::record(
                        executor, idle_t0, idle_t1, 12u, 5u, 0u, cur_task.expert);
                }
                idle_t0 = 0u;
            }
            seen_first_tile = true;
        }

        const GmmTask task = cur_task;
        const uint32_t seq = cur_seq;
        have_prefetched = false;

        GmmDoneRecord rec{};
        rec.slot = task.slot;
        rec.gen = task.gen;
        rec.layer = task.layer;
        rec.n_tile = task.n_tile;
        rec.err_code = static_cast<uint32_t>(ErrorCode::kOk);

        const bool check_stop = ((tiles_executed & 31u) == 31u);
        ++tiles_executed;
        const bool stopped = check_stop &&
                             (MemOps::load32(local_stop_sig) == cfg.epoch ||
                              MemOps::load32(&hdr->pool_shutdown.value) == 2u);
        if (!stopped) {
            GmmExecutorPrefetch<TileExecutor>::execute(
                executor, cfg, task, rec,
                [&]() __aicore__ -> bool {
                    return MemOps::load32(local_stop_sig) == cfg.epoch ||
                           MemOps::load32(&hdr->pool_shutdown.value) == 2u;
                },
                [&]() __aicore__ {
                    have_prefetched = try_pop_1w(cur_task, cur_seq);
                });
        } else {
            executor.flush_pending();
        }

        if (!stopped && !have_prefetched && rec.err_code == static_cast<uint32_t>(ErrorCode::kOk)) {
            have_prefetched = try_pop_1w(cur_task, cur_seq);
        }
        if (rec.err_code != static_cast<uint32_t>(ErrorCode::kOk)) {
            executor.flush_pending();
            record_worker_fault(rec);
            // Never retire a failed tile. In particular the final tile must
            // not publish GDone/GEnd before the next dispatcher fault poll.
            while (MemOps::load32(&hdr->pool_shutdown.value) != 2u) {
                MemOps::backoff(8u);
            }
            break;
        } else {
            // Opt 1 (kFlagGmmTailFlushOnShared): immediately flush PIPE_FIX & publish
            // done_seq on the final Routed GMM2 -> SharedGMM2 handoff so Combine sees
            // g_done[s] ~4-6 us earlier without waiting for SharedGMM2's early_flush_k.
            // Opt C (kFlagCombineFastFinish): also immediately flush the single final
            // Routed GMM2 block of the last expert (10 tiles total, <0.1 us g_end cost)
            // so both --shared 1 and --shared 0 eliminate deferred Fixpipe tail lag.
            const bool is_rt_g2 =
                (task.layer == 2u) &&
                (task.kind == static_cast<uint32_t>(BlockKind::kRouted));
            const bool flush_rt_g2_tail =
                is_rt_g2 &&
                ((((cfg.flags & kFlagGmmTailFlushOnShared) != 0u) &&
                  (cur_task.kind == static_cast<uint32_t>(BlockKind::kShared))) ||
                 (((cfg.flags & kFlagCombineFastFinish) != 0u) &&
                  (task.expert + 1u == cfg.shape.local_experts()) &&
                  (((task.flags & static_cast<uint32_t>(GmmTaskFlags::kIsLastWeightReader)) != 0u) ||
                   (cur_task.layer == 1u))));
            const bool defer_ok =
                have_prefetched && !flush_rt_g2_tail && (cur_task.layer != kSpsc1WLayerShutdown);
            if (!defer_ok || !GmmExecutorDeferredDone<TileExecutor>::try_attach_store(executor, done_ptr, seq)) {
                executor.flush_pending();
                MemOps::store32(done_ptr, seq);
            }
        }
    }

    executor.flush_pending();
    // A late abort can race a normal early sentinel. Count each worker
    // exactly once after its final flush, including previously retired AICs.
    if ((cfg.w_pace_flags & 64u) || MemOps::load32(&hdr->pool_shutdown.value) == 2u) {
        MemOps::barrier_ddr();
        MemOps::fetch_add32(&hdr->aborted_workers.value, 1u);
    }
}

template <typename MemOps, typename TileExecutor>
__aicore__ inline void run_gmm_worker(
    const RunConfig& cfg, uint32_t worker_id, TileExecutor& executor,
    bool external_dispatcher = false
) {
    if (external_dispatcher && (unified_wsg_eligible(cfg) || spsc_1w_eligible(cfg))) {
        run_gmm_spsc_1w_worker<MemOps>(cfg, worker_id, executor);
        return;
    }
    auto* hdr = gmm_header_ptr(cfg);
    auto* const local_stop_sig = signal_ptr(cfg.workspace_base, cfg.regions.local_stop, 0u);
    const uint32_t ng = cfg.pool_map.pool_size[static_cast<uint32_t>(PoolId::kG)];

    // Resolve this worker's Locality Domain [0, 1] directly from PoolMap (zero GM traffic)
    uint32_t my_dom = 0u;
    uint32_t dom0_workers = 0u;
    uint32_t dom1_workers = 0u;
    for (uint32_t phys = 0u; phys < kMaxAICores; ++phys) {
        if (cfg.pool_map.aic_pool[phys] == static_cast<uint32_t>(PoolId::kG)) {
            const uint32_t dom = phys / kNumAICoresPerDomain;
            if (dom == 0u) ++dom0_workers;
            else ++dom1_workers;
            if (cfg.pool_map.aic_local_id[phys] == worker_id) {
                my_dom = dom;
            }
        }
    }
    // Bit 18 (262144): strict half-domain AIC claiming on ALL jobs (no cross-domain stealing),
    // ensuring Half 0 AICs read ONLY [0, split_n) in L2_0 and Half 1 AICs read ONLY
    // [split_n, num_tiles) in L2_1 whenever both halves have dedicated compute workers.
    // Bit 20 (1048576): strict half-domain on ROUTED jobs only (Shared jobs may freely steal).
    // Bit 21 (2097152): soft-tail guard (with bit 18 or bit 20, re-open cross-domain stealing
    // once all GMM1 jobs are published so final GMM2 wave never leaves a straggler half).
    const uint32_t min_dom0 = (!external_dispatcher && ng > 1u) ? 2u : 1u;
    const bool dual_half_capable = (dom0_workers >= min_dom0) && (dom1_workers >= 1u);
    const bool strict_all_domain = dual_half_capable && ((cfg.reserved & 262144u) != 0u);
    const bool strict_routed_domain =
        dual_half_capable && !strict_all_domain && ((cfg.reserved & 1048576u) != 0u);
    const bool soft_tail_steal =
        (strict_all_domain || strict_routed_domain) && ((cfg.reserved & 2097152u) != 0u);

    uint32_t scan_head = 0u;
    uint32_t dom_scan_head = 0u;
    uint32_t known_tail = 0u;
    uint32_t published_cursor = 0u;

    auto sync_cursor = [&](bool force) __aicore__ {
        if ((force && published_cursor != scan_head) ||
            (scan_head >= published_cursor + 32u)) {
            published_cursor = scan_head;
            MemOps::store32(&hdr->worker_cursor[worker_id].value, published_cursor);
        }
    };

    auto record_worker_fault = [&](const GmmDoneRecord& rec) __aicore__ {
        auto& es = hdr->worker_err[worker_id];
        if (MemOps::load32(&es.has_err) == 0u) {
            MemOps::store32(&es.err_code, rec.err_code);
            MemOps::store32(&es.err_obj_kind, rec.err_obj_kind);
            MemOps::store32(&es.err_obj_id, rec.err_obj_id);
            MemOps::store32(&es.err_expected, rec.err_expected);
            MemOps::store32(&es.err_observed, rec.err_observed);
            MemOps::barrier_ddr();
            MemOps::store32(&es.has_err, 1u);
            MemOps::store32(&hdr->worker_err_flag.value, 1u);
        }
    };

    // Bit 25 (33554432): Atomic-free per-AIC JIT SPSC consumer loop (requires external AIV dispatcher).
    // Bit 27 (134217728): 1-Word 64-bit lock-free SPSC (depth = 3, 1 load64 pop, zero push_seq/want_seq/DSB_DDR).
    const bool use_spsc_1w = external_dispatcher && spsc_1w_eligible(cfg);
    if (external_dispatcher && (use_spsc_1w || ((cfg.reserved & 33554432u) != 0u))) {
        uint32_t next_seq = 1u;
        uint32_t known_push = 0u;
        bool have_prefetched = false;
        GmmTask cur_task{};
        uint32_t cur_seq = 0u;
        uint32_t tiles_executed = 0u;
        uint64_t idle_t0 = 0u;
        uint32_t idle_cause = 0u;
        uint32_t idle_backlog = 0u;
        bool seen_first_tile = false;

        auto try_pop_spsc = [&](GmmTask& out_task, uint32_t& out_seq) __aicore__ -> bool {
            if (use_spsc_1w) {
                const uint32_t ring_idx = (next_seq - 1u) & kSpsc1WQueueMask;
                const uint32_t exp_ep = spsc_1w_epoch8(next_seq);
                const uint64_t word = MemOps::load64(&hdr->spsc_slots[worker_id][0].words[ring_idx]);
                if (static_cast<uint32_t>(word >> 56u) != exp_ep) return false;
                unpack_spsc_1w_u64(word, cfg.shape.num_block_slots, out_task);
                out_seq = next_seq;
                ++next_seq;
                known_push = next_seq;
                return true;
            }
            if (next_seq > known_push) {
                const uint32_t p = MemOps::load32(&hdr->spsc_push_seq[worker_id].value);
                if (p < next_seq) return false;
                MemOps::barrier_ddr();
                known_push = p;
            }
            out_task = load_spsc_slot<MemOps>(&hdr->spsc_slots[worker_id][next_seq & kSpscQueueMask]);
            out_seq = next_seq;
            ++next_seq;
            return true;
        };

        auto complete_spsc_tile = [&](const GmmDoneRecord& rec, uint32_t seq, bool allow_defer) __aicore__ {
            __gm__ uint32_t* done_ptr = &hdr->spsc_status[worker_id].done_seq;
            if (rec.err_code != static_cast<uint32_t>(ErrorCode::kOk)) {
                executor.flush_pending();
                record_worker_fault(rec);
                MemOps::barrier_ddr();
                MemOps::store32(done_ptr, seq);
                return;
            }
            if (!allow_defer || !GmmExecutorDeferredDone<TileExecutor>::try_attach_store(executor, done_ptr, seq)) {
                executor.flush_pending();
                MemOps::barrier_ddr();
                MemOps::store32(done_ptr, seq);
            }
        };

        auto classify_idle_cause_spsc = [&](uint32_t& out_backlog) __aicore__ -> uint32_t {
            const uint32_t diag = MemOps::load32(&hdr->idle_diag.value);
            const uint32_t rg1 = diag & 0xffu;
            const uint32_t rg2 = (diag >> 8u) & 0xffu;
            const uint32_t wx = (diag >> 16u) & 0xffu;
            const uint32_t de = (diag >> 24u) & 1u;
            const uint32_t w1_pending = (diag >> 25u) & 1u;
            const uint32_t w2_pending = (diag >> 26u) & 1u;
            out_backlog = diag & 0xffffu;
            const bool wait_w1 = (rg1 > 0u && w1_pending != 0u);
            const bool wait_w2 = (rg2 > 0u && w2_pending != 0u);
            if (wait_w1 && wait_w2) return 3u;
            if (wait_w1) return 1u;
            if (wait_w2) return 2u;
            if (wx > 0u || de == 0u) return 4u;
            return 5u;
        };

        while (true) {
            if (!use_spsc_1w && MemOps::load32(&hdr->pool_shutdown.value) == 2u) break;
            if (!have_prefetched) {
                if (!try_pop_spsc(cur_task, cur_seq)) {
                    executor.flush_pending();
                    if constexpr (GmmExecutorTraceHook<TileExecutor>::kEnabled) {
                        if (seen_first_tile && idle_t0 == 0u) {
                            idle_t0 = GmmExecutorTraceHook<TileExecutor>::now(executor);
                            idle_cause = classify_idle_cause_spsc(idle_backlog);
                        }
                    }
                    const uint32_t shut = MemOps::load32(&hdr->pool_shutdown.value);
                    if (shut != 0u) {
                        if (shut == 2u || !try_pop_spsc(cur_task, cur_seq)) break;
                        have_prefetched = true;
                    } else {
                        MemOps::backoff(known_push == 0u ? 4u : 32u);
                        continue;
                    }
                } else {
                    have_prefetched = true;
                }
            }
            if (use_spsc_1w && cur_task.layer == kSpsc1WLayerShutdown) {
                break;
            }
            if constexpr (GmmExecutorTraceHook<TileExecutor>::kEnabled) {
                if (idle_t0 != 0u) {
                    const uint64_t idle_t1 = GmmExecutorTraceHook<TileExecutor>::now(executor);
                    if (idle_t1 >= idle_t0 + 500u) {
                        GmmExecutorTraceHook<TileExecutor>::record(
                            executor, idle_t0, idle_t1, 12u, idle_cause, idle_backlog, cur_task.expert);
                    }
                    idle_t0 = 0u;
                }
                seen_first_tile = true;
            }

            const GmmTask task = cur_task;
            const uint32_t seq = cur_seq;
            have_prefetched = false;

            GmmDoneRecord rec{};
            rec.slot = task.slot;
            rec.gen = task.gen;
            rec.layer = task.layer;
            rec.n_tile = task.n_tile;
            rec.err_code = static_cast<uint32_t>(ErrorCode::kOk);

            const bool check_stop = use_spsc_1w ? ((tiles_executed & 7u) == 7u) : ((tiles_executed & 3u) == 0u);
            ++tiles_executed;
            const bool stopped = check_stop &&
                                 (MemOps::load32(local_stop_sig) == cfg.epoch ||
                                  (use_spsc_1w && MemOps::load32(&hdr->pool_shutdown.value) == 2u));
            if (!stopped) {
                if (use_spsc_1w) {
                    GmmExecutorPrefetch<TileExecutor>::execute(
                        executor, cfg, task, rec,
                        [&]() __aicore__ -> bool {
                            return MemOps::load32(local_stop_sig) == cfg.epoch ||
                                   MemOps::load32(&hdr->pool_shutdown.value) == 2u;
                        },
                        [&]() __aicore__ {
                            have_prefetched = try_pop_spsc(cur_task, cur_seq);
                        });
                } else {
                    GmmExecutorPrefetch<TileExecutor>::execute_jit(
                        executor, cfg, task, rec,
                        [&]() __aicore__ -> bool {
                            return MemOps::load32(&hdr->pool_shutdown.value) == 2u ||
                                   MemOps::load32(local_stop_sig) == cfg.epoch;
                        },
                        [&]() __aicore__ {
                            MemOps::store32(&hdr->spsc_status[worker_id].want_seq, seq);
                        },
                        [&]() __aicore__ {
                            have_prefetched = try_pop_spsc(cur_task, cur_seq);
                        });
                }
            } else {
                executor.flush_pending();
            }

            if (!stopped && !have_prefetched && rec.err_code == static_cast<uint32_t>(ErrorCode::kOk)) {
                have_prefetched = try_pop_spsc(cur_task, cur_seq);
            }
            const bool defer_ok = have_prefetched && (!use_spsc_1w || cur_task.layer != kSpsc1WLayerShutdown);
            complete_spsc_tile(rec, seq, defer_ok);
        }

        executor.flush_pending();
        if (MemOps::load32(&hdr->pool_shutdown.value) == 2u) {
            MemOps::barrier_ddr();
            MemOps::fetch_add32(&hdr->aborted_workers.value, 1u);
        }
        return;
    }

    uint32_t last_meta_seq = 0xffffffffu;
    GmmBlockJobMeta last_meta{};

    // Claim one tile from the single FIFO ring with two-pass Locality Domain affinity:
    //   Pass 0: scan ONLY home domain across [dom_scan_head .. known_tail) with 2-way stagger
    //           so oldest blocks complete all tiles in Wave 1 while splitting atomic contention.
    //   Pass 1: only if home domain has zero unclaimed tiles, steal from peer domain.
    // Fast-skip exhausted jobs with a SINGLE load32 >= kGmmClaimDoneSentinel, claim atomically
    // before loading metadata on workers 1..N_G-1, and cache immutable metadata by seq.
    auto try_claim_tile = [&](GmmTask& out_task, uint32_t& out_job_idx, bool is_w0_multi) __aicore__ -> bool {
        const uint32_t h_now = MemOps::load32(&hdr->job_head.value);
        if (h_now > scan_head) {
            scan_head = h_now;
            if (dom_scan_head < scan_head) dom_scan_head = scan_head;
            sync_cursor(false);
        }

        if (!is_w0_multi) {
            while (dom_scan_head < known_tail) {
                auto* job = &hdr->jobs[dom_scan_head & kGmmJobRingMask];
                __gm__ uint32_t* cp = (my_dom == 0u) ? &job->claim_dom0.value : &job->claim_dom1.value;
                if (MemOps::load32(cp) < kGmmClaimDoneSentinel) break;
                ++dom_scan_head;
            }
        }
        if (is_w0_multi || dom_scan_head >= known_tail) {
            const uint32_t t_now = MemOps::load32(&hdr->job_tail.value);
            if (t_now != known_tail) {
                MemOps::barrier_ddr();
                known_tail = t_now;
            }
        }
        if (scan_head >= known_tail) return false;

        auto load_cached_meta = [&](uint32_t seq, const __gm__ GmmBlockJob* job) __aicore__ -> const GmmBlockJobMeta& {
            if (seq != last_meta_seq) {
                last_meta = load_block_job_meta<MemOps>(job);
                last_meta_seq = seq;
            }
            return last_meta;
        };

        auto try_job_dom = [&](uint32_t seq, uint32_t d, bool is_steal) __aicore__ -> bool {
            const uint32_t idx = seq & kGmmJobRingMask;
            auto* job = &hdr->jobs[idx];
            __gm__ uint32_t* claim_ptr = (d == 0u) ? &job->claim_dom0.value : &job->claim_dom1.value;
            if (MemOps::load32(claim_ptr) >= kGmmClaimDoneSentinel) return false;
            const uint32_t steal_flag =
                is_steal ? static_cast<uint32_t>(GmmTaskFlags::kIsCrossDomainSteal) : 0u;
            if (is_w0_multi) {
                const GmmBlockJobMeta& m = load_cached_meta(seq, job);
                if (m.allow_w0 == 0u) return false;
                const uint32_t raw = MemOps::fetch_add32(claim_ptr, 1u);
                if (raw >= kGmmClaimDoneSentinel) return false;
                const uint32_t dom_cnt = (d == 0u) ? m.split_n : (m.num_tiles - m.split_n);
                const uint32_t dom_base = (d == 0u) ? 0u : m.split_n;
                out_task.slot = m.slot;
                out_task.gen = m.gen;
                out_task.b = m.b;
                out_task.layer = m.layer;
                out_task.kind = m.kind;
                out_task.expert = m.expert;
                out_task.first = m.first;
                out_task.valid = m.valid;
                out_task.n_tile = dom_base + (raw - (kGmmClaimDoneSentinel - dom_cnt));
                out_task.flags = m.flags | steal_flag;
                out_job_idx = idx;
                return true;
            }
            // Workers 1..N_G-1: claim atomically first so contended races spend zero metadata GM loads.
            const uint32_t raw = MemOps::fetch_add32(claim_ptr, 1u);
            if (raw < kGmmClaimDoneSentinel) {
                const GmmBlockJobMeta& m = load_cached_meta(seq, job);
                const uint32_t dom_cnt = (d == 0u) ? m.split_n : (m.num_tiles - m.split_n);
                const uint32_t dom_base = (d == 0u) ? 0u : m.split_n;
                out_task.slot = m.slot;
                out_task.gen = m.gen;
                out_task.b = m.b;
                out_task.layer = m.layer;
                out_task.kind = m.kind;
                out_task.expert = m.expert;
                out_task.first = m.first;
                out_task.valid = m.valid;
                out_task.n_tile = dom_base + (raw - (kGmmClaimDoneSentinel - dom_cnt));
                out_task.flags = m.flags | steal_flag;
                out_job_idx = idx;
                return true;
            }
            return false;
        };

        // Pass 0: Home Locality Domain with 2-way staggered probing (and stale-tail retry)
        for (uint32_t attempt = 0u; attempt < 2u; ++attempt) {
            const uint32_t avail_home = known_tail - dom_scan_head;
            if (avail_home > 0u) {
                const uint32_t stagger = (avail_home >= 2u) ? (worker_id & 1u) : 0u;
                uint32_t seq = dom_scan_head + stagger;
                for (uint32_t off = 0u; off < avail_home; ++off) {
                    if (try_job_dom(seq, my_dom, false)) return true;
                    if (++seq == known_tail) seq = dom_scan_head;
                }
                if (!is_w0_multi) {
                    dom_scan_head = known_tail;
                }
            }
            const uint32_t t_now = MemOps::load32(&hdr->job_tail.value);
            if (t_now == known_tail) break;
            MemOps::barrier_ddr();
            known_tail = t_now;
        }

        // Pass 1: Cross-domain work stealing when home domain has no remaining tiles
        const bool tail_open =
            soft_tail_steal && (MemOps::load32(&hdr->tail_drain_flag.value) != 0u);
        if (strict_all_domain && !tail_open) {
            if (!soft_tail_steal && !is_w0_multi && scan_head < dom_scan_head) {
                scan_head = dom_scan_head;
                sync_cursor(false);
            }
            return false;
        }
        const bool steal_shared_only = strict_routed_domain && !tail_open;
        const uint32_t other_dom = my_dom ^ 1u;
        if (!is_w0_multi) {
            while (scan_head < dom_scan_head) {
                auto* job = &hdr->jobs[scan_head & kGmmJobRingMask];
                __gm__ uint32_t* ocp = (other_dom == 0u) ? &job->claim_dom0.value : &job->claim_dom1.value;
                if (MemOps::load32(ocp) < kGmmClaimDoneSentinel) break;
                ++scan_head;
                sync_cursor(false);
            }
        }
        for (uint32_t seq = scan_head; seq < known_tail; ++seq) {
            if (steal_shared_only) {
                auto* job = &hdr->jobs[seq & kGmmJobRingMask];
                __gm__ uint32_t* ocp = (other_dom == 0u) ? &job->claim_dom0.value : &job->claim_dom1.value;
                if (MemOps::load32(ocp) < kGmmClaimDoneSentinel) {
                    const GmmBlockJobMeta& m = load_cached_meta(seq, job);
                    if (m.kind == static_cast<uint32_t>(BlockKind::kRouted)) {
                        if (!soft_tail_steal && !is_w0_multi && seq == scan_head && seq < dom_scan_head) {
                            ++scan_head;
                            sync_cursor(false);
                        }
                        continue;
                    }
                    if (try_job_dom(seq, other_dom, true)) return true;
                }
            } else {
                if (try_job_dom(seq, other_dom, true)) return true;
            }
            if (!is_w0_multi && seq == scan_head && seq < dom_scan_head) {
                ++scan_head;
                sync_cursor(false);
            }
        }
        return false;
    };

    auto complete_tile = [&](const GmmDoneRecord& rec, uint32_t job_idx, bool allow_defer) __aicore__ {
        __gm__ uint32_t* done_ptr = &hdr->jobs[job_idx].done_tiles.value;
        if (rec.err_code != static_cast<uint32_t>(ErrorCode::kOk)) {
            executor.flush_pending();
            record_worker_fault(rec);
            MemOps::fetch_add32(done_ptr, 1u);
            return;
        }
        if (!allow_defer || !GmmExecutorDeferredDone<TileExecutor>::try_attach_atomic(executor, done_ptr)) {
            executor.flush_pending();
            MemOps::barrier_ddr();
            MemOps::fetch_add32(done_ptr, 1u);
        }
    };

    if (!external_dispatcher && worker_id == 0u) {
        GmmDispatcher<MemOps> dispatcher(cfg);
        dispatcher.init_fast_shared();
        uint32_t idle_spins = 0u;
        uint32_t last_idle_diag = 0xffffffffu;

        while (true) {
            bool progressed = false;
            const bool force_abort = (idle_spins >= 256u && ((idle_spins & 63u) == 0u));
            const bool done = dispatcher.step_traced(
                progressed, force_abort,
                [&](uint32_t kind, uint32_t slot, uint32_t round, uint32_t expert) __aicore__ {
                    if constexpr (GmmExecutorTraceHook<TileExecutor>::kEnabled) {
                        const uint64_t t = GmmExecutorTraceHook<TileExecutor>::now(executor);
                        GmmExecutorTraceHook<TileExecutor>::record(executor, t, t + 150u, kind, slot, round, expert);
                    }
                });
            if constexpr (GmmExecutorTraceHook<TileExecutor>::kEnabled) {
                const uint32_t diag = (hdr->ready_gmm1_count & 0xffu) |
                                      ((hdr->ready_gmm2_count & 0xffu) << 8u) |
                                      ((hdr->wait_x_count & 0xffu) << 16u) |
                                      ((hdr->d_end_seen != 0u ? 1u : 0u) << 24u) |
                                      ((hdr->w_unknown[0] != 0u ? 1u : 0u) << 25u) |
                                      ((hdr->w_unknown[1] != 0u ? 1u : 0u) << 26u);
                if (diag != last_idle_diag) {
                    last_idle_diag = diag;
                    MemOps::store32(&hdr->idle_diag.value, diag);
                }
            } else {
                (void)last_idle_diag;
            }
            if (done) break;
            if (hdr->aborted != 0u) {
                executor.flush_pending();
                sync_cursor(true);
                MemOps::backoff(16u);
                continue;
            }

            // Worker 0 executes tiles alongside peers whenever >= 2 jobs are active (or ng == 1),
            // unless cfg.reserved bit 2 (4) dedicates worker 0 purely to scheduling.
            const bool w0_dedicated = (cfg.reserved & 4u) != 0u;
            const bool can_work = (ng == 1u) || (!w0_dedicated && hdr->active_jobs >= 2u);
            GmmTask task{};
            uint32_t job_idx = 0u;
            if (can_work && try_claim_tile(task, job_idx, ng > 1u)) {
                idle_spins = 0u;
                GmmDoneRecord rec{};
                rec.slot = task.slot;
                rec.gen = task.gen;
                rec.layer = task.layer;
                rec.n_tile = task.n_tile;
                rec.err_code = static_cast<uint32_t>(ErrorCode::kOk);

                executor.execute(cfg, task, rec, [&]() __aicore__ -> bool {
                    return MemOps::load32(local_stop_sig) == cfg.epoch ||
                           MemOps::load32(&hdr->pool_shutdown.value) == 2u ||
                           any_abort_active<MemOps>(cfg);
                });
                // Flush worker 0 completion immediately so dispatcher.step() sees latest progress
                complete_tile(rec, job_idx, false);
                sync_cursor(false);
                continue;
            }

            executor.flush_pending();
            sync_cursor(true);
            if (!progressed) {
                ++idle_spins;
                MemOps::backoff(hdr->discovered_blocks == 0u ? 4u : (idle_spins < 8u ? 16u : 32u));
            } else {
                idle_spins = 0u;
            }
        }
        executor.flush_pending();
        sync_cursor(true);
        return;
    }

    // Workers 1..N_G-1: lock-free parallel tile consumers with dual-layer deferred Fixpipe
    // and in-flight next-tile prefetch overlapped behind Mte2Retire / final K-block MMA.
    bool have_prefetched = false;
    GmmTask cur_task{};
    uint32_t cur_job_idx = 0u;
    uint32_t tiles_executed = 0u;
    uint64_t idle_t0 = 0u;
    uint32_t idle_cause = 0u;
    uint32_t idle_backlog = 0u;
    bool seen_first_tile = false;

    auto classify_idle_cause = [&](uint32_t& out_backlog) __aicore__ -> uint32_t {
        const uint32_t diag = MemOps::load32(&hdr->idle_diag.value);
        const uint32_t rg1 = diag & 0xffu;
        const uint32_t rg2 = (diag >> 8u) & 0xffu;
        const uint32_t wx = (diag >> 16u) & 0xffu;
        const uint32_t de = (diag >> 24u) & 1u;
        const uint32_t w1_pending = (diag >> 25u) & 1u;
        const uint32_t w2_pending = (diag >> 26u) & 1u;
        out_backlog = diag & 0xffffu;
        const bool wait_w1 = (rg1 > 0u && w1_pending != 0u);
        const bool wait_w2 = (rg2 > 0u && w2_pending != 0u);
        if (wait_w1 && wait_w2) return 3u;  // kWaitW1AndW2
        if (wait_w1) return 1u;             // kWaitW1Ready
        if (wait_w2) return 2u;             // kWaitW2Ready
        if (wx > 0u || de == 0u) return 4u; // kWaitXReady
        return 5u;                          // kWaitTailDrain (or ActReady)
    };

    while (true) {
        if (MemOps::load32(&hdr->pool_shutdown.value) == 2u) break;
        if (!have_prefetched) {
            if (!try_claim_tile(cur_task, cur_job_idx, false)) {
                executor.flush_pending();
                sync_cursor(true);
                if constexpr (GmmExecutorTraceHook<TileExecutor>::kEnabled) {
                    if (seen_first_tile && idle_t0 == 0u) {
                        idle_t0 = GmmExecutorTraceHook<TileExecutor>::now(executor);
                        idle_cause = classify_idle_cause(idle_backlog);
                    }
                }
                const uint32_t shut = MemOps::load32(&hdr->pool_shutdown.value);
                if (shut != 0u) {
                    // Drain any last-published job before exiting
                    if (shut == 2u || !try_claim_tile(cur_task, cur_job_idx, false)) break;
                    have_prefetched = true;
                } else {
                    MemOps::backoff(known_tail == 0u ? 4u : 64u);
                    continue;
                }
            } else {
                have_prefetched = true;
            }
        }
        if constexpr (GmmExecutorTraceHook<TileExecutor>::kEnabled) {
            if (idle_t0 != 0u) {
                const uint64_t idle_t1 = GmmExecutorTraceHook<TileExecutor>::now(executor);
                if (idle_t1 >= idle_t0 + 500u) {
                    GmmExecutorTraceHook<TileExecutor>::record(
                        executor, idle_t0, idle_t1, 12u, idle_cause, idle_backlog, cur_task.expert);
                }
                idle_t0 = 0u;
            }
            seen_first_tile = true;
        }

        const GmmTask task = cur_task;
        const uint32_t job_idx = cur_job_idx;
        have_prefetched = false;

        GmmDoneRecord rec{};
        rec.slot = task.slot;
        rec.gen = task.gen;
        rec.layer = task.layer;
        rec.n_tile = task.n_tile;
        rec.err_code = static_cast<uint32_t>(ErrorCode::kOk);

        // Check local_stop every 4 tiles in steady state (pool_shutdown==2u is checked every tile
        // above, and ActReady spin / idle paths always check local_stop immediately).
        const bool check_stop = ((tiles_executed & 3u) == 0u);
        ++tiles_executed;
        const bool stopped = check_stop && (MemOps::load32(local_stop_sig) == cfg.epoch);
        if (!stopped) {
            GmmExecutorPrefetch<TileExecutor>::execute(
                executor, cfg, task, rec,
                [&]() __aicore__ -> bool {
                    return MemOps::load32(&hdr->pool_shutdown.value) == 2u ||
                           MemOps::load32(local_stop_sig) == cfg.epoch;
                },
                [&]() __aicore__ {
                    // Overlap next-tile GM claim + atomic with this tile's final K-block MTE2/MMA!
                    have_prefetched = try_claim_tile(cur_task, cur_job_idx, false);
                });
        } else {
            executor.flush_pending();
        }

        // If prefetch did not run (CPU mock) or missed before a newly published job arrived,
        // try once more before flushing PIPE_FIX so FixSync still overlaps whenever work is ready.
        if (!stopped && !have_prefetched && rec.err_code == static_cast<uint32_t>(ErrorCode::kOk)) {
            have_prefetched = try_claim_tile(cur_task, cur_job_idx, false);
        }
        complete_tile(rec, job_idx, have_prefetched);
    }

    executor.flush_pending();
    sync_cursor(true);
    if (MemOps::load32(&hdr->pool_shutdown.value) == 2u) {
        MemOps::barrier_ddr();
        MemOps::fetch_add32(&hdr->aborted_workers.value, 1u);
    }
}

}  // namespace deep_gemm::megamoe_pooled
