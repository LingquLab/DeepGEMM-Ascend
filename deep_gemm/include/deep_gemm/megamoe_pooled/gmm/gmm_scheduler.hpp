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

#include <cstdint>

#include <deep_gemm/megamoe_pooled/common.hpp>

namespace deep_gemm::megamoe_pooled {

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
    kSafeWeightDrop = 1u << 1,  // All prior blocks of (expert, layer) retired -> safe NOTALLOC_DROP on W1Pool/W2Pool
};

inline constexpr uint32_t kFlagGmmWeightDrop = 1u << 20;      // 1048576: zero-atomic retired-based tail NOTALLOC_DROP
inline constexpr uint32_t kFlagGmmWeightDropGate = 1u << 21;  // 2097152: prefer deferring last block of (e,layer) until prior blocks retire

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

// Worker-0 private shadow of each ring job (zero GM metadata re-reads on retirement).
struct GmmJobShadow {
    uint32_t slot;
    uint32_t gen;
    uint32_t layer;
    uint32_t num_tiles;
    uint32_t retired;
    uint32_t kind;
};

struct alignas(128) GmmPoolHeader {
    SignalSlot pool_shutdown;                    // 0 = active, 1 = normal exit, 2 = aborted
    SignalSlot job_tail;                         // Published monotonically by worker 0
    SignalSlot job_head;                         // Retired head published monotonically by worker 0
    SignalSlot worker_err_flag;                  // Non-zero when any worker recorded an error
    SignalSlot aborted_workers;                  // Count of peer workers drained on abort exit
    SignalSlot idle_diag;                        // Packed (rg1|rg2<<8|wx<<16|de<<24) for profiled idle cause
    SignalSlot worker_cursor[kMaxAICores];       // Lazy worker scan_head (for wraparound ABA guard)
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
    uint32_t total_sh_blocks_ = 0u;
    uint32_t sh_w1_dispatched_blocks_ = 0u;
    uint32_t sh_w2_dispatched_blocks_ = 0u;
    uint32_t sh_w2_retired_blocks_ = 0u;
    uint64_t wfree_published_mask_ = 0ull;
    bool external_dispatcher = false;
    // Compact on-stack bitmasks & slot cache (~1.0 KiB, zero alignas>8) eliminate O(B) / O(L*B)
    // GM scalar scans of blocks[0..B-1] on every GmmDispatcher::step() when B <= kFastMaskSlots.
    uint64_t wait_x_mask_[2] = {0ull, 0ull};
    uint64_t sh_g1_mask_[2] = {0ull, 0ull};
    uint64_t sh_g2_mask_[2] = {0ull, 0ull};
    uint64_t rt_g1_mask_[2] = {0ull, 0ull};
    uint64_t rt_g2_mask_[2] = {0ull, 0ull};
    uint64_t x1_prewarmed_mask_[2] = {0ull, 0ull};
    uint64_t w_ready_mask_[2] = {0ull, 0ull};
    uint32_t prewarm_ub_bank_ = 0u;
    uint32_t prewarm_cur_slot_ = kNone;
    uint32_t prewarm_cur_row_ = 0u;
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
        total_sh_blocks_ = (cfg.shape.num_shared_experts > 0u && cfg.shape.num_tokens > 0u)
            ? ((cfg.shape.num_tokens + kBlockM - 1u) / kBlockM) : 0u;
        sh_w1_dispatched_blocks_ = 0u;
        sh_w2_dispatched_blocks_ = 0u;
        sh_w2_retired_blocks_ = 0u;
        wfree_published_mask_ = 0ull;
        wait_x_mask_[0] = wait_x_mask_[1] = 0ull;
        sh_g1_mask_[0] = sh_g1_mask_[1] = 0ull;
        sh_g2_mask_[0] = sh_g2_mask_[1] = 0ull;
        rt_g1_mask_[0] = rt_g1_mask_[1] = 0ull;
        rt_g2_mask_[0] = rt_g2_mask_[1] = 0ull;
        x1_prewarmed_mask_[0] = x1_prewarmed_mask_[1] = 0ull;
        w_ready_mask_[0] = w_ready_mask_[1] = 0ull;
        prewarm_ub_bank_ = 0u;
        prewarm_cur_slot_ = kNone;
        prewarm_cur_row_ = 0u;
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
        if (total_sh_blocks_ == 0u) {
            publish_l2_window_free(2u);
        }
        hdr->gmm2_burst_active = 0u;
        hdr->unknown_experts = L;
        hdr->wait_x_count = 0u;
        hdr->ready_gmm1_count = 0u;
        hdr->ready_gmm2_count = 0u;
        hdr->step_iter = 0u;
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
        if (total_sh_blocks_ == 0u) {
            publish_l2_window_free(2u);
        }
        hdr->gmm2_burst_active = 0u;
        hdr->unknown_experts = L;
        hdr->wait_x_count = 0u;
        hdr->ready_gmm1_count = 0u;
        hdr->ready_gmm2_count = 0u;
        hdr->step_iter = 0u;

        const uint32_t total_sh = (cfg.shape.num_shared_experts > 0u && cfg.shape.num_tokens > 0u)
            ? ((cfg.shape.num_tokens + kBlockM - 1u) / kBlockM) : 0u;
        const uint32_t early_sh = (total_sh == 0u) ? 0u : (B >= total_sh ? total_sh : (B >= 2u ? B / 2u : 1u));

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
                const bool die_aff =
                    (cfg.reserved & (kFlagGmmBlockDieAffinity | kFlagGmmExpertDieAffinity)) != 0u;
                const uint32_t split_n = die_aff
                    ? (((s & 1u) == 0u) ? A_shared : 0u)
                    : ((A_shared + 1u) / 2u);
                GmmBlockJobMeta m{};
                m.slot = s; m.gen = 1u; m.b = d_b; m.expert = kNone;
                m.first = d_first; m.valid = d_valid;
                m.num_tiles = A_shared; m.split_n = split_n;
                m.layer = 1u; m.kind = static_cast<uint32_t>(BlockKind::kShared);
                const bool l2_win3 = (cfg.reserved & 131072u) != 0u;
                m.flags = (l2_win3 && total_sh > 0u && (sh_w1_dispatched_blocks_ + 1u >= total_sh))
                    ? static_cast<uint32_t>(GmmTaskFlags::kIsLastWeightReader) : 0u;
                m.allow_w0 = 1u;
                ++sh_w1_dispatched_blocks_;
                auto& job = hdr->jobs[idx];
                store_block_job_meta<MemOps>(&job, m);
                MemOps::store32(&job.claim_dom0.value, kGmmClaimDoneSentinel - split_n);
                MemOps::store32(&job.claim_dom1.value, kGmmClaimDoneSentinel - (A_shared - split_n));
                MemOps::store32(&job.done_tiles.value, 0u);
                hdr->job_shadow[idx].slot = s;
                hdr->job_shadow[idx].gen = 1u;
                hdr->job_shadow[idx].layer = 1u;
                hdr->job_shadow[idx].num_tiles = A_shared;
                hdr->job_shadow[idx].retired = 0u;
                hdr->job_shadow[idx].kind = static_cast<uint32_t>(BlockKind::kShared);
                hdr->job_tail_shadow = seq + 1u;
                ++hdr->active_jobs;
            }
            if (hdr->job_tail_shadow != start_tail) {
                MemOps::barrier_ddr();
                MemOps::store32(&hdr->job_tail.value, hdr->job_tail_shadow);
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

    // L2 3-expert sliding-window gate (--gmm-opt bit 17 = 131072):
    // publish w1_free[next_e] = w2_free[next_e] = 1 once the exiting expert retires its last GMM2 block.
    __aicore__ void publish_l2_window_free(uint32_t next_e) {
        if ((cfg.reserved & 131072u) == 0u || next_e >= L) return;
        if (next_e < 64u) {
            const uint64_t bit = 1ull << next_e;
            if ((wfree_published_mask_ & bit) != 0ull) return;
            wfree_published_mask_ |= bit;
        }
        MemOps::barrier_ddr();
        MemOps::store32(signal_ptr(cfg.workspace_base, cfg.regions.w1_free, next_e), 1u);
        MemOps::store32(signal_ptr(cfg.workspace_base, cfg.regions.w2_free, next_e), 1u);
    }

    // Retire completed block-layer jobs from [job_head_shadow .. job_tail_shadow).
    // Scans at most active_jobs (~8-16 entries, 10x fewer than per-tile polling).
    __aicore__ bool retire_completed_jobs() {
        bool progressed = false;
        const uint32_t head = hdr->job_head_shadow;
        const uint32_t tail = hdr->job_tail_shadow;
        for (uint32_t seq = head; seq < tail; ++seq) {
            const uint32_t idx = seq & kGmmJobRingMask;
            auto& sh = hdr->job_shadow[idx];
            if ((sh.retired & 1u) != 0u) continue;
            const uint32_t done = MemOps::load32(&hdr->jobs[idx].done_tiles.value);
            if (done < sh.num_tiles) continue;

            sh.retired |= 1u;
            if (hdr->active_jobs > 0u) --hdr->active_jobs;
            if (sh.kind == static_cast<uint32_t>(BlockKind::kRouted) && hdr->active_routed_jobs > 0u) {
                --hdr->active_routed_jobs;
            }
            progressed = true;

            if (hdr->aborted != 0u || sh.slot >= B) continue;
            auto& bt = blocks[sh.slot];
            if (bt.expected_gen != sh.gen) continue;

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
                    if (experts[bt.expert].count_known != 0u &&
                        experts[bt.expert].w2_retired_blocks >= experts[bt.expert].total_blocks) {
                        publish_l2_window_free(bt.expert + 3u);
                    }
                } else {
                    ++sh_w2_retired_blocks_;
                    if (sh_w2_retired_blocks_ >= total_sh_blocks_) {
                        publish_l2_window_free(2u);
                    }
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
                    if (experts[e].w2_retired_blocks >= cnt) {
                        publish_l2_window_free(e + 3u);
                    }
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
                            mask_clr(x1_prewarmed_mask_, s);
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
        for (uint32_t layer = 0u; layer < 2u; ++layer) {
            if (hdr->w_unknown[layer] == 0u) continue;
            const auto& ready_reg = (layer == 0u) ? cfg.regions.w1_ready : cfg.regions.w2_ready;
            for (uint32_t e = 0u; e < L; ++e) {
                if (hdr->w_ready_seen[layer][e] != 0u) continue;
                const uint32_t wr = MemOps::load32(signal_ptr(cfg.workspace_base, ready_reg, e));
                if (wr == 0u) continue;
                if (wr != 1u) {
                    trigger_abort(ErrorCode::kGenerationError, ObjectKind::kWeightSlot,
                                  layer * L + e, 1u, wr);
                    return progressed;
                }
                MemOps::barrier_ddr();
                hdr->w_ready_seen[layer][e] = 1u;
                if (e < 64u) w_ready_mask_[layer] |= (1ull << e);
                --hdr->w_unknown[layer];
                on_evt(layer == 0u ? 8u : 9u, e, 1u, e);
                progressed = true;
            }
        }
        return progressed;
    }

    __aicore__ bool advance_weight_pools() {
        return advance_weight_pools_traced([](uint32_t, uint32_t, uint32_t, uint32_t) __aicore__ {});
    }

    __aicore__ bool is_weight_ready_for_block(uint32_t layer_idx, uint32_t expert) const {
        if (expert < 64u) return (w_ready_mask_[layer_idx] & (1ull << expert)) != 0ull;
        return expert < L && hdr->w_ready_seen[layer_idx][expert] != 0u;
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

    // Wraparound ABA safety guard: zero cost when job_tail < kGmmJobRingCap (256 jobs = 128 blocks).
    __aicore__ bool can_push_job() const {
        const uint32_t tail = hdr->job_tail_shadow;
        if (tail - hdr->job_head_shadow >= kGmmJobRingCap) return false;
        if (tail < kGmmJobRingCap) return true;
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
    __aicore__ void count_unclaimed_jobs_pair(uint32_t& out_all, uint32_t& out_routed) {
        uint32_t all_cnt = 0u;
        uint32_t routed_cnt = 0u;
        const uint32_t head = hdr->job_head_shadow;
        const uint32_t tail = hdr->job_tail_shadow;
        for (uint32_t seq = head; seq < tail; ++seq) {
            const uint32_t idx = seq & kGmmJobRingMask;
            auto& sh = hdr->job_shadow[idx];
            if ((sh.retired & 3u) != 0u) continue;
            const auto* job = &hdr->jobs[idx];
            if (MemOps::load32(&job->claim_dom0.value) < kGmmClaimDoneSentinel ||
                MemOps::load32(&job->claim_dom1.value) < kGmmClaimDoneSentinel) {
                ++all_cnt;
                if (sh.kind == static_cast<uint32_t>(BlockKind::kRouted)) {
                    ++routed_cnt;
                }
            } else {
                sh.retired |= 2u;  // permanently claimed; skip on future steps
            }
        }
        out_all = all_cnt;
        out_routed = routed_cnt;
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
        if (hdr->num_workers <= 1u) {
            routed_queued = hdr->active_routed_jobs;
            unclaimed_all = hdr->active_jobs;
        } else {
            count_unclaimed_jobs_pair(unclaimed_all, routed_queued);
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
                    if ((cfg.reserved & kFlagGmmWeightDrop) != 0u) {
                        const uint32_t prev_retired = (layer == 1u) ? experts[bt.expert].w1_retired_blocks
                                                                    : experts[bt.expert].w2_retired_blocks;
                        if (prev_retired + 1u >= experts[bt.expert].total_blocks) {
                            task_flags |= static_cast<uint32_t>(GmmTaskFlags::kSafeWeightDrop);
                        }
                    }
                }
            } else if (!is_routed && (cfg.reserved & 131072u) != 0u && total_sh_blocks_ > 0u) {
                const uint32_t prev_sh = (layer == 1u) ? sh_w1_dispatched_blocks_ : sh_w2_dispatched_blocks_;
                if (prev_sh + 1u >= total_sh_blocks_) {
                    task_flags |= static_cast<uint32_t>(GmmTaskFlags::kIsLastWeightReader);
                }
            }
            const uint32_t seq = hdr->job_tail_shadow;
            const uint32_t idx = seq & kGmmJobRingMask;
            uint32_t split_n = (num_tiles + 1u) / 2u;
            if ((cfg.reserved & kFlagGmmExpertDieAffinity) != 0u) {
                const uint32_t die = is_routed ? (bt.expert & 1u) : (s & 1u);
                split_n = (die == 0u) ? num_tiles : 0u;
            } else if ((cfg.reserved & kFlagGmmBlockDieAffinity) != 0u) {
                split_n = ((s & 1u) == 0u) ? num_tiles : 0u;
            }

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

            hdr->job_shadow[idx].slot = s;
            hdr->job_shadow[idx].gen = bt.expected_gen;
            hdr->job_shadow[idx].layer = layer;
            hdr->job_shadow[idx].num_tiles = num_tiles;
            hdr->job_shadow[idx].retired = 0u;
            hdr->job_shadow[idx].kind = bt.kind;

            hdr->job_tail_shadow = seq + 1u;
            ++hdr->active_jobs;
            ++unclaimed_all;
            if (is_routed) {
                ++hdr->active_routed_jobs;
                ++routed_queued;
                if (layer == 1u) {
                    ++experts[bt.expert].w1_dispatched_blocks;
                } else {
                    ++experts[bt.expert].w2_dispatched_blocks;
                    ++routed_gmm2_dispatched_;
                }
            } else {
                if (layer == 1u) ++sh_w1_dispatched_blocks_;
                else ++sh_w2_dispatched_blocks_;
            }
            if (layer == 1u) {
                --hdr->ready_gmm1_count;
                bt.phase = static_cast<uint32_t>(BlockTrackPhase::kGmm1Inflight);
                if (is_routed) {
                    mask_clr(rt_g1_mask_, s);
                    mask_clr(x1_prewarmed_mask_, s);
                    if (prewarm_cur_slot_ == s) {
                        prewarm_cur_slot_ = kNone;
                        prewarm_cur_row_ = 0u;
                    }
                } else {
                    mask_clr(sh_g1_mask_, s);
                }
            } else {
                --hdr->ready_gmm2_count;
                bt.phase = static_cast<uint32_t>(BlockTrackPhase::kGmm2Inflight);
                if (is_routed) mask_clr(rt_g2_mask_, s);
                else mask_clr(sh_g2_mask_, s);
            }
            return true;
        };

        const bool fast_mask = (B <= kFastMaskSlots);

        // Priority 1: Shared GMM1 (always fills Dispatch cold start); Shared GMM2 also runs at P1
        // for single-worker (preserves unit test contract C) or when block slots are tight.
        const bool more_blocks_coming = !(hdr->d_end_seen != 0u && hdr->discovered_blocks == hdr->nblocks);
        const uint32_t occupied_slots_pre =
            hdr->wait_x_count + hdr->ready_gmm1_count + hdr->ready_gmm2_count + hdr->active_jobs;
        const bool slots_tight_pre = more_blocks_coming && (B <= occupied_slots_pre + 4u);
        const bool l2_window3 = (cfg.reserved & 131072u) != 0u;
        const bool shared_gmm2_p1 = (hdr->num_workers <= 1u) || slots_tight_pre || l2_window3;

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

        if (cfg.shape.num_shared_experts != 0u) {
            if (fast_mask) {
                if (mask_any(sh_g1_mask_)) {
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
                    if (bt.phase == static_cast<uint32_t>(BlockTrackPhase::kReadyGmm1)) {
                        if (!stage_block_job(s, 1u, A_shared, true)) break;
                    } else if (shared_gmm2_p1 && bt.phase == static_cast<uint32_t>(BlockTrackPhase::kReadyGmm2)) {
                        if (!try_stage_shared_gmm2(s)) break;
                    }
                }
            }
        }

        // Priority 2/3: Routed GMM1 & Routed GMM2 under bounded UNCLAIMED admission + watermark.
        // Multi-worker smooth-feed policy (default when cfg.reserved bit 8 == 0):
        //   - Tighter GMM1 unclaimed queue cap (3, or 2 with bit 10 = 1024) under external AIV
        //     dispatcher eliminates 50-86 us mid-run FIFO head-of-line blocking ahead of GMM2.
        //   - Early kickstart: first 2 Routed GMM2 blocks bypass watermark (wm=1) so Combine RDMA
        //     starts ~35 us earlier.
        //   - Tight tail drain (<= 4 GMM1 AND no full GMM2 wave ready) eliminates 82-128 us
        //     pre-tail GMM2 freeze and 15-18 block tail avalanche while hiding final SwiGLU.
        //   - Bit 8 (256): restore legacy <=8 tail drain + cap=min_wave+2 + no kickstart (A/B).
        //   - Bit 9 (512): fine-grain watermark_hi = 2 (instead of default 3).
        const bool smooth_gmm2 = (hdr->num_workers > 1u) && ((cfg.reserved & 256u) == 0u);
        const uint32_t wm_hi = (smooth_gmm2 && ((cfg.reserved & 512u) != 0u)) ? 2u : kGmm2WatermarkHi;
        const uint32_t min_wave_routed = (A_routed != 0u) ? ((hdr->num_workers + A_routed - 1u) / A_routed) : 1u;
        const uint32_t auto_routed_cap = (hdr->num_workers <= 1u) ? 1u : (min_wave_routed + 2u);
        const uint32_t routed_cap = (kRoutedActiveCapOverride != 0u) ? kRoutedActiveCapOverride : auto_routed_cap;
        const bool die_aff_en =
            (cfg.reserved & (kFlagGmmBlockDieAffinity | kFlagGmmExpertDieAffinity)) != 0u;
        const bool expert_die_en = (cfg.reserved & kFlagGmmExpertDieAffinity) != 0u;
        uint32_t gmm1_cap = routed_cap;
        if (smooth_gmm2 && kRoutedActiveCapOverride == 0u) {
            const uint32_t tight_cap = ((cfg.reserved & 1024u) != 0u) ? 2u : (die_aff_en ? 4u : 3u);
            const uint32_t target_cap = external_dispatcher ? tight_cap : min_wave_routed;
            gmm1_cap = (min_wave_routed < target_cap) ? min_wave_routed : target_cap;
        }

        const bool any_routed_ready = fast_mask
            ? (mask_any(rt_g1_mask_) || mask_any(rt_g2_mask_))
            : (hdr->ready_gmm1_count != 0u || hdr->ready_gmm2_count != 0u);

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

            const bool wdrop_gate_en =
                ((cfg.reserved & (kFlagGmmWeightDrop | kFlagGmmWeightDropGate)) ==
                 (kFlagGmmWeightDrop | kFlagGmmWeightDropGate)) &&
                (hdr->active_jobs > 0u);
            auto should_defer_last = [&](uint32_t e, uint32_t layer, bool defer_last) __aicore__ -> bool {
                if (!defer_last || e >= L) return false;
                if (experts[e].count_known == 0u || experts[e].total_blocks <= 1u) return false;
                const uint32_t disp = (layer == 1u) ? experts[e].w1_dispatched_blocks
                                                    : experts[e].w2_dispatched_blocks;
                const uint32_t ret = (layer == 1u) ? experts[e].w1_retired_blocks
                                                   : experts[e].w2_retired_blocks;
                return (disp + 1u >= experts[e].total_blocks) &&
                       (ret + 1u < experts[e].total_blocks);
            };

            auto publish_routed_gmm2 = [&](uint32_t& io_runnable, uint32_t min_reserve, bool defer_last) __aicore__ {
                if (hdr->ready_gmm2_count == 0u || io_runnable <= min_reserve) return;
                auto publish_one_gmm2_for_expert = [&](uint32_t e) __aicore__ -> bool {
                    if (e >= L || !is_weight_ready_for_block(1u, e)) return false;
                    if (should_defer_last(e, 2u, defer_last)) return false;
                    if (fast_mask) {
                        for (uint32_t w = 0u; w < 2u; ++w) {
                            uint64_t rem = rt_g2_mask_[w];
                            while (rem != 0ull) {
                                const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(rem));
                                rem &= (rem - 1ull);
                                const uint32_t s = (w << 6u) | bit;
                                if (slot_exp_[s] != e) continue;
                                if (slot_all_act_[s] != 0u) {
                                    if (!stage_block_job(s, 2u, O, true)) return false;
                                    if (io_runnable > 0u) --io_runnable;
                                    return true;
                                }
                                const uint32_t exp_g = slot_gen_[s];
                                const uint32_t a0 = MemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.act_ready,
                                                                              act_ready_flat_idx(s, 0u, Amax)));
                                if (a0 == exp_g) {
                                    const bool all_ok = external_dispatcher ? true : all_act_ready(s, exp_g, A_routed, 1u);
                                    if (all_ok) {
                                        slot_all_act_[s] = 1u;
                                        blocks[s].all_act_seen = 1u;
                                    }
                                    if (!stage_block_job(s, 2u, O, all_ok)) return false;
                                    if (io_runnable > 0u) --io_runnable;
                                    return true;
                                }
                            }
                        }
                        return false;
                    }
                    for (uint32_t s = 0u; s < B; ++s) {
                        auto& bt = blocks[s];
                        if (bt.kind != static_cast<uint32_t>(BlockKind::kRouted)) continue;
                        if (bt.phase != static_cast<uint32_t>(BlockTrackPhase::kReadyGmm2)) continue;
                        if (bt.expert != e) continue;
                        if (bt.all_act_seen != 0u) {
                            if (!stage_block_job(s, 2u, O, true)) return false;
                            if (io_runnable > 0u) --io_runnable;
                            return true;
                        }
                        const uint32_t a0 = MemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.act_ready,
                                                                      act_ready_flat_idx(s, 0u, Amax)));
                        if (a0 == bt.expected_gen) {
                            const bool all_ok = external_dispatcher ? true : all_act_ready(s, bt.expected_gen, A_routed, 1u);
                            if (all_ok) bt.all_act_seen = 1u;
                            if (!stage_block_job(s, 2u, O, all_ok)) return false;
                            if (io_runnable > 0u) --io_runnable;
                            return true;
                        }
                    }
                    return false;
                };
                if (expert_die_en) {
                    // Alternate even-expert (Die 0) and odd-expert (Die 1) blocks so both Dies stay fed.
                    while (routed_queued < routed_cap && io_runnable > min_reserve &&
                           hdr->ready_gmm2_count != 0u) {
                        bool any = false;
                        for (uint32_t dom = 0u; dom < 2u && routed_queued < routed_cap &&
                                                io_runnable > min_reserve; ++dom) {
                            for (uint32_t e = dom; e < L; e += 2u) {
                                if (publish_one_gmm2_for_expert(e)) {
                                    any = true;
                                    break;
                                }
                            }
                        }
                        if (!any) break;
                    }
                    return;
                }
                if (fast_mask) {
                    for (uint32_t e = 0u; e < L && mask_any(rt_g2_mask_) &&
                                          routed_queued < routed_cap &&
                                          io_runnable > min_reserve; ++e) {
                        if (!is_weight_ready_for_block(1u, e)) continue;
                        if (should_defer_last(e, 2u, defer_last)) continue;
                        for (uint32_t w = 0u; w < 2u && routed_queued < routed_cap &&
                                              io_runnable > min_reserve; ++w) {
                            uint64_t rem = rt_g2_mask_[w];
                            while (rem != 0ull && routed_queued < routed_cap && io_runnable > min_reserve) {
                                const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(rem));
                                rem &= (rem - 1ull);
                                const uint32_t s = (w << 6u) | bit;
                                if (slot_exp_[s] != e) continue;
                                if (should_defer_last(e, 2u, defer_last)) break;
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
                    if (should_defer_last(e, 2u, defer_last)) continue;
                    for (uint32_t s = 0u; s < B && hdr->ready_gmm2_count != 0u &&
                                          routed_queued < routed_cap &&
                                          io_runnable > min_reserve; ++s) {
                        auto& bt = blocks[s];
                        if (bt.kind != static_cast<uint32_t>(BlockKind::kRouted)) continue;
                        if (bt.phase != static_cast<uint32_t>(BlockTrackPhase::kReadyGmm2)) continue;
                        if (bt.expert != e) continue;
                        if (should_defer_last(e, 2u, defer_last)) break;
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

            auto publish_routed_gmm1_for_expert = [&](uint32_t e, uint32_t max_queued, bool defer_last) __aicore__ {
                if (e >= L || !is_weight_ready_for_block(0u, e)) return;
                if (should_defer_last(e, 1u, defer_last)) return;
                if (fast_mask) {
                    if (!mask_any(rt_g1_mask_)) return;
                    for (uint32_t w = 0u; w < 2u && routed_queued < max_queued; ++w) {
                        uint64_t rem = rt_g1_mask_[w];
                        while (rem != 0ull && routed_queued < max_queued) {
                            const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(rem));
                            rem &= (rem - 1ull);
                            const uint32_t s = (w << 6u) | bit;
                            if (slot_exp_[s] != e) continue;
                            if (should_defer_last(e, 1u, defer_last)) return;
                            if (!stage_block_job(s, 1u, A_routed, true)) return;
                        }
                    }
                    return;
                }
                for (uint32_t s = 0u; s < B && hdr->ready_gmm1_count != 0u &&
                                      routed_queued < max_queued; ++s) {
                    auto& bt = blocks[s];
                    if (bt.kind != static_cast<uint32_t>(BlockKind::kRouted)) continue;
                    if (bt.phase != static_cast<uint32_t>(BlockTrackPhase::kReadyGmm1)) continue;
                    if (bt.expert != e) continue;
                    if (should_defer_last(e, 1u, defer_last)) return;
                    if (!stage_block_job(s, 1u, A_routed, true)) return;
                }
            };

            auto publish_one_gmm1_for_expert = [&](uint32_t e, bool defer_last) __aicore__ -> bool {
                if (e >= L || !is_weight_ready_for_block(0u, e)) return false;
                if (should_defer_last(e, 1u, defer_last)) return false;
                if (fast_mask) {
                    if (!mask_any(rt_g1_mask_)) return false;
                    for (uint32_t w = 0u; w < 2u; ++w) {
                        uint64_t rem = rt_g1_mask_[w];
                        while (rem != 0ull) {
                            const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(rem));
                            rem &= (rem - 1ull);
                            const uint32_t s = (w << 6u) | bit;
                            if (slot_exp_[s] != e) continue;
                            return stage_block_job(s, 1u, A_routed, true);
                        }
                    }
                    return false;
                }
                for (uint32_t s = 0u; s < B; ++s) {
                    auto& bt = blocks[s];
                    if (bt.kind != static_cast<uint32_t>(BlockKind::kRouted)) continue;
                    if (bt.phase != static_cast<uint32_t>(BlockTrackPhase::kReadyGmm1)) continue;
                    if (bt.expert != e) continue;
                    return stage_block_job(s, 1u, A_routed, true);
                }
                return false;
            };

            auto publish_routed_gmm1_all = [&](uint32_t max_queued, bool defer_last) __aicore__ {
                if (expert_die_en) {
                    // Alternate even-expert (Die 0) and odd-expert (Die 1) blocks so both Dies stay fed.
                    while (hdr->ready_gmm1_count != 0u && routed_queued < max_queued) {
                        bool any = false;
                        for (uint32_t dom = 0u; dom < 2u && hdr->ready_gmm1_count != 0u &&
                                                routed_queued < max_queued; ++dom) {
                            for (uint32_t e = dom; e < L; e += 2u) {
                                if (publish_one_gmm1_for_expert(e, defer_last)) {
                                    any = true;
                                    break;
                                }
                            }
                        }
                        if (!any) break;
                    }
                    return;
                }
                for (uint32_t e = 0u; e < L && hdr->ready_gmm1_count != 0u &&
                                      routed_queued < max_queued; ++e) {
                    publish_routed_gmm1_for_expert(e, max_queued, defer_last);
                }
            };

            uint32_t runnable_gmm2 = probe_runnable_routed_gmm2();

            // 2a. Multi-worker tail GMM1 drain: finish the final <= 4 GMM1 blocks (~1 AIC wave)
            //     ahead of sub-watermark GMM2 so final SwiGLU (~15-20 us) hides behind the final
            //     GMM2 wave without freezing a ready GMM2 wave (legacy bit 8 restores <= 8).
            const bool multi_tail_drain =
                (hdr->num_workers > 1u && hdr->d_end_seen != 0u &&
                 hdr->ready_gmm1_count > 0u &&
                 (smooth_gmm2
                     ? (hdr->ready_gmm1_count <= 4u && hdr->gmm2_burst_active == 0u && runnable_gmm2 < wm_hi)
                     : (hdr->ready_gmm1_count <= 8u)));
            if (multi_tail_drain) {
                publish_routed_gmm1_all(routed_cap, wdrop_gate_en);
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
                    publish_routed_gmm2(runnable_gmm2, 0u, wdrop_gate_en);
                    if (runnable_gmm2 == 0u) {
                        hdr->gmm2_burst_active = 0u;
                    }
                }
            }

            // 2c. Default (or after GMM2 burst drains): publish Routed GMM1 in ascending expert order.
            if (hdr->gmm2_burst_active == 0u && hdr->ready_gmm1_count != 0u &&
                routed_queued < gmm1_cap) {
                publish_routed_gmm1_all(gmm1_cap, wdrop_gate_en);
            }

            // 2d. Fallback: if no more Routed GMM1 can fill gmm1_cap (waiting on Dispatch/W1 or tail),
            //     immediately publish any runnable Routed GMM2 to keep AICs 100% busy.
            if (runnable_gmm2 > 0u && routed_queued < routed_cap &&
                (routed_queued < gmm1_cap || hdr->ready_gmm1_count == 0u)) {
                publish_routed_gmm2(runnable_gmm2, 0u, wdrop_gate_en);
            }

            // 2e. Zero-bubble fallback for bit 21 last-block gate: if no non-deferred routed work
            //     is queued and active_jobs is low (<= 2), release deferred last blocks immediately
            //     so AICs never idle waiting for the final tile of an expert.
            if (wdrop_gate_en && routed_queued == 0u && hdr->active_jobs <= 2u) {
                if (runnable_gmm2 > 0u) {
                    publish_routed_gmm2(runnable_gmm2, 0u, false);
                }
                if (hdr->ready_gmm1_count != 0u && routed_queued < gmm1_cap) {
                    publish_routed_gmm1_all(gmm1_cap, false);
                }
            }
        }

        // Priority 4 (multi-worker): Routed-first Shared GMM2 full-wave fill-in + tail wave packing.
        //   - During startup/mid-run: launches up to 1 full AIC wave (ceil(num_workers/O) = 4 blocks)
        //     whenever no Routed work is queued (routed_queued == 0).
        //   - At tail (DEnd seen && all GMM1 blocks already dispatched): immediately packs ready
        //     SharedGMM2 blocks into underfilled Routed GMM2 waves (unclaimed_all < shared_gmm2_wave)
        //     so all 32 AICs stay saturated and zero SharedGMM2 blocks spill out past the final Routed block.
        const bool any_sh_g2 = fast_mask ? mask_any(sh_g2_mask_) : (hdr->ready_gmm2_count != 0u);
        if (cfg.shape.num_shared_experts != 0u && !shared_gmm2_p1 && any_sh_g2) {
            bool all_routed_gmm2_dispatched = (hdr->unknown_experts == 0u);
            if (all_routed_gmm2_dispatched) {
                for (uint32_t e = 0u; e < L; ++e) {
                    if (experts[e].w2_dispatched_blocks < experts[e].total_blocks) {
                        all_routed_gmm2_dispatched = false;
                        break;
                    }
                }
            }
            const uint32_t shared_gmm2_wave = (O != 0u) ? ((hdr->num_workers + O - 1u) / O) : 1u;
            const uint32_t shared_cap = all_routed_gmm2_dispatched ? B : shared_gmm2_wave;
            const bool tail_fill_shared =
                (hdr->d_end_seen != 0u && hdr->discovered_blocks == hdr->nblocks &&
                 hdr->wait_x_count == 0u && hdr->ready_gmm1_count == 0u &&
                 unclaimed_all < shared_gmm2_wave);
            if (all_routed_gmm2_dispatched || tail_fill_shared ||
                (routed_queued == 0u && unclaimed_all < shared_cap)) {
                if (fast_mask) {
                    bool ok = true;
                    for (uint32_t w = 0u; w < 2u && ok &&
                                          (all_routed_gmm2_dispatched || unclaimed_all < shared_cap); ++w) {
                        uint64_t rem = sh_g2_mask_[w];
                        while (rem != 0ull && (all_routed_gmm2_dispatched || unclaimed_all < shared_cap)) {
                            const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(rem));
                            rem &= (rem - 1ull);
                            if (!try_stage_shared_gmm2((w << 6u) | bit)) {
                                ok = false;
                                break;
                            }
                        }
                    }
                } else {
                    for (uint32_t s = 0u; s < B && hdr->ready_gmm2_count != 0u &&
                                          (all_routed_gmm2_dispatched || unclaimed_all < shared_cap); ++s) {
                        auto& bt = blocks[s];
                        if (bt.kind != static_cast<uint32_t>(BlockKind::kShared)) continue;
                        if (bt.phase != static_cast<uint32_t>(BlockTrackPhase::kReadyGmm2)) continue;
                        if (!try_stage_shared_gmm2(s)) break;
                    }
                }
            }
        }

        if (hdr->job_tail_shadow != start_tail) {
            MemOps::barrier_ddr();
            MemOps::store32(&hdr->job_tail.value, hdr->job_tail_shadow);
            return true;
        }
        return false;
    }

    __aicore__ bool all_experts_released() const {
        return hdr->w_unknown[0] == 0u && hdr->w_unknown[1] == 0u;
    }

    // Non-blocking L2 pre-warm (--gmm-opt bit 23 = kFlagGmmZeroCopyPrewarm):
    // Keeps up to 4 upcoming routed GMM1 blocks (~2.5 MiB) freshly pulled from HBM into shared L2
    // via the dedicated dispatcher AIV's idle PIPE_MTE2, strictly in execution order.
    // Issues at most 1 MTE2 chunk (~60 KiB) per step() so PIPE_MTE2 FIFO never stalls PIPE_S!
    __aicore__ void prewarm_upcoming_x1() {
        if constexpr (requires { MemOps::prewarm_x1_chunk(cfg, 0u, 0u, prewarm_cur_row_, prewarm_ub_bank_); }) {
            if (!external_dispatcher || ((cfg.reserved & kFlagGmmZeroCopyPrewarm) == 0u)) return;
            if (B > kFastMaskSlots) return;

            if (prewarm_cur_slot_ != kNone) {
                const uint32_t s = prewarm_cur_slot_;
                if (blocks[s].phase != static_cast<uint32_t>(BlockTrackPhase::kReadyGmm1)) {
                    prewarm_cur_slot_ = kNone;
                    prewarm_cur_row_ = 0u;
                } else {
                    if (MemOps::prewarm_x1_chunk(cfg, s, blocks[s].valid, prewarm_cur_row_, prewarm_ub_bank_)) {
                        mask_set(x1_prewarmed_mask_, s);
                        prewarm_cur_slot_ = kNone;
                        prewarm_cur_row_ = 0u;
                    }
                    return;
                }
            }

            if (!mask_any(rt_g1_mask_)) return;

            constexpr uint32_t kPrewarmLookahead = 4u;
            const uint32_t ready_prewarmed =
                static_cast<uint32_t>(__builtin_popcountll(rt_g1_mask_[0] & x1_prewarmed_mask_[0])) +
                static_cast<uint32_t>(__builtin_popcountll(rt_g1_mask_[1] & x1_prewarmed_mask_[1]));
            if (ready_prewarmed >= kPrewarmLookahead) return;

            const uint64_t cand[2] = {
                rt_g1_mask_[0] & ~x1_prewarmed_mask_[0],
                rt_g1_mask_[1] & ~x1_prewarmed_mask_[1]
            };
            if ((cand[0] | cand[1]) == 0ull) return;

            uint32_t pick_s = kNone;
            for (uint32_t pass = 0u; pass < 2u && pick_s == kNone; ++pass) {
                for (uint32_t e = 0u; e < L && pick_s == kNone; ++e) {
                    if (pass == 0u && !is_weight_ready_for_block(0u, e)) continue;
                    for (uint32_t w = 0u; w < 2u && pick_s == kNone; ++w) {
                        uint64_t rem = cand[w];
                        while (rem != 0ull) {
                            const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(rem));
                            rem &= (rem - 1ull);
                            const uint32_t s = (w << 6u) | bit;
                            if (slot_exp_[s] == e) {
                                pick_s = s;
                                break;
                            }
                        }
                    }
                }
            }
            if (pick_s == kNone) return;

            prewarm_cur_slot_ = pick_s;
            prewarm_cur_row_ = 0u;
            if (MemOps::prewarm_x1_chunk(cfg, pick_s, blocks[pick_s].valid, prewarm_cur_row_, prewarm_ub_bank_)) {
                mask_set(x1_prewarmed_mask_, pick_s);
                prewarm_cur_slot_ = kNone;
                prewarm_cur_row_ = 0u;
            }
        }
    }

    template <typename OnWeightEvt>
    __aicore__ bool step_traced(bool& out_progressed, bool force_full_abort_scan, OnWeightEvt&& on_evt) {
        if (hdr->initialized == 0u) init();
        ++hdr->step_iter;
        const uint32_t target_aborted =
            external_dispatcher ? hdr->num_workers : (hdr->num_workers > 0u ? hdr->num_workers - 1u : 0u);
        bool progressed = retire_completed_jobs();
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
        prewarm_upcoming_x1();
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
// alongside PIPE_FIX completion without altering the 4-argument CPU test executor contract.
template <typename TileExecutor, typename = void>
struct GmmExecutorDeferredDone {
    __aicore__ static inline bool try_attach_atomic(TileExecutor&, __gm__ uint32_t*) {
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
};

// -----------------------------------------------------------------------------
// Generic decentralized G-pool worker loop (shared by Ascend A5 AIC & Host CPU)
// -----------------------------------------------------------------------------

// Dedicated external (AIV) GMM dispatcher loop: frees all N_G AIC cores for 100% Cube compute
// while preserving dev's Shared-First fast-start, frontier PlanReady probe, unclaimed admission,
// tail<=8 drain, and Routed-first SharedGMM2 fill-in.
template <typename MemOps>
__aicore__ inline void run_gmm_dispatcher_worker(
    const RunConfig& cfg, bool publish_idle_diag = false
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

template <typename MemOps, typename TileExecutor>
__aicore__ inline void run_gmm_worker(
    const RunConfig& cfg, uint32_t worker_id, TileExecutor& executor,
    bool external_dispatcher = false
) {
    auto* hdr = gmm_header_ptr(cfg);
    auto* const local_stop_sig = signal_ptr(cfg.workspace_base, cfg.regions.local_stop, 0u);
    const uint32_t ng = cfg.pool_map.pool_size[static_cast<uint32_t>(PoolId::kG)];

    // Resolve this worker's Locality Domain [0, 1] directly from PoolMap (zero GM traffic)
    uint32_t my_dom = 0u;
    for (uint32_t phys = 0u; phys < kMaxAICores; ++phys) {
        if (cfg.pool_map.aic_pool[phys] == static_cast<uint32_t>(PoolId::kG) &&
            cfg.pool_map.aic_local_id[phys] == worker_id) {
            my_dom = phys / kNumAICoresPerDomain;
            break;
        }
    }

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

        auto try_job_dom = [&](uint32_t seq, uint32_t d) __aicore__ -> bool {
            const uint32_t idx = seq & kGmmJobRingMask;
            auto* job = &hdr->jobs[idx];
            __gm__ uint32_t* claim_ptr = (d == 0u) ? &job->claim_dom0.value : &job->claim_dom1.value;
            if (MemOps::load32(claim_ptr) >= kGmmClaimDoneSentinel) return false;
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
                out_task.flags = m.flags;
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
                out_task.flags = m.flags;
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
                    if (try_job_dom(seq, my_dom)) return true;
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
            if (try_job_dom(seq, other_dom)) return true;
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
