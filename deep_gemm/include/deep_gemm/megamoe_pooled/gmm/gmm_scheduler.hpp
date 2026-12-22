#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// MegaMoE v2 GMM pool decentralized lock-free Block-Job Ring scheduler and state machine.
//
// Design (aligned with MM-001..MM-017 and P0+P1 Ascend A5 performance optimization):
//   - Two-level decentralized dispatch eliminates single-core SPSC serialization:
//       * Worker 0 manages block-level lifecycle (PlanReady/XReady/ExpertBlockCount/DEnd,
//         3+3 weight pool WReady/WFree lockstep, GDone, GEnd, first-error publication) and
//         publishes coarse GmmBlockJob entries (~10x fewer GM writes than per-tile SPSC).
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
//     Worker 0 enters a contiguous GMM2 burst (feeding Combine early with full W2 L2 reuse)
//     until the ready batch drains; an expert-closing guard finishes any active W1 expert
//     within kGmm1FinishGuard blocks of completion so W1Free releases without stalling Pool W.
#ifndef MEGAMOE_POOLED_GMM2_WATERMARK_HI
#define MEGAMOE_POOLED_GMM2_WATERMARK_HI 3u
#endif
#ifndef MEGAMOE_POOLED_GMM1_FINISH_GUARD
#define MEGAMOE_POOLED_GMM1_FINISH_GUARD 2u
#endif
#ifndef MEGAMOE_POOLED_ROUTED_ACTIVE_CAP
#define MEGAMOE_POOLED_ROUTED_ACTIVE_CAP 0u
#endif
#ifndef MEGAMOE_POOLED_STATIC_CHUNK_BLOCKS
#define MEGAMOE_POOLED_STATIC_CHUNK_BLOCKS 8u
#endif

inline constexpr uint32_t kGmm2WatermarkHi = MEGAMOE_POOLED_GMM2_WATERMARK_HI;
inline constexpr uint32_t kGmm1FinishGuard = MEGAMOE_POOLED_GMM1_FINISH_GUARD;
inline constexpr uint32_t kRoutedActiveCapOverride = MEGAMOE_POOLED_ROUTED_ACTIVE_CAP;
inline constexpr uint32_t kStaticGmmChunkBlocks = MEGAMOE_POOLED_STATIC_CHUNK_BLOCKS;
static_assert(kGmm2WatermarkHi >= 1u);
static_assert(kStaticGmmChunkBlocks >= 1u);

enum class GmmTaskFlags : uint32_t {
    kNone = 0u,
    kIsLastWeightReader = 1u << 0,
};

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
    uint32_t cur_expert[2][kWeightPoolSlots];
    uint32_t slot_ready_seen[2][kWeightPoolSlots];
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
    GmmJobShadow job_shadow[kGmmJobRingCap];
};

// Centerless static deterministic GMM pool header (reuses g_private when static mode is active).
struct alignas(128) GmmStaticPoolHeader {
    SignalSlot pool_shutdown;                    // 0 = active, 2 = aborted
    SignalSlot checkout_count;                   // Count of workers finished cleanly
    SignalSlot aborted_workers;                  // Count of workers drained on abort
    SignalSlot worker_err_flag;                  // Non-zero when any worker recorded an error
    GmmWorkerErrorSlot worker_err[kMaxAICores];  // Error details (fault path only)
};

__aicore__ constexpr uint64_t gmm_static_private_bytes(uint32_t num_block_slots, uint32_t num_local_experts) {
    const uint64_t hdr = aligned(static_cast<uint64_t>(sizeof(GmmStaticPoolHeader)), kRegionAlignBytes);
    const uint64_t zd = aligned(static_cast<uint64_t>(num_block_slots) * sizeof(SignalSlot), kRegionAlignBytes);
    const uint64_t wd = aligned(static_cast<uint64_t>(num_local_experts) * sizeof(SignalSlot), kRegionAlignBytes);
    return hdr + zd + 2u * wd;
}

__aicore__ inline __gm__ GmmStaticPoolHeader* gmm_static_header_ptr(const RunConfig& cfg) {
    return region_ptr<GmmStaticPoolHeader>(cfg.workspace_base, cfg.regions.g_private, 0u);
}

__aicore__ inline __gm__ SignalSlot* gmm_static_z_done_ptr(const RunConfig& cfg) {
    const uint64_t hdr = aligned(static_cast<uint64_t>(sizeof(GmmStaticPoolHeader)), kRegionAlignBytes);
    return region_ptr<SignalSlot>(cfg.workspace_base, cfg.regions.g_private, hdr);
}

__aicore__ inline __gm__ SignalSlot* gmm_static_w1_done_ptr(const RunConfig& cfg) {
    const uint64_t hdr = aligned(static_cast<uint64_t>(sizeof(GmmStaticPoolHeader)), kRegionAlignBytes);
    const uint64_t zd = aligned(static_cast<uint64_t>(cfg.shape.num_block_slots) * sizeof(SignalSlot), kRegionAlignBytes);
    return region_ptr<SignalSlot>(cfg.workspace_base, cfg.regions.g_private, hdr + zd);
}

__aicore__ inline __gm__ SignalSlot* gmm_static_w2_done_ptr(const RunConfig& cfg) {
    const uint64_t hdr = aligned(static_cast<uint64_t>(sizeof(GmmStaticPoolHeader)), kRegionAlignBytes);
    const uint64_t zd = aligned(static_cast<uint64_t>(cfg.shape.num_block_slots) * sizeof(SignalSlot), kRegionAlignBytes);
    const uint64_t wd = aligned(static_cast<uint64_t>(cfg.shape.local_experts()) * sizeof(SignalSlot), kRegionAlignBytes);
    return region_ptr<SignalSlot>(cfg.workspace_base, cfg.regions.g_private, hdr + zd + wd);
}

// Required bytes for RegionTable::g_private given (B, L) (covers both dynamic & static GMM modes)
__aicore__ constexpr uint64_t gmm_private_bytes(uint32_t num_block_slots, uint32_t num_local_experts) {
    const uint64_t hdr = aligned(static_cast<uint64_t>(sizeof(GmmPoolHeader)), kRegionAlignBytes);
    const uint64_t blk = aligned(static_cast<uint64_t>(num_block_slots) * sizeof(BlockTrack), kRegionAlignBytes);
    const uint64_t exp = aligned(static_cast<uint64_t>(num_local_experts) * sizeof(ExpertTrack), kRegionAlignBytes);
    const uint64_t dyn_bytes = hdr + blk + exp;
    const uint64_t st_bytes = gmm_static_private_bytes(num_block_slots, num_local_experts);
    return dyn_bytes > st_bytes ? dyn_bytes : st_bytes;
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
    uint32_t plan_scan_cursor = 0u;
    uint32_t abort_scan_cursor = 0u;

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
            for (uint32_t slot = 0u; slot < kWeightPoolSlots; ++slot) {
                hdr->cur_expert[layer][slot] = slot;
                hdr->slot_ready_seen[layer][slot] = 0u;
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

    // Retire completed block-layer jobs from [job_head_shadow .. job_tail_shadow).
    // Scans at most active_jobs (~8-16 entries, 10x fewer than per-tile polling).
    __aicore__ bool retire_completed_jobs() {
        bool progressed = false;
        const uint32_t head = hdr->job_head_shadow;
        const uint32_t tail = hdr->job_tail_shadow;
        for (uint32_t seq = head; seq < tail; ++seq) {
            const uint32_t idx = seq & kGmmJobRingMask;
            auto& sh = hdr->job_shadow[idx];
            if (sh.retired != 0u) continue;
            const uint32_t done = MemOps::load32(&hdr->jobs[idx].done_tiles.value);
            if (done < sh.num_tiles) continue;

            sh.retired = 1u;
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
                }
                bt.all_act_seen = 0u;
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
                ++bt.expected_gen;
                bt.all_act_seen = 0u;
                bt.phase = static_cast<uint32_t>(BlockTrackPhase::kFree);
            }
        }
        uint32_t new_head = head;
        while (new_head < tail && hdr->job_shadow[new_head & kGmmJobRingMask].retired != 0u) {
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
        // 1. Bounded O(1) sliding window over kFree slots (at most 8 PlanReady uncached DDR loads/step)
        //    so B=76 on 64P never costs ~15 us per AIC 0 iteration probing empty future slots.
        if (need_plan_poll && B > 0u) {
            uint32_t free_probed = 0u;
            uint32_t cur = plan_scan_cursor;
            for (uint32_t checked = 0u; checked < B && free_probed < 8u; ++checked) {
                const uint32_t s = cur;
                cur = (cur + 1u < B) ? (cur + 1u) : 0u;
                auto& bt = blocks[s];
                if (bt.phase != static_cast<uint32_t>(BlockTrackPhase::kFree)) continue;
                ++free_probed;
                const uint32_t exp_g = bt.expected_gen;
                const uint32_t pr = MemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.plan_ready, s));
                if (pr == 0u || pr + 1u == exp_g) continue;
                if (pr != exp_g) {
                    trigger_abort(ErrorCode::kGenerationError, ObjectKind::kLogicalBlock, s, exp_g, pr);
                    return progressed;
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
                    return progressed;
                }
                if (d_b != expected_b) {
                    trigger_abort(ErrorCode::kInvalidParamOrRoute, ObjectKind::kLogicalBlock, s, expected_b, d_b);
                    return progressed;
                }
                if (d_valid == 0u || d_valid > kBlockM || d_kind > 1u) {
                    trigger_abort(ErrorCode::kInvalidParamOrRoute, ObjectKind::kLogicalBlock, d_b, kBlockM, d_valid);
                    return progressed;
                }
                if (d_kind == static_cast<uint32_t>(BlockKind::kShared)) {
                    if (cfg.shape.num_shared_experts == 0u || d_expert != kNone ||
                        d_first > cfg.shape.num_tokens || d_valid > cfg.shape.num_tokens - d_first) {
                        trigger_abort(ErrorCode::kInvalidParamOrRoute, ObjectKind::kLogicalBlock, d_b,
                                      cfg.shape.num_tokens, d_first + d_valid);
                        return progressed;
                    }
                } else {
                    if (d_expert >= L) {
                        trigger_abort(ErrorCode::kInvalidParamOrRoute, ObjectKind::kLogicalBlock, d_b, L, d_expert);
                        return progressed;
                    }
                    ++experts[d_expert].discovered_blocks;
                    if (experts[d_expert].count_known != 0u &&
                        experts[d_expert].discovered_blocks > experts[d_expert].total_blocks) {
                        trigger_abort(ErrorCode::kInvalidParamOrRoute, ObjectKind::kLogicalBlock, d_b,
                                      experts[d_expert].total_blocks, experts[d_expert].discovered_blocks);
                        return progressed;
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
                ++hdr->wait_x_count;
                ++hdr->discovered_blocks;
                progressed = true;
                if (hdr->d_end_seen != 0u && hdr->discovered_blocks > hdr->nblocks) {
                    trigger_abort(ErrorCode::kInvalidParamOrRoute, ObjectKind::kLogicalBlock, d_b,
                                  hdr->nblocks, hdr->discovered_blocks);
                    return progressed;
                }
            }
            plan_scan_cursor = cur;
        }

        // 2. Check XReady only for slots currently in kWaitX (zero DDR loads for all other slots).
        if (hdr->wait_x_count != 0u) {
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
            const auto& ready_reg = (layer == 0u) ? cfg.regions.w1_ready : cfg.regions.w2_ready;
            const auto& free_reg = (layer == 0u) ? cfg.regions.w1_free : cfg.regions.w2_free;
            for (uint32_t slot = 0u; slot < kWeightPoolSlots; ++slot) {
                while (hdr->cur_expert[layer][slot] < L) {
                    const uint32_t e = hdr->cur_expert[layer][slot];
                    const uint32_t round = weight_round_for_expert(e);

                    if (hdr->slot_ready_seen[layer][slot] == 0u) {
                        const uint32_t wr = MemOps::load32(signal_ptr(cfg.workspace_base, ready_reg, slot));
                        if (wr == 0u || wr + 1u == round) break;
                        if (wr != round) {
                            trigger_abort(ErrorCode::kGenerationError, ObjectKind::kWeightSlot,
                                          layer * kWeightPoolSlots + slot, round, wr);
                            return progressed;
                        }
                        MemOps::barrier_ddr();
                        hdr->slot_ready_seen[layer][slot] = 1u;
                        on_evt(layer == 0u ? 8u : 9u, slot, round, e);
                        progressed = true;
                    }

                    if (experts[e].count_known == 0u) break;
                    const uint32_t retired = (layer == 0u) ? experts[e].w1_retired_blocks
                                                           : experts[e].w2_retired_blocks;
                    if (retired < experts[e].total_blocks) break;

                    MemOps::barrier_ddr();
                    MemOps::store32(signal_ptr(cfg.workspace_base, free_reg, slot), round);
                    on_evt(layer == 0u ? 10u : 11u, slot, round, e);
                    hdr->cur_expert[layer][slot] = e + kWeightPoolSlots;
                    hdr->slot_ready_seen[layer][slot] = 0u;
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
        const uint32_t slot = weight_slot_for_expert(expert);
        return hdr->cur_expert[layer_idx][slot] == expert && hdr->slot_ready_seen[layer_idx][slot] != 0u;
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

    // Publish ready block-layer jobs into the single FIFO ring with ONE batched DSB_DDR + job_tail store:
    //   - Priority 1: Shared GMM1 & Shared GMM2 (unchanged from d8fe77f, fills Dispatch startup)
    //   - Priority 2/3: Routed GMM1 & GMM2 under bounded admission (`routed_cap`), ascending-expert
    //     locality, expert-closing W1Free guard, and hysteresis watermark (kGmm2WatermarkHi).
    __aicore__ bool publish_ready_jobs() {
        if (hdr->ready_gmm1_count == 0u && hdr->ready_gmm2_count == 0u) return false;
        const uint32_t Amax = cfg.shape.a_max();
        const uint32_t start_tail = hdr->job_tail_shadow;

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
                }
            }
            const uint32_t seq = hdr->job_tail_shadow;
            const uint32_t idx = seq & kGmmJobRingMask;
            const uint32_t split_n = (num_tiles + 1u) / 2u;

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
            if (is_routed) {
                ++hdr->active_routed_jobs;
                if (layer == 1u) {
                    ++experts[bt.expert].w1_dispatched_blocks;
                } else {
                    ++experts[bt.expert].w2_dispatched_blocks;
                }
            }
            if (layer == 1u) {
                --hdr->ready_gmm1_count;
                bt.phase = static_cast<uint32_t>(BlockTrackPhase::kGmm1Inflight);
            } else {
                --hdr->ready_gmm2_count;
                bt.phase = static_cast<uint32_t>(BlockTrackPhase::kGmm2Inflight);
            }
            return true;
        };

        // Priority 1: Shared GMM1 & Shared GMM2 (reverted to original unbounded scheduling)
        if (cfg.shape.num_shared_experts != 0u) {
            for (uint32_t s = 0u; s < B; ++s) {
                auto& bt = blocks[s];
                if (bt.kind != static_cast<uint32_t>(BlockKind::kShared)) continue;
                if (bt.phase == static_cast<uint32_t>(BlockTrackPhase::kReadyGmm1)) {
                    if (!stage_block_job(s, 1u, A_shared, true)) break;
                } else if (bt.phase == static_cast<uint32_t>(BlockTrackPhase::kReadyGmm2)) {
                    if (bt.all_act_seen != 0u) {
                        if (!stage_block_job(s, 2u, O, true)) break;
                    } else {
                        const uint32_t a0 = MemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.act_ready,
                                                                      act_ready_flat_idx(s, 0u, Amax)));
                        if (a0 == bt.expected_gen) {
                            const bool all_ok = all_act_ready(s, bt.expected_gen, A_shared, 1u);
                            if (all_ok) bt.all_act_seen = 1u;
                            if (!stage_block_job(s, 2u, O, all_ok)) break;
                        }
                    }
                }
            }
        }

        // Priority 2/3: Routed GMM1 & Routed GMM2 under bounded admission window + watermark.
        const uint32_t min_wave_routed = (A_routed != 0u) ? ((hdr->num_workers + A_routed - 1u) / A_routed) : 1u;
        const uint32_t auto_routed_cap = (hdr->num_workers <= 1u) ? 1u : (min_wave_routed + 3u);
        const uint32_t routed_cap = (kRoutedActiveCapOverride != 0u) ? kRoutedActiveCapOverride : auto_routed_cap;

        if (hdr->active_routed_jobs < routed_cap &&
            (hdr->ready_gmm1_count != 0u || hdr->ready_gmm2_count != 0u)) {
            auto sorted_active_experts = [&](uint32_t layer_idx, uint32_t (&ord)[kWeightPoolSlots]) __aicore__ {
                for (uint32_t i = 0u; i < kWeightPoolSlots; ++i) {
                    ord[i] = hdr->cur_expert[layer_idx][i];
                }
                for (uint32_t i = 0u; i < kWeightPoolSlots; ++i) {
                    for (uint32_t j = i + 1u; j < kWeightPoolSlots; ++j) {
                        if (ord[j] < ord[i]) {
                            const uint32_t tmp = ord[i];
                            ord[i] = ord[j];
                            ord[j] = tmp;
                        }
                    }
                }
            };

            uint32_t exp1_ord[kWeightPoolSlots];
            uint32_t exp2_ord[kWeightPoolSlots];
            sorted_active_experts(0u, exp1_ord);
            sorted_active_experts(1u, exp2_ord);

            auto probe_runnable_routed_gmm2 = [&]() __aicore__ -> uint32_t {
                if (hdr->ready_gmm2_count == 0u) return 0u;
                uint32_t cnt = 0u;
                for (uint32_t s = 0u; s < B; ++s) {
                    auto& bt = blocks[s];
                    if (bt.kind != static_cast<uint32_t>(BlockKind::kRouted)) continue;
                    if (bt.phase != static_cast<uint32_t>(BlockTrackPhase::kReadyGmm2)) continue;
                    if (!is_weight_ready_for_block(1u, bt.expert)) continue;
                    if (bt.all_act_seen != 0u) {
                        ++cnt;
                    } else if (MemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.act_ready,
                                                         act_ready_flat_idx(s, 0u, Amax))) == bt.expected_gen) {
                        ++cnt;
                    }
                }
                return cnt;
            };

            auto publish_routed_gmm2 = [&](uint32_t& io_runnable) __aicore__ {
                if (hdr->ready_gmm2_count == 0u || io_runnable == 0u) return;
                for (uint32_t k = 0u; k < kWeightPoolSlots && hdr->ready_gmm2_count != 0u &&
                                      hdr->active_routed_jobs < routed_cap; ++k) {
                    const uint32_t e = exp2_ord[k];
                    if (e >= L || !is_weight_ready_for_block(1u, e)) continue;
                    for (uint32_t s = 0u; s < B && hdr->ready_gmm2_count != 0u &&
                                          hdr->active_routed_jobs < routed_cap; ++s) {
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
                                const bool all_ok = all_act_ready(s, bt.expected_gen, A_routed, 1u);
                                if (all_ok) bt.all_act_seen = 1u;
                                if (!stage_block_job(s, 2u, O, all_ok)) return;
                                if (io_runnable > 0u) --io_runnable;
                            }
                        }
                    }
                }
            };

            auto publish_routed_gmm1_for_expert = [&](uint32_t e) __aicore__ {
                if (e >= L || !is_weight_ready_for_block(0u, e)) return;
                for (uint32_t s = 0u; s < B && hdr->ready_gmm1_count != 0u &&
                                      hdr->active_routed_jobs < routed_cap; ++s) {
                    auto& bt = blocks[s];
                    if (bt.kind != static_cast<uint32_t>(BlockKind::kRouted)) continue;
                    if (bt.phase != static_cast<uint32_t>(BlockTrackPhase::kReadyGmm1)) continue;
                    if (bt.expert != e) continue;
                    if (!stage_block_job(s, 1u, A_routed, true)) return;
                }
            };

            // 2a. Expert-closing W1Free guard: finish any started W1 expert within kGmm1FinishGuard
            //     blocks of completion so W1Free releases promptly and Pool W overlaps next-round W1.
            if (hdr->ready_gmm1_count != 0u && kGmm1FinishGuard > 0u) {
                for (uint32_t k = 0u; k < kWeightPoolSlots && hdr->active_routed_jobs < routed_cap; ++k) {
                    const uint32_t e = exp1_ord[k];
                    if (e >= L || !is_weight_ready_for_block(0u, e)) continue;
                    if (experts[e].count_known == 0u || experts[e].w1_dispatched_blocks == 0u) continue;
                    if (experts[e].w1_dispatched_blocks < experts[e].total_blocks &&
                        experts[e].total_blocks - experts[e].w1_dispatched_blocks <= kGmm1FinishGuard) {
                        publish_routed_gmm1_for_expert(e);
                    }
                }
            }

            // 2b. Hysteresis watermark on runnable Routed GMM2 (enter at >= kGmm2WatermarkHi,
            //     stay in burst until all ready Routed GMM2 blocks are staged into the FIFO ring).
            uint32_t runnable_gmm2 = probe_runnable_routed_gmm2();
            if (hdr->gmm2_burst_active == 0u) {
                if (runnable_gmm2 >= kGmm2WatermarkHi) {
                    hdr->gmm2_burst_active = 1u;
                }
            } else if (runnable_gmm2 == 0u) {
                hdr->gmm2_burst_active = 0u;
            }

            if (hdr->gmm2_burst_active != 0u) {
                publish_routed_gmm2(runnable_gmm2);
                if (runnable_gmm2 == 0u) {
                    hdr->gmm2_burst_active = 0u;
                }
            }

            // 2c. Default (or after GMM2 burst drains): publish Routed GMM1 in ascending expert order.
            if (hdr->gmm2_burst_active == 0u && hdr->ready_gmm1_count != 0u &&
                hdr->active_routed_jobs < routed_cap) {
                for (uint32_t k = 0u; k < kWeightPoolSlots && hdr->ready_gmm1_count != 0u &&
                                      hdr->active_routed_jobs < routed_cap; ++k) {
                    publish_routed_gmm1_for_expert(exp1_ord[k]);
                }
            }

            // 2d. Fallback: if no more Routed GMM1 is ready (waiting on Dispatch/W1 or tail),
            //     immediately publish any runnable Routed GMM2 to keep AICs 100% busy.
            if (hdr->active_routed_jobs < routed_cap && runnable_gmm2 > 0u) {
                publish_routed_gmm2(runnable_gmm2);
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
        for (uint32_t layer = 0u; layer < 2u; ++layer) {
            for (uint32_t slot = 0u; slot < kWeightPoolSlots; ++slot) {
                if (hdr->cur_expert[layer][slot] < L) return false;
            }
        }
        return true;
    }

    template <typename OnWeightEvt>
    __aicore__ bool step_traced(bool& out_progressed, bool force_full_abort_scan, OnWeightEvt&& on_evt) {
        if (hdr->initialized == 0u) init();
        ++hdr->step_iter;
        bool progressed = retire_completed_jobs();
        if (check_external_abort(force_full_abort_scan)) {
            out_progressed = true;
            return MemOps::load32(&hdr->aborted_workers.value) + 1u >= hdr->num_workers;
        }
        if (poll_upstream_signals()) progressed = true;
        if (hdr->aborted != 0u) {
            out_progressed = true;
            return MemOps::load32(&hdr->aborted_workers.value) + 1u >= hdr->num_workers;
        }
        if (advance_weight_pools_traced(on_evt)) progressed = true;
        if (hdr->aborted != 0u) {
            out_progressed = true;
            return MemOps::load32(&hdr->aborted_workers.value) + 1u >= hdr->num_workers;
        }
        if (publish_ready_jobs()) progressed = true;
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

// Trait hook allowing Ascend A5 AicTileExecutor to defer static-mode z_done atomic increment
// and conditional GDone[s]=g publication alongside PIPE_FIX completion.
template <typename TileExecutor, typename = void>
struct GmmExecutorDeferredGdone {
    __aicore__ static inline bool try_attach(
        TileExecutor&, __gm__ uint32_t*, uint32_t, __gm__ uint32_t*, uint32_t
    ) {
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

template <typename MemOps, typename TileExecutor>
__aicore__ inline void run_gmm_worker(
    const RunConfig& cfg, uint32_t worker_id, TileExecutor& executor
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

    if (worker_id == 0u) {
        GmmDispatcher<MemOps> dispatcher(cfg);
        dispatcher.init();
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
                                      ((hdr->d_end_seen != 0u ? 1u : 0u) << 24u);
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
                MemOps::backoff(idle_spins < 8u ? 16u : 32u);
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
        out_backlog = diag & 0xffffu;
        if (rg1 > 0u && rg2 > 0u) return 3u;  // kWaitW1AndW2
        if (rg1 > 0u) return 1u;              // kWaitW1Ready
        if (rg2 > 0u) return 2u;              // kWaitW2Ready
        if (wx > 0u || de == 0u) return 4u;   // kWaitXReady
        return 5u;                            // kWaitTailDrain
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
                    MemOps::backoff(16u);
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

// -----------------------------------------------------------------------------
// Centerless static deterministic G-pool worker loop (Route 2)
// -----------------------------------------------------------------------------
// Requires Dispatch to publish logical block IDs in strict ascending order:
//   [Shared: 0 .. n_shared - 1] -> [Routed e=0] -> [Routed e=1] -> ... -> [Routed e=L-1]
// Zero central dispatcher, zero job ring, zero tile-claim atomics: all N_G AICs compute
// the identical flattened tile stream with Locality Domain L2 affinity (balanced middle-tile
// alternation by expert parity) and atomic retirement for W1Free / W2Free / GDone / GEnd.

template <typename MemOps, typename TileExecutor>
__aicore__ inline void run_gmm_static_worker(
    const RunConfig& cfg, uint32_t worker_id, TileExecutor& executor
) {
    const uint32_t ng = cfg.pool_map.pool_size[static_cast<uint32_t>(PoolId::kG)];
    if (worker_id >= ng || ng == 0u || ng > kMaxAICores) return;

    auto* const hdr = gmm_static_header_ptr(cfg);
    auto* const z_done = gmm_static_z_done_ptr(cfg);
    auto* const w1_done = gmm_static_w1_done_ptr(cfg);
    auto* const w2_done = gmm_static_w2_done_ptr(cfg);
    auto* const local_stop_sig = signal_ptr(cfg.workspace_base, cfg.regions.local_stop, 0u);

    const uint32_t B = cfg.shape.num_block_slots;
    const uint32_t L = cfg.shape.local_experts();
    const uint32_t A_routed = cfg.shape.a_routed();
    const uint32_t A_shared = cfg.shape.a_shared();
    const uint32_t Amax = cfg.shape.a_max();
    const uint32_t O = cfg.shape.num_z_slices();
    const uint32_t T = cfg.shape.num_tokens;
    const uint32_t F = cfg.shape.num_shared_experts;
    const uint32_t n_shared = (F > 0u && T > 0u) ? ((T + kBlockM - 1u) / kBlockM) : 0u;

    // Resolve this worker's Locality Domain and in-domain rank directly from PoolMap.
    uint32_t my_dom = 0u;
    uint32_t dom_cnt[2] = {0u, 0u};
    bool found_self = false;
    for (uint32_t phys = 0u; phys < kMaxAICores; ++phys) {
        if (cfg.pool_map.aic_pool[phys] != static_cast<uint32_t>(PoolId::kG)) continue;
        const uint32_t lid = cfg.pool_map.aic_local_id[phys];
        if (lid >= ng) continue;
        const uint32_t d = phys / kNumAICoresPerDomain;
        ++dom_cnt[d];
        if (lid == worker_id) {
            my_dom = d;
            found_self = true;
        }
    }
    if (!found_self) return;
    uint32_t my_dom_rank = 0u;
    for (uint32_t phys = 0u; phys < kMaxAICores; ++phys) {
        if (cfg.pool_map.aic_pool[phys] != static_cast<uint32_t>(PoolId::kG)) continue;
        const uint32_t lid = cfg.pool_map.aic_local_id[phys];
        if (lid >= ng) continue;
        if ((phys / kNumAICoresPerDomain) == my_dom && lid < worker_id) {
            ++my_dom_rank;
        }
    }
    const bool split_domains = (dom_cnt[0] > 0u && dom_cnt[1] > 0u);
    const uint32_t group_size = split_domains ? dom_cnt[my_dom] : ng;
    const uint32_t group_rank = split_domains ? my_dom_rank : worker_id;

    bool aborted = false;
    uint32_t poll_tick = 0u;

    auto fail_and_abort = [&](ErrorCode code, ObjectKind obj_kind, uint32_t obj_id,
                              uint32_t expected, uint32_t observed) __aicore__ {
        if (code != ErrorCode::kOk) {
            auto& es = hdr->worker_err[worker_id];
            if (MemOps::load32(&es.has_err) == 0u) {
                MemOps::store32(&es.err_code, static_cast<uint32_t>(code));
                MemOps::store32(&es.err_obj_kind, static_cast<uint32_t>(obj_kind));
                MemOps::store32(&es.err_obj_id, obj_id);
                MemOps::store32(&es.err_expected, expected);
                MemOps::store32(&es.err_observed, observed);
                MemOps::barrier_ddr();
                MemOps::store32(&es.has_err, 1u);
                MemOps::store32(&hdr->worker_err_flag.value, 1u);
            }
            publish_pool_error_and_abort<MemOps>(cfg, PoolId::kG, code, obj_kind, obj_id, expected, observed);
        }
        MemOps::barrier_ddr();
        MemOps::store32(&hdr->pool_shutdown.value, 2u);
        aborted = true;
    };

    auto check_external_abort = [&](bool allow_full) __aicore__ -> bool {
        if (aborted) return true;
        if (MemOps::load32(&hdr->pool_shutdown.value) == 2u ||
            MemOps::load32(&hdr->worker_err_flag.value) != 0u ||
            MemOps::load32(local_stop_sig) == cfg.epoch) {
            MemOps::store32(&hdr->pool_shutdown.value, 2u);
            aborted = true;
            return true;
        }
        if (allow_full && any_abort_active<MemOps>(cfg)) {
            MemOps::store32(&hdr->pool_shutdown.value, 2u);
            aborted = true;
            return true;
        }
        return false;
    };

    // Wait helper that flushes pending deferred Fixpipe on first miss (prevents B=1 deadlock)
    // and optionally records hardware idle intervals when kEnableTrace is active.
    auto wait_signal_eq = [&](const __gm__ uint32_t* sig, uint32_t expected,
                              ObjectKind obj_kind, uint32_t obj_id,
                              uint32_t idle_cause, uint32_t trace_expert,
                              bool check_prev_gen) __aicore__ -> bool {
        uint32_t v = MemOps::load32(sig);
        if (v == expected) {
            MemOps::barrier_ddr();
            return true;
        }
        executor.flush_pending();
        const uint64_t t0 = GmmExecutorTraceHook<TileExecutor>::now(executor);
        uint32_t spins = 0u;
        while (v != expected) {
            if (check_prev_gen) {
                // In centerless static mode, a worker can legally run ahead by >= 2 rounds/gens
                // (e.g. skipping consecutive empty experts on the same weight slot, or B=1 wraparound
                // where another worker is still on g-1). Only v > expected is a generation error.
                if (v > expected) {
                    fail_and_abort(ErrorCode::kGenerationError, obj_kind, obj_id, expected, v);
                    return false;
                }
            } else {
                if (v != 0u) {
                    fail_and_abort(ErrorCode::kGenerationError, obj_kind, obj_id, expected, v);
                    return false;
                }
            }
            ++spins;
            if (check_external_abort((spins & 31u) == 0u)) return false;
            MemOps::backoff(spins < 8u ? 16u : 32u);
            v = MemOps::load32(sig);
        }
        MemOps::barrier_ddr();
        if constexpr (GmmExecutorTraceHook<TileExecutor>::kEnabled) {
            const uint64_t t1 = GmmExecutorTraceHook<TileExecutor>::now(executor);
            if (t1 >= t0 + 500u) {
                GmmExecutorTraceHook<TileExecutor>::record(executor, t0, t1, 12u, idle_cause, obj_id, trace_expert);
            }
        } else {
            (void)t0;
            (void)idle_cause;
            (void)trace_expert;
        }
        return true;
    };

    // Small per-AIC caches to avoid re-reading immutable BlockDesc / WReady across tiles
    uint32_t cached_desc_b = kNone;
    uint32_t cached_desc_first = 0u;
    uint32_t cached_desc_valid = 0u;
    uint32_t cached_w1_ready_expert = kNone;
    uint32_t cached_w2_ready_expert = kNone;

    auto ensure_block_desc = [&](uint32_t b, uint32_t s, uint32_t g,
                                 bool is_shared, uint32_t exp_expert,
                                 uint32_t& out_first, uint32_t& out_valid) __aicore__ -> bool {
        if (cached_desc_b == b) {
            out_first = cached_desc_first;
            out_valid = cached_desc_valid;
            return true;
        }
        if (!wait_signal_eq(signal_ptr(cfg.workspace_base, cfg.regions.plan_ready, s), g,
                            ObjectKind::kLogicalBlock, b, 4u, is_shared ? kNone : exp_expert, true)) {
            return false;
        }
        auto* bslot = block_slot_ptr(cfg.workspace_base, cfg.regions, s);
        const uint32_t d_epoch = MemOps::load32(&bslot->desc.epoch);
        const uint32_t d_b = MemOps::load32(&bslot->desc.b);
        const uint32_t d_kind = MemOps::load32(&bslot->desc.kind);
        const uint32_t d_expert = MemOps::load32(&bslot->desc.expert);
        const uint32_t d_first = MemOps::load32(&bslot->desc.first);
        const uint32_t d_valid = MemOps::load32(&bslot->desc.valid);

        const uint32_t exp_kind = is_shared ? static_cast<uint32_t>(BlockKind::kShared)
                                            : static_cast<uint32_t>(BlockKind::kRouted);
        if (d_epoch != cfg.epoch) {
            fail_and_abort(ErrorCode::kGenerationError, ObjectKind::kLogicalBlock, b, cfg.epoch, d_epoch);
            return false;
        }
        if (d_b != b) {
            fail_and_abort(ErrorCode::kInvalidParamOrRoute, ObjectKind::kLogicalBlock, s, b, d_b);
            return false;
        }
        if (d_kind != exp_kind || d_valid == 0u || d_valid > kBlockM) {
            fail_and_abort(ErrorCode::kInvalidParamOrRoute, ObjectKind::kLogicalBlock, b, exp_kind, d_kind);
            return false;
        }
        if (is_shared) {
            if (F == 0u || d_expert != kNone || d_first > T || d_valid > T - d_first) {
                fail_and_abort(ErrorCode::kInvalidParamOrRoute, ObjectKind::kLogicalBlock, b, T, d_first + d_valid);
                return false;
            }
        } else {
            if (d_expert != exp_expert) {
                fail_and_abort(ErrorCode::kInvalidParamOrRoute, ObjectKind::kLogicalBlock, b, exp_expert, d_expert);
                return false;
            }
        }
        cached_desc_b = b;
        cached_desc_first = d_first;
        cached_desc_valid = d_valid;
        out_first = d_first;
        out_valid = d_valid;
        return true;
    };

    auto domain_tile_range = [&](uint32_t num_tiles, bool is_shared, uint32_t b, uint32_t expert,
                                 uint32_t& out_begin, uint32_t& out_end) __aicore__ {
        if (!split_domains) {
            out_begin = 0u;
            out_end = num_tiles;
            return;
        }
        if (dom_cnt[0] == dom_cnt[1]) {
            const uint32_t half = num_tiles / 2u;
            const bool odd = (num_tiles & 1u) != 0u;
            const uint32_t mid_dom = is_shared ? (b & 1u) : (expert & 1u);
            const uint32_t split = half + ((odd && mid_dom == 0u) ? 1u : 0u);
            out_begin = (my_dom == 0u) ? 0u : split;
            out_end = (my_dom == 0u) ? split : num_tiles;
        } else {
            const uint32_t split = (num_tiles * dom_cnt[0] + ng - 1u) / ng;
            out_begin = (my_dom == 0u) ? 0u : split;
            out_end = (my_dom == 0u) ? split : num_tiles;
        }
    };

    uint64_t dom_seq = 0ull;

    auto run_layer_chunk = [&](uint32_t b_begin, uint32_t b_end, uint32_t layer, bool is_shared,
                               uint32_t expert, uint32_t exp_total_blocks, uint32_t exp_end_b) __aicore__ -> bool {
        const uint32_t num_tiles = (layer == 1u) ? (is_shared ? A_shared : A_routed) : O;
        const uint32_t wslot = is_shared ? 0u : weight_slot_for_expert(expert);
        const uint32_t wround = is_shared ? 0u : weight_round_for_expert(expert);

        for (uint32_t b = b_begin; b < b_end; ++b) {
            uint32_t n_begin = 0u, n_end = 0u;
            domain_tile_range(num_tiles, is_shared, b, expert, n_begin, n_end);

            for (uint32_t n = n_begin; n < n_end; ++n) {
                const uint64_t seq = dom_seq++;
                if ((seq % group_size) != group_rank) continue;

                if (check_external_abort(((poll_tick++) & 7u) == 0u)) return false;

                const uint32_t s = block_slot(b, B);
                const uint32_t g = block_gen(b, B);
                uint32_t d_first = 0u, d_valid = 0u;
                if (!ensure_block_desc(b, s, g, is_shared, expert, d_first, d_valid)) return false;

                if (layer == 1u) {
                    if (!wait_signal_eq(signal_ptr(cfg.workspace_base, cfg.regions.x_ready, s), g,
                                        ObjectKind::kLogicalBlock, b, 4u, is_shared ? kNone : expert, true)) {
                        return false;
                    }
                    if (!is_shared && cached_w1_ready_expert != expert) {
                        if (!wait_signal_eq(signal_ptr(cfg.workspace_base, cfg.regions.w1_ready, wslot), wround,
                                            ObjectKind::kWeightSlot, wslot, 1u, expert, true)) {
                            return false;
                        }
                        cached_w1_ready_expert = expert;
                    }
                } else {
                    if (!is_shared && cached_w2_ready_expert != expert) {
                        if (!wait_signal_eq(signal_ptr(cfg.workspace_base, cfg.regions.w2_ready, wslot), wround,
                                            ObjectKind::kWeightSlot, kWeightPoolSlots + wslot, 2u, expert, true)) {
                            return false;
                        }
                        cached_w2_ready_expert = expert;
                    }
                    // Wait for ActReady[s, 0] == g before invoking executor (flushes deferred Fixpipe if stalled)
                    if (!wait_signal_eq(signal_ptr(cfg.workspace_base, cfg.regions.act_ready,
                                                   act_ready_flat_idx(s, 0u, Amax)), g,
                                        ObjectKind::kLogicalBlock, b, 5u, is_shared ? kNone : expert, true)) {
                        return false;
                    }
                }

                GmmTask task{};
                task.slot = s;
                task.gen = g;
                task.b = b;
                task.layer = layer;
                task.kind = is_shared ? static_cast<uint32_t>(BlockKind::kShared)
                                      : static_cast<uint32_t>(BlockKind::kRouted);
                task.expert = is_shared ? kNone : expert;
                task.first = d_first;
                task.valid = d_valid;
                task.n_tile = n;
                task.flags = (!is_shared && (b + 1u == exp_end_b))
                                 ? static_cast<uint32_t>(GmmTaskFlags::kIsLastWeightReader)
                                 : 0u;

                GmmDoneRecord rec{};
                rec.slot = s;
                rec.gen = g;
                rec.layer = layer;
                rec.n_tile = n;
                rec.err_code = static_cast<uint32_t>(ErrorCode::kOk);

                executor.execute(cfg, task, rec, [&]() __aicore__ -> bool {
                    return MemOps::load32(&hdr->pool_shutdown.value) == 2u ||
                           MemOps::load32(&hdr->worker_err_flag.value) != 0u ||
                           MemOps::load32(local_stop_sig) == cfg.epoch;
                });

                if (rec.err_code != static_cast<uint32_t>(ErrorCode::kOk)) {
                    executor.flush_pending();
                    fail_and_abort(static_cast<ErrorCode>(rec.err_code),
                                   static_cast<ObjectKind>(rec.err_obj_kind),
                                   rec.err_obj_id, rec.err_expected, rec.err_observed);
                    return false;
                }
                if (check_external_abort(false)) {
                    executor.flush_pending();
                    return false;
                }

                // Weight pool retirement (PIPE_MTE2 already retired inside executor.execute):
                if (!is_shared) {
                    if (layer == 1u) {
                        MemOps::barrier_ddr();
                        const uint32_t prev = MemOps::fetch_add32(&w1_done[expert].value, 1u);
                        if (prev + 1u == exp_total_blocks * A_routed) {
                            MemOps::barrier_ddr();
                            MemOps::store32(signal_ptr(cfg.workspace_base, cfg.regions.w1_free, wslot), wround);
                            if constexpr (GmmExecutorTraceHook<TileExecutor>::kEnabled) {
                                const uint64_t t = GmmExecutorTraceHook<TileExecutor>::now(executor);
                                GmmExecutorTraceHook<TileExecutor>::record(executor, t, t + 150u, 10u, wslot, wround, expert);
                            }
                        }
                    } else {
                        MemOps::barrier_ddr();
                        const uint32_t prev = MemOps::fetch_add32(&w2_done[expert].value, 1u);
                        if (prev + 1u == exp_total_blocks * O) {
                            MemOps::barrier_ddr();
                            MemOps::store32(signal_ptr(cfg.workspace_base, cfg.regions.w2_free, wslot), wround);
                            if constexpr (GmmExecutorTraceHook<TileExecutor>::kEnabled) {
                                const uint64_t t = GmmExecutorTraceHook<TileExecutor>::now(executor);
                                GmmExecutorTraceHook<TileExecutor>::record(executor, t, t + 150u, 11u, wslot, wround, expert);
                            }
                        }
                    }
                }

                // GDone[s] = g retirement (must follow PIPE_FIX + ZReady[s, n] = g):
                if (layer == 2u) {
                    __gm__ uint32_t* zd_ptr = &z_done[s].value;
                    __gm__ uint32_t* gd_ptr = signal_ptr(cfg.workspace_base, cfg.regions.g_done, s);
                    const uint32_t target = g * O;
                    if (!GmmExecutorDeferredGdone<TileExecutor>::try_attach(executor, zd_ptr, target, gd_ptr, g)) {
                        executor.flush_pending();
                        MemOps::barrier_ddr();
                        const uint32_t prev = MemOps::fetch_add32(zd_ptr, 1u);
                        if (prev + 1u == target) {
                            MemOps::barrier_ddr();
                            MemOps::store32(gd_ptr, g);
                        }
                    }
                }
            }
        }
        return true;
    };

    // Phase 0: Shared blocks [0 .. n_shared - 1] (known immediately at t=0 from RunConfig::shape)
    if (n_shared > 0u && !aborted) {
        const uint32_t sh_chunk = (kStaticGmmChunkBlocks < B) ? kStaticGmmChunkBlocks : B;
        for (uint32_t c0 = 0u; c0 < n_shared && !aborted; c0 += sh_chunk) {
            const uint32_t c1 = (c0 + sh_chunk < n_shared) ? (c0 + sh_chunk) : n_shared;
            if (!run_layer_chunk(c0, c1, 1u, true, kNone, 0u, n_shared)) break;
            if (!run_layer_chunk(c0, c1, 2u, true, kNone, 0u, n_shared)) break;
        }
    }

    // Phase 1: Routed experts e = 0 .. L - 1 in strict ascending expert order
    uint32_t cur_b = n_shared;
    const uint32_t rt_chunk = (kStaticGmmChunkBlocks < B) ? kStaticGmmChunkBlocks : B;
    for (uint32_t e = 0u; e < L && !aborted; ++e) {
        auto* ec_slot = expert_count_slot_ptr(cfg.workspace_base, cfg.regions, e);
        if (!wait_signal_eq(&ec_slot->ready_epoch, cfg.epoch,
                            ObjectKind::kWeightSlot, e, 4u, e, false)) {
            break;
        }
        const uint32_t cnt = MemOps::load32(&ec_slot->count);
        if (cnt == 0u) {
            // Empty expert: worker 0 maintains strict I-04 weight pool lockstep WReady -> WFree.
            if (worker_id == 0u) {
                const uint32_t wslot = weight_slot_for_expert(e);
                const uint32_t wround = weight_round_for_expert(e);
                if (!wait_signal_eq(signal_ptr(cfg.workspace_base, cfg.regions.w1_ready, wslot), wround,
                                    ObjectKind::kWeightSlot, wslot, 1u, e, true)) {
                    break;
                }
                MemOps::store32(signal_ptr(cfg.workspace_base, cfg.regions.w1_free, wslot), wround);
                if (!wait_signal_eq(signal_ptr(cfg.workspace_base, cfg.regions.w2_ready, wslot), wround,
                                    ObjectKind::kWeightSlot, kWeightPoolSlots + wslot, 2u, e, true)) {
                    break;
                }
                MemOps::store32(signal_ptr(cfg.workspace_base, cfg.regions.w2_free, wslot), wround);
            }
            continue;
        }

        const uint32_t e_end = cur_b + cnt;
        for (uint32_t c0 = cur_b; c0 < e_end && !aborted; c0 += rt_chunk) {
            const uint32_t c1 = (c0 + rt_chunk < e_end) ? (c0 + rt_chunk) : e_end;
            if (!run_layer_chunk(c0, c1, 1u, false, e, cnt, e_end)) break;
            if (!run_layer_chunk(c0, c1, 2u, false, e, cnt, e_end)) break;
        }
        cur_b = e_end;
    }

    // Flush any final deferred GUReady / ZReady / GDone before DEnd check & GEnd checkout
    executor.flush_pending();

    // Wait for DEnd == epoch (validates total nblocks and prevents GEnd before DEnd on empty ranks)
    if (!aborted) {
        if (wait_signal_eq(signal_ptr(cfg.workspace_base, cfg.regions.d_end, 0u), cfg.epoch,
                           ObjectKind::kNone, 0u, 5u, kNone, false)) {
            const uint32_t d_nblocks = MemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.nblocks, 0u));
            if (d_nblocks != cur_b) {
                fail_and_abort(ErrorCode::kInvalidParamOrRoute, ObjectKind::kLogicalBlock, 0u, cur_b, d_nblocks);
            }
        }
    }

    if (!aborted && !check_external_abort(true)) {
        MemOps::barrier_ddr();
        if (MemOps::fetch_add32(&hdr->checkout_count.value, 1u) + 1u == ng) {
            if (MemOps::load32(&hdr->pool_shutdown.value) != 2u &&
                MemOps::load32(&hdr->worker_err_flag.value) == 0u &&
                !any_abort_active<MemOps>(cfg)) {
                MemOps::barrier_ddr();
                MemOps::store32(signal_ptr(cfg.workspace_base, cfg.regions.g_end, 0u), cfg.epoch);
            }
        }
    } else {
        MemOps::barrier_ddr();
        MemOps::fetch_add32(&hdr->aborted_workers.value, 1u);
    }
}

}  // namespace deep_gemm::megamoe_pooled
