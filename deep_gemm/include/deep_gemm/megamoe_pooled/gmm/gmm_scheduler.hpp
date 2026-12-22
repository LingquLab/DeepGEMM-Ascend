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

inline constexpr uint32_t kGmmQueueGmm1 = 0u;
inline constexpr uint32_t kGmmQueueGmm2 = 1u;
inline constexpr uint32_t kNumGmmQueues = 2u;

// Hysteresis watermark policy for balancing GMM1 -> SwiGLU -> GMM2 -> Combine:
//   - Default (prefer_gmm2 == 0): favor GMM1 so Routed GMM1 batches up at least
//     kGmm2WatermarkHi blocks (default 3: 3 * 10 = 30 N512 tiles ~= 1 full 32-AIC wave),
//     maximizing W1 L2 reuse and keeping SwiGLU fed without 1-block GMM1/GMM2 thrashing.
//   - Once unclaimed runnable Routed GMM2 blocks reach >= kGmm2WatermarkHi, flip
//     prefer_gmm2 = 1 so all AICs immediately preempt to the GMM2 ring without waiting
//     behind queued GMM1 jobs, batching W2 L2 reuse and feeding Combine early.
//   - Stay in prefer_gmm2 = 1 until unclaimed Routed GMM2 drops to <= kGmm2WatermarkLo
//     (default 0, draining the burst cleanly without 2<->3 oscillation).
#ifndef MEGAMOE_POOLED_GMM2_WATERMARK_HI
#define MEGAMOE_POOLED_GMM2_WATERMARK_HI 3u
#endif
#ifndef MEGAMOE_POOLED_GMM2_WATERMARK_LO
#define MEGAMOE_POOLED_GMM2_WATERMARK_LO 0u
#endif

inline constexpr uint32_t kGmm2WatermarkHi = MEGAMOE_POOLED_GMM2_WATERMARK_HI;
inline constexpr uint32_t kGmm2WatermarkLo = MEGAMOE_POOLED_GMM2_WATERMARK_LO;
static_assert(kGmm2WatermarkHi >= 1u && kGmm2WatermarkLo < kGmm2WatermarkHi);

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
    SignalSlot pool_shutdown;                                // 0 = active, 1 = normal exit, 2 = aborted
    SignalSlot job_tail[kNumGmmQueues];                      // [0] = GMM1 ring tail, [1] = GMM2 ring tail
    SignalSlot job_head[kNumGmmQueues];                      // [0] = GMM1 ring head, [1] = GMM2 ring head
    SignalSlot prefer_gmm2;                                  // 0 = prefer GMM1 ring, 1 = prefer GMM2 ring
    SignalSlot worker_err_flag;                              // Non-zero when any worker recorded an error
    SignalSlot aborted_workers;                              // Count of peer workers drained on abort exit
    SignalSlot idle_diag;                                    // Packed (rg1|rg2<<8|wx<<16|de<<24) for profiled idle cause
    SignalSlot worker_cursor[kNumGmmQueues][kMaxAICores];    // Lazy per-queue worker scan_head (ABA guard)
    GmmWorkerErrorSlot worker_err[kMaxAICores];              // Error details (fault path only)
    GmmBlockJob jobs[kNumGmmQueues][kGmmJobRingCap];         // Dual lock-free ring (2 x 128 KiB = 256 KiB)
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
    uint32_t job_head_shadow[kNumGmmQueues];
    uint32_t job_tail_shadow[kNumGmmQueues];
    uint32_t active_jobs;
    uint32_t prefer_gmm2_shadow;
    uint32_t unknown_experts;
    uint32_t wait_x_count;
    uint32_t ready_gmm1_count;
    uint32_t ready_gmm2_count;
    uint32_t step_iter;
    GmmJobShadow job_shadow[kNumGmmQueues][kGmmJobRingCap];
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
        for (uint32_t q = 0u; q < kNumGmmQueues; ++q) {
            hdr->job_head_shadow[q] = 0u;
            hdr->job_tail_shadow[q] = 0u;
        }
        hdr->active_jobs = 0u;
        hdr->prefer_gmm2_shadow = 0u;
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

    // Retire completed block-layer jobs from both rings [job_head_shadow[q] .. job_tail_shadow[q]).
    // Scans at most active_jobs (~10-48 entries, 10x fewer than per-tile polling).
    __aicore__ bool retire_completed_jobs() {
        bool progressed = false;
        for (uint32_t q = 0u; q < kNumGmmQueues; ++q) {
            const uint32_t head = hdr->job_head_shadow[q];
            const uint32_t tail = hdr->job_tail_shadow[q];
            for (uint32_t seq = head; seq < tail; ++seq) {
                const uint32_t idx = seq & kGmmJobRingMask;
                auto& sh = hdr->job_shadow[q][idx];
                if (sh.retired != 0u) continue;
                const uint32_t done = MemOps::load32(&hdr->jobs[q][idx].done_tiles.value);
                if (done < sh.num_tiles) continue;

                sh.retired = 1u;
                if (hdr->active_jobs > 0u) --hdr->active_jobs;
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
            while (new_head < tail && hdr->job_shadow[q][new_head & kGmmJobRingMask].retired != 0u) {
                ++new_head;
            }
            if (new_head != head) {
                hdr->job_head_shadow[q] = new_head;
                MemOps::store32(&hdr->job_head[q].value, new_head);
            }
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

    // Wraparound ABA safety guard per queue: zero cost when job_tail[q] < kGmmJobRingCap (256 blocks).
    __aicore__ bool can_push_job(uint32_t q) const {
        const uint32_t tail = hdr->job_tail_shadow[q];
        if (tail - hdr->job_head_shadow[q] >= kGmmJobRingCap) return false;
        if (tail < kGmmJobRingCap) return true;
        const uint32_t oldest_reused_seq = tail - kGmmJobRingCap;
        for (uint32_t w = 0u; w < hdr->num_workers; ++w) {
            if (MemOps::load32(&hdr->worker_cursor[q][w].value) <= oldest_reused_seq) return false;
        }
        return true;
    }

    // Count published jobs in queue `q` (both total and routed-only) in a single pass.
    __aicore__ void count_unclaimed_pair(uint32_t q, uint32_t& out_all, uint32_t& out_routed) const {
        uint32_t all_cnt = 0u;
        uint32_t routed_cnt = 0u;
        const uint32_t head = hdr->job_head_shadow[q];
        const uint32_t tail = hdr->job_tail_shadow[q];
        for (uint32_t seq = head; seq < tail; ++seq) {
            const uint32_t idx = seq & kGmmJobRingMask;
            const auto& sh = hdr->job_shadow[q][idx];
            if (sh.retired != 0u) continue;
            const auto* job = &hdr->jobs[q][idx];
            if (MemOps::load32(&job->claim_dom0.value) < kGmmClaimDoneSentinel ||
                MemOps::load32(&job->claim_dom1.value) < kGmmClaimDoneSentinel) {
                ++all_cnt;
                if (sh.kind == static_cast<uint32_t>(BlockKind::kRouted)) {
                    ++routed_cnt;
                }
            }
        }
        out_all = all_cnt;
        out_routed = routed_cnt;
    }

    __aicore__ uint32_t count_unclaimed_jobs(uint32_t q, bool routed_only) const {
        uint32_t all_cnt = 0u;
        uint32_t routed_cnt = 0u;
        count_unclaimed_pair(q, all_cnt, routed_cnt);
        return routed_only ? routed_cnt : all_cnt;
    }

    // Update hysteresis watermark flag (prefer_gmm2):
    //   0 -> 1 when unclaimed Routed GMM2 >= kGmm2WatermarkHi (default 3)
    //   1 -> 0 when unclaimed Routed GMM2 <= kGmm2WatermarkLo (default 0)
    __aicore__ bool update_watermark_mode() {
        const uint32_t unclaimed_routed_gmm2 = count_unclaimed_jobs(kGmmQueueGmm2, true);
        uint32_t next_pref = hdr->prefer_gmm2_shadow;
        if (next_pref == 0u) {
            if (unclaimed_routed_gmm2 >= kGmm2WatermarkHi) {
                next_pref = 1u;
            }
        } else {
            if (unclaimed_routed_gmm2 <= kGmm2WatermarkLo) {
                next_pref = 0u;
            }
        }
        if (next_pref != hdr->prefer_gmm2_shadow) {
            hdr->prefer_gmm2_shadow = next_pref;
            MemOps::store32(&hdr->prefer_gmm2.value, next_pref);
            return true;
        }
        return false;
    }

    // Publish ready block-layer jobs into the dual rings (GMM1 ring & GMM2 ring) with
    // ascending-expert locality, bounded GMM1 backlog, and Routed-first Shared overlap.
    __aicore__ bool publish_ready_jobs() {
        if (hdr->ready_gmm1_count == 0u && hdr->ready_gmm2_count == 0u) return false;
        const uint32_t Amax = cfg.shape.a_max();
        const uint32_t start_tail[kNumGmmQueues] = {
            hdr->job_tail_shadow[kGmmQueueGmm1],
            hdr->job_tail_shadow[kGmmQueueGmm2],
        };

        auto stage_block_job = [&](uint32_t s, uint32_t layer, uint32_t num_tiles, bool allow_w0) __aicore__ -> bool {
            const uint32_t q = (layer == 1u) ? kGmmQueueGmm1 : kGmmQueueGmm2;
            if (!can_push_job(q)) return false;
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
            const uint32_t seq = hdr->job_tail_shadow[q];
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

            auto& job = hdr->jobs[q][idx];
            store_block_job_meta<MemOps>(&job, m);
            MemOps::store32(&job.claim_dom0.value, kGmmClaimDoneSentinel - split_n);
            MemOps::store32(&job.claim_dom1.value, kGmmClaimDoneSentinel - (num_tiles - split_n));
            MemOps::store32(&job.done_tiles.value, 0u);

            hdr->job_shadow[q][idx].slot = s;
            hdr->job_shadow[q][idx].gen = bt.expected_gen;
            hdr->job_shadow[q][idx].layer = layer;
            hdr->job_shadow[q][idx].num_tiles = num_tiles;
            hdr->job_shadow[q][idx].retired = 0u;
            hdr->job_shadow[q][idx].kind = bt.kind;

            hdr->job_tail_shadow[q] = seq + 1u;
            ++hdr->active_jobs;

            if (is_routed) {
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

        // Sort the 3 active weight-pool experts in ascending order for L2 weight reuse and
        // fastest W1Free/W2Free lockstep turn-around.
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

        uint32_t unclaimed_gmm2 = 0u;
        uint32_t unclaimed_routed_gmm2 = 0u;
        uint32_t unclaimed_gmm1 = 0u;
        uint32_t unclaimed_routed_gmm1 = 0u;
        count_unclaimed_pair(kGmmQueueGmm2, unclaimed_gmm2, unclaimed_routed_gmm2);
        count_unclaimed_pair(kGmmQueueGmm1, unclaimed_gmm1, unclaimed_routed_gmm1);

        // 1. Publish runnable Routed GMM2 into gmm2_jobs in ascending active-expert order.
        //    AICs only preempt to gmm2_jobs once unclaimed_routed_gmm2 >= kGmm2WatermarkHi
        //    (or when gmm1_jobs runs empty).
        if (hdr->ready_gmm2_count != 0u) {
            uint32_t exp_ord[kWeightPoolSlots];
            sorted_active_experts(1u, exp_ord);
            for (uint32_t k = 0u; k < kWeightPoolSlots && hdr->ready_gmm2_count != 0u; ++k) {
                const uint32_t e = exp_ord[k];
                if (e >= L || !is_weight_ready_for_block(1u, e)) continue;
                for (uint32_t s = 0u; s < B && hdr->ready_gmm2_count != 0u; ++s) {
                    auto& bt = blocks[s];
                    if (bt.kind != static_cast<uint32_t>(BlockKind::kRouted)) continue;
                    if (bt.phase != static_cast<uint32_t>(BlockTrackPhase::kReadyGmm2)) continue;
                    if (bt.expert != e) continue;
                    if (bt.all_act_seen != 0u) {
                        if (!stage_block_job(s, 2u, O, true)) break;
                        ++unclaimed_routed_gmm2;
                        ++unclaimed_gmm2;
                    } else {
                        const uint32_t a0 = MemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.act_ready,
                                                                      act_ready_flat_idx(s, 0u, Amax)));
                        if (a0 == bt.expected_gen) {
                            const bool all_ok = all_act_ready(s, bt.expected_gen, A_routed, 1u);
                            if (all_ok) bt.all_act_seen = 1u;
                            if (!stage_block_job(s, 2u, O, all_ok)) break;
                            ++unclaimed_routed_gmm2;
                            ++unclaimed_gmm2;
                        }
                    }
                }
            }
        }

        // 2. Publish Routed GMM1 into gmm1_jobs in ascending active-expert order, capped to a
        //    bounded unclaimed window so gmm1_jobs stays fresh without hoarding stale blocks.
        const uint32_t min_wave_routed = (A_routed != 0u) ? ((hdr->num_workers + A_routed - 1u) / A_routed) : 1u;
        const uint32_t gmm1_cap_a = 2u * kGmm2WatermarkHi;
        const uint32_t gmm1_cap_b = min_wave_routed + 2u;
        const uint32_t gmm1_unclaimed_cap = (gmm1_cap_a > gmm1_cap_b) ? gmm1_cap_a : gmm1_cap_b;

        if (hdr->ready_gmm1_count != 0u && unclaimed_gmm1 < gmm1_unclaimed_cap) {
            uint32_t exp_ord[kWeightPoolSlots];
            sorted_active_experts(0u, exp_ord);
            for (uint32_t k = 0u; k < kWeightPoolSlots && hdr->ready_gmm1_count != 0u &&
                                  unclaimed_gmm1 < gmm1_unclaimed_cap; ++k) {
                const uint32_t e = exp_ord[k];
                if (e >= L || !is_weight_ready_for_block(0u, e)) continue;
                for (uint32_t s = 0u; s < B && hdr->ready_gmm1_count != 0u &&
                                      unclaimed_gmm1 < gmm1_unclaimed_cap; ++s) {
                    auto& bt = blocks[s];
                    if (bt.kind != static_cast<uint32_t>(BlockKind::kRouted)) continue;
                    if (bt.phase != static_cast<uint32_t>(BlockTrackPhase::kReadyGmm1)) continue;
                    if (bt.expert != e) continue;
                    if (!stage_block_job(s, 1u, A_routed, true)) break;
                    ++unclaimed_gmm1;
                    ++unclaimed_routed_gmm1;
                }
            }
        }

        // 3. Shared GMM1 & Shared GMM2:
        //    - Fill Dispatch startup / routed gaps with Shared GMM1 (1 wave at a time so Routed
        //      cuts in promptly as soon as XReady arrives).
        //    - Defer Shared GMM2 behind active Routed work so it overlaps Combine's tail network
        //      transfer + Reduce, unless block slots are tight (preserving B-slot wraparound).
        if (cfg.shape.num_shared_experts != 0u) {
            const bool more_blocks_coming = !(hdr->d_end_seen != 0u && hdr->discovered_blocks == hdr->nblocks);
            const uint32_t occupied_slots =
                hdr->wait_x_count + hdr->ready_gmm1_count + hdr->ready_gmm2_count + hdr->active_jobs;
            const bool slots_tight = more_blocks_coming && (B <= occupied_slots + 4u);
            const bool routed_work_available = (unclaimed_routed_gmm1 > 0u) || (unclaimed_routed_gmm2 > 0u);

            if (hdr->ready_gmm1_count != 0u && (!routed_work_available || slots_tight)) {
                const uint32_t shared_wave =
                    (A_shared != 0u) ? ((hdr->num_workers + A_shared - 1u) / A_shared) : 1u;
                const uint32_t shared_gmm1_cap = (shared_wave > 2u) ? shared_wave : 2u;
                for (uint32_t s = 0u; s < B && hdr->ready_gmm1_count != 0u &&
                                      (unclaimed_gmm1 < shared_gmm1_cap || slots_tight); ++s) {
                    auto& bt = blocks[s];
                    if (bt.kind != static_cast<uint32_t>(BlockKind::kShared)) continue;
                    if (bt.phase != static_cast<uint32_t>(BlockTrackPhase::kReadyGmm1)) continue;
                    if (!stage_block_job(s, 1u, A_shared, true)) break;
                    ++unclaimed_gmm1;
                }
            }

            if (hdr->ready_gmm2_count != 0u &&
                ((!routed_work_available && unclaimed_gmm1 == 0u) || slots_tight)) {
                bool all_routed_gmm2_dispatched = (hdr->unknown_experts == 0u);
                if (all_routed_gmm2_dispatched) {
                    for (uint32_t e = 0u; e < L; ++e) {
                        if (experts[e].w2_dispatched_blocks < experts[e].total_blocks) {
                            all_routed_gmm2_dispatched = false;
                            break;
                        }
                    }
                }
                // During mid-epoch routed micro-gaps, publish at most 1 Shared GMM2 block so
                // gmm2_jobs is never clogged ahead of Routed GMM2; at tail (or tight B), release all.
                const uint32_t shared_gmm2_cap = (slots_tight || all_routed_gmm2_dispatched) ? B : 1u;
                for (uint32_t s = 0u; s < B && hdr->ready_gmm2_count != 0u &&
                                      unclaimed_gmm2 < shared_gmm2_cap; ++s) {
                    auto& bt = blocks[s];
                    if (bt.kind != static_cast<uint32_t>(BlockKind::kShared)) continue;
                    if (bt.phase != static_cast<uint32_t>(BlockTrackPhase::kReadyGmm2)) continue;
                    if (bt.all_act_seen != 0u) {
                        if (!stage_block_job(s, 2u, O, true)) break;
                        ++unclaimed_gmm2;
                    } else {
                        const uint32_t a0 = MemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.act_ready,
                                                                      act_ready_flat_idx(s, 0u, Amax)));
                        if (a0 == bt.expected_gen) {
                            const bool all_ok = all_act_ready(s, bt.expected_gen, A_shared, 1u);
                            if (all_ok) bt.all_act_seen = 1u;
                            if (!stage_block_job(s, 2u, O, all_ok)) break;
                            ++unclaimed_gmm2;
                        }
                    }
                }
            }
        }

        const bool pushed_q0 = (hdr->job_tail_shadow[kGmmQueueGmm1] != start_tail[kGmmQueueGmm1]);
        const bool pushed_q1 = (hdr->job_tail_shadow[kGmmQueueGmm2] != start_tail[kGmmQueueGmm2]);
        if (pushed_q0 || pushed_q1) {
            MemOps::barrier_ddr();
            if (pushed_q0) {
                MemOps::store32(&hdr->job_tail[kGmmQueueGmm1].value, hdr->job_tail_shadow[kGmmQueueGmm1]);
            }
            if (pushed_q1) {
                MemOps::store32(&hdr->job_tail[kGmmQueueGmm2].value, hdr->job_tail_shadow[kGmmQueueGmm2]);
            }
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
        if (update_watermark_mode()) progressed = true;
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

    uint32_t scan_head[kNumGmmQueues] = {0u, 0u};
    uint32_t dom_scan_head[kNumGmmQueues] = {0u, 0u};
    uint32_t known_tail[kNumGmmQueues] = {0u, 0u};
    uint32_t published_cursor[kNumGmmQueues] = {0u, 0u};

    auto sync_cursor = [&](bool force) __aicore__ {
        for (uint32_t q = 0u; q < kNumGmmQueues; ++q) {
            if ((force && published_cursor[q] != scan_head[q]) ||
                (scan_head[q] >= published_cursor[q] + 32u)) {
                published_cursor[q] = scan_head[q];
                MemOps::store32(&hdr->worker_cursor[q][worker_id].value, published_cursor[q]);
            }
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

    uint32_t last_meta_q = 0xffffffffu;
    uint32_t last_meta_seq = 0xffffffffu;
    GmmBlockJobMeta last_meta{};

    // Claim one tile from a specific ring `q` with two-pass Locality Domain affinity:
    //   Pass 0: scan ONLY home domain across [dom_scan_head[q] .. known_tail[q]) with 2-way stagger
    //           so oldest blocks complete 9/9 tiles in Wave 1 while splitting atomic contention.
    //   Pass 1: only if home domain has zero unclaimed tiles, steal from peer domain.
    // Fast-skip exhausted jobs with a SINGLE load32 >= kGmmClaimDoneSentinel, claim atomically
    // before loading metadata on workers 1..N_G-1, and cache immutable metadata by (q, seq).
    auto try_claim_from_queue = [&](uint32_t q, GmmTask& out_task, uint32_t& out_job_q,
                                    uint32_t& out_job_idx, bool is_w0_multi) __aicore__ -> bool {
        const uint32_t h_now = MemOps::load32(&hdr->job_head[q].value);
        if (h_now > scan_head[q]) {
            scan_head[q] = h_now;
            if (dom_scan_head[q] < scan_head[q]) dom_scan_head[q] = scan_head[q];
            sync_cursor(false);
        }

        // Advance home-domain cursor past already-exhausted jobs before checking tail refresh,
        // so freshly published bursts on the preferred ring are seen immediately on this call.
        if (!is_w0_multi) {
            while (dom_scan_head[q] < known_tail[q]) {
                auto* job = &hdr->jobs[q][dom_scan_head[q] & kGmmJobRingMask];
                __gm__ uint32_t* cp = (my_dom == 0u) ? &job->claim_dom0.value : &job->claim_dom1.value;
                if (MemOps::load32(cp) < kGmmClaimDoneSentinel) break;
                ++dom_scan_head[q];
            }
        }
        if (is_w0_multi || dom_scan_head[q] >= known_tail[q]) {
            const uint32_t t_now = MemOps::load32(&hdr->job_tail[q].value);
            if (t_now != known_tail[q]) {
                MemOps::barrier_ddr();
                known_tail[q] = t_now;
            }
        }
        if (scan_head[q] >= known_tail[q]) return false;

        auto load_cached_meta = [&](uint32_t seq, const __gm__ GmmBlockJob* job) __aicore__ -> const GmmBlockJobMeta& {
            if (q != last_meta_q || seq != last_meta_seq) {
                last_meta = load_block_job_meta<MemOps>(job);
                last_meta_q = q;
                last_meta_seq = seq;
            }
            return last_meta;
        };

        auto try_job_dom = [&](uint32_t seq, uint32_t d) __aicore__ -> bool {
            const uint32_t idx = seq & kGmmJobRingMask;
            auto* job = &hdr->jobs[q][idx];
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
                out_job_q = q;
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
                out_job_q = q;
                out_job_idx = idx;
                return true;
            }
            return false;
        };

        // Pass 0: Home Locality Domain with 2-way staggered probing (and stale-tail retry)
        for (uint32_t attempt = 0u; attempt < 2u; ++attempt) {
            const uint32_t avail_home = known_tail[q] - dom_scan_head[q];
            if (avail_home > 0u) {
                const uint32_t stagger = (avail_home >= 2u) ? (worker_id & 1u) : 0u;
                uint32_t seq = dom_scan_head[q] + stagger;
                for (uint32_t off = 0u; off < avail_home; ++off) {
                    if (try_job_dom(seq, my_dom)) return true;
                    if (++seq == known_tail[q]) seq = dom_scan_head[q];
                }
                if (!is_w0_multi) {
                    dom_scan_head[q] = known_tail[q];
                }
            }
            const uint32_t t_now = MemOps::load32(&hdr->job_tail[q].value);
            if (t_now == known_tail[q]) break;
            MemOps::barrier_ddr();
            known_tail[q] = t_now;
        }

        // Pass 1: Cross-domain work stealing when home domain has no remaining tiles
        const uint32_t other_dom = my_dom ^ 1u;
        if (!is_w0_multi) {
            while (scan_head[q] < dom_scan_head[q]) {
                auto* job = &hdr->jobs[q][scan_head[q] & kGmmJobRingMask];
                __gm__ uint32_t* ocp = (other_dom == 0u) ? &job->claim_dom0.value : &job->claim_dom1.value;
                if (MemOps::load32(ocp) < kGmmClaimDoneSentinel) break;
                ++scan_head[q];
                sync_cursor(false);
            }
        }
        for (uint32_t seq = scan_head[q]; seq < known_tail[q]; ++seq) {
            if (try_job_dom(seq, other_dom)) return true;
            if (!is_w0_multi && seq == scan_head[q] && seq < dom_scan_head[q]) {
                ++scan_head[q];
                sync_cursor(false);
            }
        }
        return false;
    };

    // Select preferred ring per hysteresis watermark flag; fall back to the other ring when empty.
    auto try_claim_tile = [&](GmmTask& out_task, uint32_t& out_job_q,
                              uint32_t& out_job_idx, bool is_w0_multi) __aicore__ -> bool {
        const uint32_t pref = MemOps::load32(&hdr->prefer_gmm2.value);
        const uint32_t first_q = (pref != 0u) ? kGmmQueueGmm2 : kGmmQueueGmm1;
        const uint32_t second_q = first_q ^ 1u;
        if (try_claim_from_queue(first_q, out_task, out_job_q, out_job_idx, is_w0_multi)) return true;
        if (try_claim_from_queue(second_q, out_task, out_job_q, out_job_idx, is_w0_multi)) return true;
        return false;
    };

    auto complete_tile = [&](const GmmDoneRecord& rec, uint32_t job_q, uint32_t job_idx, bool allow_defer) __aicore__ {
        __gm__ uint32_t* done_ptr = &hdr->jobs[job_q][job_idx].done_tiles.value;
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
            uint32_t job_q = 0u;
            uint32_t job_idx = 0u;
            if (can_work && try_claim_tile(task, job_q, job_idx, ng > 1u)) {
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
                complete_tile(rec, job_q, job_idx, false);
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
    uint32_t cur_job_q = 0u;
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
            if (!try_claim_tile(cur_task, cur_job_q, cur_job_idx, false)) {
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
                    if (shut == 2u || !try_claim_tile(cur_task, cur_job_q, cur_job_idx, false)) break;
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
        const uint32_t job_q = cur_job_q;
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
                    have_prefetched = try_claim_tile(cur_task, cur_job_q, cur_job_idx, false);
                });
        } else {
            executor.flush_pending();
        }

        // If prefetch did not run (CPU mock) or missed before a newly published job arrived,
        // try once more before flushing PIPE_FIX so FixSync still overlaps whenever work is ready.
        if (!stopped && !have_prefetched && rec.err_code == static_cast<uint32_t>(ErrorCode::kOk)) {
            have_prefetched = try_claim_tile(cur_task, cur_job_q, cur_job_idx, false);
        }
        complete_tile(rec, job_q, job_idx, have_prefetched);
    }

    executor.flush_pending();
    sync_cursor(true);
    if (MemOps::load32(&hdr->pool_shutdown.value) == 2u) {
        MemOps::barrier_ddr();
        MemOps::fetch_add32(&hdr->aborted_workers.value, 1u);
    }
}

}  // namespace deep_gemm::megamoe_pooled
