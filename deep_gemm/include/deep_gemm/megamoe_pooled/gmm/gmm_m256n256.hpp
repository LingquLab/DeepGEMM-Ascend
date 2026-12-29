#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// MegaMoE v2 Scheme A: GMM-internal 2-Block (M128x2) weight-sharing with N256
// half-slices (effectively M256xN256) with zero changes to Dispatch/Weights/SwiGLU/Combine
// or W4 weight layout.
//
// Activated at runtime via RunConfig::reserved bit 12 (kOptGmmM256N256Bit = 4096u).
// Falls back seamlessly to native 1-block M128xN512 execution for odd tails/singletons.

#include <cstdint>

#include <deep_gemm/megamoe_pooled/common.hpp>
#include <deep_gemm/megamoe_pooled/gmm/gmm_kernel.hpp>
#include <deep_gemm/megamoe_pooled/gmm/gmm_scheduler.hpp>

#ifdef __CCE__
#include <c_api/asc_simd.h>
#include <deep_gemm/ascend.hpp>
#endif

namespace deep_gemm::megamoe_pooled {

// -----------------------------------------------------------------------------
// Host + Device shared 2-block ring ABI & private layout
// -----------------------------------------------------------------------------

struct GmmJobShadow2B {
    uint32_t slot0;
    uint32_t gen0;
    uint32_t slot1;  // kNone for 1-block fallback
    uint32_t gen1;
    uint32_t layer;
    uint32_t num_tiles;
    uint32_t retired;
    uint32_t kind;
    uint32_t expert;
    uint32_t split_n;
    uint32_t pending_dom_mask;
    uint32_t reserved;
};

struct alignas(128) GmmPoolHeader2B {
    SignalSlot pool_shutdown;                    // 0 = active, 1 = normal exit, 2 = aborted
    SignalSlot job_tail;                         // Published monotonically by worker 0 / ext disp
    SignalSlot job_head;                         // Retired head published monotonically
    SignalSlot worker_err_flag;                  // Non-zero when any worker recorded an error
    SignalSlot aborted_workers;                  // Count of peer workers drained on abort exit
    SignalSlot idle_diag;                        // Packed (rg1|rg2<<8|wx<<16|de<<24)
    SignalSlot pending_work_dom0;                // Real-time unclaimed tiles on Dom 0 (Pool W dynamic split_n feedback)
    SignalSlot pending_work_dom1;                // Real-time unclaimed tiles on Dom 1 (Pool W dynamic split_n feedback)
    SignalSlot stat_local_routed;                // End-of-epoch total same-domain routed tiles executed
    SignalSlot stat_cross_routed;                // End-of-epoch total cross-domain stolen routed tiles executed
    SignalSlot stat_shared_steals;               // End-of-epoch total cross-domain stolen clean Shared tiles executed
    SignalSlot worker_cursor[kMaxAICores];       // Lazy worker scan_head (wraparound ABA guard)
    GmmWorkerErrorSlot worker_err[kMaxAICores];  // Error details (fault path only)
    GmmBlockJob jobs[kGmmJobRingCap];            // Line 0 (128 B) holds words[0..5]
    // Dispatcher private persistent scheduler state (zero-initialized before epoch):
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
    uint32_t pending_dom0_shadow;
    uint32_t pending_dom1_shadow;
    uint8_t w_ready_seen[2][kMaxLocalExperts];
    uint8_t w_dom_ready_mask[2][kMaxLocalExperts];
    uint8_t w_split_n[2][kMaxLocalExperts];
    uint8_t w_free_published[2][kMaxLocalExperts];
    GmmJobShadow2B job_shadow[kGmmJobRingCap];
};
static_assert(offsetof(GmmPoolHeader2B, pending_work_dom0) == kGmmHeaderPendingDom0Off);
static_assert(offsetof(GmmPoolHeader2B, pending_work_dom1) == kGmmHeaderPendingDom1Off);
static_assert(offsetof(GmmPoolHeader2B, stat_local_routed) == kGmmHeaderStatLocalRoutedOff);
static_assert(offsetof(GmmPoolHeader2B, stat_cross_routed) == kGmmHeaderStatCrossRoutedOff);
static_assert(offsetof(GmmPoolHeader2B, stat_shared_steals) == kGmmHeaderStatSharedStealsOff);

__aicore__ constexpr uint64_t gmm_private_bytes_2b(
    uint32_t num_block_slots, uint32_t num_local_experts, uint32_t max_n_slices
) {
    const uint64_t hdr = aligned(static_cast<uint64_t>(sizeof(GmmPoolHeader2B)), kRegionAlignBytes);
    const uint64_t blk = aligned(static_cast<uint64_t>(num_block_slots) * sizeof(BlockTrack), kRegionAlignBytes);
    const uint64_t exp = aligned(static_cast<uint64_t>(num_local_experts) * sizeof(ExpertTrack), kRegionAlignBytes);
    const uint64_t hd = aligned(static_cast<uint64_t>(num_block_slots) * max_n_slices * sizeof(SignalSlot),
                                kRegionAlignBytes);
    return hdr + blk + exp + hd;
}

__aicore__ constexpr uint64_t gmm_private_bytes_for_opt(
    uint32_t num_block_slots, uint32_t num_local_experts, uint32_t max_n_slices, uint32_t reserved_or_opt
) {
    if constexpr (kBlockM == 128u && kBlockN == 512u) {
        if ((reserved_or_opt & kOptGmmM256N256Bit) != 0u) {
            return gmm_private_bytes_2b(num_block_slots, num_local_experts, max_n_slices);
        }
    }
    return gmm_private_bytes(num_block_slots, num_local_experts);
}

__aicore__ inline uint32_t gmm2b_max_n_slices(const RunConfig& cfg) {
    const uint32_t a_max = cfg.shape.a_max();
    const uint32_t o = cfg.shape.num_z_slices();
    return a_max > o ? a_max : o;
}

__aicore__ inline __gm__ GmmPoolHeader2B* gmm2b_header_ptr(const RunConfig& cfg) {
    return region_ptr<GmmPoolHeader2B>(cfg.workspace_base, cfg.regions.g_private, 0u);
}

__aicore__ inline __gm__ BlockTrack* gmm2b_block_tracks_ptr(const RunConfig& cfg) {
    const uint64_t hdr = aligned(static_cast<uint64_t>(sizeof(GmmPoolHeader2B)), kRegionAlignBytes);
    return region_ptr<BlockTrack>(cfg.workspace_base, cfg.regions.g_private, hdr);
}

__aicore__ inline __gm__ ExpertTrack* gmm2b_expert_tracks_ptr(const RunConfig& cfg) {
    const uint64_t hdr = aligned(static_cast<uint64_t>(sizeof(GmmPoolHeader2B)), kRegionAlignBytes);
    const uint64_t blk = aligned(static_cast<uint64_t>(cfg.shape.num_block_slots) * sizeof(BlockTrack),
                                 kRegionAlignBytes);
    return region_ptr<ExpertTrack>(cfg.workspace_base, cfg.regions.g_private, hdr + blk);
}

__aicore__ inline __gm__ uint32_t* gmm2b_half_done_ptr(const RunConfig& cfg, uint32_t s0, uint32_t n_slice) {
    const uint64_t hdr = aligned(static_cast<uint64_t>(sizeof(GmmPoolHeader2B)), kRegionAlignBytes);
    const uint64_t blk = aligned(static_cast<uint64_t>(cfg.shape.num_block_slots) * sizeof(BlockTrack),
                                 kRegionAlignBytes);
    const uint64_t exp = aligned(static_cast<uint64_t>(cfg.shape.local_experts()) * sizeof(ExpertTrack),
                                 kRegionAlignBytes);
    const uint64_t idx = static_cast<uint64_t>(s0) * gmm2b_max_n_slices(cfg) + n_slice;
    return &region_ptr<SignalSlot>(cfg.workspace_base, cfg.regions.g_private,
                                   hdr + blk + exp + idx * sizeof(SignalSlot))->value;
}

// Avoid alignas(>8) on device stack structs (Bisheng 15.0.5 AIC stack alignment quirk).
struct GmmBlockJobMeta2B {
    uint32_t slot;
    uint32_t gen;
    uint32_t b;
    uint32_t expert;
    uint32_t first;
    uint32_t valid;
    uint32_t num_tiles;
    uint32_t split_n;
    uint32_t layer;
    uint32_t kind;
    uint32_t flags;
    uint32_t allow_w0;
    uint32_t is_paired;
    uint32_t slot1;
    uint32_t gen1;
    uint32_t b1;
    uint32_t first1;
    uint32_t valid1;
};

struct GmmTask2B {
    uint32_t slot;
    uint32_t gen;
    uint32_t b;
    uint32_t layer;
    uint32_t kind;
    uint32_t expert;
    uint32_t first;
    uint32_t valid;
    uint32_t n_slice;
    uint32_t half;
    uint32_t flags;
    uint32_t is_paired;
    uint32_t slot1;
    uint32_t gen1;
    uint32_t b1;
    uint32_t first1;
    uint32_t valid1;
};

template <typename MemOps>
__aicore__ inline void store_block_job_meta_2b(__gm__ GmmBlockJob* dst, const GmmBlockJobMeta2B& m) {
    const uint32_t meta = (m.valid & 0x1ffu) |
                          ((m.num_tiles & 0x7fu) << 9u) |
                          ((m.split_n & 0x7fu) << 16u) |
                          ((m.layer & 0x3u) << 23u) |
                          ((m.kind & 0x1u) << 25u) |
                          ((m.flags & 0xfu) << 26u) |
                          ((m.allow_w0 & 0x1u) << 30u) |
                          ((m.is_paired & 0x1u) << 31u);
    MemOps::store64(&dst->words[0], pack_u32_pair(m.slot, m.gen));
    MemOps::store64(&dst->words[1], pack_u32_pair(m.b, m.expert));
    MemOps::store64(&dst->words[2], pack_u32_pair(m.first, meta));
    if (m.is_paired != 0u) {
        MemOps::store64(&dst->words[3], pack_u32_pair(m.slot1, m.gen1));
        MemOps::store64(&dst->words[4], pack_u32_pair(m.first1, m.valid1));
        MemOps::store64(&dst->words[5], pack_u32_pair(m.b1, 0u));
    }
}

template <typename MemOps>
__aicore__ inline GmmBlockJobMeta2B load_block_job_meta_2b(const __gm__ GmmBlockJob* src) {
    GmmBlockJobMeta2B m{};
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
    m.is_paired = (meta >> 31u) & 0x1u;
    if (m.is_paired != 0u) {
        const uint64_t w3 = MemOps::load64(&src->words[3]);
        const uint64_t w4 = MemOps::load64(&src->words[4]);
        const uint64_t w5 = MemOps::load64(&src->words[5]);
        m.slot1 = static_cast<uint32_t>(w3);
        m.gen1 = static_cast<uint32_t>(w3 >> 32u);
        m.first1 = static_cast<uint32_t>(w4);
        m.valid1 = static_cast<uint32_t>(w4 >> 32u);
        m.b1 = static_cast<uint32_t>(w5);
    } else {
        m.slot1 = kNone;
        m.gen1 = 0u;
        m.first1 = 0u;
        m.valid1 = 0u;
        m.b1 = kNone;
    }
    return m;
}

// -----------------------------------------------------------------------------
// Decentralized 2-Block Pairing Dispatcher (Host + Device)
// -----------------------------------------------------------------------------

template <typename MemOps>
class GmmDispatcher2B {
public:
    const RunConfig& cfg;
    __gm__ GmmPoolHeader2B* hdr;
    __gm__ BlockTrack* blocks;
    __gm__ ExpertTrack* experts;
    uint32_t B;
    uint32_t L;
    uint32_t A_routed;
    uint32_t A_shared;
    uint32_t O;
    static constexpr uint32_t kFastMaskSlots = 256u;
    static constexpr uint32_t kFastMaskWords = kFastMaskSlots / 64u;
    uint32_t plan_scan_cursor = 0u;
    uint32_t next_b_slot = 0u;
    uint32_t next_b_gen = 1u;
    uint32_t abort_scan_cursor = 0u;
    uint32_t routed_gmm2_dispatched_ = 0u;
    bool external_dispatcher = false;
    uint64_t wait_x_mask_[kFastMaskWords] = {};
    uint64_t sh_g1_mask_[kFastMaskWords] = {};
    uint64_t sh_g2_mask_[kFastMaskWords] = {};
    uint64_t rt_g1_mask_[kFastMaskWords] = {};
    uint64_t rt_g2_mask_[kFastMaskWords] = {};
    uint64_t w_ready_mask_[2] = {0ull, 0ull};
    uint32_t slot_gen_[kFastMaskSlots] = {};
    uint16_t slot_exp_[kFastMaskSlots] = {};
    uint8_t slot_all_act_[kFastMaskSlots] = {};

    __aicore__ static inline void mask_set(uint64_t m[kFastMaskWords], uint32_t s) {
        if (s < kFastMaskSlots) m[s >> 6u] |= (1ull << (s & 63u));
    }
    __aicore__ static inline void mask_clr(uint64_t m[kFastMaskWords], uint32_t s) {
        if (s < kFastMaskSlots) m[s >> 6u] &= ~(1ull << (s & 63u));
    }
    __aicore__ static inline bool mask_any(const uint64_t m[kFastMaskWords]) {
        return (m[0] | m[1] | m[2] | m[3]) != 0ull;
    }
    __aicore__ void reset_fast_masks() {
        routed_gmm2_dispatched_ = 0u;
        for (uint32_t w = 0u; w < kFastMaskWords; ++w) {
            wait_x_mask_[w] = 0ull;
            sh_g1_mask_[w] = 0ull;
            sh_g2_mask_[w] = 0ull;
            rt_g1_mask_[w] = 0ull;
            rt_g2_mask_[w] = 0ull;
        }
        w_ready_mask_[0] = w_ready_mask_[1] = 0ull;
        const uint32_t lim = (B < kFastMaskSlots) ? B : kFastMaskSlots;
        for (uint32_t s = 0u; s < lim; ++s) {
            slot_gen_[s] = 1u;
            slot_exp_[s] = 0u;
            slot_all_act_[s] = 0u;
        }
    }

    __aicore__ GmmDispatcher2B(const RunConfig& run_cfg)
        : cfg(run_cfg),
          hdr(gmm2b_header_ptr(run_cfg)),
          blocks(gmm2b_block_tracks_ptr(run_cfg)),
          experts(gmm2b_expert_tracks_ptr(run_cfg)),
          B(run_cfg.shape.num_block_slots),
          L(run_cfg.shape.local_experts()),
          A_routed(run_cfg.shape.a_routed()),
          A_shared(run_cfg.shape.a_shared()),
          O(run_cfg.shape.num_z_slices()) {}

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

    __aicore__ bool stage_job_common(
        uint32_t s0, uint32_t s1, uint32_t layer, uint32_t num_n512, bool allow_w0,
        uint32_t& io_unclaimed_all, uint32_t& io_routed_queued
    ) {
        if (!can_push_job()) return false;
        const bool is_paired = (s1 != kNone);
        auto& bt0 = blocks[s0];
        const bool is_routed = (bt0.kind == static_cast<uint32_t>(BlockKind::kRouted));
        const uint32_t add_blks = is_paired ? 2u : 1u;

        uint32_t task_flags = 0u;
        if (is_routed && experts[bt0.expert].count_known != 0u) {
            const uint32_t prev_disp = (layer == 1u) ? experts[bt0.expert].w1_dispatched_blocks
                                                     : experts[bt0.expert].w2_dispatched_blocks;
            if (prev_disp + add_blks >= experts[bt0.expert].total_blocks) {
                task_flags |= static_cast<uint32_t>(GmmTaskFlags::kIsLastWeightReader);
            }
        }

        const uint32_t seq = hdr->job_tail_shadow;
        const uint32_t idx = seq & kGmmJobRingMask;
        const uint32_t num_tiles = is_paired ? (2u * num_n512) : num_n512;
        const bool l2_half_mode = (cfg.reserved & (kOptL2HalfStrictBit | kOptL2HalfElasticBit)) != 0u;
        const bool l2_elastic = (cfg.reserved & kOptL2HalfElasticBit) != 0u;
        uint32_t split_n = is_paired ? num_n512 : ((num_n512 + 1u) / 2u);
        uint32_t pend_mask = 0u;
        if (is_routed && bt0.expert < L) {
            const uint32_t l_idx = layer - 1u;
            const uint32_t pub_sp = hdr->w_split_n[l_idx][bt0.expert];
            if (l2_half_mode && pub_sp > 0u && pub_sp < num_n512) {
                split_n = is_paired ? (2u * pub_sp) : pub_sp;
            }
            if (l2_elastic) {
                const uint8_t dmask = hdr->w_dom_ready_mask[l_idx][bt0.expert];
                if ((dmask & 1u) == 0u && split_n > 0u) pend_mask |= 1u;
                if ((dmask & 2u) == 0u && num_tiles > split_n) pend_mask |= 2u;
            }
        }

        GmmBlockJobMeta2B m{};
        m.slot = s0;
        m.gen = bt0.expected_gen;
        m.b = bt0.b;
        m.expert = bt0.expert;
        m.first = bt0.first;
        m.valid = bt0.valid;
        m.num_tiles = num_tiles;
        m.split_n = split_n;
        m.layer = layer;
        m.kind = bt0.kind;
        m.flags = task_flags;
        m.allow_w0 = allow_w0 ? 1u : 0u;
        m.is_paired = is_paired ? 1u : 0u;
        if (is_paired) {
            auto& bt1 = blocks[s1];
            m.slot1 = s1;
            m.gen1 = bt1.expected_gen;
            m.b1 = bt1.b;
            m.first1 = bt1.first;
            m.valid1 = bt1.valid;
        } else {
            m.slot1 = kNone;
            m.gen1 = 0u;
            m.b1 = kNone;
            m.first1 = 0u;
            m.valid1 = 0u;
        }

        auto& job = hdr->jobs[idx];
        store_block_job_meta_2b<MemOps>(&job, m);
        MemOps::store32(&job.claim_dom0.value,
                        ((pend_mask & 1u) != 0u) ? kGmmClaimPendingW : (kGmmClaimDoneSentinel - split_n));
        MemOps::store32(&job.claim_dom1.value,
                        ((pend_mask & 2u) != 0u) ? kGmmClaimPendingW : (kGmmClaimDoneSentinel - (num_tiles - split_n)));
        MemOps::store32(&job.done_tiles.value, 0u);

        auto& sh = hdr->job_shadow[idx];
        sh.slot0 = s0;
        sh.gen0 = m.gen;
        sh.slot1 = m.slot1;
        sh.gen1 = m.gen1;
        sh.layer = layer;
        sh.num_tiles = num_tiles;
        sh.retired = 0u;
        sh.kind = bt0.kind;
        sh.expert = bt0.expert;
        sh.split_n = split_n;
        sh.pending_dom_mask = pend_mask;

        hdr->job_tail_shadow = seq + 1u;
        ++hdr->active_jobs;
        ++io_unclaimed_all;
        if (is_routed) {
            ++hdr->active_routed_jobs;
            ++io_routed_queued;
            if (layer == 1u) {
                experts[bt0.expert].w1_dispatched_blocks += add_blks;
            } else {
                experts[bt0.expert].w2_dispatched_blocks += add_blks;
                routed_gmm2_dispatched_ += add_blks;
            }
        }
        auto mark_slot = [&](uint32_t s) __aicore__ {
            if (layer == 1u) {
                --hdr->ready_gmm1_count;
                blocks[s].phase = static_cast<uint32_t>(BlockTrackPhase::kGmm1Inflight);
                if (is_routed) mask_clr(rt_g1_mask_, s);
                else mask_clr(sh_g1_mask_, s);
            } else {
                --hdr->ready_gmm2_count;
                blocks[s].phase = static_cast<uint32_t>(BlockTrackPhase::kGmm2Inflight);
                if (is_routed) mask_clr(rt_g2_mask_, s);
                else mask_clr(sh_g2_mask_, s);
            }
        };
        mark_slot(s0);
        if (is_paired) mark_slot(s1);
        return true;
    }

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
            const uint32_t def_split = ((layer == 0u ? A_routed : O) + 1u) / 2u;
            for (uint32_t e = 0u; e < L; ++e) {
                hdr->w_ready_seen[layer][e] = 0u;
                hdr->w_dom_ready_mask[layer][e] = 0u;
                hdr->w_split_n[layer][e] = static_cast<uint8_t>(def_split);
                hdr->w_free_published[layer][e] = 0u;
            }
        }
        hdr->pending_dom0_shadow = 0u;
        hdr->pending_dom1_shadow = 0u;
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
            uint32_t ready_sh[32];
            uint32_t n_ready = 0u;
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
                bt.phase = static_cast<uint32_t>(BlockTrackPhase::kReadyGmm1);
                ++hdr->ready_gmm1_count;
                ++hdr->discovered_blocks;
                if (s < kFastMaskSlots) {
                    slot_exp_[s] = 0xffffu;
                    slot_all_act_[s] = 0u;
                    slot_gen_[s] = 1u;
                    mask_set(sh_g1_mask_, s);
                }
                if (n_ready < 32u) ready_sh[n_ready++] = s;
            }
            uint32_t dummy_u = 0u, dummy_r = 0u;
            uint32_t i = 0u;
            for (; i + 1u < n_ready; i += 2u) {
                if (!stage_job_common(ready_sh[i], ready_sh[i + 1u], 1u, A_shared, true, dummy_u, dummy_r)) break;
            }
            if (i < n_ready) {
                const bool odd_final = ((early_sh & 1u) != 0u) && (hdr->discovered_blocks == early_sh);
                if (odd_final) {
                    stage_job_common(ready_sh[i], kNone, 1u, A_shared, true, dummy_u, dummy_r);
                }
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
            const uint32_t def_split = ((layer == 0u ? A_routed : O) + 1u) / 2u;
            for (uint32_t e = 0u; e < L; ++e) {
                hdr->w_ready_seen[layer][e] = 0u;
                hdr->w_dom_ready_mask[layer][e] = 0u;
                hdr->w_split_n[layer][e] = static_cast<uint8_t>(def_split);
                hdr->w_free_published[layer][e] = 0u;
            }
        }
        hdr->pending_dom0_shadow = 0u;
        hdr->pending_dom1_shadow = 0u;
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

    __aicore__ void maybe_publish_w_free(uint32_t layer_idx, uint32_t e) {
        if (e >= L || experts[e].count_known == 0u || hdr->w_free_published[layer_idx][e] != 0u) return;
        const uint32_t retired =
            (layer_idx == 0u) ? experts[e].w1_retired_blocks : experts[e].w2_retired_blocks;
        if (retired < experts[e].total_blocks) return;
        hdr->w_free_published[layer_idx][e] = 1u;
        const auto& free_reg = (layer_idx == 0u) ? cfg.regions.w1_free : cfg.regions.w2_free;
        if (free_reg.bytes >= static_cast<uint64_t>(e + 1u) * kSignalStrideBytes) {
            MemOps::barrier_ddr();
            MemOps::store32(signal_ptr(cfg.workspace_base, free_reg, e), 1u);
        }
    }

    __aicore__ bool retire_completed_jobs() {
        bool progressed = false;
        const uint32_t head = hdr->job_head_shadow;
        const uint32_t tail = hdr->job_tail_shadow;
        uint32_t pending_gdone_slots[64];
        uint32_t pending_gdone_gens[64];
        uint32_t pending_gdone_cnt = 0u;
        uint32_t pending_wfree_mask[2] = {0u, 0u};

        auto mark_w_free_pending = [&](uint32_t layer_idx, uint32_t e) __aicore__ {
            if (e >= L || experts[e].count_known == 0u || hdr->w_free_published[layer_idx][e] != 0u) return;
            const uint32_t retired =
                (layer_idx == 0u) ? experts[e].w1_retired_blocks : experts[e].w2_retired_blocks;
            if (retired < experts[e].total_blocks) return;
            hdr->w_free_published[layer_idx][e] = 1u;
            if (e < 32u) {
                pending_wfree_mask[layer_idx] |= (1u << e);
            } else {
                const auto& free_reg = (layer_idx == 0u) ? cfg.regions.w1_free : cfg.regions.w2_free;
                if (free_reg.bytes >= static_cast<uint64_t>(e + 1u) * kSignalStrideBytes) {
                    MemOps::barrier_ddr();
                    MemOps::store32(signal_ptr(cfg.workspace_base, free_reg, e), 1u);
                }
            }
        };

        auto retire_one_slot = [&](uint32_t slot, uint32_t gen, uint32_t layer) __aicore__ {
            if (slot >= B) return;
            auto& bt = blocks[slot];
            if (bt.expected_gen != gen) return;
            if (layer == 1u) {
                if (bt.kind == static_cast<uint32_t>(BlockKind::kRouted)) {
                    ++experts[bt.expert].w1_retired_blocks;
                    mark_w_free_pending(0u, bt.expert);
                    mask_set(rt_g2_mask_, slot);
                } else {
                    mask_set(sh_g2_mask_, slot);
                }
                bt.all_act_seen = 0u;
                if (slot < kFastMaskSlots) slot_all_act_[slot] = 0u;
                bt.phase = static_cast<uint32_t>(BlockTrackPhase::kReadyGmm2);
                ++hdr->ready_gmm2_count;
            } else if (layer == 2u) {
                if (bt.kind == static_cast<uint32_t>(BlockKind::kRouted)) {
                    ++experts[bt.expert].w2_retired_blocks;
                    mark_w_free_pending(1u, bt.expert);
                }
                if (pending_gdone_cnt < 64u) {
                    pending_gdone_slots[pending_gdone_cnt] = slot;
                    pending_gdone_gens[pending_gdone_cnt] = gen;
                    ++pending_gdone_cnt;
                } else {
                    MemOps::barrier_ddr();
                    MemOps::store32(signal_ptr(cfg.workspace_base, cfg.regions.g_done, slot), gen);
                }
                ++hdr->completed_blocks;
                const uint32_t next_g = bt.expected_gen + 1u;
                bt.expected_gen = next_g;
                if (slot < kFastMaskSlots) {
                    slot_gen_[slot] = next_g;
                    slot_all_act_[slot] = 0u;
                }
                bt.all_act_seen = 0u;
                bt.phase = static_cast<uint32_t>(BlockTrackPhase::kFree);
            }
        };

        auto retire_seq = [&](uint32_t seq) __aicore__ {
            const uint32_t idx = seq & kGmmJobRingMask;
            auto& sh = hdr->job_shadow[idx];
            sh.retired |= 1u;
            if (hdr->active_jobs > 0u) --hdr->active_jobs;
            if (sh.kind == static_cast<uint32_t>(BlockKind::kRouted) && hdr->active_routed_jobs > 0u) {
                --hdr->active_routed_jobs;
            }
            progressed = true;

            if (hdr->aborted != 0u) return;
            retire_one_slot(sh.slot0, sh.gen0, sh.layer);
            if (sh.slot1 != kNone) {
                retire_one_slot(sh.slot1, sh.gen1, sh.layer);
            }
        };

#ifdef __CCE__
        if (external_dispatcher && tail > head + 1u) {
            if ASCEND_IS_AIV {
                for (uint32_t base = head; base < tail; base += 32u) {
                    const uint32_t cnt = ((tail - base) < 32u) ? (tail - base) : 32u;
                    auto* ub_done = reinterpret_cast<__ubuf__ uint32_t*>(0u);
                    asc_vf_call<vf_gmm_load_job_done>(
                        cce::dim3(32u),
                        reinterpret_cast<__gm__ uint8_t*>(hdr->jobs),
                        base, cnt, kGmmJobRingMask,
                        static_cast<uint32_t>(sizeof(GmmBlockJob)),
                        static_cast<uint32_t>(offsetof(GmmBlockJob, done_tiles)),
                        ub_done);
                    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID7);
                    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID7);
                    asc_sync_data_barrier(DSB_UB);
                    __asm__ __volatile__("" ::: "memory");
                    for (uint32_t lane = 0u; lane < cnt; ++lane) {
                        const uint32_t seq = base + lane;
                        const auto& sh = hdr->job_shadow[seq & kGmmJobRingMask];
                        if ((sh.retired & 1u) != 0u) continue;
                        if (ub_done[lane] >= sh.num_tiles) {
                            retire_seq(seq);
                        }
                    }
                }
            } else {
                for (uint32_t seq = head; seq < tail; ++seq) {
                    const uint32_t idx = seq & kGmmJobRingMask;
                    auto& sh = hdr->job_shadow[idx];
                    if ((sh.retired & 1u) != 0u) continue;
                    if (MemOps::load32(&hdr->jobs[idx].done_tiles.value) < sh.num_tiles) continue;
                    retire_seq(seq);
                }
            }
        } else
#endif
        {
            for (uint32_t seq = head; seq < tail; ++seq) {
                const uint32_t idx = seq & kGmmJobRingMask;
                auto& sh = hdr->job_shadow[idx];
                if ((sh.retired & 1u) != 0u) continue;
                if (MemOps::load32(&hdr->jobs[idx].done_tiles.value) < sh.num_tiles) continue;
                retire_seq(seq);
            }
        }

        if (pending_gdone_cnt != 0u || pending_wfree_mask[0] != 0u || pending_wfree_mask[1] != 0u) {
            MemOps::barrier_ddr();
            for (uint32_t i = 0u; i < pending_gdone_cnt; ++i) {
                MemOps::store32(signal_ptr(cfg.workspace_base, cfg.regions.g_done, pending_gdone_slots[i]),
                                pending_gdone_gens[i]);
            }
            for (uint32_t layer_idx = 0u; layer_idx < 2u; ++layer_idx) {
                uint32_t wm = pending_wfree_mask[layer_idx];
                if (wm == 0u) continue;
                const auto& free_reg = (layer_idx == 0u) ? cfg.regions.w1_free : cfg.regions.w2_free;
                while (wm != 0u) {
                    const uint32_t e = static_cast<uint32_t>(__builtin_ctz(wm));
                    wm &= (wm - 1u);
                    if (free_reg.bytes >= static_cast<uint64_t>(e + 1u) * kSignalStrideBytes) {
                        MemOps::store32(signal_ptr(cfg.workspace_base, free_reg, e), 1u);
                    }
                }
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
                    if (experts[e].discovered_blocks > cnt) {
                        trigger_abort(ErrorCode::kInvalidParamOrRoute, ObjectKind::kLogicalBlock,
                                      e, cnt, experts[e].discovered_blocks);
                        return progressed;
                    }
                    maybe_publish_w_free(0u, e);
                    maybe_publish_w_free(1u, e);
                } else if (rep != 0u) {
                    trigger_abort(ErrorCode::kGenerationError, ObjectKind::kWeightSlot, e, cfg.epoch, rep);
                    return progressed;
                }
            }
        }

        const bool need_plan_poll = !(hdr->d_end_seen != 0u && hdr->discovered_blocks == hdr->nblocks);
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

        if (hdr->wait_x_count != 0u) {
            if (B <= kFastMaskSlots) {
                for (uint32_t w = 0u; w < kFastMaskWords; ++w) {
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

    __aicore__ void unlock_pending_dom_jobs(uint32_t layer_idx, uint32_t expert, uint32_t dom) {
        const uint32_t target_layer = layer_idx + 1u;
        const uint32_t dom_bit = 1u << dom;
        const uint32_t head = hdr->job_head_shadow;
        const uint32_t tail = hdr->job_tail_shadow;
        bool unlocked = false;
        for (uint32_t seq = head; seq < tail; ++seq) {
            const uint32_t idx = seq & kGmmJobRingMask;
            auto& sh = hdr->job_shadow[idx];
            if ((sh.retired & 1u) != 0u) continue;
            if ((sh.pending_dom_mask & dom_bit) == 0u) continue;
            if (sh.layer != target_layer || sh.expert != expert) continue;
            auto& job = hdr->jobs[idx];
            const uint32_t dom_cnt = (dom == 0u) ? sh.split_n : (sh.num_tiles - sh.split_n);
            __gm__ uint32_t* cp = (dom == 0u) ? &job.claim_dom0.value : &job.claim_dom1.value;
            MemOps::store32(cp, kGmmClaimDoneSentinel - dom_cnt);
            sh.pending_dom_mask &= ~dom_bit;
            unlocked = true;
        }
        if (unlocked) {
            MemOps::barrier_ddr();
        }
    }

    template <typename OnWeightEvt>
    __aicore__ bool advance_weight_pools_traced(OnWeightEvt&& on_evt) {
        bool progressed = false;
        const bool l2_elastic = (cfg.reserved & kOptL2HalfElasticBit) != 0u;
        for (uint32_t layer = 0u; layer < 2u; ++layer) {
            if (hdr->w_unknown[layer] == 0u) continue;
            const auto& ready_reg = (layer == 0u) ? cfg.regions.w1_ready : cfg.regions.w2_ready;
            const uint32_t n_tiles = (layer == 0u) ? A_routed : O;
            for (uint32_t e = 0u; e < L; ++e) {
                if (hdr->w_ready_seen[layer][e] != 0u) continue;
                __gm__ uint32_t* base = signal_ptr(cfg.workspace_base, ready_reg, e);
                const uint32_t wr = MemOps::load32(base + kWReadyWordFull);
                if (wr != 0u && wr != 1u) {
                    trigger_abort(ErrorCode::kGenerationError, ObjectKind::kWeightSlot,
                                  layer * L + e, 1u, wr);
                    return progressed;
                }
                if (l2_elastic) {
                    uint8_t cur_mask = hdr->w_dom_ready_mask[layer][e];
                    const uint32_t d0 = ((cur_mask & 1u) == 0u) ? MemOps::load32(base + kWReadyWordDom0) : 1u;
                    const uint32_t d1 = ((cur_mask & 2u) == 0u) ? MemOps::load32(base + kWReadyWordDom1) : 1u;
                    const bool new_d0 = ((cur_mask & 1u) == 0u) && (d0 == 1u || wr == 1u);
                    const bool new_d1 = ((cur_mask & 2u) == 0u) && (d1 == 1u || wr == 1u);
                    if (new_d0 || new_d1 || wr == 1u) {
                        MemOps::barrier_ddr();
                        const uint32_t sp_pub = MemOps::load32(base + kWReadyWordSplitPlus1);
                        if (sp_pub > 0u && (sp_pub - 1u) > 0u && (sp_pub - 1u) < n_tiles) {
                            hdr->w_split_n[layer][e] = static_cast<uint8_t>(sp_pub - 1u);
                        }
                        if (new_d0) {
                            cur_mask |= 1u;
                            hdr->w_dom_ready_mask[layer][e] = cur_mask;
                            unlock_pending_dom_jobs(layer, e, 0u);
                            if (e < 64u) w_ready_mask_[layer] |= (1ull << e);
                            progressed = true;
                        }
                        if (new_d1) {
                            cur_mask |= 2u;
                            hdr->w_dom_ready_mask[layer][e] = cur_mask;
                            unlock_pending_dom_jobs(layer, e, 1u);
                            if (e < 64u) w_ready_mask_[layer] |= (1ull << e);
                            progressed = true;
                        }
                        if (wr == 1u || (cur_mask & 3u) == 3u) {
                            hdr->w_dom_ready_mask[layer][e] = cur_mask | 7u;
                            hdr->w_ready_seen[layer][e] = 1u;
                            if (e < 64u) w_ready_mask_[layer] |= (1ull << e);
                            --hdr->w_unknown[layer];
                            on_evt(layer == 0u ? 8u : 9u, e, 1u, e);
                            progressed = true;
                        }
                    }
                    continue;
                }
                if (wr == 0u) continue;
                MemOps::barrier_ddr();
                const uint32_t sp_pub = MemOps::load32(base + kWReadyWordSplitPlus1);
                if (sp_pub > 0u && (sp_pub - 1u) > 0u && (sp_pub - 1u) < n_tiles) {
                    hdr->w_split_n[layer][e] = static_cast<uint8_t>(sp_pub - 1u);
                }
                hdr->w_dom_ready_mask[layer][e] = 7u;
                hdr->w_ready_seen[layer][e] = 1u;
                if (e < 64u) w_ready_mask_[layer] |= (1ull << e);
                --hdr->w_unknown[layer];
                on_evt(layer == 0u ? 8u : 9u, e, 1u, e);
                progressed = true;
            }
        }
        return progressed;
    }

    __aicore__ bool is_weight_ready_for_block(uint32_t layer_idx, uint32_t expert) const {
        if (expert < 64u) return (w_ready_mask_[layer_idx] & (1ull << expert)) != 0ull;
        if (expert >= L) return false;
        if ((cfg.reserved & kOptL2HalfElasticBit) != 0u) {
            return (hdr->w_dom_ready_mask[layer_idx][expert] & 3u) != 0u;
        }
        return hdr->w_ready_seen[layer_idx][expert] != 0u;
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

    __aicore__ void count_unclaimed_jobs_pair(
        uint32_t& out_all, uint32_t& out_routed,
        uint32_t& out_routed_dom0, uint32_t& out_routed_dom1
    ) {
        uint32_t all_cnt = 0u;
        uint32_t routed_cnt = 0u;
        uint32_t rt_d0 = 0u;
        uint32_t rt_d1 = 0u;
        uint32_t tiles_d0 = 0u;
        uint32_t tiles_d1 = 0u;
        const uint32_t head = hdr->job_head_shadow;
        const uint32_t tail = hdr->job_tail_shadow;
        for (uint32_t seq = head; seq < tail; ++seq) {
            const uint32_t idx = seq & kGmmJobRingMask;
            auto& sh = hdr->job_shadow[idx];
            if ((sh.retired & 3u) != 0u) continue;
            const auto* job = &hdr->jobs[idx];
            const uint32_t c0 = MemOps::load32(&job->claim_dom0.value);
            const uint32_t c1 = MemOps::load32(&job->claim_dom1.value);
            const bool u0 = (c0 < kGmmClaimDoneSentinel);
            const bool u1 = (c1 < kGmmClaimDoneSentinel);
            const bool p0 = (c0 == kGmmClaimPendingW) || ((sh.pending_dom_mask & 1u) != 0u);
            const bool p1 = (c1 == kGmmClaimPendingW) || ((sh.pending_dom_mask & 2u) != 0u);
            if (u0) tiles_d0 += (kGmmClaimDoneSentinel - c0);
            if (u1) tiles_d1 += (kGmmClaimDoneSentinel - c1);
            if (u0 || u1 || p0 || p1) {
                ++all_cnt;
                if (sh.kind == static_cast<uint32_t>(BlockKind::kRouted)) {
                    ++routed_cnt;
                    if (u0 || p0) ++rt_d0;
                    if (u1 || p1) ++rt_d1;
                }
            } else {
                sh.retired |= 2u;
            }
        }
        if (tiles_d0 != hdr->pending_dom0_shadow) {
            hdr->pending_dom0_shadow = tiles_d0;
            MemOps::store32(&hdr->pending_work_dom0.value, tiles_d0);
        }
        if (tiles_d1 != hdr->pending_dom1_shadow) {
            hdr->pending_dom1_shadow = tiles_d1;
            MemOps::store32(&hdr->pending_work_dom1.value, tiles_d1);
        }
        out_all = all_cnt;
        out_routed = routed_cnt;
        out_routed_dom0 = rt_d0;
        out_routed_dom1 = rt_d1;
    }

    __aicore__ bool publish_ready_jobs() {
        if (hdr->ready_gmm1_count == 0u && hdr->ready_gmm2_count == 0u) return false;
        const uint32_t Amax = cfg.shape.a_max();
        const uint32_t start_tail = hdr->job_tail_shadow;
        const bool l2_elastic = (cfg.reserved & kOptL2HalfElasticBit) != 0u;
        uint32_t unclaimed_all = 0u;
        uint32_t routed_queued = 0u;
        uint32_t routed_d0 = 0u;
        uint32_t routed_d1 = 0u;
        if (hdr->num_workers <= 1u) {
            routed_queued = hdr->active_routed_jobs;
            unclaimed_all = hdr->active_jobs;
        } else {
            count_unclaimed_jobs_pair(unclaimed_all, routed_queued, routed_d0, routed_d1);
            if (l2_elastic) {
                const uint32_t min_half = (routed_d0 < routed_d1) ? routed_d0 : routed_d1;
                const uint32_t ring_cap_half = kGmmJobRingCap / 2u;
                routed_queued = (hdr->active_routed_jobs < ring_cap_half) ? min_half : hdr->active_routed_jobs;
            }
        }

        const bool fast_mask = (B <= kFastMaskSlots);
        const bool all_discovered = (hdr->d_end_seen != 0u && hdr->discovered_blocks == hdr->nblocks);

        auto slot_act_ok = [&](uint32_t s, uint32_t num_a, bool& out_all_ok) __aicore__ -> bool {
            if (fast_mask) {
                if (slot_all_act_[s] != 0u) {
                    out_all_ok = true;
                    return true;
                }
                const uint32_t exp_g = slot_gen_[s];
                const uint32_t a0 = MemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.act_ready,
                                                              act_ready_flat_idx(s, 0u, Amax)));
                if (a0 == exp_g) {
                    const bool all_ok = external_dispatcher ? true : all_act_ready(s, exp_g, num_a, 1u);
                    if (all_ok) {
                        slot_all_act_[s] = 1u;
                        blocks[s].all_act_seen = 1u;
                    }
                    out_all_ok = all_ok;
                    return true;
                }
                out_all_ok = false;
                return false;
            }
            auto& bt = blocks[s];
            if (bt.all_act_seen != 0u) {
                out_all_ok = true;
                return true;
            }
            const uint32_t a0 = MemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.act_ready,
                                                          act_ready_flat_idx(s, 0u, Amax)));
            if (a0 == bt.expected_gen) {
                const bool all_ok = external_dispatcher ? true : all_act_ready(s, bt.expected_gen, num_a, 1u);
                if (all_ok) bt.all_act_seen = 1u;
                out_all_ok = all_ok;
                return true;
            }
            out_all_ok = false;
            return false;
        };

        auto can_wait_for_sibling = [&](bool is_routed, uint32_t expert, uint32_t layer) __aicore__ -> bool {
            if (unclaimed_all == 0u) return false;
            if (!is_routed) {
                return !all_discovered;
            }
            if (experts[expert].count_known != 0u) {
                const uint32_t disp = (layer == 1u) ? experts[expert].w1_dispatched_blocks
                                                    : experts[expert].w2_dispatched_blocks;
                return (disp + 1u < experts[expert].total_blocks);
            }
            return !all_discovered;
        };

        auto emit_pairs_or_singleton = [&](
            const uint32_t* slots, const uint8_t* allow_flags, uint32_t count,
            uint32_t layer, uint32_t num_n512, bool is_routed, uint32_t expert,
            uint32_t max_queued, uint32_t& io_budget
        ) __aicore__ -> bool {
            uint32_t i = 0u;
            for (; i + 1u < count && io_budget > 0u; i += 2u) {
                if (is_routed && routed_queued >= max_queued) return false;
                const bool a_ok = (allow_flags[i] != 0u) && (allow_flags[i + 1u] != 0u);
                if (!stage_job_common(slots[i], slots[i + 1u], layer, num_n512, a_ok,
                                      unclaimed_all, routed_queued)) {
                    return false;
                }
                io_budget = (io_budget > 2u) ? (io_budget - 2u) : 0u;
            }
            if (i < count && io_budget > 0u) {
                if (is_routed && routed_queued >= max_queued) return false;
                const bool wait_sib = can_wait_for_sibling(is_routed, expert, layer);
                if (!wait_sib) {
                    const bool a_ok = (allow_flags[i] != 0u);
                    if (!stage_job_common(slots[i], kNone, layer, num_n512, a_ok,
                                          unclaimed_all, routed_queued)) {
                        return false;
                    }
                    io_budget = (io_budget > 1u) ? (io_budget - 1u) : 0u;
                }
            }
            return true;
        };

        // Priority 1: Shared GMM1 (and Shared GMM2 when single-worker or slots are tight)
        const bool more_blocks_coming = !all_discovered;
        const uint32_t occupied_slots_pre =
            hdr->wait_x_count + hdr->ready_gmm1_count + hdr->ready_gmm2_count + hdr->active_jobs;
        const bool slots_tight_pre = more_blocks_coming && (B <= occupied_slots_pre + 4u);
        const bool shared_gmm2_p1 = (hdr->num_workers <= 1u) || slots_tight_pre;

        auto stage_shared_layer = [&](uint32_t layer, uint32_t max_jobs) __aicore__ {
            uint32_t slots[32];
            uint8_t allows[32];
            uint32_t cnt = 0u;
            const uint32_t num_n512 = (layer == 1u) ? A_shared : O;
            if (fast_mask) {
                const uint64_t* mask = (layer == 1u) ? sh_g1_mask_ : sh_g2_mask_;
                for (uint32_t w = 0u; w < kFastMaskWords && cnt < 32u; ++w) {
                    uint64_t rem = mask[w];
                    while (rem != 0ull && cnt < 32u) {
                        const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(rem));
                        rem &= (rem - 1ull);
                        const uint32_t s = (w << 6u) | bit;
                        bool a_ok = true;
                        if (layer == 2u && !slot_act_ok(s, A_shared, a_ok)) continue;
                        slots[cnt] = s;
                        allows[cnt] = a_ok ? 1u : 0u;
                        ++cnt;
                    }
                }
            } else {
                const uint32_t target_phase = static_cast<uint32_t>(
                    layer == 1u ? BlockTrackPhase::kReadyGmm1 : BlockTrackPhase::kReadyGmm2);
                for (uint32_t s = 0u; s < B && cnt < 32u; ++s) {
                    const auto& bt = blocks[s];
                    if (bt.kind != static_cast<uint32_t>(BlockKind::kShared) || bt.phase != target_phase) continue;
                    bool a_ok = true;
                    if (layer == 2u && !slot_act_ok(s, A_shared, a_ok)) continue;
                    slots[cnt] = s;
                    allows[cnt] = a_ok ? 1u : 0u;
                    ++cnt;
                }
            }
            if (cnt == 0u) return;
            uint32_t budget = (max_jobs >= 16u) ? cnt : (max_jobs * 2u);
            if (budget > cnt) budget = cnt;
            emit_pairs_or_singleton(slots, allows, cnt, layer, num_n512, false, kNone, 0u, budget);
        };

        if (cfg.shape.num_shared_experts != 0u) {
            if (hdr->ready_gmm1_count != 0u && (!fast_mask || mask_any(sh_g1_mask_))) {
                stage_shared_layer(1u, B);
            }
            if (shared_gmm2_p1 && hdr->ready_gmm2_count != 0u && (!fast_mask || mask_any(sh_g2_mask_))) {
                stage_shared_layer(2u, B);
            }
        }

        // Priority 2/3: Routed GMM1 & GMM2 with 2-block job caps
        const bool smooth_gmm2 = (hdr->num_workers > 1u) && ((cfg.reserved & 256u) == 0u);
        const uint32_t wm_hi = (smooth_gmm2 && ((cfg.reserved & 512u) != 0u)) ? 2u : (2u * kGmm2WatermarkHi);
        const uint32_t eff_g1_tiles = 2u * A_routed;
        const uint32_t min_wave_routed = (eff_g1_tiles != 0u)
            ? ((hdr->num_workers + eff_g1_tiles - 1u) / eff_g1_tiles) : 1u;
        const uint32_t auto_routed_cap = (hdr->num_workers <= 1u) ? 1u : (min_wave_routed + 2u);
        const uint32_t routed_cap = (kRoutedActiveCapOverride != 0u) ? kRoutedActiveCapOverride : auto_routed_cap;
        uint32_t gmm1_cap = routed_cap;
        if (smooth_gmm2 && kRoutedActiveCapOverride == 0u) {
            const uint32_t tight_cap = ((cfg.reserved & 1024u) != 0u) ? 1u : 2u;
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
                    for (uint32_t w = 0u; w < kFastMaskWords; ++w) {
                        uint64_t rem = rt_g2_mask_[w];
                        while (rem != 0ull) {
                            const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(rem));
                            rem &= (rem - 1ull);
                            const uint32_t s = (w << 6u) | bit;
                            if (!is_weight_ready_for_block(1u, slot_exp_[s])) continue;
                            bool a_ok = false;
                            if (slot_act_ok(s, A_routed, a_ok)) ++cnt;
                        }
                    }
                    return cnt;
                }
                for (uint32_t s = 0u; s < B; ++s) {
                    const auto& bt = blocks[s];
                    if (bt.kind != static_cast<uint32_t>(BlockKind::kRouted) ||
                        bt.phase != static_cast<uint32_t>(BlockTrackPhase::kReadyGmm2)) continue;
                    if (!is_weight_ready_for_block(1u, bt.expert)) continue;
                    bool a_ok = false;
                    if (slot_act_ok(s, A_routed, a_ok)) ++cnt;
                }
                return cnt;
            };

            auto publish_routed_gmm2 = [&](uint32_t& io_runnable) __aicore__ {
                if (hdr->ready_gmm2_count == 0u || io_runnable == 0u) return;
                uint32_t slots[32];
                uint8_t allows[32];
                for (uint32_t e = 0u; e < L && routed_queued < routed_cap && io_runnable > 0u; ++e) {
                    if (!is_weight_ready_for_block(1u, e)) continue;
                    uint32_t cnt = 0u;
                    if (fast_mask) {
                        if (!mask_any(rt_g2_mask_)) return;
                        for (uint32_t w = 0u; w < kFastMaskWords && cnt < 32u; ++w) {
                            uint64_t rem = rt_g2_mask_[w];
                            while (rem != 0ull && cnt < 32u) {
                                const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(rem));
                                rem &= (rem - 1ull);
                                const uint32_t s = (w << 6u) | bit;
                                if (slot_exp_[s] != e) continue;
                                bool a_ok = false;
                                if (!slot_act_ok(s, A_routed, a_ok)) continue;
                                slots[cnt] = s;
                                allows[cnt] = a_ok ? 1u : 0u;
                                ++cnt;
                            }
                        }
                    } else {
                        for (uint32_t s = 0u; s < B && cnt < 32u; ++s) {
                            const auto& bt = blocks[s];
                            if (bt.kind != static_cast<uint32_t>(BlockKind::kRouted) ||
                                bt.phase != static_cast<uint32_t>(BlockTrackPhase::kReadyGmm2) ||
                                bt.expert != e) continue;
                            bool a_ok = false;
                            if (!slot_act_ok(s, A_routed, a_ok)) continue;
                            slots[cnt] = s;
                            allows[cnt] = a_ok ? 1u : 0u;
                            ++cnt;
                        }
                    }
                    if (cnt == 0u) continue;
                    uint32_t budget = io_runnable;
                    if (!emit_pairs_or_singleton(slots, allows, cnt, 2u, O, true, e, routed_cap, budget)) {
                        io_runnable = budget;
                        return;
                    }
                    io_runnable = budget;
                }
            };

            auto publish_routed_gmm1_for_expert = [&](uint32_t e, uint32_t max_queued) __aicore__ {
                if (e >= L || !is_weight_ready_for_block(0u, e)) return;
                uint32_t slots[32];
                uint8_t allows[32];
                uint32_t cnt = 0u;
                if (fast_mask) {
                    if (!mask_any(rt_g1_mask_)) return;
                    for (uint32_t w = 0u; w < kFastMaskWords && cnt < 32u; ++w) {
                        uint64_t rem = rt_g1_mask_[w];
                        while (rem != 0ull && cnt < 32u) {
                            const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(rem));
                            rem &= (rem - 1ull);
                            const uint32_t s = (w << 6u) | bit;
                            if (slot_exp_[s] != e) continue;
                            slots[cnt] = s;
                            allows[cnt] = 1u;
                            ++cnt;
                        }
                    }
                } else {
                    for (uint32_t s = 0u; s < B && cnt < 32u; ++s) {
                        const auto& bt = blocks[s];
                        if (bt.kind != static_cast<uint32_t>(BlockKind::kRouted) ||
                            bt.phase != static_cast<uint32_t>(BlockTrackPhase::kReadyGmm1) ||
                            bt.expert != e) continue;
                        slots[cnt] = s;
                        allows[cnt] = 1u;
                        ++cnt;
                    }
                }
                if (cnt == 0u) return;
                uint32_t budget = cnt;
                emit_pairs_or_singleton(slots, allows, cnt, 1u, A_routed, true, e, max_queued, budget);
            };

            uint32_t runnable_gmm2 = probe_runnable_routed_gmm2();

            const bool multi_tail_drain =
                (hdr->num_workers > 1u && hdr->d_end_seen != 0u &&
                 hdr->ready_gmm1_count > 0u &&
                 (smooth_gmm2
                     ? (hdr->ready_gmm1_count <= 4u && hdr->gmm2_burst_active == 0u && runnable_gmm2 < wm_hi)
                     : (hdr->ready_gmm1_count <= 8u)));
            if (multi_tail_drain) {
                for (uint32_t e = 0u; e < L && hdr->ready_gmm1_count != 0u &&
                                      routed_queued < routed_cap; ++e) {
                    publish_routed_gmm1_for_expert(e, routed_cap);
                }
                hdr->gmm2_burst_active = 0u;
            }

            const uint32_t effective_wm_hi =
                (smooth_gmm2 && routed_gmm2_dispatched_ < 4u) ? 2u : wm_hi;
            if (!multi_tail_drain) {
                if (hdr->gmm2_burst_active == 0u) {
                    if (runnable_gmm2 >= effective_wm_hi) {
                        hdr->gmm2_burst_active = 1u;
                    }
                } else if (runnable_gmm2 == 0u) {
                    hdr->gmm2_burst_active = 0u;
                }

                if (hdr->gmm2_burst_active != 0u && routed_queued < routed_cap) {
                    publish_routed_gmm2(runnable_gmm2);
                    if (runnable_gmm2 == 0u) {
                        hdr->gmm2_burst_active = 0u;
                    }
                }
            }

            if (hdr->gmm2_burst_active == 0u && hdr->ready_gmm1_count != 0u &&
                routed_queued < gmm1_cap) {
                for (uint32_t e = 0u; e < L && hdr->ready_gmm1_count != 0u &&
                                      routed_queued < gmm1_cap; ++e) {
                    publish_routed_gmm1_for_expert(e, gmm1_cap);
                }
            }

            if (runnable_gmm2 > 0u && routed_queued < routed_cap &&
                (routed_queued < gmm1_cap || hdr->ready_gmm1_count == 0u)) {
                publish_routed_gmm2(runnable_gmm2);
            }
        }

        // Priority 4: Routed-first Shared GMM2 full-wave fill-in + tail wave packing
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
            const uint32_t eff_o_tiles = 2u * O;
            const uint32_t shared_gmm2_wave = (eff_o_tiles != 0u)
                ? ((hdr->num_workers + eff_o_tiles - 1u) / eff_o_tiles) : 1u;
            const uint32_t shared_cap = all_routed_gmm2_dispatched ? B : shared_gmm2_wave;
            const bool tail_fill_shared =
                (hdr->d_end_seen != 0u && hdr->discovered_blocks == hdr->nblocks &&
                 hdr->wait_x_count == 0u && hdr->ready_gmm1_count == 0u &&
                 unclaimed_all < shared_gmm2_wave);
            if (all_routed_gmm2_dispatched || tail_fill_shared ||
                (routed_queued == 0u && unclaimed_all < shared_cap)) {
                const uint32_t avail_jobs = all_routed_gmm2_dispatched
                    ? B : (shared_cap > unclaimed_all ? (shared_cap - unclaimed_all) : 0u);
                if (avail_jobs > 0u) {
                    stage_shared_layer(2u, avail_jobs);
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
};

template <typename MemOps>
__aicore__ inline void run_gmm_dispatcher_worker_2b(
    const RunConfig& cfg, bool publish_idle_diag = false
) {
    GmmDispatcher2B<MemOps> dispatcher(cfg);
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
__aicore__ inline void run_gmm_worker_2b(
    const RunConfig& cfg, uint32_t worker_id, TileExecutor& executor,
    bool external_dispatcher = false
) {
    auto* hdr = gmm2b_header_ptr(cfg);
    auto* const local_stop_sig = signal_ptr(cfg.workspace_base, cfg.regions.local_stop, 0u);
    const uint32_t ng = cfg.pool_map.pool_size[static_cast<uint32_t>(PoolId::kG)];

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
    const uint32_t min_dom0 = (!external_dispatcher && ng > 1u) ? 2u : 1u;
    const bool dual_dom_aic = (dom0_workers >= min_dom0) && (dom1_workers >= 1u);
    const bool l2_strict = dual_dom_aic && ((cfg.reserved & kOptL2HalfStrictBit) != 0u) &&
                           ((cfg.reserved & kOptL2HalfElasticBit) == 0u);
    const bool l2_elastic = dual_dom_aic && ((cfg.reserved & kOptL2HalfElasticBit) != 0u);

    uint32_t scan_head = 0u;
    uint32_t dom_scan_head = 0u;
    uint32_t known_tail = 0u;
    uint32_t published_cursor = 0u;
    uint32_t stat_local_rt = 0u;
    uint32_t stat_cross_rt = 0u;
    uint32_t stat_sh_steal = 0u;

    auto flush_worker_stats = [&]() __aicore__ {
        if (stat_local_rt != 0u) MemOps::fetch_add32(&hdr->stat_local_routed.value, stat_local_rt);
        if (stat_cross_rt != 0u) MemOps::fetch_add32(&hdr->stat_cross_routed.value, stat_cross_rt);
        if (stat_sh_steal != 0u) MemOps::fetch_add32(&hdr->stat_shared_steals.value, stat_sh_steal);
        stat_local_rt = stat_cross_rt = stat_sh_steal = 0u;
    };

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
    GmmBlockJobMeta2B last_meta{};

    auto fill_task = [&](const GmmBlockJobMeta2B& m, uint32_t tile_id, GmmTask2B& out_task) __aicore__ {
        out_task.slot = m.slot;
        out_task.gen = m.gen;
        out_task.b = m.b;
        out_task.layer = m.layer;
        out_task.kind = m.kind;
        out_task.expert = m.expert;
        out_task.first = m.first;
        out_task.valid = m.valid;
        out_task.flags = m.flags;
        out_task.is_paired = m.is_paired;
        if (m.is_paired != 0u) {
            out_task.n_slice = tile_id >> 1u;
            out_task.half = tile_id & 1u;
            out_task.slot1 = m.slot1;
            out_task.gen1 = m.gen1;
            out_task.b1 = m.b1;
            out_task.first1 = m.first1;
            out_task.valid1 = m.valid1;
        } else {
            out_task.n_slice = tile_id;
            out_task.half = 0u;
            out_task.slot1 = kNone;
            out_task.gen1 = 0u;
            out_task.b1 = kNone;
            out_task.first1 = 0u;
            out_task.valid1 = 0u;
        }
    };

    auto try_claim_tile = [&](GmmTask2B& out_task, uint32_t& out_job_idx, bool is_w0_multi) __aicore__ -> bool {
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
                const uint32_t cv = MemOps::load32(cp);
                if (cv < kGmmClaimDoneSentinel || cv == kGmmClaimPendingW) break;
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

        auto load_cached_meta = [&](uint32_t seq, const __gm__ GmmBlockJob* job) __aicore__ -> const GmmBlockJobMeta2B& {
            if (seq != last_meta_seq) {
                last_meta = load_block_job_meta_2b<MemOps>(job);
                last_meta_seq = seq;
            }
            return last_meta;
        };

        auto try_job_dom = [&](uint32_t seq, uint32_t d, bool only_shared, bool is_steal) __aicore__ -> bool {
            const uint32_t idx = seq & kGmmJobRingMask;
            auto* job = &hdr->jobs[idx];
            __gm__ uint32_t* claim_ptr = (d == 0u) ? &job->claim_dom0.value : &job->claim_dom1.value;
            if (MemOps::load32(claim_ptr) >= kGmmClaimDoneSentinel) return false;
            if (is_w0_multi || only_shared) {
                const GmmBlockJobMeta2B& m = load_cached_meta(seq, job);
                if (is_w0_multi && m.allow_w0 == 0u) return false;
                if (only_shared && m.kind != static_cast<uint32_t>(BlockKind::kShared)) return false;
                const uint32_t raw = MemOps::fetch_add32(claim_ptr, 1u);
                if (raw >= kGmmClaimDoneSentinel) return false;
                const uint32_t dom_cnt = (d == 0u) ? m.split_n : (m.num_tiles - m.split_n);
                const uint32_t dom_base = (d == 0u) ? 0u : m.split_n;
                fill_task(m, dom_base + (raw - (kGmmClaimDoneSentinel - dom_cnt)), out_task);
                if (is_steal) out_task.flags |= static_cast<uint32_t>(GmmTaskFlags::kIsCrossDomainSteal);
                out_job_idx = idx;
                if (m.kind == static_cast<uint32_t>(BlockKind::kRouted)) {
                    if (is_steal) ++stat_cross_rt;
                    else ++stat_local_rt;
                } else if (is_steal) {
                    ++stat_sh_steal;
                }
                return true;
            }
            const uint32_t raw = MemOps::fetch_add32(claim_ptr, 1u);
            if (raw < kGmmClaimDoneSentinel) {
                const GmmBlockJobMeta2B& m = load_cached_meta(seq, job);
                const uint32_t dom_cnt = (d == 0u) ? m.split_n : (m.num_tiles - m.split_n);
                const uint32_t dom_base = (d == 0u) ? 0u : m.split_n;
                fill_task(m, dom_base + (raw - (kGmmClaimDoneSentinel - dom_cnt)), out_task);
                if (is_steal) out_task.flags |= static_cast<uint32_t>(GmmTaskFlags::kIsCrossDomainSteal);
                out_job_idx = idx;
                if (m.kind == static_cast<uint32_t>(BlockKind::kRouted)) {
                    if (is_steal) ++stat_cross_rt;
                    else ++stat_local_rt;
                } else if (is_steal) {
                    ++stat_sh_steal;
                }
                return true;
            }
            return false;
        };

        bool saw_pending_home = false;
        for (uint32_t attempt = 0u; attempt < 2u; ++attempt) {
            const uint32_t avail_home = known_tail - dom_scan_head;
            if (avail_home > 0u) {
                saw_pending_home = false;
                const uint32_t stagger = (avail_home >= 2u) ? (worker_id & 1u) : 0u;
                uint32_t seq = dom_scan_head + stagger;
                for (uint32_t off = 0u; off < avail_home; ++off) {
                    auto* job = &hdr->jobs[seq & kGmmJobRingMask];
                    __gm__ uint32_t* cp = (my_dom == 0u) ? &job->claim_dom0.value : &job->claim_dom1.value;
                    if (MemOps::load32(cp) == kGmmClaimPendingW) {
                        saw_pending_home = true;
                    } else if (try_job_dom(seq, my_dom, false, false)) {
                        return true;
                    }
                    if (++seq == known_tail) seq = dom_scan_head;
                }
                if (!is_w0_multi && !saw_pending_home) {
                    dom_scan_head = known_tail;
                }
            }
            const uint32_t t_now = MemOps::load32(&hdr->job_tail.value);
            if (t_now == known_tail) break;
            MemOps::barrier_ddr();
            known_tail = t_now;
        }

        if (l2_strict) {
            if (!is_w0_multi && dom_scan_head > scan_head) {
                scan_head = dom_scan_head;
                sync_cursor(false);
            }
            return false;
        }

        const uint32_t other_dom = my_dom ^ 1u;
        if (!is_w0_multi) {
            while (scan_head < dom_scan_head) {
                auto* job = &hdr->jobs[scan_head & kGmmJobRingMask];
                __gm__ uint32_t* ocp = (other_dom == 0u) ? &job->claim_dom0.value : &job->claim_dom1.value;
                const uint32_t ov = MemOps::load32(ocp);
                if (ov < kGmmClaimDoneSentinel || ov == kGmmClaimPendingW) break;
                ++scan_head;
                sync_cursor(false);
            }
        }
        if (l2_elastic) {
            for (uint32_t seq = scan_head; seq < known_tail; ++seq) {
                if (try_job_dom(seq, other_dom, true, true)) return true;
            }
            const uint32_t peer_pending = MemOps::load32(
                other_dom == 0u ? &hdr->pending_work_dom0.value : &hdr->pending_work_dom1.value);
            if (peer_pending >= kElasticTailStealMinTiles && known_tail > scan_head) {
                for (uint32_t seq = known_tail; seq > scan_head; --seq) {
                    if (try_job_dom(seq - 1u, other_dom, false, true)) return true;
                }
            }
            return false;
        }
        for (uint32_t seq = scan_head; seq < known_tail; ++seq) {
            if (try_job_dom(seq, other_dom, false, true)) return true;
            if (!is_w0_multi && seq == scan_head && seq < dom_scan_head) {
                auto* job = &hdr->jobs[seq & kGmmJobRingMask];
                __gm__ uint32_t* ocp = (other_dom == 0u) ? &job->claim_dom0.value : &job->claim_dom1.value;
                if (MemOps::load32(ocp) != kGmmClaimPendingW) {
                    ++scan_head;
                    sync_cursor(false);
                }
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
        if (!allow_defer || !executor.try_attach_deferred_done_atomic(done_ptr)) {
            executor.flush_pending();
            MemOps::barrier_ddr();
            MemOps::fetch_add32(done_ptr, 1u);
        }
    };

    if (!external_dispatcher && worker_id == 0u) {
        GmmDispatcher2B<MemOps> dispatcher(cfg);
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

            const bool w0_dedicated = (cfg.reserved & 4u) != 0u;
            const bool can_work = (ng == 1u) || (!w0_dedicated && hdr->active_jobs >= 2u);
            GmmTask2B task{};
            uint32_t job_idx = 0u;
            if (can_work && try_claim_tile(task, job_idx, ng > 1u)) {
                idle_spins = 0u;
                GmmDoneRecord rec{};
                rec.slot = task.slot;
                rec.gen = task.gen;
                rec.layer = task.layer;
                rec.n_tile = task.n_slice;
                rec.err_code = static_cast<uint32_t>(ErrorCode::kOk);

                executor.execute_with_prefetch(cfg, task, rec, [&]() __aicore__ -> bool {
                    return MemOps::load32(local_stop_sig) == cfg.epoch ||
                           MemOps::load32(&hdr->pool_shutdown.value) == 2u ||
                           any_abort_active<MemOps>(cfg);
                }, []() __aicore__ {});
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
        flush_worker_stats();
        sync_cursor(true);
        return;
    }

    bool have_prefetched = false;
    GmmTask2B cur_task{};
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
        if (wait_w1 && wait_w2) return 3u;
        if (wait_w1) return 1u;
        if (wait_w2) return 2u;
        if (wx > 0u || de == 0u) return 4u;
        return 5u;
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

        const GmmTask2B task = cur_task;
        const uint32_t job_idx = cur_job_idx;
        have_prefetched = false;

        GmmDoneRecord rec{};
        rec.slot = task.slot;
        rec.gen = task.gen;
        rec.layer = task.layer;
        rec.n_tile = task.n_slice;
        rec.err_code = static_cast<uint32_t>(ErrorCode::kOk);

        const bool check_stop = ((tiles_executed & 3u) == 0u);
        ++tiles_executed;
        const bool stopped = check_stop && (MemOps::load32(local_stop_sig) == cfg.epoch);
        if (!stopped) {
            executor.execute_with_prefetch(
                cfg, task, rec,
                [&]() __aicore__ -> bool {
                    return MemOps::load32(&hdr->pool_shutdown.value) == 2u ||
                           MemOps::load32(local_stop_sig) == cfg.epoch;
                },
                [&]() __aicore__ {
                    have_prefetched = try_claim_tile(cur_task, cur_job_idx, false);
                });
        } else {
            executor.flush_pending();
        }

        if (!stopped && !have_prefetched && rec.err_code == static_cast<uint32_t>(ErrorCode::kOk)) {
            have_prefetched = try_claim_tile(cur_task, cur_job_idx, false);
        }
        complete_tile(rec, job_idx, have_prefetched);
    }

    executor.flush_pending();
    flush_worker_stats();
    sync_cursor(true);
    if (MemOps::load32(&hdr->pool_shutdown.value) == 2u) {
        MemOps::barrier_ddr();
        MemOps::fetch_add32(&hdr->aborted_workers.value, 1u);
    }
}

// -----------------------------------------------------------------------------
// Ascend A5 AIC 2-Block (M128x2 x N256) Serpentine 2x2 Tile Executor
// -----------------------------------------------------------------------------

#ifdef __CCE__

#if (DEEP_GEMM_POOLED_BLOCK_M == 128u) && (DEEP_GEMM_POOLED_BLOCK_N == 512u)

template <bool kEnableTrace = false>
class AicTileExecutor2B {
public:
    static constexpr uint32_t kNumL1Stages = 3u;
    static constexpr uint32_t kNumSFStages = 4u;
    static constexpr uint32_t kHalfN = 256u;
    static constexpr uint32_t kMadM = kBlockM;   // 128
    static constexpr uint32_t kMadN = 128u;
    static constexpr uint32_t kMadK = kBlockK;   // 256
    static constexpr uint32_t kSFPairsPerKBlock = kBlockK / MX_SF_DIVISOR;  // 4
    static constexpr uint32_t kSFPairsPerChunk2B = 16u;

    static_assert(kBlockM == 128u && kBlockN == 512u && kBlockK == 256u);
    static_assert(kMadM * kMadK <= L0ASizeBytes / 2u);
    static_assert(kMadN * kMadK <= L0BSizeBytes / 2u);
    static_assert(4u * kMadM * kMadN * sizeof(float) <= L0CSizeBytes);

    // 4 dedicated L0 events: 0=L0A[0], 1=L0A[1], 2=L0B[0], 3=L0B[1]
    static constexpr PipeEvent<PIPE_MTE1, PIPE_M> kL0Full{0u};
    static constexpr PipeEvent<PIPE_M, PIPE_MTE1> kL0Empty{0u};
    static constexpr PipeEvent<PIPE_MTE2, PIPE_MTE1> kL1AFull{0u};
    static constexpr PipeEvent<PIPE_MTE2, PIPE_MTE1> kSFFull{kNumL1Stages};
    static constexpr PipeEvent<PIPE_MTE1, PIPE_MTE2> kL1AEmpty{0u};
    static constexpr PipeEvent<PIPE_MTE1, PIPE_MTE2> kSFEmpty{kNumL1Stages};
    static constexpr PipeEvent<PIPE_MTE2, PIPE_S> kMte2Retire{0u};

    // 2-block M128x2 x N256 L1 layout (448 KiB <= 512 KiB)
    static constexpr l1_ptr<float8_e4m3_t, Major::K> kL1A0{kBlockM, kBlockK, 0u};
    static constexpr l1_ptr<float8_e4m3_t, Major::K> kL1A1{kBlockM, kBlockK, kL1A0.offset(kNumL1Stages)};
    static constexpr l1_ptr<float8_e4m3_t, Major::K> kL1B256{kHalfN, kBlockK, kL1A1.offset(kNumL1Stages)};
    static constexpr l1_ptr<int16_t> kL1SFA0{kBlockM, kSFPairsPerChunk2B, kL1B256.offset(kNumL1Stages)};
    static constexpr l1_ptr<int16_t> kL1SFA1{kBlockM, kSFPairsPerChunk2B, kL1SFA0.offset(kNumSFStages)};
    static constexpr l1_ptr<int16_t> kL1SFB256{kHalfN, kSFPairsPerChunk2B, kL1SFA1.offset(kNumSFStages)};
    static_assert(kL1SFB256.offset(kNumSFStages) <= L1SizeBytes, "2B L1 buffer overflow");

    // 1-block M128 x N512 fallback L1 layout (500 KiB <= 512 KiB, isolated via PIPE_ALL on mode switch)
    static constexpr l1_ptr<float8_e4m3_t, Major::K> kL1A_1b{kBlockM, kBlockK, 0u};
    static constexpr l1_ptr<float8_e4m3_t, Major::K> kL1B_1b{kBlockN, kBlockK, kL1A_1b.offset(kNumL1Stages)};
    static constexpr l1_ptr<int16_t> kL1SFA_1b{kBlockM, kSFPairsPerKBlock, kL1B_1b.offset(kNumL1Stages)};
    static constexpr l1_ptr<int16_t> kL1SFB_1b{kBlockN, kSFPairsPerKBlock, kL1SFA_1b.offset(kNumSFStages)};
    static_assert(kL1SFB_1b.offset(kNumSFStages) <= L1SizeBytes, "1B fallback L1 buffer overflow");

private:
    struct PendingFix2B {
        bool active = false;
        bool is_linear1 = false;
        bool is_paired = false;
        uint32_t slot0 = 0u;
        uint32_t slot1 = kNone;
        __gm__ uint32_t* sig_ptr0 = nullptr;
        uint32_t val0 = 0u;
        __gm__ uint32_t* sig_ptr1 = nullptr;
        uint32_t val1 = 0u;
        __gm__ uint32_t* half_done_ptr = nullptr;
        __gm__ uint32_t* done_sig = nullptr;
        event_t evt = static_cast<event_t>(0);
    };

    struct ShapeCache {
        bool valid = false;
        uint32_t H = 0u;
        uint32_t H_sf = 0u;
        uint32_t I = 0u;
        uint32_t F = 0u;
        uint32_t Jmax = 0u;
        uint32_t Amax = 0u;
        uint32_t A_routed = 0u;
        uint32_t A_shared = 0u;
        uint32_t O = 0u;
    };

    GmmTrace<kEnableTrace> trace_;
    uint32_t l1_stage_idx_ = 0u;
    uint32_t sf_stage_idx_ = 0u;
    uint32_t next_b_start_ = 0u;
    uint32_t fix_evt_toggle_ = 0u;
    int8_t last_mode_ = -1;  // -1 = unset, 0 = 1B, 1 = 2B
    PendingFix2B pending_fix_{};
    ShapeCache shape_cache_{};

    __aicore__ inline event_t next_fix_event() {
        const event_t ev = static_cast<event_t>(fix_evt_toggle_);
        fix_evt_toggle_ ^= 1u;
        return ev;
    }

    __aicore__ inline void ensure_shape_cache(const RunConfig& cfg) {
        if (shape_cache_.valid) return;
        shape_cache_.H = cfg.shape.hidden;
        shape_cache_.H_sf = cfg.shape.hidden / MX_SF_DIVISOR;
        shape_cache_.I = cfg.shape.intermediate_hidden;
        shape_cache_.F = cfg.shape.num_shared_experts;
        shape_cache_.Jmax = cfg.shape.j_max();
        shape_cache_.Amax = cfg.shape.a_max();
        shape_cache_.A_routed = cfg.shape.a_routed();
        shape_cache_.A_shared = cfg.shape.a_shared();
        shape_cache_.O = cfg.shape.num_z_slices();
        shape_cache_.valid = true;
    }

    __aicore__ inline void publish_ready_pair_or_single(
        __gm__ uint32_t* half_done_ptr,
        __gm__ uint32_t* sig_ptr0, uint32_t val0,
        __gm__ uint32_t* sig_ptr1, uint32_t val1
    ) {
        if (half_done_ptr != nullptr) {
            const uint32_t prev = DeviceMemOps::fetch_add32(half_done_ptr, 1u);
            if (prev == 1u) {
                asc_sync_data_barrier(DSB_DDR);
                asc_store_dev(half_done_ptr, 0u);
                asc_store_dev(sig_ptr0, val0);
                asc_store_dev(sig_ptr1, val1);
            }
        } else {
            asc_store_dev(sig_ptr0, val0);
        }
    }

    template <typename AbortFn>
    __aicore__ inline bool wait_act_ready_one(
        const RunConfig& cfg, uint32_t slot, uint32_t gen, uint32_t b, uint32_t expert,
        uint32_t k_block, uint32_t Amax, GmmDoneRecord& rec, AbortFn&& should_abort
    ) {
        __gm__ uint32_t* act_sig = signal_ptr(cfg.workspace_base, cfg.regions.act_ready,
                                              act_ready_flat_idx(slot, k_block, Amax));
        uint32_t obs = asc_load_dev(act_sig);
        if (obs == gen) return true;
        if (pending_fix_.active) {
            flush_pending();
        }
        const uint64_t wt0 = trace_.now();
        bool aborted = false;
        while (obs != gen) {
            if (obs != 0u && obs + 1u != gen) {
                rec.err_code = static_cast<uint32_t>(ErrorCode::kGenerationError);
                rec.err_obj_kind = static_cast<uint32_t>(ObjectKind::kLogicalBlock);
                rec.err_obj_id = b;
                rec.err_expected = gen;
                rec.err_observed = obs;
                aborted = true;
                break;
            }
            if (should_abort()) {
                aborted = true;
                break;
            }
            DeviceMemOps::backoff(16u);
            obs = asc_load_dev(act_sig);
        }
        trace_.record(wt0, trace_.now(), GmmTraceKind::kActReadyWait, slot, k_block, expert);
        return !aborted;
    }

    template <typename AbortFn, typename PrefetchFn>
    __aicore__ void execute_2b(
        const RunConfig& cfg, const GmmTask2B& task, GmmDoneRecord& rec,
        AbortFn&& should_abort, PrefetchFn&& prefetch_next
    ) {
        const bool is_shared = (task.kind == static_cast<uint32_t>(BlockKind::kShared));
        const bool is_linear1 = (task.layer == 1u);

        const uint32_t H = shape_cache_.H;
        const uint32_t H_sf = shape_cache_.H_sf;
        const uint32_t I = shape_cache_.I;
        const uint32_t F = shape_cache_.F;
        const uint32_t Jmax = shape_cache_.Jmax;
        const uint32_t Amax = shape_cache_.Amax;
        const uint32_t A_routed = shape_cache_.A_routed;
        const uint32_t A_shared = shape_cache_.A_shared;
        const uint32_t O = shape_cache_.O;

        const uint32_t num_k = is_linear1 ? H : (is_shared ? (F * I) : I);
        const uint32_t num_sf_pairs = num_k / MX_SF_DIVISOR;
        const uint32_t valid_m0 = task.valid;
        const uint32_t valid_m1 = task.valid1;
        const uint32_t am0 = aligned(valid_m0, FRAC_MN);
        const uint32_t am1 = aligned(valid_m1, FRAC_MN);

        const __gm__ uint8_t* x_base0 = nullptr;
        const __gm__ uint8_t* x_base1 = nullptr;
        const __gm__ int16_t* x_sf_base0 = nullptr;
        const __gm__ int16_t* x_sf_base1 = nullptr;
        uint32_t x_row_stride = 0u;
        uint32_t x_sf_stride = 0u;
        if (is_linear1) {
            if (is_shared) {
                x_base0 = reinterpret_cast<const __gm__ uint8_t*>(static_cast<uintptr_t>(cfg.input_x)) +
                          static_cast<uint64_t>(task.first) * H;
                x_base1 = reinterpret_cast<const __gm__ uint8_t*>(static_cast<uintptr_t>(cfg.input_x)) +
                          static_cast<uint64_t>(task.first1) * H;
                x_sf_base0 = reinterpret_cast<const __gm__ int16_t*>(static_cast<uintptr_t>(cfg.input_x_sf)) +
                             static_cast<uint64_t>(task.first) * H_sf;
                x_sf_base1 = reinterpret_cast<const __gm__ int16_t*>(static_cast<uintptr_t>(cfg.input_x_sf)) +
                             static_cast<uint64_t>(task.first1) * H_sf;
            } else {
                x_base0 = region_ptr<const uint8_t>(cfg.workspace_base, cfg.regions.x1,
                                                    x1_byte_offset(task.slot, 0u, 0u, H));
                x_base1 = region_ptr<const uint8_t>(cfg.workspace_base, cfg.regions.x1,
                                                    x1_byte_offset(task.slot1, 0u, 0u, H));
                x_sf_base0 = region_ptr<const int16_t>(cfg.workspace_base, cfg.regions.sf1,
                                                       sf1_elem_offset(task.slot, 0u, 0u, H) * sizeof(int16_t));
                x_sf_base1 = region_ptr<const int16_t>(cfg.workspace_base, cfg.regions.sf1,
                                                       sf1_elem_offset(task.slot1, 0u, 0u, H) * sizeof(int16_t));
            }
            x_row_stride = H;
            x_sf_stride = H_sf;
        } else {
            x_base0 = region_ptr<const uint8_t>(cfg.workspace_base, cfg.regions.x2,
                                                x2_byte_offset(task.slot, 0u, 0u, 0u, Jmax));
            x_base1 = region_ptr<const uint8_t>(cfg.workspace_base, cfg.regions.x2,
                                                x2_byte_offset(task.slot1, 0u, 0u, 0u, Jmax));
            x_sf_base0 = region_ptr<const int16_t>(cfg.workspace_base, cfg.regions.sf2,
                                                   sf2_byte_offset(task.slot, 0u, 0u, 0u, Jmax));
            x_sf_base1 = region_ptr<const int16_t>(cfg.workspace_base, cfg.regions.sf2,
                                                   sf2_byte_offset(task.slot1, 0u, 0u, 0u, Jmax));
            x_row_stride = Jmax;
            x_sf_stride = kBlockM;
        }

        const __gm__ uint8_t* w_slice_base = nullptr;
        const __gm__ int16_t* wsf_slice_base = nullptr;
        if (is_linear1) {
            if (is_shared) {
                w_slice_base = reinterpret_cast<const __gm__ uint8_t*>(static_cast<uintptr_t>(cfg.shared_w1)) +
                               static_cast<uint64_t>(task.n_slice) * kBlockN * H;
                wsf_slice_base = reinterpret_cast<const __gm__ int16_t*>(static_cast<uintptr_t>(cfg.shared_wsf1)) +
                                 wsf_slice_elem_offset(0u, A_shared, H, task.n_slice, 0u);
            } else {
                w_slice_base = region_ptr<const uint8_t>(
                    cfg.workspace_base, cfg.regions.w1_pool,
                    w1_pool_slice_byte_offset(task.expert, task.n_slice, 0u, H, I));
                wsf_slice_base = reinterpret_cast<const __gm__ int16_t*>(static_cast<uintptr_t>(cfg.wsf_l1)) +
                                 wsf_slice_elem_offset(task.expert, A_routed, H, task.n_slice, 0u);
            }
        } else {
            if (is_shared) {
                w_slice_base = reinterpret_cast<const __gm__ uint8_t*>(static_cast<uintptr_t>(cfg.shared_w2)) +
                               static_cast<uint64_t>(task.n_slice) * kBlockN * (F * I);
                wsf_slice_base = reinterpret_cast<const __gm__ int16_t*>(static_cast<uintptr_t>(cfg.shared_wsf2)) +
                                 wsf_slice_elem_offset(0u, O, F * I, task.n_slice, 0u);
            } else {
                w_slice_base = region_ptr<const uint8_t>(
                    cfg.workspace_base, cfg.regions.w2_pool,
                    w2_pool_slice_byte_offset(task.expert, task.n_slice, 0u, H, I));
                wsf_slice_base = reinterpret_cast<const __gm__ int16_t*>(static_cast<uintptr_t>(cfg.wsf_l2)) +
                                 wsf_slice_elem_offset(task.expert, O, I, task.n_slice, 0u);
            }
        }

        __gm__ bfloat16_t* out_dst0 = nullptr;
        __gm__ bfloat16_t* out_dst1 = nullptr;
        uint64_t out_stride_elems = 0ull;
        __gm__ uint32_t* sig_ptr0 = nullptr;
        __gm__ uint32_t* sig_ptr1 = nullptr;
        const uint64_t col_off = static_cast<uint64_t>(task.half) * kHalfN;
        if (is_linear1) {
            out_dst0 = region_ptr<bfloat16_t>(
                cfg.workspace_base, cfg.regions.gu,
                gu_elem_offset(task.slot, task.n_slice, 0u, 0u, Amax) * sizeof(bfloat16_t)) + col_off;
            out_dst1 = region_ptr<bfloat16_t>(
                cfg.workspace_base, cfg.regions.gu,
                gu_elem_offset(task.slot1, task.n_slice, 0u, 0u, Amax) * sizeof(bfloat16_t)) + col_off;
            out_stride_elems = kBlockN;
            sig_ptr0 = signal_ptr(cfg.workspace_base, cfg.regions.gu_ready,
                                  gu_ready_flat_idx(task.slot, task.n_slice, Amax));
            sig_ptr1 = signal_ptr(cfg.workspace_base, cfg.regions.gu_ready,
                                  gu_ready_flat_idx(task.slot1, task.n_slice, Amax));
        } else {
            out_dst0 = region_ptr<bfloat16_t>(
                cfg.workspace_base, cfg.regions.z,
                z_elem_offset(task.slot, 0u, task.n_slice, 0u, H) * sizeof(bfloat16_t)) + col_off;
            out_dst1 = region_ptr<bfloat16_t>(
                cfg.workspace_base, cfg.regions.z,
                z_elem_offset(task.slot1, 0u, task.n_slice, 0u, H) * sizeof(bfloat16_t)) + col_off;
            out_stride_elems = H;
            sig_ptr0 = signal_ptr(cfg.workspace_base, cfg.regions.z_ready,
                                  z_ready_flat_idx(task.slot, task.n_slice, O));
            sig_ptr1 = signal_ptr(cfg.workspace_base, cfg.regions.z_ready,
                                  z_ready_flat_idx(task.slot1, task.n_slice, O));
        }
        __gm__ uint32_t* half_done = gmm2b_half_done_ptr(cfg, task.slot, task.n_slice);

        const bool is_last_reader =
            (!is_shared) &&
            ((task.flags & static_cast<uint32_t>(GmmTaskFlags::kIsLastWeightReader)) != 0u);
        const bool is_cross_steal =
            (!is_shared) &&
            ((task.flags & static_cast<uint32_t>(GmmTaskFlags::kIsCrossDomainSteal)) != 0u);
        const asc_load_l2_cache_mode w_l2_hint =
            (is_cross_steal || (cfg.gmm_dynamic_l2_evict != 0u && is_last_reader))
                ? asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM
                : asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
        const asc_load_l2_cache_mode x_l2_hint = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
        const asc_store_l2_cache_mode out_l2_hint =
            (cfg.gmm_dynamic_l2_evict != 0u && is_linear1)
                ? asc_store_l2_cache_mode::NORMAL_LAST_VICTIM
                : asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM;

        constexpr l0a_ptr<float8_e4m3_t> l0a_0_base(kMadM, kMadK, 0u);
        constexpr l0a_ptr<float8_e4m3_t> l0a_1_base(kMadM, kMadK, L0ASizeBytes / 2u);
        constexpr l0b_ptr<float8_e4m3_t> l0b_0_base(kMadN, kMadK, 0u);
        constexpr l0b_ptr<float8_e4m3_t> l0b_1_base(kMadN, kMadK, L0BSizeBytes / 2u);
        constexpr l0c_ptr<float> l0c(kMadM, kMadN);

        const uint64_t tile_t0 = trace_.now();
        bool aborted_mid_tile = false;
        const uint32_t early_flush_k = is_linear1 ? (3u * kBlockK) : (2u * kBlockK);
        const uint64_t w_half_byte_off = static_cast<uint64_t>(task.half) * kHalfN * 32u;
        const uint64_t wsf_half_elem_off = static_cast<uint64_t>(task.half) * kHalfN;

        for (uint32_t k_idx = 0u; k_idx < num_k; k_idx += kBlockK) {
            const uint32_t valid_k = (k_idx + kBlockK <= num_k) ? kBlockK : (num_k - k_idx);
            const uint32_t k_block = k_idx / kBlockK;
            const uint32_t sf_pair_idx = k_idx / MX_SF_DIVISOR;
            const bool is_first_k = (k_idx == 0u);
            const bool is_last_k = (k_idx + valid_k == num_k);

            const bool load_sf_chunk = is_linear1 ? ((sf_pair_idx & 15u) == 0u) : true;
            const uint32_t num_chunk_pairs = is_linear1
                ? ((sf_pair_idx + kSFPairsPerChunk2B <= num_sf_pairs)
                       ? kSFPairsPerChunk2B : (num_sf_pairs - sf_pair_idx))
                : kSFPairsPerKBlock;
            const uint16_t sf_pair_in_chunk = is_linear1 ? static_cast<uint16_t>(sf_pair_idx & 15u) : 0u;
            const bool release_sf_chunk = is_linear1
                ? ((((sf_pair_idx + kSFPairsPerKBlock) & 15u) == 0u) || is_last_k)
                : true;

            // 1. Half-slice N256 weight load (strided K32 fragments: src stride 16 KiB -> dst stride 8 KiB)
            wait<PIPE_MTE1, PIPE_MTE2>(kL1AEmpty, l1_stage_idx_);
            asc_set_gm2l1_loop_size(1, 1);
            asc_set_gm2l1_loop1_stride(0, 0);
            asc_set_gm2l1_loop2_stride(0, 0);
            const uint32_t num_frags = valid_k / 32u;
            asc_copy_gm2l1_align(
                kL1B256[l1_stage_idx_].template ptr<uint8_t>(),
                const_cast<__gm__ uint8_t*>(w_slice_base + static_cast<uint64_t>(k_idx) * kBlockN + w_half_byte_off),
                num_frags, kHalfN * 32u, 0, 0, false,
                w_l2_hint,
                kBlockN * 32u, kHalfN * 32u);

            if (load_sf_chunk) {
                wait<PIPE_MTE1, PIPE_MTE2>(kSFEmpty, sf_stage_idx_);
                copy_gm_to_l1_mx(
                    kL1SFB256[sf_stage_idx_],
                    gm_ptr<int16_t, Major::MN>(
                        kBlockN,
                        reinterpret_cast<uintptr_t>(
                            wsf_slice_base + static_cast<uint64_t>(sf_pair_idx) * kBlockN + wsf_half_elem_off)),
                    kHalfN, num_chunk_pairs, w_l2_hint);
            }

            // 2. For GMM2, wait on BOTH slots' ActReady[slot, k_block] == gen before loading X2/SF2
            if (!is_linear1) {
                if (!wait_act_ready_one(cfg, task.slot, task.gen, task.b, task.expert,
                                        k_block, Amax, rec, should_abort) ||
                    !wait_act_ready_one(cfg, task.slot1, task.gen1, task.b1, task.expert,
                                        k_block, Amax, rec, should_abort)) {
                    aborted_mid_tile = true;
                }
                if (aborted_mid_tile) {
                    notify<PIPE_MTE2, PIPE_MTE1>(kL1AFull, l1_stage_idx_);
                    wait<PIPE_MTE2, PIPE_MTE1>(kL1AFull, l1_stage_idx_);
                    notify<PIPE_MTE1, PIPE_MTE2>(kL1AEmpty, l1_stage_idx_);
                    l1_stage_idx_ = (l1_stage_idx_ + 1u) % kNumL1Stages;
                    if (load_sf_chunk) {
                        notify<PIPE_MTE2, PIPE_MTE1>(kSFFull, sf_stage_idx_);
                        wait<PIPE_MTE2, PIPE_MTE1>(kSFFull, sf_stage_idx_);
                        notify<PIPE_MTE1, PIPE_MTE2>(kSFEmpty, sf_stage_idx_);
                        sf_stage_idx_ = (sf_stage_idx_ + 1u) % kNumSFStages;
                    }
                    break;
                }
                asc_sync_data_barrier(DSB_DDR);
            }

            // 3. Load BOTH M128 activations and their scale factors into L1
            copy_gm_to_l1(
                kL1A0[l1_stage_idx_],
                gm_ptr<float8_e4m3_t, Major::K>(x_row_stride, reinterpret_cast<uintptr_t>(x_base0 + k_idx)),
                valid_m0, valid_k, x_l2_hint);
            copy_gm_to_l1(
                kL1A1[l1_stage_idx_],
                gm_ptr<float8_e4m3_t, Major::K>(x_row_stride, reinterpret_cast<uintptr_t>(x_base1 + k_idx)),
                valid_m1, valid_k, x_l2_hint);
            notify<PIPE_MTE2, PIPE_MTE1>(kL1AFull, l1_stage_idx_);

            if (load_sf_chunk) {
                if (is_linear1) {
                    copy_gm_to_l1_mx(
                        kL1SFA0[sf_stage_idx_],
                        gm_ptr<int16_t, Major::K>(x_sf_stride, reinterpret_cast<uintptr_t>(x_sf_base0 + sf_pair_idx)),
                        valid_m0, num_chunk_pairs, x_l2_hint);
                    copy_gm_to_l1_mx(
                        kL1SFA1[sf_stage_idx_],
                        gm_ptr<int16_t, Major::K>(x_sf_stride, reinterpret_cast<uintptr_t>(x_sf_base1 + sf_pair_idx)),
                        valid_m1, num_chunk_pairs, x_l2_hint);
                } else {
                    const uint64_t sf2_off = static_cast<uint64_t>(sf_pair_idx) * kBlockM;
                    copy_gm_to_l1_mx(
                        kL1SFA0[sf_stage_idx_],
                        gm_ptr<int16_t, Major::MN>(x_sf_stride, reinterpret_cast<uintptr_t>(x_sf_base0 + sf2_off)),
                        valid_m0, num_chunk_pairs, x_l2_hint);
                    copy_gm_to_l1_mx(
                        kL1SFA1[sf_stage_idx_],
                        gm_ptr<int16_t, Major::MN>(x_sf_stride, reinterpret_cast<uintptr_t>(x_sf_base1 + sf2_off)),
                        valid_m1, num_chunk_pairs, x_l2_hint);
                }
                notify<PIPE_MTE2, PIPE_MTE1>(kSFFull, sf_stage_idx_);
            }

            // 4. Serpentine 2x2 MMA pipeline (128x128x256 per mad, L0B reuse across K-blocks and tiles)
            const uint32_t p = next_b_start_;
            const uint32_t q = p ^ 1u;
            next_b_start_ = q;

            const auto l0a_0 = l0a_0_base.as_mad_aligned(am0, kMadK);
            const auto l0a_1 = l0a_1_base.as_mad_aligned(am1, kMadK);
            const auto l0b_p = (p == 0u) ? l0b_0_base : l0b_1_base;
            const auto l0b_q = (q == 0u) ? l0b_0_base : l0b_1_base;
            const auto l0c_0p = l0c[p].as_mad_aligned(am0, kMadN);
            const auto l0c_0q = l0c[q].as_mad_aligned(am0, kMadN);
            const auto l0c_1q = l0c[2u + q].as_mad_aligned(am1, kMadN);
            const auto l0c_1p = l0c[2u + p].as_mad_aligned(am1, kMadN);
            const auto unit_fl = is_last_k ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP;

            wait<PIPE_MTE2, PIPE_MTE1>(kL1AFull, l1_stage_idx_);

            // Load L0A[0] + SFA0 (wait SF chunk on chunk start)
            wait<PIPE_M, PIPE_MTE1>(kL0Empty, 0u);
            copy_l1_to_l0a(l0a_0, kL1A0[l1_stage_idx_], 0u, 0u);
            if (load_sf_chunk) {
                wait<PIPE_MTE2, PIPE_MTE1>(kSFFull, sf_stage_idx_);
            }
            copy_l1_to_l0a_mx(l0a_0, kL1SFA0[sf_stage_idx_], 0u, sf_pair_in_chunk, kMadK);
            notify<PIPE_MTE1, PIPE_M>(kL0Full, 0u);

            // Load L0B[p] + SFB[p]
            wait<PIPE_M, PIPE_MTE1>(kL0Empty, 2u + p);
            copy_l1_to_l0b(l0b_p, kL1B256[l1_stage_idx_], p * kMadN, 0u);
            copy_l1_to_l0b_mx(l0b_p, kL1SFB256[sf_stage_idx_], p * kMadN, sf_pair_in_chunk, kMadK);
            notify<PIPE_MTE1, PIPE_M>(kL0Full, 2u + p);

            // MMA #1: (b0, p)
            wait<PIPE_MTE1, PIPE_M>(kL0Full, 0u);
            wait<PIPE_MTE1, PIPE_M>(kL0Full, 2u + p);
            mad(l0c_0p, l0a_0, l0b_p, am0, kMadN, kMadK, unit_fl, is_first_k);
            if (is_last_k) {
                if (pending_fix_.active) flush_pending();
                copy_l0c_to_gm(out_dst0 + p * kMadN, l0c_0p, valid_m0, kMadN, out_stride_elems, out_l2_hint);
            }

            // Load L0B[q] + SFB[q]
            wait<PIPE_M, PIPE_MTE1>(kL0Empty, 2u + q);
            copy_l1_to_l0b(l0b_q, kL1B256[l1_stage_idx_], q * kMadN, 0u);
            copy_l1_to_l0b_mx(l0b_q, kL1SFB256[sf_stage_idx_], q * kMadN, sf_pair_in_chunk, kMadK);
            notify<PIPE_MTE1, PIPE_M>(kL0Full, 2u + q);

            // MMA #2: (b0, q) -> frees L0A[0]
            wait<PIPE_MTE1, PIPE_M>(kL0Full, 2u + q);
            mad(l0c_0q, l0a_0, l0b_q, am0, kMadN, kMadK, unit_fl, is_first_k);
            notify<PIPE_M, PIPE_MTE1>(kL0Empty, 0u);
            if (is_last_k) {
                copy_l0c_to_gm(out_dst0 + q * kMadN, l0c_0q, valid_m0, kMadN, out_stride_elems, out_l2_hint);
            }

            // Load L0A[1] + SFA1 -> all L1 reads for this K-block are now issued!
            wait<PIPE_M, PIPE_MTE1>(kL0Empty, 1u);
            copy_l1_to_l0a(l0a_1, kL1A1[l1_stage_idx_], 0u, 0u);
            copy_l1_to_l0a_mx(l0a_1, kL1SFA1[sf_stage_idx_], 0u, sf_pair_in_chunk, kMadK);
            notify<PIPE_MTE1, PIPE_M>(kL0Full, 1u);

            // Release L1/SF credits immediately after last MTE1 issue
            notify<PIPE_MTE1, PIPE_MTE2>(kL1AEmpty, l1_stage_idx_);
            l1_stage_idx_ = (l1_stage_idx_ + 1u) % kNumL1Stages;
            if (release_sf_chunk) {
                notify<PIPE_MTE1, PIPE_MTE2>(kSFEmpty, sf_stage_idx_);
                sf_stage_idx_ = (sf_stage_idx_ + 1u) % kNumSFStages;
            }

            // MMA #3: (b1, q) -> frees L0B[q] (which is next K-block's first L0B!)
            wait<PIPE_MTE1, PIPE_M>(kL0Full, 1u);
            mad(l0c_1q, l0a_1, l0b_q, am1, kMadN, kMadK, unit_fl, is_first_k);
            notify<PIPE_M, PIPE_MTE1>(kL0Empty, 2u + q);
            if (is_last_k) {
                copy_l0c_to_gm(out_dst1 + q * kMadN, l0c_1q, valid_m1, kMadN, out_stride_elems, out_l2_hint);
            }

            // MMA #4: (b1, p) -> frees L0A[1] and L0B[p]
            mad(l0c_1p, l0a_1, l0b_p, am1, kMadN, kMadK, unit_fl, is_first_k);
            notify<PIPE_M, PIPE_MTE1>(kL0Empty, 1u);
            notify<PIPE_M, PIPE_MTE1>(kL0Empty, 2u + p);
            if (is_last_k) {
                copy_l0c_to_gm(out_dst1 + p * kMadN, l0c_1p, valid_m1, kMadN, out_stride_elems, out_l2_hint);
            }

            if (pending_fix_.active && k_idx == early_flush_k) {
                flush_pending();
            }
        }

        {
            notify<PIPE_MTE2, PIPE_S>(kMte2Retire);
            if (!aborted_mid_tile) {
                prefetch_next();
            }
            const uint64_t mt0 = trace_.now();
            wait<PIPE_MTE2, PIPE_S>(kMte2Retire);
            trace_.record(mt0, trace_.now(), GmmTraceKind::kMte2Retire,
                          task.slot, task.n_slice * 2u + task.half, task.expert);
        }

        if (aborted_mid_tile) {
            flush_pending();
            return;
        }

        const event_t fev = next_fix_event();
        if (cfg.gmm_deferred_fix_publish != 0u) {
            asc_sync_notify(PIPE_FIX, PIPE_S, fev);
            pending_fix_.active = true;
            pending_fix_.is_linear1 = is_linear1;
            pending_fix_.is_paired = true;
            pending_fix_.slot0 = task.slot;
            pending_fix_.slot1 = task.slot1;
            pending_fix_.sig_ptr0 = sig_ptr0;
            pending_fix_.val0 = task.gen;
            pending_fix_.sig_ptr1 = sig_ptr1;
            pending_fix_.val1 = task.gen1;
            pending_fix_.half_done_ptr = half_done;
            pending_fix_.done_sig = nullptr;
            pending_fix_.evt = fev;
        } else {
            const uint64_t ft0 = trace_.now();
            asc_sync_notify(PIPE_FIX, PIPE_S, fev);
            asc_sync_wait(PIPE_FIX, PIPE_S, fev);
            asc_sync_data_barrier(DSB_DDR);
            publish_ready_pair_or_single(half_done, sig_ptr0, task.gen, sig_ptr1, task.gen1);
            trace_.record(ft0, trace_.now(), GmmTraceKind::kFixSync,
                          task.slot, task.n_slice * 2u + task.half, task.expert);
        }

        const GmmTraceKind tk = is_shared
                                    ? (is_linear1 ? GmmTraceKind::kSharedGmm1Tile : GmmTraceKind::kSharedGmm2Tile)
                                    : (is_linear1 ? GmmTraceKind::kGmm1Tile : GmmTraceKind::kGmm2Tile);
        trace_.record(tile_t0, trace_.now(), tk, task.slot, task.n_slice * 2u + task.half, task.expert);
    }

    template <typename AbortFn, typename PrefetchFn>
    __aicore__ void execute_1b(
        const RunConfig& cfg, const GmmTask2B& task, GmmDoneRecord& rec,
        AbortFn&& should_abort, PrefetchFn&& prefetch_next
    ) {
        const bool is_shared = (task.kind == static_cast<uint32_t>(BlockKind::kShared));
        const bool is_linear1 = (task.layer == 1u);

        const uint32_t H = shape_cache_.H;
        const uint32_t H_sf = shape_cache_.H_sf;
        const uint32_t I = shape_cache_.I;
        const uint32_t F = shape_cache_.F;
        const uint32_t Jmax = shape_cache_.Jmax;
        const uint32_t Amax = shape_cache_.Amax;
        const uint32_t A_routed = shape_cache_.A_routed;
        const uint32_t A_shared = shape_cache_.A_shared;
        const uint32_t O = shape_cache_.O;

        const uint32_t num_k = is_linear1 ? H : (is_shared ? (F * I) : I);
        const uint32_t valid_m = task.valid;
        const uint32_t aligned_valid_m = aligned(valid_m, FRAC_MN);

        const __gm__ uint8_t* x_base = nullptr;
        const __gm__ int16_t* x_sf_base = nullptr;
        uint32_t x_row_stride = 0u;
        uint32_t x_sf_stride = 0u;
        if (is_linear1) {
            if (is_shared) {
                x_base = reinterpret_cast<const __gm__ uint8_t*>(static_cast<uintptr_t>(cfg.input_x)) +
                         static_cast<uint64_t>(task.first) * H;
                x_sf_base = reinterpret_cast<const __gm__ int16_t*>(static_cast<uintptr_t>(cfg.input_x_sf)) +
                            static_cast<uint64_t>(task.first) * H_sf;
            } else {
                x_base = region_ptr<const uint8_t>(cfg.workspace_base, cfg.regions.x1,
                                                   x1_byte_offset(task.slot, 0u, 0u, H));
                x_sf_base = region_ptr<const int16_t>(cfg.workspace_base, cfg.regions.sf1,
                                                      sf1_elem_offset(task.slot, 0u, 0u, H) * sizeof(int16_t));
            }
            x_row_stride = H;
            x_sf_stride = H_sf;
        } else {
            x_base = region_ptr<const uint8_t>(cfg.workspace_base, cfg.regions.x2,
                                               x2_byte_offset(task.slot, 0u, 0u, 0u, Jmax));
            x_sf_base = region_ptr<const int16_t>(cfg.workspace_base, cfg.regions.sf2,
                                                  sf2_byte_offset(task.slot, 0u, 0u, 0u, Jmax));
            x_row_stride = Jmax;
            x_sf_stride = kBlockM;
        }

        const __gm__ uint8_t* w_slice_base = nullptr;
        const __gm__ int16_t* wsf_slice_base = nullptr;
        if (is_linear1) {
            if (is_shared) {
                w_slice_base = reinterpret_cast<const __gm__ uint8_t*>(static_cast<uintptr_t>(cfg.shared_w1)) +
                               static_cast<uint64_t>(task.n_slice) * kBlockN * H;
                wsf_slice_base = reinterpret_cast<const __gm__ int16_t*>(static_cast<uintptr_t>(cfg.shared_wsf1)) +
                                 wsf_slice_elem_offset(0u, A_shared, H, task.n_slice, 0u);
            } else {
                w_slice_base = region_ptr<const uint8_t>(
                    cfg.workspace_base, cfg.regions.w1_pool,
                    w1_pool_slice_byte_offset(task.expert, task.n_slice, 0u, H, I));
                wsf_slice_base = reinterpret_cast<const __gm__ int16_t*>(static_cast<uintptr_t>(cfg.wsf_l1)) +
                                 wsf_slice_elem_offset(task.expert, A_routed, H, task.n_slice, 0u);
            }
        } else {
            if (is_shared) {
                w_slice_base = reinterpret_cast<const __gm__ uint8_t*>(static_cast<uintptr_t>(cfg.shared_w2)) +
                               static_cast<uint64_t>(task.n_slice) * kBlockN * (F * I);
                wsf_slice_base = reinterpret_cast<const __gm__ int16_t*>(static_cast<uintptr_t>(cfg.shared_wsf2)) +
                                 wsf_slice_elem_offset(0u, O, F * I, task.n_slice, 0u);
            } else {
                w_slice_base = region_ptr<const uint8_t>(
                    cfg.workspace_base, cfg.regions.w2_pool,
                    w2_pool_slice_byte_offset(task.expert, task.n_slice, 0u, H, I));
                wsf_slice_base = reinterpret_cast<const __gm__ int16_t*>(static_cast<uintptr_t>(cfg.wsf_l2)) +
                                 wsf_slice_elem_offset(task.expert, O, I, task.n_slice, 0u);
            }
        }

        __gm__ bfloat16_t* out_dst = nullptr;
        uint64_t out_stride_elems = 0ull;
        __gm__ uint32_t* ready_sig = nullptr;
        if (is_linear1) {
            out_dst = region_ptr<bfloat16_t>(
                cfg.workspace_base, cfg.regions.gu,
                gu_elem_offset(task.slot, task.n_slice, 0u, 0u, Amax) * sizeof(bfloat16_t));
            out_stride_elems = kBlockN;
            ready_sig = signal_ptr(cfg.workspace_base, cfg.regions.gu_ready,
                                   gu_ready_flat_idx(task.slot, task.n_slice, Amax));
        } else {
            out_dst = region_ptr<bfloat16_t>(
                cfg.workspace_base, cfg.regions.z,
                z_elem_offset(task.slot, 0u, task.n_slice, 0u, H) * sizeof(bfloat16_t));
            out_stride_elems = H;
            ready_sig = signal_ptr(cfg.workspace_base, cfg.regions.z_ready,
                                   z_ready_flat_idx(task.slot, task.n_slice, O));
        }

        const bool is_last_reader =
            (!is_shared) &&
            ((task.flags & static_cast<uint32_t>(GmmTaskFlags::kIsLastWeightReader)) != 0u);
        const bool is_cross_steal =
            (!is_shared) &&
            ((task.flags & static_cast<uint32_t>(GmmTaskFlags::kIsCrossDomainSteal)) != 0u);
        const asc_load_l2_cache_mode w_l2_hint =
            (is_cross_steal || (cfg.gmm_dynamic_l2_evict != 0u && is_last_reader))
                ? asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM
                : asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
        const asc_load_l2_cache_mode x_l2_hint = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
        const asc_store_l2_cache_mode out_l2_hint =
            (cfg.gmm_dynamic_l2_evict != 0u && is_linear1)
                ? asc_store_l2_cache_mode::NORMAL_LAST_VICTIM
                : asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM;

        constexpr l0a_ptr<float8_e4m3_t> l0a_0_base(kMadM, kMadK, 0u);
        constexpr l0b_ptr<float8_e4m3_t> l0b_0_base(kMadN, kMadK, 0u);
        constexpr l0b_ptr<float8_e4m3_t> l0b_1_base(kMadN, kMadK, L0BSizeBytes / 2u);
        constexpr l0c_ptr<float> l0c(kMadM, kMadN);

        const uint64_t tile_t0 = trace_.now();
        bool aborted_mid_tile = false;
        const uint32_t early_flush_k = is_linear1 ? (3u * kBlockK) : (2u * kBlockK);
        const auto l0a_0 = l0a_0_base.as_mad_aligned(aligned_valid_m, kMadK);

        for (uint32_t k_idx = 0u; k_idx < num_k; k_idx += kBlockK) {
            const uint32_t valid_k = (k_idx + kBlockK <= num_k) ? kBlockK : (num_k - k_idx);
            const uint32_t k_block = k_idx / kBlockK;
            const uint32_t sf_pair_idx = k_idx / MX_SF_DIVISOR;
            const bool is_first_k = (k_idx == 0u);
            const bool is_last_k = (k_idx + valid_k == num_k);

            wait<PIPE_MTE1, PIPE_MTE2>(kL1AEmpty, l1_stage_idx_);
            asc_set_gm2l1_loop_size(1, 1);
            asc_copy_gm2l1_align(
                kL1B_1b[l1_stage_idx_].template ptr<uint8_t>(),
                const_cast<__gm__ uint8_t*>(w_slice_base + static_cast<uint64_t>(k_idx) * kBlockN),
                1, kBlockN * valid_k, 0, 0, false,
                w_l2_hint,
                kBlockN * kBlockK, kBlockN * kBlockK);

            wait<PIPE_MTE1, PIPE_MTE2>(kSFEmpty, sf_stage_idx_);
            copy_gm_to_l1_mx(
                kL1SFB_1b[sf_stage_idx_],
                gm_ptr<int16_t, Major::MN>(
                    kBlockN,
                    reinterpret_cast<uintptr_t>(wsf_slice_base + static_cast<uint64_t>(sf_pair_idx) * kBlockN)),
                kBlockN, kSFPairsPerKBlock, w_l2_hint);

            if (!is_linear1) {
                if (!wait_act_ready_one(cfg, task.slot, task.gen, task.b, task.expert,
                                        k_block, Amax, rec, should_abort)) {
                    aborted_mid_tile = true;
                    notify<PIPE_MTE2, PIPE_MTE1>(kL1AFull, l1_stage_idx_);
                    wait<PIPE_MTE2, PIPE_MTE1>(kL1AFull, l1_stage_idx_);
                    notify<PIPE_MTE1, PIPE_MTE2>(kL1AEmpty, l1_stage_idx_);
                    l1_stage_idx_ = (l1_stage_idx_ + 1u) % kNumL1Stages;
                    notify<PIPE_MTE2, PIPE_MTE1>(kSFFull, sf_stage_idx_);
                    wait<PIPE_MTE2, PIPE_MTE1>(kSFFull, sf_stage_idx_);
                    notify<PIPE_MTE1, PIPE_MTE2>(kSFEmpty, sf_stage_idx_);
                    sf_stage_idx_ = (sf_stage_idx_ + 1u) % kNumSFStages;
                    break;
                }
                asc_sync_data_barrier(DSB_DDR);
            }

            copy_gm_to_l1(
                kL1A_1b[l1_stage_idx_],
                gm_ptr<float8_e4m3_t, Major::K>(x_row_stride, reinterpret_cast<uintptr_t>(x_base + k_idx)),
                valid_m, valid_k, x_l2_hint);
            notify<PIPE_MTE2, PIPE_MTE1>(kL1AFull, l1_stage_idx_);

            if (is_linear1) {
                copy_gm_to_l1_mx(
                    kL1SFA_1b[sf_stage_idx_],
                    gm_ptr<int16_t, Major::K>(x_sf_stride, reinterpret_cast<uintptr_t>(x_sf_base + sf_pair_idx)),
                    valid_m, kSFPairsPerKBlock, x_l2_hint);
            } else {
                copy_gm_to_l1_mx(
                    kL1SFA_1b[sf_stage_idx_],
                    gm_ptr<int16_t, Major::MN>(
                        x_sf_stride,
                        reinterpret_cast<uintptr_t>(x_sf_base + static_cast<uint64_t>(sf_pair_idx) * kBlockM)),
                    valid_m, kSFPairsPerKBlock, x_l2_hint);
            }
            notify<PIPE_MTE2, PIPE_MTE1>(kSFFull, sf_stage_idx_);

            wait<PIPE_MTE2, PIPE_MTE1>(kL1AFull, l1_stage_idx_);
            wait<PIPE_M, PIPE_MTE1>(kL0Empty, 0u);
            copy_l1_to_l0a(l0a_0, kL1A_1b[l1_stage_idx_], 0u, 0u);
            wait<PIPE_MTE2, PIPE_MTE1>(kSFFull, sf_stage_idx_);
            copy_l1_to_l0a_mx(l0a_0, kL1SFA_1b[sf_stage_idx_], 0u, 0u, kMadK);
            notify<PIPE_MTE1, PIPE_M>(kL0Full, 0u);

            const auto unit_fl = is_last_k ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP;
            uint32_t lb = 0u;
            for (uint32_t n_idx = 0u; n_idx < kBlockN; n_idx += kMadN) {
                const auto l0c_mad = l0c[n_idx / kMadN].as_mad_aligned(aligned_valid_m, kMadN);
                const auto l0b_stage = (lb == 0u) ? l0b_0_base : l0b_1_base;
                wait<PIPE_M, PIPE_MTE1>(kL0Empty, 2u + lb);
                copy_l1_to_l0b(l0b_stage, kL1B_1b[l1_stage_idx_], n_idx, 0u);
                copy_l1_to_l0b_mx(l0b_stage, kL1SFB_1b[sf_stage_idx_], n_idx, 0u, kMadK);
                notify<PIPE_MTE1, PIPE_M>(kL0Full, 2u + lb);
                if (n_idx == 0u) {
                    wait<PIPE_MTE1, PIPE_M>(kL0Full, 0u);
                }
                wait<PIPE_MTE1, PIPE_M>(kL0Full, 2u + lb);
                mad(l0c_mad, l0a_0, l0b_stage, aligned_valid_m, kMadN, kMadK, unit_fl, is_first_k);
                notify<PIPE_M, PIPE_MTE1>(kL0Empty, 2u + lb);
                if (is_last_k) {
                    if (n_idx == 0u && pending_fix_.active) flush_pending();
                    copy_l0c_to_gm(out_dst + n_idx, l0c_mad, valid_m, kMadN, out_stride_elems, out_l2_hint);
                }
                lb ^= 1u;
            }
            notify<PIPE_M, PIPE_MTE1>(kL0Empty, 0u);

            notify<PIPE_MTE1, PIPE_MTE2>(kL1AEmpty, l1_stage_idx_);
            l1_stage_idx_ = (l1_stage_idx_ + 1u) % kNumL1Stages;
            notify<PIPE_MTE1, PIPE_MTE2>(kSFEmpty, sf_stage_idx_);
            sf_stage_idx_ = (sf_stage_idx_ + 1u) % kNumSFStages;
            if (pending_fix_.active && k_idx == early_flush_k) {
                flush_pending();
            }
        }

        {
            notify<PIPE_MTE2, PIPE_S>(kMte2Retire);
            if (!aborted_mid_tile) {
                prefetch_next();
            }
            const uint64_t mt0 = trace_.now();
            wait<PIPE_MTE2, PIPE_S>(kMte2Retire);
            trace_.record(mt0, trace_.now(), GmmTraceKind::kMte2Retire,
                          task.slot, task.n_slice, task.expert);
        }

        if (aborted_mid_tile) {
            flush_pending();
            return;
        }

        const event_t fev = next_fix_event();
        if (cfg.gmm_deferred_fix_publish != 0u) {
            asc_sync_notify(PIPE_FIX, PIPE_S, fev);
            pending_fix_.active = true;
            pending_fix_.is_linear1 = is_linear1;
            pending_fix_.is_paired = false;
            pending_fix_.slot0 = task.slot;
            pending_fix_.slot1 = kNone;
            pending_fix_.sig_ptr0 = ready_sig;
            pending_fix_.val0 = task.gen;
            pending_fix_.sig_ptr1 = nullptr;
            pending_fix_.val1 = 0u;
            pending_fix_.half_done_ptr = nullptr;
            pending_fix_.done_sig = nullptr;
            pending_fix_.evt = fev;
        } else {
            const uint64_t ft0 = trace_.now();
            asc_sync_notify(PIPE_FIX, PIPE_S, fev);
            asc_sync_wait(PIPE_FIX, PIPE_S, fev);
            asc_sync_data_barrier(DSB_DDR);
            asc_store_dev(ready_sig, task.gen);
            trace_.record(ft0, trace_.now(), GmmTraceKind::kFixSync,
                          task.slot, task.n_slice, task.expert);
        }

        const GmmTraceKind tk = is_shared
                                    ? (is_linear1 ? GmmTraceKind::kSharedGmm1Tile : GmmTraceKind::kSharedGmm2Tile)
                                    : (is_linear1 ? GmmTraceKind::kGmm1Tile : GmmTraceKind::kGmm2Tile);
        trace_.record(tile_t0, trace_.now(), tk, task.slot, task.n_slice, task.expert);
    }

public:
    __aicore__ AicTileExecutor2B(__gm__ GmmTraceBuffer* trace_buf, uint32_t worker_id)
        : trace_(trace_buf, worker_id) {
        asc_set_mmad_direction_n();
        notify<PIPE_M, PIPE_MTE1>(kL0Empty, 0u);
        notify<PIPE_M, PIPE_MTE1>(kL0Empty, 1u);
        notify<PIPE_M, PIPE_MTE1>(kL0Empty, 2u);
        notify<PIPE_M, PIPE_MTE1>(kL0Empty, 3u);
        notify<PIPE_MTE1, PIPE_MTE2, kNumL1Stages>(kL1AEmpty);
        notify<PIPE_MTE1, PIPE_MTE2, kNumSFStages>(kSFEmpty);
    }

    __aicore__ inline void flush_pending() {
        if (!pending_fix_.active) return;
        const uint64_t t0 = trace_.now();
        asc_sync_wait(PIPE_FIX, PIPE_S, pending_fix_.evt);
        asc_sync_data_barrier(DSB_DDR);
        publish_ready_pair_or_single(pending_fix_.half_done_ptr,
                                     pending_fix_.sig_ptr0, pending_fix_.val0,
                                     pending_fix_.sig_ptr1, pending_fix_.val1);
        if (pending_fix_.done_sig != nullptr) {
            asc_sync_data_barrier(DSB_DDR);
            static_cast<void>(DeviceMemOps::atomic_add32(pending_fix_.done_sig, 1u));
        }
        const uint64_t t1 = trace_.now();
        trace_.record(t0, t1, GmmTraceKind::kFixSync, pending_fix_.slot0, 0u, pending_fix_.val0);
        pending_fix_.active = false;
        pending_fix_.half_done_ptr = nullptr;
        pending_fix_.done_sig = nullptr;
    }

    __aicore__ inline bool try_attach_deferred_done_atomic(__gm__ uint32_t* done_tiles_ptr) {
        if (!pending_fix_.active) return false;
        pending_fix_.done_sig = done_tiles_ptr;
        return true;
    }

    __aicore__ inline uint64_t trace_now() const { return trace_.now(); }

    __aicore__ inline void trace_record_raw(
        uint64_t t0, uint64_t t1, uint32_t kind, uint32_t slot, uint32_t n_tile, uint32_t expert
    ) {
        trace_.record(t0, t1, static_cast<GmmTraceKind>(kind), slot, n_tile, expert);
    }

    __aicore__ inline void finish() {
        flush_pending();
        trace_.flush_count();
        asc_sync_pipe(PIPE_ALL);
    }

    template <typename AbortFn, typename PrefetchFn>
    __aicore__ void execute_with_prefetch(
        const RunConfig& cfg, const GmmTask2B& task, GmmDoneRecord& rec,
        AbortFn&& should_abort, PrefetchFn&& prefetch_next
    ) {
        ensure_shape_cache(cfg);
        const bool is_linear1 = (task.layer == 1u);
        if (!is_linear1 && pending_fix_.active && pending_fix_.is_linear1) {
            const bool hit = (pending_fix_.slot0 == task.slot) ||
                             (pending_fix_.is_paired && pending_fix_.slot0 == task.slot1) ||
                             (pending_fix_.is_paired && pending_fix_.slot1 == task.slot) ||
                             (pending_fix_.is_paired && task.is_paired && pending_fix_.slot1 == task.slot1);
            if (hit) flush_pending();
        }
        const int8_t cur_mode = (task.is_paired != 0u) ? 1 : 0;
        if (last_mode_ != -1 && last_mode_ != cur_mode) {
            flush_pending();
            asc_sync_pipe(PIPE_ALL);
        }
        last_mode_ = cur_mode;
        if (cur_mode == 1) {
            execute_2b(cfg, task, rec, should_abort, prefetch_next);
        } else {
            execute_1b(cfg, task, rec, should_abort, prefetch_next);
        }
    }
};

template <bool kEnableTrace>
struct GmmExecutorTraceHook<AicTileExecutor2B<kEnableTrace>, void> {
    static constexpr bool kEnabled = kEnableTrace;
    __aicore__ static inline uint64_t now(const AicTileExecutor2B<kEnableTrace>& exec) {
        return exec.trace_now();
    }
    __aicore__ static inline void record(
        AicTileExecutor2B<kEnableTrace>& exec, uint64_t t0, uint64_t t1,
        uint32_t kind, uint32_t slot, uint32_t n_tile, uint32_t expert
    ) {
        if constexpr (kEnableTrace) {
            exec.trace_record_raw(t0, t1, kind, slot, n_tile, expert);
        }
    }
};

__attribute__((noinline)) __aicore__ inline void run_gmm_pool_m256n256(
    const RunConfig& run, uint32_t local_id, uint32_t pool_size, bool external_dispatcher
) {
    if (local_id >= pool_size || pool_size == 0u || pool_size > kMaxAICores) return;
    if (run.gmm_trace_enabled != 0u && run.gmm_trace_buf != 0u) {
        auto* tbuf = reinterpret_cast<__gm__ GmmTraceBuffer*>(static_cast<uintptr_t>(run.gmm_trace_buf));
        AicTileExecutor2B<true> executor(tbuf, local_id);
        run_gmm_worker_2b<DeviceMemOps>(run, local_id, executor, external_dispatcher);
        executor.finish();
    } else {
        AicTileExecutor2B<false> executor(nullptr, local_id);
        run_gmm_worker_2b<DeviceMemOps>(run, local_id, executor, external_dispatcher);
        executor.finish();
    }
}

__aicore__ inline void run_gmm_dispatcher_aiv_m256n256(
    const RunConfig& run, bool publish_idle_diag = false
) {
    run_gmm_dispatcher_worker_2b<DeviceMemOps>(run, publish_idle_diag);
    asc_sync_pipe(PIPE_ALL);
}

#else  // Native M256xN256 or non-(128,512) compile-time block geometry

__attribute__((noinline)) __aicore__ inline void run_gmm_pool_m256n256(
    const RunConfig& run, uint32_t local_id, uint32_t pool_size, bool external_dispatcher
) {
    if (external_dispatcher) {
        run_gmm_pool_external_dispatch(run, local_id, pool_size);
    } else {
        run_gmm_pool(run, local_id, pool_size);
    }
}

__aicore__ inline void run_gmm_dispatcher_aiv_m256n256(
    const RunConfig& run, bool publish_idle_diag = false
) {
    run_gmm_dispatcher_aiv(run, publish_idle_diag);
}

#endif  // (DEEP_GEMM_POOLED_BLOCK_M == 128u) && (DEEP_GEMM_POOLED_BLOCK_N == 512u)

#endif  // __CCE__

}  // namespace deep_gemm::megamoe_pooled
