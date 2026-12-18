#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// MegaMoE v2 GMM pool cooperative scheduler and state machine.
//
// Design (aligned with MM-001..MM-016 and confirmed I-01..I-07):
//   - Zero-CAS, zero-dedicated-core-waste: worker 0 cooperatively pumps schedule_step()
//     between its own Cube GEMM tiles and owns all per-block/per-expert state transitions,
//     error publication (MM-005 single publisher), GDone, W1Free/W2Free, and GEnd.
//   - Per-worker lock-free SPSC inbox & completion queues (128 B isolated indices):
//     works with any G pool size N_G in [1, 32] without fixed-32-core assumptions.
//   - Dual Locality Domain affinity: assigns n < N_tiles/2 preferentially to domain-0 AICs
//     (phys_aic < 16) and n >= N_tiles/2 to domain-1 AICs (phys_aic >= 16), overflowing to
//     idle workers in the other domain for dynamic load balance.
//   - Shared-first priority: shared GMM1/GMM2 (zero-copy X/X_SF + FP8 weights) run first to
//     hide Dispatch communication and W-pool pre-expansion of routed experts 0, 1, 2.
//   - Strict lockstep 3+3 weight pool release (A2): for every routed expert e (including
//     empty experts with ExpertBlockCount[e] == 0), G observes W{1,2}Ready[e%3] == 1+e/3
//     before publishing W{1,2}Free[e%3] == 1+e/3, preventing skipped generations.

#include <cstdint>

#include <deep_gemm/megamoe_pooled/common.hpp>

namespace deep_gemm::megamoe_pooled {

inline constexpr uint32_t kGmmWorkerQueueCap = 32u;
inline constexpr uint32_t kGmmWorkerQueueMask = kGmmWorkerQueueCap - 1u;
static_assert((kGmmWorkerQueueCap & kGmmWorkerQueueMask) == 0u);

enum class GmmTaskFlags : uint32_t {
    kNone = 0u,
    kIsLastWeightReader = 1u << 0,
};

// Avoid alignas(>8) on device stack structs: Bisheng 15.0.5 AIC backend can place
// alignas(32) locals at 8-byte-only stack offsets while LLVM lowers field offsets
// with bitwise OR, silently corrupting fields. GM arrays remain 64 B aligned inside
// alignas(128) GmmWorkerChannel.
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

// Device-coherent field-wise helpers for cross-AIC __gm__ SPSC queue entries
// (Bisheng forbids direct __gm__ <-> local struct copy/assign and requires uncached
// device loads/stores across distinct AIC cores).
template <typename MemOps>
__aicore__ inline void store_gmm_task(__gm__ GmmTask* dst, const GmmTask& src) {
    MemOps::store32(&dst->slot, src.slot);
    MemOps::store32(&dst->gen, src.gen);
    MemOps::store32(&dst->b, src.b);
    MemOps::store32(&dst->layer, src.layer);
    MemOps::store32(&dst->kind, src.kind);
    MemOps::store32(&dst->expert, src.expert);
    MemOps::store32(&dst->first, src.first);
    MemOps::store32(&dst->valid, src.valid);
    MemOps::store32(&dst->n_tile, src.n_tile);
    MemOps::store32(&dst->flags, src.flags);
}

template <typename MemOps>
__aicore__ inline GmmTask load_gmm_task(const __gm__ GmmTask* src) {
    GmmTask dst{};
    dst.slot = MemOps::load32(&src->slot);
    dst.gen = MemOps::load32(&src->gen);
    dst.b = MemOps::load32(&src->b);
    dst.layer = MemOps::load32(&src->layer);
    dst.kind = MemOps::load32(&src->kind);
    dst.expert = MemOps::load32(&src->expert);
    dst.first = MemOps::load32(&src->first);
    dst.valid = MemOps::load32(&src->valid);
    dst.n_tile = MemOps::load32(&src->n_tile);
    dst.flags = MemOps::load32(&src->flags);
    return dst;
}

template <typename MemOps>
__aicore__ inline void store_gmm_done(__gm__ GmmDoneRecord* dst, const GmmDoneRecord& src) {
    MemOps::store32(&dst->slot, src.slot);
    MemOps::store32(&dst->gen, src.gen);
    MemOps::store32(&dst->layer, src.layer);
    MemOps::store32(&dst->n_tile, src.n_tile);
    MemOps::store32(&dst->err_code, src.err_code);
    MemOps::store32(&dst->err_obj_kind, src.err_obj_kind);
    MemOps::store32(&dst->err_obj_id, src.err_obj_id);
    MemOps::store32(&dst->err_expected, src.err_expected);
    MemOps::store32(&dst->err_observed, src.err_observed);
}

template <typename MemOps>
__aicore__ inline GmmDoneRecord load_gmm_done(const __gm__ GmmDoneRecord* src) {
    GmmDoneRecord dst{};
    dst.slot = MemOps::load32(&src->slot);
    dst.gen = MemOps::load32(&src->gen);
    dst.layer = MemOps::load32(&src->layer);
    dst.n_tile = MemOps::load32(&src->n_tile);
    dst.err_code = MemOps::load32(&src->err_code);
    dst.err_obj_kind = MemOps::load32(&src->err_obj_kind);
    dst.err_obj_id = MemOps::load32(&src->err_obj_id);
    dst.err_expected = MemOps::load32(&src->err_expected);
    dst.err_observed = MemOps::load32(&src->err_observed);
    return dst;
}

struct alignas(128) GmmWorkerChannel {
    SignalSlot inbox_tail;  // Written by worker 0, read by worker w
    SignalSlot inbox_head;  // Written by worker w, read by worker 0
    SignalSlot done_tail;   // Written by worker w, read by worker 0
    SignalSlot done_head;   // Written by worker 0, read by worker w
    GmmTask inbox[kGmmWorkerQueueCap];
    GmmDoneRecord done[kGmmWorkerQueueCap];
};
static_assert(sizeof(GmmWorkerChannel) % 128u == 0u);
static_assert(offsetof(GmmWorkerChannel, inbox) % 64u == 0u);
static_assert(offsetof(GmmWorkerChannel, done) % 64u == 0u);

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
    uint32_t next_n;
    uint32_t gu_done;
    uint32_t z_done;
    uint32_t reserved[2];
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

struct alignas(128) GmmPoolHeader {
    SignalSlot pool_shutdown;  // 0 = active, 1 = normal exit, 2 = aborted
    GmmWorkerChannel workers[kMaxAICores];
    // Worker-0 private persistent scheduler state follows in GM (zero-initialized before epoch):
    uint32_t initialized;
    uint32_t d_end_seen;
    uint32_t nblocks;
    uint32_t discovered_blocks;
    uint32_t completed_blocks;
    uint32_t aborted;
    uint32_t cur_expert[2][kWeightPoolSlots];
    uint32_t slot_ready_seen[2][kWeightPoolSlots];
    uint32_t worker_in_flight[kMaxAICores];
    uint32_t worker_domain[kMaxAICores];
    uint32_t num_workers;
    uint32_t rr_cursor[kNumLocalityDomains];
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
// Worker-0 cooperative scheduler engine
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
        for (uint32_t w = 0u; w < ng; ++w) {
            hdr->worker_in_flight[w] = 0u;
            hdr->worker_domain[w] = 0u;
        }
        for (uint32_t phys = 0u; phys < kMaxAICores; ++phys) {
            if (cfg.pool_map.aic_pool[phys] == static_cast<uint32_t>(PoolId::kG)) {
                const uint32_t lid = cfg.pool_map.aic_local_id[phys];
                if (lid < ng) {
                    hdr->worker_domain[lid] = phys / kNumAICoresPerDomain;
                }
            }
        }
        for (uint32_t s = 0u; s < B; ++s) {
            blocks[s].expected_gen = 1u;
            blocks[s].phase = static_cast<uint32_t>(BlockTrackPhase::kFree);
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
        hdr->rr_cursor[0] = 0u;
        hdr->rr_cursor[1] = 0u;
        hdr->d_end_seen = 0u;
        hdr->nblocks = 0u;
        hdr->discovered_blocks = 0u;
        hdr->completed_blocks = 0u;
        hdr->aborted = 0u;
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

    __aicore__ bool check_external_abort() {
        if (hdr->aborted != 0u) return true;
        if (any_abort_active<MemOps>(cfg)) {
            trigger_abort(ErrorCode::kOk, ObjectKind::kNone, kNone, 0u, 0u);
            return true;
        }
        return false;
    }

    __aicore__ uint32_t total_in_flight() const {
        uint32_t sum = 0u;
        for (uint32_t w = 0u; w < hdr->num_workers; ++w) sum += hdr->worker_in_flight[w];
        return sum;
    }

    // Drain all SPSC completion rings from workers 0..N_G-1.
    __aicore__ void drain_completions() {
        const uint32_t ng = hdr->num_workers;
        for (uint32_t w = 0u; w < ng; ++w) {
            auto& ch = hdr->workers[w];
            const uint32_t d_tail = MemOps::load32(&ch.done_tail.value);
            uint32_t d_head = MemOps::load32(&ch.done_head.value);
            if (d_head == d_tail) continue;
            MemOps::barrier_ddr();
            while (d_head != d_tail) {
                const GmmDoneRecord rec = load_gmm_done<MemOps>(&ch.done[d_head & kGmmWorkerQueueMask]);
                const uint32_t s = rec.slot;
                const uint32_t g = rec.gen;
                const uint32_t layer = rec.layer;
                const uint32_t err_code = rec.err_code;
                const uint32_t err_ok = rec.err_obj_kind;
                const uint32_t err_oid = rec.err_obj_id;
                const uint32_t err_exp = rec.err_expected;
                const uint32_t err_obs = rec.err_observed;
                ++d_head;
                if (hdr->worker_in_flight[w] > 0u) --hdr->worker_in_flight[w];

                if (err_code != static_cast<uint32_t>(ErrorCode::kOk)) {
                    trigger_abort(static_cast<ErrorCode>(err_code), static_cast<ObjectKind>(err_ok),
                                  err_oid, err_exp, err_obs);
                    continue;
                }
                if (hdr->aborted != 0u || s >= B) continue;

                auto& bt = blocks[s];
                if (bt.expected_gen != g) continue;

                if (layer == 1u) {
                    const uint32_t need_a = bt.kind == static_cast<uint32_t>(BlockKind::kShared) ? A_shared : A_routed;
                    ++bt.gu_done;
                    if (bt.gu_done == need_a) {
                        if (bt.kind == static_cast<uint32_t>(BlockKind::kRouted)) {
                            ++experts[bt.expert].w1_retired_blocks;
                        }
                        bt.next_n = 0u;
                        bt.phase = static_cast<uint32_t>(BlockTrackPhase::kReadyGmm2);
                    }
                } else if (layer == 2u) {
                    ++bt.z_done;
                    if (bt.z_done == O) {
                        if (bt.kind == static_cast<uint32_t>(BlockKind::kRouted)) {
                            ++experts[bt.expert].w2_retired_blocks;
                        }
                        // All O ZReady[s,j]=g and all PIPE_MTE2/PIPE_FIX retired before GDone[s]=g
                        MemOps::barrier_ddr();
                        MemOps::store32(signal_ptr(cfg.workspace_base, cfg.regions.g_done, s), g);
                        ++hdr->completed_blocks;
                        ++bt.expected_gen;
                        bt.phase = static_cast<uint32_t>(BlockTrackPhase::kFree);
                    }
                }
            }
            MemOps::barrier_ddr();
            MemOps::store32(&ch.done_head.value, d_head);
        }
    }

    // Discover newly arrived PlanReady[s], XReady[s], ExpertBlockCount[e], DEnd.
    __aicore__ void poll_upstream_signals() {
        // 1. Poll ExpertBlockCount[0..L-1] (128 B slots: {count, ready_epoch})
        for (uint32_t e = 0u; e < L; ++e) {
            if (experts[e].count_known != 0u) continue;
            auto* ec_slot = expert_count_slot_ptr(cfg.workspace_base, cfg.regions, e);
            const uint32_t rep = MemOps::load32(&ec_slot->ready_epoch);
            if (rep == cfg.epoch) {
                MemOps::barrier_ddr();
                const uint32_t cnt = MemOps::load32(&ec_slot->count);
                experts[e].total_blocks = cnt;
                experts[e].count_known = 1u;
                if (experts[e].discovered_blocks > cnt) {
                    trigger_abort(ErrorCode::kInvalidParamOrRoute, ObjectKind::kLogicalBlock,
                                  e, cnt, experts[e].discovered_blocks);
                    return;
                }
            } else if (rep != 0u) {
                trigger_abort(ErrorCode::kGenerationError, ObjectKind::kWeightSlot, e, cfg.epoch, rep);
                return;
            }
        }

        // 2. Poll PlanReady[s] and XReady[s]
        for (uint32_t s = 0u; s < B; ++s) {
            auto& bt = blocks[s];
            const uint32_t phase = bt.phase;
            if (phase == static_cast<uint32_t>(BlockTrackPhase::kFree)) {
                const uint32_t exp_g = bt.expected_gen;
                const uint32_t pr = MemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.plan_ready, s));
                if (pr == 0u || pr + 1u == exp_g) continue;
                if (pr != exp_g) {
                    trigger_abort(ErrorCode::kGenerationError, ObjectKind::kLogicalBlock, s, exp_g, pr);
                    return;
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
                    return;
                }
                if (d_b != expected_b) {
                    trigger_abort(ErrorCode::kInvalidParamOrRoute, ObjectKind::kLogicalBlock, s, expected_b, d_b);
                    return;
                }
                if (d_valid == 0u || d_valid > kBlockM || d_kind > 1u) {
                    trigger_abort(ErrorCode::kInvalidParamOrRoute, ObjectKind::kLogicalBlock, d_b, kBlockM, d_valid);
                    return;
                }
                if (d_kind == static_cast<uint32_t>(BlockKind::kShared)) {
                    if (cfg.shape.num_shared_experts == 0u || d_expert != kNone ||
                        d_first > cfg.shape.num_tokens || d_valid > cfg.shape.num_tokens - d_first) {
                        trigger_abort(ErrorCode::kInvalidParamOrRoute, ObjectKind::kLogicalBlock, d_b,
                                      cfg.shape.num_tokens, d_first + d_valid);
                        return;
                    }
                } else {
                    if (d_expert >= L) {
                        trigger_abort(ErrorCode::kInvalidParamOrRoute, ObjectKind::kLogicalBlock, d_b, L, d_expert);
                        return;
                    }
                    ++experts[d_expert].discovered_blocks;
                    if (experts[d_expert].count_known != 0u &&
                        experts[d_expert].discovered_blocks > experts[d_expert].total_blocks) {
                        trigger_abort(ErrorCode::kInvalidParamOrRoute, ObjectKind::kLogicalBlock, d_b,
                                      experts[d_expert].total_blocks, experts[d_expert].discovered_blocks);
                        return;
                    }
                }
                bt.b = d_b;
                bt.kind = d_kind;
                bt.expert = d_expert;
                bt.first = d_first;
                bt.valid = d_valid;
                bt.next_n = 0u;
                bt.gu_done = 0u;
                bt.z_done = 0u;
                bt.phase = static_cast<uint32_t>(BlockTrackPhase::kWaitX);
                ++hdr->discovered_blocks;
                if (hdr->d_end_seen != 0u && hdr->discovered_blocks > hdr->nblocks) {
                    trigger_abort(ErrorCode::kInvalidParamOrRoute, ObjectKind::kLogicalBlock, d_b,
                                  hdr->nblocks, hdr->discovered_blocks);
                    return;
                }
            }

            if (bt.phase == static_cast<uint32_t>(BlockTrackPhase::kWaitX)) {
                const uint32_t exp_g = bt.expected_gen;
                const uint32_t xr = MemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.x_ready, s));
                if (xr == exp_g) {
                    MemOps::barrier_ddr();
                    bt.phase = static_cast<uint32_t>(BlockTrackPhase::kReadyGmm1);
                } else if (xr != 0u && xr + 1u != exp_g) {
                    trigger_abort(ErrorCode::kGenerationError, ObjectKind::kLogicalBlock, bt.b, exp_g, xr);
                    return;
                }
            }
        }

        // 3. Poll DEnd
        if (hdr->d_end_seen == 0u) {
            const uint32_t de = MemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.d_end, 0u));
            if (de == cfg.epoch) {
                MemOps::barrier_ddr();
                hdr->nblocks = MemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.nblocks, 0u));
                hdr->d_end_seen = 1u;
                if (hdr->discovered_blocks > hdr->nblocks) {
                    trigger_abort(ErrorCode::kInvalidParamOrRoute, ObjectKind::kLogicalBlock,
                                  0u, hdr->nblocks, hdr->discovered_blocks);
                    return;
                }
            } else if (de != 0u) {
                trigger_abort(ErrorCode::kGenerationError, ObjectKind::kNone, 0u, cfg.epoch, de);
                return;
            }
        }
    }

    // Advance fixed 3+3 weight pools: observe W{1,2}Ready[slot]==round, and when
    // ExpertBlockCount[e] is known and all blocks for e retired (including 0 empty blocks),
    // publish W{1,2}Free[slot]=round in strict lockstep.
    __aicore__ void advance_weight_pools() {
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
                            return;
                        }
                        MemOps::barrier_ddr();
                        hdr->slot_ready_seen[layer][slot] = 1u;
                    }

                    // Only release slot once WReady==round was seen AND ExpertBlockCount[e] is known
                    // AND all blocks of expert e retired MTE2 reads (0 == 0 for empty experts).
                    if (experts[e].count_known == 0u) break;
                    const uint32_t retired = (layer == 0u) ? experts[e].w1_retired_blocks
                                                           : experts[e].w2_retired_blocks;
                    if (retired < experts[e].total_blocks) break;

                    MemOps::barrier_ddr();
                    MemOps::store32(signal_ptr(cfg.workspace_base, free_reg, slot), round);
                    hdr->cur_expert[layer][slot] = e + kWeightPoolSlots;
                    hdr->slot_ready_seen[layer][slot] = 0u;
                }
            }
        }
    }

    // Pick least-loaded worker with preference for preferred_domain; avoid overloading
    // worker 0 with partial-ActReady GMM2 tasks when N_G > 1 so dispatcher stays responsive.
    __aicore__ uint32_t pick_worker(uint32_t preferred_domain, bool allow_worker0) {
        const uint32_t ng = hdr->num_workers;
        const uint32_t start_w = (allow_worker0 || ng == 1u) ? 0u : 1u;
        constexpr uint32_t kMaxQueueDepthPerWorker = 4u;

        uint32_t best_w = kNone;
        uint32_t best_score = ~uint32_t{0};

        // Pass over workers starting from round-robin cursor for balanced spread
        const uint32_t rr = hdr->rr_cursor[preferred_domain & 1u];
        for (uint32_t i = 0u; i < ng; ++i) {
            const uint32_t w = (rr + i) % ng;
            if (w < start_w) continue;
            auto& ch = hdr->workers[w];
            const uint32_t head = MemOps::load32(&ch.inbox_head.value);
            const uint32_t tail = MemOps::load32(&ch.inbox_tail.value);
            const uint32_t queued = tail - head;
            if (queued >= kGmmWorkerQueueCap - 1u) continue;
            const uint32_t inflight = hdr->worker_in_flight[w];
            if (inflight >= kMaxQueueDepthPerWorker) continue;
            const uint32_t domain_penalty = (hdr->worker_domain[w] == preferred_domain) ? 0u : 16u;
            // Give workers 1..ng-1 slight preference over worker 0 so worker 0 stays nimble
            const uint32_t w0_penalty = (w == 0u && ng > 1u) ? 1u : 0u;
            const uint32_t score = domain_penalty + inflight * 2u + w0_penalty;
            if (score < best_score) {
                best_score = score;
                best_w = w;
            }
        }
        if (best_w != kNone) {
            hdr->rr_cursor[preferred_domain & 1u] = (best_w + 1u) % ng;
        }
        return best_w;
    }

    __aicore__ bool enqueue_task(uint32_t w, const GmmTask& task) {
        auto& ch = hdr->workers[w];
        const uint32_t tail = MemOps::load32(&ch.inbox_tail.value);
        store_gmm_task<MemOps>(&ch.inbox[tail & kGmmWorkerQueueMask], task);
        MemOps::barrier_ddr();
        MemOps::store32(&ch.inbox_tail.value, tail + 1u);
        ++hdr->worker_in_flight[w];
        return true;
    }

    __aicore__ bool is_weight_ready_for_block(uint32_t layer_idx, uint32_t expert) const {
        const uint32_t slot = weight_slot_for_expert(expert);
        return hdr->cur_expert[layer_idx][slot] == expert && hdr->slot_ready_seen[layer_idx][slot] != 0u;
    }

    __aicore__ bool all_act_ready(uint32_t s, uint32_t g, uint32_t num_a) const {
        const uint32_t Amax = cfg.shape.a_max();
        for (uint32_t a = 0u; a < num_a; ++a) {
            if (MemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.act_ready,
                                          act_ready_flat_idx(s, a, Amax))) != g) {
                return false;
            }
        }
        return true;
    }

    // Dispatch ready GEMM tiles in priority order:
    //   1. Shared GMM1 & Shared GMM2 (zero-copy, highest priority)
    //   2. Routed GMM2 (frees W2Pool & row-block slots)
    //   3. Routed GMM1 (feeds SwiGLU & frees W1Pool)
    __aicore__ void dispatch_ready_tasks() {
        const uint32_t Amax = cfg.shape.a_max();

        auto dispatch_block_layer = [&](uint32_t s, uint32_t layer, uint32_t num_tiles, bool allow_w0) __aicore__ {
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
            while (bt.next_n < num_tiles) {
                const uint32_t n = bt.next_n;
                const uint32_t pref_dom = (n * kNumLocalityDomains < num_tiles) ? 0u : 1u;
                const uint32_t w = pick_worker(pref_dom, allow_w0);
                if (w == kNone) return;
                GmmTask t{};
                t.slot = s;
                t.gen = bt.expected_gen;
                t.b = bt.b;
                t.layer = layer;
                t.kind = bt.kind;
                t.expert = bt.expert;
                t.first = bt.first;
                t.valid = bt.valid;
                t.n_tile = n;
                t.flags = task_flags;
                enqueue_task(w, t);
                ++bt.next_n;
            }
            if (is_routed) {
                if (layer == 1u) {
                    ++experts[bt.expert].w1_dispatched_blocks;
                } else {
                    ++experts[bt.expert].w2_dispatched_blocks;
                }
            }
            bt.phase = (layer == 1u) ? static_cast<uint32_t>(BlockTrackPhase::kGmm1Inflight)
                                     : static_cast<uint32_t>(BlockTrackPhase::kGmm2Inflight);
        };

        // Priority 1: Shared GMM1 & Shared GMM2
        for (uint32_t s = 0u; s < B; ++s) {
            auto& bt = blocks[s];
            if (bt.kind != static_cast<uint32_t>(BlockKind::kShared)) continue;
            if (bt.phase == static_cast<uint32_t>(BlockTrackPhase::kReadyGmm1)) {
                dispatch_block_layer(s, 1u, A_shared, true);
            } else if (bt.phase == static_cast<uint32_t>(BlockTrackPhase::kReadyGmm2)) {
                const uint32_t a0 = MemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.act_ready,
                                                              act_ready_flat_idx(s, 0u, Amax)));
                if (a0 == bt.expected_gen) {
                    const bool all_ok = all_act_ready(s, bt.expected_gen, A_shared);
                    dispatch_block_layer(s, 2u, O, all_ok);
                }
            }
        }

        // Priority 2: Routed GMM2
        for (uint32_t s = 0u; s < B; ++s) {
            auto& bt = blocks[s];
            if (bt.kind != static_cast<uint32_t>(BlockKind::kRouted)) continue;
            if (bt.phase != static_cast<uint32_t>(BlockTrackPhase::kReadyGmm2)) continue;
            if (!is_weight_ready_for_block(1u, bt.expert)) continue;
            const uint32_t a0 = MemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.act_ready,
                                                          act_ready_flat_idx(s, 0u, Amax)));
            if (a0 == bt.expected_gen) {
                const bool all_ok = all_act_ready(s, bt.expected_gen, A_routed);
                dispatch_block_layer(s, 2u, O, all_ok);
            }
        }

        // Priority 3: Routed GMM1
        for (uint32_t s = 0u; s < B; ++s) {
            auto& bt = blocks[s];
            if (bt.kind != static_cast<uint32_t>(BlockKind::kRouted)) continue;
            if (bt.phase != static_cast<uint32_t>(BlockTrackPhase::kReadyGmm1)) continue;
            if (!is_weight_ready_for_block(0u, bt.expert)) continue;
            dispatch_block_layer(s, 1u, A_routed, true);
        }
    }

    __aicore__ bool all_experts_released() const {
        for (uint32_t layer = 0u; layer < 2u; ++layer) {
            for (uint32_t slot = 0u; slot < kWeightPoolSlots; ++slot) {
                if (hdr->cur_expert[layer][slot] < L) return false;
            }
        }
        return true;
    }

    // Run one cooperative scheduler step. Returns true when the entire G pool should exit.
    __aicore__ bool step() {
        if (hdr->initialized == 0u) init();
        drain_completions();
        if (check_external_abort()) {
            // Wait for all workers' in-flight tiles to drain before exiting
            return total_in_flight() == 0u;
        }
        poll_upstream_signals();
        if (hdr->aborted != 0u) return total_in_flight() == 0u;
        advance_weight_pools();
        if (hdr->aborted != 0u) return total_in_flight() == 0u;
        dispatch_ready_tasks();

        if (hdr->d_end_seen != 0u &&
            hdr->completed_blocks == hdr->nblocks &&
            all_experts_released() &&
            total_in_flight() == 0u) {
            MemOps::barrier_ddr();
            MemOps::store32(signal_ptr(cfg.workspace_base, cfg.regions.g_end, 0u), cfg.epoch);
            MemOps::store32(&hdr->pool_shutdown.value, 1u);
            return true;
        }
        return false;
    }
};

// -----------------------------------------------------------------------------
// Generic G-pool worker loop (shared by Ascend A5 AIC and Host CPU tests)
// -----------------------------------------------------------------------------

template <typename MemOps, typename TileExecutor>
__aicore__ inline void run_gmm_worker(
    const RunConfig& cfg, uint32_t worker_id, TileExecutor& executor
) {
    auto* hdr = gmm_header_ptr(cfg);
    auto& ch = hdr->workers[worker_id];
    uint32_t local_head = 0u;
    uint32_t local_done_tail = 0u;

    if (worker_id == 0u) {
        GmmDispatcher<MemOps> dispatcher(cfg);
        dispatcher.init();

        while (true) {
            const bool done = dispatcher.step();
            const uint32_t tail = MemOps::load32(&ch.inbox_tail.value);
            if (local_head != tail) {
                MemOps::barrier_ddr();
                const GmmTask task = load_gmm_task<MemOps>(&ch.inbox[local_head & kGmmWorkerQueueMask]);
                ++local_head;
                MemOps::store32(&ch.inbox_head.value, local_head);

                GmmDoneRecord rec{};
                rec.slot = task.slot;
                rec.gen = task.gen;
                rec.layer = task.layer;
                rec.n_tile = task.n_tile;
                rec.err_code = static_cast<uint32_t>(ErrorCode::kOk);

                // Execute tile (with cooperative abort polling callback)
                executor.execute(cfg, task, rec, [&]() __aicore__ -> bool {
                    return any_abort_active<MemOps>(cfg) ||
                           MemOps::load32(&hdr->pool_shutdown.value) == 2u;
                });

                store_gmm_done<MemOps>(&ch.done[local_done_tail & kGmmWorkerQueueMask], rec);
                ++local_done_tail;
                MemOps::barrier_ddr();
                MemOps::store32(&ch.done_tail.value, local_done_tail);
                continue;
            }
            if (done) break;
            executor.flush_pending();
            MemOps::backoff(32u);
        }
        executor.flush_pending();
        return;
    }

    // Workers 1..N_G-1: lock-free SPSC consumer loop
    while (true) {
        const uint32_t tail = MemOps::load32(&ch.inbox_tail.value);
        if (local_head != tail) {
            MemOps::barrier_ddr();
            const GmmTask task = load_gmm_task<MemOps>(&ch.inbox[local_head & kGmmWorkerQueueMask]);
            ++local_head;
            MemOps::store32(&ch.inbox_head.value, local_head);

            GmmDoneRecord rec{};
            rec.slot = task.slot;
            rec.gen = task.gen;
            rec.layer = task.layer;
            rec.n_tile = task.n_tile;
            rec.err_code = static_cast<uint32_t>(ErrorCode::kOk);

            if (MemOps::load32(&hdr->pool_shutdown.value) != 2u && !any_abort_active<MemOps>(cfg)) {
                executor.execute(cfg, task, rec, [&]() __aicore__ -> bool {
                    return any_abort_active<MemOps>(cfg) ||
                           MemOps::load32(&hdr->pool_shutdown.value) == 2u;
                });
            }

            store_gmm_done<MemOps>(&ch.done[local_done_tail & kGmmWorkerQueueMask], rec);
            ++local_done_tail;
            MemOps::barrier_ddr();
            MemOps::store32(&ch.done_tail.value, local_done_tail);
            continue;
        }
        executor.flush_pending();
        const uint32_t shut = MemOps::load32(&hdr->pool_shutdown.value);
        if (shut != 0u) {
            // Re-check tail once after observing shutdown to drain any last-dispatched task
            if (MemOps::load32(&ch.inbox_tail.value) == local_head) break;
        } else {
            MemOps::backoff(32u);
        }
    }
    executor.flush_pending();
}

}  // namespace deep_gemm::megamoe_pooled
