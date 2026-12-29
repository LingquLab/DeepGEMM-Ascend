#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// MegaMoE v2 Weights Pool (②): private workspace layout, K32 row-sharding helpers,
// and lightweight scalar WeightsPlan loader (single authoritative ABI from common.hpp).

#include <cstddef>
#include <cstdint>

#include <deep_gemm/megamoe_pooled/common.hpp>

namespace deep_gemm::megamoe_pooled::weights {

inline constexpr uint32_t kCmdIdle = 0u;
inline constexpr uint32_t kCmdExpand = 1u;
inline constexpr uint32_t kCmdFinish = 2u;
inline constexpr uint32_t kCmdAbort = 3u;
inline constexpr uint32_t kCmdExpandAndFinish = 4u;

inline constexpr uint32_t kDefaultMaxChunkK32 = 5u;  // K160 -> 240 KiB double-buffered UB (verified on A5)

// Optional RunConfig::flags[16..25] toggles for half-domain baton-relay rotation (0 = disabled).
inline constexpr uint32_t kFlagWeightsRotateEnable = 1u << 16;
inline constexpr uint32_t kFlagWeightsRotateGranShift = 17u;
inline constexpr uint32_t kFlagWeightsRotateGranMask = 0xfu;
inline constexpr uint32_t kFlagWeightsRotateActive8 = 1u << 21;
inline constexpr uint32_t kFlagWeightsRotateStrictHandoff = 1u << 22;
inline constexpr uint32_t kFlagWeightsRotateFastE0 = 1u << 23;
inline constexpr uint32_t kFlagWeightsRotateBackoffShift = 24u;
inline constexpr uint32_t kFlagWeightsRotateBackoffMask = 0x3u;

// Optional RunConfig::flags[26..29] toggles for Pool W BIU/HBM bandwidth throttling (0 = disabled):
//   - bit 26: strictly-serial single-buffer UB pipeline (MTE2 -> PIPE_V -> MTE3, zero overlap)
//   - bit 27: apply bit 26 / bits 28..29 throttling only for expert >= 1 (keep expert 0 fast)
//   - bits 28..29: active small-grain AIV W4 read chunk size (0 = full, 1 = 4 KiB, 2 = 2 KiB, 3 = 1 KiB)
inline constexpr uint32_t kFlagWeightsSingleBufSerial = 1u << 26;
inline constexpr uint32_t kFlagWeightsThrottleFromE1 = 1u << 27;
inline constexpr uint32_t kFlagWeightsReadGrainShift = 28u;
inline constexpr uint32_t kFlagWeightsReadGrainMask = 0x3u;

__aicore__ constexpr uint32_t decode_weights_read_grain_bytes(uint32_t flags) {
    const uint32_t code = (flags >> kFlagWeightsReadGrainShift) & kFlagWeightsReadGrainMask;
    switch (code) {
        case 1u: return 4096u;
        case 2u: return 2048u;
        case 3u: return 1024u;
        default: return 0u;
    }
}

__aicore__ constexpr uint32_t decode_rotate_gran(uint32_t flags) {
    const uint32_t raw = (flags >> kFlagWeightsRotateGranShift) & kFlagWeightsRotateGranMask;
    return raw == 0u ? 2u : raw;
}

__aicore__ constexpr uint64_t decode_rotate_backoff(uint32_t flags) {
    const uint32_t code = (flags >> kFlagWeightsRotateBackoffShift) & kFlagWeightsRotateBackoffMask;
    switch (code) {
        case 1u: return 256ull;
        case 2u: return 512ull;
        case 3u: return 1024ull;
        default: return 64ull;
    }
}

struct RotateChainInfo {
    uint8_t active_chains;  // 4 (2/half-dom) or 8 (4/half-dom)
    uint8_t chain_id;       // [0, active_chains)
    uint8_t chain_pos;      // [0, chain_len); wave 0 has chain_pos == 0
    uint8_t chain_len;      // >= 1
    uint8_t next_lid;       // cyclic successor local_id on same chain
    uint8_t prev_lid;       // cyclic predecessor local_id on same chain
    uint8_t half_dom;       // 0 = upper (AIC 0..15, phys AIV 0..31), 1 = lower (AIC 16..31, phys AIV 32..63)
    uint8_t valid;          // 1 if resolved from physical half-domains, 0 if fallback
};
static_assert(sizeof(RotateChainInfo) == 8u);

template <typename PoolMapPtrOrRef>
__aicore__ inline RotateChainInfo resolve_rotate_chain_from_arrays(
    const PoolMapPtrOrRef& aiv_pool,
    const PoolMapPtrOrRef& aiv_local_id,
    uint32_t local_id,
    uint32_t pool_size,
    uint32_t active_per_dom
) {
    RotateChainInfo info{};
    if (pool_size == 0u || local_id >= pool_size || active_per_dom == 0u) return info;

    uint8_t dom_lids[2][kMaxAIVCores]{};
    uint32_t dom_cnt[2] = {0u, 0u};
    constexpr uint32_t kWPool = static_cast<uint32_t>(PoolId::kW);
    for (uint32_t phys = 0u; phys < kMaxAIVCores; ++phys) {
        if (aiv_pool[phys] != kWPool) continue;
        const uint32_t lid = aiv_local_id[phys];
        if (lid >= pool_size) continue;
        const uint32_t dom = (phys < (kMaxAIVCores / 2u)) ? 0u : 1u;
        dom_lids[dom][dom_cnt[dom]++] = static_cast<uint8_t>(lid);
    }

    if (dom_cnt[0] >= active_per_dom && dom_cnt[1] >= active_per_dom &&
        (dom_cnt[0] + dom_cnt[1]) == pool_size) {
        uint32_t my_dom = 0u;
        uint32_t my_idx = 0u;
        bool found = false;
        for (uint32_t d = 0u; d < 2u && !found; ++d) {
            for (uint32_t i = 0u; i < dom_cnt[d]; ++i) {
                if (dom_lids[d][i] == local_id) {
                    my_dom = d;
                    my_idx = i;
                    found = true;
                    break;
                }
            }
        }
        if (found) {
            const uint32_t slot = my_idx % active_per_dom;
            const uint32_t pos = my_idx / active_per_dom;
            const uint32_t len = (dom_cnt[my_dom] - slot + active_per_dom - 1u) / active_per_dom;
            const uint32_t next_pos = (pos + 1u < len) ? (pos + 1u) : 0u;
            const uint32_t prev_pos = (pos > 0u) ? (pos - 1u) : (len - 1u);
            info.active_chains = static_cast<uint8_t>(2u * active_per_dom);
            info.chain_id = static_cast<uint8_t>(my_dom * active_per_dom + slot);
            info.chain_pos = static_cast<uint8_t>(pos);
            info.chain_len = static_cast<uint8_t>(len);
            info.next_lid = dom_lids[my_dom][next_pos * active_per_dom + slot];
            info.prev_lid = dom_lids[my_dom][prev_pos * active_per_dom + slot];
            info.half_dom = static_cast<uint8_t>(my_dom);
            info.valid = 1u;
            return info;
        }
    }

    const uint32_t num_chains = (2u * active_per_dom < pool_size) ? (2u * active_per_dom) : pool_size;
    const uint32_t slot = local_id % num_chains;
    const uint32_t pos = local_id / num_chains;
    const uint32_t len = (pool_size - slot + num_chains - 1u) / num_chains;
    const uint32_t next_pos = (pos + 1u < len) ? (pos + 1u) : 0u;
    const uint32_t prev_pos = (pos > 0u) ? (pos - 1u) : (len - 1u);
    info.active_chains = static_cast<uint8_t>(num_chains);
    info.chain_id = static_cast<uint8_t>(slot);
    info.chain_pos = static_cast<uint8_t>(pos);
    info.chain_len = static_cast<uint8_t>(len);
    info.next_lid = static_cast<uint8_t>(next_pos * num_chains + slot);
    info.prev_lid = static_cast<uint8_t>(prev_pos * num_chains + slot);
    info.half_dom = static_cast<uint8_t>(slot >= (num_chains / 2u) ? 1u : 0u);
    info.valid = 0u;
    return info;
}

__aicore__ inline RotateChainInfo resolve_rotate_chain(
    const PoolMap& pm, uint32_t local_id, uint32_t pool_size, uint32_t active_per_dom
) {
    return resolve_rotate_chain_from_arrays(pm.aiv_pool, pm.aiv_local_id, local_id, pool_size, active_per_dom);
}

__aicore__ inline RotateChainInfo resolve_rotate_chain_gm(
    __gm__ const PoolMap* pm, uint32_t local_id, uint32_t pool_size, uint32_t active_per_dom
) {
    return resolve_rotate_chain_from_arrays(pm->aiv_pool, pm->aiv_local_id, local_id, pool_size, active_per_dom);
}

// 128 B isolated private slot written by coordinator (local_id == 0), read by all W workers.
// Coordinator writes payload fields -> barrier_ddr -> store32(&step_seq, next_seq).
struct alignas(128) CoordinatorSlot {
    uint32_t step_seq;
    uint32_t cmd_kind;
    uint32_t layer_idx;   // 0 = W1Pool, 1 = W2Pool
    uint32_t expert;      // local routed expert id [0, L)
    uint32_t slot;        // expert % 3
    uint32_t round;       // 1 + expert / 3
    uint32_t stop_epoch;  // Mirrored stop signal (epoch) to avoid multi-worker poll storms
    uint32_t reserved[25];
};
static_assert(sizeof(CoordinatorSlot) == 128u);
static_assert(offsetof(CoordinatorSlot, step_seq) == 0u);
static_assert(offsetof(CoordinatorSlot, stop_epoch) == 24u);

// 128 B isolated per-worker completion slot written by worker i, observed by coordinator.
struct alignas(128) WorkerDoneSlot {
    uint32_t done_step;
    uint32_t exit_epoch;
    uint32_t reserved[30];
};
static_assert(sizeof(WorkerDoneSlot) == 128u);
static_assert(offsetof(WorkerDoneSlot, done_step) == 0u);
static_assert(offsetof(WorkerDoneSlot, exit_epoch) == 4u);

// 128 B isolated per-worker error slot; coordinator forwards first error via publish_pool_error.
struct alignas(128) WorkerErrorSlot {
    uint32_t err_epoch;
    uint32_t code;
    uint32_t object_kind;
    uint32_t object_id;
    uint32_t expected;
    uint32_t observed;
    uint32_t reserved[26];
};
static_assert(sizeof(WorkerErrorSlot) == 128u);
static_assert(offsetof(WorkerErrorSlot, err_epoch) == 0u);

// Optional 128 B isolated per-worker timing slot for Stage 1 standalone microbenchmarks.
struct alignas(128) WorkerTimingSlot {
    uint64_t begin_cycle;
    uint64_t end_cycle;
    uint64_t expanded_bytes;
    uint64_t k32_strips;
    uint64_t reserved[12];
};
static_assert(sizeof(WorkerTimingSlot) == 128u);

// Optional zero-overhead per-worker timeline trace buffer (allocated externally only when --profile 1).
inline constexpr uint32_t kWeightsTraceCapPerWorker = 256u;

enum class WeightsTraceKind : uint32_t {
    kNone = 0u,
    kW1Expand = 1u,
    kW2Expand = 2u,
    kWaitWFree = 3u,
    kBarrierWait = 4u,
    kW1ReadyPub = 5u,
    kW2ReadyPub = 6u,
    kWaitCmd = 7u,
};

struct alignas(32) WeightsTraceEvent {
    uint64_t begin_cycle;
    uint64_t end_cycle;
    uint32_t kind;
    uint32_t expert;
    uint32_t slot;
    uint32_t layer;
};
static_assert(sizeof(WeightsTraceEvent) == 32u);

struct alignas(128) WeightsWorkerTrace {
    uint32_t count;
    uint32_t overflow;
    uint32_t reserved[30];
    WeightsTraceEvent events[kWeightsTraceCapPerWorker];
};
static_assert(sizeof(WeightsWorkerTrace) % 128u == 0u);

struct alignas(128) WeightsTraceBuffer {
    WeightsWorkerTrace workers[kMaxAIVCores];
};

__aicore__ constexpr uint64_t required_w_private_bytes(uint32_t pool_size, bool with_timing = false) {
    const uint64_t slots_per_worker = with_timing ? 3ull : 2ull;
    return (1ull + slots_per_worker * static_cast<uint64_t>(pool_size)) * kSignalStrideBytes;
}

__aicore__ inline __gm__ CoordinatorSlot* coordinator_slot_ptr(uint64_t ws_base, const RegionEntry& w_priv) {
    return region_ptr<CoordinatorSlot>(ws_base, w_priv, 0u);
}

__aicore__ inline __gm__ WorkerDoneSlot* worker_done_slot_ptr(
    uint64_t ws_base, const RegionEntry& w_priv, uint32_t worker_id
) {
    return region_ptr<WorkerDoneSlot>(
        ws_base, w_priv, (1ull + static_cast<uint64_t>(worker_id)) * kSignalStrideBytes
    );
}

// Dedicated 128 B isolated atomic arrival counter (reuses slot 0 of WorkerDoneSlot array,
// which worker 0 never writes as a peer completion slot; isolated from CoordinatorSlot).
__aicore__ inline __gm__ uint32_t* barrier_done_count_ptr(uint64_t ws_base, const RegionEntry& w_priv) {
    return &worker_done_slot_ptr(ws_base, w_priv, 0u)->done_step;
}

// Per-task atomic arrival counter laid out inside WorkerDoneSlot[0..pool_size-1].
// When 2*L <= pool_size (e.g., L=6 with 16 or 32 AIVs), each task owns a dedicated
// 128 B cache line (zero false sharing). When 2*L > pool_size (e.g., 3/4/7/8 AIVs),
// wraps cleanly across the 32 uint32_t words of each 128 B slot (up to 32*pool_size tasks).
__aicore__ inline __gm__ uint32_t* task_complete_slot_ptr(
    uint64_t ws_base, const RegionEntry& w_priv, uint32_t pool_size, uint32_t task
) {
    const uint32_t slot = task % pool_size;
    const uint32_t word = task / pool_size;
    auto* base = reinterpret_cast<__gm__ uint32_t*>(
        worker_done_slot_ptr(ws_base, w_priv, slot)
    );
    return base + word;
}

__aicore__ inline __gm__ WorkerErrorSlot* worker_error_slot_ptr(
    uint64_t ws_base, const RegionEntry& w_priv, uint32_t pool_size, uint32_t worker_id
) {
    return region_ptr<WorkerErrorSlot>(
        ws_base, w_priv,
        (1ull + static_cast<uint64_t>(pool_size) + static_cast<uint64_t>(worker_id)) * kSignalStrideBytes
    );
}

// Zero-ABI-breakage baton-relay slot helpers reusing existing required_w_private_bytes():
//   - wake_flag[worker_id] : dedicated 128 B cache line in WorkerDoneSlot[worker_id].done_step
//   - task_complete[task]  : WorkerErrorSlot[task % pool_size].reserved[task / pool_size] (offset >= 24 B)
//   - tasks_done           : CoordinatorSlot.reserved[16]
//   - error_claim          : CoordinatorSlot.reserved[1]
__aicore__ inline __gm__ uint32_t* worker_wake_flag_ptr(
    uint64_t ws_base, const RegionEntry& w_priv, uint32_t worker_id
) {
    return &worker_done_slot_ptr(ws_base, w_priv, worker_id)->done_step;
}

__aicore__ inline __gm__ uint32_t* rotate_task_complete_ptr(
    uint64_t ws_base, const RegionEntry& w_priv, uint32_t pool_size, uint32_t task
) {
    const uint32_t slot = task % pool_size;
    const uint32_t word = task / pool_size;
    return &worker_error_slot_ptr(ws_base, w_priv, pool_size, slot)->reserved[word];
}

__aicore__ inline __gm__ uint32_t* rotate_tasks_done_ptr(uint64_t ws_base, const RegionEntry& w_priv) {
    return &coordinator_slot_ptr(ws_base, w_priv)->reserved[16];
}

__aicore__ inline __gm__ uint32_t* rotate_error_claim_ptr(uint64_t ws_base, const RegionEntry& w_priv) {
    return &coordinator_slot_ptr(ws_base, w_priv)->reserved[1];
}

__aicore__ inline __gm__ WorkerTimingSlot* worker_timing_slot_ptr(
    uint64_t ws_base, const RegionEntry& w_priv, uint32_t pool_size, uint32_t worker_id
) {
    if (w_priv.bytes < required_w_private_bytes(pool_size, true)) return nullptr;
    return region_ptr<WorkerTimingSlot>(
        ws_base, w_priv,
        (1ull + 2ull * static_cast<uint64_t>(pool_size) + static_cast<uint64_t>(worker_id)) * kSignalStrideBytes
    );
}

// K-dimension sharding at K32 (32-row fractal) granularity (MM-016):
// For H=5120, 16 AIVs -> exact 10 K32 strips = 320 rows per core.
// For I=2304, 16 AIVs -> 5 or 4 K32 strips = 160 or 128 rows per core (0 idle cores).
struct K32Range {
    uint32_t begin;
    uint32_t end;
    uint32_t n_begin = 0u;
    uint32_t n_end = 0u;

    __aicore__ constexpr uint32_t count() const { return end > begin ? (end - begin) : 0u; }
    __aicore__ constexpr uint32_t n_count(uint32_t total_n) const {
        const uint32_t hi = (n_end > 0u && n_end <= total_n) ? n_end : total_n;
        return hi > n_begin ? (hi - n_begin) : 0u;
    }
};

__aicore__ constexpr K32Range compute_k32_range(uint32_t K, uint32_t local_id, uint32_t pool_size) {
    if (pool_size == 0u || local_id >= pool_size) return K32Range{0u, 0u};
    const uint32_t total_k32 = K / kMxGroupSize;
    const uint32_t begin = static_cast<uint32_t>((static_cast<uint64_t>(total_k32) * local_id) / pool_size);
    const uint32_t end = static_cast<uint32_t>((static_cast<uint64_t>(total_k32) * (local_id + 1u)) / pool_size);
    return K32Range{begin, end};
}

// Exact FP4 (E2M1 / 64) to FP8 (E4M3FN) nibble expansion matching vf_cast_fp4_to_fp8_scaled.
__aicore__ constexpr uint8_t expand_fp4_nibble(uint8_t nibble) {
    return static_cast<uint8_t>(((nibble & 8u) << 4u) | ((nibble & 7u) << 2u));
}

// Lightweight scalar copy of only the RunConfig fields needed by W pool (~320 B).
// Loaded via explicit scalar reads to avoid 2 KiB stack copies and CCE GM aggregate copy limits.
struct WeightsPlan {
    uint32_t protocol_version;
    uint32_t epoch;
    uint32_t rank;
    uint32_t num_ranks;
    uint32_t local_experts;
    uint32_t hidden;
    uint32_t intermediate_hidden;
    uint32_t reserved;
    uint32_t flags;
    RotateChainInfo rot;

    uint64_t workspace_base;
    uint64_t w4_l1;
    uint64_t w4_l2;
    uint64_t timeout_cycles;
    // Bitmask of W-pool local_id in [0, 64) physically located in Half 1 (AIV 32..63).
    // Under bit 17 (131072), Half 0 expands N in [0, split_n) into L2_0 and Half 1 expands
    // N in [split_n, n_blocks) into L2_1, aligning 1:1 with AIC dual-half L2 locality.
    uint64_t w_dom1_mask;

    RegionEntry w1_pool;
    RegionEntry w2_pool;
    RegionEntry expert_block_count;
    RegionEntry w1_ready;
    RegionEntry w2_ready;
    RegionEntry w1_free;
    RegionEntry w2_free;
    RegionEntry d_end;
    RegionEntry w_end;
    RegionEntry error_slots;
    RegionEntry abort_slots;
    RegionEntry local_stop;
    RegionEntry peer_abort;
    RegionEntry w_private;

    __aicore__ constexpr uint32_t layer_n(uint32_t layer_idx) const {
        return layer_idx == 0u ? (2u * intermediate_hidden) : hidden;
    }
    __aicore__ constexpr uint32_t layer_k(uint32_t layer_idx) const {
        return layer_idx == 0u ? hidden : intermediate_hidden;
    }
    __aicore__ constexpr uint32_t layer_n_blocks(uint32_t layer_idx) const {
        return layer_n(layer_idx) / kBlockN;
    }
    __aicore__ constexpr uint64_t layer_slot_bytes(uint32_t layer_idx) const {
        return layer_idx == 0u ? w1_slot_bytes(hidden, intermediate_hidden)
                               : w2_slot_bytes(hidden, intermediate_hidden);
    }
    __aicore__ constexpr uint64_t layer_w4_base(uint32_t layer_idx) const {
        return layer_idx == 0u ? w4_l1 : w4_l2;
    }
    __aicore__ constexpr uint64_t layer_w4_expert_offset(uint32_t layer_idx, uint32_t expert) const {
        return layer_idx == 0u ? w4_l1_expert_byte_offset(expert, hidden, intermediate_hidden)
                               : w4_l2_expert_byte_offset(expert, hidden, intermediate_hidden);
    }
    __aicore__ inline const RegionEntry& layer_pool_region(uint32_t layer_idx) const {
        return layer_idx == 0u ? w1_pool : w2_pool;
    }
    __aicore__ inline const RegionEntry& layer_ready_region(uint32_t layer_idx) const {
        return layer_idx == 0u ? w1_ready : w2_ready;
    }
    __aicore__ inline const RegionEntry& layer_free_region(uint32_t layer_idx) const {
        return layer_idx == 0u ? w1_free : w2_free;
    }
};

template <typename RegionSrc>
__aicore__ inline void copy_region_scalar(const RegionSrc& src, RegionEntry& dst) {
    dst.offset = src.offset;
    dst.bytes = src.bytes;
    dst.elem_stride = src.elem_stride;
    dst.addr_space = src.addr_space;
}

__aicore__ inline void load_weights_plan(const RunConfig& run, WeightsPlan& plan) {
    plan.protocol_version = run.protocol_version;
    plan.epoch = run.epoch;
    plan.rank = run.shape.rank;
    plan.num_ranks = run.shape.num_ranks;
    plan.local_experts = run.shape.num_ranks != 0u ? (run.shape.num_experts / run.shape.num_ranks) : 0u;
    plan.hidden = run.shape.hidden;
    plan.intermediate_hidden = run.shape.intermediate_hidden;
    plan.reserved = run.reserved;
    plan.flags = run.flags;
    plan.rot = RotateChainInfo{};

    plan.workspace_base = run.workspace_base;
    plan.w4_l1 = run.w4_l1;
    plan.w4_l2 = run.w4_l2;
    plan.timeout_cycles = run.timeout_cycles;
    uint64_t dom1_mask = 0ull;
    constexpr uint32_t kDom0AivLimit = 2u * kNumAICoresPerDomain;
    for (uint32_t phys = kDom0AivLimit; phys < kMaxAIVCores; ++phys) {
        if (run.pool_map.aiv_pool[phys] == static_cast<uint32_t>(PoolId::kW)) {
            const uint32_t lid = run.pool_map.aiv_local_id[phys];
            if (lid < kMaxAIVCores) dom1_mask |= (1ull << lid);
        }
    }
    plan.w_dom1_mask = dom1_mask;

    copy_region_scalar(run.regions.w1_pool, plan.w1_pool);
    copy_region_scalar(run.regions.w2_pool, plan.w2_pool);
    copy_region_scalar(run.regions.expert_block_count, plan.expert_block_count);
    copy_region_scalar(run.regions.w1_ready, plan.w1_ready);
    copy_region_scalar(run.regions.w2_ready, plan.w2_ready);
    copy_region_scalar(run.regions.w1_free, plan.w1_free);
    copy_region_scalar(run.regions.w2_free, plan.w2_free);
    copy_region_scalar(run.regions.d_end, plan.d_end);
    copy_region_scalar(run.regions.w_end, plan.w_end);
    copy_region_scalar(run.regions.error_slots, plan.error_slots);
    copy_region_scalar(run.regions.abort_slots, plan.abort_slots);
    copy_region_scalar(run.regions.local_stop, plan.local_stop);
    copy_region_scalar(run.regions.peer_abort, plan.peer_abort);
    copy_region_scalar(run.regions.w_private, plan.w_private);
}

__aicore__ inline void load_weights_plan_gm(__gm__ const RunConfig* run, WeightsPlan& plan) {
    plan.protocol_version = run->protocol_version;
    plan.epoch = run->epoch;
    plan.rank = run->shape.rank;
    plan.num_ranks = run->shape.num_ranks;
    const uint32_t num_experts = run->shape.num_experts;
    plan.local_experts = plan.num_ranks != 0u ? (num_experts / plan.num_ranks) : 0u;
    plan.hidden = run->shape.hidden;
    plan.intermediate_hidden = run->shape.intermediate_hidden;
    plan.reserved = run->reserved;
    plan.flags = run->flags;
    plan.rot = RotateChainInfo{};

    plan.workspace_base = run->workspace_base;
    plan.w4_l1 = run->w4_l1;
    plan.w4_l2 = run->w4_l2;
    plan.timeout_cycles = run->timeout_cycles;
    uint64_t dom1_mask = 0ull;
    constexpr uint32_t kDom0AivLimit = 2u * kNumAICoresPerDomain;
    for (uint32_t phys = kDom0AivLimit; phys < kMaxAIVCores; ++phys) {
        if (run->pool_map.aiv_pool[phys] == static_cast<uint32_t>(PoolId::kW)) {
            const uint32_t lid = run->pool_map.aiv_local_id[phys];
            if (lid < kMaxAIVCores) dom1_mask |= (1ull << lid);
        }
    }
    plan.w_dom1_mask = dom1_mask;

    auto copy_gm_region = [](__gm__ const RegionEntry& src, RegionEntry& dst) {
        dst.offset = src.offset;
        dst.bytes = src.bytes;
        dst.elem_stride = src.elem_stride;
        dst.addr_space = src.addr_space;
    };
    copy_gm_region(run->regions.w1_pool, plan.w1_pool);
    copy_gm_region(run->regions.w2_pool, plan.w2_pool);
    copy_gm_region(run->regions.expert_block_count, plan.expert_block_count);
    copy_gm_region(run->regions.w1_ready, plan.w1_ready);
    copy_gm_region(run->regions.w2_ready, plan.w2_ready);
    copy_gm_region(run->regions.w1_free, plan.w1_free);
    copy_gm_region(run->regions.w2_free, plan.w2_free);
    copy_gm_region(run->regions.d_end, plan.d_end);
    copy_gm_region(run->regions.w_end, plan.w_end);
    copy_gm_region(run->regions.error_slots, plan.error_slots);
    copy_gm_region(run->regions.abort_slots, plan.abort_slots);
    copy_gm_region(run->regions.local_stop, plan.local_stop);
    copy_gm_region(run->regions.peer_abort, plan.peer_abort);
    copy_gm_region(run->regions.w_private, plan.w_private);
}

__aicore__ inline void load_weights_plan(
    const RunConfig& run, WeightsPlan& plan, uint32_t local_id, uint32_t pool_size
) {
    load_weights_plan(run, plan);
    if ((plan.flags & kFlagWeightsRotateEnable) != 0u) {
        const uint32_t active_per_dom = (plan.flags & kFlagWeightsRotateActive8) != 0u ? 4u : 2u;
        plan.rot = resolve_rotate_chain(run.pool_map, local_id, pool_size, active_per_dom);
    }
}

__aicore__ inline void load_weights_plan_gm(
    __gm__ const RunConfig* run, WeightsPlan& plan, uint32_t local_id, uint32_t pool_size
) {
    load_weights_plan_gm(run, plan);
    if ((plan.flags & kFlagWeightsRotateEnable) != 0u) {
        const uint32_t active_per_dom = (plan.flags & kFlagWeightsRotateActive8) != 0u ? 4u : 2u;
        plan.rot = resolve_rotate_chain_gm(&run->pool_map, local_id, pool_size, active_per_dom);
    }
}

}  // namespace deep_gemm::megamoe_pooled::weights
