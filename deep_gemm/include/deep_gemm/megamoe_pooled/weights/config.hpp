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

// Runtime opt-in flags packed in RunConfig::reserved (from --gmm-opt / host pacing):
//   - bit 11 (2048): lock-free resident6 independent AIV progression with W0 pump_ready()
//   - bits [16..23]: slot_gap_us between consecutive slot expansions
//   - bits [24..31]: nblock_gap_us between consecutive N512 blocks inside a slot
inline constexpr uint32_t kOptWResident6Bit = 2048u;
inline constexpr uint64_t kWeightsCyclesPerUs = 1000ull;

__aicore__ constexpr uint32_t w_slot_gap_us(uint32_t reserved) {
    return (reserved >> 16u) & 0xffu;
}

__aicore__ constexpr uint32_t w_nblock_gap_us(uint32_t reserved) {
    return (reserved >> 24u) & 0xffu;
}

__aicore__ constexpr uint64_t required_w_private_bytes(uint32_t pool_size, bool with_timing = false) {
    const uint64_t slots_per_worker = with_timing ? 3ull : 2ull;
    return (1ull + slots_per_worker * static_cast<uint64_t>(pool_size)) * kSignalStrideBytes;
}

// Non-overlapping 128 B-aligned slot layout inside w_private for resident6 mode:
//   slot 0                                      : CoordinatorSlot (coord->reserved[0], stop_epoch)
//   slots [1, 1 + pool_size)                    : WorkerErrorSlot[pool_size]
//   slots [1 + pool_size, 1 + pool_size + 2L)   : per-task atomic arrival counter complete[task]
//   slots [1 + pool_size + 2L, ... + pool_size) : optional WorkerTimingSlot[pool_size]
__aicore__ constexpr uint64_t resident6_w_private_bytes(
    uint32_t pool_size, uint32_t local_experts, bool with_timing = false
) {
    const uint64_t total_tasks = 2ull * static_cast<uint64_t>(local_experts);
    const uint64_t slots = 1ull + static_cast<uint64_t>(pool_size) + total_tasks +
                           (with_timing ? static_cast<uint64_t>(pool_size) : 0ull);
    return slots * kSignalStrideBytes;
}

__aicore__ constexpr uint64_t required_w_private_bytes_for_opt(
    uint32_t pool_size, uint32_t local_experts, uint32_t reserved_or_opt, bool with_timing = false
) {
    if ((reserved_or_opt & kOptWResident6Bit) != 0u) {
        return resident6_w_private_bytes(pool_size, local_experts, with_timing);
    }
    return required_w_private_bytes(pool_size, with_timing);
}

__aicore__ constexpr uint64_t w_timing_slot_offset_for_opt(
    uint32_t pool_size, uint32_t local_experts, uint32_t reserved_or_opt
) {
    if ((reserved_or_opt & kOptWResident6Bit) != 0u) {
        return (1ull + static_cast<uint64_t>(pool_size) + 2ull * static_cast<uint64_t>(local_experts)) *
               kSignalStrideBytes;
    }
    return (1ull + 2ull * static_cast<uint64_t>(pool_size)) * kSignalStrideBytes;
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

__aicore__ inline __gm__ WorkerErrorSlot* worker_error_slot_ptr(
    uint64_t ws_base, const RegionEntry& w_priv, uint32_t pool_size, uint32_t worker_id
) {
    return region_ptr<WorkerErrorSlot>(
        ws_base, w_priv,
        (1ull + static_cast<uint64_t>(pool_size) + static_cast<uint64_t>(worker_id)) * kSignalStrideBytes
    );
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

    __aicore__ constexpr uint32_t count() const { return end > begin ? (end - begin) : 0u; }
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

    uint64_t workspace_base;
    uint64_t w4_l1;
    uint64_t w4_l2;
    uint64_t timeout_cycles;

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

    plan.workspace_base = run.workspace_base;
    plan.w4_l1 = run.w4_l1;
    plan.w4_l2 = run.w4_l2;
    plan.timeout_cycles = run.timeout_cycles;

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

    plan.workspace_base = run->workspace_base;
    plan.w4_l1 = run->w4_l1;
    plan.w4_l2 = run->w4_l2;
    plan.timeout_cycles = run->timeout_cycles;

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

}  // namespace deep_gemm::megamoe_pooled::weights
