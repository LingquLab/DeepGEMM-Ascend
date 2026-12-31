#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// MegaMoE v2 Weights Pool (②): full-L upfront pair-order weight pre-expansion engine.
//
// Protocol invariants:
//   - Dedicated 1:1 slots per local routed expert e = 0 .. L-1 (slot = e, round = 1) for both
//     W1Pool[L] and W2Pool[L], completely decoupled from GMM consumption (zero WFree waits).
//   - Default slot order (2-expert pair wave):
//       W1[0], W1[1], W2[0], W2[1],  W1[2], W1[3], W2[2], W2[3], ... (odd tail: W1[L-1], W2[L-1]).
//     Optional runtime toggles via plan.reserved (from --gmm-opt):
//       * bit 4 (16): 1-by-1 alternating order (W1[0], W2[0], W1[1], W2[1], ...).
//       * bit 5 (32): half-core HBM pacing (pool_size / 2 active AIVs) for expert >= 2.
//       * bit 6 (64): wait for Dispatch DEnd before expanding tail pair expert >= 4 (no GMM coupling).
//   - Optional non-blocking empty skip when ExpertBlockCount[e] is already published as 0,
//     still publishing W1Ready[e] = 1 / W2Ready[e] = 1 so Pool G cleanly observes all L slots.
//   - K-dimension sharding at K32 granularity across active workers (GMM1: exact 320 rows
//     per core on 16 AIVs; GMM2: 160/128 rows per core on 16 AIVs).
//   - Single publisher (local_id == 0) publishes W1Ready/W2Ready, Error[kW]/Abort[kW]/LocalStop,
//     and WEnd = epoch immediately after expanding all L experts, freeing all W AIVs early
//     (e.g. for Combine Reduce helper handoff).

#include <cstdint>
#include <type_traits>
#include <utility>

#include <deep_gemm/megamoe_pooled/weights/config.hpp>
#include <deep_gemm/megamoe_pooled/wsg_unified_scheduler.hpp>

#ifdef __CCE__
#include <simt_api/asc_simt.h>
#endif

namespace deep_gemm::megamoe_pooled::weights {

namespace detail {

template <typename E, typename StopFn, typename = void>
struct has_expand_n_range : std::false_type {};

template <typename E, typename StopFn>
struct has_expand_n_range<
    E, StopFn,
    std::void_t<decltype(std::declval<E&>().expand_worker_n_range(
        std::declval<const WeightsPlan&>(), 0u, 0u, 0u, 0u, 0u,
        std::declval<K32Range>(), std::declval<StopFn&&>()
    ))>> : std::true_type {};

template <typename E, typename StopFn>
__aicore__ inline bool call_expand_n_range(
    E& expander, const WeightsPlan& plan, uint32_t layer_idx, uint32_t expert, uint32_t slot,
    uint32_t n_begin, uint32_t n_end, K32Range range, StopFn& should_stop
) {
    if constexpr (has_expand_n_range<E, StopFn&>::value) {
        return expander.expand_worker_n_range(
            plan, layer_idx, expert, slot, n_begin, n_end, range, should_stop
        );
    } else {
        return expander.expand_worker_slice(
            plan, layer_idx, expert, slot, range, should_stop
        );
    }
}

template <typename E, typename StopFn, typename = void>
struct has_expand_flat_strips : std::false_type {};

template <typename E, typename StopFn>
struct has_expand_flat_strips<
    E, StopFn,
    std::void_t<decltype(std::declval<E&>().expand_worker_flat_strips(
        std::declval<const WeightsPlan&>(), 0u, 0u, 0u, 0u, 0u, std::declval<StopFn&&>()
    ))>> : std::true_type {};

template <typename E, typename StopFn>
__aicore__ inline bool call_expand_flat_strips(
    E& expander, const WeightsPlan& plan, uint32_t layer_idx, uint32_t expert, uint32_t slot,
    uint32_t strip_begin, uint32_t strip_end, StopFn& should_stop
) {
    if constexpr (has_expand_flat_strips<E, StopFn&>::value) {
        return expander.expand_worker_flat_strips(
            plan, layer_idx, expert, slot, strip_begin, strip_end, should_stop
        );
    } else {
        const uint32_t num_k32 = plan.layer_k(layer_idx) / kMxGroupSize;
        for (uint32_t s = strip_begin; s < strip_end; ) {
            const uint32_t n = s / num_k32;
            const uint32_t k0 = s % num_k32;
            const uint32_t k1 = (s + (num_k32 - k0) <= strip_end) ? num_k32 : (k0 + (strip_end - s));
            K32Range r{k0, k1, n, n + 1u};
            if (!call_expand_n_range(expander, plan, layer_idx, expert, slot, n, n + 1u, r, should_stop)) {
                return false;
            }
            s += (k1 - k0);
        }
        return true;
    }
}

template <typename E, typename = void>
struct has_wait_mte3_local : std::false_type {};

template <typename E>
struct has_wait_mte3_local<E, std::void_t<decltype(std::declval<E&>().wait_mte3_local())>>
    : std::true_type {};

template <typename E>
__aicore__ inline void call_wait_mte3_local(E& expander) {
    if constexpr (has_wait_mte3_local<E>::value) {
        expander.wait_mte3_local();
    }
}

}  // namespace detail

#ifdef __CCE__
// 1-warp (32-lane) SIMT atomic-free arrival check across all peer W workers [1 .. pool_size-1]:
// eliminates contended GM atomic_add32(barrier_count) stalls under heavy HBM traffic (bit 24).
__simt_vf__ __aicore__ __launch_bounds__(32) inline void vf_poll_w_all_done(
    __gm__ uint8_t* w_priv_base, uint32_t pool_size, uint32_t target_seq, __ubuf__ uint32_t* out_all_done
) {
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
    bool missing = false;
    for (uint32_t w = 1u + lane; w < pool_size && !missing; w += 32u) {
        auto* slot = reinterpret_cast<__gm__ uint32_t*>(
            w_priv_base + (1ull + static_cast<uint64_t>(w)) * kSignalStrideBytes);
        if (asc_ldcg(slot) < target_seq) missing = true;
    }
    const uint32_t miss_mask = asc_ballot(missing);
    if (lane == 0u) out_all_done[0] = (miss_mask == 0u) ? 1u : 0u;
}
#endif

template <typename MemOps>
__aicore__ inline bool all_peer_workers_arrived(
    const WeightsPlan& plan, uint32_t pool_size, uint32_t target_seq
) {
#ifdef __CCE__
    if ASCEND_IS_AIV {
        auto* ub_out = reinterpret_cast<__ubuf__ uint32_t*>(0u);
        auto* priv_base = reinterpret_cast<__gm__ uint8_t*>(
            static_cast<uintptr_t>(plan.workspace_base + plan.w_private.offset));
        asc_vf_call<vf_poll_w_all_done>(cce::dim3(32u), priv_base, pool_size, target_seq, ub_out);
        asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID7);
        asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID7);
        asc_sync_data_barrier(DSB_UB);
        __asm__ __volatile__("" ::: "memory");
        return ub_out[0] != 0u;
    }
#endif
    for (uint32_t w = 1u; w < pool_size; ++w) {
        auto* slot = worker_done_slot_ptr(plan.workspace_base, plan.w_private, w);
        if (MemOps::load32(&slot->done_step) < target_seq) return false;
    }
    return true;
}

template <typename MemOps>
__aicore__ inline bool plan_any_stop(const WeightsPlan& plan) {
    const uint32_t ep = plan.epoch;
    if (MemOps::load32(signal_ptr(plan.workspace_base, plan.local_stop, 0u)) == ep) {
        return true;
    }
    for (uint32_t p = 0u; p < kNumPools; ++p) {
        if (MemOps::load32(signal_ptr(plan.workspace_base, plan.abort_slots, p)) == ep) {
            return true;
        }
    }
    for (uint32_t r = 0u; r < plan.num_ranks; ++r) {
        if (MemOps::load32(signal_ptr(plan.workspace_base, plan.peer_abort, r)) == ep) {
            return true;
        }
    }
    return false;
}

template <typename MemOps>
__aicore__ inline bool plan_any_stop_sharded(
    const WeightsPlan& plan, uint32_t local_id, uint32_t pool_size
) {
    const uint32_t ep = plan.epoch;
    if (MemOps::load32(signal_ptr(plan.workspace_base, plan.local_stop, 0u)) == ep) {
        return true;
    }
    const uint32_t total = kNumPools + plan.num_ranks;
    for (uint32_t idx = local_id; idx < total; idx += pool_size) {
        if (idx < kNumPools) {
            if (MemOps::load32(signal_ptr(plan.workspace_base, plan.abort_slots, idx)) == ep) {
                return true;
            }
        } else {
            if (MemOps::load32(signal_ptr(plan.workspace_base, plan.peer_abort, idx - kNumPools)) == ep) {
                return true;
            }
        }
    }
    return false;
}

template <typename MemOps>
__aicore__ inline void publish_weights_error(
    const WeightsPlan& plan, ErrorCode code, ObjectKind obj_kind,
    uint32_t obj_id, uint32_t expected, uint32_t observed
) {
    constexpr uint32_t kWPool = static_cast<uint32_t>(PoolId::kWeights);
    auto* abort_sig = signal_ptr(plan.workspace_base, plan.abort_slots, kWPool);
    if (MemOps::load32(abort_sig) == plan.epoch) return;  // Preserve first error (MM-005)
    auto* err = region_ptr<ErrorSlot>(plan.workspace_base, plan.error_slots,
                                      static_cast<uint64_t>(kWPool) * kErrorStrideBytes);
    MemOps::store32(&err->record.epoch, plan.epoch);
    MemOps::store32(&err->record.code, static_cast<uint32_t>(code));
    MemOps::store32(&err->record.object_kind, static_cast<uint32_t>(obj_kind));
    MemOps::store32(&err->record.object_id, obj_id);
    MemOps::store32(&err->record.expected, expected);
    MemOps::store32(&err->record.observed, observed);
    MemOps::store32(&err->record.origin_rank, plan.rank);
    MemOps::store32(&err->record.origin_pool, kWPool);
    MemOps::barrier_ddr();
    MemOps::store32(abort_sig, plan.epoch);
    MemOps::store32(signal_ptr(plan.workspace_base, plan.local_stop, 0u), plan.epoch);
    MemOps::barrier_ddr();
}

template <typename MemOps>
__aicore__ inline void publish_weights_error_once(
    const WeightsPlan& plan, ErrorCode code, ObjectKind obj_kind,
    uint32_t obj_id, uint32_t expected, uint32_t observed
) {
    auto* coord = coordinator_slot_ptr(plan.workspace_base, plan.w_private);
    const uint32_t prev = MemOps::atomic_add32(rotate_error_claim_ptr(plan.workspace_base, plan.w_private), 1u);
    if (prev == 0u) {
        publish_weights_error<MemOps>(plan, code, obj_kind, obj_id, expected, observed);
    }
    MemOps::store32(&coord->stop_epoch, plan.epoch);
    MemOps::barrier_ddr();
}

template <typename MemOps>
__aicore__ inline void record_worker_error(
    const WeightsPlan& plan, uint32_t pool_size, uint32_t worker_id,
    ErrorCode code, ObjectKind obj_kind, uint32_t obj_id, uint32_t expected, uint32_t observed
) {
    auto* slot = worker_error_slot_ptr(plan.workspace_base, plan.w_private, pool_size, worker_id);
    if (MemOps::load32(&slot->err_epoch) == plan.epoch) return;
    MemOps::store32(&slot->code, static_cast<uint32_t>(code));
    MemOps::store32(&slot->object_kind, static_cast<uint32_t>(obj_kind));
    MemOps::store32(&slot->object_id, obj_id);
    MemOps::store32(&slot->expected, expected);
    MemOps::store32(&slot->observed, observed);
    MemOps::barrier_ddr();
    MemOps::store32(&slot->err_epoch, plan.epoch);
    // Notify coordinator via single-word epoch-tagged flag so fast path avoids scanning all workers.
    auto* coord = coordinator_slot_ptr(plan.workspace_base, plan.w_private);
    MemOps::store32(&coord->reserved[0], plan.epoch);
    MemOps::barrier_ddr();
}

template <typename MemOps>
__aicore__ inline bool forward_worker_errors(const WeightsPlan& plan, uint32_t pool_size) {
    if (plan_any_stop<MemOps>(plan)) return true;
    for (uint32_t i = 0u; i < pool_size; ++i) {
        auto* slot = worker_error_slot_ptr(plan.workspace_base, plan.w_private, pool_size, i);
        if (MemOps::load32(&slot->err_epoch) != plan.epoch) continue;
        MemOps::barrier_ddr();
        publish_weights_error<MemOps>(
            plan,
            static_cast<ErrorCode>(MemOps::load32(&slot->code)),
            static_cast<ObjectKind>(MemOps::load32(&slot->object_kind)),
            MemOps::load32(&slot->object_id),
            MemOps::load32(&slot->expected),
            MemOps::load32(&slot->observed)
        );
        return true;
    }
    return false;
}

template <typename MemOps>
__aicore__ inline bool plan_any_stop_incremental(const WeightsPlan& plan, uint32_t& scan_pos, uint32_t stride = 2u) {
    const uint32_t ep = plan.epoch;
    if (MemOps::load32(signal_ptr(plan.workspace_base, plan.local_stop, 0u)) == ep) {
        return true;
    }
    const uint32_t total = kNumPools + plan.num_ranks;
    const uint32_t n = (stride < total) ? stride : total;
    for (uint32_t i = 0u; i < n; ++i) {
        const uint32_t idx = scan_pos;
        scan_pos = (idx + 1u < total) ? (idx + 1u) : 0u;
        if (idx < kNumPools) {
            if (MemOps::load32(signal_ptr(plan.workspace_base, plan.abort_slots, idx)) == ep) return true;
        } else {
            if (MemOps::load32(signal_ptr(plan.workspace_base, plan.peer_abort, idx - kNumPools)) == ep) return true;
        }
    }
    return false;
}

template <typename MemOps>
__aicore__ inline bool forward_worker_errors_fast(
    const WeightsPlan& plan, uint32_t pool_size, __gm__ CoordinatorSlot* coord, uint32_t& abort_scan
) {
    if (plan_any_stop_incremental<MemOps>(plan, abort_scan, 2u)) return true;
    if (MemOps::load32(&coord->reserved[0]) != plan.epoch) return false;
    return forward_worker_errors<MemOps>(plan, pool_size);
}

template <typename MemOps>
__aicore__ inline ExpertCountProbe probe_expert_count_plan(
    const WeightsPlan& plan, uint32_t local_expert,
    uint32_t& out_count, uint32_t& out_observed_epoch
) {
    auto* slot = region_ptr<ExpertBlockCountSlot>(
        plan.workspace_base, plan.expert_block_count,
        static_cast<uint64_t>(local_expert) * kExpertCountStrideBytes
    );
    const uint32_t ready_ep = MemOps::load32(&slot->ready_epoch);
    out_observed_epoch = ready_ep;
    if (ready_ep == 0u) return ExpertCountProbe::kPending;
    if (ready_ep != plan.epoch) return ExpertCountProbe::kEpochError;
    MemOps::barrier_ddr();
    out_count = MemOps::load32(&slot->count);
    return ExpertCountProbe::kReady;
}

template <typename MemOps>
__aicore__ inline void broadcast_coordinator_cmd(
    __gm__ CoordinatorSlot* coord, uint32_t& step_seq, uint32_t cmd_kind,
    uint32_t layer_idx, uint32_t expert, uint32_t slot, uint32_t round, uint32_t stop_epoch
) {
    MemOps::store32(&coord->cmd_kind, cmd_kind);
    MemOps::store32(&coord->layer_idx, layer_idx);
    MemOps::store32(&coord->expert, expert);
    MemOps::store32(&coord->slot, slot);
    MemOps::store32(&coord->round, round);
    if (stop_epoch != 0u) {
        MemOps::store32(&coord->stop_epoch, stop_epoch);
    }
    MemOps::barrier_ddr();
    ++step_seq;
    MemOps::store32(&coord->step_seq, step_seq);
    MemOps::barrier_ddr();
}

template <typename MemOps>
__aicore__ inline bool validate_plan_on_device(
    const WeightsPlan& plan, uint32_t local_id, uint32_t pool_size,
    ErrorCode& out_code, uint32_t& out_expected, uint32_t& out_observed
) {
    if (pool_size == 0u || pool_size > kMaxAIVCores || local_id >= pool_size) {
        out_code = ErrorCode::kInvalidParamOrRoute;
        out_expected = pool_size;
        out_observed = local_id;
        return false;
    }
    if (plan.protocol_version != kProtocolVersion) {
        out_code = ErrorCode::kInvalidParamOrRoute;
        out_expected = kProtocolVersion;
        out_observed = plan.protocol_version;
        return false;
    }
    if (plan.epoch == 0u || plan.workspace_base == 0u || plan.num_ranks == 0u || plan.num_ranks > kMaxRanks) {
        out_code = ErrorCode::kInvalidParamOrRoute;
        out_expected = 1u;
        out_observed = plan.epoch;
        return false;
    }
    if (plan.w_private.bytes < required_w_private_bytes(pool_size, false)) {
        out_code = ErrorCode::kInsufficientCapacity;
        out_expected = static_cast<uint32_t>(required_w_private_bytes(pool_size, false));
        out_observed = static_cast<uint32_t>(plan.w_private.bytes);
        return false;
    }
    if ((plan.flags & kFlagWeightsRotateEnable) != 0u) {
        if (2ull * static_cast<uint64_t>(plan.local_experts) > 24ull * static_cast<uint64_t>(pool_size)) {
            out_code = ErrorCode::kInsufficientCapacity;
            out_expected = 2u * plan.local_experts;
            out_observed = 24u * pool_size;
            return false;
        }
    }
    if (plan.local_experts > 0u) {
        if (plan.w4_l1 == 0u || plan.w4_l2 == 0u ||
            plan.hidden == 0u || plan.hidden % (kBlockN * 2u) != 0u ||
            plan.intermediate_hidden < kBlockN || plan.intermediate_hidden % (kBlockN / 2u) != 0u) {
            out_code = ErrorCode::kInvalidParamOrRoute;
            out_expected = kBlockN;
            out_observed = plan.hidden;
            return false;
        }
        const uint64_t need_w1 = static_cast<uint64_t>(plan.local_experts) * plan.layer_slot_bytes(0u);
        const uint64_t need_w2 = static_cast<uint64_t>(plan.local_experts) * plan.layer_slot_bytes(1u);
        const uint64_t need_sig = static_cast<uint64_t>(plan.local_experts) * kSignalStrideBytes;
        if (plan.w1_pool.bytes < need_w1 || plan.w2_pool.bytes < need_w2 ||
            plan.w1_ready.bytes < need_sig || plan.w2_ready.bytes < need_sig) {
            out_code = ErrorCode::kInsufficientCapacity;
            out_expected = plan.local_experts;
            out_observed = static_cast<uint32_t>(plan.w1_ready.bytes / kSignalStrideBytes);
            return false;
        }
        if (wpool_ring_slots(plan.reserved) != 0u &&
            (plan.w1_free.bytes < need_sig || plan.w2_free.bytes < need_sig)) {
            out_code = ErrorCode::kInsufficientCapacity;
            out_expected = plan.local_experts;
            out_observed = static_cast<uint32_t>(plan.w1_free.bytes / kSignalStrideBytes);
            return false;
        }
    }
    return true;
}

template <typename MemOps, typename Expander>
__aicore__ inline void run_weights_worker_rotate(
    const WeightsPlan& plan, uint32_t local_id, uint32_t pool_size, Expander& expander,
    __gm__ WeightsTraceBuffer* trace_buf = nullptr
) {
    const uint64_t t_begin = MemOps::now_cycle();

    __gm__ WeightsWorkerTrace* my_wt =
        (trace_buf != nullptr && local_id < kMaxAIVCores) ? &trace_buf->workers[local_id] : nullptr;
    uint32_t wt_count = 0u;
    uint32_t wt_overflow = 0u;
    auto record_w_trace = [&](uint64_t ts0, uint64_t ts1, WeightsTraceKind kind,
                              uint32_t expert, uint32_t slot, uint32_t layer) __aicore__ {
        if (my_wt == nullptr || ts1 < ts0) return;
        if (wt_count < kWeightsTraceCapPerWorker) {
            auto& ev = my_wt->events[wt_count];
            MemOps::store64(&ev.begin_cycle, ts0);
            MemOps::store64(&ev.end_cycle, ts1);
            MemOps::store32(&ev.kind, static_cast<uint32_t>(kind));
            MemOps::store32(&ev.expert, expert);
            MemOps::store32(&ev.slot, slot);
            MemOps::store32(&ev.layer, layer);
            ++wt_count;
        } else {
            ++wt_overflow;
        }
    };
    auto flush_w_trace = [&]() __aicore__ {
        if (my_wt == nullptr) return;
        MemOps::barrier_ddr();
        MemOps::store32(&my_wt->count, wt_count);
        MemOps::store32(&my_wt->overflow, wt_overflow);
        MemOps::barrier_ddr();
    };

    ErrorCode init_err = ErrorCode::kOk;
    uint32_t init_exp = 0u, init_obs = 0u;
    if (!validate_plan_on_device<MemOps>(plan, local_id, pool_size, init_err, init_exp, init_obs)) {
        if (plan.epoch != 0u && plan.workspace_base != 0u) {
            if (local_id == 0u) {
                publish_weights_error<MemOps>(plan, init_err, ObjectKind::kNone, 0u, init_exp, init_obs);
            } else if (pool_size > 0u && pool_size <= kMaxAIVCores && local_id < pool_size &&
                       plan.w_private.bytes >= required_w_private_bytes(pool_size, false)) {
                publish_weights_error_once<MemOps>(plan, init_err, ObjectKind::kNone, 0u, init_exp, init_obs);
            }
        }
        return;
    }

    auto* coord = coordinator_slot_ptr(plan.workspace_base, plan.w_private);
    auto* my_timing = worker_timing_slot_ptr(plan.workspace_base, plan.w_private, pool_size, local_id);
    auto* local_stop_sig = signal_ptr(plan.workspace_base, plan.local_stop, 0u);

    const uint32_t active_per_dom = (plan.flags & kFlagWeightsRotateActive8) != 0u ? 4u : 2u;
    RotateChainInfo chain = plan.rot;
    if (chain.active_chains == 0u) {
        const uint32_t num_chains = (2u * active_per_dom < pool_size) ? (2u * active_per_dom) : pool_size;
        const uint32_t slot = local_id % num_chains;
        const uint32_t pos = local_id / num_chains;
        const uint32_t len = (pool_size - slot + num_chains - 1u) / num_chains;
        const uint32_t next_pos = (pos + 1u < len) ? (pos + 1u) : 0u;
        const uint32_t prev_pos = (pos > 0u) ? (pos - 1u) : (len - 1u);
        chain.active_chains = static_cast<uint8_t>(num_chains);
        chain.chain_id = static_cast<uint8_t>(slot);
        chain.chain_pos = static_cast<uint8_t>(pos);
        chain.chain_len = static_cast<uint8_t>(len);
        chain.next_lid = static_cast<uint8_t>(next_pos * num_chains + slot);
        chain.prev_lid = static_cast<uint8_t>(prev_pos * num_chains + slot);
        chain.half_dom = static_cast<uint8_t>(slot >= (num_chains / 2u) ? 1u : 0u);
        chain.valid = 0u;
    }

    const uint32_t L = plan.local_experts;
    const uint32_t total_tasks = kWeightLayers * L;
    const bool alt_single = (plan.reserved & 16u) != 0u;
    const bool strict_handoff = (plan.flags & kFlagWeightsRotateStrictHandoff) != 0u;
    const bool fast_e0 = (plan.flags & kFlagWeightsRotateFastE0) != 0u;
    const uint32_t gran = decode_rotate_gran(plan.flags);
    const uint64_t poll_backoff = decode_rotate_backoff(plan.flags);

    uint64_t total_expanded_bytes = 0u;
    uint64_t total_k32_strips = 0u;
    uint64_t total_expand_cycles = 0u;
    uint64_t first_ready_cycle = 0u;
    uint64_t last_ready_cycle = 0u;
    uint32_t abort_scan = 0u;
    bool failed = false;

    uint8_t expert_state[kMaxLocalExperts];
    for (uint32_t i = 0u; i < kMaxLocalExperts; ++i) {
        expert_state[i] = 0u;
    }

    auto timed_out = [&]() __aicore__ -> bool {
        return plan.timeout_cycles != 0u && (MemOps::now_cycle() - t_begin) > plan.timeout_cycles;
    };

    auto fast_should_stop = [&]() __aicore__ -> bool {
        return MemOps::load32(&coord->stop_epoch) == plan.epoch;
    };

    auto decode_task = [&](uint32_t idx, uint32_t& layer, uint32_t& expert) __aicore__ {
        if (alt_single) {
            layer = idx & 1u;
            expert = idx >> 1u;
        } else {
            const uint32_t group = idx >> 2u;
            const uint32_t g_base = group << 1u;
            const uint32_t g_size = (g_base + 2u <= L) ? 2u : (L - g_base);
            const uint32_t rem = idx - (group << 2u);
            layer = (rem < g_size) ? 0u : 1u;
            expert = g_base + (rem < g_size ? rem : (rem - g_size));
        }
    };

    auto probe_skip_empty = [&](uint32_t task, uint32_t layer_idx, uint32_t expert, bool& skip_empty) __aicore__ -> bool {
        skip_empty = false;
        if (expert < kMaxLocalExperts && expert_state[expert] != 0u) {
            skip_empty = (expert_state[expert] == 2u);
            return true;
        }
        uint32_t block_count = 0u;
        uint32_t obs_epoch = 0u;
        const auto probe = probe_expert_count_plan<MemOps>(plan, expert, block_count, obs_epoch);
        if (probe == ExpertCountProbe::kEpochError) {
            publish_weights_error_once<MemOps>(
                plan, ErrorCode::kGenerationError, ObjectKind::kWeightSlot,
                task < total_tasks ? (layer_idx * L + expert) : 0u, plan.epoch, obs_epoch
            );
            failed = true;
            return false;
        }
        if (probe == ExpertCountProbe::kReady) {
            skip_empty = (block_count == 0u);
            if (expert < kMaxLocalExperts) {
                expert_state[expert] = skip_empty ? 2u : 1u;
            }
        }
        return true;
    };

    auto complete_task_chunk = [&](uint32_t task, uint32_t expected_chunks, uint32_t layer_idx, uint32_t expert) __aicore__ {
        if (failed) return;
        const uint32_t prev = MemOps::atomic_add32(
            rotate_task_complete_ptr(plan.workspace_base, plan.w_private, pool_size, task), 1u
        );
        if (prev + 1u != expected_chunks) return;

        if (MemOps::load32(&coord->stop_epoch) == plan.epoch ||
            MemOps::load32(local_stop_sig) == plan.epoch) {
            failed = true;
            return;
        }
        auto* ready_sig = signal_ptr(plan.workspace_base, plan.layer_ready_region(layer_idx), expert);
        const uint64_t t_pub0 = (my_wt != nullptr) ? MemOps::now_cycle() : 0u;
        MemOps::barrier_ddr();
        MemOps::store32(ready_sig, 1u);
        MemOps::barrier_ddr();
        if (my_wt != nullptr) {
            const uint64_t t_rdy = MemOps::now_cycle();
            if (first_ready_cycle == 0u) first_ready_cycle = t_rdy;
            last_ready_cycle = t_rdy;
            record_w_trace(t_pub0, t_rdy > t_pub0 ? t_rdy : (t_pub0 + 100u),
                           layer_idx == 0u ? WeightsTraceKind::kW1ReadyPub : WeightsTraceKind::kW2ReadyPub,
                           expert, expert, layer_idx);
        } else if (my_timing != nullptr) {
            const uint64_t t_rdy = MemOps::now_cycle();
            if (first_ready_cycle == 0u) first_ready_cycle = t_rdy;
            last_ready_cycle = t_rdy;
        }

        const uint32_t prev_tasks = MemOps::atomic_add32(
            rotate_tasks_done_ptr(plan.workspace_base, plan.w_private), 1u
        );
        if (prev_tasks + 1u == total_tasks) {
            if (plan_any_stop<MemOps>(plan) || forward_worker_errors<MemOps>(plan, pool_size)) {
                MemOps::store32(&coord->stop_epoch, plan.epoch);
                MemOps::barrier_ddr();
                failed = true;
            } else {
                auto* w_end_sig = signal_ptr(plan.workspace_base, plan.w_end, 0u);
                MemOps::barrier_ddr();
                MemOps::store32(w_end_sig, plan.epoch);
                MemOps::barrier_ddr();
            }
        }
    };

    // Early stop check on entry before touching any weight slot or publishing signals.
    if (MemOps::load32(local_stop_sig) == plan.epoch ||
        plan_any_stop_sharded<MemOps>(plan, local_id, pool_size)) {
        MemOps::store32(&coord->stop_epoch, plan.epoch);
        MemOps::barrier_ddr();
        failed = true;
    }

    if (!failed && total_tasks == 0u) {
        if (local_id == 0u) {
            if (plan_any_stop<MemOps>(plan)) {
                failed = true;
            } else {
                auto* w_end_sig = signal_ptr(plan.workspace_base, plan.w_end, 0u);
                MemOps::barrier_ddr();
                MemOps::store32(w_end_sig, plan.epoch);
                MemOps::barrier_ddr();
            }
        }
        expander.finish();
        flush_w_trace();
        if (my_timing != nullptr) {
            MemOps::store64(&my_timing->begin_cycle, t_begin);
            MemOps::store64(&my_timing->end_cycle, MemOps::now_cycle());
            MemOps::store64(&my_timing->expanded_bytes, 0u);
            MemOps::store64(&my_timing->k32_strips, 0u);
            MemOps::store64(&my_timing->reserved[0], 0u);
        }
        return;
    }

    uint32_t start_task = 0u;
    const uint32_t w_ring = wpool_ring_slots(plan.reserved);
    auto wait_ring_slot_free = [&](uint32_t layer_idx, uint32_t expert, uint32_t slot) __aicore__ -> bool {
        if (w_ring == 0u || expert < w_ring) return true;
        const uint32_t prev_e = expert - w_ring;
        auto* prev_ready = signal_ptr(plan.workspace_base, plan.layer_ready_region(layer_idx), prev_e);
        auto* prev_free = signal_ptr(plan.workspace_base, plan.layer_free_region(layer_idx), prev_e);
        const uint64_t wf_t0 = (my_wt != nullptr) ? MemOps::now_cycle() : 0u;
        uint32_t spin = 0u;
        while (MemOps::load32(prev_ready) != 1u || MemOps::load32(prev_free) != plan.epoch) {
            if (MemOps::load32(&coord->stop_epoch) == plan.epoch ||
                MemOps::load32(local_stop_sig) == plan.epoch) {
                MemOps::store32(&coord->stop_epoch, plan.epoch);
                MemOps::barrier_ddr();
                failed = true;
                return false;
            }
            if ((spin & 15u) == 15u) {
                if (plan_any_stop_incremental<MemOps>(plan, abort_scan, 2u)) {
                    MemOps::store32(&coord->stop_epoch, plan.epoch);
                    MemOps::barrier_ddr();
                    failed = true;
                    return false;
                }
                if (timed_out()) {
                    publish_weights_error_once<MemOps>(
                        plan, ErrorCode::kWaitTimeout, ObjectKind::kWeightSlot,
                        layer_idx * L + slot, plan.epoch, MemOps::load32(prev_free)
                    );
                    failed = true;
                    return false;
                }
            }
            ++spin;
            MemOps::backoff(8u);
        }
        if (my_wt != nullptr && wf_t0 != 0u && spin > 0u) {
            const uint64_t wf_t1 = MemOps::now_cycle();
            if (wf_t1 >= wf_t0 + 200u) {
                record_w_trace(wf_t0, wf_t1, WeightsTraceKind::kWaitWFree, expert, slot, layer_idx);
            }
        }
        MemOps::barrier_ddr();
        return true;
    };

    if (!failed && fast_e0 && total_tasks > 0u) {
        uint32_t layer_idx = 0u, expert = 0u;
        decode_task(0u, layer_idx, expert);
        const uint32_t slot = (w_ring != 0u) ? (expert % w_ring) : expert;
        bool skip_empty = false;
        if (probe_skip_empty(0u, layer_idx, expert, skip_empty)) {
            if (!skip_empty) {
                const uint32_t K = plan.layer_k(layer_idx);
                const bool reverse_even = (((K / kMxGroupSize) % pool_size) != 0u);
                const uint32_t shard_id = (reverse_even && ((expert & 1u) == 0u))
                                              ? (pool_size - 1u - local_id)
                                              : local_id;
                const K32Range range = compute_k32_range(K, shard_id, pool_size);
                if (range.count() > 0u) {
                    const uint64_t t_exp0 = (my_timing != nullptr || my_wt != nullptr) ? MemOps::now_cycle() : 0u;
                    const bool ok = expander.expand_worker_slice(
                        plan, layer_idx, expert, slot, range, fast_should_stop
                    );
                    expander.drain_writes();
                    if (my_timing != nullptr || my_wt != nullptr) {
                        const uint64_t t_exp1 = MemOps::now_cycle();
                        total_expand_cycles += (t_exp1 >= t_exp0) ? (t_exp1 - t_exp0) : 0u;
                        record_w_trace(t_exp0, t_exp1,
                                       layer_idx == 0u ? WeightsTraceKind::kW1Expand : WeightsTraceKind::kW2Expand,
                                       expert, slot, layer_idx);
                    }
                    if (!ok) {
                        failed = true;
                    } else {
                        const uint64_t strips = static_cast<uint64_t>(range.count()) * plan.layer_n_blocks(layer_idx);
                        total_k32_strips += strips;
                        total_expanded_bytes += strips * static_cast<uint64_t>(kBlockN) * kMxGroupSize;
                    }
                }
            }
            if (!failed) {
                complete_task_chunk(0u, pool_size, layer_idx, expert);
            }
        }
        start_task = 1u;
    }

    if (!failed && start_task < total_tasks) {
        const uint32_t active_chains = chain.active_chains;
        const uint32_t chain_id = chain.chain_id;
        const uint32_t chain_pos = chain.chain_pos;
        const uint32_t chain_len = chain.chain_len;
        auto* my_wake = worker_wake_flag_ptr(plan.workspace_base, plan.w_private, local_id);
        auto* next_wake = worker_wake_flag_ptr(plan.workspace_base, plan.w_private, chain.next_lid);

        uint32_t total_turns = 0u;
        for (uint32_t task = start_task; task < total_tasks; ++task) {
            uint32_t tl = 0u, te = 0u;
            decode_task(task, tl, te);
            const uint32_t n_blocks = plan.layer_n_blocks(tl);
            total_turns += (n_blocks + gran - 1u) / gran;
        }

        uint32_t turn = 0u;
        for (uint32_t task = start_task; task < total_tasks && !failed; ++task) {
            uint32_t layer_idx = 0u, expert = 0u;
            decode_task(task, layer_idx, expert);
            const uint32_t n_blocks = plan.layer_n_blocks(layer_idx);
            const uint32_t steps = (n_blocks + gran - 1u) / gran;
            const uint32_t expected_chunks = active_chains * steps;
            const uint32_t K = plan.layer_k(layer_idx);
            const bool reverse_even = (((K / kMxGroupSize) % active_chains) != 0u);
            const uint32_t shard_id = (reverse_even && ((expert & 1u) == 0u))
                                          ? (active_chains - 1u - chain_id)
                                          : chain_id;
            const K32Range range = compute_k32_range(K, shard_id, active_chains);

            for (uint32_t s = 0u; s < steps && !failed; ++s, ++turn) {
                if ((turn % chain_len) != chain_pos) continue;

                if (turn > 0u && chain_len > 1u) {
                    const uint64_t tw0 = (my_wt != nullptr) ? MemOps::now_cycle() : 0u;
                    uint32_t spin = 0u;
                    while (MemOps::load32(my_wake) < turn) {
                        if (MemOps::load32(&coord->stop_epoch) == plan.epoch ||
                            MemOps::load32(local_stop_sig) == plan.epoch) {
                            MemOps::store32(&coord->stop_epoch, plan.epoch);
                            MemOps::barrier_ddr();
                            failed = true;
                            break;
                        }
                        if ((spin & 15u) == 15u) {
                            if (plan_any_stop_incremental<MemOps>(plan, abort_scan, 2u)) {
                                MemOps::store32(&coord->stop_epoch, plan.epoch);
                                MemOps::barrier_ddr();
                                failed = true;
                                break;
                            }
                            if (timed_out()) {
                                publish_weights_error_once<MemOps>(
                                    plan, ErrorCode::kWaitTimeout, ObjectKind::kWeightSlot,
                                    layer_idx * L + expert, turn, MemOps::load32(my_wake)
                                );
                                failed = true;
                                break;
                            }
                        }
                        ++spin;
                        MemOps::backoff(poll_backoff);
                    }
                    if (my_wt != nullptr && tw0 != 0u) {
                        const uint64_t tw1 = MemOps::now_cycle();
                        if (tw1 >= tw0 + 200u) {
                            record_w_trace(tw0, tw1, WeightsTraceKind::kWaitCmd, expert, expert, layer_idx);
                        }
                    }
                    if (failed) break;
                }

                if (MemOps::load32(&coord->stop_epoch) == plan.epoch ||
                    MemOps::load32(local_stop_sig) == plan.epoch) {
                    MemOps::store32(&coord->stop_epoch, plan.epoch);
                    MemOps::barrier_ddr();
                    failed = true;
                    break;
                }

                bool skip_empty = false;
                if (!probe_skip_empty(task, layer_idx, expert, skip_empty)) break;

                const uint32_t slot = (w_ring != 0u) ? (expert % w_ring) : expert;
                // Skipping expansion still publishes WReady to the next owner.
                if (!wait_ring_slot_free(layer_idx, expert, slot)) break;

                const uint32_t n_begin = (n_blocks * s) / steps;
                const uint32_t n_end = (n_blocks * (s + 1u)) / steps;
                if (!skip_empty && range.count() > 0u && n_begin < n_end) {
                    const uint64_t t_exp0 = (my_timing != nullptr || my_wt != nullptr) ? MemOps::now_cycle() : 0u;
                    const bool ok = detail::call_expand_n_range(
                        expander, plan, layer_idx, expert, slot, n_begin, n_end, range, fast_should_stop
                    );
                    if (my_timing != nullptr || my_wt != nullptr) {
                        const uint64_t t_exp1 = MemOps::now_cycle();
                        total_expand_cycles += (t_exp1 >= t_exp0) ? (t_exp1 - t_exp0) : 0u;
                        record_w_trace(t_exp0, t_exp1,
                                       layer_idx == 0u ? WeightsTraceKind::kW1Expand : WeightsTraceKind::kW2Expand,
                                       expert, slot, layer_idx);
                    }
                    if (!ok) {
                        failed = true;
                        break;
                    }
                    const uint64_t strips = static_cast<uint64_t>(range.count()) * static_cast<uint64_t>(n_end - n_begin);
                    total_k32_strips += strips;
                    total_expanded_bytes += strips * static_cast<uint64_t>(kBlockN) * kMxGroupSize;
                }

                const bool has_next = (chain_len > 1u) && (turn + 1u < total_turns);
                if (strict_handoff) {
                    expander.drain_writes();
                    complete_task_chunk(task, expected_chunks, layer_idx, expert);
                    if (has_next) {
                        MemOps::store32(next_wake, turn + 1u);
                        MemOps::barrier_ddr();
                    }
                } else {
                    detail::call_wait_mte3_local(expander);
                    if (has_next) {
                        MemOps::store32(next_wake, turn + 1u);
                    }
                    MemOps::barrier_ddr();
                    complete_task_chunk(task, expected_chunks, layer_idx, expert);
                }
            }
        }
    }

    expander.finish();
    flush_w_trace();
    if (my_timing != nullptr) {
        MemOps::store64(&my_timing->begin_cycle, t_begin);
        MemOps::store64(&my_timing->end_cycle, MemOps::now_cycle());
        MemOps::store64(&my_timing->expanded_bytes, total_expanded_bytes);
        MemOps::store64(&my_timing->k32_strips, total_k32_strips);
        MemOps::store64(&my_timing->reserved[0], total_expand_cycles);
        MemOps::store64(&my_timing->reserved[1], first_ready_cycle);
        MemOps::store64(&my_timing->reserved[2], last_ready_cycle);
    }
}

// Unified 1-AIV SIMT Scheduler consumer fast path for Pool W (kWsgPaceFlagUnifiedSched):
// Pops 1-word 64-bit micro-tasks (layer, expert, slot, n_begin..n_end, k32_begin..k32_end)
// from g_private w_ring[local_id], expands via MTE2/V/MTE3, and reports monotonic w_done_seq.
// Zero atomics, zero WFree/ExpertBlockCount polling, zero wake_flag contention.
template <typename MemOps, typename Expander>
__attribute__((noinline)) __aicore__ void run_weights_worker_unified_spsc(
    const WeightsPlan& plan, uint32_t local_id, uint32_t pool_size, Expander& expander,
    __gm__ WeightsTraceBuffer* trace_buf = nullptr
) {
    const uint64_t t_begin = MemOps::now_cycle();
    __gm__ WeightsWorkerTrace* my_wt =
        (trace_buf != nullptr && local_id < kMaxAIVCores) ? &trace_buf->workers[local_id] : nullptr;
    uint32_t wt_count = 0u;
    uint32_t wt_overflow = 0u;
    auto record_w_trace = [&](uint64_t ts0, uint64_t ts1, WeightsTraceKind kind,
                              uint32_t expert, uint32_t slot, uint32_t layer) __aicore__ {
        if (my_wt == nullptr || ts1 < ts0) return;
        if (wt_count < kWeightsTraceCapPerWorker) {
            auto& ev = my_wt->events[wt_count];
            MemOps::store64(&ev.begin_cycle, ts0);
            MemOps::store64(&ev.end_cycle, ts1);
            MemOps::store32(&ev.kind, static_cast<uint32_t>(kind));
            MemOps::store32(&ev.expert, expert);
            MemOps::store32(&ev.slot, slot);
            MemOps::store32(&ev.layer, layer);
            ++wt_count;
        } else {
            ++wt_overflow;
        }
    };

    auto* my_timing = worker_timing_slot_ptr(plan.workspace_base, plan.w_private, pool_size, local_id);
    auto* local_stop_sig = signal_ptr(plan.workspace_base, plan.local_stop, 0u);
    auto* my_ring = unified_line_u64(plan.workspace_base, plan.g_private, kUnifiedWRingLine + local_id);
    auto* my_done = unified_line_u32(plan.workspace_base, plan.g_private, kUnifiedWDoneLine + local_id);
    auto* shutdown_sig = unified_line_u32(plan.workspace_base, plan.g_private, kUnifiedShutdownLine);

    if (my_timing != nullptr) {
        MemOps::store64(&my_timing->begin_cycle, t_begin);
    }

    auto fast_should_stop = [&]() __aicore__ -> bool {
        return MemOps::load32(local_stop_sig) == plan.epoch ||
               MemOps::load32(shutdown_sig) == 2u;
    };

    uint64_t total_expanded_bytes = 0u;
    uint64_t total_k32_strips = 0u;
    uint64_t total_expand_cycles = 0u;
    uint32_t next_seq = 1u;
    uint32_t empty_spins = 0u;

    while (true) {
        const uint32_t ridx = (next_seq - 1u) & kUnifiedRingMask;
        const uint32_t exp_ep = unified_epoch8(next_seq);
        const uint64_t word = MemOps::load64(&my_ring[ridx]);
        if (static_cast<uint32_t>(word >> 56u) != exp_ep) {
            ++empty_spins;
            if ((empty_spins & 15u) == 15u) {
                const uint32_t shut = MemOps::load32(shutdown_sig);
                if (shut == 2u || MemOps::load32(local_stop_sig) == plan.epoch) break;
                if (shut == 1u) {
                    const uint64_t recheck = MemOps::load64(&my_ring[ridx]);
                    if (static_cast<uint32_t>(recheck >> 56u) != exp_ep) break;
                }
            }
            MemOps::backoff(empty_spins < 64u ? 4u : 8u);
            continue;
        }
        empty_spins = 0u;

        UnifiedWTask wt{};
        unified_unpack_w_u64(word, wt);
        if (wt.shutdown) break;

        if (MemOps::load32(local_stop_sig) == plan.epoch || MemOps::load32(shutdown_sig) == 2u) {
            break;
        }

        if (wt.flat_strips) {
            if (wt.strip_begin < wt.strip_end) {
                const uint64_t t_exp0 = (my_timing != nullptr || my_wt != nullptr) ? MemOps::now_cycle() : 0u;
                const bool ok = detail::call_expand_flat_strips(
                    expander, plan, wt.layer, wt.expert, wt.slot,
                    wt.strip_begin, wt.strip_end, fast_should_stop
                );
                if (my_timing != nullptr || my_wt != nullptr) {
                    const uint64_t t_exp1 = MemOps::now_cycle();
                    total_expand_cycles += (t_exp1 >= t_exp0) ? (t_exp1 - t_exp0) : 0u;
                    record_w_trace(t_exp0, t_exp1,
                                   wt.layer == 0u ? WeightsTraceKind::kW1Expand : WeightsTraceKind::kW2Expand,
                                   wt.expert, wt.slot, wt.layer);
                }
                if (!ok) break;
                const uint64_t strips = static_cast<uint64_t>(wt.strip_end - wt.strip_begin);
                total_k32_strips += strips;
                total_expanded_bytes += strips * static_cast<uint64_t>(kBlockN) * kMxGroupSize;
            }
        } else {
            const K32Range range{wt.k32_begin, wt.k32_end, wt.n_begin, wt.n_end};
            if (range.count() > 0u && wt.n_begin < wt.n_end) {
                const uint64_t t_exp0 = (my_timing != nullptr || my_wt != nullptr) ? MemOps::now_cycle() : 0u;
                const bool ok = detail::call_expand_n_range(
                    expander, plan, wt.layer, wt.expert, wt.slot,
                    wt.n_begin, wt.n_end, range, fast_should_stop
                );
                if (my_timing != nullptr || my_wt != nullptr) {
                    const uint64_t t_exp1 = MemOps::now_cycle();
                    total_expand_cycles += (t_exp1 >= t_exp0) ? (t_exp1 - t_exp0) : 0u;
                    record_w_trace(t_exp0, t_exp1,
                                   wt.layer == 0u ? WeightsTraceKind::kW1Expand : WeightsTraceKind::kW2Expand,
                                   wt.expert, wt.slot, wt.layer);
                }
                if (!ok) break;
                const uint64_t strips =
                    static_cast<uint64_t>(range.count()) * static_cast<uint64_t>(wt.n_end - wt.n_begin);
                total_k32_strips += strips;
                total_expanded_bytes += strips * static_cast<uint64_t>(kBlockN) * kMxGroupSize;
            }
        }

        detail::call_wait_mte3_local(expander);
        MemOps::barrier_ddr();
        MemOps::store32(my_done, next_seq);
        ++next_seq;
    }

    expander.finish();
    if (my_wt != nullptr) {
        MemOps::barrier_ddr();
        MemOps::store32(&my_wt->count, wt_count);
        MemOps::store32(&my_wt->overflow, wt_overflow);
        MemOps::barrier_ddr();
    }
    if (my_timing != nullptr) {
        MemOps::store64(&my_timing->end_cycle, MemOps::now_cycle());
        MemOps::store64(&my_timing->expanded_bytes, total_expanded_bytes);
        MemOps::store64(&my_timing->k32_strips, total_k32_strips);
        MemOps::store64(&my_timing->reserved[0], total_expand_cycles);
    }
}

// Domain-local flat-strip Pool W engine (w_pace_flags bit 4 = 16):
//   - Per-expert W1[e] -> W2[e] order (eliminates W2[0] startup lag under WPool Ring3)
//   - Flattened 1D (N * K32) contiguous strip partitioning across each Die's W AIVs (100% full K160 chunks)
//   - Zero-atomic domain-local arrival barrier + 1-word cross-Die handoff to standard WReady/WEnd
template <typename MemOps, typename Expander>
__attribute__((noinline)) __aicore__ void run_weights_worker_flat_dom(
    const WeightsPlan& plan, uint32_t local_id, uint32_t pool_size, Expander& expander,
    __gm__ WeightsTraceBuffer* trace_buf = nullptr
) {
    (void)trace_buf;
    const uint64_t t_begin = MemOps::now_cycle();

    ErrorCode init_err = ErrorCode::kOk;
    uint32_t init_exp = 0u, init_obs = 0u;
    if (!validate_plan_on_device<MemOps>(plan, local_id, pool_size, init_err, init_exp, init_obs)) {
        if (plan.epoch != 0u && plan.workspace_base != 0u && local_id == 0u) {
            publish_weights_error<MemOps>(plan, init_err, ObjectKind::kNone, 0u, init_exp, init_obs);
        }
        return;
    }

    auto* my_timing = worker_timing_slot_ptr(plan.workspace_base, plan.w_private, pool_size, local_id);
    auto* local_stop_sig = signal_ptr(plan.workspace_base, plan.local_stop, 0u);
    auto* my_done = worker_done_slot_ptr(plan.workspace_base, plan.w_private, local_id);

    uint32_t dom0_ids[kMaxAIVCores];
    uint32_t dom1_ids[kMaxAIVCores];
    uint32_t dom0_cnt = 0u, dom1_cnt = 0u;
    uint32_t my_dom = 0u, my_sub = 0u;
    const bool use_half_dom = ((plan.reserved & 131072u) != 0u) && (plan.w_dom1_mask != 0ull);
    for (uint32_t lid = 0u; lid < pool_size; ++lid) {
        const bool is_d1 = use_half_dom && (((plan.w_dom1_mask >> lid) & 1ull) != 0ull);
        if (is_d1) {
            if (lid == local_id) { my_dom = 1u; my_sub = dom1_cnt; }
            dom1_ids[dom1_cnt++] = lid;
        } else {
            if (lid == local_id) { my_dom = 0u; my_sub = dom0_cnt; }
            dom0_ids[dom0_cnt++] = lid;
        }
    }
    const bool has_two_doms = (dom0_cnt > 0u && dom1_cnt > 0u);
    const uint32_t my_dom_cnt = (my_dom == 1u) ? dom1_cnt : dom0_cnt;
    const uint32_t L = plan.local_experts;
    const uint32_t w_ring = wpool_ring_slots(plan.reserved);
    const bool parity_alt = (plan.reserved & 524288u) != 0u;

    uint64_t total_expanded_bytes = 0u;
    uint64_t total_k32_strips = 0u;
    uint64_t total_expand_cycles = 0u;
    uint64_t first_ready_cycle = 0u;
    uint64_t last_ready_cycle = 0u;
    uint32_t arr_phase = 0u;
    uint32_t abort_scan = 0u;
    bool failed = false;

    auto timed_out = [&]() __aicore__ -> bool {
        return (plan.timeout_cycles != 0ull) &&
               ((MemOps::now_cycle() - t_begin) > plan.timeout_cycles);
    };
    auto should_stop = [&]() __aicore__ -> bool {
        if (MemOps::load32(local_stop_sig) == plan.epoch) return true;
        return plan_any_stop_incremental<MemOps>(plan, abort_scan, 2u);
    };

    for (uint32_t e = 0u; e < L && !failed; ++e) {
        uint32_t block_count = 0u, obs_epoch = 0u;
        const auto probe = probe_expert_count_plan<MemOps>(plan, e, block_count, obs_epoch);
        const bool skip_empty = (probe == ExpertCountProbe::kReady && block_count == 0u);
        const uint32_t slot = (w_ring != 0u) ? (e % w_ring) : e;

        for (uint32_t layer_idx = 0u; layer_idx < kWeightLayers && !failed; ++layer_idx) {
            if (w_ring != 0u && e >= w_ring) {
                const uint32_t prev_e = e - w_ring;
                auto* pf = signal_ptr(plan.workspace_base, plan.layer_free_region(layer_idx), prev_e);
                uint32_t spin = 0u;
                while (MemOps::load32(pf) != plan.epoch) {
                    if ((spin & 15u) == 15u) {
                        if (should_stop() || timed_out()) {
                            failed = true;
                            break;
                        }
                    }
                    ++spin;
                    MemOps::backoff(8u);
                }
                if (failed) break;
                MemOps::barrier_ddr();
            }

            if (!skip_empty) {
                const uint32_t K = plan.layer_k(layer_idx);
                const uint32_t num_k32 = K / kMxGroupSize;
                const uint32_t n_blocks = plan.layer_n_blocks(layer_idx);
                uint32_t n_begin = 0u, n_end = n_blocks;
                if (has_two_doms) {
                    const uint32_t split = half_domain_split_n(n_blocks, e, parity_alt);
                    n_begin = (my_dom == 1u) ? split : 0u;
                    n_end = (my_dom == 1u) ? n_blocks : split;
                }
                const uint32_t total_strips = (n_end - n_begin) * num_k32;
                const uint32_t base_strip = n_begin * num_k32;
                const uint32_t s_begin = base_strip + (total_strips * my_sub) / my_dom_cnt;
                const uint32_t s_end = base_strip + (total_strips * (my_sub + 1u)) / my_dom_cnt;
                if (s_begin < s_end) {
                    const uint64_t t_exp0 = (my_timing != nullptr) ? MemOps::now_cycle() : 0u;
                    if (!detail::call_expand_flat_strips(
                            expander, plan, layer_idx, e, slot, s_begin, s_end, should_stop)) {
                        failed = true;
                        break;
                    }
                    if (my_timing != nullptr) {
                        const uint64_t t_exp1 = MemOps::now_cycle();
                        total_expand_cycles += (t_exp1 >= t_exp0) ? (t_exp1 - t_exp0) : 0u;
                    }
                    total_k32_strips += (s_end - s_begin);
                    total_expanded_bytes += static_cast<uint64_t>(s_end - s_begin) * kBlockN * kMxGroupSize;
                }
                expander.drain_writes();
            }

            ++arr_phase;
            if (my_sub != 0u) {
                MemOps::store32(&my_done->done_step, arr_phase);
            } else if (my_dom == 1u) {
                for (uint32_t i = 1u; i < dom1_cnt; ++i) {
                    auto* ps = worker_done_slot_ptr(plan.workspace_base, plan.w_private, dom1_ids[i]);
                    while (MemOps::load32(&ps->done_step) < arr_phase) {
                        if (should_stop() || timed_out()) { failed = true; break; }
                        MemOps::backoff(4u);
                    }
                    if (failed) break;
                }
                if (failed) break;
                MemOps::barrier_ddr();
                MemOps::store32(&my_done->done_step, arr_phase);
            } else {
                for (uint32_t i = 1u; i < dom0_cnt; ++i) {
                    auto* ps = worker_done_slot_ptr(plan.workspace_base, plan.w_private, dom0_ids[i]);
                    while (MemOps::load32(&ps->done_step) < arr_phase) {
                        if (should_stop() || timed_out()) { failed = true; break; }
                        MemOps::backoff(4u);
                    }
                    if (failed) break;
                }
                if (!failed && has_two_doms) {
                    auto* d1_lead = worker_done_slot_ptr(plan.workspace_base, plan.w_private, dom1_ids[0]);
                    while (MemOps::load32(&d1_lead->done_step) < arr_phase) {
                        if (should_stop() || timed_out()) { failed = true; break; }
                        MemOps::backoff(4u);
                    }
                }
                if (failed) break;
                MemOps::barrier_ddr();
                MemOps::store32(signal_ptr(plan.workspace_base, plan.layer_ready_region(layer_idx), e), 1u);
                const uint64_t now_rdy = MemOps::now_cycle();
                if (first_ready_cycle == 0u) first_ready_cycle = now_rdy;
                last_ready_cycle = now_rdy;
            }
        }
    }

    if (!failed && my_dom == 0u && my_sub == 0u) {
        MemOps::barrier_ddr();
        MemOps::store32(signal_ptr(plan.workspace_base, plan.w_end, 0u), plan.epoch);
    }

    expander.finish();
    if (my_timing != nullptr) {
        MemOps::store64(&my_timing->begin_cycle, t_begin);
        MemOps::store64(&my_timing->end_cycle, MemOps::now_cycle());
        MemOps::store64(&my_timing->expanded_bytes, total_expanded_bytes);
        MemOps::store64(&my_timing->k32_strips, total_k32_strips);
        MemOps::store64(&my_timing->reserved[0], total_expand_cycles);
        MemOps::store64(&my_timing->reserved[1], first_ready_cycle);
        MemOps::store64(&my_timing->reserved[2], last_ready_cycle);
    }
}

template <typename MemOps, typename Expander>
__aicore__ inline void run_weights_worker(
    const WeightsPlan& plan, uint32_t local_id, uint32_t pool_size, Expander& expander,
    __gm__ WeightsTraceBuffer* trace_buf = nullptr
) {
    if ((plan.w_pace_flags & kWsgPaceFlagUnifiedSched) != 0u &&
        plan.g_private.bytes >= 201ull * kSignalStrideBytes &&
        local_id < kUnifiedMaxW) {
        run_weights_worker_unified_spsc<MemOps>(plan, local_id, pool_size, expander, trace_buf);
        return;
    }
    if ((plan.w_pace_flags & 16u) != 0u) {
        run_weights_worker_flat_dom<MemOps>(plan, local_id, pool_size, expander, trace_buf);
        return;
    }
    if ((plan.flags & kFlagWeightsRotateEnable) != 0u) {
        run_weights_worker_rotate<MemOps>(plan, local_id, pool_size, expander, trace_buf);
        return;
    }
    const uint64_t t_begin = MemOps::now_cycle();

    __gm__ WeightsWorkerTrace* my_wt =
        (trace_buf != nullptr && local_id < kMaxAIVCores) ? &trace_buf->workers[local_id] : nullptr;
    uint32_t wt_count = 0u;
    uint32_t wt_overflow = 0u;
    auto record_w_trace = [&](uint64_t ts0, uint64_t ts1, WeightsTraceKind kind,
                              uint32_t expert, uint32_t slot, uint32_t layer) __aicore__ {
        if (my_wt == nullptr || ts1 < ts0) return;
        if (wt_count < kWeightsTraceCapPerWorker) {
            auto& ev = my_wt->events[wt_count];
            MemOps::store64(&ev.begin_cycle, ts0);
            MemOps::store64(&ev.end_cycle, ts1);
            MemOps::store32(&ev.kind, static_cast<uint32_t>(kind));
            MemOps::store32(&ev.expert, expert);
            MemOps::store32(&ev.slot, slot);
            MemOps::store32(&ev.layer, layer);
            ++wt_count;
        } else {
            ++wt_overflow;
        }
    };
    auto flush_w_trace = [&]() __aicore__ {
        if (my_wt == nullptr) return;
        MemOps::barrier_ddr();
        MemOps::store32(&my_wt->count, wt_count);
        MemOps::store32(&my_wt->overflow, wt_overflow);
        MemOps::barrier_ddr();
    };

    ErrorCode init_err = ErrorCode::kOk;
    uint32_t init_exp = 0u, init_obs = 0u;
    if (!validate_plan_on_device<MemOps>(plan, local_id, pool_size, init_err, init_exp, init_obs)) {
        if (plan.epoch != 0u && plan.workspace_base != 0u) {
            if (local_id == 0u) {
                publish_weights_error<MemOps>(plan, init_err, ObjectKind::kNone, 0u, init_exp, init_obs);
            } else if (pool_size > 0u && pool_size <= kMaxAIVCores && local_id < pool_size &&
                       plan.w_private.bytes >= required_w_private_bytes(pool_size, false)) {
                record_worker_error<MemOps>(plan, pool_size, local_id, init_err, ObjectKind::kNone, 0u, init_exp, init_obs);
            }
        }
        return;
    }

    auto* coord = coordinator_slot_ptr(plan.workspace_base, plan.w_private);
    auto* barrier_count = barrier_done_count_ptr(plan.workspace_base, plan.w_private);
    auto* my_done = worker_done_slot_ptr(plan.workspace_base, plan.w_private, local_id);
    auto* my_timing = worker_timing_slot_ptr(plan.workspace_base, plan.w_private, pool_size, local_id);
    auto* local_stop_sig = signal_ptr(plan.workspace_base, plan.local_stop, 0u);
    if (my_timing != nullptr) {
        MemOps::store64(&my_timing->begin_cycle, t_begin);
    }

    uint64_t total_expanded_bytes = 0u;
    uint64_t total_k32_strips = 0u;
    uint64_t total_expand_cycles = 0u;
    uint64_t first_ready_cycle = 0u;
    uint64_t last_ready_cycle = 0u;
    bool failed = false;

    auto timed_out = [&]() __aicore__ -> bool {
        return plan.timeout_cycles != 0u && (MemOps::now_cycle() - t_begin) > plan.timeout_cycles;
    };

    auto worker_should_stop = [&]() __aicore__ -> bool {
        return MemOps::load32(&coord->stop_epoch) == plan.epoch ||
               MemOps::load32(local_stop_sig) == plan.epoch;
    };

    uint32_t dom0_workers = 0u;
    uint32_t dom1_workers = 0u;
    uint32_t dom_sub_id = 0u;
    const bool my_is_dom1 = ((plan.w_dom1_mask >> local_id) & 1ull) != 0ull;
    for (uint32_t i = 0u; i < pool_size; ++i) {
        const bool is_d1 = ((plan.w_dom1_mask >> i) & 1ull) != 0ull;
        if (is_d1) {
            if (i == local_id) dom_sub_id = dom1_workers;
            ++dom1_workers;
        } else {
            if (i == local_id) dom_sub_id = dom0_workers;
            ++dom0_workers;
        }
    }
    const bool use_half_domain_n =
        ((plan.reserved & 131072u) != 0u) && (dom0_workers > 0u) && (dom1_workers > 0u);

    auto effective_k32_range = [&](uint32_t K, uint32_t expert, uint32_t layer) __aicore__ -> K32Range {
        uint32_t eff_workers = pool_size;
        if ((plan.reserved & 16384u) != 0u && pool_size >= 4u) {
            // Bit 14 (16384): full-range HBM-peak flattening across all experts:
            //   - W1[0..2] at half-core (8 AIVs; W1[0] arrives ~28 us < 40 us fast Dispatch)
            //   - W2[0..1], W1[3], W2[2..3], and tail e>=4 at quarter-core (4 AIVs; -75% HBM peak)
            eff_workers = (layer == 0u && expert <= 2u) ? (pool_size / 2u) : (pool_size / 4u);
        } else if (expert >= 2u) {
            if ((plan.reserved & 128u) != 0u && expert < 4u && pool_size >= 4u) {
                // Bit 7 (128): quarter-core pacing (4 AIVs) for W1[3], W2[2], W2[3] during Dispatch
                // peak t=105..255us; keep W1[2] (expert==2, layer==0) at half-core (8 AIVs) so it
                // arrives ~107us ahead of the first e=2 Routed block (eliminating WaitW1W2 idle).
                eff_workers = (expert == 2u && layer == 0u) ? (pool_size / 2u) : (pool_size / 4u);
            } else if ((plan.reserved & 32u) != 0u && pool_size >= 2u) {
                // Bit 5 (32): half-core pacing (8 AIVs) for e>=2
                eff_workers = pool_size / 2u;
            }
        }
        const uint32_t n_blocks = plan.layer_n_blocks(layer);
        if (use_half_domain_n && n_blocks >= 2u) {
            // Bit 17 (131072): Half-domain W<->L2<->AIC N-column affinity.
            // Half 0 W workers expand n in [0, split_n) into L2_0 (64 MiB), matching claim_dom0;
            // Half 1 W workers expand n in [split_n, n_blocks) into L2_1 (64 MiB), matching claim_dom1.
            // Bit 19 (524288) flips ceil/floor on odd experts (5:4 / 4:5 for A_routed=9) in lockstep
            // with Pool G so every (2k, 2k+1) expert pair is 50:50 balanced across L2_0 and L2_1.
            // Any smoothing cap (eff_workers) is split symmetrically across both halves so neither
            // half ever writes across the L2 boundary.
            const uint32_t split_n =
                half_domain_split_n(n_blocks, expert, (plan.reserved & 524288u) != 0u);
            uint32_t eff_d0 = (eff_workers + 1u) / 2u;
            uint32_t eff_d1 = eff_workers - eff_d0;
            if (eff_d0 > dom0_workers) eff_d0 = dom0_workers;
            if (eff_d1 > dom1_workers) eff_d1 = dom1_workers;
            if (eff_d0 == 0u) eff_d0 = 1u;
            if (eff_d1 == 0u) eff_d1 = 1u;
            const uint32_t my_eff = my_is_dom1 ? eff_d1 : eff_d0;
            if (dom_sub_id >= my_eff) return K32Range{0u, 0u, 0u, 0u};
            K32Range r = compute_k32_range(K, dom_sub_id, my_eff);
            r.n_begin = my_is_dom1 ? split_n : 0u;
            r.n_end = my_is_dom1 ? n_blocks : split_n;
            return r;
        }
        return (local_id < eff_workers) ? compute_k32_range(K, local_id, eff_workers) : K32Range{0u, 0u, 0u, 0u};
    };

    if (local_id == 0u) {
        const uint32_t L = plan.local_experts;
        const uint32_t total_slots = kWeightLayers * L;
        const bool skip_expand = (plan.reserved & 2048u) != 0u;
        const bool alt_single = (plan.reserved & 16u) != 0u;
        const bool wait_dend_tail = (plan.reserved & 64u) != 0u && plan.d_end.bytes >= sizeof(uint32_t);
        const uint32_t w_ring = wpool_ring_slots(plan.reserved);
        uint32_t dyn_next_e[kWeightLayers] = {0u, 0u};
        bool d_end_observed = false;
        uint32_t step_seq = 0u;
        uint32_t expand_seq = 0u;
        bool sent_finish = false;
        uint32_t abort_scan = 0u;

        // Experimental HBM-contention benchmark mode (--gmm-opt bit 11 = 2048, --verify 0):
        // Assume W1Pool[0..L-1] and W2Pool[0..L-1] are pre-expanded in GM before launch.
        // Skip all w4 HBM reads and W1Pool/W2Pool HBM writes, immediately publish
        // W1Ready/W2Ready = 1 and WEnd = epoch, and release peer workers.
        if (skip_expand) {
            if (MemOps::load32(local_stop_sig) != plan.epoch &&
                !forward_worker_errors<MemOps>(plan, pool_size)) {
                const uint64_t t_pub0 = (my_timing != nullptr || my_wt != nullptr) ? MemOps::now_cycle() : 0u;
                MemOps::barrier_ddr();
                for (uint32_t e = 0u; e < L; ++e) {
                    MemOps::store32(signal_ptr(plan.workspace_base, plan.w1_ready, e), 1u);
                    MemOps::store32(signal_ptr(plan.workspace_base, plan.w2_ready, e), 1u);
                    if (my_wt != nullptr) {
                        const uint64_t t_rdy = MemOps::now_cycle();
                        const uint64_t t_end = (t_rdy > t_pub0) ? t_rdy : (t_pub0 + 100u);
                        record_w_trace(t_pub0, t_end, WeightsTraceKind::kW1ReadyPub, e, e, 0u);
                        record_w_trace(t_pub0, t_end, WeightsTraceKind::kW2ReadyPub, e, e, 1u);
                    }
                }
                MemOps::barrier_ddr();
                if (my_timing != nullptr) {
                    const uint64_t t_rdy = MemOps::now_cycle();
                    first_ready_cycle = t_rdy;
                    last_ready_cycle = t_rdy;
                }
                MemOps::store32(signal_ptr(plan.workspace_base, plan.w_end, 0u), plan.epoch);
                MemOps::barrier_ddr();
                if (pool_size > 1u) {
                    broadcast_coordinator_cmd<MemOps>(coord, step_seq, kCmdFinish, 0u, 0u, 0u, 0u, 0u);
                }
            } else if (pool_size > 1u) {
                broadcast_coordinator_cmd<MemOps>(coord, step_seq, kCmdAbort, 0u, 0u, 0u, 0u, plan.epoch);
            }
            expander.finish();
            flush_w_trace();
            if (my_timing != nullptr) {
                MemOps::store64(&my_timing->end_cycle, MemOps::now_cycle());
                MemOps::store64(&my_timing->expanded_bytes, 0u);
                MemOps::store64(&my_timing->k32_strips, 0u);
                MemOps::store64(&my_timing->reserved[0], 0u);
                MemOps::store64(&my_timing->reserved[1], first_ready_cycle);
                MemOps::store64(&my_timing->reserved[2], last_ready_cycle);
            }
            return;
        }

        for (uint32_t idx = 0u; idx < total_slots && !failed; ++idx) {
            if (forward_worker_errors_fast<MemOps>(plan, pool_size, coord, abort_scan)) {
                failed = true;
                break;
            }

            uint32_t best_layer = 0u;
            uint32_t best_expert = 0u;
            if (w_ring != 0u) {
                // Dynamic ready-driven 2/3-slot WPool Ring (ported from megamoe-ring2-halfdom):
                // reuse physical slot = expert % w_ring with w1_free/w2_free == epoch backpressure.
                auto is_dyn_layer_ready = [&](uint32_t ly) __aicore__ -> bool {
                    const uint32_t e = dyn_next_e[ly];
                    if (e >= L) return false;
                    if (e < w_ring) return true;
                    const uint32_t prev_e = e - w_ring;
                    auto* pr = signal_ptr(plan.workspace_base, plan.layer_ready_region(ly), prev_e);
                    auto* pf = signal_ptr(plan.workspace_base, plan.layer_free_region(ly), prev_e);
                    return (MemOps::load32(pr) == 1u) && (MemOps::load32(pf) == plan.epoch);
                };
                const uint64_t wf_t0 = (my_wt != nullptr) ? MemOps::now_cycle() : 0u;
                uint32_t spin = 0u;
                while (true) {
                    const bool w1_ok = is_dyn_layer_ready(0u);
                    const bool w2_ok = is_dyn_layer_ready(1u);
                    if (w1_ok || w2_ok) {
                        if (dyn_next_e[0] < w_ring && w1_ok) {
                            best_layer = 0u;
                        } else if (dyn_next_e[1] < w_ring && w2_ok) {
                            best_layer = 1u;
                        } else if (w1_ok && w2_ok) {
                            best_layer = (dyn_next_e[1] < dyn_next_e[0]) ? 1u : 0u;
                        } else {
                            best_layer = w1_ok ? 0u : 1u;
                        }
                        best_expert = dyn_next_e[best_layer]++;
                        break;
                    }
                    if (MemOps::load32(&coord->stop_epoch) == plan.epoch ||
                        MemOps::load32(local_stop_sig) == plan.epoch) {
                        failed = true;
                        break;
                    }
                    if ((spin & 15u) == 15u) {
                        if (forward_worker_errors_fast<MemOps>(plan, pool_size, coord, abort_scan)) {
                            failed = true;
                            break;
                        }
                        if (timed_out()) {
                            publish_weights_error<MemOps>(
                                plan, ErrorCode::kWaitTimeout, ObjectKind::kWeightSlot,
                                idx, plan.epoch, 0u
                            );
                            failed = true;
                            break;
                        }
                    }
                    ++spin;
                    MemOps::backoff(8u);
                }
                if (my_wt != nullptr && wf_t0 != 0u && spin > 0u) {
                    const uint64_t wf_t1 = MemOps::now_cycle();
                    if (wf_t1 >= wf_t0 + 200u) {
                        record_w_trace(wf_t0, wf_t1, WeightsTraceKind::kWaitWFree,
                                       best_expert, best_expert % w_ring, best_layer);
                    }
                }
                if (failed) break;
                MemOps::barrier_ddr();
            } else if (alt_single) {
                // 1-by-1 alternating: (e=0,W1), (e=0,W2), (e=1,W1), (e=1,W2), ...
                best_layer = idx & 1u;
                best_expert = idx >> 1u;
            } else {
                // Default 2-expert pair order:
                //   (e=0,W1), (e=1,W1), (e=0,W2), (e=1,W2),
                //   (e=2,W1), (e=3,W1), (e=2,W2), (e=3,W2), ...
                const uint32_t group = idx >> 2u;
                const uint32_t g_base = group << 1u;
                const uint32_t g_size = (g_base + 2u <= L) ? 2u : (L - g_base);
                const uint32_t rem = idx - (group << 2u);
                best_layer = (rem < g_size) ? 0u : 1u;
                best_expert = g_base + (rem < g_size ? rem : (rem - g_size));
            }
            const uint32_t best_slot = (w_ring != 0u) ? (best_expert % w_ring) : best_expert;
            constexpr uint32_t round = 1u;
            const bool is_last_slot = (idx + 1u == total_slots);

            // Optional HBM-contention mitigation (--gmm-opt bit 6 = 64):
            // wait for Dispatch DEnd before expanding tail pair (e >= 4) so Pool W never collides
            // with Dispatch's peak RecvPayloadCopy window while remaining 100% decoupled from GMM.
            if (wait_dend_tail && !d_end_observed && best_expert >= 4u) {
                const uint64_t wd_t0 = (my_wt != nullptr) ? MemOps::now_cycle() : 0u;
                auto* d_end_sig = signal_ptr(plan.workspace_base, plan.d_end, 0u);
                uint32_t spin = 0u;
                while (MemOps::load32(d_end_sig) != plan.epoch) {
                    if (MemOps::load32(local_stop_sig) == plan.epoch) {
                        failed = true;
                        break;
                    }
                    if ((spin & 15u) == 15u) {
                        if (forward_worker_errors_fast<MemOps>(plan, pool_size, coord, abort_scan)) {
                            failed = true;
                            break;
                        }
                        if (timed_out()) {
                            publish_weights_error<MemOps>(
                                plan, ErrorCode::kWaitTimeout, ObjectKind::kWeightSlot,
                                best_layer * L + best_slot, plan.epoch, MemOps::load32(d_end_sig)
                            );
                            failed = true;
                            break;
                        }
                    }
                    ++spin;
                    MemOps::backoff(16u);
                }
                if (my_wt != nullptr && wd_t0 != 0u) {
                    const uint64_t wd_t1 = MemOps::now_cycle();
                    if (wd_t1 >= wd_t0 + 200u) {
                        record_w_trace(wd_t0, wd_t1, WeightsTraceKind::kWaitWFree,
                                       best_expert, best_slot, best_layer);
                    }
                }
                if (failed) break;
                d_end_observed = true;
                MemOps::barrier_ddr();
            }

            // Coordinator samples ExpertBlockCount[e] once so all workers share one decision.
            uint32_t block_count = 0u;
            uint32_t obs_epoch = 0u;
            const auto probe = probe_expert_count_plan<MemOps>(plan, best_expert, block_count, obs_epoch);
            if (probe == ExpertCountProbe::kEpochError) {
                publish_weights_error<MemOps>(
                    plan, ErrorCode::kGenerationError, ObjectKind::kWeightSlot,
                    best_layer * L + best_slot, plan.epoch, obs_epoch
                );
                failed = true;
                break;
            }
            const bool skip_empty = (probe == ExpertCountProbe::kReady && block_count == 0u);

            if (!skip_empty) {
                ++expand_seq;
                const uint32_t cmd = is_last_slot ? kCmdExpandAndFinish : kCmdExpand;
                if (pool_size > 1u) {
                    broadcast_coordinator_cmd<MemOps>(
                        coord, step_seq, cmd, best_layer, best_expert, best_slot, round, 0u
                    );
                    if (is_last_slot) sent_finish = true;
                } else {
                    ++step_seq;
                }

                const uint32_t K = plan.layer_k(best_layer);
                const K32Range range = effective_k32_range(K, best_expert, best_layer);
                const uint64_t t_exp0 = (my_timing != nullptr || my_wt != nullptr) ? MemOps::now_cycle() : 0u;
                const bool ok = expander.expand_worker_slice(
                    plan, best_layer, best_expert, best_slot, range, worker_should_stop
                );
                expander.drain_writes();
                if (my_timing != nullptr || my_wt != nullptr) {
                    const uint64_t t_exp1 = MemOps::now_cycle();
                    total_expand_cycles += (t_exp1 >= t_exp0) ? (t_exp1 - t_exp0) : 0u;
                    record_w_trace(t_exp0, t_exp1,
                                   best_layer == 0u ? WeightsTraceKind::kW1Expand : WeightsTraceKind::kW2Expand,
                                   best_expert, best_slot, best_layer);
                }
                if (!ok) {
                    failed = true;
                    break;
                }
                const uint64_t strips = static_cast<uint64_t>(range.count()) * range.n_count(plan.layer_n_blocks(best_layer));
                total_k32_strips += strips;
                total_expanded_bytes += strips * static_cast<uint64_t>(kBlockN) * kMxGroupSize;

                // Arrival barrier across all pool_size - 1 peer workers:
                //   - default          : single-word GM atomic_add32(barrier_count)
                //   - bit 24 (16777216): atomic-free per-worker store32(done_step) + 1-warp SIMT poll
                if (pool_size > 1u) {
                    const bool simt_barrier = (plan.reserved & 16777216u) != 0u;
                    const uint64_t t_bar0 = (my_wt != nullptr) ? MemOps::now_cycle() : 0u;
                    const uint32_t target = expand_seq * (pool_size - 1u);
                    uint32_t spin = 0u;
                    while (simt_barrier
                               ? !all_peer_workers_arrived<MemOps>(plan, pool_size, expand_seq)
                               : (MemOps::load32(barrier_count) != target)) {
                        if (MemOps::load32(local_stop_sig) == plan.epoch) {
                            failed = true;
                            break;
                        }
                        if ((spin & 63u) == 63u) {
                            if (forward_worker_errors_fast<MemOps>(plan, pool_size, coord, abort_scan)) {
                                failed = true;
                                break;
                            }
                            if (timed_out()) {
                                publish_weights_error<MemOps>(
                                    plan, ErrorCode::kWaitTimeout, ObjectKind::kWeightSlot,
                                    best_layer * L + best_slot,
                                    simt_barrier ? expand_seq : target,
                                    simt_barrier ? 0u : MemOps::load32(barrier_count)
                                );
                                failed = true;
                                break;
                            }
                        }
                        ++spin;
                    }
                    if (my_wt != nullptr) {
                        const uint64_t t_bar1 = MemOps::now_cycle();
                        if (t_bar1 >= t_bar0 + 200u) {
                            record_w_trace(t_bar0, t_bar1, WeightsTraceKind::kBarrierWait,
                                           best_expert, best_slot, best_layer);
                        }
                    }
                    if (failed) break;
                    MemOps::barrier_ddr();
                }
            }

            // Final abort check before publishing WReady[best_slot] = 1 (never forge Ready).
            // Use full scan on the last slot (which may also publish WEnd); use O(1) fast check
            // on intermediate slots so 64P PeerAbort[0..63] polling never adds ~9 us per weight wave.
            const bool stop_now = is_last_slot
                ? (MemOps::load32(local_stop_sig) == plan.epoch ||
                   forward_worker_errors<MemOps>(plan, pool_size))
                : forward_worker_errors_fast<MemOps>(plan, pool_size, coord, abort_scan);
            if (stop_now) {
                failed = true;
                break;
            }

            auto* ready_sig = signal_ptr(plan.workspace_base, plan.layer_ready_region(best_layer), best_expert);
            const uint64_t t_pub0 = (my_wt != nullptr) ? MemOps::now_cycle() : 0u;
            MemOps::barrier_ddr();
            MemOps::store32(ready_sig, round);
            if (my_timing != nullptr || my_wt != nullptr) {
                const uint64_t t_rdy = MemOps::now_cycle();
                if (first_ready_cycle == 0u) first_ready_cycle = t_rdy;
                last_ready_cycle = t_rdy;
                record_w_trace(t_pub0, t_rdy > t_pub0 ? t_rdy : (t_pub0 + 100u),
                               best_layer == 0u ? WeightsTraceKind::kW1ReadyPub : WeightsTraceKind::kW2ReadyPub,
                               best_expert, best_slot, best_layer);
            }
            if (is_last_slot && sent_finish) {
                // Final slot barrier, MTE3 drain, and error check just succeeded;
                // publish WEnd immediately without a redundant barrier or error scan.
                auto* w_end_sig = signal_ptr(plan.workspace_base, plan.w_end, 0u);
                MemOps::store32(w_end_sig, plan.epoch);
            }
            MemOps::barrier_ddr();
        }

        if (failed) {
            if (pool_size > 1u) {
                broadcast_coordinator_cmd<MemOps>(coord, step_seq, kCmdAbort, 0u, 0u, 0u, 0u, plan.epoch);
            }
            expander.finish();
            flush_w_trace();
            if (my_timing != nullptr) {
                MemOps::store64(&my_timing->end_cycle, MemOps::now_cycle());
                MemOps::store64(&my_timing->expanded_bytes, total_expanded_bytes);
                MemOps::store64(&my_timing->k32_strips, total_k32_strips);
                MemOps::store64(&my_timing->reserved[0], total_expand_cycles);
                MemOps::store64(&my_timing->reserved[1], first_ready_cycle);
                MemOps::store64(&my_timing->reserved[2], last_ready_cycle);
            }
            return;
        }

        // Normal exit: if WEnd wasn't already fused with the final non-empty slot
        // (e.g. pool_size == 1, L == 0, or last slot was a skipped empty expert),
        // wake sleeping workers and publish WEnd now.
        const bool w_end_already_published = (pool_size > 1u && sent_finish);
        if (!w_end_already_published) {
            if (pool_size > 1u) {
                broadcast_coordinator_cmd<MemOps>(coord, step_seq, kCmdFinish, 0u, 0u, 0u, 0u, 0u);
            }
            if (MemOps::load32(local_stop_sig) != plan.epoch &&
                !forward_worker_errors<MemOps>(plan, pool_size)) {
                auto* w_end_sig = signal_ptr(plan.workspace_base, plan.w_end, 0u);
                MemOps::barrier_ddr();
                MemOps::store32(w_end_sig, plan.epoch);
                MemOps::barrier_ddr();
            } else if (pool_size > 1u) {
                broadcast_coordinator_cmd<MemOps>(coord, step_seq, kCmdAbort, 0u, 0u, 0u, 0u, plan.epoch);
            }
        }

        expander.finish();
        flush_w_trace();
        if (my_timing != nullptr) {
            MemOps::store64(&my_timing->end_cycle, MemOps::now_cycle());
            MemOps::store64(&my_timing->expanded_bytes, total_expanded_bytes);
            MemOps::store64(&my_timing->k32_strips, total_k32_strips);
            MemOps::store64(&my_timing->reserved[0], total_expand_cycles);
            MemOps::store64(&my_timing->reserved[1], first_ready_cycle);
            MemOps::store64(&my_timing->reserved[2], last_ready_cycle);
        }
        return;
    }

    // Non-coordinator worker (local_id in [1, pool_size))
    const bool simt_barrier = (plan.reserved & 16777216u) != 0u;
    uint32_t last_step = 0u;
    uint32_t expand_seq = 0u;
    uint32_t idle_spin = 0u;
    uint64_t wait_cmd_t0 = 0u;
    while (!failed) {
        const uint32_t cur_step = MemOps::load32(&coord->step_seq);
        if (cur_step == last_step) {
            if (my_wt != nullptr && wait_cmd_t0 == 0u) {
                wait_cmd_t0 = MemOps::now_cycle();
            }
            if (worker_should_stop()) {
                failed = true;
                break;
            }
            if ((idle_spin & 15u) == 0u && timed_out()) {
                record_worker_error<MemOps>(
                    plan, pool_size, local_id, ErrorCode::kWaitTimeout, ObjectKind::kNone,
                    local_id, last_step + 1u, cur_step
                );
                failed = true;
                break;
            }
            ++idle_spin;
            if (idle_spin > 32u) MemOps::backoff(16u);
            continue;
        }
        if (my_wt != nullptr && wait_cmd_t0 != 0u) {
            const uint64_t wc_t1 = MemOps::now_cycle();
            if (wc_t1 >= wait_cmd_t0 + 200u) {
                record_w_trace(wait_cmd_t0, wc_t1, WeightsTraceKind::kWaitCmd, 0u, 0u, 0u);
            }
            wait_cmd_t0 = 0u;
        }
        idle_spin = 0u;
        MemOps::barrier_ddr();
        const uint32_t cmd = MemOps::load32(&coord->cmd_kind);
        last_step = cur_step;
        if (cmd == kCmdFinish) break;
        if (cmd != kCmdExpand && cmd != kCmdExpandAndFinish) {
            failed = true;
            break;
        }

        const uint32_t layer_idx = MemOps::load32(&coord->layer_idx);
        const uint32_t expert = MemOps::load32(&coord->expert);
        const uint32_t slot = MemOps::load32(&coord->slot);
        const uint32_t K = plan.layer_k(layer_idx);
        const K32Range range = effective_k32_range(K, expert, layer_idx);
        const uint64_t t_exp0 = (my_timing != nullptr || my_wt != nullptr) ? MemOps::now_cycle() : 0u;
        const bool ok = expander.expand_worker_slice(
            plan, layer_idx, expert, slot, range, worker_should_stop
        );
        if (range.count() > 0u) {
            expander.drain_writes();
            if (my_timing != nullptr || my_wt != nullptr) {
                const uint64_t t_exp1 = MemOps::now_cycle();
                total_expand_cycles += (t_exp1 >= t_exp0) ? (t_exp1 - t_exp0) : 0u;
                record_w_trace(t_exp0, t_exp1,
                               layer_idx == 0u ? WeightsTraceKind::kW1Expand : WeightsTraceKind::kW2Expand,
                               expert, slot, layer_idx);
            }
        }
        if (!ok) {
            failed = true;
            break;
        }

        const uint64_t strips = static_cast<uint64_t>(range.count()) * range.n_count(plan.layer_n_blocks(layer_idx));
        total_k32_strips += strips;
        total_expanded_bytes += strips * static_cast<uint64_t>(kBlockN) * kMxGroupSize;

        ++expand_seq;
        if (simt_barrier) {
            MemOps::barrier_ddr();
            MemOps::store32(&my_done->done_step, expand_seq);
        } else {
            MemOps::atomic_add32(barrier_count, 1u);
        }
        if (cmd == kCmdExpandAndFinish) break;
    }

    expander.finish();
    flush_w_trace();
    if (my_timing != nullptr) {
        MemOps::store64(&my_timing->end_cycle, MemOps::now_cycle());
        MemOps::store64(&my_timing->expanded_bytes, total_expanded_bytes);
        MemOps::store64(&my_timing->k32_strips, total_k32_strips);
        MemOps::store64(&my_timing->reserved[0], total_expand_cycles);
    }
    if (!failed) {
        MemOps::barrier_ddr();
        MemOps::store32(&my_done->exit_epoch, plan.epoch);
        MemOps::barrier_ddr();
    }
}

}  // namespace deep_gemm::megamoe_pooled::weights
