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

#include <deep_gemm/megamoe_pooled/weights/config.hpp>

#ifdef __CCE__
#include <simt_api/asc_simt.h>
#endif

namespace deep_gemm::megamoe_pooled::weights {

#ifdef __CCE__
// 1-warp SIMT atomic-free half-domain worker arrival check:
// replaces serial scalar asc_load_dev across half-domain W workers (and eliminates
// GM atomic_add contention under heavy HBM load, per A5 microbench F7).
__simt_vf__ __aicore__ __launch_bounds__(32) inline void vf_poll_w_half_done(
    __gm__ uint8_t* w_priv_base, uint64_t half_mask, uint32_t pool_size,
    uint32_t target_seq, __ubuf__ uint32_t* out_all_done
) {
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
    bool missing = false;
    for (uint32_t w = lane; w < pool_size && !missing; w += 32u) {
        if (((half_mask >> w) & 1ull) == 0ull) continue;
        auto* slot = reinterpret_cast<__gm__ uint32_t*>(
            w_priv_base + (1ull + static_cast<uint64_t>(w)) * kSignalStrideBytes);
        if (asc_ldcg(slot) < target_seq) missing = true;
    }
    const uint32_t miss_mask = asc_ballot(missing);
    if (lane == 0u) out_all_done[0] = (miss_mask == 0u) ? 1u : 0u;
}

// 1-warp SIMT parallel WFree credit counter:
// counts how many experts in [0 .. num_experts) have published WFree >= 1 in a single warp
// so L2 sliding-window pacing releases credit as soon as ANY expert finishes (never stalling
// on a single hot expert e-2 when a smaller expert already freed its L2 footprint).
__simt_vf__ __aicore__ __launch_bounds__(32) inline void vf_count_w_free(
    __gm__ uint32_t* w_free_base, uint32_t num_experts, __ubuf__ uint32_t* out_cnt
) {
    constexpr uint32_t kSigWords = static_cast<uint32_t>(kSignalStrideBytes / sizeof(uint32_t));
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
    uint32_t total = 0u;
    for (uint32_t base = 0u; base < num_experts; base += 32u) {
        const uint32_t e = base + lane;
        const bool freed = (e < num_experts) && (asc_ldcg(w_free_base + e * kSigWords) >= 1u);
        const uint32_t mask = asc_ballot(freed);
        total += static_cast<uint32_t>(__builtin_popcount(mask));
    }
    if (lane == 0u) out_cnt[0] = total;
}
#endif

template <typename MemOps>
__aicore__ inline uint32_t count_w_free_experts(
    const WeightsPlan& plan, uint32_t layer, uint32_t num_experts
) {
    const auto& free_reg = plan.layer_free_region(layer);
    if (num_experts == 0u || free_reg.bytes < static_cast<uint64_t>(num_experts) * kSignalStrideBytes) {
        return num_experts;
    }
#ifdef __CCE__
    if ASCEND_IS_AIV {
        auto* ub_out = reinterpret_cast<__ubuf__ uint32_t*>(0u);
        asc_vf_call<vf_count_w_free>(
            cce::dim3(32u),
            signal_ptr(plan.workspace_base, free_reg, 0u),
            num_experts, ub_out);
        asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID7);
        asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID7);
        asc_sync_data_barrier(DSB_UB);
        __asm__ __volatile__("" ::: "memory");
        return ub_out[0];
    }
#endif
    uint32_t cnt = 0u;
    for (uint32_t e = 0u; e < num_experts; ++e) {
        if (MemOps::load32(signal_ptr(plan.workspace_base, free_reg, e)) >= 1u) ++cnt;
    }
    return cnt;
}

template <typename MemOps>
__aicore__ inline bool half_workers_arrived(
    const WeightsPlan& plan, uint64_t half_mask, uint32_t pool_size, uint32_t target_seq
) {
#ifdef __CCE__
    if ASCEND_IS_AIV {
        auto* ub_out = reinterpret_cast<__ubuf__ uint32_t*>(0u);
        auto* priv_base = reinterpret_cast<__gm__ uint8_t*>(
            static_cast<uintptr_t>(plan.workspace_base + plan.w_private.offset));
        asc_vf_call<vf_poll_w_half_done>(cce::dim3(32u), priv_base, half_mask, pool_size, target_seq, ub_out);
        asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID7);
        asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID7);
        asc_sync_data_barrier(DSB_UB);
        __asm__ __volatile__("" ::: "memory");
        return ub_out[0] != 0u;
    }
#endif
    for (uint32_t w = 0u; w < pool_size; ++w) {
        if (((half_mask >> w) & 1ull) == 0ull) continue;
        auto* slot = worker_done_slot_ptr(plan.workspace_base, plan.w_private, w);
        if (MemOps::load32(&slot->done_step) < target_seq) return false;
    }
    return true;
}

template <typename MemOps>
__aicore__ inline uint32_t compute_dynamic_split_n(
    const WeightsPlan& plan, uint32_t layer_idx, uint32_t expert, uint32_t n_blocks,
    bool l2_elastic
) {
    if (n_blocks < 2u) return n_blocks;
    if (!l2_elastic) {
        return (n_blocks + 1u) / 2u;
    }
    // Parity-balanced base split: exact N/2 when even; alternates (N+1)/2 and N/2 across
    // experts/layers when odd (e.g. A_routed=9 -> e0:5/4, e1:4/5) so pairs balance 1:1.
    uint32_t base = ((n_blocks & 1u) != 0u && (((expert ^ layer_idx) & 1u) == 0u))
                        ? ((n_blocks + 1u) / 2u)
                        : (n_blocks / 2u);
    if (base == 0u) base = 1u;
    if (base >= n_blocks) base = n_blocks - 1u;

    // Closed-loop feedback from GMM's per-domain pending tile backlog (zero cross-half reads):
    // shift split_n by +-1 slice when one half-die accumulates >= 2 tiles more pending work.
    if (plan.g_private.bytes >= kGmmHeaderMinFeedbackBytes) {
        auto* p0_ptr = region_ptr<uint32_t>(plan.workspace_base, plan.g_private, kGmmHeaderPendingDom0Off);
        auto* p1_ptr = region_ptr<uint32_t>(plan.workspace_base, plan.g_private, kGmmHeaderPendingDom1Off);
        const uint32_t p0 = MemOps::load32(p0_ptr);
        const uint32_t p1 = MemOps::load32(p1_ptr);
        constexpr uint32_t kFeedbackThreshold = 2u;
        if (p0 > p1 + kFeedbackThreshold && base > 1u) {
            return base - 1u;
        }
        if (p1 > p0 + kFeedbackThreshold && base + 1u < n_blocks) {
            return base + 1u;
        }
    }
    return base;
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
    }
    return true;
}

template <typename MemOps, typename Expander>
__aicore__ inline void run_weights_worker(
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

    const bool l2_strict = (plan.reserved & kOptL2HalfStrictBit) != 0u;
    const bool l2_elastic = (plan.reserved & kOptL2HalfElasticBit) != 0u;
    const bool l2_window = (plan.reserved & kOptL2WindowSwigluHalfBit) != 0u;

    uint32_t dom0_workers = 0u;
    uint32_t dom1_workers = 0u;
    uint32_t dom_sub_id = 0u;
    uint32_t dom0_leader = kNone;
    uint32_t dom1_leader = kNone;
    uint64_t dom0_mask = 0ull;
    uint64_t dom1_mask = 0ull;
    const bool my_is_dom1 = ((plan.w_dom1_mask >> local_id) & 1ull) != 0ull;
    for (uint32_t i = 0u; i < pool_size; ++i) {
        const bool is_d1 = ((plan.w_dom1_mask >> i) & 1ull) != 0ull;
        if (is_d1) {
            if (dom1_leader == kNone) dom1_leader = i;
            if (i == local_id) dom_sub_id = dom1_workers;
            if (i < 64u) dom1_mask |= (1ull << i);
            ++dom1_workers;
        } else {
            if (dom0_leader == kNone) dom0_leader = i;
            if (i == local_id) dom_sub_id = dom0_workers;
            if (i < 64u) dom0_mask |= (1ull << i);
            ++dom0_workers;
        }
    }
    const bool dual_domain_w = (l2_strict || l2_elastic) && (dom0_workers > 0u) && (dom1_workers > 0u);
    const bool elastic_half_barrier = l2_elastic && dual_domain_w;
    const uint32_t my_dom = my_is_dom1 ? 1u : 0u;
    const uint64_t my_half_mask = my_is_dom1 ? dom1_mask : dom0_mask;
    const bool is_my_half_leader = (local_id == (my_is_dom1 ? dom1_leader : dom0_leader));

    auto effective_k32_range = [&](uint32_t K, uint32_t expert, uint32_t layer, uint32_t split_n_override) __aicore__ -> K32Range {
        const uint32_t n_blocks = plan.layer_n_blocks(layer);
        uint32_t n_begin = 0u;
        uint32_t n_end = n_blocks;
        uint32_t group_workers = pool_size;
        uint32_t group_id = local_id;
        if (dual_domain_w && n_blocks >= 2u) {
            const uint32_t split_n =
                (split_n_override > 0u && split_n_override < n_blocks)
                    ? split_n_override
                    : ((n_blocks + 1u) / 2u);
            n_begin = my_is_dom1 ? split_n : 0u;
            n_end = my_is_dom1 ? n_blocks : split_n;
            group_workers = my_is_dom1 ? dom1_workers : dom0_workers;
            group_id = dom_sub_id;
        }
        uint32_t eff_workers = group_workers;
        if (expert >= 2u && !l2_window) {
            if ((plan.reserved & 128u) != 0u && expert < 4u && group_workers >= 4u) {
                // Bit 7 (128): quarter-core pacing for W1[3], W2[2], W2[3] during Dispatch
                // peak; keep W1[2] (expert==2, layer==0) at half-core so it arrives early.
                eff_workers = (expert == 2u && layer == 0u) ? (group_workers / 2u) : (group_workers / 4u);
            } else if ((plan.reserved & 32u) != 0u && group_workers >= 2u) {
                // Bit 5 (32): half-core pacing for e>=2
                eff_workers = group_workers / 2u;
            }
        }
        if (group_id >= eff_workers) return K32Range{0u, 0u, n_begin, n_end};
        K32Range r = compute_k32_range(K, group_id, eff_workers);
        r.n_begin = n_begin;
        r.n_end = n_end;
        return r;
    };

    if (local_id == 0u) {
        const uint32_t L = plan.local_experts;
        const uint32_t total_slots = kWeightLayers * L;
        const bool alt_single = (plan.reserved & 16u) != 0u;
        const bool wait_dend_tail = (plan.reserved & 64u) != 0u && plan.d_end.bytes >= sizeof(uint32_t);
        bool d_end_observed = false;
        uint32_t step_seq = 0u;
        uint32_t expand_seq = 0u;
        uint32_t launched_experts[2] = {0u, 0u};
        bool sent_finish = false;
        uint32_t abort_scan = 0u;

        for (uint32_t idx = 0u; idx < total_slots && !failed; ++idx) {
            if (forward_worker_errors_fast<MemOps>(plan, pool_size, coord, abort_scan)) {
                failed = true;
                break;
            }

            uint32_t best_layer = 0u;
            uint32_t best_expert = 0u;
            if (alt_single) {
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
            const uint32_t best_slot = best_expert;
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

            // Optional E2-3 L2 sliding-window pacing (--gmm-opt bit 15 = 32768):
            // Credit-based window (K_win = 2 active experts per layer) via 1-warp SIMT WFree count:
            // releases credit as soon as ANY expert finishes instead of head-of-line blocking on e-2.
            if (l2_window && launched_experts[best_layer] >= 2u &&
                plan.layer_free_region(best_layer).bytes >= static_cast<uint64_t>(L) * kSignalStrideBytes) {
                const uint64_t wf_t0 = (my_wt != nullptr) ? MemOps::now_cycle() : 0u;
                uint32_t spin = 0u;
                while (launched_experts[best_layer] >= count_w_free_experts<MemOps>(plan, best_layer, best_expert) + 2u) {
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
                                best_layer * L + best_slot, launched_experts[best_layer], 0u
                            );
                            failed = true;
                            break;
                        }
                    }
                    ++spin;
                    MemOps::backoff(16u);
                }
                if (my_wt != nullptr && wf_t0 != 0u) {
                    const uint64_t wf_t1 = MemOps::now_cycle();
                    if (wf_t1 >= wf_t0 + 200u) {
                        record_w_trace(wf_t0, wf_t1, WeightsTraceKind::kWaitWFree,
                                       best_expert, best_slot, best_layer);
                    }
                }
                if (failed) break;
                MemOps::barrier_ddr();
            }
            ++launched_experts[best_layer];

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
            const uint32_t n_blocks_cur = plan.layer_n_blocks(best_layer);
            const uint32_t cur_split_n = dual_domain_w
                ? compute_dynamic_split_n<MemOps>(plan, best_layer, best_expert, n_blocks_cur, l2_elastic)
                : ((n_blocks_cur + 1u) / 2u);

            if (!skip_empty) {
                ++expand_seq;
                const uint32_t cmd = is_last_slot ? kCmdExpandAndFinish : kCmdExpand;
                if (pool_size > 1u) {
                    MemOps::store32(&coord->reserved[1], cur_split_n);
                    broadcast_coordinator_cmd<MemOps>(
                        coord, step_seq, cmd, best_layer, best_expert, best_slot, round, 0u
                    );
                    if (is_last_slot) sent_finish = true;
                } else {
                    ++step_seq;
                }

                const uint32_t K = plan.layer_k(best_layer);
                const K32Range range = effective_k32_range(K, best_expert, best_layer, cur_split_n);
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
                const uint64_t strips =
                    static_cast<uint64_t>(range.count()) * range.n_count(n_blocks_cur);
                total_k32_strips += strips;
                total_expanded_bytes += strips * static_cast<uint64_t>(kBlockN) * kMxGroupSize;

                if (elastic_half_barrier) {
                    // Atomic-free independent half-domain barrier:
                    // Each half publishes its own WReady_dom{0,1} via 1-warp SIMT arrival poll
                    // as soon as its 8 workers finish, immediately waking that half's 16 AICs.
                    MemOps::barrier_ddr();
                    MemOps::store32(&my_done->done_step, expand_seq);
                    const uint64_t t_bar0 = (my_wt != nullptr) ? MemOps::now_cycle() : 0u;
                    const auto& rreg = plan.layer_ready_region(best_layer);
                    if (is_my_half_leader) {
                        uint32_t spin = 0u;
                        while (!half_workers_arrived<MemOps>(plan, my_half_mask, pool_size, expand_seq)) {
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
                                        best_layer * L + best_slot, expand_seq, 0u
                                    );
                                    failed = true;
                                    break;
                                }
                            }
                            ++spin;
                        }
                        if (!failed) {
                            MemOps::store32(w_ready_word_ptr(plan.workspace_base, rreg, best_slot, kWReadyWordSplitPlus1),
                                            cur_split_n + 1u);
                            MemOps::barrier_ddr();
                            MemOps::store32(w_ready_word_ptr(plan.workspace_base, rreg, best_slot,
                                                             my_dom == 0u ? kWReadyWordDom0 : kWReadyWordDom1),
                                            round);
                        }
                    }
                    // Wait for peer half leader to publish its half-ready before advancing to next slot.
                    if (!failed) {
                        auto* peer_dom_sig = w_ready_word_ptr(
                            plan.workspace_base, rreg, best_slot,
                            my_dom == 0u ? kWReadyWordDom1 : kWReadyWordDom0);
                        uint32_t spin = 0u;
                        while (MemOps::load32(peer_dom_sig) != round) {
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
                                        best_layer * L + best_slot, round, MemOps::load32(peer_dom_sig)
                                    );
                                    failed = true;
                                    break;
                                }
                            }
                            ++spin;
                        }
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
                } else if (pool_size > 1u) {
                    // Legacy single-word atomic arrival barrier across all pool_size - 1 peer workers.
                    const uint64_t t_bar0 = (my_wt != nullptr) ? MemOps::now_cycle() : 0u;
                    const uint32_t target = expand_seq * (pool_size - 1u);
                    uint32_t spin = 0u;
                    while (MemOps::load32(barrier_count) != target) {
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
                                    best_layer * L + best_slot, target,
                                    MemOps::load32(barrier_count)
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

            const auto& rreg = plan.layer_ready_region(best_layer);
            auto* ready_sig = signal_ptr(plan.workspace_base, rreg, best_slot);
            const uint64_t t_pub0 = (my_wt != nullptr) ? MemOps::now_cycle() : 0u;
            if (skip_empty || !elastic_half_barrier) {
                MemOps::store32(w_ready_word_ptr(plan.workspace_base, rreg, best_slot, kWReadyWordSplitPlus1),
                                cur_split_n + 1u);
                MemOps::barrier_ddr();
                MemOps::store32(w_ready_word_ptr(plan.workspace_base, rreg, best_slot, kWReadyWordDom0), round);
                MemOps::store32(w_ready_word_ptr(plan.workspace_base, rreg, best_slot, kWReadyWordDom1), round);
            }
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
    uint32_t last_step = 0u;
    uint32_t peer_expand_seq = 0u;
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

        ++peer_expand_seq;
        const uint32_t layer_idx = MemOps::load32(&coord->layer_idx);
        const uint32_t expert = MemOps::load32(&coord->expert);
        const uint32_t slot = MemOps::load32(&coord->slot);
        const uint32_t cmd_round = MemOps::load32(&coord->round);
        const uint32_t cmd_split_n = MemOps::load32(&coord->reserved[1]);
        const uint32_t K = plan.layer_k(layer_idx);
        const uint32_t n_blocks_cur = plan.layer_n_blocks(layer_idx);
        const K32Range range = effective_k32_range(K, expert, layer_idx, cmd_split_n);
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

        const uint64_t strips = static_cast<uint64_t>(range.count()) * range.n_count(n_blocks_cur);
        total_k32_strips += strips;
        total_expanded_bytes += strips * static_cast<uint64_t>(kBlockN) * kMxGroupSize;

        if (elastic_half_barrier) {
            MemOps::barrier_ddr();
            MemOps::store32(&my_done->done_step, peer_expand_seq);
            if (is_my_half_leader) {
                uint32_t spin = 0u;
                while (!half_workers_arrived<MemOps>(plan, my_half_mask, pool_size, peer_expand_seq)) {
                    if (worker_should_stop()) {
                        failed = true;
                        break;
                    }
                    if ((spin & 63u) == 63u && timed_out()) {
                        record_worker_error<MemOps>(
                            plan, pool_size, local_id, ErrorCode::kWaitTimeout, ObjectKind::kWeightSlot,
                            layer_idx * plan.local_experts + slot, peer_expand_seq, 0u
                        );
                        failed = true;
                        break;
                    }
                    ++spin;
                }
                if (failed) break;
                const auto& rreg = plan.layer_ready_region(layer_idx);
                MemOps::store32(w_ready_word_ptr(plan.workspace_base, rreg, slot, kWReadyWordSplitPlus1),
                                cmd_split_n + 1u);
                MemOps::barrier_ddr();
                MemOps::store32(w_ready_word_ptr(plan.workspace_base, rreg, slot,
                                                 my_dom == 0u ? kWReadyWordDom0 : kWReadyWordDom1),
                                cmd_round);
                MemOps::barrier_ddr();
            }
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
