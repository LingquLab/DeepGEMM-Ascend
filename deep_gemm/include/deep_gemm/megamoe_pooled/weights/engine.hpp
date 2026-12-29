#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// MegaMoE v2 Weights Pool (②): lock-free full-L upfront independent AIV task progression engine.
//
// Protocol invariants:
//   - Dedicated 1:1 slots per local routed expert e = 0 .. L-1 (slot = e, round = 1) for both
//     W1Pool[L] and W2Pool[L], completely decoupled from GMM consumption (zero WFree waits).
//   - Each AIV advances across all 2*L tasks independently without coordinator broadcasts or
//     per-slot global barriers, using per-task atomic arrival counters in WorkerDoneSlot while
//     worker 0 pumps W1Ready/W2Ready flags in strict task order once per task.
//   - Default slot order (2-expert pair wave):
//       W1[0], W1[1], W2[0], W2[1],  W1[2], W1[3], W2[2], W2[3], ... (odd tail: W1[L-1], W2[L-1]).
//     Optional runtime toggles via plan.reserved (from --gmm-opt):
//       * bit 4 (16): 1-by-1 alternating order (W1[0], W2[0], W1[1], W2[1], ...).
//       * bit 5 (32): half-core HBM pacing (pool_size / 2 active AIVs) for expert >= 2.
//       * bit 6 (64): wait for Dispatch DEnd before expanding tail pair expert >= 4 (no GMM coupling).
//   - Optional non-blocking empty skip when ExpertBlockCount[e] is already published as 0,
//     still publishing W1Ready[e] = 1 / W2Ready[e] = 1 so Pool G cleanly observes all L slots.
//   - K-dimension sharding at K32 granularity across active workers (GMM1: exact 320 rows
//     per core on 16 AIVs; GMM2: odd/even half-domain rotation gives exact 27 strips/core on L=6).
//   - Single publisher (local_id == 0) publishes W1Ready/W2Ready, Error[kW]/Abort[kW]/LocalStop,
//     and WEnd = epoch immediately after all 2*L tasks pass sharded stop checks and drain writes.

#include <cstdint>
#include <type_traits>
#include <utility>

#include <deep_gemm/megamoe_pooled/weights/config.hpp>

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
    MemOps::store32(&coord->stop_epoch, plan.epoch);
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
    } else if (pool_size > 1u &&
               2ull * static_cast<uint64_t>(plan.local_experts) > 32ull * static_cast<uint64_t>(pool_size)) {
        out_code = ErrorCode::kInsufficientCapacity;
        out_expected = 2u * plan.local_experts;
        out_observed = 32u * pool_size;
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
    if (!failed && fast_e0 && total_tasks > 0u) {
        uint32_t layer_idx = 0u, expert = 0u;
        decode_task(0u, layer_idx, expert);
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
                        plan, layer_idx, expert, expert, range, fast_should_stop
                    );
                    expander.drain_writes();
                    if (my_timing != nullptr || my_wt != nullptr) {
                        const uint64_t t_exp1 = MemOps::now_cycle();
                        total_expand_cycles += (t_exp1 >= t_exp0) ? (t_exp1 - t_exp0) : 0u;
                        record_w_trace(t_exp0, t_exp1,
                                       layer_idx == 0u ? WeightsTraceKind::kW1Expand : WeightsTraceKind::kW2Expand,
                                       expert, expert, layer_idx);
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

                const uint32_t n_begin = (n_blocks * s) / steps;
                const uint32_t n_end = (n_blocks * (s + 1u)) / steps;
                if (!skip_empty && range.count() > 0u && n_begin < n_end) {
                    const uint64_t t_exp0 = (my_timing != nullptr || my_wt != nullptr) ? MemOps::now_cycle() : 0u;
                    const bool ok = detail::call_expand_n_range(
                        expander, plan, layer_idx, expert, expert, n_begin, n_end, range, fast_should_stop
                    );
                    if (my_timing != nullptr || my_wt != nullptr) {
                        const uint64_t t_exp1 = MemOps::now_cycle();
                        total_expand_cycles += (t_exp1 >= t_exp0) ? (t_exp1 - t_exp0) : 0u;
                        record_w_trace(t_exp0, t_exp1,
                                       layer_idx == 0u ? WeightsTraceKind::kW1Expand : WeightsTraceKind::kW2Expand,
                                       expert, expert, layer_idx);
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

template <typename MemOps, typename Expander>
__aicore__ inline void run_weights_worker(
    const WeightsPlan& plan, uint32_t local_id, uint32_t pool_size, Expander& expander,
    __gm__ WeightsTraceBuffer* trace_buf = nullptr
) {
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
    auto* my_timing = worker_timing_slot_ptr(plan.workspace_base, plan.w_private, pool_size, local_id);
    auto* local_stop_sig = signal_ptr(plan.workspace_base, plan.local_stop, 0u);

    const uint32_t L = plan.local_experts;
    const uint32_t total_tasks = kWeightLayers * L;
    const bool alt_single = (plan.reserved & 16u) != 0u;
    const bool wait_dend_tail = (plan.reserved & 64u) != 0u && plan.d_end.bytes >= sizeof(uint32_t);

    uint64_t total_expanded_bytes = 0u;
    uint64_t total_k32_strips = 0u;
    uint64_t total_expand_cycles = 0u;
    uint64_t first_ready_cycle = 0u;
    uint64_t last_ready_cycle = 0u;
    uint32_t next_ready = 0u;
    uint32_t abort_scan = 0u;
    bool d_end_observed = false;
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

    auto check_task_stop = [&](uint32_t task) __aicore__ -> bool {
        if (MemOps::load32(&coord->stop_epoch) == plan.epoch) {
            return true;
        }
        if ((task & 3u) == 0u && MemOps::load32(local_stop_sig) == plan.epoch) {
            MemOps::store32(&coord->stop_epoch, plan.epoch);
            MemOps::barrier_ddr();
            return true;
        }
        return false;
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

    auto effective_k32_range = [&](uint32_t K, uint32_t expert, uint32_t layer) __aicore__ -> K32Range {
        uint32_t eff_workers = pool_size;
        if (expert >= 2u) {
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
        if (local_id >= eff_workers) return K32Range{0u, 0u};
        const bool reverse_even = (eff_workers == pool_size) && (((K / kMxGroupSize) % eff_workers) != 0u);
        const uint32_t shard_id = (reverse_even && ((expert & 1u) == 0u))
                                      ? (eff_workers - 1u - local_id)
                                      : local_id;
        return compute_k32_range(K, shard_id, eff_workers);
    };

    auto pump_ready = [&](uint32_t limit) __aicore__ {
        if (local_id != 0u || failed || next_ready >= limit) return;
        while (next_ready < limit) {
            if (pool_size > 1u) {
                auto* comp_sig = task_complete_slot_ptr(plan.workspace_base, plan.w_private, pool_size, next_ready);
                if (MemOps::load32(comp_sig) != pool_size) break;
            }
            if (MemOps::load32(&coord->stop_epoch) == plan.epoch) {
                if (MemOps::load32(&coord->reserved[0]) == plan.epoch) {
                    static_cast<void>(forward_worker_errors<MemOps>(plan, pool_size));
                }
                failed = true;
                return;
            }
            uint32_t rl = 0u, re = 0u;
            decode_task(next_ready, rl, re);
            auto* ready_sig = signal_ptr(plan.workspace_base, plan.layer_ready_region(rl), re);
            const uint64_t t_pub0 = (my_wt != nullptr) ? MemOps::now_cycle() : 0u;
            MemOps::barrier_ddr();
            MemOps::store32(ready_sig, 1u);
            if (my_wt != nullptr) {
                const uint64_t t_rdy = MemOps::now_cycle();
                if (first_ready_cycle == 0u) first_ready_cycle = t_rdy;
                last_ready_cycle = t_rdy;
                record_w_trace(t_pub0, t_rdy > t_pub0 ? t_rdy : (t_pub0 + 100u),
                               rl == 0u ? WeightsTraceKind::kW1ReadyPub : WeightsTraceKind::kW2ReadyPub,
                               re, re, rl);
            } else if (my_timing != nullptr && (first_ready_cycle == 0u || next_ready + 1u == total_tasks)) {
                const uint64_t t_rdy = MemOps::now_cycle();
                if (first_ready_cycle == 0u) first_ready_cycle = t_rdy;
                last_ready_cycle = t_rdy;
            }
            ++next_ready;
        }
    };

    for (uint32_t task = 0u; task < total_tasks && !failed; ++task) {
        if (check_task_stop(task)) {
            failed = true;
            break;
        }

        uint32_t layer_idx = 0u, expert = 0u;
        decode_task(task, layer_idx, expert);
        const uint32_t slot = expert;

        // Optional HBM-contention mitigation (--gmm-opt bit 6 = 64):
        // wait for Dispatch DEnd before expanding tail pair (e >= 4) so Pool W never collides
        // with Dispatch's peak RecvPayloadCopy window while remaining 100% decoupled from GMM.
        if (wait_dend_tail && !d_end_observed && expert >= 4u) {
            const uint64_t wd_t0 = (my_wt != nullptr) ? MemOps::now_cycle() : 0u;
            auto* d_end_sig = signal_ptr(plan.workspace_base, plan.d_end, 0u);
            uint32_t spin = 0u;
            while (MemOps::load32(d_end_sig) != plan.epoch) {
                if (MemOps::load32(&coord->stop_epoch) == plan.epoch ||
                    MemOps::load32(local_stop_sig) == plan.epoch) {
                    failed = true;
                    break;
                }
                if (local_id == 0u) {
                    pump_ready(task);
                    if (failed) break;
                }
                if ((spin & 15u) == 15u) {
                    if (local_id == 0u && forward_worker_errors_fast<MemOps>(plan, pool_size, coord, abort_scan)) {
                        failed = true;
                        break;
                    }
                    if (timed_out()) {
                        if (local_id == 0u) {
                            publish_weights_error<MemOps>(
                                plan, ErrorCode::kWaitTimeout, ObjectKind::kWeightSlot,
                                layer_idx * L + slot, plan.epoch, MemOps::load32(d_end_sig)
                            );
                        } else {
                            record_worker_error<MemOps>(
                                plan, pool_size, local_id, ErrorCode::kWaitTimeout, ObjectKind::kWeightSlot,
                                layer_idx * L + slot, plan.epoch, MemOps::load32(d_end_sig)
                            );
                        }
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
                                   expert, slot, layer_idx);
                }
            }
            if (failed) break;
            d_end_observed = true;
            MemOps::barrier_ddr();
        }

        bool skip_empty = false;
        if (expert < kMaxLocalExperts && expert_state[expert] != 0u) {
            skip_empty = (expert_state[expert] == 2u);
        } else {
            uint32_t block_count = 0u;
            uint32_t obs_epoch = 0u;
            const auto probe = probe_expert_count_plan<MemOps>(plan, expert, block_count, obs_epoch);
            if (probe == ExpertCountProbe::kEpochError) {
                if (local_id == 0u) {
                    publish_weights_error<MemOps>(
                        plan, ErrorCode::kGenerationError, ObjectKind::kWeightSlot,
                        layer_idx * L + slot, plan.epoch, obs_epoch
                    );
                    MemOps::store32(&coord->stop_epoch, plan.epoch);
                    MemOps::barrier_ddr();
                } else {
                    record_worker_error<MemOps>(
                        plan, pool_size, local_id, ErrorCode::kGenerationError, ObjectKind::kWeightSlot,
                        layer_idx * L + slot, plan.epoch, obs_epoch
                    );
                }
                failed = true;
                break;
            }
            if (probe == ExpertCountProbe::kReady) {
                skip_empty = (block_count == 0u);
                if (expert < kMaxLocalExperts) {
                    expert_state[expert] = skip_empty ? 2u : 1u;
                }
            }
        }

        if (!skip_empty) {
            const uint32_t K = plan.layer_k(layer_idx);
            const K32Range range = effective_k32_range(K, expert, layer_idx);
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
                if (!ok || failed) {
                    failed = true;
                    break;
                }
                const uint64_t strips = static_cast<uint64_t>(range.count()) * plan.layer_n_blocks(layer_idx);
                total_k32_strips += strips;
                total_expanded_bytes += strips * static_cast<uint64_t>(kBlockN) * kMxGroupSize;
            }
        }

        // Execute sharded stop check across all pools/ranks before incrementing the final arrival counter.
        if (task + 1u == total_tasks) {
            if (plan_any_stop_sharded<MemOps>(plan, local_id, pool_size)) {
                MemOps::store32(&coord->stop_epoch, plan.epoch);
                MemOps::barrier_ddr();
                failed = true;
                break;
            }
        }

        if (pool_size > 1u) {
            MemOps::atomic_add32(
                task_complete_slot_ptr(plan.workspace_base, plan.w_private, pool_size, task), 1u
            );
        }
        if (local_id == 0u) {
            pump_ready(task + 1u);
        }
    }

    expander.finish();

    if (local_id == 0u) {
        if (!failed) {
            if (total_tasks == 0u) {
                if (plan_any_stop<MemOps>(plan)) {
                    failed = true;
                }
            } else {
                pump_ready(total_tasks);
                if (next_ready < total_tasks && !failed) {
                    const uint64_t t_bar0 = (my_wt != nullptr) ? MemOps::now_cycle() : 0u;
                    uint32_t spin = 0u;
                    while (next_ready < total_tasks && !failed) {
                        pump_ready(total_tasks);
                        if (failed || next_ready >= total_tasks) break;
                        if (MemOps::load32(&coord->stop_epoch) == plan.epoch ||
                            MemOps::load32(local_stop_sig) == plan.epoch) {
                            failed = true;
                            break;
                        }
                        if (MemOps::load32(&coord->reserved[0]) == plan.epoch) {
                            static_cast<void>(forward_worker_errors<MemOps>(plan, pool_size));
                            failed = true;
                            break;
                        }
                        if ((spin & 63u) == 63u) {
                            if (forward_worker_errors_fast<MemOps>(plan, pool_size, coord, abort_scan)) {
                                failed = true;
                                break;
                            }
                            if (timed_out()) {
                                uint32_t tl = 0u, te = 0u;
                                decode_task(next_ready, tl, te);
                                auto* comp_sig = task_complete_slot_ptr(
                                    plan.workspace_base, plan.w_private, pool_size, next_ready
                                );
                                publish_weights_error<MemOps>(
                                    plan, ErrorCode::kWaitTimeout, ObjectKind::kWeightSlot,
                                    tl * L + te, pool_size, MemOps::load32(comp_sig)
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
                            uint32_t bl = 0u, be = 0u;
                            decode_task(total_tasks - 1u, bl, be);
                            record_w_trace(t_bar0, t_bar1, WeightsTraceKind::kBarrierWait, be, be, bl);
                        }
                    }
                }
            }
        }
        if (!failed) {
            if (MemOps::load32(local_stop_sig) == plan.epoch ||
                MemOps::load32(&coord->stop_epoch) == plan.epoch) {
                failed = true;
            } else if (MemOps::load32(&coord->reserved[0]) == plan.epoch) {
                static_cast<void>(forward_worker_errors<MemOps>(plan, pool_size));
                failed = true;
            } else {
                auto* w_end_sig = signal_ptr(plan.workspace_base, plan.w_end, 0u);
                MemOps::barrier_ddr();
                MemOps::store32(w_end_sig, plan.epoch);
                MemOps::barrier_ddr();
            }
        }
        if (failed) {
            if (MemOps::load32(&coord->reserved[0]) == plan.epoch) {
                static_cast<void>(forward_worker_errors<MemOps>(plan, pool_size));
            }
            MemOps::store32(&coord->stop_epoch, plan.epoch);
            MemOps::barrier_ddr();
        }
    }

    flush_w_trace();
    if (my_timing != nullptr) {
        MemOps::store64(&my_timing->begin_cycle, t_begin);
        MemOps::store64(&my_timing->end_cycle, MemOps::now_cycle());
        MemOps::store64(&my_timing->expanded_bytes, total_expanded_bytes);
        MemOps::store64(&my_timing->k32_strips, total_k32_strips);
        MemOps::store64(&my_timing->reserved[0], total_expand_cycles);
        if (local_id == 0u) {
            MemOps::store64(&my_timing->reserved[1], first_ready_cycle);
            MemOps::store64(&my_timing->reserved[2], last_ready_cycle);
        }
    }
}

}  // namespace deep_gemm::megamoe_pooled::weights
