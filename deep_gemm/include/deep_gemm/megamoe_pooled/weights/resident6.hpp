#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// MegaMoE v2 Weights Pool (②): lock-free resident6 independent AIV progression engine.
//
// Activated opt-in via RunConfig::reserved bit 16 (kOptWResident6Bit = 65536u).
// Each AIV advances across all 2*L tasks independently without coordinator broadcasts or
// per-slot global barriers, using per-task 128 B atomic arrival counters while worker 0
// pumps W1Ready/W2Ready flags in strict task order (including inside N-block loops via
// Expander hook when supported).

#include <cstdint>

#include <deep_gemm/megamoe_pooled/weights/engine.hpp>

namespace deep_gemm::megamoe_pooled::weights {

struct NoopExpandHook {
    __aicore__ inline void operator()() const {}
};

// Plain C++17 SFINAE trait (avoid C++20 requires for bisheng -U__cpp_concepts).
template <typename T, typename = void>
struct ExpanderHasHook {
    static constexpr bool value = false;
};

template <typename T>
struct ExpanderHasHook<T, decltype((void)T::kSupportsExpandHook)> {
    static constexpr bool value = T::kSupportsExpandHook;
};

__aicore__ inline __gm__ WorkerErrorSlot* r6_error_slot_ptr(
    uint64_t ws_base, const RegionEntry& w_priv, uint32_t worker_id
) {
    return region_ptr<WorkerErrorSlot>(
        ws_base, w_priv, (1ull + static_cast<uint64_t>(worker_id)) * kSignalStrideBytes
    );
}

__aicore__ inline __gm__ uint32_t* r6_complete_slot_ptr(
    uint64_t ws_base, const RegionEntry& w_priv, uint32_t pool_size, uint32_t task
) {
    return &region_ptr<SignalSlot>(
        ws_base, w_priv,
        (1ull + static_cast<uint64_t>(pool_size) + static_cast<uint64_t>(task)) * kSignalStrideBytes
    )->value;
}

__aicore__ inline __gm__ WorkerTimingSlot* r6_timing_slot_ptr(
    uint64_t ws_base, const RegionEntry& w_priv,
    uint32_t pool_size, uint32_t local_experts, uint32_t worker_id
) {
    if (w_priv.bytes < resident6_w_private_bytes(pool_size, local_experts, true)) return nullptr;
    return region_ptr<WorkerTimingSlot>(
        ws_base, w_priv,
        w_timing_slot_offset_for_opt(pool_size, local_experts, kOptWResident6Bit) +
            static_cast<uint64_t>(worker_id) * kSignalStrideBytes
    );
}

template <typename MemOps>
__aicore__ inline void r6_record_worker_error(
    const WeightsPlan& plan, uint32_t worker_id,
    ErrorCode code, ObjectKind obj_kind, uint32_t obj_id, uint32_t expected, uint32_t observed
) {
    auto* slot = r6_error_slot_ptr(plan.workspace_base, plan.w_private, worker_id);
    if (MemOps::load32(&slot->err_epoch) == plan.epoch) return;
    MemOps::store32(&slot->code, static_cast<uint32_t>(code));
    MemOps::store32(&slot->object_kind, static_cast<uint32_t>(obj_kind));
    MemOps::store32(&slot->object_id, obj_id);
    MemOps::store32(&slot->expected, expected);
    MemOps::store32(&slot->observed, observed);
    MemOps::barrier_ddr();
    MemOps::store32(&slot->err_epoch, plan.epoch);
    auto* coord = coordinator_slot_ptr(plan.workspace_base, plan.w_private);
    MemOps::store32(&coord->reserved[0], plan.epoch);
    MemOps::barrier_ddr();
}

template <typename MemOps>
__aicore__ inline bool r6_forward_worker_errors(const WeightsPlan& plan, uint32_t pool_size) {
    if (plan_any_stop<MemOps>(plan)) return true;
    auto* coord = coordinator_slot_ptr(plan.workspace_base, plan.w_private);
    if (MemOps::load32(&coord->reserved[0]) != plan.epoch) return false;
    for (uint32_t i = 0u; i < pool_size; ++i) {
        auto* slot = r6_error_slot_ptr(plan.workspace_base, plan.w_private, i);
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
__aicore__ inline bool r6_forward_worker_errors_fast(
    const WeightsPlan& plan, uint32_t pool_size,
    __gm__ CoordinatorSlot* coord, uint32_t& abort_scan, uint32_t stride = 2u
) {
    if (plan_any_stop_incremental<MemOps>(plan, abort_scan, stride)) return true;
    if (MemOps::load32(&coord->reserved[0]) != plan.epoch) return false;
    return r6_forward_worker_errors<MemOps>(plan, pool_size);
}

template <typename MemOps>
__aicore__ inline bool validate_r6_plan_on_device(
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
    const uint64_t need_priv = resident6_w_private_bytes(pool_size, plan.local_experts, false);
    if (plan.w_private.bytes < need_priv) {
        out_code = ErrorCode::kInsufficientCapacity;
        out_expected = static_cast<uint32_t>(need_priv);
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
__aicore__ inline void run_weights_worker_resident6(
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
    if (!validate_r6_plan_on_device<MemOps>(plan, local_id, pool_size, init_err, init_exp, init_obs)) {
        if (plan.epoch != 0u && plan.workspace_base != 0u) {
            if (local_id == 0u) {
                publish_weights_error<MemOps>(plan, init_err, ObjectKind::kNone, 0u, init_exp, init_obs);
            } else if (pool_size > 0u && pool_size <= kMaxAIVCores && local_id < pool_size &&
                       plan.w_private.bytes >= resident6_w_private_bytes(pool_size, plan.local_experts, false)) {
                r6_record_worker_error<MemOps>(plan, local_id, init_err, ObjectKind::kNone, 0u, init_exp, init_obs);
            }
        }
        return;
    }

    const uint32_t L = plan.local_experts;
    const uint32_t total_tasks = kWeightLayers * L;
    const bool alt_single = (plan.reserved & 16u) != 0u;
    const bool wait_dend_tail = (plan.reserved & 64u) != 0u && plan.d_end.bytes >= sizeof(uint32_t);
    auto* coord = coordinator_slot_ptr(plan.workspace_base, plan.w_private);
    auto* my_timing = r6_timing_slot_ptr(plan.workspace_base, plan.w_private, pool_size, L, local_id);
    auto* local_stop_sig = signal_ptr(plan.workspace_base, plan.local_stop, 0u);
    if (my_timing != nullptr) {
        MemOps::store64(&my_timing->begin_cycle, t_begin);
    }

    uint64_t total_expanded_bytes = 0u;
    uint64_t total_k32_strips = 0u;
    uint64_t total_expand_cycles = 0u;
    uint64_t first_ready_cycle = 0u;
    uint64_t last_ready_cycle = 0u;
    uint32_t next_ready = 0u;
    uint32_t abort_scan = 0u;
    bool d_end_observed = false;
    bool failed = false;

    auto timed_out = [&]() __aicore__ -> bool {
        return plan.timeout_cycles != 0u && (MemOps::now_cycle() - t_begin) > plan.timeout_cycles;
    };

    auto worker_should_stop = [&]() __aicore__ -> bool {
        return MemOps::load32(&coord->stop_epoch) == plan.epoch ||
               MemOps::load32(local_stop_sig) == plan.epoch;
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
        if ((plan.reserved & 16384u) != 0u && pool_size >= 4u) {
            eff_workers = (layer == 0u && expert <= 2u) ? (pool_size / 2u) : (pool_size / 4u);
        } else if (expert >= 2u) {
            if ((plan.reserved & 128u) != 0u && expert < 4u && pool_size >= 4u) {
                eff_workers = (expert == 2u && layer == 0u) ? (pool_size / 2u) : (pool_size / 4u);
            } else if ((plan.reserved & 32u) != 0u && pool_size >= 2u) {
                eff_workers = pool_size / 2u;
            }
        }
        return (local_id < eff_workers) ? compute_k32_range(K, local_id, eff_workers) : K32Range{0u, 0u};
    };

    auto pump_ready = [&](uint32_t limit) __aicore__ {
        if (local_id != 0u || failed || next_ready >= limit) return;
        bool published_any = false;
        while (next_ready < limit) {
            auto* comp_sig = r6_complete_slot_ptr(plan.workspace_base, plan.w_private, pool_size, next_ready);
            if (MemOps::load32(comp_sig) != pool_size) break;
            if (MemOps::load32(local_stop_sig) == plan.epoch ||
                r6_forward_worker_errors_fast<MemOps>(plan, pool_size, coord, abort_scan, 1u)) {
                failed = true;
                return;
            }
            uint32_t rl = 0u, re = 0u;
            decode_task(next_ready, rl, re);
            auto* ready_sig = signal_ptr(plan.workspace_base, plan.layer_ready_region(rl), re);
            const uint64_t t_pub0 = (my_wt != nullptr) ? MemOps::now_cycle() : 0u;
            MemOps::barrier_ddr();
            MemOps::store32(ready_sig, 1u);
            if (my_timing != nullptr || my_wt != nullptr) {
                const uint64_t t_rdy = MemOps::now_cycle();
                if (first_ready_cycle == 0u) first_ready_cycle = t_rdy;
                last_ready_cycle = t_rdy;
                record_w_trace(t_pub0, t_rdy > t_pub0 ? t_rdy : (t_pub0 + 100u),
                               rl == 0u ? WeightsTraceKind::kW1ReadyPub : WeightsTraceKind::kW2ReadyPub,
                               re, re, rl);
            }
            ++next_ready;
            published_any = true;
        }
        if (published_any) {
            MemOps::barrier_ddr();
        }
    };

    for (uint32_t task = 0u; task < total_tasks && !failed; ++task) {
        if (worker_should_stop()) {
            failed = true;
            break;
        }

        uint32_t layer_idx = 0u, expert = 0u;
        decode_task(task, layer_idx, expert);
        const uint32_t slot = expert;

        if (wait_dend_tail && !d_end_observed && expert >= 4u) {
            const uint64_t wd_t0 = (my_wt != nullptr) ? MemOps::now_cycle() : 0u;
            auto* d_end_sig = signal_ptr(plan.workspace_base, plan.d_end, 0u);
            uint32_t spin = 0u;
            while (MemOps::load32(d_end_sig) != plan.epoch) {
                if (worker_should_stop()) {
                    failed = true;
                    break;
                }
                if (local_id == 0u) {
                    pump_ready(task);
                    if (failed) break;
                }
                if ((spin & 15u) == 15u) {
                    if (local_id == 0u && r6_forward_worker_errors_fast<MemOps>(plan, pool_size, coord, abort_scan)) {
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
                            r6_record_worker_error<MemOps>(
                                plan, local_id, ErrorCode::kWaitTimeout, ObjectKind::kWeightSlot,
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

        uint32_t block_count = 0u;
        uint32_t obs_epoch = 0u;
        const auto probe = probe_expert_count_plan<MemOps>(plan, expert, block_count, obs_epoch);
        if (probe == ExpertCountProbe::kEpochError) {
            if (local_id == 0u) {
                publish_weights_error<MemOps>(
                    plan, ErrorCode::kGenerationError, ObjectKind::kWeightSlot,
                    layer_idx * L + slot, plan.epoch, obs_epoch
                );
            } else {
                r6_record_worker_error<MemOps>(
                    plan, local_id, ErrorCode::kGenerationError, ObjectKind::kWeightSlot,
                    layer_idx * L + slot, plan.epoch, obs_epoch
                );
            }
            failed = true;
            break;
        }
        const bool skip_empty = (probe == ExpertCountProbe::kReady && block_count == 0u);

        if (!skip_empty) {
            const uint32_t K = plan.layer_k(layer_idx);
            const K32Range range = effective_k32_range(K, expert, layer_idx);
            if (range.count() > 0u) {
                const uint64_t t_exp0 = (my_timing != nullptr || my_wt != nullptr) ? MemOps::now_cycle() : 0u;
                bool ok = false;
                if constexpr (ExpanderHasHook<Expander>::value) {
                    if (local_id == 0u && next_ready < task) {
                        auto pump_pending = [&]() __aicore__ {
                            if (next_ready < task) pump_ready(task);
                        };
                        ok = expander.template expand_worker_slice<true>(
                            plan, layer_idx, expert, slot, range, worker_should_stop, pump_pending
                        );
                    } else {
                        ok = expander.template expand_worker_slice<false>(
                            plan, layer_idx, expert, slot, range, worker_should_stop, NoopExpandHook{}
                        );
                    }
                } else {
                    ok = expander.expand_worker_slice(plan, layer_idx, expert, slot, range, worker_should_stop);
                }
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

        // Unconditionally signal arrival on this task's dedicated 128 B counter and advance immediately.
        auto* comp_sig = r6_complete_slot_ptr(plan.workspace_base, plan.w_private, pool_size, task);
        MemOps::atomic_add32(comp_sig, 1u);
        if (local_id == 0u) {
            pump_ready(task + 1u);
        }
    }

    expander.finish();

    if (local_id == 0u) {
        if (!failed) {
            pump_ready(total_tasks);
            if (next_ready < total_tasks && !failed) {
                const uint64_t t_bar0 = (my_wt != nullptr) ? MemOps::now_cycle() : 0u;
                uint32_t spin = 0u;
                while (next_ready < total_tasks && !failed) {
                    pump_ready(total_tasks);
                    if (failed || next_ready >= total_tasks) break;
                    if (MemOps::load32(local_stop_sig) == plan.epoch) {
                        failed = true;
                        break;
                    }
                    if ((spin & 63u) == 63u) {
                        if (r6_forward_worker_errors_fast<MemOps>(plan, pool_size, coord, abort_scan)) {
                            failed = true;
                            break;
                        }
                        if (timed_out()) {
                            uint32_t tl = 0u, te = 0u;
                            decode_task(next_ready, tl, te);
                            auto* comp_sig = r6_complete_slot_ptr(plan.workspace_base, plan.w_private, pool_size, next_ready);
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
        if (!failed) {
            if (MemOps::load32(local_stop_sig) == plan.epoch ||
                r6_forward_worker_errors<MemOps>(plan, pool_size)) {
                failed = true;
            } else {
                auto* w_end_sig = signal_ptr(plan.workspace_base, plan.w_end, 0u);
                MemOps::barrier_ddr();
                MemOps::store32(w_end_sig, plan.epoch);
                MemOps::barrier_ddr();
            }
        }
        if (failed) {
            MemOps::store32(&coord->stop_epoch, plan.epoch);
            MemOps::barrier_ddr();
        }
    }

    flush_w_trace();
    if (my_timing != nullptr) {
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
