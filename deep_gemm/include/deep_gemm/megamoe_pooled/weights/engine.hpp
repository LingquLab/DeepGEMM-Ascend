#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// MegaMoE v2 Weights Pool (②): fixed 3+3 dual weight pool coordinator/worker engine.
//
// Protocol invariants (MM-001..MM-016, 651d025):
//   - Active pre-expansion in ascending local routed expert order e = 0 .. L-1:
//     slot = e % 3, round = 1 + e / 3, separately for W1Pool[3] and W2Pool[3].
//   - Slot priority: (expert_id ASC, layer_idx ASC), guaranteeing W1[e] precedes W2[e]
//     and earlier experts finish G2 promptly without starvation.
//   - Strict 1:1 lockstep with G for every expert (including empty ExpertBlockCount[e] == 0):
//     W waits WFree[slot] == round - 1 (for round > 1), skips expansion if already confirmed
//     count == 0, and always publishes WReady[slot] = round; G always observes WReady == round
//     before publishing WFree[slot] = round.
//   - K-dimension sharding at K32 granularity across all pool_size workers (GMM1: exact 320 rows
//     per core on 16 AIVs; GMM2: 160/128 rows per core on 16 AIVs).
//   - Single publisher (local_id == 0) publishes W1Ready/W2Ready, Error[kW]/Abort[kW]/LocalStop,
//     and WEnd = epoch after full worker barrier and MTE3 write drain.

#include <cstdint>

#include <deep_gemm/megamoe_pooled/weights/config.hpp>

namespace deep_gemm::megamoe_pooled::weights {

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

    if (local_id == 0u) {
        const uint32_t L = plan.local_experts;
        uint32_t next_expert[kWeightLayers][kWeightPoolSlots];
        for (uint32_t l = 0u; l < kWeightLayers; ++l) {
            for (uint32_t s = 0u; s < kWeightPoolSlots; ++s) {
                next_expert[l][s] = consumption_wave_expert(s, L);
            }
        }
        uint32_t step_seq = 0u;
        uint32_t expand_seq = 0u;
        bool sent_finish = false;
        uint64_t wait_free_t0 = 0u;
        uint32_t abort_scan = 0u;

        while (!failed) {
            if (forward_worker_errors_fast<MemOps>(plan, pool_size, coord, abort_scan)) {
                failed = true;
                break;
            }

            uint32_t remaining_slots = 0u;
            bool found_runnable = false;
            uint32_t best_layer = 0u;
            uint32_t best_slot = 0u;
            uint32_t best_expert = kNone;
            uint32_t blocked_obj_id = 0u;
            uint32_t blocked_expected = 0u;
            uint32_t blocked_observed = 0u;

            for (uint32_t l = 0u; l < kWeightLayers && !failed; ++l) {
                const auto& free_reg = plan.layer_free_region(l);
                for (uint32_t s = 0u; s < kWeightPoolSlots; ++s) {
                    const uint32_t e = next_expert[l][s];
                    if (e >= L) continue;
                    remaining_slots += 1u + (L - 1u - e) / kWeightPoolSlots;

                    const uint32_t round = weight_round(e);
                    if (round > 1u) {
                        const uint32_t prev_round = round - 1u;
                        const uint32_t free_val = MemOps::load32(signal_ptr(plan.workspace_base, free_reg, s));
                        if (free_val > prev_round) {
                            publish_weights_error<MemOps>(
                                plan, ErrorCode::kGenerationError, ObjectKind::kWeightSlot,
                                weight_slot_object_id(l, s), prev_round, free_val
                            );
                            failed = true;
                            break;
                        }
                        if (free_val < prev_round) {
                            if (blocked_expected == 0u) {
                                blocked_obj_id = weight_slot_object_id(l, s);
                                blocked_expected = prev_round;
                                blocked_observed = free_val;
                            }
                            continue;
                        }
                        MemOps::barrier_ddr();
                    }

                    // Priority: default (expert_id ASC, layer ASC); when plan.reserved bit 4 (16) is set,
                    // prioritize W1 (layer 0) ahead of W2 (layer 1) so W2 never starves next GMM1 wave.
                    const bool w1_first = (plan.reserved & 16u) != 0u;
                    const bool better = !found_runnable ||
                                        (w1_first ? (l < best_layer || (l == best_layer && e < best_expert))
                                                  : (e < best_expert || (e == best_expert && l < best_layer)));
                    if (better) {
                        found_runnable = true;
                        best_layer = l;
                        best_slot = s;
                        best_expert = e;
                    }
                }
            }

            if (failed || remaining_slots == 0u) break;

            if (!found_runnable) {
                if (my_wt != nullptr && wait_free_t0 == 0u) {
                    wait_free_t0 = MemOps::now_cycle();
                }
                if (timed_out()) {
                    publish_weights_error<MemOps>(
                        plan, ErrorCode::kWaitTimeout, ObjectKind::kWeightSlot,
                        blocked_obj_id, blocked_expected, blocked_observed
                    );
                    failed = true;
                    break;
                }
                MemOps::backoff(32u);
                continue;
            }
            if (my_wt != nullptr && wait_free_t0 != 0u) {
                const uint64_t wf_t1 = MemOps::now_cycle();
                if (wf_t1 >= wait_free_t0 + 200u) {
                    record_w_trace(wait_free_t0, wf_t1, WeightsTraceKind::kWaitWFree,
                                   best_expert, best_slot, best_layer);
                }
                wait_free_t0 = 0u;
            }

            const uint32_t round = weight_round(best_expert);
            const bool is_last_slot = (remaining_slots == 1u);

            // Coordinator samples ExpertBlockCount[e] once so all workers share one decision.
            uint32_t block_count = 0u;
            uint32_t obs_epoch = 0u;
            const auto probe = probe_expert_count_plan<MemOps>(plan, best_expert, block_count, obs_epoch);
            if (probe == ExpertCountProbe::kEpochError) {
                publish_weights_error<MemOps>(
                    plan, ErrorCode::kGenerationError, ObjectKind::kWeightSlot,
                    weight_slot_object_id(best_layer, best_slot), plan.epoch, obs_epoch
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
                const K32Range range = compute_k32_range(K, 0u, pool_size);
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
                const uint64_t strips = static_cast<uint64_t>(range.count()) * plan.layer_n_blocks(best_layer);
                total_k32_strips += strips;
                total_expanded_bytes += strips * static_cast<uint64_t>(kBlockN) * kMxGroupSize;

                // Single-word atomic arrival barrier across all pool_size - 1 peer workers.
                if (pool_size > 1u) {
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
                                    weight_slot_object_id(best_layer, best_slot), target,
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

            // Final abort check before publishing WReady[best_slot] = round (never forge Ready).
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

            auto* ready_sig = signal_ptr(plan.workspace_base, plan.layer_ready_region(best_layer), best_slot);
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

            next_expert[best_layer][best_slot] = best_expert + kWeightPoolSlots;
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
        const K32Range range = compute_k32_range(K, local_id, pool_size);
        const uint64_t t_exp0 = (my_timing != nullptr || my_wt != nullptr) ? MemOps::now_cycle() : 0u;
        const bool ok = expander.expand_worker_slice(
            plan, layer_idx, expert, slot, range, worker_should_stop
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
            break;
        }

        const uint64_t strips = static_cast<uint64_t>(range.count()) * plan.layer_n_blocks(layer_idx);
        total_k32_strips += strips;
        total_expanded_bytes += strips * static_cast<uint64_t>(kBlockN) * kMxGroupSize;

        MemOps::atomic_add32(barrier_count, 1u);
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
