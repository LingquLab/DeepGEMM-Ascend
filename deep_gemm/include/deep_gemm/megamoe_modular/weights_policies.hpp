#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// 模块化 Pool W（FP4 权重展开）编译期策略扩展：
//   1. kW1FirstFull    : 全核先展开全部本地 routed 专家的 W1[0..L-1]，再展开 W2[0..L-1]，
//                        消除小 BS 下 Pool G 苦等 W1[2..5] 的 110 us 空泡。
//   2. kExpertParallel : 将 pool_size 个 AIV 切分为 min(L, pool_size) 个专家独立微组，
//                        各专家微组并行展开 W1[e] -> W1Ready[e] -> W2[e] -> W2Ready[e]，
//                        完全消除 12 次跨专家全局屏障，所有专家 W1 从 t=0 并发起跑。
// 严格复用 weights::AivK32DoubleBufferExpander 与 common.hpp GM 信号协议。

#include <cstdint>

#include <deep_gemm/megamoe_modular/graph_spec.hpp>
#include <deep_gemm/megamoe_pooled/weights/weights.hpp>

#ifdef __CCE__
namespace deep_gemm::megamoe_modular {

namespace detail {

// 利用 w_private 尾部（原 worker_done 槽之后，或安全偏移）为专家并行微组提供每专家独立原子计数。
// w_private 布局（weights/config.hpp）：
//   slot 0: CoordinatorSlot (128 B)
//   slot 1: barrier_done_count (128 B)
//   slot 2..2+pool_size-1: worker_done[pool_size] (每核 128 B)
// 专家并行模式不使用 coordinator/worker_done，安全复用 slot 1 起的 128 B 隔离槽：
//   slot 1: global_done_experts (原子统计已完成 W1+W2 的专家数)
//   slot 2 + 2*e + layer: 每专家每层的局部微组到达计数（e < L <= 32 时仅占 1 + 2*L 个槽，
//   在 pool_size >= 6 且 L <= 6 时可直接放进 worker_done 空间内，零额外 workspace 扩容！）
__aicore__ inline __gm__ uint32_t* ep_global_done_ptr(const weights::WeightsPlan& plan) {
    return signal_ptr(plan.workspace_base, plan.w_private, 1u);
}

__aicore__ inline __gm__ uint32_t* ep_expert_layer_barrier_ptr(
    const weights::WeightsPlan& plan, uint32_t expert, uint32_t layer
) {
    return signal_ptr(plan.workspace_base, plan.w_private, 2u + 2u * expert + layer);
}

template <uint32_t kMaxChunkK32>
__aicore__ inline void run_weights_w1_first(
    const weights::WeightsPlan& plan, uint32_t local_id, uint32_t pool_size,
    __gm__ weights::WeightsTraceBuffer* trace_buf = nullptr
) {
    using namespace weights;
    AivK32DoubleBufferExpander<kMaxChunkK32> expander{};
    const uint64_t t_begin = DeviceMemOps::now_cycle();

    ErrorCode init_err = ErrorCode::kOk;
    uint32_t init_exp = 0u, init_obs = 0u;
    if (!validate_plan_on_device<DeviceMemOps>(plan, local_id, pool_size, init_err, init_exp, init_obs)) {
        if (local_id == 0u && plan.epoch != 0u && plan.workspace_base != 0u) {
            publish_weights_error<DeviceMemOps>(plan, init_err, ObjectKind::kNone, 0u, init_exp, init_obs);
        }
        return;
    }

    auto* coord = coordinator_slot_ptr(plan.workspace_base, plan.w_private);
    auto* barrier_count = barrier_done_count_ptr(plan.workspace_base, plan.w_private);
    auto* local_stop_sig = signal_ptr(plan.workspace_base, plan.local_stop, 0u);
    auto* my_timing = worker_timing_slot_ptr(plan.workspace_base, plan.w_private, pool_size, local_id);
    if (my_timing != nullptr) DeviceMemOps::store64(&my_timing->begin_cycle, t_begin);

    auto worker_should_stop = [&]() __aicore__ -> bool {
        return DeviceMemOps::load32(&coord->stop_epoch) == plan.epoch ||
               DeviceMemOps::load32(local_stop_sig) == plan.epoch;
    };

    const uint32_t L = plan.local_experts;
    const uint32_t total_slots = kWeightLayers * L;
    uint64_t total_expand_cycles = 0u;
    uint64_t total_expanded_bytes = 0u;
    uint64_t first_ready_cycle = 0u;
    uint64_t last_ready_cycle = 0u;
    bool failed = false;

    if (local_id == 0u) {
        uint32_t step_seq = 0u;
        uint32_t expand_seq = 0u;
        uint32_t abort_scan = 0u;
        bool sent_finish = false;

        for (uint32_t idx = 0u; idx < total_slots && !failed; ++idx) {
            if (forward_worker_errors_fast<DeviceMemOps>(plan, pool_size, coord, abort_scan)) {
                failed = true;
                break;
            }
            // 先全部 W1 (idx < L)，再全部 W2 (idx >= L)
            const uint32_t layer = (idx < L) ? 0u : 1u;
            const uint32_t expert = (idx < L) ? idx : (idx - L);
            const uint32_t slot = expert;
            const bool is_last = (idx + 1u == total_slots);

            uint32_t blk_cnt = 0u, obs_ep = 0u;
            const auto probe = probe_expert_count_plan<DeviceMemOps>(plan, expert, blk_cnt, obs_ep);
            if (probe == ExpertCountProbe::kEpochError) {
                publish_weights_error<DeviceMemOps>(plan, ErrorCode::kGenerationError,
                                                    ObjectKind::kWeightSlot, layer * L + slot, plan.epoch, obs_ep);
                failed = true;
                break;
            }
            const bool skip_empty = (probe == ExpertCountProbe::kReady && blk_cnt == 0u);
            if (!skip_empty) {
                ++expand_seq;
                const uint32_t cmd = is_last ? kCmdExpandAndFinish : kCmdExpand;
                if (pool_size > 1u) {
                    broadcast_coordinator_cmd<DeviceMemOps>(coord, step_seq, cmd, layer, expert, slot, 1u, 0u);
                    if (is_last) sent_finish = true;
                } else {
                    ++step_seq;
                }
                const uint32_t K = plan.layer_k(layer);
                const K32Range range = compute_k32_range(K, 0u, pool_size);
                const uint64_t t0 = DeviceMemOps::now_cycle();
                const bool ok = expander.expand_worker_slice(plan, layer, expert, slot, range, worker_should_stop);
                expander.drain_writes();
                total_expand_cycles += DeviceMemOps::now_cycle() - t0;
                if (!ok) { failed = true; break; }
                total_expanded_bytes += static_cast<uint64_t>(range.count()) * plan.layer_n_blocks(layer) * kBlockN * kMxGroupSize;

                if (pool_size > 1u) {
                    const uint32_t target = expand_seq * (pool_size - 1u);
                    uint32_t spin = 0u;
                    while (DeviceMemOps::load32(barrier_count) != target) {
                        if (DeviceMemOps::load32(local_stop_sig) == plan.epoch) { failed = true; break; }
                        if ((spin++ & 63u) == 63u && forward_worker_errors_fast<DeviceMemOps>(plan, pool_size, coord, abort_scan)) {
                            failed = true; break;
                        }
                    }
                    if (failed) break;
                    DeviceMemOps::barrier_ddr();
                }
            }

            if (DeviceMemOps::load32(local_stop_sig) == plan.epoch) { failed = true; break; }
            auto* ready_sig = signal_ptr(plan.workspace_base, plan.layer_ready_region(layer), slot);
            DeviceMemOps::barrier_ddr();
            DeviceMemOps::store32(ready_sig, 1u);
            const uint64_t tr = DeviceMemOps::now_cycle();
            if (first_ready_cycle == 0u) first_ready_cycle = tr;
            last_ready_cycle = tr;
            if (is_last && sent_finish) {
                DeviceMemOps::store32(signal_ptr(plan.workspace_base, plan.w_end, 0u), plan.epoch);
            }
            DeviceMemOps::barrier_ddr();
        }
        if (failed && pool_size > 1u) {
            broadcast_coordinator_cmd<DeviceMemOps>(coord, step_seq, kCmdAbort, 0u, 0u, 0u, 0u, plan.epoch);
        } else if (!failed && !(pool_size > 1u && sent_finish)) {
            if (pool_size > 1u) broadcast_coordinator_cmd<DeviceMemOps>(coord, step_seq, kCmdFinish, 0u, 0u, 0u, 0u, 0u);
            DeviceMemOps::barrier_ddr();
            DeviceMemOps::store32(signal_ptr(plan.workspace_base, plan.w_end, 0u), plan.epoch);
            DeviceMemOps::barrier_ddr();
        }
        expander.finish();
        if (my_timing != nullptr) {
            DeviceMemOps::store64(&my_timing->end_cycle, DeviceMemOps::now_cycle());
            DeviceMemOps::store64(&my_timing->expanded_bytes, total_expanded_bytes);
            DeviceMemOps::store64(&my_timing->reserved[0], total_expand_cycles);
            DeviceMemOps::store64(&my_timing->reserved[1], first_ready_cycle);
            DeviceMemOps::store64(&my_timing->reserved[2], last_ready_cycle);
        }
        (void)trace_buf;
        return;
    }

    uint32_t last_step = 0u;
    while (!failed) {
        const uint32_t cur_step = DeviceMemOps::load32(&coord->step_seq);
        if (cur_step == last_step) {
            if (worker_should_stop()) { failed = true; break; }
            DeviceMemOps::backoff(16u);
            continue;
        }
        DeviceMemOps::barrier_ddr();
        const uint32_t cmd = DeviceMemOps::load32(&coord->cmd_kind);
        last_step = cur_step;
        if (cmd == kCmdFinish) break;
        if (cmd != kCmdExpand && cmd != kCmdExpandAndFinish) { failed = true; break; }
        const uint32_t layer = DeviceMemOps::load32(&coord->layer_idx);
        const uint32_t expert = DeviceMemOps::load32(&coord->expert);
        const uint32_t slot = DeviceMemOps::load32(&coord->slot);
        const K32Range range = compute_k32_range(plan.layer_k(layer), local_id, pool_size);
        const uint64_t t0 = DeviceMemOps::now_cycle();
        const bool ok = expander.expand_worker_slice(plan, layer, expert, slot, range, worker_should_stop);
        if (range.count() > 0u) {
            expander.drain_writes();
            total_expand_cycles += DeviceMemOps::now_cycle() - t0;
        }
        if (!ok) { failed = true; break; }
        total_expanded_bytes += static_cast<uint64_t>(range.count()) * plan.layer_n_blocks(layer) * kBlockN * kMxGroupSize;
        DeviceMemOps::atomic_add32(barrier_count, 1u);
        if (cmd == kCmdExpandAndFinish) break;
    }
    expander.finish();
    if (my_timing != nullptr) {
        DeviceMemOps::store64(&my_timing->end_cycle, DeviceMemOps::now_cycle());
        DeviceMemOps::store64(&my_timing->expanded_bytes, total_expanded_bytes);
        DeviceMemOps::store64(&my_timing->reserved[0], total_expand_cycles);
    }
}

// 无跨专家屏障的专家并行微组策略（kExpertParallel）：
// 当 pool_size >= L 且 w_private 容量足够（2 + 2*L <= 2 + pool_size）时：
//   - 将 pool_size 核均分为 L 个独立微组，组 e 独立并行展开 W1[e] -> W1Ready[e] -> W2[e] -> W2Ready[e]；
//   - 每组仅需 1 次极小扇入（2..4 核）原子到达即发布对应专家就绪，完全消除 12 轮全池屏障；
//   - 若 L > pool_size 或 w_private 槽位不足，自动安全回退到 run_weights_w1_first。
template <uint32_t kMaxChunkK32>
__aicore__ inline void run_weights_expert_parallel(
    const weights::WeightsPlan& plan, uint32_t local_id, uint32_t pool_size,
    __gm__ weights::WeightsTraceBuffer* trace_buf = nullptr
) {
    using namespace weights;
    const uint32_t L = plan.local_experts;
    const uint64_t need_ep_slots = 2u + 2u * static_cast<uint64_t>(L);
    if (L == 0u || pool_size < L || plan.w_private.bytes < need_ep_slots * kSignalStrideBytes) {
        run_weights_w1_first<kMaxChunkK32>(plan, local_id, pool_size, trace_buf);
        return;
    }

    AivK32DoubleBufferExpander<kMaxChunkK32> expander{};
    const uint64_t t_begin = DeviceMemOps::now_cycle();
    auto* local_stop_sig = signal_ptr(plan.workspace_base, plan.local_stop, 0u);
    auto* my_timing = worker_timing_slot_ptr(plan.workspace_base, plan.w_private, pool_size, local_id);
    // 注意：当启用 timing 时，w_private 布局末尾是 timing 槽，仅在非冲突区间写 timing
    const bool safe_timing = (my_timing != nullptr) && (2u * L <= pool_size);
    if (safe_timing) DeviceMemOps::store64(&my_timing->begin_cycle, t_begin);

    // 均分 pool_size 核到 L 个专家组（保证前 rem 个专家多 1 核，零闲置）
    const uint32_t base_g = pool_size / L;
    const uint32_t rem = pool_size % L;
    const uint32_t split = rem * (base_g + 1u);
    uint32_t my_e = 0u, g_lid = 0u, g_sz = 1u;
    if (local_id < split) {
        g_sz = base_g + 1u;
        my_e = local_id / g_sz;
        g_lid = local_id % g_sz;
    } else {
        const uint32_t off = local_id - split;
        g_sz = base_g;
        my_e = rem + off / g_sz;
        g_lid = off % g_sz;
    }

    auto should_stop = [&]() __aicore__ -> bool {
        return DeviceMemOps::load32(local_stop_sig) == plan.epoch;
    };

    uint64_t total_expand_cycles = 0u;
    uint64_t total_expanded_bytes = 0u;
    uint64_t first_ready_cycle = 0u;
    uint64_t last_ready_cycle = 0u;
    bool failed = false;

    for (uint32_t layer = 0u; layer < kWeightLayers && !failed; ++layer) {
        const K32Range range = compute_k32_range(plan.layer_k(layer), g_lid, g_sz);
        const uint64_t t0 = DeviceMemOps::now_cycle();
        const bool ok = expander.expand_worker_slice(plan, layer, my_e, my_e, range, should_stop);
        if (range.count() > 0u) {
            expander.drain_writes();
            total_expand_cycles += DeviceMemOps::now_cycle() - t0;
            total_expanded_bytes += static_cast<uint64_t>(range.count()) * plan.layer_n_blocks(layer) * kBlockN * kMxGroupSize;
        }
        if (!ok || should_stop()) {
            failed = true;
            break;
        }
        // 微组内极小扇入原子到达：最后一个完成的组员直接发布 W{1,2}Ready[my_e] = 1
        auto* grp_bar = ep_expert_layer_barrier_ptr(plan, my_e, layer);
        const uint32_t prev = (g_sz > 1u) ? DeviceMemOps::atomic_add32(grp_bar, 1u) : 0u;
        if (prev + 1u == g_sz) {
            DeviceMemOps::barrier_ddr();
            DeviceMemOps::store32(signal_ptr(plan.workspace_base, plan.layer_ready_region(layer), my_e), 1u);
            const uint64_t tr = DeviceMemOps::now_cycle();
            if (first_ready_cycle == 0u) first_ready_cycle = tr;
            last_ready_cycle = tr;
            // 若为本专家 W2，累加全局完成专家数；最后一个专家直接发布 WEnd
            if (layer == 1u) {
                const uint32_t done_prev = DeviceMemOps::atomic_add32(ep_global_done_ptr(plan), 1u);
                if (done_prev + 1u == L) {
                    DeviceMemOps::barrier_ddr();
                    DeviceMemOps::store32(signal_ptr(plan.workspace_base, plan.w_end, 0u), plan.epoch);
                }
            }
            DeviceMemOps::barrier_ddr();
        }
    }

    expander.finish();
    if (safe_timing) {
        DeviceMemOps::store64(&my_timing->end_cycle, DeviceMemOps::now_cycle());
        DeviceMemOps::store64(&my_timing->expanded_bytes, total_expanded_bytes);
        DeviceMemOps::store64(&my_timing->reserved[0], total_expand_cycles);
        DeviceMemOps::store64(&my_timing->reserved[1], first_ready_cycle);
        DeviceMemOps::store64(&my_timing->reserved[2], last_ready_cycle);
    }
    (void)trace_buf;
}

}  // namespace detail

template <WeightsScheduleMode kMode, uint32_t kMaxChunkK32 = weights::kDefaultMaxChunkK32>
__aicore__ inline void run_modular_weights_pool(
    const RunConfig& run, uint32_t local_id, uint32_t pool_size,
    __gm__ weights::WeightsTraceBuffer* trace_buf = nullptr
) {
    weights::WeightsPlan plan{};
    weights::load_weights_plan(run, plan);
    if constexpr (kMode == WeightsScheduleMode::kPairWaveFull) {
        // 强制清除 EP64 限速与交替位，确保全核 2-expert pair wave
        plan.reserved &= ~(16u | 32u | 64u | 128u);
        weights::run_weights_pool_with_plan<kMaxChunkK32>(plan, local_id, pool_size, trace_buf);
    } else if constexpr (kMode == WeightsScheduleMode::kPairWavePacedEp64) {
        weights::run_weights_pool_with_plan<kMaxChunkK32>(plan, local_id, pool_size, trace_buf);
    } else if constexpr (kMode == WeightsScheduleMode::kAlt1x1Full) {
        plan.reserved = (plan.reserved & ~(32u | 64u | 128u)) | 16u;
        weights::run_weights_pool_with_plan<kMaxChunkK32>(plan, local_id, pool_size, trace_buf);
    } else if constexpr (kMode == WeightsScheduleMode::kW1FirstFull) {
        detail::run_weights_w1_first<kMaxChunkK32>(plan, local_id, pool_size, trace_buf);
    } else if constexpr (kMode == WeightsScheduleMode::kExpertParallel) {
        detail::run_weights_expert_parallel<kMaxChunkK32>(plan, local_id, pool_size, trace_buf);
    }
}

}  // namespace deep_gemm::megamoe_modular
#endif
