#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// 模块化 MegaMoE 静态图顶层编排器：
// 支持两类图描述范式：
//   - GraphParadigm::kSpatial5Pool : 静态五池空间切分 + 可配 W->C 移交
//   - GraphParadigm::kPhaseHandoff : 通用时分复用阶段接力图（支持任意 world 规模下的
//     W->C、D->C、S->C 跨池核移交，打破原 split32 仅支持 64P 的硬限制）

#include <deep_gemm/ascend.hpp>
#include <deep_gemm/megamoe_pooled/common.hpp>
#include <deep_gemm/megamoe_pooled/dispatch/dispatch.hpp>
#include <deep_gemm/megamoe_pooled/weights/weights.hpp>
#include <deep_gemm/megamoe_pooled/gmm/gmm.hpp>
#include <deep_gemm/megamoe_pooled/swiglu/swiglu.hpp>
#include <deep_gemm/megamoe_pooled/combine/combine.hpp>
#include <deep_gemm/megamoe_modular/graph_spec.hpp>
#include <deep_gemm/megamoe_modular/weights_policies.hpp>

#ifdef __CCE__
namespace deep_gemm::megamoe_modular {

namespace detail {

template <HandoffTrigger kTrig>
__aicore__ inline void wait_handoff_milestone(const RunConfig& run, uint32_t total_c) {
    if constexpr (kTrig == HandoffTrigger::kNone) return;
    const uint32_t ep = run.epoch;
    const auto p = combine::private_layout(run.shape.num_block_slots, total_c, run.shape.num_ranks, run.flags);
    const uint64_t start = DeviceMemOps::now_cycle();
    uint32_t iter = 0u;
    for (;;) {
        if constexpr (kTrig == HandoffTrigger::kAfterWEnd) {
            if (DeviceMemOps::load32(signal_ptr(run.workspace_base, run.regions.w_end, 0u)) == ep) return;
        } else if constexpr (kTrig == HandoffTrigger::kAfterGEnd) {
            if (DeviceMemOps::load32(signal_ptr(run.workspace_base, run.regions.g_end, 0u)) == ep) return;
        } else if constexpr (kTrig == HandoffTrigger::kAfterSEnd) {
            if (DeviceMemOps::load32(signal_ptr(run.workspace_base, run.regions.s_end, 0u)) == ep) return;
        } else if constexpr (kTrig == HandoffTrigger::kAfterDEnd) {
            if (DeviceMemOps::load32(signal_ptr(run.workspace_base, run.regions.d_end, 0u)) == ep) return;
        }
        if ((iter++ & 15u) == 0u) {
            if (DeviceMemOps::load32(signal_ptr(run.workspace_base, run.regions.g_end, 0u)) == ep ||
                DeviceMemOps::load32(signal_ptr(run.workspace_base, run.regions.c_end, 0u)) == ep ||
                DeviceMemOps::load32(signal_ptr(run.workspace_base, run.regions.local_stop, 0u)) == ep ||
                DeviceMemOps::load32(signal_ptr(run.workspace_base, run.regions.c_private_progress, p.pool_stop)) == ep) {
                return;
            }
            for (uint32_t k = 0u; k < kNumPools; ++k) {
                if (DeviceMemOps::load32(signal_ptr(run.workspace_base, run.regions.abort_slots, k)) == ep) return;
            }
            if (DeviceMemOps::now_cycle() - start > combine::kWaitCycles) return;
        }
        DeviceMemOps::backoff(combine::kSentinelQuietBackoffCycles);
    }
}

__attribute__((noinline)) __aicore__ void modular_invoke_dispatch(
    const RunConfig& run, uint32_t local_id, uint32_t pool_size
) {
    run_dispatch_pool(run, local_id, pool_size);
}

__attribute__((noinline)) __aicore__ void modular_invoke_combine(
    const RunConfig& run, uint32_t local_id, uint32_t pool_size
) {
    run_combine_pool(run, local_id, pool_size);
}

}  // namespace detail

template <typename Spec>
__aicore__ inline void run_modular_megamoe_kernel(const RunConfig& run) {
    asc_init();
    const uint32_t core_idx = static_cast<uint32_t>(block_idx);
    if ASCEND_IS_AIC {
        if (core_idx >= kMaxAICores) return;
        if (run.pool_map.aic_pool[core_idx] == static_cast<uint32_t>(PoolId::kGmm)) {
            const uint32_t lid = run.pool_map.aic_local_id[core_idx];
            const uint32_t psz = run.pool_map.pool_size[static_cast<uint32_t>(PoolId::kGmm)];
            if (lid < psz) {
                if constexpr (Spec::kGmmDispatcher == GmmDispatcherMode::kExternalAiv) {
                    if (run.pool_map.pool_size[static_cast<uint32_t>(PoolId::kS)] >= 2u) {
                        run_gmm_pool_external_dispatch(run, lid, psz);
                        return;
                    }
                }
                run_gmm_pool(run, lid, psz);
            }
        }
        return;
    }

    const uint32_t sub = static_cast<uint32_t>(asc_get_sub_block_id());
    const uint32_t aiv_idx = 2u * core_idx + sub;
    if (aiv_idx >= kMaxAIVCores) return;
    const uint32_t pool = run.pool_map.aiv_pool[aiv_idx];
    const uint32_t lid = run.pool_map.aiv_local_id[aiv_idx];
    if (pool >= kNumPools) return;
    const uint32_t psz = run.pool_map.pool_size[pool];
    if (lid >= psz) return;

    const uint32_t base_c = combine::effective_pool_size(run);
    const uint32_t total_c = combine::full5_combine_total_workers(run);
    const uint32_t nw = run.pool_map.pool_size[static_cast<uint32_t>(PoolId::kW)];
    const uint32_t w_borrow = ((run.flags & kFlagModularNoWHandoff) == 0u && total_c > base_c)
                                  ? (nw < (total_c - base_c) ? nw : (total_c - base_c))
                                  : 0u;
    const uint32_t d_offset = base_c + w_borrow;
    const uint32_t s_offset = base_c + w_borrow;

    switch (static_cast<PoolId>(pool)) {
        case PoolId::kDispatch: {
            detail::modular_invoke_dispatch(run, lid, psz);
            if constexpr (Spec::kParadigm == GraphParadigm::kFusedDC32) {
                asc_sync_pipe(PIPE_ALL);
                asc_sync_data_barrier(DSB_DDR);
                detail::modular_invoke_combine(run, lid, total_c > psz ? total_c : psz);
            } else if constexpr (Spec::kDHandoff != HandoffTrigger::kNone) {
                if ((run.flags & kFlagModularDHandoffToC) != 0u && d_offset + lid < total_c) {
                    detail::wait_handoff_milestone<Spec::kDHandoff>(run, total_c);
                    asc_sync_pipe(PIPE_ALL);
                    asc_sync_data_barrier(DSB_DDR);
                    detail::modular_invoke_combine(run, d_offset + lid, total_c);
                }
            }
            break;
        }
        case PoolId::kWeights: {
            run_modular_weights_pool<Spec::kWeightsMode, Spec::kWeightsMaxChunkK32>(run, lid, psz, nullptr);
            if constexpr (Spec::kWHandoff != HandoffTrigger::kNone) {
                if ((run.flags & kFlagModularNoWHandoff) == 0u && lid < w_borrow) {
                    detail::wait_handoff_milestone<Spec::kWHandoff>(run, total_c);
                    asc_sync_pipe(PIPE_ALL);
                    asc_sync_data_barrier(DSB_DDR);
                    detail::modular_invoke_combine(run, base_c + lid, total_c);
                }
            }
            break;
        }
        case PoolId::kSwiglu: {
            if constexpr (Spec::kGmmDispatcher == GmmDispatcherMode::kExternalAiv) {
                if (psz >= 2u) {
                    if (lid == psz - 1u) {
                        run_gmm_dispatcher_aiv(run, false);
                    } else {
                        run_swiglu_pool(run, lid, psz - 1u);
                    }
                } else {
                    run_swiglu_pool(run, lid, psz);
                }
            } else {
                run_swiglu_pool(run, lid, psz);
            }
            if constexpr (Spec::kSHandoff != HandoffTrigger::kNone) {
                if ((run.flags & kFlagModularSHandoffToC) != 0u && s_offset + lid < total_c) {
                    detail::wait_handoff_milestone<Spec::kSHandoff>(run, total_c);
                    asc_sync_pipe(PIPE_ALL);
                    asc_sync_data_barrier(DSB_DDR);
                    detail::modular_invoke_combine(run, s_offset + lid, total_c);
                }
            }
            break;
        }
        case PoolId::kCombine: {
            detail::modular_invoke_combine(run, lid, total_c > psz ? total_c : psz);
            break;
        }
        default:
            break;
    }
}

}  // namespace deep_gemm::megamoe_modular
#endif
