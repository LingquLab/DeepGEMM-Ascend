#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// MegaMoE v2 layered public header 5/6: five standard pool entry declarations,
// five building-block Mock stub declarations, thin PoolMap dispatcher shell,
// and Host startup hard validation (validate_run_config).
// Maintained by ③ GMM; ①⑤ co-review queue disjointness & control reachability (README.md §7.1, §7.3).

#include <cstdint>

#include <deep_gemm/megamoe_pooled/sync.hpp>
#include <deep_gemm/megamoe_pooled/schedule_config.hpp>

#ifndef __CCE__
#include <cstring>
#include <stdexcept>
#endif

namespace deep_gemm::megamoe_pooled {

// -----------------------------------------------------------------------------
// Five standard pool-level device entry signatures (README.md §6.2, §7.3)
// Each module implements ONLY its own pool entry function; no fixed physical core ids.
// -----------------------------------------------------------------------------

__aicore__ void run_dispatch_pool(const RunConfig& run, uint32_t local_id, uint32_t pool_size);
__aicore__ void run_weights_pool(const RunConfig& run, uint32_t local_id, uint32_t pool_size);
__aicore__ void run_gmm_pool(const RunConfig& run, uint32_t local_id, uint32_t pool_size);
__aicore__ void run_swiglu_pool(const RunConfig& run, uint32_t local_id, uint32_t pool_size);
__aicore__ void run_combine_pool(const RunConfig& run, uint32_t local_id, uint32_t pool_size);

// Five building-block Mock stubs for incremental Stage 1..4 integration
__aicore__ void mock_dispatch_pool(const RunConfig& run, uint32_t local_id, uint32_t pool_size);
__aicore__ void mock_weights_pool(const RunConfig& run, uint32_t local_id, uint32_t pool_size);
__aicore__ void mock_gmm_pool(const RunConfig& run, uint32_t local_id, uint32_t pool_size);
__aicore__ void mock_swiglu_pool(const RunConfig& run, uint32_t local_id, uint32_t pool_size);
__aicore__ void mock_combine_pool(const RunConfig& run, uint32_t local_id, uint32_t pool_size);

#ifdef __CCE__
// Thin PoolMap router shell: plugs in real or mock pool entry functions without touching other modules.
template <typename DispatchFn, typename WeightsFn, typename GmmFn, typename SwigluFn, typename CombineFn>
__aicore__ inline void dispatch_pooled_kernel(
    const RunConfig& run,
    DispatchFn&& dispatch_fn,
    WeightsFn&& weights_fn,
    GmmFn&& gmm_fn,
    SwigluFn&& swiglu_fn,
    CombineFn&& combine_fn
) {
    const uint32_t core_idx = static_cast<uint32_t>(block_idx);
    if ASCEND_IS_AIC {
        if (core_idx >= kMaxAICores) return;
        if (run.pool_map.aic_pool[core_idx] == static_cast<uint32_t>(PoolId::kGmm)) {
            const uint32_t lid = run.pool_map.aic_local_id[core_idx];
            const uint32_t psz = run.pool_map.pool_size[static_cast<uint32_t>(PoolId::kGmm)];
            if (lid < psz) gmm_fn(run, lid, psz);
        }
        return;
    }
    const uint32_t sub = static_cast<uint32_t>(asc_get_sub_block_id());
    const uint32_t aiv_idx = 2u * core_idx + sub;
    if (aiv_idx >= kMaxAIVCores) return;
    const uint32_t pool = run.pool_map.aiv_pool[aiv_idx];
    const uint32_t lid = run.pool_map.aiv_local_id[aiv_idx];
    if (pool >= kNumPools || lid >= run.pool_map.pool_size[pool]) return;
    const uint32_t psz = run.pool_map.pool_size[pool];
    switch (static_cast<PoolId>(pool)) {
        case PoolId::kDispatch: dispatch_fn(run, lid, psz); break;
        case PoolId::kWeights:  weights_fn(run, lid, psz); break;
        case PoolId::kSwiglu:   swiglu_fn(run, lid, psz); break;
        case PoolId::kCombine:  combine_fn(run, lid, psz); break;
        default: break;
    }
}
#endif

// -----------------------------------------------------------------------------
// Host-side startup hard validation (MM-009, MM-010, MM-011, MM-013, MM-014)
// -----------------------------------------------------------------------------

#ifndef __CCE__

inline const char* validate_status_str(ValidateStatus st) {
    switch (st) {
        case ValidateStatus::kOk: return "ok";
        case ValidateStatus::kVersionMismatch: return "protocol_version mismatch";
        case ValidateStatus::kInvalidEpoch: return "epoch must be non-zero";
        case ValidateStatus::kInvalidShape: return "invalid shape or capacity guard";
        case ValidateStatus::kCapacityOverflow: return "workspace capacity overflow";
        case ValidateStatus::kInvalidPoolMap: return "invalid PoolMap assignment";
        case ValidateStatus::kRegionMisaligned: return "region or workspace not 128 B aligned";
        case ValidateStatus::kRegionOverlap: return "overlapping workspace regions or cross-rank zeroing overlap";
        case ValidateStatus::kNullPointer: return "required pointer is null";
        case ValidateStatus::kCommQueueConflict: return "D/C physical SQ/CQ conflict or multi-worker queue share";
        case ValidateStatus::kCommBoundsInvalid: return "communication channel bounds or explicit base invalid";
        case ValidateStatus::kCommControlDisconnected: return "C abort control channel does not reach all ranks";
        case ValidateStatus::kInvalidStatsAlignment: return "optional recv stats pointer not 128 B aligned";
    }
    return "unknown validation error";
}

inline ValidateStatus validate_pool_map(
    const PoolMap& pm, uint32_t required_pool_mask = pool_mask(PoolId::kG)
) {
    const uint32_t g_size = pm.pool_size[static_cast<uint32_t>(PoolId::kG)];
    if (g_size > kMaxAICores) return ValidateStatus::kInvalidPoolMap;
    for (uint32_t p = 0u; p < kNumPools; ++p) {
        if ((required_pool_mask & (1u << p)) != 0u && pm.pool_size[p] == 0u) {
            return ValidateStatus::kInvalidPoolMap;
        }
    }

    uint32_t aiv_sum = 0u;
    for (uint32_t p = 0u; p < kNumPools; ++p) {
        if (p == static_cast<uint32_t>(PoolId::kG)) continue;
        aiv_sum += pm.pool_size[p];
    }
    if (aiv_sum > kMaxAIVCores) return ValidateStatus::kInvalidPoolMap;

    bool seen_g[kMaxAICores]{};
    uint32_t counted_g = 0u;
    for (uint32_t phys = 0u; phys < kMaxAICores; ++phys) {
        const uint32_t pool = pm.aic_pool[phys];
        const uint32_t lid = pm.aic_local_id[phys];
        if (pool == kNone) {
            if (lid != kNone) return ValidateStatus::kInvalidPoolMap;
            continue;
        }
        if (pool != static_cast<uint32_t>(PoolId::kG) || lid >= g_size || seen_g[lid]) {
            return ValidateStatus::kInvalidPoolMap;
        }
        seen_g[lid] = true;
        ++counted_g;
    }
    if (counted_g != g_size) return ValidateStatus::kInvalidPoolMap;

    bool seen_aiv[kNumPools][kMaxAIVCores]{};
    uint32_t counted_aiv[kNumPools]{};
    for (uint32_t phys = 0u; phys < kMaxAIVCores; ++phys) {
        const uint32_t pool = pm.aiv_pool[phys];
        const uint32_t lid = pm.aiv_local_id[phys];
        if (pool == kNone) {
            if (lid != kNone) return ValidateStatus::kInvalidPoolMap;
            continue;
        }
        if (pool >= kNumPools || pool == static_cast<uint32_t>(PoolId::kG)) {
            return ValidateStatus::kInvalidPoolMap;
        }
        if (lid >= pm.pool_size[pool] || seen_aiv[pool][lid]) {
            return ValidateStatus::kInvalidPoolMap;
        }
        seen_aiv[pool][lid] = true;
        ++counted_aiv[pool];
    }
    for (uint32_t p = 0u; p < kNumPools; ++p) {
        if (p == static_cast<uint32_t>(PoolId::kG)) continue;
        if (counted_aiv[p] != pm.pool_size[p]) return ValidateStatus::kInvalidPoolMap;
    }
    return ValidateStatus::kOk;
}

inline ValidateStatus validate_region_table_non_overlap(const RegionTable& rt, uint64_t workspace_bytes) {
    const RegionEntry entries[] = {
        rt.x1, rt.sf1, rt.w1_pool, rt.w2_pool, rt.gu, rt.x2, rt.sf2, rt.z, rt.shared_out,
        rt.row_desc, rt.expect_mask, rt.return_map, rt.block_desc, rt.expert_block_count,
        rt.nblocks, rt.plan_ready, rt.x_ready, rt.gu_ready, rt.act_ready, rt.z_ready,
        rt.g_done, rt.block_free, rt.w1_ready, rt.w2_ready, rt.w1_free, rt.w2_free,
        rt.route_ready, rt.d_end, rt.w_end, rt.s_end, rt.g_end, rt.c_end,
        rt.error_slots, rt.abort_slots, rt.local_stop, rt.g_private, rt.w_private, rt.s_private,
        rt.peer_abort, rt.return_buf, rt.c_return_ctrl, rt.c_private_progress,
        rt.c_send_staging, rt.d_send_staging, rt.d_recv_inbox,
    };
    constexpr size_t kCount = sizeof(entries) / sizeof(entries[0]);
    for (size_t i = 0u; i < kCount; ++i) {
        if (entries[i].offset % kRegionAlignBytes != 0u) return ValidateStatus::kRegionMisaligned;
        uint64_t end_i = 0u;
        if (!checked_add_u64(entries[i].offset, entries[i].bytes, end_i)) return ValidateStatus::kCapacityOverflow;
        if (end_i > rt.total_bytes || end_i > workspace_bytes) return ValidateStatus::kCapacityOverflow;
        if (entries[i].bytes == 0u) continue;
        for (size_t j = i + 1u; j < kCount; ++j) {
            if (entries[j].bytes == 0u) continue;
            uint64_t end_j = 0u;
            if (!checked_add_u64(entries[j].offset, entries[j].bytes, end_j)) return ValidateStatus::kCapacityOverflow;
            if (entries[i].offset < end_j && entries[j].offset < end_i) {
                return ValidateStatus::kRegionOverlap;
            }
        }
    }
    uint64_t zero_end = 0u;
    if (!checked_add_u64(rt.local_signal_zero_begin, rt.local_signal_zero_bytes, zero_end)) {
        return ValidateStatus::kCapacityOverflow;
    }
    if (rt.local_signal_zero_begin % kRegionAlignBytes != 0u || zero_end > rt.total_bytes) {
        return ValidateStatus::kRegionMisaligned;
    }
    const RegionEntry cross_rank[] = {rt.peer_abort, rt.return_buf, rt.c_return_ctrl, rt.d_recv_inbox};
    for (const auto& cr : cross_rank) {
        if (cr.bytes == 0u) continue;
        const uint64_t cr_end = cr.offset + cr.bytes;
        if (rt.local_signal_zero_begin < cr_end && cr.offset < zero_end) {
            return ValidateStatus::kRegionOverlap;
        }
    }
    return ValidateStatus::kOk;
}

inline bool comm_backend_uses_qp(uint32_t backend) {
    return backend == static_cast<uint32_t>(CommBackend::kUrma) ||
           backend == static_cast<uint32_t>(CommBackend::kTileXrUrma);
}

inline ValidateStatus validate_comm_table(const RunConfig& cfg) {
    if (cfg.num_comm_channels == 0u) {
        return cfg.shape.num_ranks > 1u ? ValidateStatus::kCommControlDisconnected : ValidateStatus::kOk;
    }
    if (cfg.comm_channels_ptr == 0u) return ValidateStatus::kNullPointer;
    const auto* ch = reinterpret_cast<const CommChannelDesc*>(static_cast<uintptr_t>(cfg.comm_channels_ptr));

    bool c_abort_reachable[kMaxRanks]{};
    c_abort_reachable[cfg.shape.rank] = true;

    for (uint32_t i = 0u; i < cfg.num_comm_channels; ++i) {
        const auto& a = ch[i];
        if (a.owner_pool != static_cast<uint32_t>(PoolId::kD) &&
            a.owner_pool != static_cast<uint32_t>(PoolId::kC)) {
            return ValidateStatus::kCommQueueConflict;
        }
        if (a.peer_rank >= cfg.shape.num_ranks) return ValidateStatus::kCommBoundsInvalid;
        if (a.explicit_payload_base != 1u) return ValidateStatus::kCommBoundsInvalid;

        uint64_t end = 0u;
        if (a.local_src_bytes > 0u) {
            if (a.local_reg_base == 0u) return ValidateStatus::kCommBoundsInvalid;
            if (!checked_add_u64(a.local_src_offset, a.local_src_bytes, end) || end > a.local_reg_bytes) {
                return ValidateStatus::kCommBoundsInvalid;
            }
        }
        if (a.remote_active_bytes > 0u) {
            if (a.remote_reg_base == 0u) return ValidateStatus::kCommBoundsInvalid;
            if (!checked_add_u64(a.remote_active_offset, a.remote_active_bytes, end) || end > a.remote_reg_bytes) {
                return ValidateStatus::kCommBoundsInvalid;
            }
        }
        if (a.remote_ctrl_bytes > 0u) {
            if (a.remote_reg_base == 0u) return ValidateStatus::kCommBoundsInvalid;
            if (!checked_add_u64(a.remote_ctrl_offset, a.remote_ctrl_bytes, end) || end > a.remote_reg_bytes) {
                return ValidateStatus::kCommBoundsInvalid;
            }
        }
        if (a.owner_pool == static_cast<uint32_t>(PoolId::kC) &&
            a.direction == static_cast<uint32_t>(CommDirection::kAbortControl) &&
            a.remote_ctrl_bytes >= kSignalStrideBytes) {
            c_abort_reachable[a.peer_rank] = true;
        }

        if (!comm_backend_uses_qp(a.backend)) continue;

        for (uint32_t j = i + 1u; j < cfg.num_comm_channels; ++j) {
            const auto& b = ch[j];
            if (!comm_backend_uses_qp(b.backend)) continue;
            if (a.device_id != b.device_id || a.domain_id != b.domain_id) continue;

            const bool same_sq = (a.physical_sq_id == b.physical_sq_id);
            const bool same_cq = (a.physical_cq_id == b.physical_cq_id);
            if (!same_sq && !same_cq) continue;

            if (a.owner_pool != b.owner_pool) {
                // In fused 32-core Dispatch+Combine mode (kFlagFusedDispatchCombine32), Pool D
                // finishes barrier_5 and drains all Dispatch SQ/CQs before Pool C binds any QP,
                // so sequential D->C physical SQ/CQ reuse is valid. Within Pool D or Pool C,
                // cross-worker SQ/CQ sharing remains strictly forbidden.
                if ((cfg.flags & kFlagFusedDispatchCombine32) == 0u) {
                    return ValidateStatus::kCommQueueConflict;
                }
                continue;
            }
            if (a.owner_worker_id != b.owner_worker_id) {
                return ValidateStatus::kCommQueueConflict;
            }
        }
    }

    if (cfg.shape.num_ranks > 1u) {
        for (uint32_t r = 0u; r < cfg.shape.num_ranks; ++r) {
            if (!c_abort_reachable[r]) return ValidateStatus::kCommControlDisconnected;
        }
    }
    return ValidateStatus::kOk;
}

inline ValidateStatus validate_run_config_status(
    const RunConfig& cfg, bool require_comm_table = true,
    uint32_t required_pool_mask = pool_mask(PoolId::kG)
) {
    if (cfg.protocol_version != kProtocolVersion) return ValidateStatus::kVersionMismatch;
    if (cfg.epoch == 0u) return ValidateStatus::kInvalidEpoch;
    if (!validate_shape(cfg.shape) || !valid_schedule(cfg)) return ValidateStatus::kInvalidShape;
    const bool fused_dc32 = (cfg.flags & kFlagFusedDispatchCombine32) != 0u;
    uint32_t eff_pool_mask = required_pool_mask;
    if (fused_dc32) {
        if (cfg.pool_map.pool_size[static_cast<uint32_t>(PoolId::kD)] != kFusedDispatchCombinePoolSize ||
            cfg.pool_map.pool_size[static_cast<uint32_t>(PoolId::kC)] != 0u) {
            return ValidateStatus::kInvalidPoolMap;
        }
        if ((eff_pool_mask & pool_mask(PoolId::kC)) != 0u) {
            eff_pool_mask = (eff_pool_mask & ~pool_mask(PoolId::kC)) | pool_mask(PoolId::kD);
        }
    }
    const auto pm_status = validate_pool_map(cfg.pool_map, eff_pool_mask);
    if (pm_status != ValidateStatus::kOk) return pm_status;

    if (cfg.workspace_base == 0u || cfg.workspace_base % kRegionAlignBytes != 0u) {
        return cfg.workspace_base == 0u ? ValidateStatus::kNullPointer : ValidateStatus::kRegionMisaligned;
    }
    const auto rt_status = validate_region_table_non_overlap(cfg.regions, cfg.workspace_bytes);
    if (rt_status != ValidateStatus::kOk) return rt_status;

    const bool require_wg =
        (required_pool_mask & (pool_mask(PoolId::kW) | pool_mask(PoolId::kG))) != 0u;
    if (require_wg) {
        if (cfg.shape.num_shared_experts > 0u) {
            if (cfg.input_x == 0u || cfg.input_x_sf == 0u ||
                cfg.shared_w1 == 0u || cfg.shared_wsf1 == 0u ||
                cfg.shared_w2 == 0u || cfg.shared_wsf2 == 0u) {
                return ValidateStatus::kNullPointer;
            }
        }
        if (cfg.w4_l1 == 0u || cfg.w4_l2 == 0u || cfg.wsf_l1 == 0u || cfg.wsf_l2 == 0u) {
            return ValidateStatus::kNullPointer;
        }
        if (cfg.w4_l1 % kRegionAlignBytes != 0u || cfg.w4_l2 % kRegionAlignBytes != 0u) {
            return ValidateStatus::kRegionMisaligned;
        }
    }

    if (cfg.expert_recv_stats != 0u && cfg.expert_recv_stats % kRegionAlignBytes != 0u) {
        return ValidateStatus::kInvalidStatsAlignment;
    }
    if (cfg.cumulative_local_expert_recv_stats != 0u &&
        cfg.cumulative_local_expert_recv_stats % kRegionAlignBytes != 0u) {
        return ValidateStatus::kInvalidStatsAlignment;
    }

    if (require_comm_table) {
        const auto comm_status = validate_comm_table(cfg);
        if (comm_status != ValidateStatus::kOk) return comm_status;
    }
    return ValidateStatus::kOk;
}

// README.md §7.3 canonical throwing validator (rejects launch on any conflict)
inline void validate_run_config(
    const RunConfig& run, bool require_comm_table = true,
    uint32_t required_pool_mask = pool_mask(PoolId::kG)
) {
    const auto st = validate_run_config_status(run, require_comm_table, required_pool_mask);
    if (st != ValidateStatus::kOk) {
        throw std::invalid_argument(validate_status_str(st));
    }
}

// Host helper: zero ONLY local signals, local descriptors, and G/W/S private control (MM-006, MM-017).
inline void zero_local_signals_host(void* workspace_base, const RegionTable& rt) {
    if (workspace_base == nullptr || rt.local_signal_zero_bytes == 0u) return;
    std::memset(static_cast<uint8_t*>(workspace_base) + rt.local_signal_zero_begin, 0,
                static_cast<size_t>(rt.local_signal_zero_bytes));
}

#endif  // !__CCE__

}  // namespace deep_gemm::megamoe_pooled
