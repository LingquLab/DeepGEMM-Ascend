#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// MegaMoE v2 layered public header 4/6: cross-engine release/acquire primitives,
// unified stop polling (poll_any_stop), and single-publisher first-error publication.
// Maintained by ③ GMM; A5 hardware probe co-verified by ③④② (MM-002, README.md §7.1, §7.3).

#include <cstdint>

#include <deep_gemm/megamoe_pooled/layout.hpp>

#ifdef __CCE__
#include <c_api/asc_simd.h>
#include <deep_gemm/ascend/sync.hpp>
#endif

namespace deep_gemm::megamoe_pooled {

// -----------------------------------------------------------------------------
// Generic cross-pool abort check & first-error publication (Host + Device)
// -----------------------------------------------------------------------------

template <typename MemOps>
__aicore__ inline bool any_abort_active(const RunConfig& cfg) {
    const uint32_t ep = cfg.epoch;
    if (MemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.local_stop, 0u)) == ep) {
        return true;
    }
    for (uint32_t p = 0u; p < kNumPools; ++p) {
        if (MemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.abort_slots, p)) == ep) {
            return true;
        }
    }
    for (uint32_t r = 0u; r < cfg.shape.num_ranks; ++r) {
        if (MemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.peer_abort, r)) == ep) {
            return true;
        }
    }
    return false;
}

template <typename MemOps>
__aicore__ inline void publish_pool_error_and_abort(
    const RunConfig& cfg, PoolId pool, ErrorCode code, ObjectKind obj_kind,
    uint32_t obj_id, uint32_t expected, uint32_t observed
) {
    auto* abort_sig = signal_ptr(cfg.workspace_base, cfg.regions.abort_slots, static_cast<uint32_t>(pool));
    if (MemOps::load32(abort_sig) == cfg.epoch) return;  // Preserve first error (MM-005)
    auto* err = error_slot_ptr(cfg.workspace_base, cfg.regions, pool);
    MemOps::store32(&err->record.epoch, cfg.epoch);
    MemOps::store32(&err->record.code, static_cast<uint32_t>(code));
    MemOps::store32(&err->record.object_kind, static_cast<uint32_t>(obj_kind));
    MemOps::store32(&err->record.object_id, obj_id);
    MemOps::store32(&err->record.expected, expected);
    MemOps::store32(&err->record.observed, observed);
    MemOps::store32(&err->record.origin_rank, cfg.shape.rank);
    MemOps::store32(&err->record.origin_pool, static_cast<uint32_t>(pool));
    MemOps::barrier_ddr();
    MemOps::store32(abort_sig, cfg.epoch);
    MemOps::store32(signal_ptr(cfg.workspace_base, cfg.regions.local_stop, 0u), cfg.epoch);
    MemOps::barrier_ddr();
}

enum class ExpertCountProbe : uint32_t {
    kPending = 0u,
    kReady = 1u,
    kEpochError = 2u,
};

template <typename MemOps>
__aicore__ inline ExpertCountProbe probe_expert_block_count(
    uint64_t ws_base, const RegionTable& rt, uint32_t epoch, uint32_t local_expert,
    uint32_t& out_count, uint32_t& out_observed_epoch
) {
    auto* slot = expert_count_slot_ptr(ws_base, rt, local_expert);
    const uint32_t ready_ep = MemOps::load32(&slot->ready_epoch);
    out_observed_epoch = ready_ep;
    if (ready_ep == 0u) return ExpertCountProbe::kPending;
    if (ready_ep != epoch) return ExpertCountProbe::kEpochError;
    MemOps::barrier_ddr();
    out_count = MemOps::load32(&slot->count);
    return ExpertCountProbe::kReady;
}

template <typename MemOps>
__aicore__ inline bool try_acquire_expert_block_count(
    const RunConfig& cfg, uint32_t local_expert, uint32_t& out_count
) {
    uint32_t observed = 0u;
    return probe_expert_block_count<MemOps>(
        cfg.workspace_base, cfg.regions, cfg.epoch, local_expert, out_count, observed
    ) == ExpertCountProbe::kReady;
}

// -----------------------------------------------------------------------------
// Ascend A5 DeviceMemOps & unified MM-002 release/acquire primitives
// -----------------------------------------------------------------------------

#ifdef __CCE__

struct DeviceMemOps {
    __aicore__ static __forceinline__ uint32_t load32(__gm__ const uint32_t* ptr) {
        return asc_load_dev(const_cast<__gm__ uint32_t*>(ptr));
    }
    __aicore__ static __forceinline__ void store32(__gm__ uint32_t* ptr, uint32_t value) {
        asc_store_dev(ptr, value);
    }
    __aicore__ static __forceinline__ uint64_t load64(__gm__ const uint64_t* ptr) {
        return asc_load_dev(const_cast<__gm__ uint64_t*>(ptr));
    }
    __aicore__ static __forceinline__ void store64(__gm__ uint64_t* ptr, uint64_t value) {
        asc_store_dev(ptr, value);
    }
    // Direct CCE atomic builtin (L2_CACHE_HINT_NORMAL_FV = 0) works cleanly on both
    // .cube (AIC) and .vector (AIV) in mixed-mode TUs that also include <simt_api/*>,
    // where asc_atomic_add's template wrapper atomicAdd<0> fails to emit a .cube symbol.
    __aicore__ static __forceinline__ uint32_t atomic_add32(__gm__ uint32_t* ptr, uint32_t value) {
        return __builtin_cce_atom_add_G_u32(ptr, value, 0u);
    }
    __aicore__ static __forceinline__ uint32_t fetch_add32(__gm__ uint32_t* ptr, uint32_t delta) {
        return __builtin_cce_atom_add_G_u32(ptr, delta, 0u);
    }
    __aicore__ static __forceinline__ void barrier_ddr() {
        asc_sync_data_barrier(DSB_DDR);
    }
    __aicore__ static __forceinline__ uint64_t now_cycle() {
        return static_cast<uint64_t>(asc_get_system_cycle());
    }
    __aicore__ static __forceinline__ void backoff(uint64_t cycles = 64u) {
        const uint64_t until = now_cycle() + cycles;
        while (now_cycle() < until) {}
    }
};

// README.md §7.3 canonical device sync primitives
__aicore__ __forceinline__ void release_signal_after_pipe_s(__gm__ uint32_t* sig, uint32_t value) {
    asc_sync_data_barrier(DSB_DDR);
    asc_store_dev(sig, value);
}

__aicore__ __forceinline__ void release_signal_scalar(__gm__ uint32_t* sig, uint32_t value) {
    release_signal_after_pipe_s(sig, value);
}

__aicore__ __forceinline__ bool acquire_signal_eq(__gm__ const uint32_t* sig, uint32_t expected) {
    if (asc_load_dev(const_cast<__gm__ uint32_t*>(sig)) == expected) {
        asc_sync_data_barrier(DSB_DDR);
        return true;
    }
    return false;
}

__aicore__ __forceinline__ void release_signal_after_fix(
    __gm__ uint32_t* sig, uint32_t value, uint32_t event_id = 0u
) {
    notify<PIPE_FIX, PIPE_S>(PipeEvent<PIPE_FIX, PIPE_S>{event_id});
    wait<PIPE_FIX, PIPE_S>(PipeEvent<PIPE_FIX, PIPE_S>{event_id});
    release_signal_after_pipe_s(sig, value);
}

__aicore__ __forceinline__ void release_signal_after_mte2(
    __gm__ uint32_t* sig, uint32_t value, uint32_t event_id = 0u
) {
    notify<PIPE_MTE2, PIPE_S>(PipeEvent<PIPE_MTE2, PIPE_S>{event_id});
    wait<PIPE_MTE2, PIPE_S>(PipeEvent<PIPE_MTE2, PIPE_S>{event_id});
    release_signal_after_pipe_s(sig, value);
}

__aicore__ __forceinline__ void release_signal_after_mte3(
    __gm__ uint32_t* sig, uint32_t value, uint32_t event_id = 0u
) {
    notify<PIPE_MTE3, PIPE_S>(PipeEvent<PIPE_MTE3, PIPE_S>{event_id});
    wait<PIPE_MTE3, PIPE_S>(PipeEvent<PIPE_MTE3, PIPE_S>{event_id});
    release_signal_after_pipe_s(sig, value);
}

__aicore__ inline bool poll_any_stop(const RunConfig& run) {
    return any_abort_active<DeviceMemOps>(run);
}

__aicore__ inline void publish_pool_error(
    const RunConfig& run, PoolId pool, ErrorCode code, ObjectKind kind,
    uint32_t obj_id, uint32_t expected, uint32_t observed
) {
    publish_pool_error_and_abort<DeviceMemOps>(run, pool, code, kind, obj_id, expected, observed);
}

__aicore__ inline bool try_acquire_expert_block_count(
    const RunConfig& run, uint32_t local_expert, uint32_t& out_count
) {
    return try_acquire_expert_block_count<DeviceMemOps>(run, local_expert, out_count);
}

#endif  // __CCE__

}  // namespace deep_gemm::megamoe_pooled
