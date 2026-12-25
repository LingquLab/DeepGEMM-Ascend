#pragma once

// Copyright (c) 2026, MegaMoE Single-NPU Memory Contention Microbenchmark Suite.
// Ascend A5 (dav-3510) device synchronization & memory primitives.
// NOTE: Uses __builtin_cce_atom_add_G_u32 directly so mixed-mode (__mix__(1,2))
// TUs including <simt_api/*> emit clean symbols on BOTH .cube (AIC) and .vector (AIV).

#ifdef __CCE__

#include <cstdint>
#include <simt_api/common_functions.h>
#include <simt_api/device_functions.h>
#include <deep_gemm/ascend.hpp>

#include "bench_common.hpp"

namespace a5_mem_bench::dev {

using deep_gemm::PipeEvent;
using deep_gemm::notify;
using deep_gemm::wait;

inline constexpr asc_store_l2_cache_mode kWriteThroughShare =
    static_cast<asc_store_l2_cache_mode>(12);

__aicore__ __forceinline__ uint64_t now_cycle() {
    return static_cast<uint64_t>(asc_get_system_cycle());
}

__aicore__ __forceinline__ void spin_cycles(uint64_t cycles) {
    if (cycles == 0ull) return;
    const uint64_t until = now_cycle() + cycles;
    while (now_cycle() < until) {}
}

__aicore__ __forceinline__ uint32_t load32(__gm__ const uint32_t* p) {
    return asc_load_dev(const_cast<__gm__ uint32_t*>(p));
}

__aicore__ __forceinline__ void store32(__gm__ uint32_t* p, uint32_t v) {
    asc_store_dev(p, v);
}

__aicore__ __forceinline__ uint64_t load64(__gm__ const uint64_t* p) {
    return asc_load_dev(const_cast<__gm__ uint64_t*>(p));
}

__aicore__ __forceinline__ void store64(__gm__ uint64_t* p, uint64_t v) {
    asc_store_dev(p, v);
}

// Works cleanly on BOTH AIC (.cube) and AIV (.vector)
__aicore__ __forceinline__ uint32_t atomic_add32(__gm__ uint32_t* p, uint32_t v) {
    return __builtin_cce_atom_add_G_u32(p, v, 0u);
}

__aicore__ __forceinline__ void dsb_ddr() {
    asc_sync_data_barrier(DSB_DDR);
}

template <pipe_t From, pipe_t To>
__aicore__ __forceinline__ void pipe_fence(uint32_t ev_id = 5u) {
    const PipeEvent<From, To> ev{ev_id};
    notify<From, To>(ev);
    wait<From, To>(ev);
}

__aicore__ __forceinline__ asc_store_l2_cache_mode decode_store_mode(uint32_t mode) {
    switch (static_cast<StoreMode>(mode)) {
        case StoreMode::kNormalLastVictim:  return asc_store_l2_cache_mode::NORMAL_LAST_VICTIM;
        case StoreMode::kNotAllocClean:     return asc_store_l2_cache_mode::NOTALLOC_CLEAN;
        case StoreMode::kNormalFirstVictim: return asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM;
        case StoreMode::kWriteThroughShare:
        default:                            return kWriteThroughShare;
    }
}

__aicore__ __forceinline__ asc_load_l2_cache_mode decode_load_mode(uint32_t mode) {
    switch (mode) {
        case 1u: return asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
        case 2u: return asc_load_l2_cache_mode::NOTALLOC_DROP;
        case 3u: return asc_load_l2_cache_mode::NOTALLOC_KEEP;
        case 0u:
        default: return asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
    }
}

// Zero-GM-noise synchronized start barrier for DUT cores:
//   1. Waits until all interferer cores are already in steady-state full load.
//   2. All DUT cores arrive at dut_ready_cnt; last arriving core picks t_go = now + lead_cycles.
//   3. All DUT cores read t_go once, then spin ONLY on local now_cycle() (ZERO GM traffic!).
__aicore__ inline uint64_t dut_sync_start(
    __gm__ BenchSyncCtrl* ctrl,
    uint32_t dut_cores,
    uint32_t int_cores,
    uint64_t lead_cycles = 15000ull
) {
    if (int_cores > 0u) {
        while (load32(&ctrl->int_ready_cnt) < int_cores) {
            spin_cycles(64u);
        }
    }
    dsb_ddr();
    const uint32_t prev = atomic_add32(&ctrl->dut_ready_cnt, 1u);
    if (prev + 1u == dut_cores) {
        const uint64_t t_go = now_cycle() + lead_cycles;
        store64(&ctrl->t_go_cycle, t_go);
        dsb_ddr();
    }
    uint64_t t_go = 0ull;
    while ((t_go = load64(&ctrl->t_go_cycle)) == 0ull) {
        spin_cycles(32u);
    }
    // Pure local-clock spin: zero L2/HBM traffic right before measurement window!
    while (now_cycle() < t_go) {}
    return t_go;
}

__aicore__ inline void dut_signal_done(__gm__ BenchSyncCtrl* ctrl) {
    asc_sync_pipe(PIPE_ALL);
    dsb_ddr();
    atomic_add32(&ctrl->dut_done_cnt, 1u);
    dsb_ddr();
}

__aicore__ inline void write_out_slot(
    __gm__ WorkerOutSlot* slot,
    uint64_t t_start,
    uint64_t t_end,
    uint64_t bytes_moved,
    uint64_t aux_a,
    uint64_t aux_b,
    uint64_t sink,
    uint32_t role
) {
    store64(&slot->t_start, t_start);
    store64(&slot->t_end, t_end);
    store64(&slot->dur_cycles, (t_end >= t_start) ? (t_end - t_start) : 0ull);
    store64(&slot->bytes_moved, bytes_moved);
    store64(&slot->aux_cycles_a, aux_a);
    store64(&slot->aux_cycles_b, aux_b);
    store64(&slot->sink, sink);
    store32(&slot->role, role);
    store32(&slot->status, 0u);
    dsb_ddr();
}

}  // namespace a5_mem_bench::dev

#endif  // __CCE__
