#pragma once

// Copyright (c) 2026, MegaMoE Single-NPU Memory Contention Microbenchmark Suite.
// Step 5:
//   - Step 5a (kStep5a_TopkWeights): 24 KiB topk_weights cached SIMT scatter vs 24 KiB MTE2->UB
//   - Step 5b (kStep5b_AtomicScale): Multi-core GM atomic duration scaling on a single 64 B line!
//       Measures exact latency (ns/op & total us) for N_dut in {1, 2, 4, 8, 16, 26} AIVs:
//       * sub_mode == 0: __builtin_cce_atom_add_G_u32 (models job->rem_chunks / kCtrlNextBlockB)
//       * sub_mode == 1: SIMT/scalar CAS retry loop via asc_atomic_cas (models RX_MODE=1 kCtrlWorkClaim)
//       Optional background Probe A (HBM) or Probe C (L2) on aiv [32..32+N_int).

#ifdef __CCE__

#include <cstdint>
#include <simt_api/common_functions.h>
#include <simt_api/device_functions.h>
#include <deep_gemm/ascend.hpp>

#include "bench_common.hpp"
#include "device_primitives.hpp"
#include "interferers.hpp"

namespace a5_mem_bench::dev {

// 1-thread SIMT wrapper to invoke asc_atomic_cas cleanly on AIV
template <int = 0>
__simt_vf__ __aicore__ __launch_bounds__(32)
void vf_step5b_cas_loop(
    __gm__ uint32_t* target,
    uint32_t ops,
    __ubuf__ uint64_t* ub_retries_out
) {
    if (static_cast<uint32_t>(threadIdx.x) != 0u) return;
    uint64_t retries = 0ull;
    uint32_t cur = asc_ldcg(target);
    for (uint32_t i = 0u; i < ops; ++i) {
        for (;;) {
            const uint32_t obs = asc_atomic_cas(target, cur, cur + 1u);
            if (obs == cur) {
                cur = obs + 1u;
                break;
            }
            cur = obs;
            ++retries;
        }
    }
    ub_retries_out[0] = retries;
}

__aicore__ inline void run_step5b_atomic_scale(
    const BenchArgs& args, uint32_t aiv_idx, __ubuf__ uint8_t* ub_window
) {
    const uint32_t n_dut = args.dut_cores;
    const uint32_t n_int = args.int_cores;

    if (aiv_idx >= 32u) {
        const uint32_t int_rank = aiv_idx - 32u;
        if (int_rank < n_int) {
            auto* out = reinterpret_cast<__gm__ WorkerOutSlot*>(static_cast<uintptr_t>(args.aiv_out_gm)) + aiv_idx;
            run_interferer_aiv(args, int_rank, n_int, n_dut, 0u, out);
        }
        return;
    }

    if (aiv_idx >= n_dut || n_dut == 0u) return;

    auto* ctrl = reinterpret_cast<__gm__ BenchSyncCtrl*>(static_cast<uintptr_t>(args.sync_ctrl_gm));
    auto* out = reinterpret_cast<__gm__ WorkerOutSlot*>(static_cast<uintptr_t>(args.aiv_out_gm)) + aiv_idx;
    auto* target = &ctrl->atomic_target;
    const uint32_t ops = (args.iters >= 1u) ? args.iters : 64u;
    auto* ub_ret = reinterpret_cast<__ubuf__ uint64_t*>(ub_window);

    const uint64_t t_start = dut_sync_start(ctrl, n_dut, n_int, 15000ull);

    uint64_t sink = 0ull;
    uint64_t retries = 0ull;
    if (args.sub_mode == 0u) {
        // Pure __builtin_cce_atom_add_G_u32 (matches rem_chunks / kCtrlNextBlockB)
        for (uint32_t i = 0u; i < ops; ++i) {
            sink += static_cast<uint64_t>(atomic_add32(target, 1u));
        }
        dsb_ddr();
    } else {
        // Contended CAS retry loop (matches RX_MODE=1 kCtrlWorkClaim)
        asc_vf_call<vf_step5b_cas_loop<>>(dim3(32, 1, 1), target, ops, ub_ret);
        pipe_fence<PIPE_V, PIPE_S>(5u);
        retries = ub_ret[0];
        sink = retries;
    }

    const uint64_t t_end = now_cycle();
    dut_signal_done(ctrl);

    // bytes_moved = ops * 4 B; aux_cycles_a = ops; aux_cycles_b = retries
    write_out_slot(out, t_start, t_end, static_cast<uint64_t>(ops) * 4ull,
                   ops, retries, sink, 1u);
}

// Step 5a: 16 TX AIVs reading 24 KiB topk_weights:
//   sub_mode == 0: 384 scattered cached scalar loads per core (matching vf_build_split32_wqes)
//   sub_mode == 1: single 24 KiB MTE2 -> UB (NORMAL_FIRST_VICTIM)
//   sub_mode == 2: 384 scattered asc_load_dev (uncached bypass)
__aicore__ inline void run_step5a_topk_weights(
    const BenchArgs& args, uint32_t aiv_idx, __ubuf__ uint8_t* ub_window
) {
    const uint32_t n_dut = args.dut_cores;
    const uint32_t n_int = args.int_cores;

    if (aiv_idx >= 32u) {
        const uint32_t int_rank = aiv_idx - 32u;
        if (int_rank < n_int) {
            auto* out = reinterpret_cast<__gm__ WorkerOutSlot*>(static_cast<uintptr_t>(args.aiv_out_gm)) + aiv_idx;
            run_interferer_aiv(args, int_rank, n_int, n_dut, 0u, out);
        }
        return;
    }

    if (aiv_idx >= n_dut || n_dut == 0u) return;

    auto* ctrl = reinterpret_cast<__gm__ BenchSyncCtrl*>(static_cast<uintptr_t>(args.sync_ctrl_gm));
    auto* out = reinterpret_cast<__gm__ WorkerOutSlot*>(static_cast<uintptr_t>(args.aiv_out_gm)) + aiv_idx;
    auto* wgt_gm = reinterpret_cast<__gm__ const uint32_t*>(static_cast<uintptr_t>(args.dut_src_gm));

    if (args.cold_l2 == 0u) {
        deep_gemm::copy_gm_to_ub(ub_window, reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ uint32_t*>(wgt_gm)),
                                 1u, kTopkWgtBytes, kTopkWgtBytes, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
        pipe_fence<PIPE_MTE2, PIPE_S>(5u);
    }

    const uint64_t t_start = dut_sync_start(ctrl, n_dut, n_int, 15000ull);
    uint64_t sink = 0ull;
    uint64_t bytes = 0ull;

    if (args.sub_mode == 0u) {
        for (uint32_t i = 0u; i < 384u; ++i) {
            const uint32_t li = (i * 16u + aiv_idx) % kTopkElems;
            sink ^= static_cast<uint64_t>(wgt_gm[li]);
        }
        bytes = 384u * 4u;
    } else if (args.sub_mode == 1u) {
        deep_gemm::copy_gm_to_ub(ub_window, reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ uint32_t*>(wgt_gm)),
                                 1u, kTopkWgtBytes, kTopkWgtBytes, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
        pipe_fence<PIPE_MTE2, PIPE_S>(5u);
        auto* u = reinterpret_cast<__ubuf__ volatile uint32_t*>(ub_window);
        sink ^= u[0] ^ u[kTopkElems - 1u];
        bytes = kTopkWgtBytes;
    } else {
        for (uint32_t i = 0u; i < 384u; ++i) {
            const uint32_t li = (i * 16u + aiv_idx) % kTopkElems;
            sink ^= static_cast<uint64_t>(load32(wgt_gm + li));
        }
        bytes = 384u * 4u;
    }

    const uint64_t t_end = now_cycle();
    dut_signal_done(ctrl);
    write_out_slot(out, t_start, t_end, bytes, 0ull, 0ull, sink, 1u);
}

}  // namespace a5_mem_bench::dev

#endif  // __CCE__
