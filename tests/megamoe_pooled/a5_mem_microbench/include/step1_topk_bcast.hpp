#pragma once

// Copyright (c) 2026, MegaMoE Single-NPU Memory Contention Microbenchmark Suite.
// Step 1: t=0 48 KiB topk_idx concurrent MTE2 read scaling & interference curves.
//   - 1a: N_dut in {1,2,4,8,12,16,22,32} x (same_addr vs distinct_addr) x (cold_l2 vs hot_l2)
//   - 1b: N_dut = 16 (same_addr) x Probes A (HBM read), C (L2 hot read), D (L2 write-evict)
// DUT cores occupy aiv_idx [0, N_dut); Interferer cores occupy aiv_idx [32, 32 + N_int).

#ifdef __CCE__

#include <cstdint>
#include <deep_gemm/ascend.hpp>

#include "bench_common.hpp"
#include "device_primitives.hpp"
#include "interferers.hpp"

namespace a5_mem_bench::dev {

__aicore__ inline void run_step1_topk_bcast(const BenchArgs& args, uint32_t aiv_idx) {
    const uint32_t n_dut = args.dut_cores;
    const uint32_t n_int = args.int_cores;

    // Interferer pool strictly on upper half [32, 32 + n_int) to stay physically disjoint
    if (aiv_idx >= 32u) {
        const uint32_t int_rank = aiv_idx - 32u;
        if (int_rank < n_int) {
            auto* out = reinterpret_cast<__gm__ WorkerOutSlot*>(static_cast<uintptr_t>(args.aiv_out_gm)) + aiv_idx;
            run_interferer_aiv(args, int_rank, n_int, n_dut, 0u, out);
        }
        return;
    }

    if (aiv_idx >= n_dut) return;

    auto* ctrl = reinterpret_cast<__gm__ BenchSyncCtrl*>(static_cast<uintptr_t>(args.sync_ctrl_gm));
    auto* out = reinterpret_cast<__gm__ WorkerOutSlot*>(static_cast<uintptr_t>(args.aiv_out_gm)) + aiv_idx;
    auto* ub_dst = reinterpret_cast<__ubuf__ uint8_t*>(0u);

    // Same-address broadcast (real Dispatch topk_idx) vs distinct 64 KiB-strided addresses (all fit in L2)
    const uint64_t src_off = (args.same_addr != 0u) ? 0ull : (static_cast<uint64_t>(aiv_idx) * 65536ull);
    auto* gm_src = reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(args.dut_src_gm + src_off));

    // Exact default L2 hint used by dispatch.hpp:6255 (NORMAL_FIRST_VICTIM)
    const asc_load_l2_cache_mode ld_mode = decode_load_mode(args.l2_read_mode);

    // If hot_l2 requested, prewarm the target 48 KiB into L2 BEFORE synchronizing with interferers
    if (args.cold_l2 == 0u) {
        for (uint32_t w = 0u; w < 2u; ++w) {
            deep_gemm::copy_gm_to_ub(ub_dst, gm_src, 1u, kTopkIdxBytes, kTopkIdxBytes, ld_mode);
            pipe_fence<PIPE_MTE2, PIPE_S>(5u);
        }
    }

    // Zero-GM-noise synchronized start (all DUT cores launch simultaneously while interferers are steady)
    const uint64_t t_start = dut_sync_start(ctrl, n_dut, n_int, 15000ull);

    const uint32_t reps = (args.iters >= 1u) ? args.iters : 1u;
    for (uint32_t r = 0u; r < reps; ++r) {
        deep_gemm::copy_gm_to_ub(ub_dst, gm_src, 1u, kTopkIdxBytes, kTopkIdxBytes, ld_mode);
        pipe_fence<PIPE_MTE2, PIPE_S>(5u);
    }

    const uint64_t t_end = now_cycle();

    // Anti-DCE read from UB after timing finishes
    auto* ub_u64 = reinterpret_cast<__ubuf__ volatile uint64_t*>(ub_dst);
    const uint64_t sink = ub_u64[0] ^ ub_u64[(kTopkIdxBytes / 8u) - 1u];

    dut_signal_done(ctrl);
    write_out_slot(out, t_start, t_end, static_cast<uint64_t>(kTopkIdxBytes) * reps,
                   0ull, 0ull, sink, 1u);
}

}  // namespace a5_mem_bench::dev

#endif  // __CCE__
