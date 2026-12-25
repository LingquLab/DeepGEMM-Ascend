#pragma once

// Copyright (c) 2026, MegaMoE Single-NPU Memory Contention Microbenchmark Suite.
// Step 3: RX Control-Plane Polling Frequency Cliff & HBM vs L2 Queue Attribution.
//   - Step 3a (kStep3a_HelperPoll):
//       Victim pool: aiv [0..3] (4 AIVs) run exact 128-row X1/SF1 copy (1.352 MB, M0_WTShare).
//       Poller pool: aiv [4..4+N_poll) (N_poll in 0,4,8,10,16,26) run tight asc_load_dev loop:
//         * args.same_addr == 1: all pollers hammer single 64 B shared line (kCtrlBarrier5DoneCount)
//         * args.same_addr == 0: each poller polls its own private 64 B line (ts->stamp)
//         * args.same_addr == 2: hybrid real 8c5164f loop (every iter private stamp, every (mask+1) iters shared line)
//         * args.int_backoff_cyc: 0, 16, 64, 256 ns backoff
//         * args.flush_during_gap: shared_mask (0=every iter, 3=every 4, 15=every 16, 63=every 64)
//       Background Probe pool: aiv [32..32+N_int) optionally inject Probe A/B/C/N to isolate
//       whether asc_load_dev storm saturates L2 directory or HBM memory controller queue!
//   - Step 3b (kStep3b_OwnerProbe):
//       Victim pool: aiv [0..3] (4 AIVs) run 128-row X1/SF1 copy.
//       Owner poller pool: aiv [4..10) (6 AIVs) run 32-thread SIMT asc_ldcg scanning 64 x 64 B ready_gm lines.
//       Optional writer (aiv 10 when args.sub_mode == 1) continuously writes those 64 lines to simulate NIC L2 invalidation.

#ifdef __CCE__

#include <cstdint>
#include <simt_api/common_functions.h>
#include <simt_api/device_functions.h>
#include <deep_gemm/ascend.hpp>

#include "bench_common.hpp"
#include "device_primitives.hpp"
#include "interferers.hpp"
#include "step4_x1_handoff.hpp"

namespace a5_mem_bench::dev {

// 32-thread SIMT asc_ldcg scanning 64 x 64 B ready_gm lines (matches vf_split32_probe_arrivals)
template <int = 0>
__simt_vf__ __aicore__ __launch_bounds__(32)
void vf_step3b_owner_ldcg64(
    __gm__ const uint64_t* ready_base,
    __ubuf__ uint64_t* ub_sink
) {
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
    uint64_t acc = 0ull;
    // 64 B stride = 8 uint64_t
    acc ^= asc_ldcg(const_cast<__gm__ uint64_t*>(ready_base + static_cast<uint64_t>(lane) * 8ull));
    acc ^= asc_ldcg(const_cast<__gm__ uint64_t*>(ready_base + static_cast<uint64_t>(lane + 32u) * 8ull));
    ub_sink[lane] = acc;
}

__aicore__ inline void run_step3a_helper_poll(const BenchArgs& args, uint32_t aiv_idx) {
    auto* ctrl = reinterpret_cast<__gm__ BenchSyncCtrl*>(static_cast<uintptr_t>(args.sync_ctrl_gm));
    const uint32_t n_victim = 4u;
    const uint32_t n_poll = args.dut_aux_cores;   // [0..26]
    const uint32_t n_int = args.int_cores;        // [0..32] on aiv [32..63] (when sub_mode == 0)
    const uint32_t same_blk_pair = args.sub_mode; // 0=normal, 1=pollers on aiv[32..32+n_poll) (same Mix Block AIV1 under SpreadSub0), 2=same + pid0 atomic_add writer
    const uint32_t total_wait_ready = n_poll + ((same_blk_pair == 0u) ? n_int : 0u);

    auto run_poller_loop = [&](uint32_t pid) __aicore__ {
        auto* out = reinterpret_cast<__gm__ WorkerOutSlot*>(static_cast<uintptr_t>(args.aiv_out_gm)) + aiv_idx;
        auto* priv_ptr = reinterpret_cast<__gm__ const uint64_t*>(
            static_cast<uintptr_t>(args.dut_aux_gm + 2097152ull + static_cast<uint64_t>(pid) * 64ull));
        auto* shared_ptr = &ctrl->shared_poll_target;
        const uint32_t bk = args.int_backoff_cyc;
        const uint32_t mask = args.flush_during_gap;
        const uint32_t mode = args.same_addr;  // 0=private only, 1=shared only, 2=hybrid (private + masked shared)
        const bool is_atomic_writer = (same_blk_pair == 2u && pid == 0u);

        // Warmup 8 reads then announce poller is active and hammering
        uint64_t sink = 0ull;
        for (uint32_t w = 0u; w < 8u; ++w) sink ^= load64(priv_ptr);
        atomic_add32(&ctrl->int_ready_cnt, 1u);
        dsb_ddr();

        const uint64_t t_start = now_cycle();
        uint64_t loads_issued = 0ull;
        uint32_t iter = 0u;
        for (;;) {
            if (is_atomic_writer) {
                sink ^= static_cast<uint64_t>(atomic_add32(shared_ptr, 1u));
                ++loads_issued;
            } else if (mode == 0u) {
                sink ^= load64(priv_ptr);
                ++loads_issued;
            } else if (mode == 1u) {
                sink ^= static_cast<uint64_t>(load32(shared_ptr));
                ++loads_issued;
            } else {
                sink ^= load64(priv_ptr);
                ++loads_issued;
                if ((iter & mask) == 0u) {
                    sink ^= static_cast<uint64_t>(load32(shared_ptr));
                    ++loads_issued;
                }
            }
            ++iter;
            // Check stop on separate cache line every 32 iters to avoid distorting target traffic
            if ((iter & 31u) == 0u) {
                if (load32(&ctrl->dut_done_cnt) >= n_victim) break;
            }
            if (bk > 0u) spin_cycles(bk);
        }
        const uint64_t t_end = now_cycle();
        // Record total loads_issued in aux_cycles_a so Host can compute exact M req/s (QPS)!
        write_out_slot(out, t_start, t_end, loads_issued * 8ull, loads_issued, 0ull, sink, 4u);
    };

    // Upper AIV half [32..63]: either same-Block paired pollers (sub_mode >= 1) or Background Probe pool (sub_mode == 0)
    if (aiv_idx >= 32u) {
        const uint32_t hi_rank = aiv_idx - 32u;
        if (same_blk_pair >= 1u) {
            if (hi_rank < n_poll) run_poller_loop(hi_rank);
        } else if (hi_rank < n_int) {
            auto* out = reinterpret_cast<__gm__ WorkerOutSlot*>(static_cast<uintptr_t>(args.aiv_out_gm)) + aiv_idx;
            run_interferer_aiv(args, hi_rank, n_int, n_victim, 0u, out);
        }
        return;
    }

    // Normal poller pool on [4, 4 + n_poll) when same_blk_pair == 0
    if (aiv_idx >= n_victim) {
        if (same_blk_pair == 0u) {
            const uint32_t pid = aiv_idx - n_victim;
            if (pid < n_poll) run_poller_loop(pid);
        }
        return;
    }

    // Victim pool: 4 AIVs [0..3] executing exact 128-row X1/SF1 copy (repeated args.iters times for clean steady window)
    auto* out = reinterpret_cast<__gm__ WorkerOutSlot*>(static_cast<uintptr_t>(args.aiv_out_gm)) + aiv_idx;
    const uint32_t rows_per_core = kBlockM / n_victim;  // 32 rows
    const uint32_t row_begin = aiv_idx * rows_per_core;
    const asc_store_l2_cache_mode st_mode = decode_store_mode(args.store_mode);
    const uint32_t reps = (args.iters >= 1u) ? args.iters : 4u;

    const uint64_t t_start = dut_sync_start(ctrl, n_victim, total_wait_ready, 15000ull);
    for (uint32_t r = 0u; r < reps; ++r) {
        copy_routed_slice_3stage(args.dut_src_gm, args.dut_dst_gm, args.dut_aux_gm,
                                 row_begin, rows_per_core, st_mode);
    }
    const uint64_t t_end = now_cycle();
    dut_signal_done(ctrl);

    const uint64_t bidir_bytes = static_cast<uint64_t>(rows_per_core) * kRowStrideBytes * 2ull * reps;
    write_out_slot(out, t_start, t_end, bidir_bytes, 0ull, 0ull, reps, 1u);
}

__aicore__ inline void run_step3b_owner_probe(
    const BenchArgs& args, uint32_t aiv_idx, __ubuf__ uint8_t* ub_window
) {
    auto* ctrl = reinterpret_cast<__gm__ BenchSyncCtrl*>(static_cast<uintptr_t>(args.sync_ctrl_gm));
    const uint32_t n_victim = 4u;
    const uint32_t n_owners = (args.dut_aux_cores >= 1u) ? args.dut_aux_cores : 6u;
    const uint32_t has_writer = (args.sub_mode != 0u) ? 1u : 0u;
    const uint32_t n_int = args.int_cores;
    const uint32_t total_wait_ready = n_owners + has_writer + n_int;

    if (aiv_idx >= 32u) {
        const uint32_t int_rank = aiv_idx - 32u;
        if (int_rank < n_int) {
            auto* out = reinterpret_cast<__gm__ WorkerOutSlot*>(static_cast<uintptr_t>(args.aiv_out_gm)) + aiv_idx;
            run_interferer_aiv(args, int_rank, n_int, n_victim, 0u, out);
        }
        return;
    }

    // Optional invalidating writer on aiv 10 (simulating NIC writing 64 x 64 B ready_gm lines)
    if (has_writer != 0u && aiv_idx == n_victim + n_owners) {
        auto* ready_base = reinterpret_cast<__gm__ uint64_t*>(
            static_cast<uintptr_t>(args.dut_aux_gm + 2097152ull));
        atomic_add32(&ctrl->int_ready_cnt, 1u);
        dsb_ddr();
        uint64_t val = 1ull;
        for (;;) {
            for (uint32_t s = 0u; s < 64u; ++s) {
                store64(ready_base + static_cast<uint64_t>(s) * 8ull, val);
            }
            dsb_ddr();
            ++val;
            if (load32(&ctrl->dut_done_cnt) >= n_victim) break;
            spin_cycles(128u);
        }
        return;
    }

    // 6 RX Owner pollers on [4..10)
    if (aiv_idx >= n_victim && aiv_idx < n_victim + n_owners) {
        const uint32_t oid = aiv_idx - n_victim;
        auto* out = reinterpret_cast<__gm__ WorkerOutSlot*>(static_cast<uintptr_t>(args.aiv_out_gm)) + aiv_idx;
        auto* ready_base = reinterpret_cast<__gm__ const uint64_t*>(
            static_cast<uintptr_t>(args.dut_aux_gm + 2097152ull + static_cast<uint64_t>(oid) * 4096ull));
        auto* ub_sink = reinterpret_cast<__ubuf__ uint64_t*>(ub_window);
        const uint32_t bk = args.int_backoff_cyc;

        atomic_add32(&ctrl->int_ready_cnt, 1u);
        dsb_ddr();

        const uint64_t t_start = now_cycle();
        uint64_t probes = 0ull;
        uint64_t sink = 0ull;
        for (;;) {
            asc_vf_call<vf_step3b_owner_ldcg64<>>(dim3(32, 1, 1), ready_base, ub_sink);
            pipe_fence<PIPE_V, PIPE_S>(5u);
            ++probes;
            if ((probes & 7ull) == 0ull) {
                sink ^= ub_sink[0];
                if (load32(&ctrl->dut_done_cnt) >= n_victim) break;
            }
            if (bk > 0u) spin_cycles(bk);
        }
        const uint64_t t_end = now_cycle();
        write_out_slot(out, t_start, t_end, probes * 64ull * 8ull, probes, 0ull, sink, 4u);
        return;
    }

    if (aiv_idx >= n_victim) return;

    // Victim 4 AIV copy
    auto* out = reinterpret_cast<__gm__ WorkerOutSlot*>(static_cast<uintptr_t>(args.aiv_out_gm)) + aiv_idx;
    const uint32_t rows_per_core = kBlockM / n_victim;
    const uint32_t row_begin = aiv_idx * rows_per_core;
    const asc_store_l2_cache_mode st_mode = decode_store_mode(args.store_mode);
    const uint32_t reps = (args.iters >= 1u) ? args.iters : 4u;

    const uint64_t t_start = dut_sync_start(ctrl, n_victim, total_wait_ready, 15000ull);
    for (uint32_t r = 0u; r < reps; ++r) {
        copy_routed_slice_3stage(args.dut_src_gm, args.dut_dst_gm, args.dut_aux_gm,
                                 row_begin, rows_per_core, st_mode);
    }
    const uint64_t t_end = now_cycle();
    dut_signal_done(ctrl);

    const uint64_t bidir_bytes = static_cast<uint64_t>(rows_per_core) * kRowStrideBytes * 2ull * reps;
    write_out_slot(out, t_start, t_end, bidir_bytes, 0ull, 0ull, reps, 1u);
}

}  // namespace a5_mem_bench::dev

#endif  // __CCE__
