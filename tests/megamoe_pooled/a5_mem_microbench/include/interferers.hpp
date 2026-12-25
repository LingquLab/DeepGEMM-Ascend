#pragma once

// Copyright (c) 2026, MegaMoE Single-NPU Memory Contention Microbenchmark Suite.
// Four clean, pipelined interference probes (plus NIC dual-HBM simulator) using
// 2-stage UB ping-pong (2 x 64 KiB = 128 KiB <= 160 KiB safe UB budget) with
// exact PipeEvent notify/wait so probes NEVER bottleneck on implementation stalls.

#ifdef __CCE__

#include <cstdint>
#include <deep_gemm/ascend.hpp>

#include "bench_common.hpp"
#include "device_primitives.hpp"

namespace a5_mem_bench::dev {

inline constexpr uint32_t kProbeChunkBytes = 65536u;       // 64 KiB contiguous burst
inline constexpr uint32_t kProbeHotRegionBytes = 4194304u; // 4 MiB hot L2 working set
inline constexpr uint32_t kProbeEvictBytes = 67108864u;    // 64 MiB streaming write-evict ring

// Run a single steady-state interferer AIV core.
// - Prewarms for 16 chunks (for Probe C, ensures 4 MiB is hot in L2 before DUT starts).
// - Signals ctrl->int_ready_cnt once in steady state.
// - Keeps running at full pipelined speed until ctrl->dut_done_cnt >= dut_stop_target
//   (or fixed_iters > 0 for Step 0a self-calibration).
// - Records its own actual bytes_moved and active duration so Host reports live GB/s!
__aicore__ inline void run_interferer_aiv(
    const BenchArgs& args,
    uint32_t int_rank,
    uint32_t int_cores,
    uint32_t dut_stop_target,
    uint32_t fixed_iters,
    __gm__ WorkerOutSlot* out_slot
) {
    const auto probe = static_cast<ProbeKind>(args.int_probe);
    if (probe == ProbeKind::kNone || int_cores == 0u) return;

    auto* ctrl = reinterpret_cast<__gm__ BenchSyncCtrl*>(static_cast<uintptr_t>(args.sync_ctrl_gm));
    auto* ub0 = reinterpret_cast<__ubuf__ uint8_t*>(0u);
    auto* ub1 = reinterpret_cast<__ubuf__ uint8_t*>(kProbeChunkBytes);

    // Probe N splits interferer cores 50/50 between pure HBM read and pure HBM write
    // to faithfully mirror 64P URMA NIC bidirectional HBM load (~225 R + ~225 W GB/s).
    ProbeKind eff_probe = probe;
    uint32_t sub_rank = int_rank;
    uint32_t sub_cores = int_cores;
    if (probe == ProbeKind::kProbeN_NicSim) {
        if ((int_rank & 1u) == 0u) {
            eff_probe = ProbeKind::kProbeA_HbmRead;
            sub_rank = int_rank >> 1u;
            sub_cores = (int_cores + 1u) >> 1u;
        } else {
            eff_probe = ProbeKind::kProbeB_HbmWrite;
            sub_rank = int_rank >> 1u;
            sub_cores = int_cores >> 1u;
        }
        if (sub_cores == 0u) sub_cores = 1u;
    }

    const bool is_write =
        (eff_probe == ProbeKind::kProbeB_HbmWrite || eff_probe == ProbeKind::kProbeD_L2WriteEvict);
    const asc_load_l2_cache_mode ld_mode =
        (eff_probe == ProbeKind::kProbeC_L2HotRead)
            ? asc_load_l2_cache_mode::NORMAL_LAST_VICTIM
            : asc_load_l2_cache_mode::NOTALLOC_DROP;
    const asc_store_l2_cache_mode st_mode =
        (eff_probe == ProbeKind::kProbeD_L2WriteEvict)
            ? asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM
            : asc_store_l2_cache_mode::NOTALLOC_CLEAN;

    uint64_t base_addr = args.int_buf_a_gm;
    uint64_t ring_bytes = args.int_buf_bytes;
    if (eff_probe == ProbeKind::kProbeB_HbmWrite) {
        base_addr = args.int_buf_b_gm;
    } else if (eff_probe == ProbeKind::kProbeC_L2HotRead) {
        base_addr = args.int_hot_l2_gm;
        ring_bytes = kProbeHotRegionBytes;
    } else if (eff_probe == ProbeKind::kProbeD_L2WriteEvict) {
        base_addr = args.int_buf_b_gm;
        if (ring_bytes > kProbeEvictBytes) ring_bytes = kProbeEvictBytes;
    }

    // Disjoint per-core slice inside the ring so interferer cores do not collide on identical lines
    const uint64_t total_chunks = ring_bytes / kProbeChunkBytes;
    const uint64_t slice_chunks = (total_chunks >= sub_cores) ? (total_chunks / sub_cores) : 1ull;
    const uint64_t my_chunk_base = (static_cast<uint64_t>(sub_rank) * slice_chunks) % total_chunks;

    // For write probes, seed UB once from GM so UB contains deterministic non-zero payload
    if (is_write) {
        deep_gemm::copy_gm_to_ub(ub0, reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(args.int_hot_l2_gm)),
                                 1u, kProbeChunkBytes, kProbeChunkBytes, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
        deep_gemm::copy_gm_to_ub(ub1, reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(args.int_hot_l2_gm)),
                                 1u, kProbeChunkBytes, kProbeChunkBytes, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
        pipe_fence<PIPE_MTE2, PIPE_MTE3>(5u);
    }

    // 2-stage ping-pong events:
    //   Read probes:  MTE2 -> S (ev 0, 1) and S -> MTE2 (ev 2, 3)
    //   Write probes: MTE3 -> S (ev 0, 1) and S -> MTE3 (ev 2, 3)
    constexpr PipeEvent<PIPE_MTE2, PIPE_S> ev_r_done{0u};
    constexpr PipeEvent<PIPE_S, PIPE_MTE2> ev_r_free{2u};
    constexpr PipeEvent<PIPE_MTE3, PIPE_S> ev_w_done{0u};
    constexpr PipeEvent<PIPE_S, PIPE_MTE3> ev_w_free{2u};

    if (!is_write) {
        notify<PIPE_S, PIPE_MTE2>(ev_r_free, 0u);
        notify<PIPE_S, PIPE_MTE2>(ev_r_free, 1u);
    } else {
        notify<PIPE_S, PIPE_MTE3>(ev_w_free, 0u);
        notify<PIPE_S, PIPE_MTE3>(ev_w_free, 1u);
    }

    auto issue_one = [&](uint64_t step, uint32_t st) __aicore__ {
        const uint64_t cidx = my_chunk_base + (step % slice_chunks);
        auto* gm_ptr = reinterpret_cast<__gm__ uint8_t*>(
            static_cast<uintptr_t>(base_addr + cidx * kProbeChunkBytes));
        auto* ub_ptr = (st == 0u) ? ub0 : ub1;
        if (!is_write) {
            wait<PIPE_S, PIPE_MTE2>(ev_r_free, st);
            deep_gemm::copy_gm_to_ub(ub_ptr, gm_ptr, 1u, kProbeChunkBytes, kProbeChunkBytes, ld_mode);
            notify<PIPE_MTE2, PIPE_S>(ev_r_done, st);
        } else {
            wait<PIPE_S, PIPE_MTE3>(ev_w_free, st);
            deep_gemm::copy_ub_to_gm(gm_ptr, ub_ptr, 1u, kProbeChunkBytes, kProbeChunkBytes, st_mode);
            notify<PIPE_MTE3, PIPE_S>(ev_w_done, st);
        }
    };

    auto retire_one = [&](uint32_t st) __aicore__ {
        if (!is_write) {
            wait<PIPE_MTE2, PIPE_S>(ev_r_done, st);
            notify<PIPE_S, PIPE_MTE2>(ev_r_free, st);
        } else {
            wait<PIPE_MTE3, PIPE_S>(ev_w_done, st);
            notify<PIPE_S, PIPE_MTE3>(ev_w_free, st);
        }
    };

    // Prewarm phase: fill 2-stage pipeline and warm L2 (for Probe C, cover entire slice at least twice)
    const uint64_t warmup_steps =
        (eff_probe == ProbeKind::kProbeC_L2HotRead) ? (slice_chunks * 2ull + 8ull) : 16ull;
    uint64_t step = 0ull;
    issue_one(step++, 0u);
    issue_one(step++, 1u);
    for (uint64_t w = 2ull; w < warmup_steps; ++w) {
        const uint32_t st = static_cast<uint32_t>(w & 1u);
        retire_one(st);
        issue_one(step++, st);
    }

    // Signal ready to DUT cores (or align for Step 0a fixed-iter calibration)
    uint64_t t_meas_start = 0ull;
    uint64_t meas_chunks = 0ull;
    const uint32_t pace = args.int_backoff_cyc;

    if (fixed_iters > 0u) {
        // Step 0a calibration: drain warmup, synchronize all interferer cores at t_go, run fixed_iters
        retire_one(0u);
        retire_one(1u);
        asc_sync_pipe(PIPE_ALL);
        t_meas_start = dut_sync_start(ctrl, int_cores, 0u, 15000ull);
        issue_one(step++, 0u);
        issue_one(step++, 1u);
        for (uint64_t k = 2ull; k < fixed_iters; ++k) {
            const uint32_t st = static_cast<uint32_t>(k & 1u);
            retire_one(st);
            if (pace > 0u) spin_cycles(pace);
            issue_one(step++, st);
        }
        retire_one(0u);
        retire_one(1u);
        // Consume both trailing ev_free tokens for exact 1:1 hardware event balance
        if (!is_write) {
            wait<PIPE_S, PIPE_MTE2>(ev_r_free, 0u);
            wait<PIPE_S, PIPE_MTE2>(ev_r_free, 1u);
        } else {
            wait<PIPE_S, PIPE_MTE3>(ev_w_free, 0u);
            wait<PIPE_S, PIPE_MTE3>(ev_w_free, 1u);
        }
        asc_sync_pipe(PIPE_ALL);
        const uint64_t t_meas_end = now_cycle();
        meas_chunks = fixed_iters;
        write_out_slot(out_slot, t_meas_start, t_meas_end,
                       meas_chunks * kProbeChunkBytes, 0ull, 0ull, step, 2u);
        return;
    }

    // Steady-state interferer mode: announce readiness, keep streaming until all DUT cores finish
    atomic_add32(&ctrl->int_ready_cnt, 1u);
    dsb_ddr();
    t_meas_start = now_cycle();

    for (;;) {
        const uint32_t st = static_cast<uint32_t>(step & 1u);
        retire_one(st);
        ++meas_chunks;
        if (pace > 0u) spin_cycles(pace);
        // Check stop only every 8 chunks (~512 KiB) so polling adds <0.5% overhead
        if ((meas_chunks & 7ull) == 0ull) {
            if (load32(&ctrl->dut_done_cnt) >= dut_stop_target) {
                // Retire the remaining in-flight stage cleanly
                retire_one(st ^ 1u);
                ++meas_chunks;
                break;
            }
        }
        issue_one(step++, st);
    }

    // Consume both trailing ev_free tokens for exact 1:1 hardware event balance
    if (!is_write) {
        wait<PIPE_S, PIPE_MTE2>(ev_r_free, 0u);
        wait<PIPE_S, PIPE_MTE2>(ev_r_free, 1u);
    } else {
        wait<PIPE_S, PIPE_MTE3>(ev_w_free, 0u);
        wait<PIPE_S, PIPE_MTE3>(ev_w_free, 1u);
    }
    asc_sync_pipe(PIPE_ALL);
    const uint64_t t_meas_end = now_cycle();
    write_out_slot(out_slot, t_meas_start, t_meas_end,
                   meas_chunks * kProbeChunkBytes, 0ull, 0ull, step, 2u);
}

}  // namespace a5_mem_bench::dev

#endif  // __CCE__
