#pragma once

// Copyright (c) 2026, MegaMoE Single-NPU Memory Contention Microbenchmark Suite.
// Step 0:
//   - 0a (kStep0a_ProbeCalib): Calibrate exact GB/s of Probes A, B, C, D, N across core counts.
//   - 0b (kStep0b_L2CapSweep): 16 AIV NORMAL_FIRST_VICTIM write sweep (16..80 MiB).
//   - 0c (kStep0c_L2CapReadback): TRUE L2 capacity cliff measurement!
//       Phase 1: 16 AIVs write S MiB (8..128 MiB) using NORMAL_LAST_VICTIM into fresh GM.
//       Phase 2: Immediately, ALL 32 AICs stream-read back all S MiB via copy_gm_to_l1
//                (128 x 256, NORMAL_LAST_VICTIM). Because 32 AICs pull ~4+ TB/s from L2 vs
//                ~2.5 TB/s from HBM (no 82 GB/s AIV cap!), the exact S where readback BW drops
//                sharply pinpoints Ascend A5's true physical L2 effective capacity!

#ifdef __CCE__

#include <cstdint>
#include <deep_gemm/ascend.hpp>

#include "bench_common.hpp"
#include "device_primitives.hpp"
#include "interferers.hpp"

namespace a5_mem_bench::dev {

__aicore__ inline void run_step0a_probe_calib(const BenchArgs& args, uint32_t aiv_idx) {
    if (aiv_idx >= args.int_cores) return;
    auto* out = reinterpret_cast<__gm__ WorkerOutSlot*>(static_cast<uintptr_t>(args.aiv_out_gm)) + aiv_idx;
    const uint32_t iters = (args.iters >= 4u) ? args.iters : 64u;
    run_interferer_aiv(args, aiv_idx, args.int_cores, 0u, iters, out);
}

__aicore__ inline void run_step0b_l2_cap_sweep(const BenchArgs& args, uint32_t aiv_idx) {
    const uint32_t n_dut = args.dut_cores;
    if (aiv_idx >= n_dut || n_dut == 0u) return;

    auto* ctrl = reinterpret_cast<__gm__ BenchSyncCtrl*>(static_cast<uintptr_t>(args.sync_ctrl_gm));
    auto* out = reinterpret_cast<__gm__ WorkerOutSlot*>(static_cast<uintptr_t>(args.aiv_out_gm)) + aiv_idx;

    constexpr uint32_t kChunk = kProbeChunkBytes;  // 64 KiB
    auto* ub0 = reinterpret_cast<__ubuf__ uint8_t*>(0u);
    auto* ub1 = reinterpret_cast<__ubuf__ uint8_t*>(kChunk);

    deep_gemm::copy_gm_to_ub(ub0, reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(args.int_hot_l2_gm)),
                             1u, kChunk, kChunk, asc_load_l2_cache_mode::NOTALLOC_DROP);
    deep_gemm::copy_gm_to_ub(ub1, reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(args.int_hot_l2_gm)),
                             1u, kChunk, kChunk, asc_load_l2_cache_mode::NOTALLOC_DROP);
    pipe_fence<PIPE_MTE2, PIPE_MTE3>(5u);

    const uint64_t total_chunks = args.sweep_bytes / kChunk;
    const uint64_t my_chunks = (total_chunks + n_dut - 1ull - aiv_idx) / n_dut;
    if (my_chunks == 0ull) {
        (void)dut_sync_start(ctrl, n_dut, 0u, 15000ull);
        write_out_slot(out, 0ull, 0ull, 0ull, 0ull, 0ull, 0ull, 1u);
        return;
    }

    const asc_store_l2_cache_mode st_mode = decode_store_mode(args.store_mode);
    const uint64_t base_dst = args.int_buf_b_gm;

    constexpr PipeEvent<PIPE_MTE3, PIPE_S> ev_done{0u};
    constexpr PipeEvent<PIPE_S, PIPE_MTE3> ev_free{2u};
    notify<PIPE_S, PIPE_MTE3>(ev_free, 0u);
    notify<PIPE_S, PIPE_MTE3>(ev_free, 1u);

    const uint64_t t_start = dut_sync_start(ctrl, n_dut, 0u, 15000ull);

    auto issue_w = [&](uint64_t k, uint32_t st) __aicore__ {
        const uint64_t g_chunk = k * n_dut + aiv_idx;
        auto* dst = reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(base_dst + g_chunk * kChunk));
        auto* src = (st == 0u) ? ub0 : ub1;
        wait<PIPE_S, PIPE_MTE3>(ev_free, st);
        deep_gemm::copy_ub_to_gm(dst, src, 1u, kChunk, kChunk, st_mode);
        notify<PIPE_MTE3, PIPE_S>(ev_done, st);
    };

    issue_w(0ull, 0u);
    if (my_chunks >= 2ull) {
        issue_w(1ull, 1u);
        for (uint64_t k = 2ull; k < my_chunks; ++k) {
            const uint32_t st = static_cast<uint32_t>(k & 1u);
            wait<PIPE_MTE3, PIPE_S>(ev_done, st);
            notify<PIPE_S, PIPE_MTE3>(ev_free, st);
            issue_w(k, st);
        }
        wait<PIPE_MTE3, PIPE_S>(ev_done, 0u);
        notify<PIPE_S, PIPE_MTE3>(ev_free, 0u);
        wait<PIPE_MTE3, PIPE_S>(ev_done, 1u);
        notify<PIPE_S, PIPE_MTE3>(ev_free, 1u);
    } else {
        wait<PIPE_MTE3, PIPE_S>(ev_done, 0u);
        notify<PIPE_S, PIPE_MTE3>(ev_free, 0u);
    }
    wait<PIPE_S, PIPE_MTE3>(ev_free, 0u);
    wait<PIPE_S, PIPE_MTE3>(ev_free, 1u);

    asc_sync_pipe(PIPE_ALL);
    dsb_ddr();
    const uint64_t t_end = now_cycle();

    write_out_slot(out, t_start, t_end, my_chunks * kChunk, 0ull, 0ull, my_chunks, 1u);
}

// Step 0c (AIV phase): 16 or 32 AIVs write args.sweep_bytes into int_buf_b_gm via NORMAL_LAST_VICTIM,
// then release all 32 AICs to read back the ENTIRE written region at ~4+ TB/s L2 vs ~2.5 TB/s HBM.
// When args.sub_mode == 1u (pure clean-read L2 total capacity test, ZERO dirty lines), AIVs exit immediately.
__aicore__ inline void run_step0c_l2_readback_aiv(const BenchArgs& args, uint32_t aiv_idx) {
    if (args.sub_mode == 1u) return;
    const uint32_t n_prod = (args.dut_aux_cores >= 1u) ? args.dut_aux_cores : 16u;
    if (aiv_idx >= n_prod) return;

    auto* ctrl = reinterpret_cast<__gm__ BenchSyncCtrl*>(static_cast<uintptr_t>(args.sync_ctrl_gm));
    auto* out = reinterpret_cast<__gm__ WorkerOutSlot*>(static_cast<uintptr_t>(args.aiv_out_gm)) + aiv_idx;

    constexpr uint32_t kChunk = kProbeChunkBytes;  // 64 KiB
    auto* ub0 = reinterpret_cast<__ubuf__ uint8_t*>(0u);
    auto* ub1 = reinterpret_cast<__ubuf__ uint8_t*>(kChunk);

    deep_gemm::copy_gm_to_ub(ub0, reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(args.int_hot_l2_gm)),
                             1u, kChunk, kChunk, asc_load_l2_cache_mode::NOTALLOC_DROP);
    deep_gemm::copy_gm_to_ub(ub1, reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(args.int_hot_l2_gm)),
                             1u, kChunk, kChunk, asc_load_l2_cache_mode::NOTALLOC_DROP);
    pipe_fence<PIPE_MTE2, PIPE_MTE3>(5u);

    const uint64_t total_chunks = args.sweep_bytes / kChunk;
    const uint64_t my_chunks = (total_chunks + n_prod - 1ull - aiv_idx) / n_prod;
    const asc_store_l2_cache_mode st_mode = decode_store_mode(args.store_mode);
    const uint64_t base_dst = args.int_buf_b_gm;

    constexpr PipeEvent<PIPE_MTE3, PIPE_S> ev_done{0u};
    constexpr PipeEvent<PIPE_S, PIPE_MTE3> ev_free{2u};
    notify<PIPE_S, PIPE_MTE3>(ev_free, 0u);
    notify<PIPE_S, PIPE_MTE3>(ev_free, 1u);

    const uint64_t t_start = dut_sync_start(ctrl, n_prod, 0u, 15000ull);

    auto issue_w = [&](uint64_t k, uint32_t st) __aicore__ {
        const uint64_t g_chunk = k * n_prod + aiv_idx;
        auto* dst = reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(base_dst + g_chunk * kChunk));
        auto* src = (st == 0u) ? ub0 : ub1;
        wait<PIPE_S, PIPE_MTE3>(ev_free, st);
        deep_gemm::copy_ub_to_gm(dst, src, 1u, kChunk, kChunk, st_mode);
        notify<PIPE_MTE3, PIPE_S>(ev_done, st);
    };

    if (my_chunks >= 1ull) {
        issue_w(0ull, 0u);
        if (my_chunks >= 2ull) {
            issue_w(1ull, 1u);
            for (uint64_t k = 2ull; k < my_chunks; ++k) {
                const uint32_t st = static_cast<uint32_t>(k & 1u);
                wait<PIPE_MTE3, PIPE_S>(ev_done, st);
                notify<PIPE_S, PIPE_MTE3>(ev_free, st);
                issue_w(k, st);
            }
            wait<PIPE_MTE3, PIPE_S>(ev_done, 0u);
            notify<PIPE_S, PIPE_MTE3>(ev_free, 0u);
            wait<PIPE_MTE3, PIPE_S>(ev_done, 1u);
            notify<PIPE_S, PIPE_MTE3>(ev_free, 1u);
        } else {
            wait<PIPE_MTE3, PIPE_S>(ev_done, 0u);
            notify<PIPE_S, PIPE_MTE3>(ev_free, 0u);
        }
    }
    wait<PIPE_S, PIPE_MTE3>(ev_free, 0u);
    wait<PIPE_S, PIPE_MTE3>(ev_free, 1u);
    asc_sync_pipe(PIPE_ALL);
    dsb_ddr();
    const uint64_t t_end = now_cycle();

    const uint32_t prev = atomic_add32(&ctrl->producer_done_cnt, 1u);
    if (prev + 1u == n_prod) {
        store64(&ctrl->t_consumer_go_cycle, now_cycle() + 4000ull);
        dsb_ddr();
    }
    write_out_slot(out, t_start, t_end, my_chunks * kChunk, t_end - t_start, 0ull, my_chunks, 1u);
}

// Step 0c (AIC readback phase): 32 AICs read back disjoint 32 KiB tiles (128 x 256 FP8) covering
// the ENTIRE sweep_bytes.
//   - sub_mode == 0u: dirty-write readback (wait for AIV writers, then read 0..sweep_bytes)
//   - sub_mode == 1u: clean-read-only total L2 capacity (Pass 1: 32 AIC cold-read 0..sweep_bytes into L2
//                     with ZERO dirty lines -> barrier -> Pass 2: 32 AIC timed readback of 0..sweep_bytes!)
__aicore__ inline void run_step0c_l2_readback_aic(const BenchArgs& args, uint32_t aic_idx) {
    using namespace deep_gemm;
    const uint32_t n_aic = (args.dut_cores >= 1u) ? args.dut_cores : kMaxAICores;
    if (aic_idx >= n_aic) return;

    auto* ctrl = reinterpret_cast<__gm__ BenchSyncCtrl*>(static_cast<uintptr_t>(args.sync_ctrl_gm));
    auto* out = reinterpret_cast<__gm__ WorkerOutSlot*>(static_cast<uintptr_t>(args.aic_out_gm)) + aic_idx;

    constexpr uint32_t kTileBytes = kBlockM * kGmmBlockK;  // 128 * 256 = 32768 B (32 KiB)
    constexpr l1_ptr<float8_e4m3_t, Major::K> kL1{kBlockM, kGmmBlockK, 0u};
    constexpr PipeEvent<PIPE_MTE2, PIPE_S> ev_done{0u};
    constexpr PipeEvent<PIPE_S, PIPE_MTE2> ev_free{2u};

    const uint64_t total_tiles = args.sweep_bytes / kTileBytes;
    const uint64_t my_tiles = (total_tiles + n_aic - 1ull - aic_idx) / n_aic;
    const asc_load_l2_cache_mode ld_mode = decode_load_mode(args.l2_read_mode);
    const uint64_t base_src = args.int_buf_b_gm;
    const bool contig_slice = (args.sub_mode == 1u);
    const uint64_t slice_base = static_cast<uint64_t>(aic_idx) * (total_tiles / n_aic);

    auto run_read_pass = [&](asc_load_l2_cache_mode mode) __aicore__ -> uint64_t {
        notify<PIPE_S, PIPE_MTE2>(ev_free, 0u);
        notify<PIPE_S, PIPE_MTE2>(ev_free, 1u);
        const uint64_t ts = now_cycle();
        for (uint64_t k = 0ull; k < my_tiles; ++k) {
            const uint32_t st = static_cast<uint32_t>(k & 1u);
            const uint64_t g_tile = contig_slice ? (slice_base + k) : (k * n_aic + aic_idx);
            wait<PIPE_S, PIPE_MTE2>(ev_free, st);
            copy_gm_to_l1(
                kL1[st],
                gm_ptr<float8_e4m3_t, Major::K>(kGmmBlockK, static_cast<uintptr_t>(base_src + g_tile * kTileBytes)),
                kBlockM, kGmmBlockK, mode);
            notify<PIPE_MTE2, PIPE_S>(ev_done, st);
            if (k >= 1ull) {
                const uint32_t prev_st = static_cast<uint32_t>((k - 1ull) & 1u);
                wait<PIPE_MTE2, PIPE_S>(ev_done, prev_st);
                notify<PIPE_S, PIPE_MTE2>(ev_free, prev_st);
            }
        }
        if (my_tiles >= 1ull) {
            const uint32_t last_st = static_cast<uint32_t>((my_tiles - 1ull) & 1u);
            wait<PIPE_MTE2, PIPE_S>(ev_done, last_st);
            notify<PIPE_S, PIPE_MTE2>(ev_free, last_st);
        }
        wait<PIPE_S, PIPE_MTE2>(ev_free, 0u);
        wait<PIPE_S, PIPE_MTE2>(ev_free, 1u);
        asc_sync_pipe(PIPE_ALL);
        return now_cycle() - ts;
    };

    uint64_t pass1_dur = 0ull;
    if (args.sub_mode == 1u) {
        // Pure clean-read mode: Pass 1 warms 0..sweep_bytes into L2 with ZERO dirty lines
        (void)dut_sync_start(ctrl, n_aic, 0u, 15000ull);
        if (args.l2_read_mode != 2u) {
            pass1_dur = run_read_pass(asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
        }
        const uint32_t prev = atomic_add32(&ctrl->producer_done_cnt, 1u);
        if (prev + 1u == n_aic) {
            store64(&ctrl->t_consumer_go_cycle, now_cycle() + 4000ull);
            dsb_ddr();
        }
    }

    uint64_t t_go = 0ull;
    while ((t_go = load64(&ctrl->t_consumer_go_cycle)) == 0ull) {
        spin_cycles(32u);
    }
    while (now_cycle() < t_go) {}

    const uint64_t t_start = now_cycle();
    const uint64_t pass2_dur = run_read_pass(ld_mode);
    const uint64_t t_end = t_start + pass2_dur;

    write_out_slot(out, t_start, t_end, my_tiles * kTileBytes, pass1_dur, pass2_dur, my_tiles, 3u);
}

}  // namespace a5_mem_bench::dev

#endif  // __CCE__
