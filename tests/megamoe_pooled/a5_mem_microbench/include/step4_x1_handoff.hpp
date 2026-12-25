#pragma once

// Copyright (c) 2026, MegaMoE Single-NPU Memory Contention Microbenchmark Suite.
// Step 4: Core Data-Plane Producer (AIV X1/SF1 copy) & Consumer (AIC GMM1 left-matrix read).
//   - 4a / 4b (kStep4a_X1Copy):
//       1:1 mirror of commit 8c5164f mte_copy_routed_block_payload:
//       128 rows x 5280 B (H=5120, sf=160), 3-stage UB ring (COPY_ROWS=4 -> 3 x 21120 B = 63.36 KiB),
//       MTE2 NOTALLOC_DROP read -> two strided asc_copy_ub2gm_align writes to X1 and SF1 using StoreMode
//       (M0=WTShare, M1=NORMAL_LAST_VICTIM, M2=NOTALLOC_CLEAN, M3=NORMAL_FIRST_VICTIM).
//       Supports K = 1,2,4,8 helpers/block, num_blocks = 1..6 concurrent blocks, and Probes A/B/C/D/N.
//   - 4c (kStep4c_X1HandoffGmm):
//       True cross-domain AIV Producer -> optional gap (0 or 25 us + Probe D flush) -> K_aic AIC Consumer.
//       AIC reads the 128 x 5120 X1 (640 KiB) + SF1 (20 KiB) via 20 K-steps of copy_gm_to_l1 (128x256)
//       + copy_gm_to_l1_mx, matching gmm_kernel.hpp:499!
//       sub_mode == 0: All K_aic AICs read concurrently.
//       sub_mode == 1: AIC 0 prefetches X1/SF1 once (HBM -> L2), then AICs 1..K_aic-1 read concurrently.

#ifdef __CCE__

#include <cstdint>
#include <deep_gemm/ascend.hpp>

#include "bench_common.hpp"
#include "device_primitives.hpp"
#include "interferers.hpp"

namespace a5_mem_bench::dev {

inline constexpr uint32_t kS4StageBytes = kCopyRowsPerStage * kRowStrideBytes;  // 4 * 5280 = 21120 B (32B aligned)

// Shared 3-stage COPY_ROWS=4 helper copying [row_begin, row_begin + num_rows) of block blk_id
// from interleaved inbox (5280 B/row, NOTALLOC_DROP) to split X1 (5120 B/row) + SF1 (160 B/row).
__aicore__ inline void copy_routed_slice_3stage(
    uint64_t inbox_blk_base,
    uint64_t x1_blk_base,
    uint64_t sf1_blk_base,
    uint32_t row_begin,
    uint32_t num_rows,
    asc_store_l2_cache_mode st_mode
) {
    if (num_rows == 0u) return;

    constexpr PipeEvent<PIPE_MTE2, PIPE_MTE3> ev_full{0u};   // stages 0, 1, 2
    constexpr PipeEvent<PIPE_MTE3, PIPE_MTE2> ev_empty{3u};  // stages 3, 4, 5
    for (uint32_t s = 0u; s < kCopyStages; ++s) {
        notify<PIPE_MTE3, PIPE_MTE2>(ev_empty, s);
    }

    uint32_t st = 0u;
    uint32_t m = 0u;
    while (m < num_rows) {
        const uint32_t pack = (num_rows - m < kCopyRowsPerStage) ? (num_rows - m) : kCopyRowsPerStage;
        const uint32_t r0 = row_begin + m;
        auto* ub_st = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(st * kS4StageBytes));

        wait<PIPE_MTE3, PIPE_MTE2>(ev_empty, st);
        const uint32_t in_bytes = pack * kRowStrideBytes;
        deep_gemm::copy_gm_to_ub(
            ub_st,
            reinterpret_cast<__gm__ uint8_t*>(
                static_cast<uintptr_t>(inbox_blk_base + static_cast<uint64_t>(r0) * kRowStrideBytes)),
            1u, in_bytes, in_bytes, asc_load_l2_cache_mode::NOTALLOC_DROP);
        notify<PIPE_MTE2, PIPE_MTE3>(ev_full, st);

        wait<PIPE_MTE2, PIPE_MTE3>(ev_full, st);
        asc_copy_ub2gm_align(
            reinterpret_cast<__gm__ uint8_t*>(
                static_cast<uintptr_t>(x1_blk_base + static_cast<uint64_t>(r0) * kHidden)),
            ub_st, pack, kHidden, st_mode, kHidden, kRowStrideBytes);
        asc_copy_ub2gm_align(
            reinterpret_cast<__gm__ uint8_t*>(
                static_cast<uintptr_t>(sf1_blk_base + static_cast<uint64_t>(r0) * kSfBytes)),
            ub_st + kHidden, pack, kSfBytes, st_mode, kSfBytes, kRowStrideBytes);
        notify<PIPE_MTE3, PIPE_MTE2>(ev_empty, st);

        st = (st + 1u == kCopyStages) ? 0u : (st + 1u);
        m += pack;
    }

    // Consume all 3 trailing ev_empty tokens (exact 1:1 balance, drains all MTE3 writes)
    for (uint32_t s = 0u; s < kCopyStages; ++s) {
        wait<PIPE_MTE3, PIPE_MTE2>(ev_empty, s);
    }
    pipe_fence<PIPE_MTE3, PIPE_S>(6u);
    dsb_ddr();
}

// Step 4a / 4b: Pure Producer AIV copy under self-scaling (K=1..8, num_blocks=1..6) & Probes A/B/C/D/N.
__aicore__ inline void run_step4a_x1_copy_aiv(const BenchArgs& args, uint32_t aiv_idx) {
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

    const uint32_t n_blks = (args.num_blocks >= 1u) ? args.num_blocks : 1u;
    const uint32_t k_per_blk = (n_dut >= n_blks) ? (n_dut / n_blks) : 1u;
    const uint32_t blk_id = aiv_idx / k_per_blk;
    const uint32_t sub_id = aiv_idx % k_per_blk;

    const uint32_t rows_per_core = kBlockM / k_per_blk;
    const uint32_t row_begin = sub_id * rows_per_core;
    const uint32_t num_rows = (sub_id + 1u == k_per_blk) ? (kBlockM - row_begin) : rows_per_core;

    const uint64_t inbox_blk = args.dut_src_gm + static_cast<uint64_t>(blk_id) * kBlockPayloadBytes;
    const uint64_t x1_blk = args.dut_dst_gm + static_cast<uint64_t>(blk_id) * kBlockXBytes;
    const uint64_t sf1_blk = args.dut_aux_gm + static_cast<uint64_t>(blk_id) * kBlockSfBytes;
    const asc_store_l2_cache_mode st_mode = decode_store_mode(args.store_mode);

    const uint64_t t_start = dut_sync_start(ctrl, n_dut, n_int, 15000ull);
    copy_routed_slice_3stage(inbox_blk, x1_blk, sf1_blk, row_begin, num_rows, st_mode);
    const uint64_t t_end = now_cycle();

    dut_signal_done(ctrl);
    // Bidirectional bytes: read (num_rows * 5280) + write (num_rows * 5280)
    const uint64_t bidir_bytes = static_cast<uint64_t>(num_rows) * kRowStrideBytes * 2ull;
    write_out_slot(out, t_start, t_end, bidir_bytes, 0ull, 0ull, blk_id, 1u);
}

// Step 4c (AIV side): 4 Producer AIVs (aiv 0..3) write 1 block (660 KiB) into X1/SF1,
// then optionally run Probe D L2 eviction on aiv [32..32+n_int) during args.delay_us before AICs read.
__aicore__ inline void run_step4c_handoff_aiv(const BenchArgs& args, uint32_t aiv_idx) {
    auto* ctrl = reinterpret_cast<__gm__ BenchSyncCtrl*>(static_cast<uintptr_t>(args.sync_ctrl_gm));
    const uint32_t n_prod = (args.dut_aux_cores >= 1u) ? args.dut_aux_cores : 4u;
    const uint32_t n_aic = args.dut_cores;
    const uint32_t n_int = args.int_cores;

    // Optional interferer / gap-flusher AIVs on [32, 32 + n_int)
    if (aiv_idx >= 32u) {
        const uint32_t int_rank = aiv_idx - 32u;
        if (int_rank < n_int) {
            auto* out = reinterpret_cast<__gm__ WorkerOutSlot*>(static_cast<uintptr_t>(args.aiv_out_gm)) + aiv_idx;
            if (args.flush_during_gap != 0u) {
                // Wait until Producer AIVs finish writing X1/SF1, then blast Probe D writes during the gap
                while (load32(&ctrl->producer_done_cnt) < n_prod) {
                    spin_cycles(32u);
                }
                // Stop when all AIC consumers finish (dut_done_cnt == n_aic)
                run_interferer_aiv(args, int_rank, n_int, n_aic, 0u, out);
            } else {
                // Continuous background interferer throughout both Producer & Consumer
                run_interferer_aiv(args, int_rank, n_int, n_aic, 0u, out);
            }
        }
        return;
    }

    if (aiv_idx >= n_prod) return;

    auto* out = reinterpret_cast<__gm__ WorkerOutSlot*>(static_cast<uintptr_t>(args.aiv_out_gm)) + aiv_idx;
    const uint32_t rows_per_core = kBlockM / n_prod;
    const uint32_t row_begin = aiv_idx * rows_per_core;
    const uint32_t num_rows = (aiv_idx + 1u == n_prod) ? (kBlockM - row_begin) : rows_per_core;
    const asc_store_l2_cache_mode st_mode = decode_store_mode(args.store_mode);

    // Wait for continuous interferer only if flush_during_gap == 0
    const uint32_t wait_int = (args.flush_during_gap == 0u) ? n_int : 0u;
    const uint64_t t_start = dut_sync_start(ctrl, n_prod, wait_int, 15000ull);

    copy_routed_slice_3stage(args.dut_src_gm, args.dut_dst_gm, args.dut_aux_gm,
                             row_begin, num_rows, st_mode);
    const uint64_t t_end = now_cycle();

    const uint32_t prev = atomic_add32(&ctrl->producer_done_cnt, 1u);
    if (prev + 1u == n_prod) {
        const uint64_t gap_cyc = static_cast<uint64_t>(args.delay_us) * kCyclesPerUs + 2000ull;
        store64(&ctrl->t_consumer_go_cycle, now_cycle() + gap_cyc);
        dsb_ddr();
    }

    const uint64_t bidir_bytes = static_cast<uint64_t>(num_rows) * kRowStrideBytes * 2ull;
    write_out_slot(out, t_start, t_end, bidir_bytes, t_end - t_start, 0ull, 0ull, 1u);
}

// Helper: AIC reads full 128 x 5120 X1 (640 KiB) + 128 x 160 SF1 (20 KiB) into L1 via
// 20 K-steps of kBlockM=128, kBlockK=256 (2-stage L1 double-buffered, matches gmm_kernel.hpp:499!).
__aicore__ inline void aic_read_x1_block_l1(
    uint64_t x1_gm,
    uint64_t sf1_gm,
    asc_load_l2_cache_mode ld_mode
) {
    using namespace deep_gemm;
    constexpr uint32_t kStages = 2u;
    constexpr l1_ptr<float8_e4m3_t, Major::K> kL1A{kBlockM, kGmmBlockK, 0u};
    constexpr l1_ptr<int16_t> kL1SFA{kBlockM, 4u, kL1A.offset(kStages)};  // 256/64 = 4 SF pairs/chunk

    constexpr PipeEvent<PIPE_MTE2, PIPE_S> ev_done{0u};  // 0, 1
    constexpr PipeEvent<PIPE_S, PIPE_MTE2> ev_free{2u};  // 2, 3
    notify<PIPE_S, PIPE_MTE2>(ev_free, 0u);
    notify<PIPE_S, PIPE_MTE2>(ev_free, 1u);

    for (uint32_t k_step = 0u; k_step < kGmmKSteps; ++k_step) {
        const uint32_t st = k_step & 1u;
        const uint32_t k_idx = k_step * kGmmBlockK;
        const uint32_t sf_pair_idx = k_idx / 64u;

        wait<PIPE_S, PIPE_MTE2>(ev_free, st);
        copy_gm_to_l1(
            kL1A[st],
            gm_ptr<float8_e4m3_t, Major::K>(kHidden, static_cast<uintptr_t>(x1_gm + k_idx)),
            kBlockM, kGmmBlockK, ld_mode);
        copy_gm_to_l1_mx(
            kL1SFA[st],
            gm_ptr<int16_t, Major::K>(kSfBytes / 2u, static_cast<uintptr_t>(sf1_gm + sf_pair_idx * 2u)),
            kBlockM, 4u, ld_mode);
        notify<PIPE_MTE2, PIPE_S>(ev_done, st);

        if (k_step >= 1u) {
            const uint32_t prev_st = (k_step - 1u) & 1u;
            wait<PIPE_MTE2, PIPE_S>(ev_done, prev_st);
            notify<PIPE_S, PIPE_MTE2>(ev_free, prev_st);
        }
    }
    // Drain final in-flight stage and consume both ev_free tokens
    const uint32_t last_st = (kGmmKSteps - 1u) & 1u;
    wait<PIPE_MTE2, PIPE_S>(ev_done, last_st);
    notify<PIPE_S, PIPE_MTE2>(ev_free, last_st);
    wait<PIPE_S, PIPE_MTE2>(ev_free, 0u);
    wait<PIPE_S, PIPE_MTE2>(ev_free, 1u);
    asc_sync_pipe(PIPE_ALL);
}

// Step 4c (AIC side): K_aic AIC cores read the left-matrix X1/SF1 block after Producer AIV finishes.
__aicore__ inline void run_step4c_handoff_aic(const BenchArgs& args, uint32_t aic_idx) {
    const uint32_t n_aic = args.dut_cores;
    if (aic_idx >= n_aic || n_aic == 0u) return;

    auto* ctrl = reinterpret_cast<__gm__ BenchSyncCtrl*>(static_cast<uintptr_t>(args.sync_ctrl_gm));
    auto* out = reinterpret_cast<__gm__ WorkerOutSlot*>(static_cast<uintptr_t>(args.aic_out_gm)) + aic_idx;
    const asc_load_l2_cache_mode ld_mode = decode_load_mode(args.l2_read_mode);

    // Wait for Producer AIVs to publish t_consumer_go_cycle, then spin ONLY on local clock
    uint64_t t_go = 0ull;
    while ((t_go = load64(&ctrl->t_consumer_go_cycle)) == 0ull) {
        spin_cycles(32u);
    }
    while (now_cycle() < t_go) {}

    uint64_t t_start = 0ull;
    uint64_t t_end = 0ull;
    uint64_t aux_a = 0ull;
    uint64_t aux_b = 0ull;

    if (args.sub_mode == 1u && n_aic > 1u) {
        // Prefetch-once then concurrent reuse:
        //   AIC 0 reads X1/SF1 first (pulling HBM -> L2), then wakes AICs 1..n_aic-1!
        if (aic_idx == 0u) {
            t_start = now_cycle();
            aic_read_x1_block_l1(args.dut_dst_gm, args.dut_aux_gm, ld_mode);
            t_end = now_cycle();
            aux_a = t_end - t_start;
            store32(&ctrl->consumer_ready_cnt, 1u);
            dsb_ddr();
        } else {
            while (load32(&ctrl->consumer_ready_cnt) == 0u) {
                spin_cycles(16u);
            }
            t_start = now_cycle();
            aic_read_x1_block_l1(args.dut_dst_gm, args.dut_aux_gm, ld_mode);
            t_end = now_cycle();
            aux_b = t_end - t_start;
        }
    } else {
        // Concurrent launch: all K_aic AIC cores read the same 660 KiB X1/SF1 block simultaneously
        t_start = now_cycle();
        aic_read_x1_block_l1(args.dut_dst_gm, args.dut_aux_gm, ld_mode);
        t_end = now_cycle();
        aux_b = t_end - t_start;
    }

    dut_signal_done(ctrl);
    write_out_slot(out, t_start, t_end, kBlockPayloadBytes, aux_a, aux_b, aic_idx, 3u);
}

// Fragmented 1-row-at-a-time MTE2 read (run_len=1 worst case for 64P multi-src inbox)
// with 3-stage COPY_ROWS=4 UB ring and identical strided X1/SF1 MTE3 writes.
__aicore__ inline void copy_routed_slice_3stage_frag1(
    uint64_t inbox_blk_base,
    uint64_t x1_blk_base,
    uint64_t sf1_blk_base,
    uint32_t row_begin,
    uint32_t num_rows,
    asc_store_l2_cache_mode st_mode
) {
    if (num_rows == 0u) return;

    constexpr PipeEvent<PIPE_MTE2, PIPE_MTE3> ev_full{0u};
    constexpr PipeEvent<PIPE_MTE3, PIPE_MTE2> ev_empty{3u};
    for (uint32_t s = 0u; s < kCopyStages; ++s) {
        notify<PIPE_MTE3, PIPE_MTE2>(ev_empty, s);
    }

    uint32_t st = 0u;
    uint32_t m = 0u;
    while (m < num_rows) {
        const uint32_t pack = (num_rows - m < kCopyRowsPerStage) ? (num_rows - m) : kCopyRowsPerStage;
        const uint32_t r0 = row_begin + m;
        auto* ub_st = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(st * kS4StageBytes));

        wait<PIPE_MTE3, PIPE_MTE2>(ev_empty, st);
        // Issue 1 row (5280 B) per MTE2 with non-contiguous src jump to model fragmented 64P inbox
        for (uint32_t j = 0u; j < pack; ++j) {
            const uint64_t src_row = static_cast<uint64_t>(r0 + j) * 5u;  // 5-row stride breaks contiguity
            deep_gemm::copy_gm_to_ub(
                ub_st + static_cast<uint64_t>(j) * kRowStrideBytes,
                reinterpret_cast<__gm__ uint8_t*>(
                    static_cast<uintptr_t>(inbox_blk_base + (src_row & 1023ull) * kRowStrideBytes)),
                1u, kRowStrideBytes, kRowStrideBytes, asc_load_l2_cache_mode::NOTALLOC_DROP);
        }
        notify<PIPE_MTE2, PIPE_MTE3>(ev_full, st);

        wait<PIPE_MTE2, PIPE_MTE3>(ev_full, st);
        asc_copy_ub2gm_align(
            reinterpret_cast<__gm__ uint8_t*>(
                static_cast<uintptr_t>(x1_blk_base + static_cast<uint64_t>(r0) * kHidden)),
            ub_st, pack, kHidden, st_mode, kHidden, kRowStrideBytes);
        asc_copy_ub2gm_align(
            reinterpret_cast<__gm__ uint8_t*>(
                static_cast<uintptr_t>(sf1_blk_base + static_cast<uint64_t>(r0) * kSfBytes)),
            ub_st + kHidden, pack, kSfBytes, st_mode, kSfBytes, kRowStrideBytes);
        notify<PIPE_MTE3, PIPE_MTE2>(ev_empty, st);

        st = (st + 1u == kCopyStages) ? 0u : (st + 1u);
        m += pack;
    }

    for (uint32_t s = 0u; s < kCopyStages; ++s) {
        wait<PIPE_MTE3, PIPE_MTE2>(ev_empty, s);
    }
    pipe_fence<PIPE_MTE3, PIPE_S>(6u);
    dsb_ddr();
}

// Realistic Pool W W1[0]/W1[1] interferer on w_cores (4..16) AIVs (aiv 32..32+w_cores):
// Matches weights/kernel.hpp:96-107 1:2 ratio of NOTALLOC_KEEP HBM read (32 KiB)
// + NORMAL_FIRST_VICTIM L2 write-allocate (64 KiB) in 2-stage ping-pong!
// args.sweep_bytes controls total prewarm write volume across all w_cores:
//   - 24 MiB (+ 24 MiB Pool G = 48 MiB < 64 MiB L2 cap): simulates W1[0] (non-overflow)
//   - 72 MiB (+ 24 MiB Pool G = 96 MiB > 64-80 MiB L2 cap): simulates W1[1] (dirty-evict overflow!)
__aicore__ inline void run_pool_w_sim_aiv(
    const BenchArgs& args, uint32_t w_rank, uint32_t w_cores, uint32_t dut_stop_target, __gm__ WorkerOutSlot* out_slot
) {
    auto* ctrl = reinterpret_cast<__gm__ BenchSyncCtrl*>(static_cast<uintptr_t>(args.sync_ctrl_gm));
    constexpr uint32_t kInBytes = 32768u;   // 32 KiB FP4 packed read (HBM)
    constexpr uint32_t kOutBytes = 65536u;  // 64 KiB FP8 expanded write (L2->HBM)
    // UB layout: in0[32K], in1[32K], out0[64K] -> total 128 KiB <= 160 KiB safe UB
    auto* ub_in0 = reinterpret_cast<__ubuf__ uint8_t*>(0u);
    auto* ub_in1 = reinterpret_cast<__ubuf__ uint8_t*>(kInBytes);
    auto* ub_out = reinterpret_cast<__ubuf__ uint8_t*>(2u * kInBytes);

    // Seed ub_out once
    deep_gemm::copy_gm_to_ub(ub_out, reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(args.int_hot_l2_gm)),
                             1u, kOutBytes, kOutBytes, asc_load_l2_cache_mode::NOTALLOC_DROP);
    pipe_fence<PIPE_MTE2, PIPE_MTE3>(5u);

    // Reserve [0..96 MiB) of int_buf_a (256 MiB) & int_buf_b (128 MiB) for Pool W so it can
    // stream well past the 64-80 MiB L2 capacity without colliding with NIC buffers in upper region.
    constexpr uint64_t kInRing = 96ull * 1024ull * 1024ull;   // 96 MiB packed source
    constexpr uint64_t kOutRing = 96ull * 1024ull * 1024ull;  // 96 MiB write-evict ring
    const uint64_t in_chunks = kInRing / kInBytes;
    const uint64_t out_chunks = kOutRing / kOutBytes;
    const uint64_t eff_w = (w_cores >= 1u) ? static_cast<uint64_t>(w_cores) : 16ull;
    const uint64_t in_slice = in_chunks / eff_w;
    const uint64_t out_slice = out_chunks / eff_w;
    const uint64_t my_in_base = static_cast<uint64_t>(w_rank) * in_slice;
    const uint64_t my_out_base = static_cast<uint64_t>(w_rank) * out_slice;

    constexpr PipeEvent<PIPE_MTE2, PIPE_S> ev_r_done{0u};
    constexpr PipeEvent<PIPE_S, PIPE_MTE2> ev_r_free{2u};
    constexpr PipeEvent<PIPE_MTE3, PIPE_S> ev_w_done{4u};
    constexpr PipeEvent<PIPE_S, PIPE_MTE3> ev_w_free{5u};
    notify<PIPE_S, PIPE_MTE2>(ev_r_free, 0u);
    notify<PIPE_S, PIPE_MTE2>(ev_r_free, 1u);
    notify<PIPE_S, PIPE_MTE3>(ev_w_free, 0u);

    auto issue_pair = [&](uint64_t step) __aicore__ {
        const uint32_t st = static_cast<uint32_t>(step & 1u);
        auto* src = reinterpret_cast<__gm__ uint8_t*>(
            static_cast<uintptr_t>(args.int_buf_a_gm + (my_in_base + (step % in_slice)) * kInBytes));
        auto* dst = reinterpret_cast<__gm__ uint8_t*>(
            static_cast<uintptr_t>(args.int_buf_b_gm + (my_out_base + (step % out_slice)) * kOutBytes));
        wait<PIPE_S, PIPE_MTE2>(ev_r_free, st);
        deep_gemm::copy_gm_to_ub((st == 0u) ? ub_in0 : ub_in1, src, 1u, kInBytes, kInBytes,
                                 asc_load_l2_cache_mode::NOTALLOC_KEEP);
        notify<PIPE_MTE2, PIPE_S>(ev_r_done, st);

        wait<PIPE_S, PIPE_MTE3>(ev_w_free, 0u);
        deep_gemm::copy_ub_to_gm(dst, ub_out, 1u, kOutBytes, kOutBytes,
                                 asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM);
        notify<PIPE_MTE3, PIPE_S>(ev_w_done, 0u);
    };

    const uint64_t prewarm_bytes = (args.sweep_bytes > 0ull) ? args.sweep_bytes : (24ull * 1024ull * 1024ull);
    uint64_t prewarm_steps = prewarm_bytes / (eff_w * static_cast<uint64_t>(kOutBytes));
    if (prewarm_steps < 24ull) prewarm_steps = 24ull;

    uint64_t step = 0ull;
    issue_pair(step++);
    for (uint64_t w = 1ull; w < prewarm_steps; ++w) {
        const uint32_t prev_st = static_cast<uint32_t>((w - 1ull) & 1u);
        wait<PIPE_MTE2, PIPE_S>(ev_r_done, prev_st);
        notify<PIPE_S, PIPE_MTE2>(ev_r_free, prev_st);
        wait<PIPE_MTE3, PIPE_S>(ev_w_done, 0u);
        notify<PIPE_S, PIPE_MTE3>(ev_w_free, 0u);
        issue_pair(step++);
    }

    atomic_add32(&ctrl->int_ready_cnt, 1u);
    dsb_ddr();
    const uint64_t t_start = now_cycle();
    uint64_t meas_steps = 0ull;
    for (;;) {
        const uint32_t prev_st = static_cast<uint32_t>((step - 1ull) & 1u);
        wait<PIPE_MTE2, PIPE_S>(ev_r_done, prev_st);
        notify<PIPE_S, PIPE_MTE2>(ev_r_free, prev_st);
        wait<PIPE_MTE3, PIPE_S>(ev_w_done, 0u);
        notify<PIPE_S, PIPE_MTE3>(ev_w_free, 0u);
        ++meas_steps;
        if ((meas_steps & 7ull) == 0ull) {
            if (load32(&ctrl->dut_done_cnt) >= dut_stop_target) break;
        }
        issue_pair(step++);
    }
    wait<PIPE_S, PIPE_MTE2>(ev_r_free, 0u);
    wait<PIPE_S, PIPE_MTE2>(ev_r_free, 1u);
    wait<PIPE_S, PIPE_MTE3>(ev_w_free, 0u);
    asc_sync_pipe(PIPE_ALL);
    const uint64_t t_end = now_cycle();
    write_out_slot(out_slot, t_start, t_end, meas_steps * (kInBytes + kOutBytes), 0ull, 0ull, step, 2u);
}

// Step 4d (AIC side): 32 AICs simulate SharedGMM1 (~4 TB/s L2 read) on 24 MiB hot weight working set!
__aicore__ inline void run_step4d_composite_aic(const BenchArgs& args, uint32_t aic_idx) {
    using namespace deep_gemm;
    const uint32_t cmask = args.sub_mode;
    if ((cmask & kCompBitPoolG) == 0u || aic_idx >= kMaxAICores) return;

    auto* ctrl = reinterpret_cast<__gm__ BenchSyncCtrl*>(static_cast<uintptr_t>(args.sync_ctrl_gm));
    auto* out = reinterpret_cast<__gm__ WorkerOutSlot*>(static_cast<uintptr_t>(args.aic_out_gm)) + aic_idx;

    constexpr uint32_t kTileBytes = kBlockM * kGmmBlockK;  // 32 KiB
    constexpr uint64_t kHotBytes = 24ull * 1024ull * 1024ull;  // 24 MiB SharedGMM1 W_sh1 working set
    constexpr uint64_t kTotalTiles = kHotBytes / kTileBytes;   // 768 tiles
    constexpr uint64_t kPerAic = kTotalTiles / kMaxAICores;    // 24 tiles / AIC (768 KiB/AIC)
    const uint64_t my_base = static_cast<uint64_t>(aic_idx) * kPerAic;

    constexpr l1_ptr<float8_e4m3_t, Major::K> kL1{kBlockM, kGmmBlockK, 0u};
    constexpr PipeEvent<PIPE_MTE2, PIPE_S> ev_done{0u};
    constexpr PipeEvent<PIPE_S, PIPE_MTE2> ev_free{2u};
    notify<PIPE_S, PIPE_MTE2>(ev_free, 0u);
    notify<PIPE_S, PIPE_MTE2>(ev_free, 1u);

    auto issue_t = [&](uint64_t step, uint32_t st) __aicore__ {
        const uint64_t tile_idx = my_base + (step % kPerAic);
        wait<PIPE_S, PIPE_MTE2>(ev_free, st);
        copy_gm_to_l1(
            kL1[st],
            gm_ptr<float8_e4m3_t, Major::K>(kGmmBlockK,
                static_cast<uintptr_t>(args.int_hot_l2_gm + tile_idx * kTileBytes)),
            kBlockM, kGmmBlockK, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
        notify<PIPE_MTE2, PIPE_S>(ev_done, st);
    };

    // Warm up 2 full passes over the 24 MiB working set so it is resident in L2 before DUT runs
    uint64_t step = 0ull;
    issue_t(step++, 0u);
    issue_t(step++, 1u);
    for (uint64_t w = 2ull; w < kPerAic * 2ull + 4ull; ++w) {
        const uint32_t st = static_cast<uint32_t>(w & 1u);
        wait<PIPE_MTE2, PIPE_S>(ev_done, st);
        notify<PIPE_S, PIPE_MTE2>(ev_free, st);
        issue_t(step++, st);
    }

    atomic_add32(&ctrl->int_ready_cnt, 1u);
    dsb_ddr();
    const uint64_t t_start = now_cycle();
    uint64_t meas_tiles = 0ull;
    for (;;) {
        const uint32_t st = static_cast<uint32_t>(step & 1u);
        wait<PIPE_MTE2, PIPE_S>(ev_done, st);
        notify<PIPE_S, PIPE_MTE2>(ev_free, st);
        ++meas_tiles;
        if ((meas_tiles & 15ull) == 0ull) {
            if (load32(&ctrl->dut_done_cnt) >= 4u) {
                wait<PIPE_MTE2, PIPE_S>(ev_done, st ^ 1u);
                notify<PIPE_S, PIPE_MTE2>(ev_free, st ^ 1u);
                ++meas_tiles;
                break;
            }
        }
        issue_t(step++, st);
    }
    wait<PIPE_S, PIPE_MTE2>(ev_free, 0u);
    wait<PIPE_S, PIPE_MTE2>(ev_free, 1u);
    asc_sync_pipe(PIPE_ALL);
    const uint64_t t_end = now_cycle();
    write_out_slot(out, t_start, t_end, meas_tiles * kTileBytes, 0ull, 0ull, step, 5u);
}

// Step 4d (AIV side): Faithful fused_dc32 (t=36~47 us) composite stress ladder & Pool W sweep
//   aiv [0..3]         : 4 DUT AIVs copying 1 block (128 x 5280 B)
//   aiv [4..13]        : 10 zero-backoff shared asc_load_dev pollers (when kCompBitPoll10)
//   aiv [32..32+has_w) : has_w (4..16, args.dut_aux_cores) Pool W AIV0s on core 0..15 (when kCompBitPoolW)
//   aiv [48..48+has_c) : has_c (4/8/16, args.int_cores) URMA NIC HBM R+W AIVs (when kCompBitCombine)
__aicore__ inline void run_step4d_composite_aiv(const BenchArgs& args, uint32_t aiv_idx) {
    auto* ctrl = reinterpret_cast<__gm__ BenchSyncCtrl*>(static_cast<uintptr_t>(args.sync_ctrl_gm));
    const uint32_t cmask = args.sub_mode;
    const uint32_t w_req = (args.dut_aux_cores >= 1u && args.dut_aux_cores <= 16u) ? args.dut_aux_cores : 16u;
    const uint32_t c_req = (args.int_cores >= 1u && args.int_cores <= 16u) ? args.int_cores : 16u;
    const uint32_t has_w = (cmask & kCompBitPoolW) ? w_req : 0u;
    const uint32_t has_g = (cmask & kCompBitPoolG) ? 32u : 0u;
    const uint32_t has_c = (cmask & kCompBitCombine) ? c_req : 0u;
    const uint32_t has_p = (cmask & kCompBitPoll10) ? 10u : 0u;
    const uint32_t total_int_ready = has_w + has_g + has_c + has_p;

    if (aiv_idx >= 32u && aiv_idx < 48u) {
        const uint32_t w_rank = aiv_idx - 32u;
        if (w_rank < has_w) {
            auto* out = reinterpret_cast<__gm__ WorkerOutSlot*>(static_cast<uintptr_t>(args.aiv_out_gm)) + aiv_idx;
            run_pool_w_sim_aiv(args, w_rank, has_w, 4u, out);
        }
        return;
    }

    if (aiv_idx >= 48u && aiv_idx < 64u) {
        const uint32_t c_rank = aiv_idx - 48u;
        if (c_rank < has_c) {
            auto* out = reinterpret_cast<__gm__ WorkerOutSlot*>(static_cast<uintptr_t>(args.aiv_out_gm)) + aiv_idx;
            // ProbeN_NicSim (50% HBM R + 50% HBM W = URMA NIC full-duplex DMA burst)
            // Disjoint upper slices: int_buf_a [128..160 MiB), int_buf_b [96..128 MiB)
            BenchArgs c_args = args;
            c_args.int_probe = static_cast<uint32_t>(ProbeKind::kProbeN_NicSim);
            c_args.int_cores = has_c;
            c_args.int_buf_a_gm = args.int_buf_a_gm + 128ull * 1024ull * 1024ull;
            c_args.int_buf_b_gm = args.int_buf_b_gm + 96ull * 1024ull * 1024ull;
            c_args.int_buf_bytes = 32ull * 1024ull * 1024ull;
            run_interferer_aiv(c_args, c_rank, has_c, 4u, 0u, out);
        }
        return;
    }

    if (aiv_idx >= 4u && aiv_idx < 14u) {
        if (has_p > 0u) {
            const uint32_t pid = aiv_idx - 4u;
            auto* out = reinterpret_cast<__gm__ WorkerOutSlot*>(static_cast<uintptr_t>(args.aiv_out_gm)) + aiv_idx;
            auto* priv_ptr = reinterpret_cast<__gm__ const uint64_t*>(
                static_cast<uintptr_t>(args.dut_aux_gm + 2097152ull + static_cast<uint64_t>(pid) * 64ull));
            auto* shared_ptr = &ctrl->shared_poll_target;
            uint64_t sink = 0ull;
            for (uint32_t w = 0u; w < 8u; ++w) sink ^= load64(priv_ptr);
            atomic_add32(&ctrl->int_ready_cnt, 1u);
            dsb_ddr();
            const uint64_t t_s = now_cycle();
            uint64_t loads = 0ull;
            uint32_t it = 0u;
            for (;;) {
                sink ^= load64(priv_ptr);
                sink ^= static_cast<uint64_t>(load32(shared_ptr));
                loads += 2ull;
                ++it;
                if ((it & 31u) == 0u && load32(&ctrl->dut_done_cnt) >= 4u) break;
            }
            write_out_slot(out, t_s, now_cycle(), loads * 8ull, loads, 0ull, sink, 4u);
        }
        return;
    }

    if (aiv_idx >= 4u) return;

    auto* out = reinterpret_cast<__gm__ WorkerOutSlot*>(static_cast<uintptr_t>(args.aiv_out_gm)) + aiv_idx;
    const uint32_t rows_per_core = kBlockM / 4u;  // 32 rows
    const uint32_t row_begin = aiv_idx * rows_per_core;
    const asc_store_l2_cache_mode st_mode = decode_store_mode(args.store_mode);

    const uint64_t t_start = dut_sync_start(ctrl, 4u, total_int_ready, 15000ull);
    if ((cmask & kCompBitFrag1) != 0u) {
        copy_routed_slice_3stage_frag1(args.dut_src_gm, args.dut_dst_gm, args.dut_aux_gm,
                                       row_begin, rows_per_core, st_mode);
    } else {
        copy_routed_slice_3stage(args.dut_src_gm, args.dut_dst_gm, args.dut_aux_gm,
                                 row_begin, rows_per_core, st_mode);
    }
    const uint64_t t_end = now_cycle();
    dut_signal_done(ctrl);

    const uint64_t bidir_bytes = static_cast<uint64_t>(rows_per_core) * kRowStrideBytes * 2ull;
    write_out_slot(out, t_start, t_end, bidir_bytes, 0ull, 0ull, cmask, 1u);
}

}  // namespace a5_mem_bench::dev

#endif  // __CCE__
