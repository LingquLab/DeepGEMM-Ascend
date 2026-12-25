#pragma once

// Copyright (c) 2026, MegaMoE Single-NPU Memory Contention Microbenchmark Suite.
// Step 6: Single-NPU Root-Cause Closure Suite (turning remaining inferences into hardware proofs):
//   - Step 6a (A1): TX Wave-0 e0 WQE build (vf_build_split32_wqes + topk_weights + asc_stcg meta/ready)
//                   + kWriteThroughShare 8 KiB WQE flush + DSB_DDR + sq_head store under W1[0]/W1[1]+G32!
//                   Measures total us, AuxA = VF build us, AuxB = WQE WT flush + DSB_DDR + sq_head us.
//   - Step 6b (A2+A3): Complete execute_split32_chunk_copy (416 B ChunkMeta MTE2 + copy + DSB_DDR
//                   + rem_chunks atomic_add + XReady + kCtrlCopyBlocksPending atomic) for 1 blk (4/8c)
//                   and 2 overlapping blks (b=8+b=9, 8c) under W1[1](72M ovfl)+G32+NIC8 + Poll(8c5 vs 7e80).
//                   Measures total us, AuxA = exact atomic tail us, AuxB = exact ChunkMeta load us!
//   - Step 6c (A4-1): True 96-core (32 AIC + 64 AIV) simultaneous t=0 cold startup (RunConfig 4 KiB
//                   + 2 KiB / 4 KiB private GM stack zeroing) vs 16 TX cold 48 KiB topk_idx MTE2.
//   - Step 6d (A5): Direct measurement of Pool W barrier_count GM atomic barrier (weights/engine.hpp:639)
//                   across W=4/8/12/16 AIVs under W1[1] overflow + G32 + NIC8.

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

// Parameterized 32-AIC Pool G interferer (24 MiB hot L2 SharedGMM1), exits when dut_done_cnt >= stop_target.
__aicore__ inline void run_pool_g_32aic(
    const BenchArgs& args, uint32_t aic_idx, uint32_t stop_target
) {
    using namespace deep_gemm;
    if (aic_idx >= kMaxAICores) return;

    auto* ctrl = reinterpret_cast<__gm__ BenchSyncCtrl*>(static_cast<uintptr_t>(args.sync_ctrl_gm));
    auto* out = reinterpret_cast<__gm__ WorkerOutSlot*>(static_cast<uintptr_t>(args.aic_out_gm)) + aic_idx;

    constexpr uint32_t kTileBytes = kBlockM * kGmmBlockK;  // 32 KiB
    constexpr uint64_t kHotBytes = 24ull * 1024ull * 1024ull;
    constexpr uint64_t kTotalTiles = kHotBytes / kTileBytes;
    constexpr uint64_t kPerAic = kTotalTiles / kMaxAICores;  // 24 tiles / AIC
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
            if (load32(&ctrl->dut_done_cnt) >= stop_target) {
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

// =============================================================================
// Step 6a (A1): TX Wave-0 e0 WQE build + kWriteThroughShare flush + DSB_DDR + sq_head
// =============================================================================
template <int = 0>
__simt_vf__ __aicore__ __launch_bounds__(256)
void vf_step6a_build_e0_wqes(
    __gm__ const uint32_t* wgt_gm,
    __gm__ uint64_t* meta_gm,
    __gm__ uint64_t* ready_gm,
    __ubuf__ const uint64_t* ub_peer_cache,
    __ubuf__ uint64_t* ub_wqe,
    uint32_t tx_id
) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    if (tid < 64u) {
        // Scattered cached read of topk_weights (matching vf_build_split32_wqes Wave-0 e0: ~64 rows/TX)
        const uint32_t li = (tid * 16u + tx_id) % kTopkElems;
        const uint32_t wbits = wgt_gm[li];
        const uint64_t pc0 = ub_peer_cache[(tid & 15u) * 8u + 0u];
        const uint64_t pc1 = ub_peer_cache[(tid & 15u) * 8u + 1u];
        const uint64_t meta_val = (static_cast<uint64_t>(wbits) << 32u) | static_cast<uint64_t>(li);
        asc_stcg(meta_gm + tid, meta_val);
        if (tid < 8u) {
            asc_stcg(ready_gm + tid, (1ull << 32u) | static_cast<uint64_t>(tid + 1u));
        }
        // Pack 2-BB (128 B = 16 u64) WQE into UB
        const uint32_t base = tid * 16u;
        ub_wqe[base + 0u] = pc0 ^ meta_val;
        ub_wqe[base + 1u] = pc1 + static_cast<uint64_t>(tid);
        ub_wqe[base + 2u] = meta_val;
        ub_wqe[base + 3u] = pc0 + 5120ull;
    }
}

__aicore__ inline void run_step6a_tx_e0_aic(const BenchArgs& args, uint32_t aic_idx) {
    if ((args.sub_mode & kCompBitPoolG) == 0u) return;
    run_pool_g_32aic(args, aic_idx, 16u);
}

__aicore__ inline void run_step6a_tx_e0_aiv(
    const BenchArgs& args, uint32_t aiv_idx, __ubuf__ uint8_t* ub_window
) {
    auto* ctrl = reinterpret_cast<__gm__ BenchSyncCtrl*>(static_cast<uintptr_t>(args.sync_ctrl_gm));
    const uint32_t cmask = args.sub_mode;
    const uint32_t has_w = (cmask & kCompBitPoolW) ? 16u : 0u;
    const uint32_t has_g = (cmask & kCompBitPoolG) ? 32u : 0u;
    const uint32_t total_int = has_w + has_g;

    if (aiv_idx >= 32u && aiv_idx < 48u) {
        if (has_w > 0u) {
            auto* out = reinterpret_cast<__gm__ WorkerOutSlot*>(static_cast<uintptr_t>(args.aiv_out_gm)) + aiv_idx;
            run_pool_w_sim_aiv(args, aiv_idx - 32u, 16u, 16u, out);
        }
        return;
    }
    if (aiv_idx >= 16u) return;

    auto* out = reinterpret_cast<__gm__ WorkerOutSlot*>(static_cast<uintptr_t>(args.aiv_out_gm)) + aiv_idx;
    auto* ub_wqe = reinterpret_cast<__ubuf__ uint64_t*>(ub_window);
    auto* ub_pc = reinterpret_cast<__ubuf__ uint64_t*>(ub_window + 8192u);
    for (uint32_t i = 0u; i < 128u; ++i) ub_pc[i] = 0x100000ull + i * 64ull + aiv_idx;
    asc_sync_data_barrier(DSB_UB);

    auto* wgt_gm = reinterpret_cast<__gm__ const uint32_t*>(static_cast<uintptr_t>(args.dut_src_gm));
    const uint64_t slice_base = args.dut_dst_gm + static_cast<uint64_t>(aiv_idx) * 65536ull;
    auto* sq_ring_gm = reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(slice_base));
    auto* meta_gm = reinterpret_cast<__gm__ uint64_t*>(static_cast<uintptr_t>(slice_base + 16384ull));
    auto* ready_gm = reinterpret_cast<__gm__ uint64_t*>(static_cast<uintptr_t>(slice_base + 24576ull));
    auto* sq_head_gm = reinterpret_cast<__gm__ uint32_t*>(static_cast<uintptr_t>(slice_base + 32768ull));
    auto* sq_cnt_gm = reinterpret_cast<__gm__ uint32_t*>(static_cast<uintptr_t>(slice_base + 32832ull));

    if (args.cold_l2 == 0u) {
        deep_gemm::copy_gm_to_ub(ub_window + 16384u,
                                 reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ uint32_t*>(wgt_gm)),
                                 1u, kTopkWgtBytes, kTopkWgtBytes, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
        pipe_fence<PIPE_MTE2, PIPE_S>(5u);
    }

    const uint64_t t_start = dut_sync_start(ctrl, 16u, total_int, 15000ull);
    const uint64_t t0 = now_cycle();

    // 1) VF build Wave-0 e0 WQEs + topk_weights + asc_stcg wire_meta & ready_val
    asc_vf_call<vf_step6a_build_e0_wqes<>>(dim3(256, 1, 1), wgt_gm, meta_gm, ready_gm, ub_pc, ub_wqe, aiv_idx);
    pipe_fence<PIPE_V, PIPE_MTE3>(5u);
    pipe_fence<PIPE_V, PIPE_S>(6u);
    const uint64_t t1 = now_cycle();

    // 2) flush_fast_wqe_bbs (8 KiB kWriteThroughShare) + DSB_DDR + sq_head/sq_wqe_cnt store + DSB_DDR
    deep_gemm::copy_ub_to_gm(sq_ring_gm, ub_window, 1u, 8192u, 8192u, kWriteThroughShare);
    pipe_fence<PIPE_MTE3, PIPE_S>(5u);
    dsb_ddr();
    store32(sq_head_gm, 64u);
    store32(sq_cnt_gm, 64u);
    dsb_ddr();
    const uint64_t t2 = now_cycle();

    dut_signal_done(ctrl);
    // bytes = 8192 WQE + 512 meta + 64 ready; AuxA = VF build, AuxB = WT flush + DSB_DDR + sq_head
    write_out_slot(out, t_start, t2, 8768ull, t1 - t0, t2 - t1, static_cast<uint64_t>(ub_wqe[0]), 1u);
}

// =============================================================================
// Step 6b (A2 + A3): Full execute_split32_chunk_copy (ChunkMeta + Copy + rem_chunks + pending + b8/b9 + M3 Poll)
// =============================================================================
__aicore__ inline void run_step6b_rx_full_aic(const BenchArgs& args, uint32_t aic_idx) {
    if ((args.sub_mode & kCompBitPoolG) == 0u) return;
    run_pool_g_32aic(args, aic_idx, args.dut_cores);
}

__aicore__ inline void run_step6b_rx_full_aiv(const BenchArgs& args, uint32_t aiv_idx) {
    auto* ctrl = reinterpret_cast<__gm__ BenchSyncCtrl*>(static_cast<uintptr_t>(args.sync_ctrl_gm));
    const uint32_t cmask = args.sub_mode;
    const uint32_t rx_flags = args.delay_us;
    const uint32_t n_dut = (args.dut_cores >= 1u && args.dut_cores <= 8u) ? args.dut_cores : 4u;
    const uint32_t n_blks = (args.num_blocks >= 1u && args.num_blocks <= 2u) ? args.num_blocks : 1u;
    const uint32_t has_w = (cmask & kCompBitPoolW) ? 16u : 0u;
    const uint32_t has_g = (cmask & kCompBitPoolG) ? 32u : 0u;
    const uint32_t c_req = (args.int_cores >= 1u && args.int_cores <= 16u) ? args.int_cores : 8u;
    const uint32_t has_c = (cmask & kCompBitCombine) ? c_req : 0u;
    const uint32_t has_p = (cmask & kCompBitPoll10) ? 10u : 0u;
    const uint32_t total_int = has_w + has_g + has_c + has_p;

    // Pool W [32..48)
    if (aiv_idx >= 32u && aiv_idx < 48u) {
        const uint32_t w_rank = aiv_idx - 32u;
        if (w_rank < has_w) {
            auto* out = reinterpret_cast<__gm__ WorkerOutSlot*>(static_cast<uintptr_t>(args.aiv_out_gm)) + aiv_idx;
            run_pool_w_sim_aiv(args, w_rank, has_w, n_dut, out);
        }
        return;
    }

    // NIC [48..48+has_c)
    if (aiv_idx >= 48u && aiv_idx < 64u) {
        const uint32_t c_rank = aiv_idx - 48u;
        if (c_rank < has_c) {
            auto* out = reinterpret_cast<__gm__ WorkerOutSlot*>(static_cast<uintptr_t>(args.aiv_out_gm)) + aiv_idx;
            BenchArgs c_args = args;
            c_args.int_probe = static_cast<uint32_t>(ProbeKind::kProbeN_NicSim);
            c_args.int_cores = has_c;
            c_args.int_buf_a_gm = args.int_buf_a_gm + 128ull * 1024ull * 1024ull;
            c_args.int_buf_b_gm = args.int_buf_b_gm + 96ull * 1024ull * 1024ull;
            c_args.int_buf_bytes = 32ull * 1024ull * 1024ull;
            run_interferer_aiv(c_args, c_rank, has_c, n_dut, 0u, out);
        }
        return;
    }

    // 10 Pollers on [16..26) — disjoint from up to 8 DUT cores [0..8)
    if (aiv_idx >= 16u && aiv_idx < 26u) {
        if (has_p > 0u) {
            const uint32_t pid = aiv_idx - 16u;
            auto* out = reinterpret_cast<__gm__ WorkerOutSlot*>(static_cast<uintptr_t>(args.aiv_out_gm)) + aiv_idx;
            auto* priv_ptr = reinterpret_cast<__gm__ const uint64_t*>(
                static_cast<uintptr_t>(args.dut_aux_gm + 2097152ull + static_cast<uint64_t>(pid) * 64ull));
            auto* shared_ptr = &ctrl->shared_poll_target;
            const bool is_7e80 = (rx_flags & kRxFlagPoll7e80) != 0u;
            const uint32_t bk = is_7e80 ? 0u : 64u;
            const uint32_t mask = is_7e80 ? 0u : 15u;
            uint64_t sink = 0ull;
            for (uint32_t w = 0u; w < 8u; ++w) sink ^= load64(priv_ptr);
            atomic_add32(&ctrl->int_ready_cnt, 1u);
            dsb_ddr();
            const uint64_t t_s = now_cycle();
            uint64_t loads = 0ull;
            uint32_t it = 0u;
            for (;;) {
                sink ^= load64(priv_ptr);
                ++loads;
                if ((it & mask) == 0u) {
                    sink ^= static_cast<uint64_t>(load32(shared_ptr));
                    ++loads;
                }
                ++it;
                if ((it & 31u) == 0u && load32(&ctrl->dut_done_cnt) >= n_dut) break;
                if (bk > 0u) spin_cycles(bk);
            }
            write_out_slot(out, t_s, now_cycle(), loads * 8ull, loads, 0ull, sink, 4u);
        }
        return;
    }

    if (aiv_idx >= n_dut) return;

    auto* out = reinterpret_cast<__gm__ WorkerOutSlot*>(static_cast<uintptr_t>(args.aiv_out_gm)) + aiv_idx;
    const uint32_t cores_per_blk = n_dut / n_blks;
    const uint32_t blk_id = aiv_idx / cores_per_blk;
    const uint32_t lane = aiv_idx % cores_per_blk;
    const uint32_t rows_per_core = kBlockM / cores_per_blk;
    const uint32_t row_begin = lane * rows_per_core;
    const asc_store_l2_cache_mode st_mode = decode_store_mode(args.store_mode);

    const uint64_t src_gm = args.dut_src_gm + static_cast<uint64_t>(blk_id) * 1048576ull;
    const uint64_t dst_gm = args.dut_dst_gm + static_cast<uint64_t>(blk_id) * 1048576ull;
    const uint64_t sf_gm = args.dut_aux_gm + static_cast<uint64_t>(blk_id) * 65536ull;
    auto* meta_gm = reinterpret_cast<__gm__ uint8_t*>(
        static_cast<uintptr_t>(args.dut_aux_gm + 524288ull + static_cast<uint64_t>(aiv_idx) * 512ull));

    const uint64_t t_start = dut_sync_start(ctrl, n_dut, total_int, 15000ull);
    uint64_t t_meta_cyc = 0ull;
    uint64_t t_atom_cyc = 0ull;
    uint64_t sink = 0ull;

    // 1) Optional 416 B (448 B aligned) Split32ChunkMeta MTE2 load -> UB + scalar parse
    if ((rx_flags & kRxFlagChunkMeta) != 0u) {
        const uint64_t tm0 = now_cycle();
        auto* ub_meta = reinterpret_cast<__ubuf__ uint8_t*>(98304u);  // safe above 3-stage 63 KiB copy ring
        deep_gemm::copy_gm_to_ub(ub_meta, meta_gm, 1u, 448u, 448u, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
        pipe_fence<PIPE_MTE2, PIPE_S>(5u);
        auto* um = reinterpret_cast<__ubuf__ volatile uint32_t*>(ub_meta);
        for (uint32_t k = 0u; k < 32u; ++k) sink ^= um[k];
        t_meta_cyc = now_cycle() - tm0;
    }

    // 2) Payload copy (4-row contiguous or 1-row fragmented)
    if ((cmask & kCompBitFrag1) != 0u) {
        copy_routed_slice_3stage_frag1(src_gm, dst_gm, sf_gm, row_begin, rows_per_core, st_mode);
    } else {
        copy_routed_slice_3stage(src_gm, dst_gm, sf_gm, row_begin, rows_per_core, st_mode);
    }

    // 3) Optional exact execute_split32_chunk_copy atomic tail: dsb_ddr + rem_chunks + XReady + pending_blocks
    if ((rx_flags & kRxFlagRemAtomic) != 0u) {
        const uint64_t ta0 = now_cycle();
        dsb_ddr();
        auto* rem_ptr = (blk_id == 0u) ? &ctrl->rem_chunks_blk0 : &ctrl->rem_chunks_blk1;
        const uint32_t prev = atomic_add32(rem_ptr, 1u);
        if (prev + 1u == cores_per_blk) {
            auto* xr_ptr = (blk_id == 0u) ? &ctrl->x_ready_blk0 : &ctrl->x_ready_blk1;
            store32(xr_ptr, 1u);
            dsb_ddr();
            sink ^= static_cast<uint64_t>(atomic_add32(&ctrl->pending_blocks_cnt, 1u));
            dsb_ddr();
        }
        t_atom_cyc = now_cycle() - ta0;
    }

    const uint64_t t_end = now_cycle();
    dut_signal_done(ctrl);

    const uint64_t bidir_bytes = static_cast<uint64_t>(rows_per_core) * kRowStrideBytes * 2ull;
    // AuxA = exact atomic tail us, AuxB = exact ChunkMeta load us!
    write_out_slot(out, t_start, t_end, bidir_bytes, t_atom_cyc, t_meta_cyc, sink, 1u);
}

// =============================================================================
// Step 6c (A4-1): True 96-core (32 AIC + 64 AIV) t=0 cold startup vs 16 TX cold 48 KiB topk_idx
// =============================================================================
__aicore__ inline void run_step6c_cold96_aic(const BenchArgs& args, uint32_t aic_idx) {
    using namespace deep_gemm;
    if (aic_idx >= kMaxAICores) return;
    auto* ctrl = reinterpret_cast<__gm__ BenchSyncCtrl*>(static_cast<uintptr_t>(args.sync_ctrl_gm));

    // Join the 80-core sibling startup barrier
    atomic_add32(&ctrl->int_ready_cnt, 1u);
    dsb_ddr();
    uint64_t t_go = 0ull;
    while ((t_go = load64(&ctrl->t_go_cycle)) == 0ull) spin_cycles(16u);
    while (now_cycle() < t_go) {}

    if (args.sub_mode >= 1u) {
        // Read 4 KiB cold shared RunConfig into L1 (16 x 256 FP8 = 4096 B)
        constexpr l1_ptr<float8_e4m3_t, Major::K> kL1Cfg{16u, 256u, 0u};
        copy_gm_to_l1(kL1Cfg[0u],
                      gm_ptr<float8_e4m3_t, Major::K>(256u, static_cast<uintptr_t>(args.int_buf_a_gm + 196ull * 1024ull * 1024ull)),
                      16u, 256u, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
        asc_sync_pipe(PIPE_ALL);
    }
    if (args.sub_mode >= 2u) {
        // Scalar GM stack zeroing (2 KiB for mode 2, 4 KiB for mode 3) on private slice
        const uint32_t words = (args.sub_mode == 2u) ? 256u : 512u;
        auto* stk = reinterpret_cast<__gm__ volatile uint64_t*>(
            static_cast<uintptr_t>(args.int_buf_b_gm + static_cast<uint64_t>(aic_idx) * 4096ull));
        for (uint32_t i = 0u; i < words; ++i) stk[i] = 0ull;
        dsb_ddr();
    }
}

__aicore__ inline void run_step6c_cold96_aiv(const BenchArgs& args, uint32_t aiv_idx) {
    auto* ctrl = reinterpret_cast<__gm__ BenchSyncCtrl*>(static_cast<uintptr_t>(args.sync_ctrl_gm));

    // Sibling 48 AIVs [16..63] wake up at the exact same t_go_cycle as 16 TX AIVs [0..15]
    if (aiv_idx >= 16u) {
        atomic_add32(&ctrl->int_ready_cnt, 1u);
        dsb_ddr();
        uint64_t t_go = 0ull;
        while ((t_go = load64(&ctrl->t_go_cycle)) == 0ull) spin_cycles(16u);
        while (now_cycle() < t_go) {}

        if (args.sub_mode >= 1u) {
            auto* ub_cfg = reinterpret_cast<__ubuf__ uint8_t*>(0u);
            deep_gemm::copy_gm_to_ub(
                ub_cfg,
                reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(args.int_buf_a_gm + 196ull * 1024ull * 1024ull)),
                1u, 4096u, 4096u, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
            pipe_fence<PIPE_MTE2, PIPE_S>(5u);
        }
        if (args.sub_mode >= 2u) {
            const uint32_t words = (args.sub_mode == 2u) ? 256u : 512u;
            const uint64_t slot_id = 32ull + static_cast<uint64_t>(aiv_idx);
            auto* stk = reinterpret_cast<__gm__ volatile uint64_t*>(
                static_cast<uintptr_t>(args.int_buf_b_gm + slot_id * 4096ull));
            for (uint32_t i = 0u; i < words; ++i) stk[i] = 0ull;
            dsb_ddr();
        }
        return;
    }

    // 16 TX AIVs [0..15]: wait for all 80 siblings (32 AIC + 48 AIV), then launch cold 48 KiB topk_idx MTE2 at t_go!
    auto* out = reinterpret_cast<__gm__ WorkerOutSlot*>(static_cast<uintptr_t>(args.aiv_out_gm)) + aiv_idx;
    auto* ub_dst = reinterpret_cast<__ubuf__ uint8_t*>(0u);
    auto* gm_src = reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(args.dut_src_gm));

    const uint64_t t_start = dut_sync_start(ctrl, 16u, 80u, 15000ull);
    deep_gemm::copy_gm_to_ub(ub_dst, gm_src, 1u, kTopkIdxBytes, kTopkIdxBytes,
                             asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
    pipe_fence<PIPE_MTE2, PIPE_S>(5u);
    const uint64_t t_end = now_cycle();

    const uint64_t sink = *reinterpret_cast<__ubuf__ volatile uint64_t*>(ub_dst);
    write_out_slot(out, t_start, t_end, kTopkIdxBytes, 0ull, 0ull, sink, 1u);
}

// =============================================================================
// Step 6d (A5): Direct measurement of Pool W barrier_count GM atomic barrier under W1[1] + G32 + NIC8
// =============================================================================
__aicore__ inline void run_step6d_poolw_barrier_aic(const BenchArgs& args, uint32_t aic_idx) {
    if ((args.sub_mode & kCompBitPoolG) == 0u) return;
    run_pool_g_32aic(args, aic_idx, args.dut_cores);
}

__aicore__ inline void run_step6d_poolw_barrier_aiv(const BenchArgs& args, uint32_t aiv_idx) {
    auto* ctrl = reinterpret_cast<__gm__ BenchSyncCtrl*>(static_cast<uintptr_t>(args.sync_ctrl_gm));
    const uint32_t cmask = args.sub_mode;
    const uint32_t w_cores = (args.dut_cores >= 1u && args.dut_cores <= 16u) ? args.dut_cores : 16u;
    const uint32_t has_g = (cmask & kCompBitPoolG) ? 32u : 0u;
    const uint32_t c_req = (args.int_cores >= 1u && args.int_cores <= 16u) ? args.int_cores : 8u;
    const uint32_t has_c = (cmask & kCompBitCombine) ? c_req : 0u;
    const uint32_t total_int = has_g + has_c;

    // NIC interferers on [48..48+has_c)
    if (aiv_idx >= 48u && aiv_idx < 64u) {
        const uint32_t c_rank = aiv_idx - 48u;
        if (c_rank < has_c) {
            auto* out = reinterpret_cast<__gm__ WorkerOutSlot*>(static_cast<uintptr_t>(args.aiv_out_gm)) + aiv_idx;
            BenchArgs c_args = args;
            c_args.int_probe = static_cast<uint32_t>(ProbeKind::kProbeN_NicSim);
            c_args.int_cores = has_c;
            c_args.int_buf_a_gm = args.int_buf_a_gm + 128ull * 1024ull * 1024ull;
            c_args.int_buf_b_gm = args.int_buf_b_gm + 96ull * 1024ull * 1024ull;
            c_args.int_buf_bytes = 32ull * 1024ull * 1024ull;
            run_interferer_aiv(c_args, c_rank, has_c, w_cores, 0u, out);
        }
        return;
    }

    // Pool W DUT cores sit on [32..32+w_cores) (core 0..w_cores-1 AIV0 under kRealFull5!)
    if (aiv_idx < 32u || aiv_idx >= 32u + w_cores) return;
    const uint32_t w_rank = aiv_idx - 32u;
    auto* out = reinterpret_cast<__gm__ WorkerOutSlot*>(static_cast<uintptr_t>(args.aiv_out_gm)) + aiv_idx;

    constexpr uint32_t kInBytes = 32768u;
    constexpr uint32_t kOutBytes = 65536u;
    auto* ub_in = reinterpret_cast<__ubuf__ uint8_t*>(0u);
    auto* ub_out = reinterpret_cast<__ubuf__ uint8_t*>(kInBytes);
    deep_gemm::copy_gm_to_ub(ub_out, reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(args.int_hot_l2_gm)),
                             1u, kOutBytes, kOutBytes, asc_load_l2_cache_mode::NOTALLOC_DROP);
    pipe_fence<PIPE_MTE2, PIPE_MTE3>(5u);

    constexpr uint64_t kRing = 96ull * 1024ull * 1024ull;
    const uint64_t in_slice = (kRing / kInBytes) / static_cast<uint64_t>(w_cores);
    const uint64_t out_slice = (kRing / kOutBytes) / static_cast<uint64_t>(w_cores);
    const uint64_t my_in_base = static_cast<uint64_t>(w_rank) * in_slice;
    const uint64_t my_out_base = static_cast<uint64_t>(w_rank) * out_slice;

    // Prewarm 72 MiB so L2 is already in W1[1] overflow state
    const uint64_t pre_steps = (72ull * 1024ull * 1024ull) / (static_cast<uint64_t>(w_cores) * kOutBytes);
    uint64_t step = 0ull;
    for (uint64_t w = 0ull; w < pre_steps; ++w) {
        auto* dst = reinterpret_cast<__gm__ uint8_t*>(
            static_cast<uintptr_t>(args.int_buf_b_gm + (my_out_base + (step % out_slice)) * kOutBytes));
        deep_gemm::copy_ub_to_gm(dst, ub_out, 1u, kOutBytes, kOutBytes,
                                 asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM);
        pipe_fence<PIPE_MTE3, PIPE_S>(5u);
        ++step;
    }

    const uint64_t t_start = dut_sync_start(ctrl, w_cores, total_int, 15000ull);
    constexpr uint32_t kRounds = 8u;
    uint64_t sum_bar_cyc = 0ull;
    uint64_t max_bar_cyc = 0ull;

    for (uint32_t r = 0u; r < kRounds; ++r) {
        // Stream 4 pairs (128 KiB HBM R + 256 KiB L2 W) per core to keep memory saturated
        for (uint32_t k = 0u; k < 4u; ++k) {
            auto* src = reinterpret_cast<__gm__ uint8_t*>(
                static_cast<uintptr_t>(args.int_buf_a_gm + (my_in_base + (step % in_slice)) * kInBytes));
            auto* dst = reinterpret_cast<__gm__ uint8_t*>(
                static_cast<uintptr_t>(args.int_buf_b_gm + (my_out_base + (step % out_slice)) * kOutBytes));
            deep_gemm::copy_gm_to_ub(ub_in, src, 1u, kInBytes, kInBytes, asc_load_l2_cache_mode::NOTALLOC_KEEP);
            deep_gemm::copy_ub_to_gm(dst, ub_out, 1u, kOutBytes, kOutBytes, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM);
            pipe_fence<PIPE_MTE2, PIPE_S>(5u);
            pipe_fence<PIPE_MTE3, PIPE_S>(6u);
            ++step;
        }
        // Exact weights/engine.hpp:639 GM atomic barrier measurement!
        const uint64_t tb0 = now_cycle();
        dsb_ddr();
        const uint32_t target = (r + 1u) * w_cores;
        atomic_add32(&ctrl->poolw_barrier_cnt, 1u);
        dsb_ddr();
        while (load32(&ctrl->poolw_barrier_cnt) < target) {
            spin_cycles(16u);
        }
        const uint64_t tb_dur = now_cycle() - tb0;
        sum_bar_cyc += tb_dur;
        if (tb_dur > max_bar_cyc) max_bar_cyc = tb_dur;
    }

    const uint64_t t_end = now_cycle();
    dut_signal_done(ctrl);
    const uint64_t bytes = static_cast<uint64_t>(kRounds) * 4ull * (kInBytes + kOutBytes);
    // AuxA = avg single barrier latency (us), AuxB = max single barrier latency (us)!
    write_out_slot(out, t_start, t_end, bytes, sum_bar_cyc / kRounds, max_bar_cyc, step, 1u);
}

}  // namespace a5_mem_bench::dev

#endif  // __CCE__
