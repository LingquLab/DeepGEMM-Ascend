#pragma once

// Copyright (c) 2026, MegaMoE Single-NPU Memory Contention Microbenchmark Suite.
// Step 2: Frontend 8c5164f overlap decomposition & bind() scalar-load interference threshold.
// Faithfully reproduces:
//   - 48 KiB topk_idx MTE2 + 1024-thread pure-UB route scan (vf_step2_tx_scan_ub)
//   - 2 x DispatchQueue::bind() = 28 cached scalar loads (2 x 128 B CompactChannelSim)
//     + 6 serial asc_load_dev reads (sq_head / sq_tail / cq_tail per SQ)
//   - Proposed optimization check: 1-warp 32-thread SIMT parallel asc_ldcg for the 6 queue pointers.
//
// sub_mode selector:
//   0 = Full overlap (MTE2+VF in parallel with 34-load bind; aux_a = bind duration inside overlap)
//   1 = MTE2 (48 KiB) + 1024-thread UB scan ONLY (no bind)
//   2 = 34-load bind ONLY (28 cached + 6 serial asc_load_dev)
//   3 = 28 cached scalar loads ONLY (2 x 128 B CompactChannelSim)
//   4 = 6 serial asc_load_dev ONLY (sq_head / sq_tail / cq_tail x 2 SQ)
//   5 = 1-warp SIMT parallel asc_ldcg for those 6 queue pointers ONLY

#ifdef __CCE__

#include <cstdint>
#include <simt_api/common_functions.h>
#include <simt_api/device_functions.h>
#include <deep_gemm/ascend.hpp>

#include "bench_common.hpp"
#include "device_primitives.hpp"
#include "interferers.hpp"

namespace a5_mem_bench::dev {

// UB layout for Step 2 (total ~116 KiB <= 160 KiB safe UB with SIMT VF stack)
inline constexpr uint32_t kS2UbTopkOff = 0u;                           // 49152 B (48 KiB)
inline constexpr uint32_t kS2UbOwnMapOff = 49152u;                     // 512 B (>= 384 B)
inline constexpr uint32_t kS2UbBucketCntOff = 49664u;                  // 256 B (64 x u32)
inline constexpr uint32_t kS2UbRoutesOff = 49920u;                     // 65536 B (64 * 128 * 8 B)
inline constexpr uint32_t kS2UbLdcgOutOff = 115456u;                   // 256 B

struct Step2UbRouteEntry {
    uint32_t li;
    uint32_t token;
};

// Mirrors vf_split32_tx_route_ub (dispatch.hpp:334) with 1024 SIMT threads, zero GM traffic
template <int = 0>
__simt_vf__ __aicore__ __launch_bounds__(1024)
void vf_step2_tx_scan_ub(
    __ubuf__ const uint64_t* ub_idx,
    __ubuf__ const uint8_t* ub_own_map,
    __ubuf__ Step2UbRouteEntry* ub_routes,
    __ubuf__ uint32_t* ub_bucket_cnt,
    uint32_t li_count
) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    if (tid < 64u) ub_bucket_cnt[tid] = 0u;
    asc_syncthreads();

    for (uint32_t k = tid; k < li_count; k += 1024u) {
        const uint64_t e = ub_idx[k];
        if (e >= 384u) continue;
        const uint8_t bucket = ub_own_map[e];
        if (bucket >= 64u) continue;
        const uint32_t slot = asc_atomic_add(ub_bucket_cnt + bucket, 1u);
        if (slot < 128u) {
            auto* ent = ub_routes + static_cast<uint32_t>(bucket) * 128u + slot;
            ent->li = k;
            ent->token = k / 6u;
        }
    }
}

// 1-warp SIMT parallel asc_ldcg reading 6 queue head/tail pointers on 6 distinct 64 B lines
template <int = 0>
__simt_vf__ __aicore__ __launch_bounds__(32)
void vf_step2_ldcg_6ptrs(
    __gm__ const uint32_t* ptr_base,
    __ubuf__ uint32_t* ub_out
) {
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
    if (lane < 6u) {
        // Each queue scalar lives on its own 64 B cache line (16 u32 stride)
        ub_out[lane] = asc_ldcg(const_cast<__gm__ uint32_t*>(ptr_base + lane * 16u));
    }
}

__aicore__ inline uint64_t run_bind_cached_28(__gm__ const CompactChannelSim* ch_pair) {
    uint64_t acc = 0ull;
    for (uint32_t s = 0u; s < 2u; ++s) {
        auto* fch = ch_pair + s;
        acc ^= fch->magic;
        acc += fch->info;
        acc ^= static_cast<uint64_t>(fch->qp);
        acc += fch->peer_cache;
        acc ^= fch->sq_ctx;
        acc += fch->cq_ctx;
        acc ^= fch->sq_buf_addr;
        acc += fch->sq_head_addr;
        acc ^= fch->sq_tail_addr;
        acc += fch->sq_wqe_cnt_addr;
        acc ^= fch->cq_buf_addr;
        acc += fch->cq_tail_addr;
        acc ^= fch->local_token_hi;
        acc += static_cast<uint64_t>(fch->sq_depth) | (static_cast<uint64_t>(fch->cq_depth) << 32u);
    }
    return acc;
}

__aicore__ inline uint64_t run_bind_dev_6(__gm__ const uint32_t* q_scalars) {
    uint64_t acc = 0ull;
    // 6 distinct 64 B cache lines: [sq0.head, sq0.tail, cq0.tail, sq1.head, sq1.tail, cq1.tail]
    for (uint32_t i = 0u; i < 6u; ++i) {
        acc = (acc << 5u) ^ static_cast<uint64_t>(load32(q_scalars + i * 16u));
    }
    return acc;
}

__aicore__ inline void run_step2_bind_overlap(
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

    if (aiv_idx >= n_dut) return;

    auto* ctrl = reinterpret_cast<__gm__ BenchSyncCtrl*>(static_cast<uintptr_t>(args.sync_ctrl_gm));
    auto* out = reinterpret_cast<__gm__ WorkerOutSlot*>(static_cast<uintptr_t>(args.aiv_out_gm)) + aiv_idx;

    auto* ub_topk = ub_window + kS2UbTopkOff;
    auto* ub_own = ub_window + kS2UbOwnMapOff;
    auto* ub_cnt = reinterpret_cast<__ubuf__ uint32_t*>(ub_window + kS2UbBucketCntOff);
    auto* ub_routes = reinterpret_cast<__ubuf__ Step2UbRouteEntry*>(ub_window + kS2UbRoutesOff);
    auto* ub_ldcg = reinterpret_cast<__ubuf__ uint32_t*>(ub_window + kS2UbLdcgOutOff);

    // Initialize own_map in UB: each of the 16 TX cores owns 24 of 384 experts (64 buckets max)
    for (uint32_t e = 0u; e < 384u; ++e) {
        const uint32_t owner_w = (e / 24u);
        ub_own[e] = (owner_w == (aiv_idx & 15u)) ? static_cast<uint8_t>(e % 24u) : uint8_t{0xffu};
    }
    asc_sync_data_barrier(DSB_UB);

    auto* gm_topk = reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(args.dut_src_gm));
    // dut_dst_gm holds 32 x CompactChannelSim (2 per TX core, 128 B each)
    auto* ch_pair = reinterpret_cast<__gm__ const CompactChannelSim*>(
        static_cast<uintptr_t>(args.dut_dst_gm)) + (aiv_idx & 15u) * 2u;
    // dut_aux_gm holds 16 x 6 x 64 B isolated queue head/tail/cq_tail cache lines
    auto* q_scalars = reinterpret_cast<__gm__ const uint32_t*>(
        static_cast<uintptr_t>(args.dut_aux_gm)) + (aiv_idx & 15u) * 6u * 16u;

    const uint32_t mode = args.sub_mode;

    // Hot L2 warmup if requested
    if (args.cold_l2 == 0u) {
        deep_gemm::copy_gm_to_ub(ub_topk, gm_topk, 1u, kTopkIdxBytes, kTopkIdxBytes,
                                 asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
        pipe_fence<PIPE_MTE2, PIPE_S>(5u);
        (void)run_bind_cached_28(ch_pair);
    }

    const uint64_t t_start = dut_sync_start(ctrl, n_dut, n_int, 15000ull);

    uint64_t sink = 0ull;
    uint64_t aux_a = 0ull;
    uint64_t aux_b = 0ull;

    if (mode == 0u) {
        // Full 8c5164f overlap: issue 48 KiB MTE2 -> enqueue PIPE_V scan -> run 34-load bind on PIPE_S -> wait PIPE_V
        deep_gemm::copy_gm_to_ub(ub_topk, gm_topk, 1u, kTopkIdxBytes, kTopkIdxBytes,
                                 asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
        notify<PIPE_MTE2, PIPE_V>(PipeEvent<PIPE_MTE2, PIPE_V>{0u});
        wait<PIPE_MTE2, PIPE_V>(PipeEvent<PIPE_MTE2, PIPE_V>{0u});
        asc_vf_call<vf_step2_tx_scan_ub<>>(
            dim3(1024, 1, 1),
            reinterpret_cast<__ubuf__ const uint64_t*>(ub_topk),
            ub_own, ub_routes, ub_cnt, kTopkElems);

        const uint64_t tb0 = now_cycle();
        sink ^= run_bind_cached_28(ch_pair);
        sink ^= run_bind_dev_6(q_scalars);
        const uint64_t tb1 = now_cycle();
        aux_a = tb1 - tb0;

        pipe_fence<PIPE_V, PIPE_S>(5u);
        aux_b = now_cycle() - tb1;  // >0 proves PIPE_S finished BEFORE PIPE_V (bind was hidden!)
        sink ^= static_cast<uint64_t>(ub_cnt[0]);
    } else if (mode == 1u) {
        // MTE2 + 1024-thread UB scan ONLY
        deep_gemm::copy_gm_to_ub(ub_topk, gm_topk, 1u, kTopkIdxBytes, kTopkIdxBytes,
                                 asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
        notify<PIPE_MTE2, PIPE_V>(PipeEvent<PIPE_MTE2, PIPE_V>{0u});
        wait<PIPE_MTE2, PIPE_V>(PipeEvent<PIPE_MTE2, PIPE_V>{0u});
        asc_vf_call<vf_step2_tx_scan_ub<>>(
            dim3(1024, 1, 1),
            reinterpret_cast<__ubuf__ const uint64_t*>(ub_topk),
            ub_own, ub_routes, ub_cnt, kTopkElems);
        pipe_fence<PIPE_V, PIPE_S>(5u);
        sink ^= static_cast<uint64_t>(ub_cnt[0]);
    } else if (mode == 2u) {
        // 34-load bind ONLY (28 cached + 6 serial asc_load_dev)
        const uint64_t t0 = now_cycle();
        sink ^= run_bind_cached_28(ch_pair);
        const uint64_t t1 = now_cycle();
        sink ^= run_bind_dev_6(q_scalars);
        const uint64_t t2 = now_cycle();
        aux_a = t1 - t0;  // 28 cached
        aux_b = t2 - t1;  // 6 serial asc_load_dev
    } else if (mode == 3u) {
        // 28 cached scalar loads ONLY
        sink ^= run_bind_cached_28(ch_pair);
    } else if (mode == 4u) {
        // 6 serial asc_load_dev ONLY
        sink ^= run_bind_dev_6(q_scalars);
    } else if (mode == 5u) {
        // 1-warp SIMT parallel asc_ldcg for the 6 queue pointers
        asc_vf_call<vf_step2_ldcg_6ptrs<>>(dim3(32, 1, 1), q_scalars, ub_ldcg);
        pipe_fence<PIPE_V, PIPE_S>(5u);
        for (uint32_t i = 0u; i < 6u; ++i) sink ^= static_cast<uint64_t>(ub_ldcg[i]);
    }

    const uint64_t t_end = now_cycle();
    dut_signal_done(ctrl);

    const uint64_t bytes = (mode <= 1u) ? (kTopkIdxBytes + 256u + 24u) :
                           (mode == 2u) ? (256u + 24u) :
                           (mode == 3u) ? 256u : 24u;
    write_out_slot(out, t_start, t_end, bytes, aux_a, aux_b, sink, 1u);
}

}  // namespace a5_mem_bench::dev

#endif  // __CCE__
