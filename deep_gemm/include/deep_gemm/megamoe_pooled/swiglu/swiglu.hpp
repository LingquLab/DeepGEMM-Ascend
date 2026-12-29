#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// MegaMoE v2 ④ SwiGLU pool standard entry (README.md §6.2, §7.3; 04-swiglu.md).

#include <cstdint>

#include <deep_gemm/megamoe_pooled/common.hpp>
#include <deep_gemm/megamoe_pooled/swiglu/swiglu_kernel.hpp>
#include <deep_gemm/megamoe_pooled/swiglu/swiglu_scheduler.hpp>

#ifdef __CCE__
#include <simt_api/asc_simt.h>
#endif

namespace deep_gemm::megamoe_pooled {

#ifdef __CCE__

namespace swiglu {

// 128-thread SIMT VF: publish Shared BlockDesc + valid RowDescs directly in parallel (zero UB).
template <int = 0>
__simt_vf__ __aicore__ __launch_bounds__(kBlockM)
void vf_swiglu_emit_shared_block(
    __gm__ uint32_t* block_desc_gm,
    __gm__ uint32_t* row_desc_gm,
    uint32_t epoch,
    uint32_t b,
    uint32_t rank,
    uint32_t first,
    uint32_t valid
) {
    constexpr uint32_t kFp32OneBits = 0x3f800000u;
    const uint32_t m = static_cast<uint32_t>(threadIdx.x);
    if (m == 0u) {
        asc_stcg(block_desc_gm + 0u, epoch);
        asc_stcg(block_desc_gm + 1u, b);
        asc_stcg(block_desc_gm + 2u, static_cast<uint32_t>(BlockKind::kShared));
        asc_stcg(block_desc_gm + 3u, kNone);
        asc_stcg(block_desc_gm + 4u, first);
        asc_stcg(block_desc_gm + 5u, valid);
    }
    if (m < valid) {
        const uint32_t rbase = m * 5u;
        asc_stcg(row_desc_gm + rbase + 0u, rank);
        asc_stcg(row_desc_gm + rbase + 1u, first + m);
        asc_stcg(row_desc_gm + rbase + 2u, kNone);
        asc_stcg(row_desc_gm + rbase + 3u, kNone);
        asc_stcg(row_desc_gm + rbase + 4u, kFp32OneBits);
    }
    asc_threadfence();
}

struct SwigluDeviceMemOps : DeviceMemOps {
    __aicore__ static __forceinline__ uint32_t fetch_add32(__gm__ uint32_t* ptr, uint32_t delta) {
        return asc_atomic_add(ptr, delta);
    }

    __aicore__ static __forceinline__ void emit_shared_block_desc(
        const RunConfig& run, uint32_t s, uint32_t b, uint32_t first, uint32_t valid
    ) {
        auto* blk_gm = reinterpret_cast<__gm__ uint32_t*>(
            block_desc_ptr(run.workspace_base + run.regions.block_desc.offset, s));
        auto* rows_gm = reinterpret_cast<__gm__ uint32_t*>(
            row_desc_ptr(run.workspace_base, run.regions, s, 0u));
        asc_sync_pipe(PIPE_ALL);
        asc_vf_call<vf_swiglu_emit_shared_block<>>(
            cce::dim3(kBlockM),
            blk_gm, rows_gm, run.epoch, b, run.shape.rank, first, valid);
        asc_sync_pipe(PIPE_ALL);
    }
};

__aicore__ inline void run_swiglu_pool_with_counter(
    const RunConfig& run, uint32_t local_id, uint32_t pool_size, __gm__ uint32_t* done_counter
) {
    SwigluTileEngine<> engine{};
    (void)run_swiglu_pool_impl<SwigluDeviceMemOps>(run, local_id, pool_size, engine, done_counter);
    asc_sync_pipe(PIPE_ALL);
}

}  // namespace swiglu

__aicore__ inline void run_swiglu_pool(const RunConfig& run, uint32_t local_id, uint32_t pool_size) {
    __gm__ uint32_t* done_counter =
        (run.regions.s_private.bytes >= sizeof(uint32_t))
            ? signal_ptr(run.workspace_base, run.regions.s_private, 0u)
            : nullptr;
    swiglu::run_swiglu_pool_with_counter(run, local_id, pool_size, done_counter);
}

#endif  // __CCE__

}  // namespace deep_gemm::megamoe_pooled
