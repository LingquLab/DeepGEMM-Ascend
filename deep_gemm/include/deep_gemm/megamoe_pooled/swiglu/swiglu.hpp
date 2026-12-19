#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// MegaMoE v2 ④ SwiGLU pool standard entry (README.md §6.2, §7.3; 04-swiglu.md).

#include <cstdint>

#include <deep_gemm/megamoe_pooled/common.hpp>
#include <deep_gemm/megamoe_pooled/swiglu/swiglu_kernel.hpp>
#include <deep_gemm/megamoe_pooled/swiglu/swiglu_scheduler.hpp>

namespace deep_gemm::megamoe_pooled {

#ifdef __CCE__

namespace swiglu {

struct SwigluDeviceMemOps : DeviceMemOps {
    __aicore__ static __forceinline__ uint32_t fetch_add32(__gm__ uint32_t* ptr, uint32_t delta) {
        return asc_atomic_add(ptr, delta);
    }
};

__aicore__ inline void run_swiglu_pool_with_counter(
    const RunConfig& run, uint32_t local_id, uint32_t pool_size, __gm__ uint32_t* done_counter
) {
    SwigluTileEngine<32u> engine{};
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
