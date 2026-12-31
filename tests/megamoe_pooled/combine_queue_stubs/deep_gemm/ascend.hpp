#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// CPU-only shim for test_combine_queue. TileXR supplies its own device stubs.
// Emulate peer table and WQE transfers. Payload DMA is outside this test.
#include <kernel_operator.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>

using bfloat16_t = uint16_t;
enum pipe_t { PIPE_S, PIPE_MTE2, PIPE_MTE3 };
enum { DSB_UB, DSB_DDR };
enum class asc_load_l2_cache_mode { NORMAL_FIRST_VICTIM, NOTALLOC_DROP };
inline void asc_copy_gm2ub_align(uint8_t* dst, uint8_t* src, uint32_t n, uint32_t bytes,
                                int, int, bool, auto, uint32_t, uint32_t) {
    std::memcpy(dst, src, n * bytes);
}
enum class asc_store_l2_cache_mode { NORMAL_FIRST_VICTIM, NOTALLOC_CLEAN };
inline void asc_sync_pipe(pipe_t) {}
inline void asc_set_atomic_add_bfloat() {}
inline void asc_set_atomic_none() {}
inline void asc_sync_data_barrier(int) {}
inline void asc_copy_ub2gm_align(uint8_t* dst, uint8_t* src, uint32_t n, uint32_t bytes,
                                auto, uint32_t, uint32_t) {
    std::memcpy(dst, src, n * bytes);
}

namespace deep_gemm {
template<pipe_t From, pipe_t To> struct PipeEvent { uint32_t id; };
template<pipe_t From, pipe_t To> void notify(PipeEvent<From, To>) {}
template<pipe_t From, pipe_t To> void wait(PipeEvent<From, To>) {}
inline void copy_gm_to_ub(...) { std::abort(); }
inline void copy_ub_to_gm(...) { std::abort(); }
}  // namespace deep_gemm
