#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// MegaMoE v2 Weights Pool (②): Ascend A5 AIV continuous double-buffered K32-chunk
// FP4->FP8 expander and standard single-TU inline pool entry points.

#include <cstdint>

#include <deep_gemm/megamoe_pooled/weights/engine.hpp>

#ifdef __CCE__
#include <deep_gemm/simd/mega_moe.hpp>

namespace deep_gemm::megamoe_pooled::weights {

template <uint32_t kMaxChunkK32 = kDefaultMaxChunkK32>
struct AivK32DoubleBufferExpander {
    static_assert(kMaxChunkK32 >= 1u && kMaxChunkK32 <= kDefaultMaxChunkK32,
                  "K32 chunk must fit both ping-pong buffers");

    static constexpr uint32_t kStripInBytes = kBlockN * (kMxGroupSize / 2u);   // N512: 8 KiB, N256: 4 KiB
    static constexpr uint32_t kStripOutBytes = kBlockN * kMxGroupSize;         // N512: 16 KiB, N256: 8 KiB
    static constexpr uint32_t kMaxInBytes = kMaxChunkK32 * kStripInBytes;
    static constexpr uint32_t kMaxOutBytes = kMaxChunkK32 * kStripOutBytes;
    static_assert(2u * (kMaxInBytes + kMaxOutBytes) <= UBSizeBytes,
                  "Double-buffered K32 chunks exceed Ascend A5 256 KiB UB capacity");

    // Persistent cross-slice/cross-expert deadline state for optional HBM-read pacing.
    uint64_t pace_next_due = 0ull;

    __aicore__ static __forceinline__ void cast_k32_chunk(
        uint32_t chunk_k32, __ubuf__ uint8_t* src, __ubuf__ uint8_t* dst
    ) {
        switch (chunk_k32) {
            case 1u: mega_moe::vf_cast_fp4_to_fp8_scaled<1u * kBlockN * kMxGroupSize>(src, dst); break;
            case 2u: mega_moe::vf_cast_fp4_to_fp8_scaled<2u * kBlockN * kMxGroupSize>(src, dst); break;
            case 3u: mega_moe::vf_cast_fp4_to_fp8_scaled<3u * kBlockN * kMxGroupSize>(src, dst); break;
            case 4u: mega_moe::vf_cast_fp4_to_fp8_scaled<4u * kBlockN * kMxGroupSize>(src, dst); break;
            case 5u:
                if constexpr (kMaxChunkK32 >= 5u)
                    mega_moe::vf_cast_fp4_to_fp8_scaled<5u * kBlockN * kMxGroupSize>(src, dst);
                break;
            case 6u:
                if constexpr (kMaxChunkK32 >= 6u)
                    mega_moe::vf_cast_fp4_to_fp8_scaled<6u * kBlockN * kMxGroupSize>(src, dst);
                break;
            case 7u:
                if constexpr (kMaxChunkK32 >= 7u)
                    mega_moe::vf_cast_fp4_to_fp8_scaled<7u * kBlockN * kMxGroupSize>(src, dst);
                break;
            case 8u:
                if constexpr (kMaxChunkK32 >= 8u)
                    mega_moe::vf_cast_fp4_to_fp8_scaled<8u * kBlockN * kMxGroupSize>(src, dst);
                break;
            case 9u:
                if constexpr (kMaxChunkK32 >= 9u)
                    mega_moe::vf_cast_fp4_to_fp8_scaled<9u * kBlockN * kMxGroupSize>(src, dst);
                break;
            case 10u:
                if constexpr (kMaxChunkK32 >= 10u)
                    mega_moe::vf_cast_fp4_to_fp8_scaled<10u * kBlockN * kMxGroupSize>(src, dst);
                break;
        }
    }

    // Expands N512 blocks [n_begin, n_end) across [range.begin, range.end) with continuous
    // 2-stage ping-pong UB double buffering. All PipeEvent tokens are strictly balanced on
    // every exit path (including empty ranges and early abort).
    template <bool kEnablePacing, typename StopFn>
    __aicore__ inline bool expand_worker_n_range_impl(
        const WeightsPlan& plan, uint32_t layer_idx, uint32_t expert, uint32_t slot,
        uint32_t n_begin, uint32_t n_end, K32Range range, StopFn&& should_stop
    ) {
        if (range.count() == 0u || n_begin >= n_end) return true;

        constexpr ub_ptr<uint8_t> packed(1u, kMaxInBytes, 0u);
        constexpr ub_ptr<uint8_t> expanded(1u, kMaxOutBytes, 2u * kMaxInBytes);

        constexpr PipeEvent<PIPE_MTE2, PIPE_V> ev_in_full{0u};
        constexpr PipeEvent<PIPE_V, PIPE_MTE2> ev_in_empty{0u};
        constexpr PipeEvent<PIPE_V, PIPE_MTE3> ev_out_full{0u};
        constexpr PipeEvent<PIPE_MTE3, PIPE_V> ev_out_empty{0u};

        const uint32_t K = plan.layer_k(layer_idx);
        const uint64_t slot_bytes = plan.layer_slot_bytes(layer_idx);
        const uint64_t w4_base = plan.layer_w4_base(layer_idx) + plan.layer_w4_expert_offset(layer_idx, expert);
        const uint64_t pool_base = plan.workspace_base + plan.layer_pool_region(layer_idx).offset;
        // Bit 23 (8388608): retain expanded right-matrix weights in local 64 MiB half-L2 as
        // NORMAL_LAST_VICTIM (best paired with bit 16+17 half-domain locality + L2 bypass of GU/Z).
        const bool e0_fv = kEnablePacing && ((plan.w_pace_flags & 2u) != 0u) && (layer_idx == 0u) && (expert == 0u);
        const asc_store_l2_cache_mode w_store_l2 =
            (((plan.reserved & 8388608u) != 0u) && !e0_fv)
                ? asc_store_l2_cache_mode::NORMAL_LAST_VICTIM
                : asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM;

        uint64_t pace_cyc_per_k32 = 0ull;
        if constexpr (kEnablePacing) {
            const bool fast_w1_e0 = ((plan.w_pace_flags & 1u) != 0u) && (layer_idx == 0u) && (expert == 0u);
            pace_cyc_per_k32 = fast_w1_e0 ? 0ull : static_cast<uint64_t>(plan.w_pace_period_cyc);
            if (fast_w1_e0) {
                pace_next_due = 0ull;
            }
        }

        // Prime both ping-pong buffers; matched by two unconditional waits after loop.
        notify<PIPE_V, PIPE_MTE2>(ev_in_empty, 0u);
        notify<PIPE_V, PIPE_MTE2>(ev_in_empty, 1u);
        notify<PIPE_MTE3, PIPE_V>(ev_out_empty, 0u);
        notify<PIPE_MTE3, PIPE_V>(ev_out_empty, 1u);

        bool stopped = false;
        uint32_t step = 0u;
        for (uint32_t n = n_begin; n < n_end; ++n) {
            if (should_stop()) {
                stopped = true;
                break;
            }
            for (uint32_t k32 = range.begin; k32 < range.end; ) {
                const uint32_t rem = range.end - k32;
                const uint32_t chunk = rem > kMaxChunkK32 ? kMaxChunkK32 : rem;
                const uint32_t buf = step & 1u;
                const uint32_t in_bytes = chunk * kStripInBytes;
                const uint32_t out_bytes = chunk * kStripOutBytes;

                auto* src = reinterpret_cast<__gm__ uint8_t*>(
                    static_cast<uintptr_t>(w4_base + w4_k32_slice_byte_offset(n, k32, K))
                );
                auto* dst = reinterpret_cast<__gm__ uint8_t*>(
                    static_cast<uintptr_t>(pool_base + w_pool_k32_slice_byte_offset(slot, n, k32, K, slot_bytes))
                );

                if constexpr (kEnablePacing) {
                    if (pace_cyc_per_k32 != 0ull) {
                        const uint64_t step_cyc = pace_cyc_per_k32 * static_cast<uint64_t>(chunk);
                        if (pace_next_due == 0ull) {
                            pace_next_due = DeviceMemOps::now_cycle() +
                                ((static_cast<uint64_t>(plan.w_stagger_id) * 41ull) % step_cyc);
                        }
                        while (DeviceMemOps::now_cycle() < pace_next_due) {}
                    }
                }

                wait<PIPE_V, PIPE_MTE2>(ev_in_empty, buf);
                copy_gm_to_ub(packed[buf], src, in_bytes, asc_load_l2_cache_mode::NOTALLOC_KEEP);
                notify<PIPE_MTE2, PIPE_V>(ev_in_full, buf);

                if constexpr (kEnablePacing) {
                    if (pace_cyc_per_k32 != 0ull) {
                        pace_next_due += pace_cyc_per_k32 * static_cast<uint64_t>(chunk);
                        const uint64_t now = DeviceMemOps::now_cycle();
                        if (pace_next_due < now) pace_next_due = now;
                    }
                }

                wait<PIPE_MTE2, PIPE_V>(ev_in_full, buf);
                wait<PIPE_MTE3, PIPE_V>(ev_out_empty, buf);
                cast_k32_chunk(chunk, packed[buf].ptr(), expanded[buf].ptr());
                notify<PIPE_V, PIPE_MTE2>(ev_in_empty, buf);
                notify<PIPE_V, PIPE_MTE3>(ev_out_full, buf);

                wait<PIPE_V, PIPE_MTE3>(ev_out_full, buf);
                copy_ub_to_gm(dst, expanded[buf], 1u, out_bytes, out_bytes, w_store_l2);
                notify<PIPE_MTE3, PIPE_V>(ev_out_empty, buf);

                k32 += chunk;
                ++step;
            }
        }

        // Consume trailing tokens from both ping-pong buffers (exact 1:1 balance).
        wait<PIPE_V, PIPE_MTE2>(ev_in_empty, 0u);
        wait<PIPE_V, PIPE_MTE2>(ev_in_empty, 1u);
        wait<PIPE_MTE3, PIPE_V>(ev_out_empty, 0u);
        wait<PIPE_MTE3, PIPE_V>(ev_out_empty, 1u);
        return !stopped;
    }

    template <typename StopFn>
    __attribute__((noinline)) __aicore__ bool expand_worker_n_range_paced(
        const WeightsPlan& plan, uint32_t layer_idx, uint32_t expert, uint32_t slot,
        uint32_t n_begin, uint32_t n_end, K32Range range, StopFn&& should_stop
    ) {
        return expand_worker_n_range_impl<true>(
            plan, layer_idx, expert, slot, n_begin, n_end, range, should_stop);
    }

    template <typename StopFn>
    __aicore__ inline bool expand_worker_n_range(
        const WeightsPlan& plan, uint32_t layer_idx, uint32_t expert, uint32_t slot,
        uint32_t n_begin, uint32_t n_end, K32Range range, StopFn&& should_stop
    ) {
        if (__builtin_expect(plan.w_pace_period_cyc == 0u, 1)) {
            return expand_worker_n_range_impl<false>(
                plan, layer_idx, expert, slot, n_begin, n_end, range, should_stop);
        }
        return expand_worker_n_range_paced(
            plan, layer_idx, expert, slot, n_begin, n_end, range, should_stop);
    }

    // Flattened 1D contiguous K32-strip expander across [strip_begin, strip_end), where
    // strip_idx = n * num_k32 + k32. Because w4_l1/w4_l2 and w1_pool/w2_pool are laid out
    // contiguously in (n, k32) order, strips cross N-block boundaries seamlessly at full
    // K160 chunk size (zero tail fragmentation) with optional HBM-read pacing.
    template <typename StopFn>
    __aicore__ inline bool expand_worker_flat_strips(
        const WeightsPlan& plan, uint32_t layer_idx, uint32_t expert, uint32_t slot,
        uint32_t strip_begin, uint32_t strip_end, StopFn&& should_stop
    ) {
        if (strip_begin >= strip_end) return true;

        constexpr ub_ptr<uint8_t> packed(1u, kMaxInBytes, 0u);
        constexpr ub_ptr<uint8_t> expanded(1u, kMaxOutBytes, 2u * kMaxInBytes);

        constexpr PipeEvent<PIPE_MTE2, PIPE_V> ev_in_full{0u};
        constexpr PipeEvent<PIPE_V, PIPE_MTE2> ev_in_empty{0u};
        constexpr PipeEvent<PIPE_V, PIPE_MTE3> ev_out_full{0u};
        constexpr PipeEvent<PIPE_MTE3, PIPE_V> ev_out_empty{0u};

        const uint64_t slot_bytes = plan.layer_slot_bytes(layer_idx);
        const uint64_t w4_base = plan.layer_w4_base(layer_idx) + plan.layer_w4_expert_offset(layer_idx, expert);
        const uint64_t pool_base = plan.workspace_base + plan.layer_pool_region(layer_idx).offset +
                                   static_cast<uint64_t>(slot) * slot_bytes;
        const bool e0_fv = ((plan.w_pace_flags & 2u) != 0u) && (layer_idx == 0u) && (expert == 0u);
        const asc_store_l2_cache_mode w_store_l2 =
            (((plan.reserved & 8388608u) != 0u) && !e0_fv)
                ? asc_store_l2_cache_mode::NORMAL_LAST_VICTIM
                : asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM;

        const bool fast_w1_e0 = ((plan.w_pace_flags & 1u) != 0u) && (layer_idx == 0u) && (expert == 0u);
        const uint64_t pace_cyc_per_k32 = fast_w1_e0 ? 0ull : static_cast<uint64_t>(plan.w_pace_period_cyc);
        if (fast_w1_e0) {
            pace_next_due = 0ull;
        }

        notify<PIPE_V, PIPE_MTE2>(ev_in_empty, 0u);
        notify<PIPE_V, PIPE_MTE2>(ev_in_empty, 1u);
        notify<PIPE_MTE3, PIPE_V>(ev_out_empty, 0u);
        notify<PIPE_MTE3, PIPE_V>(ev_out_empty, 1u);

        bool stopped = false;
        uint32_t step = 0u;
        for (uint32_t s = strip_begin; s < strip_end; ) {
            if ((step & 7u) == 0u && should_stop()) {
                stopped = true;
                break;
            }
            const uint32_t rem = strip_end - s;
            const uint32_t chunk = rem > kMaxChunkK32 ? kMaxChunkK32 : rem;
            const uint32_t buf = step & 1u;
            const uint32_t in_bytes = chunk * kStripInBytes;
            const uint32_t out_bytes = chunk * kStripOutBytes;

            auto* src = reinterpret_cast<__gm__ uint8_t*>(
                static_cast<uintptr_t>(w4_base + static_cast<uint64_t>(s) * kStripInBytes)
            );
            auto* dst = reinterpret_cast<__gm__ uint8_t*>(
                static_cast<uintptr_t>(pool_base + static_cast<uint64_t>(s) * kStripOutBytes)
            );

            if (pace_cyc_per_k32 != 0ull) {
                const uint64_t step_cyc = pace_cyc_per_k32 * static_cast<uint64_t>(chunk);
                if (pace_next_due == 0ull) {
                    pace_next_due = DeviceMemOps::now_cycle() +
                        ((static_cast<uint64_t>(plan.w_stagger_id) * 41ull) % step_cyc);
                }
                while (DeviceMemOps::now_cycle() < pace_next_due) {}
            }

            wait<PIPE_V, PIPE_MTE2>(ev_in_empty, buf);
            copy_gm_to_ub(packed[buf], src, in_bytes, asc_load_l2_cache_mode::NOTALLOC_KEEP);
            notify<PIPE_MTE2, PIPE_V>(ev_in_full, buf);

            if (pace_cyc_per_k32 != 0ull) {
                pace_next_due += pace_cyc_per_k32 * static_cast<uint64_t>(chunk);
                const uint64_t now = DeviceMemOps::now_cycle();
                if (pace_next_due < now) pace_next_due = now;
            }

            wait<PIPE_MTE2, PIPE_V>(ev_in_full, buf);
            wait<PIPE_MTE3, PIPE_V>(ev_out_empty, buf);
            cast_k32_chunk(chunk, packed[buf].ptr(), expanded[buf].ptr());
            notify<PIPE_V, PIPE_MTE2>(ev_in_empty, buf);
            notify<PIPE_V, PIPE_MTE3>(ev_out_full, buf);

            wait<PIPE_V, PIPE_MTE3>(ev_out_full, buf);
            copy_ub_to_gm(dst, expanded[buf], 1u, out_bytes, out_bytes, w_store_l2);
            notify<PIPE_MTE3, PIPE_V>(ev_out_empty, buf);

            s += chunk;
            ++step;
        }

        wait<PIPE_V, PIPE_MTE2>(ev_in_empty, 0u);
        wait<PIPE_V, PIPE_MTE2>(ev_in_empty, 1u);
        wait<PIPE_MTE3, PIPE_V>(ev_out_empty, 0u);
        wait<PIPE_MTE3, PIPE_V>(ev_out_empty, 1u);
        return !stopped;
    }

    template <typename StopFn>
    __aicore__ inline bool expand_worker_slice(
        const WeightsPlan& plan, uint32_t layer_idx, uint32_t expert, uint32_t slot,
        K32Range range, StopFn&& should_stop
    ) {
        if (range.count() == 0u) return true;
        const uint32_t total_n_blocks = plan.layer_n_blocks(layer_idx);
        const uint32_t n_begin = range.n_begin;
        const uint32_t n_end = (range.n_end > 0u && range.n_end <= total_n_blocks) ? range.n_end : total_n_blocks;
        return expand_worker_n_range(
            plan, layer_idx, expert, slot, n_begin, n_end, range, should_stop
        );
    }

    __aicore__ inline void wait_mte3_local() {
        constexpr PipeEvent<PIPE_MTE3, PIPE_S> ev_drained{4u};
        notify<PIPE_MTE3, PIPE_S>(ev_drained);
        wait<PIPE_MTE3, PIPE_S>(ev_drained);
    }

    __aicore__ inline void drain_writes() {
        wait_mte3_local();
        asc_sync_data_barrier(DSB_DDR);
    }

    __aicore__ inline void finish() {
        asc_sync_pipe(PIPE_ALL);
        asc_sync_data_barrier(DSB_DDR);
    }
};

template <uint32_t kMaxChunkK32 = kDefaultMaxChunkK32>
__aicore__ inline void run_weights_pool_with_plan(
    const WeightsPlan& plan, uint32_t local_id, uint32_t pool_size,
    __gm__ WeightsTraceBuffer* trace_buf = nullptr
) {
    AivK32DoubleBufferExpander<kMaxChunkK32> expander{};
    run_weights_worker<DeviceMemOps>(plan, local_id, pool_size, expander, trace_buf);
}

}  // namespace deep_gemm::megamoe_pooled::weights

namespace deep_gemm::megamoe_pooled {

// Standard single-TU inline pool entry matching entry.hpp & dispatch_pooled_kernel.
__aicore__ inline void run_weights_pool(
    const RunConfig& run, uint32_t local_id, uint32_t pool_size
) {
    weights::WeightsPlan plan{};
    weights::load_weights_plan(run, plan, local_id, pool_size);
    weights::run_weights_pool_with_plan<weights::kDefaultMaxChunkK32>(plan, local_id, pool_size);
}

// Traced entry used only by --profile 1 kernel (zero overhead when omitted).
__aicore__ inline void run_weights_pool_traced(
    const RunConfig& run, uint32_t local_id, uint32_t pool_size,
    __gm__ weights::WeightsTraceBuffer* trace_buf
) {
    weights::WeightsPlan plan{};
    weights::load_weights_plan(run, plan, local_id, pool_size);
    weights::run_weights_pool_with_plan<weights::kDefaultMaxChunkK32>(plan, local_id, pool_size, trace_buf);
}

// Low-overhead GM pointer overload (W-V2-C7): avoids 2 KiB stack copy & CCE GM aggregate copy.
template <uint32_t kMaxChunkK32 = weights::kDefaultMaxChunkK32>
__aicore__ inline void run_weights_pool(
    __gm__ const RunConfig* run, uint32_t local_id, uint32_t pool_size
) {
    weights::WeightsPlan plan{};
    weights::load_weights_plan_gm(run, plan, local_id, pool_size);
    weights::run_weights_pool_with_plan<kMaxChunkK32>(plan, local_id, pool_size);
}

}  // namespace deep_gemm::megamoe_pooled
#endif  // __CCE__
