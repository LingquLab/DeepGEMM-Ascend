#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// A2 ping/pong buffers with runtime H slicing; routed rows retain TopK order.
#include <deep_gemm/simd/mega_moe.hpp>
#include <deep_gemm/megamoe_pooled/combine/transport.hpp>

namespace deep_gemm::megamoe_pooled::combine {
// Runtime-H counterpart of mega_moe::vf_rms_norm. Instruction and rounding
// order match the existing template; no partial sums cross AIV boundaries.
template <typename Out>
__simd_vf__ inline void rms_norm(__ubuf__ Out* row, __ubuf__ Out* weight,
                                uint32_t hidden, float eps, __ubuf__ float* square) {
    constexpr uint32_t v = sizeof(vector_float) / sizeof(float);
    const auto mask = asc_create_mask_b32(PAT_ALL);
    vector_float inv, value, w, one;
    asc_loadalign(inv, square);
    asc_reduce_sum(inv, inv, mask);
    asc_duplicate(inv, inv, mask);
    asc_duplicate_scalar(one, 1.f, mask);
    asc_mul_scalar(inv, inv, 1.f / hidden, mask);
    asc_add_scalar(inv, inv, eps, mask);
    asc_sqrt(inv, inv, mask);
    asc_div(inv, one, inv, mask);
    for (uint32_t j = 0; j < hidden; j += v) {
        mega_moe::load_as_float(value, row + j);
        mega_moe::load_as_float(w, weight + j);
        asc_mul(value, value, inv, mask);
        asc_mul(value, value, w, mask);
        if constexpr (std::is_same_v<Out, float>) asc_storealign(row + j, value, mask);
        else {
            vector_bfloat16_t packed;
            asc_float2bfloat16_rn(packed, value, mask, ASC_POSITION_EVEN);
            asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(row + j),
                reinterpret_cast<vector_float&>(packed), mask);
        }
    }
}

template <typename Out, bool RMS>
struct Reducer {
    const RunConfig& run;
    UBPlan ub;
    uint32_t task_index = 0, slice_index = 0;
#ifdef DEEP_GEMM_COMBINE_D7
    __gm__ Timeline* timeline = nullptr;
#endif
    bool prefetched[2]{}, input_used[2]{}, output_used[2]{}, weight_loaded = false;

    __aicore__ explicit Reducer(const RunConfig& r)
        : run(r), ub(ub_plan(r.shape, std::is_same_v<Out, float>, RMS)) {}

    __aicore__ void load_input(uint32_t stage, uint32_t t, const uint32_t* ids,
                               uint32_t count, uint32_t base, uint32_t q) {
        if (input_used[stage]) {
            deep_gemm::wait<PIPE_V, PIPE_MTE2>(PipeEvent<PIPE_V, PIPE_MTE2>{stage});
            input_used[stage] = false;
        }
        auto* input = reinterpret_cast<__ubuf__ bfloat16_t*>(static_cast<uintptr_t>(ub.input[stage]));
        const uint64_t hidden = run.shape.hidden;
        const uint64_t stride_bytes = hidden * 2u;
        const uint64_t row_stride_elems = return_row_stride_elems(run.shape.hidden);
        auto* return_base = reinterpret_cast<__gm__ bfloat16_t*>(
            run.workspace_base + run.regions.return_buf.offset +
            return_bank_offset(run.shape, run.epoch)) + base;
        for (uint32_t k = 0; k < count; ++k) {
            copy_gm_to_ub(input + uint64_t{k} * q, return_base + uint64_t{ids[k]} * row_stride_elems,
                          1, q, stride_bytes, asc_load_l2_cache_mode::NOTALLOC_DROP);
        }
        if (run.shape.num_shared_experts) {
            auto* source = reinterpret_cast<__gm__ bfloat16_t*>(
                run.workspace_base + run.regions.shared_out.offset +
                shared_out_bank_offset(run.shape, run.epoch)) +
                uint64_t{t} * row_stride_elems + base;
            copy_gm_to_ub(input + uint64_t{count} * q, source, 1, q, stride_bytes,
                          asc_load_l2_cache_mode::NOTALLOC_DROP);
        }
        deep_gemm::notify<PIPE_MTE2, PIPE_V>(PipeEvent<PIPE_MTE2, PIPE_V>{stage});
    }

    __aicore__ bool probe_token_coarse(uint32_t t, const uint32_t* ids, uint32_t count) const {
        if constexpr (RMS || std::is_same_v<Out, float>) {
            (void)t; (void)ids; (void)count;
            return true;
        } else {
            // Probe the very last 2B of each row (high 16 bits of the final uint32_t),
            // which is the last beat to land in ascending URMA/MTE writes.
            const uint32_t row_bytes = run.shape.hidden * 2u;
            const uint32_t tail_word_off = row_bytes - 4u;
            const uint64_t row_stride = return_row_stride_bytes(run.shape.hidden);
            const uint64_t ret_base = run.workspace_base + run.regions.return_buf.offset +
                return_bank_offset(run.shape, run.epoch) + tail_word_off;
            for (uint32_t k = 0u; k < count; ++k) {
                const auto* ptr = reinterpret_cast<__gm__ const uint32_t*>(ret_base + uint64_t{ids[k]} * row_stride);
                if (static_cast<uint16_t>(DeviceMemOps::load32(ptr) >> 16u) == kCombineSentinelBF16) return false;
            }
            if (run.shape.num_shared_experts) {
                const uint64_t sh_base = run.workspace_base + run.regions.shared_out.offset +
                    shared_out_bank_offset(run.shape, run.epoch) + tail_word_off;
                const auto* ptr = reinterpret_cast<__gm__ const uint32_t*>(sh_base + uint64_t{t} * row_stride);
                if (static_cast<uint16_t>(DeviceMemOps::load32(ptr) >> 16u) == kCombineSentinelBF16) return false;
            }
            return true;
        }
    }

    __aicore__ bool reduce_sentinel_try(uint32_t t, const uint32_t* ids, uint32_t count) {
        if constexpr (RMS || std::is_same_v<Out, float>) {
            return reduce(t, ids, count);
        } else {
            if (!ub.ok || ub.q < run.shape.hidden) return false;
            const uint32_t out = task_index % 2u;
            if (output_used[out]) {
                deep_gemm::wait<PIPE_MTE3, PIPE_V>(PipeEvent<PIPE_MTE3, PIPE_V>{out + 2u});
                output_used[out] = false;
            }
            auto* output = reinterpret_cast<__ubuf__ Out*>(static_cast<uintptr_t>(ub.output[out]));
            auto* status_buf = reinterpret_cast<__ubuf__ uint16_t*>(uintptr_t{kSentinelStatusOffset});
            const uint32_t stage = slice_index % 2u;
            if (prefetched[stage]) prefetched[stage] = false;
            else load_input(stage, t, ids, count, 0, run.shape.hidden);
            deep_gemm::wait<PIPE_MTE2, PIPE_V>(PipeEvent<PIPE_MTE2, PIPE_V>{stage});
            auto* input = reinterpret_cast<__ubuf__ bfloat16_t*>(static_cast<uintptr_t>(ub.input[stage]));
#ifdef DEEP_GEMM_COMBINE_D7
            if (timeline && !task_index)
                DeviceMemOps::store64(&timeline->reduce_emit, DeviceMemOps::now_cycle());
#endif
            if (run.shape.num_shared_experts) {
                mega_moe::vf_combine_reduce_sentinel_all<true>(
                    input, output, count, run.shape.hidden, status_buf, stage);
            } else {
                mega_moe::vf_combine_reduce_sentinel_all<false>(
                    input, output, count, run.shape.hidden, status_buf, stage);
            }
            deep_gemm::notify<PIPE_V, PIPE_MTE2>(PipeEvent<PIPE_V, PIPE_MTE2>{stage});
            input_used[stage] = true;
            ++slice_index;
            fence<PIPE_V, PIPE_S>(4u);
            asc_sync_data_barrier(DSB_UB);
            const uint16_t sentinel_max = reinterpret_cast<volatile __ubuf__ uint16_t*>(uintptr_t{kSentinelStatusOffset})[stage];
            if (sentinel_max == kCombineSentinelBF16) return false;
            fence<PIPE_V, PIPE_MTE3>(out + 2u);
            copy_ub_to_gm(reinterpret_cast<__gm__ Out*>(run.output_y) + uint64_t{t} * run.shape.hidden,
                output, 1, run.shape.hidden, uint64_t{run.shape.hidden} * sizeof(Out),
                asc_store_l2_cache_mode::NOTALLOC_CLEAN);
            deep_gemm::notify<PIPE_MTE3, PIPE_V>(PipeEvent<PIPE_MTE3, PIPE_V>{out + 2u});
            output_used[out] = true;
            ++task_index;
            return true;
        }
    }

    __aicore__ void reset_inactive_bank(uint32_t reduce_id, uint32_t num_reducers) {
        if constexpr (RMS || std::is_same_v<Out, float>) {
            (void)reduce_id; (void)num_reducers;
            return;
        } else {
            if (!ub.ok || !num_reducers || reduce_id >= num_reducers) return;
            // Write 32B 0xFFFF sentinels to the TAIL (+96..127) of every 128B L2
            // sector (covers both 128B MTE L2 sectors and 512B URMA chunk tails).
            constexpr uint32_t kSectorBytes = 128u;
            constexpr uint32_t kTailOffset = kSectorBytes - 32u;
            const uint32_t row_stride = static_cast<uint32_t>(return_row_stride_bytes(run.shape.hidden));
            const uint32_t chunks_per_row = row_stride >> 7u;
            if (!chunks_per_row) return;
            // finish() has already drained all MTE2/V/MTE3 events; ub.input[0] is
            // 512B-aligned and free to hold the 256B 0xFFFF template.
            auto* tmpl_u32 = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(ub.input[0]));
            auto* tmpl_u8 = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(ub.input[0]));
            mega_moe::vf_fill_sentinel<sizeof(vector_uint32_t)>(tmpl_u32);
            fence<PIPE_V, PIPE_MTE3>(4u);

            // Use 32-bit counters and power-of-2 burst step (32768 < 65535) so
            // LLVM CCE never lowers 64-bit udiv / trip-count to __multi3.
            constexpr uint32_t kBurstMax = 32768u;
            const uint32_t total_ret_rows = run.shape.num_topk * run.shape.num_max_tokens_per_rank;
            const uint32_t ret_per = (total_ret_rows + num_reducers - 1u) / num_reducers;
            const uint32_t ret_begin = reduce_id * ret_per;
            const uint32_t ret_end = (ret_begin + ret_per < total_ret_rows) ? (ret_begin + ret_per) : total_ret_rows;
            if (ret_begin < ret_end) {
                uint32_t rem = (ret_end - ret_begin) * chunks_per_row;
                uint64_t addr = run.workspace_base + run.regions.return_buf.offset +
                    return_bank_offset(run.shape, run.epoch, true) + uint64_t{ret_begin} * row_stride + kTailOffset;
                while (rem > 0u) {
                    const uint32_t n = rem < kBurstMax ? rem : kBurstMax;
                    asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(addr), tmpl_u8,
                                         static_cast<uint16_t>(n), 32u, asc_store_l2_cache_mode::NOTALLOC_CLEAN,
                                         kSectorBytes, 0u);
                    addr += uint64_t{n} << 7u;
                    rem -= n;
                }
            }
            if (run.shape.num_shared_experts && run.regions.shared_out.bytes > 0u) {
                const uint32_t total_sh_rows = run.shape.num_max_tokens_per_rank;
                const uint32_t sh_per = (total_sh_rows + num_reducers - 1u) / num_reducers;
                const uint32_t sh_begin = reduce_id * sh_per;
                const uint32_t sh_end = (sh_begin + sh_per < total_sh_rows) ? (sh_begin + sh_per) : total_sh_rows;
                if (sh_begin < sh_end) {
                    uint32_t rem = (sh_end - sh_begin) * chunks_per_row;
                    uint64_t addr = run.workspace_base + run.regions.shared_out.offset +
                        shared_out_bank_offset(run.shape, run.epoch, true) + uint64_t{sh_begin} * row_stride + kTailOffset;
                    while (rem > 0u) {
                        const uint32_t n = rem < kBurstMax ? rem : kBurstMax;
                        asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(addr), tmpl_u8,
                                             static_cast<uint16_t>(n), 32u, asc_store_l2_cache_mode::NOTALLOC_CLEAN,
                                             kSectorBytes, 0u);
                        addr += uint64_t{n} << 7u;
                        rem -= n;
                    }
                }
            }
            fence<PIPE_MTE3, PIPE_S>(4u);
        }
    }

    __aicore__ void prefetch(uint32_t stage, uint32_t t, const uint32_t* ids, uint32_t count) {
        load_input(stage, t, ids, count, 0, run.shape.hidden);
        prefetched[stage] = true;
    }

    __aicore__ bool reduce(uint32_t t, const uint32_t* ids, uint32_t count) {
        // Engine owns batch and per-token stop checks for both adapters.
        if (!ub.ok) return false;
        const uint32_t out = task_index % 2u;
        if (output_used[out]) {
            deep_gemm::wait<PIPE_MTE3, PIPE_V>(PipeEvent<PIPE_MTE3, PIPE_V>{out + 2u});
            output_used[out] = false;
        }
        auto* output = reinterpret_cast<__ubuf__ Out*>(static_cast<uintptr_t>(ub.output[out]));
        auto* weight = reinterpret_cast<__ubuf__ Out*>(static_cast<uintptr_t>(ub.weight));
        auto* square = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(ub.square));
        if constexpr (RMS) {
            if (!weight_loaded) {
                copy_gm_to_ub(weight, reinterpret_cast<__gm__ Out*>(run.rms_weight),
                    1, run.shape.hidden, uint64_t{run.shape.hidden} * sizeof(Out));
                fence<PIPE_MTE2, PIPE_V>(4u);
                weight_loaded = true;
            }
        }
        uint32_t stage = slice_index % 2u;
        const uint32_t first_q = ub.q < run.shape.hidden ? ub.q : run.shape.hidden;
        if (prefetched[stage]) prefetched[stage] = false;
        else load_input(stage, t, ids, count, 0, first_q);
        for (uint32_t base = 0; base < run.shape.hidden; base += ub.q) {
            const uint32_t remaining = run.shape.hidden - base;
            const uint32_t q = remaining < ub.q ? remaining : ub.q;
            const bool next = remaining > ub.q;
            if (next) {
                const uint32_t tail = remaining - ub.q;
                load_input(stage ^ 1u, t, ids, count, base + ub.q, tail < ub.q ? tail : ub.q);
            }
            deep_gemm::wait<PIPE_MTE2, PIPE_V>(PipeEvent<PIPE_MTE2, PIPE_V>{stage});
            auto* input = reinterpret_cast<__ubuf__ bfloat16_t*>(static_cast<uintptr_t>(ub.input[stage]));
#ifdef DEEP_GEMM_COMBINE_D7
            if (timeline && !task_index && !base)
                DeviceMemOps::store64(&timeline->reduce_emit, DeviceMemOps::now_cycle());
#endif
            mega_moe::vf_combine_reduce<RMS>(input, output + base,
                count + (run.shape.num_shared_experts != 0u), q, square, base == 0u);
            deep_gemm::notify<PIPE_V, PIPE_MTE2>(PipeEvent<PIPE_V, PIPE_MTE2>{stage});
            input_used[stage] = true;
            ++slice_index;
            stage ^= 1u;
        }
        if constexpr (RMS) rms_norm(output, weight, run.shape.hidden, run.rms_eps, square);
        fence<PIPE_V, PIPE_MTE3>(out + 2u);
        copy_ub_to_gm(reinterpret_cast<__gm__ Out*>(run.output_y) + uint64_t{t} * run.shape.hidden,
            output, 1, run.shape.hidden, uint64_t{run.shape.hidden} * sizeof(Out),
            asc_store_l2_cache_mode::NOTALLOC_CLEAN);
        deep_gemm::notify<PIPE_MTE3, PIPE_V>(PipeEvent<PIPE_MTE3, PIPE_V>{out + 2u});
        output_used[out] = true;
        ++task_index;
        return true;
    }

    __aicore__ void finish() {
        for (uint32_t i = 0; i < 2u; ++i) {
            // Stop or invalid metadata may leave a prefetched token unused.
            if (prefetched[i]) {
                deep_gemm::wait<PIPE_MTE2, PIPE_V>(PipeEvent<PIPE_MTE2, PIPE_V>{i});
                prefetched[i] = false;
            }
            if (input_used[i]) {
                deep_gemm::wait<PIPE_V, PIPE_MTE2>(PipeEvent<PIPE_V, PIPE_MTE2>{i});
                input_used[i] = false;
            }
            if (output_used[i]) {
                deep_gemm::wait<PIPE_MTE3, PIPE_V>(PipeEvent<PIPE_MTE3, PIPE_V>{i + 2u});
                output_used[i] = false;
            }
        }
        fence<PIPE_MTE2, PIPE_S>(4u);
        fence<PIPE_MTE3, PIPE_S>(4u);
        slice_index = 0u;
    }
};
}  // namespace deep_gemm::megamoe_pooled::combine
