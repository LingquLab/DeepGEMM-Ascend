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

struct Reducer {
    const RunConfig& run;
    UBPlan ub;
    uint32_t task_index = 0, slice_index = 0, sentinel_out_index = 0;
    bool prefetched[kMaxReduceStages]{}, input_used[kMaxReduceStages]{}, output_used[kMaxReduceStages]{};
    bool sentinel_v_pending[kMaxReduceStages]{}, mte3_to_mte2_pending[kMaxReduceStages]{}, weight_loaded = false;
    bool is_fp32 = false, has_rms = false, shared_atomic_y = false, atomic_bf16_active = false;

    __aicore__ explicit Reducer(const RunConfig& r, bool atomic_shared_y = false)
        : run(r), ub(ub_plan(r.shape, r.output_is_fp32 != 0u, r.enable_rms_norm != 0u, 0u, atomic_shared_y)),
          is_fp32(r.output_is_fp32 != 0u), has_rms(r.enable_rms_norm != 0u),
          shared_atomic_y(atomic_shared_y) {}

    __aicore__ uint32_t stages() const { return ub.ok && ub.stages ? ub.stages : 2u; }

    __aicore__ void load_input(uint32_t stage, uint32_t t, const uint32_t* ids,
                               uint32_t count, uint32_t base, uint32_t q) {
        if (mte3_to_mte2_pending[stage]) {
            deep_gemm::wait<PIPE_MTE3, PIPE_MTE2>(PipeEvent<PIPE_MTE3, PIPE_MTE2>{stage});
            mte3_to_mte2_pending[stage] = false;
        }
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
        if (run.shape.num_shared_experts && !shared_atomic_y) {
            auto* source = reinterpret_cast<__gm__ bfloat16_t*>(
                run.workspace_base + run.regions.shared_out.offset +
                shared_out_bank_offset(run.shape, run.epoch)) +
                uint64_t{t} * row_stride_elems + base;
            copy_gm_to_ub(input + uint64_t{count} * q, source, 1, q, stride_bytes,
                          asc_load_l2_cache_mode::NOTALLOC_DROP);
        }
        deep_gemm::notify<PIPE_MTE2, PIPE_V>(PipeEvent<PIPE_MTE2, PIPE_V>{stage});
    }

    __aicore__ bool probe_token_coarse(uint32_t t, const uint32_t* ids, uint32_t count,
                                       uint8_t& probed) const {
        // Incremental coarse probe: when shared experts are enabled, check
        // shared_out[t] FIRST (probed == 0) because in 5-pool F>=1 routed
        // rows mostly land before G_end while shared_out copies finish last
        // (1 GM read instead of 7 on unready shared tokens). Then advance
        // `probed` monotonically across routed rows so landed rows are
        // never re-read from uncached GM.
        const uint32_t row_bytes = run.shape.hidden * 2u;
        const uint32_t tail_word_off = row_bytes - 4u;
        const uint64_t row_stride = return_row_stride_bytes(run.shape.hidden);
        if (run.shape.num_shared_experts && !shared_atomic_y) {
            if (probed == 0u) {
                const uint64_t sh_base = run.workspace_base + run.regions.shared_out.offset +
                    shared_out_bank_offset(run.shape, run.epoch) + tail_word_off;
                const auto* ptr = reinterpret_cast<__gm__ const uint32_t*>(sh_base + uint64_t{t} * row_stride);
                if (static_cast<uint16_t>(DeviceMemOps::load32(ptr) >> 16u) == kCombineSentinelBF16)
                    return false;
                ++probed;
            }
            if (probed <= count) {
                const uint64_t ret_base = run.workspace_base + run.regions.return_buf.offset +
                    return_bank_offset(run.shape, run.epoch) + tail_word_off;
                while (probed <= count) {
                    const auto* ptr = reinterpret_cast<__gm__ const uint32_t*>(
                        ret_base + uint64_t{ids[probed - 1u]} * row_stride);
                    if (static_cast<uint16_t>(DeviceMemOps::load32(ptr) >> 16u) == kCombineSentinelBF16)
                        return false;
                    ++probed;
                }
            }
            return true;
        }
        if (probed < count) {
            const uint64_t ret_base = run.workspace_base + run.regions.return_buf.offset +
                return_bank_offset(run.shape, run.epoch) + tail_word_off;
            while (probed < count) {
                const auto* ptr = reinterpret_cast<__gm__ const uint32_t*>(
                    ret_base + uint64_t{ids[probed]} * row_stride);
                if (static_cast<uint16_t>(DeviceMemOps::load32(ptr) >> 16u) == kCombineSentinelBF16)
                    return false;
                ++probed;
            }
        }
        return true;
    }

    // Stage 15C / Step B: 2-stage separate or 3-stage in-place pipelined sentinel
    // reduce split into non-blocking launch (MTE2->V->status/output) and deferred
    // commit (V->S check + optional RMSNorm + MTE3), supporting BF16/FP32 output,
    // optional RMSNorm, and TopK <= 10.
    template <typename Out, bool RMS>
    __aicore__ uint32_t reduce_sentinel_launch_impl(uint32_t t, const uint32_t* ids, uint32_t count) {
        if (!ub.ok || ub.q < run.shape.hidden) return kNone;
        const uint32_t nstages = ub.stages;
        const uint32_t stage = slice_index;
        const uint32_t out = ub.inplace ? stage : (sentinel_out_index & 1u);
        if (!ub.inplace) {
            ++sentinel_out_index;
            if (output_used[out]) {
                deep_gemm::wait<PIPE_MTE3, PIPE_V>(PipeEvent<PIPE_MTE3, PIPE_V>{out});
                output_used[out] = false;
            }
        }
        if constexpr (RMS) {
            if (!weight_loaded) {
                auto* weight = reinterpret_cast<__ubuf__ Out*>(static_cast<uintptr_t>(ub.weight));
                copy_gm_to_ub(weight, reinterpret_cast<__gm__ Out*>(run.rms_weight),
                    1, run.shape.hidden, uint64_t{run.shape.hidden} * sizeof(Out));
                fence<PIPE_MTE2, PIPE_V>(4u);
                weight_loaded = true;
            }
        }
        auto* output = reinterpret_cast<__ubuf__ Out*>(static_cast<uintptr_t>(ub.output[out]));
        auto* square = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(ub.square + out * 256u));
        auto* status_buf = reinterpret_cast<__ubuf__ uint16_t*>(uintptr_t{kSentinelStatusOffset});
        if (prefetched[stage]) prefetched[stage] = false;
        else load_input(stage, t, ids, count, 0, run.shape.hidden);
        deep_gemm::wait<PIPE_MTE2, PIPE_V>(PipeEvent<PIPE_MTE2, PIPE_V>{stage});
        auto* input = reinterpret_cast<__ubuf__ bfloat16_t*>(static_cast<uintptr_t>(ub.input[stage]));
        if (run.shape.num_shared_experts && !shared_atomic_y) {
            mega_moe::vf_combine_reduce_sentinel_512b_tail<true, RMS>(
                input, output, count, run.shape.hidden, status_buf, out, square);
        } else {
            mega_moe::vf_combine_reduce_sentinel_512b_tail<false, RMS>(
                input, output, count, run.shape.hidden, status_buf, out, square);
        }
        if (!ub.inplace) {
            deep_gemm::notify<PIPE_V, PIPE_MTE2>(PipeEvent<PIPE_V, PIPE_MTE2>{stage});
            input_used[stage] = true;
        }
        slice_index = (stage + 1u < nstages) ? (stage + 1u) : 0u;
        deep_gemm::notify<PIPE_V, PIPE_S>(PipeEvent<PIPE_V, PIPE_S>{out});
        if constexpr (!RMS) {
            deep_gemm::notify<PIPE_V, PIPE_MTE3>(PipeEvent<PIPE_V, PIPE_MTE3>{out});
        }
        sentinel_v_pending[out] = true;
        return out;
    }

    __aicore__ uint32_t reduce_sentinel_launch(uint32_t t, const uint32_t* ids, uint32_t count) {
        if (!is_fp32 && !has_rms) return reduce_sentinel_launch_impl<bfloat16_t, false>(t, ids, count);
        if (!is_fp32 && has_rms) return reduce_sentinel_launch_impl<bfloat16_t, true>(t, ids, count);
        if (is_fp32 && !has_rms) return reduce_sentinel_launch_impl<float, false>(t, ids, count);
        return reduce_sentinel_launch_impl<float, true>(t, ids, count);
    }

    template <typename Out, bool RMS>
    __aicore__ bool reduce_sentinel_commit_impl(uint32_t t, uint32_t out) {
        if (out >= ub.stages || !sentinel_v_pending[out]) return false;
        deep_gemm::wait<PIPE_V, PIPE_S>(PipeEvent<PIPE_V, PIPE_S>{out});
        asc_sync_data_barrier(DSB_UB);
        __asm__ __volatile__("" ::: "memory");
        const uint16_t sentinel_max =
            reinterpret_cast<volatile __ubuf__ uint16_t*>(uintptr_t{kSentinelStatusOffset})[out];
        if constexpr (!RMS) {
            deep_gemm::wait<PIPE_V, PIPE_MTE3>(PipeEvent<PIPE_V, PIPE_MTE3>{out});
        }
        sentinel_v_pending[out] = false;
        if (sentinel_max == kCombineSentinelBF16) {
            if (ub.inplace) {
                deep_gemm::notify<PIPE_V, PIPE_MTE2>(PipeEvent<PIPE_V, PIPE_MTE2>{out});
                input_used[out] = true;
            }
            return false;
        }
        auto* output = reinterpret_cast<__ubuf__ Out*>(static_cast<uintptr_t>(ub.output[out]));
        if constexpr (RMS) {
            auto* weight = reinterpret_cast<__ubuf__ Out*>(static_cast<uintptr_t>(ub.weight));
            auto* square = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(ub.square + out * 256u));
            rms_norm(output, weight, run.shape.hidden, run.rms_eps, square);
            fence<PIPE_V, PIPE_MTE3>(out);
        }
        if constexpr (!RMS && std::is_same_v<Out, bfloat16_t>) {
            if (shared_atomic_y) {
                if (!atomic_bf16_active) {
                    asc_sync_pipe(PIPE_MTE3);
                    asc_set_atomic_add_bfloat();
                    fence<PIPE_S, PIPE_MTE3>(4u);
                    atomic_bf16_active = true;
                }
                copy_ub_to_gm(reinterpret_cast<__gm__ Out*>(run.output_y) + uint64_t{t} * run.shape.hidden,
                    output, 1, run.shape.hidden, uint64_t{run.shape.hidden} * sizeof(Out),
                    asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM);
                if (ub.inplace) {
                    deep_gemm::notify<PIPE_MTE3, PIPE_MTE2>(PipeEvent<PIPE_MTE3, PIPE_MTE2>{out});
                    mte3_to_mte2_pending[out] = true;
                } else {
                    deep_gemm::notify<PIPE_MTE3, PIPE_V>(PipeEvent<PIPE_MTE3, PIPE_V>{out});
                    output_used[out] = true;
                }
                ++task_index;
                return true;
            }
        }
        copy_ub_to_gm(reinterpret_cast<__gm__ Out*>(run.output_y) + uint64_t{t} * run.shape.hidden,
            output, 1, run.shape.hidden, uint64_t{run.shape.hidden} * sizeof(Out),
            asc_store_l2_cache_mode::NOTALLOC_CLEAN);
        if (ub.inplace) {
            deep_gemm::notify<PIPE_MTE3, PIPE_MTE2>(PipeEvent<PIPE_MTE3, PIPE_MTE2>{out});
            mte3_to_mte2_pending[out] = true;
        } else {
            deep_gemm::notify<PIPE_MTE3, PIPE_V>(PipeEvent<PIPE_MTE3, PIPE_V>{out});
            output_used[out] = true;
        }
        ++task_index;
        return true;
    }

    __aicore__ bool reduce_sentinel_commit(uint32_t t, uint32_t out) {
        if (!is_fp32 && !has_rms) return reduce_sentinel_commit_impl<bfloat16_t, false>(t, out);
        if (!is_fp32 && has_rms) return reduce_sentinel_commit_impl<bfloat16_t, true>(t, out);
        if (is_fp32 && !has_rms) return reduce_sentinel_commit_impl<float, false>(t, out);
        return reduce_sentinel_commit_impl<float, true>(t, out);
    }

    __aicore__ void reset_inactive_bank(uint32_t reduce_id, uint32_t num_reducers) {
        if (!ub.ok || !num_reducers || reduce_id >= num_reducers) return;
        // Write 32B 0xFFFF sentinels to the TAIL (+480..511) of every physically
        // 512B-aligned GM chunk (4x fewer MTE3 transactions than 128B stride).
        constexpr uint32_t kChunkBytes = kCombineReturnRowAlignBytes;
        constexpr uint32_t kTailOffset = kChunkBytes - 32u;
        const uint32_t row_stride = static_cast<uint32_t>(return_row_stride_bytes(run.shape.hidden));
        const uint32_t chunks_per_row = row_stride >> 9u;
        if (!chunks_per_row) return;
        // Called at the start of reduce_sentinel (before any prefetch/reduce),
        // so ub.input[0] is 512B-aligned and completely idle.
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
                                     kChunkBytes, 0u);
                addr += uint64_t{n} << 9u;
                rem -= n;
            }
        }
        if (shared_atomic_y) {
            // Stage 18 (BF16 no-RMS F == 1 only): Skip clearing shared_out inactive
            // bank (unused) and zero this worker's output_y slice instead so both
            // Shared (Send) and Routed (Reduce) can MTE3 atomic-add BF16 directly.
            const uint32_t total_toks = run.shape.num_tokens;
            const uint32_t tok_per = (total_toks + num_reducers - 1u) / num_reducers;
            const uint32_t tok_begin = reduce_id * tok_per;
            const uint32_t tok_end = (tok_begin + tok_per < total_toks) ? (tok_begin + tok_per) : total_toks;
            if (tok_begin < tok_end) {
                fence<PIPE_MTE3, PIPE_V>(4u);
                const uint32_t row_bytes = run.shape.hidden * sizeof(bfloat16_t);
                mega_moe::vf_fill_zero(tmpl_u32, row_bytes);
                fence<PIPE_V, PIPE_MTE3>(4u);
                auto* zero_row = reinterpret_cast<__ubuf__ bfloat16_t*>(static_cast<uintptr_t>(ub.input[0]));
                auto* y_base = reinterpret_cast<__gm__ bfloat16_t*>(run.output_y);
                for (uint32_t t = tok_begin; t < tok_end; ++t) {
                    copy_ub_to_gm(y_base + uint64_t{t} * run.shape.hidden, zero_row,
                                  1, run.shape.hidden, row_bytes,
                                  asc_store_l2_cache_mode::NOTALLOC_CLEAN);
                }
            }
        } else if (run.shape.num_shared_experts && run.regions.shared_out.bytes > 0u) {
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
                                         kChunkBytes, 0u);
                    addr += uint64_t{n} << 9u;
                    rem -= n;
                }
            }
        }
        fence<PIPE_MTE3, PIPE_S>(4u);
    }

    __aicore__ void prefetch(uint32_t stage, uint32_t t, const uint32_t* ids, uint32_t count) {
        load_input(stage, t, ids, count, 0, run.shape.hidden);
        prefetched[stage] = true;
    }

    template <typename Out, bool RMS>
    __aicore__ bool reduce_impl(uint32_t t, const uint32_t* ids, uint32_t count) {
        // Engine owns batch and per-token stop checks for both adapters.
        if (!ub.ok) return false;
        const uint32_t nstages = ub.stages;
        uint32_t stage = slice_index;
        const uint32_t out = ub.inplace ? stage : (task_index & 1u);
        if (!ub.inplace && output_used[out]) {
            deep_gemm::wait<PIPE_MTE3, PIPE_V>(PipeEvent<PIPE_MTE3, PIPE_V>{out});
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
        const uint32_t first_q = ub.q < run.shape.hidden ? ub.q : run.shape.hidden;
        if (prefetched[stage]) prefetched[stage] = false;
        else load_input(stage, t, ids, count, 0, first_q);
        for (uint32_t base = 0; base < run.shape.hidden; base += ub.q) {
            const uint32_t remaining = run.shape.hidden - base;
            const uint32_t q = remaining < ub.q ? remaining : ub.q;
            const bool next = remaining > ub.q;
            const uint32_t next_stage = (stage + 1u < nstages) ? (stage + 1u) : 0u;
            if (next) {
                const uint32_t tail = remaining - ub.q;
                load_input(next_stage, t, ids, count, base + ub.q, tail < ub.q ? tail : ub.q);
            }
            deep_gemm::wait<PIPE_MTE2, PIPE_V>(PipeEvent<PIPE_MTE2, PIPE_V>{stage});
            auto* input = reinterpret_cast<__ubuf__ bfloat16_t*>(static_cast<uintptr_t>(ub.input[stage]));
            mega_moe::vf_combine_reduce<RMS>(input, output + base,
                count + (run.shape.num_shared_experts != 0u), q, square, base == 0u);
            if (!ub.inplace) {
                deep_gemm::notify<PIPE_V, PIPE_MTE2>(PipeEvent<PIPE_V, PIPE_MTE2>{stage});
                input_used[stage] = true;
            }
            stage = next_stage;
            slice_index = stage;
        }
        if constexpr (RMS) rms_norm(output, weight, run.shape.hidden, run.rms_eps, square);
        fence<PIPE_V, PIPE_MTE3>(out);
        copy_ub_to_gm(reinterpret_cast<__gm__ Out*>(run.output_y) + uint64_t{t} * run.shape.hidden,
            output, 1, run.shape.hidden, uint64_t{run.shape.hidden} * sizeof(Out),
            asc_store_l2_cache_mode::NOTALLOC_CLEAN);
        if (ub.inplace) {
            deep_gemm::notify<PIPE_MTE3, PIPE_MTE2>(PipeEvent<PIPE_MTE3, PIPE_MTE2>{out});
            mte3_to_mte2_pending[out] = true;
        } else {
            deep_gemm::notify<PIPE_MTE3, PIPE_V>(PipeEvent<PIPE_MTE3, PIPE_V>{out});
            output_used[out] = true;
        }
        ++task_index;
        return true;
    }

    __aicore__ bool reduce(uint32_t t, const uint32_t* ids, uint32_t count) {
        if (!is_fp32 && !has_rms) return reduce_impl<bfloat16_t, false>(t, ids, count);
        if (!is_fp32 && has_rms) return reduce_impl<bfloat16_t, true>(t, ids, count);
        if (is_fp32 && !has_rms) return reduce_impl<float, false>(t, ids, count);
        return reduce_impl<float, true>(t, ids, count);
    }

    __aicore__ void finish() {
        for (uint32_t i = 0; i < kMaxReduceStages; ++i) {
            // Stop or invalid metadata may leave a prefetched/launched token unused.
            if (sentinel_v_pending[i]) {
                deep_gemm::wait<PIPE_V, PIPE_S>(PipeEvent<PIPE_V, PIPE_S>{i});
                if (!has_rms) {
                    deep_gemm::wait<PIPE_V, PIPE_MTE3>(PipeEvent<PIPE_V, PIPE_MTE3>{i});
                }
                sentinel_v_pending[i] = false;
            }
            if (prefetched[i]) {
                deep_gemm::wait<PIPE_MTE2, PIPE_V>(PipeEvent<PIPE_MTE2, PIPE_V>{i});
                prefetched[i] = false;
            }
            if (input_used[i]) {
                deep_gemm::wait<PIPE_V, PIPE_MTE2>(PipeEvent<PIPE_V, PIPE_MTE2>{i});
                input_used[i] = false;
            }
            if (output_used[i]) {
                deep_gemm::wait<PIPE_MTE3, PIPE_V>(PipeEvent<PIPE_MTE3, PIPE_V>{i});
                output_used[i] = false;
            }
            if (mte3_to_mte2_pending[i]) {
                deep_gemm::wait<PIPE_MTE3, PIPE_MTE2>(PipeEvent<PIPE_MTE3, PIPE_MTE2>{i});
                mte3_to_mte2_pending[i] = false;
            }
        }
        fence<PIPE_MTE2, PIPE_S>(4u);
        fence<PIPE_MTE3, PIPE_S>(4u);
        if (atomic_bf16_active) {
            asc_set_atomic_none();
            fence<PIPE_S, PIPE_MTE3>(4u);
            atomic_bf16_active = false;
        }
        slice_index = 0u;
        sentinel_out_index = 0u;
    }
};
}  // namespace deep_gemm::megamoe_pooled::combine
