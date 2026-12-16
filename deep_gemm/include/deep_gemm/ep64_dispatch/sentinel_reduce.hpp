#pragma once

// Sentinel 最终规约在全部 route 就绪后，以两份单行输入重叠 MTE2 和 Vector。
// FP32 转换区、累加区和 BF16 输出区各自独立；调用方负责先退休之前的 UB 使用者。
#include <deep_gemm/ascend.hpp>
#include <deep_gemm/ep64_dispatch/phase_trace.hpp>

namespace deep_gemm::ep64_dispatch {

constexpr uint32_t kSentinelInputStages = 2;
constexpr PipeEvent<PIPE_MTE2, PIPE_V> kSentinelInputFull{5}, kSentinelProbeFull{7};
constexpr PipeEvent<PIPE_V, PIPE_MTE2> kSentinelInputEmpty{5};
constexpr PipeEvent<PIPE_V, PIPE_MTE3> kSentinelOutputFull{5};
constexpr PipeEvent<PIPE_MTE3, PIPE_V> kSentinelOutputEmpty{5};
static_assert(kSentinelInputFull.base + kSentinelInputStages <= kSentinelProbeFull.base);
static_assert(kSentinelProbeFull.base < kNumPipeEvents);

template <uint32_t kHidden>
struct SentinelReduceBuffers {
    static_assert(kHidden % (sizeof(vector_bfloat16_t) / sizeof(bfloat16_t)) == 0);
    static constexpr ub_ptr<bfloat16_t> input{1, kHidden};
    static constexpr ub_ptr<float> converted{1, kHidden, input.offset(kSentinelInputStages)};
    static constexpr ub_ptr<float> sum{1, kHidden, converted.offset(1)};
    static constexpr ub_ptr<bfloat16_t> output{1, kHidden, sum.offset(1)};
    static constexpr uint32_t end = output.offset(1);
};

template <uint32_t kHidden>
__simd_vf__ inline void vf_sentinel_zero_sum(__ubuf__ float* sum) {
    constexpr uint32_t kLanes = sizeof(vector_float) / sizeof(float);
    const auto mask = asc_create_mask_b32(PAT_ALL);
    vector_float zero;
    asc_duplicate_scalar(zero, 0.0f);
    for (uint32_t channel = 0; channel < kHidden; channel += kLanes)
        asc_storealign(sum + channel, zero, mask);
}

template <uint32_t kHidden>
__simd_vf__ inline void vf_sentinel_cast_route(__ubuf__ bfloat16_t* input, __ubuf__ float* converted) {
    constexpr uint32_t kLanes = sizeof(vector_bfloat16_t) / sizeof(bfloat16_t);
    const auto mask = asc_create_mask_b32(PAT_ALL);
    vector_bfloat16_t zero;
    asc_duplicate_scalar(zero, 0);
    for (uint32_t channel = 0; channel < kHidden; channel += kLanes) {
        vector_bfloat16_t value;
        vector_float low, high;
        asc_loadalign_postupdate(value, input, kLanes);
        // 与既有 VF 相同，BF16 位模式补低 16 位零，精确扩展成 FP32。
        asc_intlv(reinterpret_cast<vector_bfloat16_t&>(low), reinterpret_cast<vector_bfloat16_t&>(high), zero, value);
        asc_storealign_postupdate(converted, low, kLanes / 2, mask);
        asc_storealign_postupdate(converted, high, kLanes / 2, mask);
    }
}

template <uint32_t kHidden>
__simd_vf__ inline void vf_sentinel_accumulate(__ubuf__ float* converted, __ubuf__ float* sum) {
    constexpr uint32_t kLanes = sizeof(vector_float) / sizeof(float);
    const auto mask = asc_create_mask_b32(PAT_ALL);
    for (uint32_t channel = 0; channel < kHidden; channel += kLanes) {
        vector_float value, partial;
        asc_loadalign(value, converted + channel);
        asc_loadalign(partial, sum + channel);
        asc_add(partial, partial, value, mask);
        asc_storealign(sum + channel, partial, mask);
    }
}

template <uint32_t kHidden>
__simd_vf__ inline void vf_sentinel_cast_output(__ubuf__ float* sum, __ubuf__ bfloat16_t* output) {
    constexpr uint32_t kLanes = sizeof(vector_float) / sizeof(float);
    const auto mask = asc_create_mask_b32(PAT_ALL);
    for (uint32_t channel = 0; channel < kHidden; channel += kLanes) {
        vector_float value;
        vector_bfloat16_t rounded;
        asc_loadalign(value, sum + channel);
        asc_float2bfloat16_rn(rounded, value, mask, ASC_POSITION_EVEN);
        asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(output + channel), reinterpret_cast<vector_float&>(rounded), mask);
    }
}

__aicore__ inline void init_sentinel_reduce_buffers() {
    notify<PIPE_V, PIPE_MTE2, kSentinelInputStages>(kSentinelInputEmpty);
    notify<PIPE_MTE3, PIPE_V>(kSentinelOutputEmpty);
}

__aicore__ inline void finish_sentinel_reduce_buffers() {
    // 也收集零 token 或只有一条输入时未使用的初始 credit。
    wait<PIPE_V, PIPE_MTE2, kSentinelInputStages>(kSentinelInputEmpty);
    wait<PIPE_MTE3, PIPE_V>(kSentinelOutputEmpty);
}

// 隔离诊断分支：只在启用 phase trace 时取样，确认 NaN 是否先于转换进入输入 UB。
// 四个样本分别位于每个 512B packet 的四段 128B 起点；flags 保留末两个 BF16。
template <uint32_t kHidden, bool kTrace>
__aicore__ inline void trace_sentinel_input(__ubuf__ bfloat16_t* input, __gm__ bfloat16_t* source,
                                            uint32_t token, uint32_t route, PhaseTrace<kTrace>& trace) {
    if constexpr (kTrace) {
        constexpr PipeEvent<PIPE_MTE2, PIPE_S> kInputScalarFull{7};
        notify<PIPE_MTE2, PIPE_S>(kInputScalarFull);
        wait<PIPE_MTE2, PIPE_S>(kInputScalarFull);
        const auto local = reinterpret_cast<__ubuf__ volatile const uint32_t*>(input);
        const auto global = reinterpret_cast<__gm__ uint32_t*>(source);
        uint32_t bad_packets = 0, bad_samples = 0;
        const uint64_t begin = trace.now();
        for (uint32_t packet = 0; packet < kHidden * sizeof(bfloat16_t) / 512; ++packet) {
            uint64_t samples = 0;
            uint32_t missing = 0;
            for (uint32_t segment = 0; segment < 4; ++segment) {
                const uint16_t bits = local[packet * 128 + segment * 32] & 0xffffu;
                samples |= uint64_t{bits} << (segment * 16);
                missing += (bits & 0x7f80u) == 0x7f80u and (bits & 0x007fu) != 0;
            }
            if (missing == 0) continue;
            bad_samples += missing;
            if (++bad_packets > 4) continue;
            const uint64_t identity = (uint64_t{route} << 32) | packet;
            const uint32_t tail = local[packet * 128 + 127];
            trace.end(PhaseEvent::SentinelInputUB, begin, token, identity, samples, tail);
            uint64_t later_samples = 0;
            for (uint32_t segment = 0; segment < 4; ++segment) {
                const uint16_t bits = asc_load_dev(global + packet * 128 + segment * 32) & 0xffffu;
                later_samples |= uint64_t{bits} << (segment * 16);
            }
            trace.end(PhaseEvent::SentinelInputGM, begin, token, identity, later_samples,
                      asc_load_dev(global + packet * 128 + 127));
        }
        trace.end(PhaseEvent::SentinelInputCheck, begin, token, route, bad_packets, bad_samples);
    }
}

template <uint32_t kHidden, bool kTrace>
__aicore__ inline void sentinel_reduce_token(__gm__ bfloat16_t* const* rows, uint32_t num_inputs,
                                              __gm__ bfloat16_t* output, uint32_t token, PhaseTrace<kTrace>& trace) {
    using UB = SentinelReduceBuffers<kHidden>;
    // 与 TileXR 的单输出区方式一致，先退休上一 token 的输出读取。
    wait<PIPE_MTE3, PIPE_V>(kSentinelOutputEmpty);
    vf_sentinel_zero_sum<kHidden>(UB::sum.ptr());
    asc_sync_pipe(PIPE_V);
    const auto load = [&](uint32_t route) __aicore__ {
        const uint32_t stage = route % kSentinelInputStages;
        const uint64_t begin = trace.now();
        wait<PIPE_V, PIPE_MTE2>(kSentinelInputEmpty, stage);
        copy_gm_to_ub(UB::input[stage], rows[route], kHidden * sizeof(bfloat16_t), asc_load_l2_cache_mode::NOTALLOC_DROP);
        notify<PIPE_MTE2, PIPE_V>(kSentinelInputFull, stage);
        trace.end(PhaseEvent::ReduceRouteLoad, begin, token, route, stage);
    };
    for (uint32_t route = 0; route < kSentinelInputStages and route < num_inputs; ++route)
        load(route);
    for (uint32_t route = 0; route < num_inputs; ++route) {
        const uint32_t stage = route % kSentinelInputStages;
        const uint64_t begin = trace.now();
        wait<PIPE_MTE2, PIPE_V>(kSentinelInputFull, stage);
        trace_sentinel_input<kHidden>(UB::input[stage].ptr(), rows[route], token, route, trace);
        vf_sentinel_cast_route<kHidden>(UB::input[stage].ptr(), UB::converted.ptr());
        asc_sync_pipe(PIPE_V);
        vf_sentinel_accumulate<kHidden>(UB::converted.ptr(), UB::sum.ptr());
        asc_sync_pipe(PIPE_V);
        notify<PIPE_V, PIPE_MTE2>(kSentinelInputEmpty, stage);
        trace.end(PhaseEvent::ReduceRouteAccumulate, begin, token, route, stage);
        if (route + kSentinelInputStages < num_inputs)
            load(route + kSentinelInputStages);
    }
    vf_sentinel_cast_output<kHidden>(UB::sum.ptr(), UB::output.ptr());
    notify<PIPE_V, PIPE_MTE3>(kSentinelOutputFull);
    wait<PIPE_V, PIPE_MTE3>(kSentinelOutputFull);
    copy_ub_to_gm(output, UB::output, 1, kHidden, kHidden * sizeof(bfloat16_t), asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM);
    notify<PIPE_MTE3, PIPE_V>(kSentinelOutputEmpty);
}

} // namespace deep_gemm::ep64_dispatch
