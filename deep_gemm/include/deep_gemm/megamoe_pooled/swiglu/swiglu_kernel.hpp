#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// MegaMoE v2 ④ SwiGLU Ascend A5 device tile kernel (UB 2-stage MTE2/V/MTE3 pipeline).
// Uses pure Vector SIMD (asc_gather + asc_select) to extract Row.alpha overlapped with
// GU Tile 0 load, and runs cross-row software-pipelined vf_swiglu_quant_pipelined
// (bit-exact with V0 vf_swiglu_quant FP8 + UE8M0 semantics).

#include <cstdint>

#include <deep_gemm/megamoe_pooled/common.hpp>
#include <deep_gemm/megamoe_pooled/swiglu/swiglu_scheduler.hpp>

#ifdef __CCE__
#include <deep_gemm/ascend.hpp>
#include <deep_gemm/simd/mega_moe.hpp>
#endif

namespace deep_gemm::megamoe_pooled::swiglu {

#ifdef __CCE__

// Pure Vector SIMD extraction of Row[s, 0..valid-1].alpha from packed 20 B RowDesc AoS in UB.
// Each 5 vectors (5 * 64 uint32 = 320 uint32) hold exactly 64 RowDesc records;
// lane_idx = (5 * arange + 4) & 63 indexes the exact alpha lane inside every one of v0..v4,
// and vec_id = (5 * arange + 4) >> 6 selects which of v0..v4 supplies each output lane.
// Runs entirely on PIPE_V (zero PIPE_S scalar loop, zero DSB_UB).
__simd_vf__ inline void vf_extract_row_alpha(
    __ubuf__ uint32_t* row_u32, __ubuf__ uint32_t* alpha_u32, uint32_t valid
) {
    const auto mask_all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t arange_i32;
    asc_arange(arange_i32, 0);
    auto& arange_u32 = reinterpret_cast<vector_uint32_t&>(arange_i32);

    // pos = 5 * arange + 4 = (arange << 2) + arange + 4
    vector_uint32_t pos, shifted, mask63;
    asc_shiftleft_scalar(shifted, arange_u32, 2, mask_all);
    asc_add(pos, shifted, arange_u32, mask_all);
    asc_add_scalar(pos, pos, 4u, mask_all);

    asc_duplicate_scalar(mask63, 63u);
    vector_uint32_t lane_idx, vec_id;
    asc_and(lane_idx, pos, mask63, mask_all);
    asc_shiftright_scalar(vec_id, pos, 6, mask_all);

    vector_bool m1, m2, m3, m4;
    asc_eq_scalar(m1, vec_id, 1u, mask_all);
    asc_eq_scalar(m2, vec_id, 2u, mask_all);
    asc_eq_scalar(m3, vec_id, 3u, mask_all);
    asc_eq_scalar(m4, vec_id, 4u, mask_all);

    const uint32_t num_vecs = (valid + 63u) / 64u;
    for (uint32_t h = 0u; h < num_vecs; ++h) {
        auto* const src = row_u32 + h * 320u;
        vector_uint32_t v0, v1, v2, v3, v4;
        vector_uint32_t g0, g1, g2, g3, g4, out;
        asc_loadalign(v0, src + 0u);
        asc_loadalign(v1, src + 64u);
        asc_loadalign(v2, src + 128u);
        asc_loadalign(v3, src + 192u);
        asc_loadalign(v4, src + 256u);

        asc_gather(g0, v0, lane_idx);
        asc_gather(g1, v1, lane_idx);
        asc_gather(g2, v2, lane_idx);
        asc_gather(g3, v3, lane_idx);
        asc_gather(g4, v4, lane_idx);

        asc_select(out, g1, g0, m1);
        asc_select(out, g2, out, m2);
        asc_select(out, g3, out, m3);
        asc_select(out, g4, out, m4);

        asc_storealign(alpha_u32 + h * 64u, out, mask_all);
    }
}

__aicore__ inline uint32_t float_to_u32_bits(float v) {
    union { float f; uint32_t u; } x;
    x.f = v;
    return x.u;
}

__aicore__ inline bfloat16_t u16_bits_to_bf16(uint16_t bits) {
    union { uint16_t u; bfloat16_t b; } x;
    x.u = bits;
    return x.b;
}

// Cross-row software-pipelined V0 SwiGLU + MXFP8 quantization VF (bit-exact with vf_swiglu_quant).
// Key Ascend A5 (dav-3510) microarchitectural optimizations:
//   1. Quartet-interleaved row layout via asc_loadalign_deintlv + asc_bfloat162float/_v2:
//      lane k of vector q in {0..3} holds column 4*k + q, so each 8-lane datablock spans
//      exactly one 32-element MXFP8 group across all 4 vectors.
//   2. Single-instruction datablock group-max + 8-way vectorized UE8M0 scale math:
//      replaces 8x single-lane VCMAX + 32x scalar-lane scale ops + 8x VDUP/VDUP_MERGE +
//      8x 1-byte VSTS with 1x asc_reduce_max_datablock + 5x vector ops + 1x asc_gather +
//      2x asc_pack_to_low + 1x 4-lane asc_scatter (~62% fewer quant vector ops).
//   3. 4-way FP8 conversion + single 256 B full-vector X2 store:
//      asc_float2e4m3_rn_sat{,_v2,_v3,_v4} + tree asc_or + 1x asc_storealign (replaces 4x pack_quarter).
//   4. Cross-row pipelining: overlaps Row m SwiGLU (VEXPDIF / VDIV on SFU) with Row m-1
//      quantization to hide ~15-cycle SFU latency while staying <= 24 vector registers (zero spill).
//   5. BF16 pre-widen clamp (when activation_clamp is exact in BF16, e.g. 7.0f):
//      cuts 12 FP32 clamps to 6 BF16 clamps.
template <bool kApplyRouteWeight, uint32_t STORE_BLOCK_M, bool kExactBf16Clamp = true>
__simd_vf__ inline void vf_swiglu_quant_pipelined(
    __ubuf__ bfloat16_t* input, __ubuf__ float8_e4m3_t* output,
    __ubuf__ int16_t* output_sf, __ubuf__ float* route_weights,
    uint32_t valid_m, float activation_clamp,
    bfloat16_t clamp_pos_bf16, bfloat16_t clamp_neg_bf16
) {
    if (valid_m == 0u) return;
    constexpr uint32_t kNumQuartets = 4u;
    static_assert(STORE_BLOCK_M > 0u && kBlockN == 512u && kMxSfDivisor == 64u);

    const vector_bool mask_b8 = asc_create_mask_b8(PAT_ALL);
    const vector_bool mask_b16 = asc_create_mask_b16(PAT_ALL);
    const vector_bool mask_b32 = asc_create_mask_b32(PAT_ALL);
    const vector_bool sf_store_mask = asc_create_mask_b16(PAT_VL4);

    vector_float zero_f;
    asc_duplicate_scalar(zero_f, 0.0f);
    vector_uint32_t exponent_mask, inv_scale_bias;
    asc_duplicate_scalar(exponent_mask, 0x7f800000u);
    asc_duplicate_scalar(inv_scale_bias, 0x7f000000u);  // (2 * 127) << 23

    // group_idx[k] = k >> 3 maps each lane k in [0, 64) to its MX32 group g in [0, 8).
    vector_int32_t arange_i32;
    asc_arange(arange_i32, 0);
    vector_uint32_t group_idx;
    asc_shiftright_scalar(group_idx, reinterpret_cast<vector_uint32_t&>(arange_i32), 3, mask_b32);

    // sf_store_idx[p] = p * STORE_BLOCK_M for p in [0, 4) (uint16 element offsets into ub_sf).
    vector_int16_t arange_i16;
    asc_arange(arange_i16, static_cast<int16_t>(0));
    vector_uint16_t sf_store_idx;
    asc_mul_scalar(sf_store_idx, reinterpret_cast<vector_uint16_t&>(arange_i16),
                   static_cast<uint16_t>(STORE_BLOCK_M), mask_b16);

    auto* const out_base = reinterpret_cast<__ubuf__ uint8_t*>(output);
    auto* const out_sf_u16 = reinterpret_cast<__ubuf__ uint16_t*>(output_sf);

    // Prologue: compute Row 0 SwiGLU into prev[0..3] (quartet layout: prev[q][k] = col 4*k + q).
    vector_float prev[kNumQuartets];
    {
        auto* const gate_ptr = input;
        auto* const up_ptr = gate_ptr + (kBlockN / 2u);
        vector_float rw;
        if constexpr (kApplyRouteWeight) {
            asc_loadalign_brc_postupdate(rw, route_weights, 1);
        }
        vector_bfloat16_t g_even, g_odd, u_even, u_odd;
        asc_loadalign_deintlv(g_even, g_odd, gate_ptr);
        asc_loadalign_deintlv(u_even, u_odd, up_ptr);
        if constexpr (kExactBf16Clamp) {
            g_even = asc_min_scalar(g_even, clamp_pos_bf16, mask_b16);
            g_odd  = asc_min_scalar(g_odd,  clamp_pos_bf16, mask_b16);
            u_even = asc_min_scalar(u_even, clamp_pos_bf16, mask_b16);
            u_odd  = asc_min_scalar(u_odd,  clamp_pos_bf16, mask_b16);
            u_even = asc_max_scalar(u_even, clamp_neg_bf16, mask_b16);
            u_odd  = asc_max_scalar(u_odd,  clamp_neg_bf16, mask_b16);
        }
        vector_float gate[kNumQuartets], up[kNumQuartets];
        asc_bfloat162float(gate[0], g_even, mask_b16);
        asc_bfloat162float(gate[1], g_odd,  mask_b16);
        asc_bfloat162float_v2(gate[2], g_even, mask_b16);
        asc_bfloat162float_v2(gate[3], g_odd,  mask_b16);
        asc_bfloat162float(up[0], u_even, mask_b16);
        asc_bfloat162float(up[1], u_odd,  mask_b16);
        asc_bfloat162float_v2(up[2], u_even, mask_b16);
        asc_bfloat162float_v2(up[3], u_odd,  mask_b16);
        if constexpr (!kExactBf16Clamp) {
            #pragma unroll
            for (uint32_t q = 0u; q < kNumQuartets; ++q) {
                asc_min_scalar(gate[q], gate[q], activation_clamp, mask_b32);
                asc_min_scalar(up[q], up[q], activation_clamp, mask_b32);
                asc_max_scalar(up[q], up[q], -activation_clamp, mask_b32);
            }
        }
        #pragma unroll
        for (uint32_t q = 0u; q < kNumQuartets; ++q) {
            asc_exp_sub(prev[q], zero_f, gate[q], mask_b32);
        }
        #pragma unroll
        for (uint32_t q = 0u; q < kNumQuartets; ++q) {
            asc_add_scalar(prev[q], prev[q], 1.0f, mask_b32);
        }
        #pragma unroll
        for (uint32_t q = 0u; q < kNumQuartets; ++q) {
            asc_div(prev[q], gate[q], prev[q], mask_b32);
        }
        #pragma unroll
        for (uint32_t q = 0u; q < kNumQuartets; ++q) {
            asc_mul(prev[q], prev[q], up[q], mask_b32);
        }
        if constexpr (kApplyRouteWeight) {
            #pragma unroll
            for (uint32_t q = 0u; q < kNumQuartets; ++q) {
                asc_mul(prev[q], prev[q], rw, mask_b32);
            }
        }
    }

    // Steady state: overlap Row m SwiGLU (VEXPDIF / VDIV) with Row (m - 1) quartet MXFP8 quant.
    for (uint32_t m = 1u; m < valid_m; ++m) {
        const uint32_t pm = m - 1u;
        auto* const gate_ptr = input + m * kBlockN;
        auto* const up_ptr = gate_ptr + (kBlockN / 2u);
        auto* const out_row = out_base + pm * (kBlockN / 2u);
        vector_float rw;
        if constexpr (kApplyRouteWeight) {
            asc_loadalign_brc_postupdate(rw, route_weights, 1);
        }

        vector_bfloat16_t g_even, g_odd, u_even, u_odd;
        vector_float gate[kNumQuartets], up[kNumQuartets], cur[kNumQuartets];
        vector_uint32_t a0, a1, a2, a3, sf_exp;
        vector_float sf_inv;

        // Phase 1: Load Row m gate/up + widen gate + launch VEXPDIF early,
        //          interleaved with Row m-1 VABS + 4-way max + VCGMAX.
        asc_loadalign_deintlv(g_even, g_odd, gate_ptr);
        asc_loadalign_deintlv(u_even, u_odd, up_ptr);
        asc_abs(reinterpret_cast<vector_float&>(a0), prev[0], mask_b32);
        asc_abs(reinterpret_cast<vector_float&>(a1), prev[1], mask_b32);
        asc_abs(reinterpret_cast<vector_float&>(a2), prev[2], mask_b32);
        asc_abs(reinterpret_cast<vector_float&>(a3), prev[3], mask_b32);
        if constexpr (kExactBf16Clamp) {
            g_even = asc_min_scalar(g_even, clamp_pos_bf16, mask_b16);
            g_odd  = asc_min_scalar(g_odd,  clamp_pos_bf16, mask_b16);
        }
        asc_max(a0, a0, a1, mask_b32);
        asc_max(a2, a2, a3, mask_b32);
        asc_bfloat162float(gate[0], g_even, mask_b16);
        asc_bfloat162float(gate[1], g_odd,  mask_b16);
        asc_bfloat162float_v2(gate[2], g_even, mask_b16);
        asc_bfloat162float_v2(gate[3], g_odd,  mask_b16);
        asc_max(a0, a0, a2, mask_b32);
        if constexpr (!kExactBf16Clamp) {
            #pragma unroll
            for (uint32_t q = 0u; q < kNumQuartets; ++q) {
                asc_min_scalar(gate[q], gate[q], activation_clamp, mask_b32);
            }
        }
        #pragma unroll
        for (uint32_t q = 0u; q < kNumQuartets; ++q) {
            asc_exp_sub(cur[q], zero_f, gate[q], mask_b32);
        }
        asc_reduce_max_datablock(sf_exp, a0, mask_b32);

        // Phase 2 (VEXPDIF shadow): Row m up clamp/widen + Row m-1 8-group scale math & SF2 scatter.
        if constexpr (kExactBf16Clamp) {
            u_even = asc_min_scalar(u_even, clamp_pos_bf16, mask_b16);
            u_odd  = asc_min_scalar(u_odd,  clamp_pos_bf16, mask_b16);
            u_even = asc_max_scalar(u_even, clamp_neg_bf16, mask_b16);
            u_odd  = asc_max_scalar(u_odd,  clamp_neg_bf16, mask_b16);
        }
        asc_max_scalar(sf_exp, sf_exp, 0x38d1b717u, mask_b32);
        asc_bfloat162float(up[0], u_even, mask_b16);
        asc_bfloat162float(up[1], u_odd,  mask_b16);
        asc_add_scalar(sf_exp, sf_exp, 0xfc1fffffu, mask_b32);
        asc_bfloat162float_v2(up[2], u_even, mask_b16);
        asc_bfloat162float_v2(up[3], u_odd,  mask_b16);
        asc_and(sf_exp, sf_exp, exponent_mask, mask_b32);
        if constexpr (!kExactBf16Clamp) {
            #pragma unroll
            for (uint32_t q = 0u; q < kNumQuartets; ++q) {
                asc_min_scalar(up[q], up[q], activation_clamp, mask_b32);
                asc_max_scalar(up[q], up[q], -activation_clamp, mask_b32);
            }
        }
        asc_sub(reinterpret_cast<vector_uint32_t&>(sf_inv), inv_scale_bias, sf_exp, mask_b32);
        asc_shiftright_scalar(sf_exp, sf_exp, 23, mask_b32);
        #pragma unroll
        for (uint32_t q = 0u; q < kNumQuartets; ++q) {
            asc_add_scalar(cur[q], cur[q], 1.0f, mask_b32);
        }
        asc_gather(reinterpret_cast<vector_uint32_t&>(sf_inv),
                   reinterpret_cast<vector_uint32_t&>(sf_inv), group_idx);
        vector_uint16_t sf_u16;
        vector_uint8_t sf_bytes;
        asc_pack_to_low(sf_u16, sf_exp);
        asc_pack_to_low(sf_bytes, sf_u16);
        asc_scatter(out_sf_u16 + pm, reinterpret_cast<vector_uint16_t&>(sf_bytes),
                    sf_store_idx, sf_store_mask);

        // Phase 3 (VDIV shadow): launch Row m VDIV early, then Row m-1 scale + FP8 convert + 256 B store.
        #pragma unroll
        for (uint32_t q = 0u; q < kNumQuartets; ++q) {
            asc_div(cur[q], gate[q], cur[q], mask_b32);
        }
        #pragma unroll
        for (uint32_t q = 0u; q < kNumQuartets; ++q) {
            asc_mul(prev[q], prev[q], sf_inv, mask_b32);
        }
        vector_fp8_e4m3fn_t fp8[kNumQuartets];
        asc_float2e4m3_rn_sat(fp8[0], prev[0], mask_b8);
        asc_float2e4m3_rn_sat_v2(fp8[1], prev[1], mask_b8);
        asc_float2e4m3_rn_sat_v3(fp8[2], prev[2], mask_b8);
        asc_float2e4m3_rn_sat_v4(fp8[3], prev[3], mask_b8);
        vector_uint8_t packed01, packed23, packed;
        asc_or(packed01, reinterpret_cast<vector_uint8_t&>(fp8[0]),
               reinterpret_cast<vector_uint8_t&>(fp8[1]), mask_b8);
        asc_or(packed23, reinterpret_cast<vector_uint8_t&>(fp8[2]),
               reinterpret_cast<vector_uint8_t&>(fp8[3]), mask_b8);
        asc_or(packed, packed01, packed23, mask_b8);
        asc_storealign(out_row, packed, mask_b8);

        // Phase 4: finish Row m VMUL(up) / VMUL(rw) into prev[0..3].
        #pragma unroll
        for (uint32_t q = 0u; q < kNumQuartets; ++q) {
            asc_mul(cur[q], cur[q], up[q], mask_b32);
        }
        #pragma unroll
        for (uint32_t q = 0u; q < kNumQuartets; ++q) {
            if constexpr (kApplyRouteWeight) {
                asc_mul(prev[q], cur[q], rw, mask_b32);
            } else {
                prev[q] = cur[q];
            }
        }
    }

    // Epilogue: quantize final row (valid_m - 1).
    {
        const uint32_t last = valid_m - 1u;
        auto* const out_last = out_base + last * (kBlockN / 2u);
        vector_uint32_t a0, a1, a2, a3, sf_exp;
        vector_float sf_inv;
        asc_abs(reinterpret_cast<vector_float&>(a0), prev[0], mask_b32);
        asc_abs(reinterpret_cast<vector_float&>(a1), prev[1], mask_b32);
        asc_abs(reinterpret_cast<vector_float&>(a2), prev[2], mask_b32);
        asc_abs(reinterpret_cast<vector_float&>(a3), prev[3], mask_b32);
        asc_max(a0, a0, a1, mask_b32);
        asc_max(a2, a2, a3, mask_b32);
        asc_max(a0, a0, a2, mask_b32);
        asc_reduce_max_datablock(sf_exp, a0, mask_b32);
        asc_max_scalar(sf_exp, sf_exp, 0x38d1b717u, mask_b32);
        asc_add_scalar(sf_exp, sf_exp, 0xfc1fffffu, mask_b32);
        asc_and(sf_exp, sf_exp, exponent_mask, mask_b32);
        asc_sub(reinterpret_cast<vector_uint32_t&>(sf_inv), inv_scale_bias, sf_exp, mask_b32);
        asc_shiftright_scalar(sf_exp, sf_exp, 23, mask_b32);
        asc_gather(reinterpret_cast<vector_uint32_t&>(sf_inv),
                   reinterpret_cast<vector_uint32_t&>(sf_inv), group_idx);
        vector_uint16_t sf_u16;
        vector_uint8_t sf_bytes;
        asc_pack_to_low(sf_u16, sf_exp);
        asc_pack_to_low(sf_bytes, sf_u16);
        asc_scatter(out_sf_u16 + last, reinterpret_cast<vector_uint16_t&>(sf_bytes),
                    sf_store_idx, sf_store_mask);
        #pragma unroll
        for (uint32_t q = 0u; q < kNumQuartets; ++q) {
            asc_mul(prev[q], prev[q], sf_inv, mask_b32);
        }
        vector_fp8_e4m3fn_t fp8[kNumQuartets];
        asc_float2e4m3_rn_sat(fp8[0], prev[0], mask_b8);
        asc_float2e4m3_rn_sat_v2(fp8[1], prev[1], mask_b8);
        asc_float2e4m3_rn_sat_v3(fp8[2], prev[2], mask_b8);
        asc_float2e4m3_rn_sat_v4(fp8[3], prev[3], mask_b8);
        vector_uint8_t packed01, packed23, packed;
        asc_or(packed01, reinterpret_cast<vector_uint8_t&>(fp8[0]),
               reinterpret_cast<vector_uint8_t&>(fp8[1]), mask_b8);
        asc_or(packed23, reinterpret_cast<vector_uint8_t&>(fp8[2]),
               reinterpret_cast<vector_uint8_t&>(fp8[3]), mask_b8);
        asc_or(packed, packed01, packed23, mask_b8);
        asc_storealign(out_last, packed, mask_b8);
    }
}

// TileXR gsw-ideal paired-row pipeline. A final odd row uses its own
// quantization path so no input or scale is accessed past valid_m.
template <bool kApplyRouteWeight, uint32_t STORE_BLOCK_M, bool kExactBf16Clamp = true>
__simd_vf__ inline void vf_swiglu_quant_pipelined_n256(
    __ubuf__ bfloat16_t* input, __ubuf__ float8_e4m3_t* output,
    __ubuf__ int16_t* output_sf, __ubuf__ float* route_weights,
    uint32_t valid_m, float activation_clamp,
    bfloat16_t clamp_pos_bf16, bfloat16_t clamp_neg_bf16
) {
    if (valid_m == 0u) return;
    static_assert(STORE_BLOCK_M > 0u && kBlockN == 256u && kMxSfDivisor == 64u);
    constexpr uint32_t kNumQuartets = 4u;
    const vector_bool mask_b8 = asc_create_mask_b8(PAT_ALL);
    const vector_bool mask_b16 = asc_create_mask_b16(PAT_ALL);
    const vector_bool mask_b32 = asc_create_mask_b32(PAT_ALL);
    const vector_bool low32_mask_b32 = asc_create_mask_b32(PAT_VL32);
    const vector_bool sf_store_mask = asc_create_mask_b16(PAT_VL4);

    vector_float zero_f;
    asc_duplicate_scalar(zero_f, 0.0f);
    vector_uint32_t exponent_mask, inv_scale_bias;
    asc_duplicate_scalar(exponent_mask, 0x7f800000u);
    asc_duplicate_scalar(inv_scale_bias, 0x7f000000u);

    vector_int32_t arange_i32;
    asc_arange(arange_i32, 0);
    vector_uint32_t group_idx;
    asc_shiftright_scalar(group_idx, reinterpret_cast<vector_uint32_t&>(arange_i32), 3, mask_b32);

    // sf_store_idx[0..3] = {0, STORE_BLOCK_M, 1, STORE_BLOCK_M + 1}
    vector_int16_t arange_i16;
    asc_arange(arange_i16, static_cast<int16_t>(0));
    auto& arange_u16 = reinterpret_cast<vector_uint16_t&>(arange_i16);
    vector_uint16_t one_u16, pair_u16, row_u16, sf_store_idx;
    asc_duplicate_scalar(one_u16, static_cast<uint16_t>(1u));
    asc_and(pair_u16, arange_u16, one_u16, mask_b16);
    asc_mul_scalar(pair_u16, pair_u16, static_cast<uint16_t>(STORE_BLOCK_M), mask_b16);
    asc_shiftright_scalar(row_u16, arange_u16, 1, mask_b16);
    asc_add(sf_store_idx, pair_u16, row_u16, mask_b16);

    auto* const out_base = reinterpret_cast<__ubuf__ uint8_t*>(output);
    auto* const out_sf_u16 = reinterpret_cast<__ubuf__ uint16_t*>(output_sf);
    const uint32_t num_pairs = valid_m / 2u;

    if (num_pairs > 0u) {
        vector_float prev[kNumQuartets];
        // Prologue: Row pair (0, 1)
        {
            vector_float rw;
            if constexpr (kApplyRouteWeight) {
                vector_float rw0, rw1;
                asc_loadalign_brc_postupdate(rw0, route_weights, 1);
                asc_loadalign_brc_postupdate(rw1, route_weights, 1);
                asc_select(rw, rw0, rw1, low32_mask_b32);
            }
            vector_bfloat16_t g0, g1, u0, u1, g_even, g_odd, u_even, u_odd;
            asc_loadalign(g0, input);
            asc_loadalign(u0, input + 128u);
            asc_loadalign(g1, input + 256u);
            asc_loadalign(u1, input + 384u);
            asc_deintlv(g_even, g_odd, g0, g1);
            asc_deintlv(u_even, u_odd, u0, u1);
            if constexpr (kExactBf16Clamp) {
                g_even = asc_min_scalar(g_even, clamp_pos_bf16, mask_b16);
                g_odd  = asc_min_scalar(g_odd,  clamp_pos_bf16, mask_b16);
                u_even = asc_min_scalar(u_even, clamp_pos_bf16, mask_b16);
                u_odd  = asc_min_scalar(u_odd,  clamp_pos_bf16, mask_b16);
                u_even = asc_max_scalar(u_even, clamp_neg_bf16, mask_b16);
                u_odd  = asc_max_scalar(u_odd,  clamp_neg_bf16, mask_b16);
            }
            vector_float gate[kNumQuartets], up[kNumQuartets];
            asc_bfloat162float(gate[0], g_even, mask_b16);
            asc_bfloat162float(gate[1], g_odd,  mask_b16);
            asc_bfloat162float_v2(gate[2], g_even, mask_b16);
            asc_bfloat162float_v2(gate[3], g_odd,  mask_b16);
            asc_bfloat162float(up[0], u_even, mask_b16);
            asc_bfloat162float(up[1], u_odd,  mask_b16);
            asc_bfloat162float_v2(up[2], u_even, mask_b16);
            asc_bfloat162float_v2(up[3], u_odd,  mask_b16);
            if constexpr (!kExactBf16Clamp) {
                #pragma unroll
                for (uint32_t q = 0u; q < kNumQuartets; ++q) {
                    asc_min_scalar(gate[q], gate[q], activation_clamp, mask_b32);
                    asc_min_scalar(up[q], up[q], activation_clamp, mask_b32);
                    asc_max_scalar(up[q], up[q], -activation_clamp, mask_b32);
                }
            }
            #pragma unroll
            for (uint32_t q = 0u; q < kNumQuartets; ++q) {
                asc_exp_sub(prev[q], zero_f, gate[q], mask_b32);
            }
            #pragma unroll
            for (uint32_t q = 0u; q < kNumQuartets; ++q) {
                asc_add_scalar(prev[q], prev[q], 1.0f, mask_b32);
            }
            #pragma unroll
            for (uint32_t q = 0u; q < kNumQuartets; ++q) {
                asc_div(prev[q], gate[q], prev[q], mask_b32);
            }
            #pragma unroll
            for (uint32_t q = 0u; q < kNumQuartets; ++q) {
                asc_mul(prev[q], prev[q], up[q], mask_b32);
            }
            if constexpr (kApplyRouteWeight) {
                #pragma unroll
                for (uint32_t q = 0u; q < kNumQuartets; ++q) {
                    asc_mul(prev[q], prev[q], rw, mask_b32);
                }
            }
        }

        // Steady state: overlap Pair p SwiGLU (VEXPDIF/VDIV) with Pair (p-1) MXFP8 quant + 256B store.
        for (uint32_t p = 1u; p < num_pairs; ++p) {
            const uint32_t pm0 = (p - 1u) * 2u;
            const uint32_t m0 = p * 2u;
            auto* const row_in = input + m0 * 256u;
            auto* const out_pair = out_base + pm0 * 128u;
            vector_float rw;
            if constexpr (kApplyRouteWeight) {
                vector_float rw0, rw1;
                asc_loadalign_brc_postupdate(rw0, route_weights, 1);
                asc_loadalign_brc_postupdate(rw1, route_weights, 1);
                asc_select(rw, rw0, rw1, low32_mask_b32);
            }

            vector_bfloat16_t g0, g1, u0, u1, g_even, g_odd, u_even, u_odd;
            vector_float gate[kNumQuartets], up[kNumQuartets], cur[kNumQuartets];
            vector_uint32_t a0, a1, a2, a3, sf_exp;
            vector_float sf_inv;

            // Phase 1
            asc_loadalign(g0, row_in);
            asc_loadalign(u0, row_in + 128u);
            asc_loadalign(g1, row_in + 256u);
            asc_loadalign(u1, row_in + 384u);
            asc_abs(reinterpret_cast<vector_float&>(a0), prev[0], mask_b32);
            asc_abs(reinterpret_cast<vector_float&>(a1), prev[1], mask_b32);
            asc_abs(reinterpret_cast<vector_float&>(a2), prev[2], mask_b32);
            asc_abs(reinterpret_cast<vector_float&>(a3), prev[3], mask_b32);
            asc_deintlv(g_even, g_odd, g0, g1);
            asc_deintlv(u_even, u_odd, u0, u1);
            if constexpr (kExactBf16Clamp) {
                g_even = asc_min_scalar(g_even, clamp_pos_bf16, mask_b16);
                g_odd  = asc_min_scalar(g_odd,  clamp_pos_bf16, mask_b16);
            }
            asc_max(a0, a0, a1, mask_b32);
            asc_max(a2, a2, a3, mask_b32);
            asc_bfloat162float(gate[0], g_even, mask_b16);
            asc_bfloat162float(gate[1], g_odd,  mask_b16);
            asc_bfloat162float_v2(gate[2], g_even, mask_b16);
            asc_bfloat162float_v2(gate[3], g_odd,  mask_b16);
            asc_max(a0, a0, a2, mask_b32);
            if constexpr (!kExactBf16Clamp) {
                #pragma unroll
                for (uint32_t q = 0u; q < kNumQuartets; ++q) {
                    asc_min_scalar(gate[q], gate[q], activation_clamp, mask_b32);
                }
            }
            #pragma unroll
            for (uint32_t q = 0u; q < kNumQuartets; ++q) {
                asc_exp_sub(cur[q], zero_f, gate[q], mask_b32);
            }
            asc_reduce_max_datablock(sf_exp, a0, mask_b32);

            // Phase 2 (VEXPDIF shadow)
            if constexpr (kExactBf16Clamp) {
                u_even = asc_min_scalar(u_even, clamp_pos_bf16, mask_b16);
                u_odd  = asc_min_scalar(u_odd,  clamp_pos_bf16, mask_b16);
                u_even = asc_max_scalar(u_even, clamp_neg_bf16, mask_b16);
                u_odd  = asc_max_scalar(u_odd,  clamp_neg_bf16, mask_b16);
            }
            asc_max_scalar(sf_exp, sf_exp, 0x38d1b717u, mask_b32);
            asc_bfloat162float(up[0], u_even, mask_b16);
            asc_bfloat162float(up[1], u_odd,  mask_b16);
            asc_add_scalar(sf_exp, sf_exp, 0xfc1fffffu, mask_b32);
            asc_bfloat162float_v2(up[2], u_even, mask_b16);
            asc_bfloat162float_v2(up[3], u_odd,  mask_b16);
            asc_and(sf_exp, sf_exp, exponent_mask, mask_b32);
            if constexpr (!kExactBf16Clamp) {
                #pragma unroll
                for (uint32_t q = 0u; q < kNumQuartets; ++q) {
                    asc_min_scalar(up[q], up[q], activation_clamp, mask_b32);
                    asc_max_scalar(up[q], up[q], -activation_clamp, mask_b32);
                }
            }
            asc_sub(reinterpret_cast<vector_uint32_t&>(sf_inv), inv_scale_bias, sf_exp, mask_b32);
            asc_shiftright_scalar(sf_exp, sf_exp, 23, mask_b32);
            #pragma unroll
            for (uint32_t q = 0u; q < kNumQuartets; ++q) {
                asc_add_scalar(cur[q], cur[q], 1.0f, mask_b32);
            }
            asc_gather(reinterpret_cast<vector_uint32_t&>(sf_inv),
                       reinterpret_cast<vector_uint32_t&>(sf_inv), group_idx);
            vector_uint16_t sf_u16;
            vector_uint8_t sf_bytes;
            asc_pack_to_low(sf_u16, sf_exp);
            asc_pack_to_low(sf_bytes, sf_u16);
            asc_scatter(out_sf_u16 + pm0, reinterpret_cast<vector_uint16_t&>(sf_bytes),
                        sf_store_idx, sf_store_mask);

            // Phase 3 (VDIV shadow)
            #pragma unroll
            for (uint32_t q = 0u; q < kNumQuartets; ++q) {
                asc_div(cur[q], gate[q], cur[q], mask_b32);
            }
            #pragma unroll
            for (uint32_t q = 0u; q < kNumQuartets; ++q) {
                asc_mul(prev[q], prev[q], sf_inv, mask_b32);
            }
            vector_fp8_e4m3fn_t fp8[kNumQuartets];
            asc_float2e4m3_rn_sat(fp8[0], prev[0], mask_b8);
            asc_float2e4m3_rn_sat_v2(fp8[1], prev[1], mask_b8);
            asc_float2e4m3_rn_sat_v3(fp8[2], prev[2], mask_b8);
            asc_float2e4m3_rn_sat_v4(fp8[3], prev[3], mask_b8);
            vector_uint8_t packed01, packed23, packed;
            asc_or(packed01, reinterpret_cast<vector_uint8_t&>(fp8[0]),
                   reinterpret_cast<vector_uint8_t&>(fp8[1]), mask_b8);
            asc_or(packed23, reinterpret_cast<vector_uint8_t&>(fp8[2]),
                   reinterpret_cast<vector_uint8_t&>(fp8[3]), mask_b8);
            asc_or(packed, packed01, packed23, mask_b8);
            asc_storealign(out_pair, packed, mask_b8);

            // Phase 4
            #pragma unroll
            for (uint32_t q = 0u; q < kNumQuartets; ++q) {
                asc_mul(cur[q], cur[q], up[q], mask_b32);
            }
            #pragma unroll
            for (uint32_t q = 0u; q < kNumQuartets; ++q) {
                if constexpr (kApplyRouteWeight) {
                    asc_mul(prev[q], cur[q], rw, mask_b32);
                } else {
                    prev[q] = cur[q];
                }
            }
        }

        // Epilogue: final pair (num_pairs - 1)
        {
            const uint32_t last_m0 = (num_pairs - 1u) * 2u;
            auto* const out_last = out_base + last_m0 * 128u;
            vector_uint32_t a0, a1, a2, a3, sf_exp;
            vector_float sf_inv;
            asc_abs(reinterpret_cast<vector_float&>(a0), prev[0], mask_b32);
            asc_abs(reinterpret_cast<vector_float&>(a1), prev[1], mask_b32);
            asc_abs(reinterpret_cast<vector_float&>(a2), prev[2], mask_b32);
            asc_abs(reinterpret_cast<vector_float&>(a3), prev[3], mask_b32);
            asc_max(a0, a0, a1, mask_b32);
            asc_max(a2, a2, a3, mask_b32);
            asc_max(a0, a0, a2, mask_b32);
            asc_reduce_max_datablock(sf_exp, a0, mask_b32);
            asc_max_scalar(sf_exp, sf_exp, 0x38d1b717u, mask_b32);
            asc_add_scalar(sf_exp, sf_exp, 0xfc1fffffu, mask_b32);
            asc_and(sf_exp, sf_exp, exponent_mask, mask_b32);
            asc_sub(reinterpret_cast<vector_uint32_t&>(sf_inv), inv_scale_bias, sf_exp, mask_b32);
            asc_shiftright_scalar(sf_exp, sf_exp, 23, mask_b32);
            asc_gather(reinterpret_cast<vector_uint32_t&>(sf_inv),
                       reinterpret_cast<vector_uint32_t&>(sf_inv), group_idx);
            vector_uint16_t sf_u16;
            vector_uint8_t sf_bytes;
            asc_pack_to_low(sf_u16, sf_exp);
            asc_pack_to_low(sf_bytes, sf_u16);
            asc_scatter(out_sf_u16 + last_m0, reinterpret_cast<vector_uint16_t&>(sf_bytes),
                        sf_store_idx, sf_store_mask);
            #pragma unroll
            for (uint32_t q = 0u; q < kNumQuartets; ++q) {
                asc_mul(prev[q], prev[q], sf_inv, mask_b32);
            }
            vector_fp8_e4m3fn_t fp8[kNumQuartets];
            asc_float2e4m3_rn_sat(fp8[0], prev[0], mask_b8);
            asc_float2e4m3_rn_sat_v2(fp8[1], prev[1], mask_b8);
            asc_float2e4m3_rn_sat_v3(fp8[2], prev[2], mask_b8);
            asc_float2e4m3_rn_sat_v4(fp8[3], prev[3], mask_b8);
            vector_uint8_t packed01, packed23, packed;
            asc_or(packed01, reinterpret_cast<vector_uint8_t&>(fp8[0]),
                   reinterpret_cast<vector_uint8_t&>(fp8[1]), mask_b8);
            asc_or(packed23, reinterpret_cast<vector_uint8_t&>(fp8[2]),
                   reinterpret_cast<vector_uint8_t&>(fp8[3]), mask_b8);
            asc_or(packed, packed01, packed23, mask_b8);
            asc_storealign(out_last, packed, mask_b8);
        }
    }

    // Optional trailing odd row (if valid_m is odd)
    if ((valid_m & 1u) != 0u) {
        const uint32_t m_idx = valid_m - 1u;
        const vector_bool pair_mask_b32 = asc_create_mask_b32(PAT_VL64);
        const auto high_group_mask_b32 = asc_not(low32_mask_b32, pair_mask_b32);
        vector_bfloat16_t zero_bf16, gate_bf16, up_bf16;
        asc_duplicate_scalar(zero_bf16, 0);
        vector_uint32_t high_group_idx;
        asc_add_scalar(high_group_idx, reinterpret_cast<vector_uint32_t&>(arange_i32),
                       kMxSfDivisor / 2u, low32_mask_b32);
        asc_loadalign(gate_bf16, input + m_idx * 256u);
        asc_loadalign(up_bf16, input + m_idx * 256u + 128u);
        if constexpr (kExactBf16Clamp) {
            gate_bf16 = asc_min_scalar(gate_bf16, clamp_pos_bf16, mask_b16);
            up_bf16 = asc_min_scalar(up_bf16, clamp_pos_bf16, mask_b16);
            up_bf16 = asc_max_scalar(up_bf16, clamp_neg_bf16, mask_b16);
        }
        vector_float gate[2], up[2], value[2];
        asc_intlv(reinterpret_cast<vector_bfloat16_t&>(gate[0]),
                  reinterpret_cast<vector_bfloat16_t&>(gate[1]), zero_bf16, gate_bf16);
        asc_intlv(reinterpret_cast<vector_bfloat16_t&>(up[0]),
                  reinterpret_cast<vector_bfloat16_t&>(up[1]), zero_bf16, up_bf16);
        vector_float rw;
        if constexpr (kApplyRouteWeight) asc_loadalign_brc_postupdate(rw, route_weights, 1);
        auto* out_ptr = out_base + m_idx * 128u;
        #pragma unroll
        for (uint32_t p = 0u; p < 2u; ++p) {
            if constexpr (!kExactBf16Clamp) {
                asc_min_scalar(gate[p], gate[p], activation_clamp, pair_mask_b32);
                asc_min_scalar(up[p], up[p], activation_clamp, pair_mask_b32);
                asc_max_scalar(up[p], up[p], -activation_clamp, pair_mask_b32);
            }
            asc_exp_sub(value[p], zero_f, gate[p], pair_mask_b32);
            asc_add_scalar(value[p], value[p], 1.0f, pair_mask_b32);
            asc_div(value[p], gate[p], value[p], pair_mask_b32);
            asc_mul(value[p], value[p], up[p], pair_mask_b32);
            if constexpr (kApplyRouteWeight) asc_mul(value[p], value[p], rw, pair_mask_b32);
            vector_uint32_t bits[2], inv_s;
            asc_abs(reinterpret_cast<vector_float&>(bits[0]), value[p], pair_mask_b32);
            asc_reduce_max(bits[1], bits[0], high_group_mask_b32);
            asc_reduce_max(bits[0], bits[0], low32_mask_b32);
            asc_duplicate(bits[0], bits[0], pair_mask_b32);
            asc_duplicate(bits[1], bits[1], pair_mask_b32);
            asc_select(bits[0], bits[0], bits[1], low32_mask_b32);
            asc_max_scalar(bits[0], bits[0], 0x38d1b717u, pair_mask_b32);
            asc_add_scalar(bits[0], bits[0], 0xfc1fffffu, pair_mask_b32);
            asc_and(bits[0], bits[0], exponent_mask, pair_mask_b32);
            asc_sub(inv_s, inv_scale_bias, bits[0], pair_mask_b32);
            asc_mul(value[p], value[p], reinterpret_cast<vector_float&>(inv_s), pair_mask_b32);
            vector_fp8_e4m3fn_t value_fp8;
            asc_float2e4m3_rn_sat(value_fp8, value[p], pair_mask_b32, ASC_DISPERSE_FIRST_QUARTER);
            asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(out_ptr),
                                        reinterpret_cast<vector_uint32_t&>(value_fp8), pair_mask_b32);
            out_ptr += kMxSfDivisor;
            asc_shiftright_scalar(bits[0], bits[0], 23, pair_mask_b32);
            asc_gather(bits[1], bits[0], high_group_idx);
            vector_uint8_t packed_sf_half, unused_sf_half;
            asc_intlv(packed_sf_half, unused_sf_half, reinterpret_cast<vector_uint8_t&>(bits[0]),
                      reinterpret_cast<vector_uint8_t&>(bits[1]));
            asc_storealign_1st(output_sf + p * STORE_BLOCK_M,
                               reinterpret_cast<vector_int16_t&>(packed_sf_half), m_idx);
        }
    }
}

// Ascend A5 V0 SwiGLU + MXFP8 quantization tile engine.
// Processes one slice (s, a) in tiles of kTileM rows with 2-stage UB double buffering:
//   ub_gu[2]    : 2 * kTileM * kBlockN * 2 B
//   ub_x2[2]    : 2 * kTileM * (kBlockN/2) * 1 B
//   ub_sf[2]    : 2 * (kBlockN/128) * kTileM * 2 B
//   ub_row_raw  : kBlockM * 20 B          (raw 20 B RowDesc AoS for [0..valid-1], 256 B aligned)
//   ub_alpha    : kBlockM * 4 B           (extracted FP32 alpha[0..kBlockM-1], 256 B aligned)
template <uint32_t kTileM = (kBlockN == 256u ? 64u : 32u)>
struct SwigluTileEngine {
    static_assert(kTileM == 32u || kTileM == 64u, "kTileM must be 32 or 64 (multiple of 16, divisor of 128)");
    static_assert(kBlockM % kTileM == 0u);
    static_assert(kBlockN == 512u || kBlockN == 256u);

    static constexpr uint32_t kNumStages = 2u;
    static constexpr uint32_t kNumOutCols = kBlockN / 2u;                   // 256
    static constexpr uint32_t kNumSFPairs = kNumOutCols / kMxSfDivisor;     // 4
    static constexpr auto kWriteThroughShare = static_cast<asc_store_l2_cache_mode>(12);

    static constexpr ub_ptr<bfloat16_t> ub_gu{kTileM, kBlockN, 0u};
    static constexpr ub_ptr<float8_e4m3_t> ub_x2{kTileM, kNumOutCols, ub_gu.offset(kNumStages)};
    static constexpr ub_ptr<int16_t> ub_sf{kNumSFPairs, kTileM, ub_x2.offset(kNumStages)};
    static constexpr ub_ptr<uint8_t> ub_row_raw{1u, static_cast<uint32_t>(kRowSlotBytes), ub_sf.offset(kNumStages)};
    static constexpr ub_ptr<float> ub_alpha{1u, kBlockM, ub_row_raw.offset(1u)};
    static_assert(ub_row_raw.addr % 256u == 0u && ub_alpha.addr % 256u == 0u,
                  "Row/Alpha UB buffers must be 256 B vector-aligned");
    static_assert(ub_alpha.offset(1u) <= UBSizeBytes, "SwiGLU UB layout exceeds 256 KiB");

    static constexpr PipeEvent<PIPE_MTE2, PIPE_V> kGuFull{0u};
    static constexpr PipeEvent<PIPE_V, PIPE_MTE2> kGuEmpty{0u};
    static constexpr PipeEvent<PIPE_V, PIPE_MTE3> kOutFull{0u};
    static constexpr PipeEvent<PIPE_MTE3, PIPE_V> kOutEmpty{0u};
    static constexpr PipeEvent<PIPE_MTE2, PIPE_V> kRowLoadDone{2u};
    static constexpr PipeEvent<PIPE_V, PIPE_MTE2> kRowEmpty{2u};
    static constexpr PipeEvent<PIPE_MTE2, PIPE_S> kMte2Retire{3u};
    static constexpr PipeEvent<PIPE_MTE3, PIPE_S> kMte3Retire{3u};

    bool cached_alpha_valid = false;
    uint32_t cached_alpha_b = 0u;
    uint32_t cached_alpha_g = 0u;
    bool row_raw_in_use = false;
    uint32_t global_tile = 0u;
    bool pending_act = false;
    __gm__ uint32_t* pending_act_ptr = nullptr;
    uint32_t pending_act_g = 0u;
    uint64_t pace_next_due = 0ull;

    __aicore__ inline void flush_pending() {
        if (!pending_act) return;
        wait<PIPE_MTE3, PIPE_S>(kMte3Retire);
        wait<PIPE_MTE2, PIPE_S>(kMte2Retire);
        release_signal_after_pipe_s(pending_act_ptr, pending_act_g);
        pending_act = false;
    }

    __aicore__ inline void finalize() {
        flush_pending();
        const uint32_t live_stages = global_tile < kNumStages ? global_tile : kNumStages;
        for (uint32_t st = 0u; st < live_stages; ++st) {
            wait<PIPE_V, PIPE_MTE2>(kGuEmpty, st);
            wait<PIPE_MTE3, PIPE_V>(kOutEmpty, st);
        }
        if (row_raw_in_use) {
            wait<PIPE_V, PIPE_MTE2>(kRowEmpty);
            row_raw_in_use = false;
        }
        global_tile = 0u;
    }

    template <
        bool kEnableTrace = false,
        typename Recorder = void,
        bool kFastActDone = false,
        bool kExtPacing = false
    >
    __aicore__ inline void run_slice_core(
        const RunConfig& run,
        uint32_t b, uint32_t s, uint32_t g,
        uint32_t kind, uint32_t valid, uint32_t a,
        Recorder* trace = nullptr,
        __gm__ uint32_t* override_sig_ptr = nullptr,
        uint32_t override_sig_val = 0u
    ) {
        uint64_t t_slice0 = 0ull;
        if constexpr (kEnableTrace) {
            if (trace != nullptr) t_slice0 = trace->now();
        }
        const bool is_shared = (kind == static_cast<uint32_t>(BlockKind::kShared));
        const bool need_alpha_load =
            (!is_shared) && !(cached_alpha_valid && cached_alpha_b == b && cached_alpha_g == g);
        const uint32_t a_max = run.shape.a_max();
        const uint32_t j_max = run.shape.j_max();
        const float clamp_val = run.activation_clamp;

        const uint32_t num_tiles = (valid + kTileM - 1u) / kTileM;
        auto* const gu_base = region_ptr<bfloat16_t>(run.workspace_base, run.regions.gu);
        auto* const x2_base = region_ptr<uint8_t>(run.workspace_base, run.regions.x2);
        auto* const sf2_base = region_ptr<uint8_t>(run.workspace_base, run.regions.sf2);

        // Bit 22 (4194304): GU[s, a] is single-consumer and 8x128 B cache-line aligned;
        // NOTALLOC_DROP hits L2 written by GMM1 and discards dirty lines on read so ~126 MiB
        // of transient GU never writes back to HBM.
        const asc_load_l2_cache_mode gu_l2_hint =
            ((run.reserved & 4194304u) != 0u)
                ? asc_load_l2_cache_mode::NOTALLOC_DROP
                : asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;

        uint32_t act_s = s;
        uint64_t s_pace_period = 0ull;
        bool fast_act_done = kFastActDone;
        bool imm_sig_flush = kFastActDone;
        if constexpr (kExtPacing) {
            const uint32_t early_sh_cnt = compute_early_shared_blocks(
                run.shape.num_shared_experts, run.shape.num_tokens, run.shape.num_block_slots);
            const bool tail_shared_g2 = ((run.w_pace_flags & 1024u) != 0u);
            act_s = megamoe_act_ring_slot(
                b, s, run.act_ring_slots, early_sh_cnt, tail_shared_g2);
            s_pace_period = static_cast<uint64_t>(run.s_pace_period_cyc);
            fast_act_done = (override_sig_ptr == nullptr) && ((run.w_pace_flags & 32u) != 0u);
            imm_sig_flush = ((run.w_pace_flags & 32u) != 0u);
        }

        auto load_gu_tile = [&](uint32_t tile_idx, uint32_t stage_idx) __aicore__ {
            const uint32_t m0 = tile_idx * kTileM;
            const uint32_t tile_m = (valid - m0) < kTileM ? (valid - m0) : kTileM;
            const uint64_t gu_off = gu_elem_offset(act_s, a, m0, 0u, a_max);
            if constexpr (kExtPacing) {
                if (s_pace_period != 0ull) {
                    if (pace_next_due == 0ull) {
                        pace_next_due = DeviceMemOps::now_cycle() +
                            ((static_cast<uint64_t>(a) * 37ull + static_cast<uint64_t>(s) * 19ull) % s_pace_period);
                    }
                    while (DeviceMemOps::now_cycle() < pace_next_due) {}
                }
            }
            copy_gm_to_ub(ub_gu[stage_idx], gu_base + gu_off,
                          tile_m, kBlockN * sizeof(bfloat16_t),
                          kBlockN * sizeof(bfloat16_t), kBlockN * sizeof(bfloat16_t),
                          gu_l2_hint);
            notify<PIPE_MTE2, PIPE_V>(kGuFull, stage_idx);
            if constexpr (kExtPacing) {
                if (s_pace_period != 0ull) {
                    pace_next_due += s_pace_period;
                    const uint64_t now = DeviceMemOps::now_cycle();
                    if (pace_next_due < now) pace_next_due = now;
                }
            }
        };

        // Issue Row MTE2 load (if needed) immediately followed by GU Tile 0 MTE2 load BEFORE
        // draining the previous slice's deferred MTE3/MTE2 retire + ActReady publish.
        uint64_t t_ra0 = 0ull;
        if constexpr (kEnableTrace) {
            if (need_alpha_load && trace != nullptr) t_ra0 = trace->now();
        }
        if (need_alpha_load) {
            if (row_raw_in_use) {
                wait<PIPE_V, PIPE_MTE2>(kRowEmpty);
                row_raw_in_use = false;
            }
            const uint32_t raw_bytes = static_cast<uint32_t>(
                aligned(static_cast<uint64_t>(valid) * kRowDescBytes, static_cast<uint64_t>(kDataBlockBytes)));
            auto* const row_gm = reinterpret_cast<__gm__ uint8_t*>(
                row_desc_ptr(run.workspace_base, run.regions, s, 0u));
            copy_gm_to_ub(ub_row_raw, row_gm, 1u, raw_bytes, raw_bytes, raw_bytes,
                          asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
            notify<PIPE_MTE2, PIPE_V>(kRowLoadDone);
        }

        // Prologue: issue MTE2 load for tile 0 into the next continuous UB stage right away.
        // pending_act from the previous slice is flushed inside tile 0 right BEFORE issuing
        // tile 0's MTE3, so PIPE_V already has row_alpha + tile 0 queued (zero bubble between
        // Slice i's last tile and Slice i+1's tile 0) while ActReady[i] still publishes ASAP.
        const uint32_t st0 = global_tile & 1u;
        if constexpr (kExtPacing) {
            if (s_pace_period != 0ull) {
                flush_pending();
            }
        }
        if (global_tile >= kNumStages) {
            wait<PIPE_V, PIPE_MTE2>(kGuEmpty, st0);
        }
        load_gu_tile(0u, st0);

        // Extract alpha on PIPE_V while GU Tile 0 is in flight on PIPE_MTE2.
        if (need_alpha_load) {
            wait<PIPE_MTE2, PIPE_V>(kRowLoadDone);
            vf_extract_row_alpha(reinterpret_cast<__ubuf__ uint32_t*>(ub_row_raw.ptr()),
                                 reinterpret_cast<__ubuf__ uint32_t*>(ub_alpha.ptr()),
                                 valid);
            notify<PIPE_V, PIPE_MTE2>(kRowEmpty);
            row_raw_in_use = true;
            asc_sync_pipe(PIPE_V);
            cached_alpha_valid = true;
            cached_alpha_b = b;
            cached_alpha_g = g;
            if constexpr (kEnableTrace) {
                if (trace != nullptr) trace->record(t_ra0, trace->now(), SwigluTraceKind::kRowAlpha, b, a, valid);
            }
        }

        const uint32_t clamp_bits = float_to_u32_bits(clamp_val);
        const bool exact_bf16_clamp = ((clamp_bits & 0xFFFFu) == 0u);
        const uint16_t clamp_pos_raw = static_cast<uint16_t>(clamp_bits >> 16);
        const bfloat16_t clamp_pos_bf16 = u16_bits_to_bf16(clamp_pos_raw);
        const bfloat16_t clamp_neg_bf16 = u16_bits_to_bf16(static_cast<uint16_t>(clamp_pos_raw ^ 0x8000u));

        uint64_t t_tp0 = 0ull;
        if constexpr (kEnableTrace) {
            if (trace != nullptr) t_tp0 = trace->now();
        }
        for (uint32_t tile = 0u; tile < num_tiles; ++tile) {
            const uint32_t gt = global_tile + tile;
            const uint32_t st = gt & 1u;
            const uint32_t m0 = tile * kTileM;
            const uint32_t tile_m = (valid - m0) < kTileM ? (valid - m0) : kTileM;

            // Prefetch next tile into the alternate UB stage while computing current tile.
            if (tile + 1u < num_tiles) {
                const uint32_t next_gt = gt + 1u;
                const uint32_t next_st = next_gt & 1u;
                if (next_gt >= kNumStages) {
                    wait<PIPE_V, PIPE_MTE2>(kGuEmpty, next_st);
                }
                load_gu_tile(tile + 1u, next_st);
            }

            // Compute current tile on PIPE_V.
            wait<PIPE_MTE2, PIPE_V>(kGuFull, st);
            if (gt >= kNumStages) {
                wait<PIPE_MTE3, PIPE_V>(kOutEmpty, st);
            }
            if constexpr (kBlockN == 256u) {
                if (is_shared) {
                    if (exact_bf16_clamp) {
                        vf_swiglu_quant_pipelined_n256<false, kTileM, true>(
                            ub_gu[st].ptr(), ub_x2[st].ptr(), ub_sf[st].ptr(),
                            nullptr, tile_m, clamp_val, clamp_pos_bf16, clamp_neg_bf16);
                    } else {
                        vf_swiglu_quant_pipelined_n256<false, kTileM, false>(
                            ub_gu[st].ptr(), ub_x2[st].ptr(), ub_sf[st].ptr(),
                            nullptr, tile_m, clamp_val, clamp_pos_bf16, clamp_neg_bf16);
                    }
                } else {
                    if (exact_bf16_clamp) {
                        vf_swiglu_quant_pipelined_n256<true, kTileM, true>(
                            ub_gu[st].ptr(), ub_x2[st].ptr(), ub_sf[st].ptr(),
                            ub_alpha.ptr() + m0, tile_m, clamp_val, clamp_pos_bf16, clamp_neg_bf16);
                    } else {
                        vf_swiglu_quant_pipelined_n256<true, kTileM, false>(
                            ub_gu[st].ptr(), ub_x2[st].ptr(), ub_sf[st].ptr(),
                            ub_alpha.ptr() + m0, tile_m, clamp_val, clamp_pos_bf16, clamp_neg_bf16);
                    }
                }
            } else {
                if (is_shared) {
                    if (exact_bf16_clamp) {
                        vf_swiglu_quant_pipelined<false, kTileM, true>(
                            ub_gu[st].ptr(), ub_x2[st].ptr(), ub_sf[st].ptr(),
                            nullptr, tile_m, clamp_val, clamp_pos_bf16, clamp_neg_bf16);
                    } else {
                        vf_swiglu_quant_pipelined<false, kTileM, false>(
                            ub_gu[st].ptr(), ub_x2[st].ptr(), ub_sf[st].ptr(),
                            nullptr, tile_m, clamp_val, clamp_pos_bf16, clamp_neg_bf16);
                    }
                } else {
                    if (exact_bf16_clamp) {
                        vf_swiglu_quant_pipelined<true, kTileM, true>(
                            ub_gu[st].ptr(), ub_x2[st].ptr(), ub_sf[st].ptr(),
                            ub_alpha.ptr() + m0, tile_m, clamp_val, clamp_pos_bf16, clamp_neg_bf16);
                    } else {
                        vf_swiglu_quant_pipelined<true, kTileM, false>(
                            ub_gu[st].ptr(), ub_x2[st].ptr(), ub_sf[st].ptr(),
                            ub_alpha.ptr() + m0, tile_m, clamp_val, clamp_pos_bf16, clamp_neg_bf16);
                    }
                }
            }
            notify<PIPE_V, PIPE_MTE2>(kGuEmpty, st);
            notify<PIPE_V, PIPE_MTE3>(kOutFull, st);

            // Flush previous slice's deferred ActReady right before issuing this slice's first MTE3.
            if constexpr (!kFastActDone) {
                if (tile == 0u) {
                    flush_pending();
                }
            }

            // Store X2 and SF2 for current tile on PIPE_MTE3 using MM-003 fixed Jmax strides.
            wait<PIPE_V, PIPE_MTE3>(kOutFull, st);
            auto* const dst_x2 = reinterpret_cast<__gm__ float8_e4m3_t*>(
                x2_base + x2_byte_offset(act_s, m0, a, 0u, j_max));
            auto* const dst_sf = reinterpret_cast<__gm__ int16_t*>(
                sf2_base + sf2_byte_offset(act_s, a, 0u, m0, j_max));

            copy_ub_to_gm(dst_x2, ub_x2[st], tile_m, kNumOutCols, j_max, kWriteThroughShare);
            copy_ub_to_gm(dst_sf, ub_sf[st], kNumSFPairs, tile_m,
                          static_cast<uint64_t>(kBlockM) * sizeof(int16_t), kWriteThroughShare);
            notify<PIPE_MTE3, PIPE_V>(kOutEmpty, st);
        }
        global_tile += num_tiles;

        uint64_t t_rp0 = 0ull;
        if constexpr (kEnableTrace) {
            if (trace != nullptr) {
                t_rp0 = trace->now();
                trace->record(t_tp0, t_rp0, SwigluTraceKind::kTilePipe, b, a, valid);
            }
        }

        // Queue MM-002 dual retirement events for this slice; defer PIPE_S wait + ActReady publish
        // until the next slice has queued its GU Tile 0 + PIPE_V (or until scheduler flushes).
        notify<PIPE_MTE3, PIPE_S>(kMte3Retire);
        notify<PIPE_MTE2, PIPE_S>(kMte2Retire);
        if constexpr (!kFastActDone && !kExtPacing) {
            const uint64_t act_idx = act_ready_flat_idx(s, a, a_max);
            pending_act_ptr = signal_ptr(run.workspace_base, run.regions.act_ready, act_idx);
            pending_act_g = g;
            pending_act = true;
            if constexpr (kEnableTrace) {
                flush_pending();
            }
        } else if constexpr (kFastActDone && !kExtPacing) {
            // Immediate 1-word atomic block_act_done publish (w_pace_flags bit 5): no deferred pending_act.
            wait<PIPE_MTE3, PIPE_S>(kMte3Retire);
            wait<PIPE_MTE2, PIPE_S>(kMte2Retire);
            DeviceMemOps::barrier_ddr();
            const uint64_t act_idx = act_ready_flat_idx(s, 0u, a_max);
            (void)DeviceMemOps::atomic_add32(
                signal_ptr(run.workspace_base, run.regions.act_ready, act_idx), 1u);
        } else {
            if (override_sig_ptr != nullptr) {
                pending_act_ptr = override_sig_ptr;
                pending_act_g = override_sig_val;
                pending_act = true;
                if (imm_sig_flush) {
                    flush_pending();
                }
            } else if (fast_act_done) {
                wait<PIPE_MTE3, PIPE_S>(kMte3Retire);
                wait<PIPE_MTE2, PIPE_S>(kMte2Retire);
                DeviceMemOps::barrier_ddr();
                const uint64_t act_idx = act_ready_flat_idx(s, 0u, a_max);
                (void)DeviceMemOps::atomic_add32(
                    signal_ptr(run.workspace_base, run.regions.act_ready, act_idx), 1u);
            } else {
                const uint64_t act_idx = act_ready_flat_idx(s, a, a_max);
                pending_act_ptr = signal_ptr(run.workspace_base, run.regions.act_ready, act_idx);
                pending_act_g = g;
                pending_act = true;
                if (imm_sig_flush) {
                    flush_pending();
                }
            }
            if constexpr (kEnableTrace) {
                flush_pending();
            }
        }

        if constexpr (kEnableTrace) {
            if (trace != nullptr) {
                const uint64_t t_end = trace->now();
                trace->record(t_rp0, t_end, SwigluTraceKind::kRetirePub, b, a, valid);
                trace->record(t_slice0, t_end, SwigluTraceKind::kSlice, b, a, valid);
            }
        }
    }

    template <bool kEnableTrace = false, typename Recorder = void>
    __attribute__((noinline)) __aicore__ void run_slice_fast_act(
        const RunConfig& run,
        uint32_t b, uint32_t s, uint32_t g,
        uint32_t kind, uint32_t valid, uint32_t a,
        Recorder* trace = nullptr
    ) {
        run_slice_core<kEnableTrace, Recorder, true, false>(
            run, b, s, g, kind, valid, a, trace, nullptr, 0u);
    }

    template <bool kEnableTrace = false, typename Recorder = void>
    __attribute__((noinline)) __aicore__ void run_slice_ext(
        const RunConfig& run,
        uint32_t b, uint32_t s, uint32_t g,
        uint32_t kind, uint32_t valid, uint32_t a,
        Recorder* trace = nullptr,
        __gm__ uint32_t* override_sig_ptr = nullptr,
        uint32_t override_sig_val = 0u
    ) {
        run_slice_core<kEnableTrace, Recorder, false, true>(
            run, b, s, g, kind, valid, a, trace, override_sig_ptr, override_sig_val);
    }

    template <bool kEnableTrace = false, typename Recorder = void>
    __aicore__ inline void run_slice(
        const RunConfig& run,
        uint32_t b, uint32_t s, uint32_t g,
        uint32_t kind, uint32_t valid, uint32_t a,
        Recorder* trace = nullptr
    ) {
        if (__builtin_expect(
                run.s_pace_period_cyc == 0u && run.act_ring_slots == 0u && (run.w_pace_flags & 32u) == 0u, 1)) {
            run_slice_core<kEnableTrace, Recorder, false, false>(
                run, b, s, g, kind, valid, a, trace, nullptr, 0u);
        } else if (__builtin_expect(run.s_pace_period_cyc == 0u && run.act_ring_slots == 0u, 1)) {
            run_slice_fast_act<kEnableTrace, Recorder>(run, b, s, g, kind, valid, a, trace);
        } else {
            run_slice_ext<kEnableTrace, Recorder>(run, b, s, g, kind, valid, a, trace, nullptr, 0u);
        }
    }

    __aicore__ inline void run_slice_with_sig(
        const RunConfig& run,
        uint32_t b, uint32_t s, uint32_t g,
        uint32_t kind, uint32_t valid, uint32_t a,
        __gm__ uint32_t* override_sig_ptr, uint32_t override_sig_val
    ) {
        run_slice_ext<false, void>(run, b, s, g, kind, valid, a, nullptr, override_sig_ptr, override_sig_val);
    }

    __aicore__ inline void operator()(
        const RunConfig& run,
        uint32_t b, uint32_t s, uint32_t g,
        uint32_t kind, uint32_t valid, uint32_t a
    ) {
        run_slice<false>(run, b, s, g, kind, valid, a);
    }
};

#endif  // __CCE__

}  // namespace deep_gemm::megamoe_pooled::swiglu
