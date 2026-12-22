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
//   1. Cross-row pipelining: overlaps Row m SwiGLU (VEXPDIF / VDIV on SFU) with Row m-1
//      quantization (VCMAX / VDUP / VCVTFF / VSTI / VSTS) to hide ~15-cycle SFU & ~8-cycle VDUP latency.
//   2. BF16 pre-widen clamp (when activation_clamp is exact in BF16, i.e. low 16 bits == 0, e.g. 7.0f):
//      cuts 12 FP32 clamps to 6 BF16 clamps.
//   3. Zero-gather / zero-VINTLV SF2 packing: computes 3-op exponent scale on lane 0 of r_lo / r_hi
//      before VDUP+VDUP_MERGE (eliminating VSEL, slow VSELR gather, VDUP_HIGHEST, and VINTLV.b8),
//      then writes lo/hi UE8M0 bytes directly via fast 1-byte asc_storealign_1st (VSTS).
//   4. Collapsed 4-op scale exponent math: combines (+0x001fffff) and (-0x04000000) into (+0xfc1fffff)
//      before masking 0x7f800000 (bit-exact for all finite/inf inputs).
template <bool kApplyRouteWeight, uint32_t STORE_BLOCK_M, bool kExactBf16Clamp = true>
__simd_vf__ inline void vf_swiglu_quant_pipelined(
    __ubuf__ bfloat16_t* input, __ubuf__ float8_e4m3_t* output,
    __ubuf__ int16_t* output_sf, __ubuf__ float* route_weights,
    uint32_t valid_m, float activation_clamp,
    bfloat16_t clamp_pos_bf16, bfloat16_t clamp_neg_bf16
) {
    if (valid_m == 0u) return;
    constexpr uint32_t kNumPairsPerRow = (kBlockN / 2u) / kMxSfDivisor;  // 4
    constexpr uint32_t kNumChannelsPerLoad = sizeof(vector_bfloat16_t) / sizeof(bfloat16_t);  // 128
    static_assert(kBlockN == 512u && kNumPairsPerRow == 4u && kNumChannelsPerLoad == 128u);

    const vector_bool bf16_mask = asc_create_mask_b16(PAT_ALL);
    const vector_bool group_mask_b32 = asc_create_mask_b32(PAT_VL32);
    const vector_bool pair_mask_b32 = asc_create_mask_b32(PAT_VL64);
    const auto high_group_mask_b32 = asc_not(group_mask_b32, pair_mask_b32);
    vector_bfloat16_t zero_bf16;
    asc_duplicate_scalar(zero_bf16, 0);
    vector_uint32_t exponent_mask, inv_scale_bias;
    asc_duplicate_scalar(exponent_mask, 0x7f800000u);
    asc_duplicate_scalar(inv_scale_bias, 0x7f000000u);  // (2 * 127) << 23

    auto* const out_base = reinterpret_cast<__ubuf__ uint8_t*>(output);
    auto* const out_sf_u8 = reinterpret_cast<__ubuf__ uint8_t*>(output_sf);

    // Prologue: compute Row 0 SwiGLU into prev[0..3]
    vector_float prev[kNumPairsPerRow];
    {
        auto gate_ptr = input;
        auto up_ptr = gate_ptr + (kBlockN / 2u);
        vector_float rw;
        if constexpr (kApplyRouteWeight) {
            asc_loadalign_brc_postupdate(rw, route_weights, 1);
        }
        vector_float gate[kNumPairsPerRow], up[kNumPairsPerRow];
        #pragma unroll
        for (uint32_t f = 0u; f < 2u; ++f) {
            const uint32_t pi = f * 2u;
            vector_bfloat16_t gb, ub;
            asc_loadalign_postupdate(gb, gate_ptr, kNumChannelsPerLoad);
            asc_loadalign_postupdate(ub, up_ptr, kNumChannelsPerLoad);
            if constexpr (kExactBf16Clamp) {
                gb = asc_min_scalar(gb, clamp_pos_bf16, bf16_mask);
                ub = asc_min_scalar(ub, clamp_pos_bf16, bf16_mask);
                ub = asc_max_scalar(ub, clamp_neg_bf16, bf16_mask);
            }
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(gate[pi]),
                      reinterpret_cast<vector_bfloat16_t&>(gate[pi + 1u]), zero_bf16, gb);
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(up[pi]),
                      reinterpret_cast<vector_bfloat16_t&>(up[pi + 1u]), zero_bf16, ub);
        }
        if constexpr (!kExactBf16Clamp) {
            #pragma unroll
            for (uint32_t p = 0u; p < kNumPairsPerRow; ++p) {
                asc_min_scalar(gate[p], gate[p], activation_clamp, pair_mask_b32);
                asc_min_scalar(up[p], up[p], activation_clamp, pair_mask_b32);
                asc_max_scalar(up[p], up[p], -activation_clamp, pair_mask_b32);
            }
        }
        #pragma unroll
        for (uint32_t p = 0u; p < kNumPairsPerRow; ++p) {
            asc_exp_sub(prev[p], reinterpret_cast<vector_float&>(zero_bf16), gate[p], pair_mask_b32);
        }
        #pragma unroll
        for (uint32_t p = 0u; p < kNumPairsPerRow; ++p) {
            asc_add_scalar(prev[p], prev[p], 1.0f, pair_mask_b32);
        }
        #pragma unroll
        for (uint32_t p = 0u; p < kNumPairsPerRow; ++p) {
            asc_div(prev[p], gate[p], prev[p], pair_mask_b32);
        }
        #pragma unroll
        for (uint32_t p = 0u; p < kNumPairsPerRow; ++p) {
            asc_mul(prev[p], prev[p], up[p], pair_mask_b32);
        }
        if constexpr (kApplyRouteWeight) {
            #pragma unroll
            for (uint32_t p = 0u; p < kNumPairsPerRow; ++p) {
                asc_mul(prev[p], prev[p], rw, pair_mask_b32);
            }
        }
    }

    // Steady state: fine-grained per-pair interleave of Row m SwiGLU with Row (m - 1) quantization.
    for (uint32_t m = 1u; m < valid_m; ++m) {
        const uint32_t pm = m - 1u;
        auto gate_ptr = input + m * kBlockN;
        auto up_ptr = gate_ptr + (kBlockN / 2u);
        auto* const out_row = out_base + pm * (kBlockN / 2u);
        vector_float rw;
        if constexpr (kApplyRouteWeight) {
            asc_loadalign_brc_postupdate(rw, route_weights, 1);
        }

        vector_float gate[kNumPairsPerRow], up[kNumPairsPerRow], cur[kNumPairsPerRow];
        vector_uint32_t r_lo[kNumPairsPerRow], r_hi[kNumPairsPerRow];

        // Phase 1: Row m Load/Clamp/Widen + VEXPDIF interleaved with Row m-1 VABS + VCMAX.
        #pragma unroll
        for (uint32_t f = 0u; f < 2u; ++f) {
            const uint32_t pi = f * 2u;
            vector_bfloat16_t gb, ub;
            asc_loadalign_postupdate(gb, gate_ptr, kNumChannelsPerLoad);
            asc_loadalign_postupdate(ub, up_ptr, kNumChannelsPerLoad);
            asc_abs(reinterpret_cast<vector_float&>(r_lo[pi]), prev[pi], pair_mask_b32);
            asc_abs(reinterpret_cast<vector_float&>(r_lo[pi + 1u]), prev[pi + 1u], pair_mask_b32);
            if constexpr (kExactBf16Clamp) {
                gb = asc_min_scalar(gb, clamp_pos_bf16, bf16_mask);
                ub = asc_min_scalar(ub, clamp_pos_bf16, bf16_mask);
                ub = asc_max_scalar(ub, clamp_neg_bf16, bf16_mask);
            }
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(gate[pi]),
                      reinterpret_cast<vector_bfloat16_t&>(gate[pi + 1u]), zero_bf16, gb);
            asc_reduce_max(r_hi[pi], r_lo[pi], high_group_mask_b32);
            asc_reduce_max(r_lo[pi], r_lo[pi], group_mask_b32);
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(up[pi]),
                      reinterpret_cast<vector_bfloat16_t&>(up[pi + 1u]), zero_bf16, ub);
            asc_reduce_max(r_hi[pi + 1u], r_lo[pi + 1u], high_group_mask_b32);
            asc_reduce_max(r_lo[pi + 1u], r_lo[pi + 1u], group_mask_b32);
            if constexpr (!kExactBf16Clamp) {
                asc_min_scalar(gate[pi], gate[pi], activation_clamp, pair_mask_b32);
                asc_min_scalar(gate[pi + 1u], gate[pi + 1u], activation_clamp, pair_mask_b32);
                asc_min_scalar(up[pi], up[pi], activation_clamp, pair_mask_b32);
                asc_max_scalar(up[pi], up[pi], -activation_clamp, pair_mask_b32);
                asc_min_scalar(up[pi + 1u], up[pi + 1u], activation_clamp, pair_mask_b32);
                asc_max_scalar(up[pi + 1u], up[pi + 1u], -activation_clamp, pair_mask_b32);
            }
            asc_exp_sub(cur[pi], reinterpret_cast<vector_float&>(zero_bf16), gate[pi], pair_mask_b32);
            asc_exp_sub(cur[pi + 1u], reinterpret_cast<vector_float&>(zero_bf16), gate[pi + 1u], pair_mask_b32);
        }

        // Phase 2: Row m-1 collapsed scale exponent math in VEXPDIF shadow + Row m VADDS.
        #pragma unroll
        for (uint32_t p = 0u; p < kNumPairsPerRow; ++p) {
            asc_max_scalar(r_lo[p], r_lo[p], 0x38d1b717u, pair_mask_b32);
            asc_max_scalar(r_hi[p], r_hi[p], 0x38d1b717u, pair_mask_b32);
        }
        #pragma unroll
        for (uint32_t p = 0u; p < kNumPairsPerRow; ++p) {
            asc_add_scalar(r_lo[p], r_lo[p], 0xfc1fffffu, pair_mask_b32);
            asc_add_scalar(r_hi[p], r_hi[p], 0xfc1fffffu, pair_mask_b32);
        }
        #pragma unroll
        for (uint32_t p = 0u; p < kNumPairsPerRow; ++p) {
            asc_add_scalar(cur[p], cur[p], 1.0f, pair_mask_b32);
            asc_and(r_lo[p], r_lo[p], exponent_mask, pair_mask_b32);
            asc_and(r_hi[p], r_hi[p], exponent_mask, pair_mask_b32);
        }

        // Phase 3: Row m VDIV interleaved with Row m-1 VDUP/VDUP_MERGE + direct u8 SF2 VSTS.
        auto& sc = reinterpret_cast<vector_uint32_t(&)[kNumPairsPerRow]>(gate);
        #pragma unroll
        for (uint32_t p = 0u; p < kNumPairsPerRow; ++p) {
            asc_div(cur[p], gate[p], cur[p], pair_mask_b32);
            asc_duplicate(sc[p], r_lo[p], group_mask_b32);
            asc_shiftright_scalar(r_lo[p], r_lo[p], 23, pair_mask_b32);
        }
        #pragma unroll
        for (uint32_t p = 0u; p < kNumPairsPerRow; ++p) {
            asc_duplicate_merge(sc[p], r_hi[p], high_group_mask_b32);
            asc_shiftright_scalar(r_hi[p], r_hi[p], 23, pair_mask_b32);
            asc_storealign_1st(out_sf_u8 + p * (2u * STORE_BLOCK_M),
                               reinterpret_cast<vector_uint8_t&>(r_lo[p]), 2u * pm);
        }
        #pragma unroll
        for (uint32_t p = 0u; p < kNumPairsPerRow; ++p) {
            asc_sub(sc[p], inv_scale_bias, sc[p], pair_mask_b32);
            asc_storealign_1st(out_sf_u8 + p * (2u * STORE_BLOCK_M),
                               reinterpret_cast<vector_uint8_t&>(r_hi[p]), 2u * pm + 1u);
        }

        // Phase 4: Row m VMUL(up)/VMUL(rw) interleaved with Row m-1 scale-mul + FP8 convert + X2 store.
        #pragma unroll
        for (uint32_t p = 0u; p < kNumPairsPerRow; ++p) {
            asc_mul(cur[p], cur[p], up[p], pair_mask_b32);
            asc_mul(prev[p], prev[p], reinterpret_cast<vector_float&>(sc[p]), pair_mask_b32);
        }
        #pragma unroll
        for (uint32_t p = 0u; p < kNumPairsPerRow; ++p) {
            vector_fp8_e4m3fn_t vfp8;
            asc_float2e4m3_rn_sat(vfp8, prev[p], pair_mask_b32, ASC_DISPERSE_FIRST_QUARTER);
            asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(out_row + p * kMxSfDivisor),
                                        reinterpret_cast<vector_uint32_t&>(vfp8), pair_mask_b32);
            if constexpr (kApplyRouteWeight) {
                asc_mul(prev[p], cur[p], rw, pair_mask_b32);
            } else {
                prev[p] = cur[p];
            }
        }
    }

    // Epilogue: quantize final row (valid_m - 1).
    const uint32_t last = valid_m - 1u;
    auto* const out_last = out_base + last * (kBlockN / 2u);
    #pragma unroll
    for (uint32_t p = 0u; p < kNumPairsPerRow; ++p) {
        vector_uint32_t r_lo, r_hi, sc;
        asc_abs(reinterpret_cast<vector_float&>(r_lo), prev[p], pair_mask_b32);
        asc_reduce_max(r_hi, r_lo, high_group_mask_b32);
        asc_reduce_max(r_lo, r_lo, group_mask_b32);
        asc_max_scalar(r_lo, r_lo, 0x38d1b717u, pair_mask_b32);
        asc_max_scalar(r_hi, r_hi, 0x38d1b717u, pair_mask_b32);
        asc_add_scalar(r_lo, r_lo, 0xfc1fffffu, pair_mask_b32);
        asc_add_scalar(r_hi, r_hi, 0xfc1fffffu, pair_mask_b32);
        asc_and(r_lo, r_lo, exponent_mask, pair_mask_b32);
        asc_and(r_hi, r_hi, exponent_mask, pair_mask_b32);
        asc_duplicate(sc, r_lo, group_mask_b32);
        asc_duplicate_merge(sc, r_hi, high_group_mask_b32);
        asc_shiftright_scalar(r_lo, r_lo, 23, pair_mask_b32);
        asc_shiftright_scalar(r_hi, r_hi, 23, pair_mask_b32);
        asc_storealign_1st(out_sf_u8 + p * (2u * STORE_BLOCK_M),
                           reinterpret_cast<vector_uint8_t&>(r_lo), 2u * last);
        asc_storealign_1st(out_sf_u8 + p * (2u * STORE_BLOCK_M),
                           reinterpret_cast<vector_uint8_t&>(r_hi), 2u * last + 1u);
        asc_sub(sc, inv_scale_bias, sc, pair_mask_b32);
        asc_mul(prev[p], prev[p], reinterpret_cast<vector_float&>(sc), pair_mask_b32);
        vector_fp8_e4m3fn_t vfp8;
        asc_float2e4m3_rn_sat(vfp8, prev[p], pair_mask_b32, ASC_DISPERSE_FIRST_QUARTER);
        asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(out_last + p * kMxSfDivisor),
                                    reinterpret_cast<vector_uint32_t&>(vfp8), pair_mask_b32);
    }
}

// Ascend A5 V0 SwiGLU + MXFP8 quantization tile engine.
// Processes one slice (s, a) in tiles of kTileM rows with 2-stage UB double buffering:
//   ub_gu[2]    : 2 * kTileM * 512 * 2 B  (BF16 gate[0..255] + up[256..511])
//   ub_x2[2]    : 2 * kTileM * 256 * 1 B  (E4M3FN quantized activation)
//   ub_sf[2]    : 2 * 4 * kTileM * 2 B    (int16 packed UE8M0 scale pairs)
//   ub_row_raw  : 2560 B                  (raw 20 B RowDesc AoS for [0..valid-1], 256 B aligned)
//   ub_alpha    : 512 B                   (extracted FP32 alpha[0..127], 256 B aligned)
template <uint32_t kTileM = 32u>
struct SwigluTileEngine {
    static_assert(kTileM == 32u || kTileM == 64u, "kTileM must be 32 or 64 (multiple of 16, divisor of 128)");
    static_assert(kBlockM % kTileM == 0u);
    static_assert(kBlockN == 512u);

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
    static constexpr PipeEvent<PIPE_MTE2, PIPE_S> kMte2Retire{3u};
    static constexpr PipeEvent<PIPE_MTE3, PIPE_S> kMte3Retire{3u};

    bool cached_alpha_valid = false;
    uint32_t cached_alpha_b = 0u;
    uint32_t cached_alpha_g = 0u;

    template <bool kEnableTrace = false, typename Recorder = void>
    __aicore__ inline void run_slice(
        const RunConfig& run,
        uint32_t b, uint32_t s, uint32_t g,
        uint32_t kind, uint32_t valid, uint32_t a,
        Recorder* trace = nullptr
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

        auto load_gu_tile = [&](uint32_t tile_idx, uint32_t stage_idx) __aicore__ {
            const uint32_t m0 = tile_idx * kTileM;
            const uint32_t tile_m = (valid - m0) < kTileM ? (valid - m0) : kTileM;
            const uint64_t gu_off = gu_elem_offset(s, a, m0, 0u, a_max);
            copy_gm_to_ub(ub_gu[stage_idx], gu_base + gu_off,
                          tile_m, kBlockN * sizeof(bfloat16_t),
                          kBlockN * sizeof(bfloat16_t), kBlockN * sizeof(bfloat16_t),
                          asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
            notify<PIPE_MTE2, PIPE_V>(kGuFull, stage_idx);
        };

        // Issue Row MTE2 load (if needed) immediately followed by GU Tile 0 MTE2 load so Row
        // vector extraction on PIPE_V overlaps with GU Tile 0 transfer on PIPE_MTE2.
        uint64_t t_ra0 = 0ull;
        if constexpr (kEnableTrace) {
            if (need_alpha_load && trace != nullptr) t_ra0 = trace->now();
        }
        if (need_alpha_load) {
            const uint32_t raw_bytes = static_cast<uint32_t>(
                aligned(static_cast<uint64_t>(valid) * kRowDescBytes, static_cast<uint64_t>(kDataBlockBytes)));
            auto* const row_gm = reinterpret_cast<__gm__ uint8_t*>(
                row_desc_ptr(run.workspace_base, run.regions, s, 0u));
            copy_gm_to_ub(ub_row_raw, row_gm, 1u, raw_bytes, raw_bytes, raw_bytes,
                          asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
            notify<PIPE_MTE2, PIPE_V>(kRowLoadDone);
        }

        // Prologue: issue MTE2 load for tile 0 right away.
        load_gu_tile(0u, 0u);

        // Extract alpha on PIPE_V while GU Tile 0 is in flight on PIPE_MTE2.
        if (need_alpha_load) {
            wait<PIPE_MTE2, PIPE_V>(kRowLoadDone);
            vf_extract_row_alpha(reinterpret_cast<__ubuf__ uint32_t*>(ub_row_raw.ptr()),
                                 reinterpret_cast<__ubuf__ uint32_t*>(ub_alpha.ptr()),
                                 valid);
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
            const uint32_t st = tile & 1u;
            const uint32_t m0 = tile * kTileM;
            const uint32_t tile_m = (valid - m0) < kTileM ? (valid - m0) : kTileM;

            // Prefetch next tile into the alternate UB stage while computing current tile.
            if (tile + 1u < num_tiles) {
                const uint32_t next_st = (tile + 1u) & 1u;
                if (tile + 1u >= kNumStages) {
                    wait<PIPE_V, PIPE_MTE2>(kGuEmpty, next_st);
                }
                load_gu_tile(tile + 1u, next_st);
            }

            // Compute current tile on PIPE_V.
            wait<PIPE_MTE2, PIPE_V>(kGuFull, st);
            if (tile >= kNumStages) {
                wait<PIPE_MTE3, PIPE_V>(kOutEmpty, st);
            }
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
            if (tile + kNumStages < num_tiles) {
                notify<PIPE_V, PIPE_MTE2>(kGuEmpty, st);
            }
            notify<PIPE_V, PIPE_MTE3>(kOutFull, st);

            // Store X2 and SF2 for current tile on PIPE_MTE3 using MM-003 fixed Jmax strides.
            wait<PIPE_V, PIPE_MTE3>(kOutFull, st);
            auto* const dst_x2 = reinterpret_cast<__gm__ float8_e4m3_t*>(
                x2_base + x2_byte_offset(s, m0, a, 0u, j_max));
            auto* const dst_sf = reinterpret_cast<__gm__ int16_t*>(
                sf2_base + sf2_byte_offset(s, a, 0u, m0, j_max));

            copy_ub_to_gm(dst_x2, ub_x2[st], tile_m, kNumOutCols, j_max, kWriteThroughShare);
            copy_ub_to_gm(dst_sf, ub_sf[st], kNumSFPairs, tile_m,
                          static_cast<uint64_t>(kBlockM) * sizeof(int16_t), kWriteThroughShare);

            if (tile + kNumStages < num_tiles) {
                notify<PIPE_MTE3, PIPE_V>(kOutEmpty, st);
            }
        }
        uint64_t t_rp0 = 0ull;
        if constexpr (kEnableTrace) {
            if (trace != nullptr) {
                t_rp0 = trace->now();
                trace->record(t_tp0, t_rp0, SwigluTraceKind::kTilePipe, b, a, valid);
            }
        }

        // MM-002 dual retirement before publishing ActReady[s, a] = g:
        //   1) PIPE_MTE3 -> PIPE_S ensures X2 and all 4 SF2 pairs are written;
        //   2) PIPE_MTE2 -> PIPE_S ensures all GU and Row reads for this slice have retired.
        notify<PIPE_MTE3, PIPE_S>(kMte3Retire);
        wait<PIPE_MTE3, PIPE_S>(kMte3Retire);
        notify<PIPE_MTE2, PIPE_S>(kMte2Retire);
        wait<PIPE_MTE2, PIPE_S>(kMte2Retire);

        const uint64_t act_idx = act_ready_flat_idx(s, a, a_max);
        release_signal_after_pipe_s(signal_ptr(run.workspace_base, run.regions.act_ready, act_idx), g);
        if constexpr (kEnableTrace) {
            if (trace != nullptr) {
                const uint64_t t_end = trace->now();
                trace->record(t_rp0, t_end, SwigluTraceKind::kRetirePub, b, a, valid);
                trace->record(t_slice0, t_end, SwigluTraceKind::kSlice, b, a, valid);
            }
        }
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
