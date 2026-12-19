#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// Bit-exact CPU reference implementation of MegaMoE V0 SwiGLU + MXFP8 (E4M3FN + UE8M0)
// matching deep_gemm/include/deep_gemm/simd/mega_moe.hpp::vf_swiglu_quant.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#include <deep_gemm/megamoe_pooled/common.hpp>

namespace deep_gemm::megamoe_pooled::test_ref {

inline float u32_to_f32(uint32_t bits) {
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline uint32_t f32_to_u32(float f) {
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(bits));
    return bits;
}

inline float bf16_to_f32(uint16_t bf16) {
    return u32_to_f32(static_cast<uint32_t>(bf16) << 16);
}

inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t bits = f32_to_u32(f);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

// IEEE/OCP FP8 E4M3FN (bias=7, max finite = 448.0 -> 0x7e, no infinity) round-to-nearest-even + saturate.
inline uint8_t f32_to_e4m3fn_rn_sat(float x) {
    const uint32_t bits = f32_to_u32(x);
    const uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
    const uint32_t abs_bits = bits & 0x7fffffffu;

    // NaN -> E4M3FN canonical NaN (0x7f | sign)
    if (abs_bits > 0x7f800000u) {
        return static_cast<uint8_t>(sign | 0x7fu);
    }
    const float ax = u32_to_f32(abs_bits);
    if (ax >= 448.0f) {
        return static_cast<uint8_t>(sign | 0x7eu);
    }
    if (ax == 0.0f) {
        return sign;
    }

    // Enumerate exact representable non-negative E4M3FN values (only 127 finite codes: 0x00..0x7e)
    // and pick nearest with ties-to-even for guaranteed exact IEEE RNE semantics across all subnormals.
    uint8_t best_code = 0u;
    float best_dist = std::numeric_limits<float>::infinity();
    for (uint8_t code = 0u; code <= 0x7eu; ++code) {
        const uint32_t e = (code >> 3) & 0xfu;
        const uint32_t m = code & 0x7u;
        float val = 0.0f;
        if (e == 0u) {
            val = std::ldexp(static_cast<float>(m), -9);  // m * 2^-9
        } else {
            val = std::ldexp(1.0f + static_cast<float>(m) / 8.0f, static_cast<int>(e) - 7);
        }
        const float dist = std::fabs(ax - val);
        if (dist < best_dist || (dist == best_dist && ((code & 1u) == 0u))) {
            best_dist = dist;
            best_code = code;
        }
    }
    return static_cast<uint8_t>(sign | best_code);
}

inline float e4m3fn_to_f32(uint8_t code) {
    const float sign = (code & 0x80u) ? -1.0f : 1.0f;
    const uint32_t mag = code & 0x7fu;
    if (mag == 0x7fu) return std::numeric_limits<float>::quiet_NaN();
    const uint32_t e = (mag >> 3) & 0xfu;
    const uint32_t m = mag & 0x7u;
    if (e == 0u) return sign * std::ldexp(static_cast<float>(m), -9);
    return sign * std::ldexp(1.0f + static_cast<float>(m) / 8.0f, static_cast<int>(e) - 7);
}

// Compute exact UE8M0 scale byte and inverse FP32 multiplier matching vf_swiglu_quant.
inline uint8_t compute_ue8m0_scale(float amax, float& inv_scale_out) {
    uint32_t bits = f32_to_u32(std::fabs(amax));
    if (bits < 0x38d1b717u) bits = 0x38d1b717u;  // max(amax, 1e-4)
    bits += 0x001fffffu;                          // carry when significand > 1.75
    bits &= 0x7f800000u;
    bits = static_cast<uint32_t>(static_cast<int32_t>(bits) - 0x04000000);  // exp -= 8
    if (bits > 0x7f000000u) bits = 0x7f000000u;
    const uint32_t inv_bits = 0x7f000000u - bits;
    inv_scale_out = u32_to_f32(inv_bits);
    return static_cast<uint8_t>(bits >> 23);
}

// Reference SwiGLU + MXFP8 quantization for one slice (s, a) directly operating on workspace GM buffer.
inline void swiglu_quant_slice_ref(
    const RunConfig& run, uint32_t s, uint32_t kind, uint32_t valid, uint32_t a,
    uint8_t* x2_out_ws_base, uint8_t* sf2_out_ws_base
) {
    const bool is_shared = (kind == static_cast<uint32_t>(BlockKind::kShared));
    const uint32_t a_max = run.shape.a_max();
    const uint32_t j_max = run.shape.j_max();
    const float lc = run.activation_clamp;

    const auto* gu_base = reinterpret_cast<const uint16_t*>(run.workspace_base + run.regions.gu.offset);
    const auto* rows = reinterpret_cast<const RowDesc*>(
        run.workspace_base + run.regions.row_desc.offset + static_cast<uint64_t>(s) * kRowSlotBytes);

    for (uint32_t m = 0u; m < valid; ++m) {
        const float alpha = is_shared ? 1.0f : rows[m].alpha;
        const uint64_t gu_row = gu_elem_offset(s, a, m, 0u, a_max);
        float z[kBlockN / 2u];

        for (uint32_t c = 0u; c < kBlockN / 2u; ++c) {
            float gate = bf16_to_f32(gu_base[gu_row + c]);
            float up = bf16_to_f32(gu_base[gu_row + (kBlockN / 2u) + c]);
            if (gate > lc) gate = lc;
            if (up > lc) up = lc;
            if (up < -lc) up = -lc;
            const float v = (gate / (1.0f + std::exp(-gate))) * up;
            z[c] = is_shared ? v : (v * alpha);
        }

        for (uint32_t p = 0u; p < (kBlockN / 2u) / kMxSfDivisor; ++p) {
            uint8_t sf_bytes[2] = {0u, 0u};
            for (uint32_t half = 0u; half < 2u; ++half) {
                const uint32_t c0 = p * kMxSfDivisor + half * kMxGroupSize;
                float amax = 0.0f;
                for (uint32_t i = 0u; i < kMxGroupSize; ++i) {
                    const float av = std::fabs(z[c0 + i]);
                    if (av > amax) amax = av;
                }
                float inv_scale = 1.0f;
                sf_bytes[half] = compute_ue8m0_scale(amax, inv_scale);
                for (uint32_t i = 0u; i < kMxGroupSize; ++i) {
                    const uint8_t fp8 = f32_to_e4m3fn_rn_sat(z[c0 + i] * inv_scale);
                    const uint64_t x2_off = x2_byte_offset(s, m, a, c0 + i, j_max);
                    x2_out_ws_base[x2_off] = fp8;
                }
            }
            const uint16_t packed = static_cast<uint16_t>(sf_bytes[0]) |
                                    (static_cast<uint16_t>(sf_bytes[1]) << 8);
            const uint64_t sf_off = sf2_byte_offset(s, a, p, m, j_max);
            std::memcpy(sf2_out_ws_base + sf_off, &packed, sizeof(packed));
        }
    }
}

}  // namespace deep_gemm::megamoe_pooled::test_ref
