// Copyright (c) 2026, DeepGEMM Ascend contributors.
// MegaMoE v2 Stage 2 Ascend A5 single-card ACL host verification & benchmark runner
// for true-kernel 3-pool integration: ② Weights + ③ GMM + ④ SwiGLU.
//
// Build on Ascend A5 host (CANN 9.3.0):
//   g++ -std=c++20 -O2 -Ideep_gemm/include -I"${ASCEND_HOME_PATH}/include" \
//     tests/megamoe_pooled/wgs_stage2_npu_host.cpp \
//     -L"${ASCEND_HOME_PATH}/lib64" -lascendcl -o /tmp/wgs_stage2_npu_host
//
// Run on idle NPU (e.g. device 0):
//   /tmp/wgs_stage2_npu_host /tmp/wgs_stage2_npu.o 0 [func|bench|all|unified|skewed [legacy.o]|stage1|stage1-skewed|stage1-tail [previous.o [wave0.o [paired.o]]]]

#include <acl/acl.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include <deep_gemm/megamoe_pooled/common.hpp>
#include <deep_gemm/megamoe_pooled/gmm/gmm_scheduler.hpp>
#include <deep_gemm/megamoe_pooled/weights/config.hpp>
#include "swiglu_ref.hpp"

using namespace deep_gemm::megamoe_pooled;
using namespace deep_gemm::megamoe_pooled::test_ref;

namespace {

#define ACL_CHECK(call)                                                                      \
    do {                                                                                     \
        const auto st__ = (call);                                                            \
        if (st__ != ACL_SUCCESS) {                                                           \
            std::fprintf(stderr, "ACL error %d at %s:%d: %s\n", static_cast<int>(st__),      \
                         __FILE__, __LINE__, #call);                                         \
            const char* msg__ = aclGetRecentErrMsg();                                        \
            if (msg__) std::fprintf(stderr, "%.2000s\n", msg__);                             \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

#define CHECK(cond)                                                                          \
    do {                                                                                     \
        if (!(cond)) {                                                                       \
            std::fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, __LINE__, #cond);          \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

// Dual-domain PoolMap:
// - 32 AIC -> Pool G (0..31)
// - 16 AIV0 on AIC 0..7 + 16..23 -> Pool W (0..15)
// - ns AIV1 balanced across Domain 0 & Domain 1 -> Pool S (0..ns-1)
// - Optional 1 AIV0 on AIC 8 -> Pool D (0) for Abort injection
PoolMap make_wgs_dual_domain_pool_map(uint32_t ng, uint32_t nw, uint32_t ns, bool enable_abort_d = false) {
    PoolMap pm{};
    for (uint32_t i = 0u; i < kMaxAICores; ++i) {
        pm.aic_pool[i] = static_cast<uint32_t>(PoolId::kDisabled);
        pm.aic_local_id[i] = kNone;
    }
    for (uint32_t i = 0u; i < kMaxAIVCores; ++i) {
        pm.aiv_pool[i] = static_cast<uint32_t>(PoolId::kDisabled);
        pm.aiv_local_id[i] = kNone;
    }
    pm.pool_size[static_cast<uint32_t>(PoolId::kG)] = ng;
    for (uint32_t i = 0u; i < ng; ++i) {
        pm.aic_pool[i] = static_cast<uint32_t>(PoolId::kG);
        pm.aic_local_id[i] = i;
    }

    // Place W strictly on distinct AICs' AIV0 (sub=0), balanced across domains [0..15] and [16..31]
    const uint32_t w_half = nw / 2u;
    uint32_t w_lid = 0u;
    for (uint32_t c = 0u; c < w_half; ++c) {
        const uint32_t aiv = 2u * c;
        pm.aiv_pool[aiv] = static_cast<uint32_t>(PoolId::kW);
        pm.aiv_local_id[aiv] = w_lid++;
    }
    for (uint32_t c = 0u; c < nw - w_half; ++c) {
        const uint32_t aiv = 2u * (16u + c);
        pm.aiv_pool[aiv] = static_cast<uint32_t>(PoolId::kW);
        pm.aiv_local_id[aiv] = w_lid++;
    }
    pm.pool_size[static_cast<uint32_t>(PoolId::kW)] = w_lid;

    // Place S on AIV1 (sub=1), balanced across domains [0..15] and [16..31]
    const uint32_t s_half = ns / 2u;
    uint32_t s_lid = 0u;
    for (uint32_t c = 0u; c < s_half; ++c) {
        const uint32_t aiv = 2u * c + 1u;
        pm.aiv_pool[aiv] = static_cast<uint32_t>(PoolId::kS);
        pm.aiv_local_id[aiv] = s_lid++;
    }
    for (uint32_t c = 0u; c < ns - s_half; ++c) {
        const uint32_t aiv = 2u * (16u + c) + 1u;
        pm.aiv_pool[aiv] = static_cast<uint32_t>(PoolId::kS);
        pm.aiv_local_id[aiv] = s_lid++;
    }
    pm.pool_size[static_cast<uint32_t>(PoolId::kS)] = s_lid;

    if (enable_abort_d) {
        const uint32_t d_aiv = 2u * 15u;  // AIC 15, sub=0 (unused by W when nw <= 16)
        pm.aiv_pool[d_aiv] = static_cast<uint32_t>(PoolId::kD);
        pm.aiv_local_id[d_aiv] = 0u;
        pm.pool_size[static_cast<uint32_t>(PoolId::kD)] = 1u;
    }
    return pm;
}

static inline float ue8m0_to_f32(uint8_t exp_byte) {
    if (exp_byte == 255u) return 0.0f;
    return std::ldexp(1.0f, static_cast<int>(exp_byte) - 127);
}

static inline uint8_t unpack_fp4_to_fp8(uint8_t nibble) {
    return static_cast<uint8_t>(((nibble & 8u) << 4) | ((nibble & 7u) << 2));
}

static void set_w4_elem(uint8_t* w4_expert, uint32_t K, uint32_t d, uint32_t c, uint8_t nibble) {
    const uint32_t n = c / kBlockN;
    const uint32_t c_in = c % kBlockN;
    const uint32_t k32 = d / 32u;
    const uint32_t d_in = d % 32u;
    const uint64_t off = w4_k32_slice_byte_offset(n, k32, K) +
                         static_cast<uint64_t>(c_in) * 16u + (d_in / 2u);
    if ((d_in & 1u) == 0u) {
        w4_expert[off] = static_cast<uint8_t>((w4_expert[off] & 0xf0u) | (nibble & 0x0fu));
    } else {
        w4_expert[off] = static_cast<uint8_t>((w4_expert[off] & 0x0fu) | ((nibble & 0x0fu) << 4));
    }
}

struct BlockSpec {
    uint32_t kind;
    uint32_t expert;
    uint32_t first;
    uint32_t valid;
    std::vector<float> alphas;
};

// CPU golden reference for full W -> GMM1 -> SwiGLU -> GMM2 pipeline on a block.
static void compute_golden_block_z(
    const RunConfig& host_run,
    const std::vector<uint8_t>& h_input_x,
    const std::vector<uint16_t>& h_input_x_sf,
    const std::vector<uint8_t>& h_w4_l1,
    const std::vector<uint16_t>& h_wsf_l1,
    const std::vector<uint8_t>& h_w4_l2,
    const std::vector<uint16_t>& h_wsf_l2,
    const std::vector<uint8_t>& h_shared_w1,
    const std::vector<uint16_t>& h_shared_wsf1,
    const std::vector<uint8_t>& h_shared_w2,
    const std::vector<uint16_t>& h_shared_wsf2,
    const BlockSpec& sp,
    uint32_t s,
    std::vector<float>& out_z  // [valid, H]
) {
    const uint32_t H = host_run.shape.hidden;
    const uint32_t I = host_run.shape.intermediate_hidden;
    const bool is_shared = (sp.kind == static_cast<uint32_t>(BlockKind::kShared));
    const uint32_t J = is_shared ? host_run.shape.shared_intermediate() : I;
    const uint32_t num_a = J / (kBlockN / 2u);
    const uint32_t O = H / kBlockN;

    // 1. Expand routed W1/W2 (or use shared FP8 directly)
    std::vector<uint8_t> w1_fp8, w2_fp8;
    const uint8_t* w1_ptr = nullptr;
    const uint8_t* w2_ptr = nullptr;
    const uint16_t* wsf1_ptr = nullptr;
    const uint16_t* wsf2_ptr = nullptr;
    uint32_t wsf_exp = 0u;

    if (is_shared) {
        w1_ptr = h_shared_w1.data();
        w2_ptr = h_shared_w2.data();
        wsf1_ptr = h_shared_wsf1.data();
        wsf2_ptr = h_shared_wsf2.data();
    } else {
        const uint64_t w1_in_bytes = static_cast<uint64_t>(I) * H;
        w1_fp8.resize(w1_in_bytes * 2u);
        const uint8_t* src1 = h_w4_l1.data() + w4_l1_expert_byte_offset(sp.expert, H, I);
        for (uint64_t i = 0u; i < w1_in_bytes; ++i) {
            w1_fp8[2u * i] = unpack_fp4_to_fp8(src1[i] & 0x0fu);
            w1_fp8[2u * i + 1u] = unpack_fp4_to_fp8((src1[i] >> 4) & 0x0fu);
        }
        const uint64_t w2_in_bytes = static_cast<uint64_t>(H) * (I / 2u);
        w2_fp8.resize(w2_in_bytes * 2u);
        const uint8_t* src2 = h_w4_l2.data() + w4_l2_expert_byte_offset(sp.expert, H, I);
        for (uint64_t i = 0u; i < w2_in_bytes; ++i) {
            w2_fp8[2u * i] = unpack_fp4_to_fp8(src2[i] & 0x0fu);
            w2_fp8[2u * i + 1u] = unpack_fp4_to_fp8((src2[i] >> 4) & 0x0fu);
        }
        w1_ptr = w1_fp8.data();
        w2_ptr = w2_fp8.data();
        wsf1_ptr = h_wsf_l1.data();
        wsf2_ptr = h_wsf_l2.data();
        wsf_exp = sp.expert;
    }

    // 2. GMM1: X1[valid, H] x W1[2J, H]^T -> GU_bf16[num_a, valid, 512]
    std::vector<uint16_t> gu_bf16(static_cast<size_t>(num_a) * sp.valid * kBlockN, 0u);
    const uint8_t* x1_ws = region_ptr<const uint8_t>(host_run.workspace_base, host_run.regions.x1, 0u);
    const uint16_t* sf1_ws = region_ptr<const uint16_t>(host_run.workspace_base, host_run.regions.sf1, 0u);

    for (uint32_t a = 0u; a < num_a; ++a) {
        std::vector<float> acc(static_cast<size_t>(sp.valid) * kBlockN, 0.0f);
        for (uint32_t k_blk = 0u; k_blk < H / kBlockK; ++k_blk) {
            const uint8_t* w_tile = w1_ptr + weight_tile_byte_offset(a, k_blk, H);
            for (uint32_t g32 = 0u; g32 < 8u; ++g32) {
                const uint32_t d0 = k_blk * kBlockK + g32 * 32u;
                const uint32_t sf_pair = d0 / 64u;
                const uint32_t sf_hi = (d0 / 32u) & 1u;
                const uint16_t* wsf_row = wsf1_ptr + wsf_slice_elem_offset(wsf_exp, num_a, H, a, sf_pair);
                float ws[kBlockN];
                for (uint32_t c = 0u; c < kBlockN; ++c) {
                    ws[c] = ue8m0_to_f32(static_cast<uint8_t>(sf_hi ? (wsf_row[c] >> 8) : (wsf_row[c] & 0xffu)));
                }
                const uint8_t* w_g32 = w_tile + static_cast<uint64_t>(g32) * kBlockN * 32u;
                for (uint32_t m = 0u; m < sp.valid; ++m) {
                    const uint8_t* x_row = is_shared
                                               ? (h_input_x.data() + static_cast<size_t>(sp.first + m) * H + d0)
                                               : (x1_ws + x1_byte_offset(s, m, d0, H));
                    const uint16_t xsf_val = is_shared
                                                 ? h_input_x_sf[static_cast<size_t>(sp.first + m) * (H / 64u) + sf_pair]
                                                 : sf1_ws[sf1_elem_offset(s, m, sf_pair, H)];
                    const float xs = ue8m0_to_f32(static_cast<uint8_t>(sf_hi ? (xsf_val >> 8) : (xsf_val & 0xffu)));
                    float xf[32];
                    for (uint32_t i = 0u; i < 32u; ++i) xf[i] = e4m3fn_to_f32(x_row[i]) * xs;
                    for (uint32_t c = 0u; c < kBlockN; ++c) {
                        float dot = 0.0f;
                        const uint8_t* wc = w_g32 + static_cast<uint64_t>(c) * 32u;
                        for (uint32_t i = 0u; i < 32u; ++i) dot += xf[i] * e4m3fn_to_f32(wc[i]);
                        acc[static_cast<size_t>(m) * kBlockN + c] += dot * ws[c];
                    }
                }
            }
        }
        for (uint32_t m = 0u; m < sp.valid; ++m) {
            for (uint32_t c = 0u; c < kBlockN; ++c) {
                gu_bf16[(static_cast<size_t>(a) * sp.valid + m) * kBlockN + c] =
                    f32_to_bf16_rne(acc[static_cast<size_t>(m) * kBlockN + c]);
            }
        }
    }

    // 3. SwiGLU + MXFP8 quant
    std::vector<uint8_t> x2_q(static_cast<size_t>(sp.valid) * J, 0u);
    std::vector<uint16_t> sf2_q(static_cast<size_t>(J / 64u) * sp.valid, 0u);
    const float lc = host_run.activation_clamp;
    for (uint32_t a = 0u; a < num_a; ++a) {
        for (uint32_t m = 0u; m < sp.valid; ++m) {
            const float alpha = is_shared ? 1.0f : (m < sp.alphas.size() ? sp.alphas[m] : 1.0f);
            const uint16_t* gu_row = gu_bf16.data() + (static_cast<size_t>(a) * sp.valid + m) * kBlockN;
            float zval[256];
            for (uint32_t c = 0u; c < 256u; ++c) {
                float gate = bf16_to_f32(gu_row[c]);
                float up = bf16_to_f32(gu_row[256u + c]);
                if (gate > lc) gate = lc;
                if (up > lc) up = lc;
                if (up < -lc) up = -lc;
                const float v = (gate / (1.0f + std::exp(-gate))) * up;
                zval[c] = is_shared ? v : (v * alpha);
            }
            for (uint32_t p = 0u; p < 4u; ++p) {
                uint8_t sb[2] = {0u, 0u};
                for (uint32_t half = 0u; half < 2u; ++half) {
                    const uint32_t c0 = p * 64u + half * 32u;
                    float amax = 0.0f;
                    for (uint32_t i = 0u; i < 32u; ++i) amax = std::max(amax, std::fabs(zval[c0 + i]));
                    float inv_s = 1.0f;
                    sb[half] = compute_ue8m0_scale(amax, inv_s);
                    for (uint32_t i = 0u; i < 32u; ++i) {
                        x2_q[static_cast<size_t>(m) * J + a * 256u + c0 + i] =
                            f32_to_e4m3fn_rn_sat(zval[c0 + i] * inv_s);
                    }
                }
                sf2_q[static_cast<size_t>(a * 4u + p) * sp.valid + m] =
                    static_cast<uint16_t>(sb[0]) | (static_cast<uint16_t>(sb[1]) << 8);
            }
        }
    }

    // 4. GMM2: X2[valid, J] x W2[H, J]^T -> Z[valid, H]
    out_z.assign(static_cast<size_t>(sp.valid) * H, 0.0f);
    for (uint32_t j = 0u; j < O; ++j) {
        std::vector<float> acc(static_cast<size_t>(sp.valid) * kBlockN, 0.0f);
        for (uint32_t a = 0u; a < num_a; ++a) {
            const uint8_t* w_tile = w2_ptr + weight_tile_byte_offset(j, a, J);
            for (uint32_t g32 = 0u; g32 < 8u; ++g32) {
                const uint32_t d0 = a * 256u + g32 * 32u;
                const uint32_t sf_pair = d0 / 64u;
                const uint32_t sf_hi = (d0 / 32u) & 1u;
                const uint16_t* wsf_row = wsf2_ptr + wsf_slice_elem_offset(wsf_exp, O, J, j, sf_pair);
                float ws[kBlockN];
                for (uint32_t c = 0u; c < kBlockN; ++c) {
                    ws[c] = ue8m0_to_f32(static_cast<uint8_t>(sf_hi ? (wsf_row[c] >> 8) : (wsf_row[c] & 0xffu)));
                }
                const uint8_t* w_g32 = w_tile + static_cast<uint64_t>(g32) * kBlockN * 32u;
                for (uint32_t m = 0u; m < sp.valid; ++m) {
                    const uint8_t* x_row = x2_q.data() + static_cast<size_t>(m) * J + d0;
                    const uint16_t xsf_val = sf2_q[static_cast<size_t>(sf_pair) * sp.valid + m];
                    const float xs = ue8m0_to_f32(static_cast<uint8_t>(sf_hi ? (xsf_val >> 8) : (xsf_val & 0xffu)));
                    float xf[32];
                    for (uint32_t i = 0u; i < 32u; ++i) xf[i] = e4m3fn_to_f32(x_row[i]) * xs;
                    for (uint32_t c = 0u; c < kBlockN; ++c) {
                        float dot = 0.0f;
                        const uint8_t* wc = w_g32 + static_cast<uint64_t>(c) * 32u;
                        for (uint32_t i = 0u; i < 32u; ++i) dot += xf[i] * e4m3fn_to_f32(wc[i]);
                        acc[static_cast<size_t>(m) * kBlockN + c] += dot * ws[c];
                    }
                }
            }
        }
        for (uint32_t m = 0u; m < sp.valid; ++m) {
            for (uint32_t c = 0u; c < kBlockN; ++c) {
                out_z[static_cast<size_t>(m) * H + j * kBlockN + c] =
                    bf16_to_f32(f32_to_bf16_rne(acc[static_cast<size_t>(m) * kBlockN + c]));
            }
        }
    }
}

struct DeviceWgsContext {
    RunConfig host_cfg{};
    RunConfig dev_cfg{};
    std::vector<uint8_t> h_ws;
    std::vector<uint8_t> h_input_x;
    std::vector<uint16_t> h_input_x_sf;
    std::vector<uint8_t> h_w4_l1;
    std::vector<uint16_t> h_wsf_l1;
    std::vector<uint8_t> h_w4_l2;
    std::vector<uint16_t> h_wsf_l2;
    std::vector<uint8_t> h_shared_w1;
    std::vector<uint16_t> h_shared_wsf1;
    std::vector<uint8_t> h_shared_w2;
    std::vector<uint16_t> h_shared_wsf2;

    void* d_ws = nullptr;
    void* d_input_x = nullptr;
    void* d_input_x_sf = nullptr;
    void* d_w4_l1 = nullptr;
    void* d_wsf_l1 = nullptr;
    void* d_w4_l2 = nullptr;
    void* d_wsf_l2 = nullptr;
    void* d_shared_w1 = nullptr;
    void* d_shared_wsf1 = nullptr;
    void* d_shared_w2 = nullptr;
    void* d_shared_wsf2 = nullptr;

    void allocate(uint32_t L, uint32_t F, uint32_t T, uint32_t Tmax, uint32_t H, uint32_t I,
                  uint32_t B, uint32_t ng, uint32_t nw, uint32_t ns, uint32_t epoch,
                  float clamp_val = 7.0f, bool enable_abort_d = false, uint32_t topk = 1u,
                  uint32_t sources = 1u) {
        ShapeConfig sh{};
        sh.num_ranks = sources;
        sh.rank = 0u;
        sh.num_experts = L * sources;
        sh.num_shared_experts = F;
        sh.num_tokens = T;
        sh.num_max_tokens_per_rank = Tmax;
        sh.num_topk = topk;
        sh.hidden = H;
        sh.intermediate_hidden = I;
        sh.num_block_slots = B;

        PoolPrivateSizes priv{};
        priv.g_private_bytes = gmm_private_bytes(B, L);
        priv.w_private_bytes = weights::required_w_private_bytes(nw, false);
        priv.s_private_bytes = kSwigluPrivateSyncBytes;

        RegionTable rt{};
        CHECK(build_region_table(sh, priv, rt));

        h_ws.assign(static_cast<size_t>(rt.total_bytes), 0u);
        ACL_CHECK(aclrtMalloc(&d_ws, static_cast<size_t>(rt.total_bytes), ACL_MEM_MALLOC_HUGE_FIRST));

        const size_t x_bytes = static_cast<size_t>(std::max(Tmax, 1u)) * H;
        const size_t xsf_elems = static_cast<size_t>(std::max(Tmax, 1u)) * (H / 64u);
        h_input_x.assign(x_bytes, 0u);
        h_input_x_sf.assign(xsf_elems, 0x7f7fu);
        ACL_CHECK(aclrtMalloc(&d_input_x, x_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
        ACL_CHECK(aclrtMalloc(&d_input_x_sf, xsf_elems * 2u, ACL_MEM_MALLOC_HUGE_FIRST));

        const size_t w4_l1_bytes = static_cast<size_t>(L) * I * H;
        const size_t wsf1_elems = static_cast<size_t>(L) * sh.a_routed() * (H / 64u) * kBlockN;
        const size_t w4_l2_bytes = static_cast<size_t>(L) * H * (I / 2u);
        const size_t wsf2_elems = static_cast<size_t>(L) * sh.num_z_slices() * (I / 64u) * kBlockN;
        h_w4_l1.assign(w4_l1_bytes, 0u);
        h_wsf_l1.assign(wsf1_elems, 0x8585u);  // 133 (+6)
        h_w4_l2.assign(w4_l2_bytes, 0u);
        h_wsf_l2.assign(wsf2_elems, 0x8585u);  // 133 (+6)
        ACL_CHECK(aclrtMalloc(&d_w4_l1, w4_l1_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
        ACL_CHECK(aclrtMalloc(&d_wsf_l1, wsf1_elems * 2u, ACL_MEM_MALLOC_HUGE_FIRST));
        ACL_CHECK(aclrtMalloc(&d_w4_l2, w4_l2_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
        ACL_CHECK(aclrtMalloc(&d_wsf_l2, wsf2_elems * 2u, ACL_MEM_MALLOC_HUGE_FIRST));

        if (F > 0u) {
            const size_t sw1_bytes = static_cast<size_t>(F) * 2u * I * H;
            const size_t swsf1_elems = static_cast<size_t>(sh.a_shared()) * (H / 64u) * kBlockN;
            const size_t sw2_bytes = static_cast<size_t>(F) * I * H;
            const size_t swsf2_elems = static_cast<size_t>(sh.num_z_slices()) * (F * I / 64u) * kBlockN;
            h_shared_w1.assign(sw1_bytes, 0u);
            h_shared_wsf1.assign(swsf1_elems, 0x7f7fu);
            h_shared_w2.assign(sw2_bytes, 0u);
            h_shared_wsf2.assign(swsf2_elems, 0x7f7fu);
            ACL_CHECK(aclrtMalloc(&d_shared_w1, sw1_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
            ACL_CHECK(aclrtMalloc(&d_shared_wsf1, swsf1_elems * 2u, ACL_MEM_MALLOC_HUGE_FIRST));
            ACL_CHECK(aclrtMalloc(&d_shared_w2, sw2_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
            ACL_CHECK(aclrtMalloc(&d_shared_wsf2, swsf2_elems * 2u, ACL_MEM_MALLOC_HUGE_FIRST));
        }

        host_cfg = RunConfig{};
        host_cfg.protocol_version = kProtocolVersion;
        host_cfg.epoch = epoch;
        host_cfg.shape = sh;
        host_cfg.pool_map = make_wgs_dual_domain_pool_map(ng, nw, ns, enable_abort_d);
        host_cfg.regions = rt;
        host_cfg.workspace_base = reinterpret_cast<uint64_t>(h_ws.data());
        host_cfg.workspace_bytes = rt.total_bytes;
        host_cfg.activation_clamp = clamp_val;
        host_cfg.gmm_dynamic_l2_evict = 1u;
        host_cfg.gmm_deferred_fix_publish = 1u;

        dev_cfg = host_cfg;
        dev_cfg.workspace_base = reinterpret_cast<uint64_t>(d_ws);
        dev_cfg.input_x = reinterpret_cast<uint64_t>(d_input_x);
        dev_cfg.input_x_sf = reinterpret_cast<uint64_t>(d_input_x_sf);
        dev_cfg.w4_l1 = reinterpret_cast<uint64_t>(d_w4_l1);
        dev_cfg.wsf_l1 = reinterpret_cast<uint64_t>(d_wsf_l1);
        dev_cfg.w4_l2 = reinterpret_cast<uint64_t>(d_w4_l2);
        dev_cfg.wsf_l2 = reinterpret_cast<uint64_t>(d_wsf_l2);
        if (F > 0u) {
            dev_cfg.shared_w1 = reinterpret_cast<uint64_t>(d_shared_w1);
            dev_cfg.shared_wsf1 = reinterpret_cast<uint64_t>(d_shared_wsf1);
            dev_cfg.shared_w2 = reinterpret_cast<uint64_t>(d_shared_w2);
            dev_cfg.shared_wsf2 = reinterpret_cast<uint64_t>(d_shared_wsf2);
        }

        const uint32_t mask = pool_mask(PoolId::kW) | pool_mask(PoolId::kG) | pool_mask(PoolId::kS) |
                              (enable_abort_d ? pool_mask(PoolId::kD) : 0u);
        validate_run_config(dev_cfg, false, mask);
    }

    void prepare_dispatch_snapshot(const std::vector<BlockSpec>& blocks, bool publish_xready = true) {
        zero_local_signals_host(h_ws.data(), host_cfg.regions);
        const uint32_t L = host_cfg.shape.local_experts();
        const uint32_t B = host_cfg.shape.num_block_slots;
        CHECK(blocks.size() <= B);

        std::vector<uint32_t> ecnt(L, 0u);
        for (uint32_t b = 0u; b < blocks.size(); ++b) {
            const auto& sp = blocks[b];
            const uint32_t s = block_slot(b, B);
            const uint32_t g = block_gen(b, B);
            auto* blk = block_desc_ptr(host_cfg.workspace_base + host_cfg.regions.block_desc.offset, s);
            blk->epoch = host_cfg.epoch;
            blk->b = b;
            blk->kind = sp.kind;
            blk->expert = sp.expert;
            blk->first = sp.first;
            blk->valid = sp.valid;

            auto* rows = row_desc_ptr(host_cfg.workspace_base, host_cfg.regions, s, 0u);
            for (uint32_t m = 0u; m < sp.valid; ++m) {
                rows[m].src_rank = 0u;
                rows[m].token = sp.first + m;
                const bool shared = sp.kind == static_cast<uint32_t>(BlockKind::kShared);
                rows[m].topk_pos = shared ? kNone : 0u;
                rows[m].return_id = shared ? kNone : b * kBlockM + m;
                if (!shared && host_cfg.shape.num_topk > 1u) {
                    // Simulate source ranks in a single-card dispatch snapshot.
                    const uint32_t tmax = host_cfg.shape.num_max_tokens_per_rank;
                    rows[m].src_rank = rows[m].token / tmax;
                    rows[m].token %= tmax;
                    CHECK(rows[m].src_rank < host_cfg.shape.num_ranks);
                    rows[m].topk_pos = sp.expert;
                    rows[m].return_id = sp.expert * host_cfg.shape.num_max_tokens_per_rank + rows[m].token;
                }
                rows[m].alpha = (sp.kind == static_cast<uint32_t>(BlockKind::kShared))
                                    ? 1.0f
                                    : (m < sp.alphas.size() ? sp.alphas[m] : 1.0f);
            }
            if (sp.kind == static_cast<uint32_t>(BlockKind::kRouted)) ++ecnt[sp.expert];
            *signal_ptr(host_cfg.workspace_base, host_cfg.regions.plan_ready, s) = g;
            if (publish_xready) {
                const auto& desc = block_slot_ptr(host_cfg.workspace_base, host_cfg.regions, s)->desc;
                const uint64_t input = wsg_pack_input(g, desc.expert, desc.first, desc.valid);
                auto* word = wsg_input_ptr(host_cfg.workspace_base, host_cfg.regions.g_private, s);
                if (unified_wsg_eligible(dev_cfg)) *word = input;
                *signal_ptr(host_cfg.workspace_base, host_cfg.regions.x_ready, s) = g;
            }
        }
        for (uint32_t e = 0u; e < L; ++e) {
            auto* ec = expert_count_slot_ptr(host_cfg.workspace_base, host_cfg.regions, e);
            ec->count = ecnt[e];
            ec->ready_epoch = host_cfg.epoch;
        }
        *signal_ptr(host_cfg.workspace_base, host_cfg.regions.nblocks, 0u) = static_cast<uint32_t>(blocks.size());
        *signal_ptr(host_cfg.workspace_base, host_cfg.regions.d_end, 0u) = host_cfg.epoch;
    }

    void upload_all(aclrtStream stream) {
        ACL_CHECK(aclrtMemcpyAsync(d_ws, h_ws.size(), h_ws.data(), h_ws.size(), ACL_MEMCPY_HOST_TO_DEVICE, stream));
        ACL_CHECK(aclrtMemcpyAsync(d_input_x, h_input_x.size(), h_input_x.data(), h_input_x.size(),
                                   ACL_MEMCPY_HOST_TO_DEVICE, stream));
        ACL_CHECK(aclrtMemcpyAsync(d_input_x_sf, h_input_x_sf.size() * 2u, h_input_x_sf.data(),
                                   h_input_x_sf.size() * 2u, ACL_MEMCPY_HOST_TO_DEVICE, stream));
        ACL_CHECK(aclrtMemcpyAsync(d_w4_l1, h_w4_l1.size(), h_w4_l1.data(), h_w4_l1.size(),
                                   ACL_MEMCPY_HOST_TO_DEVICE, stream));
        ACL_CHECK(aclrtMemcpyAsync(d_wsf_l1, h_wsf_l1.size() * 2u, h_wsf_l1.data(), h_wsf_l1.size() * 2u,
                                   ACL_MEMCPY_HOST_TO_DEVICE, stream));
        ACL_CHECK(aclrtMemcpyAsync(d_w4_l2, h_w4_l2.size(), h_w4_l2.data(), h_w4_l2.size(),
                                   ACL_MEMCPY_HOST_TO_DEVICE, stream));
        ACL_CHECK(aclrtMemcpyAsync(d_wsf_l2, h_wsf_l2.size() * 2u, h_wsf_l2.data(), h_wsf_l2.size() * 2u,
                                   ACL_MEMCPY_HOST_TO_DEVICE, stream));
        if (host_cfg.shape.num_shared_experts > 0u) {
            ACL_CHECK(aclrtMemcpyAsync(d_shared_w1, h_shared_w1.size(), h_shared_w1.data(), h_shared_w1.size(),
                                       ACL_MEMCPY_HOST_TO_DEVICE, stream));
            ACL_CHECK(aclrtMemcpyAsync(d_shared_wsf1, h_shared_wsf1.size() * 2u, h_shared_wsf1.data(),
                                       h_shared_wsf1.size() * 2u, ACL_MEMCPY_HOST_TO_DEVICE, stream));
            ACL_CHECK(aclrtMemcpyAsync(d_shared_w2, h_shared_w2.size(), h_shared_w2.data(), h_shared_w2.size(),
                                       ACL_MEMCPY_HOST_TO_DEVICE, stream));
            ACL_CHECK(aclrtMemcpyAsync(d_shared_wsf2, h_shared_wsf2.size() * 2u, h_shared_wsf2.data(),
                                       h_shared_wsf2.size() * 2u, ACL_MEMCPY_HOST_TO_DEVICE, stream));
        }
        ACL_CHECK(aclrtSynchronizeStream(stream));
    }

    void upload_dispatch_metadata_and_signals(aclrtStream stream) {
        auto copy_reg = [&](const RegionEntry& reg) {
            if (reg.bytes == 0u) return;
            ACL_CHECK(aclrtMemcpyAsync(static_cast<uint8_t*>(d_ws) + reg.offset, reg.bytes,
                                       h_ws.data() + reg.offset, reg.bytes,
                                       ACL_MEMCPY_HOST_TO_DEVICE, stream));
        };
        copy_reg(host_cfg.regions.block_desc);
        copy_reg(host_cfg.regions.row_desc);
        const uint64_t off = host_cfg.regions.local_signal_zero_begin;
        const uint64_t len = host_cfg.regions.local_signal_zero_bytes;
        ACL_CHECK(aclrtMemcpyAsync(static_cast<uint8_t*>(d_ws) + off, len, h_ws.data() + off, len,
                                   ACL_MEMCPY_HOST_TO_DEVICE, stream));
        ACL_CHECK(aclrtSynchronizeStream(stream));
    }

    void download_ws(aclrtStream stream) {
        ACL_CHECK(aclrtMemcpyAsync(h_ws.data(), h_ws.size(), d_ws, h_ws.size(), ACL_MEMCPY_DEVICE_TO_HOST, stream));
        ACL_CHECK(aclrtSynchronizeStream(stream));
    }

    void free_all() {
        auto freep = [](void*& p) {
            if (p) {
                aclrtFree(p);
                p = nullptr;
            }
        };
        freep(d_ws);
        freep(d_input_x);
        freep(d_input_x_sf);
        freep(d_w4_l1);
        freep(d_wsf_l1);
        freep(d_w4_l2);
        freep(d_wsf_l2);
        freep(d_shared_w1);
        freep(d_shared_wsf1);
        freep(d_shared_w2);
        freep(d_shared_wsf2);
    }
};

static void launch_kernel(aclrtFuncHandle fn, const RunConfig& dev_cfg, aclrtStream stream) {
    RunConfig arg = dev_cfg;
    ACL_CHECK(aclrtLaunchKernelWithHostArgs(fn, kMaxAICores, stream, nullptr, &arg, sizeof(arg), nullptr, 0u));
}

static void run_functional_tests(aclrtFuncHandle fn_wgs, aclrtFuncHandle fn_abort, aclrtStream stream) {
    const uint32_t H = 5120u, I = 2304u;

    // Case 1: README §6 Example #1 (all zero -> SF2 == 0x6969, Z == 0)
    {
        DeviceWgsContext ctx;
        ctx.allocate(1u, 0u, 1u, 1u, H, I, 4u, 32u, 16u, 18u, 7u, 7.0f);
        std::memset(region_ptr<uint8_t>(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.sf1, 0u),
                    0x7f, ctx.host_cfg.regions.sf1.bytes);
        std::vector<BlockSpec> blocks = {{0u, 0u, 0u, 1u, {0.5f}}};
        ctx.prepare_dispatch_snapshot(blocks);
        ctx.upload_all(stream);
        launch_kernel(fn_wgs, ctx.dev_cfg, stream);
        ACL_CHECK(aclrtSynchronizeStream(stream));
        ctx.download_ws(stream);

        CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.w_end, 0u) == 7u);
        CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.s_end, 0u) == 7u);
        CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.g_end, 0u) == 7u);
        CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.g_done, 0u) == 1u);
        CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.w1_free, 0u) == 1u);
        CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.w2_free, 0u) == 1u);
        const uint16_t* sf2 = region_ptr<const uint16_t>(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.sf2, 0u);
        CHECK(sf2[0] == 0x6969u);
        const uint16_t* z = region_ptr<const uint16_t>(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.z, 0u);
        for (uint32_t h = 0u; h < H; ++h) CHECK(z[h] == 0u);
        ctx.free_all();
        std::printf("[PASS] A5 Case 1: README §6 Example #1 (all-zero, SF2=0x6969, WEnd=SEnd=GEnd=7)\n");
    }

    // Case 2: README §6 Example #2 (unit channel, alpha=0.5, clamp=7 -> Z[0,0]==0.375)
    {
        DeviceWgsContext ctx;
        ctx.allocate(1u, 0u, 1u, 1u, H, I, 4u, 32u, 16u, 18u, 7u, 7.0f);
        std::memset(region_ptr<uint8_t>(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.sf1, 0u),
                    0x7f, ctx.host_cfg.regions.sf1.bytes);
        *region_ptr<uint8_t>(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.x1, 0u) = 0x38u;  // 1.0
        set_w4_elem(ctx.h_w4_l1.data(), H, 0u, 0u, 0x2u);
        set_w4_elem(ctx.h_w4_l1.data(), H, 0u, 256u, 0x2u);
        set_w4_elem(ctx.h_w4_l2.data(), I, 0u, 0u, 0x2u);

        std::vector<BlockSpec> blocks = {{0u, 0u, 0u, 1u, {0.5f}}};
        ctx.prepare_dispatch_snapshot(blocks);
        ctx.upload_all(stream);
        launch_kernel(fn_wgs, ctx.dev_cfg, stream);
        ACL_CHECK(aclrtSynchronizeStream(stream));
        ctx.download_ws(stream);

        CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.w_end, 0u) == 7u);
        CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.s_end, 0u) == 7u);
        CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.g_end, 0u) == 7u);
        const uint16_t* z = region_ptr<const uint16_t>(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.z, 0u);
        const float z0 = bf16_to_f32(z[0]);
        CHECK(z0 == 0.375f);
        for (uint32_t h = 1u; h < H; ++h) CHECK(z[h] == 0u);
        ctx.free_all();
        std::printf("[PASS] A5 Case 2: README §6 Example #2 (unit channel Z[0,0]=%.4f exact)\n", z0);
    }

    // Case 3: Full L=6, F=1 random MXFP8 x FP4 + multi-block expert + tail + shared zero-copy + multi-epoch reuse (7 -> 12)
    {
        const uint32_t L = 6u, F = 1u, B = 16u;
        DeviceWgsContext ctx;
        ctx.allocate(L, F, 32u, 32u, H, I, B, 32u, 16u, 18u, 7u, 7.0f);

        std::mt19937 rng(20261219u);
        // Safe small finite E4M3FN codes to keep BF16 precision clean and verify non-trivial random values
        const uint8_t small_fp8[] = {0x00u, 0x20u, 0x28u, 0x30u, 0x34u, 0xa0u, 0xa8u, 0xb0u};
        const uint8_t small_fp4[] = {0x0u, 0x1u, 0x2u, 0x3u, 0x8u, 0x9u, 0xau, 0xbu};
        auto rand_fp8 = [&]() { return small_fp8[rng() & 7u]; };
        auto rand_fp4 = [&]() { return small_fp4[rng() & 7u]; };

        // Populate W4 for all L=6 experts
        for (size_t i = 0; i < ctx.h_w4_l1.size(); ++i) {
            ctx.h_w4_l1[i] = static_cast<uint8_t>(rand_fp4() | (rand_fp4() << 4));
        }
        for (size_t i = 0; i < ctx.h_w4_l2.size(); ++i) {
            ctx.h_w4_l2[i] = static_cast<uint8_t>(rand_fp4() | (rand_fp4() << 4));
        }
        // Populate shared FP8 weights
        for (size_t i = 0; i < ctx.h_shared_w1.size(); ++i) ctx.h_shared_w1[i] = rand_fp8();
        for (size_t i = 0; i < ctx.h_shared_w2.size(); ++i) ctx.h_shared_w2[i] = rand_fp8();
        // Populate shared external input_x
        for (size_t i = 0; i < ctx.h_input_x.size(); ++i) ctx.h_input_x[i] = rand_fp8();

        std::memset(region_ptr<uint8_t>(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.sf1, 0u),
                    0x7f, ctx.host_cfg.regions.sf1.bytes);

        std::vector<BlockSpec> blocks = {
            {1u, kNone, 0u, 17u, {}},                              // b=0: shared zero-copy, tail valid=17
            {0u, 0u, 0u, 5u, {0.3f, 0.5f, 0.7f, 0.9f, 1.0f}},      // b=1: expert 0
            {0u, 1u, 0u, 128u, std::vector<float>(128u, 0.4f)},    // b=2: expert 1 full block
            {0u, 1u, 128u, 3u, {0.2f, 0.6f, 0.8f}},                // b=3: expert 1 multi-block tail
            {0u, 2u, 0u, 1u, {0.5f}},                              // b=4: expert 2 valid=1
            {0u, 3u, 0u, 9u, std::vector<float>(9u, 0.6f)},        // b=5: expert 3 (round 2 slot 0)
            {0u, 4u, 0u, 7u, std::vector<float>(7u, 0.25f)},       // b=6: expert 4 (round 2 slot 1)
            {0u, 5u, 0u, 11u, std::vector<float>(11u, 0.75f)},     // b=7: expert 5 (round 2 slot 2)
        };
        // Poison X1[0] for shared block to prove zero-copy! Fill X1[1..7] for routed blocks.
        std::memset(region_ptr<uint8_t>(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.x1, 0u), 0x77, 128u * H);
        for (uint32_t b = 1u; b < blocks.size(); ++b) {
            for (uint32_t m = 0u; m < blocks[b].valid; ++m) {
                uint8_t* row = region_ptr<uint8_t>(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.x1,
                                                   x1_byte_offset(b, m, 0u, H));
                for (uint32_t d = 0u; d < H; ++d) row[d] = rand_fp8();
            }
        }

        // Compute CPU golden reference on blocks 0, 1, 3, 4, 5, 6, 7 (and first 8 rows of block 2 for speed)
        std::vector<std::vector<float>> golden(blocks.size());
        for (uint32_t b = 0u; b < blocks.size(); ++b) {
            BlockSpec check_sp = blocks[b];
            if (check_sp.valid > 17u) check_sp.valid = 8u;
            compute_golden_block_z(ctx.host_cfg, ctx.h_input_x, ctx.h_input_x_sf,
                                   ctx.h_w4_l1, ctx.h_wsf_l1, ctx.h_w4_l2, ctx.h_wsf_l2,
                                   ctx.h_shared_w1, ctx.h_shared_wsf1, ctx.h_shared_w2, ctx.h_shared_wsf2,
                                   check_sp, b, golden[b]);
        }

        // Run epoch=7 then reuse same workspace for epoch=12 (testing w_private & s_private zero_local_signals reset!)
        ctx.upload_all(stream);
        for (uint32_t ep : {7u, 12u}) {
            ctx.host_cfg.epoch = ep;
            ctx.dev_cfg.epoch = ep;
            ctx.prepare_dispatch_snapshot(blocks);
            ctx.upload_dispatch_metadata_and_signals(stream);
            launch_kernel(fn_wgs, ctx.dev_cfg, stream);
            ACL_CHECK(aclrtSynchronizeStream(stream));
            ctx.download_ws(stream);

            CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.w_end, 0u) == ep);
            CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.s_end, 0u) == ep);
            CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.g_end, 0u) == ep);
            for (uint32_t s = 0u; s < 3u; ++s) {
                CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.w1_free, s) == 2u);
                CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.w2_free, s) == 2u);
            }
            for (uint32_t p = 0u; p < kNumPools; ++p) {
                CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.abort_slots, p) == 0u);
            }
            // Verify Z against golden reference
            const uint16_t* z_ws = region_ptr<const uint16_t>(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.z, 0u);
            float max_abs = 0.0f;
            float max_rel = 0.0f;
            size_t total_elems = 0u;
            for (uint32_t b = 0u; b < blocks.size(); ++b) {
                const uint32_t rows_chk = (blocks[b].valid > 17u) ? 8u : blocks[b].valid;
                for (uint32_t m = 0u; m < rows_chk; ++m) {
                    for (uint32_t h = 0u; h < H; ++h) {
                        const uint32_t j = h / kBlockN;
                        const uint32_t c = h % kBlockN;
                        const float got = bf16_to_f32(z_ws[z_elem_offset(b, m, j, c, H)]);
                        const float ref = golden[b][static_cast<size_t>(m) * H + h];
                        const float diff = std::fabs(got - ref);
                        const float rel = diff / std::max(std::fabs(ref), 1e-3f);
                        if (diff > max_abs) max_abs = diff;
                        if (rel > max_rel) max_rel = rel;
                        // Per-element tolerance: <= 2 BF16 ULP (~1.6% relative) or <= 0.05 abs (hardware exp() rounding)
                        CHECK(rel < 0.02f || diff < 0.05f);
                        ++total_elems;
                    }
                }
            }
            std::printf("[PASS] A5 Case 3/5 (epoch=%u): L=6 F=1 random MXFP8xFP4 + multi-block + shared zero-copy "
                        "(checked %zu Z elems, max_abs=%.6f, max_rel=%.6f, WEnd=SEnd=GEnd=%u)\n",
                        ep, total_elems, max_abs, max_rel, ep);
        }
        ctx.free_all();
    }

    // Case 4: L=7 3-round rotation + consecutive empty experts (e=0, 3, 5) + F=2 dual shared
    {
        const uint32_t L = 7u, F = 2u, B = 12u;
        DeviceWgsContext ctx;
        ctx.allocate(L, F, 32u, 32u, H, I, B, 32u, 16u, 18u, 19u, 7.0f);

        for (uint32_t e : {1u, 2u, 4u, 6u}) {
            uint8_t* w1e = ctx.h_w4_l1.data() + w4_l1_expert_byte_offset(e, H, I);
            uint8_t* w2e = ctx.h_w4_l2.data() + w4_l2_expert_byte_offset(e, H, I);
            set_w4_elem(w1e, H, 0u, 0u, 0x2u);
            set_w4_elem(w1e, H, 0u, 256u, 0x2u);
            set_w4_elem(w2e, I, 0u, e, 0x2u);
        }
        ctx.h_shared_w1[weight_tile_byte_offset(0u, 0u, H) + 0u * 32u + 0u] = 0x38u;
        ctx.h_shared_w1[weight_tile_byte_offset(0u, 0u, H) + 256u * 32u + 0u] = 0x38u;
        ctx.h_shared_w2[weight_tile_byte_offset(0u, 0u, F * I) + 10u * 32u + 0u] = 0x38u;
        for (uint32_t t = 0u; t < 17u; ++t) ctx.h_input_x[static_cast<size_t>(t) * H] = 0x38u;

        std::memset(region_ptr<uint8_t>(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.sf1, 0u),
                    0x7f, ctx.host_cfg.regions.sf1.bytes);
        std::vector<BlockSpec> blocks = {
            {1u, kNone, 0u, 17u, {}},
            {0u, 1u, 0u, 4u, {0.5f, 0.5f, 0.5f, 0.5f}},
            {0u, 2u, 0u, 3u, {0.5f, 0.5f, 0.5f}},
            {0u, 4u, 0u, 2u, {0.5f, 0.5f}},
            {0u, 6u, 0u, 1u, {0.5f}},  // round 3 on slot 0 after empty e=0 & e=3!
        };
        for (uint32_t b = 1u; b < blocks.size(); ++b) {
            for (uint32_t m = 0u; m < blocks[b].valid; ++m) {
                *region_ptr<uint8_t>(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.x1,
                                     x1_byte_offset(b, m, 0u, H)) = 0x38u;
            }
        }
        ctx.prepare_dispatch_snapshot(blocks);
        ctx.upload_all(stream);
        launch_kernel(fn_wgs, ctx.dev_cfg, stream);
        ACL_CHECK(aclrtSynchronizeStream(stream));
        ctx.download_ws(stream);

        CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.w_end, 0u) == 19u);
        CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.s_end, 0u) == 19u);
        CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.g_end, 0u) == 19u);
        CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.w1_free, 0u) == 3u);
        CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.w2_free, 0u) == 3u);

        const uint16_t* z_ws = region_ptr<const uint16_t>(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.z, 0u);
        for (uint32_t m = 0u; m < 17u; ++m) {
            CHECK(std::fabs(bf16_to_f32(z_ws[z_elem_offset(0u, m, 0u, 10u, H)]) - 0.75f) < 1e-4f);
        }
        for (uint32_t b = 1u; b < blocks.size(); ++b) {
            const uint32_t e = blocks[b].expert;
            for (uint32_t m = 0u; m < blocks[b].valid; ++m) {
                CHECK(bf16_to_f32(z_ws[z_elem_offset(b, m, 0u, e, H)]) == 0.375f);
            }
        }
        ctx.free_all();
        std::printf("[PASS] A5 Case 4: L=7 3-round lockstep (empty e=0,3,5) + F=2 dual shared exact\n");
    }

    // Case 6: 3-Pool PeerAbort drain test
    {
        DeviceWgsContext ctx;
        ctx.allocate(6u, 0u, 4u, 4u, H, I, 4u, 32u, 16u, 18u, 23u, 7.0f, /*enable_abort_d=*/true);
        std::vector<BlockSpec> blocks = {{0u, 0u, 0u, 4u, {0.5f, 0.5f, 0.5f, 0.5f}}};
        // Withhold XReady[0] -> G waits, S waits, W waits on WFree -> D injects PeerAbort[0]=23
        ctx.prepare_dispatch_snapshot(blocks, /*publish_xready=*/false);
        ctx.upload_all(stream);
        launch_kernel(fn_abort, ctx.dev_cfg, stream);
        ACL_CHECK(aclrtSynchronizeStream(stream));
        ctx.download_ws(stream);

        CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.peer_abort, 0u) == 23u);
        CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.w_end, 0u) == 0u);
        CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.s_end, 0u) == 0u);
        CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.g_end, 0u) == 0u);
        ctx.free_all();
        std::printf("[PASS] A5 Case 6: 3-pool PeerAbort clean drain (WEnd=SEnd=GEnd=0, no hang)\n");
    }
}

static void run_benchmark(aclrtFuncHandle fn_wgs, aclrtStream stream) {
    const uint32_t H = 5120u, I = 2304u, L = 6u, F = 1u;
    const size_t flush_bytes = 256ull * 1024ull * 1024ull;
    void* d_flush = nullptr;
    ACL_CHECK(aclrtMalloc(&d_flush, flush_bytes, ACL_MEM_MALLOC_HUGE_FIRST));

    for (uint32_t num_routed_per_exp : {1u, 2u}) {
        const uint32_t total_blocks = 1u + L * num_routed_per_exp;  // 7 blocks or 13 blocks
        const uint32_t B = total_blocks + 2u;
        DeviceWgsContext ctx;
        ctx.allocate(L, F, 128u, 128u, H, I, B, 32u, 16u, 18u, 7u, 7.0f);
        std::memset(region_ptr<uint8_t>(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.sf1, 0u),
                    0x7f, ctx.host_cfg.regions.sf1.bytes);

        std::vector<BlockSpec> blocks;
        blocks.push_back({1u, kNone, 0u, 128u, {}});  // shared full 128 rows
        for (uint32_t e = 0u; e < L; ++e) {
            for (uint32_t k = 0u; k < num_routed_per_exp; ++k) {
                blocks.push_back({0u, e, k * 128u, 128u, std::vector<float>(128u, 0.5f)});
            }
        }
        ctx.prepare_dispatch_snapshot(blocks);
        ctx.upload_all(stream);

        // Save pre-populated local signal snapshot on device so we can reset per iteration on-device!
        const uint64_t sig_off = ctx.host_cfg.regions.local_signal_zero_begin;
        const uint64_t sig_len = ctx.host_cfg.regions.local_signal_zero_bytes;
        void* d_sig_template = nullptr;
        ACL_CHECK(aclrtMalloc(&d_sig_template, sig_len, ACL_MEM_MALLOC_HUGE_FIRST));
        ACL_CHECK(aclrtMemcpyAsync(d_sig_template, sig_len, ctx.h_ws.data() + sig_off, sig_len,
                                   ACL_MEMCPY_HOST_TO_DEVICE, stream));
        ACL_CHECK(aclrtSynchronizeStream(stream));

        for (bool cold_l2 : {false, true}) {
            constexpr int kWarmup = 10;
            constexpr int kIters = 30;
            std::vector<float> times_us;
            times_us.reserve(kIters);

            aclrtEvent ev0 = nullptr, ev1 = nullptr;
            ACL_CHECK(aclrtCreateEvent(&ev0));
            ACL_CHECK(aclrtCreateEvent(&ev1));

            for (int it = -kWarmup; it < kIters; ++it) {
                ACL_CHECK(aclrtMemcpyAsync(static_cast<uint8_t*>(ctx.d_ws) + sig_off, sig_len,
                                           d_sig_template, sig_len, ACL_MEMCPY_DEVICE_TO_DEVICE, stream));
                if (cold_l2) {
                    ACL_CHECK(aclrtMemsetAsync(d_flush, flush_bytes, (it & 0xff), flush_bytes, stream));
                }
                ACL_CHECK(aclrtRecordEvent(ev0, stream));
                launch_kernel(fn_wgs, ctx.dev_cfg, stream);
                ACL_CHECK(aclrtRecordEvent(ev1, stream));
                ACL_CHECK(aclrtSynchronizeEvent(ev1));
                float ms = 0.0f;
                ACL_CHECK(aclrtEventElapsedTime(&ms, ev0, ev1));
                if (it >= 0) times_us.push_back(ms * 1000.0f);
            }
            ctx.download_ws(stream);
            CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.w_end, 0u) == 7u);
            CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.s_end, 0u) == 7u);
            CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.g_end, 0u) == 7u);

            std::sort(times_us.begin(), times_us.end());
            const double mean = std::accumulate(times_us.begin(), times_us.end(), 0.0) / times_us.size();
            const float p50 = times_us[times_us.size() / 2u];
            const float p95 = times_us[(times_us.size() * 95u) / 100u];
            std::printf("[BENCH] Stage 2 W+G+S (32 AIC G + 16 AIV0 W + 18 AIV1 S) | "
                        "H=%u I=%u L=%u F=%u blocks=%u | %s | mean=%.2f us, p50=%.2f us, p95=%.2f us\n",
                        H, I, L, F, total_blocks, cold_l2 ? "Cold L2 (256MiB)" : "Hot L2", mean, p50, p95);

            ACL_CHECK(aclrtDestroyEvent(ev0));
            ACL_CHECK(aclrtDestroyEvent(ev1));
        }

        ACL_CHECK(aclrtFree(d_sig_template));
        ctx.free_all();
    }

    // Also benchmark EP64 per-rank BS=1024, TopK=6, E=384 (L=6, F=0, 48 routed blocks = 6144 rows)
    {
        const uint32_t total_blocks = L * 8u;  // 48 blocks (1024 rows/expert)
        const uint32_t B = total_blocks + 2u;
        DeviceWgsContext ctx;
        ctx.allocate(L, 0u, 1024u, 1024u, H, I, B, 32u, 16u, 18u, 7u, 7.0f);
        std::memset(region_ptr<uint8_t>(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.sf1, 0u),
                    0x7f, ctx.host_cfg.regions.sf1.bytes);
        std::vector<BlockSpec> blocks;
        blocks.reserve(total_blocks);
        for (uint32_t e = 0u; e < L; ++e) {
            for (uint32_t k = 0u; k < 8u; ++k) {
                blocks.push_back({0u, e, k * 128u, 128u, std::vector<float>(128u, 0.5f)});
            }
        }
        ctx.prepare_dispatch_snapshot(blocks);
        ctx.upload_all(stream);

        const uint64_t sig_off = ctx.host_cfg.regions.local_signal_zero_begin;
        const uint64_t sig_len = ctx.host_cfg.regions.local_signal_zero_bytes;
        void* d_sig_template = nullptr;
        ACL_CHECK(aclrtMalloc(&d_sig_template, sig_len, ACL_MEM_MALLOC_HUGE_FIRST));
        ACL_CHECK(aclrtMemcpyAsync(d_sig_template, sig_len, ctx.h_ws.data() + sig_off, sig_len,
                                   ACL_MEMCPY_HOST_TO_DEVICE, stream));
        ACL_CHECK(aclrtSynchronizeStream(stream));

        for (bool cold_l2 : {false, true}) {
            constexpr int kWarmup = 10;
            constexpr int kIters = 30;
            std::vector<float> times_us;
            times_us.reserve(kIters);

            aclrtEvent ev0 = nullptr, ev1 = nullptr;
            ACL_CHECK(aclrtCreateEvent(&ev0));
            ACL_CHECK(aclrtCreateEvent(&ev1));

            for (int it = -kWarmup; it < kIters; ++it) {
                ACL_CHECK(aclrtMemcpyAsync(static_cast<uint8_t*>(ctx.d_ws) + sig_off, sig_len,
                                           d_sig_template, sig_len, ACL_MEMCPY_DEVICE_TO_DEVICE, stream));
                if (cold_l2) {
                    ACL_CHECK(aclrtMemsetAsync(d_flush, flush_bytes, (it & 0xff), flush_bytes, stream));
                }
                ACL_CHECK(aclrtRecordEvent(ev0, stream));
                launch_kernel(fn_wgs, ctx.dev_cfg, stream);
                ACL_CHECK(aclrtRecordEvent(ev1, stream));
                ACL_CHECK(aclrtSynchronizeEvent(ev1));
                float ms = 0.0f;
                ACL_CHECK(aclrtEventElapsedTime(&ms, ev0, ev1));
                if (it >= 0) times_us.push_back(ms * 1000.0f);
            }
            ctx.download_ws(stream);
            CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.w_end, 0u) == 7u);
            CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.s_end, 0u) == 7u);
            CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.g_end, 0u) == 7u);

            std::sort(times_us.begin(), times_us.end());
            const double mean = std::accumulate(times_us.begin(), times_us.end(), 0.0) / times_us.size();
            const float p50 = times_us[times_us.size() / 2u];
            const float p95 = times_us[(times_us.size() * 95u) / 100u];
            std::printf("[BENCH] Stage 2 W+G+S (32 AIC G + 16 AIV0 W + 18 AIV1 S) | "
                        "H=%u I=%u L=%u F=0 blocks=%u (BS1024/rank TopK=6) | %s | mean=%.2f us, p50=%.2f us, p95=%.2f us\n",
                        H, I, L, total_blocks, cold_l2 ? "Cold L2 (256MiB)" : "Hot L2", mean, p50, p95);

            ACL_CHECK(aclrtDestroyEvent(ev0));
            ACL_CHECK(aclrtDestroyEvent(ev1));
        }

        ACL_CHECK(aclrtFree(d_sig_template));
        ctx.free_all();
    }
    ACL_CHECK(aclrtFree(d_flush));
}

// Mirror the balanced Split32 placement in Full5, leaving the D/C lanes idle.
// AIV1 on core 0 owns the single scheduler (S local ID 15).
static PoolMap make_wgs_split32_map() {
    auto pm = make_wgs_dual_domain_pool_map(32u, 0u, 0u);
    const auto W = uint32_t(PoolId::kW), S = uint32_t(PoolId::kS);
    pm.pool_size[W] = pm.pool_size[S] = 16u;
    pm.aiv_pool[1] = S;
    pm.aiv_local_id[1] = 15u;
    for (uint32_t i = 0; i < 16u; ++i) {
        pm.aiv_pool[4u * i + 3u] = W;
        pm.aiv_local_id[4u * i + 3u] = i;
        if (i == 15u) break;
        pm.aiv_pool[4u * i + 5u] = S;
        pm.aiv_local_id[4u * i + 5u] = i;
    }
    return pm;
}

struct WgsCase {
    std::string name;
    aclrtFuncHandle kernel;
    uint32_t rate = 0u;  // target GB/s per AIV for packed W reads, 0 disables pacing
    bool previous_map = false;
    bool old_w = false;
    bool bulk = false;
    bool legacy = false;  // pre-compact input ABI
};

// BS1024 balanced or skewed snapshot. Measure only the mixed kernel, with one actual
// unified scheduler, 32 G, 16 W and 15 S workers. No communication runtime.
static void run_unified_benchmark(aclrtFuncHandle fn, aclrtStream stream, const std::string& mode,
                                  bool stage1, const std::vector<aclrtFuncHandle>& refs) {
    constexpr uint32_t T = 1024u, L = 6u, H = 5120u, I = 2304u;
    static_assert(T % kBlockM == 0u);
    const bool skewed = mode == "skewed" || mode == "stage1-skewed";
    const bool tail = mode == "stage1-tail";
    const uint32_t blocks = (L + 1u) * (T / kBlockM) + (tail ? 3u : 0u);
    const uint32_t slots = blocks + 20u;
    DeviceWgsContext ctx;
    ctx.allocate(L, 1u, T, T, H, I, slots, 32u, 16u, 16u, 1u, tail ? 6.91f : 7.0f, false, L,
                 (skewed || tail) ? 2u : 1u);
    auto& cfg = ctx.dev_cfg;
    const auto& r = cfg.regions;
    cfg.reserved = 3187397091u & ~3u;  // Full5 default --gmm-opt, flags 0/1 set in allocate()
    cfg.flags = weights::kFlagWeightsRotateEnable | weights::kFlagWeightsRotateActive8 |
                (2u << weights::kFlagWeightsRotateGranShift);
    std::vector<BlockSpec> plan;
    for (uint32_t t = 0; t < T; t += kBlockM) plan.push_back({1u, kNone, t, kBlockM, {}});
    for (uint32_t t = 0; t < T; t += kBlockM) {
        for (uint32_t e = 0; e < L; ++e) {
            // In the skewed case source 1 contributes an extra T rows to
            // expert 0, expert 1 is empty. Keep total work and BS fixed.
            if (skewed && e == 1u) plan.push_back({0u, 0u, T + t, kBlockM, {}});
            else plan.push_back({0u, e, t, kBlockM, {}});
        }
    }
    if (tail) {
        // Preserve batch and total routed rows. Split the last blocks across
        // experts and exercise non-BF16 clamp and distinct per-row weights.
        constexpr uint32_t valid[] = {1u, 63u, 65u};
        const size_t last = plan.size() - L;
        for (uint32_t j = 0; j < 3u; ++j) {
            plan[last + 2u * j].valid = valid[j];
            plan.push_back({0u, 2u * j + 1u, T, kBlockM - valid[j], {}});
        }
        for (auto& b : plan) {
            if (b.kind) continue;
            for (uint32_t m = 0; m < b.valid; ++m) b.alphas.push_back(float(1u + m % 13u) / 16.0f);
        }
    }
    CHECK(plan.size() == blocks);
    cfg.w_pace_flags = kWsgPaceFlagUnifiedSched | kWsgPaceFlagGmm2Fifo;
    CHECK(valid_schedule(cfg));
    const auto previous_map = cfg.pool_map;
    const auto split32 = make_wgs_split32_map();
    std::vector<WgsCase> cases;
    if (stage1) {
        if (!refs.empty()) {
            cases.push_back({"previous", refs[0], 0u, true, true});
            cases.push_back({"map", refs[0], 0u, false, true});
        }
        if (refs.size() > 1u) cases.push_back({"wave0", refs[1], 0u, false, true});
        if (refs.size() > 2u && kBlockN == 256u) cases.push_back({"paired", refs[2], 0u, false, true});
        cases.push_back({"w16", fn});
        const std::vector<uint32_t> rates = kBlockM == 128u ? std::vector<uint32_t>{12,14,16,20}
                                                           : std::vector<uint32_t>{16,20,24,28,32};
        for (auto rate : rates) cases.push_back({"pace" + std::to_string(rate), fn, rate});
    } else {
        if (!refs.empty()) cases.push_back({"reference", refs[0], 0u, false, true, false, true});
        cases.push_back({"unified", fn});
        cases.push_back({"mte2", fn, 0u, false, false, true});
    }
    ctx.prepare_dispatch_snapshot(plan);
    if (stage1) {
        // Exercise real shared publication by S for every comparison binary.
        cfg.flags |= kFlagSwigluEmitEarlyShared;
        for (uint32_t b = 0; b < T / kBlockM; ++b) {
            *wsg_input_ptr(ctx.host_cfg.workspace_base, r.g_private, b) = 0u;
            *signal_ptr(ctx.host_cfg.workspace_base, r.plan_ready, b) = 0u;
            *signal_ptr(ctx.host_cfg.workspace_base, r.x_ready, b) = 0u;
        }
    }
    std::mt19937 rng(20261219u);
    const uint8_t fp8[] = {0x00, 0x18, 0x20, 0x28, 0x30, 0x98, 0xa0, 0xa8};
    for (auto* v : {&ctx.h_input_x, &ctx.h_shared_w1, &ctx.h_shared_w2}) {
        for (auto& x : *v) x = fp8[rng() & 7u];
    }
    for (auto* v : {&ctx.h_w4_l1, &ctx.h_w4_l2}) {
        for (auto& x : *v) x = static_cast<uint8_t>(rng() & 0xbbu);
    }
    std::memset(ctx.h_ws.data() + r.sf1.offset, 0x7f, r.sf1.bytes);
    for (uint64_t i = 0; i < r.x1.bytes; ++i) ctx.h_ws[r.x1.offset + i] = fp8[rng() & 7u];
    ctx.upload_all(stream);

    const auto len = r.local_signal_zero_bytes;
    auto* device = static_cast<uint8_t*>(ctx.d_ws);
    auto* sig = device + r.local_signal_zero_begin;
    constexpr size_t flush_bytes = 256ull << 20u;
    void *initial = nullptr, *flush = nullptr;
    ACL_CHECK(aclrtMalloc(&initial, len, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&flush, flush_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMemcpy(initial, len, sig, len, ACL_MEMCPY_DEVICE_TO_DEVICE));
    aclrtEvent ev0{}, ev1{};
    ACL_CHECK(aclrtCreateEvent(&ev0));
    ACL_CHECK(aclrtCreateEvent(&ev1));

    std::printf("WGS_INPUT M=%u pattern=%s B=%u blocks=%u\n", kBlockM,
                tail ? "tail" : skewed ? "skewed" : "balanced", slots, blocks);
    const int variants = static_cast<int>(cases.size());
    constexpr int warmup = 4, iters = 32;
    const size_t elements = size_t(blocks) * kBlockM * H;
    CHECK(r.z.bytes >= elements * sizeof(uint16_t));
    std::vector<uint16_t> reference, z(elements);
    std::vector<std::vector<float>> elapsed(variants);
    for (int it = -warmup; it < iters; ++it) {
        for (int i = 0; i < variants; ++i) {
            const int v = (i + it + warmup) % variants;  // rotate order to limit clock/thermal bias
            const auto& test = cases[v];
            cfg.pool_map = test.previous_map ? previous_map : split32;
            cfg.w_pace_period_cyc = test.rate ? (kBlockN * (kMxGroupSize / 2u) + test.rate / 2u) / test.rate : 0u;
            cfg.w_pace_flags = kWsgPaceFlagUnifiedSched | kWsgPaceFlagGmm2Fifo |
                               (test.bulk ? kWsgPaceFlagBulkDone : 0u) | (test.rate ? 1u : 0u);
            if (it == -warmup) std::printf("WGS_CASE v=%d name=%s period=%u\n", v, test.name.c_str(), cfg.w_pace_period_cyc);
            ACL_CHECK(aclrtMemcpyAsync(sig, len, initial, len, ACL_MEMCPY_DEVICE_TO_DEVICE, stream));
            // Previous binaries used these bytes for the upper half of the G done lines.
            if (test.legacy) {
                auto* input = wsg_input_ptr(cfg.workspace_base, r.g_private, 0u);
                ACL_CHECK(aclrtMemsetAsync(input, slots * 8u, 0, slots * 8u, stream));
            }
            const bool verify = it == -warmup || it == iters - 1;
            if (verify) ACL_CHECK(aclrtMemsetAsync(device + r.z.offset, r.z.bytes, 0xff, r.z.bytes, stream));
            ACL_CHECK(aclrtMemsetAsync(flush, flush_bytes, ((it + warmup) * variants + i) & 255, flush_bytes, stream));
            ACL_CHECK(aclrtRecordEvent(ev0, stream));
            launch_kernel(test.kernel, cfg, stream);
            ACL_CHECK(aclrtRecordEvent(ev1, stream));
            ACL_CHECK(aclrtSynchronizeEvent(ev1));
            float ms = 0;
            ACL_CHECK(aclrtEventElapsedTime(&ms, ev0, ev1));
            if (it >= 0) elapsed[v].push_back(ms * 1000.0f);
            ACL_CHECK(aclrtMemcpy(ctx.h_ws.data() + r.local_signal_zero_begin, len, sig, len, ACL_MEMCPY_DEVICE_TO_HOST));
            const auto signal = [&](const RegionEntry& reg, uint32_t idx = 0u) {
                return *signal_ptr(ctx.host_cfg.workspace_base, reg, idx);
            };
            CHECK(signal(r.w_end) == cfg.epoch && signal(r.g_end) == cfg.epoch && signal(r.s_end) == cfg.epoch);
            for (uint32_t p = 0; p < kNumPools; ++p) CHECK(signal(r.abort_slots, p) == 0u);
            for (uint32_t b = 0; b < blocks; ++b) CHECK(signal(r.g_done, b) == 1u);
            if (!test.legacy) {
                uint32_t g = 0u, w = 0u, a = 0u;
                for (uint32_t j = 0u; j < 64u; ++j) {
                    const auto n = *wsg_done_ptr(ctx.host_cfg.workspace_base, r.g_private, j);
                    if (j < kWsgWBase) g += n;
                    else if (j < kWsgSBase) w += n;
                    else a += n;
                }
                CHECK(g == blocks * (2u * I + H) / kBlockN && a == blocks * (2u * I) / kBlockN);
                CHECK(w == 2u * L * (test.old_w ? 8u : 16u));
            }
            if (verify) {
                const size_t bytes = z.size() * sizeof(uint16_t);
                ACL_CHECK(aclrtMemcpy(z.data(), bytes, device + r.z.offset, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
                if (tail) {
                    for (size_t b = 0; b < blocks; ++b) {
                        const auto end = z.begin() + (b + 1u) * kBlockM * H;
                        std::fill(end - (kBlockM - plan[b].valid) * H, end, uint16_t{0});
                    }
                }
                if (reference.empty()) {
                    CHECK(std::all_of(z.begin(), z.end(), [](uint16_t x) { return (x & 0x7f80u) != 0x7f80u; }));
                    CHECK(std::any_of(z.begin(), z.end(), [](uint16_t x) { return (x & 0x7fffu) != 0u; }));
                    reference = z;
                }
                if (reference != z) {
                    const size_t j = std::mismatch(z.begin(), z.end(), reference.begin()).first - z.begin();
                    std::fprintf(stderr, "Mismatch %s block=%zu m=%zu col=%zu got=%04x expected=%04x\n",
                                 test.name.c_str(), j / H / kBlockM, (j / H) % kBlockM, j % H, z[j], reference[j]);
                    CHECK(false);
                }
                std::printf("WGS_VERIFY M=%u v=%d it=%d blocks=%u elements=%zu PASS\n", kBlockM, v, it, blocks, size_t(L + 1u) * T * H);
            }
        }
    }
    for (int v = 0; v < variants; ++v) {
        auto& t = elapsed[v];
        std::printf("WGS_US M=%u impl=%s", kBlockM, cases[v].name.c_str());
        for (float us : t) std::printf(" %.3f", us);
        std::sort(t.begin(), t.end());
        std::printf(" p50=%.3f p95=%.3f\n", (t[iters / 2 - 1] + t[iters / 2]) * 0.5f, t[iters * 95 / 100]);
    }
    ACL_CHECK(aclrtDestroyEvent(ev0));
    ACL_CHECK(aclrtDestroyEvent(ev1));
    ACL_CHECK(aclrtFree(flush));
    ACL_CHECK(aclrtFree(initial));
    ctx.free_all();
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <wgs_stage2_npu.o> <device_id> [func|bench|all|unified|skewed [legacy.o]|stage1|stage1-skewed|stage1-tail [previous.o [wave0.o [paired.o]]]]\n", argv[0]);
        return 2;
    }
    const char* bin_path = argv[1];
    const int dev_id = std::atoi(argv[2]);
    const std::string mode = (argc >= 4) ? argv[3] : "all";
    const bool stage1 = mode == "stage1" || mode == "stage1-skewed" || mode == "stage1-tail";
    if (!stage1 && mode != "func" && mode != "bench" && mode != "all" && mode != "unified" && mode != "skewed") return 2;

    ACL_CHECK(aclInit(nullptr));
    ACL_CHECK(aclrtSetDevice(dev_id));
    aclrtStream stream = nullptr;
    ACL_CHECK(aclrtCreateStream(&stream));

    aclrtBinHandle bin = nullptr;
    aclrtFuncHandle fn_wgs = nullptr;
    aclrtFuncHandle fn_abort = nullptr;
    ACL_CHECK(aclrtBinaryLoadFromFile(bin_path, nullptr, &bin));
    ACL_CHECK(aclrtBinaryGetFunction(bin, "megamoe_pooled_wgs_stage2", &fn_wgs));
    ACL_CHECK(aclrtBinaryGetFunction(bin, "megamoe_pooled_wgs_stage2_abort", &fn_abort));

    if (mode == "func" || mode == "all") {
        run_functional_tests(fn_wgs, fn_abort, stream);
    }
    if (mode == "bench" || mode == "all") {
        run_benchmark(fn_wgs, stream);
    }
    if (stage1 || mode == "unified" || mode == "skewed") {
        aclrtFuncHandle fn_unified = nullptr;
        ACL_CHECK(aclrtBinaryGetFunction(bin, "megamoe_pooled_wgs_unified", &fn_unified));
        std::vector<aclrtBinHandle> binaries;
        std::vector<aclrtFuncHandle> refs;
        for (int i = 4; i < argc && i < (stage1 ? 7 : 5); ++i) {
            aclrtBinHandle ref = nullptr;
            aclrtFuncHandle func = nullptr;
            ACL_CHECK(aclrtBinaryLoadFromFile(argv[i], nullptr, &ref));
            ACL_CHECK(aclrtBinaryGetFunction(ref, "megamoe_pooled_wgs_unified", &func));
            binaries.push_back(ref);
            refs.push_back(func);
        }
        run_unified_benchmark(fn_unified, stream, mode, stage1, refs);
        for (auto ref : binaries) ACL_CHECK(aclrtBinaryUnLoad(ref));
    }

    ACL_CHECK(aclrtBinaryUnLoad(bin));
    ACL_CHECK(aclrtDestroyStream(stream));
    ACL_CHECK(aclrtResetDevice(dev_id));
    ACL_CHECK(aclFinalize());
    std::printf("ALL Stage 2 W+G+S Ascend A5 validations PASSED.\n");
    return 0;
}
