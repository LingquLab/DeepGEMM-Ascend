// Copyright (c) 2026, DeepGEMM Ascend contributors.
// MegaMoE v2 Stage 3 Ascend A5 single-card ACL host verification & benchmark runner
// for true-kernel 4-pool integration: ① Dispatch + ② Weights + ③ GMM + ④ SwiGLU.
//
// Build on Ascend A5 host (CANN 9.3.0):
//   g++ -std=c++20 -O2 -Ideep_gemm/include -I"${ASCEND_HOME_PATH}/include" \
//     tests/megamoe_pooled/dwgs_stage3_npu_host.cpp \
//     -L"${ASCEND_HOME_PATH}/lib64" -lascendcl -o /tmp/dwgs_stage3_npu_host
//
// Run on idle NPU (e.g. device 7):
//   /tmp/dwgs_stage3_npu_host /tmp/dwgs_stage3_npu.o 7 [func|bench|all]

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
#include <deep_gemm/megamoe_pooled/dispatch/config.hpp>
#include <deep_gemm/megamoe_pooled/gmm/gmm_scheduler.hpp>
#include <deep_gemm/megamoe_pooled/weights/config.hpp>
#include "swiglu_ref.hpp"

using namespace deep_gemm::megamoe_pooled;
using namespace deep_gemm::megamoe_pooled::dispatch;
using namespace deep_gemm::megamoe_pooled::test_ref;

namespace {

#define ACL_CHECK(call)                                                                      \
    do {                                                                                     \
        const auto err__ = (call);                                                           \
        if (err__ != ACL_SUCCESS) {                                                          \
            std::fprintf(stderr, "ACL error %d at %s:%d: %s\n", static_cast<int>(err__),     \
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

// Dual-domain 4-pool PoolMap (32 AIC + 64 AIV):
// - 32 AIC -> Pool G (0..ng-1)
// - nw AIV0 on AIC [0..nw/2) & [16..16+nw-nw/2) -> Pool W (0..nw-1)
// - nd AIV0 on AIC [8..8+nd/2) & [24..24+nd-nd/2) -> Pool D (0..nd-1)  (requires nw<=16, nd<=16)
// - ns AIV1 on AIC [0..ns/2) & [16..16+ns-ns/2) -> Pool S (0..ns-1)
// - Optional 1 Mock C AIV1 on AIC 15 (sub=1) for B=1 wraparound test
PoolMap make_dwgs_dual_domain_pool_map(uint32_t ng, uint32_t nw, uint32_t nd, uint32_t ns,
                                       bool enable_mock_c = false) {
    CHECK(ng <= kMaxAICores && nw <= 16u && nd <= 16u && ns <= 30u);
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

    // Pool W on AIV0 (AIC 0..7, 16..23)
    const uint32_t w_half = nw / 2u;
    uint32_t w_lid = 0u;
    for (uint32_t c = 0u; c < w_half; ++c) {
        pm.aiv_pool[2u * c] = static_cast<uint32_t>(PoolId::kW);
        pm.aiv_local_id[2u * c] = w_lid++;
    }
    for (uint32_t c = 0u; c < nw - w_half; ++c) {
        pm.aiv_pool[2u * (16u + c)] = static_cast<uint32_t>(PoolId::kW);
        pm.aiv_local_id[2u * (16u + c)] = w_lid++;
    }
    pm.pool_size[static_cast<uint32_t>(PoolId::kW)] = w_lid;

    // Pool D on AIV0 (AIC 8..15, 24..31)
    const uint32_t d_half = nd / 2u;
    uint32_t d_lid = 0u;
    for (uint32_t c = 0u; c < d_half; ++c) {
        pm.aiv_pool[2u * (8u + c)] = static_cast<uint32_t>(PoolId::kD);
        pm.aiv_local_id[2u * (8u + c)] = d_lid++;
    }
    for (uint32_t c = 0u; c < nd - d_half; ++c) {
        pm.aiv_pool[2u * (24u + c)] = static_cast<uint32_t>(PoolId::kD);
        pm.aiv_local_id[2u * (24u + c)] = d_lid++;
    }
    pm.pool_size[static_cast<uint32_t>(PoolId::kD)] = d_lid;

    // Pool S on AIV1 (AIC 0..ns/2, 16..16+ns-ns/2)
    const uint32_t s_half = ns / 2u;
    uint32_t s_lid = 0u;
    for (uint32_t c = 0u; c < s_half; ++c) {
        pm.aiv_pool[2u * c + 1u] = static_cast<uint32_t>(PoolId::kS);
        pm.aiv_local_id[2u * c + 1u] = s_lid++;
    }
    for (uint32_t c = 0u; c < ns - s_half; ++c) {
        pm.aiv_pool[2u * (16u + c) + 1u] = static_cast<uint32_t>(PoolId::kS);
        pm.aiv_local_id[2u * (16u + c) + 1u] = s_lid++;
    }
    pm.pool_size[static_cast<uint32_t>(PoolId::kS)] = s_lid;

    if (enable_mock_c) {
        const uint32_t c_aiv = 2u * 15u + 1u;  // AIC 15 sub=1 (free whenever ns <= 30)
        CHECK(pm.aiv_pool[c_aiv] == static_cast<uint32_t>(PoolId::kDisabled));
        pm.aiv_pool[c_aiv] = static_cast<uint32_t>(PoolId::kC);
        pm.aiv_local_id[c_aiv] = 0u;
        pm.pool_size[static_cast<uint32_t>(PoolId::kC)] = 1u;
    }
    return pm;
}

static inline float ue8m0_to_f32(uint8_t exp_byte) {
    return (exp_byte == 255u) ? 0.0f : std::ldexp(1.0f, static_cast<int>(exp_byte) - 127);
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

struct DeviceDwgsContext {
    RunConfig host_cfg{};
    RunConfig dev_cfg{};
    std::vector<uint8_t> h_ws;
    std::vector<uint8_t> h_input_x;
    std::vector<uint16_t> h_input_x_sf;
    std::vector<int64_t> h_topk_idx;
    std::vector<float> h_topk_weights;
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
    void* d_topk_idx = nullptr;
    void* d_topk_weights = nullptr;
    void* d_w4_l1 = nullptr;
    void* d_wsf_l1 = nullptr;
    void* d_w4_l2 = nullptr;
    void* d_wsf_l2 = nullptr;
    void* d_shared_w1 = nullptr;
    void* d_shared_wsf1 = nullptr;
    void* d_shared_w2 = nullptr;
    void* d_shared_wsf2 = nullptr;

    void allocate(uint32_t L, uint32_t F, uint32_t T, uint32_t Tmax, uint32_t P, uint32_t H, uint32_t I,
                  uint32_t B, uint32_t ng, uint32_t nw, uint32_t nd, uint32_t ns, uint32_t epoch,
                  float clamp_val = 7.0f, bool enable_mock_c = false) {
        ShapeConfig sh{};
        sh.num_ranks = 1u;
        sh.rank = 0u;
        sh.num_experts = L;
        sh.num_shared_experts = F;
        sh.num_tokens = T;
        sh.num_max_tokens_per_rank = Tmax;
        sh.num_topk = P;
        sh.hidden = H;
        sh.intermediate_hidden = I;
        sh.num_block_slots = B;

        const auto d_priv = recommended_dispatch_private_sizes(sh, false);
        PoolPrivateSizes priv{};
        priv.d_send_staging_bytes = d_priv.d_send_staging_bytes;
        priv.d_recv_inbox_bytes = d_priv.d_recv_inbox_bytes;
        priv.w_private_bytes = weights::required_w_private_bytes(nw, false);
        priv.g_private_bytes = gmm_private_bytes(B, L);
        priv.s_private_bytes = kSwigluPrivateSyncBytes;

        RegionTable rt{};
        CHECK(build_region_table(sh, priv, rt));
        h_ws.assign(static_cast<size_t>(rt.total_bytes), 0u);
        reset_dispatch_private_host(h_ws.data(), rt);
        zero_local_signals_host(h_ws.data(), rt);
        ACL_CHECK(aclrtMalloc(&d_ws, static_cast<size_t>(rt.total_bytes), ACL_MEM_MALLOC_HUGE_FIRST));

        const size_t x_bytes = static_cast<size_t>(std::max(Tmax, 1u)) * H;
        const size_t xsf_elems = static_cast<size_t>(std::max(Tmax, 1u)) * (H / 64u);
        const size_t tp_elems = static_cast<size_t>(std::max(Tmax, 1u)) * P;
        h_input_x.assign(x_bytes, 0u);
        h_input_x_sf.assign(xsf_elems, 0x7f7fu);
        h_topk_idx.assign(tp_elems, -1);
        h_topk_weights.assign(tp_elems, 0.0f);
        ACL_CHECK(aclrtMalloc(&d_input_x, x_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
        ACL_CHECK(aclrtMalloc(&d_input_x_sf, xsf_elems * 2u, ACL_MEM_MALLOC_HUGE_FIRST));
        ACL_CHECK(aclrtMalloc(&d_topk_idx, tp_elems * sizeof(int64_t), ACL_MEM_MALLOC_HUGE_FIRST));
        ACL_CHECK(aclrtMalloc(&d_topk_weights, tp_elems * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST));

        const size_t w4_l1_bytes = static_cast<size_t>(L) * I * H;
        const size_t wsf1_elems = static_cast<size_t>(L) * sh.a_routed() * (H / 64u) * kBlockN;
        const size_t w4_l2_bytes = static_cast<size_t>(L) * H * (I / 2u);
        const size_t wsf2_elems = static_cast<size_t>(L) * sh.num_z_slices() * (I / 64u) * kBlockN;
        h_w4_l1.assign(w4_l1_bytes, 0u);
        h_wsf_l1.assign(wsf1_elems, 0x8585u);
        h_w4_l2.assign(w4_l2_bytes, 0u);
        h_wsf_l2.assign(wsf2_elems, 0x8585u);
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
        host_cfg.pool_map = make_dwgs_dual_domain_pool_map(ng, nw, nd, ns, enable_mock_c);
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
        dev_cfg.topk_idx = reinterpret_cast<uint64_t>(d_topk_idx);
        dev_cfg.topk_weights = reinterpret_cast<uint64_t>(d_topk_weights);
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

        const uint32_t mask = pool_mask(PoolId::kD) | pool_mask(PoolId::kW) |
                              pool_mask(PoolId::kG) | pool_mask(PoolId::kS) |
                              (enable_mock_c ? pool_mask(PoolId::kC) : 0u);
        validate_run_config(dev_cfg, false, mask);
    }

    void upload_all(aclrtStream stream) {
        ACL_CHECK(aclrtMemcpyAsync(d_ws, h_ws.size(), h_ws.data(), h_ws.size(), ACL_MEMCPY_HOST_TO_DEVICE, stream));
        ACL_CHECK(aclrtMemcpyAsync(d_input_x, h_input_x.size(), h_input_x.data(), h_input_x.size(), ACL_MEMCPY_HOST_TO_DEVICE, stream));
        ACL_CHECK(aclrtMemcpyAsync(d_input_x_sf, h_input_x_sf.size() * 2u, h_input_x_sf.data(), h_input_x_sf.size() * 2u, ACL_MEMCPY_HOST_TO_DEVICE, stream));
        ACL_CHECK(aclrtMemcpyAsync(d_topk_idx, h_topk_idx.size() * sizeof(int64_t), h_topk_idx.data(), h_topk_idx.size() * sizeof(int64_t), ACL_MEMCPY_HOST_TO_DEVICE, stream));
        ACL_CHECK(aclrtMemcpyAsync(d_topk_weights, h_topk_weights.size() * sizeof(float), h_topk_weights.data(), h_topk_weights.size() * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE, stream));
        ACL_CHECK(aclrtMemcpyAsync(d_w4_l1, h_w4_l1.size(), h_w4_l1.data(), h_w4_l1.size(), ACL_MEMCPY_HOST_TO_DEVICE, stream));
        ACL_CHECK(aclrtMemcpyAsync(d_wsf_l1, h_wsf_l1.size() * 2u, h_wsf_l1.data(), h_wsf_l1.size() * 2u, ACL_MEMCPY_HOST_TO_DEVICE, stream));
        ACL_CHECK(aclrtMemcpyAsync(d_w4_l2, h_w4_l2.size(), h_w4_l2.data(), h_w4_l2.size(), ACL_MEMCPY_HOST_TO_DEVICE, stream));
        ACL_CHECK(aclrtMemcpyAsync(d_wsf_l2, h_wsf_l2.size() * 2u, h_wsf_l2.data(), h_wsf_l2.size() * 2u, ACL_MEMCPY_HOST_TO_DEVICE, stream));
        if (host_cfg.shape.num_shared_experts > 0u) {
            ACL_CHECK(aclrtMemcpyAsync(d_shared_w1, h_shared_w1.size(), h_shared_w1.data(), h_shared_w1.size(), ACL_MEMCPY_HOST_TO_DEVICE, stream));
            ACL_CHECK(aclrtMemcpyAsync(d_shared_wsf1, h_shared_wsf1.size() * 2u, h_shared_wsf1.data(), h_shared_wsf1.size() * 2u, ACL_MEMCPY_HOST_TO_DEVICE, stream));
            ACL_CHECK(aclrtMemcpyAsync(d_shared_w2, h_shared_w2.size(), h_shared_w2.data(), h_shared_w2.size(), ACL_MEMCPY_HOST_TO_DEVICE, stream));
            ACL_CHECK(aclrtMemcpyAsync(d_shared_wsf2, h_shared_wsf2.size() * 2u, h_shared_wsf2.data(), h_shared_wsf2.size() * 2u, ACL_MEMCPY_HOST_TO_DEVICE, stream));
        }
        ACL_CHECK(aclrtSynchronizeStream(stream));
    }

    void download_ws(aclrtStream stream) {
        ACL_CHECK(aclrtMemcpyAsync(h_ws.data(), h_ws.size(), d_ws, h_ws.size(), ACL_MEMCPY_DEVICE_TO_HOST, stream));
        ACL_CHECK(aclrtSynchronizeStream(stream));
    }

    void free_all() {
        auto f = [](void*& p) { if (p) { aclrtFree(p); p = nullptr; } };
        f(d_ws); f(d_input_x); f(d_input_x_sf); f(d_topk_idx); f(d_topk_weights);
        f(d_w4_l1); f(d_wsf_l1); f(d_w4_l2); f(d_wsf_l2);
        f(d_shared_w1); f(d_shared_wsf1); f(d_shared_w2); f(d_shared_wsf2);
    }
};

static std::vector<float> compute_golden_row(
    const DeviceDwgsContext& ctx, bool is_shared, uint32_t e_local, uint32_t token, float alpha
) {
    const uint32_t H = ctx.host_cfg.shape.hidden, I = ctx.host_cfg.shape.intermediate_hidden;
    const uint32_t J = is_shared ? ctx.host_cfg.shape.shared_intermediate() : I;
    const uint32_t num_a = J / (kBlockN / 2u), O = H / kBlockN;

    std::vector<uint8_t> w1_fp8, w2_fp8;
    const uint8_t *w1_ptr = nullptr, *w2_ptr = nullptr;
    const uint16_t *wsf1_ptr = nullptr, *wsf2_ptr = nullptr;
    uint32_t wsf_exp = 0u;
    if (is_shared) {
        w1_ptr = ctx.h_shared_w1.data(); w2_ptr = ctx.h_shared_w2.data();
        wsf1_ptr = ctx.h_shared_wsf1.data(); wsf2_ptr = ctx.h_shared_wsf2.data();
    } else {
        const uint64_t w1_in = static_cast<uint64_t>(I) * H;
        w1_fp8.resize(w1_in * 2u);
        const uint8_t* s1 = ctx.h_w4_l1.data() + w4_l1_expert_byte_offset(e_local, H, I);
        for (uint64_t i = 0u; i < w1_in; ++i) {
            w1_fp8[2u * i] = unpack_fp4_to_fp8(s1[i] & 0x0fu);
            w1_fp8[2u * i + 1u] = unpack_fp4_to_fp8((s1[i] >> 4) & 0x0fu);
        }
        const uint64_t w2_in = static_cast<uint64_t>(H) * (I / 2u);
        w2_fp8.resize(w2_in * 2u);
        const uint8_t* s2 = ctx.h_w4_l2.data() + w4_l2_expert_byte_offset(e_local, H, I);
        for (uint64_t i = 0u; i < w2_in; ++i) {
            w2_fp8[2u * i] = unpack_fp4_to_fp8(s2[i] & 0x0fu);
            w2_fp8[2u * i + 1u] = unpack_fp4_to_fp8((s2[i] >> 4) & 0x0fu);
        }
        w1_ptr = w1_fp8.data(); w2_ptr = w2_fp8.data();
        wsf1_ptr = ctx.h_wsf_l1.data(); wsf2_ptr = ctx.h_wsf_l2.data();
        wsf_exp = e_local;
    }

    const uint8_t* x_row = ctx.h_input_x.data() + static_cast<size_t>(token) * H;
    const uint16_t* xsf_row = ctx.h_input_x_sf.data() + static_cast<size_t>(token) * (H / 64u);
    std::vector<uint8_t> x2_q(J, 0u);
    std::vector<uint16_t> sf2_q(J / 64u, 0u);
    const float lc = ctx.host_cfg.activation_clamp;

    for (uint32_t a = 0u; a < num_a; ++a) {
        float acc[kBlockN] = {};
        for (uint32_t kb = 0u; kb < H / kBlockK; ++kb) {
            const uint8_t* wt = w1_ptr + weight_tile_byte_offset(a, kb, H);
            for (uint32_t g32 = 0u; g32 < 8u; ++g32) {
                const uint32_t d0 = kb * kBlockK + g32 * 32u;
                const uint32_t sp = d0 / 64u, hi = (d0 / 32u) & 1u;
                const float xs = ue8m0_to_f32(static_cast<uint8_t>(hi ? (xsf_row[sp] >> 8) : (xsf_row[sp] & 0xffu)));
                const uint16_t* wsr = wsf1_ptr + wsf_slice_elem_offset(wsf_exp, num_a, H, a, sp);
                float xf[32];
                for (uint32_t i = 0u; i < 32u; ++i) xf[i] = e4m3fn_to_f32(x_row[d0 + i]) * xs;
                const uint8_t* wg = wt + static_cast<uint64_t>(g32) * kBlockN * 32u;
                for (uint32_t c = 0u; c < kBlockN; ++c) {
                    const float ws = ue8m0_to_f32(static_cast<uint8_t>(hi ? (wsr[c] >> 8) : (wsr[c] & 0xffu)));
                    float dot = 0.0f;
                    for (uint32_t i = 0u; i < 32u; ++i) dot += xf[i] * e4m3fn_to_f32(wg[c * 32u + i]);
                    acc[c] += dot * ws;
                }
            }
        }
        float zval[256];
        for (uint32_t c = 0u; c < 256u; ++c) {
            float gate = bf16_to_f32(f32_to_bf16_rne(acc[c]));
            float up = bf16_to_f32(f32_to_bf16_rne(acc[256u + c]));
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
                for (uint32_t i = 0u; i < 32u; ++i) x2_q[a * 256u + c0 + i] = f32_to_e4m3fn_rn_sat(zval[c0 + i] * inv_s);
            }
            sf2_q[a * 4u + p] = static_cast<uint16_t>(sb[0]) | (static_cast<uint16_t>(sb[1]) << 8);
        }
    }

    std::vector<float> out(H, 0.0f);
    for (uint32_t j = 0u; j < O; ++j) {
        float acc[kBlockN] = {};
        for (uint32_t a = 0u; a < num_a; ++a) {
            const uint8_t* wt = w2_ptr + weight_tile_byte_offset(j, a, J);
            for (uint32_t g32 = 0u; g32 < 8u; ++g32) {
                const uint32_t d0 = a * 256u + g32 * 32u;
                const uint32_t sp = d0 / 64u, hi = (d0 / 32u) & 1u;
                const float xs = ue8m0_to_f32(static_cast<uint8_t>(hi ? (sf2_q[sp] >> 8) : (sf2_q[sp] & 0xffu)));
                const uint16_t* wsr = wsf2_ptr + wsf_slice_elem_offset(wsf_exp, O, J, j, sp);
                float xf[32];
                for (uint32_t i = 0u; i < 32u; ++i) xf[i] = e4m3fn_to_f32(x2_q[d0 + i]) * xs;
                const uint8_t* wg = wt + static_cast<uint64_t>(g32) * kBlockN * 32u;
                for (uint32_t c = 0u; c < kBlockN; ++c) {
                    const float ws = ue8m0_to_f32(static_cast<uint8_t>(hi ? (wsr[c] >> 8) : (wsr[c] & 0xffu)));
                    float dot = 0.0f;
                    for (uint32_t i = 0u; i < 32u; ++i) dot += xf[i] * e4m3fn_to_f32(wg[c * 32u + i]);
                    acc[c] += dot * ws;
                }
            }
        }
        for (uint32_t c = 0u; c < kBlockN; ++c) out[j * kBlockN + c] = bf16_to_f32(f32_to_bf16_rne(acc[c]));
    }
    return out;
}

static void launch_kernel(aclrtFuncHandle fn, const RunConfig& dev_cfg, aclrtStream stream) {
    RunConfig arg = dev_cfg;
    ACL_CHECK(aclrtLaunchKernelWithHostArgs(fn, kMaxAICores, stream, nullptr, &arg, sizeof(arg), nullptr, 0u));
}

static void run_functional_tests(aclrtFuncHandle fn_dwgs, aclrtFuncHandle fn_mock_c, aclrtStream stream) {
    const uint32_t H = 5120u, I = 2304u;

    // Case 1 & 2: README §6 Example #1 (zero) & #2 (0.375) with real D+W+G+S
    for (int ex = 1; ex <= 2; ++ex) {
        DeviceDwgsContext ctx;
        ctx.allocate(1u, 0u, 1u, 1u, 1u, H, I, 4u, 32u, 16u, 8u, 18u, 7u, 7.0f);
        ctx.h_topk_idx[0] = 0;
        ctx.h_topk_weights[0] = 0.5f;
        if (ex == 2) {
            ctx.h_input_x[0] = 0x38u;
            set_w4_elem(ctx.h_w4_l1.data(), H, 0u, 0u, 0x2u);
            set_w4_elem(ctx.h_w4_l1.data(), H, 0u, 256u, 0x2u);
            set_w4_elem(ctx.h_w4_l2.data(), I, 0u, 0u, 0x2u);
        }
        ctx.upload_all(stream);
        launch_kernel(fn_dwgs, ctx.dev_cfg, stream);
        ACL_CHECK(aclrtSynchronizeStream(stream));
        ctx.download_ws(stream);

        CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.d_end, 0u) == 7u);
        CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.w_end, 0u) == 7u);
        CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.s_end, 0u) == 7u);
        CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.g_end, 0u) == 7u);
        CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.nblocks, 0u) == 1u);
        const uint16_t* z_ws = region_ptr<const uint16_t>(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.z, 0u);
        const float expected = (ex == 1) ? 0.0f : 0.375f;
        CHECK(std::fabs(bf16_to_f32(z_ws[z_elem_offset(0u, 0u, 0u, 0u, H)]) - expected) < 1e-4f);
        ctx.free_all();
        std::printf("[PASS] A5 Stage 3 Case %d: README §6 Example #%d (D+W+G+S, Z[0,0]=%.3f)\n", ex, ex, expected);
    }

    // Case 3: Random MXFP8xFP4 end-to-end (L=6, F=1, T=135 -> multi-block 128+7 shared + multi-block routed)
    //         + multi-epoch reuse (epoch 7 -> 12 without clearing d_send_staging/d_recv_inbox)
    {
        const uint32_t L = 6u, F = 1u, T = 135u, P = 6u, B = 24u;
        DeviceDwgsContext ctx;
        ctx.allocate(L, F, T, T, P, H, I, B, 32u, 16u, 12u, 18u, 7u, 10.0f);

        std::mt19937 rng(20261221u);
        const uint8_t fp8_vals[] = {0x30u, 0x34u, 0x38u, 0xb0u, 0xb4u, 0xb8u};
        const uint8_t fp4_vals[] = {0x0u, 0x1u, 0x2u, 0x3u, 0x9u, 0xau};
        for (auto& v : ctx.h_input_x) v = fp8_vals[rng() % 6];
        for (auto& v : ctx.h_w4_l1) v = static_cast<uint8_t>(fp4_vals[rng() % 6] | (fp4_vals[rng() % 6] << 4));
        for (auto& v : ctx.h_w4_l2) v = static_cast<uint8_t>(fp4_vals[rng() % 6] | (fp4_vals[rng() % 6] << 4));
        for (auto& v : ctx.h_shared_w1) v = fp8_vals[rng() % 6];
        for (auto& v : ctx.h_shared_w2) v = fp8_vals[rng() % 6];
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t p = 0u; p < P; ++p) {
                // Leave expert 4 empty for empty-expert lockstep check, and route expert 0 > 128 rows (2 blocks)!
                int64_t e = (p == 0u) ? 0 : static_cast<int64_t>((t + p) % L);
                if (e == 4) e = -1;  // skip -1
                ctx.h_topk_idx[t * P + p] = e;
                ctx.h_topk_weights[t * P + p] = (e < 0) ? 0.0f : (0.15f + 0.05f * static_cast<float>(p));
            }
        }
        ctx.upload_all(stream);

        for (uint32_t ep : {7u, 12u}) {
            ctx.host_cfg.epoch = ep;
            ctx.dev_cfg.epoch = ep;
            if (ep != 7u) {
                // Only clear local signals; keep d_send_staging/d_recv_inbox untouched to test cross-epoch reuse!
                const uint64_t off = ctx.host_cfg.regions.local_signal_zero_begin;
                const uint64_t len = ctx.host_cfg.regions.local_signal_zero_bytes;
                ACL_CHECK(aclrtMemsetAsync(static_cast<uint8_t*>(ctx.d_ws) + off, len, 0, len, stream));
                ACL_CHECK(aclrtSynchronizeStream(stream));
            }
            launch_kernel(fn_dwgs, ctx.dev_cfg, stream);
            ACL_CHECK(aclrtSynchronizeStream(stream));
            ctx.download_ws(stream);

            CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.d_end, 0u) == ep);
            CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.w_end, 0u) == ep);
            CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.s_end, 0u) == ep);
            CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.g_end, 0u) == ep);
            const uint32_t nblocks = *signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.nblocks, 0u);
            CHECK(nblocks >= 7u && nblocks <= B);
            CHECK(expert_count_slot_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions, 4u)->count == 0u);
            CHECK(expert_count_slot_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions, 0u)->count >= 2u);

            const uint16_t* z_ws = region_ptr<const uint16_t>(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.z, 0u);
            float max_abs = 0.0f, max_rel = 0.0f;
            size_t elems = 0u;
            for (uint32_t b = 0u; b < nblocks; ++b) {
                const auto* blk = block_desc_ptr(ctx.host_cfg.workspace_base + ctx.host_cfg.regions.block_desc.offset, b);
                CHECK(blk->epoch == ep && blk->b == b);
                const bool is_sh = (blk->kind == static_cast<uint32_t>(BlockKind::kShared));
                const RowDesc* rows = row_desc_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions, b, 0u);
                const uint32_t chk_rows = std::min(blk->valid, 3u);
                for (uint32_t m = 0u; m < chk_rows; ++m) {
                    const uint32_t tok = is_sh ? (blk->first + m) : rows[m].token;
                    const float alpha = is_sh ? 1.0f : rows[m].alpha;
                    const auto ref = compute_golden_row(ctx, is_sh, is_sh ? 0u : blk->expert, tok, alpha);
                    for (uint32_t h = 0u; h < H; ++h) {
                        const float got = bf16_to_f32(z_ws[z_elem_offset(b, m, h / kBlockN, h % kBlockN, H)]);
                        const float diff = std::fabs(got - ref[h]);
                        const float rel = diff / std::max(std::fabs(ref[h]), 1e-3f);
                        max_abs = std::max(max_abs, diff);
                        max_rel = std::max(max_rel, rel);
                        CHECK(rel < 0.02f || diff < 0.05f);
                        ++elems;
                    }
                }
            }
            std::printf("[PASS] A5 Stage 3 Case 3 (epoch=%u): L=6 F=1 T=135 random D+W+G+S "
                        "(nblocks=%u, checked %zu Z elems, max_abs=%.6f, max_rel=%.6f)\n",
                        ep, nblocks, elems, max_abs, max_rel);
        }
        ctx.free_all();
    }

    // Case 4: B=1 tight ring wraparound with Mock C AIV releasing Free[0]=g after GDone[0]==g + L=7 + F=2
    {
        const uint32_t L = 7u, F = 2u, T = 16u, P = 3u, B = 1u;
        DeviceDwgsContext ctx;
        ctx.allocate(L, F, T, T, P, H, I, B, 32u, 16u, 8u, 18u, 19u, 7.0f, /*enable_mock_c=*/true);
        for (uint32_t t = 0u; t < T; ++t) {
            ctx.h_input_x[static_cast<size_t>(t) * H] = 0x38u;
            ctx.h_topk_idx[t * P + 0u] = 1;
            ctx.h_topk_idx[t * P + 1u] = 4;
            ctx.h_topk_idx[t * P + 2u] = 6;  // forces 3-round W lockstep + 4-block B=1 wraparound!
            ctx.h_topk_weights[t * P + 0u] = 0.5f;
            ctx.h_topk_weights[t * P + 1u] = 0.5f;
            ctx.h_topk_weights[t * P + 2u] = 0.5f;
        }
        ctx.upload_all(stream);
        launch_kernel(fn_mock_c, ctx.dev_cfg, stream);
        ACL_CHECK(aclrtSynchronizeStream(stream));
        ctx.download_ws(stream);

        CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.d_end, 0u) == 19u);
        CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.w_end, 0u) == 19u);
        CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.s_end, 0u) == 19u);
        CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.g_end, 0u) == 19u);
        CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.nblocks, 0u) == 4u);
        CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.block_free, 0u) == 4u);
        CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.w1_free, 0u) == 3u);
        CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.w2_free, 0u) == 3u);
        ctx.free_all();
        std::printf("[PASS] A5 Stage 3 Case 4: B=1 tight-ring wraparound (4 gens) + L=7 3-round + F=2 dual shared\n");
    }

    // Case 5: 4-Pool Abort propagation (64-bit invalid topk_idx -> D aborts -> W/G/S clean drain)
    {
        DeviceDwgsContext ctx;
        ctx.allocate(6u, 0u, 4u, 4u, 2u, H, I, 8u, 32u, 16u, 8u, 18u, 23u, 7.0f);
        for (uint32_t t = 0u; t < 4u; ++t) {
            ctx.h_topk_idx[t * 2u] = 0;
            ctx.h_topk_idx[t * 2u + 1u] = 1;
            ctx.h_topk_weights[t * 2u] = 0.5f;
            ctx.h_topk_weights[t * 2u + 1u] = 0.5f;
        }
        ctx.h_topk_idx[3] = (1LL << 32);  // invalid 64-bit expert index!
        ctx.upload_all(stream);
        launch_kernel(fn_dwgs, ctx.dev_cfg, stream);
        ACL_CHECK(aclrtSynchronizeStream(stream));
        ctx.download_ws(stream);

        CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.abort_slots,
                          static_cast<uint32_t>(PoolId::kD)) == 23u);
        CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.d_end, 0u) == 0u);
        CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.w_end, 0u) == 0u);
        CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.s_end, 0u) == 0u);
        CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.g_end, 0u) == 0u);
        ctx.free_all();
        std::printf("[PASS] A5 Stage 3 Case 5: 4-pool Abort clean drain (invalid 64-bit topk_idx, DEnd=WEnd=SEnd=GEnd=0)\n");
    }
}

static void run_benchmark(aclrtFuncHandle fn_dwgs, aclrtStream stream) {
    const uint32_t H = 5120u, I = 2304u, L = 6u, P = 6u;
    const size_t flush_bytes = 256ull * 1024ull * 1024ull;
    void* d_flush = nullptr;
    ACL_CHECK(aclrtMalloc(&d_flush, flush_bytes, ACL_MEM_MALLOC_HUGE_FIRST));

    struct BenchCase {
        const char* name;
        uint32_t T;
        uint32_t F;
        uint32_t nd;
    };
    const BenchCase cases[] = {
        {"BS=256  L=6 F=1 (16W+12D+18S+32G)", 256u, 1u, 12u},
        {"BS=1024 L=6 F=0 (16W+16D+18S+32G)", 1024u, 0u, 16u},
        {"BS=1024 L=6 F=1 (16W+16D+18S+32G)", 1024u, 1u, 16u},
    };

    for (const auto& bc : cases) {
        const uint32_t max_blocks = (bc.F > 0u ? (bc.T + kBlockM - 1u) / kBlockM : 0u) +
                                    L * ((bc.T + kBlockM - 1u) / kBlockM) + 2u;
        DeviceDwgsContext ctx;
        ctx.allocate(L, bc.F, bc.T, bc.T, P, H, I, max_blocks, 32u, 16u, bc.nd, 18u, 7u, 10.0f);
        std::memset(ctx.h_input_x.data(), 0x38, ctx.h_input_x.size());
        std::memset(ctx.h_w4_l1.data(), 0x22, ctx.h_w4_l1.size());
        std::memset(ctx.h_w4_l2.data(), 0x22, ctx.h_w4_l2.size());
        if (bc.F > 0u) {
            std::memset(ctx.h_shared_w1.data(), 0x38, ctx.h_shared_w1.size());
            std::memset(ctx.h_shared_w2.data(), 0x38, ctx.h_shared_w2.size());
        }
        // Balanced routing: every token visits all 6 local experts once -> exact T rows/expert!
        for (uint32_t t = 0u; t < bc.T; ++t) {
            for (uint32_t p = 0u; p < P; ++p) {
                ctx.h_topk_idx[t * P + p] = static_cast<int64_t>(p);
                ctx.h_topk_weights[t * P + p] = 0.1666667f;
            }
        }
        ctx.upload_all(stream);

        const uint64_t sig_off = ctx.host_cfg.regions.local_signal_zero_begin;
        const uint64_t sig_len = ctx.host_cfg.regions.local_signal_zero_bytes;

        for (bool cold_l2 : {false, true}) {
            constexpr int kWarmup = 5, kIters = 20;
            std::vector<float> times_us;
            times_us.reserve(kIters);
            aclrtEvent ev0 = nullptr, ev1 = nullptr;
            ACL_CHECK(aclrtCreateEvent(&ev0));
            ACL_CHECK(aclrtCreateEvent(&ev1));
            uint32_t ep = 10u;
            for (int it = -kWarmup; it < kIters; ++it, ++ep) {
                ctx.dev_cfg.epoch = ep;
                ACL_CHECK(aclrtMemsetAsync(static_cast<uint8_t*>(ctx.d_ws) + sig_off, sig_len, 0, sig_len, stream));
                if (cold_l2) {
                    ACL_CHECK(aclrtMemsetAsync(d_flush, flush_bytes, (it & 0xff), flush_bytes, stream));
                }
                ACL_CHECK(aclrtRecordEvent(ev0, stream));
                launch_kernel(fn_dwgs, ctx.dev_cfg, stream);
                ACL_CHECK(aclrtRecordEvent(ev1, stream));
                ACL_CHECK(aclrtSynchronizeEvent(ev1));
                float ms = 0.0f;
                ACL_CHECK(aclrtEventElapsedTime(&ms, ev0, ev1));
                if (it >= 0) times_us.push_back(ms * 1000.0f);
            }
            ctx.download_ws(stream);
            const uint32_t last_ep = ep - 1u;
            CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.d_end, 0u) == last_ep);
            CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.w_end, 0u) == last_ep);
            CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.s_end, 0u) == last_ep);
            CHECK(*signal_ptr(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.g_end, 0u) == last_ep);

            std::sort(times_us.begin(), times_us.end());
            const double mean = std::accumulate(times_us.begin(), times_us.end(), 0.0) / times_us.size();
            const float p50 = times_us[times_us.size() / 2u];
            const float p95 = times_us[(times_us.size() * 95u) / 100u];
            std::printf("[BENCH] Stage 3 D+W+G+S | %-34s | %-16s | mean=%7.2f us, p50=%7.2f us, p95=%7.2f us\n",
                        bc.name, cold_l2 ? "Cold L2 (256MiB)" : "Hot L2", mean, p50, p95);
            ACL_CHECK(aclrtDestroyEvent(ev0));
            ACL_CHECK(aclrtDestroyEvent(ev1));
        }
        ctx.free_all();
    }
    ACL_CHECK(aclrtFree(d_flush));
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <dwgs_stage3_npu.o> <device_id> [func|bench|all]\n", argv[0]);
        return 2;
    }
    const char* bin_path = argv[1];
    const int dev_id = std::atoi(argv[2]);
    const std::string mode = (argc >= 4) ? argv[3] : "all";

    ACL_CHECK(aclInit(nullptr));
    ACL_CHECK(aclrtSetDevice(dev_id));
    aclrtStream stream = nullptr;
    ACL_CHECK(aclrtCreateStream(&stream));

    aclrtBinHandle bin = nullptr;
    aclrtFuncHandle fn_dwgs = nullptr;
    aclrtFuncHandle fn_mock_c = nullptr;
    ACL_CHECK(aclrtBinaryLoadFromFile(bin_path, nullptr, &bin));
    ACL_CHECK(aclrtBinaryGetFunction(bin, "megamoe_pooled_dwgs_stage3", &fn_dwgs));
    ACL_CHECK(aclrtBinaryGetFunction(bin, "megamoe_pooled_dwgs_stage3_mock_c", &fn_mock_c));

    if (mode == "func" || mode == "all") {
        run_functional_tests(fn_dwgs, fn_mock_c, stream);
    }
    if (mode == "bench" || mode == "all") {
        run_benchmark(fn_dwgs, stream);
    }

    ACL_CHECK(aclrtBinaryUnLoad(bin));
    ACL_CHECK(aclrtDestroyStream(stream));
    ACL_CHECK(aclrtResetDevice(dev_id));
    ACL_CHECK(aclFinalize());
    std::printf("ALL Stage 3 D+W+G+S Ascend A5 validations PASSED.\n");
    return 0;
}
