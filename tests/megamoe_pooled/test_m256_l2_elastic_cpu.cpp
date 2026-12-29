// Copyright (c) 2026, DeepGEMM Ascend contributors.
// Comprehensive CPU verification suite for:
//   1. Native M256xN256 & M128xN512 3-Pool (W+G+S) and Full 5-Pool (D+W+G+S+C) correctness
//   2. Scheme A 2-Block (2xM128 -> M256xN256) with odd-tail fallback + L2 half-domain modes
//   3. Elastic Dual-Half L2 Affinity Scheduler ablations:
//        - E2-0: baseline
//        - E2-1: strict half-domain (kOptL2HalfStrictBit) -> 0 cross-domain routed reads
//        - E2-2: elastic dual-half (kOptL2HalfElasticBit) -> atomic-free per-half WReady,
//                decoupled dual-half admission under asymmetric half stall, feedback dynamic
//                split_n(e), Shared Tier-1 elastic fill, controlled Tier-3 tail steal
//        - E2-3: elastic + L2 sliding window K_win=2 (w1_free/w2_free) + SwiGLU N-half align
//   4. Arbitrary M-block sizes (tiny tails, single-hot expert, skewed MoE routing, empty experts)
//
// Build & run under BOTH M128xN512 and native M256xN256 (plus ASan/UBSan and TSan):
//   g++ -std=c++20 -O2 -pthread -Wall -Wextra -Werror -Ideep_gemm/include tests/megamoe_pooled/test_m256_l2_elastic_cpu.cpp -o /tmp/test_m256_l2_elastic_m128
//   g++ -std=c++20 -O2 -pthread -Wall -Wextra -Werror -DDEEP_GEMM_POOLED_BLOCK_M=256u -DDEEP_GEMM_POOLED_BLOCK_N=256u -Ideep_gemm/include tests/megamoe_pooled/test_m256_l2_elastic_cpu.cpp -o /tmp/test_m256_l2_elastic_m256

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include <deep_gemm/megamoe_pooled/common.hpp>
#include <deep_gemm/megamoe_pooled/combine/config.hpp>
#include <deep_gemm/megamoe_pooled/dispatch/engine.hpp>
#include <deep_gemm/megamoe_pooled/gmm/gmm.hpp>
#include <deep_gemm/megamoe_pooled/swiglu/swiglu_scheduler.hpp>
#include <deep_gemm/megamoe_pooled/weights/config.hpp>
#include <deep_gemm/megamoe_pooled/weights/engine.hpp>
#include "swiglu_ref.hpp"

using namespace deep_gemm;
using namespace deep_gemm::megamoe_pooled;
using namespace deep_gemm::megamoe_pooled::test_ref;

namespace {

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, __LINE__, #cond);      \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

struct HostMemOps {
    static uint32_t load32(const uint32_t* ptr) { return __atomic_load_n(ptr, __ATOMIC_ACQUIRE); }
    static uint64_t load64(const uint64_t* ptr) { return __atomic_load_n(ptr, __ATOMIC_ACQUIRE); }
    static void store32(uint32_t* ptr, uint32_t val) { __atomic_store_n(ptr, val, __ATOMIC_RELEASE); }
    static void store64(uint64_t* ptr, uint64_t val) { __atomic_store_n(ptr, val, __ATOMIC_RELEASE); }
    static uint32_t fetch_add32(uint32_t* ptr, uint32_t d) { return __atomic_fetch_add(ptr, d, __ATOMIC_ACQ_REL); }
    static uint32_t atomic_add32(uint32_t* ptr, uint32_t d) { return __atomic_fetch_add(ptr, d, __ATOMIC_ACQ_REL); }
    static void barrier_ddr() {
#if !defined(__SANITIZE_THREAD__)
        std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
    }
    static void backoff(uint32_t) { std::this_thread::yield(); }
    static uint64_t now_cycle() { return 0u; }
};

struct AlignedBuf {
    std::vector<uint8_t> raw;
    uint8_t* ptr = nullptr;
    void assign(size_t n, uint8_t v = 0u) {
        raw.assign(n + kRegionAlignBytes, v);
        uintptr_t p = (reinterpret_cast<uintptr_t>(raw.data()) + kRegionAlignBytes - 1u) &
                      ~(kRegionAlignBytes - 1u);
        ptr = reinterpret_cast<uint8_t*>(p);
    }
    uint8_t* data() { return ptr; }
    const uint8_t* data() const { return ptr; }
};

inline float ue8m0_f32(uint8_t eb) {
    return (eb == 255u) ? 0.0f : std::ldexp(1.0f, static_cast<int>(eb) - 127);
}
inline float fp8_f32(uint8_t bits) {
    const uint32_t sign = (bits >> 7) & 1u;
    const uint32_t exp = (bits >> 3) & 0xfu;
    const uint32_t mant = bits & 0x7u;
    if (exp == 15u && mant == 7u) return 0.0f;
    const float v = (exp == 0u) ? std::ldexp(static_cast<float>(mant) / 8.0f, -6)
                                : std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, static_cast<int>(exp) - 7);
    return sign ? -v : v;
}
inline uint8_t unpack_fp4(uint8_t nib) {
    return static_cast<uint8_t>(((nib & 8u) << 4) | ((nib & 7u) << 2));
}

// Balanced non-consecutive dual-half PoolMap (W 4+4 or 8+8, S 4+4 or 8+8, G ng/2 + ng/2)
PoolMap make_balanced_wgs_pool_map(uint32_t ng, uint32_t nw, uint32_t ns) {
    PoolMap pm{};
    for (uint32_t i = 0u; i < kMaxAICores; ++i) { pm.aic_pool[i] = kNone; pm.aic_local_id[i] = kNone; }
    for (uint32_t i = 0u; i < kMaxAIVCores; ++i) { pm.aiv_pool[i] = kNone; pm.aiv_local_id[i] = kNone; }
    pm.pool_size[static_cast<uint32_t>(PoolId::kG)] = ng;
    const uint32_t g0 = (ng + 1u) / 2u;
    const uint32_t g1 = ng - g0;
    for (uint32_t i = 0u; i < g0; ++i) {
        pm.aic_pool[i] = static_cast<uint32_t>(PoolId::kG);
        pm.aic_local_id[i] = i;
    }
    for (uint32_t i = 0u; i < g1; ++i) {
        pm.aic_pool[kNumAICoresPerDomain + i] = static_cast<uint32_t>(PoolId::kG);
        pm.aic_local_id[kNumAICoresPerDomain + i] = g0 + i;
    }
    pm.pool_size[static_cast<uint32_t>(PoolId::kW)] = nw;
    const uint32_t w0 = (nw + 1u) / 2u;
    const uint32_t w1 = nw - w0;
    for (uint32_t i = 0u; i < w0; ++i) {
        pm.aiv_pool[4u * i] = static_cast<uint32_t>(PoolId::kW);
        pm.aiv_local_id[4u * i] = i;
    }
    for (uint32_t i = 0u; i < w1; ++i) {
        pm.aiv_pool[32u + 4u * i] = static_cast<uint32_t>(PoolId::kW);
        pm.aiv_local_id[32u + 4u * i] = w0 + i;
    }
    pm.pool_size[static_cast<uint32_t>(PoolId::kS)] = ns;
    const uint32_t s0 = (ns + 1u) / 2u;
    const uint32_t s1 = ns - s0;
    for (uint32_t i = 0u; i < s0; ++i) {
        pm.aiv_pool[4u * i + 2u] = static_cast<uint32_t>(PoolId::kS);
        pm.aiv_local_id[4u * i + 2u] = i;
    }
    for (uint32_t i = 0u; i < s1; ++i) {
        pm.aiv_pool[32u + 4u * i + 2u] = static_cast<uint32_t>(PoolId::kS);
        pm.aiv_local_id[32u + 4u * i + 2u] = s0 + i;
    }
    return pm;
}

// CPU Weights expander honoring range.n_begin .. range.n_end and optional per-domain delay.
struct CpuDualHalfWeightsExpander {
    uint32_t delay_dom0_us = 0u;
    uint32_t my_dom = 0u;
    std::atomic<uint64_t>* slice_checks = nullptr;

    template <typename StopFn>
    bool expand_worker_slice(
        const weights::WeightsPlan& plan, uint32_t layer_idx, uint32_t expert, uint32_t slot,
        weights::K32Range range, StopFn&& should_stop
    ) {
        if (range.count() == 0u) return true;
        if (my_dom == 0u && delay_dom0_us > 0u) {
            std::this_thread::sleep_for(std::chrono::microseconds(delay_dom0_us));
        }
        const uint32_t H = plan.hidden;
        const uint32_t I = plan.intermediate_hidden;
        const uint32_t n_blocks = plan.layer_n_blocks(layer_idx);
        const uint32_t n_begin = range.n_begin;
        const uint32_t n_end = (range.n_end > 0u && range.n_end <= n_blocks) ? range.n_end : n_blocks;
        const uint8_t* w4_base = reinterpret_cast<const uint8_t*>(
            static_cast<uintptr_t>(layer_idx == 0u ? plan.w4_l1 : plan.w4_l2));
        uint8_t* pool_base = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(
            plan.workspace_base + (layer_idx == 0u ? plan.w1_pool.offset : plan.w2_pool.offset)));

        for (uint32_t n = n_begin; n < n_end; ++n) {
            if (should_stop()) return false;
            for (uint32_t k32 = range.begin; k32 < range.end; ++k32) {
                const uint64_t src_off = (layer_idx == 0u)
                                             ? w4_l1_k32_slice_byte_offset(expert, n, k32, H, I)
                                             : w4_l2_k32_slice_byte_offset(expert, n, k32, H, I);
                const uint64_t dst_off = (layer_idx == 0u)
                                             ? w1_pool_k32_slice_byte_offset(slot, n, k32, H, I)
                                             : w2_pool_k32_slice_byte_offset(slot, n, k32, H, I);
                const uint8_t* src = w4_base + src_off;
                uint8_t* dst = pool_base + dst_off;
                constexpr uint32_t kInBytes = kBlockN * 16u;
                for (uint32_t i = 0u; i < kInBytes; ++i) {
                    const uint8_t p = src[i];
                    dst[2u * i] = unpack_fp4(p & 0x0fu);
                    dst[2u * i + 1u] = unpack_fp4((p >> 4) & 0x0fu);
                }
                if (slice_checks != nullptr) slice_checks->fetch_add(1u, std::memory_order_relaxed);
            }
        }
        return true;
    }
    void drain_writes() { HostMemOps::barrier_ddr(); }
    void finish() { HostMemOps::barrier_ddr(); }
};

// Generic 1-block CPU GMM executor supporting BOTH kBlockN=512 and native kBlockN=256!
struct CpuGmmExecutor {
    uint32_t delay_dom0_us = 0u;
    uint32_t my_dom = 0u;

    template <typename AbortFn>
    void execute(const RunConfig& cfg, const GmmTask& task, GmmDoneRecord& rec, AbortFn&& should_abort) {
        if (my_dom == 0u && delay_dom0_us > 0u) {
            std::this_thread::sleep_for(std::chrono::microseconds(delay_dom0_us));
        }
        rec.slot = task.slot;
        rec.gen = task.gen;
        rec.layer = task.layer;
        rec.n_tile = task.n_tile;
        rec.err_code = static_cast<uint32_t>(ErrorCode::kOk);

        const bool is_linear1 = (task.layer == 1u);
        const bool is_shared = (task.kind == static_cast<uint32_t>(BlockKind::kShared));
        const uint32_t H = cfg.shape.hidden;
        const uint32_t I = cfg.shape.intermediate_hidden;
        const uint32_t Jmax = cfg.shape.j_max();
        const uint32_t Amax = cfg.shape.a_max();
        const uint32_t O = cfg.shape.num_z_slices();
        const uint32_t K = is_linear1 ? H : (is_shared ? cfg.shape.shared_intermediate() : I);
        const uint32_t num_k = K / kBlockK;
        const uint32_t num_n = is_linear1 ? (is_shared ? cfg.shape.a_shared() : cfg.shape.a_routed()) : O;
        constexpr uint32_t kActsPerK = (kBlockK >= (kBlockN / 2u)) ? (kBlockK / (kBlockN / 2u)) : 1u;

        const uint8_t* w_base = nullptr;
        const uint16_t* wsf_base = nullptr;
        uint32_t wsf_expert = 0u;
        if (is_shared) {
            w_base = reinterpret_cast<const uint8_t*>(
                static_cast<uintptr_t>(is_linear1 ? cfg.shared_w1 : cfg.shared_w2));
            wsf_base = reinterpret_cast<const uint16_t*>(
                static_cast<uintptr_t>(is_linear1 ? cfg.shared_wsf1 : cfg.shared_wsf2));
        } else {
            w_base = region_ptr<const uint8_t>(
                cfg.workspace_base, is_linear1 ? cfg.regions.w1_pool : cfg.regions.w2_pool,
                static_cast<uint64_t>(task.expert) * (is_linear1 ? w1_slot_bytes(H, I) : w2_slot_bytes(H, I)));
            wsf_base = reinterpret_cast<const uint16_t*>(
                static_cast<uintptr_t>(is_linear1 ? cfg.wsf_l1 : cfg.wsf_l2));
            wsf_expert = task.expert;
        }

        std::vector<float> acc(static_cast<size_t>(task.valid) * kBlockN, 0.0f);
        for (uint32_t k_blk = 0u; k_blk < num_k; ++k_blk) {
            if (!is_linear1) {
                const uint32_t num_a_cur = is_shared ? cfg.shape.a_shared() : cfg.shape.a_routed();
                for (uint32_t sub_a = 0u; sub_a < kActsPerK; ++sub_a) {
                    const uint32_t act_a = k_blk * kActsPerK + sub_a;
                    if (act_a >= num_a_cur) break;
                    auto* act_sig = signal_ptr(cfg.workspace_base, cfg.regions.act_ready,
                                               act_ready_flat_idx(task.slot, act_a, Amax));
                    while (HostMemOps::load32(act_sig) != task.gen) {
                        if (should_abort()) return;
                        HostMemOps::backoff(16u);
                    }
                }
                HostMemOps::barrier_ddr();
            }

            const uint8_t* w_tile = w_base + weight_tile_byte_offset(task.n_tile, k_blk, K);
            for (uint32_t g32 = 0u; g32 < (kBlockK / 32u); ++g32) {
                const uint32_t d0 = k_blk * kBlockK + g32 * 32u;
                const uint32_t sf_pair = d0 / 64u;
                const uint32_t sf_hi = (d0 / 32u) & 1u;

                const uint16_t* wsf_row = wsf_base + wsf_slice_elem_offset(wsf_expert, num_n, K, task.n_tile, sf_pair);
                float w_scales[kBlockN];
                for (uint32_t c = 0u; c < kBlockN; ++c) {
                    const uint8_t eb = static_cast<uint8_t>(sf_hi ? (wsf_row[c] >> 8) : (wsf_row[c] & 0xffu));
                    w_scales[c] = ue8m0_f32(eb);
                }

                for (uint32_t m = 0u; m < task.valid; ++m) {
                    const uint8_t* x_row = nullptr;
                    uint16_t xsf_val = 0u;
                    if (is_linear1) {
                        if (is_shared) {
                            const uint32_t tok = task.first + m;
                            x_row = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(cfg.input_x)) +
                                    static_cast<uint64_t>(tok) * H + d0;
                            xsf_val = reinterpret_cast<const uint16_t*>(
                                static_cast<uintptr_t>(cfg.input_x_sf))[static_cast<uint64_t>(tok) * (H / 64u) + sf_pair];
                        } else {
                            x_row = region_ptr<const uint8_t>(cfg.workspace_base, cfg.regions.x1,
                                                              x1_byte_offset(task.slot, m, d0, H));
                            xsf_val = *region_ptr<const uint16_t>(
                                cfg.workspace_base, cfg.regions.sf1,
                                sf1_elem_offset(task.slot, m, sf_pair, H) * sizeof(uint16_t));
                        }
                    } else {
                        const uint32_t slice_a = d0 / (kBlockN / 2u);
                        const uint32_t col_in = d0 % (kBlockN / 2u);
                        const uint32_t p_in = col_in / 64u;
                        x_row = region_ptr<const uint8_t>(cfg.workspace_base, cfg.regions.x2,
                                                          x2_byte_offset(task.slot, m, slice_a, col_in, Jmax));
                        xsf_val = *region_ptr<const uint16_t>(
                            cfg.workspace_base, cfg.regions.sf2,
                            sf2_byte_offset(task.slot, slice_a, p_in, m, Jmax));
                    }
                    const float xs = ue8m0_f32(static_cast<uint8_t>(sf_hi ? (xsf_val >> 8) : (xsf_val & 0xffu)));
                    float xf[32];
                    for (uint32_t i = 0u; i < 32u; ++i) xf[i] = fp8_f32(x_row[i]) * xs;

                    const uint8_t* w_g32 = w_tile + static_cast<uint64_t>(g32) * kBlockN * 32u;
                    for (uint32_t c = 0u; c < kBlockN; ++c) {
                        float dot = 0.0f;
                        const uint8_t* wc = w_g32 + static_cast<uint64_t>(c) * 32u;
                        for (uint32_t i = 0u; i < 32u; ++i) dot += xf[i] * fp8_f32(wc[i]);
                        acc[static_cast<size_t>(m) * kBlockN + c] += dot * w_scales[c];
                    }
                }
            }
        }

        if (is_linear1) {
            uint16_t* gu = region_ptr<uint16_t>(cfg.workspace_base, cfg.regions.gu, 0u);
            for (uint32_t m = 0u; m < task.valid; ++m) {
                for (uint32_t c = 0u; c < kBlockN; ++c) {
                    gu[gu_elem_offset(task.slot, task.n_tile, m, c, Amax)] =
                        f32_to_bf16_rne(acc[static_cast<size_t>(m) * kBlockN + c]);
                }
            }
            HostMemOps::barrier_ddr();
            HostMemOps::store32(
                signal_ptr(cfg.workspace_base, cfg.regions.gu_ready, gu_ready_flat_idx(task.slot, task.n_tile, Amax)),
                task.gen);
        } else {
            uint16_t* z = region_ptr<uint16_t>(cfg.workspace_base, cfg.regions.z, 0u);
            for (uint32_t m = 0u; m < task.valid; ++m) {
                for (uint32_t c = 0u; c < kBlockN; ++c) {
                    z[z_elem_offset(task.slot, m, task.n_tile, c, H)] =
                        f32_to_bf16_rne(acc[static_cast<size_t>(m) * kBlockN + c]);
                }
            }
            HostMemOps::barrier_ddr();
            HostMemOps::store32(
                signal_ptr(cfg.workspace_base, cfg.regions.z_ready, z_ready_flat_idx(task.slot, task.n_tile, O)),
                task.gen);
        }
    }
    bool try_attach_deferred_done_atomic(uint32_t*) { return false; }
    void flush_pending() { HostMemOps::barrier_ddr(); }
};

// CPU executor for Scheme A 2-block (M128x2 -> M256xN256 with 1-block fallback).
struct CpuGmmExecutor2B {
    template <typename AbortFn, typename PrefetchFn>
    void execute_with_prefetch(
        const RunConfig& cfg, const GmmTask2B& task, GmmDoneRecord& rec,
        AbortFn&& should_abort, PrefetchFn&& prefetch_next
    ) {
        rec.slot = task.slot;
        rec.gen = task.gen;
        rec.layer = task.layer;
        rec.n_tile = task.n_slice;
        rec.err_code = static_cast<uint32_t>(ErrorCode::kOk);

        const bool is_linear1 = (task.layer == 1u);
        const bool is_shared = (task.kind == static_cast<uint32_t>(BlockKind::kShared));
        const bool is_paired = (task.is_paired != 0u);
        const uint32_t H = cfg.shape.hidden;
        const uint32_t I = cfg.shape.intermediate_hidden;
        const uint32_t Jmax = cfg.shape.j_max();
        const uint32_t Amax = cfg.shape.a_max();
        const uint32_t O = cfg.shape.num_z_slices();
        const uint32_t K = is_linear1 ? H : (is_shared ? cfg.shape.shared_intermediate() : I);
        const uint32_t num_k = K / kBlockK;
        const uint32_t num_n = is_linear1 ? (is_shared ? cfg.shape.a_shared() : cfg.shape.a_routed()) : O;
        const uint32_t c_begin = is_paired ? (task.half * (kBlockN / 2u)) : 0u;
        const uint32_t c_len = is_paired ? (kBlockN / 2u) : kBlockN;

        const uint8_t* w_base = is_shared
            ? reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(is_linear1 ? cfg.shared_w1 : cfg.shared_w2))
            : region_ptr<const uint8_t>(cfg.workspace_base, is_linear1 ? cfg.regions.w1_pool : cfg.regions.w2_pool,
                                         static_cast<uint64_t>(task.expert) *
                                             (is_linear1 ? w1_slot_bytes(H, I) : w2_slot_bytes(H, I)));
        const uint16_t* wsf_base = reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(
            is_shared ? (is_linear1 ? cfg.shared_wsf1 : cfg.shared_wsf2)
                      : (is_linear1 ? cfg.wsf_l1 : cfg.wsf_l2)));
        const uint32_t wsf_expert = is_shared ? 0u : task.expert;

        auto run_one_blk = [&](uint32_t slot, uint32_t gen, uint32_t first, uint32_t valid) {
            std::vector<float> acc(static_cast<size_t>(valid) * c_len, 0.0f);
            for (uint32_t k_blk = 0u; k_blk < num_k; ++k_blk) {
                if (!is_linear1) {
                    auto* act_sig = signal_ptr(cfg.workspace_base, cfg.regions.act_ready,
                                               act_ready_flat_idx(slot, k_blk, Amax));
                    while (HostMemOps::load32(act_sig) != gen) {
                        if (should_abort()) return;
                        HostMemOps::backoff(16u);
                    }
                    HostMemOps::barrier_ddr();
                }
                const uint8_t* w_tile = w_base + weight_tile_byte_offset(task.n_slice, k_blk, K);
                for (uint32_t g32 = 0u; g32 < 8u; ++g32) {
                    const uint32_t d0 = k_blk * kBlockK + g32 * 32u;
                    const uint32_t sf_pair = d0 / 64u;
                    const uint32_t sf_hi = (d0 / 32u) & 1u;
                    const uint16_t* wsf_row = wsf_base + wsf_slice_elem_offset(wsf_expert, num_n, K, task.n_slice, sf_pair);
                    float w_scales[kBlockN];
                    for (uint32_t ci = 0u; ci < c_len; ++ci) {
                        const uint32_t c = c_begin + ci;
                        w_scales[ci] = ue8m0_f32(static_cast<uint8_t>(sf_hi ? (wsf_row[c] >> 8) : (wsf_row[c] & 0xffu)));
                    }
                    for (uint32_t m = 0u; m < valid; ++m) {
                        const uint8_t* x_row = nullptr;
                        uint16_t xsf_val = 0u;
                        if (is_linear1) {
                            if (is_shared) {
                                const uint32_t tok = first + m;
                                x_row = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(cfg.input_x)) +
                                        static_cast<uint64_t>(tok) * H + d0;
                                xsf_val = reinterpret_cast<const uint16_t*>(
                                    static_cast<uintptr_t>(cfg.input_x_sf))[static_cast<uint64_t>(tok) * (H / 64u) + sf_pair];
                            } else {
                                x_row = region_ptr<const uint8_t>(cfg.workspace_base, cfg.regions.x1,
                                                                  x1_byte_offset(slot, m, d0, H));
                                xsf_val = *region_ptr<const uint16_t>(
                                    cfg.workspace_base, cfg.regions.sf1,
                                    sf1_elem_offset(slot, m, sf_pair, H) * sizeof(uint16_t));
                            }
                        } else {
                            x_row = region_ptr<const uint8_t>(cfg.workspace_base, cfg.regions.x2,
                                                              x2_byte_offset(slot, m, k_blk, g32 * 32u, Jmax));
                            xsf_val = *region_ptr<const uint16_t>(
                                cfg.workspace_base, cfg.regions.sf2,
                                sf2_byte_offset(slot, k_blk, g32 / 2u, m, Jmax));
                        }
                        const float xs = ue8m0_f32(static_cast<uint8_t>(sf_hi ? (xsf_val >> 8) : (xsf_val & 0xffu)));
                        float xf[32];
                        for (uint32_t i = 0u; i < 32u; ++i) xf[i] = fp8_f32(x_row[i]) * xs;
                        const uint8_t* w_g32 = w_tile + static_cast<uint64_t>(g32) * kBlockN * 32u;
                        for (uint32_t ci = 0u; ci < c_len; ++ci) {
                            const uint32_t c = c_begin + ci;
                            float dot = 0.0f;
                            const uint8_t* wc = w_g32 + static_cast<uint64_t>(c) * 32u;
                            for (uint32_t i = 0u; i < 32u; ++i) dot += xf[i] * fp8_f32(wc[i]);
                            acc[static_cast<size_t>(m) * c_len + ci] += dot * w_scales[ci];
                        }
                    }
                }
            }
            if (is_linear1) {
                uint16_t* gu = region_ptr<uint16_t>(cfg.workspace_base, cfg.regions.gu, 0u);
                for (uint32_t m = 0u; m < valid; ++m) {
                    for (uint32_t ci = 0u; ci < c_len; ++ci) {
                        gu[gu_elem_offset(slot, task.n_slice, m, c_begin + ci, Amax)] =
                            f32_to_bf16_rne(acc[static_cast<size_t>(m) * c_len + ci]);
                    }
                }
            } else {
                uint16_t* z = region_ptr<uint16_t>(cfg.workspace_base, cfg.regions.z, 0u);
                for (uint32_t m = 0u; m < valid; ++m) {
                    for (uint32_t ci = 0u; ci < c_len; ++ci) {
                        z[z_elem_offset(slot, m, task.n_slice, c_begin + ci, H)] =
                            f32_to_bf16_rne(acc[static_cast<size_t>(m) * c_len + ci]);
                    }
                }
            }
        };

        run_one_blk(task.slot, task.gen, task.first, task.valid);
        if (is_paired) run_one_blk(task.slot1, task.gen1, task.first1, task.valid1);
        prefetch_next();
        HostMemOps::barrier_ddr();
        if (is_paired) {
            uint32_t* hd = gmm2b_half_done_ptr(cfg, task.slot, task.n_slice);
            const uint32_t prev = HostMemOps::fetch_add32(hd, 1u);
            if ((prev & 1u) == 1u) {
                if (is_linear1) {
                    HostMemOps::store32(signal_ptr(cfg.workspace_base, cfg.regions.gu_ready,
                                                   gu_ready_flat_idx(task.slot, task.n_slice, Amax)), task.gen);
                    HostMemOps::store32(signal_ptr(cfg.workspace_base, cfg.regions.gu_ready,
                                                   gu_ready_flat_idx(task.slot1, task.n_slice, Amax)), task.gen1);
                } else {
                    HostMemOps::store32(signal_ptr(cfg.workspace_base, cfg.regions.z_ready,
                                                   z_ready_flat_idx(task.slot, task.n_slice, O)), task.gen);
                    HostMemOps::store32(signal_ptr(cfg.workspace_base, cfg.regions.z_ready,
                                                   z_ready_flat_idx(task.slot1, task.n_slice, O)), task.gen1);
                }
            }
        } else {
            if (is_linear1) {
                HostMemOps::store32(signal_ptr(cfg.workspace_base, cfg.regions.gu_ready,
                                               gu_ready_flat_idx(task.slot, task.n_slice, Amax)), task.gen);
            } else {
                HostMemOps::store32(signal_ptr(cfg.workspace_base, cfg.regions.z_ready,
                                               z_ready_flat_idx(task.slot, task.n_slice, O)), task.gen);
            }
        }
    }
    bool try_attach_deferred_done_atomic(uint32_t*) { return false; }
    void flush_pending() { HostMemOps::barrier_ddr(); }
};

void cpu_swiglu_compute_slice(
    const RunConfig& run, uint32_t /*b*/, uint32_t s, uint32_t g,
    uint32_t kind, uint32_t valid, uint32_t a
) {
    const bool is_shared = (kind == static_cast<uint32_t>(BlockKind::kShared));
    const uint32_t Amax = run.shape.a_max();
    const uint32_t Jmax = run.shape.j_max();
    const uint16_t* gu = region_ptr<const uint16_t>(run.workspace_base, run.regions.gu, 0u);
    uint8_t* x2 = region_ptr<uint8_t>(run.workspace_base, run.regions.x2, 0u);
    uint8_t* sf2 = region_ptr<uint8_t>(run.workspace_base, run.regions.sf2, 0u);
    const RowDesc* rows = row_desc_ptr(run.workspace_base, run.regions, s, 0u);

    constexpr uint32_t kHalfN = kBlockN / 2u;
    constexpr uint32_t kGroups = kHalfN / 32u;
    for (uint32_t m = 0u; m < valid; ++m) {
        const float alpha = is_shared ? 1.0f : rows[m].alpha;
        const uint16_t* gu_row = gu + gu_elem_offset(s, a, m, 0u, Amax);
        float vals[kHalfN];
        for (uint32_t c = 0u; c < kHalfN; ++c) {
            float gate = bf16_to_f32(gu_row[c]);
            float up = bf16_to_f32(gu_row[kHalfN + c]);
            if (gate > run.activation_clamp) gate = run.activation_clamp;
            if (up > run.activation_clamp) up = run.activation_clamp;
            if (up < -run.activation_clamp) up = -run.activation_clamp;
            const float sw = (gate / (1.0f + std::exp(-gate))) * up;
            vals[c] = is_shared ? sw : (sw * alpha);
        }
        uint8_t sf_bytes[kGroups];
        for (uint32_t grp = 0u; grp < kGroups; ++grp) {
            float amax = 0.0f;
            for (uint32_t i = 0u; i < 32u; ++i) amax = std::max(amax, std::fabs(vals[grp * 32u + i]));
            float inv_s = 1.0f;
            sf_bytes[grp] = compute_ue8m0_scale(amax, inv_s);
            uint8_t* x2_dst = x2 + x2_byte_offset(s, m, a, grp * 32u, Jmax);
            for (uint32_t i = 0u; i < 32u; ++i) {
                x2_dst[i] = f32_to_e4m3fn_rn_sat(vals[grp * 32u + i] * inv_s);
            }
        }
        for (uint32_t p = 0u; p < kGroups / 2u; ++p) {
            const uint16_t packed = static_cast<uint16_t>(sf_bytes[2u * p]) |
                                    (static_cast<uint16_t>(sf_bytes[2u * p + 1u]) << 8);
            std::memcpy(sf2 + sf2_byte_offset(s, a, p, m, Jmax), &packed, sizeof(packed));
        }
    }
    HostMemOps::barrier_ddr();
    HostMemOps::store32(
        signal_ptr(run.workspace_base, run.regions.act_ready, act_ready_flat_idx(s, a, Amax)), g);
}

struct CaseResult {
    std::vector<uint16_t> z_bf16;
    uint32_t local_rt = 0u;
    uint32_t cross_rt = 0u;
    uint32_t sh_steals = 0u;
};

CaseResult run_wgs_case(
    uint32_t reserved_opt,
    const std::vector<uint32_t>& rows_per_exp,
    uint32_t shared_tokens,
    uint32_t delay_w_dom0_us = 0u,
    uint32_t delay_g_dom0_us = 0u
) {
    const uint32_t L = static_cast<uint32_t>(rows_per_exp.size());
    const uint32_t H = 1024u;
    const uint32_t I = 768u;  // Odd A_routed=3 for N512 (tests odd N-split!), even A_routed=6 for N256!
    const uint32_t F = (shared_tokens > 0u) ? 1u : 0u;
    const uint32_t T = (shared_tokens > 0u) ? shared_tokens : 16u;
    const uint32_t ng = 8u;   // 4 Dom 0 + 4 Dom 1
    const uint32_t nw = 4u;   // 2 Dom 0 + 2 Dom 1
    const uint32_t ns = 5u;   // 4 SwiGLU (2 Dom 0 + 2 Dom 1) + 1 External AIV Dispatcher!

    struct Blk { uint32_t kind, expert, first, valid; };
    std::vector<Blk> blks;
    if (F > 0u) {
        for (uint32_t f = 0u; f < T; f += kBlockM) {
            blks.push_back({static_cast<uint32_t>(BlockKind::kShared), kNone, f, std::min(kBlockM, T - f)});
        }
    }
    for (uint32_t e = 0u; e < L; ++e) {
        for (uint32_t f = 0u; f < rows_per_exp[e]; f += kBlockM) {
            blks.push_back({static_cast<uint32_t>(BlockKind::kRouted), e, f,
                            std::min(kBlockM, rows_per_exp[e] - f)});
        }
    }
    const uint32_t B = std::max<uint32_t>(4u, static_cast<uint32_t>(blks.size()));

    ShapeConfig sh{};
    sh.num_ranks = 1u;
    sh.rank = 0u;
    sh.num_experts = L;
    sh.num_shared_experts = F;
    sh.num_tokens = T;
    sh.num_max_tokens_per_rank = T;
    sh.num_topk = 2u;
    sh.hidden = H;
    sh.intermediate_hidden = I;
    sh.num_block_slots = B;

    const uint32_t max_n = std::max(sh.a_max(), sh.num_z_slices());
    PoolPrivateSizes priv{};
    priv.g_private_bytes = gmm_private_bytes_for_opt(B, L, max_n, reserved_opt);
    priv.w_private_bytes = weights::required_w_private_bytes(nw, false);
    priv.s_private_bytes = kSwigluPrivateSyncBytes;

    RegionTable rt{};
    CHECK(build_region_table(sh, priv, rt));

    AlignedBuf ws, in_x, in_sf, w4_l1, wsf_l1, w4_l2, wsf_l2, sw1, swsf1, sw2, swsf2;
    ws.assign(static_cast<size_t>(rt.total_bytes), 0u);
    in_x.assign(static_cast<size_t>(T) * H, 0x38u);  // 1.0 in FP8
    in_sf.assign(static_cast<size_t>(T) * (H / 64u) * 2u, 0x7fu);
    w4_l1.assign(static_cast<size_t>(L) * I * H, 0x22u);  // +1.0 packed FP4 pairs
    wsf_l1.assign(static_cast<size_t>(L) * sh.a_routed() * (H / 64u) * kBlockN * 2u, 0x79u);  // 2^-6
    w4_l2.assign(static_cast<size_t>(L) * H * (I / 2u), 0x22u);
    wsf_l2.assign(static_cast<size_t>(L) * sh.num_z_slices() * (I / 64u) * kBlockN * 2u, 0x79u);
    if (F > 0u) {
        sw1.assign(static_cast<size_t>(F) * 2u * I * H, 0x38u);
        swsf1.assign(static_cast<size_t>(sh.a_shared()) * (H / 64u) * kBlockN * 2u, 0x77u);
        sw2.assign(static_cast<size_t>(F) * I * H, 0x38u);
        swsf2.assign(static_cast<size_t>(sh.num_z_slices()) * (sh.shared_intermediate() / 64u) * kBlockN * 2u, 0x77u);
    }

    // Add deterministic per-expert & per-N variation so any cross-slice corruption is caught!
    for (uint32_t e = 0u; e < L; ++e) {
        uint8_t* p1 = w4_l1.data() + w4_l1_expert_byte_offset(e, H, I);
        for (uint32_t n = 0u; n < sh.a_routed(); ++n) {
            const uint8_t nib = static_cast<uint8_t>(2u + ((e + n) % 3u));
            const uint8_t b = static_cast<uint8_t>(nib | (nib << 4));
            std::memset(p1 + w4_k32_slice_byte_offset(n, 0u, H), b, static_cast<size_t>(H / 32u) * kBlockN * 16u);
        }
        uint8_t* p2 = w4_l2.data() + w4_l2_expert_byte_offset(e, H, I);
        for (uint32_t n = 0u; n < sh.num_z_slices(); ++n) {
            const uint8_t nib = static_cast<uint8_t>(2u + ((e + 2u * n) % 3u));
            const uint8_t b = static_cast<uint8_t>(nib | (nib << 4));
            std::memset(p2 + w4_k32_slice_byte_offset(n, 0u, I), b, static_cast<size_t>(I / 32u) * kBlockN * 16u);
        }
    }

    RunConfig cfg{};
    cfg.protocol_version = kProtocolVersion;
    cfg.epoch = 3u;
    cfg.shape = sh;
    cfg.pool_map = make_balanced_wgs_pool_map(ng, nw, ns);
    cfg.regions = rt;
    cfg.workspace_base = reinterpret_cast<uint64_t>(ws.data());
    cfg.workspace_bytes = rt.total_bytes;
    cfg.input_x = reinterpret_cast<uint64_t>(in_x.data());
    cfg.input_x_sf = reinterpret_cast<uint64_t>(in_sf.data());
    cfg.w4_l1 = reinterpret_cast<uint64_t>(w4_l1.data());
    cfg.wsf_l1 = reinterpret_cast<uint64_t>(wsf_l1.data());
    cfg.w4_l2 = reinterpret_cast<uint64_t>(w4_l2.data());
    cfg.wsf_l2 = reinterpret_cast<uint64_t>(wsf_l2.data());
    if (F > 0u) {
        cfg.shared_w1 = reinterpret_cast<uint64_t>(sw1.data());
        cfg.shared_wsf1 = reinterpret_cast<uint64_t>(swsf1.data());
        cfg.shared_w2 = reinterpret_cast<uint64_t>(sw2.data());
        cfg.shared_wsf2 = reinterpret_cast<uint64_t>(swsf2.data());
    }
    cfg.activation_clamp = 7.0f;
    cfg.gmm_deferred_fix_publish = 1u;
    cfg.gmm_dynamic_l2_evict = 1u;
    cfg.reserved = reserved_opt;
    validate_run_config(cfg, false, pool_mask(PoolId::kW) | pool_mask(PoolId::kG) | pool_mask(PoolId::kS));

    // Populate Dispatch snapshot
    std::vector<uint32_t> ecnt(L, 0u);
    for (uint32_t b = 0u; b < blks.size(); ++b) {
        const auto& sp = blks[b];
        const uint32_t s = block_slot(b, B);
        const uint32_t g = block_gen(b, B);
        auto* bd = block_desc_ptr(cfg.workspace_base + rt.block_desc.offset, s);
        bd->epoch = cfg.epoch; bd->b = b; bd->kind = sp.kind;
        bd->expert = sp.expert; bd->first = sp.first; bd->valid = sp.valid;
        auto* rows = row_desc_ptr(cfg.workspace_base, rt, s, 0u);
        for (uint32_t m = 0u; m < sp.valid; ++m) {
            rows[m].src_rank = 0u;
            rows[m].token = (sp.first + m) % T;
            rows[m].topk_pos = 0u;
            rows[m].return_id = b * kBlockM + m;
            rows[m].alpha = (sp.kind == static_cast<uint32_t>(BlockKind::kShared))
                                ? 1.0f : (0.5f + 0.1f * static_cast<float>((m + sp.expert) % 4u));
            if (sp.kind == static_cast<uint32_t>(BlockKind::kRouted)) {
                uint8_t* xr = region_ptr<uint8_t>(cfg.workspace_base, rt.x1, x1_byte_offset(s, m, 0u, H));
                std::memset(xr, 0x38u, H);
                uint16_t* xsr = region_ptr<uint16_t>(cfg.workspace_base, rt.sf1, sf1_elem_offset(s, m, 0u, H) * 2u);
                std::fill(xsr, xsr + (H / 64u), static_cast<uint16_t>(0x7b7bu));  // 2^-4
            }
        }
        if (sp.kind == static_cast<uint32_t>(BlockKind::kRouted)) ++ecnt[sp.expert];
        HostMemOps::store32(signal_ptr(cfg.workspace_base, rt.plan_ready, s), g);
        HostMemOps::store32(signal_ptr(cfg.workspace_base, rt.x_ready, s), g);
    }
    for (uint32_t e = 0u; e < L; ++e) {
        auto* ec = expert_count_slot_ptr(cfg.workspace_base, rt, e);
        ec->count = ecnt[e];
        HostMemOps::barrier_ddr();
        HostMemOps::store32(&ec->ready_epoch, cfg.epoch);
    }
    HostMemOps::store32(signal_ptr(cfg.workspace_base, rt.nblocks, 0u), static_cast<uint32_t>(blks.size()));
    HostMemOps::barrier_ddr();
    HostMemOps::store32(signal_ptr(cfg.workspace_base, rt.d_end, 0u), cfg.epoch);

    const bool use_2b = (kBlockM == 128u && kBlockN == 512u && (reserved_opt & kOptGmmM256N256Bit) != 0u);
    std::vector<std::thread> threads;

    // Pool W threads
    weights::WeightsPlan wplan{};
    weights::load_weights_plan(cfg, wplan);
    for (uint32_t wid = 0u; wid < nw; ++wid) {
        const uint32_t wdom = ((wplan.w_dom1_mask >> wid) & 1ull) ? 1u : 0u;
        threads.emplace_back([&, wid, wdom]() {
            CpuDualHalfWeightsExpander exp{delay_w_dom0_us, wdom, nullptr};
            weights::run_weights_worker<HostMemOps>(wplan, wid, nw, exp);
        });
    }
    // External AIV GMM Dispatcher thread (Pool S last lid)
    threads.emplace_back([&]() {
        if (use_2b) run_gmm_dispatcher_worker_2b<HostMemOps>(cfg, false);
        else run_gmm_dispatcher_worker<HostMemOps>(cfg, false);
    });
    // Pool G worker threads
    for (uint32_t gid = 0u; gid < ng; ++gid) {
        const uint32_t gdom = (gid < (ng + 1u) / 2u) ? 0u : 1u;
        threads.emplace_back([&, gid, gdom]() {
            if (use_2b) {
                CpuGmmExecutor2B exec2b{};
                run_gmm_worker_2b<HostMemOps>(cfg, gid, exec2b, /*external_dispatcher=*/true);
            } else {
                CpuGmmExecutor exec{delay_g_dom0_us, gdom};
                run_gmm_worker<HostMemOps>(cfg, gid, exec, /*external_dispatcher=*/true);
            }
        });
    }
    // Pool S SwiGLU threads (lid 0..ns-2)
    uint32_t* s_done = signal_ptr(cfg.workspace_base, rt.s_private, 0u);
    for (uint32_t sid = 0u; sid < ns - 1u; ++sid) {
        threads.emplace_back([&, sid]() {
            CHECK(swiglu::run_swiglu_pool_impl<HostMemOps>(cfg, sid, ns - 1u, cpu_swiglu_compute_slice, s_done));
        });
    }
    for (auto& th : threads) th.join();

    // Verify all lifecycle signals & zero errors
    CHECK(HostMemOps::load32(signal_ptr(cfg.workspace_base, rt.w_end, 0u)) == cfg.epoch);
    CHECK(HostMemOps::load32(signal_ptr(cfg.workspace_base, rt.g_end, 0u)) == cfg.epoch);
    CHECK(HostMemOps::load32(signal_ptr(cfg.workspace_base, rt.s_end, 0u)) == cfg.epoch);
    for (uint32_t e = 0u; e < L; ++e) {
        CHECK(HostMemOps::load32(signal_ptr(cfg.workspace_base, rt.w1_ready, e)) == 1u);
        CHECK(HostMemOps::load32(signal_ptr(cfg.workspace_base, rt.w2_ready, e)) == 1u);
        CHECK(HostMemOps::load32(signal_ptr(cfg.workspace_base, rt.w1_free, e)) == 1u);
        CHECK(HostMemOps::load32(signal_ptr(cfg.workspace_base, rt.w2_free, e)) == 1u);
    }
    for (uint32_t p = 0u; p < kNumPools; ++p) {
        CHECK(HostMemOps::load32(signal_ptr(cfg.workspace_base, rt.abort_slots, p)) == 0u);
    }

    CaseResult out{};
    const uint16_t* z_ptr = region_ptr<const uint16_t>(cfg.workspace_base, rt.z, 0u);
    out.z_bf16.assign(z_ptr, z_ptr + static_cast<size_t>(B) * kBlockM * H);
    out.local_rt = HostMemOps::load32(region_ptr<uint32_t>(cfg.workspace_base, rt.g_private, kGmmHeaderStatLocalRoutedOff));
    out.cross_rt = HostMemOps::load32(region_ptr<uint32_t>(cfg.workspace_base, rt.g_private, kGmmHeaderStatCrossRoutedOff));
    out.sh_steals = HostMemOps::load32(region_ptr<uint32_t>(cfg.workspace_base, rt.g_private, kGmmHeaderStatSharedStealsOff));
    return out;
}

void verify_bit_exact_z(const CaseResult& a, const CaseResult& b) {
    CHECK(a.z_bf16.size() == b.z_bf16.size());
    for (size_t i = 0u; i < a.z_bf16.size(); ++i) {
        CHECK(a.z_bf16[i] == b.z_bf16[i]);
    }
}

void test_all_l2_modes_and_shapes() {
    // 1. Balanced + odd-tail + empty expert (tests w1_free/w2_free on empty expert + K_win=2 sliding window!)
    const std::vector<uint32_t> skewed_with_empty = {
        kBlockM * 2u + 37u,  // e=0: 3 blocks (tests 2B pair + odd tail!)
        0u,                  // e=1: EMPTY expert (must still publish w1_free/w2_free!)
        kBlockM + 19u,       // e=2: 2 blocks
        kBlockM * 2u,        // e=3: 2 full blocks
        13u,                 // e=4: tiny tail block
        kBlockM + 5u,        // e=5: 2 blocks
    };
    const uint32_t shared_tok = kBlockM + 23u;

    const auto r_base = run_wgs_case(0u, skewed_with_empty, shared_tok);
    const auto r_strict = run_wgs_case(kOptL2HalfStrictBit, skewed_with_empty, shared_tok);
    const auto r_elastic = run_wgs_case(kOptL2HalfElasticBit, skewed_with_empty, shared_tok,
                                        /*delay_w_dom0_us=*/300u, /*delay_g_dom0_us=*/200u);
    const auto r_e23 = run_wgs_case(kOptL2HalfElasticBit | kOptL2WindowSwigluHalfBit,
                                    skewed_with_empty, shared_tok,
                                    /*delay_w_dom0_us=*/200u, /*delay_g_dom0_us=*/150u);

    verify_bit_exact_z(r_base, r_strict);
    verify_bit_exact_z(r_base, r_elastic);
    verify_bit_exact_z(r_base, r_e23);
    CHECK(r_strict.cross_rt == 0u && r_strict.local_rt > 0u);
    CHECK(r_elastic.local_rt > 0u);
    CHECK(r_e23.local_rt > 0u);

    std::printf("[PASS] E2-0/1/2/3 skewed+empty (kBlockM=%u, kBlockN=%u): strict cross=%u/%u, elastic cross=%u/%u (sh_steal=%u), e23 cross=%u/%u\n",
                kBlockM, kBlockN,
                r_strict.cross_rt, r_strict.local_rt + r_strict.cross_rt,
                r_elastic.cross_rt, r_elastic.local_rt + r_elastic.cross_rt, r_elastic.sh_steals,
                r_e23.cross_rt, r_e23.local_rt + r_e23.cross_rt);

    // 2. Single hot expert (arbitrary M = 3*kBlockM + 7, all other experts empty)
    const std::vector<uint32_t> single_hot = {kBlockM * 3u + 7u, 0u, 0u, 0u};
    const auto sh_base = run_wgs_case(0u, single_hot, kBlockM);
    const auto sh_e23 = run_wgs_case(kOptL2HalfElasticBit | kOptL2WindowSwigluHalfBit, single_hot, kBlockM);
    verify_bit_exact_z(sh_base, sh_e23);
    std::printf("[PASS] single-hot arbitrary M=%u (kBlockM=%u, kBlockN=%u) bit-exact\n",
                kBlockM * 3u + 7u, kBlockM, kBlockN);

    // 3. Scheme A (2xM128 -> M256xN256) combined with E2-0, E2-1, E2-2, E2-3 when kBlockM=128, kBlockN=512
    if constexpr (kBlockM == 128u && kBlockN == 512u) {
        const auto s2b_base = run_wgs_case(kOptGmmM256N256Bit, skewed_with_empty, shared_tok);
        const auto s2b_strict = run_wgs_case(kOptGmmM256N256Bit | kOptL2HalfStrictBit, skewed_with_empty, shared_tok);
        const auto s2b_e23 = run_wgs_case(kOptGmmM256N256Bit | kOptL2HalfElasticBit | kOptL2WindowSwigluHalfBit,
                                          skewed_with_empty, shared_tok, 200u, 150u);
        verify_bit_exact_z(r_base, s2b_base);
        verify_bit_exact_z(r_base, s2b_strict);
        verify_bit_exact_z(r_base, s2b_e23);
        CHECK(s2b_strict.cross_rt == 0u && s2b_strict.local_rt > 0u);
        std::printf("[PASS] Scheme A 2-block M256xN256 + E2-0/1/2/3 bit-exact (strict cross=%u/%u, e23 cross=%u/%u)\n",
                    s2b_strict.cross_rt, s2b_strict.local_rt + s2b_strict.cross_rt,
                    s2b_e23.cross_rt, s2b_e23.local_rt + s2b_e23.cross_rt);
    }
}

}  // namespace

int main() {
    test_all_l2_modes_and_shapes();
    std::printf("ALL M256 + Elastic Dual-Half L2 CPU tests PASSED (kBlockM=%u, kBlockN=%u).\n",
                kBlockM, kBlockN);
    return 0;
}
