// Copyright (c) 2026, DeepGEMM Ascend contributors.
// MegaMoE v2 Stage 2 CPU multi-threaded integration test:
//   ② Weights (real weights::run_weights_worker)
// + ③ GMM     (real run_gmm_worker)
// + ④ SwiGLU  (real run_swiglu_pool_impl using s_private atomic counter)
//
// Host pre-populates Block/Row/X1/SF1/ExpertBlockCount/PlanReady/XReady/DEnd (replacing D),
// and sets B >= nblocks (MM-007 plan 7A flat slots, no C Free required).
//
// Build & run:
//   g++ -std=c++20 -O2 -pthread -Wall -Wextra -Werror -Ideep_gemm/include tests/megamoe_pooled/test_wgs_cpu.cpp -o /tmp/test_wgs_cpu && /tmp/test_wgs_cpu

#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#include <deep_gemm/megamoe_pooled/common.hpp>
#include <deep_gemm/megamoe_pooled/gmm/gmm_scheduler.hpp>
#include <deep_gemm/megamoe_pooled/swiglu/swiglu_scheduler.hpp>
#include <deep_gemm/megamoe_pooled/weights/config.hpp>
#include <deep_gemm/megamoe_pooled/weights/engine.hpp>
#include "swiglu_ref.hpp"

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

struct HostAtomicMemOps {
    static uint32_t load32(const uint32_t* ptr) {
        return __atomic_load_n(ptr, __ATOMIC_ACQUIRE);
    }
    static uint64_t load64(const uint64_t* ptr) {
        return __atomic_load_n(ptr, __ATOMIC_ACQUIRE);
    }
    static void store32(uint32_t* ptr, uint32_t val) {
        __atomic_store_n(ptr, val, __ATOMIC_RELEASE);
    }
    static void store64(uint64_t* ptr, uint64_t val) {
        __atomic_store_n(ptr, val, __ATOMIC_RELEASE);
    }
    static uint32_t fetch_add32(uint32_t* ptr, uint32_t delta) {
        return __atomic_fetch_add(ptr, delta, __ATOMIC_ACQ_REL);
    }
    static uint32_t atomic_add32(uint32_t* ptr, uint32_t delta) {
        return __atomic_fetch_add(ptr, delta, __ATOMIC_ACQ_REL);
    }
    static void barrier_ddr() {
#if !defined(__SANITIZE_THREAD__)
        std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
    }
    static void backoff(uint32_t) {
        std::this_thread::yield();
    }
    static uint64_t now_cycle() { return 0u; }
};

struct AlignedBytes {
    std::vector<uint8_t> storage;
    uint8_t* ptr = nullptr;
    size_t sz = 0u;

    void assign(size_t n, uint8_t v = 0u) {
        sz = n;
        storage.assign(n + kRegionAlignBytes, v);
        uintptr_t p = (reinterpret_cast<uintptr_t>(storage.data()) + kRegionAlignBytes - 1u) &
                      ~(kRegionAlignBytes - 1u);
        ptr = reinterpret_cast<uint8_t*>(p);
    }
    uint8_t* data() { return ptr; }
    const uint8_t* data() const { return ptr; }
};

static inline float ue8m0_to_float(uint8_t exp_byte) {
    if (exp_byte == 255u) return 0.0f;
    return std::ldexp(1.0f, static_cast<int>(exp_byte) - 127);
}

static inline float fp8_e4m3_to_float(uint8_t bits) {
    const uint32_t sign = (bits >> 7) & 1u;
    const uint32_t exp = (bits >> 3) & 0xfu;
    const uint32_t mant = bits & 0x7u;
    float val = 0.0f;
    if (exp == 0u) {
        val = std::ldexp(static_cast<float>(mant) / 8.0f, -6);
    } else if (exp == 15u && mant == 7u) {
        return 0.0f;
    } else {
        val = std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, static_cast<int>(exp) - 7);
    }
    return sign ? -val : val;
}

static inline uint8_t unpack_fp4_nibble_to_fp8(uint8_t v) {
    return static_cast<uint8_t>(((v & 8u) << 4) | ((v & 7u) << 2));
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

// Real CPU backend for ② Weights: expands assigned K32 strips byte-for-byte identically to A5 kernel.
struct CpuWeightsExpander {
    template <typename StopFn>
    bool expand_worker_slice(
        const weights::WeightsPlan& plan, uint32_t layer_idx, uint32_t expert, uint32_t slot,
        weights::K32Range range, StopFn&& should_stop
    ) {
        if (range.count() == 0u) return true;
        const uint32_t H = plan.hidden;
        const uint32_t I = plan.intermediate_hidden;
        const uint32_t N_blocks = plan.layer_n_blocks(layer_idx);
        const uint32_t n_begin = range.n_begin;
        const uint32_t n_end = (range.n_end > 0u && range.n_end <= N_blocks) ? range.n_end : N_blocks;
        if (n_begin >= n_end) return true;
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
                constexpr uint32_t kInBytes = kBlockN * 16u;  // 8192 B
                for (uint32_t i = 0u; i < kInBytes; ++i) {
                    const uint8_t p = src[i];
                    dst[2u * i] = unpack_fp4_nibble_to_fp8(p & 0x0fu);
                    dst[2u * i + 1u] = unpack_fp4_nibble_to_fp8((p >> 4) & 0x0fu);
                }
            }
        }
        return true;
    }
    void drain_writes() { HostAtomicMemOps::barrier_ddr(); }
    void finish() { HostAtomicMemOps::barrier_ddr(); }
};

// Real CPU backend for ③ GMM tile executor (matches gmm_kernel.hpp semantics).
struct CpuGmmTileExecutor {
    bool fail_last_g2 = false;

    template <typename AbortFn>
    void execute(const RunConfig& cfg, const GmmTask& task, GmmDoneRecord& rec, AbortFn&& should_abort) {
        rec.slot = task.slot;
        rec.gen = task.gen;
        rec.layer = task.layer;
        rec.n_tile = task.n_tile;
        rec.err_code = static_cast<uint32_t>(ErrorCode::kOk);
        rec.err_obj_kind = static_cast<uint32_t>(ObjectKind::kNone);
        rec.err_obj_id = kNone;
        rec.err_expected = 0u;
        rec.err_observed = 0u;
        const bool is_linear1 = (task.layer == 1u);
        const bool is_shared = (task.kind == static_cast<uint32_t>(BlockKind::kShared));
        if (fail_last_g2 && !is_linear1 && task.n_tile == 0u) {
            // Unified workers stay alive through GEnd. Wait for the other
            // G2 tile to retire. The non-unified fast path exits workers early.
            auto* hdr = gmm_header_ptr(cfg);
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            auto peer_retired = [&] {
                if (!unified_wsg_eligible(cfg)) return HostAtomicMemOps::load32(&hdr->aborted_workers.value) > 0u;
                uint32_t count = 0u;
                for (uint32_t w = 0; w < cfg.pool_map.pool_size[uint32_t(PoolId::kG)]; ++w)
                    count += HostAtomicMemOps::load32(wsg_done_ptr(cfg.workspace_base, cfg.regions.g_private, w));
                return count > cfg.shape.a_routed();
            };
            while (!peer_retired()) {
                CHECK(std::chrono::steady_clock::now() < deadline);
                std::this_thread::yield();
            }
            rec.err_code = static_cast<uint32_t>(ErrorCode::kWaitTimeout);
            rec.err_obj_kind = static_cast<uint32_t>(ObjectKind::kLogicalBlock);
            rec.err_obj_id = task.b;
            return;
        }
        const uint32_t H = cfg.shape.hidden;
        const uint32_t I = cfg.shape.intermediate_hidden;
        const uint32_t Jmax = cfg.shape.j_max();
        const uint32_t Amax = cfg.shape.a_max();
        const uint32_t O = cfg.shape.num_z_slices();
        const uint32_t K = is_linear1 ? H : (is_shared ? cfg.shape.shared_intermediate() : I);
        const uint32_t num_k = K / kBlockK;
        const uint32_t num_n = is_linear1 ? (is_shared ? cfg.shape.a_shared() : cfg.shape.a_routed()) : O;

        const uint8_t* w_base = nullptr;
        const uint16_t* wsf_base = nullptr;
        uint32_t wsf_expert = 0u;
        if (is_shared) {
            w_base = reinterpret_cast<const uint8_t*>(
                static_cast<uintptr_t>(is_linear1 ? cfg.shared_w1 : cfg.shared_w2));
            wsf_base = reinterpret_cast<const uint16_t*>(
                static_cast<uintptr_t>(is_linear1 ? cfg.shared_wsf1 : cfg.shared_wsf2));
        } else {
            const uint32_t w_ring = wpool_ring_slots(cfg.reserved);
            const uint32_t wslot = (w_ring != 0u) ? (task.expert % w_ring) : task.expert;
            w_base = region_ptr<const uint8_t>(
                cfg.workspace_base, is_linear1 ? cfg.regions.w1_pool : cfg.regions.w2_pool,
                wslot * (is_linear1 ? w1_slot_bytes(H, I) : w2_slot_bytes(H, I)));
            wsf_base = reinterpret_cast<const uint16_t*>(
                static_cast<uintptr_t>(is_linear1 ? cfg.wsf_l1 : cfg.wsf_l2));
            wsf_expert = task.expert;
        }

        std::vector<float> acc(static_cast<size_t>(task.valid) * kBlockN, 0.0f);

        const bool skip_act_ready =
            (!is_linear1) &&
            ((task.flags & static_cast<uint32_t>(GmmTaskFlags::kAllActReady)) != 0u);
        if (skip_act_ready) {
            HostAtomicMemOps::barrier_ddr();
        }
        for (uint32_t k_blk = 0u; k_blk < num_k; ++k_blk) {
            if (!is_linear1 && !skip_act_ready) {
                auto* act_sig = signal_ptr(cfg.workspace_base, cfg.regions.act_ready,
                                           act_ready_flat_idx(task.slot, k_blk, Amax));
                while (HostAtomicMemOps::load32(act_sig) != task.gen) {
                    if (should_abort()) return;
                    HostAtomicMemOps::backoff(16u);
                }
                HostAtomicMemOps::barrier_ddr();
            }

            const uint8_t* w_tile = w_base + weight_tile_byte_offset(task.n_tile, k_blk, K);
            for (uint32_t g32 = 0u; g32 < 8u; ++g32) {
                const uint32_t d0 = k_blk * kBlockK + g32 * 32u;
                const uint32_t sf_pair = d0 / 64u;
                const uint32_t sf_hi = (d0 / 32u) & 1u;

                const uint64_t wsf_off = wsf_slice_elem_offset(wsf_expert, num_n, K, task.n_tile, sf_pair);
                const uint16_t* wsf_row = wsf_base + wsf_off;
                float w_scales[kBlockN];
                for (uint32_t c = 0u; c < kBlockN; ++c) {
                    const uint8_t eb = static_cast<uint8_t>(sf_hi ? (wsf_row[c] >> 8) : (wsf_row[c] & 0xffu));
                    w_scales[c] = ue8m0_to_float(eb);
                }

                for (uint32_t m = 0u; m < task.valid; ++m) {
                    const uint8_t* x_row = nullptr;
                    uint16_t xsf_pair_val = 0u;
                    if (is_linear1) {
                        if (is_shared) {
                            const uint32_t tok = task.first + m;
                            x_row = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(cfg.input_x)) +
                                    static_cast<uint64_t>(tok) * H + d0;
                            xsf_pair_val = reinterpret_cast<const uint16_t*>(
                                static_cast<uintptr_t>(cfg.input_x_sf))[static_cast<uint64_t>(tok) * (H / 64u) + sf_pair];
                        } else {
                            x_row = region_ptr<const uint8_t>(cfg.workspace_base, cfg.regions.x1,
                                                              x1_byte_offset(task.slot, m, d0, H));
                            xsf_pair_val = *region_ptr<const uint16_t>(
                                cfg.workspace_base, cfg.regions.sf1,
                                sf1_elem_offset(task.slot, m, sf_pair, H) * sizeof(uint16_t));
                        }
                    } else {
                        x_row = region_ptr<const uint8_t>(cfg.workspace_base, cfg.regions.x2,
                                                          x2_byte_offset(task.slot, m, k_blk, g32 * 32u, Jmax));
                        xsf_pair_val = *region_ptr<const uint16_t>(
                            cfg.workspace_base, cfg.regions.sf2,
                            sf2_byte_offset(task.slot, k_blk, g32 / 2u, m, Jmax));
                    }
                    const uint8_t xeb = static_cast<uint8_t>(sf_hi ? (xsf_pair_val >> 8) : (xsf_pair_val & 0xffu));
                    const float xs = ue8m0_to_float(xeb);
                    float xf[32];
                    for (uint32_t i = 0u; i < 32u; ++i) xf[i] = fp8_e4m3_to_float(x_row[i]) * xs;

                    const uint8_t* w_g32 = w_tile + static_cast<uint64_t>(g32) * kBlockN * 32u;
                    for (uint32_t c = 0u; c < kBlockN; ++c) {
                        float dot = 0.0f;
                        const uint8_t* wc = w_g32 + static_cast<uint64_t>(c) * 32u;
                        for (uint32_t i = 0u; i < 32u; ++i) dot += xf[i] * fp8_e4m3_to_float(wc[i]);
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
            HostAtomicMemOps::barrier_ddr();
            HostAtomicMemOps::store32(
                signal_ptr(cfg.workspace_base, cfg.regions.gu_ready,
                           gu_ready_flat_idx(task.slot, task.n_tile, Amax)),
                task.gen);
        } else {
            uint16_t* z = region_ptr<uint16_t>(cfg.workspace_base, cfg.regions.z, 0u);
            for (uint32_t m = 0u; m < task.valid; ++m) {
                for (uint32_t c = 0u; c < kBlockN; ++c) {
                    z[z_elem_offset(task.slot, m, task.n_tile, c, H)] =
                        f32_to_bf16_rne(acc[static_cast<size_t>(m) * kBlockN + c]);
                }
            }
            HostAtomicMemOps::barrier_ddr();
            HostAtomicMemOps::store32(
                signal_ptr(cfg.workspace_base, cfg.regions.z_ready,
                           z_ready_flat_idx(task.slot, task.n_tile, O)),
                task.gen);
        }
    }
    void flush_pending() { HostAtomicMemOps::barrier_ddr(); }
    void finish() { HostAtomicMemOps::barrier_ddr(); }
};

// Real CPU backend for ④ SwiGLU tile engine (matches swiglu_kernel.hpp bit-for-bit via swiglu_ref.hpp).
struct CpuSwigluTileEngine {
    void operator()(const RunConfig& run, uint32_t, uint32_t s, uint32_t g,
                    uint32_t kind, uint32_t valid, uint32_t a) const {
        uint8_t* x2_base = region_ptr<uint8_t>(run.workspace_base, run.regions.x2, 0u);
        uint8_t* sf2_base = region_ptr<uint8_t>(run.workspace_base, run.regions.sf2, 0u);
        swiglu_quant_slice_ref(run, s, kind, valid, a, x2_base, sf2_base);
        HostAtomicMemOps::barrier_ddr();
        HostAtomicMemOps::store32(
            signal_ptr(run.workspace_base, run.regions.act_ready,
                       act_ready_flat_idx(s, a, run.shape.a_max())),
            g);
    }
};

struct BlockSpec {
    uint32_t kind;
    uint32_t expert;
    uint32_t first;
    uint32_t valid;
    std::vector<float> alphas;
};

struct WgsEnv {
    RunConfig cfg{};
    AlignedBytes ws;
    AlignedBytes input_x;
    AlignedBytes input_x_sf;
    AlignedBytes w4_l1;
    AlignedBytes wsf_l1;
    AlignedBytes w4_l2;
    AlignedBytes wsf_l2;
    AlignedBytes shared_w1;
    AlignedBytes shared_wsf1;
    AlignedBytes shared_w2;
    AlignedBytes shared_wsf2;

    void init(uint32_t L, uint32_t F, uint32_t T, uint32_t Tmax, uint32_t H, uint32_t I,
              uint32_t B, uint32_t nw, uint32_t ng, uint32_t ns, uint32_t epoch = 7u, float clamp_val = 7.0f) {
        cfg = RunConfig{};
        cfg.protocol_version = kProtocolVersion;
        cfg.epoch = epoch;
        cfg.activation_clamp = clamp_val;

        cfg.shape.num_ranks = 1u;
        cfg.shape.rank = 0u;
        cfg.shape.num_experts = L;
        cfg.shape.num_shared_experts = F;
        cfg.shape.num_tokens = T;
        cfg.shape.num_max_tokens_per_rank = Tmax;
        cfg.shape.num_topk = 1u;
        cfg.shape.hidden = H;
        cfg.shape.intermediate_hidden = I;
        cfg.shape.num_block_slots = B;

        cfg.pool_map = make_pool_map(ng, 0u, nw, ns, 0u);

        PoolPrivateSizes priv{};
        priv.g_private_bytes = gmm_private_bytes(B, L);
        priv.w_private_bytes = weights::required_w_private_bytes(nw, false);
        priv.s_private_bytes = kSwigluPrivateSyncBytes;
        CHECK(build_region_table(cfg.shape, priv, cfg.regions));

        ws.assign(static_cast<size_t>(cfg.regions.total_bytes), 0u);
        cfg.workspace_base = reinterpret_cast<uint64_t>(ws.data());
        cfg.workspace_bytes = cfg.regions.total_bytes;

        input_x.assign(static_cast<size_t>(std::max(Tmax, 1u)) * H, 0u);
        input_x_sf.assign(static_cast<size_t>(std::max(Tmax, 1u)) * (H / 64u) * 2u, 0u);
        std::memset(input_x_sf.data(), 0x7f, input_x_sf.sz);
        cfg.input_x = reinterpret_cast<uint64_t>(input_x.data());
        cfg.input_x_sf = reinterpret_cast<uint64_t>(input_x_sf.data());

        w4_l1.assign(static_cast<size_t>(L) * I * H, 0u);
        wsf_l1.assign(static_cast<size_t>(L) * cfg.shape.a_routed() * (H / 64u) * kBlockN * 2u, 0u);
        std::memset(wsf_l1.data(), 0x85, wsf_l1.sz);  // 133 (+6)
        w4_l2.assign(static_cast<size_t>(L) * H * (I / 2u), 0u);
        wsf_l2.assign(static_cast<size_t>(L) * cfg.shape.num_z_slices() * (I / 64u) * kBlockN * 2u, 0u);
        std::memset(wsf_l2.data(), 0x85, wsf_l2.sz);  // 133 (+6)
        cfg.w4_l1 = reinterpret_cast<uint64_t>(w4_l1.data());
        cfg.wsf_l1 = reinterpret_cast<uint64_t>(wsf_l1.data());
        cfg.w4_l2 = reinterpret_cast<uint64_t>(w4_l2.data());
        cfg.wsf_l2 = reinterpret_cast<uint64_t>(wsf_l2.data());

        if (F > 0u) {
            shared_w1.assign(static_cast<size_t>(F) * 2u * I * H, 0u);
            shared_wsf1.assign(static_cast<size_t>(cfg.shape.a_shared()) * (H / 64u) * kBlockN * 2u, 0u);
            std::memset(shared_wsf1.data(), 0x7f, shared_wsf1.sz);
            shared_w2.assign(static_cast<size_t>(F) * I * H, 0u);
            shared_wsf2.assign(static_cast<size_t>(cfg.shape.num_z_slices()) * (F * I / 64u) * kBlockN * 2u, 0u);
            std::memset(shared_wsf2.data(), 0x7f, shared_wsf2.sz);
            cfg.shared_w1 = reinterpret_cast<uint64_t>(shared_w1.data());
            cfg.shared_wsf1 = reinterpret_cast<uint64_t>(shared_wsf1.data());
            cfg.shared_w2 = reinterpret_cast<uint64_t>(shared_w2.data());
            cfg.shared_wsf2 = reinterpret_cast<uint64_t>(shared_wsf2.data());
        }

        zero_local_signals_host(ws.data(), cfg.regions);
        const uint32_t wgs_mask = pool_mask(PoolId::kW) | pool_mask(PoolId::kG) | pool_mask(PoolId::kS);
        CHECK(validate_run_config_status(cfg, false, wgs_mask) == ValidateStatus::kOk);
    }

    void publish_dispatch_snapshot(const std::vector<BlockSpec>& blocks, bool publish_xready = true) {
        const uint32_t L = cfg.shape.local_experts();
        const uint32_t B = cfg.shape.num_block_slots;
        CHECK(blocks.size() <= B);  // MM-007 plan 7A flat slots (g == 1)

        std::vector<uint32_t> expert_cnt(L, 0u);
        for (uint32_t b = 0u; b < blocks.size(); ++b) {
            const auto& sp = blocks[b];
            const uint32_t s = block_slot(b, B);
            const uint32_t g = block_gen(b, B);
            auto* blk = block_desc_ptr(cfg.workspace_base + cfg.regions.block_desc.offset, s);
            blk->epoch = cfg.epoch;
            blk->b = b;
            blk->kind = sp.kind;
            blk->expert = sp.expert;
            blk->first = sp.first;
            blk->valid = sp.valid;

            auto* rows = row_desc_ptr(cfg.workspace_base, cfg.regions, s, 0u);
            for (uint32_t m = 0u; m < sp.valid; ++m) {
                rows[m].src_rank = 0u;
                rows[m].token = sp.first + m;
                rows[m].topk_pos = (sp.kind == static_cast<uint32_t>(BlockKind::kShared)) ? kNone : 0u;
                rows[m].return_id = (sp.kind == static_cast<uint32_t>(BlockKind::kShared)) ? kNone : (b * 128u + m);
                rows[m].alpha = (sp.kind == static_cast<uint32_t>(BlockKind::kShared))
                                    ? 1.0f
                                    : (m < sp.alphas.size() ? sp.alphas[m] : 1.0f);
            }
            if (sp.kind == static_cast<uint32_t>(BlockKind::kRouted)) {
                ++expert_cnt[sp.expert];
            }
            HostAtomicMemOps::store32(signal_ptr(cfg.workspace_base, cfg.regions.plan_ready, s), g);
            if (publish_xready) {
                if (unified_wsg_eligible(cfg)) {
                    const auto& desc = block_slot_ptr(cfg.workspace_base, cfg.regions, s)->desc;
                    const uint64_t input = wsg_pack_input(g, desc.expert, desc.first, desc.valid);
                    auto* word = wsg_input_ptr(cfg.workspace_base, cfg.regions.g_private, s);
                    HostAtomicMemOps::store64(word, input);
                }
                HostAtomicMemOps::store32(signal_ptr(cfg.workspace_base, cfg.regions.x_ready, s), g);
            }
        }
        for (uint32_t e = 0u; e < L; ++e) {
            auto* ec = expert_count_slot_ptr(cfg.workspace_base, cfg.regions, e);
            ec->count = expert_cnt[e];
            HostAtomicMemOps::barrier_ddr();
            HostAtomicMemOps::store32(&ec->ready_epoch, cfg.epoch);
        }
        HostAtomicMemOps::store32(signal_ptr(cfg.workspace_base, cfg.regions.nblocks, 0u),
                                  static_cast<uint32_t>(blocks.size()));
        HostAtomicMemOps::store32(signal_ptr(cfg.workspace_base, cfg.regions.d_end, 0u), cfg.epoch);
    }

    void run_wgs_threads(bool inject_abort = false, bool external_disp = false, bool fail_last_g2 = false) {
        const uint32_t nw = cfg.pool_map.pool_size[static_cast<uint32_t>(PoolId::kW)];
        const uint32_t ng = cfg.pool_map.pool_size[static_cast<uint32_t>(PoolId::kG)];
        const uint32_t ns = cfg.pool_map.pool_size[static_cast<uint32_t>(PoolId::kS)];

        weights::WeightsPlan wplan{};
        weights::load_weights_plan(cfg, wplan);

        uint32_t* s_done_counter = signal_ptr(cfg.workspace_base, cfg.regions.s_private, 0u);
        CpuSwigluTileEngine swiglu_engine{};

        std::vector<std::thread> threads;
        threads.reserve(nw + ng + ns + (external_disp ? 1u : 0u) + (inject_abort ? 1u : 0u));

        for (uint32_t i = 0u; i < nw; ++i) {
            threads.emplace_back([&, i]() {
                CpuWeightsExpander exp{};
                weights::run_weights_worker<HostAtomicMemOps>(wplan, i, nw, exp);
            });
        }
        if (external_disp) {
            threads.emplace_back([&]() {
                run_gmm_dispatcher_worker<HostAtomicMemOps>(cfg);
            });
        }
        for (uint32_t i = 0u; i < ng; ++i) {
            threads.emplace_back([&, i]() {
                CpuGmmTileExecutor exec{fail_last_g2};
                run_gmm_worker<HostAtomicMemOps>(cfg, i, exec, external_disp);
            });
        }
        const uint32_t workers = external_disp && unified_wsg_eligible(cfg) ? ns - 1u : ns;
        for (uint32_t i = 0u; i < workers; ++i) {
            threads.emplace_back([&, i]() {
                (void)swiglu::run_swiglu_pool_impl<HostAtomicMemOps>(cfg, i, workers, swiglu_engine, s_done_counter);
            });
        }
        if (inject_abort) {
            threads.emplace_back([&]() {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                HostAtomicMemOps::store32(signal_ptr(cfg.workspace_base, cfg.regions.peer_abort, 0u), cfg.epoch);
            });
        }
        for (auto& t : threads) t.join();
    }
};

void test_readme_examples() {
    const uint32_t H = 5120u, I = 2304u;
    // Example #1: all zero -> SF2 == 0x6969, Z == 0, WEnd=SEnd=GEnd=7
    {
        WgsEnv env;
        env.init(1u, 0u, 1u, 1u, H, I, 4u, 4u, 4u, 4u, 7u, 7.0f);
        std::vector<BlockSpec> blocks = {{0u, 0u, 0u, 1u, {0.5f}}};
        env.publish_dispatch_snapshot(blocks);
        env.run_wgs_threads();

        CHECK(*signal_ptr(env.cfg.workspace_base, env.cfg.regions.w_end, 0u) == 7u);
        CHECK(*signal_ptr(env.cfg.workspace_base, env.cfg.regions.s_end, 0u) == 7u);
        CHECK(*signal_ptr(env.cfg.workspace_base, env.cfg.regions.g_end, 0u) == 7u);
        CHECK(*signal_ptr(env.cfg.workspace_base, env.cfg.regions.g_done, 0u) == 1u);
        CHECK(*signal_ptr(env.cfg.workspace_base, env.cfg.regions.w1_ready, 0u) == 1u);
        CHECK(*signal_ptr(env.cfg.workspace_base, env.cfg.regions.w2_ready, 0u) == 1u);
        const uint16_t* sf2 = region_ptr<const uint16_t>(env.cfg.workspace_base, env.cfg.regions.sf2, 0u);
        CHECK(sf2[0] == 0x6969u);
        const uint16_t* z = region_ptr<const uint16_t>(env.cfg.workspace_base, env.cfg.regions.z, 0u);
        for (uint32_t h = 0u; h < H; ++h) CHECK(z[h] == 0u);
    }

    // Example #2: unit channel, alpha=0.5, clamp=7 -> Z[0,0] == 0.375
    {
        WgsEnv env;
        env.init(1u, 0u, 1u, 1u, H, I, 4u, 4u, 4u, 4u, 7u, 7.0f);
        // X1[0, 0, 0] = 1.0 (E4M3FN = 0x38), SF1 = 127 (0x7f7f)
        uint8_t* x1 = region_ptr<uint8_t>(env.cfg.workspace_base, env.cfg.regions.x1, 0u);
        uint16_t* sf1 = region_ptr<uint16_t>(env.cfg.workspace_base, env.cfg.regions.sf1, 0u);
        std::memset(sf1, 0x7f, env.cfg.regions.sf1.bytes);
        x1[0] = 0x38u;
        set_w4_elem(env.w4_l1.data(), H, 0u, 0u, 0x2u);
        set_w4_elem(env.w4_l1.data(), H, 0u, 256u, 0x2u);
        set_w4_elem(env.w4_l2.data(), I, 0u, 0u, 0x2u);

        std::vector<BlockSpec> blocks = {{0u, 0u, 0u, 1u, {0.5f}}};
        env.publish_dispatch_snapshot(blocks);
        env.run_wgs_threads();

        CHECK(*signal_ptr(env.cfg.workspace_base, env.cfg.regions.w_end, 0u) == 7u);
        CHECK(*signal_ptr(env.cfg.workspace_base, env.cfg.regions.s_end, 0u) == 7u);
        CHECK(*signal_ptr(env.cfg.workspace_base, env.cfg.regions.g_end, 0u) == 7u);
        const uint16_t* z = region_ptr<const uint16_t>(env.cfg.workspace_base, env.cfg.regions.z, 0u);
        CHECK(bf16_to_f32(z[0]) == 0.375f);
        for (uint32_t h = 1u; h < H; ++h) CHECK(z[h] == 0u);
    }
    std::printf("[PASS] test_wgs_readme_examples (#1 zero & #2 0.375)\n");
}

void test_l7_rotation_empty_and_f2_shared_zerocopy() {
    const uint32_t H = 1024u, I = 512u, L = 7u, F = 2u;
    WgsEnv env;
    env.init(L, F, 32u, 32u, H, I, 12u, 8u, 8u, 8u, 11u, 7.0f);

    // Populate distinctive weights on non-empty routed experts {1, 2, 4, 6} (e=0, 3, 5 are EMPTY!)
    // and shared F=2 weights.
    const uint32_t active_experts[] = {1u, 2u, 4u, 6u};
    for (uint32_t e : active_experts) {
        uint8_t* w1e = env.w4_l1.data() + w4_l1_expert_byte_offset(e, H, I);
        uint8_t* w2e = env.w4_l2.data() + w4_l2_expert_byte_offset(e, H, I);
        set_w4_elem(w1e, H, 0u, 0u, 0x2u);
        set_w4_elem(w1e, H, 0u, 256u, 0x2u);
        set_w4_elem(w2e, I, 0u, e, 0x2u);  // Distinctive output col == e
    }
    // Shared W1/W2 (FP8 NZ directly): map input d=0 -> gate c=0 & up c=256 (slice 0) and gate c=512 & up c=768 (slice 1)
    env.shared_w1.data()[weight_tile_byte_offset(0u, 0u, H) + 0u * 32u + 0u] = 0x38u;
    env.shared_w1.data()[weight_tile_byte_offset(0u, 0u, H) + 256u * 32u + 0u] = 0x38u;
    env.shared_w2.data()[weight_tile_byte_offset(0u, 0u, F * I) + 10u * 32u + 0u] = 0x38u;

    // Shared input in external input_x (zero-copy! X1 left poisoned with 0x77 for shared slot)
    for (uint32_t t = 0u; t < 17u; ++t) {
        env.input_x.data()[static_cast<size_t>(t) * H + 0u] = 0x38u;  // 1.0
    }
    std::memset(region_ptr<uint8_t>(env.cfg.workspace_base, env.cfg.regions.sf1, 0u),
                0x7f, env.cfg.regions.sf1.bytes);

    std::vector<BlockSpec> blocks = {
        {1u, kNone, 0u, 17u, {}},            // b=0: shared zero-copy, F=2, tail valid=17
        {0u, 1u, 0u, 5u, {0.5f, 0.5f, 0.5f, 0.5f, 0.5f}},
        {0u, 1u, 5u, 3u, {0.5f, 0.5f, 0.5f}},  // multi-block expert 1
        {0u, 2u, 0u, 4u, {0.5f, 0.5f, 0.5f, 0.5f}},
        {0u, 4u, 0u, 2u, {0.5f, 0.5f}},
        {0u, 6u, 0u, 1u, {0.5f}},            // round 3 on slot 0 after empty e=0 and e=3!
    };
    // Fill X1[b, m, 0] = 1.0 for routed blocks; poison X1[0] for shared block to prove zero-copy!
    std::memset(region_ptr<uint8_t>(env.cfg.workspace_base, env.cfg.regions.x1, 0u), 0x77, 128u * H);
    for (uint32_t b = 1u; b < blocks.size(); ++b) {
        for (uint32_t m = 0u; m < blocks[b].valid; ++m) {
            *region_ptr<uint8_t>(env.cfg.workspace_base, env.cfg.regions.x1, x1_byte_offset(b, m, 0u, H)) = 0x38u;
        }
    }

    env.publish_dispatch_snapshot(blocks);
    env.run_wgs_threads();

    CHECK(*signal_ptr(env.cfg.workspace_base, env.cfg.regions.w_end, 0u) == 11u);
    CHECK(*signal_ptr(env.cfg.workspace_base, env.cfg.regions.s_end, 0u) == 11u);
    CHECK(*signal_ptr(env.cfg.workspace_base, env.cfg.regions.g_end, 0u) == 11u);
    // Full-L upfront weight pools: all L=7 experts published W1Ready[e]=W2Ready[e]=1
    for (uint32_t e = 0u; e < L; ++e) {
        CHECK(*signal_ptr(env.cfg.workspace_base, env.cfg.regions.w1_ready, e) == 1u);
        CHECK(*signal_ptr(env.cfg.workspace_base, env.cfg.regions.w2_ready, e) == 1u);
    }

    const uint16_t* z = region_ptr<const uint16_t>(env.cfg.workspace_base, env.cfg.regions.z, 0u);
    // Shared block b=0: alpha=1.0 -> swiglu(1,1)=0.7310586 -> quantized 0.75 at col 10!
    for (uint32_t m = 0u; m < 17u; ++m) {
        const float got = bf16_to_f32(z[z_elem_offset(0u, m, 0u, 10u, H)]);
        CHECK(std::fabs(got - 0.75f) < 1e-4f);
    }
    // Routed blocks: col == expert equals 0.375f
    for (uint32_t b = 1u; b < blocks.size(); ++b) {
        const uint32_t e = blocks[b].expert;
        for (uint32_t m = 0u; m < blocks[b].valid; ++m) {
            const float got = bf16_to_f32(z[z_elem_offset(b, m, 0u, e, H)]);
            CHECK(got == 0.375f);
        }
    }
    std::printf("[PASS] test_wgs_l7_rotation_empty_and_f2_shared_zerocopy (3-round lockstep + F=2 zero-copy)\n");
}

void test_three_pool_abort() {
    const uint32_t H = 1024u, I = 512u;
    // A. Delayed PeerAbort while G waits on XReady & S waits on GUReady (W is decoupled from G)
    {
        WgsEnv env;
        env.init(6u, 0u, 4u, 4u, H, I, 4u, 4u, 4u, 4u, 13u, 7.0f);
        std::vector<BlockSpec> blocks = {{0u, 0u, 0u, 4u, {0.5f, 0.5f, 0.5f, 0.5f}}};
        env.publish_dispatch_snapshot(blocks, /*publish_xready=*/false);
        env.run_wgs_threads(/*inject_abort=*/true);

        CHECK(*signal_ptr(env.cfg.workspace_base, env.cfg.regions.s_end, 0u) == 0u);
        CHECK(*signal_ptr(env.cfg.workspace_base, env.cfg.regions.g_end, 0u) == 0u);
    }
    // B. Pre-active PeerAbort: none of W/G/S may forge End signals
    {
        WgsEnv env;
        env.init(6u, 0u, 4u, 4u, H, I, 4u, 4u, 4u, 4u, 13u, 7.0f);
        std::vector<BlockSpec> blocks = {{0u, 0u, 0u, 4u, {0.5f, 0.5f, 0.5f, 0.5f}}};
        env.publish_dispatch_snapshot(blocks, /*publish_xready=*/false);
        HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.peer_abort, 0u), 13u);
        env.run_wgs_threads(/*inject_abort=*/false);

        CHECK(*signal_ptr(env.cfg.workspace_base, env.cfg.regions.w_end, 0u) == 0u);
        CHECK(*signal_ptr(env.cfg.workspace_base, env.cfg.regions.s_end, 0u) == 0u);
        CHECK(*signal_ptr(env.cfg.workspace_base, env.cfg.regions.g_end, 0u) == 0u);
    }
    std::printf("[PASS] test_wgs_three_pool_abort (clean drain, zero forged End signals)\n");
}

void test_ring2_ring3_and_halfdom_locality() {
    const uint32_t H = 1024u, I = 1280u, L = 6u, F = 1u;  // A_routed = 5 (odd -> exercises 3:2 / 2:3 alt split)
    struct Case {
        uint32_t ring_bit;
        bool use_bit27_rot8;
    };
    const Case cases[4] = {
        {kGmmOptWPoolRing2, false},
        {kGmmOptWPoolRing3, false},
        {kGmmOptWPoolRing2, true},
        {kGmmOptWPoolRing3, true},
    };
    for (const auto& c : cases) {
        WgsEnv env;
        env.init(L, F, 32u, 32u, H, I, 16u, 8u, 8u, 8u, 17u, 7.0f);
        // Place half of W & S workers in Die 0 (AIV 0..31) and half in Die 1 (AIV 32..63)
        for (uint32_t i = 0u; i < kMaxAIVCores; ++i) {
            env.cfg.pool_map.aiv_pool[i] = kNone;
            env.cfg.pool_map.aiv_local_id[i] = kNone;
        }
        for (uint32_t k = 0u; k < 4u; ++k) {
            env.cfg.pool_map.aiv_pool[2u * k] = static_cast<uint32_t>(PoolId::kW);
            env.cfg.pool_map.aiv_local_id[2u * k] = k;
            env.cfg.pool_map.aiv_pool[32u + 2u * k] = static_cast<uint32_t>(PoolId::kW);
            env.cfg.pool_map.aiv_local_id[32u + 2u * k] = 4u + k;
            env.cfg.pool_map.aiv_pool[2u * k + 1u] = static_cast<uint32_t>(PoolId::kS);
            env.cfg.pool_map.aiv_local_id[2u * k + 1u] = k;
            env.cfg.pool_map.aiv_pool[32u + 2u * k + 1u] = static_cast<uint32_t>(PoolId::kS);
            env.cfg.pool_map.aiv_local_id[32u + 2u * k + 1u] = 4u + k;
        }
        // Place half of G AICs in Die 0 (AIC 0..15) and half in Die 1 (AIC 16..31)
        for (uint32_t i = 0u; i < kMaxAICores; ++i) {
            env.cfg.pool_map.aic_pool[i] = kNone;
            env.cfg.pool_map.aic_local_id[i] = kNone;
        }
        for (uint32_t k = 0u; k < 4u; ++k) {
            env.cfg.pool_map.aic_pool[k] = static_cast<uint32_t>(PoolId::kG);
            env.cfg.pool_map.aic_local_id[k] = k;
            env.cfg.pool_map.aic_pool[16u + k] = static_cast<uint32_t>(PoolId::kG);
            env.cfg.pool_map.aic_local_id[16u + k] = 4u + k;
        }
        env.cfg.reserved = c.ring_bit | 131072u | 524288u | 1048576u | 2097152u |
                           4194304u | 67108864u | kGmmOptSwigluHalfDomA | kGmmOptAutoL2Cache;
        if (c.use_bit27_rot8) {
            env.cfg.reserved |= 134217728u;
            env.cfg.flags |= weights::kFlagWeightsRotateEnable |
                             weights::kFlagWeightsRotateActive8 |
                             (2u << weights::kFlagWeightsRotateGranShift);
        }

        const uint32_t active_experts[] = {0u, 1u, 2u, 4u, 5u};  // expert 3 empty
        for (uint32_t e : active_experts) {
            uint8_t* w1e = env.w4_l1.data() + w4_l1_expert_byte_offset(e, H, I);
            uint8_t* w2e = env.w4_l2.data() + w4_l2_expert_byte_offset(e, H, I);
            set_w4_elem(w1e, H, 0u, 0u, 0x2u);
            set_w4_elem(w1e, H, 0u, 256u, 0x2u);
            set_w4_elem(w1e, H, 0u, 4u * kBlockN + 0u, 0x2u);
            set_w4_elem(w1e, H, 0u, 4u * kBlockN + 256u, 0x2u);
            set_w4_elem(w2e, I, 0u, e, 0x2u);
            set_w4_elem(w2e, I, 4u * 256u, kBlockN + e, 0x2u);
        }
        env.shared_w1.data()[weight_tile_byte_offset(0u, 0u, H) + 0u * 32u + 0u] = 0x38u;
        env.shared_w1.data()[weight_tile_byte_offset(0u, 0u, H) + 256u * 32u + 0u] = 0x38u;
        env.shared_w2.data()[weight_tile_byte_offset(0u, 0u, F * I) + 12u * 32u + 0u] = 0x38u;
        for (uint32_t t = 0u; t < 4u; ++t) {
            env.input_x.data()[static_cast<size_t>(t) * H + 0u] = 0x38u;
        }
        std::memset(region_ptr<uint8_t>(env.cfg.workspace_base, env.cfg.regions.sf1, 0u),
                    0x7f, env.cfg.regions.sf1.bytes);

        std::vector<BlockSpec> blocks = {
            {1u, kNone, 0u, 4u, {}},
            {0u, 0u, 0u, 2u, {0.5f, 0.5f}},
            {0u, 1u, 0u, 2u, {0.5f, 0.5f}},
            {0u, 2u, 0u, 2u, {0.5f, 0.5f}},
            {0u, 4u, 0u, 2u, {0.5f, 0.5f}},
            {0u, 5u, 0u, 2u, {0.5f, 0.5f}},
        };
        for (uint32_t b = 1u; b < blocks.size(); ++b) {
            for (uint32_t m = 0u; m < blocks[b].valid; ++m) {
                *region_ptr<uint8_t>(env.cfg.workspace_base, env.cfg.regions.x1, x1_byte_offset(b, m, 0u, H)) = 0x38u;
            }
        }

        env.publish_dispatch_snapshot(blocks);
        env.run_wgs_threads(/*inject_abort=*/false, /*external_disp=*/c.use_bit27_rot8);

        CHECK(*signal_ptr(env.cfg.workspace_base, env.cfg.regions.w_end, 0u) == 17u);
        CHECK(*signal_ptr(env.cfg.workspace_base, env.cfg.regions.s_end, 0u) == 17u);
        CHECK(*signal_ptr(env.cfg.workspace_base, env.cfg.regions.g_end, 0u) == 17u);
        for (uint32_t e = 0u; e < L; ++e) {
            CHECK(*signal_ptr(env.cfg.workspace_base, env.cfg.regions.w1_ready, e) == 1u);
            CHECK(*signal_ptr(env.cfg.workspace_base, env.cfg.regions.w2_ready, e) == 1u);
            CHECK(*signal_ptr(env.cfg.workspace_base, env.cfg.regions.w1_free, e) == 17u);
            CHECK(*signal_ptr(env.cfg.workspace_base, env.cfg.regions.w2_free, e) == 17u);
        }
        const uint16_t* z = region_ptr<const uint16_t>(env.cfg.workspace_base, env.cfg.regions.z, 0u);
        for (uint32_t m = 0u; m < 4u; ++m) {
            CHECK(std::fabs(bf16_to_f32(z[z_elem_offset(0u, m, 0u, 12u, H)]) - 0.75f) < 1e-4f);
        }
        for (uint32_t b = 1u; b < blocks.size(); ++b) {
            const uint32_t e = blocks[b].expert;
            for (uint32_t m = 0u; m < blocks[b].valid; ++m) {
                CHECK(bf16_to_f32(z[z_elem_offset(b, m, 0u, e, H)]) == 0.375f);
                CHECK(bf16_to_f32(z[z_elem_offset(b, m, 1u, e, H)]) == 0.375f);
            }
        }
    }
    std::printf("[PASS] test_wgs_ring2_ring3_and_halfdom_locality (OldRing & bit27+rot8 x Ring2/Ring3 + SwiGLU-HalfA + AutoL2)\n");
}

void test_late_g2_fault() {
    for (uint32_t flags : {0u, kWsgPaceFlagUnifiedSched, kWsgPaceFlagTaskMirror}) {
        WgsEnv env;
        env.init(1u, 0u, 4u, 4u, 1024u, 1024u, 4u, 4u, 8u, 4u);
        auto& cfg = env.cfg;
        cfg.reserved = 134217728u;
        cfg.w_pace_flags = 64u | flags;
        cfg.flags_ext = kFlagExtCombineReadyRing;
        env.publish_dispatch_snapshot({{0u, 0u, 0u, 4u, {}}});
        env.run_wgs_threads(false, true, true);
        CHECK(gmm_header_ptr(cfg)->aborted_workers.value == 8u);
        CHECK(error_slot_ptr(cfg.workspace_base, cfg.regions, PoolId::kG)->record.code ==
              static_cast<uint32_t>(ErrorCode::kWaitTimeout));
        CHECK(*signal_ptr(cfg.workspace_base, cfg.regions.g_end, 0u) == 0u);
        CHECK(*signal_ptr(cfg.workspace_base, cfg.regions.g_done, 0u) == 0u);
        CHECK(*combine_ready_ring_ptr(cfg.workspace_base, cfg.regions) == 0u);
    }
    std::puts("[PASS] test_late_g2_fault");
}

void test_task_mirror() {
    // Force all four possible phases of a 128 B-aligned workspace relative
    // to a 512 B sector. Keep canaries on both sides of the 4 KiB write.
    constexpr uint64_t poison = 0xdeadbeefdeadbeefull;
    alignas(512) uint64_t storage[(201u * kSignalStrideBytes + 512u) / sizeof(uint64_t)];
    alignas(512) uint64_t image[kTaskMirrorWords];
    RegionEntry region{};
    for (uint32_t phase = 0u; phase < 512u; phase += kSignalStrideBytes) {
        const uint64_t ws = uintptr_t(storage) + phase;
        for (auto& word : storage) word = poison;
        auto* base = task_ring_ptr(ws, region, kUnifiedGRingLine, kWsgPaceFlagTaskMirror);
        CHECK(uintptr_t(base) % 512u == 0u);
        CHECK(uintptr_t(base) >= ws + kUnifiedGRingLine * kSignalStrideBytes);
        CHECK(uintptr_t(base + 512u) <= ws + kUnifiedTaskEndLine * kSignalStrideBytes);
        TaskRingPublisher<HostAtomicMemOps, true> tasks{base, image};
        tasks.init();
        tasks.flush();
        CHECK(base[0] == poison);  // empty cycle
        for (uint32_t seq = 1u; seq <= 19u; ++seq) {
            tasks.wait();
            const uint32_t worker = (seq & 1u) ? 0u : 63u;
            tasks.store(kUnifiedGRingLine + worker, (seq - 1u) & 7u, seq);
            tasks.flush();
            tasks.wait();
            for (uint32_t w = 0; w < 64u; ++w) {
                const auto* q = task_ring_ptr(ws, region, kUnifiedGRingLine + w, kWsgPaceFlagTaskMirror);
                CHECK(q == base + w * 8u);
                for (uint32_t j = 0; j < 8u; ++j) {
                    uint32_t last = 0u;
                    if (w == ((j & 1u) ? 63u : 0u) && seq > j) last = j + 1u + ((seq - j - 1u) / 8u) * 8u;
                    CHECK(q[j] == last);
                }
            }
            CHECK(base[-1] == poison && base[512] == poison);
        }
    }
    std::puts("[PASS] test_task_mirror");
}

void test_wsg_simt_state() {
    wsg::State st{};
    alignas(128) uint64_t ring[64 * 16]{};
    st.g_domain[0] = 15u;
    st.g_count[0] = 6u;
    st.ranges[0][0] = {unified_pack_g_u64(5u, 1u, 2u, 128u, 99u, 0u, 1u, 0u, 0u, 1u) &
                        ((1ull << 56u) - 1u), 0u, 6u};
    st.depth_mask[kUnifiedGDepth - 3] = 1u;
    st.depth_mask[kUnifiedGDepth - 2] = 5u;
    st.depth_mask[kUnifiedGDepth - 1] = 7u;
    st.tail[0] = 7u;
    st.tail[2] = 2040u;
    wsg::issue<HostAtomicMemOps>(&st, ring, false);
    const uint32_t workers[] = {0, 0, 2, 0, 1, 2};
    uint32_t seq[] = {7, 0, 2040};
    for (uint32_t n = 0; n < 6; ++n) {
        const uint32_t w = workers[n];
        const uint32_t q = ++seq[w];
        CHECK(ring[w * 16 + ((q-1u)&7u)] == unified_pack_g_u64(5,1,2,128,99,n,1,0,0,q));
    }
    st.expected[1][3] = 3u;
    st.map[48][7] = unified_pack_s_payload32(3,1,1,0,0);
    st.map[49][0] = unified_pack_s_payload32(3,1,1,1,0);
    wsg::retire(&st, 49, 1);
    CHECK(!st.completed[1][0]);
    wsg::retire(&st, 48, 8);
    CHECK(st.completed[1][0] == 8u);
    uint64_t input = wsg_pack_input(1u, 2u, 0u, kBlockM);
    st.await_gen[0] = 2u;
    CHECK(!wsg::probe_input<HostAtomicMemOps>(&st, &input, 0u));
    input = wsg_pack_input(2u, 2u, 0u, kBlockM);
    CHECK(wsg::probe_input<HostAtomicMemOps>(&st, &input, 0u));
    CHECK(!wsg::probe_input<HostAtomicMemOps>(&st, &input, 0u));
    uint32_t ack = 4u;
    st.tail[0] = 7u;
    st.seen[0] = 5u;
    CHECK(wsg::harvest<HostAtomicMemOps>(&st, &ack, 0u) == 2u && st.seen[0] == 5u);
    ack = 8u;
    CHECK(wsg::harvest<HostAtomicMemOps>(&st, &ack, 0u) == kUnifiedRingCap && st.error);
    std::puts("[PASS] test_wsg_simt_state");
}

void test_schedule_contract() {
    WgsEnv env;
    env.init(6u, 1u, 32u, 32u, 1024u, 1280u, 16u, 8u, 8u, 8u);
    auto& cfg = env.cfg;
    cfg.reserved = 0u;
    cfg.w_pace_flags = kWsgPaceFlagUnifiedSched;
    CHECK(valid_schedule(cfg));
    cfg.w_pace_flags |= kWsgPaceFlagTaskMirror;
    CHECK(!valid_schedule(cfg));
    cfg.w_pace_flags = kWsgPaceFlagUnifiedSched;
    cfg.flags_ext |= kFlagExtCombineReadyRing;
    CHECK(valid_schedule(cfg) && uses_ready_ring(cfg));
    cfg.shape.num_block_slots = 129u;
    CHECK(!valid_schedule(cfg) && !uses_ready_ring(cfg));
    weights::WeightsPlan plan{};
    weights::load_weights_plan(cfg, plan);
    CHECK((plan.w_pace_flags & kWsgPaceFlagUnifiedSched) == 0u);
    cfg.shape.num_block_slots = 16u;
    cfg.reserved = 134217728u;
    cfg.flags |= kFlagSwigluEmitEarlyShared;
    cfg.w_pace_flags = 1024u;
    cfg.act_ring_slots = 1u;
    CHECK(!valid_schedule(cfg));
    cfg.act_ring_slots = 2u;
    CHECK(valid_schedule(cfg));
    cfg.reserved |= kGmmOptWPoolRing2;
    CHECK(!valid_schedule(cfg));
    cfg.w_pace_flags = kWsgPaceFlagGmm2Fifo;
    cfg.reserved = 1u << 27;
    CHECK(!valid_schedule(cfg));
    cfg.act_ring_slots = 0u;
    CHECK(valid_schedule(cfg));
    cfg.shape.num_block_slots = 3u;
    CHECK(!valid_schedule(cfg));

    ActivationCredits credits{};
    credits.init(3u);
    for (uint32_t b = 0u; b < 512u; ++b) {
        const auto prev = megamoe_act_ring_prev_block(b, 3u, 1u, true);
        CHECK(credits.available(prev, 3u, 1u, true));
        CHECK(!credits.available(b, 3u, 1u, true));
        credits.release(b, 3u, 1u, true);
        if (prev != kNone) CHECK(!credits.available(prev, 3u, 1u, true));
    }
    GmmTask task{};
    task.first = 65536u;
    task.layer = 2u;
    GmmTask decoded{};
    unpack_spsc_1w_u64(pack_spsc_1w_u64(task, 1u), 16u, decoded);
    CHECK(decoded.first == task.first && decoded.flags == 0u);
    std::puts("[PASS] test_schedule_contract");
}

void test_unified_wsg_simt_scheduler() {
    const uint32_t H = 1024u, I = 1280u, L = 6u, F = 1u;  // A_routed = 5 (odd -> 3:2 / 2:3 alt split)
    const struct {
        uint32_t ring_bit;
        uint32_t w_flags;
        uint32_t w_pace_flags;
        bool unified;
    } cases[] = {
        {0u, weights::kFlagWeightsRotateEnable | weights::kFlagWeightsRotateActive8 |
                 (2u << weights::kFlagWeightsRotateGranShift), 0u, true},
        {kGmmOptWPoolRing2, weights::kFlagWeightsRotateEnable | weights::kFlagWeightsRotateActive8 |
                                (2u << weights::kFlagWeightsRotateGranShift), 0u, true},
        {kGmmOptWPoolRing3, weights::kFlagWeightsRotateEnable | weights::kFlagWeightsRotateActive8 |
                                (2u << weights::kFlagWeightsRotateGranShift), 0u, true},
        {kGmmOptWPoolRing3, weights::kFlagWeightsRotateEnable |
                                (3u << weights::kFlagWeightsRotateGranShift), 0u, true},
        // Older pacing hints must not bypass unified completion or FIFO admission.
        {kGmmOptWPoolRing3, 0u, 1u | 16u | 32u | 64u, true},
        // Non-unified SPSC-1W + run_weights_worker_flat_dom (bit 4 + bit 6 + bit 8 SIMT poll, single dispatcher)
        {kGmmOptWPoolRing3, 0u, 1u | 16u | 64u | 256u, false},
        // Non-unified SPSC-1W Scheme B (kFlagSwigluEmitEarlyShared) + flat_dom + depth=4 + TailSharedG2 + SharedSteal + SIMT push
        {kGmmOptWPoolRing3, kFlagSwigluEmitEarlyShared, 1u | 16u | 64u | 256u | 1024u | 2048u | 4096u, false},
        // Single worker-major mirror, regular and early shutdown, with and without FIFO.
        {kGmmOptWPoolRing3, weights::kFlagWeightsRotateEnable, kWsgPaceFlagTaskMirror, false},
        {kGmmOptWPoolRing3, 0u, kWsgPaceFlagTaskMirror | kWsgPaceFlagGmm2Fifo | 16u | 64u | 256u, false},
        // Only three G2s can become ready before W2[3] reuses W2[0].
        // Even with FIFO holding all three, W1[4..5] must still make progress.
        {kGmmOptWPoolRing3, weights::kFlagWeightsRotateEnable, kWsgPaceFlagGmm2Fifo, false},
        {kGmmOptWPoolRing3, 0u, kWsgPaceFlagGmm2Fifo | 16u | 64u, false},
        {kGmmOptWPoolRing3, 0u, kWsgPaceFlagGmm2Fifo, true},
        {kGmmOptWPoolRing2, 0u, kWsgPaceFlagGmm2Fifo | 16u | 64u, true},
    };
    for (const auto& c : cases) {
        WgsEnv env;
        env.init(L, F, 4u, 32u, H, I, 16u, 8u, 8u, 8u, 19u, 7.0f);
        for (uint32_t i = 0u; i < kMaxAIVCores; ++i) {
            env.cfg.pool_map.aiv_pool[i] = kNone;
            env.cfg.pool_map.aiv_local_id[i] = kNone;
        }
        for (uint32_t k = 0u; k < 4u; ++k) {
            env.cfg.pool_map.aiv_pool[2u * k] = static_cast<uint32_t>(PoolId::kW);
            env.cfg.pool_map.aiv_local_id[2u * k] = k;
            env.cfg.pool_map.aiv_pool[32u + 2u * k] = static_cast<uint32_t>(PoolId::kW);
            env.cfg.pool_map.aiv_local_id[32u + 2u * k] = 4u + k;
            env.cfg.pool_map.aiv_pool[2u * k + 1u] = static_cast<uint32_t>(PoolId::kS);
            env.cfg.pool_map.aiv_local_id[2u * k + 1u] = k;
            env.cfg.pool_map.aiv_pool[32u + 2u * k + 1u] = static_cast<uint32_t>(PoolId::kS);
            env.cfg.pool_map.aiv_local_id[32u + 2u * k + 1u] = 4u + k;
        }
        for (uint32_t i = 0u; i < kMaxAICores; ++i) {
            env.cfg.pool_map.aic_pool[i] = kNone;
            env.cfg.pool_map.aic_local_id[i] = kNone;
        }
        for (uint32_t k = 0u; k < 4u; ++k) {
            env.cfg.pool_map.aic_pool[k] = static_cast<uint32_t>(PoolId::kG);
            env.cfg.pool_map.aic_local_id[k] = k;
            env.cfg.pool_map.aic_pool[16u + k] = static_cast<uint32_t>(PoolId::kG);
            env.cfg.pool_map.aic_local_id[16u + k] = 4u + k;
        }
        env.cfg.reserved = c.ring_bit | 131072u | 524288u | 1048576u | 2097152u |
                           4194304u | 67108864u | 134217728u |
                           kGmmOptSwigluHalfDomA | kGmmOptAutoL2Cache;
        env.cfg.flags |= c.w_flags;
        env.cfg.flags_ext |= kFlagExtCombineReadyRing;
        env.cfg.w_pace_flags = c.w_pace_flags | (c.unified ? kWsgPaceFlagUnifiedSched : 0u);

        CHECK(uses_ready_ring(env.cfg));
        const uint32_t active_experts[] = {0u, 1u, 2u, 4u, 5u};  // expert 3 empty
        for (uint32_t e : active_experts) {
            uint8_t* w1e = env.w4_l1.data() + w4_l1_expert_byte_offset(e, H, I);
            uint8_t* w2e = env.w4_l2.data() + w4_l2_expert_byte_offset(e, H, I);
            set_w4_elem(w1e, H, 0u, 0u, 0x2u);
            set_w4_elem(w1e, H, 0u, 256u, 0x2u);
            set_w4_elem(w1e, H, 0u, 4u * kBlockN + 0u, 0x2u);
            set_w4_elem(w1e, H, 0u, 4u * kBlockN + 256u, 0x2u);
            set_w4_elem(w2e, I, 0u, e, 0x2u);
            set_w4_elem(w2e, I, 4u * 256u, kBlockN + e, 0x2u);
        }
        env.shared_w1.data()[weight_tile_byte_offset(0u, 0u, H) + 0u * 32u + 0u] = 0x38u;
        env.shared_w1.data()[weight_tile_byte_offset(0u, 0u, H) + 256u * 32u + 0u] = 0x38u;
        env.shared_w2.data()[weight_tile_byte_offset(0u, 0u, F * I) + 12u * 32u + 0u] = 0x38u;
        for (uint32_t t = 0u; t < 4u; ++t) {
            env.input_x.data()[static_cast<size_t>(t) * H + 0u] = 0x38u;
        }
        std::memset(region_ptr<uint8_t>(env.cfg.workspace_base, env.cfg.regions.sf1, 0u),
                    0x7f, env.cfg.regions.sf1.bytes);

        std::vector<BlockSpec> blocks = {
            {1u, kNone, 0u, 4u, {}},
            {0u, 0u, 0u, 2u, {0.5f, 0.5f}},
            {0u, 1u, 0u, 2u, {0.5f, 0.5f}},
            {0u, 2u, 0u, 2u, {0.5f, 0.5f}},
            {0u, 4u, 0u, 2u, {0.5f, 0.5f}},
            {0u, 5u, 0u, 2u, {0.5f, 0.5f}},
        };
        for (uint32_t b = 1u; b < blocks.size(); ++b) {
            for (uint32_t m = 0u; m < blocks[b].valid; ++m) {
                *region_ptr<uint8_t>(env.cfg.workspace_base, env.cfg.regions.x1, x1_byte_offset(b, m, 0u, H)) = 0x38u;
            }
        }

        env.publish_dispatch_snapshot(blocks);
        env.run_wgs_threads(/*inject_abort=*/false, /*external_disp=*/true);

        const auto* ring = combine_ready_ring_ptr(env.cfg.workspace_base, env.cfg.regions);
        uint32_t seen = 0u;
        for (uint32_t i = 0; i < blocks.size(); ++i) {
            uint32_t slot, b, valid, kind, epoch;
            unpack_combine_ready_u64(ring[i], slot, b, valid, kind, epoch);
            CHECK(epoch == 1u && b < blocks.size() && slot == b);
            CHECK(valid == blocks[b].valid && kind == blocks[b].kind);
            CHECK((seen & (1u << b)) == 0u);
            seen |= 1u << b;
        }
        CHECK(ring[blocks.size()] == 0u);
        CHECK(*signal_ptr(env.cfg.workspace_base, env.cfg.regions.w_end, 0u) == 19u);
        CHECK(*signal_ptr(env.cfg.workspace_base, env.cfg.regions.s_end, 0u) == 19u);
        CHECK(*signal_ptr(env.cfg.workspace_base, env.cfg.regions.g_end, 0u) == 19u);
        for (uint32_t e = 0u; e < L; ++e) {
            CHECK(*signal_ptr(env.cfg.workspace_base, env.cfg.regions.w1_ready, e) == 1u);
            CHECK(*signal_ptr(env.cfg.workspace_base, env.cfg.regions.w2_ready, e) == 1u);
            CHECK(*signal_ptr(env.cfg.workspace_base, env.cfg.regions.w1_free, e) == 19u);
            CHECK(*signal_ptr(env.cfg.workspace_base, env.cfg.regions.w2_free, e) == 19u);
        }
        const uint16_t* z = region_ptr<const uint16_t>(env.cfg.workspace_base, env.cfg.regions.z, 0u);
        for (uint32_t m = 0u; m < 4u; ++m) {
            CHECK(std::fabs(bf16_to_f32(z[z_elem_offset(0u, m, 0u, 12u, H)]) - 0.75f) < 1e-4f);
        }
        for (uint32_t b = 1u; b < blocks.size(); ++b) {
            const uint32_t e = blocks[b].expert;
            for (uint32_t m = 0u; m < blocks[b].valid; ++m) {
                CHECK(bf16_to_f32(z[z_elem_offset(b, m, 0u, e, H)]) == 0.375f);
                CHECK(bf16_to_f32(z[z_elem_offset(b, m, 1u, e, H)]) == 0.375f);
            }
        }
    }

    // Abort clean drain test under Unified W+S+G Scheduler (no hang, zero forged End signals)
    {
        WgsEnv env;
        env.init(6u, 0u, 4u, 4u, H, I, 4u, 4u, 4u, 4u, 23u, 7.0f);
        env.cfg.w_pace_flags |= kWsgPaceFlagUnifiedSched;
        std::vector<BlockSpec> blocks = {{0u, 0u, 0u, 4u, {0.5f, 0.5f, 0.5f, 0.5f}}};
        env.publish_dispatch_snapshot(blocks, /*publish_xready=*/false);
        env.run_wgs_threads(/*inject_abort=*/true, /*external_disp=*/true);

        CHECK(*signal_ptr(env.cfg.workspace_base, env.cfg.regions.s_end, 0u) == 0u);
        CHECK(*signal_ptr(env.cfg.workspace_base, env.cfg.regions.g_end, 0u) == 0u);
    }
    std::printf("[PASS] test_unified_wsg_simt_scheduler (6-slot/Ring2/Ring3 + kAllActReady + clean abort)\n");
}

}  // namespace

int main() {
    test_readme_examples();
    test_l7_rotation_empty_and_f2_shared_zerocopy();
    test_three_pool_abort();
    test_ring2_ring3_and_halfdom_locality();
    test_late_g2_fault();
    test_task_mirror();
    test_wsg_simt_state();
    test_schedule_contract();
    test_unified_wsg_simt_scheduler();
    std::printf("ALL Stage 2 W+G+S CPU 3-pool integration tests PASSED.\n");
    return 0;
}
