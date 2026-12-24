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
#include <deep_gemm/megamoe_pooled/gmm/gmm_m256n256.hpp>
#include <deep_gemm/megamoe_pooled/swiglu/swiglu_scheduler.hpp>
#include <deep_gemm/megamoe_pooled/weights/config.hpp>
#include <deep_gemm/megamoe_pooled/weights/engine.hpp>
#include <deep_gemm/megamoe_pooled/weights/resident6.hpp>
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
        const uint8_t* w4_base = reinterpret_cast<const uint8_t*>(
            static_cast<uintptr_t>(layer_idx == 0u ? plan.w4_l1 : plan.w4_l2));
        uint8_t* pool_base = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(
            plan.workspace_base + (layer_idx == 0u ? plan.w1_pool.offset : plan.w2_pool.offset)));

        for (uint32_t n = 0u; n < N_blocks; ++n) {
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
            const uint32_t wslot = task.expert;
            w_base = region_ptr<const uint8_t>(
                cfg.workspace_base, is_linear1 ? cfg.regions.w1_pool : cfg.regions.w2_pool,
                wslot * (is_linear1 ? w1_slot_bytes(H, I) : w2_slot_bytes(H, I)));
            wsf_base = reinterpret_cast<const uint16_t*>(
                static_cast<uintptr_t>(is_linear1 ? cfg.wsf_l1 : cfg.wsf_l2));
            wsf_expert = task.expert;
        }

        std::vector<float> acc(static_cast<size_t>(task.valid) * kBlockN, 0.0f);

        for (uint32_t k_blk = 0u; k_blk < num_k; ++k_blk) {
            if (!is_linear1) {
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

    void run_wgs_threads(bool inject_abort = false) {
        const uint32_t nw = cfg.pool_map.pool_size[static_cast<uint32_t>(PoolId::kW)];
        const uint32_t ng = cfg.pool_map.pool_size[static_cast<uint32_t>(PoolId::kG)];
        const uint32_t ns = cfg.pool_map.pool_size[static_cast<uint32_t>(PoolId::kS)];

        weights::WeightsPlan wplan{};
        weights::load_weights_plan(cfg, wplan);

        uint32_t* s_done_counter = signal_ptr(cfg.workspace_base, cfg.regions.s_private, 0u);
        CpuSwigluTileEngine swiglu_engine{};

        std::vector<std::thread> threads;
        threads.reserve(nw + ng + ns + (inject_abort ? 1u : 0u));

        for (uint32_t i = 0u; i < nw; ++i) {
            threads.emplace_back([&, i]() {
                CpuWeightsExpander exp{};
                weights::run_weights_worker<HostAtomicMemOps>(wplan, i, nw, exp);
            });
        }
        for (uint32_t i = 0u; i < ng; ++i) {
            threads.emplace_back([&, i]() {
                CpuGmmTileExecutor exec{};
                run_gmm_worker<HostAtomicMemOps>(cfg, i, exec);
            });
        }
        for (uint32_t i = 0u; i < ns; ++i) {
            threads.emplace_back([&, i]() {
                (void)swiglu::run_swiglu_pool_impl<HostAtomicMemOps>(cfg, i, ns, swiglu_engine, s_done_counter);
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

void test_wgs_resident6_three_pool() {
    const uint32_t H = 1024u, I = 512u, L = 6u, nw = 8u, ng = 8u, ns = 8u;
    WgsEnv env;
    env.init(L, 1u, 17u, 32u, H, I, 16u, nw, ng, ns, 21u, 7.0f);
    env.cfg.pool_map = make_wgs_1to1_dombal_pool_map(ng, nw, ns, /*ext_disp=*/false);
    PoolPrivateSizes priv{};
    priv.g_private_bytes = gmm_private_bytes(16u, L);
    priv.w_private_bytes = weights::resident6_w_private_bytes(nw, L, false);
    priv.s_private_bytes = kSwigluPrivateSyncBytes;
    CHECK(build_region_table(env.cfg.shape, priv, env.cfg.regions));
    env.ws.assign(static_cast<size_t>(env.cfg.regions.total_bytes), 0u);
    env.cfg.workspace_base = reinterpret_cast<uint64_t>(env.ws.data());
    env.cfg.workspace_bytes = env.cfg.regions.total_bytes;
    env.cfg.reserved = weights::kOptWResident6Bit;
    zero_local_signals_host(env.ws.data(), env.cfg.regions);
    const uint32_t wgs_mask = pool_mask(PoolId::kW) | pool_mask(PoolId::kG) | pool_mask(PoolId::kS);
    CHECK(validate_run_config_status(env.cfg, false, wgs_mask) == ValidateStatus::kOk);

    // Unit channel matching README #2 across routed + shared zero-copy blocks.
    for (uint32_t t = 0u; t < 17u; ++t) {
        env.input_x.data()[static_cast<size_t>(t) * H + 0u] = 0x38u;
    }
    std::memset(region_ptr<uint8_t>(env.cfg.workspace_base, env.cfg.regions.sf1, 0u),
                0x7f, env.cfg.regions.sf1.bytes);
    for (uint32_t e = 0u; e < L; ++e) {
        auto* w1e = env.w4_l1.data() + w4_l1_expert_byte_offset(e, H, I);
        auto* w2e = env.w4_l2.data() + w4_l2_expert_byte_offset(e, H, I);
        set_w4_elem(w1e, H, 0u, 0u, 0x2u);
        set_w4_elem(w1e, H, 0u, 256u, 0x2u);
        set_w4_elem(w2e, I, 0u, e, 0x2u);
    }
    env.shared_w1.data()[weight_tile_byte_offset(0u, 0u, H) + 0u * 32u + 0u] = 0x38u;
    env.shared_w1.data()[weight_tile_byte_offset(0u, 0u, H) + 256u * 32u + 0u] = 0x38u;
    env.shared_w2.data()[weight_tile_byte_offset(0u, 0u, I) + 10u * 32u + 0u] = 0x38u;

    std::vector<BlockSpec> blocks = {
        {1u, kNone, 0u, 17u, {}},
        {0u, 0u, 0u, 3u, {0.5f, 0.5f, 0.5f}},
        {0u, 2u, 0u, 4u, {0.5f, 0.5f, 0.5f, 0.5f}},
        {0u, 5u, 0u, 2u, {0.5f, 0.5f}},
    };
    for (uint32_t b = 1u; b < blocks.size(); ++b) {
        for (uint32_t m = 0u; m < blocks[b].valid; ++m) {
            *region_ptr<uint8_t>(env.cfg.workspace_base, env.cfg.regions.x1, x1_byte_offset(b, m, 0u, H)) = 0x38u;
        }
    }
    env.publish_dispatch_snapshot(blocks);

    weights::WeightsPlan wplan{};
    weights::load_weights_plan(env.cfg, wplan);
    uint32_t* s_done_counter = signal_ptr(env.cfg.workspace_base, env.cfg.regions.s_private, 0u);
    CpuSwigluTileEngine swiglu_engine{};

    std::vector<std::thread> ths;
    for (uint32_t lid = 0u; lid < nw; ++lid) {
        ths.emplace_back([&, lid]() {
            CpuWeightsExpander exp{};
            weights::run_weights_worker_resident6<HostAtomicMemOps>(wplan, lid, nw, exp);
        });
    }
    for (uint32_t lid = 0u; lid < ng; ++lid) {
        ths.emplace_back([&, lid]() {
            CpuGmmTileExecutor exec{};
            run_gmm_worker<HostAtomicMemOps>(env.cfg, lid, exec);
        });
    }
    for (uint32_t lid = 0u; lid < ns; ++lid) {
        ths.emplace_back([&, lid]() {
            (void)swiglu::run_swiglu_pool_impl<HostAtomicMemOps>(env.cfg, lid, ns, swiglu_engine, s_done_counter);
        });
    }
    for (auto& t : ths) t.join();

    CHECK(*signal_ptr(env.cfg.workspace_base, env.cfg.regions.w_end, 0u) == 21u);
    CHECK(*signal_ptr(env.cfg.workspace_base, env.cfg.regions.s_end, 0u) == 21u);
    CHECK(*signal_ptr(env.cfg.workspace_base, env.cfg.regions.g_end, 0u) == 21u);
    const uint16_t* z = region_ptr<const uint16_t>(env.cfg.workspace_base, env.cfg.regions.z, 0u);
    for (uint32_t m = 0u; m < 17u; ++m) {
        CHECK(std::fabs(bf16_to_f32(z[z_elem_offset(0u, m, 0u, 10u, H)]) - 0.75f) < 1e-4f);
    }
    for (uint32_t b = 1u; b < blocks.size(); ++b) {
        const uint32_t e = blocks[b].expert;
        for (uint32_t m = 0u; m < blocks[b].valid; ++m) {
            CHECK(bf16_to_f32(z[z_elem_offset(b, m, 0u, e, H)]) == 0.375f);
        }
    }
    std::printf("[PASS] test_wgs_resident6_three_pool\n");
}

struct CpuGmm2BTileExecutor {
    std::atomic<uint64_t>* paired_tiles = nullptr;
    std::atomic<uint64_t>* fallback_tiles = nullptr;

    void flush_pending() { HostAtomicMemOps::barrier_ddr(); }
    bool try_attach_deferred_done_atomic(uint32_t*) { return false; }
    void finish() { HostAtomicMemOps::barrier_ddr(); }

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
        const uint32_t c_begin = is_paired ? (task.half * 256u) : 0u;
        const uint32_t c_end = is_paired ? (c_begin + 256u) : kBlockN;
        const uint32_t width = c_end - c_begin;
        const uint32_t n_blocks = is_paired ? 2u : 1u;

        const uint8_t* w_base = is_shared
            ? reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(is_linear1 ? cfg.shared_w1 : cfg.shared_w2))
            : region_ptr<const uint8_t>(
                  cfg.workspace_base, is_linear1 ? cfg.regions.w1_pool : cfg.regions.w2_pool,
                  task.expert * (is_linear1 ? w1_slot_bytes(H, I) : w2_slot_bytes(H, I)));
        const uint16_t* wsf_base = reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(
            is_shared ? (is_linear1 ? cfg.shared_wsf1 : cfg.shared_wsf2)
                      : (is_linear1 ? cfg.wsf_l1 : cfg.wsf_l2)));
        const uint32_t wsf_expert = is_shared ? 0u : task.expert;

        std::vector<float> acc[2];
        for (uint32_t bi = 0u; bi < n_blocks; ++bi) {
            const uint32_t val = (bi == 0u) ? task.valid : task.valid1;
            acc[bi].assign(static_cast<size_t>(val) * width, 0.0f);
        }

        for (uint32_t k_blk = 0u; k_blk < num_k; ++k_blk) {
            if (!is_linear1) {
                for (uint32_t bi = 0u; bi < n_blocks; ++bi) {
                    const uint32_t sl = (bi == 0u) ? task.slot : task.slot1;
                    const uint32_t gn = (bi == 0u) ? task.gen : task.gen1;
                    auto* act_sig = signal_ptr(cfg.workspace_base, cfg.regions.act_ready,
                                               act_ready_flat_idx(sl, k_blk, Amax));
                    while (HostAtomicMemOps::load32(act_sig) != gn) {
                        if (should_abort()) return;
                        HostAtomicMemOps::backoff(16u);
                    }
                }
                HostAtomicMemOps::barrier_ddr();
            }
            const uint8_t* w_tile = w_base + weight_tile_byte_offset(task.n_slice, k_blk, K);
            for (uint32_t g32 = 0u; g32 < 8u; ++g32) {
                const uint32_t d0 = k_blk * kBlockK + g32 * 32u;
                const uint32_t sf_pair = d0 / 64u;
                const uint32_t sf_hi = (d0 / 32u) & 1u;
                const uint16_t* wsf_row = wsf_base + wsf_slice_elem_offset(wsf_expert, num_n, K, task.n_slice, sf_pair);
                const uint8_t* w_g32 = w_tile + static_cast<uint64_t>(g32) * kBlockN * 32u;
                for (uint32_t bi = 0u; bi < n_blocks; ++bi) {
                    const uint32_t sl = (bi == 0u) ? task.slot : task.slot1;
                    const uint32_t fst = (bi == 0u) ? task.first : task.first1;
                    const uint32_t val = (bi == 0u) ? task.valid : task.valid1;
                    for (uint32_t m = 0u; m < val; ++m) {
                        const uint8_t* x_row = nullptr;
                        uint16_t xsf_pair_val = 0u;
                        if (is_linear1) {
                            if (is_shared) {
                                const uint32_t tok = fst + m;
                                x_row = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(cfg.input_x)) +
                                        static_cast<uint64_t>(tok) * H + d0;
                                xsf_pair_val = reinterpret_cast<const uint16_t*>(
                                    static_cast<uintptr_t>(cfg.input_x_sf))[static_cast<uint64_t>(tok) * (H / 64u) + sf_pair];
                            } else {
                                x_row = region_ptr<const uint8_t>(cfg.workspace_base, cfg.regions.x1,
                                                                  x1_byte_offset(sl, m, d0, H));
                                xsf_pair_val = *region_ptr<const uint16_t>(
                                    cfg.workspace_base, cfg.regions.sf1,
                                    sf1_elem_offset(sl, m, sf_pair, H) * sizeof(uint16_t));
                            }
                        } else {
                            x_row = region_ptr<const uint8_t>(cfg.workspace_base, cfg.regions.x2,
                                                              x2_byte_offset(sl, m, k_blk, g32 * 32u, Jmax));
                            xsf_pair_val = *region_ptr<const uint16_t>(
                                cfg.workspace_base, cfg.regions.sf2,
                                sf2_byte_offset(sl, k_blk, g32 / 2u, m, Jmax));
                        }
                        const float xs = ue8m0_to_float(static_cast<uint8_t>(sf_hi ? (xsf_pair_val >> 8) : (xsf_pair_val & 0xffu)));
                        float xf[32];
                        for (uint32_t i = 0u; i < 32u; ++i) xf[i] = fp8_e4m3_to_float(x_row[i]) * xs;
                        for (uint32_t c = c_begin; c < c_end; ++c) {
                            const float ws = ue8m0_to_float(static_cast<uint8_t>(sf_hi ? (wsf_row[c] >> 8) : (wsf_row[c] & 0xffu)));
                            const uint8_t* wc = w_g32 + static_cast<uint64_t>(c) * 32u;
                            float dot = 0.0f;
                            for (uint32_t i = 0u; i < 32u; ++i) dot += xf[i] * fp8_e4m3_to_float(wc[i]);
                            acc[bi][static_cast<size_t>(m) * width + (c - c_begin)] += dot * ws;
                        }
                    }
                }
            }
        }
        prefetch_next();
        if (is_linear1) {
            uint16_t* gu = region_ptr<uint16_t>(cfg.workspace_base, cfg.regions.gu, 0u);
            for (uint32_t bi = 0u; bi < n_blocks; ++bi) {
                const uint32_t sl = (bi == 0u) ? task.slot : task.slot1;
                const uint32_t val = (bi == 0u) ? task.valid : task.valid1;
                for (uint32_t m = 0u; m < val; ++m) {
                    for (uint32_t ci = 0u; ci < width; ++ci) {
                        gu[gu_elem_offset(sl, task.n_slice, m, c_begin + ci, Amax)] =
                            f32_to_bf16_rne(acc[bi][static_cast<size_t>(m) * width + ci]);
                    }
                }
            }
        } else {
            uint16_t* z = region_ptr<uint16_t>(cfg.workspace_base, cfg.regions.z, 0u);
            for (uint32_t bi = 0u; bi < n_blocks; ++bi) {
                const uint32_t sl = (bi == 0u) ? task.slot : task.slot1;
                const uint32_t val = (bi == 0u) ? task.valid : task.valid1;
                for (uint32_t m = 0u; m < val; ++m) {
                    for (uint32_t ci = 0u; ci < width; ++ci) {
                        z[z_elem_offset(sl, m, task.n_slice, c_begin + ci, H)] =
                            f32_to_bf16_rne(acc[bi][static_cast<size_t>(m) * width + ci]);
                    }
                }
            }
        }
        HostAtomicMemOps::barrier_ddr();
        uint32_t* sig0 = is_linear1
            ? signal_ptr(cfg.workspace_base, cfg.regions.gu_ready, gu_ready_flat_idx(task.slot, task.n_slice, Amax))
            : signal_ptr(cfg.workspace_base, cfg.regions.z_ready, z_ready_flat_idx(task.slot, task.n_slice, O));
        if (is_paired) {
            uint32_t* sig1 = is_linear1
                ? signal_ptr(cfg.workspace_base, cfg.regions.gu_ready, gu_ready_flat_idx(task.slot1, task.n_slice, Amax))
                : signal_ptr(cfg.workspace_base, cfg.regions.z_ready, z_ready_flat_idx(task.slot1, task.n_slice, O));
            uint32_t* hd = gmm2b_half_done_ptr(cfg, task.slot, task.n_slice);
            if (HostAtomicMemOps::fetch_add32(hd, 1u) == 1u) {
                HostAtomicMemOps::barrier_ddr();
                HostAtomicMemOps::store32(hd, 0u);
                HostAtomicMemOps::store32(sig0, task.gen);
                HostAtomicMemOps::store32(sig1, task.gen1);
            }
            if (paired_tiles != nullptr) paired_tiles->fetch_add(1u, std::memory_order_relaxed);
        } else {
            HostAtomicMemOps::store32(sig0, task.gen);
            if (fallback_tiles != nullptr) fallback_tiles->fetch_add(1u, std::memory_order_relaxed);
        }
    }
};

void test_wgs_resident6_m256n256_three_pool() {
    const uint32_t H = 1024u, I = 512u, L = 6u, nw = 8u, ng = 8u, ns = 8u;
    WgsEnv env;
    env.init(L, 1u, 145u, 160u, H, I, 16u, nw, ng, ns, 25u, 7.0f);
    env.cfg.pool_map = make_wgs_1to1_dombal_pool_map(ng, nw, ns, /*ext_disp=*/true);
    const uint32_t max_n = std::max(env.cfg.shape.a_max(), env.cfg.shape.num_z_slices());
    PoolPrivateSizes priv{};
    priv.g_private_bytes = gmm_private_bytes_for_opt(16u, L, max_n, kOptGmmM256N256Bit);
    priv.w_private_bytes = weights::resident6_w_private_bytes(nw, L, false);
    priv.s_private_bytes = kSwigluPrivateSyncBytes;
    CHECK(build_region_table(env.cfg.shape, priv, env.cfg.regions));
    env.ws.assign(static_cast<size_t>(env.cfg.regions.total_bytes), 0u);
    env.cfg.workspace_base = reinterpret_cast<uint64_t>(env.ws.data());
    env.cfg.workspace_bytes = env.cfg.regions.total_bytes;
    env.cfg.reserved = weights::kOptWResident6Bit | kOptGmmM256N256Bit;
    zero_local_signals_host(env.ws.data(), env.cfg.regions);

    for (uint32_t t = 0u; t < 145u; ++t) {
        env.input_x.data()[static_cast<size_t>(t) * H + 0u] = 0x38u;
    }
    std::memset(region_ptr<uint8_t>(env.cfg.workspace_base, env.cfg.regions.sf1, 0u),
                0x7f, env.cfg.regions.sf1.bytes);
    for (uint32_t e = 0u; e < L; ++e) {
        auto* w1e = env.w4_l1.data() + w4_l1_expert_byte_offset(e, H, I);
        auto* w2e = env.w4_l2.data() + w4_l2_expert_byte_offset(e, H, I);
        set_w4_elem(w1e, H, 0u, 0u, 0x2u);
        set_w4_elem(w1e, H, 0u, 256u, 0x2u);
        set_w4_elem(w2e, I, 0u, e, 0x2u);
    }
    env.shared_w1.data()[weight_tile_byte_offset(0u, 0u, H) + 0u * 32u + 0u] = 0x38u;
    env.shared_w1.data()[weight_tile_byte_offset(0u, 0u, H) + 256u * 32u + 0u] = 0x38u;
    env.shared_w2.data()[weight_tile_byte_offset(0u, 0u, I) + 10u * 32u + 0u] = 0x38u;

    std::vector<BlockSpec> blocks = {
        {1u, kNone, 0u, 128u, {}},
        {1u, kNone, 128u, 17u, {}},          // paired shared
        {0u, 0u, 0u, 3u, {0.5f, 0.5f, 0.5f}},
        {0u, 0u, 3u, 2u, {0.5f, 0.5f}},      // paired routed e=0
        {0u, 2u, 0u, 4u, {0.5f, 0.5f, 0.5f, 0.5f}},  // singleton fallback
        {0u, 5u, 0u, 2u, {0.5f, 0.5f}},              // singleton fallback
    };
    for (uint32_t b = 2u; b < blocks.size(); ++b) {
        for (uint32_t m = 0u; m < blocks[b].valid; ++m) {
            *region_ptr<uint8_t>(env.cfg.workspace_base, env.cfg.regions.x1, x1_byte_offset(b, m, 0u, H)) = 0x38u;
        }
    }
    env.publish_dispatch_snapshot(blocks);

    weights::WeightsPlan wplan{};
    weights::load_weights_plan(env.cfg, wplan);
    uint32_t* s_done_counter = signal_ptr(env.cfg.workspace_base, env.cfg.regions.s_private, 0u);
    CpuSwigluTileEngine swiglu_engine{};
    std::atomic<uint64_t> paired_tiles{0u};
    std::atomic<uint64_t> fallback_tiles{0u};

    std::vector<std::thread> ths;
    for (uint32_t lid = 0u; lid < nw; ++lid) {
        ths.emplace_back([&, lid]() {
            CpuWeightsExpander exp{};
            weights::run_weights_worker_resident6<HostAtomicMemOps>(wplan, lid, nw, exp);
        });
    }
    ths.emplace_back([&]() { run_gmm_dispatcher_worker_2b<HostAtomicMemOps>(env.cfg); });
    for (uint32_t lid = 0u; lid < ng; ++lid) {
        ths.emplace_back([&, lid]() {
            CpuGmm2BTileExecutor exec{&paired_tiles, &fallback_tiles};
            run_gmm_worker_2b<HostAtomicMemOps>(env.cfg, lid, exec, /*external_dispatcher=*/true);
            exec.finish();
        });
    }
    for (uint32_t lid = 0u; lid < ns - 1u; ++lid) {
        ths.emplace_back([&, lid]() {
            (void)swiglu::run_swiglu_pool_impl<HostAtomicMemOps>(env.cfg, lid, ns - 1u, swiglu_engine, s_done_counter);
        });
    }
    for (auto& t : ths) t.join();

    CHECK(*signal_ptr(env.cfg.workspace_base, env.cfg.regions.w_end, 0u) == 25u);
    CHECK(*signal_ptr(env.cfg.workspace_base, env.cfg.regions.s_end, 0u) == 25u);
    CHECK(*signal_ptr(env.cfg.workspace_base, env.cfg.regions.g_end, 0u) == 25u);
    CHECK(paired_tiles.load() > 0u);
    CHECK(fallback_tiles.load() > 0u);
    const uint16_t* z = region_ptr<const uint16_t>(env.cfg.workspace_base, env.cfg.regions.z, 0u);
    for (uint32_t b = 0u; b < 2u; ++b) {
        for (uint32_t m = 0u; m < blocks[b].valid; ++m) {
            CHECK(std::fabs(bf16_to_f32(z[z_elem_offset(b, m, 0u, 10u, H)]) - 0.75f) < 1e-4f);
        }
    }
    for (uint32_t b = 2u; b < blocks.size(); ++b) {
        const uint32_t e = blocks[b].expert;
        for (uint32_t m = 0u; m < blocks[b].valid; ++m) {
            CHECK(bf16_to_f32(z[z_elem_offset(b, m, 0u, e, H)]) == 0.375f);
        }
    }
    std::printf("[PASS] test_wgs_resident6_m256n256_three_pool\n");
}

}  // namespace

int main() {
    test_readme_examples();
    test_l7_rotation_empty_and_f2_shared_zerocopy();
    test_three_pool_abort();
    test_wgs_resident6_three_pool();
    test_wgs_resident6_m256n256_three_pool();
    std::printf("ALL Stage 2 W+G+S CPU 3-pool integration tests PASSED.\n");
    return 0;
}
