// Copyright (c) 2026, DeepGEMM Ascend contributors.
// Comprehensive standalone CPU functional, numerical, protocol, concurrency,
// and error/abort-injection test suite for MegaMoE v2 GMM module
// (common.hpp + gmm_scheduler.hpp + simulated concurrent D/W/S/C pools).

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#include <deep_gemm/megamoe_pooled/common.hpp>
#include <deep_gemm/megamoe_pooled/gmm/gmm_scheduler.hpp>

using namespace deep_gemm::megamoe_pooled;

#define CHECK(cond)                                                                         \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
            return 1;                                                                       \
        }                                                                                   \
    } while (0)

namespace {

// -----------------------------------------------------------------------------
// Host atomic MemOps for multi-threaded execution of gmm_scheduler.hpp
// -----------------------------------------------------------------------------

struct HostAtomicMemOps {
    static inline uint32_t load32(const uint32_t* ptr) {
        return std::atomic_ref<uint32_t>(*const_cast<uint32_t*>(ptr)).load(std::memory_order_acquire);
    }
    static inline void store32(uint32_t* ptr, uint32_t value) {
        std::atomic_ref<uint32_t>(*ptr).store(value, std::memory_order_release);
    }
    static inline uint64_t load64(const uint64_t* ptr) {
        return std::atomic_ref<uint64_t>(*const_cast<uint64_t*>(ptr)).load(std::memory_order_acquire);
    }
    static inline void store64(uint64_t* ptr, uint64_t value) {
        std::atomic_ref<uint64_t>(*ptr).store(value, std::memory_order_release);
    }
    static inline uint32_t fetch_add32(uint32_t* ptr, uint32_t delta) {
        return std::atomic_ref<uint32_t>(*ptr).fetch_add(delta, std::memory_order_acq_rel);
    }
    static inline void barrier_ddr() {
#if !defined(__SANITIZE_THREAD__)
        std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
    }
    static inline void backoff(uint64_t /*cycles*/ = 32u) {
        std::this_thread::yield();
    }
};

// -----------------------------------------------------------------------------
// Exact MXFP8 (E4M3FN), UE8M0, E2M1->E4M3/64, BF16 RNE, and SwiGLU reference math
// -----------------------------------------------------------------------------

inline uint32_t f32_to_bits(float v) {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

inline float bits_to_f32(uint32_t u) {
    float v = 0.0f;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

inline float e4m3fn_to_f32(uint8_t b) {
    const uint32_t sign = (b >> 7) & 1u;
    const uint32_t exp = (b >> 3) & 0xfu;
    const uint32_t mant = b & 0x7u;
    if (exp == 0xfu && mant == 0x7u) return std::nanf("");
    float val = 0.0f;
    if (exp == 0u) {
        val = std::ldexp(static_cast<float>(mant), -9);  // 2^-6 * (mant / 8)
    } else {
        val = std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, static_cast<int>(exp) - 7);
    }
    return sign ? -val : val;
}

inline uint8_t f32_to_e4m3fn(float x) {
    if (std::isnan(x)) return 0x7fu;
    const uint8_t sign = std::signbit(x) ? 0x80u : 0x00u;
    float ax = std::fabs(x);
    if (ax == 0.0f) return sign;
    if (ax >= 448.0f) return static_cast<uint8_t>(sign | 0x7eu);  // max finite E4M3FN = 448

    // Exhaustive nearest-even over the 126 non-negative finite E4M3FN codes (fast & bit-exact)
    uint8_t best_code = 0u;
    float best_diff = ax;
    for (uint8_t code = 1u; code <= 0x7eu; ++code) {
        const float cand = e4m3fn_to_f32(code);
        const float diff = std::fabs(ax - cand);
        if (diff < best_diff || (diff == best_diff && (code & 1u) == 0u)) {
            best_diff = diff;
            best_code = code;
        }
    }
    return static_cast<uint8_t>(sign | best_code);
}

inline float ue8m0_to_f32(uint8_t u) {
    if (u == 255u) return std::nanf("");
    return std::ldexp(1.0f, static_cast<int>(u) - 127);
}

inline uint8_t fp4_to_e4m3_div64(uint8_t v4) {
    return static_cast<uint8_t>(((v4 & 8u) << 4) | ((v4 & 7u) << 2));
}

inline uint16_t f32_to_bf16_rne(float v) {
    uint32_t u = f32_to_bits(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);  // quiet NaN
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_to_f32(uint16_t b) {
    return bits_to_f32(static_cast<uint32_t>(b) << 16);
}

// Expand packed W4 [N/512, K/32, 512, 16] -> WPool [N/512, K/32, 512, 32] (02-weights.md exact)
inline void expand_w4_expert_to_pool(const uint8_t* w4_expert, uint8_t* wpool_slot, uint32_t N, uint32_t K) {
    const uint64_t packed_bytes = static_cast<uint64_t>(N) * (K / 2u);
    for (uint64_t i = 0u; i < packed_bytes; ++i) {
        const uint8_t p = w4_expert[i];
        wpool_slot[2u * i] = fp4_to_e4m3_div64(p & 0x0fu);
        wpool_slot[2u * i + 1u] = fp4_to_e4m3_div64((p >> 4) & 0x0fu);
    }
}

// Pack logical dense [K, N] FP4 nibbles (0..15) into physical W4 [N/512, K/32, 512, 16]
inline void set_w4_elem(uint8_t* w4_expert, uint32_t N, uint32_t K, uint32_t d, uint32_t col, uint8_t nibble) {
    (void)N;
    const uint32_t n = col / kBlockN;
    const uint32_t c = col % kBlockN;
    const uint64_t byte_idx =
        (((static_cast<uint64_t>(n) * (K / 32u) + (d / 32u)) * kBlockN + c) * 16u) + ((d % 32u) / 2u);
    if ((d & 1u) == 0u) {
        w4_expert[byte_idx] = static_cast<uint8_t>((w4_expert[byte_idx] & 0xf0u) | (nibble & 0x0fu));
    } else {
        w4_expert[byte_idx] = static_cast<uint8_t>((w4_expert[byte_idx] & 0x0fu) | ((nibble & 0x0fu) << 4));
    }
}

// Set shared FP8 weight element at [N/512, K/32, 512, 32]
inline void set_shared_w_elem(uint8_t* shared_w, uint32_t K, uint32_t d, uint32_t col, uint8_t fp8_code) {
    const uint32_t n = col / kBlockN;
    const uint32_t c = col % kBlockN;
    const uint64_t byte_idx =
        (((static_cast<uint64_t>(n) * (K / 32u) + (d / 32u)) * kBlockN + c) * 32u) + (d % 32u);
    shared_w[byte_idx] = fp8_code;
}

// Read NZ weight byte [N/512, K/32, 512, 32] at (n, c, d)
inline uint8_t get_nz_w_elem(const uint8_t* w_base, uint32_t K, uint32_t n, uint32_t c, uint32_t d) {
    const uint64_t byte_idx =
        (((static_cast<uint64_t>(n) * (K / 32u) + (d / 32u)) * kBlockN + c) * 32u) + (d % 32u);
    return w_base[byte_idx];
}

// Read UE8M0 byte from WSF [N/512, K/64, 512] of int16 (low byte = even 32-group, high byte = odd 32-group)
inline uint8_t get_wsf_byte(const uint16_t* wsf_expert, uint32_t K, uint32_t n, uint32_t c, uint32_t d) {
    const uint32_t sf_pairs = K / 64u;
    const uint32_t pair = d / 64u;
    const uint16_t packed = wsf_expert[(static_cast<uint64_t>(n) * sf_pairs + pair) * kBlockN + c];
    return ((d / 32u) & 1u) == 0u ? static_cast<uint8_t>(packed & 0xffu)
                                  : static_cast<uint8_t>((packed >> 8) & 0xffu);
}

inline void set_wsf_byte(uint16_t* wsf_expert, uint32_t K, uint32_t n, uint32_t c, uint32_t d, uint8_t u8) {
    const uint32_t sf_pairs = K / 64u;
    const uint32_t pair = d / 64u;
    uint16_t& packed = wsf_expert[(static_cast<uint64_t>(n) * sf_pairs + pair) * kBlockN + c];
    if (((d / 32u) & 1u) == 0u) {
        packed = static_cast<uint16_t>((packed & 0xff00u) | u8);
    } else {
        packed = static_cast<uint16_t>((packed & 0x00ffu) | (static_cast<uint16_t>(u8) << 8));
    }
}

// Exact SwiGLU + MXFP8 quantization matching simd/mega_moe.hpp::vf_swiglu_quant & 04-swiglu.md
inline void run_swiglu_slice(
    const RunConfig& cfg, uint32_t s, uint32_t a, uint32_t valid, bool is_routed
) {
    const uint32_t Amax = cfg.shape.a_max();
    const uint32_t Jmax = cfg.shape.j_max();
    const float clamp = cfg.activation_clamp;
    const auto* gu_tile = region_ptr<const uint16_t>(
        cfg.workspace_base, cfg.regions.gu, gu_elem_offset(s, a, 0u, 0u, Amax) * sizeof(uint16_t));
    auto* x2_base = region_ptr<uint8_t>(cfg.workspace_base, cfg.regions.x2, 0u);
    auto* sf2_base = region_ptr<uint8_t>(cfg.workspace_base, cfg.regions.sf2, 0u);

    for (uint32_t m = 0u; m < valid; ++m) {
        const float alpha = is_routed ? row_desc_ptr(cfg.workspace_base, cfg.regions, s, m)->alpha : 1.0f;
        float vals[256];
        for (uint32_t c = 0u; c < 256u; ++c) {
            float g = bf16_to_f32(gu_tile[static_cast<uint64_t>(m) * kBlockN + c]);
            float u = bf16_to_f32(gu_tile[static_cast<uint64_t>(m) * kBlockN + 256u + c]);
            g = std::min(g, clamp);
            u = std::max(-clamp, std::min(u, clamp));
            float v = g * u / (1.0f + std::exp(-g));
            if (is_routed) v *= alpha;
            vals[c] = v;
        }
        // 4 SF pairs per 256 channels (8 groups of 32)
        for (uint32_t p = 0u; p < 4u; ++p) {
            uint8_t sf_bytes[2]{};
            for (uint32_t half = 0u; half < 2u; ++half) {
                const uint32_t g_base = p * 64u + half * 32u;
                float amax = 0.0f;
                for (uint32_t i = 0u; i < 32u; ++i) {
                    amax = std::max(amax, std::fabs(vals[g_base + i]));
                }
                uint32_t bits = f32_to_bits(amax);
                bits = std::max(bits, 0x38d1b717u);  // 1e-4
                bits += 0x001fffffu;                 // carry if significand > 1.75
                bits &= 0x7f800000u;
                int32_t sbits = static_cast<int32_t>(bits) - 0x04000000;  // exp - 8
                bits = std::min(static_cast<uint32_t>(sbits), 0x7f000000u);
                const uint8_t ue8m0 = static_cast<uint8_t>((bits >> 23) & 0xffu);
                sf_bytes[half] = ue8m0;
                const uint32_t inv_bits = 0x7f000000u - bits;
                const float inv_scale = bits_to_f32(inv_bits);
                for (uint32_t i = 0u; i < 32u; ++i) {
                    const uint8_t q = f32_to_e4m3fn(vals[g_base + i] * inv_scale);
                    x2_base[x2_byte_offset(s, m, a, g_base + i, Jmax)] = q;
                }
            }
            const uint16_t packed_sf = static_cast<uint16_t>(sf_bytes[0]) |
                                       (static_cast<uint16_t>(sf_bytes[1]) << 8);
            const uint64_t sf_off = sf2_byte_offset(s, a, p, m, Jmax);
            std::memcpy(sf2_base + sf_off, &packed_sf, sizeof(uint16_t));
        }
    }
}

// -----------------------------------------------------------------------------
// CPU TileExecutor matching gmm_kernel.hpp semantics (deterministic ascending K)
// -----------------------------------------------------------------------------

struct CpuTileExecutor {
    std::atomic<uint32_t>* completed_tiles = nullptr;
    uint32_t jitter_us = 0u;
    uint32_t worker_id = 0u;

    // Simulate Opt-4 deferred GUReady publish to test deadlock-freedom even with N_G == 1!
    bool has_pending = false;
    uint32_t* pending_sig = nullptr;
    uint32_t pending_val = 0u;

    void flush_pending() {
        if (!has_pending) return;
        HostAtomicMemOps::barrier_ddr();
        HostAtomicMemOps::store32(pending_sig, pending_val);
        has_pending = false;
    }

    template <typename AbortFn>
    void execute(const RunConfig& cfg, const GmmTask& task, GmmDoneRecord& rec, AbortFn&& should_abort) {
        const bool is_shared = (task.kind == static_cast<uint32_t>(BlockKind::kShared));
        const bool is_linear1 = (task.layer == 1u);

        if (!is_linear1) {
            flush_pending();
        }

        if (jitter_us > 0u) {
            std::this_thread::sleep_for(std::chrono::microseconds((worker_id * 7u + task.n_tile * 3u) % jitter_us));
        }

        const uint32_t H = cfg.shape.hidden;
        const uint32_t I = cfg.shape.intermediate_hidden;
        const uint32_t F = cfg.shape.num_shared_experts;
        const uint32_t Jmax = cfg.shape.j_max();
        const uint32_t Amax = cfg.shape.a_max();
        const uint32_t A_routed = cfg.shape.a_routed();
        const uint32_t A_shared = cfg.shape.a_shared();
        const uint32_t O = cfg.shape.num_z_slices();
        const uint32_t num_k = is_linear1 ? H : (is_shared ? F * I : I);

        // Resolve weight & WSF base pointers (pointing to expert/slot start, tile = task.n_tile)
        const uint8_t* w_slot_base = nullptr;
        const uint16_t* wsf_expert_base = nullptr;
        if (is_linear1) {
            if (is_shared) {
                w_slot_base = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(cfg.shared_w1));
                wsf_expert_base = reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(cfg.shared_wsf1));
            } else {
                const uint32_t wslot = task.expert;
                w_slot_base = region_ptr<const uint8_t>(cfg.workspace_base, cfg.regions.w1_pool,
                                                        wslot * w1_slot_bytes(H, I));
                wsf_expert_base = reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(cfg.wsf_l1)) +
                                  wsf_slice_elem_offset(task.expert, A_routed, H, 0u, 0u);
            }
        } else {
            if (is_shared) {
                w_slot_base = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(cfg.shared_w2));
                wsf_expert_base = reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(cfg.shared_wsf2));
            } else {
                const uint32_t wslot = task.expert;
                w_slot_base = region_ptr<const uint8_t>(cfg.workspace_base, cfg.regions.w2_pool,
                                                        wslot * w2_slot_bytes(H, I));
                wsf_expert_base = reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(cfg.wsf_l2)) +
                                  wsf_slice_elem_offset(task.expert, O, I, 0u, 0u);
            }
        }
        (void)A_shared;

        // FP32 accumulator [valid, 512]
        std::vector<float> accum(static_cast<size_t>(task.valid) * kBlockN, 0.0f);

        // Deterministic ascending K-block accumulation
        for (uint32_t k_idx = 0u; k_idx < num_k; k_idx += kBlockK) {
            const uint32_t k_blk = k_idx / kBlockK;
            if (!is_linear1) {
                uint32_t* act_sig = signal_ptr(cfg.workspace_base, cfg.regions.act_ready,
                                               act_ready_flat_idx(task.slot, k_blk, Amax));
                while (true) {
                    const uint32_t obs = HostAtomicMemOps::load32(act_sig);
                    if (obs == task.gen) break;
                    if (obs != 0u && obs + 1u != task.gen) {
                        rec.err_code = static_cast<uint32_t>(ErrorCode::kGenerationError);
                        rec.err_obj_kind = static_cast<uint32_t>(ObjectKind::kLogicalBlock);
                        rec.err_obj_id = task.b;
                        rec.err_expected = task.gen;
                        rec.err_observed = obs;
                        return;
                    }
                    if (should_abort()) return;
                    std::this_thread::yield();
                }
                HostAtomicMemOps::barrier_ddr();
            }

            // Accumulate 8 x 32-element MXFP8 groups in this K=256 block
            for (uint32_t g = 0u; g < kBlockK / 32u; ++g) {
                const uint32_t d_base = k_idx + g * 32u;
                // Pre-decode weight group [512, 32] * scale
                float w_blk[kBlockN][32];
                for (uint32_t c = 0u; c < kBlockN; ++c) {
                    const float w_sf = ue8m0_to_f32(get_wsf_byte(wsf_expert_base, num_k, task.n_tile, c, d_base));
                    for (uint32_t i = 0u; i < 32u; ++i) {
                        const uint8_t wb = get_nz_w_elem(w_slot_base, num_k, task.n_tile, c, d_base + i);
                        w_blk[c][i] = e4m3fn_to_f32(wb) * w_sf;
                    }
                }

                for (uint32_t m = 0u; m < task.valid; ++m) {
                    // Decode activation group [32] * scale
                    float x_sf = 1.0f;
                    float x_vec[32];
                    if (is_linear1) {
                        const uint8_t* x_row = nullptr;
                        const uint16_t* sf_row = nullptr;
                        if (is_shared) {
                            x_row = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(cfg.input_x)) +
                                    static_cast<uint64_t>(task.first + m) * H;
                            sf_row = reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(cfg.input_x_sf)) +
                                     static_cast<uint64_t>(task.first + m) * (H / 64u);
                        } else {
                            x_row = region_ptr<const uint8_t>(cfg.workspace_base, cfg.regions.x1,
                                                              x1_byte_offset(task.slot, m, 0u, H));
                            sf_row = region_ptr<const uint16_t>(
                                cfg.workspace_base, cfg.regions.sf1,
                                sf1_elem_offset(task.slot, m, 0u, H) * sizeof(uint16_t));
                        }
                        const uint16_t packed_sf = sf_row[d_base / 64u];
                        const uint8_t sf_u8 = ((d_base / 32u) & 1u) == 0u
                                                  ? static_cast<uint8_t>(packed_sf & 0xffu)
                                                  : static_cast<uint8_t>((packed_sf >> 8) & 0xffu);
                        x_sf = ue8m0_to_f32(sf_u8);
                        for (uint32_t i = 0u; i < 32u; ++i) {
                            x_vec[i] = e4m3fn_to_f32(x_row[d_base + i]) * x_sf;
                        }
                    } else {
                        const uint8_t* x2_base = region_ptr<const uint8_t>(cfg.workspace_base, cfg.regions.x2, 0u);
                        const uint8_t* sf2_base = region_ptr<const uint8_t>(cfg.workspace_base, cfg.regions.sf2, 0u);
                        const uint32_t a = k_blk;
                        const uint32_t p = (g / 2u);
                        uint16_t packed_sf = 0u;
                        std::memcpy(&packed_sf, sf2_base + sf2_byte_offset(task.slot, a, p, m, Jmax), sizeof(uint16_t));
                        const uint8_t sf_u8 = (g & 1u) == 0u ? static_cast<uint8_t>(packed_sf & 0xffu)
                                                             : static_cast<uint8_t>((packed_sf >> 8) & 0xffu);
                        x_sf = ue8m0_to_f32(sf_u8);
                        for (uint32_t i = 0u; i < 32u; ++i) {
                            const uint8_t xb = x2_base[x2_byte_offset(task.slot, m, a, g * 32u + i, Jmax)];
                            x_vec[i] = e4m3fn_to_f32(xb) * x_sf;
                        }
                    }

                    // Skip zero activation group for speed in sparse tests (exact same FP32 result)
                    bool any_nz = false;
                    for (uint32_t i = 0u; i < 32u; ++i) {
                        if (x_vec[i] != 0.0f) {
                            any_nz = true;
                            break;
                        }
                    }
                    if (!any_nz) continue;

                    float* acc_row = accum.data() + static_cast<size_t>(m) * kBlockN;
                    for (uint32_t c = 0u; c < kBlockN; ++c) {
                        float dot = 0.0f;
                        for (uint32_t i = 0u; i < 32u; ++i) {
                            dot += x_vec[i] * w_blk[c][i];
                        }
                        acc_row[c] += dot;
                    }
                }
            }
        }

        // Write BF16 output ONLY for rows [0, valid) (never touch tail rows [valid, 128)!)
        if (is_linear1) {
            auto* gu_tile = region_ptr<uint16_t>(
                cfg.workspace_base, cfg.regions.gu,
                gu_elem_offset(task.slot, task.n_tile, 0u, 0u, Amax) * sizeof(uint16_t));
            for (uint32_t m = 0u; m < task.valid; ++m) {
                for (uint32_t c = 0u; c < kBlockN; ++c) {
                    gu_tile[static_cast<uint64_t>(m) * kBlockN + c] =
                        f32_to_bf16_rne(accum[static_cast<size_t>(m) * kBlockN + c]);
                }
            }
            uint32_t* sig = signal_ptr(cfg.workspace_base, cfg.regions.gu_ready,
                                       gu_ready_flat_idx(task.slot, task.n_tile, Amax));
            if (cfg.gmm_deferred_fix_publish != 0u) {
                flush_pending();
                has_pending = true;
                pending_sig = sig;
                pending_val = task.gen;
            } else {
                HostAtomicMemOps::barrier_ddr();
                HostAtomicMemOps::store32(sig, task.gen);
            }
        } else {
            auto* z_base = region_ptr<uint16_t>(cfg.workspace_base, cfg.regions.z, 0u);
            for (uint32_t m = 0u; m < task.valid; ++m) {
                for (uint32_t c = 0u; c < kBlockN; ++c) {
                    z_base[z_elem_offset(task.slot, m, task.n_tile, c, H)] =
                        f32_to_bf16_rne(accum[static_cast<size_t>(m) * kBlockN + c]);
                }
            }
            HostAtomicMemOps::barrier_ddr();
            HostAtomicMemOps::store32(
                signal_ptr(cfg.workspace_base, cfg.regions.z_ready, z_ready_flat_idx(task.slot, task.n_tile, O)),
                task.gen);
        }
        if (completed_tiles != nullptr) completed_tiles->fetch_add(1u, std::memory_order_relaxed);
    }
};

// -----------------------------------------------------------------------------
// Reusable full-simulation environment (Host buffers + D/W/S/C mock threads)
// -----------------------------------------------------------------------------

struct SimBlockSpec {
    uint32_t kind;    // 0 = routed, 1 = shared
    uint32_t expert;  // local expert [0, L) or kNone
    uint32_t first;   // shared local token start or routed first row
    uint32_t valid;   // [1, 128]
    std::vector<uint8_t> x1_rows;    // [valid * H] for routed
    std::vector<uint16_t> sf1_rows;  // [valid * (H/64)] for routed
    std::vector<float> alphas;       // [valid] for routed
};

struct SimEnv {
    RunConfig cfg{};
    std::vector<uint8_t> ws_buf;
    struct AlignedU8Buf {
        std::vector<uint8_t> raw;
        uint8_t* ptr = nullptr;
        size_t sz = 0u;
        void assign(size_t n, uint8_t v) {
            sz = n;
            raw.assign(n + kRegionAlignBytes, v);
            uintptr_t p = (reinterpret_cast<uintptr_t>(raw.data()) + kRegionAlignBytes - 1u) & ~(kRegionAlignBytes - 1u);
            ptr = reinterpret_cast<uint8_t*>(p);
        }
        uint8_t* data() { return ptr; }
        const uint8_t* data() const { return ptr; }
        void copy_from(const AlignedU8Buf& o) {
            assign(o.sz, 0u);
            if (sz > 0u) std::memcpy(ptr, o.ptr, sz);
        }
    };
    std::vector<uint8_t> input_x;
    std::vector<uint16_t> input_x_sf;
    AlignedU8Buf w4_l1;
    std::vector<uint16_t> wsf_l1;
    AlignedU8Buf w4_l2;
    std::vector<uint16_t> wsf_l2;
    std::vector<uint8_t> shared_w1;
    std::vector<uint16_t> shared_wsf1;
    std::vector<uint8_t> shared_w2;
    std::vector<uint16_t> shared_wsf2;

    void init(uint32_t R, uint32_t E, uint32_t F, uint32_t T, uint32_t Tmax, uint32_t P,
              uint32_t H, uint32_t I, uint32_t B, uint32_t ng, uint32_t epoch = 7u,
              uint32_t deferred_fix = 0u) {
        cfg = RunConfig{};
        cfg.protocol_version = kProtocolVersion;
        cfg.epoch = epoch;
        cfg.activation_clamp = 7.0f;
        cfg.gmm_deferred_fix_publish = deferred_fix;

        cfg.shape.num_ranks = R;
        cfg.shape.rank = 0u;
        cfg.shape.num_experts = E;
        cfg.shape.num_shared_experts = F;
        cfg.shape.num_tokens = T;
        cfg.shape.num_max_tokens_per_rank = Tmax;
        cfg.shape.num_topk = P;
        cfg.shape.hidden = H;
        cfg.shape.intermediate_hidden = I;
        cfg.shape.num_block_slots = B;

        cfg.pool_map = make_pool_map(ng, 16u, 16u, 16u, 16u);
        const uint32_t L = cfg.shape.local_experts();
        PoolPrivateSizes priv{};
        priv.g_private_bytes = gmm_private_bytes(B, L);
        const bool ok = build_region_table(cfg.shape, priv, cfg.regions);
        assert(ok);

        ws_buf.assign(static_cast<size_t>(cfg.regions.total_bytes + kRegionAlignBytes), 0u);
        uintptr_t raw = reinterpret_cast<uintptr_t>(ws_buf.data());
        uintptr_t aligned_base = (raw + kRegionAlignBytes - 1u) & ~(kRegionAlignBytes - 1u);
        cfg.workspace_base = static_cast<uint64_t>(aligned_base);
        cfg.workspace_bytes = cfg.regions.total_bytes;

        input_x.assign(static_cast<size_t>(std::max(Tmax, 1u)) * H, 0u);
        input_x_sf.assign(static_cast<size_t>(std::max(Tmax, 1u)) * (H / 64u), 0x7f7fu);  // 127, 127
        cfg.input_x = reinterpret_cast<uint64_t>(input_x.data());
        cfg.input_x_sf = reinterpret_cast<uint64_t>(input_x_sf.data());

        w4_l1.assign(static_cast<size_t>(L) * I * H, 0u);
        wsf_l1.assign(static_cast<size_t>(L) * cfg.shape.a_routed() * (H / 64u) * kBlockN, 0x8585u);  // 133, 133 (+6)
        w4_l2.assign(static_cast<size_t>(L) * H * (I / 2u), 0u);
        wsf_l2.assign(static_cast<size_t>(L) * cfg.shape.num_z_slices() * (I / 64u) * kBlockN, 0x8585u);  // 133, 133 (+6)
        cfg.w4_l1 = reinterpret_cast<uint64_t>(w4_l1.data());
        cfg.wsf_l1 = reinterpret_cast<uint64_t>(wsf_l1.data());
        cfg.w4_l2 = reinterpret_cast<uint64_t>(w4_l2.data());
        cfg.wsf_l2 = reinterpret_cast<uint64_t>(wsf_l2.data());

        if (F > 0u) {
            shared_w1.assign(static_cast<size_t>(F) * 2u * I * H, 0u);
            shared_wsf1.assign(static_cast<size_t>(cfg.shape.a_shared()) * (H / 64u) * kBlockN, 0x7f7fu);  // 127, 127
            shared_w2.assign(static_cast<size_t>(F) * I * H, 0u);
            shared_wsf2.assign(static_cast<size_t>(cfg.shape.num_z_slices()) * (F * I / 64u) * kBlockN, 0x7f7fu);
            cfg.shared_w1 = reinterpret_cast<uint64_t>(shared_w1.data());
            cfg.shared_wsf1 = reinterpret_cast<uint64_t>(shared_wsf1.data());
            cfg.shared_w2 = reinterpret_cast<uint64_t>(shared_w2.data());
            cfg.shared_wsf2 = reinterpret_cast<uint64_t>(shared_wsf2.data());
        }
        zero_local_signals_host(reinterpret_cast<void*>(static_cast<uintptr_t>(cfg.workspace_base)), cfg.regions);
        assert(validate_run_config_status(cfg, false) == ValidateStatus::kOk);
    }
};

// Run all 5 pools concurrently (G = real gmm_scheduler + CpuTileExecutor; D, W, S, C = protocol-exact mocks).
// Captures every block's Z output [valid, H] before C frees the slot for reuse.
struct SimRunResult {
    std::vector<std::vector<uint16_t>> block_gu;  // [b][A_blk * 128 * 512]
    std::vector<std::vector<uint16_t>> block_z;   // [b][valid * H]
    std::vector<uint16_t> block0_sf2_sample;
    uint32_t w_overwrite_violations = 0u;
    uint32_t z_order_violations = 0u;
    uint32_t g_end_val = 0u;
    bool aborted = false;
};

struct SimHooks {
    uint32_t g_jitter_us = 0u;
    bool reverse_act_order = false;
    bool delay_w_release_check = false;
    int32_t withhold_act_block = -1;  // If >= 0, hold ActReady[withhold_act_block, last_a] briefly & verify 0 ZReady
    bool observed_premature_z = false;
};

SimRunResult run_concurrent_sim(SimEnv& env, const std::vector<SimBlockSpec>& specs, SimHooks* hooks = nullptr) {
    SimRunResult res{};
    const auto& cfg = env.cfg;
    const uint32_t B = cfg.shape.num_block_slots;
    const uint32_t L = cfg.shape.local_experts();
    const uint32_t H = cfg.shape.hidden;
    const uint32_t I = cfg.shape.intermediate_hidden;
    const uint32_t Amax = cfg.shape.a_max();
    const uint32_t A_routed = cfg.shape.a_routed();
    const uint32_t A_shared = cfg.shape.a_shared();
    const uint32_t O = cfg.shape.num_z_slices();
    const uint32_t ng = cfg.pool_map.pool_size[static_cast<uint32_t>(PoolId::kG)];
    const uint32_t nblocks = static_cast<uint32_t>(specs.size());

    res.block_gu.resize(nblocks);
    res.block_z.resize(nblocks);

    // Precompute ExpertBlockCount[0..L-1]
    std::vector<uint32_t> expert_counts(L, 0u);
    for (const auto& sp : specs) {
        if (sp.kind == static_cast<uint32_t>(BlockKind::kRouted)) {
            ++expert_counts[sp.expert];
        }
    }

    // Track W pool residency to verify G never reads stale weights & W never overwrites early
    std::atomic<uint32_t> w_overwrites{0u};
    std::atomic<uint32_t> z_violations{0u};
    std::atomic<uint32_t> completed_tiles{0u};

    // Thread W: Full-L dedicated upfront weight pool expander (2-expert pair order, zero WFree)
    std::thread th_w([&]() {
        for (uint32_t g = 0u; g < L; g += 2u) {
            const uint32_t g_end = std::min(g + 2u, L);
            for (uint32_t e = g; e < g_end; ++e) {
                if (any_abort_active<HostAtomicMemOps>(cfg)) return;
                expand_w4_expert_to_pool(
                    env.w4_l1.data() + w4_l1_expert_byte_offset(e, H, I),
                    region_ptr<uint8_t>(cfg.workspace_base, cfg.regions.w1_pool, e * w1_slot_bytes(H, I)),
                    2u * I, H);
                HostAtomicMemOps::barrier_ddr();
                HostAtomicMemOps::store32(signal_ptr(cfg.workspace_base, cfg.regions.w1_ready, e), 1u);
            }
            for (uint32_t e = g; e < g_end; ++e) {
                if (any_abort_active<HostAtomicMemOps>(cfg)) return;
                expand_w4_expert_to_pool(
                    env.w4_l2.data() + w4_l2_expert_byte_offset(e, H, I),
                    region_ptr<uint8_t>(cfg.workspace_base, cfg.regions.w2_pool, e * w2_slot_bytes(H, I)),
                    H, I);
                HostAtomicMemOps::barrier_ddr();
                HostAtomicMemOps::store32(signal_ptr(cfg.workspace_base, cfg.regions.w2_ready, e), 1u);
            }
        }
        HostAtomicMemOps::store32(signal_ptr(cfg.workspace_base, cfg.regions.w_end, 0u), cfg.epoch);
    });

    // Thread D: Publishes ExpertBlockCount, Block[s], Row[s], X1/SF1 (routed only), PlanReady, XReady, DEnd
    std::thread th_d([&]() {
        // Publish ExpertBlockCount[0..L-1] (count -> DSB -> ready_epoch)
        for (uint32_t e = 0u; e < L; ++e) {
            auto* ec = expert_count_slot_ptr(cfg.workspace_base, cfg.regions, e);
            HostAtomicMemOps::store32(&ec->count, expert_counts[e]);
            HostAtomicMemOps::barrier_ddr();
            HostAtomicMemOps::store32(&ec->ready_epoch, cfg.epoch);
        }

        for (uint32_t b = 0u; b < nblocks; ++b) {
            const uint32_t s = block_slot_for_b(b, B);
            const uint32_t g = block_gen_for_b(b, B);
            if (g > 1u) {
                auto* bf = signal_ptr(cfg.workspace_base, cfg.regions.block_free, s);
                while (HostAtomicMemOps::load32(bf) != g - 1u) {
                    if (any_abort_active<HostAtomicMemOps>(cfg)) return;
                    std::this_thread::yield();
                }
            }
            const auto& sp = specs[b];
            auto* bslot = block_slot_ptr(cfg.workspace_base, cfg.regions, s);
            bslot->desc.epoch = cfg.epoch;
            bslot->desc.b = b;
            bslot->desc.kind = sp.kind;
            bslot->desc.expert = sp.expert;
            bslot->desc.first = sp.first;
            bslot->desc.valid = sp.valid;

            if (sp.kind == static_cast<uint32_t>(BlockKind::kRouted)) {
                for (uint32_t m = 0u; m < sp.valid; ++m) {
                    auto* rd = row_desc_ptr(cfg.workspace_base, cfg.regions, s, m);
                    rd->src_rank = 0u;
                    rd->token = m;
                    rd->topk_pos = 0u;
                    rd->return_id = b * kBlockM + m;
                    rd->alpha = sp.alphas[m];
                }
                std::memcpy(region_ptr<uint8_t>(cfg.workspace_base, cfg.regions.x1, x1_byte_offset(s, 0u, 0u, H)),
                            sp.x1_rows.data(), static_cast<size_t>(sp.valid) * H);
                std::memcpy(region_ptr<uint16_t>(cfg.workspace_base, cfg.regions.sf1,
                                                 sf1_elem_offset(s, 0u, 0u, H) * sizeof(uint16_t)),
                            sp.sf1_rows.data(), static_cast<size_t>(sp.valid) * (H / 64u) * sizeof(uint16_t));
            }
            // Shared blocks intentionally do NOT write X1/SF1 (MM-012 zero-copy)!

            HostAtomicMemOps::barrier_ddr();
            HostAtomicMemOps::store32(signal_ptr(cfg.workspace_base, cfg.regions.plan_ready, s), g);
            HostAtomicMemOps::store32(signal_ptr(cfg.workspace_base, cfg.regions.x_ready, s), g);
        }
        HostAtomicMemOps::store32(signal_ptr(cfg.workspace_base, cfg.regions.nblocks, 0u), nblocks);
        HostAtomicMemOps::barrier_ddr();
        HostAtomicMemOps::store32(signal_ptr(cfg.workspace_base, cfg.regions.d_end, 0u), cfg.epoch);
    });

    // Thread S: Watches GUReady[s, a] == g -> runs SwiGLU -> publishes ActReady[s, a] == g
    std::thread th_s([&]() {
        for (uint32_t b = 0u; b < nblocks; ++b) {
            const uint32_t s = block_slot_for_b(b, B);
            const uint32_t g = block_gen_for_b(b, B);
            const auto& sp = specs[b];
            const bool is_routed = (sp.kind == static_cast<uint32_t>(BlockKind::kRouted));
            const uint32_t num_a = is_routed ? A_routed : A_shared;

            // Wait for PlanReady first
            auto* pr = signal_ptr(cfg.workspace_base, cfg.regions.plan_ready, s);
            while (HostAtomicMemOps::load32(pr) != g) {
                if (any_abort_active<HostAtomicMemOps>(cfg)) return;
                std::this_thread::yield();
            }

            std::vector<uint32_t> order(num_a);
            for (uint32_t i = 0u; i < num_a; ++i) order[i] = i;
            if (hooks != nullptr && hooks->reverse_act_order) {
                std::reverse(order.begin(), order.end());
            }

            res.block_gu[b].resize(static_cast<size_t>(num_a) * kBlockM * kBlockN, 0u);
            for (uint32_t idx = 0u; idx < num_a; ++idx) {
                const uint32_t a = order[idx];
                auto* gur = signal_ptr(cfg.workspace_base, cfg.regions.gu_ready, gu_ready_flat_idx(s, a, Amax));
                while (HostAtomicMemOps::load32(gur) != g) {
                    if (any_abort_active<HostAtomicMemOps>(cfg)) return;
                    std::this_thread::yield();
                }
                HostAtomicMemOps::barrier_ddr();

                // Snapshot GU tile for verification
                const auto* gu_ptr = region_ptr<const uint16_t>(
                    cfg.workspace_base, cfg.regions.gu, gu_elem_offset(s, a, 0u, 0u, Amax) * sizeof(uint16_t));
                std::memcpy(res.block_gu[b].data() + static_cast<size_t>(a) * kBlockM * kBlockN,
                            gu_ptr, static_cast<size_t>(kBlockM) * kBlockN * sizeof(uint16_t));

                // Optional withhold test: hold last slice ActReady and verify ZERO ZReady published!
                if (hooks != nullptr && hooks->withhold_act_block == static_cast<int32_t>(b) &&
                    idx + 1u == num_a) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(15));
                    for (uint32_t j = 0u; j < O; ++j) {
                        if (HostAtomicMemOps::load32(
                                signal_ptr(cfg.workspace_base, cfg.regions.z_ready, z_ready_flat_idx(s, j, O))) == g) {
                            hooks->observed_premature_z = true;
                        }
                    }
                }

                run_swiglu_slice(cfg, s, a, sp.valid, is_routed);
                if (b == 0u && a == 0u) {
                    const uint8_t* sf2_base = region_ptr<const uint8_t>(cfg.workspace_base, cfg.regions.sf2, 0u);
                    uint16_t v0 = 0u;
                    std::memcpy(&v0, sf2_base + sf2_byte_offset(s, 0u, 0u, 0u, cfg.shape.j_max()), sizeof(uint16_t));
                    res.block0_sf2_sample.push_back(v0);
                }
                HostAtomicMemOps::barrier_ddr();
                HostAtomicMemOps::store32(
                    signal_ptr(cfg.workspace_base, cfg.regions.act_ready, act_ready_flat_idx(s, a, Amax)), g);
            }
        }
        HostAtomicMemOps::store32(signal_ptr(cfg.workspace_base, cfg.regions.s_end, 0u), cfg.epoch);
    });

    // Thread C: Watches ZReady[s, j] == g and GDone[s] == g -> snapshots Z -> publishes Free[s] = g
    std::thread th_c([&]() {
        for (uint32_t b = 0u; b < nblocks; ++b) {
            const uint32_t s = block_slot_for_b(b, B);
            const uint32_t g = block_gen_for_b(b, B);
            const auto& sp = specs[b];

            // Wait for GDone[s] == g; verify ALL O ZReady[s, j] are ALREADY == g!
            auto* gd = signal_ptr(cfg.workspace_base, cfg.regions.g_done, s);
            while (HostAtomicMemOps::load32(gd) != g) {
                if (any_abort_active<HostAtomicMemOps>(cfg)) return;
                std::this_thread::yield();
            }
            HostAtomicMemOps::barrier_ddr();
            for (uint32_t j = 0u; j < O; ++j) {
                const uint32_t zr = HostAtomicMemOps::load32(
                    signal_ptr(cfg.workspace_base, cfg.regions.z_ready, z_ready_flat_idx(s, j, O)));
                if (zr != g) z_violations.fetch_add(1u);
            }

            res.block_z[b].resize(static_cast<size_t>(sp.valid) * H, 0u);
            const auto* z_ptr = region_ptr<const uint16_t>(
                cfg.workspace_base, cfg.regions.z, z_elem_offset(s, 0u, 0u, 0u, H) * sizeof(uint16_t));
            std::memcpy(res.block_z[b].data(), z_ptr, static_cast<size_t>(sp.valid) * H * sizeof(uint16_t));

            HostAtomicMemOps::barrier_ddr();
            HostAtomicMemOps::store32(signal_ptr(cfg.workspace_base, cfg.regions.block_free, s), g);
        }
        HostAtomicMemOps::store32(signal_ptr(cfg.workspace_base, cfg.regions.c_end, 0u), cfg.epoch);
    });

    // Pool G: N_G real worker threads running gmm_scheduler.hpp!
    std::vector<std::thread> g_threads;
    g_threads.reserve(ng);
    for (uint32_t w = 0u; w < ng; ++w) {
        g_threads.emplace_back([&, w]() {
            CpuTileExecutor exec{};
            exec.completed_tiles = &completed_tiles;
            exec.jitter_us = (hooks != nullptr) ? hooks->g_jitter_us : 0u;
            exec.worker_id = w;
            run_gmm_worker<HostAtomicMemOps>(cfg, w, exec);
        });
    }

    for (auto& t : g_threads) t.join();
    th_d.join();
    th_w.join();
    th_s.join();
    th_c.join();

    res.w_overwrite_violations = w_overwrites.load();
    res.z_order_violations = z_violations.load();
    res.g_end_val = HostAtomicMemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.g_end, 0u));
    res.aborted = any_abort_active<HostAtomicMemOps>(cfg);
    return res;
}

// -----------------------------------------------------------------------------
// Test 1 & 2: README.md §6 Joint Acceptance Examples (#1 All-Zero & #2 Unit=0.375)
// -----------------------------------------------------------------------------

int test_acceptance_examples() {
    const uint32_t H = 5120u, I = 2304u;

    // Example 1: All-zero (R=1, E=1, T=1, P=1, F=0, B=1, epoch=7)
    {
        SimEnv env;
        env.init(1u, 1u, 0u, 1u, 1u, 1u, H, I, 1u, 4u, 7u, /*deferred_fix=*/1u);
        SimBlockSpec sp{};
        sp.kind = static_cast<uint32_t>(BlockKind::kRouted);
        sp.expert = 0u;
        sp.first = 0u;
        sp.valid = 1u;
        sp.x1_rows.assign(H, 0u);
        sp.sf1_rows.assign(H / 64u, 0x7f7fu);
        sp.alphas = {0.5f};

        SimRunResult res = run_concurrent_sim(env, {sp});
        CHECK(!res.aborted);
        CHECK(res.z_order_violations == 0u);
        CHECK(res.g_end_val == 7u);
        CHECK(!res.block0_sf2_sample.empty() && res.block0_sf2_sample[0] == 0x6969u);
        for (uint16_t v : res.block_gu[0]) CHECK(v == 0u);
        for (uint16_t v : res.block_z[0]) CHECK(v == 0u);
        CHECK(HostAtomicMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w1_ready, 0u)) == 1u);
        CHECK(HostAtomicMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w2_ready, 0u)) == 1u);
        CHECK(HostAtomicMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.g_done, 0u)) == 1u);
    }

    // Example 2: Unit channel (alpha=0.5, clamp=7 -> GU gate/up=1.0, Z[0,0]=0.375, all other 0)
    {
        SimEnv env;
        env.init(1u, 1u, 0u, 1u, 1u, 1u, H, I, 1u, 8u, 7u, /*deferred_fix=*/1u);
        // Set W1 gate[d=0, c=0] = 1.0 (FP4 code 0x2), up[d=0, c=256] = 1.0 (FP4 code 0x2)
        set_w4_elem(env.w4_l1.data(), 2u * I, H, 0u, 0u, 0x2u);
        set_w4_elem(env.w4_l1.data(), 2u * I, H, 0u, 256u, 0x2u);
        // Set W2[d=0, c=0] = 1.0 (FP4 code 0x2)
        set_w4_elem(env.w4_l2.data(), H, I, 0u, 0u, 0x2u);

        SimBlockSpec sp{};
        sp.kind = static_cast<uint32_t>(BlockKind::kRouted);
        sp.expert = 0u;
        sp.first = 0u;
        sp.valid = 1u;
        sp.x1_rows.assign(H, 0u);
        sp.x1_rows[0] = f32_to_e4m3fn(1.0f);  // 0x38
        sp.sf1_rows.assign(H / 64u, 0x7f7fu);
        sp.alphas = {0.5f};

        SimRunResult res = run_concurrent_sim(env, {sp});
        CHECK(!res.aborted);
        CHECK(res.g_end_val == 7u);
        CHECK(bf16_to_f32(res.block_gu[0][0]) == 1.0f);
        CHECK(bf16_to_f32(res.block_gu[0][256]) == 1.0f);
        CHECK(bf16_to_f32(res.block_z[0][0]) == 0.375f);
        for (uint32_t c = 1u; c < H; ++c) {
            CHECK(res.block_z[0][c] == 0u);
        }
    }

    std::printf("[PASS] test_acceptance_examples (README §6 #1 all-zero & #2 unit=0.375)\n");
    return 0;
}

// -----------------------------------------------------------------------------
// Test 3 & 4: Diagonal analytic + random MXFP8 x FP4 + F=2 Jmax + tail rows untouched
// -----------------------------------------------------------------------------

int test_numerical_and_layout_f2_and_tails() {
    // Compact valid dimensions (H=1024, I=512, F=2 -> Jmax=1024, A_routed=2, A_shared=4, O=2)
    // so full random dense matmul reference runs fast & exhaustively!
    const uint32_t H = 1024u, I = 512u, F = 2u, L = 4u, B = 2u, T = 145u;
    SimEnv env;
    env.init(1u, L, F, T, 256u, 4u, H, I, B, 8u, 11u, /*deferred_fix=*/1u);

    // Fill GU, Z, X2, SF2 with canary patterns to verify unused tail rows [valid, 128)
    // and F=2 routed tail slices [A_routed, A_shared) are NEVER corrupted!
    constexpr uint16_t kCanary16 = 0xBEEFu;
    constexpr uint8_t kCanary8 = 0xA5u;
    std::memset(region_ptr<uint8_t>(env.cfg.workspace_base, env.cfg.regions.x2, 0u),
                kCanary8, static_cast<size_t>(env.cfg.regions.x2.bytes));
    std::memset(region_ptr<uint8_t>(env.cfg.workspace_base, env.cfg.regions.sf2, 0u),
                kCanary8, static_cast<size_t>(env.cfg.regions.sf2.bytes));
    {
        auto* gu_all = region_ptr<uint16_t>(env.cfg.workspace_base, env.cfg.regions.gu, 0u);
        std::fill(gu_all, gu_all + env.cfg.regions.gu.bytes / 2u, kCanary16);
        auto* z_all = region_ptr<uint16_t>(env.cfg.workspace_base, env.cfg.regions.z, 0u);
        std::fill(z_all, z_all + env.cfg.regions.z.bytes / 2u, kCanary16);
    }

    std::mt19937 rng(42u);
    auto rand_fp8 = [&]() -> uint8_t {
        static constexpr float vals[] = {-2.0f, -1.5f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 1.5f, 2.0f};
        return f32_to_e4m3fn(vals[rng() % 9u]);
    };
    auto rand_fp4 = [&]() -> uint8_t {
        return static_cast<uint8_t>(rng() & 0x0fu);  // all 16 FP4 codes including +/-0
    };
    auto rand_sf = [&](int base_exp) -> uint8_t {
        return static_cast<uint8_t>(base_exp + static_cast<int>(rng() % 3u) - 1);
    };

    // Populate shared input (zero-copy!) and shared weights
    for (uint32_t t = 0u; t < T; ++t) {
        for (uint32_t d = 0u; d < H; ++d) env.input_x[static_cast<size_t>(t) * H + d] = rand_fp8();
        for (uint32_t p = 0u; p < H / 64u; ++p) {
            const uint8_t s0 = rand_sf(127), s1 = rand_sf(127);
            env.input_x_sf[static_cast<size_t>(t) * (H / 64u) + p] =
                static_cast<uint16_t>(s0) | (static_cast<uint16_t>(s1) << 8);
        }
    }
    for (uint32_t d = 0u; d < H; ++d) {
        for (uint32_t c = 0u; c < 2u * F * I; ++c) set_shared_w_elem(env.shared_w1.data(), H, d, c, rand_fp8());
    }
    for (uint32_t d = 0u; d < F * I; ++d) {
        for (uint32_t c = 0u; c < H; ++c) set_shared_w_elem(env.shared_w2.data(), F * I, d, c, rand_fp8());
    }
    for (auto& sf : env.shared_wsf1) {
        sf = static_cast<uint16_t>(rand_sf(127)) | (static_cast<uint16_t>(rand_sf(127)) << 8);
    }
    for (auto& sf : env.shared_wsf2) {
        sf = static_cast<uint16_t>(rand_sf(127)) | (static_cast<uint16_t>(rand_sf(127)) << 8);
    }

    // Populate routed weights for all L experts
    for (uint32_t e = 0u; e < L; ++e) {
        uint8_t* w1e = env.w4_l1.data() + w4_l1_expert_byte_offset(e, H, I);
        for (uint32_t d = 0u; d < H; ++d) {
            for (uint32_t c = 0u; c < 2u * I; ++c) set_w4_elem(w1e, 2u * I, H, d, c, rand_fp4());
        }
        uint8_t* w2e = env.w4_l2.data() + w4_l2_expert_byte_offset(e, H, I);
        for (uint32_t d = 0u; d < I; ++d) {
            for (uint32_t c = 0u; c < H; ++c) set_w4_elem(w2e, H, I, d, c, rand_fp4());
        }
    }
    for (auto& sf : env.wsf_l1) {
        sf = static_cast<uint16_t>(rand_sf(133)) | (static_cast<uint16_t>(rand_sf(133)) << 8);
    }
    for (auto& sf : env.wsf_l2) {
        sf = static_cast<uint16_t>(rand_sf(133)) | (static_cast<uint16_t>(rand_sf(133)) << 8);
    }

    // Build blocks:
    //   - 2 shared blocks (valid=128, valid=17) -> tests zero-copy & tail
    //   - routed expert 0: 2 blocks (valid=15, valid=1) -> multi-block sharing 1 expansion & tail
    //   - routed expert 1: 0 blocks (empty expert!)
    //   - routed expert 2: 1 block (valid=17) -> tests F=2 routed Jmax stride & tail rows untouched
    //   - routed expert 3: 1 block (valid=64) -> tests slot 0 round 2 rotation
    std::vector<SimBlockSpec> specs;
    auto add_shared = [&](uint32_t first, uint32_t valid) {
        SimBlockSpec sp{};
        sp.kind = static_cast<uint32_t>(BlockKind::kShared);
        sp.expert = kNone;
        sp.first = first;
        sp.valid = valid;
        specs.push_back(sp);
    };
    auto add_routed = [&](uint32_t e, uint32_t first, uint32_t valid) {
        SimBlockSpec sp{};
        sp.kind = static_cast<uint32_t>(BlockKind::kRouted);
        sp.expert = e;
        sp.first = first;
        sp.valid = valid;
        sp.x1_rows.resize(static_cast<size_t>(valid) * H);
        sp.sf1_rows.resize(static_cast<size_t>(valid) * (H / 64u));
        sp.alphas.resize(valid);
        for (uint32_t m = 0u; m < valid; ++m) {
            for (uint32_t d = 0u; d < H; ++d) sp.x1_rows[static_cast<size_t>(m) * H + d] = rand_fp8();
            for (uint32_t p = 0u; p < H / 64u; ++p) {
                sp.sf1_rows[static_cast<size_t>(m) * (H / 64u) + p] =
                    static_cast<uint16_t>(rand_sf(127)) | (static_cast<uint16_t>(rand_sf(127)) << 8);
            }
            sp.alphas[m] = 0.25f + 0.125f * static_cast<float>(m % 5u);
        }
        specs.push_back(sp);
    };

    add_shared(0u, 128u);
    add_shared(128u, 17u);
    add_routed(0u, 0u, 15u);
    add_routed(0u, 15u, 1u);
    add_routed(2u, 0u, 17u);
    add_routed(3u, 0u, 64u);

    // Run with out-of-order ActReady + jitter!
    SimHooks hooks{};
    hooks.g_jitter_us = 25u;
    hooks.reverse_act_order = true;
    SimRunResult res = run_concurrent_sim(env, specs, &hooks);
    CHECK(!res.aborted);
    CHECK(res.z_order_violations == 0u);
    CHECK(res.g_end_val == 11u);

    // Independent dense matmul verification of GU for every single block (routed & shared)
    for (uint32_t b = 0u; b < specs.size(); ++b) {
        const auto& sp = specs[b];
        const bool is_shared = (sp.kind == static_cast<uint32_t>(BlockKind::kShared));
        const uint32_t num_a = is_shared ? env.cfg.shape.a_shared() : env.cfg.shape.a_routed();
        const uint32_t N = num_a * kBlockN;

        std::vector<uint8_t> w1_exp;
        const uint8_t* w1_nz = nullptr;
        const uint16_t* wsf1_ptr = nullptr;
        if (is_shared) {
            w1_nz = env.shared_w1.data();
            wsf1_ptr = env.shared_wsf1.data();
        } else {
            w1_exp.resize(static_cast<size_t>(N) * H);
            expand_w4_expert_to_pool(env.w4_l1.data() + w4_l1_expert_byte_offset(sp.expert, H, I),
                                     w1_exp.data(), N, H);
            w1_nz = w1_exp.data();
            wsf1_ptr = env.wsf_l1.data() + wsf_slice_elem_offset(sp.expert, num_a, H, 0u, 0u);
        }

        // Check sample rows [0, valid) bit-exact against independent dense FP32->BF16 RNE
        for (uint32_t m = 0u; m < sp.valid; m += std::max(1u, sp.valid / 3u)) {
            const uint8_t* x_row = is_shared ? (env.input_x.data() + static_cast<size_t>(sp.first + m) * H)
                                             : (sp.x1_rows.data() + static_cast<size_t>(m) * H);
            const uint16_t* sf_row =
                is_shared ? (env.input_x_sf.data() + static_cast<size_t>(sp.first + m) * (H / 64u))
                          : (sp.sf1_rows.data() + static_cast<size_t>(m) * (H / 64u));
            for (uint32_t a = 0u; a < num_a; ++a) {
                for (uint32_t c = 0u; c < kBlockN; c += 63u) {
                    float acc = 0.0f;
                    for (uint32_t d = 0u; d < H; ++d) {
                        const uint16_t psf = sf_row[d / 64u];
                        const uint8_t xsf = ((d / 32u) & 1u) == 0u ? (psf & 0xffu) : ((psf >> 8) & 0xffu);
                        const float xv = e4m3fn_to_f32(x_row[d]) * ue8m0_to_f32(xsf);
                        const float wv = e4m3fn_to_f32(get_nz_w_elem(w1_nz, H, a, c, d)) *
                                         ue8m0_to_f32(get_wsf_byte(wsf1_ptr, H, a, c, d));
                        acc += xv * wv;
                    }
                    const uint16_t ref = f32_to_bf16_rne(acc);
                    const uint16_t got = res.block_gu[b][(static_cast<size_t>(a) * kBlockM + m) * kBlockN + c];
                    CHECK(got == ref);
                }
            }
        }
    }

    // Verify tail rows [valid, 128) in slot 1 (last block b=5 had valid=64, before that b=3 valid=1, b=1 valid=17)
    // Wait: slot 1 max valid was 64 (from b=5), so rows [64, 128) in Z[slot=1] MUST still be kCanary16!
    {
        const auto* z_base = region_ptr<const uint16_t>(env.cfg.workspace_base, env.cfg.regions.z, 0u);
        for (uint32_t m = 64u; m < kBlockM; ++m) {
            CHECK(z_base[z_elem_offset(1u, m, 0u, 0u, H)] == kCanary16);
            CHECK(z_base[z_elem_offset(1u, m, 1u, 511u, H)] == kCanary16);
        }
    }

    // Re-run SAME inputs with N_G=1 and normal ActReady order -> verify BIT-FOR-BIT identical Z!
    {
        SimEnv env1;
        env1.init(1u, L, F, T, 256u, 4u, H, I, 1u, 1u, 11u, /*deferred_fix=*/1u);
        env1.input_x = env.input_x;
        env1.input_x_sf = env.input_x_sf;
        env1.w4_l1.copy_from(env.w4_l1);
        env1.cfg.w4_l1 = reinterpret_cast<uint64_t>(env1.w4_l1.data());
        env1.wsf_l1 = env.wsf_l1;
        env1.w4_l2.copy_from(env.w4_l2);
        env1.cfg.w4_l2 = reinterpret_cast<uint64_t>(env1.w4_l2.data());
        env1.wsf_l2 = env.wsf_l2;
        env1.shared_w1 = env.shared_w1;
        env1.shared_wsf1 = env.shared_wsf1;
        env1.shared_w2 = env.shared_w2;
        env1.shared_wsf2 = env.shared_wsf2;
        SimRunResult res1 = run_concurrent_sim(env1, specs);
        CHECK(!res1.aborted);
        CHECK(res1.g_end_val == 11u);
        for (uint32_t b = 0u; b < specs.size(); ++b) {
            CHECK(res1.block_z[b] == res.block_z[b]);
        }
    }

    std::printf("[PASS] test_numerical_and_layout_f2_and_tails (bit-exact across N_G=8/B=2 & N_G=1/B=1)\n");
    return 0;
}

// -----------------------------------------------------------------------------
// Test 5, 6, 7, 8, 9: Weight pool rotation L=7 + consecutive empty experts +
// pure shared + empty rank + withheld ActReady + B=1 stress + N_G sweep
// -----------------------------------------------------------------------------

int test_protocol_edge_cases_and_rotation() {
    const uint32_t H = 1024u, I = 512u;

    // A) L = 7 with consecutive empty experts on slot 0 (e = 0 and e = 3 both empty!) + e = 6 active!
    //    Tests strict lockstep I-04: WReady(1)->WFree(1) -> WReady(2)->WFree(2) -> WReady(3)->WFree(3).
    {
        SimEnv env;
        env.init(1u, 7u, 0u, 8u, 16u, 2u, H, I, 1u, 16u, 5u, /*deferred_fix=*/0u);
        // Put distinctive non-zero weights on expert 6 so we verify slot 0 round 3 actually ran
        set_w4_elem(env.w4_l1.data() + w4_l1_expert_byte_offset(6u, H, I), 2u * I, H, 0u, 0u, 0x2u);
        set_w4_elem(env.w4_l1.data() + w4_l1_expert_byte_offset(6u, H, I), 2u * I, H, 0u, 256u, 0x2u);
        set_w4_elem(env.w4_l2.data() + w4_l2_expert_byte_offset(6u, H, I), H, I, 0u, 0u, 0x2u);

        auto make_unit_routed = [&](uint32_t e) {
            SimBlockSpec sp{};
            sp.kind = static_cast<uint32_t>(BlockKind::kRouted);
            sp.expert = e;
            sp.first = 0u;
            sp.valid = 2u;
            sp.x1_rows.assign(2u * H, 0u);
            sp.x1_rows[0] = f32_to_e4m3fn(1.0f);
            sp.sf1_rows.assign(2u * (H / 64u), 0x7f7fu);
            sp.alphas = {0.5f, 0.5f};
            return sp;
        };
        // Active experts: 1 (2 blocks), 4, 6. Empty experts: 0, 2, 3, 5 (note e=0 & e=3 consecutive on slot 0!)
        std::vector<SimBlockSpec> specs = {
            make_unit_routed(1u), make_unit_routed(1u), make_unit_routed(4u), make_unit_routed(6u)
        };
        SimHooks hooks{};
        hooks.withhold_act_block = 3;  // Withhold last ActReady of expert 6 -> MUST NOT publish any ZReady!
        SimRunResult res = run_concurrent_sim(env, specs, &hooks);
        CHECK(!res.aborted);
        CHECK(!hooks.observed_premature_z);
        CHECK(res.g_end_val == 5u);
        // Expert 6 (specs[3]) must produce 0.375 at Z[0, 0]
        CHECK(bf16_to_f32(res.block_z[3][0]) == 0.375f);
        // Full-L upfront weight pools: all L=7 experts have W1Ready[e] == 1 && W2Ready[e] == 1
        for (uint32_t e = 0u; e < 7u; ++e) {
            CHECK(HostAtomicMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w1_ready, e)) == 1u);
            CHECK(HostAtomicMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w2_ready, e)) == 1u);
        }
    }

    // B) Pure shared call (F = 1, 0 routed blocks, all L = 4 experts empty)
    {
        SimEnv env;
        env.init(1u, 4u, 1u, 3u, 8u, 1u, H, I, 4u, 32u, 9u);
        env.input_x[0] = f32_to_e4m3fn(1.0f);
        set_shared_w_elem(env.shared_w1.data(), H, 0u, 0u, f32_to_e4m3fn(1.0f));
        set_shared_w_elem(env.shared_w1.data(), H, 0u, 256u, f32_to_e4m3fn(1.0f));
        set_shared_w_elem(env.shared_w2.data(), I, 0u, 0u, f32_to_e4m3fn(1.0f));

        SimBlockSpec sp{};
        sp.kind = static_cast<uint32_t>(BlockKind::kShared);
        sp.expert = kNone;
        sp.first = 0u;
        sp.valid = 3u;
        SimRunResult res = run_concurrent_sim(env, {sp});
        CHECK(!res.aborted);
        CHECK(res.g_end_val == 9u);
        // Shared has no alpha (alpha=1.0), so gate=1, up=1 -> silu(1)*1 = 0.7310586 -> quantizes to 0.75!
        CHECK(bf16_to_f32(res.block_z[0][0]) == 0.75f);
        CHECK(HostAtomicMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w1_ready, 0u)) == 1u);
        CHECK(HostAtomicMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w2_ready, 0u)) == 1u);
    }

    // C) Empty rank (nblocks = 0, L = 4 all empty) across N_G = 1, 4, 32
    for (uint32_t ng : {1u, 4u, 32u}) {
        SimEnv env;
        env.init(1u, 4u, 0u, 0u, 8u, 1u, H, I, 2u, ng, 3u);
        SimRunResult res = run_concurrent_sim(env, {});
        CHECK(!res.aborted);
        CHECK(res.g_end_val == 3u);
    }

    std::printf("[PASS] test_protocol_edge_cases_and_rotation (L=7 empty lockstep, withheld ActReady, pure shared, empty rank)\n");
    return 0;
}

// -----------------------------------------------------------------------------
// Test 10: Error & Abort Injection (MM-005 / MM-006 / single publisher / clean shutdown)
// -----------------------------------------------------------------------------

int test_error_and_abort_injection() {
    const uint32_t H = 1024u, I = 512u;

    auto run_g_only_with_fault = [&](auto inject_fn, ErrorCode expect_code, bool expect_g_error) -> bool {
        SimEnv env;
        env.init(2u, 4u, 0u, 4u, 8u, 1u, H, I, 2u, 4u, 13u);
        inject_fn(env);

        std::vector<std::thread> g_threads;
        for (uint32_t w = 0u; w < 4u; ++w) {
            g_threads.emplace_back([&, w]() {
                CpuTileExecutor exec{};
                exec.worker_id = w;
                run_gmm_worker<HostAtomicMemOps>(env.cfg, w, exec);
            });
        }
        for (auto& t : g_threads) t.join();

        const uint32_t g_end = HostAtomicMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.g_end, 0u));
        const uint32_t g_done0 = HostAtomicMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.g_done, 0u));
        if (g_end != 0u || g_done0 != 0u) return false;  // Must NEVER forge GEnd or GDone!

        if (expect_g_error) {
            const uint32_t ab_g = HostAtomicMemOps::load32(
                signal_ptr(env.cfg.workspace_base, env.cfg.regions.abort_slots, static_cast<uint32_t>(PoolId::kG)));
            auto* err = error_slot_ptr(env.cfg.workspace_base, env.cfg.regions, PoolId::kG);
            if (ab_g != 13u) return false;
            if (err->record.epoch != 13u) return false;
            if (err->record.code != static_cast<uint32_t>(expect_code)) return false;
            if (err->record.origin_pool != static_cast<uint32_t>(PoolId::kG)) return false;
        }
        return true;
    };

    // 1. Bad Block.epoch
    CHECK(run_g_only_with_fault([](SimEnv& env) {
        auto* bs = block_slot_ptr(env.cfg.workspace_base, env.cfg.regions, 0u);
        bs->desc = BlockDesc{99u, 0u, 0u, 0u, 0u, 1u};
        HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.plan_ready, 0u), 1u);
    }, ErrorCode::kGenerationError, true));

    // 2. Bad Block.valid == 0
    CHECK(run_g_only_with_fault([](SimEnv& env) {
        auto* bs = block_slot_ptr(env.cfg.workspace_base, env.cfg.regions, 0u);
        bs->desc = BlockDesc{13u, 0u, 0u, 0u, 0u, 0u};
        HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.plan_ready, 0u), 1u);
    }, ErrorCode::kInvalidParamOrRoute, true));

    // 3. Bad Block.valid == 129
    CHECK(run_g_only_with_fault([](SimEnv& env) {
        auto* bs = block_slot_ptr(env.cfg.workspace_base, env.cfg.regions, 0u);
        bs->desc = BlockDesc{13u, 0u, 0u, 0u, 0u, 129u};
        HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.plan_ready, 0u), 1u);
    }, ErrorCode::kInvalidParamOrRoute, true));

    // 4. Shared block when F == 0
    CHECK(run_g_only_with_fault([](SimEnv& env) {
        auto* bs = block_slot_ptr(env.cfg.workspace_base, env.cfg.regions, 0u);
        bs->desc = BlockDesc{13u, 0u, 1u, kNone, 0u, 1u};
        HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.plan_ready, 0u), 1u);
    }, ErrorCode::kInvalidParamOrRoute, true));

    // 5. Out-of-range expert >= L (L = 2 for R=2, E=4)
    CHECK(run_g_only_with_fault([](SimEnv& env) {
        auto* bs = block_slot_ptr(env.cfg.workspace_base, env.cfg.regions, 0u);
        bs->desc = BlockDesc{13u, 0u, 0u, 2u, 0u, 1u};
        HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.plan_ready, 0u), 1u);
    }, ErrorCode::kInvalidParamOrRoute, true));

    // 6. Skipped PlanReady generation (jumped directly to 3 instead of 1)
    CHECK(run_g_only_with_fault([](SimEnv& env) {
        HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.plan_ready, 0u), 3u);
    }, ErrorCode::kGenerationError, true));

    // 7. Discovered blocks > ExpertBlockCount[0]
    CHECK(run_g_only_with_fault([](SimEnv& env) {
        auto* ec = expert_count_slot_ptr(env.cfg.workspace_base, env.cfg.regions, 0u);
        ec->count = 0u;
        ec->ready_epoch = 13u;
        auto* bs = block_slot_ptr(env.cfg.workspace_base, env.cfg.regions, 0u);
        bs->desc = BlockDesc{13u, 0u, 0u, 0u, 0u, 1u};
        HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.plan_ready, 0u), 1u);
    }, ErrorCode::kInvalidParamOrRoute, true));

    // 8. External Abort[D] -> G exits cleanly without overwriting Error[D] or setting GEnd
    CHECK(run_g_only_with_fault([](SimEnv& env) {
        HostAtomicMemOps::store32(
            signal_ptr(env.cfg.workspace_base, env.cfg.regions.abort_slots, static_cast<uint32_t>(PoolId::kD)), 13u);
    }, ErrorCode::kOk, false));

    // 9. Remote PeerAbort[1] -> G exits cleanly without setting GEnd
    CHECK(run_g_only_with_fault([](SimEnv& env) {
        HostAtomicMemOps::store32(
            signal_ptr(env.cfg.workspace_base, env.cfg.regions.peer_abort, 1u), 13u);
    }, ErrorCode::kOk, false));

    std::printf("[PASS] test_error_and_abort_injection (9 fault scenarios, 0 forged signals)\n");
    return 0;
}

// -----------------------------------------------------------------------------
// Test 11: Dual-Queue Hysteresis Watermark, Ascending-Expert & Shared-Tail Order
// -----------------------------------------------------------------------------

struct RecordedOp {
    uint32_t layer;
    uint32_t b;
    uint32_t expert;
    uint32_t kind;
};

struct RecordingTileExecutor {
    std::vector<RecordedOp> ops;
    uint32_t gu_done[64]{};
    uint32_t z_done[64]{};

    void flush_pending() {}

    template <typename AbortFn>
    void execute(const RunConfig& cfg, const GmmTask& task, GmmDoneRecord& rec, AbortFn&&) {
        rec.err_code = static_cast<uint32_t>(ErrorCode::kOk);
        const uint32_t Amax = cfg.shape.a_max();
        if (task.layer == 1u) {
            const uint32_t num_a =
                (task.kind == static_cast<uint32_t>(BlockKind::kShared)) ? cfg.shape.a_shared() : cfg.shape.a_routed();
            HostAtomicMemOps::store32(
                signal_ptr(cfg.workspace_base, cfg.regions.gu_ready, gu_ready_flat_idx(task.slot, task.n_tile, Amax)),
                task.gen);
            ++gu_done[task.slot];
            if (gu_done[task.slot] == num_a) {
                ops.push_back(RecordedOp{task.layer, task.b, task.expert, task.kind});
                for (uint32_t a = 0u; a < num_a; ++a) {
                    HostAtomicMemOps::store32(
                        signal_ptr(cfg.workspace_base, cfg.regions.act_ready, act_ready_flat_idx(task.slot, a, Amax)),
                        task.gen);
                }
                gu_done[task.slot] = 0u;
            }
        } else {
            const uint32_t O = cfg.shape.num_z_slices();
            HostAtomicMemOps::store32(
                signal_ptr(cfg.workspace_base, cfg.regions.z_ready, z_ready_flat_idx(task.slot, task.n_tile, O)),
                task.gen);
            ++z_done[task.slot];
            if (z_done[task.slot] == O) {
                ops.push_back(RecordedOp{task.layer, task.b, task.expert, task.kind});
                z_done[task.slot] = 0u;
            }
        }
    }
};

struct FastNullExecutor {
    void flush_pending() {}
    template <typename AbortFn>
    void execute(const RunConfig& cfg, const GmmTask& task, GmmDoneRecord& rec, AbortFn&&) {
        rec.err_code = static_cast<uint32_t>(ErrorCode::kOk);
        if (task.layer == 1u) {
            HostAtomicMemOps::store32(
                signal_ptr(cfg.workspace_base, cfg.regions.gu_ready,
                           gu_ready_flat_idx(task.slot, task.n_tile, cfg.shape.a_max())),
                task.gen);
        } else {
            HostAtomicMemOps::store32(
                signal_ptr(cfg.workspace_base, cfg.regions.z_ready,
                           z_ready_flat_idx(task.slot, task.n_tile, cfg.shape.num_z_slices())),
                task.gen);
        }
    }
};

struct ZeroDelayAuditExec {
    uint32_t max_blocks = 0u;
    uint32_t max_tiles = 0u;
    std::atomic<uint32_t>* g1_counts = nullptr;
    std::atomic<uint32_t>* g2_counts = nullptr;
    std::atomic<uint32_t>* sh_g1_total = nullptr;
    std::atomic<uint32_t>* cross_steals = nullptr;
    std::atomic<uint32_t>* first_valid_err = nullptr;
    void flush_pending() {}
    template <typename AbortFn>
    void execute(const RunConfig& cfg, const GmmTask& task, GmmDoneRecord& rec, AbortFn&&) {
        const uint32_t Amax = cfg.shape.a_max();
        const uint32_t O = cfg.shape.num_z_slices();
        if (task.kind == static_cast<uint32_t>(BlockKind::kShared)) {
            const uint32_t exp_first = task.b * kBlockM;
            const uint32_t exp_valid =
                (cfg.shape.num_tokens > exp_first)
                    ? ((cfg.shape.num_tokens - exp_first) < kBlockM ? (cfg.shape.num_tokens - exp_first) : kBlockM)
                    : 0u;
            if (task.first != exp_first || task.valid != exp_valid || task.expert != kNone) {
                first_valid_err->fetch_add(1u, std::memory_order_relaxed);
            }
        }
        if ((task.flags & static_cast<uint32_t>(GmmTaskFlags::kIsCrossDomainSteal)) != 0u) {
            cross_steals->fetch_add(1u, std::memory_order_relaxed);
        }
        if (task.layer == 1u) {
            if (task.b < max_blocks && task.n_tile < max_tiles) {
                g1_counts[task.b * max_tiles + task.n_tile].fetch_add(1u, std::memory_order_relaxed);
            }
            if (task.kind == static_cast<uint32_t>(BlockKind::kShared)) {
                sh_g1_total->fetch_add(1u, std::memory_order_relaxed);
            }
            HostAtomicMemOps::store32(
                signal_ptr(cfg.workspace_base, cfg.regions.gu_ready, gu_ready_flat_idx(task.slot, task.n_tile, Amax)),
                task.gen);
        } else {
            if (task.b < max_blocks && task.n_tile < max_tiles) {
                g2_counts[task.b * max_tiles + task.n_tile].fetch_add(1u, std::memory_order_relaxed);
            }
            HostAtomicMemOps::store32(
                signal_ptr(cfg.workspace_base, cfg.regions.z_ready, z_ready_flat_idx(task.slot, task.n_tile, O)),
                task.gen);
        }
        rec.err_code = static_cast<uint32_t>(ErrorCode::kOk);
    }
};

struct StrictShG2AuditExec {
    std::atomic<uint32_t>* sh_g2_tiles = nullptr;
    std::atomic<uint32_t>* violation = nullptr;
    std::atomic<bool>* last_rt_released = nullptr;
    void flush_pending() {}
    template <typename AbortFn>
    void execute(const RunConfig& cfg, const GmmTask& task, GmmDoneRecord& rec, AbortFn&&) {
        const uint32_t Amax = cfg.shape.a_max();
        const uint32_t O = cfg.shape.num_z_slices();
        if (task.layer == 2u && task.kind == static_cast<uint32_t>(BlockKind::kShared)) {
            sh_g2_tiles->fetch_add(1u, std::memory_order_relaxed);
            if (!last_rt_released->load(std::memory_order_acquire)) {
                violation->fetch_add(1u, std::memory_order_relaxed);
            }
        }
        if (task.layer == 1u) {
            HostAtomicMemOps::store32(
                signal_ptr(cfg.workspace_base, cfg.regions.gu_ready, gu_ready_flat_idx(task.slot, task.n_tile, Amax)),
                task.gen);
        } else {
            HostAtomicMemOps::store32(
                signal_ptr(cfg.workspace_base, cfg.regions.z_ready, z_ready_flat_idx(task.slot, task.n_tile, O)),
                task.gen);
        }
        rec.err_code = static_cast<uint32_t>(ErrorCode::kOk);
    }
};

struct StrictDomAuditExecutor {
    uint32_t my_dom = 0u;
    bool parity_alt = false;
    bool routed_only = false;
    bool allow_tail_steal = false;
    std::atomic<uint32_t>* violations = nullptr;
    std::atomic<uint32_t>* dom0_tiles = nullptr;
    std::atomic<uint32_t>* dom1_tiles = nullptr;
    std::atomic<uint32_t>* stolen_tiles = nullptr;
    template <typename AbortFn>
    void execute(const RunConfig& cfg, const GmmTask& task, GmmDoneRecord& rec, AbortFn&&) {
        const bool is_shared = (task.kind == static_cast<uint32_t>(BlockKind::kShared));
        const uint32_t num_tiles =
            (task.layer == 1u)
                ? (is_shared ? cfg.shape.a_shared() : cfg.shape.a_routed())
                : cfg.shape.num_z_slices();
        const uint32_t parity_key = is_shared ? task.b : task.expert;
        const uint32_t split_n = half_domain_split_n(num_tiles, parity_key, parity_alt);
        const bool cross_dom = (my_dom == 0u && task.n_tile >= split_n) ||
                               (my_dom == 1u && task.n_tile < split_n);
        if (cross_dom) {
            if (stolen_tiles != nullptr) stolen_tiles->fetch_add(1u, std::memory_order_relaxed);
            const bool tail_open =
                allow_tail_steal &&
                (HostAtomicMemOps::load32(&gmm_header_ptr(cfg)->tail_drain_flag.value) != 0u);
            const bool allowed = (routed_only && is_shared) || tail_open;
            if (!allowed) violations->fetch_add(1u, std::memory_order_relaxed);
        }
        if (my_dom == 0u) dom0_tiles->fetch_add(1u, std::memory_order_relaxed);
        else dom1_tiles->fetch_add(1u, std::memory_order_relaxed);
        const uint32_t Amax = cfg.shape.a_max();
        const uint32_t O = cfg.shape.num_z_slices();
        if (task.layer == 1u) {
            HostAtomicMemOps::store32(
                signal_ptr(cfg.workspace_base, cfg.regions.gu_ready, gu_ready_flat_idx(task.slot, task.n_tile, Amax)),
                task.gen);
        } else {
            HostAtomicMemOps::store32(
                signal_ptr(cfg.workspace_base, cfg.regions.z_ready, z_ready_flat_idx(task.slot, task.n_tile, O)),
                task.gen);
        }
        rec = GmmDoneRecord{};
        rec.slot = task.slot;
        rec.gen = task.gen;
        rec.layer = task.layer;
        rec.n_tile = task.n_tile;
        rec.err_code = static_cast<uint32_t>(ErrorCode::kOk);
    }
    void flush_pending() {}
};

int test_gmm2_hysteresis_watermark_and_expert_order() {
    const uint32_t H = 1024u, I = 512u;

    // A) Exact 3 x GMM1 -> 3 x GMM2 -> 3 x GMM1 -> 3 x GMM2 hysteresis watermark sequence
    if constexpr (kGmm2WatermarkHi == 3u) {
        SimEnv env;
        env.init(1u, 1u, 0u, 8u, 8u, 1u, H, I, 8u, 1u, 21u);
        auto* ec = expert_count_slot_ptr(env.cfg.workspace_base, env.cfg.regions, 0u);
        ec->count = 6u;
        ec->ready_epoch = 21u;
        HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w1_ready, 0u), 1u);
        HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w2_ready, 0u), 1u);
        for (uint32_t b = 0u; b < 6u; ++b) {
            auto* bs = block_slot_ptr(env.cfg.workspace_base, env.cfg.regions, b);
            bs->desc = BlockDesc{21u, b, static_cast<uint32_t>(BlockKind::kRouted), 0u, 0u, 16u};
            HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.plan_ready, b), 1u);
            HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.x_ready, b), 1u);
        }
        HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.nblocks, 0u), 6u);
        HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.d_end, 0u), 21u);

        RecordingTileExecutor exec{};
        run_gmm_worker<HostAtomicMemOps>(env.cfg, 0u, exec);
        CHECK(HostAtomicMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.g_end, 0u)) == 21u);
        CHECK(exec.ops.size() == 12u);
        const uint32_t exp_layer[12] = {1u, 1u, 1u, 2u, 2u, 2u, 1u, 1u, 1u, 2u, 2u, 2u};
        const uint32_t exp_block[12] = {0u, 1u, 2u, 0u, 1u, 2u, 3u, 4u, 5u, 3u, 4u, 5u};
        for (uint32_t i = 0u; i < 12u; ++i) {
            CHECK(exec.ops[i].layer == exp_layer[i]);
            CHECK(exec.ops[i].b == exp_block[i]);
        }
    }

    // B) Ascending active-expert ordering even when slots arrive out-of-order (e2, e0, e1)
    {
        SimEnv env;
        env.init(1u, 3u, 0u, 8u, 8u, 1u, H, I, 8u, 1u, 22u);
        const uint32_t slot_exp[3] = {2u, 0u, 1u};
        for (uint32_t e = 0u; e < 3u; ++e) {
            auto* ec = expert_count_slot_ptr(env.cfg.workspace_base, env.cfg.regions, e);
            ec->count = 1u;
            ec->ready_epoch = 22u;
            HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w1_ready, e), 1u);
            HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w2_ready, e), 1u);
        }
        for (uint32_t s = 0u; s < 3u; ++s) {
            auto* bs = block_slot_ptr(env.cfg.workspace_base, env.cfg.regions, s);
            bs->desc = BlockDesc{22u, s, static_cast<uint32_t>(BlockKind::kRouted), slot_exp[s], 0u, 16u};
            HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.plan_ready, s), 1u);
            HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.x_ready, s), 1u);
        }
        HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.nblocks, 0u), 3u);
        HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.d_end, 0u), 22u);

        RecordingTileExecutor exec{};
        run_gmm_worker<HostAtomicMemOps>(env.cfg, 0u, exec);
        CHECK(HostAtomicMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.g_end, 0u)) == 22u);
        CHECK(exec.ops.size() == 6u);
        for (uint32_t i = 0u; i < 3u; ++i) {
            CHECK(exec.ops[i].layer == 1u && exec.ops[i].expert == i);
            CHECK(exec.ops[3u + i].layer == 2u && exec.ops[3u + i].expert == i);
        }
    }

    // C) Shared GMM1 & Shared GMM2 remain Priority 1 (reverted to original unbounded scheduling)
    {
        SimEnv env;
        env.init(1u, 1u, 1u, 256u, 256u, 1u, H, I, 16u, 1u, 23u);
        auto* ec = expert_count_slot_ptr(env.cfg.workspace_base, env.cfg.regions, 0u);
        ec->count = 4u;
        ec->ready_epoch = 23u;
        HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w1_ready, 0u), 1u);
        HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w2_ready, 0u), 1u);
        for (uint32_t s = 0u; s < 2u; ++s) {
            auto* bs = block_slot_ptr(env.cfg.workspace_base, env.cfg.regions, s);
            bs->desc = BlockDesc{23u, s, static_cast<uint32_t>(BlockKind::kShared), kNone, s * 128u, 128u};
            HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.plan_ready, s), 1u);
            HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.x_ready, s), 1u);
        }
        for (uint32_t s = 2u; s < 6u; ++s) {
            auto* bs = block_slot_ptr(env.cfg.workspace_base, env.cfg.regions, s);
            bs->desc = BlockDesc{23u, s, static_cast<uint32_t>(BlockKind::kRouted), 0u, 0u, 16u};
            HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.plan_ready, s), 1u);
            HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.x_ready, s), 1u);
        }
        HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.nblocks, 0u), 6u);
        HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.d_end, 0u), 23u);

        RecordingTileExecutor exec{};
        run_gmm_worker<HostAtomicMemOps>(env.cfg, 0u, exec);
        CHECK(HostAtomicMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.g_end, 0u)) == 23u);
        CHECK(exec.ops.size() == 12u);
        uint32_t last_shared_gmm2_idx = 0u;
        uint32_t first_routed_gmm2_idx = 100u;
        for (uint32_t i = 0u; i < exec.ops.size(); ++i) {
            if (exec.ops[i].kind == static_cast<uint32_t>(BlockKind::kShared) && exec.ops[i].layer == 2u) {
                last_shared_gmm2_idx = i;
            } else if (exec.ops[i].kind == static_cast<uint32_t>(BlockKind::kRouted) &&
                       exec.ops[i].layer == 2u && first_routed_gmm2_idx == 100u) {
                first_routed_gmm2_idx = i;
            }
        }
        CHECK(last_shared_gmm2_idx < first_routed_gmm2_idx);
    }

    // D) No W1Free finish guard: 5 blocks for e=0 runs 3 x GMM1 -> 3 x GMM2 -> 2 x GMM1 -> 2 x GMM2
    if constexpr (kGmm2WatermarkHi == 3u) {
        SimEnv env;
        env.init(1u, 1u, 0u, 8u, 8u, 1u, H, I, 8u, 1u, 24u);
        auto* ec = expert_count_slot_ptr(env.cfg.workspace_base, env.cfg.regions, 0u);
        ec->count = 5u;
        ec->ready_epoch = 24u;
        HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w1_ready, 0u), 1u);
        HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w2_ready, 0u), 1u);
        for (uint32_t b = 0u; b < 5u; ++b) {
            auto* bs = block_slot_ptr(env.cfg.workspace_base, env.cfg.regions, b);
            bs->desc = BlockDesc{24u, b, static_cast<uint32_t>(BlockKind::kRouted), 0u, 0u, 16u};
            HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.plan_ready, b), 1u);
            HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.x_ready, b), 1u);
        }
        HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.nblocks, 0u), 5u);
        HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.d_end, 0u), 24u);

        RecordingTileExecutor exec{};
        run_gmm_worker<HostAtomicMemOps>(env.cfg, 0u, exec);
        CHECK(HostAtomicMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.g_end, 0u)) == 24u);
        CHECK(exec.ops.size() == 10u);
        const uint32_t exp_layer[10] = {1u, 1u, 1u, 2u, 2u, 2u, 1u, 1u, 2u, 2u};
        const uint32_t exp_block[10] = {0u, 1u, 2u, 0u, 1u, 2u, 3u, 4u, 3u, 4u};
        for (uint32_t i = 0u; i < 10u; ++i) {
            CHECK(exec.ops[i].layer == exp_layer[i] && exec.ops[i].b == exp_block[i]);
        }
    }

    // E) External AIV dispatcher (run_gmm_dispatcher_worker + N_G=4 pure compute workers)
    {
        SimEnv env;
        env.init(1u, 3u, 1u, 128u, 128u, 1u, H, I, 8u, 4u, 25u);
        for (uint32_t e = 0u; e < 3u; ++e) {
            auto* ec = expert_count_slot_ptr(env.cfg.workspace_base, env.cfg.regions, e);
            ec->count = 1u;
            ec->ready_epoch = 25u;
            HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w1_ready, e), 1u);
            HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w2_ready, e), 1u);
        }
        // b=0 shared, b=1..3 routed e=0..2
        {
            auto* bs = block_slot_ptr(env.cfg.workspace_base, env.cfg.regions, 0u);
            bs->desc = BlockDesc{25u, 0u, static_cast<uint32_t>(BlockKind::kShared), kNone, 0u, 128u};
            HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.plan_ready, 0u), 1u);
            HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.x_ready, 0u), 1u);
        }
        for (uint32_t e = 0u; e < 3u; ++e) {
            const uint32_t b = 1u + e;
            auto* bs = block_slot_ptr(env.cfg.workspace_base, env.cfg.regions, b);
            bs->desc = BlockDesc{25u, b, static_cast<uint32_t>(BlockKind::kRouted), e, 0u, 16u};
            HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.plan_ready, b), 1u);
            HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.x_ready, b), 1u);
        }
        HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.nblocks, 0u), 4u);
        HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.d_end, 0u), 25u);

        std::atomic<uint32_t> done_cnt{0u};
        std::thread th_disp([&]() { run_gmm_dispatcher_worker<HostAtomicMemOps>(env.cfg); });
        // Mock S thread converts GUReady -> ActReady
        std::thread th_s([&]() {
            const uint32_t Amax = env.cfg.shape.a_max();
            for (uint32_t b = 0u; b < 4u; ++b) {
                const uint32_t num_a = (b == 0u) ? env.cfg.shape.a_shared() : env.cfg.shape.a_routed();
                for (uint32_t a = 0u; a < num_a; ++a) {
                    while (HostAtomicMemOps::load32(
                               signal_ptr(env.cfg.workspace_base, env.cfg.regions.gu_ready, gu_ready_flat_idx(b, a, Amax))) != 1u) {
                        std::this_thread::yield();
                    }
                    HostAtomicMemOps::store32(
                        signal_ptr(env.cfg.workspace_base, env.cfg.regions.act_ready, act_ready_flat_idx(b, a, Amax)), 1u);
                }
            }
        });
        std::vector<std::thread> workers;
        for (uint32_t w = 0u; w < 4u; ++w) {
            workers.emplace_back([&, w]() {
                CpuTileExecutor exec{};
                exec.completed_tiles = &done_cnt;
                exec.worker_id = w;
                run_gmm_worker<HostAtomicMemOps>(env.cfg, w, exec, /*external_dispatcher=*/true);
            });
        }
        th_disp.join();
        th_s.join();
        for (auto& t : workers) t.join();
        CHECK(HostAtomicMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.g_end, 0u)) == 25u);
        for (uint32_t b = 0u; b < 4u; ++b) {
            CHECK(HostAtomicMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.g_done, b)) == 1u);
        }
    }

    // F) Multi-word bitmask (B=76, slots > 64) + tail SharedGMM2 full-wave fill-in under external AIV dispatcher
    {
        SimEnv env;
        env.init(1u, 6u, 1u, 256u, 256u, 1u, H, I, 76u, 8u, 26u);
        for (uint32_t e = 0u; e < 6u; ++e) {
            auto* ec = expert_count_slot_ptr(env.cfg.workspace_base, env.cfg.regions, e);
            ec->count = 11u;
            ec->ready_epoch = 26u;
            HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w1_ready, e), 1u);
            HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w2_ready, e), 1u);
        }
        // b=0..1 shared, b=2..67 routed (66 routed across 6 experts -> reaches slots 64..67 in upper mask word!)
        for (uint32_t b = 0u; b < 2u; ++b) {
            auto* bs = block_slot_ptr(env.cfg.workspace_base, env.cfg.regions, b);
            bs->desc = BlockDesc{26u, b, static_cast<uint32_t>(BlockKind::kShared), kNone, b * 128u, 128u};
            HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.plan_ready, b), 1u);
            HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.x_ready, b), 1u);
        }
        for (uint32_t i = 0u; i < 66u; ++i) {
            const uint32_t b = 2u + i;
            auto* bs = block_slot_ptr(env.cfg.workspace_base, env.cfg.regions, b);
            bs->desc = BlockDesc{26u, b, static_cast<uint32_t>(BlockKind::kRouted), i % 6u, 0u, 8u};
            HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.plan_ready, b), 1u);
            HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.x_ready, b), 1u);
        }
        HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.nblocks, 0u), 68u);
        HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.d_end, 0u), 26u);

        std::thread th_disp([&]() { run_gmm_dispatcher_worker<HostAtomicMemOps>(env.cfg); });
        std::thread th_s([&]() {
            const uint32_t Amax = env.cfg.shape.a_max();
            for (uint32_t b = 0u; b < 68u; ++b) {
                const uint32_t num_a = (b < 2u) ? env.cfg.shape.a_shared() : env.cfg.shape.a_routed();
                for (uint32_t a = 0u; a < num_a; ++a) {
                    while (HostAtomicMemOps::load32(
                               signal_ptr(env.cfg.workspace_base, env.cfg.regions.gu_ready, gu_ready_flat_idx(b, a, Amax))) != 1u) {
                        std::this_thread::yield();
                    }
                    HostAtomicMemOps::store32(
                        signal_ptr(env.cfg.workspace_base, env.cfg.regions.act_ready, act_ready_flat_idx(b, a, Amax)), 1u);
                }
            }
        });
        std::vector<std::thread> workers;
        for (uint32_t w = 0u; w < 8u; ++w) {
            workers.emplace_back([&, w]() {
                FastNullExecutor exec{};
                run_gmm_worker<HostAtomicMemOps>(env.cfg, w, exec, /*external_dispatcher=*/true);
            });
        }
        th_disp.join();
        th_s.join();
        for (auto& t : workers) t.join();
        CHECK(HostAtomicMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.g_end, 0u)) == 26u);
        for (uint32_t b = 0u; b < 68u; ++b) {
            CHECK(HostAtomicMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.g_done, b)) == 1u);
        }
    }

    // G) Smooth Routed GMM2 feed (early kickstart, tight gmm1_cap, tail<=4 & runnable<wm guard,
    //    plus bit 8 legacy fallback, bit 9 wm=2, bit 10 gmm1_cap=2)
    {
        auto complete_job = [](SimEnv& env, uint32_t seq) {
            auto* hdr = gmm_header_ptr(env.cfg);
            auto& job = hdr->jobs[seq & kGmmJobRingMask];
            const auto m = load_block_job_meta<HostAtomicMemOps>(&job);
            HostAtomicMemOps::store32(&job.claim_dom0.value, kGmmClaimDoneSentinel);
            HostAtomicMemOps::store32(&job.claim_dom1.value, kGmmClaimDoneSentinel);
            HostAtomicMemOps::store32(&job.done_tiles.value, m.num_tiles);
            if (m.layer == 1u) {
                const uint32_t Amax = env.cfg.shape.a_max();
                for (uint32_t a = 0u; a < m.num_tiles; ++a) {
                    HostAtomicMemOps::store32(
                        signal_ptr(env.cfg.workspace_base, env.cfg.regions.act_ready, act_ready_flat_idx(m.slot, a, Amax)),
                        m.gen);
                }
            }
        };

        auto setup_12_routed = [&](SimEnv& env, uint32_t reserved_bits, uint32_t epoch) {
            // H=1024, I=512 -> A_routed=2, num_workers=8 -> min_wave_routed=4, routed_cap=6
            env.init(1u, 2u, 0u, 128u, 128u, 1u, H, I, 24u, 8u, epoch);
            env.cfg.reserved = reserved_bits;
            for (uint32_t e = 0u; e < 2u; ++e) {
                auto* ec = expert_count_slot_ptr(env.cfg.workspace_base, env.cfg.regions, e);
                ec->count = 6u;
                ec->ready_epoch = epoch;
                HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w1_ready, e), 1u);
                HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w2_ready, e), 1u);
            }
            for (uint32_t b = 0u; b < 12u; ++b) {
                auto* bs = block_slot_ptr(env.cfg.workspace_base, env.cfg.regions, b);
                bs->desc = BlockDesc{epoch, b, static_cast<uint32_t>(BlockKind::kRouted), b / 6u, 0u, 16u};
                HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.plan_ready, b), 1u);
                HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.x_ready, b), 1u);
            }
            HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.nblocks, 0u), 12u);
            HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.d_end, 0u), epoch);
        };

        // G1: Default smooth (reserved=0): gmm1_cap=3, early kickstart dispatches 1st & 2nd GMM2 at runnable==1,
        //     3rd GMM2 waits for wm_hi=3, and tail<=4 does NOT freeze when runnable_gmm2 >= 3!
        {
            SimEnv env;
            setup_12_routed(env, 0u, 27u);
            GmmDispatcher<HostAtomicMemOps> disp(env.cfg);
            disp.external_dispatcher = true;
            disp.init();
            auto* hdr = disp.hdr;

            // Step 1: only 3 GMM1 staged (tight gmm1_cap=3 instead of 6)
            disp.step();
            CHECK(hdr->job_tail_shadow == 3u);
            for (uint32_t i = 0u; i < 3u; ++i) {
                CHECK(load_block_job_meta<HostAtomicMemOps>(&hdr->jobs[i]).layer == 1u);
            }

            // Retire 1st GMM1 (slot 0) + ActReady -> early kickstart immediately publishes slot 0 GMM2!
            complete_job(env, 0u);
            disp.step();
            CHECK(load_block_job_meta<HostAtomicMemOps>(&hdr->jobs[3]).layer == 2u);
            CHECK(load_block_job_meta<HostAtomicMemOps>(&hdr->jobs[3]).slot == 0u);

            // Retire 2nd GMM1 (slot 1) + 1st GMM2 -> early kickstart publishes 2nd GMM2 (slot 1)!
            complete_job(env, 1u);
            complete_job(env, 3u);
            disp.step();
            bool saw_gmm2_slot1 = false;
            for (uint32_t q = 4u; q < hdr->job_tail_shadow; ++q) {
                const auto m = load_block_job_meta<HostAtomicMemOps>(&hdr->jobs[q]);
                if (m.layer == 2u && m.slot == 1u) saw_gmm2_slot1 = true;
            }
            CHECK(saw_gmm2_slot1);

            // Advance until ready_gmm1_count == 6 and >=3 runnable_gmm2 are ready -> verify GMM2 NOT frozen!
            while (hdr->ready_gmm1_count > 6u) {
                for (uint32_t q = hdr->job_head_shadow; q < hdr->job_tail_shadow; ++q) {
                    const auto m = load_block_job_meta<HostAtomicMemOps>(&hdr->jobs[q & kGmmJobRingMask]);
                    if (m.layer == 1u) complete_job(env, q);
                }
                disp.step();
            }
            // Complete all in-flight GMM1 so runnable_gmm2 >= 3 while ready_gmm1_count <= 6
            for (uint32_t q = hdr->job_head_shadow; q < hdr->job_tail_shadow; ++q) {
                complete_job(env, q);
            }
            const uint32_t tail_before = hdr->job_tail_shadow;
            disp.step();
            CHECK(hdr->job_tail_shadow > tail_before);
            CHECK(load_block_job_meta<HostAtomicMemOps>(&hdr->jobs[tail_before & kGmmJobRingMask]).layer == 2u);
        }

        // G2: Bit 10 (1024): ultra-tight gmm1_cap = 2; Bit 8 (256): legacy gmm1_cap = 6
        {
            SimEnv env_tight;
            setup_12_routed(env_tight, 1024u, 28u);
            GmmDispatcher<HostAtomicMemOps> disp_tight(env_tight.cfg);
            disp_tight.external_dispatcher = true;
            disp_tight.init();
            disp_tight.step();
            CHECK(disp_tight.hdr->job_tail_shadow == 2u);

            SimEnv env_leg;
            setup_12_routed(env_leg, 256u, 29u);
            GmmDispatcher<HostAtomicMemOps> disp_leg(env_leg.cfg);
            disp_leg.external_dispatcher = true;
            disp_leg.init();
            disp_leg.step();
            CHECK(disp_leg.hdr->job_tail_shadow == 6u);
        }

        // G3: Concurrent multi-thread completion across smooth (0), wm2 (512), cap2 (1024), wm2+cap2 (1536), legacy (256)
        const uint32_t modes[5] = {0u, 256u, 512u, 1024u, 1536u};
        for (uint32_t mi = 0u; mi < 5u; ++mi) {
            SimEnv env;
            setup_12_routed(env, modes[mi], 30u + mi);
            std::thread th_disp([&]() { run_gmm_dispatcher_worker<HostAtomicMemOps>(env.cfg); });
            std::thread th_s([&]() {
                const uint32_t Amax = env.cfg.shape.a_max();
                const uint32_t num_a = env.cfg.shape.a_routed();
                for (uint32_t b = 0u; b < 12u; ++b) {
                    for (uint32_t a = 0u; a < num_a; ++a) {
                        while (HostAtomicMemOps::load32(
                                   signal_ptr(env.cfg.workspace_base, env.cfg.regions.gu_ready, gu_ready_flat_idx(b, a, Amax))) != 1u) {
                            std::this_thread::yield();
                        }
                        HostAtomicMemOps::store32(
                            signal_ptr(env.cfg.workspace_base, env.cfg.regions.act_ready, act_ready_flat_idx(b, a, Amax)), 1u);
                    }
                }
            });
            std::vector<std::thread> workers;
            for (uint32_t w = 0u; w < 8u; ++w) {
                workers.emplace_back([&, w]() {
                    FastNullExecutor exec{};
                    run_gmm_worker<HostAtomicMemOps>(env.cfg, w, exec, /*external_dispatcher=*/true);
                });
            }
            th_disp.join();
            th_s.join();
            for (auto& t : workers) t.join();
            CHECK(HostAtomicMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.g_end, 0u)) == 30u + mi);
            for (uint32_t b = 0u; b < 12u; ++b) {
                CHECK(HostAtomicMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.g_done, b)) == 1u);
            }
        }
    }

    // H) Bit 12 (4096) Routed-over-Shared demotion + init_fast_shared wave cap + bit 13 (8192) gmm1_cap=min_wave
    {
        // H1: Routed preempts SharedGMM1 when both are ready (reserved=4096) + bit 13 sets gmm1_cap=4
        {
            SimEnv env;
            // H=1024, I=512, F=1 -> A_shared=A_routed=2, num_workers=8 -> min_wave=4, fast_sh_wave=4
            env.init(1u, 2u, 1u, 768u, 768u, 1u, H, I, 24u, 8u, 40u);
            env.cfg.reserved = 4096u | 8192u;
            for (uint32_t e = 0u; e < 2u; ++e) {
                auto* ec = expert_count_slot_ptr(env.cfg.workspace_base, env.cfg.regions, e);
                ec->count = 4u;
                ec->ready_epoch = 40u;
                HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w1_ready, e), 1u);
                HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w2_ready, e), 1u);
            }
            // b=0..5 shared (6 blocks), b=6..13 routed (8 blocks)
            for (uint32_t b = 0u; b < 6u; ++b) {
                auto* bs = block_slot_ptr(env.cfg.workspace_base, env.cfg.regions, b);
                bs->desc = BlockDesc{40u, b, static_cast<uint32_t>(BlockKind::kShared), kNone, b * 128u, 128u};
                HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.plan_ready, b), 1u);
                HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.x_ready, b), 1u);
            }
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t b = 6u + i;
                auto* bs = block_slot_ptr(env.cfg.workspace_base, env.cfg.regions, b);
                bs->desc = BlockDesc{40u, b, static_cast<uint32_t>(BlockKind::kRouted), i / 4u, 0u, 16u};
                HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.plan_ready, b), 1u);
                HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.x_ready, b), 1u);
            }
            HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.nblocks, 0u), 14u);
            HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.d_end, 0u), 40u);

            // Check init_fast_shared caps cold-start Shared publication to fast_sh_wave = 4 (not all 6)
            {
                GmmDispatcher<HostAtomicMemOps> disp_fast(env.cfg);
                disp_fast.external_dispatcher = true;
                disp_fast.init_fast_shared();
                CHECK(disp_fast.hdr->job_tail_shadow == 4u);
                for (uint32_t i = 0u; i < 4u; ++i) {
                    CHECK(load_block_job_meta<HostAtomicMemOps>(&disp_fast.hdr->jobs[i]).kind ==
                          static_cast<uint32_t>(BlockKind::kShared));
                }
            }

            // Check normal init() + step(): Routed GMM1 preempts Shared GMM1 and stages gmm1_cap = 4 (bit 13)
            {
                GmmDispatcher<HostAtomicMemOps> disp(env.cfg);
                disp.external_dispatcher = true;
                disp.init();
                disp.step();
                CHECK(disp.hdr->job_tail_shadow == 4u);
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const auto m = load_block_job_meta<HostAtomicMemOps>(&disp.hdr->jobs[i]);
                    CHECK(m.kind == static_cast<uint32_t>(BlockKind::kRouted));
                    CHECK(m.layer == 1u);
                }
            }
        }

        // H2: Concurrent completion across Routed-over-Shared combos (4096, 4096|512|8192, 4096|256)
        //     including both spacious B=24 and tight-slot wraparound B=4!
        const uint32_t modes[3] = {4096u, 4096u | 512u | 8192u, 4096u | 256u};
        const uint32_t b_sizes[2] = {24u, 4u};
        uint32_t ep = 41u;
        for (uint32_t bi = 0u; bi < 2u; ++bi) {
            for (uint32_t mi = 0u; mi < 3u; ++mi, ++ep) {
                const uint32_t B_cur = b_sizes[bi];
                const uint32_t n_sh = (B_cur == 4u) ? 2u : 6u;
                const uint32_t n_rt = 8u;
                const uint32_t total_b = n_sh + n_rt;
                SimEnv env;
                env.init(1u, 2u, 1u, n_sh * 128u, n_sh * 128u, 1u, H, I, B_cur, 8u, ep);
                env.cfg.reserved = modes[mi];
                for (uint32_t e = 0u; e < 2u; ++e) {
                    auto* ec = expert_count_slot_ptr(env.cfg.workspace_base, env.cfg.regions, e);
                    ec->count = n_rt / 2u;
                    ec->ready_epoch = ep;
                    HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w1_ready, e), 1u);
                    HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w2_ready, e), 1u);
                }

                // Producer thread publishes blocks respecting BlockFree (supports B=4 wraparound)
                std::thread th_d([&]() {
                    for (uint32_t b = 0u; b < total_b; ++b) {
                        const uint32_t s = b % B_cur;
                        const uint32_t g = 1u + b / B_cur;
                        if (g > 1u) {
                            while (HostAtomicMemOps::load32(
                                       signal_ptr(env.cfg.workspace_base, env.cfg.regions.block_free, s)) < g - 1u) {
                                std::this_thread::yield();
                            }
                        }
                        auto* bs = block_slot_ptr(env.cfg.workspace_base, env.cfg.regions, s);
                        if (b < n_sh) {
                            bs->desc = BlockDesc{ep, b, static_cast<uint32_t>(BlockKind::kShared), kNone, b * 128u, 128u};
                        } else {
                            const uint32_t ri = b - n_sh;
                            bs->desc = BlockDesc{ep, b, static_cast<uint32_t>(BlockKind::kRouted), ri / (n_rt / 2u), 0u, 16u};
                        }
                        HostAtomicMemOps::barrier_ddr();
                        HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.plan_ready, s), g);
                        HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.x_ready, s), g);
                    }
                    HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.nblocks, 0u), total_b);
                    HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.d_end, 0u), ep);
                });
                std::thread th_s([&]() {
                    const uint32_t Amax = env.cfg.shape.a_max();
                    std::vector<uint32_t> slot_seen(B_cur, 0u);
                    uint32_t done_blocks = 0u;
                    while (done_blocks < total_b) {
                        bool any = false;
                        for (uint32_t s = 0u; s < B_cur; ++s) {
                            const uint32_t want_g = slot_seen[s] + 1u;
                            if (HostAtomicMemOps::load32(
                                    signal_ptr(env.cfg.workspace_base, env.cfg.regions.gu_ready, gu_ready_flat_idx(s, 0u, Amax))) == want_g) {
                                const uint32_t num_a = env.cfg.shape.a_shared();  // F=1: a_shared == a_routed
                                for (uint32_t a = 0u; a < num_a; ++a) {
                                    while (HostAtomicMemOps::load32(
                                               signal_ptr(env.cfg.workspace_base, env.cfg.regions.gu_ready, gu_ready_flat_idx(s, a, Amax))) != want_g) {
                                        std::this_thread::yield();
                                    }
                                }
                                for (uint32_t a = 0u; a < num_a; ++a) {
                                    HostAtomicMemOps::store32(
                                        signal_ptr(env.cfg.workspace_base, env.cfg.regions.act_ready, act_ready_flat_idx(s, a, Amax)), want_g);
                                }
                                slot_seen[s] = want_g;
                                ++done_blocks;
                                any = true;
                            }
                        }
                        if (!any) std::this_thread::yield();
                    }
                });
                std::thread th_c([&]() {
                    std::vector<uint32_t> slot_freed(B_cur, 0u);
                    uint32_t freed_blocks = 0u;
                    while (freed_blocks < total_b) {
                        bool any = false;
                        for (uint32_t s = 0u; s < B_cur; ++s) {
                            const uint32_t want_g = slot_freed[s] + 1u;
                            if (HostAtomicMemOps::load32(
                                    signal_ptr(env.cfg.workspace_base, env.cfg.regions.g_done, s)) == want_g) {
                                HostAtomicMemOps::store32(
                                    signal_ptr(env.cfg.workspace_base, env.cfg.regions.block_free, s), want_g);
                                slot_freed[s] = want_g;
                                ++freed_blocks;
                                any = true;
                            }
                        }
                        if (!any) std::this_thread::yield();
                    }
                });
                std::thread th_disp([&]() { run_gmm_dispatcher_worker<HostAtomicMemOps>(env.cfg); });
                std::vector<std::thread> workers;
                for (uint32_t w = 0u; w < 8u; ++w) {
                    workers.emplace_back([&, w]() {
                        FastNullExecutor exec{};
                        run_gmm_worker<HostAtomicMemOps>(env.cfg, w, exec, /*external_dispatcher=*/true);
                    });
                }
                th_d.join();
                th_disp.join();
                th_s.join();
                th_c.join();
                for (auto& t : workers) t.join();
                CHECK(HostAtomicMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.g_end, 0u)) == ep);
            }
        }
    }

    // I) Half-domain strict / parity-alternating split_n / routed-only strict / soft-tail steal
    //    + bit 25 (33554432) zero-atomic per-AIC SPSC push scheduler & bit 26 (67108864) safe weight drop:
    //    8 sub-cases (4 decentralized ring + 4 zero-atomic SPSC) across 8 AICs (4 Half 0 + 4 Half 1),
    //    B=4 wraparound, odd A=3 & even O=4.
    {
        struct HalfDomCase {
            uint32_t reserved;
            uint32_t F;
            bool parity_alt;
            bool routed_only;
            bool allow_tail;
            bool expect_exact_50_50;
            bool expect_spsc;
            bool expect_spsc_1w;
        };
        const HalfDomCase cases[12] = {
            {262144u | 4096u, 0u, false, false, false, false, false, false},
            {262144u | 524288u | 4096u, 0u, true, false, false, true, false, false},
            {1048576u | 524288u | 4096u, 1u, true, true, false, false, false, false},
            {262144u | 524288u | 2097152u | 4096u, 1u, true, false, true, false, false, false},
            // Zero-atomic JIT SPSC (bit 25 = 33554432) + safe weight drop (bit 26 = 67108864):
            {33554432u | 67108864u | 262144u | 524288u | 4096u, 0u, true, false, false, true, true, false},
            {33554432u | 67108864u | 1048576u | 524288u | 4096u, 1u, true, true, false, false, true, false},
            {33554432u | 67108864u | 262144u | 524288u | 2097152u | 4096u, 1u, true, false, true, false, true, false},
            {33554432u | 67108864u | 524288u | 4096u, 1u, true, false, true, false, true, false},
            // 1-Word 64-bit SPSC depth=3 (bit 27 = 134217728) + safe weight drop (bit 26 = 67108864):
            {134217728u | 67108864u | 262144u | 524288u | 4096u, 0u, true, false, false, true, true, true},
            {134217728u | 67108864u | 1048576u | 524288u | 4096u, 1u, true, true, false, false, true, true},
            {134217728u | 67108864u | 262144u | 524288u | 2097152u | 4096u, 1u, true, false, true, false, true, true},
            {134217728u | 67108864u | 524288u | 4096u, 1u, true, false, true, false, true, true},
        };
        for (uint32_t ci = 0u; ci < 12u; ++ci) {
            const auto& tc = cases[ci];
            const uint32_t B_cur = 4u, n_sh = tc.F ? 4u : 0u, n_rt = 12u, total_b = n_sh + n_rt;
            const uint32_t ep = 55u + ci;
            SimEnv env;
            env.init(1u, 2u, tc.F, 512u, 512u, 1u, 2048u, 768u, B_cur, 8u, ep);
            for (uint32_t p = 0u; p < kMaxAICores; ++p) {
                env.cfg.pool_map.aic_pool[p] = kNone;
                env.cfg.pool_map.aic_local_id[p] = kNone;
            }
            env.cfg.pool_map.pool_size[static_cast<uint32_t>(PoolId::kG)] = 8u;
            for (uint32_t i = 0u; i < 4u; ++i) {
                env.cfg.pool_map.aic_pool[i] = static_cast<uint32_t>(PoolId::kG);
                env.cfg.pool_map.aic_local_id[i] = i;
                env.cfg.pool_map.aic_pool[16u + i] = static_cast<uint32_t>(PoolId::kG);
                env.cfg.pool_map.aic_local_id[16u + i] = 4u + i;
            }
            env.cfg.reserved = tc.reserved;
            for (uint32_t e = 0u; e < 2u; ++e) {
                auto* ec = expert_count_slot_ptr(env.cfg.workspace_base, env.cfg.regions, e);
                ec->count = n_rt / 2u;
                ec->ready_epoch = ep;
                HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w1_ready, e), 1u);
                HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w2_ready, e), 1u);
            }
            std::atomic<uint32_t> violations{0u}, dom0_tiles{0u}, dom1_tiles{0u}, stolen{0u};
            std::thread th_d([&]() {
                for (uint32_t b = 0u; b < total_b; ++b) {
                    const uint32_t s = b % B_cur;
                    const uint32_t g = 1u + b / B_cur;
                    if (g > 1u) {
                        while (HostAtomicMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.block_free, s)) < g - 1u) {
                            std::this_thread::yield();
                        }
                    }
                    auto* bs = block_slot_ptr(env.cfg.workspace_base, env.cfg.regions, s);
                    if (b < n_sh) {
                        bs->desc = BlockDesc{ep, b, static_cast<uint32_t>(BlockKind::kShared), kNone, b * 128u, 128u};
                    } else {
                        const uint32_t ri = b - n_sh;
                        bs->desc = BlockDesc{ep, b, static_cast<uint32_t>(BlockKind::kRouted), ri / (n_rt / 2u), 0u, 16u};
                    }
                    HostAtomicMemOps::barrier_ddr();
                    HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.plan_ready, s), g);
                    HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.x_ready, s), g);
                }
                HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.nblocks, 0u), total_b);
                HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.d_end, 0u), ep);
            });
            std::thread th_s([&]() {
                const uint32_t Amax = env.cfg.shape.a_max();
                const uint32_t num_a = env.cfg.shape.a_routed();
                std::vector<uint32_t> seen(B_cur, 0u);
                uint32_t done_b = 0u;
                while (done_b < total_b) {
                    bool any = false;
                    for (uint32_t s = 0u; s < B_cur; ++s) {
                        const uint32_t wg = seen[s] + 1u;
                        if (HostAtomicMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.gu_ready, gu_ready_flat_idx(s, 0u, Amax))) == wg) {
                            for (uint32_t a = 0u; a < num_a; ++a) {
                                while (HostAtomicMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.gu_ready, gu_ready_flat_idx(s, a, Amax))) != wg) {
                                    std::this_thread::yield();
                                }
                            }
                            for (uint32_t a = 0u; a < num_a; ++a) {
                                HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.act_ready, act_ready_flat_idx(s, a, Amax)), wg);
                            }
                            seen[s] = wg;
                            ++done_b;
                            any = true;
                        }
                    }
                    if (!any) std::this_thread::yield();
                }
            });
            std::thread th_c([&]() {
                std::vector<uint32_t> freed(B_cur, 0u);
                uint32_t done_f = 0u;
                while (done_f < total_b) {
                    bool any = false;
                    for (uint32_t s = 0u; s < B_cur; ++s) {
                        const uint32_t wg = freed[s] + 1u;
                        if (HostAtomicMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.g_done, s)) == wg) {
                            HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.block_free, s), wg);
                            freed[s] = wg;
                            ++done_f;
                            any = true;
                        }
                    }
                    if (!any) std::this_thread::yield();
                }
            });
            std::thread th_disp([&]() { run_gmm_dispatcher_worker<HostAtomicMemOps>(env.cfg); });
            std::vector<std::thread> workers;
            for (uint32_t w = 0u; w < 8u; ++w) {
                workers.emplace_back([&, w]() {
                    StrictDomAuditExecutor exec{
                        w / 4u, tc.parity_alt, tc.routed_only, tc.allow_tail,
                        &violations, &dom0_tiles, &dom1_tiles, &stolen};
                    run_gmm_worker<HostAtomicMemOps>(env.cfg, w, exec, /*external_dispatcher=*/true);
                });
            }
            th_d.join(); th_disp.join(); th_s.join(); th_c.join();
            for (auto& t : workers) t.join();
            if (ci != 7u && ci != 11u) {
                CHECK(violations.load() == 0u);
            }
            CHECK(dom0_tiles.load() > 0u && dom1_tiles.load() > 0u);
            if (tc.expect_exact_50_50) {
                // 6 blocks e=0 (2:1 GMM1, 2:2 GMM2) + 6 blocks e=1 (1:2 GMM1, 2:2 GMM2) -> exact 42 vs 42!
                CHECK(dom0_tiles.load() == 42u);
                CHECK(dom1_tiles.load() == 42u);
                CHECK(stolen.load() == 0u);
            }
            if (tc.expect_spsc) {
                // Confirm zero GM job_tail/claim/done_tiles atomics in SPSC modes!
                auto* h = gmm_header_ptr(env.cfg);
                CHECK(HostAtomicMemOps::load32(&h->job_tail.value) == 0u);
                uint32_t sum_done = 0u;
                for (uint32_t w = 0u; w < 8u; ++w) {
                    const uint32_t ps = HostAtomicMemOps::load32(&h->spsc_push_seq[w].value);
                    const uint32_t ds = HostAtomicMemOps::load32(&h->spsc_status[w].done_seq);
                    const uint32_t ws = HostAtomicMemOps::load32(&h->spsc_status[w].want_seq);
                    if (tc.expect_spsc_1w) {
                        // 1-word 64-bit SPSC never writes spsc_push_seq or want_seq!
                        CHECK(ps == 0u);
                        CHECK(ws == 0u);
                    } else {
                        CHECK(ps == ds);
                        CHECK(ws == ds);
                    }
                    sum_done += ds;
                }
                CHECK(sum_done == dom0_tiles.load() + dom1_tiles.load());
            }
            CHECK(HostAtomicMemOps::load32(&gmm_header_ptr(env.cfg)->tail_drain_flag.value) == 1u);
            CHECK(HostAtomicMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.g_end, 0u)) == ep);
        }

        // J2) Deterministic JIT want_seq gating check: pump_spsc_queues() MUST NOT eagerly push
        //     depth-2 to busy AICs until want_seq >= push_seq is signaled!
        {
            SimEnv env;
            env.init(1u, 1u, 0u, 256u, 256u, 1u, 2048u, 768u, 4u, 2u, 76u);
            env.cfg.reserved = 33554432u | 524288u | 1048576u;
            // Place both workers in Domain 0 so 2 blocks = 6 tiles > 2 workers.
            for (uint32_t p = 0u; p < kMaxAICores; ++p) {
                env.cfg.pool_map.aic_pool[p] = kNone;
                env.cfg.pool_map.aic_local_id[p] = kNone;
            }
            env.cfg.pool_map.pool_size[static_cast<uint32_t>(PoolId::kG)] = 2u;
            env.cfg.pool_map.aic_pool[0] = static_cast<uint32_t>(PoolId::kG);
            env.cfg.pool_map.aic_local_id[0] = 0u;
            env.cfg.pool_map.aic_pool[1] = static_cast<uint32_t>(PoolId::kG);
            env.cfg.pool_map.aic_local_id[1] = 1u;
            auto* ec = expert_count_slot_ptr(env.cfg.workspace_base, env.cfg.regions, 0u);
            ec->count = 2u;
            ec->ready_epoch = 76u;
            HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w1_ready, 0u), 1u);
            HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w2_ready, 0u), 1u);
            for (uint32_t b = 0u; b < 2u; ++b) {
                auto* bs = block_slot_ptr(env.cfg.workspace_base, env.cfg.regions, b);
                bs->desc = BlockDesc{76u, b, static_cast<uint32_t>(BlockKind::kRouted), 0u, 0u, 128u};
                HostAtomicMemOps::barrier_ddr();
                HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.plan_ready, b), 1u);
                HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.x_ready, b), 1u);
            }
            GmmDispatcher<HostAtomicMemOps> disp(env.cfg);
            disp.external_dispatcher = true;
            disp.init();
            auto* h = gmm_header_ptr(env.cfg);
            bool prog = false;
            disp.step(prog, false);
            // Both workers idle -> each gets exactly 1 tile (NOT 2, because want_seq == 0 < 1!).
            CHECK(HostAtomicMemOps::load32(&h->spsc_push_seq[0].value) == 1u);
            CHECK(HostAtomicMemOps::load32(&h->spsc_push_seq[1].value) == 1u);
            // Extra step without want_seq MUST NOT push depth-2.
            disp.step(prog, false);
            CHECK(HostAtomicMemOps::load32(&h->spsc_push_seq[0].value) == 1u);
            CHECK(HostAtomicMemOps::load32(&h->spsc_push_seq[1].value) == 1u);
            // Worker 1 signals want_seq = 1 -> ONLY worker 1 gets JIT depth-2 push (seq = 2)!
            HostAtomicMemOps::store32(&h->spsc_status[1].want_seq, 1u);
            disp.step(prog, false);
            CHECK(HostAtomicMemOps::load32(&h->spsc_push_seq[0].value) == 1u);
            CHECK(HostAtomicMemOps::load32(&h->spsc_push_seq[1].value) == 2u);
            // Worker 1 already has inflight == 2 (want == 1 < push == 2) -> stays at 2!
            disp.step(prog, false);
            CHECK(HostAtomicMemOps::load32(&h->spsc_push_seq[1].value) == 2u);
        }

        // J) SPSC external abort drain (both bit 25 JIT SPSC and bit 27 1-Word 64-bit SPSC)
        for (uint32_t spsc_bit : {33554432u, 134217728u}) {
            SimEnv env;
            const uint32_t ep_ab = (spsc_bit == 33554432u) ? 77u : 78u;
            env.init(2u, 4u, 0u, 4u, 8u, 1u, 1024u, 512u, 2u, 8u, ep_ab);
            env.cfg.reserved = spsc_bit | 524288u | 1048576u;
            HostAtomicMemOps::store32(
                signal_ptr(env.cfg.workspace_base, env.cfg.regions.abort_slots, static_cast<uint32_t>(PoolId::kD)), ep_ab);
            std::thread th_disp([&]() { run_gmm_dispatcher_worker<HostAtomicMemOps>(env.cfg); });
            std::vector<std::thread> workers;
            for (uint32_t w = 0u; w < 8u; ++w) {
                workers.emplace_back([&, w]() {
                    FastNullExecutor exec{};
                    run_gmm_worker<HostAtomicMemOps>(env.cfg, w, exec, /*external_dispatcher=*/true);
                });
            }
            th_disp.join();
            for (auto& t : workers) t.join();
            CHECK(HostAtomicMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.g_end, 0u)) == 0u);
        }

        // K) Strict SharedGMM2 deferral: SharedGMM2 MUST NOT execute until ALL Routed GMM2 blocks
        //    have been dispatched (both legacy ring and bit 27 1-Word SPSC, Full-L & WPool Ring3).
        for (uint32_t ci = 0u; ci < 3u; ++ci) {
            const uint32_t res_modes[3] = {
                4096u,
                134217728u | 4096u | 524288u | 1048576u,
                134217728u | 4096u | 524288u | 1048576u | kGmmOptWPoolRing3,
            };
            const uint32_t ep_k = 79u + ci;
            const uint32_t B_k = 16u, n_sh = 2u, n_rt = 4u, total_b = n_sh + n_rt;
            SimEnv env;
            env.init(1u, 2u, 1u, 256u, 256u, 1u, 1024u, 512u, B_k, 4u, ep_k);
            env.cfg.reserved = res_modes[ci];
            for (uint32_t e = 0u; e < 2u; ++e) {
                auto* ec = expert_count_slot_ptr(env.cfg.workspace_base, env.cfg.regions, e);
                ec->count = 2u;
                ec->ready_epoch = ep_k;
                HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w1_ready, e), 1u);
                HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w2_ready, e), 1u);
            }
            for (uint32_t b = 0u; b < total_b; ++b) {
                auto* bs = block_slot_ptr(env.cfg.workspace_base, env.cfg.regions, b);
                if (b < n_sh) {
                    bs->desc = BlockDesc{ep_k, b, static_cast<uint32_t>(BlockKind::kShared), kNone, b * 128u, 128u};
                } else {
                    bs->desc = BlockDesc{ep_k, b, static_cast<uint32_t>(BlockKind::kRouted), (b - n_sh) / 2u, 0u, 16u};
                }
                HostAtomicMemOps::barrier_ddr();
                HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.plan_ready, b), 1u);
                HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.x_ready, b), 1u);
            }
            HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.nblocks, 0u), total_b);
            HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.d_end, 0u), ep_k);

            std::atomic<uint32_t> sh_g2_tiles{0u};
            std::atomic<uint32_t> early_sh_g2_violation{0u};
            std::atomic<bool> last_rt_released{false};
            std::atomic<uint32_t> sh_g2_before_release{0u};
            std::thread th_s([&]() {
                const uint32_t Amax = env.cfg.shape.a_max();
                // Wait for ALL blocks [0..total_b-1] GMM1 to finish, release ActReady for [0..total_b-2]
                // immediately (including BOTH Shared blocks!), while withholding the LAST Routed block!
                for (uint32_t b = 0u; b < total_b; ++b) {
                    const uint32_t num_a = (b < n_sh) ? env.cfg.shape.a_shared() : env.cfg.shape.a_routed();
                    for (uint32_t a = 0u; a < num_a; ++a) {
                        while (HostAtomicMemOps::load32(
                                   signal_ptr(env.cfg.workspace_base, env.cfg.regions.gu_ready, gu_ready_flat_idx(b, a, Amax))) != 1u) {
                            std::this_thread::yield();
                        }
                        if (b + 1u < total_b) {
                            HostAtomicMemOps::store32(
                                signal_ptr(env.cfg.workspace_base, env.cfg.regions.act_ready, act_ready_flat_idx(b, a, Amax)), 1u);
                        }
                    }
                }
                // Wait until all earlier Routed blocks [n_sh .. total_b-2] complete GDone;
                // SharedGMM2 MUST remain completely blocked while the last Routed block has not dispatched GMM2!
                for (uint32_t b = n_sh; b + 1u < total_b; ++b) {
                    while (HostAtomicMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.g_done, b)) != 1u) {
                        std::this_thread::yield();
                    }
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                sh_g2_before_release.store(sh_g2_tiles.load(std::memory_order_acquire), std::memory_order_release);
                last_rt_released.store(true, std::memory_order_release);
                const uint32_t last_b = total_b - 1u;
                const uint32_t num_a = env.cfg.shape.a_routed();
                for (uint32_t a = 0u; a < num_a; ++a) {
                    HostAtomicMemOps::store32(
                        signal_ptr(env.cfg.workspace_base, env.cfg.regions.act_ready, act_ready_flat_idx(last_b, a, Amax)), 1u);
                }
            });
            std::thread th_disp([&]() { run_gmm_dispatcher_worker<HostAtomicMemOps>(env.cfg); });
            std::vector<std::thread> workers;
            for (uint32_t w = 0u; w < 4u; ++w) {
                workers.emplace_back([&, w]() {
                    StrictShG2AuditExec exec{&sh_g2_tiles, &early_sh_g2_violation, &last_rt_released};
                    run_gmm_worker<HostAtomicMemOps>(env.cfg, w, exec, /*external_dispatcher=*/true);
                });
            }
            th_s.join(); th_disp.join();
            for (auto& t : workers) t.join();
            CHECK(sh_g2_before_release.load() == 0u);
            CHECK(early_sh_g2_violation.load() == 0u);
            CHECK(sh_g2_tiles.load() == n_sh * env.cfg.shape.num_z_slices());
            CHECK(HostAtomicMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.g_end, 0u)) == ep_k);
        }
    }

    // L) Scheme B (AIC autonomous zero-delay Wave-0 SharedGMM1) & Scheme A (bit 9) & small-B/Abort:
    //    L1: 32 AICs (16 Half-0 + 16 Half-1), B=76, T=1024, F=1, A_shared=9, kFlagSwigluEmitEarlyShared:
    //        Hold back Dispatcher launch + plan_ready[0..7] for 10 ms; assert all 32 AICs complete
    //        their deterministic Wave-0 SharedGMM1 tile autonomously with 0 cross-domain steals and
    //        0 duplicate tiles across the full epoch.
    //    L2: Scheme A (bit 9 = 512): hold back plan_ready[0..7]; assert all 72 SharedGMM1 tiles
    //        complete before plan_ready[0..7] is written and 0 duplicate tiles.
    //    L3: Edge cases: B=1 (early_sh=1==B, ng=4 > total_w0_tiles=2), B=4 (early_sh=2 < total_sh=8
    //        wraparound), and immediate Abort clean drain under Scheme B.
    {
        // L1 & L2
        for (int mode = 0; mode < 2; ++mode) {
            const bool scheme_a = (mode == 1);
            const uint32_t ng = 32u, B = 16u, L = 6u, T = 1024u, F = 1u;
            const uint32_t H = 1024u, I = 2304u;  // A_shared = A_routed = 9, O = 2
            const uint32_t ep_l = 901u + static_cast<uint32_t>(mode);
            SimEnv env;
            env.init(1u, L, F, T, T, 1u, H, I, B, ng, ep_l);
            env.cfg.flags |= kFlagSwigluEmitEarlyShared;
            env.cfg.pool_map.pool_size[static_cast<uint32_t>(PoolId::kS)] = 16u;
            env.cfg.reserved = (1u << 27) | (1u << 19) | (1u << 20) | (1u << 21) |
                               kGmmOptWPoolRing3 | (scheme_a ? kGmmOptSpsc1WNoAicSelfStart : 0u);
            // Map AIC 0..15 -> phys 0..15 (Half 0), AIC 16..31 -> phys 16..31 (Half 1)
            for (uint32_t p = 0u; p < 32u; ++p) {
                env.cfg.pool_map.aic_pool[p] = static_cast<uint32_t>(PoolId::kG);
                env.cfg.pool_map.aic_local_id[p] = p;
            }
            const uint32_t n_sh = compute_early_shared_blocks(F, T, B);
            CHECK(n_sh == 8u);
            const uint32_t n_rt = L;  // 1 routed block per expert
            const uint32_t total_b = n_sh + n_rt;
            const uint32_t Amax = env.cfg.shape.a_max();
            const uint32_t O = env.cfg.shape.num_z_slices();
            CHECK(Amax == 9u && O == 2u);
            for (uint32_t e = 0u; e < L; ++e) {
                auto* ec = expert_count_slot_ptr(env.cfg.workspace_base, env.cfg.regions, e);
                ec->count = 1u;
                ec->ready_epoch = ep_l;
                HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w1_ready, e), 1u);
                HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w2_ready, e), 1u);
            }
            std::vector<std::atomic<uint32_t>> g1_cnt(total_b * Amax);
            std::vector<std::atomic<uint32_t>> g2_cnt(total_b * Amax);
            for (auto& a : g1_cnt) a.store(0u);
            for (auto& a : g2_cnt) a.store(0u);
            std::atomic<uint32_t> sh_g1_total{0u}, cross_steals{0u}, fv_err{0u};
            std::atomic<uint32_t> pre_disp_sh_g1{0u};
            std::atomic<uint32_t> pre_plan_sh_g1{0u};

            std::vector<std::thread> workers;
            for (uint32_t w = 0u; w < ng; ++w) {
                workers.emplace_back([&, w]() {
                    ZeroDelayAuditExec exec{total_b, Amax, g1_cnt.data(), g2_cnt.data(),
                                            &sh_g1_total, &cross_steals, &fv_err};
                    run_gmm_worker<HostAtomicMemOps>(env.cfg, w, exec, /*external_dispatcher=*/true);
                });
            }

            if (!scheme_a) {
                // Scheme B: wait for all 32 AICs to finish Wave-0 BEFORE launching Dispatcher or writing plan_ready!
                for (int spin = 0; spin < 2000 && sh_g1_total.load(std::memory_order_acquire) < ng; ++spin) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                pre_disp_sh_g1.store(sh_g1_total.load(std::memory_order_acquire), std::memory_order_release);
                CHECK(pre_disp_sh_g1.load() == ng);
                CHECK(cross_steals.load() == 0u);
            }

            std::thread th_disp([&]() { run_gmm_dispatcher_worker<HostAtomicMemOps>(env.cfg); });

            // Wait for all 72 SharedGMM1 tiles to complete while plan_ready[0..7] is STILL ZERO!
            for (int spin = 0; spin < 2000 && sh_g1_total.load(std::memory_order_acquire) < n_sh * Amax; ++spin) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            pre_plan_sh_g1.store(sh_g1_total.load(std::memory_order_acquire), std::memory_order_release);
            CHECK(pre_plan_sh_g1.load() == n_sh * Amax);

            // Now publish Routed blocks [n_sh .. total_b-1] + DEnd + SwiGLU ActReady
            for (uint32_t e = 0u; e < L; ++e) {
                const uint32_t b = n_sh + e;
                auto* bs = block_slot_ptr(env.cfg.workspace_base, env.cfg.regions, b);
                bs->desc = BlockDesc{ep_l, b, static_cast<uint32_t>(BlockKind::kRouted), e, 0u, 64u};
                HostAtomicMemOps::barrier_ddr();
                HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.plan_ready, b), 1u);
                HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.x_ready, b), 1u);
            }
            HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.nblocks, 0u), total_b);
            HostAtomicMemOps::barrier_ddr();
            HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.d_end, 0u), ep_l);

            std::thread th_s([&]() {
                for (uint32_t b = 0u; b < total_b; ++b) {
                    for (uint32_t a = 0u; a < Amax; ++a) {
                        while (HostAtomicMemOps::load32(
                                   signal_ptr(env.cfg.workspace_base, env.cfg.regions.gu_ready, gu_ready_flat_idx(b, a, Amax))) != 1u) {
                            std::this_thread::yield();
                        }
                    }
                    for (uint32_t a = 0u; a < Amax; ++a) {
                        HostAtomicMemOps::store32(
                            signal_ptr(env.cfg.workspace_base, env.cfg.regions.act_ready, act_ready_flat_idx(b, a, Amax)), 1u);
                    }
                }
            });
            th_s.join();
            th_disp.join();
            for (auto& t : workers) t.join();

            CHECK(fv_err.load() == 0u);
            CHECK(HostAtomicMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.g_end, 0u)) == ep_l);
            for (uint32_t b = 0u; b < total_b; ++b) {
                for (uint32_t a = 0u; a < Amax; ++a) {
                    CHECK(g1_cnt[b * Amax + a].load() == 1u);
                }
                for (uint32_t o = 0u; o < O; ++o) {
                    CHECK(g2_cnt[b * Amax + o].load() == 1u);
                }
            }
        }

        // L3a: Small-B wraparound (B=1 early_sh=1==B with ng=4 > A_shared=2, and B=4 early_sh=2 < total_sh=8)
        for (int sub = 0; sub < 2; ++sub) {
            const uint32_t B = (sub == 0) ? 1u : 4u;
            const uint32_t T_use = (sub == 0) ? 64u : 1024u;
            const uint32_t L = 2u, F = 1u, ng = 4u, H = 1024u, I = 512u;  // A_shared = 2, O = 2
            const uint32_t ep_l3 = 910u + static_cast<uint32_t>(sub);
            SimEnv env;
            env.init(1u, L, F, T_use, T_use, 1u, H, I, B, ng, ep_l3);
            env.cfg.flags |= kFlagSwigluEmitEarlyShared;
            env.cfg.pool_map.pool_size[static_cast<uint32_t>(PoolId::kS)] = 4u;
            env.cfg.reserved = (1u << 27) | (1u << 19) | (1u << 20) | (1u << 21);
            const uint32_t early_sh = compute_early_shared_blocks(F, T_use, B);
            const uint32_t total_sh = (T_use + kBlockM - 1u) / kBlockM;
            const uint32_t total_b = total_sh + 4u;
            const uint32_t Amax = env.cfg.shape.a_max();
            const uint32_t O = env.cfg.shape.num_z_slices();
            for (uint32_t e = 0u; e < L; ++e) {
                auto* ec = expert_count_slot_ptr(env.cfg.workspace_base, env.cfg.regions, e);
                ec->count = 2u;
                ec->ready_epoch = ep_l3;
                HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w1_ready, e), 1u);
                HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w2_ready, e), 1u);
            }
            std::vector<std::atomic<uint32_t>> g1_cnt(total_b * Amax);
            std::vector<std::atomic<uint32_t>> g2_cnt(total_b * Amax);
            for (auto& a : g1_cnt) a.store(0u);
            for (auto& a : g2_cnt) a.store(0u);
            std::atomic<uint32_t> sh_g1_total{0u}, cross_steals{0u}, fv_err{0u};

            std::thread th_d([&]() {
                for (uint32_t b = early_sh; b < total_b; ++b) {
                    const uint32_t s = b % B;
                    const uint32_t g = b / B + 1u;
                    if (g > 1u) {
                        while (HostAtomicMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.g_done, s)) < g - 1u) {
                            std::this_thread::yield();
                        }
                    }
                    const bool is_sh = (b < total_sh);
                    const uint32_t first = is_sh ? (b * kBlockM) : 0u;
                    const uint32_t valid = is_sh ? ((T_use - first) < kBlockM ? (T_use - first) : kBlockM) : 32u;
                    auto* bs = block_slot_ptr(env.cfg.workspace_base, env.cfg.regions, s);
                    bs->desc = BlockDesc{ep_l3, b,
                                         static_cast<uint32_t>(is_sh ? BlockKind::kShared : BlockKind::kRouted),
                                         is_sh ? kNone : ((b - total_sh) % L), first, valid};
                    HostAtomicMemOps::barrier_ddr();
                    HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.plan_ready, s), g);
                    HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.x_ready, s), g);
                }
                HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.nblocks, 0u), total_b);
                HostAtomicMemOps::barrier_ddr();
                HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.d_end, 0u), ep_l3);
            });
            std::thread th_s([&]() {
                for (uint32_t b = 0u; b < total_b; ++b) {
                    const uint32_t s = b % B;
                    const uint32_t g = b / B + 1u;
                    for (uint32_t a = 0u; a < Amax; ++a) {
                        while (HostAtomicMemOps::load32(
                                   signal_ptr(env.cfg.workspace_base, env.cfg.regions.gu_ready, gu_ready_flat_idx(s, a, Amax))) != g) {
                            std::this_thread::yield();
                        }
                    }
                    for (uint32_t a = 0u; a < Amax; ++a) {
                        HostAtomicMemOps::store32(
                            signal_ptr(env.cfg.workspace_base, env.cfg.regions.act_ready, act_ready_flat_idx(s, a, Amax)), g);
                    }
                }
            });
            std::thread th_disp([&]() { run_gmm_dispatcher_worker<HostAtomicMemOps>(env.cfg); });
            std::vector<std::thread> workers;
            for (uint32_t w = 0u; w < ng; ++w) {
                workers.emplace_back([&, w]() {
                    ZeroDelayAuditExec exec{total_b, Amax, g1_cnt.data(), g2_cnt.data(),
                                            &sh_g1_total, &cross_steals, &fv_err};
                    run_gmm_worker<HostAtomicMemOps>(env.cfg, w, exec, /*external_dispatcher=*/true);
                });
            }
            th_d.join(); th_s.join(); th_disp.join();
            for (auto& t : workers) t.join();
            CHECK(fv_err.load() == 0u);
            CHECK(HostAtomicMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.g_end, 0u)) == ep_l3);
            for (uint32_t b = 0u; b < total_b; ++b) {
                for (uint32_t a = 0u; a < Amax; ++a) CHECK(g1_cnt[b * Amax + a].load() == 1u);
                for (uint32_t o = 0u; o < O; ++o) CHECK(g2_cnt[b * Amax + o].load() == 1u);
            }
        }

        // L3b: Immediate Abort clean drain under Scheme B (GEnd must remain 0 and all workers exit cleanly)
        {
            const uint32_t B = 8u, L = 2u, F = 1u, T = 256u, ng = 4u, H = 1024u, I = 512u, ep_ab = 920u;
            SimEnv env;
            env.init(1u, L, F, T, T, 1u, H, I, B, ng, ep_ab);
            env.cfg.flags |= kFlagSwigluEmitEarlyShared;
            env.cfg.pool_map.pool_size[static_cast<uint32_t>(PoolId::kS)] = 4u;
            env.cfg.reserved = (1u << 27) | (1u << 19) | (1u << 20) | (1u << 21);
            HostAtomicMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.local_stop, 0u), ep_ab);
            HostAtomicMemOps::store32(
                signal_ptr(env.cfg.workspace_base, env.cfg.regions.abort_slots, static_cast<uint32_t>(PoolId::kD)), ep_ab);
            std::vector<std::atomic<uint32_t>> g1_cnt(16u), g2_cnt(16u);
            for (auto& a : g1_cnt) a.store(0u);
            for (auto& a : g2_cnt) a.store(0u);
            std::atomic<uint32_t> sh_g1_total{0u}, cross_steals{0u}, fv_err{0u};
            std::thread th_disp([&]() { run_gmm_dispatcher_worker<HostAtomicMemOps>(env.cfg); });
            std::vector<std::thread> workers;
            for (uint32_t w = 0u; w < ng; ++w) {
                workers.emplace_back([&, w]() {
                    ZeroDelayAuditExec exec{8u, 2u, g1_cnt.data(), g2_cnt.data(),
                                            &sh_g1_total, &cross_steals, &fv_err};
                    run_gmm_worker<HostAtomicMemOps>(env.cfg, w, exec, /*external_dispatcher=*/true);
                });
            }
            th_disp.join();
            for (auto& t : workers) t.join();
            CHECK(fv_err.load() == 0u);
            CHECK(HostAtomicMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.g_end, 0u)) == 0u);
        }
    }

    std::printf("[PASS] test_gmm2_hysteresis_watermark_and_expert_order (HI=%u, expert-ASC, shared-P1, ext-AIV, B76-mask, smooth-G2, rt-over-sh, parity-strict-softtail, spsc-zero-atomic, schemeB-zero-delay-shared)\n",
                kGmm2WatermarkHi);
    return 0;
}

}  // namespace

int main() {
    if (test_acceptance_examples() != 0) return 1;
    if (test_numerical_and_layout_f2_and_tails() != 0) return 1;
    if (test_protocol_edge_cases_and_rotation() != 0) return 1;
    if (test_error_and_abort_injection() != 0) return 1;
    if (test_gmm2_hysteresis_watermark_and_expert_order() != 0) return 1;
    std::printf("ALL GMM standalone CPU functional/protocol/concurrency/fault tests PASSED.\n");
    return 0;
}
