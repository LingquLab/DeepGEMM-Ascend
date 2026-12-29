// Copyright (c) 2026, DeepGEMM Ascend contributors.
// Standalone single-card ACL verifier, zero-overhead benchmarker, and fine-grained
// hardware-cycle profiler for 3-pool MegaMoE v2 (② W + ③ G + ④ S).

#include <acl/acl.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include <deep_gemm/megamoe_pooled/common.hpp>
#include <deep_gemm/megamoe_pooled/gmm/gmm_scheduler.hpp>
#include <deep_gemm/megamoe_pooled/gmm/gmm_m256n256.hpp>
#include <deep_gemm/megamoe_pooled/weights/config.hpp>
#include "full5_profile_report.hpp"
#include "swiglu_ref.hpp"

using namespace deep_gemm::megamoe_pooled;
using namespace deep_gemm::megamoe_pooled::test_ref;
namespace w = deep_gemm::megamoe_pooled::weights;
namespace sw = deep_gemm::megamoe_pooled::swiglu;

static_assert(sizeof(full5_profile::WorkerEnvelope) == 128u);
static_assert(sizeof(pooled_combine_trace::LightRecord) == 128u);
static_assert(offsetof(full5_profile::Full5ProfileBuffer, env) == 0u);
static_assert(offsetof(full5_profile::Full5ProfileBuffer, combine_light) ==
              128u * kNumPools * kMaxAIVCores);
static_assert(offsetof(full5_profile::Full5ProfileBuffer, weights_trace) ==
              offsetof(full5_profile::Full5ProfileBuffer, combine_light) + 128u * kMaxAIVCores);
static_assert(offsetof(full5_profile::Full5ProfileBuffer, swiglu_trace) ==
              offsetof(full5_profile::Full5ProfileBuffer, weights_trace) + sizeof(w::WeightsTraceBuffer));
static_assert(offsetof(full5_profile::Full5ProfileBuffer, gmm_trace) ==
              offsetof(full5_profile::Full5ProfileBuffer, swiglu_trace) + sizeof(sw::SwigluTraceBuffer));

namespace {

constexpr uint64_t kColdL2FlushBytes = 256ull * 1024ull * 1024ull;

#define ACL_CHECK(call)                                                                      \
    do {                                                                                     \
        const auto st__ = (call);                                                            \
        if (st__ != ACL_SUCCESS) {                                                           \
            std::fprintf(stderr, "ACL error %d at %s:%d: %s\n", static_cast<int>(st__),      \
                         __FILE__, __LINE__, #call);                                         \
            const char* msg__ = aclGetRecentErrMsg();                                        \
            if (msg__) std::fprintf(stderr, "%.1000s\n", msg__);                             \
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

struct Options {
    std::string bench_bin;
    std::string prof_bin;
    std::string profile_dir;
    int device = 0;
    uint32_t tokens = 1024u;
    uint32_t experts = 384u;
    uint32_t ranks = 64u;
    uint32_t topk = 6u;
    uint32_t shared = 1u;
    uint32_t hidden = 5120u;
    uint32_t intermediate = 2304u;
    uint32_t block_slots = 76u;
    uint32_t ng = 32u;
    uint32_t nw = 16u;
    uint32_t ns = 16u;
    uint32_t gmm_opt = 737u;
    uint32_t w_slot_gap_us = 0u;
    uint32_t w_nblock_gap_us = 0u;
    std::string w_mode = "legacy";
    std::string gmm_tile = "m128n512";
    std::string l2_mode = "baseline";   // baseline | strict | elastic | elastic-win
    std::string route = "balanced";     // balanced | skewed | single-hot
    std::string pool_map = "paired";
    std::string profile_modes = "both";
    int warmup = 10;
    int iters = 30;
    int verify = 1;
};

bool has_ext_disp(const Options& o) {
    return ((o.gmm_opt & 8u) == 0u) && (o.ng > 0u) && (o.ns >= 1u);
}

uint32_t sw_worker_count(const Options& o) {
    return has_ext_disp(o) ? (o.ns - 1u) : o.ns;
}

std::string active_module_tag(const Options& o) {
    const bool hw = (o.nw > 0u);
    const bool hg = (o.ng > 0u);
    const bool hs = (sw_worker_count(o) > 0u);
    if (hw && hg && hs) return "wgs";
    if (!hw && hg && hs) return "gs";
    if (hw && hg && !hs) return "wg";
    if (!hw && hg && !hs) return "g_only";
    if (hw && !hg && !hs) return "w_only";
    if (!hw && !hg && hs) return "s_only";
    return "custom";
}

std::string sanitize_tag(const std::string& s) {
    std::string out = s;
    for (char& ch : out) {
        if (ch == '-') ch = '_';
    }
    return out;
}

uint32_t parse_u32(const char* s) {
    char* end = nullptr;
    const unsigned long v = std::strtoul(s, &end, 10);
    if (!s || *s == '\0' || !end || *end != '\0') {
        throw std::invalid_argument(std::string("invalid uint32: ") + (s ? s : ""));
    }
    return static_cast<uint32_t>(v);
}

Options parse_args(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto need = [&]() -> const char* {
            if (i + 1 >= argc) throw std::invalid_argument("missing value for " + k);
            return argv[++i];
        };
        if (k == "--bench-bin") o.bench_bin = need();
        else if (k == "--prof-bin") o.prof_bin = need();
        else if (k == "--profile-dir") o.profile_dir = need();
        else if (k == "--device") o.device = std::atoi(need());
        else if (k == "--tokens") o.tokens = parse_u32(need());
        else if (k == "--experts") o.experts = parse_u32(need());
        else if (k == "--ranks") o.ranks = parse_u32(need());
        else if (k == "--topk") o.topk = parse_u32(need());
        else if (k == "--shared") o.shared = parse_u32(need());
        else if (k == "--hidden") o.hidden = parse_u32(need());
        else if (k == "--intermediate") o.intermediate = parse_u32(need());
        else if (k == "--block-slots") o.block_slots = parse_u32(need());
        else if (k == "--ng") o.ng = parse_u32(need());
        else if (k == "--nw") o.nw = parse_u32(need());
        else if (k == "--ns") o.ns = parse_u32(need());
        else if (k == "--gmm-opt") o.gmm_opt = parse_u32(need());
        else if (k == "--w-slot-gap-us") o.w_slot_gap_us = parse_u32(need());
        else if (k == "--w-nblock-gap-us") o.w_nblock_gap_us = parse_u32(need());
        else if (k == "--w-mode") o.w_mode = need();
        else if (k == "--gmm-tile") o.gmm_tile = need();
        else if (k == "--l2-mode") o.l2_mode = need();
        else if (k == "--route") o.route = need();
        else if (k == "--pool-map") o.pool_map = need();
        else if (k == "--profile-modes") o.profile_modes = need();
        else if (k == "--warmup") o.warmup = std::atoi(need());
        else if (k == "--iters") o.iters = std::atoi(need());
        else if (k == "--verify") o.verify = std::atoi(need());
        else throw std::invalid_argument("unknown argument: " + k);
    }
    if (o.pool_map != "paired" && o.pool_map != "1to1-split" &&
        o.pool_map != "1to1-8w8s-dombal" && o.pool_map != "1to1-8w8s-sub01" &&
        o.pool_map != "1to1-interleave") {
        throw std::invalid_argument(
            "invalid --pool-map: " + o.pool_map +
            " (expected paired|1to1-split|1to1-8w8s-dombal|1to1-8w8s-sub01|1to1-interleave)");
    }
    if (o.profile_modes != "both" && o.profile_modes != "cold" && o.profile_modes != "hot") {
        throw std::invalid_argument("invalid --profile-modes: " + o.profile_modes +
                                    " (expected both|cold|hot)");
    }
    if (o.bench_bin.empty() || o.prof_bin.empty()) {
        throw std::invalid_argument("--bench-bin and --prof-bin are required");
    }
    if (o.ranks == 0u || o.experts % o.ranks != 0u) {
        throw std::invalid_argument("--experts must be divisible by --ranks");
    }
    if ((o.ng == 0u && o.nw == 0u && o.ns == 0u) ||
        o.ng > kMaxAICores || o.nw > kMaxAICores || o.ns > 16u) {
        throw std::invalid_argument("invalid pool sizes (ng<=32, nw<=32, ns<=16, sum>0)");
    }
    if (o.pool_map != "paired" && o.nw + o.ns > kMaxAICores &&
        !(o.nw == kMaxAICores && has_ext_disp(o) && o.ns == 1u)) {
        throw std::invalid_argument(
            "invalid pool sizes for non-paired pool_map: nw+ns<=32 (or nw=32 with ext_disp ns=1)");
    }
    if (o.pool_map == "1to1-interleave" && o.nw > 16u) {
        throw std::invalid_argument("invalid pool size for 1to1-interleave: nw<=16");
    }
    if (o.w_mode != "legacy" && o.w_mode != "resident6") {
        throw std::invalid_argument("invalid --w-mode: " + o.w_mode + " (expected legacy|resident6)");
    }
    if (o.gmm_tile != "m128n512" && o.gmm_tile != "m256n256" && o.gmm_tile != "native_m256n256") {
        throw std::invalid_argument("invalid --gmm-tile: " + o.gmm_tile +
                                    " (expected m128n512|m256n256|native_m256n256)");
    }
    if (o.l2_mode != "baseline" && o.l2_mode != "strict" &&
        o.l2_mode != "elastic" && o.l2_mode != "elastic-win") {
        throw std::invalid_argument("invalid --l2-mode: " + o.l2_mode +
                                    " (expected baseline|strict|elastic|elastic-win)");
    }
    if (o.route != "balanced" && o.route != "skewed" && o.route != "single-hot") {
        throw std::invalid_argument("invalid --route: " + o.route +
                                    " (expected balanced|skewed|single-hot)");
    }
    if (o.gmm_opt >= 65536u || o.w_slot_gap_us > 255u || o.w_nblock_gap_us > 255u) {
        throw std::invalid_argument("invalid pacing/opt range (gmm_opt<65536, w_gap<=255)");
    }
    if (o.warmup < 0 || o.iters <= 0) {
        throw std::invalid_argument("invalid warmup/iters");
    }
    return o;
}

// PoolMap builder supporting:
//   - "paired": legacy full5_distributed_host.cpp layout (W on AIC 0..7,16..23 sub=0; S on same AICs sub=1).
//   - "1to1-split": dual-domain 1-to-1 (W on AIC 0..7,16..23 sub=0; S on AIC 8..15,24..31 sub=0).
//   - "1to1-8w8s-dombal": 8W+8S per domain (sub=0), cross-domain lid balance.
//   - "1to1-8w8s-sub01": identical AIC/lid to 1to1-8w8s-dombal, W on sub=0 and S on sub=1.
//   - "1to1-interleave": even/odd AIC 1-to-1 with cross-domain lid balance (W on even, S on odd, sub=0).
PoolMap make_wgs_pool_map(const Options& o) {
    const uint32_t ng = o.ng;
    const uint32_t nw = o.nw;
    const uint32_t ns = o.ns;
    const std::string& mode = o.pool_map;
    const bool disp_only = has_ext_disp(o) && (ns == 1u);

    PoolMap pm{};
    for (uint32_t i = 0u; i < kMaxAICores; ++i) {
        pm.aic_pool[i] = kNone;
        pm.aic_local_id[i] = kNone;
    }
    for (uint32_t i = 0u; i < kMaxAIVCores; ++i) {
        pm.aiv_pool[i] = kNone;
        pm.aiv_local_id[i] = kNone;
    }
    pm.pool_size[static_cast<uint32_t>(PoolId::kG)] = ng;
    for (uint32_t i = 0u; i < ng; ++i) {
        pm.aic_pool[i] = static_cast<uint32_t>(PoolId::kG);
        pm.aic_local_id[i] = i;
    }
    auto place_aiv = [&](PoolId pid, uint32_t count, uint32_t base0, uint32_t base1, uint32_t sub) {
        const uint32_t half = count / 2u;
        uint32_t lid = 0u;
        for (uint32_t k = 0u; k < half; ++k) {
            pm.aiv_pool[2u * (base0 + k) + sub] = static_cast<uint32_t>(pid);
            pm.aiv_local_id[2u * (base0 + k) + sub] = lid++;
        }
        for (uint32_t k = 0u; k < count - half; ++k) {
            pm.aiv_pool[2u * (base1 + k) + sub] = static_cast<uint32_t>(pid);
            pm.aiv_local_id[2u * (base1 + k) + sub] = lid++;
        }
        pm.pool_size[static_cast<uint32_t>(pid)] = lid;
    };
    auto place_disp_aic31 = [&](uint32_t sub) {
        if (pm.aiv_pool[2u * 31u + sub] != kNone) {
            sub = 1u - sub;
        }
        const uint32_t aiv = 2u * 31u + sub;
        CHECK(pm.aiv_pool[aiv] == kNone);
        pm.aiv_pool[aiv] = static_cast<uint32_t>(PoolId::kS);
        pm.aiv_local_id[aiv] = 0u;
        pm.pool_size[static_cast<uint32_t>(PoolId::kS)] = 1u;
    };
    if (mode == "paired") {
        place_aiv(PoolId::kW, nw, 0u, 16u, 0u);
        if (disp_only) place_disp_aic31(1u);
        else place_aiv(PoolId::kS, ns, 0u, 16u, 1u);
    } else if (mode == "1to1-split") {
        place_aiv(PoolId::kW, nw, 0u, 16u, 0u);
        if (disp_only) place_disp_aic31(0u);
        else place_aiv(PoolId::kS, ns, 8u, 24u, 0u);
    } else if (mode == "1to1-8w8s-dombal" || mode == "1to1-8w8s-sub01") {
        const uint32_t s_sub = (mode == "1to1-8w8s-sub01") ? 1u : 0u;
        place_aiv(PoolId::kW, nw, 0u, 16u, 0u);
        if (disp_only) place_disp_aic31(s_sub);
        else place_aiv(PoolId::kS, ns, 8u, 24u, s_sub);
    } else if (mode == "1to1-interleave") {
        pm.pool_size[static_cast<uint32_t>(PoolId::kW)] = nw;
        for (uint32_t lid = 0u; lid < nw; ++lid) {
            const uint32_t dom = lid & 1u;
            const uint32_t k = lid >> 1u;
            const uint32_t aic = dom * 16u + 2u * k;
            pm.aiv_pool[2u * aic] = static_cast<uint32_t>(PoolId::kW);
            pm.aiv_local_id[2u * aic] = lid;
        }
        if (disp_only) {
            place_disp_aic31(0u);
        } else {
            pm.pool_size[static_cast<uint32_t>(PoolId::kS)] = ns;
            for (uint32_t lid = 0u; lid < ns; ++lid) {
                const uint32_t dom = lid & 1u;
                const uint32_t k = lid >> 1u;
                const uint32_t aic = dom * 16u + 2u * k + 1u;
                pm.aiv_pool[2u * aic] = static_cast<uint32_t>(PoolId::kS);
                pm.aiv_local_id[2u * aic] = lid;
            }
        }
    } else {
        throw std::invalid_argument("unknown pool_map mode: " + mode);
    }
    return pm;
}

void audit_and_print_pool_map(const PoolMap& pm, const Options& o) {
    uint32_t aic_2aiv = 0u;
    uint32_t aic_1aiv_w = 0u;
    uint32_t aic_1aiv_s = 0u;
    uint32_t aic_0aiv = 0u;
    uint32_t dom0_w = 0u, dom0_s = 0u, dom1_w = 0u, dom1_s = 0u;
    uint32_t disp_aic = kNone;
    const bool ext_disp = has_ext_disp(o);
    const bool disp_only = ext_disp && (o.ns == 1u);
    constexpr uint32_t kPW = static_cast<uint32_t>(PoolId::kW);
    constexpr uint32_t kPS = static_cast<uint32_t>(PoolId::kS);
    for (uint32_t aic = 0u; aic < kMaxAICores; ++aic) {
        const uint32_t p0 = pm.aiv_pool[2u * aic];
        const uint32_t p1 = pm.aiv_pool[2u * aic + 1u];
        const bool a0 = (p0 != kNone);
        const bool a1 = (p1 != kNone);
        const uint32_t active = (a0 ? 1u : 0u) + (a1 ? 1u : 0u);
        if (active == 2u) {
            ++aic_2aiv;
        } else if (active == 1u) {
            const uint32_t p = a0 ? p0 : p1;
            if (p == kPW) ++aic_1aiv_w;
            else if (p == kPS) ++aic_1aiv_s;
        } else {
            ++aic_0aiv;
        }
        const uint32_t dom = (aic < kMaxAICores / 2u) ? 0u : 1u;
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t p = pm.aiv_pool[2u * aic + sub];
            const uint32_t lid = pm.aiv_local_id[2u * aic + sub];
            if (p == kPW) {
                if (dom == 0u) ++dom0_w;
                else ++dom1_w;
            } else if (p == kPS) {
                if (dom == 0u) ++dom0_s;
                else ++dom1_s;
                if (ext_disp && lid == o.ns - 1u) disp_aic = aic;
            }
        }
    }
    CHECK(dom0_w + dom1_w == o.nw && dom0_s + dom1_s == o.ns);
    if (o.pool_map != "paired") {
        if (o.nw == kMaxAICores && disp_only) {
            CHECK(aic_2aiv == 1u && aic_1aiv_w == (kMaxAICores - 1u) &&
                  aic_1aiv_s == 0u && aic_0aiv == 0u);
        } else {
            CHECK(aic_2aiv == 0u && aic_1aiv_w == o.nw && aic_1aiv_s == o.ns);
            if (o.nw + o.ns == kMaxAICores) {
                CHECK(aic_0aiv == 0u);
            }
        }
    }
    if (ext_disp) {
        CHECK(disp_aic != kNone);
        std::printf("WGS_POOLMAP mode=%s mod=%s aic_2aiv=%u aic_1aiv_w=%u aic_1aiv_s=%u aic_0aiv=%u "
                    "dom0=(%uW,%uS) dom1=(%uW,%uS) disp_aic=%u\n",
                    o.pool_map.c_str(), active_module_tag(o).c_str(),
                    aic_2aiv, aic_1aiv_w, aic_1aiv_s, aic_0aiv,
                    dom0_w, dom0_s, dom1_w, dom1_s, disp_aic);
    } else {
        std::printf("WGS_POOLMAP mode=%s mod=%s aic_2aiv=%u aic_1aiv_w=%u aic_1aiv_s=%u aic_0aiv=%u "
                    "dom0=(%uW,%uS) dom1=(%uW,%uS) disp_aic=none\n",
                    o.pool_map.c_str(), active_module_tag(o).c_str(),
                    aic_2aiv, aic_1aiv_w, aic_1aiv_s, aic_0aiv,
                    dom0_w, dom0_s, dom1_w, dom1_s);
    }
}

inline float ue8m0_to_f32(uint8_t eb) {
    return (eb == 255u) ? 0.0f : std::ldexp(1.0f, static_cast<int>(eb) - 127);
}

inline uint8_t unpack_fp4_to_fp8(uint8_t n) {
    return static_cast<uint8_t>(((n & 8u) << 4) | ((n & 7u) << 2));
}

inline uint32_t mix_hash(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

inline uint8_t x_code_for(uint32_t rank, uint32_t token, uint32_t kb, uint32_t epoch) {
    static constexpr uint8_t kCodes[8] = {0x38u, 0x3cu, 0x40u, 0x34u, 0xb8u, 0xbcu, 0xc0u, 0xb4u};
    return kCodes[mix_hash(rank * 997u + token * 131u + kb * 17u + epoch * 37u) & 7u];
}

inline uint8_t x_sf_for(uint32_t rank, uint32_t token, uint32_t kb, uint32_t epoch) {
    return static_cast<uint8_t>(123u + (mix_hash(rank * 313u + token * 71u + kb * 29u + epoch * 13u) & 1u));
}

inline uint8_t w1_nibble_for(uint32_t global_e, uint32_t a, uint32_t is_up, uint32_t kb) {
    static constexpr uint8_t kNibbles[8] = {0x2u, 0x3u, 0x4u, 0x5u, 0xau, 0xbu, 0xcu, 0xdu};
    return kNibbles[mix_hash(global_e * 4099u + a * 257u + is_up * 101u + kb * 19u + 11u) & 7u];
}

inline uint8_t w1_sf_for(uint32_t global_e, uint32_t a, uint32_t is_up, uint32_t kb) {
    return static_cast<uint8_t>(124u + (mix_hash(global_e * 211u + a * 43u + is_up * 7u + kb * 5u) & 1u));
}

inline uint8_t w2_nibble_for(uint32_t global_e, uint32_t j, uint32_t a) {
    static constexpr uint8_t kNibbles[8] = {0x2u, 0x3u, 0x4u, 0x5u, 0xau, 0xbu, 0xcu, 0xdu};
    return kNibbles[mix_hash(global_e * 5003u + j * 193u + a * 23u + 73u) & 7u];
}

inline uint8_t w2_sf_for(uint32_t global_e, uint32_t j, uint32_t a) {
    return static_cast<uint8_t>(123u + (mix_hash(global_e * 307u + j * 53u + a * 11u) & 1u));
}

inline uint8_t sw1_fp8_for(uint32_t a, uint32_t is_up, uint32_t kb) {
    static constexpr uint8_t kCodes[8] = {0x38u, 0x3cu, 0x34u, 0x30u, 0xb8u, 0xbcu, 0xb4u, 0xb0u};
    return kCodes[mix_hash(0x51a7u + a * 151u + is_up * 67u + kb * 29u) & 7u];
}

inline uint8_t sw1_sf_for(uint32_t a, uint32_t is_up, uint32_t kb) {
    return static_cast<uint8_t>(118u + (mix_hash(0x2201u + a * 31u + is_up * 13u + kb * 7u) & 1u));
}

inline uint8_t sw2_fp8_for(uint32_t j, uint32_t a) {
    static constexpr uint8_t kCodes[8] = {0x38u, 0x3cu, 0x34u, 0x30u, 0xb8u, 0xbcu, 0xb4u, 0xb0u};
    return kCodes[mix_hash(0x9b31u + j * 179u + a * 37u) & 7u];
}

inline uint8_t sw2_sf_for(uint32_t j, uint32_t a) {
    return static_cast<uint8_t>(117u + (mix_hash(0x4403u + j * 41u + a * 17u) & 1u));
}

inline float topk_weight_for(uint32_t rank, uint32_t token, uint32_t p_idx, uint32_t P) {
    const float base = 0.5f + 0.125f * static_cast<float>((rank + token + p_idx) % 5u);
    return base / static_cast<float>(P);
}

void fill_local_weights(
    const ShapeConfig& sh,
    std::vector<uint8_t>& w4_l1, std::vector<uint16_t>& wsf_l1,
    std::vector<uint8_t>& w4_l2, std::vector<uint16_t>& wsf_l2,
    std::vector<uint8_t>& shared_w1, std::vector<uint16_t>& shared_wsf1,
    std::vector<uint8_t>& shared_w2, std::vector<uint16_t>& shared_wsf2
) {
    const uint32_t L = sh.local_experts();
    const uint32_t H = sh.hidden;
    const uint32_t I = sh.intermediate_hidden;
    const uint32_t F = sh.num_shared_experts;
    const uint32_t a_routed = sh.a_routed();
    const uint32_t num_kb = H / kBlockK;
    const uint32_t O = sh.num_z_slices();

    w4_l1.assign(static_cast<size_t>(L) * I * H, 0u);
    wsf_l1.assign(static_cast<size_t>(L) * a_routed * (H / 64u) * kBlockN, 0u);
    w4_l2.assign(static_cast<size_t>(L) * H * (I / 2u), 0u);
    wsf_l2.assign(static_cast<size_t>(L) * O * (I / 64u) * kBlockN, 0u);

    constexpr uint32_t kHalfN = kBlockN / 2u;
    constexpr uint32_t kK32PerSlice = kHalfN / kMxGroupSize;
    constexpr uint32_t kSfPerSlice = kHalfN / kMxSfDivisor;

    for (uint32_t le = 0u; le < L; ++le) {
        const uint32_t global_e = sh.rank * L + le;
        uint8_t* w1_exp = w4_l1.data() + w4_l1_expert_byte_offset(le, H, I);
        for (uint32_t a = 0u; a < a_routed; ++a) {
            for (uint32_t kb = 0u; kb < num_kb; ++kb) {
                const uint8_t n_gate = w1_nibble_for(global_e, a, 0u, kb);
                const uint8_t n_up = w1_nibble_for(global_e, a, 1u, kb);
                const uint8_t b_gate = static_cast<uint8_t>((n_gate & 0x0fu) | ((n_gate & 0x0fu) << 4));
                const uint8_t b_up = static_cast<uint8_t>((n_up & 0x0fu) | ((n_up & 0x0fu) << 4));
                for (uint32_t g32 = 0u; g32 < (kBlockK / kMxGroupSize); ++g32) {
                    uint8_t* slice = w1_exp + w4_k32_slice_byte_offset(a, kb * (kBlockK / kMxGroupSize) + g32, H);
                    std::memset(slice, b_gate, kHalfN * 16u);
                    std::memset(slice + kHalfN * 16u, b_up, kHalfN * 16u);
                }
                const uint8_t sf_g = w1_sf_for(global_e, a, 0u, kb);
                const uint8_t sf_u = w1_sf_for(global_e, a, 1u, kb);
                const uint16_t pack_g = static_cast<uint16_t>(sf_g) | (static_cast<uint16_t>(sf_g) << 8);
                const uint16_t pack_u = static_cast<uint16_t>(sf_u) | (static_cast<uint16_t>(sf_u) << 8);
                for (uint32_t p64 = 0u; p64 < (kBlockK / kMxSfDivisor); ++p64) {
                    uint16_t* row = wsf_l1.data() + wsf_slice_elem_offset(le, a_routed, H, a, kb * (kBlockK / kMxSfDivisor) + p64);
                    std::fill(row, row + kHalfN, pack_g);
                    std::fill(row + kHalfN, row + kBlockN, pack_u);
                }
            }
        }

        uint8_t* w2_exp = w4_l2.data() + w4_l2_expert_byte_offset(le, H, I);
        for (uint32_t j = 0u; j < O; ++j) {
            for (uint32_t a = 0u; a < a_routed; ++a) {
                const uint8_t nib = w2_nibble_for(global_e, j, a);
                const uint8_t b = static_cast<uint8_t>((nib & 0x0fu) | ((nib & 0x0fu) << 4));
                for (uint32_t g32 = 0u; g32 < kK32PerSlice; ++g32) {
                    uint8_t* slice = w2_exp + w4_k32_slice_byte_offset(j, a * kK32PerSlice + g32, I);
                    std::memset(slice, b, kBlockN * 16u);
                }
                const uint8_t sf = w2_sf_for(global_e, j, a);
                const uint16_t pack = static_cast<uint16_t>(sf) | (static_cast<uint16_t>(sf) << 8);
                for (uint32_t p64 = 0u; p64 < kSfPerSlice; ++p64) {
                    uint16_t* row = wsf_l2.data() + wsf_slice_elem_offset(le, O, I, j, a * kSfPerSlice + p64);
                    std::fill(row, row + kBlockN, pack);
                }
            }
        }
    }

    if (F > 0u) {
        const uint32_t J_s = sh.shared_intermediate();
        const uint32_t a_shared = sh.a_shared();
        shared_w1.assign(static_cast<size_t>(F) * 2u * I * H, 0u);
        shared_wsf1.assign(static_cast<size_t>(a_shared) * (H / 64u) * kBlockN, 0u);
        shared_w2.assign(static_cast<size_t>(F) * I * H, 0u);
        shared_wsf2.assign(static_cast<size_t>(O) * (J_s / 64u) * kBlockN, 0u);

        for (uint32_t a = 0u; a < a_shared; ++a) {
            for (uint32_t kb = 0u; kb < num_kb; ++kb) {
                const uint8_t c_g = sw1_fp8_for(a, 0u, kb);
                const uint8_t c_u = sw1_fp8_for(a, 1u, kb);
                uint8_t* wt = shared_w1.data() + weight_tile_byte_offset(a, kb, H);
                for (uint32_t g32 = 0u; g32 < (kBlockK / kMxGroupSize); ++g32) {
                    uint8_t* wg = wt + static_cast<uint64_t>(g32) * kBlockN * 32u;
                    std::memset(wg, c_g, kHalfN * 32u);
                    std::memset(wg + kHalfN * 32u, c_u, kHalfN * 32u);
                }
                const uint8_t sf_g = sw1_sf_for(a, 0u, kb);
                const uint8_t sf_u = sw1_sf_for(a, 1u, kb);
                const uint16_t pack_g = static_cast<uint16_t>(sf_g) | (static_cast<uint16_t>(sf_g) << 8);
                const uint16_t pack_u = static_cast<uint16_t>(sf_u) | (static_cast<uint16_t>(sf_u) << 8);
                for (uint32_t p64 = 0u; p64 < (kBlockK / kMxSfDivisor); ++p64) {
                    uint16_t* row = shared_wsf1.data() + wsf_slice_elem_offset(0u, a_shared, H, a, kb * (kBlockK / kMxSfDivisor) + p64);
                    std::fill(row, row + kHalfN, pack_g);
                    std::fill(row + kHalfN, row + kBlockN, pack_u);
                }
            }
        }
        for (uint32_t j = 0u; j < O; ++j) {
            for (uint32_t a = 0u; a < a_shared; ++a) {
                const uint8_t code = sw2_fp8_for(j, a);
                for (uint32_t g32 = 0u; g32 < kK32PerSlice; ++g32) {
                    uint8_t* wt = shared_w2.data() + weight_k32_byte_offset(j, a * kK32PerSlice + g32, J_s);
                    std::memset(wt, code, static_cast<size_t>(kBlockN) * 32u);
                }
                const uint8_t sf = sw2_sf_for(j, a);
                const uint16_t pack = static_cast<uint16_t>(sf) | (static_cast<uint16_t>(sf) << 8);
                for (uint32_t p64 = 0u; p64 < kSfPerSlice; ++p64) {
                    uint16_t* row = shared_wsf2.data() + wsf_slice_elem_offset(0u, O, J_s, j, a * kSfPerSlice + p64);
                    std::fill(row, row + kBlockN, pack);
                }
            }
        }
    }
}

void eval_row_gu_and_x2(
    const ShapeConfig& sh, float clamp_val, uint32_t epoch, uint32_t tok,
    bool is_shared, uint32_t global_e, float alpha,
    std::vector<uint16_t>& gate_bf16, std::vector<uint16_t>& up_bf16,
    std::vector<uint8_t>& x2_code, std::vector<uint8_t>& sf2_byte
) {
    const uint32_t H = sh.hidden;
    const uint32_t num_kb = H / kBlockK;
    const uint32_t num_a = is_shared ? sh.a_shared() : sh.a_routed();

    std::vector<float> x_kb(num_kb);
    for (uint32_t kb = 0u; kb < num_kb; ++kb) {
        x_kb[kb] = e4m3fn_to_f32(x_code_for(0u, tok, kb, epoch)) *
                   ue8m0_to_f32(x_sf_for(0u, tok, kb, epoch));
    }

    gate_bf16.assign(num_a, 0u);
    up_bf16.assign(num_a, 0u);
    x2_code.assign(num_a, 0u);
    sf2_byte.assign(num_a, 0u);
    for (uint32_t a = 0u; a < num_a; ++a) {
        float acc_g = 0.0f, acc_u = 0.0f;
        for (uint32_t kb = 0u; kb < num_kb; ++kb) {
            float wg = 0.0f, wu = 0.0f;
            if (is_shared) {
                wg = e4m3fn_to_f32(sw1_fp8_for(a, 0u, kb)) * ue8m0_to_f32(sw1_sf_for(a, 0u, kb));
                wu = e4m3fn_to_f32(sw1_fp8_for(a, 1u, kb)) * ue8m0_to_f32(sw1_sf_for(a, 1u, kb));
            } else {
                wg = e4m3fn_to_f32(unpack_fp4_to_fp8(w1_nibble_for(global_e, a, 0u, kb))) *
                     ue8m0_to_f32(w1_sf_for(global_e, a, 0u, kb));
                wu = e4m3fn_to_f32(unpack_fp4_to_fp8(w1_nibble_for(global_e, a, 1u, kb))) *
                     ue8m0_to_f32(w1_sf_for(global_e, a, 1u, kb));
            }
            acc_g += 256.0f * x_kb[kb] * wg;
            acc_u += 256.0f * x_kb[kb] * wu;
        }
        gate_bf16[a] = f32_to_bf16_rne(acc_g);
        up_bf16[a] = f32_to_bf16_rne(acc_u);
        float gate = bf16_to_f32(gate_bf16[a]);
        float up = bf16_to_f32(up_bf16[a]);
        if (gate > clamp_val) gate = clamp_val;
        if (up > clamp_val) up = clamp_val;
        if (up < -clamp_val) up = -clamp_val;
        const float sw_val = (gate / (1.0f + std::exp(-gate))) * up;
        const float zval = is_shared ? sw_val : (sw_val * alpha);
        float inv_s = 1.0f;
        sf2_byte[a] = compute_ue8m0_scale(std::fabs(zval), inv_s);
        x2_code[a] = f32_to_e4m3fn_rn_sat(zval * inv_s);
    }
}

void eval_expert_slices(
    const ShapeConfig& sh, float clamp_val, uint32_t epoch, uint32_t tok,
    bool is_shared, uint32_t global_e, float alpha, std::vector<float>& out_slices
) {
    const uint32_t num_a = is_shared ? sh.a_shared() : sh.a_routed();
    const uint32_t O = sh.num_z_slices();
    std::vector<uint16_t> gate_bf16, up_bf16;
    std::vector<uint8_t> x2_code, sf2_byte;
    eval_row_gu_and_x2(sh, clamp_val, epoch, tok, is_shared, global_e, alpha,
                       gate_bf16, up_bf16, x2_code, sf2_byte);

    std::vector<float> x2_a(num_a, 0.0f);
    for (uint32_t a = 0u; a < num_a; ++a) {
        x2_a[a] = e4m3fn_to_f32(x2_code[a]) * ue8m0_to_f32(sf2_byte[a]);
    }

    out_slices.assign(O, 0.0f);
    for (uint32_t j = 0u; j < O; ++j) {
        float acc = 0.0f;
        for (uint32_t a = 0u; a < num_a; ++a) {
            float w2 = 0.0f;
            if (is_shared) {
                w2 = e4m3fn_to_f32(sw2_fp8_for(j, a)) * ue8m0_to_f32(sw2_sf_for(j, a));
            } else {
                w2 = e4m3fn_to_f32(unpack_fp4_to_fp8(w2_nibble_for(global_e, j, a))) *
                     ue8m0_to_f32(w2_sf_for(global_e, j, a));
            }
            acc += static_cast<float>(kBlockN / 2u) * x2_a[a] * w2;
        }
        out_slices[j] = bf16_to_f32(f32_to_bf16_rne(acc));
    }
}

struct BlockSpec {
    uint32_t kind;
    uint32_t expert;
    uint32_t first;
    uint32_t valid;
};

struct DeviceContext {
    RunConfig host_cfg{};
    RunConfig dev_cfg{};
    std::vector<BlockSpec> blocks;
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
    void* d_flush = nullptr;
    void* d_sig_template = nullptr;
    void* d_prof = nullptr;

    void allocate(const Options& o, bool with_timing) {
        const uint32_t L = o.experts / o.ranks;
        ShapeConfig sh{};
        sh.num_ranks = o.ranks;
        sh.rank = 0u;
        sh.num_experts = o.experts;
        sh.num_shared_experts = o.shared;
        sh.num_tokens = o.tokens;
        sh.num_max_tokens_per_rank = o.tokens;
        sh.num_topk = o.topk;
        sh.hidden = o.hidden;
        sh.intermediate_hidden = o.intermediate;
        sh.num_block_slots = o.block_slots;

        PoolPrivateSizes priv{};
        const uint32_t max_n_slices = std::max(sh.a_max(), sh.num_z_slices());
        const uint32_t g_opt_flag = (o.gmm_tile == "m256n256") ? kOptGmmM256N256Bit : 0u;
        priv.g_private_bytes = gmm_private_bytes_for_opt(o.block_slots, L, max_n_slices, g_opt_flag);
        const uint32_t nw_eff = (o.nw > 0u) ? o.nw : 16u;
        priv.w_private_bytes = w::required_w_private_bytes(nw_eff, with_timing);
        priv.s_private_bytes = kSwigluPrivateSyncBytes;

        RegionTable rt{};
        CHECK(build_region_table(sh, priv, rt));

        h_ws.assign(static_cast<size_t>(rt.total_bytes), 0u);
        ACL_CHECK(aclrtMalloc(&d_ws, static_cast<size_t>(rt.total_bytes), ACL_MEM_MALLOC_HUGE_FIRST));

        const size_t x_bytes = static_cast<size_t>(o.tokens) * o.hidden;
        const size_t xsf_elems = static_cast<size_t>(o.tokens) * (o.hidden / 64u);
        h_input_x.assign(x_bytes, 0u);
        h_input_x_sf.assign(xsf_elems, 0x7f7fu);
        ACL_CHECK(aclrtMalloc(&d_input_x, x_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
        ACL_CHECK(aclrtMalloc(&d_input_x_sf, xsf_elems * 2u, ACL_MEM_MALLOC_HUGE_FIRST));

        fill_local_weights(sh, h_w4_l1, h_wsf_l1, h_w4_l2, h_wsf_l2,
                           h_shared_w1, h_shared_wsf1, h_shared_w2, h_shared_wsf2);
        if (o.nw == 0u && o.ng > 0u) {
            CHECK(h_w4_l1.size() * 2u == rt.w1_pool.bytes);
            CHECK(h_w4_l2.size() * 2u == rt.w2_pool.bytes);
            uint8_t* w1_dst = h_ws.data() + rt.w1_pool.offset;
            for (size_t i = 0u; i < h_w4_l1.size(); ++i) {
                w1_dst[2u * i] = unpack_fp4_to_fp8(h_w4_l1[i] & 0x0fu);
                w1_dst[2u * i + 1u] = unpack_fp4_to_fp8((h_w4_l1[i] >> 4) & 0x0fu);
            }
            uint8_t* w2_dst = h_ws.data() + rt.w2_pool.offset;
            for (size_t i = 0u; i < h_w4_l2.size(); ++i) {
                w2_dst[2u * i] = unpack_fp4_to_fp8(h_w4_l2[i] & 0x0fu);
                w2_dst[2u * i + 1u] = unpack_fp4_to_fp8((h_w4_l2[i] >> 4) & 0x0fu);
            }
        }
        ACL_CHECK(aclrtMalloc(&d_w4_l1, h_w4_l1.size(), ACL_MEM_MALLOC_HUGE_FIRST));
        ACL_CHECK(aclrtMalloc(&d_wsf_l1, h_wsf_l1.size() * 2u, ACL_MEM_MALLOC_HUGE_FIRST));
        ACL_CHECK(aclrtMalloc(&d_w4_l2, h_w4_l2.size(), ACL_MEM_MALLOC_HUGE_FIRST));
        ACL_CHECK(aclrtMalloc(&d_wsf_l2, h_wsf_l2.size() * 2u, ACL_MEM_MALLOC_HUGE_FIRST));
        if (o.shared > 0u) {
            ACL_CHECK(aclrtMalloc(&d_shared_w1, h_shared_w1.size(), ACL_MEM_MALLOC_HUGE_FIRST));
            ACL_CHECK(aclrtMalloc(&d_shared_wsf1, h_shared_wsf1.size() * 2u, ACL_MEM_MALLOC_HUGE_FIRST));
            ACL_CHECK(aclrtMalloc(&d_shared_w2, h_shared_w2.size(), ACL_MEM_MALLOC_HUGE_FIRST));
            ACL_CHECK(aclrtMalloc(&d_shared_wsf2, h_shared_wsf2.size() * 2u, ACL_MEM_MALLOC_HUGE_FIRST));
        }

        ACL_CHECK(aclrtMalloc(&d_flush, kColdL2FlushBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        ACL_CHECK(aclrtMalloc(&d_sig_template, static_cast<size_t>(rt.local_signal_zero_bytes), ACL_MEM_MALLOC_HUGE_FIRST));
        if (with_timing) {
            ACL_CHECK(aclrtMalloc(&d_prof, sizeof(full5_profile::Full5ProfileBuffer), ACL_MEM_MALLOC_HUGE_FIRST));
        }

        // Configurable EP-geometry Dispatch snapshot:
        //   b = 0..shared_blocks-1: shared zero-copy
        //   b = shared_blocks..total_blocks-1: routed blocks under balanced | skewed | single-hot
        blocks.clear();
        const uint32_t sh_blocks = (o.shared > 0u) ? ((o.tokens + kBlockM - 1u) / kBlockM) : 0u;
        for (uint32_t k = 0u; k < sh_blocks; ++k) {
            const uint32_t first = k * kBlockM;
            const uint32_t valid = std::min<uint32_t>(kBlockM, o.tokens - first);
            blocks.push_back({static_cast<uint32_t>(BlockKind::kShared), kNone, first, valid});
        }
        const uint32_t total_routed_rows = o.tokens * o.topk;
        std::vector<uint32_t> rows_per_exp(L, 0u);
        if (o.route == "balanced") {
            const uint32_t base = total_routed_rows / L;
            const uint32_t rem = total_routed_rows % L;
            for (uint32_t e = 0u; e < L; ++e) rows_per_exp[e] = base + (e < rem ? 1u : 0u);
        } else if (o.route == "skewed") {
            // 50% on e=0, 25% on e=1, remaining split across e=2..L-1 (tests odd tails & skew)
            uint32_t rem = total_routed_rows;
            rows_per_exp[0] = (L >= 1u) ? (total_routed_rows / 2u) : 0u;
            rem -= rows_per_exp[0];
            if (L >= 2u) {
                rows_per_exp[1] = total_routed_rows / 4u;
                rem -= rows_per_exp[1];
            }
            if (L > 2u) {
                const uint32_t tail_base = rem / (L - 2u);
                const uint32_t tail_rem = rem % (L - 2u);
                for (uint32_t e = 2u; e < L; ++e) {
                    rows_per_exp[e] = tail_base + ((e - 2u) < tail_rem ? 1u : 0u);
                }
            } else if (L > 0u) {
                rows_per_exp[0] += rem;
            }
        } else {
            // single-hot: 100% routed rows on expert 0 (tests extreme single-expert M scaling)
            rows_per_exp[0] = total_routed_rows;
        }
        for (uint32_t e = 0u; e < L; ++e) {
            for (uint32_t first = 0u; first < rows_per_exp[e]; first += kBlockM) {
                const uint32_t valid = std::min<uint32_t>(kBlockM, rows_per_exp[e] - first);
                blocks.push_back({static_cast<uint32_t>(BlockKind::kRouted), e, first, valid});
            }
        }
        CHECK(blocks.size() <= o.block_slots);

        uint32_t l2_bits = 0u;
        if (o.l2_mode == "strict") l2_bits = kOptL2HalfStrictBit;
        else if (o.l2_mode == "elastic") l2_bits = kOptL2HalfElasticBit;
        else if (o.l2_mode == "elastic-win") l2_bits = kOptL2HalfElasticBit | kOptL2WindowSwigluHalfBit;

        host_cfg = RunConfig{};
        host_cfg.protocol_version = kProtocolVersion;
        host_cfg.epoch = 1u;
        host_cfg.flags = 0u;
        host_cfg.shape = sh;
        host_cfg.pool_map = make_wgs_pool_map(o);
        host_cfg.regions = rt;
        host_cfg.workspace_base = reinterpret_cast<uint64_t>(h_ws.data());
        host_cfg.workspace_bytes = rt.total_bytes;
        host_cfg.activation_clamp = 7.0f;
        host_cfg.output_is_fp32 = 0u;
        host_cfg.gmm_deferred_fix_publish = (o.gmm_opt & 1u) ? 1u : 0u;
        host_cfg.gmm_dynamic_l2_evict = (o.gmm_opt & 2u) ? 1u : 0u;
        host_cfg.reserved = (o.gmm_opt & ~3u) | l2_bits |
                            ((o.w_mode == "resident6") ? kOptWResident6Bit : 0u) |
                            ((o.gmm_tile == "m256n256") ? kOptGmmM256N256Bit : 0u) |
                            ((o.w_slot_gap_us & 0xffu) << 16u) |
                            ((o.w_nblock_gap_us & 0xffu) << 24u);

        dev_cfg = host_cfg;
        dev_cfg.workspace_base = reinterpret_cast<uint64_t>(d_ws);
        dev_cfg.input_x = reinterpret_cast<uint64_t>(d_input_x);
        dev_cfg.input_x_sf = reinterpret_cast<uint64_t>(d_input_x_sf);
        dev_cfg.w4_l1 = reinterpret_cast<uint64_t>(d_w4_l1);
        dev_cfg.wsf_l1 = reinterpret_cast<uint64_t>(d_wsf_l1);
        dev_cfg.w4_l2 = reinterpret_cast<uint64_t>(d_w4_l2);
        dev_cfg.wsf_l2 = reinterpret_cast<uint64_t>(d_wsf_l2);
        if (o.shared > 0u) {
            dev_cfg.shared_w1 = reinterpret_cast<uint64_t>(d_shared_w1);
            dev_cfg.shared_wsf1 = reinterpret_cast<uint64_t>(d_shared_wsf1);
            dev_cfg.shared_w2 = reinterpret_cast<uint64_t>(d_shared_w2);
            dev_cfg.shared_wsf2 = reinterpret_cast<uint64_t>(d_shared_wsf2);
        }
        if (with_timing) {
            dev_cfg.gmm_trace_buf = reinterpret_cast<uint64_t>(d_prof) +
                                    offsetof(full5_profile::Full5ProfileBuffer, gmm_trace);
        }

        const uint32_t req_mask = (o.nw > 0u ? pool_mask(PoolId::kW) : 0u) |
                                  (o.ng > 0u ? pool_mask(PoolId::kG) : 0u) |
                                  (o.ns > 0u ? pool_mask(PoolId::kS) : 0u);
        validate_run_config(dev_cfg, false, req_mask);
    }

    void prepare_epoch(uint32_t epoch, const Options& o) {
        host_cfg.epoch = epoch;
        dev_cfg.epoch = epoch;
        const auto& sh = host_cfg.shape;
        const uint32_t H = sh.hidden;
        const uint32_t num_kb = H / kBlockK;
        const uint32_t L = sh.local_experts();
        const uint32_t B = sh.num_block_slots;
        const uint32_t P = sh.num_topk;
        const uint32_t Amax = sh.a_max();
        const uint32_t Jmax = sh.j_max();
        const uint32_t sw_n = sw_worker_count(o);
        const bool prefill_x2 = (o.ng > 0u && sw_n == 0u);
        const bool prefill_gu = (o.ng == 0u && sw_n > 0u);

        // Fill external input_x / input_x_sf deterministically for shared zero-copy.
        for (uint32_t tok = 0u; tok < sh.num_tokens; ++tok) {
            uint8_t* xr = h_input_x.data() + static_cast<size_t>(tok) * H;
            uint16_t* xsr = h_input_x_sf.data() + static_cast<size_t>(tok) * (H / 64u);
            for (uint32_t kb = 0u; kb < num_kb; ++kb) {
                const uint8_t xc = x_code_for(0u, tok, kb, epoch);
                const uint8_t xs = x_sf_for(0u, tok, kb, epoch);
                const uint16_t pack = static_cast<uint16_t>(xs) | (static_cast<uint16_t>(xs) << 8);
                std::memset(xr + kb * kBlockK, xc, kBlockK);
                std::fill(xsr + kb * 4u, xsr + kb * 4u + 4u, pack);
            }
        }

        zero_local_signals_host(h_ws.data(), host_cfg.regions);
        uint16_t* gu_ws = region_ptr<uint16_t>(host_cfg.workspace_base, host_cfg.regions.gu, 0u);
        uint8_t* x2_ws = region_ptr<uint8_t>(host_cfg.workspace_base, host_cfg.regions.x2, 0u);
        uint8_t* sf2_ws = region_ptr<uint8_t>(host_cfg.workspace_base, host_cfg.regions.sf2, 0u);
        std::vector<uint16_t> gate_bf16, up_bf16;
        std::vector<uint8_t> x2_code, sf2_byte;
        std::vector<uint32_t> ecnt(L, 0u);
        for (uint32_t b = 0u; b < blocks.size(); ++b) {
            const auto& sp = blocks[b];
            const uint32_t s = block_slot(b, B);
            const uint32_t g = block_gen(b, B);
            const bool is_shared = (sp.kind == static_cast<uint32_t>(BlockKind::kShared));
            const uint32_t num_a = is_shared ? sh.a_shared() : sh.a_routed();
            auto* blk = block_desc_ptr(host_cfg.workspace_base + host_cfg.regions.block_desc.offset, s);
            blk->epoch = epoch;
            blk->b = b;
            blk->kind = sp.kind;
            blk->expert = sp.expert;
            blk->first = sp.first;
            blk->valid = sp.valid;

            auto* rows = row_desc_ptr(host_cfg.workspace_base, host_cfg.regions, s, 0u);
            if (is_shared) {
                // Poison X1[s] to prove shared blocks read input_x zero-copy.
                std::memset(region_ptr<uint8_t>(host_cfg.workspace_base, host_cfg.regions.x1,
                                                static_cast<uint64_t>(s) * kBlockM * H),
                            0x77, static_cast<size_t>(kBlockM) * H);
                for (uint32_t m = 0u; m < sp.valid; ++m) {
                    rows[m].src_rank = 0u;
                    rows[m].token = sp.first + m;
                    rows[m].topk_pos = kNone;
                    rows[m].return_id = kNone;
                    rows[m].alpha = 1.0f;
                }
            } else {
                ++ecnt[sp.expert];
                for (uint32_t m = 0u; m < sp.valid; ++m) {
                    const uint32_t row_tok = (sp.first + m) % sh.num_tokens;
                    const uint32_t p_idx = sp.expert % P;
                    rows[m].src_rank = 0u;
                    rows[m].token = row_tok;
                    rows[m].topk_pos = p_idx;
                    rows[m].return_id = b * kBlockM + m;
                    rows[m].alpha = topk_weight_for(0u, row_tok, p_idx, P);
                    uint8_t* xr = region_ptr<uint8_t>(host_cfg.workspace_base, host_cfg.regions.x1,
                                                      x1_byte_offset(s, m, 0u, H));
                    uint16_t* xsr = region_ptr<uint16_t>(host_cfg.workspace_base, host_cfg.regions.sf1,
                                                         sf1_elem_offset(s, m, 0u, H) * sizeof(uint16_t));
                    for (uint32_t kb = 0u; kb < num_kb; ++kb) {
                        const uint8_t xc = x_code_for(0u, row_tok, kb, epoch);
                        const uint8_t xs = x_sf_for(0u, row_tok, kb, epoch);
                        const uint16_t pack = static_cast<uint16_t>(xs) | (static_cast<uint16_t>(xs) << 8);
                        std::memset(xr + kb * kBlockK, xc, kBlockK);
                        std::fill(xsr + kb * 4u, xsr + kb * 4u + 4u, pack);
                    }
                }
            }
            if (prefill_x2 || prefill_gu) {
                for (uint32_t m = 0u; m < sp.valid; ++m) {
                    const uint32_t tok = is_shared ? (sp.first + m) : ((sp.first + m) % sh.num_tokens);
                    const float alpha = is_shared ? 1.0f : topk_weight_for(0u, tok, sp.expert % P, P);
                    eval_row_gu_and_x2(sh, host_cfg.activation_clamp, epoch, tok, is_shared, sp.expert, alpha,
                                       gate_bf16, up_bf16, x2_code, sf2_byte);
                    if (prefill_x2) {
                        for (uint32_t a = 0u; a < num_a; ++a) {
                            std::memset(x2_ws + x2_byte_offset(s, m, a, 0u, Jmax), x2_code[a], kBlockN / 2u);
                            const uint16_t packed = static_cast<uint16_t>(sf2_byte[a]) |
                                                    (static_cast<uint16_t>(sf2_byte[a]) << 8);
                            for (uint32_t p = 0u; p < (kBlockN / 2u) / kMxSfDivisor; ++p) {
                                std::memcpy(sf2_ws + sf2_byte_offset(s, a, p, m, Jmax), &packed, sizeof(packed));
                            }
                        }
                    }
                    if (prefill_gu) {
                        for (uint32_t a = 0u; a < num_a; ++a) {
                            uint16_t* row = gu_ws + gu_elem_offset(s, a, m, 0u, Amax);
                            std::fill(row, row + (kBlockN / 2u), gate_bf16[a]);
                            std::fill(row + (kBlockN / 2u), row + kBlockN, up_bf16[a]);
                        }
                    }
                }
                if (prefill_x2) {
                    for (uint32_t a = 0u; a < num_a; ++a) {
                        *signal_ptr(host_cfg.workspace_base, host_cfg.regions.act_ready,
                                    act_ready_flat_idx(s, a, Amax)) = g;
                    }
                }
                if (prefill_gu) {
                    for (uint32_t a = 0u; a < num_a; ++a) {
                        *signal_ptr(host_cfg.workspace_base, host_cfg.regions.gu_ready,
                                    gu_ready_flat_idx(s, a, Amax)) = g;
                    }
                }
            }
            *signal_ptr(host_cfg.workspace_base, host_cfg.regions.plan_ready, s) = g;
            *signal_ptr(host_cfg.workspace_base, host_cfg.regions.x_ready, s) = g;
        }
        for (uint32_t e = 0u; e < L; ++e) {
            auto* ec = expert_count_slot_ptr(host_cfg.workspace_base, host_cfg.regions, e);
            ec->count = ecnt[e];
            ec->ready_epoch = epoch;
        }
        if (o.nw == 0u && o.ng > 0u) {
            for (uint32_t e = 0u; e < L; ++e) {
                *signal_ptr(host_cfg.workspace_base, host_cfg.regions.w1_ready, e) = 1u;
                *signal_ptr(host_cfg.workspace_base, host_cfg.regions.w2_ready, e) = 1u;
            }
            *signal_ptr(host_cfg.workspace_base, host_cfg.regions.w_end, 0u) = epoch;
        }
        if (prefill_x2) {
            *signal_ptr(host_cfg.workspace_base, host_cfg.regions.s_end, 0u) = epoch;
        }
        *signal_ptr(host_cfg.workspace_base, host_cfg.regions.nblocks, 0u) = static_cast<uint32_t>(blocks.size());
        *signal_ptr(host_cfg.workspace_base, host_cfg.regions.d_end, 0u) = epoch;
    }

    void upload_static(aclrtStream stream) {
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

    void upload_epoch(aclrtStream stream) {
        ACL_CHECK(aclrtMemcpyAsync(d_ws, h_ws.size(), h_ws.data(), h_ws.size(),
                                   ACL_MEMCPY_HOST_TO_DEVICE, stream));
        ACL_CHECK(aclrtMemcpyAsync(d_input_x, h_input_x.size(), h_input_x.data(), h_input_x.size(),
                                   ACL_MEMCPY_HOST_TO_DEVICE, stream));
        ACL_CHECK(aclrtMemcpyAsync(d_input_x_sf, h_input_x_sf.size() * 2u, h_input_x_sf.data(),
                                   h_input_x_sf.size() * 2u, ACL_MEMCPY_HOST_TO_DEVICE, stream));
        const uint64_t off = host_cfg.regions.local_signal_zero_begin;
        const uint64_t len = host_cfg.regions.local_signal_zero_bytes;
        ACL_CHECK(aclrtMemcpyAsync(d_sig_template, len, h_ws.data() + off, len,
                                   ACL_MEMCPY_HOST_TO_DEVICE, stream));
        ACL_CHECK(aclrtSynchronizeStream(stream));
    }

    void reset_signals_device(aclrtStream stream) {
        const uint64_t off = host_cfg.regions.local_signal_zero_begin;
        const uint64_t len = host_cfg.regions.local_signal_zero_bytes;
        ACL_CHECK(aclrtMemcpyAsync(static_cast<uint8_t*>(d_ws) + off, len, d_sig_template, len,
                                   ACL_MEMCPY_DEVICE_TO_DEVICE, stream));
    }

    void download_signals(aclrtStream stream) {
        const uint64_t off = host_cfg.regions.local_signal_zero_begin;
        const uint64_t len = host_cfg.regions.local_signal_zero_bytes;
        ACL_CHECK(aclrtMemcpyAsync(h_ws.data() + off, len, static_cast<uint8_t*>(d_ws) + off, len,
                                   ACL_MEMCPY_DEVICE_TO_HOST, stream));
        ACL_CHECK(aclrtSynchronizeStream(stream));
    }

    void download_z_and_signals(aclrtStream stream) {
        const auto& zr = host_cfg.regions.z;
        ACL_CHECK(aclrtMemcpyAsync(h_ws.data() + zr.offset, zr.bytes,
                                   static_cast<uint8_t*>(d_ws) + zr.offset, zr.bytes,
                                   ACL_MEMCPY_DEVICE_TO_HOST, stream));
        download_signals(stream);
    }

    void download_weights_and_signals(aclrtStream stream) {
        const auto& w1r = host_cfg.regions.w1_pool;
        const auto& w2r = host_cfg.regions.w2_pool;
        ACL_CHECK(aclrtMemcpyAsync(h_ws.data() + w1r.offset, w1r.bytes,
                                   static_cast<uint8_t*>(d_ws) + w1r.offset, w1r.bytes,
                                   ACL_MEMCPY_DEVICE_TO_HOST, stream));
        ACL_CHECK(aclrtMemcpyAsync(h_ws.data() + w2r.offset, w2r.bytes,
                                   static_cast<uint8_t*>(d_ws) + w2r.offset, w2r.bytes,
                                   ACL_MEMCPY_DEVICE_TO_HOST, stream));
        download_signals(stream);
    }

    void download_x2_sf2_and_signals(aclrtStream stream) {
        const auto& x2r = host_cfg.regions.x2;
        const auto& sf2r = host_cfg.regions.sf2;
        ACL_CHECK(aclrtMemcpyAsync(h_ws.data() + x2r.offset, x2r.bytes,
                                   static_cast<uint8_t*>(d_ws) + x2r.offset, x2r.bytes,
                                   ACL_MEMCPY_DEVICE_TO_HOST, stream));
        ACL_CHECK(aclrtMemcpyAsync(h_ws.data() + sf2r.offset, sf2r.bytes,
                                   static_cast<uint8_t*>(d_ws) + sf2r.offset, sf2r.bytes,
                                   ACL_MEMCPY_DEVICE_TO_HOST, stream));
        download_signals(stream);
    }

    void verify_completion(uint32_t epoch, const Options& o) {
        const auto& r = host_cfg.regions;
        const auto& sh = host_cfg.shape;
        const uint64_t base = host_cfg.workspace_base;
        const uint32_t sw_n = sw_worker_count(o);
        if (o.nw > 0u || o.ng > 0u) {
            CHECK(*signal_ptr(base, r.w_end, 0u) == epoch);
            const uint32_t L = sh.local_experts();
            for (uint32_t e = 0u; e < L; ++e) {
                CHECK(*signal_ptr(base, r.w1_ready, e) == 1u);
                CHECK(*signal_ptr(base, r.w2_ready, e) == 1u);
            }
        }
        if (o.ng > 0u) {
            CHECK(*signal_ptr(base, r.g_end, 0u) == epoch);
            for (uint32_t b = 0u; b < blocks.size(); ++b) {
                const uint32_t s = block_slot(b, sh.num_block_slots);
                const uint32_t g = block_gen(b, sh.num_block_slots);
                CHECK(*signal_ptr(base, r.g_done, s) == g);
            }
        }
        if (sw_n > 0u || o.ng > 0u) {
            CHECK(*signal_ptr(base, r.s_end, 0u) == epoch);
        }
        if (o.ng == 0u && sw_n > 0u) {
            const uint32_t Amax = sh.a_max();
            for (uint32_t b = 0u; b < blocks.size(); ++b) {
                const auto& sp = blocks[b];
                const uint32_t s = block_slot(b, sh.num_block_slots);
                const uint32_t g = block_gen(b, sh.num_block_slots);
                const uint32_t num_a = (sp.kind == static_cast<uint32_t>(BlockKind::kShared))
                                           ? sh.a_shared() : sh.a_routed();
                for (uint32_t a = 0u; a < num_a; ++a) {
                    CHECK(*signal_ptr(base, r.act_ready, act_ready_flat_idx(s, a, Amax)) == g);
                }
            }
        }
        for (uint32_t p = 0u; p < kNumPools; ++p) {
            CHECK(*signal_ptr(base, r.abort_slots, p) == 0u);
            const auto* es = reinterpret_cast<const ErrorSlot*>(
                base + r.error_slots.offset + static_cast<uint64_t>(p) * kErrorStrideBytes);
            CHECK(es->record.epoch == 0u);
        }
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
        freep(d_flush);
        freep(d_sig_template);
        freep(d_prof);
    }
};

void launch_bench(aclrtFuncHandle fn, const RunConfig& cfg, aclrtStream stream) {
    RunConfig arg = cfg;
    ACL_CHECK(aclrtLaunchKernelWithHostArgs(fn, kMaxAICores, stream, nullptr, &arg, sizeof(arg), nullptr, 0u));
}

void launch_prof(aclrtFuncHandle fn, const RunConfig& cfg, void* d_prof, aclrtStream stream) {
    static_assert(sizeof(RunConfig) % 8u == 0u);
    struct {
        RunConfig run;
        void* prof;
    } args{cfg, d_prof};
    ACL_CHECK(aclrtLaunchKernelWithHostArgs(fn, kMaxAICores, stream, nullptr, &args, sizeof(args), nullptr, 0u));
}

double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t idx = std::min<size_t>(v.size() - 1u, static_cast<size_t>(std::floor(p * static_cast<double>(v.size()))));
    return v[idx];
}

void verify_all_z(const DeviceContext& ctx, uint32_t epoch) {
    const auto& sh = ctx.host_cfg.shape;
    const uint32_t H = sh.hidden;
    const uint32_t O = sh.num_z_slices();
    const uint32_t P = sh.num_topk;
    const uint32_t B = sh.num_block_slots;
    const uint16_t* z_ws = region_ptr<const uint16_t>(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.z, 0u);

    std::vector<float> ref_slices;
    double max_abs = 0.0;
    double max_rel = 0.0;
    uint64_t checked = 0u;

    for (uint32_t b = 0u; b < ctx.blocks.size(); ++b) {
        const auto& sp = ctx.blocks[b];
        const uint32_t s = block_slot(b, B);
        const bool is_shared = (sp.kind == static_cast<uint32_t>(BlockKind::kShared));
        for (uint32_t m = 0u; m < sp.valid; ++m) {
            const uint32_t tok = is_shared ? (sp.first + m) : ((sp.first + m) % sh.num_tokens);
            const float alpha = is_shared ? 1.0f : topk_weight_for(0u, tok, sp.expert % P, P);
            eval_expert_slices(sh, ctx.host_cfg.activation_clamp, epoch, tok, is_shared, sp.expert, alpha, ref_slices);
            for (uint32_t j = 0u; j < O; ++j) {
                const float ref = ref_slices[j];
                for (uint32_t c = 0u; c < kBlockN; ++c) {
                    const float got = bf16_to_f32(z_ws[z_elem_offset(s, m, j, c, H)]);
                    const double diff = std::fabs(static_cast<double>(got) - static_cast<double>(ref));
                    const double rel = diff / std::max(std::fabs(static_cast<double>(ref)), 1e-3);
                    if (diff > max_abs) max_abs = diff;
                    if (rel > max_rel) max_rel = rel;
                    if (!(rel < 0.02 || diff < 0.05)) {
                        std::fprintf(stderr,
                                     "Z MISMATCH epoch=%u b=%u s=%u m=%u j=%u c=%u got=%.6f ref=%.6f diff=%.6f rel=%.6f\n",
                                     epoch, b, s, m, j, c, got, ref, diff, rel);
                        std::exit(1);
                    }
                    ++checked;
                }
            }
        }
    }
    std::printf("WGS_VERIFY epoch=%u status=PASS checked_elems=%llu max_abs=%.6f max_rel=%.6f\n",
                epoch, static_cast<unsigned long long>(checked), max_abs, max_rel);
}

void verify_all_weights(const DeviceContext& ctx, uint32_t epoch) {
    const auto& rt = ctx.host_cfg.regions;
    CHECK(ctx.h_w4_l1.size() * 2u == rt.w1_pool.bytes);
    CHECK(ctx.h_w4_l2.size() * 2u == rt.w2_pool.bytes);
    const uint8_t* w1_got = ctx.h_ws.data() + rt.w1_pool.offset;
    uint64_t mismatches = 0u;
    for (size_t i = 0u; i < ctx.h_w4_l1.size(); ++i) {
        const uint8_t lo = unpack_fp4_to_fp8(ctx.h_w4_l1[i] & 0x0fu);
        const uint8_t hi = unpack_fp4_to_fp8((ctx.h_w4_l1[i] >> 4) & 0x0fu);
        if (w1_got[2u * i] != lo || w1_got[2u * i + 1u] != hi) {
            if (mismatches == 0u) {
                std::fprintf(stderr, "W1 MISMATCH epoch=%u i=%zu got=(0x%02x,0x%02x) exp=(0x%02x,0x%02x)\n",
                             epoch, i, w1_got[2u * i], w1_got[2u * i + 1u], lo, hi);
            }
            ++mismatches;
        }
    }
    const uint8_t* w2_got = ctx.h_ws.data() + rt.w2_pool.offset;
    for (size_t i = 0u; i < ctx.h_w4_l2.size(); ++i) {
        const uint8_t lo = unpack_fp4_to_fp8(ctx.h_w4_l2[i] & 0x0fu);
        const uint8_t hi = unpack_fp4_to_fp8((ctx.h_w4_l2[i] >> 4) & 0x0fu);
        if (w2_got[2u * i] != lo || w2_got[2u * i + 1u] != hi) {
            if (mismatches == 0u) {
                std::fprintf(stderr, "W2 MISMATCH epoch=%u i=%zu got=(0x%02x,0x%02x) exp=(0x%02x,0x%02x)\n",
                             epoch, i, w2_got[2u * i], w2_got[2u * i + 1u], lo, hi);
            }
            ++mismatches;
        }
    }
    CHECK(mismatches == 0u);
    const uint64_t checked = static_cast<uint64_t>(rt.w1_pool.bytes) + static_cast<uint64_t>(rt.w2_pool.bytes);
    std::printf("WGS_VERIFY_W epoch=%u status=PASS checked_bytes=%llu mismatches=%llu\n",
                epoch, static_cast<unsigned long long>(checked), static_cast<unsigned long long>(mismatches));
}

void verify_all_x2_sf2(const DeviceContext& ctx, uint32_t epoch) {
    const auto& sh = ctx.host_cfg.shape;
    const uint32_t P = sh.num_topk;
    const uint32_t B = sh.num_block_slots;
    const uint32_t Jmax = sh.j_max();
    const uint8_t* x2_ws = region_ptr<const uint8_t>(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.x2, 0u);
    const uint8_t* sf2_ws = region_ptr<const uint8_t>(ctx.host_cfg.workspace_base, ctx.host_cfg.regions.sf2, 0u);

    std::vector<uint16_t> gate_bf16, up_bf16;
    std::vector<uint8_t> x2_code, sf2_byte;
    double max_abs = 0.0;
    double max_rel = 0.0;
    uint64_t checked_x2 = 0u;
    uint64_t checked_sf2 = 0u;
    uint64_t byte_mismatches = 0u;

    for (uint32_t b = 0u; b < ctx.blocks.size(); ++b) {
        const auto& sp = ctx.blocks[b];
        const uint32_t s = block_slot(b, B);
        const bool is_shared = (sp.kind == static_cast<uint32_t>(BlockKind::kShared));
        const uint32_t num_a = is_shared ? sh.a_shared() : sh.a_routed();
        for (uint32_t m = 0u; m < sp.valid; ++m) {
            const uint32_t tok = is_shared ? (sp.first + m) : ((sp.first + m) % sh.num_tokens);
            const float alpha = is_shared ? 1.0f : topk_weight_for(0u, tok, sp.expert % P, P);
            eval_row_gu_and_x2(sh, ctx.host_cfg.activation_clamp, epoch, tok, is_shared, sp.expert, alpha,
                               gate_bf16, up_bf16, x2_code, sf2_byte);
            for (uint32_t a = 0u; a < num_a; ++a) {
                const float ref_val = e4m3fn_to_f32(x2_code[a]) * ue8m0_to_f32(sf2_byte[a]);
                for (uint32_t p = 0u; p < (kBlockN / 2u) / kMxSfDivisor; ++p) {
                    uint16_t packed_sf = 0u;
                    std::memcpy(&packed_sf, sf2_ws + sf2_byte_offset(s, a, p, m, Jmax), sizeof(packed_sf));
                    const uint8_t sfb[2] = {static_cast<uint8_t>(packed_sf & 0xffu),
                                            static_cast<uint8_t>(packed_sf >> 8)};
                    for (uint32_t h = 0u; h < 2u; ++h) {
                        if (sfb[h] != sf2_byte[a]) ++byte_mismatches;
                        ++checked_sf2;
                        for (uint32_t i = 0u; i < kMxGroupSize; ++i) {
                            const uint32_t c = p * kMxSfDivisor + h * kMxGroupSize + i;
                            const uint8_t got_q = x2_ws[x2_byte_offset(s, m, a, c, Jmax)];
                            if (got_q != x2_code[a]) ++byte_mismatches;
                            const float got_val = e4m3fn_to_f32(got_q) * ue8m0_to_f32(sfb[h]);
                            const double diff = std::fabs(static_cast<double>(got_val) - static_cast<double>(ref_val));
                            const double rel = diff / std::max(std::fabs(static_cast<double>(ref_val)), 1e-3);
                            if (diff > max_abs) max_abs = diff;
                            if (rel > max_rel) max_rel = rel;
                            if (!(rel < 0.02 || diff < 0.05)) {
                                std::fprintf(stderr,
                                             "X2 MISMATCH epoch=%u b=%u s=%u m=%u a=%u c=%u got=%.6f (0x%02x,sf=%u) ref=%.6f (0x%02x,sf=%u) diff=%.6f rel=%.6f\n",
                                             epoch, b, s, m, a, c, got_val, got_q, sfb[h], ref_val, x2_code[a], sf2_byte[a], diff, rel);
                                std::exit(1);
                            }
                            ++checked_x2;
                        }
                    }
                }
            }
        }
    }
    std::printf("WGS_VERIFY_S epoch=%u status=PASS checked_x2=%llu checked_sf2=%llu max_abs=%.6f max_rel=%.6f byte_mismatches=%llu\n",
                epoch, static_cast<unsigned long long>(checked_x2),
                static_cast<unsigned long long>(checked_sf2),
                max_abs, max_rel, static_cast<unsigned long long>(byte_mismatches));
}

void print_fine_grained_breakdown(
    const Options& o, const RunConfig& run, const full5_profile::Full5ProfileBuffer& prof,
    const char* mode_label
) {
    constexpr double kCpu = 1000.0;
    uint64_t t0 = std::numeric_limits<uint64_t>::max();
    for (uint32_t pid = 0u; pid < kNumPools; ++pid) {
        const uint32_t n = run.pool_map.pool_size[pid];
        for (uint32_t i = 0u; i < n && i < full5_profile::kMaxProfileWorkersPerPool; ++i) {
            const auto& e = prof.env[pid][i];
            if (e.valid != 0u && e.entry_cycle > 0u && e.exit_cycle >= e.entry_cycle) {
                t0 = std::min(t0, e.entry_cycle);
            }
        }
    }
    if (t0 == std::numeric_limits<uint64_t>::max()) return;
    auto ru = [&](uint64_t cyc) { return (cyc > t0) ? static_cast<double>(cyc - t0) / kCpu : 0.0; };
    auto du = [&](uint64_t b, uint64_t e) { return (e > b) ? static_cast<double>(e - b) / kCpu : 0.0; };

    const uint32_t L = run.shape.local_experts();
    const bool ext_disp = has_ext_disp(o);
    const uint32_t sw_workers = sw_worker_count(o);

    // 1. Pool W per-expert W1/W2 breakdown across all nw workers
    if (o.nw == 0u) {
        std::printf("\n--- [FINE W] opt=%u %s Pool W disabled (nw=0, pre-expanded FP8 W1/W2 ready at t=0) ---\n",
                    o.gmm_opt, mode_label);
    } else {
        std::printf("\n--- [FINE W] opt=%u %s per-expert W1/W2 timeline (rel to t0=0.0 us) ---\n",
                    o.gmm_opt, mode_label);
        uint32_t w_ovf_workers = 0u;
        for (uint32_t wid = 0u; wid < o.nw; ++wid) {
            if (prof.weights_trace.workers[wid].overflow != 0u) ++w_ovf_workers;
        }
        for (uint32_t e = 0u; e < L; ++e) {
            for (uint32_t layer = 0u; layer < 2u; ++layer) {
                uint32_t aiv_cnt = 0u;
                uint64_t exp_min = std::numeric_limits<uint64_t>::max(), exp_max = 0u;
                uint64_t bar_sum = 0u, bar_max = 0u, wf_sum = 0u, rdy_pub = 0u;
                const auto target_kind = (layer == 0u) ? w::WeightsTraceKind::kW1Expand : w::WeightsTraceKind::kW2Expand;
                const auto rdy_kind = (layer == 0u) ? w::WeightsTraceKind::kW1ReadyPub : w::WeightsTraceKind::kW2ReadyPub;
                for (uint32_t wid = 0u; wid < o.nw; ++wid) {
                    const auto& wt = prof.weights_trace.workers[wid];
                    const uint32_t cnt = std::min<uint32_t>(wt.count, w::kWeightsTraceCapPerWorker);
                    bool seen_exp = false;
                    for (uint32_t i = 0u; i < cnt; ++i) {
                        const auto& ev = wt.events[i];
                        if (ev.expert != e || ev.layer != layer || ev.end_cycle < ev.begin_cycle) continue;
                        const auto k = static_cast<w::WeightsTraceKind>(ev.kind);
                        const uint64_t d = ev.end_cycle - ev.begin_cycle;
                        if (k == target_kind) {
                            exp_min = std::min(exp_min, ev.begin_cycle);
                            exp_max = std::max(exp_max, ev.end_cycle);
                            seen_exp = true;
                        } else if (k == w::WeightsTraceKind::kBarrierWait) {
                            bar_sum += d;
                            bar_max = std::max(bar_max, d);
                        } else if (k == w::WeightsTraceKind::kWaitWFree) {
                            wf_sum += d;
                        } else if (k == rdy_kind) {
                            rdy_pub = std::max(rdy_pub, ev.end_cycle);
                        }
                    }
                    if (seen_exp) ++aiv_cnt;
                }
                if (exp_min != std::numeric_limits<uint64_t>::max()) {
                    std::printf("  e=%u W%u: aivs=%2u expand=%6.1f -> %6.1f us (span=%5.1f) | "
                                "bar_max=%4.1f bar_sum=%5.1f wait_free_sum=%4.1f | ready_pub=%6.1f us\n",
                                e, layer + 1u, aiv_cnt, ru(exp_min), ru(exp_max), du(exp_min, exp_max),
                                static_cast<double>(bar_max) / kCpu, static_cast<double>(bar_sum) / kCpu,
                                static_cast<double>(wf_sum) / kCpu, rdy_pub ? ru(rdy_pub) : 0.0);
                }
            }
        }
        std::printf("  w_overflow_workers=%u\n", w_ovf_workers);
    }

    // 2. Pool G detailed tile & stall distribution across ng AICs + GmmDispatcher AIV
    if (o.ng == 0u) {
        std::printf("\n--- [FINE G] opt=%u %s Pool G disabled (ng=0) ---\n", o.gmm_opt, mode_label);
    } else {
        std::printf("\n--- [FINE G] opt=%u %s %u-AIC tile & stall breakdown ---\n", o.gmm_opt, mode_label, o.ng);
        static constexpr GmmTraceKind kGKinds[] = {
            GmmTraceKind::kSharedGmm1Tile, GmmTraceKind::kSharedGmm2Tile,
            GmmTraceKind::kGmm1Tile, GmmTraceKind::kGmm2Tile,
            GmmTraceKind::kActReadyWait, GmmTraceKind::kMte2Retire, GmmTraceKind::kFixSync,
        };
        static constexpr const char* kGNames[] = {
            "SharedGMM1", "SharedGMM2", "GMM1", "GMM2", "ActWait", "Mte2Retire", "FixSync",
        };
        for (size_t ki = 0u; ki < sizeof(kGKinds) / sizeof(kGKinds[0]); ++ki) {
            std::vector<double> durs;
            double sum = 0.0;
            for (uint32_t aic = 0u; aic < o.ng; ++aic) {
                const auto& wt = prof.gmm_trace.workers[aic];
                const uint32_t cnt = std::min<uint32_t>(wt.count, kGmmTraceCapPerWorker);
                for (uint32_t i = 0u; i < cnt; ++i) {
                    const auto& ev = wt.events[i];
                    if (static_cast<GmmTraceKind>(ev.kind) == kGKinds[ki] && ev.end_cycle >= ev.begin_cycle) {
                        const double d = du(ev.begin_cycle, ev.end_cycle);
                        durs.push_back(d);
                        sum += d;
                    }
                }
            }
            const double mean = durs.empty() ? 0.0 : (sum / static_cast<double>(durs.size()));
            std::printf("  %-10s: cnt=%4zu sum/aic=%6.2f us | mean=%5.2f p50=%5.2f max=%5.2f us\n",
                        kGNames[ki], durs.size(), sum / static_cast<double>(o.ng),
                        mean, percentile(durs, 0.5), percentile(durs, 1.0));
        }
        double aic_busy_min = 1e30, aic_busy_max = 0.0, aic_busy_sum = 0.0;
        uint32_t g_ovf = 0u;
        uint64_t iw1 = 0u, iw2 = 0u, iw12 = 0u, ix = 0u, itail = 0u;
        for (uint32_t aic = 0u; aic < o.ng; ++aic) {
            const auto& wt = prof.gmm_trace.workers[aic];
            if (wt.overflow != 0u) ++g_ovf;
            const uint32_t cnt = std::min<uint32_t>(wt.count, kGmmTraceCapPerWorker);
            double busy = 0.0;
            for (uint32_t i = 0u; i < cnt; ++i) {
                const auto& ev = wt.events[i];
                if (ev.end_cycle < ev.begin_cycle) continue;
                const auto k = static_cast<GmmTraceKind>(ev.kind);
                if (k == GmmTraceKind::kGmm1Tile || k == GmmTraceKind::kGmm2Tile ||
                    k == GmmTraceKind::kSharedGmm1Tile || k == GmmTraceKind::kSharedGmm2Tile) {
                    busy += du(ev.begin_cycle, ev.end_cycle);
                } else if (k == GmmTraceKind::kIdleWait) {
                    const uint64_t d = ev.end_cycle - ev.begin_cycle;
                    switch (static_cast<GmmIdleCause>(ev.slot)) {
                        case GmmIdleCause::kWaitW1Ready: iw1 += d; break;
                        case GmmIdleCause::kWaitW2Ready: iw2 += d; break;
                        case GmmIdleCause::kWaitW1AndW2: iw12 += d; break;
                        case GmmIdleCause::kWaitXReady: ix += d; break;
                        case GmmIdleCause::kWaitTailDrain: itail += d; break;
                        default: break;
                    }
                }
            }
            aic_busy_min = std::min(aic_busy_min, busy);
            aic_busy_max = std::max(aic_busy_max, busy);
            aic_busy_sum += busy;
        }
        const double g_peers = (o.ng > 1u) ? static_cast<double>(o.ng - 1u) : 1.0;
        std::printf("  AIC busy: min=%6.2f mean=%6.2f max=%6.2f us | g_overflow_workers=%u\n",
                    aic_busy_min, aic_busy_sum / static_cast<double>(o.ng), aic_busy_max, g_ovf);
        std::printf("  Idle causes (peer AIC mean): wait_W1=%5.2f wait_W2=%5.2f wait_W1+W2=%5.2f wait_X=%5.2f tail=%5.2f us\n",
                    (iw1 / kCpu) / g_peers, (iw2 / kCpu) / g_peers, (iw12 / kCpu) / g_peers,
                    (ix / kCpu) / g_peers, (itail / kCpu) / g_peers);
        struct ColocBucket {
            uint32_t n = 0u;
            double busy_sum = 0.0;
            double busy_min = 1e30;
            double busy_max = 0.0;
            double sh1_sum = 0.0;
            uint32_t sh1_cnt = 0u;
            double g1_sum = 0.0;
            uint32_t g1_cnt = 0u;
            double g2_sum = 0.0;
            uint32_t g2_cnt = 0u;
        };
        ColocBucket coloc[4]{};
        static constexpr const char* kColocNames[4] = {"2AIV(W+S)", "1AIV(W)", "1AIV(S)", "0AIV"};
        constexpr uint32_t kPW = static_cast<uint32_t>(PoolId::kW);
        constexpr uint32_t kPS = static_cast<uint32_t>(PoolId::kS);
        for (uint32_t aic = 0u; aic < o.ng; ++aic) {
            CHECK(run.pool_map.aic_pool[aic] == static_cast<uint32_t>(PoolId::kG) &&
                  run.pool_map.aic_local_id[aic] == aic);
            const uint32_t p0 = run.pool_map.aiv_pool[2u * aic];
            const uint32_t p1 = run.pool_map.aiv_pool[2u * aic + 1u];
            const bool a0 = (p0 != kNone);
            const bool a1 = (p1 != kNone);
            uint32_t bkt = 3u;
            if (a0 && a1) bkt = 0u;
            else if (a0 || a1) bkt = ((a0 ? p0 : p1) == kPW) ? 1u : (((a0 ? p0 : p1) == kPS) ? 2u : 3u);
            auto& cb = coloc[bkt];
            const auto& wt = prof.gmm_trace.workers[aic];
            const uint32_t cnt = std::min<uint32_t>(wt.count, kGmmTraceCapPerWorker);
            double busy = 0.0;
            for (uint32_t i = 0u; i < cnt; ++i) {
                const auto& ev = wt.events[i];
                if (ev.end_cycle < ev.begin_cycle) continue;
                const auto k = static_cast<GmmTraceKind>(ev.kind);
                const double d = du(ev.begin_cycle, ev.end_cycle);
                if (k == GmmTraceKind::kSharedGmm1Tile) {
                    busy += d;
                    cb.sh1_sum += d;
                    ++cb.sh1_cnt;
                } else if (k == GmmTraceKind::kSharedGmm2Tile) {
                    busy += d;
                } else if (k == GmmTraceKind::kGmm1Tile) {
                    busy += d;
                    cb.g1_sum += d;
                    ++cb.g1_cnt;
                } else if (k == GmmTraceKind::kGmm2Tile) {
                    busy += d;
                    cb.g2_sum += d;
                    ++cb.g2_cnt;
                }
            }
            ++cb.n;
            cb.busy_sum += busy;
            cb.busy_min = std::min(cb.busy_min, busy);
            cb.busy_max = std::max(cb.busy_max, busy);
        }
        for (int bi = 0; bi < 4; ++bi) {
            const auto& cb = coloc[bi];
            if (cb.n == 0u) continue;
            std::printf("  AIC-coloc %-9s: n=%2u busy=%6.2f (%6.2f..%6.2f) | ShGMM1=%5.2f GMM1=%5.2f GMM2=%5.2f us\n",
                        kColocNames[bi], cb.n, cb.busy_sum / static_cast<double>(cb.n), cb.busy_min, cb.busy_max,
                        cb.sh1_cnt ? (cb.sh1_sum / static_cast<double>(cb.sh1_cnt)) : 0.0,
                        cb.g1_cnt ? (cb.g1_sum / static_cast<double>(cb.g1_cnt)) : 0.0,
                        cb.g2_cnt ? (cb.g2_sum / static_cast<double>(cb.g2_cnt)) : 0.0);
        }
        if (ext_disp) {
            const auto& de = prof.env[static_cast<uint32_t>(PoolId::kS)][o.ns - 1u];
            std::printf("  GmmDispatcher AIV (S lid=%u): %.1f -> %.1f us (wall=%.1f us)\n",
                        o.ns - 1u, ru(de.entry_cycle), ru(de.exit_cycle), du(de.entry_cycle, de.exit_cycle));
        }
    }

    // 3. Pool S true SwiGLU worker stats (strictly lid = 0..sw_workers-1, excluding GmmDispatcher)
    if (sw_workers == 0u) {
        std::printf("\n--- [FINE S] opt=%u %s Pool S SwiGLU disabled (sw_workers=0) ---\n", o.gmm_opt, mode_label);
    } else {
        std::printf("\n--- [FINE S] opt=%u %s true %u SwiGLU workers (excl. GmmDispatcher) ---\n",
                    o.gmm_opt, mode_label, sw_workers);
        uint64_t s_min_en = std::numeric_limits<uint64_t>::max(), s_max_ex = 0u;
        uint64_t s_first = std::numeric_limits<uint64_t>::max(), s_last = 0u;
        double s_act_min = 1e30, s_act_max = 0.0, s_act_sum = 0.0;
        uint64_t sl_min = std::numeric_limits<uint64_t>::max(), sl_max = 0u, sl_sum = 0u;
        uint32_t s_ovf = 0u;
        double st_wp = 0.0, st_wg = 0.0, st_ra = 0.0, st_tp = 0.0, st_rp = 0.0, st_ce = 0.0, st_sl = 0.0;
        for (uint32_t wid = 0u; wid < sw_workers; ++wid) {
            const auto& e = prof.env[static_cast<uint32_t>(PoolId::kS)][wid];
            if (e.valid != 0u) {
                s_min_en = std::min(s_min_en, e.entry_cycle);
                s_max_ex = std::max(s_max_ex, e.exit_cycle);
                if (e.first_active_cycle > 0u) s_first = std::min(s_first, e.first_active_cycle);
                if (e.last_active_cycle > 0u) s_last = std::max(s_last, e.last_active_cycle);
                const double act = static_cast<double>(e.active_cycles) / kCpu;
                s_act_min = std::min(s_act_min, act);
                s_act_max = std::max(s_act_max, act);
                s_act_sum += act;
                sl_min = std::min(sl_min, e.work_units);
                sl_max = std::max(sl_max, e.work_units);
                sl_sum += e.work_units;
            }
            const auto& st = prof.swiglu_trace.workers[wid];
            if (st.overflow != 0u) ++s_ovf;
            const uint32_t cnt = std::min<uint32_t>(st.count, sw::kSwigluTraceCapPerWorker);
            for (uint32_t i = 0u; i < cnt; ++i) {
                const auto& ev = st.events[i];
                if (ev.end_cycle < ev.begin_cycle) continue;
                const double d = du(ev.begin_cycle, ev.end_cycle);
                switch (static_cast<sw::SwigluTraceKind>(ev.kind)) {
                    case sw::SwigluTraceKind::kWaitPlan: st_wp += d; break;
                    case sw::SwigluTraceKind::kWaitGU: st_wg += d; break;
                    case sw::SwigluTraceKind::kRowAlpha: st_ra += d; break;
                    case sw::SwigluTraceKind::kTilePipe: st_tp += d; break;
                    case sw::SwigluTraceKind::kRetirePub: st_rp += d; break;
                    case sw::SwigluTraceKind::kCheckoutEnd: st_ce += d; break;
                    case sw::SwigluTraceKind::kSlice: st_sl += d; break;
                    default: break;
                }
            }
        }
        const double s_wall = (s_min_en != std::numeric_limits<uint64_t>::max()) ? du(s_min_en, s_max_ex) : 0.0;
        const double s_mean = s_act_sum / static_cast<double>(sw_workers);
        const double s_util = (s_wall > 0.0) ? std::min(100.0, 100.0 * s_mean / s_wall) : 0.0;
        std::printf("  span: %.1f -> %.1f us (wall=%.1f) | slices_span=%.1f -> %.1f us | "
                    "active: min=%.1f mean=%.1f max=%.1f us (util=%.1f%%)\n",
                    s_min_en != std::numeric_limits<uint64_t>::max() ? ru(s_min_en) : 0.0,
                    s_max_ex ? ru(s_max_ex) : 0.0, s_wall,
                    s_first != std::numeric_limits<uint64_t>::max() ? ru(s_first) : 0.0,
                    s_last ? ru(s_last) : 0.0,
                    s_act_min, s_mean, s_act_max, s_util);
        std::printf("  slices: total=%llu (per worker [%llu..%llu]) | s_overflow_workers=%u\n",
                    static_cast<unsigned long long>(sl_sum),
                    static_cast<unsigned long long>(sl_min == std::numeric_limits<uint64_t>::max() ? 0u : sl_min),
                    static_cast<unsigned long long>(sl_max), s_ovf);
        const double dsw = static_cast<double>(sw_workers);
        std::printf("  stage mean/worker: wait_plan=%.2f wait_gu=%.2f row_alpha=%.2f tile_pipe=%.2f "
                    "retire_pub=%.2f checkout=%.2f slice_total=%.2f us\n",
                    st_wp / dsw, st_wg / dsw, st_ra / dsw, st_tp / dsw, st_rp / dsw, st_ce / dsw, st_sl / dsw);
    }
    std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const Options o = parse_args(argc, argv);

    const std::string mod_tag = active_module_tag(o);
    const uint32_t sw_n = sw_worker_count(o);
    std::printf("=== WGS EP64 TEST mod=%s w_mode=%s gmm_tile=%s nw=%u pool_map=%s opt=%u w_slot_gap=%u w_nblock_gap=%u tokens=%u E=%u R=%u (L=%u) P=%u F=%u H=%u I=%u B=%u "
                "cores=(%uG+%uW+%uS) ext_disp=%u sw=%u warmup=%d iters=%d device=%d ===\n",
                mod_tag.c_str(), o.w_mode.c_str(), o.gmm_tile.c_str(), o.nw, o.pool_map.c_str(), o.gmm_opt, o.w_slot_gap_us, o.w_nblock_gap_us,
                o.tokens, o.experts, o.ranks,
                o.experts / o.ranks, o.topk, o.shared, o.hidden, o.intermediate, o.block_slots,
                o.ng, o.nw, o.ns, static_cast<unsigned>(has_ext_disp(o)), sw_n,
                o.warmup, o.iters, o.device);

    ACL_CHECK(aclInit(nullptr));
    ACL_CHECK(aclrtSetDevice(o.device));
    aclrtStream stream = nullptr;
    ACL_CHECK(aclrtCreateStream(&stream));

    aclrtBinHandle bin_bench = nullptr;
    aclrtFuncHandle fn_bench = nullptr;
    ACL_CHECK(aclrtBinaryLoadFromFile(o.bench_bin.c_str(), nullptr, &bin_bench));
    ACL_CHECK(aclrtBinaryGetFunction(bin_bench, "megamoe_pooled_wgs_bench", &fn_bench));

    // Phase 1: Zero-overhead verification and Hot/Cold L2 benchmark
    {
        DeviceContext ctx;
        ctx.allocate(o, /*with_timing=*/false);
        audit_and_print_pool_map(ctx.host_cfg.pool_map, o);
        ctx.upload_static(stream);
        std::printf("WGS_MEM ws_mib=%.2f w_priv=%llu g_priv=%llu s_priv=%llu blocks=%zu\n",
                    static_cast<double>(ctx.host_cfg.workspace_bytes) / (1024.0 * 1024.0),
                    static_cast<unsigned long long>(ctx.host_cfg.regions.w_private.bytes),
                    static_cast<unsigned long long>(ctx.host_cfg.regions.g_private.bytes),
                    static_cast<unsigned long long>(ctx.host_cfg.regions.s_private.bytes),
                    ctx.blocks.size());

        if (o.verify != 0) {
            for (uint32_t ep : {1u, 2u}) {
                ctx.prepare_epoch(ep, o);
                ctx.upload_epoch(stream);
                launch_bench(fn_bench, ctx.dev_cfg, stream);
                ACL_CHECK(aclrtSynchronizeStream(stream));
                if (o.ng > 0u) {
                    ctx.download_z_and_signals(stream);
                    ctx.verify_completion(ep, o);
                    verify_all_z(ctx, ep);
                } else if (o.nw > 0u && sw_n == 0u) {
                    ctx.download_weights_and_signals(stream);
                    ctx.verify_completion(ep, o);
                    verify_all_weights(ctx, ep);
                } else if (sw_n > 0u) {
                    ctx.download_x2_sf2_and_signals(stream);
                    ctx.verify_completion(ep, o);
                    verify_all_x2_sf2(ctx, ep);
                } else {
                    ctx.download_signals(stream);
                    ctx.verify_completion(ep, o);
                }
            }
        }

        ctx.prepare_epoch(7u, o);
        ctx.upload_epoch(stream);
        for (bool cold_l2 : {false, true}) {
            std::vector<double> samples;
            samples.reserve(static_cast<size_t>(o.iters));
            aclrtEvent ev0 = nullptr, ev1 = nullptr;
            ACL_CHECK(aclrtCreateEvent(&ev0));
            ACL_CHECK(aclrtCreateEvent(&ev1));
            for (int it = -o.warmup; it < o.iters; ++it) {
                ctx.reset_signals_device(stream);
                if (cold_l2) {
                    ACL_CHECK(aclrtMemsetAsync(ctx.d_flush, kColdL2FlushBytes, it & 0xff,
                                               kColdL2FlushBytes, stream));
                }
                ACL_CHECK(aclrtRecordEvent(ev0, stream));
                launch_bench(fn_bench, ctx.dev_cfg, stream);
                ACL_CHECK(aclrtRecordEvent(ev1, stream));
                ACL_CHECK(aclrtSynchronizeEvent(ev1));
                float ms = 0.0f;
                ACL_CHECK(aclrtEventElapsedTime(&ms, ev0, ev1));
                if (it >= 0) samples.push_back(static_cast<double>(ms) * 1000.0);
            }
            ctx.download_signals(stream);
            ctx.verify_completion(7u, o);
            const double mean = std::accumulate(samples.begin(), samples.end(), 0.0) /
                                static_cast<double>(samples.size());
            std::printf("WGS_BENCH mod=%s w_mode=%s gmm_tile=%s nw=%u pool_map=%s opt=%u w_slot_gap=%u w_nblock_gap=%u mode=%s mean_us=%.2f p50_us=%.2f p95_us=%.2f min_us=%.2f max_us=%.2f\n",
                        mod_tag.c_str(), o.w_mode.c_str(), o.gmm_tile.c_str(), o.nw, o.pool_map.c_str(), o.gmm_opt, o.w_slot_gap_us, o.w_nblock_gap_us,
                        cold_l2 ? "ColdL2" : "HotL2",
                        mean, percentile(samples, 0.5), percentile(samples, 0.95),
                        percentile(samples, 0.0), percentile(samples, 1.0));
            ACL_CHECK(aclrtDestroyEvent(ev0));
            ACL_CHECK(aclrtDestroyEvent(ev1));
        }
        ctx.free_all();
    }
    ACL_CHECK(aclrtBinaryUnLoad(bin_bench));

    // Phase 2: Fine-grained hardware-cycle profiling
    aclrtBinHandle bin_prof = nullptr;
    aclrtFuncHandle fn_prof = nullptr;
    ACL_CHECK(aclrtBinaryLoadFromFile(o.prof_bin.c_str(), nullptr, &bin_prof));
    ACL_CHECK(aclrtBinaryGetFunction(bin_prof, "megamoe_pooled_wgs_profiled", &fn_prof));
    {
        DeviceContext ctx;
        ctx.allocate(o, /*with_timing=*/true);
        ctx.upload_static(stream);
        ctx.prepare_epoch(9u, o);
        ctx.upload_epoch(stream);

        auto h_prof = std::make_unique<full5_profile::Full5ProfileBuffer>();
        std::vector<w::WorkerTimingSlot> w_timings(o.nw);
        const uint64_t w_timing_off =
            (1ull + 2ull * static_cast<uint64_t>(o.nw)) * kSignalStrideBytes;

        std::vector<bool> prof_modes;
        if (o.profile_modes == "cold") prof_modes = {true};
        else if (o.profile_modes == "hot") prof_modes = {false};
        else prof_modes = {true, false};

        for (bool cold_l2 : prof_modes) {
            const char* mode = cold_l2 ? "ColdL2" : "HotL2";
            for (int it = 0; it < 5; ++it) {
                ctx.reset_signals_device(stream);
                if (cold_l2) {
                    ACL_CHECK(aclrtMemsetAsync(ctx.d_flush, kColdL2FlushBytes, it & 0xff,
                                               kColdL2FlushBytes, stream));
                }
                launch_prof(fn_prof, ctx.dev_cfg, nullptr, stream);
                ACL_CHECK(aclrtSynchronizeStream(stream));
            }
            ctx.reset_signals_device(stream);
            ACL_CHECK(aclrtMemsetAsync(ctx.d_prof, sizeof(full5_profile::Full5ProfileBuffer), 0,
                                       sizeof(full5_profile::Full5ProfileBuffer), stream));
            if (cold_l2) {
                ACL_CHECK(aclrtMemsetAsync(ctx.d_flush, kColdL2FlushBytes, 0x5a,
                                           kColdL2FlushBytes, stream));
            }
            aclrtEvent ev0 = nullptr, ev1 = nullptr;
            ACL_CHECK(aclrtCreateEvent(&ev0));
            ACL_CHECK(aclrtCreateEvent(&ev1));
            RunConfig pcfg = ctx.dev_cfg;
            pcfg.gmm_trace_enabled = (o.ng > 0u) ? 1u : 0u;
            ACL_CHECK(aclrtRecordEvent(ev0, stream));
            launch_prof(fn_prof, pcfg, ctx.d_prof, stream);
            ACL_CHECK(aclrtRecordEvent(ev1, stream));
            ACL_CHECK(aclrtSynchronizeEvent(ev1));
            float ms = 0.0f;
            ACL_CHECK(aclrtEventElapsedTime(&ms, ev0, ev1));
            const double acl_us = static_cast<double>(ms) * 1000.0;
            ACL_CHECK(aclrtDestroyEvent(ev0));
            ACL_CHECK(aclrtDestroyEvent(ev1));

            ctx.download_signals(stream);
            ctx.verify_completion(9u, o);

            ACL_CHECK(aclrtMemcpyAsync(h_prof.get(), sizeof(full5_profile::Full5ProfileBuffer),
                                       ctx.d_prof, sizeof(full5_profile::Full5ProfileBuffer),
                                       ACL_MEMCPY_DEVICE_TO_HOST, stream));
            if (o.nw > 0u) {
                ACL_CHECK(aclrtMemcpyAsync(w_timings.data(), w_timings.size() * sizeof(w::WorkerTimingSlot),
                                           static_cast<uint8_t*>(ctx.d_ws) + ctx.host_cfg.regions.w_private.offset + w_timing_off,
                                           w_timings.size() * sizeof(w::WorkerTimingSlot),
                                           ACL_MEMCPY_DEVICE_TO_HOST, stream));
            }
            ACL_CHECK(aclrtSynchronizeStream(stream));

            const auto summary = full5_profile::summarize_rank_profile(
                ctx.host_cfg, *h_prof, w_timings, 9u, acl_us);
            char label[128];
            std::string mod_upper = mod_tag;
            for (char& ch : mod_upper) {
                if (ch >= 'a' && ch <= 'z') ch = static_cast<char>(ch - 'a' + 'A');
            }
            std::string gap_lbl;
            std::string gap_tag;
            if (o.w_mode == "resident6") {
                gap_lbl += ",r6,nw=" + std::to_string(o.nw);
                gap_tag += "_r6_nw" + std::to_string(o.nw);
            } else if (o.nw != 16u) {
                gap_lbl += ",nw=" + std::to_string(o.nw);
                gap_tag += "_nw" + std::to_string(o.nw);
            }
            if (o.w_slot_gap_us > 0u) {
                gap_lbl += ",sg=" + std::to_string(o.w_slot_gap_us) + "us";
                gap_tag += "_sg" + std::to_string(o.w_slot_gap_us);
            }
            if (o.w_nblock_gap_us > 0u) {
                gap_lbl += ",ng=" + std::to_string(o.w_nblock_gap_us) + "us";
                gap_tag += "_ng" + std::to_string(o.w_nblock_gap_us);
            }
            if (o.gmm_tile == "m256n256") {
                gap_lbl += ",m256n256";
                gap_tag += "_m256n256";
            }
            if (!has_ext_disp(o) && o.ng > 0u) {
                gap_lbl += ",intdisp";
                gap_tag += "_intdisp";
            }
            std::snprintf(label, sizeof(label), "%s(%s%s,l2=%s,route=%s) opt=%u %s",
                          mod_upper.c_str(), o.pool_map.c_str(), gap_lbl.c_str(),
                          o.l2_mode.c_str(), o.route.c_str(), o.gmm_opt, mode);
            full5_profile::print_single_rank_profile(summary, label, stdout);
            print_fine_grained_breakdown(o, ctx.host_cfg, *h_prof, mode);
            // Print per-half AIC balance, effective valid-row efficiency, and L2 locality counters.
            {
                const uint32_t local_rt = *region_ptr<const uint32_t>(
                    ctx.host_cfg.workspace_base, ctx.host_cfg.regions.g_private, kGmmHeaderStatLocalRoutedOff);
                const uint32_t cross_rt = *region_ptr<const uint32_t>(
                    ctx.host_cfg.workspace_base, ctx.host_cfg.regions.g_private, kGmmHeaderStatCrossRoutedOff);
                const uint32_t sh_steal = *region_ptr<const uint32_t>(
                    ctx.host_cfg.workspace_base, ctx.host_cfg.regions.g_private, kGmmHeaderStatSharedStealsOff);
                const uint32_t tot_rt = local_rt + cross_rt;
                const double cross_pct = tot_rt ? (100.0 * static_cast<double>(cross_rt) / static_cast<double>(tot_rt)) : 0.0;
                uint64_t valid_rows_sum = 0u;
                for (const auto& sp : ctx.blocks) valid_rows_sum += sp.valid;
                const uint64_t padded_rows = static_cast<uint64_t>(ctx.blocks.size()) * kBlockM;
                const double row_eff_pct = padded_rows ? (100.0 * static_cast<double>(valid_rows_sum) / static_cast<double>(padded_rows)) : 0.0;
                double d0_busy = 0.0, d1_busy = 0.0;
                uint32_t d0_n = 0u, d1_n = 0u;
                uint64_t d0_last = 0u, d1_last = 0u;
                for (uint32_t aic = 0u; aic < o.ng; ++aic) {
                    const auto& wt = h_prof->gmm_trace.workers[aic];
                    const uint32_t cnt = std::min<uint32_t>(wt.count, kGmmTraceCapPerWorker);
                    double bsum = 0.0;
                    uint64_t lmax = 0u;
                    for (uint32_t i = 0u; i < cnt; ++i) {
                        const auto& ev = wt.events[i];
                        if (ev.end_cycle < ev.begin_cycle) continue;
                        const auto k = static_cast<GmmTraceKind>(ev.kind);
                        if (k == GmmTraceKind::kGmm1Tile || k == GmmTraceKind::kGmm2Tile ||
                            k == GmmTraceKind::kSharedGmm1Tile || k == GmmTraceKind::kSharedGmm2Tile) {
                            bsum += static_cast<double>(ev.end_cycle - ev.begin_cycle) / 1000.0;
                            if (ev.end_cycle > lmax) lmax = ev.end_cycle;
                        }
                    }
                    if (aic < deep_gemm::kNumAICoresPerDomain) { d0_busy += bsum; ++d0_n; d0_last = std::max(d0_last, lmax); }
                    else { d1_busy += bsum; ++d1_n; d1_last = std::max(d1_last, lmax); }
                }
                const double d0_mean = d0_n ? (d0_busy / static_cast<double>(d0_n)) : 0.0;
                const double d1_mean = d1_n ? (d1_busy / static_cast<double>(d1_n)) : 0.0;
                const double half_skew_us = (d0_last > d1_last)
                    ? (static_cast<double>(d0_last - d1_last) / 1000.0)
                    : (static_cast<double>(d1_last - d0_last) / 1000.0);
                std::printf("WGS_L2_UTIL mode=%s blockM=%u blockN=%u gmm_tile=%s l2_mode=%s route=%s "
                            "acl_us=%.2f g_wall_us=%.2f aic_util_pct=%.1f row_eff_pct=%.1f "
                            "dom0_busy_us=%.2f dom1_busy_us=%.2f half_skew_us=%.2f "
                            "local_rt=%u cross_rt=%u cross_pct=%.2f%% sh_steals=%u\n",
                            mode, kBlockM, kBlockN, o.gmm_tile.c_str(), o.l2_mode.c_str(), o.route.c_str(),
                            acl_us, summary.g_last_tile_us - summary.g_first_tile_us,
                            (summary.g_last_tile_us > summary.g_first_tile_us)
                                ? (100.0 * summary.g_busy_mean_us / (summary.g_last_tile_us - summary.g_first_tile_us))
                                : 0.0,
                            row_eff_pct, d0_mean, d1_mean, half_skew_us,
                            local_rt, cross_rt, cross_pct, sh_steal);
            }

            if (!o.profile_dir.empty()) {
                std::string pfx;
                std::string tpfx;
                if (o.pool_map == "paired" && mod_tag == "wgs" && gap_tag.empty()) {
                    pfx = "_opt";
                    tpfx = "_wgs_opt";
                } else {
                    const std::string tag = sanitize_tag(o.pool_map);
                    const std::string base = "_" + mod_tag + "_" + tag + gap_tag + "_opt";
                    pfx = base;
                    tpfx = base;
                }
                const std::string sp = o.profile_dir + "/profile_summary" + pfx +
                                       std::to_string(o.gmm_opt) + "_" + mode + ".json";
                const std::string tp = o.profile_dir + "/chrome_trace" + tpfx +
                                       std::to_string(o.gmm_opt) + "_" + mode + ".json";
                full5_profile::write_cluster_summary_json(sp, {summary});
                full5_profile::write_chrome_trace_json(tp, ctx.host_cfg, *h_prof, 9u);
            }
        }
        ctx.free_all();
    }
    ACL_CHECK(aclrtBinaryUnLoad(bin_prof));

    ACL_CHECK(aclrtDestroyStream(stream));
    ACL_CHECK(aclrtResetDevice(o.device));
    ACL_CHECK(aclFinalize());
    std::printf("WGS_DONE mod=%s w_mode=%s gmm_tile=%s nw=%u pool_map=%s opt=%u w_slot_gap=%u w_nblock_gap=%u status=PASS\n",
                mod_tag.c_str(), o.w_mode.c_str(), o.gmm_tile.c_str(), o.nw, o.pool_map.c_str(), o.gmm_opt, o.w_slot_gap_us, o.w_nblock_gap_us);
    return 0;
}
