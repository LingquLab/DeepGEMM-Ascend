// Copyright (c) 2026, DeepGEMM Ascend contributors.
// Stage 1 Ascend A5 Host runner for weights_snapshot.asc (v2 3+3 weight pool + K32 row-sharding).
// Tests 16 AIV0s belonging to 16 distinct AICs in both:
//   - dual-domain balanced placement: AIC 0..7 + AIC 16..23, sub_block_id == 0
//   - single-domain placement:        AIC 0..15, sub_block_id == 0
//
// Build on Ascend A5 host:
//   g++ -std=c++20 -O2 -Ideep_gemm/include -I"${ASCEND_HOME_PATH}/include"
//     tests/megamoe_pooled/weights_snapshot_host.cpp
//     -L"${ASCEND_HOME_PATH}/lib64" -lascendcl -o /tmp/weights_snapshot_host
//
// Run:
//   /tmp/weights_snapshot_host /tmp/weights_snapshot.o <device_id>

#include <acl/acl.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <vector>

#include <deep_gemm/megamoe_pooled/weights/config.hpp>

using namespace deep_gemm::megamoe_pooled;
using namespace deep_gemm::megamoe_pooled::weights;

namespace {

#define ACL_CHECK(expr)                                                                         \
    do {                                                                                        \
        aclError _e = (expr);                                                                   \
        if (_e != ACL_SUCCESS) {                                                                \
            std::fprintf(stderr, "ACL error %d at %s:%d: %s\n", _e, __FILE__, __LINE__, #expr); \
            const char* _msg = aclGetRecentErrMsg();                                            \
            if (_msg) std::fprintf(stderr, "%.1000s\n", _msg);                                  \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

std::vector<uint8_t> read_binary(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        std::fprintf(stderr, "Failed to open kernel binary: %s\n", path);
        std::exit(1);
    }
    const auto sz = f.tellg();
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(buf.data()), sz);
    return buf;
}

// Build a PoolMap assigning strictly AIV0 (sub_block_id == 0) of 16 distinct AICs to PoolId::kWeights.
PoolMap make_aiv0_distinct_aic_pool_map(uint32_t workers, bool dual_domain) {
    PoolMap m{};
    for (uint32_t i = 0u; i < kMaxAICores; ++i) {
        m.aic_pool[i] = kNone;
        m.aic_local_id[i] = kNone;
    }
    for (uint32_t i = 0u; i < kMaxAIVCores; ++i) {
        m.aiv_pool[i] = kNone;
        m.aiv_local_id[i] = kNone;
    }
    m.pool_size[static_cast<uint32_t>(PoolId::kWeights)] = workers;
    // Assign AIC 0 to G slot so PoolMap can also pass default G check when needed
    m.pool_size[static_cast<uint32_t>(PoolId::kGmm)] = 1u;
    m.aic_pool[0] = static_cast<uint32_t>(PoolId::kGmm);
    m.aic_local_id[0] = 0u;

    uint32_t assigned = 0u;
    if (dual_domain) {
        const uint32_t d0 = (workers + 1u) / 2u;
        const uint32_t d1 = workers / 2u;
        for (uint32_t i = 0u; i < d0; ++i) {
            const uint32_t aiv_idx = 2u * i;  // core_idx = i (domain 0), sub = 0 (AIV0)
            m.aiv_pool[aiv_idx] = static_cast<uint32_t>(PoolId::kWeights);
            m.aiv_local_id[aiv_idx] = assigned++;
        }
        for (uint32_t i = 0u; i < d1; ++i) {
            const uint32_t core = deep_gemm::kNumAICoresPerDomain + i;  // domain 1: 16..23
            const uint32_t aiv_idx = 2u * core;              // sub = 0 (AIV0)
            m.aiv_pool[aiv_idx] = static_cast<uint32_t>(PoolId::kWeights);
            m.aiv_local_id[aiv_idx] = assigned++;
        }
    } else {
        for (uint32_t i = 0u; i < workers; ++i) {
            const uint32_t aiv_idx = 2u * i;  // core_idx = 0..15, sub = 0 (AIV0)
            m.aiv_pool[aiv_idx] = static_cast<uint32_t>(PoolId::kWeights);
            m.aiv_local_id[aiv_idx] = assigned++;
        }
    }
    return m;
}

bool verify_expert(const std::vector<uint8_t>& w4, const std::vector<uint8_t>& w_pool,
                   uint32_t layer_idx, uint32_t expert, uint32_t slot, uint32_t H, uint32_t I) {
    const uint64_t slot_bytes = (layer_idx == 0u) ? w1_slot_bytes(H, I) : w2_slot_bytes(H, I);
    const uint64_t src_off = (layer_idx == 0u) ? w4_l1_expert_byte_offset(expert, H, I)
                                               : w4_l2_expert_byte_offset(expert, H, I);
    const uint64_t dst_off = static_cast<uint64_t>(slot) * slot_bytes;
    for (uint64_t b = 0u; b < slot_bytes / 2u; ++b) {
        const uint8_t packed = w4[src_off + b];
        const uint8_t lo = expand_fp4_nibble(static_cast<uint8_t>(packed & 0x0fu));
        const uint8_t hi = expand_fp4_nibble(static_cast<uint8_t>(packed >> 4u));
        if (w_pool[dst_off + 2u * b] != lo || w_pool[dst_off + 2u * b + 1u] != hi) {
            std::fprintf(stderr, "Mismatch layer=%u expert=%u slot=%u byte=%llu got=(0x%02x,0x%02x) exp=(0x%02x,0x%02x)\n",
                         layer_idx, expert, slot, static_cast<unsigned long long>(b),
                         w_pool[dst_off + 2u * b], w_pool[dst_off + 2u * b + 1u], lo, hi);
            return false;
        }
    }
    return true;
}

struct CaseSpec {
    const char* name;
    uint32_t L;
    uint32_t workers;
    uint32_t H;
    uint32_t I;
    bool dual_domain;
    bool with_mock_g;
    std::vector<uint32_t> expert_counts;  // empty = leave pending (all expanded)
    bool inject_abort = false;
};

int run_functional_case(aclrtFuncHandle fn, aclrtStream stream, const CaseSpec& cs) {
    RunConfig cfg{};
    cfg.protocol_version = kProtocolVersion;
    cfg.epoch = 7u;
    cfg.shape.num_ranks = 1u;
    cfg.shape.rank = 0u;
    cfg.shape.num_experts = cs.L;
    cfg.shape.num_shared_experts = 0u;
    cfg.shape.num_tokens = 1u;
    cfg.shape.num_max_tokens_per_rank = 1u;
    cfg.shape.num_topk = 1u;
    cfg.shape.hidden = cs.H;
    cfg.shape.intermediate_hidden = cs.I;
    cfg.shape.num_block_slots = 1u;
    cfg.pool_map = make_aiv0_distinct_aic_pool_map(cs.workers, cs.dual_domain);
    cfg.timeout_cycles = 2'000'000'000ull;  // 2 s at 1 GHz

    PoolPrivateSizes priv{};
    priv.w_private_bytes = required_w_private_bytes(cs.workers, true);
    if (!build_region_table(cfg.shape, priv, cfg.regions)) {
        std::fprintf(stderr, "build_region_table failed for %s\n", cs.name);
        return 1;
    }

    const uint64_t w4_l1_bytes = static_cast<uint64_t>(cs.L) * w1_slot_bytes(cs.H, cs.I) / 2u;
    const uint64_t w4_l2_bytes = static_cast<uint64_t>(cs.L) * w2_slot_bytes(cs.H, cs.I) / 2u;

    void* dev_ws = nullptr;
    void* dev_w4_l1 = nullptr;
    void* dev_w4_l2 = nullptr;
    void* dev_cfg = nullptr;
    ACL_CHECK(aclrtMalloc(&dev_ws, cfg.regions.total_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&dev_w4_l1, w4_l1_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&dev_w4_l2, w4_l2_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&dev_cfg, sizeof(RunConfig), ACL_MEM_MALLOC_HUGE_FIRST));

    cfg.workspace_base = reinterpret_cast<uint64_t>(dev_ws);
    cfg.workspace_bytes = cfg.regions.total_bytes;
    cfg.w4_l1 = reinterpret_cast<uint64_t>(dev_w4_l1);
    cfg.w4_l2 = reinterpret_cast<uint64_t>(dev_w4_l2);
    cfg.wsf_l1 = 0x310000000ull;
    cfg.wsf_l2 = 0x330000000ull;

    validate_run_config(cfg, false, pool_mask(PoolId::kW) | pool_mask(PoolId::kG));

    std::vector<uint8_t> h_w4_l1(w4_l1_bytes), h_w4_l2(w4_l2_bytes);
    for (uint64_t i = 0u; i < w4_l1_bytes; ++i) {
        h_w4_l1[i] = static_cast<uint8_t>((i * 37u + (i >> 8u) * 13u + 0x11u) & 0xffu);
    }
    for (uint64_t i = 0u; i < w4_l2_bytes; ++i) {
        h_w4_l2[i] = static_cast<uint8_t>((i * 53u + (i >> 8u) * 29u + 0xa5u) & 0xffu);
    }

    ACL_CHECK(aclrtMemset(dev_ws, cfg.regions.total_bytes, 0, cfg.regions.total_bytes));
    // Poison W1Pool/W2Pool to prove W wrote every byte
    ACL_CHECK(aclrtMemset(static_cast<uint8_t*>(dev_ws) + cfg.regions.w1_pool.offset,
                          cfg.regions.w1_pool.bytes, 0x5a, cfg.regions.w1_pool.bytes));
    ACL_CHECK(aclrtMemset(static_cast<uint8_t*>(dev_ws) + cfg.regions.w2_pool.offset,
                          cfg.regions.w2_pool.bytes, 0x5a, cfg.regions.w2_pool.bytes));

    if (!cs.expert_counts.empty()) {
        std::vector<ExpertBlockCountSlot> slots(cs.L);
        std::memset(slots.data(), 0, slots.size() * sizeof(ExpertBlockCountSlot));
        for (uint32_t e = 0u; e < cs.L; ++e) {
            slots[e].count = cs.expert_counts[e];
            slots[e].ready_epoch = cfg.epoch;
        }
        ACL_CHECK(aclrtMemcpy(static_cast<uint8_t*>(dev_ws) + cfg.regions.expert_block_count.offset,
                              slots.size() * sizeof(ExpertBlockCountSlot),
                              slots.data(), slots.size() * sizeof(ExpertBlockCountSlot),
                              ACL_MEMCPY_HOST_TO_DEVICE));
    }

    if (cs.inject_abort) {
        uint32_t ep = cfg.epoch;
        const uint64_t abort_off = cfg.regions.abort_slots.offset +
                                   static_cast<uint64_t>(PoolId::kG) * kSignalStrideBytes;
        ACL_CHECK(aclrtMemcpy(static_cast<uint8_t*>(dev_ws) + abort_off, sizeof(ep),
                              &ep, sizeof(ep), ACL_MEMCPY_HOST_TO_DEVICE));
    }

    ACL_CHECK(aclrtMemcpy(dev_w4_l1, w4_l1_bytes, h_w4_l1.data(), w4_l1_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(dev_w4_l2, w4_l2_bytes, h_w4_l2.data(), w4_l2_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(dev_cfg, sizeof(RunConfig), &cfg, sizeof(RunConfig), ACL_MEMCPY_HOST_TO_DEVICE));

    struct KernelArgs {
        void* cfg_ptr;
        uint32_t enable_mock_g;
        uint32_t pad;
    } kargs{dev_cfg, cs.with_mock_g ? 1u : 0u, 0u};

    ACL_CHECK(aclrtLaunchKernelWithHostArgs(fn, kMaxAICores, stream, nullptr, &kargs, sizeof(kargs), nullptr, 0));
    ACL_CHECK(aclrtSynchronizeStream(stream));

    uint32_t w_end = 0u;
    ACL_CHECK(aclrtMemcpy(&w_end, sizeof(w_end),
                          static_cast<uint8_t*>(dev_ws) + cfg.regions.w_end.offset,
                          sizeof(w_end), ACL_MEMCPY_DEVICE_TO_HOST));

    std::vector<WorkerTimingSlot> timing(cs.workers);
    const uint64_t t_off = cfg.regions.w_private.offset + (1ull + 2ull * cs.workers) * kSignalStrideBytes;
    ACL_CHECK(aclrtMemcpy(timing.data(), timing.size() * sizeof(WorkerTimingSlot),
                          static_cast<uint8_t*>(dev_ws) + t_off,
                          timing.size() * sizeof(WorkerTimingSlot), ACL_MEMCPY_DEVICE_TO_HOST));

    // Audit physical placement: strictly 16 distinct AIC core_idx, all sub_block_id == 0 (AIV0)
    std::set<uint64_t> distinct_aics;
    for (uint32_t i = 0u; i < cs.workers; ++i) {
        if (timing[i].reserved[1] != 0ull) {
            std::fprintf(stderr, "FAIL %s: worker %u ran on sub_block_id=%llu (expected 0/AIV0)\n",
                         cs.name, i, static_cast<unsigned long long>(timing[i].reserved[1]));
            return 1;
        }
        distinct_aics.insert(timing[i].reserved[0]);
    }
    if (distinct_aics.size() != cs.workers) {
        std::fprintf(stderr, "FAIL %s: expected %u distinct AICs, got %zu\n",
                     cs.name, cs.workers, distinct_aics.size());
        return 1;
    }

    if (cs.inject_abort) {
        if (w_end != 0u) {
            std::fprintf(stderr, "FAIL %s: WEnd=%u forged despite Abort\n", cs.name, w_end);
            return 1;
        }
        std::printf("[PASS] %-36s (16 distinct AIC AIV0 verified, Abort stopped cleanly, WEnd=0)\n", cs.name);
        ACL_CHECK(aclrtFree(dev_cfg));
        ACL_CHECK(aclrtFree(dev_w4_l2));
        ACL_CHECK(aclrtFree(dev_w4_l1));
        ACL_CHECK(aclrtFree(dev_ws));
        return 0;
    }

    if (w_end != cfg.epoch) {
        ErrorSlot err{};
        ACL_CHECK(aclrtMemcpy(&err, sizeof(err),
                              static_cast<uint8_t*>(dev_ws) + cfg.regions.error_slots.offset +
                                  static_cast<uint64_t>(PoolId::kW) * kErrorStrideBytes,
                              sizeof(err), ACL_MEMCPY_DEVICE_TO_HOST));
        std::fprintf(stderr, "FAIL %s: WEnd=%u expected=%u err=(code=%u obj=%u exp=%u obs=%u)\n",
                     cs.name, w_end, cfg.epoch, err.record.code, err.record.object_id,
                     err.record.expected, err.record.observed);
        return 1;
    }

    std::vector<uint8_t> h_w1(cfg.regions.w1_pool.bytes), h_w2(cfg.regions.w2_pool.bytes);
    ACL_CHECK(aclrtMemcpy(h_w1.data(), h_w1.size(),
                          static_cast<uint8_t*>(dev_ws) + cfg.regions.w1_pool.offset,
                          h_w1.size(), ACL_MEMCPY_DEVICE_TO_HOST));
    ACL_CHECK(aclrtMemcpy(h_w2.data(), h_w2.size(),
                          static_cast<uint8_t*>(dev_ws) + cfg.regions.w2_pool.offset,
                          h_w2.size(), ACL_MEMCPY_DEVICE_TO_HOST));

    for (uint32_t s = 0u; s < kWeightPoolSlots; ++s) {
        if (s >= cs.L) continue;
        uint32_t last_e = s;
        while (last_e + kWeightPoolSlots < cs.L) last_e += kWeightPoolSlots;
        const bool is_empty = (!cs.expert_counts.empty() && cs.expert_counts[last_e] == 0u);
        if (!is_empty) {
            if (!verify_expert(h_w4_l1, h_w1, 0u, last_e, s, cs.H, cs.I) ||
                !verify_expert(h_w4_l2, h_w2, 1u, last_e, s, cs.H, cs.I)) {
                return 1;
            }
        }
    }

    uint64_t min_b = timing[0].begin_cycle, max_e = timing[0].end_cycle, total_bytes = 0u;
    for (uint32_t i = 0u; i < cs.workers; ++i) {
        if (timing[i].begin_cycle < min_b) min_b = timing[i].begin_cycle;
        if (timing[i].end_cycle > max_e) max_e = timing[i].end_cycle;
        total_bytes += timing[i].expanded_bytes;
    }
    const double us = static_cast<double>(max_e - min_b) / 1000.0;
    std::printf("[PASS] %-36s L=%u AIV0=%u(%s) span=%.3f us expanded=%.2f MiB\n",
                cs.name, cs.L, cs.workers, cs.dual_domain ? "dual-dom" : "dom0",
                us, static_cast<double>(total_bytes) / (1024.0 * 1024.0));

    ACL_CHECK(aclrtFree(dev_cfg));
    ACL_CHECK(aclrtFree(dev_w4_l2));
    ACL_CHECK(aclrtFree(dev_w4_l1));
    ACL_CHECK(aclrtFree(dev_ws));
    return 0;
}

int run_perf_bench(aclrtFuncHandle fn, aclrtStream stream, const char* label,
                   uint32_t L, uint32_t workers, uint32_t H, uint32_t I,
                   bool dual_domain, uint32_t num_sets, uint32_t warmup, uint32_t iters) {
    RunConfig base_cfg{};
    base_cfg.protocol_version = kProtocolVersion;
    base_cfg.epoch = 7u;
    base_cfg.shape.num_ranks = 1u;
    base_cfg.shape.rank = 0u;
    base_cfg.shape.num_experts = L;
    base_cfg.shape.num_shared_experts = 0u;
    base_cfg.shape.num_tokens = 1u;
    base_cfg.shape.num_max_tokens_per_rank = 1u;
    base_cfg.shape.num_topk = 1u;
    base_cfg.shape.hidden = H;
    base_cfg.shape.intermediate_hidden = I;
    base_cfg.shape.num_block_slots = 1u;
    base_cfg.pool_map = make_aiv0_distinct_aic_pool_map(workers, dual_domain);
    base_cfg.timeout_cycles = 2'000'000'000ull;

    PoolPrivateSizes priv{};
    priv.w_private_bytes = required_w_private_bytes(workers, true);
    if (!build_region_table(base_cfg.shape, priv, base_cfg.regions)) return 1;

    const uint64_t w4_l1_bytes = static_cast<uint64_t>(L) * w1_slot_bytes(H, I) / 2u;
    const uint64_t w4_l2_bytes = static_cast<uint64_t>(L) * w2_slot_bytes(H, I) / 2u;

    struct SetBuffers {
        void* dev_ws = nullptr;
        void* dev_w4_l1 = nullptr;
        void* dev_w4_l2 = nullptr;
        void* dev_cfg = nullptr;
    };
    std::vector<SetBuffers> sets(num_sets);
    for (uint32_t si = 0u; si < num_sets; ++si) {
        auto& sb = sets[si];
        ACL_CHECK(aclrtMalloc(&sb.dev_ws, base_cfg.regions.total_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
        ACL_CHECK(aclrtMalloc(&sb.dev_w4_l1, w4_l1_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
        ACL_CHECK(aclrtMalloc(&sb.dev_w4_l2, w4_l2_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
        ACL_CHECK(aclrtMalloc(&sb.dev_cfg, sizeof(RunConfig), ACL_MEM_MALLOC_HUGE_FIRST));

        RunConfig cfg = base_cfg;
        cfg.workspace_base = reinterpret_cast<uint64_t>(sb.dev_ws);
        cfg.workspace_bytes = cfg.regions.total_bytes;
        cfg.w4_l1 = reinterpret_cast<uint64_t>(sb.dev_w4_l1);
        cfg.w4_l2 = reinterpret_cast<uint64_t>(sb.dev_w4_l2);
        cfg.wsf_l1 = 0x310000000ull;
        cfg.wsf_l2 = 0x330000000ull;

        ACL_CHECK(aclrtMemset(sb.dev_ws, cfg.regions.total_bytes, 0, cfg.regions.total_bytes));
        ACL_CHECK(aclrtMemset(sb.dev_w4_l1, w4_l1_bytes, static_cast<int32_t>(0x37 + si), w4_l1_bytes));
        ACL_CHECK(aclrtMemset(sb.dev_w4_l2, w4_l2_bytes, static_cast<int32_t>(0x5c + si), w4_l2_bytes));
        ACL_CHECK(aclrtMemcpy(sb.dev_cfg, sizeof(RunConfig), &cfg, sizeof(RunConfig), ACL_MEMCPY_HOST_TO_DEVICE));
    }

    std::vector<double> samples;
    samples.reserve(iters);
    std::vector<WorkerTimingSlot> timing(workers);
    const uint64_t t_off = base_cfg.regions.w_private.offset + (1ull + 2ull * workers) * kSignalStrideBytes;

    for (uint32_t r = 0u; r < warmup + iters; ++r) {
        const auto& sb = sets[r % num_sets];
        struct KernelArgs {
            void* cfg_ptr;
            uint32_t enable_mock_g;
            uint32_t pad;
        } kargs{sb.dev_cfg, L > kWeightPoolSlots ? 1u : 0u, 0u};

        ACL_CHECK(aclrtMemset(static_cast<uint8_t*>(sb.dev_ws) + base_cfg.regions.local_signal_zero_begin,
                              base_cfg.regions.local_signal_zero_bytes, 0, base_cfg.regions.local_signal_zero_bytes));
        ACL_CHECK(aclrtLaunchKernelWithHostArgs(fn, kMaxAICores, stream, nullptr, &kargs, sizeof(kargs), nullptr, 0));
        ACL_CHECK(aclrtSynchronizeStream(stream));

        uint32_t w_end = 0u;
        ACL_CHECK(aclrtMemcpy(&w_end, sizeof(w_end),
                              static_cast<uint8_t*>(sb.dev_ws) + base_cfg.regions.w_end.offset,
                              sizeof(w_end), ACL_MEMCPY_DEVICE_TO_HOST));
        if (w_end != base_cfg.epoch) {
            std::fprintf(stderr, "PERF FAIL %s iter=%u WEnd=%u\n", label, r, w_end);
            return 1;
        }
        if (r >= warmup) {
            ACL_CHECK(aclrtMemcpy(timing.data(), timing.size() * sizeof(WorkerTimingSlot),
                                  static_cast<uint8_t*>(sb.dev_ws) + t_off,
                                  timing.size() * sizeof(WorkerTimingSlot), ACL_MEMCPY_DEVICE_TO_HOST));
            uint64_t min_b = timing[0].begin_cycle, max_e = timing[0].end_cycle;
            for (uint32_t i = 1u; i < workers; ++i) {
                if (timing[i].begin_cycle < min_b) min_b = timing[i].begin_cycle;
                if (timing[i].end_cycle > max_e) max_e = timing[i].end_cycle;
            }
            samples.push_back(static_cast<double>(max_e - min_b) / 1000.0);
        }
    }

    std::sort(samples.begin(), samples.end());
    double sum = 0.0;
    for (double x : samples) sum += x;
    const double mean = sum / static_cast<double>(samples.size());
    double var = 0.0;
    for (double x : samples) var += (x - mean) * (x - mean);
    const double sd = samples.size() > 1u ? std::sqrt(var / static_cast<double>(samples.size() - 1u)) : 0.0;
    const double median = samples[samples.size() / 2u];
    const double p95 = samples[static_cast<size_t>(0.95 * static_cast<double>(samples.size() - 1u))];
    const double write_bytes = static_cast<double>(L) * static_cast<double>(w1_slot_bytes(H, I) + w2_slot_bytes(H, I));
    const double io_bytes = write_bytes * 1.5;
    const double write_gbps = (write_bytes / 1e9) / (mean / 1e6);
    const double io_gbps = (io_bytes / 1e9) / (mean / 1e6);

    std::printf("[PERF] %-36s sets=%u mean=%.3f us med=%.3f min=%.3f max=%.3f p95=%.3f sd=%.3f | wr=%.1f GB/s io=%.1f GB/s (wr=%.2f MiB, io=%.2f MiB)\n",
                label, num_sets, mean, median, samples.front(), samples.back(), p95, sd,
                write_gbps, io_gbps, write_bytes / (1024.0 * 1024.0), io_bytes / (1024.0 * 1024.0));

    for (auto& sb : sets) {
        ACL_CHECK(aclrtFree(sb.dev_cfg));
        ACL_CHECK(aclrtFree(sb.dev_w4_l2));
        ACL_CHECK(aclrtFree(sb.dev_w4_l1));
        ACL_CHECK(aclrtFree(sb.dev_ws));
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <weights_snapshot.o> <device_id>\n", argv[0]);
        return 1;
    }
    const int device_id = std::atoi(argv[2]);
    ACL_CHECK(aclInit(nullptr));
    ACL_CHECK(aclrtSetDevice(device_id));
    aclrtStream stream = nullptr;
    ACL_CHECK(aclrtCreateStream(&stream));

    auto bin_data = read_binary(argv[1]);
    aclrtBinHandle bin = nullptr;
    aclrtFuncHandle fn = nullptr;
    ACL_CHECK(aclrtBinaryLoadFromData(bin_data.data(), bin_data.size(), nullptr, &bin));
    ACL_CHECK(aclrtBinaryGetFunction(bin, "pooled_weights_snapshot", &fn));

    const std::vector<CaseSpec> cases = {
        {"L1_16xAIV0_dual_domain",            1u, 16u, 5120u, 2304u, true,  false, {}, false},
        {"L1_16xAIV0_dom0_contiguous",        1u, 16u, 5120u, 2304u, false, false, {}, false},
        {"L3_16xAIV0_dual_domain",            3u, 16u, 5120u, 2304u, true,  false, {}, false},
        {"L6_16xAIV0_dual_domain_mockG",      6u, 16u, 5120u, 2304u, true,  true,  {}, false},
        {"L6_16xAIV0_dom0_mockG",             6u, 16u, 5120u, 2304u, false, true,  {}, false},
        {"L7_16xAIV0_dual_domain_mockG",      7u, 16u, 5120u, 2304u, true,  true,  {}, false},
        {"L7_empty_e0_e3_e5_lockstep",        7u, 16u, 5120u, 2304u, true,  true,  {0u, 2u, 1u, 0u, 3u, 0u, 1u}, false},
        {"L6_all_empty_zero_routing",         6u, 16u, 5120u, 2304u, true,  true,  {0u, 0u, 0u, 0u, 0u, 0u}, false},
        {"L6_abort_stop_cleanly",             6u, 16u, 5120u, 2304u, true,  true,  {}, true},
    };
    for (const auto& cs : cases) {
        if (run_functional_case(fn, stream, cs) != 0) return 1;
    }

    if (run_perf_bench(fn, stream, "L3_3+3_prefill_fixed_dual_dom", 3u, 16u, 5120u, 2304u, true,  1u, 20u, 100u) != 0) return 1;
    if (run_perf_bench(fn, stream, "L3_3+3_prefill_fixed_dom0",     3u, 16u, 5120u, 2304u, false, 1u, 20u, 100u) != 0) return 1;
    if (run_perf_bench(fn, stream, "L3_3+3_prefill_rot4_dual_dom",  3u, 16u, 5120u, 2304u, true,  4u, 12u, 80u)  != 0) return 1;
    if (run_perf_bench(fn, stream, "L3_3+3_prefill_rot4_dom0",      3u, 16u, 5120u, 2304u, false, 4u, 12u, 80u)  != 0) return 1;
    if (run_perf_bench(fn, stream, "L6_303.75MiB_fixed_dual_dom",   6u, 16u, 5120u, 2304u, true,  1u, 10u, 50u)  != 0) return 1;

    ACL_CHECK(aclrtBinaryUnLoad(bin));
    ACL_CHECK(aclrtDestroyStream(stream));
    ACL_CHECK(aclrtResetDevice(device_id));
    ACL_CHECK(aclFinalize());
    std::printf("ALL NPU Stage 1 weights_snapshot tests PASSED.\n");
    return 0;
}
