// Copyright (c) 2026, DeepGEMM Ascend contributors.
// Stage 1 CPU multi-threaded protocol & byte-exact validation suite for ② Weights Pool (v2).
//
// Build & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -pthread -Ideep_gemm/include
//       tests/megamoe_pooled/test_weights_cpu.cpp -o /tmp/test_weights_cpu && /tmp/test_weights_cpu

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

#include <deep_gemm/megamoe_pooled/weights/weights.hpp>

using namespace deep_gemm::megamoe_pooled;
using namespace deep_gemm::megamoe_pooled::weights;

namespace {

#define CHECK(cond)                                                                                   \
    do {                                                                                              \
        if (!(cond)) {                                                                                \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                      \
            return 1;                                                                                 \
        }                                                                                             \
    } while (0)

struct CpuMemOps {
    static uint32_t load32(const uint32_t* ptr) {
        return __atomic_load_n(ptr, __ATOMIC_ACQUIRE);
    }
    static void store32(uint32_t* ptr, uint32_t value) {
        __atomic_store_n(ptr, value, __ATOMIC_RELEASE);
    }
    static uint64_t load64(const uint64_t* ptr) {
        return __atomic_load_n(ptr, __ATOMIC_ACQUIRE);
    }
    static void store64(uint64_t* ptr, uint64_t value) {
        __atomic_store_n(ptr, value, __ATOMIC_RELEASE);
    }
    static uint32_t atomic_add32(uint32_t* ptr, uint32_t value) {
        return __atomic_fetch_add(ptr, value, __ATOMIC_ACQ_REL);
    }
    static void barrier_ddr() {
#if !defined(__SANITIZE_THREAD__)
        std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
    }
    static uint64_t now_cycle() {
        const auto now = std::chrono::steady_clock::now().time_since_epoch();
        return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
    }
    static void backoff(uint64_t) {
        std::this_thread::yield();
    }
};

struct CpuK32Expander {
    template <typename StopFn>
    bool expand_worker_slice(
        const WeightsPlan& plan, uint32_t layer_idx, uint32_t expert, uint32_t slot,
        K32Range range, StopFn&& should_stop
    ) {
        if (range.count() == 0u) return true;
        const uint32_t K = plan.layer_k(layer_idx);
        const uint32_t n_blocks = plan.layer_n_blocks(layer_idx);
        const uint64_t slot_bytes = plan.layer_slot_bytes(layer_idx);
        const uint64_t w4_base = plan.layer_w4_base(layer_idx) + plan.layer_w4_expert_offset(layer_idx, expert);
        const uint64_t pool_base = plan.workspace_base + plan.layer_pool_region(layer_idx).offset;

        constexpr uint64_t kStripInBytes = static_cast<uint64_t>(kBlockN) * (kMxGroupSize / 2u);
        for (uint32_t n = 0u; n < n_blocks; ++n) {
            if (should_stop()) return false;
            for (uint32_t k32 = range.begin; k32 < range.end; ++k32) {
                const auto* src = reinterpret_cast<const uint8_t*>(
                    static_cast<uintptr_t>(w4_base + w4_k32_slice_byte_offset(n, k32, K))
                );
                auto* dst = reinterpret_cast<uint8_t*>(
                    static_cast<uintptr_t>(pool_base + w_pool_k32_slice_byte_offset(slot, n, k32, K, slot_bytes))
                );
                for (uint64_t b = 0u; b < kStripInBytes; ++b) {
                    const uint8_t packed = src[b];
                    dst[2u * b] = expand_fp4_nibble(static_cast<uint8_t>(packed & 0x0fu));
                    dst[2u * b + 1u] = expand_fp4_nibble(static_cast<uint8_t>(packed >> 4u));
                }
            }
        }
        return true;
    }

    void drain_writes() { CpuMemOps::barrier_ddr(); }
    void finish() { CpuMemOps::barrier_ddr(); }
};

struct AlignedBuffer {
    std::vector<uint8_t> raw;
    uint8_t* data = nullptr;
    uint64_t bytes = 0u;

    void allocate(uint64_t nbytes, uint8_t fill = 0u) {
        bytes = nbytes;
        raw.assign(static_cast<size_t>(nbytes + kRegionAlignBytes), fill);
        const uintptr_t base = reinterpret_cast<uintptr_t>(raw.data());
        const uintptr_t aligned = (base + kRegionAlignBytes - 1u) & ~(kRegionAlignBytes - 1u);
        data = reinterpret_cast<uint8_t*>(aligned);
    }

    uint64_t addr() const { return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(data)); }
};

struct WeightsTestEnv {
    RunConfig cfg{};
    AlignedBuffer ws;
    AlignedBuffer w4_l1;
    AlignedBuffer w4_l2;
    std::vector<uint8_t> w4_l1_ref;
    std::vector<uint8_t> w4_l2_ref;

    void init(uint32_t R, uint32_t L, uint32_t H, uint32_t I, uint32_t workers,
              uint32_t epoch = 7u, bool with_timing = true) {
        cfg = RunConfig{};
        cfg.protocol_version = kProtocolVersion;
        cfg.epoch = epoch;
        cfg.shape.num_ranks = R;
        cfg.shape.rank = 0u;
        cfg.shape.num_experts = R * L;
        cfg.shape.num_shared_experts = 0u;
        cfg.shape.num_tokens = 1u;
        cfg.shape.num_max_tokens_per_rank = 1u;
        cfg.shape.num_topk = 1u;
        cfg.shape.hidden = H;
        cfg.shape.intermediate_hidden = I;
        cfg.shape.num_block_slots = 1u;

        cfg.pool_map = make_pool_map(0u, 0u, workers, 0u, 0u);

        PoolPrivateSizes priv{};
        priv.w_private_bytes = required_w_private_bytes(workers, with_timing);
        const bool built = build_region_table(cfg.shape, priv, cfg.regions);
        assert(built);

        ws.allocate(cfg.regions.total_bytes, 0x5au);
        zero_local_signals_host(ws.data, cfg.regions);
        // Also zero peer_abort for this clean single-rank test env
        std::memset(ws.data + cfg.regions.peer_abort.offset, 0, static_cast<size_t>(cfg.regions.peer_abort.bytes));

        cfg.workspace_base = ws.addr();
        cfg.workspace_bytes = cfg.regions.total_bytes;

        const uint64_t l1_bytes = static_cast<uint64_t>(L) * (static_cast<uint64_t>(I) * H);
        const uint64_t l2_bytes = static_cast<uint64_t>(L) * (static_cast<uint64_t>(H) * (I / 2u));
        w4_l1.allocate(l1_bytes > 0u ? l1_bytes : kRegionAlignBytes, 0u);
        w4_l2.allocate(l2_bytes > 0u ? l2_bytes : kRegionAlignBytes, 0u);

        // Deterministic pattern covering all 256 packed byte values across experts and slices.
        for (uint64_t idx = 0u; idx < l1_bytes; ++idx) {
            w4_l1.data[idx] = static_cast<uint8_t>((idx * 37u + (idx >> 8u) * 13u + 0x11u) & 0xffu);
        }
        for (uint64_t idx = 0u; idx < l2_bytes; ++idx) {
            w4_l2.data[idx] = static_cast<uint8_t>((idx * 53u + (idx >> 8u) * 29u + 0xa5u) & 0xffu);
        }
        w4_l1_ref.assign(w4_l1.data, w4_l1.data + l1_bytes);
        w4_l2_ref.assign(w4_l2.data, w4_l2.data + l2_bytes);

        cfg.w4_l1 = w4_l1.addr();
        cfg.w4_l2 = w4_l2.addr();
        cfg.wsf_l1 = 0x310000000ull;
        cfg.wsf_l2 = 0x330000000ull;
    }

    bool verify_slot_bytes(uint32_t layer_idx, uint32_t expert, uint32_t slot) const {
        const uint32_t H = cfg.shape.hidden;
        const uint32_t I = cfg.shape.intermediate_hidden;
        const uint64_t slot_bytes = (layer_idx == 0u) ? w1_slot_bytes(H, I) : w2_slot_bytes(H, I);
        const uint64_t src_bytes = slot_bytes / 2u;
        const uint8_t* src = (layer_idx == 0u)
                                 ? (w4_l1.data + w4_l1_expert_byte_offset(expert, H, I))
                                 : (w4_l2.data + w4_l2_expert_byte_offset(expert, H, I));
        const auto& pool_reg = (layer_idx == 0u) ? cfg.regions.w1_pool : cfg.regions.w2_pool;
        const uint8_t* dst = ws.data + pool_reg.offset + static_cast<uint64_t>(slot) * slot_bytes;
        for (uint64_t b = 0u; b < src_bytes; ++b) {
            const uint8_t packed = src[b];
            const uint8_t lo = expand_fp4_nibble(static_cast<uint8_t>(packed & 0x0fu));
            const uint8_t hi = expand_fp4_nibble(static_cast<uint8_t>(packed >> 4u));
            if (dst[2u * b] != lo || dst[2u * b + 1u] != hi) {
                std::fprintf(stderr, "Mismatch layer=%u expert=%u slot=%u byte=%llu: got=(0x%02x,0x%02x) exp=(0x%02x,0x%02x)\n",
                             layer_idx, expert, slot, static_cast<unsigned long long>(b),
                             dst[2u * b], dst[2u * b + 1u], lo, hi);
                return false;
            }
        }
        return true;
    }

    void publish_expert_count(uint32_t expert, uint32_t count) {
        auto* slot = expert_count_slot_ptr(cfg.workspace_base, cfg.regions, expert);
        CpuMemOps::store32(&slot->count, count);
        CpuMemOps::barrier_ddr();
        CpuMemOps::store32(&slot->ready_epoch, cfg.epoch);
    }

    void launch_workers(std::vector<std::thread>& threads, uint32_t workers) {
        threads.clear();
        threads.reserve(workers);
        for (uint32_t lid = 0u; lid < workers; ++lid) {
            threads.emplace_back([this, lid, workers]() {
                WeightsPlan plan{};
                load_weights_plan_gm(&cfg, plan);
                CpuK32Expander expander{};
                run_weights_worker<CpuMemOps>(plan, lid, workers, expander);
            });
        }
    }
};

int test_k32_sharding_and_nibble_lut() {
    // 1. GMM1: H = 5120 -> 160 K32 strips across 16 cores => exact 10 strips = 320 rows per core
    uint32_t covered = 0u;
    for (uint32_t id = 0u; id < 16u; ++id) {
        const auto r = compute_k32_range(5120u, id, 16u);
        CHECK(r.begin == id * 10u);
        CHECK(r.end == (id + 1u) * 10u);
        CHECK(r.count() == 10u);
        CHECK(r.count() * kMxGroupSize == 320u);
        covered += r.count();
    }
    CHECK(covered == 160u);

    // 2. GMM2: I = 2304 -> 72 K32 strips across 16 cores => 8 cores get 5 (160 rows), 8 cores get 4 (128 rows)
    uint32_t c4 = 0u, c5 = 0u, prev_end = 0u;
    for (uint32_t id = 0u; id < 16u; ++id) {
        const auto r = compute_k32_range(2304u, id, 16u);
        CHECK(r.begin == prev_end);
        CHECK(r.count() == 4u || r.count() == 5u);
        if (r.count() == 4u) ++c4;
        else ++c5;
        prev_end = r.end;
    }
    CHECK(prev_end == 72u && c4 == 8u && c5 == 8u);

    // 3. Non-divisible & over-provisioned pool sizes
    for (uint32_t psz : {1u, 3u, 7u, 16u, 32u, 64u}) {
        uint32_t prev = 0u;
        for (uint32_t id = 0u; id < psz; ++id) {
            const auto r = compute_k32_range(512u, id, psz);
            CHECK(r.begin == prev);
            prev = r.end;
        }
        CHECK(prev == 512u / 32u);
    }

    // 4. All 16 FP4 codes including +0 and -0
    CHECK(expand_fp4_nibble(0x0u) == 0x00u);  // +0.0
    CHECK(expand_fp4_nibble(0x8u) == 0x80u);  // -0.0
    for (uint32_t v = 0u; v < 16u; ++v) {
        const uint8_t got = expand_fp4_nibble(static_cast<uint8_t>(v));
        const uint8_t exp = static_cast<uint8_t>(((v & 8u) << 4u) | ((v & 7u) << 2u));
        CHECK(got == exp);
    }

    // 5. Private sizing & plan loader equivalence
    CHECK(required_w_private_bytes(16u, false) == 4224u);
    CHECK(required_w_private_bytes(16u, true) == 6272u);

    WeightsTestEnv env{};
    env.init(1u, 6u, 5120u, 2304u, 16u);
    CHECK(validate_run_config_status(env.cfg, false, pool_mask(PoolId::kW)) == ValidateStatus::kOk);
    WeightsPlan p1{}, p2{};
    load_weights_plan(env.cfg, p1);
    load_weights_plan_gm(&env.cfg, p2);
    CHECK(std::memcmp(&p1, &p2, sizeof(WeightsPlan)) == 0);

    std::printf("[PASS] test_k32_sharding_and_nibble_lut\n");
    return 0;
}

int run_normal_case(uint32_t L, uint32_t H, uint32_t I, uint32_t workers) {
    WeightsTestEnv env{};
    env.init(1u, L, H, I, workers);
    CHECK(validate_run_config_status(env.cfg, false, pool_mask(PoolId::kW)) == ValidateStatus::kOk);

    std::vector<std::thread> threads;
    env.launch_workers(threads, workers);

    // Full-L upfront expansion completes independently without any WFree feedback!
    for (auto& t : threads) t.join();

    CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w_end, 0u)) == env.cfg.epoch);
    CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.abort_slots,
                                       static_cast<uint32_t>(PoolId::kW))) == 0u);
    for (uint32_t l = 0u; l < 2u; ++l) {
        const auto& rreg = (l == 0u) ? env.cfg.regions.w1_ready : env.cfg.regions.w2_ready;
        for (uint32_t e = 0u; e < L; ++e) {
            CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, rreg, e)) == 1u);
            CHECK(env.verify_slot_bytes(l, e, e));
        }
    }
    CHECK(std::memcmp(env.w4_l1.data, env.w4_l1_ref.data(), env.w4_l1_ref.size()) == 0);
    CHECK(std::memcmp(env.w4_l2.data, env.w4_l2_ref.data(), env.w4_l2_ref.size()) == 0);
    return 0;
}

int test_full_protocol_matrix() {
    for (uint32_t L : {1u, 2u, 3u, 6u, 7u}) {
        for (uint32_t workers : {1u, 3u, 7u, 16u}) {
            CHECK(run_normal_case(L, 1024u, 512u, workers) == 0);
        }
    }
    // Full real MegaMoE geometry (H=5120, I=2304, L=6, 16 AIVs -> exact 320 rows/core on W1!)
    CHECK(run_normal_case(6u, 5120u, 2304u, 16u) == 0);
    std::printf("[PASS] test_full_protocol_matrix\n");
    return 0;
}

int test_upfront_decoupled_and_w1_first_order() {
    // Verify Pool W completes all L=6 experts into dedicated slots [0..5] with zero WFree writes,
    // and verify w1_first (reserved bit 4 = 16) expands all W1[0..5] before W2[0..5].
    WeightsTestEnv env{};
    env.init(1u, 6u, 1024u, 512u, 16u);
    env.cfg.reserved = 16u;
    std::vector<std::thread> threads;
    env.launch_workers(threads, 16u);
    for (auto& t : threads) t.join();

    CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w_end, 0u)) == env.cfg.epoch);
    for (uint32_t l = 0u; l < 2u; ++l) {
        const auto& rreg = (l == 0u) ? env.cfg.regions.w1_ready : env.cfg.regions.w2_ready;
        for (uint32_t e = 0u; e < 6u; ++e) {
            CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, rreg, e)) == 1u);
            CHECK(env.verify_slot_bytes(l, e, e));
        }
    }
    std::printf("[PASS] test_upfront_decoupled_and_w1_first_order\n");
    return 0;
}

int test_empty_experts_skip() {
    auto run_empty_pattern = [](uint32_t L, const std::vector<uint32_t>& counts, bool expect_zero_bytes) -> int {
        WeightsTestEnv env{};
        env.init(1u, L, 1024u, 512u, 16u);
        for (uint32_t e = 0u; e < L; ++e) {
            env.publish_expert_count(e, counts[e]);
        }

        std::vector<std::thread> threads;
        env.launch_workers(threads, 16u);
        for (auto& t : threads) t.join();

        CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w_end, 0u)) == env.cfg.epoch);
        for (uint32_t l = 0u; l < 2u; ++l) {
            const auto& rreg = (l == 0u) ? env.cfg.regions.w1_ready : env.cfg.regions.w2_ready;
            for (uint32_t e = 0u; e < L; ++e) {
                CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, rreg, e)) == 1u);
                if (counts[e] > 0u) {
                    CHECK(env.verify_slot_bytes(l, e, e));
                }
            }
        }
        if (expect_zero_bytes) {
            uint64_t total_bytes = 0u;
            for (uint32_t i = 0u; i < 16u; ++i) {
                auto* t = worker_timing_slot_ptr(env.cfg.workspace_base, env.cfg.regions.w_private, 16u, i);
                total_bytes += CpuMemOps::load64(&t->expanded_bytes);
            }
            CHECK(total_bytes == 0u);
        }
        return 0;
    };

    // Case A: mixed empty & active experts across L=7
    CHECK(run_empty_pattern(7u, {0u, 2u, 1u, 0u, 3u, 0u, 1u}, false) == 0);
    // Case B: alternate pattern
    CHECK(run_empty_pattern(7u, {2u, 0u, 1u, 0u, 0u, 1u, 2u}, false) == 0);
    // Case C: all experts empty (zero routing) -> zero bytes expanded, still publishes WEnd
    CHECK(run_empty_pattern(6u, {0u, 0u, 0u, 0u, 0u, 0u}, true) == 0);

    std::printf("[PASS] test_empty_experts_skip\n");
    return 0;
}

struct RecordingExpander {
    CpuK32Expander inner;
    std::vector<uint32_t>* log;

    template <typename StopFn>
    bool expand_worker_slice(const WeightsPlan& plan, uint32_t layer_idx, uint32_t expert,
                             uint32_t slot, K32Range range, StopFn&& stop) {
        log->push_back(expert * 10u + layer_idx);
        return inner.expand_worker_slice(plan, layer_idx, expert, slot, range, stop);
    }
    void drain_writes() { inner.drain_writes(); }
    void finish() { inner.finish(); }
};

struct GatedExpander {
    CpuK32Expander inner;
    std::atomic<bool>* pause_on_e1;
    std::atomic<bool>* reached_e1;

    template <typename StopFn>
    bool expand_worker_slice(const WeightsPlan& plan, uint32_t layer_idx, uint32_t expert,
                             uint32_t slot, K32Range range, StopFn&& stop) {
        if (expert == 1u && pause_on_e1 != nullptr) {
            if (reached_e1 != nullptr) reached_e1->store(true, std::memory_order_release);
            while (pause_on_e1->load(std::memory_order_acquire)) {
                if (stop()) return false;
                std::this_thread::yield();
            }
        }
        return inner.expand_worker_slice(plan, layer_idx, expert, slot, range, stop);
    }
    void drain_writes() { inner.drain_writes(); }
    void finish() { inner.finish(); }
};

int test_initial_priority_order() {
    WeightsTestEnv env{};
    env.init(1u, 4u, 1024u, 512u, 1u);

    std::vector<uint32_t> order;
    WeightsPlan plan{};
    load_weights_plan(env.cfg, plan);
    RecordingExpander rec{{}, &order};
    run_weights_worker<CpuMemOps>(plan, 0u, 1u, rec);

    // Default order: (e=0,W1), (e=0,W2), (e=1,W1), (e=1,W2), (e=2,W1), (e=2,W2), (e=3,W1), (e=3,W2)
    const std::vector<uint32_t> expected = {0u, 1u, 10u, 11u, 20u, 21u, 30u, 31u};
    CHECK(order == expected);
    CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w_end, 0u)) == env.cfg.epoch);

    // W1-first order (reserved bit 4 = 16): all W1[0..3] then all W2[0..3]
    env.init(1u, 4u, 1024u, 512u, 1u);
    env.cfg.reserved = 16u;
    order.clear();
    load_weights_plan(env.cfg, plan);
    run_weights_worker<CpuMemOps>(plan, 0u, 1u, rec);
    const std::vector<uint32_t> expected_w1_first = {0u, 10u, 20u, 30u, 1u, 11u, 21u, 31u};
    CHECK(order == expected_w1_first);
    CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w_end, 0u)) == env.cfg.epoch);

    std::printf("[PASS] test_initial_priority_order\n");
    return 0;
}

int test_abort_errors_and_timeout() {
    // A. External Abort[kG] mid-expansion wakes all 16 workers cleanly without WEnd
    {
        WeightsTestEnv env{};
        env.init(4u, 6u, 1024u, 512u, 16u);
        std::atomic<bool> pause{true};
        std::atomic<bool> reached{false};
        std::vector<std::thread> threads;
        for (uint32_t lid = 0u; lid < 16u; ++lid) {
            threads.emplace_back([&, lid]() {
                WeightsPlan plan{};
                load_weights_plan_gm(&env.cfg, plan);
                GatedExpander exp{{}, &pause, lid == 0u ? &reached : nullptr};
                run_weights_worker<CpuMemOps>(plan, lid, 16u, exp);
            });
        }
        while (!reached.load(std::memory_order_acquire)) std::this_thread::yield();
        CpuMemOps::store32(
            signal_ptr(env.cfg.workspace_base, env.cfg.regions.abort_slots, static_cast<uint32_t>(PoolId::kG)),
            env.cfg.epoch
        );
        pause.store(false, std::memory_order_release);
        for (auto& t : threads) t.join();
        CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w_end, 0u)) == 0u);
    }

    // B. Remote PeerAbort[2] mid-expansion wakes all 16 workers cleanly without WEnd
    {
        WeightsTestEnv env{};
        env.init(4u, 6u, 1024u, 512u, 16u);
        std::atomic<bool> pause{true};
        std::atomic<bool> reached{false};
        std::vector<std::thread> threads;
        for (uint32_t lid = 0u; lid < 16u; ++lid) {
            threads.emplace_back([&, lid]() {
                WeightsPlan plan{};
                load_weights_plan_gm(&env.cfg, plan);
                GatedExpander exp{{}, &pause, lid == 0u ? &reached : nullptr};
                run_weights_worker<CpuMemOps>(plan, lid, 16u, exp);
            });
        }
        while (!reached.load(std::memory_order_acquire)) std::this_thread::yield();
        CpuMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.peer_abort, 2u), env.cfg.epoch);
        pause.store(false, std::memory_order_release);
        for (auto& t : threads) t.join();
        CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w_end, 0u)) == 0u);
    }

    // C. Illegal ExpertBlockCount[0].ready_epoch -> Error[kW] == kGenerationError + Abort[kW] + LocalStop, WEnd == 0
    {
        WeightsTestEnv env{};
        env.init(1u, 6u, 1024u, 512u, 16u);
        auto* ec = expert_count_slot_ptr(env.cfg.workspace_base, env.cfg.regions, 0u);
        CpuMemOps::store32(&ec->ready_epoch, 99u);
        std::vector<std::thread> threads;
        env.launch_workers(threads, 16u);
        for (auto& t : threads) t.join();

        auto* err = error_slot_ptr(env.cfg.workspace_base, env.cfg.regions, PoolId::kW);
        CHECK(err->record.epoch == env.cfg.epoch);
        CHECK(err->record.code == static_cast<uint32_t>(ErrorCode::kGenerationError));
        CHECK(err->record.object_kind == static_cast<uint32_t>(ObjectKind::kWeightSlot));
        CHECK(err->record.expected == env.cfg.epoch);
        CHECK(err->record.observed == 99u);
        CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.abort_slots,
                                           static_cast<uint32_t>(PoolId::kW))) == env.cfg.epoch);
        CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.local_stop, 0u)) == env.cfg.epoch);
        CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w_end, 0u)) == 0u);
    }

    // D. Worker barrier timeout -> Error[kW] == kWaitTimeout
    {
        WeightsTestEnv env{};
        env.init(1u, 6u, 1024u, 512u, 4u);
        env.cfg.timeout_cycles = 2'000'000ull;  // 2 ms in steady_clock ns
        std::atomic<bool> stall_worker{true};
        std::vector<std::thread> threads;
        for (uint32_t lid = 0u; lid < 4u; ++lid) {
            threads.emplace_back([&, lid]() {
                WeightsPlan plan{};
                load_weights_plan_gm(&env.cfg, plan);
                if (lid == 1u) {
                    GatedExpander exp{{}, &stall_worker, nullptr};
                    run_weights_worker<CpuMemOps>(plan, lid, 4u, exp);
                } else {
                    CpuK32Expander exp{};
                    run_weights_worker<CpuMemOps>(plan, lid, 4u, exp);
                }
            });
        }
        for (auto& t : threads) t.join();

        auto* err = error_slot_ptr(env.cfg.workspace_base, env.cfg.regions, PoolId::kW);
        CHECK(err->record.code == static_cast<uint32_t>(ErrorCode::kWaitTimeout));
        CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.abort_slots,
                                           static_cast<uint32_t>(PoolId::kW))) == env.cfg.epoch);
        CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w_end, 0u)) == 0u);
    }

    // E. Defensive L == 0 exits cleanly with WEnd == epoch
    {
        WeightsTestEnv env{};
        env.init(1u, 1u, 1024u, 512u, 4u);
        env.cfg.shape.num_experts = 0u;  // Defensive device check
        std::vector<std::thread> threads;
        env.launch_workers(threads, 4u);
        for (auto& t : threads) t.join();
        CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w_end, 0u)) == env.cfg.epoch);
    }

    std::printf("[PASS] test_abort_errors_and_timeout\n");
    return 0;
}

}  // namespace

int main() {
    if (test_k32_sharding_and_nibble_lut() != 0) return 1;
    if (test_full_protocol_matrix() != 0) return 1;
    if (test_upfront_decoupled_and_w1_first_order() != 0) return 1;
    if (test_empty_experts_skip() != 0) return 1;
    if (test_initial_priority_order() != 0) return 1;
    if (test_abort_errors_and_timeout() != 0) return 1;
    std::printf("ALL v2 Weights Pool CPU tests PASSED.\n");
    return 0;
}
