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
    for (auto& t : threads) t.join();

    // Full-L upfront expansion: every expert e has dedicated slot e with W1Ready[e]=W2Ready[e]=1 (zero WFree).
    for (uint32_t e = 0u; e < L; ++e) {
        CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w1_ready, e)) == 1u);
        CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w2_ready, e)) == 1u);
        CHECK(env.verify_slot_bytes(0u, e, e));
        CHECK(env.verify_slot_bytes(1u, e, e));
    }

    CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w_end, 0u)) == env.cfg.epoch);
    CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.abort_slots,
                                       static_cast<uint32_t>(PoolId::kW))) == 0u);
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

int test_pacing_modes_half_core_and_wait_dend() {
    // A. Bit 5 (32): half-core pacing (pool_size / 2 active AIVs for expert >= 2), byte-exact across all L=6
    {
        WeightsTestEnv env{};
        env.init(1u, 6u, 1024u, 512u, 16u);
        env.cfg.reserved = 32u;
        std::vector<std::thread> threads;
        env.launch_workers(threads, 16u);
        for (auto& t : threads) t.join();

        CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w_end, 0u)) == env.cfg.epoch);
        for (uint32_t e = 0u; e < 6u; ++e) {
            CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w1_ready, e)) == 1u);
            CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w2_ready, e)) == 1u);
            CHECK(env.verify_slot_bytes(0u, e, e));
            CHECK(env.verify_slot_bytes(1u, e, e));
        }
        const uint64_t active_bytes = CpuMemOps::load64(
            &worker_timing_slot_ptr(env.cfg.workspace_base, env.cfg.regions.w_private, 16u, 0u)->expanded_bytes);
        const uint64_t idle_tail_bytes = CpuMemOps::load64(
            &worker_timing_slot_ptr(env.cfg.workspace_base, env.cfg.regions.w_private, 16u, 8u)->expanded_bytes);
        CHECK(active_bytes > idle_tail_bytes && idle_tail_bytes > 0u);
    }

    // B. Bit 6 (64): wait Dispatch DEnd before expanding tail pair (expert >= 4), zero GMM/WFree coupling
    {
        WeightsTestEnv env{};
        env.init(1u, 6u, 1024u, 512u, 8u);
        env.cfg.reserved = 64u;
        std::vector<std::thread> threads;
        env.launch_workers(threads, 8u);

        // Experts 0..3 must complete and publish W1Ready/W2Ready before DEnd arrives.
        for (uint32_t e = 0u; e < 4u; ++e) {
            while (CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w1_ready, e)) != 1u ||
                   CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w2_ready, e)) != 1u) {
                std::this_thread::yield();
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w1_ready, 4u)) == 0u);
        CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w2_ready, 4u)) == 0u);
        CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w_end, 0u)) == 0u);

        // Publish DEnd -> experts 4..5 expand immediately and WEnd publishes.
        CpuMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.d_end, 0u), env.cfg.epoch);
        for (auto& t : threads) t.join();

        CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w_end, 0u)) == env.cfg.epoch);
        for (uint32_t e = 0u; e < 6u; ++e) {
            CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w1_ready, e)) == 1u);
            CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w2_ready, e)) == 1u);
            CHECK(env.verify_slot_bytes(0u, e, e));
            CHECK(env.verify_slot_bytes(1u, e, e));
        }
    }

    // C. Bit 5 + 6 + 7 (224 = 32|64|128): e=0..1 full 16 AIV, W1[2] half 8 AIV, W1[3]/W2[2..3] quarter 4 AIV, e=4..5 wait DEnd + half 8 AIV
    {
        WeightsTestEnv env{};
        env.init(1u, 6u, 1024u, 512u, 16u);
        env.cfg.reserved = 32u | 64u | 128u;
        CpuMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.d_end, 0u), env.cfg.epoch);
        std::vector<std::thread> threads;
        env.launch_workers(threads, 16u);
        for (auto& t : threads) t.join();

        CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w_end, 0u)) == env.cfg.epoch);
        for (uint32_t e = 0u; e < 6u; ++e) {
            CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w1_ready, e)) == 1u);
            CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w2_ready, e)) == 1u);
            CHECK(env.verify_slot_bytes(0u, e, e));
            CHECK(env.verify_slot_bytes(1u, e, e));
        }
        const uint64_t b0 = CpuMemOps::load64(
            &worker_timing_slot_ptr(env.cfg.workspace_base, env.cfg.regions.w_private, 16u, 0u)->expanded_bytes);
        const uint64_t b4 = CpuMemOps::load64(
            &worker_timing_slot_ptr(env.cfg.workspace_base, env.cfg.regions.w_private, 16u, 4u)->expanded_bytes);
        const uint64_t b8 = CpuMemOps::load64(
            &worker_timing_slot_ptr(env.cfg.workspace_base, env.cfg.regions.w_private, 16u, 8u)->expanded_bytes);
        // Verify exact byte totals (H=1024, I=512 -> W1 slot=1 MiB, W2 slot=0.5 MiB):
        //   worker 8..15 (16-AIV only: e=0,1): 2*(1M+0.5M)/16 = 196608 B
        //   worker 4..7  (adds 8-AIV: W1[2] + e=4,5): + (1M + 2*(1M+0.5M))/8 = 720896 B
        //   worker 0..3  (adds 4-AIV: W1[3] + W2[2] + W2[3]): + (1M + 0.5M + 0.5M)/4 = 1245184 B
        CHECK(b8 == 196608ull);
        CHECK(b4 == 720896ull);
        CHECK(b0 == 1245184ull);
    }

    // D. Bit 11 (2048): skip weight expand (pre-expanded GM benchmark mode):
    //    publishes all W1Ready/W2Ready=1 and WEnd=epoch immediately with 0 expanded bytes across all 16 workers
    {
        WeightsTestEnv env{};
        env.init(1u, 6u, 1024u, 512u, 16u);
        env.cfg.reserved = 32u | 64u | 128u | 2048u;  // DEnd NOT set -> must NOT wait on DEnd
        std::vector<std::thread> threads;
        env.launch_workers(threads, 16u);
        for (auto& t : threads) t.join();

        CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w_end, 0u)) == env.cfg.epoch);
        for (uint32_t e = 0u; e < 6u; ++e) {
            CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w1_ready, e)) == 1u);
            CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w2_ready, e)) == 1u);
        }
        for (uint32_t w = 0u; w < 16u; ++w) {
            const uint64_t bw = CpuMemOps::load64(
                &worker_timing_slot_ptr(env.cfg.workspace_base, env.cfg.regions.w_private, 16u, w)->expanded_bytes);
            CHECK(bw == 0ull);
        }
    }

    // E. Bit 14 + Bit 6 (16384|64): full-range HBM smoothing:
    //    W1[0..2] at 8 AIVs, W2[0..1] + W1[3] + W2[2..3] + tail e=4..5 at 4 AIVs
    {
        WeightsTestEnv env{};
        env.init(1u, 6u, 1024u, 512u, 16u);
        env.cfg.reserved = 64u | 16384u;
        CpuMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.d_end, 0u), env.cfg.epoch);
        std::vector<std::thread> threads;
        env.launch_workers(threads, 16u);
        for (auto& t : threads) t.join();

        CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w_end, 0u)) == env.cfg.epoch);
        for (uint32_t e = 0u; e < 6u; ++e) {
            CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w1_ready, e)) == 1u);
            CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w2_ready, e)) == 1u);
            CHECK(env.verify_slot_bytes(0u, e, e));
            CHECK(env.verify_slot_bytes(1u, e, e));
        }
        const uint64_t b0 = CpuMemOps::load64(
            &worker_timing_slot_ptr(env.cfg.workspace_base, env.cfg.regions.w_private, 16u, 0u)->expanded_bytes);
        const uint64_t b4 = CpuMemOps::load64(
            &worker_timing_slot_ptr(env.cfg.workspace_base, env.cfg.regions.w_private, 16u, 4u)->expanded_bytes);
        const uint64_t b8 = CpuMemOps::load64(
            &worker_timing_slot_ptr(env.cfg.workspace_base, env.cfg.regions.w_private, 16u, 8u)->expanded_bytes);
        // H=1024, I=512 -> W1 slot=1 MiB, W2 slot=0.5 MiB:
        //   worker 8..15: 0 B
        //   worker 4..7 : W1[0..2] @ 8 AIV -> 3*1M/8 = 393216 B
        //   worker 0..3 : + (W1[3..5] + W2[0..5]) @ 4 AIV = 393216 + (3M + 3M)/4 = 1966080 B
        CHECK(b8 == 0ull);
        CHECK(b4 == 393216ull);
        CHECK(b0 == 1966080ull);
    }

    std::printf("[PASS] test_pacing_modes_half_core_and_wait_dend\n");
    return 0;
}

int test_empty_experts_lockstep() {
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
        for (uint32_t e = 0u; e < L; ++e) {
            CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w1_ready, e)) == 1u);
            CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w2_ready, e)) == 1u);
            if (counts[e] > 0u) {
                CHECK(env.verify_slot_bytes(0u, e, e));
                CHECK(env.verify_slot_bytes(1u, e, e));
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

    // Case A: sparse non-empty experts (L=7)
    CHECK(run_empty_pattern(7u, {0u, 2u, 1u, 0u, 3u, 0u, 1u}, false) == 0);
    // Case B: mixed empty/non-empty experts (L=7)
    CHECK(run_empty_pattern(7u, {2u, 0u, 1u, 0u, 0u, 1u, 2u}, false) == 0);
    // Case C: all experts empty (zero routing) -> zero bytes expanded, still publishes WEnd
    CHECK(run_empty_pattern(6u, {0u, 0u, 0u, 0u, 0u, 0u}, true) == 0);

    std::printf("[PASS] test_empty_experts_lockstep\n");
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

int test_initial_priority_order() {
    // 1. Default 2-expert pair order (L=6):
    //    (0,W1),(1,W1),(0,W2),(1,W2), (2,W1),(3,W1),(2,W2),(3,W2), (4,W1),(5,W1),(4,W2),(5,W2)
    {
        WeightsTestEnv env{};
        env.init(1u, 6u, 1024u, 512u, 1u);
        std::vector<uint32_t> order;
        WeightsPlan plan{};
        load_weights_plan(env.cfg, plan);
        RecordingExpander rec{{}, &order};
        run_weights_worker<CpuMemOps>(plan, 0u, 1u, rec);
        const std::vector<uint32_t> expected = {0u, 10u, 1u, 11u, 20u, 30u, 21u, 31u, 40u, 50u, 41u, 51u};
        CHECK(order == expected);
        CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w_end, 0u)) == env.cfg.epoch);
    }

    // 2. Default 2-expert pair order with odd tail (L=3):
    //    (0,W1),(1,W1),(0,W2),(1,W2), (2,W1),(2,W2)
    {
        WeightsTestEnv env{};
        env.init(1u, 3u, 1024u, 512u, 1u);
        std::vector<uint32_t> order;
        WeightsPlan plan{};
        load_weights_plan(env.cfg, plan);
        RecordingExpander rec{{}, &order};
        run_weights_worker<CpuMemOps>(plan, 0u, 1u, rec);
        const std::vector<uint32_t> expected = {0u, 10u, 1u, 11u, 20u, 21u};
        CHECK(order == expected);
        CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w_end, 0u)) == env.cfg.epoch);
    }

    // 3. Opt-in 1-by-1 alternating order (reserved bit 4 = 16, L=4):
    //    (0,W1),(0,W2),(1,W1),(1,W2),(2,W1),(2,W2),(3,W1),(3,W2)
    {
        WeightsTestEnv env{};
        env.init(1u, 4u, 1024u, 512u, 1u);
        env.cfg.reserved = 16u;
        std::vector<uint32_t> order;
        WeightsPlan plan{};
        load_weights_plan(env.cfg, plan);
        RecordingExpander rec{{}, &order};
        run_weights_worker<CpuMemOps>(plan, 0u, 1u, rec);
        const std::vector<uint32_t> expected = {0u, 1u, 10u, 11u, 20u, 21u, 30u, 31u};
        CHECK(order == expected);
        CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w_end, 0u)) == env.cfg.epoch);
    }

    std::printf("[PASS] test_initial_priority_order (2-expert pair L=6/L=3 & bit4 1-by-1)\n");
    return 0;
}

struct GatedExpander {
    CpuK32Expander inner;
    std::atomic<bool>* hold_gate;
    std::atomic<uint32_t>* hit_count;
    uint32_t gate_expert;

    template <typename StopFn>
    bool expand_worker_slice(const WeightsPlan& plan, uint32_t layer_idx, uint32_t expert,
                             uint32_t slot, K32Range range, StopFn&& stop) {
        if (expert == gate_expert && layer_idx == 0u) {
            hit_count->fetch_add(1u, std::memory_order_release);
            while (hold_gate->load(std::memory_order_acquire)) {
                if (stop()) return false;
                std::this_thread::yield();
            }
        }
        return inner.expand_worker_slice(plan, layer_idx, expert, slot, range, stop);
    }
    void drain_writes() { inner.drain_writes(); }
    void finish() { inner.finish(); }
};

int test_abort_errors_and_timeout() {
    // A. External Abort[kG] wakes 16 workers mid-expansion cleanly, WEnd == 0
    {
        WeightsTestEnv env{};
        env.init(4u, 6u, 1024u, 512u, 16u);
        std::atomic<bool> hold{true};
        std::atomic<uint32_t> hits{0u};
        std::vector<std::thread> threads;
        for (uint32_t lid = 0u; lid < 16u; ++lid) {
            threads.emplace_back([&, lid]() {
                WeightsPlan plan{};
                load_weights_plan_gm(&env.cfg, plan);
                GatedExpander exp{{}, &hold, &hits, 1u};
                run_weights_worker<CpuMemOps>(plan, lid, 16u, exp);
            });
        }
        while (hits.load(std::memory_order_acquire) < 16u) std::this_thread::yield();
        CpuMemOps::store32(
            signal_ptr(env.cfg.workspace_base, env.cfg.regions.abort_slots, static_cast<uint32_t>(PoolId::kG)),
            env.cfg.epoch
        );
        // Also unblock worker 0's local gate via coordinator barrier timeout/abort path:
        // peer workers see Abort[kG] -> Wait barrier sees Abort[kG] on worker 0 once worker 0 exits slice.
        hold.store(false, std::memory_order_release);
        for (auto& t : threads) t.join();
        CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w_end, 0u)) == 0u);
    }

    // B. Remote PeerAbort[2] wakes 16 workers waiting on DEnd (bit 6 = 64) cleanly, WEnd == 0
    {
        WeightsTestEnv env{};
        env.init(4u, 6u, 1024u, 512u, 16u);
        env.cfg.reserved = 64u;
        std::vector<std::thread> threads;
        env.launch_workers(threads, 16u);
        while (CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w2_ready, 3u)) != 1u) {
            std::this_thread::yield();
        }
        CpuMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.peer_abort, 2u), env.cfg.epoch);
        for (auto& t : threads) t.join();
        CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w_end, 0u)) == 0u);
    }

    // C. Illegal ExpertBlockCount[0].ready_epoch == epoch + 1 -> Error[kW] + Abort[kW] + LocalStop, WEnd == 0
    {
        WeightsTestEnv env{};
        env.init(1u, 6u, 1024u, 512u, 16u);
        auto* ec = expert_count_slot_ptr(env.cfg.workspace_base, env.cfg.regions, 0u);
        CpuMemOps::store32(&ec->count, 1u);
        CpuMemOps::store32(&ec->ready_epoch, env.cfg.epoch + 1u);
        std::vector<std::thread> threads;
        env.launch_workers(threads, 16u);
        for (auto& t : threads) t.join();

        auto* err = error_slot_ptr(env.cfg.workspace_base, env.cfg.regions, PoolId::kW);
        CHECK(err->record.epoch == env.cfg.epoch);
        CHECK(err->record.code == static_cast<uint32_t>(ErrorCode::kGenerationError));
        CHECK(err->record.object_kind == static_cast<uint32_t>(ObjectKind::kWeightSlot));
        CHECK(err->record.expected == env.cfg.epoch);
        CHECK(err->record.observed == env.cfg.epoch + 1u);
        CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.abort_slots,
                                           static_cast<uint32_t>(PoolId::kW))) == env.cfg.epoch);
        CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.local_stop, 0u)) == env.cfg.epoch);
        CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w_end, 0u)) == 0u);
    }

    // D. Wait timeout (waiting on DEnd under bit 6 = 64) -> Error[kW] == kWaitTimeout
    {
        WeightsTestEnv env{};
        env.init(1u, 6u, 1024u, 512u, 4u);
        env.cfg.reserved = 64u;
        env.cfg.timeout_cycles = 2'000'000ull;  // 2 ms in steady_clock ns
        std::vector<std::thread> threads;
        env.launch_workers(threads, 4u);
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

struct CpuHookK32Expander {
    static constexpr bool kSupportsExpandHook = true;
    CpuK32Expander inner{};
    std::atomic<uint32_t>* hook_calls = nullptr;

    template <bool HasHook = false, typename StopFn, typename HookFn = NoopExpandHook>
    bool expand_worker_slice(
        const WeightsPlan& plan, uint32_t layer_idx, uint32_t expert, uint32_t slot,
        K32Range range, StopFn&& should_stop, HookFn&& hook = NoopExpandHook{}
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
            if constexpr (HasHook) {
                if (hook_calls != nullptr) hook_calls->fetch_add(1u, std::memory_order_relaxed);
                hook();
            }
        }
        return true;
    }

    void drain_writes() { inner.drain_writes(); }
    void finish() { inner.finish(); }
};

int test_resident6_lockfree_engine() {
    // 0. Layout helper consistency across skip_expand + resident6 bit combinations
    CHECK(use_resident6_for_opt(kOptWResident6Bit));
    CHECK(!use_resident6_for_opt(0u));
    CHECK(!use_resident6_for_opt(kOptWSkipExpandBit | kOptWResident6Bit));
    CHECK(required_w_private_bytes_for_opt(16u, 6u, kOptWSkipExpandBit | kOptWResident6Bit, true) ==
          required_w_private_bytes(16u, true));
    CHECK(required_w_private_bytes_for_opt(16u, 6u, kOptWResident6Bit, true) ==
          resident6_w_private_bytes(16u, 6u, true));

    auto init_r6_env = [](WeightsTestEnv& env, uint32_t R, uint32_t L, uint32_t H, uint32_t I,
                          uint32_t workers, uint32_t reserved, uint32_t epoch = 11u) {
        env.init(R, L, H, I, workers, epoch, true);
        // Rebuild workspace using exact resident6 w_private sizing.
        PoolPrivateSizes priv{};
        priv.w_private_bytes = required_w_private_bytes_for_opt(workers, L, reserved, true);
        const bool built = build_region_table(env.cfg.shape, priv, env.cfg.regions);
        assert(built);
        env.ws.allocate(env.cfg.regions.total_bytes, 0x5au);
        zero_local_signals_host(env.ws.data, env.cfg.regions);
        std::memset(env.ws.data + env.cfg.regions.peer_abort.offset, 0,
                    static_cast<size_t>(env.cfg.regions.peer_abort.bytes));
        env.cfg.workspace_base = env.ws.addr();
        env.cfg.workspace_bytes = env.cfg.regions.total_bytes;
        env.cfg.reserved = reserved;
    };

    // A. Pure fast no-wait 16-AIV lock-free resident6 across L=6, byte-exact + timing offset check
    {
        WeightsTestEnv env{};
        init_r6_env(env, 4u, 6u, 1024u, 512u, 16u, kOptWResident6Bit, 11u);
        std::atomic<uint32_t> hook_calls{0u};
        std::vector<std::thread> threads;
        for (uint32_t lid = 0u; lid < 16u; ++lid) {
            threads.emplace_back([&, lid]() {
                WeightsPlan plan{};
                load_weights_plan_gm(&env.cfg, plan);
                CpuHookK32Expander exp{};
                exp.hook_calls = &hook_calls;
                run_weights_worker_resident6<CpuMemOps>(plan, lid, 16u, exp);
            });
        }
        for (auto& t : threads) t.join();

        CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w_end, 0u)) == 11u);
        for (uint32_t e = 0u; e < 6u; ++e) {
            CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w1_ready, e)) == 1u);
            CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w2_ready, e)) == 1u);
            CHECK(env.verify_slot_bytes(0u, e, e));
            CHECK(env.verify_slot_bytes(1u, e, e));
        }
        const uint64_t off = w_timing_slot_offset_for_opt(16u, 6u, kOptWResident6Bit);
        auto* t0 = region_ptr<WorkerTimingSlot>(env.cfg.workspace_base, env.cfg.regions.w_private, off);
        CHECK(t0->end_cycle >= t0->begin_cycle);
        CHECK(t0->expanded_bytes > 0u);
        CHECK(t0->reserved[1] > 0u && t0->reserved[2] >= t0->reserved[1]);
    }

    // B. resident6 + bit 14 (16384 full smooth) + bit 6 (64 wait DEnd for e>=4):
    //    e=0..3 publish ready BEFORE DEnd; e=4..5 stay blocked until DEnd is published, then finish byte-exact.
    {
        WeightsTestEnv env{};
        const uint32_t opts = kOptWResident6Bit | 16384u | 64u;
        init_r6_env(env, 4u, 6u, 1024u, 512u, 16u, opts, 12u);
        std::vector<std::thread> threads;
        for (uint32_t lid = 0u; lid < 16u; ++lid) {
            threads.emplace_back([&, lid]() {
                WeightsPlan plan{};
                load_weights_plan_gm(&env.cfg, plan);
                CpuHookK32Expander exp{};
                run_weights_worker_resident6<CpuMemOps>(plan, lid, 16u, exp);
            });
        }
        while (CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w2_ready, 3u)) != 1u) {
            std::this_thread::yield();
        }
        CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w1_ready, 4u)) == 0u);
        CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w_end, 0u)) == 0u);

        CpuMemOps::store32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.d_end, 0u), 12u);
        for (auto& t : threads) t.join();
        CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w_end, 0u)) == 12u);
        for (uint32_t e = 0u; e < 6u; ++e) {
            CHECK(env.verify_slot_bytes(0u, e, e));
            CHECK(env.verify_slot_bytes(1u, e, e));
        }
    }

    // C. Empty experts (e=1, e=4 have count=0) skipped cleanly without touching destination pool
    {
        WeightsTestEnv env{};
        init_r6_env(env, 4u, 6u, 1024u, 512u, 8u, kOptWResident6Bit | 16u, 13u);
        env.publish_expert_count(1u, 0u);
        env.publish_expert_count(4u, 0u);
        std::vector<std::thread> threads;
        for (uint32_t lid = 0u; lid < 8u; ++lid) {
            threads.emplace_back([&, lid]() {
                WeightsPlan plan{};
                load_weights_plan_gm(&env.cfg, plan);
                CpuK32Expander exp{};
                run_weights_worker_resident6<CpuMemOps>(plan, lid, 8u, exp);
            });
        }
        for (auto& t : threads) t.join();
        CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w_end, 0u)) == 13u);
        for (uint32_t e = 0u; e < 6u; ++e) {
            CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w1_ready, e)) == 1u);
            CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w2_ready, e)) == 1u);
            if (e != 1u && e != 4u) {
                CHECK(env.verify_slot_bytes(0u, e, e));
                CHECK(env.verify_slot_bytes(1u, e, e));
            }
        }
    }

    // D. Illegal ExpertBlockCount epoch under resident6 -> Error[kW] + Abort[kW] + LocalStop, WEnd == 0
    {
        WeightsTestEnv env{};
        init_r6_env(env, 1u, 6u, 1024u, 512u, 8u, kOptWResident6Bit, 14u);
        auto* ec = expert_count_slot_ptr(env.cfg.workspace_base, env.cfg.regions, 2u);
        CpuMemOps::store32(&ec->count, 1u);
        CpuMemOps::store32(&ec->ready_epoch, 15u);
        std::vector<std::thread> threads;
        for (uint32_t lid = 0u; lid < 8u; ++lid) {
            threads.emplace_back([&, lid]() {
                WeightsPlan plan{};
                load_weights_plan_gm(&env.cfg, plan);
                CpuHookK32Expander exp{};
                run_weights_worker_resident6<CpuMemOps>(plan, lid, 8u, exp);
            });
        }
        for (auto& t : threads) t.join();
        auto* err = error_slot_ptr(env.cfg.workspace_base, env.cfg.regions, PoolId::kW);
        CHECK(err->record.epoch == 14u);
        CHECK(err->record.code == static_cast<uint32_t>(ErrorCode::kGenerationError));
        CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.local_stop, 0u)) == 14u);
        CHECK(CpuMemOps::load32(signal_ptr(env.cfg.workspace_base, env.cfg.regions.w_end, 0u)) == 0u);
    }

    std::printf("[PASS] test_resident6_lockfree_engine\n");
    return 0;
}

}  // namespace

int main() {
    if (test_k32_sharding_and_nibble_lut() != 0) return 1;
    if (test_full_protocol_matrix() != 0) return 1;
    if (test_pacing_modes_half_core_and_wait_dend() != 0) return 1;
    if (test_empty_experts_lockstep() != 0) return 1;
    if (test_initial_priority_order() != 0) return 1;
    if (test_abort_errors_and_timeout() != 0) return 1;
    if (test_resident6_lockfree_engine() != 0) return 1;
    std::printf("ALL v2 Weights Pool CPU tests PASSED.\n");
    return 0;
}
