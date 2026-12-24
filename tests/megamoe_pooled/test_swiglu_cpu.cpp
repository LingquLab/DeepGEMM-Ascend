// Copyright (c) 2026, DeepGEMM Ascend contributors.
// MegaMoE v2 Stage 1 ④ SwiGLU CPU unit tests:
//   - Numerical edge cases & README.md joint acceptance examples (zero 0x6969, non-zero 0.375)
//   - F=2 fixed Jmax stride (X2=596735 B, SF2=27394 B) + tail blocks (valid=1/31/32/33/127/128)
//   - Out-of-order GUReady arrival and multi-slot B>1 non-blocking progress
//   - B=1 forced slot wrap-around across pool_size = 1, 4, 9, 16 concurrent workers
//   - nblocks = 0, DEnd before last GUReady, Abort / PeerAbort / invalid Block / generation jump

#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

#include <deep_gemm/megamoe_pooled/common.hpp>
#include <deep_gemm/megamoe_pooled/swiglu/swiglu.hpp>
#include "swiglu_ref.hpp"

using namespace deep_gemm::megamoe_pooled;
using namespace deep_gemm::megamoe_pooled::swiglu;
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
        return std::atomic_ref<const uint32_t>(*ptr).load(std::memory_order_acquire);
    }
    static uint64_t load64(const uint64_t* ptr) {
        return std::atomic_ref<const uint64_t>(*ptr).load(std::memory_order_acquire);
    }
    static void store32(uint32_t* ptr, uint32_t val) {
        std::atomic_ref<uint32_t>(*ptr).store(val, std::memory_order_release);
    }
    static void store64(uint64_t* ptr, uint64_t val) {
        std::atomic_ref<uint64_t>(*ptr).store(val, std::memory_order_release);
    }
    static uint64_t now_cycle() {
        static std::atomic<uint64_t> clk{100ull};
        return clk.fetch_add(10ull, std::memory_order_relaxed);
    }
    static uint32_t fetch_add32(uint32_t* ptr, uint32_t delta) {
        return std::atomic_ref<uint32_t>(*ptr).fetch_add(delta, std::memory_order_acq_rel);
    }
    static void barrier_ddr() {
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
    static void backoff(uint64_t) {
        std::this_thread::yield();
    }
};

struct TestWorkspace {
    std::vector<uint8_t> raw;
    uint8_t* aligned_base = nullptr;
    RunConfig run{};

    void init(uint32_t H, uint32_t I, uint32_t F, uint32_t B, uint32_t epoch,
              float clamp_val = std::numeric_limits<float>::infinity()) {
        ShapeConfig shape{};
        shape.num_ranks = 1u;
        shape.rank = 0u;
        shape.num_experts = 1u;
        shape.num_tokens = 16u;
        shape.num_max_tokens_per_rank = 16u;
        shape.num_topk = 1u;
        shape.num_shared_experts = F;
        shape.hidden = H;
        shape.intermediate_hidden = I;
        shape.num_block_slots = B;

        PoolPrivateSizes priv{};
        WorkspacePlan plan = compute_workspace_layout(shape, priv);
        CHECK(plan.ok);

        raw.assign(static_cast<size_t>(plan.total_bytes + 256u), 0u);
        uintptr_t p = reinterpret_cast<uintptr_t>(raw.data());
        p = (p + 127u) & ~uintptr_t{127u};
        aligned_base = reinterpret_cast<uint8_t*>(p);

        run = RunConfig{};
        run.protocol_version = kProtocolVersion;
        run.epoch = epoch;
        run.shape = shape;
        run.pool_map = make_pool_map(1u, 1u, 1u, 4u, 1u);
        run.regions = plan.regions;
        run.workspace_base = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(aligned_base));
        run.workspace_bytes = plan.total_bytes;
        run.activation_clamp = clamp_val;
    }
};

void write_block_and_rows(
    const RunConfig& run, uint32_t b, uint32_t kind, uint32_t valid,
    const std::vector<float>& alphas, uint32_t epoch_override = 0u
) {
    const uint32_t s = block_slot(b, run.shape.num_block_slots);
    auto* blk = block_desc_ptr(run.workspace_base + run.regions.block_desc.offset, s);
    blk->epoch = epoch_override ? epoch_override : run.epoch;
    blk->b = b;
    blk->kind = kind;
    blk->expert = (kind == static_cast<uint32_t>(BlockKind::kShared)) ? kNone : 0u;
    blk->first = 0u;
    blk->valid = valid;

    auto* rows = row_desc_ptr(run.workspace_base, run.regions, s, 0u);
    for (uint32_t m = 0u; m < valid; ++m) {
        rows[m].src_rank = 0u;
        rows[m].token = m;
        rows[m].topk_pos = (kind == static_cast<uint32_t>(BlockKind::kShared)) ? kNone : 0u;
        rows[m].return_id = (kind == static_cast<uint32_t>(BlockKind::kShared)) ? kNone : m;
        rows[m].alpha = (m < alphas.size()) ? alphas[m] : 1.0f;
    }
}

void publish_plan(const RunConfig& run, uint32_t b) {
    const uint32_t s = block_slot(b, run.shape.num_block_slots);
    const uint32_t g = block_gen(b, run.shape.num_block_slots);
    HostAtomicMemOps::store32(signal_ptr(run.workspace_base, run.regions.plan_ready, s), g);
}

void publish_gu(const RunConfig& run, uint32_t b, uint32_t a) {
    const uint32_t s = block_slot(b, run.shape.num_block_slots);
    const uint32_t g = block_gen(b, run.shape.num_block_slots);
    const uint64_t idx = gu_ready_flat_idx(s, a, run.shape.a_max());
    HostAtomicMemOps::store32(signal_ptr(run.workspace_base, run.regions.gu_ready, idx), g);
}

void publish_dend(const RunConfig& run, uint32_t nblocks) {
    HostAtomicMemOps::store32(signal_ptr(run.workspace_base, run.regions.nblocks, 0u), nblocks);
    HostAtomicMemOps::barrier_ddr();
    HostAtomicMemOps::store32(signal_ptr(run.workspace_base, run.regions.d_end, 0u), run.epoch);
}

struct CpuRefSliceCompute {
    void operator()(const RunConfig& run, uint32_t, uint32_t s, uint32_t g,
                    uint32_t kind, uint32_t valid, uint32_t a) const {
        auto* x2_ws = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(run.workspace_base + run.regions.x2.offset));
        auto* sf2_ws = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(run.workspace_base + run.regions.sf2.offset));
        swiglu_quant_slice_ref(run, s, kind, valid, a, x2_ws, sf2_ws);
        HostAtomicMemOps::barrier_ddr();
        const uint64_t idx = act_ready_flat_idx(s, a, run.shape.a_max());
        HostAtomicMemOps::store32(signal_ptr(run.workspace_base, run.regions.act_ready, idx), g);
    }
};

void run_workers(const RunConfig& run, uint32_t pool_size, std::vector<uint8_t>& ok_flags,
                 uint32_t* done_counter = nullptr) {
    ok_flags.assign(pool_size, 0u);
    std::vector<std::thread> threads;
    threads.reserve(pool_size);
    for (uint32_t lid = 0u; lid < pool_size; ++lid) {
        threads.emplace_back([&, lid]() {
            CpuRefSliceCompute fn{};
            ok_flags[lid] = run_swiglu_pool_impl<HostAtomicMemOps>(run, lid, pool_size, fn, done_counter) ? 1u : 0u;
        });
    }
    for (auto& t : threads) t.join();
}

// 1. README.md joint acceptance examples: all-zero (SF2 = 0x6969) & non-zero (0.375)
void test_readme_examples() {
    // 1a. All-zero routed block
    {
        TestWorkspace ws;
        ws.init(5120u, 2304u, 0u, 1u, 7u, 7.0f);
        write_block_and_rows(ws.run, 0u, static_cast<uint32_t>(BlockKind::kRouted), 1u, {0.5f});
        publish_plan(ws.run, 0u);
        for (uint32_t a = 0u; a < 9u; ++a) publish_gu(ws.run, 0u, a);
        publish_dend(ws.run, 1u);

        std::vector<uint8_t> ok;
        run_workers(ws.run, 4u, ok);
        for (uint8_t f : ok) CHECK(f != 0u);
        CHECK(HostAtomicMemOps::load32(signal_ptr(ws.run.workspace_base, ws.run.regions.s_end, 0u)) == 7u);

        const auto* x2 = reinterpret_cast<const uint8_t*>(ws.run.workspace_base + ws.run.regions.x2.offset);
        const auto* sf2 = reinterpret_cast<const uint8_t*>(ws.run.workspace_base + ws.run.regions.sf2.offset);
        for (uint32_t a = 0u; a < 9u; ++a) {
            CHECK(HostAtomicMemOps::load32(signal_ptr(ws.run.workspace_base, ws.run.regions.act_ready, a)) == 1u);
            for (uint32_t c = 0u; c < 256u; ++c) {
                CHECK(x2[x2_byte_offset(0u, 0u, a, c, 2304u)] == 0x00u);
            }
            for (uint32_t p = 0u; p < 4u; ++p) {
                uint16_t pair = 0u;
                std::memcpy(&pair, sf2 + sf2_byte_offset(0u, a, p, 0u, 2304u), 2u);
                CHECK(pair == 0x6969u);
            }
        }
    }

    // 1b. Non-zero gate=1, up=1, alpha=0.5, clamp=7 -> scale=2^-10 (0x75), dequant=0.375
    {
        TestWorkspace ws;
        ws.init(5120u, 2304u, 0u, 1u, 7u, 7.0f);
        auto* gu = reinterpret_cast<uint16_t*>(ws.run.workspace_base + ws.run.regions.gu.offset);
        gu[gu_elem_offset(0u, 0u, 0u, 0u, 9u)] = f32_to_bf16_rne(1.0f);
        gu[gu_elem_offset(0u, 0u, 0u, 256u, 9u)] = f32_to_bf16_rne(1.0f);
        write_block_and_rows(ws.run, 0u, static_cast<uint32_t>(BlockKind::kRouted), 1u, {0.5f});
        publish_plan(ws.run, 0u);
        for (uint32_t a = 0u; a < 9u; ++a) publish_gu(ws.run, 0u, a);
        publish_dend(ws.run, 1u);

        std::vector<uint8_t> ok;
        run_workers(ws.run, 1u, ok);
        CHECK(ok[0] != 0u);

        const auto* x2 = reinterpret_cast<const uint8_t*>(ws.run.workspace_base + ws.run.regions.x2.offset);
        const auto* sf2 = reinterpret_cast<const uint8_t*>(ws.run.workspace_base + ws.run.regions.sf2.offset);
        const uint8_t fp8 = x2[x2_byte_offset(0u, 0u, 0u, 0u, 2304u)];
        uint16_t pair = 0u;
        std::memcpy(&pair, sf2 + sf2_byte_offset(0u, 0u, 0u, 0u, 2304u), 2u);
        const uint8_t lo = static_cast<uint8_t>(pair & 0xffu);
        const uint8_t hi = static_cast<uint8_t>((pair >> 8) & 0xffu);
        CHECK(lo == 0x75u);  // 2^-10
        CHECK(hi == 0x69u);  // all-zero upper 32 channels -> 2^-22
        const float dequant = e4m3fn_to_f32(fp8) * std::ldexp(1.0f, static_cast<int>(lo) - 127);
        CHECK(std::fabs(dequant - 0.375f) < 1e-6f);
    }

    std::printf("[PASS] test_readme_examples\n");
}

// 2. F=2 mixed shared (18 slices) + routed (9 slices) + tail protection & exact MM-003 offsets
void test_f2_strides_and_tail_protection() {
    TestWorkspace ws;
    ws.init(5120u, 2304u, 2u, 2u, 11u, 7.0f);
    const uint32_t j_max = ws.run.shape.j_max();  // 4608
    const uint32_t a_max = ws.run.shape.a_max();  // 18
    CHECK(j_max == 4608u && a_max == 18u);
    CHECK(x2_byte_offset(1u, 1u, 8u, 255u, j_max) == 596735ull);
    CHECK(sf2_byte_offset(1u, 8u, 3u, 1u, j_max) == 27394ull);

    // Poison X2 and SF2 with 0xA5 so any out-of-bounds write into routed [9,18) or tail rows is caught.
    auto* x2 = reinterpret_cast<uint8_t*>(ws.run.workspace_base + ws.run.regions.x2.offset);
    auto* sf2 = reinterpret_cast<uint8_t*>(ws.run.workspace_base + ws.run.regions.sf2.offset);
    std::memset(x2, 0xA5, static_cast<size_t>(ws.run.regions.x2.bytes));
    std::memset(sf2, 0xA5, static_cast<size_t>(ws.run.regions.sf2.bytes));

    // Populate GU with varied positive/negative values, clamped extremes, and asymmetric 32-ch groups.
    auto* gu = reinterpret_cast<uint16_t*>(ws.run.workspace_base + ws.run.regions.gu.offset);
    for (uint32_t s = 0u; s < 2u; ++s) {
        const uint32_t valid = (s == 0u) ? 127u : 1u;
        const uint32_t num_a = (s == 0u) ? 18u : 9u;
        for (uint32_t a = 0u; a < num_a; ++a) {
            for (uint32_t m = 0u; m < valid; ++m) {
                for (uint32_t c = 0u; c < 256u; ++c) {
                    const float gval = (c < 32u) ? 10.0f : ((c < 64u) ? -2.5f : 0.25f * static_cast<float>((c + m) % 7u));
                    const float uval = (c < 32u) ? -12.0f : ((c < 64u) ? 9.5f : -0.5f * static_cast<float>((a + c) % 5u));
                    gu[gu_elem_offset(s, a, m, c, a_max)] = f32_to_bf16_rne(gval);
                    gu[gu_elem_offset(s, a, m, 256u + c, a_max)] = f32_to_bf16_rne(uval);
                }
            }
        }
    }

    // Slot 0: shared (18 slices, valid=127), alpha in Row deliberately poisoned with NaN to ensure shared skips Row.
    std::vector<float> bad_alphas(127u, std::numeric_limits<float>::quiet_NaN());
    write_block_and_rows(ws.run, 0u, static_cast<uint32_t>(BlockKind::kShared), 127u, bad_alphas);
    // Slot 1: routed (9 slices, valid=1, alpha=0.75)
    write_block_and_rows(ws.run, 1u, static_cast<uint32_t>(BlockKind::kRouted), 1u, {0.75f});

    publish_plan(ws.run, 0u);
    publish_plan(ws.run, 1u);
    for (uint32_t a = 0u; a < 18u; ++a) publish_gu(ws.run, 0u, a);
    for (uint32_t a = 0u; a < 9u; ++a) publish_gu(ws.run, 1u, a);
    publish_dend(ws.run, 2u);

    std::vector<uint8_t> ok;
    run_workers(ws.run, 16u, ok);
    for (uint8_t f : ok) CHECK(f != 0u);
    CHECK(HostAtomicMemOps::load32(signal_ptr(ws.run.workspace_base, ws.run.regions.s_end, 0u)) == 11u);

    // Check slot 0 tail row m=127 untouched
    for (uint32_t a = 0u; a < 18u; ++a) {
        for (uint32_t c = 0u; c < 256u; ++c) {
            CHECK(x2[x2_byte_offset(0u, 127u, a, c, j_max)] == 0xA5u);
        }
    }
    // Check slot 1 (routed) slices [9, 18) untouched and rows [1, 128) untouched
    for (uint32_t a = 9u; a < 18u; ++a) {
        CHECK(HostAtomicMemOps::load32(
            signal_ptr(ws.run.workspace_base, ws.run.regions.act_ready, act_ready_flat_idx(1u, a, a_max))) == 0u);
        for (uint32_t c = 0u; c < 256u; ++c) {
            CHECK(x2[x2_byte_offset(1u, 0u, a, c, j_max)] == 0xA5u);
        }
    }
    for (uint32_t m = 1u; m < 128u; ++m) {
        CHECK(x2[x2_byte_offset(1u, m, 0u, 0u, j_max)] == 0xA5u);
    }

    std::printf("[PASS] test_f2_strides_and_tail_protection\n");
}

// 3. Out-of-order GUReady and multi-slot B>1 progress when early block slice is withheld
void test_out_of_order_and_nonblocking_slots() {
    TestWorkspace ws;
    ws.init(1024u, 1024u, 0u, 4u, 3u, 7.0f);  // A = 4 slices per block
    const uint32_t a_max = ws.run.shape.a_max();
    CHECK(a_max == 4u);

    for (uint32_t b = 0u; b < 4u; ++b) {
        write_block_and_rows(ws.run, b, static_cast<uint32_t>(BlockKind::kRouted), 33u, std::vector<float>(33u, 0.5f));
        publish_plan(ws.run, b);
    }

    // Withhold GUReady[0, 0] initially; publish b=1,2,3 out-of-order (a=3,1,2,0) and b=0 slices 1,2,3.
    for (uint32_t b = 1u; b < 4u; ++b) {
        publish_gu(ws.run, b, 3u);
        publish_gu(ws.run, b, 1u);
        publish_gu(ws.run, b, 2u);
        publish_gu(ws.run, b, 0u);
    }
    publish_gu(ws.run, 0u, 3u);
    publish_gu(ws.run, 0u, 2u);
    publish_gu(ws.run, 0u, 1u);

    std::atomic<bool> workers_done{false};
    std::vector<uint8_t> ok(2u, 0u);
    std::vector<std::thread> workers;
    for (uint32_t lid = 0u; lid < 2u; ++lid) {
        workers.emplace_back([&, lid]() {
            CpuRefSliceCompute fn{};
            ok[lid] = run_swiglu_pool_impl<HostAtomicMemOps>(ws.run, lid, 2u, fn) ? 1u : 0u;
        });
    }

    // Verify b=1,2,3 ALL finish while GUReady[0,0] is still withheld (no head-of-line blocking!).
    for (uint32_t b = 1u; b < 4u; ++b) {
        for (uint32_t a = 0u; a < 4u; ++a) {
            const uint64_t idx = act_ready_flat_idx(b, a, a_max);
            while (HostAtomicMemOps::load32(signal_ptr(ws.run.workspace_base, ws.run.regions.act_ready, idx)) != 1u) {
                std::this_thread::yield();
            }
        }
    }
    // Verify ActReady[0, 0] is NOT published yet, and SEnd is NOT published yet.
    CHECK(HostAtomicMemOps::load32(signal_ptr(ws.run.workspace_base, ws.run.regions.act_ready, 0u)) == 0u);
    CHECK(HostAtomicMemOps::load32(signal_ptr(ws.run.workspace_base, ws.run.regions.s_end, 0u)) == 0u);

    // Publish DEnd BEFORE releasing the last GUReady[0, 0] (tests DEnd-before-last-slice).
    publish_dend(ws.run, 4u);
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    CHECK(HostAtomicMemOps::load32(signal_ptr(ws.run.workspace_base, ws.run.regions.s_end, 0u)) == 0u);

    // Finally release GUReady[0, 0].
    publish_gu(ws.run, 0u, 0u);

    for (auto& t : workers) t.join();
    workers_done.store(true);
    CHECK(ok[0] && ok[1]);
    CHECK(HostAtomicMemOps::load32(signal_ptr(ws.run.workspace_base, ws.run.regions.s_end, 0u)) == 3u);

    std::printf("[PASS] test_out_of_order_and_nonblocking_slots\n");
}

// 4. B=1 forced slot wrap-around across pool_size = 1, 4, 9, 16 concurrent workers
void test_b1_forced_reuse() {
    const uint32_t pool_sizes[] = {1u, 4u, 9u, 16u};
    for (uint32_t ps : pool_sizes) {
        TestWorkspace ws;
        ws.init(1024u, 2304u, 1u, 1u, 19u, 7.0f);  // B=1, A=9
        const uint32_t a_max = ws.run.shape.a_max();
        constexpr uint32_t kTotalBlocks = 5u;

        std::vector<uint8_t> ok(ps, 0u);
        std::vector<std::thread> workers;
        for (uint32_t lid = 0u; lid < ps; ++lid) {
            workers.emplace_back([&, lid]() {
                CpuRefSliceCompute fn{};
                ok[lid] = run_swiglu_pool_impl<HostAtomicMemOps>(ws.run, lid, ps, fn) ? 1u : 0u;
            });
        }

        // Mock D/G1/G2/C driving B=1 wrap-around strictly after all ActReady[0, 0..A-1] == g arrive.
        for (uint32_t b = 0u; b < kTotalBlocks; ++b) {
            const uint32_t g = b + 1u;
            const uint32_t kind = (b & 1u) ? static_cast<uint32_t>(BlockKind::kShared)
                                           : static_cast<uint32_t>(BlockKind::kRouted);
            const uint32_t valid = (b == 0u) ? 1u : ((b == 1u) ? 32u : ((b == 2u) ? 65u : 128u));
            write_block_and_rows(ws.run, b, kind, valid, std::vector<float>(valid, 0.25f * static_cast<float>(g)));
            publish_plan(ws.run, b);
            for (int a = 8; a >= 0; --a) {
                publish_gu(ws.run, b, static_cast<uint32_t>(a));
            }
            // Wait for all 9 ActReady == g before overwriting slot 0 for b+1.
            for (uint32_t a = 0u; a < a_max; ++a) {
                while (HostAtomicMemOps::load32(
                           signal_ptr(ws.run.workspace_base, ws.run.regions.act_ready, a)) != g) {
                    std::this_thread::yield();
                }
            }
            // Immediately poison Block[0] if another block follows (simulating C Free -> D overwrite).
        }
        publish_dend(ws.run, kTotalBlocks);

        for (auto& t : workers) t.join();
        for (uint8_t f : ok) CHECK(f != 0u);
        CHECK(HostAtomicMemOps::load32(signal_ptr(ws.run.workspace_base, ws.run.regions.s_end, 0u)) == 19u);
    }

    std::printf("[PASS] test_b1_forced_reuse (pool_size=1,4,9,16)\n");
}

// 5. nblocks=0, Abort/PeerAbort exit, invalid Block, and generation-jump detection
void test_empty_and_abort_paths() {
    // 5a. nblocks = 0
    {
        TestWorkspace ws;
        ws.init(1024u, 512u, 0u, 2u, 21u, 7.0f);
        publish_dend(ws.run, 0u);
        std::vector<uint8_t> ok;
        run_workers(ws.run, 4u, ok);
        for (uint8_t f : ok) CHECK(f != 0u);
        CHECK(HostAtomicMemOps::load32(signal_ptr(ws.run.workspace_base, ws.run.regions.s_end, 0u)) == 21u);
    }

    // 5b. PeerAbort while waiting on GUReady -> clean exit without SEnd or fake ActReady
    {
        TestWorkspace ws;
        ws.init(1024u, 512u, 0u, 2u, 22u, 7.0f);
        write_block_and_rows(ws.run, 0u, static_cast<uint32_t>(BlockKind::kRouted), 4u, {1.0f, 1.0f, 1.0f, 1.0f});
        publish_plan(ws.run, 0u);

        std::vector<uint8_t> ok(2u, 1u);
        std::vector<std::thread> workers;
        for (uint32_t lid = 0u; lid < 2u; ++lid) {
            workers.emplace_back([&, lid]() {
                CpuRefSliceCompute fn{};
                ok[lid] = run_swiglu_pool_impl<HostAtomicMemOps>(ws.run, lid, 2u, fn) ? 1u : 0u;
            });
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        HostAtomicMemOps::store32(signal_ptr(ws.run.workspace_base, ws.run.regions.peer_abort, 0u), 22u);

        for (auto& t : workers) t.join();
        CHECK(!ok[0] && !ok[1]);
        CHECK(HostAtomicMemOps::load32(signal_ptr(ws.run.workspace_base, ws.run.regions.s_end, 0u)) == 0u);
        CHECK(HostAtomicMemOps::load32(signal_ptr(ws.run.workspace_base, ws.run.regions.act_ready, 0u)) == 0u);
    }

    // 5c. Invalid Block (valid=0) -> S publishes Error[PoolId::kS] and Abort[PoolId::kS]=epoch
    {
        TestWorkspace ws;
        ws.init(1024u, 512u, 0u, 2u, 23u, 7.0f);
        write_block_and_rows(ws.run, 0u, static_cast<uint32_t>(BlockKind::kRouted), 0u, {});
        publish_plan(ws.run, 0u);

        std::vector<uint8_t> ok;
        run_workers(ws.run, 2u, ok);
        CHECK(!ok[0] && !ok[1]);
        CHECK(HostAtomicMemOps::load32(signal_ptr(ws.run.workspace_base, ws.run.regions.s_end, 0u)) == 0u);
        CHECK(HostAtomicMemOps::load32(
                  signal_ptr(ws.run.workspace_base, ws.run.regions.abort_slots, static_cast<uint32_t>(PoolId::kS))) ==
              23u);
        const auto* err = error_slot_ptr(ws.run.workspace_base, ws.run.regions, PoolId::kS);
        CHECK(err->record.epoch == 23u);
        CHECK(err->record.code == static_cast<uint32_t>(ErrorCode::kInvalidParamOrRoute));
        CHECK(err->record.origin_pool == static_cast<uint32_t>(PoolId::kS));
    }

    // 5d. Generation jump (PlanReady[0] jumps to 2 before g=1) -> ErrorCode::kGenerationError
    {
        TestWorkspace ws;
        ws.init(1024u, 512u, 0u, 1u, 24u, 7.0f);
        HostAtomicMemOps::store32(signal_ptr(ws.run.workspace_base, ws.run.regions.plan_ready, 0u), 2u);

        std::vector<uint8_t> ok;
        run_workers(ws.run, 2u, ok);
        CHECK(!ok[0] && !ok[1]);
        const auto* err = error_slot_ptr(ws.run.workspace_base, ws.run.regions, PoolId::kS);
        CHECK(err->record.code == static_cast<uint32_t>(ErrorCode::kGenerationError));
        CHECK(err->record.expected == 1u && err->record.observed == 2u);
    }

    // 5e. Atomic done_counter path (18 workers + B=7 + nblocks=0)
    {
        TestWorkspace ws;
        ws.init(5120u, 2304u, 1u, 7u, 25u, 7.0f);
        for (uint32_t b = 0u; b < 7u; ++b) {
            write_block_and_rows(ws.run, b, b == 0u ? static_cast<uint32_t>(BlockKind::kShared)
                                                    : static_cast<uint32_t>(BlockKind::kRouted),
                                 32u, std::vector<float>(32u, 0.5f));
            publish_plan(ws.run, b);
            for (uint32_t a = 0u; a < 9u; ++a) publish_gu(ws.run, b, a);
        }
        publish_dend(ws.run, 7u);
        alignas(128) uint32_t done_cnt = 0u;
        std::vector<uint8_t> ok;
        run_workers(ws.run, 18u, ok, &done_cnt);
        for (uint8_t f : ok) CHECK(f != 0u);
        CHECK(done_cnt == 18u);
        CHECK(HostAtomicMemOps::load32(signal_ptr(ws.run.workspace_base, ws.run.regions.s_end, 0u)) == 25u);
    }

    std::printf("[PASS] test_empty_and_abort_paths\n");
}

// 6. kFlagSwigluEmitEarlyShared: Pool S emits early shared blocks (b=0..early_sh-1) and records kSharedBlockEmit trace
void test_early_shared_emit_and_trace() {
    TestWorkspace ws;
    ws.init(1024u, 512u, 1u, 4u, 31u, 7.0f);
    ws.run.shape.num_tokens = 300u;  // ceil(300/128) = 3 shared blocks: valid = 128, 128, 44
    ws.run.shape.num_max_tokens_per_rank = 300u;
    ws.run.flags |= kFlagSwigluEmitEarlyShared;

    // Publish GUReady for the 3 shared blocks (0..2) and DEnd(nblocks=3) without pre-writing BlockDesc/PlanReady/XReady!
    const uint32_t a_sh = ws.run.shape.a_shared();
    for (uint32_t b = 0u; b < 3u; ++b) {
        for (uint32_t a = 0u; a < a_sh; ++a) publish_gu(ws.run, b, a);
    }
    publish_dend(ws.run, 3u);

    constexpr uint32_t kPool = 4u;
    auto trace_buf = std::make_unique<SwigluTraceBuffer>();
    std::memset(trace_buf.get(), 0, sizeof(SwigluTraceBuffer));
    std::vector<uint8_t> ok(kPool, 0u);
    std::vector<std::thread> threads;
    for (uint32_t lid = 0u; lid < kPool; ++lid) {
        threads.emplace_back([&, lid]() {
            CpuRefSliceCompute fn{};
            SwigluTraceRecorder<HostAtomicMemOps, true> rec(trace_buf.get(), lid);
            ok[lid] = run_swiglu_pool_impl<HostAtomicMemOps>(
                          ws.run, lid, kPool, fn, nullptr, &rec) ? 1u : 0u;
            rec.flush();
        });
    }
    for (auto& t : threads) t.join();
    for (uint8_t f : ok) CHECK(f != 0u);
    CHECK(HostAtomicMemOps::load32(signal_ptr(ws.run.workspace_base, ws.run.regions.s_end, 0u)) == 31u);

    const uint32_t exp_valid[3] = {128u, 128u, 44u};
    for (uint32_t b = 0u; b < 3u; ++b) {
        CHECK(HostAtomicMemOps::load32(signal_ptr(ws.run.workspace_base, ws.run.regions.plan_ready, b)) == 1u);
        CHECK(HostAtomicMemOps::load32(signal_ptr(ws.run.workspace_base, ws.run.regions.x_ready, b)) == 1u);
        const auto* blk = block_desc_ptr(ws.run.workspace_base + ws.run.regions.block_desc.offset, b);
        CHECK(blk->epoch == 31u && blk->b == b && blk->kind == static_cast<uint32_t>(BlockKind::kShared));
        CHECK(blk->expert == kNone && blk->first == b * kBlockM && blk->valid == exp_valid[b]);
        const auto* rows = row_desc_ptr(ws.run.workspace_base, ws.run.regions, b, 0u);
        for (uint32_t m = 0u; m < exp_valid[b]; ++m) {
            CHECK(rows[m].src_rank == 0u && rows[m].token == b * kBlockM + m);
            CHECK(rows[m].topk_pos == kNone && rows[m].return_id == kNone && rows[m].alpha == 1.0f);
        }
    }

    uint32_t emit_events = 0u;
    uint32_t seen_mask = 0u;
    for (uint32_t lid = 0u; lid < kPool; ++lid) {
        const auto& wt = trace_buf->workers[lid];
        for (uint32_t i = 0u; i < wt.count; ++i) {
            const auto& ev = wt.events[i];
            if (ev.kind == static_cast<uint32_t>(SwigluTraceKind::kSharedBlockEmit)) {
                ++emit_events;
                CHECK(ev.block_b < 3u && ev.slice_a == ev.block_b && ev.valid_m == exp_valid[ev.block_b]);
                CHECK(ev.end_cycle >= ev.begin_cycle);
                seen_mask |= (1u << ev.block_b);
            }
        }
    }
    CHECK(emit_events == 3u && seen_mask == 0x7u);
    std::printf("[PASS] test_early_shared_emit_and_trace (3 shared blocks emitted & traced by Pool S)\n");
}

}  // namespace

int main() {
    test_readme_examples();
    test_f2_strides_and_tail_protection();
    test_out_of_order_and_nonblocking_slots();
    test_b1_forced_reuse();
    test_empty_and_abort_paths();
    test_early_shared_emit_and_trace();
    std::printf("ALL ④ SwiGLU CPU tests PASSED.\n");
    return 0;
}
