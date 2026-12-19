// Copyright (c) 2026, DeepGEMM Ascend contributors.
// MegaMoE v2 Stage 1 ④ SwiGLU Ascend A5 single-card ACL host test & benchmark runner.

#include <acl/acl.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

#include <deep_gemm/megamoe_pooled/common.hpp>
#include "swiglu_ref.hpp"

using namespace deep_gemm::megamoe_pooled;
using namespace deep_gemm::megamoe_pooled::test_ref;

namespace {

#define CHECK_ACL(call)                                                                           \
    do {                                                                                          \
        const auto code__ = (call);                                                               \
        if (code__ != ACL_SUCCESS) {                                                              \
            std::fprintf(stderr, "%s failed: %d\n", #call, static_cast<int>(code__));             \
            const char* recent__ = aclGetRecentErrMsg();                                          \
            if (recent__) std::fprintf(stderr, "%.2000s\n", recent__);                            \
            std::exit(1);                                                                         \
        }                                                                                         \
    } while (0)

#define CHECK(cond)                                                                               \
    do {                                                                                          \
        if (!(cond)) {                                                                            \
            std::fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, __LINE__, #cond);               \
            std::exit(1);                                                                         \
        }                                                                                         \
    } while (0)

struct DeviceWorkspace {
    std::vector<uint8_t> host_buf;
    void* dev_ws = nullptr;
    uint64_t dev_base = 0u;
    RunConfig host_run{};
    RunConfig dev_run{};

    void allocate(uint32_t H, uint32_t I, uint32_t F, uint32_t B, uint32_t epoch,
                  uint32_t num_s, uint32_t num_d, float clamp_val) {
        ShapeConfig shape{};
        shape.num_ranks = 1u;
        shape.rank = 0u;
        shape.num_experts = 1u;
        shape.num_shared_experts = F;
        shape.num_tokens = 16u;
        shape.num_max_tokens_per_rank = 16u;
        shape.num_topk = 1u;
        shape.hidden = H;
        shape.intermediate_hidden = I;
        shape.num_block_slots = B;

        PoolPrivateSizes priv{};
        WorkspacePlan plan = compute_workspace_layout(shape, priv);
        CHECK(plan.ok);

        host_buf.assign(static_cast<size_t>(plan.total_bytes), 0u);
        CHECK_ACL(aclrtMalloc(&dev_ws, static_cast<size_t>(plan.total_bytes), ACL_MEM_MALLOC_HUGE_FIRST));
        dev_base = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dev_ws));

        host_run = RunConfig{};
        host_run.protocol_version = kProtocolVersion;
        host_run.epoch = epoch;
        host_run.shape = shape;
        host_run.pool_map = make_pool_map(1u, num_d, 1u, num_s, 1u);
        host_run.regions = plan.regions;
        host_run.workspace_base = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(host_buf.data()));
        host_run.workspace_bytes = plan.total_bytes;
        host_run.activation_clamp = clamp_val;

        dev_run = host_run;
        dev_run.workspace_base = dev_base;
    }

    void upload(aclrtStream stream) {
        CHECK_ACL(aclrtMemcpyAsync(dev_ws, host_buf.size(), host_buf.data(), host_buf.size(),
                                   ACL_MEMCPY_HOST_TO_DEVICE, stream));
        CHECK_ACL(aclrtSynchronizeStream(stream));
    }

    void download(aclrtStream stream) {
        CHECK_ACL(aclrtMemcpyAsync(host_buf.data(), host_buf.size(), dev_ws, host_buf.size(),
                                   ACL_MEMCPY_DEVICE_TO_HOST, stream));
        CHECK_ACL(aclrtSynchronizeStream(stream));
    }

    void free_dev() {
        if (dev_ws) {
            CHECK_ACL(aclrtFree(dev_ws));
            dev_ws = nullptr;
        }
    }
};

void write_host_block(
    const RunConfig& run, uint32_t b, uint32_t kind, uint32_t valid,
    const std::vector<float>& alphas, bool publish_signals
) {
    const uint32_t s = block_slot(b, run.shape.num_block_slots);
    const uint32_t g = block_gen(b, run.shape.num_block_slots);
    auto* blk = block_desc_ptr(run.workspace_base + run.regions.block_desc.offset, s);
    blk->epoch = run.epoch;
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

    if (publish_signals) {
        *signal_ptr(run.workspace_base, run.regions.plan_ready, s) = g;
        const uint32_t num_a =
            (kind == static_cast<uint32_t>(BlockKind::kShared)) ? run.shape.a_shared() : run.shape.a_routed();
        for (uint32_t a = 0u; a < num_a; ++a) {
            const uint64_t idx = gu_ready_flat_idx(s, a, run.shape.a_max());
            *signal_ptr(run.workspace_base, run.regions.gu_ready, idx) = g;
        }
    }
}

void set_host_dend(const RunConfig& run, uint32_t nblocks) {
    *signal_ptr(run.workspace_base, run.regions.nblocks, 0u) = nblocks;
    *signal_ptr(run.workspace_base, run.regions.d_end, 0u) = run.epoch;
}

void launch_kernel(aclrtFuncHandle fn, const RunConfig& dev_run, aclrtStream stream) {
    struct {
        RunConfig run;
    } args{dev_run};
    CHECK_ACL(aclrtLaunchKernelWithHostArgs(fn, kMaxAICores, stream, nullptr, &args, sizeof(args), nullptr, 0));
    CHECK_ACL(aclrtSynchronizeStream(stream));
}

// Case 1 & 2: README.md joint acceptance examples (all-zero 0x6969 + non-zero 0.375)
void run_case_readme_examples(aclrtFuncHandle fn, aclrtStream stream) {
    // 1a. All-zero routed block
    {
        DeviceWorkspace ws;
        ws.allocate(5120u, 2304u, 0u, 1u, 7u, 4u, 1u, 7.0f);
        write_host_block(ws.host_run, 0u, static_cast<uint32_t>(BlockKind::kRouted), 1u, {0.5f}, true);
        set_host_dend(ws.host_run, 1u);
        ws.upload(stream);
        launch_kernel(fn, ws.dev_run, stream);
        ws.download(stream);

        CHECK(*signal_ptr(ws.host_run.workspace_base, ws.host_run.regions.s_end, 0u) == 7u);
        const auto* x2 = reinterpret_cast<const uint8_t*>(ws.host_run.workspace_base + ws.host_run.regions.x2.offset);
        const auto* sf2 = reinterpret_cast<const uint8_t*>(ws.host_run.workspace_base + ws.host_run.regions.sf2.offset);
        for (uint32_t a = 0u; a < 9u; ++a) {
            CHECK(*signal_ptr(ws.host_run.workspace_base, ws.host_run.regions.act_ready, a) == 1u);
            for (uint32_t c = 0u; c < 256u; ++c) {
                CHECK(x2[x2_byte_offset(0u, 0u, a, c, 2304u)] == 0x00u);
            }
            for (uint32_t p = 0u; p < 4u; ++p) {
                uint16_t pair = 0u;
                std::memcpy(&pair, sf2 + sf2_byte_offset(0u, a, p, 0u, 2304u), 2u);
                CHECK(pair == 0x6969u);
            }
        }
        ws.free_dev();
    }

    // 1b. Non-zero gate=1, up=1, alpha=0.5, clamp=7 -> lo=0x75, hi=0x69, dequant=0.375
    {
        DeviceWorkspace ws;
        ws.allocate(5120u, 2304u, 0u, 1u, 7u, 1u, 1u, 7.0f);
        auto* gu = reinterpret_cast<uint16_t*>(ws.host_run.workspace_base + ws.host_run.regions.gu.offset);
        gu[gu_elem_offset(0u, 0u, 0u, 0u, 9u)] = f32_to_bf16_rne(1.0f);
        gu[gu_elem_offset(0u, 0u, 0u, 256u, 9u)] = f32_to_bf16_rne(1.0f);
        write_host_block(ws.host_run, 0u, static_cast<uint32_t>(BlockKind::kRouted), 1u, {0.5f}, true);
        set_host_dend(ws.host_run, 1u);
        ws.upload(stream);
        launch_kernel(fn, ws.dev_run, stream);
        ws.download(stream);

        CHECK(*signal_ptr(ws.host_run.workspace_base, ws.host_run.regions.s_end, 0u) == 7u);
        const auto* x2 = reinterpret_cast<const uint8_t*>(ws.host_run.workspace_base + ws.host_run.regions.x2.offset);
        const auto* sf2 = reinterpret_cast<const uint8_t*>(ws.host_run.workspace_base + ws.host_run.regions.sf2.offset);
        const uint8_t fp8 = x2[x2_byte_offset(0u, 0u, 0u, 0u, 2304u)];
        uint16_t pair = 0u;
        std::memcpy(&pair, sf2 + sf2_byte_offset(0u, 0u, 0u, 0u, 2304u), 2u);
        const uint8_t lo = static_cast<uint8_t>(pair & 0xffu);
        const uint8_t hi = static_cast<uint8_t>((pair >> 8) & 0xffu);
        CHECK(lo == 0x75u);
        CHECK(hi == 0x69u);
        const float dequant = e4m3fn_to_f32(fp8) * std::ldexp(1.0f, static_cast<int>(lo) - 127);
        CHECK(std::fabs(dequant - 0.375f) < 1e-6f);
        ws.free_dev();
    }

    std::printf("[PASS] A5 Case 1&2: README joint acceptance examples (zero 0x6969 & non-zero 0.375)\n");
}

// Case 3: Full byte-exact stress across F=2 mixed shared(18) + routed(9), tail valids, poison protection
void run_case_f2_byte_exact(aclrtFuncHandle fn, aclrtStream stream) {
    constexpr uint32_t kB = 6u;
    DeviceWorkspace ws;
    ws.allocate(5120u, 2304u, 2u, kB, 13u, 9u, 1u, 7.0f);
    const uint32_t j_max = ws.host_run.shape.j_max();  // 4608
    const uint32_t a_max = ws.host_run.shape.a_max();  // 18

    auto* x2_host = reinterpret_cast<uint8_t*>(ws.host_run.workspace_base + ws.host_run.regions.x2.offset);
    auto* sf2_host = reinterpret_cast<uint8_t*>(ws.host_run.workspace_base + ws.host_run.regions.sf2.offset);
    std::memset(x2_host, 0xA5, static_cast<size_t>(ws.host_run.regions.x2.bytes));
    std::memset(sf2_host, 0xA5, static_cast<size_t>(ws.host_run.regions.sf2.bytes));

    const uint32_t kinds[kB] = {
        static_cast<uint32_t>(BlockKind::kShared),
        static_cast<uint32_t>(BlockKind::kRouted),
        static_cast<uint32_t>(BlockKind::kRouted),
        static_cast<uint32_t>(BlockKind::kRouted),
        static_cast<uint32_t>(BlockKind::kShared),
        static_cast<uint32_t>(BlockKind::kRouted),
    };
    const uint32_t valids[kB] = {127u, 1u, 31u, 32u, 33u, 128u};

    auto* gu = reinterpret_cast<uint16_t*>(ws.host_run.workspace_base + ws.host_run.regions.gu.offset);
    for (uint32_t b = 0u; b < kB; ++b) {
        const uint32_t num_a = (kinds[b] == static_cast<uint32_t>(BlockKind::kShared)) ? 18u : 9u;
        std::vector<float> alphas(valids[b]);
        for (uint32_t m = 0u; m < valids[b]; ++m) {
            if (kinds[b] == static_cast<uint32_t>(BlockKind::kShared)) {
                alphas[m] = std::numeric_limits<float>::quiet_NaN();  // Verify shared skips Row
            } else {
                const uint32_t sel = (b + m) % 5u;
                alphas[m] = (sel == 0u) ? 0.0f : ((sel == 1u) ? 1.0f : 0.125f * static_cast<float>(sel));
            }
        }
        write_host_block(ws.host_run, b, kinds[b], valids[b], alphas, true);

        for (uint32_t a = 0u; a < num_a; ++a) {
            for (uint32_t m = 0u; m < valids[b]; ++m) {
                for (uint32_t c = 0u; c < 256u; ++c) {
                    // Mix negative/positive gate, extreme clamped up, and asymmetric 32-channel peaks.
                    const uint32_t grp = c / 32u;
                    float gval = 0.0f;
                    float uval = 0.0f;
                    if (grp == 0u) {
                        gval = 11.5f;   // Clamped to 7.0
                        uval = -12.0f;  // Clamped to -7.0
                    } else if (grp == 1u) {
                        gval = -3.25f;  // Negative gate (unclamped below)
                        uval = 9.0f;    // Clamped to +7.0
                    } else if (grp == 2u) {
                        gval = 0.0f;    // Zero group -> 0x69 scale
                        uval = 0.0f;
                    } else {
                        const int32_t sg = ((b + a + m + c) & 1u) ? 1 : -1;
                        gval = static_cast<float>(sg) * 0.25f * static_cast<float>(((m + c) % 9u) + 1u);
                        uval = static_cast<float>(-sg) * 0.5f * static_cast<float>(((a + c) % 5u) + 1u);
                    }
                    gu[gu_elem_offset(b, a, m, c, a_max)] = f32_to_bf16_rne(gval);
                    gu[gu_elem_offset(b, a, m, 256u + c, a_max)] = f32_to_bf16_rne(uval);
                }
            }
        }
    }
    set_host_dend(ws.host_run, kB);

    // Compute exact CPU reference buffers (starting from the same 0xA5 poison pattern).
    std::vector<uint8_t> ref_x2(static_cast<size_t>(ws.host_run.regions.x2.bytes), 0xA5u);
    std::vector<uint8_t> ref_sf2(static_cast<size_t>(ws.host_run.regions.sf2.bytes), 0xA5u);
    for (uint32_t b = 0u; b < kB; ++b) {
        const uint32_t num_a = (kinds[b] == static_cast<uint32_t>(BlockKind::kShared)) ? 18u : 9u;
        for (uint32_t a = 0u; a < num_a; ++a) {
            swiglu_quant_slice_ref(ws.host_run, b, kinds[b], valids[b], a, ref_x2.data(), ref_sf2.data());
        }
    }

    ws.upload(stream);
    launch_kernel(fn, ws.dev_run, stream);
    ws.download(stream);

    CHECK(*signal_ptr(ws.host_run.workspace_base, ws.host_run.regions.s_end, 0u) == 13u);

    // Verify exact ActReady signals (valid slices == 1, routed unused [9,18) == 0).
    for (uint32_t b = 0u; b < kB; ++b) {
        const uint32_t num_a = (kinds[b] == static_cast<uint32_t>(BlockKind::kShared)) ? 18u : 9u;
        for (uint32_t a = 0u; a < a_max; ++a) {
            const uint32_t got = *signal_ptr(ws.host_run.workspace_base, ws.host_run.regions.act_ready,
                                             act_ready_flat_idx(b, a, a_max));
            CHECK(got == (a < num_a ? 1u : 0u));
        }
    }

    // Compare EVERY byte of X2 and SF2 (both valid payload AND 0xA5 poison zones!).
    uint64_t x2_mismatches = 0u;
    uint64_t sf2_mismatches = 0u;
    for (size_t i = 0; i < ref_x2.size(); ++i) {
        if (x2_host[i] != ref_x2[i]) {
            if (x2_mismatches < 5u) {
                std::fprintf(stderr, "X2 mismatch at byte %zu: got=0x%02x ref=0x%02x\n",
                             i, x2_host[i], ref_x2[i]);
            }
            ++x2_mismatches;
        }
    }
    for (size_t i = 0; i < ref_sf2.size(); ++i) {
        if (sf2_host[i] != ref_sf2[i]) {
            if (sf2_mismatches < 5u) {
                std::fprintf(stderr, "SF2 mismatch at byte %zu: got=0x%02x ref=0x%02x\n",
                             i, sf2_host[i], ref_sf2[i]);
            }
            ++sf2_mismatches;
        }
    }
    CHECK(sf2_mismatches == 0u);
    CHECK(x2_mismatches == 0u);
    CHECK(x2_byte_offset(1u, 1u, 8u, 255u, j_max) == 596735ull);
    CHECK(sf2_byte_offset(1u, 8u, 3u, 1u, j_max) == 27394ull);

    ws.free_dev();
    std::printf("[PASS] A5 Case 3: F=2 mixed shared(18)/routed(9) + tail(1/31/32/33/127/128) byte-exact (%zu X2 B, %zu SF2 B, 0 mismatches)\n",
                ref_x2.size(), ref_sf2.size());
}

// Case 4: nblocks = 0 empty epoch
void run_case_empty(aclrtFuncHandle fn, aclrtStream stream) {
    DeviceWorkspace ws;
    ws.allocate(5120u, 2304u, 0u, 2u, 21u, 4u, 1u, 7.0f);
    set_host_dend(ws.host_run, 0u);
    ws.upload(stream);
    launch_kernel(fn, ws.dev_run, stream);
    ws.download(stream);

    CHECK(*signal_ptr(ws.host_run.workspace_base, ws.host_run.regions.s_end, 0u) == 21u);
    ws.free_dev();
    std::printf("[PASS] A5 Case 4: nblocks=0 empty epoch\n");
}

// Case 5: Real on-device concurrent B=1 forced 4-gen reuse across pool_size = 1, 4, 9
void run_case_b1_reuse(aclrtFuncHandle fn_b1, aclrtStream stream) {
    const uint32_t pool_sizes[] = {1u, 4u, 9u};
    for (uint32_t ps : pool_sizes) {
        DeviceWorkspace ws;
        ws.allocate(5120u, 2304u, 1u, 1u, 31u, ps, 1u, 7.0f);
        const uint32_t a_max = ws.host_run.shape.a_max();  // 9

        // Pre-populate GU[0] and Row[0] for all 128 rows; on-device driver cycles g=1..4.
        auto* gu = reinterpret_cast<uint16_t*>(ws.host_run.workspace_base + ws.host_run.regions.gu.offset);
        for (uint32_t a = 0u; a < a_max; ++a) {
            for (uint32_t m = 0u; m < 128u; ++m) {
                for (uint32_t c = 0u; c < 256u; ++c) {
                    gu[gu_elem_offset(0u, a, m, c, a_max)] = f32_to_bf16_rne(0.5f + 0.125f * static_cast<float>((m + c) % 5u));
                    gu[gu_elem_offset(0u, a, m, 256u + c, a_max)] = f32_to_bf16_rne(-0.25f * static_cast<float>((a + c) % 4u + 1u));
                }
            }
        }
        std::vector<float> alphas(128u, 0.5f);
        write_host_block(ws.host_run, 0u, static_cast<uint32_t>(BlockKind::kShared), 128u, alphas, false);

        // Expected final output corresponds to generation 4 (b=3, shared, valid=128).
        std::vector<uint8_t> ref_x2(static_cast<size_t>(ws.host_run.regions.x2.bytes), 0u);
        std::vector<uint8_t> ref_sf2(static_cast<size_t>(ws.host_run.regions.sf2.bytes), 0u);
        for (uint32_t a = 0u; a < a_max; ++a) {
            swiglu_quant_slice_ref(ws.host_run, 0u, static_cast<uint32_t>(BlockKind::kShared), 128u, a,
                                   ref_x2.data(), ref_sf2.data());
        }

        ws.upload(stream);
        launch_kernel(fn_b1, ws.dev_run, stream);
        ws.download(stream);

        CHECK(*signal_ptr(ws.host_run.workspace_base, ws.host_run.regions.s_end, 0u) == 31u);
        for (uint32_t a = 0u; a < a_max; ++a) {
            CHECK(*signal_ptr(ws.host_run.workspace_base, ws.host_run.regions.act_ready, a) == 4u);
        }
        const auto* x2_host = reinterpret_cast<const uint8_t*>(ws.host_run.workspace_base + ws.host_run.regions.x2.offset);
        const auto* sf2_host = reinterpret_cast<const uint8_t*>(ws.host_run.workspace_base + ws.host_run.regions.sf2.offset);
        CHECK(std::memcmp(x2_host, ref_x2.data(), ref_x2.size()) == 0);
        CHECK(std::memcmp(sf2_host, ref_sf2.data(), ref_sf2.size()) == 0);
        ws.free_dev();
    }
    std::printf("[PASS] A5 Case 5: On-device concurrent B=1 4-gen reuse (pool_size=1,4,9, byte-exact)\n");
}

// Case 6: Real on-device PeerAbort exit while S waits on withheld GUReady[0, 0]
void run_case_abort(aclrtFuncHandle fn_abort, aclrtStream stream) {
    DeviceWorkspace ws;
    ws.allocate(5120u, 2304u, 0u, 2u, 41u, 4u, 1u, 7.0f);
    write_host_block(ws.host_run, 0u, static_cast<uint32_t>(BlockKind::kRouted), 16u, std::vector<float>(16u, 1.0f), true);
    // Withhold GUReady[0, 0] so S worker 0 blocks until PeerAbort[0] == 41 arrives.
    *signal_ptr(ws.host_run.workspace_base, ws.host_run.regions.gu_ready, 0u) = 0u;

    ws.upload(stream);
    launch_kernel(fn_abort, ws.dev_run, stream);
    ws.download(stream);

    CHECK(*signal_ptr(ws.host_run.workspace_base, ws.host_run.regions.s_end, 0u) == 0u);
    CHECK(*signal_ptr(ws.host_run.workspace_base, ws.host_run.regions.act_ready, 0u) == 0u);
    ws.free_dev();
    std::printf("[PASS] A5 Case 6: On-device PeerAbort clean exit without SEnd/fake ActReady\n");
}

// Case 7: Multi-AIV scaling microbenchmark (H=5120, I=2304, F=1, B=16 full M128 blocks)
void run_benchmark(aclrtFuncHandle fn, aclrtStream stream) {
    constexpr uint32_t kB = 16u;
    constexpr int kWarmup = 5;
    constexpr int kIters = 20;
    const uint32_t pool_sizes[] = {1u, 2u, 4u, 8u, 9u, 16u, 18u};

    std::printf("\n[BENCH] SwiGLU Stage 1 A5 scaling (H=5120, I=2304, F=1, B=%u full M128 routed blocks, %u slices total):\n",
                kB, kB * 9u);

    for (uint32_t ps : pool_sizes) {
        DeviceWorkspace ws;
        ws.allocate(5120u, 2304u, 1u, kB, 100u, ps, 1u, 7.0f);
        const uint32_t a_max = ws.host_run.shape.a_max();
        auto* gu = reinterpret_cast<uint16_t*>(ws.host_run.workspace_base + ws.host_run.regions.gu.offset);
        for (uint32_t b = 0u; b < kB; ++b) {
            write_host_block(ws.host_run, b, static_cast<uint32_t>(BlockKind::kRouted), 128u,
                             std::vector<float>(128u, 0.5f), true);
            for (uint32_t a = 0u; a < a_max; ++a) {
                for (uint32_t m = 0u; m < 128u; ++m) {
                    gu[gu_elem_offset(b, a, m, 0u, a_max)] = f32_to_bf16_rne(1.0f);
                    gu[gu_elem_offset(b, a, m, 256u, a_max)] = f32_to_bf16_rne(1.0f);
                }
            }
        }
        set_host_dend(ws.host_run, kB);

        // Snapshot initialized local signal region so each iteration resets ActReady/SEnd cleanly.
        const size_t sig_off = static_cast<size_t>(ws.host_run.regions.local_signal_zero_begin);
        const size_t sig_len = static_cast<size_t>(ws.host_run.regions.local_signal_zero_bytes);
        std::vector<uint8_t> init_ctrl(ws.host_buf.begin() + sig_off, ws.host_buf.begin() + sig_off + sig_len);

        ws.upload(stream);

        aclrtEvent ev_start = nullptr, ev_stop = nullptr;
        CHECK_ACL(aclrtCreateEvent(&ev_start));
        CHECK_ACL(aclrtCreateEvent(&ev_stop));

        std::vector<float> us_samples;
        us_samples.reserve(kIters);

        struct {
            RunConfig run;
        } args{ws.dev_run};

        for (int it = 0; it < kWarmup + kIters; ++it) {
            CHECK_ACL(aclrtMemcpyAsync(reinterpret_cast<uint8_t*>(ws.dev_ws) + sig_off, sig_len,
                                       init_ctrl.data(), sig_len, ACL_MEMCPY_HOST_TO_DEVICE, stream));
            CHECK_ACL(aclrtRecordEvent(ev_start, stream));
            CHECK_ACL(aclrtLaunchKernelWithHostArgs(fn, kMaxAICores, stream, nullptr, &args, sizeof(args), nullptr, 0));
            CHECK_ACL(aclrtRecordEvent(ev_stop, stream));
            CHECK_ACL(aclrtSynchronizeStream(stream));

            if (it >= kWarmup) {
                float ms = 0.0f;
                CHECK_ACL(aclrtEventElapsedTime(&ms, ev_start, ev_stop));
                us_samples.push_back(ms * 1000.0f);
            }
        }

        std::sort(us_samples.begin(), us_samples.end());
        const float median_us = us_samples[us_samples.size() / 2u];
        const float mean_us = std::accumulate(us_samples.begin(), us_samples.end(), 0.0f) /
                              static_cast<float>(us_samples.size());
        // Total GM traffic per M128 routed block: GU read (1.125 MiB) + Row read (2.5 KiB) + X2+SF2 write (297 KiB) = ~1.422 MiB
        const double total_gb = static_cast<double>(kB) * (1179648.0 + 2560.0 + 294912.0 + 9216.0) / 1e9;
        const double bw_gbs = total_gb / (static_cast<double>(median_us) * 1e-6);

        std::printf("  N_S=%2u AIVs | median=%7.2f us | mean=%7.2f us | per_M128_block=%5.2f us | eff_BW=%6.1f GB/s\n",
                    ps, median_us, mean_us, median_us / static_cast<float>(kB), bw_gbs);

        CHECK_ACL(aclrtDestroyEvent(ev_start));
        CHECK_ACL(aclrtDestroyEvent(ev_stop));
        ws.free_dev();
    }
}

// Case 8: Per-rank BS=32,64,128,256,512,1024 uniform EP64 sweep (E=384 -> L=6 local, TopK=6, F=1 shared)
void run_bs_sweep_benchmark(aclrtFuncHandle fn, aclrtStream stream) {
    constexpr int kWarmup = 5;
    constexpr int kIters = 15;
    const uint32_t bs_list[] = {32u, 64u, 128u, 256u, 512u, 1024u};
    const uint32_t pool_sizes[] = {4u, 8u, 9u, 16u, 18u};

    std::printf("\n[BS-SWEEP] Uniform EP64 per-rank BS sweep (H=5120, I=2304, L=6 local experts, TopK=6, F=1 shared):\n");
    std::printf("  %-6s | %-6s | %-5s | %-7s | %-9s | %-9s | %-9s | %-9s | %-9s\n",
                "BS/rk", "Blocks", "Valid", "DataMB", "N_S=4 us", "N_S=8 us", "N_S=9 us", "N_S=16 us", "N_S=18 us");
    std::printf("  -------+--------+-------+---------+-----------+-----------+-----------+-----------+----------\n");

    for (uint32_t bs : bs_list) {
        const uint32_t blocks_per_expert = (bs + 127u) / 128u;
        const uint32_t routed_blocks = 6u * blocks_per_expert;
        const uint32_t shared_blocks = blocks_per_expert;
        const uint32_t total_blocks = routed_blocks + shared_blocks;
        const uint32_t valid_per_block = (bs < 128u) ? bs : 128u;

        // Effective GM traffic across all routed + shared blocks (MB)
        const double routed_mb = static_cast<double>(routed_blocks) * static_cast<double>(valid_per_block) *
                                 (9.0 * 512.0 * 2.0 + 20.0 + 2304.0 + 36.0 * 2.0) / 1e6;
        const double shared_mb = static_cast<double>(shared_blocks) * static_cast<double>(valid_per_block) *
                                 (9.0 * 512.0 * 2.0 + 2304.0 + 36.0 * 2.0) / 1e6;
        const double total_mb = routed_mb + shared_mb;

        float meds[5] = {};
        for (size_t pi = 0; pi < 5u; ++pi) {
            const uint32_t ps = pool_sizes[pi];
            DeviceWorkspace ws;
            ws.allocate(5120u, 2304u, 1u, total_blocks, 200u + bs, ps, 1u, 7.0f);
            const uint32_t a_max = ws.host_run.shape.a_max();
            auto* gu = reinterpret_cast<uint16_t*>(ws.host_run.workspace_base + ws.host_run.regions.gu.offset);

            for (uint32_t b = 0u; b < total_blocks; ++b) {
                const uint32_t kind = (b < shared_blocks) ? static_cast<uint32_t>(BlockKind::kShared)
                                                          : static_cast<uint32_t>(BlockKind::kRouted);
                write_host_block(ws.host_run, b, kind, valid_per_block,
                                 std::vector<float>(valid_per_block, 0.5f), true);
                for (uint32_t a = 0u; a < a_max; ++a) {
                    gu[gu_elem_offset(b, a, 0u, 0u, a_max)] = f32_to_bf16_rne(1.0f);
                    gu[gu_elem_offset(b, a, 0u, 256u, a_max)] = f32_to_bf16_rne(1.0f);
                }
            }
            set_host_dend(ws.host_run, total_blocks);

            const size_t sig_off = static_cast<size_t>(ws.host_run.regions.local_signal_zero_begin);
            const size_t sig_len = static_cast<size_t>(ws.host_run.regions.local_signal_zero_bytes);
            std::vector<uint8_t> init_ctrl(ws.host_buf.begin() + sig_off, ws.host_buf.begin() + sig_off + sig_len);

            ws.upload(stream);
            aclrtEvent ev_start = nullptr, ev_stop = nullptr;
            CHECK_ACL(aclrtCreateEvent(&ev_start));
            CHECK_ACL(aclrtCreateEvent(&ev_stop));
            std::vector<float> us_samples;
            us_samples.reserve(kIters);

            struct {
                RunConfig run;
            } args{ws.dev_run};

            for (int it = 0; it < kWarmup + kIters; ++it) {
                CHECK_ACL(aclrtMemcpyAsync(reinterpret_cast<uint8_t*>(ws.dev_ws) + sig_off, sig_len,
                                           init_ctrl.data(), sig_len, ACL_MEMCPY_HOST_TO_DEVICE, stream));
                CHECK_ACL(aclrtRecordEvent(ev_start, stream));
                CHECK_ACL(aclrtLaunchKernelWithHostArgs(fn, kMaxAICores, stream, nullptr, &args, sizeof(args), nullptr, 0));
                CHECK_ACL(aclrtRecordEvent(ev_stop, stream));
                CHECK_ACL(aclrtSynchronizeStream(stream));

                if (it >= kWarmup) {
                    float ms = 0.0f;
                    CHECK_ACL(aclrtEventElapsedTime(&ms, ev_start, ev_stop));
                    us_samples.push_back(ms * 1000.0f);
                }
            }
            std::sort(us_samples.begin(), us_samples.end());
            meds[pi] = us_samples[us_samples.size() / 2u];

            CHECK_ACL(aclrtDestroyEvent(ev_start));
            CHECK_ACL(aclrtDestroyEvent(ev_stop));
            ws.free_dev();
        }

        std::printf("  %-6u | %2u+%u=%-2u | %-5u | %7.2f | %9.2f | %9.2f | %9.2f | %9.2f | %9.2f\n",
                    bs, routed_blocks, shared_blocks, total_blocks, valid_per_block, total_mb,
                    meds[0], meds[1], meds[2], meds[3], meds[4]);
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <swiglu_npu_test.o> <device_id>\n", argv[0]);
        return 1;
    }
    const char* bin_path = argv[1];
    const int device = std::atoi(argv[2]);

    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(device));
    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));
    aclrtBinHandle binary = nullptr;
    CHECK_ACL(aclrtBinaryLoadFromFile(bin_path, nullptr, &binary));

    aclrtFuncHandle fn_standalone = nullptr;
    aclrtFuncHandle fn_b1_reuse = nullptr;
    aclrtFuncHandle fn_abort = nullptr;
    CHECK_ACL(aclrtBinaryGetFunction(binary, "swiglu_stage1_standalone", &fn_standalone));
    CHECK_ACL(aclrtBinaryGetFunction(binary, "swiglu_stage1_b1_reuse", &fn_b1_reuse));
    CHECK_ACL(aclrtBinaryGetFunction(binary, "swiglu_stage1_abort_test", &fn_abort));

    run_case_readme_examples(fn_standalone, stream);
    run_case_f2_byte_exact(fn_standalone, stream);
    run_case_empty(fn_standalone, stream);
    run_case_b1_reuse(fn_b1_reuse, stream);
    run_case_abort(fn_abort, stream);
    run_benchmark(fn_standalone, stream);
    run_bs_sweep_benchmark(fn_standalone, stream);

    CHECK_ACL(aclrtBinaryUnLoad(binary));
    CHECK_ACL(aclrtDestroyStream(stream));
    CHECK_ACL(aclFinalize());
    std::printf("\nALL ④ SwiGLU Ascend A5 NPU tests PASSED.\n");
    return 0;
}
