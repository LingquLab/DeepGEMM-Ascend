// Copyright (c) 2026, DeepGEMM Ascend contributors.
// Ascend A5 single-card ACL host driver for:
//   1) MM-002 cross-domain visibility probes (AIC PIPE_FIX -> AIV & AIV MTE3 -> AIC MTE2->PIPE_S)
//   2) Standalone GMM functional check (pre-filled W1Pool/W2Pool/X1/X2 + mock signals)
//   3) Standalone GMM hot-L2 & cold-L2 (>256 MiB flush) performance benchmark with N_G & toggle sweep
//
// Build on Ascend A5 server (CANN 9.2.1):
//   g++ -std=c++20 -O2 -Ideep_gemm/include -I$ASCEND_HOME_PATH/include \
//     tests/megamoe_pooled/gmm_npu_probe_bench_host.cpp \
//     -L$ASCEND_HOME_PATH/lib64 -lascendcl -o gmm_npu_probe_bench_host

#include <acl/acl.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <deep_gemm/megamoe_pooled/common.hpp>
#include <deep_gemm/megamoe_pooled/gmm/gmm_scheduler.hpp>
#include <deep_gemm/megamoe_pooled/gmm/gmm_kernel.hpp>
#include "gmm_npu_probe_bench.hpp"

using namespace deep_gemm::megamoe_pooled;
using namespace deep_gemm::megamoe_pooled::npu_bench;

#define CHECK_ACL(call)                                                                           \
    do {                                                                                          \
        const auto code__ = (call);                                                               \
        if (code__ != ACL_SUCCESS) {                                                              \
            std::fprintf(stderr, "%s failed: %d\n", #call, static_cast<int>(code__));             \
            const char* recent__ = aclGetRecentErrMsg();                                          \
            if (recent__) std::fprintf(stderr, "%.2000s\n", recent__);                            \
            return 1;                                                                             \
        }                                                                                         \
    } while (0)

namespace {

int run_visibility_probes(aclrtBinHandle binary, aclrtStream stream) {
    void* dev_buf = nullptr;
    CHECK_ACL(aclrtMalloc(&dev_buf, sizeof(VisibilityProbeBuf), ACL_MEM_MALLOC_HUGE_FIRST));

    std::vector<uint8_t> host_raw(sizeof(VisibilityProbeBuf), 0u);
    auto* host_buf = reinterpret_cast<VisibilityProbeBuf*>(host_raw.data());

    // Initialize B = 1.0 (E4M3FN 0x38), SFA/SFB = 127 (0x7f7f -> scale 1.0)
    std::memset(host_buf->fix_probe_b, 0x38, sizeof(host_buf->fix_probe_b));
    for (auto& v : host_buf->fix_probe_sfa) v = 0x7f7f;
    for (auto& v : host_buf->fix_probe_sfb) v = 0x7f7f;

    const char* probe_names[4] = {
        "gmm_pooled_probe_fix_vis",
        "gmm_pooled_probe_fix_vis_nobarrier",
        "gmm_pooled_probe_mte3_mte2",
        "gmm_pooled_probe_mte3_mte2_nobarrier",
    };
    const char* probe_labels[4] = {
        "Probe 1a (MM-002 AIC PIPE_FIX -> cross-domain AIV MTE2, WITH barrier)",
        "Probe 1b (Negative counterexample: AIC PIPE_FIX -> AIV, NO barrier)",
        "Probe 2a (MM-002 AIV MTE3 -> cross-domain AIC MTE2 -> PIPE_S retire, WITH barrier)",
        "Probe 2b (Negative counterexample: AIV MTE3 -> AIC MTE2, NO PIPE_MTE2->PIPE_S)",
    };
    const bool expect_pass[4] = {true, false, true, false};

    int status = 0;
    for (int p = 0; p < 4; ++p) {
        host_buf->aic_to_aiv_ready.value = 0u;
        host_buf->aiv_to_aic_ack.value = 0u;
        host_buf->aiv_to_aic_ready.value = 0u;
        host_buf->aic_to_aiv_free.value = 0u;
        host_buf->result_failures.value = 0u;
        host_buf->result_rounds_done.value = 0u;
        host_buf->result_first_round.value = 0u;
        host_buf->result_observed.value = 0u;

        CHECK_ACL(aclrtMemcpy(dev_buf, sizeof(VisibilityProbeBuf), host_buf,
                              sizeof(VisibilityProbeBuf), ACL_MEMCPY_HOST_TO_DEVICE));

        aclrtFuncHandle fn = nullptr;
        CHECK_ACL(aclrtBinaryGetFunction(binary, probe_names[p], &fn));
        struct { void* raw; } args{dev_buf};
        // Launch 32 blocks so block 0 (domain 0) and block 16 (domain 1) both run
        CHECK_ACL(aclrtLaunchKernelWithHostArgs(fn, 32, stream, nullptr, &args, sizeof(args), nullptr, 0));
        CHECK_ACL(aclrtSynchronizeStream(stream));

        CHECK_ACL(aclrtMemcpy(host_buf, sizeof(VisibilityProbeBuf), dev_buf,
                              sizeof(VisibilityProbeBuf), ACL_MEMCPY_DEVICE_TO_HOST));

        const bool zero_fail = (host_buf->result_rounds_done.value == kProbeRounds &&
                                host_buf->result_failures.value == 0u);
        std::printf("[PROBE] %s: rounds=%u/%u failures=%u first_fail_round=%u first_obs=0x%x -> %s\n",
                    probe_labels[p],
                    host_buf->result_rounds_done.value,
                    kProbeRounds,
                    host_buf->result_failures.value,
                    host_buf->result_first_round.value,
                    host_buf->result_observed.value,
                    expect_pass[p] ? (zero_fail ? "PASS" : "FAIL")
                                   : (zero_fail ? "OBSERVED_NO_RACE" : "OBSERVED_RACE_AS_EXPECTED"));
        if (expect_pass[p] && !zero_fail) {
            status = 1;
        }
    }

    CHECK_ACL(aclrtFree(dev_buf));
    return status;
}

int run_standalone_gmm_bench(aclrtBinHandle binary, aclrtStream stream, const BenchParams& bp) {
    // Standalone G-pool benchmark with pre-populated W1Pool[0..2]/W2Pool[0..2], X1, X2, and ready signals.
    // Note: For standalone G-pool timing without concurrent W/S pools, use L <= 3 (fits in 3+3 weight pool
    // with pre-set W1Ready/W2Ready=1) and B >= total_blocks (no slot reuse stall), with ActReady pre-set!
    const uint32_t L = std::min(bp.num_local_experts, kWeightPoolSlots);
    const uint32_t n_routed_blocks = L * bp.blocks_per_expert;
    const uint32_t n_shared_blocks = (bp.num_shared_experts > 0u) ? 1u : 0u;
    const uint32_t total_blocks = n_shared_blocks + n_routed_blocks;
    const uint32_t B = std::max(bp.num_block_slots, total_blocks);

    RunConfig cfg{};
    cfg.protocol_version = kProtocolVersion;
    cfg.epoch = 7u;
    cfg.activation_clamp = 7.0f;
    cfg.gmm_dynamic_l2_evict = bp.dynamic_l2_evict;
    cfg.gmm_deferred_fix_publish = bp.deferred_fix_publish;
    cfg.gmm_trace_enabled = bp.enable_trace;

    cfg.shape.num_ranks = 1u;
    cfg.shape.rank = 0u;
    cfg.shape.num_experts = L;
    cfg.shape.num_shared_experts = bp.num_shared_experts;
    cfg.shape.num_tokens = kBlockM;
    cfg.shape.num_max_tokens_per_rank = kBlockM;
    cfg.shape.num_topk = 8u;
    cfg.shape.hidden = bp.hidden;
    cfg.shape.intermediate_hidden = bp.intermediate;
    cfg.shape.num_block_slots = B;

    cfg.pool_map = make_pool_map(bp.num_g_cores, 16u, 16u, 16u, 16u);
    PoolPrivateSizes priv{};
    priv.g_private_bytes = gmm_private_bytes(B, L);
    if (!build_region_table(cfg.shape, priv, cfg.regions)) {
        std::fprintf(stderr, "build_region_table failed\n");
        return 1;
    }

    void* dev_ws = nullptr;
    void* dev_input_x = nullptr;
    void* dev_input_sf = nullptr;
    void* dev_wsf1 = nullptr;
    void* dev_wsf2 = nullptr;
    void* dev_sw1 = nullptr;
    void* dev_swsf1 = nullptr;
    void* dev_sw2 = nullptr;
    void* dev_swsf2 = nullptr;
    void* dev_trace = nullptr;
    void* dev_l2_flush = nullptr;

    const uint64_t H = bp.hidden;
    const uint64_t I = bp.intermediate;
    const uint64_t F = bp.num_shared_experts;
    const uint64_t wsf1_bytes = L * cfg.shape.a_routed() * (H / 64u) * kBlockN * 2u;
    const uint64_t wsf2_bytes = L * cfg.shape.num_z_slices() * (I / 64u) * kBlockN * 2u;

    CHECK_ACL(aclrtMalloc(&dev_ws, cfg.regions.total_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&dev_input_x, kBlockM * H, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&dev_input_sf, kBlockM * (H / 64u) * 2u, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&dev_wsf1, wsf1_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&dev_wsf2, wsf2_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    if (F > 0u) {
        CHECK_ACL(aclrtMalloc(&dev_sw1, F * 2u * I * H, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(&dev_swsf1, cfg.shape.a_shared() * (H / 64u) * kBlockN * 2u, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(&dev_sw2, F * I * H, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(&dev_swsf2, cfg.shape.num_z_slices() * (F * I / 64u) * kBlockN * 2u, ACL_MEM_MALLOC_HUGE_FIRST));
    }
    if (bp.enable_trace) {
        CHECK_ACL(aclrtMalloc(&dev_trace, sizeof(GmmTraceBuffer), ACL_MEM_MALLOC_HUGE_FIRST));
    }
    constexpr uint64_t kL2FlushBytes = 256ull * 1024ull * 1024ull;  // 256 MiB > A5 L2 cache
    if (bp.cold_l2) {
        CHECK_ACL(aclrtMalloc(&dev_l2_flush, kL2FlushBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    }

    cfg.workspace_base = reinterpret_cast<uint64_t>(dev_ws);
    cfg.workspace_bytes = cfg.regions.total_bytes;
    cfg.input_x = reinterpret_cast<uint64_t>(dev_input_x);
    cfg.input_x_sf = reinterpret_cast<uint64_t>(dev_input_sf);
    cfg.w4_l1 = 0x300000000ull;  // Not read by standalone GMM bench (pre-expanded W1Pool/W2Pool)
    cfg.w4_l2 = 0x320000000ull;
    cfg.wsf_l1 = reinterpret_cast<uint64_t>(dev_wsf1);
    cfg.wsf_l2 = reinterpret_cast<uint64_t>(dev_wsf2);
    cfg.shared_w1 = reinterpret_cast<uint64_t>(dev_sw1);
    cfg.shared_wsf1 = reinterpret_cast<uint64_t>(dev_swsf1);
    cfg.shared_w2 = reinterpret_cast<uint64_t>(dev_sw2);
    cfg.shared_wsf2 = reinterpret_cast<uint64_t>(dev_swsf2);

    if (validate_run_config_status(cfg, false) != ValidateStatus::kOk) {
        std::fprintf(stderr, "validate_run_config failed\n");
        return 1;
    }

    // Prepare host snapshot of local signal + descriptor section with pre-filled mock upstream signals
    std::vector<uint8_t> init_ctrl(static_cast<size_t>(cfg.regions.local_signal_zero_bytes), 0u);
    auto ctrl_ptr = [&](const RegionEntry& r, uint64_t byte_off = 0u) -> uint8_t* {
        return init_ctrl.data() + (r.offset - cfg.regions.local_signal_zero_begin) + byte_off;
    };

    // Pre-fill W1Ready[0..L-1]=1, W2Ready[0..L-1]=1, ExpertBlockCount[0..L-1]={blocks_per_expert, epoch}
    for (uint32_t e = 0u; e < L; ++e) {
        *reinterpret_cast<uint32_t*>(ctrl_ptr(cfg.regions.w1_ready, e * kSignalStrideBytes)) = 1u;
        *reinterpret_cast<uint32_t*>(ctrl_ptr(cfg.regions.w2_ready, e * kSignalStrideBytes)) = 1u;
        auto* ec = reinterpret_cast<ExpertBlockCountSlot*>(ctrl_ptr(cfg.regions.expert_block_count, e * kExpertCountStrideBytes));
        ec->count = bp.blocks_per_expert;
        ec->ready_epoch = cfg.epoch;
    }
    // Pre-fill BlockDesc, PlanReady=1, XReady=1, ActReady=1 for all blocks
    uint32_t b = 0u;
    const uint32_t Amax = cfg.shape.a_max();
    if (n_shared_blocks > 0u) {
        auto* bs = reinterpret_cast<BlockSlot*>(ctrl_ptr(cfg.regions.block_desc, b * kBlockStrideBytes));
        bs->desc = BlockDesc{cfg.epoch, b, static_cast<uint32_t>(BlockKind::kShared), kNone, 0u, kBlockM};
        *reinterpret_cast<uint32_t*>(ctrl_ptr(cfg.regions.plan_ready, b * kSignalStrideBytes)) = 1u;
        *reinterpret_cast<uint32_t*>(ctrl_ptr(cfg.regions.x_ready, b * kSignalStrideBytes)) = 1u;
        for (uint32_t a = 0u; a < cfg.shape.a_shared(); ++a) {
            *reinterpret_cast<uint32_t*>(ctrl_ptr(cfg.regions.act_ready, act_ready_flat_idx(b, a, Amax) * kSignalStrideBytes)) = 1u;
        }
        ++b;
    }
    for (uint32_t e = 0u; e < L; ++e) {
        for (uint32_t k = 0u; k < bp.blocks_per_expert; ++k, ++b) {
            auto* bs = reinterpret_cast<BlockSlot*>(ctrl_ptr(cfg.regions.block_desc, b * kBlockStrideBytes));
            bs->desc = BlockDesc{cfg.epoch, b, static_cast<uint32_t>(BlockKind::kRouted), e, k * kBlockM, kBlockM};
            *reinterpret_cast<uint32_t*>(ctrl_ptr(cfg.regions.plan_ready, b * kSignalStrideBytes)) = 1u;
            *reinterpret_cast<uint32_t*>(ctrl_ptr(cfg.regions.x_ready, b * kSignalStrideBytes)) = 1u;
            for (uint32_t a = 0u; a < cfg.shape.a_routed(); ++a) {
                *reinterpret_cast<uint32_t*>(ctrl_ptr(cfg.regions.act_ready, act_ready_flat_idx(b, a, Amax) * kSignalStrideBytes)) = 1u;
            }
        }
    }
    *reinterpret_cast<uint32_t*>(ctrl_ptr(cfg.regions.nblocks, 0u)) = total_blocks;
    *reinterpret_cast<uint32_t*>(ctrl_ptr(cfg.regions.d_end, 0u)) = cfg.epoch;

    // Zero payload buffers once and set identity scale factors (0x7f / 0x85)
    CHECK_ACL(aclrtMemset(dev_ws, cfg.regions.total_bytes, 0, cfg.regions.total_bytes));
    CHECK_ACL(aclrtMemset(dev_input_x, kBlockM * H, 0x38, kBlockM * H));
    CHECK_ACL(aclrtMemset(dev_input_sf, kBlockM * (H / 64u) * 2u, 0x7f, kBlockM * (H / 64u) * 2u));
    CHECK_ACL(aclrtMemset(dev_wsf1, wsf1_bytes, 0x85, wsf1_bytes));
    CHECK_ACL(aclrtMemset(dev_wsf2, wsf2_bytes, 0x85, wsf2_bytes));

    aclrtFuncHandle fn = nullptr;
    const char* sym = bp.enable_trace ? "gmm_pooled_standalone_trace" : "gmm_pooled_standalone_notrace";
    CHECK_ACL(aclrtBinaryGetFunction(binary, sym, &fn));

    aclrtEvent ev_start = nullptr, ev_stop = nullptr;
    CHECK_ACL(aclrtCreateEvent(&ev_start));
    CHECK_ACL(aclrtCreateEvent(&ev_stop));

    struct LaunchArgs {
        RunConfig cfg;
        GmmTraceBuffer* trace_buf;
    } args{cfg, reinterpret_cast<GmmTraceBuffer*>(dev_trace)};

    std::vector<float> lat_ms;
    lat_ms.reserve(bp.timed_iters);
    const uint32_t total_iters = bp.warmup_iters + bp.timed_iters;
    for (uint32_t it = 0u; it < total_iters; ++it) {
        // Re-upload clean control/signal section before each run
        CHECK_ACL(aclrtMemcpyAsync(
            reinterpret_cast<uint8_t*>(dev_ws) + cfg.regions.local_signal_zero_begin,
            cfg.regions.local_signal_zero_bytes,
            init_ctrl.data(), init_ctrl.size(), ACL_MEMCPY_HOST_TO_DEVICE, stream));
        if (bp.cold_l2 && dev_l2_flush != nullptr) {
            CHECK_ACL(aclrtMemsetAsync(dev_l2_flush, kL2FlushBytes, static_cast<int>(it & 0xffu),
                                       kL2FlushBytes, stream));
        }
        CHECK_ACL(aclrtRecordEvent(ev_start, stream));
        CHECK_ACL(aclrtLaunchKernelWithHostArgs(fn, kMaxAICores, stream, nullptr, &args, sizeof(args), nullptr, 0));
        CHECK_ACL(aclrtRecordEvent(ev_stop, stream));
        CHECK_ACL(aclrtSynchronizeStream(stream));

        if (it >= bp.warmup_iters) {
            float ms = 0.0f;
            CHECK_ACL(aclrtEventElapsedTime(&ms, ev_start, ev_stop));
            lat_ms.push_back(ms);
        }
    }

    // Verify GEnd == epoch and zero errors after last run
    uint32_t g_end_obs = 0u;
    ErrorSlot g_err{};
    CHECK_ACL(aclrtMemcpy(&g_end_obs, sizeof(g_end_obs),
                          reinterpret_cast<uint8_t*>(dev_ws) + cfg.regions.g_end.offset,
                          sizeof(g_end_obs), ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK_ACL(aclrtMemcpy(&g_err, sizeof(g_err),
                          reinterpret_cast<uint8_t*>(dev_ws) + cfg.regions.error_slots.offset +
                              static_cast<uint32_t>(PoolId::kG) * kErrorStrideBytes,
                          sizeof(g_err), ACL_MEMCPY_DEVICE_TO_HOST));

    std::sort(lat_ms.begin(), lat_ms.end());
    double sum = 0.0;
    for (float v : lat_ms) sum += v;
    const double mean_us = (sum / static_cast<double>(lat_ms.size())) * 1000.0;
    const double p50_us = lat_ms[lat_ms.size() / 2u] * 1000.0;
    const double p95_us = lat_ms[static_cast<size_t>(lat_ms.size() * 0.95)] * 1000.0;

    std::printf(
        "[BENCH] N_G=%u H=%u I=%u L=%u F=%u blocks=%u cold_l2=%u l2_evict=%u defer_fix=%u "
        "warmup=%u iters=%u | mean=%.2f us p50=%.2f us p95=%.2f us | GEnd=%u err=%u\n",
        bp.num_g_cores, bp.hidden, bp.intermediate, L, bp.num_shared_experts, total_blocks,
        bp.cold_l2, bp.dynamic_l2_evict, bp.deferred_fix_publish,
        bp.warmup_iters, bp.timed_iters, mean_us, p50_us, p95_us, g_end_obs, g_err.record.code);

    CHECK_ACL(aclrtDestroyEvent(ev_start));
    CHECK_ACL(aclrtDestroyEvent(ev_stop));
    if (dev_l2_flush) CHECK_ACL(aclrtFree(dev_l2_flush));
    if (dev_trace) CHECK_ACL(aclrtFree(dev_trace));
    if (dev_swsf2) CHECK_ACL(aclrtFree(dev_swsf2));
    if (dev_sw2) CHECK_ACL(aclrtFree(dev_sw2));
    if (dev_swsf1) CHECK_ACL(aclrtFree(dev_swsf1));
    if (dev_sw1) CHECK_ACL(aclrtFree(dev_sw1));
    CHECK_ACL(aclrtFree(dev_wsf2));
    CHECK_ACL(aclrtFree(dev_wsf1));
    CHECK_ACL(aclrtFree(dev_input_sf));
    CHECK_ACL(aclrtFree(dev_input_x));
    CHECK_ACL(aclrtFree(dev_ws));

    return (g_end_obs == cfg.epoch && g_err.record.code == 0u) ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr,
                     "Usage: %s <gmm_npu_probe_bench.o> <device_id> [mode=all|probe|bench]\n",
                     argv[0]);
        return 1;
    }
    const char* bin_path = argv[1];
    const int device = std::atoi(argv[2]);
    const char* mode = (argc >= 4) ? argv[3] : "all";

    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(device));
    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));
    aclrtBinHandle binary = nullptr;
    CHECK_ACL(aclrtBinaryLoadFromFile(bin_path, nullptr, &binary));

    int rc = 0;
    if (std::strcmp(mode, "all") == 0 || std::strcmp(mode, "probe") == 0) {
        rc |= run_visibility_probes(binary, stream);
    }
    if (rc == 0 && (std::strcmp(mode, "all") == 0 || std::strcmp(mode, "bench") == 0)) {
        // Sweep N_G in {8, 16, 32}, hot vs cold L2, and Opt-3/Opt-4 toggles
        for (uint32_t ng : {8u, 16u, 32u}) {
            for (uint32_t cold : {0u, 1u}) {
                BenchParams bp{};
                bp.num_g_cores = ng;
                bp.cold_l2 = cold;
                rc |= run_standalone_gmm_bench(binary, stream, bp);
            }
        }
        // Ablation on N_G = 32 (hot L2): Opt-3 dynamic L2 evict & Opt-4 deferred Fixpipe publish
        for (uint32_t opt3 : {0u, 1u}) {
            for (uint32_t opt4 : {0u, 1u}) {
                if (opt3 == 0u && opt4 == 0u) continue;
                BenchParams bp{};
                bp.num_g_cores = 32u;
                bp.cold_l2 = 0u;
                bp.dynamic_l2_evict = opt3;
                bp.deferred_fix_publish = opt4;
                rc |= run_standalone_gmm_bench(binary, stream, bp);
            }
        }
    }

    CHECK_ACL(aclrtBinaryUnLoad(binary));
    CHECK_ACL(aclrtDestroyStream(stream));
    CHECK_ACL(aclFinalize());
    return rc;
}
