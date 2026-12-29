// Host runner for 32-AIC pure GMM L2-resident vs HBM roofline benchmark.
#include <acl/acl.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

#include <deep_gemm/megamoe_pooled/common.hpp>
#include <deep_gemm/megamoe_pooled/gmm/gmm_kernel.hpp>
#include <deep_gemm/megamoe_pooled/gmm/gmm_scheduler.hpp>

using namespace deep_gemm::megamoe_pooled;

#define ACL_CHECK(call)                                                                      \
    do {                                                                                     \
        const auto err__ = (call);                                                           \
        if (err__ != ACL_SUCCESS) {                                                          \
            std::fprintf(stderr, "ACL error %d at %s:%d: %s\n", static_cast<int>(err__),     \
                         __FILE__, __LINE__, #call);                                         \
            const char* msg__ = aclGetRecentErrMsg();                                        \
            if (msg__) std::fprintf(stderr, "%.2000s\n", msg__);                             \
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

struct alignas(64) GmmRooflineArgs {
    RunConfig cfg;
    uint64_t tasks_ptr;
    uint32_t num_tasks;
    uint32_t use_trace;
};

static void launch(aclrtFuncHandle fn, const GmmRooflineArgs& args, aclrtStream stream) {
    GmmRooflineArgs a = args;
    ACL_CHECK(aclrtLaunchKernelWithHostArgs(fn, kMaxAICores, stream, nullptr, &a, sizeof(a), nullptr, 0u));
}

static void print_trace_summary(const GmmTraceBuffer& tb, const char* name, double wall_mean, double wall_p50) {
    constexpr double kCycPerUs = 1000.0;
    constexpr double kFlopG1 = 2.0 * 128.0 * 512.0 * 5120.0 / 1e9;  // 0.67108864 GFLOPs
    constexpr double kFlopG2 = 2.0 * 128.0 * 512.0 * 2304.0 / 1e9;  // 0.301989888 GFLOPs
    uint64_t t_min = std::numeric_limits<uint64_t>::max(), t_max = 0u;
    uint64_t st_tile[4]{}, st_k0[4]{}, st_mte2[4]{}, st_mte1[4]{}, st_cube[4]{};
    uint32_t st_cnt[4]{};
    uint32_t ovf = 0u;

    double sum_aic_span_tflops = 0.0;
    double sum_aic_busy_tflops = 0.0;
    double aic_span_sum = 0.0, aic_span_min = 1e18, aic_span_max = 0.0;
    double aic_busy_sum = 0.0, aic_busy_min = 1e18, aic_busy_max = 0.0;
    double aic_gap_sum = 0.0, aic_gap_min = 1e18, aic_gap_max = 0.0;
    double total_flops = 0.0;
    uint32_t active_aics = 0u;

    for (uint32_t aic = 0u; aic < kMaxAICores; ++aic) {
        const auto& wt = tb.workers[aic];
        if (wt.overflow) ++ovf;
        const uint32_t n = std::min<uint32_t>(wt.count, kGmmTraceCapPerWorker);
        uint64_t a_t0 = std::numeric_limits<uint64_t>::max(), a_t1 = 0u, a_busy_cyc = 0u;
        double a_flops = 0.0;
        for (uint32_t i = 0u; i < n; ++i) {
            const auto& ev = wt.events[i];
            if (ev.end_cycle < ev.begin_cycle) continue;
            const uint64_t dur = ev.end_cycle - ev.begin_cycle;
            const auto k = static_cast<GmmTraceKind>(ev.kind);
            if (k == GmmTraceKind::kSharedGmm1Tile) { t_min = std::min(t_min, ev.begin_cycle); t_max = std::max(t_max, ev.end_cycle); st_tile[0] += dur; ++st_cnt[0]; a_t0 = std::min(a_t0, ev.begin_cycle); a_t1 = std::max(a_t1, ev.end_cycle); a_busy_cyc += dur; a_flops += kFlopG1; }
            else if (k == GmmTraceKind::kSharedGmm2Tile) { t_min = std::min(t_min, ev.begin_cycle); t_max = std::max(t_max, ev.end_cycle); st_tile[1] += dur; ++st_cnt[1]; a_t0 = std::min(a_t0, ev.begin_cycle); a_t1 = std::max(a_t1, ev.end_cycle); a_busy_cyc += dur; a_flops += kFlopG2; }
            else if (k == GmmTraceKind::kGmm1Tile) { t_min = std::min(t_min, ev.begin_cycle); t_max = std::max(t_max, ev.end_cycle); st_tile[2] += dur; ++st_cnt[2]; a_t0 = std::min(a_t0, ev.begin_cycle); a_t1 = std::max(a_t1, ev.end_cycle); a_busy_cyc += dur; a_flops += kFlopG1; }
            else if (k == GmmTraceKind::kGmm2Tile) { t_min = std::min(t_min, ev.begin_cycle); t_max = std::max(t_max, ev.end_cycle); st_tile[3] += dur; ++st_cnt[3]; a_t0 = std::min(a_t0, ev.begin_cycle); a_t1 = std::max(a_t1, ev.end_cycle); a_busy_cyc += dur; a_flops += kFlopG2; }
            else if (k == GmmTraceKind::kMte2Prolog && ev.expert < 4u) st_k0[ev.expert] += dur;
            else if (k == GmmTraceKind::kMte2Span && ev.expert < 4u) st_mte2[ev.expert] += dur;
            else if (k == GmmTraceKind::kMte1Span && ev.expert < 4u) st_mte1[ev.expert] += dur;
            else if (k == GmmTraceKind::kCubeSpan && ev.expert < 4u) st_cube[ev.expert] += dur;
        }
        if (a_flops > 0.0 && a_t1 > a_t0 && a_busy_cyc > 0u) {
            const double sp = (a_t1 - a_t0) / kCycPerUs;
            const double bs = a_busy_cyc / kCycPerUs;
            const double gp = sp - bs;
            ++active_aics;
            total_flops += a_flops;
            aic_span_sum += sp; aic_span_min = std::min(aic_span_min, sp); aic_span_max = std::max(aic_span_max, sp);
            aic_busy_sum += bs; aic_busy_min = std::min(aic_busy_min, bs); aic_busy_max = std::max(aic_busy_max, bs);
            aic_gap_sum += gp;  aic_gap_min  = std::min(aic_gap_min, gp);  aic_gap_max  = std::max(aic_gap_max, gp);
            sum_aic_span_tflops += (a_flops / sp) * 1000.0;
            sum_aic_busy_tflops += (a_flops / bs) * 1000.0;
        }
    }
    const double span = (t_max > t_min) ? (t_max - t_min) / kCycPerUs : 0.0;
    const double g1_cnt = st_cnt[0] + st_cnt[2];
    const double g2_cnt = st_cnt[1] + st_cnt[3];
    const double g1_tile = (st_tile[0] + st_tile[2]) / kCycPerUs;
    const double g2_tile = (st_tile[1] + st_tile[3]) / kCycPerUs;
    const double g1_k0   = (st_k0[0] + st_k0[2]) / kCycPerUs;
    const double g2_k0   = (st_k0[1] + st_k0[3]) / kCycPerUs;
    const double g1_m2   = (st_mte2[0] + st_mte2[2]) / kCycPerUs;
    const double g2_m2   = (st_mte2[1] + st_mte2[3]) / kCycPerUs;
    const double g1_cb   = (st_cube[0] + st_cube[2]) / kCycPerUs;
    const double g2_cb   = (st_cube[1] + st_cube[3]) / kCycPerUs;

    std::printf("\n[%s]\n", name);
    std::printf("  ACL untraced: mean=%6.2f us | p50=%6.2f us | global_span=%6.2f us | 32-AIC busy=%6.2f us (ovf=%u)\n",
                wall_mean, wall_p50, span, (g1_tile + g2_tile) / 32.0, ovf);
    if (active_aics > 0u) {
        std::printf("  Per-AIC (%u cores, total=%.2f GFLOPs): span mean=%.2f [%.2f..%.2f] us | busy mean=%.2f [%.2f..%.2f] us | gap mean=%.2f [%.2f..%.2f] us\n",
                    active_aics, total_flops,
                    aic_span_sum / active_aics, aic_span_min, aic_span_max,
                    aic_busy_sum / active_aics, aic_busy_min, aic_busy_max,
                    aic_gap_sum  / active_aics, aic_gap_min,  aic_gap_max);
        std::printf("  TFLOPS: sum(F_i/span_i)=%.2f | sum(F_i/busy_i)=%.2f | global(F/span)=%.2f | global(F/ACL)=%.2f\n",
                    sum_aic_span_tflops, sum_aic_busy_tflops,
                    (span > 0.0) ? (total_flops / span * 1000.0) : 0.0,
                    (wall_mean > 0.0) ? (total_flops / wall_mean * 1000.0) : 0.0);
    }
    if (g1_cnt > 0) {
        const double t_avg = g1_tile / g1_cnt, k0 = g1_k0 / g1_cnt, m2 = g1_m2 / g1_cnt, cb = g1_cb / g1_cnt;
        const double ep = std::max(0.0, t_avg - std::max(m2, k0 + cb));
        std::printf("  GMM1 (%3.0f tiles): per-tile=%5.2f (K0=%4.2f MTE2=%5.2f Cube=%5.2f epilog=%4.2f) | 32-AIC total=%6.2f us\n",
                    g1_cnt, t_avg, k0, m2, cb, ep, g1_tile / 32.0);
    }
    if (g2_cnt > 0) {
        const double t_avg = g2_tile / g2_cnt, k0 = g2_k0 / g2_cnt, m2 = g2_m2 / g2_cnt, cb = g2_cb / g2_cnt;
        const double ep = std::max(0.0, t_avg - std::max(m2, k0 + cb));
        std::printf("  GMM2 (%3.0f tiles): per-tile=%5.2f (K0=%4.2f MTE2=%5.2f Cube=%5.2f epilog=%4.2f) | 32-AIC total=%6.2f us\n",
                    g2_cnt, t_avg, k0, m2, cb, ep, g2_tile / 32.0);
    }
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <gmm_l2_roofline.o> <device_id>\n", argv[0]);
        return 2;
    }
    ACL_CHECK(aclInit(nullptr));
    ACL_CHECK(aclrtSetDevice(std::atoi(argv[2])));
    aclrtStream stream = nullptr;
    ACL_CHECK(aclrtCreateStream(&stream));

    aclrtBinHandle bin = nullptr;
    aclrtFuncHandle fn = nullptr;
    ACL_CHECK(aclrtBinaryLoadFromFile(argv[1], nullptr, &bin));
    ACL_CHECK(aclrtBinaryGetFunction(bin, "megamoe_gmm_l2_roofline", &fn));

    const uint32_t L = 6u, F = 1u, T = 1024u, P = 6u, H = 5120u, I = 2304u;
    const uint32_t B = 58u;
    ShapeConfig sh{};
    sh.num_ranks = 1u; sh.rank = 0u; sh.num_experts = L; sh.num_shared_experts = F;
    sh.num_tokens = T; sh.num_max_tokens_per_rank = T; sh.num_topk = P;
    sh.hidden = H; sh.intermediate_hidden = I; sh.num_block_slots = B;

    PoolPrivateSizes priv{};
    priv.g_private_bytes = gmm_private_bytes(B, L);
    RegionTable rt{};
    CHECK(build_region_table(sh, priv, rt));

    void *d_ws = nullptr, *d_x = nullptr, *d_xsf = nullptr;
    void *d_wsf1 = nullptr, *d_wsf2 = nullptr;
    void *d_sw1 = nullptr, *d_swsf1 = nullptr, *d_sw2 = nullptr, *d_swsf2 = nullptr;
    void *d_tasks = nullptr, *d_trace = nullptr, *d_flush = nullptr;

    const size_t x_bytes = size_t{T} * H;
    const size_t xsf_bytes = size_t{T} * (H / 64u) * 2u;
    const size_t wsf1_bytes = size_t{L} * sh.a_routed() * (H / 64u) * kBlockN * 2u;
    const size_t wsf2_bytes = size_t{L} * sh.num_z_slices() * (I / 64u) * kBlockN * 2u;
    const size_t sw1_bytes = size_t{F} * 2u * I * H;
    const size_t swsf1_bytes = size_t{sh.a_shared()} * (H / 64u) * kBlockN * 2u;
    const size_t sw2_bytes = size_t{F} * I * H;
    const size_t swsf2_bytes = size_t{sh.num_z_slices()} * (F * I / 64u) * kBlockN * 2u;
    const size_t flush_bytes = 256ull * 1024ull * 1024ull;

    ACL_CHECK(aclrtMalloc(&d_ws, static_cast<size_t>(rt.total_bytes), ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&d_x, x_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&d_xsf, xsf_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&d_wsf1, wsf1_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&d_wsf2, wsf2_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&d_sw1, sw1_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&d_swsf1, swsf1_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&d_sw2, sw2_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&d_swsf2, swsf2_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&d_tasks, 2048u * sizeof(GmmTask), ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&d_trace, sizeof(GmmTraceBuffer), ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&d_flush, flush_bytes, ACL_MEM_MALLOC_HUGE_FIRST));

    ACL_CHECK(aclrtMemsetAsync(d_ws, static_cast<size_t>(rt.total_bytes), 0x38, static_cast<size_t>(rt.total_bytes), stream));
    // Pre-mark all ActReady signals = 1 (matching task.gen = 1) so GMM2 runs without aborting/waiting.
    {
        std::vector<uint32_t> ones(static_cast<size_t>(rt.act_ready.bytes / sizeof(uint32_t)), 1u);
        ACL_CHECK(aclrtMemcpyAsync(static_cast<uint8_t*>(d_ws) + rt.act_ready.offset,
                                   ones.size() * sizeof(uint32_t), ones.data(),
                                   ones.size() * sizeof(uint32_t), ACL_MEMCPY_HOST_TO_DEVICE, stream));
    }
    ACL_CHECK(aclrtMemsetAsync(d_x, x_bytes, 0x38, x_bytes, stream));
    ACL_CHECK(aclrtMemsetAsync(d_xsf, xsf_bytes, 0x7f, xsf_bytes, stream));
    ACL_CHECK(aclrtMemsetAsync(d_wsf1, wsf1_bytes, 0x7f, wsf1_bytes, stream));
    ACL_CHECK(aclrtMemsetAsync(d_wsf2, wsf2_bytes, 0x7f, wsf2_bytes, stream));
    ACL_CHECK(aclrtMemsetAsync(d_sw1, sw1_bytes, 0x38, sw1_bytes, stream));
    ACL_CHECK(aclrtMemsetAsync(d_swsf1, swsf1_bytes, 0x7f, swsf1_bytes, stream));
    ACL_CHECK(aclrtMemsetAsync(d_sw2, sw2_bytes, 0x38, sw2_bytes, stream));
    ACL_CHECK(aclrtMemsetAsync(d_swsf2, swsf2_bytes, 0x7f, swsf2_bytes, stream));
    ACL_CHECK(aclrtSynchronizeStream(stream));

    RunConfig cfg{};
    cfg.protocol_version = kProtocolVersion;
    cfg.epoch = 1u;
    cfg.shape = sh;
    cfg.regions = rt;
    cfg.workspace_base = reinterpret_cast<uint64_t>(d_ws);
    cfg.workspace_bytes = rt.total_bytes;
    cfg.input_x = reinterpret_cast<uint64_t>(d_x);
    cfg.input_x_sf = reinterpret_cast<uint64_t>(d_xsf);
    cfg.wsf_l1 = reinterpret_cast<uint64_t>(d_wsf1);
    cfg.wsf_l2 = reinterpret_cast<uint64_t>(d_wsf2);
    cfg.shared_w1 = reinterpret_cast<uint64_t>(d_sw1);
    cfg.shared_wsf1 = reinterpret_cast<uint64_t>(d_swsf1);
    cfg.shared_w2 = reinterpret_cast<uint64_t>(d_sw2);
    cfg.shared_wsf2 = reinterpret_cast<uint64_t>(d_swsf2);
    cfg.gmm_deferred_fix_publish = 1u;
    cfg.gmm_dynamic_l2_evict = 0u;
    cfg.gmm_trace_buf = reinterpret_cast<uint64_t>(d_trace);

    auto make_task = [](uint32_t kind, uint32_t layer, uint32_t expert, uint32_t slot, uint32_t n_tile, uint32_t first = 0u) {
        GmmTask t{};
        t.kind = kind;
        t.layer = layer;
        t.expert = expert;
        t.slot = slot;
        t.gen = 1u;
        t.n_tile = n_tile;
        t.valid = 128u;
        t.first = first;
        t.flags = 0u;
        return t;
    };

    // Build task lists for all cases (every full case = exact 56 blocks = 504 GMM1 + 560 GMM2 = 1064 tiles)
    auto build_all_l2 = [&](uint32_t slot_mod, bool include_g1, bool include_g2) {
        std::vector<GmmTask> v;
        if (include_g1) {
            for (uint32_t b = 0u; b < 56u; ++b)
                for (uint32_t n = 0u; n < 9u; ++n)
                    v.push_back(make_task(static_cast<uint32_t>(BlockKind::kRouted), 1u, 0u, b % slot_mod, n));
        }
        if (include_g2) {
            for (uint32_t b = 0u; b < 56u; ++b)
                for (uint32_t n = 0u; n < 10u; ++n)
                    v.push_back(make_task(static_cast<uint32_t>(BlockKind::kRouted), 2u, 0u, b % slot_mod, n));
        }
        return v;
    };

    auto build_full_7exp_seq = [&]() {
        // Real 7 experts (SE + e0..e5), 8 blocks each = 56 blocks, expert-by-expert GMM1 then GMM2
        std::vector<GmmTask> v;
        // SE (8 blocks)
        for (uint32_t b = 0u; b < 8u; ++b)
            for (uint32_t n = 0u; n < 9u; ++n)
                v.push_back(make_task(static_cast<uint32_t>(BlockKind::kShared), 1u, 0u, b, n, b * 128u));
        for (uint32_t b = 0u; b < 8u; ++b)
            for (uint32_t n = 0u; n < 10u; ++n)
                v.push_back(make_task(static_cast<uint32_t>(BlockKind::kShared), 2u, 0u, b, n, b * 128u));
        // e0..e5 (8 blocks each)
        for (uint32_t e = 0u; e < 6u; ++e) {
            for (uint32_t k = 0u; k < 8u; ++k) {
                uint32_t slot = 8u + e * 8u + k;
                for (uint32_t n = 0u; n < 9u; ++n)
                    v.push_back(make_task(static_cast<uint32_t>(BlockKind::kRouted), 1u, e, slot, n));
            }
            for (uint32_t k = 0u; k < 8u; ++k) {
                uint32_t slot = 8u + e * 8u + k;
                for (uint32_t n = 0u; n < 10u; ++n)
                    v.push_back(make_task(static_cast<uint32_t>(BlockKind::kRouted), 2u, e, slot, n));
            }
        }
        return v;
    };

    auto build_kexp_l2 = [&](uint32_t num_exp, uint32_t slot_mod, bool interleaved) {
        std::vector<GmmTask> v;
        for (uint32_t b = 0u; b < 56u; ++b) {
            uint32_t e = interleaved ? (b % num_exp) : ((b * num_exp) / 56u);
            for (uint32_t n = 0u; n < 9u; ++n)
                v.push_back(make_task(static_cast<uint32_t>(BlockKind::kRouted), 1u, e, b % slot_mod, n));
        }
        for (uint32_t b = 0u; b < 56u; ++b) {
            uint32_t e = interleaved ? (b % num_exp) : ((b * num_exp) / 56u);
            for (uint32_t n = 0u; n < 10u; ++n)
                v.push_back(make_task(static_cast<uint32_t>(BlockKind::kRouted), 2u, e, b % slot_mod, n));
        }
        return v;
    };

    struct BenchCase { const char* name; std::vector<GmmTask> tasks; bool cold_l2; uint32_t dyn_evict; };
    std::vector<BenchCase> cases;
    cases.push_back({"1. 1-exp + 2-slot (~42MiB, Hot-L2 baseline)", build_kexp_l2(1u, 2u, true), false, 0u});
    cases.push_back({"2a. 2-exp interleaved (e=b%2) + 2-slot (~77MiB, Hot-L2)", build_kexp_l2(2u, 2u, true), false, 0u});
    cases.push_back({"2b. 2-exp sequential (e0->e1) + 2-slot (~77MiB, Hot-L2)", build_kexp_l2(2u, 2u, false), false, 0u});
    cases.push_back({"2c. 2-exp interleaved (e=b%2) + 4-slot (~83MiB, Hot-L2)", build_kexp_l2(2u, 4u, true), false, 0u});
    cases.push_back({"3. 3-exp interleaved (e=b%3) + 2-slot (~112MiB, Hot-L2)", build_kexp_l2(3u, 2u, true), false, 0u});

    aclrtEvent ev0 = nullptr, ev1 = nullptr;
    ACL_CHECK(aclrtCreateEvent(&ev0));
    ACL_CHECK(aclrtCreateEvent(&ev1));
    std::vector<GmmTraceBuffer> h_tb(1);

    for (const auto& bc : cases) {
        cfg.gmm_dynamic_l2_evict = bc.dyn_evict;
        ACL_CHECK(aclrtMemcpyAsync(d_tasks, bc.tasks.size() * sizeof(GmmTask),
                                   bc.tasks.data(), bc.tasks.size() * sizeof(GmmTask),
                                   ACL_MEMCPY_HOST_TO_DEVICE, stream));
        ACL_CHECK(aclrtSynchronizeStream(stream));

        GmmRooflineArgs args{};
        args.cfg = cfg;
        args.tasks_ptr = reinterpret_cast<uint64_t>(d_tasks);
        args.num_tasks = static_cast<uint32_t>(bc.tasks.size());
        args.use_trace = 0u;

        std::vector<double> times;
        constexpr int kWarm = 5, kIters = 15;
        for (int it = -kWarm; it < kIters; ++it) {
            if (bc.cold_l2) ACL_CHECK(aclrtMemsetAsync(d_flush, flush_bytes, (it & 0xff), flush_bytes, stream));
            ACL_CHECK(aclrtRecordEvent(ev0, stream));
            launch(fn, args, stream);
            ACL_CHECK(aclrtRecordEvent(ev1, stream));
            ACL_CHECK(aclrtSynchronizeEvent(ev1));
            float ms = 0.0f;
            ACL_CHECK(aclrtEventElapsedTime(&ms, ev0, ev1));
            if (it >= 0) times.push_back(ms * 1000.0);
        }
        std::sort(times.begin(), times.end());
        double mean = std::accumulate(times.begin(), times.end(), 0.0) / times.size();
        double p50 = times[times.size() / 2];

        // 1 traced round
        args.use_trace = 1u;
        args.cfg.gmm_trace_enabled = 1u;
        ACL_CHECK(aclrtMemsetAsync(d_trace, sizeof(GmmTraceBuffer), 0, sizeof(GmmTraceBuffer), stream));
        if (bc.cold_l2) ACL_CHECK(aclrtMemsetAsync(d_flush, flush_bytes, 0x5a, flush_bytes, stream));
        launch(fn, args, stream);
        ACL_CHECK(aclrtSynchronizeStream(stream));
        ACL_CHECK(aclrtMemcpy(h_tb.data(), sizeof(GmmTraceBuffer), d_trace, sizeof(GmmTraceBuffer), ACL_MEMCPY_DEVICE_TO_HOST));
        print_trace_summary(h_tb[0], bc.name, mean, p50);
    }

    ACL_CHECK(aclrtDestroyEvent(ev0));
    ACL_CHECK(aclrtDestroyEvent(ev1));
    ACL_CHECK(aclrtBinaryUnLoad(bin));
    ACL_CHECK(aclrtDestroyStream(stream));
    ACL_CHECK(aclrtResetDevice(std::atoi(argv[2])));
    ACL_CHECK(aclFinalize());
    return 0;
}
