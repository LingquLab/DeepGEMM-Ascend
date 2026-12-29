// Host runner for 32-AIC (2-exp + 2-slot L2-resident) vs 16 dual-domain AIVs (L2-bypass GM traffic).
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

struct alignas(64) AivInterfereArgs {
    RunConfig cfg;
    uint64_t tasks_ptr;
    uint64_t aiv_src_ptr;
    uint64_t aiv_dst_ptr;
    uint64_t ctrl_ptr;
    uint32_t num_tasks;
    uint32_t use_trace;
    uint32_t aiv_mode;
    uint32_t reserved0;
};

static void launch(aclrtFuncHandle fn, const AivInterfereArgs& args, aclrtStream stream) {
    AivInterfereArgs a = args;
    ACL_CHECK(aclrtLaunchKernelWithHostArgs(fn, kMaxAICores, stream, nullptr, &a, sizeof(a), nullptr, 0u));
}

static void print_summary(const GmmTraceBuffer& tb, const char* name, double wall_mean, double wall_p50,
                          uint32_t aiv_mode, uint64_t total_aiv_chunks) {
    constexpr double kCycPerUs = 1000.0;
    constexpr double kFlopG1 = 2.0 * 128.0 * 512.0 * 5120.0 / 1e9;
    constexpr double kFlopG2 = 2.0 * 128.0 * 512.0 * 2304.0 / 1e9;
    uint64_t t_min = std::numeric_limits<uint64_t>::max(), t_max = 0u;
    uint64_t st_tile[4]{}, st_k0[4]{}, st_mte2[4]{}, st_cube[4]{};
    uint32_t st_cnt[4]{};
    uint32_t ovf = 0u;

    double sum_aic_span_tflops = 0.0, sum_aic_busy_tflops = 0.0;
    double aic_span_sum = 0.0, aic_busy_sum = 0.0, aic_gap_sum = 0.0;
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
            else if (k == GmmTraceKind::kCubeSpan && ev.expert < 4u) st_cube[ev.expert] += dur;
        }
        if (a_flops > 0.0 && a_t1 > a_t0 && a_busy_cyc > 0u) {
            const double sp = (a_t1 - a_t0) / kCycPerUs;
            const double bs = a_busy_cyc / kCycPerUs;
            ++active_aics;
            total_flops += a_flops;
            aic_span_sum += sp;
            aic_busy_sum += bs;
            aic_gap_sum += (sp - bs);
            sum_aic_span_tflops += (a_flops / sp) * 1000.0;
            sum_aic_busy_tflops += (a_flops / bs) * 1000.0;
        }
    }
    const double span = (t_max > t_min) ? (t_max - t_min) / kCycPerUs : 0.0;
    const double g1_cnt = st_cnt[0] + st_cnt[2], g2_cnt = st_cnt[1] + st_cnt[3];
    const double g1_tile = (st_tile[0] + st_tile[2]) / kCycPerUs;
    const double g2_tile = (st_tile[1] + st_tile[3]) / kCycPerUs;
    const double g1_k0   = (st_k0[0] + st_k0[2]) / kCycPerUs;
    const double g2_k0   = (st_k0[1] + st_k0[3]) / kCycPerUs;
    const double g1_m2   = (st_mte2[0] + st_mte2[2]) / kCycPerUs;
    const double g2_m2   = (st_mte2[1] + st_mte2[3]) / kCycPerUs;
    const double g1_cb   = (st_cube[0] + st_cube[2]) / kCycPerUs;
    const double g2_cb   = (st_cube[1] + st_cube[3]) / kCycPerUs;

    const double bytes_per_chunk = (aiv_mode == 3u) ? (2.0 * 65536.0) : 65536.0;
    const double aiv_mib = (total_aiv_chunks * bytes_per_chunk) / (1024.0 * 1024.0);
    const double aiv_gbs = (span > 0.0) ? (total_aiv_chunks * bytes_per_chunk) / (span * 1e3) : 0.0;

    std::printf("\n[%s]\n", name);
    std::printf("  ACL untraced: mean=%6.2f us | p50=%6.2f us | global_span=%6.2f us | ovf=%u\n",
                wall_mean, wall_p50, span, ovf);
    std::printf("  Per-AIC (%u): span_mean=%6.2f us | busy_mean=%6.2f us | gap_mean=%5.2f us\n",
                active_aics, aic_span_sum / active_aics, aic_busy_sum / active_aics, aic_gap_sum / active_aics);
    std::printf("  TFLOPS: global(F/span)=%6.2f | sum(F_i/span_i)=%6.2f (%.2f/core) | sum(F_i/busy_i)=%6.2f (%.2f/core)\n",
                (span > 0.0) ? (total_flops / span * 1000.0) : 0.0,
                sum_aic_span_tflops, sum_aic_span_tflops / 32.0,
                sum_aic_busy_tflops, sum_aic_busy_tflops / 32.0);
    std::printf("  16-AIV HBM bypass traffic: chunks=%llu | total=%.1f MiB | sustained=%.1f GB/s\n",
                static_cast<unsigned long long>(total_aiv_chunks), aiv_mib, aiv_gbs);
    std::printf("  GMM1 (%3.0f): tile=%5.2f (K0=%4.2f MTE2=%5.2f Cube=%5.2f) | GMM2 (%3.0f): tile=%5.2f (K0=%4.2f MTE2=%5.2f Cube=%5.2f)\n",
                g1_cnt, g1_tile / g1_cnt, g1_k0 / g1_cnt, g1_m2 / g1_cnt, g1_cb / g1_cnt,
                g2_cnt, g2_tile / g2_cnt, g2_k0 / g2_cnt, g2_m2 / g2_cnt, g2_cb / g2_cnt);
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <gmm_l2_aiv_interfere.o> <device_id>\n", argv[0]);
        return 2;
    }
    ACL_CHECK(aclInit(nullptr));
    ACL_CHECK(aclrtSetDevice(std::atoi(argv[2])));
    aclrtStream stream = nullptr;
    ACL_CHECK(aclrtCreateStream(&stream));

    aclrtBinHandle bin = nullptr;
    aclrtFuncHandle fn = nullptr;
    ACL_CHECK(aclrtBinaryLoadFromFile(argv[1], nullptr, &bin));
    ACL_CHECK(aclrtBinaryGetFunction(bin, "megamoe_gmm_aiv_interfere", &fn));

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
    void *d_tasks = nullptr, *d_trace = nullptr;
    void *d_aiv_src = nullptr, *d_aiv_dst = nullptr, *d_ctrl = nullptr;

    const size_t x_bytes = size_t{T} * H;
    const size_t xsf_bytes = size_t{T} * (H / 64u) * 2u;
    const size_t wsf1_bytes = size_t{L} * sh.a_routed() * (H / 64u) * kBlockN * 2u;
    const size_t wsf2_bytes = size_t{L} * sh.num_z_slices() * (I / 64u) * kBlockN * 2u;
    const size_t sw1_bytes = size_t{F} * 2u * I * H;
    const size_t swsf1_bytes = size_t{sh.a_shared()} * (H / 64u) * kBlockN * 2u;
    const size_t sw2_bytes = size_t{F} * I * H;
    const size_t swsf2_bytes = size_t{sh.num_z_slices()} * (F * I / 64u) * kBlockN * 2u;
    const size_t aiv_buf_bytes = 256ull * 1024ull * 1024ull;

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
    ACL_CHECK(aclrtMalloc(&d_aiv_src, aiv_buf_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&d_aiv_dst, aiv_buf_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&d_ctrl, 4096u, ACL_MEM_MALLOC_HUGE_FIRST));

    ACL_CHECK(aclrtMemsetAsync(d_ws, static_cast<size_t>(rt.total_bytes), 0x38, static_cast<size_t>(rt.total_bytes), stream));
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
    ACL_CHECK(aclrtMemsetAsync(d_aiv_src, aiv_buf_bytes, 0x55, aiv_buf_bytes, stream));
    ACL_CHECK(aclrtMemsetAsync(d_aiv_dst, aiv_buf_bytes, 0x00, aiv_buf_bytes, stream));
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

    // 2-exp interleaved + 2-slot (~77 MiB L2-resident, exact 56 blocks = 1064 tiles)
    std::vector<GmmTask> tasks;
    auto push_t = [&](uint32_t layer, uint32_t e, uint32_t slot, uint32_t n) {
        GmmTask t{};
        t.kind = static_cast<uint32_t>(BlockKind::kRouted);
        t.layer = layer;
        t.expert = e;
        t.slot = slot;
        t.gen = 1u;
        t.n_tile = n;
        t.valid = 128u;
        tasks.push_back(t);
    };
    for (uint32_t b = 0u; b < 56u; ++b)
        for (uint32_t n = 0u; n < 9u; ++n)
            push_t(1u, b % 2u, b % 2u, n);
    for (uint32_t b = 0u; b < 56u; ++b)
        for (uint32_t n = 0u; n < 10u; ++n)
            push_t(2u, b % 2u, b % 2u, n);

    ACL_CHECK(aclrtMemcpyAsync(d_tasks, tasks.size() * sizeof(GmmTask), tasks.data(),
                               tasks.size() * sizeof(GmmTask), ACL_MEMCPY_HOST_TO_DEVICE, stream));
    ACL_CHECK(aclrtSynchronizeStream(stream));

    struct Case { const char* name; uint32_t mode; };
    const Case cases[] = {
        {"0. 基线：仅 32 AIC（2专家+2包全驻留L2，无AIV干扰）", 0u},
        {"1. 16 AIV 持续读 GM->UB（绕过L2 NOTALLOC_KEEP）", 1u},
        {"2. 16 AIV 持续写 UB->GM（绕过L2 NOTALLOC_CLEAN）", 2u},
        {"3. 16 AIV 持续先读后写 GM->UB->GM（均绕过L2）", 3u},
    };

    aclrtEvent ev0 = nullptr, ev1 = nullptr;
    ACL_CHECK(aclrtCreateEvent(&ev0));
    ACL_CHECK(aclrtCreateEvent(&ev1));
    std::vector<GmmTraceBuffer> h_tb(1);
    uint32_t h_ctrl[32]{};

    for (const auto& c : cases) {
        AivInterfereArgs args{};
        args.cfg = cfg;
        args.tasks_ptr = reinterpret_cast<uint64_t>(d_tasks);
        args.aiv_src_ptr = reinterpret_cast<uint64_t>(d_aiv_src);
        args.aiv_dst_ptr = reinterpret_cast<uint64_t>(d_aiv_dst);
        args.ctrl_ptr = reinterpret_cast<uint64_t>(d_ctrl);
        args.num_tasks = static_cast<uint32_t>(tasks.size());
        args.use_trace = 0u;
        args.aiv_mode = c.mode;

        // Warmup 5 rounds (pre-warms the 2 experts + 2 slots in L2)
        for (int i = 0; i < 5; ++i) {
            ACL_CHECK(aclrtMemsetAsync(d_ctrl, 128u, 0, 128u, stream));
            launch(fn, args, stream);
            ACL_CHECK(aclrtSynchronizeStream(stream));
        }

        // 15 untraced timed rounds
        std::vector<double> us;
        for (int i = 0; i < 15; ++i) {
            ACL_CHECK(aclrtMemsetAsync(d_ctrl, 128u, 0, 128u, stream));
            ACL_CHECK(aclrtSynchronizeStream(stream));
            ACL_CHECK(aclrtRecordEvent(ev0, stream));
            launch(fn, args, stream);
            ACL_CHECK(aclrtRecordEvent(ev1, stream));
            ACL_CHECK(aclrtSynchronizeStream(stream));
            float ms = 0.0f;
            ACL_CHECK(aclrtEventElapsedTime(&ms, ev0, ev1));
            us.push_back(double(ms) * 1000.0);
        }
        std::sort(us.begin(), us.end());
        double wall_mean = std::accumulate(us.begin(), us.end(), 0.0) / us.size();
        double wall_p50 = us[us.size() / 2];

        // 1 traced round for exact per-AIC span/busy + AIV chunk count
        ACL_CHECK(aclrtMemsetAsync(d_ctrl, 128u, 0, 128u, stream));
        ACL_CHECK(aclrtMemsetAsync(d_trace, sizeof(GmmTraceBuffer), 0, sizeof(GmmTraceBuffer), stream));
        ACL_CHECK(aclrtSynchronizeStream(stream));
        args.use_trace = 1u;
        launch(fn, args, stream);
        ACL_CHECK(aclrtSynchronizeStream(stream));
        ACL_CHECK(aclrtMemcpy(h_tb.data(), sizeof(GmmTraceBuffer), d_trace, sizeof(GmmTraceBuffer), ACL_MEMCPY_DEVICE_TO_HOST));
        ACL_CHECK(aclrtMemcpy(h_ctrl, sizeof(h_ctrl), d_ctrl, sizeof(h_ctrl), ACL_MEMCPY_DEVICE_TO_HOST));

        uint64_t total_chunks = 0u;
        for (int w = 0; w < 16; ++w) total_chunks += h_ctrl[2 + w];
        print_summary(h_tb[0], c.name, wall_mean, wall_p50, c.mode, total_chunks);
    }

    aclrtDestroyEvent(ev0);
    aclrtDestroyEvent(ev1);
    aclrtFree(d_ctrl); aclrtFree(d_aiv_dst); aclrtFree(d_aiv_src);
    aclrtFree(d_trace); aclrtFree(d_tasks);
    aclrtFree(d_swsf2); aclrtFree(d_sw2); aclrtFree(d_swsf1); aclrtFree(d_sw1);
    aclrtFree(d_wsf2); aclrtFree(d_wsf1); aclrtFree(d_xsf); aclrtFree(d_x); aclrtFree(d_ws);
    aclrtBinaryUnLoad(bin);
    aclrtDestroyStream(stream);
    aclFinalize();
    return 0;
}
