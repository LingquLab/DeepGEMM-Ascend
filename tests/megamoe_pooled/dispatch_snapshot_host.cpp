// Copyright (c) 2026, DeepGEMM Ascend contributors.
// Ascend A5 single-card standalone verification & cold/hot L2 timing harness for
// MegaMoE v2 Dispatch pool (dispatch_snapshot.asc).
// Build on Ascend A5 host with CANN toolkit:
//   bisheng -O2 --npu-arch=dav-3510 --cce-aicore-only -std=c++20 -Ideep_gemm/include \
//     -I"${ASCEND_HOME_PATH}/aarch64-linux/asc/include/adv_api" \
//     -c tests/megamoe_pooled/dispatch_snapshot.asc -o /tmp/dispatch_snapshot.rel.o
//   ld.lld -m aicorelinux -Ttext 0 --no-mmap-output-file \
//     /tmp/dispatch_snapshot.rel.o -o /tmp/dispatch_snapshot.o
//   g++ -std=c++20 -O2 -Ideep_gemm/include -I"${ASCEND_HOME_PATH}/include" \
//     tests/megamoe_pooled/dispatch_snapshot_host.cpp \
//     -L"${ASCEND_HOME_PATH}/lib64" -lascendcl -o /tmp/dispatch_snapshot_host

#include <acl/acl.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <deep_gemm/megamoe_pooled/common.hpp>
#include <deep_gemm/megamoe_pooled/dispatch/config.hpp>

using namespace deep_gemm::megamoe_pooled;
using namespace deep_gemm::megamoe_pooled::dispatch;

#define ACL_CHECK(call)                                                                     \
    do {                                                                                    \
        const aclError err__ = (call);                                                      \
        if (err__ != ACL_SUCCESS) {                                                         \
            std::fprintf(stderr, "ACL error %d at %s:%d: %s\n", static_cast<int>(err__),    \
                         __FILE__, __LINE__, #call);                                        \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (0)

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr,
                     "Usage: %s <dispatch_snapshot.o> [device_id=0] [N_D=8] [T=256] [P=6] [E=6] [F=1] [warmup=5] [iters=20] [trace_prefix]\n",
                     argv[0]);
        return 1;
    }

    const char* bin_path = argv[1];
    const int device_id = argc > 2 ? std::atoi(argv[2]) : 0;
    const uint32_t N_D = argc > 3 ? static_cast<uint32_t>(std::atoi(argv[3])) : 8u;
    const uint32_t T = argc > 4 ? static_cast<uint32_t>(std::atoi(argv[4])) : 256u;
    const uint32_t P = argc > 5 ? static_cast<uint32_t>(std::atoi(argv[5])) : 6u;
    const uint32_t E = argc > 6 ? static_cast<uint32_t>(std::atoi(argv[6])) : 6u;
    const uint32_t F = argc > 7 ? static_cast<uint32_t>(std::atoi(argv[7])) : 1u;
    const uint32_t warmup = argc > 8 ? static_cast<uint32_t>(std::atoi(argv[8])) : 5u;
    const uint32_t iters = argc > 9 ? static_cast<uint32_t>(std::atoi(argv[9])) : 20u;
    const char* trace_prefix = argc > 10 ? argv[10] : nullptr;

    const uint32_t H = 5120u;
    const uint32_t I = 2304u;
    const uint32_t Tmax = T > 0u ? T : 1u;
    // Large B for single-card standalone benchmark without C pool returning Free[s]
    const uint32_t B = E * ceil_div_u32(T * P, kBlockM) + (F > 0u ? ceil_div_u32(T, kBlockM) : 0u) + E + 4u;

    ACL_CHECK(aclInit(nullptr));
    ACL_CHECK(aclrtSetDevice(device_id));
    aclrtStream stream = nullptr;
    ACL_CHECK(aclrtCreateStream(&stream));

    aclrtBinHandle bin_handle = nullptr;
    aclrtFuncHandle func_handle = nullptr;
    ACL_CHECK(aclrtBinaryLoadFromFile(bin_path, nullptr, &bin_handle));
    ACL_CHECK(aclrtBinaryGetFunction(bin_handle, "dispatch_snapshot_kernel", &func_handle));

    RunConfig run{};
    run.protocol_version = kProtocolVersion;
    run.epoch = 7u;
    run.shape.num_ranks = 1u;
    run.shape.rank = 0u;
    run.shape.num_experts = E;
    run.shape.num_shared_experts = F;
    run.shape.num_tokens = T;
    run.shape.num_max_tokens_per_rank = Tmax;
    run.shape.num_topk = P;
    run.shape.hidden = H;
    run.shape.intermediate_hidden = I;
    run.shape.num_block_slots = B;
    run.pool_map = make_pool_map(1u, N_D, 1u, 1u, 1u);

    PoolPrivateSizes priv = recommended_dispatch_private_sizes(run.shape, false);
    if (!build_region_table(run.shape, priv, run.regions)) {
        std::fprintf(stderr, "Failed to build RegionTable\n");
        return 1;
    }

    const size_t x_bytes = static_cast<size_t>(Tmax) * H;
    const size_t sf_bytes = static_cast<size_t>(Tmax) * static_cast<size_t>(sf1_row_bytes(H));
    const size_t idx_bytes = static_cast<size_t>(Tmax) * P * sizeof(int64_t);
    const size_t w_bytes = static_cast<size_t>(Tmax) * P * sizeof(float);

    void *d_ws = nullptr, *d_x = nullptr, *d_sf = nullptr, *d_idx = nullptr, *d_w = nullptr, *d_run = nullptr;
    ACL_CHECK(aclrtMalloc(&d_ws, static_cast<size_t>(run.regions.total_bytes), ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&d_x, x_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&d_sf, sf_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&d_idx, idx_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&d_w, w_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&d_run, sizeof(RunConfig), ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMemset(d_ws, static_cast<size_t>(run.regions.total_bytes), 0,
                          static_cast<size_t>(run.regions.total_bytes)));

    std::vector<uint8_t> h_x(x_bytes);
    std::vector<int16_t> h_sf(sf_bytes / sizeof(int16_t));
    std::vector<int64_t> h_idx(static_cast<size_t>(Tmax) * P, -1);
    std::vector<float> h_w(static_cast<size_t>(Tmax) * P, 0.0f);
    for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = static_cast<uint8_t>((i * 13u + 7u) & 0xffu);
    for (size_t i = 0; i < h_sf.size(); ++i) h_sf[i] = static_cast<int16_t>(0x7f7f);
    for (uint32_t t = 0u; t < T; ++t) {
        for (uint32_t p = 0u; p < P; ++p) {
            h_idx[static_cast<size_t>(t) * P + p] = static_cast<int64_t>((t + p) % E);
            h_w[static_cast<size_t>(t) * P + p] = 1.0f / static_cast<float>(P);
        }
    }
    ACL_CHECK(aclrtMemcpy(d_x, x_bytes, h_x.data(), x_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(d_sf, sf_bytes, h_sf.data(), sf_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(d_idx, idx_bytes, h_idx.data(), idx_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(d_w, w_bytes, h_w.data(), w_bytes, ACL_MEMCPY_HOST_TO_DEVICE));

    run.workspace_base = reinterpret_cast<uint64_t>(d_ws);
    run.workspace_bytes = run.regions.total_bytes;
    run.input_x = reinterpret_cast<uint64_t>(d_x);
    run.input_x_sf = reinterpret_cast<uint64_t>(d_sf);
    run.topk_idx = reinterpret_cast<uint64_t>(d_idx);
    run.topk_weights = reinterpret_cast<uint64_t>(d_w);
    run.wsf_l1 = 0x1000ull;
    run.wsf_l2 = 0x2000ull;
    if (F > 0u) {
        run.shared_w1 = 0x3000ull;
        run.shared_wsf1 = 0x4000ull;
        run.shared_w2 = 0x5000ull;
        run.shared_wsf2 = 0x6000ull;
    }
    validate_dispatch_config(run, /*require_comm_table=*/false);

    // Launch block_dim = 32 (gives 64 AIVs; PoolMap selects active N_D AIVs)
    const uint32_t block_dim = kMaxAICores;
    auto launch_one = [&](uint32_t ep) {
        run.epoch = ep;
        ACL_CHECK(aclrtMemset(static_cast<uint8_t*>(d_ws) + run.regions.local_signal_zero_begin,
                              static_cast<size_t>(run.regions.local_signal_zero_bytes), 0,
                              static_cast<size_t>(run.regions.local_signal_zero_bytes)));
        ACL_CHECK(aclrtMemcpy(d_run, sizeof(RunConfig), &run, sizeof(RunConfig), ACL_MEMCPY_HOST_TO_DEVICE));
        void* arg = d_run;
        ACL_CHECK(aclrtLaunchKernel(func_handle, block_dim, &arg, sizeof(arg), stream));
        ACL_CHECK(aclrtSynchronizeStream(stream));
    };

    // Correctness check on epoch = 7
    launch_one(7u);
    uint32_t h_d_end = 0u, h_nblocks = 0u, h_route_ready = 0u;
    ACL_CHECK(aclrtMemcpy(&h_d_end, sizeof(uint32_t),
                          static_cast<uint8_t*>(d_ws) + run.regions.d_end.offset,
                          sizeof(uint32_t), ACL_MEMCPY_DEVICE_TO_HOST));
    ACL_CHECK(aclrtMemcpy(&h_nblocks, sizeof(uint32_t),
                          static_cast<uint8_t*>(d_ws) + run.regions.nblocks.offset,
                          sizeof(uint32_t), ACL_MEMCPY_DEVICE_TO_HOST));
    ACL_CHECK(aclrtMemcpy(&h_route_ready, sizeof(uint32_t),
                          static_cast<uint8_t*>(d_ws) + run.regions.route_ready.offset,
                          sizeof(uint32_t), ACL_MEMCPY_DEVICE_TO_HOST));
    std::printf("[VERIFY] R=1 N_D=%u T=%u P=%u E=%u F=%u B=%u -> RouteReady=%u DEnd=%u nblocks=%u\n",
                N_D, T, P, E, F, B, h_route_ready, h_d_end, h_nblocks);
    if (h_route_ready != 7u || h_d_end != 7u) {
        std::fprintf(stderr, "FAIL: RouteReady=%u DEnd=%u (expected 7)\n", h_route_ready, h_d_end);
        return 1;
    }

    // Warmup + timed hot-L2 rounds (host-side synchronized wall time per kernel launch)
    uint32_t ep = 100u;
    for (uint32_t w = 0u; w < warmup; ++w) launch_one(ep++);

    std::vector<double> us_list;
    us_list.reserve(iters);
    for (uint32_t it = 0u; it < iters; ++it) {
        run.epoch = ep++;
        ACL_CHECK(aclrtMemset(static_cast<uint8_t*>(d_ws) + run.regions.local_signal_zero_begin,
                              static_cast<size_t>(run.regions.local_signal_zero_bytes), 0,
                              static_cast<size_t>(run.regions.local_signal_zero_bytes)));
        ACL_CHECK(aclrtMemcpy(d_run, sizeof(RunConfig), &run, sizeof(RunConfig), ACL_MEMCPY_HOST_TO_DEVICE));
        void* arg = d_run;
        const auto t0 = std::chrono::steady_clock::now();
        ACL_CHECK(aclrtLaunchKernel(func_handle, block_dim, &arg, sizeof(arg), stream));
        ACL_CHECK(aclrtSynchronizeStream(stream));
        const auto t1 = std::chrono::steady_clock::now();
        us_list.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    std::sort(us_list.begin(), us_list.end());
    double sum = 0.0;
    for (double v : us_list) sum += v;
    std::printf("[BENCH-HOT] N_D=%u T=%u P=%u E=%u F=%u warmup=%u iters=%u mean=%.2f us p50=%.2f us p95=%.2f us\n",
                N_D, T, P, E, F, warmup, iters, sum / iters, us_list[iters / 2],
                us_list[static_cast<size_t>(iters * 0.95)]);

    // Optional separate traced run (strictly outside timed benchmark, per megamoe-clock-align.md)
    if (trace_prefix != nullptr) {
        aclrtFuncHandle traced_func = nullptr;
        ACL_CHECK(aclrtBinaryGetFunction(bin_handle, "dispatch_snapshot_traced_kernel", &traced_func));
        const uint32_t lane_cap = kDefaultTraceLaneCapacity;
        const size_t tbytes = static_cast<size_t>(trace_buffer_bytes(N_D, lane_cap));
        void* d_trace = nullptr;
        ACL_CHECK(aclrtMalloc(&d_trace, tbytes, ACL_MEM_MALLOC_HUGE_FIRST));
        ACL_CHECK(aclrtMemset(d_trace, tbytes, 0, tbytes));

        run.epoch = ep++;
        ACL_CHECK(aclrtMemset(static_cast<uint8_t*>(d_ws) + run.regions.local_signal_zero_begin,
                              static_cast<size_t>(run.regions.local_signal_zero_bytes), 0,
                              static_cast<size_t>(run.regions.local_signal_zero_bytes)));
        ACL_CHECK(aclrtMemcpy(d_run, sizeof(RunConfig), &run, sizeof(RunConfig), ACL_MEMCPY_HOST_TO_DEVICE));
        struct TracedArgs {
            void* run_ptr;
            void* trace_buf;
            uint32_t cap;
        } targs{d_run, d_trace, lane_cap};
        ACL_CHECK(aclrtLaunchKernel(traced_func, block_dim, &targs, sizeof(targs), stream));
        ACL_CHECK(aclrtSynchronizeStream(stream));

        std::vector<uint64_t> h_trace(tbytes / sizeof(uint64_t), 0u);
        ACL_CHECK(aclrtMemcpy(h_trace.data(), tbytes, d_trace, tbytes, ACL_MEMCPY_DEVICE_TO_HOST));
        const auto tsum = summarize_dispatch_trace(h_trace.data(), N_D, lane_cap);
        print_dispatch_trace_summary(tsum);

        std::string bin_out = std::string(trace_prefix) + ".bin";
        if (FILE* fp = std::fopen(bin_out.c_str(), "wb")) {
            std::fwrite(h_trace.data(), 1, tbytes, fp);
            std::fclose(fp);
        }
        std::string json_out = std::string(trace_prefix) + ".chrome.json";
        export_dispatch_chrome_trace_json(h_trace.data(), N_D, lane_cap, json_out.c_str());
        ACL_CHECK(aclrtFree(d_trace));
    }

    ACL_CHECK(aclrtFree(d_run));
    ACL_CHECK(aclrtFree(d_w));
    ACL_CHECK(aclrtFree(d_idx));
    ACL_CHECK(aclrtFree(d_sf));
    ACL_CHECK(aclrtFree(d_x));
    ACL_CHECK(aclrtFree(d_ws));
    ACL_CHECK(aclrtDestroyStream(stream));
    ACL_CHECK(aclrtResetDevice(device_id));
    ACL_CHECK(aclFinalize());
    return 0;
}
