// Copyright (c) 2026, MegaMoE Single-NPU Memory Contention Microbenchmark Suite.
// Single-card Ascend A5 ACL host runner for Step 0 (a/b/c), 1, 2, 3, 4 (a/b/c/d), 5.
// Outputs clean machine-readable CSV rows so run_suite.py can format Markdown summary tables.

#include <acl/acl.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

#include "bench_common.hpp"

using namespace a5_mem_bench;

#define CHECK_ACL(call)                                                                           \
    do {                                                                                          \
        const auto code__ = (call);                                                               \
        if (code__ != ACL_SUCCESS) {                                                              \
            std::fprintf(stderr, "ACL ERROR %s failed: %d\n", #call, static_cast<int>(code__));   \
            const char* recent__ = aclGetRecentErrMsg();                                          \
            if (recent__) std::fprintf(stderr, "%.2000s\n", recent__);                            \
            std::exit(1);                                                                         \
        }                                                                                         \
    } while (0)

namespace {

const char* probe_name(ProbeKind p) {
    switch (p) {
        case ProbeKind::kNone:               return "None";
        case ProbeKind::kProbeA_HbmRead:     return "ProbeA_HBM_R";
        case ProbeKind::kProbeB_HbmWrite:    return "ProbeB_HBM_W";
        case ProbeKind::kProbeC_L2HotRead:   return "ProbeC_L2_R";
        case ProbeKind::kProbeD_L2WriteEvict:return "ProbeD_L2_WEvict";
        case ProbeKind::kProbeN_NicSim:      return "ProbeN_NIC_Sim";
        case ProbeKind::kProbeW_WeightSim:   return "ProbeW_W1Sim";
        default:                             return "Unknown";
    }
}

const char* store_name(StoreMode m) {
    switch (m) {
        case StoreMode::kWriteThroughShare: return "M0_WTShare";
        case StoreMode::kNormalLastVictim:  return "M1_WB_L2Last";
        case StoreMode::kNotAllocClean:     return "M2_DirectHBM";
        case StoreMode::kNormalFirstVictim: return "M3_WB_L2First";
        default:                            return "Unknown";
    }
}

double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const double idx = p * static_cast<double>(v.size() - 1);
    const size_t lo = static_cast<size_t>(idx);
    const size_t hi = (lo + 1 < v.size()) ? (lo + 1) : lo;
    const double frac = idx - static_cast<double>(lo);
    return v[lo] * (1.0 - frac) + v[hi] * frac;
}

struct TrialStats {
    double dut_p50_us = 0.0;
    double dut_p95_us = 0.0;
    double dut_max_us = 0.0;
    double core_skew_us = 0.0;
    double dut_bw_gbps = 0.0;
    double int_bw_gbps = 0.0;
    double aux_a_p50 = 0.0;
    double aux_b_p50 = 0.0;
    uint64_t dut_bytes_total = 0ull;
};

struct BenchContext {
    aclrtStream stream = nullptr;
    aclrtBinHandle binary = nullptr;
    aclrtFuncHandle fn_bench = nullptr;
    aclrtFuncHandle fn_flush = nullptr;

    void* d_args = nullptr;
    void* d_ctrl = nullptr;
    void* d_aiv_out = nullptr;
    void* d_aic_out = nullptr;
    void* d_dut_src = nullptr;   // 16 MiB (topk_idx / inbox blocks / topk_weights)
    void* d_dut_dst = nullptr;   // 16 MiB (x1_pool / CompactChannelSim)
    void* d_dut_aux = nullptr;   // 4 MiB  (sf1_pool / queue scalars / private poll slots)
    void* d_int_a = nullptr;     // 256 MiB (Probe A & L2 flush)
    void* d_int_b = nullptr;     // 128 MiB (Probe B / Probe D / Step 0b / Step 0c)
    void* d_int_hot = nullptr;   // 32 MiB  (Probe C hot L2 & 32-AIC Pool G 24 MiB W_sh1)

    static constexpr uint64_t kIntBufBytes = 128ull * 1024ull * 1024ull;
    static constexpr uint64_t kFlushBytes = 256ull * 1024ull * 1024ull;
    static constexpr uint64_t kHotL2Bytes = 32ull * 1024ull * 1024ull;

    void init(const char* bin_path, int device_id) {
        CHECK_ACL(aclInit(nullptr));
        CHECK_ACL(aclrtSetDevice(device_id));
        CHECK_ACL(aclrtCreateStream(&stream));
        CHECK_ACL(aclrtBinaryLoadFromFile(bin_path, nullptr, &binary));
        CHECK_ACL(aclrtBinaryGetFunction(binary, "mem_microbench_kernel", &fn_bench));
        CHECK_ACL(aclrtBinaryGetFunction(binary, "l2_flush_kernel", &fn_flush));

        CHECK_ACL(aclrtMalloc(&d_args, sizeof(BenchArgs), ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(&d_ctrl, sizeof(BenchSyncCtrl), ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(&d_aiv_out, kMaxAIVCores * sizeof(WorkerOutSlot), ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(&d_aic_out, kMaxAICores * sizeof(WorkerOutSlot), ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(&d_dut_src, 16ull * 1024ull * 1024ull, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(&d_dut_dst, 16ull * 1024ull * 1024ull, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(&d_dut_aux, 4ull * 1024ull * 1024ull, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(&d_int_a, kFlushBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(&d_int_b, kIntBufBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(&d_int_hot, kHotL2Bytes, ACL_MEM_MALLOC_HUGE_FIRST));

        // Seed topk_idx (valid expert ids 0..383) into d_dut_src
        {
            std::vector<uint64_t> h_topk(4ull * 1024ull * 1024ull / sizeof(uint64_t));
            for (size_t i = 0; i < h_topk.size(); ++i) {
                h_topk[i] = static_cast<uint64_t>((i * 73u + 19u) % 384u);
            }
            CHECK_ACL(aclrtMemcpy(d_dut_src, h_topk.size() * sizeof(uint64_t),
                                  h_topk.data(), h_topk.size() * sizeof(uint64_t),
                                  ACL_MEMCPY_HOST_TO_DEVICE));
        }

        seed_step2_channels();

        // Seed non-zero pattern into d_int_hot (32 MiB)
        {
            std::vector<uint8_t> h_hot(kHotL2Bytes, 0x3cu);
            CHECK_ACL(aclrtMemcpy(d_int_hot, h_hot.size(), h_hot.data(), h_hot.size(),
                                  ACL_MEMCPY_HOST_TO_DEVICE));
        }
    }

    void seed_step2_channels() {
        std::vector<CompactChannelSim> h_ch(32);
        for (uint32_t i = 0; i < 32u; ++i) {
            std::memset(&h_ch[i], 0, sizeof(CompactChannelSim));
            h_ch[i].magic = 0x545843484e4c3031ull;
            h_ch[i].info = 0x100000ull + i * 64ull;
            h_ch[i].qp = i;
            h_ch[i].sq_depth = 512u;
            h_ch[i].cq_depth = 512u;
            h_ch[i].peer_cache = reinterpret_cast<uintptr_t>(d_int_hot) + i * 4096ull;
            h_ch[i].sq_ctx = 0x200000ull + i * 64ull;
            h_ch[i].cq_ctx = 0x300000ull + i * 64ull;
            h_ch[i].sq_buf_addr = 0x400000ull + i * 65536ull;
            h_ch[i].sq_head_addr = reinterpret_cast<uintptr_t>(d_dut_aux) + (i * 3u + 0u) * 64ull;
            h_ch[i].sq_tail_addr = reinterpret_cast<uintptr_t>(d_dut_aux) + (i * 3u + 1u) * 64ull;
            h_ch[i].cq_tail_addr = reinterpret_cast<uintptr_t>(d_dut_aux) + (i * 3u + 2u) * 64ull;
            h_ch[i].local_token_hi = static_cast<uint64_t>(i + 1u) << 32u;
        }
        CHECK_ACL(aclrtMemcpy(d_dut_dst, h_ch.size() * sizeof(CompactChannelSim),
                              h_ch.data(), h_ch.size() * sizeof(CompactChannelSim),
                              ACL_MEMCPY_HOST_TO_DEVICE));

        std::vector<uint32_t> h_q(16u * 6u * 16u, 0u);
        for (uint32_t i = 0; i < 16u * 6u; ++i) h_q[i * 16u] = 42u + i;
        CHECK_ACL(aclrtMemcpy(d_dut_aux, h_q.size() * sizeof(uint32_t),
                              h_q.data(), h_q.size() * sizeof(uint32_t),
                              ACL_MEMCPY_HOST_TO_DEVICE));
    }

    void flush_l2() {
        struct { void* buf; uint64_t bytes; } fargs{d_int_a, kFlushBytes};
        CHECK_ACL(aclrtLaunchKernelWithHostArgs(fn_flush, kMaxAICores, stream, nullptr,
                                                &fargs, sizeof(fargs), nullptr, 0));
        CHECK_ACL(aclrtSynchronizeStream(stream));
    }

    BenchArgs make_base_args(BenchCaseId cid) const {
        BenchArgs a{};
        a.case_id = static_cast<uint32_t>(cid);
        a.sync_ctrl_gm = reinterpret_cast<uintptr_t>(d_ctrl);
        a.aiv_out_gm = reinterpret_cast<uintptr_t>(d_aiv_out);
        a.aic_out_gm = reinterpret_cast<uintptr_t>(d_aic_out);
        a.dut_src_gm = reinterpret_cast<uintptr_t>(d_dut_src);
        a.dut_dst_gm = reinterpret_cast<uintptr_t>(d_dut_dst);
        a.dut_aux_gm = reinterpret_cast<uintptr_t>(d_dut_aux);
        a.int_buf_a_gm = reinterpret_cast<uintptr_t>(d_int_a);
        a.int_buf_b_gm = reinterpret_cast<uintptr_t>(d_int_b);
        a.int_hot_l2_gm = reinterpret_cast<uintptr_t>(d_int_hot);
        a.int_buf_bytes = kIntBufBytes;
        return a;
    }

    TrialStats run_trials(const BenchArgs& base_args, int warmup, int trials, bool dut_is_aic = false) {
        std::vector<WorkerOutSlot> h_aiv(kMaxAIVCores);
        std::vector<WorkerOutSlot> h_aic(kMaxAICores);
        BenchSyncCtrl zero_ctrl{};

        std::vector<double> wall_us;
        std::vector<double> skew_us;
        std::vector<double> int_gbps;
        std::vector<double> aux_a_vec;
        std::vector<double> aux_b_vec;
        uint64_t total_dut_bytes = 0ull;

        const auto cid = static_cast<BenchCaseId>(base_args.case_id);
        const int total_runs = warmup + trials;
        for (int r = 0; r < total_runs; ++r) {
            if (base_args.cold_l2 != 0u) {
                flush_l2();
            }
            CHECK_ACL(aclrtMemcpy(d_ctrl, sizeof(BenchSyncCtrl), &zero_ctrl, sizeof(BenchSyncCtrl),
                                  ACL_MEMCPY_HOST_TO_DEVICE));
            CHECK_ACL(aclrtMemset(d_aiv_out, kMaxAIVCores * sizeof(WorkerOutSlot), 0,
                                  kMaxAIVCores * sizeof(WorkerOutSlot)));
            CHECK_ACL(aclrtMemset(d_aic_out, kMaxAICores * sizeof(WorkerOutSlot), 0,
                                  kMaxAICores * sizeof(WorkerOutSlot)));
            CHECK_ACL(aclrtMemcpy(d_args, sizeof(BenchArgs), &base_args, sizeof(BenchArgs),
                                  ACL_MEMCPY_HOST_TO_DEVICE));

            struct { void* p; } kargs{d_args};
            CHECK_ACL(aclrtLaunchKernelWithHostArgs(fn_bench, kMaxAICores, stream, nullptr,
                                                    &kargs, sizeof(kargs), nullptr, 0));
            CHECK_ACL(aclrtSynchronizeStream(stream));

            if (r < warmup) continue;

            CHECK_ACL(aclrtMemcpy(h_aiv.data(), kMaxAIVCores * sizeof(WorkerOutSlot), d_aiv_out,
                                  kMaxAIVCores * sizeof(WorkerOutSlot), ACL_MEMCPY_DEVICE_TO_HOST));
            CHECK_ACL(aclrtMemcpy(h_aic.data(), kMaxAICores * sizeof(WorkerOutSlot), d_aic_out,
                                  kMaxAICores * sizeof(WorkerOutSlot), ACL_MEMCPY_DEVICE_TO_HOST));

            uint64_t min_start = ~0ull, max_end = 0ull;
            uint64_t min_dur = ~0ull, max_dur = 0ull;
            uint64_t sum_bytes = 0ull;
            uint64_t max_aux_a = 0ull, max_aux_b = 0ull;
            uint64_t sum_aux_b = 0ull;

            const auto& dut_vec = dut_is_aic ? h_aic : h_aiv;
            const uint32_t want_role =
                (cid == BenchCaseId::kStep0a_ProbeCalib) ? 2u : (dut_is_aic ? 3u : 1u);

            for (const auto& s : dut_vec) {
                if (s.role != want_role) continue;
                if (s.t_start > 0ull && s.t_start < min_start) min_start = s.t_start;
                if (s.t_end > max_end) max_end = s.t_end;
                if (s.dur_cycles < min_dur) min_dur = s.dur_cycles;
                if (s.dur_cycles > max_dur) max_dur = s.dur_cycles;
                sum_bytes += s.bytes_moved;
                if (s.aux_cycles_a > max_aux_a) max_aux_a = s.aux_cycles_a;
                if (s.aux_cycles_b > max_aux_b) max_aux_b = s.aux_cycles_b;
                sum_aux_b += s.aux_cycles_b;
            }

            if (cid == BenchCaseId::kStep4c_X1HandoffGmm || cid == BenchCaseId::kStep0c_L2CapReadback) {
                uint64_t prod_max = 0ull;
                for (const auto& s : h_aiv) {
                    if (s.role == 1u && s.dur_cycles > prod_max) prod_max = s.dur_cycles;
                }
                if (max_aux_a == 0ull) max_aux_a = prod_max;
            }

            const double w_us = (max_end > min_start)
                ? static_cast<double>(max_end - min_start) / kCyclesPerUs
                : static_cast<double>(max_dur) / kCyclesPerUs;
            wall_us.push_back(w_us);
            skew_us.push_back((max_dur >= min_dur && min_dur != ~0ull)
                                  ? static_cast<double>(max_dur - min_dur) / kCyclesPerUs
                                  : 0.0);
            total_dut_bytes = sum_bytes;

            // Aggregate interferer BW (both AIV role=2 and AIC role=5) + Poller QPS (role=4)
            double aiv_int_gbps = 0.0;
            double aic_int_gbps = 0.0;
            double poller_mqps = 0.0;
            if (cid != BenchCaseId::kStep0a_ProbeCalib) {
                for (const auto& s : h_aiv) {
                    if (s.role == 2u && s.dur_cycles > 0ull) {
                        const double dur_s = static_cast<double>(s.dur_cycles) / 1e9;
                        aiv_int_gbps += (static_cast<double>(s.bytes_moved) / 1e9) / dur_s;
                    } else if (s.role == 4u && s.dur_cycles > 0ull) {
                        const double dur_us = static_cast<double>(s.dur_cycles) / kCyclesPerUs;
                        poller_mqps += static_cast<double>(s.aux_cycles_a) / dur_us;  // loads / us = M req/s
                    }
                }
                for (const auto& s : h_aic) {
                    if (s.role == 5u && s.dur_cycles > 0ull) {
                        const double dur_s = static_cast<double>(s.dur_cycles) / 1e9;
                        aic_int_gbps += (static_cast<double>(s.bytes_moved) / 1e9) / dur_s;
                    }
                }
            }
            int_gbps.push_back(aiv_int_gbps + aic_int_gbps);

            // Populate AuxA / AuxB per step semantics
            if (cid == BenchCaseId::kStep3a_HelperPoll || cid == BenchCaseId::kStep3b_OwnerProbe) {
                aux_a_vec.push_back(poller_mqps);  // Aggregate Poller M req/s (or M probes/s for 3b)
                aux_b_vec.push_back(w_us / static_cast<double>((base_args.iters >= 1u) ? base_args.iters : 4u));
            } else if (cid == BenchCaseId::kStep4d_X1Composite) {
                aux_a_vec.push_back(aic_int_gbps);  // Live 32-AIC Pool G L2 read GB/s
                aux_b_vec.push_back(poller_mqps);   // Live 10-core Poller M req/s
            } else if (cid == BenchCaseId::kStep5b_AtomicScale) {
                const double total_ops = static_cast<double>(base_args.dut_cores) *
                                         static_cast<double>((base_args.iters >= 1u) ? base_args.iters : 64u);
                aux_a_vec.push_back((total_ops > 0.0) ? (w_us * 1000.0 / total_ops) : 0.0);  // ns / global atomic op
                aux_b_vec.push_back(static_cast<double>(sum_aux_b) / std::max(1.0, total_ops));  // avg CAS retries/op
            } else {
                aux_a_vec.push_back(static_cast<double>(max_aux_a) / kCyclesPerUs);
                aux_b_vec.push_back(static_cast<double>(max_aux_b) / kCyclesPerUs);
            }
        }

        TrialStats ts{};
        ts.dut_p50_us = percentile(wall_us, 0.50);
        ts.dut_p95_us = percentile(wall_us, 0.95);
        ts.dut_max_us = percentile(wall_us, 1.00);
        ts.core_skew_us = percentile(skew_us, 0.50);
        ts.int_bw_gbps = percentile(int_gbps, 0.50);
        ts.aux_a_p50 = percentile(aux_a_vec, 0.50);
        ts.aux_b_p50 = percentile(aux_b_vec, 0.50);
        ts.dut_bytes_total = total_dut_bytes;
        if (ts.dut_p50_us > 0.0) {
            ts.dut_bw_gbps = (static_cast<double>(total_dut_bytes) / 1e9) / (ts.dut_p50_us / 1e6);
        }
        return ts;
    }

    void destroy() {
        aclrtFree(d_args);
        aclrtFree(d_ctrl);
        aclrtFree(d_aiv_out);
        aclrtFree(d_aic_out);
        aclrtFree(d_dut_src);
        aclrtFree(d_dut_dst);
        aclrtFree(d_dut_aux);
        aclrtFree(d_int_a);
        aclrtFree(d_int_b);
        aclrtFree(d_int_hot);
        aclrtBinaryUnLoad(binary);
        aclrtDestroyStream(stream);
        aclFinalize();
    }
};

void print_csv_header() {
    std::printf(
        "step,case_name,dut_cores,dut_mode,cold_l2,int_probe,int_cores,int_bw_gbps,"
        "dut_bytes_total,dut_p50_us,dut_p95_us,dut_max_us,core_skew_us,dut_bw_gbps,"
        "aux_a_us,aux_b_us,delta_vs_base_us,slowdown_pct\n");
}

void print_csv_row(
    const char* step, const std::string& case_name, uint32_t dut_cores, const std::string& dut_mode,
    uint32_t cold_l2, ProbeKind int_probe, uint32_t int_cores, const TrialStats& ts, double base_p50_us
) {
    const double delta = (base_p50_us > 0.0) ? (ts.dut_p50_us - base_p50_us) : 0.0;
    const double slow_pct = (base_p50_us > 0.0) ? (delta / base_p50_us * 100.0) : 0.0;
    std::printf(
        "%s,%s,%u,%s,%u,%s,%u,%.1f,%llu,%.2f,%.2f,%.2f,%.2f,%.1f,%.2f,%.2f,%+.2f,%+.1f\n",
        step, case_name.c_str(), dut_cores, dut_mode.c_str(), cold_l2,
        probe_name(int_probe), int_cores, ts.int_bw_gbps,
        static_cast<unsigned long long>(ts.dut_bytes_total),
        ts.dut_p50_us, ts.dut_p95_us, ts.dut_max_us, ts.core_skew_us, ts.dut_bw_gbps,
        ts.aux_a_p50, ts.aux_b_p50, delta, slow_pct);
    std::fflush(stdout);
}

void run_step0c(BenchContext& ctx, int trials) {
    // 1) Pure HBM floor (contiguous 32-AIC NOTALLOC_DROP read)
    for (uint32_t mib : {16u, 64u}) {
        BenchArgs a = ctx.make_base_args(BenchCaseId::kStep0c_L2CapReadback);
        a.dut_cores = 32u;
        a.sub_mode = 1u;
        a.l2_read_mode = 2u;  // NOTALLOC_DROP (pure HBM read floor)
        a.sweep_bytes = static_cast<uint64_t>(mib) * 1024ull * 1024ull;
        a.cold_l2 = 1u;
        const auto ts = ctx.run_trials(a, 1, trials, true);
        print_csv_row("Step0c", "hbm_clean_floor_" + std::to_string(mib) + "MiB", 32u,
                      "32AIC_DirectHBM", 1u, ProbeKind::kNone, 0u, ts, 0.0);
    }

    // 2) Clean-Read-Only Total L2 Capacity (ZERO dirty lines!):
    //    Pass 1: 32 AIC cold-read S MiB into L2 (NORMAL_LAST_VICTIM) -> Pass 2: 32 AIC timed readback!
    //    Distinguishes "total physical L2 == 64 MiB" vs "total L2 == 128 MiB with 64 MiB dirty watermark"!
    const uint32_t clean_mibs[] = {16u, 32u, 48u, 64u, 72u, 80u, 88u, 96u, 104u, 112u, 120u, 128u};
    for (uint32_t mib : clean_mibs) {
        BenchArgs a = ctx.make_base_args(BenchCaseId::kStep0c_L2CapReadback);
        a.dut_cores = 32u;
        a.sub_mode = 1u;  // clean-read Pass 1 -> Pass 2 (ZERO dirty lines)
        a.l2_read_mode = 0u;  // NORMAL_LAST_VICTIM
        a.sweep_bytes = static_cast<uint64_t>(mib) * 1024ull * 1024ull;
        a.cold_l2 = 1u;
        const auto ts = ctx.run_trials(a, 1, trials, true);
        print_csv_row("Step0c", "clean_read_" + std::to_string(mib) + "MiB", 32u,
                      "32AIC_CleanR->32AIC_R", 1u, ProbeKind::kNone, 0u, ts, 0.0);
    }

    // 3) Dirty-Write Readback reference (16 AIV0 & 32 AIV0 write -> 32 AIC readback)
    const uint32_t dirty_mibs[] = {32u, 64u, 72u, 80u, 96u, 128u};
    for (uint32_t nw : {16u, 32u}) {
        const std::string tag = std::to_string(nw) + "AIV_Sub0->32AIC_R";
        for (uint32_t mib : dirty_mibs) {
            BenchArgs a = ctx.make_base_args(BenchCaseId::kStep0c_L2CapReadback);
            a.dut_cores = 32u;
            a.dut_aux_cores = nw;
            a.sub_mode = 0u;
            a.placement_mode = static_cast<uint32_t>(PlacementMode::kSpreadSub0);
            a.store_mode = static_cast<uint32_t>(StoreMode::kNormalLastVictim);
            a.l2_read_mode = 0u;
            a.sweep_bytes = static_cast<uint64_t>(mib) * 1024ull * 1024ull;
            a.cold_l2 = 1u;
            const auto ts = ctx.run_trials(a, 1, trials, true);
            print_csv_row("Step0c", "dirty_w" + std::to_string(nw) + "_" + std::to_string(mib) + "MiB",
                          32u, tag, 1u, ProbeKind::kNone, 0u, ts, 0.0);
        }
    }
}

void run_step0(BenchContext& ctx, int trials) {
    const ProbeKind probes[] = {
        ProbeKind::kProbeA_HbmRead, ProbeKind::kProbeB_HbmWrite,
        ProbeKind::kProbeC_L2HotRead, ProbeKind::kProbeD_L2WriteEvict,
        ProbeKind::kProbeN_NicSim
    };
    const uint32_t core_counts[] = {2u, 4u, 8u, 16u, 24u, 32u};
    for (uint32_t pm : {static_cast<uint32_t>(PlacementMode::kPacked),
                        static_cast<uint32_t>(PlacementMode::kSpreadSub0)}) {
        const std::string mode_tag = (pm == 0u) ? "64K_2stage" : "64K_SpreadSub0";
        for (auto p : probes) {
            for (uint32_t nc : core_counts) {
                BenchArgs a = ctx.make_base_args(BenchCaseId::kStep0a_ProbeCalib);
                a.placement_mode = pm;
                a.int_probe = static_cast<uint32_t>(p);
                a.int_cores = nc;
                a.iters = 64u;
                a.cold_l2 = (p == ProbeKind::kProbeD_L2WriteEvict) ? 1u : 0u;
                const auto ts = ctx.run_trials(a, 2, trials, false);
                print_csv_row("Step0a", std::string("calib_") + probe_name(p), nc, mode_tag,
                              a.cold_l2, p, nc, ts, 0.0);
            }
        }
    }

    const uint32_t mibs[] = {16u, 24u, 32u, 40u, 48u, 56u, 64u, 80u};
    for (uint32_t pm : {static_cast<uint32_t>(PlacementMode::kPacked),
                        static_cast<uint32_t>(PlacementMode::kSpreadSub0)}) {
        const std::string mode_tag = (pm == 0u) ? "M3_WB_L2First" : "M3_WB_Sub0_16Blk";
        for (uint32_t mib : mibs) {
            BenchArgs a = ctx.make_base_args(BenchCaseId::kStep0b_L2CapSweep);
            a.placement_mode = pm;
            a.dut_cores = 16u;
            a.store_mode = static_cast<uint32_t>(StoreMode::kNormalFirstVictim);
            a.sweep_bytes = static_cast<uint64_t>(mib) * 1024ull * 1024ull;
            a.cold_l2 = 1u;
            const auto ts = ctx.run_trials(a, 1, trials, false);
            print_csv_row("Step0b", "l2_cap_" + std::to_string(mib) + "MiB", 16u, mode_tag,
                          1u, ProbeKind::kNone, 0u, ts, 0.0);
        }
    }

    run_step0c(ctx, trials);
}

void run_step1(BenchContext& ctx, int trials) {
    const uint32_t n_list[] = {1u, 2u, 4u, 8u, 12u, 16u, 22u, 32u};
    const uint32_t same_list[] = {1u, 0u};
    for (uint32_t cold = 0u; cold <= 1u; ++cold) {
        for (uint32_t same : same_list) {
            double base_n1 = 0.0;
            for (uint32_t n : n_list) {
                BenchArgs a = ctx.make_base_args(BenchCaseId::kStep1_TopkBcast);
                a.dut_cores = n;
                a.same_addr = same;
                a.cold_l2 = cold;
                a.l2_read_mode = 1u;
                a.iters = 1u;
                const auto ts = ctx.run_trials(a, cold ? 1 : 3, trials, false);
                if (n == 1u) base_n1 = ts.dut_p50_us;
                print_csv_row("Step1a",
                              std::string(same ? "same48K" : "dist48K") + (cold ? "_cold" : "_hot"),
                              n, same ? "SameAddr_48K" : "Distinct_48K", cold,
                              ProbeKind::kNone, 0u, ts, base_n1);
            }
        }
    }

    // SpreadSub0 (1 AIV per physical Block across 32 Blocks, no intra-Block BIU sharing)
    for (uint32_t same : same_list) {
        double base_n1 = 0.0;
        for (uint32_t n : n_list) {
            BenchArgs a = ctx.make_base_args(BenchCaseId::kStep1_TopkBcast);
            a.placement_mode = static_cast<uint32_t>(PlacementMode::kSpreadSub0);
            a.dut_cores = n;
            a.same_addr = same;
            a.cold_l2 = 0u;
            a.l2_read_mode = 1u;
            a.iters = 1u;
            const auto ts = ctx.run_trials(a, 3, trials, false);
            if (n == 1u) base_n1 = ts.dut_p50_us;
            print_csv_row("Step1a",
                          std::string(same ? "same48K_hot_sub0" : "dist48K_hot_sub0"),
                          n, same ? "SameAddr_Sub0" : "Distinct_Sub0", 0u,
                          ProbeKind::kNone, 0u, ts, base_n1);
        }
    }

    const ProbeKind probes[] = {
        ProbeKind::kProbeA_HbmRead, ProbeKind::kProbeC_L2HotRead, ProbeKind::kProbeD_L2WriteEvict
    };
    const uint32_t int_list[] = {4u, 8u, 16u, 24u, 32u};
    for (uint32_t cold = 0u; cold <= 1u; ++cold) {
        BenchArgs ab = ctx.make_base_args(BenchCaseId::kStep1_TopkBcast);
        ab.dut_cores = 16u;
        ab.same_addr = 1u;
        ab.cold_l2 = cold;
        ab.l2_read_mode = 1u;
        ab.iters = 1u;
        const auto base_ts = ctx.run_trials(ab, cold ? 1 : 3, trials, false);
        print_csv_row("Step1b", std::string("tx16_base") + (cold ? "_cold" : "_hot"),
                      16u, "SameAddr_48K", cold, ProbeKind::kNone, 0u, base_ts, base_ts.dut_p50_us);

        for (auto p : probes) {
            for (uint32_t ni : int_list) {
                BenchArgs a = ab;
                a.int_probe = static_cast<uint32_t>(p);
                a.int_cores = ni;
                const auto ts = ctx.run_trials(a, cold ? 1 : 2, trials, false);
                print_csv_row("Step1b", std::string("tx16_") + (cold ? "cold" : "hot"),
                              16u, "SameAddr_48K", cold, p, ni, ts, base_ts.dut_p50_us);
            }
        }
    }
}

void run_step2(BenchContext& ctx, int trials) {
    ctx.seed_step2_channels();
    const char* mode_names[6] = {
        "0_FullOverlap", "1_MTE2_VF_Only", "2_BindAll_34",
        "3_BindCached_28", "4_BindDev_6", "5_BindLdcgWarp_6"
    };

    for (uint32_t cold = 0u; cold <= 1u; ++cold) {
        double mte_base = 0.0;
        for (uint32_t m = 0u; m < 6u; ++m) {
            BenchArgs a = ctx.make_base_args(BenchCaseId::kStep2a_OverlapDecomp);
            a.dut_cores = 16u;
            a.sub_mode = m;
            a.cold_l2 = cold;
            const auto ts = ctx.run_trials(a, cold ? 1 : 3, trials, false);
            if (m == 1u) mte_base = ts.dut_p50_us;
            print_csv_row("Step2a", std::string("decomp_") + (cold ? "cold" : "hot"),
                          16u, mode_names[m], cold, ProbeKind::kNone, 0u, ts,
                          (m == 0u || m == 1u) ? mte_base : 0.0);
        }
    }

    const uint32_t test_modes[] = {0u, 2u, 4u, 5u};
    const ProbeKind probes[] = {
        ProbeKind::kProbeA_HbmRead, ProbeKind::kProbeC_L2HotRead, ProbeKind::kProbeD_L2WriteEvict
    };
    const uint32_t int_list[] = {8u, 16u, 32u};
    for (uint32_t m : test_modes) {
        BenchArgs ab = ctx.make_base_args(BenchCaseId::kStep2b_BindUnderProbe);
        ab.dut_cores = 16u;
        ab.sub_mode = m;
        ab.cold_l2 = 0u;
        const auto base_ts = ctx.run_trials(ab, 2, trials, false);
        print_csv_row("Step2b", "bind_base", 16u, mode_names[m], 0u,
                      ProbeKind::kNone, 0u, base_ts, base_ts.dut_p50_us);
        for (auto p : probes) {
            for (uint32_t ni : int_list) {
                BenchArgs a = ab;
                a.int_probe = static_cast<uint32_t>(p);
                a.int_cores = ni;
                const auto ts = ctx.run_trials(a, 2, trials, false);
                print_csv_row("Step2b", "bind_probe", 16u, mode_names[m], 0u,
                              p, ni, ts, base_ts.dut_p50_us);
            }
        }
    }

    // Cold-L2 Step 2b: verify whether high HBM load pushes cold bind() past the 4.8 us overlap window!
    struct ColdProbeCfg { ProbeKind p; uint32_t nc; };
    const ColdProbeCfg cold_probes[] = {
        {ProbeKind::kProbeA_HbmRead, 16u},
        {ProbeKind::kProbeA_HbmRead, 32u},
        {ProbeKind::kProbeN_NicSim,  8u},
        {ProbeKind::kProbeN_NicSim,  16u},
        {ProbeKind::kProbeD_L2WriteEvict, 16u},
        {ProbeKind::kProbeD_L2WriteEvict, 32u},
    };
    for (uint32_t m : {0u, 2u}) {
        BenchArgs ab = ctx.make_base_args(BenchCaseId::kStep2b_BindUnderProbe);
        ab.dut_cores = 16u;
        ab.sub_mode = m;
        ab.cold_l2 = 1u;
        const auto base_ts = ctx.run_trials(ab, 1, trials, false);
        print_csv_row("Step2b", "bind_cold_base", 16u, mode_names[m], 1u,
                      ProbeKind::kNone, 0u, base_ts, base_ts.dut_p50_us);
        for (const auto& cp : cold_probes) {
            BenchArgs a = ab;
            a.int_probe = static_cast<uint32_t>(cp.p);
            a.int_cores = cp.nc;
            const auto ts = ctx.run_trials(a, 1, trials, false);
            print_csv_row("Step2b", "bind_cold_probe", 16u, mode_names[m], 1u,
                          cp.p, cp.nc, ts, base_ts.dut_p50_us);
        }
    }
}

void run_step3(BenchContext& ctx, int trials) {
    // Step 3a: 4-AIV victim X1 copy (4 reps) under RX Helper asc_load_dev polling storms
    BenchArgs base = ctx.make_base_args(BenchCaseId::kStep3a_HelperPoll);
    base.dut_cores = 4u;
    base.dut_aux_cores = 0u;
    base.store_mode = static_cast<uint32_t>(StoreMode::kWriteThroughShare);
    base.iters = 4u;
    const auto base_ts = ctx.run_trials(base, 2, trials, false);
    print_csv_row("Step3a", "victim4_nopoll", 4u, "M0_WTShare_4rep", 0u,
                  ProbeKind::kNone, 0u, base_ts, base_ts.dut_p50_us);

    // 1) Sweep N_poll (4, 8, 10, 16, 26) at backoff=0: private vs shared single line
    const uint32_t np_list[] = {4u, 8u, 10u, 16u, 26u};
    for (uint32_t same : {0u, 1u}) {
        for (uint32_t np : np_list) {
            BenchArgs a = base;
            a.dut_aux_cores = np;
            a.same_addr = same;
            a.int_backoff_cyc = 0u;
            const auto ts = ctx.run_trials(a, 2, trials, false);
            print_csv_row("Step3a",
                          std::string(same ? "shared_bk0_P" : "priv_bk0_P") + std::to_string(np),
                          4u, same ? "Shared1Line" : "PrivateLines", 0u,
                          ProbeKind::kNone, np, ts, base_ts.dut_p50_us);
        }
    }

    // 2) Fixed 10 RX helpers (real 8c5164f vs 7e80032): sweep backoff & shared_mask
    struct PollCfg { const char* name; uint32_t bk; uint32_t mask; };
    const PollCfg pcfgs[] = {
        {"hybrid10_bk0_m0_7e80",   0u,  0u},
        {"hybrid10_bk16_m0",      16u,  0u},
        {"hybrid10_bk64_m0",      64u,  0u},
        {"hybrid10_bk0_m15",       0u, 15u},
        {"hybrid10_bk64_m15_8c5", 64u, 15u},
        {"hybrid10_bk256_m15",   256u, 15u},
        {"hybrid10_bk64_m63",     64u, 63u},
    };
    for (const auto& pc : pcfgs) {
        BenchArgs a = base;
        a.dut_aux_cores = 10u;
        a.same_addr = 2u;
        a.int_backoff_cyc = pc.bk;
        a.flush_during_gap = pc.mask;
        const auto ts = ctx.run_trials(a, 2, trials, false);
        print_csv_row("Step3a", pc.name, 4u, "Hybrid_10P", 0u,
                      ProbeKind::kNone, 10u, ts, base_ts.dut_p50_us);
    }

    // 3) HBM vs L2 queue attribution: 10 pollers (bk=0 m=0 vs bk=64 m=15) + ProbeA / ProbeN / ProbeC
    const ProbeKind attr_probes[] = {
        ProbeKind::kProbeA_HbmRead, ProbeKind::kProbeN_NicSim, ProbeKind::kProbeC_L2HotRead
    };
    for (auto p : attr_probes) {
        // Probe-only baseline (0 pollers)
        BenchArgs ap = base;
        ap.int_probe = static_cast<uint32_t>(p);
        ap.int_cores = 16u;
        const auto p_base = ctx.run_trials(ap, 2, trials, false);
        print_csv_row("Step3a", std::string("attr_0P_") + probe_name(p), 4u, "NoPoll_Base", 0u,
                      p, 16u, p_base, p_base.dut_p50_us);

        // + 10 pollers zero-backoff (7e80032)
        BenchArgs a0 = ap;
        a0.dut_aux_cores = 10u;
        a0.same_addr = 2u;
        a0.int_backoff_cyc = 0u;
        a0.flush_during_gap = 0u;
        const auto t0 = ctx.run_trials(a0, 2, trials, false);
        print_csv_row("Step3a", std::string("attr_10P_7e80_") + probe_name(p), 4u, "Poll10_bk0_m0", 0u,
                      p, 16u, t0, p_base.dut_p50_us);

        // + 10 pollers throttled (8c5164f)
        BenchArgs a1 = ap;
        a1.dut_aux_cores = 10u;
        a1.same_addr = 2u;
        a1.int_backoff_cyc = 64u;
        a1.flush_during_gap = 15u;
        const auto t1 = ctx.run_trials(a1, 2, trials, false);
        print_csv_row("Step3a", std::string("attr_10P_8c5_") + probe_name(p), 4u, "Poll10_bk64_m15", 0u,
                      p, 16u, t1, p_base.dut_p50_us);
    }

    // 4) Same-Block Paired Pollers (SpreadSub0: Victims on core 0..3 AIV0, Pollers on SAME core 0..3 AIV1!)
    //    Tests intra-Block BIU sharing + mixed atomic-write & asc_load_dev read on the same 64 B line.
    {
        BenchArgs sb_base = base;
        sb_base.placement_mode = static_cast<uint32_t>(PlacementMode::kSpreadSub0);
        sb_base.sub_mode = 1u;
        sb_base.dut_aux_cores = 0u;
        const auto sb_ts = ctx.run_trials(sb_base, 2, trials, false);
        print_csv_row("Step3a", "sameblk_nopoll", 4u, "SpreadSub0_4rep", 0u,
                      ProbeKind::kNone, 0u, sb_ts, sb_ts.dut_p50_us);

        struct SameBlkCfg { const char* name; uint32_t sub_mode; uint32_t same_addr; uint32_t bk; const char* tag; };
        const SameBlkCfg sb_cfgs[] = {
            {"sameblk_priv_bk0_P4",    1u, 0u,  0u, "SameBlk_Priv"},
            {"sameblk_shared_bk0_P4",  1u, 1u,  0u, "SameBlk_Shared"},
            {"sameblk_shared_bk64_P4", 1u, 1u, 64u, "SameBlk_Shared"},
            {"sameblk_atomicW_bk0_P4", 2u, 1u,  0u, "SameBlk_AtomW+R"},
            {"sameblk_atomicW_bk64_P4",2u, 1u, 64u, "SameBlk_AtomW+R"},
        };
        for (const auto& sc : sb_cfgs) {
            BenchArgs a = sb_base;
            a.sub_mode = sc.sub_mode;
            a.dut_aux_cores = 4u;
            a.same_addr = sc.same_addr;
            a.int_backoff_cyc = sc.bk;
            const auto ts = ctx.run_trials(a, 2, trials, false);
            print_csv_row("Step3a", sc.name, 4u, sc.tag, 0u,
                          ProbeKind::kNone, 4u, ts, sb_ts.dut_p50_us);
        }
    }

    // Step 3b: 6 RX Owners 32-thread SIMT asc_ldcg polling 64 ready_gm lines (hit vs writer invalidation)
    for (uint32_t writer : {0u, 1u}) {
        for (uint32_t bk : {0u, 16u, 64u, 256u}) {
            BenchArgs a = ctx.make_base_args(BenchCaseId::kStep3b_OwnerProbe);
            a.dut_cores = 4u;
            a.dut_aux_cores = 6u;
            a.sub_mode = writer;
            a.int_backoff_cyc = bk;
            a.store_mode = static_cast<uint32_t>(StoreMode::kWriteThroughShare);
            a.iters = 4u;
            const auto ts = ctx.run_trials(a, 2, trials, false);
            print_csv_row("Step3b",
                          std::string(writer ? "owner6_inv_bk" : "owner6_hit_bk") + std::to_string(bk),
                          4u, writer ? "Ldcg64_Writer" : "Ldcg64_Hit", 0u,
                          ProbeKind::kNone, 6u, ts, base_ts.dut_p50_us);
        }
    }
}

void run_step4d(BenchContext& ctx, int trials) {
    // Block A: Faithful fused_dc32 (t=36~47 us, NO concurrent Combine16!) composite ladder.
    // Combine runs strictly AFTER DEnd (~171 us) in fused_dc32; real concurrent HBM load at b=8 is:
    //   1) Pool W W1[1] L2-overflow dirty writeback (prewarm 72 MiB + 24 MiB Pool G = 96 MiB > 64-80 MiB L2 cap!)
    //   2) Pool G 32-AIC SharedGMM1 (~4-5 TB/s L2 read)
    //   3) Dispatch's own URMA NIC full-duplex DMA burst (4 AIV ~600 GB/s mean, 8 AIV ~1.2 TB/s peak burst)
    //   4) 10 RX helpers polling + Frag1 (run_len=1)
    struct CompCfg {
        const char* name;
        uint32_t mask;
        uint32_t w_cores;
        uint32_t w_prewarm_mib;
        uint32_t nic_cores;
    };
    const CompCfg ladder[] = {
        {"0_Base_Contig",               0u,                                                                         0u,  0u, 0u},
        {"1_W16_NoOvfl_24M",            kCompBitPoolW,                                                             16u, 24u, 0u},
        {"2_W16_Ovfl_72M",              kCompBitPoolW,                                                             16u, 72u, 0u},
        {"3_G32_Only",                  kCompBitPoolG,                                                              0u,  0u, 0u},
        {"4_W16_24M_plus_G32",          kCompBitPoolW | kCompBitPoolG,                                             16u, 24u, 0u},
        {"5_W16_72M_plus_G32",          kCompBitPoolW | kCompBitPoolG,                                             16u, 72u, 0u},
        {"6_NIC4_600G_Only",            kCompBitCombine,                                                            0u,  0u, 4u},
        {"7_NIC8_1200G_Only",           kCompBitCombine,                                                            0u,  0u, 8u},
        {"8_Fused_W72M_G32_NIC4",       kCompBitPoolW | kCompBitPoolG | kCompBitCombine,                           16u, 72u, 4u},
        {"9_Fused_W72M_G32_NIC8",       kCompBitPoolW | kCompBitPoolG | kCompBitCombine,                           16u, 72u, 8u},
        {"10_Fused_All_Poll10_Frag1",   kCompBitPoolW | kCompBitPoolG | kCompBitCombine | kCompBitPoll10 | kCompBitFrag1, 16u, 72u, 8u},
    };
    const StoreMode smodes[] = {
        StoreMode::kWriteThroughShare, StoreMode::kNormalLastVictim, StoreMode::kNotAllocClean
    };

    // Run with kRealFull5 placement so Pool W sits on core 0..15 AIV0, NIC sim sits on core 0..15 AIV1,
    // Pool D DUT + Poll10 sit on core 16..31, and Pool G sits on all 32 AICs.
    for (auto sm : smodes) {
        double sm_base = 0.0;
        for (const auto& cc : ladder) {
            BenchArgs a = ctx.make_base_args(BenchCaseId::kStep4d_X1Composite);
            a.placement_mode = static_cast<uint32_t>(PlacementMode::kRealFull5);
            a.dut_cores = 4u;
            a.dut_aux_cores = cc.w_cores;
            a.int_cores = cc.nic_cores;
            a.sweep_bytes = static_cast<uint64_t>(cc.w_prewarm_mib) * 1024ull * 1024ull;
            a.sub_mode = cc.mask;
            a.store_mode = static_cast<uint32_t>(sm);
            a.cold_l2 = 1u;
            const uint32_t total_int = cc.w_cores + ((cc.mask & kCompBitPoolG) ? 32u : 0u) +
                                       cc.nic_cores + ((cc.mask & kCompBitPoll10) ? 10u : 0u);
            const auto ts = ctx.run_trials(a, 1, trials, false);
            if (cc.mask == 0u) sm_base = ts.dut_p50_us;
            print_csv_row("Step4d", cc.name, 4u, std::string(store_name(sm)) + "_FusedDC32", 1u,
                          (cc.mask & kCompBitPoolW) ? ProbeKind::kProbeW_WeightSim :
                          ((cc.mask & kCompBitCombine) ? ProbeKind::kProbeN_NicSim : ProbeKind::kNone),
                          total_int, ts, sm_base);
        }
    }

    // Block B: Pool W core-count sweep (4 / 8 / 12 / 16 AIV0) vs 32-AIC Pool G + 4-AIV Pool D (M0_WTShare)
    // Directly gives optimal Pool W pacing (--gmm-opt) under both W1[0] (24 MiB) and W1[1] overflow (72 MiB)!
    struct WSweepCfg { const char* tag; uint32_t prewarm_mib; uint32_t nic_cores; };
    const WSweepCfg wcfgs[] = {
        {"W_NoOvfl24M_G32",       24u, 0u},
        {"W_Ovfl72M_G32",         72u, 0u},
        {"W_Ovfl72M_G32_NIC4",    72u, 4u},
        {"W_Ovfl72M_G32_NIC8",    72u, 8u},
    };
    const uint32_t w_list[] = {4u, 8u, 12u, 16u};
    for (const auto& wc : wcfgs) {
        double base_4c = 0.0;
        for (uint32_t nw : w_list) {
            BenchArgs a = ctx.make_base_args(BenchCaseId::kStep4d_X1Composite);
            a.placement_mode = static_cast<uint32_t>(PlacementMode::kRealFull5);
            a.dut_cores = 4u;
            a.dut_aux_cores = nw;
            a.int_cores = wc.nic_cores;
            a.sweep_bytes = static_cast<uint64_t>(wc.prewarm_mib) * 1024ull * 1024ull;
            a.sub_mode = kCompBitPoolW | kCompBitPoolG | ((wc.nic_cores > 0u) ? kCompBitCombine : 0u);
            a.store_mode = static_cast<uint32_t>(StoreMode::kWriteThroughShare);
            a.cold_l2 = 1u;
            const auto ts = ctx.run_trials(a, 1, trials, false);
            if (nw == 4u) base_4c = ts.dut_p50_us;
            print_csv_row("Step4d_WSweep",
                          std::string(wc.tag) + "_W" + std::to_string(nw),
                          4u, "M0_WTShare_FusedDC32", 1u,
                          ProbeKind::kProbeW_WeightSim, nw + 32u + wc.nic_cores, ts, base_4c);
        }
    }
}

void run_step4(BenchContext& ctx, int trials) {
    // Step 4a
    {
        const uint32_t ks[] = {1u, 2u, 4u, 8u};
        double base_k4 = 0.0;
        for (uint32_t k : ks) {
            BenchArgs a = ctx.make_base_args(BenchCaseId::kStep4a_X1Copy);
            a.dut_cores = k;
            a.num_blocks = 1u;
            a.store_mode = static_cast<uint32_t>(StoreMode::kWriteThroughShare);
            const auto ts = ctx.run_trials(a, 2, trials, false);
            if (k == 4u) base_k4 = ts.dut_p50_us;
            print_csv_row("Step4a", "1blk_K" + std::to_string(k), k, "M0_WTShare",
                          0u, ProbeKind::kNone, 0u, ts, base_k4);
        }
        const uint32_t blks[] = {1u, 2u, 4u, 6u};
        for (uint32_t nb : blks) {
            BenchArgs a = ctx.make_base_args(BenchCaseId::kStep4a_X1Copy);
            a.dut_cores = nb * 4u;
            a.num_blocks = nb;
            a.store_mode = static_cast<uint32_t>(StoreMode::kWriteThroughShare);
            const auto ts = ctx.run_trials(a, 2, trials, false);
            print_csv_row("Step4a", std::to_string(nb) + "blks_4each", nb * 4u, "M0_WTShare",
                          0u, ProbeKind::kNone, 0u, ts, base_k4);
        }
    }

    // Step 4b
    {
        const StoreMode smodes[] = {
            StoreMode::kWriteThroughShare, StoreMode::kNormalLastVictim,
            StoreMode::kNotAllocClean, StoreMode::kNormalFirstVictim
        };
        struct ProbeCfg { ProbeKind p; uint32_t cores; };
        const ProbeCfg pcfgs[] = {
            {ProbeKind::kNone, 0u},
            {ProbeKind::kProbeN_NicSim, 8u},
            {ProbeKind::kProbeA_HbmRead, 16u},
            {ProbeKind::kProbeB_HbmWrite, 16u},
            {ProbeKind::kProbeC_L2HotRead, 16u},
            {ProbeKind::kProbeD_L2WriteEvict, 16u},
            {ProbeKind::kProbeD_L2WriteEvict, 24u},
        };
        for (auto sm : smodes) {
            double sm_base = 0.0;
            for (const auto& pc : pcfgs) {
                BenchArgs a = ctx.make_base_args(BenchCaseId::kStep4a_X1Copy);
                a.dut_cores = 4u;
                a.num_blocks = 1u;
                a.store_mode = static_cast<uint32_t>(sm);
                a.int_probe = static_cast<uint32_t>(pc.p);
                a.int_cores = pc.cores;
                a.cold_l2 = (pc.p == ProbeKind::kProbeD_L2WriteEvict) ? 1u : 0u;
                const auto ts = ctx.run_trials(a, 2, trials, false);
                if (pc.p == ProbeKind::kNone) sm_base = ts.dut_p50_us;
                print_csv_row("Step4b", "x1_4core_probe", 4u, store_name(sm),
                              a.cold_l2, pc.p, pc.cores, ts, sm_base);
            }
        }
    }

    // Step 4c
    {
        const uint32_t kaic_list[] = {1u, 2u, 4u, 8u, 9u, 16u, 32u};
        struct HandoffCfg {
            const char* name; StoreMode st; uint32_t ld_mode; uint32_t sub_mode;
            uint32_t delay_us; uint32_t flush_gap; uint32_t int_cores;
        };
        const HandoffCfg hcfgs[] = {
            {"L2Write_AllHit_0us",      StoreMode::kNormalLastVictim, 0u, 0u,  0u, 0u,  0u},
            {"WTShare_AllHit_0us",      StoreMode::kWriteThroughShare,0u, 0u,  0u, 0u,  0u},
            {"L2Write_25us_ProbeD16",   StoreMode::kNormalLastVictim, 0u, 0u, 25u, 1u, 16u},
            {"HBMWrite_ConcL2Fill_0us", StoreMode::kNotAllocClean,    0u, 0u,  0u, 0u,  0u},
            {"HBMWrite_Prefetch1_0us",  StoreMode::kNotAllocClean,    0u, 1u,  0u, 0u,  0u},
            {"HBMWrite_DirectHBM_0us",  StoreMode::kNotAllocClean,    2u, 0u,  0u, 0u,  0u},
        };
        for (const auto& hc : hcfgs) {
            double base_k1 = 0.0;
            for (uint32_t ka : kaic_list) {
                BenchArgs a = ctx.make_base_args(BenchCaseId::kStep4c_X1HandoffGmm);
                a.dut_cores = ka;
                a.dut_aux_cores = 4u;
                a.store_mode = static_cast<uint32_t>(hc.st);
                a.l2_read_mode = hc.ld_mode;
                a.sub_mode = hc.sub_mode;
                a.delay_us = hc.delay_us;
                a.flush_during_gap = hc.flush_gap;
                a.int_probe = hc.flush_gap ? static_cast<uint32_t>(ProbeKind::kProbeD_L2WriteEvict)
                                           : static_cast<uint32_t>(ProbeKind::kNone);
                a.int_cores = hc.int_cores;
                a.cold_l2 = 1u;
                const auto ts = ctx.run_trials(a, 1, trials, true);
                if (ka == 1u) base_k1 = ts.dut_p50_us;
                print_csv_row("Step4c", hc.name, ka, store_name(hc.st), 1u,
                              static_cast<ProbeKind>(a.int_probe), a.int_cores, ts, base_k1);
            }
        }
    }

    run_step4d(ctx, trials);
}

void run_step5(BenchContext& ctx, int trials) {
    // Step 5a: 16 TX AIV reading 24 KiB topk_weights (cached scatter vs 24K MTE2->UB vs uncached)
    const char* wgt_modes[3] = {"0_CachedScatter_384", "1_MTE2_24K_to_UB", "2_UncachedDev_384"};
    for (uint32_t cold : {0u, 1u}) {
        double base_m0 = 0.0;
        for (uint32_t m = 0u; m < 3u; ++m) {
            BenchArgs a = ctx.make_base_args(BenchCaseId::kStep5a_TopkWeights);
            a.dut_cores = 16u;
            a.sub_mode = m;
            a.cold_l2 = cold;
            const auto ts = ctx.run_trials(a, cold ? 1 : 2, trials, false);
            if (m == 0u) base_m0 = ts.dut_p50_us;
            print_csv_row("Step5a", std::string("wgt24K_") + (cold ? "cold" : "hot"),
                          16u, wgt_modes[m], cold, ProbeKind::kNone, 0u, ts, base_m0);
        }
    }

    // Step 5b: Multi-core GM atomic_add & atomic_cas duration scaling on a single 64 B line
    const uint32_t n_list[] = {1u, 2u, 4u, 8u, 16u, 26u};
    for (uint32_t sm : {0u, 1u}) {
        const char* label = (sm == 0u) ? "AtomicAdd32" : "AtomicCAS_Loop";
        double base_n1 = 0.0;
        for (uint32_t n : n_list) {
            BenchArgs a = ctx.make_base_args(BenchCaseId::kStep5b_AtomicScale);
            a.dut_cores = n;
            a.sub_mode = sm;
            a.iters = 32u;  // 32 ops/core (so 26 cores = 832 total contended ops)
            const auto ts = ctx.run_trials(a, 2, trials, false);
            if (n == 1u) base_n1 = ts.dut_p50_us;
            print_csv_row("Step5b", std::string(label) + "_N" + std::to_string(n),
                          n, label, 0u, ProbeKind::kNone, 0u, ts, base_n1);
        }
        // Also test N=8 under ProbeA (HBM) and ProbeC (L2)
        for (auto p : {ProbeKind::kProbeA_HbmRead, ProbeKind::kProbeC_L2HotRead}) {
            BenchArgs a = ctx.make_base_args(BenchCaseId::kStep5b_AtomicScale);
            a.dut_cores = 8u;
            a.sub_mode = sm;
            a.iters = 32u;
            a.int_probe = static_cast<uint32_t>(p);
            a.int_cores = 16u;
            const auto ts = ctx.run_trials(a, 2, trials, false);
            print_csv_row("Step5b", std::string(label) + "_N8_" + probe_name(p),
                          8u, label, 0u, p, 16u, ts, base_n1);
        }
    }
}

void run_step6(BenchContext& ctx, int trials) {
    // Step 6a (A1): TX Wave-0 e0 WQE build + kWriteThroughShare flush + DSB_DDR + sq_head under W1[0]/W1[1]+G32
    // AuxA = VF build us, AuxB = WQE WT flush + DSB_DDR + sq_head us
    {
        struct TxE0Cfg { const char* name; uint32_t mask; uint32_t prewarm_mib; uint32_t int_cores; };
        const TxE0Cfg cfgs[] = {
            {"tx_e0_base",          0u,                             0u,  0u},
            {"tx_e0_W16_24M",       kCompBitPoolW,                 24u, 16u},
            {"tx_e0_W16_24M_G32",   kCompBitPoolW | kCompBitPoolG, 24u, 48u},
            {"tx_e0_W16_72M_G32",   kCompBitPoolW | kCompBitPoolG, 72u, 48u},
        };
        for (uint32_t cold : {0u, 1u}) {
            double base_us = 0.0;
            for (const auto& cc : cfgs) {
                BenchArgs a = ctx.make_base_args(BenchCaseId::kStep6a_TxE0Flush);
                a.placement_mode = static_cast<uint32_t>(PlacementMode::kRealFull5);
                a.dut_cores = 16u;
                a.sub_mode = cc.mask;
                a.sweep_bytes = static_cast<uint64_t>(cc.prewarm_mib) * 1024ull * 1024ull;
                a.cold_l2 = cold;
                const auto ts = ctx.run_trials(a, 1, trials, false);
                if (cc.mask == 0u) base_us = ts.dut_p50_us;
                print_csv_row("Step6a", std::string(cc.name) + (cold ? "_cold" : "_hot"),
                              16u, "VF_e0+WT8K+DSB", cold,
                              (cc.mask & kCompBitPoolW) ? ProbeKind::kProbeW_WeightSim : ProbeKind::kNone,
                              cc.int_cores, ts, base_us);
            }
        }
    }

    // Step 6b (A2 + A3): Full execute_split32_chunk_copy (ChunkMeta + Copy + rem_chunks + pending + b8/b9 + M3 Poll)
    // AuxA = exact atomic tail us (dsb_ddr + rem_chunks + XReady + pending), AuxB = exact ChunkMeta load us!
    {
        constexpr uint32_t kFullFused = kCompBitPoolW | kCompBitPoolG | kCompBitCombine;
        constexpr uint32_t kMetaAtom = kRxFlagChunkMeta | kRxFlagRemAtomic;
        struct RxCfg {
            const char* name;
            uint32_t dut_cores;
            uint32_t num_blocks;
            uint32_t cmask;
            uint32_t rx_flags;
            uint32_t int_cores;
            const char* tag;
        };
        const RxCfg cfgs[] = {
            // Unloaded standalone 4c vs 8c check (M6 4.04 -> 4.43 us)
            {"rx_base_1blk_4c_pure",        4u, 1u, 0u,                                             0u,                          0u, "Base_Pure"},
            {"rx_base_1blk_4c_full",        4u, 1u, kCompBitFrag1,                                  kMetaAtom,                   0u, "Base_Meta+Atom"},
            {"rx_base_1blk_8c_pure",        8u, 1u, 0u,                                             0u,                          0u, "Base_Pure"},
            {"rx_base_1blk_8c_full",        8u, 1u, kCompBitFrag1,                                  kMetaAtom,                   0u, "Base_Meta+Atom"},
            // Full fused_dc32 load (W16 72M ovfl + G32 + NIC8): isolate ChunkMeta, rem_chunks, b8+b9 overlap, & M3 Poll
            {"rx_fused_1blk_4c_pure",       4u, 1u, kFullFused,                                     0u,                         56u, "Fused_Pure"},
            {"rx_fused_1blk_4c_meta_atom",  4u, 1u, kFullFused | kCompBitFrag1,                     kMetaAtom,                  56u, "Fused_Meta+Atom"},
            {"rx_fused_1blk_4c_poll8c5",    4u, 1u, kFullFused | kCompBitFrag1 | kCompBitPoll10,    kMetaAtom,                  66u, "Fused_Poll8c5"},
            {"rx_fused_1blk_4c_poll7e80",   4u, 1u, kFullFused | kCompBitFrag1 | kCompBitPoll10,    kMetaAtom | kRxFlagPoll7e80,66u, "Fused_Poll7e80"},
            {"rx_fused_2blk_8c_pure",       8u, 2u, kFullFused,                                     0u,                         56u, "Fused_2Blk_Pure"},
            {"rx_fused_2blk_8c_meta_atom",  8u, 2u, kFullFused | kCompBitFrag1,                     kMetaAtom,                  56u, "Fused_2Blk_Full"},
            {"rx_fused_2blk_8c_poll8c5",    8u, 2u, kFullFused | kCompBitFrag1 | kCompBitPoll10,    kMetaAtom,                  66u, "Fused_2Blk_8c5"},
            {"rx_fused_2blk_8c_poll7e80",   8u, 2u, kFullFused | kCompBitFrag1 | kCompBitPoll10,    kMetaAtom | kRxFlagPoll7e80,66u, "Fused_2Blk_7e80"},
            {"rx_fused_1blk_8c_meta_atom",  8u, 1u, kFullFused | kCompBitFrag1,                     kMetaAtom,                  56u, "Fused_1Blk8c_Full"},
        };
        double base_4c = 0.0;
        for (const auto& rc : cfgs) {
            BenchArgs a = ctx.make_base_args(BenchCaseId::kStep6b_RxFullCopy);
            a.placement_mode = static_cast<uint32_t>(PlacementMode::kRealFull5);
            a.dut_cores = rc.dut_cores;
            a.num_blocks = rc.num_blocks;
            a.sub_mode = rc.cmask;
            a.delay_us = rc.rx_flags;
            a.int_cores = 8u;  // NIC8 (1.38 TB/s peak burst) when kCompBitCombine is set
            a.sweep_bytes = 72ull * 1024ull * 1024ull;  // W1[1] L2 overflow
            a.store_mode = static_cast<uint32_t>(StoreMode::kWriteThroughShare);
            a.cold_l2 = 1u;
            const auto ts = ctx.run_trials(a, 1, trials, false);
            if (std::strcmp(rc.name, "rx_base_1blk_4c_pure") == 0) base_4c = ts.dut_p50_us;
            print_csv_row("Step6b", rc.name, rc.dut_cores, rc.tag, 1u,
                          (rc.cmask & kCompBitPoolW) ? ProbeKind::kProbeW_WeightSim : ProbeKind::kNone,
                          rc.int_cores, ts, base_4c);
        }
    }

    // Step 6c (A4-1): True 96-core (32 AIC + 64 AIV) simultaneous t=0 cold startup vs 16 TX cold 48 KiB topk_idx
    {
        struct StartCfg { const char* name; uint32_t mode; const char* tag; };
        const StartCfg cfgs[] = {
            {"cold96_tx16_alone",           0u, "TX16_Alone"},
            {"cold96_all_read_cfg4K",       1u, "96c_Cfg4K"},
            {"cold96_cfg4K_plus_stk2K",     2u, "96c_Cfg4K+Stk2K"},
            {"cold96_cfg4K_plus_stk4K",     3u, "96c_Cfg4K+Stk4K"},
        };
        double base_us = 0.0;
        for (const auto& sc : cfgs) {
            BenchArgs a = ctx.make_base_args(BenchCaseId::kStep6c_Cold96Startup);
            a.placement_mode = static_cast<uint32_t>(PlacementMode::kPacked);
            a.dut_cores = 16u;
            a.sub_mode = sc.mode;
            a.cold_l2 = 1u;
            const auto ts = ctx.run_trials(a, 1, trials, false);
            if (sc.mode == 0u) base_us = ts.dut_p50_us;
            print_csv_row("Step6c", sc.name, 16u, sc.tag, 1u,
                          ProbeKind::kNone, (sc.mode == 0u) ? 0u : 80u, ts, base_us);
        }
    }

    // Step 6d (A5): Direct measurement of Pool W barrier_count GM atomic barrier under W1[1] + G32 + NIC8
    // AuxA = avg single barrier us, AuxB = max single barrier us!
    {
        struct BarCfg { const char* name; uint32_t cmask; uint32_t int_cores; };
        const BarCfg bcfgs[] = {
            {"poolw_bar_alone",     0u,                             0u},
            {"poolw_bar_G32",       kCompBitPoolG,                 32u},
            {"poolw_bar_G32_NIC8",  kCompBitPoolG | kCompBitCombine, 40u},
        };
        const uint32_t w_list[] = {4u, 8u, 12u, 16u};
        for (const auto& bc : bcfgs) {
            double base_4c = 0.0;
            for (uint32_t nw : w_list) {
                BenchArgs a = ctx.make_base_args(BenchCaseId::kStep6d_PoolWBarrier);
                a.placement_mode = static_cast<uint32_t>(PlacementMode::kRealFull5);
                a.dut_cores = nw;
                a.sub_mode = bc.cmask;
                a.int_cores = 8u;
                a.cold_l2 = 1u;
                const auto ts = ctx.run_trials(a, 1, trials, false);
                if (nw == 4u) base_4c = ts.dut_p50_us;
                print_csv_row("Step6d", std::string(bc.name) + "_W" + std::to_string(nw),
                              nw, "PoolW_Bar8x", 1u,
                              (bc.cmask & kCompBitCombine) ? ProbeKind::kProbeN_NicSim : ProbeKind::kNone,
                              bc.int_cores, ts, base_4c);
            }
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr,
                     "Usage: %s <mem_microbench.o> <device_id> [--step all|0|0c|1|2|3|4|4d|5|6] [--trials N]\n",
                     argv[0]);
        return 1;
    }
    const char* bin_path = argv[1];
    const int device_id = std::atoi(argv[2]);
    std::string step = "all";
    int trials = 15;

    for (int i = 3; i < argc; ++i) {
        if (std::strcmp(argv[i], "--step") == 0 && i + 1 < argc) {
            step = argv[++i];
        } else if (std::strcmp(argv[i], "--trials") == 0 && i + 1 < argc) {
            trials = std::atoi(argv[++i]);
        }
    }
    if (trials < 3) trials = 3;

    BenchContext ctx;
    ctx.init(bin_path, device_id);
    print_csv_header();

    if (step == "all" || step == "0")  run_step0(ctx, trials);
    if (step == "0c")                  run_step0c(ctx, trials);
    if (step == "all" || step == "1")  run_step1(ctx, trials);
    if (step == "all" || step == "2")  run_step2(ctx, trials);
    if (step == "all" || step == "3")  run_step3(ctx, trials);
    if (step == "all" || step == "4")  run_step4(ctx, trials);
    if (step == "4d")                  run_step4d(ctx, trials);
    if (step == "all" || step == "5")  run_step5(ctx, trials);
    if (step == "all" || step == "6")  run_step6(ctx, trials);

    ctx.destroy();
    return 0;
}
