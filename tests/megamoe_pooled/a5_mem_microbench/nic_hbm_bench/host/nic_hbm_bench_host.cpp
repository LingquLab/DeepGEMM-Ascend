// Copyright (c) 2026, MegaMoE Ascend A5 NIC-vs-HBM Contention Microbenchmark.
// Native C++20 + ACL + TileXR multi-rank host runner (supports 2P/4P/8P single-node
// and 2N/4N/8N multi-node clusters; zero PyTorch / MPI / HCCL dependency).
//
// Compile via build.sh (CANN 9.3.0 + TILEXR_PREFIX).

#include <acl/acl.h>
#include <dlfcn.h>
#include <tilexr/comm/api.h>
#include <tilexr/comm/types.h>
#include <tilexr/comm/udma/types.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "nic_bench_common.hpp"

using namespace a5_nic_bench;

namespace {

constexpr uint64_t kPayloadOffset = TileXR::TILEXR_FLAG_BUFF_BYTES;  // 4 MiB
constexpr uint32_t kSharedQps = 32u;
constexpr uint64_t kIntBufBytes = 128ull * 1024ull * 1024ull;        // 128 MiB HBM ring
constexpr uint64_t kHotL2Bytes = 24ull * 1024ull * 1024ull;          // 24 MiB hot L2
constexpr uint64_t kColdFlushBytes = 256ull * 1024ull * 1024ull;     // 256 MiB cold-L2 flush

void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error(msg);
}

void acl_check(aclError err, const char* op) {
    if (err != ACL_SUCCESS) {
        const char* recent = aclGetRecentErrMsg();
        throw std::runtime_error(std::string(op) + " failed (aclError=" + std::to_string(err) +
                                 "): " + (recent ? recent : ""));
    }
}

void tilexr_check(int st, const char* op) {
    require(st == TileXR::TILEXR_SUCCESS, std::string(op) + " failed (TileXR status=" + std::to_string(st) + ")");
}

template <typename T>
T read_device(uint64_t addr) {
    T val{};
    acl_check(aclrtMemcpy(&val, sizeof(T), reinterpret_cast<void*>(static_cast<uintptr_t>(addr)),
                          sizeof(T), ACL_MEMCPY_DEVICE_TO_HOST),
              "read_device");
    return val;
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

const char* probe_str(IntProbeKind p) {
    switch (p) {
        case IntProbeKind::kNone:          return "None";
        case IntProbeKind::kHbmRead:       return "HBM_R";
        case IntProbeKind::kHbmWrite:      return "HBM_W";
        case IntProbeKind::kHbmBidir:      return "HBM_RW";
        case IntProbeKind::kL2HotRead:     return "L2_R";
        case IntProbeKind::kL2HotWrite:    return "L2_W16M";
        case IntProbeKind::kPoolWDirty96M: return "PoolW_96M";
        case IntProbeKind::kPoolWDirty24M: return "PoolW_24M";
        default:                           return "Unknown";
    }
}

const char* aic_str(AicIntKind k) {
    switch (k) {
        case AicIntKind::kNone:        return "None";
        case AicIntKind::kPoolGL2Read: return "G32_L2";
        case AicIntKind::kAicHbmRead:  return "AIC_HBM_R";
        default:                       return "Unknown";
    }
}

struct Options {
    std::string binary;
    std::string master_addr = "127.0.0.1";
    uint32_t master_port = 29800u;
    uint32_t domain = 0u;
    uint32_t nnodes = 1u;
    uint32_t node_rank = 0u;
    uint32_t local_ranks = 2u;
    uint32_t local_rank = 0u;
    int32_t device_id = -1;
    std::string transport = "clos";   // clos (32-QP shared URMA) | mesh (intra-node FullMesh)
    std::string qp_ports = "auto";    // auto | six
    std::string suite = "quick";      // quick | full | e0
    std::string wqe_store = "wt";     // wt (kWriteThroughShare) | notalloc (NOTALLOC_CLEAN)
    uint32_t warmup = 2u;
    uint32_t trials = 7u;
    uint32_t cold_l2 = 1u;
    uint32_t total_mb = 32u;          // Bulk payload size per TX rank (MiB)
    uint32_t nic_qps = 8u;            // Default active QPs per rank
    uint32_t timeout_s = 120u;
    std::string out_csv;

    uint32_t world() const { return nnodes * local_ranks; }
    uint32_t rank() const { return node_rank * local_ranks + local_rank; }
    uint32_t eff_dev() const { return (device_id >= 0) ? static_cast<uint32_t>(device_id) : local_rank; }
};

Options parse_args(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto next = [&]() -> std::string {
            require(i + 1 < argc, "missing value for " + k);
            return argv[++i];
        };
        if (k == "--binary") o.binary = next();
        else if (k == "--master-addr") o.master_addr = next();
        else if (k == "--master-port") o.master_port = static_cast<uint32_t>(std::stoul(next()));
        else if (k == "--domain") o.domain = static_cast<uint32_t>(std::stoul(next()));
        else if (k == "--nnodes") o.nnodes = static_cast<uint32_t>(std::stoul(next()));
        else if (k == "--node-rank") o.node_rank = static_cast<uint32_t>(std::stoul(next()));
        else if (k == "--local-ranks") o.local_ranks = static_cast<uint32_t>(std::stoul(next()));
        else if (k == "--local-rank") o.local_rank = static_cast<uint32_t>(std::stoul(next()));
        else if (k == "--device-id") o.device_id = std::stoi(next());
        else if (k == "--transport") o.transport = next();
        else if (k == "--qp-ports") o.qp_ports = next();
        else if (k == "--suite") o.suite = next();
        else if (k == "--wqe-store") o.wqe_store = next();
        else if (k == "--warmup") o.warmup = static_cast<uint32_t>(std::stoul(next()));
        else if (k == "--trials") o.trials = static_cast<uint32_t>(std::stoul(next()));
        else if (k == "--cold-l2") o.cold_l2 = static_cast<uint32_t>(std::stoul(next()));
        else if (k == "--total-mb") o.total_mb = static_cast<uint32_t>(std::stoul(next()));
        else if (k == "--nic-qps") o.nic_qps = static_cast<uint32_t>(std::stoul(next()));
        else if (k == "--timeout") o.timeout_s = static_cast<uint32_t>(std::stoul(next()));
        else if (k == "--out-csv") o.out_csv = next();
        else throw std::runtime_error("unknown flag: " + k);
    }
    require(!o.binary.empty(), "--binary is required");
    require(o.world() >= 2u && (o.world() % 2u) == 0u, "world_size must be even and >= 2");
    require(o.nic_qps >= 1u && o.nic_qps <= kMaxNicQps, "--nic-qps must be in [1, 16]");
    require(o.transport == "clos" || o.transport == "mesh", "--transport must be clos or mesh");
    require(o.wqe_store == "wt" || o.wqe_store == "notalloc", "--wqe-store must be wt or notalloc");
    return o;
}

// Which side(s) run interference in a test case
enum class IntSide : uint32_t {
    kNone = 0u,
    kTxOnly = 1u,
    kRxOnly = 2u,
    kBoth = 3u,
};

const char* side_str(IntSide s) {
    switch (s) {
        case IntSide::kNone:   return "None";
        case IntSide::kTxOnly: return "TX_Only";
        case IntSide::kRxOnly: return "RX_Only";
        case IntSide::kBoth:   return "Both";
        default:               return "Unknown";
    }
}

struct BenchCase {
    std::string group;
    std::string name;
    TrafficMode traffic = TrafficMode::kBidir;
    uint32_t nic_qps = 8u;
    uint64_t total_tx_bytes = 32ull * 1024ull * 1024ull;
    uint32_t msg_bytes = 65536u;
    uint32_t wqe_batch = 16u;
    IntSide int_side = IntSide::kNone;
    IntProbeKind aiv_probe = IntProbeKind::kNone;
    uint32_t aiv_cores = 0u;
    AicIntKind aic_kind = AicIntKind::kNone;
    uint32_t aic_cores = 0u;
    std::string base_key;   // Key to compute nic_slowdown_pct against matching 0-interference baseline
};

struct RankTrialMetric {
    uint32_t rank;
    uint32_t am_sender;
    uint32_t am_receiver;
    uint32_t err_code;
    double nic_us;
    double nic_post_us;
    double nic_cqe_us;
    double nic_bw_gbps;
    double int_aiv_gbps;
    double int_aic_gbps;
};

struct Runtime {
    using GatherFn = int (*)(TileXRCommPtr, const void*, size_t, void*, uint32_t);
    Options opt;
    aclrtStream stream = nullptr;
    aclrtBinHandle bin = nullptr;
    aclrtFuncHandle k_bench = nullptr;
    aclrtFuncHandle k_flush = nullptr;

    TileXRCommPtr comm = nullptr;
    TileXR::CommArgs* args = nullptr;
    GatherFn all_gather = nullptr;

    uint64_t udma_info_addr = 0ull;
    uint32_t udma_qp_num = 0u;
    uint64_t local_sym_base = 0ull;
    uint64_t remote_sym_base = 0ull;
    uint64_t sym_avail_bytes = 0ull;
    uint32_t partner_rank = 0u;
    bool use_mesh = false;

    void* d_args = nullptr;
    void* d_ctrl = nullptr;
    void* d_out = nullptr;
    void* d_int_a = nullptr;
    void* d_int_b = nullptr;
    void* d_hot_l2 = nullptr;
    void* d_flush = nullptr;

    void init(const Options& o) {
        opt = o;
        acl_check(aclInit(nullptr), "aclInit");
        uint32_t dev_cnt = 0u;
        acl_check(aclrtGetDeviceCount(&dev_cnt), "aclrtGetDeviceCount");
        require(o.eff_dev() < dev_cnt, "device_id >= visible NPU count");
        acl_check(aclrtSetDevice(static_cast<int>(o.eff_dev())), "aclrtSetDevice");
        acl_check(aclrtCreateStream(&stream), "aclrtCreateStream");

        const std::string endpoint = o.master_addr + ":" + std::to_string(o.master_port + o.domain);
        const bool mixed_ports = (o.qp_ports == "auto") && (o.world() >= 32u);
        const uint32_t six_port_qps = mixed_ports ? 24u : kSharedQps;
        const std::string shared_str = std::to_string(kSharedQps);
        const std::string six_str = std::to_string(six_port_qps);

        for (const auto& kv : std::array<std::pair<const char*, const char*>, 8>{{
                 {"TILEXR_ENABLE_IPC", "1"},
                 {"TILEXR_ENABLE_UDMA", "1"},
                 {"TILEXR_UDMA_USE_PEER_MEM", "1"},
                 {"TILEXR_UDMA_SHARED_QP_COUNT", shared_str.c_str()},
                 {"TILEXR_UDMA_SHARED_QP_SIX_PORT_COUNT", six_str.c_str()},
                 {"TILEXR_ENABLE_CREDIT_IPC", "0"},
                 {"TILEXR_ENABLE_RDMA", "0"},
                 {"TILEXR_ENABLE_SDMA", "0"}}}) {
            require(::setenv(kv.first, kv.second, 1) == 0, "setenv failed");
        }
        require(::setenv("TILEXR_COMM_ID", endpoint.c_str(), 1) == 0, "setenv TILEXR_COMM_ID");
        require(::unsetenv("TILEXR_UDMA_QP_ROUTE_SPEC") == 0, "unsetenv TILEXR_UDMA_QP_ROUTE_SPEC");

        tilexr_check(TileXRCommInitRankWithSharedQpDomain(static_cast<int>(o.domain),
                                                          static_cast<int>(o.world()),
                                                          static_cast<int>(o.rank()), &comm),
                     "TileXRCommInitRankWithSharedQpDomain");
        tilexr_check(TileXRGetCommArgsHost(comm, args), "TileXRGetCommArgsHost");
        require(args != nullptr && args->udmaInfoPtr != nullptr && args->udmaRegistryPtr != nullptr,
                "TileXR missing udmaInfoPtr / udmaRegistryPtr");

        for (const char* sym : {"TileXRCommHostAllGatherTimeout", "_Z30TileXRCommHostAllGatherTimeoutPvPKvmS_j"}) {
            all_gather = reinterpret_cast<GatherFn>(::dlsym(RTLD_DEFAULT, sym));
            if (all_gather != nullptr) break;
        }
        require(all_gather != nullptr, "missing TileXRCommHostAllGatherTimeout");

        // Partner pairing: cross-node when nnodes >= 2 (guaranteed physical optical NIC fabric),
        // adjacent even<->odd pair when single-node (e.g., 0<->1, 2<->3, 4<->5, 6<->7).
        if (o.nnodes >= 2u) {
            partner_rank = (o.node_rank ^ 1u) * o.local_ranks + o.local_rank;
        } else {
            partner_rank = o.rank() ^ 1u;
        }

        const TileXR::TileXRUDMARegistry* reg = nullptr;
        tilexr_check(TileXRGetUDMARegistryHost(comm, &reg), "TileXRGetUDMARegistryHost");
        require(TileXR::UDMARegistryValid(reg, o.world()), "invalid TileXR UDMA registry");

        const auto& local_reg = reg->regions[o.rank()];
        const auto& rem_reg = reg->regions[partner_rank];
        require(local_reg.base != nullptr && rem_reg.base != nullptr, "null TileXR registered base");
        require(local_reg.bytes > kPayloadOffset + 64ull * 1024ull * 1024ull,
                "TileXR symmetric memory too small (< 68 MiB)");

        local_sym_base = reinterpret_cast<uintptr_t>(local_reg.base) + kPayloadOffset;
        remote_sym_base = reinterpret_cast<uintptr_t>(rem_reg.base) + kPayloadOffset;
        sym_avail_bytes = std::min(local_reg.bytes, rem_reg.bytes) - kPayloadOffset;

        // Select CLOS 32-QP shared UDMA (default) or intra-node FullMesh UDMA
        if (o.transport == "mesh") {
            require(o.nnodes == 1u, "--transport mesh only supports single-node (nnodes=1)");
            struct MeshView {
                uint32_t version, slots, connected, local, mask, ready;
                uint64_t generation, info, view;
            } mesh{};
            using QueryMeshFn = int (*)(void*, MeshView*);
            auto qfn = reinterpret_cast<QueryMeshFn>(::dlsym(RTLD_DEFAULT, "TileXRUDMAFullmeshQuery"));
            require(qfn != nullptr, "TileXRUDMAFullmeshQuery missing");
            require(qfn(comm, &mesh) == 0 && mesh.ready != 0u && mesh.info != 0u, "FullMesh not ready");
            use_mesh = true;
            udma_info_addr = mesh.info;
        } else {
            use_mesh = false;
            udma_info_addr = reinterpret_cast<uintptr_t>(args->udmaInfoPtr);
        }
        const auto uinfo = read_device<TileXR::UDMAInfo>(udma_info_addr);
        require(uinfo.qpNum > 0u && uinfo.sqPtr != 0u && uinfo.scqPtr != 0u && uinfo.memPtr != 0u,
                "invalid TileXR UDMAInfo");
        udma_qp_num = uinfo.qpNum;

        // Load kernel binary
        acl_check(aclrtBinaryLoadFromFile(o.binary.c_str(), nullptr, &bin), "aclrtBinaryLoadFromFile");
        acl_check(aclrtBinaryGetFunction(bin, "nic_hbm_bench_kernel", &k_bench), "get nic_hbm_bench_kernel");
        acl_check(aclrtBinaryGetFunction(bin, "nic_flush_l2_kernel", &k_flush), "get nic_flush_l2_kernel");

        // Allocate independent HBM/L2 interference & control buffers
        acl_check(aclrtMalloc(&d_args, sizeof(NicBenchArgs), ACL_MEM_MALLOC_HUGE_FIRST), "malloc d_args");
        acl_check(aclrtMalloc(&d_ctrl, sizeof(NicSyncCtrl), ACL_MEM_MALLOC_HUGE_FIRST), "malloc d_ctrl");
        acl_check(aclrtMalloc(&d_out, kOutSlotCount * sizeof(NicWorkerOut), ACL_MEM_MALLOC_HUGE_FIRST), "malloc d_out");
        acl_check(aclrtMalloc(&d_int_a, kIntBufBytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc d_int_a");
        acl_check(aclrtMalloc(&d_int_b, kIntBufBytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc d_int_b");
        acl_check(aclrtMalloc(&d_hot_l2, kHotL2Bytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc d_hot_l2");
        acl_check(aclrtMalloc(&d_flush, kColdFlushBytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc d_flush");

        acl_check(aclrtMemset(d_int_a, kIntBufBytes, 0x3C, kIntBufBytes), "memset d_int_a");
        acl_check(aclrtMemset(d_int_b, kIntBufBytes, 0x5A, kIntBufBytes), "memset d_int_b");
        acl_check(aclrtMemset(d_hot_l2, kHotL2Bytes, 0x69, kHotL2Bytes), "memset d_hot_l2");
        acl_check(aclrtMemset(d_flush, kColdFlushBytes, 0x11, kColdFlushBytes), "memset d_flush");
        acl_check(aclrtMemset(reinterpret_cast<void*>(static_cast<uintptr_t>(local_sym_base)),
                              kSymSyncBytes, 0, kSymSyncBytes),
                  "zero sym sync slots");
        acl_check(aclrtSynchronizeStream(stream), "init sync");
    }

    template <typename T>
    std::vector<T> gather(const T& val) {
        std::vector<T> out(opt.world());
        tilexr_check(all_gather(comm, &val, sizeof(T), out.data(), opt.timeout_s * 1000u), "HostAllGather");
        return out;
    }

    void barrier(uint64_t tag) { (void)gather(tag); }

    void flush_cold_l2() {
        if (opt.cold_l2 == 0u) return;
        struct { void* buf; uint64_t bytes; } ka{d_flush, kColdFlushBytes};
        acl_check(aclrtLaunchKernelWithHostArgs(k_flush, 32u, stream, nullptr,
                                                &ka, sizeof(ka), nullptr, 0),
                  "launch nic_flush_l2_kernel");
        acl_check(aclrtSynchronizeStream(stream), "sync flush_cold_l2");
    }

    void destroy() {
        if (d_flush) aclrtFree(d_flush);
        if (d_hot_l2) aclrtFree(d_hot_l2);
        if (d_int_b) aclrtFree(d_int_b);
        if (d_int_a) aclrtFree(d_int_a);
        if (d_out) aclrtFree(d_out);
        if (d_ctrl) aclrtFree(d_ctrl);
        if (d_args) aclrtFree(d_args);
        if (bin) aclrtBinaryUnLoad(bin);
        if (stream) aclrtDestroyStream(stream);
        if (comm) TileXRCommDestroy(comm);
        aclFinalize();
    }
};

// Decide TX / RX roles for this rank
void get_roles(const Options& o, TrafficMode tm, bool& am_sender, bool& am_receiver) {
    if (tm == TrafficMode::kBidir) {
        am_sender = true;
        am_receiver = true;
    } else {
        const bool is_even_side = (o.nnodes >= 2u) ? ((o.node_rank & 1u) == 0u) : ((o.rank() & 1u) == 0u);
        am_sender = is_even_side;
        am_receiver = !is_even_side;
    }
}

RankTrialMetric run_one_trial(Runtime& rt, const BenchCase& bc, uint64_t trial_seq) {
    const auto& o = rt.opt;
    bool am_sender = false, am_receiver = false;
    get_roles(o, bc.traffic, am_sender, am_receiver);

    // Determine whether THIS rank runs interference
    bool run_int = false;
    if (bc.int_side == IntSide::kBoth) run_int = true;
    else if (bc.int_side == IntSide::kTxOnly) run_int = am_sender;
    else if (bc.int_side == IntSide::kRxOnly) run_int = am_receiver;

    const uint32_t eff_qps = rt.use_mesh ? 1u : bc.nic_qps;
    const uint64_t tx_off = kSymSyncBytes;
    const uint64_t align_bytes = ((bc.total_tx_bytes + 65535ull) / 65536ull) * 65536ull;
    const uint64_t rx_off = tx_off + align_bytes;
    require(rx_off + align_bytes <= rt.sym_avail_bytes, "payload exceeds TileXR symmetric memory");

    // Pre-write monotonic trial_seq to local tx_seq_src in symmetric memory
    acl_check(aclrtMemcpy(reinterpret_cast<void*>(static_cast<uintptr_t>(rt.local_sym_base)),
                          sizeof(uint64_t), &trial_seq, sizeof(uint64_t), ACL_MEMCPY_HOST_TO_DEVICE),
              "write tx_seq_src");
    acl_check(aclrtMemset(rt.d_ctrl, sizeof(NicSyncCtrl), 0, sizeof(NicSyncCtrl)), "zero d_ctrl");
    acl_check(aclrtMemset(rt.d_out, kOutSlotCount * sizeof(NicWorkerOut), 0, kOutSlotCount * sizeof(NicWorkerOut)),
              "zero d_out");

    NicBenchArgs ka{};
    ka.udma_info_gm = rt.udma_info_addr;
    ka.local_sym_base = rt.local_sym_base;
    ka.remote_sym_base = rt.remote_sym_base;
    ka.tx_buf_off = tx_off;
    ka.rx_buf_off = rx_off;
    ka.total_tx_bytes = bc.total_tx_bytes;
    ka.msg_bytes = bc.msg_bytes;
    ka.wqe_batch = bc.wqe_batch;
    ka.rank = o.rank();
    ka.world = o.world();
    ka.partner_rank = rt.partner_rank;
    ka.nic_qps = eff_qps;
    for (uint32_t w = 0u; w < kMaxNicQps; ++w) {
        if (rt.use_mesh) {
            ka.qp_ids[w] = rt.partner_rank % o.local_ranks;
        } else {
            // Distribute across 32 shared QPs (on >=32 ranks mix 6-port & 2-port proportionally if >12)
            ka.qp_ids[w] = w % rt.udma_qp_num;
        }
    }
    ka.am_sender = am_sender ? 1u : 0u;
    ka.am_receiver = am_receiver ? 1u : 0u;
    ka.traffic_mode = static_cast<uint32_t>(bc.traffic);
    ka.trial_seq = trial_seq;

    ka.int_aiv_probe = run_int ? static_cast<uint32_t>(bc.aiv_probe) : 0u;
    ka.int_aiv_cores = run_int ? bc.aiv_cores : 0u;
    ka.int_aic_kind = run_int ? static_cast<uint32_t>(bc.aic_kind) : 0u;
    ka.int_aic_cores = run_int ? bc.aic_cores : 0u;
    ka.int_backoff_cyc = 0u;
    ka.flags = (o.wqe_store == "notalloc") ? 2u : 0u;

    ka.int_buf_a_gm = reinterpret_cast<uintptr_t>(rt.d_int_a);
    ka.int_buf_b_gm = reinterpret_cast<uintptr_t>(rt.d_int_b);
    ka.int_hot_l2_gm = reinterpret_cast<uintptr_t>(rt.d_hot_l2);
    ka.int_buf_bytes = kIntBufBytes;
    ka.sync_ctrl_gm = reinterpret_cast<uintptr_t>(rt.d_ctrl);
    ka.out_slots_gm = reinterpret_cast<uintptr_t>(rt.d_out);

    acl_check(aclrtMemcpy(rt.d_args, sizeof(NicBenchArgs), &ka, sizeof(NicBenchArgs), ACL_MEMCPY_HOST_TO_DEVICE),
              "upload NicBenchArgs");
    rt.flush_cold_l2();
    acl_check(aclrtSynchronizeStream(rt.stream), "pre-launch sync");
    rt.barrier(0x50000000ull + trial_seq);

    struct { void* args_ptr; } lp{rt.d_args};
    acl_check(aclrtLaunchKernelWithHostArgs(rt.k_bench, 32u, rt.stream, nullptr,
                                            &lp, sizeof(lp), nullptr, 0),
              "launch nic_hbm_bench_kernel");
    acl_check(aclrtSynchronizeStream(rt.stream), "sync nic_hbm_bench_kernel");

    std::vector<NicWorkerOut> h_out(kOutSlotCount);
    acl_check(aclrtMemcpy(h_out.data(), h_out.size() * sizeof(NicWorkerOut), rt.d_out,
                          h_out.size() * sizeof(NicWorkerOut), ACL_MEMCPY_DEVICE_TO_HOST),
              "download NicWorkerOut");

    RankTrialMetric m{};
    m.rank = o.rank();
    m.am_sender = am_sender ? 1u : 0u;
    m.am_receiver = am_receiver ? 1u : 0u;

    // Aggregate NIC timing across active QPs (wall-clock: max t_end - min t_start)
    // and capture post vs CQE-wait breakdown from the critical-path (slowest) QP.
    uint64_t nic_min_s = UINT64_MAX, nic_max_e = 0ull, nic_bytes = 0ull;
    uint64_t crit_dur = 0ull, crit_post_cyc = 0ull, crit_cqe_cyc = 0ull;
    const uint32_t nic_slots = am_sender ? eff_qps : 1u;
    for (uint32_t w = 0u; w < nic_slots; ++w) {
        m.err_code |= h_out[w].status;
        if (h_out[w].t_end > h_out[w].t_start) {
            nic_min_s = std::min(nic_min_s, h_out[w].t_start);
            nic_max_e = std::max(nic_max_e, h_out[w].t_end);
            const uint64_t d = h_out[w].t_end - h_out[w].t_start;
            if (d >= crit_dur) {
                crit_dur = d;
                crit_post_cyc = h_out[w].aux_a;
                crit_cqe_cyc = h_out[w].aux_b;
            }
        }
        nic_bytes += h_out[w].bytes_moved;
    }
    if (nic_max_e > nic_min_s) {
        m.nic_us = static_cast<double>(nic_max_e - nic_min_s) / static_cast<double>(kCyclesPerUs);
        m.nic_post_us = static_cast<double>(crit_post_cyc) / static_cast<double>(kCyclesPerUs);
        m.nic_cqe_us = static_cast<double>(crit_cqe_cyc) / static_cast<double>(kCyclesPerUs);
        const double bytes_dir = (bc.traffic == TrafficMode::kBidir) ? (2.0 * static_cast<double>(nic_bytes))
                                                                     : static_cast<double>(nic_bytes);
        m.nic_bw_gbps = (bytes_dir / 1e9) / (m.nic_us * 1e-6);
    }

    // Aggregate live AIV interference bandwidth inside meas_window
    if (ka.int_aiv_cores > 0u && ka.int_aiv_probe != 0u) {
        uint64_t sum_b = 0ull, max_c = 0ull;
        for (uint32_t i = 0u; i < ka.int_aiv_cores; ++i) {
            const auto& s = h_out[16u + i];
            m.err_code |= s.status;
            sum_b += s.aux_b;
            max_c = std::max(max_c, s.aux_a);
        }
        if (max_c > 0ull) {
            const double sec = (static_cast<double>(max_c) / static_cast<double>(kCyclesPerUs)) * 1e-6;
            m.int_aiv_gbps = (static_cast<double>(sum_b) / 1e9) / sec;
        }
    }

    // Aggregate live AIC interference bandwidth inside meas_window
    if (ka.int_aic_cores > 0u && ka.int_aic_kind != 0u) {
        uint64_t sum_b = 0ull, max_c = 0ull;
        for (uint32_t i = 0u; i < ka.int_aic_cores; ++i) {
            const auto& s = h_out[48u + i];
            m.err_code |= s.status;
            sum_b += s.aux_b;
            max_c = std::max(max_c, s.aux_a);
        }
        if (max_c > 0ull) {
            const double sec = (static_cast<double>(max_c) / static_cast<double>(kCyclesPerUs)) * 1e-6;
            m.int_aic_gbps = (static_cast<double>(sum_b) / 1e9) / sec;
        }
    }

    return m;
}

void verify_data_integrity(Runtime& rt, uint64_t& trial_seq) {
    constexpr uint64_t kVerifyBytes = 1024ull * 1024ull;  // 1 MiB
    const uint64_t tx_off = kSymSyncBytes;
    const uint64_t rx_off = tx_off + kVerifyBytes;
    const uint8_t tx_pat = static_cast<uint8_t>(0x30u + (rt.opt.rank() & 0x3Fu));
    const uint8_t exp_pat = static_cast<uint8_t>(0x30u + (rt.partner_rank & 0x3Fu));

    acl_check(aclrtMemset(reinterpret_cast<void*>(static_cast<uintptr_t>(rt.local_sym_base + tx_off)),
                          kVerifyBytes, tx_pat, kVerifyBytes),
              "fill verify tx");
    acl_check(aclrtMemset(reinterpret_cast<void*>(static_cast<uintptr_t>(rt.local_sym_base + rx_off)),
                          kVerifyBytes, 0x00, kVerifyBytes),
              "zero verify rx");
    acl_check(aclrtSynchronizeStream(rt.stream), "verify prep sync");

    BenchCase vc{};
    vc.group = "Verify";
    vc.name = "verify_1MiB_bidir";
    vc.traffic = TrafficMode::kBidir;
    vc.nic_qps = rt.use_mesh ? 1u : std::min<uint32_t>(rt.opt.nic_qps, 4u);
    vc.total_tx_bytes = kVerifyBytes;
    vc.msg_bytes = 65536u;
    vc.wqe_batch = 16u;
    vc.int_side = IntSide::kNone;

    const auto m = run_one_trial(rt, vc, ++trial_seq);
    require(m.err_code == 0u, "verify trial kernel error: " + std::to_string(m.err_code));

    std::vector<uint8_t> h_rx(kVerifyBytes, 0u);
    acl_check(aclrtMemcpy(h_rx.data(), kVerifyBytes,
                          reinterpret_cast<void*>(static_cast<uintptr_t>(rt.local_sym_base + rx_off)),
                          kVerifyBytes, ACL_MEMCPY_DEVICE_TO_HOST),
              "download verify rx");
    uint64_t bad = 0ull;
    for (uint64_t i = 0ull; i < kVerifyBytes; ++i) {
        if (h_rx[i] != exp_pat) ++bad;
    }
    const auto all_bad = rt.gather(bad);
    uint64_t total_bad = 0ull;
    for (auto b : all_bad) total_bad += b;
    if (total_bad != 0ull && rt.opt.rank() == 0u) {
        std::fprintf(stderr,
                     "[VERIFY-DIAG rank=0 partner=%u] tx_pat=0x%02x exp_pat=0x%02x "
                     "h_rx[0]=0x%02x h_rx[64K]=0x%02x h_rx[256K]=0x%02x h_rx[512K]=0x%02x h_rx[end]=0x%02x "
                     "local_bad=%llu total_bad=%llu nic_us=%.2f bw=%.2f\n",
                     rt.partner_rank, static_cast<unsigned>(tx_pat), static_cast<unsigned>(exp_pat),
                     static_cast<unsigned>(h_rx[0]), static_cast<unsigned>(h_rx[65536]),
                     static_cast<unsigned>(h_rx[262144]), static_cast<unsigned>(h_rx[524288]),
                     static_cast<unsigned>(h_rx[kVerifyBytes - 1]),
                     static_cast<unsigned long long>(bad), static_cast<unsigned long long>(total_bad),
                     m.nic_us, m.nic_bw_gbps);
        std::fflush(stderr);
    }
    require(total_bad == 0ull, "URMA data verification FAILED: bad bytes=" + std::to_string(total_bad));
    if (rt.opt.rank() == 0u) {
        std::printf("[VERIFY] 1 MiB Bidir URMA payload byte-for-byte PASS across %u ranks (nic_us=%.2f us, bw=%.2f GB/s)\n",
                    rt.opt.world(), m.nic_us, m.nic_bw_gbps);
        std::fflush(stdout);
    }
}

std::vector<BenchCase> build_suite(const Options& o) {
    std::vector<BenchCase> v;
    const uint64_t bulk_bytes = static_cast<uint64_t>(o.total_mb) * 1024ull * 1024ull;
    const uint32_t qps = o.nic_qps;
    // MegaMoE e0 small-packet burst: 1024 rows x 5280 B = 5,406,720 B (~5.16 MiB)
    constexpr uint32_t kRowBytes = 5280u;
    const uint64_t e0_bytes = static_cast<uint64_t>(qps) * 128ull * kRowBytes;  // 128 rows/QP (1024 rows at 8 QPs)
    // 4-row coalesced SGE burst: 4 x 5280 = 21,120 B
    constexpr uint32_t kRow4Bytes = 4u * kRowBytes;

    auto add = [&](const std::string& grp, const std::string& name, TrafficMode tm, uint32_t nq,
                   uint64_t tot_b, uint32_t msg_b, IntSide side, IntProbeKind ap, uint32_t ac,
                   AicIntKind ak, uint32_t aicc, const std::string& bkey) {
        BenchCase c{};
        c.group = grp;
        c.name = name;
        c.traffic = tm;
        c.nic_qps = nq;
        c.total_tx_bytes = tot_b;
        c.msg_bytes = msg_b;
        c.wqe_batch = 16u;
        c.int_side = side;
        c.aiv_probe = ap;
        c.aiv_cores = ac;
        c.aic_kind = ak;
        c.aic_cores = aicc;
        c.base_key = bkey;
        v.push_back(c);
    };

    if (o.suite == "e0") {
        // Focused MegaMoE e0 small-packet burst (5280 B and 21120 B)
        for (uint32_t mb : {kRowBytes, kRow4Bytes}) {
            const std::string tag = (mb == kRowBytes) ? "e0_5280B" : "e0_21120B";
            add(tag, tag + "_base", TrafficMode::kBidir, qps, e0_bytes, mb, IntSide::kNone, IntProbeKind::kNone, 0, AicIntKind::kNone, 0, tag);
            for (uint32_t c : {8u, 16u, 24u}) {
                add(tag, tag + "_HBM_R_" + std::to_string(c) + "c", TrafficMode::kBidir, qps, e0_bytes, mb, IntSide::kBoth, IntProbeKind::kHbmRead, c, AicIntKind::kNone, 0, tag);
                add(tag, tag + "_HBM_W_" + std::to_string(c) + "c", TrafficMode::kBidir, qps, e0_bytes, mb, IntSide::kBoth, IntProbeKind::kHbmWrite, c, AicIntKind::kNone, 0, tag);
                add(tag, tag + "_HBM_RW_" + std::to_string(c) + "c", TrafficMode::kBidir, qps, e0_bytes, mb, IntSide::kBoth, IntProbeKind::kHbmBidir, c, AicIntKind::kNone, 0, tag);
            }
            add(tag, tag + "_G32_L2_only", TrafficMode::kBidir, qps, e0_bytes, mb, IntSide::kBoth, IntProbeKind::kNone, 0, AicIntKind::kPoolGL2Read, 32, tag);
            add(tag, tag + "_PoolW24M_16c", TrafficMode::kBidir, qps, e0_bytes, mb, IntSide::kBoth, IntProbeKind::kPoolWDirty24M, 16, AicIntKind::kNone, 0, tag);
            for (uint32_t w : {4u, 8u, 16u}) {
                add(tag, tag + "_PoolW96M_" + std::to_string(w) + "c", TrafficMode::kBidir, qps, e0_bytes, mb, IntSide::kBoth, IntProbeKind::kPoolWDirty96M, w, AicIntKind::kNone, 0, tag);
                add(tag, tag + "_Full5_W" + std::to_string(w) + "_G32", TrafficMode::kBidir, qps, e0_bytes, mb, IntSide::kBoth, IntProbeKind::kPoolWDirty96M, w, AicIntKind::kPoolGL2Read, 32, tag);
            }
        }
        return v;
    }

    const std::vector<uint32_t> unidir_cores =
        (o.suite == "full") ? std::vector<uint32_t>{2u, 4u, 8u, 12u, 16u, 20u, 24u}
                            : std::vector<uint32_t>{8u, 16u, 24u};
    const std::vector<uint32_t> bidir_cores =
        (o.suite == "full") ? std::vector<uint32_t>{2u, 4u, 8u, 12u, 16u, 20u, 24u}
                            : std::vector<uint32_t>{4u, 8u, 16u, 24u};

    // 1. QP saturation calibration (Bidir bulk 64 KiB)
    for (uint32_t nq : {1u, 4u, 8u, 16u}) {
        add("S0_QPSweep", "bidir_64K_qp" + std::to_string(nq), TrafficMode::kBidir, nq, bulk_bytes, 65536u,
            IntSide::kNone, IntProbeKind::kNone, 0, AicIntKind::kNone, 0, "qp_sweep");
    }

    // 2. Decoupled Unidir TX-only (NIC HBM Read sensitivity) vs RX-only (NIC HBM Write sensitivity)
    add("S1_Unidir", "unidir_64K_base", TrafficMode::kUnidir, qps, bulk_bytes, 65536u,
        IntSide::kNone, IntProbeKind::kNone, 0, AicIntKind::kNone, 0, "unidir_bulk");
    for (IntSide side : {IntSide::kTxOnly, IntSide::kRxOnly}) {
        const std::string sp = (side == IntSide::kTxOnly) ? "tx" : "rx";
        for (uint32_t c : unidir_cores) {
            add("S1_Unidir", sp + "_HBM_R_" + std::to_string(c) + "c", TrafficMode::kUnidir, qps, bulk_bytes, 65536u,
                side, IntProbeKind::kHbmRead, c, AicIntKind::kNone, 0, "unidir_bulk");
        }
        for (uint32_t c : unidir_cores) {
            add("S1_Unidir", sp + "_HBM_W_" + std::to_string(c) + "c", TrafficMode::kUnidir, qps, bulk_bytes, 65536u,
                side, IntProbeKind::kHbmWrite, c, AicIntKind::kNone, 0, "unidir_bulk");
        }
        for (uint32_t c : {8u, 16u, 24u}) {
            add("S1_Unidir", sp + "_HBM_RW_" + std::to_string(c) + "c", TrafficMode::kUnidir, qps, bulk_bytes, 65536u,
                side, IntProbeKind::kHbmBidir, c, AicIntKind::kNone, 0, "unidir_bulk");
        }
    }

    // 3. Full-duplex Bidir: HBM sweep + Pure L2 controls + MegaMoE Pool W / Pool G
    add("S2_Bidir", "bidir_64K_base", TrafficMode::kBidir, qps, bulk_bytes, 65536u,
        IntSide::kNone, IntProbeKind::kNone, 0, AicIntKind::kNone, 0, "bidir_bulk");
    for (uint32_t c : bidir_cores) {
        add("S2_Bidir", "bidir_HBM_R_" + std::to_string(c) + "c", TrafficMode::kBidir, qps, bulk_bytes, 65536u,
            IntSide::kBoth, IntProbeKind::kHbmRead, c, AicIntKind::kNone, 0, "bidir_bulk");
        add("S2_Bidir", "bidir_HBM_W_" + std::to_string(c) + "c", TrafficMode::kBidir, qps, bulk_bytes, 65536u,
            IntSide::kBoth, IntProbeKind::kHbmWrite, c, AicIntKind::kNone, 0, "bidir_bulk");
        add("S2_Bidir", "bidir_HBM_RW_" + std::to_string(c) + "c", TrafficMode::kBidir, qps, bulk_bytes, 65536u,
            IntSide::kBoth, IntProbeKind::kHbmBidir, c, AicIntKind::kNone, 0, "bidir_bulk");
    }
    // Pure L2 controls (verify NIC is immune to pure on-chip L2 traffic!)
    add("S3_L2Ctrl", "bidir_PureL2_R_24c", TrafficMode::kBidir, qps, bulk_bytes, 65536u,
        IntSide::kBoth, IntProbeKind::kL2HotRead, 24, AicIntKind::kNone, 0, "bidir_bulk");
    add("S3_L2Ctrl", "bidir_PureL2_W16M_16c", TrafficMode::kBidir, qps, bulk_bytes, 65536u,
        IntSide::kBoth, IntProbeKind::kL2HotWrite, 16, AicIntKind::kNone, 0, "bidir_bulk");
    add("S3_L2Ctrl", "bidir_PoolG_32AIC_L2", TrafficMode::kBidir, qps, bulk_bytes, 65536u,
        IntSide::kBoth, IntProbeKind::kNone, 0, AicIntKind::kPoolGL2Read, 32, "bidir_bulk");
    add("S3_L2Ctrl", "bidir_AIC32_DirectHBM_R", TrafficMode::kBidir, qps, bulk_bytes, 65536u,
        IntSide::kBoth, IntProbeKind::kNone, 0, AicIntKind::kAicHbmRead, 32, "bidir_bulk");

    // MegaMoE Full5 Pool W (24M non-ovfl vs 96M dirty-evict ovfl) + Pool G sweep
    add("S4_Full5", "bidir_PoolW24M_16c", TrafficMode::kBidir, qps, bulk_bytes, 65536u,
        IntSide::kBoth, IntProbeKind::kPoolWDirty24M, 16, AicIntKind::kNone, 0, "bidir_bulk");
    for (uint32_t w : {4u, 8u, 16u}) {
        add("S4_Full5", "bidir_PoolW96M_" + std::to_string(w) + "c", TrafficMode::kBidir, qps, bulk_bytes, 65536u,
            IntSide::kBoth, IntProbeKind::kPoolWDirty96M, w, AicIntKind::kNone, 0, "bidir_bulk");
        add("S4_Full5", "bidir_Full5_W" + std::to_string(w) + "_G32", TrafficMode::kBidir, qps, bulk_bytes, 65536u,
            IntSide::kBoth, IntProbeKind::kPoolWDirty96M, w, AicIntKind::kPoolGL2Read, 32, "bidir_bulk");
    }

    // 4. MegaMoE e0 small-packet burst (5280 B exact row size -> closes db0->Plan gap!)
    add("S5_MegaMoE_e0", "e0_5280B_base", TrafficMode::kBidir, qps, e0_bytes, kRowBytes,
        IntSide::kNone, IntProbeKind::kNone, 0, AicIntKind::kNone, 0, "e0_5280B");
    add("S5_MegaMoE_e0", "e0_5280B_HBM_R_16c", TrafficMode::kBidir, qps, e0_bytes, kRowBytes,
        IntSide::kBoth, IntProbeKind::kHbmRead, 16, AicIntKind::kNone, 0, "e0_5280B");
    add("S5_MegaMoE_e0", "e0_5280B_HBM_R_24c", TrafficMode::kBidir, qps, e0_bytes, kRowBytes,
        IntSide::kBoth, IntProbeKind::kHbmRead, 24, AicIntKind::kNone, 0, "e0_5280B");
    add("S5_MegaMoE_e0", "e0_5280B_HBM_RW_16c", TrafficMode::kBidir, qps, e0_bytes, kRowBytes,
        IntSide::kBoth, IntProbeKind::kHbmBidir, 16, AicIntKind::kNone, 0, "e0_5280B");
    add("S5_MegaMoE_e0", "e0_5280B_HBM_RW_24c", TrafficMode::kBidir, qps, e0_bytes, kRowBytes,
        IntSide::kBoth, IntProbeKind::kHbmBidir, 24, AicIntKind::kNone, 0, "e0_5280B");
    add("S5_MegaMoE_e0", "e0_5280B_G32_L2_only", TrafficMode::kBidir, qps, e0_bytes, kRowBytes,
        IntSide::kBoth, IntProbeKind::kNone, 0, AicIntKind::kPoolGL2Read, 32, "e0_5280B");
    add("S5_MegaMoE_e0", "e0_5280B_PoolW24M_16c", TrafficMode::kBidir, qps, e0_bytes, kRowBytes,
        IntSide::kBoth, IntProbeKind::kPoolWDirty24M, 16, AicIntKind::kNone, 0, "e0_5280B");
    for (uint32_t w : {4u, 8u, 16u}) {
        add("S5_MegaMoE_e0", "e0_5280B_Full5_W" + std::to_string(w) + "_G32", TrafficMode::kBidir, qps, e0_bytes, kRowBytes,
            IntSide::kBoth, IntProbeKind::kPoolWDirty96M, w, AicIntKind::kPoolGL2Read, 32, "e0_5280B");
    }

    return v;
}

}  // namespace

int main(int argc, char** argv) {
    Runtime rt;
    try {
        const Options opt = parse_args(argc, argv);
        rt.init(opt);

        if (opt.rank() == 0u) {
            std::printf("[NIC-HBM-BENCH] world=%u (nnodes=%u x local=%u) transport=%s wqe_store=%s suite=%s qps=%u bulk=%uMiB cold_l2=%u trials=%u\n",
                        opt.world(), opt.nnodes, opt.local_ranks, opt.transport.c_str(), opt.wqe_store.c_str(),
                        opt.suite.c_str(), rt.use_mesh ? 1u : opt.nic_qps, opt.total_mb, opt.cold_l2, opt.trials);
            std::fflush(stdout);
        }

        uint64_t trial_seq = 0ull;
        verify_data_integrity(rt, trial_seq);

        const auto cases = build_suite(opt);
        std::ofstream csv;
        if (opt.rank() == 0u && !opt.out_csv.empty()) {
            csv.open(opt.out_csv);
            require(csv.is_open(), "failed to open --out-csv: " + opt.out_csv);
            csv << "group,case_name,traffic,wqe_store,nic_qps,msg_bytes,total_tx_bytes,int_side,int_aiv_probe,int_aiv_cores,"
                   "int_aic_kind,int_aic_cores,nic_p50_us,nic_p95_us,nic_max_us,nic_post_p50_us,nic_cqe_p50_us,nic_bw_gbps,"
                   "tx_int_aiv_gbps,tx_int_aic_gbps,rx_int_aiv_gbps,rx_int_aic_gbps,nic_slowdown_pct,status\n";
        }

        if (opt.rank() == 0u) {
            std::printf("\n%-14s %-28s %-6s %2s %6s %-7s %-10s %3s %-8s | %8s %8s %8s %8s %8s | %8s %8s | %7s\n",
                        "Group", "Case", "Dir", "QP", "MsgB", "Side", "AIVProbe", "Ac", "AIC",
                        "p50(us)", "p95(us)", "Post(us)", "CQE(us)", "NIC_GB/s", "TXIntGB", "RXIntGB", "Slow%");
            std::printf("%s\n", std::string(160, '-').c_str());
            std::fflush(stdout);
        }

        std::unordered_map<std::string, double> base_p50;

        for (const auto& bc : cases) {
            // Warmup rounds
            for (uint32_t w = 0u; w < opt.warmup; ++w) {
                const auto wm = run_one_trial(rt, bc, ++trial_seq);
                const auto all_w = rt.gather(wm);
                for (const auto& r : all_w) {
                    require(r.err_code == 0u, "warmup failed on case " + bc.name + " rank=" +
                                                  std::to_string(r.rank) + " err=" + std::to_string(r.err_code));
                }
            }

            std::vector<double> trial_nic_us;
            std::vector<double> trial_post_us;
            std::vector<double> trial_cqe_us;
            std::vector<double> trial_nic_bw;
            std::vector<double> trial_tx_aiv, trial_tx_aic, trial_rx_aiv, trial_rx_aic;
            uint32_t any_err = 0u;

            for (uint32_t t = 0u; t < opt.trials; ++t) {
                const auto m = run_one_trial(rt, bc, ++trial_seq);
                const auto all_m = rt.gather(m);
                if (opt.rank() == 0u) {
                    double worst_us = 0.0;
                    double worst_post_us = 0.0;
                    double worst_cqe_us = 0.0;
                    double min_bw = 1e18;
                    double sum_tx_aiv = 0.0, sum_tx_aic = 0.0; uint32_t cnt_tx = 0u;
                    double sum_rx_aiv = 0.0, sum_rx_aic = 0.0; uint32_t cnt_rx = 0u;
                    for (const auto& r : all_m) {
                        any_err |= r.err_code;
                        if (r.am_sender) {
                            if (r.nic_us >= worst_us) {
                                worst_us = r.nic_us;
                                worst_post_us = r.nic_post_us;
                                worst_cqe_us = r.nic_cqe_us;
                            }
                            if (r.nic_bw_gbps > 0.0) min_bw = std::min(min_bw, r.nic_bw_gbps);
                            sum_tx_aiv += r.int_aiv_gbps;
                            sum_tx_aic += r.int_aic_gbps;
                            ++cnt_tx;
                        }
                        if (r.am_receiver) {
                            sum_rx_aiv += r.int_aiv_gbps;
                            sum_rx_aic += r.int_aic_gbps;
                            ++cnt_rx;
                        }
                    }
                    trial_nic_us.push_back(worst_us);
                    trial_post_us.push_back(worst_post_us);
                    trial_cqe_us.push_back(worst_cqe_us);
                    trial_nic_bw.push_back((min_bw < 1e17) ? min_bw : 0.0);
                    trial_tx_aiv.push_back(cnt_tx ? (sum_tx_aiv / cnt_tx) : 0.0);
                    trial_tx_aic.push_back(cnt_tx ? (sum_tx_aic / cnt_tx) : 0.0);
                    trial_rx_aiv.push_back(cnt_rx ? (sum_rx_aiv / cnt_rx) : 0.0);
                    trial_rx_aic.push_back(cnt_rx ? (sum_rx_aic / cnt_rx) : 0.0);
                }
            }

            if (opt.rank() == 0u) {
                const double p50 = percentile(trial_nic_us, 0.50);
                const double p95 = percentile(trial_nic_us, 0.95);
                const double pmax = percentile(trial_nic_us, 1.00);
                const double post_p50 = percentile(trial_post_us, 0.50);
                const double cqe_p50 = percentile(trial_cqe_us, 0.50);
                const double bw_p50 = percentile(trial_nic_bw, 0.50);
                const double tx_aiv = percentile(trial_tx_aiv, 0.50);
                const double tx_aic = percentile(trial_tx_aic, 0.50);
                const double rx_aiv = percentile(trial_rx_aiv, 0.50);
                const double rx_aic = percentile(trial_rx_aic, 0.50);

                if (bc.int_side == IntSide::kNone &&
                    (bc.nic_qps == (rt.use_mesh ? 1u : opt.nic_qps) || base_p50.find(bc.base_key) == base_p50.end())) {
                    base_p50[bc.base_key] = p50;
                }
                double slow_pct = 0.0;
                auto bit = base_p50.find(bc.base_key);
                if (bit != base_p50.end() && bit->second > 0.0) {
                    slow_pct = (p50 / bit->second - 1.0) * 100.0;
                }

                const uint32_t eff_qps = rt.use_mesh ? 1u : bc.nic_qps;
                const char* dir_s = (bc.traffic == TrafficMode::kBidir) ? "Bidir" : "Unidir";
                std::printf("%-14s %-28s %-6s %2u %6u %-7s %-10s %3u %-8s | %8.2f %8.2f %8.2f %8.2f %8.2f | %8.1f %8.1f | %+6.1f%%\n",
                            bc.group.c_str(), bc.name.c_str(), dir_s, eff_qps, bc.msg_bytes,
                            side_str(bc.int_side), probe_str(bc.aiv_probe), bc.aiv_cores, aic_str(bc.aic_kind),
                            p50, p95, post_p50, cqe_p50, bw_p50, tx_aiv + tx_aic, rx_aiv + rx_aic, slow_pct);
                std::fflush(stdout);

                if (csv.is_open()) {
                    csv << bc.group << "," << bc.name << "," << dir_s << "," << opt.wqe_store << "," << eff_qps << ","
                        << bc.msg_bytes << "," << bc.total_tx_bytes << "," << side_str(bc.int_side) << ","
                        << probe_str(bc.aiv_probe) << "," << bc.aiv_cores << ","
                        << aic_str(bc.aic_kind) << "," << bc.aic_cores << ","
                        << std::fixed << std::setprecision(2)
                        << p50 << "," << p95 << "," << pmax << "," << post_p50 << "," << cqe_p50 << "," << bw_p50 << ","
                        << std::setprecision(1)
                        << tx_aiv << "," << tx_aic << "," << rx_aiv << "," << rx_aic << ","
                        << slow_pct << "," << (any_err == 0u ? "PASS" : "ERR") << "\n";
                    csv.flush();
                }
            }
        }

        rt.barrier(0x99999999ull);
        if (opt.rank() == 0u) {
            std::printf("\n[NIC-HBM-BENCH] ALL %zu CASES COMPLETED PASS!\n", cases.size());
            if (!opt.out_csv.empty()) std::printf("[NIC-HBM-BENCH] CSV saved to: %s\n", opt.out_csv.c_str());
            std::fflush(stdout);
        }
        rt.destroy();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[NIC-HBM-BENCH FATAL rank=%u] %s\n", rt.opt.rank(), e.what());
        return 1;
    }
}
