// Copyright (c) 2026, DeepGEMM Ascend contributors.
// Standalone Ascend A5 multi-rank (R=8 / R=16 / R=32 / R=64) Dispatch pool verification &
// benchmark harness supporting:
//   - --backend mte  : HCCL UBMEM symmetric workspace (CommBackend::kMte, direct|push)
//   - --backend urma : TileXR shared-QP Fast-WQE (CommBackend::kTileXrUrma via libtile-comm.so)
//
/*
Compile inside Ascend A5 container (CANN 9.3.0):
  /usr/bin/g++ -O2 -std=c++20 -pthread -Ideep_gemm/include -I$ASCEND_HOME_PATH/include \
    -L$ASCEND_HOME_PATH/lib64 -Wl,-rpath,$ASCEND_HOME_PATH/lib64 \
    tests/megamoe_pooled/dispatch_multirank_host.cpp -lascendcl -lhccl -ldl -o dispatch_multirank_host

Run (one process per rank):
  ./dispatch_multirank_host <dispatch_snapshot.o> <master_ip> <master_port> <world_size> <rank> <local_dev> \
    [N_D=8] [T_max=256] [--backend mte|urma] [--intra-node mte|urma|auto] [--urma-min-bs 512] \
    [--tilexr-prefix <dir>] [--tilexr-domain 40] [--batch-metadata 0|1] [--split32 0|1] \
    [--send-order flat|out_fm_first|in_first] [--rank-cq 0|1] [--clock-align 0|1] [--clock-align-lead-us 50000]
*/

#include <arpa/inet.h>
#include <dlfcn.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <acl/acl.h>
#include <hccl/hccl.h>
#include <hccl/hccl_comm.h>
#include <hccl/hccl_rank_graph.h>
#include <hccl/hccl_res.h>
#include <hcomm/hcomm_res.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <deep_gemm/clock_align.hpp>
#include <deep_gemm/megamoe_pooled/common.hpp>
#include <deep_gemm/megamoe_pooled/dispatch/channel_policy.hpp>
#include <deep_gemm/megamoe_pooled/dispatch/config.hpp>
#include <deep_gemm/megamoe_pooled/dispatch/trace.hpp>

using namespace deep_gemm::megamoe_pooled;
using namespace deep_gemm::megamoe_pooled::dispatch;
namespace clock_align = deep_gemm::clock_align;

#define ACL_CHECK(expr)                                                                               \
    do {                                                                                              \
        aclError _err = (expr);                                                                       \
        if (_err != ACL_SUCCESS) {                                                                    \
            const char* _msg = aclGetRecentErrMsg();                                                  \
            std::fprintf(stderr, "[rank %u] ACL error %d at %s:%d: %s\n%s\n", g_rank, int(_err),      \
                         __FILE__, __LINE__, #expr, _msg ? _msg : "");                                \
            std::exit(1);                                                                             \
        }                                                                                             \
    } while (0)

#define HCCL_CHECK(expr)                                                                              \
    do {                                                                                              \
        HcclResult _res = (expr);                                                                     \
        if (_res != HCCL_SUCCESS) {                                                                   \
            std::fprintf(stderr, "[rank %u] HCCL error %d (%s) at %s:%d: %s\n", g_rank, int(_res),    \
                         HcclGetErrorString(_res), __FILE__, __LINE__, #expr);                        \
            std::exit(1);                                                                             \
        }                                                                                             \
    } while (0)

namespace {

uint32_t g_rank = 0u;
constexpr uint32_t kH = 5120u;
constexpr uint32_t kI = 2304u;
constexpr uint32_t kP = 6u;
constexpr uint32_t kL = 6u;  // local experts per rank -> E = 6 * R (384 at R=64)
constexpr uint32_t kF = 1u;

bool send_all(int fd, const void* buf, size_t len) {
    const auto* p = static_cast<const uint8_t*>(buf);
    while (len > 0u) {
        ssize_t n = ::send(fd, p, len, 0);
        if (n <= 0) return false;
        p += n;
        len -= static_cast<size_t>(n);
    }
    return true;
}

bool recv_all(int fd, void* buf, size_t len) {
    auto* p = static_cast<uint8_t*>(buf);
    while (len > 0u) {
        ssize_t n = ::recv(fd, p, len, 0);
        if (n <= 0) return false;
        p += n;
        len -= static_cast<size_t>(n);
    }
    return true;
}

struct TcpCoord {
    uint32_t world = 1u;
    uint32_t rank = 0u;
    int listen_fd = -1;
    std::vector<int> peer_fds;  // rank 0: [0..world-2]
    int master_fd = -1;         // rank > 0

    void init(const char* master_ip, int port, uint32_t w, uint32_t r) {
        world = w;
        rank = r;
        if (world <= 1u) return;
        if (rank == 0u) {
            listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
            int opt = 1;
            ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
            sockaddr_in addr{};
            addr.sin_family = AF_INET;
            addr.sin_addr.s_addr = INADDR_ANY;
            addr.sin_port = htons(static_cast<uint16_t>(port));
            if (::bind(listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
                ::listen(listen_fd, static_cast<int>(world * 2u)) != 0) {
                std::perror("tcp bind/listen");
                std::exit(2);
            }
            peer_fds.resize(world - 1u, -1);
            for (uint32_t i = 0u; i + 1u < world; ++i) {
                int cfd = ::accept(listen_fd, nullptr, nullptr);
                if (cfd < 0) {
                    std::perror("tcp accept");
                    std::exit(2);
                }
                uint32_t peer_r = 0u;
                if (!recv_all(cfd, &peer_r, sizeof(peer_r)) || peer_r == 0u || peer_r >= world) {
                    std::fprintf(stderr, "bad peer handshake %u\n", peer_r);
                    std::exit(2);
                }
                peer_fds[peer_r - 1u] = cfd;
            }
        } else {
            sockaddr_in addr{};
            addr.sin_family = AF_INET;
            addr.sin_port = htons(static_cast<uint16_t>(port));
            ::inet_pton(AF_INET, master_ip, &addr.sin_addr);
            for (int attempt = 0; attempt < 200; ++attempt) {
                master_fd = ::socket(AF_INET, SOCK_STREAM, 0);
                if (::connect(master_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) break;
                ::close(master_fd);
                master_fd = -1;
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            if (master_fd < 0) {
                std::fprintf(stderr, "[rank %u] failed to connect %s:%d\n", rank, master_ip, port);
                std::exit(2);
            }
            if (!send_all(master_fd, &rank, sizeof(rank))) std::exit(2);
        }
    }

    void bcast(void* data, size_t len) {
        if (world <= 1u) return;
        if (rank == 0u) {
            for (int fd : peer_fds) {
                if (!send_all(fd, data, len)) std::exit(2);
            }
        } else {
            if (!recv_all(master_fd, data, len)) std::exit(2);
        }
    }

    void barrier() {
        if (world <= 1u) return;
        uint32_t tok = 0xCAFEBABEu;
        if (rank == 0u) {
            for (int fd : peer_fds) {
                uint32_t x = 0u;
                if (!recv_all(fd, &x, sizeof(x))) std::exit(2);
            }
            for (int fd : peer_fds) {
                if (!send_all(fd, &tok, sizeof(tok))) std::exit(2);
            }
        } else {
            if (!send_all(master_fd, &tok, sizeof(tok))) std::exit(2);
            uint32_t x = 0u;
            if (!recv_all(master_fd, &x, sizeof(x))) std::exit(2);
        }
    }

    double reduce_max(double val) {
        if (world <= 1u) return val;
        if (rank == 0u) {
            double mx = val;
            for (int fd : peer_fds) {
                double x = 0.0;
                if (!recv_all(fd, &x, sizeof(x))) std::exit(2);
                if (x > mx) mx = x;
            }
            return mx;
        } else {
            if (!send_all(master_fd, &val, sizeof(val))) std::exit(2);
            return val;
        }
    }

    uint32_t reduce_sum_u32(uint32_t val) {
        if (world <= 1u) return val;
        if (rank == 0u) {
            uint32_t s = val;
            for (int fd : peer_fds) {
                uint32_t x = 0u;
                if (!recv_all(fd, &x, sizeof(x))) std::exit(2);
                s += x;
            }
            return s;
        } else {
            if (!send_all(master_fd, &val, sizeof(val))) std::exit(2);
            return val;
        }
    }

    double reduce_sum_double(double val) {
        if (world <= 1u) return val;
        if (rank == 0u) {
            double s = val;
            for (int fd : peer_fds) {
                double x = 0.0;
                if (!recv_all(fd, &x, sizeof(x))) std::exit(2);
                s += x;
            }
            return s;
        } else {
            if (!send_all(master_fd, &val, sizeof(val))) std::exit(2);
            return val;
        }
    }

    void allgather_i64(const int64_t* send, int64_t* recv, size_t count) {
        const size_t bytes = count * sizeof(int64_t);
        if (world <= 1u) {
            std::memcpy(recv, send, bytes);
            return;
        }
        if (rank == 0u) {
            std::memcpy(recv, send, bytes);
            for (uint32_t i = 0u; i + 1u < world; ++i) {
                if (!recv_all(peer_fds[i], recv + static_cast<size_t>(i + 1u) * count, bytes)) std::exit(2);
            }
            for (int fd : peer_fds) {
                if (!send_all(fd, recv, bytes * world)) std::exit(2);
            }
        } else {
            if (!send_all(master_fd, send, bytes)) std::exit(2);
            if (!recv_all(master_fd, recv, bytes * world)) std::exit(2);
        }
    }

    void close_all() {
        for (int fd : peer_fds) if (fd >= 0) ::close(fd);
        if (listen_fd >= 0) ::close(listen_fd);
        if (master_fd >= 0) ::close(master_fd);
    }
};

constexpr uint64_t kCyclesPerUs = 1000ull;

bool estimate_clock_offset(const int64_t* rows, int64_t& out_offset, int64_t& out_err_bound) {
    bool found = false;
    uint32_t valid_cnt = 0u;
    int64_t best_rtt = 0;
    int64_t best_off = 0;
    for (uint32_t i = 0u; i < clock_align::kSamples; ++i) {
        const int64_t t0 = rows[i * clock_align::kSampleWords + 0u];
        const int64_t t1 = rows[i * clock_align::kSampleWords + 1u];
        const int64_t t2 = rows[i * clock_align::kSampleWords + 2u];
        const int64_t t3 = rows[i * clock_align::kSampleWords + 3u];
        if (t0 <= 0 || t1 <= 0 || t2 <= 0 || t3 <= 0 || t3 < t0 || t2 < t1) continue;
        const int64_t rtt = (t3 - t0) - (t2 - t1);
        if (rtt >= 0) {
            const int64_t off = (t1 - t0) + (t2 - t3);
            ++valid_cnt;
            if (!found || rtt < best_rtt) {
                found = true;
                best_rtt = rtt;
                best_off = off;
            }
        }
    }
    const uint32_t last = (clock_align::kSamples - 1u) * clock_align::kSampleWords;
    if (!found || valid_cnt * 4u < clock_align::kSamples * 3u ||
        rows[last + 0u] <= 0 || rows[last + 1u] <= 0 || rows[last + 2u] <= 0 || rows[last + 3u] <= 0) {
        return false;
    }
    out_offset = (best_off >= 0) ? (best_off / 2) : -((-best_off) / 2);
    out_err_bound = (best_rtt + 1) / 2;
    return true;
}

uint8_t expected_x_byte(uint32_t src_rank, uint32_t token, uint32_t col) {
    return static_cast<uint8_t>(((src_rank + 1u) * 37u + (token + 1u) * 17u + col * 3u) & 0xffu);
}

int16_t expected_sf_word(uint32_t src_rank, uint32_t token, uint32_t col) {
    return static_cast<int16_t>((((src_rank & 0x3fu) << 9) ^ ((token & 0x7fu) << 2) ^ (col & 0x3u)) | 1);
}

bool acquire_ubmem_peers(
    HcclComm comm, void* local_buf, uint64_t num_bytes, uint32_t rank, uint32_t world,
    std::vector<uint64_t>& peer_ptrs
) {
    peer_ptrs.assign(world, 0ull);
    peer_ptrs[rank] = reinterpret_cast<uint64_t>(local_buf);
    if (world == 1u) return true;

    CommMem memory{};
    memory.type = COMM_MEM_TYPE_DEVICE;
    memory.addr = local_buf;
    memory.size = num_bytes;
    const std::string tag = "dg_pooled_dispatch_ws";
    HcclMemHandle mem_handle = nullptr;
    HCCL_CHECK(HcclCommMemReg(comm, tag.c_str(), &memory, &mem_handle));

    uint32_t* layers = nullptr;
    uint32_t num_layers = 0u;
    HCCL_CHECK(HcclRankGraphGetLayers(comm, &layers, &num_layers));
    if (num_layers == 0u || layers == nullptr) {
        std::fprintf(stderr, "[rank %u] HcclRankGraphGetLayers returned 0 layers\n", rank);
        return false;
    }

    // Try layer 1 first (inter-node + intra-node UBMEM on A5), fallback to layer 0
    std::vector<HcclChannelDesc> descs;
    descs.reserve(world - 1u);
    for (uint32_t peer = 0u; peer < world; ++peer) {
        if (peer == rank) continue;
        bool found_link = false;
        for (int li = static_cast<int>(num_layers) - 1; li >= 0 && !found_link; --li) {
            CommLink* links = nullptr;
            uint32_t num_links = 0u;
            if (HcclRankGraphGetLinks(comm, layers[li], rank, peer, &links, &num_links) != HCCL_SUCCESS) continue;
            for (uint32_t k = 0u; k < num_links; ++k) {
                if (links[k].linkAttr.linkProtocol != COMM_PROTOCOL_UB_MEM) continue;
                HcclChannelDesc d{};
                HCCL_CHECK(HcclChannelDescInit(&d, 1));
                d.remoteRank = peer;
                d.channelProtocol = links[k].linkAttr.linkProtocol;
                d.localEndpoint.protocol = links[k].srcEndpointDesc.protocol;
                d.localEndpoint.commAddr = links[k].srcEndpointDesc.commAddr;
                d.localEndpoint.loc = links[k].srcEndpointDesc.loc;
                d.remoteEndpoint.protocol = links[k].dstEndpointDesc.protocol;
                d.remoteEndpoint.commAddr = links[k].dstEndpointDesc.commAddr;
                d.remoteEndpoint.loc = links[k].dstEndpointDesc.loc;
                d.notifyNum = 3;
                d.memHandles = &mem_handle;
                d.memHandleNum = 1;
                descs.push_back(d);
                found_link = true;
                break;
            }
        }
        if (!found_link) {
            std::fprintf(stderr, "[rank %u] No UBMEM link to peer %u (num_layers=%u)\n", rank, peer, num_layers);
            return false;
        }
    }

    std::vector<ChannelHandle> chs(descs.size(), 0);
    HCCL_CHECK(HcclChannelAcquire(comm, CommEngine::COMM_ENGINE_AIV, descs.data(),
                                  static_cast<uint32_t>(descs.size()), chs.data()));
    for (size_t i = 0; i < descs.size(); ++i) {
        uint32_t nmem = 0u;
        CommMem* rmems = nullptr;
        char** tags = nullptr;
        HCCL_CHECK(HcclChannelGetRemoteMems(comm, chs[i], &nmem, &rmems, &tags));
        bool found = false;
        for (uint32_t m = 0u; m < nmem; ++m) {
            if (tags[m] != nullptr && tag == tags[m]) {
                peer_ptrs[descs[i].remoteRank] = reinterpret_cast<uint64_t>(rmems[m].addr);
                found = true;
                break;
            }
        }
        if (!found) {
            std::fprintf(stderr, "[rank %u] Remote mem tag not found for peer %u\n", rank, descs[i].remoteRank);
            return false;
        }
    }
    return true;
}

// -----------------------------------------------------------------------------
// TileXR shared-QP URMA domain loader (via dlopen libtile-comm.so, ABI matches
// csrc/backends/tilexr_dispatch.hpp & 391685e FullmeshHostView).
// -----------------------------------------------------------------------------

struct TileXRDomainState {
    void* lib = nullptr;
    void* comm = nullptr;
    uint64_t udma_info = 0u;
    uint64_t mesh_info = 0u;
    void* d_sym = nullptr;
    std::vector<uint64_t> peer_sym;         // UBMEM pointers (args->peers[p] + 4 MiB)
    std::vector<uint64_t> peer_urma_base;   // URMA remote_base per peer (remote.addr + 4 MiB)
    std::vector<uint32_t> peer_qp;
    std::vector<uint32_t> split32_sq_qp;       // [31] physical QP index per Split32 SQ slot
    std::vector<uint32_t> split32_sq_rep_peer; // [31] representative peer_rank for bind()
    std::vector<uint64_t> split32_sq_rem_base; // [31] representative remote_reg_base
    std::vector<uint32_t> split32_sq_is_fm;    // [31] 1 for FullMesh SQ, 0 for CLOS SQ
    std::vector<DispatchTileXRPeerCacheEntry> host_sq_cache;  // [31 * 64] Split32 SQ peer cache
    void* d_net_peer_cache = nullptr;          // [N_D or 31, kMaxRanks] DispatchTileXRPeerCacheEntry
    void* d_mesh_peer_cache = nullptr;         // [kMaxRanks] DispatchTileXRPeerCacheEntry
    void* d_txr_channels = nullptr;            // [world or 31] DispatchTileXRChannel

    bool init(
        const std::string& prefix, int domain_id, uint32_t world, uint32_t rank, uint32_t N_D,
        uint64_t sym_bytes, bool intra_node_urma, bool split32_mode = false
    ) {
        constexpr uint64_t kPayloadOff = 4ull * 1024ull * 1024ull;
        constexpr uint32_t kNumSharedQps = 32u;
        if (N_D == 0u || N_D > kNumSharedQps || world > kMaxRanks) {
            std::fprintf(stderr, "[rank %u] TileXR requires 1 <= N_D <= 32 and world <= 64\n", rank);
            return false;
        }
        const bool mixed_ports = (split32_mode || world > 8u);
        const uint32_t six_port_qps = world + (mixed_ports ? 24u : 32u);
        const uint32_t two_port_qps = mixed_ports ? 8u : 0u;
        const uint32_t n_two = mixed_ports ? std::min<uint32_t>(8u, N_D / 4u) : 0u;
        const uint32_t n_six = N_D - n_two;
        auto shared_qp_slot = [&](uint32_t w) -> uint32_t {
            return (w < n_six) ? w : (24u + (w - n_six));
        };

        ::setenv("TILEXR_ENABLE_UDMA", "1", 1);
        ::setenv("TILEXR_UDMA_SHARED_QP_COUNT", std::to_string(world + kNumSharedQps).c_str(), 1);
        ::setenv("TILEXR_UDMA_SHARED_QP_SIX_PORT_COUNT", std::to_string(six_port_qps).c_str(), 1);
        ::setenv("TILEXR_UDMA_USE_PEER_MEM", "1", 1);

        const std::string so_path = prefix + "/lib64/libtile-comm.so";
        lib = ::dlopen(so_path.c_str(), RTLD_NOW | RTLD_GLOBAL);
        if (lib == nullptr) {
            std::fprintf(stderr, "[rank %u] dlopen(%s) failed: %s\n", rank, so_path.c_str(), ::dlerror());
            return false;
        }
        using InitFn = int (*)(int, int, int, void**);
        using QueryFn = int (*)(void*, void**);
        auto init_fn = reinterpret_cast<InitFn>(::dlsym(lib, "TileXRCommInitRankWithSharedQpDomain"));
        auto query_fn = reinterpret_cast<QueryFn>(::dlsym(lib, "TileXRGetCommArgsHost"));
        if (init_fn == nullptr || query_fn == nullptr) {
            std::fprintf(stderr, "[rank %u] Missing TileXR symbols in %s\n", rank, so_path.c_str());
            return false;
        }
        const int st = init_fn(domain_id, static_cast<int>(world), static_cast<int>(rank), &comm);
        if (st != 0 || comm == nullptr) {
            std::fprintf(stderr, "[rank %u] TileXRCommInitRankWithSharedQpDomain failed: %d\n", rank, st);
            return false;
        }
        using PortQueryFn = int (*)(void*, uint32_t*, uint32_t*);
        auto port_query = reinterpret_cast<PortQueryFn>(::dlsym(lib, "TileXRUDMAGetSharedQpPortCounts"));
        if (port_query != nullptr) {
            uint32_t actual_six = 0u, actual_two = 0u;
            const int pst = port_query(comm, &actual_six, &actual_two);
            if (pst != 0 || actual_six != six_port_qps || actual_two != two_port_qps) {
                std::fprintf(stderr, "[rank %u] TileXR port config mismatch: st=%d got=(%u,%u) exp=(%u,%u)\n",
                             rank, pst, actual_six, actual_two, six_port_qps, two_port_qps);
                return false;
            }
            if (rank == 0u) {
                std::printf("[TILEXR-PORTS] world=%u N_D=%u six_port_qps=%u two_port_qps=%u worker_split=%u:%u\n",
                            world, N_D, actual_six, actual_two, n_six, n_two);
                std::fflush(stdout);
            }
        }

        struct CommPrefix {
            int rank, local_rank, ranks, local_ranks;
            uint32_t flags;
            uint8_t* peers[256];
            uint8_t* credits[256];
            int64_t counts[256 * 256];
            int64_t dfx[50];
            uint8_t* dump;
            int32_t magics[256];
            uint64_t ffts;
            uint8_t* udma;
        };
        void* raw = nullptr;
        if (query_fn(comm, &raw) != 0 || raw == nullptr) {
            std::fprintf(stderr, "[rank %u] TileXRGetCommArgsHost failed\n", rank);
            return false;
        }
        const auto* args = static_cast<const CommPrefix*>(raw);
        if (args->rank != static_cast<int>(rank) || args->ranks != static_cast<int>(world) || args->udma == nullptr) {
            std::fprintf(stderr, "[rank %u] TileXR args mismatch (rank=%d ranks=%d udma=%p)\n",
                         rank, args->rank, args->ranks, static_cast<void*>(args->udma));
            return false;
        }

        peer_sym.assign(world, 0ull);
        for (uint32_t p = 0u; p < world; ++p) {
            if (args->peers[p] == nullptr) {
                std::fprintf(stderr, "[rank %u] TileXR null peer[%u]\n", rank, p);
                return false;
            }
            peer_sym[p] = reinterpret_cast<uint64_t>(args->peers[p]) + kPayloadOff;
        }
        d_sym = reinterpret_cast<void*>(peer_sym[rank]);
        udma_info = reinterpret_cast<uint64_t>(args->udma);

        struct UdmaInfoHdr { uint32_t count; uint64_t sq, rq, scq, rcq, mem; };
        struct RemoteMem { bool valid; uint32_t jetty : 2; uint8_t hint; uint32_t tpn, tid, token, len; uint64_t addr, eid; };
        UdmaInfoHdr info{};
        ACL_CHECK(aclrtMemcpy(&info, sizeof(info), args->udma, sizeof(info), ACL_MEMCPY_DEVICE_TO_HOST));
        if (info.count < world + kNumSharedQps || info.mem == 0u) {
            std::fprintf(stderr, "[rank %u] TileXR UDMAInfo invalid (count=%u mem=0x%llx)\n",
                         rank, info.count, static_cast<unsigned long long>(info.mem));
            return false;
        }

        std::vector<RemoteMem> remote_table(static_cast<size_t>(world) * info.count);
        ACL_CHECK(aclrtMemcpy(remote_table.data(), remote_table.size() * sizeof(RemoteMem),
                              reinterpret_cast<void*>(info.mem), remote_table.size() * sizeof(RemoteMem),
                              ACL_MEMCPY_DEVICE_TO_HOST));

        std::vector<RemoteMem> local_table;
        UdmaInfoHdr local_hdr{};
        if (intra_node_urma) {
            struct MeshView {
                uint32_t version, slots, connected, local, mask, ready;
                uint64_t generation, info, view;
            } mesh{};
            static_assert(sizeof(MeshView) == 48u);
            using QueryMeshFn = int (*)(void*, MeshView*);
            auto query_mesh = reinterpret_cast<QueryMeshFn>(::dlsym(lib, "TileXRUDMAFullmeshQuery"));
            if (query_mesh == nullptr) {
                std::fprintf(stderr, "[rank %u] TileXRUDMAFullmeshQuery missing in %s\n", rank, so_path.c_str());
                return false;
            }
            const int mst = query_mesh(comm, &mesh);
            if (mst != 0 || mesh.version != 1u || mesh.slots != 8u || !mesh.ready || mesh.info == 0u) {
                std::fprintf(stderr, "[rank %u] Fullmesh not ready (st=%d ready=%u connected=%u)\n",
                             rank, mst, mesh.ready, mesh.connected);
                return false;
            }
            mesh_info = mesh.info;
            ACL_CHECK(aclrtMemcpy(&local_hdr, sizeof(local_hdr), reinterpret_cast<void*>(mesh.info),
                                  sizeof(local_hdr), ACL_MEMCPY_DEVICE_TO_HOST));
            local_table.resize(static_cast<size_t>(world) * 8u);
            ACL_CHECK(aclrtMemcpy(local_table.data(), local_table.size() * sizeof(RemoteMem),
                                  reinterpret_cast<void*>(local_hdr.mem), local_table.size() * sizeof(RemoteMem),
                                  ACL_MEMCPY_DEVICE_TO_HOST));
        }

        std::unordered_map<uint64_t, std::array<uint64_t, 2>> eid_cache;
        auto fill_cache_entry = [&](const RemoteMem& rm, DispatchTileXRPeerCacheEntry& dst, uint32_t disp_mte) -> bool {
            if (rm.addr == 0u || sym_bytes + kPayloadOff > rm.len || rm.eid == 0u) return false;
            auto it = eid_cache.find(rm.eid);
            if (it == eid_cache.end()) {
                std::array<uint64_t, 2> eid{};
                ACL_CHECK(aclrtMemcpy(eid.data(), sizeof(eid), reinterpret_cast<void*>(rm.eid),
                                      sizeof(eid), ACL_MEMCPY_DEVICE_TO_HOST));
                it = eid_cache.emplace(rm.eid, eid).first;
            }
            dst.word0_base = (static_cast<uint64_t>(rm.valid ? 1u : 0u) << 28u) |
                             (static_cast<uint64_t>(rm.jetty & 3u) << 29u) |
                             (static_cast<uint64_t>(rm.hint) << 32u) |
                             (3ull << 40u);  // TileXR::UDMAOpcode::WRITE
            dst.word1 = static_cast<uint64_t>(rm.tpn & 0xFFFFFFu) | (1ull << 24u) |
                        (static_cast<uint64_t>(rm.tid & 0xFFFFFu) << 32u);
            dst.eid[0] = it->second[0];
            dst.eid[1] = it->second[1];
            dst.token_value = static_cast<uint64_t>(rm.token);
            dst.remote_base = rm.addr + kPayloadOff;
            dst.bytes = sym_bytes;
            dst.dispatch_mte = disp_mte;
            dst.flags = 1u;
            return true;
        };

        if (split32_mode) {
            // Split32 16TX+16RX 16+8+7 SQ table (31 SQs indexed by w*2 + s):
            // All workers own SQ0, workers 0..7 own CLOS SQ1 and 8..14 own FullMesh SQ1.
            if (!is_split32_supported_ranks(world) || N_D != kSplit32PoolSize || !intra_node_urma) {
                std::fprintf(stderr, "[rank %u] Split32 requires 1..8 complete 8-rank nodes, N_D=32, --intra-node urma\n", rank);
                return false;
            }
            std::vector<DispatchTileXRPeerCacheEntry> h_sq_cache(
                static_cast<size_t>(kSplit32NumSqs) * kSplit32Ranks, DispatchTileXRPeerCacheEntry{});
            std::vector<DispatchTileXRChannel> h_sq_ch(kSplit32NumSqs, DispatchTileXRChannel{});
            split32_sq_qp.assign(kSplit32NumSqs, 0u);
            split32_sq_rep_peer.assign(kSplit32NumSqs, 0u);
            split32_sq_rem_base.assign(kSplit32NumSqs, 0ull);
            split32_sq_is_fm.assign(kSplit32NumSqs, 0u);
            peer_urma_base.assign(world, 0ull);

            // Populate 128 B compact QP descriptor (kDispatchTileXRCompactMagic) for zero-pointer-chase bind().
            struct HostWQCtx {
                uint32_t wqn;
                uint64_t bufAddr;
                uint32_t baseBkShift;
                uint32_t depth;
                uint64_t headAddr;
                uint64_t tailAddr;
                uint32_t dbMode;
                uint64_t dbAddr;
                uint32_t sl;
                uint32_t localTokenId;
                uint64_t wqeCntAddr;
                uint64_t amoAddr;
            };
            struct HostCQCtx {
                uint32_t cqn;
                uint64_t bufAddr;
                uint32_t baseBkShift;
                uint32_t depth;
                uint64_t headAddr;
                uint64_t tailAddr;
                uint32_t dbMode;
                uint64_t dbAddr;
            };
            auto fill_compact_qp = [&](DispatchTileXRChannel& ch, const UdmaInfoHdr& hdr,
                                       uint32_t rep_peer, uint32_t qp_idx) {
                const uint64_t entry = static_cast<uint64_t>(rep_peer) * hdr.count + qp_idx;
                const uint64_t sq_addr = hdr.sq + entry * sizeof(HostWQCtx);
                const uint64_t cq_addr = hdr.scq + entry * sizeof(HostCQCtx);
                HostWQCtx wq{};
                HostCQCtx cq{};
                ACL_CHECK(aclrtMemcpy(&wq, sizeof(wq), reinterpret_cast<void*>(sq_addr), sizeof(wq), ACL_MEMCPY_DEVICE_TO_HOST));
                ACL_CHECK(aclrtMemcpy(&cq, sizeof(cq), reinterpret_cast<void*>(cq_addr), sizeof(cq), ACL_MEMCPY_DEVICE_TO_HOST));
                if (wq.bufAddr != 0u && wq.headAddr != 0u && wq.tailAddr != 0u && wq.wqeCntAddr != 0u &&
                    wq.baseBkShift == 6u && cq.bufAddr != 0u && cq.tailAddr != 0u) {
                    ch.sq_ctx = sq_addr;
                    ch.cq_ctx = cq_addr;
                    ch.sq_buf_addr = wq.bufAddr;
                    ch.sq_head_addr = wq.headAddr;
                    ch.sq_tail_addr = wq.tailAddr;
                    ch.sq_wqe_cnt_addr = wq.wqeCntAddr;
                    ch.cq_buf_addr = cq.bufAddr;
                    ch.cq_tail_addr = cq.tailAddr;
                    ch.local_token_hi = static_cast<uint64_t>(wq.localTokenId) << 32u;
                    ch.sq_depth = wq.depth;
                    ch.cq_depth = cq.depth;
                    ch.magic = kDispatchTileXRCompactMagic;
                } else {
                    ch.magic = kDispatchTileXRFastMagic;
                }
            };

            const uint32_t rep_clos_peer = (rank + (world == 8u ? 1u : 8u)) % world;
            // Idle CLOS descriptors are bound before the FullMesh loop fills peer_urma_base.
            if (world == 8u) {
                const auto& rm = local_table[static_cast<size_t>(rep_clos_peer) * 8u + (rep_clos_peer & 7u)];
                if (!rm.addr) return false;
                peer_urma_base[rep_clos_peer] = rm.addr + kPayloadOff;
            }
            for (uint32_t idx = 0u; idx < kSplit32NumSqs; ++idx) {
                const uint32_t w = idx / kSplit32MaxSqsPerTx;
                const uint32_t s = idx % kSplit32MaxSqsPerTx;
                const bool is_fm = (w >= 8u && s == 1u);
                split32_sq_is_fm[idx] = is_fm ? 1u : 0u;
                auto* cache_row = h_sq_cache.data() + static_cast<size_t>(idx) * kSplit32Ranks;
                if (is_fm) {
                    const uint32_t fm_lane = w - 8u;
                    const uint32_t fm_peer = (rank & ~7u) | (((rank & 7u) + 1u + fm_lane) & 7u);
                    const uint32_t fm_qp = fm_peer & 7u;
                    const auto& rm = local_table[static_cast<size_t>(fm_peer) * 8u + fm_qp];
                    if (!fill_cache_entry(rm, cache_row[fm_peer], 0u)) {
                        std::fprintf(stderr, "[rank %u] Missing Split32 FullMesh resource for peer %u\n", rank, fm_peer);
                        return false;
                    }
                    peer_urma_base[fm_peer] = rm.addr + kPayloadOff;
                    split32_sq_qp[idx] = fm_qp;
                    split32_sq_rep_peer[idx] = fm_peer;
                    split32_sq_rem_base[idx] = rm.addr + kPayloadOff;
                    h_sq_ch[idx].info = mesh_info;
                    h_sq_ch[idx].remote_base = rm.addr + kPayloadOff;
                    h_sq_ch[idx].bytes = sym_bytes;
                    h_sq_ch[idx].peer = fm_peer;
                    h_sq_ch[idx].qp = fm_qp;
                    fill_compact_qp(h_sq_ch[idx], local_hdr, fm_peer, fm_qp);
                } else {
                    uint32_t qp_slot = 0u;
                    if (s == 0u) {
                        // All 16 workers' sq0 are 6-port CLOS SQs:
                        //   w=0..3  -> intra 6-port 0..3  (qp_slot 0..3)
                        //   w=4..7  -> inter 6-port 0..3  (qp_slot 8..11)
                        //   w=8..11 -> intra 6-port 4..7  (qp_slot 4..7)
                        //   w=12..15-> inter 6-port 4..7  (qp_slot 12..15)
                        if (w < 4u) qp_slot = w;
                        else if (w < 8u) qp_slot = 8u + (w - 4u);
                        else if (w < 12u) qp_slot = 4u + (w - 8u);
                        else qp_slot = 12u + (w - 12u);
                    } else {
                        // Workers 0..7 sq1 are 2-port CLOS SQs (paired cross-domain with 6-port sq0):
                        //   w=0..3 -> inter 2-port 0..3 (qp_slot 28..31)
                        //   w=4..7 -> intra 2-port 0..3 (qp_slot 24..27)
                        qp_slot = (w < 4u) ? (28u + w) : (24u + (w - 4u));
                    }
                    const uint32_t qp = world + qp_slot;
                    for (uint32_t peer = 0u; peer < world; ++peer) {
                        if (peer == rank || same_node_8p(rank, peer)) continue;
                        const auto& rm = remote_table[static_cast<size_t>(peer) * info.count + qp];
                        if (!fill_cache_entry(rm, cache_row[peer], 0u)) {
                            std::fprintf(stderr, "[rank %u] Missing Split32 CLOS resource peer=%u qp_slot=%u\n",
                                         rank, peer, qp_slot);
                            return false;
                        }
                        peer_urma_base[peer] = rm.addr + kPayloadOff;
                    }
                    split32_sq_qp[idx] = qp;
                    split32_sq_rep_peer[idx] = rep_clos_peer;
                    split32_sq_rem_base[idx] = peer_urma_base[rep_clos_peer];
                    h_sq_ch[idx].info = udma_info;
                    h_sq_ch[idx].remote_base = peer_urma_base[rep_clos_peer];
                    h_sq_ch[idx].bytes = sym_bytes;
                    h_sq_ch[idx].peer = rep_clos_peer;
                    h_sq_ch[idx].qp = qp;
                    fill_compact_qp(h_sq_ch[idx], info, rep_clos_peer, qp);
                }
            }
            host_sq_cache = h_sq_cache;
            const size_t sq_cache_bytes = h_sq_cache.size() * sizeof(DispatchTileXRPeerCacheEntry);
            ACL_CHECK(aclrtMalloc(&d_net_peer_cache, sq_cache_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
            ACL_CHECK(aclrtMemcpy(d_net_peer_cache, sq_cache_bytes, h_sq_cache.data(), sq_cache_bytes,
                                  ACL_MEMCPY_HOST_TO_DEVICE));
            for (uint32_t idx = 0u; idx < kSplit32NumSqs; ++idx) {
                h_sq_ch[idx].peer_cache = reinterpret_cast<uint64_t>(d_net_peer_cache) +
                                          static_cast<uint64_t>(idx) * kSplit32Ranks *
                                              sizeof(DispatchTileXRPeerCacheEntry);
            }
            const size_t txr_ch_bytes = h_sq_ch.size() * sizeof(DispatchTileXRChannel);
            ACL_CHECK(aclrtMalloc(&d_txr_channels, txr_ch_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
            ACL_CHECK(aclrtMemcpy(d_txr_channels, txr_ch_bytes, h_sq_ch.data(), txr_ch_bytes,
                                  ACL_MEMCPY_HOST_TO_DEVICE));
            return true;
        }

        std::vector<DispatchTileXRPeerCacheEntry> h_net_cache(static_cast<size_t>(N_D) * kMaxRanks,
                                                              DispatchTileXRPeerCacheEntry{});
        std::vector<DispatchTileXRPeerCacheEntry> h_mesh_cache(kMaxRanks, DispatchTileXRPeerCacheEntry{});
        peer_urma_base.assign(world, 0ull);
        peer_qp.resize(world);

        for (uint32_t peer = 0u; peer < world; ++peer) {
            if (peer == rank) continue;
            const bool same_node = (peer / 8u == rank / 8u);
            if (same_node && !intra_node_urma) continue;
            if (same_node && intra_node_urma) {
                const auto& rm = local_table[static_cast<size_t>(peer) * 8u + (peer % 8u)];
                if (!fill_cache_entry(rm, h_mesh_cache[peer], 0u)) {
                    std::fprintf(stderr, "[rank %u] Missing FullMesh WRITE resource for peer %u\n", rank, peer);
                    return false;
                }
                peer_urma_base[peer] = rm.addr + kPayloadOff;
            } else {
                const uint32_t w = peer % N_D;
                const uint32_t qp_slot = shared_qp_slot((w + rank) % N_D);
                const auto& rm = remote_table[static_cast<size_t>(peer) * info.count + world + qp_slot];
                if (!fill_cache_entry(rm, h_net_cache[static_cast<size_t>(w) * kMaxRanks + peer], 0u)) {
                    std::fprintf(stderr, "[rank %u] Missing Network WRITE resource for peer %u slot %u (qp_slot %u)\n",
                                 rank, peer, w, qp_slot);
                    return false;
                }
                peer_urma_base[peer] = rm.addr + kPayloadOff;
            }
        }

        const size_t net_cache_bytes = h_net_cache.size() * sizeof(DispatchTileXRPeerCacheEntry);
        const size_t mesh_cache_bytes = h_mesh_cache.size() * sizeof(DispatchTileXRPeerCacheEntry);
        ACL_CHECK(aclrtMalloc(&d_net_peer_cache, net_cache_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
        ACL_CHECK(aclrtMemcpy(d_net_peer_cache, net_cache_bytes, h_net_cache.data(), net_cache_bytes,
                              ACL_MEMCPY_HOST_TO_DEVICE));
        if (intra_node_urma) {
            ACL_CHECK(aclrtMalloc(&d_mesh_peer_cache, mesh_cache_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
            ACL_CHECK(aclrtMemcpy(d_mesh_peer_cache, mesh_cache_bytes, h_mesh_cache.data(), mesh_cache_bytes,
                                  ACL_MEMCPY_HOST_TO_DEVICE));
        }

        std::vector<DispatchTileXRChannel> h_txr_ch(world, DispatchTileXRChannel{});
        for (uint32_t peer = 0u; peer < world; ++peer) {
            if (peer == rank) continue;
            const bool same_node = (peer / 8u == rank / 8u);
            if (same_node && !intra_node_urma) continue;
            const uint32_t w = peer % N_D;
            const uint32_t qp_slot = shared_qp_slot((w + rank) % N_D);
            auto& c = h_txr_ch[peer];
            c.info = (same_node && intra_node_urma) ? mesh_info : udma_info;
            c.remote_base = peer_urma_base[peer];
            c.bytes = sym_bytes;
            c.peer = peer;
            c.qp = (same_node && intra_node_urma) ? (peer % 8u) : (world + qp_slot);
            peer_qp[peer] = c.qp;
            c.peer_cache = (same_node && intra_node_urma)
                               ? reinterpret_cast<uint64_t>(d_mesh_peer_cache)
                               : (reinterpret_cast<uint64_t>(d_net_peer_cache) +
                                  static_cast<uint64_t>(w) * kMaxRanks * sizeof(DispatchTileXRPeerCacheEntry));
            c.magic = kDispatchTileXRFastMagic;
        }
        const size_t txr_ch_bytes = h_txr_ch.size() * sizeof(DispatchTileXRChannel);
        ACL_CHECK(aclrtMalloc(&d_txr_channels, txr_ch_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
        ACL_CHECK(aclrtMemcpy(d_txr_channels, txr_ch_bytes, h_txr_ch.data(), txr_ch_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
        return true;
    }

    void destroy() {
        if (d_txr_channels) { aclrtFree(d_txr_channels); d_txr_channels = nullptr; }
        if (d_mesh_peer_cache) { aclrtFree(d_mesh_peer_cache); d_mesh_peer_cache = nullptr; }
        if (d_net_peer_cache) { aclrtFree(d_net_peer_cache); d_net_peer_cache = nullptr; }
        if (lib != nullptr && comm != nullptr) {
            using DestroyFn = int (*)(void*);
            auto destroy_fn = reinterpret_cast<DestroyFn>(::dlsym(lib, "TileXRCommDestroy"));
            if (destroy_fn != nullptr) destroy_fn(comm);
            comm = nullptr;
        }
        if (lib != nullptr) {
            ::dlclose(lib);
            lib = nullptr;
        }
    }
};

}  // namespace

int main(int argc, char** argv) {
    if (argc < 7) {
        std::fprintf(
            stderr,
            "Usage: %s <dispatch_snapshot.o> <master_ip> <master_port> <world> <rank> <local_dev> "
            "[N_D=8] [T_max=256] [--backend mte|urma] [--intra-node mte|urma|auto] [--urma-min-bs 512] "
            "[--tilexr-prefix <dir>] [--tilexr-domain 40] [--batch-metadata 0|1] [--clock-align 0|1] [--clock-align-lead-us 50000]\n",
            argv[0]);
        return 1;
    }
    const char* bin_path = argv[1];
    const char* master_ip = argv[2];
    const int master_port = std::atoi(argv[3]);
    const uint32_t world = static_cast<uint32_t>(std::atoi(argv[4]));
    const uint32_t rank = static_cast<uint32_t>(std::atoi(argv[5]));
    const int local_dev = std::atoi(argv[6]);
    uint32_t N_D = 8u;
    uint32_t Tmax = 256u;
    bool use_urma_backend = false;
    bool use_batch_meta = world > 1u && world <= kArrivalRanks;
    int split32_arg = -1;  // -1 = auto (enabled when complete 8-rank nodes && N_D==32 && urma-fullmesh)
    SendOrderMode send_order = SendOrderMode::kHalf16OutFmFirst;
    bool enable_rank_cq = true;
    IntraNodePolicy policy;
    using Mode = IntraNodePolicy::Mode;
    bool threshold_set = false;
    int tilexr_domain = 40;
    const char* env_txr = std::getenv("TILEXR_INSTALL");
    std::string tilexr_prefix = (env_txr != nullptr && env_txr[0] != '\0') ? std::string(env_txr) : "/usr/local/tilexr";
    bool enable_clock_align = (world > 1u);
    uint64_t clock_align_lead_us = 50000ull;
    std::string phase = "all";
    std::string t_list_arg;
    std::string trace_dir;
    uint32_t warmup_override = 0u;
    uint32_t iters_override = 20u;
    std::string route_dist = "balanced";
    double route_alpha = 0.6;
    uint32_t block_slots_override = 0u;

    int pos_idx = 0;
    for (int i = 7; i < argc; ++i) {
        if (std::strcmp(argv[i], "--backend") == 0 && i + 1 < argc) {
            const char* bk = argv[++i];
            if (std::strcmp(bk, "mte") == 0) {
                use_urma_backend = false;
            } else if (std::strcmp(bk, "urma") == 0) {
                use_urma_backend = true;
            } else {
                std::fprintf(stderr, "Unknown --backend '%s' (expected mte|urma)\n", bk);
                return 1;
            }
        } else if (std::strcmp(argv[i], "--intra-node") == 0) {
            const char* im = ++i < argc ? argv[i] : "";
            if (std::strcmp(im, "mte") == 0) {
                policy.mode = Mode::kMte;
            } else if (std::strcmp(im, "urma") == 0) {
                policy.mode = Mode::kUrma;
            } else if (std::strcmp(im, "auto") == 0) {
                policy.mode = Mode::kAuto;
            } else {
                std::fprintf(stderr, "Unknown --intra-node '%s' (expected mte|urma|auto)\n", im);
                return 1;
            }
        } else if (std::strcmp(argv[i], "--urma-min-bs") == 0) {
            const char* value = ++i < argc ? argv[i] : "";
            const char* end = value + std::strlen(value);
            const auto result = std::from_chars(value, end, policy.urma_min_bs);
            if (result.ec != std::errc{} || result.ptr != end || policy.urma_min_bs == 0u) {
                std::fprintf(stderr, "--urma-min-bs requires a positive uint32\n");
                return 1;
            }
            threshold_set = true;
        } else if (std::strcmp(argv[i], "--tilexr-prefix") == 0 && i + 1 < argc) {
            tilexr_prefix = argv[++i];
        } else if (std::strcmp(argv[i], "--tilexr-domain") == 0 && i + 1 < argc) {
            tilexr_domain = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--batch-metadata") == 0 && i + 1 < argc) {
            use_batch_meta = std::atoi(argv[++i]) != 0;
        } else if (std::strcmp(argv[i], "--split32") == 0 && i + 1 < argc) {
            split32_arg = std::atoi(argv[++i]) != 0 ? 1 : 0;
        } else if (std::strcmp(argv[i], "--send-order") == 0 && i + 1 < argc) {
            const char* so = argv[++i];
            if (std::strcmp(so, "flat") == 0) {
                send_order = SendOrderMode::kFlat;
            } else if (std::strcmp(so, "out_fm_first") == 0) {
                send_order = SendOrderMode::kHalf16OutFmFirst;
            } else if (std::strcmp(so, "in_first") == 0) {
                send_order = SendOrderMode::kHalf16InFirst;
            } else {
                std::fprintf(stderr, "Unknown --send-order '%s' (expected flat|out_fm_first|in_first)\n", so);
                return 1;
            }
        } else if (std::strcmp(argv[i], "--rank-cq") == 0 && i + 1 < argc) {
            enable_rank_cq = std::atoi(argv[++i]) != 0;
        } else if (std::strcmp(argv[i], "--clock-align") == 0 && i + 1 < argc) {
            enable_clock_align = (std::atoi(argv[++i]) != 0) && (world > 1u);
        } else if (std::strcmp(argv[i], "--clock-align-lead-us") == 0 && i + 1 < argc) {
            clock_align_lead_us = static_cast<uint64_t>(std::strtoull(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--phase") == 0 && i + 1 < argc) {
            phase = argv[++i];
        } else if (std::strcmp(argv[i], "--t-list") == 0 && i + 1 < argc) {
            t_list_arg = argv[++i];
        } else if (std::strcmp(argv[i], "--trace-dir") == 0 && i + 1 < argc) {
            trace_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
            warmup_override = static_cast<uint32_t>(std::atoi(argv[++i]));
        } else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            iters_override = static_cast<uint32_t>(std::atoi(argv[++i]));
        } else if (std::strcmp(argv[i], "--route-dist") == 0 && i + 1 < argc) {
            route_dist = argv[++i];
            if (route_dist != "balanced" && route_dist != "hot_expert" &&
                route_dist != "hot_rank" && route_dist != "zipf" &&
                route_dist != "extreme_exp") {
                std::fprintf(stderr, "Unknown --route-dist '%s'\n", route_dist.c_str());
                return 1;
            }
        } else if (std::strcmp(argv[i], "--route-alpha") == 0 && i + 1 < argc) {
            route_alpha = std::atof(argv[++i]);
        } else if (std::strcmp(argv[i], "--block-slots") == 0 && i + 1 < argc) {
            block_slots_override = static_cast<uint32_t>(std::atoi(argv[++i]));
        } else if (argv[i][0] != '-') {
            if (pos_idx == 0) N_D = static_cast<uint32_t>(std::atoi(argv[i]));
            else if (pos_idx == 1) Tmax = static_cast<uint32_t>(std::atoi(argv[i]));
            ++pos_idx;
        }
    }
    const bool automatic = policy.mode == Mode::kAuto;
    if ((automatic && !use_urma_backend) || (threshold_set && !automatic)) {
        std::fprintf(stderr, "Use --backend urma --intra-node auto [--urma-min-bs N]\n");
        return 1;
    }
    const bool intra_node_urma = policy.fullmesh(Tmax);
    const bool use_split32 = (split32_arg >= 0)
                                 ? (split32_arg != 0)
                                 : (use_urma_backend && intra_node_urma && is_split32_supported_ranks(world) &&
                                    N_D == kSplit32PoolSize);
    if (use_split32 && (!use_urma_backend || !intra_node_urma || !is_split32_supported_ranks(world) || N_D != kSplit32PoolSize)) {
        std::fprintf(stderr, "--split32 1 requires 1..8 complete 8-rank nodes, N_D=32, --backend urma --intra-node urma\n");
        return 1;
    }
    const bool run_verify = (phase == "all" || phase == "trace");
    const bool run_bench = (phase == "all" || phase == "msprof");
    const bool run_trace = (phase == "all" || phase == "trace");
    const uint32_t bench_warmup = (warmup_override > 0u) ? warmup_override : ((phase == "msprof") ? 10u : 5u);
    const uint32_t bench_iters = iters_override;
    std::vector<uint32_t> t_list;
    if (!t_list_arg.empty()) {
        size_t pos = 0;
        while (pos < t_list_arg.size()) {
            size_t comma = t_list_arg.find(',', pos);
            std::string tok = (comma == std::string::npos) ? t_list_arg.substr(pos) : t_list_arg.substr(pos, comma - pos);
            if (!tok.empty()) {
                uint32_t tv = static_cast<uint32_t>(std::atoi(tok.c_str()));
                if (tv > 0u && tv <= Tmax) t_list.push_back(tv);
            }
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
    } else if (Tmax >= 512u) {
        t_list = {32u, 64u, 128u, 256u, 512u};
        if (Tmax >= 1024u) t_list.push_back(1024u);
    } else {
        for (uint32_t tv : {64u, 128u, 256u}) {
            if (tv <= Tmax) t_list.push_back(tv);
        }
    }
    g_rank = rank;

    TcpCoord coord;
    coord.init(master_ip, master_port, world, rank);
    // Catch inconsistent launch options before any rank creates its communication domain.
    const uint32_t route_dist_id = (route_dist == "balanced") ? 0u
        : (route_dist == "hot_expert") ? 1u
        : (route_dist == "hot_rank") ? 2u
        : (route_dist == "zipf") ? 3u : 4u;
    const uint32_t route_alpha_milli = static_cast<uint32_t>(std::lround(route_alpha * 1000.0));
    const std::array<uint32_t, 16> options{
        use_urma_backend, static_cast<uint32_t>(policy.mode), policy.urma_min_bs, Tmax, N_D,
        run_bench, run_trace, bench_warmup, bench_iters, static_cast<uint32_t>(use_split32),
        static_cast<uint32_t>(send_order), static_cast<uint32_t>(enable_rank_cq),
        route_dist_id, route_alpha_milli, block_slots_override,
        static_cast<uint32_t>(t_list.size())};
    auto root_options = options;
    coord.bcast(root_options.data(), sizeof(root_options));
    auto root_schedule = t_list;
    root_schedule.resize(root_options.back());
    coord.bcast(root_schedule.data(), root_schedule.size() * sizeof(uint32_t));
    uint32_t mismatches = coord.reduce_sum_u32(options != root_options || root_schedule != t_list);
    coord.bcast(&mismatches, sizeof(mismatches));
    if (mismatches != 0u) {
        std::fprintf(stderr, "Inconsistent Dispatch configuration or BS schedule across ranks\n");
        coord.close_all();
        return 1;
    }

    ACL_CHECK(aclInit(nullptr));
    ACL_CHECK(aclrtSetDevice(local_dev));
    aclrtStream stream = nullptr;
    ACL_CHECK(aclrtCreateStream(&stream));

    HcclComm comm = nullptr;
    if (!use_urma_backend) {
        HcclRootInfo root_info{};
        if (rank == 0u) {
            HCCL_CHECK(HcclGetRootInfo(&root_info));
        }
        coord.bcast(&root_info, sizeof(root_info));
        HCCL_CHECK(HcclCommInitRootInfo(world, &root_info, rank, &comm));
    }

    const uint32_t E = kL * world;
    // Size B generously so standalone D (without C) never blocks on Free[s]
    const uint32_t base_B = kL * ceil_div_u32(world * Tmax * kP / E + 64u, kBlockM) +
                            ceil_div_u32(Tmax, kBlockM) + kL * 2u + 8u;
    const uint32_t B = (block_slots_override > 0u)
        ? block_slots_override
        : ((route_dist_id == 0u) ? base_B : std::max<uint32_t>(base_B, 420u));

    RunConfig run{};
    run.protocol_version = kProtocolVersion;
    run.epoch = 7u;
    run.shape.num_ranks = world;
    run.shape.rank = rank;
    run.shape.num_experts = E;
    run.shape.num_shared_experts = kF;
    run.shape.num_tokens = Tmax;
    run.shape.num_max_tokens_per_rank = Tmax;
    run.shape.num_topk = kP;
    run.shape.hidden = kH;
    run.shape.intermediate_hidden = kI;
    run.shape.num_block_slots = B;
    run.pool_map = make_pool_map(1u, N_D, 1u, 1u, 1u);

    PoolPrivateSizes priv = recommended_dispatch_private_sizes(
        run.shape, false, 0u, 0u, 0u, kDefaultPayloadBatchRows, 0u, kMaxAIVCores, use_split32);
    if (!build_region_table(run.shape, priv, run.regions)) {
        std::fprintf(stderr, "[rank %u] build_region_table failed\n", rank);
        return 1;
    }
    if (rank == 0u && use_split32) {
        const auto s32_l = compute_private_layout(
            run.shape, false, 0u, 0u, 0u, kDefaultPayloadBatchRows, 0u, kMaxAIVCores, true);
        std::printf("[MULTIRANK-MEM] packed_inbox=%u recv_cap=%u d_recv_inbox=%.2fMB d_send_staging=%.2fMB ws_total=%.2fMB\n",
                    kSplit32PackedInbox, s32_l.recv_slot_cap,
                    static_cast<double>(run.regions.d_recv_inbox.bytes) / (1024.0 * 1024.0),
                    static_cast<double>(run.regions.d_send_staging.bytes) / (1024.0 * 1024.0),
                    static_cast<double>(run.regions.total_bytes) / (1024.0 * 1024.0));
        std::fflush(stdout);
    }

    if (use_split32) {
        run.flags |= kFlagSplit32Core16Tx16Rx | encode_send_order_flags(send_order);
        if (!enable_rank_cq) run.flags |= kFlagDisableRankCqSync;
    } else if (use_batch_meta) {
        run.flags |= kFlagBatchMetadata;
    }

    const auto align128 = [](uint64_t v) -> uint64_t {
        return (v + kRegionAlignBytes - 1u) & ~(kRegionAlignBytes - 1u);
    };
    const uint64_t ws_bytes = align128(run.regions.total_bytes);
    const uint64_t x_off = ws_bytes;
    const uint64_t x_reg_bytes = align128(static_cast<uint64_t>(Tmax) * kH);
    const uint64_t sf_off = x_off + x_reg_bytes;
    const uint64_t sf_reg_bytes = align128(static_cast<uint64_t>(Tmax) * sf1_row_bytes(kH));
    const uint64_t mbox_off = sf_off + sf_reg_bytes;
    const uint64_t mbox_bytes = static_cast<uint64_t>(world) * sizeof(clock_align::Mailbox);
    const uint64_t sym_total_bytes = align128(mbox_off + mbox_bytes);

    // Single symmetric registered buffer: [d_ws | d_x | d_sf | d_clock_mailboxes]
    void* d_sym = nullptr;
    bool owns_d_sym_alloc = false;
    std::vector<uint64_t> peer_sym;
    TileXRDomainState txr{};
    if (use_urma_backend) {
        if (!txr.init(tilexr_prefix, tilexr_domain, world, rank, N_D, sym_total_bytes, intra_node_urma, use_split32)) {
            coord.close_all();
            return 1;
        }
        d_sym = txr.d_sym;
        peer_sym = txr.peer_sym;
        run.flags |= kFlagTileXRFastWqe;
        if (!use_split32) run.flags |= kFlagUrmaPeerMemMeta;
    } else {
        ACL_CHECK(aclrtMalloc(&d_sym, static_cast<size_t>(sym_total_bytes), ACL_MEM_MALLOC_HUGE_FIRST));
        owns_d_sym_alloc = true;
        if (!acquire_ubmem_peers(comm, d_sym, sym_total_bytes, rank, world, peer_sym)) return 1;
    }
    ACL_CHECK(aclrtMemset(d_sym, static_cast<size_t>(sym_total_bytes), 0, static_cast<size_t>(sym_total_bytes)));
    void* d_ws = d_sym;
    void* d_x = static_cast<uint8_t*>(d_sym) + x_off;
    void* d_sf = static_cast<uint8_t*>(d_sym) + sf_off;
    void* d_mailboxes = static_cast<uint8_t*>(d_sym) + mbox_off;
    {
        HostCachedDispatchLayout h_layout{};
        if (!populate_host_dispatch_layout(
                h_layout, run.shape, false, 0u, 0u, 0u,
                kDefaultPayloadBatchRows, 0u, kMaxAIVCores, use_split32)) {
            std::fprintf(stderr, "[rank %u] populate_host_dispatch_layout failed\n", rank);
            return 1;
        }
        ACL_CHECK(aclrtMemcpy(
            static_cast<uint8_t*>(d_ws) + run.regions.d_send_staging.offset + kDispatchHostLayoutFixedOff,
            sizeof(h_layout), &h_layout, sizeof(h_layout), ACL_MEMCPY_HOST_TO_DEVICE));
    }
    if (use_split32) {
        const auto s32_layout = compute_private_layout(
            run.shape, false, 0u, 0u, 0u, kDefaultPayloadBatchRows, 0u, kMaxAIVCores, true);
        std::vector<Split32TxStaticTable> h_static(kSplit32TxWorkers);
        const void* sq_cache_ptr = !txr.host_sq_cache.empty()
            ? static_cast<const void*>(txr.host_sq_cache.data())
            : nullptr;
        populate_split32_tx_static_tables(h_static.data(), send_order, world, kL, rank, sq_cache_ptr);
        ACL_CHECK(aclrtMemcpy(
            static_cast<uint8_t*>(d_ws) + run.regions.d_send_staging.offset + s32_layout.static_route_table_off,
            h_static.size() * sizeof(Split32TxStaticTable),
            h_static.data(),
            h_static.size() * sizeof(Split32TxStaticTable),
            ACL_MEMCPY_HOST_TO_DEVICE));
    }

    // Build CommChannelDesc table:
    //   - Split32: 31 indexed SQ channels at [0..30] (w*2 + s) + kAbortControl (kD & kC)
    //   - Legacy:  kDispatchInput (kD) + kAbortControl (kD) + kAbortControl (kC) per peer
    std::vector<CommChannelDesc> channels;
    if (use_split32) {
        channels.reserve(kSplit32NumSqs + 2u * (world - 1u));
        for (uint32_t idx = 0u; idx < kSplit32NumSqs; ++idx) {
            CommChannelDesc d{};
            d.owner_pool = static_cast<uint32_t>(PoolId::kD);
            d.backend = static_cast<uint32_t>(CommBackend::kTileXrUrma);
            d.direction = static_cast<uint32_t>(CommDirection::kDispatchInput);
            d.peer_rank = txr.split32_sq_rep_peer[idx];
            d.owner_worker_id = idx / kSplit32MaxSqsPerTx;
            d.device_id = 0u;
            d.domain_id = txr.split32_sq_is_fm[idx] ? 1u : 0u;
            d.physical_sq_id = txr.split32_sq_qp[idx];
            d.physical_cq_id = d.physical_sq_id;
            d.queue_depth = 0xffffffffu;
            d.channel_handle =
                reinterpret_cast<uint64_t>(static_cast<DispatchTileXRChannel*>(txr.d_txr_channels) + idx);
            d.local_reg_base = reinterpret_cast<uint64_t>(d_sym);
            d.local_reg_bytes = sym_total_bytes;
            d.local_src_offset = 0u;
            d.local_src_bytes = sym_total_bytes;
            d.remote_reg_base = txr.split32_sq_rem_base[idx];
            d.remote_reg_bytes = sym_total_bytes;
            d.remote_active_offset = run.regions.d_recv_inbox.offset;
            d.remote_active_bytes = run.regions.d_recv_inbox.bytes;
            d.explicit_payload_base = 1u;
            channels.push_back(d);
        }
        for (uint32_t peer = 0u; peer < world; ++peer) {
            if (peer == rank) continue;
            CommChannelDesc ad{};
            ad.owner_pool = static_cast<uint32_t>(PoolId::kD);
            ad.backend = static_cast<uint32_t>(CommBackend::kMte);
            ad.direction = static_cast<uint32_t>(CommDirection::kAbortControl);
            ad.peer_rank = peer;
            ad.owner_worker_id = peer % kSplit32TxWorkers;
            ad.remote_reg_base = peer_sym[peer];
            ad.remote_reg_bytes = sym_total_bytes;
            ad.remote_ctrl_offset = run.regions.peer_abort.offset;
            ad.remote_ctrl_bytes = run.regions.peer_abort.bytes;
            ad.explicit_payload_base = 1u;
            channels.push_back(ad);

            CommChannelDesc ac = ad;
            ac.owner_pool = static_cast<uint32_t>(PoolId::kC);
            ac.owner_worker_id = 0u;
            channels.push_back(ac);
        }
    } else {
        channels.reserve(3u * (world - 1u));
        for (uint32_t peer = 0u; peer < world; ++peer) {
            if (peer == rank) continue;
            const bool same_node = (peer / 8u == rank / 8u);
            const bool peer_uses_urma = use_urma_backend && (!same_node || intra_node_urma);
            const uint32_t w = peer % N_D;

            CommChannelDesc d{};
            d.owner_pool = static_cast<uint32_t>(PoolId::kD);
            d.direction = static_cast<uint32_t>(CommDirection::kDispatchInput);
            d.peer_rank = peer;
            d.owner_worker_id = w;
            d.remote_reg_bytes = sym_total_bytes;
            d.remote_active_offset = run.regions.d_recv_inbox.offset;
            d.remote_active_bytes = run.regions.d_recv_inbox.bytes;
            d.explicit_payload_base = 1u;
            if (peer_uses_urma) {
                d.backend = static_cast<uint32_t>(CommBackend::kTileXrUrma);
                d.device_id = 0u;
                d.domain_id = same_node ? 1u : 0u;
                d.physical_sq_id = txr.peer_qp[peer];
                d.physical_cq_id = d.physical_sq_id;
                d.queue_depth = 0xffffffffu;  // Auto-match TileXR hardware SQ depth in DispatchQueue::bind()
                d.channel_handle =
                    reinterpret_cast<uint64_t>(static_cast<DispatchTileXRChannel*>(txr.d_txr_channels) + peer);
                d.local_reg_base = reinterpret_cast<uint64_t>(d_sym);
                d.local_reg_bytes = sym_total_bytes;
                d.local_src_offset = 0u;
                d.local_src_bytes = sym_total_bytes;
                d.remote_reg_base = txr.peer_urma_base[peer];
            } else {
                d = mte_dispatch_input(d, peer_sym[peer]);
            }
            channels.push_back(d);

            CommChannelDesc ad{};
            ad.owner_pool = static_cast<uint32_t>(PoolId::kD);
            ad.backend = static_cast<uint32_t>(CommBackend::kMte);
            ad.direction = static_cast<uint32_t>(CommDirection::kAbortControl);
            ad.peer_rank = peer;
            ad.owner_worker_id = w;
            ad.remote_reg_base = peer_sym[peer];
            ad.remote_reg_bytes = sym_total_bytes;
            ad.remote_ctrl_offset = run.regions.peer_abort.offset;
            ad.remote_ctrl_bytes = run.regions.peer_abort.bytes;
            ad.explicit_payload_base = 1u;
            channels.push_back(ad);

            CommChannelDesc ac = ad;
            ac.owner_pool = static_cast<uint32_t>(PoolId::kC);
            ac.owner_worker_id = 0u;
            channels.push_back(ac);
        }
    }

    // Keep immutable tables on device. Selecting a mode only changes RunConfig's pointer.
    std::vector<CommChannelDesc> hybrid;
    if (automatic && intra_node_urma) {
        hybrid = channels;
        for (auto& d : hybrid) {
            use_intra_node_mte(d, d.peer_rank / 8u == rank / 8u, peer_sym[d.peer_rank]);
        }
    }
    void* d_ch = nullptr;
    void* d_hybrid = nullptr;
    const size_t ch_bytes = channels.size() * sizeof(CommChannelDesc);
    if (ch_bytes > 0u) {
        ACL_CHECK(aclrtMalloc(&d_ch, ch_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
        ACL_CHECK(aclrtMemcpy(d_ch, ch_bytes, channels.data(), ch_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
        if (!hybrid.empty()) {
            ACL_CHECK(aclrtMalloc(&d_hybrid, ch_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
            ACL_CHECK(aclrtMemcpy(d_hybrid, ch_bytes, hybrid.data(), ch_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
        }
    }

    // Clock-align device buffers
    std::vector<int64_t> h_sym_offsets(world, 0);
    for (uint32_t peer = 0u; peer < world; ++peer) {
        h_sym_offsets[peer] = static_cast<int64_t>(peer_sym[peer] - peer_sym[rank]);
    }
    void *d_sym_offsets = nullptr, *d_clock_samples = nullptr, *d_clock_release = nullptr;
    const size_t off_bytes = static_cast<size_t>(world) * sizeof(int64_t);
    const size_t sample_bytes = static_cast<size_t>(clock_align::kSamples) * clock_align::kSampleWords * sizeof(int64_t);
    ACL_CHECK(aclrtMalloc(&d_sym_offsets, off_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMemcpy(d_sym_offsets, off_bytes, h_sym_offsets.data(), off_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMalloc(&d_clock_samples, sample_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&d_clock_release, 2u * sizeof(int64_t), ACL_MEM_MALLOC_HUGE_FIRST));

    const size_t x_bytes = static_cast<size_t>(Tmax) * kH;
    const size_t sf_bytes = static_cast<size_t>(Tmax) * static_cast<size_t>(sf1_row_bytes(kH));
    const size_t idx_bytes = static_cast<size_t>(Tmax) * kP * sizeof(int64_t);
    const size_t w_bytes = static_cast<size_t>(Tmax) * kP * sizeof(float);

    void *d_idx = nullptr, *d_w = nullptr, *d_run = nullptr;
    ACL_CHECK(aclrtMalloc(&d_idx, idx_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&d_w, w_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&d_run, sizeof(RunConfig), ACL_MEM_MALLOC_HUGE_FIRST));

    std::vector<uint8_t> h_x(x_bytes);
    std::vector<int16_t> h_sf(sf_bytes / sizeof(int16_t));
    for (uint32_t t = 0u; t < Tmax; ++t) {
        for (uint32_t c = 0u; c < kH; ++c) h_x[static_cast<size_t>(t) * kH + c] = expected_x_byte(rank, t, c);
        const uint32_t sf_cols = static_cast<uint32_t>(sf1_row_bytes(kH) / sizeof(int16_t));
        for (uint32_t c = 0u; c < sf_cols; ++c) h_sf[static_cast<size_t>(t) * sf_cols + c] = expected_sf_word(rank, t, c);
    }
    ACL_CHECK(aclrtMemcpy(d_x, x_bytes, h_x.data(), x_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(d_sf, sf_bytes, h_sf.data(), sf_bytes, ACL_MEMCPY_HOST_TO_DEVICE));

    run.workspace_base = reinterpret_cast<uint64_t>(d_ws);
    run.workspace_bytes = run.regions.total_bytes;
    run.input_x = reinterpret_cast<uint64_t>(d_x);
    run.input_x_sf = reinterpret_cast<uint64_t>(d_sf);
    run.topk_idx = reinterpret_cast<uint64_t>(d_idx);
    run.topk_weights = reinterpret_cast<uint64_t>(d_w);
    run.comm_channels_ptr = reinterpret_cast<uint64_t>(d_ch);
    run.num_comm_channels = static_cast<uint32_t>(channels.size());
    run.w4_l1 = 0x800ull;
    run.w4_l2 = 0x900ull;
    run.wsf_l1 = 0x1000ull;
    run.wsf_l2 = 0x2000ull;
    run.shared_w1 = 0x3000ull;
    run.shared_wsf1 = 0x4000ull;
    run.shared_w2 = 0x5000ull;
    run.shared_wsf2 = 0x6000ull;

    aclrtBinHandle bin_handle = nullptr;
    aclrtFuncHandle func_handle = nullptr;
    aclrtFuncHandle traced_func = nullptr;
    aclrtFuncHandle clock_sync_func = nullptr;
    aclrtFuncHandle clock_sleep_func = nullptr;
    ACL_CHECK(aclrtBinaryLoadFromFile(bin_path, nullptr, &bin_handle));
    ACL_CHECK(aclrtBinaryGetFunction(bin_handle, "dispatch_snapshot_kernel", &func_handle));
    ACL_CHECK(aclrtBinaryGetFunction(bin_handle, "dispatch_snapshot_traced_kernel", &traced_func));
    if (enable_clock_align) {
        ACL_CHECK(aclrtBinaryGetFunction(bin_handle, "dispatch_clock_sync_kernel", &clock_sync_func));
        ACL_CHECK(aclrtBinaryGetFunction(bin_handle, "dispatch_clock_sleep_until_kernel", &clock_sleep_func));
    }

    int64_t clock_offset_cycles = 0;
    int64_t clock_err_bound_cycles = 0;
    bool clock_calibrated = false;

    auto calibrate_clocks = [&]() {
        if (!enable_clock_align) return;
        ACL_CHECK(aclrtMemset(d_mailboxes, static_cast<size_t>(mbox_bytes), 0, static_cast<size_t>(mbox_bytes)));
        ACL_CHECK(aclrtMemset(d_clock_samples, sample_bytes, 0, sample_bytes));
        ACL_CHECK(aclrtSynchronizeStream(stream));
        coord.barrier();

        struct { void* mb; void* off; uint32_t r; uint32_t w; void* samp; } sargs{
            d_mailboxes, d_sym_offsets, rank, world, d_clock_samples};
        aclrtLaunchKernelAttr kattr{};
        kattr.id = ACL_RT_LAUNCH_KERNEL_ATTR_TIMEOUT;
        kattr.value.timeout = 15u;
        aclrtLaunchKernelCfg kcfg{&kattr, 1u};
        ACL_CHECK(aclrtLaunchKernelWithHostArgs(clock_sync_func, 1u, stream, &kcfg, &sargs, sizeof(sargs), nullptr, 0));
        ACL_CHECK(aclrtSynchronizeStream(stream));

        std::vector<int64_t> h_samp(clock_align::kSamples * clock_align::kSampleWords, 0);
        ACL_CHECK(aclrtMemcpy(h_samp.data(), sample_bytes, d_clock_samples, sample_bytes, ACL_MEMCPY_DEVICE_TO_HOST));
        int64_t off = 0, errb = 0;
        const bool ok = estimate_clock_offset(h_samp.data(), off, errb);
        int64_t send_ok[2] = {ok ? 1 : 0, errb};
        std::vector<int64_t> all_ok(static_cast<size_t>(world) * 2u, 0);
        coord.allgather_i64(send_ok, all_ok.data(), 2u);
        bool all_good = true;
        int64_t max_errb = 0;
        for (uint32_t r0 = 0u; r0 < world; ++r0) {
            if (all_ok[static_cast<size_t>(r0) * 2u] == 0) all_good = false;
            if (all_ok[static_cast<size_t>(r0) * 2u + 1u] > max_errb) max_errb = all_ok[static_cast<size_t>(r0) * 2u + 1u];
        }
        if (!all_good) {
            if (rank == 0u) {
                std::fprintf(stderr, "[CLOCK-ALIGN] calibration failed; falling back to TCP barrier\n");
            }
            enable_clock_align = false;
            clock_calibrated = false;
            return;
        }
        clock_offset_cycles = off;
        clock_err_bound_cycles = errb;
        clock_calibrated = true;
        if (rank == 0u) {
            std::printf("[CLOCK-ALIGN] calibrated world=%u max_err_bound=%.2f us lead_us=%llu\n",
                        world, static_cast<double>(max_errb) / kCyclesPerUs,
                        static_cast<unsigned long long>(clock_align_lead_us));
            std::fflush(stdout);
        }
    };

    auto schedule_clock_release = [&](int64_t& out_ref_cycle) {
        out_ref_cycle = 0;
        if (!enable_clock_align || !clock_calibrated) return;
        // Read current device cycle via sleep_until(0)
        struct { uint64_t deadline; void* cycles; } zargs{0ull, d_clock_release};
        aclrtLaunchKernelAttr kattr{};
        kattr.id = ACL_RT_LAUNCH_KERNEL_ATTR_TIMEOUT;
        kattr.value.timeout = 15u;
        aclrtLaunchKernelCfg kcfg{&kattr, 1u};
        ACL_CHECK(aclrtLaunchKernelWithHostArgs(clock_sleep_func, 1u, stream, &kcfg, &zargs, sizeof(zargs), nullptr, 0));
        ACL_CHECK(aclrtSynchronizeStream(stream));
        int64_t h_rel[2] = {0, 0};
        ACL_CHECK(aclrtMemcpy(h_rel, sizeof(h_rel), d_clock_release, sizeof(h_rel), ACL_MEMCPY_DEVICE_TO_HOST));
        int64_t send_cyc = h_rel[1];
        std::vector<int64_t> all_cyc(world, 0);
        coord.allgather_i64(&send_cyc, all_cyc.data(), 1u);
        const int64_t tick = static_cast<int64_t>(1000ull * kCyclesPerUs);
        const int64_t ref_cycle =
            ((all_cyc[0] + static_cast<int64_t>(clock_align_lead_us * kCyclesPerUs) + tick - 1) / tick) * tick;
        out_ref_cycle = ref_cycle;
        const uint64_t local_deadline = static_cast<uint64_t>(ref_cycle - clock_offset_cycles);
        struct { uint64_t deadline; void* cycles; } wargs{local_deadline, d_clock_release};
        ACL_CHECK(aclrtLaunchKernelWithHostArgs(clock_sleep_func, 1u, stream, &kcfg, &wargs, sizeof(wargs), nullptr, 0));
    };

    auto check_clock_release_skew = [&](int64_t ref_cycle, double& out_skew_us, bool& out_missed) {
        out_skew_us = 0.0;
        out_missed = false;
        if (!enable_clock_align || !clock_calibrated || ref_cycle == 0) return;
        int64_t h_rel[2] = {0, 0};
        ACL_CHECK(aclrtMemcpy(h_rel, sizeof(h_rel), d_clock_release, sizeof(h_rel), ACL_MEMCPY_DEVICE_TO_HOST));
        int64_t obs[2] = {h_rel[0] + clock_offset_cycles, h_rel[1] + clock_offset_cycles};
        std::vector<int64_t> all_obs(static_cast<size_t>(world) * 2u, 0);
        coord.allgather_i64(obs, all_obs.data(), 2u);
        int64_t min_rel = all_obs[1], max_rel = all_obs[1];
        for (uint32_t r0 = 0u; r0 < world; ++r0) {
            const int64_t s = all_obs[static_cast<size_t>(r0) * 2u + 0u];
            const int64_t e = all_obs[static_cast<size_t>(r0) * 2u + 1u];
            if (!(s < ref_cycle && ref_cycle <= e)) out_missed = true;
            if (e < min_rel) min_rel = e;
            if (e > max_rel) max_rel = e;
        }
        out_skew_us = static_cast<double>(max_rel - min_rel) / kCyclesPerUs;
    };

    // Precompute Zipf CDF over all E experts with a deterministic coprime permutation so hot experts
    // spread realistically across ranks.
    std::vector<double> zipf_cdf(E + 1u, 0.0);
    if (route_dist_id == 3u) {
        double total_w = 0.0;
        for (uint32_t e = 0u; e < E; ++e) {
            const uint32_t pop = (e * 131u + 17u) % E;
            total_w += 1.0 / std::pow(static_cast<double>(pop + 1u), route_alpha);
            zipf_cdf[e + 1u] = total_w;
        }
        for (uint32_t e = 1u; e <= E; ++e) zipf_cdf[e] /= total_w;
        zipf_cdf[E] = 1.0;
    }

    auto splitmix64 = [](uint64_t x) -> uint64_t {
        x += 0x9e3779b97f4a7c15ull;
        x = (x ^ (x >> 30u)) * 0xbf58476d1ce4e5b9ull;
        x = (x ^ (x >> 27u)) * 0x94d049bb133111ebull;
        return x ^ (x >> 31u);
    };

    auto fill_routes = [&](uint32_t T_use, uint32_t seed_off, bool report_skew = false) {
        std::vector<int64_t> h_idx(static_cast<size_t>(Tmax) * kP, -1);
        std::vector<float> h_w(static_cast<size_t>(Tmax) * kP, 0.0f);
        std::vector<uint32_t> local_exp_cnt(E, 0u);
        std::vector<uint32_t> local_rank_cnt(world, 0u);
        uint32_t picked[kP];
        for (uint32_t t = 0u; t < T_use; ++t) {
            for (uint32_t p = 0u; p < kP; ++p) {
                uint32_t exp_id = 0u;
                if (route_dist_id == 0u) {
                    // balanced
                    const uint32_t gidx = t * kP + p;
                    const uint32_t dst_r = (rank + gidx + seed_off) % world;
                    const uint32_t e_loc = ((gidx / world) + (rank % kL)) % kL;
                    exp_id = dst_r * kL + e_loc;
                } else if (route_dist_id == 1u) {
                    // hot_expert: rank-balanced (1.0x), e0 gets 5/6 of all traffic (~5.0x = 80 rows/src > 64 UB cap!)
                    if (p < 5u) {
                        const uint32_t dst_r = (rank + t * 5u + p + seed_off) % world;
                        exp_id = dst_r * kL + 0u;
                    } else {
                        const uint32_t dst_r = (rank + t + seed_off) % world;
                        const uint32_t e_loc = 1u + ((t + rank + seed_off) % (kL - 1u));
                        exp_id = dst_r * kL + e_loc;
                    }
                } else if (route_dist_id == 2u) {
                    // hot_rank: 8 hot ranks (one per 8-card node: 0,8,16,...,56) get 3.33x rank load
                    const uint32_t num_hot = std::min<uint32_t>(8u, world);
                    const uint32_t stride = (world >= 8u) ? (world / 8u) : 1u;
                    if (p < 2u) {
                        const uint32_t hr = ((rank + t * 2u + p + seed_off) % num_hot) * stride;
                        const uint32_t e_loc = (t + rank + p) % kL;
                        exp_id = hr * kL + e_loc;
                    } else {
                        const uint32_t dst_r = (rank + t * 4u + (p - 2u) + seed_off) % world;
                        uint32_t e_loc = ((t / world) + rank + p) % kL;
                        exp_id = dst_r * kL + e_loc;
                    }
                } else if (route_dist_id == 3u) {
                    // zipf: power-law across all E experts with distinct top-K draws per token
                    for (uint32_t att = 0u; att < 128u; ++att) {
                        const uint64_t h = splitmix64(
                            (static_cast<uint64_t>(rank) << 40u) ^
                            (static_cast<uint64_t>(t) << 20u) ^
                            (static_cast<uint64_t>(p) << 12u) ^
                            (static_cast<uint64_t>(seed_off) << 7u) ^ att);
                        const double u = static_cast<double>(h >> 11u) * (1.0 / 9007199254740992.0);
                        auto it = std::upper_bound(zipf_cdf.begin() + 1, zipf_cdf.end(), u);
                        uint32_t cand = static_cast<uint32_t>(std::distance(zipf_cdf.begin() + 1, it));
                        if (cand >= E) cand = E - 1u;
                        bool dup = false;
                        for (uint32_t q = 0u; q < p; ++q) {
                            if (picked[q] == cand) { dup = true; break; }
                        }
                        if (!dup) { exp_id = cand; break; }
                    }
                } else {
                    // extreme_exp: 640/1024 tokens from EVERY rank hit expert 0 (rank 0, e0) -> 640 > 512 legacy cap!
                    const uint32_t hot_thresh = (T_use * 5u) / 8u;
                    if (p == 0u && t < hot_thresh) {
                        exp_id = 0u;
                    } else {
                        const uint32_t gidx = t * kP + p + rank * 7u + seed_off * 13u;
                        exp_id = 1u + (gidx % (E - 1u));
                    }
                }
                // Guarantee strict distinctness within token t (fallback linear probe if needed)
                for (uint32_t guard = 0u; guard < E; ++guard) {
                    bool dup = false;
                    for (uint32_t q = 0u; q < p; ++q) {
                        if (picked[q] == exp_id) { dup = true; break; }
                    }
                    if (!dup) break;
                    exp_id = (exp_id + 1u) % E;
                }
                picked[p] = exp_id;
                h_idx[static_cast<size_t>(t) * kP + p] = static_cast<int64_t>(exp_id);
                h_w[static_cast<size_t>(t) * kP + p] = 0.125f * static_cast<float>((p % 4u) + 1u);
                ++local_exp_cnt[exp_id];
                ++local_rank_cnt[exp_id / kL];
            }
        }
        ACL_CHECK(aclrtMemcpy(d_idx, idx_bytes, h_idx.data(), idx_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
        ACL_CHECK(aclrtMemcpy(d_w, w_bytes, h_w.data(), w_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
        if (report_skew) {
            uint32_t my_max_src_exp = 0u, my_max_src_rank = 0u;
            for (uint32_t e = 0u; e < E; ++e) my_max_src_exp = std::max(my_max_src_exp, local_exp_cnt[e]);
            for (uint32_t r2 = 0u; r2 < world; ++r2) my_max_src_rank = std::max(my_max_src_rank, local_rank_cnt[r2]);
            std::vector<uint32_t> glob_exp(E, 0u);
            for (uint32_t e = 0u; e < E; ++e) glob_exp[e] = coord.reduce_sum_u32(local_exp_cnt[e]);
            const uint32_t g_max_se = static_cast<uint32_t>(coord.reduce_max(static_cast<double>(my_max_src_exp)));
            const uint32_t g_max_sr = static_cast<uint32_t>(coord.reduce_max(static_cast<double>(my_max_src_rank)));
            if (rank == 0u) {
                uint32_t min_r = 0xffffffffu, max_r = 0u, max_e = 0u, max_blks = 0u;
                uint64_t tot = 0u;
                for (uint32_t r2 = 0u; r2 < world; ++r2) {
                    uint32_t rsum = 0u, rblks = 0u;
                    for (uint32_t el = 0u; el < kL; ++el) {
                        const uint32_t ec = glob_exp[r2 * kL + el];
                        rsum += ec;
                        rblks += ceil_div_u32(ec, kBlockM);
                        if (ec > max_e) max_e = ec;
                    }
                    tot += rsum;
                    if (rsum < min_r) min_r = rsum;
                    if (rsum > max_r) max_r = rsum;
                    if (rblks > max_blks) max_blks = rblks;
                }
                const double avg_r = static_cast<double>(tot) / static_cast<double>(world);
                const double avg_e = static_cast<double>(tot) / static_cast<double>(E);
                std::printf(
                    "[MULTIRANK-SKEW] dist=%s alpha=%.2f T=%u min_rank=%u avg_rank=%.0f max_rank=%u(%.2fx) "
                    "max_exp=%u(%.2fx) max_src_exp=%u max_src_rank=%u max_blks=%u B=%u\n",
                    route_dist.c_str(), route_alpha, T_use, min_r, avg_r, max_r,
                    avg_r > 0.0 ? max_r / avg_r : 0.0, max_e,
                    avg_e > 0.0 ? max_e / avg_e : 0.0, g_max_se, g_max_sr, max_blks, B);
                std::fflush(stdout);
            }
        }
    };

    const uint32_t block_dim = kMaxAICores;
    aclrtEvent ev_s = nullptr, ev_e = nullptr;
    ACL_CHECK(aclrtCreateEvent(&ev_s));
    ACL_CHECK(aclrtCreateEvent(&ev_e));

    auto select_channels = [&](uint32_t scheduled_bs, uint32_t local_tokens) {
        const bool fullmesh = policy.fullmesh(scheduled_bs);
        const bool use_hybrid_table = !use_split32 && d_hybrid != nullptr && !fullmesh;
        run.shape.num_tokens = local_tokens;
        run.comm_channels_ptr = reinterpret_cast<uint64_t>((use_hybrid_table ? hybrid : channels).data());
        validate_dispatch_config(run, /*require_comm_table=*/world > 1u);
        run.comm_channels_ptr = reinterpret_cast<uint64_t>(use_hybrid_table ? d_hybrid : d_ch);
        if (use_split32) {
            if (send_order == SendOrderMode::kHalf16OutFmFirst) {
                return enable_rank_cq ? "split32-out-fm-first-rankcq" : "split32-out-fm-first-perqp";
            }
            if (send_order == SendOrderMode::kHalf16InFirst) {
                return enable_rank_cq ? "split32-in-first-rankcq" : "split32-in-first-perqp";
            }
            return "split32-flat";
        }
        return !use_urma_backend ? "mte-write" : (fullmesh ? "urma-fullmesh" : "urma+mte-intra");
    };

    auto run_one_round = [&](uint32_t ep, uint32_t T_use, bool sentinel_x1, bool use_clock_align_round,
                             double* ev_us_out, double* skew_us_out = nullptr, bool* missed_out = nullptr) {
        run.epoch = ep;
        run.shape.num_tokens = T_use;
        run.flags &= ~kFlagSmallBatch4;
        if (T_use == 0u) {
            run.input_x = reinterpret_cast<uint64_t>(d_x);  // F=1 requires non-null input_x
        }
        ACL_CHECK(aclrtMemset(static_cast<uint8_t*>(d_ws) + run.regions.local_signal_zero_begin,
                              static_cast<size_t>(run.regions.local_signal_zero_bytes), 0,
                              static_cast<size_t>(run.regions.local_signal_zero_bytes)));
        if (sentinel_x1) {
            ACL_CHECK(aclrtMemset(static_cast<uint8_t*>(d_ws) + run.regions.x1.offset,
                                  static_cast<size_t>(run.regions.x1.bytes), 0xA5,
                                  static_cast<size_t>(run.regions.x1.bytes)));
        }
        ACL_CHECK(aclrtMemcpy(d_run, sizeof(RunConfig), &run, sizeof(RunConfig), ACL_MEMCPY_HOST_TO_DEVICE));
        ACL_CHECK(aclrtSynchronizeStream(stream));
        coord.barrier();

        int64_t ref_cycle = 0;
        if (use_clock_align_round) {
            schedule_clock_release(ref_cycle);
        }

        struct { void* run_ptr; } args{d_run};
        aclrtLaunchKernelAttr kattr{};
        kattr.id = ACL_RT_LAUNCH_KERNEL_ATTR_TIMEOUT;
        kattr.value.timeout = 15u;
        aclrtLaunchKernelCfg kcfg{&kattr, 1u};
        ACL_CHECK(aclrtRecordEvent(ev_s, stream));
        ACL_CHECK(aclrtLaunchKernelWithHostArgs(func_handle, block_dim, stream, &kcfg, &args, sizeof(args), nullptr, 0));
        ACL_CHECK(aclrtRecordEvent(ev_e, stream));
        ACL_CHECK(aclrtSynchronizeStream(stream));
        float ms = 0.0f;
        ACL_CHECK(aclrtEventElapsedTime(&ms, ev_s, ev_e));
        if (ev_us_out) *ev_us_out = static_cast<double>(ms) * 1000.0;
        if (use_clock_align_round) {
            double sk = 0.0;
            bool missed = false;
            check_clock_release_skew(ref_cycle, sk, missed);
            if (skew_us_out) *skew_us_out = sk;
            if (missed_out) *missed_out = missed;
        }
        coord.barrier();
    };

    // Empty last rank and epoch reuse. Auto adds a return to hybrid after the largest BS.
    if (run_verify) {
        uint32_t local_err = 0u;
        const uint32_t epochs[] = {7u, 12u, 19u, 26u};
        const uint32_t verify_ts[] = {std::min(64u, Tmax), std::min(128u, Tmax), Tmax,
                                      std::min(policy.urma_min_bs - 1u, Tmax)};
        const uint32_t rounds = automatic && intra_node_urma ? 4u : 3u;
        const char* mode_tag = nullptr;
        for (uint32_t ri = 0u; ri < rounds; ++ri) {
            const uint32_t verify_T = (world > 1u && rank == world - 1u && ri == 0u) ? 0u : verify_ts[ri];
            mode_tag = select_channels(verify_ts[ri], verify_T);
            if (automatic && rank == 0u) {
                std::printf("[DISPATCH-AUTO] epoch=%u BS=%u min_bs=%u mode=%s\n",
                            epochs[ri], verify_ts[ri], policy.urma_min_bs, mode_tag);
            }
            fill_routes(verify_T, ri * 3u, false);
            run_one_round(epochs[ri], verify_T, /*sentinel_x1=*/true, /*use_clock_align_round=*/false, nullptr);

            uint32_t h_dend = 0u, h_nblocks = 0u, h_rr = 0u;
            ACL_CHECK(aclrtMemcpy(&h_dend, 4, static_cast<uint8_t*>(d_ws) + run.regions.d_end.offset, 4, ACL_MEMCPY_DEVICE_TO_HOST));
            ACL_CHECK(aclrtMemcpy(&h_nblocks, 4, static_cast<uint8_t*>(d_ws) + run.regions.nblocks.offset, 4, ACL_MEMCPY_DEVICE_TO_HOST));
            ACL_CHECK(aclrtMemcpy(&h_rr, 4, static_cast<uint8_t*>(d_ws) + run.regions.route_ready.offset, 4, ACL_MEMCPY_DEVICE_TO_HOST));
            if (h_dend != epochs[ri] || h_rr != epochs[ri]) {
                ErrorRecord er{};
                ACL_CHECK(aclrtMemcpy(&er, sizeof(er),
                                      static_cast<uint8_t*>(d_ws) + run.regions.error_slots.offset +
                                          static_cast<uint32_t>(PoolId::kD) * sizeof(ErrorSlot),
                                      sizeof(er), ACL_MEMCPY_DEVICE_TO_HOST));
                if (rank == 0u || er.code != 0u) {
                    std::fprintf(rank == 0u ? stdout : stderr,
                                 "[DIAG r=%u ep=%u] dend=%u rr=%u nblocks=%u err(code=%u kind=%u id=%u exp=%u obs=%u)\n",
                                 rank, epochs[ri], h_dend, h_rr, h_nblocks, er.code, er.object_kind, er.object_id, er.expected, er.observed);
                    std::fflush(rank == 0u ? stdout : stderr);
                }
                ++local_err;
            }
            if (rank == 0u && ri == 0u) {
                std::printf("[DIAG r=0 ep=%u] dend=%u rr=%u nblocks=%u\n", epochs[ri], h_dend, h_rr, h_nblocks);
                std::fflush(stdout);
            }

            // Verify every emitted block: BlockDesc (128B-strided!), RowDesc, X1/SF1 byte-exact, shared 0xA5 sentinel
            std::vector<uint8_t> h_blks_raw(static_cast<size_t>(h_nblocks) * kBlockDescStrideBytes);
            if (h_nblocks > 0u) {
                ACL_CHECK(aclrtMemcpy(h_blks_raw.data(), h_blks_raw.size(),
                                      static_cast<uint8_t*>(d_ws) + run.regions.block_desc.offset,
                                      h_blks_raw.size(), ACL_MEMCPY_DEVICE_TO_HOST));
            }
            std::vector<RowDesc> h_rows(kBlockM);
            std::vector<uint8_t> h_x1(static_cast<size_t>(kBlockM) * kH);
            const uint32_t sf_row_b = static_cast<uint32_t>(sf1_row_bytes(kH));
            std::vector<int16_t> h_sf1(static_cast<size_t>(kBlockM) * (sf_row_b / sizeof(int16_t)));
            uint32_t local_recv_rows = 0u;
            for (uint32_t s = 0u; s < h_nblocks; ++s) {
                BlockDesc bd{};
                std::memcpy(&bd, h_blks_raw.data() + static_cast<size_t>(s) * kBlockDescStrideBytes, sizeof(BlockDesc));
                if (bd.epoch != epochs[ri] || bd.valid == 0u || bd.valid > kBlockM) { ++local_err; break; }
                local_recv_rows += bd.valid;
                ACL_CHECK(aclrtMemcpy(h_rows.data(), bd.valid * sizeof(RowDesc),
                                      static_cast<uint8_t*>(d_ws) + run.regions.row_desc.offset +
                                          static_cast<uint64_t>(s) * kBlockM * sizeof(RowDesc),
                                      bd.valid * sizeof(RowDesc), ACL_MEMCPY_DEVICE_TO_HOST));
                ACL_CHECK(aclrtMemcpy(h_x1.data(), static_cast<size_t>(bd.valid) * kH,
                                      static_cast<uint8_t*>(d_ws) + run.regions.x1.offset +
                                          static_cast<uint64_t>(s) * kBlockM * kH,
                                      static_cast<size_t>(bd.valid) * kH, ACL_MEMCPY_DEVICE_TO_HOST));
                if (bd.kind == static_cast<uint32_t>(BlockKind::kShared)) {
                    // ShareGMM1 data prep is no longer performed by Dispatch.
                    ++local_err;
                } else {
                    ACL_CHECK(aclrtMemcpy(h_sf1.data(), static_cast<size_t>(bd.valid) * sf_row_b,
                                          static_cast<uint8_t*>(d_ws) + run.regions.sf1.offset +
                                              static_cast<uint64_t>(s) * kBlockM * sf_row_b,
                                          static_cast<size_t>(bd.valid) * sf_row_b, ACL_MEMCPY_DEVICE_TO_HOST));
                    for (uint32_t m = 0u; m < bd.valid; ++m) {
                        const uint32_t sr = h_rows[m].src_rank;
                        const uint32_t tk = h_rows[m].token;
                        for (uint32_t c = 0u; c < kH; c += 257u) {
                            if (h_x1[static_cast<size_t>(m) * kH + c] != expected_x_byte(sr, tk, c)) { ++local_err; break; }
                        }
                        const uint32_t sf_cols = sf_row_b / static_cast<uint32_t>(sizeof(int16_t));
                        if (h_sf1[static_cast<size_t>(m) * sf_cols] != expected_sf_word(sr, tk, 0u)) ++local_err;
                    }
                }
            }
            const uint32_t glob_recv = coord.reduce_sum_u32(local_recv_rows);
            const uint32_t glob_sent = coord.reduce_sum_u32(verify_T * kP);
            if (rank == 0u && glob_recv != glob_sent) {
                std::printf("[DIAG-SUM ep=%u] glob_recv=%u != glob_sent=%u\n", epochs[ri], glob_recv, glob_sent);
                ++local_err;
            }
        }
        uint32_t total_err = coord.reduce_sum_u32(local_err);
        coord.bcast(&total_err, sizeof(total_err));
        if (rank == 0u) {
            std::printf("[MULTIRANK-VERIFY] world=%u N_D=%u E=%u mode=%s rounds=%u empty_last_rank=1 total_err=%u -> %s\n",
                        world, N_D, E, automatic ? "auto" : mode_tag, rounds, total_err, total_err == 0u ? "PASS" : "FAIL");
            std::fflush(stdout);
        }
        if (total_err != 0u) {
            coord.close_all();
            return 1;
        }
    }

    // Calibrate inter-rank device clocks once before performance sweep / trace
    calibrate_clocks();

    // === TEST 3: Multi-rank performance sweep ===
    uint32_t ep = 100u;
    if (run_bench) {
        for (uint32_t T_use : t_list) {
            if (T_use > Tmax) continue;
            const char* mode_tag = select_channels(T_use, T_use);
            fill_routes(T_use, 0u, true);
            for (uint32_t w = 0u; w < bench_warmup; ++w) run_one_round(ep++, T_use, false, false, nullptr);
            std::vector<double> max_rank_us;
            std::vector<double> mean_rank_us;
            max_rank_us.reserve(bench_iters);
            mean_rank_us.reserve(bench_iters);
            double max_skew_us = 0.0;
            uint32_t missed_deadlines = 0u;
            for (uint32_t it = 0u; it < bench_iters; ++it) {
                double us = 0.0;
                double sk = 0.0;
                bool missed = false;
                run_one_round(ep++, T_use, false, enable_clock_align, &us, &sk, &missed);
                const double mx = coord.reduce_max(us);
                const double avg = coord.reduce_sum_double(us) / static_cast<double>(world);
                if (rank == 0u) {
                    max_rank_us.push_back(mx);
                    mean_rank_us.push_back(avg);
                    if (sk > max_skew_us) max_skew_us = sk;
                    if (missed) ++missed_deadlines;
                }
            }
            if (rank == 0u && bench_iters > 0u) {
                std::sort(max_rank_us.begin(), max_rank_us.end());
                std::sort(mean_rank_us.begin(), mean_rank_us.end());
                double sum_max = 0.0;
                for (double v : max_rank_us) sum_max += v;
                std::printf(
                    "[MULTIRANK-BENCH] world=%u N_D=%u T=%u P=%u E=%u F=%u mode=%s clock_align=%u "
                    "warmup=%u iters=%u max_rank_mean=%.2f p50=%.2f p95=%.2f mean_rank_p50=%.2f "
                    "max_skew=%.2f missed=%u us\n",
                    world, N_D, T_use, kP, E, kF, mode_tag,
                    enable_clock_align ? 1u : 0u, bench_warmup, bench_iters,
                    sum_max / bench_iters, max_rank_us[bench_iters / 2],
                    max_rank_us[static_cast<size_t>(bench_iters * 0.95)],
                    mean_rank_us[bench_iters / 2], max_skew_us, missed_deadlines);
                std::fflush(stdout);
            }
        }
    }

    // === TEST 4: Independent Multi-Rank PhaseTrace ===
    if (run_trace) {
        const std::vector<uint32_t> trace_ts =
            (phase == "trace") ? t_list : std::vector<uint32_t>{std::min<uint32_t>(256u, Tmax)};
        const uint32_t lane_cap = kDefaultTraceLaneCapacity;
        const size_t tbytes = static_cast<size_t>(trace_buffer_bytes(N_D, lane_cap));
        void* d_trace = nullptr;
        ACL_CHECK(aclrtMalloc(&d_trace, tbytes, ACL_MEM_MALLOC_HUGE_FIRST));
        for (uint32_t T_use : trace_ts) {
            if (T_use > Tmax) continue;
            const char* mode_tag = select_channels(T_use, T_use);
            fill_routes(T_use, 0u, false);
            ACL_CHECK(aclrtMemset(d_trace, tbytes, 0, tbytes));
            run.epoch = ep++;
            run.shape.num_tokens = T_use;
            ACL_CHECK(aclrtMemset(static_cast<uint8_t*>(d_ws) + run.regions.local_signal_zero_begin,
                                  static_cast<size_t>(run.regions.local_signal_zero_bytes), 0,
                                  static_cast<size_t>(run.regions.local_signal_zero_bytes)));
            ACL_CHECK(aclrtMemcpy(d_run, sizeof(RunConfig), &run, sizeof(RunConfig), ACL_MEMCPY_HOST_TO_DEVICE));
            ACL_CHECK(aclrtSynchronizeStream(stream));
            coord.barrier();

            int64_t ref_cycle = 0;
            if (enable_clock_align) {
                schedule_clock_release(ref_cycle);
            }

            struct { void* r; void* t; uint32_t c; } targs{d_run, d_trace, lane_cap};
            aclrtLaunchKernelAttr kattr{};
            kattr.id = ACL_RT_LAUNCH_KERNEL_ATTR_TIMEOUT;
            kattr.value.timeout = 15u;
            aclrtLaunchKernelCfg kcfg{&kattr, 1u};
            ACL_CHECK(aclrtLaunchKernelWithHostArgs(traced_func, block_dim, stream, &kcfg, &targs, sizeof(targs), nullptr, 0));
            ACL_CHECK(aclrtSynchronizeStream(stream));
            double trace_skew_us = 0.0;
            bool trace_missed = false;
            if (enable_clock_align) {
                check_clock_release_skew(ref_cycle, trace_skew_us, trace_missed);
            }
            coord.barrier();

            if (rank == 0u) {
                std::vector<uint64_t> h_trace(tbytes / sizeof(uint64_t), 0u);
                ACL_CHECK(aclrtMemcpy(h_trace.data(), tbytes, d_trace, tbytes, ACL_MEMCPY_DEVICE_TO_HOST));
                const auto tsum = summarize_dispatch_trace(h_trace.data(), N_D, lane_cap);
                std::printf("[MULTIRANK-TRACE] world=%u N_D=%u T=%u mode=%s clock_align=%u skew=%.2f us rank=0\n",
                            world, N_D, T_use, mode_tag,
                            enable_clock_align ? 1u : 0u, trace_skew_us);
                print_dispatch_trace_summary(tsum);
                if (!trace_dir.empty()) {
                    const std::string jpath = trace_dir + "/T" + std::to_string(T_use) + "_rank0000_trace.json";
                    const bool ok = export_dispatch_chrome_trace_json(h_trace.data(), N_D, lane_cap, jpath.c_str());
                    std::printf("[MULTIRANK-TRACE-JSON] path=%s ok=%u\n", jpath.c_str(), ok ? 1u : 0u);
                }
                std::fflush(stdout);
            }
        }
        ACL_CHECK(aclrtFree(d_trace));
    }

    ACL_CHECK(aclrtDestroyEvent(ev_e));
    ACL_CHECK(aclrtDestroyEvent(ev_s));
    ACL_CHECK(aclrtFree(d_run));
    ACL_CHECK(aclrtFree(d_w));
    ACL_CHECK(aclrtFree(d_idx));
    ACL_CHECK(aclrtFree(d_clock_release));
    ACL_CHECK(aclrtFree(d_clock_samples));
    ACL_CHECK(aclrtFree(d_sym_offsets));
    if (owns_d_sym_alloc && d_sym != nullptr) ACL_CHECK(aclrtFree(d_sym));
    if (d_ch) ACL_CHECK(aclrtFree(d_ch));
    if (d_hybrid) ACL_CHECK(aclrtFree(d_hybrid));
    ACL_CHECK(aclrtDestroyStream(stream));
    coord.barrier();
    coord.close_all();
    if (use_urma_backend) {
        txr.destroy();
    } else if (comm != nullptr) {
        HCCL_CHECK(HcclCommDestroy(comm));
    }
    ACL_CHECK(aclrtResetDevice(local_dev));
    ACL_CHECK(aclFinalize());
    return 0;
}
