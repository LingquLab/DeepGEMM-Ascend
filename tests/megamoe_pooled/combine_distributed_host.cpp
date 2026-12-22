// Copyright (c) 2026, DeepGEMM Ascend contributors.
// One ACL process per NPU runs the new pooled Combine with Mock D/G snapshots.
// TileXR owns registered peer memory and queues until global retirement/close.
#include "combine_distributed.hpp"
#include "combine_clock.hpp"
#include "combine_snapshot_entry.hpp"
#include <chrono>
#include <deep_gemm/megamoe_pooled/combine/channels.hpp>
#include <deep_gemm/megamoe_pooled/combine/engine.hpp>
#include <deep_gemm/comm/tilexr_channel.hpp>
#include <acl/acl.h>
#include <tilexr/comm/api.h>
#include <tilexr/comm/types.h>
#include <tilexr/comm/udma/types.h>
#include <arpa/inet.h>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#ifdef DEEP_GEMM_COMBINE_TRACE
#include "combine_trace.hpp"
#endif

namespace t = pooled_combine_test;
namespace p = deep_gemm::megamoe_pooled;
namespace c = p::combine;
namespace pc = pooled_combine_clock;
namespace {
constexpr uint32_t kQps = 32;
constexpr uint64_t kPayloadOffset = TileXR::TILEXR_FLAG_BUFF_BYTES;

void acl_check(aclError status, const char* operation) {
    t::require(status == ACL_SUCCESS, std::string(operation) + ": ACL status " + std::to_string(status));
}
void tilexr_check(int status, const char* operation) {
    t::require(status == TileXR::TILEXR_SUCCESS, std::string(operation) + ": TileXR status " + std::to_string(status));
}
template <class T> T read_device(uint64_t address) {
    T value{};
    acl_check(aclrtMemcpy(&value, sizeof(value), reinterpret_cast<void*>(address), sizeof(value),
                         ACL_MEMCPY_DEVICE_TO_HOST), "read TileXR metadata");
    return value;
}
struct Buffer {
    void* data = nullptr;
    uint64_t bytes = 0;
    void allocate(uint64_t size) {
        bytes = size;
        acl_check(aclrtMalloc(&data, size, ACL_MEM_MALLOC_HUGE_FIRST), "allocate");
    }
    uint64_t address() const { return reinterpret_cast<uintptr_t>(data); }
    void upload(const void* source, uint64_t count) const {
        acl_check(aclrtMemcpy(data, bytes, source, count, ACL_MEMCPY_HOST_TO_DEVICE), "upload");
    }
    void close() {
        if (data) { acl_check(aclrtFree(data), "free"); data = nullptr; }
    }
};

struct Runtime {
    using Gather = int(*)(TileXRCommPtr, const void*, size_t, void*, uint32_t);
    t::Options options;
    TileXRCommPtr comm = nullptr;
    TileXR::CommArgs* args = nullptr;
    Gather all_gather = nullptr;
    aclrtStream stream = nullptr;
    aclrtBinHandle binary = nullptr;
    aclrtFuncHandle kernel = nullptr;
    aclrtFuncHandle sample_clock = nullptr, release_clock = nullptr;
    Buffer clock_bases, clock_data;
    uint64_t mailbox = 0;
    int64_t reference = 0, deadline = 0;
    pc::Model model{};
    Buffer output, weights, config, descriptors, handles;
    static constexpr uint64_t table_version = 2;
    uint32_t six_port_qps = 16u, two_port_qps = 16u;
    Buffer peers;
    t::PeerTableKey peer_key{};

    // Called after retirement, host validation and upload, before the start
    // barrier. A failed build cannot publish a partially initialized table.
    void prepare_peers(const p::RunConfig& run) {
        const auto key = t::peer_table_key(run);
        if (peers.data && peer_key == key) return;
        const auto start = std::chrono::steady_clock::now();
        peers.close();
        const auto layout = c::peer_table(run);
        if (!layout.senders) return;
        peers.allocate(layout.bytes());
        acl_check(aclrtMemset(peers.data, peers.bytes, 0, peers.bytes), "clear peer table");
        aclrtFuncHandle prepare = nullptr;
        acl_check(aclrtBinaryGetFunction(binary, "pooled_combine_prepare_peers", &prepare), "find peer setup");
        struct { void* config; void* table; uint64_t bytes; } params{config.data, peers.data, peers.bytes};
        acl_check(aclrtLaunchKernelWithHostArgs(prepare, layout.senders, stream, nullptr,
                  &params, sizeof(params), nullptr, 0), "prepare peer table");
        acl_check(aclrtSynchronizeStream(stream), "retire I5 setup");
        std::vector<c::PeerBinding> bindings(layout.senders);
        const auto bytes = layout.senders * sizeof(c::PeerBinding);
        acl_check(aclrtMemcpy(bindings.data(), bytes, reinterpret_cast<void*>(peers.address() + layout.binding_offset()),
                             bytes, ACL_MEMCPY_DEVICE_TO_HOST), "read peer bindings");
        for (const auto& binding : bindings)
            t::require(layout.valid(binding, run.shape.rank), "peer registration or queue validation failed");
        peer_key = key;
        const auto us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start);
        std::printf("COMBINE_PEER_SETUP rank=%u epoch=%u bytes=%u setup_host_us=%.3f\n",
                    run.shape.rank, run.epoch, layout.bytes(), us.count());
    }
#ifdef DEEP_GEMM_COMBINE_TRACE
    Buffer traces;
    static constexpr size_t trace_bytes = sizeof(pooled_combine_trace::Output);
#else
    static constexpr size_t trace_bytes = 0;
#endif

    template <class T> std::vector<T> gather(const T& value) const {
        std::vector<T> result(options.world());
        tilexr_check(all_gather(comm, &value, sizeof(T), result.data(), options.timeout * 1000u),
                     "HostAllGatherTimeout");
        return result;
    }
    void barrier(uint64_t phase) const {
        for (const auto value : gather(phase)) t::require(value == phase, "collective phase mismatch");
    }
#ifdef DEEP_GEMM_COMBINE_TRACE
    void trace_barrier(uint32_t epoch, const std::vector<pooled_combine_trace::Output>& traces) const {
        const uint64_t phase = uint64_t{epoch} * 4u + 3u;
        if (!model.valid) return barrier(phase);
        uint64_t entry = UINT64_MAX;
        for (const auto& record : traces) entry = std::min(entry, record.ticks[pooled_combine_trace::entry]);
        // Local entry - local deadline = corrected entry - common reference.
        // Piggyback on the existing verification barrier, with no new launch gate.
        t::require(entry >= static_cast<uint64_t>(deadline), "trace entry precedes clock release");
        const auto all = gather(std::array<uint64_t, 2>{phase, entry - deadline});
        uint32_t first = 0, last = 0;
        for (uint32_t k = 0; k < options.world(); ++k) {
            t::require(all[k][0] == phase, "collective phase mismatch");
            if (all[k][1] < all[first][1]) first = k;
            if (all[k][1] > all[last][1]) last = k;
        }
        if (!options.rank())
            std::printf("COMBINE_START epoch=%u first_rank=%u last_rank=%u entry_skew_ticks=%llu\n",
                        epoch, first, last, static_cast<unsigned long long>(all[last][1] - all[first][1]));
    }
#endif
    void prepare_clock(uint64_t workspace_bytes) {
        if (!options.clock_align) return;
        using Box = pc::ca::Mailbox;
        const uint64_t world = options.world();
        const uint64_t begin = (kPayloadOffset + workspace_bytes + alignof(Box) - 1) & ~(uint64_t{alignof(Box)} - 1);
        bool valid = c::contains(args->peerMemBytes, begin, world * sizeof(Box));
        std::vector<uint64_t> addresses(world);
        for (uint32_t k = 0; k < world; ++k) {
            // Only rank zero writes every peer. Other ranks only write rank zero.
            if (options.rank() && k && k != options.rank()) continue;
            const auto base = reinterpret_cast<uintptr_t>(args->peerMems[k]);
            if (!base || base > UINT64_MAX - begin || (base + begin) % alignof(Box)) valid = false;
            addresses[k] = base + begin;
        }
        for (auto ok : gather(uint32_t{valid}))
            t::require(ok, "clock mailbox requires mapped peer memory and space after workspace");
        mailbox = addresses[options.rank()];
        clock_bases.allocate(world * sizeof(uint64_t));
        clock_bases.upload(addresses.data(), clock_bases.bytes);
        clock_data.allocate(sizeof(pc::Samples));
        acl_check(aclrtBinaryGetFunction(binary, "pooled_clock_sample", &sample_clock), "find clock sampler");
        acl_check(aclrtBinaryGetFunction(binary, "pooled_clock_release", &release_clock), "find clock release");
    }
    void align_epoch(uint32_t epoch) {
        const auto bytes = options.world() * sizeof(pc::ca::Mailbox);
        acl_check(aclrtMemset(reinterpret_cast<void*>(mailbox), bytes, 0, bytes), "clear clock mailbox");
        acl_check(aclrtMemset(clock_data.data, clock_data.bytes, 0, clock_data.bytes), "clear clock samples");
        acl_check(aclrtSynchronizeStream(stream), "before clock calibration");
        barrier(uint64_t{epoch} << 32);
        struct { void* bases; void* data; uint32_t rank, world; } sample{
            clock_bases.data, clock_data.data, options.rank(), options.world()};
        acl_check(aclrtLaunchKernelWithHostArgs(sample_clock, 1, stream, nullptr, &sample, sizeof(sample),
                  nullptr, 0), "clock sample");
        acl_check(aclrtSynchronizeStream(stream), "clock calibration");
        const auto rows = read_device<pc::Samples>(clock_data.address());
        model = pc::estimate(rows);
        const auto all = gather(std::array<int64_t, 2>{model.valid, rows.back()[3]});
        for (const auto& item : all) t::require(item[0], "incomplete clock calibration");
        reference = pc::reference(all[0][1], options.lead_us);
        t::require(reference && model.offset < reference &&
                   model.offset >= reference - INT64_MAX, "invalid clock deadline");
        deadline = reference - model.offset;
        struct { uint64_t until; void* ticks; } release{static_cast<uint64_t>(deadline), clock_data.data};
        // Do not synchronize here. Queue Combine immediately behind the gate.
        acl_check(aclrtLaunchKernelWithHostArgs(release_clock, 1, stream, nullptr, &release, sizeof(release),
                  nullptr, 0), "clock release");
    }
    void verify_release(uint32_t epoch) const {
        const auto ticks = read_device<std::array<int64_t, 2>>(clock_data.address());
        const auto all = gather(std::array<int64_t, 2>{
            pc::on_time(ticks[0], ticks[1], deadline), ticks[1] - deadline});
        int64_t lo = INT64_MAX, hi = 0;
        for (const auto& item : all) {
            t::require(item[0], "missed clock deadline, discard run or increase --clock-align-lead-us");
            lo = std::min(lo, item[1]);
            hi = std::max(hi, item[1]);
        }
        std::printf("COMBINE_CLOCK rank=%u epoch=%u reference=%lld offset=%lld error=%lld release_skew=%lld\n",
                    options.rank(), epoch, static_cast<long long>(reference), static_cast<long long>(model.offset),
                    static_cast<long long>(model.error), static_cast<long long>(hi - lo));
    }
    void initialize(const t::Options& o) {
        options = o;
        in_addr master{};
        t::require(inet_pton(AF_INET, o.master_addr.c_str(), &master) == 1, "master-addr must be IPv4");
        t::require(o.nnodes == 1 || (ntohl(master.s_addr) >> 24) != 127u,
                   "multi-host master-addr cannot be loopback");
        acl_check(aclInit(nullptr), "aclInit");
        uint32_t count = 0;
        acl_check(aclrtGetDeviceCount(&count), "aclrtGetDeviceCount");
        t::require(count >= t::kLocalRanks, "each host needs eight visible NPUs");
        acl_check(aclrtSetDevice(static_cast<int>(o.local_rank)), "aclrtSetDevice");
        acl_check(aclrtCreateStream(&stream), "aclrtCreateStream");

        // This communicator belongs only to the C-only runner. The supported
        // 32-QP profile covers every allowed Send worker plus S0's abort QP.
        const std::string endpoint = o.master_addr + ":" + std::to_string(o.master_port);
        for (const auto& entry : std::array<std::pair<const char*, const char*>, 7>{{
                 {"TILEXR_ENABLE_IPC", "1"}, {"TILEXR_ENABLE_UDMA", "1"},
                 {"TILEXR_UDMA_USE_PEER_MEM", "1"}, {"TILEXR_UDMA_SHARED_QP_COUNT", "32"},
                 {"TILEXR_ENABLE_CREDIT_IPC", "0"}, {"TILEXR_ENABLE_RDMA", "0"},
                 {"TILEXR_ENABLE_SDMA", "0"}}})
            t::require(setenv(entry.first, entry.second, 1) == 0, "set TileXR environment");
        t::require(setenv("TILEXR_COMM_ID", endpoint.c_str(), 1) == 0, "set bootstrap endpoint");
        t::require(unsetenv("TILEXR_UDMA_QP_ROUTE_SPEC") == 0, "clear custom QP route");
        t::require(unsetenv("TILEXR_UDMA_SHARED_QP_SIX_PORT_COUNT") == 0, "clear custom six-port QP count");
        tilexr_check(TileXRCommInitRankWithSharedQpDomain(o.domain, o.world(), o.rank(), &comm), "init shared QP domain");
        using PortQueryFn = int (*)(void*, uint32_t*, uint32_t*);
        if (auto port_query = reinterpret_cast<PortQueryFn>(dlsym(RTLD_DEFAULT, "TileXRUDMAGetSharedQpPortCounts"))) {
            uint32_t actual_six = 0u, actual_two = 0u;
            tilexr_check(port_query(comm, &actual_six, &actual_two), "query shared QP port counts");
            t::require(actual_six + actual_two == kQps, "unexpected shared QP port partition total");
            six_port_qps = actual_six;
            two_port_qps = actual_two;
        }
        if (o.qp_ports == "dual") {
            t::require(o.uses_dual_qp(six_port_qps, two_port_qps),
                       "TileXR shared QP 6+2 partition lacks capacity for dual-QP Send workers");
        } else if (o.uses_mixed_ports(six_port_qps, two_port_qps)) {
            t::require(o.six_port_workers(six_port_qps, two_port_qps) + 1u <= six_port_qps &&
                       o.two_port_workers(six_port_qps, two_port_qps) <= two_port_qps,
                       "TileXR shared QP 6+2 partition lacks capacity for requested Send workers");
        }
        tilexr_check(TileXRGetCommArgsHost(comm, args), "query CommArgs");
        t::require(args && args->rank == static_cast<int>(o.rank()) && args->rankSize == static_cast<int>(o.world()) &&
                   args->localRank == static_cast<int>(o.local_rank) && args->localRankSize == 8,
                   "TileXR physical host grouping differs from eight consecutive ranks per node");
        t::require(args->peerMems[o.rank()] && args->udmaInfoPtr && args->udmaRegistryPtr,
                   "missing mapped/registered TileXR peer memory");
        // Match the existing repository bootstrap adapter; main currently
        // exports the C++ symbol while some SDKs expose its public C name.
        for (const char* symbol : {"TileXRCommHostAllGatherTimeout", "_Z30TileXRCommHostAllGatherTimeoutPvPKvmS_j"}) {
            all_gather = reinterpret_cast<Gather>(dlsym(RTLD_DEFAULT, symbol));
            if (all_gather) break;
        }
        t::require(all_gather, "TileXR SDK lacks HostAllGatherTimeout");
        acl_check(aclrtBinaryLoadFromFile(o.binary.c_str(), nullptr, &binary), "load kernel binary");
        acl_check(aclrtBinaryGetFunction(binary, COMBINE_STRINGIFY(COMBINE_SNAPSHOT_ENTRY), &kernel),
                  "find Combine snapshot entry");
    }
    void close() {
        // All ranks reached the final verification barrier and every stream
        // retired before any registered storage or descriptor can be released.
        clock_data.close(); clock_bases.close();
        peers.close();
        descriptors.close(); handles.close(); config.close(); weights.close(); output.close();
#ifdef DEEP_GEMM_COMBINE_TRACE
        traces.close();
#endif
        acl_check(aclrtBinaryUnLoad(binary), "unload binary"); binary = nullptr;
        acl_check(aclrtDestroyStream(stream), "destroy stream"); stream = nullptr;
        tilexr_check(TileXRCommDestroy(comm), "destroy communicator"); comm = nullptr;
        acl_check(aclrtResetDevice(static_cast<int>(options.local_rank)), "reset current device context");
        acl_check(aclFinalize(), "aclFinalize");
    }
};

std::vector<p::CommChannelDesc> make_channels(Runtime& runtime, const t::Snapshot& snapshot) {
    const auto& o = runtime.options;
    const auto& run = snapshot.run;
    const auto& args = *runtime.args;
    const TileXR::TileXRUDMARegistry* registry = nullptr;
    tilexr_check(TileXRGetUDMARegistryHost(runtime.comm, &registry), "query registration");
    t::require(TileXR::UDMARegistryValid(registry, o.world()), "invalid TileXR registration");
    const auto& local = registry->regions[o.rank()];
    t::require(local.base == args.peerMems[o.rank()] && local.bytes == args.peerMemBytes &&
               c::contains(local.bytes, kPayloadOffset, run.workspace_bytes), "local registration does not cover workspace");
    const uint64_t info_address = reinterpret_cast<uintptr_t>(args.udmaInfoPtr);
    const auto info = read_device<TileXR::UDMAInfo>(info_address);
    t::require(info.qpNum == kQps && info.sqPtr && info.scqPtr && info.memPtr, "unexpected shared-QP profile");
    const auto senders = c::groups(o.aivs).send;
    const bool dual_qp = o.uses_dual_qp(runtime.six_port_qps, runtime.two_port_qps);
    const bool use_fullmesh = o.uses_fullmesh();
    uint64_t fm_info_address = 0u;
    TileXR::UDMAInfo fm_info{};
    if (use_fullmesh) {
        // ABI-locked match to TileXR::TileXRUDMAFullmeshHostView (tilexr/comm/udma/fullmesh.h).
        struct FullmeshHostView {
            uint32_t version, slotCount, connectedCount, localRank, validPeerMask, registrationReady;
            uint64_t registrationGeneration;
            void* infoDev;
            void* viewDev;
        };
        static_assert(sizeof(FullmeshHostView) == 48u);
        using QueryMeshFn = int (*)(TileXRCommPtr, FullmeshHostView*);
        auto query_mesh = reinterpret_cast<QueryMeshFn>(dlsym(RTLD_DEFAULT, "TileXRUDMAFullmeshQuery"));
        t::require(query_mesh != nullptr, "TileXR SDK lacks TileXRUDMAFullmeshQuery for --intra-urma 2");
        FullmeshHostView view{};
        tilexr_check(query_mesh(runtime.comm, &view), "query FullMesh view");
        const uint32_t expected_mask = ((1u << t::kLocalRanks) - 1u) & ~(1u << o.local_rank);
        t::require(view.version == 1u && view.slotCount == t::kLocalRanks &&
                   view.localRank == o.local_rank && view.connectedCount + 1u == t::kLocalRanks &&
                   view.validPeerMask == expected_mask && view.registrationReady != 0u &&
                   view.infoDev != nullptr, "TileXR FullMesh 7x1 view invalid or not ready");
        fm_info_address = reinterpret_cast<uintptr_t>(view.infoDev);
        fm_info = read_device<TileXR::UDMAInfo>(fm_info_address);
        t::require(fm_info.qpNum == t::kLocalRanks && fm_info.sqPtr && fm_info.scqPtr && fm_info.memPtr,
                   "unexpected TileXR FullMesh UDMAInfo profile");
    }
    std::vector<deep_gemm::tilexr::TileXRChannel> channels;
    std::vector<p::CommChannelDesc> result;
    t::QueueIdentities sq_ids, cq_ids;
    auto push_desc = [&](uint32_t peer, uint32_t owner_worker, bool abort, bool mapped,
                         uint64_t qp_info_addr, const TileXR::UDMAInfo& qp_info, uint32_t qp,
                         const TileXR::TileXRUDMARegionDesc& remote) {
        p::CommChannelDesc desc{};
        desc.owner_pool = static_cast<uint32_t>(p::PoolId::kC);
        desc.backend = static_cast<uint32_t>(mapped ? p::CommBackend::kMte : p::CommBackend::kTileXrUrma);
        desc.direction = static_cast<uint32_t>(abort ? p::CommDirection::kAbortControl : p::CommDirection::kCombineReturn);
        desc.owner_worker_id = abort ? 0u : owner_worker;
        desc.peer_rank = peer; desc.device_id = o.local_rank; desc.domain_id = o.domain;
        desc.explicit_payload_base = 1;
        desc.local_reg_base = reinterpret_cast<uintptr_t>(local.base); desc.local_reg_bytes = local.bytes;
        desc.local_src_offset = kPayloadOffset; desc.local_src_bytes = run.workspace_bytes;
        desc.remote_reg_base = reinterpret_cast<uintptr_t>(mapped ? args.peerMems[peer] : remote.base);
        desc.remote_reg_bytes = remote.bytes;
        desc.remote_active_offset = kPayloadOffset + run.regions.return_buf.offset;
        desc.remote_active_bytes = run.regions.return_buf.bytes;
        const auto& control = abort ? run.regions.peer_abort : run.regions.c_return_ctrl;
        desc.remote_ctrl_offset = kPayloadOffset + control.offset; desc.remote_ctrl_bytes = control.bytes;
        if (!mapped) {
            const uint64_t index = uint64_t{peer} * qp_info.qpNum + qp;
            const auto memory = read_device<TileXR::UDMAMemInfo>(qp_info.memPtr + index * sizeof(TileXR::UDMAMemInfo));
            t::require(memory.addr == desc.remote_reg_base && memory.len >= remote.bytes && memory.eidAddr,
                       "UDMA target mapping differs from registration");
            const auto sq = read_device<TileXR::UDMAWQCtx>(qp_info.sqPtr + index * sizeof(TileXR::UDMAWQCtx));
            const auto cq = read_device<TileXR::UDMACQCtx>(qp_info.scqPtr + index * sizeof(TileXR::UDMACQCtx));
            desc.physical_sq_id = sq_ids.identify({
                {sq.bufAddr, sq.headAddr, sq.tailAddr, sq.dbAddr, sq.wqeCntAddr, sq.amoAddr},
                {sq.wqn, sq.baseBkShift, sq.depth, static_cast<uint32_t>(sq.dbMode), sq.sl, sq.localTokenId}});
            desc.physical_cq_id = cq_ids.identify({
                {cq.bufAddr, cq.headAddr, cq.tailAddr, cq.dbAddr, 0, 0},
                {cq.cqn, cq.baseBkShift, cq.depth, static_cast<uint32_t>(cq.dbMode), 0, 0}});
            desc.queue_depth = sq.depth;
            t::require(sq.bufAddr && cq.bufAddr && sq.depth && cq.depth, "missing SQ/CQ backing memory");
        }
        channels.push_back({qp_info_addr, desc.remote_reg_base + kPayloadOffset, run.workspace_bytes, peer, qp});
        result.push_back(desc);
    };
    for (uint32_t peer = 0; peer < o.world(); ++peer) {
        if (peer == o.rank()) continue;
        const bool same_node = (peer / t::kLocalRanks == o.node_rank);
        const auto& remote = registry->regions[peer];
        t::require(remote.base && c::contains(remote.bytes, kPayloadOffset, run.workspace_bytes),
                   "peer registration does not cover workspace");
        if (same_node && o.intra_urma != 1u) t::require(args.peerMems[peer], "missing same-host IPC mapping");
        const uint32_t fm_owner = (use_fullmesh && same_node) ?
            c::fullmesh_owner_for_peer(o.rank(), peer, senders, o.world()) : p::kNone;
        for (uint32_t entry = 0; entry <= senders; ++entry) {
            const bool abort = entry == senders;
            if (same_node && use_fullmesh) {
                if (!abort && entry == fm_owner) {
                    push_desc(peer, entry, false, false, fm_info_address, fm_info, peer % t::kLocalRanks, remote);
                } else {
                    push_desc(peer, entry, abort, true, info_address, info, 0u, remote);
                }
                continue;
            }
            const bool mapped = !o.intra_urma && same_node;
            const uint32_t qp = dual_qp ?
                t::combine_dual_qp_index(entry, senders, false, runtime.six_port_qps, kQps) :
                t::combine_shared_qp_index(entry, senders, o.rank(),
                    o.two_port_workers(runtime.six_port_qps, runtime.two_port_qps),
                    runtime.six_port_qps, kQps);
            push_desc(peer, entry, abort, mapped, info_address, info, qp, remote);
            if (!abort && !mapped && !same_node && dual_qp) {
                const uint32_t qp2 = t::combine_dual_qp_index(entry, senders, true, runtime.six_port_qps, kQps);
                push_desc(peer, entry, false, false, info_address, info, qp2, remote);
            }
        }
    }
    runtime.handles.allocate(channels.size() * sizeof(channels[0]));
    runtime.handles.upload(channels.data(), runtime.handles.bytes);
    for (size_t i = 0; i < result.size(); ++i)
        result[i].channel_handle = runtime.handles.address() + i * sizeof(channels[0]);
    runtime.descriptors.allocate(result.size() * sizeof(result[0]));
    runtime.descriptors.upload(result.data(), runtime.descriptors.bytes);
    return result;
}

#ifdef DEEP_GEMM_COMBINE_TRACE
#ifdef DEEP_GEMM_COMBINE_D7
void print_trace(const pooled_combine_trace::Output& record, const char* prefix, uint32_t world) {
#elif defined(DEEP_GEMM_COMBINE_TRACE_LIGHT)
void print_trace(const pooled_combine_trace::Output& record, const char* prefix) {
#else
void print_trace(const pooled_combine_trace::Output& record, const char* prefix,
                 const std::vector<pooled_combine_trace::ReadyStamp>& stamps, uint32_t senders,
                 const uint64_t* observations) {
#endif
    std::printf("%s {\"rank\":%u,\"epoch\":%u,\"worker\":%u,\"send_rows\":%u,\"reduce_tokens\":%u,\"ticks\":[",
                prefix, record.rank, record.epoch, record.worker, record.send_rows, record.reduce_tokens);
    for (uint32_t i = 0; i < pooled_combine_trace::point_count; ++i)
        std::printf("%s%llu", i ? "," : "", static_cast<unsigned long long>(record.ticks[i]));
#ifdef DEEP_GEMM_COMBINE_D7
    const auto& d = record.timeline;
    auto field = [](const char* name, uint64_t value) {
        std::printf(",\"%s\":%llu", name, static_cast<unsigned long long>(value));
    };
    std::printf("]");
    field("config_loaded", d.config_loaded);
    field("io_built", d.io_built);
    field("peers_done", d.peers_done);
    field("all_data_done", d.all_data_done);
    field("input_done", d.input_done);
    field("reduce_emit", d.reduce_emit);
    field("output_done", d.output_done);
    auto peers = [world](const char* name, const uint64_t* ticks) {
        std::printf(",\"%s\":[", name);
        for (uint32_t i = 0; i < world && i < c::kTracePeers; ++i)
            std::printf("%s%llu", i ? "," : "", static_cast<unsigned long long>(ticks[i]));
        std::printf("]");
    };
    peers("ready_sent", d.ready_sent);
    peers("observed", d.observed);
    field("batch_count", d.batches);
    std::printf(",\"batches\":[");
    for (uint32_t i = 0; i < d.batches && i < c::kTraceBatches; ++i) {
        const auto& b = d.batch[i];
        std::printf("%s{\"index\":%u", i ? "," : "", i);
        field("rows", b.rows);
        field("ready_mask", b.ready_mask);
        field("first_built", b.first_built);
        field("last_built", b.last_built);
        field("copy_begin", b.copy_begin);
        field("copy_done", b.copy_done);
        field("db_begin", b.db_begin);
        field("db_end", b.db_end);
        field("first_poll", b.first_poll);
        field("misses", b.misses);
        field("cqe", b.cqe);
        field("retired", b.retired);
        std::printf("}");
    }
#elif !defined(DEEP_GEMM_COMBINE_TRACE_LIGHT)
    std::printf("],\"work\":[");
    for (uint32_t i = 0; i < pooled_combine_trace::work_count; ++i)
        std::printf("%s%llu", i ? "," : "", static_cast<unsigned long long>(record.work[i]));
    std::printf("],\"detail\":{");
    for (uint32_t i = 0; i < pooled_combine_trace::detail_count; ++i)
        std::printf("%s\"%s\":%llu", i ? "," : "", pooled_combine_trace::detail_names[i],
                    static_cast<unsigned long long>(record.detail[i]));
    std::printf("},\"progress\":{");
    for (uint32_t i = 0; i < pooled_combine_trace::metric_count; ++i)
        std::printf("%s\"%s\":%llu", i ? "," : "", pooled_combine_trace::metric_names[i],
                    static_cast<unsigned long long>(record.metrics[i]));
    std::printf("},\"ready_submit_ticks\":{");
    if (record.worker < senders) {
        for (uint32_t peer = record.worker; peer < stamps.size(); peer += senders)
            std::printf("%s\"%u\":%llu", peer == record.worker ? "" : ",", peer,
                        static_cast<unsigned long long>(stamps[peer].tick));
    }
    std::printf("},\"diagnostics\":{");
    for (uint32_t i = 0; i < pooled_combine_trace::diagnostic_count; ++i)
        std::printf("%s\"%s\":%llu", i ? "," : "", pooled_combine_trace::diagnostic_names[i],
                    static_cast<unsigned long long>(record.diagnostics[i]));
    std::printf("},\"ready_observed_ticks\":[");
    if (observations)
        for (uint32_t peer = 0; peer < stamps.size(); ++peer)
            std::printf("%s%llu", peer ? "," : "", static_cast<unsigned long long>(observations[peer]));
#endif
    std::printf("]}\n");
}
#endif

void execute(Runtime& runtime, const t::Options& options) {
    t::Snapshot snapshot(options, TileXR::TILEXR_BUFF_BYTES - kPayloadOffset);
    runtime.initialize(options);
    t::require(c::contains(runtime.args->peerMemBytes, kPayloadOffset, snapshot.run.workspace_bytes),
               "TileXR peer-memory capacity changed");
    const uint64_t workspace = reinterpret_cast<uintptr_t>(runtime.args->peerMems[options.rank()]) + kPayloadOffset;
    // Reject mismatched shapes/options before interpreting any remote region.
    const auto groups = c::groups(options.aivs);
    const auto slice = c::ub_plan(snapshot.run.shape, options.fp32, options.rms).q;
#ifdef DEEP_GEMM_COMBINE_D7_TOKEN
    constexpr uint64_t token_probe = 1;
#else
    constexpr uint64_t token_probe = 0;
#endif
    const bool dual_qp = options.uses_dual_qp(runtime.six_port_qps, runtime.two_port_qps);
    const bool mixed_ports = options.uses_mixed_ports(runtime.six_port_qps, runtime.two_port_qps);
    const std::array<uint64_t, 28> contract{options.nnodes, options.tokens, options.topk, options.hidden,
        options.local_experts, options.shared, options.aivs, options.iterations, options.fp32, options.rms,
        snapshot.run.workspace_bytes, kPayloadOffset, p::kProtocolVersion, options.clock_align,
        options.warmup, options.lead_us, Runtime::trace_bytes, options.align_each, c::kWqeBatch,
        groups.send, slice, token_probe, Runtime::table_version, options.intra_urma,
        static_cast<uint64_t>(dual_qp), static_cast<uint64_t>(mixed_ports),
        runtime.six_port_qps, runtime.two_port_qps};
    for (const auto& peer : runtime.gather(contract)) t::require(peer == contract, "rank test configuration mismatch");
#ifdef DEEP_GEMM_COMBINE_D7
    t::require(options.world() <= c::kTracePeers && options.aivs == 16u && options.tokens > 0u &&
               options.topk == 6u && options.hidden == 5120u && !options.shared && !options.fp32 &&
               !options.rms && slice == options.hidden, "D7 requires the full-width 16-AIV TopK6 H5120 BF16 profile");
#endif
    std::printf("COMBINE_BUILD rank=%u wqe=%u send=%u reduce=%u slice=%u intra_urma=%u "
                "qp_ports=%s dual_qp=%u fullmesh=%u six_workers=%u two_workers=%u six_qps=%u two_qps=%u trace_bytes=%zu\n",
                options.rank(), c::kWqeBatch, groups.send, groups.reduce, slice, options.intra_urma,
                options.qp_ports.c_str(), static_cast<unsigned>(dual_qp),
                static_cast<unsigned>(options.uses_fullmesh()),
                options.six_port_workers(runtime.six_port_qps, runtime.two_port_qps),
                options.two_port_workers(runtime.six_port_qps, runtime.two_port_qps),
                runtime.six_port_qps, runtime.two_port_qps, Runtime::trace_bytes);
    const auto channels = make_channels(runtime, snapshot);
    runtime.prepare_clock(snapshot.run.workspace_bytes);
    runtime.output.allocate(snapshot.output_bytes() + 128u);
    runtime.weights.allocate(uint64_t{options.hidden} * (options.fp32 ? 4u : 2u));
    runtime.config.allocate(sizeof(p::RunConfig));
#ifdef DEEP_GEMM_COMBINE_TRACE
    const size_t records_bytes = options.aivs * sizeof(pooled_combine_trace::Output);
    std::vector<pooled_combine_trace::Output> traces(options.aivs);
#ifdef DEEP_GEMM_COMBINE_TRACE_LIGHT
    runtime.traces.allocate(records_bytes);
#else
    const size_t stamps_bytes = options.world() * sizeof(pooled_combine_trace::ReadyStamp);
    const size_t pitch = (options.world() + 15u) & ~15u;
    std::vector<uint64_t> observations(options.aivs * pitch);
    const size_t observation_bytes = observations.size() * sizeof(uint64_t);
    runtime.traces.allocate(records_bytes + stamps_bytes + observation_bytes);
    std::vector<pooled_combine_trace::ReadyStamp> stamps(options.world());
#endif
#endif
    const std::vector<uint32_t> weights(options.hidden, options.fp32 ? 0x3f800000u : 0x3f803f80u);
    runtime.weights.upload(weights.data(), runtime.weights.bytes);
    snapshot.run.output_y = runtime.output.address(); snapshot.run.rms_weight = runtime.weights.address();
    snapshot.run.num_comm_channels = static_cast<uint32_t>(channels.size());
    std::vector<uint8_t> output(snapshot.output_bytes() + 128u);
    for (uint32_t iteration = 0; iteration < options.iterations; ++iteration) {
        const uint32_t epoch = iteration + 1u;
        // Previous round's all-rank retirement precedes any reset of incoming
        // Ready/PeerAbort or any change to registered epoch source words.
        runtime.barrier(uint64_t{epoch} * 4u);
        snapshot.prepare(epoch, workspace);
        snapshot.run.comm_channels_ptr = reinterpret_cast<uintptr_t>(channels.data());
        c::validate(snapshot.run);
        c::prepare_host_channels(snapshot.run, snapshot.image());
        snapshot.run.comm_channels_ptr = runtime.descriptors.address();
        acl_check(aclrtMemcpy(reinterpret_cast<void*>(workspace), snapshot.run.workspace_bytes,
                             snapshot.image(), snapshot.run.workspace_bytes, ACL_MEMCPY_HOST_TO_DEVICE), "upload snapshot");
        runtime.config.upload(&snapshot.run, sizeof(snapshot.run));
        runtime.prepare_peers(snapshot.run);
        acl_check(aclrtMemset(runtime.output.data, runtime.output.bytes, 0xcc, runtime.output.bytes), "output guards");
#ifdef DEEP_GEMM_COMBINE_TRACE
        acl_check(aclrtMemset(runtime.traces.data, runtime.traces.bytes, 0, runtime.traces.bytes), "reset traces");
#endif
        runtime.barrier(uint64_t{epoch} * 4u + 1u);
        const auto barrier_exit = std::chrono::steady_clock::now();
        if (options.align_before(iteration)) runtime.align_epoch(epoch);
        void* parameters[] = {runtime.config.data,
#ifdef DEEP_GEMM_COMBINE_TRACE
            runtime.traces.data,
#endif
            runtime.peers.data,
        };
        const auto send_ub = c::send_ub_plan(snapshot.run.shape.hidden, snapshot.run.shape.num_ranks);
        const auto reduce_ub = c::ub_plan(snapshot.run.shape, options.fp32, options.rms);
        constexpr uint32_t kMaxDynUbufBytes = 248u * 1024u;
        uint32_t dyn_ubuf_bytes = send_ub.used > reduce_ub.used ? send_ub.used : reduce_ub.used;
        if (send_ub.simt) {
            dyn_ubuf_bytes = (dyn_ubuf_bytes + 1023u) & ~1023u;
            if (dyn_ubuf_bytes > kMaxDynUbufBytes) dyn_ubuf_bytes = kMaxDynUbufBytes;
        }
        aclrtLaunchKernelAttr launch_attr{};
        launch_attr.id = ACL_RT_LAUNCH_KERNEL_ATTR_DYN_UBUF_SIZE;
        launch_attr.value.dynUBufSize = dyn_ubuf_bytes;
        aclrtLaunchKernelCfg launch_cfg{&launch_attr, 1};
        aclrtLaunchKernelCfg* launch_cfg_ptr = send_ub.simt ? &launch_cfg : nullptr;
        const auto launch_start = std::chrono::steady_clock::now();
        acl_check(aclrtLaunchKernelWithHostArgs(runtime.kernel, options.aivs, runtime.stream, launch_cfg_ptr,
                  parameters, sizeof(parameters), nullptr, 0), "launch pooled Combine");
        const auto launch_end = std::chrono::steady_clock::now();
        acl_check(aclrtSynchronizeStream(runtime.stream), "retire Combine stream");
        if (options.align_before(iteration)) runtime.verify_release(epoch);
        using Ns = std::chrono::nanoseconds;
        std::printf("COMBINE_HOST rank=%u epoch=%u warmup=%u barrier_ns=%lld submit_ns=%lld return_ns=%lld\n",
                    options.rank(), epoch, static_cast<unsigned>(iteration < options.warmup),
                    static_cast<long long>(std::chrono::duration_cast<Ns>(barrier_exit.time_since_epoch()).count()),
                    static_cast<long long>(std::chrono::duration_cast<Ns>(launch_start.time_since_epoch()).count()),
                    static_cast<long long>(std::chrono::duration_cast<Ns>(launch_end.time_since_epoch()).count()));
        runtime.barrier(uint64_t{epoch} * 4u + 2u);
        acl_check(aclrtMemcpy(snapshot.image(), snapshot.run.workspace_bytes, reinterpret_cast<void*>(workspace),
                             snapshot.run.workspace_bytes, ACL_MEMCPY_DEVICE_TO_HOST), "read snapshot");
        acl_check(aclrtMemcpy(output.data(), output.size(), runtime.output.data, output.size(),
                             ACL_MEMCPY_DEVICE_TO_HOST), "read output");
        snapshot.verify(output);
#ifdef DEEP_GEMM_COMBINE_TRACE
        acl_check(aclrtMemcpy(traces.data(), records_bytes, runtime.traces.data,
                             records_bytes, ACL_MEMCPY_DEVICE_TO_HOST), "read traces");
#ifndef DEEP_GEMM_COMBINE_TRACE_LIGHT
        acl_check(aclrtMemcpy(stamps.data(), stamps_bytes,
                             reinterpret_cast<void*>(runtime.traces.address() + records_bytes),
                             stamps_bytes, ACL_MEMCPY_DEVICE_TO_HOST), "read Ready stamps");
        acl_check(aclrtMemcpy(observations.data(), observation_bytes,
                             reinterpret_cast<void*>(runtime.traces.address() + records_bytes + stamps_bytes),
                             observation_bytes, ACL_MEMCPY_DEVICE_TO_HOST), "read Ready observations");
#endif
        const auto group = c::groups(options.aivs);
        for (uint32_t worker = 0; worker < options.aivs; ++worker) {
            const auto& record = traces[worker];
            const bool sender = worker < group.send;
            const bool reducer = c::reduce_slot(worker, options.aivs) != p::kNone;
#ifdef DEEP_GEMM_COMBINE_D7
            if (!pooled_combine_trace::valid_stages(record, epoch, options.rank(), worker, sender, reducer)) {
                print_trace(record, "COMBINE_TRACE_LIGHT_INVALID", options.world());
#elif defined(DEEP_GEMM_COMBINE_TRACE_LIGHT)
            if (!pooled_combine_trace::valid_stages(record, epoch, options.rank(), worker, sender, reducer)) {
                print_trace(record, "COMBINE_TRACE_LIGHT_INVALID");
#else
            const auto* observed = reducer ? observations.data() + worker * pitch : nullptr;
            if (!pooled_combine_trace::valid(record, epoch, options.rank(), worker, sender, reducer, options.world())) {
                print_trace(record, "COMBINE_TRACE_INVALID", stamps, group.send, observed);
#endif
                std::fflush(stdout);
                t::require(false, "invalid trace identity or event order");
            }
#ifdef DEEP_GEMM_COMBINE_D7
            uint32_t expected_wqes = 0;
#endif
            uint32_t send_rows = 0;
            if (sender) for (uint32_t block = 0; block < snapshot.nblocks; ++block) {
                const auto* desc = p::block_desc_ptr(snapshot.host_base() + snapshot.run.regions.block_desc.offset, block);
                const auto segment = c::partition(desc->valid, desc->b, worker, group.send);
                if (options.uses_fullmesh() && desc->kind == 0u) {
                    for (uint32_t row = 0; row < desc->valid; ++row) {
                        const auto* r = p::row_desc_ptr(snapshot.host_base(), snapshot.run.regions, block, row);
                        const uint32_t local_owner = c::fullmesh_owner_for_peer(
                            options.rank(), r->src_rank, group.send, options.world());
                        const bool owned = local_owner != p::kNone ?
                            (local_owner == worker) : (row >= segment.begin && row < segment.end);
                        if (!owned) continue;
                        ++send_rows;
#ifdef DEEP_GEMM_COMBINE_D7
                        expected_wqes += (r->src_rank != options.rank());
#endif
                    }
                } else {
                    send_rows += segment.end - segment.begin;
#ifdef DEEP_GEMM_COMBINE_D7
                    for (uint32_t row = segment.begin; row < segment.end; ++row) {
                        const auto* r = p::row_desc_ptr(snapshot.host_base(), snapshot.run.regions, block, row);
                        expected_wqes += options.intra_urma ? (r->src_rank != options.rank())
                                                            : (r->src_rank / t::kLocalRanks != options.node_rank);
                    }
#endif
                }
            }
            const uint32_t reduce_tokens = c::reduce_range(worker, options.aivs, options.tokens).count();
            t::require(record.send_rows == send_rows && record.reduce_tokens == reduce_tokens,
                       "trace row/token count mismatch");
#ifdef DEEP_GEMM_COMBINE_D7
            if (!pooled_combine_trace::valid_timeline(record, options.world(), group.send, expected_wqes,
                                                      token_probe, options.intra_urma == 1u,
                                                      dual_qp || options.uses_fullmesh())) {
                print_trace(record, "COMBINE_D7_INVALID", options.world());
                std::fflush(stdout);
                t::require(false, "invalid D7 batch, Ready or token timeline");
            }
            print_trace(record, "COMBINE_D7", options.world());
#elif defined(DEEP_GEMM_COMBINE_TRACE_LIGHT)
            print_trace(record, "COMBINE_TRACE_LIGHT");
#else
            if (sender) {
                t::require(record.metrics[pooled_combine_trace::submitted_blocks] == snapshot.nblocks &&
                           record.metrics[pooled_combine_trace::peak_pending] <= c::kPendingBlocks,
                           "invalid submitted block or pending count");
                const auto* diag = record.diagnostics;
                t::require(diag[pooled_combine_trace::data_wqes] <=
                           diag[pooled_combine_trace::data_doorbells] * c::kMaxDoorbellWqes,
                           "data batch exceeds configured WQE limit");
                for (uint32_t peer = worker; peer < options.world(); peer += group.send)
                    t::require(pooled_combine_trace::valid_ready(record, stamps[peer]), "invalid Ready timestamp");
            }
            if (reducer) {
                using namespace pooled_combine_trace;
                for (uint32_t peer = 0; peer < options.world(); ++peer)
                    t::require(observed[peer] >= record.ticks[initialized] &&
                               observed[peer] <= record.detail[last_rank_ready_tick],
                               "invalid per-peer Ready observation");
                t::require(observed[record.detail[last_ready_rank]] == record.detail[last_rank_ready_tick],
                           "last Ready observation mismatch");
            }
            print_trace(record, "COMBINE_TRACE", stamps, group.send, observed);
#endif
        }
        runtime.trace_barrier(epoch, traces);
#else
        runtime.barrier(uint64_t{epoch} * 4u + 3u);
#endif
        std::printf("ROUND_PASS rank=%u world=%u epoch=%u blocks=%u\n", options.rank(), options.world(), epoch, snapshot.nblocks);
        std::fflush(stdout);
    }
}
}  // namespace

int main(int argc, char** argv) {
    // Keep every device-owned resource outside the throwing execution scope.
    // On failure, process exit and launcher shutdown quarantine the failed run;
    // never unregister a peer workspace while another rank may still use it.
    Runtime runtime;
    uint32_t rank = p::kNone;
    try {
        const auto options = t::parse(argc, argv); rank = options.rank();
        execute(runtime, options);
        runtime.close();
        std::printf("POOLED_COMBINE_PASS rank=%u world=%u iterations=%u\n", rank, options.world(), options.iterations);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "POOLED_COMBINE_FAIL rank=%u: %s\n", rank, error.what());
        std::fflush(stderr);
        std::_Exit(1);
    }
}
