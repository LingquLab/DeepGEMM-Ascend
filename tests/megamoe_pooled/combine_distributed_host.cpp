// Copyright (c) 2026, DeepGEMM Ascend contributors.
// One ACL process per NPU runs the new pooled Combine with Mock D/G snapshots.
// TileXR owns registered peer memory and queues until global retirement/close.
#include "combine_distributed.hpp"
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
    Buffer output, weights, config, descriptors, handles;
#ifdef DEEP_GEMM_COMBINE_TRACE
    Buffer traces;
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
        tilexr_check(TileXRCommInitRankWithSharedQpDomain(o.domain, o.world(), o.rank(), &comm), "init shared QP domain");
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
#ifdef DEEP_GEMM_COMBINE_TRACE
        acl_check(aclrtBinaryGetFunction(binary, "pooled_combine_snapshot_trace", &kernel), "find trace entry");
#else
        acl_check(aclrtBinaryGetFunction(binary, "pooled_combine_snapshot", &kernel), "find C-only entry");
#endif
    }
    void close() {
        // All ranks reached the final verification barrier and every stream
        // retired before any registered storage or descriptor can be released.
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
    std::vector<deep_gemm::tilexr::TileXRChannel> channels;
    std::vector<p::CommChannelDesc> result;
    t::QueueIdentities sq_ids, cq_ids;
    for (uint32_t peer = 0; peer < o.world(); ++peer) {
        if (peer == o.rank()) continue;
        const bool mapped = peer / t::kLocalRanks == o.node_rank;
        const auto& remote = registry->regions[peer];
        t::require(remote.base && c::contains(remote.bytes, kPayloadOffset, run.workspace_bytes),
                   "peer registration does not cover workspace");
        if (mapped) t::require(args.peerMems[peer], "missing same-host IPC mapping");
        for (uint32_t entry = 0; entry <= senders; ++entry) {
            const bool abort = entry == senders;
            const uint32_t qp = entry;
            p::CommChannelDesc desc{};
            desc.owner_pool = static_cast<uint32_t>(p::PoolId::kC);
            desc.backend = static_cast<uint32_t>(mapped ? p::CommBackend::kMte : p::CommBackend::kTileXrUrma);
            desc.direction = static_cast<uint32_t>(abort ? p::CommDirection::kAbortControl : p::CommDirection::kCombineReturn);
            desc.owner_worker_id = abort ? 0u : entry;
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
                const uint64_t index = uint64_t{peer} * info.qpNum + qp;
                const auto memory = read_device<TileXR::UDMAMemInfo>(info.memPtr + index * sizeof(TileXR::UDMAMemInfo));
                t::require(memory.addr == desc.remote_reg_base && memory.len >= remote.bytes && memory.eidAddr,
                           "UDMA target mapping differs from registration");
                const auto sq = read_device<TileXR::UDMAWQCtx>(info.sqPtr + index * sizeof(TileXR::UDMAWQCtx));
                const auto cq = read_device<TileXR::UDMACQCtx>(info.scqPtr + index * sizeof(TileXR::UDMACQCtx));
                desc.physical_sq_id = sq_ids.identify({
                    {sq.bufAddr, sq.headAddr, sq.tailAddr, sq.dbAddr, sq.wqeCntAddr, sq.amoAddr},
                    {sq.wqn, sq.baseBkShift, sq.depth, static_cast<uint32_t>(sq.dbMode), sq.sl, sq.localTokenId}});
                desc.physical_cq_id = cq_ids.identify({
                    {cq.bufAddr, cq.headAddr, cq.tailAddr, cq.dbAddr, 0, 0},
                    {cq.cqn, cq.baseBkShift, cq.depth, static_cast<uint32_t>(cq.dbMode), 0, 0}});
                desc.queue_depth = sq.depth;
                // validate() below also requires these physical queues to alias
                // consistently across peers and remain disjoint across owners.
                t::require(sq.bufAddr && cq.bufAddr && sq.depth && cq.depth, "missing SQ/CQ backing memory");
            }
            channels.push_back({info_address, desc.remote_reg_base + kPayloadOffset, run.workspace_bytes, peer, qp});
            result.push_back(desc);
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
void print_trace(const pooled_combine_trace::Record& record, const char* prefix,
                 const std::vector<pooled_combine_trace::ReadyStamp>& stamps, uint32_t senders) {
    std::printf("%s {\"rank\":%u,\"epoch\":%u,\"worker\":%u,\"send_rows\":%u,\"reduce_tokens\":%u,\"ticks\":[",
                prefix, record.rank, record.epoch, record.worker, record.send_rows, record.reduce_tokens);
    for (uint32_t i = 0; i < pooled_combine_trace::point_count; ++i)
        std::printf("%s%llu", i ? "," : "", static_cast<unsigned long long>(record.ticks[i]));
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
    std::printf("}}\n");
}
#endif

void execute(Runtime& runtime, const t::Options& options) {
    t::Snapshot snapshot(options, TileXR::TILEXR_BUFF_BYTES - kPayloadOffset);
    runtime.initialize(options);
    t::require(c::contains(runtime.args->peerMemBytes, kPayloadOffset, snapshot.run.workspace_bytes),
               "TileXR peer-memory capacity changed");
    const uint64_t workspace = reinterpret_cast<uintptr_t>(runtime.args->peerMems[options.rank()]) + kPayloadOffset;
    // Reject mismatched shapes/options before interpreting any remote region.
    const std::array<uint64_t, 12> contract{options.nnodes, options.tokens, options.topk, options.hidden,
        options.shared, options.aivs, options.iterations, options.fp32, options.rms,
        snapshot.run.workspace_bytes, kPayloadOffset, p::kProtocolVersion};
    for (const auto& peer : runtime.gather(contract)) t::require(peer == contract, "rank test configuration mismatch");
    const auto channels = make_channels(runtime, snapshot);
    runtime.output.allocate(snapshot.output_bytes() + 128u);
    runtime.weights.allocate(uint64_t{options.hidden} * (options.fp32 ? 4u : 2u));
    runtime.config.allocate(sizeof(p::RunConfig));
#ifdef DEEP_GEMM_COMBINE_TRACE
    const size_t records_bytes = options.aivs * sizeof(pooled_combine_trace::Record);
    const size_t stamps_bytes = options.world() * sizeof(pooled_combine_trace::ReadyStamp);
    runtime.traces.allocate(records_bytes + stamps_bytes);
    std::vector<pooled_combine_trace::Record> traces(options.aivs);
    std::vector<pooled_combine_trace::ReadyStamp> stamps(options.world());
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
        acl_check(aclrtMemset(runtime.output.data, runtime.output.bytes, 0xcc, runtime.output.bytes), "output guards");
#ifdef DEEP_GEMM_COMBINE_TRACE
        acl_check(aclrtMemset(runtime.traces.data, runtime.traces.bytes, 0, runtime.traces.bytes), "reset traces");
#endif
        runtime.barrier(uint64_t{epoch} * 4u + 1u);
#ifdef DEEP_GEMM_COMBINE_TRACE
        struct { void* config; void* records; } parameters{runtime.config.data, runtime.traces.data};
#else
        struct { void* config; } parameters{runtime.config.data};
#endif
        acl_check(aclrtLaunchKernelWithHostArgs(runtime.kernel, options.aivs, runtime.stream, nullptr,
                  &parameters, sizeof(parameters), nullptr, 0), "launch pooled Combine");
        acl_check(aclrtSynchronizeStream(runtime.stream), "retire Combine stream");
        runtime.barrier(uint64_t{epoch} * 4u + 2u);
        acl_check(aclrtMemcpy(snapshot.image(), snapshot.run.workspace_bytes, reinterpret_cast<void*>(workspace),
                             snapshot.run.workspace_bytes, ACL_MEMCPY_DEVICE_TO_HOST), "read snapshot");
        acl_check(aclrtMemcpy(output.data(), output.size(), runtime.output.data, output.size(),
                             ACL_MEMCPY_DEVICE_TO_HOST), "read output");
        snapshot.verify(output);
#ifdef DEEP_GEMM_COMBINE_TRACE
        acl_check(aclrtMemcpy(traces.data(), records_bytes, runtime.traces.data,
                             records_bytes, ACL_MEMCPY_DEVICE_TO_HOST), "read traces");
        acl_check(aclrtMemcpy(stamps.data(), stamps_bytes,
                             reinterpret_cast<void*>(runtime.traces.address() + records_bytes),
                             stamps_bytes, ACL_MEMCPY_DEVICE_TO_HOST), "read Ready stamps");
        const auto group = c::groups(options.aivs);
        for (uint32_t worker = 0; worker < options.aivs; ++worker) {
            const auto& record = traces[worker];
            const bool sender = worker < group.send, reducer = options.aivs == 1 || !sender;
            if (!pooled_combine_trace::valid(record, epoch, options.rank(), worker, sender, reducer, options.world())) {
                print_trace(record, "COMBINE_TRACE_INVALID", stamps, group.send);
                std::fflush(stdout);
                t::require(false, "invalid trace identity or event order");
            }
            uint32_t send_rows = 0;
            if (sender) for (uint32_t block = 0; block < snapshot.nblocks; ++block) {
                const auto* desc = p::block_desc_ptr(snapshot.host_base() + snapshot.run.regions.block_desc.offset, block);
                const auto segment = c::partition(desc->valid, desc->b, worker, group.send);
                send_rows += segment.end - segment.begin;
            }
            const uint32_t local = options.aivs == 1 ? 0 : worker - group.send;
            const uint32_t reduce_tokens = reducer && local < options.tokens ?
                1u + (options.tokens - 1u - local) / group.reduce : 0u;
            t::require(record.send_rows == send_rows && record.reduce_tokens == reduce_tokens,
                       "trace row/token count mismatch");
            if (sender) {
                t::require(record.metrics[pooled_combine_trace::submitted_blocks] == snapshot.nblocks &&
                           record.metrics[pooled_combine_trace::peak_pending] <= c::kPendingBlocks,
                           "invalid submitted block or pending count");
                for (uint32_t peer = worker; peer < options.world(); peer += group.send)
                    t::require(pooled_combine_trace::valid_ready(record, stamps[peer]), "invalid Ready timestamp");
            }
            print_trace(record, "COMBINE_TRACE", stamps, group.send);
        }
#endif
        runtime.barrier(uint64_t{epoch} * 4u + 3u);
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
