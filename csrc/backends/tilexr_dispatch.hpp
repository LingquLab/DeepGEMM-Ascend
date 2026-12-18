#pragma once
// Copyright (c) 2026, DeepGEMM Ascend contributors.
// 临时Dispatch适配桥：只查询TileXR持有的域和UDMA信息，不创建HCCL域。
#include <array>
#include <dlfcn.h>
#include <unordered_map>
#include <deep_gemm/ep64_dispatch/tilexr_channel.hpp>
#include "tilexr_topology.hpp"
namespace deep_gemm {
// PR2的memory-domain/MTE内存映射；不创建UDMA队列或HCCL域。
static std::vector<int64_t> tilexr_mte_domain(uint64_t library, uint64_t communicator,
                                             uint64_t bytes, uint32_t rank) {
    struct MemoryPrefix {
        int rank, local_rank, ranks, local_ranks;
        uint32_t flags;
        uint8_t* peers[256];
    };
    using Query = int(*)(void*, void**);
    const auto query = reinterpret_cast<Query>(dlsym(reinterpret_cast<void*>(library), "TileXRGetCommArgsHost"));
    DJ_HOST_ASSERT(query != nullptr);
    void* raw = nullptr;
    DJ_HOST_ASSERT(query(reinterpret_cast<void*>(communicator), &raw) == 0 and raw != nullptr);
    const auto args = static_cast<MemoryPrefix*>(raw);
    DJ_HOST_ASSERT(args->rank == rank and tilexr_world_is_power_of_two(args->ranks) and args->ranks <= 256);
    std::vector<int64_t> peers;
    for (uint32_t peer = 0; peer < static_cast<uint32_t>(args->ranks); ++peer) {
        DJ_HOST_ASSERT(args->peers[peer] != nullptr);
        peers.push_back(reinterpret_cast<int64_t>(args->peers[peer]) + 4 * 1024 * 1024);
    }
    DJ_ACL_CHECK(aclrtMemset(reinterpret_cast<void*>(peers[rank]), bytes, 0, bytes));
    return peers;
}
static py::dict tilexr_dispatch_domain(uint64_t library, uint64_t communicator, uint64_t bytes, uint32_t rank,
                                       bool local_urma, bool combine_mesh) {
    const bool need_mesh = local_urma || combine_mesh;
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
    using Query = int(*)(void*, void**);
    const auto query = reinterpret_cast<Query>(dlsym(reinterpret_cast<void*>(library), "TileXRGetCommArgsHost"));
    DJ_HOST_ASSERT(query != nullptr);
    void* raw = nullptr;
    DJ_HOST_ASSERT(query(reinterpret_cast<void*>(communicator), &raw) == 0 and raw != nullptr);
    const auto args = static_cast<CommPrefix*>(raw);
    DJ_HOST_ASSERT(args->rank == rank and tilexr_world_is_power_of_two(args->ranks) and
                   args->ranks <= 256 and args->udma != nullptr,
                   "TileXR Dispatch needs power-of-two ranks within the peer table and initialized UDMA queues");
    const auto world = static_cast<uint32_t>(args->ranks);
    constexpr int64_t payload_offset = 4 * 1024 * 1024;
    std::vector<int64_t> peers;
    for (uint32_t r = 0; r < world; ++r) {
        DJ_HOST_ASSERT(args->peers[r] != nullptr);
        peers.push_back(reinterpret_cast<int64_t>(args->peers[r]) + payload_offset);
    }
    struct Info { uint32_t count; uint64_t sq, rq, scq, rcq, mem; };
    struct RemoteMemory { bool valid; uint32_t jetty:2; uint8_t hint; uint32_t tpn, tid, token, len; uint64_t addr, eid; };
    Info info{};
    DJ_ACL_CHECK(aclrtMemcpy(&info, sizeof(info), args->udma, sizeof(info), ACL_MEMCPY_DEVICE_TO_HOST));
    constexpr uint32_t num_shared_qps = 32;
    constexpr uint32_t max_ranks = 64;
    DJ_HOST_ASSERT(world <= max_ranks and info.count >= world + num_shared_qps and info.mem != 0);
    int32_t device_idx;
    DJ_ACL_CHECK(aclrtGetDevice(&device_idx));
    const auto options = torch::TensorOptions().dtype(torch::kInt8).device(c10::Device(c10::DeviceType::PrivateUse1, device_idx));
    DJ_ACL_CHECK(aclrtMemset(reinterpret_cast<void*>(peers[rank]), bytes, 0, bytes));
    py::dict result;
    result["peers"] = peers;
    // Dispatch and Combine share the 32 per-core QPs [world..world+31] in program order.
    // Pre-pack all (slot, peer) WQE header fields once on host so device Jetty loads them via one MTE2 DMA.
    std::vector<RemoteMemory> remote_table(static_cast<size_t>(world) * info.count);
    DJ_ACL_CHECK(aclrtMemcpy(remote_table.data(), remote_table.size() * sizeof(RemoteMemory),
                             reinterpret_cast<void*>(info.mem), remote_table.size() * sizeof(RemoteMemory),
                             ACL_MEMCPY_DEVICE_TO_HOST));
    // TileXR 365cb557 FullmeshHostView ABI. The fullmesh memory table is
    // [global peer][local slot], independent of the network QP prefix.
    struct MeshView {
        uint32_t version, slots, connected, local, mask, ready;
        uint64_t generation, info, view;
    } mesh{};
    static_assert(sizeof(MeshView) == 48);
    std::vector<RemoteMemory> local_table;
    if (need_mesh) {
        using QueryMesh = int(*)(void*, MeshView*);
        auto query_mesh = reinterpret_cast<QueryMesh>(dlsym(reinterpret_cast<void*>(library), "TileXRUDMAFullmeshQuery"));
        DJ_HOST_ASSERT(query_mesh != nullptr, "TileXR Fullmesh query unavailable");
        const int status = query_mesh(reinterpret_cast<void*>(communicator), &mesh);
        DJ_HOST_ASSERT(status == 0 && mesh.version == 1 && mesh.slots == 8 && mesh.connected == 7 &&
                       mesh.local == rank % 8 && mesh.mask == (255u ^ (1u << mesh.local)) &&
                       mesh.ready && mesh.generation && mesh.info && mesh.view,
                       "Fullmesh not ready: rank={} status={} mask={} connected={}", rank, status, mesh.mask, mesh.connected);
        Info local{};
        DJ_ACL_CHECK(aclrtMemcpy(&local, sizeof(local), reinterpret_cast<void*>(mesh.info), sizeof(local),
                                 ACL_MEMCPY_DEVICE_TO_HOST));
        DJ_HOST_ASSERT(local.count == 8 && local.sq && local.scq && local.mem && local.sq != info.sq && local.scq != info.scq);
        local_table.resize(world * 8);
        DJ_ACL_CHECK(aclrtMemcpy(local_table.data(), local_table.size() * sizeof(RemoteMemory),
                                 reinterpret_cast<void*>(local.mem), local_table.size() * sizeof(RemoteMemory),
                                 ACL_MEMCPY_DEVICE_TO_HOST));
    }
    result["fullmesh_connected"] = mesh.connected;
    result["fullmesh_mask"] = mesh.mask;
    std::unordered_map<uint64_t, std::array<uint64_t, 2>> eid_cache;
    std::vector<ep64_dispatch::TileXRPeerCacheEntry> host_peer_cache(static_cast<size_t>(num_shared_qps) * max_ranks,
                                                                     ep64_dispatch::TileXRPeerCacheEntry{});
    for (uint32_t slot = 0; slot < num_shared_qps; ++slot) {
        for (uint32_t peer = 0; peer < world; ++peer) {
            if (peer == rank or (!need_mesh and peer / 8 == rank / 8))
                continue;
            const auto& remote = peer / 8 == rank / 8 ? local_table[peer * 8 + peer % 8] :
                remote_table[static_cast<size_t>(peer) * info.count + world + slot];
            DJ_HOST_ASSERT(remote.addr != 0 and bytes + payload_offset <= remote.len and remote.eid != 0,
                           "Missing TileXR WRITE resources: rank={} peer={} slot={}", rank, peer, slot);
            auto it = eid_cache.find(remote.eid);
            if (it == eid_cache.end()) {
                std::array<uint64_t, 2> eid{};
                DJ_ACL_CHECK(aclrtMemcpy(eid.data(), sizeof(eid), reinterpret_cast<void*>(remote.eid),
                                         sizeof(eid), ACL_MEMCPY_DEVICE_TO_HOST));
                it = eid_cache.emplace(remote.eid, eid).first;
            }
            auto& entry = host_peer_cache[static_cast<size_t>(slot) * max_ranks + peer];
            entry.word0_base = (static_cast<uint64_t>(remote.valid ? 1U : 0U) << 28) |
                               (static_cast<uint64_t>(remote.jetty & 3U) << 29) |
                               (static_cast<uint64_t>(remote.hint) << 32) |
                               (3ULL << 40);  // TileXR::UDMAOpcode::WRITE
            entry.word1 = static_cast<uint64_t>(remote.tpn & 0xFFFFFFU) | (1ULL << 24) |
                          (static_cast<uint64_t>(remote.tid & 0xFFFFFU) << 32);
            entry.eid[0] = it->second[0];
            entry.eid[1] = it->second[1];
            entry.token_value = static_cast<uint64_t>(remote.token);
            entry.remote_base = remote.addr + payload_offset;
            entry.bytes = bytes;
            if (peer / 8 == rank / 8) {
                entry.dispatch_mte = !local_urma;
                entry.combine_mte = !combine_mesh;
            }
        }
    }
    auto peer_cache = torch::empty({static_cast<int64_t>(host_peer_cache.size() * sizeof(ep64_dispatch::TileXRPeerCacheEntry))}, options);
    DJ_ACL_CHECK(aclrtMemcpy(peer_cache.data_ptr(), peer_cache.nbytes(), host_peer_cache.data(),
                             peer_cache.nbytes(), ACL_MEMCPY_HOST_TO_DEVICE));
    std::vector<ep64_dispatch::TileXRChannel> combine;
    for (uint32_t peer = 0; peer < world; ++peer) {
        const auto& remote = need_mesh && peer / 8 == rank / 8 ? local_table[peer * 8 + peer % 8] :
            remote_table[static_cast<size_t>(peer) * info.count + world];
        if (peer != rank)
            DJ_HOST_ASSERT(remote.addr != 0 and bytes + payload_offset <= remote.len);
        combine.push_back({reinterpret_cast<uint64_t>(args->udma), peer != rank ? remote.addr + payload_offset : 0ULL,
                           bytes, reinterpret_cast<uint64_t>(peer_cache.data_ptr()), peer, world, mesh.info});
    }
    auto combine_descriptors = torch::empty({static_cast<int64_t>(combine.size() * sizeof(ep64_dispatch::TileXRChannel))}, options);
    DJ_ACL_CHECK(aclrtMemcpy(combine_descriptors.data_ptr(), combine_descriptors.nbytes(), combine.data(),
                            combine_descriptors.nbytes(), ACL_MEMCPY_HOST_TO_DEVICE));
    result["peer_cache"] = peer_cache;
    result["combine_descriptors"] = combine_descriptors;
    result["channels"] = combine_descriptors;
    result["descriptors"] = combine_descriptors;
    return result;
}
}
