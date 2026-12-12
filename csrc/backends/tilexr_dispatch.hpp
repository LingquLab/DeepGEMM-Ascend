#pragma once
// Copyright (c) 2026, DeepGEMM Ascend contributors.
// 临时Dispatch适配桥：只查询TileXR持有的域和UDMA信息，不创建HCCL域。
#include <dlfcn.h>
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
static py::dict tilexr_dispatch_domain(uint64_t library, uint64_t communicator, uint64_t bytes, uint32_t rank) {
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
    std::vector<ep64_dispatch::TileXRChannel> descriptions;
    struct Info { uint32_t count; uint64_t sq, rq, scq, rcq, mem; };
    struct RemoteMemory { bool valid; uint32_t jetty:2; uint8_t hint; uint32_t tpn, tid, token, len; uint64_t addr, eid; };
    Info info{};
    DJ_ACL_CHECK(aclrtMemcpy(&info, sizeof(info), args->udma, sizeof(info), ACL_MEMCPY_DEVICE_TO_HOST));
    DJ_HOST_ASSERT(info.count >= world + 32 and info.mem != 0);
    for (uint32_t peer = 0; peer < world; ++peer) {
        if (peer == rank) continue;
        const auto qp = static_cast<uint32_t>(descriptions.size());
        RemoteMemory remote{};
        const auto remote_ptr = reinterpret_cast<void*>(info.mem + (peer * info.count + qp) * sizeof(RemoteMemory));
        DJ_ACL_CHECK(aclrtMemcpy(&remote, sizeof(remote), remote_ptr, sizeof(remote), ACL_MEMCPY_DEVICE_TO_HOST));
        DJ_HOST_ASSERT(remote.addr != 0 and bytes + payload_offset <= remote.len,
                       "TileXR remote registration does not cover Dispatch workspace");
        descriptions.push_back({reinterpret_cast<uint64_t>(args->udma), remote.addr + payload_offset,
                                bytes, peer, static_cast<uint32_t>(descriptions.size())});
    }
    int32_t device_idx;
    DJ_ACL_CHECK(aclrtGetDevice(&device_idx));
    const auto options = torch::TensorOptions().dtype(torch::kInt8).device(c10::Device(c10::DeviceType::PrivateUse1, device_idx));
    auto descriptors = torch::empty({static_cast<int64_t>(descriptions.size() * sizeof(ep64_dispatch::TileXRChannel))}, options);
    DJ_ACL_CHECK(aclrtMemcpy(descriptors.data_ptr(), descriptors.nbytes(), descriptions.data(), descriptors.nbytes(), ACL_MEMCPY_HOST_TO_DEVICE));
    std::vector<int64_t> pointers;
    for (uint32_t i = 0; i < descriptions.size(); ++i)
        pointers.push_back(reinterpret_cast<int64_t>(descriptors.data_ptr()) + i * sizeof(ep64_dispatch::TileXRChannel));
    auto channels = torch::tensor(pointers, torch::TensorOptions().dtype(torch::kInt64)).to(c10::Device(c10::DeviceType::PrivateUse1, device_idx));
    DJ_ACL_CHECK(aclrtMemset(reinterpret_cast<void*>(peers[rank]), bytes, 0, bytes));
    py::dict result;
    result["peers"] = peers;
    result["descriptors"] = descriptors;
    result["channels"] = channels;
    // Combine每AIV独占一个shared QP，从world起分配，与Dispatch的0..world-2隔离。
    std::vector<ep64_dispatch::TileXRChannel> combine;
    for (uint32_t peer = 0; peer < world; ++peer) {
        RemoteMemory remote{};
        if (peer != rank) {
            const auto ptr = reinterpret_cast<void*>(info.mem + (peer * info.count + world) * sizeof(RemoteMemory));
            DJ_ACL_CHECK(aclrtMemcpy(&remote, sizeof(remote), ptr, sizeof(remote), ACL_MEMCPY_DEVICE_TO_HOST));
            DJ_HOST_ASSERT(remote.addr != 0 and bytes + payload_offset <= remote.len);
        }
        combine.push_back({reinterpret_cast<uint64_t>(args->udma), remote.addr + payload_offset, bytes, peer, world});
    }
    auto combine_descriptors = torch::empty({static_cast<int64_t>(combine.size() * sizeof(ep64_dispatch::TileXRChannel))}, options);
    DJ_ACL_CHECK(aclrtMemcpy(combine_descriptors.data_ptr(), combine_descriptors.nbytes(), combine.data(),
                            combine_descriptors.nbytes(), ACL_MEMCPY_HOST_TO_DEVICE));
    result["combine_descriptors"] = combine_descriptors;
    return result;
}
}
