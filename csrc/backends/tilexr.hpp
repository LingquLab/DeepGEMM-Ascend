#pragma once
// Copyright (c) 2026, DeepGEMM Ascend contributors.
/*
 * 功能：查询 TileXR peer 映射、清零本 rank 的 payload，并生成 URMA Combine 通道描述。
 * 调用关系：Python 通信域经 _C 调用本桥接，描述内容供 DeepGEMM kernel 访问 TileXR 队列。
 * 资源与生命周期：communicator、注册内存和队列由外部持有；返回的描述 Tensor 由调用方保留，
 * 直到使用它的 kernel 完成。
 */
#include <dlfcn.h>
#include <deep_gemm/comm/tilexr_channel.hpp>
#include "tilexr_topology.hpp"
namespace deep_gemm {
// 查询 memory domain 的 MTE 内存映射；不创建 UDMA 队列或 HCCL 域。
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
static py::dict tilexr_combine_domain(uint64_t library, uint64_t communicator, uint64_t bytes, uint32_t rank) {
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
                   "TileXR Combine needs power-of-two ranks within the peer table and initialized UDMA queues");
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
    DJ_HOST_ASSERT(info.count >= world + 32 and info.mem != 0);
    int32_t device_idx;
    DJ_ACL_CHECK(aclrtGetDevice(&device_idx));
    const auto options = torch::TensorOptions().dtype(torch::kInt8).device(c10::Device(c10::DeviceType::PrivateUse1, device_idx));
    DJ_ACL_CHECK(aclrtMemset(reinterpret_cast<void*>(peers[rank]), bytes, 0, bytes));
    py::dict result;
    result["peers"] = peers;
    // 保持已验证的 QP 布局：Combine 每 AIV 独占一个 shared QP，从 world 起分配。
    std::vector<tilexr::TileXRChannel> combine;
    for (uint32_t peer = 0; peer < world; ++peer) {
        RemoteMemory remote{};
        if (peer != rank) {
            const auto ptr = reinterpret_cast<void*>(info.mem + (peer * info.count + world) * sizeof(RemoteMemory));
            DJ_ACL_CHECK(aclrtMemcpy(&remote, sizeof(remote), ptr, sizeof(remote), ACL_MEMCPY_DEVICE_TO_HOST));
            DJ_HOST_ASSERT(remote.addr != 0 and bytes + payload_offset <= remote.len);
        }
        combine.push_back({reinterpret_cast<uint64_t>(args->udma), remote.addr + payload_offset, bytes, peer, world});
    }
    auto combine_descriptors = torch::empty({static_cast<int64_t>(combine.size() * sizeof(tilexr::TileXRChannel))}, options);
    DJ_ACL_CHECK(aclrtMemcpy(combine_descriptors.data_ptr(), combine_descriptors.nbytes(), combine.data(),
                            combine_descriptors.nbytes(), ACL_MEMCPY_HOST_TO_DEVICE));
    result["combine_descriptors"] = combine_descriptors;
    return result;
}
}
