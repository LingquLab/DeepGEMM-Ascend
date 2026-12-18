#pragma once
// Copyright (c) 2026, DeepGEMM Ascend contributors.
// 临时TileXR适配通道描述；不是Hcomm ChannelEntity，队列和注册由TileXR持有。
#include <cstdint>
namespace deep_gemm::ep64_dispatch {
struct TileXRPeerCacheEntry {
    uint64_t word0_base;
    uint64_t word1;
    uint64_t eid[2];
    uint64_t token_value;
    uint64_t remote_base;
    uint64_t bytes;
    // A local FullMesh QP may be used in just one direction.
    uint32_t dispatch_mte;
    uint32_t combine_mte;
};
static_assert(sizeof(TileXRPeerCacheEntry) == 64);

struct TileXRChannel {
    uint64_t info;
    uint64_t remote_base;
    uint64_t bytes;
    uint64_t peer_cache;
    uint32_t peer;
    uint32_t qp;
    uint64_t fullmesh_info;
};
static_assert(sizeof(TileXRChannel) == 48);
}
