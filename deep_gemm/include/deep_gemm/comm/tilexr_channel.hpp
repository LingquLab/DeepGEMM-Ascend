#pragma once
// Copyright (c) 2026, DeepGEMM Ascend contributors.
// TileXR Combine 通道描述；队列和注册由 TileXR 持有，DeepGEMM 借用至同步完成。
#include <cstdint>
namespace deep_gemm::tilexr {
struct TileXRChannel {
    uint64_t info;
    uint64_t remote_base;
    uint64_t bytes;
    uint32_t peer;
    uint32_t qp;
};
static_assert(sizeof(TileXRChannel) == 32);
}
