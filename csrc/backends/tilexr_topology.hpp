#pragma once
// Copyright (c) 2026, DeepGEMM Ascend contributors.

/*
 * 功能：判断 rank 总数是否为正的 2 次幂，供 TileXR Host 桥接和 API 参数检查使用。
 * 调用关系：规模上限由调用方另行校验；本文件不查询设备或创建 communicator。
 */

#include <cstdint>

namespace deep_gemm {

constexpr bool tilexr_world_is_power_of_two(uint64_t world) {
    return world > 0 and (world & (world - 1)) == 0;
}

} // namespace deep_gemm
