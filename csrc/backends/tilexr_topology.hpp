#pragma once
// Copyright (c) 2026, DeepGEMM Ascend contributors.

#include <cstdint>

namespace deep_gemm {

constexpr bool tilexr_world_is_power_of_two(uint64_t world) {
    return world > 0 and (world & (world - 1)) == 0;
}

} // namespace deep_gemm
