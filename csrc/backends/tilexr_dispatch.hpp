#pragma once
#include "tilexr.hpp"
#include <deep_gemm/ep64_dispatch/tilexr_channel.hpp>
namespace deep_gemm {
static py::dict tilexr_dispatch_domain(uint64_t library, uint64_t communicator, uint64_t bytes, uint32_t rank) {
    static_assert(sizeof(ep64_dispatch::TileXRChannel) == sizeof(tilexr::TileXRChannel));
    auto result = tilexr_combine_domain(library, communicator, bytes, rank);
    result["channels"] = result["combine_descriptors"];
    result["descriptors"] = result["combine_descriptors"];
    return result;
}
}
