#pragma once
#include <deep_gemm/ep64_dispatch/layout.hpp>

namespace recv_probe {
constexpr deep_gemm::ep64_dispatch::layout::Config config{64, 384, 1, 256, 6, 5120, 2304};
constexpr uint64_t metadata_stride = (config.get_src_metadata_idx(0, 1, 0,
    deep_gemm::ep64_dispatch::layout::kNumFastSrcSlotsPerExpert) - config.get_src_metadata_idx(0, 0, 0,
    deep_gemm::ep64_dispatch::layout::kNumFastSrcSlotsPerExpert)) * sizeof(uint64_t);
constexpr uint64_t epoch = 7, progress_sentinel = 0x12345678decafbadULL;
struct Buffers {
    uint8_t metadata[metadata_stride + 32];
    alignas(128) uint8_t epochs[256];
    uint64_t result[10];
};
}
