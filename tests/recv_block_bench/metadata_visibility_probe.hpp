#pragma once
#include "readiness_probe.hpp"

namespace metadata_probe {
constexpr uint32_t trials = 32, experts = 6;
constexpr uint64_t arrival = uint64_t{1} << 31;
struct Buffers {
    alignas(128) uint8_t metadata[recv_probe::metadata_stride + experts * 64];
    alignas(128) uint64_t request;
    alignas(128) uint64_t published;
    alignas(128) uint64_t result[12];
};
constexpr __aicore__ uint64_t value(uint32_t trial, uint32_t expert, uint32_t row) {
    return (uint64_t{trial + 1} << 32) | arrival | (expert * 8 + row);
}
}
