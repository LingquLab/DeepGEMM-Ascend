#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// Native counterpart of deep_gemm/mega/clock_align.py for the C-only runner.
#include <deep_gemm/clock_align.hpp>
#include <array>
#include <cstdint>

namespace pooled_combine_clock {
namespace ca = deep_gemm::clock_align;
using Samples = std::array<std::array<int64_t, ca::kSampleWords>, ca::kSamples>;
struct Model {
    int64_t offset = 0; // reference cycle = local cycle + offset
    int64_t error = 0;
    bool valid = false;
};
inline Model estimate(const Samples& rows) {
    int64_t best = INT64_MAX;
    uint32_t count = 0;
    Model result;
    for (const auto& row : rows) {
        const auto [a, b, c, d] = row;
        if (a <= 0 || b <= 0 || c < b || d < a) continue;
        const auto rtt = (d - a) - (c - b);
        if (rtt < 0) continue;
        ++count;
        if (rtt >= best) continue;
        best = rtt;
        result.offset = static_cast<int64_t>((static_cast<__int128>(b - a) + (c - d)) / 2);
        result.error = rtt / 2 + rtt % 2;
    }
    result.valid = count * 4 >= 3 * ca::kSamples;
    for (auto tick : rows.back()) if (tick <= 0) result.valid = false;
    return result;
}
inline int64_t reference(int64_t cycle, uint32_t lead_us) {
    constexpr int64_t ms = 1000000; // Ascend 950, 1000 cycles/us
    const int64_t lead = int64_t{lead_us} * 1000;
    if (cycle <= 0 || cycle > INT64_MAX - lead - ms) return 0;
    return (cycle + lead + ms - 1) / ms * ms;
}
inline bool on_time(int64_t entered, int64_t released, int64_t deadline) {
    return entered > 0 && entered < deadline && released >= deadline;
}
}  // namespace pooled_combine_clock
