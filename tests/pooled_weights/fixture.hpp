#pragma once
#include <deep_gemm/pooled/weights/contract.hpp>

namespace weights_test {
using deep_gemm::pooled::weights::Arguments;

// Test-owned data, never part of Run or of a G/W request.
struct Fixture {
    Arguments args;
    uint64_t expected_l1,expected_l2,mock_slots,seen_tiles;
    uint64_t hold_seen,allow_publish,hold_checked,consumer_delay_cycles;
    uint32_t mode,rounds;
};

struct alignas(128) MockSlot {
    uint32_t current_h,checked_tiles,g0_read_h,g1_read_h;
    uint32_t g0_finished,g1_finished,g0_error,g1_error;
    uint64_t delay_until;
    uint64_t reserved[11];
};
static_assert(sizeof(MockSlot)==128);
} // namespace weights_test
