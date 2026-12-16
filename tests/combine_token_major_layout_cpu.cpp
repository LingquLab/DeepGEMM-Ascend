#include <deep_gemm/ep64_dispatch/layout.hpp>

#include <cassert>
#include <cstdint>
#include <vector>

namespace layout = deep_gemm::ep64_dispatch::layout;

static layout::Workspace sentinel_workspace(layout::Config config) {
    return {config, 0, false, false, 0,
            false, false, false, false, false, false, false, false, false, false, false, true};
}

static void check(uint32_t capacity, uint32_t topk, uint32_t shared) {
    const layout::Config config{16, 384, shared, capacity, topk, 5120, 2304};
    const layout::Workspace legacy{config};
    const auto sentinel = sentinel_workspace(config);
    const uint64_t routed_rows = uint64_t{capacity} * topk;
    const uint64_t rows = routed_rows + (shared ? capacity : 0);
    assert(sentinel.combine_sentinel && !legacy.combine_sentinel);
    assert(sentinel.combine_bank_elems == rows * config.hidden);
    assert(sentinel.shared_l2_acts.data.offset - sentinel.combine_input.offset ==
           2 * sentinel.combine_bank_elems * sizeof(uint16_t));
    assert(legacy.shared_l2_acts.data.offset - legacy.combine_input.offset ==
           sentinel.combine_bank_elems * sizeof(uint16_t));
    std::vector<bool> seen(rows);
    for (uint32_t token = 0; token < capacity; ++token) {
        const uint64_t first = sentinel.get_combine_m_idx(0, token);
        if (token)
            assert(first == sentinel.get_combine_m_idx(topk - 1, token - 1) + 1);
        for (uint32_t slot = 0; slot < topk; ++slot) {
            const uint64_t row = sentinel.get_combine_m_idx(slot, token);
            assert(row == first + slot && row < routed_rows && !seen[row]);
            seen[row] = true;
            assert(legacy.get_combine_m_idx(slot, token) == config.get_combine_m_idx(slot, token));
            const uint32_t metadata = (15u << 24) | static_cast<uint32_t>(row);
            assert((metadata >> 24) == 15 && (metadata & 0xffffffu) == row);
            // Every packet tail is inside its row in both banks.
            for (uint32_t bank = 0; bank < 2; ++bank) {
                const uint64_t begin = bank * sentinel.combine_bank_elems;
                const uint64_t last = begin + row * config.hidden + config.hidden - 1;
                assert(last < begin + sentinel.combine_bank_elems);
            }
        }
        if (shared) {
            const uint64_t row = sentinel.get_combine_m_idx(topk, token);
            assert(row == routed_rows + token && !seen[row]);
            seen[row] = true;
            assert(row == legacy.get_combine_m_idx(topk, token));
        }
    }
    for (const bool present : seen)
        assert(present);
    // Shared multi-row FIX stores must not need a TopK-dependent row stride.
    if (shared && capacity > 1)
        assert(sentinel.get_combine_m_idx(topk, 1) == sentinel.get_combine_m_idx(topk, 0) + 1);
}

int main() {
    for (const auto capacity : {1u, 17u, 256u, 1024u})
        for (const auto topk : {1u, 6u})
            for (const auto shared : {0u, 1u})
                check(capacity, topk, shared);
}
