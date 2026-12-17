// 校验稀疏 token-major 接收行、空洞、Shared 后缀及两个 bank 的边界。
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
    const uint64_t legacy_rows = routed_rows + (shared ? capacity : 0);
    const uint64_t rows = 2 * routed_rows + (shared ? capacity : 0);
    assert(sentinel.combine_sentinel && !legacy.combine_sentinel);
    assert(sentinel.combine_route_stride == 2 && legacy.combine_route_stride == 1);
    assert(sentinel.combine_routed_rows == 2 * routed_rows && legacy.combine_routed_rows == routed_rows);
    assert(sentinel.combine_bank_elems == rows * config.hidden);
    assert(sentinel.shared_l2_acts.data.offset - sentinel.combine_input.offset ==
           2 * sentinel.combine_bank_elems * sizeof(uint16_t));
    assert(legacy.shared_l2_acts.data.offset - legacy.combine_input.offset ==
           legacy_rows * config.hidden * sizeof(uint16_t));
    std::vector<bool> seen(rows);
    for (uint32_t token = 0; token < capacity; ++token) {
        const uint64_t first = sentinel.get_combine_m_idx(0, token);
        if (token)
            assert(first == sentinel.get_combine_m_idx(topk - 1, token - 1) + 2);
        for (uint32_t slot = 0; slot < topk; ++slot) {
            const uint64_t row = sentinel.get_combine_m_idx(slot, token);
            assert(row == 2 * (uint64_t{token} * topk + slot));
            assert(row == first + 2 * slot && row < 2 * routed_rows && !seen[row]);
            seen[row] = true;
            assert(legacy.get_combine_m_idx(slot, token) == config.get_combine_m_idx(slot, token));
            const uint32_t metadata = (15u << 24) | static_cast<uint32_t>(row);
            assert((metadata >> 24) == 15 && (metadata & 0xffffffu) == row);
            // Payload 和空洞都完整落在本 bank 内，route 首地址仍按 512B 对齐。
            for (uint32_t bank = 0; bank < 2; ++bank) {
                const uint64_t begin = bank * sentinel.combine_bank_elems;
                const uint64_t last = begin + row * config.hidden + config.hidden - 1;
                assert(last < begin + sentinel.combine_bank_elems);
                assert(last + config.hidden < begin + sentinel.combine_bank_elems);
                assert((begin + row * config.hidden) * sizeof(uint16_t) % 512 == 0);
            }
        }
        if (shared) {
            const uint64_t row = sentinel.get_combine_m_idx(topk, token);
            assert(row == 2 * routed_rows + token && !seen[row]);
            seen[row] = true;
            assert(legacy.get_combine_m_idx(topk, token) == routed_rows + token);
        }
    }
    for (uint64_t row = 0; row < rows; ++row)
        assert(seen[row] == (row >= 2 * routed_rows || row % 2 == 0));
    // Shared 的多行 FIX 仍连续，行距不随 TopK 或 Routed 空洞变化。
    if (shared && capacity > 1)
        assert(sentinel.get_combine_m_idx(topk, 1) == sentinel.get_combine_m_idx(topk, 0) + 1);
}

int main() {
    for (const auto capacity : {1u, 17u, 256u, 1024u})
        for (const auto topk : {1u, 6u})
            for (const auto shared : {0u, 1u})
                check(capacity, topk, shared);
    const auto production = sentinel_workspace({16, 384, 1, 256, 6, 5120, 2304});
    assert(production.combine_routed_rows == 3072);
    assert(production.get_combine_m_idx(5, 255) == 3070);
    assert(production.get_combine_m_idx(6, 0) == 3072);
    assert(2 * production.combine_bank_elems * sizeof(uint16_t) == 65ULL * 1024 * 1024);
}
