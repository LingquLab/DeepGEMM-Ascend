#include <deep_gemm/ep64_dispatch/layout.hpp>

#include <cassert>
#include <cstdint>
#include <vector>

namespace layout = deep_gemm::ep64_dispatch::layout;

static void test_compact_routes_and_packets() {
    for (uint32_t bs : {0u, 32u, 127u, 128u, 129u, 255u, 256u, 257u, 511u, 512u, 513u, 4096u})
        assert(layout::return_batch_width(bs) == (bs >= 128 && bs <= 512 ? 4u : 1u));
    for (uint32_t token : {0u, 127u, 511u, 4095u})
        for (uint32_t row : {0u, 7u, 65535u, layout::kReturnRowMask}) {
            const uint32_t record = layout::pack_return_route(token, row);
            assert(record & layout::kCompactRoute);
            assert((record & (1u << 31)) == 0);  // Arrival must remain independent.
            assert(layout::return_token(record) == token);
            assert(((record >> layout::kReturnTokenBits) & layout::kReturnRowMask) == row);
        }

    // Every row in a peer/expert span is copied exactly once, including tails.
    for (uint32_t rows = 0; rows <= 513; ++rows) {
        std::vector<uint32_t> copies(rows);
        for (uint32_t offset = 0; offset < rows; ++offset) {
            const uint32_t count = layout::return_batch_rows(offset, rows - offset);
            const auto metadata = layout::kGroupedRows | (63u << 24) | (count << layout::kReturnRowBits) | (700u + offset);
            assert(((metadata & ~layout::kGroupedRows) >> 24) == 63);
            assert((metadata & layout::kReturnRowMask) == 700 + offset);
            assert(((metadata >> layout::kReturnRowBits) & 7) == count);
            for (uint32_t i = 0; i < count; ++i)
                ++copies[offset + i];
        }
        for (uint32_t copied : copies)
            assert(copied == 1);
    }
}

int main() {
    test_compact_routes_and_packets();
}
