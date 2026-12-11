#include <deep_gemm/ep64_dispatch/combine_layout.hpp>

#include <array>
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
            assert(layout::return_row(record) == row);
        }

    // Every row in a peer/expert span is copied exactly once, including tails.
    for (uint32_t rows = 0; rows <= 513; ++rows) {
        std::vector<uint32_t> copies(rows);
        for (uint32_t offset = 0; offset < rows; ++offset) {
            const uint32_t count = layout::return_batch_rows(offset, rows - offset);
            const auto metadata = layout::grouped_return_metadata(63, 700 + offset, count);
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

static void test_sentinel_coverage_and_banks() {
    for (uint32_t hidden : {256u, 512u, 768u, 5120u, 5136u}) {
        const uint32_t row_bytes = hidden * sizeof(uint16_t);
        const uint32_t stride = layout::sentinel_stride_bytes(hidden);
        assert(stride == (row_bytes % 512 == 0 ? 512u : 32u));
        std::vector<uint64_t> memory(2 * row_bytes / sizeof(uint64_t), 0);
        for (uint32_t probe = 0; probe < row_bytes / stride; ++probe) {
            const uint32_t offset = layout::sentinel_word_offset(hidden, probe);
            assert(offset + sizeof(uint64_t) == (probe + 1) * stride);
            memory[offset / sizeof(uint64_t)] = layout::kCombineSentinelU64;
        }
        assert(memory[row_bytes / sizeof(uint64_t) - 1] == layout::kCombineSentinelU64);
        for (uint32_t i = row_bytes / sizeof(uint64_t); i < memory.size(); ++i)
            assert(memory[i] == 0);  // The adjacent route/bank must not be reset.
    }
    for (uint64_t epoch : {0ull, 1ull, 2ull, 3ull, 0xffffffffffffffffull})
        assert(layout::combine_bank(epoch) == epoch % 2);
}

static void test_source_and_block_boundaries() {
    for (const auto& counts : {std::array<uint32_t, 5>{0, 1, 257, 0, 513},
                               std::array<uint32_t, 5>{129, 7, 9, 32, 127},
                               std::array<uint32_t, 5>{256, 256, 256, 256, 256}}) {
        std::array<uint32_t, 5> prefix{}, batch_sizes{127, 128, 512, 513, 256};
        uint32_t total = 0;
        for (uint32_t rank = 0; rank < counts.size(); ++rank)
            prefix[rank] = total += counts[rank];
        std::vector<uint32_t> copied(total);
        for (uint32_t block_begin = 0; block_begin < total; block_begin += 256) {
            const uint32_t valid = total - block_begin < 256 ? total - block_begin : 256;
            for (uint32_t row = 0; row < valid; ++row) {
                const auto source = layout::combine_source_row(prefix.data(), prefix.size(), block_begin + row);
                assert(source.rank < counts.size());
                const uint32_t source_begin = source.rank ? prefix[source.rank - 1] : 0;
                assert(source.slot < counts[source.rank]);
                assert(source_begin + source.slot == block_begin + row);
                const bool compact = layout::return_batch_width(batch_sizes[source.rank]) > 1;
                const uint32_t count = compact ? layout::combine_group_rows(
                    row, valid, block_begin, source_begin, prefix[source.rank]) : 1;
                for (uint32_t i = 0; i < count; ++i) {
                    assert(row + i < valid);
                    const auto next = layout::combine_source_row(prefix.data(), prefix.size(), block_begin + row + i);
                    assert(next.rank == source.rank && next.slot == source.slot + i);
                    const uint32_t record = layout::pack_return_route(5, 700 + next.slot);
                    assert(layout::return_row(record) == 700 + source.slot + i);
                    ++copied[block_begin + row + i];
                }
            }
        }
        for (uint32_t count : copied)
            assert(count == 1);
    }
}


static void test_owner_lookahead_and_covered_rows() {
    // Rank 1 is self Memory, rank 33 has the same owner on a remote SQ.
    std::array<uint32_t, 11> metadata{};
    for (uint32_t i = 0; i < 4; ++i) {
        metadata[i] = layout::grouped_return_metadata(1, i, i == 0 ? 4 : 0);
        metadata[4 + i] = layout::grouped_return_metadata(33, 4 + i, i == 0 ? 4 : 0);
    }
    metadata[8] = layout::grouped_return_metadata(33, 8, 2);
    metadata[9] = layout::grouped_return_metadata(33, 9, 0);
    metadata[10] = (2u << 24) | 20u;
    const auto has_peer = [](uint32_t peer) { return peer != 1; };
    std::array<uint32_t, 11> copies{};
    for (uint32_t core = 0; core < 32; ++core) {
        uint32_t row = 0;
        for (;;) {
            const auto next = layout::next_combine_owner_row(metadata.data(), metadata.size(), row, core, 32, has_peer);
            if (next.row == metadata.size()) break;
            assert(next.rank % 32 == core);
            const uint32_t count = has_peer(next.rank) && (metadata[next.row] & layout::kGroupedRows)
                ? (metadata[next.row] & 0x00ffffffu) >> layout::kReturnRowBits : 1;
            assert(count != 0);
            for (uint32_t i = 0; i < count; ++i) ++copies[next.row + i];
            row = next.row + count;
        }
    }
    for (uint32_t copied : copies) assert(copied == 1);
    const auto next = layout::next_combine_owner_row(metadata.data(), metadata.size(), 5, 1, 32, has_peer);
    assert(next.row == 8 && next.rank == 33);  // Skip the first remote packet's covered tail.
}

int main() {
    test_owner_lookahead_and_covered_rows();
    test_compact_routes_and_packets();
    test_sentinel_coverage_and_banks();
    test_source_and_block_boundaries();
}
