#pragma once

#include <deep_gemm/common.hpp>

namespace deep_gemm::ep64_dispatch::layout {

// The compact source record keeps bit 31 free for metadata arrival.
constexpr uint32_t kReturnTokenBits = 12, kReturnRowBits = 17, kReturnBatch = 4;
constexpr uint32_t kCompactRoute = 1u << (kReturnTokenBits + kReturnRowBits);
constexpr uint32_t kReturnRowMask = (1u << kReturnRowBits) - 1;
constexpr uint32_t kGroupedRows = 1u << 31;
constexpr uint64_t kCombineSentinelU64 = ~uint64_t{0};
constexpr uint16_t kCombineSentinelBF16 = 0xffffu;

__aicore__ constexpr __attribute__((always_inline)) uint64_t combine_bank(uint64_t epoch) { return epoch & 1u; }

__aicore__ constexpr __attribute__((always_inline)) uint32_t sentinel_stride_bytes(uint32_t hidden) {
    return (hidden * sizeof(uint16_t)) % 512 == 0 ? 512u : 32u;
}

__aicore__ constexpr __attribute__((always_inline)) uint32_t sentinel_word_offset(uint32_t hidden, uint32_t probe) {
    return (probe + 1) * sentinel_stride_bytes(hidden) - sizeof(uint64_t);
}

__aicore__ constexpr __attribute__((always_inline)) uint32_t return_batch_width(uint32_t num_tokens) {
    return num_tokens >= 128 && num_tokens <= 512 ? kReturnBatch : 1u;
}

__aicore__ constexpr __attribute__((always_inline)) uint32_t pack_return_route(uint32_t token, uint32_t row) {
    return kCompactRoute | token | (row << kReturnTokenBits);
}

__aicore__ constexpr __attribute__((always_inline)) uint32_t return_token(uint32_t route) {
    return route & ((1u << kReturnTokenBits) - 1u);
}

__aicore__ constexpr __attribute__((always_inline)) uint32_t return_row(uint32_t route) {
    return (route >> kReturnTokenBits) & kReturnRowMask;
}

template <uint32_t Width = kReturnBatch>
__aicore__ constexpr __attribute__((always_inline)) uint32_t return_batch_rows(uint32_t offset, uint32_t remaining) {
    return offset % Width ? 0 : (remaining < Width ? remaining : Width);
}

struct CombineSourceRow { uint32_t rank, slot; };

template <typename prefix_t>
__aicore__ constexpr __attribute__((always_inline)) CombineSourceRow combine_source_row(prefix_t prefix, uint32_t ranks, uint32_t row) {
    uint32_t rank = 0, begin = 0;
    while (rank < ranks && row >= prefix[rank])
        begin = prefix[rank++];
    return {rank, row - begin};
}

// A packet cannot cross either the source's range or the current compute block.
__aicore__ constexpr __attribute__((always_inline)) uint32_t combine_group_rows(uint32_t row_in_block, uint32_t valid_m,
                                                uint32_t expert_begin, uint32_t source_begin,
                                                uint32_t source_end) {
    const uint32_t begin = source_begin > expert_begin ? source_begin - expert_begin : 0;
    const uint32_t remaining = source_end - expert_begin - row_in_block;
    const uint32_t available = valid_m - row_in_block;
    return return_batch_rows(row_in_block - begin, remaining < available ? remaining : available);
}

// Packet leaders encode their payload length; covered rows carry length zero.
__aicore__ constexpr __attribute__((always_inline)) uint32_t grouped_return_metadata(uint32_t rank, uint32_t row, uint32_t rows) {
    return kGroupedRows | (rank << 24) | (rows << kReturnRowBits) | row;
}

struct CombineNextRow { uint32_t row, rank; };

// A covered remote row was already included in its leader's WRITE. Local MTE
// still visits each row, even when its metadata carries a grouped length zero.
template <typename metadata_t, typename has_peer_t>
__aicore__ constexpr __attribute__((always_inline)) CombineNextRow next_combine_owner_row(
        metadata_t metadata, uint32_t valid_rows, uint32_t row, uint32_t core,
        uint32_t owners, const has_peer_t& has_peer) {
    for (; row < valid_rows; ++row) {
        const uint32_t value = metadata[row];
        const uint32_t peer = (value & ~kGroupedRows) >> 24;
        if (peer % owners != core) continue;
        const bool covered = (value & kGroupedRows) != 0 and
            ((value & 0x00ffffffu) >> kReturnRowBits) == 0 and has_peer(peer);
        if (not covered) return {row, peer};
    }
    return {valid_rows, 0};
}

} // namespace deep_gemm::ep64_dispatch::layout
