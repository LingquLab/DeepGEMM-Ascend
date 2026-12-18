#pragma once

// W-owned projection of the documented v1 interface, not a replacement for Run.
// The integration owner binds these addresses to its authoritative region table.
#include <cstddef>
#include <cstdint>

#ifdef __CCE__
#define DGW_INLINE __aicore__ inline
#else
#define DGW_INLINE inline
#endif

namespace deep_gemm::pooled::weights {

enum class Error : uint32_t {
    none = 0, epoch = 1, generation = 2, layer = 3, expert = 4,
    readers = 5, not_free = 6, end_generation = 7, timeout = 8,
};

struct RequestHead {
    uint32_t epoch, h, layer, expert, count;
};
static_assert(sizeof(RequestHead) == 20);
static_assert(offsetof(RequestHead, count) == 16);

// Module-owned error adapter: logical fields follow README's Error contract.
// Binary binding to the eventual common Error region needs G/W confirmation.
struct ErrorRecord {
    uint32_t epoch, code, object, expected, observed;
};
static_assert(sizeof(ErrorRecord) == 20);

struct Shape {
    uint32_t hidden, intermediate, local_experts;
    uint32_t block_slots, weight_slots, workers;
};

struct Layout {
    Shape shape;
    DGW_INLINE uint32_t n(uint32_t layer) const {
        return layer == 1 ? 2 * shape.intermediate : shape.hidden;
    }
    DGW_INLINE uint32_t k(uint32_t layer) const {
        return layer == 1 ? shape.hidden : shape.intermediate;
    }
    DGW_INLINE uint32_t n_count(uint32_t layer) const { return n(layer) / 512; }
    DGW_INLINE uint32_t k_count(uint32_t layer) const { return k(layer) / 256; }
    DGW_INLINE uint32_t n_capacity() const {
        const uint32_t a = shape.intermediate / 256, o = shape.hidden / 512;
        return a > o ? a : o;
    }
    DGW_INLINE uint32_t k_capacity() const {
        return (shape.hidden > shape.intermediate ? shape.hidden : shape.intermediate) / 256;
    }
    DGW_INLINE uint64_t request_stride() const { return (uint64_t{5} + shape.block_slots) * 4; }
    DGW_INLINE uint64_t slot_bytes() const { return uint64_t{2} * shape.intermediate * shape.hidden; }
    DGW_INLINE uint64_t source_expert_bytes(uint32_t layer) const {
        return uint64_t{n(layer)} * k(layer) / 2;
    }
    DGW_INLINE uint64_t output_offset(uint32_t u, uint32_t layer, uint32_t ni, uint32_t ki) const {
        return uint64_t{u} * slot_bytes() + (uint64_t{ni} * (k(layer) / 32) + 8 * ki) * 512 * 32;
    }
    DGW_INLINE uint64_t source_offset(uint32_t layer, uint32_t expert, uint32_t ni, uint32_t ki) const {
        return uint64_t{expert} * source_expert_bytes(layer) +
               (uint64_t{ni} * (k(layer) / 32) + 8 * ki) * 512 * 16;
    }
    DGW_INLINE uint64_t ready_index(uint32_t u, uint32_t ni, uint32_t ki) const {
        return (uint64_t{u} * n_capacity() + ni) * k_capacity() + ki;
    }
    DGW_INLINE uint64_t ready_count() const {
        return uint64_t{shape.weight_slots} * n_capacity() * k_capacity();
    }
};

// Private, not part of the public GM protocol. Each worker owns one record per u.
// Cache-line isolation also lets the coordinator inspect completion safely.
struct alignas(128) WorkerSlot {
    uint32_t h, layer, expert, next_task, completed_h, published_h;
    uint32_t reserved[26];
};
static_assert(sizeof(WorkerSlot) == 128);

struct alignas(128) Timing {
    uint64_t begin, end, expanded_bytes, tiles;
    uint32_t error_code, error_u, error_expected, error_observed, error_epoch, end_epoch;
    uint64_t reserved[9];
};
static_assert(sizeof(Timing) == 128);

// All addresses refer to device GM; capacities are checked by the host adapter.
struct Arguments {
    uint64_t w4_l1, w4_l2, w8, requests;
    uint64_t req_ready, w_ready, w_done, w_free;
    uint64_t req_end, last_h, w_end;
    uint64_t abort_words, own_abort, error;
    uint64_t scratch, timing;
    Shape shape;
    uint32_t epoch, abort_count;
    uint64_t timeout_cycles;
};
static_assert(sizeof(Arguments) == 168);

DGW_INLINE uint8_t expand_nibble(uint8_t code) {
    return static_cast<uint8_t>(((code & 8u) << 4) | ((code & 7u) << 2));
}

} // namespace deep_gemm::pooled::weights

#undef DGW_INLINE
