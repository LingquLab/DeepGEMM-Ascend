#pragma once

#include "contract.hpp"
#include <limits>
#include <stdexcept>

namespace deep_gemm::pooled::weights {

inline uint64_t checked_mul(uint64_t a, uint64_t b) {
    if (b && a > std::numeric_limits<uint64_t>::max() / b)
        throw std::overflow_error("W workspace byte count overflow");
    return a * b;
}

struct Sizes {
    uint64_t w4_l1, w4_l2, w8, requests, ready, scratch, timing;
};

inline Sizes workspace_sizes(Shape shape) {
    if (!shape.hidden || shape.hidden % 1024 || shape.intermediate < 512 ||
        shape.intermediate % 256 || shape.intermediate > UINT32_MAX / 2 ||
        !shape.local_experts || !shape.block_slots || !shape.weight_slots ||
        !shape.workers || shape.workers > 64)
        throw std::invalid_argument("Invalid W shape or A5 pool size");
    const Layout layout{shape};
    const uint64_t n1 = uint64_t{2} * shape.intermediate;
    const uint64_t w1 = checked_mul(n1, shape.hidden);
    const uint64_t w2 = checked_mul(shape.hidden, shape.intermediate);
    if (w1 / 131072 > UINT32_MAX - shape.workers || w2 / 131072 > UINT32_MAX - shape.workers)
        throw std::overflow_error("W tile index exceeds uint32 capacity");
    const uint64_t ready = checked_mul(checked_mul(shape.weight_slots, layout.n_capacity()), layout.k_capacity());
    return {checked_mul(shape.local_experts, w1 / 2), checked_mul(shape.local_experts, w2 / 2),
            checked_mul(shape.weight_slots, w1), checked_mul(shape.weight_slots, layout.request_stride()),
            checked_mul(ready, sizeof(uint32_t)),
            checked_mul(checked_mul(shape.weight_slots, shape.workers), sizeof(WorkerSlot)),
            checked_mul(shape.workers, sizeof(Timing))};
}

inline void validate_request(const Shape& shape, uint32_t epoch, uint32_t expected_h,
                             uint32_t free_h, const RequestHead& req) {
    if (!epoch || req.epoch != epoch || !expected_h || req.h != expected_h)
        throw std::invalid_argument("W epoch or generation mismatch");
    if (req.layer != 1 && req.layer != 2)
        throw std::invalid_argument("W layer must be 1 or 2");
    if (req.expert >= shape.local_experts || !req.count || req.count > shape.block_slots)
        throw std::invalid_argument("W expert or reader count invalid");
    if (free_h != expected_h - 1)
        throw std::invalid_argument("W request reuses an unreturned slot");
}

} // namespace deep_gemm::pooled::weights
