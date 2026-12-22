#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// D7 only. The Host clears the entire record before each standalone launch.
#include <cstdint>

namespace deep_gemm::megamoe_pooled::combine {
inline constexpr uint32_t kTracePeers = 64, kTraceBatches = 64;
struct BatchTrace {
    uint64_t rows, ready_mask, first_built, last_built, copy_begin, copy_done, db_begin, db_end;
    uint64_t first_poll, misses, cqe, retired;
};
struct Timeline {
    uint64_t config_loaded, io_built, peers_done, all_data_done;
    uint64_t input_done, reduce_emit, output_done;
    uint64_t ready_sent[kTracePeers], observed[kTracePeers];
    uint64_t batches;
    BatchTrace batch[kTraceBatches];
};

#ifdef __CCE__
// Only the data SQ is attached. Its ordered tail completions cover one batch
// each. Preserve the actual retirement span so the Host can verify pairing.
struct QueueTrace {
    __gm__ Timeline* out = nullptr;
    uint32_t posted = 0, completed = 0, attempts = 0;
    uint64_t ready_mask = 0;
    uint64_t first_built = 0, last_built = 0, first_poll = 0;

    __aicore__ void built(uint32_t staged) {
        last_built = DeviceMemOps::now_cycle();
        if (!staged) first_built = last_built;
    }
    __aicore__ void publish(uint32_t rows, uint64_t begin, uint64_t done, uint64_t db, uint64_t end) {
        if (!out) return;
        const auto index = posted++;
        if (index < kTraceBatches) {
            auto* b = out->batch + index;
            DeviceMemOps::store64(&b->rows, rows);
            DeviceMemOps::store64(&b->ready_mask, ready_mask);
            DeviceMemOps::store64(&b->first_built, first_built);
            DeviceMemOps::store64(&b->last_built, last_built);
            DeviceMemOps::store64(&b->copy_begin, begin);
            DeviceMemOps::store64(&b->copy_done, done);
            DeviceMemOps::store64(&b->db_begin, db);
            DeviceMemOps::store64(&b->db_end, end);
        }
        ready_mask = 0;
    }
    __aicore__ void retire(uint32_t rows) {
        const auto tick = DeviceMemOps::now_cycle();
        if (out && completed < kTraceBatches) {
            auto* b = out->batch + completed;
            DeviceMemOps::store64(&b->first_poll, first_poll);
            DeviceMemOps::store64(&b->misses, attempts - 1u);
            DeviceMemOps::store64(&b->cqe, tick);
            DeviceMemOps::store64(&b->retired, rows);
        }
        ++completed;
        attempts = 0;
    }
};
#endif
}  // namespace deep_gemm::megamoe_pooled::combine
