#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// Two metadata stages. Ops supplies asynchronous load/wait/select operations;
// the CPU replay delays source reads until wait, like its payload transport.
#include <deep_gemm/megamoe_pooled/combine/config.hpp>

namespace deep_gemm::megamoe_pooled::combine {
template<class Ops>
struct RowPipeline {
    Ops& ops;
    struct Batch {
        uint32_t block = kNone, begin = 0, end = 0;
        bool pending = false;
    } batches[2];
    uint32_t active = 0;

    __aicore__ explicit RowPipeline(Ops& adapter) : ops(adapter) {}
    __aicore__ void wait(uint32_t stage) {
        if (!batches[stage].pending) return;
        ops.wait_rows(stage);
        batches[stage].pending = false;
    }
    __aicore__ void start(uint32_t stage, uint32_t block, uint32_t slot,
                          uint32_t begin, uint32_t end) {
        wait(stage);
        ops.start_rows(stage, slot, begin, end);
        batches[stage] = {block, begin, end, true};
    }
    __aicore__ void prepare(uint32_t block, uint32_t slot, uint32_t begin, uint32_t end) {
        uint32_t stage = active;
        for (uint32_t i = 0; i < 2u; ++i) {
            const auto& b = batches[i];
            if (b.block == block && b.begin <= begin && b.end == end) {
                stage = i;
                break;
            }
        }
        const auto& b = batches[stage];
        if (b.block != block || b.begin > begin || b.end != end)
            start(stage, block, slot, begin, end);
        wait(stage);
        active = stage;
        ops.select_rows(stage, batches[stage].begin);
    }
    __aicore__ void prefetch(uint32_t block, uint32_t slot, uint32_t begin, uint32_t end) {
        const uint32_t stage = active ^ 1u;
        const auto& b = batches[stage];
        if (b.block != block || b.begin != begin || b.end != end)
            start(stage, block, slot, begin, end);
    }
    __aicore__ void finish() { wait(0); wait(1); }
};
}  // namespace deep_gemm::megamoe_pooled::combine
