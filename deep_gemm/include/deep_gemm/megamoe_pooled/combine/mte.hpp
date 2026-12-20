#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// Segment-local two/three-stage scheduling shared by A5 and CPU replay.
// drain consumes outstanding reuse events and retires all reads/writes; no MTE
// work survives a transfer call or requires a GM completion sequence.
#include <deep_gemm/megamoe_pooled/combine/config.hpp>

namespace deep_gemm::megamoe_pooled::combine {
template <class Ops>
struct SegmentMte {
    Ops& ops;
    uint32_t issued = 0, next = 0;
    const uint32_t stages;

    __aicore__ explicit SegmentMte(Ops& operations) : ops(operations), stages(operations.stages_count()) {}

    __aicore__ void submit(uint64_t source, uint64_t destination, uint32_t bytes) {
        const uint32_t stage = next;
        if (issued >= stages) ops.wait_reuse(stage);
        ops.load(stage, source, bytes);
        ops.write(stage, destination, bytes);
        ops.signal_reuse(stage);
        if (++next == stages) next = 0;
        ++issued;
    }

    __aicore__ void drain() {
        if (!issued) return;
        for (uint32_t stage = 0; stage < stages && stage < issued; ++stage)
            ops.wait_reuse(stage);
        ops.finish();
        issued = next = 0;
    }

    __aicore__ bool idle() const { return issued == 0u; }
};
}  // namespace deep_gemm::megamoe_pooled::combine
