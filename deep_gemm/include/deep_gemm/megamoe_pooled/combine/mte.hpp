#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// Segment-local ping/pong scheduling shared by the A5 mover and CPU replay.
// drain consumes outstanding reuse events and retires all reads/writes; no MTE
// work survives a transfer call or requires a GM completion sequence.
#include <deep_gemm/megamoe_pooled/combine/config.hpp>

namespace deep_gemm::megamoe_pooled::combine {
template <class Ops>
struct SegmentMte {
    Ops& ops;
    uint32_t issued = 0;
    bool busy[2]{};

    __aicore__ explicit SegmentMte(Ops& operations) : ops(operations) {}

    __aicore__ void submit(uint64_t source, uint64_t destination, uint32_t bytes) {
        const uint32_t stage = issued & 1u;
        if (busy[stage]) ops.wait_reuse(stage);
        ops.load(stage, source, bytes);
        ops.write(stage, destination, bytes);
        ops.signal_reuse(stage);
        busy[stage] = true;
        ++issued;
    }

    __aicore__ void drain() {
        if (!issued) return;
        for (uint32_t stage = 0; stage < 2u; ++stage)
            if (busy[stage]) ops.wait_reuse(stage);
        ops.finish();
        busy[0] = busy[1] = false;
        issued = 0;
    }

    __aicore__ bool idle() const { return issued == 0u; }
};
}  // namespace deep_gemm::megamoe_pooled::combine
