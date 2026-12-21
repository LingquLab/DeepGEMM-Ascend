#pragma once

// Explicit experimental W-owned ABI: resident W1[6] + W2[6].
// This is NOT the common v2 3+3 run_weights_pool entry or its slot/round mapping.
#include <deep_gemm/megamoe_pooled/weights/kernel.hpp>

namespace deep_gemm::megamoe_pooled::weights {
inline constexpr uint32_t kResident6Magic = 0x57523631u; // WR61
inline constexpr uint32_t kResident6Version = 1u;
inline constexpr uint32_t kResident6Slots = 6u;
inline constexpr uint32_t kResident6Tasks = 12u;
inline constexpr uint32_t kResident6MaxWorkers = 32u; // one AIV per AIC execution group

struct alignas(128) Resident6Config {
    uint32_t magic = kResident6Magic;
    uint32_t version = kResident6Version;
    uint32_t epoch = 1u;
    uint32_t experts = 6u;
    uint32_t hidden = 5120u;
    uint32_t intermediate = 2304u;
    uint32_t workers = 16u;
    uint32_t active_experts = 0x3fu; // immutable launch-wide decision; not sampled independently
    uint64_t output = 0u;
    uint64_t w4_l1 = 0u;
    uint64_t w4_l2 = 0u;
    uint64_t control = 0u;
    uint64_t trace = 0u;
    uint64_t timeout_cycles = 2'000'000'000ull;
    uint32_t enable_consumer = 0u;
    uint32_t reserved = 0u;
    uint32_t aiv_local_id[kMaxAIVCores];
};

struct alignas(128) Resident6Control {
    SignalSlot complete[kResident6Tasks]; // one atomic arrival counter per task, initially zero
    SignalSlot ready[kResident6Tasks];    // W0 publishes epoch after complete[task] == workers
    SignalSlot errors[kResident6MaxWorkers];
    SignalSlot abort_request;            // test/external stop or identical epoch writes by failed workers
    SignalSlot first_error;              // W0 only
    SignalSlot w_end;                    // W0 only; producer completion, NOT consumer retirement
    SignalSlot consumer_errors;
    WorkerTimingSlot timing[kResident6MaxWorkers];
};
static_assert(alignof(Resident6Config) == 128u);
static_assert(sizeof(Resident6Control) % 128u == 0u);

__aicore__ constexpr uint64_t resident6_output_bytes(uint32_t h, uint32_t i) {
    return uint64_t{kResident6Slots} * (w1_slot_bytes(h, i) + w2_slot_bytes(h, i));
}
__aicore__ constexpr uint64_t resident6_expert_offset(uint32_t layer, uint32_t expert, uint32_t h, uint32_t i) {
    return (layer == 0u ? 0ull : uint64_t{kResident6Slots} * w1_slot_bytes(h, i)) +
           uint64_t{expert} * (layer == 0u ? w1_slot_bytes(h, i) : w2_slot_bytes(h, i));
}
inline bool validate_resident6(const Resident6Config& c) {
    if (c.magic != kResident6Magic || c.version != kResident6Version || c.epoch == 0u ||
        c.experts > 6u || c.workers == 0u || c.workers > 32u ||
        c.hidden == 0u || c.hidden % 1024u != 0u || c.intermediate < 512u || c.intermediate % 256u != 0u ||
        (c.active_experts & ~((1u << c.experts) - 1u)) != 0u ||
        c.output == 0u || c.w4_l1 == 0u || c.w4_l2 == 0u || c.control == 0u ||
        (c.output | c.w4_l1 | c.w4_l2 | c.control | c.trace) % 128u != 0u) return false;
    uint32_t seen[32] = {};
    for (uint32_t aiv = 0u; aiv < kMaxAIVCores; ++aiv) {
        const auto lid = c.aiv_local_id[aiv];
        if (lid == kNone) continue;
        if ((aiv & 1u) != 0u || lid >= c.workers || ++seen[lid] != 1u) return false;
    }
    for (uint32_t lid = 0u; lid < c.workers; ++lid) if (seen[lid] != 1u) return false;
    return true;
}

#ifdef __CCE__
template <bool Enabled>
struct Resident6Trace {
    uint64_t begins[kResident6Tasks], ends[kResident6Tasks];
    __aicore__ inline void begin(uint32_t task) {
        if constexpr (Enabled) begins[task] = DeviceMemOps::now_cycle();
    }
    __aicore__ inline void end(uint32_t task) {
        if constexpr (Enabled) ends[task] = DeviceMemOps::now_cycle();
    }
    __aicore__ inline void dump(__gm__ uint64_t* base, uint32_t lid, uint32_t core,
                               uint32_t tasks, uint64_t start, uint64_t stop) {
        if constexpr (Enabled) {
            auto* lane = base + uint64_t{lid} * (kResident6Tasks + 1u) * 8u;
            DeviceMemOps::store64(lane + 0u, tasks);
            DeviceMemOps::store64(lane + 1u, 0u);
            DeviceMemOps::store64(lane + 2u, lid);
            DeviceMemOps::store64(lane + 3u, core);
            DeviceMemOps::store64(lane + 4u, 0u);
            DeviceMemOps::store64(lane + 5u, start);
            DeviceMemOps::store64(lane + 6u, stop);
            DeviceMemOps::store64(lane + 7u, 1000u);
            for (uint32_t j = 0u; j < tasks; ++j) {
                auto* row = lane + uint64_t{j + 1u} * 8u;
                DeviceMemOps::store64(row + 0u, begins[j]);
                DeviceMemOps::store64(row + 1u, ends[j]);
                DeviceMemOps::store64(row + 2u, j);
            }
            DeviceMemOps::barrier_ddr();
        }
    }
};

// Called only by W0. A pending completion never blocks the caller: workers, including
// W0, may immediately execute subsequent immutable tasks in other resident slots.
__aicore__ inline void resident6_pump_ready(__gm__ Resident6Control* ctrl, uint32_t& next,
                                          uint32_t tasks, uint32_t workers, uint32_t epoch) {
    while (next < tasks && DeviceMemOps::load32(&ctrl->complete[next].value) == workers) {
        if (DeviceMemOps::load32(&ctrl->abort_request.value) == epoch) return;
        DeviceMemOps::barrier_ddr();
        DeviceMemOps::store32(&ctrl->ready[next].value, epoch);
        ++next;
    }
}

template <bool Trace = false, uint32_t ChunkK32 = kDefaultMaxChunkK32>
__aicore__ inline void run_resident6(__gm__ const Resident6Config* c, uint32_t lid, uint32_t core) {
    const uint64_t start = DeviceMemOps::now_cycle();
    const uint32_t workers = c->workers, experts = c->experts, epoch = c->epoch;
    auto* ctrl = reinterpret_cast<__gm__ Resident6Control*>(c->control);
    if (c->magic != kResident6Magic || c->version != kResident6Version || workers == 0u ||
        workers > kResident6MaxWorkers || lid >= workers || experts > 6u) return;
    const uint32_t tasks = 2u * experts;
    const uint32_t active = c->active_experts;
    const uint64_t timeout = c->timeout_cycles;
    WeightsPlan plan{};
    plan.epoch = epoch;
    plan.local_experts = experts;
    plan.hidden = c->hidden;
    plan.intermediate_hidden = c->intermediate;
    plan.workspace_base = c->output;
    plan.w4_l1 = c->w4_l1;
    plan.w4_l2 = c->w4_l2;
    plan.w1_pool.offset = 0u;
    plan.w2_pool.offset = uint64_t{kResident6Slots} * w1_slot_bytes(plan.hidden, plan.intermediate_hidden);
    AivK32DoubleBufferExpander<ChunkK32> expander{};
    Resident6Trace<Trace> trace{};
    auto stopped = [&]() __aicore__ -> bool {
        return DeviceMemOps::load32(&ctrl->abort_request.value) == epoch;
    };
    uint32_t next_ready = 0u, finished = 0u;
    uint64_t expanded_bytes = 0u;
    bool ok = true;
    for (uint32_t task = 0u; task < tasks; ++task) {
        if (stopped()) { ok = false; break; }
        const uint32_t layer = task & 1u, expert = task >> 1u;
        const auto range = compute_k32_range(plan.layer_k(layer), lid, workers);
        trace.begin(task);
        if ((active >> expert) & 1u) {
            ok = expander.expand_worker_slice(plan, layer, expert, expert, range, stopped);
            expander.drain_writes();
            if (!ok) break;
            expanded_bytes += uint64_t{range.count()} * plan.layer_n_blocks(layer) * kBlockN * kMxGroupSize;
        }
        trace.end(task);
        // Counter belongs to this task only. A fast worker cannot pay a slow worker's arrival
        // for an earlier task by incrementing a shared cross-task cumulative counter.
        DeviceMemOps::atomic_add32(&ctrl->complete[task].value, 1u);
        ++finished;
        if (lid == 0u) resident6_pump_ready(ctrl, next_ready, tasks, workers, epoch);
    }
    expander.finish();
    if (lid == 0u && ok) {
        while (next_ready < tasks) {
            if (stopped()) { ok = false; break; }
            resident6_pump_ready(ctrl, next_ready, tasks, workers, epoch);
            if (timeout != 0u && DeviceMemOps::now_cycle() - start > timeout) {
                DeviceMemOps::store32(&ctrl->errors[0].value, 1u);
                DeviceMemOps::store32(&ctrl->abort_request.value, epoch);
                ok = false;
                break;
            }
        }
        if (ok) {
            DeviceMemOps::barrier_ddr();
            DeviceMemOps::store32(&ctrl->w_end.value, epoch);
            DeviceMemOps::barrier_ddr();
        }
    }
    if (!ok && lid == 0u) {
        DeviceMemOps::store32(&ctrl->first_error.value, 1u);
        DeviceMemOps::barrier_ddr();
    }
    const uint64_t stop = DeviceMemOps::now_cycle();
    auto* timing = &ctrl->timing[lid];
    DeviceMemOps::store64(&timing->begin_cycle, start);
    DeviceMemOps::store64(&timing->end_cycle, stop);
    DeviceMemOps::store64(&timing->expanded_bytes, expanded_bytes);
    DeviceMemOps::store64(&timing->k32_strips, finished);
    DeviceMemOps::store64(&timing->reserved[0], core);
    DeviceMemOps::store64(&timing->reserved[1], 0u);
    trace.dump(reinterpret_cast<__gm__ uint64_t*>(c->trace), lid, core, finished, start, stop);
}
#endif
} // namespace deep_gemm::megamoe_pooled::weights
