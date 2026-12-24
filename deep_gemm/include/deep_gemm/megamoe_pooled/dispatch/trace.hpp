#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// Non-intrusive, zero-overhead-when-disabled Send/Recv cycle trace for MegaMoE v2 Dispatch pool.
//
// Design principles (aligned with ep64_dispatch/phase_trace.hpp & mega_moe_timer_device.hpp):
//   1. Compile-time template <bool kEnableTrace>: 0 instructions / 0 registers / 0 GM traffic when false.
//   2. Strictly NO extra drain, flush, pipe_fence, or DSB_DDR solely for taking timestamps.
//      Events observe natural scalar issue/poll/sync boundaries on the real hot path.
//   3. Per-worker private 64 B-row / 128 B-aligned GM lanes (zero atomics, zero cross-core sharing).
//   4. Consolidated wait spans: spin loops record ONLY on first miss -> hit (never per-iteration flood).
//   5. Binary-compatible with DeepGEMM-Ascend PhaseTrace header/record layout:
//      magic = 0x44474d4d54524333ULL ("DGMMTRC3"), row stride = 8 x uint64_t (64 B).

#include <cstdint>

#include <deep_gemm/megamoe_pooled/constants.hpp>

#ifdef __CCE__
#include <c_api/asc_simd.h>
#else
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>
#endif

namespace deep_gemm::megamoe_pooled::dispatch {

// Compatible with deep_gemm::ep64_dispatch::kPhaseTraceMagic ("DGMMTRC3")
inline constexpr uint64_t kDispatchTraceMagic = 0x44474d4d54524333ULL;
// Distinguishes pooled Dispatch v2 trace schema in header[6] ("DISPTRC1")
inline constexpr uint64_t kDispatchTraceSchema = 0x4449535054524331ULL;
inline constexpr uint32_t kDispatchTraceWordsPerRow = 8u;
inline constexpr uint32_t kDispatchTraceBytesPerRow = kDispatchTraceWordsPerRow * sizeof(uint64_t);  // 64 B
inline constexpr uint32_t kDefaultTraceLaneCapacity = 1024u;

// Trace category / side flags packed into record[6]
enum TraceSide : uint64_t {
    kTraceSideLifecycle = 0u,
    kTraceSideMeta = 1u,
    kTraceSideShared = 2u,
    kTraceSideSend = 3u,
    kTraceSideRecv = 4u,
};

// Stable fixed event IDs for Dispatch Send/Recv bottleneck analysis.
// Do not renumber existing IDs; offline decoders rely on fixed numeric values.
enum class TraceEvent : uint64_t {
    // Lifecycle & pool load balance
    kStage0Reset = 1u,
    kPoolBarrierWait = 2u,

    // Stage 1: local route scan & RouteReady TTFB anchor
    kStage1RouteScan = 10u,
    kRouteReadyPublish = 11u,
    kFusedRouteMetaCount = 12u,

    // Shared zero-copy path (MM-012)
    kSharedBlockEmit = 20u,

    // Send side (cross-rank metadata, counts, payload batches, SQ backpressure, drain)
    kSendMetaIssue = 30u,
    kSendCountIssue = 31u,
    kSendPeerFlush = 32u,
    kSendPayloadBatch = 33u,
    kSendSqBackpressure = 34u,
    kSendCqPoll = 35u,
    kStage4SendDrain = 36u,
    kSendWave0 = 37u,
    kSendReadyIssue = 38u,
    kSendDoorbell = 39u,

    // Recv side (count wait, ExpertBlockCount, block envelope, Free wait, PlanReady, InboxWait, X1/SF1 copy)
    kRecvCountWait = 40u,
    kRecvExpertPlanPub = 41u,
    kRecvBlockEnvelope = 42u,
    kRecvFreeWait = 43u,
    kRecvPlanEmit = 44u,
    kRecvInboxWait = 45u,
    kRecvPayloadCopy = 46u,
    kRecvReadyObserved = 47u,
    kRecvArrivalWait = 48u,
    kRecvBlockSelect = 49u,
    kRecvProgress = 52u,    // expert, src, batch observed by a probe
    kRecvEarlyIssue = 53u,  // block, first row, issued rows (not completion)
    kRecvHelpCopy = 54u,    // block, owner worker, copied rows (helper steal)
    kRecvBlockBatch = 51u,  // block, src, batch actually selected
    kRecvXReadyPub = 55u,   // block, slot, is_helper (actual XReady publish timestamp)

    // Completion anchor
    kDEndPublish = 50u,
};

// Gate verbose per-src RecvProgress / RecvBlockBatch recording off by default so --profile 1
// does not inject ~7-8 us of synchronous GM trace writes between RecvBlockSelect and RecvPlanEmit.
inline constexpr bool kDispatchVerboseRecvTrace = false;

__aicore__ constexpr uint64_t trace_lane_stride_words(uint32_t lane_capacity) {
    // Matches PhaseTrace: (capacity + 2) * 8 uint64_t words per lane (header + records + 1 pad row).
    // Round (capacity + 2) up to even so every lane starts on a 128 B L2 sector boundary.
    const uint64_t rows = (static_cast<uint64_t>(lane_capacity) + 3u) & ~uint64_t{1u};
    return rows * kDispatchTraceWordsPerRow;
}

__aicore__ constexpr uint64_t trace_buffer_bytes(uint32_t num_lanes, uint32_t lane_capacity) {
    return static_cast<uint64_t>(num_lanes) * trace_lane_stride_words(lane_capacity) * sizeof(uint64_t);
}

__aicore__ constexpr uint64_t pack_trace_meta(
    uint32_t epoch, uint32_t rank, uint32_t pool_size, uint32_t local_id
) {
    return (static_cast<uint64_t>(epoch) << 32u) |
           (static_cast<uint64_t>(rank & 0xffffu) << 16u) |
           (static_cast<uint64_t>(pool_size & 0xffu) << 8u) |
           static_cast<uint64_t>(local_id & 0xffu);
}

// -----------------------------------------------------------------------------
// Compile-time zero-overhead DispatchTrace<kEnableTrace>
// -----------------------------------------------------------------------------

template <bool kEnableTrace>
struct DispatchTrace {
    __aicore__ void open(__gm__ uint64_t*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                         uint64_t = 0ull) {}
    __aicore__ uint64_t now() const { return 0ull; }
    __aicore__ void record(TraceEvent, uint64_t, uint64_t, uint64_t = 0u,
                           uint64_t = 0u, uint64_t = 0u, uint64_t = 0u) {}
    __aicore__ void end(TraceEvent, uint64_t, uint64_t = 0u,
                        uint64_t = 0u, uint64_t = 0u, uint64_t = 0u) {}
    __aicore__ void close() {}
};

template <>
struct DispatchTrace<true> {
    __gm__ uint64_t* lane = nullptr;
    uint64_t start_cycle = 0ull;
    uint64_t meta = 0ull;
    uint32_t capacity = 0u;
    uint32_t count = 0u;
    uint64_t dropped = 0ull;

    __aicore__ inline uint64_t now() const {
#ifdef __CCE__
        return static_cast<uint64_t>(asc_get_system_cycle());
#else
        return static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch())
                .count());
#endif
    }

    __aicore__ inline void open(
        __gm__ uint64_t* buf, uint32_t local_id, uint32_t lane_capacity,
        uint32_t epoch, uint32_t rank, uint32_t pool_size,
        uint64_t start_cycle_override = 0ull
    ) {
        if (buf == nullptr || lane_capacity == 0u) {
            lane = nullptr;
            capacity = 0u;
            return;
        }
        capacity = lane_capacity;
        count = 0u;
        dropped = 0ull;
        meta = pack_trace_meta(epoch, rank, pool_size, local_id);
        lane = buf + static_cast<uint64_t>(local_id) * trace_lane_stride_words(lane_capacity);
        start_cycle = (start_cycle_override != 0ull) ? start_cycle_override : now();
    }

    // Non-fenced plain store to this worker's private GM lane (no DSB_DDR, no drain).
    __aicore__ inline void record(
        TraceEvent ev, uint64_t begin, uint64_t stop, uint64_t task = 0u,
        uint64_t detail0 = 0u, uint64_t detail1 = 0u, uint64_t flags = 0u
    ) {
        if (lane == nullptr) return;
        if (count >= capacity) {
            ++dropped;
            return;
        }
        auto* row = lane + static_cast<uint64_t>(++count) * kDispatchTraceWordsPerRow;
        row[0] = begin;
        row[1] = stop;
        row[2] = static_cast<uint64_t>(ev);
        row[3] = task;
        row[4] = detail0;
        row[5] = detail1;
        row[6] = flags;
        row[7] = 0ull;
    }

    __aicore__ inline void end(
        TraceEvent ev, uint64_t begin, uint64_t task = 0u,
        uint64_t detail0 = 0u, uint64_t detail1 = 0u, uint64_t flags = 0u
    ) {
        record(ev, begin, now(), task, detail0, detail1, flags);
    }

    // Called once on worker exit; host reads after kernel/stream sync (no extra drain here).
    __aicore__ inline void close() {
        if (lane == nullptr) return;
        const uint64_t stop_cycle = now();
        lane[0] = count;
        lane[1] = dropped;
        lane[2] = start_cycle;
        lane[3] = stop_cycle;
        lane[4] = meta;
        lane[5] = kDispatchTraceMagic;
        lane[6] = kDispatchTraceSchema;
        lane[7] = capacity;
    }
};

// Per-block pending timing scratch: zero bytes when kEnableTrace == false.
template <bool kEnableTrace>
struct PendingTraceState {};

template <>
struct PendingTraceState<true> {
    uint64_t block_begin = 0ull;
    uint64_t copy_begin = 0ull;
    uint64_t free_wait_begin = 0ull;
    uint32_t free_wait_iters = 0u;
    uint64_t inbox_wait_begin = 0ull;
    uint32_t inbox_wait_iters = 0u;
    uint64_t last_probe_end = 0ull;
};

// Per-send-batch timing scratch: zero bytes when kEnableTrace == false.
template <bool kEnableTrace>
struct SendTraceState {};

template <>
struct SendTraceState<true> {
    uint64_t batch_begin = 0ull;
    uint64_t backpressure_begin = 0ull;
    uint32_t backpressure_retries = 0u;
};

// -----------------------------------------------------------------------------
// Host-side decoder, Send/Recv bottleneck summary, and Chrome/Perfetto JSON export
// -----------------------------------------------------------------------------

#ifndef __CCE__

inline const char* trace_event_name(TraceEvent ev) {
    switch (ev) {
        case TraceEvent::kStage0Reset: return "Stage0Reset";
        case TraceEvent::kPoolBarrierWait: return "PoolBarrierWait";
        case TraceEvent::kStage1RouteScan: return "Stage1RouteScan";
        case TraceEvent::kRouteReadyPublish: return "RouteReadyPublish";
        case TraceEvent::kSharedBlockEmit: return "SharedBlockEmit";
        case TraceEvent::kSendMetaIssue: return "SendMetaIssue";
        case TraceEvent::kSendCountIssue: return "SendCountIssue";
        case TraceEvent::kSendPeerFlush: return "SendPeerFlush";
        case TraceEvent::kSendPayloadBatch: return "SendPayloadBatch";
        case TraceEvent::kSendSqBackpressure: return "SendSqBackpressure";
        case TraceEvent::kSendCqPoll: return "SendCqPoll";
        case TraceEvent::kStage4SendDrain: return "Stage4SendDrain";
        case TraceEvent::kRecvCountWait: return "RecvCountWait";
        case TraceEvent::kRecvExpertPlanPub: return "RecvExpertPlanPub";
        case TraceEvent::kRecvBlockEnvelope: return "RecvBlockEnvelope";
        case TraceEvent::kRecvFreeWait: return "RecvFreeWait";
        case TraceEvent::kRecvPlanEmit: return "RecvPlanEmit";
        case TraceEvent::kRecvInboxWait: return "RecvInboxWait";
        case TraceEvent::kRecvPayloadCopy: return "RecvPayloadCopy";
        case TraceEvent::kFusedRouteMetaCount: return "FusedRouteMetaCount";
        case TraceEvent::kSendDoorbell: return "SendDoorbell";
        case TraceEvent::kSendWave0: return "SendWave0";
        case TraceEvent::kSendReadyIssue: return "SendReadyIssue";
        case TraceEvent::kRecvArrivalWait: return "RecvArrivalWait";
        case TraceEvent::kRecvProgress: return "RecvProgress";
        case TraceEvent::kRecvBlockBatch: return "RecvBlockBatch";
        case TraceEvent::kRecvEarlyIssue: return "RecvEarlyIssue";
        case TraceEvent::kRecvHelpCopy: return "RecvHelpCopy";
        case TraceEvent::kRecvXReadyPub: return "RecvXReadyPub";
        case TraceEvent::kRecvBlockSelect: return "RecvBlockSelect";
        case TraceEvent::kRecvReadyObserved: return "RecvReadyObserved";
        case TraceEvent::kDEndPublish: return "DEndPublish";
    }
    return "Unknown";
}

inline const char* trace_side_name(uint64_t side) {
    switch (static_cast<TraceSide>(side)) {
        case kTraceSideLifecycle: return "Lifecycle";
        case kTraceSideMeta: return "Meta";
        case kTraceSideShared: return "Shared";
        case kTraceSideSend: return "Send";
        case kTraceSideRecv: return "Recv";
    }
    return "Other";
}

struct TraceEventStat {
    TraceEvent event = TraceEvent::kStage0Reset;
    uint64_t count = 0u;
    uint64_t sum_cycles = 0u;
    uint64_t min_cycles = std::numeric_limits<uint64_t>::max();
    uint64_t max_cycles = 0u;
    uint64_t first_begin = std::numeric_limits<uint64_t>::max();
    uint64_t last_end = 0u;
};

struct DispatchTraceSummary {
    bool valid = false;
    bool complete = false;  // true iff total_dropped == 0
    uint32_t num_workers = 0u;
    uint64_t total_records = 0u;
    uint64_t total_dropped = 0u;

    uint64_t kernel_begin = std::numeric_limits<uint64_t>::max();
    uint64_t kernel_end = 0u;

    // Parallel wall-clock envelopes (non-additive across AIVs, captures overlap)
    uint64_t send_begin = std::numeric_limits<uint64_t>::max();
    uint64_t send_end = 0u;
    uint64_t recv_begin = std::numeric_limits<uint64_t>::max();
    uint64_t recv_end = 0u;

    // Key TTFB milestones relative to kernel_begin (0 if event absent)
    uint64_t ttfb_route_ready = 0u;
    uint64_t ttfb_first_shared_xready = 0u;
    uint64_t ttfb_first_expert_count = 0u;
    uint64_t ttfb_first_routed_plan_ready = 0u;
    uint64_t ttfb_first_ready_issue = 0u;
    uint64_t ttfb_first_ready_observed = 0u;
    uint64_t ttfb_first_routed_xready = 0u;
    uint64_t ttfb_d_end = 0u;
    uint64_t first_routed_block = 0u;
    uint32_t first_routed_dependencies = 0u;
    uint32_t first_routed_max_batch = 0u;

    std::vector<TraceEventStat> event_stats;

    const TraceEventStat* find_stat(TraceEvent ev) const {
        for (const auto& st : event_stats) {
            if (st.event == ev) return &st;
        }
        return nullptr;
    }

    uint64_t kernel_span_cycles() const { return kernel_end >= kernel_begin ? (kernel_end - kernel_begin) : 0u; }
    uint64_t send_envelope_cycles() const { return send_end >= send_begin ? (send_end - send_begin) : 0u; }
    uint64_t recv_envelope_cycles() const { return recv_end >= recv_begin ? (recv_end - recv_begin) : 0u; }
};

inline DispatchTraceSummary summarize_dispatch_trace(
    const uint64_t* trace_buf, uint32_t num_workers, uint32_t lane_capacity
) {
    DispatchTraceSummary sum{};
    if (trace_buf == nullptr || num_workers == 0u || lane_capacity == 0u) return sum;
    sum.num_workers = num_workers;

    const uint64_t stride = trace_lane_stride_words(lane_capacity);
    uint64_t first_routed_end = std::numeric_limits<uint64_t>::max();
    auto upsert_stat = [&](TraceEvent ev) -> TraceEventStat& {
        for (auto& s : sum.event_stats) {
            if (s.event == ev) return s;
        }
        sum.event_stats.push_back(TraceEventStat{ev});
        return sum.event_stats.back();
    };

    for (uint32_t w = 0u; w < num_workers; ++w) {
        const uint64_t* lane = trace_buf + static_cast<uint64_t>(w) * stride;
        const uint64_t count = lane[0];
        const uint64_t dropped = lane[1];
        const uint64_t start = lane[2];
        const uint64_t stop = lane[3];
        const uint64_t magic = lane[5];
        const uint64_t schema = lane[6];

        if (magic != kDispatchTraceMagic || schema != kDispatchTraceSchema) return sum;
        if (count > lane_capacity || start == 0u || stop < start) return sum;

        sum.total_records += count;
        sum.total_dropped += dropped;
        sum.kernel_begin = std::min(sum.kernel_begin, start);
        sum.kernel_end = std::max(sum.kernel_end, stop);
        // A worker has one pending block. Each observed pair belongs to its next routed copy.
        uint32_t dependencies = 0u, max_batch = 0u;

        for (uint64_t i = 1u; i <= count; ++i) {
            const uint64_t* row = lane + i * kDispatchTraceWordsPerRow;
            const uint64_t b = row[0];
            const uint64_t e = row[1];
            const auto ev = static_cast<TraceEvent>(row[2]);
            const uint64_t side = row[6];

            if (b < start || e < b || e > stop) return sum;
            const uint64_t dur = e - b;
            if (ev == TraceEvent::kRecvReadyObserved || ev == TraceEvent::kRecvBlockBatch) {
                ++dependencies;
                max_batch = std::max(max_batch, static_cast<uint32_t>(row[5]));
            } else if (ev == TraceEvent::kRecvPayloadCopy) {
                if (e < first_routed_end) {
                    first_routed_end = e;
                    sum.first_routed_block = row[3];
                    sum.first_routed_dependencies = dependencies;
                    sum.first_routed_max_batch = max_batch;
                }
                dependencies = max_batch = 0u;
            }

            auto& st = upsert_stat(ev);
            ++st.count;
            st.sum_cycles += dur;
            st.min_cycles = std::min(st.min_cycles, dur);
            st.max_cycles = std::max(st.max_cycles, dur);
            st.first_begin = std::min(st.first_begin, b);
            st.last_end = std::max(st.last_end, e);

            if (side == kTraceSideSend) {
                sum.send_begin = std::min(sum.send_begin, b);
                sum.send_end = std::max(sum.send_end, e);
            } else if (side == kTraceSideRecv) {
                sum.recv_begin = std::min(sum.recv_begin, b);
                sum.recv_end = std::max(sum.recv_end, e);
            }
        }
    }

    auto rel_first_end = [&](TraceEvent ev) -> uint64_t {
        // Compute earliest completion across all workers for TTFB milestones.
        uint64_t earliest = std::numeric_limits<uint64_t>::max();
        for (uint32_t w = 0u; w < num_workers; ++w) {
            const uint64_t* lane = trace_buf + static_cast<uint64_t>(w) * stride;
            const uint64_t count = lane[0];
            for (uint64_t i = 1u; i <= count; ++i) {
                const uint64_t* row = lane + i * kDispatchTraceWordsPerRow;
                if (static_cast<TraceEvent>(row[2]) == ev) {
                    earliest = std::min(earliest, row[1]);
                }
            }
        }
        return (earliest != std::numeric_limits<uint64_t>::max() && earliest >= sum.kernel_begin)
                   ? (earliest - sum.kernel_begin)
                   : 0u;
    };

    sum.ttfb_route_ready = rel_first_end(TraceEvent::kRouteReadyPublish);
    sum.ttfb_first_shared_xready = rel_first_end(TraceEvent::kSharedBlockEmit);
    sum.ttfb_first_expert_count = rel_first_end(TraceEvent::kRecvExpertPlanPub);
    sum.ttfb_first_routed_plan_ready = rel_first_end(TraceEvent::kRecvPlanEmit);
    sum.ttfb_first_ready_issue = rel_first_end(TraceEvent::kSendReadyIssue);
    sum.ttfb_first_ready_observed = rel_first_end(sum.find_stat(TraceEvent::kRecvProgress)
        ? TraceEvent::kRecvProgress : TraceEvent::kRecvReadyObserved);
    if (first_routed_end != std::numeric_limits<uint64_t>::max())
        sum.ttfb_first_routed_xready = first_routed_end - sum.kernel_begin;
    sum.ttfb_d_end = rel_first_end(TraceEvent::kDEndPublish);

    sum.complete = (sum.total_dropped == 0u);
    sum.valid = true;
    return sum;
}

inline void print_dispatch_trace_summary(
    const DispatchTraceSummary& s, double cycles_per_us = 1000.0, FILE* out = stdout
) {
    if (!s.valid) {
        std::fprintf(out, "[DISPATCH-TRACE] INVALID trace buffer\n");
        return;
    }
    const auto us = [cycles_per_us](uint64_t cyc) { return static_cast<double>(cyc) / cycles_per_us; };
    std::fprintf(out,
                 "[DISPATCH-TRACE] workers=%u records=%llu dropped=%llu kernel=%.2f us "
                 "send_env=%.2f us recv_env=%.2f us\n",
                 s.num_workers,
                 static_cast<unsigned long long>(s.total_records),
                 static_cast<unsigned long long>(s.total_dropped),
                 us(s.kernel_span_cycles()),
                 us(s.send_envelope_cycles()),
                 us(s.recv_envelope_cycles()));
    std::fprintf(out,
                 "  TTFB(us): RouteReady=%.2f FirstShared=%.2f FirstExpertCnt=%.2f "
                 "FirstPlan=%.2f FirstRoutedX=%.2f DEnd=%.2f\n",
                 us(s.ttfb_route_ready),
                 us(s.ttfb_first_shared_xready),
                 us(s.ttfb_first_expert_count),
                 us(s.ttfb_first_routed_plan_ready),
                 us(s.ttfb_first_routed_xready),
                 us(s.ttfb_d_end));
    if (s.find_stat(TraceEvent::kSendReadyIssue))
        std::fprintf(out, "  FirstSendReadyIssue(us)=%.2f\n", us(s.ttfb_first_ready_issue));
    if (s.find_stat(TraceEvent::kRecvReadyObserved) || s.find_stat(TraceEvent::kRecvProgress))
        std::fprintf(out, "  FirstRecvReadyObserved(us)=%.2f\n", us(s.ttfb_first_ready_observed));
    if (s.first_routed_dependencies != 0u)
        std::fprintf(out, "  FirstRoutedX block=%llu ready_pairs=%u max_batch_id=%u\n",
                     static_cast<unsigned long long>(s.first_routed_block),
                     s.first_routed_dependencies, s.first_routed_max_batch);
    for (const auto& st : s.event_stats) {
        const double mean = st.count > 0u ? (static_cast<double>(st.sum_cycles) / st.count) : 0.0;
        const uint64_t span = st.last_end >= st.first_begin ? (st.last_end - st.first_begin) : 0u;
        std::fprintf(out,
                     "  %-22s cnt=%4llu sum=%8.2f us mean=%6.2f us max=%6.2f us span=%7.2f us\n",
                     trace_event_name(st.event),
                     static_cast<unsigned long long>(st.count),
                     us(st.sum_cycles),
                     mean / cycles_per_us,
                     us(st.max_cycles),
                     us(span));
    }
}

inline bool export_dispatch_chrome_trace_json(
    const uint64_t* trace_buf, uint32_t num_workers, uint32_t lane_capacity,
    const char* path, double cycles_per_us = 1000.0
) {
    const auto sum = summarize_dispatch_trace(trace_buf, num_workers, lane_capacity);
    if (!sum.valid || path == nullptr) return false;

    FILE* fp = std::fopen(path, "w");
    if (fp == nullptr) return false;

    const uint64_t stride = trace_lane_stride_words(lane_capacity);
    std::fprintf(fp, "{\"traceEvents\":[\n");
    bool first = true;
    for (uint32_t w = 0u; w < num_workers; ++w) {
        const uint64_t* lane = trace_buf + static_cast<uint64_t>(w) * stride;
        const uint64_t count = lane[0];
        for (uint64_t i = 1u; i <= count; ++i) {
            const uint64_t* row = lane + i * kDispatchTraceWordsPerRow;
            const double ts_us = static_cast<double>(row[0] - sum.kernel_begin) / cycles_per_us;
            const double dur_us = static_cast<double>(row[1] - row[0]) / cycles_per_us;
            const auto ev = static_cast<TraceEvent>(row[2]);
            std::fprintf(fp,
                         "%s{\"name\":\"%s\",\"cat\":\"%s\",\"ph\":\"X\",\"pid\":%llu,\"tid\":%u,"
                         "\"ts\":%.3f,\"dur\":%.3f,\"args\":{\"task\":%llu,\"detail0\":%llu,\"detail1\":%llu}}\n",
                         first ? "" : ",",
                         trace_event_name(ev),
                         trace_side_name(row[6]),
                         static_cast<unsigned long long>(row[6]),
                         w,
                         ts_us,
                         dur_us,
                         static_cast<unsigned long long>(row[3]),
                         static_cast<unsigned long long>(row[4]),
                         static_cast<unsigned long long>(row[5]));
            first = false;
        }
    }
    std::fprintf(fp, "]}\n");
    std::fclose(fp);
    return true;
}

#endif  // !__CCE__

}  // namespace deep_gemm::megamoe_pooled::dispatch
