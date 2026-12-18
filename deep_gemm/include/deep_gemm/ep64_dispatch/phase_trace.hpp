#pragma once

#include <cstdint>
#include <c_api/asc_simd.h>
#include <deep_gemm/ep64_dispatch/native_timer.hpp>

namespace deep_gemm::ep64_dispatch {

enum class PhaseEvent : uint64_t {
    EntryBarrier = 1, MetadataBuild, MetadataReady, RoutedWeightIssue,
    Gmm1Issue, Gmm2Issue, DispatchWait, SwigluWait,
    DispatchIssue, DispatchSync, SwigluIssue, SwigluSync, CombineIssue, CombineSync,
    ReduceOverlap, ReduceTail, PeerPrefixWait, SharedGmm1Issue, SharedGmm2Issue,
    CombineExitWait, SharedWeightIssue, Gmm2FixSync, CommDrain, MetadataWait,
    DispatchRecordWait, CombineFinalPublish,
    MetadataInit, MetadataPeerRetire, MetadataStageRoutes, MetadataSendCounts, MetadataSendRecords,
    MetadataGatherCounts, MetadataBuildPrefixes, MetadataBlockCountWait, MetadataReverseMap, MetadataSendEpochWait,
    DispatchWriteRouteScan = 37, DispatchWritePack = 38, DispatchWriteBatchPostDrain = 41,
    DispatchWriteInboxWait = 42, DispatchWritePackReady = 44,
    DispatchWriteWindowPost = 45, DispatchWriteWindowDrain, DispatchWriteBatchReclaim,
    FirstGmm1XIssue = 48, FirstGmm1XWait, FirstGmm1Mmad, FirstGmm1XPlan,
    DispatchWriteDeferredDrain = 52,
    DispatchFirstBlockMteRead = 53,
    DispatchPostPullProbe = 54,
    DispatchPriorityPackTurn = 55,
    DispatchRecvCountsGate = 56,
    DispatchExpertChunkReady = 57,
    DispatchExpertChunkPost = 58,
    DispatchPackAfterPull = 59,
    DispatchInputWait = 60,
    DispatchPackWaitVeto = 61,
    DispatchWqeBuild = 62,
    DispatchSqPublish = 63,
    DispatchDoorbell = 64,
    DispatchBatch = 65,
    DispatchReadyProbe = 66,
    DispatchReadyHit = 67,
    DispatchSourceReady = 68,
    DispatchSendDone = 69,
    DispatchSendBegin = 70,
    DispatchRecvBegin = 71,
    DispatchSourceWait = 72,
    DispatchRecordRetry = 73,
    DispatchMteWrite = 74,
    CombineDoorbell = 75,
    DispatchSetup = 76,
    DispatchRetireProbe = 77,
    DispatchPullSetup = 78,
    DispatchPullRow = 79,
    DispatchBlock = 80,
};

constexpr uint64_t kPhaseTraceMagic = 0x44474d4d54524333ULL;
constexpr uint32_t kFirstMetadataVfEvent = static_cast<uint32_t>(PhaseEvent::MetadataInit);
constexpr uint32_t kNumMetadataVfEvents = static_cast<uint32_t>(PhaseEvent::MetadataSendEpochWait) - kFirstMetadataVfEvent + 1;
constexpr uint32_t kMetadataVfWordsPerSample = 3;
constexpr uint32_t kMetadataVfScratchRows = (kNumMetadataVfEvents * kMetadataVfWordsPerSample + 7) / 8;
constexpr uint32_t kMinMetadataTraceCapacity = 16;
constexpr uint32_t kMetadataRouteStagingThread = 32;

__aicore__ inline uint64_t phase_task_detail(uint32_t expert, uint32_t n_block) {
    return (static_cast<uint64_t>(expert) << 32) | n_block;
}

// Each lane has one writer. The host reads the header and records after the kernel completes.
template <bool kEnabled>
struct PhaseTrace {
    static constexpr bool kTimer = DEEP_GEMM_DISPATCH_TIMER;
    NativeTimer<kTimer> timer;
    __gm__ uint64_t* lane = nullptr;
    uint64_t start = 0;
    uint32_t capacity = 0;
    uint32_t limit = 0;
    uint32_t count = 0;
    uint64_t dropped = 0;

    __aicore__ inline void open_timer(__gm__ int64_t* buffer, uint32_t lane_idx) {
        timer.open(buffer, lane_idx);
    }

    __aicore__ inline void open(__gm__ uint64_t* buffer, uint32_t lane_idx, uint32_t lane_capacity) {
        if constexpr (kEnabled) {
            capacity = limit = lane_capacity;
            lane = buffer + static_cast<uint64_t>(lane_idx) * (static_cast<uint64_t>(capacity) + 2) * 8;
            start = now();
        }
    }

    __aicore__ inline uint64_t now() const {
        if constexpr (kEnabled or kTimer)
            return static_cast<uint64_t>(asc_get_system_cycle());
        return 0;
    }

    __aicore__ inline void record(PhaseEvent event, uint64_t begin, uint64_t stop, uint64_t task = 0,
                                  uint64_t detail0 = 0, uint64_t detail1 = 0, uint64_t flags = 0) {
        if constexpr (kTimer) {
            using namespace DispatchTimer;
            switch (event) {
                case PhaseEvent::MetadataBuild: timer.fixed(AIV_METADATA, begin, stop); break;
                case PhaseEvent::MetadataWait: timer.fixed(AIC_METADATA_WAIT, begin, stop); break;
                case PhaseEvent::RoutedWeightIssue:
                    timer.dynamic(flags ? AIV_GMM2_PROLOGUE_ISSUE : AIV_GMM1_PROLOGUE_ISSUE, begin, stop); break;
                case PhaseEvent::CombineExitWait:
                    if (timer.lane % 3 == 0) timer.fixed(AIC_END_SYNC, begin, stop);
                    else timer.fixed(AIV_FINAL_CROSS_RANK_WAIT, begin, stop);
                    break;
                case PhaseEvent::CommDrain:
                    if (timer.lane % 3 != 0) timer.fixed(AIV_OUTPUT_SYNC, begin, stop);
                    break;
                case PhaseEvent::Gmm1Issue: timer.dynamic(AIC_GMM1_ISSUE, begin, stop, detail0); break;
                case PhaseEvent::Gmm2Issue: timer.dynamic(AIC_GMM2_ISSUE, begin, stop); break;
                case PhaseEvent::SharedGmm1Issue: timer.dynamic(AIC_SHARED_GMM1_ISSUE, begin, stop); break;
                case PhaseEvent::SharedGmm2Issue: timer.dynamic(AIC_SHARED_GMM2_ISSUE, begin, stop); break;
                case PhaseEvent::DispatchWait: timer.dynamic(AIC_GMM1_WAIT, begin, stop); break;
                case PhaseEvent::SwigluWait: timer.dynamic(AIC_GMM2_WAIT, begin, stop); break;
                case PhaseEvent::DispatchRecordWait: timer.dynamic(AIV_DISPATCH_WAIT, begin, stop, task); break;
                case PhaseEvent::DispatchIssue: timer.dynamic(AIV_DISPATCH_ISSUE, begin, stop, task, detail1); break;
                case PhaseEvent::DispatchSync: timer.dynamic(AIV_DISPATCH_SYNC, begin, stop, task); break;
                case PhaseEvent::DispatchBlock: timer.dynamic(AIV_DISPATCH_BLOCK, begin, stop, task, detail1); break;
                case PhaseEvent::SwigluIssue:
                    timer.dynamic(flags ? AIV_SHARED_SWIGLU_ISSUE : AIV_SWIGLU_ISSUE, begin, stop); break;
                case PhaseEvent::Gmm2FixSync:
                    timer.dynamic(flags ? AIV_SHARED_GMM2_WAIT : AIV_COMBINE_WAIT, begin, stop); break;
                case PhaseEvent::CombineIssue: timer.dynamic(AIV_COMBINE_ISSUE, begin, stop); break;
                case PhaseEvent::ReduceOverlap:
                case PhaseEvent::ReduceTail: timer.dynamic(AIV_REDUCE_ISSUE, begin, stop); break;
                case PhaseEvent::DispatchWritePack:
                case PhaseEvent::DispatchWriteInboxWait:
                case PhaseEvent::DispatchExpertChunkPost:
                case PhaseEvent::DispatchWqeBuild:
                case PhaseEvent::DispatchSqPublish:
                case PhaseEvent::DispatchDoorbell:
                case PhaseEvent::CombineDoorbell:
                case PhaseEvent::DispatchSetup:
                case PhaseEvent::DispatchRetireProbe:
                case PhaseEvent::DispatchBatch:
                case PhaseEvent::DispatchReadyProbe:
                case PhaseEvent::DispatchReadyHit:
                case PhaseEvent::DispatchSourceReady:
                case PhaseEvent::DispatchSendDone:
                case PhaseEvent::DispatchSendBegin:
                case PhaseEvent::DispatchRecvBegin:
                case PhaseEvent::DispatchPullSetup:
                case PhaseEvent::DispatchPullRow:
                case PhaseEvent::DispatchSourceWait:
                case PhaseEvent::DispatchMteWrite:
                case PhaseEvent::DispatchRecordRetry:
                case PhaseEvent::CombineSync:
                    timer.dispatch(static_cast<uint32_t>(event), begin, stop, task, detail0, detail1, flags);
                    break;
                default: break;
            }
        }
        if constexpr (kEnabled) {
            if (count >= limit) {
                ++ dropped;
                return;
            }
            auto row = lane + uint64_t{8} * (++ count);
            row[0] = begin;
            row[1] = stop;
            row[2] = static_cast<uint64_t>(event);
            row[3] = task;
            row[4] = detail0;
            row[5] = detail1;
            row[6] = flags;
        }
    }

    __aicore__ inline void end(PhaseEvent event, uint64_t begin, uint64_t task = 0,
                               uint64_t detail0 = 0, uint64_t detail1 = 0, uint64_t flags = 0) {
        record(event, begin, now(), task, detail0, detail1, flags);
    }

    __aicore__ inline __gm__ uint64_t* reserve_metadata_vf() {
        if constexpr (kEnabled) {
            if (capacity >= kMinMetadataTraceCapacity) {
                // The last row is padding; the other scratch rows become
                // available for ordinary records once these samples are read.
                limit = capacity - (kMetadataVfScratchRows - 1);
                return lane + (static_cast<uint64_t>(limit) + 1) * 8;
            }
        }
        return nullptr;
    }

    __aicore__ inline void collect_metadata_vf(__gm__ const uint64_t* scratch,
                                               uint64_t scalar_begin, uint64_t scalar_end) {
        if constexpr (kEnabled) {
            if (scratch == nullptr)
                return;
            // These words might overlap the last trace records. Read the
            // whole scratch before restoring the lane's record capacity.
            uint64_t samples[kNumMetadataVfEvents][2];
            #pragma unroll
            for (uint32_t i = 0; i < kNumMetadataVfEvents; ++i) {
                const auto sample = reinterpret_cast<__gm__ volatile const uint64_t*>(
                    scratch + i * kMetadataVfWordsPerSample);
                const auto scalar_tag = sample[2];
                samples[i][0] = scalar_tag == scalar_begin ? sample[0] : 0;
                samples[i][1] = scalar_tag == scalar_begin ? sample[1] : 0;
            }
            limit = capacity;
            #pragma unroll
            for (uint32_t i = 0; i < kNumMetadataVfEvents; ++i) {
                if (samples[i][1] <= samples[i][0])
                    continue;
                const auto event = static_cast<PhaseEvent>(kFirstMetadataVfEvent + i);
                const auto thread = event == PhaseEvent::MetadataStageRoutes ? kMetadataRouteStagingThread : 0;
                // Scalar times are the enclosing VF span, not a shared
                // counter with the SIMT thread. Store the raw offsets separately.
                record(event, scalar_begin, scalar_end, thread, samples[i][0], samples[i][1]);
            }
        }
    }

    template <bool kLowLatency>
    __aicore__ inline void close() {
        timer.close();
        if constexpr (kEnabled) {
            const uint64_t stop = now();
            lane[0] = count;
            lane[1] = dropped;
            lane[2] = start;
            lane[3] = stop;
            lane[4] = kLowLatency;
            lane[5] = kPhaseTraceMagic;
        }
    }
};

} // namespace deep_gemm::ep64_dispatch
