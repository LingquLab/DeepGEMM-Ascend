#pragma once
#include <deep_gemm/ep64_dispatch/timer_layout.hpp>

#ifndef DEEP_GEMM_DISPATCH_TIMER
#define DEEP_GEMM_DISPATCH_TIMER 0
#endif

namespace deep_gemm::ep64_dispatch {

// URMA Dispatch 独立的原生 GM timer 写者：保留 AIV_DISPATCH_BLOCK 块包络与 v2-sgl 的逐事件 dispatch 流。
template <bool Enabled>
struct NativeTimer {
    __gm__ int64_t* data = nullptr;
    uint32_t lane = 0, dispatch_count = 0;
    uint32_t counts[DispatchTimer::DYNAMIC_TYPE_COUNT_ENUM]{};

    __aicore__ void open(__gm__ int64_t* buffer, uint32_t index) {
        if constexpr (Enabled) {
            data = buffer;
            lane = index;
            fixed(DispatchTimer::KERNEL_TIMING_IDX, asc_get_system_cycle(), 0);
        }
    }

    __aicore__ void fixed(DispatchTimer::FixedTiming type, uint64_t begin, uint64_t end) {
        if constexpr (Enabled) {
            asc_store_dev(data + lane * DispatchTimer::COUNTERS_PER_CORE + 2 * type, static_cast<int64_t>(begin));
            asc_store_dev(data + lane * DispatchTimer::COUNTERS_PER_CORE + 2 * type + 1, static_cast<int64_t>(end));
        }
    }

    __aicore__ void dynamic(DispatchTimer::DynamicTimingType type, uint64_t begin, uint64_t end,
                            uint32_t tile = 0, uint32_t rows = 1) {
        if constexpr (Enabled) {
            using namespace DispatchTimer;
            const auto index = counts[type]++;
            if (index < MAX_DYNAMIC_ITER) {
                const auto slot = FIXED_TIMING_COUNT + type * MAX_DYNAMIC_ITER + index;
                asc_store_dev(data + lane * COUNTERS_PER_CORE + 2 * slot, static_cast<int64_t>(begin));
                asc_store_dev(data + lane * COUNTERS_PER_CORE + 2 * slot + 1, static_cast<int64_t>(end));
            }
            const int family = type == AIV_DISPATCH_WAIT ? 0 : type == AIV_DISPATCH_ISSUE ? 1 :
                               type == AIV_DISPATCH_SYNC ? 2 : type == AIC_GMM1_ISSUE ? 3 :
                               type == AIV_DISPATCH_BLOCK ? 4 : -1;
            if (index < MAX_TAGGED_ITER and family >= 0) {
                const int64_t tag = (family == 1 or family == 4)
                    ? ((static_cast<int64_t>(tile) + 1) << 32) | static_cast<int64_t>(rows)
                    : (static_cast<int64_t>(tile) + 1) * 2 + rows - 1;
                asc_store_dev(data + N_TIMING_COUNT_END + lane * TAGS_PER_CORE + family * MAX_TAGGED_ITER + index, tag);
            }
        }
    }

    __aicore__ __gm__ int64_t* dispatch_base() const {
        return data + DispatchTimer::DISPATCH_BASE +
            (lane / 3 * 2 + lane % 3 - 1) * DispatchTimer::DISPATCH_STRIDE;
    }

    // Same event payload as phase, independently written at the observation site.
    __aicore__ void dispatch(uint32_t id, uint64_t begin, uint64_t end, uint64_t task,
                             uint64_t d0, uint64_t d1, uint64_t flags) {
        if constexpr (Enabled) {
            const auto index = dispatch_count++;
            if (index >= DispatchTimer::DISPATCH_CAPACITY) return;
            auto row = dispatch_base() + 16 + index * DispatchTimer::DISPATCH_WORDS;
            asc_store_dev(row, static_cast<int64_t>(begin));
            asc_store_dev(row + 1, static_cast<int64_t>(end));
            asc_store_dev(row + 2, static_cast<int64_t>(id));
            asc_store_dev(row + 3, static_cast<int64_t>(task));
            asc_store_dev(row + 4, static_cast<int64_t>(d0));
            asc_store_dev(row + 5, static_cast<int64_t>(d1));
            asc_store_dev(row + 6, static_cast<int64_t>(flags));
        }
    }

    __aicore__ void close() {
        if constexpr (Enabled) {
            using namespace DispatchTimer;
            asc_store_dev(data + lane * COUNTERS_PER_CORE + 1, static_cast<int64_t>(asc_get_system_cycle()));
            if (lane % 3 != 0)
                asc_store_dev(dispatch_base(), static_cast<int64_t>(dispatch_count));
            for (uint32_t i = 0; i < DYNAMIC_TYPE_COUNT_ENUM; ++i)
                asc_store_dev(data + N_TIMING_COUNTER + lane * DYNAMIC_ITER_PER_CORE + i, static_cast<int64_t>(counts[i]));
            asc_store_dev(data + lane * COUNTERS_PER_CORE + VERSION_OFFSET, int64_t{TIMER_PROTOCOL_VERSION});
        }
    }
};

} // namespace deep_gemm::ep64_dispatch
