#pragma once
#include <deep_gemm/ep64_dispatch/timer_layout.hpp>

#ifndef DEEP_GEMM_DISPATCH_TIMER
#define DEEP_GEMM_DISPATCH_TIMER 0
#endif

namespace deep_gemm::ep64_dispatch {

// 原生v5 GM布局的设备端写者；不读取或转换phase trace缓冲区。
template <bool Enabled>
struct NativeTimer {
    __gm__ int64_t* data = nullptr;
    uint32_t lane = 0;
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
                const int64_t tag = (type == AIV_DISPATCH_BLOCK or type == AIV_DISPATCH_ISSUE)
                    ? ((static_cast<int64_t>(tile) + 1) << 32) | rows
                    : (static_cast<int64_t>(tile) + 1) * 2 + rows - 1;
                asc_store_dev(data + N_TIMING_COUNT_END + lane * TAGS_PER_CORE + family * MAX_TAGGED_ITER + index,
                              tag);
            }
        }
    }

    __aicore__ void close() {
        if constexpr (Enabled) {
            using namespace DispatchTimer;
            asc_store_dev(data + lane * COUNTERS_PER_CORE + 1, static_cast<int64_t>(asc_get_system_cycle()));
            for (uint32_t i = 0; i < DYNAMIC_TYPE_COUNT_ENUM; ++i)
                asc_store_dev(data + N_TIMING_COUNTER + lane * DYNAMIC_ITER_PER_CORE + i, static_cast<int64_t>(counts[i]));
            asc_store_dev(data + lane * COUNTERS_PER_CORE + VERSION_OFFSET, int64_t{TIMER_PROTOCOL_VERSION});
        }
    }
};

} // namespace deep_gemm::ep64_dispatch
