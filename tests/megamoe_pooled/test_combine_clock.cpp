// Copyright (c) 2026, DeepGEMM Ascend contributors.
// Replay the actual clock entry points with atomic host mailboxes. Logical
// ticks exercise the protocol and offset sign, not hardware latency.
#include "combine_clock.hpp"
#include <deep_gemm/layout/sym_buffer.hpp>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <thread>
#include <vector>

#define __global__
#define __vector__
#define __ubuf__
void asc_init() {}
template<class T> T asc_load_dev(T* p) { return std::atomic_ref<T>(*p).load(); }
template<class T> void asc_store_dev(T* p, T v) { std::atomic_ref<T>(*p).store(v); }

namespace deep_gemm::clock_align {
static std::atomic<int64_t> tick{1000000};
static thread_local int64_t bias;
uint64_t read_cycle() { return ++tick + bias; }
uint64_t poll(uint64_t* field, uint64_t previous, uint64_t) {
    auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    do {
        const auto value = asc_load_dev(field);
        if (value > previous) return value;
        std::this_thread::yield();
    } while (std::chrono::steady_clock::now() < limit);
    return 0;
}
}  // namespace deep_gemm::clock_align
#include "combine_clock.asc"

void replay(uint32_t world) {
    std::vector<ca::Mailbox> boxes(world * world);
    std::vector<uint64_t> bases(world);
    std::vector<std::array<int64_t, ca::kSamples * ca::kSampleWords>> samples(world);
    std::vector<std::thread> workers;
    const auto bias = [](int64_t rank) { return (rank % 2 ? -1 : 1) * rank * 100; };
    for (uint32_t k = 0; k < world; ++k)
        bases[k] = reinterpret_cast<uintptr_t>(boxes.data() + k * world);
    for (uint32_t k = 0; k < world; ++k) {
        workers.emplace_back([&, k] {
            ca::bias = bias(k);
            pooled_clock_sample(bases.data(), samples[k].data(), k, world);
        });
    }
    for (auto& worker : workers) worker.join();
    for (uint32_t k = 0; k < world; ++k) {
        pooled_combine_clock::Samples rows{};
        for (uint32_t r = 0; r < ca::kSamples; ++r)
            for (uint32_t w = 0; w < ca::kSampleWords; ++w)
                rows[r][w] = samples[k][r * ca::kSampleWords + w];
        const auto model = pooled_combine_clock::estimate(rows);
        assert(model.valid && std::abs(model.offset + bias(k)) <= model.error);
    }
}

int main() {
    replay(2);
    replay(16);
    const int64_t deadline = ca::tick + 100;
    int64_t times[2]{};
    pooled_clock_release(deadline, times);
    assert(pooled_combine_clock::on_time(times[0], times[1], deadline));
    pooled_clock_release(deadline, times);
    assert(!pooled_combine_clock::on_time(times[0], times[1], deadline));
    std::puts("PASS logical clock exchange (2/16 ranks), offset bounds, release and missed deadline");
}
