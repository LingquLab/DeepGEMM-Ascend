#include <deep_gemm/ep64_dispatch/sentinel_preload.hpp>

#include <cassert>
#include <cstdint>

using deep_gemm::ep64_dispatch::SentinelPreloadStages;
using Preload = SentinelPreloadStages;

static void test_partial_token_does_not_block_ready_token() {
    Preload preload;
    constexpr uint32_t valid = 0b111;
    const uint32_t t0 = preload.acquire(0, valid, 0b001);
    assert(t0 != Preload::invalid);
    preload.stages[t0].issued = 0b001;
    assert(preload.acquire(64, valid, 0b010) == Preload::invalid);
    // The third owned token can reduce while both earlier tokens are incomplete.
    const uint32_t t2 = preload.acquire(128, valid, valid);
    assert(t2 != Preload::invalid && t2 != t0);
    assert(preload.acquire(192, valid, valid) == Preload::invalid);
    preload.release(t2);
    assert(preload.find(128) == Preload::invalid);
    assert(preload.acquire(64, valid, valid) == t2);
    preload.release(t2);
    assert(preload.acquire(0, valid, 0b011) == t0);
    assert(preload.stages[t0].issued == 0b001);
    preload.release(t0);
    const uint32_t t3 = preload.acquire(192, valid, 0b100);
    assert(t3 != Preload::invalid && preload.stages[t3].issued == 0);
}

static void test_shared_input_and_invalid_routes() {
    Preload preload;
    constexpr uint32_t valid = 0b10101;  // Route slots 0, 2 and Shared slot 4.
    assert(preload.acquire(0, valid, 0b01010) == Preload::invalid);
    const uint32_t stage = preload.acquire(0, valid, 0b00101);
    assert(stage != Preload::invalid);
    // Routed inputs are ready, but Shared is not. Do not reserve another stage
    // for a token that is also waiting for Shared.
    assert(preload.acquire(64, valid, 0b00101) == Preload::invalid);
    assert(preload.acquire(64, valid, 0b10101) != Preload::invalid);
    assert(Preload::input_row(valid, 0) == 0);
    assert(Preload::input_row(valid, 2) == 1);
    assert(Preload::input_row(valid, 4) == 2);
    assert(Preload::input_row(valid, 5) == 3);
}

static void test_arrival_order_does_not_change_accumulation_order() {
    constexpr uint32_t valid = 0b101101;
    constexpr uint32_t arrival[] = {5, 2, 0, 3};
    constexpr float values[] = {1.0e20f, 0, -1.0e20f, 3, 0, 7};
    float rows[4]{};
    uint32_t loaded = 0;
    for (uint32_t slot : arrival) {
        assert((loaded & (1u << slot)) == 0);
        rows[Preload::input_row(valid, slot)] = values[slot];
        loaded |= 1u << slot;
    }
    assert(loaded == valid);
    float sum = 0;
    for (float value : rows) sum += value;
    assert(sum == 10.0f);  // Arrival-order accumulation would produce 3.0f.
}

static void test_empty_routes_and_stage_rotation() {
    Preload preload;
    for (uint32_t token = 0; token < 100; ++token) {
        const uint32_t stage = preload.acquire(token, 0, 0);
        assert(stage == token % Preload::count);
        assert(preload.stages[stage].issued == 0);
        preload.release(stage);
    }
    const uint32_t shared_only = preload.acquire(0, 0b1000000, 0);
    assert(shared_only == Preload::invalid);
    assert(preload.acquire(0, 0b1000000, 0b1000000) != Preload::invalid);
}

int main() {
    test_partial_token_does_not_block_ready_token();
    test_shared_input_and_invalid_routes();
    test_arrival_order_does_not_change_accumulation_order();
    test_empty_routes_and_stage_rotation();
}
