/*
 * 功能：在 CPU 上检查 Combine lane、通道表偏移、TileXR QP slot 和行分配规则。
 * 调用关系：直接包含 Host 拓扑谓词与 Device 共用布局头，通过 main 中的断言验证索引。
 */

#include <deep_gemm/comm/combine_qp_layout.hpp>
#include "../csrc/backends/tilexr_topology.hpp"

#include <array>
#include <cassert>
#include <numeric>

using namespace deep_gemm;
using namespace deep_gemm::urma;

static void test_lanes_and_tables() {
    for (const uint32_t world : {8u, 16u, 32u, 64u}) {
        const uint32_t lanes = combine_num_lanes(world);
        assert(lanes == (world == 32 || world == 64 ? 2u : 1u));
        for (uint32_t rank = 0; rank < world; ++rank) {
            uint32_t two_port = 0;
            for (uint32_t core = 0; core < kNumAICores; ++core) {
                const uint32_t lane = combine_lane(core, rank, world);
                assert(lane < lanes);
                two_port += lane == 1;
                const uint32_t base = combine_lane_table_offset(lane, kNumAICores, world);
                assert(base == lane * (32 + world));
                assert(base + core < base + 32);
                for (uint32_t peer = 0; peer < world; ++peer) {
                    const uint32_t peer_slot = base + kNumAICores + peer;
                    assert(peer_slot >= base + 32);
                    assert(peer_slot < (lane + 1) * (32 + world));
                }
            }
            assert(two_port == (lanes == 2 ? 8u : 0u));
        }
        if (lanes == 2)
            for (uint32_t core = 0; core < kNumAICores; ++core)
                for (uint32_t host = 0; host < world / 8; ++host) {
                    uint32_t two_port = 0;
                    for (uint32_t rank = host * 8; rank < host * 8 + 8; ++rank)
                        two_port += combine_lane(core, rank, world) == 1;
                    assert(two_port == 2);
                }
    }
}

static void test_tilexr_owner_qp_permutation() {
    for (uint32_t world : {16u, 32u, 64u})
        for (uint32_t mode : {0u, 6u, 8u})
            for (uint32_t rank = 0; rank < world; ++rank) {
                std::array<bool, 32> used{};
                uint32_t two_port = 0;
                for (uint32_t core = 0; core < 32; ++core) {
                    const auto slot = tilexr_combine_qp_slot(core, rank, world, mode);
                    assert(slot < 32 && !used[slot]);
                    used[slot] = true;
                    const bool mixed = combine_num_lanes(world, mode) == 2;
                    assert((mixed && slot >= 24) == (combine_lane(core, rank, world, mode) == 1));
                    two_port += mixed && slot >= 24;
                }
                assert(two_port == (combine_num_lanes(world, mode) == 2 ? 8u : 0u));
            }
}

// The two previously analysed balanced cases retain the same row ownership.
static void test_balanced_rows(uint32_t world, uint32_t tokens, uint32_t mode = 0) {
    const uint32_t source_rows = tokens * 6 / 384;
    const uint32_t expert_rows = source_rows * world;
    uint32_t stride = (expert_rows + world - 1) / world;
    while (std::gcd(stride, expert_rows) != 1)
        ++stride;
    for (uint32_t rank = 0; rank < world; ++rank) {
        std::array<std::array<uint32_t, 2>, 64> sent{};
        for (uint32_t begin = 0; begin < expert_rows; begin += 256) {
            std::array<uint32_t, 256> deliveries{};
            for (uint32_t core = 0; core < kNumAICores; ++core)
                for (uint32_t row = core; row < 256; row += kNumAICores) {
                    ++deliveries[row];
                    const uint32_t peer = ((begin + row) * stride % expert_rows) / source_rows;
                    if (peer / 8 != rank / 8)
                        ++sent[peer][combine_lane(core, rank, world, mode)];
                }
            for (const auto count : deliveries)
                assert(count == 1);
        }
        for (uint32_t peer = 0; peer < world; ++peer)
            if (peer / 8 == rank / 8) {
                assert(sent[peer][0] == 0 && sent[peer][1] == 0);
            } else {
                const auto two_port_rows = mode == 6 ? 0 : source_rows / 4;
                assert(sent[peer][1] == two_port_rows);
                assert(sent[peer][0] == source_rows - two_port_rows);
            }
    }
}

static void test_tilexr_world_support() {
    for (uint32_t bit = 0; bit < 64; ++bit) {
        assert(tilexr_world_is_power_of_two(uint64_t{1} << bit));
    }
    for (uint64_t world : {0u, 3u, 7u, 24u, 48u, 192u, 257u})
        assert(!tilexr_world_is_power_of_two(world));
    assert(!tilexr_world_is_power_of_two((uint64_t{1} << 32) | 32));
}

int main() {
    test_tilexr_world_support();
    test_lanes_and_tables();
    test_tilexr_owner_qp_permutation();
    for (uint32_t world: {8u, 16u, 32u, 64u}) {
        assert(combine_num_lanes(world, 6) == 1);
        assert(combine_num_lanes(world, 8) == 2);
        for (uint32_t rank = 0; rank < world; ++rank) {
            uint32_t two_port = 0;
            for (uint32_t core = 0; core < kNumAICores; ++core) {
                assert(combine_lane(core, rank, world, 6) == 0);
                two_port += combine_lane(core, rank, world, 8);
            }
            assert(two_port == 8);
        }
    }
    test_balanced_rows(16, 1024, 6);
    test_balanced_rows(16, 1024, 8);
    test_balanced_rows(32, 1024);
    test_balanced_rows(32, 1024, 6);
    test_balanced_rows(32, 1024, 8);
    test_balanced_rows(64, 256);
}
