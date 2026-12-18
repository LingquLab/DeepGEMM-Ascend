// Execute every lane of the device builder against host buffers. No NPU required.
#include <cassert>
#include <cstdint>
#include <vector>

#define __ubuf__
#define __simt_vf__
#define __launch_bounds__(n)
static struct { uint32_t x; } threadIdx;
static uint32_t asc_ldcg(uint32_t* ptr) { return *ptr; }
static void asc_threadfence() {}
#include <deep_gemm/ep64_dispatch/dispatch_wqe.hpp>

namespace d = deep_gemm::ep64_dispatch;
static constexpr struct {
    d::layout::Config config;
} ws{{32, 192, 1, 1024, 6, 5120, 2304}};

int main() {
    constexpr uint64_t x = 0x100000000ULL, sf = 0x200000000ULL, key = 0x123400000000ULL;
    constexpr uint32_t depth = 64, head = 63;
    constexpr uint32_t pitch = ws.config.num_src_slots_per_expert;
    std::vector<uint32_t> routes(pitch * 5);
    for (uint32_t i = 0; i < routes.size(); ++i) routes[i] = (i * 17 % 1024) * 6 + 5;
    d::TileXRPeerCacheEntry cache[3]{};
    for (uint32_t p : {1u, 2u})
        cache[p] = {1ull << 40, 55, {77, 99}, 88, x * (p + 2), 1ull << 30, 0, 0};
    // Odd expert boundary, odd tail, nonzero source offset, empty first expert,
    // then a data-only fragment. More than 16 jobs exercises a second VF loop.
    d::DispatchRange ranges[]{
        {1024, 4096, x+8, 1, 0, 3, 0, 5, 0, 0, 4, 1, 0x2e},
        {2048, 8192, x+16, 2, 2, 32, 16, 16, 7, 4, 13, 1, 0x2e},
        {3072, 12288, x+24, 1, 3, 0, 0, 1, 24, 13, 15, 1, 0x2e},
        {4096, 0, 0, 2, 2, 32, 0, 10, 27, 15, 20, 0, 0}};
    std::vector<uint64_t> wqe(37 * 8 + 1, ~0ULL);
    for (threadIdx.x = 0; threadIdx.x < 256; ++threadIdx.x)
        d::vf_build_fast_wqes<ws>(ranges, cache, wqe.data(), routes.data(), x, sf, 20, head, depth, key);
    uint32_t bb = 0;
    for (auto r : ranges) {
        assert(bb == r.bb_begin);
        auto header = [&](unsigned count, uint64_t addr, uint64_t flags) {
            const auto* w = &wqe[bb * 8];
            const uint32_t h = head + bb;
            assert(w[0] == ((1ull << 40) | (h % depth) | (flags << 16) | (uint64_t{1 - h / depth} << 31)));
            assert(w[1] == 55 + ((count - 1) << 24));
            assert(w[2] == 77 && w[3] == 99 && w[4] == 88 && w[5] == cache[r.peer].remote_base + addr);
            bb += count == 1 ? 1 : 2;
            return w;
        };
        for (unsigned j = 0; j < r.rows; j += 2) {
            unsigned n = j + 1 < r.rows ? 2 : 1;
            const auto* w = header(2*n, r.inbox + j*5280, 0);
            for (unsigned k = 0; k < n; ++k) {
                unsigned slot = r.row_begin + j + k;
                unsigned idx = r.first_expert*pitch + slot;
                if (slot >= r.first_rows) idx += pitch - r.first_rows;
                uint64_t token = routes.at(idx)/6;
                assert(w[6+4*k] == (key | 5120) && w[7+4*k] == x + token*5120);
                assert(w[8+4*k] == (key | 160) && w[9+4*k] == sf + token*160);
            }
            for (unsigned k = 6 + 4*n; k < 16; ++k) assert(w[k] == 0);
        }
        if (r.ready) {
            const auto* w = header(1, r.ready_dst, 0x2e);
            assert(w[6] == (key | 8) && w[7] == r.epoch_addr);
        }
    }
    assert(bb == 37 && wqe.back() == ~0ULL);
    std::vector<uint32_t> data(1024 * 1280), scales(1024 * 40), packed(1321, ~0u);
    for (uint32_t i = 0; i < data.size(); ++i) data[i] = i;
    for (uint32_t i = 0; i < scales.size(); ++i) scales[i] = i + 99;
    for (uint32_t slot : {0u, 2u, 3u, 4u}) {
        for (threadIdx.x = 0; threadIdx.x < 256; ++threadIdx.x)
            d::vf_pack_intra_row<ws>(packed.data(), routes.data(), 0, slot, 3, data.data(), scales.data());
        const auto token = routes[slot < 3 ? slot : pitch + slot - 3] / 6;
        for (unsigned j = 0; j < 1280; ++j) assert(packed[j] == data[token * 1280 + j]);
        for (unsigned j = 0; j < 40; ++j) assert(packed[1280 + j] == scales[token * 40 + j]);
        assert(packed.back() == ~0u);
    }
}
