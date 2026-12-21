// Copyright (c) 2026, DeepGEMM Ascend contributors.
// Cross-check the actual Queue implementation against TileXR's WRITE encoder.
#include <deep_gemm/megamoe_pooled/combine/transport.hpp>
#include <cassert>
#include <cstdio>
#include <cstring>

using namespace deep_gemm::megamoe_pooled;
using namespace TileXR;

template<class T>
static uint64_t addr(T* p) { return reinterpret_cast<uint64_t>(p); }

int main() {
    alignas(64) static uint8_t ring[TILEXR_UDMA_SQ_BB_COUNT][64];
    alignas(64) uint8_t scratch[combine::Queue::kBatch * 64]{};
    constexpr uint32_t batch = combine::Queue::kBatch;
    constexpr uint32_t rows = batch + 3u;
    uint32_t head = 0, tail = 0, bell = 0, count = 0, cq_tail = 0;
    UDMAWQCtx sq[2]{};
    UDMACQCtx cq[2]{};
    UDMAMemInfo mem[2]{};
    uint64_t eid[2][2]{{1, 2}, {998, 3456}};
    UDMAInfo info{};
    info.qpNum = 1;
    info.sqPtr = addr(sq);
    info.scqPtr = addr(cq);
    info.memPtr = addr(mem);
    deep_gemm::tilexr::TileXRChannel channels[2]{};
    CommChannelDesc desc[2]{};
    for (uint32_t i = 0; i < 2; ++i) {
        sq[i].bufAddr = addr(ring);
        sq[i].headAddr = addr(&head);
        sq[i].tailAddr = addr(&tail);
        sq[i].dbAddr = addr(&bell);
        sq[i].wqeCntAddr = addr(&count);
        sq[i].depth = TILEXR_UDMA_SQ_BB_COUNT;
        sq[i].baseBkShift = 6;
        sq[i].localTokenId = 500;
        cq[i].bufAddr = addr(ring);
        cq[i].tailAddr = cq[i].dbAddr = addr(&cq_tail);
        cq[i].depth = TILEXR_UDMA_CQ_DEPTH;
        cq[i].baseBkShift = 6;
        mem[i].eidAddr = addr(eid[i]);
        mem[i].rmtTokenValue = 0x123abc + i;
        mem[i].tid = i + 4;
        mem[i].tpn = 0xfff123u + i;
        mem[i].tokenValueValid = 1;
        mem[i].targetHint = 123;
        mem[i].rmtJettyType = 2;
        channels[i].info = addr(&info);
        channels[i].peer = desc[i].peer_rank = i;
        desc[i].channel_handle = addr(&channels[i]);
        desc[i].queue_depth = sq[i].depth;
    }

    for (bool cached : {false, true}) {
        for (uint32_t start : {0u, static_cast<uint32_t>(sq[0].depth - 7u), UINT32_MAX - 8u}) {
            head = tail = start;
            bell = count = 0;
            std::memset(ring, 0xff, sizeof(ring));
            combine::Queue q{0};
            q.scratch = scratch;
            combine::CachedPeer peers[2];
            std::memset(peers, 0xab, sizeof(peers));
            if (cached) {
                for (unsigned i = 0; i < 2; ++i) assert(q.cache_header(desc[i], peers + i));
            }
            uint64_t seq = 0;
            for (uint32_t i = 0; i < rows; ++i) {
                const uint64_t src = 0xabc000000ULL + i * 10240ULL;
                const uint64_t dst = 0x9ffffffe0ULL + i * 10240ULL;
                assert(cached ? q.write_cached(peers + i % 2, src, dst, 10240, seq)
                              : q.write(desc[i % 2], src, dst, 10240, seq));
                assert(seq == i + 1);
                if (i + 1u < batch) assert(count == 0 && q.staged == i + 1);
                if (i + 1u == batch) assert(bell == start + batch && count == 1 && q.staged == 0);
            }
            q.flush();
            q.flush();
            assert(count == 2 && bell == start + rows && head == bell && !q.staged && !q.drained());
            for (uint32_t i = 0; i < rows; ++i) {
                alignas(64) uint8_t ref[64]{};
                const uint64_t src = 0xabc000000ULL + i * 10240ULL;
                const uint64_t dst = 0x9ffffffe0ULL + i * 10240ULL;
                UDMAFillSqeCtx<UDMAOpcode::WRITE>(reinterpret_cast<UDMASqeCtx*>(ref),
                    reinterpret_cast<uint8_t*>(dst), mem + i % 2, start + i,
                    (i + 1u == batch || i + 1u == rows) ? TILEXR_UDMA_SQE_FLAG_ORDERED_COMPLETION : 0u);
                UDMAFillSgeCtx(reinterpret_cast<UDMASgeCtx*>(ref + sizeof(UDMASqeCtx)), 10240,
                               reinterpret_cast<uint8_t*>(src), 500);
                assert(!std::memcmp(ref, ring[(start + i) % sq[0].depth], sizeof(ref)));
            }
        }
    }
    // A partial reservation must flush on its last available SQ slot.
    // Start just before counter wrap and use 4-byte Ready payloads.
    {
        head = tail = UINT32_MAX;
        count = cq_tail = 0;
        combine::Queue q{0};
        q.scratch = scratch;
        combine::CachedPeer cached{};
        assert(q.cache_header(desc[0], &cached));
        q.tail = q.head - (TILEXR_UDMA_SQ_BB_COUNT - 3u);
        uint64_t seq = 0;
        auto post = [&] { return q.write_cached(&cached, 0x11220000u, 0x33440000u, 4u, seq); };
        assert(post() && q.batch_limit == 2u && q.staged == 1u);
        assert(post() && !q.staged && count == 1 && head == 1u && seq == 2u);
        assert(!post() && seq == 2u && q.head == head && count == 1);
        alignas(64) uint8_t ref[64]{};
        UDMAFillSqeCtx<UDMAOpcode::WRITE>(reinterpret_cast<UDMASqeCtx*>(ref),
            reinterpret_cast<uint8_t*>(0x33440000u), mem, 0, TILEXR_UDMA_SQE_FLAG_ORDERED_COMPLETION);
        UDMAFillSgeCtx(reinterpret_cast<UDMASgeCtx*>(ref + sizeof(UDMASqeCtx)), 4u,
                       reinterpret_cast<uint8_t*>(0x11220000u), 500);
        assert(!std::memcmp(ref, ring[0], sizeof(ref)));
        q.tail = q.head;
        q.cq_tail = q.posted_cq - (TILEXR_UDMA_CQ_DEPTH - 1u);
        assert(!post() && !q.staged && seq == 2u);
        ++q.cq_tail;
        assert(post() && q.batch_limit == batch);
        q.flush();
        assert(!post() && seq == 3u && count == 2);
    }
    head = tail = 0;
    combine::Queue invalid{0};
    combine::CachedPeer peer{};
    mem[1].eidAddr = 0;
    assert(invalid.cache_header(desc[0], &peer));
    assert(!invalid.cache_header(desc[1], &peer) && invalid.error && !invalid.issued);
    std::puts("PASS TileXR WRITE/Ready bytes, SQ/CQ reservation limits, peer switch, invalid EID, full and tail batches, SQ and counter wrap");
}
