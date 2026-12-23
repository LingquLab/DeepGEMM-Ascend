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
    CommChannelDesc desc[3]{};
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

    // Two URMA peers alias this worker's queue. A third peer uses MTE.
    struct Channels {
        CommChannelDesc* entries;
        const CommChannelDesc* get(uint32_t peer, bool abort) const {
            assert(!abort && peer < 3u);
            return entries + peer;
        }
    } routes{desc};
    RunConfig run{};
    run.shape.rank = 3;
    run.shape.num_ranks = 4;
    run.regions.z.bytes = run.regions.return_buf.bytes = 10240;
    for (uint32_t i = 0; i < 3; ++i) {
        desc[i].peer_rank = i;
        desc[i].backend = static_cast<uint32_t>(i == 2 ? CommBackend::kMte : CommBackend::kTileXrUrma);
        desc[i].remote_reg_base = 0x40000000ull * (i + 1u);
        desc[i].local_reg_bytes = desc[i].local_src_bytes = 10240;
        desc[i].remote_reg_bytes = desc[i].remote_active_bytes = 10240;
    }
    const combine::PeerTable layout{2, 4};
    combine::CachedPeer table[8]{};
    auto* row = table + layout.offset(1);
    std::memset(row, 0xab, layout.row_bytes());
    combine::Queue setup{0};
    uint32_t binding;
    assert(setup.build_peers(run, routes, row, &binding) && binding == 1u && !setup.issued);
    const combine::CachedPeer zero{};
    assert(!std::memcmp(row + 3, &zero, sizeof(zero)) && !std::memcmp(table, &zero, sizeof(zero)));
    assert(row[2].return_base == desc[2].remote_reg_base && !row[2].local_token);
    assert(std::memcmp(row[0].header, row[1].header, sizeof(row[0].header)));
    for (unsigned mode : {0u, 1u, 2u}) {
        for (uint32_t start : {0u, static_cast<uint32_t>(sq[0].depth - 7u), UINT32_MAX - 8u}) {
            head = tail = start;
            bell = count = 0;
            std::memset(ring, 0xff, sizeof(ring));
            combine::Queue q{0};
            q.scratch = scratch;
            combine::CachedPeer peers[4]{};
            cq_tail = start + 7u;
            if (mode == 1u) assert(q.build_peers(run, routes, peers));
            if (mode == 2u) {
                assert(q.load_peers(routes, peers, row, layout.row_bytes(), binding));
                assert(!std::memcmp(peers, row, sizeof(peers)));
                assert(q.cq_tail == cq_tail && q.head == start && q.tail == start);
            }
            uint64_t seq = 0;
            for (uint32_t i = 0; i < rows; ++i) {
                const uint64_t src = 0xabc000000ULL + i * 10240ULL;
                const uint64_t dst = 0x9ffffffe0ULL + i * 10240ULL;
                assert(mode ? q.write_cached(peers + i % 2, src, dst, 10240, seq)
                              : q.write(desc[i % 2], src, dst, 10240, seq));
                assert(seq == i + 1);
                if (i + 1u < batch) assert(count == 0 && q.staged == i + 1);
                if (i + 1u == batch) assert(bell == start + batch && count == cq_tail + 1u && q.staged == 0);
            }
            q.flush();
            q.flush();
            assert(count == cq_tail + 2u && bell == start + rows && head == bell && !q.staged && !q.drained());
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
    combine::CachedPeer cache[4]{};
    combine::Queue busy{0};
    assert(head != tail && !busy.load_peers(routes, cache, row, layout.row_bytes(), binding));
    head = tail = 0;
    combine::Queue bad_mapping{0};
    --desc[1].local_src_bytes;
    assert(!bad_mapping.build_peers(run, routes, cache, &binding));
    ++desc[1].local_src_bytes;
    for (auto& item : desc) item.backend = static_cast<uint32_t>(CommBackend::kMte);
    combine::Queue local{0};
    assert(local.build_peers(run, routes, row, &binding) && binding == kNone);
    assert(local.load_peers(routes, cache, row, layout.row_bytes(), binding) && !local.sq);
    desc[0].backend = desc[1].backend = static_cast<uint32_t>(CommBackend::kTileXrUrma);
    // On SQ backpressure the pending prefix must flush without accepting the next write.
    // Start just before counter wrap and use 4-byte Ready payloads.
    {
        head = tail = UINT32_MAX;
        count = cq_tail = 0;
        combine::Queue q{0};
        q.scratch = scratch;
        assert(q.bind(desc[0]));
        q.tail = q.head - (TILEXR_UDMA_SQ_BB_COUNT - 3u);
        uint64_t seq = 0;
        auto post = [&] { return q.write(desc[0], 0x11220000u, 0x33440000u, 4u, seq); };
        assert(post() && q.staged == 1u);
        assert(post() && q.staged == 2u && count == 0 && seq == 2u);
        assert(!post() && !q.staged && seq == 2u && q.head == head && head == 1u && count == 1);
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
        assert(post() && q.staged == 1u && seq == 3u);
        q.flush();
        assert(!post() && seq == 3u && count == 2);
    }
    head = tail = 0;
    // Verify flush_external() matches TileXR WRITE bytes across SQ and counter wrap.
    {
        for (uint32_t start : {0u, static_cast<uint32_t>(sq[0].depth - 5u), UINT32_MAX - 6u}) {
            head = tail = start;
            bell = count = cq_tail = 0;
            std::memset(ring, 0xff, sizeof(ring));
            combine::Queue q{0};
            q.scratch = scratch;
            combine::CachedPeer peers[4]{};
            assert(q.build_peers(run, routes, peers));
            alignas(64) uint8_t ext[10 * 64]{};
            constexpr uint32_t n = 10u;
            assert(q.can_reserve_batch(n, 1u));
            for (uint32_t i = 0; i < n; ++i) {
                const uint64_t src = 0xdef000000ULL + i * 10240ULL;
                const uint64_t dst = 0x8ffffffe0ULL + i * 10240ULL;
                const uint32_t seq_head = start + i;
                const auto* peer = peers + (i % 2);
                auto* w = reinterpret_cast<uint64_t*>(ext + i * 64u);
                const uint64_t owner = static_cast<uint64_t>((seq_head & sq[0].depth) == 0u) << 31u;
                w[0] = (peer->header[0] & ~0x8000ffffull) | owner | (seq_head & (sq[0].depth - 1u));
                w[1] = peer->header[1]; w[2] = peer->header[2];
                w[3] = peer->header[3]; w[4] = peer->header[4];
                w[5] = dst;
                w[6] = (uint64_t{peer->local_token} << 32u) | 10240u;
                w[7] = src;
            }
            q.flush_external(ext, n);
            assert(bell == start + n && head == bell && q.committed == bell &&
                   q.issued == n && count == 1u && !q.staged);
            for (uint32_t i = 0; i < n; ++i) {
                alignas(64) uint8_t ref[64]{};
                const uint64_t src = 0xdef000000ULL + i * 10240ULL;
                const uint64_t dst = 0x8ffffffe0ULL + i * 10240ULL;
                UDMAFillSqeCtx<UDMAOpcode::WRITE>(reinterpret_cast<UDMASqeCtx*>(ref),
                    reinterpret_cast<uint8_t*>(dst), mem + i % 2, start + i,
                    (i + 1u == n) ? TILEXR_UDMA_SQE_FLAG_ORDERED_COMPLETION : 0u);
                UDMAFillSgeCtx(reinterpret_cast<UDMASgeCtx*>(ref + sizeof(UDMASqeCtx)), 10240,
                               reinterpret_cast<uint8_t*>(src), 500);
                assert(!std::memcmp(ref, ring[(start + i) % sq[0].depth], sizeof(ref)));
            }
        }
    }
    head = tail = 0;
    // Verify unsignaled intermediate flush_external() followed by signaled flush_external()
    // or flush_checkpoint_nop() retires all prior WQEs in one CQE across SQ/counter wrap.
    {
        alignas(64) static UDMACqeCtx cqe_ring[TILEXR_UDMA_CQ_DEPTH];
        for (uint32_t i = 0; i < 2; ++i) cq[i].bufAddr = addr(cqe_ring);
        for (uint32_t start : {0u, static_cast<uint32_t>(sq[0].depth - 5u), UINT32_MAX - 6u}) {
            head = tail = start;
            bell = count = cq_tail = 0;
            std::memset(ring, 0xff, sizeof(ring));
            std::memset(cqe_ring, 0, sizeof(cqe_ring));
            combine::Queue q{0};
            q.scratch = scratch;
            combine::CachedPeer peers[4]{};
            assert(q.build_peers(run, routes, peers));
            auto fill_ext = [&](uint8_t* ext, uint32_t base_head, uint32_t n) {
                for (uint32_t i = 0; i < n; ++i) {
                    const uint64_t src = 0xdef000000ULL + i * 10240ULL;
                    const uint64_t dst = 0x8ffffffe0ULL + i * 10240ULL;
                    const uint32_t seq_head = base_head + i;
                    const auto* peer = peers + (i % 2);
                    auto* w = reinterpret_cast<uint64_t*>(ext + i * 64u);
                    const uint64_t owner = static_cast<uint64_t>((seq_head & sq[0].depth) == 0u) << 31u;
                    w[0] = (peer->header[0] & ~0x8000ffffull) | owner | (seq_head & (sq[0].depth - 1u));
                    w[1] = peer->header[1]; w[2] = peer->header[2];
                    w[3] = peer->header[3]; w[4] = peer->header[4];
                    w[5] = dst;
                    w[6] = (uint64_t{peer->local_token} << 32u) | 10240u;
                    w[7] = src;
                }
            };
            alignas(64) uint8_t ext[10 * 64]{};
            constexpr uint32_t n = 10u;
            fill_ext(ext, start, n);
            q.flush_external(ext, n, /*pre_flagged=*/false, /*signaled=*/false);
            assert(bell == start + n && head == bell && q.committed == bell &&
                   q.issued == n && count == 0u && q.has_unsignaled() && !q.can_poll());
            // Batch 0 last WQE must NOT carry ORDERED_COMPLETION.
            const auto* b0_last = reinterpret_cast<const UDMASqeCtx*>(ring[(start + n - 1u) % sq[0].depth]);
            assert(b0_last->flag == 0u);
            // Batch 1 signaled retires both batches in 1 CQE.
            fill_ext(ext, start + n, n);
            q.flush_external(ext, n, /*pre_flagged=*/false, /*signaled=*/true);
            assert(bell == start + 2u * n && count == 1u && !q.has_unsignaled() && q.can_poll());
            const auto* b1_last = reinterpret_cast<const UDMASqeCtx*>(ring[(start + 2u * n - 1u) % sq[0].depth]);
            assert(b1_last->flag == TILEXR_UDMA_SQE_FLAG_ORDERED_COMPLETION);
            cqe_ring[0].owner = 1u;
            cqe_ring[0].status = 0u;
            cqe_ring[0].substatus = 0u;
            cqe_ring[0].entryIdx = (start + 2u * n - 1u) % sq[0].depth;
            assert(q.poll_one() && q.drained() && q.retired == 2u * n && q.tail == start + 2u * n);
            // Unsignaled batch followed by checkpoint NOP WQE (all-MTE tail / abort fallback).
            fill_ext(ext, start + 2u * n, n);
            q.flush_external(ext, n, /*pre_flagged=*/false, /*signaled=*/false);
            assert(q.has_unsignaled() && !q.can_poll() && count == 1u);
            assert(q.flush_checkpoint_nop() && !q.has_unsignaled() && q.can_poll() && count == 2u);
            const uint32_t nop_head = start + 3u * n;
            const auto* nop = reinterpret_cast<const UDMASqeCtx*>(ring[nop_head % sq[0].depth]);
            assert(nop->opcode == 0x11u &&
                   nop->flag == (TILEXR_UDMA_SQE_FLAG_COMPLETION | 0x0Du) &&
                   nop->sqeBbIdx == (nop_head % sq[0].depth) &&
                   nop->owner == (((nop_head / sq[0].depth) & 1u) == 0u ? 1u : 0u));
            cqe_ring[1].owner = 1u;
            cqe_ring[1].status = 0u;
            cqe_ring[1].substatus = 0u;
            cqe_ring[1].entryIdx = nop_head % sq[0].depth;
            assert(q.poll_one() && q.drained() && q.issued == 3u * n + 1u && q.retired == 3u * n + 1u);
        }
        for (uint32_t i = 0; i < 2; ++i) cq[i].bufAddr = addr(ring);
    }
    head = tail = 0;
    combine::Queue invalid{0};
    combine::CachedPeer peer{};
    mem[1].eidAddr = 0;
    assert(invalid.cache_header(desc[0], &peer));
    assert(!invalid.cache_header(desc[1], &peer) && invalid.error && !invalid.issued);
    std::puts("PASS TileXR raw/V8/I5 WRITE/Ready bytes, SQ/CQ reservation limits, peer switch, invalid EID, full and tail batches, SQ and counter wrap");
}
