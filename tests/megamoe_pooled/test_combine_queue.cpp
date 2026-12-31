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
    // Exercise the device peer classifier without any off-node peer (EP8)
    // and with one remote node (EP16). Rank 5 owns peer 0 on mesh worker 10.
    for (uint32_t world : {8u, 16u}) {
        auto mesh_run = run;
        mesh_run.flags = kFlagFusedDispatchCombine32 | kFlagCombineFullmesh7x1;
        mesh_run.shape.rank = 5u;
        mesh_run.shape.num_ranks = world;
        UDMAWQCtx mesh_sq[16]{};
        UDMACQCtx mesh_cq[16]{};
        UDMAMemInfo mesh_mem[16]{};
        auto mesh_info = info;
        mesh_info.sqPtr = addr(mesh_sq);
        mesh_info.scqPtr = addr(mesh_cq);
        mesh_info.memPtr = addr(mesh_mem);
        deep_gemm::tilexr::TileXRChannel handles[16]{};
        struct MeshChannels {
            CommChannelDesc entries[16]{};
            const CommChannelDesc* get(uint32_t k, bool abort) const {
                assert(!abort && k < 16u);
                return entries + k;
            }
        } peers;
        for (uint32_t peer = 0; peer < world; ++peer) {
            mesh_sq[peer] = sq[0];
            mesh_cq[peer] = cq[0];
            mesh_mem[peer] = mem[0];
            handles[peer].info = addr(&mesh_info);
            handles[peer].peer = peer;
            auto& c = peers.entries[peer];
            c = desc[0];
            c.peer_rank = peer;
            c.owner_worker_id = 10u;
            c.domain_id = peer == 0u ? 1000u : 0u;
            c.channel_handle = addr(&handles[peer]);
        }
        combine::Queue data{0}, mesh{0};
        combine::CachedPeer cache[16]{};
        uint32_t mesh_peer = kNone;
        assert(data.build_peers(mesh_run, peers, cache, nullptr, &mesh, &mesh_peer));
        assert(mesh_peer == 0u && mesh.domain == 1000u && data.domain == 0u);
        for (uint32_t peer = 0; peer < world; ++peer) {
            if (peer == mesh_run.shape.rank) continue;
            assert(cache[peer].backend == (peer == 0u ? combine::kMeshBackendTag :
                peer < 8u ? combine::kMeshSkipTag : static_cast<uint32_t>(CommBackend::kTileXrUrma)));
        }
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
        // Batch 1/3 (O2+O3): stage_external_mte3 + ring_staged_pair across two
        // independent QPs with SQ wraparound and unsignaled RO + fencing NOP CQE.
        {
            uint32_t head_b = 0, tail_b = 0, bell_b = 0, count_b = 0;
            uint32_t cq_tail_b = 0, cq_bell_b = 0;
            alignas(64) uint8_t ring_b[TILEXR_UDMA_SQ_BB_COUNT][64]{};
            alignas(64) UDMACqeCtx cqe_b[TILEXR_UDMA_CQ_DEPTH]{};
            UDMAWQCtx sq_b[4]{};
            UDMACQCtx cq_b[4]{};
            for (auto& q : sq_b) {
                q.bufAddr = reinterpret_cast<uint64_t>(ring_b);
                q.headAddr = reinterpret_cast<uint64_t>(&head_b);
                q.tailAddr = reinterpret_cast<uint64_t>(&tail_b);
                q.dbAddr = reinterpret_cast<uint64_t>(&bell_b);
                q.wqeCntAddr = reinterpret_cast<uint64_t>(&count_b);
                q.depth = TILEXR_UDMA_SQ_BB_COUNT;
                q.baseBkShift = 6;
                q.localTokenId = 600;
            }
            for (auto& q : cq_b) {
                q.bufAddr = reinterpret_cast<uint64_t>(cqe_b);
                q.tailAddr = reinterpret_cast<uint64_t>(&cq_tail_b);
                q.dbAddr = reinterpret_cast<uint64_t>(&cq_bell_b);
                q.depth = TILEXR_UDMA_CQ_DEPTH;
                q.baseBkShift = 6;
            }
            UDMAInfo info_b{};
            info_b.qpNum = 1;
            info_b.sqPtr = reinterpret_cast<uint64_t>(sq_b);
            info_b.scqPtr = reinterpret_cast<uint64_t>(cq_b);
            info_b.memPtr = reinterpret_cast<uint64_t>(mem);
            deep_gemm::tilexr::TileXRChannel ch_b{};
            ch_b.peer = 1;
            ch_b.info = addr(&info_b);
            CommChannelDesc desc_b = desc[1];
            desc_b.channel_handle = addr(&ch_b);
            desc_b.domain_id = 1007;
            const uint32_t start_a = TILEXR_UDMA_SQ_BB_COUNT - 3u;
            const uint32_t start_b = TILEXR_UDMA_SQ_BB_COUNT - 2u;
            head = tail = start_a; bell = count = 0; cq_tail = 0;
            head_b = tail_b = start_b; bell_b = count_b = 0; cq_tail_b = 0;
            std::memset(ring, 0, sizeof(ring));
            std::memset(ring_b, 0, sizeof(ring_b));
            combine::Queue qa{0}, qb{0};
            qa.scratch = scratch;
            qb.scratch = scratch;
            combine::CachedPeer pa{}, pb{};
            assert(qa.cache_header(desc[0], &pa) && qb.cache_header(desc_b, &pb));
            alignas(64) uint8_t ext_a[5 * 64]{}, ext_b[4 * 64]{};
            for (uint32_t i = 0; i < 5u; ++i) ext_a[i * 64u] = static_cast<uint8_t>(0xa0u + i);
            for (uint32_t i = 0; i < 4u; ++i) ext_b[i * 64u] = static_cast<uint8_t>(0xb0u + i);
            qa.stage_external_mte3(ext_a, 5u, true);
            qb.stage_external_mte3(ext_b, 4u, true);
            combine::Queue::ring_staged_pair(qa, 5u, false, qb, 4u, false);
            assert(bell == start_a + 5u && head == bell && qa.committed == bell && count == 0u && qa.has_unsignaled());
            assert(bell_b == start_b + 4u && head_b == bell_b && qb.committed == bell_b && count_b == 0u && qb.has_unsignaled());
            for (uint32_t i = 0; i < 5u; ++i)
                assert(ring[(start_a + i) & (TILEXR_UDMA_SQ_BB_COUNT - 1u)][0] == static_cast<uint8_t>(0xa0u + i));
            for (uint32_t i = 0; i < 4u; ++i)
                assert(ring_b[(start_b + i) & (TILEXR_UDMA_SQ_BB_COUNT - 1u)][0] == static_cast<uint8_t>(0xb0u + i));
            assert(qa.stage_cqe_nop_mte3() && qb.stage_cqe_nop_mte3());
            combine::Queue::ring_staged_pair(qa, 1u, true, qb, 1u, true);
            assert(bell == start_a + 6u && count == 1u && !qa.has_unsignaled());
            assert(bell_b == start_b + 5u && count_b == 1u && !qb.has_unsignaled());
        }
    }
    head = tail = 0;
    combine::Queue invalid{0};
    combine::CachedPeer peer{};
    mem[1].eidAddr = 0;
    assert(invalid.cache_header(desc[0], &peer));
    assert(!invalid.cache_header(desc[1], &peer) && invalid.error && !invalid.issued);
    std::puts("PASS TileXR raw/V8/I5 WRITE/Ready/DualRing/NopCqe bytes, SQ/CQ reservation limits, peer switch, invalid EID, full and tail batches, SQ and counter wrap");
}
