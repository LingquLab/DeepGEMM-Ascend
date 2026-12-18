#include <deep_gemm/ep64_dispatch/layout.hpp>
#include <deep_gemm/comm/combine_qp_layout.hpp>
#include <algorithm>
#include <cassert>
#include <vector>

namespace l = deep_gemm::ep64_dispatch::layout;

static void check_workspace(uint32_t ranks, uint32_t experts) {
    uint64_t ready_base = 0;
    for (uint32_t capacity : {1u, 16u, 32u, 512u, 4096u, 8192u}) {
        const l::Config config{ranks, experts, 1, capacity, 6, 5120, 2304};
        const l::Workspace w{config, 0, true, true, 2, true, false, false, false, true,
                             true, true, true, true, true, true, true};
        const uint64_t packets = ranks * w.dispatch_packets_per_source;
        if (ready_base == 0) ready_base = w.dispatch_chunk_ready.offset;
        assert(ready_base == w.dispatch_chunk_ready.offset);
        assert(ready_base + packets * deep_gemm::kL2SectorBytes <= w.dispatch_expert_descriptors.offset);
        assert(w.dispatch_expert_send.offset + packets * w.dispatch_sf_packet_bytes <= w.dispatch_expert_inbox.offset);
        assert(w.dispatch_expert_inbox.offset + packets * w.dispatch_packet_bytes <= w.num_aligned_bytes);
        assert(l::dispatch_zc_sf_offset(config.hidden) >= l::kDispatchChunkRows * config.hidden);
        assert(w.dispatch_packet_bytes == l::dispatch_zc_sf_offset(config.hidden) + w.dispatch_sf_packet_bytes);
        const uint32_t local = experts / ranks;
        const uint32_t rows = std::min(capacity, l::kNumFastSrcSlotsPerExpert);
        uint32_t remaining = rows * std::min(local, 6u);
        uint32_t used = 0;
        for (uint32_t i = 0; i < local; ++i) {
            const uint32_t count = std::min(rows, (remaining + local - i - 1) / (local - i));
            used += l::dispatch_chunk_count(count);
            remaining -= count;
        }
        assert(!remaining && used <= w.dispatch_packets_per_source);
    }
    // Shared target/draft views keep persistent double-buffered combine banks anchored outside scratch.
    const l::Workspace target{{ranks, experts, 1, 1024, 6, 5120, 2304}, 0, true, true, 2, true, false, false, false, true,
                              true, true, true, true, true, true, true};
    const l::Workspace draft{{ranks, experts / 3 ? experts / 3 : ranks, 1, 1024, 3, 5120, 2304},
                             target.num_max_progress_blocks, true, true, 2, true, false, false, false, true,
                             true, true, true, true, true, true, true, target.combine_geometry};
    assert(draft.combine_input.offset == target.combine_input.offset);
    assert(draft.combine_bank_elems == target.combine_bank_elems);
    const uint64_t combine_end = target.combine_input.offset + 2 * target.combine_bank_elems * sizeof(uint16_t);
    assert(draft.progress.blocks.offset >= combine_end && draft.input.acts.data.offset >= combine_end &&
           draft.shared_output.offset >= combine_end);
    assert(target.progress.blocks.offset >= combine_end && target.input.acts.data.offset >= combine_end &&
           target.shared_output.offset >= combine_end);
    assert(draft.num_aligned_bytes <= target.num_aligned_bytes);
}

static void check_ep32_ports() {
    for (uint32_t node = 0; node < 4; ++node) {
        uint32_t two_in[32]{};
        for (uint32_t r = node * 8; r < node * 8 + 8; ++r) {
            uint32_t two_out[4]{}, mask = 0;
            for (uint32_t c = 0; c < 32; ++c) {
                const auto mesh = l::fullmesh_peer(c, r, 32);
                if (c >= 24 && c < 31) {
                    assert(mesh == l::dispatch_rotated_peer(c, r, 32));
                    mask |= 1u << (mesh % 8);
                } else assert(mesh == r);
                if (c < 24 && deep_gemm::urma::tilexr_combine_qp_slot(c, r, 32, 8) >= 24) {
                    const auto dst = l::dispatch_rotated_peer(c, r, 32);
                    ++two_in[dst];
                    ++two_out[dst / 8];
                }
            }
            assert(mask == (255u ^ (1u << (r % 8))));
            for (uint32_t d = 0; d < 4; ++d) assert(two_out[d] == (d == node ? 0 : 2));
        }
        for (uint32_t d = 0; d < 32; ++d) assert(two_in[d] == (d / 8 == node ? 0 : 2));
    }
}

static void check_pull_owners() {
    for (uint32_t rank = 0; rank < 32; ++rank) {
        for (uint32_t expert = 0; expert < 6; expert += 2) {
            for (uint32_t rows = 1; rows <= 64; ++rows) {
                std::vector<bool> hit(rows);
                for (uint32_t core = 0; core < 32; ++core) {
                    const auto lane = l::dispatch_pull_lane(core, rank, expert);
                    assert(lane == l::dispatch_pull_lane(core, rank, expert + 1));
                    for (uint32_t row = lane; row < rows; row += 32) {
                        assert(!hit[row]);
                        hit[row] = true;
                    }
                }
                assert(std::all_of(hit.begin(), hit.end(), [](bool h) { return h; }));
            }
        }
        uint32_t seen = 0;
        for (uint32_t batch = 0; batch < 32; ++batch)
            seen |= 1u << l::dispatch_pull_lane(0, rank, batch * 2);
        assert(seen == ~0u);
    }
}

int main() {
    check_pull_owners();
    // EP32 balanced B0+B1+B2: 6 jobs/9 BB at BS32, 9 jobs/15 BB at BS64.
    static_assert(l::fits_dispatch_prefix(4, 6, 2));
    static_assert(l::fits_dispatch_prefix(6, 10, 4));
    static_assert(!l::fits_dispatch_prefix(5, 9, 8));  // BS128
    static_assert(!l::fits_dispatch_prefix(8, 12, 1));
    static_assert(!l::fits_dispatch_prefix(7, 14, 2));
    check_ep32_ports();
    check_workspace(32, 192);
    for (uint32_t ranks : {8u, 16u, 32u, 64u}) {
        check_workspace(ranks, 384);
        check_workspace(ranks, 1024);
        for (uint32_t n = 1; n <= 129; ++n) {
            const uint32_t total = ranks * n;
            for (uint32_t peer = 0; peer < ranks; ++peer) {
                const uint32_t valid = std::min(total, l::BLOCK_M);
                const auto scan = l::mesh_combine_rows(peer, ranks, total, valid, 0);
                const auto fallback = l::mesh_combine_rows(peer, ranks, total, valid, 1);
                assert(fallback.begin == 0 && fallback.end == valid);
                if (total > l::BLOCK_M && total % l::BLOCK_M) {
                    assert(scan.begin == 0 && scan.end == valid);
                } else {
                    assert(scan.end - scan.begin == valid / ranks);
                    for (uint32_t block = 0; block < total; block += l::BLOCK_M)
                        for (uint32_t j = scan.begin; j < scan.end; ++j)
                            assert(l::dispatch_stripe_source(block + j, total, ranks) / n == peer);
                }
            }
            std::vector<bool> seen(total);
            std::vector<uint32_t> slots(ranks);
            for (uint32_t row = 0; row < total; ++row) {
                const uint32_t source = l::dispatch_stripe_source(row, total, ranks);
                assert(source < total && !seen[source]);
                seen[source] = true;
                assert(l::dispatch_stripe_row(source, total, ranks) == row);
                const auto loc = l::dispatch_stripe_location(row, total, ranks);
                assert(loc.rank < ranks && loc.slot < n);
                assert(loc.rank * n + loc.slot == source);
                assert(source % n == slots[source / n]++);
                if (n >= l::BLOCK_M / ranks && row < l::BLOCK_M)
                    assert(source % n < l::BLOCK_M / ranks);
            }
        }
        assert(l::dispatch_send_lanes(ranks, false) == 1);
        const uint32_t remote = l::dispatch_remote_peer_count(ranks);
        for (uint32_t r = 0; r < ranks; ++r) {
            std::vector<bool> hit(ranks);
            for (uint32_t i = 0; i < remote; ++i) {
                const uint32_t p = l::dispatch_rotated_peer(i, r, ranks);
                assert(p < ranks && !hit[p]);
                assert(remote == ranks - 1 && p != r && i / 32 < 2);
                assert((p / 8 == r / 8) == (i >= ranks - 8));
                hit[p] = true;
            }
        }
        for (uint32_t bs : {1u, 32u, 64u, 128u, 256u, 257u, 512u, 1024u, 4096u}) {
            for (uint32_t local : {5u, 6u, 12u}) {
                const l::Config cfg{ranks, local * ranks, 1, 4096, 6, 5120, 2304};
                const auto plan = l::dispatch_plan(cfg, bs);
                assert(plan.count() * ranks <= l::kNumMaxExperts * l::kDispatchExpertChunksPerExpert);
                if (local == 6 && bs % ranks == 0) {
                    assert(plan.count() == (bs <= 256 ? 3 : 6 * ((bs + 511) / 512)));
                    for (uint32_t e = 0; e < local; ++e)
                        for (uint32_t row = 0; row < bs; ++row) {
                            const auto slot = l::dispatch_stripe_source(row, bs, ranks) % (bs / ranks);
                            const auto block = e * ((bs + 255) / 256) + row / 256;
                            assert(plan.batch(e, slot) == block / 2);
                        }
                }
                for (uint32_t e = 0; e < local; ++e)
                    for (uint32_t total : {0u, 1u, 3u, 32u, 65u, 4096u}) {
                        uint32_t covered = 0;
                        for (uint32_t b = 0; b < plan.count(); ++b) {
                            if (e < plan.begin(b) || e >= plan.end(b)) continue;
                            const auto rows = plan.rows(b, total);
                            if (rows) assert(covered == plan.offset(b));
                            for (uint32_t j = 0; j < rows; ++j)
                                assert(plan.batch(e, covered + j) == b);
                            covered += rows;
                        }
                        assert(covered == total);
                    }
            }
        }
        for (bool consumer_order : {false, true}) {
            const uint32_t lanes = l::dispatch_send_lanes(ranks, consumer_order);
            for (uint32_t n : {0u, 1u, 16u, 17u, 63u, 64u, 1024u}) {
                std::vector<uint32_t> counts{0, n, 1, 33, 17, 0};
                uint32_t prefix = 0;
                for (uint32_t count : counts) {
                    const uint32_t chunks = l::dispatch_chunk_count(count);
                    const uint32_t warm = l::dispatch_warm_chunks(prefix, chunks);
                    std::vector<uint32_t> owners(chunks);
                    for (uint32_t c = 0; c < warm; ++c)
                        ++owners[c];
                    for (uint32_t lane = 0; lane < lanes; ++lane)
                        for (uint32_t c = warm + lane; c < chunks; c += lanes)
                            ++owners[c];
                    assert(std::all_of(owners.begin(), owners.end(), [](auto x) { return x == 1; }));
                    prefix += chunks;
                }
            }
        }
    }
}
