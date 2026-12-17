#include <deep_gemm/ep64_dispatch/layout.hpp>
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

int main() {
    // The production layout differs from the supplied single-card AoS fixture:
    // SF is 160B and each SO epoch occupies its own 128B sector.
    const l::Config recv_config{64, 384, 1, 256, 6, 5120, 2304};
    const l::Workspace recv_workspace{recv_config, 0, true, true, 2, true, false, false, false, true,
                                     true, true, true, true, true, true, true};
    assert(recv_config.num_input_sf_pairs * sizeof(int16_t) == 160);
    const uint64_t metadata_stride = recv_config.get_src_metadata_idx(0, 1, 0, l::kNumFastSrcSlotsPerExpert) -
        recv_config.get_src_metadata_idx(0, 0, 0, l::kNumFastSrcSlotsPerExpert);
    for (uint32_t core = 0; core < 32; ++core) {
        for (uint32_t expert = 0; expert < 6; ++expert) {
            const auto first = recv_config.get_src_metadata_idx(expert, 2 * core, 0, l::kNumFastSrcSlotsPerExpert);
            const auto second = recv_config.get_src_metadata_idx(expert, 2 * core + 1, 0, l::kNumFastSrcSlotsPerExpert);
            assert(second - first == metadata_stride);
            for (uint32_t row = 0; row < 4; ++row) {
                assert(recv_config.get_src_metadata_idx(expert, 2 * core, row, l::kNumFastSrcSlotsPerExpert) == first + row);
                assert(recv_config.get_src_metadata_idx(expert, 2 * core + 1, row, l::kNumFastSrcSlotsPerExpert) == second + row);
            }
        }
        const uint64_t span = recv_workspace.dispatch_packets_per_source;
        for (uint64_t first_prefix : {uint64_t{0}, span - 1}) {
            for (uint64_t second_prefix : {uint64_t{0}, span - 1}) {
                const uint64_t a = 2 * core * span + first_prefix, b = (2 * core + 1) * span + second_prefix;
                const uintptr_t pa = reinterpret_cast<uintptr_t>(recv_workspace.dispatch_chunk_ready.get_ptr(uint64_t{0}, a));
                const uintptr_t pb = reinterpret_cast<uintptr_t>(recv_workspace.dispatch_chunk_ready.get_ptr(uint64_t{0}, b));
                assert(b > a && pb - pa == (b - a) * deep_gemm::kL2SectorBytes);
                assert(pb + sizeof(uint64_t) <= recv_workspace.dispatch_expert_descriptors.offset);
            }
        }
    }
    // 逐核连续8行必须与原来的目标行映射一致，覆盖两个来源的4行且全块无重叠。
    std::vector<bool> grouped_seen(l::BLOCK_M);
    for (uint32_t core = 0; core < 32; ++core) {
        for (uint32_t row = 0; row < 8; ++row) {
            const uint32_t target = core * 8 + row;
            const uint32_t source_slot = l::dispatch_stripe_source(target, l::BLOCK_M, 64);
            assert(source_slot / 4 == 2 * core + row / 4);
            assert(source_slot % 4 == row % 4);
            assert(!grouped_seen[target]);
            grouped_seen[target] = true;
        }
    }
    assert(std::all_of(grouped_seen.begin(), grouped_seen.end(), [](bool x) { return x; }));
    for (uint32_t ranks : {8u, 16u, 32u, 64u}) {
        check_workspace(ranks, 384);
        check_workspace(ranks, 1024);
        for (uint32_t n = 1; n <= 129; ++n) {
            const uint32_t total = ranks * n;
            std::vector<bool> seen(total);
            std::vector<uint32_t> slots(ranks);
            for (uint32_t row = 0; row < total; ++row) {
                const uint32_t source = l::dispatch_stripe_source(row, total, ranks);
                assert(source < total && !seen[source]);
                seen[source] = true;
                assert(l::dispatch_stripe_row(source, total, ranks) == row);
                assert(source % n == slots[source / n]++);
                if (n >= l::BLOCK_M / ranks && row < l::BLOCK_M)
                    assert(source % n < l::BLOCK_M / ranks);
            }
        }
        assert(l::dispatch_send_lanes(ranks, false) == 1);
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
