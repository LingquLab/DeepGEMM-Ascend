#include <deep_gemm/scheduler/mega_moe.hpp>

#include <array>
#include <cassert>
#include <vector>

namespace layout = deep_gemm::mega_moe::layout;
namespace sched = deep_gemm::mega_moe::sched;
using deep_gemm::kNumAICores;

constexpr layout::Config kConfig{64, 384, 1, 2304, 6, 5120, 2304, layout::PodUnionSync::kV3};
constexpr layout::Config kV2Config{64, 384, 1, 2304, 6, 5120, 2304, layout::PodUnionSync::kV2};
constexpr layout::Workspace kWorkspace{kConfig};
constexpr layout::Workspace kV2Workspace{kV2Config};
constexpr layout::Workspace kEP32Workspace{
    {32, 192, 1, 2304, 6, 5120, 2304, layout::PodUnionSync::kV3}};
static_assert(kV2Workspace.num_max_progress_blocks == kWorkspace.num_max_progress_blocks);
static_assert(kV2Workspace.pod_phase0_blocks.offset == kWorkspace.pod_phase0_blocks.offset);
static_assert(kV2Workspace.progress.blocks.offset == kV2Workspace.pod_phase0_drained.offset);
static_assert(kWorkspace.progress.blocks.offset == kWorkspace.pod_phase0_drained.offset + deep_gemm::kL2SectorBytes);
constexpr uint32_t kLocalExperts = kConfig.num_experts / kConfig.num_ranks;

template <const auto& kTestWorkspace>
static void test_source_groups(uint32_t rank, bool empty_own_group) {
    constexpr auto& config = kTestWorkspace.config;
    constexpr uint32_t kGroupRanks = config.get_pod_union_group_ranks();
    // The cursor needs only the source prefix region, not the full payload allocation.
    std::vector<uint8_t> gm(kTestWorkspace.expert_src_m_stride.offset);
    std::array<std::array<uint32_t, kLocalExperts>, 2> rows{{
        {0, 259, 0, 9, 768, 0}, {17, 0, 257, 12, 0, 8}
    }};
    const uint32_t own_group = rank / kGroupRanks;
    if (empty_own_group)
        rows[own_group].fill(0);
    for (uint32_t expert = 0; expert < kLocalExperts; ++expert) {
        auto* prefix = kTestWorkspace.expert_src_m_end.get_ptr(gm.data(), expert * config.src_m_end_gm_stride);
        for (uint32_t source = 0; source < config.num_ranks; ++source) {
            const uint32_t group = source / kGroupRanks;
            prefix[source] = group == 0 ? rows[0][expert] : rows[0][expert] + rows[1][expert];
        }
    }

    sched::ExpertCursor<kTestWorkspace, true> cursor{.rank_idx = rank};
    uint32_t block = 0;
    for (uint32_t phase = 0; phase < 2; ++phase) {
        const uint32_t group = own_group ^ phase;
        for (uint32_t expert = 0; expert < kLocalExperts; ++expert) {
            uint32_t seen_rows = 0;
            for (uint32_t i = 0; i < kConfig.get_routed_m_blocks<true>(rows[group][expert]); ++i) {
                uint32_t begin;
                const uint32_t n = cursor.advance_to(gm.data(), block++, &begin);
                assert(cursor.local_expert_idx == expert);
                assert(cursor.expert_visit == phase * kLocalExperts + expert);
                assert(cursor.first_src_rank == group * kGroupRanks);
                assert(cursor.src_m_begin == (group == 0 ? 0 : rows[0][expert]));
                assert(begin == seen_rows && n > 0 && n <= layout::BLOCK_M);
                seen_rows += n;
            }
            assert(seen_rows == rows[group][expert]);
        }
    }
}

static void test_task_order(uint32_t phase0, uint32_t total) {
    constexpr uint32_t kSharedTokens = 1024;
    constexpr uint32_t kSharedBlocks = kSharedTokens / layout::BLOCK_M;
    const std::array<uint32_t, 4> widths{
        kConfig.get_num_linear1_n_blocks(), kConfig.get_num_linear2_n_blocks(),
        kConfig.get_num_shared_linear1_n_blocks(), kConfig.get_num_linear2_n_blocks()};
    std::array<std::vector<int>, 4> seen;
    for (size_t i = 0; i < seen.size(); ++i)
        seen[i].resize(widths[i] * (i < 2 ? total : kSharedBlocks));

    for (uint32_t core = 0; core < kNumAICores; ++core) {
        sched::LinearTaskState state;
        bool saw_phase1 = false;
        bool saw_shared_l2 = false;
        while (true) {
            sched::BlockPhase phase;
            const uint32_t task = sched::take_linear_task<kWorkspace, true>(kSharedTokens, total, state, core, phase, true, phase0);
            if (phase == sched::BlockPhase::kDone)
                break;
            assert(phase != sched::BlockPhase::kNone);
            const uint32_t i = static_cast<uint32_t>(phase) - 1;
            assert(task < seen[i].size());
            ++seen[i][task];
            if (i < 2) {
                assert(!saw_shared_l2);
                const uint32_t block = task / widths[i];
                assert(!saw_phase1 || block >= phase0);
                saw_phase1 |= block >= phase0;
            } else if (phase == sched::BlockPhase::kSharedLinear2) {
                saw_shared_l2 = true;
            }
        }
    }
    for (const auto& tasks : seen)
        for (int count : tasks)
            assert(count == 1);
}

static void test_completion_windows() {
    const uint32_t ring = kConfig.get_num_ring_blocks();
    assert(ring == 48);
    for (const uint32_t phase0 : {0u, 7u, 27u, 49u, 66u, 96u}) {
        constexpr uint32_t total = 96;
        for (uint32_t block = 0; block < total; ++block) {
            const uint32_t end = kConfig.get_combine_window_end<true>(block, total, phase0);
            assert(block < end && end <= total);
            assert(block >= phase0 || end <= phase0);
            assert(end - block <= layout::kNumCompletionMBlocks);
            assert(kConfig.get_combine_window_end<true>(end - 1, total, phase0) == end);
            if (block + ring < total)
                assert(end <= block + ring);
        }
    }
    assert(kConfig.get_combine_window_end<true>(26, 54, 27) == 27);
    assert(kConfig.get_combine_window_end<true>(27, 54, 27) == 32);
}

int main() {
    for (uint32_t rank : {0u, 31u, 32u, 63u}) {
        test_source_groups<kWorkspace>(rank, false);
        test_source_groups<kWorkspace>(rank, true);
    }
    for (uint32_t rank : {0u, 15u, 16u, 31u}) {
        test_source_groups<kEP32Workspace>(rank, false);
        test_source_groups<kEP32Workspace>(rank, true);
    }
    for (const auto& [phase0, total] : {std::array{0u, 0u}, std::array{0u, 7u}, std::array{7u, 7u},
                                       std::array{1u, 2u}, std::array{12u, 24u}, std::array{27u, 54u}}) {
        test_task_order(phase0, total);
    }
    test_completion_windows();
}
