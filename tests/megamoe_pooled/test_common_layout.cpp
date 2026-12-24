// Copyright (c) 2026, DeepGEMM Ascend contributors.
// Byte-level ABI, layout, RegionTable, and validate_run_config unit tests for
// deep_gemm/include/deep_gemm/megamoe_pooled/common.hpp (MM-001..MM-016).

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include <deep_gemm/megamoe_pooled/common.hpp>

using namespace deep_gemm::megamoe_pooled;

#define CHECK(cond)                                                                         \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
            return 1;                                                                       \
        }                                                                                   \
    } while (0)

namespace {

struct TestHarness {
    RunConfig cfg{};
    std::vector<CommChannelDesc> channels;
    std::vector<uint8_t> ws_storage;
};

TestHarness make_valid_harness(uint32_t R = 4u, uint32_t E = 16u, uint32_t F = 2u,
                               uint32_t T = 16u, uint32_t Tmax = 64u, uint32_t P = 8u,
                               uint32_t H = 5120u, uint32_t I = 2304u, uint32_t B = 8u,
                               uint32_t ng = 16u, bool alloc_ws = false) {
    TestHarness h{};
    auto& cfg = h.cfg;
    cfg.protocol_version = kProtocolVersion;
    cfg.epoch = 7u;
    cfg.shape.num_ranks = R;
    cfg.shape.rank = 1u % R;
    cfg.shape.num_experts = E;
    cfg.shape.num_shared_experts = F;
    cfg.shape.num_tokens = T;
    cfg.shape.num_max_tokens_per_rank = Tmax;
    cfg.shape.num_topk = P;
    cfg.shape.hidden = H;
    cfg.shape.intermediate_hidden = I;
    cfg.shape.num_block_slots = B;
    cfg.shape.legacy_24bit_pack = 0u;

    cfg.pool_map = make_pool_map(ng, 16u, 16u, 16u, 16u);

    PoolPrivateSizes priv{};
    priv.g_private_bytes = 4096u;
    priv.w_private_bytes = 4224u;
    priv.s_private_bytes = kSwigluPrivateSyncBytes;
    priv.c_private_progress_bytes = 4096u;
    priv.c_send_staging_bytes = 4096u;
    priv.d_send_staging_bytes = 4096u;
    priv.d_recv_inbox_bytes = 4096u;
    priv.c_return_ctrl_bytes = 4096u;

    const bool ok = build_region_table(cfg.shape, priv, cfg.regions);
    assert(ok);

    if (alloc_ws) {
        // Allocate with extra 128 B so base pointer can be 128 B aligned
        h.ws_storage.assign(static_cast<size_t>(cfg.regions.total_bytes + kRegionAlignBytes), 0u);
        uintptr_t raw = reinterpret_cast<uintptr_t>(h.ws_storage.data());
        uintptr_t aligned_base = (raw + kRegionAlignBytes - 1u) & ~(kRegionAlignBytes - 1u);
        cfg.workspace_base = static_cast<uint64_t>(aligned_base);
    } else {
        cfg.workspace_base = 0x100000000ull;
    }
    cfg.workspace_bytes = cfg.regions.total_bytes;

    cfg.input_x = 0x200000000ull;
    cfg.input_x_sf = 0x210000000ull;
    cfg.topk_idx = 0x220000000ull;
    cfg.topk_weights = 0x230000000ull;
    cfg.output_y = 0x240000000ull;
    cfg.w4_l1 = 0x300000000ull;
    cfg.wsf_l1 = 0x310000000ull;
    cfg.w4_l2 = 0x320000000ull;
    cfg.wsf_l2 = 0x330000000ull;
    if (F > 0u) {
        cfg.shared_w1 = 0x340000000ull;
        cfg.shared_wsf1 = 0x350000000ull;
        cfg.shared_w2 = 0x360000000ull;
        cfg.shared_wsf2 = 0x370000000ull;
    }

    // Build disjoint D/C comm channel table (MM-009, MM-014)
    h.channels.clear();
    for (uint32_t r = 0u; r < R; ++r) {
        CommChannelDesc d_ch{};
        d_ch.owner_pool = static_cast<uint32_t>(PoolId::kD);
        d_ch.backend = static_cast<uint32_t>(CommBackend::kTileXrUrma);
        d_ch.direction = static_cast<uint32_t>(CommDirection::kDispatchInput);
        d_ch.peer_rank = r;
        d_ch.device_id = 0u;
        d_ch.domain_id = 0u;
        d_ch.physical_sq_id = r;
        d_ch.physical_cq_id = r;
        d_ch.owner_worker_id = r % 16u;
        d_ch.local_reg_base = cfg.workspace_base;
        d_ch.local_reg_bytes = cfg.workspace_bytes;
        d_ch.local_src_offset = cfg.regions.d_send_staging.offset;
        d_ch.local_src_bytes = cfg.regions.d_send_staging.bytes;
        d_ch.remote_reg_base = 0x500000000ull;
        d_ch.remote_reg_bytes = cfg.workspace_bytes;
        d_ch.remote_active_offset = cfg.regions.d_recv_inbox.offset;
        d_ch.remote_active_bytes = cfg.regions.d_recv_inbox.bytes;
        d_ch.explicit_payload_base = 1u;
        h.channels.push_back(d_ch);

        CommChannelDesc c_ch{};
        c_ch.owner_pool = static_cast<uint32_t>(PoolId::kC);
        c_ch.backend = static_cast<uint32_t>(CommBackend::kTileXrUrma);
        c_ch.direction = static_cast<uint32_t>(CommDirection::kCombineReturn);
        c_ch.peer_rank = r;
        c_ch.device_id = 0u;
        c_ch.domain_id = 0u;
        c_ch.physical_sq_id = R + r;
        c_ch.physical_cq_id = R + r;
        c_ch.owner_worker_id = r % 16u;
        c_ch.local_reg_base = cfg.workspace_base;
        c_ch.local_reg_bytes = cfg.workspace_bytes;
        c_ch.local_src_offset = cfg.regions.c_send_staging.offset;
        c_ch.local_src_bytes = cfg.regions.c_send_staging.bytes;
        c_ch.remote_reg_base = 0x500000000ull;
        c_ch.remote_reg_bytes = cfg.workspace_bytes;
        c_ch.remote_active_offset = cfg.regions.return_buf.offset;
        c_ch.remote_active_bytes = cfg.regions.return_buf.bytes;
        c_ch.explicit_payload_base = 1u;
        h.channels.push_back(c_ch);

        CommChannelDesc a_ch{};
        a_ch.owner_pool = static_cast<uint32_t>(PoolId::kC);
        a_ch.backend = static_cast<uint32_t>(CommBackend::kTileXrUrma);
        a_ch.direction = static_cast<uint32_t>(CommDirection::kAbortControl);
        a_ch.peer_rank = r;
        a_ch.device_id = 0u;
        a_ch.domain_id = 0u;
        a_ch.physical_sq_id = 2u * R + r;
        a_ch.physical_cq_id = 2u * R + r;
        a_ch.owner_worker_id = r % 16u;
        a_ch.remote_reg_base = 0x500000000ull;
        a_ch.remote_reg_bytes = cfg.workspace_bytes;
        a_ch.remote_ctrl_offset = cfg.regions.peer_abort.offset;
        a_ch.remote_ctrl_bytes = cfg.regions.peer_abort.bytes;
        a_ch.explicit_payload_base = 1u;
        h.channels.push_back(a_ch);
    }
    cfg.comm_channels_ptr = reinterpret_cast<uint64_t>(h.channels.data());
    cfg.num_comm_channels = static_cast<uint32_t>(h.channels.size());
    return h;
}

int test_pod_abi_and_offsets() {
    // 1. POD sizes & 128 B isolation (MM-001, I-01)
    CHECK(sizeof(SignalSlot) == 128u);
    CHECK(alignof(SignalSlot) == 128u);
    CHECK(sizeof(BlockDesc) == 24u);
    CHECK(sizeof(BlockSlot) == 128u);
    CHECK(offsetof(BlockSlot, desc) == 0u);
    CHECK(sizeof(RowDesc) == 20u);
    CHECK(offsetof(RowDesc, src_rank) == 0u);
    CHECK(offsetof(RowDesc, token) == 4u);
    CHECK(offsetof(RowDesc, topk_pos) == 8u);
    CHECK(offsetof(RowDesc, return_id) == 12u);
    CHECK(offsetof(RowDesc, alpha) == 16u);
    CHECK(sizeof(ExpertBlockCountSlot) == 128u);
    CHECK(offsetof(ExpertBlockCountSlot, count) == 0u);
    CHECK(offsetof(ExpertBlockCountSlot, ready_epoch) == 4u);
    CHECK(sizeof(ErrorRecord) == 32u);
    CHECK(sizeof(ErrorSlot) == 128u);
    CHECK(kBlockM == 128u && kBlockN == 512u && kBlockK == 256u);
    CHECK(kWeightPoolSlots == 3u);

    // 2. MM-003 exact X2 / SF2 byte offsets (I=2304, F=2, s=1, m=1, a=8, c=255, p=3)
    const uint32_t I = 2304u;
    const uint32_t F = 2u;
    const uint32_t Jmax = F * I;  // 4608
    CHECK(Jmax == 4608u);
    // ((1*128 + 1) * 4608 + 256*8 + 255) = 594432 + 2303 = 596735
    CHECK(x2_byte_offset(1u, 1u, 8u, 255u, Jmax) == 596735ull);
    // ((1*(4608/64) + 4*8 + 3) * 128 + 1) * 2 = ((72 + 35) * 128 + 1) * 2 = 27394
    CHECK(sf2_byte_offset(1u, 8u, 3u, 1u, Jmax) == 27394ull);

    // Block 1 base offsets with F=2 still use Jmax stride
    CHECK(x2_byte_offset(1u, 0u, 0u, 0u, Jmax) == 128ull * 4608ull);
    CHECK(sf2_byte_offset(1u, 0u, 0u, 0u, Jmax) == 128ull * (4608ull / 64ull) * 2ull);

    // 3. Fixed 3+3 weight pool exact byte sizes for H=5120, I=2304
    const uint32_t H = 5120u;
    const uint32_t A_routed = (2u * I) / kBlockN;  // 9
    const uint32_t O = H / kBlockN;                // 10
    CHECK(A_routed == 9u && O == 10u);
    // W1Pool single slot = 2*I*H = 23,592,960 B (22.5 MiB)
    CHECK(w1_slot_bytes(H, I) == 23592960ull);
    // W2Pool single slot = I*H = 11,796,480 B (11.25 MiB)
    CHECK(w2_slot_bytes(H, I) == 11796480ull);
    // Contiguous 128 KiB NZ slice (n, k) offsets
    CHECK(w1_pool_slice_byte_offset(0u, 0u, 1u, H, I) == 128ull * 1024ull);
    CHECK(w1_pool_slice_byte_offset(0u, 1u, 0u, H, I) == static_cast<uint64_t>(H) * kBlockN);
    CHECK(w1_pool_slice_byte_offset(2u, 0u, 0u, H, I) == 2ull * 23592960ull);
    CHECK(w2_pool_slice_byte_offset(1u, 3u, 2u, H, I) ==
          11796480ull + (3ull * I + 2ull * kBlockK) * kBlockN);

    // Expert -> (slot, round) and block -> (slot, gen) mapping (README.md §7.3)
    CHECK(weight_slot(0u) == 0u && weight_round(0u) == 1u);
    CHECK(weight_slot(2u) == 2u && weight_round(2u) == 1u);
    CHECK(weight_slot(3u) == 0u && weight_round(3u) == 2u);
    CHECK(weight_slot(7u) == 1u && weight_round(7u) == 3u);
    CHECK(block_slot(0u, 3u) == 0u && block_gen(0u, 3u) == 1u);
    CHECK(block_slot(5u, 3u) == 2u && block_gen(5u, 3u) == 2u);
    CHECK(weight_tile_byte_offset(3u, 2u, I) == (3ull * I + 2ull * kBlockK) * kBlockN);
    CHECK(z_tile_byte_offset(2u, 0u, 3u, H) == ((2ull * 128u) * H + 3ull * 512u) * 2u);
    CHECK(static_cast<uint32_t>(PoolId::kDispatch) == 0u &&
          static_cast<uint32_t>(PoolId::kWeights) == 1u &&
          static_cast<uint32_t>(PoolId::kGmm) == 2u &&
          static_cast<uint32_t>(PoolId::kSwiglu) == 3u &&
          static_cast<uint32_t>(PoolId::kCombine) == 4u);
    CHECK(kMxGroupSize == 32u && kMxSfDivisor == 64u && kNumWeightPoolsPerLayer == 3u);

    // 4. GU, Z, W4, WSF, Combine return bounds checks
    const uint32_t Amax = 18u;
    CHECK(gu_elem_offset(1u, 5u, 0u, 0u, Amax) * 2u == ((1ull * 18u + 5u) * 128u * 512u * 2u));
    CHECK(z_elem_offset(2u, 0u, 3u, 0u, H) * 2u == ((2ull * 128u) * H + 3ull * 512u) * 2u);
    CHECK(w4_l1_expert_byte_offset(1u, H, I) == static_cast<uint64_t>(I) * H);
    CHECK(w4_l2_expert_byte_offset(1u, H, I) == static_cast<uint64_t>(H) * (I / 2u));
    CHECK(wsf_slice_elem_offset(1u, A_routed, H, 2u, 0u) * 2u ==
          (1ull * 9u + 2u) * (H / 64u) * 512u * 2u);

    uint64_t ret_off = 0u;
    const uint64_t ret_bytes = 8ull * 64u * H * 2u;
    CHECK(checked_return_tile_offset(511u, 9u, H, ret_bytes, ret_off));
    CHECK(ret_off == (511ull * H + 9ull * 512u) * 2u);
    CHECK(!checked_return_tile_offset(512u, 0u, H, ret_bytes, ret_off));
    CHECK(combine_return_slice_bounds_ok(511u, 9u, 8u, 64u, H, 0u, ret_bytes, ret_bytes, ret_off));
    CHECK(ret_off == (511ull * H + 9ull * 512u) * 2u);
    CHECK(!combine_return_slice_bounds_ok(512u, 0u, 8u, 64u, H, 0u, ret_bytes, ret_bytes, ret_off));
    CHECK(!combine_return_slice_bounds_ok(0u, 10u, 8u, 64u, H, 0u, ret_bytes, ret_bytes, ret_off));

    // 5. Signal flat index -> 128 B isolated byte offsets
    CHECK(gu_ready_flat_idx(1u, 3u, Amax) * kSignalStrideBytes == (1ull * 18u + 3u) * 128u);
    CHECK(act_ready_flat_idx(2u, 8u, Amax) * kSignalStrideBytes == (2ull * 18u + 8u) * 128u);
    CHECK(z_ready_flat_idx(3u, 9u, O) * kSignalStrideBytes == (3ull * 10u + 9u) * 128u);

    std::printf("[PASS] test_pod_abi_and_offsets\n");
    return 0;
}

int test_region_table_and_zeroing() {
    TestHarness h = make_valid_harness(4u, 16u, 2u, 16u, 64u, 8u, 5120u, 2304u, 4u, 16u, true);
    const auto& cfg = h.cfg;

    // Verify compute_workspace_layout matches build_region_table identically
    PoolPrivateSizes priv{};
    priv.g_private_bytes = 4096u;
    priv.w_private_bytes = 4224u;
    priv.s_private_bytes = kSwigluPrivateSyncBytes;
    priv.c_private_progress_bytes = 4096u;
    priv.c_send_staging_bytes = 4096u;
    priv.d_send_staging_bytes = 4096u;
    priv.d_recv_inbox_bytes = 4096u;
    priv.c_return_ctrl_bytes = 4096u;
    const WorkspacePlan plan = compute_workspace_layout(cfg.shape, priv);
    CHECK(plan.ok && plan.total_bytes == cfg.regions.total_bytes);
    CHECK(plan.regions.x2.offset == cfg.regions.x2.offset);

    CHECK(validate_run_config_status(cfg) == ValidateStatus::kOk);
    // Throwing canonical API must not throw on valid config
    validate_run_config(cfg);

    const uint64_t z_beg = cfg.regions.local_signal_zero_begin;
    const uint64_t z_end = z_beg + cfg.regions.local_signal_zero_bytes;
    CHECK(z_beg % kRegionAlignBytes == 0u);
    CHECK(z_end <= cfg.workspace_bytes);

    auto inside_zero = [&](const RegionEntry& r) -> bool {
        return r.offset >= z_beg && (r.offset + r.bytes) <= z_end;
    };
    auto disjoint_zero = [&](const RegionEntry& r) -> bool {
        return r.bytes == 0u || (r.offset + r.bytes) <= z_beg || r.offset >= z_end;
    };

    // Local signals & private state MUST be inside local_signal_zero
    CHECK(inside_zero(cfg.regions.block_desc));
    CHECK(inside_zero(cfg.regions.expert_block_count));
    CHECK(inside_zero(cfg.regions.nblocks));
    CHECK(inside_zero(cfg.regions.plan_ready));
    CHECK(inside_zero(cfg.regions.x_ready));
    CHECK(inside_zero(cfg.regions.gu_ready));
    CHECK(inside_zero(cfg.regions.act_ready));
    CHECK(inside_zero(cfg.regions.z_ready));
    CHECK(inside_zero(cfg.regions.g_done));
    CHECK(inside_zero(cfg.regions.block_free));
    CHECK(inside_zero(cfg.regions.w1_ready));
    CHECK(inside_zero(cfg.regions.w2_ready));
    CHECK(inside_zero(cfg.regions.w1_free));
    CHECK(inside_zero(cfg.regions.w2_free));
    CHECK(inside_zero(cfg.regions.route_ready));
    CHECK(inside_zero(cfg.regions.d_end));
    CHECK(inside_zero(cfg.regions.w_end));
    CHECK(inside_zero(cfg.regions.s_end));
    CHECK(inside_zero(cfg.regions.g_end));
    CHECK(inside_zero(cfg.regions.c_end));
    CHECK(inside_zero(cfg.regions.error_slots));
    CHECK(inside_zero(cfg.regions.abort_slots));
    CHECK(inside_zero(cfg.regions.local_stop));
    CHECK(inside_zero(cfg.regions.g_private));

    // Cross-rank buffers MUST NOT be zeroed by entry (MM-006)!
    CHECK(disjoint_zero(cfg.regions.peer_abort));
    CHECK(disjoint_zero(cfg.regions.return_buf));
    CHECK(disjoint_zero(cfg.regions.c_return_ctrl));
    CHECK(disjoint_zero(cfg.regions.d_recv_inbox));

    uint8_t* ws_ptr = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(cfg.workspace_base));
    std::memset(ws_ptr, 0xAA, static_cast<size_t>(cfg.workspace_bytes));
    zero_local_signals_host(ws_ptr, cfg.regions);

    for (uint64_t i = z_beg; i < z_end; ++i) {
        CHECK(ws_ptr[i] == 0u);
    }
    CHECK(ws_ptr[cfg.regions.peer_abort.offset] == 0xAAu);
    CHECK(ws_ptr[cfg.regions.return_buf.offset] == 0xAAu);
    CHECK(ws_ptr[cfg.regions.c_return_ctrl.offset] == 0xAAu);
    CHECK(ws_ptr[cfg.regions.d_recv_inbox.offset] == 0xAAu);

    std::printf("[PASS] test_region_table_and_zeroing\n");
    return 0;
}

int test_validate_run_config_rejections() {
    TestHarness base = make_valid_harness();
    CHECK(validate_run_config_status(base.cfg) == ValidateStatus::kOk);

    // Verify throwing validate_run_config throws std::invalid_argument on invalid config
    {
        RunConfig c = base.cfg;
        c.epoch = 0u;
        bool threw = false;
        try {
            validate_run_config(c);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw);
    }

    // 1. Bad protocol version
    {
        RunConfig c = base.cfg;
        c.protocol_version = kProtocolVersion + 1u;
        CHECK(validate_run_config_status(c) == ValidateStatus::kVersionMismatch);
    }
    // 2. epoch == 0
    {
        RunConfig c = base.cfg;
        c.epoch = 0u;
        CHECK(validate_run_config_status(c) == ValidateStatus::kInvalidEpoch);
    }
    // 3. rank >= R
    {
        RunConfig c = base.cfg;
        c.shape.rank = c.shape.num_ranks;
        CHECK(validate_run_config_status(c) == ValidateStatus::kInvalidShape);
    }
    // 4. H / I / E / B shape violations
    {
        RunConfig c = base.cfg;
        c.shape.hidden = 5000u;
        CHECK(validate_run_config_status(c) == ValidateStatus::kInvalidShape);
    }
    {
        RunConfig c = base.cfg;
        c.shape.intermediate_hidden = 2300u;
        CHECK(validate_run_config_status(c) == ValidateStatus::kInvalidShape);
    }
    {
        RunConfig c = base.cfg;
        c.shape.num_experts = 17u;
        CHECK(validate_run_config_status(c) == ValidateStatus::kInvalidShape);
    }
    {
        RunConfig c = base.cfg;
        c.shape.num_block_slots = 0u;
        CHECK(validate_run_config_status(c) == ValidateStatus::kInvalidShape);
    }
    // 5. P * Tmax >= 2^31 (MM-011)
    {
        RunConfig c = base.cfg;
        c.shape.num_topk = 8u;
        c.shape.num_max_tokens_per_rank = (1u << 28);
        c.shape.num_tokens = 1u;
        CHECK(validate_run_config_status(c) == ValidateStatus::kInvalidShape);
    }
    // 6. Legacy 24-bit pack: R * Tmax * P >= 2^24 when legacy_24bit_pack != 0
    {
        RunConfig c = base.cfg;
        c.shape.legacy_24bit_pack = 1u;
        c.shape.num_ranks = 64u;
        c.shape.num_experts = 256u;
        c.shape.num_topk = 8u;
        c.shape.num_max_tokens_per_rank = 32768u;
        c.shape.num_tokens = 1u;
        CHECK(validate_run_config_status(c) == ValidateStatus::kInvalidShape);
    }
    // 7. F > 0 missing shared weights
    {
        RunConfig c = base.cfg;
        c.shared_w2 = 0u;
        CHECK(validate_run_config_status(c) == ValidateStatus::kNullPointer);
    }
    // 8. Misaligned optional stats pointers (MM-010)
    {
        RunConfig c = base.cfg;
        c.expert_recv_stats = 0x400000004ull;
        CHECK(validate_run_config_status(c) == ValidateStatus::kInvalidStatsAlignment);
    }
    {
        RunConfig c = base.cfg;
        c.cumulative_local_expert_recv_stats = 0x400000040ull;
        CHECK(validate_run_config_status(c) == ValidateStatus::kInvalidStatsAlignment);
    }
    {
        RunConfig c = base.cfg;
        c.expert_recv_stats = 0x400000080ull;
        c.cumulative_local_expert_recv_stats = 0x400000100ull;
        CHECK(validate_run_config_status(c) == ValidateStatus::kOk);
    }
    // 9. PoolMap invalid / empty G / duplicate local id / AIV assigned to G / AIC assigned to W
    {
        RunConfig c = base.cfg;
        c.pool_map = make_pool_map(0u, 16u, 16u, 16u, 16u);
        CHECK(validate_run_config_status(c) == ValidateStatus::kInvalidPoolMap);
    }
    {
        RunConfig c = base.cfg;
        c.pool_map.aic_local_id[1] = 0u;
        CHECK(validate_run_config_status(c) == ValidateStatus::kInvalidPoolMap);
    }
    {
        RunConfig c = base.cfg;
        c.pool_map.aiv_pool[0] = static_cast<uint32_t>(PoolId::kG);
        CHECK(validate_run_config_status(c) == ValidateStatus::kInvalidPoolMap);
    }
    {
        RunConfig c = base.cfg;
        c.pool_map.aic_pool[0] = static_cast<uint32_t>(PoolId::kW);
        CHECK(validate_run_config_status(c) == ValidateStatus::kInvalidPoolMap);
    }
    // 10. Region overlap & misalignment
    {
        RunConfig c = base.cfg;
        c.regions.sf1.offset = c.regions.x1.offset + c.regions.x1.bytes - 128u;
        CHECK(validate_run_config_status(c) == ValidateStatus::kRegionOverlap);
    }
    {
        RunConfig c = base.cfg;
        c.regions.gu.offset += 64u;
        CHECK(validate_run_config_status(c) == ValidateStatus::kRegionMisaligned);
    }
    // 11. Region exceeds workspace_bytes
    {
        RunConfig c = base.cfg;
        c.workspace_bytes = c.regions.total_bytes - 1u;
        CHECK(validate_run_config_status(c) == ValidateStatus::kCapacityOverflow);
    }
    // 12. SQ/CQ conflict checks (MM-009):
    //   a) Same SQ, different CQ across D and C on same (device, domain) -> REJECT
    {
        TestHarness h = make_valid_harness();
        h.channels[1].physical_sq_id = h.channels[0].physical_sq_id;
        CHECK(validate_run_config_status(h.cfg) == ValidateStatus::kCommQueueConflict);
    }
    //   b) Different SQ, same CQ across D and C on same (device, domain) -> REJECT
    {
        TestHarness h = make_valid_harness();
        h.channels[1].physical_cq_id = h.channels[0].physical_cq_id;
        CHECK(validate_run_config_status(h.cfg) == ValidateStatus::kCommQueueConflict);
    }
    //   c) Same SQ & same CQ across DIFFERENT domain_id -> MUST ACCEPT!
    {
        TestHarness h = make_valid_harness();
        h.channels[1].domain_id = 1u;
        h.channels[1].physical_sq_id = h.channels[0].physical_sq_id;
        h.channels[1].physical_cq_id = h.channels[0].physical_cq_id;
        CHECK(validate_run_config_status(h.cfg) == ValidateStatus::kOk);
    }
    //   c2) Pure intra-node MTE copy does NOT occupy a QP (MM-009 PR #8) -> MUST ACCEPT even with same sq/cq=0!
    {
        TestHarness h = make_valid_harness();
        h.channels[0].backend = static_cast<uint32_t>(CommBackend::kMte);
        h.channels[0].physical_sq_id = 0u;
        h.channels[0].physical_cq_id = 0u;
        h.channels[1].backend = static_cast<uint32_t>(CommBackend::kMte);
        h.channels[1].physical_sq_id = 0u;
        h.channels[1].physical_cq_id = 0u;
        CHECK(validate_run_config_status(h.cfg) == ValidateStatus::kOk);
    }
    //   d) Same pool, shared SQ across two DIFFERENT workers -> REJECT!
    {
        TestHarness h = make_valid_harness();
        h.channels[3].physical_sq_id = h.channels[0].physical_sq_id;
        CHECK(validate_run_config_status(h.cfg) == ValidateStatus::kCommQueueConflict);
    }
    //   e) Implicit payload base (explicit_payload_base == 0) -> REJECT (MM-009)
    {
        TestHarness h = make_valid_harness();
        h.channels[0].explicit_payload_base = 0u;
        CHECK(validate_run_config_status(h.cfg) == ValidateStatus::kCommBoundsInvalid);
    }
    //   f) Out-of-bounds remote region -> REJECT (MM-014)
    {
        TestHarness h = make_valid_harness();
        h.channels[0].remote_active_bytes = h.channels[0].remote_reg_bytes + 128u;
        CHECK(validate_run_config_status(h.cfg) == ValidateStatus::kCommBoundsInvalid);
    }
    //   g) Missing C abort reachability to rank 2 (even when T == 0!) -> REJECT (MM-014)
    {
        TestHarness h = make_valid_harness();
        h.cfg.shape.num_tokens = 0u;
        for (auto& ch : h.channels) {
            if (ch.direction == static_cast<uint32_t>(CommDirection::kAbortControl) &&
                ch.peer_rank == 2u) {
                ch.peer_rank = 0u;
            }
        }
        CHECK(validate_run_config_status(h.cfg) == ValidateStatus::kCommControlDisconnected);
    }
    //   h) Configurable G pool sizes N_G = 1, 2, 4, 8, 16, 32 -> ALL ACCEPT (MM-013)
    for (uint32_t ng : {1u, 2u, 4u, 8u, 16u, 32u}) {
        TestHarness h = make_valid_harness(4u, 16u, 0u, 0u, 64u, 8u, 5120u, 2304u, 1u, ng);
        CHECK(validate_run_config_status(h.cfg) == ValidateStatus::kOk);
    }

    // 13. Stage 0b prerequisites (MM-017: W-V2-01 w_private + S-V2-01 s_private + K32/W4 offsets)
    {
        const uint32_t H = 5120u, I = 2304u;
        CHECK(weight_slot_object_id(0u, 2u) == 2u);
        CHECK(weight_slot_object_id(1u, 0u) == 3u);
        CHECK(weight_slot_object_id(1u, 2u) == 5u);
        CHECK(w1_pool_k32_slice_byte_offset(2u, 3u, 16u, H, I) ==
              w1_pool_slice_byte_offset(2u, 3u, 2u, H, I));
        CHECK(w2_pool_k32_slice_byte_offset(1u, 4u, 24u, H, I) ==
              w2_pool_slice_byte_offset(1u, 4u, 3u, H, I));
        CHECK(w4_l1_k32_slice_byte_offset(1u, 2u, 10u, H, I) ==
              w4_l1_expert_byte_offset(1u, H, I) + (2ull * H + 320ull) * 256ull);
        CHECK(w4_l1_slice_byte_offset(1u, 2u, 3u, H, I) ==
              w4_l1_k32_slice_byte_offset(1u, 2u, 24u, H, I));
        CHECK(w4_l2_slice_byte_offset(2u, 5u, 1u, H, I) ==
              w4_l2_k32_slice_byte_offset(2u, 5u, 8u, H, I));

        TestHarness h = make_valid_harness();
        const uint64_t z_beg = h.cfg.regions.local_signal_zero_begin;
        const uint64_t z_end = z_beg + h.cfg.regions.local_signal_zero_bytes;
        CHECK(h.cfg.regions.w_private.bytes == 4224u);
        CHECK(h.cfg.regions.w_private.offset >= z_beg &&
              h.cfg.regions.w_private.offset + h.cfg.regions.w_private.bytes <= z_end);
        CHECK(h.cfg.regions.s_private.bytes == kSwigluPrivateSyncBytes);
        CHECK(h.cfg.regions.s_private.offset % kRegionAlignBytes == 0u);
        CHECK(h.cfg.regions.s_private.offset >= z_beg &&
              h.cfg.regions.s_private.offset + h.cfg.regions.s_private.bytes <= z_end);

        // Missing or misaligned w4_l1/w4_l2 -> REJECT
        h.cfg.w4_l1 = 0u;
        CHECK(validate_run_config_status(h.cfg) == ValidateStatus::kNullPointer);
        h.cfg.w4_l1 = 0x300000040ull;  // 64 B aligned, not 128 B
        CHECK(validate_run_config_status(h.cfg) == ValidateStatus::kRegionMisaligned);

        // required_pool_mask checks: full 5-pool rejects W=0; W-only/S-only/WGS Stage 1/2 accepted
        TestHarness h_no_w = make_valid_harness();
        h_no_w.cfg.pool_map = make_pool_map(32u, 16u, 0u, 16u, 16u);
        CHECK(validate_run_config_status(h_no_w.cfg, true, kAllPoolsMask) == ValidateStatus::kInvalidPoolMap);

        TestHarness h_w_only = make_valid_harness(1u, 6u, 0u, 0u, 16u, 1u, 5120u, 2304u, 1u, 1u);
        h_w_only.cfg.pool_map = make_pool_map(0u, 0u, 16u, 0u, 0u);
        CHECK(validate_run_config_status(h_w_only.cfg, false, pool_mask(PoolId::kW)) == ValidateStatus::kOk);

        TestHarness h_wgs = make_valid_harness(1u, 6u, 1u, 16u, 16u, 6u, 5120u, 2304u, 16u, 32u);
        h_wgs.cfg.pool_map = make_pool_map(32u, 0u, 16u, 18u, 0u);
        const uint32_t wgs_mask = pool_mask(PoolId::kW) | pool_mask(PoolId::kG) | pool_mask(PoolId::kS);
        CHECK(validate_run_config_status(h_wgs.cfg, false, wgs_mask) == ValidateStatus::kOk);

        // Dual-domain 1-to-1 W+S PoolMap verification (including nw=32 disp_only fallback)
        const struct {
            uint32_t ng, nw, ns;
            bool ext_disp;
            uint32_t expect_dom0_w, expect_dom1_w, expect_dom0_s, expect_dom1_s, expect_2aiv;
        } dombal_cases[] = {
            {32u, 16u, 16u, true, 8u, 8u, 8u, 8u, 0u},
            {32u, 8u, 16u, true, 4u, 4u, 8u, 8u, 0u},
            {32u, 4u, 16u, true, 2u, 2u, 8u, 8u, 0u},
            {32u, 0u, 1u, true, 0u, 0u, 0u, 1u, 0u},
            {32u, 32u, 1u, true, 16u, 16u, 0u, 1u, 1u},
        };
        for (const auto& tc : dombal_cases) {
            const PoolMap pm = make_wgs_1to1_dombal_pool_map(tc.ng, tc.nw, tc.ns, tc.ext_disp);
            uint32_t req = pool_mask(PoolId::kG) | pool_mask(PoolId::kS);
            if (tc.nw > 0u) req |= pool_mask(PoolId::kW);
            CHECK(validate_pool_map(pm, req) == ValidateStatus::kOk);
            uint32_t d0w = 0u, d1w = 0u, d0s = 0u, d1s = 0u, n2 = 0u;
            uint32_t disp_aic = kNone;
            for (uint32_t aic = 0u; aic < kMaxAICores; ++aic) {
                const uint32_t p0 = pm.aiv_pool[2u * aic];
                const uint32_t p1 = pm.aiv_pool[2u * aic + 1u];
                if (p0 != kNone && p1 != kNone) ++n2;
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    const uint32_t p = pm.aiv_pool[2u * aic + sub];
                    const uint32_t lid = pm.aiv_local_id[2u * aic + sub];
                    if (p == static_cast<uint32_t>(PoolId::kW)) {
                        if (aic < 16u) ++d0w; else ++d1w;
                    } else if (p == static_cast<uint32_t>(PoolId::kS)) {
                        if (aic < 16u) ++d0s; else ++d1s;
                        if (tc.ext_disp && lid == tc.ns - 1u) disp_aic = aic;
                    }
                }
            }
            CHECK(d0w == tc.expect_dom0_w && d1w == tc.expect_dom1_w);
            CHECK(d0s == tc.expect_dom0_s && d1s == tc.expect_dom1_s);
            CHECK(n2 == tc.expect_2aiv);
            if (tc.ns == 1u) CHECK(disp_aic == 31u);
        }
    }

    std::printf("[PASS] test_validate_run_config_rejections\n");
    return 0;
}

}  // namespace

int main() {
    if (test_pod_abi_and_offsets() != 0) return 1;
    if (test_region_table_and_zeroing() != 0) return 1;
    if (test_validate_run_config_rejections() != 0) return 1;
    std::printf("ALL common.hpp layout & validation tests PASSED.\n");
    return 0;
}
