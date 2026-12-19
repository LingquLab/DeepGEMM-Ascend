// Copyright (c) 2026, DeepGEMM Ascend contributors.
// Ascend A5 single-card standalone verification & cold/hot L2 timing harness for
// MegaMoE v2 Dispatch pool (dispatch_snapshot.asc).
// Usage:
//   dispatch_snapshot_host <dispatch_snapshot.o> --verify [device_id=0]
//   dispatch_snapshot_host <dispatch_snapshot.o> [device_id=0] [N_D=8] [T=256] [P=6] [E=6] [F=1] [warmup=5] [iters=20] [trace_prefix] [--cold-l2]

#include <acl/acl.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <deep_gemm/megamoe_pooled/common.hpp>
#include <deep_gemm/megamoe_pooled/dispatch/config.hpp>

using namespace deep_gemm::megamoe_pooled;
using namespace deep_gemm::megamoe_pooled::dispatch;

#define ACL_CHECK(call)                                                                     \
    do {                                                                                    \
        const aclError err__ = (call);                                                      \
        if (err__ != ACL_SUCCESS) {                                                         \
            std::fprintf(stderr, "ACL error %d at %s:%d: %s\n", static_cast<int>(err__),    \
                         __FILE__, __LINE__, #call);                                        \
            const char* recent__ = aclGetRecentErrMsg();                                    \
            if (recent__) std::fprintf(stderr, "%.1500s\n", recent__);                      \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (0)

#define VERIFY_CHECK(cond, fmt, ...)                                                        \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "VERIFY FAIL at line %d: " fmt "\n", __LINE__, ##__VA_ARGS__); \
            return false;                                                                   \
        }                                                                                   \
    } while (0)

namespace {

constexpr uint32_t kH = 5120u;
constexpr uint32_t kI = 2304u;
constexpr uint8_t kSentinelByte = 0xA5u;

struct SingleCardCase {
    const char* name;
    uint32_t N_D;
    uint32_t T;
    uint32_t P;
    uint32_t E;
    uint32_t F;
    uint32_t B;
    uint32_t first_epoch;
    bool all_to_expert0;
    float fixed_alpha;  // if > 0, use fixed_alpha; else 1.0f / P
    bool fill_x1_sf1_sentinel;
    std::vector<uint32_t> extra_epochs;  // reuse workspace without re-zeroing private regions
};

bool verify_single_card_case(
    aclrtFuncHandle func_handle,
    aclrtStream stream,
    const SingleCardCase& tc
) {
    const uint32_t Tmax = tc.T > 0u ? tc.T : 1u;
    const uint32_t sf_row_b = static_cast<uint32_t>(sf1_row_bytes(kH));

    RunConfig run{};
    run.protocol_version = kProtocolVersion;
    run.epoch = tc.first_epoch;
    run.shape.num_ranks = 1u;
    run.shape.rank = 0u;
    run.shape.num_experts = tc.E;
    run.shape.num_shared_experts = tc.F;
    run.shape.num_tokens = tc.T;
    run.shape.num_max_tokens_per_rank = Tmax;
    run.shape.num_topk = tc.P;
    run.shape.hidden = kH;
    run.shape.intermediate_hidden = kI;
    run.shape.num_block_slots = tc.B;
    run.pool_map = make_pool_map(1u, tc.N_D, 1u, 1u, 1u);

    PoolPrivateSizes priv = recommended_dispatch_private_sizes(run.shape, false);
    VERIFY_CHECK(build_region_table(run.shape, priv, run.regions), "%s: build_region_table failed", tc.name);

    const size_t x_bytes = static_cast<size_t>(Tmax) * kH;
    const size_t sf_bytes = static_cast<size_t>(Tmax) * sf_row_b;
    const size_t idx_bytes = static_cast<size_t>(Tmax) * tc.P * sizeof(int64_t);
    const size_t w_bytes = static_cast<size_t>(Tmax) * tc.P * sizeof(float);

    void *d_ws = nullptr, *d_x = nullptr, *d_sf = nullptr, *d_idx = nullptr, *d_w = nullptr, *d_run = nullptr;
    ACL_CHECK(aclrtMalloc(&d_ws, static_cast<size_t>(run.regions.total_bytes), ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&d_x, x_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&d_sf, sf_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&d_idx, idx_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&d_w, w_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&d_run, sizeof(RunConfig), ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMemset(d_ws, static_cast<size_t>(run.regions.total_bytes), 0,
                          static_cast<size_t>(run.regions.total_bytes)));

    std::vector<uint8_t> h_x(x_bytes);
    std::vector<uint8_t> h_sf(sf_bytes);
    std::vector<int64_t> h_idx(static_cast<size_t>(Tmax) * tc.P, -1);
    std::vector<float> h_w(static_cast<size_t>(Tmax) * tc.P, 0.0f);

    run.workspace_base = reinterpret_cast<uint64_t>(d_ws);
    run.workspace_bytes = run.regions.total_bytes;
    run.input_x = reinterpret_cast<uint64_t>(d_x);
    run.input_x_sf = reinterpret_cast<uint64_t>(d_sf);
    run.topk_idx = reinterpret_cast<uint64_t>(d_idx);
    run.topk_weights = reinterpret_cast<uint64_t>(d_w);
    run.wsf_l1 = 0x1000ull;
    run.wsf_l2 = 0x2000ull;
    if (tc.F > 0u) {
        run.shared_w1 = 0x3000ull;
        run.shared_wsf1 = 0x4000ull;
        run.shared_w2 = 0x5000ull;
        run.shared_wsf2 = 0x6000ull;
    }
    validate_dispatch_config(run, /*require_comm_table=*/false);

    std::vector<uint32_t> epochs;
    epochs.push_back(tc.first_epoch);
    for (uint32_t ep : tc.extra_epochs) epochs.push_back(ep);

    bool ok = true;
    for (size_t ridx = 0; ridx < epochs.size() && ok; ++ridx) {
        const uint32_t ep = epochs[ridx];
        run.epoch = ep;
        for (size_t i = 0; i < h_x.size(); ++i) {
            h_x[i] = static_cast<uint8_t>(((i * 13u + 7u + ep * 31u) & 0xffu));
        }
        for (size_t i = 0; i < h_sf.size(); ++i) {
            h_sf[i] = static_cast<uint8_t>(((i * 29u + 3u + ep * 17u) & 0xffu));
        }
        std::vector<uint32_t> exp_expert_rows(tc.E, 0u);
        for (uint32_t t = 0u; t < tc.T; ++t) {
            for (uint32_t p = 0u; p < tc.P; ++p) {
                const uint32_t e = tc.all_to_expert0 ? 0u : ((t + p + static_cast<uint32_t>(ridx)) % tc.E);
                h_idx[static_cast<size_t>(t) * tc.P + p] = static_cast<int64_t>(e);
                h_w[static_cast<size_t>(t) * tc.P + p] =
                    tc.fixed_alpha > 0.0f ? tc.fixed_alpha : (1.0f / static_cast<float>(tc.P));
                ++exp_expert_rows[e];
            }
        }
        ACL_CHECK(aclrtMemcpy(d_x, x_bytes, h_x.data(), x_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
        ACL_CHECK(aclrtMemcpy(d_sf, sf_bytes, h_sf.data(), sf_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
        ACL_CHECK(aclrtMemcpy(d_idx, idx_bytes, h_idx.data(), idx_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
        ACL_CHECK(aclrtMemcpy(d_w, w_bytes, h_w.data(), w_bytes, ACL_MEMCPY_HOST_TO_DEVICE));

        // Zero ONLY local_signal_zero_begin..end (preserving d_send_staging / d_recv_inbox across rounds!)
        ACL_CHECK(aclrtMemset(static_cast<uint8_t*>(d_ws) + run.regions.local_signal_zero_begin,
                              static_cast<size_t>(run.regions.local_signal_zero_bytes), 0,
                              static_cast<size_t>(run.regions.local_signal_zero_bytes)));
        if (tc.fill_x1_sf1_sentinel) {
            ACL_CHECK(aclrtMemset(static_cast<uint8_t*>(d_ws) + run.regions.x1.offset,
                                  static_cast<size_t>(run.regions.x1.bytes), kSentinelByte,
                                  static_cast<size_t>(run.regions.x1.bytes)));
            ACL_CHECK(aclrtMemset(static_cast<uint8_t*>(d_ws) + run.regions.sf1.offset,
                                  static_cast<size_t>(run.regions.sf1.bytes), kSentinelByte,
                                  static_cast<size_t>(run.regions.sf1.bytes)));
        }
        ACL_CHECK(aclrtMemcpy(d_run, sizeof(RunConfig), &run, sizeof(RunConfig), ACL_MEMCPY_HOST_TO_DEVICE));

        struct { void* run_ptr; } args{d_run};
        aclrtLaunchKernelAttr kattr{};
        kattr.id = ACL_RT_LAUNCH_KERNEL_ATTR_TIMEOUT;
        kattr.value.timeout = 10u;
        aclrtLaunchKernelCfg kcfg{&kattr, 1u};
        std::printf("[CASE-START] %s ep=%u\n", tc.name, ep);
        std::fflush(stdout);
        ACL_CHECK(aclrtLaunchKernelWithHostArgs(func_handle, kMaxAICores, stream, &kcfg, &args, sizeof(args), nullptr, 0));
        ACL_CHECK(aclrtSynchronizeStream(stream));

        // Copy back workspace regions to verify every byte
        uint32_t h_route_ready = 0u, h_d_end = 0u, h_nblocks = 0u;
        ACL_CHECK(aclrtMemcpy(&h_route_ready, 4, static_cast<uint8_t*>(d_ws) + run.regions.route_ready.offset, 4,
                              ACL_MEMCPY_DEVICE_TO_HOST));
        ACL_CHECK(aclrtMemcpy(&h_d_end, 4, static_cast<uint8_t*>(d_ws) + run.regions.d_end.offset, 4,
                              ACL_MEMCPY_DEVICE_TO_HOST));
        ACL_CHECK(aclrtMemcpy(&h_nblocks, 4, static_cast<uint8_t*>(d_ws) + run.regions.nblocks.offset, 4,
                              ACL_MEMCPY_DEVICE_TO_HOST));

        uint32_t exp_shared_blocks = (tc.F > 0u && tc.T > 0u) ? ceil_div_u32(tc.T, kBlockM) : 0u;
        uint32_t exp_routed_blocks = 0u;
        for (uint32_t e = 0u; e < tc.E; ++e) exp_routed_blocks += ceil_div_u32(exp_expert_rows[e], kBlockM);
        const uint32_t exp_total_blocks = exp_shared_blocks + exp_routed_blocks;

        VERIFY_CHECK(h_route_ready == ep, "%s ep=%u: RouteReady=%u != %u", tc.name, ep, h_route_ready, ep);
        VERIFY_CHECK(h_d_end == ep, "%s ep=%u: DEnd=%u != %u", tc.name, ep, h_d_end, ep);
        VERIFY_CHECK(h_nblocks == exp_total_blocks, "%s ep=%u: nblocks=%u != %u", tc.name, ep, h_nblocks,
                     exp_total_blocks);

        // Verify Expect[0..T-1] and ReturnMap[0..T*P-1]
        std::vector<uint32_t> h_expect(tc.T, 0u);
        std::vector<uint32_t> h_rmap(static_cast<size_t>(tc.T) * tc.P, 0u);
        if (tc.T > 0u) {
            ACL_CHECK(aclrtMemcpy(h_expect.data(), h_expect.size() * 4,
                                  static_cast<uint8_t*>(d_ws) + run.regions.expect_mask.offset, h_expect.size() * 4,
                                  ACL_MEMCPY_DEVICE_TO_HOST));
            ACL_CHECK(aclrtMemcpy(h_rmap.data(), h_rmap.size() * 4,
                                  static_cast<uint8_t*>(d_ws) + run.regions.return_map.offset, h_rmap.size() * 4,
                                  ACL_MEMCPY_DEVICE_TO_HOST));
            const uint32_t exp_mask = (tc.P == 32u) ? 0xffffffffu : ((1u << tc.P) - 1u);
            for (uint32_t t = 0u; t < tc.T; ++t) {
                VERIFY_CHECK(h_expect[t] == exp_mask, "%s ep=%u: Expect[%u]=0x%x != 0x%x", tc.name, ep, t,
                             h_expect[t], exp_mask);
                for (uint32_t p = 0u; p < tc.P; ++p) {
                    const uint32_t exp_rid = p * Tmax + t;
                    VERIFY_CHECK(h_rmap[static_cast<size_t>(t) * tc.P + p] == exp_rid,
                                 "%s ep=%u: ReturnMap[%u,%u]=%u != %u", tc.name, ep, t, p,
                                 h_rmap[static_cast<size_t>(t) * tc.P + p], exp_rid);
                }
            }
        }

        // Verify ExpertBlockCount[0..E-1]
        std::vector<ExpertBlockCountSlot> h_ebc(tc.E);
        ACL_CHECK(aclrtMemcpy(h_ebc.data(), h_ebc.size() * sizeof(ExpertBlockCountSlot),
                              static_cast<uint8_t*>(d_ws) + run.regions.expert_block_count.offset,
                              h_ebc.size() * sizeof(ExpertBlockCountSlot), ACL_MEMCPY_DEVICE_TO_HOST));
        for (uint32_t e = 0u; e < tc.E; ++e) {
            const uint32_t exp_nb = ceil_div_u32(exp_expert_rows[e], kBlockM);
            VERIFY_CHECK(h_ebc[e].count == exp_nb && h_ebc[e].ready_epoch == ep,
                         "%s ep=%u: EBC[%u]=(%u,%u) != (%u,%u)", tc.name, ep, e, h_ebc[e].count,
                         h_ebc[e].ready_epoch, exp_nb, ep);
        }

        // Verify PlanReady, XReady, BlockDesc, RowDesc, X1, SF1
        std::vector<SignalSlot> h_plan_ready(tc.B), h_x_ready(tc.B);
        std::vector<BlockSlot> h_blocks(tc.B);
        std::vector<RowDesc> h_rows(static_cast<size_t>(tc.B) * kBlockM);
        std::vector<uint8_t> h_x1(static_cast<size_t>(run.regions.x1.bytes));
        std::vector<uint8_t> h_sf1(static_cast<size_t>(run.regions.sf1.bytes));
        ACL_CHECK(aclrtMemcpy(h_plan_ready.data(), h_plan_ready.size() * sizeof(SignalSlot),
                              static_cast<uint8_t*>(d_ws) + run.regions.plan_ready.offset,
                              h_plan_ready.size() * sizeof(SignalSlot), ACL_MEMCPY_DEVICE_TO_HOST));
        ACL_CHECK(aclrtMemcpy(h_x_ready.data(), h_x_ready.size() * sizeof(SignalSlot),
                              static_cast<uint8_t*>(d_ws) + run.regions.x_ready.offset,
                              h_x_ready.size() * sizeof(SignalSlot), ACL_MEMCPY_DEVICE_TO_HOST));
        ACL_CHECK(aclrtMemcpy(h_blocks.data(), h_blocks.size() * sizeof(BlockSlot),
                              static_cast<uint8_t*>(d_ws) + run.regions.block_desc.offset,
                              h_blocks.size() * sizeof(BlockSlot), ACL_MEMCPY_DEVICE_TO_HOST));
        ACL_CHECK(aclrtMemcpy(h_rows.data(), h_rows.size() * sizeof(RowDesc),
                              static_cast<uint8_t*>(d_ws) + run.regions.row_desc.offset,
                              h_rows.size() * sizeof(RowDesc), ACL_MEMCPY_DEVICE_TO_HOST));
        ACL_CHECK(aclrtMemcpy(h_x1.data(), h_x1.size(),
                              static_cast<uint8_t*>(d_ws) + run.regions.x1.offset,
                              h_x1.size(), ACL_MEMCPY_DEVICE_TO_HOST));
        ACL_CHECK(aclrtMemcpy(h_sf1.data(), h_sf1.size(),
                              static_cast<uint8_t*>(d_ws) + run.regions.sf1.offset,
                              h_sf1.size(), ACL_MEMCPY_DEVICE_TO_HOST));

        std::vector<uint8_t> seen_tp(static_cast<size_t>(tc.T) * tc.P, 0u);
        uint32_t shared_blocks_seen = 0u;
        uint32_t shared_rows_seen = 0u;
        for (uint32_t b = 0u; b < exp_total_blocks; ++b) {
            VERIFY_CHECK(b < tc.B, "%s: b=%u >= B=%u", tc.name, b, tc.B);
            VERIFY_CHECK(h_plan_ready[b].value == 1u, "%s ep=%u: PlanReady[%u]=%u != 1", tc.name, ep, b,
                         h_plan_ready[b].value);
            VERIFY_CHECK(h_x_ready[b].value == 1u, "%s ep=%u: XReady[%u]=%u != 1", tc.name, ep, b,
                         h_x_ready[b].value);
            const BlockDesc& bd = h_blocks[b].desc;
            VERIFY_CHECK(bd.epoch == ep && bd.b == b, "%s ep=%u: Block[%u] epoch=%u b=%u", tc.name, ep, b,
                         bd.epoch, bd.b);
            VERIFY_CHECK(bd.valid >= 1u && bd.valid <= kBlockM, "%s ep=%u: Block[%u] valid=%u", tc.name, ep, b,
                         bd.valid);

            if (bd.kind == static_cast<uint32_t>(BlockKind::kShared)) {
                ++shared_blocks_seen;
                shared_rows_seen += bd.valid;
                VERIFY_CHECK(bd.expert == kNone, "%s: shared block expert=0x%x != kNone", tc.name, bd.expert);
                // MM-012: shared blocks must NOT write X1/SF1
                if (tc.fill_x1_sf1_sentinel) {
                    const size_t x1_off = static_cast<size_t>(x1_byte_offset(b, 0u, 0u, kH));
                    const size_t x1_len = static_cast<size_t>(kBlockM) * kH;
                    for (size_t i = 0; i < x1_len; ++i) {
                        VERIFY_CHECK(h_x1[x1_off + i] == kSentinelByte,
                                     "%s ep=%u: shared slot %u overwrote X1 at +%zu (got 0x%02x)", tc.name, ep, b, i,
                                     h_x1[x1_off + i]);
                    }
                    const size_t sf1_off = static_cast<size_t>(sf1_elem_offset(b, 0u, 0u, kH)) * sizeof(int16_t);
                    const size_t sf1_len = static_cast<size_t>(kBlockM) * sf_row_b;
                    for (size_t i = 0; i < sf1_len; ++i) {
                        VERIFY_CHECK(h_sf1[sf1_off + i] == kSentinelByte,
                                     "%s ep=%u: shared slot %u overwrote SF1 at +%zu (got 0x%02x)", tc.name, ep, b, i,
                                     h_sf1[sf1_off + i]);
                    }
                }
            } else {
                VERIFY_CHECK(bd.kind == static_cast<uint32_t>(BlockKind::kRouted), "%s: bad kind %u", tc.name,
                             bd.kind);
                VERIFY_CHECK(bd.expert < tc.E, "%s: bad expert %u", tc.name, bd.expert);
                for (uint32_t m = 0u; m < bd.valid; ++m) {
                    const RowDesc& rd = h_rows[static_cast<size_t>(b) * kBlockM + m];
                    VERIFY_CHECK(rd.src_rank == 0u && rd.token < tc.T && rd.topk_pos < tc.P,
                                 "%s ep=%u: bad row (%u,%u,%u)", tc.name, ep, rd.src_rank, rd.token, rd.topk_pos);
                    const size_t flat_tp = static_cast<size_t>(rd.token) * tc.P + rd.topk_pos;
                    VERIFY_CHECK(static_cast<uint32_t>(h_idx[flat_tp]) == bd.expert,
                                 "%s ep=%u: row expert mismatch", tc.name, ep);
                    VERIFY_CHECK(rd.return_id == rd.topk_pos * Tmax + rd.token,
                                 "%s ep=%u: row return_id mismatch", tc.name, ep);
                    VERIFY_CHECK(std::fabs(rd.alpha - h_w[flat_tp]) < 1e-6f,
                                 "%s ep=%u: row alpha mismatch (%f vs %f)", tc.name, ep, rd.alpha, h_w[flat_tp]);
                    VERIFY_CHECK(seen_tp[flat_tp] == 0u, "%s ep=%u: duplicate (t=%u,p=%u)", tc.name, ep, rd.token,
                                 rd.topk_pos);
                    seen_tp[flat_tp] = 1u;

                    // Byte-exact X1 and SF1 check!
                    const size_t x1_off = static_cast<size_t>(x1_byte_offset(b, m, 0u, kH));
                    const size_t src_x_off = static_cast<size_t>(rd.token) * kH;
                    VERIFY_CHECK(std::memcmp(&h_x1[x1_off], &h_x[src_x_off], kH) == 0,
                                 "%s ep=%u: X1 byte mismatch at block=%u row=%u token=%u", tc.name, ep, b, m,
                                 rd.token);

                    const size_t sf1_off = static_cast<size_t>(sf1_elem_offset(b, m, 0u, kH)) * sizeof(int16_t);
                    const size_t src_sf_off = static_cast<size_t>(rd.token) * sf_row_b;
                    VERIFY_CHECK(std::memcmp(&h_sf1[sf1_off], &h_sf[src_sf_off], sf_row_b) == 0,
                                 "%s ep=%u: SF1 byte mismatch at block=%u row=%u token=%u", tc.name, ep, b, m,
                                 rd.token);
                }
            }
        }
        VERIFY_CHECK(shared_blocks_seen == exp_shared_blocks, "%s ep=%u: shared_blocks=%u != %u", tc.name, ep,
                     shared_blocks_seen, exp_shared_blocks);
        if (tc.F > 0u) {
            VERIFY_CHECK(shared_rows_seen == tc.T, "%s ep=%u: shared_rows=%u != %u", tc.name, ep,
                         shared_rows_seen, tc.T);
        }
        for (size_t i = 0; i < seen_tp.size(); ++i) {
            VERIFY_CHECK(seen_tp[i] == 1u, "%s ep=%u: missing routed (t,p) flat=%zu", tc.name, ep, i);
        }
    }

    ACL_CHECK(aclrtFree(d_run));
    ACL_CHECK(aclrtFree(d_w));
    ACL_CHECK(aclrtFree(d_idx));
    ACL_CHECK(aclrtFree(d_sf));
    ACL_CHECK(aclrtFree(d_x));
    ACL_CHECK(aclrtFree(d_ws));
    std::printf("[VERIFY-PASS] %s (rounds=%zu)\n", tc.name, epochs.size());
    std::fflush(stdout);
    return true;
}

bool verify_b1_mock_c(aclrtBinHandle bin_handle, aclrtStream stream) {
    aclrtFuncHandle mock_func = nullptr;
    ACL_CHECK(aclrtBinaryGetFunction(bin_handle, "dispatch_snapshot_mock_c_kernel", &mock_func));

    const uint32_t N_D = 4u, T = 130u, P = 2u, E = 2u, F = 1u, B = 1u, ep = 7u;
    const uint32_t Tmax = T;
    const uint32_t sf_row_b = static_cast<uint32_t>(sf1_row_bytes(kH));

    RunConfig run{};
    run.protocol_version = kProtocolVersion;
    run.epoch = ep;
    run.shape.num_ranks = 1u;
    run.shape.rank = 0u;
    run.shape.num_experts = E;
    run.shape.num_shared_experts = F;
    run.shape.num_tokens = T;
    run.shape.num_max_tokens_per_rank = Tmax;
    run.shape.num_topk = P;
    run.shape.hidden = kH;
    run.shape.intermediate_hidden = kI;
    run.shape.num_block_slots = B;
    run.pool_map = make_pool_map(1u, N_D, 1u, 1u, 1u);

    PoolPrivateSizes priv = recommended_dispatch_private_sizes(run.shape, false);
    VERIFY_CHECK(build_region_table(run.shape, priv, run.regions), "b1_mock_c: build_region_table failed");

    const size_t x_bytes = static_cast<size_t>(Tmax) * kH;
    const size_t sf_bytes = static_cast<size_t>(Tmax) * sf_row_b;
    const size_t idx_bytes = static_cast<size_t>(Tmax) * P * sizeof(int64_t);
    const size_t w_bytes = static_cast<size_t>(Tmax) * P * sizeof(float);

    void *d_ws = nullptr, *d_x = nullptr, *d_sf = nullptr, *d_idx = nullptr, *d_w = nullptr, *d_run = nullptr;
    void *d_obs_b = nullptr, *d_obs_mis = nullptr;
    ACL_CHECK(aclrtMalloc(&d_ws, static_cast<size_t>(run.regions.total_bytes), ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&d_x, x_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&d_sf, sf_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&d_idx, idx_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&d_w, w_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&d_run, sizeof(RunConfig), ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&d_obs_b, 64, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&d_obs_mis, 64, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMemset(d_ws, static_cast<size_t>(run.regions.total_bytes), 0,
                          static_cast<size_t>(run.regions.total_bytes)));
    ACL_CHECK(aclrtMemset(d_obs_b, 64, 0, 64));
    ACL_CHECK(aclrtMemset(d_obs_mis, 64, 0, 64));

    std::vector<int64_t> h_idx(static_cast<size_t>(Tmax) * P, 0);
    std::vector<float> h_w(static_cast<size_t>(Tmax) * P, 0.5f);
    for (uint32_t t = 0u; t < T; ++t) {
        h_idx[static_cast<size_t>(t) * P + 0] = 0;
        h_idx[static_cast<size_t>(t) * P + 1] = 1;
    }
    ACL_CHECK(aclrtMemcpy(d_idx, idx_bytes, h_idx.data(), idx_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(d_w, w_bytes, h_w.data(), w_bytes, ACL_MEMCPY_HOST_TO_DEVICE));

    run.workspace_base = reinterpret_cast<uint64_t>(d_ws);
    run.workspace_bytes = run.regions.total_bytes;
    run.input_x = reinterpret_cast<uint64_t>(d_x);
    run.input_x_sf = reinterpret_cast<uint64_t>(d_sf);
    run.topk_idx = reinterpret_cast<uint64_t>(d_idx);
    run.topk_weights = reinterpret_cast<uint64_t>(d_w);
    run.wsf_l1 = 0x1000ull;
    run.wsf_l2 = 0x2000ull;
    run.shared_w1 = 0x3000ull;
    run.shared_wsf1 = 0x4000ull;
    run.shared_w2 = 0x5000ull;
    run.shared_wsf2 = 0x6000ull;
    validate_dispatch_config(run, /*require_comm_table=*/false);

    ACL_CHECK(aclrtMemcpy(d_run, sizeof(RunConfig), &run, sizeof(RunConfig), ACL_MEMCPY_HOST_TO_DEVICE));

    struct MockCArgs {
        void* run_ptr;
        void* obs_blocks;
        void* obs_mismatch;
        uint32_t delay_iters;
    } margs{d_run, d_obs_b, d_obs_mis, 200u};

    aclrtLaunchKernelAttr kattr{};
    kattr.id = ACL_RT_LAUNCH_KERNEL_ATTR_TIMEOUT;
    kattr.value.timeout = 10u;
    aclrtLaunchKernelCfg kcfg{&kattr, 1u};
    std::printf("[CASE-START] b1_mock_c_slot_reuse\n");
    std::fflush(stdout);
    ACL_CHECK(aclrtLaunchKernelWithHostArgs(mock_func, kMaxAICores, stream, &kcfg, &margs, sizeof(margs), nullptr, 0));
    ACL_CHECK(aclrtSynchronizeStream(stream));

    uint32_t h_d_end = 0u, h_nblocks = 0u, h_obs_b = 0u, h_obs_mis = 0u;
    ACL_CHECK(aclrtMemcpy(&h_d_end, 4, static_cast<uint8_t*>(d_ws) + run.regions.d_end.offset, 4,
                          ACL_MEMCPY_DEVICE_TO_HOST));
    ACL_CHECK(aclrtMemcpy(&h_nblocks, 4, static_cast<uint8_t*>(d_ws) + run.regions.nblocks.offset, 4,
                          ACL_MEMCPY_DEVICE_TO_HOST));
    ACL_CHECK(aclrtMemcpy(&h_obs_b, 4, d_obs_b, 4, ACL_MEMCPY_DEVICE_TO_HOST));
    ACL_CHECK(aclrtMemcpy(&h_obs_mis, 4, d_obs_mis, 4, ACL_MEMCPY_DEVICE_TO_HOST));

    // Shared: ceil(130/128)=2; E0: ceil(130/128)=2; E1: ceil(130/128)=2 => total=6 blocks all reusing slot 0!
    VERIFY_CHECK(h_d_end == ep, "b1_mock_c: DEnd=%u != %u", h_d_end, ep);
    VERIFY_CHECK(h_nblocks == 6u, "b1_mock_c: nblocks=%u != 6", h_nblocks);
    VERIFY_CHECK(h_obs_b == 6u, "b1_mock_c: mock C observed %u != 6 blocks", h_obs_b);
    VERIFY_CHECK(h_obs_mis == 0u, "b1_mock_c: mock C observed %u block mismatches", h_obs_mis);

    ACL_CHECK(aclrtFree(d_obs_mis));
    ACL_CHECK(aclrtFree(d_obs_b));
    ACL_CHECK(aclrtFree(d_run));
    ACL_CHECK(aclrtFree(d_w));
    ACL_CHECK(aclrtFree(d_idx));
    ACL_CHECK(aclrtFree(d_sf));
    ACL_CHECK(aclrtFree(d_x));
    ACL_CHECK(aclrtFree(d_ws));
    std::printf("[VERIFY-PASS] b1_mock_c_slot_reuse (B=1, blocks=6, mismatch=0)\n");
    std::fflush(stdout);
    return true;
}

bool run_bench_point(
    aclrtBinHandle bin_handle,
    aclrtFuncHandle func_handle,
    aclrtStream stream,
    void* d_flush,
    size_t flush_bytes,
    uint32_t N_D,
    uint32_t T,
    uint32_t P,
    uint32_t E,
    uint32_t F,
    uint32_t warmup,
    uint32_t iters,
    bool cold_l2,
    const char* trace_prefix,
    bool run_timing = true
) {
    const uint32_t Tmax = T > 0u ? T : 1u;
    const uint32_t B = E * ceil_div_u32(T * P, kBlockM) + (F > 0u ? ceil_div_u32(T, kBlockM) : 0u) + E + 4u;

    RunConfig run{};
    run.protocol_version = kProtocolVersion;
    run.epoch = 7u;
    run.shape.num_ranks = 1u;
    run.shape.rank = 0u;
    run.shape.num_experts = E;
    run.shape.num_shared_experts = F;
    run.shape.num_tokens = T;
    run.shape.num_max_tokens_per_rank = Tmax;
    run.shape.num_topk = P;
    run.shape.hidden = kH;
    run.shape.intermediate_hidden = kI;
    run.shape.num_block_slots = B;
    run.pool_map = make_pool_map(1u, N_D, 1u, 1u, 1u);

    PoolPrivateSizes priv = recommended_dispatch_private_sizes(run.shape, false);
    if (!build_region_table(run.shape, priv, run.regions)) {
        std::fprintf(stderr, "Failed to build RegionTable\n");
        return false;
    }

    const size_t x_bytes = static_cast<size_t>(Tmax) * kH;
    const size_t sf_bytes = static_cast<size_t>(Tmax) * static_cast<size_t>(sf1_row_bytes(kH));
    const size_t idx_bytes = static_cast<size_t>(Tmax) * P * sizeof(int64_t);
    const size_t w_bytes = static_cast<size_t>(Tmax) * P * sizeof(float);

    void *d_ws = nullptr, *d_x = nullptr, *d_sf = nullptr, *d_idx = nullptr, *d_w = nullptr, *d_run = nullptr;
    ACL_CHECK(aclrtMalloc(&d_ws, static_cast<size_t>(run.regions.total_bytes), ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&d_x, x_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&d_sf, sf_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&d_idx, idx_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&d_w, w_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&d_run, sizeof(RunConfig), ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMemset(d_ws, static_cast<size_t>(run.regions.total_bytes), 0,
                          static_cast<size_t>(run.regions.total_bytes)));

    std::vector<uint8_t> h_x(x_bytes);
    std::vector<int16_t> h_sf(sf_bytes / sizeof(int16_t));
    std::vector<int64_t> h_idx(static_cast<size_t>(Tmax) * P, -1);
    std::vector<float> h_w(static_cast<size_t>(Tmax) * P, 0.0f);
    for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = static_cast<uint8_t>((i * 13u + 7u) & 0xffu);
    for (size_t i = 0; i < h_sf.size(); ++i) h_sf[i] = static_cast<int16_t>(0x7f7f);
    for (uint32_t t = 0u; t < T; ++t) {
        for (uint32_t p = 0u; p < P; ++p) {
            h_idx[static_cast<size_t>(t) * P + p] = static_cast<int64_t>((t + p) % E);
            h_w[static_cast<size_t>(t) * P + p] = 1.0f / static_cast<float>(P);
        }
    }
    ACL_CHECK(aclrtMemcpy(d_x, x_bytes, h_x.data(), x_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(d_sf, sf_bytes, h_sf.data(), sf_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(d_idx, idx_bytes, h_idx.data(), idx_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(d_w, w_bytes, h_w.data(), w_bytes, ACL_MEMCPY_HOST_TO_DEVICE));

    run.workspace_base = reinterpret_cast<uint64_t>(d_ws);
    run.workspace_bytes = run.regions.total_bytes;
    run.input_x = reinterpret_cast<uint64_t>(d_x);
    run.input_x_sf = reinterpret_cast<uint64_t>(d_sf);
    run.topk_idx = reinterpret_cast<uint64_t>(d_idx);
    run.topk_weights = reinterpret_cast<uint64_t>(d_w);
    run.wsf_l1 = 0x1000ull;
    run.wsf_l2 = 0x2000ull;
    if (F > 0u) {
        run.shared_w1 = 0x3000ull;
        run.shared_wsf1 = 0x4000ull;
        run.shared_w2 = 0x5000ull;
        run.shared_wsf2 = 0x6000ull;
    }
    validate_dispatch_config(run, /*require_comm_table=*/false);

    const uint32_t block_dim = kMaxAICores;
    auto launch_one = [&](uint32_t ep) {
        run.epoch = ep;
        ACL_CHECK(aclrtMemset(static_cast<uint8_t*>(d_ws) + run.regions.local_signal_zero_begin,
                              static_cast<size_t>(run.regions.local_signal_zero_bytes), 0,
                              static_cast<size_t>(run.regions.local_signal_zero_bytes)));
        ACL_CHECK(aclrtMemcpy(d_run, sizeof(RunConfig), &run, sizeof(RunConfig), ACL_MEMCPY_HOST_TO_DEVICE));
        struct { void* run_ptr; } args{d_run};
        aclrtLaunchKernelAttr kattr{};
        kattr.id = ACL_RT_LAUNCH_KERNEL_ATTR_TIMEOUT;
        kattr.value.timeout = 10u;
        aclrtLaunchKernelCfg kcfg{&kattr, 1u};
        ACL_CHECK(aclrtLaunchKernelWithHostArgs(func_handle, block_dim, stream, &kcfg, &args, sizeof(args), nullptr, 0));
        ACL_CHECK(aclrtSynchronizeStream(stream));
    };

    uint32_t ep = 100u;
    if (run_timing) {
        launch_one(7u);
        uint32_t h_d_end = 0u, h_nblocks = 0u, h_route_ready = 0u;
        ACL_CHECK(aclrtMemcpy(&h_d_end, sizeof(uint32_t),
                              static_cast<uint8_t*>(d_ws) + run.regions.d_end.offset,
                              sizeof(uint32_t), ACL_MEMCPY_DEVICE_TO_HOST));
        ACL_CHECK(aclrtMemcpy(&h_nblocks, sizeof(uint32_t),
                              static_cast<uint8_t*>(d_ws) + run.regions.nblocks.offset,
                              sizeof(uint32_t), ACL_MEMCPY_DEVICE_TO_HOST));
        ACL_CHECK(aclrtMemcpy(&h_route_ready, sizeof(uint32_t),
                              static_cast<uint8_t*>(d_ws) + run.regions.route_ready.offset,
                              sizeof(uint32_t), ACL_MEMCPY_DEVICE_TO_HOST));
        if (h_route_ready != 7u || h_d_end != 7u) {
            std::fprintf(stderr, "FAIL: RouteReady=%u DEnd=%u (expected 7)\n", h_route_ready, h_d_end);
            return false;
        }

        aclrtEvent ev_start = nullptr, ev_end = nullptr;
        ACL_CHECK(aclrtCreateEvent(&ev_start));
        ACL_CHECK(aclrtCreateEvent(&ev_end));

        for (uint32_t w = 0u; w < warmup; ++w) launch_one(ep++);

        std::vector<double> ev_us_list, wall_us_list;
        ev_us_list.reserve(iters);
        wall_us_list.reserve(iters);
        for (uint32_t it = 0u; it < iters; ++it) {
            run.epoch = ep++;
            ACL_CHECK(aclrtMemset(static_cast<uint8_t*>(d_ws) + run.regions.local_signal_zero_begin,
                                  static_cast<size_t>(run.regions.local_signal_zero_bytes), 0,
                                  static_cast<size_t>(run.regions.local_signal_zero_bytes)));
            ACL_CHECK(aclrtMemcpy(d_run, sizeof(RunConfig), &run, sizeof(RunConfig), ACL_MEMCPY_HOST_TO_DEVICE));
            if (cold_l2 && d_flush != nullptr) {
                ACL_CHECK(aclrtMemsetAsync(d_flush, flush_bytes, static_cast<int32_t>(it & 0xffu), flush_bytes, stream));
                ACL_CHECK(aclrtSynchronizeStream(stream));
            }
            struct { void* run_ptr; } args{d_run};
            aclrtLaunchKernelAttr kattr{};
            kattr.id = ACL_RT_LAUNCH_KERNEL_ATTR_TIMEOUT;
            kattr.value.timeout = 10u;
            aclrtLaunchKernelCfg kcfg{&kattr, 1u};
            const auto t0 = std::chrono::steady_clock::now();
            ACL_CHECK(aclrtRecordEvent(ev_start, stream));
            ACL_CHECK(aclrtLaunchKernelWithHostArgs(func_handle, block_dim, stream, &kcfg, &args, sizeof(args), nullptr, 0));
            ACL_CHECK(aclrtRecordEvent(ev_end, stream));
            ACL_CHECK(aclrtSynchronizeStream(stream));
            const auto t1 = std::chrono::steady_clock::now();
            float ms = 0.0f;
            ACL_CHECK(aclrtEventElapsedTime(&ms, ev_start, ev_end));
            ev_us_list.push_back(static_cast<double>(ms) * 1000.0);
            wall_us_list.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
        std::sort(ev_us_list.begin(), ev_us_list.end());
        std::sort(wall_us_list.begin(), wall_us_list.end());
        double ev_sum = 0.0;
        for (double v : ev_us_list) ev_sum += v;
        std::printf("[%s] N_D=%u T=%u P=%u E=%u F=%u nblocks=%u warmup=%u iters=%u ev_mean=%.2f ev_p50=%.2f ev_p95=%.2f wall_p50=%.2f us\n",
                    cold_l2 ? "BENCH-COLD" : "BENCH-HOT",
                    N_D, T, P, E, F, h_nblocks, warmup, iters,
                    ev_sum / iters, ev_us_list[iters / 2], ev_us_list[static_cast<size_t>(iters * 0.95)],
                    wall_us_list[iters / 2]);
        std::fflush(stdout);

        ACL_CHECK(aclrtDestroyEvent(ev_end));
        ACL_CHECK(aclrtDestroyEvent(ev_start));
    }

    if (trace_prefix != nullptr) {
        aclrtFuncHandle traced_func = nullptr;
        ACL_CHECK(aclrtBinaryGetFunction(bin_handle, "dispatch_snapshot_traced_kernel", &traced_func));
        for (uint32_t w = 0u; w < warmup; ++w) launch_one(ep++);
        const uint32_t lane_cap = kDefaultTraceLaneCapacity;
        const size_t tbytes = static_cast<size_t>(trace_buffer_bytes(N_D, lane_cap));
        void* d_trace = nullptr;
        ACL_CHECK(aclrtMalloc(&d_trace, tbytes, ACL_MEM_MALLOC_HUGE_FIRST));
        ACL_CHECK(aclrtMemset(d_trace, tbytes, 0, tbytes));

        run.epoch = ep++;
        ACL_CHECK(aclrtMemset(static_cast<uint8_t*>(d_ws) + run.regions.local_signal_zero_begin,
                              static_cast<size_t>(run.regions.local_signal_zero_bytes), 0,
                              static_cast<size_t>(run.regions.local_signal_zero_bytes)));
        ACL_CHECK(aclrtMemcpy(d_run, sizeof(RunConfig), &run, sizeof(RunConfig), ACL_MEMCPY_HOST_TO_DEVICE));
        if (cold_l2 && d_flush != nullptr) {
            ACL_CHECK(aclrtMemsetAsync(d_flush, flush_bytes, 0x55, flush_bytes, stream));
            ACL_CHECK(aclrtSynchronizeStream(stream));
        }
        struct TracedArgs {
            void* run_ptr;
            void* trace_buf;
            uint32_t cap;
        } targs{d_run, d_trace, lane_cap};
        aclrtLaunchKernelAttr kattr{};
        kattr.id = ACL_RT_LAUNCH_KERNEL_ATTR_TIMEOUT;
        kattr.value.timeout = 10u;
        aclrtLaunchKernelCfg kcfg{&kattr, 1u};
        ACL_CHECK(aclrtLaunchKernelWithHostArgs(traced_func, block_dim, stream, &kcfg, &targs, sizeof(targs), nullptr, 0));
        ACL_CHECK(aclrtSynchronizeStream(stream));

        std::vector<uint64_t> h_trace(tbytes / sizeof(uint64_t), 0u);
        ACL_CHECK(aclrtMemcpy(h_trace.data(), tbytes, d_trace, tbytes, ACL_MEMCPY_DEVICE_TO_HOST));
        const auto tsum = summarize_dispatch_trace(h_trace.data(), N_D, lane_cap);
        std::printf("[TRACE-TAG] %s (N_D=%u T=%u %s)\n", trace_prefix, N_D, T, cold_l2 ? "COLD" : "HOT");
        print_dispatch_trace_summary(tsum);
        std::fflush(stdout);

        std::string bin_out = std::string(trace_prefix) + ".bin";
        if (FILE* fp = std::fopen(bin_out.c_str(), "wb")) {
            std::fwrite(h_trace.data(), 1, tbytes, fp);
            std::fclose(fp);
        }
        std::string json_out = std::string(trace_prefix) + ".chrome.json";
        export_dispatch_chrome_trace_json(h_trace.data(), N_D, lane_cap, json_out.c_str());
        ACL_CHECK(aclrtFree(d_trace));
    }

    ACL_CHECK(aclrtFree(d_run));
    ACL_CHECK(aclrtFree(d_w));
    ACL_CHECK(aclrtFree(d_idx));
    ACL_CHECK(aclrtFree(d_sf));
    ACL_CHECK(aclrtFree(d_x));
    ACL_CHECK(aclrtFree(d_ws));
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr,
                     "Usage:\n"
                     "  %s <dispatch_snapshot.o> --verify [device_id=0]\n"
                     "  %s <dispatch_snapshot.o> --sweep [device_id=0] [trace_dir]\n"
                     "  %s <dispatch_snapshot.o> [device_id=0] [N_D=8] [T=256] [P=6] [E=6] [F=1] [warmup=5] [iters=20] [trace_prefix] [--cold-l2]\n",
                     argv[0], argv[0], argv[0]);
        return 1;
    }

    const char* bin_path = argv[1];
    const bool verify_suite = (argc > 2 && std::strcmp(argv[2], "--verify") == 0);
    const bool sweep_suite = (argc > 2 && std::strcmp(argv[2], "--sweep") == 0);

    if (verify_suite || sweep_suite) {
        const int device_id = argc > 3 ? std::atoi(argv[3]) : 0;
        const char* trace_dir = (sweep_suite && argc > 4 && std::strlen(argv[4]) > 0) ? argv[4] : nullptr;
        ACL_CHECK(aclInit(nullptr));
        ACL_CHECK(aclrtSetDevice(device_id));
        aclrtStream stream = nullptr;
        ACL_CHECK(aclrtCreateStream(&stream));
        aclrtBinHandle bin_handle = nullptr;
        aclrtFuncHandle func_handle = nullptr;
        ACL_CHECK(aclrtBinaryLoadFromFile(bin_path, nullptr, &bin_handle));
        ACL_CHECK(aclrtBinaryGetFunction(bin_handle, "dispatch_snapshot_kernel", &func_handle));

        const std::vector<SingleCardCase> cases = {
            {"case1_common_acceptance_T1_E1_P1_F0_B1", 1u, 1u, 1u, 1u, 0u, 1u, 7u, true, 0.5f, false, {}},
            {"case2_main_shape_T256_P6_E6_F1_sentinel", 8u, 256u, 6u, 6u, 1u, 32u, 7u, false, 0.0f, true, {}},
            {"case3_shared_F2_zero_copy_sentinel", 8u, 128u, 4u, 4u, 2u, 16u, 7u, false, 0.0f, true, {}},
            {"case4_tail_T129_and_empty_experts", 8u, 129u, 1u, 6u, 1u, 8u, 7u, true, 0.5f, true, {}},
            {"case5_multi_round_reuse_ep7_12_19", 8u, 130u, 6u, 6u, 1u, 24u, 7u, false, 0.0f, true, {12u, 19u}},
        };

        bool all_ok = true;
        for (const auto& tc : cases) {
            if (!verify_single_card_case(func_handle, stream, tc)) {
                all_ok = false;
                break;
            }
        }
        if (all_ok) {
            all_ok = verify_b1_mock_c(bin_handle, stream);
        }
        if (all_ok) {
            std::printf("[VERIFY-SUITE] ALL_6_CASES_PASS\n");
            std::fflush(stdout);
        }

        if (all_ok && sweep_suite) {
            void* d_flush = nullptr;
            constexpr size_t kFlushBytes = 256ull * 1024ull * 1024ull;
            ACL_CHECK(aclrtMalloc(&d_flush, kFlushBytes, ACL_MEM_MALLOC_HUGE_FIRST));

            const uint32_t nd_list[] = {4u, 8u, 12u, 16u};
            for (uint32_t nd : nd_list) {
                all_ok &= run_bench_point(bin_handle, func_handle, stream, d_flush, kFlushBytes,
                                          nd, 256u, 6u, 6u, 1u, 10u, 30u, false, nullptr);
                all_ok &= run_bench_point(bin_handle, func_handle, stream, d_flush, kFlushBytes,
                                          nd, 256u, 6u, 6u, 1u, 10u, 30u, true, nullptr);
            }
            const uint32_t t_list[] = {64u, 128u, 512u, 1024u};
            for (uint32_t t : t_list) {
                all_ok &= run_bench_point(bin_handle, func_handle, stream, d_flush, kFlushBytes,
                                          8u, t, 6u, 6u, 1u, 10u, 30u, false, nullptr);
                all_ok &= run_bench_point(bin_handle, func_handle, stream, d_flush, kFlushBytes,
                                          8u, t, 6u, 6u, 1u, 10u, 30u, true, nullptr);
            }
            if (trace_dir != nullptr && all_ok) {
                const std::string td(trace_dir);
                const std::string p1 = td + "/trace_t256_nd8_hot";
                const std::string p2 = td + "/trace_t256_nd8_cold";
                const std::string p3 = td + "/trace_t1024_nd8_hot";
                const std::string p4 = td + "/trace_t1024_nd8_cold";
                all_ok &= run_bench_point(bin_handle, func_handle, stream, d_flush, kFlushBytes,
                                          8u, 256u, 6u, 6u, 1u, 5u, 0u, false, p1.c_str(), false);
                all_ok &= run_bench_point(bin_handle, func_handle, stream, d_flush, kFlushBytes,
                                          8u, 256u, 6u, 6u, 1u, 5u, 0u, true, p2.c_str(), false);
                all_ok &= run_bench_point(bin_handle, func_handle, stream, d_flush, kFlushBytes,
                                          8u, 1024u, 6u, 6u, 1u, 5u, 0u, false, p3.c_str(), false);
                all_ok &= run_bench_point(bin_handle, func_handle, stream, d_flush, kFlushBytes,
                                          8u, 1024u, 6u, 6u, 1u, 5u, 0u, true, p4.c_str(), false);
            }
            ACL_CHECK(aclrtFree(d_flush));
        }

        ACL_CHECK(aclrtDestroyStream(stream));
        ACL_CHECK(aclrtResetDevice(device_id));
        ACL_CHECK(aclFinalize());
        return all_ok ? 0 : 1;
    }

    bool cold_l2 = false;
    std::vector<const char*> pos_args;
    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cold-l2") == 0) {
            cold_l2 = true;
        } else {
            pos_args.push_back(argv[i]);
        }
    }

    const int device_id = pos_args.size() > 0 ? std::atoi(pos_args[0]) : 0;
    const uint32_t N_D = pos_args.size() > 1 ? static_cast<uint32_t>(std::atoi(pos_args[1])) : 8u;
    const uint32_t T = pos_args.size() > 2 ? static_cast<uint32_t>(std::atoi(pos_args[2])) : 256u;
    const uint32_t P = pos_args.size() > 3 ? static_cast<uint32_t>(std::atoi(pos_args[3])) : 6u;
    const uint32_t E = pos_args.size() > 4 ? static_cast<uint32_t>(std::atoi(pos_args[4])) : 6u;
    const uint32_t F = pos_args.size() > 5 ? static_cast<uint32_t>(std::atoi(pos_args[5])) : 1u;
    const uint32_t warmup = pos_args.size() > 6 ? static_cast<uint32_t>(std::atoi(pos_args[6])) : 5u;
    const uint32_t iters = pos_args.size() > 7 ? static_cast<uint32_t>(std::atoi(pos_args[7])) : 20u;
    const char* trace_prefix = (pos_args.size() > 8 && std::strlen(pos_args[8]) > 0 && std::strcmp(pos_args[8], "-") != 0)
                                   ? pos_args[8]
                                   : nullptr;

    const uint32_t Tmax = T > 0u ? T : 1u;
    const uint32_t B = E * ceil_div_u32(T * P, kBlockM) + (F > 0u ? ceil_div_u32(T, kBlockM) : 0u) + E + 4u;

    ACL_CHECK(aclInit(nullptr));
    ACL_CHECK(aclrtSetDevice(device_id));
    aclrtStream stream = nullptr;
    ACL_CHECK(aclrtCreateStream(&stream));

    aclrtBinHandle bin_handle = nullptr;
    aclrtFuncHandle func_handle = nullptr;
    ACL_CHECK(aclrtBinaryLoadFromFile(bin_path, nullptr, &bin_handle));
    ACL_CHECK(aclrtBinaryGetFunction(bin_handle, "dispatch_snapshot_kernel", &func_handle));

    RunConfig run{};
    run.protocol_version = kProtocolVersion;
    run.epoch = 7u;
    run.shape.num_ranks = 1u;
    run.shape.rank = 0u;
    run.shape.num_experts = E;
    run.shape.num_shared_experts = F;
    run.shape.num_tokens = T;
    run.shape.num_max_tokens_per_rank = Tmax;
    run.shape.num_topk = P;
    run.shape.hidden = kH;
    run.shape.intermediate_hidden = kI;
    run.shape.num_block_slots = B;
    run.pool_map = make_pool_map(1u, N_D, 1u, 1u, 1u);

    PoolPrivateSizes priv = recommended_dispatch_private_sizes(run.shape, false);
    if (!build_region_table(run.shape, priv, run.regions)) {
        std::fprintf(stderr, "Failed to build RegionTable\n");
        return 1;
    }

    const size_t x_bytes = static_cast<size_t>(Tmax) * kH;
    const size_t sf_bytes = static_cast<size_t>(Tmax) * static_cast<size_t>(sf1_row_bytes(kH));
    const size_t idx_bytes = static_cast<size_t>(Tmax) * P * sizeof(int64_t);
    const size_t w_bytes = static_cast<size_t>(Tmax) * P * sizeof(float);

    void *d_ws = nullptr, *d_x = nullptr, *d_sf = nullptr, *d_idx = nullptr, *d_w = nullptr, *d_run = nullptr;
    ACL_CHECK(aclrtMalloc(&d_ws, static_cast<size_t>(run.regions.total_bytes), ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&d_x, x_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&d_sf, sf_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&d_idx, idx_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&d_w, w_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&d_run, sizeof(RunConfig), ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMemset(d_ws, static_cast<size_t>(run.regions.total_bytes), 0,
                          static_cast<size_t>(run.regions.total_bytes)));

    void* d_flush = nullptr;
    constexpr size_t kFlushBytes = 256ull * 1024ull * 1024ull;  // 2x 128 MiB A5 L2
    if (cold_l2) {
        ACL_CHECK(aclrtMalloc(&d_flush, kFlushBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    }

    std::vector<uint8_t> h_x(x_bytes);
    std::vector<int16_t> h_sf(sf_bytes / sizeof(int16_t));
    std::vector<int64_t> h_idx(static_cast<size_t>(Tmax) * P, -1);
    std::vector<float> h_w(static_cast<size_t>(Tmax) * P, 0.0f);
    for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = static_cast<uint8_t>((i * 13u + 7u) & 0xffu);
    for (size_t i = 0; i < h_sf.size(); ++i) h_sf[i] = static_cast<int16_t>(0x7f7f);
    for (uint32_t t = 0u; t < T; ++t) {
        for (uint32_t p = 0u; p < P; ++p) {
            h_idx[static_cast<size_t>(t) * P + p] = static_cast<int64_t>((t + p) % E);
            h_w[static_cast<size_t>(t) * P + p] = 1.0f / static_cast<float>(P);
        }
    }
    ACL_CHECK(aclrtMemcpy(d_x, x_bytes, h_x.data(), x_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(d_sf, sf_bytes, h_sf.data(), sf_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(d_idx, idx_bytes, h_idx.data(), idx_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(d_w, w_bytes, h_w.data(), w_bytes, ACL_MEMCPY_HOST_TO_DEVICE));

    run.workspace_base = reinterpret_cast<uint64_t>(d_ws);
    run.workspace_bytes = run.regions.total_bytes;
    run.input_x = reinterpret_cast<uint64_t>(d_x);
    run.input_x_sf = reinterpret_cast<uint64_t>(d_sf);
    run.topk_idx = reinterpret_cast<uint64_t>(d_idx);
    run.topk_weights = reinterpret_cast<uint64_t>(d_w);
    run.wsf_l1 = 0x1000ull;
    run.wsf_l2 = 0x2000ull;
    if (F > 0u) {
        run.shared_w1 = 0x3000ull;
        run.shared_wsf1 = 0x4000ull;
        run.shared_w2 = 0x5000ull;
        run.shared_wsf2 = 0x6000ull;
    }
    validate_dispatch_config(run, /*require_comm_table=*/false);

    const uint32_t block_dim = kMaxAICores;
    auto launch_one = [&](uint32_t ep) {
        run.epoch = ep;
        ACL_CHECK(aclrtMemset(static_cast<uint8_t*>(d_ws) + run.regions.local_signal_zero_begin,
                              static_cast<size_t>(run.regions.local_signal_zero_bytes), 0,
                              static_cast<size_t>(run.regions.local_signal_zero_bytes)));
        ACL_CHECK(aclrtMemcpy(d_run, sizeof(RunConfig), &run, sizeof(RunConfig), ACL_MEMCPY_HOST_TO_DEVICE));
        struct { void* run_ptr; } args{d_run};
        aclrtLaunchKernelAttr kattr{};
        kattr.id = ACL_RT_LAUNCH_KERNEL_ATTR_TIMEOUT;
        kattr.value.timeout = 10u;
        aclrtLaunchKernelCfg kcfg{&kattr, 1u};
        ACL_CHECK(aclrtLaunchKernelWithHostArgs(func_handle, block_dim, stream, &kcfg, &args, sizeof(args), nullptr, 0));
        ACL_CHECK(aclrtSynchronizeStream(stream));
    };

    launch_one(7u);
    uint32_t h_d_end = 0u, h_nblocks = 0u, h_route_ready = 0u;
    ACL_CHECK(aclrtMemcpy(&h_d_end, sizeof(uint32_t),
                          static_cast<uint8_t*>(d_ws) + run.regions.d_end.offset,
                          sizeof(uint32_t), ACL_MEMCPY_DEVICE_TO_HOST));
    ACL_CHECK(aclrtMemcpy(&h_nblocks, sizeof(uint32_t),
                          static_cast<uint8_t*>(d_ws) + run.regions.nblocks.offset,
                          sizeof(uint32_t), ACL_MEMCPY_DEVICE_TO_HOST));
    ACL_CHECK(aclrtMemcpy(&h_route_ready, sizeof(uint32_t),
                          static_cast<uint8_t*>(d_ws) + run.regions.route_ready.offset,
                          sizeof(uint32_t), ACL_MEMCPY_DEVICE_TO_HOST));
    std::printf("[VERIFY] R=1 N_D=%u T=%u P=%u E=%u F=%u B=%u -> RouteReady=%u DEnd=%u nblocks=%u\n",
                N_D, T, P, E, F, B, h_route_ready, h_d_end, h_nblocks);
    if (h_route_ready != 7u || h_d_end != 7u) {
        std::fprintf(stderr, "FAIL: RouteReady=%u DEnd=%u (expected 7)\n", h_route_ready, h_d_end);
        return 1;
    }

    aclrtEvent ev_start = nullptr, ev_end = nullptr;
    ACL_CHECK(aclrtCreateEvent(&ev_start));
    ACL_CHECK(aclrtCreateEvent(&ev_end));

    uint32_t ep = 100u;
    for (uint32_t w = 0u; w < warmup; ++w) launch_one(ep++);

    std::vector<double> ev_us_list, wall_us_list;
    ev_us_list.reserve(iters);
    wall_us_list.reserve(iters);
    for (uint32_t it = 0u; it < iters; ++it) {
        run.epoch = ep++;
        ACL_CHECK(aclrtMemset(static_cast<uint8_t*>(d_ws) + run.regions.local_signal_zero_begin,
                              static_cast<size_t>(run.regions.local_signal_zero_bytes), 0,
                              static_cast<size_t>(run.regions.local_signal_zero_bytes)));
        ACL_CHECK(aclrtMemcpy(d_run, sizeof(RunConfig), &run, sizeof(RunConfig), ACL_MEMCPY_HOST_TO_DEVICE));
        if (cold_l2) {
            ACL_CHECK(aclrtMemsetAsync(d_flush, kFlushBytes, static_cast<int32_t>(it & 0xffu), kFlushBytes, stream));
            ACL_CHECK(aclrtSynchronizeStream(stream));
        }
        struct { void* run_ptr; } args{d_run};
        aclrtLaunchKernelAttr kattr{};
        kattr.id = ACL_RT_LAUNCH_KERNEL_ATTR_TIMEOUT;
        kattr.value.timeout = 10u;
        aclrtLaunchKernelCfg kcfg{&kattr, 1u};
        const auto t0 = std::chrono::steady_clock::now();
        ACL_CHECK(aclrtRecordEvent(ev_start, stream));
        ACL_CHECK(aclrtLaunchKernelWithHostArgs(func_handle, block_dim, stream, &kcfg, &args, sizeof(args), nullptr, 0));
        ACL_CHECK(aclrtRecordEvent(ev_end, stream));
        ACL_CHECK(aclrtSynchronizeStream(stream));
        const auto t1 = std::chrono::steady_clock::now();
        float ms = 0.0f;
        ACL_CHECK(aclrtEventElapsedTime(&ms, ev_start, ev_end));
        ev_us_list.push_back(static_cast<double>(ms) * 1000.0);
        wall_us_list.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    std::sort(ev_us_list.begin(), ev_us_list.end());
    std::sort(wall_us_list.begin(), wall_us_list.end());
    double ev_sum = 0.0, wall_sum = 0.0;
    for (double v : ev_us_list) ev_sum += v;
    for (double v : wall_us_list) wall_sum += v;
    std::printf("[%s] N_D=%u T=%u P=%u E=%u F=%u warmup=%u iters=%u ev_mean=%.2f ev_p50=%.2f ev_p95=%.2f wall_p50=%.2f us\n",
                cold_l2 ? "BENCH-COLD" : "BENCH-HOT",
                N_D, T, P, E, F, warmup, iters,
                ev_sum / iters, ev_us_list[iters / 2], ev_us_list[static_cast<size_t>(iters * 0.95)],
                wall_us_list[iters / 2]);

    ACL_CHECK(aclrtDestroyEvent(ev_end));
    ACL_CHECK(aclrtDestroyEvent(ev_start));

    if (trace_prefix != nullptr) {
        aclrtFuncHandle traced_func = nullptr;
        ACL_CHECK(aclrtBinaryGetFunction(bin_handle, "dispatch_snapshot_traced_kernel", &traced_func));
        const uint32_t lane_cap = kDefaultTraceLaneCapacity;
        const size_t tbytes = static_cast<size_t>(trace_buffer_bytes(N_D, lane_cap));
        void* d_trace = nullptr;
        ACL_CHECK(aclrtMalloc(&d_trace, tbytes, ACL_MEM_MALLOC_HUGE_FIRST));
        ACL_CHECK(aclrtMemset(d_trace, tbytes, 0, tbytes));

        run.epoch = ep++;
        ACL_CHECK(aclrtMemset(static_cast<uint8_t*>(d_ws) + run.regions.local_signal_zero_begin,
                              static_cast<size_t>(run.regions.local_signal_zero_bytes), 0,
                              static_cast<size_t>(run.regions.local_signal_zero_bytes)));
        ACL_CHECK(aclrtMemcpy(d_run, sizeof(RunConfig), &run, sizeof(RunConfig), ACL_MEMCPY_HOST_TO_DEVICE));
        if (cold_l2) {
            ACL_CHECK(aclrtMemsetAsync(d_flush, kFlushBytes, 0x55, kFlushBytes, stream));
            ACL_CHECK(aclrtSynchronizeStream(stream));
        }
        struct TracedArgs {
            void* run_ptr;
            void* trace_buf;
            uint32_t cap;
        } targs{d_run, d_trace, lane_cap};
        aclrtLaunchKernelAttr kattr{};
        kattr.id = ACL_RT_LAUNCH_KERNEL_ATTR_TIMEOUT;
        kattr.value.timeout = 10u;
        aclrtLaunchKernelCfg kcfg{&kattr, 1u};
        ACL_CHECK(aclrtLaunchKernelWithHostArgs(traced_func, block_dim, stream, &kcfg, &targs, sizeof(targs), nullptr, 0));
        ACL_CHECK(aclrtSynchronizeStream(stream));

        std::vector<uint64_t> h_trace(tbytes / sizeof(uint64_t), 0u);
        ACL_CHECK(aclrtMemcpy(h_trace.data(), tbytes, d_trace, tbytes, ACL_MEMCPY_DEVICE_TO_HOST));
        const auto tsum = summarize_dispatch_trace(h_trace.data(), N_D, lane_cap);
        print_dispatch_trace_summary(tsum);

        std::string bin_out = std::string(trace_prefix) + ".bin";
        if (FILE* fp = std::fopen(bin_out.c_str(), "wb")) {
            std::fwrite(h_trace.data(), 1, tbytes, fp);
            std::fclose(fp);
        }
        std::string json_out = std::string(trace_prefix) + ".chrome.json";
        export_dispatch_chrome_trace_json(h_trace.data(), N_D, lane_cap, json_out.c_str());
        ACL_CHECK(aclrtFree(d_trace));
    }

    if (d_flush != nullptr) ACL_CHECK(aclrtFree(d_flush));
    ACL_CHECK(aclrtFree(d_run));
    ACL_CHECK(aclrtFree(d_w));
    ACL_CHECK(aclrtFree(d_idx));
    ACL_CHECK(aclrtFree(d_sf));
    ACL_CHECK(aclrtFree(d_x));
    ACL_CHECK(aclrtFree(d_ws));
    ACL_CHECK(aclrtDestroyStream(stream));
    ACL_CHECK(aclrtResetDevice(device_id));
    ACL_CHECK(aclFinalize());
    return 0;
}
