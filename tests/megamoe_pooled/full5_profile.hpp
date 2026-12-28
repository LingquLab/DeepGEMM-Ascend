#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// Shared Host + Device POD layout for unified 5-pool (D+W+G+S+C) hardware cycle
// profiling on Ascend A5 (dav-3510, 1000 cycles/us).
//
// Zero overhead when --profile 0 (normal megamoe_pooled_full5_stage4 binary is
// used untouched). When --profile 1, megamoe_pooled_full5_stage4_profiled writes:
//   - Per-worker entry/exit envelope for all 96 cores across all 5 pools
//   - Pool D: full DispatchTrace (external HBM buffer, zero symmetric memory cost)
//   - Pool W: w_private WorkerTimingSlot (begin/end/expanded_bytes/expand_cycles/first_ready/last_ready)
//   - Pool G: built-in 32-AIC GmmTraceBuffer (GMM1/GMM2/Shared/ActWait/Mte2Retire/FixSync)
//   - Pool S: per-worker active compute cycles & slice count
//   - Pool C: built-in LightRecord 9-stage milestones (entry..first_send..data_done..notify_done..first_reduce..reduce_done..c_end..exit)

#include <cstdint>

#include <deep_gemm/megamoe_pooled/common.hpp>
#include <deep_gemm/megamoe_pooled/dispatch/trace.hpp>
#include <deep_gemm/megamoe_pooled/weights/config.hpp>
#include <deep_gemm/megamoe_pooled/gmm/gmm_kernel.hpp>
#include <deep_gemm/megamoe_pooled/swiglu/swiglu_scheduler.hpp>

#ifndef DEEP_GEMM_COMBINE_TRACE_LIGHT
#define DEEP_GEMM_COMBINE_TRACE_LIGHT 1
#endif
#include "combine_trace.hpp"

namespace full5_profile {

namespace p = deep_gemm::megamoe_pooled;
namespace d = p::dispatch;

inline constexpr uint32_t kMaxProfileWorkersPerPool = p::kMaxAIVCores;  // 64
inline constexpr uint32_t kDispatchTraceLaneCap = 1024u;
inline constexpr uint32_t kDispatchTraceMaxLanes = 32u;  // covers up to 32 D AIVs
inline constexpr uint64_t kDispatchTraceWords =
    static_cast<uint64_t>(kDispatchTraceMaxLanes) * d::trace_lane_stride_words(kDispatchTraceLaneCap);

struct alignas(128) WorkerEnvelope {
    uint64_t entry_cycle;
    uint64_t exit_cycle;
    uint64_t first_active_cycle;
    uint64_t last_active_cycle;
    uint64_t active_cycles;
    uint64_t work_units;
    uint32_t pool_id;
    uint32_t worker_id;
    uint32_t epoch;
    uint32_t valid;
    uint64_t reserved[8];
};
static_assert(sizeof(WorkerEnvelope) == 128u);

struct alignas(128) Full5ProfileBuffer {
    WorkerEnvelope env[p::kNumPools][kMaxProfileWorkersPerPool];
    pooled_combine_trace::LightRecord combine_light[kMaxProfileWorkersPerPool];
    p::weights::WeightsTraceBuffer weights_trace;
    p::swiglu::SwigluTraceBuffer swiglu_trace;
    p::GmmTraceBuffer gmm_trace;
    alignas(128) uint64_t dispatch_trace[kDispatchTraceWords];
};

// Compact cross-rank summary POD gathered onto rank 0 via HostAllGatherTimeout.
struct RankProfileSummary {
    uint32_t rank;
    uint32_t epoch;
    uint32_t num_d, num_w, num_g, num_s, num_c;
    uint32_t pad0;

    // Overall kernel span (cycles -> us = cycles / 1000.0)
    double total_wall_us;
    double acl_event_us;

    // Pool envelopes relative to rank t0 = min(entry_cycle across all active workers)
    double pool_start_us[p::kNumPools];
    double pool_end_us[p::kNumPools];
    double pool_wall_us[p::kNumPools];
    double pool_worker_min_us[p::kNumPools];
    double pool_worker_max_us[p::kNumPools];

    // Pool D (Dispatch) milestones & stage sums (relative to rank t0)
    double d_stage0_us;
    double d_route_meta_us;
    double d_route_ready_us;
    double d_send_env_us;
    double d_recv_env_us;
    double d_first_shared_x_us;
    double d_first_routed_x_us;
    double d_d_end_us;
    double d_wait_free_max_us;
    double d_recv_copy_sum_us;
    uint64_t d_trace_dropped;

    // Pool W (Weights)
    double w_first_ready_us;
    double w_last_ready_us;
    double w_expand_mean_us;
    double w_expand_max_us;
    double w_wait_wfree_mean_us;
    double w_util_pct;
    double w_w1_expand_sum_us;
    double w_w2_expand_sum_us;
    double w_barrier_sum_us;
    double w_wait_free_trace_us;
    uint64_t w_expanded_bytes;

    // Pool G (GMM, 32 AIC)
    double g_first_tile_us;
    double g_first_gmm2_us;
    double g_last_tile_us;
    double g_busy_mean_us;
    double g_gmm1_mean_us;
    double g_gmm2_mean_us;
    double g_shared_mean_us;
    double g_act_wait_mean_us;
    double g_act_wait_max_us;
    double g_mte2_retire_mean_us;
    double g_fix_sync_mean_us;
    double g_aic_util_pct;
    double g_idle_wait_w1_us;
    double g_idle_wait_w2_us;
    double g_idle_wait_w1w2_us;
    double g_idle_wait_x_us;
    double g_idle_wait_tail_us;
    uint32_t g_gmm1_tiles;
    uint32_t g_gmm2_tiles;
    uint32_t g_shared_tiles;
    uint32_t g_overflow_workers;

    // Per-stage GMM data-movement vs compute breakdown:
    // index: 0=SharedGMM1, 1=SharedGMM2, 2=GMM1, 3=GMM2
    uint32_t g_stage_tiles[4];
    double g_stage_tile_mean_us[4];
    double g_stage_k0_load_mean_us[4];
    double g_stage_mte2_mean_us[4];
    double g_stage_mte1_mean_us[4];
    double g_stage_cube_mean_us[4];
    double g_stage_comp_tail_mean_us[4];

    // Pool S (SwiGLU)
    double s_first_shared_x_us;
    double s_shared_emit_mean_us;
    double s_first_slice_us;
    double s_last_slice_us;
    double s_active_mean_us;
    double s_active_max_us;
    double s_util_pct;
    double s_wait_plan_mean_us;
    double s_wait_gu_mean_us;
    double s_row_alpha_mean_us;
    double s_tile_pipe_mean_us;
    double s_retire_pub_mean_us;
    uint64_t s_total_slices;

    // Pool C (Combine)
    double c_first_send_us;
    double c_data_done_us;
    double c_notify_done_us;
    double c_first_reduce_us;
    double c_reduce_done_us;
    double c_c_end_us;
    uint64_t c_send_rows;
    uint64_t c_reduce_tokens;

    // Derived critical-path gaps (us)
    double gap_d_to_g_us;          // g_first_tile_us (first compute latency)
    double gap_g_to_c_data_us;     // max(0, c_data_done_us - pool_end_us[kG])
    double gap_c_net_wait_us;      // max(0, c_first_reduce_us - c_notify_done_us)
    double gap_c_reduce_us;        // max(0, c_reduce_done_us - c_first_reduce_us)
    double gap_c_tail_us;          // max(0, c_c_end_us - c_reduce_done_us)
};

}  // namespace full5_profile
