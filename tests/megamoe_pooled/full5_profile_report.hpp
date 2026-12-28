#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// Host-side unified 5-pool (D+W+G+S+C) profiling analyzer, bottleneck printer,
// JSON summary exporter, and Chrome Trace / Perfetto timeline writer.

#ifndef __CCE__

#include "full5_profile.hpp"
#include <deep_gemm/megamoe_pooled/combine/config.hpp>
#include <deep_gemm/megamoe_pooled/weights/config.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace full5_profile {

namespace w = deep_gemm::megamoe_pooled::weights;

inline double cyc_to_us(uint64_t cycles, double cycles_per_us = 1000.0) {
    return static_cast<double>(cycles) / cycles_per_us;
}

inline double rel_us(uint64_t t, uint64_t t0, double cycles_per_us = 1000.0) {
    return (t > t0) ? static_cast<double>(t - t0) / cycles_per_us : 0.0;
}

inline RankProfileSummary summarize_rank_profile(
    const p::RunConfig& run,
    const Full5ProfileBuffer& prof,
    const std::vector<w::WorkerTimingSlot>& w_timings,
    uint32_t epoch,
    double acl_event_us,
    double cycles_per_us = 1000.0
) {
    RankProfileSummary s{};
    s.rank = run.shape.rank;
    s.epoch = epoch;
    s.num_d = run.pool_map.pool_size[static_cast<uint32_t>(p::PoolId::kD)];
    s.num_w = run.pool_map.pool_size[static_cast<uint32_t>(p::PoolId::kW)];
    s.num_g = run.pool_map.pool_size[static_cast<uint32_t>(p::PoolId::kG)];
    s.num_s = run.pool_map.pool_size[static_cast<uint32_t>(p::PoolId::kS)];
    s.num_c = p::combine::effective_pool_size(run);
    s.acl_event_us = acl_event_us;

    // 1. Common hardware clock origin t0 across all 96 active cores.
    uint64_t t0 = std::numeric_limits<uint64_t>::max();
    uint64_t t_max = 0u;
    for (uint32_t pid = 0u; pid < p::kNumPools; ++pid) {
        const uint32_t n = (pid == static_cast<uint32_t>(p::PoolId::kC))
                               ? p::combine::effective_pool_size(run)
                               : run.pool_map.pool_size[pid];
        for (uint32_t i = 0u; i < n && i < kMaxProfileWorkersPerPool; ++i) {
            const auto& e = prof.env[pid][i];
            if (e.valid != 0u && e.entry_cycle > 0u && e.exit_cycle >= e.entry_cycle) {
                t0 = std::min(t0, e.entry_cycle);
                t_max = std::max(t_max, e.exit_cycle);
            }
        }
    }
    if (t0 == std::numeric_limits<uint64_t>::max()) return s;
    s.total_wall_us = rel_us(t_max, t0, cycles_per_us);

    for (uint32_t pid = 0u; pid < p::kNumPools; ++pid) {
        const uint32_t n = (pid == static_cast<uint32_t>(p::PoolId::kC))
                               ? p::combine::effective_pool_size(run)
                               : run.pool_map.pool_size[pid];
        uint64_t p_min_en = std::numeric_limits<uint64_t>::max();
        uint64_t p_max_ex = 0u;
        uint64_t w_min = std::numeric_limits<uint64_t>::max();
        uint64_t w_max = 0u;
        for (uint32_t i = 0u; i < n && i < kMaxProfileWorkersPerPool; ++i) {
            const auto& e = prof.env[pid][i];
            if (e.valid == 0u || e.entry_cycle == 0u || e.exit_cycle < e.entry_cycle) continue;
            p_min_en = std::min(p_min_en, e.entry_cycle);
            p_max_ex = std::max(p_max_ex, e.exit_cycle);
            const uint64_t dur = e.exit_cycle - e.entry_cycle;
            w_min = std::min(w_min, dur);
            w_max = std::max(w_max, dur);
        }
        if (p_min_en != std::numeric_limits<uint64_t>::max()) {
            s.pool_start_us[pid] = rel_us(p_min_en, t0, cycles_per_us);
            s.pool_end_us[pid] = rel_us(p_max_ex, t0, cycles_per_us);
            s.pool_wall_us[pid] = cyc_to_us(p_max_ex - p_min_en, cycles_per_us);
            s.pool_worker_min_us[pid] = cyc_to_us(w_min, cycles_per_us);
            s.pool_worker_max_us[pid] = cyc_to_us(w_max, cycles_per_us);
        }
    }

    // 2. Pool D (Dispatch) fine-grained trace summary aligned to common t0.
    if (s.num_d > 0u && s.num_d <= kDispatchTraceMaxLanes) {
        const auto ds = d::summarize_dispatch_trace(prof.dispatch_trace, s.num_d, kDispatchTraceLaneCap);
        if (ds.valid) {
            const double d_shift_us = rel_us(ds.kernel_begin, t0, cycles_per_us);
            s.d_trace_dropped = ds.total_dropped;
            s.d_send_env_us = cyc_to_us(ds.send_envelope_cycles(), cycles_per_us);
            s.d_recv_env_us = cyc_to_us(ds.recv_envelope_cycles(), cycles_per_us);
            s.d_route_ready_us = ds.ttfb_route_ready ? (d_shift_us + cyc_to_us(ds.ttfb_route_ready, cycles_per_us)) : 0.0;
            s.d_first_shared_x_us = ds.ttfb_first_shared_xready ? (d_shift_us + cyc_to_us(ds.ttfb_first_shared_xready, cycles_per_us)) : 0.0;
            s.d_first_routed_x_us = ds.ttfb_first_routed_xready ? (d_shift_us + cyc_to_us(ds.ttfb_first_routed_xready, cycles_per_us)) : 0.0;
            s.d_d_end_us = ds.ttfb_d_end ? (d_shift_us + cyc_to_us(ds.ttfb_d_end, cycles_per_us)) : s.pool_end_us[static_cast<uint32_t>(p::PoolId::kD)];

            if (const auto* st = ds.find_stat(d::TraceEvent::kStage0Reset)) {
                s.d_stage0_us = cyc_to_us(st->max_cycles, cycles_per_us);
            }
            if (const auto* st = ds.find_stat(d::TraceEvent::kFusedRouteMetaCount)) {
                s.d_route_meta_us = cyc_to_us(st->max_cycles, cycles_per_us);
            }
            if (const auto* st = ds.find_stat(d::TraceEvent::kRecvFreeWait)) {
                s.d_wait_free_max_us = cyc_to_us(st->sum_cycles, cycles_per_us) / static_cast<double>(s.num_d);
            }
            if (const auto* st = ds.find_stat(d::TraceEvent::kRecvPayloadCopy)) {
                s.d_recv_copy_sum_us = cyc_to_us(st->sum_cycles, cycles_per_us) / static_cast<double>(s.num_d);
            }
        }
    }

    // 3. Pool W (Weights) active expand vs wait_wfree breakdown.
    if (!w_timings.empty()) {
        double exp_sum = 0.0;
        double exp_max = 0.0;
        double wait_sum = 0.0;
        uint64_t bytes_sum = 0u;
        uint32_t valid_w = 0u;
        for (uint32_t i = 0u; i < w_timings.size(); ++i) {
            const auto& wt = w_timings[i];
            if (wt.begin_cycle == 0u || wt.end_cycle < wt.begin_cycle) continue;
            const double wall = cyc_to_us(wt.end_cycle - wt.begin_cycle, cycles_per_us);
            const double exp = cyc_to_us(wt.reserved[0], cycles_per_us);
            exp_sum += exp;
            exp_max = std::max(exp_max, exp);
            wait_sum += std::max(0.0, wall - exp);
            bytes_sum += wt.expanded_bytes;
            if (i == 0u) {
                if (wt.reserved[1] > 0u) s.w_first_ready_us = rel_us(wt.reserved[1], t0, cycles_per_us);
                if (wt.reserved[2] > 0u) s.w_last_ready_us = rel_us(wt.reserved[2], t0, cycles_per_us);
            }
            ++valid_w;
        }
        if (valid_w > 0u) {
            s.w_expand_mean_us = exp_sum / valid_w;
            s.w_expand_max_us = exp_max;
            s.w_wait_wfree_mean_us = wait_sum / valid_w;
            s.w_expanded_bytes = bytes_sum;
            const double w_wall = s.pool_wall_us[static_cast<uint32_t>(p::PoolId::kW)];
            s.w_util_pct = (w_wall > 0.0) ? std::min(100.0, 100.0 * s.w_expand_mean_us / w_wall) : 0.0;
        }
    }
    // Pool W fine-grained trace summary (coordinator worker 0)
    if (s.num_w > 0u) {
        const auto& wt0 = prof.weights_trace.workers[0];
        const uint32_t cnt = std::min<uint32_t>(wt0.count, w::kWeightsTraceCapPerWorker);
        uint64_t w1_cyc = 0u, w2_cyc = 0u, bar_cyc = 0u, wf_cyc = 0u;
        for (uint32_t i = 0u; i < cnt; ++i) {
            const auto& ev = wt0.events[i];
            if (ev.end_cycle < ev.begin_cycle) continue;
            const uint64_t dur = ev.end_cycle - ev.begin_cycle;
            const auto kind = static_cast<w::WeightsTraceKind>(ev.kind);
            if (kind == w::WeightsTraceKind::kW1Expand) w1_cyc += dur;
            else if (kind == w::WeightsTraceKind::kW2Expand) w2_cyc += dur;
            else if (kind == w::WeightsTraceKind::kBarrierWait) bar_cyc += dur;
            else if (kind == w::WeightsTraceKind::kWaitWFree) wf_cyc += dur;
        }
        s.w_w1_expand_sum_us = cyc_to_us(w1_cyc, cycles_per_us);
        s.w_w2_expand_sum_us = cyc_to_us(w2_cyc, cycles_per_us);
        s.w_barrier_sum_us = cyc_to_us(bar_cyc, cycles_per_us);
        s.w_wait_free_trace_us = cyc_to_us(wf_cyc, cycles_per_us);
    }

    // 4. Pool G (GMM 32 AIC) tile-level utilization & stall summary.
    {
        uint64_t first_tile = std::numeric_limits<uint64_t>::max();
        uint64_t first_gmm2 = std::numeric_limits<uint64_t>::max();
        uint64_t last_tile = 0u;
        uint64_t gmm1_cyc = 0u, gmm2_cyc = 0u, shared_cyc = 0u;
        uint64_t act_wait_cyc = 0u, act_wait_max = 0u;
        uint64_t mte2_cyc = 0u, fix_cyc = 0u;
        uint64_t idle_w1_cyc = 0u, idle_w2_cyc = 0u, idle_w1w2_cyc = 0u, idle_x_cyc = 0u, idle_tail_cyc = 0u;
        uint64_t st_tile_cyc[4]{}, st_k0_cyc[4]{}, st_mte2_cyc[4]{}, st_mte1_cyc[4]{}, st_cube_cyc[4]{};
        uint32_t st_tile_cnt[4]{}, st_k0_cnt[4]{}, st_mte2_cnt[4]{}, st_mte1_cnt[4]{}, st_cube_cnt[4]{};
        for (uint32_t aic = 0u; aic < s.num_g && aic < p::kMaxAICores; ++aic) {
            const auto& wt = prof.gmm_trace.workers[aic];
            if (wt.overflow != 0u) ++s.g_overflow_workers;
            const uint32_t cnt = std::min<uint32_t>(wt.count, p::kGmmTraceCapPerWorker);
            uint64_t aic_act_wait = 0u;
            for (uint32_t i = 0u; i < cnt; ++i) {
                const auto& ev = wt.events[i];
                if (ev.end_cycle < ev.begin_cycle) continue;
                const uint64_t dur = ev.end_cycle - ev.begin_cycle;
                const auto kind = static_cast<p::GmmTraceKind>(ev.kind);
                if (kind == p::GmmTraceKind::kGmm1Tile) {
                    first_tile = std::min(first_tile, ev.begin_cycle);
                    last_tile = std::max(last_tile, ev.end_cycle);
                    gmm1_cyc += dur;
                    ++s.g_gmm1_tiles;
                    st_tile_cyc[2] += dur;
                    ++st_tile_cnt[2];
                } else if (kind == p::GmmTraceKind::kGmm2Tile) {
                    first_tile = std::min(first_tile, ev.begin_cycle);
                    first_gmm2 = std::min(first_gmm2, ev.begin_cycle);
                    last_tile = std::max(last_tile, ev.end_cycle);
                    gmm2_cyc += dur;
                    ++s.g_gmm2_tiles;
                    st_tile_cyc[3] += dur;
                    ++st_tile_cnt[3];
                } else if (kind == p::GmmTraceKind::kSharedGmm1Tile || kind == p::GmmTraceKind::kSharedGmm2Tile) {
                    first_tile = std::min(first_tile, ev.begin_cycle);
                    const uint32_t sid = (kind == p::GmmTraceKind::kSharedGmm1Tile) ? 0u : 1u;
                    if (sid == 1u) first_gmm2 = std::min(first_gmm2, ev.begin_cycle);
                    last_tile = std::max(last_tile, ev.end_cycle);
                    shared_cyc += dur;
                    ++s.g_shared_tiles;
                    st_tile_cyc[sid] += dur;
                    ++st_tile_cnt[sid];
                } else if (kind == p::GmmTraceKind::kMte2Prolog && ev.expert < 4u) {
                    st_k0_cyc[ev.expert] += dur;
                    ++st_k0_cnt[ev.expert];
                } else if (kind == p::GmmTraceKind::kMte2Span && ev.expert < 4u) {
                    st_mte2_cyc[ev.expert] += dur;
                    ++st_mte2_cnt[ev.expert];
                } else if (kind == p::GmmTraceKind::kMte1Span && ev.expert < 4u) {
                    st_mte1_cyc[ev.expert] += dur;
                    ++st_mte1_cnt[ev.expert];
                } else if (kind == p::GmmTraceKind::kCubeSpan && ev.expert < 4u) {
                    st_cube_cyc[ev.expert] += dur;
                    ++st_cube_cnt[ev.expert];
                } else if (kind == p::GmmTraceKind::kActReadyWait) {
                    act_wait_cyc += dur;
                    aic_act_wait += dur;
                } else if (kind == p::GmmTraceKind::kMte2Retire) {
                    mte2_cyc += dur;
                } else if (kind == p::GmmTraceKind::kFixSync) {
                    fix_cyc += dur;
                } else if (kind == p::GmmTraceKind::kIdleWait) {
                    switch (static_cast<p::GmmIdleCause>(ev.slot)) {
                        case p::GmmIdleCause::kWaitW1Ready: idle_w1_cyc += dur; break;
                        case p::GmmIdleCause::kWaitW2Ready: idle_w2_cyc += dur; break;
                        case p::GmmIdleCause::kWaitW1AndW2: idle_w1w2_cyc += dur; break;
                        case p::GmmIdleCause::kWaitXReady: idle_x_cyc += dur; break;
                        case p::GmmIdleCause::kWaitTailDrain: idle_tail_cyc += dur; break;
                        default: break;
                    }
                }
            }
            act_wait_max = std::max(act_wait_max, aic_act_wait);
        }
        if (first_tile != std::numeric_limits<uint64_t>::max()) {
            s.g_first_tile_us = rel_us(first_tile, t0, cycles_per_us);
            s.g_last_tile_us = rel_us(last_tile, t0, cycles_per_us);
        }
        if (first_gmm2 != std::numeric_limits<uint64_t>::max()) {
            s.g_first_gmm2_us = rel_us(first_gmm2, t0, cycles_per_us);
        }
        if (s.num_g > 0u) {
            const double ng = static_cast<double>(s.num_g);
            const double ng_peers = (s.num_g > 1u) ? static_cast<double>(s.num_g - 1u) : 1.0;
            s.g_gmm1_mean_us = cyc_to_us(gmm1_cyc, cycles_per_us) / ng;
            s.g_gmm2_mean_us = cyc_to_us(gmm2_cyc, cycles_per_us) / ng;
            s.g_shared_mean_us = cyc_to_us(shared_cyc, cycles_per_us) / ng;
            s.g_busy_mean_us = s.g_gmm1_mean_us + s.g_gmm2_mean_us + s.g_shared_mean_us;
            s.g_act_wait_mean_us = cyc_to_us(act_wait_cyc, cycles_per_us) / ng;
            s.g_act_wait_max_us = cyc_to_us(act_wait_max, cycles_per_us);
            s.g_mte2_retire_mean_us = cyc_to_us(mte2_cyc, cycles_per_us) / ng;
            s.g_fix_sync_mean_us = cyc_to_us(fix_cyc, cycles_per_us) / ng;
            s.g_idle_wait_w1_us = cyc_to_us(idle_w1_cyc, cycles_per_us) / ng_peers;
            s.g_idle_wait_w2_us = cyc_to_us(idle_w2_cyc, cycles_per_us) / ng_peers;
            s.g_idle_wait_w1w2_us = cyc_to_us(idle_w1w2_cyc, cycles_per_us) / ng_peers;
            s.g_idle_wait_x_us = cyc_to_us(idle_x_cyc, cycles_per_us) / ng_peers;
            s.g_idle_wait_tail_us = cyc_to_us(idle_tail_cyc, cycles_per_us) / ng_peers;
            const double g_wall = s.pool_wall_us[static_cast<uint32_t>(p::PoolId::kG)];
            s.g_aic_util_pct = (g_wall > 0.0) ? std::min(100.0, 100.0 * s.g_busy_mean_us / g_wall) : 0.0;
            for (uint32_t st = 0u; st < 4u; ++st) {
                s.g_stage_tiles[st] = st_tile_cnt[st];
                if (st_tile_cnt[st] > 0u) {
                    s.g_stage_tile_mean_us[st] = cyc_to_us(st_tile_cyc[st], cycles_per_us) / st_tile_cnt[st];
                }
                if (st_k0_cnt[st] > 0u) {
                    s.g_stage_k0_load_mean_us[st] = cyc_to_us(st_k0_cyc[st], cycles_per_us) / st_k0_cnt[st];
                }
                if (st_mte2_cnt[st] > 0u) {
                    s.g_stage_mte2_mean_us[st] = cyc_to_us(st_mte2_cyc[st], cycles_per_us) / st_mte2_cnt[st];
                }
                if (st_mte1_cnt[st] > 0u) {
                    s.g_stage_mte1_mean_us[st] = cyc_to_us(st_mte1_cyc[st], cycles_per_us) / st_mte1_cnt[st];
                }
                if (st_cube_cnt[st] > 0u) {
                    s.g_stage_cube_mean_us[st] = cyc_to_us(st_cube_cyc[st], cycles_per_us) / st_cube_cnt[st];
                    const double cube_end = s.g_stage_k0_load_mean_us[st] + s.g_stage_cube_mean_us[st];
                    s.g_stage_comp_tail_mean_us[st] = std::max(0.0, cube_end - s.g_stage_mte2_mean_us[st]);
                }
            }
        }
    }

    // 5. Pool S (SwiGLU) active compute vs polling wait.
    {
        uint64_t first_s = std::numeric_limits<uint64_t>::max();
        uint64_t last_s = 0u;
        double act_sum = 0.0, act_max = 0.0;
        uint64_t slices_sum = 0u;
        const uint32_t sid = static_cast<uint32_t>(p::PoolId::kS);
        for (uint32_t i = 0u; i < s.num_s && i < kMaxProfileWorkersPerPool; ++i) {
            const auto& e = prof.env[sid][i];
            if (e.valid == 0u) continue;
            if (e.first_active_cycle > 0u) first_s = std::min(first_s, e.first_active_cycle);
            if (e.last_active_cycle > 0u) last_s = std::max(last_s, e.last_active_cycle);
            const double a = cyc_to_us(e.active_cycles, cycles_per_us);
            act_sum += a;
            act_max = std::max(act_max, a);
            slices_sum += e.work_units;
        }
        if (first_s != std::numeric_limits<uint64_t>::max()) {
            s.s_first_slice_us = rel_us(first_s, t0, cycles_per_us);
            s.s_last_slice_us = rel_us(last_s, t0, cycles_per_us);
        }
        if (s.num_s > 0u) {
            s.s_active_mean_us = act_sum / static_cast<double>(s.num_s);
            s.s_active_max_us = act_max;
            s.s_total_slices = slices_sum;
            const double s_wall = s.pool_wall_us[sid];
            s.s_util_pct = (s_wall > 0.0) ? std::min(100.0, 100.0 * s.s_active_mean_us / s_wall) : 0.0;

            uint64_t wp_cyc = 0u, wg_cyc = 0u, ra_cyc = 0u, tp_cyc = 0u, rp_cyc = 0u, se_cyc = 0u;
            uint64_t first_sh_end = std::numeric_limits<uint64_t>::max();
            for (uint32_t i = 0u; i < s.num_s && i < p::kMaxAIVCores; ++i) {
                const auto& st = prof.swiglu_trace.workers[i];
                const uint32_t cnt = std::min<uint32_t>(st.count, p::swiglu::kSwigluTraceCapPerWorker);
                for (uint32_t j = 0u; j < cnt; ++j) {
                    const auto& ev = st.events[j];
                    if (ev.end_cycle < ev.begin_cycle) continue;
                    const uint64_t dur = ev.end_cycle - ev.begin_cycle;
                    switch (static_cast<p::swiglu::SwigluTraceKind>(ev.kind)) {
                        case p::swiglu::SwigluTraceKind::kWaitPlan: wp_cyc += dur; break;
                        case p::swiglu::SwigluTraceKind::kWaitGU: wg_cyc += dur; break;
                        case p::swiglu::SwigluTraceKind::kRowAlpha: ra_cyc += dur; break;
                        case p::swiglu::SwigluTraceKind::kTilePipe: tp_cyc += dur; break;
                        case p::swiglu::SwigluTraceKind::kRetirePub: rp_cyc += dur; break;
                        case p::swiglu::SwigluTraceKind::kSharedBlockEmit:
                            se_cyc += dur;
                            if (ev.end_cycle > 0u) first_sh_end = std::min(first_sh_end, ev.end_cycle);
                            break;
                        default: break;
                    }
                }
            }
            const double ns = static_cast<double>(s.num_s);
            if (first_sh_end != std::numeric_limits<uint64_t>::max()) {
                s.s_first_shared_x_us = rel_us(first_sh_end, t0, cycles_per_us);
            }
            s.s_shared_emit_mean_us = cyc_to_us(se_cyc, cycles_per_us) / ns;
            s.s_wait_plan_mean_us = cyc_to_us(wp_cyc, cycles_per_us) / ns;
            s.s_wait_gu_mean_us = cyc_to_us(wg_cyc, cycles_per_us) / ns;
            s.s_row_alpha_mean_us = cyc_to_us(ra_cyc, cycles_per_us) / ns;
            s.s_tile_pipe_mean_us = cyc_to_us(tp_cyc, cycles_per_us) / ns;
            s.s_retire_pub_mean_us = cyc_to_us(rp_cyc, cycles_per_us) / ns;
        }
    }

    // 6. Pool C (Combine) 9-stage milestones from LightRecord (including any
    // dynamic Pool W Reduce helpers occupying slots [num_c, total_c)).
    {
        uint64_t first_send = std::numeric_limits<uint64_t>::max();
        uint64_t max_data_done = 0u;
        uint64_t max_notify_done = 0u;
        uint64_t first_reduce = std::numeric_limits<uint64_t>::max();
        uint64_t max_reduce_done = 0u;
        uint64_t c_end_tick = 0u;
        const uint32_t total_c = p::combine::full5_combine_total_workers(run);
        for (uint32_t i = 0u; i < total_c && i < kMaxProfileWorkersPerPool; ++i) {
            const auto& r = prof.combine_light[i];
            if (r.epoch != epoch) continue;
            if (r.ticks[pooled_combine_trace::first_send] > 0u)
                first_send = std::min(first_send, r.ticks[pooled_combine_trace::first_send]);
            max_data_done = std::max(max_data_done, r.ticks[pooled_combine_trace::data_done]);
            max_notify_done = std::max(max_notify_done, r.ticks[pooled_combine_trace::notify_done]);
            if (r.ticks[pooled_combine_trace::first_reduce] > 0u)
                first_reduce = std::min(first_reduce, r.ticks[pooled_combine_trace::first_reduce]);
            max_reduce_done = std::max(max_reduce_done, r.ticks[pooled_combine_trace::reduce_done]);
            if (i == 0u && r.ticks[pooled_combine_trace::c_end] > 0u)
                c_end_tick = r.ticks[pooled_combine_trace::c_end];
            s.c_send_rows += r.send_rows;
            s.c_reduce_tokens += r.reduce_tokens;
        }
        if (first_send != std::numeric_limits<uint64_t>::max()) s.c_first_send_us = rel_us(first_send, t0, cycles_per_us);
        if (max_data_done > 0u) s.c_data_done_us = rel_us(max_data_done, t0, cycles_per_us);
        if (max_notify_done > 0u) s.c_notify_done_us = rel_us(max_notify_done, t0, cycles_per_us);
        if (first_reduce != std::numeric_limits<uint64_t>::max()) s.c_first_reduce_us = rel_us(first_reduce, t0, cycles_per_us);
        if (max_reduce_done > 0u) s.c_reduce_done_us = rel_us(max_reduce_done, t0, cycles_per_us);
        if (c_end_tick > 0u) s.c_c_end_us = rel_us(c_end_tick, t0, cycles_per_us);
    }

    // 7. Derived critical-path gaps.
    s.gap_d_to_g_us = s.g_first_tile_us;
    s.gap_g_to_c_data_us = std::max(0.0, s.c_data_done_us - s.pool_end_us[static_cast<uint32_t>(p::PoolId::kG)]);
    s.gap_c_net_wait_us = (s.c_first_reduce_us > s.c_notify_done_us && s.c_notify_done_us > 0.0)
                              ? (s.c_first_reduce_us - s.c_notify_done_us)
                              : 0.0;
    s.gap_c_reduce_us = (s.c_reduce_done_us > s.c_first_reduce_us && s.c_first_reduce_us > 0.0)
                            ? (s.c_reduce_done_us - s.c_first_reduce_us)
                            : 0.0;
    s.gap_c_tail_us = (s.c_c_end_us > s.c_reduce_done_us && s.c_reduce_done_us > 0.0)
                          ? (s.c_c_end_us - s.c_reduce_done_us)
                          : 0.0;
    return s;
}

inline void print_single_rank_profile(const RankProfileSummary& s, const char* label, FILE* out = stdout) {
    constexpr uint32_t kD = static_cast<uint32_t>(p::PoolId::kD);
    constexpr uint32_t kW = static_cast<uint32_t>(p::PoolId::kW);
    constexpr uint32_t kG = static_cast<uint32_t>(p::PoolId::kG);
    constexpr uint32_t kS = static_cast<uint32_t>(p::PoolId::kS);
    constexpr uint32_t kC = static_cast<uint32_t>(p::PoolId::kC);

    std::fprintf(out, "\n=== [FULL5 PROFILE %s] rank=%u epoch=%u wall=%.2f us (acl_event=%.2f us) ===\n",
                 label, s.rank, s.epoch, s.total_wall_us, s.acl_event_us);
    std::fprintf(out, "Timeline (all relative to rank kernel_start = 0.0 us):\n");
    std::fprintf(out,
                 "  Pool D (%2u AIV): %6.1f -> %7.1f us (wall=%6.1f, w=[%5.1f..%5.1f]) | "
                 "route_rdy=%5.1f first_sh=%5.1f first_rt=%5.1f d_end=%6.1f | send_env=%5.1f recv_copy=%5.1f wait_free=%5.1f (drop=%llu)\n",
                 s.num_d, s.pool_start_us[kD], s.pool_end_us[kD], s.pool_wall_us[kD],
                 s.pool_worker_min_us[kD], s.pool_worker_max_us[kD],
                 s.d_route_ready_us, s.d_first_shared_x_us, s.d_first_routed_x_us, s.d_d_end_us,
                 s.d_send_env_us, s.d_recv_copy_sum_us, s.d_wait_free_max_us,
                 static_cast<unsigned long long>(s.d_trace_dropped));
    std::fprintf(out,
                 "  Pool W (%2u AIV): %6.1f -> %7.1f us (wall=%6.1f, w=[%5.1f..%5.1f]) | "
                 "first_rdy=%5.1f last_rdy=%6.1f | expand_mean=%5.1f max=%5.1f wait_wfree=%5.1f util=%4.1f%% (%.1f MiB) "
                 "[w1_exp=%5.1f w2_exp=%5.1f bar=%4.1f wf_tr=%5.1f]\n",
                 s.num_w, s.pool_start_us[kW], s.pool_end_us[kW], s.pool_wall_us[kW],
                 s.pool_worker_min_us[kW], s.pool_worker_max_us[kW],
                 s.w_first_ready_us, s.w_last_ready_us, s.w_expand_mean_us, s.w_expand_max_us,
                 s.w_wait_wfree_mean_us, s.w_util_pct,
                 static_cast<double>(s.w_expanded_bytes) / (1024.0 * 1024.0),
                 s.w_w1_expand_sum_us, s.w_w2_expand_sum_us, s.w_barrier_sum_us, s.w_wait_free_trace_us);
    std::fprintf(out,
                 "  Pool G (%2u AIC): %6.1f -> %7.1f us (wall=%6.1f, w=[%5.1f..%5.1f]) | "
                 "first_tile=%5.1f first_g2=%5.1f last_tile=%6.1f | busy=%5.1f (%4.1f%%) [g1=%5.1f g2=%5.1f sh=%5.1f] "
                 "act_wait=%5.1f(max %5.1f) fix=%4.1f tiles=(%u/%u/%u ovf=%u)\n"
                 "    G Bubble Causes (peer AIC mean): wait_W1=%5.1f us | wait_W2=%5.1f us | wait_W1+W2=%5.1f us | wait_X=%5.1f us | tail=%5.1f us\n",
                 s.num_g, s.pool_start_us[kG], s.pool_end_us[kG], s.pool_wall_us[kG],
                 s.pool_worker_min_us[kG], s.pool_worker_max_us[kG],
                 s.g_first_tile_us, s.g_first_gmm2_us, s.g_last_tile_us, s.g_busy_mean_us, s.g_aic_util_pct,
                 s.g_gmm1_mean_us, s.g_gmm2_mean_us, s.g_shared_mean_us,
                 s.g_act_wait_mean_us, s.g_act_wait_max_us, s.g_fix_sync_mean_us,
                 s.g_gmm1_tiles, s.g_gmm2_tiles, s.g_shared_tiles, s.g_overflow_workers,
                 s.g_idle_wait_w1_us, s.g_idle_wait_w2_us, s.g_idle_wait_w1w2_us,
                 s.g_idle_wait_x_us, s.g_idle_wait_tail_us);
    {
        static constexpr const char* kGmmStageNames[4] = {"SharedGMM1", "SharedGMM2", "GMM1      ", "GMM2      "};
        bool has_stage_detail = false;
        for (uint32_t st = 0u; st < 4u; ++st) {
            if (s.g_stage_tiles[st] > 0u && s.g_stage_mte2_mean_us[st] > 0.0) has_stage_detail = true;
        }
        if (has_stage_detail) {
            std::fprintf(out, "    G Stage DataMove vs Compute (per-tile avg us):\n");
            for (uint32_t st = 0u; st < 4u; ++st) {
                if (s.g_stage_tiles[st] == 0u) continue;
                std::fprintf(
                    out,
                    "      %s (%3u tiles): tile=%5.2f | K0_load=%4.2f | MTE2(GM->L1)=%5.2f | "
                    "MTE1(L1->L0)=%5.2f | Cube(MAD)=%5.2f | pure_comp_tail=%4.2f\n",
                    kGmmStageNames[st], s.g_stage_tiles[st],
                    s.g_stage_tile_mean_us[st], s.g_stage_k0_load_mean_us[st],
                    s.g_stage_mte2_mean_us[st], s.g_stage_mte1_mean_us[st],
                    s.g_stage_cube_mean_us[st], s.g_stage_comp_tail_mean_us[st]);
            }
        }
    }
    std::fprintf(out,
                 "  Pool S (%2u AIV): %6.1f -> %7.1f us (wall=%6.1f, w=[%5.1f..%5.1f]) | "
                 "sh_emit=%4.1f(first=%4.1f) first_gu=%5.1f last_act=%6.1f | active_mean=%5.1f max=%5.1f util=%4.1f%% slices=%llu "
                 "[wait_plan=%5.1f wait_gu=%5.1f | alpha=%4.1f pipe=%5.1f retire=%4.1f]\n",
                 s.num_s, s.pool_start_us[kS], s.pool_end_us[kS], s.pool_wall_us[kS],
                 s.pool_worker_min_us[kS], s.pool_worker_max_us[kS],
                 s.s_shared_emit_mean_us, s.s_first_shared_x_us,
                 s.s_first_slice_us, s.s_last_slice_us, s.s_active_mean_us, s.s_active_max_us,
                 s.s_util_pct, static_cast<unsigned long long>(s.s_total_slices),
                 s.s_wait_plan_mean_us, s.s_wait_gu_mean_us,
                 s.s_row_alpha_mean_us, s.s_tile_pipe_mean_us, s.s_retire_pub_mean_us);
    std::fprintf(out,
                 "  Pool C (%2u AIV): %6.1f -> %7.1f us (wall=%6.1f, w=[%5.1f..%5.1f]) | "
                 "first_send=%5.1f data_done=%6.1f notify=%6.1f first_red=%6.1f red_done=%6.1f c_end=%6.1f "
                 "(rows=%llu toks=%llu)\n",
                 s.num_c, s.pool_start_us[kC], s.pool_end_us[kC], s.pool_wall_us[kC],
                 s.pool_worker_min_us[kC], s.pool_worker_max_us[kC],
                 s.c_first_send_us, s.c_data_done_us, s.c_notify_done_us, s.c_first_reduce_us,
                 s.c_reduce_done_us, s.c_c_end_us,
                 static_cast<unsigned long long>(s.c_send_rows),
                 static_cast<unsigned long long>(s.c_reduce_tokens));
    std::fprintf(out,
                 "Critical-path breakdown:\n"
                 "  [1. D->G startup ] first_routed_x=%6.1f us | first_gmm_tile=%6.1f us\n"
                 "  [2. Compute span ] g_end=%6.1f us | aic_util=%4.1f%% | g_act_wait=%5.1f us | w_wait_free=%5.1f us\n"
                 "  [3. G->C send    ] g_end -> c_data_done = %6.1f us | data_done -> notify_done = %6.1f us\n"
                 "  [4. C net wait   ] notify_done -> first_reduce (all RankReady) = %6.1f us\n"
                 "  [5. C reduce+end ] first_reduce -> reduce_done = %6.1f us | reduce_done -> c_end = %6.1f us\n",
                 s.d_first_routed_x_us, s.gap_d_to_g_us,
                 s.pool_end_us[kG], s.g_aic_util_pct, s.g_act_wait_mean_us, s.w_wait_wfree_mean_us,
                 s.gap_g_to_c_data_us, std::max(0.0, s.c_notify_done_us - s.c_data_done_us),
                 s.gap_c_net_wait_us, s.gap_c_reduce_us, s.gap_c_tail_us);
    std::fflush(out);
}

inline void print_cluster_profile_report(const std::vector<RankProfileSummary>& all, FILE* out = stdout) {
    if (all.empty()) return;
    size_t slowest = 0u, fastest = 0u;
    for (size_t i = 1u; i < all.size(); ++i) {
        if (all[i].total_wall_us > all[slowest].total_wall_us) slowest = i;
        if (all[i].total_wall_us < all[fastest].total_wall_us) fastest = i;
    }

    constexpr uint32_t kD = static_cast<uint32_t>(p::PoolId::kD);
    constexpr uint32_t kW = static_cast<uint32_t>(p::PoolId::kW);
    constexpr uint32_t kG = static_cast<uint32_t>(p::PoolId::kG);
    constexpr uint32_t kS = static_cast<uint32_t>(p::PoolId::kS);
    constexpr uint32_t kC = static_cast<uint32_t>(p::PoolId::kC);

    auto mean_of = [&](auto getter) -> double {
        double sum = 0.0;
        for (const auto& r : all) sum += getter(r);
        return sum / static_cast<double>(all.size());
    };

    std::fprintf(
        out,
        "\n==================== [FULL5 CLUSTER PROFILE world=%zu epoch=%u] ====================\n"
        "Slowest rank=%u (%.2f us) | Fastest rank=%u (%.2f us) | Cluster mean=%.2f us | Skew=%.2f us\n"
        "Cluster Means across all %zu ranks:\n"
        "  D_end=%.1f us (first_rt_x=%.1f, wait_free=%.1f) | W_end=%.1f us (exp=%.1f, util=%.1f%%)\n"
        "  G_end=%.1f us (busy=%.1f, util=%.1f%%, act_wait=%.1f) | S_end=%.1f us (act=%.1f, util=%.1f%%)\n"
        "  C_end=%.1f us (data_done=%.1f, notify=%.1f, first_red=%.1f [net_wait=%.1f], red_dur=%.1f)\n",
        all.size(), all[0].epoch,
        all[slowest].rank, all[slowest].total_wall_us,
        all[fastest].rank, all[fastest].total_wall_us,
        mean_of([](const RankProfileSummary& r) { return r.total_wall_us; }),
        all[slowest].total_wall_us - all[fastest].total_wall_us,
        all.size(),
        mean_of([](const RankProfileSummary& r) { return r.pool_end_us[kD]; }),
        mean_of([](const RankProfileSummary& r) { return r.d_first_routed_x_us; }),
        mean_of([](const RankProfileSummary& r) { return r.d_wait_free_max_us; }),
        mean_of([](const RankProfileSummary& r) { return r.pool_end_us[kW]; }),
        mean_of([](const RankProfileSummary& r) { return r.w_expand_mean_us; }),
        mean_of([](const RankProfileSummary& r) { return r.w_util_pct; }),
        mean_of([](const RankProfileSummary& r) { return r.pool_end_us[kG]; }),
        mean_of([](const RankProfileSummary& r) { return r.g_busy_mean_us; }),
        mean_of([](const RankProfileSummary& r) { return r.g_aic_util_pct; }),
        mean_of([](const RankProfileSummary& r) { return r.g_act_wait_mean_us; }),
        mean_of([](const RankProfileSummary& r) { return r.pool_end_us[kS]; }),
        mean_of([](const RankProfileSummary& r) { return r.s_active_mean_us; }),
        mean_of([](const RankProfileSummary& r) { return r.s_util_pct; }),
        mean_of([](const RankProfileSummary& r) { return r.pool_end_us[kC]; }),
        mean_of([](const RankProfileSummary& r) { return r.c_data_done_us; }),
        mean_of([](const RankProfileSummary& r) { return r.c_notify_done_us; }),
        mean_of([](const RankProfileSummary& r) { return r.c_first_reduce_us; }),
        mean_of([](const RankProfileSummary& r) { return r.gap_c_net_wait_us; }),
        mean_of([](const RankProfileSummary& r) { return r.gap_c_reduce_us; }));

    print_single_rank_profile(all[slowest], "SLOWEST RANK", out);
    if (fastest != slowest) {
        print_single_rank_profile(all[fastest], "FASTEST RANK", out);
    }
    std::fprintf(out, "===================================================================================\n");
    std::fflush(out);
}

inline void write_cluster_summary_json(const std::string& path, const std::vector<RankProfileSummary>& all) {
    FILE* f = std::fopen(path.c_str(), "w");
    if (!f) return;
    constexpr uint32_t kD = static_cast<uint32_t>(p::PoolId::kD);
    constexpr uint32_t kW = static_cast<uint32_t>(p::PoolId::kW);
    constexpr uint32_t kG = static_cast<uint32_t>(p::PoolId::kG);
    constexpr uint32_t kS = static_cast<uint32_t>(p::PoolId::kS);
    constexpr uint32_t kC = static_cast<uint32_t>(p::PoolId::kC);

    std::fprintf(f, "{\n  \"world_size\": %zu,\n  \"ranks\": [\n", all.size());
    for (size_t i = 0u; i < all.size(); ++i) {
        const auto& s = all[i];
        std::fprintf(
            f,
            "    {\"rank\":%u,\"epoch\":%u,\"total_wall_us\":%.3f,\"acl_event_us\":%.3f,"
            "\"d_end_us\":%.3f,\"d_first_routed_x_us\":%.3f,\"d_send_env_us\":%.3f,\"d_recv_copy_us\":%.3f,\"d_wait_free_us\":%.3f,"
            "\"w_end_us\":%.3f,\"w_first_ready_us\":%.3f,\"w_last_ready_us\":%.3f,\"w_expand_mean_us\":%.3f,\"w_wait_wfree_us\":%.3f,\"w_util_pct\":%.2f,"
            "\"g_end_us\":%.3f,\"g_first_tile_us\":%.3f,\"g_first_gmm2_us\":%.3f,\"g_busy_mean_us\":%.3f,\"g_gmm1_mean_us\":%.3f,\"g_gmm2_mean_us\":%.3f,\"g_shared_mean_us\":%.3f,\"g_act_wait_mean_us\":%.3f,\"g_aic_util_pct\":%.2f,"
            "\"g_stages\":[{\"name\":\"SharedGMM1\",\"tiles\":%u,\"tile_us\":%.3f,\"k0_load_us\":%.3f,\"mte2_us\":%.3f,\"mte1_us\":%.3f,\"cube_us\":%.3f,\"comp_tail_us\":%.3f},"
            "{\"name\":\"SharedGMM2\",\"tiles\":%u,\"tile_us\":%.3f,\"k0_load_us\":%.3f,\"mte2_us\":%.3f,\"mte1_us\":%.3f,\"cube_us\":%.3f,\"comp_tail_us\":%.3f},"
            "{\"name\":\"GMM1\",\"tiles\":%u,\"tile_us\":%.3f,\"k0_load_us\":%.3f,\"mte2_us\":%.3f,\"mte1_us\":%.3f,\"cube_us\":%.3f,\"comp_tail_us\":%.3f},"
            "{\"name\":\"GMM2\",\"tiles\":%u,\"tile_us\":%.3f,\"k0_load_us\":%.3f,\"mte2_us\":%.3f,\"mte1_us\":%.3f,\"cube_us\":%.3f,\"comp_tail_us\":%.3f}],"
            "\"s_end_us\":%.3f,\"s_first_shared_x_us\":%.3f,\"s_shared_emit_mean_us\":%.3f,\"s_first_slice_us\":%.3f,\"s_active_mean_us\":%.3f,\"s_util_pct\":%.2f,\"s_slices\":%llu,"
            "\"c_end_us\":%.3f,\"c_first_send_us\":%.3f,\"c_data_done_us\":%.3f,\"c_notify_done_us\":%.3f,\"c_first_reduce_us\":%.3f,\"c_reduce_done_us\":%.3f,"
            "\"gap_d_to_g_us\":%.3f,\"gap_g_to_c_data_us\":%.3f,\"gap_c_net_wait_us\":%.3f,\"gap_c_reduce_us\":%.3f,\"gap_c_tail_us\":%.3f}%s\n",
            s.rank, s.epoch, s.total_wall_us, s.acl_event_us,
            s.pool_end_us[kD], s.d_first_routed_x_us, s.d_send_env_us, s.d_recv_copy_sum_us, s.d_wait_free_max_us,
            s.pool_end_us[kW], s.w_first_ready_us, s.w_last_ready_us, s.w_expand_mean_us, s.w_wait_wfree_mean_us, s.w_util_pct,
            s.pool_end_us[kG], s.g_first_tile_us, s.g_first_gmm2_us, s.g_busy_mean_us, s.g_gmm1_mean_us, s.g_gmm2_mean_us, s.g_shared_mean_us, s.g_act_wait_mean_us, s.g_aic_util_pct,
            s.g_stage_tiles[0], s.g_stage_tile_mean_us[0], s.g_stage_k0_load_mean_us[0], s.g_stage_mte2_mean_us[0], s.g_stage_mte1_mean_us[0], s.g_stage_cube_mean_us[0], s.g_stage_comp_tail_mean_us[0],
            s.g_stage_tiles[1], s.g_stage_tile_mean_us[1], s.g_stage_k0_load_mean_us[1], s.g_stage_mte2_mean_us[1], s.g_stage_mte1_mean_us[1], s.g_stage_cube_mean_us[1], s.g_stage_comp_tail_mean_us[1],
            s.g_stage_tiles[2], s.g_stage_tile_mean_us[2], s.g_stage_k0_load_mean_us[2], s.g_stage_mte2_mean_us[2], s.g_stage_mte1_mean_us[2], s.g_stage_cube_mean_us[2], s.g_stage_comp_tail_mean_us[2],
            s.g_stage_tiles[3], s.g_stage_tile_mean_us[3], s.g_stage_k0_load_mean_us[3], s.g_stage_mte2_mean_us[3], s.g_stage_mte1_mean_us[3], s.g_stage_cube_mean_us[3], s.g_stage_comp_tail_mean_us[3],
            s.pool_end_us[kS], s.s_first_shared_x_us, s.s_shared_emit_mean_us, s.s_first_slice_us, s.s_active_mean_us, s.s_util_pct, static_cast<unsigned long long>(s.s_total_slices),
            s.pool_end_us[kC], s.c_first_send_us, s.c_data_done_us, s.c_notify_done_us, s.c_first_reduce_us, s.c_reduce_done_us,
            s.gap_d_to_g_us, s.gap_g_to_c_data_us, s.gap_c_net_wait_us, s.gap_c_reduce_us, s.gap_c_tail_us,
            (i + 1u < all.size()) ? "," : "");
    }
    std::fprintf(f, "  ]\n}\n");
    std::fclose(f);
}

// Export Chrome Trace / Perfetto JSON for all 96 cores of one rank (drag-and-drop into ui.perfetto.dev).
inline void write_chrome_trace_json(
    const std::string& path,
    const p::RunConfig& run,
    const Full5ProfileBuffer& prof,
    uint32_t epoch,
    double cycles_per_us = 1000.0
) {
    FILE* f = std::fopen(path.c_str(), "w");
    if (!f) return;

    uint64_t t0 = std::numeric_limits<uint64_t>::max();
    for (uint32_t pid = 0u; pid < p::kNumPools; ++pid) {
        const uint32_t n = (pid == static_cast<uint32_t>(p::PoolId::kC))
                               ? p::combine::effective_pool_size(run)
                               : run.pool_map.pool_size[pid];
        for (uint32_t i = 0u; i < n && i < kMaxProfileWorkersPerPool; ++i) {
            const auto& e = prof.env[pid][i];
            if (e.valid != 0u && e.entry_cycle > 0u) t0 = std::min(t0, e.entry_cycle);
        }
    }
    if (t0 == std::numeric_limits<uint64_t>::max()) {
        std::fclose(f);
        return;
    }

    std::fprintf(f, "{\"traceEvents\":[\n");
    bool first = true;
    auto emit_x = [&](const char* name, const char* cat, uint32_t pid, uint32_t tid,
                      uint64_t b, uint64_t e, uint32_t a0 = 0u, uint32_t a1 = 0u) {
        if (e < b || b < t0) return;
        const double ts = static_cast<double>(b - t0) / cycles_per_us;
        const double dur = static_cast<double>(e - b) / cycles_per_us;
        std::fprintf(f, "%s{\"name\":\"%s\",\"cat\":\"%s\",\"ph\":\"X\",\"pid\":%u,\"tid\":%u,"
                        "\"ts\":%.3f,\"dur\":%.3f,\"args\":{\"a0\":%u,\"a1\":%u}}\n",
                     first ? "" : ",", name, cat, pid, tid, ts, dur, a0, a1);
        first = false;
    };

    static constexpr const char* kPoolNames[5] = {"D_Dispatch", "W_Weights", "G_GMM", "S_SwiGLU", "C_Combine"};
    for (uint32_t pid = 0u; pid < p::kNumPools; ++pid) {
        std::fprintf(f, "%s{\"name\":\"process_name\",\"ph\":\"M\",\"pid\":%u,\"tid\":0,\"args\":{\"name\":\"%s\"}}\n",
                     first ? "" : ",", pid, kPoolNames[pid]);
        first = false;
        const uint32_t n = (pid == static_cast<uint32_t>(p::PoolId::kC))
                               ? p::combine::effective_pool_size(run)
                               : run.pool_map.pool_size[pid];
        for (uint32_t i = 0u; i < n && i < kMaxProfileWorkersPerPool; ++i) {
            const auto& e = prof.env[pid][i];
            if (e.valid != 0u && e.exit_cycle >= e.entry_cycle) {
                const uint32_t env_tid = (pid == static_cast<uint32_t>(p::PoolId::kG)) ? (i * 3u) : i;
                emit_x("pool_envelope", kPoolNames[pid], pid, env_tid, e.entry_cycle, e.exit_cycle,
                       static_cast<uint32_t>(e.work_units), 0u);
            }
        }
    }

    // Pool D detailed events
    const uint32_t nd = run.pool_map.pool_size[static_cast<uint32_t>(p::PoolId::kD)];
    if (nd <= kDispatchTraceMaxLanes) {
        const uint64_t stride = d::trace_lane_stride_words(kDispatchTraceLaneCap);
        for (uint32_t wid = 0u; wid < nd; ++wid) {
            const uint64_t* lane = prof.dispatch_trace + static_cast<uint64_t>(wid) * stride;
            if (lane[5] != d::kDispatchTraceMagic || lane[6] != d::kDispatchTraceSchema) continue;
            const uint64_t cnt = std::min<uint64_t>(lane[0], kDispatchTraceLaneCap);
            for (uint64_t i = 1u; i <= cnt; ++i) {
                const uint64_t* row = lane + i * d::kDispatchTraceWordsPerRow;
                emit_x(d::trace_event_name(static_cast<d::TraceEvent>(row[2])), "D",
                       static_cast<uint32_t>(p::PoolId::kD), wid, row[0], row[1],
                       static_cast<uint32_t>(row[3]), static_cast<uint32_t>(row[4]));
            }
        }
    }

    // Pool W fine-grained expand / wait_wfree / ready_pub events
    const uint32_t nw = run.pool_map.pool_size[static_cast<uint32_t>(p::PoolId::kW)];
    for (uint32_t wid = 0u; wid < nw && wid < p::kMaxAIVCores; ++wid) {
        const auto& wt = prof.weights_trace.workers[wid];
        const uint32_t cnt = std::min<uint32_t>(wt.count, w::kWeightsTraceCapPerWorker);
        for (uint32_t i = 0u; i < cnt; ++i) {
            const auto& ev = wt.events[i];
            const char* nm = "W_Other";
            switch (static_cast<w::WeightsTraceKind>(ev.kind)) {
                case w::WeightsTraceKind::kW1Expand: nm = "W1_Expand"; break;
                case w::WeightsTraceKind::kW2Expand: nm = "W2_Expand"; break;
                case w::WeightsTraceKind::kWaitWFree: nm = "W_WaitWFree"; break;
                case w::WeightsTraceKind::kBarrierWait: nm = "W_BarrierWait"; break;
                case w::WeightsTraceKind::kW1ReadyPub: nm = "W1_ReadyPub"; break;
                case w::WeightsTraceKind::kW2ReadyPub: nm = "W2_ReadyPub"; break;
                case w::WeightsTraceKind::kWaitCmd: nm = "W_WaitCmd"; break;
                default: break;
            }
            emit_x(nm, "W", static_cast<uint32_t>(p::PoolId::kW), wid, ev.begin_cycle, ev.end_cycle,
                   ev.expert, ev.slot);
        }
    }

    // Pool G 32-AIC tile, data-movement (MTE2/MTE1), compute (Cube), weight-sync, and idle-cause events.
    // Each AIC gets 3 grouped Perfetto tracks:
    //   tid = aic*3 + 0 : AIC xx [Tile]          (SharedGMM1 / SharedGMM2 / GMM1 / GMM2 / ActWait / FixSync / Idle)
    //   tid = aic*3 + 1 : AIC xx [DataMove_MTE2] (MTE2_GM2L1 + nested Load_K0_GM2L1)
    //   tid = aic*3 + 2 : AIC xx [Compute_Cube]  (Cube_MAD + nested MTE1_L12L0)
    const uint32_t ng = run.pool_map.pool_size[static_cast<uint32_t>(p::PoolId::kG)];
    const uint32_t gpid = static_cast<uint32_t>(p::PoolId::kG);
    for (uint32_t aic = 0u; aic < ng && aic < p::kMaxAICores; ++aic) {
        const uint32_t base_tid = aic * 3u;
        std::fprintf(f, ",{\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":%u,\"tid\":%u,\"args\":{\"name\":\"AIC %02u [Tile]\"}}\n", gpid, base_tid + 0u, aic);
        std::fprintf(f, ",{\"name\":\"thread_sort_index\",\"ph\":\"M\",\"pid\":%u,\"tid\":%u,\"args\":{\"sort_index\":%u}}\n", gpid, base_tid + 0u, base_tid + 0u);
        std::fprintf(f, ",{\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":%u,\"tid\":%u,\"args\":{\"name\":\"AIC %02u [DataMove_MTE2]\"}}\n", gpid, base_tid + 1u, aic);
        std::fprintf(f, ",{\"name\":\"thread_sort_index\",\"ph\":\"M\",\"pid\":%u,\"tid\":%u,\"args\":{\"sort_index\":%u}}\n", gpid, base_tid + 1u, base_tid + 1u);
        std::fprintf(f, ",{\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":%u,\"tid\":%u,\"args\":{\"name\":\"AIC %02u [Compute_Cube]\"}}\n", gpid, base_tid + 2u, aic);
        std::fprintf(f, ",{\"name\":\"thread_sort_index\",\"ph\":\"M\",\"pid\":%u,\"tid\":%u,\"args\":{\"sort_index\":%u}}\n", gpid, base_tid + 2u, base_tid + 2u);

        const auto& wt = prof.gmm_trace.workers[aic];
        const uint32_t cnt = std::min<uint32_t>(wt.count, p::kGmmTraceCapPerWorker);
        for (uint32_t i = 0u; i < cnt; ++i) {
            const auto& ev = wt.events[i];
            const char* nm = "GmmOther";
            uint32_t tid = base_tid;
            uint32_t a0 = ev.slot;
            uint32_t a1 = ev.n_tile;
            switch (static_cast<p::GmmTraceKind>(ev.kind)) {
                case p::GmmTraceKind::kGmm1Tile: nm = "GMM1"; break;
                case p::GmmTraceKind::kGmm2Tile: nm = "GMM2"; break;
                case p::GmmTraceKind::kSharedGmm1Tile: nm = "SharedGMM1"; break;
                case p::GmmTraceKind::kSharedGmm2Tile: nm = "SharedGMM2"; break;
                case p::GmmTraceKind::kMte2Prolog: nm = "Load_K0_GM2L1"; tid = base_tid + 1u; break;
                case p::GmmTraceKind::kMte2Span: nm = "MTE2_GM2L1"; tid = base_tid + 1u; break;
                case p::GmmTraceKind::kMte1Span: nm = "MTE1_L12L0"; tid = base_tid + 2u; break;
                case p::GmmTraceKind::kCubeSpan: nm = "Cube_MAD"; tid = base_tid + 2u; break;
                case p::GmmTraceKind::kActReadyWait: nm = "ActWait"; break;
                case p::GmmTraceKind::kMte2Retire: nm = "Mte2Retire"; break;
                case p::GmmTraceKind::kFixSync: nm = "FixSync"; break;
                case p::GmmTraceKind::kW1ReadySeen: nm = "G_W1ReadySeen"; a0 = ev.expert; a1 = ev.slot; break;
                case p::GmmTraceKind::kW2ReadySeen: nm = "G_W2ReadySeen"; a0 = ev.expert; a1 = ev.slot; break;
                case p::GmmTraceKind::kW1FreePub: nm = "G_W1FreePub"; a0 = ev.expert; a1 = ev.slot; break;
                case p::GmmTraceKind::kW2FreePub: nm = "G_W2FreePub"; a0 = ev.expert; a1 = ev.slot; break;
                case p::GmmTraceKind::kIdleWait:
                    switch (static_cast<p::GmmIdleCause>(ev.slot)) {
                        case p::GmmIdleCause::kWaitW1Ready: nm = "G_Idle_WaitW1"; break;
                        case p::GmmIdleCause::kWaitW2Ready: nm = "G_Idle_WaitW2"; break;
                        case p::GmmIdleCause::kWaitW1AndW2: nm = "G_Idle_WaitW1W2"; break;
                        case p::GmmIdleCause::kWaitXReady: nm = "G_Idle_WaitX"; break;
                        case p::GmmIdleCause::kWaitTailDrain: nm = "G_Idle_Tail"; break;
                        default: nm = "G_Idle_Other"; break;
                    }
                    break;
                default: break;
            }
            emit_x(nm, "G", gpid, tid, ev.begin_cycle, ev.end_cycle, a0, a1);
        }
    }

    // Pool S SwiGLU fine-grained schedule + slice pipeline events
    const uint32_t ns = run.pool_map.pool_size[static_cast<uint32_t>(p::PoolId::kS)];
    for (uint32_t wid = 0u; wid < ns && wid < p::kMaxAIVCores; ++wid) {
        const auto& st = prof.swiglu_trace.workers[wid];
        const uint32_t cnt = std::min<uint32_t>(st.count, p::swiglu::kSwigluTraceCapPerWorker);
        for (uint32_t i = 0u; i < cnt; ++i) {
            const auto& ev = st.events[i];
            const char* nm = "S_Other";
            switch (static_cast<p::swiglu::SwigluTraceKind>(ev.kind)) {
                case p::swiglu::SwigluTraceKind::kWaitPlan: nm = "S_WaitPlan"; break;
                case p::swiglu::SwigluTraceKind::kWaitGU: nm = "S_WaitGU"; break;
                case p::swiglu::SwigluTraceKind::kSlice: nm = "S_Slice"; break;
                case p::swiglu::SwigluTraceKind::kRowAlpha: nm = "S_RowAlpha"; break;
                case p::swiglu::SwigluTraceKind::kTilePipe: nm = "S_TilePipe"; break;
                case p::swiglu::SwigluTraceKind::kRetirePub: nm = "S_RetirePub"; break;
                case p::swiglu::SwigluTraceKind::kCheckoutEnd: nm = "S_CheckoutEnd"; break;
                case p::swiglu::SwigluTraceKind::kSharedBlockEmit: nm = "S_SharedEmit"; break;
                default: break;
            }
            emit_x(nm, "S", static_cast<uint32_t>(p::PoolId::kS), wid, ev.begin_cycle, ev.end_cycle,
                   ev.block_b, ev.slice_a);
        }
    }

    // Pool C Combine stage spans (native Pool C + dynamic Pool W Reduce helpers)
    const uint32_t nc = p::combine::full5_combine_total_workers(run);
    for (uint32_t wid = 0u; wid < nc && wid < kMaxProfileWorkersPerPool; ++wid) {
        const auto& r = prof.combine_light[wid];
        if (r.epoch != epoch) continue;
        const uint32_t cpid = static_cast<uint32_t>(p::PoolId::kC);
        if (r.ticks[pooled_combine_trace::first_send] && r.ticks[pooled_combine_trace::data_done] >= r.ticks[pooled_combine_trace::first_send])
            emit_x("C_SendData", "C", cpid, wid, r.ticks[pooled_combine_trace::first_send], r.ticks[pooled_combine_trace::data_done], r.send_rows, 0u);
        if (r.ticks[pooled_combine_trace::data_done] && r.ticks[pooled_combine_trace::notify_done] >= r.ticks[pooled_combine_trace::data_done])
            emit_x("C_NotifyReady", "C", cpid, wid, r.ticks[pooled_combine_trace::data_done], r.ticks[pooled_combine_trace::notify_done], 0u, 0u);
        if (r.ticks[pooled_combine_trace::first_reduce] && r.ticks[pooled_combine_trace::reduce_done] >= r.ticks[pooled_combine_trace::first_reduce])
            emit_x("C_Reduce", "C", cpid, wid, r.ticks[pooled_combine_trace::first_reduce], r.ticks[pooled_combine_trace::reduce_done], r.reduce_tokens, 0u);
    }

    std::fprintf(f, "]}\n");
    std::fclose(f);
}

}  // namespace full5_profile

#endif  // !__CCE__
