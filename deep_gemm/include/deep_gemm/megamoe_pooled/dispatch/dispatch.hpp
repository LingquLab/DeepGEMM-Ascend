#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// Ascend A5 standard v2 D-pool entry implementation (README.md §6.2, §7.3).
// Exposes __aicore__ void run_dispatch_pool(const RunConfig& run, uint32_t local_id, uint32_t pool_size).

#include <deep_gemm/megamoe_pooled/dispatch/engine.hpp>

#ifndef DEEP_GEMM_POOLED_DISPATCH_TRACE
#define DEEP_GEMM_POOLED_DISPATCH_TRACE 0
#endif

#ifdef __CCE__

#include <deep_gemm/megamoe_pooled/dispatch/transport.hpp>

namespace deep_gemm::megamoe_pooled::dispatch {

struct alignas(32) UbPeerMetaDesc {
    uint64_t remote_meta_base;   // peer d_recv_inbox + inbox_meta_off
    uint64_t remote_count_base;  // peer d_recv_inbox + inbox_count_rel_off(r, 0)
    uint32_t owned;              // 0 = not owned, 1 = owned remote peer, 2 = self rank
    uint32_t pad[3];
};
static_assert(sizeof(UbPeerMetaDesc) == 32u);

// 512-thread SIMT VF: fused Stage 1 + Stage 2a for DirectPull / single-rank (!compact_rid).
// Works for ANY T (including T=256/512/1024), 0 GM atomics, 0 src_expert_routes GM roundtrip,
// single asc_threadfence() between all inbox_meta and all inbox_counts.
template <int = 0>
__simt_vf__ __aicore__ __launch_bounds__(kDispatchSimtMetaThreads)
void vf_stage12a_direct_pull(
    __ubuf__ const UbPeerMetaDesc* peer_descs,
    __ubuf__ uint32_t* ub_err,
    __ubuf__ uint8_t* ub_own,
    __ubuf__ uint32_t* ub_cnt,
    __gm__ uint64_t* topk_idx,
    __gm__ uint32_t* topk_weights,
    __gm__ uint32_t* expect_mask,
    __gm__ uint32_t* return_map,
    uint32_t R,
    uint32_t r,
    uint32_t T,
    uint32_t Tmax,
    uint32_t P,
    uint32_t E,
    uint32_t L,
    uint32_t recv_slot_cap,
    uint32_t t_begin,
    uint32_t t_end,
    uint32_t local_id,
    uint32_t pool_size,
    uint32_t epoch
) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    for (uint32_t e = tid; e < E; e += kDispatchSimtMetaThreads) {
        ub_cnt[e] = 0u;
        const uint32_t peer = e / L;
        const uint32_t e_local = e % L;
        uint8_t own = 0u;
        if (peer == r) {
            if ((e_local % pool_size) == local_id) own = 1u;
        } else if (peer_descs[peer].owned == 1u) {
            own = 1u;
        }
        ub_own[e] = own;
    }
    if (tid < 8u) {
        ub_err[tid] = 0u;
    }
    asc_syncthreads();

    if (T > 0u) {
        for (uint32_t t = tid; t < T; t += kDispatchSimtMetaThreads) {
            const bool in_slice = (t >= t_begin && t < t_end);
            uint32_t mask = 0u;
            for (uint32_t p = 0u; p < P; ++p) {
                const uint32_t li = t * P + p;
                const int64_t e = static_cast<int64_t>(asc_ldcg(topk_idx + li));
                if (e == -1) {
                    if (in_slice) asc_stcg(return_map + li, kNone);
                    continue;
                }
                if (e < 0 || static_cast<uint64_t>(e) >= static_cast<uint64_t>(E)) {
                    if (asc_atomic_add(ub_err, 1u) == 0u) {
                        ub_err[1] = static_cast<uint32_t>(ErrorCode::kInvalidParamOrRoute);
                        ub_err[2] = li;
                        ub_err[3] = E;
                        ub_err[4] = static_cast<uint32_t>(e);
                    }
                    continue;
                }
                if (in_slice) {
                    mask |= (uint32_t{1} << p);
                    asc_stcg(return_map + li, p * Tmax + t);
                }
                const uint32_t eu = static_cast<uint32_t>(e);
                if (ub_own[eu] != 0u) {
                    const uint32_t slot = asc_atomic_add(ub_cnt + eu, 1u);
                    if (slot >= recv_slot_cap) {
                        if (asc_atomic_add(ub_err, 1u) == 0u) {
                            ub_err[1] = static_cast<uint32_t>(ErrorCode::kInsufficientCapacity);
                            ub_err[2] = eu;
                            ub_err[3] = recv_slot_cap;
                            ub_err[4] = slot + 1u;
                        }
                    } else {
                        const uint32_t dst_peer = eu / L;
                        const uint32_t e_local = eu % L;
                        const uint32_t alpha_bits = (topk_weights != nullptr) ? asc_ldcg(topk_weights + li) : 0u;
                        const uint64_t wire = pack_wire_meta_8b(li, alpha_bits);
                        const uint64_t meta_idx = (static_cast<uint64_t>(e_local) * R + r) * recv_slot_cap + slot;
                        auto* dst_meta = reinterpret_cast<__gm__ uint64_t*>(
                            static_cast<uintptr_t>(peer_descs[dst_peer].remote_meta_base));
                        asc_stcg(dst_meta + meta_idx, wire);
                    }
                }
            }
            if (in_slice) {
                asc_stcg(expect_mask + t, mask);
            }
        }
    }

    asc_syncthreads();
    if (ub_err[0] != 0u) return;

    // Single global fence retires Expect, ReturnMap, and all remote inbox_meta before counts!
    asc_threadfence();
    asc_syncthreads();

    for (uint32_t eu = tid; eu < E; eu += kDispatchSimtMetaThreads) {
        if (ub_own[eu] == 0u) continue;
        const uint32_t dst_peer = eu / L;
        const uint32_t e_local = eu % L;
        auto* dst_cnt = reinterpret_cast<__gm__ uint64_t*>(
            static_cast<uintptr_t>(peer_descs[dst_peer].remote_count_base));
        asc_stcg(dst_cnt + e_local, pack_epoch_count(epoch, ub_cnt[eu]));
    }
    asc_threadfence();
}

// 512-thread SIMT VF: zero-GM-atomic Stage 1 route scan & owned-expert bucketing for
// URMA / Push paths (!compact_rid, E <= 4096, ANY T). Each worker buckets ONLY its disjoint
// owned experts into src_expert_routes and writes src_expert_count without GM atomics.
template <int = 0>
__simt_vf__ __aicore__ __launch_bounds__(kDispatchSimtMetaThreads)
void vf_stage1_scan_owned_routes(
    __ubuf__ const UbPeerMetaDesc* peer_descs,
    __ubuf__ uint32_t* ub_err,
    __ubuf__ uint8_t* ub_own,
    __ubuf__ uint32_t* ub_cnt,
    __gm__ uint64_t* topk_idx,
    __gm__ uint32_t* topk_weights,
    __gm__ uint32_t* expect_mask,
    __gm__ uint32_t* return_map,
    __gm__ uint32_t* src_expert_count,
    __gm__ SrcRouteEntry* src_routes,
    uint32_t r,
    uint32_t T,
    uint32_t Tmax,
    uint32_t P,
    uint32_t E,
    uint32_t L,
    uint32_t src_slot_cap,
    uint32_t t_begin,
    uint32_t t_end,
    uint32_t local_id,
    uint32_t pool_size
) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    for (uint32_t e = tid; e < E; e += kDispatchSimtMetaThreads) {
        ub_cnt[e] = 0u;
        const uint32_t peer = e / L;
        const uint32_t e_local = e % L;
        uint8_t own = 0u;
        if (peer == r) {
            if ((e_local % pool_size) == local_id) own = 1u;
        } else if (peer_descs[peer].owned == 1u) {
            own = 1u;
        }
        ub_own[e] = own;
    }
    if (tid < 8u) {
        ub_err[tid] = 0u;
    }
    asc_syncthreads();

    if (T > 0u) {
        for (uint32_t t = tid; t < T; t += kDispatchSimtMetaThreads) {
            const bool in_slice = (t >= t_begin && t < t_end);
            uint32_t mask = 0u;
            for (uint32_t p = 0u; p < P; ++p) {
                const uint32_t li = t * P + p;
                const int64_t e = static_cast<int64_t>(asc_ldcg(topk_idx + li));
                if (e == -1) {
                    if (in_slice) asc_stcg(return_map + li, kNone);
                    continue;
                }
                if (e < 0 || static_cast<uint64_t>(e) >= static_cast<uint64_t>(E)) {
                    if (asc_atomic_add(ub_err, 1u) == 0u) {
                        ub_err[1] = static_cast<uint32_t>(ErrorCode::kInvalidParamOrRoute);
                        ub_err[2] = li;
                        ub_err[3] = E;
                        ub_err[4] = static_cast<uint32_t>(e);
                    }
                    continue;
                }
                const uint32_t rid = p * Tmax + t;
                if (in_slice) {
                    mask |= (uint32_t{1} << p);
                    asc_stcg(return_map + li, rid);
                }
                const uint32_t eu = static_cast<uint32_t>(e);
                if (ub_own[eu] != 0u) {
                    const uint32_t slot = asc_atomic_add(ub_cnt + eu, 1u);
                    if (slot >= src_slot_cap) {
                        if (asc_atomic_add(ub_err, 1u) == 0u) {
                            ub_err[1] = static_cast<uint32_t>(ErrorCode::kInsufficientCapacity);
                            ub_err[2] = eu;
                            ub_err[3] = src_slot_cap;
                            ub_err[4] = slot + 1u;
                        }
                    } else {
                        const uint32_t alpha_bits = (topk_weights != nullptr) ? asc_ldcg(topk_weights + li) : 0u;
                        const uint64_t flat = static_cast<uint64_t>(eu) * src_slot_cap + slot;
                        auto* dst = src_routes + flat;
                        asc_stcg(&dst->token_topk_idx, li);
                        asc_stcg(&dst->return_id, rid);
                        asc_stcg(&dst->alpha_bits, alpha_bits);
                        asc_stcg(&dst->reserved, 0u);
                    }
                }
            }
            if (in_slice) {
                asc_stcg(expect_mask + t, mask);
            }
        }
    }

    asc_syncthreads();
    if (ub_err[0] != 0u) return;

    for (uint32_t eu = tid; eu < E; eu += kDispatchSimtMetaThreads) {
        if (ub_own[eu] == 0u) continue;
        asc_stcg(src_expert_count + eu, ub_cnt[eu]);
    }
    asc_threadfence();
}

__aicore__ __forceinline__ bool dispatch_backend_uses_qp(uint32_t backend) {
    return backend == static_cast<uint32_t>(CommBackend::kUrma) ||
           backend == static_cast<uint32_t>(CommBackend::kTileXrUrma);
}

struct DeviceIO {
    const RunConfig& run;
    uint32_t local_id;
    uint32_t pool_size;
    DispatchQueue data_qs[kMaxDataQueuesPerWorker]{
        DispatchQueue{kUbWqeDataOff + 0u * kUbWqeQueueBytes},
        DispatchQueue{kUbWqeDataOff + 1u * kUbWqeQueueBytes},
        DispatchQueue{kUbWqeDataOff + 2u * kUbWqeQueueBytes},
        DispatchQueue{kUbWqeDataOff + 3u * kUbWqeQueueBytes},
    };
    uint32_t num_data_qs = 0u;
    DispatchQueue abort_q{kUbWqeAbortOff};
    uint32_t io_error = 0u;

    __aicore__ DeviceIO(const RunConfig& r, uint32_t lid, uint32_t psz)
        : run(r), local_id(lid), pool_size(psz) {}

    __aicore__ DispatchQueue* select_data_queue(const CommChannelDesc& ch) {
        for (uint32_t i = 0u; i < num_data_qs; ++i) {
            if (data_qs[i].matches(ch)) return &data_qs[i];
        }
        if (num_data_qs >= kMaxDataQueuesPerWorker) {
            io_error = 4u;
            return nullptr;
        }
        DispatchQueue* q = &data_qs[num_data_qs];
        if (!q->bind(ch, is_tilexr_fast_wqe_enabled(run))) {
            io_error = (q->error != 0u) ? q->error : 4u;
            return nullptr;
        }
        ++num_data_qs;
        return q;
    }

    __aicore__ int32_t select_data_queue_index(const CommChannelDesc& ch) {
        for (uint32_t i = 0u; i < num_data_qs; ++i) {
            if (data_qs[i].matches(ch)) return static_cast<int32_t>(i);
        }
        if (select_data_queue(ch) == nullptr) return -1;
        return static_cast<int32_t>(num_data_qs - 1u);
    }

    __aicore__ uint32_t src_slot_cap_override() const { return 0u; }
    __aicore__ uint32_t recv_slot_cap_override() const { return 0u; }
    __aicore__ uint32_t send_staging_rows_override() const { return 0u; }
    __aicore__ uint32_t payload_batch_rows() const { return kDefaultPayloadBatchRows; }
    __aicore__ uint32_t trace_lane_capacity_override() const { return 0u; }

    __aicore__ void barrier_ddr() const { DeviceMemOps::barrier_ddr(); }
    __aicore__ void backoff() const { DeviceMemOps::backoff(16u); }
    __aicore__ bool stopped() const { return poll_any_stop(run); }

    __aicore__ bool local_abort_active() const {
        const uint32_t ep = run.epoch;
        if (DeviceMemOps::load32(signal_ptr(run.workspace_base, run.regions.local_stop, 0u)) == ep) return true;
        for (uint32_t p = 0u; p < kNumPools; ++p) {
            if (DeviceMemOps::load32(signal_ptr(run.workspace_base, run.regions.abort_slots, p)) == ep) return true;
        }
        return false;
    }

    __aicore__ uint32_t transport_error() const {
        if (io_error != 0u) return io_error;
        for (uint32_t i = 0u; i < num_data_qs; ++i) {
            if (data_qs[i].error != 0u) return data_qs[i].error;
        }
        return abort_q.error;
    }

    // --- Private d_send_staging accessors ---

    __aicore__ __gm__ uint64_t* barrier_slot_ptr(const DispatchPrivateLayout& l, uint32_t worker) const {
        return region_ptr<uint64_t>(
            run.workspace_base, run.regions.d_send_staging,
            l.barrier_slots_off + static_cast<uint64_t>(worker) * kSignalStrideBytes);
    }

    __aicore__ void store_barrier_tag(const DispatchPrivateLayout& l, uint32_t worker, uint64_t tag) {
        DeviceMemOps::store64(barrier_slot_ptr(l, worker), tag);
    }

    __aicore__ uint64_t load_barrier_tag(const DispatchPrivateLayout& l, uint32_t worker) const {
        return DeviceMemOps::load64(barrier_slot_ptr(l, worker));
    }

    __aicore__ __gm__ uint32_t* ctrl_ptr(const DispatchPrivateLayout& l, CtrlScalarId id) const {
        return region_ptr<uint32_t>(
            run.workspace_base, run.regions.d_send_staging,
            l.ctrl_scalars_off + static_cast<uint64_t>(id) * kSignalStrideBytes);
    }

    __aicore__ void store_ctrl(const DispatchPrivateLayout& l, CtrlScalarId id, uint32_t val) {
        DeviceMemOps::store32(ctrl_ptr(l, id), val);
    }

    __aicore__ uint32_t load_ctrl(const DispatchPrivateLayout& l, CtrlScalarId id) const {
        return DeviceMemOps::load32(ctrl_ptr(l, id));
    }

    __aicore__ uint32_t atomic_add_ctrl(const DispatchPrivateLayout& l, CtrlScalarId id, uint32_t inc) {
        return asc_atomic_add(ctrl_ptr(l, id), inc);
    }

    __aicore__ __gm__ ErrorSlot* worker_error_ptr(const DispatchPrivateLayout& l, uint32_t worker) const {
        return region_ptr<ErrorSlot>(
            run.workspace_base, run.regions.d_send_staging,
            l.worker_errors_off + static_cast<uint64_t>(worker) * kErrorStrideBytes);
    }

    __aicore__ void clear_worker_error(const DispatchPrivateLayout& l, uint32_t worker) {
        DeviceMemOps::store32(&worker_error_ptr(l, worker)->record.epoch, 0u);
    }

    __aicore__ void record_worker_error(
        const DispatchPrivateLayout& l, uint32_t worker, const ErrorRecord& rec
    ) {
        auto* dst = worker_error_ptr(l, worker);
        if (DeviceMemOps::load32(&dst->record.epoch) == run.epoch) return;
        DeviceMemOps::store32(&dst->record.code, rec.code);
        DeviceMemOps::store32(&dst->record.object_kind, rec.object_kind);
        DeviceMemOps::store32(&dst->record.object_id, rec.object_id);
        DeviceMemOps::store32(&dst->record.expected, rec.expected);
        DeviceMemOps::store32(&dst->record.observed, rec.observed);
        DeviceMemOps::store32(&dst->record.origin_rank, rec.origin_rank);
        DeviceMemOps::store32(&dst->record.origin_pool, rec.origin_pool);
        release_signal_after_pipe_s(&dst->record.epoch, rec.epoch);
    }

    __aicore__ void publish_error_and_abort(const ErrorRecord& rec) {
        publish_pool_error_and_abort<DeviceMemOps>(
            run, PoolId::kD, static_cast<ErrorCode>(rec.code), static_cast<ObjectKind>(rec.object_kind),
            rec.object_id, rec.expected, rec.observed);
    }

    __aicore__ __gm__ uint32_t* src_expert_count_ptr(const DispatchPrivateLayout& l, uint32_t e_global) const {
        return region_ptr<uint32_t>(
            run.workspace_base, run.regions.d_send_staging,
            l.src_expert_count_off + static_cast<uint64_t>(e_global) * sizeof(uint32_t));
    }

    __aicore__ void store_src_expert_count(const DispatchPrivateLayout& l, uint32_t e_global, uint32_t val) {
        DeviceMemOps::store32(src_expert_count_ptr(l, e_global), val);
    }

    __aicore__ uint32_t load_src_expert_count(const DispatchPrivateLayout& l, uint32_t e_global) const {
        return DeviceMemOps::load32(src_expert_count_ptr(l, e_global));
    }

    __aicore__ uint32_t atomic_add_src_expert_count(const DispatchPrivateLayout& l, uint32_t e_global, uint32_t inc) {
        return asc_atomic_add(src_expert_count_ptr(l, e_global), inc);
    }

    __aicore__ __gm__ SrcRouteEntry* src_route_ptr(
        const DispatchPrivateLayout& l, uint32_t e_global, uint32_t slot
    ) const {
        const uint64_t idx = static_cast<uint64_t>(e_global) * l.src_slot_cap + slot;
        return region_ptr<SrcRouteEntry>(
            run.workspace_base, run.regions.d_send_staging,
            l.src_expert_routes_off + idx * sizeof(SrcRouteEntry));
    }

    __aicore__ void store_src_route(
        const DispatchPrivateLayout& l, uint32_t e_global, uint32_t slot, const SrcRouteEntry& entry
    ) {
        auto* p = src_route_ptr(l, e_global, slot);
        DeviceMemOps::store32(&p->token_topk_idx, entry.token_topk_idx);
        DeviceMemOps::store32(&p->return_id, entry.return_id);
        DeviceMemOps::store32(&p->alpha_bits, entry.alpha_bits);
        DeviceMemOps::store32(&p->reserved, entry.reserved);
    }

    __aicore__ SrcRouteEntry load_src_route(
        const DispatchPrivateLayout& l, uint32_t e_global, uint32_t slot
    ) const {
        auto* p = src_route_ptr(l, e_global, slot);
        return SrcRouteEntry{
            DeviceMemOps::load32(&p->token_topk_idx),
            DeviceMemOps::load32(&p->return_id),
            DeviceMemOps::load32(&p->alpha_bits),
            DeviceMemOps::load32(&p->reserved)};
    }

    __aicore__ __gm__ ExpertPlanEntry* expert_plan_ptr(const DispatchPrivateLayout& l, uint32_t e_local) const {
        return region_ptr<ExpertPlanEntry>(
            run.workspace_base, run.regions.d_send_staging,
            l.expert_plan_off + static_cast<uint64_t>(e_local) * sizeof(ExpertPlanEntry));
    }

    __aicore__ void store_expert_plan(const DispatchPrivateLayout& l, uint32_t e_local, const ExpertPlanEntry& p) {
        auto* dst = expert_plan_ptr(l, e_local);
        DeviceMemOps::store32(&dst->total_rows, p.total_rows);
        DeviceMemOps::store32(&dst->num_blocks, p.num_blocks);
        DeviceMemOps::store32(&dst->block_base_idx, p.block_base_idx);
        DeviceMemOps::store32(&dst->reserved, p.reserved);
    }

    __aicore__ ExpertPlanEntry load_expert_plan(const DispatchPrivateLayout& l, uint32_t e_local) const {
        auto* src = expert_plan_ptr(l, e_local);
        return ExpertPlanEntry{
            DeviceMemOps::load32(&src->total_rows),
            DeviceMemOps::load32(&src->num_blocks),
            DeviceMemOps::load32(&src->block_base_idx),
            DeviceMemOps::load32(&src->reserved)};
    }

    __aicore__ __gm__ uint32_t* expert_src_prefix_ptr(
        const DispatchPrivateLayout& l, uint32_t e_local, uint32_t idx
    ) const {
        const uint64_t flat = static_cast<uint64_t>(e_local) * (run.shape.num_ranks + 1u) + idx;
        return region_ptr<uint32_t>(
            run.workspace_base, run.regions.d_send_staging,
            l.expert_src_prefix_off + flat * sizeof(uint32_t));
    }

    __aicore__ void store_expert_src_prefix(
        const DispatchPrivateLayout& l, uint32_t e_local, uint32_t idx, uint32_t val
    ) {
        DeviceMemOps::store32(expert_src_prefix_ptr(l, e_local, idx), val);
    }

    __aicore__ uint32_t load_expert_src_prefix(
        const DispatchPrivateLayout& l, uint32_t e_local, uint32_t idx
    ) const {
        return DeviceMemOps::load32(expert_src_prefix_ptr(l, e_local, idx));
    }

    // --- External read-only inputs & public outputs ---

    __aicore__ int64_t load_topk_idx(uint64_t flat_tp) const {
        auto* p = reinterpret_cast<__gm__ const uint64_t*>(
            static_cast<uintptr_t>(run.topk_idx + flat_tp * sizeof(int64_t)));
        return static_cast<int64_t>(DeviceMemOps::load64(p));
    }

    __aicore__ uint32_t load_topk_weight_bits(uint64_t flat_tp) const {
        auto* p = reinterpret_cast<__gm__ const uint32_t*>(
            static_cast<uintptr_t>(run.topk_weights + flat_tp * sizeof(float)));
        return DeviceMemOps::load32(p);
    }

    __aicore__ void store_expect(uint32_t t, uint32_t mask) {
        auto* p = region_ptr<uint32_t>(run.workspace_base, run.regions.expect_mask,
                                       static_cast<uint64_t>(t) * sizeof(uint32_t));
        DeviceMemOps::store32(p, mask);
    }

    __aicore__ void store_return_map(uint64_t flat_tp, uint32_t rid) {
        auto* p = region_ptr<uint32_t>(run.workspace_base, run.regions.return_map,
                                       flat_tp * sizeof(uint32_t));
        DeviceMemOps::store32(p, rid);
    }

    __aicore__ void publish_route_ready(uint32_t epoch) {
        release_signal_after_pipe_s(signal_ptr(run.workspace_base, run.regions.route_ready, 0u), epoch);
    }

    __aicore__ void publish_expert_block_count(uint32_t e_local, uint32_t num_blocks, uint32_t epoch) {
        auto* slot = expert_count_slot_ptr(run.workspace_base, run.regions, e_local);
        DeviceMemOps::store32(&slot->count, num_blocks);
        release_signal_after_pipe_s(&slot->ready_epoch, epoch);
    }

    __aicore__ void store_expert_recv_stat(uint32_t src, uint32_t e_local, uint32_t cnt) {
        const uint64_t flat = static_cast<uint64_t>(src) * run.shape.local_experts() + e_local;
        auto* p = reinterpret_cast<__gm__ uint32_t*>(
            static_cast<uintptr_t>(run.expert_recv_stats + flat * sizeof(uint32_t)));
        DeviceMemOps::store32(p, cnt);
    }

    __aicore__ void add_cumulative_recv_stat(uint32_t e_local, int32_t delta) {
        auto* p = reinterpret_cast<__gm__ uint32_t*>(
            static_cast<uintptr_t>(run.cumulative_local_expert_recv_stats +
                                   static_cast<uint64_t>(e_local) * sizeof(int32_t)));
        const int32_t prev = static_cast<int32_t>(DeviceMemOps::load32(p));
        DeviceMemOps::store32(p, static_cast<uint32_t>(prev + delta));
    }

    __aicore__ bool acquire_block_free(uint32_t s, uint32_t expected_gen) const {
        return acquire_signal_eq(signal_ptr(run.workspace_base, run.regions.block_free, s), expected_gen);
    }

    __aicore__ void write_block_and_rows(uint32_t s, const BlockDesc& desc, const RowDesc* rows, uint32_t valid) {
        auto* ub_blk = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(kUbBlockBufOff));
        ub_blk[0] = desc.epoch;
        ub_blk[1] = desc.b;
        ub_blk[2] = desc.kind;
        ub_blk[3] = desc.expert;
        ub_blk[4] = desc.first;
        ub_blk[5] = desc.valid;
        ub_blk[6] = 0u;
        ub_blk[7] = 0u;

        auto* ub_rows = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(kUbRowBufOff));
        for (uint32_t m = 0u; m < valid; ++m) {
            const uint32_t base = m * 5u;
            ub_rows[base + 0u] = rows[m].src_rank;
            ub_rows[base + 1u] = rows[m].token;
            ub_rows[base + 2u] = rows[m].topk_pos;
            ub_rows[base + 3u] = rows[m].return_id;
            union {
                float f;
                uint32_t u;
            } a{rows[m].alpha};
            ub_rows[base + 4u] = a.u;
        }
        asc_sync_data_barrier(DSB_UB);
        pipe_fence<PIPE_S, PIPE_MTE3>(6u);

        auto* blk_gm = reinterpret_cast<__gm__ uint8_t*>(
            block_desc_ptr(run.workspace_base + run.regions.block_desc.offset, s));
        copy_ub_to_gm(blk_gm, reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(kUbBlockBufOff)),
                      1u, 32u, 32u, kWriteThroughShare);
        if (valid > 0u) {
            auto* rows_gm = reinterpret_cast<__gm__ uint8_t*>(
                row_desc_ptr(run.workspace_base, run.regions, s, 0u));
            const uint32_t row_bytes = valid * static_cast<uint32_t>(sizeof(RowDesc));
            copy_ub_to_gm(rows_gm, reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(kUbRowBufOff)),
                          1u, row_bytes, row_bytes, kWriteThroughShare);
        }
        pipe_fence<PIPE_MTE3, PIPE_S>(6u);
    }

    __aicore__ void publish_plan_ready(uint32_t s, uint32_t g) {
        release_signal_after_pipe_s(signal_ptr(run.workspace_base, run.regions.plan_ready, s), g);
    }

    __aicore__ void publish_x_ready(uint32_t s, uint32_t g) {
        release_signal_after_pipe_s(signal_ptr(run.workspace_base, run.regions.x_ready, s), g);
    }

    __aicore__ void publish_nblocks_and_d_end(uint32_t total_blocks, uint32_t epoch) {
        DeviceMemOps::store32(signal_ptr(run.workspace_base, run.regions.nblocks, 0u), total_blocks);
        release_signal_after_pipe_s(signal_ptr(run.workspace_base, run.regions.d_end, 0u), epoch);
    }

    // --- Local d_recv_inbox accessors ---

    __aicore__ uint64_t inbox_count_rel_off(const DispatchPrivateLayout& l, uint32_t src, uint32_t e_local) const {
        const uint64_t flat = static_cast<uint64_t>(src) * run.shape.local_experts() + e_local;
        return l.inbox_counts_off + flat * sizeof(uint64_t);
    }

    __aicore__ uint64_t inbox_meta_rel_off(
        const DispatchPrivateLayout& l, uint32_t e_local, uint32_t src, uint32_t idx
    ) const {
        const uint64_t flat =
            (static_cast<uint64_t>(e_local) * run.shape.num_ranks + src) * l.recv_slot_cap + idx;
        return l.inbox_meta_off + flat * l.meta_entry_bytes;
    }

    __aicore__ uint64_t inbox_chunk_ready_rel_off(
        const DispatchPrivateLayout& l, uint32_t src, uint32_t batch_id
    ) const {
        const uint64_t flat = static_cast<uint64_t>(src) * l.max_batches_per_src + batch_id;
        return l.inbox_chunk_ready_off + flat * kSignalStrideBytes;
    }

    __aicore__ void store_local_inbox_count(
        const DispatchPrivateLayout& l, uint32_t src, uint32_t e_local, uint64_t packed
    ) {
        auto* p = region_ptr<uint64_t>(run.workspace_base, run.regions.d_recv_inbox,
                                       inbox_count_rel_off(l, src, e_local));
        DeviceMemOps::store64(p, packed);
    }

    __aicore__ uint64_t load_local_inbox_count(
        const DispatchPrivateLayout& l, uint32_t src, uint32_t e_local
    ) const {
        auto* p = region_ptr<uint64_t>(run.workspace_base, run.regions.d_recv_inbox,
                                       inbox_count_rel_off(l, src, e_local));
        return DeviceMemOps::load64(p);
    }

    __aicore__ void store_local_inbox_meta(
        const DispatchPrivateLayout& l, uint32_t e_local, uint32_t src, uint32_t idx,
        const SrcRouteEntry& entry, uint32_t epoch
    ) {
        const uint64_t off = inbox_meta_rel_off(l, e_local, src, idx);
        if (l.compact_return_id) {
            auto* p = region_ptr<WireRoute16>(run.workspace_base, run.regions.d_recv_inbox, off);
            DeviceMemOps::store32(&p->token_topk_idx, entry.token_topk_idx);
            DeviceMemOps::store32(&p->return_id, entry.return_id);
            DeviceMemOps::store32(&p->alpha_bits, entry.alpha_bits);
            DeviceMemOps::store32(&p->epoch, epoch);
        } else {
            auto* p = region_ptr<uint64_t>(run.workspace_base, run.regions.d_recv_inbox, off);
            DeviceMemOps::store64(p, pack_wire_meta_8b(entry.token_topk_idx, entry.alpha_bits));
        }
    }

    __aicore__ bool load_local_inbox_meta(
        const DispatchPrivateLayout& l, uint32_t e_local, uint32_t src, uint32_t idx,
        uint32_t Tmax, uint32_t P, uint32_t expected_epoch, SrcRouteEntry& out
    ) const {
        const uint64_t off = inbox_meta_rel_off(l, e_local, src, idx);
        if (l.compact_return_id) {
            auto* p = region_ptr<WireRoute16>(run.workspace_base, run.regions.d_recv_inbox, off);
            const uint32_t ep = DeviceMemOps::load32(&p->epoch);
            if (ep != expected_epoch) return false;
            out.token_topk_idx = DeviceMemOps::load32(&p->token_topk_idx);
            out.return_id = DeviceMemOps::load32(&p->return_id);
            out.alpha_bits = DeviceMemOps::load32(&p->alpha_bits);
            out.reserved = 0u;
            return true;
        }
        auto* p = region_ptr<uint64_t>(run.workspace_base, run.regions.d_recv_inbox, off);
        const uint64_t rec = DeviceMemOps::load64(p);
        if ((static_cast<uint32_t>(rec) & kWireArrivalBit) == 0u) return false;
        unpack_wire_meta_8b(rec, out.token_topk_idx, out.alpha_bits);
        const uint32_t token = out.token_topk_idx / P;
        const uint32_t topk_pos = out.token_topk_idx % P;
        out.return_id = topk_pos * Tmax + token;
        out.reserved = 0u;
        return true;
    }

    static constexpr bool kSupportsUbBatch = true;
    static constexpr bool kSupportsFusedDirectPull = true;
    static constexpr bool kSupportsBatchedStage2 = true;
    static constexpr bool kSupportsFastWqeSend = true;

    struct FastWqeSendState {
        bool enabled = false;
        bool done = false;
        uint32_t n_peers = 0u;
        uint32_t wave = 0u;   // 0 = latency-critical first batch, 1 = SQ-grouped background batches
        uint32_t cur_q = 0u;
        uint32_t cur_peer_idx = 0u;
        uint64_t epoch_src_addr = 0u;
        uint32_t peer_rank[kMaxRanks]{};
        uint32_t peer_q_idx[kMaxRanks]{};
        uint32_t peer_total_rows[kMaxRanks]{};
        uint32_t peer_sent_rows[kMaxRanks]{};
        uint32_t peer_batch_id[kMaxRanks]{};
        uint64_t peer_active_off[kMaxRanks]{};
    };

    __aicore__ bool init_fast_wqe_send(const DispatchPrivateLayout& l, FastWqeSendState& st) {
        st = FastWqeSendState{};
#if !DG_DISPATCH_HAS_TILEXR_UDMA
        (void)l;
        return false;
#else
        const uint32_t R = run.shape.num_ranks;
        const uint32_t r = run.shape.rank;
        const uint32_t L = run.shape.local_experts();
        if (!is_tilexr_fast_wqe_enabled(run) || R <= 1u || L == 0u || L > kFastWqeMaxLocalExperts) {
            return false;
        }
        const uint32_t Tmax = run.shape.num_max_tokens_per_rank;
        const uint32_t H = run.shape.hidden;
        const uint64_t x_total = static_cast<uint64_t>(Tmax) * H;
        const uint64_t sf_total = static_cast<uint64_t>(Tmax) * sf1_row_bytes(H);

        auto* ub_pref = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(kUbFastWqePeerPrefOff));
        const uint32_t pref_stride = L + 1u;

        uint32_t count = 0u;
        for (uint32_t step = 0u; step + 1u < R; ++step) {
            const uint32_t peer = (r + 1u + step) % R;
            if (!owns_dispatch_peer(peer) || !peer_uses_push_payload(peer)) continue;
            const auto* ch = find_dispatch_channel(run, CommDirection::kDispatchInput, peer);
            if (ch == nullptr || !dispatch_backend_uses_qp(ch->backend)) return false;
            if (!registered_source(*ch, run.input_x, x_total) ||
                !registered_source(*ch, run.input_x_sf, sf_total)) {
                return false;
            }
            const int32_t qi = select_data_queue_index(*ch);
            if (qi < 0 || !data_qs[qi].has_fast_cache) return false;

            auto* p_pref = ub_pref + count * pref_stride;
            uint32_t running = 0u;
            p_pref[0] = 0u;
            for (uint32_t el = 0u; el < L; ++el) {
                running += load_src_expert_count(l, peer * L + el);
                p_pref[el + 1u] = running;
            }
            if (running == 0u) continue;  // No payload rows for this peer

            st.peer_rank[count] = peer;
            st.peer_q_idx[count] = static_cast<uint32_t>(qi);
            st.peer_total_rows[count] = running;
            st.peer_sent_rows[count] = 0u;
            st.peer_batch_id[count] = 0u;
            st.peer_active_off[count] = ch->remote_active_offset;
            ++count;
        }

        asc_sync_data_barrier(DSB_UB);
        st.n_peers = count;
        st.enabled = true;
        st.done = (count == 0u);
        if (count > 0u) {
            st.epoch_src_addr =
                run.workspace_base + run.regions.d_send_staging.offset + l.barrier_slots_off +
                static_cast<uint64_t>(local_id) * kSignalStrideBytes + 72u;
            DeviceMemOps::store32(reinterpret_cast<__gm__ uint32_t*>(static_cast<uintptr_t>(st.epoch_src_addr)),
                                  run.epoch);
            DeviceMemOps::barrier_ddr();
        }
        return true;
#endif
    }

    // Non-blocking SIMT 2-Row/4-SGE Fast-WQE + SQ-grouped background batch submission.
    // Returns true if forward progress was made, false if backpressured or done.
    __aicore__ bool step_fast_wqe_send_nonblocking(
        const DispatchPrivateLayout& l, FastWqeSendState& st,
        uint32_t& out_q_idx, uint32_t& out_ranges, uint32_t& out_rows, bool& out_backpressured
    ) {
        out_q_idx = 0u;
        out_ranges = 0u;
        out_rows = 0u;
        out_backpressured = false;
#if !DG_DISPATCH_HAS_TILEXR_UDMA
        (void)l;
        st.done = true;
        return false;
#else
        if (!st.enabled || st.done) return false;

        const uint32_t R = run.shape.num_ranks;
        const uint32_t r = run.shape.rank;
        const uint32_t L = run.shape.local_experts();
        const uint32_t P = run.shape.num_topk;
        const uint32_t H = run.shape.hidden;
        const uint32_t sf_bytes = static_cast<uint32_t>(sf1_row_bytes(H));
        const uint64_t stride = l.row_payload_stride;
        auto* src_routes = region_ptr<SrcRouteEntry>(
            run.workspace_base, run.regions.d_send_staging, l.src_expert_routes_off);
        auto* ub_ranges = reinterpret_cast<__ubuf__ DispatchFastWqeRange*>(static_cast<uintptr_t>(kUbFastWqeRangesOff));
        auto* ub_cache = reinterpret_cast<__ubuf__ DispatchTileXRPeerCacheEntry*>(
            static_cast<uintptr_t>(kUbFastWqePeerCacheOff));
        auto* ub_pref = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(kUbFastWqePeerPrefOff));
        auto* ub_out = reinterpret_cast<__ubuf__ uint64_t*>(static_cast<uintptr_t>(kUbFastWqeScratchOff));

        // Process ONE physical SQ per step (Wave 0: batch 0 across all peers on this SQ;
        // Wave 1: SQ-grouped background batches for all peers on this SQ, zero SQ ping-pong!).
        while (st.cur_q < num_data_qs) {
            const uint32_t qi = st.cur_q;
            DispatchQueue& q = data_qs[qi];
            if (!q.is_bound() || !q.has_fast_cache) {
                ++st.cur_q;
                st.cur_peer_idx = 0u;
                continue;
            }
            // Ensure any legacy Stage-2a scalar WQEs on this SQ are flushed before Fast-WQE staging.
            if (q.staged > 0u) q.flush();
            q.poll();
            if (q.error != 0u) return false;

            const uint32_t free_bb = q.free_sq_bbs();
            const uint32_t free_cq = q.free_cq_slots();
            if (free_bb < 3u || free_cq < 1u) {
                out_q_idx = qi;
                out_backpressured = true;
                return false;
            }

            uint32_t nr = 0u, jobs = 0u, bb = 0u, comps = 0u, total_rows_staged = 0u;
            bool sq_has_more = false;
            bool hit_backpressure = false;

            for (uint32_t pi = st.cur_peer_idx; pi < st.n_peers; ++pi) {
                if (st.peer_q_idx[pi] != qi) continue;
                while (st.peer_sent_rows[pi] < st.peer_total_rows[pi]) {
                    if (st.wave == 0u && st.peer_batch_id[pi] > 0u) break;
                    const uint32_t rem_peer = st.peer_total_rows[pi] - st.peer_sent_rows[pi];
                    const uint32_t batch_cap = l.payload_batch_rows;
                    const uint32_t batch_rem = rem_peer < batch_cap ? rem_peer : batch_cap;

                    // Cap chunk to fit in remaining UB (64 BBs) and SQ ring room.
                    const uint32_t ub_room_bb = kFastWqeMaxBatchBbs - bb;
                    const uint32_t sq_room_bb = (free_bb > bb) ? (free_bb - bb) : 0u;
                    const uint32_t room_bb = (ub_room_bb < sq_room_bb) ? ub_room_bb : sq_room_bb;
                    if (nr >= kFastWqeMaxRanges || room_bb < 3u || comps >= free_cq) {
                        sq_has_more = true;
                        hit_backpressure = (sq_room_bb < 3u || comps >= free_cq);
                        st.cur_peer_idx = pi;
                        goto launch_vf;
                    }
                    uint32_t max_rows = (room_bb - 1u) & ~1u;  // 2 BBs per 2 rows + 1 BB ready
                    if (max_rows == 0u) max_rows = 1u;
                    const uint32_t n = (batch_rem <= max_rows) ? batch_rem : max_rows;
                    const bool is_batch_end = (n == batch_rem);
                    const uint32_t data_jobs = (n + 1u) / 2u;
                    const uint32_t needed_bb = data_jobs * 2u + (is_batch_end ? 1u : 0u);
                    if (bb + needed_bb > kFastWqeMaxBatchBbs || bb + needed_bb > free_bb) {
                        sq_has_more = true;
                        hit_backpressure = (bb + needed_bb > free_bb);
                        st.cur_peer_idx = pi;
                        goto launch_vf;
                    }

                    const uint32_t peer = st.peer_rank[pi];
                    const uint32_t row0 = st.peer_sent_rows[pi];
                    const uint32_t batch_id = st.peer_batch_id[pi];
                    const uint64_t active_off = st.peer_active_off[pi];

                    auto* rg = ub_ranges + (nr++);
                    rg->inbox_rel = active_off + l.inbox_payload_off +
                                    (static_cast<uint64_t>(r) * l.recv_payload_rows_per_src + row0) * stride;
                    rg->ready_dst_rel = active_off + inbox_chunk_ready_rel_off(l, r, batch_id);
                    rg->epoch_addr = st.epoch_src_addr;
                    rg->peer = peer;
                    rg->peer_slot = pi;
                    rg->row_begin = row0;
                    rg->rows = n;
                    rg->bb_begin = bb;
                    rg->job_begin = jobs;
                    jobs += data_jobs + (is_batch_end ? 1u : 0u);
                    rg->job_end = jobs;
                    rg->ready = is_batch_end ? 1u : 0u;
                    const bool checkpoint = is_batch_end || (comps + 1u == free_cq);
                    rg->flags = checkpoint ? DispatchQueue::kOrderedCompletionFlags : 0u;
                    rg->reserved = 0u;
                    if (checkpoint) ++comps;

                    bb += needed_bb;
                    total_rows_staged += n;
                    st.peer_sent_rows[pi] += n;
                    if (is_batch_end) {
                        ++st.peer_batch_id[pi];
                        if (st.wave == 0u) break;
                    }
                }
            }

        launch_vf:
            if (bb > 0u) {
                q.load_peer_cache_to_ub(ub_cache, R);
                asc_sync_data_barrier(DSB_UB);
                pipe_fence<PIPE_S, PIPE_V>(5u);
                asc_vf_call<vf_build_dispatch_fast_wqes<>>(
                    dim3(kDispatchSimtWqeThreads, 1, 1),
                    ub_ranges, ub_cache, ub_pref, ub_out,
                    src_routes, l.src_slot_cap, L, P, H, sf_bytes,
                    run.input_x, run.input_x_sf,
                    jobs, q.head, q.sq_depth(), q.local_token_hi);
                pipe_fence<PIPE_V, PIPE_S>(5u);
                const bool do_commit = (ub_ranges[nr - 1u].flags != 0u);
                q.flush_fast_wqe_bbs(
                    reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(kUbFastWqeScratchOff)),
                    bb, comps, do_commit);
                out_q_idx = qi;
                out_ranges = nr;
                out_rows = total_rows_staged;
                if (!sq_has_more) {
                    ++st.cur_q;
                    st.cur_peer_idx = 0u;
                    if (st.cur_q >= num_data_qs) {
                        if (st.wave == 0u) {
                            st.wave = 1u;
                            st.cur_q = 0u;
                            st.cur_peer_idx = 0u;
                        } else {
                            st.done = true;
                        }
                    }
                }
                return true;
            }
            if (hit_backpressure) {
                out_q_idx = qi;
                out_backpressured = true;
                return false;
            }
            // Nothing left on this SQ in the current wave -> advance SQ
            ++st.cur_q;
            st.cur_peer_idx = 0u;
        }

        if (st.wave == 0u) {
            st.wave = 1u;
            st.cur_q = 0u;
            st.cur_peer_idx = 0u;
            return true;  // Yield 1 turn to local Recv-Emit before background wave!
        }
        st.done = true;
        return false;
#endif
    }

    __aicore__ bool can_use_fused_stage12a(const DispatchPrivateLayout& l) const {
        const uint32_t R = run.shape.num_ranks;
        const uint32_t r = run.shape.rank;
        const uint32_t E = run.shape.num_experts;
        const uint32_t L = run.shape.local_experts();
        const uint32_t P = run.shape.num_topk;
        if (l.compact_return_id || P == 0u || P > kMaxTopk || E == 0u || E > 4096u ||
            L == 0u || R == 0u || R > kMaxRanks) {
            return false;
        }
        for (uint32_t peer = 0u; peer < R; ++peer) {
            if (peer == r) continue;
            const auto* ch = find_dispatch_channel(run, CommDirection::kDispatchInput, peer);
            if (ch == nullptr) return false;
            if (!channel_supports_mte_direct_pull(*ch, run.shape.num_max_tokens_per_rank, run.shape.hidden)) {
                return false;
            }
        }
        return true;
    }

    template <bool kRecordTs>
    __aicore__ bool stage1_and_stage2a_direct_pull_ub(
        const DispatchPrivateLayout& l,
        uint32_t epoch,
        uint32_t& valid_routes_out,
        uint32_t& owned_remote_peers_out,
        uint32_t& total_remote_routes_out,
        uint64_t& t_scan_end_out,
        uint64_t& t_meta_end_out,
        uint64_t& t_cnt_end_out,
        ErrorCode& err_code,
        ObjectKind& err_kind,
        uint32_t& err_obj_id,
        uint32_t& err_expected,
        uint32_t& err_observed
    ) {
        const uint32_t R = run.shape.num_ranks;
        const uint32_t r = run.shape.rank;
        const uint32_t T = run.shape.num_tokens;
        const uint32_t Tmax = run.shape.num_max_tokens_per_rank;
        const uint32_t P = run.shape.num_topk;
        const uint32_t E = run.shape.num_experts;
        const uint32_t L = run.shape.local_experts();

        // Compact UB layout (16384 .. 38976 B, < 39 KiB of 256 KiB UB, supports ANY T!)
        constexpr uint32_t kUbSimtPeerDescOff = 16384u;  // 2048 B: 64 x 32 B UbPeerMetaDesc
        constexpr uint32_t kUbSimtErrOff = 18432u;       //   64 B: error mailbox
        constexpr uint32_t kUbSimtOwnOff = 18496u;       // 4096 B: uint8_t[4096]
        constexpr uint32_t kUbSimtCntOff = 22592u;       // 16384 B: uint32_t[4096]

        auto* ub_descs = reinterpret_cast<__ubuf__ UbPeerMetaDesc*>(static_cast<uintptr_t>(kUbSimtPeerDescOff));
        auto* ub_err = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(kUbSimtErrOff));
        auto* ub_own = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(kUbSimtOwnOff));
        auto* ub_cnt = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(kUbSimtCntOff));

        uint32_t n_owned_peers = 0u;
        const uint64_t meta_total_bytes =
            static_cast<uint64_t>(L) * R * l.recv_slot_cap * sizeof(uint64_t);
        const uint64_t cnt_total_bytes = static_cast<uint64_t>(L) * sizeof(uint64_t);

        for (uint32_t peer = 0u; peer < R; ++peer) {
            if (peer == r) {
                ub_descs[peer].remote_meta_base =
                    run.workspace_base + run.regions.d_recv_inbox.offset + l.inbox_meta_off;
                ub_descs[peer].remote_count_base =
                    run.workspace_base + run.regions.d_recv_inbox.offset + inbox_count_rel_off(l, r, 0u);
                ub_descs[peer].owned = 2u;
                continue;
            }
            if (!owns_dispatch_peer(peer)) {
                ub_descs[peer].remote_meta_base = 0u;
                ub_descs[peer].remote_count_base = 0u;
                ub_descs[peer].owned = 0u;
                continue;
            }
            const auto* ch = find_dispatch_channel(run, CommDirection::kDispatchInput, peer);
            uint64_t r_meta = 0u, r_cnt = 0u;
            if (ch == nullptr ||
                !remote_address(*ch, false, l.inbox_meta_off, meta_total_bytes, r_meta) ||
                !remote_address(*ch, false, inbox_count_rel_off(l, r, 0u), cnt_total_bytes, r_cnt)) {
                io_error = 2u;
                err_code = ErrorCode::kTransportFailure;
                err_kind = ObjectKind::kCommQueue;
                err_obj_id = peer;
                err_expected = 0u;
                err_observed = io_error;
                return false;
            }
            ub_descs[peer].remote_meta_base = r_meta;
            ub_descs[peer].remote_count_base = r_cnt;
            ub_descs[peer].owned = 1u;
            ++n_owned_peers;
        }
        owned_remote_peers_out = n_owned_peers;
        valid_routes_out = 0u;
        total_remote_routes_out = 0u;

        const uint32_t t_begin = (T * local_id) / pool_size;
        const uint32_t t_end = (T * (local_id + 1u)) / pool_size;
        auto* topk_idx_ptr = reinterpret_cast<__gm__ uint64_t*>(static_cast<uintptr_t>(run.topk_idx));
        auto* topk_wgt_ptr = reinterpret_cast<__gm__ uint32_t*>(static_cast<uintptr_t>(run.topk_weights));
        auto* exp_ptr = region_ptr<uint32_t>(run.workspace_base, run.regions.expect_mask, 0u);
        auto* ret_ptr = region_ptr<uint32_t>(run.workspace_base, run.regions.return_map, 0u);

        asc_sync_data_barrier(DSB_UB);
        pipe_fence<PIPE_S, PIPE_V>(5u);
        asc_vf_call<vf_stage12a_direct_pull<>>(
            dim3(kDispatchSimtMetaThreads, 1, 1),
            ub_descs, ub_err, ub_own, ub_cnt,
            topk_idx_ptr, topk_wgt_ptr, exp_ptr, ret_ptr,
            R, r, T, Tmax, P, E, L, l.recv_slot_cap,
            t_begin, t_end, local_id, pool_size, epoch);
        pipe_fence<PIPE_V, PIPE_S>(5u);

        if constexpr (kRecordTs) {
            const uint64_t t_done = DeviceMemOps::now_cycle();
            t_scan_end_out = t_done;
            t_meta_end_out = t_done;
            t_cnt_end_out = t_done;
        }

        if (ub_err[0] != 0u) {
            err_code = static_cast<ErrorCode>(ub_err[1]);
            err_kind = ObjectKind::kNone;
            err_obj_id = ub_err[2];
            err_expected = ub_err[3];
            err_observed = ub_err[4];
            return false;
        }
        valid_routes_out = (t_end - t_begin) * P;
        return true;
    }

    // Batched Stage 2a for non-fused paths (kMte push, compact_rid, T*P > 4096, or URMA/TileXR QP):
    // Pass 1 issues all self & remote inbox_meta with ZERO per-expert DSB_DDR;
    // ONE single DSB_DDR retires all metadata;
    // Pass 2 issues ONE contiguous L*8 B inbox_counts write per owned peer!
    template <bool kRecordTs>
    __aicore__ bool stage2_send_owned_peers_ub(
        const DispatchPrivateLayout& l,
        uint32_t epoch,
        uint32_t& owned_remote_peers_out,
        uint32_t& total_remote_routes_out,
        uint64_t& t_meta_end_out,
        uint64_t& t_cnt_end_out,
        ErrorCode& err_code,
        ObjectKind& err_kind,
        uint32_t& err_obj_id,
        uint32_t& err_expected,
        uint32_t& err_observed
    ) {
        const uint32_t R = run.shape.num_ranks;
        const uint32_t r = run.shape.rank;
        const uint32_t L = run.shape.local_experts();
        const uint32_t meta_b = l.meta_entry_bytes;

        constexpr uint32_t kUbS2SrcOff = 16384u;      // 16 KiB: up to 1024 x SrcRouteEntry (16B)
        constexpr uint32_t kUbS2MetaOff = 159744u;    // 64 KiB rotating MTE3 pack buffer
        constexpr uint32_t kUbS2MetaCap = 65536u;
        constexpr uint32_t kUbS2CntOff = 143360u;     // 16 KiB contiguous L*8 B count buffer

        uint32_t meta_cursor = 0u;  // 32B-aligned byte cursor inside kUbS2MetaOff
        auto flush_meta_ub_if_needed = [&](uint32_t need_bytes) __aicore__ {
            const uint32_t aligned_need = (need_bytes + 31u) & ~31u;
            if (meta_cursor + aligned_need > kUbS2MetaCap) {
                pipe_fence<PIPE_MTE3, PIPE_S>(6u);
                meta_cursor = 0u;
            }
        };

        auto pack_and_mte3_meta = [&](uint32_t e_global, uint32_t cnt, uint64_t dst_addr) __aicore__ {
            constexpr uint32_t kChunk = 1024u;
            auto* ub_src = reinterpret_cast<__ubuf__ const uint32_t*>(static_cast<uintptr_t>(kUbS2SrcOff));
            for (uint32_t base = 0u; base < cnt; base += kChunk) {
                const uint32_t n = (cnt - base < kChunk) ? (cnt - base) : kChunk;
                const uint32_t src_bytes = n * static_cast<uint32_t>(sizeof(SrcRouteEntry));
                const uint32_t dst_bytes = n * meta_b;
                flush_meta_ub_if_needed(dst_bytes);
                copy_gm_to_ub(
                    reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(kUbS2SrcOff)),
                    reinterpret_cast<__gm__ uint8_t*>(src_route_ptr(l, e_global, base)),
                    1u, src_bytes, src_bytes, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                pipe_fence<PIPE_MTE2, PIPE_S>(6u);
                const uint32_t dst_ub_off = kUbS2MetaOff + meta_cursor;
                if (l.compact_return_id) {
                    auto* dst32 = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(dst_ub_off));
                    for (uint32_t i = 0u; i < n; ++i) {
                        const uint32_t s = i * 4u;
                        dst32[s + 0u] = ub_src[s + 0u];
                        dst32[s + 1u] = ub_src[s + 1u];
                        dst32[s + 2u] = ub_src[s + 2u];
                        dst32[s + 3u] = epoch;
                    }
                } else {
                    auto* dst64 = reinterpret_cast<__ubuf__ uint64_t*>(static_cast<uintptr_t>(dst_ub_off));
                    for (uint32_t i = 0u; i < n; ++i) {
                        const uint32_t s = i * 4u;
                        dst64[i] = pack_wire_meta_8b(ub_src[s + 0u], ub_src[s + 2u]);
                    }
                }
                asc_sync_data_barrier(DSB_UB);
                pipe_fence<PIPE_S, PIPE_MTE3>(6u);
                pipe_fence<PIPE_S, PIPE_MTE2>(6u);
                auto* dst_gm = reinterpret_cast<__gm__ uint8_t*>(
                    static_cast<uintptr_t>(dst_addr + static_cast<uint64_t>(base) * meta_b));
                copy_ub_to_gm(dst_gm, reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(dst_ub_off)),
                              1u, dst_bytes, dst_bytes, kWriteThroughShare);
                meta_cursor += (dst_bytes + 31u) & ~31u;
            }
        };

        // Pass 1a: Self-rank inbox_meta (NO per-expert DSB_DDR!)
        for (uint32_t e_local = local_id; e_local < L; e_local += pool_size) {
            if (stopped()) return false;
            const uint32_t e_global = r * L + e_local;
            const uint32_t cnt = load_src_expert_count(l, e_global);
            if (cnt > l.recv_slot_cap) {
                err_code = ErrorCode::kInsufficientCapacity;
                err_kind = ObjectKind::kNone;
                err_obj_id = e_local;
                err_expected = l.recv_slot_cap;
                err_observed = cnt;
                return false;
            }
            if (cnt > 0u) {
                const uint64_t dst_addr =
                    run.workspace_base + run.regions.d_recv_inbox.offset + inbox_meta_rel_off(l, e_local, r, 0u);
                pack_and_mte3_meta(e_global, cnt, dst_addr);
            }
        }

        // Pass 1b: Remote owned kMte peers' inbox_meta (back-to-back, ZERO intermediate DSB_DDR!)
        uint32_t owned_mte_peers[kMaxRanks];
        uint32_t n_mte_peers = 0u;
        uint32_t owned_qp_peers[kMaxRanks];
        uint32_t n_qp_peers = 0u;
        uint32_t remote_routes = 0u;

        if (R > 1u) {
            for (uint32_t step = 0u; step + 1u < R; ++step) {
                if (stopped()) return false;
                const uint32_t peer = (r + 1u + step) % R;
                if (!owns_dispatch_peer(peer)) continue;
                const auto* ch = find_dispatch_channel(run, CommDirection::kDispatchInput, peer);
                if (ch == nullptr) {
                    io_error = 1u;
                    err_code = ErrorCode::kTransportFailure;
                    err_kind = ObjectKind::kCommQueue;
                    err_obj_id = peer;
                    err_expected = 0u;
                    err_observed = io_error;
                    return false;
                }
                if (ch->backend == static_cast<uint32_t>(CommBackend::kMte)) {
                    owned_mte_peers[n_mte_peers++] = peer;
                    for (uint32_t e_local = 0u; e_local < L; ++e_local) {
                        const uint32_t e_global = peer * L + e_local;
                        const uint32_t cnt = load_src_expert_count(l, e_global);
                        if (cnt > l.recv_slot_cap) {
                            pipe_fence<PIPE_MTE3, PIPE_S>(6u);
                            err_code = ErrorCode::kInsufficientCapacity;
                            err_kind = ObjectKind::kNone;
                            err_obj_id = e_global;
                            err_expected = l.recv_slot_cap;
                            err_observed = cnt;
                            return false;
                        }
                        if (cnt == 0u) continue;
                        remote_routes += cnt;
                        const uint64_t rel_off = inbox_meta_rel_off(l, e_local, r, 0u);
                        const uint64_t bytes = static_cast<uint64_t>(cnt) * meta_b;
                        uint64_t dst_addr = 0u;
                        if (!remote_address(*ch, false, rel_off, bytes, dst_addr)) {
                            io_error = 2u;
                            pipe_fence<PIPE_MTE3, PIPE_S>(6u);
                            err_code = ErrorCode::kTransportFailure;
                            err_kind = ObjectKind::kCommQueue;
                            err_obj_id = peer;
                            err_expected = 0u;
                            err_observed = io_error;
                            return false;
                        }
                        pack_and_mte3_meta(e_global, cnt, dst_addr);
                    }
                } else {
                    owned_qp_peers[n_qp_peers++] = peer;
                }
            }
        }
        owned_remote_peers_out = n_mte_peers + n_qp_peers;

        // ONE SINGLE fence + ONE SINGLE DSB_DDR for all self + kMte inbox_meta!
        pipe_fence<PIPE_MTE3, PIPE_S>(6u);
        DeviceMemOps::barrier_ddr();
        if constexpr (kRecordTs) {
            t_meta_end_out = DeviceMemOps::now_cycle();
        }

        // Pass 2a: Self-rank inbox_counts
        for (uint32_t e_local = local_id; e_local < L; e_local += pool_size) {
            const uint32_t cnt = load_src_expert_count(l, r * L + e_local);
            store_local_inbox_count(l, r, e_local, pack_epoch_count(epoch, cnt));
        }

        // Pass 2b: Remote kMte peers' contiguous L*8 B inbox_counts (ONE burst per peer!)
        if (n_mte_peers > 0u) {
            const uint32_t cnt_bytes = L * static_cast<uint32_t>(sizeof(uint64_t));
            const uint32_t cnt_stride_u64 = ((cnt_bytes + 31u) & ~31u) / 8u;
            const uint64_t rel_off = inbox_count_rel_off(l, r, 0u);
            if (static_cast<uint64_t>(n_mte_peers) * cnt_stride_u64 * 8u <= 16384u) {
                auto* ub_cnts = reinterpret_cast<__ubuf__ uint64_t*>(static_cast<uintptr_t>(kUbS2CntOff));
                for (uint32_t pi = 0u; pi < n_mte_peers; ++pi) {
                    const uint32_t peer = owned_mte_peers[pi];
                    auto* pbuf = ub_cnts + pi * cnt_stride_u64;
                    for (uint32_t e_local = 0u; e_local < L; ++e_local) {
                        const uint32_t cnt = load_src_expert_count(l, peer * L + e_local);
                        pbuf[e_local] = pack_epoch_count(epoch, cnt);
                    }
                }
                asc_sync_data_barrier(DSB_UB);
                pipe_fence<PIPE_S, PIPE_MTE3>(6u);
                for (uint32_t pi = 0u; pi < n_mte_peers; ++pi) {
                    const uint32_t peer = owned_mte_peers[pi];
                    const auto* ch = find_dispatch_channel(run, CommDirection::kDispatchInput, peer);
                    uint64_t dst_addr = 0u;
                    if (ch == nullptr || !remote_address(*ch, false, rel_off, cnt_bytes, dst_addr)) {
                        io_error = 2u;
                        pipe_fence<PIPE_MTE3, PIPE_S>(6u);
                        err_code = ErrorCode::kTransportFailure;
                        err_kind = ObjectKind::kCommQueue;
                        err_obj_id = peer;
                        err_expected = 0u;
                        err_observed = io_error;
                        return false;
                    }
                    auto* src_ub = reinterpret_cast<__ubuf__ uint8_t*>(
                        static_cast<uintptr_t>(kUbS2CntOff + pi * cnt_stride_u64 * 8u));
                    copy_ub_to_gm(reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(dst_addr)),
                                  src_ub, 1u, cnt_bytes, cnt_bytes, kWriteThroughShare);
                }
                pipe_fence<PIPE_MTE3, PIPE_S>(6u);
            } else {
                // Huge L fallback: scalar store64 (still only ONE DSB_DDR already done above!)
                for (uint32_t pi = 0u; pi < n_mte_peers; ++pi) {
                    const uint32_t peer = owned_mte_peers[pi];
                    const auto* ch = find_dispatch_channel(run, CommDirection::kDispatchInput, peer);
                    for (uint32_t e_local = 0u; e_local < L; ++e_local) {
                        uint64_t dst_addr = 0u;
                        const uint64_t e_off = inbox_count_rel_off(l, r, e_local);
                        if (ch == nullptr || !remote_address(*ch, false, e_off, sizeof(uint64_t), dst_addr)) {
                            io_error = 2u;
                            err_code = ErrorCode::kTransportFailure;
                            err_kind = ObjectKind::kCommQueue;
                            err_obj_id = peer;
                            err_expected = 0u;
                            err_observed = io_error;
                            return false;
                        }
                        const uint32_t cnt = load_src_expert_count(l, peer * L + e_local);
                        DeviceMemOps::store64(reinterpret_cast<__gm__ uint64_t*>(static_cast<uintptr_t>(dst_addr)),
                                              pack_epoch_count(epoch, cnt));
                    }
                }
            }
        }

        // Pass 2c: Remote QP peers (pack meta + contiguous L*8 B counts into per-worker
        // 8 KiB meta_send_staging_off once per peer -> 1 DSB_DDR + ordered WQEs + 1 flush).
        if (n_qp_peers > 0u) {
            const uint64_t worker_bytes = DispatchPrivateLayout::kMetaSendStagingPerWorkerBytes;
            const uint64_t staging_base =
                run.workspace_base + run.regions.d_send_staging.offset + l.meta_send_staging_off +
                static_cast<uint64_t>(local_id) * worker_bytes;
            uint64_t staging_used = 0u;
            const uint64_t cnt_bytes = static_cast<uint64_t>(L) * sizeof(uint64_t);

            for (uint32_t pi = 0u; pi < n_qp_peers; ++pi) {
                if (stopped()) return false;
                const uint32_t peer = owned_qp_peers[pi];
                const auto* ch = find_dispatch_channel(run, CommDirection::kDispatchInput, peer);
                if (ch == nullptr) { io_error = 1u; return false; }
                DispatchQueue* q = select_data_queue(*ch);
                if (q == nullptr) {
                    err_code = ErrorCode::kTransportFailure;
                    err_kind = ObjectKind::kCommQueue;
                    err_obj_id = peer;
                    err_expected = 0u;
                    err_observed = transport_error();
                    return false;
                }

                // Compute total staging bytes for this peer (all meta + contiguous counts)
                uint64_t peer_total_bytes = (cnt_bytes + 31u) & ~uint64_t{31u};
                for (uint32_t e_local = 0u; e_local < L; ++e_local) {
                    const uint32_t e_global = peer * L + e_local;
                    const uint32_t cnt = load_src_expert_count(l, e_global);
                    if (cnt > l.recv_slot_cap) {
                        err_code = ErrorCode::kInsufficientCapacity;
                        err_kind = ObjectKind::kNone;
                        err_obj_id = e_global;
                        err_expected = l.recv_slot_cap;
                        err_observed = cnt;
                        return false;
                    }
                    remote_routes += cnt;
                    peer_total_bytes += ((static_cast<uint64_t>(cnt) * meta_b) + 31u) & ~uint64_t{31u};
                }
                if (peer_total_bytes > worker_bytes) {
                    // Fallback to per-expert path when a single peer exceeds private staging
                    for (uint32_t e_local = 0u; e_local < L; ++e_local) {
                        const uint32_t e_global = peer * L + e_local;
                        const uint32_t cnt = load_src_expert_count(l, e_global);
                        if (cnt > 0u && !send_peer_meta(l, peer, e_local, e_global, cnt, epoch)) {
                            err_code = ErrorCode::kTransportFailure;
                            err_kind = ObjectKind::kCommQueue;
                            err_obj_id = peer;
                            err_expected = 0u;
                            err_observed = transport_error();
                            return false;
                        }
                        if (!send_peer_count(l, peer, e_local, pack_epoch_count(epoch, cnt))) {
                            err_code = ErrorCode::kTransportFailure;
                            err_kind = ObjectKind::kCommQueue;
                            err_obj_id = peer;
                            err_expected = 0u;
                            err_observed = transport_error();
                            return false;
                        }
                    }
                    q->flush();
                    staging_used = 0u;
                    continue;
                }

                if (staging_used + peer_total_bytes > worker_bytes) {
                    if (!drain_all_data_queues()) {
                        err_code = ErrorCode::kTransportFailure;
                        err_kind = ObjectKind::kCommQueue;
                        err_obj_id = peer;
                        err_expected = 0u;
                        err_observed = transport_error();
                        return false;
                    }
                    staging_used = 0u;
                }

                const uint64_t peer_stg_start = staging_base + staging_used;
                uint64_t cur = peer_stg_start;
                for (uint32_t e_local = 0u; e_local < L; ++e_local) {
                    const uint32_t e_global = peer * L + e_local;
                    const uint32_t cnt = load_src_expert_count(l, e_global);
                    if (cnt == 0u) continue;
                    pack_and_mte3_meta(e_global, cnt, cur);
                    cur += ((static_cast<uint64_t>(cnt) * meta_b) + 31u) & ~uint64_t{31u};
                }
                const uint64_t cnt_stg = cur;
                for (uint32_t e_local = 0u; e_local < L; ++e_local) {
                    const uint32_t cnt = load_src_expert_count(l, peer * L + e_local);
                    DeviceMemOps::store64(
                        reinterpret_cast<__gm__ uint64_t*>(static_cast<uintptr_t>(cnt_stg + e_local * 8u)),
                        pack_epoch_count(epoch, cnt));
                }
                pipe_fence<PIPE_MTE3, PIPE_S>(6u);
                DeviceMemOps::barrier_ddr();

                // Issue ordered WQEs: all non-empty meta, then ONE contiguous L*8 B count WQE!
                cur = peer_stg_start;
                for (uint32_t e_local = 0u; e_local < L; ++e_local) {
                    const uint32_t e_global = peer * L + e_local;
                    const uint32_t cnt = load_src_expert_count(l, e_global);
                    if (cnt == 0u) continue;
                    const uint64_t bytes = static_cast<uint64_t>(cnt) * meta_b;
                    uint64_t dst_addr = 0u;
                    if (!remote_address(*ch, false, inbox_meta_rel_off(l, e_local, r, 0u), bytes, dst_addr)) {
                        io_error = 2u;
                        err_code = ErrorCode::kTransportFailure;
                        err_kind = ObjectKind::kCommQueue;
                        err_obj_id = peer;
                        err_expected = 0u;
                        err_observed = io_error;
                        return false;
                    }
                    while (!q->write(*ch, cur, dst_addr, static_cast<uint32_t>(bytes))) {
                        if (q->error != 0u || stopped()) {
                            err_code = ErrorCode::kTransportFailure;
                            err_kind = ObjectKind::kCommQueue;
                            err_obj_id = peer;
                            err_expected = 0u;
                            err_observed = transport_error();
                            return false;
                        }
                        q->poll();
                        backoff();
                    }
                    cur += (bytes + 31u) & ~uint64_t{31u};
                }
                uint64_t cnt_dst = 0u;
                if (!remote_address(*ch, false, inbox_count_rel_off(l, r, 0u), cnt_bytes, cnt_dst)) {
                    io_error = 2u;
                    err_code = ErrorCode::kTransportFailure;
                    err_kind = ObjectKind::kCommQueue;
                    err_obj_id = peer;
                    err_expected = 0u;
                    err_observed = io_error;
                    return false;
                }
                while (!q->write(*ch, cnt_stg, cnt_dst, static_cast<uint32_t>(cnt_bytes))) {
                    if (q->error != 0u || stopped()) {
                        err_code = ErrorCode::kTransportFailure;
                        err_kind = ObjectKind::kCommQueue;
                        err_obj_id = peer;
                        err_expected = 0u;
                        err_observed = transport_error();
                        return false;
                    }
                    q->poll();
                    backoff();
                }
                q->flush();
                staging_used += peer_total_bytes;
            }
        }
        total_remote_routes_out = remote_routes;
        if constexpr (kRecordTs) {
            t_cnt_end_out = DeviceMemOps::now_cycle();
        }
        return true;
    }

    __aicore__ bool stage1_scan_routes_ub(
        const DispatchPrivateLayout& l,
        uint32_t t_begin,
        uint32_t t_end,
        bool compact_rid,
        uint32_t& valid_routes_out,
        ErrorCode& err_code,
        ObjectKind& err_kind,
        uint32_t& err_obj_id,
        uint32_t& err_expected,
        uint32_t& err_observed
    ) {
        const uint32_t R = run.shape.num_ranks;
        const uint32_t r = run.shape.rank;
        const uint32_t T = run.shape.num_tokens;
        const uint32_t Tmax = run.shape.num_max_tokens_per_rank;
        const uint32_t P = run.shape.num_topk;
        const uint32_t E = run.shape.num_experts;
        const uint32_t L = run.shape.local_experts();
        const uint64_t max_rids = static_cast<uint64_t>(P) * Tmax;
        if (E > 4096u || P == 0u || P > kMaxTopk) return false;

        // Fast 512-thread SIMT VF path for non-compact URMA / Push paths (0 GM atomics, ANY T!).
        if (!compact_rid && R <= kMaxRanks && L > 0u) {
            constexpr uint32_t kUbSimtPeerDescOff = 16384u;
            constexpr uint32_t kUbSimtErrOff = 18432u;
            constexpr uint32_t kUbSimtOwnOff = 18496u;
            constexpr uint32_t kUbSimtCntOff = 22592u;
            auto* ub_descs = reinterpret_cast<__ubuf__ UbPeerMetaDesc*>(static_cast<uintptr_t>(kUbSimtPeerDescOff));
            auto* ub_err = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(kUbSimtErrOff));
            auto* ub_own = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(kUbSimtOwnOff));
            auto* ub_cnt = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(kUbSimtCntOff));
            for (uint32_t peer = 0u; peer < R; ++peer) {
                ub_descs[peer].remote_meta_base = 0u;
                ub_descs[peer].remote_count_base = 0u;
                ub_descs[peer].owned = (peer == r) ? 2u : (owns_dispatch_peer(peer) ? 1u : 0u);
            }
            auto* topk_idx_ptr = reinterpret_cast<__gm__ uint64_t*>(static_cast<uintptr_t>(run.topk_idx));
            auto* topk_wgt_ptr = reinterpret_cast<__gm__ uint32_t*>(static_cast<uintptr_t>(run.topk_weights));
            auto* exp_ptr = region_ptr<uint32_t>(run.workspace_base, run.regions.expect_mask, 0u);
            auto* ret_ptr = region_ptr<uint32_t>(run.workspace_base, run.regions.return_map, 0u);
            auto* cnt_ptr = region_ptr<uint32_t>(run.workspace_base, run.regions.d_send_staging, l.src_expert_count_off);
            auto* routes_ptr = region_ptr<SrcRouteEntry>(
                run.workspace_base, run.regions.d_send_staging, l.src_expert_routes_off);

            asc_sync_data_barrier(DSB_UB);
            pipe_fence<PIPE_S, PIPE_V>(5u);
            asc_vf_call<vf_stage1_scan_owned_routes<>>(
                dim3(kDispatchSimtMetaThreads, 1, 1),
                ub_descs, ub_err, ub_own, ub_cnt,
                topk_idx_ptr, topk_wgt_ptr, exp_ptr, ret_ptr, cnt_ptr, routes_ptr,
                r, T, Tmax, P, E, L, l.src_slot_cap, t_begin, t_end, local_id, pool_size);
            pipe_fence<PIPE_V, PIPE_S>(5u);
            if (ub_err[0] != 0u) {
                err_code = static_cast<ErrorCode>(ub_err[1]);
                err_kind = ObjectKind::kNone;
                err_obj_id = ub_err[2];
                err_expected = ub_err[3];
                err_observed = ub_err[4];
                return false;
            }
            valid_routes_out = (t_end - t_begin) * P;
            return true;
        }

        constexpr uint32_t kMaxTileTp = 2048u;
        constexpr uint32_t kUbS1IdxOff = 16384u;      // 16 KiB: 2048 x int64
        constexpr uint32_t kUbS1WgtOff = 32768u;      //  8 KiB: 2048 x u32
        constexpr uint32_t kUbS1RetOff = 40960u;      //  8 KiB: 2048 x u32
        constexpr uint32_t kUbS1ExpOff = 49152u;      // 256 B:   64 x u32
        constexpr uint32_t kUbS1CntOff = 49408u;      // 16 KiB: 4096 x u32
        constexpr uint32_t kUbS1OffOff = 65792u;      // 16 KiB: 4096 x u32
        constexpr uint32_t kUbS1TouchedOff = 82176u;  //  8 KiB: 2048 x u32
        constexpr uint32_t kUbS1RoutesOff = 90368u;   // 32 KiB: 2048 x 16 B SrcRouteEntry

        auto* ub_idx = reinterpret_cast<__ubuf__ const int64_t*>(static_cast<uintptr_t>(kUbS1IdxOff));
        auto* ub_wgt = reinterpret_cast<__ubuf__ const uint32_t*>(static_cast<uintptr_t>(kUbS1WgtOff));
        auto* ub_ret = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(kUbS1RetOff));
        auto* ub_exp = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(kUbS1ExpOff));
        auto* ub_cnt = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(kUbS1CntOff));
        auto* ub_off = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(kUbS1OffOff));
        auto* ub_touched = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(kUbS1TouchedOff));
        auto* ub_routes = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(kUbS1RoutesOff));

        for (uint32_t e = 0u; e < E; ++e) ub_cnt[e] = 0u;

        uint32_t k_tok = kMaxTileTp / P;
        if (k_tok > 64u) k_tok = 64u;
        if (k_tok == 0u) k_tok = 1u;

        uint32_t valid_total = 0u;
        for (uint32_t t0 = t_begin; t0 < t_end; t0 += k_tok) {
            if (stopped()) {
                valid_routes_out = valid_total;
                return true;
            }
            const uint32_t nt = (t_end - t0 < k_tok) ? (t_end - t0) : k_tok;
            const uint32_t ntp = nt * P;
            const uint64_t flat_base = static_cast<uint64_t>(t0) * P;
            const uint32_t idx_bytes = ntp * static_cast<uint32_t>(sizeof(int64_t));
            const uint32_t wgt_bytes = ntp * static_cast<uint32_t>(sizeof(uint32_t));

            copy_gm_to_ub(
                reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(kUbS1IdxOff)),
                reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(run.topk_idx + flat_base * sizeof(int64_t))),
                1u, idx_bytes, idx_bytes, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
            copy_gm_to_ub(
                reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(kUbS1WgtOff)),
                reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(run.topk_weights + flat_base * sizeof(float))),
                1u, wgt_bytes, wgt_bytes, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
            pipe_fence<PIPE_MTE2, PIPE_S>(6u);

            uint32_t n_touched = 0u;
            uint32_t tile_valid = 0u;
            for (uint32_t lt = 0u; lt < nt; ++lt) {
                uint32_t mask = 0u;
                for (uint32_t p = 0u; p < P; ++p) {
                    const uint32_t li = lt * P + p;
                    const int64_t e = ub_idx[li];
                    if (e == -1) continue;
                    if (e < 0 || static_cast<uint64_t>(e) >= static_cast<uint64_t>(E)) {
                        err_code = ErrorCode::kInvalidParamOrRoute;
                        err_kind = ObjectKind::kNone;
                        err_obj_id = static_cast<uint32_t>(flat_base + li);
                        err_expected = E;
                        err_observed = static_cast<uint32_t>(e);
                        return false;
                    }
                    mask |= (uint32_t{1} << p);
                    const uint32_t eu = static_cast<uint32_t>(e);
                    const uint32_t prev = ub_cnt[eu];
                    if (prev == 0u) ub_touched[n_touched++] = eu;
                    ub_cnt[eu] = prev + 1u;
                    ++tile_valid;
                }
                ub_exp[lt] = mask;
            }

            uint32_t rid_base = 0u;
            if (compact_rid && tile_valid > 0u) {
                rid_base = atomic_add_ctrl(l, kCtrlCompactRidCursor, tile_valid);
                if (static_cast<uint64_t>(rid_base) + tile_valid > max_rids) {
                    err_code = ErrorCode::kInsufficientCapacity;
                    err_kind = ObjectKind::kReturnSlot;
                    err_obj_id = static_cast<uint32_t>(flat_base);
                    err_expected = static_cast<uint32_t>(max_rids);
                    err_observed = rid_base + tile_valid;
                    return false;
                }
            }

            uint32_t pack_cursor = 0u;
            for (uint32_t ti = 0u; ti < n_touched; ++ti) {
                const uint32_t eu = ub_touched[ti];
                ub_off[eu] = pack_cursor;
                pack_cursor += (ub_cnt[eu] + 1u) & ~1u;  // Keep each expert's UB slice 32B-aligned
            }

            uint32_t compact_seq = 0u;
            for (uint32_t lt = 0u; lt < nt; ++lt) {
                const uint32_t t = t0 + lt;
                for (uint32_t p = 0u; p < P; ++p) {
                    const uint32_t li = lt * P + p;
                    const int64_t e = ub_idx[li];
                    if (e == -1) {
                        ub_ret[li] = kNone;
                        continue;
                    }
                    const uint32_t rid = compact_rid ? (rid_base + compact_seq++) : (p * Tmax + t);
                    if (static_cast<uint64_t>(rid) >= max_rids) {
                        err_code = ErrorCode::kInsufficientCapacity;
                        err_kind = ObjectKind::kReturnSlot;
                        err_obj_id = static_cast<uint32_t>(flat_base + li);
                        err_expected = static_cast<uint32_t>(max_rids);
                        err_observed = rid;
                        return false;
                    }
                    ub_ret[li] = rid;
                    const uint32_t eu = static_cast<uint32_t>(e);
                    const uint32_t pos = ub_off[eu];
                    ub_off[eu] = pos + 1u;
                    const uint32_t rbase = pos * 4u;
                    ub_routes[rbase + 0u] = static_cast<uint32_t>(flat_base + li);
                    ub_routes[rbase + 1u] = rid;
                    ub_routes[rbase + 2u] = ub_wgt[li];
                    ub_routes[rbase + 3u] = 0u;
                }
            }
            asc_sync_data_barrier(DSB_UB);
            pipe_fence<PIPE_S, PIPE_MTE3>(6u);

            // Burst-write expect_mask[t0..t0+nt) and return_map[flat_base..flat_base+ntp).
            auto* exp_gm = region_ptr<uint8_t>(
                run.workspace_base, run.regions.expect_mask, static_cast<uint64_t>(t0) * sizeof(uint32_t));
            copy_ub_to_gm(exp_gm, reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(kUbS1ExpOff)),
                          1u, nt * static_cast<uint32_t>(sizeof(uint32_t)),
                          nt * static_cast<uint32_t>(sizeof(uint32_t)), kWriteThroughShare);
            auto* ret_gm = region_ptr<uint8_t>(
                run.workspace_base, run.regions.return_map, flat_base * sizeof(uint32_t));
            copy_ub_to_gm(ret_gm, reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(kUbS1RetOff)),
                          1u, wgt_bytes, wgt_bytes, kWriteThroughShare);

            // Reserve one contiguous GM slice per touched expert and burst-write its SrcRouteEntries.
            uint32_t read_cursor = 0u;
            for (uint32_t ti = 0u; ti < n_touched; ++ti) {
                const uint32_t eu = ub_touched[ti];
                const uint32_t cnt = ub_cnt[eu];
                const uint32_t gm_slot = atomic_add_src_expert_count(l, eu, cnt);
                if (gm_slot + cnt > l.src_slot_cap) {
                    pipe_fence<PIPE_MTE3, PIPE_S>(6u);
                    err_code = ErrorCode::kInsufficientCapacity;
                    err_kind = ObjectKind::kNone;
                    err_obj_id = eu;
                    err_expected = l.src_slot_cap;
                    err_observed = gm_slot + cnt;
                    return false;
                }
                auto* dst_gm = reinterpret_cast<__gm__ uint8_t*>(src_route_ptr(l, eu, gm_slot));
                auto* src_ub = reinterpret_cast<__ubuf__ uint8_t*>(
                    static_cast<uintptr_t>(kUbS1RoutesOff + read_cursor * static_cast<uint32_t>(sizeof(SrcRouteEntry))));
                const uint32_t rbytes = cnt * static_cast<uint32_t>(sizeof(SrcRouteEntry));
                copy_ub_to_gm(dst_gm, src_ub, 1u, rbytes, rbytes, kWriteThroughShare);
                read_cursor += (cnt + 1u) & ~1u;
                ub_cnt[eu] = 0u;
            }
            pipe_fence<PIPE_MTE3, PIPE_S>(6u);
            valid_total += tile_valid;
        }
        valid_routes_out = valid_total;
        return true;
    }

    __aicore__ void copy_local_src_routes_to_inbox(
        const DispatchPrivateLayout& l, uint32_t e_local, uint32_t e_global, uint32_t src, uint32_t cnt, uint32_t epoch
    ) {
        constexpr uint32_t kChunk = 128u;  // 128 * 16B = 2048B <= kUbCopyScratchOff (4096B) & kUbRowBufOff (2560B)
        auto* ub_src = reinterpret_cast<__ubuf__ const uint32_t*>(static_cast<uintptr_t>(kUbCopyScratchOff));
        auto* ub_dst32 = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(kUbRowBufOff));
        auto* ub_dst64 = reinterpret_cast<__ubuf__ uint64_t*>(static_cast<uintptr_t>(kUbRowBufOff));

        for (uint32_t base = 0u; base < cnt; base += kChunk) {
            const uint32_t n = (cnt - base < kChunk) ? (cnt - base) : kChunk;
            const uint32_t src_bytes = n * static_cast<uint32_t>(sizeof(SrcRouteEntry));
            copy_gm_to_ub(
                reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(kUbCopyScratchOff)),
                reinterpret_cast<__gm__ uint8_t*>(src_route_ptr(l, e_global, base)),
                1u, src_bytes, src_bytes, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
            pipe_fence<PIPE_MTE2, PIPE_S>(6u);

            if (l.compact_return_id) {
                for (uint32_t i = 0u; i < n; ++i) {
                    const uint32_t s = i * 4u;
                    ub_dst32[s + 0u] = ub_src[s + 0u];
                    ub_dst32[s + 1u] = ub_src[s + 1u];
                    ub_dst32[s + 2u] = ub_src[s + 2u];
                    ub_dst32[s + 3u] = epoch;
                }
            } else {
                for (uint32_t i = 0u; i < n; ++i) {
                    const uint32_t s = i * 4u;
                    ub_dst64[i] = pack_wire_meta_8b(ub_src[s + 0u], ub_src[s + 2u]);
                }
            }
            asc_sync_data_barrier(DSB_UB);
            pipe_fence<PIPE_S, PIPE_MTE3>(6u);

            const uint32_t dst_bytes = n * l.meta_entry_bytes;
            const uint64_t dst_off = inbox_meta_rel_off(l, e_local, src, base);
            auto* dst_gm = region_ptr<uint8_t>(run.workspace_base, run.regions.d_recv_inbox, dst_off);
            copy_ub_to_gm(dst_gm, reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(kUbRowBufOff)),
                          1u, dst_bytes, dst_bytes, kWriteThroughShare);
            pipe_fence<PIPE_MTE3, PIPE_S>(6u);
        }
    }

    __aicore__ bool load_local_inbox_meta_batch(
        const DispatchPrivateLayout& l, uint32_t e_local, uint32_t src, uint32_t idx_begin, uint32_t count,
        uint32_t Tmax, uint32_t P, uint32_t expected_epoch, SrcRouteEntry* out
    ) const {
        if (count == 0u) return true;
        const uint32_t bytes = count * l.meta_entry_bytes;
        if (bytes > 4096u) {
            for (uint32_t i = 0u; i < count; ++i) {
                if (!load_local_inbox_meta(l, e_local, src, idx_begin + i, Tmax, P, expected_epoch, out[i])) {
                    return false;
                }
            }
            return true;
        }
        const uint64_t off = inbox_meta_rel_off(l, e_local, src, idx_begin);
        auto* src_gm = region_ptr<uint8_t>(run.workspace_base, run.regions.d_recv_inbox, off);
        copy_gm_to_ub(reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(kUbCopyScratchOff)),
                      src_gm, 1u, bytes, bytes, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
        pipe_fence<PIPE_MTE2, PIPE_S>(6u);

        if (l.compact_return_id) {
            auto* ub32 = reinterpret_cast<__ubuf__ const uint32_t*>(static_cast<uintptr_t>(kUbCopyScratchOff));
            for (uint32_t i = 0u; i < count; ++i) {
                const uint32_t s = i * 4u;
                if (ub32[s + 3u] != expected_epoch) return false;
                out[i].token_topk_idx = ub32[s + 0u];
                out[i].return_id = ub32[s + 1u];
                out[i].alpha_bits = ub32[s + 2u];
                out[i].reserved = 0u;
            }
            return true;
        }
        auto* ub64 = reinterpret_cast<__ubuf__ const uint64_t*>(static_cast<uintptr_t>(kUbCopyScratchOff));
        for (uint32_t i = 0u; i < count; ++i) {
            const uint64_t rec = ub64[i];
            if ((static_cast<uint32_t>(rec) & kWireArrivalBit) == 0u) return false;
            unpack_wire_meta_8b(rec, out[i].token_topk_idx, out[i].alpha_bits);
            const uint32_t token = out[i].token_topk_idx / P;
            const uint32_t topk_pos = out[i].token_topk_idx % P;
            out[i].return_id = topk_pos * Tmax + token;
            out[i].reserved = 0u;
        }
        return true;
    }

    __aicore__ bool acquire_inbox_chunk_ready(
        const DispatchPrivateLayout& l, uint32_t src, uint32_t batch_id, uint32_t epoch
    ) const {
        auto* p = region_ptr<uint32_t>(run.workspace_base, run.regions.d_recv_inbox,
                                       inbox_chunk_ready_rel_off(l, src, batch_id));
        return acquire_signal_eq(p, epoch);
    }

    // --- Cross-rank communication (kMte / kTileXrUrma / kUrma) ---

    __aicore__ bool owns_dispatch_peer(uint32_t peer) const {
        const auto* ch = find_dispatch_channel(run, CommDirection::kDispatchInput, peer);
        return ch != nullptr && ch->owner_worker_id == local_id;
    }

    __aicore__ bool peer_uses_push_payload(uint32_t peer) const {
        const auto* ch = find_dispatch_channel(run, CommDirection::kDispatchInput, peer);
        if (ch == nullptr || ch->backend == static_cast<uint32_t>(CommBackend::kLocalCopy)) {
            return false;
        }
        if (channel_supports_mte_direct_pull(*ch, run.shape.num_max_tokens_per_rank, run.shape.hidden)) {
            return false;
        }
        return true;
    }

    __aicore__ bool src_uses_push_payload(uint32_t src) const {
        if (src == run.shape.rank) return false;
        const auto* ch = find_dispatch_channel(run, CommDirection::kDispatchInput, src);
        if (ch != nullptr &&
            channel_supports_mte_direct_pull(*ch, run.shape.num_max_tokens_per_rank, run.shape.hidden)) {
            return false;
        }
        return true;
    }

    __aicore__ bool send_peer_meta(
        const DispatchPrivateLayout& l, uint32_t peer, uint32_t e_local, uint32_t e_global,
        uint32_t cnt, uint32_t epoch
    ) {
        const auto* ch = find_dispatch_channel(run, CommDirection::kDispatchInput, peer);
        if (ch == nullptr) { io_error = 1u; return false; }

        const uint64_t rel_off = inbox_meta_rel_off(l, e_local, run.shape.rank, 0u);
        const uint64_t bytes = static_cast<uint64_t>(cnt) * l.meta_entry_bytes;
        uint64_t dst_addr = 0u;
        if (!remote_address(*ch, false, rel_off, bytes, dst_addr)) { io_error = 2u; return false; }

        if (ch->backend == static_cast<uint32_t>(CommBackend::kMte)) {
            constexpr uint32_t kChunk = 128u;
            auto* ub_src = reinterpret_cast<__ubuf__ volatile uint32_t*>(static_cast<uintptr_t>(kUbCopyScratchOff));
            auto* ub_dst32 = reinterpret_cast<__ubuf__ volatile uint32_t*>(static_cast<uintptr_t>(kUbRowBufOff));
            auto* ub_dst64 = reinterpret_cast<__ubuf__ volatile uint64_t*>(static_cast<uintptr_t>(kUbRowBufOff));
            for (uint32_t base = 0u; base < cnt; base += kChunk) {
                const uint32_t n = (cnt - base < kChunk) ? (cnt - base) : kChunk;
                const uint32_t src_bytes = n * static_cast<uint32_t>(sizeof(SrcRouteEntry));
                copy_gm_to_ub(
                    reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(kUbCopyScratchOff)),
                    reinterpret_cast<__gm__ uint8_t*>(src_route_ptr(l, e_global, base)),
                    1u, src_bytes, src_bytes, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                pipe_fence<PIPE_MTE2, PIPE_S>(6u);
                if (l.compact_return_id) {
                    for (uint32_t i = 0u; i < n; ++i) {
                        const uint32_t s = i * 4u;
                        ub_dst32[s + 0u] = ub_src[s + 0u];
                        ub_dst32[s + 1u] = ub_src[s + 1u];
                        ub_dst32[s + 2u] = ub_src[s + 2u];
                        ub_dst32[s + 3u] = epoch;
                    }
                } else {
                    for (uint32_t i = 0u; i < n; ++i) {
                        const uint32_t s = i * 4u;
                        ub_dst64[i] = pack_wire_meta_8b(ub_src[s + 0u], ub_src[s + 2u]);
                    }
                }
                asc_sync_data_barrier(DSB_UB);
                pipe_fence<PIPE_S, PIPE_MTE3>(6u);
                const uint32_t dst_bytes = n * l.meta_entry_bytes;
                auto* dst_gm = reinterpret_cast<__gm__ uint8_t*>(
                    static_cast<uintptr_t>(dst_addr + static_cast<uint64_t>(base) * l.meta_entry_bytes));
                copy_ub_to_gm(dst_gm, reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(kUbRowBufOff)),
                              1u, dst_bytes, dst_bytes, kWriteThroughShare);
                pipe_fence<PIPE_MTE3, PIPE_S>(6u);
            }
            return true;
        }

        // QP backend: pack wire metadata into this worker's private 8 KiB meta_send_staging slice.
        DispatchQueue* q = select_data_queue(*ch);
        if (q == nullptr) return false;
        const uint64_t worker_bytes = DispatchPrivateLayout::kMetaSendStagingPerWorkerBytes;
        if (bytes > worker_bytes) { io_error = 3u; return false; }
        // Ensure prior QP reads from this worker's staging slice have retired before overwriting.
        if (!drain_all_data_queues()) return false;
        const uint64_t staging_base =
            run.workspace_base + run.regions.d_send_staging.offset + l.meta_send_staging_off +
            static_cast<uint64_t>(local_id) * worker_bytes;
        for (uint32_t k = 0u; k < cnt; ++k) {
            const SrcRouteEntry entry = load_src_route(l, e_global, k);
            if (l.compact_return_id) {
                auto* dst = reinterpret_cast<__gm__ WireRoute16*>(
                    static_cast<uintptr_t>(staging_base + static_cast<uint64_t>(k) * sizeof(WireRoute16)));
                DeviceMemOps::store32(&dst->token_topk_idx, entry.token_topk_idx);
                DeviceMemOps::store32(&dst->return_id, entry.return_id);
                DeviceMemOps::store32(&dst->alpha_bits, entry.alpha_bits);
                DeviceMemOps::store32(&dst->epoch, epoch);
            } else {
                auto* dst = reinterpret_cast<__gm__ uint64_t*>(
                    static_cast<uintptr_t>(staging_base + static_cast<uint64_t>(k) * sizeof(uint64_t)));
                DeviceMemOps::store64(dst, pack_wire_meta_8b(entry.token_topk_idx, entry.alpha_bits));
            }
        }
        DeviceMemOps::barrier_ddr();
        while (!q->write(*ch, staging_base, dst_addr, static_cast<uint32_t>(bytes))) {
            if (q->error != 0u || stopped()) return false;
            q->poll();
            backoff();
        }
        return true;
    }

    __aicore__ bool send_peer_count(
        const DispatchPrivateLayout& l, uint32_t peer, uint32_t e_local, uint64_t packed
    ) {
        const auto* ch = find_dispatch_channel(run, CommDirection::kDispatchInput, peer);
        if (ch == nullptr) { io_error = 1u; return false; }
        const uint64_t rel_off = inbox_count_rel_off(l, run.shape.rank, e_local);
        uint64_t dst_addr = 0u;
        if (!remote_address(*ch, false, rel_off, sizeof(uint64_t), dst_addr)) { io_error = 2u; return false; }

        if (ch->backend == static_cast<uint32_t>(CommBackend::kMte)) {
            DeviceMemOps::barrier_ddr();
            DeviceMemOps::store64(reinterpret_cast<__gm__ uint64_t*>(static_cast<uintptr_t>(dst_addr)), packed);
            return true;
        }
        DispatchQueue* q = select_data_queue(*ch);
        if (q == nullptr) return false;
        // Drain prior count write before reusing this worker's 8 B count scratch slot.
        if (!drain_all_data_queues()) return false;
        const uint64_t src_addr =
            run.workspace_base + run.regions.d_send_staging.offset + l.barrier_slots_off +
            static_cast<uint64_t>(local_id) * kSignalStrideBytes + 64u;
        DeviceMemOps::store64(reinterpret_cast<__gm__ uint64_t*>(static_cast<uintptr_t>(src_addr)), packed);
        DeviceMemOps::barrier_ddr();
        while (!q->write(*ch, src_addr, dst_addr, sizeof(uint64_t))) {
            if (q->error != 0u || stopped()) return false;
            q->poll();
            backoff();
        }
        return true;
    }

    __aicore__ bool try_send_peer_payload_row(
        const DispatchPrivateLayout& l, uint32_t peer, uint32_t token, uint32_t src_row_seq
    ) {
        const auto* ch = find_dispatch_channel(run, CommDirection::kDispatchInput, peer);
        if (ch == nullptr) { io_error = 1u; return false; }

        const uint32_t H = run.shape.hidden;
        const uint32_t sf_bytes = static_cast<uint32_t>(sf1_row_bytes(H));
        const uint64_t dst_rel =
            l.inbox_payload_off +
            (static_cast<uint64_t>(run.shape.rank) * l.recv_payload_rows_per_src + src_row_seq) *
                l.row_payload_stride;
        uint64_t dst_addr = 0u;
        if (!remote_address(*ch, false, dst_rel, l.row_payload_stride, dst_addr)) {
            io_error = 2u;
            return false;
        }

        const uint64_t src_x = run.input_x + static_cast<uint64_t>(token) * H;
        const uint64_t src_sf = run.input_x_sf + static_cast<uint64_t>(token) * sf_bytes;

        if (ch->backend == static_cast<uint32_t>(CommBackend::kMte)) {
            constexpr uint32_t kUbSendOff = 90112u;  // 2 x 8192B ping-pong, disjoint from pull/WQE/row UB
            if (H <= 7168u && sf_bytes <= 1024u) {
                const uint32_t st = src_row_seq & 1u;
                const uint32_t ub_x_off = kUbSendOff + st * 8192u;
                const uint32_t ub_sf_off = ub_x_off + 7168u;
                auto* ub_x = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(ub_x_off));
                auto* ub_sf = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(ub_sf_off));
                copy_gm_to_ub(ub_x, reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(src_x)),
                              1u, H, H, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                copy_gm_to_ub(ub_sf, reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(src_sf)),
                              1u, sf_bytes, sf_bytes, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                pipe_fence<PIPE_MTE2, PIPE_MTE3>(3u + st);
                copy_ub_to_gm(reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(dst_addr)),
                              ub_x, 1u, H, H, asc_store_l2_cache_mode::NOTALLOC_CLEAN);
                copy_ub_to_gm(reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(dst_addr + H)),
                              ub_sf, 1u, sf_bytes, sf_bytes, asc_store_l2_cache_mode::NOTALLOC_CLEAN);
                pipe_fence<PIPE_MTE3, PIPE_MTE2>(3u + st);
            } else {
                mte_copy_bytes(src_x, dst_addr, H);
                mte_copy_bytes(src_sf, dst_addr + H, sf_bytes);
            }
            return true;
        }

        DispatchQueue* q = select_data_queue(*ch);
        if (q == nullptr) return false;

        // QP backend: zero-copy if input_x/input_x_sf are registered; else stage via per-worker d_send_staging.
        if (registered_source(*ch, src_x, H) && registered_source(*ch, src_sf, sf_bytes)) {
            if (!q->write(*ch, src_x, dst_addr, H)) return false;
            while (!q->write(*ch, src_sf, dst_addr + H, sf_bytes)) {
                if (q->error != 0u || stopped()) return false;
                q->poll();
                backoff();
            }
            return true;
        }
        const uint32_t worker_rows = l.send_staging_rows / pool_size;
        if (worker_rows == 0u) { io_error = 3u; return false; }
        const uint32_t local_slot = src_row_seq % worker_rows;
        if (local_slot == 0u && src_row_seq > 0u) {
            if (!drain_all_data_queues()) return false;
        }
        const uint64_t worker_base =
            run.workspace_base + run.regions.d_send_staging.offset + l.send_payload_staging_off +
            static_cast<uint64_t>(local_id) * worker_rows * l.row_payload_stride;
        const uint64_t stg_row = worker_base + static_cast<uint64_t>(local_slot) * l.row_payload_stride;
        mte_copy_bytes(src_x, stg_row, H);
        mte_copy_bytes(src_sf, stg_row + H, sf_bytes);
        return q->write(*ch, stg_row, dst_addr, static_cast<uint32_t>(l.row_payload_stride));
    }

    __aicore__ bool send_peer_chunk_ready(
        const DispatchPrivateLayout& l, uint32_t peer, uint32_t batch_id, uint32_t epoch
    ) {
        const auto* ch = find_dispatch_channel(run, CommDirection::kDispatchInput, peer);
        if (ch == nullptr) { io_error = 1u; return false; }
        const uint64_t rel_off = inbox_chunk_ready_rel_off(l, run.shape.rank, batch_id);
        uint64_t dst_addr = 0u;
        if (!remote_address(*ch, false, rel_off, sizeof(uint32_t), dst_addr)) { io_error = 2u; return false; }

        if (ch->backend == static_cast<uint32_t>(CommBackend::kMte)) {
            pipe_fence<PIPE_MTE3, PIPE_S>(6u);
            DeviceMemOps::barrier_ddr();
            DeviceMemOps::store32(reinterpret_cast<__gm__ uint32_t*>(static_cast<uintptr_t>(dst_addr)), epoch);
            return true;
        }
        DispatchQueue* q = select_data_queue(*ch);
        if (q == nullptr) return false;
        const uint64_t src_addr =
            run.workspace_base + run.regions.d_send_staging.offset + l.barrier_slots_off +
            static_cast<uint64_t>(local_id) * kSignalStrideBytes + 72u;
        DeviceMemOps::store32(reinterpret_cast<__gm__ uint32_t*>(static_cast<uintptr_t>(src_addr)), epoch);
        DeviceMemOps::barrier_ddr();
        return q->write(*ch, src_addr, dst_addr, sizeof(uint32_t));
    }

    __aicore__ bool drain_all_data_queues() {
        for (uint32_t i = 0u; i < num_data_qs; ++i) data_qs[i].flush();
        for (;;) {
            bool all_done = true;
            for (uint32_t i = 0u; i < num_data_qs; ++i) {
                data_qs[i].poll();
                if (data_qs[i].error != 0u) return false;
                if (!data_qs[i].drained()) all_done = false;
            }
            if (all_done) return true;
            if (stopped()) return false;
            backoff();
        }
    }

    __aicore__ void flush_peer_send(uint32_t peer) {
        const auto* ch = find_dispatch_channel(run, CommDirection::kDispatchInput, peer);
        if (ch == nullptr || !dispatch_backend_uses_qp(ch->backend)) return;
        for (uint32_t i = 0u; i < num_data_qs; ++i) {
            if (data_qs[i].matches(*ch)) {
                data_qs[i].flush();
                return;
            }
        }
    }

    __aicore__ void poll_send_queues() {
        for (uint32_t i = 0u; i < num_data_qs; ++i) data_qs[i].poll();
        abort_q.poll();
    }

    __aicore__ bool all_send_queues_drained() {
        bool all_done = true;
        for (uint32_t i = 0u; i < num_data_qs; ++i) {
            data_qs[i].flush();
            data_qs[i].poll();
            if (!data_qs[i].drained()) all_done = false;
        }
        return all_done;
    }

    __aicore__ void copy_routed_block_payload(
        const DispatchPrivateLayout& l, uint32_t slot, uint32_t valid,
        const uint32_t* row_src, const uint32_t* row_token, const uint32_t* row_payload_seq
    ) {
        mte_copy_routed_block_payload(run, l, slot, valid, row_src, row_token, row_payload_seq,
                                      /*push_payload_for_remote=*/true);
    }

    __aicore__ void broadcast_peer_abort(uint32_t epoch) {
        const uint32_t R = run.shape.num_ranks;
        const uint32_t r = run.shape.rank;
        const uint64_t epoch_src =
            run.workspace_base + run.regions.d_send_staging.offset +
            static_cast<uint64_t>(local_id) * kSignalStrideBytes + 80u;
        DeviceMemOps::store32(reinterpret_cast<__gm__ uint32_t*>(static_cast<uintptr_t>(epoch_src)), epoch);
        DeviceMemOps::barrier_ddr();

        for (uint32_t peer = 0u; peer < R; ++peer) {
            if (peer == r) continue;
            const auto* ch = find_dispatch_channel(run, CommDirection::kAbortControl, peer);
            if (ch == nullptr || ch->owner_worker_id != local_id) continue;
            uint64_t dst_addr = 0u;
            if (!remote_address(*ch, true, static_cast<uint64_t>(r) * kSignalStrideBytes, 4u, dst_addr)) {
                continue;
            }
            if (ch->backend == static_cast<uint32_t>(CommBackend::kMte)) {
                DeviceMemOps::store32(reinterpret_cast<__gm__ uint32_t*>(static_cast<uintptr_t>(dst_addr)), epoch);
            } else if (dispatch_backend_uses_qp(ch->backend)) {
                abort_q.write(*ch, epoch_src, dst_addr, sizeof(uint32_t));
            }
        }
        abort_q.flush();
    }

    __aicore__ void drain_on_abort() {
        for (uint32_t i = 0u; i < num_data_qs; ++i) data_qs[i].flush();
        abort_q.flush();
        for (uint32_t iter = 0u; iter < 4096u; ++iter) {
            bool done = (abort_q.drained() || abort_q.error != 0u);
            abort_q.poll();
            for (uint32_t i = 0u; i < num_data_qs; ++i) {
                data_qs[i].poll();
                if (!data_qs[i].drained() && data_qs[i].error == 0u) done = false;
            }
            if (done) break;
            backoff();
        }
    }
};

}  // namespace deep_gemm::megamoe_pooled::dispatch

namespace deep_gemm::megamoe_pooled {

template <bool kEnableTrace>
__aicore__ inline void run_dispatch_pool_impl(
    const RunConfig& run, uint32_t local_id, uint32_t pool_size,
    __gm__ uint64_t* external_trace_buf = nullptr, uint32_t external_trace_cap = 0u
) {
    dispatch::DeviceIO io(run, local_id, pool_size);
    dispatch::Engine<dispatch::DeviceIO, kEnableTrace> engine(
        run, local_id, pool_size, io, external_trace_buf, external_trace_cap);
    engine.run();
}

__aicore__ inline void run_dispatch_pool_traced(
    const RunConfig& run, uint32_t local_id, uint32_t pool_size,
    __gm__ uint64_t* external_trace_buf = nullptr, uint32_t external_trace_cap = 0u
) {
    run_dispatch_pool_impl<true>(run, local_id, pool_size, external_trace_buf, external_trace_cap);
}

__aicore__ void run_dispatch_pool(const RunConfig& run, uint32_t local_id, uint32_t pool_size) {
#if DEEP_GEMM_POOLED_DISPATCH_TRACE
    if (dispatch::is_trace_enabled(run)) {
        run_dispatch_pool_impl<true>(run, local_id, pool_size);
        return;
    }
#endif
    run_dispatch_pool_impl<false>(run, local_id, pool_size);
}

}  // namespace deep_gemm::megamoe_pooled

#endif  // __CCE__
