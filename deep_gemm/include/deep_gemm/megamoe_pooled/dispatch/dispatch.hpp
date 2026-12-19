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
        if (!q->bind(ch)) {
            io_error = (q->error != 0u) ? q->error : 4u;
            return nullptr;
        }
        ++num_data_qs;
        return q;
    }

    __aicore__ uint32_t src_slot_cap_override() const { return 0u; }
    __aicore__ uint32_t recv_slot_cap_override() const { return 0u; }
    __aicore__ uint32_t send_staging_rows_override() const { return 0u; }
    __aicore__ uint32_t payload_batch_rows() const { return kDefaultPayloadBatchRows; }
    __aicore__ uint32_t trace_lane_capacity_override() const { return 0u; }

    __aicore__ void barrier_ddr() const { DeviceMemOps::barrier_ddr(); }
    __aicore__ void backoff() const { DeviceMemOps::backoff(64u); }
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
        auto* ub_blk = reinterpret_cast<__ubuf__ volatile uint32_t*>(static_cast<uintptr_t>(kUbBlockBufOff));
        ub_blk[0] = desc.epoch;
        ub_blk[1] = desc.b;
        ub_blk[2] = desc.kind;
        ub_blk[3] = desc.expert;
        ub_blk[4] = desc.first;
        ub_blk[5] = desc.valid;
        ub_blk[6] = 0u;
        ub_blk[7] = 0u;

        auto* ub_rows = reinterpret_cast<__ubuf__ volatile uint32_t*>(static_cast<uintptr_t>(kUbRowBufOff));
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
        const uint32_t Tmax = run.shape.num_max_tokens_per_rank;
        const uint32_t P = run.shape.num_topk;
        const uint32_t E = run.shape.num_experts;
        const uint64_t max_rids = static_cast<uint64_t>(P) * Tmax;
        if (E > 4096u || P == 0u || P > kMaxTopk) return false;

        constexpr uint32_t kMaxTileTp = 2048u;
        constexpr uint32_t kUbS1IdxOff = 16384u;      // 16 KiB: 2048 x int64
        constexpr uint32_t kUbS1WgtOff = 32768u;      //  8 KiB: 2048 x u32
        constexpr uint32_t kUbS1RetOff = 40960u;      //  8 KiB: 2048 x u32
        constexpr uint32_t kUbS1ExpOff = 49152u;      // 256 B:   64 x u32
        constexpr uint32_t kUbS1CntOff = 49408u;      // 16 KiB: 4096 x u32
        constexpr uint32_t kUbS1OffOff = 65792u;      // 16 KiB: 4096 x u32
        constexpr uint32_t kUbS1TouchedOff = 82176u;  //  8 KiB: 2048 x u32
        constexpr uint32_t kUbS1RoutesOff = 90368u;   // 32 KiB: 2048 x 16 B SrcRouteEntry

        auto* ub_idx = reinterpret_cast<__ubuf__ volatile int64_t*>(static_cast<uintptr_t>(kUbS1IdxOff));
        auto* ub_wgt = reinterpret_cast<__ubuf__ volatile uint32_t*>(static_cast<uintptr_t>(kUbS1WgtOff));
        auto* ub_ret = reinterpret_cast<__ubuf__ volatile uint32_t*>(static_cast<uintptr_t>(kUbS1RetOff));
        auto* ub_exp = reinterpret_cast<__ubuf__ volatile uint32_t*>(static_cast<uintptr_t>(kUbS1ExpOff));
        auto* ub_cnt = reinterpret_cast<__ubuf__ volatile uint32_t*>(static_cast<uintptr_t>(kUbS1CntOff));
        auto* ub_off = reinterpret_cast<__ubuf__ volatile uint32_t*>(static_cast<uintptr_t>(kUbS1OffOff));
        auto* ub_touched = reinterpret_cast<__ubuf__ volatile uint32_t*>(static_cast<uintptr_t>(kUbS1TouchedOff));
        auto* ub_routes = reinterpret_cast<__ubuf__ volatile uint32_t*>(static_cast<uintptr_t>(kUbS1RoutesOff));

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
            auto* ub32 = reinterpret_cast<__ubuf__ volatile uint32_t*>(static_cast<uintptr_t>(kUbCopyScratchOff));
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
        auto* ub64 = reinterpret_cast<__ubuf__ volatile uint64_t*>(static_cast<uintptr_t>(kUbCopyScratchOff));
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
        return ch != nullptr && ch->backend != static_cast<uint32_t>(CommBackend::kLocalCopy);
    }

    __aicore__ bool src_uses_push_payload(uint32_t src) const {
        return src != run.shape.rank;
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

        // QP backend: pack wire metadata into this worker's private slice of d_send_staging.
        DispatchQueue* q = select_data_queue(*ch);
        if (q == nullptr) return false;
        const uint32_t worker_rows = l.send_staging_rows / pool_size;
        const uint64_t worker_bytes = static_cast<uint64_t>(worker_rows) * l.row_payload_stride;
        if (worker_rows == 0u || bytes > worker_bytes) { io_error = 3u; return false; }
        // Ensure prior QP reads from this worker's staging slice have retired before overwriting.
        if (!drain_all_data_queues()) return false;
        const uint64_t staging_base =
            run.workspace_base + run.regions.d_send_staging.offset + l.send_payload_staging_off +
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
