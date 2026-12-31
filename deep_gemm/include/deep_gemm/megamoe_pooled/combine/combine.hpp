#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// A5 implementation of the standard v2 C-pool entry. The common entry/Host
// initializes private state and completes writable/retired rank handshakes.
#include <deep_gemm/megamoe_pooled/combine/engine.hpp>
#include <deep_gemm/megamoe_pooled/combine/channels.hpp>
#include <deep_gemm/megamoe_pooled/combine/stop.hpp>
#ifdef __CCE__
#include <deep_gemm/megamoe_pooled/combine/reduce.hpp>

namespace deep_gemm::megamoe_pooled::combine {
struct DeviceIO {
    const RunConfig& run;
    uint32_t id, workers;
    PrivateLayout p;
    StopSignals<DeviceMemOps> stop;
    PeerChannels<DeviceMemOps> peer_channels;
    // Note: control is used exclusively by S0 (id == 0), while mesh is used
    // exclusively by FullMesh owners (id in 8..14), so they safely share
    // UB offset kQueueBytes with zero overlap.
    Queue data{0u}, control{kQueueBytes}, mesh{kQueueBytes};
    uint32_t worker_id_ = 0u;
    uint32_t mesh_peer = kNone;
    ClosMode clos_mode_ = ClosMode::kOff16;
    bool use_fullmesh_ = false;
    bool use_clos20_dual_ = false;
    bool use_clos24_2d_ = false;
    bool use_mesh_q_ = false;
    MteRowOps mte_ops;
    SegmentMte<MteRowOps> mte;
    bool async_mte;
    bool rows_mte2_pending = false;
    bool output_y_zero_seen = false;
    bool full_sentinel_meta_cached = false;
    uint32_t deferred_mte_count = 0u;
    __ubuf__ CachedPeer* peers = nullptr;
    __ubuf__ CachedPeer* peers_2p = nullptr;
    uint32_t first_row = 0, row_base_offset = kRowCacheOffset, meta_map_offset = 0, sentinel_meta_map_offset = 0;
    uint32_t full_expect_offset = 0u, full_map_offset = 0u;
    Reducer reducer;
    uint32_t configuration_error = 0;

    __aicore__ DeviceIO(const RunConfig& r, uint32_t worker, uint32_t size)
        : run(r), id(worker), workers(size),
          p(private_layout(r.shape.num_block_slots, size, r.shape.num_ranks, r.flags)),
          stop(r), peer_channels(r, worker, p, size),
          mte_ops(r.shape.hidden, r.shape.num_ranks), mte(mte_ops),
          async_mte(size > 1u), reducer(r, shared_atomic_y_eligible(r, size)) {}

    __aicore__ void initialize(__gm__ CachedPeer* table = nullptr) {
        if (!peer_channels.entries) return;
        peer_channels.initialize();
        if (!async_mte || !mte_ops.ub.peers) return;
        auto* cache = reinterpret_cast<__ubuf__ CachedPeer*>(static_cast<uintptr_t>(mte_ops.ub.peers));
        if (table && !is_combine_fullmesh(run)) {
            // The registration is immutable, but SQ/CQ state changes every
            // epoch. Overlap the single live bind with the row transfer.
            const PeerTable layout{groups(workers, run.flags).send, run.shape.num_ranks};
            const auto word = DeviceMemOps::load32(layout.bindings(table) + id);
            if (layout.valid(word, run.shape.rank)) {
                if (data.load_peers(peer_channels, cache, table + layout.offset(id), layout.row_bytes(), word))
                    peers = cache;
                else configuration_error = TileXR::TILEXR_UDMA_STATUS_INVALID;
                return;
            }
        }
        worker_id_ = id;
        clos_mode_ = combine_clos_mode(run);
        const bool is_dual = is_clos_dual_worker(id, clos_mode_);
        auto* cache_2p = (is_dual && mte_ops.ub.peers_2p)
            ? reinterpret_cast<__ubuf__ CachedPeer*>(static_cast<uintptr_t>(mte_ops.ub.peers_2p))
            : nullptr;
        if (data.build_peers(run, peer_channels, cache, nullptr, &mesh, &mesh_peer, id, cache_2p)) {
            peers = cache;
            peers_2p = cache_2p;
            use_clos24_2d_ = (clos_mode_ == ClosMode::kFull24_2D) && (mte_ops.ub.mesh_wqe_out != 0u) &&
                             (!is_dual || (cache_2p != nullptr && mesh.sq != nullptr));
            use_clos20_dual_ = is_clos_ts20(clos_mode_) &&
                               (cache_2p != nullptr && mesh.sq != nullptr && mte_ops.ub.mesh_wqe_out != 0u);
            use_fullmesh_ = !use_clos20_dual_ && !use_clos24_2d_ &&
                            (mesh_peer != kNone && mesh.sq != nullptr && mte_ops.ub.mesh_wqe_out != 0u);
            use_mesh_q_ = use_fullmesh_ || use_clos20_dual_ ||
                          (use_clos24_2d_ && mesh.sq != nullptr && (cache_2p != nullptr || mesh_peer != kNone));
        }
        else configuration_error = TileXR::TILEXR_UDMA_STATUS_INVALID;
    }

    __aicore__ uint32_t load_relaxed(const RegionEntry& region, uint64_t index = 0) const {
        return DeviceMemOps::load32(signal_ptr(run.workspace_base, region, index));
    }
    __aicore__ uint64_t load_g_done_bitmap(uint32_t word_idx) const {
        return DeviceMemOps::load64(g_done_bitmap_ptr(run.workspace_base, run.regions) + word_idx);
    }
    __aicore__ void fast_send_backoff() const { DeviceMemOps::backoff(128u); }
    __aicore__ void reduce_tail_backoff() const { DeviceMemOps::backoff(500u); }
    __aicore__ void reduce_exhausted_backoff() const { DeviceMemOps::backoff(96u); }
    __aicore__ bool has_pending_cq() const {
        return data.can_poll() || (has_mesh_queue() && mesh.can_poll());
    }
    __aicore__ void bulk_store_block_free(uint32_t slots, uint32_t q, uint32_t r) {
        if (!slots) return;
        if (((run.flags & kFlagCombineFastFinish) != 0u) && async_mte && mte_ops.ub.simt) {
            auto* base = signal_ptr(run.workspace_base, run.regions.block_free, 0u);
            fence<PIPE_S, PIPE_V>(7u);
            asc_vf_call<vf_bulk_store_block_free>(cce::dim3(32u), base, slots, q, r);
            fence<PIPE_V, PIPE_S>(7u);
            return;
        }
        for (uint32_t s = 0u; s < slots; ++s) {
            store_relaxed(run.regions.block_free, s, q + (s < r ? 1u : 0u));
        }
    }
    __aicore__ void acquire_barrier() const { DeviceMemOps::barrier_ddr(); }
    __aicore__ uint32_t load(const RegionEntry& region, uint64_t index = 0) const {
        const uint32_t value = load_relaxed(region, index);
        acquire_barrier();
        return value;
    }
    __aicore__ void store_relaxed(const RegionEntry& region, uint64_t index, uint32_t value) {
        DeviceMemOps::store32(signal_ptr(run.workspace_base, region, index), value);
    }
    __aicore__ void store(const RegionEntry& region, uint64_t index, uint32_t value) {
        release_signal_scalar(signal_ptr(run.workspace_base, region, index), value);
    }
    __aicore__ uint32_t private_load_relaxed(uint64_t index) const {
        return load_relaxed(run.regions.c_private_progress, index);
    }
    __aicore__ uint32_t private_load(uint64_t index) const { return load(run.regions.c_private_progress, index); }
    __aicore__ void release_barrier() const { DeviceMemOps::barrier_ddr(); }
    __aicore__ void private_store_relaxed(uint64_t index, uint32_t value) {
        DeviceMemOps::store32(signal_ptr(run.workspace_base, run.regions.c_private_progress, index), value);
    }
    __aicore__ void private_store(uint64_t index, uint32_t value) { store(run.regions.c_private_progress, index, value); }
    __aicore__ uint32_t private_atomic_add(uint64_t index, uint32_t delta) {
        return DeviceMemOps::atomic_add32(
            signal_ptr(run.workspace_base, run.regions.c_private_progress, index), delta);
    }
    __aicore__ uint32_t nblocks() const { return load(run.regions.nblocks); }
    __aicore__ bool stopped(StopSite = StopSite::step) const {
        if (async_mte && mte_ops.ub.simt) {
            auto* out = reinterpret_cast<__ubuf__ uint32_t*>(uintptr_t{kSimtStopResultOffset});
            asc_vf_call<vf_poll_any_stop>(cce::dim3(32u),
                const_cast<__gm__ uint32_t*>(stop.local),
                const_cast<__gm__ uint32_t*>(stop.pools),
                const_cast<__gm__ uint32_t*>(stop.peers),
                stop.ranks, stop.epoch, out);
            fence<PIPE_V, PIPE_S>(7u);
            asc_sync_data_barrier(DSB_UB);
            __asm__ __volatile__("" ::: "memory");
            return out[0] != 0u;
        }
        return stop.full();
    }
    __aicore__ bool local_stopped(bool = false) const {
        return stop.local_only();
    }
    __aicore__ void begin_slot() {}
    __aicore__ void end_slot() {}
    __aicore__ void observed_ready(uint32_t) {}

    __aicore__ bool probe_ready_batch(uint32_t first_slot, uint32_t slots, uint32_t count,
                                      uint32_t* ready_vals, uint32_t* done_vals) const {
        if (!async_mte || !mte_ops.ub.simt || !count || count > kRowBatchBlocks) return false;
        auto* out = reinterpret_cast<__ubuf__ uint32_t*>(
            static_cast<uintptr_t>(mte_ops.ub.simt + kSimtWqeOutOffset));
        auto* pr_base = signal_ptr(run.workspace_base, run.regions.plan_ready, 0u);
        auto* gd_base = signal_ptr(run.workspace_base, run.regions.g_done, 0u);
        fence<PIPE_S, PIPE_V>(7u);
        asc_vf_call<vf_probe_ready>(cce::dim3(32u), pr_base, gd_base, first_slot, slots, count, out);
        fence<PIPE_V, PIPE_S>(7u);
        asc_sync_data_barrier(DSB_UB);
        __asm__ __volatile__("" ::: "memory");
        for (uint32_t k = 0; k < count; ++k) {
            ready_vals[k] = out[k];
            done_vals[k] = out[16u + k];
        }
        return true;
    }
    __aicore__ bool prepare_blocks_batch(uint32_t first_slot, uint32_t slots, uint32_t count) const {
        if (!async_mte || !mte_ops.ub.simt || !count || count > kRowBatchBlocks) return false;
        auto* out = reinterpret_cast<__ubuf__ uint32_t*>(
            static_cast<uintptr_t>(mte_ops.ub.simt + kSimtWqeOutOffset));
        auto* desc_base = reinterpret_cast<__gm__ uint32_t*>(
            block_desc_ptr(run.workspace_base + run.regions.block_desc.offset, 0u));
        fence<PIPE_S, PIPE_V>(7u);
        asc_vf_call<vf_load_block_descs>(cce::dim3(96u), desc_base, first_slot, slots, count, out);
        fence<PIPE_V, PIPE_S>(7u);
        asc_sync_data_barrier(DSB_UB);
        __asm__ __volatile__("" ::: "memory");
        return true;
    }
    __aicore__ bool probe_ooo_ready(uint32_t first_slot, uint32_t slots, uint32_t window,
                                    uint32_t first_gen, const uint64_t (&skip_mask)[2],
                                    uint64_t (&ready_mask)[2], bool& any_bad,
                                    bool gd_only = false) const {
        ready_mask[0] = 0u;
        ready_mask[1] = 0u;
        any_bad = false;
        if (!async_mte || !mte_ops.ub.simt || !window || window > kOooWindow || window > slots) return false;
        auto* out = reinterpret_cast<__ubuf__ uint32_t*>(
            static_cast<uintptr_t>(kSimtReadyResultOffset));
        auto* pr_base = signal_ptr(run.workspace_base, run.regions.plan_ready, 0u);
        auto* gd_base = signal_ptr(run.workspace_base, run.regions.g_done, 0u);
        fence<PIPE_S, PIPE_V>(7u);
        asc_vf_call<vf_probe_ooo_ready>(cce::dim3(32u), pr_base, gd_base,
            first_slot, slots, window, first_gen,
            static_cast<uint32_t>(skip_mask[0]), static_cast<uint32_t>(skip_mask[0] >> 32u),
            static_cast<uint32_t>(skip_mask[1]), static_cast<uint32_t>(skip_mask[1] >> 32u),
            gd_only ? 1u : 0u, out);
        fence<PIPE_V, PIPE_S>(7u);
        asc_sync_data_barrier(DSB_UB);
        __asm__ __volatile__("" ::: "memory");
        ready_mask[0] = uint64_t{out[0]} | (uint64_t{out[1]} << 32u);
        ready_mask[1] = uint64_t{out[2]} | (uint64_t{out[3]} << 32u);
        any_bad = out[4] != 0u;
        return true;
    }
    __aicore__ bool prepare_blocks_list(const uint32_t* slot_list, uint32_t count) {
        if (!async_mte || !mte_ops.ub.simt || !count || count > kRowBatchBlocks) return false;
        auto* out = reinterpret_cast<__ubuf__ uint32_t*>(
            static_cast<uintptr_t>(mte_ops.ub.simt + kSimtWqeOutOffset));
        auto* slots_ub = out + 96u;
        for (uint32_t k = 0; k < count; ++k) slots_ub[k] = slot_list[k];
        auto* desc_base = reinterpret_cast<__gm__ uint32_t*>(
            block_desc_ptr(run.workspace_base + run.regions.block_desc.offset, 0u));
        if (rows_mte2_pending) {
            deep_gemm::wait<PIPE_MTE2, PIPE_S>(PipeEvent<PIPE_MTE2, PIPE_S>{7u});
            rows_mte2_pending = false;
        }
        asc_sync_data_barrier(DSB_UB);
        fence<PIPE_S, PIPE_V>(7u);
        asc_vf_call<vf_load_block_descs_list>(cce::dim3(96u), desc_base, slots_ub, count, out);
        fence<PIPE_V, PIPE_S>(7u);
        asc_sync_data_barrier(DSB_UB);
        __asm__ __volatile__("" ::: "memory");
        return true;
    }
    __aicore__ BlockDesc block_cached(uint32_t k) const {
        auto* d = reinterpret_cast<__ubuf__ const uint32_t*>(
            static_cast<uintptr_t>(mte_ops.ub.simt + kSimtWqeOutOffset)) + k * 6u;
        return {d[0], d[1], d[2], d[3], d[4], d[5]};
    }
    __aicore__ BlockDesc block(uint32_t s) const {
        // BlockSlot is 128 B aligned with BlockDesc at offset 0 (24 B).
        // Three 64-bit loads halve uncached DDR transactions per block.
        static_assert(sizeof(BlockDesc) == 24u && offsetof(BlockDesc, epoch) == 0u &&
                      offsetof(BlockDesc, b) == 4u && offsetof(BlockDesc, kind) == 8u &&
                      offsetof(BlockDesc, expert) == 12u && offsetof(BlockDesc, first) == 16u &&
                      offsetof(BlockDesc, valid) == 20u);
        auto* words = reinterpret_cast<__gm__ const uint64_t*>(
            block_desc_ptr(run.workspace_base + run.regions.block_desc.offset, s));
        const uint64_t w0 = DeviceMemOps::load64(words);
        const uint64_t w1 = DeviceMemOps::load64(words + 1u);
        const uint64_t w2 = DeviceMemOps::load64(words + 2u);
        return {static_cast<uint32_t>(w0), static_cast<uint32_t>(w0 >> 32u),
                static_cast<uint32_t>(w1), static_cast<uint32_t>(w1 >> 32u),
                static_cast<uint32_t>(w2), static_cast<uint32_t>(w2 >> 32u)};
    }
    __aicore__ void wait_rows_batch() {
        if (!rows_mte2_pending) return;
        deep_gemm::wait<PIPE_MTE2, PIPE_S>(PipeEvent<PIPE_MTE2, PIPE_S>{7u});
        asc_sync_data_barrier(DSB_UB);
        rows_mte2_pending = false;
    }
    __aicore__ void prepare_rows(uint32_t s, uint32_t begin, uint32_t end) {
        if (!async_mte) return;
        wait_rows_batch();
        row_base_offset = kRowCacheOffset;
        first_row = begin;
        const uint32_t bytes = (end - begin) * sizeof(RowDesc);
        auto* src = row_desc_ptr(run.workspace_base, run.regions, s, begin);
        auto* dst = reinterpret_cast<__ubuf__ uint8_t*>(uintptr_t{kRowCacheOffset});
        fence<PIPE_S, PIPE_MTE2>(7u);
        // One exact-length burst, including unaligned 20-byte tails. Only the
        // UB stride is rounded, so the next slot is never read speculatively.
        asc_copy_gm2ub_align(dst, reinterpret_cast<__gm__ uint8_t*>(src), 1, bytes, 0, 0,
            false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, bytes, (bytes + 31u) & ~31u);
        fence<PIPE_MTE2, PIPE_S>(7u);
        asc_sync_data_barrier(DSB_UB);
    }
    __aicore__ void prepare_rows_batch(const PreparedBlock* items, uint32_t count) {
        if (!async_mte) return;
        wait_rows_batch();
        const bool fm = has_fullmesh();
        bool copied = false;
        for (uint32_t i = 0; i < count; ++i) {
            if (fm) {
                const bool routed = items[i].kind == 0u;
                const uint32_t copy_begin = routed ? 0u : items[i].begin;
                const uint32_t copy_end = routed ? items[i].full_valid : items[i].end;
                if (copy_begin >= copy_end) continue;
                if (!copied) {
                    fence<PIPE_S, PIPE_MTE2>(7u);
                    copied = true;
                }
                const uint32_t bytes = (copy_end - copy_begin) * sizeof(RowDesc);
                auto* src = row_desc_ptr(run.workspace_base, run.regions, items[i].slot, copy_begin);
                auto* dst = reinterpret_cast<__ubuf__ uint8_t*>(
                    static_cast<uintptr_t>(mte_ops.ub.mesh_rows + items[i].ub_offset));
                asc_copy_gm2ub_align(dst, reinterpret_cast<__gm__ uint8_t*>(src), 1, bytes, 0, 0,
                    false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, bytes, (bytes + 31u) & ~31u);
                continue;
            }
            if (items[i].begin >= items[i].end) continue;
            if (!copied) {
                fence<PIPE_S, PIPE_MTE2>(7u);
                copied = true;
            }
            const uint32_t bytes = (items[i].end - items[i].begin) * sizeof(RowDesc);
            auto* src = row_desc_ptr(run.workspace_base, run.regions, items[i].slot, items[i].begin);
            auto* dst = reinterpret_cast<__ubuf__ uint8_t*>(
                static_cast<uintptr_t>(kRowCacheOffset + items[i].ub_offset));
            asc_copy_gm2ub_align(dst, reinterpret_cast<__gm__ uint8_t*>(src), 1, bytes, 0, 0,
                false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, bytes, (bytes + 31u) & ~31u);
        }
        if (copied) {
            // Overlap GM->UB RowDesc MTE2 with PIPE_S SimtBatchHeader setup;
            // consumed by run_simt_prepare_batch() or select_rows().
            deep_gemm::notify<PIPE_MTE2, PIPE_S>(PipeEvent<PIPE_MTE2, PIPE_S>{7u});
            rows_mte2_pending = true;
        }
    }
    __aicore__ void select_rows(uint32_t, uint32_t begin, uint32_t, uint32_t ub_offset) {
        wait_rows_batch();
        row_base_offset = (has_fullmesh() ? mte_ops.ub.mesh_rows : kRowCacheOffset) + ub_offset;
        first_row = begin;
    }
    __aicore__ RowDesc row(uint32_t s, uint32_t m) const {
        if (async_mte) {
            auto* r = reinterpret_cast<__ubuf__ const RowDesc*>(
                static_cast<uintptr_t>(row_base_offset)) + (m - first_row);
            return {r->src_rank, r->token, r->topk_pos, r->return_id, 0.f};
        }
        auto* r = row_desc_ptr(run.workspace_base, run.regions, s, m);
        return {DeviceMemOps::load32(&r->src_rank), DeviceMemOps::load32(&r->token),
            DeviceMemOps::load32(&r->topk_pos), DeviceMemOps::load32(&r->return_id), 0.f};
    }
    __aicore__ void submitted_block(bool, uint32_t) {}
    __aicore__ uint32_t error_epoch(uint32_t worker) const {
        auto* src = region_ptr<ErrorRecord>(run.workspace_base, run.regions.c_private_progress,
            (p.errors + worker) * kSignalStrideBytes);
        return DeviceMemOps::load32(&src->epoch);
    }
    __aicore__ ErrorRecord error(uint32_t worker) const {
        auto* src = region_ptr<ErrorRecord>(run.workspace_base, run.regions.c_private_progress,
            (p.errors + worker) * kSignalStrideBytes);
        const uint32_t epoch = DeviceMemOps::load32(&src->epoch);
        if (epoch != run.epoch) return {};
        DeviceMemOps::barrier_ddr();
        return {epoch, DeviceMemOps::load32(&src->code), DeviceMemOps::load32(&src->object_kind),
            DeviceMemOps::load32(&src->object_id), DeviceMemOps::load32(&src->expected),
            DeviceMemOps::load32(&src->observed), DeviceMemOps::load32(&src->origin_rank),
            DeviceMemOps::load32(&src->origin_pool)};
    }
    __aicore__ void record_error(const ErrorRecord& e) {
        auto* dest = region_ptr<ErrorRecord>(run.workspace_base, run.regions.c_private_progress,
            (p.errors + id) * kSignalStrideBytes);
        if (DeviceMemOps::load32(&dest->epoch) == run.epoch) return;
        DeviceMemOps::store32(&dest->code, e.code);
        DeviceMemOps::store32(&dest->object_kind, e.object_kind);
        DeviceMemOps::store32(&dest->object_id, e.object_id);
        DeviceMemOps::store32(&dest->expected, e.expected);
        DeviceMemOps::store32(&dest->observed, e.observed);
        DeviceMemOps::store32(&dest->origin_rank, e.origin_rank);
        DeviceMemOps::store32(&dest->origin_pool, e.origin_pool);
        release_signal_scalar(&dest->epoch, run.epoch);
    }
    __aicore__ void publish_error(const ErrorRecord& e) {
        publish_pool_error(run, PoolId::kC, static_cast<ErrorCode>(e.code),
            static_cast<ObjectKind>(e.object_kind), e.object_id, e.expected, e.observed);
    }
    __aicore__ bool has_fullmesh() const { return use_fullmesh_ || use_clos24_2d_; }
    __aicore__ bool has_mesh_queue() const { return use_mesh_q_; }
    __aicore__ uint32_t poll_data() {
        uint32_t polls = poll_completions(data);
        if (has_mesh_queue()) polls += poll_completions(mesh);
        return polls;
    }
    __aicore__ uint32_t poll_data_tail() {
        uint32_t polls = poll_completions(data, 32u);
        if (has_mesh_queue()) polls += poll_completions(mesh, 32u);
        return polls;
    }
    __aicore__ uint32_t staged_data() const { return data.staged + mesh.staged; }
    __aicore__ bool uses_urma_first() const { return peers != nullptr; }
    __aicore__ bool supports_simt_batch() const {
        return async_mte && peers && data.sq && mte_ops.ub.simt != 0u;
    }
    __aicore__ bool mte_idle() const { return mte.idle() && !deferred_mte_count; }
    __aicore__ bool can_defer_mte_to_tail() const {
        return mte.idle() && mte_ops.ub.deferred_mte != 0u &&
               (deferred_mte_count + kSimtMaxRows <= kMaxDeferredMteJobs);
    }
    __aicore__ bool is_mte_peer(uint32_t peer) const {
        return peer == run.shape.rank || (peers && is_mte(peers[peer].backend));
    }
    // Stage 14: R0 aggregates AllRankReady and S0 aggregates Abort/PeerAbort
    // into single 128 B private slots in plain and light-trace builds, keeping
    // per-peer Ready timestamps and per-worker stop counters intact in full trace.
    __aicore__ bool uses_aggregated_ready() const {
#if !defined(DEEP_GEMM_COMBINE_TRACE) || defined(DEEP_GEMM_COMBINE_TRACE_LIGHT)
        return workers > 1u;
#else
        return false;
#endif
    }
    __aicore__ bool uses_aggregated_stop() const {
#if !defined(DEEP_GEMM_COMBINE_TRACE) || defined(DEEP_GEMM_COMBINE_TRACE_LIGHT)
        return workers > 1u;
#else
        return false;
#endif
    }
    __aicore__ bool poll_all_ready_fast(bool& ready_out) const {
        // Keep scalar per-peer Ready polling under DEEP_GEMM_COMBINE_TRACE so
        // full traces record exact per-peer observed_ready(k) timestamps.
#ifndef DEEP_GEMM_COMBINE_TRACE
        if (async_mte && mte_ops.ub.simt) {
            auto* out = reinterpret_cast<__ubuf__ uint32_t*>(uintptr_t{kSimtReadyResultOffset});
            auto* base = signal_ptr(run.workspace_base, run.regions.c_return_ctrl, 0u);
            asc_vf_call<vf_poll_all_ready>(cce::dim3(32u),
                base, run.shape.num_ranks, run.epoch, out);
            fence<PIPE_V, PIPE_S>(7u);
            asc_sync_data_barrier(DSB_UB);
            __asm__ __volatile__("" ::: "memory");
            ready_out = out[0] != 0u;
            return true;
        }
#endif
        ready_out = false;
        return false;
    }
    __aicore__ void ensure_mte3_non_atomic() {
        mte_ops.ensure_non_atomic();
        reducer.ensure_non_atomic();
    }
    __aicore__ void flush_ready() {
        ensure_mte3_non_atomic();
        data.flush();
        if (has_mesh_queue()) mesh.flush();
    }
    __aicore__ uint32_t service() {
        ensure_mte3_non_atomic();
        data.flush();
        if (has_mesh_queue()) mesh.flush();
        control.flush();
        const uint32_t polls = poll_data();
        return polls + poll_completions(control);
    }
    __aicore__ uint32_t transport_error() const {
        return configuration_error ? configuration_error
            : (data.error ? data.error : (mesh.error ? mesh.error : control.error));
    }
    __aicore__ bool completed(uint32_t goal, uint32_t mesh_goal = 0u) const {
        return static_cast<uint32_t>(data.retired) >= goal &&
               (!mesh_goal || static_cast<uint32_t>(mesh.retired) >= mesh_goal);
    }
    __aicore__ bool drained() const {
        return mte_idle() && data.drained() && (!has_mesh_queue() || mesh.drained()) && control.drained();
    }
    __aicore__ __ubuf__ SimtMteJob* deferred_mte_jobs() const {
        return reinterpret_cast<__ubuf__ SimtMteJob*>(
            static_cast<uintptr_t>(mte_ops.ub.deferred_mte));
    }
    __aicore__ bool uses_shared_atomic_y() const { return shared_atomic_y_eligible(run, workers); }
    __aicore__ bool uses_gmm_direct_shared_atomic_y() const {
        return gmm_direct_shared_atomic_y(run, workers);
    }
    __aicore__ bool wait_output_y_zero_ready() {
        if (output_y_zero_seen || !uses_shared_atomic_y()) return true;
        const uint32_t target = sentinel_reset_workers(run, workers);
        const uint64_t t0 = DeviceMemOps::now_cycle();
        while (private_load_relaxed(p.output_y_zero_done) < target) {
            if (local_stopped(true) ||
                (workers > 1u && private_load_relaxed(p.pool_stop) == run.epoch) ||
                DeviceMemOps::now_cycle() - t0 > kWaitCycles) {
                return false;
            }
            DeviceMemOps::backoff(kSentinelQuietBackoffCycles);
        }
        acquire_barrier();
        output_y_zero_seen = true;
        return true;
    }
    __aicore__ void drain_mte(DrainReason why) {
        wait_rows_batch();
        if (deferred_mte_count) {
            const uint32_t count = deferred_mte_count;
            deferred_mte_count = 0u;
            if (why != DrainReason::abort) {
                const uint32_t bytes = run.shape.hidden * 2u;
                auto* jobs = deferred_mte_jobs();
                reducer.ensure_non_atomic();
                for (uint32_t i = 0u; i < count; ++i) {
                    if ((jobs[i].dst & 1ull) != 0u && !wait_output_y_zero_ready()) continue;
                    mte.submit(jobs[i].src, jobs[i].dst, bytes);
                }
            }
        }
        mte.drain();
    }
    __aicore__ void flush_data(uint32_t threshold) {
        if (data.staged >= threshold || (has_mesh_queue() && mesh.staged >= threshold)) {
            ensure_mte3_non_atomic();
        }
        if (data.staged >= threshold) data.flush();
        if (has_mesh_queue() && mesh.staged >= threshold) mesh.flush();
    }
    __aicore__ void send_mte(uint64_t source, uint64_t destination, uint32_t bytes) {
        if ((destination & 1ull) != 0u && !wait_output_y_zero_ready()) return;
        if (async_mte) {
            reducer.ensure_non_atomic();
            mte.submit(source, destination, bytes);
        } else {
            ensure_mte3_non_atomic();
            mte_copy(source, destination & ~1ull, bytes);
        }
    }

    __aicore__ __gm__ const CommChannelDesc* channel(uint32_t peer, bool abort) const {
        return peer_channels.get(peer, abort);
    }
    __aicore__ bool write(__gm__ const CommChannelDesc* c, uint64_t source,
                          uint64_t offset, uint32_t bytes, bool control_word, bool abort, uint64_t& goal) {
        uint64_t destination = 0;
        if (!c || !remote_address(*c, control_word, offset, bytes, destination)) {
            configuration_error = TileXR::TILEXR_UDMA_STATUS_INVALID; return false;
        }
        if (is_mte(c->backend)) {
            // MTE uses one 32-byte block for a control word, preserving zeros
            // in the reserved part of the isolated 128-byte signal slot.
            if (control_word && !remote_address(*c, true, offset, 32u, destination)) {
                configuration_error = TileXR::TILEXR_UDMA_STATUS_INVALID; return false;
            }
            if (control_word) {
                ensure_mte3_non_atomic();
                mte_copy(source, destination, 32u);
            } else {
                send_mte(source, destination, bytes);
            }
            goal = 0;
            return true;
        }
        if (!registered_source(*c, source, bytes)) {
            configuration_error = TileXR::TILEXR_UDMA_STATUS_INVALID; return false;
        }
        ensure_mte3_non_atomic();
        return abort ? control.write(*c, source, destination, bytes, goal) :
                       data.write(*c, source, destination, bytes, goal);
    }
    __aicore__ bool send(uint32_t s, uint32_t m, const RowDesc& row, bool shared, uint64_t& goal,
                         uint64_t* mesh_goal = nullptr, uint32_t seg_begin = 0u, uint32_t seg_end = kBlockM,
                         uint32_t expert = 0u) {
        goal = 0u;
        if (mesh_goal) *mesh_goal = 0u;
        const bool in_seg = (m >= seg_begin && m < seg_end);
        if (!in_seg) {
            if (use_clos24_2d_) {
                if (shared || row.src_rank == run.shape.rank) return true;
            } else if (!use_fullmesh_ || shared || row.src_rank != mesh_peer) {
                return true;
            }
        }
        const uint64_t z_offset = z_tile_byte_offset(s, m, 0, run.shape.hidden);
        const uint64_t source = run.workspace_base + run.regions.z.offset + z_offset;
        const uint32_t bytes = run.shape.hidden * 2u;
        const uint64_t row_stride = return_row_stride_bytes(run.shape.hidden);
        const uint64_t bank_off = shared ? shared_out_bank_offset(run.shape, run.epoch)
                                         : return_bank_offset(run.shape, run.epoch);
        const uint64_t offset = bank_off + uint64_t{shared ? row.token : row.return_id} * row_stride;
        if (shared && uses_shared_atomic_y()) {
            if (row.token >= run.shape.num_tokens) {
                configuration_error = TileXR::TILEXR_UDMA_STATUS_INVALID; return false;
            }
            send_mte(source, (run.output_y + uint64_t{row.token} * bytes) | 1ull, bytes);
            return true;
        }
        if (shared || row.src_rank == run.shape.rank) {
            const auto& region = shared ? run.regions.shared_out : run.regions.return_buf;
            if (!contains(region.bytes, offset, bytes)) {
                configuration_error = TileXR::TILEXR_UDMA_STATUS_INVALID; return false;
            }
            send_mte(source, run.workspace_base + region.offset + offset, bytes);
            return true;
        }
        if (!peers) return write(channel(row.src_rank, false), source, offset, bytes, false, false, goal);
        // Initialization validated the complete Z and Return spans. Keep both
        // per-row bounds checks even when registration lookup is cached.
        if (!contains(run.regions.z.bytes, z_offset, bytes) ||
            !contains(run.regions.return_buf.bytes, offset, bytes)) {
            configuration_error = TileXR::TILEXR_UDMA_STATUS_INVALID; return false;
        }
        const auto* peer = peers + row.src_rank;
        const uint64_t destination = peer->return_base + offset;
        if (peer->backend == kMeshSkipTag) return true;
        if (peer->backend == kMeshBackendTag) {
            ensure_mte3_non_atomic();
            uint64_t mg = 0u;
            const bool ok = mesh.write_cached(peer, source, destination, bytes, mg);
            if (mesh_goal) *mesh_goal = mg;
            return ok;
        }
        if (!is_mte(peer->backend)) {
            ensure_mte3_non_atomic();
            if (use_clos24_2d_ && !shared) {
                const auto rt = clos24_2d_route(run.shape.rank, row.src_rank, expert);
                if (rt.worker != worker_id_) return true;
                if (rt.is_2p != 0u && peers_2p) {
                    uint64_t mg = 0u;
                    const bool ok = mesh.write_cached(peers_2p + row.src_rank, source, destination, bytes, mg);
                    if (mesh_goal) *mesh_goal = mg;
                    return ok;
                }
                return data.write_cached(peer, source, destination, bytes, goal);
            }
            if (use_clos20_dual_ && peers_2p && !shared && in_seg) {
                const uint32_t split_6p = clos20_dual_6p_rows(seg_end - seg_begin, 0u, clos_mode_);
                if (m - seg_begin >= split_6p) {
                    uint64_t mg = 0u;
                    const bool ok = mesh.write_cached(peers_2p + row.src_rank, source, destination, bytes, mg);
                    if (mesh_goal) *mesh_goal = mg;
                    return ok;
                }
            }
            return data.write_cached(peer, source, destination, bytes, goal);
        }
        send_mte(source, destination, bytes);
        return true;
    }

    __aicore__ __ubuf__ SimtBatchHeader* simt_header() const {
        return reinterpret_cast<__ubuf__ SimtBatchHeader*>(
            static_cast<uintptr_t>(mte_ops.ub.simt + kSimtHeaderOffset));
    }
    __aicore__ __ubuf__ uint32_t* simt_scratch() const {
        return reinterpret_cast<__ubuf__ uint32_t*>(
            static_cast<uintptr_t>(mte_ops.ub.simt + kSimtScratchOffset));
    }
    __aicore__ __ubuf__ SimtMteJob* simt_mte_jobs() const {
        return reinterpret_cast<__ubuf__ SimtMteJob*>(
            static_cast<uintptr_t>(mte_ops.ub.simt + kSimtMteJobsOffset));
    }
    __aicore__ __ubuf__ uint8_t* simt_wqe_out() const {
        return reinterpret_cast<__ubuf__ uint8_t*>(
            static_cast<uintptr_t>(mte_ops.ub.simt + kSimtWqeOutOffset));
    }
    __aicore__ __ubuf__ uint8_t* simt_mesh_wqe_out() const {
        return reinterpret_cast<__ubuf__ uint8_t*>(
            static_cast<uintptr_t>(mte_ops.ub.mesh_wqe_out));
    }
    __aicore__ __ubuf__ PrebuiltPackHeader* prebuild_pack_header() const {
        return reinterpret_cast<__ubuf__ PrebuiltPackHeader*>(
            static_cast<uintptr_t>(mte_ops.ub.simt + kSimtHeaderOffset));
    }
    __aicore__ __ubuf__ uint8_t* prebuild_clos_buf() const {
        return reinterpret_cast<__ubuf__ uint8_t*>(
            static_cast<uintptr_t>(mte_ops.ub.prebuild_clos));
    }
    __aicore__ __ubuf__ uint8_t* prebuild_mesh_buf() const {
        return reinterpret_cast<__ubuf__ uint8_t*>(
            static_cast<uintptr_t>(mte_ops.ub.prebuild_mesh));
    }
    __aicore__ __ubuf__ SimtMteJob* prebuild_mte_buf() const {
        return reinterpret_cast<__ubuf__ SimtMteJob*>(
            static_cast<uintptr_t>(mte_ops.ub.prebuild_mte));
    }
    __aicore__ bool supports_prebuild_cache() const {
        return supports_simt_batch() && mte_ops.ub.prebuild_clos != 0u &&
               ((run.flags & kFlagCombinePrebuildWqe) != 0u);
    }
    __aicore__ bool ro_unsignaled_mode() const {
        return uses_sentinel_reduce() && ((run.flags & kFlagCombineRoUnsignaledWqe) != 0u);
    }

    __aicore__ bool run_simt_prepare_batch(const PreparedBlock* batch, uint32_t count,
                                           uint32_t& total_rows, uint32_t& urma_count,
                                           uint32_t& mte_count, uint32_t* block_goals,
                                           bool defer_mte, bool& did_defer,
                                           uint32_t* mesh_count_out = nullptr,
                                           uint32_t* mesh_goals = nullptr,
                                           bool* clos_cqe_out = nullptr,
                                           bool* mesh_cqe_out = nullptr) {
        did_defer = false;
        if (mesh_count_out) *mesh_count_out = 0u;
        if (!async_mte || !peers || !data.sq || data.error || !mte_ops.ub.simt ||
            !count || count > kRowBatchBlocks) return false;
        const bool fm = has_fullmesh();
        const bool mesh_q = has_mesh_queue();
        if (mesh_q && mesh.error) return false;
        total_rows = 0u;
        bool uniform16 = true;
        bool any_routed = false;
        for (uint32_t k = 0; k < count; ++k) {
            const uint32_t n = batch[k].end - batch[k].begin;
            if (n != 16u) uniform16 = false;
            if (batch[k].kind == 0u) any_routed = true;
            total_rows += n;
        }
        const bool run_mesh = mesh_q && any_routed;
        const bool run_clos20_dual = use_clos20_dual_ && any_routed;
        const bool run_clos24_2d = use_clos24_2d_ && any_routed;
        if ((!total_rows && !run_mesh && !run_clos24_2d) || total_rows > kSimtMaxRows) return false;
        if (data.staged || (run_mesh && mesh.staged)) ensure_mte3_non_atomic();
        if (data.staged) data.flush();
        if (run_mesh && mesh.staged) mesh.flush();
        // Single-batch single-doorbell: one CQE covers the entire SIMT batch.
        const uint32_t clos_reserve = run_clos24_2d ? kSimtMaxRows : (total_rows ? total_rows : 1u);
        if (!data.can_reserve_batch(clos_reserve, 1u)) return false;
        if (run_mesh && !mesh.can_reserve_batch(run_clos20_dual ? clos_reserve : kSimtMaxRows, 1u)) return false;

        did_defer = defer_mte && mte_ops.ub.deferred_mte &&
                    (deferred_mte_count + total_rows <= kMaxDeferredMteJobs);
        auto* mte_dst = did_defer ? (deferred_mte_jobs() + deferred_mte_count) : simt_mte_jobs();

        auto* hdr = simt_header();
        const uint64_t ret_bank_off = return_bank_offset(run.shape, run.epoch);
        const uint64_t ret_bank_bytes = run.regions.return_buf.bytes >> 1u;
        const uint64_t sh_bank_off = shared_out_bank_offset(run.shape, run.epoch);
        const uint64_t sh_bank_bytes = run.regions.shared_out.bytes >> 1u;
        const bool atomic_y = uses_shared_atomic_y();
        const uint32_t row_bytes = run.shape.hidden * 2u;
        hdr->z_base = run.workspace_base + run.regions.z.offset;
        hdr->z_bytes = run.regions.z.bytes;
        hdr->self_return_base = run.workspace_base + run.regions.return_buf.offset + ret_bank_off;
        hdr->return_bytes = ret_bank_bytes;
        hdr->return_bank_offset = ret_bank_off;
        hdr->shared_out_base = atomic_y
            ? run.output_y
            : (run.workspace_base + run.regions.shared_out.offset + sh_bank_off);
        hdr->shared_out_bytes = atomic_y
            ? (uint64_t{run.shape.num_tokens} * row_bytes)
            : sh_bank_bytes;
        hdr->max_return_id = uint64_t{run.shape.num_topk} * run.shape.num_max_tokens_per_rank;
        hdr->row_bytes = row_bytes;
        hdr->return_row_stride = static_cast<uint32_t>(return_row_stride_bytes(run.shape.hidden));
        hdr->num_ranks = run.shape.num_ranks;
        hdr->self_rank = run.shape.rank;
        hdr->max_tokens = run.shape.num_max_tokens_per_rank;
        hdr->num_tokens = run.shape.num_tokens;
        hdr->num_topk = run.shape.num_topk;
        hdr->block_count = count;
        hdr->total_rows = total_rows;
        hdr->start_head = data.head;
        const bool ro_mode = ro_unsignaled_mode();
        const bool clos_cqe = !ro_mode || !defer_mte || data.need_mid_cqe(clos_reserve);
        const bool mesh_cqe = !ro_mode || !defer_mte || (run_mesh && mesh.need_mid_cqe(kSimtMaxRows));
        if (clos_cqe_out) *clos_cqe_out = clos_cqe;
        if (mesh_cqe_out) *mesh_cqe_out = mesh_cqe;
        hdr->uniform16 = (uniform16 ? 1u : 0u) |
                         (ro_mode ? 4u : 0u) |
                         (clos_cqe ? 0u : 8u) |
                         (mesh_cqe ? 0u : 16u);
        hdr->bad_flag = 0u;
        hdr->shared_atomic_y = atomic_y ? 1u : 0u;
        hdr->mesh_overflow = 0u;
        if (run_mesh) {
            hdr->mesh_peer = mesh_peer;
            hdr->mesh_start_head = mesh.head;
            hdr->mesh_count = 0u;
        } else if (run_clos24_2d) {
            hdr->mesh_peer = kNone;
            hdr->mesh_start_head = 0u;
            hdr->mesh_count = 0u;
        }
        uint32_t prefix = 0u;
        hdr->row_prefix[0] = 0u;
        for (uint32_t k = 0; k < count; ++k) {
            hdr->slot[k] = batch[k].slot;
            hdr->begin[k] = batch[k].begin;
            hdr->kind[k] = batch[k].kind;
            hdr->ub_offset[k] = (fm && batch[k].kind == 0u)
                ? (batch[k].ub_offset + batch[k].begin * static_cast<uint32_t>(sizeof(RowDesc)))
                : batch[k].ub_offset;
            if (run_clos20_dual) {
                hdr->full_valid[k] = clos20_dual_6p_rows(batch[k].end - batch[k].begin, batch[k].block, clos_mode_);
            } else if (run_clos24_2d) {
                hdr->full_valid[k] = (batch[k].full_valid & 0xffffu) | (batch[k].expert << 16u);
                hdr->mesh_ub_offset[k] = batch[k].ub_offset;
            } else if (run_mesh) {
                hdr->full_valid[k] = batch[k].full_valid;
                hdr->mesh_ub_offset[k] = batch[k].ub_offset;
            }
            prefix += batch[k].end - batch[k].begin;
            hdr->row_prefix[k + 1u] = prefix;
        }
        if (rows_mte2_pending) {
            deep_gemm::wait<PIPE_MTE2, PIPE_S>(PipeEvent<PIPE_MTE2, PIPE_S>{7u});
            rows_mte2_pending = false;
        }
        asc_sync_data_barrier(DSB_UB);
        fence<PIPE_S, PIPE_V>(7u);
        auto* row_cache_ptr = reinterpret_cast<__ubuf__ const uint8_t*>(
            static_cast<uintptr_t>(fm ? mte_ops.ub.mesh_rows : kRowCacheOffset));
        if (run_clos20_dual) {
            const uint32_t max_mte = did_defer ? (kMaxDeferredMteJobs - deferred_mte_count) : kSimtMaxRows;
            asc_vf_call<simt_build_clos24_slice_vf>(cce::dim3(32u),
                hdr, row_cache_ptr, peers, peers_2p, mte_dst, simt_wqe_out(), simt_mesh_wqe_out(),
                kSimtMaxRows, kSimtMaxRows, max_mte);
        } else if (run_clos24_2d) {
            const uint32_t max_mte = did_defer ? (kMaxDeferredMteJobs - deferred_mte_count) : kSimtMaxRows;
            asc_vf_call<simt_build_clos24_2d_vf>(cce::dim3(32u),
                hdr, row_cache_ptr, peers, peers_2p, mte_dst, simt_wqe_out(), simt_mesh_wqe_out(),
                worker_id_, kSimtMaxRows, kSimtMaxRows, max_mte);
        } else {
            asc_vf_call<simt_build_send_batch_vf>(cce::dim3(kSimtThreads),
                hdr, row_cache_ptr, peers, simt_scratch(), mte_dst, simt_wqe_out());
            if (run_mesh) {
                asc_sync_pipe(PIPE_V);
                asc_vf_call<simt_build_mesh_batch_vf>(cce::dim3(32u),
                    hdr, row_cache_ptr, peers, simt_mesh_wqe_out());
            }
        }
        fence<PIPE_V, PIPE_MTE3>(6u);
        fence<PIPE_V, PIPE_S>(7u);
        asc_sync_data_barrier(DSB_UB);
        __asm__ __volatile__("" ::: "memory");
        if (hdr->bad_flag || hdr->mesh_overflow) {
            did_defer = false;
            return false;
        }
        urma_count = hdr->urma_count;
        mte_count = hdr->mte_count;
        const uint32_t mesh_count = run_mesh ? hdr->mesh_count : 0u;
        if (mesh_count_out) *mesh_count_out = mesh_count;
        if (did_defer) deferred_mte_count += mte_count;
        const uint32_t base_issued = static_cast<uint32_t>(data.issued);
        const uint32_t mesh_base_issued = run_mesh ? static_cast<uint32_t>(mesh.issued) : 0u;
        for (uint32_t k = 0; k < count; ++k) {
            const uint32_t end_u = hdr->block_urma_end[k];
            block_goals[k] = end_u ? (base_issued + end_u) : 0u;
            if (mesh_goals) {
                const uint32_t end_m = run_mesh ? hdr->block_mesh_end[k] : 0u;
                mesh_goals[k] = end_m ? (mesh_base_issued + end_m) : 0u;
            }
        }
        return true;
    }

    __aicore__ void flush_simt_urma(uint32_t urma_count) {
        if (!urma_count) return;
        ensure_mte3_non_atomic();
        data.flush_external(simt_wqe_out(), urma_count, true);
    }

    __aicore__ void flush_simt_mesh(uint32_t mesh_count) {
        if (!mesh_count) return;
        ensure_mte3_non_atomic();
        mesh.flush_external(simt_mesh_wqe_out(), mesh_count, true);
    }

    __aicore__ void submit_simt_mte(uint32_t mte_count) {
        const uint32_t bytes = run.shape.hidden * 2u;
        auto* jobs = simt_mte_jobs();
        if (mte_count) reducer.ensure_non_atomic();
        for (uint32_t i = 0u; i < mte_count; ++i) {
            if ((jobs[i].dst & 1ull) != 0u && !wait_output_y_zero_ready()) continue;
            mte.submit(jobs[i].src, jobs[i].dst, bytes);
        }
    }

    __aicore__ void stage_simt_pair_to_sq(uint32_t urma_count, uint32_t mesh_count) {
        if (!urma_count && !mesh_count) return;
        ensure_mte3_non_atomic();
        if (urma_count) data.stage_external_mte3(simt_wqe_out(), urma_count, true);
        if (mesh_count) mesh.stage_external_mte3(simt_mesh_wqe_out(), mesh_count, true);
        fence<PIPE_MTE3, PIPE_S>(6u);
        asc_sync_data_barrier(DSB_DDR);
    }

    __aicore__ void ring_staged_simt_pair(uint32_t urma_count, uint32_t mesh_count,
                                          bool clos_cqe = true, bool mesh_cqe = true) {
        if (urma_count) data.ring_staged_external(urma_count, clos_cqe);
        if (mesh_count) mesh.ring_staged_external(mesh_count, mesh_cqe);
    }

    __aicore__ void flush_simt_pair(uint32_t urma_count, uint32_t mesh_count,
                                    bool clos_cqe = true, bool mesh_cqe = true) {
        if (!urma_count && !mesh_count) return;
        stage_simt_pair_to_sq(urma_count, mesh_count);
        ring_staged_simt_pair(urma_count, mesh_count, clos_cqe, mesh_cqe);
    }

    __aicore__ void flush_unsignaled_cqe() {
        const bool need_d = data.has_unsignaled();
        const bool need_m = has_mesh_queue() && mesh.has_unsignaled();
        if (!need_d && !need_m) return;
        ensure_mte3_non_atomic();
        const bool staged_d = need_d && data.stage_cqe_nop_mte3();
        const bool staged_m = need_m && mesh.stage_cqe_nop_mte3();
        if (!staged_d && !staged_m) return;
        fence<PIPE_MTE3, PIPE_S>(6u);
        asc_sync_data_barrier(DSB_DDR);
        if (staged_d) data.ring_staged_external(1u, true);
        if (staged_m) mesh.ring_staged_external(1u, true);
    }

    // Build WQE templates for a chunk of up to kRowBatchBlocks Routed blocks
    // directly into the UB prebuild cache during the post-d_end idle window.
    __attribute__((noinline)) __aicore__ bool prebuild_simt_chunk(const PreparedBlock* batch, uint32_t count,
                                        uint32_t& clos_used, uint32_t& mesh_used,
                                        uint32_t& mte_used, PrebuiltBlockMeta* metas) {
        if (!supports_prebuild_cache() || !peers || !data.sq || data.error ||
            !count || count > kRowBatchBlocks) {
            wait_rows_batch();
            return false;
        }
        const bool fm = has_fullmesh();
        const bool mesh_q = has_mesh_queue();
        if (mesh_q && mesh.error) { wait_rows_batch(); return false; }
        uint32_t total_rows = 0u;
        bool uniform16 = true;
        for (uint32_t k = 0u; k < count; ++k) {
            if (batch[k].kind != 0u) { wait_rows_batch(); return false; }
            const uint32_t n = batch[k].end - batch[k].begin;
            if (n != 16u) uniform16 = false;
            total_rows += n;
        }
        if (use_clos20_dual_ || use_clos24_2d_) {
            if ((!total_rows && !fm) || total_rows > kSimtMaxRows ||
                clos_used >= kPrebuildMaxClosWqes ||
                (mesh_q && mesh_used >= kPrebuildMaxMeshWqes) ||
                mte_used >= kPrebuildMaxMteJobs) {
                wait_rows_batch();
                return false;
            }
        } else if ((!total_rows && !fm) || total_rows > kSimtMaxRows ||
            clos_used + total_rows > kPrebuildMaxClosWqes ||
            mte_used + total_rows > kPrebuildMaxMteJobs ||
            (fm && mesh_used + kSimtMaxRows > kPrebuildMaxMeshWqes)) {
            wait_rows_batch();
            return false;
        }
        auto* hdr = simt_header();
        const uint64_t ret_bank_off = return_bank_offset(run.shape, run.epoch);
        const uint64_t ret_bank_bytes = run.regions.return_buf.bytes >> 1u;
        const uint64_t sh_bank_off = shared_out_bank_offset(run.shape, run.epoch);
        const uint64_t sh_bank_bytes = run.regions.shared_out.bytes >> 1u;
        const bool atomic_y = uses_shared_atomic_y();
        const uint32_t row_bytes = run.shape.hidden * 2u;
        hdr->z_base = run.workspace_base + run.regions.z.offset;
        hdr->z_bytes = run.regions.z.bytes;
        hdr->self_return_base = run.workspace_base + run.regions.return_buf.offset + ret_bank_off;
        hdr->return_bytes = ret_bank_bytes;
        hdr->return_bank_offset = ret_bank_off;
        hdr->shared_out_base = atomic_y
            ? run.output_y
            : (run.workspace_base + run.regions.shared_out.offset + sh_bank_off);
        hdr->shared_out_bytes = atomic_y
            ? (uint64_t{run.shape.num_tokens} * row_bytes)
            : sh_bank_bytes;
        hdr->max_return_id = uint64_t{run.shape.num_topk} * run.shape.num_max_tokens_per_rank;
        hdr->row_bytes = row_bytes;
        hdr->return_row_stride = static_cast<uint32_t>(return_row_stride_bytes(run.shape.hidden));
        hdr->num_ranks = run.shape.num_ranks;
        hdr->self_rank = run.shape.rank;
        hdr->max_tokens = run.shape.num_max_tokens_per_rank;
        hdr->num_tokens = run.shape.num_tokens;
        hdr->num_topk = run.shape.num_topk;
        hdr->block_count = count;
        hdr->total_rows = total_rows;
        hdr->start_head = 0u;
        hdr->uniform16 = (uniform16 ? 1u : 0u) | 2u;  // bit 1: omit ORDERED_COMPLETION + emit block_mte_end
        hdr->bad_flag = 0u;
        hdr->shared_atomic_y = atomic_y ? 1u : 0u;
        hdr->mesh_overflow = 0u;
        if (mesh_q || use_clos24_2d_) {
            hdr->mesh_peer = mesh_q ? mesh_peer : kNone;
            hdr->mesh_start_head = 0u;
            hdr->mesh_count = 0u;
        }
        uint32_t prefix = 0u;
        hdr->row_prefix[0] = 0u;
        for (uint32_t k = 0u; k < count; ++k) {
            hdr->slot[k] = batch[k].slot;
            hdr->begin[k] = batch[k].begin;
            hdr->kind[k] = 0u;
            hdr->ub_offset[k] = fm
                ? (batch[k].ub_offset + batch[k].begin * static_cast<uint32_t>(sizeof(RowDesc)))
                : batch[k].ub_offset;
            if (use_clos20_dual_) {
                hdr->full_valid[k] = clos20_dual_6p_rows(batch[k].end - batch[k].begin, batch[k].block, clos_mode_);
            } else if (use_clos24_2d_) {
                hdr->full_valid[k] = (batch[k].full_valid & 0xffffu) | (batch[k].expert << 16u);
                hdr->mesh_ub_offset[k] = batch[k].ub_offset;
            } else if (fm) {
                hdr->full_valid[k] = batch[k].full_valid;
                hdr->mesh_ub_offset[k] = batch[k].ub_offset;
            }
            prefix += batch[k].end - batch[k].begin;
            hdr->row_prefix[k + 1u] = prefix;
        }
        if (rows_mte2_pending) {
            deep_gemm::wait<PIPE_MTE2, PIPE_S>(PipeEvent<PIPE_MTE2, PIPE_S>{7u});
            rows_mte2_pending = false;
        }
        asc_sync_data_barrier(DSB_UB);
        fence<PIPE_S, PIPE_V>(7u);
        auto* row_cache_ptr = reinterpret_cast<__ubuf__ const uint8_t*>(
            static_cast<uintptr_t>(fm ? mte_ops.ub.mesh_rows : kRowCacheOffset));
        if (use_clos20_dual_) {
            asc_vf_call<simt_build_clos24_slice_vf>(cce::dim3(32u),
                hdr, row_cache_ptr, peers, peers_2p,
                prebuild_mte_buf() + mte_used,
                prebuild_clos_buf() + clos_used * Queue::kWqeBytes,
                prebuild_mesh_buf() + mesh_used * Queue::kWqeBytes,
                kPrebuildMaxClosWqes - clos_used,
                kPrebuildMaxMeshWqes - mesh_used,
                kPrebuildMaxMteJobs - mte_used);
        } else if (use_clos24_2d_) {
            asc_vf_call<simt_build_clos24_2d_vf>(cce::dim3(32u),
                hdr, row_cache_ptr, peers, peers_2p,
                prebuild_mte_buf() + mte_used,
                prebuild_clos_buf() + clos_used * Queue::kWqeBytes,
                prebuild_mesh_buf() + mesh_used * Queue::kWqeBytes,
                worker_id_,
                kPrebuildMaxClosWqes - clos_used,
                mesh_q ? (kPrebuildMaxMeshWqes - mesh_used) : 0u,
                kPrebuildMaxMteJobs - mte_used);
        } else {
            asc_vf_call<simt_build_send_batch_vf>(cce::dim3(kSimtThreads),
                hdr, row_cache_ptr, peers, simt_scratch(),
                prebuild_mte_buf() + mte_used,
                prebuild_clos_buf() + clos_used * Queue::kWqeBytes);
            if (fm) {
                asc_sync_pipe(PIPE_V);
                asc_vf_call<simt_build_mesh_batch_vf>(cce::dim3(32u),
                    hdr, row_cache_ptr, peers,
                    prebuild_mesh_buf() + mesh_used * Queue::kWqeBytes);
            }
        }
        fence<PIPE_V, PIPE_S>(7u);
        asc_sync_data_barrier(DSB_UB);
        __asm__ __volatile__("" ::: "memory");
        if (hdr->bad_flag || hdr->mesh_overflow) return false;

        uint32_t prev_c = 0u, prev_m = 0u, prev_t = 0u;
        for (uint32_t k = 0u; k < count; ++k) {
            auto& mt = metas[batch[k].block];
            const uint32_t ec = hdr->block_urma_end[k];
            const uint32_t em = mesh_q ? hdr->block_mesh_end[k] : 0u;
            const uint32_t et = hdr->block_mte_end[k];
            mt.clos_off = static_cast<uint16_t>(clos_used + prev_c);
            mt.clos_cnt = static_cast<uint16_t>(ec ? (ec - prev_c) : 0u);
            if (ec) prev_c = ec;
            mt.mesh_off = static_cast<uint16_t>(mesh_used + prev_m);
            mt.mesh_cnt = static_cast<uint16_t>(em ? (em - prev_m) : 0u);
            if (em) prev_m = em;
            mt.mte_off = static_cast<uint16_t>(mte_used + prev_t);
            mt.mte_cnt = static_cast<uint16_t>(et ? (et - prev_t) : 0u);
            if (et) prev_t = et;
            mt.valid = 1u;
        }
        clos_used += hdr->urma_count;
        if (mesh_q) mesh_used += hdr->mesh_count;
        mte_used += hdr->mte_count;
        return true;
    }

    // Ultra-fast hot path for prebuilt Routed blocks: 0 GM RowDesc loads,
    // 1 single 192T UB->UB VF packing both CLOS & FullMesh + patching w[0],
    // and 1 shared PIPE_MTE3->PIPE_S + DSB_DDR flush_simt_pair().
    __aicore__ bool send_prebuilt_batch(const PreparedBlock* batch, uint32_t count,
                                        const PrebuiltBlockMeta* metas,
                                        uint32_t* block_goals, bool defer_mte,
                                        uint32_t* mesh_goals,
                                        uint32_t* rows_sent_out = nullptr) {
        if (!async_mte || !data.sq || data.error || !mte_ops.ub.prebuild_clos ||
            !count || count > kRowBatchBlocks) return false;
        const bool fm = has_mesh_queue();
        if (fm && mesh.error) return false;

        uint32_t clos_total = 0u, mesh_total = 0u, mte_total = 0u;
        for (uint32_t k = 0u; k < count; ++k) {
            const auto& mt = metas[batch[k].block];
            if (!mt.valid) return false;
            clos_total += mt.clos_cnt;
            mesh_total += mt.mesh_cnt;
            mte_total += mt.mte_cnt;
        }
        if (clos_total > kSimtMaxRows || mesh_total > kSimtMaxRows) return false;
        if (data.staged || (mesh_total && mesh.staged)) ensure_mte3_non_atomic();
        if (data.staged) data.flush();
        if (mesh_total && mesh.staged) mesh.flush();
        if (clos_total && !data.can_reserve_batch(clos_total, 1u)) return false;
        if (mesh_total && !mesh.can_reserve_batch(mesh_total, 1u)) return false;

        const uint32_t base_issued = static_cast<uint32_t>(data.issued);
        const uint32_t mesh_base_issued = fm ? static_cast<uint32_t>(mesh.issued) : 0u;
        const bool ro_mode = ro_unsignaled_mode();
        const bool clos_cqe = !ro_mode || !defer_mte || data.need_mid_cqe(clos_total);
        const bool mesh_cqe = !ro_mode || !defer_mte || (fm && mesh.need_mid_cqe(mesh_total));
        if (clos_total || mesh_total) {
            const uint32_t clos_base_flag = ro_mode ? Queue::kRelaxOrderFlag : 0u;
            const uint32_t clos_last_flag = clos_cqe ? TileXR::TILEXR_UDMA_SQE_FLAG_ORDERED_COMPLETION
                                                     : Queue::kRelaxOrderFlag;
            const uint32_t mesh_base_flag = ro_mode ? Queue::kRelaxOrderFlag : 0u;
            const uint32_t mesh_last_flag = mesh_cqe ? TileXR::TILEXR_UDMA_SQE_FLAG_ORDERED_COMPLETION
                                                     : Queue::kRelaxOrderFlag;
            if (((run.flags & kFlagCombineFastSendLoop) != 0u) &&
                count <= 4u && clos_total <= 48u && mesh_total <= 48u) {
                // Small-batch (1..4 blocks) direct zero-copy fast path: patch w[0] +
                // flags in-place inside prebuild_clos_buf / prebuild_mesh_buf and stage
                // each block's slice directly to consecutive GM SQ offsets via MTE3,
                // bypassing the 192T SIMT VF launch + UB->UB copy + S<->V<->MTE3 fences.
                constexpr uint32_t kSqDepth = TileXR::TILEXR_UDMA_SQ_BB_COUNT;
                constexpr uint64_t kPosMask = 0x8000ffffull;
                uint32_t c_done = 0u, m_done = 0u;
                for (uint32_t k = 0u; k < count; ++k) {
                    const auto& mt = metas[batch[k].block];
                    if (mt.clos_cnt) {
                        __ubuf__ uint8_t* clos_ptr = prebuild_clos_buf() + mt.clos_off * Queue::kWqeBytes;
                        for (uint32_t i = 0u; i < mt.clos_cnt; ++i) {
                            auto* wb = clos_ptr + i * Queue::kWqeBytes;
                            auto* w64 = reinterpret_cast<__ubuf__ uint64_t*>(wb);
                            const uint32_t seq_head = data.head + c_done + i;
                            const uint64_t owner = static_cast<uint64_t>((seq_head & kSqDepth) == 0u) << 31u;
                            w64[0] = (w64[0] & ~kPosMask) | owner | (seq_head & (kSqDepth - 1u));
                            reinterpret_cast<__ubuf__ TileXR::UDMASqeCtx*>(wb)->flag =
                                (c_done + i + 1u == clos_total) ? clos_last_flag : clos_base_flag;
                        }
                        c_done += mt.clos_cnt;
                        block_goals[k] = base_issued + c_done;
                    } else {
                        block_goals[k] = 0u;
                    }
                    if (mt.mesh_cnt) {
                        __ubuf__ uint8_t* mesh_ptr = prebuild_mesh_buf() + mt.mesh_off * Queue::kWqeBytes;
                        for (uint32_t i = 0u; i < mt.mesh_cnt; ++i) {
                            auto* wb = mesh_ptr + i * Queue::kWqeBytes;
                            auto* w64 = reinterpret_cast<__ubuf__ uint64_t*>(wb);
                            const uint32_t seq_head = mesh.head + m_done + i;
                            const uint64_t owner = static_cast<uint64_t>((seq_head & kSqDepth) == 0u) << 31u;
                            w64[0] = (w64[0] & ~kPosMask) | owner | (seq_head & (kSqDepth - 1u));
                            reinterpret_cast<__ubuf__ TileXR::UDMASqeCtx*>(wb)->flag =
                                (m_done + i + 1u == mesh_total) ? mesh_last_flag : mesh_base_flag;
                        }
                        m_done += mt.mesh_cnt;
                        if (mesh_goals) mesh_goals[k] = mesh_base_issued + m_done;
                    } else if (mesh_goals) {
                        mesh_goals[k] = 0u;
                    }
                }
                ensure_mte3_non_atomic();
                asc_sync_data_barrier(DSB_UB);
                fence<PIPE_S, PIPE_MTE3>(6u);
                uint32_t c_pos = data.committed;
                uint32_t m_pos = fm ? mesh.committed : 0u;
                for (uint32_t k = 0u; k < count; ++k) {
                    const auto& mt = metas[batch[k].block];
                    if (mt.clos_cnt) {
                        data.stage_external_mte3_at(
                            prebuild_clos_buf() + mt.clos_off * Queue::kWqeBytes, mt.clos_cnt, c_pos);
                        c_pos += mt.clos_cnt;
                    }
                    if (mt.mesh_cnt) {
                        mesh.stage_external_mte3_at(
                            prebuild_mesh_buf() + mt.mesh_off * Queue::kWqeBytes, mt.mesh_cnt, m_pos);
                        m_pos += mt.mesh_cnt;
                    }
                }
                fence<PIPE_MTE3, PIPE_S>(6u);
                asc_sync_data_barrier(DSB_DDR);
                ring_staged_simt_pair(clos_total, mesh_total, clos_cqe, mesh_cqe);
            } else {
                auto* ph = prebuild_pack_header();
                ph->block_count = count;
                ph->clos_total = clos_total;
                ph->mesh_total = mesh_total;
                ph->clos_start_head = data.head;
                ph->mesh_start_head = fm ? mesh.head : 0u;
                ph->clos_base_flag = clos_base_flag;
                ph->clos_last_flag = clos_last_flag;
                ph->mesh_base_flag = mesh_base_flag;
                ph->mesh_last_flag = mesh_last_flag;
                uint32_t cp = 0u, mp = 0u;
                ph->clos_prefix[0] = 0u;
                ph->mesh_prefix[0] = 0u;
                for (uint32_t k = 0u; k < count; ++k) {
                    const auto& mt = metas[batch[k].block];
                    ph->clos_src_off[k] = mt.clos_off;
                    cp += mt.clos_cnt;
                    ph->clos_prefix[k + 1u] = cp;
                    block_goals[k] = mt.clos_cnt ? (base_issued + cp) : 0u;
                    ph->mesh_src_off[k] = mt.mesh_off;
                    mp += mt.mesh_cnt;
                    ph->mesh_prefix[k + 1u] = mp;
                    if (mesh_goals) mesh_goals[k] = mt.mesh_cnt ? (mesh_base_issued + mp) : 0u;
                }
                asc_sync_data_barrier(DSB_UB);
                fence<PIPE_S, PIPE_V>(7u);
                asc_vf_call<simt_pack_prebuilt_batch_vf>(cce::dim3(kSimtThreads),
                    ph, prebuild_clos_buf(), prebuild_mesh_buf(),
                    simt_wqe_out(), simt_mesh_wqe_out());
                fence<PIPE_V, PIPE_MTE3>(6u);
                flush_simt_pair(clos_total, mesh_total, clos_cqe, mesh_cqe);
            }
        } else {
            for (uint32_t k = 0u; k < count; ++k) {
                block_goals[k] = 0u;
                if (mesh_goals) mesh_goals[k] = 0u;
            }
        }
        if (mte_total) {
            const bool did_defer = defer_mte && mte_ops.ub.deferred_mte &&
                                   (deferred_mte_count + mte_total <= kMaxDeferredMteJobs);
            auto* src_jobs = prebuild_mte_buf();
            if (did_defer) {
                auto* dst_jobs = deferred_mte_jobs() + deferred_mte_count;
                uint32_t pos = 0u;
                for (uint32_t k = 0u; k < count; ++k) {
                    const auto& mt = metas[batch[k].block];
                    for (uint32_t j = 0u; j < mt.mte_cnt; ++j) {
                        const uint32_t idx = mt.mte_off + j;
                        dst_jobs[pos].src = src_jobs[idx].src;
                        dst_jobs[pos].dst = src_jobs[idx].dst;
                        ++pos;
                    }
                }
                deferred_mte_count += mte_total;
            } else {
                const uint32_t bytes = run.shape.hidden * 2u;
                reducer.ensure_non_atomic();
                for (uint32_t k = 0u; k < count; ++k) {
                    const auto& mt = metas[batch[k].block];
                    for (uint32_t j = 0u; j < mt.mte_cnt; ++j) {
                        const uint32_t idx = mt.mte_off + j;
                        const uint64_t job_src = src_jobs[idx].src;
                        const uint64_t job_dst = src_jobs[idx].dst;
                        if ((job_dst & 1ull) != 0u && !wait_output_y_zero_ready()) continue;
                        mte.submit(job_src, job_dst, bytes);
                    }
                }
            }
        }
        if (rows_sent_out) *rows_sent_out = clos_total + mesh_total + mte_total;
        return true;
    }

    __aicore__ bool send_prepared_batch(const PreparedBlock* batch, uint32_t count,
                                        uint32_t* block_goals, bool defer_mte = false,
                                        uint32_t* mesh_goals = nullptr) {
        uint32_t total_rows = 0u, urma_count = 0u, mte_count = 0u, mesh_count = 0u;
        bool did_defer = false, clos_cqe = true, mesh_cqe = true;
        if (!run_simt_prepare_batch(batch, count, total_rows, urma_count, mte_count,
                                    block_goals, defer_mte, did_defer,
                                    &mesh_count, mesh_goals, &clos_cqe, &mesh_cqe))
            return false;
        // Opt 2: Flush CLOS + dedicated FullMesh WQEs via a single shared
        // PIPE_MTE3 -> PIPE_S + DSB_DDR before emitting local MTE copies.
        flush_simt_pair(urma_count, mesh_count, clos_cqe, mesh_cqe);
        if (mte_count && !did_defer) submit_simt_mte(mte_count);
        return true;
    }
    __aicore__ bool notify(uint32_t peer, bool abort) {
        if (peer == run.shape.rank) {
            store(abort ? run.regions.peer_abort : run.regions.c_return_ctrl, run.shape.rank, run.epoch);
            return true;
        }
        uint64_t goal = 0;
        const uint64_t source = run.workspace_base + run.regions.c_send_staging.offset +
            uint64_t{id} * kSignalStrideBytes;
        const uint64_t offset = uint64_t{run.shape.rank} * kSignalStrideBytes;
        if (!abort && peers) {
            const auto* entry = peers + peer;
            const uint64_t ctrl_base = entry->header[5];
            if (ctrl_base) {
                const uint64_t dst = ctrl_base + offset;
                ensure_mte3_non_atomic();
                if (entry->backend == kMeshBackendTag) {
                    return mesh.write_cached(entry, source, dst, 4u, goal);
                }
                if (is_mte(entry->backend)) {
                    mte_copy(source, dst, 32u);
                    return true;
                }
                return data.write_cached(entry, source, dst, 4u, goal);
            }
        }
        return write(channel(peer, abort), source, offset, 4, true, abort, goal);
    }
    __aicore__ __ubuf__ TokenPlan* plan_cache() const {
        return reinterpret_cast<__ubuf__ TokenPlan*>(uintptr_t{kPlanCacheOffset});
    }
    __aicore__ __ubuf__ SentinelItem* sentinel_cache() const {
        return reinterpret_cast<__ubuf__ SentinelItem*>(uintptr_t{kPlanCacheOffset});
    }
    __aicore__ void fence_plans() const { asc_sync_data_barrier(DSB_UB); }
    __aicore__ void prepare_token_meta(uint32_t begin, uint32_t count) {
        wait_rows_batch();
        const uint32_t mask_bytes = count * sizeof(uint32_t);
        const uint32_t mask_stride = (mask_bytes + 31u) & ~31u;
        const uint32_t map_bytes = count * run.shape.num_topk * sizeof(uint32_t);
        meta_map_offset = kScratchBytes + mask_stride;
        auto* mask_src = region_ptr<uint32_t>(run.workspace_base, run.regions.expect_mask) + begin;
        auto* map_src = region_ptr<uint32_t>(run.workspace_base, run.regions.return_map) +
            uint64_t{begin} * run.shape.num_topk;
        auto* mask_dst = reinterpret_cast<__ubuf__ uint8_t*>(uintptr_t{kScratchBytes});
        auto* map_dst = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(meta_map_offset));
        fence<PIPE_S, PIPE_MTE2>(7u);
        asc_copy_gm2ub_align(mask_dst, reinterpret_cast<__gm__ uint8_t*>(mask_src), 1, mask_bytes, 0, 0,
            false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, mask_bytes, mask_stride);
        asc_copy_gm2ub_align(map_dst, reinterpret_cast<__gm__ uint8_t*>(map_src), 1, map_bytes, 0, 0,
            false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, map_bytes, (map_bytes + 31u) & ~31u);
        fence<PIPE_MTE2, PIPE_S>(7u);
        asc_sync_data_barrier(DSB_UB);
    }
    __aicore__ uint32_t expect_cached(uint32_t i) const {
        return reinterpret_cast<__ubuf__ const uint32_t*>(uintptr_t{kScratchBytes})[i];
    }
    __aicore__ uint32_t mapping_cached(uint32_t i, uint32_t k) const {
        return reinterpret_cast<__ubuf__ const uint32_t*>(static_cast<uintptr_t>(meta_map_offset))[
            i * run.shape.num_topk + k];
    }
    __aicore__ void prepare_sentinel_meta(uint32_t begin, uint32_t count) {
        wait_rows_batch();
        const uint32_t mask_bytes = count * sizeof(uint32_t);
        const uint32_t mask_stride = (mask_bytes + 31u) & ~31u;
        const uint32_t map_bytes = count * run.shape.num_topk * sizeof(uint32_t);
        sentinel_meta_map_offset = kSentinelMetaOffset + mask_stride;
        auto* mask_src = region_ptr<uint32_t>(run.workspace_base, run.regions.expect_mask) + begin;
        auto* map_src = region_ptr<uint32_t>(run.workspace_base, run.regions.return_map) +
            uint64_t{begin} * run.shape.num_topk;
        auto* mask_dst = reinterpret_cast<__ubuf__ uint8_t*>(uintptr_t{kSentinelMetaOffset});
        auto* map_dst = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(sentinel_meta_map_offset));
        fence<PIPE_S, PIPE_MTE2>(7u);
        asc_copy_gm2ub_align(mask_dst, reinterpret_cast<__gm__ uint8_t*>(mask_src), 1, mask_bytes, 0, 0,
            false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, mask_bytes, mask_stride);
        asc_copy_gm2ub_align(map_dst, reinterpret_cast<__gm__ uint8_t*>(map_src), 1, map_bytes, 0, 0,
            false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, map_bytes, (map_bytes + 31u) & ~31u);
        fence<PIPE_MTE2, PIPE_S>(7u);
        asc_sync_data_barrier(DSB_UB);
    }
    __aicore__ uint32_t sentinel_expect_cached(uint32_t i) const {
        return reinterpret_cast<__ubuf__ const uint32_t*>(uintptr_t{kSentinelMetaOffset})[i];
    }
    __aicore__ uint32_t sentinel_mapping_cached(uint32_t i, uint32_t k) const {
        return reinterpret_cast<__ubuf__ const uint32_t*>(static_cast<uintptr_t>(sentinel_meta_map_offset))[
            i * run.shape.num_topk + k];
    }
    // One-shot preload of the entire read-only expect_mask + return_map table
    // into idle Reduce UB tail [reducer.ub.used, kCombineMaxUBBytes) at
    // init_sentinel_state (W_end / routed_tail_ready / tail_wait). Eliminates
    // all hot-path C_ClaimMeta MTE2 transfers and PIPE_MTE2->PIPE_S stalls.
    __aicore__ bool preload_full_sentinel_meta() {
        if (full_sentinel_meta_cached) return true;
        if (((run.flags & kFlagCombineReduceSafeStream) == 0u) || !async_mte || !reducer.ub.ok) return false;
        const uint32_t T = run.shape.num_tokens;
        if (!T) return false;
        const uint32_t mask_bytes = T * static_cast<uint32_t>(sizeof(uint32_t));
        const uint32_t mask_stride = (mask_bytes + 31u) & ~31u;
        const uint32_t map_bytes = T * run.shape.num_topk * static_cast<uint32_t>(sizeof(uint32_t));
        const uint32_t map_stride = (map_bytes + 31u) & ~31u;
        const uint32_t base = (reducer.ub.used + 31u) & ~31u;
        if (uint64_t{base} + mask_stride + map_stride > kCombineMaxUBBytes) return false;
        wait_rows_batch();
        full_expect_offset = base;
        full_map_offset = base + mask_stride;
        auto* mask_src = region_ptr<uint32_t>(run.workspace_base, run.regions.expect_mask);
        auto* map_src = region_ptr<uint32_t>(run.workspace_base, run.regions.return_map);
        auto* mask_dst = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(full_expect_offset));
        auto* map_dst = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(full_map_offset));
        fence<PIPE_S, PIPE_MTE2>(7u);
        asc_copy_gm2ub_align(mask_dst, reinterpret_cast<__gm__ uint8_t*>(mask_src), 1, mask_bytes, 0, 0,
            false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, mask_bytes, mask_stride);
        asc_copy_gm2ub_align(map_dst, reinterpret_cast<__gm__ uint8_t*>(map_src), 1, map_bytes, 0, 0,
            false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, map_bytes, map_stride);
        fence<PIPE_MTE2, PIPE_S>(7u);
        asc_sync_data_barrier(DSB_UB);
        full_sentinel_meta_cached = true;
        return true;
    }
    __aicore__ bool has_full_sentinel_meta() const { return full_sentinel_meta_cached; }
    __aicore__ uint32_t full_sentinel_expect(uint32_t tok) const {
        return reinterpret_cast<__ubuf__ const uint32_t*>(static_cast<uintptr_t>(full_expect_offset))[tok];
    }
    __aicore__ uint32_t full_sentinel_mapping(uint32_t tok, uint32_t k) const {
        return reinterpret_cast<__ubuf__ const uint32_t*>(static_cast<uintptr_t>(full_map_offset))[
            tok * run.shape.num_topk + k];
    }
    __aicore__ bool probe_sentinel_mask(uint64_t pending_mask, uint64_t& ready_mask) const {
        ready_mask = 0u;
        if (!pending_mask) return true;
        if (!async_mte) return false;
        const uint32_t row_bytes = run.shape.hidden * 2u;
        const uint32_t tail_word_off = row_bytes - 4u;
        const uint32_t row_stride = static_cast<uint32_t>(return_row_stride_bytes(run.shape.hidden));
        const uint64_t ret_tail_base = run.workspace_base + run.regions.return_buf.offset +
            return_bank_offset(run.shape, run.epoch) + tail_word_off;
        const bool probe_sh = (run.shape.num_shared_experts != 0u) && !uses_shared_atomic_y();
        const uint64_t sh_tail_base = probe_sh
            ? (run.workspace_base + run.regions.shared_out.offset +
               shared_out_bank_offset(run.shape, run.epoch) + tail_word_off)
            : 0u;
        auto* out = reinterpret_cast<__ubuf__ uint32_t*>(uintptr_t{kSimtReadyResultOffset});
        asc_sync_data_barrier(DSB_UB);
        fence<PIPE_S, PIPE_V>(7u);
        asc_vf_call<vf_probe_sentinel_batch>(cce::dim3(32u),
            sentinel_cache(),
            static_cast<uint32_t>(pending_mask),
            static_cast<uint32_t>(pending_mask >> 32u),
            ret_tail_base, sh_tail_base, row_stride,
            probe_sh ? 1u : 0u, out);
        fence<PIPE_V, PIPE_S>(7u);
        asc_sync_data_barrier(DSB_UB);
        __asm__ __volatile__("" ::: "memory");
        ready_mask = uint64_t{out[0]} | (uint64_t{out[1]} << 32u);
        return true;
    }
    __aicore__ void finish_token_meta() const {
        asc_sync_data_barrier(DSB_UB);
        fence<PIPE_S, PIPE_MTE2>(7u);
    }
    __aicore__ uint32_t expect(uint32_t t) const {
        return DeviceMemOps::load32(region_ptr<uint32_t>(run.workspace_base, run.regions.expect_mask) + t);
    }
    __aicore__ uint32_t mapping(uint32_t t, uint32_t k) const {
        return DeviceMemOps::load32(region_ptr<uint32_t>(run.workspace_base, run.regions.return_map) +
            uint64_t{t} * run.shape.num_topk + k);
    }
    __aicore__ bool uses_sentinel_reduce() const { return sentinel_reduce_eligible(run, workers); }
    __aicore__ bool probe_token_coarse(uint32_t t, const uint32_t* ids, uint32_t count,
                                       uint8_t& probed) const {
        return reducer.probe_token_coarse(t, ids, count, probed);
    }
    __aicore__ uint32_t reduce_sentinel_launch(uint32_t t, const uint32_t* ids, uint32_t count) {
        if (uses_shared_atomic_y() && !wait_output_y_zero_ready()) return kNone;
        return reducer.reduce_sentinel_launch(t, ids, count);
    }
    __aicore__ bool reduce_sentinel_commit(uint32_t t, uint32_t out) {
        return reducer.reduce_sentinel_commit(t, out);
    }
    __aicore__ void reset_inactive_bank(uint32_t reduce_id, uint32_t num_reducers) {
        reducer.reset_inactive_bank(reduce_id, num_reducers);
        if (uses_shared_atomic_y()) {
            DeviceMemOps::barrier_ddr();
            const uint32_t prev = private_atomic_add(p.output_y_zero_done, 1u);
            if (prev + 1u == sentinel_reset_workers(run, workers)) {
                release_signal_scalar(output_y_zero_ready_ptr(run.workspace_base, run.regions), run.epoch);
            }
        }
    }
    __aicore__ void sentinel_backoff() const { DeviceMemOps::backoff(kSentinelQuietBackoffCycles); }
    __aicore__ void sentinel_pre_arrival_backoff() const {
        DeviceMemOps::backoff(kSentinelPreArrivalBackoffCycles);
    }
    __aicore__ void sentinel_startup_backoff() const { DeviceMemOps::backoff(kSentinelStartupBackoffCycles); }
    __aicore__ void prefetch(uint32_t stage, uint32_t t, const uint32_t* ids, uint32_t count) {
        reducer.prefetch(stage, t, ids, count);
    }
    __aicore__ bool reduce(uint32_t t, const uint32_t* ids, uint32_t count) { return reducer.reduce(t, ids, count); }
    __aicore__ void finish_reduce() {
        wait_rows_batch();
        reducer.finish();
    }
};

__aicore__ inline void run(const RunConfig& config, uint32_t id, uint32_t workers,
                           __gm__ CachedPeer* table = nullptr) {
    DeviceIO io(config, id, workers);
    io.initialize(table);
    Engine<DeviceIO> engine(io, id, workers);
    const uint64_t start = DeviceMemOps::now_cycle();
    uint64_t stop_at = 0;
    for (;;) {
        const auto result = engine.step();
        if (result != Progress::pending) return;
        const uint64_t elapsed = DeviceMemOps::now_cycle() - start;
        if (elapsed > kWaitCycles && !stop_at) {
            if (engine.on_wait_timeout() == Progress::complete) return;
            stop_at = elapsed;
        }
        // Bound both observer waits and abort drains. Without global
        // retirement the Host must quarantine the workspace.
        if (stop_at && elapsed - stop_at > kWaitCycles) return;
    }
}

// Reusable Reduce-only helper entry for cross-pool AIV borrowing in 5-pool
// execution: idle Pool W/S/D AIVs join as dedicated Reduce workers
// helper_local_id in [groups(total_combine_workers).send, total_combine_workers)
// without touching Send QP channels.
__aicore__ inline void run_reduce_helper(const RunConfig& config, uint32_t helper_local_id,
                                         uint32_t total_combine_workers) {
    const auto g = groups(total_combine_workers, config.flags);
    if (!g.send || !g.reduce || helper_local_id < g.send || helper_local_id >= total_combine_workers) return;
    run(config, helper_local_id, total_combine_workers, nullptr);
}

__aicore__ inline void launch(const RunConfig& run, uint32_t local_id, uint32_t pool_size,
                             __gm__ CachedPeer* table) {
    combine::run(run, local_id, pool_size, table);
}

__aicore__ inline void launch_reduce_helper(const RunConfig& run, uint32_t helper_local_id,
                                            uint32_t total_combine_workers) {
    combine::run_reduce_helper(run, helper_local_id, total_combine_workers);
}
}  // namespace deep_gemm::megamoe_pooled::combine

namespace deep_gemm::megamoe_pooled {
__aicore__ inline void run_combine_pool(const RunConfig& run, uint32_t local_id, uint32_t pool_size) {
    combine::launch(run, local_id, pool_size, nullptr);
}
__aicore__ inline void run_combine_reduce_helper(const RunConfig& run, uint32_t helper_local_id,
                                                 uint32_t total_combine_workers) {
    combine::launch_reduce_helper(run, helper_local_id, total_combine_workers);
}
}  // namespace deep_gemm::megamoe_pooled
#endif
