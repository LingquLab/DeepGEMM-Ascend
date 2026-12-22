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
template <typename Out, bool RMS>
struct DeviceIO {
    const RunConfig& run;
    uint32_t id;
    PrivateLayout p;
    StopSignals<DeviceMemOps> stop;
    PeerChannels<DeviceMemOps> peer_channels;
    Queue data{0u}, control{kQueueBytes};
    MteRowOps mte_ops;
    SegmentMte<MteRowOps> mte;
    bool async_mte;
    __ubuf__ CachedPeer* peers = nullptr;
    uint32_t first_row = 0, row_base_offset = kRowCacheOffset, meta_map_offset = 0;
    Reducer<Out, RMS> reducer;
    uint32_t configuration_error = 0;

    __aicore__ DeviceIO(const RunConfig& r, uint32_t worker, uint32_t size)
        : run(r), id(worker), p(private_layout(r.shape.num_block_slots, size, r.shape.num_ranks)),
          stop(r), peer_channels(r, worker, p),
          mte_ops(r.shape.hidden, r.shape.num_ranks), mte(mte_ops),
          async_mte(size > 1u), reducer(r) {}

    __aicore__ void initialize(__gm__ CachedPeer* table = nullptr) {
        if (!peer_channels.entries) return;
        peer_channels.initialize();
        if (!async_mte || !mte_ops.ub.peers) return;
        auto* cache = reinterpret_cast<__ubuf__ CachedPeer*>(static_cast<uintptr_t>(mte_ops.ub.peers));
        if (table) {
            // The registration is immutable, but SQ/CQ state changes every
            // epoch. Overlap the single live bind with the row transfer.
            const PeerTable layout{groups(run.pool_map.pool_size[static_cast<uint32_t>(PoolId::kC)]).send,
                                   run.shape.num_ranks};
            const auto word = DeviceMemOps::load32(layout.bindings(table) + id);
            if (layout.valid(word, run.shape.rank)) {
                if (data.load_peers(peer_channels, cache, table + layout.offset(id), layout.row_bytes(), word))
                    peers = cache;
                else configuration_error = TileXR::TILEXR_UDMA_STATUS_INVALID;
                return;
            }
        }
        if (data.build_peers(run, peer_channels, cache)) peers = cache;
        else configuration_error = TileXR::TILEXR_UDMA_STATUS_INVALID;
    }

    __aicore__ uint32_t load_relaxed(const RegionEntry& region, uint64_t index = 0) const {
        return DeviceMemOps::load32(signal_ptr(run.workspace_base, region, index));
    }
    __aicore__ void acquire_barrier() const { DeviceMemOps::barrier_ddr(); }
    __aicore__ uint32_t load(const RegionEntry& region, uint64_t index = 0) const {
        const uint32_t value = load_relaxed(region, index);
        acquire_barrier();
        return value;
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
    __aicore__ uint32_t nblocks() const { return load(run.regions.nblocks); }
    __aicore__ bool stopped(StopSite = StopSite::step) const { return stop.full(); }
    __aicore__ bool local_stopped(bool = false) const {
        return stop.local_only();
    }
    __aicore__ void begin_slot() {}
    __aicore__ void end_slot() {}
    __aicore__ void observed_ready(uint32_t) {}
#ifdef DEEP_GEMM_COMBINE_D7
    __aicore__ void mark_all_data_done() {
        if (data.trace.out) DeviceMemOps::store64(&data.trace.out->all_data_done, DeviceMemOps::now_cycle());
    }
#endif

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
    __aicore__ void prepare_rows(uint32_t s, uint32_t begin, uint32_t end) {
        if (!async_mte) return;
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
        bool copied = false;
        for (uint32_t i = 0; i < count; ++i) {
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
            fence<PIPE_MTE2, PIPE_S>(7u);
            asc_sync_data_barrier(DSB_UB);
        }
    }
    __aicore__ void select_rows(uint32_t, uint32_t begin, uint32_t, uint32_t ub_offset) {
        row_base_offset = kRowCacheOffset + ub_offset;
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
    __aicore__ uint32_t poll_data() { return poll_completions(data); }
    __aicore__ uint32_t poll_data_tail() { return poll_completions(data, 32u); }
    __aicore__ uint32_t staged_data() const { return data.staged; }
    __aicore__ bool uses_urma_first() const { return peers != nullptr; }
    __aicore__ bool is_mte_peer(uint32_t peer) const {
        return peer == run.shape.rank || (peers && is_mte(peers[peer].backend));
    }
    __aicore__ void flush_ready() { data.flush(); }
    __aicore__ uint32_t service() {
        data.flush();
        control.flush();
        const uint32_t polls = poll_data();
        return polls + poll_completions(control);
    }
    __aicore__ uint32_t transport_error() const {
        return configuration_error ? configuration_error : (data.error ? data.error : control.error);
    }
    __aicore__ bool completed(uint64_t goal) const { return data.retired >= goal; }
    __aicore__ bool drained() const { return mte.idle() && data.drained() && control.drained(); }
    __aicore__ void drain_mte(DrainReason) { mte.drain(); }
    __aicore__ void flush_data(uint32_t threshold) {
        if (data.staged >= threshold) data.flush();
    }
    __aicore__ void send_mte(uint64_t source, uint64_t destination, uint32_t bytes) {
        if (async_mte) mte.submit(source, destination, bytes);
        else mte_copy(source, destination, bytes);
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
            if (control_word) mte_copy(source, destination, 32u);
            else send_mte(source, destination, bytes);
            goal = 0;
            return true;
        }
        if (!registered_source(*c, source, bytes)) {
            configuration_error = TileXR::TILEXR_UDMA_STATUS_INVALID; return false;
        }
        return abort ? control.write(*c, source, destination, bytes, goal) :
                       data.write(*c, source, destination, bytes, goal);
    }
    __aicore__ bool send(uint32_t s, uint32_t m, const RowDesc& row, bool shared, uint64_t& goal) {
        const uint64_t z_offset = z_tile_byte_offset(s, m, 0, run.shape.hidden);
        const uint64_t source = run.workspace_base + run.regions.z.offset + z_offset;
        const uint32_t bytes = run.shape.hidden * 2u;
        const uint64_t offset = uint64_t{shared ? row.token : row.return_id} * bytes;
        if (shared || row.src_rank == run.shape.rank) {
            const auto& region = shared ? run.regions.shared_out : run.regions.return_buf;
            if (!contains(region.bytes, offset, bytes)) {
                configuration_error = TileXR::TILEXR_UDMA_STATUS_INVALID; return false;
            }
            send_mte(source, run.workspace_base + region.offset + offset, bytes);
            goal = 0;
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
        if (!is_mte(peer->backend)) return data.write_cached(peer, source, destination, bytes, goal);
        send_mte(source, destination, bytes);
        goal = 0;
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
                if (is_mte(entry->backend)) {
                    mte_copy(source, dst, 32u);
                    return true;
                }
                return data.write_cached(entry, source, dst, 4u, goal, peer);
            }
        }
        return write(channel(peer, abort), source, offset, 4, true, abort, goal);
    }
    __aicore__ __ubuf__ TokenPlan* plan_cache() const {
        return reinterpret_cast<__ubuf__ TokenPlan*>(uintptr_t{kPlanCacheOffset});
    }
    __aicore__ void fence_plans() const { asc_sync_data_barrier(DSB_UB); }
    __aicore__ void prepare_token_meta(uint32_t begin, uint32_t count) {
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
    __aicore__ void prefetch(uint32_t stage, uint32_t t, const uint32_t* ids, uint32_t count) {
        reducer.prefetch(stage, t, ids, count);
    }
    __aicore__ bool reduce(uint32_t t, const uint32_t* ids, uint32_t count) { return reducer.reduce(t, ids, count); }
    __aicore__ void finish_reduce() { reducer.finish(); }
};

template <typename Out, bool RMS>
__aicore__ inline void run(const RunConfig& config, uint32_t id, uint32_t workers,
                          __gm__ CachedPeer* table = nullptr) {
    DeviceIO<Out, RMS> io(config, id, workers);
    io.initialize(table);
    Engine<DeviceIO<Out, RMS>> engine(io, id, workers);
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

__aicore__ inline void launch(const RunConfig& run, uint32_t local_id, uint32_t pool_size,
                             __gm__ CachedPeer* table) {
    if (run.output_is_fp32) {
        if (run.enable_rms_norm) combine::run<float, true>(run, local_id, pool_size, table);
        else combine::run<float, false>(run, local_id, pool_size, table);
    } else {
        if (run.enable_rms_norm) combine::run<bfloat16_t, true>(run, local_id, pool_size, table);
        else combine::run<bfloat16_t, false>(run, local_id, pool_size, table);
    }
}
}  // namespace deep_gemm::megamoe_pooled::combine

namespace deep_gemm::megamoe_pooled {
__aicore__ inline void run_combine_pool(const RunConfig& run, uint32_t local_id, uint32_t pool_size) {
    combine::launch(run, local_id, pool_size, nullptr);
}
}  // namespace deep_gemm::megamoe_pooled
#endif
