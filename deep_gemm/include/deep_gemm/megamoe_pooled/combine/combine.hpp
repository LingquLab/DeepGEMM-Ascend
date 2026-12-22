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
    Queue data2, fullmesh;
    SegmentMte<MteRowOps> mte;
    bool async_mte;
    bool fullmesh_mode = false, dual_qp_mode = false;
    uint32_t fm_peer = kNone, dual_salt = 0u, cross_scalar_seq = 0u, deferred_mte_count = 0u;
    __ubuf__ CachedPeer* peers = nullptr;
    __ubuf__ CachedPeer* peers2 = nullptr;
    uint32_t first_row = 0, row_base_offset = kRowCacheOffset, meta_map_offset = 0;
    Reducer<Out, RMS> reducer;
    uint32_t configuration_error = 0;

    __aicore__ DeviceIO(const RunConfig& r, uint32_t worker, uint32_t size)
        : run(r), id(worker), p(private_layout(r.shape.num_block_slots, size, r.shape.num_ranks)),
          stop(r), peer_channels(r, worker, p),
          mte_ops(r.shape.hidden, r.shape.num_ranks),
          data2(mte_ops.ub.queue2), fullmesh(mte_ops.ub.queue_fm), mte(mte_ops),
          async_mte(size > 1u), reducer(r) {}

    __aicore__ void initialize(__gm__ CachedPeer* table = nullptr) {
        if (!peer_channels.entries) return;
        peer_channels.initialize();
        const uint32_t senders = groups(run.pool_map.pool_size[static_cast<uint32_t>(PoolId::kC)]).send;
        fullmesh_mode = peer_channels.uses_fullmesh();
        dual_qp_mode = peer_channels.uses_dual_qp();
        fm_peer = fullmesh_mode ?
            fullmesh_peer_for_worker(run.shape.rank, id, senders, run.shape.num_ranks) : kNone;
        dual_salt = (id + run.shape.rank) & 3u;
        if (!async_mte || !mte_ops.ub.peers) return;
        auto* cache = reinterpret_cast<__ubuf__ CachedPeer*>(static_cast<uintptr_t>(mte_ops.ub.peers));
        auto* cache2 = mte_ops.ub.peers2 ?
            reinterpret_cast<__ubuf__ CachedPeer*>(static_cast<uintptr_t>(mte_ops.ub.peers2)) : nullptr;
        Queue* q2 = mte_ops.ub.queue2 ? &data2 : nullptr;
        Queue* qfm = mte_ops.ub.queue_fm ? &fullmesh : nullptr;
        if (table) {
            // The registration is immutable, but SQ/CQ state changes every
            // epoch. Overlap live binds with the peer table DMA transfer.
            const PeerTable layout = peer_table(run);
            if (layout.senders) {
                const auto* bptr = layout.bindings(table) + id;
                const PeerBinding binding{
                    DeviceMemOps::load32(&bptr->data),
                    DeviceMemOps::load32(&bptr->data2),
                    DeviceMemOps::load32(&bptr->fullmesh),
                    DeviceMemOps::load32(&bptr->flags),
                };
                if (layout.valid(binding, run.shape.rank)) {
                    if (data.load_peers_multi(peer_channels, cache, table + layout.offset(id),
                                              layout.row_bytes(), binding, q2, qfm)) {
                        peers = cache;
                        peers2 = (binding.data2 != kNone && cache2) ? cache2 : nullptr;
                        dual_qp_mode = (peers2 != nullptr && data2.sq != nullptr);
                        fullmesh_mode = (binding.flags & kPeerFlagFullmesh) != 0u;
                    } else {
                        configuration_error = TileXR::TILEXR_UDMA_STATUS_INVALID;
                    }
                    return;
                }
            }
        }
        if (data.build_peers_multi(run, peer_channels, cache, cache2, q2, qfm, id)) {
            peers = cache;
            peers2 = (cache2 && data2.sq) ? cache2 : nullptr;
            dual_qp_mode = (peers2 != nullptr && data2.sq != nullptr);
        } else {
            configuration_error = TileXR::TILEXR_UDMA_STATUS_INVALID;
        }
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
        if (fullmesh_mode && mte_ops.ub.full_rows) {
            for (uint32_t i = 0; i < count; ++i) {
                if (!items[i].full_valid) continue;
                if (!copied) {
                    fence<PIPE_S, PIPE_MTE2>(7u);
                    copied = true;
                }
                const uint32_t bytes = items[i].full_valid * sizeof(RowDesc);
                auto* src = row_desc_ptr(run.workspace_base, run.regions, items[i].slot, 0u);
                auto* dst = reinterpret_cast<__ubuf__ uint8_t*>(
                    static_cast<uintptr_t>(mte_ops.ub.full_rows + items[i].full_ub_offset));
                asc_copy_gm2ub_align(dst, reinterpret_cast<__gm__ uint8_t*>(src), 1, bytes, 0, 0,
                    false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, bytes, (bytes + 31u) & ~31u);
            }
        } else {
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
    __aicore__ bool select_full_rows(uint32_t, uint32_t, uint32_t full_ub_offset) {
        if (!async_mte || !mte_ops.ub.full_rows) return false;
        row_base_offset = mte_ops.ub.full_rows + full_ub_offset;
        first_row = 0u;
        return true;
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
    __aicore__ uint32_t poll_data() {
        uint32_t polls = poll_completions(data);
        if (data2.sq) polls += poll_completions(data2);
        if (fullmesh.sq) polls += poll_completions(fullmesh);
        return polls;
    }
    __aicore__ uint32_t poll_data_tail() {
        uint32_t polls = poll_completions(data, 32u);
        if (data2.sq) polls += poll_completions(data2, 32u);
        if (fullmesh.sq) polls += poll_completions(fullmesh, 32u);
        return polls;
    }
    __aicore__ uint32_t staged_data() const { return data.staged + data2.staged + fullmesh.staged; }
    __aicore__ bool uses_urma_first() const { return peers != nullptr; }
    __aicore__ bool uses_fullmesh() const { return fullmesh_mode; }
    __aicore__ bool supports_simt_batch() const {
        return async_mte && peers && mte_ops.ub.simt != 0u &&
               (!fullmesh_mode || mte_ops.ub.full_rows != 0u) &&
               (data.sq != nullptr || (fullmesh_mode && fm_peer != kNone && fullmesh.sq != nullptr));
    }
    __aicore__ bool mte_idle() const { return mte.idle() && !deferred_mte_count; }
    __aicore__ bool is_mte_peer(uint32_t peer) const {
        return peer == run.shape.rank || (peers && is_mte(peers[peer].backend));
    }
    __aicore__ void flush_ready() {
        data.flush();
        if (fullmesh.sq) fullmesh.flush();
    }
    __aicore__ uint32_t service() {
        data.flush();
        if (data2.sq) data2.flush();
        if (fullmesh.sq) fullmesh.flush();
        control.flush();
        const uint32_t polls = poll_data();
        return polls + poll_completions(control);
    }
    __aicore__ uint32_t transport_error() const {
        if (configuration_error) return configuration_error;
        if (data.error) return data.error;
        if (data2.error) return data2.error;
        if (fullmesh.error) return fullmesh.error;
        return control.error;
    }
    __aicore__ bool completed(const CompletionGoal& goal) const {
        return data.retired >= goal.data && data2.retired >= goal.data2 && fullmesh.retired >= goal.fullmesh;
    }
    __aicore__ bool drained() const {
        return mte_idle() && data.drained() && data2.drained() && fullmesh.drained() && control.drained();
    }
    __aicore__ __ubuf__ SimtMteJob* deferred_mte_jobs() const {
        return reinterpret_cast<__ubuf__ SimtMteJob*>(
            static_cast<uintptr_t>(mte_ops.ub.deferred_mte));
    }
    __aicore__ void drain_mte(DrainReason why) {
        if (deferred_mte_count) {
            const uint32_t count = deferred_mte_count;
            deferred_mte_count = 0u;
            if (why != DrainReason::abort) {
                const uint32_t bytes = run.shape.hidden * 2u;
                auto* jobs = deferred_mte_jobs();
                for (uint32_t i = 0u; i < count; ++i) {
                    mte.submit(jobs[i].src, jobs[i].dst, bytes);
                }
            }
        }
        mte.drain();
    }
    __aicore__ void flush_data(uint32_t threshold) {
        if (data.staged >= threshold) data.flush();
        if (data2.sq && data2.staged >= threshold) data2.flush();
        if (fullmesh.sq && fullmesh.staged >= threshold) fullmesh.flush();
    }
    __aicore__ void send_mte(uint64_t source, uint64_t destination, uint32_t bytes) {
        if (async_mte) mte.submit(source, destination, bytes);
        else mte_copy(source, destination, bytes);
    }

    __aicore__ __gm__ const CommChannelDesc* channel(uint32_t peer, bool abort) const {
        return peer_channels.get(peer, abort);
    }
    __aicore__ bool write(__gm__ const CommChannelDesc* c, uint64_t source,
                          uint64_t offset, uint32_t bytes, bool control_word, bool abort,
                          CompletionGoal& goal, bool use_fullmesh = false) {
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
            goal = {};
            return true;
        }
        if (!registered_source(*c, source, bytes)) {
            configuration_error = TileXR::TILEXR_UDMA_STATUS_INVALID; return false;
        }
        goal = {};
        if (abort) return control.write(*c, source, destination, bytes, goal.data);
        if (use_fullmesh) return fullmesh.write(*c, source, destination, bytes, goal.fullmesh);
        return data.write(*c, source, destination, bytes, goal.data);
    }
    __aicore__ bool send(uint32_t s, uint32_t m, const RowDesc& row, bool shared, CompletionGoal& goal) {
        goal = {};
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
            return true;
        }
        if (!peers) {
            const bool use_fm = fullmesh_mode && row.src_rank == fm_peer;
            return write(channel(row.src_rank, false), source, offset, bytes, false, false, goal, use_fm);
        }
        // Initialization validated the complete Z and Return spans. Keep both
        // per-row bounds checks even when registration lookup is cached.
        if (!contains(run.regions.z.bytes, z_offset, bytes) ||
            !contains(run.regions.return_buf.bytes, offset, bytes)) {
            configuration_error = TileXR::TILEXR_UDMA_STATUS_INVALID; return false;
        }
        const auto* peer = peers + row.src_rank;
        const uint64_t destination = peer->return_base + offset;
        if (is_mte(peer->backend)) {
            send_mte(source, destination, bytes);
            return true;
        }
        if (fullmesh_mode && row.src_rank == fm_peer) {
            return fullmesh.write_cached(peer, source, destination, bytes, goal.fullmesh);
        }
        if (dual_qp_mode && peers2 && data2.sq) {
            const uint32_t seq = cross_scalar_seq++;
            if (dual_qp_is_two(seq, dual_salt)) {
                return data2.write_cached(peers2 + row.src_rank, source, destination, bytes, goal.data2);
            }
        }
        return data.write_cached(peer, source, destination, bytes, goal.data);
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
    __aicore__ __ubuf__ uint8_t* simt_wqe_two_out() const {
        return reinterpret_cast<__ubuf__ uint8_t*>(
            static_cast<uintptr_t>(mte_ops.ub.simt + kSimtWqeOutOffset + kSimtWqeTwoRelOffset));
    }
    __aicore__ __ubuf__ uint8_t* simt_wqe_fm_out() const {
        return reinterpret_cast<__ubuf__ uint8_t*>(
            static_cast<uintptr_t>(mte_ops.ub.simt + kSimtWqeFmOutOffset));
    }

    __aicore__ bool run_simt_prepare_batch(const PreparedBlock* batch, uint32_t count,
                                           uint32_t& six_count, uint32_t& two_count,
                                           uint32_t& fm_count, uint32_t& mte_count,
                                           CompletionGoal* block_goals,
                                           uint64_t& vf_start, uint64_t& vf_end,
                                           bool defer_mte, bool& did_defer) {
        did_defer = false;
        if (!async_mte || !peers || !mte_ops.ub.simt || !count || count > kRowBatchBlocks)
            return false;
        if (fullmesh_mode && !mte_ops.ub.full_rows) return false;
        const bool use_dual = dual_qp_mode && peers2 && data2.sq;
        const bool use_fm = fullmesh_mode && fm_peer != kNone;
        if (!data.sq && !use_fm) return false;
        if (data.error || data2.error || fullmesh.error) return false;
        uint32_t total_rows = 0u, full_rows = 0u;
        bool uniform16 = true, uniform128 = true;
        for (uint32_t k = 0; k < count; ++k) {
            const uint32_t n = batch[k].end - batch[k].begin;
            if (n != 16u) uniform16 = false;
            total_rows += n;
            if (fullmesh_mode) {
                if (batch[k].full_valid != kBlockM) uniform128 = false;
                full_rows += batch[k].full_valid;
            }
        }
        if (!total_rows || total_rows > kSimtMaxRows) return false;
        if (data.staged) data.flush();
        if (use_dual && data2.staged) data2.flush();
        if (use_fm && fullmesh.staged) fullmesh.flush();
        // Single-batch single-doorbell: each active plane consumes at most 1 CQE.
        if (data.sq && !data.can_reserve_batch(total_rows, 1u)) return false;
        if (use_dual && !data2.can_reserve_batch(48u, 1u)) return false;
        if (use_fm && (!fullmesh.sq || !fullmesh.can_reserve_batch(kSimtMaxRows, 1u)))
            return false;

        const uint32_t max_mte = fullmesh_mode ? (use_fm ? total_rows : kSimtMaxRows) : total_rows;
        did_defer = defer_mte && mte_ops.ub.deferred_mte &&
                    (deferred_mte_count + max_mte <= kMaxDeferredMteJobs);
        auto* mte_dst = did_defer ? (deferred_mte_jobs() + deferred_mte_count) : simt_mte_jobs();

        auto* hdr = simt_header();
        hdr->z_base = run.workspace_base + run.regions.z.offset;
        hdr->z_bytes = run.regions.z.bytes;
        hdr->self_return_base = run.workspace_base + run.regions.return_buf.offset;
        hdr->return_bytes = run.regions.return_buf.bytes;
        hdr->shared_out_base = run.workspace_base + run.regions.shared_out.offset;
        hdr->shared_out_bytes = run.regions.shared_out.bytes;
        hdr->max_return_id = uint64_t{run.shape.num_topk} * run.shape.num_max_tokens_per_rank;
        hdr->row_bytes = run.shape.hidden * 2u;
        hdr->num_ranks = run.shape.num_ranks;
        hdr->self_rank = run.shape.rank;
        hdr->max_tokens = run.shape.num_max_tokens_per_rank;
        hdr->num_tokens = run.shape.num_tokens;
        hdr->num_topk = run.shape.num_topk;
        hdr->block_count = count;
        hdr->total_rows = total_rows;
        hdr->start_head = data.head;
        hdr->uniform16 = uniform16 ? 1u : 0u;
        hdr->start_head_two = use_dual ? data2.head : 0u;
        hdr->start_head_fm = use_fm ? fullmesh.head : 0u;
        hdr->dual_qp = use_dual ? 1u : 0u;
        const uint32_t salt = dual_salt;
        hdr->dual_salt = salt;
        hdr->fullmesh_mode = fullmesh_mode ? 1u : 0u;
        hdr->local_target = use_fm ? fm_peer : run.shape.rank;
        hdr->full_rows = full_rows;
        hdr->uniform128 = (fullmesh_mode && uniform128) ? 1u : 0u;
        uint32_t prefix = 0u, full_prefix = 0u;
        hdr->row_prefix[0] = 0u;
        hdr->full_prefix[0] = 0u;
        for (uint32_t k = 0; k < count; ++k) {
            hdr->slot[k] = batch[k].slot;
            hdr->begin[k] = batch[k].begin;
            hdr->kind[k] = batch[k].kind;
            hdr->ub_offset[k] = batch[k].ub_offset;
            prefix += batch[k].end - batch[k].begin;
            hdr->row_prefix[k + 1u] = prefix;
            hdr->full_valid[k] = batch[k].full_valid;
            hdr->full_ub_offset[k] = batch[k].full_ub_offset;
            full_prefix += batch[k].full_valid;
            hdr->full_prefix[k + 1u] = full_prefix;
        }
        asc_sync_data_barrier(DSB_UB);
        fence<PIPE_S, PIPE_V>(7u);
#ifdef DEEP_GEMM_COMBINE_D7
        vf_start = DeviceMemOps::now_cycle();
#else
        vf_start = 0u;
#endif
        asc_vf_call<simt_build_send_batch_vf>(cce::dim3(kSimtThreads),
            hdr,
            reinterpret_cast<__ubuf__ const uint8_t*>(uintptr_t{kRowCacheOffset}),
            reinterpret_cast<__ubuf__ const uint8_t*>(static_cast<uintptr_t>(mte_ops.ub.full_rows)),
            peers, peers2 ? peers2 : peers,
            simt_scratch(), mte_dst, simt_wqe_out(), simt_wqe_fm_out());
        fence<PIPE_V, PIPE_MTE3>(6u);
        fence<PIPE_V, PIPE_S>(7u);
        asc_sync_data_barrier(DSB_UB);
        __asm__ __volatile__("" ::: "memory");
#ifdef DEEP_GEMM_COMBINE_D7
        vf_end = DeviceMemOps::now_cycle();
#else
        vf_end = 0u;
#endif
        if (hdr->bad_flag) {
            did_defer = false;
            return false;
        }
        if (use_dual) dual_salt = (salt + 1u) & 3u;
        six_count = hdr->six_count;
        two_count = hdr->two_count;
        fm_count = hdr->fm_count;
        mte_count = hdr->mte_count;
        if (did_defer) deferred_mte_count += mte_count;
        const uint64_t base_six = data.issued;
        const uint64_t base_two = data2.issued;
        const uint64_t base_fm = fullmesh.issued;
        for (uint32_t k = 0; k < count; ++k) {
            const uint32_t e_six = hdr->block_six_end[k];
            const uint32_t e_two = hdr->block_two_end[k];
            const uint32_t e_fm = hdr->block_fm_end[k];
            block_goals[k] = {
                e_six ? (base_six + e_six) : 0u,
                e_two ? (base_two + e_two) : 0u,
                e_fm ? (base_fm + e_fm) : 0u,
            };
        }
        return true;
    }

    // Issue UB->GM WQE copies for all active planes (6-port, 2-port, FullMesh)
    // back-to-back, synchronize once with a single PIPE_MTE3->PIPE_S + DSB_DDR
    // barrier, then ring all doorbells in one burst (1 doorbell per plane).
    __aicore__ void flush_simt_urma(uint32_t six_count, uint32_t two_count, uint32_t fm_count,
                                    uint64_t vf_start, uint64_t vf_end) {
        if (!six_count && !two_count && !fm_count) return;
#ifdef DEEP_GEMM_COMBINE_D7
        if (six_count) {
            data.trace.first_built = vf_start;
            data.trace.last_built = vf_end;
        }
        const auto copy_begin = DeviceMemOps::now_cycle();
#else
        (void)vf_start; (void)vf_end;
        const uint64_t copy_begin = 0u;
#endif
        if (six_count) data.stage_external_copy(simt_wqe_out(), six_count);
        if (two_count) data2.stage_external_copy(simt_wqe_two_out(), two_count);
        if (fm_count) fullmesh.stage_external_copy(simt_wqe_fm_out(), fm_count);
        fence<PIPE_MTE3, PIPE_S>(6u);
#ifdef DEEP_GEMM_COMBINE_D7
        const auto copy_done = DeviceMemOps::now_cycle();
#else
        const uint64_t copy_done = 0u;
#endif
        asc_sync_data_barrier(DSB_DDR);
        if (six_count) data.commit_external_doorbell(six_count, copy_begin, copy_done);
        if (two_count) data2.commit_external_doorbell(two_count, copy_begin, copy_done);
        if (fm_count) fullmesh.commit_external_doorbell(fm_count, copy_begin, copy_done);
    }

    __aicore__ void submit_simt_mte(uint32_t mte_count) {
        const uint32_t bytes = run.shape.hidden * 2u;
        auto* jobs = simt_mte_jobs();
        for (uint32_t i = 0u; i < mte_count; ++i) {
            mte.submit(jobs[i].src, jobs[i].dst, bytes);
        }
    }

    __aicore__ bool send_prepared_batch(const PreparedBlock* batch, uint32_t count,
                                        CompletionGoal* block_goals, bool defer_mte = false) {
        uint32_t six_count = 0u, two_count = 0u, fm_count = 0u, mte_count = 0u;
        uint64_t vf_start = 0u, vf_end = 0u;
        bool did_defer = false;
        if (!run_simt_prepare_batch(batch, count, six_count, two_count, fm_count, mte_count,
                                    block_goals, vf_start, vf_end, defer_mte, did_defer))
            return false;
        if (six_count || two_count || fm_count)
            flush_simt_urma(six_count, two_count, fm_count, vf_start, vf_end);
        if (mte_count && !did_defer) submit_simt_mte(mte_count);
        return true;
    }
    __aicore__ bool notify(uint32_t peer, bool abort) {
        if (peer == run.shape.rank) {
            store(abort ? run.regions.peer_abort : run.regions.c_return_ctrl, run.shape.rank, run.epoch);
            return true;
        }
        CompletionGoal goal{};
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
                if (fullmesh_mode && peer == fm_peer) {
                    return fullmesh.write_cached(entry, source, dst, 4u, goal.fullmesh, peer);
                }
                return data.write_cached(entry, source, dst, 4u, goal.data, peer);
            }
        }
        const bool use_fm = !abort && fullmesh_mode && peer == fm_peer;
        return write(channel(peer, abort), source, offset, 4, true, abort, goal, use_fm);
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
