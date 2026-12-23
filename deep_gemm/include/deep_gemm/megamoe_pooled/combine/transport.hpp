#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// One physical TileXR SQ/CQ manager per Send AIV; S0 has a separate abort QP.
// WQEs are assembled in UB and published by MTE3 before the device doorbell.
#include <deep_gemm/ascend.hpp>
#include <deep_gemm/comm/tilexr_channel.hpp>
#include <deep_gemm/megamoe_pooled/combine/config.hpp>
#include <deep_gemm/megamoe_pooled/combine/mte.hpp>
#include <tilexr/comm/udma/device/api.h>
#ifdef __CCE__
#include <simt_api/asc_simt.h>
#endif
#ifdef DEEP_GEMM_COMBINE_D7
#include <deep_gemm/megamoe_pooled/combine/timeline.hpp>
#endif

namespace deep_gemm::megamoe_pooled::combine {
template <pipe_t From, pipe_t To>
__aicore__ inline void fence(uint32_t id = 0u) {
    const PipeEvent<From, To> event{id};
    notify<From, To>(event);
    wait<From, To>(event);
}

__aicore__ inline bool is_mte(uint32_t backend) {
    return backend == static_cast<uint32_t>(CommBackend::kMte) ||
           backend == static_cast<uint32_t>(CommBackend::kLocalCopy);
}

struct Queue {
    static constexpr uint32_t kBatch = kWqeBatch, kWqeBytes = 64;
    // Fence both endpoints of a Ready burst (matches ep64_dispatch/combine_tilexr.hpp
    // and megamoe_pooled/dispatch/transport.hpp): WQE 0 waits for all prior data WQEs
    // and prevents later Ready WQEs from bypassing it; middle Ready WQEs issue with
    // flag=0 in parallel; the final Ready WQE fences the tail and generates one CQE.
    static constexpr uint32_t kOrderedFlags =
        TileXR::TILEXR_UDMA_SQE_FLAG_STRONG_ORDER | 0x04u | 0x08u;
    static constexpr uint32_t kOrderedCompletionFlags =
        kOrderedFlags | TileXR::TILEXR_UDMA_SQE_FLAG_COMPLETION;
    static_assert(kBatch * kWqeBytes == kQueueBytes);
    static_assert(offsetof(TileXR::UDMASqeCtx, rmtAddrLOrTokenId) == 40 &&
                  offsetof(TileXR::UDMASgeCtx, tokenId) == 4 && offsetof(TileXR::UDMASgeCtx, va) == 8);
    static_assert(sizeof(TileXR::UDMASqeCtx) == sizeof(CachedPeer::header));
    static_assert(sizeof(TileXR::UDMASqeCtx) + sizeof(TileXR::UDMASgeCtx) == kWqeBytes);
    __gm__ TileXR::UDMAInfo* info = nullptr;
    __gm__ TileXR::UDMAWQCtx* sq = nullptr;
    __gm__ TileXR::UDMACQCtx* cq = nullptr;
    __ubuf__ uint8_t* scratch;
    uint32_t head = 0, committed = 0, tail = 0, cq_tail = 0, posted_cq = 0, staged = 0;
    uint32_t error = 0, qp = 0, domain = 0, device = 0, physical_sq = 0, physical_cq = 0;
    uint64_t issued = 0, retired = 0;
#ifdef DEEP_GEMM_COMBINE_D7
    QueueTrace trace;
#endif

    __aicore__ explicit Queue(uint32_t ub_offset)
        : scratch(reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(ub_offset))) {}

    __aicore__ bool bind(__gm__ const CommChannelDesc& desc) {
        auto* channel = reinterpret_cast<__gm__ tilexr::TileXRChannel*>(desc.channel_handle);
        if (!channel || channel->peer != desc.peer_rank) {
            error = TileXR::TILEXR_UDMA_STATUS_INVALID; return false;
        }
        if (sq) {
            if (!valid_queue_pair(sq, cq, desc.queue_depth) ||
                channel->info != reinterpret_cast<uint64_t>(info) || channel->qp != qp ||
                domain != desc.domain_id || device != desc.device_id ||
                physical_sq != desc.physical_sq_id || physical_cq != desc.physical_cq_id)
                error = TileXR::TILEXR_UDMA_STATUS_INVALID;
            return !error;
        }
        info = reinterpret_cast<__gm__ TileXR::UDMAInfo*>(channel->info);
        qp = channel->qp;
        if (!valid_udma_info(info, qp, TileXR::TILEXR_UDMA_DEVICE_MAX_QP_COUNT)) {
            error = TileXR::TILEXR_UDMA_STATUS_INVALID; return false;
        }
        sq = TileXR::UDMAGetWQCtx(info, desc.peer_rank, qp);
        cq = TileXR::UDMAGetSCQCtx(info, desc.peer_rank, qp);
        if (!valid_queue_pair(sq, cq, desc.queue_depth) ||
            !sq->bufAddr || !sq->headAddr || !sq->tailAddr || !sq->dbAddr || !sq->wqeCntAddr ||
            sq->depth != TileXR::TILEXR_UDMA_SQ_BB_COUNT ||
            sq->baseBkShift != 6u || !cq->bufAddr || !cq->tailAddr || !cq->dbAddr ||
            cq->depth != TileXR::TILEXR_UDMA_CQ_DEPTH || cq->baseBkShift >= 32u ||
            (1u << cq->baseBkShift) < sizeof(TileXR::UDMACqeCtx)) {
            error = TileXR::TILEXR_UDMA_STATUS_INVALID; return false;
        }
        TileXR::UDMADeviceQueueState mem;
        head = committed = mem.Load(sq->headAddr);
        tail = mem.Load(sq->tailAddr);
        cq_tail = posted_cq = mem.Load(cq->tailAddr);
        if (head != tail) { error = TileXR::TILEXR_UDMA_STATUS_INVALID; return false; }
        domain = desc.domain_id; device = desc.device_id;
        physical_sq = desc.physical_sq_id; physical_cq = desc.physical_cq_id;
        return true;
    }

    __aicore__ void flush() {
        if (!staged || error) return;
        auto* last = reinterpret_cast<__ubuf__ TileXR::UDMASqeCtx*>(scratch + (staged - 1u) * kWqeBytes);
        last->flag = TileXR::TILEXR_UDMA_SQE_FLAG_ORDERED_COMPLETION;
        asc_sync_data_barrier(DSB_UB);
        fence<PIPE_S, PIPE_MTE3>(6u);
        const uint32_t start = committed % sq->depth;
        const uint32_t first = staged < sq->depth - start ? staged : sq->depth - start;
#ifdef DEEP_GEMM_COMBINE_D7
        const auto copy_begin = DeviceMemOps::now_cycle();
#endif
        asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(sq->bufAddr + uint64_t{start} * kWqeBytes),
            scratch, 1, first * kWqeBytes, static_cast<asc_store_l2_cache_mode>(12),
            first * kWqeBytes, first * kWqeBytes);
        if (first != staged) {
            const uint32_t bytes = (staged - first) * kWqeBytes;
            asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(sq->bufAddr), scratch + first * kWqeBytes,
                1, bytes, static_cast<asc_store_l2_cache_mode>(12), bytes, bytes);
        }
        fence<PIPE_MTE3, PIPE_S>(6u);
#ifdef DEEP_GEMM_COMBINE_D7
        const auto copy_done = DeviceMemOps::now_cycle();
#endif
        asc_sync_data_barrier(DSB_DDR);
        TileXR::UDMADeviceQueueState mem;
        mem.Store(sq->headAddr, head);
        mem.Store(sq->wqeCntAddr, ++posted_cq);
#ifdef DEEP_GEMM_COMBINE_D7
        const auto db_begin = DeviceMemOps::now_cycle();
#endif
        TileXR::UDMARingDoorbell(head, sq);
#ifdef DEEP_GEMM_COMBINE_D7
        trace.publish(staged, copy_begin, copy_done, db_begin, DeviceMemOps::now_cycle());
#endif
        committed = head;
        staged = 0;
    }

    __aicore__ bool can_reserve_batch(uint32_t wqes, uint32_t batches) const {
        return sq && !error &&
               (head - tail + wqes) < TileXR::TILEXR_UDMA_SQ_BB_COUNT &&
               (posted_cq - cq_tail + batches) < TileXR::TILEXR_UDMA_CQ_DEPTH;
    }

    // Publish an externally built UB WQE slice (from SIMT VF) directly to GM SQ.
    // Caller must ensure staged == 0 and head == committed before calling.
    // When pre_flagged is true, the VF already set ORDERED_COMPLETION and
    // PIPE_V -> PIPE_MTE3 ordering was established, avoiding a PIPE_S stall.
    __aicore__ void flush_external(__ubuf__ uint8_t* buf, uint32_t rows, bool pre_flagged = false) {
        if (!rows || error) return;
        if (!pre_flagged) {
            auto* last = reinterpret_cast<__ubuf__ TileXR::UDMASqeCtx*>(buf + (rows - 1u) * kWqeBytes);
            last->flag = TileXR::TILEXR_UDMA_SQE_FLAG_ORDERED_COMPLETION;
            asc_sync_data_barrier(DSB_UB);
            fence<PIPE_S, PIPE_MTE3>(6u);
        }
        const uint32_t start = committed % sq->depth;
        const uint32_t first = rows < sq->depth - start ? rows : sq->depth - start;
#ifdef DEEP_GEMM_COMBINE_D7
        const auto copy_begin = DeviceMemOps::now_cycle();
#endif
        asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(sq->bufAddr + uint64_t{start} * kWqeBytes),
            buf, 1, first * kWqeBytes, static_cast<asc_store_l2_cache_mode>(12),
            first * kWqeBytes, first * kWqeBytes);
        if (first != rows) {
            const uint32_t bytes = (rows - first) * kWqeBytes;
            asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(sq->bufAddr), buf + first * kWqeBytes,
                1, bytes, static_cast<asc_store_l2_cache_mode>(12), bytes, bytes);
        }
        fence<PIPE_MTE3, PIPE_S>(6u);
#ifdef DEEP_GEMM_COMBINE_D7
        const auto copy_done = DeviceMemOps::now_cycle();
#endif
        asc_sync_data_barrier(DSB_DDR);
        head += rows;
        issued += rows;
        TileXR::UDMADeviceQueueState mem;
        mem.Store(sq->headAddr, head);
        mem.Store(sq->wqeCntAddr, ++posted_cq);
#ifdef DEEP_GEMM_COMBINE_D7
        const auto db_begin = DeviceMemOps::now_cycle();
#endif
        TileXR::UDMARingDoorbell(head, sq);
#ifdef DEEP_GEMM_COMBINE_D7
        trace.publish(rows, copy_begin, copy_done, db_begin, DeviceMemOps::now_cycle());
#endif
        committed = head;
    }

    // bind() has verified both fixed depths. Reserve room for the completion
    // of the current batch before accepting a new WQE.
    __aicore__ bool reserve() {
        if (head - tail >= TileXR::TILEXR_UDMA_SQ_BB_COUNT - 1u ||
            posted_cq - cq_tail >= TileXR::TILEXR_UDMA_CQ_DEPTH - 1u) {
            flush();
            return false;
        }
        return true;
    }

    __aicore__ bool submit(uint64_t& sequence) {
#ifdef DEEP_GEMM_COMBINE_D7
        trace.built(staged);
#endif
        ++head;
        sequence = ++issued;
        if (++staged == kBatch) flush();
        return true;
    }

    __aicore__ bool fill_header(__gm__ const CommChannelDesc& desc, __ubuf__ uint8_t* wqe,
                                uint64_t dst, uint32_t index) {
        // Peers sharing an SQ still have distinct routing metadata and EIDs.
        auto* remote = TileXR::UDMAGetRemoteMemInfo(info, desc.peer_rank, qp);
        if (!valid_remote_memory(remote)) {
            error = TileXR::TILEXR_UDMA_STATUS_INVALID; return false;
        }
        TileXR::UDMAFillSqeCtx<TileXR::UDMAOpcode::WRITE>(
            reinterpret_cast<__ubuf__ TileXR::UDMASqeCtx*>(wqe),
            reinterpret_cast<__gm__ uint8_t*>(dst), remote, index, 0u);
        return true;
    }

    __aicore__ bool write(__gm__ const CommChannelDesc& desc, uint64_t src, uint64_t dst,
                          uint32_t bytes, uint64_t& sequence) {
        if (error || !bind(desc) || !reserve()) return false;
        auto* wqe = scratch + staged * kWqeBytes;
        TileXR::UDMAClearWqeScratch(wqe, kWqeBytes);
        if (!fill_header(desc, wqe, dst, head)) return false;
        TileXR::UDMAFillSgeCtx(reinterpret_cast<__ubuf__ TileXR::UDMASgeCtx*>(wqe + sizeof(TileXR::UDMASqeCtx)),
            bytes, reinterpret_cast<__gm__ uint8_t*>(src), sq->localTokenId);
#ifdef DEEP_GEMM_COMBINE_D7
        // Only a Ready WRITE on the data queue carries a 4-byte payload.
        if (bytes == 4u && desc.peer_rank < kTracePeers) trace.ready_mask |= uint64_t{1} << desc.peer_rank;
#endif
        return submit(sequence);
    }

    __aicore__ bool cache_header(__gm__ const CommChannelDesc& desc, __ubuf__ CachedPeer* peer) {
        if (error || !bind(desc)) return false;
        peer->local_token = sq->localTokenId;
        return fill_header(desc, reinterpret_cast<__ubuf__ uint8_t*>(peer->header), peer->return_base, 0u);
    }

    // Shared by V8 initialization and the standalone I5 setup kernel. Only
    // setup exports the row to GM, including the unused self and MTE bytes.
    template <class Channels>
    __aicore__ bool build_peers(const RunConfig& run, const Channels& channels,
                                __ubuf__ CachedPeer* cache, uint32_t* binding = nullptr) {
        if (binding) {
            *binding = kNone;
            auto* words = reinterpret_cast<__ubuf__ uint64_t*>(cache);
            for (uint32_t i = 0; i < run.shape.num_ranks * sizeof(CachedPeer) / sizeof(uint64_t); ++i)
                words[i] = 0;
        }
        const uint64_t z = run.workspace_base + run.regions.z.offset;
        const uint64_t staging = run.workspace_base + run.regions.c_send_staging.offset;
        const uint64_t ctrl_bytes = uint64_t{run.shape.num_ranks} * kSignalStrideBytes;
        constexpr auto urma = static_cast<uint32_t>(CommBackend::kTileXrUrma);
        for (uint32_t k = 0; k < run.shape.num_ranks; ++k) {
            if (k == run.shape.rank) continue;
            const auto* c = channels.get(k, false);
            uint64_t base = 0;
            if (!c || c->peer_rank != k || c->backend > urma ||
                !remote_address(*c, false, 0, run.regions.return_buf.bytes, base)) return false;
            cache[k].return_base = base;
            cache[k].backend = c->backend;
            uint64_t ctrl_base = 0;
            bool ctrl_ok = remote_address(*c, true, 0, ctrl_bytes, ctrl_base);
            if (!is_mte(c->backend)) {
                if (!registered_source(*c, z, run.regions.z.bytes) || !cache_header(*c, cache + k)) return false;
                if (ctrl_ok && (!run.regions.c_send_staging.bytes ||
                                !registered_source(*c, staging, run.regions.c_send_staging.bytes)))
                    ctrl_ok = false;
                if (binding && *binding == kNone) *binding = k + 1u;
            }
            cache[k].header[5] = ctrl_ok ? ctrl_base : 0u;
        }
        asc_sync_data_barrier(DSB_UB);
        return true;
    }

    template <class Channels>
    __aicore__ bool load_peers(const Channels& channels, __ubuf__ CachedPeer* cache,
                               __gm__ CachedPeer* row, uint32_t bytes, uint32_t binding) {
        asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(cache),
            reinterpret_cast<__gm__ uint8_t*>(row), 1, bytes, 0, 0, false,
            asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, bytes, bytes);
        bool ok = true;
        if (binding != kNone) {
            const auto* desc = channels.get(binding - 1u, false);
            ok = desc && desc->peer_rank == binding - 1u &&
                 !is_mte(desc->backend) && bind(*desc);
        }
        // Drain MTE2 even when the live queue is invalid.
        fence<PIPE_MTE2, PIPE_S>(7u);
        asc_sync_data_barrier(DSB_UB);
        return ok;
    }

    // C8: one store per 64-bit word. Keep TileXR's routing/token/reserved bits.
    __aicore__ bool write_cached(__ubuf__ const CachedPeer* peer, uint64_t src, uint64_t dst,
                                 uint32_t bytes, uint64_t& sequence, uint32_t ready_peer = kNone) {
        if (error || !reserve()) return false;
        auto* words = reinterpret_cast<__ubuf__ uint64_t*>(scratch + staged * kWqeBytes);
        constexpr uint32_t depth = TileXR::TILEXR_UDMA_SQ_BB_COUNT;
        static_assert(depth <= 65536u && (depth & (depth - 1u)) == 0u);
        constexpr uint64_t position = 0x8000ffffull;
        const uint64_t owner = static_cast<uint64_t>((head & depth) == 0u) << 31u;
        words[0] = (peer->header[0] & ~position) | owner | (head & (depth - 1u));
        words[1] = peer->header[1];
        words[2] = peer->header[2];
        words[3] = peer->header[3];
        words[4] = peer->header[4];
        words[5] = dst;
        words[6] = (uint64_t{peer->local_token} << 32u) | bytes;
        words[7] = src;
#ifdef DEEP_GEMM_COMBINE_D7
        if (ready_peer < kTracePeers) trace.ready_mask |= uint64_t{1} << ready_peer;
#else
        (void)ready_peer;
#endif
        return submit(sequence);
    }

    // Per-sender ordered Piggyback Ready burst: build up to kBatch (64) 4-byte
    // URMA WRITE WQEs to cross-node peers in scratch. Only the first and last
    // Ready WQEs are fenced (kOrderedFlags / kOrderedCompletionFlags); middle
    // Ready WQEs use flag=0 so the burst issues in parallel with 1 CQE + 1 doorbell.
    // Advances cursor; returns true once cursor == num_ranks.
    __aicore__ bool post_ready_burst(__ubuf__ const CachedPeer* peers, uint32_t num_ranks,
                                     uint32_t self_rank, uint32_t worker_id, uint32_t word_base,
                                     uint64_t staging_src, uint32_t& cursor) {
        if (error) return false;
        if (staged) flush();
        if (cursor >= num_ranks) return true;
        uint32_t chunk = 0u;
        uint32_t scan = cursor;
        while (scan < num_ranks && chunk < kBatch) {
            if (scan != self_rank && !is_mte(peers[scan].backend)) {
                if (!peers[scan].header[5]) {
                    error = TileXR::TILEXR_UDMA_STATUS_INVALID;
                    return false;
                }
                ++chunk;
            }
            ++scan;
        }
        if (!chunk) {
            cursor = scan;
            return cursor >= num_ranks;
        }
        if (!sq) {
            error = TileXR::TILEXR_UDMA_STATUS_INVALID;
            return false;
        }
        if (!can_reserve_batch(chunk, 1u)) return false;

        constexpr uint32_t depth = TileXR::TILEXR_UDMA_SQ_BB_COUNT;
        static_assert(depth <= 65536u && (depth & (depth - 1u)) == 0u);
        constexpr uint64_t position = 0x8000ffffull;
        const uint64_t rel_offset = uint64_t{self_rank} * kSignalStrideBytes +
                                    uint64_t{word_base + worker_id} * sizeof(uint32_t);
#ifdef DEEP_GEMM_COMBINE_D7
        const auto build_start = DeviceMemOps::now_cycle();
#endif
        uint32_t emitted = 0u;
        uint32_t k = cursor;
        while (k < scan) {
            if (k != self_rank && !is_mte(peers[k].backend)) {
                const auto* peer = peers + k;
                const uint32_t seq_head = head + emitted;
                auto* wqe_bytes = scratch + emitted * kWqeBytes;
                auto* words = reinterpret_cast<__ubuf__ uint64_t*>(wqe_bytes);
                const uint64_t owner = static_cast<uint64_t>((seq_head & depth) == 0u) << 31u;
                words[0] = (peer->header[0] & ~position) | owner | (seq_head & (depth - 1u));
                words[1] = peer->header[1];
                words[2] = peer->header[2];
                words[3] = peer->header[3];
                words[4] = peer->header[4];
                words[5] = peer->header[5] + rel_offset;
                words[6] = (uint64_t{peer->local_token} << 32u) | 4u;
                words[7] = staging_src;
                reinterpret_cast<__ubuf__ TileXR::UDMASqeCtx*>(wqe_bytes)->flag =
                    (emitted + 1u == chunk) ? kOrderedCompletionFlags
                                            : (emitted == 0u ? kOrderedFlags : 0u);
#ifdef DEEP_GEMM_COMBINE_D7
                if (k < kTracePeers) trace.ready_mask |= uint64_t{1} << k;
#endif
                ++emitted;
            }
            ++k;
        }
#ifdef DEEP_GEMM_COMBINE_D7
        trace.first_built = build_start;
        trace.last_built = DeviceMemOps::now_cycle();
#endif
        asc_sync_data_barrier(DSB_UB);
        fence<PIPE_S, PIPE_MTE3>(6u);
        flush_external(scratch, chunk, true);
        cursor = scan;
        return cursor >= num_ranks;
    }

    // Append up to max_ready 4-byte cross-node Ready WRITE WQEs directly behind
    // base_count data WQEs in an external UB WQE buffer so Data + Ready flush in
    // one single doorbell and one CQE. Returns number of Ready WQEs appended, or
    // kNone if the peer count exceeds max_ready or a peer lacks ctrl_base.
    __aicore__ uint32_t append_ready_wqes(__ubuf__ uint8_t* wqe_buf, uint32_t base_count,
                                          uint32_t max_ready, __ubuf__ const CachedPeer* peers,
                                          uint32_t num_ranks, uint32_t self_rank,
                                          uint32_t worker_id, uint32_t word_base,
                                          uint64_t staging_src) {
        if (error) return kNone;
        uint32_t chunk = 0u;
        for (uint32_t k = 0u; k < num_ranks; ++k) {
            if (k == self_rank || is_mte(peers[k].backend)) continue;
            if (!peers[k].header[5]) {
                error = TileXR::TILEXR_UDMA_STATUS_INVALID;
                return kNone;
            }
            ++chunk;
        }
        if (chunk > max_ready) return kNone;
        if (!chunk) {
            if (base_count) {
                auto* last = reinterpret_cast<__ubuf__ TileXR::UDMASqeCtx*>(
                    wqe_buf + (base_count - 1u) * kWqeBytes);
                last->flag = TileXR::TILEXR_UDMA_SQE_FLAG_ORDERED_COMPLETION;
            }
            return 0u;
        }
        constexpr uint32_t depth = TileXR::TILEXR_UDMA_SQ_BB_COUNT;
        constexpr uint64_t position = 0x8000ffffull;
        const uint64_t rel_offset = uint64_t{self_rank} * kSignalStrideBytes +
                                    uint64_t{word_base + worker_id} * sizeof(uint32_t);
        uint32_t emitted = 0u;
        for (uint32_t k = 0u; k < num_ranks; ++k) {
            if (k == self_rank || is_mte(peers[k].backend)) continue;
            const auto* peer = peers + k;
            const uint32_t seq_head = head + base_count + emitted;
            auto* wqe_bytes = wqe_buf + (base_count + emitted) * kWqeBytes;
            auto* words = reinterpret_cast<__ubuf__ uint64_t*>(wqe_bytes);
            const uint64_t owner = static_cast<uint64_t>((seq_head & depth) == 0u) << 31u;
            words[0] = (peer->header[0] & ~position) | owner | (seq_head & (depth - 1u));
            words[1] = peer->header[1];
            words[2] = peer->header[2];
            words[3] = peer->header[3];
            words[4] = peer->header[4];
            words[5] = peer->header[5] + rel_offset;
            words[6] = (uint64_t{peer->local_token} << 32u) | 4u;
            words[7] = staging_src;
            reinterpret_cast<__ubuf__ TileXR::UDMASqeCtx*>(wqe_bytes)->flag =
                (emitted + 1u == chunk) ? kOrderedCompletionFlags
                                        : (emitted == 0u ? kOrderedFlags : 0u);
#ifdef DEEP_GEMM_COMBINE_D7
            if (k < kTracePeers) trace.ready_mask |= uint64_t{1} << k;
#endif
            ++emitted;
        }
        return chunk;
    }

    // Continue the bounded poll only after retiring a valid, available CQE.
    __aicore__ bool can_poll() const { return sq && !error && tail != committed; }
    __aicore__ bool poll_one() {
        if (!can_poll()) return false;
#ifdef DEEP_GEMM_COMBINE_D7
        if (!trace.attempts++) trace.first_poll = DeviceMemOps::now_cycle();
#endif
        auto* entry = reinterpret_cast<__gm__ TileXR::UDMACqeCtx*>(
            cq->bufAddr + uint64_t{1u << cq->baseBkShift} * (cq_tail % cq->depth));
        TileXR::UDMACleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(entry), sizeof(*entry));
        const bool previous_owner = ((cq_tail / cq->depth) & 1u) != 0u;
        if ((entry->owner != 0u) == previous_owner) return false;
        if (entry->status || entry->substatus) {
            error = (static_cast<uint32_t>(entry->status) << 8) | entry->substatus;
            return false;
        }
        uint32_t delta = 0;
        if (!completion_span(tail, committed, entry->entryIdx, sq->depth, delta) || posted_cq == cq_tail) {
            error = TileXR::TILEXR_UDMA_STATUS_INVALID; return false;
        }
#ifdef DEEP_GEMM_COMBINE_D7
        trace.retire(delta);
#endif
        tail += delta;
        retired += delta;
        ++cq_tail;
        return true;
    }
    __aicore__ void commit_poll() {
        TileXR::UDMAPollCQUpdateInfo(cq_tail, tail, cq, sq);
        asc_sync_data_barrier(DSB_DDR);
    }
    __aicore__ bool drained() const { return !error && !staged && tail == head; }
};

#ifdef __CCE__
// 1-warp SIMT abort poll (borrowed from megamoe_pooled/dispatch): replaces
// 1 + kNumPools + ranks serial scalar uncached DDR loads with parallel
// asc_ldcg + asc_ballot (~0.4 us vs ~2.6-10 us).
__simt_vf__ __aicore__ __launch_bounds__(32) inline void vf_poll_any_stop(
    __gm__ uint32_t* local_stop_ptr,
    __gm__ uint32_t* abort_slots_ptr,
    __gm__ uint32_t* peer_abort_ptr,
    uint32_t ranks, uint32_t epoch, __ubuf__ uint32_t* out_hit) {
    constexpr uint32_t kSigWords = static_cast<uint32_t>(kSignalStrideBytes / sizeof(uint32_t));
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
    bool hit = false;
    if (lane == 0u) {
        if (asc_ldcg(local_stop_ptr) == epoch) hit = true;
    } else if (lane <= kNumPools) {
        if (asc_ldcg(abort_slots_ptr + (lane - 1u) * kSigWords) == epoch) hit = true;
    }
    for (uint32_t r = lane; r < ranks; r += 32u) {
        if (asc_ldcg(peer_abort_ptr + r * kSigWords) == epoch) hit = true;
    }
    const uint32_t mask = asc_ballot(hit);
    if (lane == 0u) out_hit[0] = mask;
}

// 1-warp SIMT parallel poll of c_return_ctrl across all ranks and senders.
// When word_base != 0 (early Wave Ready), either the wave slot OR the final
// wave slot (offset 0) satisfies readiness for each sender so mixed 1-wave
// fallback ranks never deadlock.
__simt_vf__ __aicore__ __launch_bounds__(32) inline void vf_poll_all_ready(
    __gm__ uint32_t* ctrl_base,
    uint32_t num_ranks, uint32_t senders, uint32_t word_base,
    uint32_t epoch, __ubuf__ uint32_t* out_ready) {
    constexpr uint32_t kSigWords = static_cast<uint32_t>(kSignalStrideBytes / sizeof(uint32_t));
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
    bool missing = false;
    for (uint32_t r = lane; r < num_ranks && !missing; r += 32u) {
        auto* slot = ctrl_base + r * kSigWords;
        for (uint32_t w = 0u; w < senders; ++w) {
            if (asc_ldcg(slot + word_base + w) != epoch) {
                if (word_base == 0u || asc_ldcg(slot + w) != epoch) {
                    missing = true;
                    break;
                }
            }
        }
    }
    const uint32_t miss_mask = asc_ballot(missing);
    if (lane == 0u) out_ready[0] = (miss_mask == 0u) ? 1u : 0u;
}

// 192-thread (6-warp, 1 row/thread, zero register spill) SIMT VF for batch
// route validation, URMA/MTE prefix-sum classification, and parallel 64-byte
// TileXR WRITE WQE construction with pre-set ORDERED_COMPLETION flags.
__simt_vf__ __aicore__ __launch_bounds__(kSimtThreads) inline void simt_build_send_batch_vf(
    __ubuf__ SimtBatchHeader* header,
    __ubuf__ const uint8_t* row_cache,
    __ubuf__ const CachedPeer* peers,
    __ubuf__ uint32_t* urma_prefix,
    __ubuf__ SimtMteJob* mte_jobs,
    __ubuf__ uint8_t* wqe_out) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t total_rows = header->total_rows;
    const uint32_t block_count = header->block_count;
    const uint32_t row_bytes = header->row_bytes;
    const uint32_t num_ranks = header->num_ranks;
    const uint32_t self_rank = header->self_rank;
    const uint32_t max_tokens = header->max_tokens;
    const uint32_t num_tokens = header->num_tokens;
    const uint32_t num_topk = header->num_topk;
    const uint32_t start_head = header->start_head;
    const uint32_t uniform16 = header->uniform16;
    const uint64_t z_base = header->z_base;
    const uint64_t z_bytes = header->z_bytes;
    const uint64_t self_return_base = header->self_return_base;
    const uint64_t return_bytes = header->return_bytes;
    const uint64_t shared_out_base = header->shared_out_base;
    const uint64_t shared_out_bytes = header->shared_out_bytes;
    const uint64_t max_return_id = header->max_return_id;

    uint32_t is_urma = 0u;
    uint32_t src_rank = 0u;
    uint32_t local_bad = 0u;
    uint64_t src = 0u;
    uint64_t dst = 0u;

    if (tid < total_rows) {
        uint32_t k = 0u;
        uint32_t local_row = 0u;
        if (uniform16) {
            k = tid >> 4u;
            local_row = tid & 15u;
        } else {
            for (; k + 1u < block_count; ++k) {
                if (tid < header->row_prefix[k + 1u]) break;
            }
            local_row = tid - header->row_prefix[k];
        }
        const uint32_t slot = header->slot[k];
        const uint32_t m = header->begin[k] + local_row;
        const bool shared = header->kind[k] != 0u;
        auto* row_ptr = reinterpret_cast<__ubuf__ const RowDesc*>(row_cache + header->ub_offset[k]) + local_row;
        src_rank = row_ptr->src_rank;
        const uint32_t token = row_ptr->token;
        const uint32_t topk_pos = row_ptr->topk_pos;
        const uint32_t return_id = row_ptr->return_id;

        const bool bad_route = src_rank >= num_ranks || token >= max_tokens ||
            (src_rank == self_rank && token >= num_tokens) ||
            (shared ? (src_rank != self_rank || topk_pos != kNone || return_id != kNone) :
                (topk_pos >= num_topk || return_id >= max_return_id));
        if (bad_route) {
            local_bad = 1u;
        } else {
            const uint64_t z_offset = (uint64_t{slot} * kBlockM + m) * row_bytes;
            const uint64_t offset = uint64_t{shared ? token : return_id} * row_bytes;
            const uint64_t dst_cap = shared ? shared_out_bytes : return_bytes;
            if (z_offset > z_bytes || row_bytes > z_bytes - z_offset ||
                offset > dst_cap || row_bytes > dst_cap - offset) {
                local_bad = 1u;
            } else {
                src = z_base + z_offset;
                if (shared) {
                    dst = shared_out_base + offset;
                } else if (src_rank == self_rank) {
                    dst = self_return_base + offset;
                } else {
                    const auto* peer = peers + src_rank;
                    dst = peer->return_base + offset;
                    const uint32_t backend = peer->backend;
                    const bool mte_backend = backend == static_cast<uint32_t>(CommBackend::kMte) ||
                                             backend == static_cast<uint32_t>(CommBackend::kLocalCopy);
                    if (!mte_backend) is_urma = 1u;
                }
            }
        }
    }

    // Two-level prefix sum across 6 warps (192 threads).
    uint32_t warp_incl = is_urma;
    uint32_t warp_bad_incl = local_bad;
    #pragma unroll
    for (uint32_t delta = 1u; delta < 32u; delta <<= 1u) {
        const uint32_t prev_u = asc_shfl_up(warp_incl, delta);
        const uint32_t prev_b = asc_shfl_up(warp_bad_incl, delta);
        if (lane >= delta) {
            warp_incl += prev_u;
            warp_bad_incl += prev_b;
        }
    }
    const uint32_t prev_lane_incl = asc_shfl_up(warp_incl, 1u);
    __ubuf__ uint32_t* warp_sums = urma_prefix + kSimtMaxRows;
    __ubuf__ uint32_t* warp_bad = warp_sums + 8u;
    __ubuf__ uint32_t* warp_offsets = warp_sums + 16u;
    __ubuf__ uint32_t* summary = warp_sums + 24u;
    if (lane == 31u) {
        warp_sums[warp] = warp_incl;
        warp_bad[warp] = warp_bad_incl;
    }
    asc_syncthreads();

    if (warp == 0u) {
        uint32_t ws = lane < kSimtWarps ? warp_sums[lane] : 0u;
        uint32_t wb = lane < kSimtWarps ? warp_bad[lane] : 0u;
        #pragma unroll
        for (uint32_t delta = 1u; delta < 8u; delta <<= 1u) {
            const uint32_t pu = asc_shfl_up(ws, delta);
            const uint32_t pb = asc_shfl_up(wb, delta);
            if (lane >= delta) { ws += pu; wb += pb; }
        }
        const uint32_t prev_ws = asc_shfl_up(ws, 1u);
        if (lane < kSimtWarps) warp_offsets[lane] = lane ? prev_ws : 0u;
        if (lane == kSimtWarps - 1u) {
            summary[0] = ws;
            summary[1] = wb;
        }
    }
    asc_syncthreads();

    if (summary[1]) {
        if (tid == 0u) header->bad_flag = 1u;
        return;
    }
    const uint32_t total_urma = summary[0];
    constexpr uint32_t kSqDepth = TileXR::TILEXR_UDMA_SQ_BB_COUNT;
    constexpr uint64_t kPosMask = 0x8000ffffull;

    if (tid < total_rows) {
        uint32_t u = warp_offsets[warp] + (lane ? prev_lane_incl : 0u);
        if (is_urma) {
            const auto* peer = peers + src_rank;
            auto* wqe_bytes = wqe_out + u * Queue::kWqeBytes;
            auto* w = reinterpret_cast<__ubuf__ uint64_t*>(wqe_bytes);
            const uint32_t seq_head = start_head + u;
            const uint64_t owner = static_cast<uint64_t>((seq_head & kSqDepth) == 0u) << 31u;
            w[0] = (peer->header[0] & ~kPosMask) | owner | (seq_head & (kSqDepth - 1u));
            w[1] = peer->header[1];
            w[2] = peer->header[2];
            w[3] = peer->header[3];
            w[4] = peer->header[4];
            w[5] = dst;
            w[6] = (uint64_t{peer->local_token} << 32u) | row_bytes;
            w[7] = src;
            ++u;
            if (u == total_urma) {
                reinterpret_cast<__ubuf__ TileXR::UDMASqeCtx*>(wqe_bytes)->flag =
                    TileXR::TILEXR_UDMA_SQE_FLAG_ORDERED_COMPLETION;
            }
        } else {
            const uint32_t m_pos = tid - u;
            mte_jobs[m_pos].src = src;
            mte_jobs[m_pos].dst = dst;
        }
        urma_prefix[tid] = u;
    }
    asc_syncthreads();

    if (tid < block_count) {
        const uint32_t start_row = header->row_prefix[tid];
        const uint32_t end_row = header->row_prefix[tid + 1u];
        const uint32_t before = start_row ? urma_prefix[start_row - 1u] : 0u;
        const uint32_t after = end_row ? urma_prefix[end_row - 1u] : 0u;
        header->block_urma_end[tid] = after > before ? after : 0u;
    }
    if (tid == 0u) {
        header->bad_flag = 0u;
        header->urma_count = total_urma;
        header->mte_count = total_rows - total_urma;
    }
}

// 192-thread (6-warp, zero register spill) chunked SIMT VF for 4-Wave token
// streaming: filters all <=1024 rows owned by this Send worker for
// token in [wave_lo, wave_hi), validates all rows when validate_all != 0,
// emits cross-node URMA WQEs into wqe_out and intra-node MTE jobs into mte_jobs.
__simt_vf__ __aicore__ __launch_bounds__(kSimtThreads) inline void simt_build_wave_vf(
    __ubuf__ SimtWaveHeader* header,
    __ubuf__ const uint8_t* row_cache,
    __ubuf__ const CachedPeer* peers,
    __ubuf__ uint32_t* scratch,
    __ubuf__ SimtMteJob* mte_jobs,
    __ubuf__ uint8_t* wqe_out) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t total_rows = header->total_rows;
    const uint32_t block_count = header->block_count;
    const uint32_t row_bytes = header->row_bytes;
    const uint32_t num_ranks = header->num_ranks;
    const uint32_t self_rank = header->self_rank;
    const uint32_t max_tokens = header->max_tokens;
    const uint32_t num_tokens = header->num_tokens;
    const uint32_t num_topk = header->num_topk;
    const uint32_t start_head = header->start_head;
    const uint32_t uniform16 = header->uniform16;
    const uint32_t wave_lo = header->wave_lo;
    const uint32_t wave_hi = header->wave_hi;
    const uint32_t validate_all = header->validate_all;
    const uint32_t max_wqes = header->max_wqes;
    const uint32_t max_mte = header->max_mte;
    const uint64_t z_base = header->z_base;
    const uint64_t z_bytes = header->z_bytes;
    const uint64_t self_return_base = header->self_return_base;
    const uint64_t return_bytes = header->return_bytes;
    const uint64_t max_return_id = header->max_return_id;

    __ubuf__ uint32_t* warp_u = scratch;
    __ubuf__ uint32_t* warp_m = scratch + 8u;
    __ubuf__ uint32_t* warp_u_off = scratch + 16u;
    __ubuf__ uint32_t* warp_m_off = scratch + 24u;
    __ubuf__ uint32_t* warp_bad = scratch + 32u;
    __ubuf__ uint32_t* summary = scratch + 40u;

    constexpr uint32_t kSqDepth = TileXR::TILEXR_UDMA_SQ_BB_COUNT;
    constexpr uint64_t kPosMask = 0x8000ffffull;

    uint32_t urma_total = 0u;
    uint32_t mte_total = 0u;

    for (uint32_t base = 0u; base < total_rows; base += kSimtThreads) {
        const uint32_t idx = base + tid;
        uint32_t is_urma = 0u;
        uint32_t is_mte = 0u;
        uint32_t local_bad = 0u;
        uint32_t src_rank = 0u;
        uint64_t src = 0u;
        uint64_t dst = 0u;

        if (idx < total_rows) {
            uint32_t k = 0u;
            uint32_t local_row = 0u;
            if (uniform16) {
                k = idx >> 4u;
                local_row = idx & 15u;
            } else {
                for (; k + 1u < block_count; ++k) {
                    if (idx < header->row_prefix[k + 1u]) break;
                }
                local_row = idx - header->row_prefix[k];
            }
            auto* row_ptr = reinterpret_cast<__ubuf__ const RowDesc*>(
                row_cache + header->ub_offset[k]) + local_row;
            src_rank = row_ptr->src_rank;
            const uint32_t token = row_ptr->token;
            const uint32_t topk_pos = row_ptr->topk_pos;
            const uint32_t return_id = row_ptr->return_id;
            const bool in_wave = token >= wave_lo && token < wave_hi;
            if (in_wave || validate_all) {
                const bool bad_route = src_rank >= num_ranks || token >= max_tokens ||
                    (src_rank == self_rank && token >= num_tokens) ||
                    topk_pos >= num_topk || return_id >= max_return_id;
                if (bad_route) {
                    local_bad = 1u;
                } else {
                    const uint32_t slot = header->slot[k];
                    const uint32_t m = header->begin[k] + local_row;
                    const uint64_t z_offset = (uint64_t{slot} * kBlockM + m) * row_bytes;
                    const uint64_t offset = uint64_t{return_id} * row_bytes;
                    if (z_offset > z_bytes || row_bytes > z_bytes - z_offset ||
                        offset > return_bytes || row_bytes > return_bytes - offset) {
                        local_bad = 1u;
                    } else if (in_wave) {
                        src = z_base + z_offset;
                        if (src_rank == self_rank) {
                            dst = self_return_base + offset;
                            is_mte = 1u;
                        } else {
                            const auto* peer = peers + src_rank;
                            dst = peer->return_base + offset;
                            const uint32_t backend = peer->backend;
                            const bool mte_backend = backend == static_cast<uint32_t>(CommBackend::kMte) ||
                                                     backend == static_cast<uint32_t>(CommBackend::kLocalCopy);
                            if (mte_backend) is_mte = 1u;
                            else is_urma = 1u;
                        }
                    }
                }
            }
        }

        uint32_t wu = is_urma;
        uint32_t wm = is_mte;
        #pragma unroll
        for (uint32_t delta = 1u; delta < 32u; delta <<= 1u) {
            const uint32_t pu = asc_shfl_up(wu, delta);
            const uint32_t pm = asc_shfl_up(wm, delta);
            if (lane >= delta) { wu += pu; wm += pm; }
        }
        const uint32_t prev_wu = asc_shfl_up(wu, 1u);
        const uint32_t prev_wm = asc_shfl_up(wm, 1u);
        const uint32_t bad_mask = asc_ballot(local_bad != 0u);
        if (lane == 31u) {
            warp_u[warp] = wu;
            warp_m[warp] = wm;
            warp_bad[warp] = bad_mask;
        }
        asc_syncthreads();

        if (warp == 0u) {
            uint32_t su = lane < kSimtWarps ? warp_u[lane] : 0u;
            uint32_t sm = lane < kSimtWarps ? warp_m[lane] : 0u;
            uint32_t sb = lane < kSimtWarps ? warp_bad[lane] : 0u;
            #pragma unroll
            for (uint32_t delta = 1u; delta < 8u; delta <<= 1u) {
                const uint32_t pu = asc_shfl_up(su, delta);
                const uint32_t pm = asc_shfl_up(sm, delta);
                const uint32_t pb = asc_shfl_up(sb, delta);
                if (lane >= delta) { su += pu; sm += pm; sb |= pb; }
            }
            const uint32_t prev_su = asc_shfl_up(su, 1u);
            const uint32_t prev_sm = asc_shfl_up(sm, 1u);
            if (lane < kSimtWarps) {
                warp_u_off[lane] = lane ? prev_su : 0u;
                warp_m_off[lane] = lane ? prev_sm : 0u;
            }
            if (lane == kSimtWarps - 1u) {
                summary[0] = su;
                summary[1] = sm;
                summary[2] = sb;
            }
        }
        asc_syncthreads();

        if (summary[2]) {
            if (tid == 0u) header->bad_flag = 1u;
            return;
        }
        const uint32_t chunk_u = summary[0];
        const uint32_t chunk_m = summary[1];
        if (urma_total + chunk_u > max_wqes || mte_total + chunk_m > max_mte) {
            if (tid == 0u) header->bad_flag = 2u;
            return;
        }
        if (is_urma) {
            const uint32_t pos = urma_total + warp_u_off[warp] + (lane ? prev_wu : 0u);
            const auto* peer = peers + src_rank;
            auto* wqe_bytes = wqe_out + pos * Queue::kWqeBytes;
            auto* w = reinterpret_cast<__ubuf__ uint64_t*>(wqe_bytes);
            const uint32_t seq_head = start_head + pos;
            const uint64_t owner = static_cast<uint64_t>((seq_head & kSqDepth) == 0u) << 31u;
            w[0] = (peer->header[0] & ~kPosMask) | owner | (seq_head & (kSqDepth - 1u));
            w[1] = peer->header[1];
            w[2] = peer->header[2];
            w[3] = peer->header[3];
            w[4] = peer->header[4];
            w[5] = dst;
            w[6] = (uint64_t{peer->local_token} << 32u) | row_bytes;
            w[7] = src;
        } else if (is_mte) {
            const uint32_t pos = mte_total + warp_m_off[warp] + (lane ? prev_wm : 0u);
            mte_jobs[pos].src = src;
            mte_jobs[pos].dst = dst;
        }
        urma_total += chunk_u;
        mte_total += chunk_m;
        asc_syncthreads();
    }

    if (tid == 0u) {
        header->bad_flag = 0u;
        header->urma_count = urma_total;
        header->mte_count = mte_total;
    }
}
#endif

struct MteRowOps {
    SendUBPlan ub;
    __aicore__ MteRowOps(uint32_t hidden, uint32_t ranks) : ub(send_ub_plan(hidden, ranks)) {}
    __aicore__ uint32_t stages_count() const { return ub.stages; }
    __aicore__ __ubuf__ uint8_t* buffer(uint32_t stage) const {
        return reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(ub.buffer[stage]));
    }
    __aicore__ void wait_reuse(uint32_t stage) {
        deep_gemm::wait<PIPE_MTE3, PIPE_MTE2>(PipeEvent<PIPE_MTE3, PIPE_MTE2>{stage});
    }
    __aicore__ void load(uint32_t stage, uint64_t source, uint32_t bytes) {
        copy_gm_to_ub(buffer(stage), reinterpret_cast<__gm__ uint8_t*>(source), 1, bytes, bytes,
            asc_load_l2_cache_mode::NOTALLOC_DROP);
    }
    __aicore__ void write(uint32_t stage, uint64_t destination, uint32_t bytes) {
        fence<PIPE_MTE2, PIPE_MTE3>(stage);
        copy_ub_to_gm(reinterpret_cast<__gm__ uint8_t*>(destination), buffer(stage), 1, bytes, bytes,
            asc_store_l2_cache_mode::NOTALLOC_CLEAN);
    }
    __aicore__ void signal_reuse(uint32_t stage) {
        deep_gemm::notify<PIPE_MTE3, PIPE_MTE2>(PipeEvent<PIPE_MTE3, PIPE_MTE2>{stage});
    }
    __aicore__ void finish() {
        fence<PIPE_MTE2, PIPE_S>(5u);
        fence<PIPE_MTE3, PIPE_S>(5u);
        asc_sync_data_barrier(DSB_DDR);
    }
};

// Synchronous path for control messages and the single-AIV configuration.
// URMA payload SGEs continue to reference registered Z directly.
__aicore__ inline void mte_copy(uint64_t src, uint64_t dst, uint32_t bytes) {
    auto* ub = reinterpret_cast<__ubuf__ uint8_t*>(uintptr_t{kCopyOffset});
    for (uint32_t off = 0; off < bytes; off += 4096u) {
        const uint32_t n = bytes - off < 4096u ? bytes - off : 4096u;
        copy_gm_to_ub(ub, reinterpret_cast<__gm__ uint8_t*>(src + off), 1, n, n);
        fence<PIPE_MTE2, PIPE_MTE3>(5u);
        copy_ub_to_gm(reinterpret_cast<__gm__ uint8_t*>(dst + off), ub, 1, n, n,
            asc_store_l2_cache_mode::NOTALLOC_CLEAN);
        fence<PIPE_MTE3, PIPE_MTE2>(5u);
    }
    fence<PIPE_MTE2, PIPE_S>(5u);
    fence<PIPE_MTE3, PIPE_S>(5u);
    asc_sync_data_barrier(DSB_DDR);
}
}  // namespace deep_gemm::megamoe_pooled::combine
