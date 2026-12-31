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
    static_assert(kBatch * kWqeBytes == kQueueBytes);
    static_assert(offsetof(TileXR::UDMASqeCtx, rmtAddrLOrTokenId) == 40 &&
                  offsetof(TileXR::UDMASgeCtx, tokenId) == 4 && offsetof(TileXR::UDMASgeCtx, va) == 8);
    static_assert(sizeof(TileXR::UDMASqeCtx) == sizeof(CachedPeer::header));
    static_assert(sizeof(TileXR::UDMASqeCtx) + sizeof(TileXR::UDMASgeCtx) == kWqeBytes);
    static constexpr uint32_t kRelaxOrderFlag = 0x01u;
    static constexpr uint32_t kFencingNopCqeFlag =
        TileXR::TILEXR_UDMA_SQE_FLAG_COMPLETION | 0x0du;  // hardware-validated Dispatch fencing NOP CQE
    __gm__ TileXR::UDMAInfo* info = nullptr;
    __gm__ TileXR::UDMAWQCtx* sq = nullptr;
    __gm__ TileXR::UDMACQCtx* cq = nullptr;
    __ubuf__ uint8_t* scratch;
    uint32_t head = 0, committed = 0, last_cqe_head = 0, tail = 0, cq_tail = 0, posted_cq = 0, staged = 0;
    uint32_t error = 0, qp = 0, domain = 0, device = 0, physical_sq = 0, physical_cq = 0;
    uint64_t issued = 0, retired = 0;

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
        head = committed = last_cqe_head = mem.Load(sq->headAddr);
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
        asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(sq->bufAddr + uint64_t{start} * kWqeBytes),
            scratch, 1, first * kWqeBytes, static_cast<asc_store_l2_cache_mode>(12),
            first * kWqeBytes, first * kWqeBytes);
        if (first != staged) {
            const uint32_t bytes = (staged - first) * kWqeBytes;
            asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(sq->bufAddr), scratch + first * kWqeBytes,
                1, bytes, static_cast<asc_store_l2_cache_mode>(12), bytes, bytes);
        }
        fence<PIPE_MTE3, PIPE_S>(6u);
        asc_sync_data_barrier(DSB_DDR);
        TileXR::UDMADeviceQueueState mem;
        mem.Store(sq->headAddr, head);
        mem.Store(sq->wqeCntAddr, ++posted_cq);
        TileXR::UDMARingDoorbell(head, sq);
        committed = head;
        last_cqe_head = head;
        staged = 0;
    }

    __aicore__ bool can_reserve_batch(uint32_t wqes, uint32_t batches) const {
        return sq && !error &&
               (head - tail + wqes + 1u) < TileXR::TILEXR_UDMA_SQ_BB_COUNT &&
               (posted_cq - cq_tail + batches) < TileXR::TILEXR_UDMA_CQ_DEPTH;
    }

    __aicore__ bool has_unsignaled() const { return sq && !error && head != last_cqe_head; }

    __aicore__ bool need_mid_cqe(uint32_t add_rows) const {
        return !sq || ((head - tail + add_rows) >= (TileXR::TILEXR_UDMA_SQ_BB_COUNT - kSimtMaxRows));
    }

    // Stage an externally built UB WQE slice into GM SQ at explicit logical SQ
    // position `sq_pos` via PIPE_MTE3 (enables multi-block zero-copy staging).
    __aicore__ void stage_external_mte3_at(__ubuf__ uint8_t* buf, uint32_t rows, uint32_t sq_pos) {
        if (!rows || error) return;
        const uint32_t start = sq_pos % sq->depth;
        const uint32_t first = rows < sq->depth - start ? rows : sq->depth - start;
        asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(sq->bufAddr + uint64_t{start} * kWqeBytes),
            buf, 1, first * kWqeBytes, static_cast<asc_store_l2_cache_mode>(12),
            first * kWqeBytes, first * kWqeBytes);
        if (first != rows) {
            const uint32_t bytes = (rows - first) * kWqeBytes;
            asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(sq->bufAddr), buf + first * kWqeBytes,
                1, bytes, static_cast<asc_store_l2_cache_mode>(12), bytes, bytes);
        }
    }

    // Stage an externally built UB WQE slice into GM SQ via PIPE_MTE3 without
    // fencing or ringing the Doorbell yet (enables merged dual-queue DSB_DDR).
    __aicore__ void stage_external_mte3(__ubuf__ uint8_t* buf, uint32_t rows, bool pre_flagged = false) {
        if (!rows || error) return;
        if (!pre_flagged) {
            auto* last = reinterpret_cast<__ubuf__ TileXR::UDMASqeCtx*>(buf + (rows - 1u) * kWqeBytes);
            last->flag = TileXR::TILEXR_UDMA_SQE_FLAG_ORDERED_COMPLETION;
            asc_sync_data_barrier(DSB_UB);
            fence<PIPE_S, PIPE_MTE3>(6u);
        }
        stage_external_mte3_at(buf, rows, committed);
    }

    __aicore__ void ring_staged_external(uint32_t rows, bool emit_cqe = true) {
        if (!rows || error) return;
        head += rows;
        issued += rows;
        if (emit_cqe) ++posted_cq;
        TileXR::UDMADeviceQueueState mem;
        mem.Store(sq->headAddr, head);
        mem.Store(sq->wqeCntAddr, posted_cq);
        TileXR::UDMARingDoorbell(head, sq);
        committed = head;
        if (emit_cqe) last_cqe_head = head;
    }

    // Stage a single hardware-validated fencing NOP CQE (0x2D, matching Dispatch
    // DispatchQueue::flush_cqe_nop) to retire all prior unsignaled RO WQEs.
    __aicore__ bool stage_cqe_nop_mte3() {
        if (error || !sq) return false;
        if (staged) flush();
        if (head == last_cqe_head) return false;
        if ((head - tail) >= TileXR::TILEXR_UDMA_SQ_BB_COUNT - 1u ||
            (posted_cq - cq_tail) >= TileXR::TILEXR_UDMA_CQ_DEPTH - 1u) {
            return false;
        }
        TileXR::UDMAClearWqeScratch(scratch, kWqeBytes);
        auto* sqe = reinterpret_cast<__ubuf__ TileXR::UDMASqeCtx*>(scratch);
        sqe->sqeBbIdx = head & (TileXR::TILEXR_UDMA_SQ_BB_COUNT - 1u);
        sqe->opcode = 0x11u;  // UDMA_OPCODE_NOP
        sqe->flag = kFencingNopCqeFlag;
        sqe->owner = ((head & TileXR::TILEXR_UDMA_SQ_BB_COUNT) == 0u) ? 1u : 0u;
        asc_sync_data_barrier(DSB_UB);
        fence<PIPE_S, PIPE_MTE3>(6u);
        const uint32_t start = committed % sq->depth;
        asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(sq->bufAddr + uint64_t{start} * kWqeBytes),
            scratch, 1, kWqeBytes, static_cast<asc_store_l2_cache_mode>(12), kWqeBytes, kWqeBytes);
        return true;
    }

    // Publish an externally built UB WQE slice (from SIMT VF) directly to GM SQ.
    // Caller must ensure staged == 0 and head == committed before calling.
    // When pre_flagged is true, the VF already set ORDERED_COMPLETION and
    // PIPE_V -> PIPE_MTE3 ordering was established, avoiding a PIPE_S stall.
    __aicore__ void flush_external(__ubuf__ uint8_t* buf, uint32_t rows, bool pre_flagged = false) {
        if (!rows || error) return;
        stage_external_mte3(buf, rows, pre_flagged);
        fence<PIPE_MTE3, PIPE_S>(6u);
        asc_sync_data_barrier(DSB_DDR);
        ring_staged_external(rows);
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
        return submit(sequence);
    }

    __aicore__ bool cache_header(__gm__ const CommChannelDesc& desc, __ubuf__ CachedPeer* peer) {
        if (error || !bind(desc)) return false;
        peer->local_token = sq->localTokenId;
        return fill_header(desc, reinterpret_cast<__ubuf__ uint8_t*>(peer->header), peer->return_base, 0u);
    }

    // Shared by V8 initialization and the standalone I5 setup kernel. Only
    // setup exports the row to GM, including the unused self and MTE bytes.
    // Under kFlagCombineFullmesh7x1, cross-node peers determine the primary
    // CLOS domain so a FullMesh peer at k == 0 (when self_rank in [1..7])
    // binds to mesh_out instead of data.
    template <class Channels>
    __aicore__ bool build_peers(const RunConfig& run, const Channels& channels,
                                __ubuf__ CachedPeer* cache, uint32_t* binding = nullptr,
                                Queue* mesh_out = nullptr, uint32_t* mesh_peer_out = nullptr,
                                uint32_t worker_id = kNone, __ubuf__ CachedPeer* cache_2p = nullptr) {
        if (mesh_peer_out) *mesh_peer_out = kNone;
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
        const bool use_fullmesh = is_combine_fullmesh(run);
        const ClosMode clos_mode = combine_clos_mode(run);
        const bool use_clos24_dual = is_clos_dual_worker(worker_id, clos_mode) &&
                                     mesh_out != nullptr && cache_2p != nullptr;
        const uint32_t self_rank = run.shape.rank;
        const uint32_t self_node = self_rank >> 3u;
        const uint32_t anchor_2p = use_clos24_dual ? clos24_anchor_peer(self_rank) : kNone;
        if (use_clos24_dual) {
            // Bind secondary 2-port CLOS QP [24..31] from the unused same-node anchor slot
            // before filling per-peer 2p WQE headers across all 56 cross-node peers.
            const auto* ac = channels.get(anchor_2p, false);
            if (!ac || ac->peer_rank != anchor_2p || is_mte(ac->backend) ||
                !registered_source(*ac, z, run.regions.z.bytes) ||
                !mesh_out->bind(*ac)) {
                return false;
            }
        }
        uint32_t primary_domain = 0u;
        bool has_primary_domain = false;
        if (use_fullmesh) {
            for (uint32_t k = 0; k < run.shape.num_ranks; ++k) {
                if (k == self_rank || (k >> 3u) == self_node) continue;
                const auto* c = channels.get(k, false);
                if (c && c->peer_rank == k && !is_mte(c->backend)) {
                    primary_domain = c->domain_id;
                    has_primary_domain = true;
                    break;
                }
            }
        }
        for (uint32_t k = 0; k < run.shape.num_ranks; ++k) {
            if (k == self_rank) continue;
            const auto* c = channels.get(k, false);
            uint64_t base = 0;
            if (!c || c->peer_rank != k || c->backend > urma ||
                !remote_address(*c, false, 0, run.regions.return_buf.bytes, base)) return false;
            cache[k].return_base = base;
            cache[k].backend = c->backend;
            uint64_t ctrl_base = 0;
            bool ctrl_ok = remote_address(*c, true, 0, ctrl_bytes, ctrl_base);
            if (use_clos24_dual) {
                cache_2p[k].return_base = base;
                cache_2p[k].backend = c->backend;
                const bool same_node = (k >> 3u) == self_node;
                if (same_node) {
                    cache[k].backend = kMeshSkipTag;
                    cache_2p[k].backend = kMeshSkipTag;
                } else if (!is_mte(c->backend)) {
                    if (!registered_source(*c, z, run.regions.z.bytes)) return false;
                    if (!cache_header(*c, cache + k)) return false;
                    if (binding && *binding == kNone) *binding = k + 1u;
                    for (uint32_t w = 0u; w < 5u; ++w) cache_2p[k].header[w] = 0u;
                    cache_2p[k].local_token = mesh_out->sq->localTokenId;
                    if (!mesh_out->fill_header(*c, reinterpret_cast<__ubuf__ uint8_t*>(cache_2p[k].header),
                                               cache_2p[k].return_base, 0u)) {
                        return false;
                    }
                    if (ctrl_ok && (!run.regions.c_send_staging.bytes ||
                                    !registered_source(*c, staging, run.regions.c_send_staging.bytes)))
                        ctrl_ok = false;
                }
                cache[k].header[5] = ctrl_ok ? ctrl_base : 0u;
                cache_2p[k].header[5] = ctrl_ok ? ctrl_base : 0u;
                continue;
            }
            const bool same_node = (k >> 3u) == self_node;
            const bool is_mesh_chan = use_fullmesh && same_node && !is_mte(c->backend) &&
                has_primary_domain && c->domain_id != primary_domain;
            if (!is_mte(c->backend)) {
                if (!registered_source(*c, z, run.regions.z.bytes)) return false;
                if (is_mesh_chan) {
                    if (!mesh_out || !mesh_out->cache_header(*c, cache + k)) return false;
                    if (mesh_peer_out) {
                        if (*mesh_peer_out != kNone) return false;
                        *mesh_peer_out = k;
                    }
                    cache[k].backend = kMeshBackendTag;
                } else {
                    if (!cache_header(*c, cache + k)) return false;
                    if (binding && *binding == kNone) *binding = k + 1u;
                    if (use_fullmesh && same_node) cache[k].backend = kMeshSkipTag;
                }
                if (ctrl_ok && (!run.regions.c_send_staging.bytes ||
                                !registered_source(*c, staging, run.regions.c_send_staging.bytes)))
                    ctrl_ok = false;
            } else if (use_fullmesh && same_node) {
                cache[k].backend = kMeshSkipTag;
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
                                 uint32_t bytes, uint64_t& sequence) {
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
        return submit(sequence);
    }

    // Continue the bounded poll only after retiring a valid, available CQE.
    __aicore__ bool can_poll() const {
        return sq && !error && tail != committed && posted_cq != cq_tail;
    }
    __aicore__ bool poll_one() {
        if (!can_poll()) return false;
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

// 1-warp SIMT parallel poll of c_return_ctrl across all ranks.
__simt_vf__ __aicore__ __launch_bounds__(32) inline void vf_poll_all_ready(
    __gm__ uint32_t* ctrl_base,
    uint32_t num_ranks, uint32_t epoch, __ubuf__ uint32_t* out_ready) {
    constexpr uint32_t kSigWords = static_cast<uint32_t>(kSignalStrideBytes / sizeof(uint32_t));
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
    bool missing = false;
    for (uint32_t r = lane; r < num_ranks && !missing; r += 32u) {
        if (asc_ldcg(ctrl_base + r * kSigWords) != epoch) missing = true;
    }
    const uint32_t miss_mask = asc_ballot(missing);
    if (lane == 0u) {
        out_ready[0] = (miss_mask == 0u) ? 1u : 0u;
    }
}

// 1-warp SIMT parallel bulk store of final block_free[0..slots-1] on S0
// (replaces 76 serial uncached DDR stores with 3 parallel warp iterations).
__simt_vf__ __aicore__ __launch_bounds__(32) inline void vf_bulk_store_block_free(
    __gm__ uint32_t* free_base, uint32_t slots, uint32_t q, uint32_t r) {
    constexpr uint32_t kSigWords = static_cast<uint32_t>(kSignalStrideBytes / sizeof(uint32_t));
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
    for (uint32_t s = lane; s < slots; s += 32u) {
        asc_stcg(free_base + uint64_t{s} * kSigWords, q + (s < r ? 1u : 0u));
    }
}

// Stage 15U: 1-warp SIMT parallel sentinel tail probe across up to 64 UB-cached
// pending tokens (Pass 0 handles bits 0..31 in ~0.5-0.8 us vs ~75 us serial
// asc_load_dev). Checks shared_out tail first when has_shared != 0, then all
// routed rows; returns 64-bit ready_mask in out_ready[0..1].
#if DEEP_GEMM_COMBINE_SENTINEL_PROBE_L2_BYPASS
#define COMBINE_SENTINEL_PROBE_LOAD_U32(p) \
    __ldg<LD_L2CacheType::L2_CACHE_HINT_NOTALLOC_KEEP, L1CacheType::NON_CACHEABLE>(p)
#else
#define COMBINE_SENTINEL_PROBE_LOAD_U32(p) asc_ldcg(p)
#endif
__simt_vf__ __aicore__ __launch_bounds__(32) inline void vf_probe_sentinel_batch(
    __ubuf__ SentinelItem* cache,
    uint32_t mask_lo, uint32_t mask_hi,
    uint64_t ret_tail_base, uint64_t sh_tail_base,
    uint32_t row_stride, uint32_t has_shared,
    __ubuf__ uint32_t* out_ready) {
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
    uint32_t ready_lo = 0u, ready_hi = 0u;
    if (mask_lo != 0u) {
        bool ok = false;
        if ((mask_lo & (1u << lane)) != 0u) {
            auto* item = cache + lane;
            const uint32_t tok = item->token;
            const uint32_t cnt = item->count;
            ok = true;
            if (has_shared) {
                auto* p = reinterpret_cast<__gm__ uint32_t*>(
                    sh_tail_base + uint64_t{tok} * row_stride);
                if (static_cast<uint16_t>(COMBINE_SENTINEL_PROBE_LOAD_U32(p) >> 16u) == kCombineSentinelBF16)
                    ok = false;
            }
            if (ok) {
                for (uint32_t k = 0u; k < cnt; ++k) {
                    const uint32_t id = item->ids[k];
                    auto* p = reinterpret_cast<__gm__ uint32_t*>(
                        ret_tail_base + uint64_t{id} * row_stride);
                    if (static_cast<uint16_t>(COMBINE_SENTINEL_PROBE_LOAD_U32(p) >> 16u) == kCombineSentinelBF16) {
                        ok = false;
                        break;
                    }
                }
            }
        }
        ready_lo = asc_ballot(ok);
    }
    if (mask_hi != 0u) {
        bool ok = false;
        if ((mask_hi & (1u << lane)) != 0u) {
            auto* item = cache + (32u + lane);
            const uint32_t tok = item->token;
            const uint32_t cnt = item->count;
            ok = true;
            if (has_shared) {
                auto* p = reinterpret_cast<__gm__ uint32_t*>(
                    sh_tail_base + uint64_t{tok} * row_stride);
                if (static_cast<uint16_t>(COMBINE_SENTINEL_PROBE_LOAD_U32(p) >> 16u) == kCombineSentinelBF16)
                    ok = false;
            }
            if (ok) {
                for (uint32_t k = 0u; k < cnt; ++k) {
                    const uint32_t id = item->ids[k];
                    auto* p = reinterpret_cast<__gm__ uint32_t*>(
                        ret_tail_base + uint64_t{id} * row_stride);
                    if (static_cast<uint16_t>(COMBINE_SENTINEL_PROBE_LOAD_U32(p) >> 16u) == kCombineSentinelBF16) {
                        ok = false;
                        break;
                    }
                }
            }
        }
        ready_hi = asc_ballot(ok);
    }
    if (lane == 0u) {
        out_ready[0] = ready_lo;
        out_ready[1] = ready_hi;
    }
}
#undef COMBINE_SENTINEL_PROBE_LOAD_U32

// 1-warp SIMT parallel probe of up to kRowBatchBlocks (12) consecutive
// (plan_ready[s], g_done[s]) signal pairs via uncached asc_ldcg.
// Writes plan_ready[k] to out[k] and g_done[k] to out[16 + k].
__simt_vf__ __aicore__ __launch_bounds__(32) inline void vf_probe_ready(
    __gm__ uint32_t* plan_ready_base,
    __gm__ uint32_t* g_done_base,
    uint32_t first_slot, uint32_t slots, uint32_t count,
    __ubuf__ uint32_t* out) {
    static_assert(kRowBatchBlocks <= 16u);
    constexpr uint32_t kSigWords = static_cast<uint32_t>(kSignalStrideBytes / sizeof(uint32_t));
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
    const uint32_t k = lane & 15u;
    if (k < count) {
        uint32_t s = first_slot + k;
        if (s >= slots) s -= slots;
        const uint64_t off = uint64_t{s} * kSigWords;
        if (lane < 16u) {
            out[k] = asc_ldcg(plan_ready_base + off);
        } else {
            out[16u + k] = asc_ldcg(g_done_base + off);
        }
    }
}

// 96-thread (3-warp) SIMT parallel load of up to kRowBatchBlocks (12)
// BlockDesc structs (6 x uint32_t each) via uncached asc_ldcg, preserving
// strict coherency with st_dev writes across slot wraparound.
__simt_vf__ __aicore__ __launch_bounds__(96) inline void vf_load_block_descs(
    __gm__ uint32_t* block_desc_base,
    uint32_t first_slot, uint32_t slots, uint32_t count,
    __ubuf__ uint32_t* out) {
    static_assert(kRowBatchBlocks * 8u <= 96u && sizeof(BlockDesc) == 24u);
    constexpr uint32_t kDescWords = static_cast<uint32_t>(kBlockDescStrideBytes / sizeof(uint32_t));
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t k = tid >> 3u;
    const uint32_t field = tid & 7u;
    if (k < count && field < 6u) {
        uint32_t s = first_slot + k;
        if (s >= slots) s -= slots;
        out[k * 6u + field] = asc_ldcg(block_desc_base + uint64_t{s} * kDescWords + field);
    }
}

// 1-warp SIMT parallel out-of-order probe over up to kOooWindow (128)
// consecutive logical blocks starting at (first_slot, first_gen), skipping
// already-submitted offsets in skip0..skip3. Writes ready0..ready3 and
// any_bad to out[0..4]. When window <= 64, offsets >= 64 perform zero loads.
__simt_vf__ __aicore__ __launch_bounds__(32) inline void vf_probe_ooo_ready(
    __gm__ uint32_t* plan_ready_base,
    __gm__ uint32_t* g_done_base,
    uint32_t first_slot, uint32_t slots, uint32_t window,
    uint32_t first_gen,
    uint32_t skip0, uint32_t skip1, uint32_t skip2, uint32_t skip3,
    uint32_t gd_only,
    __ubuf__ uint32_t* out) {
    static_assert(kOooWindow == 128u);
    constexpr uint32_t kSigWords = static_cast<uint32_t>(kSignalStrideBytes / sizeof(uint32_t));
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
    bool ok0 = false, ok1 = false, ok2 = false, ok3 = false, bad = false;
    const uint32_t bit = 1u << lane;
    if (lane < window && !(skip0 & bit)) {
        uint32_t s = first_slot + lane;
        uint32_t gen = first_gen;
        if (s >= slots) { s -= slots; ++gen; }
        const uint64_t off = uint64_t{s} * kSigWords;
        const uint32_t pr = gd_only ? gen : asc_ldcg(plan_ready_base + off);
        const uint32_t gd = asc_ldcg(g_done_base + off);
        if (pr > gen || gd > pr) bad = true;
        else if (pr == gen && gd == gen) ok0 = true;
    }
    if (lane + 32u < window && !(skip1 & bit)) {
        uint32_t s = first_slot + lane + 32u;
        uint32_t gen = first_gen;
        if (s >= slots) { s -= slots; ++gen; }
        const uint64_t off = uint64_t{s} * kSigWords;
        const uint32_t pr = gd_only ? gen : asc_ldcg(plan_ready_base + off);
        const uint32_t gd = asc_ldcg(g_done_base + off);
        if (pr > gen || gd > pr) bad = true;
        else if (pr == gen && gd == gen) ok1 = true;
    }
    if (lane + 64u < window && !(skip2 & bit)) {
        uint32_t s = first_slot + lane + 64u;
        uint32_t gen = first_gen;
        if (s >= slots) { s -= slots; ++gen; }
        const uint64_t off = uint64_t{s} * kSigWords;
        const uint32_t pr = gd_only ? gen : asc_ldcg(plan_ready_base + off);
        const uint32_t gd = asc_ldcg(g_done_base + off);
        if (pr > gen || gd > pr) bad = true;
        else if (pr == gen && gd == gen) ok2 = true;
    }
    if (lane + 96u < window && !(skip3 & bit)) {
        uint32_t s = first_slot + lane + 96u;
        uint32_t gen = first_gen;
        if (s >= slots) { s -= slots; ++gen; }
        const uint64_t off = uint64_t{s} * kSigWords;
        const uint32_t pr = gd_only ? gen : asc_ldcg(plan_ready_base + off);
        const uint32_t gd = asc_ldcg(g_done_base + off);
        if (pr > gen || gd > pr) bad = true;
        else if (pr == gen && gd == gen) ok3 = true;
    }
    const uint32_t ready0 = asc_ballot(ok0);
    const uint32_t ready1 = asc_ballot(ok1);
    const uint32_t ready2 = asc_ballot(ok2);
    const uint32_t ready3 = asc_ballot(ok3);
    const uint32_t bad_mask = asc_ballot(bad);
    if (lane == 0u) {
        out[0] = ready0;
        out[1] = ready1;
        out[2] = ready2;
        out[3] = ready3;
        out[4] = bad_mask;
    }
}

// 96-thread (3-warp) SIMT parallel load of up to kRowBatchBlocks (12)
// arbitrary (out-of-order) BlockDesc structs listed in slots_in[0..count-1].
__simt_vf__ __aicore__ __launch_bounds__(96) inline void vf_load_block_descs_list(
    __gm__ uint32_t* block_desc_base,
    __ubuf__ const uint32_t* slots_in,
    uint32_t count,
    __ubuf__ uint32_t* out) {
    static_assert(kRowBatchBlocks * 8u <= 96u && sizeof(BlockDesc) == 24u);
    constexpr uint32_t kDescWords = static_cast<uint32_t>(kBlockDescStrideBytes / sizeof(uint32_t));
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t k = tid >> 3u;
    const uint32_t field = tid & 7u;
    if (k < count && field < 6u) {
        const uint32_t s = slots_in[k];
        out[k * 6u + field] = asc_ldcg(block_desc_base + uint64_t{s} * kDescWords + field);
    }
}

// 192-thread (6-warp, 1 row/thread, zero register spill) SIMT VF for batch
// route validation, URMA/MTE prefix-sum classification, and parallel 64-byte
// TileXR WRITE WQE construction with optional ORDERED_COMPLETION on the last WQE.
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
    const uint64_t return_row_stride = header->return_row_stride;
    const uint32_t num_ranks = header->num_ranks;
    const uint32_t self_rank = header->self_rank;
    const uint32_t max_tokens = header->max_tokens;
    const uint32_t num_tokens = header->num_tokens;
    const uint32_t num_topk = header->num_topk;
    const uint32_t start_head = header->start_head;
    const uint32_t uniform16 = header->uniform16 & 1u;
    const bool omit_flag = (header->uniform16 & 2u) != 0u;
    const bool ro_all = (header->uniform16 & 4u) != 0u;
    const bool omit_clos_cqe = (header->uniform16 & 8u) != 0u;
    const uint64_t z_base = header->z_base;
    const uint64_t z_bytes = header->z_bytes;
    const uint64_t self_return_base = header->self_return_base;
    const uint64_t return_bytes = header->return_bytes;
    const uint64_t return_bank_off = header->return_bank_offset;
    const uint64_t shared_out_base = header->shared_out_base;
    const uint64_t shared_out_bytes = header->shared_out_bytes;
    const uint64_t max_return_id = header->max_return_id;
    const uint32_t shared_atomic_y = header->shared_atomic_y;

    uint32_t is_urma = 0u;
    uint32_t is_mte = 0u;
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
            const uint64_t offset = shared
                ? (uint64_t{token} * (shared_atomic_y ? row_bytes : return_row_stride))
                : (uint64_t{return_id} * return_row_stride);
            const uint64_t dst_cap = shared ? shared_out_bytes : return_bytes;
            if (z_offset > z_bytes || row_bytes > z_bytes - z_offset ||
                offset > dst_cap || row_bytes > dst_cap - offset) {
                local_bad = 1u;
            } else {
                src = z_base + z_offset;
                if (shared) {
                    dst = (shared_out_base + offset) | uint64_t{shared_atomic_y};
                    is_mte = 1u;
                } else if (src_rank == self_rank) {
                    dst = self_return_base + offset;
                    is_mte = 1u;
                } else {
                    const auto* peer = peers + src_rank;
                    dst = peer->return_base + return_bank_off + offset;
                    const uint32_t backend = peer->backend;
                    if (backend == kMeshSkipTag || backend == kMeshBackendTag) {
                        // Owned by the peer's dedicated FullMesh worker (simt_build_mesh_batch_vf).
                    } else if (backend == static_cast<uint32_t>(CommBackend::kMte) ||
                               backend == static_cast<uint32_t>(CommBackend::kLocalCopy)) {
                        is_mte = 1u;
                    } else {
                        is_urma = 1u;
                    }
                }
            }
        }
    }

    // Two-level prefix sum across 6 warps (192 threads) for URMA, MTE, and bad_route.
    uint32_t warp_incl = is_urma;
    uint32_t warp_mte_incl = is_mte;
    uint32_t warp_bad_incl = local_bad;
    #pragma unroll
    for (uint32_t delta = 1u; delta < 32u; delta <<= 1u) {
        const uint32_t prev_u = asc_shfl_up(warp_incl, delta);
        const uint32_t prev_m = asc_shfl_up(warp_mte_incl, delta);
        const uint32_t prev_b = asc_shfl_up(warp_bad_incl, delta);
        if (lane >= delta) {
            warp_incl += prev_u;
            warp_mte_incl += prev_m;
            warp_bad_incl += prev_b;
        }
    }
    const uint32_t prev_lane_incl = asc_shfl_up(warp_incl, 1u);
    const uint32_t prev_lane_mte = asc_shfl_up(warp_mte_incl, 1u);
    __ubuf__ uint32_t* warp_sums = urma_prefix + kSimtMaxRows;
    __ubuf__ uint32_t* warp_mte_sums = warp_sums + 8u;
    __ubuf__ uint32_t* warp_bad = warp_sums + 16u;
    __ubuf__ uint32_t* warp_offsets = warp_sums + 24u;
    __ubuf__ uint32_t* warp_mte_offsets = warp_sums + 32u;
    __ubuf__ uint32_t* summary = warp_sums + 40u;
    if (lane == 31u) {
        warp_sums[warp] = warp_incl;
        warp_mte_sums[warp] = warp_mte_incl;
        warp_bad[warp] = warp_bad_incl;
    }
    asc_syncthreads();

    if (warp == 0u) {
        uint32_t ws = lane < kSimtWarps ? warp_sums[lane] : 0u;
        uint32_t wm = lane < kSimtWarps ? warp_mte_sums[lane] : 0u;
        uint32_t wb = lane < kSimtWarps ? warp_bad[lane] : 0u;
        #pragma unroll
        for (uint32_t delta = 1u; delta < 8u; delta <<= 1u) {
            const uint32_t pu = asc_shfl_up(ws, delta);
            const uint32_t pm = asc_shfl_up(wm, delta);
            const uint32_t pb = asc_shfl_up(wb, delta);
            if (lane >= delta) { ws += pu; wm += pm; wb += pb; }
        }
        const uint32_t prev_ws = asc_shfl_up(ws, 1u);
        const uint32_t prev_wm = asc_shfl_up(wm, 1u);
        if (lane < kSimtWarps) {
            warp_offsets[lane] = lane ? prev_ws : 0u;
            warp_mte_offsets[lane] = lane ? prev_wm : 0u;
        }
        if (lane == kSimtWarps - 1u) {
            summary[0] = ws;
            summary[1] = wb;
            summary[2] = wm;
        }
    }
    asc_syncthreads();

    if (summary[1]) {
        if (tid == 0u) header->bad_flag = 1u;
        return;
    }
    const uint32_t total_urma = summary[0];
    const uint32_t total_mte = summary[2];
    constexpr uint32_t kSqDepth = TileXR::TILEXR_UDMA_SQ_BB_COUNT;
    constexpr uint64_t kPosMask = 0x8000ffffull;

    uint32_t m_end = 0u;
    if (tid < total_rows) {
        uint32_t u = warp_offsets[warp] + (lane ? prev_lane_incl : 0u);
        const uint32_t m_pos = warp_mte_offsets[warp] + (lane ? prev_lane_mte : 0u);
        m_end = m_pos + is_mte;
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
            if (!omit_flag) {
                if (u == total_urma && !omit_clos_cqe) {
                    reinterpret_cast<__ubuf__ TileXR::UDMASqeCtx*>(wqe_bytes)->flag =
                        TileXR::TILEXR_UDMA_SQE_FLAG_ORDERED_COMPLETION;
                } else if (ro_all) {
                    reinterpret_cast<__ubuf__ TileXR::UDMASqeCtx*>(wqe_bytes)->flag =
                        Queue::kRelaxOrderFlag;
                }
            }
        } else if (is_mte) {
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
    if (omit_flag) {
        asc_syncthreads();
        if (tid < total_rows) urma_prefix[tid] = m_end;
        asc_syncthreads();
        if (tid < block_count) {
            const uint32_t start_row = header->row_prefix[tid];
            const uint32_t end_row = header->row_prefix[tid + 1u];
            const uint32_t before = start_row ? urma_prefix[start_row - 1u] : 0u;
            const uint32_t after = end_row ? urma_prefix[end_row - 1u] : 0u;
            header->block_mte_end[tid] = after > before ? after : 0u;
        }
    }
    if (tid == 0u) {
        header->bad_flag = 0u;
        header->urma_count = total_urma;
        header->mte_count = total_mte;
    }
}

// 32-thread (1-warp) SIMT VF for dedicated 7x1 FullMesh QP owners (workers 8..14
// under kFlagCombineFullmesh7x1). Uses asc_ballot + __popc with zero syncthreads
// and zero UB scratch, skipping empty 32-row chunks in 1 ballot (~50% of chunks
// on EP64) while packing 64B FullMesh WRITE WQEs into mesh_wqe_out.
__simt_vf__ __aicore__ __launch_bounds__(32) inline void simt_build_mesh_batch_vf(
    __ubuf__ SimtBatchHeader* header,
    __ubuf__ const uint8_t* mesh_rows,
    __ubuf__ const CachedPeer* peers,
    __ubuf__ uint8_t* mesh_wqe_out) {
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
    const uint32_t lower = (1u << lane) - 1u;
    const uint32_t block_count = header->block_count;
    const uint32_t mesh_peer = header->mesh_peer;
    const uint32_t row_bytes = header->row_bytes;
    const uint64_t return_row_stride = header->return_row_stride;
    const uint32_t max_tokens = header->max_tokens;
    const uint32_t num_topk = header->num_topk;
    const uint32_t mesh_start_head = header->mesh_start_head;
    const uint64_t z_base = header->z_base;
    const uint64_t z_bytes = header->z_bytes;
    const uint64_t return_bytes = header->return_bytes;
    const uint64_t return_bank_off = header->return_bank_offset;
    const uint64_t max_return_id = header->max_return_id;

    const auto* peer = peers + mesh_peer;
    const bool mesh_ro_all = (header->uniform16 & 4u) != 0u;
    const bool omit_mesh_cqe = (header->uniform16 & 16u) != 0u;
    const bool mesh_omit_flag = (header->uniform16 & 2u) != 0u;
    constexpr uint32_t kSqDepth = TileXR::TILEXR_UDMA_SQ_BB_COUNT;
    constexpr uint64_t kPosMask = 0x8000ffffull;
    const uint64_t hdr0_base = peer->header[0] & ~kPosMask;
    const uint64_t hdr1 = peer->header[1];
    const uint64_t hdr2 = peer->header[2];
    const uint64_t hdr3 = peer->header[3];
    const uint64_t hdr4 = peer->header[4];
    const uint64_t peer_ret_base = peer->return_base + return_bank_off;
    const uint64_t sge_w6 = (uint64_t{peer->local_token} << 32u) | row_bytes;

    uint32_t mesh_total = 0u;
    bool any_bad = false;
    bool overflow = false;

    for (uint32_t k = 0u; k < block_count; ++k) {
        if (header->kind[k] != 0u) {
            if (lane == 0u) header->block_mesh_end[k] = 0u;
            continue;
        }
        const uint32_t full_valid = header->full_valid[k];
        const uint64_t slot_base = uint64_t{header->slot[k]} * kBlockM;
        auto* rows = reinterpret_cast<__ubuf__ const RowDesc*>(
            mesh_rows + header->mesh_ub_offset[k]);
        uint32_t blk_cnt = 0u;
        for (uint32_t base = 0u; base < full_valid; base += 32u) {
            const uint32_t m = base + lane;
            const bool match = (m < full_valid) && (rows[m].src_rank == mesh_peer);
            const uint32_t mask = asc_ballot(match);
            if (!mask) continue;
            const uint32_t n_match = __popc(mask);
            if (mesh_total + n_match > kSimtMaxRows) { overflow = true; break; }
            bool local_bad = false;
            if (match) {
                const uint32_t token = rows[m].token;
                const uint32_t topk_pos = rows[m].topk_pos;
                const uint32_t return_id = rows[m].return_id;
                const uint64_t z_offset = (slot_base + m) * row_bytes;
                const uint64_t offset = uint64_t{return_id} * return_row_stride;
                if (token >= max_tokens || topk_pos >= num_topk || return_id >= max_return_id ||
                    z_offset > z_bytes || row_bytes > z_bytes - z_offset ||
                    offset > return_bytes || row_bytes > return_bytes - offset) {
                    local_bad = true;
                } else {
                    const uint32_t idx = mesh_total + __popc(mask & lower);
                    auto* w = reinterpret_cast<__ubuf__ uint64_t*>(
                        mesh_wqe_out + idx * Queue::kWqeBytes);
                    const uint32_t seq_head = mesh_start_head + idx;
                    const uint64_t owner = static_cast<uint64_t>((seq_head & kSqDepth) == 0u) << 31u;
                    w[0] = hdr0_base | owner | (seq_head & (kSqDepth - 1u));
                    w[1] = hdr1;
                    w[2] = hdr2;
                    w[3] = hdr3;
                    w[4] = hdr4;
                    w[5] = peer_ret_base + offset;
                    w[6] = sge_w6;
                    w[7] = z_base + z_offset;
                    if (mesh_ro_all && !mesh_omit_flag) {
                        reinterpret_cast<__ubuf__ TileXR::UDMASqeCtx*>(
                            mesh_wqe_out + idx * Queue::kWqeBytes)->flag = Queue::kRelaxOrderFlag;
                    }
                }
            }
            if (asc_ballot(local_bad)) { any_bad = true; break; }
            mesh_total += n_match;
            blk_cnt += n_match;
        }
        if (any_bad || overflow) break;
        if (lane == 0u) header->block_mesh_end[k] = blk_cnt ? mesh_total : 0u;
    }

    if (any_bad) {
        if (lane == 0u) header->bad_flag = 1u;
        return;
    }
    if (overflow) {
        if (lane == 0u) header->mesh_overflow = 1u;
        return;
    }
    if (lane == 0u) {
        if (mesh_total && !mesh_omit_flag && !omit_mesh_cqe) {
            reinterpret_cast<__ubuf__ TileXR::UDMASqeCtx*>(
                mesh_wqe_out + (mesh_total - 1u) * Queue::kWqeBytes)->flag =
                TileXR::TILEXR_UDMA_SQE_FLAG_ORDERED_COMPLETION;
        }
        header->mesh_count = mesh_total;
        header->mesh_overflow = 0u;
    }
}

// 32-thread (1-warp) SIMT VF for Token-Slot 24-QP dual-CLOS workers (NonFM_S
// [1..7, 15]). Scans only the worker's compact slice (10 rows/block) from
// kRowCacheOffset with zero syncthreads and zero UB scratch, routing:
//   - local_i < header->full_valid[k] (6 rows) -> primary 6p CLOS (peers -> clos_wqe_out)
//   - local_i >= header->full_valid[k] (4 rows) -> secondary 2p CLOS (peers_2p -> mesh_wqe_out)
//   - self_rank / shared block -> local MTE (mte_jobs)
//   - kMeshSkipTag (same-node peers owned by FM_S) -> skipped
__simt_vf__ __aicore__ __launch_bounds__(32) inline void simt_build_clos24_slice_vf(
    __ubuf__ SimtBatchHeader* header,
    __ubuf__ const uint8_t* row_cache,
    __ubuf__ const CachedPeer* peers,
    __ubuf__ const CachedPeer* peers_2p,
    __ubuf__ SimtMteJob* mte_jobs,
    __ubuf__ uint8_t* clos_wqe_out,
    __ubuf__ uint8_t* mesh_wqe_out,
    uint32_t max_clos,
    uint32_t max_mesh,
    uint32_t max_mte) {
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
    const uint32_t lower = (1u << lane) - 1u;
    const uint32_t block_count = header->block_count;
    const uint32_t row_bytes = header->row_bytes;
    const uint64_t return_row_stride = header->return_row_stride;
    const uint32_t num_ranks = header->num_ranks;
    const uint32_t self_rank = header->self_rank;
    const uint32_t max_tokens = header->max_tokens;
    const uint32_t num_tokens = header->num_tokens;
    const uint32_t num_topk = header->num_topk;
    const uint32_t clos_start_head = header->start_head;
    const uint32_t mesh_start_head = header->mesh_start_head;
    const bool omit_flag = (header->uniform16 & 2u) != 0u;
    const bool ro_all = (header->uniform16 & 4u) != 0u;
    const bool omit_clos_cqe = (header->uniform16 & 8u) != 0u;
    const bool omit_mesh_cqe = (header->uniform16 & 16u) != 0u;
    const uint64_t z_base = header->z_base;
    const uint64_t z_bytes = header->z_bytes;
    const uint64_t self_return_base = header->self_return_base;
    const uint64_t return_bytes = header->return_bytes;
    const uint64_t return_bank_off = header->return_bank_offset;
    const uint64_t shared_out_base = header->shared_out_base;
    const uint64_t shared_out_bytes = header->shared_out_bytes;
    const uint64_t max_return_id = header->max_return_id;
    const uint32_t shared_atomic_y = header->shared_atomic_y;

    constexpr uint32_t kSqDepth = TileXR::TILEXR_UDMA_SQ_BB_COUNT;
    constexpr uint64_t kPosMask = 0x8000ffffull;

    uint32_t clos_total = 0u;
    uint32_t mesh_total = 0u;
    uint32_t mte_total = 0u;
    bool any_bad = false;
    bool overflow = false;

    for (uint32_t k = 0u; k < block_count; ++k) {
        const bool shared = header->kind[k] != 0u;
        const uint32_t seg_begin = header->begin[k];
        const uint32_t seg_len = header->row_prefix[k + 1u] - header->row_prefix[k];
        const uint32_t split_6p = shared ? seg_len : header->full_valid[k];
        const uint64_t slot_base = uint64_t{header->slot[k]} * kBlockM;
        auto* rows = reinterpret_cast<__ubuf__ const RowDesc*>(row_cache + header->ub_offset[k]);
        uint32_t blk_clos = 0u, blk_mesh = 0u, blk_mte = 0u;

        for (uint32_t base = 0u; base < seg_len; base += 32u) {
            const uint32_t local_i = base + lane;
            const bool active = local_i < seg_len;
            const uint32_t m = seg_begin + local_i;
            bool is_clos = false;
            bool is_mesh = false;
            bool is_mte = false;
            bool local_bad = false;
            uint32_t src_rank = 0u;
            uint64_t src = 0u;
            uint64_t dst = 0u;

            if (active) {
                src_rank = rows[local_i].src_rank;
                const uint32_t token = rows[local_i].token;
                const uint32_t topk_pos = rows[local_i].topk_pos;
                const uint32_t return_id = rows[local_i].return_id;
                const bool bad_route = src_rank >= num_ranks || token >= max_tokens ||
                    (src_rank == self_rank && token >= num_tokens) ||
                    (shared ? (src_rank != self_rank || topk_pos != kNone || return_id != kNone)
                            : (topk_pos >= num_topk || return_id >= max_return_id));
                if (bad_route) {
                    local_bad = true;
                } else {
                    const uint64_t z_offset = (slot_base + m) * row_bytes;
                    const uint64_t offset = shared
                        ? (uint64_t{token} * (shared_atomic_y ? row_bytes : return_row_stride))
                        : (uint64_t{return_id} * return_row_stride);
                    const uint64_t dst_cap = shared ? shared_out_bytes : return_bytes;
                    if (z_offset > z_bytes || row_bytes > z_bytes - z_offset ||
                        offset > dst_cap || row_bytes > dst_cap - offset) {
                        local_bad = true;
                    } else {
                        src = z_base + z_offset;
                        if (shared) {
                            dst = (shared_out_base + offset) | uint64_t{shared_atomic_y};
                            is_mte = true;
                        } else if (src_rank == self_rank) {
                            dst = self_return_base + offset;
                            is_mte = true;
                        } else {
                            const auto* peer = peers + src_rank;
                            dst = peer->return_base + return_bank_off + offset;
                            const uint32_t bk = peer->backend;
                            if (bk == kMeshSkipTag || bk == kMeshBackendTag) {
                                // Owned by FM_S worker.
                            } else if (bk == static_cast<uint32_t>(CommBackend::kMte) ||
                                       bk == static_cast<uint32_t>(CommBackend::kLocalCopy)) {
                                is_mte = true;
                            } else if (local_i < split_6p) {
                                is_clos = true;
                            } else {
                                is_mesh = true;
                            }
                        }
                    }
                }
            }

            if (asc_ballot(local_bad)) { any_bad = true; break; }
            const uint32_t clos_mask = asc_ballot(is_clos);
            const uint32_t mesh_mask = asc_ballot(is_mesh);
            const uint32_t mte_mask = asc_ballot(is_mte);

            if (clos_mask) {
                const uint32_t n_c = __popc(clos_mask);
                if (clos_total + n_c > max_clos) { overflow = true; break; }
                if (is_clos) {
                    const uint32_t idx = clos_total + __popc(clos_mask & lower);
                    const auto* peer = peers + src_rank;
                    auto* wqe_bytes = clos_wqe_out + idx * Queue::kWqeBytes;
                    auto* w = reinterpret_cast<__ubuf__ uint64_t*>(wqe_bytes);
                    const uint32_t seq_head = clos_start_head + idx;
                    const uint64_t owner = static_cast<uint64_t>((seq_head & kSqDepth) == 0u) << 31u;
                    w[0] = (peer->header[0] & ~kPosMask) | owner | (seq_head & (kSqDepth - 1u));
                    w[1] = peer->header[1];
                    w[2] = peer->header[2];
                    w[3] = peer->header[3];
                    w[4] = peer->header[4];
                    w[5] = dst;
                    w[6] = (uint64_t{peer->local_token} << 32u) | row_bytes;
                    w[7] = src;
                    if (ro_all && !omit_flag) {
                        reinterpret_cast<__ubuf__ TileXR::UDMASqeCtx*>(wqe_bytes)->flag =
                            Queue::kRelaxOrderFlag;
                    }
                }
                clos_total += n_c;
                blk_clos += n_c;
            }
            if (mesh_mask) {
                const uint32_t n_m = __popc(mesh_mask);
                if (mesh_total + n_m > max_mesh) { overflow = true; break; }
                if (is_mesh) {
                    const uint32_t idx = mesh_total + __popc(mesh_mask & lower);
                    const auto* peer = peers_2p + src_rank;
                    auto* wqe_bytes = mesh_wqe_out + idx * Queue::kWqeBytes;
                    auto* w = reinterpret_cast<__ubuf__ uint64_t*>(wqe_bytes);
                    const uint32_t seq_head = mesh_start_head + idx;
                    const uint64_t owner = static_cast<uint64_t>((seq_head & kSqDepth) == 0u) << 31u;
                    w[0] = (peer->header[0] & ~kPosMask) | owner | (seq_head & (kSqDepth - 1u));
                    w[1] = peer->header[1];
                    w[2] = peer->header[2];
                    w[3] = peer->header[3];
                    w[4] = peer->header[4];
                    w[5] = dst;
                    w[6] = (uint64_t{peer->local_token} << 32u) | row_bytes;
                    w[7] = src;
                    if (ro_all && !omit_flag) {
                        reinterpret_cast<__ubuf__ TileXR::UDMASqeCtx*>(wqe_bytes)->flag =
                            Queue::kRelaxOrderFlag;
                    }
                }
                mesh_total += n_m;
                blk_mesh += n_m;
            }
            if (mte_mask) {
                const uint32_t n_t = __popc(mte_mask);
                if (mte_total + n_t > max_mte) { overflow = true; break; }
                if (is_mte) {
                    const uint32_t idx = mte_total + __popc(mte_mask & lower);
                    mte_jobs[idx].src = src;
                    mte_jobs[idx].dst = dst;
                }
                mte_total += n_t;
                blk_mte += n_t;
            }
        }
        if (any_bad || overflow) break;
        if (lane == 0u) {
            header->block_urma_end[k] = blk_clos ? clos_total : 0u;
            header->block_mesh_end[k] = blk_mesh ? mesh_total : 0u;
            header->block_mte_end[k] = blk_mte ? mte_total : 0u;
        }
    }

    if (any_bad) {
        if (lane == 0u) header->bad_flag = 1u;
        return;
    }
    if (overflow) {
        if (lane == 0u) header->mesh_overflow = 1u;
        return;
    }
    if (lane == 0u) {
        if (!omit_flag) {
            if (clos_total && !omit_clos_cqe) {
                reinterpret_cast<__ubuf__ TileXR::UDMASqeCtx*>(
                    clos_wqe_out + (clos_total - 1u) * Queue::kWqeBytes)->flag =
                    TileXR::TILEXR_UDMA_SQE_FLAG_ORDERED_COMPLETION;
            }
            if (mesh_total && !omit_mesh_cqe) {
                reinterpret_cast<__ubuf__ TileXR::UDMASqeCtx*>(
                    mesh_wqe_out + (mesh_total - 1u) * Queue::kWqeBytes)->flag =
                    TileXR::TILEXR_UDMA_SQE_FLAG_ORDERED_COMPLETION;
            }
        }
        header->bad_flag = 0u;
        header->mesh_overflow = 0u;
        header->urma_count = clos_total;
        header->mesh_count = mesh_total;
        header->mte_count = mte_total;
    }
}

// 32-thread (1-warp) SIMT VF for Dispatch-style (peer, e_local) 2D Full-24 CLOS
// (all 16 Send workers: S0, FM_S [8..14], NonFM_S [1..7, 15]).
// Scans full [0, full_valid) rows of each routed block from mesh_rows:
//   - shared / self_rank in [seg_begin, seg_end) -> local MTE (mte_jobs)
//   - same-node peer with kMeshBackendTag (FM_S) -> FullMesh (mesh_wqe_out via peers)
//   - cross-node peer routed by clos24_2d_route(self, src_rank, e_local) to this worker:
//       * is_2p == 0 -> primary 6p CLOS (clos_wqe_out via peers)
//       * is_2p == 1 -> secondary 2p CLOS (mesh_wqe_out via peers_2p)
__simt_vf__ __aicore__ __launch_bounds__(32) inline void simt_build_clos24_2d_vf(
    __ubuf__ SimtBatchHeader* header,
    __ubuf__ const uint8_t* row_cache,
    __ubuf__ const CachedPeer* peers,
    __ubuf__ const CachedPeer* peers_2p,
    __ubuf__ SimtMteJob* mte_jobs,
    __ubuf__ uint8_t* clos_wqe_out,
    __ubuf__ uint8_t* mesh_wqe_out,
    uint32_t worker_id,
    uint32_t max_clos,
    uint32_t max_mesh,
    uint32_t max_mte) {
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
    const uint32_t lower = (1u << lane) - 1u;
    const uint32_t block_count = header->block_count;
    const uint32_t row_bytes = header->row_bytes;
    const uint64_t return_row_stride = header->return_row_stride;
    const uint32_t num_ranks = header->num_ranks;
    const uint32_t self_rank = header->self_rank;
    const uint32_t self_node = self_rank >> 3u;
    const uint32_t max_tokens = header->max_tokens;
    const uint32_t num_tokens = header->num_tokens;
    const uint32_t num_topk = header->num_topk;
    const uint32_t clos_start_head = header->start_head;
    const uint32_t mesh_start_head = header->mesh_start_head;
    const bool omit_flag = (header->uniform16 & 2u) != 0u;
    const bool ro_all = (header->uniform16 & 4u) != 0u;
    const bool omit_clos_cqe = (header->uniform16 & 8u) != 0u;
    const bool omit_mesh_cqe = (header->uniform16 & 16u) != 0u;
    const uint64_t z_base = header->z_base;
    const uint64_t z_bytes = header->z_bytes;
    const uint64_t self_return_base = header->self_return_base;
    const uint64_t return_bytes = header->return_bytes;
    const uint64_t return_bank_off = header->return_bank_offset;
    const uint64_t shared_out_base = header->shared_out_base;
    const uint64_t shared_out_bytes = header->shared_out_bytes;
    const uint64_t max_return_id = header->max_return_id;
    const uint32_t shared_atomic_y = header->shared_atomic_y;

    constexpr uint32_t kSqDepth = TileXR::TILEXR_UDMA_SQ_BB_COUNT;
    constexpr uint64_t kPosMask = 0x8000ffffull;

    uint32_t clos_total = 0u;
    uint32_t mesh_total = 0u;
    uint32_t mte_total = 0u;
    bool any_bad = false;
    bool overflow = false;

    for (uint32_t k = 0u; k < block_count; ++k) {
        const bool shared = header->kind[k] != 0u;
        const uint32_t seg_begin = header->begin[k];
        const uint32_t seg_len = header->row_prefix[k + 1u] - header->row_prefix[k];
        const uint32_t seg_end = seg_begin + seg_len;
        const uint32_t fv_packed = header->full_valid[k];
        const uint32_t e_local = fv_packed >> 16u;
        const uint32_t n_rows = shared ? seg_len : (fv_packed & 0xffffu);
        const uint64_t slot_base = uint64_t{header->slot[k]} * kBlockM;
        auto* rows = reinterpret_cast<__ubuf__ const RowDesc*>(
            row_cache + (shared ? header->ub_offset[k] : header->mesh_ub_offset[k]));
        uint32_t blk_clos = 0u, blk_mesh = 0u, blk_mte = 0u;

        for (uint32_t base = 0u; base < n_rows; base += 32u) {
            const uint32_t local_i = base + lane;
            const bool active = local_i < n_rows;
            const uint32_t m = shared ? (seg_begin + local_i) : local_i;
            bool is_clos = false;
            bool is_mesh = false;
            bool is_mte = false;
            bool local_bad = false;
            uint32_t src_rank = 0u;
            uint64_t src = 0u;
            uint64_t dst = 0u;

            if (active) {
                src_rank = rows[local_i].src_rank;
                if (src_rank >= num_ranks) {
                    local_bad = true;
                } else if (shared) {
                    is_mte = true;
                } else if (src_rank == self_rank) {
                    if (m >= seg_begin && m < seg_end) is_mte = true;
                } else if ((src_rank >> 3u) == self_node) {
                    if (peers[src_rank].backend == kMeshBackendTag) is_mesh = true;
                } else {
                    const auto rt = clos24_2d_route_simt(self_rank, src_rank, e_local);
                    if (rt.worker == worker_id) {
                        const uint32_t bk = peers[src_rank].backend;
                        if (bk == static_cast<uint32_t>(CommBackend::kMte) ||
                            bk == static_cast<uint32_t>(CommBackend::kLocalCopy)) {
                            is_mte = true;
                        } else if (rt.is_2p != 0u) {
                            is_mesh = true;
                        } else {
                            is_clos = true;
                        }
                    }
                }
                if (is_clos || is_mesh || is_mte) {
                    const uint32_t token = rows[local_i].token;
                    const uint32_t topk_pos = rows[local_i].topk_pos;
                    const uint32_t return_id = rows[local_i].return_id;
                    const bool bad_route = token >= max_tokens ||
                        (src_rank == self_rank && token >= num_tokens) ||
                        (shared ? (src_rank != self_rank || topk_pos != kNone || return_id != kNone)
                                : (topk_pos >= num_topk || return_id >= max_return_id));
                    if (bad_route) {
                        local_bad = true;
                    } else {
                        const uint64_t z_offset = (slot_base + m) * row_bytes;
                        const uint64_t offset = shared
                            ? (uint64_t{token} * (shared_atomic_y ? row_bytes : return_row_stride))
                            : (uint64_t{return_id} * return_row_stride);
                        const uint64_t dst_cap = shared ? shared_out_bytes : return_bytes;
                        if (z_offset > z_bytes || row_bytes > z_bytes - z_offset ||
                            offset > dst_cap || row_bytes > dst_cap - offset) {
                            local_bad = true;
                        } else {
                            src = z_base + z_offset;
                            if (shared) {
                                dst = (shared_out_base + offset) | uint64_t{shared_atomic_y};
                            } else if (src_rank == self_rank) {
                                dst = self_return_base + offset;
                            } else {
                                dst = peers[src_rank].return_base + return_bank_off + offset;
                            }
                        }
                    }
                }
            }

            if (asc_ballot(local_bad)) { any_bad = true; break; }
            const uint32_t clos_mask = asc_ballot(is_clos);
            const uint32_t mesh_mask = asc_ballot(is_mesh);
            const uint32_t mte_mask = asc_ballot(is_mte);

            if (clos_mask) {
                const uint32_t n_c = __popc(clos_mask);
                if (clos_total + n_c > max_clos) { overflow = true; break; }
                if (is_clos) {
                    const uint32_t idx = clos_total + __popc(clos_mask & lower);
                    const auto* peer = peers + src_rank;
                    auto* wqe_bytes = clos_wqe_out + idx * Queue::kWqeBytes;
                    auto* w = reinterpret_cast<__ubuf__ uint64_t*>(wqe_bytes);
                    const uint32_t seq_head = clos_start_head + idx;
                    const uint64_t owner = static_cast<uint64_t>((seq_head & kSqDepth) == 0u) << 31u;
                    w[0] = (peer->header[0] & ~kPosMask) | owner | (seq_head & (kSqDepth - 1u));
                    w[1] = peer->header[1];
                    w[2] = peer->header[2];
                    w[3] = peer->header[3];
                    w[4] = peer->header[4];
                    w[5] = dst;
                    w[6] = (uint64_t{peer->local_token} << 32u) | row_bytes;
                    w[7] = src;
                    if (ro_all && !omit_flag) {
                        reinterpret_cast<__ubuf__ TileXR::UDMASqeCtx*>(wqe_bytes)->flag =
                            Queue::kRelaxOrderFlag;
                    }
                }
                clos_total += n_c;
                blk_clos += n_c;
            }
            if (mesh_mask) {
                const uint32_t n_m = __popc(mesh_mask);
                if (mesh_total + n_m > max_mesh) { overflow = true; break; }
                if (is_mesh) {
                    const uint32_t idx = mesh_total + __popc(mesh_mask & lower);
                    const auto* peer = (peers_2p != nullptr) ? (peers_2p + src_rank) : (peers + src_rank);
                    auto* wqe_bytes = mesh_wqe_out + idx * Queue::kWqeBytes;
                    auto* w = reinterpret_cast<__ubuf__ uint64_t*>(wqe_bytes);
                    const uint32_t seq_head = mesh_start_head + idx;
                    const uint64_t owner = static_cast<uint64_t>((seq_head & kSqDepth) == 0u) << 31u;
                    w[0] = (peer->header[0] & ~kPosMask) | owner | (seq_head & (kSqDepth - 1u));
                    w[1] = peer->header[1];
                    w[2] = peer->header[2];
                    w[3] = peer->header[3];
                    w[4] = peer->header[4];
                    w[5] = dst;
                    w[6] = (uint64_t{peer->local_token} << 32u) | row_bytes;
                    w[7] = src;
                    if (ro_all && !omit_flag) {
                        reinterpret_cast<__ubuf__ TileXR::UDMASqeCtx*>(wqe_bytes)->flag =
                            Queue::kRelaxOrderFlag;
                    }
                }
                mesh_total += n_m;
                blk_mesh += n_m;
            }
            if (mte_mask) {
                const uint32_t n_t = __popc(mte_mask);
                if (mte_total + n_t > max_mte) { overflow = true; break; }
                if (is_mte) {
                    const uint32_t idx = mte_total + __popc(mte_mask & lower);
                    mte_jobs[idx].src = src;
                    mte_jobs[idx].dst = dst;
                }
                mte_total += n_t;
                blk_mte += n_t;
            }
        }
        if (any_bad || overflow) break;
        if (lane == 0u) {
            header->block_urma_end[k] = blk_clos ? clos_total : 0u;
            header->block_mesh_end[k] = blk_mesh ? mesh_total : 0u;
            header->block_mte_end[k] = blk_mte ? mte_total : 0u;
        }
    }

    if (any_bad) {
        if (lane == 0u) header->bad_flag = 1u;
        return;
    }
    if (overflow) {
        if (lane == 0u) header->mesh_overflow = 1u;
        return;
    }
    if (lane == 0u) {
        if (!omit_flag) {
            if (clos_total && !omit_clos_cqe) {
                reinterpret_cast<__ubuf__ TileXR::UDMASqeCtx*>(
                    clos_wqe_out + (clos_total - 1u) * Queue::kWqeBytes)->flag =
                    TileXR::TILEXR_UDMA_SQE_FLAG_ORDERED_COMPLETION;
            }
            if (mesh_total && !omit_mesh_cqe) {
                reinterpret_cast<__ubuf__ TileXR::UDMASqeCtx*>(
                    mesh_wqe_out + (mesh_total - 1u) * Queue::kWqeBytes)->flag =
                    TileXR::TILEXR_UDMA_SQE_FLAG_ORDERED_COMPLETION;
            }
        }
        header->bad_flag = 0u;
        header->mesh_overflow = 0u;
        header->urma_count = clos_total;
        header->mesh_count = mesh_total;
        header->mte_count = mte_total;
    }
}

// 192-thread (6-warp, 0 syncthreads, 0 GM loads) SIMT VF that packs up to
// kRowBatchBlocks (12) prebuilt CLOS + FullMesh WQE slices from UB cache into
// contiguous simt_wqe_out / simt_mesh_wqe_out, patching w[0] (seq_head + owner)
// and applying per-queue base/last SQE flags (0x01 RO / 0x22 SO|CQE).
__simt_vf__ __aicore__ __launch_bounds__(kSimtThreads) inline void simt_pack_prebuilt_batch_vf(
    __ubuf__ const PrebuiltPackHeader* hdr,
    __ubuf__ const uint8_t* clos_cache,
    __ubuf__ const uint8_t* mesh_cache,
    __ubuf__ uint8_t* clos_out,
    __ubuf__ uint8_t* mesh_out) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    constexpr uint32_t kSqDepth = TileXR::TILEXR_UDMA_SQ_BB_COUNT;
    constexpr uint64_t kPosMask = 0x8000ffffull;

    const uint32_t clos_total = hdr->clos_total;
    if (tid < clos_total) {
        const uint32_t nblk = hdr->block_count;
        uint32_t k = 0u;
        for (; k + 1u < nblk; ++k) {
            if (tid < hdr->clos_prefix[k + 1u]) break;
        }
        const uint32_t src_idx = hdr->clos_src_off[k] + (tid - hdr->clos_prefix[k]);
        auto* s = reinterpret_cast<__ubuf__ const uint64_t*>(clos_cache + src_idx * Queue::kWqeBytes);
        auto* dst_bytes = clos_out + tid * Queue::kWqeBytes;
        auto* d = reinterpret_cast<__ubuf__ uint64_t*>(dst_bytes);
        const uint32_t seq_head = hdr->clos_start_head + tid;
        const uint64_t owner = static_cast<uint64_t>((seq_head & kSqDepth) == 0u) << 31u;
        d[0] = (s[0] & ~kPosMask) | owner | (seq_head & (kSqDepth - 1u));
        d[1] = s[1]; d[2] = s[2]; d[3] = s[3];
        d[4] = s[4]; d[5] = s[5]; d[6] = s[6]; d[7] = s[7];
        const uint32_t f = (tid + 1u == clos_total) ? hdr->clos_last_flag : hdr->clos_base_flag;
        if (f) reinterpret_cast<__ubuf__ TileXR::UDMASqeCtx*>(dst_bytes)->flag = f;
    }

    const uint32_t mesh_total = hdr->mesh_total;
    if (tid < mesh_total) {
        const uint32_t nblk = hdr->block_count;
        uint32_t k = 0u;
        for (; k + 1u < nblk; ++k) {
            if (tid < hdr->mesh_prefix[k + 1u]) break;
        }
        const uint32_t src_idx = hdr->mesh_src_off[k] + (tid - hdr->mesh_prefix[k]);
        auto* s = reinterpret_cast<__ubuf__ const uint64_t*>(mesh_cache + src_idx * Queue::kWqeBytes);
        auto* dst_bytes = mesh_out + tid * Queue::kWqeBytes;
        auto* d = reinterpret_cast<__ubuf__ uint64_t*>(dst_bytes);
        const uint32_t seq_head = hdr->mesh_start_head + tid;
        const uint64_t owner = static_cast<uint64_t>((seq_head & kSqDepth) == 0u) << 31u;
        d[0] = (s[0] & ~kPosMask) | owner | (seq_head & (kSqDepth - 1u));
        d[1] = s[1]; d[2] = s[2]; d[3] = s[3];
        d[4] = s[4]; d[5] = s[5]; d[6] = s[6]; d[7] = s[7];
        const uint32_t f = (tid + 1u == mesh_total) ? hdr->mesh_last_flag : hdr->mesh_base_flag;
        if (f) reinterpret_cast<__ubuf__ TileXR::UDMASqeCtx*>(dst_bytes)->flag = f;
    }
}
#endif

struct MteRowOps {
    SendUBPlan ub;
    bool atomic_bf16 = false;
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
        const bool is_atomic = (destination & 1ull) != 0u;
        const uint64_t real_dst = destination & ~1ull;
        if (atomic_bf16 != is_atomic) {
            asc_sync_pipe(PIPE_MTE3);
            if (is_atomic) asc_set_atomic_add_bfloat();
            else asc_set_atomic_none();
            fence<PIPE_S, PIPE_MTE3>(5u);
            atomic_bf16 = is_atomic;
        }
        fence<PIPE_MTE2, PIPE_MTE3>(stage);
        if (is_atomic) {
            copy_ub_to_gm(reinterpret_cast<__gm__ bfloat16_t*>(real_dst),
                reinterpret_cast<__ubuf__ bfloat16_t*>(buffer(stage)),
                1, bytes >> 1u, bytes, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM);
        } else {
            copy_ub_to_gm(reinterpret_cast<__gm__ uint8_t*>(real_dst), buffer(stage), 1, bytes, bytes,
                asc_store_l2_cache_mode::NOTALLOC_CLEAN);
        }
    }
    __aicore__ void signal_reuse(uint32_t stage) {
        deep_gemm::notify<PIPE_MTE3, PIPE_MTE2>(PipeEvent<PIPE_MTE3, PIPE_MTE2>{stage});
    }
    __aicore__ void ensure_non_atomic() {
        if (!atomic_bf16) return;
        asc_sync_pipe(PIPE_MTE3);
        asc_set_atomic_none();
        fence<PIPE_S, PIPE_MTE3>(5u);
        atomic_bf16 = false;
    }
    __aicore__ void finish() {
        fence<PIPE_MTE2, PIPE_S>(5u);
        fence<PIPE_MTE3, PIPE_S>(5u);
        if (atomic_bf16) {
            asc_set_atomic_none();
            fence<PIPE_S, PIPE_MTE3>(5u);
            atomic_bf16 = false;
        }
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
