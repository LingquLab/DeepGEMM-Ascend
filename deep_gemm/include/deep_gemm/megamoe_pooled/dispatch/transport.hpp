#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// Ascend A5 device transport for MegaMoE v2 Dispatch pool:
// - 3-stage UB double/triple-buffered MTE2/MTE3 row pipeline (up to K_rows=4 contiguous rows)
// - Optional TileXR UDMA SQ/CQ queue manager (one owner worker per physical SQ/CQ, MM-009)
// - Independent abort control queue for pre-DEnd PeerAbort broadcast (MM-006 Scheme A)

#ifdef __CCE__

#include <cstdint>

#include <simt_api/common_functions.h>
#include <simt_api/device_functions.h>
#include <deep_gemm/ascend.hpp>
#include <deep_gemm/comm/tilexr_channel.hpp>
#include <deep_gemm/megamoe_pooled/dispatch/config.hpp>

#if defined(__has_include)
#if __has_include(<tilexr/comm/udma/device/api.h>)
#define DG_DISPATCH_HAS_TILEXR_UDMA 1
#include <tilexr/comm/udma/device/api.h>
#endif
#endif

#ifndef DG_DISPATCH_HAS_TILEXR_UDMA
#define DG_DISPATCH_HAS_TILEXR_UDMA 0
#endif

namespace deep_gemm::megamoe_pooled::dispatch {

// Static non-overlapping UB partition (total ~84 KiB of 256 KiB A5 UB)
inline constexpr uint32_t kUbWqeQueueBytes = 1024u;     // 16 SQEs x 64 B per queue
inline constexpr uint32_t kUbWqeDataOff = 0u;           // 4096 B (kMaxDataQueuesPerWorker x 1024 B)
inline constexpr uint32_t kUbWqeAbortOff = 4096u;       // 1024 B
static_assert(kMaxDataQueuesPerWorker * kUbWqeQueueBytes <= kUbWqeAbortOff);
inline constexpr uint32_t kUbRowBufOff = 5120u;         // 2560 B (128 * 20 B)
inline constexpr uint32_t kUbBlockBufOff = 7680u;       // 128 B
inline constexpr uint32_t kUbCopyScratchOff = 8192u;    // 4096 B
inline constexpr uint32_t kUbPullXOff = 12288u;         // 3 * 20480 B = 61440 B
inline constexpr uint32_t kUbPullXStageBytes = 20480u;  // 4 * 5120 B
inline constexpr uint32_t kUbPullSfOff = 73728u;        // 3 * 4096 B = 12288 B
inline constexpr uint32_t kUbPullSfStageBytes = 4096u;
inline constexpr uint32_t kNumPullStages = 3u;

// Disjoint Stage-3 SIMT Fast-WQE UB buffers (143360 .. 157952 B, disjoint from Pull/Send UB)
inline constexpr uint32_t kUbFastWqeScratchOff = 143360u;    // 4096 B: 64 BBs x 64 B
inline constexpr uint32_t kUbFastWqeRangesOff = 147456u;     // 2048 B: 32 x 64 B DispatchFastWqeRange
inline constexpr uint32_t kUbFastWqePeerCacheOff = 149504u;  // 4096 B: 64 x 64 B DispatchTileXRPeerCacheEntry
inline constexpr uint32_t kUbFastWqePeerPrefOff = 153600u;   // 4352 B: 64 x 17 x 4 B per-peer expert prefixes

// 256-thread SIMT VF constructing a batch of 2-Row/4-SGE URMA Fast-WQEs + optional trailing
// chunk_ready WQE directly in UB (absorbed from 391685e::dispatch_wqe.hpp, generalized to any L <= 16).
template <int = 0>
__simt_vf__ __aicore__ __launch_bounds__(kDispatchSimtWqeThreads)
void vf_build_dispatch_fast_wqes(
    __ubuf__ const DispatchFastWqeRange* ranges,
    __ubuf__ const DispatchTileXRPeerCacheEntry* cache,
    __ubuf__ const uint32_t* peer_exp_prefix,
    __ubuf__ uint64_t* out,
    __gm__ SrcRouteEntry* src_routes,
    uint32_t src_slot_cap,
    uint32_t local_experts,
    uint32_t num_topk,
    uint32_t hidden,
    uint32_t sf_bytes,
    uint64_t x_base,
    uint64_t sf_base,
    uint32_t jobs,
    uint32_t head,
    uint32_t sq_depth,
    uint64_t token_hi
) {
    constexpr uint32_t kWidth = 16u;
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x) % kWidth;
    const uint32_t pref_stride = local_experts + 1u;
    uint32_t range = 0u;

    for (uint32_t i = static_cast<uint32_t>(threadIdx.x) / kWidth; i < jobs;
         i += kDispatchSimtWqeThreads / kWidth) {
        while (i >= ranges[range].job_end) ++range;
        auto* r = ranges + range;
        const uint32_t job_in_range = i - r->job_begin;
        const uint32_t row = job_in_range * 2u;
        const bool last = (i + 1u == r->job_end);
        const bool is_ready = last && (r->ready != 0u);
        if (is_ready && lane >= 8u) continue;

        const uint32_t count = is_ready ? 1u : ((row + 1u < r->rows) ? 4u : 2u);
        uint32_t token_for_sge = 0u;
        if (!is_ready && lane >= 6u && lane < 6u + 2u * count && (lane & 1u) != 0u) {
            const uint32_t sge = (lane - 6u) / 2u;
            const uint32_t row_in_peer = r->row_begin + row + (sge >> 1u);
            auto* pref = peer_exp_prefix + r->peer_slot * pref_stride;
            uint32_t e_local = 0u;
            while (e_local + 1u < local_experts && row_in_peer >= pref[e_local + 1u]) {
                ++e_local;
            }
            const uint32_t slot = row_in_peer - pref[e_local];
            const uint64_t e_global = static_cast<uint64_t>(r->peer) * local_experts + e_local;
            const uint64_t flat_idx = e_global * src_slot_cap + slot;
            const uint32_t tok_topk = asc_ldcg(&src_routes[flat_idx].token_topk_idx);
            token_for_sge = tok_topk / num_topk;
        }

        const uint32_t bb = r->bb_begin + row;
        out[bb * 8u + lane] = build_fast_wqe_word(
            r, cache + r->peer, job_in_range, lane, head, sq_depth, token_hi,
            hidden, sf_bytes, x_base, sf_base, token_for_sge);
    }
    asc_threadfence();
}

inline constexpr asc_store_l2_cache_mode kWriteThroughShare =
    static_cast<asc_store_l2_cache_mode>(12);

template <pipe_t From, pipe_t To>
__aicore__ __forceinline__ void pipe_fence(uint32_t event_id = 0u) {
    const PipeEvent<From, To> ev{event_id};
    notify<From, To>(ev);
    wait<From, To>(ev);
}

// Generic byte copy via UB scratch (used for MTE peer copies / registered send staging).
__aicore__ inline void mte_copy_bytes(
    uint64_t src_addr,
    uint64_t dst_addr,
    uint64_t total_bytes,
    asc_load_l2_cache_mode load_mode = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
    asc_store_l2_cache_mode store_mode = asc_store_l2_cache_mode::NOTALLOC_CLEAN
) {
    auto* ub = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(kUbCopyScratchOff));
    for (uint64_t off = 0u; off < total_bytes; off += 4096u) {
        const uint32_t chunk = (total_bytes - off < 4096u)
                                   ? static_cast<uint32_t>(total_bytes - off)
                                   : 4096u;
        copy_gm_to_ub(ub, reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(src_addr + off)),
                      1u, chunk, chunk, load_mode);
        pipe_fence<PIPE_MTE2, PIPE_MTE3>(5u);
        copy_ub_to_gm(reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(dst_addr + off)),
                      ub, 1u, chunk, chunk, store_mode);
        pipe_fence<PIPE_MTE3, PIPE_MTE2>(5u);
    }
    pipe_fence<PIPE_MTE2, PIPE_S>(5u);
    pipe_fence<PIPE_MTE3, PIPE_S>(5u);
    asc_sync_data_barrier(DSB_DDR);
}

// 3-stage UB pipeline copying valid routed rows into X1[s, 0..valid-1, :] and SF1[s, 0..valid-1, :].
// Automatically coalesces contiguous runs up to K_rows = clamp(20 KiB / H, 1, 4).
// Supports three row sources seamlessly per src_rank:
//   1. Local rank (src == r): direct from run.input_x / run.input_x_sf
//   2. Remote 1-hop kMte DirectPull (remote_ctrl_bytes >= direct_pull_total_bytes):
//      direct from peer's registered input_x / input_x_sf (0 SendPayloadBatch, 0 RecvInboxWait!)
//   3. Remote Push Inbox (kTileXrUrma / kUrma / kMte without DirectPull): from local d_recv_inbox
__aicore__ inline void mte_copy_routed_block_payload(
    const RunConfig& run,
    const DispatchPrivateLayout& layout,
    uint32_t slot,
    uint32_t valid,
    const uint32_t* row_src,
    const uint32_t* row_token,
    const uint32_t* row_payload_seq,
    bool push_payload_for_remote
) {
    const uint32_t H = run.shape.hidden;
    const uint32_t Tmax = run.shape.num_max_tokens_per_rank;
    const uint32_t sf_bytes = static_cast<uint32_t>(sf1_row_bytes(H));
    const uint32_t max_k_rows = (H <= kUbPullXStageBytes) ? (kUbPullXStageBytes / H) : 1u;
    const uint32_t k_rows = max_k_rows > 4u ? 4u : (max_k_rows == 0u ? 1u : max_k_rows);

    const uint64_t x1_slot_base = run.workspace_base + run.regions.x1.offset + x1_byte_offset(slot, 0u, 0u, H);
    const uint64_t sf1_slot_base =
        run.workspace_base + run.regions.sf1.offset + sf1_elem_offset(slot, 0u, 0u, H) * sizeof(int16_t);
    const uint64_t inbox_payload_base =
        run.workspace_base + run.regions.d_recv_inbox.offset + layout.inbox_payload_off;

    // Tiny single-entry cache for remote source resolution (rows in a block are grouped by src_rank).
    uint32_t cached_src = kNone;
    bool cached_from_inbox = false;
    uint64_t cached_x_base = run.input_x;
    uint64_t cached_sf_base = run.input_x_sf;

    auto resolve_src = [&](uint32_t src) __aicore__ {
        if (src == cached_src) return;
        cached_src = src;
        if (src == run.shape.rank) {
            cached_from_inbox = false;
            cached_x_base = run.input_x;
            cached_sf_base = run.input_x_sf;
            return;
        }
        const auto* ch = find_dispatch_channel(run, CommDirection::kDispatchInput, src);
        uint64_t rx = 0u, rsf = 0u;
        if (ch != nullptr && remote_direct_pull_addrs(*ch, Tmax, H, rx, rsf)) {
            cached_from_inbox = false;
            cached_x_base = rx;
            cached_sf_base = rsf;
            return;
        }
        cached_from_inbox = push_payload_for_remote;
        cached_x_base = run.input_x;
        cached_sf_base = run.input_x_sf;
    };

    // Large-H fallback (H > 20 KiB): row-by-row striped copy via mte_copy_bytes.
    if (H > kUbPullXStageBytes || sf_bytes > kUbPullSfStageBytes) {
        for (uint32_t m = 0u; m < valid; ++m) {
            const uint32_t src = row_src[m];
            resolve_src(src);
            uint64_t src_x = 0u;
            uint64_t src_sf = 0u;
            if (cached_from_inbox) {
                const uint64_t row_off =
                    (static_cast<uint64_t>(src) * layout.recv_payload_rows_per_src + row_payload_seq[m]) *
                    layout.row_payload_stride;
                src_x = inbox_payload_base + row_off;
                src_sf = src_x + H;
            } else {
                src_x = cached_x_base + static_cast<uint64_t>(row_token[m]) * H;
                src_sf = cached_sf_base + static_cast<uint64_t>(row_token[m]) * sf_bytes;
            }
            const auto l2_ld = (src != run.shape.rank) ? asc_load_l2_cache_mode::NOTALLOC_DROP
                                                       : asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
            mte_copy_bytes(src_x, x1_slot_base + static_cast<uint64_t>(m) * H, H, l2_ld, kWriteThroughShare);
            mte_copy_bytes(src_sf, sf1_slot_base + static_cast<uint64_t>(m) * sf_bytes, sf_bytes,
                           l2_ld, kWriteThroughShare);
        }
        return;
    }

    // 3-stage pipelined MTE2 || MTE3 copy
    const PipeEvent<PIPE_MTE3, PIPE_MTE2> ev_empty{0u};
    const PipeEvent<PIPE_MTE2, PIPE_MTE3> ev_full{0u};
    for (uint32_t st = 0u; st < kNumPullStages; ++st) {
        notify<PIPE_MTE3, PIPE_MTE2>(ev_empty, st);
    }

    uint32_t stage = 0u;
    uint32_t m = 0u;
    while (m < valid) {
        const uint32_t src = row_src[m];
        resolve_src(src);
        const bool from_inbox = cached_from_inbox;

        // Detect contiguous run up to k_rows from the same source.
        // For inbox loads with non-32B-aligned sf_bytes (small test H), cap run_len to 1 so nburst=1.
        const uint32_t eff_k_rows = (from_inbox && (sf_bytes % 32u != 0u)) ? 1u : k_rows;
        uint32_t run_len = 1u;
        while (run_len < eff_k_rows && (m + run_len) < valid && row_src[m + run_len] == src) {
            if (from_inbox) {
                if (row_payload_seq[m + run_len] != row_payload_seq[m] + run_len) break;
            } else {
                if (row_token[m + run_len] != row_token[m] + run_len) break;
            }
            ++run_len;
        }

        auto* ub_x = reinterpret_cast<__ubuf__ uint8_t*>(
            static_cast<uintptr_t>(kUbPullXOff + stage * kUbPullXStageBytes));
        auto* ub_sf = reinterpret_cast<__ubuf__ uint8_t*>(
            static_cast<uintptr_t>(kUbPullSfOff + stage * kUbPullSfStageBytes));
        const auto l2_ld = (src != run.shape.rank) ? asc_load_l2_cache_mode::NOTALLOC_DROP
                                                   : asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;

        wait<PIPE_MTE3, PIPE_MTE2>(ev_empty, stage);
        if (from_inbox) {
            const uint64_t row0_off =
                (static_cast<uint64_t>(src) * layout.recv_payload_rows_per_src + row_payload_seq[m]) *
                layout.row_payload_stride;
            const uint64_t src_x0 = inbox_payload_base + row0_off;
            const uint64_t src_sf0 = src_x0 + H;
            copy_gm_to_ub(ub_x, reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(src_x0)),
                          run_len, H, layout.row_payload_stride, l2_ld);
            copy_gm_to_ub(ub_sf, reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(src_sf0)),
                          run_len, sf_bytes, layout.row_payload_stride, l2_ld);
        } else {
            const uint64_t src_x0 = cached_x_base + static_cast<uint64_t>(row_token[m]) * H;
            const uint64_t src_sf0 = cached_sf_base + static_cast<uint64_t>(row_token[m]) * sf_bytes;
            const uint32_t x_burst = run_len * H;
            const uint32_t sf_burst = run_len * sf_bytes;
            copy_gm_to_ub(ub_x, reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(src_x0)),
                          1u, x_burst, x_burst, l2_ld);
            copy_gm_to_ub(ub_sf, reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(src_sf0)),
                          1u, sf_burst, sf_burst, l2_ld);
        }
        notify<PIPE_MTE2, PIPE_MTE3>(ev_full, stage);

        wait<PIPE_MTE2, PIPE_MTE3>(ev_full, stage);
        const uint32_t x_out_burst = run_len * H;
        const uint32_t sf_out_burst = run_len * sf_bytes;
        copy_ub_to_gm(
            reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(x1_slot_base + static_cast<uint64_t>(m) * H)),
            ub_x, 1u, x_out_burst, x_out_burst, kWriteThroughShare);
        copy_ub_to_gm(
            reinterpret_cast<__gm__ uint8_t*>(
                static_cast<uintptr_t>(sf1_slot_base + static_cast<uint64_t>(m) * sf_bytes)),
            ub_sf, 1u, sf_out_burst, sf_out_burst, kWriteThroughShare);
        notify<PIPE_MTE3, PIPE_MTE2>(ev_empty, stage);

        m += run_len;
        stage = (stage + 1u) % kNumPullStages;
    }

    for (uint32_t st = 0u; st < kNumPullStages; ++st) {
        wait<PIPE_MTE3, PIPE_MTE2>(ev_empty, st);
    }
    pipe_fence<PIPE_MTE2, PIPE_S>(4u);
    pipe_fence<PIPE_MTE3, PIPE_S>(4u);
    asc_sync_data_barrier(DSB_DDR);
}

// -----------------------------------------------------------------------------
// Optional TileXR UDMA SQ/CQ queue manager (single owner worker per physical QP)
// -----------------------------------------------------------------------------

#if DG_DISPATCH_HAS_TILEXR_UDMA

__aicore__ inline bool completion_span(
    uint32_t tail, uint32_t committed, uint32_t entry_idx, uint32_t depth, uint32_t& delta
) {
    if (depth == 0u || entry_idx >= depth) return false;
    const uint32_t inflight = committed - tail;
    const uint32_t tail_mod = tail % depth;
    const uint32_t dist = (entry_idx >= tail_mod) ? (entry_idx - tail_mod) : (depth - tail_mod + entry_idx);
    delta = dist + 1u;
    return delta <= inflight;
}

struct DispatchQueue {
    static constexpr uint32_t kBatch = 16u;
    static constexpr uint32_t kWqeBytes = 64u;

    __gm__ TileXR::UDMAInfo* info = nullptr;
    __gm__ TileXR::UDMAWQCtx* sq = nullptr;
    __gm__ TileXR::UDMACQCtx* cq = nullptr;
    __ubuf__ uint8_t* scratch = nullptr;
    uint64_t peer_cache_gm = 0u;
    uint64_t local_token_hi = 0u;
    bool has_fast_cache = false;
    uint32_t head = 0u, committed = 0u, tail = 0u, cq_tail = 0u, posted_cq = 0u, staged = 0u;
    uint32_t error = 0u, qp = 0u, domain = 0u, device = 0u, physical_sq = 0u, physical_cq = 0u;

    __aicore__ DispatchQueue() = default;
    __aicore__ explicit DispatchQueue(uint32_t ub_offset)
        : scratch(reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(ub_offset))) {}

    __aicore__ bool is_bound() const { return sq != nullptr; }
    __aicore__ bool matches(const CommChannelDesc& desc) const {
        return sq != nullptr &&
               domain == desc.domain_id && device == desc.device_id &&
               physical_sq == desc.physical_sq_id && physical_cq == desc.physical_cq_id;
    }

    __aicore__ uint32_t sq_depth() const { return sq != nullptr ? sq->depth : 0u; }
    __aicore__ uint32_t free_sq_bbs() const {
        if (sq == nullptr || sq->depth <= 2u) return 0u;
        const uint32_t inflight = head - tail;
        return (inflight + 2u < sq->depth) ? (sq->depth - 2u - inflight) : 0u;
    }
    __aicore__ uint32_t free_cq_slots() const {
        if (cq == nullptr || cq->depth <= 2u) return 0u;
        const uint32_t inflight = posted_cq - cq_tail;
        return (inflight + 2u < cq->depth) ? (cq->depth - 2u - inflight) : 0u;
    }

    __aicore__ bool bind(const CommChannelDesc& desc, bool allow_fast_wqe = false) {
        if (sq != nullptr) {
            if (domain != desc.domain_id || device != desc.device_id ||
                physical_sq != desc.physical_sq_id || physical_cq != desc.physical_cq_id) {
                error = TileXR::TILEXR_UDMA_STATUS_INVALID;
            }
            return error == 0u;
        }
        auto* channel = reinterpret_cast<__gm__ tilexr::TileXRChannel*>(static_cast<uintptr_t>(desc.channel_handle));
        if (channel == nullptr) { error = TileXR::TILEXR_UDMA_STATUS_INVALID; return false; }
        info = reinterpret_cast<__gm__ TileXR::UDMAInfo*>(static_cast<uintptr_t>(channel->info));
        qp = channel->qp;
        if (info == nullptr || qp >= info->qpNum) { error = TileXR::TILEXR_UDMA_STATUS_INVALID; return false; }
        sq = TileXR::UDMAGetWQCtx(info, desc.peer_rank, qp);
        cq = TileXR::UDMAGetSCQCtx(info, desc.peer_rank, qp);
        if (!sq->bufAddr || !sq->headAddr || !sq->tailAddr || !sq->dbAddr || !sq->wqeCntAddr ||
            sq->depth != TileXR::TILEXR_UDMA_SQ_BB_COUNT ||
            (desc.queue_depth != 0xffffffffu && sq->depth != desc.queue_depth) ||
            sq->baseBkShift != 6u || !cq->bufAddr || !cq->tailAddr || !cq->dbAddr ||
            cq->depth != TileXR::TILEXR_UDMA_CQ_DEPTH || cq->baseBkShift >= 32u ||
            (1u << cq->baseBkShift) < sizeof(TileXR::UDMACqeCtx)) {
            error = TileXR::TILEXR_UDMA_STATUS_INVALID;
            return false;
        }
        TileXR::UDMADeviceQueueState mem;
        head = committed = mem.Load(sq->headAddr);
        tail = mem.Load(sq->tailAddr);
        cq_tail = posted_cq = mem.Load(cq->tailAddr);
        if (head != tail) { error = TileXR::TILEXR_UDMA_STATUS_INVALID; return false; }
        local_token_hi = static_cast<uint64_t>(sq->localTokenId) << 32u;
        if (allow_fast_wqe) {
            auto* fch = reinterpret_cast<__gm__ DispatchTileXRChannel*>(static_cast<uintptr_t>(desc.channel_handle));
            if (asc_load_dev(&fch->magic) == kDispatchTileXRFastMagic) {
                const uint64_t pc = asc_load_dev(&fch->peer_cache);
                if (pc != 0u) {
                    peer_cache_gm = pc;
                    has_fast_cache = true;
                }
            }
        }
        domain = desc.domain_id;
        device = desc.device_id;
        physical_sq = desc.physical_sq_id;
        physical_cq = desc.physical_cq_id;
        return true;
    }

    __aicore__ void load_peer_cache_to_ub(__ubuf__ DispatchTileXRPeerCacheEntry* ub_cache, uint32_t num_ranks) const {
        if (!has_fast_cache || peer_cache_gm == 0u || num_ranks == 0u) return;
        const uint32_t bytes = num_ranks * static_cast<uint32_t>(sizeof(DispatchTileXRPeerCacheEntry));
        copy_gm_to_ub(reinterpret_cast<__ubuf__ uint8_t*>(ub_cache),
                      reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(peer_cache_gm)),
                      1u, bytes, bytes, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
        pipe_fence<PIPE_MTE2, PIPE_S>(2u);
        asc_sync_data_barrier(DSB_UB);
    }

    __aicore__ void flush_fast_wqe_bbs(
        __ubuf__ uint8_t* fast_scratch, uint32_t bb_count, uint32_t new_completions, bool commit_doorbell
    ) {
        if (bb_count == 0u || error != 0u || sq == nullptr) return;
        // Flush any legacy scalar-staged WQEs first so head ordering is strictly preserved.
        if (staged > 0u) flush();
        asc_sync_data_barrier(DSB_UB);
        pipe_fence<PIPE_S, PIPE_MTE3>(6u);
        const uint32_t start = head & (sq->depth - 1u);
        const uint32_t first = (bb_count < (sq->depth - start)) ? bb_count : (sq->depth - start);
        asc_copy_ub2gm_align(
            reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(sq->bufAddr + uint64_t{start} * kWqeBytes)),
            fast_scratch, 1u, first * kWqeBytes, kWriteThroughShare, first * kWqeBytes, first * kWqeBytes);
        if (first != bb_count) {
            const uint32_t bytes = (bb_count - first) * kWqeBytes;
            asc_copy_ub2gm_align(
                reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(sq->bufAddr)),
                fast_scratch + first * kWqeBytes, 1u, bytes, kWriteThroughShare, bytes, bytes);
        }
        pipe_fence<PIPE_MTE3, PIPE_S>(6u);
        asc_sync_data_barrier(DSB_DDR);
        head += bb_count;
        posted_cq += new_completions;
        if (commit_doorbell) {
            commit_pending_doorbell();
        }
    }

    __aicore__ void commit_pending_doorbell() {
        if (error != 0u || sq == nullptr || head == committed) return;
        TileXR::UDMADeviceQueueState mem;
        mem.Store(sq->headAddr, head);
        mem.Store(sq->wqeCntAddr, posted_cq);
        TileXR::UDMARingDoorbell(head, sq);
        committed = head;
    }

    static constexpr uint32_t kOrderedCompletionFlags =
        TileXR::TILEXR_UDMA_SQE_FLAG_STRONG_ORDER | 0x04u | 0x08u | TileXR::TILEXR_UDMA_SQE_FLAG_COMPLETION;

    __aicore__ void flush() {
        if (error != 0u) return;
        if (staged == 0u) {
            commit_pending_doorbell();
            return;
        }
        auto* last = reinterpret_cast<__ubuf__ TileXR::UDMASqeCtx*>(scratch + (staged - 1u) * kWqeBytes);
        last->flag = TileXR::TILEXR_UDMA_SQE_FLAG_ORDERED_COMPLETION;
        asc_sync_data_barrier(DSB_UB);
        pipe_fence<PIPE_S, PIPE_MTE3>(6u);
        const uint32_t start = committed % sq->depth;
        const uint32_t first = staged < (sq->depth - start) ? staged : (sq->depth - start);
        asc_copy_ub2gm_align(
            reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(sq->bufAddr + uint64_t{start} * kWqeBytes)),
            scratch, 1u, first * kWqeBytes, kWriteThroughShare, first * kWqeBytes, first * kWqeBytes);
        if (first != staged) {
            const uint32_t bytes = (staged - first) * kWqeBytes;
            asc_copy_ub2gm_align(
                reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(sq->bufAddr)),
                scratch + first * kWqeBytes, 1u, bytes, kWriteThroughShare, bytes, bytes);
        }
        pipe_fence<PIPE_MTE3, PIPE_S>(6u);
        asc_sync_data_barrier(DSB_DDR);
        TileXR::UDMADeviceQueueState mem;
        mem.Store(sq->headAddr, head);
        mem.Store(sq->wqeCntAddr, ++posted_cq);
        TileXR::UDMARingDoorbell(head, sq);
        committed = head;
        staged = 0u;
    }

    __aicore__ bool write(const CommChannelDesc& desc, uint64_t src, uint64_t dst, uint32_t bytes) {
        if (error != 0u || !bind(desc)) return false;
        if (staged == kBatch) flush();
        if (head - tail >= sq->depth - 1u || posted_cq - cq_tail >= cq->depth - 1u) {
            flush();
            return false;
        }
        auto* channel = reinterpret_cast<__gm__ tilexr::TileXRChannel*>(static_cast<uintptr_t>(desc.channel_handle));
        if (channel->info != reinterpret_cast<uint64_t>(info) || channel->qp != qp ||
            channel->peer != desc.peer_rank) {
            error = TileXR::TILEXR_UDMA_STATUS_INVALID;
            return false;
        }
        auto* wqe = scratch + staged * kWqeBytes;
        TileXR::UDMAClearWqeScratch(wqe, kWqeBytes);
        TileXR::UDMAFillSqeCtx<TileXR::UDMAOpcode::WRITE>(
            reinterpret_cast<__ubuf__ TileXR::UDMASqeCtx*>(wqe),
            reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(dst)),
            TileXR::UDMAGetRemoteMemInfo(info, desc.peer_rank, qp), head, 0u);
        TileXR::UDMAFillSgeCtx(
            reinterpret_cast<__ubuf__ TileXR::UDMASgeCtx*>(wqe + sizeof(TileXR::UDMASqeCtx)),
            bytes, reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(src)), sq->localTokenId);
        ++head;
        ++staged;
        return true;
    }

    __aicore__ void poll() {
        if (sq == nullptr || error != 0u || tail == committed) return;
        auto* entry = reinterpret_cast<__gm__ TileXR::UDMACqeCtx*>(
            static_cast<uintptr_t>(cq->bufAddr + uint64_t{1u << cq->baseBkShift} * (cq_tail % cq->depth)));
        TileXR::UDMACleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(entry), sizeof(*entry));
        const bool prev_owner = ((cq_tail / cq->depth) & 1u) != 0u;
        if ((entry->owner != 0u) == prev_owner) return;
        if (entry->status != 0u || entry->substatus != 0u) {
            error = (static_cast<uint32_t>(entry->status) << 8u) | entry->substatus;
            return;
        }
        uint32_t delta = 0u;
        if (!completion_span(tail, committed, entry->entryIdx, sq->depth, delta) || posted_cq == cq_tail) {
            error = TileXR::TILEXR_UDMA_STATUS_INVALID;
            return;
        }
        tail += delta;
        ++cq_tail;
        TileXR::UDMAPollCQUpdateInfo(cq_tail, tail, cq, sq);
        asc_sync_data_barrier(DSB_DDR);
    }

    __aicore__ bool drained() const { return error == 0u && staged == 0u && tail == head; }
};

#else  // !DG_DISPATCH_HAS_TILEXR_UDMA

struct DispatchQueue {
    uint32_t error = 0u;
    uint32_t head = 0u;
    uint64_t local_token_hi = 0u;
    bool has_fast_cache = false;
    static constexpr uint32_t kOrderedCompletionFlags = 0u;
    __aicore__ DispatchQueue() = default;
    __aicore__ explicit DispatchQueue(uint32_t) {}
    __aicore__ bool is_bound() const { return false; }
    __aicore__ bool matches(const CommChannelDesc&) const { return false; }
    __aicore__ uint32_t sq_depth() const { return 0u; }
    __aicore__ uint32_t free_sq_bbs() const { return 0u; }
    __aicore__ uint32_t free_cq_slots() const { return 0u; }
    __aicore__ bool bind(const CommChannelDesc&, bool = false) { error = 1u; return false; }
    __aicore__ void load_peer_cache_to_ub(__ubuf__ DispatchTileXRPeerCacheEntry*, uint32_t) const {}
    __aicore__ void flush_fast_wqe_bbs(__ubuf__ uint8_t*, uint32_t, uint32_t, bool) {}
    __aicore__ void commit_pending_doorbell() {}
    __aicore__ bool write(const CommChannelDesc&, uint64_t, uint64_t, uint32_t) {
        error = 1u;
        return false;
    }
    __aicore__ void flush() {}
    __aicore__ void poll() {}
    __aicore__ bool drained() const { return error == 0u; }
};

#endif  // DG_DISPATCH_HAS_TILEXR_UDMA

}  // namespace deep_gemm::megamoe_pooled::dispatch

#endif  // __CCE__
