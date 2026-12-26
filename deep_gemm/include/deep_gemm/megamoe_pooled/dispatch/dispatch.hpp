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

inline constexpr uint32_t kFp32OneBits = 0x3f800000u;

namespace simt {

DG_DISPATCH_SIMT_CALLEE inline uint32_t warp_prefix_sum(uint32_t value, uint32_t lane) {
    #pragma unroll
    for (uint32_t delta = 1u; delta < kSimtWarpSize; delta <<= 1u) {
        const uint32_t prev = asc_shfl_up(value, delta);
        if (lane >= delta) value += prev;
    }
    return value;
}

}  // namespace simt

// 64-thread SIMT VF: build UB-resident O(1) peer channel lookup table once at kernel entry,
// eliminating all linear CommChannelDesc GM scans across Stage 1..4.
// All cross-rank channels use pure WRITE (push) semantics into peer's d_recv_inbox.
template <int = 0>
__simt_vf__ __aicore__ __launch_bounds__(kDispatchSimtPeerThreads)
void vf_init_peer_reset(
    __ubuf__ UbPeerInfo* ub_peers,
    __ubuf__ uint32_t* ub_summary,
    __ubuf__ uint64_t* ub_abort_base,
    __ubuf__ uint64_t* ub_abort_bytes,
    __ubuf__ uint64_t* ub_d_act_end,
    uint32_t R,
    uint32_t r,
    uint64_t local_inbox_base
) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    if (tid < 8u) ub_summary[tid] = (tid == 0u) ? 1u : 0u;
    if (tid < R) {
        auto* dst = ub_peers + tid;
        dst->remote_active_base = 0u;
        dst->remote_active_offset = 0u;
        dst->remote_reg_base = 0u;
        dst->backend = 0u;
        dst->owner_worker_id = kNone;
        dst->ch_idx = kNone;
        dst->flags = 0u;
        dst->abort_ch_idx = kNone;
        dst->pad = 0u;
        ub_abort_base[tid] = 0u;
        ub_abort_bytes[tid] = 0u;
        ub_d_act_end[tid] = 0u;
        if (tid == r) {
            dst->remote_active_base = local_inbox_base;
            dst->flags = kPeerFlagSelf | kPeerFlagPeerMemMeta;
        }
    }
    asc_syncthreads();
}

template <int = 0>
__simt_vf__ __aicore__ __launch_bounds__(kDispatchSimtPeerThreads)
void vf_scan_peer_tile(
    __ubuf__ UbPeerInfo* ub_peers,
    __ubuf__ uint32_t* ub_summary,
    __ubuf__ const CommChannelDesc* tile,
    __ubuf__ uint64_t* ub_abort_base,
    __ubuf__ uint64_t* ub_abort_bytes,
    __ubuf__ uint64_t* ub_d_act_end,
    uint32_t tile_n,
    uint32_t base_idx,
    uint32_t R,
    uint32_t r,
    uint32_t local_id
) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    for (uint32_t j = tid; j < tile_n; j += kDispatchSimtPeerThreads) {
        const auto& ch = tile[j];
        if (ch.owner_pool != static_cast<uint32_t>(PoolId::kD)) continue;
        const uint32_t p = ch.peer_rank;
        if (p >= R || p == r) continue;
        const uint32_t dir = ch.direction;
        auto* dst = ub_peers + p;
        if (dir == static_cast<uint32_t>(CommDirection::kDispatchInput)) {
            if (dst->ch_idx == kNone) asc_atomic_add(ub_summary + 3u, 1u);
            dst->ch_idx = base_idx + j;
            const uint32_t backend = ch.backend;
            const uint32_t owner = ch.owner_worker_id;
            const uint64_t r_base = ch.remote_reg_base;
            const uint64_t r_bytes = ch.remote_reg_bytes;
            const uint64_t r_act_off = ch.remote_active_offset;
            const uint64_t r_act_bytes = ch.remote_active_bytes;
            const uint32_t exp_base = ch.explicit_payload_base;
            dst->backend = backend;
            dst->owner_worker_id = owner;
            dst->remote_reg_base = r_base;
            dst->remote_active_offset = r_act_off;
            uint32_t flags = 0u;
            if (owner == local_id) flags |= kPeerFlagOwned;
            const bool is_mte = (backend == static_cast<uint32_t>(CommBackend::kMte));
            const bool is_qp = (backend == static_cast<uint32_t>(CommBackend::kUrma) ||
                                backend == static_cast<uint32_t>(CommBackend::kTileXrUrma));
            if (is_qp) flags |= kPeerFlagUsesQp;
            if (is_mte && exp_base == 1u && r_base != 0u) {
                dst->remote_active_base = r_base + r_act_off;
                flags |= kPeerFlagPeerMemMeta | kPeerFlagPushPayload;
            } else if (backend != static_cast<uint32_t>(CommBackend::kLocalCopy)) {
                flags |= kPeerFlagPushPayload;
                if (is_qp && r_act_bytes > 0u && r_bytes >= r_act_off + r_act_bytes) {
                    ub_d_act_end[p] = r_act_off + r_act_bytes;
                }
            }
            dst->flags = flags;
        } else if (dir == static_cast<uint32_t>(CommDirection::kAbortControl)) {
            if (dst->abort_ch_idx == kNone) asc_atomic_add(ub_summary + 4u, 1u);
            dst->abort_ch_idx = base_idx + j;
            if (ch.backend == static_cast<uint32_t>(CommBackend::kMte)) {
                ub_abort_base[p] = ch.remote_reg_base;
                ub_abort_bytes[p] = ch.remote_reg_bytes;
            }
        }
    }
    asc_syncthreads();
}

template <int = 0>
__simt_vf__ __aicore__ __launch_bounds__(kDispatchSimtPeerThreads)
void vf_finalize_peer_table(
    __ubuf__ UbPeerInfo* ub_peers,
    __ubuf__ uint32_t* ub_summary,
    __ubuf__ const uint64_t* ub_abort_base,
    __ubuf__ const uint64_t* ub_abort_bytes,
    __ubuf__ const uint64_t* ub_d_act_end,
    uint32_t R,
    uint32_t r,
    uint32_t allow_urma_peermem_meta
) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    if (tid < R && tid != r) {
        auto* dst = ub_peers + tid;
        if (dst->ch_idx != kNone) {
            uint32_t flags = dst->flags;
            if (allow_urma_peermem_meta != 0u && (flags & kPeerFlagUsesQp) != 0u &&
                dst->abort_ch_idx != kNone) {
                const uint64_t pm_base = ub_abort_base[tid];
                const uint64_t pm_bytes = ub_abort_bytes[tid];
                const uint64_t act_end = ub_d_act_end[tid];
                if (pm_base != 0u && act_end > 0u && act_end <= pm_bytes) {
                    dst->remote_active_base = pm_base + dst->remote_active_offset;
                    flags |= kPeerFlagPeerMemMeta;
                    dst->flags = flags;
                }
            }
            if ((flags & kPeerFlagPeerMemMeta) == 0u) ub_summary[0] = 0u;
            if ((flags & kPeerFlagOwned) != 0u) asc_atomic_add(ub_summary + 1u, 1u);
            if ((flags & kPeerFlagPushPayload) != 0u) ub_summary[2] = 1u;
        } else {
            ub_summary[0] = 0u;
        }
    }
    asc_syncthreads();
}

// -----------------------------------------------------------------------------
// Split32 (16 TX + 16 RX, 16+8+7 split-domain URMA, count-in-Ready) SIMT VFs
// -----------------------------------------------------------------------------

// 512-thread parallel SIMT VF: 16-warp own_map/bucket_info/group_span init (~0.8 us,
// overlapped completely behind the single-shot 48 KiB MTE2 topk_idx DMA!).
template <int = 0>
__simt_vf__ __aicore__ __launch_bounds__(kDispatchSimtMetaThreads)
void vf_split32_tx_init_map(
    __ubuf__ uint8_t* ub_own_map,
    __ubuf__ uint32_t* ub_bucket_cnt,
    __ubuf__ Split32BucketInfo* ub_bucket_info,
    __ubuf__ uint32_t* ub_group_span,
    __ubuf__ uint32_t* ub_err,
    __ubuf__ uint32_t* ub_exp_base,
    uint32_t mode_u32,
    uint32_t R,
    uint32_t L,
    uint32_t self,
    uint32_t worker
) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    constexpr uint32_t kWarps = kDispatchSimtMetaThreads / kSimtWarpSize;
    const uint32_t E = R * L;
    const auto mode = static_cast<SendOrderMode>(mode_u32);
    const uint32_t num_phases = (mode == SendOrderMode::kFlat) ? 1u : 2u;
    const uint32_t num_groups = num_phases * kSplit32MaxSqsPerTx * L;

    if (tid < 8u) ub_err[tid] = 0u;
    for (uint32_t e = tid; e < E; e += kDispatchSimtMetaThreads) {
        ub_own_map[e] = uint8_t{0xffu};
        if constexpr (kSplit32PackedInbox != 0u) {
            ub_exp_base[e] = 0u;
        }
    }
    if (tid < kSplit32MaxBuckets) ub_bucket_cnt[tid] = 0u;
    if (tid < 2u * kSplit32MaxSqsPerTx * L * 2u) ub_group_span[tid] = 0u;
    asc_syncthreads();

    for (uint32_t g = warp; g < num_groups; g += kWarps) {
        const uint32_t ph = g / (kSplit32MaxSqsPerTx * L);
        const uint32_t rem = g - ph * (kSplit32MaxSqsPerTx * L);
        const uint32_t sq = rem / L;
        const uint32_t el = rem - sq * L;
        const uint32_t p0 = lane;
        const uint32_t p1 = lane + kSimtWarpSize;
        bool hit0 = false;
        bool hit1 = false;
        if (p0 < R && p0 != self) {
            const auto tgt = split32_route_target(mode, self, p0, el);
            hit0 = (tgt.worker == worker && tgt.sq_slot == sq && tgt.phase == ph);
        }
        if (p1 < R && p1 != self) {
            const auto tgt = split32_route_target(mode, self, p1, el);
            hit1 = (tgt.worker == worker && tgt.sq_slot == sq && tgt.phase == ph);
        }
        const uint32_t m0 = asc_ballot(hit0);
        const uint32_t m1 = asc_ballot(hit1);
        if (lane == 0u) {
            ub_group_span[g * 2u + 1u] = __popc(m0) + __popc(m1);
        }
    }
    asc_syncthreads();

    if (warp == 0u) {
        uint32_t carry = 0u;
        for (uint32_t base = 0u; base < num_groups; base += kSimtWarpSize) {
            const uint32_t g = base + lane;
            const uint32_t v = (g < num_groups) ? ub_group_span[g * 2u + 1u] : 0u;
            uint32_t inc = v;
            for (uint32_t d = 1u; d < kSimtWarpSize; d <<= 1u) {
                const uint32_t up = asc_shfl_up(inc, d);
                if (lane >= d) inc += up;
            }
            const uint32_t start = carry + inc - v;
            if (g < num_groups) {
                ub_group_span[g * 2u + 0u] = start;
                ub_group_span[g * 2u + 1u] = start + v;
            }
            carry += asc_shfl(inc, kSimtWarpSize - 1u);
        }
    }
    asc_syncthreads();

    const uint32_t lower = (1u << lane) - 1u;
    for (uint32_t g = warp; g < num_groups; g += kWarps) {
        const uint32_t start = ub_group_span[g * 2u + 0u];
        const uint32_t end = ub_group_span[g * 2u + 1u];
        if (start == end) continue;
        const uint32_t ph = g / (kSplit32MaxSqsPerTx * L);
        const uint32_t rem = g - ph * (kSplit32MaxSqsPerTx * L);
        const uint32_t sq = rem / L;
        const uint32_t el = rem - sq * L;
        const uint32_t p0 = lane;
        const uint32_t p1 = lane + kSimtWarpSize;
        bool hit0 = false;
        bool hit1 = false;
        if (p0 < R && p0 != self) {
            const auto tgt = split32_route_target(mode, self, p0, el);
            hit0 = (tgt.worker == worker && tgt.sq_slot == sq && tgt.phase == ph);
        }
        if (p1 < R && p1 != self) {
            const auto tgt = split32_route_target(mode, self, p1, el);
            hit1 = (tgt.worker == worker && tgt.sq_slot == sq && tgt.phase == ph);
        }
        const uint32_t m0 = asc_ballot(hit0);
        const uint32_t m1 = asc_ballot(hit1);
        const uint32_t cnt0 = __popc(m0);
        if (hit0) {
            const uint32_t idx = start + __popc(m0 & lower);
            if (idx < kSplit32MaxBuckets) {
                ub_own_map[p0 * L + el] = static_cast<uint8_t>(idx);
                auto* bi = ub_bucket_info + idx;
                bi->peer = p0;
                bi->e_local = el;
                bi->phase = ph;
                bi->sq_slot = sq;
            }
        }
        if (hit1) {
            const uint32_t idx = start + cnt0 + __popc(m1 & lower);
            if (idx < kSplit32MaxBuckets) {
                ub_own_map[p1 * L + el] = static_cast<uint8_t>(idx);
                auto* bi = ub_bucket_info + idx;
                bi->peer = p1;
                bi->e_local = el;
                bi->phase = ph;
                bi->sq_slot = sq;
            }
        }
    }
    if constexpr (kSplit32PackedInbox != 0u) {
        asc_syncthreads();
        if (tid < R) {
            bool seen_owned = false;
            for (uint32_t step = 0u; step < L; ++step) {
                const uint32_t el = L - 1u - step;
                const uint32_t idx = tid * L + el;
                if (ub_own_map[idx] < kSplit32MaxBuckets) {
                    seen_owned = true;
                } else if (seen_owned) {
                    ub_own_map[idx] = uint8_t{0xfeu};
                }
            }
        }
    }
}

inline constexpr uint32_t kSplit32ScanThreads = 1024u;

// 1024-thread pure-UB SIMT VF: scans single-shot MTE2-loaded topk_idx from UB (6 iters/thread @ 6144!).
// When CountPacked=false (default for WQE_MODE<=1 single-chunk packed inbox), skips 0xfe counting
// completely so Wave 0 (e0, base_row=0) ignites the wire at baseline t=6.6 us, and
// vf_split32_tx_count_packed_bases runs right after e0 Doorbells (100% hidden behind e0 wire flight!).
template <uint32_t TopK, bool ZeroCounters = false, bool CountPacked = false, bool FinalizeBases = false>
__simt_vf__ __aicore__ __launch_bounds__(kSplit32ScanThreads)
void vf_split32_tx_route_ub(
    __ubuf__ const uint64_t* ub_idx,
    __gm__ const uint32_t* topk_weights,
    __ubuf__ const uint8_t* ub_own_map,
    __ubuf__ Split32UbRouteEntry* ub_routes,
    __ubuf__ uint32_t* ub_bucket_cnt,
    __ubuf__ uint32_t* ub_err,
    __ubuf__ uint32_t* ub_exp_base,
    __gm__ SrcRouteEntry* src_routes,
    uint32_t li_begin,
    uint32_t li_count,
    uint32_t runtime_p,
    uint32_t R,
    uint32_t L,
    uint32_t E,
    uint32_t cap_per_exp,
    uint32_t recv_cap_per_src
) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    if constexpr (ZeroCounters) {
        if (tid < 8u) ub_err[tid] = 0u;
        if (tid < kSplit32MaxBuckets) ub_bucket_cnt[tid] = 0u;
        if constexpr (CountPacked && kSplit32PackedInbox != 0u) {
            for (uint32_t i = tid; i < E; i += kSplit32ScanThreads) ub_exp_base[i] = 0u;
        }
        asc_syncthreads();
    }
    const uint32_t P = TopK ? TopK : runtime_p;
    for (uint32_t k = tid; k < li_count; k += kSplit32ScanThreads) {
        const uint64_t e = ub_idx[k];
        if (e == ~uint64_t{0}) continue;
        const uint32_t li = li_begin + k;
        if (e >= E) {
            if (asc_atomic_add(ub_err, 1u) == 0u) {
                ub_err[1] = static_cast<uint32_t>(ErrorCode::kInvalidParamOrRoute);
                ub_err[2] = li;
                ub_err[3] = E;
                ub_err[4] = static_cast<uint32_t>(e);
            }
            continue;
        }
        const uint8_t bucket = ub_own_map[e];
        if (bucket >= kSplit32MaxBuckets) {
            if constexpr (CountPacked && kSplit32PackedInbox != 0u) {
                if (bucket == uint8_t{0xfeu}) {
                    asc_atomic_add(ub_exp_base + e, 1u);
                }
            }
            continue;
        }
        const uint32_t slot = asc_atomic_add(ub_bucket_cnt + bucket, 1u);
        if (slot >= cap_per_exp) {
            if (asc_atomic_add(ub_err, 1u) == 0u) {
                ub_err[1] = static_cast<uint32_t>(ErrorCode::kInsufficientCapacity);
                ub_err[2] = static_cast<uint32_t>(e);
                ub_err[3] = cap_per_exp;
                ub_err[4] = slot + 1u;
            }
            continue;
        }
        const uint32_t t = li / P;
        if (slot < kSplit32UbRouteCap) {
            auto* uent = ub_routes + static_cast<uint32_t>(bucket) * kSplit32UbRouteCap + slot;
            uent->li = li;
            uent->token = t;
        } else {
            auto* entry = src_routes + e * cap_per_exp + slot;
            asc_stcg(&entry->token_topk_idx, li);
            const uint32_t alpha = (topk_weights != nullptr) ? topk_weights[li] : 0u;
            const uint64_t hi_pair = (static_cast<uint64_t>(t) << 32u) | static_cast<uint64_t>(alpha);
            asc_stcg(reinterpret_cast<__gm__ uint64_t*>(&entry->alpha_bits), hi_pair);
        }
    }
    if constexpr (CountPacked && FinalizeBases && kSplit32PackedInbox != 0u) {
        asc_syncthreads();
        if (tid < R) {
            uint32_t sum = 0u;
            for (uint32_t el = 0u; el < L; ++el) {
                const uint32_t idx = tid * L + el;
                const uint8_t tag = ub_own_map[idx];
                uint32_t c = 0u;
                if (tag < kSplit32MaxBuckets) {
                    c = ub_bucket_cnt[tag];
                    ub_exp_base[idx] = sum;
                    if (sum + c > recv_cap_per_src) {
                        if (asc_atomic_add(ub_err, 1u) == 0u) {
                            ub_err[1] = static_cast<uint32_t>(ErrorCode::kInsufficientCapacity);
                            ub_err[2] = idx;
                            ub_err[3] = recv_cap_per_src;
                            ub_err[4] = sum + c;
                        }
                    }
                } else if (tag == uint8_t{0xfeu}) {
                    c = ub_exp_base[idx];
                }
                sum += c;
            }
        }
    }
}

// 1024-thread pure-UB SIMT VF: computes sparse 0xfe base_row offsets for e1..eL-1 directly from the
// already-UB-resident topk_idx right AFTER e0 Doorbells have ignited the wire (~2 us, 100% overlapped!).
template <int = 0>
__simt_vf__ __aicore__ __launch_bounds__(kSplit32ScanThreads)
void vf_split32_tx_count_packed_bases(
    __ubuf__ const uint64_t* ub_idx,
    __ubuf__ const uint8_t* ub_own_map,
    __ubuf__ const uint32_t* ub_bucket_cnt,
    __ubuf__ uint32_t* ub_exp_base,
    __ubuf__ uint32_t* ub_err,
    uint32_t li_count,
    uint32_t R,
    uint32_t L,
    uint32_t E,
    uint32_t recv_cap_per_src
) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    for (uint32_t i = tid; i < E; i += kSplit32ScanThreads) ub_exp_base[i] = 0u;
    asc_syncthreads();
    for (uint32_t k = tid; k < li_count; k += kSplit32ScanThreads) {
        const uint64_t e = ub_idx[k];
        if (e < E && ub_own_map[e] == uint8_t{0xfeu}) {
            asc_atomic_add(ub_exp_base + e, 1u);
        }
    }
    asc_syncthreads();
    if (tid < R) {
        uint32_t sum = 0u;
        for (uint32_t el = 0u; el < L; ++el) {
            const uint32_t idx = tid * L + el;
            const uint8_t tag = ub_own_map[idx];
            uint32_t c = 0u;
            if (tag < kSplit32MaxBuckets) {
                c = ub_bucket_cnt[tag];
                ub_exp_base[idx] = sum;
                if (sum + c > recv_cap_per_src) {
                    if (asc_atomic_add(ub_err, 1u) == 0u) {
                        ub_err[1] = static_cast<uint32_t>(ErrorCode::kInsufficientCapacity);
                        ub_err[2] = idx;
                        ub_err[3] = recv_cap_per_src;
                        ub_err[4] = sum + c;
                    }
                }
            } else if (tag == uint8_t{0xfeu}) {
                c = ub_exp_base[idx];
            }
            sum += c;
        }
    }
}

// 1-warp SIMT VF: 16-lane single-cycle check for Phase 0 rank_cq barrier across TX workers 0..15.
template <int = 0>
__simt_vf__ __aicore__ __launch_bounds__(kSimtWarpSize)
void vf_split32_check_phase0_done(
    __gm__ uint32_t* phase0_done_slots,
    uint32_t epoch,
    __ubuf__ uint32_t* out_ready
) {
    constexpr uint32_t kStrideU32 = static_cast<uint32_t>(kSplit32ReadyStrideBytes / sizeof(uint32_t));
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
    const bool pending = (lane < kSplit32TxWorkers) && (asc_ldcg(phase0_done_slots + lane * kStrideU32) != epoch);
    const uint32_t mask = asc_ballot(pending);
    if (lane == 0u) out_ready[0] = (mask == 0u) ? 1u : 0u;
}

// 512-thread single-shot UB SIMT VF: RX Stage-1 route scan (reads MTE2-loaded topk_idx from UB!).
// - All 16 RX cores write expect_mask & return_map for their disjoint [t0, t1) slice.
// - Owner cores (CollectSelf=true) also collect self routes for self_global_e directly into UB!
template <uint32_t TopK, bool CollectSelf>
__simt_vf__ __aicore__ __launch_bounds__(kDispatchSimtMetaThreads)
void vf_split32_rx_route_ub(
    __ubuf__ const uint64_t* ub_idx,
    __gm__ const uint32_t* topk_weights,
    __ubuf__ UbRouteEntry* ub_self_routes,
    __ubuf__ uint32_t* ub_self_cnt,
    __ubuf__ uint32_t* ub_err,
    __gm__ uint32_t* expect,
    __gm__ uint32_t* ret,
    __gm__ uint64_t* self_meta_gm,
    uint32_t begin,
    uint32_t rows,
    uint32_t t0,
    uint32_t t1,
    uint32_t Tmax,
    uint32_t runtime_p,
    uint32_t E,
    uint32_t self_rank_e0,
    uint32_t self_global_e,
    uint32_t cap_per_exp,
    uint32_t self_meta_stride_u64 = 1u
) {
    const uint32_t P = TopK ? TopK : runtime_p;
    const uint32_t K = kSimtWarpSize / P;
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x) % kSimtWarpSize;
    const uint32_t within = lane / P;
    const uint32_t p = lane - within * P;
    const uint32_t step_rows = (kDispatchSimtMetaThreads / kSimtWarpSize) * K;
    const uint32_t base_i = (static_cast<uint32_t>(threadIdx.x) / kSimtWarpSize) * K + within;

    for (uint32_t off = 0u; off < rows; off += step_rows) {
        const uint32_t i = off + base_i;
        const bool active = (within < K && i < rows);
        const uint64_t e = active ? ub_idx[i * P + p] : ~uint64_t{0};
        const bool valid = (e < E);
        const uint32_t bits = asc_ballot(valid);
        if (!active) continue;
        const uint32_t t = begin + i;
        const uint32_t li = t * P + p;
        if (t >= t0 && t < t1) {
            if (!p) asc_stcg(expect + t, simt::token_vote(bits, lane, P));
            asc_stcg(ret + li, valid ? (p * Tmax + t) : kNone);
        }
        if (!valid) {
            if (e != ~uint64_t{0} && asc_atomic_add(ub_err, 1u) == 0u) {
                ub_err[1] = static_cast<uint32_t>(ErrorCode::kInvalidParamOrRoute);
                ub_err[2] = li;
                ub_err[3] = E;
                ub_err[4] = static_cast<uint32_t>(e);
            }
            continue;
        }
        if constexpr (CollectSelf) {
            const uint32_t eu = static_cast<uint32_t>(e);
            if constexpr (kSplit32PackedInbox != 0u) {
                if (eu >= self_rank_e0 && eu < self_global_e) {
                    asc_atomic_add(ub_err + 7u, 1u);
                }
            }
            if (eu == self_global_e) {
                const uint32_t slot = asc_atomic_add(ub_self_cnt, 1u);
                if (slot >= cap_per_exp) {
                    if (asc_atomic_add(ub_err, 1u) == 0u) {
                        ub_err[1] = static_cast<uint32_t>(ErrorCode::kInsufficientCapacity);
                        ub_err[2] = self_global_e;
                        ub_err[3] = cap_per_exp;
                        ub_err[4] = slot + 1u;
                    }
                    continue;
                }
                const uint32_t alpha = (topk_weights != nullptr) ? topk_weights[li] : 0u;
                const uint64_t wm = simt::pack_wire_meta_8b(li, alpha);
                if (slot < kSplit32RxSelfUbCap) {
                    ub_self_routes[slot].wire_meta = wm;
                    ub_self_routes[slot].token = t;
                } else if constexpr (kSplit32PackedInbox == 0u) {
                    asc_stcg(self_meta_gm + static_cast<uint64_t>(slot) * self_meta_stride_u64, wm);
                } else {
                    if (asc_atomic_add(ub_err, 1u) == 0u) {
                        ub_err[1] = static_cast<uint32_t>(ErrorCode::kInsufficientCapacity);
                        ub_err[2] = self_global_e;
                        ub_err[3] = kSplit32RxSelfUbCap;
                        ub_err[4] = slot + 1u;
                    }
                }
            }
        }
    }
}

// 1-warp SIMT VF: zero RX owner/helper UB state + GM CopyTask states + ring_rem in parallel.
template <int = 0>
__simt_vf__ __aicore__ __launch_bounds__(kSimtWarpSize)
void vf_split32_rx_init(
    __ubuf__ SourceProgress* state,
    __ubuf__ uint32_t* ub_final,
    __ubuf__ uint32_t* ub_err,
    __gm__ CopyTask* tasks,
    __gm__ uint8_t* ring_rem_base,
    uint32_t R,
    uint32_t is_owner
) {
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
    if (lane < 8u) ub_err[lane] = 0u;
    if (is_owner != 0u) {
        if (lane < kTaskSlots) asc_stcg(&tasks[lane].state, uint64_t{0});
        if (lane < kAsyncCopyRingDepth) {
            auto* rem = reinterpret_cast<__gm__ uint32_t*>(ring_rem_base + static_cast<uint64_t>(lane) * kSignalStrideBytes);
            asc_stcg(rem, 0u);
        }
        #pragma unroll
        for (uint32_t group = 0u; group < 2u; ++group) {
            const uint32_t src = lane + group * kSimtWarpSize;
            if (src < R) {
                auto* p = state + src;
                p->base = 0u;
                p->count = 0u;
                p->arrived = 0u;
                p->used = 0u;
                ub_final[src] = 0u;
            }
        }
        asc_threadfence();
    }
}

// 1-warp SIMT VF: 2-pass parallel probe of 64-byte-strided 8-byte count-in-Ready slots for expert `my_e`.
// Zero inbox_counts reads, zero 0..e-1 prefix sums, zero chunk_ready batch division!
template <int = 0>
__simt_vf__ __aicore__ __launch_bounds__(kSimtWarpSize)
void vf_split32_probe_arrivals(
    __ubuf__ SourceProgress* state,
    __ubuf__ uint32_t* ub_final,
    __ubuf__ ArrivalSegment* segments,
    __ubuf__ ArrivalResult* result,
    __gm__ uint64_t* ready_base,
    __gm__ uint32_t* stats,
    uint32_t R,
    uint32_t L,
    uint32_t self,
    uint32_t epoch,
    uint32_t my_e,
    uint32_t first,
    uint32_t known_total,
    uint32_t cap_per_exp
) {
    constexpr uint32_t kStrideU64 = static_cast<uint32_t>(kSplit32ReadyStrideBytes / sizeof(uint64_t));
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
    uint32_t available[2] = {0u, 0u};
    uint32_t sum = 0u;
    uint32_t overflow = 0u;
    bool missing = false;
    uint32_t total = known_total;
    uint32_t pair = 0u;
    uint32_t pending = 0u;
    uint32_t valid = 0u;

    bool skip_gm_probe = false;
    if constexpr (kSplit32RxMode >= 1u) {
        #pragma unroll
        for (uint32_t group = 0u; group < 2u; ++group) {
            const uint32_t src = lane + group * kSimtWarpSize;
            if (src < R) available[group] = state[src].arrived - state[src].used;
        }
        pair = available[0] + available[1];
        pending = asc_reduce_add(pair);
        if (pending >= kBlockM) {
            skip_gm_probe = true;
            valid = kBlockM;
        }
    }

    if (!skip_gm_probe) {
        #pragma unroll
        for (uint32_t group = 0u; group < 2u; ++group) {
            const uint32_t src = lane + group * kSimtWarpSize;
            if (src >= R) continue;
            auto* p = state + src;
            if (src != self && ub_final[src] == 0u) {
                const uint64_t slot_idx = static_cast<uint64_t>(my_e) * R + src;
                const uint64_t packed = asc_ldcg(ready_base + slot_idx * kStrideU64);
                if (expert_ready_epoch(packed) == epoch) {
                    const uint32_t arr = expert_ready_rows(packed);
                    const uint32_t b_row = expert_ready_base(packed);
                    const bool fin = expert_ready_final(packed);
                    const uint32_t end_row = (kSplit32PackedInbox != 0u) ? (b_row + arr) : arr;
                    if (end_row > cap_per_exp) {
                        overflow = end_row;
                    } else {
                        if constexpr (kSplit32PackedInbox != 0u) {
                            p->base = b_row;
                        }
                        if (arr > p->arrived) p->arrived = arr;
                        if (fin) {
                            p->count = arr;
                            ub_final[src] = 1u;
                            if (stats != nullptr) asc_stcg(stats + static_cast<uint64_t>(src) * L + my_e, arr);
                        }
                    }
                }
            }
            if (ub_final[src] != 0u) {
                sum += p->count;
            } else {
                missing = true;
            }
            available[group] = p->arrived - p->used;
        }

        if (known_total == kNone) {
            const uint32_t bad = asc_ballot(overflow != 0u);
            if (bad != 0u) {
                if (lane == 0u) {
                    result->total = kNone;
                    result->valid = 0u;
                    result->segments = 0u;
                }
                if (overflow != 0u && (bad & ((1u << lane) - 1u)) == 0u) result->overflow = overflow;
                return;
            }
            if (asc_ballot(missing) == 0u) total = asc_reduce_add(sum);
        }

        pair = available[0] + available[1];
        pending = asc_reduce_add(pair);
        valid = simt::arrival_block_rows(pending, first, total);
    }
    if (lane == 0u) {
        result->overflow = 0u;
        result->total = total;
        result->valid = valid;
        result->segments = 0u;
    }
    if (valid == 0u) return;

    const uint32_t pos = simt::warp_prefix_sum(pair, lane) - pair;
    const uint32_t a = simt::take_rows(pos, available[0], valid);
    const uint32_t b = simt::take_rows(pos + available[0], available[1], valid);
    const uint32_t m0 = asc_ballot(a != 0u);
    const uint32_t m1 = asc_ballot(b != 0u);
    const uint32_t lower = (1u << lane) - 1u;
    const uint32_t j = __popc(m0 & lower) + __popc(m1 & lower);
    if (lane == 0u) result->segments = __popc(m0) + __popc(m1);
    #pragma unroll
    for (uint32_t group = 0u; group < 2u; ++group) {
        const uint32_t take = group ? b : a;
        if (take == 0u) continue;
        const uint32_t src = lane + group * kSimtWarpSize;
        auto* p = state + src;
        auto* seg = segments + j + (group && a != 0u);
        seg->src = src;
        seg->local_row = p->used;
        seg->payload_row = (kSplit32PackedInbox != 0u)
            ? (src * cap_per_exp + p->base + p->used)
            : ((my_e * R + src) * cap_per_exp + p->used);
        seg->dst_row = pos + (group ? available[0] : 0u);
        p->used += take;
    }
}

// 128-thread SIMT VF: decode Split32 routed block (reading self rows directly from UB!)
// AND directly publish 7 deterministic per-helper SPSC tickets in the SAME VF
// (ZERO atomics, ZERO CAS, ZERO vf_claim_task VF on helpers!).
template <int = 0>
__simt_vf__ __aicore__ __launch_bounds__(kDispatchSimtEmitThreads)
void vf_split32_emit_block_plan(
    __ubuf__ const ArrivalSegment* segments,
    uint32_t nseg,
    __ubuf__ const UbRouteEntry* ub_self_routes,
    __ubuf__ uint32_t* ub_row_src,
    __ubuf__ uint32_t* ub_row_token,
    __ubuf__ uint32_t* ub_row_seq,
    __ubuf__ uint32_t* ub_src_end,
    __ubuf__ uint32_t* ub_err,
    __gm__ uint64_t* inbox_meta_gm,
    __gm__ uint32_t* block_desc_gm,
    __gm__ uint32_t* row_desc_gm,
    __gm__ Split32BlockJob* job,
    __gm__ Split32TicketSlot* helper_rings,
    uint32_t num_rx_helpers,
    uint32_t total_helpers,
    uint32_t offload_chunks,
    uint32_t self_prepacked,
    uint32_t slot,
    uint32_t gen,
    uint32_t job_idx,
    uint32_t owner_id,
    uint32_t self_rank,
    uint32_t P,
    uint32_t Tmax,
    uint32_t epoch,
    uint32_t b,
    uint32_t e_local,
    uint32_t first,
    uint32_t valid,
    uint32_t meta_stride_u64 = 1u,
    uint32_t routed_b = 0u
) {
    const uint32_t m = static_cast<uint32_t>(threadIdx.x);
    if (m < 8u) ub_err[m] = 0u;
    asc_syncthreads();

    if (m == 0u) {
        asc_stcg(block_desc_gm + 0u, epoch);
        asc_stcg(block_desc_gm + 1u, b);
        asc_stcg(block_desc_gm + 2u, static_cast<uint32_t>(BlockKind::kRouted));
        asc_stcg(block_desc_gm + 3u, e_local);
        asc_stcg(block_desc_gm + 4u, first);
        asc_stcg(block_desc_gm + 5u, valid);
    }
    if (job != nullptr && m < kSplit32ChunksPerBlock) {
        auto* cm = job->chunks + m;
        asc_stcg(&cm->b, b);
        asc_stcg(&cm->slot, slot);
        asc_stcg(&cm->gen, gen);
        asc_stcg(&cm->valid, valid);
        asc_stcg(&cm->owner_id, owner_id);
        asc_stcg(&cm->e_local, e_local);
        asc_stcg(&cm->n_chunks, (valid + kSplit32ChunkRows - 1u) / kSplit32ChunkRows);
    }

    if (m < valid) {
        uint32_t lo = 0u, hi = nseg;
        while (lo + 1u < hi) {
            const uint32_t mid = (lo + hi) >> 1u;
            if (m >= segments[mid].dst_row) lo = mid;
            else hi = mid;
        }
        const uint32_t offset = m - segments[lo].dst_row;
        const uint32_t cur_src = segments[lo].src;
        const uint32_t local_idx = segments[lo].local_row + offset;
        const uint32_t flat_row = segments[lo].payload_row + offset;

        uint64_t rec = 0ull;
        if (cur_src == self_rank && local_idx < kSplit32RxSelfUbCap) {
            rec = ub_self_routes[local_idx].wire_meta;
        } else {
            rec = asc_ldcg(inbox_meta_gm + static_cast<uint64_t>(flat_row) * meta_stride_u64);
        }
        const bool ok = ((static_cast<uint32_t>(rec) & kWireArrivalBit) != 0u);
        uint32_t tok_topk = 0u, alpha_bits = 0u;
        simt::unpack_wire_meta_8b(rec, tok_topk, alpha_bits);
        const uint32_t token = P == 6u ? tok_topk / 6u : P == 8u ? tok_topk / 8u :
                               P == 32u ? tok_topk / 32u : tok_topk / P;
        const uint32_t topk_pos = tok_topk - token * P;
        const uint32_t rid = topk_pos * Tmax + token;
        const uint64_t max_rids = static_cast<uint64_t>(P) * Tmax;
        if (!ok || token >= Tmax || topk_pos >= P || static_cast<uint64_t>(rid) >= max_rids) {
            if (asc_atomic_add(ub_err, 1u) == 0u) {
                ub_err[1] = static_cast<uint32_t>(ErrorCode::kInvalidParamOrRoute);
                ub_err[2] = b;
                ub_err[3] = Tmax;
                ub_err[4] = token;
            }
        } else {
            const uint32_t rbase = m * 5u;
            asc_stcg(row_desc_gm + rbase + 0u, cur_src);
            asc_stcg(row_desc_gm + rbase + 1u, token);
            asc_stcg(row_desc_gm + rbase + 2u, topk_pos);
            asc_stcg(row_desc_gm + rbase + 3u, rid);
            asc_stcg(row_desc_gm + rbase + 4u, alpha_bits);
            const uint32_t copy_src = (self_prepacked != 0u && cur_src == self_rank) ? kNone : cur_src;
            ub_row_src[m] = copy_src;
            ub_row_token[m] = token;
            ub_row_seq[m] = flat_row;
            ub_src_end[m] = (lo + 1u < nseg) ? segments[lo + 1u].dst_row : valid;
            if (job != nullptr && (kSplit32RxMode == 1u || kSplit32RxMode == 2u || m >= kSplit32ChunkRows)) {
                const uint32_t c_id = m / kSplit32ChunkRows;
                const uint32_t c_off = m - c_id * kSplit32ChunkRows;
                auto* cm = job->chunks + c_id;
                asc_stcg(cm->row_src + c_off, copy_src);
                asc_stcg(cm->row_token + c_off, token);
                asc_stcg(cm->row_seq + c_off, flat_row);
            }
        }
    }
    asc_threadfence();
    if constexpr (kSplit32RxMode != 1u) {
        if (helper_rings != nullptr && total_helpers > 0u) {
            asc_syncthreads();
            constexpr uint32_t kTicketsPerBlk =
                (kSplit32RxMode == 2u) ? kSplit32ChunksPerBlock : kSplit32OffloadChunks;
            if (ub_err[0] == 0u && m < kTicketsPerBlk) {
                // Blocks [0 .. rx_only_blocks) route ONLY to dedicated RX helpers (0..num_rx_helpers-1).
                // In RX_MODE=2/3, b >= rx_only_blocks starts at TX helpers (w8..15 first, finishing at
                // ~35-41 us) with an exact gap-free per-helper sequence bijection (ZERO CAS/atomics!).
#ifndef DG_SPLIT32_RX_ONLY_MULT
#define DG_SPLIT32_RX_ONLY_MULT 1u
#endif
                constexpr uint32_t kRxOnlyMult = static_cast<uint32_t>(DG_SPLIT32_RX_ONLY_MULT);
                const uint32_t rx_only_blocks = (kSplit32RxMode >= 2u)
                    ? kSplit32RxOnlyBlocks
                    : (kRxOnlyMult * num_rx_helpers);
                uint32_t h = 0u;
                uint32_t seq = 0u;
                if (routed_b < rx_only_blocks) {
                    const uint32_t g_idx = routed_b * kTicketsPerBlk + m;
                    h = g_idx % num_rx_helpers;
                    seq = g_idx / num_rx_helpers;
                } else {
                    const uint32_t g2 = (routed_b - rx_only_blocks) * kTicketsPerBlk + m;
                    if constexpr (kSplit32RxMode >= 2u) {
                        h = (num_rx_helpers + g2) % total_helpers;
                        const uint32_t pre_chunks = rx_only_blocks * kTicketsPerBlk;
                        const uint32_t h_base = (h < num_rx_helpers)
                            ? ((pre_chunks / num_rx_helpers) +
                               ((h < (pre_chunks % num_rx_helpers)) ? 1u : 0u))
                            : 0u;
                        seq = h_base + g2 / total_helpers;
                    } else {
                        h = g2 % total_helpers;
                        seq = (h < num_rx_helpers) ? (kRxOnlyMult * kTicketsPerBlk + g2 / total_helpers)
                                                   : (g2 / total_helpers);
                    }
                }
                auto* ts = helper_rings +
                           static_cast<uint64_t>(h) * kSplit32HelperRingDepth +
                           (seq & (kSplit32HelperRingDepth - 1u));
                const uint32_t chunk_id = (kSplit32RxMode == 2u) ? m : (m + 1u);
                const uint64_t pay = (job != nullptr && m < offload_chunks)
                    ? ((static_cast<uint64_t>(job_idx) << 8u) | static_cast<uint64_t>(chunk_id))
                    : kSplit32DummyTicketPayload;
                asc_stcg(&ts->payload, pay);
                asc_threadfence();
                asc_stcg(&ts->stamp, (static_cast<uint64_t>(epoch) << 32u) | static_cast<uint64_t>(seq));
            }
            asc_threadfence();
        }
    }
}

// 1-warp SIMT local-abort poll: replaces 1 + kNumPools (6) serial scalar asc_load_dev reads
// (~1.4 us) with 1 parallel asc_ldcg + asc_ballot (~0.35 us) on the DEnd critical path.
template <int = 0>
__simt_vf__ __aicore__ __launch_bounds__(kSimtWarpSize)
void vf_poll_local_abort(
    __gm__ uint32_t* local_stop_ptr,
    __gm__ uint32_t* abort_slots_ptr,
    uint32_t epoch, __ubuf__ uint32_t* out_hit
) {
    constexpr uint32_t kSigWords = static_cast<uint32_t>(kSignalStrideBytes / sizeof(uint32_t));
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
    bool hit = false;
    if (lane == 0u) {
        if (asc_ldcg(local_stop_ptr) == epoch) hit = true;
    } else if (lane <= kNumPools) {
        if (asc_ldcg(abort_slots_ptr + (lane - 1u) * kSigWords) == epoch) hit = true;
    }
    const uint32_t mask = asc_ballot(hit);
    if (lane == 0u) out_hit[0] = mask;
}

// 1-warp SIMT abort poll: replaces 1 + kNumPools + R (70) serial scalar asc_load_dev reads
// (~10-11 us per call on A5) with 3 parallel asc_ldcg + asc_ballot (~0.4 us).
template <int = 0>
__simt_vf__ __aicore__ __launch_bounds__(kSimtWarpSize)
void vf_poll_any_stop(
    __gm__ uint32_t* local_stop_ptr,
    __gm__ uint32_t* abort_slots_ptr,
    __gm__ uint32_t* peer_abort_ptr,
    uint32_t R, uint32_t epoch, __ubuf__ uint32_t* out_hit
) {
    constexpr uint32_t kSigWords = static_cast<uint32_t>(kSignalStrideBytes / sizeof(uint32_t));
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
    bool hit = false;
    if (lane == 0u) {
        if (asc_ldcg(local_stop_ptr) == epoch) hit = true;
    } else if (lane <= kNumPools) {
        if (asc_ldcg(abort_slots_ptr + (lane - 1u) * kSigWords) == epoch) hit = true;
    }
    for (uint32_t r = lane; r < R; r += kSimtWarpSize) {
        if (asc_ldcg(peer_abort_ptr + r * kSigWords) == epoch) hit = true;
    }
    const uint32_t mask = asc_ballot(hit);
    if (lane == 0u) out_hit[0] = mask;
}

// 1-warp SIMT barrier-tag check: replaces pool_size (16..32) serial scalar asc_load_dev reads
// (~2.5-5.5 us on A5) with 1 parallel asc_ldcg + asc_ballot (~0.4 us).
template <int = 0>
__simt_vf__ __aicore__ __launch_bounds__(kSimtWarpSize)
void vf_check_barrier_tags(
    __gm__ uint64_t* tags, uint32_t pool_size, uint32_t epoch, uint32_t phase, __ubuf__ uint32_t* out_ready
) {
    constexpr uint32_t kSigWords64 = static_cast<uint32_t>(kSignalStrideBytes / sizeof(uint64_t));
    const uint32_t lane = threadIdx.x;
    bool pending = false;
    for (uint32_t w = lane; w < pool_size; w += kSimtWarpSize) {
        const uint64_t tag = asc_ldcg(tags + w * kSigWords64);
        if (static_cast<uint32_t>(tag >> 32u) != epoch ||
            static_cast<uint32_t>(tag & 0xffffffffu) < phase) {
            pending = true;
        }
    }
    const uint32_t mask = asc_ballot(pending);
    if (lane == 0u) out_ready[0] = (mask == 0u) ? 1u : 0u;
}

// One warp per peer. Only one worker owns each remote peer and each self expert.
template <bool Publish>
__simt_vf__ __aicore__ __launch_bounds__(kDispatchSimtMetaThreads)
void vf_route_counts(__ubuf__ const UbPeerInfo* peers, __ubuf__ uint8_t* own, __ubuf__ uint32_t* cnt,
                     __ubuf__ uint32_t* err, __ubuf__ uint32_t* prefix, __ubuf__ uint8_t* ub_route_map,
                     uint32_t R, uint32_t L,
                     uint32_t self, uint32_t worker, uint32_t workers, uint64_t count_off, uint32_t epoch,
                     __gm__ CopyTask* tasks) {
    const uint32_t tid = threadIdx.x, lane = tid % kSimtWarpSize;
    if constexpr (!Publish) {
        if (tid < 8u) err[tid] = 0u;
        if (worker < kMaxParallelOwners && tid < kTaskSlots) asc_stcg(&tasks[tid].state, uint64_t{0});
        asc_syncthreads();
    } else if (err[0]) return;
    for (uint32_t peer = tid / kSimtWarpSize; peer < R; peer += kDispatchSimtMetaThreads / kSimtWarpSize) {
        if (peer != self && !(peers[peer].flags & kPeerFlagOwned)) {
            if constexpr (!Publish) {
                if (lane < L) {
                    own[peer * L + lane] = 0u;
                    ub_route_map[peer * L + lane] = uint8_t{0xffu};
                }
            }
            continue;
        }
        const uint32_t e = peer * L + lane;
        if constexpr (!Publish) {
            uint32_t cache_base = kUbRouteCacheMaxExperts;
            if (peer != self && (peers[peer].flags & kPeerFlagUsesQp) != 0u) {
                if (lane == 0u) cache_base = asc_atomic_add(err + 7u, L);
                cache_base = asc_shfl(cache_base, 0);
            }
            if (lane < L) {
                own[e] = peer == self ? 0u : 1u;
                cnt[e] = 0u;
                const uint32_t cidx = cache_base + lane;
                ub_route_map[e] = (cidx < kUbRouteCacheMaxExperts) ? static_cast<uint8_t>(cidx) : uint8_t{0xffu};
            }
        } else {
            const uint32_t shift = expert_send_shift(self, L);
            const uint32_t n = lane < L ? cnt[e] : 0u;
            const uint32_t el_pos = lane < L ? send_pos_to_expert(lane, shift, L) : 0u;
            const uint32_t n_pos = lane < L ? cnt[peer * L + el_pos] : 0u;
            const uint32_t end = simt::warp_prefix_sum(n_pos, lane);
            if (lane < L && own[e]) {
                auto* dst = reinterpret_cast<__gm__ uint64_t*>(peers[peer].remote_active_base + count_off);
                asc_stcg(dst + lane, simt::pack_epoch_count(epoch, n));
                auto* pref = prefix + peer * (L + 1u);
                if (!lane) pref[0] = 0u;
                pref[lane + 1u] = end;
            }
        }
    }
    if constexpr (!Publish) {
        asc_syncthreads();
        const uint32_t local = worker + tid * workers;
        if (local < L) own[self * L + local] = 2u;
    }
    // No asc_threadfence() here:
    // - For !Publish, tasks[].state resets are fenced by barrier_ddr() after scan_tiles before
    //   store_barrier_tag(2u).
    // - For Publish, remote PeerMem epoch_count writes drain asynchronously in parallel with
    //   init_fast_wqe_send (vf_probe_arrivals handles count/ready in any order; DEnd barrier
    //   and receiver completion guarantee full visibility before epoch reuse).
}

// Only complete tokens participate. Padding lanes still join the warp vote.
template <uint32_t TopK>
__simt_vf__ __aicore__ __launch_bounds__(kDispatchSimtMetaThreads)
void vf_route_tile(__ubuf__ uint64_t* idx, __ubuf__ const uint32_t* wgt, __ubuf__ const uint8_t* own,
                   __ubuf__ const uint8_t* ub_route_map, __ubuf__ UbRouteEntry* ub_routes,
                   __ubuf__ uint32_t* cnt, __ubuf__ uint32_t* err, __gm__ uint32_t* expect,
                   __gm__ uint32_t* ret, __gm__ SrcRouteEntry* routes, __gm__ uint64_t* self_meta,
                   uint32_t begin, uint32_t rows, uint32_t t0, uint32_t t1, uint32_t Tmax,
                   uint32_t runtime_p, uint32_t E, uint32_t self_first, uint32_t cap) {
    const uint32_t P = TopK ? TopK : runtime_p;
    const uint32_t K = kSimtWarpSize / P;
    const uint32_t lane = threadIdx.x % kSimtWarpSize;
    const uint32_t within = lane / P;
    const uint32_t p = lane - within * P;
    const uint32_t step_rows = (kDispatchSimtMetaThreads / kSimtWarpSize) * K;
    const uint32_t base_i = threadIdx.x / kSimtWarpSize * K + within;
    for (uint32_t off = 0u; off < rows; off += step_rows) {
        const uint32_t i = off + base_i;
        const bool active = within < K && i < rows;
        const uint64_t e = active ? idx[i * P + p] : ~uint64_t{0};
        const bool valid = e < E;
        const uint32_t bits = asc_ballot(valid);
        if (!active) continue;
        const uint32_t t = begin + i, li = t * P + p;
        if (t >= t0 && t < t1) {
            if (!p) asc_stcg(expect + t, simt::token_vote(bits, lane, P));
            asc_stcg(ret + li, valid ? p * Tmax + t : kNone);
        }
        if (!valid) {
            if (e != ~uint64_t{0} && asc_atomic_add(err, 1u) == 0u) {
                err[1] = static_cast<uint32_t>(ErrorCode::kInvalidParamOrRoute);
                err[2] = li;
                err[3] = E;
                err[4] = static_cast<uint32_t>(e);
            }
            continue;
        }
        const uint32_t owner = own[e];
        if (!owner) continue;
        const uint32_t slot = asc_atomic_add(cnt + e, 1u);
        if (slot >= cap) {
            if (asc_atomic_add(err, 1u) == 0u) {
                err[1] = static_cast<uint32_t>(ErrorCode::kInsufficientCapacity);
                err[2] = static_cast<uint32_t>(e);
                err[3] = cap;
                err[4] = slot + 1u;
            }
            continue;
        }
        const uint32_t alpha = (wgt != nullptr) ? wgt[i * P + p] : 0u;
        if (owner == 2u) {
            asc_stcg(self_meta + (e - self_first) * cap + slot, simt::pack_wire_meta_8b(li, alpha));
        } else {
            const uint8_t cmap = ub_route_map[e];
            if (cmap < kUbRouteCacheMaxExperts && slot < kUbRouteCacheCap) {
                auto* uent = ub_routes + static_cast<uint32_t>(cmap) * kUbRouteCacheCap + slot;
                uent->wire_meta = simt::pack_wire_meta_8b(li, alpha);
                uent->token = t;
            } else {
                auto* entry = routes + e * cap + slot;
                asc_stcg(&entry->token_topk_idx, li);
                const uint64_t hi_pair = (static_cast<uint64_t>(t) << 32u) | static_cast<uint64_t>(alpha);
                asc_stcg(reinterpret_cast<__gm__ uint64_t*>(&entry->alpha_bits), hi_pair);
            }
        }
    }
}

// 512-thread SIMT VF: fused Stage 1 + Stage 2a for pure-WRITE paths (MTE & URMA Peer-Mem Meta),
// !compact_rid, ANY T. Zero GM atomics; populates persistent ub_send_prefix directly from UB
// counts so Wave-0 payload writes can launch immediately before Stage 2b.
template <int = 0>
__simt_vf__ __aicore__ __launch_bounds__(kDispatchSimtMetaThreads)
void vf_stage12a_simt(
    __ubuf__ const UbPeerInfo* ub_peers,
    __ubuf__ uint32_t* ub_err,
    __ubuf__ uint8_t* ub_own,
    __ubuf__ uint32_t* ub_cnt,
    __ubuf__ uint32_t* ub_send_prefix,
    __gm__ uint64_t* topk_idx,
    __gm__ uint32_t* topk_weights,
    __gm__ uint32_t* expect_mask,
    __gm__ uint32_t* return_map,
    __gm__ uint32_t* src_expert_count,
    __gm__ SrcRouteEntry* src_routes,
    uint64_t inbox_meta_off,
    uint64_t inbox_cnt_r_off,
    uint32_t R,
    uint32_t r,
    uint32_t T,
    uint32_t Tmax,
    uint32_t P,
    uint32_t E,
    uint32_t L,
    uint32_t src_slot_cap,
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
        } else if ((ub_peers[peer].flags & kPeerFlagOwned) != 0u) {
            own = 1u;
        }
        ub_own[e] = own;
    }
    if (tid < 8u) ub_err[tid] = 0u;
    asc_syncthreads();

    const uint32_t slot_lim = (src_slot_cap < recv_slot_cap) ? src_slot_cap : recv_slot_cap;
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
                    if (slot >= slot_lim) {
                        if (asc_atomic_add(ub_err, 1u) == 0u) {
                            ub_err[1] = static_cast<uint32_t>(ErrorCode::kInsufficientCapacity);
                            ub_err[2] = eu;
                            ub_err[3] = slot_lim;
                            ub_err[4] = slot + 1u;
                        }
                    } else {
                        const uint32_t dst_peer = eu / L;
                        const uint32_t e_local = eu % L;
                        const uint32_t alpha_bits = (topk_weights != nullptr) ? asc_ldcg(topk_weights + li) : 0u;
                        const uint64_t wire = simt::pack_wire_meta_8b(li, alpha_bits);
                        const uint64_t meta_idx = (static_cast<uint64_t>(e_local) * R + r) * recv_slot_cap + slot;
                        auto* dst_meta = reinterpret_cast<__gm__ uint64_t*>(
                            static_cast<uintptr_t>(ub_peers[dst_peer].remote_active_base + inbox_meta_off));
                        asc_stcg(dst_meta + meta_idx, wire);
                        if (dst_peer != r) {
                            auto* dst_src = src_routes + (static_cast<uint64_t>(eu) * src_slot_cap + slot);
                            asc_stcg(&dst_src->token_topk_idx, li);
                            asc_stcg(&dst_src->reserved, t);
                        }
                    }
                }
            }
            if (in_slice) asc_stcg(expect_mask + t, mask);
        }
    }

    asc_syncthreads();
    if (ub_err[0] != 0u) return;

    asc_threadfence();
    asc_syncthreads();

    for (uint32_t eu = tid; eu < E; eu += kDispatchSimtMetaThreads) {
        if (ub_own[eu] == 0u) continue;
        const uint32_t dst_peer = eu / L;
        const uint32_t e_local = eu % L;
        const uint32_t cnt = ub_cnt[eu];
        auto* dst_cnt = reinterpret_cast<__gm__ uint64_t*>(
            static_cast<uintptr_t>(ub_peers[dst_peer].remote_active_base + inbox_cnt_r_off));
        asc_stcg(dst_cnt + e_local, simt::pack_epoch_count(epoch, cnt));
        if (dst_peer != r) asc_stcg(src_expert_count + eu, cnt);
    }

    // Build persistent UB send prefix directly from ub_cnt (zero GM reads!) for immediate Wave-0 push.
    constexpr uint32_t kSendFlags = kPeerFlagOwned | kPeerFlagPushPayload;
    if (ub_send_prefix != nullptr && tid < R && L <= kFastWqeMaxLocalExperts &&
        (ub_peers[tid].flags & kSendFlags) == kSendFlags) {
        const uint32_t shift = expert_send_shift(r, L);
        auto* pref = ub_send_prefix + tid * (L + 1u);
        pref[0] = 0u;
        uint32_t sent = 0u;
        for (uint32_t pos = 0u; pos < L; ++pos) {
            const uint32_t el = send_pos_to_expert(pos, shift, L);
            sent += ub_cnt[tid * L + el];
            pref[pos + 1u] = sent;
        }
    }
    asc_threadfence();
}

// 512-thread SIMT VF: zero-GM-atomic Stage 1 route scan & owned-expert bucketing for
// pure-QP fallback (!all_peermem_meta, !compact_rid, E <= 4096, ANY T).
template <int = 0>
__simt_vf__ __aicore__ __launch_bounds__(kDispatchSimtMetaThreads)
void vf_stage1_scan_owned_routes(
    __ubuf__ const UbPeerInfo* ub_peers,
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
        } else if ((ub_peers[peer].flags & kPeerFlagOwned) != 0u) {
            own = 1u;
        }
        ub_own[e] = own;
    }
    if (tid < 8u) ub_err[tid] = 0u;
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
                        auto* dst = src_routes + (static_cast<uint64_t>(eu) * src_slot_cap + slot);
                        asc_stcg(&dst->token_topk_idx, li);
                        asc_stcg(&dst->return_id, rid);
                        asc_stcg(&dst->alpha_bits, alpha_bits);
                        asc_stcg(&dst->reserved, t);
                    }
                }
            }
            if (in_slice) asc_stcg(expect_mask + t, mask);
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

// 512-thread (16-warp) SIMT VF: Stage 2b parallel count wait + warp asc_shfl_up prefix sum +
// ExpertPlan + ExpertBlockCount publish + optional stats (aligned with 391685e::comm.hpp).
template <int = 0>
__simt_vf__ __aicore__ __launch_bounds__(kDispatchSimtMetaThreads)
void vf_stage2b_wait_and_prefix(
    __ubuf__ uint32_t* ub_err,
    __gm__ uint64_t* inbox_counts,
    __gm__ uint32_t* expert_src_prefix,
    __gm__ ExpertPlanEntry* expert_plans,
    __gm__ uint8_t* expert_block_count_base,
    __gm__ uint32_t* expert_recv_stats,
    __gm__ int32_t* cumulative_stats,
    __gm__ uint32_t* local_stop_ptr,
    __gm__ uint32_t* abort_slots_ptr,
    __gm__ uint32_t* peer_abort_ptr,
    uint32_t R,
    uint32_t L,
    uint32_t recv_slot_cap,
    uint32_t local_id,
    uint32_t pool_size,
    uint32_t epoch
) {
    constexpr uint32_t kNumWarps = kDispatchSimtMetaThreads / kSimtWarpSize;
    constexpr uint32_t kSigStrideU32 = static_cast<uint32_t>(kSignalStrideBytes / sizeof(uint32_t));
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t warp_id = tid / kSimtWarpSize;
    const uint32_t lane = tid % kSimtWarpSize;
    if (tid < 8u) ub_err[tid] = 0u;
    asc_syncthreads();

    for (uint32_t e_local = local_id + warp_id * pool_size; e_local < L; e_local += kNumWarps * pool_size) {
        auto* pref_row = expert_src_prefix + static_cast<uint64_t>(e_local) * (R + 1u);
        if (lane == 0u) asc_stcg(pref_row, 0u);
        uint32_t carry = 0u;
        bool aborted = false;

        for (uint32_t src_base = 0u; src_base < R; src_base += kSimtWarpSize) {
            const uint32_t src = src_base + lane;
            uint64_t packed = 0ull;
            bool ready = (src >= R);
            uint32_t iters = 0u;
            while (true) {
                if (!ready) {
                    packed = asc_ldcg(inbox_counts + static_cast<uint64_t>(src) * L + e_local);
                    ready = (simt::epoch_count_epoch(packed) == epoch);
                }
                if (asc_ballot(!ready) == 0u) break;
                if ((iters++ & kSimtWaitStopMask) == 0u) {
                    bool stop_hit = (lane == 0u && asc_ldcg(local_stop_ptr) == epoch);
                    if (lane < kNumPools && asc_ldcg(abort_slots_ptr + lane * kSigStrideU32) == epoch) {
                        stop_hit = true;
                    }
                    for (uint32_t pr = lane; pr < R; pr += kSimtWarpSize) {
                        if (asc_ldcg(peer_abort_ptr + pr * kSigStrideU32) == epoch) stop_hit = true;
                    }
                    if (asc_ballot(stop_hit) != 0u) {
                        aborted = true;
                        break;
                    }
                }
            }
            if (aborted) {
                if (lane == 0u && asc_atomic_add(ub_err, 1u) == 0u) ub_err[1] = 0xffffffffu;
                break;
            }
            const uint32_t cnt = (src < R) ? simt::epoch_count_value(packed) : 0u;
            if (src < R && cnt > recv_slot_cap) {
                if (asc_atomic_add(ub_err, 1u) == 0u) {
                    ub_err[1] = static_cast<uint32_t>(ErrorCode::kInsufficientCapacity);
                    ub_err[2] = e_local;
                    ub_err[3] = recv_slot_cap;
                    ub_err[4] = cnt;
                }
            }
            const uint32_t prefix = simt::warp_prefix_sum(cnt, lane) + carry;
            carry = asc_shfl(prefix, kSimtWarpSize - 1u);
            if (src < R) {
                asc_stcg(pref_row + src + 1u, prefix);
                if (expert_recv_stats != nullptr) {
                    asc_stcg(expert_recv_stats + static_cast<uint64_t>(src) * L + e_local, cnt);
                }
            }
        }
        if (aborted) break;

        if (lane == 0u) {
            const uint32_t num_blocks = simt::ceil_div_u32(carry, kBlockM);
            auto* plan = expert_plans + e_local;
            asc_stcg(&plan->total_rows, carry);
            asc_stcg(&plan->num_blocks, num_blocks);
            asc_stcg(&plan->block_base_idx, 0u);
            asc_stcg(&plan->reserved, 0u);

            auto* slot = reinterpret_cast<__gm__ ExpertBlockCountSlot*>(
                expert_block_count_base + static_cast<uint64_t>(e_local) * kExpertCountStrideBytes);
            asc_stcg(&slot->count, num_blocks);
            if (cumulative_stats != nullptr) {
                asc_atomic_add(cumulative_stats + e_local, static_cast<int32_t>(carry));
            }
            asc_threadfence();
            asc_stcg(&slot->ready_epoch, epoch);
        }
    }
    asc_threadfence();
}

// One thread per peer. Reuse the prefix differences instead of reloading inbox counts.
template <int = 0>
__simt_vf__ __aicore__ __launch_bounds__(kDispatchSimtPeerThreads)
void vf_cache_stage3_tables(
    __ubuf__ uint32_t* ub_exp_prefix,
    __ubuf__ uint32_t* ub_src_payload_base,
    __ubuf__ uint32_t* ub_send_prefix,
    __ubuf__ const UbPeerInfo* peers,
    __gm__ uint32_t* expert_src_prefix,
    __gm__ uint32_t* send_counts,
    uint32_t R,
    uint32_t L,
    uint32_t self_rank,
    uint32_t compute_payload_base
) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t total_pref = L * (R + 1u);
    for (uint32_t i = tid; i < total_pref; i += kDispatchSimtPeerThreads) {
        ub_exp_prefix[i] = asc_ldcg(expert_src_prefix + i);
    }
    asc_syncthreads();
    if (tid >= R || compute_payload_base == 0u) return;
    const uint32_t flags = peers[tid].flags;
    const uint32_t shift_src = expert_send_shift(tid, L);
    uint32_t running = 0u;
    for (uint32_t pos = 0u; pos < L; ++pos) {
        const uint32_t el = send_pos_to_expert(pos, shift_src, L);
        ub_src_payload_base[tid * L + el] = running;
        auto* pref = ub_exp_prefix + el * (R + 1u) + tid;
        running += pref[1] - pref[0];
    }
    constexpr uint32_t kSendFlags = kPeerFlagOwned | kPeerFlagPushPayload;
    if (send_counts != nullptr && (flags & kSendFlags) == kSendFlags) {
        const uint32_t shift_self = expert_send_shift(self_rank, L);
        auto* pref = ub_send_prefix + tid * (L + 1u);
        pref[0] = 0u;
        uint32_t sent = 0u;
        for (uint32_t pos = 0u; pos < L; ++pos) {
            const uint32_t el = send_pos_to_expert(pos, shift_self, L);
            sent += asc_ldcg(send_counts + tid * L + el);
            pref[pos + 1u] = sent;
        }
    }
}

// Alias the fixed-order prefix tables. Only one block can be pending on an owner.
inline constexpr uint32_t kArrivalStateOff = kUbExpPrefixOff;
inline constexpr uint32_t kArrivalSegmentsOff =
    ub_align(kArrivalStateOff + kFastWqeMaxLocalExperts * kArrivalRanks * sizeof(SourceProgress));
inline constexpr uint32_t kArrivalResultOff =
    ub_align(kArrivalSegmentsOff + kWeightPoolSlots * kBlockM * sizeof(ArrivalSegment));
inline constexpr uint32_t kProbeMasks = kArrivalRanks / kSimtWarpSize;
static_assert(kArrivalResultOff + sizeof(ArrivalResult) +
              (kProbeMasks + kArrivalRanks) * sizeof(uint32_t) <= kUbMetaOff);

inline constexpr uint64_t kWorkerTaskAreaBytes = DispatchPrivateLayout::kMetaSendStagingPerWorkerBytes;
inline constexpr uint64_t kRingRemBaseOff = kTaskSlots * sizeof(CopyTask);
static_assert(kRingRemBaseOff + kAsyncCopyRingDepth * kSignalStrideBytes <= kWorkerTaskAreaBytes);

template <int = 0>
__simt_vf__ __aicore__ __launch_bounds__(kTaskRows * kBlockTaskSlots)
void vf_offer_block_tasks(__gm__ CopyTask* tasks, uint32_t begin, uint32_t total_rows, uint32_t count,
                          uint32_t slot, uint32_t gen, uint32_t ring_idx, uint64_t tag,
                          __ubuf__ uint32_t* src, __ubuf__ uint32_t* tokens, __ubuf__ uint32_t* seq) {
    const uint32_t tid = threadIdx.x, j = tid / kTaskRows, i = tid % kTaskRows;
    if (j < count) {
        auto* task = tasks + j;
        const uint32_t row0 = j * kTaskRows;
        const uint32_t rem = total_rows - row0;
        const uint32_t n = rem < kTaskRows ? rem : kTaskRows;
        if (!i) {
            asc_stcg(&task->begin, begin + row0);
            asc_stcg(&task->rows, n);
            asc_stcg(&task->slot, slot);
            asc_stcg(&task->gen, gen);
            asc_stcg(&task->ring_idx, ring_idx);
        }
        if (i < n) {
            asc_stcg(task->src + i, src[begin + row0 + i]);
            asc_stcg(task->token + i, tokens[begin + row0 + i]);
            asc_stcg(task->seq + i, seq[begin + row0 + i]);
        }
    }
    asc_threadfence();
    asc_syncthreads();
    if (tid < count) asc_stcg(&tasks[tid].state, tag | 1ull);
    asc_threadfence();
}

template <int = 0>
__simt_vf__ __aicore__ __launch_bounds__(kSimtWarpSize)
void vf_claim_task(__gm__ uint8_t* task_base, __gm__ uint64_t* owner_tags, __ubuf__ uint64_t* result,
                   uint32_t epoch, uint32_t owners, uint32_t owner_base, uint32_t pool_size, uint32_t cursor) {
    const uint32_t lane = threadIdx.x;
    const uint32_t size = owners * kTaskSlots;
    if (!lane) result[0] = 0u;
    for (uint32_t base = 0u; base < size; base += kSimtWarpSize) {
        const uint32_t step = base + lane;
        const uint32_t pos = step + cursor;
        const uint32_t index = step < size ? (pos < size ? pos : pos - size) : 0u;
        const uint32_t o = owner_base + index / kTaskSlots;
        const uint32_t owner = o < pool_size ? o : o - pool_size;
        auto* task = reinterpret_cast<__gm__ CopyTask*>(
            task_base + static_cast<uint64_t>(owner) * kWorkerTaskAreaBytes) + (index % kTaskSlots);
        // In Split32, owner_tags is nullptr (all owners cleared task states before RouteReady),
        // cutting GM ldcg reads in half on every claim scan!
        const bool owner_ok = (owner_tags == nullptr) ||
            (step < size && (asc_ldcg(owner_tags + owner * (kSignalStrideBytes / sizeof(uint64_t))) >> 32u) == epoch);
        const uint64_t tag = (step < size && owner_ok) ? asc_ldcg(&task->state) : 0ull;
        const bool ready = (tag >> 32u) == epoch && (tag & 3u) == 1u;
        uint32_t active_mask = asc_ballot(ready);
        while (active_mask != 0u) {
            const uint32_t best = asc_reduce_min(((active_mask >> lane) & 1u) ? lane : kNone);
            uint32_t won_u32 = 0u;
            if (best == lane) {
                const uint64_t claimed = tag + 1u;
                if (asc_atomic_cas(&task->state, tag, claimed) == tag) {
                    result[0] = claimed;
                    result[1] = index;
                    won_u32 = 1u;
                }
            }
            if (asc_shfl(won_u32, best) != 0u) return;
            active_mask &= ~(1u << best);
        }
    }
}

template <int = 0>
__simt_vf__ __aicore__ __launch_bounds__(kSimtWarpSize)
void vf_tasks_complete(__gm__ CopyTask* tasks, __ubuf__ uint32_t* result, uint64_t tag, uint32_t count) {
    const uint32_t lane = threadIdx.x;
    const bool pending = lane < count && asc_ldcg(&tasks[lane].state) != (tag | 3ull);
    const uint32_t mask = asc_ballot(pending);
    if (!lane) result[0] = mask;
}

// One warp owns the snapshot. Never spin on a missing count or chunk.
template <bool kTrace>
__simt_vf__ __aicore__ __launch_bounds__(kSimtWarpSize)
void vf_probe_arrivals(
    __ubuf__ SourceProgress* state, __ubuf__ ArrivalSegment* segments, __ubuf__ ArrivalResult* result,
    __gm__ uint64_t* counts, __gm__ uint32_t* ready, __gm__ uint32_t* stats,
    uint32_t R, uint32_t L, uint32_t self, uint32_t epoch, uint32_t expert,
    uint32_t first, uint32_t known_total, uint32_t init, uint32_t cap,
    uint32_t batches, uint32_t selected, uint32_t nseg, bool partial, uint32_t batch_shift
) {
    const uint32_t batch_rows = 1u << batch_shift;
    constexpr uint32_t kSignalWords = kSignalStrideBytes / sizeof(uint32_t);
    const uint32_t lane = threadIdx.x;
    uint32_t available[2] = {};
    uint32_t seen[kProbeMasks] = {};
    uint32_t follow[kProbeMasks] = {};
    uint32_t remaining[kProbeMasks] = {};
    uint32_t sum = 0u, overflow = 0u;
    bool missing = false;
    #pragma unroll
    for (uint32_t group = 0u; group < 2u; ++group) {
        const uint32_t r = lane + group * kSimtWarpSize;
        if (r >= R) continue;
        auto* p = state + r;
        if (init) {
            p->count = kNone;
            p->base = 0u;
            p->used = 0u;
            p->arrived = 0u;
        }
        if (p->count == kNone) {
            auto* src = counts + r * L;
            const uint64_t packed = asc_ldcg(src + expert);
            bool known = simt::epoch_count_epoch(packed) == epoch;
            const uint32_t count = simt::epoch_count_value(packed);
            if (!known) {
                missing = true;
                continue;
            }
            // Until count is valid, arrived is the first unresolved prefix entry.
            uint32_t base = p->base;
            if (count && r != self) {
                const uint32_t shift = expert_send_shift(r, L);
                const uint32_t target_pos = expert_to_send_pos(expert, shift, L);
                uint32_t pos = p->arrived;
                for (; pos < target_pos; ++pos) {
                    const uint32_t prev_el = send_pos_to_expert(pos, shift, L);
                    const uint64_t prev = asc_ldcg(src + prev_el);
                    if (simt::epoch_count_epoch(prev) != epoch) break;
                    base += simt::epoch_count_value(prev);
                }
                if (pos < target_pos) {
                    p->arrived = pos;
                    p->base = base;
                    missing = true;
                    continue;
                }
            }
            if (count > cap) {
                overflow = count;
                continue;
            }
            p->base = base;
            p->count = count;
            if (stats != nullptr) asc_stcg(stats + r * L + expert, count);
            p->arrived = r == self ? count : 0u;
        }
        const uint32_t count = p->count;
        sum += count;
        uint32_t end = p->arrived;
        if (end < count && end - p->used < kBlockM) {
            const uint32_t seq = p->base + end;
            const uint32_t batch = seq >> batch_shift;
            const uint64_t slot = static_cast<uint64_t>(r) * batches + batch;
            if (asc_ldcg(ready + slot * kSignalWords) == epoch) {
                const uint32_t next = ((batch + 1u) << batch_shift) - p->base;
                end = next < count ? next : count;
                p->arrived = end;
                if constexpr (kTrace) seen[group] = 1u;
                if (end - p->used < kBlockM && end < count) {
                    follow[group] = batch + 1u;
                    remaining[group] = count - end;
                }
            }
        }
        available[group] = end - p->used;
    }

    // One hot source per subgroup. No additional VF or scalar round trip.
    constexpr uint32_t kMask = (1u << kProbeWidth) - 1u;
    const uint32_t offset = lane % kProbeWidth;
    const uint32_t start = lane - offset;
    #pragma unroll
    for (uint32_t group = 0u; group < kProbeMasks; ++group) {
        const uint32_t hot = asc_ballot(remaining[group] != 0u);
        if (!hot) continue;
        const uint32_t candidates = (hot >> start) & kMask;
        // Lowest set bit selects the source. Empty groups still take the shuffle
        // with an in-range lane, but never load a Ready word.
        const uint32_t owner = start + __popc((candidates - 1u) & ~candidates & (kMask >> 1u));
        const uint32_t lim = asc_shfl(remaining[group], owner);
        const uint32_t batch = asc_shfl(follow[group], owner) + offset;
        const uint32_t src = owner + group * kSimtWarpSize;
        bool hit = false;
        if (candidates && offset * batch_rows < lim && offset * batch_rows < kBlockM) {
            const uint64_t idx = static_cast<uint64_t>(src) * batches + batch;
            hit = asc_ldcg(ready + idx * kSignalWords) == epoch;
        }
        const uint32_t bits = (asc_ballot(hit) >> start) & kMask;
        if (lane == owner && (bits & 1u)) {
            const uint32_t n = __popc(ready_prefix_bits(bits));
            const uint32_t more = n * batch_rows < lim ? n * batch_rows : lim;
            state[src].arrived += more;
            available[group] += more;
            if constexpr (kTrace) seen[group] += n;
        }
    }

    if constexpr (kTrace) {
        auto* spans = reinterpret_cast<__ubuf__ uint32_t*>(result + 1) + kProbeMasks;
        spans[lane] = seen[0];
        spans[lane + kSimtWarpSize] = seen[1];
        const uint32_t lo = asc_ballot(seen[0]), hi = asc_ballot(seen[1]);
        if (lane == 0u) {
            auto* masks = reinterpret_cast<__ubuf__ uint32_t*>(result + 1);
            masks[0] = lo;
            masks[1] = hi;
        }
    }
    uint32_t total = known_total;
    if (known_total == kNone) {
        const uint32_t bad = asc_ballot(overflow != 0u);
        if (bad) {
            if (lane == 0u) { result->total = kNone; result->valid = 0u; result->segments = 0u; }
            if (overflow && (bad & ((1u << lane) - 1u)) == 0u) result->overflow = overflow;
            return;
        }
        if (asc_ballot(missing) == 0u) total = asc_reduce_add(sum);
    }
    const uint32_t pair = available[0] + available[1];
    const uint32_t pending = asc_reduce_add(pair);
    const uint32_t valid = simt::append_rows(selected, pending, first, total, partial);
    if (lane == 0u) {
        result->overflow = 0u;
        result->total = total;
        result->valid = selected + valid;
        result->segments = nseg;
    }
    if (!valid) return;

    const uint32_t pos = simt::warp_prefix_sum(pair, lane) - pair;
    const uint32_t a = simt::take_rows(pos, available[0], valid);
    const uint32_t b = simt::take_rows(pos + available[0], available[1], valid);
    const uint32_t m0 = asc_ballot(a != 0u), m1 = asc_ballot(b != 0u);
    const uint32_t lower = (1u << lane) - 1u;
    const uint32_t j = __popc(m0 & lower) + __popc(m1 & lower);
    if (lane == 0u) result->segments = nseg + __popc(m0) + __popc(m1);
    #pragma unroll
    for (uint32_t group = 0u; group < 2u; ++group) {
        const uint32_t take = group ? b : a;
        if (!take) continue;
        const uint32_t r = lane + group * kSimtWarpSize;
        auto* p = state + r;
        auto* seg = segments + nseg + j + (group && a);
        seg->src = r;
        seg->local_row = p->used;
        seg->payload_row = p->base + p->used;
        seg->dst_row = selected + pos + (group ? available[0] : 0u);
        // Append-only reservations retain their exact destination until XReady.
        p->used += take;
    }
}

// For early transfers only self rows need a metadata read to resolve the source token.
// The full plan is decoded exactly once when all destination rows have been assigned.
template <int = 0>
__simt_vf__ __aicore__ __launch_bounds__(kBlockM)
void vf_prepare_partial(__ubuf__ const ArrivalSegment* seg, uint32_t nseg, uint32_t start, uint32_t rows,
                        __ubuf__ uint32_t* src, __ubuf__ uint32_t* token, __ubuf__ uint32_t* seq,
                        __ubuf__ uint32_t* ends, __gm__ uint64_t* self_meta, uint32_t self, uint32_t P) {
    const uint32_t m = threadIdx.x;
    if (m < start || m >= rows) return;
    uint32_t lo = 0u, hi = nseg;
    while (lo + 1u < hi) {
        const uint32_t mid = (lo + hi) / 2u;
        if (seg[mid].dst_row <= m) lo = mid;
        else hi = mid;
    }
    const uint32_t offset = m - seg[lo].dst_row;
    src[m] = seg[lo].src;
    seq[m] = seg[lo].payload_row + offset;
    ends[m] = lo + 1u < nseg ? seg[lo + 1u].dst_row : rows;
    if (seg[lo].src == self) {
        const uint32_t li = asc_ldcg(self_meta + seg[lo].local_row + offset) & kWireIdxMask;
        token[m] = P == 6u ? li / 6u : P == 8u ? li / 8u : P == 32u ? li / 32u : li / P;
    }
}

// 128-thread SIMT VF: decode up to kBlockM routed rows in parallel via UB binary search,
// publish BlockDesc + RowDesc directly to GM, and populate UB row_src/row_token/row_seq
// (eliminates triple UB<->stack copy and 128-row scalar loop!).
template <int = 0>
__simt_vf__ __aicore__ __launch_bounds__(kDispatchSimtEmitThreads)
void vf_emit_routed_block_plan(
    __ubuf__ const ArrivalSegment* segments, uint32_t nseg,
    __ubuf__ const uint32_t* ub_exp_prefix,
    __ubuf__ const uint32_t* ub_src_payload_base,
    __ubuf__ uint32_t* ub_row_src,
    __ubuf__ uint32_t* ub_row_token,
    __ubuf__ uint32_t* ub_row_seq,
    __ubuf__ uint32_t* ub_src_end,
    __ubuf__ uint32_t* ub_err,
    __gm__ uint8_t* inbox_meta_base, uint32_t batch_self,
    __gm__ uint32_t* block_desc_gm,
    __gm__ uint32_t* row_desc_gm,
    uint32_t R,
    uint32_t L,
    uint32_t P,
    uint32_t Tmax,
    uint32_t recv_slot_cap,
    uint32_t compact_rid,
    uint32_t epoch,
    uint32_t b,
    uint32_t e_local,
    uint32_t first,
    uint32_t valid
) {
    const uint32_t m = static_cast<uint32_t>(threadIdx.x);
    if (m < 8u) ub_err[m] = 0u;
    asc_syncthreads();

    if (m == 0u) {
        asc_stcg(block_desc_gm + 0u, epoch);
        asc_stcg(block_desc_gm + 1u, b);
        asc_stcg(block_desc_gm + 2u, static_cast<uint32_t>(BlockKind::kRouted));
        asc_stcg(block_desc_gm + 3u, e_local);
        asc_stcg(block_desc_gm + 4u, first);
        asc_stcg(block_desc_gm + 5u, valid);
    }

    if (m < valid) {
        auto* pref = ub_exp_prefix + e_local * (R + 1u);
        const uint32_t exp_row = nseg ? m : first + m;
        uint32_t lo = 0u, hi = nseg ? nseg : R;
        while (lo + 1u < hi) {
            const uint32_t mid = (lo + hi) >> 1u;
            if (exp_row >= (nseg ? segments[mid].dst_row : pref[mid])) lo = mid;
            else hi = mid;
        }
        const uint32_t cur_src = nseg ? segments[lo].src : lo;
        const uint32_t local_idx = nseg ? segments[lo].local_row + (m - segments[lo].dst_row)
                                        : exp_row - pref[cur_src];
        const uint64_t meta_idx = batch_self == kNone
            ? (static_cast<uint64_t>(e_local) * R + cur_src) * recv_slot_cap + local_idx
            : batch_meta_index(cur_src, L, recv_slot_cap, cur_src == batch_self
                ? uint64_t{e_local} * recv_slot_cap + local_idx
                : uint64_t{segments[lo].payload_row} + m - segments[lo].dst_row);

        uint32_t tok_topk = 0u;
        uint32_t rid = 0u;
        uint32_t alpha_bits = 0u;
        bool ok = true;
        if (compact_rid != 0u) {
            auto* p = reinterpret_cast<__gm__ uint32_t*>(inbox_meta_base + meta_idx * sizeof(WireRoute16));
            tok_topk = asc_ldcg(p + 0u);
            rid = asc_ldcg(p + 1u);
            alpha_bits = asc_ldcg(p + 2u);
            ok = (asc_ldcg(p + 3u) == epoch);
        } else {
            auto* p = reinterpret_cast<__gm__ uint64_t*>(inbox_meta_base + meta_idx * sizeof(uint64_t));
            const uint64_t rec = asc_ldcg(p);
            ok = ((static_cast<uint32_t>(rec) & kWireArrivalBit) != 0u);
            simt::unpack_wire_meta_8b(rec, tok_topk, alpha_bits);
        }
        const uint32_t token = P == 6u ? tok_topk / 6u : P == 8u ? tok_topk / 8u :
                               P == 32u ? tok_topk / 32u : tok_topk / P;
        const uint32_t topk_pos = tok_topk - token * P;
        if (!compact_rid) rid = topk_pos * Tmax + token;
        const uint64_t max_rids = static_cast<uint64_t>(P) * Tmax;
        if (!ok || token >= Tmax || topk_pos >= P || static_cast<uint64_t>(rid) >= max_rids) {
            if (asc_atomic_add(ub_err, 1u) == 0u) {
                ub_err[1] = static_cast<uint32_t>(ErrorCode::kInvalidParamOrRoute);
                ub_err[2] = b;
                ub_err[3] = Tmax;
                ub_err[4] = token;
            }
        } else {
            const uint32_t rbase = m * 5u;
            asc_stcg(row_desc_gm + rbase + 0u, cur_src);
            asc_stcg(row_desc_gm + rbase + 1u, token);
            asc_stcg(row_desc_gm + rbase + 2u, topk_pos);
            asc_stcg(row_desc_gm + rbase + 3u, rid);
            asc_stcg(row_desc_gm + rbase + 4u, alpha_bits);
            ub_row_src[m] = cur_src;
            ub_row_token[m] = token;
            if (nseg) {
                ub_row_seq[m] = segments[lo].payload_row + (m - segments[lo].dst_row);
                ub_src_end[m] = lo + 1u < nseg ? segments[lo + 1u].dst_row : valid;
            } else if (ub_src_end != nullptr) {
                ub_row_seq[m] = ub_src_payload_base[cur_src * L + e_local] + local_idx;
                ub_src_end[m] = pref[cur_src + 1u] - first;
            }
        }
    }
    asc_threadfence();
}

// 128-thread SIMT VF: publish Shared BlockDesc + valid RowDescs directly in parallel.
template <int = 0>
__simt_vf__ __aicore__ __launch_bounds__(kDispatchSimtEmitThreads)
void vf_emit_shared_block_plan(
    __gm__ uint32_t* block_desc_gm,
    __gm__ uint32_t* row_desc_gm,
    uint32_t epoch,
    uint32_t b,
    uint32_t rank,
    uint32_t first,
    uint32_t valid
) {
    const uint32_t m = static_cast<uint32_t>(threadIdx.x);
    if (m == 0u) {
        asc_stcg(block_desc_gm + 0u, epoch);
        asc_stcg(block_desc_gm + 1u, b);
        asc_stcg(block_desc_gm + 2u, static_cast<uint32_t>(BlockKind::kShared));
        asc_stcg(block_desc_gm + 3u, kNone);
        asc_stcg(block_desc_gm + 4u, first);
        asc_stcg(block_desc_gm + 5u, valid);
    }
    if (m < valid) {
        const uint32_t rbase = m * 5u;
        asc_stcg(row_desc_gm + rbase + 0u, rank);
        asc_stcg(row_desc_gm + rbase + 1u, first + m);
        asc_stcg(row_desc_gm + rbase + 2u, kNone);
        asc_stcg(row_desc_gm + rbase + 3u, kNone);
        asc_stcg(row_desc_gm + rbase + 4u, kFp32OneBits);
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
    __ubuf__ uint8_t* ub_base;
    DispatchQueue data_qs[kMaxDataQueuesPerWorker];
    uint32_t num_data_qs;
    DispatchQueue abort_q;
    uint32_t io_error;
    bool peer_table_ready;
    bool all_peermem_meta;
    bool any_push_payload;
    bool send_prefix_ub_ready;
    bool route_cache_ready;
    uint32_t owned_remote_peers;
    bool stage3_ub_tables_ready;
    uint32_t ready_row;
    uint32_t arrival_segments;
    struct OpenBlock {
        uint32_t b, rows, segments, issued;
    };
    OpenBlock open[kWeightPoolSlots];
    uint32_t segment_off, reserved_b, issued_prefix;
    uint32_t early_b, early_begin, early_end;
    PayloadRing payload;
    PayloadRingN<kSplit32CopyStages> split32_payload;
    uint32_t rx_slot, rx_valid, rx_row, rx_inline_blocks;
    bool rx_advanced;
    uint32_t task_count, task_cursor, next_ring_slot;
    uint64_t task_generation;
    bool local_done, offered_any_flag;
    uint32_t prechecked_reg_mask, preloaded_queues;
    bool single_qp_ready;

    template <typename T>
    __aicore__ __ubuf__ T* ub_at(uint32_t off) const {
        return reinterpret_cast<__ubuf__ T*>(ub_base + off);
    }

    static constexpr uint32_t kMetaCopyRows = kBlockM < kUbCopyScratchBytes / sizeof(SrcRouteEntry)
                                                  ? kBlockM : kUbCopyScratchBytes / sizeof(SrcRouteEntry);

    __aicore__ void pack_route_meta_ub(uint32_t src_off, uint32_t dst_off, uint32_t rows,
                                       bool compact, uint32_t epoch) {
        auto* src = ub_at<uint32_t>(src_off);
        auto* dst = ub_at<uint32_t>(dst_off);
        constexpr uint32_t kMetaEvent = 6u;
        pipe_fence<PIPE_MTE2, PIPE_V>(kMetaEvent);
        if (compact) asc_vf_call<vf_pack_route_meta<true>>(src, dst, rows, epoch);
        else asc_vf_call<vf_pack_route_meta<false>>(src, dst, rows, epoch);
        pipe_fence<PIPE_V, PIPE_MTE3>(kMetaEvent);
        pipe_fence<PIPE_V, PIPE_MTE2>(kMetaEvent);
    }

    __aicore__ DeviceIO(const RunConfig& r, uint32_t lid, uint32_t psz, __ubuf__ uint8_t* ub)
        : run(r),
          local_id(lid),
          pool_size(psz),
          ub_base(ub),
          data_qs{
              DispatchQueue{ub + kUbWqeDataOff + 0u * kUbWqeQueueBytes},
              DispatchQueue{ub + kUbWqeDataOff + 1u * kUbWqeQueueBytes},
              DispatchQueue{ub + kUbWqeDataOff + 2u * kUbWqeQueueBytes},
              DispatchQueue{ub + kUbWqeDataOff + 3u * kUbWqeQueueBytes},
          },
          num_data_qs(0u),
          abort_q{ub + kUbWqeAbortOff},
          io_error(0u),
          peer_table_ready(false),
          all_peermem_meta(false),
          any_push_payload(false),
          send_prefix_ub_ready(false),
          route_cache_ready(false),
          owned_remote_peers(0u),
          stage3_ub_tables_ready(false),
          ready_row(0u),
          arrival_segments(0u),
          open{{kNone, 0u, 0u, 0u}, {kNone, 0u, 0u, 0u}, {kNone, 0u, 0u, 0u}},
          segment_off(kArrivalSegmentsOff),
          reserved_b(kNone),
          issued_prefix(0u),
          early_b(kNone),
          early_begin(0u),
          early_end(0u),
          payload{},
          split32_payload{},
          rx_slot(0u),
          rx_valid(0u),
          rx_row(0u),
          rx_inline_blocks(0u),
          rx_advanced(false),
          task_count(0u),
          task_cursor(0u),
          next_ring_slot(0u),
          task_generation(0u),
          local_done(false),
          offered_any_flag(false),
          prechecked_reg_mask(0u),
          preloaded_queues(0u),
          single_qp_ready(false) {}

    // Lightweight constructor for Split32 hot path: avoids ~85 GM-stack zeroing stores for unused
    // legacy fields when DG_SPLIT32_HIDE_STAGE_A != 0.
    __aicore__ DeviceIO(const RunConfig& r, uint32_t lid, uint32_t psz, __ubuf__ uint8_t* ub, Split32UninitTag)
        : run(r),
          local_id(lid),
          pool_size(psz),
          ub_base(ub),
          data_qs{
              DispatchQueue{Split32UninitTag{}},
              DispatchQueue{Split32UninitTag{}},
              DispatchQueue{Split32UninitTag{}},
              DispatchQueue{Split32UninitTag{}},
          },
          num_data_qs(0u),
          abort_q{Split32UninitTag{}},
          io_error(0u),
          peer_table_ready(false),
          payload{},
          split32_payload{} {}

    __aicore__ void init_peer_table() {
        const uint32_t R = run.shape.num_ranks;
        if (R == 0u || R > kMaxRanks) return;
        auto* ub_peers = ub_at<UbPeerInfo>(kUbPeerTableOff);
        auto* ub_sum = ub_at<uint32_t>(kUbPeerSummaryOff);
        auto* ub_ch = ub_base + kUbInitPeerChOff;
        auto* ub_ab_base = ub_at<uint64_t>(kUbInitPeerAbortBaseOff);
        auto* ub_ab_bytes = ub_at<uint64_t>(kUbInitPeerAbortBytesOff);
        auto* ub_act_end = ub_at<uint64_t>(kUbInitPeerActEndOff);
        auto* ch_ptr = reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(run.comm_channels_ptr));
        const uint64_t local_inbox = run.workspace_base + run.regions.d_recv_inbox.offset;
        const uint32_t allow_pm = is_urma_peermem_meta_enabled(run) ? 1u : 0u;
        pipe_fence<PIPE_S, PIPE_V>(5u);
        asc_vf_call<vf_init_peer_reset<>>(
            dim3(kDispatchSimtPeerThreads, 1, 1),
            ub_peers, ub_sum, ub_ab_base, ub_ab_bytes, ub_act_end, R, run.shape.rank, local_inbox);
        if (R > 1u && ch_ptr != nullptr) {
            const uint32_t need = R - 1u;
            for (uint32_t base = 0u; base < run.num_comm_channels; base += kInitPeerTileCh) {
                const uint32_t rem = run.num_comm_channels - base;
                const uint32_t n = rem < kInitPeerTileCh ? rem : kInitPeerTileCh;
                const uint32_t bytes = n * static_cast<uint32_t>(sizeof(CommChannelDesc));
                copy_gm_to_ub(ub_ch, ch_ptr + static_cast<uint64_t>(base) * sizeof(CommChannelDesc),
                              1u, bytes, bytes);
                pipe_fence<PIPE_MTE2, PIPE_V>(5u);
                asc_vf_call<vf_scan_peer_tile<>>(
                    dim3(kDispatchSimtPeerThreads, 1, 1),
                    ub_peers, ub_sum, reinterpret_cast<__ubuf__ const CommChannelDesc*>(ub_ch),
                    ub_ab_base, ub_ab_bytes, ub_act_end, n, base, R, run.shape.rank, local_id);
                pipe_fence<PIPE_V, PIPE_S>(5u);
                if (ub_sum[3] >= need && (allow_pm == 0u || ub_sum[4] >= need)) break;
                pipe_fence<PIPE_V, PIPE_MTE2>(5u);
            }
        }
        asc_vf_call<vf_finalize_peer_table<>>(
            dim3(kDispatchSimtPeerThreads, 1, 1),
            ub_peers, ub_sum, ub_ab_base, ub_ab_bytes, ub_act_end, R, run.shape.rank, allow_pm);
        pipe_fence<PIPE_V, PIPE_S>(5u);
        all_peermem_meta = (ub_sum[0] != 0u);
        owned_remote_peers = ub_sum[1];
        any_push_payload = (ub_sum[2] != 0u);
        peer_table_ready = true;
    }

    __aicore__ const CommChannelDesc* channel_for_peer(uint32_t peer) const {
        if (peer_table_ready && peer < run.shape.num_ranks) {
            const uint32_t idx = ub_at<const UbPeerInfo>(kUbPeerTableOff)[peer].ch_idx;
            if (idx == kNone) return nullptr;
            return reinterpret_cast<const CommChannelDesc*>(
                       static_cast<uintptr_t>(run.comm_channels_ptr)) +
                   idx;
        }
        return find_dispatch_channel(run, CommDirection::kDispatchInput, peer);
    }

    __aicore__ const CommChannelDesc* abort_channel_for_peer(uint32_t peer) const {
        if (peer_table_ready && peer < run.shape.num_ranks) {
            const uint32_t idx = ub_at<const UbPeerInfo>(kUbPeerTableOff)[peer].abort_ch_idx;
            if (idx == kNone) return nullptr;
            return reinterpret_cast<const CommChannelDesc*>(
                       static_cast<uintptr_t>(run.comm_channels_ptr)) +
                   idx;
        }
        return find_dispatch_channel(run, CommDirection::kAbortControl, peer);
    }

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

    __aicore__ bool try_load_host_layout(
        DispatchPrivateLayout& out, bool compact_rid, uint32_t in_ws_trace_cap
    ) const {
        if (run.regions.d_send_staging.bytes <
            kDispatchHostLayoutFixedOff + sizeof(HostCachedDispatchLayout)) {
            return false;
        }
        auto* gm_cached = region_ptr<uint8_t>(
            run.workspace_base, run.regions.d_send_staging, kDispatchHostLayoutFixedOff);
        copy_gm_to_ub(ub_base, gm_cached, 1u,
                      static_cast<uint32_t>(sizeof(HostCachedDispatchLayout)),
                      static_cast<uint32_t>(sizeof(HostCachedDispatchLayout)));
        pipe_fence<PIPE_MTE2, PIPE_S>(5u);
        auto* ub_cached = reinterpret_cast<__ubuf__ const HostCachedDispatchLayout*>(ub_base);
        if (!host_dispatch_layout_matches_ptr(
                ub_cached, run.shape, compact_rid,
                src_slot_cap_override(), recv_slot_cap_override(),
                send_staging_rows_override(), payload_batch_rows(),
                in_ws_trace_cap, pool_size, is_split32_16tx16rx(run))) {
            return false;
        }
        copy_dispatch_private_layout_from(out, &ub_cached->layout);
        return true;
    }

    __aicore__ void barrier_ddr() const { DeviceMemOps::barrier_ddr(); }
    __aicore__ void backoff() const { DeviceMemOps::backoff(kDefaultBackoffCycles); }
    __aicore__ bool stopped() const {
        auto* out = ub_at<uint32_t>(kUbStopResOff);
        asc_vf_call<vf_poll_any_stop<>>(
            dim3(kSimtWarpSize, 1, 1),
            signal_ptr(run.workspace_base, run.regions.local_stop, 0u),
            signal_ptr(run.workspace_base, run.regions.abort_slots, 0u),
            signal_ptr(run.workspace_base, run.regions.peer_abort, 0u),
            run.shape.num_ranks, run.epoch, out);
        pipe_fence<PIPE_V, PIPE_S>(5u);
        return out[0] != 0u;
    }

    __aicore__ bool local_abort_active() const {
        auto* out = ub_at<uint32_t>(kUbStopResOff);
        asc_vf_call<vf_poll_local_abort<>>(
            dim3(kSimtWarpSize, 1, 1),
            signal_ptr(run.workspace_base, run.regions.local_stop, 0u),
            signal_ptr(run.workspace_base, run.regions.abort_slots, 0u),
            run.epoch, out);
        pipe_fence<PIPE_V, PIPE_S>(5u);
        return out[0] != 0u;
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

    __aicore__ bool all_barrier_tags_reached(const DispatchPrivateLayout& l, uint32_t phase) const {
        auto* out = ub_at<uint32_t>(kUbStopResOff);
        asc_vf_call<vf_check_barrier_tags<>>(
            dim3(kSimtWarpSize, 1, 1),
            barrier_slot_ptr(l, 0u), pool_size, run.epoch, phase, out);
        pipe_fence<PIPE_V, PIPE_S>(5u);
        return out[0] != 0u;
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
        auto* ub_blk = ub_at<uint32_t>(kUbBlockBufOff);
        ub_blk[0] = desc.epoch;
        ub_blk[1] = desc.b;
        ub_blk[2] = desc.kind;
        ub_blk[3] = desc.expert;
        ub_blk[4] = desc.first;
        ub_blk[5] = desc.valid;
        ub_blk[6] = 0u;
        ub_blk[7] = 0u;

        auto* ub_rows = ub_at<uint32_t>(kUbRowBufOff);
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
        copy_ub_to_gm(blk_gm, ub_at<uint8_t>(kUbBlockBufOff),
                      1u, 32u, 32u, kWriteThroughShare);
        if (valid > 0u) {
            auto* rows_gm = reinterpret_cast<__gm__ uint8_t*>(
                row_desc_ptr(run.workspace_base, run.regions, s, 0u));
            const uint32_t row_bytes = valid * static_cast<uint32_t>(sizeof(RowDesc));
            copy_ub_to_gm(rows_gm, ub_at<uint8_t>(kUbRowBufOff),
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
    static constexpr bool kSupportsFusedStage12a = true;
    static constexpr bool kSupportsBatchedStage2 = true;
    static constexpr bool kSupportsFastWqeSend = true;
    static constexpr bool kSupportsSimtStage2b = true;
    static constexpr bool kSupportsSimtEmit = true;

    struct FastWqeSendState {
        bool done = false;
        SendLanes lanes;
        uint32_t cached_queues = 0u;
        uint32_t wave_sent_mask = 0u;
        uint32_t wqe_buf_idx = 0u;
        uint64_t epoch_src_addr = 0u;
        uint32_t peer_rank[kMaxRanks];
        uint32_t peer_total_rows[kMaxRanks];
        uint32_t peer_sent_rows[kMaxRanks];
        // Only MTE needs an expert cursor. Batch IDs follow the per-peer row offset.
        uint32_t peer_cursor[kMaxRanks];
        uint64_t peer_active_off[kMaxRanks];  // remote_active_offset (URMA) or remote_active_base (MTE)
    };

    // Overlap DispatchQueue::bind() + registered_source() GM loads on PIPE_S behind scan_tiles()
    // running asynchronously on PIPE_V (zero dependency on route counts or scan_tiles UB).
    __aicore__ void prefetch_bind_fast_wqe_queues() {
#if DG_DISPATCH_HAS_TILEXR_UDMA
        const uint32_t R = run.shape.num_ranks;
        const uint32_t r = run.shape.rank;
        const uint32_t L = run.shape.local_experts();
        if (!peer_table_ready || R <= 1u || L == 0u || L > kFastWqeMaxLocalExperts ||
            !is_tilexr_fast_wqe_enabled(run)) {
            return;
        }
        const uint32_t tokens = run.shape.num_tokens;
        const uint32_t H = run.shape.hidden;
        const uint64_t x_total = static_cast<uint64_t>(tokens) * H;
        const uint64_t sf_total = static_cast<uint64_t>(tokens) * sf1_row_bytes(H);
        auto* ub_peers = ub_at<const UbPeerInfo>(kUbPeerTableOff);
        bool all_ok = true;
        bool saw_qp = false;
        for (uint32_t step = 0u; step + 1u < R; ++step) {
            const uint32_t peer = (r + 1u + step) % R;
            const uint32_t pf = ub_peers[peer].flags;
            if ((pf & kPeerFlagOwned) == 0u || (pf & kPeerFlagPushPayload) == 0u ||
                (pf & kPeerFlagUsesQp) == 0u) {
                continue;
            }
            const auto* ch = channel_for_peer(peer);
            if (ch == nullptr) { all_ok = false; break; }
            const int32_t qi = select_data_queue_index(*ch);
            if (qi < 0 || !data_qs[qi].has_fast_cache) { all_ok = false; break; }
            if (!(prechecked_reg_mask & (1u << qi))) {
                if (tokens &&
                    (!registered_source(*ch, run.input_x, x_total) ||
                     !registered_source(*ch, run.input_x_sf, sf_total))) {
                    all_ok = false;
                    break;
                }
                if (batch_metadata(run) && data_qs[qi].sq_depth() < kBatchMinBbs + 2u) {
                    all_ok = false;
                    break;
                }
                prechecked_reg_mask |= (1u << qi);
            }
            saw_qp = true;
        }
        single_qp_ready = all_ok && saw_qp && (num_data_qs == 1u);
#endif
    }

    // Overlap 2 KB MTE2 peer_cache load into persistent kUbFastWqePeerCacheOff behind vf_route_counts<true>.
    __aicore__ void prefetch_fast_wqe_peer_cache() {
#if DG_DISPATCH_HAS_TILEXR_UDMA
        const uint32_t R = run.shape.num_ranks;
        if (num_data_qs == 0u || num_data_qs * R > kMaxRanks) return;
        auto* ub_cache_base = ub_at<DispatchTileXRPeerCacheEntry>(kUbFastWqePeerCacheOff);
        for (uint32_t qi = 0u; qi < num_data_qs; ++qi) {
            if (data_qs[qi].has_fast_cache && !(preloaded_queues & (1u << qi))) {
                data_qs[qi].load_peer_cache_to_ub(ub_cache_base + qi * R, R);
                preloaded_queues |= (1u << qi);
            }
        }
#endif
    }

    __aicore__ bool init_fast_wqe_send(const DispatchPrivateLayout& l, FastWqeSendState& st) {
        const uint32_t R = run.shape.num_ranks;
        const uint32_t r = run.shape.rank;
        const uint32_t L = run.shape.local_experts();
        if (!peer_table_ready || R <= 1u || L == 0u || L > kFastWqeMaxLocalExperts) {
            return false;
        }
        const uint32_t tokens = run.shape.num_tokens;
        const uint32_t H = run.shape.hidden;
        const uint64_t x_total = static_cast<uint64_t>(tokens) * H;
        const uint64_t sf_total = static_cast<uint64_t>(tokens) * sf1_row_bytes(H);

        auto* ub_pref = ub_at<uint32_t>(kUbFastWqePeerPrefOff);
        auto* ub_peers = ub_at<const UbPeerInfo>(kUbPeerTableOff);
        const uint32_t pref_stride = L + 1u;

        uint32_t count = 0u;
        bool any_urma = false;
        uint32_t reg_checked_mask = prechecked_reg_mask;
        st.cached_queues = preloaded_queues;
        for (uint32_t step = 0u; step + 1u < R; ++step) {
            const uint32_t peer = (r + 1u + step) % R;
            const uint32_t pf = ub_peers[peer].flags;
            if ((pf & kPeerFlagOwned) == 0u || (pf & kPeerFlagPushPayload) == 0u) continue;

            if (!send_prefix_ub_ready) {
                const uint32_t shift = expert_send_shift(r, L);
                auto* pref = ub_pref + peer * pref_stride;
                pref[0] = 0u;
                uint32_t sent = 0u;
                for (uint32_t pos = 0u; pos < L; ++pos) {
                    const uint32_t el = send_pos_to_expert(pos, shift, L);
                    sent += load_src_expert_count(l, peer * L + el);
                    pref[pos + 1u] = sent;
                }
            }

            uint32_t q_idx = kNone;
            uint64_t active_off = 0u;
            if ((pf & kPeerFlagUsesQp) != 0u) {
#if !DG_DISPATCH_HAS_TILEXR_UDMA
                return false;
#else
                if (single_qp_ready) {
                    q_idx = 0u;
                    active_off = ub_peers[peer].remote_active_offset;
                    any_urma = true;
                } else {
                    if (!is_tilexr_fast_wqe_enabled(run)) return false;
                    const auto* ch = channel_for_peer(peer);
                    if (ch == nullptr) return false;
                    const int32_t qi = select_data_queue_index(*ch);
                    if (qi < 0 || !data_qs[qi].has_fast_cache) return false;
                    if (!(reg_checked_mask & (1u << qi))) {
                        if (run.shape.num_tokens &&
                            (!registered_source(*ch, run.input_x, x_total) ||
                             !registered_source(*ch, run.input_x_sf, sf_total))) {
                            return false;
                        }
                        if (batch_metadata(run) && data_qs[qi].sq_depth() < kBatchMinBbs + 2u) return false;
                        reg_checked_mask |= (1u << qi);
                    }
                    q_idx = static_cast<uint32_t>(qi);
                    active_off = ub_peers[peer].remote_active_offset;
                    any_urma = true;
                }
#endif
            } else {
                active_off = ub_peers[peer].remote_active_base;
                if (active_off == 0u) return false;
            }

            const uint32_t running = ub_pref[peer * pref_stride + L];
            if (running == 0u) continue;

            st.peer_rank[count] = peer;
            const uint32_t lane = q_idx == kNone ? SendLanes::kMte : q_idx;
            if (batch_metadata(run) && L > kWeightPoolSlots && ub_pref[peer * pref_stride + kWeightPoolSlots])
                st.lanes.prepend(lane, count);
            else
                st.lanes.append(lane, count);
            st.peer_total_rows[count] = running;
            st.peer_sent_rows[count] = 0u;
            st.peer_cursor[count] = 0u;
            st.peer_active_off[count] = active_off;
            ++count;
        }
        send_prefix_ub_ready = true;

        st.done = (count == 0u);
        if (any_urma && count > 0u) {
            st.epoch_src_addr =
                run.workspace_base + run.regions.d_send_staging.offset + l.barrier_slots_off +
                static_cast<uint64_t>(local_id) * kSignalStrideBytes + kCtrlSlotEpochOff;
            // No barrier_ddr() needed here: build_and_submit issues DSB_DDR before ringing DB.
            DeviceMemOps::store32(reinterpret_cast<__gm__ uint32_t*>(static_cast<uintptr_t>(st.epoch_src_addr)),
                                  run.epoch);
#if DG_DISPATCH_HAS_TILEXR_UDMA
            // Kick off MTE2 peer_cache prefetch early so it overlaps with init_arrivals & range build.
            if (num_data_qs * R <= kMaxRanks) {
                auto* ub_cache_base = ub_at<DispatchTileXRPeerCacheEntry>(kUbFastWqePeerCacheOff);
                for (uint32_t qi = 0u; qi < num_data_qs; ++qi) {
                    if ((st.lanes.active & (1u << qi)) && !(st.cached_queues & (1u << qi))) {
                        data_qs[qi].load_peer_cache_to_ub(ub_cache_base + qi * R, R);
                        st.cached_queues |= (1u << qi);
                    }
                }
            }
#endif
        }
        return true;
    }

    // Round-robin physical lanes. A full SQ never holds up a different SQ or MTE.
    template <bool kTrace>
    __aicore__ bool step_fast_wqe_send_nonblocking(
        const DispatchPrivateLayout& l, FastWqeSendState& st,
        DispatchTrace<kTrace>& trace,
        uint32_t& out_q_idx, uint32_t& out_ranges, uint32_t& out_rows, bool& out_backpressured
    ) {
        out_q_idx = 0u;
        out_ranges = 0u;
        out_rows = 0u;
        out_backpressured = false;

        const uint32_t R = run.shape.num_ranks;
        const uint32_t r = run.shape.rank;
        const uint32_t L = run.shape.local_experts();
        const uint32_t H = run.shape.hidden;
        const uint32_t sf_bytes = static_cast<uint32_t>(sf1_row_bytes(H));
        const uint64_t stride = l.row_payload_stride;
        auto* src_routes = region_ptr<SrcRouteEntry>(
            run.workspace_base, run.regions.d_send_staging, l.src_expert_routes_off);
        auto* ub_pref = ub_at<uint32_t>(kUbFastWqePeerPrefOff);

        auto& lanes = st.lanes;
        uint32_t available = lanes.active;
        while (available) {
            const uint32_t qi = lanes.choose(available);
            available &= ~(1u << qi);
            if (qi == SendLanes::kMte) {
                // For small/medium BS (T <= 128), pipeline up to 4 MTE peers back-to-back into
                // PayloadRing and share a single PIPE_MTE3->PIPE_S + DSB_DDR before Ready stores.
                constexpr uint32_t kMaxMteBatch = 4u;
                const uint32_t max_peers = (run.shape.num_tokens <= 128u) ? kMaxMteBatch : 1u;
                uint64_t ready_addrs[kMaxMteBatch]{};
                uint32_t ready_peers[kMaxMteBatch]{};
                uint32_t ready_batches[kMaxMteBatch]{};
                uint32_t mte_cnt = 0u;
                uint32_t total_n = 0u;
                const uint32_t last_mte_peer = lanes.tail[qi];
                const uint32_t b_rows = effective_batch_rows(run);
                const uint32_t b_shift = effective_batch_shift(run);
                while (mte_cnt < max_peers && (lanes.active & (1u << qi))) {
                    const uint32_t pi = lanes.head[qi];
                    const uint32_t row0 = st.peer_sent_rows[pi];
                    const uint32_t rem = st.peer_total_rows[pi] - row0;
                    const uint32_t n = rem < b_rows ? rem : b_rows;
                    const uint32_t peer = st.peer_rank[pi];
                    const uint32_t batch = row0 >> b_shift;
                    ready_addrs[mte_cnt] = st.peer_active_off[pi] + inbox_chunk_ready_rel_off(l, r, batch);
                    ready_peers[mte_cnt] = peer;
                    ready_batches[mte_cnt] = batch;
                    st.peer_sent_rows[pi] += n;
                    lanes.advance(qi, n < rem);
                    const bool is_last_in_batch = (mte_cnt + 1u == max_peers) ||
                                                  !(lanes.active & (1u << qi)) || (pi == last_mte_peer);
                    mte_push_peer_rows(payload, ub_base, ub_pref, run, l, src_routes, peer,
                                       st.peer_active_off[pi], row0, n, st.peer_cursor[pi],
                                       is_last_in_batch, mte_cnt);
                    total_n += n;
                    ++mte_cnt;
                    if (is_last_in_batch) break;
                }
                st.done = !lanes.active;
                if (rx_valid) advance_rx(l, kNumPullStages);
                wait<PIPE_MTE3, PIPE_S>(PipeEvent<PIPE_MTE3, PIPE_S>{kTxDone});
                DeviceMemOps::barrier_ddr();
                for (uint32_t k = 0u; k < mte_cnt; ++k) {
                    DeviceMemOps::store32(reinterpret_cast<__gm__ uint32_t*>(static_cast<uintptr_t>(ready_addrs[k])),
                                          run.epoch);
                }
                DeviceMemOps::barrier_ddr();
                if constexpr (kTrace) {
                    const uint64_t issued = trace.now();
                    for (uint32_t k = 0u; k < mte_cnt; ++k) {
                        trace.record(TraceEvent::kSendReadyIssue, issued, issued,
                                     ready_peers[k], ready_batches[k], kNone, kTraceSideSend);
                    }
                }
                out_q_idx = ready_peers[0];
                out_rows = total_n;
                return true;
            }
#if DG_DISPATCH_HAS_TILEXR_UDMA
            auto* ub_ranges = ub_at<DispatchFastWqeRange>(kUbFastWqeRangesOff);
            // EP64 fits all four physical SQ tables. Larger worlds reuse the same slot.
            const bool separate = num_data_qs * R <= kMaxRanks;
            auto* ub_cache = ub_at<DispatchTileXRPeerCacheEntry>(kUbFastWqePeerCacheOff) + (separate ? qi * R : 0u);
            DispatchQueue& q = data_qs[qi];
            if (q.staged) q.flush();
            // For T <= 256 (<= 24 rows/peer), all owned peers fit in 1 single doorbell (<= 60 BBs),
            // while T >= 512 uses 40-BB Wave-0 (2 peers x 19 BBs = 38 BBs) for 50/50 RX-TX overlap.
            const bool is_wave0 = !(st.wave_sent_mask & (1u << qi));
            const uint32_t wave_cap = (run.shape.num_tokens <= 256u || !is_wave0)
                ? kFastWqeMaxBatchBbs : kFastWqeWave0BatchBbs;
            if (q.free_sq_bbs() < wave_cap || q.free_cq_slots() < 2u) {
                q.poll();
                if (q.error) return false;
            }
            const uint32_t free_bb = q.free_sq_bbs();
            const uint32_t free_cq = q.free_cq_slots();
            const bool batched = batch_metadata(run);
            const bool zc_sf = (run.shape.num_tokens <= 256u);
            const uint32_t min_bb = zc_sf
                ? (2u * kFastWqeDataBbs + (batched ? 2u : 1u))
                : (batched ? kBatchMinBbs : kFastWqeMinBbs);
            const uint32_t trailer = zc_sf
                ? (batched ? 2u : 1u)   // optional Meta + Ready (SF emitted inline with X)
                : (batched ? 3u : 2u);  // packed SF + optional Meta + Ready
            if (free_bb < min_bb || !free_cq) {
                out_backpressured = true;
                out_q_idx = qi;
                continue;
            }

            if (!(st.cached_queues & (1u << qi))) {
                q.load_peer_cache_to_ub(ub_cache, R);
                st.cached_queues = (separate ? st.cached_queues : 0u) | (1u << qi);
            }

            // Data+Meta-First / Ready-Tail WQE layout:
            // Pack all Data + Meta WQEs contiguously at the front of the batch (flag=0, zero mid-batch
            // NIC SQ fences), then emit all Ready WQEs as a tail burst (STRONG_ORDER|FENCE on the
            // first and last Ready, COMPLETION only on the final BB of the batch).
            uint32_t nr = 0u, jobs = 0u, data_meta_bbs = 0u, ready_bbs = 0u, total_rows_staged = 0u;
            const uint32_t b_rows = effective_batch_rows(run);
            const uint32_t b_shift = effective_batch_shift(run);
            const uint32_t last_peer = lanes.tail[qi];
            for (;;) {
                if (!(lanes.active & (1u << qi))) break;
                const uint32_t pi = lanes.head[qi];
                const uint32_t rem_peer = st.peer_total_rows[pi] - st.peer_sent_rows[pi];
                const uint32_t row0 = st.peer_sent_rows[pi];
                const uint32_t batch_id = row0 >> b_shift;
                const uint32_t batch_cap = payload_batch_remaining(row0, batch_id, b_rows);
                const uint32_t batch_rem = rem_peer < batch_cap ? rem_peer : batch_cap;

                const uint32_t used_bb = data_meta_bbs + ready_bbs;
                const uint32_t ub_room_bb = (wave_cap > used_bb) ? (wave_cap - used_bb) : 0u;
                const uint32_t sq_room_bb = (free_bb > used_bb) ? (free_bb - used_bb) : 0u;
                const uint32_t room_bb = (ub_room_bb < sq_room_bb) ? ub_room_bb : sq_room_bb;
                if (nr >= kFastWqeMaxRanges || room_bb < min_bb) break;
                uint32_t n = 0u;
                if (zc_sf) {
                    const uint32_t tr_bb = batched ? 2u : 1u;
                    const uint32_t avail_data_bbs = (room_bb > tr_bb) ? ((room_bb - tr_bb) >> 1u) : 0u;
                    const uint32_t max_rows = (avail_data_bbs / kFastWqeDataBbs) * kFastWqeRowsPerJob +
                                              ((avail_data_bbs % kFastWqeDataBbs) ? 1u : 0u);
                    n = batch_rem < max_rows ? batch_rem : max_rows;
                } else {
                    n = fit_data_rows(room_bb, batch_rem, batched);
                }
                if (n == 0u) break;
                const bool is_batch_end = (n == batch_rem);
                const uint32_t data_jobs = (n + kFastWqeRowsPerJob - 1u) / kFastWqeRowsPerJob;
                const uint32_t dm_bb = (zc_sf ? 2u * fast_wqe_data_bbs(n) : fast_wqe_data_bbs(n)) +
                                       (is_batch_end ? (zc_sf ? (batched ? 1u : 0u) : (batched ? 2u : 1u)) : 0u);
                const uint32_t peer = st.peer_rank[pi];
                const uint64_t active_off = st.peer_active_off[pi];

                auto* rg = ub_ranges + (nr++);
                rg->inbox_rel = active_off + l.inbox_payload_off +
                                (static_cast<uint64_t>(r) * l.recv_payload_rows_per_src + row0) * H;
                rg->ready_dst_rel = active_off + inbox_chunk_ready_rel_off(l, r, batch_id);
                rg->epoch_addr = st.epoch_src_addr;
                rg->peer = peer;
                rg->peer_slot = peer;
                rg->row_begin = row0;
                rg->rows = n;
                rg->bb_begin = data_meta_bbs;
                rg->job_begin = jobs;
                jobs += data_jobs + (is_batch_end ? trailer : 0u);
                rg->job_end = jobs;
                rg->ready = is_batch_end ? 1u : 0u;
                rg->flags = 0u;
                rg->meta_rows = batched && is_batch_end ? row0 + n - (batch_id << b_shift) : 0u;
                data_meta_bbs += dm_bb;
                if (is_batch_end) ++ready_bbs;
                total_rows_staged += n;
                st.peer_sent_rows[pi] += n;
                if (!is_batch_end) break;
                lanes.advance(qi, n < rem_peer);
                // Wave-0 fast-start for T >= 256: ring the first doorbell immediately after
                // the first peer's batch so routed rows hit the wire without waiting for peer 2..N.
                if (is_wave0 && run.shape.num_tokens >= 256u) break;
                // Complete 1 round over all owned peers per wave (1 batch_id per Doorbell)
                // so Wave 0/1/2 Ready signals overlap cleanly with RX copies across all 6 experts.
                if (pi == last_peer) break;
            }
            const uint32_t bb = data_meta_bbs + ready_bbs;
            if (ready_bbs > 0u) {
                uint32_t r_idx = 0u;
                for (uint32_t i = 0u; i < nr; ++i) {
                    if (ub_ranges[i].ready == 0u) continue;
                    const uint32_t r_bb = data_meta_bbs + r_idx;
                    ub_ranges[i].ready = 1u | ((r_bb + 1u) << 16u);
                    if (r_idx + 1u == ready_bbs) {
                        ub_ranges[i].flags = DispatchQueue::kOrderedCompletionFlags;
                    } else if (r_idx == 0u) {
                        ub_ranges[i].flags = DispatchQueue::kOrderedFlags;
                    } else {
                        ub_ranges[i].flags = 0u;
                    }
                    ++r_idx;
                }
            } else if (nr > 0u) {
                ub_ranges[nr - 1u].flags = DispatchQueue::kOrderedCompletionFlags;
            }
            const uint32_t comps = (nr > 0u) ? 1u : 0u;
            st.wave_sent_mask |= (1u << qi);

            {
                const uint32_t buf_idx = st.wqe_buf_idx;
                st.wqe_buf_idx = (buf_idx + 1u) % kNumFastWqeBufs;
                const uint32_t scratch_off = kUbFastWqeScratchOff + buf_idx * kFastWqeBufBytes;
                asc_sync_data_barrier(DSB_UB);
                pipe_fence<PIPE_S, PIPE_V>(5u);
                const uint64_t src_base = run.workspace_base + run.regions.d_send_staging.offset +
                                          l.batch_meta_src_off;
                const uint64_t sf_src_base = run.workspace_base + run.regions.d_send_staging.offset +
                                             l.batch_sf_src_off;
                const uint64_t meta_off = l.inbox_meta_off + uint64_t{r} * L * l.recv_slot_cap * sizeof(uint64_t);
                const uint64_t data_off = l.inbox_payload_off + uint64_t{r} * l.recv_payload_rows_per_src * H;
                const uint64_t sf_dst_off = l.inbox_sf_off + uint64_t{r} * l.recv_payload_rows_per_src * sf_bytes;
                auto* meta = ub_at<uint64_t>(kUbMetaOff + buf_idx * kMetaBufBytes);
                auto* rmap = route_cache_ready ? ub_at<const uint8_t>(kUbRouteCacheMapOff) : nullptr;
                auto* rbuf = route_cache_ready ? ub_at<const UbRouteEntry>(kUbRouteCacheOff) : nullptr;
                if (zc_sf) {
                    asc_vf_call<vf_build_dispatch_fast_wqes<true>>(
                        dim3(kDispatchSimtWqeThreads, 1, 1),
                        ub_ranges, ub_cache, ub_pref, ub_at<uint64_t>(scratch_off),
                        src_routes, l.src_slot_cap, L, H, sf_bytes,
                        run.input_x, run.input_x_sf,
                        jobs, q.head, q.sq_depth(), q.local_token_hi, meta, src_base,
                        meta_off - data_off, l.recv_payload_rows_per_src,
                        sf_src_base, sf_dst_off - data_off, expert_send_shift(r, L), rmap, rbuf);
                } else {
                    asc_vf_call<vf_build_dispatch_fast_wqes<false>>(
                        dim3(kDispatchSimtWqeThreads, 1, 1),
                        ub_ranges, ub_cache, ub_pref, ub_at<uint64_t>(scratch_off),
                        src_routes, l.src_slot_cap, L, H, sf_bytes,
                        run.input_x, run.input_x_sf,
                        jobs, q.head, q.sq_depth(), q.local_token_hi, meta, src_base,
                        meta_off - data_off, l.recv_payload_rows_per_src,
                        sf_src_base, sf_dst_off - data_off, expert_send_shift(r, L), rmap, rbuf);
                }
                notify<PIPE_V, PIPE_MTE3>(PipeEvent<PIPE_V, PIPE_MTE3>{DispatchQueue::kEvFastWqeBase + buf_idx});
                // Cover VF construction with one RX group, then put the SQ marker
                // ahead of the rest of the ring so the DB need not wait for those writes.
                constexpr uint32_t kBuildGroups = 1u;
                if (rx_valid) advance_rx(l, kBuildGroups);
                wait<PIPE_V, PIPE_MTE3>(PipeEvent<PIPE_V, PIPE_MTE3>{DispatchQueue::kEvFastWqeBase + buf_idx});
                q.flush_fast_wqe_bbs(ub_at<uint8_t>(scratch_off), buf_idx, bb, comps);
                st.done = !lanes.active;
                if (rx_row < rx_valid) advance_rx(l, kNumPullStages - kBuildGroups);
                q.commit_fast_wqes(buf_idx);
                if constexpr (kTrace) {
                    // One doorbell can publish several peer Ready writes. Ignore partial ranges.
                    const uint64_t issued = trace.now();
                    const uint64_t position = (uint64_t{rx_valid ? rx_row : 0u} << 32u) | q.committed;
                    trace.record(TraceEvent::kSendDoorbell, issued, issued, qi, position,
                                 total_rows_staged * stride, kTraceSideSend);
                    for (uint32_t i = 0u; i < nr; ++i) {
                        if (ub_ranges[i].ready != 0u) {
                            trace.record(TraceEvent::kSendReadyIssue, issued, issued,
                                         ub_ranges[i].peer, ub_ranges[i].row_begin >> b_shift,
                                         qi, kTraceSideSend);
                        }
                    }
                }
                out_q_idx = qi;
                out_ranges = nr;
                out_rows = total_rows_staged;
                return true;
            }
#endif
        }
        return false;
    }

    __aicore__ bool can_use_fused_stage12a(const DispatchPrivateLayout& l) const {
        const uint32_t R = run.shape.num_ranks;
        const uint32_t E = run.shape.num_experts;
        const uint32_t L = run.shape.local_experts();
        const uint32_t P = run.shape.num_topk;
        return peer_table_ready && all_peermem_meta && !l.compact_return_id &&
               P > 0u && P <= kMaxTopk && E > 0u && E <= kMaxFastExperts &&
               L > 0u && R > 0u && R <= kMaxRanks;
    }

    template <uint32_t TopK>
    __aicore__ void scan_tiles(const DispatchPrivateLayout& l, uint32_t t0, uint32_t t1) {
        const auto& shape = run.shape;
        const uint32_t P = TopK ? TopK : shape.num_topk;
        const uint32_t tile = kRouteTileMult * (kSimtWarpSize / P) * (kDispatchSimtMetaThreads / kSimtWarpSize);
        const uint32_t L = shape.local_experts();
        auto* routes = region_ptr<SrcRouteEntry>(run.workspace_base, run.regions.d_send_staging,
                                                 l.src_expert_routes_off);
        auto* self = region_ptr<uint64_t>(run.workspace_base, run.regions.d_recv_inbox,
            l.inbox_meta_off + uint64_t{shape.rank} * L * l.recv_slot_cap * sizeof(uint64_t));
        auto* indices = reinterpret_cast<__gm__ uint8_t*>(run.topk_idx);
        auto* weights_gm = reinterpret_cast<__gm__ uint8_t*>(run.topk_weights);
        const bool has_wgt = (run.topk_weights != 0u);
        const PipeEvent<PIPE_MTE2, PIPE_V> full{0u};
        const PipeEvent<PIPE_V, PIPE_MTE2> empty{0u};
        auto issue_tile = [&](uint32_t pos, uint32_t b) __aicore__ {
            const uint32_t left = shape.num_tokens - pos;
            const uint32_t rows = left < tile ? left : tile;
            const uint32_t idx_bytes = rows * P * static_cast<uint32_t>(sizeof(uint64_t));
            auto* idx = ub_base + kUbSimtMetaEnd + b * kRouteTileBytes;
            copy_gm_to_ub(idx, indices + uint64_t{pos} * P * sizeof(uint64_t), 1u, idx_bytes, idx_bytes);
            if (has_wgt) {
                const uint32_t wgt_bytes = rows * P * static_cast<uint32_t>(sizeof(uint32_t));
                auto* wgt = ub_base + kUbSimtMetaEnd + 2u * kRouteTileBytes + b * kRouteWgtTileBytes;
                copy_gm_to_ub(wgt, weights_gm + uint64_t{pos} * P * sizeof(uint32_t), 1u, wgt_bytes, wgt_bytes);
            }
            notify<PIPE_MTE2, PIPE_V>(full, b);
        };
        if (shape.num_tokens == 0u) return;
        issue_tile(0u, 0u);
        uint32_t buf = 0u;
        for (uint32_t begin = 0u; begin < shape.num_tokens; begin += tile, buf ^= 1u) {
            const uint32_t next = begin + tile;
            if (next < shape.num_tokens) {
                if (begin >= tile) wait<PIPE_V, PIPE_MTE2>(empty, buf ^ 1u);
                issue_tile(next, buf ^ 1u);
            }
            const uint32_t left = shape.num_tokens - begin;
            const uint32_t rows = left < tile ? left : tile;
            auto* idx = ub_base + kUbSimtMetaEnd + buf * kRouteTileBytes;
            auto* wgt = has_wgt
                ? reinterpret_cast<__ubuf__ const uint32_t*>(
                      ub_base + kUbSimtMetaEnd + 2u * kRouteTileBytes + buf * kRouteWgtTileBytes)
                : nullptr;
            wait<PIPE_MTE2, PIPE_V>(full, buf);
            asc_vf_call<vf_route_tile<TopK>>(
                dim3(kDispatchSimtMetaThreads, 1, 1), reinterpret_cast<__ubuf__ uint64_t*>(idx), wgt,
                ub_at<uint8_t>(kUbSimtOwnOff), ub_at<const uint8_t>(kUbRouteCacheMapOff),
                ub_at<UbRouteEntry>(kUbRouteCacheOff),
                ub_at<uint32_t>(kUbSimtCntOff), ub_at<uint32_t>(kUbSimtErrOff),
                region_ptr<uint32_t>(run.workspace_base, run.regions.expect_mask, 0u),
                region_ptr<uint32_t>(run.workspace_base, run.regions.return_map, 0u), routes, self,
                begin, rows, t0, t1, shape.num_max_tokens_per_rank, P, shape.num_experts,
                shape.rank * L, l.src_slot_cap);
            if (begin + 2u * tile < shape.num_tokens) notify<PIPE_V, PIPE_MTE2>(empty, buf);
        }
    }

    __aicore__ bool stage1_and_stage2a_fused_ub(
        const DispatchPrivateLayout& l,
        uint32_t epoch,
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

        auto* ub_peers = ub_at<const UbPeerInfo>(kUbPeerTableOff);
        auto* ub_err = ub_at<uint32_t>(kUbSimtErrOff);
        auto* ub_own = ub_at<uint8_t>(kUbSimtOwnOff);
        auto* ub_cnt = ub_at<uint32_t>(kUbSimtCntOff);
        auto* ub_send_pref = (L <= kFastWqeMaxLocalExperts) ? ub_at<uint32_t>(kUbFastWqePeerPrefOff) : nullptr;

        const uint32_t t_begin = static_cast<uint32_t>(uint64_t{T} * local_id / pool_size);
        const uint32_t t_end = static_cast<uint32_t>(uint64_t{T} * (local_id + 1u) / pool_size);
        auto* topk_idx_ptr = reinterpret_cast<__gm__ uint64_t*>(static_cast<uintptr_t>(run.topk_idx));
        auto* topk_wgt_ptr = reinterpret_cast<__gm__ uint32_t*>(static_cast<uintptr_t>(run.topk_weights));
        auto* exp_ptr = region_ptr<uint32_t>(run.workspace_base, run.regions.expect_mask, 0u);
        auto* ret_ptr = region_ptr<uint32_t>(run.workspace_base, run.regions.return_map, 0u);
        auto* cnt_ptr = region_ptr<uint32_t>(run.workspace_base, run.regions.d_send_staging, l.src_expert_count_off);
        auto* routes_ptr = region_ptr<SrcRouteEntry>(
            run.workspace_base, run.regions.d_send_staging, l.src_expert_routes_off);
        const uint64_t inbox_cnt_r_off = inbox_count_rel_off(l, r, 0u);

        pipe_fence<PIPE_S, PIPE_V>(5u);
        if (batch_metadata(run)) {
            auto* ub_rmap = ub_at<uint8_t>(kUbRouteCacheMapOff);
            asc_vf_call<vf_route_counts<false>>(dim3(kDispatchSimtMetaThreads, 1, 1),
                ub_peers, ub_own, ub_cnt, ub_err, ub_send_pref, ub_rmap, R, L, r, local_id, pool_size, inbox_cnt_r_off, epoch,
                worker_tasks(l, local_id));
            switch (P) {
                case 6u: scan_tiles<6u>(l, t_begin, t_end); break;
                case 8u: scan_tiles<8u>(l, t_begin, t_end); break;
                case 32u: scan_tiles<32u>(l, t_begin, t_end); break;
                default: scan_tiles<0u>(l, t_begin, t_end); break;
            }
            route_cache_ready = true;
            // Overlap TileXR QP bind() & registered_source() GM loads on PIPE_S behind scan_tiles() on PIPE_V.
            prefetch_bind_fast_wqe_queues();
            // Publish self rows and mappings before their Count and per-worker tag.
            pipe_fence<PIPE_V, PIPE_S>(5u);
            DeviceMemOps::barrier_ddr();
            asc_vf_call<vf_route_counts<true>>(dim3(kDispatchSimtMetaThreads, 1, 1),
                ub_peers, ub_own, ub_cnt, ub_err, ub_send_pref, ub_rmap, R, L, r, local_id, pool_size, inbox_cnt_r_off, epoch,
                worker_tasks(l, local_id));
            // Overlap 2 KB MTE2 peer_cache prefetch behind vf_route_counts<true> on PIPE_V.
            prefetch_fast_wqe_peer_cache();
            for (uint32_t ri = 0u; ri < kAsyncCopyRingDepth; ++ri) {
                DeviceMemOps::store32(ring_rem_ptr(l, local_id, ri), 0u);
            }
            next_ring_slot = 0u;
            offered_any_flag = false;
            rx_inline_blocks = 0u;
        } else {
            asc_vf_call<vf_stage12a_simt<>>(
                dim3(kDispatchSimtMetaThreads, 1, 1),
                ub_peers, ub_err, ub_own, ub_cnt, ub_send_pref,
                topk_idx_ptr, topk_wgt_ptr, exp_ptr, ret_ptr, cnt_ptr, routes_ptr,
                l.inbox_meta_off, inbox_cnt_r_off,
                R, r, T, Tmax, P, E, L, l.src_slot_cap, l.recv_slot_cap,
                t_begin, t_end, local_id, pool_size, epoch);
        }
        pipe_fence<PIPE_V, PIPE_S>(5u);
        if (ub_send_pref != nullptr) send_prefix_ub_ready = true;

        if (ub_err[0] != 0u) {
            err_code = static_cast<ErrorCode>(ub_err[1]);
            err_kind = ObjectKind::kNone;
            err_obj_id = ub_err[2];
            err_expected = ub_err[3];
            err_observed = ub_err[4];
            return false;
        }
        return true;
    }

    // Dynamic arrivals reuse the fixed prefix tables only after the route stage exits.
    __aicore__ bool enable_arrival_blocks() {
        stage3_ub_tables_ready = peer_table_ready && any_push_payload &&
            run.shape.num_ranks <= kArrivalRanks && run.shape.local_experts() <= kFastWqeMaxLocalExperts;
        const uint32_t max_owners = run.shape.local_experts() < kMaxParallelOwners
            ? run.shape.local_experts() : kMaxParallelOwners;
        const uint32_t owners = pool_size < max_owners ? pool_size : max_owners;
        const uint32_t total_slots = owners * kTaskSlots;
        task_cursor = total_slots > 0u
            ? ((local_id % owners) * kTaskSlots + (local_id % kTaskSlots)) % total_slots
            : 0u;
        return stage3_ub_tables_ready;
    }

    template <bool kTrace>
    __aicore__ ArrivalResult probe_arrivals(const DispatchPrivateLayout& l, uint32_t e, uint32_t first,
                                           uint32_t total, bool init) {
        if constexpr (kTrace) early_b = kNone;
        const uint32_t chain = (pool_size >= kWeightPoolSlots &&
                                run.shape.local_experts() <= kMaxParallelOwners &&
                                run.shape.local_experts() <= pool_size * kWeightPoolSlots)
            ? (e / pool_size) : (e % kWeightPoolSlots);
        auto& block = open[chain];
        const uint32_t B = run.shape.num_block_slots;
        const uint32_t max_owners = run.shape.local_experts() < kMaxParallelOwners
            ? run.shape.local_experts() : kMaxParallelOwners;
        const bool partial = batch_metadata(run) && B > max_owners;
        segment_off = kArrivalSegmentsOff + chain * kBlockM * sizeof(ArrivalSegment);
        auto* result = ub_at<ArrivalResult>(kArrivalResultOff);
        asc_vf_call<vf_probe_arrivals<kTrace>>(
            dim3(kSimtWarpSize, 1, 1), ub_at<SourceProgress>(kArrivalStateOff) + e * kArrivalRanks,
            ub_at<ArrivalSegment>(segment_off), result,
            region_ptr<uint64_t>(run.workspace_base, run.regions.d_recv_inbox, l.inbox_counts_off),
            region_ptr<uint32_t>(run.workspace_base, run.regions.d_recv_inbox, l.inbox_chunk_ready_off),
            reinterpret_cast<__gm__ uint32_t*>(static_cast<uintptr_t>(run.expert_recv_stats)),
            run.shape.num_ranks, run.shape.local_experts(), run.shape.rank, run.epoch, e,
            first, total, static_cast<uint32_t>(init), l.recv_slot_cap, l.max_batches_per_src,
            block.rows, block.segments, partial, effective_batch_shift(run));
        pipe_fence<PIPE_V, PIPE_S>(5u);
        arrival_segments = result->segments;
        const uint32_t rows = result->valid;
        if (!partial || !rows || result->overflow) return {result->total, rows, arrival_segments, result->overflow};
        if (rows == kBlockM || first + rows == result->total) {
            reserved_b = block.b;
            issued_prefix = block.issued;
            block = {};
            return {result->total, rows, arrival_segments, 0u};
        }

        block.rows = rows;
        block.segments = arrival_segments;
        if (block.issued != rows && (rows - block.issued) < kTaskRows) {
            if (block.b == kNone) {
                // A speculative reservation must see two free generations. A CAS loss
                // leaves only UB state behind and never consumes a logical block.
                const uint32_t b = load_ctrl(l, kCtrlNextBlockB);
                if (!acquire_block_free(block_slot(b, B), block_gen(b, B) - 1u) ||
                    !acquire_block_free(block_slot(b + 1u, B), block_gen(b + 1u, B) - 1u) ||
                    asc_atomic_cas(ctrl_ptr(l, kCtrlNextBlockB), b, b + 1u) != b)
                    return {result->total, 0u, 0u, 0u};
                block.b = b;
            } else {
                // A later probe observed additional Ready words for this generation.
                DeviceMemOps::barrier_ddr();
            }
            const uint64_t off = l.inbox_meta_off +
                (uint64_t{run.shape.rank} * run.shape.local_experts() + e) * l.recv_slot_cap * sizeof(uint64_t);
            asc_vf_call<vf_prepare_partial<>>(dim3(kBlockM, 1, 1),
                ub_at<ArrivalSegment>(segment_off), arrival_segments, block.issued, rows,
                ub_at<uint32_t>(kUbRowSrcOff), ub_at<uint32_t>(kUbRowTokenOff),
                ub_at<uint32_t>(kUbRowSeqOff), ub_at<uint32_t>(kUbRowBufOff),
                region_ptr<uint64_t>(run.workspace_base, run.regions.d_recv_inbox, off),
                run.shape.rank, run.shape.num_topk);
            pipe_fence<PIPE_V, PIPE_S>(5u);
            // The final RX marker on this same MTE3 stream also covers this prefix.
            if constexpr (kTrace) {
                early_b = block.b;
                early_begin = block.issued;
            }
            block.issued = mte_copy_routed_block_payload(payload, block.issued, kNumPullStages,
                ub_base, run, l, block_slot(block.b, B), rows, ub_at<uint32_t>(kUbRowSrcOff),
                ub_at<uint32_t>(kUbRowTokenOff), ub_at<uint32_t>(kUbRowSeqOff), ub_at<uint32_t>(kUbRowBufOff));
            if constexpr (kTrace) early_end = block.issued;
        }
        return {result->total, 0u, 0u, 0u};
    }

    __aicore__ uint32_t claim_arrival_block(const DispatchPrivateLayout& l) {
        const uint32_t b = reserved_b;
        reserved_b = kNone;
        return b == kNone ? atomic_add_ctrl(l, kCtrlNextBlockB, 1u) : b;
    }

    __aicore__ void trace_progress(const DispatchPrivateLayout& /*l*/, DispatchTrace<true>& trace,
                                    uint32_t e, uint64_t observed) const {
        if (early_b != kNone)
            trace.record(TraceEvent::kRecvEarlyIssue, observed, observed, early_b, early_begin,
                         early_end - early_begin, kTraceSideRecv);
        if constexpr (kDispatchVerboseRecvTrace) {
            auto* masks = ub_at<uint32_t>(kArrivalResultOff + sizeof(ArrivalResult));
            auto* state = ub_at<SourceProgress>(kArrivalStateOff) + e * kArrivalRanks;
            for (uint32_t group = 0u; group < 2u; ++group) {
                for (uint32_t mask = masks[group]; mask; mask &= mask - 1u) {
                    const uint32_t src = group * kSimtWarpSize + __builtin_ctz(mask);
                    const uint32_t batch = (state[src].base + state[src].arrived - 1u) >> effective_batch_shift(run);
                    for (uint32_t n = masks[kProbeMasks + src]; n; --n)
                        trace.record(TraceEvent::kRecvProgress, observed, observed, e, src, batch + 1u - n, kTraceSideRecv);
                }
            }
        } else {
            (void)e;
        }
    }

    __aicore__ ArrivalSegment arrival_segment(uint32_t j) const {
        auto* p = ub_at<const ArrivalSegment>(segment_off) + j;
        return {p->src, p->local_row, p->payload_row, p->dst_row};
    }

    __aicore__ bool can_use_simt_stage2b() const {
        return (num_data_qs == 0u || all_peermem_meta) &&
               run.shape.num_ranks <= kMaxRanks && run.shape.local_experts() > 0u;
    }

    __aicore__ bool stage2b_wait_counts_simt(
        const DispatchPrivateLayout& l,
        uint32_t epoch,
        ErrorCode& err_code,
        ObjectKind& err_kind,
        uint32_t& err_obj_id,
        uint32_t& err_expected,
        uint32_t& err_observed
    ) {
        const uint32_t R = run.shape.num_ranks;
        const uint32_t L = run.shape.local_experts();
        auto* ub_err = ub_at<uint32_t>(kUbSimtErrOff);
        auto* inbox_cnts = region_ptr<uint64_t>(run.workspace_base, run.regions.d_recv_inbox, l.inbox_counts_off);
        auto* exp_pref = region_ptr<uint32_t>(
            run.workspace_base, run.regions.d_send_staging, l.expert_src_prefix_off);
        auto* exp_plans = region_ptr<ExpertPlanEntry>(
            run.workspace_base, run.regions.d_send_staging, l.expert_plan_off);
        auto* ebc_base = region_ptr<uint8_t>(run.workspace_base, run.regions.expert_block_count, 0u);
        auto* recv_stats = reinterpret_cast<__gm__ uint32_t*>(static_cast<uintptr_t>(run.expert_recv_stats));
        auto* cum_stats = reinterpret_cast<__gm__ int32_t*>(
            static_cast<uintptr_t>(run.cumulative_local_expert_recv_stats));
        auto* local_stop = signal_ptr(run.workspace_base, run.regions.local_stop, 0u);
        auto* abort_slots = signal_ptr(run.workspace_base, run.regions.abort_slots, 0u);
        auto* peer_abort = signal_ptr(run.workspace_base, run.regions.peer_abort, 0u);

        pipe_fence<PIPE_S, PIPE_V>(5u);
        asc_vf_call<vf_stage2b_wait_and_prefix<>>(
            dim3(kDispatchSimtMetaThreads, 1, 1),
            ub_err, inbox_cnts, exp_pref, exp_plans, ebc_base, recv_stats, cum_stats,
            local_stop, abort_slots, peer_abort, R, L, l.recv_slot_cap, local_id, pool_size, epoch);
        pipe_fence<PIPE_V, PIPE_S>(5u);

        if (ub_err[0] != 0u) {
            if (ub_err[1] == 0xffffffffu) return false;  // Stopped by abort
            err_code = static_cast<ErrorCode>(ub_err[1]);
            err_kind = ObjectKind::kNone;
            err_obj_id = ub_err[2];
            err_expected = ub_err[3];
            err_observed = ub_err[4];
            return false;
        }
        return true;
    }

    // Cache expert_src_prefix & src_payload_base in persistent UB once after Stage 2b.
    __aicore__ void cache_stage3_tables_ub(const DispatchPrivateLayout& l) {
        const uint32_t R = run.shape.num_ranks;
        const uint32_t L = run.shape.local_experts();
        if (!peer_table_ready || R == 0u || R > kMaxRanks || L == 0u || L > kFastWqeMaxLocalExperts) {
            stage3_ub_tables_ready = false;
            return;
        }
        auto* exp_pref = region_ptr<uint32_t>(
            run.workspace_base, run.regions.d_send_staging, l.expert_src_prefix_off);
        auto* send_counts = !send_prefix_ub_ready
            ? region_ptr<uint32_t>(run.workspace_base, run.regions.d_send_staging, l.src_expert_count_off)
            : nullptr;
        pipe_fence<PIPE_S, PIPE_V>(5u);
        asc_vf_call<vf_cache_stage3_tables<>>(
            dim3(kDispatchSimtPeerThreads, 1, 1),
            ub_at<uint32_t>(kUbExpPrefixOff), ub_at<uint32_t>(kUbSrcPayloadBaseOff),
            ub_at<uint32_t>(kUbFastWqePeerPrefOff), ub_at<const UbPeerInfo>(kUbPeerTableOff),
            exp_pref, send_counts, R, L, run.shape.rank, any_push_payload ? 1u : 0u);
        pipe_fence<PIPE_V, PIPE_S>(5u);
        if (send_counts != nullptr) send_prefix_ub_ready = true;
        stage3_ub_tables_ready = true;
    }

    __aicore__ bool can_use_simt_emit() const { return stage3_ub_tables_ready; }

    __aicore__ bool emit_routed_block_plan_ub(
        const DispatchPrivateLayout& l, uint32_t s, uint32_t b, uint32_t e_local,
        uint32_t first, uint32_t valid, uint32_t epoch,
        ErrorCode& err_code, uint32_t& err_obj_id, uint32_t& err_expected, uint32_t& err_observed
    ) {
        ready_row = 0u;
        task_generation = b < (1u << 30u) ? task_tag(epoch, b) : 0u;
        auto* ub_err = ub_at<uint32_t>(kUbCopyScratchOff);
        auto* inbox_meta = region_ptr<uint8_t>(run.workspace_base, run.regions.d_recv_inbox, l.inbox_meta_off);
        auto* blk_gm = reinterpret_cast<__gm__ uint32_t*>(
            block_desc_ptr(run.workspace_base + run.regions.block_desc.offset, s));
        auto* rows_gm = reinterpret_cast<__gm__ uint32_t*>(
            row_desc_ptr(run.workspace_base, run.regions, s, 0u));
        pipe_fence<PIPE_S, PIPE_V>(5u);
        asc_vf_call<vf_emit_routed_block_plan<>>(
            dim3(kDispatchSimtEmitThreads, 1, 1),
            ub_at<const ArrivalSegment>(segment_off), arrival_segments,
            ub_at<const uint32_t>(kUbExpPrefixOff), ub_at<const uint32_t>(kUbSrcPayloadBaseOff),
            ub_at<uint32_t>(kUbRowSrcOff), ub_at<uint32_t>(kUbRowTokenOff), ub_at<uint32_t>(kUbRowSeqOff),
            any_push_payload ? ub_at<uint32_t>(kUbRowBufOff) : nullptr,
            ub_err, inbox_meta, batch_metadata(run) ? run.shape.rank : kNone, blk_gm, rows_gm,
            run.shape.num_ranks, run.shape.local_experts(), run.shape.num_topk,
            run.shape.num_max_tokens_per_rank, l.recv_slot_cap,
            l.compact_return_id ? 1u : 0u, epoch, b, e_local, first, valid);
        pipe_fence<PIPE_V, PIPE_S>(5u);
        if (ub_err[0] != 0u) {
            err_code = static_cast<ErrorCode>(ub_err[1]);
            err_obj_id = ub_err[2];
            err_expected = ub_err[3];
            err_observed = ub_err[4];
            return false;
        }
        return true;
    }

    template <typename CheckReady>
    __aicore__ bool check_routed_block_inbox_ready_ub(
        const DispatchPrivateLayout& l, uint32_t valid, CheckReady&& check_ready
    ) {
        if (!any_push_payload) return true;
        const uint32_t self_rank = run.shape.rank;
        auto* ub_src = ub_at<const uint32_t>(kUbRowSrcOff);
        auto* ub_seq = ub_at<const uint32_t>(kUbRowSeqOff);
        // The SIMT plan reuses the scalar RowDesc buffer for exclusive source ends.
        // Rows of one source are consecutive. Resume at the first unconfirmed batch.
        auto* ends = ub_at<const uint32_t>(kUbRowBufOff);
        while (ready_row < valid) {
            const uint32_t src = ub_src[ready_row];
            const uint32_t end = ends[ready_row];
            if (src == self_rank) {
                ready_row = end;
                continue;
            }
            const uint32_t b_rows = effective_batch_rows(run);
            const uint32_t seq = ub_seq[ready_row];
            const uint32_t batch_id = seq / b_rows;
            if (!check_ready(src, batch_id)) return false;
            const uint32_t next = ready_row + payload_batch_remaining(seq, batch_id, b_rows);
            ready_row = next < end ? next : end;
        }
        return true;
    }

    __aicore__ __gm__ uint8_t* task_base_bytes(const DispatchPrivateLayout& l) const {
        return region_ptr<uint8_t>(run.workspace_base, run.regions.d_send_staging, l.meta_send_staging_off);
    }
    __aicore__ __gm__ CopyTask* worker_tasks(const DispatchPrivateLayout& l, uint32_t owner) const {
        return reinterpret_cast<__gm__ CopyTask*>(
            task_base_bytes(l) + static_cast<uint64_t>(owner) * kWorkerTaskAreaBytes);
    }
    __aicore__ __gm__ uint32_t* ring_rem_ptr(const DispatchPrivateLayout& l, uint32_t owner, uint32_t r) const {
        return reinterpret_cast<__gm__ uint32_t*>(
            task_base_bytes(l) + static_cast<uint64_t>(owner) * kWorkerTaskAreaBytes +
            kRingRemBaseOff + static_cast<uint64_t>(r) * kSignalStrideBytes);
    }
    __aicore__ bool all_async_copies_drained(const DispatchPrivateLayout& l) const {
        if ((!batch_metadata(run) && !is_split32_16tx16rx(run)) || pool_size == 1u) return true;
        for (uint32_t r = 0u; r < kAsyncCopyRingDepth; ++r) {
            if (DeviceMemOps::load32(ring_rem_ptr(l, local_id, r)) != 0u) return false;
        }
        return true;
    }

    // MTE and SQ issue have consumed their metadata scratch before this visit.
    // Helpers can run even during the final rendezvous. The owner also competes
    // for unclaimed tails, so forward progress never requires an idle peer.
    template <bool kEnableTrace>
    __aicore__ bool help_copy(const DispatchPrivateLayout& l, DispatchTrace<kEnableTrace>& trace) {
        const bool split32 = is_split32_16tx16rx(run);
        if ((!batch_metadata(run) && !split32) || pool_size == 1u) return false;
        if (load_ctrl(l, kCtrlAnyCopyTaskOffered) == 0u) return false;
        const uint32_t max_owners = run.shape.local_experts() < kMaxParallelOwners
            ? run.shape.local_experts() : kMaxParallelOwners;
        const uint32_t owners = pool_size < max_owners ? pool_size : max_owners;
        const uint32_t owner_base = split32
            ? kSplit32TxWorkers
            : arrival_owner_base(run.shape.rank, pool_size, run.shape.local_experts());
        const uint32_t size = owners * kTaskSlots;
        auto* result = ub_at<uint64_t>(kUbMetaOff);
        asc_vf_call<vf_claim_task<>>(dim3(kSimtWarpSize, 1, 1),
            task_base_bytes(l), split32 ? nullptr : barrier_slot_ptr(l, 0u), result,
            run.epoch, owners, owner_base, pool_size, task_cursor);
        pipe_fence<PIPE_V, PIPE_S>(5u);
        const uint64_t tag = result[0];
        if (!tag) {
            task_cursor = task_cursor + 1u < size ? task_cursor + 1u : 0u;
            return false;
        }
        const uint32_t index = static_cast<uint32_t>(result[1]);
        task_cursor = index + 1u < size ? index + 1u : 0u;
        const uint32_t o = owner_base + index / kTaskSlots;
        const uint32_t owner = o < pool_size ? o : o - pool_size;
        auto* task = worker_tasks(l, owner) + (index % kTaskSlots);
        DeviceMemOps::barrier_ddr();
        auto* desc = ub_at<CopyTask>(kUbMetaOff);
        copy_gm_to_ub(reinterpret_cast<__ubuf__ uint8_t*>(desc), reinterpret_cast<__gm__ uint8_t*>(task),
                      1u, sizeof(CopyTask), sizeof(CopyTask));
        pipe_fence<PIPE_MTE2, PIPE_S>(5u);
        const uint64_t t_help = trace.now();
        const uint32_t b = static_cast<uint32_t>(tag) >> 2u;
        const uint32_t rows = desc->rows;
        const uint32_t s = desc->slot;
        const uint32_t g = desc->gen;
        const uint32_t r = desc->ring_idx;
        mte_copy_routed_block_payload(payload, 0u, kTaskRows, ub_base, run, l,
            s, rows, desc->src, desc->token, desc->seq, nullptr, desc->begin, split32);
        pipe_fence<PIPE_MTE3, PIPE_S>(5u);
        DeviceMemOps::barrier_ddr();
        DeviceMemOps::store64(&task->state, tag + 1u);
        const uint32_t prev = asc_atomic_add(ring_rem_ptr(l, owner, r), ~0u);
        if (prev == 1u) {
            publish_x_ready(s, g);
            if constexpr (kEnableTrace) {
                const uint64_t t_xr = trace.now();
                trace.record(TraceEvent::kRecvXReadyPub, t_xr, t_xr, b, s, 1u, kTraceSideRecv);
            }
        }
        if constexpr (kEnableTrace) {
            trace.record(TraceEvent::kRecvHelpCopy, t_help, trace.now(), b, owner, rows, kTraceSideRecv);
        }
        return true;
    }

    __aicore__ void advance_rx(const DispatchPrivateLayout& l, uint32_t groups) {
        rx_row = mte_copy_routed_block_payload(
            payload, rx_row, groups, ub_base, run, l, rx_slot, rx_valid,
            ub_at<const uint32_t>(kUbRowSrcOff), ub_at<const uint32_t>(kUbRowTokenOff),
            ub_at<const uint32_t>(kUbRowSeqOff),
            any_push_payload ? ub_at<const uint32_t>(kUbRowBufOff) : nullptr);
        rx_advanced = true;
        if (rx_row == rx_valid) notify<PIPE_MTE3, PIPE_S>(PipeEvent<PIPE_MTE3, PIPE_S>{kRxDone});
    }

    // Returns: 0 = in progress, 1 = completed inline (caller publishes XReady),
    //          2 = async offered (last helper publishes XReady).
    template <bool kEnableTrace>
    __aicore__ uint32_t copy_routed_block_payload_ub(
        const DispatchPrivateLayout& l, uint32_t slot, uint32_t gen, uint32_t valid, bool interleave,
        DispatchTrace<kEnableTrace>& trace
    ) {
        // When senders are still active (interleave=true), all 16 D-AIVs are busy sending so
        // no helper is idle to pick up async CopyTasks (~15-16.5 us stall on block 0).
        // Inline-copy each Recv owner's first routed block in one shot (~4 us) to publish XReady
        // immediately, then switch to the 4-block async CopyTask ring for all subsequent blocks.
        const bool fast_inline = interleave && (rx_inline_blocks == 0u);
        if (!rx_valid && !local_done) {
            const uint32_t rem_rows = valid - issued_prefix;
            if (!fast_inline && batch_metadata(run) && task_generation && pool_size > 1u && rem_rows > kTaskRows) {
                uint32_t r = kNone;
                for (uint32_t k = 0u; k < kAsyncCopyRingDepth; ++k) {
                    const uint32_t cand = (next_ring_slot + k) % kAsyncCopyRingDepth;
                    if (DeviceMemOps::load32(ring_rem_ptr(l, local_id, cand)) == 0u) {
                        r = cand;
                        break;
                    }
                }
                if (r == kNone) {
                    help_copy(l, trace);
                    return 0u;
                }
                if (issued_prefix > 0u) {
                    pipe_fence<PIPE_MTE3, PIPE_S>(5u);
                    DeviceMemOps::barrier_ddr();
                }
                const uint32_t n_tasks = ceil_div_u32(rem_rows, kTaskRows);
                DeviceMemOps::store32(ring_rem_ptr(l, local_id, r), n_tasks);
                DeviceMemOps::barrier_ddr();
                asc_vf_call<vf_offer_block_tasks<>>(dim3(kBlockTaskSlots * kTaskRows, 1, 1),
                    worker_tasks(l, local_id) + r * kBlockTaskSlots,
                    issued_prefix, rem_rows, n_tasks, slot, gen, r, task_generation,
                    ub_at<uint32_t>(kUbRowSrcOff), ub_at<uint32_t>(kUbRowTokenOff), ub_at<uint32_t>(kUbRowSeqOff));
                pipe_fence<PIPE_V, PIPE_S>(5u);
                if (!offered_any_flag) {
                    store_ctrl(l, kCtrlAnyCopyTaskOffered, 1u);
                    offered_any_flag = true;
                }
                next_ring_slot = (r + 1u) % kAsyncCopyRingDepth;
                issued_prefix = 0u;
                return 2u;
            }
            rx_slot = slot;
            rx_valid = valid;
            rx_row = issued_prefix;
            issued_prefix = 0u;
        }
        if (!local_done) {
            if (!rx_advanced) advance_rx(l, (!fast_inline && interleave) ? kNumPullStages : kBlockM);
            rx_advanced = false;
            if (rx_row != rx_valid) return 0u;
            wait<PIPE_MTE3, PIPE_S>(PipeEvent<PIPE_MTE3, PIPE_S>{kRxDone});
            rx_valid = 0u;
            local_done = true;
        }
        local_done = false;
        ++rx_inline_blocks;
        return 1u;
    }

    __aicore__ void close_payload() {
        if (rx_valid && rx_row == rx_valid) wait<PIPE_MTE3, PIPE_S>(PipeEvent<PIPE_MTE3, PIPE_S>{kRxDone});
        payload.close();
        split32_payload.close();
    }

    __aicore__ void emit_shared_block_plan_ub(
        uint32_t s, uint32_t b, uint32_t first, uint32_t valid, uint32_t epoch
    ) {
        auto* blk_gm = reinterpret_cast<__gm__ uint32_t*>(
            block_desc_ptr(run.workspace_base + run.regions.block_desc.offset, s));
        auto* rows_gm = reinterpret_cast<__gm__ uint32_t*>(
            row_desc_ptr(run.workspace_base, run.regions, s, 0u));
        pipe_fence<PIPE_S, PIPE_V>(5u);
        asc_vf_call<vf_emit_shared_block_plan<>>(
            dim3(kDispatchSimtEmitThreads, 1, 1),
            blk_gm, rows_gm, epoch, b, run.shape.rank, first, valid);
        pipe_fence<PIPE_V, PIPE_S>(5u);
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

        uint32_t meta_cursor = 0u;  // 32B-aligned byte cursor inside kUbS2MetaOff
        auto flush_meta_ub_if_needed = [&](uint32_t need_bytes) __aicore__ {
            const uint32_t aligned_need = (need_bytes + kMteAlignBytes - 1u) & ~(kMteAlignBytes - 1u);
            if (meta_cursor + aligned_need > kUbS2MetaCap) {
                pipe_fence<PIPE_MTE3, PIPE_S>(6u);
                meta_cursor = 0u;
            }
        };

        auto pack_and_mte3_meta = [&](uint32_t e_global, uint32_t cnt, uint64_t dst_addr) __aicore__ {
            for (uint32_t base = 0u; base < cnt; base += kUbS2SrcChunk) {
                const uint32_t n = (cnt - base < kUbS2SrcChunk) ? (cnt - base) : kUbS2SrcChunk;
                const uint32_t src_bytes = n * static_cast<uint32_t>(sizeof(SrcRouteEntry));
                const uint32_t dst_bytes = n * meta_b;
                flush_meta_ub_if_needed(dst_bytes);
                copy_gm_to_ub(
                    ub_at<uint8_t>(kUbS2SrcOff),
                    reinterpret_cast<__gm__ uint8_t*>(src_route_ptr(l, e_global, base)),
                    1u, src_bytes, src_bytes, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                const uint32_t dst_ub_off = kUbS2MetaOff + meta_cursor;
                pack_route_meta_ub(kUbS2SrcOff, dst_ub_off, n, l.compact_return_id, epoch);
                auto* dst_gm = reinterpret_cast<__gm__ uint8_t*>(
                    static_cast<uintptr_t>(dst_addr + static_cast<uint64_t>(base) * meta_b));
                copy_ub_to_gm(dst_gm, ub_at<uint8_t>(dst_ub_off),
                              1u, dst_bytes, dst_bytes, kWriteThroughShare);
                meta_cursor += ub_align(dst_bytes, kMteAlignBytes);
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
                const auto* ch = channel_for_peer(peer);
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
                auto* ub_cnts = ub_at<uint64_t>(kUbS2CntOff);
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
                    const auto* ch = channel_for_peer(peer);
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
                    auto* src_ub = ub_at<uint8_t>(kUbS2CntOff + pi * cnt_stride_u64 * 8u);
                    copy_ub_to_gm(reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(dst_addr)),
                                  src_ub, 1u, cnt_bytes, cnt_bytes, kWriteThroughShare);
                }
                pipe_fence<PIPE_MTE3, PIPE_S>(6u);
            } else {
                // Huge L fallback: scalar store64 (still only ONE DSB_DDR already done above!)
                for (uint32_t pi = 0u; pi < n_mte_peers; ++pi) {
                    const uint32_t peer = owned_mte_peers[pi];
                    const auto* ch = channel_for_peer(peer);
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
                const auto* ch = channel_for_peer(peer);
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
        if (E > kMaxFastExperts || P == 0u || P > kMaxTopk) return false;

        // Fast 512-thread SIMT VF path for non-compact pure-QP fallback (0 GM atomics, ANY T!).
        if (!compact_rid && peer_table_ready && R <= kMaxRanks && L > 0u) {
            auto* ub_peers = ub_at<const UbPeerInfo>(kUbPeerTableOff);
            auto* ub_err = ub_at<uint32_t>(kUbSimtErrOff);
            auto* ub_own = ub_at<uint8_t>(kUbSimtOwnOff);
            auto* ub_cnt = ub_at<uint32_t>(kUbSimtCntOff);
            auto* topk_idx_ptr = reinterpret_cast<__gm__ uint64_t*>(static_cast<uintptr_t>(run.topk_idx));
            auto* topk_wgt_ptr = reinterpret_cast<__gm__ uint32_t*>(static_cast<uintptr_t>(run.topk_weights));
            auto* exp_ptr = region_ptr<uint32_t>(run.workspace_base, run.regions.expect_mask, 0u);
            auto* ret_ptr = region_ptr<uint32_t>(run.workspace_base, run.regions.return_map, 0u);
            auto* cnt_ptr = region_ptr<uint32_t>(run.workspace_base, run.regions.d_send_staging, l.src_expert_count_off);
            auto* routes_ptr = region_ptr<SrcRouteEntry>(
                run.workspace_base, run.regions.d_send_staging, l.src_expert_routes_off);

            pipe_fence<PIPE_S, PIPE_V>(5u);
            asc_vf_call<vf_stage1_scan_owned_routes<>>(
                dim3(kDispatchSimtMetaThreads, 1, 1),
                ub_peers, ub_err, ub_own, ub_cnt,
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
                return true;
        }

        auto* ub_idx = ub_at<const int64_t>(kUbS1IdxOff);
        auto* ub_wgt = ub_at<const uint32_t>(kUbS1WgtOff);
        auto* ub_ret = ub_at<uint32_t>(kUbS1RetOff);
        auto* ub_exp = ub_at<uint32_t>(kUbS1ExpOff);
        auto* ub_cnt = ub_at<uint32_t>(kUbS1CntOff);
        auto* ub_off = ub_at<uint32_t>(kUbS1OffOff);
        auto* ub_touched = ub_at<uint32_t>(kUbS1TouchedOff);
        auto* ub_routes = ub_at<uint32_t>(kUbS1RoutesOff);

        for (uint32_t e = 0u; e < E; ++e) ub_cnt[e] = 0u;

        uint32_t k_tok = kUbS1MaxTileTp / P;
        if (k_tok > kUbS1MaxTileTok) k_tok = kUbS1MaxTileTok;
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
                ub_at<uint8_t>(kUbS1IdxOff),
                reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(run.topk_idx + flat_base * sizeof(int64_t))),
                1u, idx_bytes, idx_bytes, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
            copy_gm_to_ub(
                ub_at<uint8_t>(kUbS1WgtOff),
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
                    ub_routes[rbase + 3u] = t;
                }
            }
            asc_sync_data_barrier(DSB_UB);
            pipe_fence<PIPE_S, PIPE_MTE3>(6u);

            // Burst-write expect_mask[t0..t0+nt) and return_map[flat_base..flat_base+ntp).
            auto* exp_gm = region_ptr<uint8_t>(
                run.workspace_base, run.regions.expect_mask, static_cast<uint64_t>(t0) * sizeof(uint32_t));
            copy_ub_to_gm(exp_gm, ub_at<uint8_t>(kUbS1ExpOff),
                          1u, nt * static_cast<uint32_t>(sizeof(uint32_t)),
                          nt * static_cast<uint32_t>(sizeof(uint32_t)), kWriteThroughShare);
            auto* ret_gm = region_ptr<uint8_t>(
                run.workspace_base, run.regions.return_map, flat_base * sizeof(uint32_t));
            copy_ub_to_gm(ret_gm, ub_at<uint8_t>(kUbS1RetOff),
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
                auto* src_ub = ub_at<uint8_t>(
                    kUbS1RoutesOff + read_cursor * static_cast<uint32_t>(sizeof(SrcRouteEntry)));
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
        constexpr uint32_t kChunk = kMetaCopyRows;
        for (uint32_t base = 0u; base < cnt; base += kChunk) {
            const uint32_t n = (cnt - base < kChunk) ? (cnt - base) : kChunk;
            const uint32_t src_bytes = n * static_cast<uint32_t>(sizeof(SrcRouteEntry));
            copy_gm_to_ub(
                ub_at<uint8_t>(kUbCopyScratchOff),
                reinterpret_cast<__gm__ uint8_t*>(src_route_ptr(l, e_global, base)),
                1u, src_bytes, src_bytes, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
            pack_route_meta_ub(kUbCopyScratchOff, kUbRowBufOff, n, l.compact_return_id, epoch);
            const uint32_t dst_bytes = n * l.meta_entry_bytes;
            const uint64_t dst_off = inbox_meta_rel_off(l, e_local, src, base);
            auto* dst_gm = region_ptr<uint8_t>(run.workspace_base, run.regions.d_recv_inbox, dst_off);
            copy_ub_to_gm(dst_gm, ub_at<uint8_t>(kUbRowBufOff),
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
        copy_gm_to_ub(ub_at<uint8_t>(kUbCopyScratchOff),
                      src_gm, 1u, bytes, bytes, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
        pipe_fence<PIPE_MTE2, PIPE_S>(6u);

        if (l.compact_return_id) {
            auto* ub32 = ub_at<const uint32_t>(kUbCopyScratchOff);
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
        auto* ub64 = ub_at<const uint64_t>(kUbCopyScratchOff);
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

    // --- Cross-rank communication (O(1) UB peer_table lookup, zero GM channel scans) ---

    __aicore__ bool owns_dispatch_peer(uint32_t peer) const {
        if (peer_table_ready && peer < run.shape.num_ranks) {
            return (ub_at<const UbPeerInfo>(kUbPeerTableOff)[peer].flags & kPeerFlagOwned) != 0u;
        }
        const auto* ch = channel_for_peer(peer);
        return ch != nullptr && ch->owner_worker_id == local_id;
    }

    __aicore__ bool peer_uses_push_payload(uint32_t peer) const {
        if (peer_table_ready && peer < run.shape.num_ranks) {
            return (ub_at<const UbPeerInfo>(kUbPeerTableOff)[peer].flags & kPeerFlagPushPayload) != 0u;
        }
        const auto* ch = channel_for_peer(peer);
        return ch != nullptr && ch->backend != static_cast<uint32_t>(CommBackend::kLocalCopy);
    }

    __aicore__ bool src_uses_push_payload(uint32_t src) const {
        return src != run.shape.rank;
    }

    __aicore__ bool send_peer_meta(
        const DispatchPrivateLayout& l, uint32_t peer, uint32_t e_local, uint32_t e_global,
        uint32_t cnt, uint32_t epoch
    ) {
        const auto* ch = channel_for_peer(peer);
        if (ch == nullptr) { io_error = 1u; return false; }

        const uint64_t rel_off = inbox_meta_rel_off(l, e_local, run.shape.rank, 0u);
        const uint64_t bytes = static_cast<uint64_t>(cnt) * l.meta_entry_bytes;
        uint64_t dst_addr = 0u;
        if (!remote_address(*ch, false, rel_off, bytes, dst_addr)) { io_error = 2u; return false; }

        if (ch->backend == static_cast<uint32_t>(CommBackend::kMte)) {
            constexpr uint32_t kChunk = kMetaCopyRows;
            for (uint32_t base = 0u; base < cnt; base += kChunk) {
                const uint32_t n = (cnt - base < kChunk) ? (cnt - base) : kChunk;
                const uint32_t src_bytes = n * static_cast<uint32_t>(sizeof(SrcRouteEntry));
                copy_gm_to_ub(
                    ub_at<uint8_t>(kUbCopyScratchOff),
                    reinterpret_cast<__gm__ uint8_t*>(src_route_ptr(l, e_global, base)),
                    1u, src_bytes, src_bytes, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                pack_route_meta_ub(kUbCopyScratchOff, kUbRowBufOff, n, l.compact_return_id, epoch);
                const uint32_t dst_bytes = n * l.meta_entry_bytes;
                auto* dst_gm = reinterpret_cast<__gm__ uint8_t*>(
                    static_cast<uintptr_t>(dst_addr + static_cast<uint64_t>(base) * l.meta_entry_bytes));
                copy_ub_to_gm(dst_gm, ub_at<uint8_t>(kUbRowBufOff),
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
        const auto* ch = channel_for_peer(peer);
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
        if (!drain_all_data_queues()) return false;
        const uint64_t src_addr =
            run.workspace_base + run.regions.d_send_staging.offset + l.barrier_slots_off +
            static_cast<uint64_t>(local_id) * kSignalStrideBytes + kCtrlSlotCountOff;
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
        const auto* ch = channel_for_peer(peer);
        if (ch == nullptr) { io_error = 1u; return false; }

        const uint32_t H = run.shape.hidden;
        const uint32_t sf_bytes = static_cast<uint32_t>(sf1_row_bytes(H));
        const uint64_t row_idx = static_cast<uint64_t>(run.shape.rank) * l.recv_payload_rows_per_src + src_row_seq;
        const uint64_t dst_x_rel = l.inbox_payload_off + row_idx * H;
        const uint64_t dst_sf_rel = l.inbox_sf_off + row_idx * sf_bytes;
        uint64_t dst_x_addr = 0u, dst_sf_addr = 0u;
        if (!remote_address(*ch, false, dst_x_rel, H, dst_x_addr) ||
            !remote_address(*ch, false, dst_sf_rel, sf_bytes, dst_sf_addr)) {
            io_error = 2u;
            return false;
        }

        const uint64_t src_x = run.input_x + static_cast<uint64_t>(token) * H;
        const uint64_t src_sf = run.input_x_sf + static_cast<uint64_t>(token) * sf_bytes;

        if (ch->backend == static_cast<uint32_t>(CommBackend::kMte)) {
            mte_copy_bytes(ub_base, src_x, dst_x_addr, H);
            mte_copy_bytes(ub_base, src_sf, dst_sf_addr, sf_bytes);
            return true;
        }

        DispatchQueue* q = select_data_queue(*ch);
        if (q == nullptr) return false;

        // QP backend: zero-copy if input_x/input_x_sf are registered; else stage via per-worker d_send_staging.
        if (registered_source(*ch, src_x, H) && registered_source(*ch, src_sf, sf_bytes)) {
            if (!q->write(*ch, src_x, dst_x_addr, H)) return false;
            while (!q->write(*ch, src_sf, dst_sf_addr, sf_bytes)) {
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
        mte_copy_bytes(ub_base, src_x, stg_row, H);
        mte_copy_bytes(ub_base, src_sf, stg_row + H, sf_bytes);
        if (!q->write(*ch, stg_row, dst_x_addr, H)) return false;
        while (!q->write(*ch, stg_row + H, dst_sf_addr, sf_bytes)) {
            if (q->error != 0u || stopped()) return false;
            q->poll();
            backoff();
        }
        return true;
    }

    __aicore__ bool send_peer_chunk_ready(
        const DispatchPrivateLayout& l, uint32_t peer, uint32_t batch_id, uint32_t epoch
    ) {
        const auto* ch = channel_for_peer(peer);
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
            static_cast<uint64_t>(local_id) * kSignalStrideBytes + kCtrlSlotEpochOff;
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
        const auto* ch = channel_for_peer(peer);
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
        mte_copy_routed_block_payload(
            payload, 0u, kBlockM, ub_base, run, l, slot, valid,
            row_src, row_token, row_payload_seq);
        pipe_fence<PIPE_MTE3, PIPE_S>(kRxDone);
    }

    __aicore__ void broadcast_peer_abort(uint32_t epoch) {
        abort_q.set_scratch(ub_base + kUbWqeAbortOff);
        const uint32_t R = run.shape.num_ranks;
        const uint32_t r = run.shape.rank;
        const uint64_t epoch_src =
            run.workspace_base + run.regions.d_send_staging.offset +
            static_cast<uint64_t>(local_id) * kSignalStrideBytes + kCtrlSlotAbortOff;
        DeviceMemOps::store32(reinterpret_cast<__gm__ uint32_t*>(static_cast<uintptr_t>(epoch_src)), epoch);
        DeviceMemOps::barrier_ddr();

        for (uint32_t peer = 0u; peer < R; ++peer) {
            if (peer == r) continue;
            const auto* ch = abort_channel_for_peer(peer);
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

    // -------------------------------------------------------------------------
    // Split32 (32-core: 16 TX [0..15] + 16 RX [16..31], 16+8+7 split-domain URMA,
    // expert-indexed inbox with 64 B stride / 8 B wire count-in-Ready)
    // -------------------------------------------------------------------------

    __aicore__ __gm__ uint32_t* phase0_done_ptr(const DispatchPrivateLayout& l, uint32_t tx_w) const {
        return region_ptr<uint32_t>(
            run.workspace_base, run.regions.d_send_staging,
            l.phase0_done_off + static_cast<uint64_t>(tx_w) * kSplit32ReadyStrideBytes);
    }

    __aicore__ uint64_t ready_val_slot_addr(const DispatchPrivateLayout& l, uint32_t tx_w, uint32_t seq) const {
        return run.workspace_base + run.regions.d_send_staging.offset + l.ready_val_src_off +
               (static_cast<uint64_t>(tx_w) * kSplit32MaxReadyValsPerWorker + seq) * sizeof(uint64_t);
    }

    template <uint32_t TopK>
    __aicore__ void split32_tx_scan_ub(
        const DispatchPrivateLayout& l, uint32_t first_chunk_li, bool zero_counters, bool defer_packed_bases
    ) {
        const auto& shape = run.shape;
        const uint32_t P = TopK ? TopK : shape.num_topk;
        const uint32_t R = shape.num_ranks;
        const uint32_t L = shape.local_experts();
        const uint32_t E = shape.num_experts;
        const uint32_t total_li = shape.num_tokens * P;
        auto* ub_exp_base = ub_at<uint32_t>(kUbS32ExpBaseOff);
        if (total_li == 0u) {
            if (zero_counters) {
                auto* ub_err = ub_at<uint32_t>(kUbS32ErrOff);
                auto* ub_cnt = ub_at<uint32_t>(kUbS32BucketCntOff);
                for (uint32_t i = 0u; i < 8u; ++i) ub_err[i] = 0u;
                for (uint32_t i = 0u; i < kSplit32MaxBuckets; ++i) ub_cnt[i] = 0u;
                if constexpr (kSplit32PackedInbox != 0u) {
                    for (uint32_t i = 0u; i < E; ++i) ub_exp_base[i] = 0u;
                }
            }
            return;
        }
        constexpr uint32_t kMaxChunkLi =
            static_cast<uint32_t>((2u * (kRouteTileBytes + kRouteWgtTileBytes)) / sizeof(uint64_t));
        auto* routes = region_ptr<SrcRouteEntry>(
            run.workspace_base, run.regions.d_send_staging, l.src_expert_routes_off);
        auto* indices = reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(run.topk_idx));
        auto* weights_gm = (run.topk_weights != 0u)
            ? reinterpret_cast<__gm__ const uint32_t*>(static_cast<uintptr_t>(run.topk_weights))
            : nullptr;
        auto* ub_idx = ub_at<const uint64_t>(kUbS32TopkBufOff);

        // First chunk (entire 48 KiB topk_idx for T<=1024, P<=6!) was already DMA'd on PIPE_MTE2.
        wait<PIPE_MTE2, PIPE_V>(PipeEvent<PIPE_MTE2, PIPE_V>{0u});
        const bool single_chunk = (first_chunk_li >= total_li);
        if (defer_packed_bases && single_chunk) {
            if (zero_counters) {
                asc_vf_call<vf_split32_tx_route_ub<TopK, true, false, false>>(
                    dim3(kSplit32ScanThreads, 1, 1),
                    ub_idx, weights_gm,
                    ub_at<const uint8_t>(kUbS32OwnMapOff), ub_at<Split32UbRouteEntry>(kUbS32RoutesOff),
                    ub_at<uint32_t>(kUbS32BucketCntOff), ub_at<uint32_t>(kUbS32ErrOff), ub_exp_base,
                    routes, 0u, first_chunk_li, P, R, L, E, l.src_slot_cap, l.recv_slot_cap);
            } else {
                asc_vf_call<vf_split32_tx_route_ub<TopK, false, false, false>>(
                    dim3(kSplit32ScanThreads, 1, 1),
                    ub_idx, weights_gm,
                    ub_at<const uint8_t>(kUbS32OwnMapOff), ub_at<Split32UbRouteEntry>(kUbS32RoutesOff),
                    ub_at<uint32_t>(kUbS32BucketCntOff), ub_at<uint32_t>(kUbS32ErrOff), ub_exp_base,
                    routes, 0u, first_chunk_li, P, R, L, E, l.src_slot_cap, l.recv_slot_cap);
            }
            return;
        }
        if (zero_counters && single_chunk) {
            asc_vf_call<vf_split32_tx_route_ub<TopK, true, true, true>>(
                dim3(kSplit32ScanThreads, 1, 1),
                ub_idx, weights_gm,
                ub_at<const uint8_t>(kUbS32OwnMapOff), ub_at<Split32UbRouteEntry>(kUbS32RoutesOff),
                ub_at<uint32_t>(kUbS32BucketCntOff), ub_at<uint32_t>(kUbS32ErrOff), ub_exp_base,
                routes, 0u, first_chunk_li, P, R, L, E, l.src_slot_cap, l.recv_slot_cap);
        } else if (zero_counters) {
            asc_vf_call<vf_split32_tx_route_ub<TopK, true, true, false>>(
                dim3(kSplit32ScanThreads, 1, 1),
                ub_idx, weights_gm,
                ub_at<const uint8_t>(kUbS32OwnMapOff), ub_at<Split32UbRouteEntry>(kUbS32RoutesOff),
                ub_at<uint32_t>(kUbS32BucketCntOff), ub_at<uint32_t>(kUbS32ErrOff), ub_exp_base,
                routes, 0u, first_chunk_li, P, R, L, E, l.src_slot_cap, l.recv_slot_cap);
        } else if (single_chunk) {
            asc_vf_call<vf_split32_tx_route_ub<TopK, false, true, true>>(
                dim3(kSplit32ScanThreads, 1, 1),
                ub_idx, weights_gm,
                ub_at<const uint8_t>(kUbS32OwnMapOff), ub_at<Split32UbRouteEntry>(kUbS32RoutesOff),
                ub_at<uint32_t>(kUbS32BucketCntOff), ub_at<uint32_t>(kUbS32ErrOff), ub_exp_base,
                routes, 0u, first_chunk_li, P, R, L, E, l.src_slot_cap, l.recv_slot_cap);
        } else {
            asc_vf_call<vf_split32_tx_route_ub<TopK, false, true, false>>(
                dim3(kSplit32ScanThreads, 1, 1),
                ub_idx, weights_gm,
                ub_at<const uint8_t>(kUbS32OwnMapOff), ub_at<Split32UbRouteEntry>(kUbS32RoutesOff),
                ub_at<uint32_t>(kUbS32BucketCntOff), ub_at<uint32_t>(kUbS32ErrOff), ub_exp_base,
                routes, 0u, first_chunk_li, P, R, L, E, l.src_slot_cap, l.recv_slot_cap);
        }

        for (uint32_t pos = first_chunk_li; pos < total_li; pos += kMaxChunkLi) {
            const uint32_t cnt = (total_li - pos < kMaxChunkLi) ? (total_li - pos) : kMaxChunkLi;
            const uint32_t bytes = cnt * static_cast<uint32_t>(sizeof(uint64_t));
            const bool is_last = (pos + cnt >= total_li);
            pipe_fence<PIPE_V, PIPE_MTE2>(5u);
            constexpr asc_load_l2_cache_mode kTopkLdMode =
                (kSplit32TopkLastVictim != 0u) ? asc_load_l2_cache_mode::NORMAL_LAST_VICTIM
                                               : asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
            copy_gm_to_ub(ub_base + kUbS32TopkBufOff, indices + uint64_t{pos} * sizeof(uint64_t),
                          1u, bytes, bytes, kTopkLdMode);
            pipe_fence<PIPE_MTE2, PIPE_V>(5u);
            if (is_last) {
                asc_vf_call<vf_split32_tx_route_ub<TopK, false, true, true>>(
                    dim3(kSplit32ScanThreads, 1, 1),
                    ub_idx, weights_gm,
                    ub_at<const uint8_t>(kUbS32OwnMapOff), ub_at<Split32UbRouteEntry>(kUbS32RoutesOff),
                    ub_at<uint32_t>(kUbS32BucketCntOff), ub_at<uint32_t>(kUbS32ErrOff), ub_exp_base,
                    routes, pos, cnt, P, R, L, E, l.src_slot_cap, l.recv_slot_cap);
            } else {
                asc_vf_call<vf_split32_tx_route_ub<TopK, false, true, false>>(
                    dim3(kSplit32ScanThreads, 1, 1),
                    ub_idx, weights_gm,
                    ub_at<const uint8_t>(kUbS32OwnMapOff), ub_at<Split32UbRouteEntry>(kUbS32RoutesOff),
                    ub_at<uint32_t>(kUbS32BucketCntOff), ub_at<uint32_t>(kUbS32ErrOff), ub_exp_base,
                    routes, pos, cnt, P, R, L, E, l.src_slot_cap, l.recv_slot_cap);
            }
        }
    }

    template <uint32_t TopK, bool CollectSelf>
    __aicore__ void split32_rx_scan_tiles(
        const DispatchPrivateLayout& l, uint32_t t0, uint32_t t1, uint32_t my_e
    ) {
        const auto& shape = run.shape;
        const uint32_t scan_begin = CollectSelf ? 0u : t0;
        const uint32_t scan_end = CollectSelf ? shape.num_tokens : t1;
        if (scan_begin >= scan_end) return;

        const uint32_t P = TopK ? TopK : shape.num_topk;
        const uint32_t max_rows =
            static_cast<uint32_t>((2u * (kRouteTileBytes + kRouteWgtTileBytes)) / (P * sizeof(uint64_t)));
        const uint32_t L = shape.local_experts();
        const uint32_t R = shape.num_ranks;
        const uint32_t sf_bytes = static_cast<uint32_t>(sf1_row_bytes(shape.hidden));
        const uint32_t sf_meta_off = split32_sf_meta_off_bytes(sf_bytes);
        const uint32_t sf_meta_stride = split32_sf_meta_stride_bytes(sf_bytes);
        const uint32_t self_meta_stride_u64 = (kSplit32WqeMode >= 2u) ? (sf_meta_stride / 8u) : 1u;
        const uint64_t flat_self0 = (static_cast<uint64_t>(my_e) * R + shape.rank) * l.recv_slot_cap;
        auto* self_meta_gm = (kSplit32WqeMode >= 2u)
            ? region_ptr<uint64_t>(run.workspace_base, run.regions.d_recv_inbox,
                                   l.inbox_sf_off + flat_self0 * sf_meta_stride + sf_meta_off)
            : region_ptr<uint64_t>(run.workspace_base, run.regions.d_recv_inbox,
                                   l.inbox_meta_off + flat_self0 * sizeof(uint64_t));
        auto* indices = reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(run.topk_idx));
        auto* weights_gm = (CollectSelf && run.topk_weights != 0u)
            ? reinterpret_cast<__gm__ const uint32_t*>(static_cast<uintptr_t>(run.topk_weights))
            : nullptr;
        auto* ub_idx = ub_at<const uint64_t>(kUbS32TopkBufOff);

        // Single-shot MTE2 DMA (48 KiB on owners, 3 KiB on helpers @ T=1024,P=6!) + pure-UB VF!
        for (uint32_t begin = scan_begin; begin < scan_end; begin += max_rows) {
            const uint32_t rows = (scan_end - begin < max_rows) ? (scan_end - begin) : max_rows;
            const uint32_t idx_bytes = rows * P * static_cast<uint32_t>(sizeof(uint64_t));
            if (begin > scan_begin) pipe_fence<PIPE_V, PIPE_MTE2>(5u);
            constexpr asc_load_l2_cache_mode kTopkLdMode =
                (kSplit32TopkLastVictim != 0u) ? asc_load_l2_cache_mode::NORMAL_LAST_VICTIM
                                               : asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
            copy_gm_to_ub(ub_base + kUbS32TopkBufOff, indices + uint64_t{begin} * P * sizeof(uint64_t),
                          1u, idx_bytes, idx_bytes, kTopkLdMode);
            pipe_fence<PIPE_MTE2, PIPE_V>(5u);
            asc_vf_call<vf_split32_rx_route_ub<TopK, CollectSelf>>(
                dim3(kDispatchSimtMetaThreads, 1, 1),
                ub_idx, weights_gm,
                ub_at<UbRouteEntry>(kUbS32RxSelfRoutesOff),
                ub_at<uint32_t>(kUbS32RxErrOff) + 6u,
                ub_at<uint32_t>(kUbS32RxErrOff),
                region_ptr<uint32_t>(run.workspace_base, run.regions.expect_mask, 0u),
                region_ptr<uint32_t>(run.workspace_base, run.regions.return_map, 0u),
                self_meta_gm, begin, rows, t0, t1, shape.num_max_tokens_per_rank,
                P, shape.num_experts, shape.rank * L, shape.rank * L + my_e, l.recv_slot_cap,
                self_meta_stride_u64);
        }
    }

    // Zero-CAS, Zero-VF private SPSC helper copy for dedicated RX helpers (h = 0..num_helpers-1):
    //   - Polls ONLY this helper's own private 64 B cacheline (ZERO cross-core contention!)
    //   - ZERO atomics / CAS on claim, ZERO vf_claim_task SIMT VF!
    //   - 256 B total MTE2 metadata load (64 B job header + 3 x 64 B 16-row slice)!
    template <bool kEnableTrace>
    __aicore__ void execute_split32_chunk_copy(
        const DispatchPrivateLayout& l, DispatchTrace<kEnableTrace>& trace,
        uint32_t job_idx, uint32_t chunk_idx
    ) {
        auto* job = region_ptr<Split32BlockJob>(
            run.workspace_base, run.regions.d_send_staging, l.split32_job_ring_off) + job_idx;

        const uint32_t begin = chunk_idx * kSplit32ChunkRows;
        auto* ub_cm = ub_at<Split32ChunkMeta>(kUbS32CopyMetaOff);
        copy_gm_to_ub(reinterpret_cast<__ubuf__ uint8_t*>(ub_cm),
                      reinterpret_cast<__gm__ uint8_t*>(job->chunks + chunk_idx),
                      1u, static_cast<uint32_t>(sizeof(Split32ChunkMeta)),
                      static_cast<uint32_t>(sizeof(Split32ChunkMeta)));
        pipe_fence<PIPE_MTE2, PIPE_S>(5u);

        const uint64_t t_help = trace.now();
        const uint32_t b = ub_cm->b;
        const uint32_t s = ub_cm->slot;
        const uint32_t g = ub_cm->gen;
        const uint32_t valid = ub_cm->valid;
        const uint32_t owner_id = ub_cm->owner_id;
        const uint32_t e_local = ub_cm->e_local;
        const uint32_t n_chunks = ub_cm->n_chunks;
        const uint32_t rem = (valid > begin) ? (valid - begin) : 0u;
        const uint32_t rows = (rem < kSplit32ChunkRows) ? rem : kSplit32ChunkRows;
        if (rows > 0u) {
            mte_copy_routed_block_payload<kSplit32CopyRows, kUbS32CopyBufOff, kSplit32CopyStageBytes>(
                split32_payload, 0u, rows, ub_base, run, l,
                s, rows, ub_cm->row_src, ub_cm->row_token, ub_cm->row_seq, nullptr, begin,
                /*flat_inbox_seq=*/true, split32_x1_store_mode(e_local));
            pipe_fence<PIPE_MTE3, PIPE_S>(5u);
        }
        DeviceMemOps::barrier_ddr();
#if DG_SPLIT32_NO_HOT_ATOMICS
        if constexpr (kSplit32RxMode == 2u) {
            const uint64_t done_tag =
                (static_cast<uint64_t>(run.epoch) << 32u) | (static_cast<uint64_t>(b) + 1u);
            if (chunk_idx + 1u < n_chunks) {
                DeviceMemOps::store64(&job->chunk_done[chunk_idx].tag, done_tag);
            } else {
                for (uint32_t k = 0u; k < chunk_idx; ++k) {
                    uint32_t sw = 0u;
                    while (DeviceMemOps::load64(&job->chunk_done[k].tag) != done_tag) {
                        if ((++sw & 255u) == 0u && stopped()) return;
                    }
                }
                publish_x_ready(s, g);
                DeviceMemOps::store32(&job->rem_chunks, 0u);
                if constexpr (kEnableTrace) {
                    const uint64_t t_xr = trace.now();
                    trace.record(TraceEvent::kRecvXReadyPub, t_xr, t_xr, b, s, 1u, kTraceSideRecv);
                }
            }
        } else
#endif
        {
            (void)n_chunks;
            const uint32_t prev = asc_atomic_add(&job->rem_chunks, ~0u);
            if (prev == 1u) {
                publish_x_ready(s, g);
                atomic_add_ctrl(l, kCtrlCopyBlocksPending, ~0u);
                if constexpr (kEnableTrace) {
                    const uint64_t t_xr = trace.now();
                    trace.record(TraceEvent::kRecvXReadyPub, t_xr, t_xr, b, s, 1u, kTraceSideRecv);
                }
            }
        }
        if constexpr (kEnableTrace) {
            trace.record(TraceEvent::kRecvHelpCopy, t_help, trace.now(), b, owner_id, rows, kTraceSideRecv);
        }
    }

    template <bool kEnableTrace>
    __aicore__ bool poll_global_work_split32(
        const DispatchPrivateLayout& l, DispatchTrace<kEnableTrace>& trace
    ) {
        const uint32_t prod = load_ctrl(l, kCtrlWorkProd);
        uint32_t claim = load_ctrl(l, kCtrlWorkClaim);
        if (claim >= prod) return false;
        while (claim < prod) {
            const uint32_t obs = asc_atomic_cas(ctrl_ptr(l, kCtrlWorkClaim), claim, claim + 1u);
            if (obs == claim) {
                auto* ring = region_ptr<Split32TicketSlot>(
                    run.workspace_base, run.regions.d_send_staging, l.split32_ticket_ring_off);
                auto* ts = ring + (claim & (kSplit32GlobalWorkRingCap - 1u));
                const uint64_t want_stamp =
                    (static_cast<uint64_t>(run.epoch) << 32u) | static_cast<uint64_t>(claim);
                uint32_t sw = 0u;
                while (DeviceMemOps::load64(&ts->stamp) != want_stamp) {
                    if ((++sw & 15u) == 0u && stopped()) return false;
                    backoff();
                }
                DeviceMemOps::barrier_ddr();
                const uint64_t pay = DeviceMemOps::load64(&ts->payload);
                execute_split32_chunk_copy(l, trace, static_cast<uint32_t>(pay >> 8u),
                                           static_cast<uint32_t>(pay & 0xffu));
                return true;
            }
            claim = obs;
        }
        return false;
    }

    template <bool kEnableTrace>
    __aicore__ bool poll_helper_ring_split32(
        const DispatchPrivateLayout& l, DispatchTrace<kEnableTrace>& trace, uint32_t helper_id, uint32_t& my_seq
    ) {
        if constexpr (kSplit32RxMode == 1u) {
            return poll_global_work_split32(l, trace);
        }
        auto* helper_rings = region_ptr<Split32TicketSlot>(
            run.workspace_base, run.regions.d_send_staging, l.split32_ticket_ring_off);
        auto* ts = helper_rings +
                   static_cast<uint64_t>(helper_id) * kSplit32HelperRingDepth +
                   (my_seq & (kSplit32HelperRingDepth - 1u));
        const uint64_t want_stamp = (static_cast<uint64_t>(run.epoch) << 32u) | static_cast<uint64_t>(my_seq);
        if (DeviceMemOps::load64(&ts->stamp) != want_stamp) return false;
        DeviceMemOps::barrier_ddr();
        const uint64_t pay = DeviceMemOps::load64(&ts->payload);
        ++my_seq;
        if (pay == kSplit32DummyTicketPayload) return true;
        execute_split32_chunk_copy(l, trace, static_cast<uint32_t>(pay >> 8u),
                                   static_cast<uint32_t>(pay & 0xffu));
        return true;
    }

    template <bool kEnableTrace>
    __aicore__ bool split32_pool_barrier_5(
        const DispatchPrivateLayout& l, DispatchTrace<kEnableTrace>& trace,
        bool is_dedicated_helper = false, uint32_t helper_id = 0u, uint32_t init_seq = 0u
    ) {
        if (local_id != 0u) {
            uint32_t init_wait = 0u;
            while (barrier_tag_epoch(load_barrier_tag(l, 0u)) != run.epoch) {
                if ((++init_wait & 15u) == 0u && stopped()) return false;
                backoff();
            }
        }
        DeviceMemOps::barrier_ddr();
        atomic_add_ctrl(l, kCtrlBarrier5DoneCount, 1u);
        uint32_t my_seq = init_seq;
        uint64_t wait_begin = 0ull;
        uint32_t wait_iters = 1u;
        const bool is_rx_helper = is_dedicated_helper && (local_id >= kSplit32TxWorkers);
        for (;;) {
            if ((is_dedicated_helper || kSplit32RxMode == 1u) &&
                poll_helper_ring_split32(l, trace, helper_id, my_seq)) {
                ++wait_iters;
                continue;
            }
            if ((!is_rx_helper || wait_iters == 1u || (wait_iters & 15u) == 0u) &&
                load_ctrl(l, kCtrlBarrier5DoneCount) >= pool_size) {
                DeviceMemOps::barrier_ddr();
                if constexpr (kEnableTrace) {
                    if (wait_begin != 0ull) {
                        trace.end(TraceEvent::kPoolBarrierWait, wait_begin, 5u, pool_size,
                                  wait_iters - 1u, kTraceSideLifecycle);
                    }
                }
                return !local_abort_active();
            }
            if constexpr (kEnableTrace) {
                if (wait_begin == 0ull) wait_begin = trace.now();
            }
            if ((wait_iters & 255u) == 0u && stopped()) {
                return false;
            }
            ++wait_iters;
            if (is_rx_helper) {
                DeviceMemOps::backoff(64u);
            } else {
                backoff();
            }
        }
    }

    template <bool kEnableTrace>
    __aicore__ bool run_split32_tx(
        const DispatchPrivateLayout& l,
        DispatchTrace<kEnableTrace>& trace,
        ErrorCode& err_code,
        ObjectKind& err_kind,
        uint32_t& err_obj_id,
        uint32_t& err_expected,
        uint32_t& err_observed,
        bool tx_dma_preissued = false,
        bool tx_scan_preissued = false,
        uint64_t preissued_t_scan = 0ull
    ) {
#if !DG_DISPATCH_HAS_TILEXR_UDMA
        (void)l; (void)trace; (void)tx_dma_preissued; (void)tx_scan_preissued; (void)preissued_t_scan;
        err_code = ErrorCode::kTransportFailure;
        err_kind = ObjectKind::kCommQueue;
        err_obj_id = local_id;
        err_expected = 1u;
        err_observed = 0u;
        return false;
#else
        const uint32_t R = run.shape.num_ranks;
        const uint32_t r = run.shape.rank;
        const uint32_t L = run.shape.local_experts();
        const uint32_t H = run.shape.hidden;
        const uint32_t P = run.shape.num_topk;
        const uint32_t sf_bytes = static_cast<uint32_t>(sf1_row_bytes(H));
        const SendOrderMode mode = send_order_mode(run);
        const uint32_t cap_per_exp = l.src_slot_cap;

        // Pipeline Stage 0+1 across all 3 engines simultaneously at t=0:
        //   - PIPE_MTE2: 3.6 KiB host-precomputed static route table + single-shot 48 KiB topk_idx
        //   - PIPE_S:    ctrl_scalars reset + O(1) compact SQ bind (zero pointer chasing!)
        //   - PIPE_V:    SINGLE 1024-thread pure-UB route scan (skips init_map VF when static table hits!)
        const uint64_t t_scan = tx_dma_preissued ? preissued_t_scan : trace.now();
        constexpr uint32_t kMaxChunkLi =
            static_cast<uint32_t>((2u * (kRouteTileBytes + kRouteWgtTileBytes)) / sizeof(uint64_t));
        const uint32_t total_li = run.shape.num_tokens * P;
        const uint32_t first_chunk_li = (total_li < kMaxChunkLi) ? total_li : kMaxChunkLi;
        if (!tx_dma_preissued) {
            auto* gm_static = region_ptr<uint8_t>(
                run.workspace_base, run.regions.d_send_staging,
                l.static_route_table_off + static_cast<uint64_t>(local_id) * sizeof(Split32TxStaticTable));
            copy_gm_to_ub(ub_base + kUbS32StaticTableOff, gm_static, 1u,
                          static_cast<uint32_t>(sizeof(Split32TxStaticTable)),
                          static_cast<uint32_t>(sizeof(Split32TxStaticTable)));
            notify<PIPE_MTE2, PIPE_S>(PipeEvent<PIPE_MTE2, PIPE_S>{1u});

            if (first_chunk_li > 0u) {
                constexpr asc_load_l2_cache_mode kTopkLdMode =
                    (kSplit32TopkLastVictim != 0u) ? asc_load_l2_cache_mode::NORMAL_LAST_VICTIM
                                                   : asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
                copy_gm_to_ub(ub_base + kUbS32TopkBufOff,
                              reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(run.topk_idx)),
                              1u, first_chunk_li * static_cast<uint32_t>(sizeof(uint64_t)),
                              first_chunk_li * static_cast<uint32_t>(sizeof(uint64_t)), kTopkLdMode);
                notify<PIPE_MTE2, PIPE_V>(PipeEvent<PIPE_MTE2, PIPE_V>{0u});
            }
        }

        clear_worker_error(l, local_id);
        if (local_id == 0u) {
            const uint32_t early_shared =
                ((run.flags & kFlagSwigluEmitEarlyShared) != 0u &&
                 run.pool_map.pool_size[static_cast<uint32_t>(PoolId::kS)] > 0u)
                    ? compute_early_shared_blocks(
                          run.shape.num_shared_experts, run.shape.num_tokens, run.shape.num_block_slots)
                    : 0u;
            for (uint32_t c = 0u; c < kNumCtrlScalars; ++c) {
                store_ctrl(l, static_cast<CtrlScalarId>(c), 0u);
            }
            if (early_shared > 0u) {
                store_ctrl(l, kCtrlNextBlockB, early_shared);
            }
            DeviceMemOps::barrier_ddr();
            store_barrier_tag(l, 0u, pack_barrier_tag(run.epoch, 1u));
        }

        // Wait ONLY for the tiny 3.6 KiB static_table MTE2, then IMMEDIATELY enqueue
        // 1024-thread vf_split32_tx_route_ub onto PIPE_V BEFORE data_qs[s].bind()!
        if (!tx_dma_preissued) {
            wait<PIPE_MTE2, PIPE_S>(PipeEvent<PIPE_MTE2, PIPE_S>{1u});
        }
        auto* ub_st = ub_at<const Split32TxStaticTable>(kUbS32StaticTableOff);
        const bool static_ok = tx_scan_preissued ||
                               (ub_st->magic == kSplit32StaticTableMagic &&
                                ub_st->mode == static_cast<uint32_t>(mode) &&
                                ub_st->num_ranks == R && ub_st->local_experts == L &&
                                ub_st->self_rank == r && ub_st->worker_id == local_id);
        const bool all_peer_cache_ok = static_ok && (ub_st->peer_cache_valid >= 2u);
        const bool e0_peer_cache_ok = static_ok && (ub_st->peer_cache_valid >= 1u);
        const bool defer_packed_bases =
            (kSplit32PackedInbox != 0u) && (kSplit32WqeMode <= 1u) &&
            (total_li > 0u) && (total_li <= kMaxChunkLi) && (L > 1u);
        if (!tx_scan_preissued) {
            if (!static_ok) {
                asc_vf_call<vf_split32_tx_init_map<>>(
                    dim3(kDispatchSimtMetaThreads, 1, 1),
                    ub_at<uint8_t>(kUbS32OwnMapOff), ub_at<uint32_t>(kUbS32BucketCntOff),
                    ub_at<Split32BucketInfo>(kUbS32BucketInfoOff), ub_at<uint32_t>(kUbS32GroupSpanOff),
                    ub_at<uint32_t>(kUbS32ErrOff), ub_at<uint32_t>(kUbS32ExpBaseOff),
                    static_cast<uint32_t>(mode), R, L, r, local_id);
            }
            switch (P) {
                case 6u: split32_tx_scan_ub<6u>(l, first_chunk_li, static_ok, defer_packed_bases); break;
                case 8u: split32_tx_scan_ub<8u>(l, first_chunk_li, static_ok, defer_packed_bases); break;
                case 32u: split32_tx_scan_ub<32u>(l, first_chunk_li, static_ok, defer_packed_bases); break;
                default: split32_tx_scan_ub<0u>(l, first_chunk_li, static_ok, defer_packed_bases); break;
            }
        }

        // O(1) direct bind of this TX worker's 1..2 compact SQs on PIPE_S — 100% overlapped
        // behind PIPE_MTE2 (48 KiB topk_idx) and PIPE_V (vf_split32_tx_route_ub)!
        auto* channels = reinterpret_cast<const CommChannelDesc*>(static_cast<uintptr_t>(run.comm_channels_ptr));
        const uint32_t sq_count = (local_id + 1u < kSplit32TxWorkers) ? 2u : 1u;
        uint64_t remote_active_off[kSplit32MaxSqsPerTx] = {0u, 0u};
        for (uint32_t s = 0u; s < sq_count; ++s) {
            const auto& ch = channels[local_id * kSplit32MaxSqsPerTx + s];
            if (!data_qs[s].bind(ch, true) || !data_qs[s].has_fast_cache) {
                err_code = ErrorCode::kTransportFailure;
                err_kind = ObjectKind::kCommQueue;
                err_obj_id = local_id * kSplit32MaxSqsPerTx + s;
                err_expected = 0u;
                err_observed = data_qs[s].error ? data_qs[s].error : 4u;
                return false;
            }
            remote_active_off[s] = ch.remote_active_offset;
        }
        num_data_qs = sq_count;

        auto* ub_cache_base = ub_at<DispatchTileXRPeerCacheEntry>(kUbS32PeerCacheOff);
        auto issue_load_full_peer_cache = [&]() __aicore__ {
            for (uint32_t s = 0u; s < sq_count; ++s) {
                if (local_id >= 8u && s == 1u) {
                    const uint32_t fm_peer = (r & ~7u) | (((r & 7u) + 1u + (local_id - 8u)) & 7u);
                    copy_gm_to_ub(
                        reinterpret_cast<__ubuf__ uint8_t*>(ub_cache_base + s * R + fm_peer),
                        reinterpret_cast<__gm__ uint8_t*>(
                            static_cast<uintptr_t>(data_qs[s].peer_cache_gm +
                                                   static_cast<uint64_t>(fm_peer) * sizeof(DispatchTileXRPeerCacheEntry))),
                        1u, static_cast<uint32_t>(sizeof(DispatchTileXRPeerCacheEntry)),
                        static_cast<uint32_t>(sizeof(DispatchTileXRPeerCacheEntry)));
                } else {
                    data_qs[s].load_peer_cache_to_ub(ub_cache_base + s * R, R);
                }
            }
        };
        // Only load full 4 KiB/SQ peer_cache before Wave 0 if e0 peers were NOT embedded in static table;
        // otherwise Wave 0 uses ub_st->peer_cache[sq] (already in UB!) and full peer_cache loads
        // asynchronously right after Wave 0 rings its Doorbells (100% hidden behind e0 wire flight!).
        if (!e0_peer_cache_ok) {
            issue_load_full_peer_cache();
        }

        pipe_fence<PIPE_V, PIPE_S>(5u);
        if (!e0_peer_cache_ok) {
            pipe_fence<PIPE_MTE2, PIPE_V>(5u);
        }
        if constexpr (kEnableTrace) {
            trace.end(TraceEvent::kFusedRouteMetaCount, t_scan, run.shape.num_tokens, P, local_id, kTraceSideMeta);
        }
        auto* ub_err = ub_at<uint32_t>(kUbS32ErrOff);
        if (ub_err[0] != 0u) {
            err_code = static_cast<ErrorCode>(ub_err[1]);
            err_kind = ObjectKind::kNone;
            err_obj_id = ub_err[2];
            err_expected = ub_err[3];
            err_observed = ub_err[4];
            return false;
        }

        // Submit helper: pack experts [e_begin, e_end) on (phase, sq_slot) into <= 128-BB Doorbells
        // with per-expert Data+SF+Meta-First / Ready-Tail (64 B stride, 8 B wire count-in-Ready).
        auto* ub_cnt = ub_at<const uint32_t>(kUbS32BucketCntOff);
        auto* ub_info = ub_at<const Split32BucketInfo>(kUbS32BucketInfoOff);
        auto* ub_span = ub_at<const uint32_t>(kUbS32GroupSpanOff);
        auto* ub_ranges = ub_at<Split32WqeRange>(kUbS32RangesOff);
        auto* ub_exp_base = ub_at<const uint32_t>(kUbS32ExpBaseOff);
        auto* src_routes = region_ptr<SrcRouteEntry>(
            run.workspace_base, run.regions.d_send_staging, l.src_expert_routes_off);
        const uint64_t meta_src_base = run.workspace_base + run.regions.d_send_staging.offset + l.batch_meta_src_off;
        const uint64_t sf_src_base = run.workspace_base + run.regions.d_send_staging.offset + l.batch_sf_src_off;
        const uint32_t sf_meta_stride = split32_sf_meta_stride_bytes(sf_bytes);
        const uint32_t sfm_ub_cap = kUbMtePushStageBytes / sf_meta_stride;

        uint32_t wqe_buf_idx = 0u;
        uint32_t ready_seq = 0u;

        auto wait_sq_room = [&](DispatchQueue& q, uint32_t need_bb, uint32_t need_cq) __aicore__ -> bool {
            uint32_t iters = 0u;
            while (q.free_sq_bbs() < need_bb || q.free_cq_slots() < need_cq) {
                q.poll();
                if (q.error != 0u) {
                    err_code = ErrorCode::kTransportFailure;
                    err_kind = ObjectKind::kCommQueue;
                    err_obj_id = local_id;
                    err_expected = 0u;
                    err_observed = q.error;
                    return false;
                }
                if ((++iters & 15u) == 0u && stopped()) return false;
                backoff();
            }
            return true;
        };

        auto ensure_all_sqs_signaled = [&]() __aicore__ -> bool {
            for (uint32_t s = 0u; s < sq_count; ++s) {
                if (data_qs[s].has_unsignaled()) {
                    if (!wait_sq_room(data_qs[s], 2u, 1u)) return false;
                    const uint32_t bidx = wqe_buf_idx;
                    wqe_buf_idx = (bidx + 1u) % kNumFastWqeBufs;
                    data_qs[s].flush_cqe_nop(ub_at<uint8_t>(kUbFastWqeScratchOff + bidx * kFastWqeBufBytes), bidx);
                }
            }
            return true;
        };

        struct Split32DeferredReady {
            uint64_t ready_dst_rel;
            uint64_t ready_val;
            uint32_t peer;
            uint32_t e_local;
            uint32_t bucket;
            uint32_t cache_idx;
        };
        constexpr uint32_t kMaxDeferredReady =
            (kSplit32DeferE0Ready >= 2u) ? 24u : ((kSplit32DeferE0Ready != 0u) ? kSplit32MaxPeersPerSq : 1u);
        Split32DeferredReady deferred_ready[(kSplit32DeferE0Ready != 0u) ? kSplit32MaxSqsPerTx : 1u][kMaxDeferredReady];
        uint32_t deferred_cnt[kSplit32MaxSqsPerTx] = {0u, 0u};
        bool deferred_has_data[kSplit32MaxSqsPerTx] = {false, false};

        auto submit_sq_experts = [&](uint32_t sq_slot, uint32_t ph, uint32_t e_begin, uint32_t e_end,
                                     bool emit_final_cqe, bool defer_wave = false) __aicore__ -> bool {
            if (sq_slot >= sq_count) return true;
            DispatchQueue& q = data_qs[sq_slot];
            const bool use_static_cache =
                all_peer_cache_ok || (e0_peer_cache_ok && ph == 0u && e_begin == 0u && e_end == 1u);
            auto* ub_cache = use_static_cache
                ? reinterpret_cast<__ubuf__ const DispatchTileXRPeerCacheEntry*>(ub_st->peer_cache[sq_slot])
                : (ub_cache_base + sq_slot * R);
            const uint64_t act_off = remote_active_off[sq_slot];
            const bool defer_this_wave = (kSplit32DeferE0Ready != 0u) && defer_wave;

            uint32_t cur_e = e_begin;
            uint32_t cur_b = (cur_e < e_end)
                ? ub_span[((ph * kSplit32MaxSqsPerTx + sq_slot) * L + cur_e) * 2u + 0u]
                : 0u;
            uint32_t cur_row = 0u;

            while (cur_e < e_end ||
                   ((kSplit32DeferE0Ready != 0u) && !defer_this_wave && deferred_cnt[sq_slot] > 0u)) {
                if (cur_e < e_end) {
                    const uint32_t e_b_end =
                        ub_span[((ph * kSplit32MaxSqsPerTx + sq_slot) * L + cur_e) * 2u + 1u];
                    if (cur_b >= e_b_end) {
                        ++cur_e;
                        if (cur_e < e_end) {
                            cur_b = ub_span[((ph * kSplit32MaxSqsPerTx + sq_slot) * L + cur_e) * 2u + 0u];
                            cur_row = 0u;
                        }
                        continue;
                    }
                }

                // Ensure immutable ready_val slots never alias live WQEs on any SQ of this TX worker.
                if (ready_seq + kFastWqeMaxRanges > kSplit32MaxReadyValsPerWorker) {
                    if (!ensure_all_sqs_signaled()) return false;
                    while (!all_send_queues_drained()) {
                        if (transport_error() != 0u) {
                            err_code = ErrorCode::kTransportFailure;
                            err_kind = ObjectKind::kCommQueue;
                            err_obj_id = local_id;
                            err_expected = 0u;
                            err_observed = transport_error();
                            return false;
                        }
                        if (stopped()) return false;
                        backoff();
                    }
                    ready_seq = 0u;
                }

                const uint32_t d_cnt = (kSplit32DeferE0Ready != 0u && !defer_this_wave)
                    ? deferred_cnt[sq_slot] : 0u;
                if (!wait_sq_room(q, kBatchMinBbs + 2u + d_cnt, 1u)) return false;
                const uint32_t free_bb = q.free_sq_bbs();
                const uint32_t max_bb = (free_bb < kFastWqeMaxBatchBbs) ? free_bb : kFastWqeMaxBatchBbs;
                const uint32_t eff_max_ranges = kFastWqeMaxRanges - d_cnt;
                const uint32_t eff_max_bb = (max_bb > d_cnt) ? (max_bb - d_cnt) : 0u;
                // Safety valve: if SQ occupancy is already >50%, do not emit unsignaled data-only Doorbells.
                const bool defer_db_base = defer_this_wave && (free_bb > (q.sq_depth() >> 1u) + kFastWqeMaxBatchBbs);

                uint32_t nr = 0u;
                uint32_t jobs = 0u;
                uint32_t dm_bbs = 0u;
                uint32_t total_rows_db = 0u;
                uint32_t ready_count_cur = 0u;

                // Pack ALL Data+SF+Meta WQEs of this Doorbell contiguously first, then emit ALL
                // Ready-Tail WQEs at the Doorbell tail with a SINGLE SO(0x02) on Ready[0].
                while (cur_e < e_end && nr < eff_max_ranges) {
                    const uint32_t b_end = ub_span[((ph * kSplit32MaxSqsPerTx + sq_slot) * L + cur_e) * 2u + 1u];
                    if (cur_b >= b_end) {
                        ++cur_e;
                        if (cur_e < e_end) {
                            cur_b = ub_span[((ph * kSplit32MaxSqsPerTx + sq_slot) * L + cur_e) * 2u + 0u];
                            cur_row = 0u;
                        }
                        continue;
                    }

                    const uint32_t exp_nr_begin = nr;
                    const uint32_t exp_def_begin = deferred_cnt[sq_slot];
                    while (cur_b < b_end && nr < eff_max_ranges) {
                        const uint32_t cnt = ub_cnt[cur_b];
                        const uint32_t rem = (cnt > cur_row) ? (cnt - cur_row) : 0u;
                        const bool defer_bucket =
                            defer_db_base && (deferred_cnt[sq_slot] < kMaxDeferredReady);
                        const uint32_t used_bb = dm_bbs + ready_count_cur;
                        const uint32_t room_bb = (eff_max_bb > used_bb) ? (eff_max_bb - used_bb) : 0u;
                        if (rem == 0u) {
                            const auto& bi = ub_info[cur_b];
                            const uint32_t base_row = (kSplit32PackedInbox != 0u && bi.e_local > 0u)
                                ? ub_exp_base[bi.peer * L + bi.e_local] : 0u;
                            const uint64_t r_dst = act_off + l.inbox_chunk_ready_off +
                                                   (static_cast<uint64_t>(bi.e_local) * R + r) *
                                                   kSplit32ReadyStrideBytes;
                            const uint32_t cidx = use_static_cache
                                ? static_cast<uint32_t>(bi.cache_idx) : bi.peer;
                            if (defer_bucket) {
                                deferred_ready[sq_slot][deferred_cnt[sq_slot]++] = Split32DeferredReady{
                                    r_dst, pack_expert_ready_64(run.epoch, 0u, true, base_row),
                                    bi.peer, bi.e_local, cur_b, cidx};
                                ++cur_b;
                                cur_row = 0u;
                                continue;
                            }
                            if (room_bb < 1u) break;
                            auto* rg = ub_ranges + (nr++);
                            rg->x_dst_rel = 0u;
                            rg->sf_dst_rel = 0u;
                            rg->meta_dst_rel = 0u;
                            rg->ready_dst_rel = r_dst;
                            rg->ready_src_addr = ready_val_slot_addr(l, local_id, ready_seq++);
                            rg->ready_val = pack_expert_ready_64(run.epoch, 0u, true, base_row);
                            rg->peer = bi.peer;
                            rg->e_local = bi.e_local;
                            rg->bucket = cur_b;
                            rg->row_begin = 0u;
                            rg->rows = 0u;
                            rg->bb_begin = dm_bbs;
                            rg->ready_bb = 0u;  // patched at Doorbell tail
                            rg->job_begin = jobs;
                            jobs += 1u;
                            rg->job_end = jobs;
                            rg->ready_flags = 0u;
                            rg->cache_idx = cidx;
                            ++ready_count_cur;
                            ++cur_b;
                            cur_row = 0u;
                        } else {
                            // WQE_MODE=0: ZC 4-SGE X + ZC 4-SGE SF + Meta (1 BB) [+ Ready (1 BB)]
                            // WQE_MODE=1: 2-token/4-SGE interleaved [X0,SF0,X1,SF1] (2 BBs/2 rows) + Meta (1 BB) [+ Ready (1 BB)]
                            // WQE_MODE=2: 2-token/2-SGE X (1 BB/row) + MTE-packed single 1-BB [SF+Meta] [+ Ready (1 BB)]
                            // WQE_MODE=3: 1-token/1-SGE X (1 BB/row) + MTE-packed single 1-BB [SF+Meta] [+ Ready (1 BB)]
                            const uint32_t fixed_bb = defer_bucket ? 1u : 2u;  // (Meta or SF+Meta) [+ Ready]
                            const uint32_t min_data_bb = (kSplit32WqeMode >= 2u) ? 1u : 2u;
                            if (room_bb < fixed_bb + min_data_bb) break;
                            const uint32_t avail_data_bbs = room_bb - fixed_bb;
                            uint32_t max_rows = 0u;
                            if constexpr (kSplit32WqeMode == 1u) {
                                max_rows = (avail_data_bbs / 2u) * 2u;
                            } else if constexpr (kSplit32WqeMode >= 2u) {
                                const uint32_t ub_rem = (sfm_ub_cap > total_rows_db) ? (sfm_ub_cap - total_rows_db) : 0u;
                                max_rows = (avail_data_bbs < ub_rem) ? avail_data_bbs : ub_rem;
                            } else {
                                const uint32_t pair_bb = 2u * kFastWqeDataBbs;
                                max_rows = (avail_data_bbs / pair_bb) * kFastWqeRowsPerJob +
                                           (((avail_data_bbs % pair_bb) >= 2u) ? 1u : 0u);
                            }
                            if constexpr (kSplit32HotFirstRows > 0u) {
                                if (cur_row == 0u && !defer_bucket &&
                                    cnt > 2u * kSplit32HotFirstRows && max_rows > kSplit32HotFirstRows) {
                                    max_rows = kSplit32HotFirstRows;
                                }
                            }
                            const uint32_t n = (rem < max_rows) ? rem : max_rows;
                            if (n == 0u) break;
                            const bool is_final = (cur_row + n == cnt);
                            uint32_t data_jobs = 0u;
                            uint32_t dm_bb = 0u;
                            uint32_t range_data_jobs = 0u;
                            if constexpr (kSplit32WqeMode == 1u) {
                                data_jobs = (n + 1u) >> 1u;
                                dm_bb = data_jobs * 2u + 1u;  // 2-BB interleaved X+SF + Meta
                                range_data_jobs = data_jobs;
                            } else if constexpr (kSplit32WqeMode >= 2u) {
                                data_jobs = (kSplit32WqeMode == 2u) ? ((n + 1u) >> 1u) : n;
                                dm_bb = n + 1u;  // n BBs of X (1 BB/row for both 2-SGE & 1-SGE) + 1 BB [SF+Meta]
                                range_data_jobs = data_jobs;
                            } else {
                                data_jobs = (n + kFastWqeRowsPerJob - 1u) / kFastWqeRowsPerJob;
                                dm_bb = 2u * fast_wqe_data_bbs(n) + 1u;  // ZC-X + ZC-SF + Meta
                                range_data_jobs = 2u * data_jobs;
                            }
                            const auto& bi = ub_info[cur_b];
                            const uint32_t base_row = (kSplit32PackedInbox != 0u && bi.e_local > 0u)
                                ? ub_exp_base[bi.peer * L + bi.e_local] : 0u;
                            const uint64_t flat_row0 = (kSplit32PackedInbox != 0u)
                                ? (static_cast<uint64_t>(r) * l.recv_slot_cap + base_row + cur_row)
                                : ((static_cast<uint64_t>(bi.e_local) * R + r) * l.recv_slot_cap + cur_row);
                            const uint64_t r_dst = act_off + l.inbox_chunk_ready_off +
                                                   (static_cast<uint64_t>(bi.e_local) * R + r) *
                                                   kSplit32ReadyStrideBytes;
                            const uint32_t cidx = use_static_cache
                                ? static_cast<uint32_t>(bi.cache_idx) : bi.peer;

                            auto* rg = ub_ranges + (nr++);
                            if constexpr (kSplit32WqeMode == 1u) {
                                rg->x_dst_rel = act_off + l.inbox_payload_off + flat_row0 * (H + sf_bytes);
                                rg->sf_dst_rel = 0u;
                                rg->meta_dst_rel = act_off + l.inbox_meta_off + flat_row0 * sizeof(uint64_t);
                            } else if constexpr (kSplit32WqeMode >= 2u) {
                                rg->x_dst_rel = act_off + l.inbox_payload_off + flat_row0 * H;
                                rg->sf_dst_rel = act_off + l.inbox_sf_off + flat_row0 * sf_meta_stride;
                                rg->meta_dst_rel = 0u;
                            } else {
                                rg->x_dst_rel = act_off + l.inbox_payload_off + flat_row0 * H;
                                rg->sf_dst_rel = act_off + l.inbox_sf_off + flat_row0 * sf_bytes;
                                rg->meta_dst_rel = act_off + l.inbox_meta_off + flat_row0 * sizeof(uint64_t);
                            }
                            rg->ready_dst_rel = r_dst;
                            rg->peer = bi.peer;
                            rg->e_local = bi.e_local;
                            rg->bucket = cur_b;
                            rg->row_begin = cur_row;
                            rg->rows = n;
                            rg->bb_begin = dm_bbs;
                            rg->job_begin = jobs;
                            rg->ready_flags = 0u;
                            rg->cache_idx = cidx;
                            rg->sfm_ub_row0 = total_rows_db;
                            if (defer_bucket) {
                                rg->ready_src_addr = 0u;
                                rg->ready_val = 0u;
                                rg->ready_bb = kNone;
                                jobs += range_data_jobs + 1u;  // Data [+SF] + Meta only (0 Ready)
                                if (is_final) {
                                    deferred_ready[sq_slot][deferred_cnt[sq_slot]++] = Split32DeferredReady{
                                        r_dst, pack_expert_ready_64(run.epoch, cur_row + n, true, base_row),
                                        bi.peer, bi.e_local, cur_b, cidx};
                                }
                            } else {
                                rg->ready_src_addr = ready_val_slot_addr(l, local_id, ready_seq++);
                                rg->ready_val = pack_expert_ready_64(run.epoch, cur_row + n, is_final, base_row);
                                rg->ready_bb = 0u;  // patched at Doorbell tail
                                jobs += range_data_jobs + 2u;  // Data [+SF] + Meta + Ready
                                ++ready_count_cur;
                            }
                            rg->job_end = jobs;
                            dm_bbs += dm_bb;
                            total_rows_db += n;
                            cur_row += n;
                            if (is_final) {
                                ++cur_b;
                                cur_row = 0u;
                            } else {
                                break;  // Split hot bucket -> flush this Doorbell
                            }
                        }
                    }

                    if (nr == exp_nr_begin && deferred_cnt[sq_slot] == exp_def_begin) break;  // Doorbell full
                    if (cur_b < b_end) break;  // Room exhausted mid-expert -> flush Doorbell
                }

                // Advance past any trailing empty expert spans so we know accurately if this is the final Doorbell.
                while (cur_e < e_end &&
                       cur_b >= ub_span[((ph * kSplit32MaxSqsPerTx + sq_slot) * L + cur_e) * 2u + 1u]) {
                    ++cur_e;
                    if (cur_e < e_end) {
                        cur_b = ub_span[((ph * kSplit32MaxSqsPerTx + sq_slot) * L + cur_e) * 2u + 0u];
                        cur_row = 0u;
                    }
                }

                if (nr == 0u && d_cnt == 0u) {
                    if (defer_this_wave && cur_e < e_end) continue;
                    break;
                }

                const uint32_t nr_cur = nr;
                if constexpr (kSplit32DeferE0Ready != 0u) {
                    if (d_cnt > 0u) {
                        // Append deferred e0 Readys FIRST at Doorbell tail (ready_bb = dm_bbs + 0..d_cnt-1)
                        // so SO(0x02) lands on e0_Ready[0] and covers both e0 + e1 Data+SF+Meta!
                        for (uint32_t d = 0u; d < d_cnt; ++d) {
                            const auto& dr = deferred_ready[sq_slot][d];
                            auto* rg = ub_ranges + (nr++);
                            rg->x_dst_rel = 0u;
                            rg->sf_dst_rel = 0u;
                            rg->meta_dst_rel = 0u;
                            rg->ready_dst_rel = dr.ready_dst_rel;
                            rg->ready_src_addr = ready_val_slot_addr(l, local_id, ready_seq++);
                            rg->ready_val = dr.ready_val;
                            rg->peer = dr.peer;
                            rg->e_local = dr.e_local;
                            rg->bucket = dr.bucket;
                            rg->row_begin = 0u;
                            rg->rows = 0u;
                            rg->bb_begin = dm_bbs;
                            rg->ready_bb = dm_bbs + d;
                            rg->job_begin = jobs;
                            jobs += 1u;
                            rg->job_end = jobs;
                            rg->ready_flags = DispatchQueue::kRelaxOrderFlags;  // 0x01 (RO)
                            rg->cache_idx = dr.cache_idx;
                        }
                    }
                }

                constexpr uint32_t kReadyBaseFlag =
                    (kSplit32OrderMode == 4u) ? DispatchQueue::kStrongOrderFlags :
                    (kSplit32OrderMode == 5u) ? (DispatchQueue::kStrongOrderFlags | 0x04u) :
                    (kSplit32OrderMode <= 1u) ? DispatchQueue::kRelaxOrderFlags : 0u;
                constexpr uint32_t kReadyLeadFlag =
                    (kSplit32OrderMode == 4u) ? DispatchQueue::kStrongOrderFlags :
                    (kSplit32OrderMode == 5u) ? (DispatchQueue::kStrongOrderFlags | 0x04u) :
                    (kSplit32OrderMode == 1u) ? DispatchQueue::kStrongOrderFlags
                                              : DispatchQueue::kOrderedFlags;  // 0x0E (SO|COMP|FENCE)
                uint32_t ready_bb_cursor = dm_bbs + d_cnt;
                uint32_t first_ready_idx = (d_cnt > 0u) ? nr_cur : kNone;
                uint32_t last_ready_idx = (d_cnt > 0u) ? (nr_cur + d_cnt - 1u) : kNone;
                if constexpr (kSplit32DeferE0Ready != 0u) {
                    for (uint32_t d = 0u; d < d_cnt; ++d) {
                        ub_ranges[nr_cur + d].ready_flags = kReadyBaseFlag;
                    }
                }
                for (uint32_t k = 0u; k < nr_cur; ++k) {
                    if (ub_ranges[k].ready_bb == kNone) continue;
                    ub_ranges[k].ready_bb = ready_bb_cursor++;
                    ub_ranges[k].ready_flags = kReadyBaseFlag;
                    if (first_ready_idx == kNone) first_ready_idx = k;
                    last_ready_idx = k;
                }

                const uint32_t total_readys = ready_bb_cursor - dm_bbs;
                const uint32_t bb_cur = dm_bbs + total_readys;
                const uint32_t rem_sq_bbs = (free_bb > bb_cur) ? (free_bb - bb_cur) : 0u;
                const bool need_so = (total_rows_db > 0u) || ((d_cnt > 0u) && deferred_has_data[sq_slot]);
                // Mode 2 keeps CQE on every Ready Doorbell (e3b3d85); modes 0/1/3 emit CQE only at drain
                // boundaries or SQ >50% high-water. Data-only deferred Doorbells emit 0 Ready / 0 SO / 0 CQE.
                const bool emit_cqe = (total_readys > 0u) &&
                                      ((kSplit32OrderMode == 2u) ||
                                       (emit_final_cqe && (cur_e >= e_end)) ||
                                       (rem_sq_bbs <= (q.sq_depth() >> 1u)));
                if (total_readys > 0u) {
                    if (need_so) {
                        ub_ranges[first_ready_idx].ready_flags = kReadyLeadFlag;
                        if constexpr (kSplit32OrderMode == 2u) {
                            ub_ranges[last_ready_idx].ready_flags = DispatchQueue::kOrderedCompletionFlags;
                        }
                    }
                    if (emit_cqe) {
                        ub_ranges[last_ready_idx].ready_flags |= DispatchQueue::kCompletionFlags;
                    }
                }
                if constexpr (kSplit32DeferE0Ready != 0u) {
                    if (d_cnt > 0u) {
                        deferred_cnt[sq_slot] = 0u;
                        deferred_has_data[sq_slot] = false;
                    }
                    if (defer_this_wave && total_rows_db > 0u) {
                        deferred_has_data[sq_slot] = true;
                    }
                }

                const uint32_t buf_idx = wqe_buf_idx;
                wqe_buf_idx = (buf_idx + 1u) % kNumFastWqeBufs;
                const uint32_t scratch_off = kUbFastWqeScratchOff + buf_idx * kFastWqeBufBytes;
                const uint64_t t_db = trace.now();
                auto* ub_sfm = (kSplit32WqeMode >= 2u)
                    ? (ub_base + kUbPullXOff + buf_idx * kUbMtePushStageBytes)
                    : nullptr;
                asc_sync_data_barrier(DSB_UB);
                if constexpr (kSplit32WqeMode >= 2u) {
                    if (total_rows_db > 0u) {
                        // Fast PIPE_MTE2 DMA gather of SF rows into UB [SF | Meta | pad] slots
                        // (replaces slow uncached SIMT asc_ldcg/asc_stcg SF copy!).
                        auto* ub_rt = ub_at<const Split32UbRouteEntry>(kUbS32RoutesOff);
                        for (uint32_t k = 0u; k < nr_cur; ++k) {
                            const auto& rg = ub_ranges[k];
                            if (rg.rows == 0u) continue;
                            const uint64_t exp_global = static_cast<uint64_t>(rg.peer) * L + rg.e_local;
                            for (uint32_t j = 0u; j < rg.rows; ++j) {
                                const uint32_t slot = rg.row_begin + j;
                                uint32_t tok = 0u;
                                if (slot < kSplit32UbRouteCap) {
                                    tok = ub_rt[static_cast<uint32_t>(rg.bucket) * kSplit32UbRouteCap + slot].token;
                                } else {
                                    tok = DeviceMemOps::load32(&src_routes[exp_global * cap_per_exp + slot].reserved);
                                }
                                copy_gm_to_ub(
                                    ub_sfm + static_cast<uint64_t>(rg.sfm_ub_row0 + j) * sf_meta_stride,
                                    reinterpret_cast<__gm__ uint8_t*>(
                                        static_cast<uintptr_t>(run.input_x_sf + static_cast<uint64_t>(tok) * sf_bytes)),
                                    1u, sf_bytes, sf_bytes, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                            }
                        }
                        pipe_fence<PIPE_MTE2, PIPE_V>(5u);
                    }
                }
                pipe_fence<PIPE_S, PIPE_V>(5u);
                asc_vf_call<vf_build_split32_wqes<>>(
                    dim3(kDispatchSimtWqeThreads, 1, 1),
                    ub_ranges, ub_cache, ub_at<const Split32UbRouteEntry>(kUbS32RoutesOff),
                    ub_at<uint64_t>(scratch_off), src_routes,
                    (run.topk_weights != 0u)
                        ? reinterpret_cast<__gm__ const uint32_t*>(static_cast<uintptr_t>(run.topk_weights))
                        : nullptr,
                    cap_per_exp, L, H, sf_bytes,
                    run.input_x, run.input_x_sf, meta_src_base,
                    jobs, q.head, q.sq_depth(), q.local_token_hi,
                    sf_src_base, ub_sfm);
                pipe_fence<PIPE_V, PIPE_MTE3>(DispatchQueue::kEvFastWqeBase + buf_idx);
                if constexpr (kSplit32WqeMode >= 2u) {
                    if (total_rows_db > 0u) {
                        // Single contiguous MTE3 burst per range commits packed [SF+Meta] to GM on the
                        // SAME FIFO PIPE_MTE3 queue right ahead of flush_fast_wqe_bbs() + DSB_DDR!
                        for (uint32_t k = 0u; k < nr_cur; ++k) {
                            const auto& rg = ub_ranges[k];
                            if (rg.rows == 0u) continue;
                            const uint64_t flat_row0 =
                                (static_cast<uint64_t>(rg.peer) * L + rg.e_local) * cap_per_exp + rg.row_begin;
                            const uint32_t sfm_bytes = rg.rows * sf_meta_stride;
                            asc_copy_ub2gm_align(
                                reinterpret_cast<__gm__ uint8_t*>(
                                    static_cast<uintptr_t>(sf_src_base + flat_row0 * sf_meta_stride)),
                                ub_sfm + static_cast<uint64_t>(rg.sfm_ub_row0) * sf_meta_stride,
                                1u, sfm_bytes, kWriteThroughShare, sfm_bytes, sfm_bytes);
                        }
                    }
                }
                q.flush_fast_wqe_bbs(ub_at<uint8_t>(scratch_off), buf_idx, bb_cur, emit_cqe ? 1u : 0u);
                q.commit_fast_wqes(buf_idx);
                if constexpr (kEnableTrace) {
                    const uint64_t issued = trace.now();
                    trace.record(TraceEvent::kSendDoorbell, t_db, issued, sq_slot, ph,
                                 total_rows_db * l.row_payload_stride, kTraceSideSend);
                }
            }
            return true;
        };

        // Phase 0 send order:
        //   - On FM+6p workers (8..14): sq_slot=1 (FullMesh) first, then sq_slot=0 (6-port CLOS)
        //   - On 6p+2p workers (0..7):  sq_slot=0 (6-port CLOS), sq_slot=1 (2-port CLOS)
        //   - Doorbell cadence: local 0 alone -> local 1 alone -> local 2..L-1 merged (per-expert Ready)
        const uint32_t sq_first = (local_id >= 8u && sq_count > 1u) ? 1u : 0u;
        const uint32_t sq_second = 1u - sq_first;
        uint32_t next_e[kSplit32MaxSqsPerTx] = {0u, 0u};

        auto sq_has_data = [&](uint32_t sq, uint32_t eb, uint32_t ee) __aicore__ -> bool {
            for (uint32_t e = eb; e < ee; ++e) {
                const uint32_t b0 = ub_span[(sq * L + e) * 2u + 0u];
                const uint32_t b1 = ub_span[(sq * L + e) * 2u + 1u];
                for (uint32_t b = b0; b < b1; ++b) {
                    if (ub_cnt[b] > 0u) return true;
                }
            }
            return false;
        };

        auto sq_has_phase1 = [&](uint32_t sq) __aicore__ -> bool {
            if (mode == SendOrderMode::kFlat) return false;
            if (local_id >= 8u && sq == 1u) return false;  // FullMesh has Phase 0 only
            return ub_span[((1u * kSplit32MaxSqsPerTx + sq) * L + (L - 1u)) * 2u + 1u] >
                   ub_span[((1u * kSplit32MaxSqsPerTx + sq) * L + 0u) * 2u + 0u];
        };

        auto run_phase0_wave = [&](uint32_t ee, bool force_flush, bool defer_wave = false) __aicore__ -> bool {
            const bool swap_e0 = (kSplit32E0ClosFirst != 0u) && (ee == 1u) && (local_id >= 8u) && (sq_count > 1u);
            const uint32_t order[2] = {swap_e0 ? sq_second : sq_first, swap_e0 ? sq_first : sq_second};
            for (uint32_t k = 0u; k < sq_count; ++k) {
                const uint32_t sq = order[k];
                const uint32_t eb = next_e[sq];
                if (eb >= ee && (defer_wave || deferred_cnt[sq] == 0u)) continue;
                if (!force_flush && eb > 0u && deferred_cnt[sq] == 0u && !sq_has_data(sq, eb, ee)) continue;
                const bool need_p0_cqe =
                    !defer_wave && (ee >= L) && (is_rank_cq_sync_enabled(run) || !sq_has_phase1(sq));
                if (!submit_sq_experts(sq, 0u, eb, ee, need_p0_cqe, defer_wave)) return false;
                if (eb < ee) next_e[sq] = ee;
            }
            return true;
        };

        // Separate e0 -> e1 -> e2..L-1 Doorbells so e0 hits the wire at ~7.5 us while AIV
        // pipelines e1 WQE construction behind e0's wire flight!
        // With DG_SPLIT32_DEFER_E0_READY >= 1, e0 sends pure data (0 Ready / 0 SO) and e1 appends
        // e0_Ready + e1_Ready behind a SINGLE SO(0x02) on e0_Ready[0].
        if (!run_phase0_wave(1u, L == 1u, (kSplit32DeferE0Ready >= 1u) && (L > 1u))) return false;
        const bool load_rest_peer_cache = (!all_peer_cache_ok && e0_peer_cache_ok);
        if (load_rest_peer_cache) {
            // Overlaps full 4 KiB/SQ peer_cache MTE2 DMA 100% behind e0 wire flight + packed-base VF!
            issue_load_full_peer_cache();
        }
        if constexpr (kSplit32PackedInbox != 0u) {
            if (defer_packed_bases) {
                // Compute sparse 0xfe base_row offsets for e1..eL-1 right after e0 Doorbells ignite
                // the wire (100% hidden behind e0's ~22 us wire flight, using UB-resident topk_idx!).
                pipe_fence<PIPE_S, PIPE_V>(5u);
                asc_vf_call<vf_split32_tx_count_packed_bases<>>(
                    dim3(kSplit32ScanThreads, 1, 1),
                    ub_at<const uint64_t>(kUbS32TopkBufOff),
                    ub_at<const uint8_t>(kUbS32OwnMapOff),
                    ub_at<const uint32_t>(kUbS32BucketCntOff),
                    ub_at<uint32_t>(kUbS32ExpBaseOff),
                    ub_at<uint32_t>(kUbS32ErrOff),
                    total_li, R, L, run.shape.num_experts, l.recv_slot_cap);
                pipe_fence<PIPE_V, PIPE_S>(5u);
                if (ub_err[0] != 0u) {
                    err_code = static_cast<ErrorCode>(ub_err[1]);
                    err_kind = ObjectKind::kNone;
                    err_obj_id = ub_err[2];
                    err_expected = ub_err[3];
                    err_observed = ub_err[4];
                    return false;
                }
            }
        }
        if (load_rest_peer_cache) {
            pipe_fence<PIPE_MTE2, PIPE_V>(5u);
        }
        if (L > 1u && !run_phase0_wave(2u, L == 2u, false)) return false;
        if constexpr (kSplit32DeferE0Ready >= 2u) {
            if (L > 3u && !run_phase0_wave(L - 1u, false, true)) return false;
        }
        if (!run_phase0_wave(L, true, false)) return false;

        // Phase 0 -> Phase 1 transition (rank_cq enabled by default; disable via kFlagDisableRankCqSync).
        if (mode != SendOrderMode::kFlat) {
            if (is_rank_cq_sync_enabled(run)) {
                if (!ensure_all_sqs_signaled()) return false;
                uint32_t iters = 0u;
                for (;;) {
                    bool drained = true;
                    for (uint32_t s = 0u; s < sq_count; ++s) {
                        data_qs[s].poll();
                        if (data_qs[s].error != 0u) {
                            err_code = ErrorCode::kTransportFailure;
                            err_kind = ObjectKind::kCommQueue;
                            err_obj_id = local_id;
                            err_expected = 0u;
                            err_observed = data_qs[s].error;
                            return false;
                        }
                        if (!data_qs[s].drained()) drained = false;
                    }
                    if (drained) break;
                    if ((++iters & 15u) == 0u && stopped()) return false;
                    backoff();
                }
                release_signal_after_pipe_s(phase0_done_ptr(l, local_id), run.epoch);
                uint32_t wait_iters = 0u;
                auto* out_ready = ub_at<uint32_t>(kUbStopResOff);
                for (;;) {
                    asc_vf_call<vf_split32_check_phase0_done<>>(
                        dim3(kSimtWarpSize, 1, 1), phase0_done_ptr(l, 0u), run.epoch, out_ready);
                    pipe_fence<PIPE_V, PIPE_S>(5u);
                    if (out_ready[0] != 0u) break;
                    if ((++wait_iters & 15u) == 0u && stopped()) return false;
                    backoff();
                }
                DeviceMemOps::barrier_ddr();
            }

            // Phase 1: send remaining CLOS peers (e0..L-1 merged 1 Doorbell per SQ, final CQE on last Doorbell).
            if (!submit_sq_experts(0u, 1u, 0u, L, true)) return false;
            if (sq_count > 1u && local_id < 8u && !submit_sq_experts(1u, 1u, 0u, L, true)) return false;
        }

        // Guarantee every SQ with in-flight WQEs has a final CQE before draining.
        if (!ensure_all_sqs_signaled()) return false;

        // Stage 4: Drain all SQs cleanly while actively helping RX copy mid-phase & Phase-1 burst chunks
        // (workers 8..15 map to first TX helper slots since they finish Doorbells earliest!).
        const uint32_t num_rx_helpers = (L < kSplit32RxWorkers) ? (kSplit32RxWorkers - L) : 0u;
        const uint32_t tx_helper_id = num_rx_helpers + ((local_id + 8u) & 15u);
        uint32_t tx_my_seq = 0u;
        {
            uint32_t drain_iters = 1u;
            while (!all_send_queues_drained()) {
                if (poll_helper_ring_split32(l, trace, tx_helper_id, tx_my_seq)) {
                    ++drain_iters;
                    continue;
                }
                if ((drain_iters & 255u) == 0u && stopped()) return false;
                if (transport_error() != 0u) {
                    err_code = ErrorCode::kTransportFailure;
                    err_kind = ObjectKind::kCommQueue;
                    err_obj_id = local_id;
                    err_expected = 0u;
                    err_observed = transport_error();
                    return false;
                }
                ++drain_iters;
                backoff();
            }
        }

        if (!split32_pool_barrier_5(l, trace, /*is_dedicated_helper=*/true, tx_helper_id, tx_my_seq)) return false;

        if (local_id == 0u) {
            const uint64_t t_end = trace.now();
            const uint32_t total_blocks = load_ctrl(l, kCtrlNextBlockB);
            publish_nblocks_and_d_end(total_blocks, run.epoch);
            if constexpr (kEnableTrace) {
                trace.end(TraceEvent::kDEndPublish, t_end, total_blocks, run.epoch, 0u, kTraceSideLifecycle);
            }
        }
        close_payload();
        return true;
#endif
    }

    template <bool kEnableTrace>
    __aicore__ bool run_split32_rx(
        const DispatchPrivateLayout& l,
        DispatchTrace<kEnableTrace>& trace,
        ErrorCode& err_code,
        ObjectKind& err_kind,
        uint32_t& err_obj_id,
        uint32_t& err_expected,
        uint32_t& err_observed
    ) {
        const uint32_t R = run.shape.num_ranks;
        const uint32_t r = run.shape.rank;
        const uint32_t T = run.shape.num_tokens;
        const uint32_t P = run.shape.num_topk;
        const uint32_t L = run.shape.local_experts();
        const uint32_t B = run.shape.num_block_slots;
        const uint32_t rx_id = local_id - kSplit32TxWorkers;  // [0..15]
        const bool is_owner = (rx_id < L);
        const uint32_t my_e = is_owner ? rx_id : 0u;

        clear_worker_error(l, local_id);
        auto* ub_err = ub_at<uint32_t>(kUbS32RxErrOff);
        auto* state = ub_at<SourceProgress>(kUbS32RxStateOff);
        auto* ub_final = ub_at<uint32_t>(kUbS32RxFinalOff);
        pipe_fence<PIPE_S, PIPE_V>(5u);
        asc_vf_call<vf_split32_rx_init<>>(
            dim3(kSimtWarpSize, 1, 1),
            state, ub_final, ub_err,
            worker_tasks(l, local_id),
            reinterpret_cast<__gm__ uint8_t*>(ring_rem_ptr(l, local_id, 0u)),
            R, is_owner ? 1u : 0u);
        if (is_owner) {
            next_ring_slot = 0u;
            offered_any_flag = false;
            pipe_fence<PIPE_V, PIPE_S>(5u);
            DeviceMemOps::barrier_ddr();
            store_barrier_tag(l, local_id, pack_barrier_tag(run.epoch, 1u));
        }

        // Decoupled Stage 1 on RX cores:
        //   - All 16 RX cores write disjoint expect_mask/return_map slices [t0, t1).
        //   - Owner cores (rx_id < L) simultaneously collect self routes for my_e into UB.
        const uint32_t t0 = static_cast<uint32_t>(static_cast<uint64_t>(T) * rx_id / kSplit32RxWorkers);
        const uint32_t t1 = static_cast<uint32_t>(static_cast<uint64_t>(T) * (rx_id + 1u) / kSplit32RxWorkers);
        if (is_owner) {
            // Yield t=0..2 us L2 read bandwidth to the 16 TX cores so TX finishes 48 KiB topk_idx
            // MTE2 and rings Wave-0 Doorbell sooner (RX Owners don't receive packets until ~22 us!).
            DeviceMemOps::backoff(3072u);
            switch (P) {
                case 6u: split32_rx_scan_tiles<6u, true>(l, t0, t1, my_e); break;
                case 8u: split32_rx_scan_tiles<8u, true>(l, t0, t1, my_e); break;
                case 32u: split32_rx_scan_tiles<32u, true>(l, t0, t1, my_e); break;
                default: split32_rx_scan_tiles<0u, true>(l, t0, t1, my_e); break;
            }
        } else {
            switch (P) {
                case 6u: split32_rx_scan_tiles<6u, false>(l, t0, t1, 0u); break;
                case 8u: split32_rx_scan_tiles<8u, false>(l, t0, t1, 0u); break;
                case 32u: split32_rx_scan_tiles<32u, false>(l, t0, t1, 0u); break;
                default: split32_rx_scan_tiles<0u, false>(l, t0, t1, 0u); break;
            }
        }
        pipe_fence<PIPE_V, PIPE_S>(5u);
        if (ub_err[0] != 0u) {
            err_code = static_cast<ErrorCode>(ub_err[1]);
            err_kind = ObjectKind::kNone;
            err_obj_id = ub_err[2];
            err_expected = ub_err[3];
            err_observed = ub_err[4];
            return false;
        }
        DeviceMemOps::barrier_ddr();

        // Wait once for worker 0's ctrl_scalars reset (already done at t < 0.1 us), then atomically
        // register Stage-1 completion; the 16th RX worker immediately publishes RouteReady!
        uint32_t ctrl_wait = 0u;
        while (barrier_tag_epoch(load_barrier_tag(l, 0u)) != run.epoch) {
            if ((++ctrl_wait & 15u) == 0u && stopped()) return false;
            backoff();
        }
        DeviceMemOps::barrier_ddr();
        if (atomic_add_ctrl(l, kCtrlRouteDoneCount, 1u) + 1u == kSplit32RxWorkers) {
            const uint64_t t_rr = trace.now();
            publish_route_ready(run.epoch);
            if constexpr (kEnableTrace) {
                trace.end(TraceEvent::kRouteReadyPublish, t_rr, run.epoch, 0u, 0u, kTraceSideMeta);
            }
        }

        const uint32_t owners = L < kMaxParallelOwners ? L : kMaxParallelOwners;
        // Start dedicated RX helpers on disjoint slots 0..6 of Owner 0 (e0) so Block 0's 7
        // offloaded 16-row chunks are claimed in 1 warp pass with ZERO CAS conflict!
        task_cursor = is_owner
            ? ((rx_id * kTaskSlots) % (owners * kTaskSlots))
            : ((rx_id - L) % (kBlockTaskSlots - 1u));

        if (!is_owner) {
            // Dedicated Copy Helper (10 cores at L=6): zero-CAS SPSC ring poll inside barrier 5!
            if (!split32_pool_barrier_5(l, trace, /*is_dedicated_helper=*/true, rx_id - L)) return false;
            close_payload();
            return true;
        }

        // RX Owner (rx_id < L): populate self rank's entry in UB SourceProgress (0 GM reads!).
        const uint32_t self_cnt = ub_err[6];
        const uint32_t self_base = (kSplit32PackedInbox != 0u) ? ub_err[7] : 0u;
        if constexpr (kSplit32PackedInbox != 0u) {
            if (self_base + self_cnt > l.recv_slot_cap) {
                err_code = ErrorCode::kInsufficientCapacity;
                err_kind = ObjectKind::kNone;
                err_obj_id = my_e;
                err_expected = l.recv_slot_cap;
                err_observed = self_base + self_cnt;
                return false;
            }
        }
        auto* self_sp = state + r;
        self_sp->base = self_base;
        self_sp->count = self_cnt;
        self_sp->arrived = self_cnt;
        self_sp->used = 0u;
        ub_final[r] = 1u;
        asc_sync_data_barrier(DSB_UB);
        if (run.expert_recv_stats != 0u) store_expert_recv_stat(r, my_e, self_cnt);

        // Pre-pack small self-rank sets (<= 32 rows) during the idle window before remote Block 0
        // arrives; for hot/skewed self_cnt > 32, skip 2-hop prepack so Producer emits local blocks
        // immediately and all RX helpers copy 1-hop directly from input_x/input_x_sf -> x1/sf1!
        const uint32_t H = run.shape.hidden;
        const uint32_t sf_bytes = static_cast<uint32_t>(sf1_row_bytes(H));
        const uint32_t self_cap = kUbMtePushStageBytes / (H + sf_bytes);
        const bool self_prepacked =
            (self_cnt <= 32u && self_cnt <= kSplit32RxSelfUbCap && self_cap > 0u &&
             H <= kUbPullXStageBytes && sf_bytes <= kUbPullSfStageBytes &&
             (sf_bytes % kMteAlignBytes == 0u));
        if (self_prepacked && self_cnt > 0u) {
            const uint32_t k_rows = (self_cap < kPullMaxCoalesceRows) ? self_cap : kPullMaxCoalesceRows;
            const uint64_t flat_self0 = (kSplit32PackedInbox != 0u)
                ? (static_cast<uint64_t>(r) * l.recv_slot_cap + self_base)
                : ((static_cast<uint64_t>(my_e) * R + r) * l.recv_slot_cap);
            auto* self_routes = ub_at<const UbRouteEntry>(kUbS32RxSelfRoutesOff);
            if constexpr (kSplit32WqeMode == 1u) {
                const uint32_t row_stride = H + sf_bytes;
                const uint64_t dst_inter_base =
                    run.workspace_base + run.regions.d_recv_inbox.offset + l.inbox_payload_off +
                    flat_self0 * row_stride;
                for (uint32_t j = 0u; j < self_cnt; j += k_rows) {
                    const uint32_t pack_len = (self_cnt - j < k_rows) ? (self_cnt - j) : k_rows;
                    const uint32_t in_st = payload.acquire();
                    auto* ub_st = ub_base + kUbPullXOff + in_st * kUbMtePushStageBytes;
                    for (uint32_t off = 0u; off < pack_len; ++off) {
                        const uint32_t tok = self_routes[j + off].token;
                        auto* row_ub = ub_st + static_cast<uint64_t>(off) * row_stride;
                        copy_gm_to_ub(row_ub,
                                      reinterpret_cast<__gm__ uint8_t*>(
                                          static_cast<uintptr_t>(run.input_x + static_cast<uint64_t>(tok) * H)),
                                      1u, H, H, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                        copy_gm_to_ub(row_ub + H,
                                      reinterpret_cast<__gm__ uint8_t*>(
                                          static_cast<uintptr_t>(run.input_x_sf + static_cast<uint64_t>(tok) * sf_bytes)),
                                      1u, sf_bytes, sf_bytes, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                    }
                    payload.handoff(in_st);
                    const uint32_t bytes = pack_len * row_stride;
                    copy_ub_to_gm(reinterpret_cast<__gm__ uint8_t*>(
                                      static_cast<uintptr_t>(dst_inter_base + static_cast<uint64_t>(j) * row_stride)),
                                  ub_st, 1u, bytes, bytes, kWriteThroughShare);
                    payload.release(in_st);
                }
            } else {
                const uint32_t sf_meta_stride = split32_sf_meta_stride_bytes(sf_bytes);
                const uint64_t dst_x_base =
                    run.workspace_base + run.regions.d_recv_inbox.offset + l.inbox_payload_off + flat_self0 * H;
                const uint64_t dst_sf_base =
                    run.workspace_base + run.regions.d_recv_inbox.offset + l.inbox_sf_off +
                    flat_self0 * ((kSplit32WqeMode >= 2u) ? sf_meta_stride : sf_bytes);
                for (uint32_t j = 0u; j < self_cnt; j += k_rows) {
                    const uint32_t pack_len = (self_cnt - j < k_rows) ? (self_cnt - j) : k_rows;
                    const uint32_t in_st = payload.acquire();
                    auto* ub_x = ub_base + kUbPullXOff + in_st * kUbMtePushStageBytes;
                    auto* ub_sf = ub_x + k_rows * H;
                    for (uint32_t off = 0u; off < pack_len; ++off) {
                        const uint32_t tok = self_routes[j + off].token;
                        copy_gm_to_ub(ub_x + static_cast<uint64_t>(off) * H,
                                      reinterpret_cast<__gm__ uint8_t*>(
                                          static_cast<uintptr_t>(run.input_x + static_cast<uint64_t>(tok) * H)),
                                      1u, H, H, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                        copy_gm_to_ub(ub_sf + static_cast<uint64_t>(off) * sf_bytes,
                                      reinterpret_cast<__gm__ uint8_t*>(
                                          static_cast<uintptr_t>(run.input_x_sf + static_cast<uint64_t>(tok) * sf_bytes)),
                                      1u, sf_bytes, sf_bytes, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                    }
                    payload.handoff(in_st);
                    const uint32_t x_bytes = pack_len * H;
                    const uint32_t s_bytes = pack_len * sf_bytes;
                    copy_ub_to_gm(reinterpret_cast<__gm__ uint8_t*>(
                                      static_cast<uintptr_t>(dst_x_base + static_cast<uint64_t>(j) * H)),
                                  ub_x, 1u, x_bytes, x_bytes, kWriteThroughShare);
                    if constexpr (kSplit32WqeMode >= 2u) {
                        asc_copy_ub2gm_align(
                            reinterpret_cast<__gm__ uint8_t*>(
                                static_cast<uintptr_t>(dst_sf_base + static_cast<uint64_t>(j) * sf_meta_stride)),
                            ub_sf, pack_len, sf_bytes, kWriteThroughShare, sf_meta_stride, sf_bytes);
                    } else {
                        copy_ub_to_gm(reinterpret_cast<__gm__ uint8_t*>(
                                          static_cast<uintptr_t>(dst_sf_base + static_cast<uint64_t>(j) * sf_bytes)),
                                      ub_sf, 1u, s_bytes, s_bytes, kWriteThroughShare);
                    }
                    payload.release(in_st);
                }
            }
            pipe_fence<PIPE_MTE3, PIPE_S>(kRxDone);
            DeviceMemOps::barrier_ddr();
        }

        auto* ready_gm = region_ptr<uint64_t>(run.workspace_base, run.regions.d_recv_inbox, l.inbox_chunk_ready_off);
        const uint32_t rx_sf_meta_off = split32_sf_meta_off_bytes(sf_bytes);
        const uint32_t rx_sf_meta_stride = split32_sf_meta_stride_bytes(sf_bytes);
        const uint32_t rx_meta_stride_u64 = (kSplit32WqeMode >= 2u) ? (rx_sf_meta_stride / 8u) : 1u;
        auto* inbox_meta_gm = (kSplit32WqeMode >= 2u)
            ? region_ptr<uint64_t>(run.workspace_base, run.regions.d_recv_inbox, l.inbox_sf_off + rx_sf_meta_off)
            : region_ptr<uint64_t>(run.workspace_base, run.regions.d_recv_inbox, l.inbox_meta_off);
        auto* stats_gm = reinterpret_cast<__gm__ uint32_t*>(static_cast<uintptr_t>(run.expert_recv_stats));
        auto* segs = ub_at<ArrivalSegment>(kUbS32RxSegOff);
        auto* res = ub_at<ArrivalResult>(kUbS32RxResOff);

        uint32_t first = 0u;
        uint32_t known_total = kNone;
        uint32_t tick = 1u;

        while (known_total == kNone || first < known_total) {
            if ((tick++ & 255u) == 0u && stopped()) return false;

            const uint64_t t_probe = trace.now();
            pipe_fence<PIPE_S, PIPE_V>(5u);
            asc_vf_call<vf_split32_probe_arrivals<>>(
                dim3(kSimtWarpSize, 1, 1),
                state, ub_final, segs, res, ready_gm, stats_gm,
                R, L, r, run.epoch, my_e, first, known_total, l.recv_slot_cap);
            pipe_fence<PIPE_V, PIPE_S>(5u);

            if (res->overflow != 0u) {
                err_code = ErrorCode::kInsufficientCapacity;
                err_kind = ObjectKind::kNone;
                err_obj_id = my_e;
                err_expected = l.recv_slot_cap;
                err_observed = res->overflow;
                return false;
            }
            if (known_total == kNone && res->total != kNone) {
                known_total = res->total;
                const uint32_t nblks = ceil_div_u32(known_total, kBlockM);
                publish_expert_block_count(my_e, nblks, run.epoch);
                if (run.cumulative_local_expert_recv_stats != 0u) {
                    add_cumulative_recv_stat(my_e, static_cast<int32_t>(known_total));
                }
                if constexpr (kEnableTrace) {
                    trace.end(TraceEvent::kRecvExpertPlanPub, t_probe, my_e, nblks, known_total, kTraceSideRecv);
                }
                if (first == known_total) break;
            }

            const uint32_t valid = res->valid;
            const uint32_t nseg = res->segments;
            if (valid == 0u) {
                if constexpr (kSplit32RxMode == 1u && kSplit32ChunkRows <= 32u) {
                    const uint32_t qp = load_ctrl(l, kCtrlWorkProd);
                    const uint32_t qc = load_ctrl(l, kCtrlWorkClaim);
                    if (qp >= qc + 4u && poll_global_work_split32(l, trace)) continue;
                }
                backoff();
                continue;
            }

            // Emit BlockDesc + RowDesc -> PlanReady, fused with zero-CAS SPSC or global work-stealing!
            const uint32_t early_shared =
                ((run.flags & kFlagSwigluEmitEarlyShared) != 0u &&
                 run.pool_map.pool_size[static_cast<uint32_t>(PoolId::kS)] > 0u)
                    ? compute_early_shared_blocks(
                          run.shape.num_shared_experts, run.shape.num_tokens, run.shape.num_block_slots)
                    : 0u;
            const uint32_t b = atomic_add_ctrl(l, kCtrlNextBlockB, 1u);
            const uint32_t routed_b = b - early_shared;
            const uint32_t s = block_slot(b, B);
            const uint32_t g = block_gen(b, B);
            uint32_t free_wait = 0u;
            while (!acquire_block_free(s, g - 1u)) {
                if constexpr (kSplit32RxMode == 1u) {
                    if (poll_global_work_split32(l, trace)) continue;
                }
                if ((++free_wait & 15u) == 0u && stopped()) return false;
                backoff();
            }

            const uint32_t num_rx_helpers = (L < kSplit32RxWorkers) ? (kSplit32RxWorkers - L) : 0u;
            const uint32_t total_helpers = num_rx_helpers + kSplit32TxWorkers;
            const bool do_offload = (kSplit32RxMode == 1u || kSplit32RxMode == 2u)
                ? true
                : (total_helpers > 0u && valid > kSplit32ChunkRows && b < (1u << 30u));
            const uint32_t job_idx = routed_b & (kSplit32JobRingDepth - 1u);
            uint32_t n_chunks = 0u;
            uint32_t offload_chunks = 0u;
            __gm__ Split32BlockJob* offer_job = nullptr;
            auto* helper_rings = (kSplit32RxMode != 1u && total_helpers > 0u)
                ? region_ptr<Split32TicketSlot>(run.workspace_base, run.regions.d_send_staging, l.split32_ticket_ring_off)
                : nullptr;
            if (do_offload) {
                offer_job = region_ptr<Split32BlockJob>(
                    run.workspace_base, run.regions.d_send_staging, l.split32_job_ring_off) + job_idx;
                while (DeviceMemOps::load32(&offer_job->rem_chunks) != 0u) {
                    if constexpr (kSplit32RxMode == 1u) {
                        if (poll_global_work_split32(l, trace)) continue;
                    }
                    if (stopped()) return false;
                    backoff();
                }
                n_chunks = ceil_div_u32(valid, kSplit32ChunkRows);
                offload_chunks = (kSplit32RxMode == 2u) ? n_chunks : ((n_chunks > 0u) ? (n_chunks - 1u) : 0u);
                if constexpr (kSplit32NoHotAtomics == 0u || kSplit32RxMode != 2u) {
                    atomic_add_ctrl(l, kCtrlCopyBlocksPending, 1u);
                }
                DeviceMemOps::store32(&offer_job->rem_chunks, n_chunks);
                DeviceMemOps::barrier_ddr();
            }

            const uint64_t t_plan = trace.now();
            auto* blk_gm = reinterpret_cast<__gm__ uint32_t*>(
                block_desc_ptr(run.workspace_base + run.regions.block_desc.offset, s));
            auto* rows_gm = reinterpret_cast<__gm__ uint32_t*>(
                row_desc_ptr(run.workspace_base, run.regions, s, 0u));
            pipe_fence<PIPE_S, PIPE_V>(5u);
            asc_vf_call<vf_split32_emit_block_plan<>>(
                dim3(kDispatchSimtEmitThreads, 1, 1),
                segs, nseg, ub_at<const UbRouteEntry>(kUbS32RxSelfRoutesOff),
                ub_at<uint32_t>(kUbRowSrcOff), ub_at<uint32_t>(kUbRowTokenOff),
                ub_at<uint32_t>(kUbRowSeqOff), ub_at<uint32_t>(kUbRowBufOff),
                ub_err, inbox_meta_gm, blk_gm, rows_gm,
                offer_job, helper_rings, num_rx_helpers, total_helpers, offload_chunks,
                self_prepacked ? 1u : 0u, s, g, job_idx, local_id,
                r, P, run.shape.num_max_tokens_per_rank, run.epoch, b, my_e, first, valid, rx_meta_stride_u64, routed_b);
            pipe_fence<PIPE_V, PIPE_S>(5u);
            if (ub_err[0] != 0u) {
                err_code = static_cast<ErrorCode>(ub_err[1]);
                err_kind = ObjectKind::kLogicalBlock;
                err_obj_id = ub_err[2];
                err_expected = ub_err[3];
                err_observed = ub_err[4];
                return false;
            }
            publish_plan_ready(s, g);
            if constexpr (kSplit32RxMode == 1u) {
                // Publish ALL n_chunks (0..n_chunks-1) to the global lock-free work-stealing ring
                // and immediately return to emit the next ready block (zero inline copy stall!).
                const uint32_t qbase = atomic_add_ctrl(l, kCtrlWorkReserve, n_chunks);
                auto* ring = region_ptr<Split32TicketSlot>(
                    run.workspace_base, run.regions.d_send_staging, l.split32_ticket_ring_off);
                for (uint32_t c = 0u; c < n_chunks; ++c) {
                    const uint32_t seq = qbase + c;
                    auto* ts = ring + (seq & (kSplit32GlobalWorkRingCap - 1u));
                    DeviceMemOps::store64(&ts->payload,
                                          (static_cast<uint64_t>(job_idx) << 8u) | static_cast<uint64_t>(c));
                }
                DeviceMemOps::barrier_ddr();
                for (uint32_t c = 0u; c < n_chunks; ++c) {
                    const uint32_t seq = qbase + c;
                    auto* ts = ring + (seq & (kSplit32GlobalWorkRingCap - 1u));
                    DeviceMemOps::store64(&ts->stamp,
                                          (static_cast<uint64_t>(run.epoch) << 32u) | static_cast<uint64_t>(seq));
                }
                DeviceMemOps::barrier_ddr();
                atomic_add_ctrl(l, kCtrlWorkProd, n_chunks);
                if constexpr (kEnableTrace) {
                    trace.end(TraceEvent::kRecvPlanEmit, t_plan, b, s, valid, kTraceSideRecv);
                }
                first += valid;
                continue;
            }
            if constexpr (kSplit32RxMode == 2u) {
                if constexpr (kEnableTrace) {
                    trace.end(TraceEvent::kRecvPlanEmit, t_plan, b, s, valid, kTraceSideRecv);
                }
                first += valid;
                continue;
            }
            if constexpr (kEnableTrace) {
                trace.end(TraceEvent::kRecvPlanEmit, t_plan, b, s, valid, kTraceSideRecv);
            }

            if (do_offload) {
                // Owner immediately inline-copies chunk 0 (rows 0..15) in parallel with 7 helpers!
                const uint64_t t_cp = trace.now();
                mte_copy_routed_block_payload(
                    payload, 0u, kSplit32ChunkRows, ub_base, run, l, s, kSplit32ChunkRows,
                    ub_at<const uint32_t>(kUbRowSrcOff), ub_at<const uint32_t>(kUbRowTokenOff),
                    ub_at<const uint32_t>(kUbRowSeqOff), ub_at<const uint32_t>(kUbRowBufOff),
                    0u, /*flat_inbox_seq=*/true, split32_x1_store_mode(my_e));
                pipe_fence<PIPE_MTE3, PIPE_S>(kRxDone);
                DeviceMemOps::barrier_ddr();
                const uint32_t prev = asc_atomic_add(&offer_job->rem_chunks, ~0u);
                if (prev == 1u) {
                    publish_x_ready(s, g);
                    atomic_add_ctrl(l, kCtrlCopyBlocksPending, ~0u);
                    if constexpr (kEnableTrace) {
                        const uint64_t t_xr = trace.now();
                        trace.record(TraceEvent::kRecvXReadyPub, t_xr, t_xr, b, s, 0u, kTraceSideRecv);
                    }
                }
                if constexpr (kEnableTrace) {
                    trace.record(TraceEvent::kRecvHelpCopy, t_cp, trace.now(), b, local_id, kSplit32ChunkRows, kTraceSideRecv);
                }
            } else {
                const uint64_t t_cp = trace.now();
                mte_copy_routed_block_payload(
                    payload, 0u, kBlockM, ub_base, run, l, s, valid,
                    ub_at<const uint32_t>(kUbRowSrcOff), ub_at<const uint32_t>(kUbRowTokenOff),
                    ub_at<const uint32_t>(kUbRowSeqOff), ub_at<const uint32_t>(kUbRowBufOff),
                    0u, /*flat_inbox_seq=*/true, split32_x1_store_mode(my_e));
                pipe_fence<PIPE_MTE3, PIPE_S>(kRxDone);
                publish_x_ready(s, g);
                if constexpr (kEnableTrace) {
                    const uint64_t t_xr = trace.now();
                    trace.record(TraceEvent::kRecvXReadyPub, t_xr, t_xr, b, s, 0u, kTraceSideRecv);
                    trace.record(TraceEvent::kRecvPayloadCopy, t_cp, t_xr, b, s, valid, kTraceSideRecv);
                }
            }
            first += valid;
        }

        // Wait for all offloaded Split32 blocks to drain, then rendezvous.
        if constexpr (kSplit32NoHotAtomics != 0u && kSplit32RxMode == 2u) {
            auto* job_ring = region_ptr<Split32BlockJob>(
                run.workspace_base, run.regions.d_send_staging, l.split32_job_ring_off);
            for (uint32_t j = 0u; j < kSplit32JobRingDepth; ++j) {
                uint32_t pend_iters = 1u;
                while (DeviceMemOps::load32(&job_ring[j].rem_chunks) != 0u) {
                    if ((pend_iters & 255u) == 0u && stopped()) return false;
                    ++pend_iters;
                    backoff();
                }
            }
        } else {
            uint32_t pend_iters = 1u;
            while (load_ctrl(l, kCtrlCopyBlocksPending) != 0u) {
                if constexpr (kSplit32RxMode == 1u) {
                    if (poll_global_work_split32(l, trace)) continue;
                }
                if ((pend_iters & 255u) == 0u && stopped()) return false;
                ++pend_iters;
                backoff();
            }
        }
        if (!split32_pool_barrier_5(l, trace)) return false;
        close_payload();
        return true;
    }

    template <bool kEnableTrace>
    __aicore__ bool run_split32_16tx16rx(
        const DispatchPrivateLayout& l,
        DispatchTrace<kEnableTrace>& trace,
        ErrorCode& err_code,
        ObjectKind& err_kind,
        uint32_t& err_obj_id,
        uint32_t& err_expected,
        uint32_t& err_observed,
        bool tx_dma_preissued = false,
        bool tx_scan_preissued = false,
        uint64_t preissued_t_scan = 0ull
    ) {
        if (pool_size != kSplit32PoolSize || run.shape.num_ranks != kSplit32Ranks ||
            run.shape.local_experts() == 0u || run.shape.local_experts() > kFastWqeMaxLocalExperts) {
            err_code = ErrorCode::kInvalidParamOrRoute;
            err_kind = ObjectKind::kNone;
            err_obj_id = local_id;
            err_expected = kSplit32PoolSize;
            err_observed = pool_size;
            return false;
        }
        if (local_id < kSplit32TxWorkers) {
            return run_split32_tx(l, trace, err_code, err_kind, err_obj_id, err_expected, err_observed,
                                  tx_dma_preissued, tx_scan_preissued, preissued_t_scan);
        }
        return run_split32_rx(l, trace, err_code, err_kind, err_obj_id, err_expected, err_observed);
    }
};

}  // namespace deep_gemm::megamoe_pooled::dispatch

namespace deep_gemm::megamoe_pooled {

template <bool kEnableTrace>
__attribute__((noinline)) __aicore__ void run_dispatch_split32_fast(
    const RunConfig& run, uint32_t local_id, uint32_t pool_size,
    __ubuf__ uint8_t* ub_window,
    __gm__ uint64_t* external_trace_buf = nullptr, uint32_t external_trace_cap = 0u
) {
    if (pool_size == 0u || local_id >= pool_size) return;

#if DG_SPLIT32_HIDE_STAGE_A
    const uint64_t t_pre_dma = kEnableTrace ? dispatch::DeviceMemOps::now_cycle() : 0ull;
    const uint64_t send_bytes = run.regions.d_send_staging.bytes;
    const bool has_host_layout_dma =
        (send_bytes >= dispatch::kDispatchHostLayoutFixedOff + sizeof(dispatch::HostCachedDispatchLayout));
    if (has_host_layout_dma) {
        auto* gm_cached = region_ptr<uint8_t>(
            run.workspace_base, run.regions.d_send_staging, dispatch::kDispatchHostLayoutFixedOff);
        dispatch::copy_gm_to_ub(ub_window, gm_cached, 1u,
                                static_cast<uint32_t>(sizeof(dispatch::HostCachedDispatchLayout)),
                                static_cast<uint32_t>(sizeof(dispatch::HostCachedDispatchLayout)));
    }
    bool tx_dma_preissued = false;
    constexpr uint32_t kMaxChunkLi = static_cast<uint32_t>(
        (2u * (dispatch::kRouteTileBytes + dispatch::kRouteWgtTileBytes)) / sizeof(uint64_t));
    const uint32_t total_li = run.shape.num_tokens * run.shape.num_topk;
    const uint32_t first_chunk_li = (total_li < kMaxChunkLi) ? total_li : kMaxChunkLi;
    if (local_id < dispatch::kSplit32TxWorkers &&
        send_bytes >= dispatch::kDispatchStaticTableFixedOff +
                          static_cast<uint64_t>(dispatch::kSplit32TxWorkers) *
                              sizeof(dispatch::Split32TxStaticTable)) {
        auto* gm_static = region_ptr<uint8_t>(
            run.workspace_base, run.regions.d_send_staging,
            dispatch::kDispatchStaticTableFixedOff +
                static_cast<uint64_t>(local_id) * sizeof(dispatch::Split32TxStaticTable));
        dispatch::copy_gm_to_ub(ub_window + dispatch::kUbS32StaticTableOff, gm_static, 1u,
                                static_cast<uint32_t>(sizeof(dispatch::Split32TxStaticTable)),
                                static_cast<uint32_t>(sizeof(dispatch::Split32TxStaticTable)));
        dispatch::notify<PIPE_MTE2, PIPE_S>(PipeEvent<PIPE_MTE2, PIPE_S>{1u});
        if (first_chunk_li > 0u) {
            constexpr asc_load_l2_cache_mode kTopkLdMode =
                (dispatch::kSplit32TopkLastVictim != 0u) ? asc_load_l2_cache_mode::NORMAL_LAST_VICTIM
                                                         : asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
            dispatch::copy_gm_to_ub(
                ub_window + dispatch::kUbS32TopkBufOff,
                reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(run.topk_idx)),
                1u, first_chunk_li * static_cast<uint32_t>(sizeof(uint64_t)),
                first_chunk_li * static_cast<uint32_t>(sizeof(uint64_t)), kTopkLdMode);
            dispatch::notify<PIPE_MTE2, PIPE_V>(PipeEvent<PIPE_MTE2, PIPE_V>{0u});
        }
        tx_dma_preissued = true;
    } else if (has_host_layout_dma) {
        dispatch::notify<PIPE_MTE2, PIPE_S>(PipeEvent<PIPE_MTE2, PIPE_S>{1u});
    }

    dispatch::DeviceIO io(run, local_id, pool_size, ub_window, dispatch::Split32UninitTag{});
    const bool compact_rid = dispatch::is_compact_return_id(run);
    const uint32_t in_ws_trace_cap =
        (external_trace_buf == nullptr && dispatch::is_trace_enabled(run))
            ? dispatch::kDefaultTraceLaneCapacity
            : 0u;

    union UninitLayout {
        uint8_t dummy;
        dispatch::DispatchPrivateLayout val;
        __aicore__ UninitLayout() {}
    } layout_u;
    bool layout_loaded = false;
    bool tx_scan_preissued = false;
    if (has_host_layout_dma || tx_dma_preissued) {
        dispatch::wait<PIPE_MTE2, PIPE_S>(PipeEvent<PIPE_MTE2, PIPE_S>{1u});
    }
    if (has_host_layout_dma) {
        auto* ub_cached = reinterpret_cast<__ubuf__ const dispatch::HostCachedDispatchLayout*>(ub_window);
        if (dispatch::host_dispatch_layout_matches_ptr(
                ub_cached, run.shape, compact_rid,
                io.src_slot_cap_override(), io.recv_slot_cap_override(),
                io.send_staging_rows_override(), io.payload_batch_rows(),
                in_ws_trace_cap, pool_size, true)) {
            // Hide Stage-A scalar (Layout copy + trace.open + clear_worker_error + ctrl_scalars reset)
            // completely behind PIPE_V by launching vf_split32_tx_route_ub IMMEDIATELY!
            if (tx_dma_preissued && pool_size == dispatch::kSplit32PoolSize &&
                run.shape.num_ranks == dispatch::kSplit32Ranks) {
                const uint32_t R = run.shape.num_ranks;
                const uint32_t L = run.shape.local_experts();
                const uint32_t P = run.shape.num_topk;
                const uint32_t E = run.shape.num_experts;
                const dispatch::SendOrderMode mode = dispatch::send_order_mode(run);
                auto* ub_st = reinterpret_cast<__ubuf__ const dispatch::Split32TxStaticTable*>(
                    ub_window + dispatch::kUbS32StaticTableOff);
                const bool static_ok =
                    (ub_st->magic == dispatch::kSplit32StaticTableMagic &&
                     ub_st->mode == static_cast<uint32_t>(mode) &&
                     ub_st->num_ranks == R && ub_st->local_experts == L &&
                     ub_st->self_rank == run.shape.rank && ub_st->worker_id == local_id);
                const bool defer_packed_bases =
                    (dispatch::kSplit32PackedInbox != 0u) && (dispatch::kSplit32WqeMode <= 1u) &&
                    (total_li > 0u) && (total_li <= kMaxChunkLi) && (L > 1u);
                if (static_ok && defer_packed_bases && first_chunk_li >= total_li &&
                    L > 0u && L <= dispatch::kFastWqeMaxLocalExperts &&
                    ub_cached->layout.ok &&
                    run.regions.d_send_staging.bytes >= ub_cached->layout.send_staging_total_bytes &&
                    run.regions.d_recv_inbox.bytes >= ub_cached->layout.recv_inbox_total_bytes) {
                    auto* routes = region_ptr<dispatch::SrcRouteEntry>(
                        run.workspace_base, run.regions.d_send_staging,
                        ub_cached->layout.src_expert_routes_off);
                    auto* weights_gm = (run.topk_weights != 0u)
                        ? reinterpret_cast<__gm__ const uint32_t*>(static_cast<uintptr_t>(run.topk_weights))
                        : nullptr;
                    auto* ub_idx = reinterpret_cast<__ubuf__ const uint64_t*>(
                        ub_window + dispatch::kUbS32TopkBufOff);
                    auto* ub_own = reinterpret_cast<__ubuf__ const uint8_t*>(
                        ub_window + dispatch::kUbS32OwnMapOff);
                    auto* ub_routes = reinterpret_cast<__ubuf__ dispatch::Split32UbRouteEntry*>(
                        ub_window + dispatch::kUbS32RoutesOff);
                    auto* ub_bcnt = reinterpret_cast<__ubuf__ uint32_t*>(
                        ub_window + dispatch::kUbS32BucketCntOff);
                    auto* ub_err = reinterpret_cast<__ubuf__ uint32_t*>(
                        ub_window + dispatch::kUbS32ErrOff);
                    auto* ub_ebase = reinterpret_cast<__ubuf__ uint32_t*>(
                        ub_window + dispatch::kUbS32ExpBaseOff);
                    const uint32_t src_cap = ub_cached->layout.src_slot_cap;
                    const uint32_t recv_cap = ub_cached->layout.recv_slot_cap;
                    dispatch::wait<PIPE_MTE2, PIPE_V>(PipeEvent<PIPE_MTE2, PIPE_V>{0u});
                    switch (P) {
                        case 6u:
                            asc_vf_call<dispatch::vf_split32_tx_route_ub<6u, true, false, false>>(
                                dim3(dispatch::kSplit32ScanThreads, 1, 1),
                                ub_idx, weights_gm, ub_own, ub_routes, ub_bcnt, ub_err, ub_ebase,
                                routes, 0u, first_chunk_li, 6u, R, L, E, src_cap, recv_cap);
                            break;
                        case 8u:
                            asc_vf_call<dispatch::vf_split32_tx_route_ub<8u, true, false, false>>(
                                dim3(dispatch::kSplit32ScanThreads, 1, 1),
                                ub_idx, weights_gm, ub_own, ub_routes, ub_bcnt, ub_err, ub_ebase,
                                routes, 0u, first_chunk_li, 8u, R, L, E, src_cap, recv_cap);
                            break;
                        case 32u:
                            asc_vf_call<dispatch::vf_split32_tx_route_ub<32u, true, false, false>>(
                                dim3(dispatch::kSplit32ScanThreads, 1, 1),
                                ub_idx, weights_gm, ub_own, ub_routes, ub_bcnt, ub_err, ub_ebase,
                                routes, 0u, first_chunk_li, 32u, R, L, E, src_cap, recv_cap);
                            break;
                        default:
                            asc_vf_call<dispatch::vf_split32_tx_route_ub<0u, true, false, false>>(
                                dim3(dispatch::kSplit32ScanThreads, 1, 1),
                                ub_idx, weights_gm, ub_own, ub_routes, ub_bcnt, ub_err, ub_ebase,
                                routes, 0u, first_chunk_li, P, R, L, E, src_cap, recv_cap);
                            break;
                    }
                    tx_scan_preissued = true;
                }
            }
            dispatch::copy_dispatch_private_layout_from(layout_u.val, &ub_cached->layout);
            layout_loaded = true;
        }
    }
    if (!layout_loaded) {
        layout_u.val = dispatch::compute_private_layout(
            run.shape, compact_rid, 0u, 0u, 0u,
            dispatch::kDefaultPayloadBatchRows, in_ws_trace_cap, pool_size, true);
    }
    const dispatch::DispatchPrivateLayout& layout = layout_u.val;
#else
    const uint64_t t_pre_dma = 0ull;
    const bool tx_dma_preissued = false;
    const bool tx_scan_preissued = false;
    dispatch::DeviceIO io(run, local_id, pool_size, ub_window);
    const bool compact_rid = dispatch::is_compact_return_id(run);
    const uint32_t in_ws_trace_cap =
        (external_trace_buf == nullptr && dispatch::is_trace_enabled(run))
            ? dispatch::kDefaultTraceLaneCapacity
            : 0u;

    dispatch::DispatchPrivateLayout layout;
    if (!io.try_load_host_layout(layout, compact_rid, in_ws_trace_cap)) {
        layout = dispatch::compute_private_layout(
            run.shape, compact_rid, 0u, 0u, 0u,
            dispatch::kDefaultPayloadBatchRows, in_ws_trace_cap, pool_size, true);
    }
#endif

    auto record_fail = [&](ErrorCode code, ObjectKind kind, uint32_t obj_id,
                           uint32_t exp, uint32_t obs) __aicore__ {
        ErrorRecord rec{};
        rec.epoch = run.epoch;
        rec.code = static_cast<uint32_t>(code);
        rec.object_kind = static_cast<uint32_t>(kind);
        rec.object_id = obj_id;
        rec.expected = exp;
        rec.observed = obs;
        rec.origin_rank = run.shape.rank;
        rec.origin_pool = static_cast<uint32_t>(PoolId::kD);
        if (layout.ok) {
            io.record_worker_error(layout, local_id, rec);
            if (io.atomic_add_ctrl(layout, dispatch::kCtrlErrorClaimed, 1u) == 0u) {
                io.publish_error_and_abort(rec);
            }
        } else {
            io.publish_error_and_abort(rec);
        }
    };
    auto abort_exit = [&](dispatch::DispatchTrace<kEnableTrace>& trace) __aicore__ {
        io.close_payload();
        if (run.shape.num_ranks > 1u && io.local_abort_active()) {
            io.broadcast_peer_abort(run.epoch);
        }
        io.drain_on_abort();
        trace.close();
    };

    dispatch::DispatchTrace<kEnableTrace> trace;
    if (!layout.ok ||
        run.regions.d_send_staging.bytes < layout.send_staging_total_bytes ||
        run.regions.d_recv_inbox.bytes < layout.recv_inbox_total_bytes) {
        record_fail(ErrorCode::kInsufficientCapacity, ObjectKind::kNone, 0u,
                    static_cast<uint32_t>(layout.send_staging_total_bytes),
                    static_cast<uint32_t>(run.regions.d_send_staging.bytes));
        abort_exit(trace);
        return;
    }

    if constexpr (kEnableTrace) {
        __gm__ uint64_t* tbuf = external_trace_buf;
        uint32_t tcap = external_trace_cap;
        if (tbuf == nullptr && layout.trace_lane_capacity > 0u) {
            tbuf = region_ptr<uint64_t>(
                run.workspace_base, run.regions.d_send_staging, layout.trace_buf_off);
            tcap = layout.trace_lane_capacity;
        }
        trace.open(tbuf, local_id, tcap, run.epoch, run.shape.rank, pool_size, t_pre_dma);
    }

    ErrorCode err_code = ErrorCode::kOk;
    ObjectKind err_kind = ObjectKind::kNone;
    uint32_t err_obj_id = 0u, err_expected = 0u, err_observed = 0u;
    if (!io.template run_split32_16tx16rx<kEnableTrace>(
            layout, trace, err_code, err_kind, err_obj_id, err_expected, err_observed,
            tx_dma_preissued, tx_scan_preissued, t_pre_dma)) {
        if (err_code != ErrorCode::kOk && !io.stopped()) {
            record_fail(err_code, err_kind, err_obj_id, err_expected, err_observed);
        }
        abort_exit(trace);
        return;
    }
    trace.close();
}

template <bool kEnableTrace>
__attribute__((noinline)) __aicore__ void run_dispatch_legacy_engine(
    const RunConfig& run, uint32_t local_id, uint32_t pool_size,
    __ubuf__ uint8_t* ub_window,
    __gm__ uint64_t* external_trace_buf = nullptr, uint32_t external_trace_cap = 0u
) {
    dispatch::DeviceIO io(run, local_id, pool_size, ub_window);
    dispatch::Engine<dispatch::DeviceIO, kEnableTrace> engine(
        run, local_id, pool_size, io, external_trace_buf, external_trace_cap);
    engine.run();
}

template <bool kEnableTrace>
__aicore__ inline void run_dispatch_pool_impl(
    const RunConfig& run, uint32_t local_id, uint32_t pool_size,
    __ubuf__ uint8_t* ub_window,
    __gm__ uint64_t* external_trace_buf = nullptr, uint32_t external_trace_cap = 0u
) {
    if (dispatch::is_split32_16tx16rx(run)) {
        run_dispatch_split32_fast<kEnableTrace>(
            run, local_id, pool_size, ub_window, external_trace_buf, external_trace_cap);
        return;
    }
    run_dispatch_legacy_engine<kEnableTrace>(
        run, local_id, pool_size, ub_window, external_trace_buf, external_trace_cap);
}

__aicore__ inline void run_dispatch_pool_traced(
    const RunConfig& run, uint32_t local_id, uint32_t pool_size,
    __gm__ uint64_t* external_trace_buf = nullptr, uint32_t external_trace_cap = 0u
) {
    if ASCEND_IS_AIV {
        alignas(64) __ubuf__ uint8_t ub_window[dispatch::kUbDispatchWindowBytes];
        run_dispatch_pool_impl<true>(run, local_id, pool_size, ub_window, external_trace_buf, external_trace_cap);
    }
}

__aicore__ void run_dispatch_pool(const RunConfig& run, uint32_t local_id, uint32_t pool_size) {
    if ASCEND_IS_AIV {
        // Single UB window shared across traced/untraced paths so bisheng never duplicates static UB (>256 KiB).
        alignas(64) __ubuf__ uint8_t ub_window[dispatch::kUbDispatchWindowBytes];
#if DEEP_GEMM_POOLED_DISPATCH_TRACE
        if (dispatch::is_trace_enabled(run)) {
            run_dispatch_pool_impl<true>(run, local_id, pool_size, ub_window);
            return;
        }
#endif
        run_dispatch_pool_impl<false>(run, local_id, pool_size, ub_window);
    }
}

}  // namespace deep_gemm::megamoe_pooled

#endif  // __CCE__
