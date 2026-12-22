#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// MegaMoE v2 ④ SwiGLU pool scheduler (Host + Device shared, zero Ascend intrinsics).
// Implements:
//   - Lock-free 2D block-group x rotated-slice sharding with sliding multi-slot OOO window
//   - 64-bit batched BlockDesc loads, window-batched PlanReady & GUReady DSB_DDR
//   - Single-word local_stop fast-path with throttled full PeerAbort[R] scan (EP64-safe)
//   - Optional 1-shot atomic worker check-out counter for O(1) SEnd fan-in (falls back cleanly
//     to tail-slot ActReady scan when done_counter == nullptr).

#include <cstdint>

#include <deep_gemm/megamoe_pooled/common.hpp>

namespace deep_gemm::megamoe_pooled::swiglu {

// Maximum live blocks tracked simultaneously per worker group (clamped to ceil(B / num_groups)).
inline constexpr uint32_t kMaxWindowSlots = 32u;
// Maximum slices A = J / 256 supported by the 64-bit per-block slice bitmask (J <= 16384).
inline constexpr uint32_t kMaxSlicesPerBlock = 64u;

// Optional zero-overhead per-worker timeline trace buffer (allocated externally only when --profile 1).
inline constexpr uint32_t kSwigluTraceCapPerWorker = 512u;

enum class SwigluTraceKind : uint32_t {
    kNone = 0u,
    kWaitPlan = 1u,
    kWaitGU = 2u,
    kSlice = 3u,
    kRowAlpha = 4u,
    kTilePipe = 5u,
    kRetirePub = 6u,
    kCheckoutEnd = 7u,
};

struct alignas(32) SwigluTraceEvent {
    uint64_t begin_cycle;
    uint64_t end_cycle;
    uint32_t kind;
    uint32_t block_b;
    uint32_t slice_a;
    uint32_t valid_m;
};
static_assert(sizeof(SwigluTraceEvent) == 32u);

struct alignas(128) SwigluWorkerTrace {
    uint32_t count;
    uint32_t overflow;
    uint32_t reserved[30];
    SwigluTraceEvent events[kSwigluTraceCapPerWorker];
};
static_assert(sizeof(SwigluWorkerTrace) % 128u == 0u);

struct alignas(128) SwigluTraceBuffer {
    SwigluWorkerTrace workers[kMaxAIVCores];
};

template <typename MemOps, bool kEnableTrace>
struct SwigluTraceRecorder {
    __aicore__ SwigluTraceRecorder(__gm__ SwigluTraceBuffer*, uint32_t) {}
    __aicore__ inline uint64_t now() const { return 0ull; }
    __aicore__ inline void record(uint64_t, uint64_t, SwigluTraceKind, uint32_t = 0u, uint32_t = 0u, uint32_t = 0u) {}
    __aicore__ inline void flush() {}
};

template <typename MemOps>
struct SwigluTraceRecorder<MemOps, true> {
    __gm__ SwigluWorkerTrace* wt = nullptr;
    uint32_t count = 0u;
    uint32_t overflow = 0u;

    __aicore__ SwigluTraceRecorder(__gm__ SwigluTraceBuffer* buf, uint32_t local_id)
        : wt((buf != nullptr && local_id < kMaxAIVCores) ? &buf->workers[local_id] : nullptr) {}

    __aicore__ inline uint64_t now() const {
        return (wt != nullptr) ? MemOps::now_cycle() : 0ull;
    }

    __aicore__ inline void record(
        uint64_t t0, uint64_t t1, SwigluTraceKind kind,
        uint32_t block_b = 0u, uint32_t slice_a = 0u, uint32_t valid_m = 0u
    ) {
        if (wt == nullptr || t1 < t0) return;
        if (count < kSwigluTraceCapPerWorker) {
            auto& ev = wt->events[count];
            MemOps::store64(&ev.begin_cycle, t0);
            MemOps::store64(&ev.end_cycle, t1);
            MemOps::store32(&ev.kind, static_cast<uint32_t>(kind));
            MemOps::store32(&ev.block_b, block_b);
            MemOps::store32(&ev.slice_a, slice_a);
            MemOps::store32(&ev.valid_m, valid_m);
            ++count;
        } else {
            ++overflow;
        }
    }

    __aicore__ inline void flush() {
        if (wt == nullptr) return;
        MemOps::barrier_ddr();
        MemOps::store32(&wt->count, count);
        MemOps::store32(&wt->overflow, overflow);
        MemOps::barrier_ddr();
    }
};

struct WindowEntry {
    bool discovered = false;
    uint32_t b = 0u;
    uint32_t s = 0u;
    uint32_t g = 0u;
    uint32_t kind = 0u;
    uint32_t valid = 0u;
    uint32_t num_a = 0u;
    uint64_t remaining_mask = 0ull;
};

struct WorkerGroupAssignment {
    bool active = false;
    uint32_t active_total = 0u;   // Total active workers across all groups
    uint32_t num_groups = 1u;     // Number of block-level worker groups (1 <= num_groups <= B)
    uint32_t group_id = 0u;       // This worker's block group [0, num_groups), owns b % num_groups == group_id
    uint32_t group_size = 1u;     // Workers in this block group (1 <= group_size <= a_routed)
    uint32_t group_lid = 0u;      // This worker's local index inside its group [0, group_size)
};

// Partition `pool_size` AIVs into `num_groups` block groups such that every active worker in
// group `g` owns at least one slice of every block assigned to group `g` (group_size <= a_routed),
// guaranteeing B-slot wrap-around safety while scaling cleanly beyond a_routed when B >= 2.
__aicore__ constexpr WorkerGroupAssignment assign_worker_group(
    uint32_t local_id, uint32_t pool_size, uint32_t B, uint32_t a_routed
) {
    WorkerGroupAssignment res{};
    if (pool_size == 0u || B == 0u || a_routed == 0u || local_id >= pool_size) return res;

    const uint32_t min_groups = (pool_size + a_routed - 1u) / a_routed;
    const uint32_t num_groups = min_groups < B ? min_groups : B;
    const uint32_t max_active = num_groups * a_routed;
    const uint32_t active_total = pool_size < max_active ? pool_size : max_active;
    if (local_id >= active_total) return res;

    const uint32_t base_sz = active_total / num_groups;
    const uint32_t extra = active_total % num_groups;
    const uint32_t split_lid = extra * (base_sz + 1u);

    res.active = true;
    res.active_total = active_total;
    res.num_groups = num_groups;
    if (local_id < split_lid) {
        res.group_size = base_sz + 1u;
        res.group_id = local_id / res.group_size;
        res.group_lid = local_id % res.group_size;
    } else {
        const uint32_t rem = local_id - split_lid;
        res.group_size = base_sz;
        res.group_id = extra + rem / base_sz;
        res.group_lid = rem % base_sz;
    }
    return res;
}

// Build bitmask of slices a in [0, num_a) assigned to `group_lid` for block `b`.
__aicore__ constexpr uint64_t build_worker_slice_mask(
    uint32_t group_lid, uint32_t group_size, uint32_t num_a, uint32_t rot
) {
    uint64_t mask = 0ull;
    const uint32_t start = (group_lid + group_size - (rot % group_size)) % group_size;
    for (uint32_t a = start; a < num_a; a += group_size) {
        mask |= (uint64_t{1} << a);
    }
    return mask;
}

// Generic SwiGLU pool state machine parameterized on MemOps and TileComputeFn.
//
// MemOps requirements:
//   - static uint32_t load32(__gm__ const uint32_t* ptr)
//   - static uint64_t load64(__gm__ const uint64_t* ptr)
//   - static void     store32(__gm__ uint32_t* ptr, uint32_t val)
//   - static uint32_t fetch_add32(__gm__ uint32_t* ptr, uint32_t delta)  (used iff done_counter != nullptr)
//   - static void     barrier_ddr()
//   - static void     backoff(uint64_t cycles)
template <typename MemOps, typename TileComputeFn, bool kEnableTrace = false>
__aicore__ inline bool run_swiglu_pool_impl(
    const RunConfig& run,
    uint32_t local_id,
    uint32_t pool_size,
    TileComputeFn&& compute_slice,
    __gm__ uint32_t* done_counter = nullptr,
    SwigluTraceRecorder<MemOps, kEnableTrace>* trace = nullptr
) {
    if (pool_size == 0u || local_id >= pool_size) return true;

    const uint32_t B = run.shape.num_block_slots;
    const uint32_t a_routed = run.shape.a_routed();
    const uint32_t a_shared = run.shape.a_shared();
    const uint32_t a_max = run.shape.a_max();
    const uint32_t ep = run.epoch;

    if (B == 0u || a_routed == 0u || a_max == 0u || a_max > kMaxSlicesPerBlock) {
        if (local_id == 0u) {
            publish_pool_error_and_abort<MemOps>(
                run, PoolId::kS, ErrorCode::kInvalidParamOrRoute,
                ObjectKind::kNone, kNone, 1u, a_max);
        }
        return false;
    }

    const WorkerGroupAssignment wa = assign_worker_group(local_id, pool_size, B, a_routed);
    if (!wa.active) return true;

    const uint32_t group_max_slots = (B > wa.group_id) ? (1u + (B - 1u - wa.group_id) / wa.num_groups) : 1u;
    const uint32_t win_cap = group_max_slots < kMaxWindowSlots ? group_max_slots : kMaxWindowSlots;

    WindowEntry win[kMaxWindowSlots];
    for (uint32_t i = 0u; i < win_cap; ++i) {
        win[i].discovered = false;
        win[i].remaining_mask = 0ull;
    }

    // Track num_a per physical slot locally on worker 0 when done_counter is absent and num_groups == 1.
    constexpr uint32_t kMaxLocalSlotCache = 256u;
    uint8_t slot_num_a[kMaxLocalSlotCache];
    if (done_counter == nullptr && local_id == 0u && wa.num_groups == 1u) {
        const uint32_t cache_n = B < kMaxLocalSlotCache ? B : kMaxLocalSlotCache;
        for (uint32_t i = 0u; i < cache_n; ++i) {
            slot_num_a[i] = 0u;
        }
    }

    uint32_t k_head = 0u;
    bool dend_seen = false;
    uint32_t total_nblocks = 0u;
    uint32_t group_nblocks = 0u;
    uint32_t idle_spins = 0u;
    uint32_t outer_iters = 0u;
    uint64_t wait_t0 = 0u;
    SwigluTraceKind wait_kind = SwigluTraceKind::kNone;
    uint32_t wait_b = 0u;

    auto flush_wait = [&]() __aicore__ {
        if constexpr (kEnableTrace) {
            if (trace != nullptr && wait_t0 != 0u) {
                const uint64_t wt1 = trace->now();
                if (wt1 >= wait_t0 + 500u) {
                    trace->record(wait_t0, wt1, wait_kind, wait_b, 0u, 0u);
                }
                wait_t0 = 0u;
                wait_kind = SwigluTraceKind::kNone;
            }
        }
    };

    auto* const d_end_sig = signal_ptr(run.workspace_base, run.regions.d_end, 0u);
    auto* const nblocks_sig = signal_ptr(run.workspace_base, run.regions.nblocks, 0u);
    auto* const local_stop_sig = signal_ptr(run.workspace_base, run.regions.local_stop, 0u);

    while (true) {
        // Fast single-word stop check every iteration; full Abort[5]+PeerAbort[R] scan only when
        // idling or periodically (prevents 70-read EP64 polling overhead on the active hot path).
        if (MemOps::load32(local_stop_sig) == ep) {
            return false;
        }
        if ((idle_spins != 0u && ((idle_spins & 15u) == 1u)) || ((outer_iters & 31u) == 31u)) {
            if (any_abort_active<MemOps>(run)) {
                return false;
            }
        }
        ++outer_iters;

        if (!dend_seen && MemOps::load32(d_end_sig) == ep) {
            MemOps::barrier_ddr();
            total_nblocks = MemOps::load32(nblocks_sig);
            group_nblocks = (total_nblocks > wa.group_id)
                                ? (1u + (total_nblocks - 1u - wa.group_id) / wa.num_groups)
                                : 0u;
            dend_seen = true;
        }

        if (dend_seen && k_head >= group_nblocks) {
            flush_wait();
            break;
        }

        bool made_progress = false;

        // 1. Batch-discover newly ready blocks in [k_head, k_head + win_cap) with a SINGLE DSB_DDR.
        uint32_t ready_plan_mask = 0u;
        for (uint32_t offset = 0u; offset < win_cap; ++offset) {
            const uint32_t k = k_head + offset;
            if (dend_seen && k >= group_nblocks) break;

            WindowEntry& e = win[k % win_cap];
            if (e.discovered) continue;

            const uint32_t b = wa.group_id + k * wa.num_groups;
            const uint32_t s = block_slot(b, B);
            const uint32_t g = block_gen(b, B);
            auto* const plan_sig = signal_ptr(run.workspace_base, run.regions.plan_ready, s);
            const uint32_t obs_g = MemOps::load32(plan_sig);
            if (obs_g == g) {
                ready_plan_mask |= (uint32_t{1} << offset);
            } else if (obs_g > g) {
                publish_pool_error_and_abort<MemOps>(
                    run, PoolId::kS, ErrorCode::kGenerationError,
                    ObjectKind::kLogicalBlock, b, g, obs_g);
                return false;
            }
        }

        if (ready_plan_mask != 0u) {
            MemOps::barrier_ddr();
            uint32_t pm = ready_plan_mask;
            while (pm != 0u) {
                const uint32_t offset = static_cast<uint32_t>(__builtin_ctz(pm));
                pm &= (pm - 1u);
                const uint32_t k = k_head + offset;
                const uint32_t b = wa.group_id + k * wa.num_groups;
                const uint32_t s = block_slot(b, B);
                const uint32_t g = block_gen(b, B);

                // Read 24 B BlockDesc via 3 x 64-bit loads (instead of 4 x 32-bit loads).
                auto* const blk_u64 = reinterpret_cast<__gm__ const uint64_t*>(
                    block_desc_ptr(run.workspace_base + run.regions.block_desc.offset, s));
                const uint64_t w0 = MemOps::load64(blk_u64 + 0u);  // lo=epoch, hi=b
                const uint64_t w1 = MemOps::load64(blk_u64 + 1u);  // lo=kind,  hi=expert
                const uint64_t w2 = MemOps::load64(blk_u64 + 2u);  // lo=first, hi=valid
                const uint32_t blk_epoch = static_cast<uint32_t>(w0);
                const uint32_t blk_b = static_cast<uint32_t>(w0 >> 32);
                const uint32_t blk_kind = static_cast<uint32_t>(w1);
                const uint32_t blk_valid = static_cast<uint32_t>(w2 >> 32);

                const bool bad_epoch = (blk_epoch != ep);
                const bool bad_b = (blk_b != b);
                const bool bad_kind = (blk_kind > static_cast<uint32_t>(BlockKind::kShared)) ||
                                      (blk_kind == static_cast<uint32_t>(BlockKind::kShared) &&
                                       run.shape.num_shared_experts == 0u);
                const bool bad_valid = (blk_valid == 0u || blk_valid > kBlockM);

                if (bad_epoch || bad_b || bad_kind || bad_valid) {
                    const uint32_t exp_val = bad_epoch ? ep : (bad_b ? b : (bad_valid ? kBlockM : 0u));
                    const uint32_t obs_val = bad_epoch ? blk_epoch : (bad_b ? blk_b : (bad_valid ? blk_valid : blk_kind));
                    publish_pool_error_and_abort<MemOps>(
                        run, PoolId::kS, ErrorCode::kInvalidParamOrRoute,
                        ObjectKind::kLogicalBlock, b, exp_val, obs_val);
                    return false;
                }

                const uint32_t num_a =
                    (blk_kind == static_cast<uint32_t>(BlockKind::kShared)) ? a_shared : a_routed;
                WindowEntry& e = win[k % win_cap];
                e.discovered = true;
                e.b = b;
                e.s = s;
                e.g = g;
                e.kind = blk_kind;
                e.valid = blk_valid;
                e.num_a = num_a;
                e.remaining_mask = build_worker_slice_mask(wa.group_lid, wa.group_size, num_a, k);
                if (done_counter == nullptr && local_id == 0u && wa.num_groups == 1u && s < kMaxLocalSlotCache) {
                    slot_num_a[s] = static_cast<uint8_t>(num_a);
                }
                made_progress = true;
            }
        }

        // 2. Scan ALL ready GU slices across the entire window, then issue ONE DSB_DDR for the batch.
        uint64_t ready_gu_masks[kMaxWindowSlots];
        uint32_t any_gu_block_mask = 0u;
        for (uint32_t offset = 0u; offset < win_cap; ++offset) {
            const uint32_t k = k_head + offset;
            if (dend_seen && k >= group_nblocks) break;

            WindowEntry& e = win[k % win_cap];
            if (!e.discovered || e.remaining_mask == 0ull) continue;

            uint64_t ready_mask = 0ull;
            uint64_t rem = e.remaining_mask;
            while (rem != 0ull) {
                const uint32_t a = static_cast<uint32_t>(__builtin_ctzll(rem));
                const uint64_t bit = uint64_t{1} << a;
                rem &= ~bit;

                const uint64_t gu_idx = gu_ready_flat_idx(e.s, a, a_max);
                auto* const gu_sig = signal_ptr(run.workspace_base, run.regions.gu_ready, gu_idx);
                const uint32_t obs_gu = MemOps::load32(gu_sig);
                if (obs_gu == e.g) {
                    ready_mask |= bit;
                } else if (obs_gu > e.g) {
                    publish_pool_error_and_abort<MemOps>(
                        run, PoolId::kS, ErrorCode::kGenerationError,
                        ObjectKind::kLogicalBlock, e.b, e.g, obs_gu);
                    return false;
                }
            }

            if (ready_mask != 0ull) {
                ready_gu_masks[offset] = ready_mask;
                any_gu_block_mask |= (uint32_t{1} << offset);
            }
        }

        if (any_gu_block_mask != 0u) {
            flush_wait();
            MemOps::barrier_ddr();
            uint32_t bm = any_gu_block_mask;
            while (bm != 0u) {
                const uint32_t offset = static_cast<uint32_t>(__builtin_ctz(bm));
                bm &= (bm - 1u);
                const uint32_t k = k_head + offset;
                WindowEntry& e = win[k % win_cap];

                uint64_t rm = ready_gu_masks[offset];
                while (rm != 0ull) {
                    const uint32_t a = static_cast<uint32_t>(__builtin_ctzll(rm));
                    const uint64_t bit = uint64_t{1} << a;
                    rm &= ~bit;

                    compute_slice(run, e.b, e.s, e.g, e.kind, e.valid, a);
                    e.remaining_mask &= ~bit;
                    made_progress = true;

                    if (MemOps::load32(local_stop_sig) == ep) {
                        return false;
                    }
                }
            }
        }

        // 3. Advance window head past contiguous completed blocks owned by this group.
        while (!dend_seen || k_head < group_nblocks) {
            WindowEntry& head_e = win[k_head % win_cap];
            if (!head_e.discovered || head_e.remaining_mask != 0ull) break;
            head_e.discovered = false;
            ++k_head;
            made_progress = true;
        }

        if (made_progress) {
            flush_wait();
            idle_spins = 0u;
        } else {
            if constexpr (kEnableTrace) {
                if (trace != nullptr && wait_t0 == 0u) {
                    bool any_disc_rem = false;
                    uint32_t first_b = wa.group_id + k_head * wa.num_groups;
                    for (uint32_t offset = 0u; offset < win_cap; ++offset) {
                        const uint32_t k = k_head + offset;
                        if (dend_seen && k >= group_nblocks) break;
                        const WindowEntry& we = win[k % win_cap];
                        if (we.discovered && we.remaining_mask != 0ull) {
                            any_disc_rem = true;
                            first_b = we.b;
                            break;
                        }
                    }
                    wait_t0 = trace->now();
                    wait_kind = any_disc_rem ? SwigluTraceKind::kWaitGU : SwigluTraceKind::kWaitPlan;
                    wait_b = first_b;
                }
            }
            ++idle_spins;
            MemOps::backoff(idle_spins < 16u ? 16u : 64u);
        }
    }

    // 4. Single-publisher SEnd fan-in.
    // Fast path (done_counter != nullptr, e.g. 128 B s_private slot): each active worker checks out
    // once with atomic fetch_add(1); the last worker to reach active_total publishes SEnd = epoch.
    const uint64_t checkout_t0 = (kEnableTrace && trace != nullptr) ? trace->now() : 0ull;
    if (done_counter != nullptr) {
        if (wa.active_total == 1u) {
            MemOps::barrier_ddr();
            MemOps::store32(signal_ptr(run.workspace_base, run.regions.s_end, 0u), ep);
            if constexpr (kEnableTrace) {
                if (trace != nullptr) trace->record(checkout_t0, trace->now(), SwigluTraceKind::kCheckoutEnd, 1u, 1u, 0u);
            }
            return true;
        }
        MemOps::barrier_ddr();
        const uint32_t prev = MemOps::fetch_add32(done_counter, 1u);
        const uint32_t is_last = (prev + 1u == wa.active_total) ? 1u : 0u;
        if (is_last != 0u) {
            MemOps::barrier_ddr();
            MemOps::store32(signal_ptr(run.workspace_base, run.regions.s_end, 0u), ep);
        }
        if constexpr (kEnableTrace) {
            if (trace != nullptr) trace->record(checkout_t0, trace->now(), SwigluTraceKind::kCheckoutEnd, prev + 1u, is_last, 0u);
        }
        return true;
    }

    // Fallback path (no s_private GM slot): worker 0 verifies tail-slot ActReady signals.
    if (local_id == 0u) {
        const bool multi_worker = (wa.active_total > 1u);
        if (total_nblocks > 0u && multi_worker) {
            const uint32_t tail_count = total_nblocks < B ? total_nblocks : B;
            const uint32_t tail_begin = total_nblocks - tail_count;

            if (wa.num_groups > 1u || B > kMaxLocalSlotCache) {
                for (uint32_t b = tail_begin; b < total_nblocks; ++b) {
                    const uint32_t s = block_slot(b, B);
                    const uint32_t g = block_gen(b, B);
                    auto* const plan_sig = signal_ptr(run.workspace_base, run.regions.plan_ready, s);
                    if (MemOps::load32(plan_sig) != g) {
                        uint32_t miss = 0u;
                        while (MemOps::load32(plan_sig) != g) {
                            if (MemOps::load32(local_stop_sig) == ep) return false;
                            if ((miss & 7u) == 0u && any_abort_active<MemOps>(run)) return false;
                            ++miss;
                            MemOps::backoff(32u);
                        }
                    }
                }
                MemOps::barrier_ddr();
            }

            for (uint32_t b = tail_begin; b < total_nblocks; ++b) {
                const uint32_t s = block_slot(b, B);
                const uint32_t g = block_gen(b, B);

                uint32_t num_a = 0u;
                if (wa.num_groups == 1u && s < kMaxLocalSlotCache) {
                    num_a = slot_num_a[s];
                } else {
                    auto* const blk = block_desc_ptr(run.workspace_base + run.regions.block_desc.offset, s);
                    const uint32_t blk_kind = MemOps::load32(&blk->kind);
                    num_a = (blk_kind == static_cast<uint32_t>(BlockKind::kShared)) ? a_shared : a_routed;
                }

                const uint64_t own_mask =
                    ((b % wa.num_groups) == 0u)
                        ? build_worker_slice_mask(0u, wa.group_size, num_a, b / wa.num_groups)
                        : 0ull;

                for (uint32_t a = 0u; a < num_a; ++a) {
                    if ((own_mask & (uint64_t{1} << a)) != 0ull) continue;
                    const uint64_t act_idx = act_ready_flat_idx(s, a, a_max);
                    auto* const act_sig = signal_ptr(run.workspace_base, run.regions.act_ready, act_idx);
                    if (MemOps::load32(act_sig) != g) {
                        uint32_t miss = 0u;
                        while (MemOps::load32(act_sig) != g) {
                            if (MemOps::load32(local_stop_sig) == ep) return false;
                            if ((miss & 7u) == 0u && any_abort_active<MemOps>(run)) return false;
                            ++miss;
                            MemOps::backoff(32u);
                        }
                    }
                }
            }
        }

        MemOps::barrier_ddr();
        MemOps::store32(signal_ptr(run.workspace_base, run.regions.s_end, 0u), ep);
    }

    return true;
}

}  // namespace deep_gemm::megamoe_pooled::swiglu
