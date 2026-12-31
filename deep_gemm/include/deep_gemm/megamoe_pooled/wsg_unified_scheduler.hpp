#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// The last S AIV dispatches W, S and G. Its scalar loop owns the queues,
// and a 32-lane SIMT poll reports changed worker sequences in two masks.
// Worker rings and completion counters occupy existing g_private lines.
// See kUnified*Line below and the GmmPoolHeader layout assertions.

#include <cstdint>

#include <deep_gemm/megamoe_pooled/common.hpp>

#ifdef __CCE__
#include <simt_api/asc_simt.h>
#endif

namespace deep_gemm::megamoe_pooled {

// Each physical activation slot is reused only after its previous G2
// retires. Logical block numbers may exceed the number of physical slots.
struct ActivationCredits {
    uint32_t retired[kUnifiedMaxBlocks];

    __aicore__ void init(uint32_t count) {
        for (uint32_t i = 0; i < count; ++i) retired[i] = kNone;
    }
    __aicore__ bool available(uint32_t prev, uint32_t count, uint32_t early, bool tail) const {
        return prev == kNone || retired[megamoe_act_ring_slot(prev, 0u, count, early, tail)] == prev;
    }
    __aicore__ void release(uint32_t b, uint32_t count, uint32_t early, bool tail) {
        if (count) retired[megamoe_act_ring_slot(b, 0u, count, early, tail)] = b;
    }
};

// Dispatcher-local FIFO shared by SPSC-1W and unified WSG. A physical slot
// cannot be reused until its G2 retires, so at most B entries can be live.
// [issued, admitted) is in the job pool, [admitted, ready) is waiting.
struct Gmm2ReadyFifo {
    uint8_t slots[kUnifiedMaxBlocks];
    uint32_t issued = 0u;
    uint32_t admitted = 0u;
    uint32_t ready = 0u;
    uint32_t g1_issued = 0u;

    // Observe readiness even when the job pool is full. Break ties in a
    // single poll by expert, then slot. Remove each observed slot exactly once.
    template <typename ActDone>
    __aicore__ void collect(uint32_t& pending, uint64_t blocks[][2], uint32_t w2_ready, ActDone act_done) {
        uint32_t experts = pending & w2_ready;
        while (experts) {
            const uint32_t e = static_cast<uint32_t>(__builtin_ctz(experts));
            experts &= experts - 1u;
            for (uint32_t i = 0u; i < 2u; ++i) {
                uint64_t bits = blocks[e][i];
                while (bits) {
                    const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(bits));
                    bits &= bits - 1ull;
                    const uint32_t s = i * 64u + bit;
                    if (!act_done(s)) continue;
                    blocks[e][i] &= ~(1ull << bit);
                    slots[ready++ % kUnifiedMaxBlocks] = static_cast<uint8_t>(s);
                }
            }
            if (!(blocks[e][0] | blocks[e][1])) pending &= ~(1u << e);
        }
    }

    __aicore__ bool can_admit(bool d_end, uint32_t nblocks) const {
        const bool drain = d_end && g1_issued == nblocks;
        return ready - admitted > (drain ? 0u : kGmm2FifoReserve);
    }
    __aicore__ uint32_t next_slot() const { return slots[admitted % kUnifiedMaxBlocks]; }
    __aicore__ bool is_front(uint32_t s) const { return slots[issued % kUnifiedMaxBlocks] == s; }

    // Called after advancing a job's tile cursor, including Wave-0. Count
    // actual queue assignments in both domains, not staging or retirement.
    template <typename Job>
    __aicore__ void on_push(const Job& job) {
        if (job.next_d0 != job.split_n || job.next_d1 != job.num_tiles) return;
        if (job.layer == 1u) ++g1_issued;
        else if (job.kind == static_cast<uint8_t>(BlockKind::kRouted)) ++issued;
    }
};

// G is the single producer. Each C sender has an independent sequence.
// Both schedulers retire tiles after FIX -> S and DSB_DDR on the AIC.
template <typename MemOps>
struct GmmCompletionPublisher {
    __gm__ uint32_t* done;
    __gm__ uint64_t* bitmap;
    __gm__ uint64_t* ring;
    uint64_t bits[2]{};
    uint64_t shared_sent[2]{};
    uint32_t seq = 0u;

    __aicore__ explicit GmmCompletionPublisher(const RunConfig& cfg)
        : done(signal_ptr(cfg.workspace_base, cfg.regions.g_done, 0u)),
          bitmap(cfg.regions.g_private.bytes >= kGmmDoneBitmapPrivateOffset + kSignalStrideBytes
              ? g_done_bitmap_ptr(cfg.workspace_base, cfg.regions) : nullptr),
          ring(uses_ready_ring(cfg) ? combine_ready_ring_ptr(cfg.workspace_base, cfg.regions) : nullptr) {}

    __aicore__ void enqueue(uint32_t s, uint32_t b, uint32_t valid, uint32_t kind) {
        if (!ring) return;
        if (kind && b == s) {
            // Direct shared Y has no C payload. Its first-generation entry
            // may have been delivered at DEnd before the actual retirement.
            const uint64_t mask = 1ull << (s & 63u);
            if (shared_sent[s >> 6u] & mask) return;
            shared_sent[s >> 6u] |= mask;
        }
        const uint32_t i = seq++ & kCombineReadyRingMask;
        MemOps::store64(ring + i, pack_combine_ready_u64(s, b, valid, kind, seq));
    }

    template <typename Job>
    __aicore__ void complete(const Job& job) {
        const uint32_t s = job.slot;
        MemOps::store32(done + s * (kSignalStrideBytes / sizeof(uint32_t)), job.gen);
        if (bitmap && job.gen == 1u) {
            bits[s >> 6u] |= 1ull << (s & 63u);
            MemOps::store64(bitmap + (s >> 6u), bits[s >> 6u]);
        }
        enqueue(s, job.b, job.valid, job.kind);
    }
};

// -----------------------------------------------------------------------------
// Private unified SPSC line layout inside g_private (128 B per line)
// Verified by static_assert against GmmPoolHeader in gmm_scheduler.hpp.
// -----------------------------------------------------------------------------
inline constexpr uint32_t kUnifiedShutdownLine = 0u;
inline constexpr uint32_t kUnifiedWorkerErrFlagLine = 3u;
inline constexpr uint32_t kUnifiedAbortedWorkersLine = 4u;
inline constexpr uint32_t kUnifiedTailDrainLine = 6u;
inline constexpr uint32_t kUnifiedGDoneLine = 72u;   // 32 lines: 72..103 (after g_done_bitmap at line 7)
inline constexpr uint32_t kUnifiedGRingLine = 104u;  // 32 lines: 104..135
inline constexpr uint32_t kUnifiedWRingLine = 136u;  // 16 lines: 136..151
inline constexpr uint32_t kUnifiedSRingLine = 152u;  // 16 lines: 152..167
inline constexpr uint32_t kUnifiedWDoneLine = 168u;  // 16 lines: 168..183
inline constexpr uint32_t kUnifiedSDoneLine = 184u;  // 16 lines: 184..199

inline constexpr uint32_t kUnifiedRingCap = 8u;
inline constexpr uint32_t kUnifiedRingMask = kUnifiedRingCap - 1u;
inline constexpr uint32_t kUnifiedJobCap = 64u;
inline constexpr uint32_t kUnifiedJobMask = kUnifiedJobCap - 1u;
inline constexpr uint32_t kUnifiedSQCap = 256u;
inline constexpr uint32_t kUnifiedSQMask = kUnifiedSQCap - 1u;
inline constexpr uint32_t kUnifiedGDepth = 3u;
inline constexpr uint32_t kUnifiedSDepth = 2u;

inline constexpr uint32_t kUnifiedGmmLayerShutdown = 3u;

__aicore__ inline __gm__ uint32_t* unified_line_u32(
    uint64_t ws_base, const RegionEntry& g_priv, uint32_t line_idx
) {
    return reinterpret_cast<__gm__ uint32_t*>(
        static_cast<uintptr_t>(ws_base + g_priv.offset + static_cast<uint64_t>(line_idx) * kSignalStrideBytes));
}

__aicore__ inline __gm__ uint64_t* unified_line_u64(
    uint64_t ws_base, const RegionEntry& g_priv, uint32_t line_idx
) {
    return reinterpret_cast<__gm__ uint64_t*>(
        static_cast<uintptr_t>(ws_base + g_priv.offset + static_cast<uint64_t>(line_idx) * kSignalStrideBytes));
}

// Division-free 8-bit non-zero ring epoch in [1..255] matching spsc_1w_epoch8(seq).
__aicore__ inline uint32_t unified_epoch8(uint32_t seq) {
    const uint32_t g = (seq - 1u) >> 3u;
    uint32_t r = (g & 0xffu) + (g >> 8u);
    r = (r & 0xffu) + (r >> 8u);
    if (r == 255u) r = 0u;
    return r + 1u;
}

// -----------------------------------------------------------------------------
// 1-Word 64-bit SPSC payload codecs for W, S, and G
// -----------------------------------------------------------------------------

__aicore__ inline uint64_t unified_pack_g_u64(
    uint32_t slot, uint32_t gen, uint32_t expert, uint32_t first,
    uint32_t valid, uint32_t n_tile, uint32_t layer, uint32_t kind,
    uint32_t flags, uint32_t seq
) {
    const uint64_t exp8 = (expert == kNone) ? 255ull : static_cast<uint64_t>(expert & 0xffu);
    const uint64_t ep8 = static_cast<uint64_t>(unified_epoch8(seq));
    const uint64_t first_field = (first >> 7u) & 0x3ffu;
    return (static_cast<uint64_t>(slot & 0x1ffu)) |
           (static_cast<uint64_t>(gen & 0x7fu) << 9u) |
           (exp8 << 16u) |
           (first_field << 24u) |
           (static_cast<uint64_t>(valid & 0x1ffu) << 34u) |
           (static_cast<uint64_t>(n_tile & 0x7fu) << 43u) |
           (static_cast<uint64_t>(layer & 0x3u) << 50u) |
           (static_cast<uint64_t>(kind & 0x1u) << 52u) |
           (static_cast<uint64_t>(flags & 0x7u) << 53u) |
           (ep8 << 56u);
}

__aicore__ inline uint64_t unified_pack_g_shutdown_u64(uint32_t seq) {
    return (static_cast<uint64_t>(kUnifiedGmmLayerShutdown) << 50u) |
           (static_cast<uint64_t>(unified_epoch8(seq)) << 56u);
}

struct UnifiedWTask {
    uint32_t layer;
    uint32_t expert;
    uint32_t slot;
    uint32_t n_begin;
    uint32_t n_end;
    uint32_t k32_begin;
    uint32_t k32_end;
    uint32_t strip_begin;
    uint32_t strip_end;
    bool flat_strips;
    bool shutdown;
};

__aicore__ inline uint64_t unified_pack_w_u64(
    uint32_t layer, uint32_t expert, uint32_t slot,
    uint32_t n_begin, uint32_t n_end, uint32_t k32_begin, uint32_t k32_end, uint32_t seq
) {
    return (static_cast<uint64_t>(layer & 1u)) |
           (static_cast<uint64_t>(expert & 0x3fu) << 1u) |
           (static_cast<uint64_t>(slot & 0x3fu) << 7u) |
           (static_cast<uint64_t>(n_begin & 0x1fu) << 13u) |
           (static_cast<uint64_t>(n_end & 0x1fu) << 18u) |
           (static_cast<uint64_t>(k32_begin & 0x1ffu) << 23u) |
           (static_cast<uint64_t>(k32_end & 0x1ffu) << 32u) |
           (static_cast<uint64_t>(unified_epoch8(seq)) << 56u);
}

__aicore__ inline uint64_t unified_pack_w_flat_u64(
    uint32_t layer, uint32_t expert, uint32_t slot,
    uint32_t strip_begin, uint32_t strip_end, uint32_t seq
) {
    return (static_cast<uint64_t>(layer & 1u)) |
           (static_cast<uint64_t>(expert & 0x3fu) << 1u) |
           (static_cast<uint64_t>(slot & 0x3fu) << 7u) |
           (static_cast<uint64_t>(strip_begin & 0x1fffu) << 13u) |
           (static_cast<uint64_t>(strip_end & 0x1fffu) << 26u) |
           (1ull << 42u) |
           (static_cast<uint64_t>(unified_epoch8(seq)) << 56u);
}

__aicore__ inline uint64_t unified_pack_w_shutdown_u64(uint32_t seq) {
    return (1ull << 41u) | (static_cast<uint64_t>(unified_epoch8(seq)) << 56u);
}

__aicore__ inline void unified_unpack_w_u64(uint64_t w, UnifiedWTask& out) {
    out.layer = static_cast<uint32_t>(w & 1u);
    out.expert = static_cast<uint32_t>((w >> 1u) & 0x3fu);
    out.slot = static_cast<uint32_t>((w >> 7u) & 0x3fu);
    out.flat_strips = ((w >> 42u) & 1ull) != 0ull;
    if (out.flat_strips) {
        out.strip_begin = static_cast<uint32_t>((w >> 13u) & 0x1fffu);
        out.strip_end = static_cast<uint32_t>((w >> 26u) & 0x1fffu);
        out.n_begin = 0u;
        out.n_end = 0u;
        out.k32_begin = 0u;
        out.k32_end = 0u;
    } else {
        out.n_begin = static_cast<uint32_t>((w >> 13u) & 0x1fu);
        out.n_end = static_cast<uint32_t>((w >> 18u) & 0x1fu);
        out.k32_begin = static_cast<uint32_t>((w >> 23u) & 0x1ffu);
        out.k32_end = static_cast<uint32_t>((w >> 32u) & 0x1ffu);
        out.strip_begin = 0u;
        out.strip_end = 0u;
    }
    out.shutdown = ((w >> 41u) & 1ull) != 0ull;
}

struct UnifiedSTask {
    uint32_t slot;
    uint32_t gen;
    uint32_t valid;
    uint32_t slice_a;
    uint32_t kind;
    bool shutdown;
};

__aicore__ inline uint32_t unified_pack_s_payload32(
    uint32_t slot, uint32_t gen, uint32_t valid, uint32_t slice_a, uint32_t kind
) {
    return (slot & 0x1ffu) |
           ((gen & 0x7fu) << 9u) |
           ((valid & 0x1ffu) << 16u) |
           ((slice_a & 0x3fu) << 25u) |
           ((kind & 1u) << 31u);
}

__aicore__ inline uint64_t unified_pack_s_u64(uint32_t payload32, uint32_t seq) {
    return static_cast<uint64_t>(payload32) | (static_cast<uint64_t>(unified_epoch8(seq)) << 56u);
}

__aicore__ inline uint64_t unified_pack_s_shutdown_u64(uint32_t seq) {
    return (1ull << 32u) | (static_cast<uint64_t>(unified_epoch8(seq)) << 56u);
}

__aicore__ inline void unified_unpack_s_u64(uint64_t w, UnifiedSTask& out) {
    out.slot = static_cast<uint32_t>(w & 0x1ffu);
    out.gen = static_cast<uint32_t>((w >> 9u) & 0x7fu);
    out.valid = static_cast<uint32_t>((w >> 16u) & 0x1ffu);
    out.slice_a = static_cast<uint32_t>((w >> 25u) & 0x3fu);
    out.kind = static_cast<uint32_t>((w >> 31u) & 1u);
    out.shutdown = ((w >> 32u) & 1ull) != 0ull;
}

// Tiny 320-byte UB mailbox owned by vf_wsg_simt_poll (ZERO PIPE_S -> UB writes in hot loop!).
struct alignas(64) UnifiedSimtPollUb {
    uint32_t prev_g[32];   // 128 B: owned & updated exclusively by SIMT VF
    uint32_t prev_ws[32];  // 128 B: [0..15]=W, [16..30]=S
    uint32_t g_chg;        // Changed G lanes bitmask
    uint32_t ws_chg;       // Changed W[0..15] / S[16..30] lanes bitmask
    uint32_t pad[14];
};
static_assert(sizeof(UnifiedSimtPollUb) == 320u);

namespace detail {

#ifdef __CCE__

// 1-shot 32-lane parallel UB zeroing (runs ONCE at epoch start).
__simt_vf__ __aicore__ __launch_bounds__(32) inline void vf_wsg_simt_poll_init(
    __ubuf__ UnifiedSimtPollUb* ub
) {
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
    ub->prev_g[lane] = 0u;
    ub->prev_ws[lane] = 0u;
    if (lane == 0u) {
        ub->g_chg = 0u;
        ub->ws_chg = 0u;
    }
}

// Ultra-compact (< 500 B) 32-lane SIMT change-detector VF:
//   - All parameters arrive in scalar registers (ZERO PIPE_S -> UB writes!)
//   - prev_g / prev_ws stay in SIMT registers across internal spin iterations
//   - Issues ONLY 2 parallel asc_ldcg waves across active lanes (skipping idle lanes)
//   - Returns immediately via 1-cycle asc_ballot the instant ANY of the 64 workers completes!
__simt_vf__ __aicore__ __launch_bounds__(32) inline void vf_wsg_simt_poll(
    uint64_t g_priv,
    uint32_t active_g_mask,
    uint32_t active_ws_mask,
    uint32_t max_spins,
    __ubuf__ UnifiedSimtPollUb* ub
) {
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
    const bool do_g = ((active_g_mask >> lane) & 1u) != 0u;
    const bool do_ws = ((active_ws_mask >> lane) & 1u) != 0u;
    auto* const gd = reinterpret_cast<__gm__ uint32_t*>(
        static_cast<uintptr_t>(g_priv + static_cast<uint64_t>(kUnifiedGDoneLine + lane) * kSignalStrideBytes));
    auto* const wsd = reinterpret_cast<__gm__ uint32_t*>(
        static_cast<uintptr_t>(g_priv + static_cast<uint64_t>(kUnifiedWDoneLine + lane) * kSignalStrideBytes));

    const uint32_t pg = do_g ? ub->prev_g[lane] : 0u;
    const uint32_t pws = do_ws ? ub->prev_ws[lane] : 0u;

    uint32_t g_chg = 0u;
    uint32_t ws_chg = 0u;
    for (uint32_t sp = 0u; sp < max_spins; ++sp) {
        uint32_t gc = pg;
        bool g_ok = false;
        if (do_g) {
            gc = asc_ldcg(gd);
            g_ok = (gc > pg);
        }
        g_chg = asc_ballot(g_ok);

        uint32_t wsc = pws;
        bool ws_ok = false;
        if (do_ws) {
            wsc = asc_ldcg(wsd);
            ws_ok = (wsc > pws);
        }
        ws_chg = asc_ballot(ws_ok);

        if ((g_chg | ws_chg) != 0u) {
            if (g_ok) ub->prev_g[lane] = gc;
            if (ws_ok) ub->prev_ws[lane] = wsc;
            break;
        }
    }
    if (lane == 0u) {
        ub->g_chg = g_chg;
        ub->ws_chg = ws_chg;
    }
}

#endif  // __CCE__

struct UnifiedGJob {
    uint32_t slot;
    uint32_t gen;
    uint32_t b;
    uint32_t expert;
    uint32_t first;
    uint32_t valid;
    uint8_t layer;
    uint8_t kind;
    uint8_t flags;
    uint8_t active;
    uint16_t num_tiles;
    uint16_t split_n;
    uint16_t next_d0;
    uint16_t next_d1;
    uint16_t done_tiles;
};

__aicore__ inline void u3_mset(uint64_t m[2], uint32_t s) { m[s >> 6u] |= (1ull << (s & 63u)); }
__aicore__ inline void u3_mclr(uint64_t m[2], uint32_t s) { m[s >> 6u] &= ~(1ull << (s & 63u)); }
__aicore__ inline uint32_t u3_mpop(const uint64_t m[2]) {
    return static_cast<uint32_t>(__builtin_popcountll(m[0]) + __builtin_popcountll(m[1]));
}
__aicore__ inline uint32_t u3_mfirst(const uint64_t m[2]) {
    if (m[0] != 0ull) return static_cast<uint32_t>(__builtin_ctzll(m[0]));
    if (m[1] != 0ull) return 64u + static_cast<uint32_t>(__builtin_ctzll(m[1]));
    return 0xffffffffu;
}

}  // namespace detail

template <typename MemOps>
__attribute__((noinline)) __aicore__ void run_unified_wsg_dispatcher(
    const RunConfig& cfg, uint32_t ns_work
) {
#ifdef __CCE__
    if ASCEND_IS_AIC {
        return;
    }
#endif
    const uint64_t ws_base = cfg.workspace_base;
    const uint64_t g_priv = ws_base + cfg.regions.g_private.offset;
    const uint64_t base_plan_ready = ws_base + cfg.regions.plan_ready.offset;
    const uint64_t base_x_ready = ws_base + cfg.regions.x_ready.offset;
    const uint64_t base_block_desc = ws_base + cfg.regions.block_desc.offset;
    const uint64_t base_ec = ws_base + cfg.regions.expert_block_count.offset;
    const uint64_t base_d_end = ws_base + cfg.regions.d_end.offset;
    const uint64_t base_nblocks = ws_base + cfg.regions.nblocks.offset;
    const uint64_t base_w1_ready = ws_base + cfg.regions.w1_ready.offset;
    const uint64_t base_w2_ready = ws_base + cfg.regions.w2_ready.offset;
    const uint64_t base_w1_free = ws_base + cfg.regions.w1_free.offset;
    const uint64_t base_w2_free = ws_base + cfg.regions.w2_free.offset;
    GmmCompletionPublisher<MemOps> completion(cfg);
    const uint64_t base_w_end = ws_base + cfg.regions.w_end.offset;
    const uint64_t base_s_end = ws_base + cfg.regions.s_end.offset;
    const uint64_t base_g_end = ws_base + cfg.regions.g_end.offset;
    const uint64_t base_local_stop = ws_base + cfg.regions.local_stop.offset;

    auto sig_ptr = [](uint64_t base, uint32_t idx) __aicore__ -> __gm__ uint32_t* {
        return reinterpret_cast<__gm__ uint32_t*>(
            static_cast<uintptr_t>(base + static_cast<uint64_t>(idx) * kSignalStrideBytes));
    };
    auto bdesc_u64 = [base_block_desc](uint32_t s) __aicore__ -> const __gm__ uint64_t* {
        return reinterpret_cast<const __gm__ uint64_t*>(
            static_cast<uintptr_t>(base_block_desc + static_cast<uint64_t>(s) * kBlockDescStrideBytes));
    };
    auto ec_ptr = [base_ec](uint32_t e) __aicore__ -> __gm__ ExpertBlockCountSlot* {
        return reinterpret_cast<__gm__ ExpertBlockCountSlot*>(
            static_cast<uintptr_t>(base_ec + static_cast<uint64_t>(e) * kExpertCountStrideBytes));
    };
    auto g_ring_ptr = [g_priv](uint32_t w) __aicore__ -> __gm__ uint64_t* {
        return reinterpret_cast<__gm__ uint64_t*>(
            static_cast<uintptr_t>(g_priv + static_cast<uint64_t>(kUnifiedGRingLine + w) * kSignalStrideBytes));
    };
    auto w_ring_ptr = [g_priv](uint32_t w) __aicore__ -> __gm__ uint64_t* {
        return reinterpret_cast<__gm__ uint64_t*>(
            static_cast<uintptr_t>(g_priv + static_cast<uint64_t>(kUnifiedWRingLine + w) * kSignalStrideBytes));
    };
    auto s_ring_ptr = [g_priv](uint32_t s) __aicore__ -> __gm__ uint64_t* {
        return reinterpret_cast<__gm__ uint64_t*>(
            static_cast<uintptr_t>(g_priv + static_cast<uint64_t>(kUnifiedSRingLine + s) * kSignalStrideBytes));
    };

    const uint32_t ep = cfg.epoch;
    const uint32_t B = cfg.shape.num_block_slots;
    const uint32_t L = cfg.shape.local_experts();
    const uint32_t H = cfg.shape.hidden;
    const uint32_t I = cfg.shape.intermediate_hidden;
    const uint32_t A_routed = cfg.shape.a_routed();
    const uint32_t A_shared = cfg.shape.a_shared();
    const uint32_t O = cfg.shape.num_z_slices();
    const uint32_t ng = cfg.pool_map.pool_size[static_cast<uint32_t>(PoolId::kG)];
    const uint32_t nw = cfg.pool_map.pool_size[static_cast<uint32_t>(PoolId::kW)];
    const uint32_t w_ring = wpool_ring_slots(cfg.reserved);

    // Unified W mode:
    //   - w_flat_dom (w_pace_flags bit 4 or w_pace_period_cyc != 0): ALL 16 W AIVs active in
    //     parallel on Die-local 1D flat (N * K32) contiguous strips in W1[e]->W2[e] order,
    //     combining full K160 chunk efficiency + 14 GB/s BIU-safe pacing + ~17 us fastE0 W1[0]!
    //   - Fallback (rot8 / legacy): 8 balanced chains across K32 with w_gran = 32 (1 hop/expert).
    const bool w_flat_dom = ((cfg.w_pace_flags & 16u) != 0u) || (cfg.w_pace_period_cyc != 0u);
    const bool fast_sched = ((cfg.w_pace_flags & 64u) != 0u);
    const bool fixed_fifo = (cfg.w_pace_flags & kWsgPaceFlagGmm2Fifo) != 0u;
    const bool tail_shared_g2 = ((cfg.w_pace_flags & 1024u) != 0u);
    const uint32_t g_depth = fast_sched ? 4u : kUnifiedGDepth;
    const uint32_t act_ring_slots = cfg.act_ring_slots;
    const uint32_t early_sh_cnt = compute_early_shared_blocks(
        cfg.shape.num_shared_experts, cfg.shape.num_tokens, cfg.shape.num_block_slots);
    const bool rot_en = (cfg.flags & (1u << 16u)) != 0u;
    const uint32_t raw_gran = (cfg.flags >> 17u) & 0xfu;
    const uint32_t w_gran = (rot_en && raw_gran >= 3u) ? raw_gran : 32u;
    const uint32_t active_per_dom = (!rot_en || ((cfg.flags & (1u << 21u)) != 0u)) ? 4u : 2u;
    const bool w_alt_single = (w_flat_dom && ((cfg.w_pace_flags & 512u) == 0u)) || ((cfg.reserved & 16u) != 0u);
    const bool w_dyn_ring = w_flat_dom && (w_ring != 0u) && ((cfg.w_pace_flags & 512u) == 0u);
    const bool parity_alt = (cfg.reserved & 524288u) != 0u;
    const bool enable_safe_w_drop = (cfg.reserved & 67108864u) != 0u;
    const bool want_w_half_n = (cfg.reserved & 131072u) != 0u;
    const bool defer_shared_gmm2_tail =
        ((cfg.flags & kFlagGmmDirectSharedAtomicY) != 0u) &&
        cfg.shape.num_shared_experts == 1u &&
        !cfg.output_is_fp32 && !cfg.enable_rms_norm && cfg.output_y != 0u;
    const bool early_pool_w_reduce =
        defer_shared_gmm2_tail && ((cfg.flags & kFlagEarlyPoolWReduce) != 0u);

    // --- Step 0 (t ~ 10-11 us): Ultra-Fast Cold-Start Wave 0 for all 32 AICs FIRST! ---
    uint8_t g_dom[kUnifiedMaxG];
    uint32_t dom_cnt_g[2] = {0u, 0u};
    for (uint32_t phys = 0u; phys < kMaxAICores; ++phys) {
        if (cfg.pool_map.aic_pool[phys] != static_cast<uint32_t>(PoolId::kG)) continue;
        const uint32_t lid = cfg.pool_map.aic_local_id[phys];
        if (lid >= ng || lid >= kUnifiedMaxG) continue;
        const uint32_t d = phys / kNumAICoresPerDomain;
        g_dom[lid] = static_cast<uint8_t>(d < 2u ? d : 0u);
        ++dom_cnt_g[g_dom[lid]];
    }
    const bool dual_half_g = (dom_cnt_g[0] > 0u && dom_cnt_g[1] > 0u);
    const bool strict_all = dual_half_g && ((cfg.reserved & 262144u) != 0u);
    const bool strict_routed = dual_half_g && !strict_all && ((cfg.reserved & 1048576u) != 0u);
    const bool soft_tail = (strict_all || strict_routed) && ((cfg.reserved & 2097152u) != 0u);

    uint32_t blk_b[kUnifiedMaxBlocks];
    uint32_t blk_first[kUnifiedMaxBlocks];
    uint32_t blk_gen[kUnifiedMaxBlocks];
    uint16_t blk_expert[kUnifiedMaxBlocks];
    uint16_t blk_valid[kUnifiedMaxBlocks];
    uint16_t blk_s_rem[kUnifiedMaxBlocks];
    uint8_t blk_kind[kUnifiedMaxBlocks];
    uint8_t blk_phase[kUnifiedMaxBlocks];

    detail::UnifiedGJob jobs[kUnifiedJobCap];
    uint32_t job_tail = 0u;
    uint32_t cur_d0_q = 0u;
    uint32_t cur_d1_q = 0u;

    uint32_t g_tail[kUnifiedMaxG];
    uint32_t g_done[kUnifiedMaxG];
    uint16_t g_slot_job[kUnifiedMaxG][kUnifiedRingCap];
    uint16_t g_slot_ntile[kUnifiedMaxG][kUnifiedRingCap];
    uint8_t g_last_layer[kUnifiedMaxG];
    uint16_t g_last_slot[kUnifiedMaxG];
    for (uint32_t w = 0u; w < ng; ++w) {
        g_tail[w] = 0u;
        g_done[w] = 0u;
        g_last_layer[w] = 0u;
        g_last_slot[w] = 0xffffu;
    }

    uint32_t g_need_mask = (ng >= 32u) ? 0xffffffffu : ((1u << ng) - 1u);
    uint32_t g_active_mask = 0u;
    uint32_t g_shutdown_sent_mask = 0u;
    uint32_t discovered = 0u;
    uint32_t gmm1_staged_blocks = 0u;
    Gmm2ReadyFifo fifo;
    uint32_t inflight_g_jobs = 0u;
    uint32_t unissued_d0 = 0u;
    uint32_t unissued_d1 = 0u;
    uint32_t next_b_slot = 0u;
    uint32_t next_b_gen = 1u;
    // Reserve a queue entry before accepting each G1 slice. A single
    // budget covers either domain, even with all S workers on one die.
    uint32_t s_reserved = 0u;
    uint32_t s_rem_blocks = 0u;

    uint64_t wait_x_mask[2] = {0ull, 0ull};
    uint64_t sh_g1_mask[2] = {0ull, 0ull};
    uint64_t sh_g2_mask[2] = {0ull, 0ull};
    ActivationCredits credits;
    credits.init(act_ring_slots);
    uint64_t rt_g1_exp[kUnifiedMaxExperts][2];
    uint64_t rt_g2_exp[kUnifiedMaxExperts][2];
    uint32_t rt_g1_exp_mask = 0u;
    uint32_t rt_g2_exp_mask = 0u;
    for (uint32_t e = 0u; e < L; ++e) {
        rt_g1_exp[e][0] = 0ull; rt_g1_exp[e][1] = 0ull;
        rt_g2_exp[e][0] = 0ull; rt_g2_exp[e][1] = 0ull;
    }

    const bool stop_early = (MemOps::load32(sig_ptr(base_local_stop, 0u)) == ep);
    // Immediate Wave-0 SharedGMM1 probe + 32-AIC push BEFORE any W/S/B/VF setup!
    uint32_t w0_init_end = 0u;
    if (!stop_early) {
        const uint32_t max_w0 = (B < 4u) ? B : 4u;
        uint32_t w0_n = 0u;
        for (uint32_t s = 0u; s < max_w0; ++s) {
            if (MemOps::load32(sig_ptr(base_plan_ready, s)) == 1u &&
                MemOps::load32(sig_ptr(base_x_ready, s)) == 1u) {
                ++w0_n;
            } else {
                break;
            }
        }
        if (w0_n > 0u) {
            MemOps::barrier_ddr();
            w0_init_end = w0_n;
            for (uint32_t s = 0u; s < w0_n; ++s) {
                const __gm__ uint64_t* bd = bdesc_u64(s);
                const uint64_t w0 = MemOps::load64(bd + 0u);
                const uint64_t w1 = MemOps::load64(bd + 1u);
                const uint64_t w2 = MemOps::load64(bd + 2u);
                blk_gen[s] = 1u;
                blk_b[s] = static_cast<uint32_t>(w0 >> 32u);
                blk_kind[s] = static_cast<uint8_t>(static_cast<uint32_t>(w1));
                blk_expert[s] = static_cast<uint16_t>(static_cast<uint32_t>(w1 >> 32u));
                blk_first[s] = static_cast<uint32_t>(w2);
                blk_valid[s] = static_cast<uint16_t>(static_cast<uint32_t>(w2 >> 32u));
                if (blk_kind[s] == static_cast<uint8_t>(BlockKind::kShared)) {
                    const uint32_t num_tiles = A_shared;
                    const uint32_t split_n =
                        dual_half_g ? half_domain_split_n(num_tiles, blk_b[s], parity_alt)
                                    : (dom_cnt_g[0] > 0u ? num_tiles : 0u);
                    auto& jb = jobs[job_tail];
                    jb.slot = s; jb.gen = 1u; jb.b = blk_b[s]; jb.expert = kNone;
                    jb.first = blk_first[s]; jb.valid = blk_valid[s];
                    jb.layer = 1u; jb.kind = static_cast<uint8_t>(BlockKind::kShared);
                    jb.flags = 0u; jb.active = 1u;
                    jb.num_tiles = static_cast<uint16_t>(num_tiles);
                    jb.split_n = static_cast<uint16_t>(split_n);
                    jb.next_d0 = 0u; jb.next_d1 = static_cast<uint16_t>(split_n);
                    jb.done_tiles = 0u;
                    ++job_tail;
                    ++inflight_g_jobs;
                    unissued_d0 += split_n;
                    unissued_d1 += (num_tiles - split_n);
                    blk_phase[s] = 3u;
                    ++gmm1_staged_blocks;
                    if (ns_work > 0u) {
                        blk_s_rem[s] = static_cast<uint16_t>(num_tiles);
                        ++s_rem_blocks;
                        s_reserved += num_tiles;
                    } else {
                        blk_s_rem[s] = 0u;
                    }
                } else {
                    blk_phase[s] = 2u;
                    const uint32_t e = blk_expert[s];
                    detail::u3_mset(rt_g1_exp[e], s);
                    rt_g1_exp_mask |= (1u << e);
                }
            }
            discovered = w0_n;
            next_b_slot = w0_n % B;
            next_b_gen = 1u + (w0_n / B);

            // Push 1 tile immediately to every AIC so all 32 AICs start at t ~ 10-11 us!
            if (job_tail > 0u) {
                const bool w0_can_steal = !strict_all;
                for (uint32_t w = 0u; w < ng; ++w) {
                    uint32_t dom = g_dom[w];
                    uint32_t& cq = (dom == 0u) ? cur_d0_q : cur_d1_q;
                    while (cq < job_tail) {
                        const auto& jb = jobs[cq];
                        if ((dom == 0u) ? (jb.next_d0 < jb.split_n) : (jb.next_d1 < jb.num_tiles)) break;
                        ++cq;
                    }
                    uint32_t pick_q = cq;
                    if (pick_q >= job_tail && w0_can_steal) {
                        dom ^= 1u;
                        uint32_t& oq = (dom == 0u) ? cur_d0_q : cur_d1_q;
                        while (oq < job_tail) {
                            const auto& jb = jobs[oq];
                            if ((dom == 0u) ? (jb.next_d0 < jb.split_n) : (jb.next_d1 < jb.num_tiles)) break;
                            ++oq;
                        }
                        pick_q = oq;
                    }
                    if (pick_q < job_tail) {
                        auto& jb = jobs[pick_q];
                        const uint32_t n_tile = (dom == 0u) ? jb.next_d0++ : jb.next_d1++;
                        if (fixed_fifo) fifo.on_push(jb);
                        if (dom == 0u && unissued_d0 > 0u) --unissued_d0;
                        if (dom == 1u && unissued_d1 > 0u) --unissued_d1;
                        const uint32_t tflags = (dom != g_dom[w]) ? 2u : 0u;
                        g_tail[w] = 1u;
                        g_slot_job[w][0] = static_cast<uint16_t>(pick_q);
                        g_slot_ntile[w][0] = static_cast<uint16_t>(n_tile);
                        g_last_layer[w] = 1u;
                        g_last_slot[w] = static_cast<uint16_t>(jb.slot);
                        g_active_mask |= (1u << w);
                        MemOps::store64(&g_ring_ptr(w)[0],
                                        unified_pack_g_u64(jb.slot, 1u, kNone, jb.first, jb.valid,
                                                           n_tile, 1u, static_cast<uint32_t>(BlockKind::kShared),
                                                           tflags, 1u));
                    }
                }
            }
        }
    }

#ifdef __CCE__
    alignas(64) __ubuf__ uint8_t ub_poll_buf[sizeof(UnifiedSimtPollUb)];
    auto* ub_poll = reinterpret_cast<__ubuf__ UnifiedSimtPollUb*>(ub_poll_buf);
    asc_vf_call<detail::vf_wsg_simt_poll_init>(cce::dim3(32u), ub_poll);
#endif

    // --- Step 1 (t ~ 12 us): Resolve W/S domains & IMMEDIATELY launch W1[0] while 32 AICs compute Wave-0! ---
    uint32_t dom_cnt_s[2] = {0u, 0u};
    uint32_t s_dom_mask[2] = {0u, 0u};
    uint8_t dom_w[2][kUnifiedMaxW];
    uint32_t dom_w_cnt[2] = {0u, 0u};
    constexpr uint32_t kDom0AivLim = 2u * kNumAICoresPerDomain;
    for (uint32_t phys = 0u; phys < kMaxAIVCores; ++phys) {
        const uint32_t p = cfg.pool_map.aiv_pool[phys];
        if (p == static_cast<uint32_t>(PoolId::kS)) {
            const uint32_t lid = cfg.pool_map.aiv_local_id[phys];
            if (lid < ns_work && lid < kUnifiedMaxS) {
                const uint32_t d = (phys < kDom0AivLim) ? 0u : 1u;
                s_dom_mask[d] |= (1u << lid);
                ++dom_cnt_s[d];
            }
        } else if (p == static_cast<uint32_t>(PoolId::kW)) {
            const uint32_t lid = cfg.pool_map.aiv_local_id[phys];
            if (lid < nw && lid < kUnifiedMaxW) {
                const uint32_t d = (phys < kDom0AivLim) ? 0u : 1u;
                dom_w[d][dom_w_cnt[d]++] = static_cast<uint8_t>(lid);
            }
        }
    }

    uint8_t w_chain_len[kUnifiedMaxW] = {};
    uint8_t w_chain_lid[kUnifiedMaxW][4];
    uint32_t w_active_chains = 0u;
    uint16_t w_flat_sb[2][2][kUnifiedMaxW];
    uint16_t w_flat_se[2][2][kUnifiedMaxW];
    uint16_t w_k32_begin[2][2][8];
    uint16_t w_k32_end[2][2][8];

    if (w_flat_dom && nw > 0u) {
        // 1D flat (N * K32) Die-local strip mode: ALL nw W AIVs active concurrently!
        const bool has_two_w_doms = want_w_half_n && (dom_w_cnt[0] > 0u && dom_w_cnt[1] > 0u);
        uint8_t cid_dom[kUnifiedMaxW];
        uint8_t cid_sub[kUnifiedMaxW];
        uint32_t cid_dom_cnt[kUnifiedMaxW];
        if (has_two_w_doms) {
            uint32_t c = 0u;
            for (uint32_t d = 0u; d < 2u; ++d) {
                for (uint32_t i = 0u; i < dom_w_cnt[d] && c < kUnifiedMaxW; ++i, ++c) {
                    w_chain_lid[c][0] = dom_w[d][i];
                    w_chain_len[c] = 1u;
                    cid_dom[c] = static_cast<uint8_t>(d);
                    cid_sub[c] = static_cast<uint8_t>(i);
                    cid_dom_cnt[c] = dom_w_cnt[d];
                }
            }
            w_active_chains = c;
        } else {
            w_active_chains = nw;
            for (uint32_t lid = 0u; lid < nw; ++lid) {
                w_chain_lid[lid][0] = static_cast<uint8_t>(lid);
                w_chain_len[lid] = 1u;
                cid_dom[lid] = 0u;
                cid_sub[lid] = static_cast<uint8_t>(lid);
                cid_dom_cnt[lid] = nw;
            }
        }
        for (uint32_t ly = 0u; ly < 2u; ++ly) {
            const uint32_t num_k32 = ((ly == 0u) ? H : I) / kMxGroupSize;
            const uint32_t nb = (ly == 0u) ? A_routed : O;
            for (uint32_t ep_par = 0u; ep_par < 2u; ++ep_par) {
                const uint32_t split = has_two_w_doms ? half_domain_split_n(nb, ep_par, parity_alt) : nb;
                for (uint32_t cid = 0u; cid < w_active_chains; ++cid) {
                    const uint32_t n0 = (has_two_w_doms && cid_dom[cid] == 1u) ? split : 0u;
                    const uint32_t n1 = (has_two_w_doms && cid_dom[cid] == 0u) ? split : nb;
                    const uint32_t tot = (n1 - n0) * num_k32;
                    const uint32_t base = n0 * num_k32;
                    const uint32_t sub = cid_sub[cid];
                    const uint32_t dcnt = cid_dom_cnt[cid];
                    if ((dcnt & (dcnt - 1u)) == 0u) {
                        const uint32_t sh = static_cast<uint32_t>(__builtin_ctz(dcnt));
                        w_flat_sb[ly][ep_par][cid] = static_cast<uint16_t>(base + ((tot * sub) >> sh));
                        w_flat_se[ly][ep_par][cid] = static_cast<uint16_t>(base + ((tot * (sub + 1u)) >> sh));
                    } else {
                        w_flat_sb[ly][ep_par][cid] = static_cast<uint16_t>(base + (tot * sub) / dcnt);
                        w_flat_se[ly][ep_par][cid] = static_cast<uint16_t>(base + (tot * (sub + 1u)) / dcnt);
                    }
                }
            }
        }
    } else if (dom_w_cnt[0] > 0u && dom_w_cnt[1] > 0u) {
        const uint32_t c0 = active_per_dom < dom_w_cnt[0] ? active_per_dom : dom_w_cnt[0];
        const uint32_t c1 = active_per_dom < dom_w_cnt[1] ? active_per_dom : dom_w_cnt[1];
        const uint32_t c_half = c0 < c1 ? c0 : c1;
        w_active_chains = 2u * c_half;
        for (uint32_t d = 0u; d < 2u; ++d) {
            for (uint32_t i = 0u; i < dom_w_cnt[d]; ++i) {
                const uint32_t cid = d * c_half + (i % c_half);
                const uint32_t pos = w_chain_len[cid];
                if (pos < 4u) {
                    w_chain_lid[cid][pos] = dom_w[d][i];
                    w_chain_len[cid] = static_cast<uint8_t>(pos + 1u);
                }
            }
        }
    } else if (nw > 0u) {
        const uint32_t nc = (2u * active_per_dom < nw) ? (2u * active_per_dom) : nw;
        w_active_chains = nc;
        for (uint32_t lid = 0u; lid < nw; ++lid) {
            const uint32_t cid = lid % nc;
            const uint32_t pos = w_chain_len[cid];
            if (pos < 4u) {
                w_chain_lid[cid][pos] = static_cast<uint8_t>(lid);
                w_chain_len[cid] = static_cast<uint8_t>(pos + 1u);
            }
        }
    }

    if (!w_flat_dom && w_active_chains > 0u) {
        for (uint32_t ly = 0u; ly < 2u; ++ly) {
            const uint32_t K = (ly == 0u) ? H : I;
            const uint32_t total_k32 = K / kMxGroupSize;
            const bool rev_even = ((total_k32 % w_active_chains) != 0u);
            const uint32_t base_k = total_k32 / w_active_chains;
            const uint32_t rem_k = total_k32 % w_active_chains;
            for (uint32_t ep_par = 0u; ep_par < 2u; ++ep_par) {
                for (uint32_t cid = 0u; cid < w_active_chains; ++cid) {
                    const uint32_t sid = (rev_even && (ep_par == 0u)) ? (w_active_chains - 1u - cid) : cid;
                    const uint32_t kb = sid * base_k + (sid < rem_k ? sid : rem_k);
                    const uint32_t ke = kb + base_k + (sid < rem_k ? 1u : 0u);
                    w_k32_begin[ly][ep_par][cid] = static_cast<uint16_t>(kb);
                    w_k32_end[ly][ep_par][cid] = static_cast<uint16_t>(ke);
                }
            }
        }
    }

    uint32_t w_tail[kUnifiedMaxW];
    uint32_t w_done[kUnifiedMaxW];
    uint8_t w_slot_task[kUnifiedMaxW][kUnifiedRingCap];
    uint8_t w_slot_chain[kUnifiedMaxW][kUnifiedRingCap];
    for (uint32_t w = 0u; w < nw; ++w) {
        w_tail[w] = 0u;
        w_done[w] = 0u;
    }
    uint8_t w_chain_pos[kUnifiedMaxW] = {};
    uint8_t w_chain_task[kUnifiedMaxW] = {};
    uint8_t w_chain_step[kUnifiedMaxW] = {};
    uint8_t w_chain_inflight[kUnifiedMaxW] = {};
    uint8_t w_chain_next_e[2][kUnifiedMaxW] = {};
    uint32_t w_free_chains = (w_active_chains >= 32u) ? 0xffffffffu : ((1u << w_active_chains) - 1u);
    uint32_t ws_active_mask = 0u;

    const uint32_t w_depth = w_flat_dom ? 4u : 1u;
    const uint32_t total_w_tasks = kWeightLayers * L;
    // Immediately push W1[0] right after Wave-0 G push (t ~ 12 us)! Under w_flat_dom + fastE0,
    // ALL 16 W AIVs expand W1[0] unthrottled (~17 us -> ready at t ~ 29 us, BEFORE Wave-0 ends!),
    // and push_w_tasks() immediately pre-queues up to w_depth=4 tasks per W worker so W workers
    // NEVER stop-and-wait on the dispatcher between experts!
    if (!stop_early && total_w_tasks > 0u && w_active_chains > 0u) {
        bool e0_known_empty = false;
        if (MemOps::load32(&ec_ptr(0u)->ready_epoch) == ep) {
            MemOps::barrier_ddr();
            e0_known_empty = (MemOps::load32(&ec_ptr(0u)->count) == 0u);
        }
        if (!e0_known_empty) {
            const uint32_t nb0 = A_routed;
            const uint32_t steps0 = w_flat_dom ? 1u : ((nb0 + w_gran - 1u) / w_gran);
            const uint32_t n_end0 = (w_gran < nb0) ? w_gran : nb0;
            for (uint32_t cid = 0u; cid < w_active_chains; ++cid) {
                const uint32_t wid = w_chain_lid[cid][0];
                const uint32_t clen = w_chain_len[cid];
                w_chain_pos[cid] = static_cast<uint8_t>((1u < clen) ? 1u : 0u);
                if (1u < steps0) {
                    w_chain_step[cid] = 1u;
                } else {
                    w_chain_step[cid] = 0u;
                    w_chain_task[cid] = 1u;
                    w_chain_next_e[0][cid] = 1u;
                }
                w_tail[wid] = 1u;
                w_slot_task[wid][0] = 0u;
                w_slot_chain[wid][0] = static_cast<uint8_t>(cid);
                w_chain_inflight[cid] = 1u;
                if (1u >= w_depth) w_free_chains &= ~(1u << cid);
                ws_active_mask |= (1u << wid);
                if (w_flat_dom) {
                    MemOps::store64(&w_ring_ptr(wid)[0],
                                    unified_pack_w_flat_u64(0u, 0u, 0u,
                                                            w_flat_sb[0][0][cid], w_flat_se[0][0][cid], 1u));
                } else {
                    MemOps::store64(&w_ring_ptr(wid)[0],
                                    unified_pack_w_u64(0u, 0u, 0u, 0u, n_end0,
                                                       w_k32_begin[0][0][cid], w_k32_end[0][0][cid], 1u));
                }
            }
        }
    }

    for (uint32_t s = w0_init_end; s < B; ++s) {
        blk_gen[s] = 1u;
        blk_phase[s] = 0u;
    }

    uint32_t ec_unk_mask = (L >= 32u) ? 0xffffffffu : ((1u << L) - 1u);
    uint32_t exp_total_blks[kUnifiedMaxExperts];
    uint32_t exp_w1_disp[kUnifiedMaxExperts];
    uint32_t exp_w2_disp[kUnifiedMaxExperts];
    uint32_t exp_w1_ret[kUnifiedMaxExperts];
    uint32_t exp_w2_ret[kUnifiedMaxExperts];
    static constexpr uint32_t kUnifiedMaxNTile = 16u;
    static constexpr uint32_t kUnifiedNtExpCap = 8u;
    uint8_t exp_nt_iss[2][kUnifiedNtExpCap][kUnifiedMaxNTile];
    uint8_t exp_nt_ret[2][kUnifiedNtExpCap][kUnifiedMaxNTile];
    const uint32_t max_nt = (A_routed > O ? A_routed : O);
    const uint32_t nt_lim = (max_nt < kUnifiedMaxNTile) ? max_nt : kUnifiedMaxNTile;
    for (uint32_t e = 0u; e < L; ++e) {
        exp_total_blks[e] = 0u;
        exp_w1_disp[e] = 0u;
        exp_w2_disp[e] = 0u;
        exp_w1_ret[e] = 0u;
        exp_w2_ret[e] = 0u;
        if (fast_sched && e < kUnifiedNtExpCap) {
            for (uint32_t nt = 0u; nt < nt_lim; ++nt) {
                exp_nt_iss[0][e][nt] = 0u;
                exp_nt_iss[1][e][nt] = 0u;
                exp_nt_ret[0][e][nt] = 0u;
                exp_nt_ret[1][e][nt] = 0u;
            }
        }
    }
    uint32_t w1_ready_mask = 0u;
    uint32_t w2_ready_mask = 0u;
    uint32_t w1_free_mask = 0u;
    uint32_t w2_free_mask = 0u;

    uint8_t w_task_layer[32];
    uint8_t w_task_expert[32];
    uint8_t w_task_slot[32];
    uint8_t w_task_nblocks[32];
    uint8_t w_task_steps[32];
    uint16_t w_task_rem[32];
    for (uint32_t t = 0u; t < total_w_tasks; ++t) {
        uint32_t ly = 0u, ex = 0u;
        decode_weight_task(t, L, w_alt_single, fixed_fifo && !w_dyn_ring ? w_ring : 0u, ly, ex);
        const uint32_t nb = (ly == 0u) ? A_routed : O;
        const uint32_t steps = w_flat_dom ? 1u : ((nb + w_gran - 1u) / w_gran);
        w_task_layer[t] = static_cast<uint8_t>(ly);
        w_task_expert[t] = static_cast<uint8_t>(ex);
        w_task_slot[t] = static_cast<uint8_t>((w_ring != 0u) ? (ex % w_ring) : ex);
        w_task_nblocks[t] = static_cast<uint8_t>(nb);
        w_task_steps[t] = static_cast<uint8_t>(steps);
        w_task_rem[t] = static_cast<uint16_t>(w_active_chains * steps);
    }

    uint32_t s_q[2][kUnifiedSQCap];
    uint32_t s_q_head[2] = {0u, 0u};
    uint32_t s_q_tail[2] = {0u, 0u};

    uint32_t s_tail[kUnifiedMaxS];
    uint32_t s_done[kUnifiedMaxS];
    uint16_t s_slot_blk[kUnifiedMaxS][kUnifiedRingCap];
    for (uint32_t s = 0u; s < ns_work; ++s) {
        s_tail[s] = 0u;
        s_done[s] = 0u;
    }

    uint32_t s_need_mask = (ns_work >= 32u) ? 0xffffffffu : ((1u << ns_work) - 1u);
    uint32_t s_idle_mask = s_need_mask;

    uint32_t w_done_tasks = 0u;
    bool w_end_pub = false;
    bool w_shut_sent = false;
    bool s_end_pub = false;
    bool s_shut_sent = false;
    uint32_t s_active_slices = 0u;
    uint32_t d_end_seen = 0u;
    uint32_t nblocks = 0u;
    uint32_t completed_blocks = 0u;
    bool gmm2_burst = false;
    bool tail_drain_pub = false;
    bool sh_tail_open = false;
    bool aborted = false;

    if (total_w_tasks == 0u || nw == 0u) {
        w_done_tasks = total_w_tasks;
        if (nw > 0u) {
            MemOps::store32(sig_ptr(base_w_end, 0u), ep);
            w_end_pub = true;
        }
    }

    auto complete_w_task = [&](uint32_t t) __aicore__ {
        const uint32_t ly = w_task_layer[t];
        const uint32_t ex = w_task_expert[t];
        const uint32_t bit = 1u << ex;
        if (ly == 0u) {
            if ((w1_ready_mask & bit) == 0u) {
                w1_ready_mask |= bit;
                MemOps::store32(sig_ptr(base_w1_ready, ex), 1u);
            }
        } else {
            if ((w2_ready_mask & bit) == 0u) {
                w2_ready_mask |= bit;
                MemOps::store32(sig_ptr(base_w2_ready, ex), 1u);
            }
        }
        ++w_done_tasks;
        if (w_done_tasks >= total_w_tasks && !w_end_pub) {
            w_end_pub = true;
            MemOps::store32(sig_ptr(base_w_end, 0u), ep);
        }
    };

    auto push_w_tasks = [&]() __aicore__ -> bool {
        if (w_end_pub) {
            if (!w_shut_sent && nw > 0u) {
                w_shut_sent = true;
                for (uint32_t wid = 0u; wid < nw; ++wid) {
                    const uint32_t seq = w_tail[wid] + 1u;
                    w_tail[wid] = seq;
                    MemOps::store64(&w_ring_ptr(wid)[(seq - 1u) & kUnifiedRingMask],
                                    unified_pack_w_shutdown_u64(seq));
                }
                return true;
            }
            return false;
        }
        if (w_free_chains == 0u) return false;
        bool pushed = false;
        uint32_t fc = w_free_chains;
        while (fc != 0u) {
            const uint32_t cid = static_cast<uint32_t>(__builtin_ctz(fc));
            fc &= (fc - 1u);
            if (w_dyn_ring) {
                // Dynamic ready-driven W1/W2 dispatch under WPool Ring (no head-of-line blocking
                // of W1[e] behind W2[e-1] waiting on W2Free, or vice versa!).
                while (w_chain_inflight[cid] < w_depth) {
                    auto layer_ready = [&](uint32_t ly) __aicore__ -> bool {
                        const uint32_t e = w_chain_next_e[ly][cid];
                        if (e >= L) return false;
                        if (e < w_ring) return true;
                        const uint32_t pbit = 1u << (e - w_ring);
                        return (ly == 0u) ? (((w1_ready_mask & pbit) != 0u) && ((w1_free_mask & pbit) != 0u))
                                          : (((w2_ready_mask & pbit) != 0u) && ((w2_free_mask & pbit) != 0u));
                    };
                    const bool r0 = layer_ready(0u);
                    const bool r1 = layer_ready(1u);
                    if (!r0 && !r1) break;
                    uint32_t ly = 0u;
                    if (r0 && r1) {
                        // Prefer W1[e] -> W2[e] alternating order (W2[e] before W1[e+1]).
                        ly = (w_chain_next_e[1][cid] < w_chain_next_e[0][cid]) ? 1u : 0u;
                    } else {
                        ly = r0 ? 0u : 1u;
                    }
                    const uint32_t ex = w_chain_next_e[ly][cid]++;
                    const uint32_t t = (ex << 1u) | ly;
                    if (((ec_unk_mask & (1u << ex)) == 0u) && exp_total_blks[ex] == 0u) {
                        if (w_task_rem[t] > 1u) {
                            --w_task_rem[t];
                        } else if (w_task_rem[t] > 0u) {
                            w_task_rem[t] = 0u;
                            complete_w_task(t);
                        }
                        continue;
                    }
                    const uint32_t wid = w_chain_lid[cid][0];
                    const uint32_t seq = w_tail[wid] + 1u;
                    const uint32_t ridx = (seq - 1u) & kUnifiedRingMask;
                    w_tail[wid] = seq;
                    w_slot_task[wid][ridx] = static_cast<uint8_t>(t);
                    w_slot_chain[wid][ridx] = static_cast<uint8_t>(cid);
                    ++w_chain_inflight[cid];
                    ws_active_mask |= (1u << wid);
                    MemOps::store64(&w_ring_ptr(wid)[ridx],
                                    unified_pack_w_flat_u64(ly, ex, w_task_slot[t],
                                                            w_flat_sb[ly][ex & 1u][cid],
                                                            w_flat_se[ly][ex & 1u][cid], seq));
                    pushed = true;
                    if (w_chain_inflight[cid] >= w_depth) {
                        w_free_chains &= ~(1u << cid);
                        break;
                    }
                }
                continue;
            }
            while (w_chain_task[cid] < total_w_tasks) {
                const uint32_t t = w_chain_task[cid];
                const uint32_t ly = w_task_layer[t];
                const uint32_t ex = w_task_expert[t];
                // Even an empty expert publishes WReady. Preserve the dependency
                // on the previous owner, or e + ring can overwrite e - ring.
                if (w_ring != 0u && ex >= w_ring) {
                    const uint32_t prev_e = ex - w_ring;
                    const uint32_t pbit = 1u << prev_e;
                    const bool ready_ok = (ly == 0u) ? ((w1_ready_mask & pbit) != 0u)
                                                     : ((w2_ready_mask & pbit) != 0u);
                    const bool free_ok = (ly == 0u) ? ((w1_free_mask & pbit) != 0u)
                                                    : ((w2_free_mask & pbit) != 0u);
                    if (!ready_ok || !free_ok) break;
                }
                if (((ec_unk_mask & (1u << ex)) == 0u) && exp_total_blks[ex] == 0u) {
                    const uint32_t rem_steps = w_task_steps[t] - w_chain_step[cid];
                    w_chain_step[cid] = 0u;
                    ++w_chain_task[cid];
                    if (w_task_rem[t] > rem_steps) {
                        w_task_rem[t] = static_cast<uint16_t>(w_task_rem[t] - rem_steps);
                    } else if (w_task_rem[t] > 0u) {
                        w_task_rem[t] = 0u;
                        complete_w_task(t);
                    }
                    continue;
                }
                const uint32_t step = w_chain_step[cid];
                const uint32_t steps = w_task_steps[t];
                const uint32_t pos = w_chain_pos[cid];
                const uint32_t wid = w_chain_lid[cid][pos];
                const uint32_t clen = w_chain_len[cid];
                w_chain_pos[cid] = static_cast<uint8_t>((pos + 1u < clen) ? (pos + 1u) : 0u);
                if (step + 1u < steps) {
                    w_chain_step[cid] = static_cast<uint8_t>(step + 1u);
                } else {
                    w_chain_step[cid] = 0u;
                    ++w_chain_task[cid];
                }

                const uint32_t seq = w_tail[wid] + 1u;
                const uint32_t ridx = (seq - 1u) & kUnifiedRingMask;
                w_tail[wid] = seq;
                w_slot_task[wid][ridx] = static_cast<uint8_t>(t);
                w_slot_chain[wid][ridx] = static_cast<uint8_t>(cid);
                ++w_chain_inflight[cid];
                ws_active_mask |= (1u << wid);

                if (w_flat_dom) {
                    MemOps::store64(&w_ring_ptr(wid)[ridx],
                                    unified_pack_w_flat_u64(ly, ex, w_task_slot[t],
                                                            w_flat_sb[ly][ex & 1u][cid],
                                                            w_flat_se[ly][ex & 1u][cid], seq));
                } else {
                    const uint32_t nb = w_task_nblocks[t];
                    const uint32_t n_begin = step * w_gran;
                    const uint32_t n_end = (n_begin + w_gran < nb) ? (n_begin + w_gran) : nb;
                    MemOps::store64(&w_ring_ptr(wid)[ridx],
                                    unified_pack_w_u64(ly, ex, w_task_slot[t], n_begin, n_end,
                                                       w_k32_begin[ly][ex & 1u][cid],
                                                       w_k32_end[ly][ex & 1u][cid], seq));
                }
                pushed = true;
                if (w_chain_inflight[cid] >= w_depth) {
                    w_free_chains &= ~(1u << cid);
                    break;
                }
            }
        }
        return pushed;
    };

    auto push_s_slices = [&]() __aicore__ -> bool {
        if (s_end_pub) {
            if (!s_shut_sent && ns_work > 0u) {
                s_shut_sent = true;
                for (uint32_t sid = 0u; sid < ns_work; ++sid) {
                    const uint32_t seq = s_tail[sid] + 1u;
                    s_tail[sid] = seq;
                    MemOps::store64(&s_ring_ptr(sid)[(seq - 1u) & kUnifiedRingMask],
                                    unified_pack_s_shutdown_u64(seq));
                }
                return true;
            }
            return false;
        }
        if (s_need_mask == 0u || (s_q_head[0] == s_q_tail[0] && s_q_head[1] == s_q_tail[1])) return false;
        bool pushed = false;
        // O(1) per-domain bitmask S push (prefers idle workers first, zero 15-way inner scan!)
        for (uint32_t dom = 0u; dom < 2u; ++dom) {
            const uint32_t dmask = s_dom_mask[dom];
            while (s_q_head[dom] != s_q_tail[dom]) {
                uint32_t cand = s_idle_mask & dmask;
                if (cand == 0u) cand = s_need_mask & dmask;
                if (cand == 0u) break;
                const uint32_t best_sid = static_cast<uint32_t>(__builtin_ctz(cand));

                const uint32_t head = s_q_head[dom];
                const uint32_t payload32 = s_q[dom][head & kUnifiedSQMask];
                const uint16_t blk_s = static_cast<uint16_t>(payload32 & 0x1ffu);
                s_q_head[dom] = head + 1u;
                --s_reserved;
                const uint32_t seq = s_tail[best_sid] + 1u;
                const uint32_t ridx = (seq - 1u) & kUnifiedRingMask;
                s_tail[best_sid] = seq;
                s_slot_blk[best_sid][ridx] = blk_s;
                s_idle_mask &= ~(1u << best_sid);
                ws_active_mask |= (1u << (16u + best_sid));
                if (seq - s_done[best_sid] >= kUnifiedSDepth) {
                    s_need_mask &= ~(1u << best_sid);
                }

                MemOps::store64(&s_ring_ptr(best_sid)[ridx], unified_pack_s_u64(payload32, seq));
                pushed = true;
            }
        }
        return pushed;
    };

    auto stage_g_job = [&](uint32_t s, uint32_t layer) __aicore__ -> bool {
        const uint32_t q = job_tail;
        const uint32_t jidx = q & kUnifiedJobMask;
        if (q >= kUnifiedJobCap && jobs[jidx].active != 0u) return false;

        const bool is_routed = (blk_kind[s] == static_cast<uint8_t>(BlockKind::kRouted));
        const uint32_t num_tiles = (layer == 1u) ? (is_routed ? A_routed : A_shared) : O;
        if (layer == 1u && s_reserved + num_tiles > kUnifiedSQCap) return false;
        const uint32_t parity_key = is_routed ? static_cast<uint32_t>(blk_expert[s]) : blk_b[s];
        const uint32_t split_n =
            dual_half_g ? half_domain_split_n(num_tiles, parity_key, parity_alt)
                        : (dom_cnt_g[0] > 0u ? num_tiles : 0u);

        uint32_t flags = 0u;
        if (!fast_sched && is_routed && blk_expert[s] < kUnifiedMaxExperts &&
            ((ec_unk_mask & (1u << blk_expert[s])) == 0u)) {
            const uint32_t e = blk_expert[s];
            const uint32_t prev = (layer == 1u) ? exp_w1_disp[e] : exp_w2_disp[e];
            if (prev + 1u >= exp_total_blks[e]) {
                flags |= 1u;
                if (enable_safe_w_drop) {
                    const uint32_t ret = (layer == 1u) ? exp_w1_ret[e] : exp_w2_ret[e];
                    if (ret + 1u >= exp_total_blks[e]) flags |= 4u;
                }
            }
        }

        auto& jb = jobs[jidx];
        jb.slot = s;
        jb.gen = blk_gen[s];
        jb.b = blk_b[s];
        jb.expert = blk_expert[s];
        jb.first = blk_first[s];
        jb.valid = blk_valid[s];
        jb.layer = static_cast<uint8_t>(layer);
        jb.kind = blk_kind[s];
        jb.flags = static_cast<uint8_t>(flags);
        jb.active = 1u;
        jb.num_tiles = static_cast<uint16_t>(num_tiles);
        jb.split_n = static_cast<uint16_t>(split_n);
        jb.next_d0 = 0u;
        jb.next_d1 = static_cast<uint16_t>(split_n);
        jb.done_tiles = 0u;

        job_tail = q + 1u;
        ++inflight_g_jobs;
        unissued_d0 += split_n;
        unissued_d1 += (num_tiles - split_n);

        if (layer == 1u) {
            blk_phase[s] = 3u;
            ++gmm1_staged_blocks;
            if (ns_work > 0u) {
                blk_s_rem[s] = static_cast<uint16_t>(num_tiles);
                ++s_rem_blocks;
                s_reserved += num_tiles;
            } else {
                blk_s_rem[s] = 0u;
            }
            if (is_routed) {
                const uint32_t e = blk_expert[s];
                detail::u3_mclr(rt_g1_exp[e], s);
                if ((rt_g1_exp[e][0] | rt_g1_exp[e][1]) == 0ull) rt_g1_exp_mask &= ~(1u << e);
                ++exp_w1_disp[e];
            } else {
                detail::u3_mclr(sh_g1_mask, s);
            }
        } else {
            blk_phase[s] = 5u;
            if (is_routed) {
                const uint32_t e = blk_expert[s];
                detail::u3_mclr(rt_g2_exp[e], s);
                if ((rt_g2_exp[e][0] | rt_g2_exp[e][1]) == 0ull) rt_g2_exp_mask &= ~(1u << e);
                ++exp_w2_disp[e];
            } else {
                detail::u3_mclr(sh_g2_mask, s);
            }
        }
        return true;
    };

    auto admit_and_push_g = [&]() __aicore__ -> bool {
        constexpr uint32_t kMinHalfTiles = 32u;
        auto can_stage_g1 = [&](uint32_t s) __aicore__ -> bool {
            const uint32_t prev_b = megamoe_act_ring_prev_block(
                blk_b[s], act_ring_slots, early_sh_cnt, tail_shared_g2);
            return credits.available(prev_b, act_ring_slots, early_sh_cnt, tail_shared_g2);
        };
        auto try_stage_mask_g1 = [&](const uint64_t m[2]) __aicore__ -> bool {
            for (uint32_t wi = 0u; wi < 2u; ++wi) {
                uint64_t bits = m[wi];
                while (bits != 0ull) {
                    const uint32_t b = static_cast<uint32_t>(__builtin_ctzll(bits));
                    bits &= (bits - 1ull);
                    const uint32_t s = (wi << 6u) + b;
                    if (can_stage_g1(s)) return stage_g_job(s, 1u);
                }
            }
            return false;
        };

        if (fixed_fifo) {
            // WSG sets rt_g2_exp only when blk_s_rem reaches zero.
            fifo.collect(rt_g2_exp_mask, rt_g2_exp, w2_ready_mask,
                         [](uint32_t) __aicore__ { return true; });
        }
        while (((dom_cnt_g[0] > 0u) && (unissued_d0 < kMinHalfTiles)) ||
               ((dom_cnt_g[1] > 0u) && (unissued_d1 < kMinHalfTiles))) {
            const uint32_t g2_elig = fixed_fifo ? 0u : (rt_g2_exp_mask & w2_ready_mask);
            const uint32_t g1_elig = rt_g1_exp_mask & w1_ready_mask;

            if (!fast_sched) {
                if (!gmm2_burst && g2_elig != 0u) {
                    uint32_t cnt = 0u, em = g2_elig;
                    while (em != 0u && cnt < kGmm2BurstWatermark) {
                        const uint32_t e = static_cast<uint32_t>(__builtin_ctz(em));
                        em &= (em - 1u);
                        cnt += detail::u3_mpop(rt_g2_exp[e]);
                    }
                    if (cnt >= kGmm2BurstWatermark) gmm2_burst = true;
                } else if (gmm2_burst && g2_elig == 0u) {
                    gmm2_burst = false;
                }
            }

            bool staged = false;
            if (fixed_fifo && fifo.can_admit(d_end_seen != 0u, nblocks)) {
                if (!stage_g_job(fifo.next_slot(), 2u)) break;
                ++fifo.admitted;
                staged = true;
            } else if ((fast_sched || gmm2_burst) && g2_elig != 0u) {
                const uint32_t e = static_cast<uint32_t>(__builtin_ctz(g2_elig));
                staged = stage_g_job(detail::u3_mfirst(rt_g2_exp[e]), 2u);
            }
            if (!staged && act_ring_slots != 0u && !tail_shared_g2 && (sh_g2_mask[0] | sh_g2_mask[1]) != 0ull) {
                staged = stage_g_job(detail::u3_mfirst(sh_g2_mask), 2u);
            }
            if (!staged && g1_elig != 0u) {
                uint32_t em = g1_elig;
                while (em != 0u && !staged) {
                    const uint32_t e = static_cast<uint32_t>(__builtin_ctz(em));
                    em &= (em - 1u);
                    staged = try_stage_mask_g1(rt_g1_exp[e]);
                }
            }
            if (!staged && !fast_sched && g2_elig != 0u) {
                const uint32_t e = static_cast<uint32_t>(__builtin_ctz(g2_elig));
                staged = stage_g_job(detail::u3_mfirst(rt_g2_exp[e]), 2u);
            }
            if (!staged && (sh_g1_mask[0] | sh_g1_mask[1]) != 0ull) {
                staged = try_stage_mask_g1(sh_g1_mask);
            }
            if (!staged && (sh_g2_mask[0] | sh_g2_mask[1]) != 0ull) {
                const bool more_blocks = !(d_end_seen != 0u && discovered == nblocks);
                const bool slots_tight =
                    more_blocks && ((discovered >= B) || ((discovered - completed_blocks) + 1u >= B));
                bool all_rt_g2_disp = sh_tail_open;
                if (!all_rt_g2_disp && ec_unk_mask == 0u) {
                    all_rt_g2_disp = true;
                    for (uint32_t e = 0u; e < L; ++e) {
                        if (exp_w2_disp[e] < exp_total_blks[e]) {
                            all_rt_g2_disp = false;
                            break;
                        }
                    }
                    if (all_rt_g2_disp && unissued_d0 == 0u && unissued_d1 == 0u) {
                        sh_tail_open = true;
                        if (early_pool_w_reduce) {
                            MemOps::store32(routed_tail_ready_ptr(ws_base, cfg.regions), ep);
                        }
                    }
                }
                const bool g1_tail_ready =
                    tail_shared_g2 && !defer_shared_gmm2_tail &&
                    (d_end_seen != 0u && gmm1_staged_blocks >= nblocks);
                const bool sh_g2_release =
                    slots_tight || g1_tail_ready || (defer_shared_gmm2_tail ? sh_tail_open : all_rt_g2_disp);
                if (ng <= 1u || sh_g2_release) {
                    staged = stage_g_job(detail::u3_mfirst(sh_g2_mask), 2u);
                }
            }
            if (!staged) break;
        }

        if (g_need_mask == 0u) return false;
        while (cur_d0_q < job_tail) {
            if (jobs[cur_d0_q & kUnifiedJobMask].next_d0 < jobs[cur_d0_q & kUnifiedJobMask].split_n) break;
            ++cur_d0_q;
        }
        while (cur_d1_q < job_tail) {
            if (jobs[cur_d1_q & kUnifiedJobMask].next_d1 < jobs[cur_d1_q & kUnifiedJobMask].num_tiles) break;
            ++cur_d1_q;
        }
        if (cur_d0_q >= job_tail && cur_d1_q >= job_tail) return false;

        const bool all_gmm1_staged = (d_end_seen != 0u) && (gmm1_staged_blocks >= nblocks);
        if (all_gmm1_staged && !tail_drain_pub) {
            tail_drain_pub = true;
            MemOps::store32(sig_ptr(g_priv, kUnifiedTailDrainLine), 1u);
        }
        const bool tail_open = soft_tail && tail_drain_pub;
        const bool can_steal_all = !dual_half_g || (!strict_all && !strict_routed) || tail_open;
        const bool can_steal_shared = dual_half_g && strict_routed && !tail_open;

        auto pick_dom = [&](uint32_t w, uint32_t dom, bool shared_only) __aicore__ -> uint32_t {
            uint32_t& cq = (dom == 0u) ? cur_d0_q : cur_d1_q;
            while (cq < job_tail) {
                const auto& jb = jobs[cq & kUnifiedJobMask];
                if ((dom == 0u) ? (jb.next_d0 < jb.split_n) : (jb.next_d1 < jb.num_tiles)) break;
                ++cq;
            }
            if (cq >= job_tail) return 0xffffffffu;
            const uint32_t lim = (cq + 3u < job_tail) ? (cq + 3u) : job_tail;
            uint32_t fb = 0xffffffffu;
            for (uint32_t q = cq; q < lim; ++q) {
                const auto& jb = jobs[q & kUnifiedJobMask];
                const bool has = (dom == 0u) ? (jb.next_d0 < jb.split_n) : (jb.next_d1 < jb.num_tiles);
                if (!has) continue;
                if (shared_only && jb.kind != static_cast<uint8_t>(BlockKind::kShared)) continue;
                if (fixed_fifo && jb.layer == 2u && jb.kind == static_cast<uint8_t>(BlockKind::kRouted)) {
                    if (!fifo.is_front(jb.slot)) continue;
                    return q;
                }
                if (fb == 0xffffffffu) fb = q;
                if (!(jb.layer == 2u && g_last_layer[w] == 1u &&
                      g_last_slot[w] == static_cast<uint16_t>(jb.slot))) {
                    return q;
                }
            }
            return fb;
        };

        bool pushed = false;
        for (uint32_t lvl = 0u; lvl < g_depth; ++lvl) {
            if (cur_d0_q >= job_tail && cur_d1_q >= job_tail) break;
            uint32_t gm = g_need_mask;
            while (gm != 0u) {
                const uint32_t w = static_cast<uint32_t>(__builtin_ctz(gm));
                gm &= (gm - 1u);
                if (g_tail[w] - g_done[w] != lvl) continue;
                const uint32_t my_dom = g_dom[w];
                uint32_t chosen_dom = my_dom;
                uint32_t chosen_q = pick_dom(w, my_dom, false);
                if (chosen_q == 0xffffffffu && (can_steal_all || can_steal_shared)) {
                    chosen_dom = my_dom ^ 1u;
                    chosen_q = pick_dom(w, chosen_dom, can_steal_shared);
                }
                if (chosen_q == 0xffffffffu) continue;

                const uint32_t jidx = chosen_q & kUnifiedJobMask;
                auto& jb = jobs[jidx];
                uint32_t n_tile = 0u;
                if (chosen_dom == 0u) {
                    n_tile = jb.next_d0++;
                    if (unissued_d0 > 0u) --unissued_d0;
                } else {
                    n_tile = jb.next_d1++;
                    if (unissued_d1 > 0u) --unissued_d1;
                }
                if (fixed_fifo) fifo.on_push(jb);
                uint32_t tflags = static_cast<uint32_t>(jb.flags) | ((chosen_dom != my_dom) ? 2u : 0u);
                if (fast_sched && jb.kind == static_cast<uint8_t>(BlockKind::kRouted) &&
                    jb.expert < kUnifiedNtExpCap && n_tile < kUnifiedMaxNTile &&
                    ((ec_unk_mask & (1u << jb.expert)) == 0u)) {
                    const uint32_t ly = jb.layer - 1u;
                    const uint32_t e = jb.expert;
                    if (++exp_nt_iss[ly][e][n_tile] >= exp_total_blks[e]) {
                        tflags |= 1u;
                        if (enable_safe_w_drop && exp_nt_ret[ly][e][n_tile] + 1u >= exp_total_blks[e]) {
                            tflags |= 4u;
                        }
                    }
                }
                const uint32_t seq = g_tail[w] + 1u;
                const uint32_t ridx = (seq - 1u) & kUnifiedRingMask;
                g_tail[w] = seq;
                g_slot_job[w][ridx] = static_cast<uint16_t>(jidx);
                g_slot_ntile[w][ridx] = static_cast<uint16_t>(n_tile);
                g_last_layer[w] = jb.layer;
                g_last_slot[w] = static_cast<uint16_t>(jb.slot);
                g_active_mask |= (1u << w);
                if (seq - g_done[w] >= g_depth) {
                    g_need_mask &= ~(1u << w);
                }

                // 1 posted 64-bit store publishes payload + ready epoch atomically (ZERO DSB_DDR)!
                MemOps::store64(&g_ring_ptr(w)[ridx],
                                unified_pack_g_u64(jb.slot, jb.gen, jb.expert, jb.first, jb.valid, n_tile,
                                                   jb.layer, jb.kind, tflags, seq));
                pushed = true;
            }
        }
        return pushed;
    };

    auto poll_upstream = [&]() __aicore__ -> bool {
        bool prog = false;
        if (ec_unk_mask != 0u) {
            uint32_t ready_em = 0u;
            uint32_t um = ec_unk_mask;
            while (um != 0u) {
                const uint32_t e = static_cast<uint32_t>(__builtin_ctz(um));
                um &= (um - 1u);
                if (MemOps::load32(&ec_ptr(e)->ready_epoch) == ep) ready_em |= (1u << e);
            }
            if (ready_em != 0u) {
                MemOps::barrier_ddr();
                prog = true;
                while (ready_em != 0u) {
                    const uint32_t e = static_cast<uint32_t>(__builtin_ctz(ready_em));
                    ready_em &= (ready_em - 1u);
                    exp_total_blks[e] = MemOps::load32(&ec_ptr(e)->count);
                    ec_unk_mask &= ~(1u << e);
                    if (exp_w1_ret[e] >= exp_total_blks[e]) {
                        w1_free_mask |= (1u << e);
                        MemOps::store32(sig_ptr(base_w1_free, e), ep);
                    }
                    if (exp_w2_ret[e] >= exp_total_blks[e]) {
                        w2_free_mask |= (1u << e);
                        MemOps::store32(sig_ptr(base_w2_free, e), ep);
                    }
                }
            }
        }
        if (d_end_seen == 0u && MemOps::load32(sig_ptr(base_d_end, 0u)) == ep) {
            MemOps::barrier_ddr();
            nblocks = MemOps::load32(sig_ptr(base_nblocks, 0u));
            d_end_seen = 1u;
            prog = true;
        }
        if (d_end_seen == 0u || discovered < nblocks) {
            uint32_t bs[8], bg[8];
            uint32_t bn = 0u;
            const uint32_t bcap = 8u;
            uint32_t cs = next_b_slot, cg = next_b_gen;
            while (bn < bcap && (d_end_seen == 0u || discovered + bn < nblocks)) {
                if (blk_phase[cs] != 0u || blk_gen[cs] != cg) break;
                if (MemOps::load32(sig_ptr(base_plan_ready, cs)) != cg) break;
                bs[bn] = cs; bg[bn] = cg;
                ++bn;
                if (++cs == B) { cs = 0u; ++cg; }
            }
            if (bn > 0u) {
                MemOps::barrier_ddr();
                prog = true;
                for (uint32_t bi = 0u; bi < bn; ++bi) {
                    const uint32_t s = bs[bi], g = bg[bi];
                    const __gm__ uint64_t* bd = bdesc_u64(s);
                    const uint64_t w0 = MemOps::load64(bd + 0u);
                    const uint64_t w1 = MemOps::load64(bd + 1u);
                    const uint64_t w2 = MemOps::load64(bd + 2u);
                    blk_b[s] = static_cast<uint32_t>(w0 >> 32u);
                    blk_kind[s] = static_cast<uint8_t>(static_cast<uint32_t>(w1));
                    blk_expert[s] = static_cast<uint16_t>(static_cast<uint32_t>(w1 >> 32u));
                    blk_first[s] = static_cast<uint32_t>(w2);
                    blk_valid[s] = static_cast<uint16_t>(static_cast<uint32_t>(w2 >> 32u));
                    if (MemOps::load32(sig_ptr(base_x_ready, s)) == g) {
                        blk_phase[s] = 2u;
                        if (blk_kind[s] == static_cast<uint8_t>(BlockKind::kRouted)) {
                            const uint32_t e = blk_expert[s];
                            detail::u3_mset(rt_g1_exp[e], s);
                            rt_g1_exp_mask |= (1u << e);
                        } else {
                            detail::u3_mset(sh_g1_mask, s);
                        }
                    } else {
                        blk_phase[s] = 1u;
                        detail::u3_mset(wait_x_mask, s);
                    }
                }
                discovered += bn;
                next_b_slot = cs;
                next_b_gen = cg;
            }
        }
        if ((wait_x_mask[0] | wait_x_mask[1]) != 0ull) {
            for (uint32_t wi = 0u; wi < 2u; ++wi) {
                uint64_t m = wait_x_mask[wi];
                while (m != 0ull) {
                    const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(m));
                    m &= (m - 1ull);
                    const uint32_t s = (wi << 6u) + bit;
                    if (MemOps::load32(sig_ptr(base_x_ready, s)) == blk_gen[s]) {
                        detail::u3_mclr(wait_x_mask, s);
                        blk_phase[s] = 2u;
                        prog = true;
                        if (blk_kind[s] == static_cast<uint8_t>(BlockKind::kRouted)) {
                            const uint32_t e = blk_expert[s];
                            detail::u3_mset(rt_g1_exp[e], s);
                            rt_g1_exp_mask |= (1u << e);
                        } else {
                            detail::u3_mset(sh_g1_mask, s);
                        }
                    }
                }
            }
        }
        return prog;
    };

    auto enqueue_s_slice = [&](uint32_t s, uint32_t a) __aicore__ {
        const bool is_routed = (blk_kind[s] == static_cast<uint8_t>(BlockKind::kRouted));
        const uint32_t num_a = is_routed ? A_routed : A_shared;
        const uint32_t pkey = is_routed ? static_cast<uint32_t>(blk_expert[s]) : blk_b[s];
        const uint32_t split_a = half_domain_split_n(num_a, pkey, parity_alt);
        uint32_t dom = (a < split_a) ? 0u : 1u;
        if (dom_cnt_s[dom] == 0u) dom ^= 1u;
        const uint32_t tail = s_q_tail[dom];
        s_q[dom][tail & kUnifiedSQMask] =
            unified_pack_s_payload32(s, blk_gen[s], blk_valid[s], a, blk_kind[s]);
        s_q_tail[dom] = tail + 1u;
        ++s_active_slices;
    };

    // Top up Wave-0 / W1[0] (if e0 was empty) and retire 1-shot vf_wsg_simt_poll_init!
    if (!stop_early) {
        (void)push_w_tasks();
        (void)admit_and_push_g();
    }
#ifdef __CCE__
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID7);
    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID7);
    asc_sync_data_barrier(DSB_UB);
#endif

    uint32_t iter = 0u;
    uint32_t idle_spins = 0u;
    while (true) {
        bool progressed = false;

        // Only poll upstream when there is still undiscovered work or unknown expert counts.
        const bool need_up = (d_end_seen == 0u || discovered < nblocks || ec_unk_mask != 0u ||
                              (wait_x_mask[0] | wait_x_mask[1]) != 0ull);
        if (need_up) {
            if (poll_upstream()) progressed = true;
        }

        // Parallel 32-lane SIMT change-detector across ALL active W + S + G workers!
        uint32_t g_chg = 0u;
        uint32_t ws_chg = 0u;
        if ((g_active_mask | ws_active_mask) != 0u) {
#ifdef __CCE__
            const uint32_t max_sp = need_up ? 1u : 4u;
            asc_vf_call<detail::vf_wsg_simt_poll>(
                cce::dim3(32u), g_priv, g_active_mask, ws_active_mask, max_sp, ub_poll);
            asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID7);
            asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID7);
            asc_sync_data_barrier(DSB_UB);
            g_chg = ub_poll->g_chg;
            ws_chg = ub_poll->ws_chg;
#else
            uint32_t agm = g_active_mask;
            while (agm != 0u) {
                const uint32_t w = static_cast<uint32_t>(__builtin_ctz(agm));
                agm &= (agm - 1u);
                if (MemOps::load32(sig_ptr(g_priv, kUnifiedGDoneLine + w)) > g_done[w]) g_chg |= (1u << w);
            }
            uint32_t awsm = ws_active_mask;
            while (awsm != 0u) {
                const uint32_t k = static_cast<uint32_t>(__builtin_ctz(awsm));
                awsm &= (awsm - 1u);
                const uint32_t prev = (k < 16u) ? w_done[k] : s_done[k - 16u];
                if (MemOps::load32(sig_ptr(g_priv, kUnifiedWDoneLine + k)) > prev) ws_chg |= (1u << k);
            }
#endif
        }

        // Harvest W completions
        uint32_t wm = ws_chg & 0xffffu;
        while (wm != 0u) {
            progressed = true;
            const uint32_t wid = static_cast<uint32_t>(__builtin_ctz(wm));
            wm &= (wm - 1u);
#ifdef __CCE__
            const uint32_t d = ub_poll->prev_ws[wid];
#else
            const uint32_t d = MemOps::load32(sig_ptr(g_priv, kUnifiedWDoneLine + wid));
#endif
            while (w_done[wid] < d) {
                ++w_done[wid];
                const uint32_t ridx = (w_done[wid] - 1u) & kUnifiedRingMask;
                const uint32_t t = w_slot_task[wid][ridx];
                const uint32_t cid = w_slot_chain[wid][ridx];
                if (w_chain_inflight[cid] > 0u) {
                    --w_chain_inflight[cid];
                    if (w_chain_inflight[cid] < w_depth) w_free_chains |= (1u << cid);
                }
                if (w_task_rem[t] > 0u) {
                    --w_task_rem[t];
                    if (w_task_rem[t] == 0u) complete_w_task(t);
                }
            }
            if (w_done[wid] >= w_tail[wid]) ws_active_mask &= ~(1u << wid);
        }

        // Harvest G completions (immediately enqueues SwiGLU slices on GMM1 tile retirement!)
        uint32_t gm = g_chg;
        while (gm != 0u) {
            progressed = true;
            const uint32_t w = static_cast<uint32_t>(__builtin_ctz(gm));
            gm &= (gm - 1u);
#ifdef __CCE__
            const uint32_t d = ub_poll->prev_g[w];
#else
            const uint32_t d = MemOps::load32(sig_ptr(g_priv, kUnifiedGDoneLine + w));
#endif
            while (g_done[w] < d) {
                ++g_done[w];
                const uint32_t ridx = (g_done[w] - 1u) & kUnifiedRingMask;
                const uint32_t jidx = g_slot_job[w][ridx];
                const uint32_t n_tile = g_slot_ntile[w][ridx];
                auto& jb = jobs[jidx];
                const uint32_t s = jb.slot;
                if (fast_sched && jb.kind == static_cast<uint8_t>(BlockKind::kRouted) &&
                    jb.expert < kUnifiedNtExpCap && n_tile < kUnifiedMaxNTile) {
                    ++exp_nt_ret[jb.layer - 1u][jb.expert][n_tile];
                }
                if (jb.layer == 1u && ns_work > 0u) {
                    enqueue_s_slice(s, n_tile);
                }
                ++jb.done_tiles;
                if (jb.done_tiles >= jb.num_tiles) {
                    const bool is_routed = (jb.kind == static_cast<uint8_t>(BlockKind::kRouted));
                    if (jb.layer == 1u) {
                        blk_phase[s] = 4u;
                        if (is_routed) {
                            const uint32_t e = jb.expert;
                            ++exp_w1_ret[e];
                            if (((ec_unk_mask & (1u << e)) == 0u) && exp_w1_ret[e] >= exp_total_blks[e]) {
                                w1_free_mask |= (1u << e);
                                MemOps::store32(sig_ptr(base_w1_free, e), ep);
                            }
                        }
                        if (blk_s_rem[s] == 0u) {
                            if (is_routed) {
                                const uint32_t e = jb.expert;
                                detail::u3_mset(rt_g2_exp[e], s);
                                rt_g2_exp_mask |= (1u << e);
                            } else {
                                detail::u3_mset(sh_g2_mask, s);
                            }
                        }
                    } else {
                        completion.complete(jb);
                        credits.release(jb.b, act_ring_slots, early_sh_cnt, tail_shared_g2);
                        blk_phase[s] = 0u;
                        ++blk_gen[s];
                        ++completed_blocks;
                        if (is_routed) {
                            const uint32_t e = jb.expert;
                            ++exp_w2_ret[e];
                            if (((ec_unk_mask & (1u << e)) == 0u) && exp_w2_ret[e] >= exp_total_blks[e]) {
                                w2_free_mask |= (1u << e);
                                MemOps::store32(sig_ptr(base_w2_free, e), ep);
                            }
                        }
                    }
                    jb.active = 0u;
                    --inflight_g_jobs;
                }
            }
            const uint32_t infl = g_tail[w] - g_done[w];
            if (infl < g_depth) g_need_mask |= (1u << w);
            if (infl == 0u) g_active_mask &= ~(1u << w);
        }

        // Harvest S completions (marks block s 100% kAllActReady for GMM2!)
        uint32_t sm = ws_chg >> 16u;
        while (sm != 0u) {
            progressed = true;
            const uint32_t sid = static_cast<uint32_t>(__builtin_ctz(sm));
            sm &= (sm - 1u);
#ifdef __CCE__
            const uint32_t d = ub_poll->prev_ws[16u + sid];
#else
            const uint32_t d = MemOps::load32(sig_ptr(g_priv, kUnifiedSDoneLine + sid));
#endif
            while (s_done[sid] < d) {
                ++s_done[sid];
                const uint32_t ridx = (s_done[sid] - 1u) & kUnifiedRingMask;
                const uint32_t s = s_slot_blk[sid][ridx];
                if (s_active_slices > 0u) --s_active_slices;
                if (blk_s_rem[s] > 0u) {
                    --blk_s_rem[s];
                    if (blk_s_rem[s] == 0u) {
                        if (s_rem_blocks > 0u) --s_rem_blocks;
                        if (blk_phase[s] == 4u) {
                            if (blk_kind[s] == static_cast<uint8_t>(BlockKind::kRouted)) {
                                const uint32_t e = blk_expert[s];
                                detail::u3_mset(rt_g2_exp[e], s);
                                rt_g2_exp_mask |= (1u << e);
                            } else {
                                detail::u3_mset(sh_g2_mask, s);
                            }
                        }
                    }
                }
            }
            const uint32_t infl = s_tail[sid] - s_done[sid];
            if (infl < kUnifiedSDepth) s_need_mask |= (1u << sid);
            if (infl == 0u) {
                s_idle_mask |= (1u << sid);
                ws_active_mask &= ~(1u << (16u + sid));
            }
        }

        if (!s_end_pub && ns_work > 0u &&
            d_end_seen != 0u && discovered == nblocks &&
            gmm1_staged_blocks == nblocks &&
            s_rem_blocks == 0u && s_active_slices == 0u) {
            s_end_pub = true;
            MemOps::store32(sig_ptr(base_s_end, 0u), ep);
        }

        // Push W + S + G immediately via non-blocking posted store64 (full depth refill!)
        if (push_w_tasks()) progressed = true;
        if (push_s_slices()) progressed = true;
        if (admit_and_push_g()) progressed = true;

        // Early per-AIC shutdown sentinel (w_pace_flags bit 6): push shutdown as soon as all tiles
        // are issued so finished AICs exit immediately without waiting for the last tail straggler.
        if (fast_sched && d_end_seen != 0u && discovered >= nblocks &&
            gmm1_staged_blocks >= nblocks && unissued_d0 == 0u && unissued_d1 == 0u &&
            (wait_x_mask[0] | wait_x_mask[1]) == 0ull &&
            (sh_g1_mask[0] | sh_g1_mask[1]) == 0ull &&
            (sh_g2_mask[0] | sh_g2_mask[1]) == 0ull &&
            rt_g1_exp_mask == 0u && rt_g2_exp_mask == 0u) {
            bool all_g2_staged = true;
            for (uint32_t s = 0u; s < B; ++s) {
                if (blk_phase[s] == 3u || blk_phase[s] == 4u) { all_g2_staged = false; break; }
            }
            if (all_g2_staged) {
                for (uint32_t w = 0u; w < ng; ++w) {
                    if (((g_shutdown_sent_mask >> w) & 1u) != 0u) continue;
                    if (g_tail[w] - g_done[w] < kUnifiedRingCap - 1u) {
                        const uint32_t seq = g_tail[w] + 1u;
                        MemOps::store64(&g_ring_ptr(w)[(seq - 1u) & kUnifiedRingMask],
                                        unified_pack_g_shutdown_u64(seq));
                        g_shutdown_sent_mask |= (1u << w);
                    }
                }
            }
        }

        if (d_end_seen != 0u && completed_blocks >= nblocks && inflight_g_jobs == 0u &&
            w_done_tasks >= total_w_tasks && s_rem_blocks == 0u && s_active_slices == 0u) {
            break;
        }

        if (progressed) {
            idle_spins = 0u;
        } else {
            ++idle_spins;
#ifdef __CCE__
            MemOps::backoff(24u);
#else
            MemOps::backoff(4u);
#endif
        }
        ++iter;
        if (((idle_spins & 15u) == 15u) || ((iter & 255u) == 255u)) {
            if (MemOps::load32(sig_ptr(g_priv, kUnifiedWorkerErrFlagLine)) != 0u ||
                any_abort_active<MemOps>(cfg)) {
                aborted = true;
                break;
            }
        }
    }

    if (aborted) {
        MemOps::store32(sig_ptr(g_priv, kUnifiedShutdownLine), 2u);
        MemOps::barrier_ddr();
        return;
    }

    if (!tail_drain_pub) {
        MemOps::store32(sig_ptr(g_priv, kUnifiedTailDrainLine), 1u);
    }
    if (!w_end_pub && nw > 0u) {
        MemOps::store32(sig_ptr(base_w_end, 0u), ep);
    }
    if (!s_end_pub && ns_work > 0u) {
        MemOps::store32(sig_ptr(base_s_end, 0u), ep);
    }
    MemOps::barrier_ddr();
    MemOps::store32(sig_ptr(base_g_end, 0u), ep);
    for (uint32_t w = 0u; w < ng; ++w) {
        if (((g_shutdown_sent_mask >> w) & 1u) != 0u) continue;
        const uint32_t seq = g_tail[w] + 1u;
        MemOps::store64(&g_ring_ptr(w)[(seq - 1u) & kUnifiedRingMask], unified_pack_g_shutdown_u64(seq));
    }
    if (!w_shut_sent) {
        for (uint32_t wid = 0u; wid < nw; ++wid) {
            const uint32_t seq = w_tail[wid] + 1u;
            MemOps::store64(&w_ring_ptr(wid)[(seq - 1u) & kUnifiedRingMask], unified_pack_w_shutdown_u64(seq));
        }
    }
    if (!s_shut_sent) {
        for (uint32_t sid = 0u; sid < ns_work; ++sid) {
            const uint32_t seq = s_tail[sid] + 1u;
            MemOps::store64(&s_ring_ptr(sid)[(seq - 1u) & kUnifiedRingMask], unified_pack_s_shutdown_u64(seq));
        }
    }
    MemOps::store32(sig_ptr(g_priv, kUnifiedShutdownLine), 1u);
    MemOps::barrier_ddr();
}

}  // namespace deep_gemm::megamoe_pooled
