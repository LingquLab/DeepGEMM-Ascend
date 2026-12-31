#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// A single AIV admits blocks. Two warp-wide phases own completion and publication.
// Worker rings and completion counters occupy existing g_private lines.
// See kUnified*Line below and the GmmPoolHeader layout assertions.

#include <cstdint>
#ifndef __CCE__
#include <new>
#endif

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
inline constexpr uint32_t kUnifiedGRingLine = 104u;  // 32 lines: 104..135
inline constexpr uint32_t kUnifiedWRingLine = 136u;  // 16 lines: 136..151
inline constexpr uint32_t kUnifiedSRingLine = 152u;  // 16 lines: 152..167
inline constexpr uint32_t kUnifiedTaskEndLine = kUnifiedSRingLine + kUnifiedMaxS;

inline constexpr uint32_t kUnifiedRingCap = 8u;
inline constexpr uint32_t kUnifiedRingMask = kUnifiedRingCap - 1u;
inline constexpr uint32_t kUnifiedJobCap = 64u;
inline constexpr uint32_t kUnifiedSQCap = 256u;
inline constexpr uint32_t kUnifiedSQMask = kUnifiedSQCap - 1u;
inline constexpr uint32_t kUnifiedGDepth = kBlockM == 128u ? 5u : 3u;
inline constexpr uint32_t kUnifiedSDepth = 2u;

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

// The single producer keeps a worker-major [32 G + 16 W + 16 S][8] image.
// Align the absolute address inside the existing 8 KiB of task lines. No
// change to done_seq, Combine's ReadyRing, workspace size or epoch reset.
// Opt-in hardware assumption: each aligned 512 B sector of a full 4 KiB
// MTE3 store is coherent for concurrent readers of its 64-bit task words.
inline constexpr uint32_t kTaskMirrorAlign = 512u;
inline constexpr uint32_t kTaskMirrorWords = (kUnifiedMaxG + kUnifiedMaxW + kUnifiedMaxS) * kUnifiedRingCap;
inline constexpr uint32_t kTaskMirrorBytes = kTaskMirrorWords * sizeof(uint64_t);
static_assert(kTaskMirrorBytes == 4096u);
// One allocation at the dispatcher entry. Multiple template-local arrays
// would all count against the fused kernel's static UB limit.
inline constexpr uint32_t kTaskPollBytes = 576u;
static_assert(kWsgInputOffset + 8u * kUnifiedMaxBlocks <= kUnifiedGRingLine * kSignalStrideBytes);
static_assert(kUnifiedTaskEndLine <= kCombineReadyRingLine);
static_assert(kUnifiedRingCap * sizeof(uint64_t) <= kSignalStrideBytes);
static_assert(kWsgSBase + kUnifiedMaxS == 64u && kWsgWBase + kUnifiedMaxW == kWsgSBase);
static_assert(kUnifiedGDepth < kUnifiedRingCap && kUnifiedSDepth < kUnifiedRingCap);

namespace wsg {
// The first poll admits the shared prefix in slot order. Both domains
// must have a full level of local work before any stealing is possible.
inline constexpr uint32_t kFirstWindow = 4u;
__aicore__ inline bool wave0_enabled(const RunConfig& cfg) {
    return (cfg.flags & kFlagSwigluEmitEarlyShared) &&
           !(cfg.reserved & (kGmmOptSpsc1WNoAicSelfStart | kGmmOptSpsc1WNoZeroDelayShared)) &&
           cfg.pool_map.pool_size[uint32_t(PoolId::kG)] == kMaxAICores &&
           cfg.shape.a_shared() / 2u * kFirstWindow >= kNumAICoresPerDomain &&
           compute_early_shared_blocks(cfg.shape.num_shared_experts, cfg.shape.num_tokens,
                                       cfg.shape.num_block_slots) >= kFirstWindow;
}

// One entry covers an interval of tiles in a domain. The scalar producer
// advances block cursors. Only the lane owning a worker can mutate its tail.
struct Range {
    uint64_t word;  // block template, n_tile and queue epoch are zero
    uint32_t start;
    uint32_t end;
};

struct alignas(64) State {
    uint32_t tail[64], seen[64];
    uint32_t map[64][kUnifiedRingCap];  // G/S: slice payload, W: worker ID
    uint32_t await_gen[kUnifiedMaxBlocks];
    uint64_t input[kUnifiedMaxBlocks];
    uint32_t discovered[4];
    uint32_t expected[3][kUnifiedMaxBlocks];
    uint32_t done[3][kUnifiedMaxBlocks];
    uint32_t completed[3][4];
    uint32_t split[kUnifiedMaxBlocks];
    uint32_t depth_mask[kUnifiedGDepth], s_mask[kUnifiedSDepth];
    uint32_t g_domain[2], s_domain[2];
    uint32_t g_space[2], s_space[2];
    Range ranges[2][kUnifiedJobCap];
    uint32_t g_count[2];
    uint32_t s_queue[2][kUnifiedSQCap];
    uint32_t s_head[2], s_tail[2], s_count[2];

    // Each W worker owns one contiguous interval of its physical domain.
    // All partitions retire before a layer/expert becomes visible to G.
    uint32_t workers, weights;
    uint32_t w_dom[kUnifiedMaxW], w_rank[kUnifiedMaxW], w_size[2];
    uint32_t step[kUnifiedMaxW], busy[kUnifiedMaxW], w_split[32];
    uint32_t w_retired[32], w_changed, w_allow;
    uint32_t w_id[32], w_n[2], w_k[2];
    uint32_t error;
    alignas(32) uint32_t snapshot[kWsgDoneBytes / sizeof(uint32_t)];
};

#ifdef __CCE__
using StatePtr = __ubuf__ State*;
#else
using StatePtr = State*;
#endif
}  // namespace wsg

// The separate non-unified one-word scheduler can use this same allocation.
inline constexpr uint32_t kTaskScratchBytes = sizeof(wsg::State);
static_assert(kTaskScratchBytes >= kTaskMirrorBytes + kTaskPollBytes);

#ifdef __CCE__
using TaskScratchPtr = __ubuf__ uint8_t*;
#else
using TaskScratchPtr = uint8_t*;
#endif

static_assert(kUnifiedWRingLine == kUnifiedGRingLine + kUnifiedMaxG);
static_assert(kUnifiedSRingLine == kUnifiedWRingLine + kUnifiedMaxW);
static_assert(kTaskMirrorBytes + kTaskMirrorAlign - 1u <=
              (kUnifiedTaskEndLine - kUnifiedGRingLine) * kSignalStrideBytes);

__aicore__ inline __gm__ uint64_t* task_ring_ptr(
    uint64_t ws_base, const RegionEntry& g_priv, uint32_t line, uint32_t flags
) {
    if ((flags & kWsgPaceFlagUnifiedSched) || !(flags & kWsgPaceFlagTaskMirror))
        return unified_line_u64(ws_base, g_priv, line);
    const uint64_t start = ws_base + g_priv.offset + kUnifiedGRingLine * kSignalStrideBytes;
    const uint64_t base = (start + kTaskMirrorAlign - 1u) & ~uint64_t{kTaskMirrorAlign - 1u};
    return reinterpret_cast<__gm__ uint64_t*>(static_cast<uintptr_t>(base)) +
           (line - kUnifiedGRingLine) * kUnifiedRingCap;
}

#ifdef __CCE__
__simt_vf__ __aicore__ __launch_bounds__(32) inline void vf_zero_task_mirror(__ubuf__ uint64_t* words) {
    for (uint32_t i = static_cast<uint32_t>(threadIdx.x); i < kTaskMirrorWords; i += 32u) words[i] = 0u;
}
#endif

template <typename MemOps, bool Mirror>
struct TaskRingPublisher {
    __gm__ uint64_t* base;
#ifdef __CCE__
    __ubuf__ uint64_t* image;
#else
    uint64_t* image;
#endif
    bool dirty = false;
    bool pending = false;

    __aicore__ inline void init() {
        if constexpr (Mirror) {
#ifdef __CCE__
            asc_vf_call<vf_zero_task_mirror>(cce::dim3(32u), image);
            asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID5);
            asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID5);
            asc_sync_data_barrier(DSB_UB);
#else
            for (uint32_t i = 0u; i < kTaskMirrorWords; ++i) image[i] = 0u;
#endif
        }
    }

    // The previous transfer may overlap upstream polling and retirements.
    // Drain it before touching the single image again, or leaving the dispatcher.
    __aicore__ inline void wait() {
#ifdef __CCE__
        if constexpr (Mirror) {
            if (pending) {
                asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID5);
                pending = false;
            }
        }
#endif
    }

    __aicore__ inline void store(uint32_t line, uint32_t slot, uint64_t word) {
        const uint32_t worker = line - kUnifiedGRingLine;
        if constexpr (Mirror) {
            image[worker * kUnifiedRingCap + slot] = word;
            dirty = true;
        } else {
            MemOps::store64(base + worker * (kSignalStrideBytes / sizeof(uint64_t)) + slot, word);
        }
    }

    __aicore__ inline void flush() {
        if constexpr (Mirror) {
            if (!dirty) return;
#ifdef __CCE__
            asc_sync_data_barrier(DSB_UB);
            asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID5);
            asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID5);
            asc_copy_ub2gm(base, image, 1u, kTaskMirrorBytes, 0u, 0u);
            asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID5);
            pending = true;
#else
            // CPU workers use acquire loads on individual task words.
            for (uint32_t i = 0u; i < kTaskMirrorWords; ++i) MemOps::store64(base + i, image[i]);
#endif
            dirty = false;
        }
    }
};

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

struct UnifiedWTask {
    uint32_t layer;
    uint32_t expert;
    uint32_t slot;
    // Linear N x K32 indices. valid_schedule limits the end to 31 * 511.
    uint32_t strip_begin;
    uint32_t strip_end;
    bool shutdown;
};

__aicore__ inline void unified_unpack_w_u64(uint64_t w, UnifiedWTask& out) {
    out.layer = static_cast<uint32_t>(w & 1u);
    out.expert = static_cast<uint32_t>((w >> 1u) & 0x3fu);
    out.slot = static_cast<uint32_t>((w >> 7u) & 0x3fu);
    out.strip_begin = static_cast<uint32_t>((w >> 13u) & 0x3fffu);
    out.strip_end = static_cast<uint32_t>((w >> 27u) & 0x3fffu);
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

__aicore__ inline void unified_unpack_s_u64(uint64_t w, UnifiedSTask& out) {
    out.slot = static_cast<uint32_t>(w & 0x1ffu);
    out.gen = static_cast<uint32_t>((w >> 9u) & 0x7fu);
    out.valid = static_cast<uint32_t>((w >> 16u) & 0x1ffu);
    out.slice_a = static_cast<uint32_t>((w >> 25u) & 0x3fu);
    out.kind = static_cast<uint32_t>((w >> 31u) & 1u);
    out.shutdown = ((w >> 32u) & 1ull) != 0ull;
}

namespace detail {
__aicore__ inline void u3_mset(uint64_t m[2], uint32_t s) { m[s >> 6u] |= (1ull << (s & 63u)); }
__aicore__ inline void u3_mclr(uint64_t m[2], uint32_t s) { m[s >> 6u] &= ~(1ull << (s & 63u)); }
__aicore__ inline uint32_t u3_mfirst(const uint64_t m[2]) {
    if (m[0] != 0ull) return static_cast<uint32_t>(__builtin_ctzll(m[0]));
    if (m[1] != 0ull) return 64u + static_cast<uint32_t>(__builtin_ctzll(m[1]));
    return 0xffffffffu;
}

}  // namespace detail

namespace wsg {

#ifdef __CCE__
#define DG_WSG_LANE __simt_callee__ __aicore__ inline
#else
#define DG_WSG_LANE inline
#endif

template <typename Ptr>
DG_WSG_LANE uint32_t add_local(Ptr dst, uint32_t increment) {
#ifdef __CCE__
    return asc_atomic_add(dst, increment);
#else
    uint32_t prev = *dst;
    *dst += increment;
    return prev;
#endif
}

// Each (stage, slot, tile) is issued exactly once. Adding disjoint bit
// values gives the union. Only the last contributor reports the block.
DG_WSG_LANE void retire_task(StatePtr st, uint32_t w, uint32_t task) {
    if (w >= kWsgWBase && w < kWsgSBase) {
        const uint32_t t = st->step[task]++;
        st->busy[task] = 0u;
        if (add_local(st->w_retired + t, 1u) + 1u == st->workers)
            add_local(&st->w_changed, 1u << t);
        return;
    }
    const uint32_t slot = task & 0x1ffu;
    const uint32_t tile = (task >> 25u) & 63u;
    const uint32_t phase = w >= kWsgSBase ? 1u : ((task >> 31u) * 2u);
    const uint32_t bit = 1u << tile;
    const uint32_t before = add_local(&st->done[phase][slot], bit);
    if ((before | bit) == st->expected[phase][slot])
        add_local(&st->completed[phase][slot >> 5u], 1u << (slot & 31u));
}

#ifndef __CCE__
inline void retire(StatePtr st, uint32_t w, uint32_t seq) {
    const uint32_t task = st->map[w][(seq - 1u) & kUnifiedRingMask];
    if (w < kWsgWBase && !(task >> 31u)) {
        const uint32_t slot = task & 511u;
        const uint32_t d = (task >> 25u) < st->split[slot] ? 0u : 1u;
        const uint32_t shared = ((st->input[slot] >> 41u) & 31u) == kWsgShared;
        st->s_queue[d][st->s_tail[d]++ & kUnifiedSQMask] = task | (shared << 31u);
    }
    retire_task(st, w, task);
}
#endif

template <class MemOps, bool Bulk = false, bool G = false>
DG_WSG_LANE uint32_t harvest(StatePtr st, __gm__ uint32_t* page, uint32_t w) {
    const uint32_t tail = st->tail[w];
    uint32_t seen = st->seen[w];
    if (!G && tail == seen) return 0u;
    auto* p = page + w * (kWsgDoneStride / sizeof(uint32_t));
#ifdef __CCE__
    uint32_t observed = seen;
    if (tail != seen) observed = Bulk ? st->snapshot[w * (kWsgDoneStride / sizeof(uint32_t))] : asc_ldcg(p);
#else
    uint32_t observed = tail == seen ? seen : MemOps::load32(p);
#endif
    if (observed > tail) {
        add_local(&st->error, 1u);
        if (!G) return kUnifiedRingCap;
        observed = seen;
    }
#ifdef __CCE__
    if constexpr (G) {
        // One full warp. All lanes use the same two append cursors and
        // rank each retired G1 slice by domain without atomics on s_tail.
        uint32_t q0 = st->s_tail[0], q1 = st->s_tail[1];
        while (asc_ballot(seen < observed)) {
            const bool active = seen < observed;
            const uint32_t task = active ? st->map[w][seen & kUnifiedRingMask] : 0u;
            const uint32_t slot = task & 511u;
            const bool g1 = active && !(task >> 31u);
            const bool d0 = g1 && (task >> 25u) < st->split[slot];
            const uint32_t left = asc_ballot(d0), right = asc_ballot(g1 && !d0);
            if (g1) {
                const uint32_t rank = __popc((d0 ? left : right) & ((1u << w) - 1u));
                const uint32_t pos = ((d0 ? q0 : q1) + rank) & kUnifiedSQMask;
                const uint32_t shared = ((st->input[slot] >> 41u) & 31u) == kWsgShared;
                st->s_queue[d0 ? 0u : 1u][pos] = task | (shared << 31u);
            }
            q0 += __popc(left);
            q1 += __popc(right);
            if (active) {
                retire_task(st, w, task);
                ++seen;
            }
        }
        if (w == 0u) {
            st->s_tail[0] = q0;
            st->s_tail[1] = q1;
        }
    } else {
        while (seen < observed) {
            retire_task(st, w, st->map[w][seen & kUnifiedRingMask]);
            ++seen;
        }
    }
#else
    while (seen < observed) retire(st, w, ++seen);
#endif
    st->seen[w] = seen;
    return tail - seen;
}

template <class MemOps>
DG_WSG_LANE bool probe_input(StatePtr st, __gm__ uint64_t* inputs, uint32_t s) {
    const uint32_t gen = st->await_gen[s];
    if (!gen) return false;
#ifdef __CCE__
    const uint64_t word = asc_ldcg(inputs + s);
#else
    const uint64_t word = MemOps::load64(inputs + s);
#endif
    if ((word >> 48u) != gen) return false;
    st->input[s] = word;
    st->await_gen[s] = 0u;
    return true;
}

#ifdef __CCE__
__simt_vf__ __aicore__ __launch_bounds__(32) inline void vf_init(StatePtr st) {
    const uint32_t w = threadIdx.x;
    // The map, input, S queues and range tables are initialized on demand.
    st->tail[w] = st->seen[w] = st->tail[w + 32u] = st->seen[w + 32u] = 0u;
    st->w_retired[w] = 0u;
    if (w < kUnifiedMaxW) st->busy[w] = st->step[w] = 0u;
    for (uint32_t s = w; s < kUnifiedMaxBlocks; s += 32u) st->await_gen[s] = 1u;
    if (w < 4u) {
        st->discovered[w] = 0u;
        for (uint32_t i = 0; i < 3; ++i) st->completed[i][w] = 0u;
    }
    if (w < 2u) st->s_head[w] = st->s_tail[w] = 0u;
    if (w == 0u) st->error = st->w_changed = 0u;
}

template <bool Bulk>
__simt_vf__ __aicore__ __launch_bounds__(32) inline void vf_poll(
    StatePtr st, __gm__ uint32_t* page, __gm__ uint64_t* inputs, uint32_t slots
) {
    const uint32_t w = threadIdx.x;
    const uint32_t g = harvest<DeviceMemOps, Bulk, true>(st, page, w);
    const uint32_t ws = harvest<DeviceMemOps, Bulk>(st, page, w + 32u);
    for (uint32_t i = 0; i < slots; i += 32u) {
        const bool ready = i + w < slots && probe_input<DeviceMemOps>(st, inputs, i + w);
        const uint32_t bits = asc_ballot(ready);
        if (w == 0u) st->discovered[i >> 5u] = bits;
    }
    uint32_t g_space = 0u, s_space = 0u;
    const uint32_t dom = w & 1u;
    const uint32_t g_dom = st->g_domain[dom], s_dom = st->s_domain[dom];
    for (uint32_t level = 0; level < kUnifiedGDepth; ++level) {
        const uint32_t mask = asc_ballot(g <= level);
        if (w == 0u) st->depth_mask[level] = mask;
        g_space += __popc(mask & g_dom);
    }
    for (uint32_t level = 0; level < kUnifiedSDepth; ++level) {
        const uint32_t mask = asc_ballot(ws <= level) >> 16u;
        if (w == 0u) st->s_mask[level] = mask;
        s_space += __popc(mask & s_dom);
    }
    if (w < 2u) {
        st->g_space[w] = g_space;
        st->s_space[w] = s_space;
    }
}
#else
// CPU emulates the same warp-wide ballots and worker ownership.
template <class MemOps>
inline void poll_cpu(StatePtr st, uint32_t* page, uint64_t* inputs, uint32_t slots) {
    for (uint32_t w = 0; w < 64u; ++w) harvest<MemOps>(st, page, w);
    for (uint32_t s = 0; s < slots; ++s)
        if (probe_input<MemOps>(st, inputs, s)) st->discovered[s >> 5u] |= 1u << (s & 31u);
    for (uint32_t d = 0; d < 2; ++d) st->g_space[d] = st->s_space[d] = 0u;
    for (uint32_t base : {0u, kWsgSBase}) {
        const uint32_t depth = base ? kUnifiedSDepth : kUnifiedGDepth;
        for (uint32_t k = 0; k < depth; ++k) {
            uint32_t mask = 0u;
            for (uint32_t i = 0; i < (base ? 16u : 32u); ++i)
                if (st->tail[base+i] - st->seen[base+i] <= k) mask |= 1u << i;
            (base ? st->s_mask : st->depth_mask)[k] = mask;
            for (uint32_t d = 0; d < 2; ++d)
                (base ? st->s_space : st->g_space)[d] +=
                    __builtin_popcount(mask & (base ? st->s_domain : st->g_domain)[d]);
        }
    }
}
#endif
DG_WSG_LANE uint32_t pop(uint32_t x) {
#ifdef __CCE__
    return __popc(x);
#else
    return __builtin_popcount(x);
#endif
}

template <class MemOps>
DG_WSG_LANE void send(StatePtr st, __gm__ uint64_t* rings, uint32_t w, uint32_t map, uint64_t word) {
    const uint32_t tail = st->tail[w]++;
    const uint32_t idx = tail & kUnifiedRingMask;
    st->map[w][idx] = map;
    const uint64_t epoch = (tail / kUnifiedRingCap) % 255u + 1u;
    auto* dst = rings + w * (kSignalStrideBytes / sizeof(uint64_t)) + idx;
#ifdef __CCE__
    asc_stcg(reinterpret_cast<__gm__ unsigned long int*>(dst), static_cast<unsigned long int>(word | (epoch << 56u)));
#else
    MemOps::store64(dst, word | (epoch << 56u));
#endif
}

// Prefix rank over depth masks, then over lanes in this domain. A lane
// with several credits writes consecutive slots; stale masks cannot leak
// into the next round because poll replaces every level before issue.
template <class MemOps, bool S>
DG_WSG_LANE void distribute(StatePtr st, __gm__ uint64_t* rings, uint32_t lane) {
    const uint32_t bit = 1u << lane;
    const uint32_t d0 = S ? st->s_domain[0] : st->g_domain[0];
    const uint32_t dom = (d0 & bit) ? 0u : 1u;
    const uint32_t domain = S ? st->s_domain[dom] : st->g_domain[dom];
    if (!(bit & domain)) return;
    const uint32_t count = S ? st->s_count[dom] : st->g_count[dom];
    uint32_t base = 0u, run = 0u;
    for (uint32_t level = 0u; level < (S ? kUnifiedSDepth : kUnifiedGDepth) && base < count; ++level) {
        const uint32_t mask = domain & (S ? st->s_mask[level] : st->depth_mask[level]);
        const uint32_t rank = base + pop(mask & (bit - 1u));
        base += pop(mask);
        if (!(mask & bit) || rank >= count) continue;
        if constexpr (S) {
            const uint32_t payload = st->s_queue[dom][(st->s_head[dom] + rank) & kUnifiedSQMask];
            send<MemOps>(st, rings, kWsgSBase + lane, payload, payload);
        } else {
            while (rank >= st->ranges[dom][run].end) ++run;
            const uint32_t tile = rank + st->ranges[dom][run].start;
            const uint64_t word = st->ranges[dom][run].word | (uint64_t{tile} << 43u);
            const uint32_t map = (uint32_t(word) & 0xffffu) | ((uint32_t(word >> 34u) & 511u) << 16u) |
                                 (tile << 25u) | ((uint32_t(word >> 51u) & 1u) << 31u);
            send<MemOps>(st, rings, lane, map, word);
        }
    }
}

template <class MemOps>
DG_WSG_LANE void issue_lane(StatePtr st, __gm__ uint64_t* rings, uint32_t w, bool stop) {
    if (stop) {
        if ((st->g_domain[0] | st->g_domain[1]) & (1u << w))
            send<MemOps>(st, rings, w, 0u, 3ull << 50u);
        if (w < 16u) {
            send<MemOps>(st, rings, kWsgWBase + w, 0u, 1ull << 41u);
            if ((st->s_domain[0] | st->s_domain[1]) & (1u << w))
                send<MemOps>(st, rings, kWsgSBase + w, 0u, 1ull << 32u);
        }
        return;
    }

    distribute<MemOps, false>(st, rings, w);
    if (w < 16u) distribute<MemOps, true>(st, rings, w);
    if (w < st->workers && !st->busy[w]) {
        const uint32_t t = st->step[w];
        if (t >= st->weights || !(st->w_allow & (1u << t))) return;
        const uint32_t id = st->w_id[t], layer = id & 1u;
        const uint32_t k = st->w_k[layer];
        const uint32_t d = st->w_dom[w], rank = st->w_rank[w], size = st->w_size[d];
        const uint32_t base = d ? st->w_split[t] * k : 0u;
        const uint32_t count = (d ? st->w_n[layer] : st->w_split[t]) * k - base;
        const uint32_t begin = base + count * rank / size;
        const uint32_t end = base + count * (rank + 1u) / size;
        const uint64_t word = id | (uint64_t{begin} << 13u) | (uint64_t{end} << 27u);
        st->busy[w] = 1u;
        send<MemOps>(st, rings, kWsgWBase + w, w, word);
    }
}
#undef DG_WSG_LANE

#ifdef __CCE__
__simt_vf__ __aicore__ __launch_bounds__(32) inline void vf_issue(StatePtr st, __gm__ uint64_t* rings, bool stop) {
    issue_lane<DeviceMemOps>(st, rings, threadIdx.x, stop);
}

__aicore__ inline void before_vf() {
    asc_sync_data_barrier(DSB_UB);
    asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID7);
    asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID7);
}

__aicore__ inline void after_vf() {
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID7);
    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID7);
    asc_sync_data_barrier(DSB_UB);
}
#endif

template <class MemOps>
__aicore__ inline void issue(StatePtr st, __gm__ uint64_t* rings, bool stop) {
#ifdef __CCE__
    before_vf();
    asc_vf_call<vf_issue>(cce::dim3(32u), st, rings, stop);
    after_vf();
#else
    for (uint32_t i = 0; i < 32; ++i) issue_lane<MemOps>(st, rings, i, stop);
#endif
}

struct Block {
    uint32_t slot, gen, b, first, valid, expert, kind;
    uint32_t next[2], split, tiles;
    uint32_t layer, flags;
};

__aicore__ inline uint32_t expected_mask(uint32_t n) {
    return n == 32u ? ~0u : ((1u << n) - 1u);
}

}  // namespace wsg

// One SIMT poll/reduction, scalar block admission, one SIMT publication.
// Neither cold start nor partially full queues have a per-tile scalar path.
template <typename MemOps>
__attribute__((noinline)) __aicore__ void run_unified_wsg_dispatcher(
    const RunConfig& cfg, uint32_t ns_work, TaskScratchPtr scratch
) {
#ifdef __CCE__
    if ASCEND_IS_AIC { return; }
    auto* st = reinterpret_cast<wsg::StatePtr>(scratch);
    asc_vf_call<wsg::vf_init>(cce::dim3(32u), st);
    wsg::after_vf();
#else
    auto* st = ::new (scratch) wsg::State{};
    for (auto& gen : st->await_gen) gen = 1u;
#endif
    const auto& r = cfg.regions;
    const uint64_t ws = cfg.workspace_base;
    const uint32_t ep = cfg.epoch;
    const uint32_t B = cfg.shape.num_block_slots, L = cfg.shape.local_experts();
    const uint32_t A = cfg.shape.a_routed(), As = cfg.shape.a_shared(), O = cfg.shape.num_z_slices();
    const uint32_t ng = cfg.pool_map.pool_size[static_cast<uint32_t>(PoolId::kG)];
    const uint32_t nw = cfg.pool_map.pool_size[static_cast<uint32_t>(PoolId::kW)];
    const uint32_t ring = wpool_ring_slots(cfg.reserved);
    const bool parity = (cfg.reserved & 524288u) != 0u;
    const bool direct_y = (cfg.flags & kFlagGmmDirectSharedAtomicY) && cfg.shape.num_shared_experts == 1u &&
                          !cfg.output_is_fp32 && !cfg.enable_rms_norm && cfg.output_y;
    auto* page = wsg_done_ptr(ws, r.g_private, 0u);
    auto* inputs = wsg_input_ptr(ws, r.g_private, 0u);
    auto* rings = unified_line_u64(ws, r.g_private, kUnifiedGRingLine);
    auto* shutdown = unified_line_u32(ws, r.g_private, kUnifiedShutdownLine);
    auto* error = unified_line_u32(ws, r.g_private, kUnifiedWorkerErrFlagLine);
    GmmCompletionPublisher<MemOps> completion(cfg);

    uint32_t gm[2]{}, sm[2]{};
    for (uint32_t i = 0; i < kMaxAICores; ++i) {
        const uint32_t id = cfg.pool_map.aic_local_id[i];
        if (cfg.pool_map.aic_pool[i] == uint32_t(PoolId::kG) && id < ng)
            gm[i / kNumAICoresPerDomain] |= 1u << id;
    }
    uint32_t wc[2]{};
    for (uint32_t i = 0; i < kMaxAIVCores; ++i) {
        const uint32_t id = cfg.pool_map.aiv_local_id[i];
        const uint32_t pool = cfg.pool_map.aiv_pool[i];
        if (pool == uint32_t(PoolId::kS) && id < ns_work)
            sm[i / (2u * kNumAICoresPerDomain)] |= 1u << id;
        if (pool == uint32_t(PoolId::kW) && id < nw) {
            const uint32_t d = i / (2u * kNumAICoresPerDomain);
            st->w_dom[id] = d;
            st->w_rank[id] = wc[d]++;
        }
    }
    for (uint32_t d = 0; d < 2; ++d) {
        st->w_size[d] = wc[d];
        st->g_domain[d] = gm[d];
        st->s_domain[d] = sm[d];
    }
    st->workers = nw;
    st->weights = L * 2u;
    st->w_n[0] = A;
    st->w_n[1] = O;
    st->w_k[0] = cfg.shape.hidden / kMxGroupSize;
    st->w_k[1] = cfg.shape.intermediate_hidden / kMxGroupSize;
    // W1 progress must not depend on W2Free for a retained FIFO entry.
    uint32_t waiting_weights = 0u;
    uint32_t dependents[2][kUnifiedMaxExperts]{};
    uint32_t allowed = 0u;
    for (uint32_t t = 0; t < L * 2u; ++t) {
        uint32_t ly, ex;
        decode_weight_task(t, L, cfg.reserved & 16u, ring, ly, ex);
        const uint32_t slot = ring ? ex % ring : ex;
        const uint32_t n = ly ? O : A;
        st->w_split[t] = !wc[0] ? 0u : !wc[1] ? n : half_domain_split_n(n, ex, parity);
        st->w_id[t] = ly | (ex << 1u) | (slot << 7u);
        if (ring && ex >= ring) dependents[ly][ex - ring] = 1u << t;
        else allowed |= 1u << t;
        waiting_weights |= 1u << t;
    }
    uint32_t weights_ready[2]{}, weights_free[2]{};
    uint32_t unknown = (1u << L) - 1u;
    uint32_t expected[kUnifiedMaxExperts]{};
    uint32_t retired[2][kUnifiedMaxExperts]{};
    auto update_free = [&](uint32_t layer, uint32_t e) __aicore__ {
        const uint32_t bit = 1u << e;
        if ((unknown & bit) || retired[layer][e] != expected[e]) return;
        if (!(weights_free[layer] & bit)) {
            weights_free[layer] |= bit;
            MemOps::store32(signal_ptr(ws, layer ? r.w2_free : r.w1_free, e), ep);
        }
        if (weights_ready[layer] & bit) allowed |= dependents[layer][e];
    };

    wsg::Block blocks[kUnifiedMaxBlocks];
    uint64_t g1[kUnifiedMaxExperts][2]{}, g2[kUnifiedMaxExperts][2]{};
    uint64_t shared1[2]{}, shared2[2]{};
    uint32_t g1_mask = 0u, g2_mask = 0u;
    Gmm2ReadyFifo fifo{};
    uint32_t discovered = 0u, completed = 0u, total = 0u, shared = 0u;
    uint32_t reserved = 0u, round = 0u;
    bool dend = false, wend = false, send = false, tail = false;
    // Only partially assigned blocks survive in this list. Credits are
    // reserved before exposing G1, even if the corresponding S queue is empty.
    uint8_t pending[kUnifiedMaxBlocks];
    uint32_t partial = 0u;
    uint32_t window = wsg::kFirstWindow;
    bool drain_published = false;
    for (;;) {
        if ((round++ & 7u) == 0u && (MemOps::load32(error) || any_abort_active<MemOps>(cfg))) break;
        if (!dend && MemOps::load32(signal_ptr(ws, r.d_end, 0u)) == ep) {
            MemOps::barrier_ddr();
            total = MemOps::load32(signal_ptr(ws, r.nblocks, 0u));
            dend = true;
        }
        for (uint32_t mask = unknown; mask; mask &= mask - 1u) {
            const uint32_t e = __builtin_ctz(mask);
            const auto* ec = expert_count_slot_ptr(ws, r, e);
            if (MemOps::load32(&ec->ready_epoch) != ep) continue;
            MemOps::barrier_ddr();
            expected[e] = MemOps::load32(&ec->count);
            unknown &= ~(1u << e);
            update_free(0u, e);
            update_free(1u, e);
        }

        // Launch a first wave without unpacking the whole input upfront.
        // Expand regardless of holes, and keep probing every missing slot.
        const uint32_t slots = dend && discovered == total ? 0u : (window < B ? window : B);
        if (window < B) window += 8u;
#ifdef __CCE__
        wsg::before_vf();
        if (cfg.w_pace_flags & kWsgPaceFlagBulkDone) {
            asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID3);
            asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID3);
            asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(st->snapshot),
                                 reinterpret_cast<__gm__ uint8_t*>(page), 1, kWsgDoneBytes, 0, 0, false,
                                 asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, kWsgDoneBytes, kWsgDoneBytes);
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID3);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID3);
            asc_vf_call<wsg::vf_poll<true>>(cce::dim3(32u), st, page, inputs, slots);
        } else {
            asc_vf_call<wsg::vf_poll<false>>(cce::dim3(32u), st, page, inputs, slots);
        }
        wsg::after_vf();
#else
        wsg::poll_cpu<MemOps>(st, page, inputs, slots);
#endif
        if (st->error) {
            publish_pool_error_and_abort<MemOps>(cfg, PoolId::kG, ErrorCode::kInvalidParamOrRoute,
                                                 ObjectKind::kNone, kNone, 0u, st->error);
            break;
        }
        // AICs may already have finished seq=1. Generate the same assignments
        // through the normal issuer to install their retirement records before
        // the next poll. Early shared blocks always start at generation one.
        if (round == 1u && wsg::wave0_enabled(cfg)) {
            for (uint32_t s = 0; s < wsg::kFirstWindow; ++s) {
                const uint32_t first = s * kBlockM;
                const uint32_t rem = cfg.shape.num_tokens - first;
                st->input[s] = wsg_pack_input(1u, kNone, first, rem < kBlockM ? rem : kBlockM);
                st->await_gen[s] = 0u;
            }
            st->discovered[0] |= (1u << wsg::kFirstWindow) - 1u;
        }
        if (slots) {
            for (uint32_t i = 0; i < slots; i += 32u) {
                uint32_t active = st->discovered[i >> 5u];
                if (!active) continue;
                st->discovered[i >> 5u] = 0u;
                MemOps::barrier_ddr();
                while (active) {
                    const uint32_t s = i + __builtin_ctz(active);
                    active &= active - 1u;
                    const uint64_t word = st->input[s];
                    auto& b = blocks[s];
                    b.slot = s;
                    b.gen = word >> 48u;
                    b.b = (b.gen - 1u) * B + s;
                    b.valid = (word >> 32u) & 511u;
                    b.first = static_cast<uint32_t>(word);
                    const uint32_t e = (word >> 41u) & 31u;
                    if ((e >= L && e != kWsgShared) || b.valid == 0u || b.valid > kBlockM || b.gen > 127u) {
                        st->error = 1u;
                        break;
                    }
                    b.kind = e == kWsgShared;
                    b.expert = b.kind ? kNone : e;
                    const uint32_t n = b.kind ? As : A;
                    st->split[s] = !sm[0] ? 0u : !sm[1] ? n : half_domain_split_n(n, b.kind ? b.b : e, parity);
                    st->expected[0][s] = st->expected[1][s] = wsg::expected_mask(n);
                    st->expected[2][s] = wsg::expected_mask(O);
                    st->done[0][s] = st->done[1][s] = st->done[2][s] = 0u;
                    ++discovered;
                    if (b.kind) {
                        ++shared;
                        detail::u3_mset(shared1, s);
                    } else {
                        detail::u3_mset(g1[e], s);
                        g1_mask |= 1u << e;
                    }
                }
            }
            if (st->error) {
                publish_pool_error_and_abort<MemOps>(cfg, PoolId::kG, ErrorCode::kInvalidParamOrRoute,
                                                     ObjectKind::kNone, kNone, L, kNone);
                break;
            }
        }

        // Only the last contributing lane reports an event to scalar admission.
        uint32_t changed = st->w_changed;
        st->w_changed = 0u;
        waiting_weights &= ~changed;
        while (changed) {
            const uint32_t t = __builtin_ctz(changed);
            changed &= changed - 1u;
            const uint32_t id = st->w_id[t], layer = id & 1u, e = (id >> 1u) & 63u;
            weights_ready[layer] |= 1u << e;
            MemOps::store32(signal_ptr(ws, layer ? r.w2_ready : r.w1_ready, e), 1u);
            update_free(layer, e);
        }
        if (!wend && !waiting_weights) {
            MemOps::store32(signal_ptr(ws, r.w_end, 0u), ep);
            wend = true;
        }
        for (uint32_t phase = 0; phase < 3u; ++phase) {
            for (uint32_t i = 0; i < B; i += 32u) {
                uint32_t bits = st->completed[phase][i >> 5u];
                if (!bits) continue;
                st->completed[phase][i >> 5u] = 0u;
                while (bits) {
                    const uint32_t s = i + __builtin_ctz(bits);
                    bits &= bits - 1u;
                    auto& b = blocks[s];
                    if (phase == 1u) {
                        if (b.kind) detail::u3_mset(shared2, s);
                        else {
                            detail::u3_mset(g2[b.expert], s);
                            g2_mask |= 1u << b.expert;
                        }
                    } else {
                        if (!b.kind) {
                            const uint32_t ly = phase >> 1u;
                            ++retired[ly][b.expert];
                            update_free(ly, b.expert);
                        }
                        if (phase == 2u) {
                            completion.complete(b);
                            st->await_gen[s] = b.gen + 1u;
                            ++completed;
                        }
                    }
                }
            }
        }
        const bool drain = dend && fifo.g1_issued == total;
        if (drain && !send && !reserved && st->s_tail[0] == st->s_head[0] && st->s_tail[1] == st->s_head[1]) {
            bool s_idle = true;
            for (uint32_t d = 0; d < 2; ++d)
                s_idle &= st->s_space[d] == __builtin_popcount(sm[d]) * kUnifiedSDepth;
            if (s_idle) {
                MemOps::store32(signal_ptr(ws, r.s_end, 0u), ep);
                send = true;
            }
        }
        if (dend && completed == total && wend && send && !unknown) {
            if (MemOps::load32(error) || any_abort_active<MemOps>(cfg)) break;
            MemOps::barrier_ddr();
            MemOps::store32(signal_ptr(ws, r.g_end, 0u), ep);
            wsg::issue<MemOps>(st, rings, true);
            MemOps::barrier_ddr();
            MemOps::store32(shutdown, 1u);
            return;
        }

        fifo.collect(g2_mask, g2, weights_ready[1], [](uint32_t) __aicore__ { return true; });
        uint32_t capacity[2], runs[2]{};
        for (uint32_t d = 0; d < 2; ++d) {
            capacity[d] = st->g_space[d];
            st->g_count[d] = 0u;
            const uint32_t ready = st->s_tail[d] - st->s_head[d];
            const uint32_t n = ready < st->s_space[d] ? ready : st->s_space[d];
            st->s_count[d] = n;
            reserved -= n;
        }
        st->w_allow = allowed;
        auto open = [&](uint32_t s, uint32_t layer) __aicore__ {
            auto& b = blocks[s];
            b.layer = layer;
            b.tiles = layer == 2u ? O : b.kind ? As : A;
            b.split = !gm[0] ? 0u : !gm[1] ? b.tiles :
                      half_domain_split_n(b.tiles, b.kind ? b.b : b.expert, parity);
            b.next[0] = 0u;
            b.next[1] = b.split;
            b.flags = 0u;
            if (!b.kind && !(unknown & (1u << b.expert)) &&
                retired[layer - 1u][b.expert] + 1u == expected[b.expert])
                b.flags = (cfg.reserved & 67108864u) ? 5u : 1u;
            if (layer == 1u) reserved += b.tiles;
        };
        auto has_space = [&]() __aicore__ {
            return (capacity[0] && runs[0] < kUnifiedJobCap) || (capacity[1] && runs[1] < kUnifiedJobCap);
        };
        // Each interval is exclusive. Cross-domain borrowing consumes the
        // remaining suffix only after that job's two local assignments.
        auto reserve = [&](uint32_t s) __aicore__ -> bool {
            auto& b = blocks[s];
            const bool steal = !(cfg.reserved & 262144u) &&
                               (b.kind || !(cfg.reserved & 1048576u));
            const bool tail_steal = (cfg.reserved & 2097152u) && drain;
            for (uint32_t i = 0; i < (steal || tail_steal ? 4u : 2u); ++i) {
                const uint32_t src = i & 1u;
                const uint32_t d = src ^ (i >> 1u);
                const uint32_t left = (src ? b.tiles : b.split) - b.next[src];
                if (!left || !capacity[d] || runs[d] == kUnifiedJobCap) continue;
                const uint32_t take = left < capacity[d] ? left : capacity[d];
                auto& part = st->ranges[d][runs[d]++];
                const uint32_t begin = st->g_count[d];
                part.start = b.next[src] - begin;  // unsigned offset added to lane rank
                part.end = begin + take;
                part.word = unified_pack_g_u64(s, b.gen, b.expert, b.first, b.valid, 0u, b.layer, b.kind,
                                                b.flags | ((i >> 1u) << 1u), 1u) & ((1ull << 56u) - 1u);
                st->g_count[d] = begin + take;
                capacity[d] -= take;
                b.next[src] += take;
            }
            return b.next[0] == b.split && b.next[1] == b.tiles;
        };

        // FIFO admission is observed even when no worker has credit. Advance
        // the head only after both domains have reserved its final tile.
        while (has_space()) {
            if (fifo.admitted == fifo.issued) {
                if (!fifo.can_admit(dend, total)) break;
                open(fifo.next_slot(), 2u);
                ++fifo.admitted;
            }
            if (!reserve(fifo.slots[fifo.issued % kUnifiedMaxBlocks])) break;
            ++fifo.issued;
        }

        uint32_t keep = 0u;
        for (uint32_t j = 0; j < partial; ++j) {
            const uint32_t s = pending[j];
            if (!has_space() || !reserve(s)) pending[keep++] = static_cast<uint8_t>(s);
            else if (blocks[s].layer == 1u) ++fifo.g1_issued;
        }
        partial = keep;
        const bool all_routed = dend && discovered == total && fifo.issued + shared == total;
        if (all_routed && !tail && drain) {
            tail = true;
            if (direct_y && (cfg.flags & kFlagEarlyPoolWReduce))
                MemOps::store32(routed_tail_ready_ptr(ws, r), ep);
        }
        if (drain && !drain_published) {
            drain_published = true;
            MemOps::store32(unified_line_u32(ws, r.g_private, kUnifiedTailDrainLine), 1u);
        }

        while (has_space()) {
            const uint32_t eligible = g1_mask & weights_ready[0];
            uint32_t s, layer = 1u;
            if ((shared1[0] | shared1[1]) && reserved + As <= kUnifiedSQCap) {
                s = detail::u3_mfirst(shared1);
                detail::u3_mclr(shared1, s);
            } else if (eligible && reserved + A <= kUnifiedSQCap) {
                const uint32_t e = __builtin_ctz(eligible);
                s = detail::u3_mfirst(g1[e]);
                detail::u3_mclr(g1[e], s);
                if (!(g1[e][0] | g1[e][1])) g1_mask &= ~(1u << e);
            } else if ((shared2[0] | shared2[1]) &&
                       (all_routed || (!direct_y && (drain || discovered - completed + 1u >= B)))) {
                s = detail::u3_mfirst(shared2);
                detail::u3_mclr(shared2, s);
                layer = 2u;
            } else break;
            open(s, layer);
            if (!reserve(s)) pending[partial++] = static_cast<uint8_t>(s);
            else if (layer == 1u) ++fifo.g1_issued;
        }

        // Poll cannot see a new tail until every lane has published its words.
        if (st->g_count[0] || st->g_count[1] || st->s_count[0] || st->s_count[1] || !wend) {
            wsg::issue<MemOps>(st, rings, false);
            for (uint32_t d = 0; d < 2; ++d) st->s_head[d] += st->s_count[d];
        } else {
            MemOps::backoff(8u);
        }
    }
    MemOps::store32(shutdown, 2u);
    MemOps::barrier_ddr();
}

}  // namespace deep_gemm::megamoe_pooled
