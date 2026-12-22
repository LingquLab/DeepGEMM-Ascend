#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// C-private workspace/UB planning and launch checks. Public descriptors and
// offsets always come from common.hpp; no private cross-pool ABI is defined.
#include <deep_gemm/megamoe_pooled/common.hpp>

namespace deep_gemm::megamoe_pooled::combine {

#ifndef DEEP_GEMM_COMBINE_SEND_WORKERS
#define DEEP_GEMM_COMBINE_SEND_WORKERS 0
#endif
#ifndef DEEP_GEMM_COMBINE_SLICE_CHANNELS
#define DEEP_GEMM_COMBINE_SLICE_CHANNELS 0
#endif
inline constexpr uint32_t kWqeBatch = 64u;
inline constexpr uint32_t kQueueBytes = kWqeBatch * 64u;
inline constexpr uint32_t kCopyOffset = 2u * kQueueBytes;
inline constexpr uint32_t kScratchBytes = kCopyOffset + 4096u;
// Dedicated Send AIVs use only the first 32 B of the synchronous copy
// scratch for control. Single-AIV synchronous payloads need all 4096 B.
inline constexpr uint32_t kRowCacheOffset = kCopyOffset + 128u;
inline constexpr uint32_t kRowCacheBytes = kScratchBytes - kRowCacheOffset;
static_assert(kRowCacheOffset + kRowSlotBytes <= kScratchBytes);

// R3: dedicated Reduce workers can reuse the Send row area after the
// snapshot's RunConfig copy. The two input stages start at kScratchBytes.
struct TokenPlan { uint32_t ids[6], count; };
static_assert(sizeof(TokenPlan) == 28u);
inline constexpr uint32_t kPlanCacheOffset = kRowCacheOffset;
inline constexpr uint32_t kPlanCapacity = (kScratchBytes - kPlanCacheOffset) / sizeof(TokenPlan);
static_assert(kPlanCacheOffset % alignof(TokenPlan) == 0u && kPlanCapacity >= 32u);

struct CachedPeer {
    uint64_t header[6];  // header[0..4]: TileXR WRITE SQE; header[5]: validated remote ctrl_base
    uint64_t return_base;
    uint32_t backend, local_token;
};
static_assert(sizeof(CachedPeer) == 64u);
inline constexpr uint64_t kWaitCycles = 60000000000ull;

struct Groups {
    uint32_t send, reduce;
};
__aicore__ inline Groups groups(uint32_t n) {
    if (!n || n > kMaxAIVCores) return {};
    if (n == 1u) return {1u, 1u};
    const uint32_t s = DEEP_GEMM_COMBINE_SEND_WORKERS != 0 ?
        DEEP_GEMM_COMBINE_SEND_WORKERS : n / 2u;
    return s > 0u && s < n ? Groups{s, n - s} : Groups{};
}

struct ReduceRange {
    uint32_t begin, end, stride;
    __aicore__ uint32_t count() const {
        return begin < end ? 1u + (end - 1u - begin) / stride : 0u;
    }
};

// Collaborative Reduce (Stage 9A): all N AIVs participate in Reduce, including
// S0 (advance_finish() runs in parallel and only gates CEnd on reduced). With
// Per-sender Piggyback Ready, Send workers post cross-node Ready early, drain
// deferred MTE, pre-fetch token plans while waiting on all_ready(), and enter
// Reduce simultaneously with dedicated Reduce workers, so an equal 1:1
// contiguous split minimizes tail Reduce tokens per AIV (64 vs 76 on EP32).
__aicore__ inline uint32_t reduce_workers(uint32_t n) { return n <= 1u ? 1u : n; }
__aicore__ inline uint32_t reduce_slot(uint32_t id, uint32_t n) {
    if (n <= 1u) return 0u;
    const auto g = groups(n);
    return id >= g.send ? id - g.send : g.reduce + id;
}
__aicore__ inline ReduceRange reduce_range(uint32_t id, uint32_t n, uint32_t num_tokens) {
    if (!num_tokens) return {0u, 0u, 1u};
    if (n <= 1u) return {0u, num_tokens, 1u};
    const auto g = groups(n);
    if (!g.send || !g.reduce) return {num_tokens, num_tokens, 1u};
    const uint32_t slot = reduce_slot(id, n);
    const uint32_t q = num_tokens / n, r = num_tokens % n;
    const uint32_t begin = slot * q + (slot < r ? slot : r);
    return {begin, begin + q + (slot < r ? 1u : 0u), 1u};
}

inline constexpr uint32_t kNumWaves = 4u;
inline constexpr uint32_t kWaveMinMaxTokens = 64u;
inline constexpr uint32_t kMaxPiggybackSenders = 8u;
inline constexpr uint32_t kMaxWaveBlocks = 64u;
inline constexpr uint32_t kMaxWaveRows = 1024u;
inline constexpr uint32_t kWaveMaxWqes = 576u;
inline constexpr uint32_t kWaveMaxReadyWqes = kWqeBatch;

__aicore__ inline bool wave_reduce_enabled(const ShapeConfig& s, uint32_t workers) {
    const auto g = groups(workers);
    return workers > 1u && g.send > 1u && g.send <= kMaxPiggybackSenders &&
           s.num_max_tokens_per_rank >= kWaveMinMaxTokens && !s.num_shared_experts;
}
__aicore__ inline uint32_t wave_ctrl_word_base(uint32_t wave) {
    // Final wave (kNumWaves - 1) lives at words [0, 8) for 100% compatibility
    // with 1-wave Piggyback Ready and Host checks; early waves 0..2 live at
    // 32-byte-aligned words 8, 16, 24 inside the 128 B c_return_ctrl slot.
    return (wave + 1u == kNumWaves) ? 0u : (wave + 1u) * kMaxPiggybackSenders;
}
__aicore__ inline ReduceRange wave_reduce_range(uint32_t id, uint32_t n, uint32_t num_tokens,
                                                uint32_t max_tokens, uint32_t wave) {
    const uint32_t stride = (max_tokens + kNumWaves - 1u) / kNumWaves;
    uint32_t w_begin = wave * stride;
    uint32_t w_end = w_begin + stride;
    if (w_begin > num_tokens) w_begin = num_tokens;
    if (w_end > num_tokens) w_end = num_tokens;
    const uint32_t count = w_end - w_begin;
    if (!count) return {w_begin, w_begin, 1u};
    const uint32_t slot = reduce_slot(id, n);
    const uint32_t q = count / n, r = count % n;
    const uint32_t begin = w_begin + slot * q + (slot < r ? slot : r);
    return {begin, begin + q + (slot < r ? 1u : 0u), 1u};
}
__aicore__ inline uint32_t reduce_total_tokens(uint32_t id, uint32_t n, const ShapeConfig& s) {
    if (!wave_reduce_enabled(s, n)) return reduce_range(id, n, s.num_tokens).count();
    uint32_t total = 0u;
    for (uint32_t w = 0u; w < kNumWaves; ++w)
        total += wave_reduce_range(id, n, s.num_tokens, s.num_max_tokens_per_rank, w).count();
    return total;
}

struct Segment { uint32_t begin, end; };
__aicore__ inline Segment partition(uint32_t valid, uint32_t b, uint32_t id, uint32_t n) {
    const uint32_t q = valid / n, rem = valid % n;
    // Rotate starting worker every block even when valid % n == 0 so
    // contiguous 16-row segments balance MTE and URMA rows across all Send
    // workers on EP32/EP64 while keeping prepare_rows() compact (320 B/block).
    const uint32_t first = b % n;
    const uint32_t i = (id + n - first) % n;
    const uint32_t begin = i * q + (i < rem ? i : rem);
    return {begin, begin + q + (i < rem ? 1u : 0u)};
}

// Reserved for compatibility with workspace images prepared before S1.
// Send progress now lives entirely in the worker's Engine.
struct SlotTask {
    uint32_t generation, next, end, reserved;
    uint64_t completion;
};

struct PeerChannelIndex {
    uint32_t data, abort;
};
static_assert(sizeof(PeerChannelIndex) == 8u);

struct PrivateLayout {
    uint64_t data_done, notify_done, mte_done, reduce_done, errors, tasks;
    uint64_t peer_channels, peer_channel_stride, bytes;
    __aicore__ uint64_t send_done(uint32_t s, uint32_t i, Groups g) const {
        return uint64_t{s} * g.send + i;
    }
};
__aicore__ inline PrivateLayout private_layout(uint32_t slots, uint32_t workers, uint32_t ranks) {
    const auto g = groups(workers);
    PrivateLayout p{};
    p.data_done = uint64_t{slots} * g.send;
    p.notify_done = p.data_done + g.send;
    p.mte_done = p.notify_done + g.send;
    p.reduce_done = p.mte_done + uint64_t{kNumWaves} * g.send;
    p.errors = p.reduce_done + reduce_workers(workers);
    p.tasks = (p.errors + workers) * kSignalStrideBytes;
    uint64_t bytes = 0;
    if (!checked_mul_u64(uint64_t{slots} * g.send, sizeof(SlotTask), bytes) ||
        !checked_add_u64(p.tasks, bytes, bytes) ||
        !checked_align_up_u64(bytes, kRegionAlignBytes, p.peer_channels) ||
        !checked_align_up_u64(uint64_t{ranks} * sizeof(PeerChannelIndex),
            kRegionAlignBytes, p.peer_channel_stride) ||
        !checked_mul_u64(g.send, p.peer_channel_stride, bytes) ||
        !checked_add_u64(p.peer_channels, bytes, p.bytes)) p.bytes = 0;
    return p;
}

struct UBPlan {
    uint32_t q, input[2], output[2], weight, square, used;
    bool ok;
};

// Send MTE uses hardware PipeEvent IDs [0, kMaxSendMteStages); IDs 5, 6, 7
// are reserved for synchronous mte_copy, Queue::flush, and metadata MTE2 loads.
inline constexpr uint32_t kMaxSendMteStages = 5u;
inline constexpr uint32_t kRowBatchBlocks = 12u;
inline constexpr uint32_t kRampUpBlocks = 2u;
inline constexpr uint32_t kSimtThreads = 192u;
inline constexpr uint32_t kSimtWarps = kSimtThreads / 32u;
inline constexpr uint32_t kSimtMaxRows = kSimtThreads;
inline constexpr uint32_t kMaxDoorbellWqes = kWaveMaxWqes;
inline constexpr uint32_t kMaxDeferredMteJobs = 512u;
inline constexpr uint32_t kDeferredMteBytes = kMaxDeferredMteJobs * 16u;
inline constexpr uint32_t kSimtStopResultOffset = kCopyOffset + 64u;
inline constexpr uint32_t kSimtReadyResultOffset = kCopyOffset + 96u;
static_assert(kSimtStopResultOffset + 32u <= kSimtReadyResultOffset);
static_assert(kSimtReadyResultOffset + 32u <= kRowCacheOffset);

struct alignas(64) SimtWaveHeader {
    uint64_t z_base, z_bytes;
    uint64_t self_return_base, return_bytes;
    uint64_t max_return_id;
    uint32_t row_bytes, num_ranks, self_rank, max_tokens, num_tokens, num_topk;
    uint32_t block_count, total_rows, start_head, uniform16;
    uint32_t wave_lo, wave_hi, validate_all, max_wqes, max_mte, reserved0;
    uint32_t slot[kMaxWaveBlocks];
    uint32_t begin[kMaxWaveBlocks];
    uint32_t ub_offset[kMaxWaveBlocks];
    uint32_t row_prefix[kMaxWaveBlocks + 1u];
    uint32_t bad_flag, urma_count, mte_count, reserved1;
};
static_assert(sizeof(SimtWaveHeader) <= 1536u);

inline constexpr uint32_t kWaveHeaderOffset = 0u;
inline constexpr uint32_t kWaveRowCacheOffset = 1536u;
inline constexpr uint32_t kWaveRowCacheBytes = kMaxWaveRows * sizeof(RowDesc) + kMaxWaveBlocks * 32u;
inline constexpr uint32_t kWaveWqeOutOffset = kWaveRowCacheOffset + kWaveRowCacheBytes;
inline constexpr uint32_t kWaveWqeOutBytes = (kWaveMaxWqes + kWaveMaxReadyWqes) * 64u;
inline constexpr uint32_t kWaveWorkspaceBytes = kWaveWqeOutOffset + kWaveWqeOutBytes;
static_assert(kWaveRowCacheOffset % 64u == 0u && kWaveWqeOutOffset % 64u == 0u &&
              kWaveWorkspaceBytes % 64u == 0u);

struct PreparedBlock {
    uint32_t block, slot, begin, end, kind, ub_offset;
};

struct SimtMteJob {
    uint64_t src, dst;
};
static_assert(sizeof(SimtMteJob) == 16u);

struct alignas(64) SimtBatchHeader {
    uint64_t z_base, z_bytes;
    uint64_t self_return_base, return_bytes;
    uint64_t shared_out_base, shared_out_bytes;
    uint64_t max_return_id;
    uint32_t row_bytes, num_ranks, self_rank, max_tokens, num_tokens, num_topk;
    uint32_t block_count, total_rows, start_head, uniform16;
    uint32_t slot[kRowBatchBlocks];
    uint32_t begin[kRowBatchBlocks];
    uint32_t kind[kRowBatchBlocks];
    uint32_t ub_offset[kRowBatchBlocks];
    uint32_t row_prefix[kRowBatchBlocks + 1u];
    uint32_t bad_flag, urma_count, mte_count, reserved;
    uint32_t block_urma_end[kRowBatchBlocks];
};
static_assert(sizeof(SimtBatchHeader) <= 512u);

inline constexpr uint32_t kSimtHeaderOffset = 0u;
inline constexpr uint32_t kSimtScratchOffset = 512u;
inline constexpr uint32_t kSimtMteJobsOffset = 1536u;
inline constexpr uint32_t kSimtWqeOutOffset = 4608u;
inline constexpr uint32_t kSimtWorkspaceBytes = kSimtWqeOutOffset + kSimtMaxRows * 64u;
static_assert(kSimtScratchOffset + (kSimtMaxRows + 32u) * sizeof(uint32_t) <= kSimtMteJobsOffset);
static_assert(kSimtMteJobsOffset + kSimtMaxRows * sizeof(SimtMteJob) == kSimtWqeOutOffset);
static_assert(kSimtWorkspaceBytes == 16896u && kSimtWorkspaceBytes % 64u == 0u);

struct SendUBPlan {
    uint32_t row_bytes, stride, buffer[kMaxSendMteStages], stages, peers, simt, deferred_mte, wave, used;
    bool ok;
};
__aicore__ inline SendUBPlan send_ub_plan(uint32_t hidden, uint32_t ranks = 1u) {
    SendUBPlan p{};
    uint64_t row = 0, stride = 0, payload = 0, used = 0;
    if (!hidden || !checked_mul_u64(hidden, sizeof(uint16_t), row) ||
        !checked_align_up_u64(row, kRegionAlignBytes, stride) ||
        !checked_mul_u64(stride, 2u, payload) ||
        !checked_add_u64(kScratchBytes, payload, used) || used > UBSizeBytes) return p;
    p.row_bytes = static_cast<uint32_t>(row);
    p.stride = static_cast<uint32_t>(stride);
    p.buffer[0] = kScratchBytes;
    p.buffer[1] = kScratchBytes + p.stride;
    p.stages = 2u;
    const uint64_t peer_bytes = (ranks > 1u && ranks <= kMaxRanks) ? uint64_t{ranks} * sizeof(CachedPeer) : 0u;
    const uint64_t reserve = peer_bytes && peer_bytes <= UBSizeBytes - used ? peer_bytes : 0u;
    while (p.stages < kMaxSendMteStages && stride <= UBSizeBytes - used - reserve) {
        p.buffer[p.stages] = static_cast<uint32_t>(used);
        ++p.stages;
        used += stride;
    }
    p.used = static_cast<uint32_t>(used);
    if (peer_bytes && peer_bytes <= UBSizeBytes - used) {
        p.peers = p.used;
        p.used += static_cast<uint32_t>(peer_bytes);
        if (kSimtWorkspaceBytes <= UBSizeBytes - p.used) {
            p.simt = p.used;
            p.used += kSimtWorkspaceBytes;
            if (kDeferredMteBytes <= UBSizeBytes - p.used) {
                p.deferred_mte = p.used;
                p.used += kDeferredMteBytes;
                if (kWaveWorkspaceBytes <= UBSizeBytes - p.used) {
                    p.wave = p.used;
                    p.used += kWaveWorkspaceBytes;
                }
            }
        }
    }
    p.ok = true;
    return p;
}

// I5 standalone allocation: contiguous worker rows, then one binding word
// per sender. Zero means unpublished, kNone means all peers use MTE, and
// other values encode the first URMA peer + 1 (peer zero is valid).
struct PeerTable {
    uint32_t senders, ranks;
    __aicore__ uint32_t row_bytes() const { return ranks * sizeof(CachedPeer); }
    __aicore__ uint32_t offset(uint32_t worker) const { return worker * ranks; }
    __aicore__ uint32_t binding_offset() const { return senders * row_bytes(); }
    __aicore__ uint32_t bytes() const { return binding_offset() + senders * sizeof(uint32_t); }
    __aicore__ bool valid(uint32_t word, uint32_t self) const {
        return word == kNone || (word && word <= ranks && word - 1u != self);
    }
    __aicore__ __gm__ uint32_t* bindings(__gm__ CachedPeer* table) const {
        return reinterpret_cast<__gm__ uint32_t*>(table + offset(senders));
    }
};
__aicore__ inline PeerTable peer_table(const RunConfig& run) {
    const uint32_t n = run.pool_map.pool_size[static_cast<uint32_t>(PoolId::kC)];
    if (n <= 1u || !send_ub_plan(run.shape.hidden, run.shape.num_ranks).peers) return {};
    return {groups(n).send, run.shape.num_ranks};
}

__aicore__ inline UBPlan ub_plan(const ShapeConfig& s, bool fp32, bool rms,
                                 uint32_t forced_q = DEEP_GEMM_COMBINE_SLICE_CHANNELS) {
    UBPlan p{};
    const uint64_t h = s.hidden, d = fp32 ? 4u : 2u;
    const uint64_t k = s.num_topk + (s.num_shared_experts != 0u);
    const uint64_t fixed = 2u * h * d + (rms ? h * d + 256u : 0u);
    const uint64_t available = UBSizeBytes - kScratchBytes;
    if (!k || fixed >= available) return p;
    // A BF16 vector is 128 channels on the repository's dav-3510 C API path.
    const uint64_t maximum = ((available - fixed) / (4u * k) / 128u) * 128u;
    uint64_t q = maximum < h ? maximum : h;
    if (forced_q) {
        if (forced_q % 128u || forced_q > q) return p;
        q = forced_q;
    }
    if (!q) return p;
    p.q = static_cast<uint32_t>(q);
    p.input[0] = kScratchBytes;
    p.input[1] = p.input[0] + static_cast<uint32_t>(2u * k * q);
    p.output[0] = p.input[1] + static_cast<uint32_t>(2u * k * q);
    p.output[1] = p.output[0] + static_cast<uint32_t>(h * d);
    p.weight = p.output[1] + static_cast<uint32_t>(h * d);
    p.square = p.weight + static_cast<uint32_t>(rms ? h * d : 0u);
    p.used = p.square + (rms ? 256u : 0u);
    p.ok = p.used <= UBSizeBytes;
    return p;
}

__aicore__ inline PoolPrivateSizes private_sizes(const ShapeConfig& s, uint32_t workers) {
    PoolPrivateSizes p{};
    p.c_private_progress_bytes = private_layout(s.num_block_slots, workers, s.num_ranks).bytes;
    p.c_return_ctrl_bytes = uint64_t{s.num_ranks} * kSignalStrideBytes;
    // Immutable registered epoch words for Ready and PeerAbort, not Z staging.
    p.c_send_staging_bytes = uint64_t{groups(workers).send} * kSignalStrideBytes;
    return p;
}

__aicore__ inline bool contains(uint64_t capacity, uint64_t off, uint64_t bytes) {
    return off <= capacity && bytes <= capacity - off;
}
// TileXR getters add a peer-dependent offset to each table base. A null base
// can therefore produce a non-null result. Check bases before computing entries.
template <class Info>
__aicore__ inline bool valid_udma_info(__gm__ const Info* info, uint32_t qp, uint32_t max_qps) {
    return info && qp < info->qpNum && info->qpNum <= max_qps &&
        info->sqPtr && info->scqPtr && info->memPtr;
}
template <class SQ, class CQ>
__aicore__ inline bool valid_queue_pair(__gm__ const SQ* sq, __gm__ const CQ* cq, uint32_t depth) {
    return sq && cq && sq->depth == depth;
}
template <class Remote>
__aicore__ inline bool valid_remote_memory(__gm__ const Remote* remote) {
    return remote && remote->eidAddr;
}
// Logical SQ counters wrap at uint32, while physical indices wrap at depth.
__aicore__ inline bool completion_span(uint32_t tail, uint32_t committed,
                                      uint32_t entry, uint32_t depth, uint32_t& delta) {
    if (!depth || !static_cast<uint32_t>(committed - tail) || committed - tail > depth) return false;
    delta = (entry % depth + depth - tail % depth) % depth + 1u;
    return delta <= committed - tail;
}
__aicore__ inline bool registered_source(__gm__ const CommChannelDesc& c, uint64_t address, uint64_t bytes) {
    uint64_t end = 0, base = 0;
    return contains(c.local_reg_bytes, c.local_src_offset, c.local_src_bytes) &&
        checked_add_u64(c.local_reg_base, c.local_reg_bytes, end) &&
        checked_add_u64(c.local_reg_base, c.local_src_offset, base) &&
        address >= base && contains(c.local_src_bytes, address - base, bytes);
}
__aicore__ inline bool remote_address(__gm__ const CommChannelDesc& c, bool control,
                                     uint64_t off, uint64_t bytes, uint64_t& address) {
    const uint64_t active = control ? c.remote_ctrl_offset : c.remote_active_offset;
    const uint64_t size = control ? c.remote_ctrl_bytes : c.remote_active_bytes;
    uint64_t end = 0;
    return contains(c.remote_reg_bytes, active, size) && contains(size, off, bytes) &&
        checked_add_u64(c.remote_reg_base, c.remote_reg_bytes, end) &&
        checked_add_u64(c.remote_reg_base, active, address) &&
        checked_add_u64(address, off, address);
}

#ifndef __CCE__
struct RemoteRegion {
    uint64_t begin, end;
};

// Normalize the advertised registration mapping before comparing regions:
// different registration bases/offsets may describe the same target bytes.
inline RemoteRegion remote_region(const CommChannelDesc& channel, bool control, uint64_t minimum_bytes) {
    const uint64_t bytes = control ? channel.remote_ctrl_bytes : channel.remote_active_bytes;
    uint64_t begin = 0;
    if (bytes < minimum_bytes || !remote_address(channel, control, 0, bytes, begin))
        throw std::invalid_argument("Combine remote region capacity or registration");
    if (control && begin % kSignalStrideBytes != 0u)
        throw std::invalid_argument("Combine remote control region not 128 B aligned");
    // remote_address checked the entire interval and the registration's end.
    return {begin, begin + bytes};
}

inline bool overlaps(RemoteRegion a, RemoteRegion b) {
    return a.begin < b.end && b.begin < a.end;
}

inline bool same_queue(const CommChannelDesc& a, const CommChannelDesc& b) {
    return a.device_id == b.device_id && a.domain_id == b.domain_id &&
        a.physical_sq_id == b.physical_sq_id && a.physical_cq_id == b.physical_cq_id &&
        a.queue_depth == b.queue_depth;
}

// Initialize a CPU-accessible workspace image after retirement, before the
// entry copies it to GM and announces writable. Never dereference a device
// allocation from Host. Device-only launchers perform the equivalent ACL reset.
inline void initialize_host_workspace(const RunConfig& run, void* host_workspace) {
    const uint32_t n = run.pool_map.pool_size[static_cast<uint32_t>(PoolId::kC)];
    const auto p = private_sizes(run.shape, n);
    if (!host_workspace || !n || !groups(n).send || !groups(n).reduce || !p.c_private_progress_bytes ||
        run.regions.c_private_progress.bytes < p.c_private_progress_bytes ||
        run.regions.c_return_ctrl.bytes < p.c_return_ctrl_bytes ||
        run.regions.c_send_staging.bytes < p.c_send_staging_bytes)
        throw std::invalid_argument("Combine private workspace capacity");
    const auto host_base = reinterpret_cast<uintptr_t>(host_workspace);
    std::memset(region_ptr<uint8_t>(host_base, run.regions.c_private_progress), 0,
                static_cast<size_t>(p.c_private_progress_bytes));
    std::memset(region_ptr<uint8_t>(host_base, run.regions.c_return_ctrl), 0,
                static_cast<size_t>(p.c_return_ctrl_bytes));
    std::memset(region_ptr<uint8_t>(host_base, run.regions.c_send_staging), 0,
                static_cast<size_t>(p.c_send_staging_bytes));
    for (uint32_t i = 0; i < groups(n).send; ++i) {
        auto* slot = signal_ptr(host_base, run.regions.c_send_staging, i);
        for (uint32_t w = 0; w < kMaxPiggybackSenders; ++w) slot[w] = run.epoch;
    }
}

inline void validate(const RunConfig& run) {
    validate_run_config(run);
    const auto& s = run.shape;
    const uint32_t n = run.pool_map.pool_size[static_cast<uint32_t>(PoolId::kC)];
    if (!n || n > kMaxAIVCores || !groups(n).send || !groups(n).reduce ||
        groups(n).send > n || (n > 1u && groups(n).send >= n))
        throw std::invalid_argument("Combine Send/Reduce groups");
    const auto sizes = private_sizes(s, n);
    if (!sizes.c_private_progress_bytes ||
        run.regions.c_private_progress.bytes < sizes.c_private_progress_bytes ||
        run.regions.c_return_ctrl.bytes < sizes.c_return_ctrl_bytes ||
        run.regions.c_send_staging.bytes < sizes.c_send_staging_bytes ||
        !ub_plan(s, run.output_is_fp32 != 0, run.enable_rms_norm != 0).ok ||
        (n > 1u && !send_ub_plan(s.hidden).ok))
        throw std::invalid_argument("Combine GM/UB capacity");
    const auto required = compute_workspace_layout(s, sizes);
    const RegionEntry actual[] = {run.regions.z, run.regions.row_desc, run.regions.block_desc,
        run.regions.expect_mask, run.regions.return_map, run.regions.return_buf, run.regions.shared_out,
        run.regions.plan_ready, run.regions.g_done, run.regions.block_free, run.regions.route_ready,
        run.regions.d_end, run.regions.c_end, run.regions.nblocks, run.regions.error_slots,
        run.regions.abort_slots, run.regions.local_stop, run.regions.peer_abort};
    const RegionEntry expected[] = {required.regions.z, required.regions.row_desc, required.regions.block_desc,
        required.regions.expect_mask, required.regions.return_map, required.regions.return_buf, required.regions.shared_out,
        required.regions.plan_ready, required.regions.g_done, required.regions.block_free, required.regions.route_ready,
        required.regions.d_end, required.regions.c_end, required.regions.nblocks, required.regions.error_slots,
        required.regions.abort_slots, required.regions.local_stop, required.regions.peer_abort};
    for (uint32_t i = 0; i < sizeof(actual) / sizeof(actual[0]); ++i)
        if (!required.ok || actual[i].bytes < expected[i].bytes)
            throw std::invalid_argument("Combine public region capacity");
    uint64_t output_end = 0;
    if ((s.num_tokens && (!run.output_y || run.output_y % (run.output_is_fp32 ? 4u : 2u))) ||
        !checked_add_u64(run.output_y, uint64_t{s.num_tokens} * s.hidden * (run.output_is_fp32 ? 4u : 2u), output_end) ||
        run.output_is_fp32 > 1u || run.enable_rms_norm > 1u ||
        (run.enable_rms_norm && (!run.rms_weight || !(run.rms_eps > 0.f))))
        throw std::invalid_argument("Combine output/RMS parameters");
    const auto* channels = reinterpret_cast<const CommChannelDesc*>(run.comm_channels_ptr);
    RemoteRegion peer_return[kMaxRanks]{}, peer_ready[kMaxRanks]{};
    const uint64_t control_bytes = uint64_t{s.num_ranks} * kSignalStrideBytes;
    for (uint32_t worker = 0; worker < groups(n).send; ++worker) {
        const CommChannelDesc* queue = nullptr;
        for (uint32_t peer = 0; peer < s.num_ranks; ++peer) {
            if (peer == s.rank) continue;
            const CommChannelDesc* channel = nullptr;
            for (uint32_t i = 0; i < run.num_comm_channels; ++i) {
                const auto& c = channels[i];
                if (c.owner_pool == static_cast<uint32_t>(PoolId::kC) &&
                    c.direction == static_cast<uint32_t>(CommDirection::kCombineReturn) &&
                    c.owner_worker_id == worker && c.peer_rank == peer) {
                    if (channel) throw std::invalid_argument("Combine duplicate peer channel");
                    channel = &c;
                }
            }
            if (!channel)
                throw std::invalid_argument("Combine missing peer Return/Ready channel");
            const auto& c = *channel;
            const auto returns = remote_region(c, false, run.regions.return_buf.bytes);
            const auto ready = remote_region(c, true, control_bytes);
            if (overlaps(returns, ready))
                throw std::invalid_argument("Combine peer Return and RankReady overlap");
            if (worker == 0u) {
                peer_return[peer] = returns;
                peer_ready[peer] = ready;
            } else {
                if (returns.begin != peer_return[peer].begin || returns.end != peer_return[peer].end)
                    throw std::invalid_argument("Combine Send workers disagree on peer Return region");
                if (ready.begin != peer_ready[peer].begin || ready.end != peer_ready[peer].end)
                    throw std::invalid_argument("Combine Send workers disagree on peer RankReady region");
            }
            if (c.backend > static_cast<uint32_t>(CommBackend::kTileXrUrma))
                throw std::invalid_argument("Combine unsupported backend");
            if (comm_backend_uses_qp(c.backend)) {
                if (!c.channel_handle || !c.queue_depth ||
                    !registered_source(c, run.workspace_base + run.regions.z.offset, run.regions.z.bytes) ||
                    !registered_source(c, run.workspace_base + run.regions.c_send_staging.offset +
                        uint64_t{worker} * kSignalStrideBytes, 4))
                    throw std::invalid_argument("Combine Z/epoch source registration");
                if (queue && !same_queue(*queue, c))
                    throw std::invalid_argument("Combine Send data QP or SQ depth mismatch");
                queue = channel;
            }
        }
    }
    const CommChannelDesc* abort_queue = nullptr;
    for (uint32_t peer = 0; peer < s.num_ranks; ++peer) {
        if (peer == s.rank) continue;
        const CommChannelDesc* abort = nullptr;
        for (uint32_t i = 0; i < run.num_comm_channels; ++i) {
            const auto& c = channels[i];
            if (c.owner_pool == static_cast<uint32_t>(PoolId::kC) &&
                c.direction == static_cast<uint32_t>(CommDirection::kAbortControl) && c.peer_rank == peer) {
                if (abort) throw std::invalid_argument("Combine duplicate abort channel");
                abort = &c;
            }
        }
        if (!abort || abort->owner_worker_id != 0u ||
            (comm_backend_uses_qp(abort->backend) && (!abort->channel_handle || !abort->queue_depth ||
                !registered_source(*abort, run.workspace_base + run.regions.c_send_staging.offset, 4))))
            throw std::invalid_argument("Combine S0 abort channel/source");
        const auto peer_abort = remote_region(*abort, true, control_bytes);
        if (overlaps(peer_abort, peer_return[peer]) || overlaps(peer_abort, peer_ready[peer]))
            throw std::invalid_argument("Combine peer PeerAbort overlaps Return or RankReady");
        if (abort->backend > static_cast<uint32_t>(CommBackend::kTileXrUrma))
            throw std::invalid_argument("Combine unsupported abort backend");
        if (comm_backend_uses_qp(abort->backend)) {
            if (abort_queue && !same_queue(*abort_queue, *abort))
                throw std::invalid_argument("Combine abort QP or SQ depth mismatch");
            abort_queue = abort;
        }
        for (uint32_t i = 0; i < run.num_comm_channels; ++i) {
            const auto& c = channels[i];
            if (comm_backend_uses_qp(c.backend) && comm_backend_uses_qp(abort->backend) &&
                c.device_id == abort->device_id && c.domain_id == abort->domain_id &&
                c.direction == static_cast<uint32_t>(CommDirection::kCombineReturn) &&
                (c.physical_sq_id == abort->physical_sq_id || c.physical_cq_id == abort->physical_cq_id))
                throw std::invalid_argument("Combine abort must have independent SQ and CQ");
        }
    }
}
#endif
}  // namespace deep_gemm::megamoe_pooled::combine
