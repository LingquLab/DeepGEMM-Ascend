#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// MegaMoE v2 layered public header 2/6: Host/Device shared POD structs and static_assert ABI locks.
// Maintained by ③ GMM; co-reviewed across all five pools (README.md §7.1).

#include <cstddef>
#include <cstdint>

#include <deep_gemm/megamoe_pooled/constants.hpp>

namespace deep_gemm::megamoe_pooled {

// -----------------------------------------------------------------------------
// Binary-exact cross-module POD structures
// -----------------------------------------------------------------------------

struct alignas(128) SignalSlot {
    uint32_t value;
    uint8_t reserved[124];
};
static_assert(sizeof(SignalSlot) == 128u);
static_assert(offsetof(SignalSlot, value) == 0u);

struct BlockDesc {
    uint32_t epoch;
    uint32_t b;
    uint32_t kind;    // 0 = routed, 1 = shared
    uint32_t expert;  // local routed expert id [0, L), or kNone for shared
    uint32_t first;   // first row in expert (routed) or local token start (shared)
    uint32_t valid;   // [1, kBlockM]
};
static_assert(sizeof(BlockDesc) == 24u);

struct alignas(128) BlockSlot {
    BlockDesc desc;                        // bytes 0..23   (24 B)
    uint64_t x1_inbox_base;                // bytes 24..31  (8 B) d_recv_inbox X payload base
    uint32_t x1_seg_count;                 // bytes 32..35  (4 B) 0 = regions.x1, 1..4 = zero-copy segs
    uint32_t x1_inbox_row_stride;          // bytes 36..39  (4 B) inbox X row stride in bytes (H or H+sf)
    uint64_t x1_segs[kMaxZeroCopyX1Segs];  // bytes 40..71  (32 B) packed segment descriptors
    uint8_t reserved[56];                  // bytes 72..127 (56 B)
};
static_assert(sizeof(BlockSlot) == 128u);
static_assert(offsetof(BlockSlot, desc) == 0u);
static_assert(offsetof(BlockSlot, x1_inbox_base) == 24u);
static_assert(offsetof(BlockSlot, x1_seg_count) == 32u);
static_assert(offsetof(BlockSlot, x1_inbox_row_stride) == 36u);
static_assert(offsetof(BlockSlot, x1_segs) == 40u);
static_assert(kBlockM <= 255u, "Zero-copy X1 segment dst_m/len fit in uint8");

__aicore__ constexpr uint64_t pack_x1_seg_desc(
    uint32_t row0, uint32_t dst_m, uint32_t len, bool from_inbox
) {
    return static_cast<uint64_t>(row0) |
           (static_cast<uint64_t>(dst_m & 0xffu) << 32u) |
           (static_cast<uint64_t>(len & 0xffu) << 40u) |
           (from_inbox ? (uint64_t{1} << 48u) : 0ull);
}
__aicore__ constexpr uint32_t x1_seg_row0(uint64_t d) { return static_cast<uint32_t>(d & 0xffffffffull); }
__aicore__ constexpr uint32_t x1_seg_dst_m(uint64_t d) { return static_cast<uint32_t>((d >> 32u) & 0xffu); }
__aicore__ constexpr uint32_t x1_seg_len(uint64_t d) { return static_cast<uint32_t>((d >> 40u) & 0xffu); }
__aicore__ constexpr bool x1_seg_from_inbox(uint64_t d) { return ((d >> 48u) & 1ull) != 0ull; }

struct RowDesc {
    uint32_t src_rank;
    uint32_t token;
    uint32_t topk_pos;
    uint32_t return_id;
    float alpha;
};
static_assert(sizeof(RowDesc) == 20u);
static_assert(offsetof(RowDesc, alpha) == 16u);

// 128 B isolated ExpertBlockCount slot (I-01 confirmed):
// D writes count (including 0) -> DSB_DDR -> asc_store_dev(&ready_epoch, epoch).
struct alignas(128) ExpertBlockCountSlot {
    uint32_t count;
    uint32_t ready_epoch;
    uint8_t reserved[120];
};
static_assert(sizeof(ExpertBlockCountSlot) == 128u);
static_assert(offsetof(ExpertBlockCountSlot, count) == 0u);
static_assert(offsetof(ExpertBlockCountSlot, ready_epoch) == 4u);

// 128 B isolated Error slot (MM-005): bytes 0..31 hold 8 uint32 fields; bytes 32..127 zero.
struct ErrorRecord {
    uint32_t epoch;
    uint32_t code;
    uint32_t object_kind;
    uint32_t object_id;
    uint32_t expected;
    uint32_t observed;
    uint32_t origin_rank;
    uint32_t origin_pool;
};
static_assert(sizeof(ErrorRecord) == 32u);

struct alignas(128) ErrorSlot {
    ErrorRecord record;
    uint8_t reserved[96];
};
static_assert(sizeof(ErrorSlot) == 128u);
static_assert(offsetof(ErrorSlot, record) == 0u);

// Configurable AIC + AIV PoolMap (MM-013)
struct PoolMap {
    uint32_t pool_size[kNumPools];
    uint32_t aic_pool[kMaxAICores];
    uint32_t aic_local_id[kMaxAICores];
    uint32_t aiv_pool[kMaxAIVCores];
    uint32_t aiv_local_id[kMaxAIVCores];
};

// Explicit communication channel descriptor (MM-009, MM-014, TileXRChannel-compatible)
struct CommChannelDesc {
    uint32_t owner_pool;             // PoolId::kD or PoolId::kC
    uint32_t backend;                // CommBackend
    uint32_t direction;              // CommDirection
    uint32_t peer_rank;
    uint32_t device_id;
    uint32_t domain_id;
    uint32_t physical_sq_id;         // Meaningful when backend != kLocalCopy
    uint32_t physical_cq_id;         // Meaningful when backend != kLocalCopy
    uint32_t queue_depth;
    uint32_t owner_worker_id;        // Single queue manager within owner_pool
    uint64_t channel_handle;         // Backend descriptor / TileXRChannel pointer
    uint64_t local_reg_base;         // Registered local send-source base
    uint64_t local_reg_bytes;
    uint64_t local_src_offset;       // Explicit offset relative to local_reg_base
    uint64_t local_src_bytes;
    uint64_t remote_reg_base;        // Registered remote writable base
    uint64_t remote_reg_bytes;
    uint64_t remote_active_offset;   // Explicit offset relative to remote_reg_base
    uint64_t remote_active_bytes;
    uint64_t remote_ctrl_offset;     // Explicit offset for return/abort control area
    uint64_t remote_ctrl_bytes;
    uint32_t explicit_payload_base;  // Must be 1 (forbids implicit +4 MiB shifts)
    uint32_t reserved;
};

struct CommTable {
    uint64_t channels_ptr;
    uint32_t num_channels;
    uint32_t reserved;
};

struct ShapeConfig {
    uint32_t num_ranks;
    uint32_t rank;
    uint32_t num_experts;
    uint32_t num_shared_experts;       // 0, 1, or 2
    uint32_t num_tokens;               // Actual T[r] <= num_max_tokens_per_rank
    uint32_t num_max_tokens_per_rank;  // Tmax >= 1
    uint32_t num_topk;                 // 1 <= P <= 32
    uint32_t hidden;                   // H > 0, H % 1024 == 0
    uint32_t intermediate_hidden;      // I >= 512, I % 256 == 0
    uint32_t num_block_slots;          // B >= 1
    uint32_t legacy_24bit_pack;        // 1 to enforce R*Tmax*P < 2^24 (MM-011)

    __aicore__ constexpr uint32_t local_experts() const { return num_experts / num_ranks; }
    __aicore__ constexpr uint32_t shared_intermediate() const { return num_shared_experts * intermediate_hidden; }
    __aicore__ constexpr uint32_t j_max() const {
        const uint32_t sj = shared_intermediate();
        return sj > intermediate_hidden ? sj : intermediate_hidden;
    }
    __aicore__ constexpr uint32_t a_routed() const { return intermediate_hidden / (kBlockN / 2u); }
    __aicore__ constexpr uint32_t a_shared() const { return shared_intermediate() / (kBlockN / 2u); }
    __aicore__ constexpr uint32_t a_max() const { return j_max() / (kBlockN / 2u); }
    __aicore__ constexpr uint32_t num_z_slices() const { return hidden / kBlockN; }
    __aicore__ constexpr uint32_t num_k_gmm1() const { return hidden / kBlockK; }
    __aicore__ constexpr uint32_t num_k_gmm2_routed() const { return intermediate_hidden / kBlockK; }
    __aicore__ constexpr uint32_t num_k_gmm2_shared() const { return shared_intermediate() / kBlockK; }
};

struct RegionEntry {
    uint64_t offset;
    uint64_t bytes;
    uint32_t elem_stride;
    uint32_t addr_space;  // AddressSpace
};

struct PoolPrivateSizes {
    uint64_t g_private_bytes = 0u;
    uint64_t w_private_bytes = 0u;
    uint64_t s_private_bytes = 0u;
    uint64_t c_private_progress_bytes = 0u;
    uint64_t c_send_staging_bytes = 0u;
    uint64_t d_send_staging_bytes = 0u;
    uint64_t d_recv_inbox_bytes = 0u;
    uint64_t c_return_ctrl_bytes = 0u;
};

// Complete five-pool GM layout table. All regions are 128 B aligned and disjoint.
// Local signals + local control descriptors are grouped in a contiguous range
// [local_signal_zero_begin, local_signal_zero_begin + local_signal_zero_bytes)
// so entry zeroing NEVER touches cross-rank receive/return banks (MM-006).
struct RegionTable {
    // 1. Local data buffers (not zeroed by signal reset)
    RegionEntry x1;
    RegionEntry sf1;
    RegionEntry w1_pool;
    RegionEntry w2_pool;
    RegionEntry gu;
    RegionEntry x2;
    RegionEntry sf2;
    RegionEntry z;
    RegionEntry shared_out;
    RegionEntry row_desc;
    RegionEntry expect_mask;
    RegionEntry return_map;

    // 2. Local descriptors & 128 B isolated signals (zeroed per epoch before launch)
    uint64_t local_signal_zero_begin;
    uint64_t local_signal_zero_bytes;

    RegionEntry block_desc;          // [B] x 128 B
    RegionEntry expert_block_count;  // [L] x 128 B
    RegionEntry nblocks;             // [1] x 128 B

    // Block-level signals (128 B each)
    RegionEntry plan_ready;          // [B]
    RegionEntry x_ready;             // [B]
    RegionEntry gu_ready;            // [B * Amax]
    RegionEntry act_ready;           // [B * Amax]
    RegionEntry z_ready;             // [B * O]
    RegionEntry g_done;              // [B]
    RegionEntry block_free;          // [B]

    // Fixed 3+3 weight pool signals (A2 only, 128 B each, no A1 reservation)
    RegionEntry w1_ready;            // [3]
    RegionEntry w2_ready;            // [3]
    RegionEntry w1_free;             // [3]
    RegionEntry w2_free;             // [3]

    // Global lifecycle signals (128 B each)
    RegionEntry route_ready;         // [1]
    RegionEntry d_end;               // [1]
    RegionEntry w_end;               // [1]
    RegionEntry s_end;               // [1]
    RegionEntry g_end;               // [1]
    RegionEntry c_end;               // [1]

    // Error / Abort (128 B each)
    RegionEntry error_slots;         // [5] x 128 B
    RegionEntry abort_slots;         // [5] x 128 B
    RegionEntry local_stop;          // [1] x 128 B

    // G/W/S-pool private runtime control (zeroed alongside local signals, MM-017)
    RegionEntry g_private;
    RegionEntry w_private;
    RegionEntry s_private;

    // 3. Cross-rank / symmetric & pool-private communication regions (NOT zeroed by local signal reset)
    RegionEntry peer_abort;          // [R] x 128 B
    RegionEntry return_buf;          // [P * Tmax, H] BF16
    RegionEntry c_return_ctrl;
    RegionEntry c_private_progress;
    RegionEntry c_send_staging;
    RegionEntry d_send_staging;
    RegionEntry d_recv_inbox;

    uint64_t total_bytes;
};

struct WorkspacePlan {
    bool ok;
    RegionTable regions;
    uint64_t total_bytes;
};

struct RunConfig {
    uint32_t protocol_version;
    uint32_t epoch;
    uint32_t last_used_epoch;
    uint32_t flags;

    ShapeConfig shape;
    PoolMap pool_map;
    RegionTable regions;

    // Base GM pointers (stored as uint64_t for clean Host/Device POD sharing)
    uint64_t workspace_base;
    uint64_t workspace_bytes;

    // External read-only inputs (shared zero-copy reads input_x / input_x_sf directly, MM-012)
    uint64_t input_x;
    uint64_t input_x_sf;
    uint64_t topk_idx;
    uint64_t topk_weights;

    // External read-only preprocessed weights and scale factors
    uint64_t w4_l1;
    uint64_t wsf_l1;
    uint64_t w4_l2;
    uint64_t wsf_l2;
    uint64_t shared_w1;
    uint64_t shared_wsf1;
    uint64_t shared_w2;
    uint64_t shared_wsf2;

    // Final output & optional RMSNorm
    uint64_t output_y;
    uint64_t rms_weight;
    float activation_clamp;
    float rms_eps;
    uint32_t output_is_fp32;
    uint32_t enable_rms_norm;

    // Optional Dispatch stats outputs (MM-010; 0 = disabled)
    uint64_t expert_recv_stats;
    uint64_t cumulative_local_expert_recv_stats;

    // Communication channel table (MM-009/014)
    uint64_t comm_channels_ptr;
    uint32_t num_comm_channels;

    // GMM-internal optional toggles (I-05: configurable for Ascend A5 ablation)
    uint32_t gmm_dynamic_l2_evict;
    uint32_t gmm_deferred_fix_publish;
    uint32_t gmm_trace_enabled;
    uint64_t gmm_trace_buf;
    uint32_t gmm_trace_capacity;
    uint32_t reserved;
    uint64_t timeout_cycles;  // 0 = disabled or pool default wait timeout (ErrorCode::kWaitTimeout)
};

}  // namespace deep_gemm::megamoe_pooled
