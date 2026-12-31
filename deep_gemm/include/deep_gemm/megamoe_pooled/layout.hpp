#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// MegaMoE v2 layered public header 3/6: 64-bit pure inline slot/offset/pointer
// helpers and single authoritative compute_workspace_layout / build_region_table.
// Maintained by ③ GMM; co-reviewed by ①②④⑤ (README.md §7.1, §7.3).

#include <cstdint>

#include <deep_gemm/megamoe_pooled/types.hpp>

namespace deep_gemm::megamoe_pooled {

// -----------------------------------------------------------------------------
// 64-bit overflow-safe arithmetic helpers
// -----------------------------------------------------------------------------

__aicore__ constexpr bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (a > ~uint64_t{0} - b) return false;
    out = a + b;
    return true;
}

__aicore__ constexpr bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (a != 0u && b > ~uint64_t{0} / a) return false;
    out = a * b;
    return true;
}

__aicore__ constexpr bool checked_align_up_u64(uint64_t value, uint64_t alignment, uint64_t& out) {
    if (alignment == 0u) return false;
    const uint64_t rem = value % alignment;
    if (rem == 0u) {
        out = value;
        return true;
    }
    return checked_add_u64(value, alignment - rem, out);
}

// -----------------------------------------------------------------------------
// Combine dual-bank 512B-aligned return_buf / shared_out helpers (Stage 15B)
// -----------------------------------------------------------------------------

inline constexpr uint32_t kCombineReturnBankCount = 2u;
inline constexpr uint64_t kCombineReturnRowAlignBytes = 512u;
inline constexpr uint16_t kCombineSentinelBF16 = 0xffffu;
inline constexpr uint32_t kCombineSentinelU32 = 0xffffffffu;

__aicore__ constexpr bool compute_return_row_stride_bytes(uint32_t hidden, uint64_t& out) {
    uint64_t row_bytes = 0u;
    if (!checked_mul_u64(hidden, 2u, row_bytes)) return false;
    return checked_align_up_u64(row_bytes, kCombineReturnRowAlignBytes, out);
}

__aicore__ constexpr uint64_t return_row_stride_bytes(uint32_t hidden) {
    return (uint64_t{hidden} * 2u + (kCombineReturnRowAlignBytes - 1u)) & ~(kCombineReturnRowAlignBytes - 1u);
}

__aicore__ constexpr uint64_t return_row_stride_elems(uint32_t hidden) {
    return return_row_stride_bytes(hidden) >> 1u;
}

__aicore__ constexpr bool compute_return_bank_bytes(const ShapeConfig& cfg, uint64_t& out) {
    uint64_t p_tmax = 0u, row_stride = 0u;
    if (!checked_mul_u64(cfg.num_topk, cfg.num_max_tokens_per_rank, p_tmax)) return false;
    if (!compute_return_row_stride_bytes(cfg.hidden, row_stride)) return false;
    return checked_mul_u64(p_tmax, row_stride, out);
}

__aicore__ constexpr bool compute_shared_out_bank_bytes(const ShapeConfig& cfg, uint64_t& out) {
    if (cfg.num_shared_experts == 0u) {
        out = 0u;
        return true;
    }
    uint64_t row_stride = 0u;
    if (!compute_return_row_stride_bytes(cfg.hidden, row_stride)) return false;
    return checked_mul_u64(cfg.num_max_tokens_per_rank, row_stride, out);
}

__aicore__ constexpr uint64_t return_bank_offset(const ShapeConfig& cfg, uint32_t epoch, bool inactive = false) {
    const uint32_t bank = (epoch & 1u) ^ (inactive ? 1u : 0u);
    if (!bank) return 0u;
    return uint64_t{cfg.num_topk} * cfg.num_max_tokens_per_rank * return_row_stride_bytes(cfg.hidden);
}

__aicore__ constexpr uint64_t shared_out_bank_offset(const ShapeConfig& cfg, uint32_t epoch, bool inactive = false) {
    if (cfg.num_shared_experts == 0u) return 0u;
    const uint32_t bank = (epoch & 1u) ^ (inactive ? 1u : 0u);
    if (!bank) return 0u;
    return uint64_t{cfg.num_max_tokens_per_rank} * return_row_stride_bytes(cfg.hidden);
}

// -----------------------------------------------------------------------------
// Slot & generation mapping helpers (README.md §7.3)
// -----------------------------------------------------------------------------

__aicore__ constexpr uint32_t block_slot(uint32_t b, uint32_t B) { return b % B; }
__aicore__ constexpr uint32_t block_gen(uint32_t b, uint32_t B) { return 1u + b / B; }
__aicore__ constexpr uint32_t weight_slot(uint32_t local_expert) { return local_expert % kWeightPoolSlots; }
__aicore__ constexpr uint32_t weight_round(uint32_t local_expert) { return 1u + local_expert / kWeightPoolSlots; }

// Canonical consumption-wave expert order shared by Pool W (serial weight expansion)
// and Pool D (payload send order). Wave = pos / kWeightPoolSlots, slot = pos % kWeightPoolSlots.
#ifdef __CCE__
__simt_callee__
#endif
__aicore__ constexpr uint32_t consumption_wave_expert(uint32_t pos, uint32_t L) {
    return pos < L ? pos : L;
}
#ifdef __CCE__
__simt_callee__
#endif
__aicore__ constexpr uint32_t expert_to_consumption_pos(uint32_t local_expert, uint32_t L) {
    return local_expert < L ? local_expert : L;
}

// Descriptive aliases
__aicore__ constexpr uint32_t block_slot_for_b(uint32_t b, uint32_t B) { return block_slot(b, B); }
__aicore__ constexpr uint32_t block_gen_for_b(uint32_t b, uint32_t B) { return block_gen(b, B); }
__aicore__ constexpr uint32_t weight_slot_for_expert(uint32_t local_expert) { return weight_slot(local_expert); }
__aicore__ constexpr uint32_t weight_round_for_expert(uint32_t local_expert) { return weight_round(local_expert); }

// Half-domain N-tile split shared by Pool W (bit 17) and Pool G (claim_dom0 / claim_dom1):
// Half 0 owns [0, split_n), Half 1 owns [split_n, num_tiles).
// When parity_alt is true (bit 19) and num_tiles >= 2 is odd, odd parity_key flips ceil/floor
// (e.g. A_routed=9: even experts 0,2,4 -> 5:4; odd experts 1,3,5 -> 4:5), achieving exact
// 50:50 half-domain compute and L2 weight balance across every (2k, 2k+1) expert pair.
__aicore__ constexpr uint32_t half_domain_split_n(
    uint32_t num_tiles, uint32_t parity_key, bool parity_alt
) {
    if (num_tiles <= 1u) return num_tiles;
    return (parity_alt && ((parity_key & 1u) != 0u)) ? (num_tiles / 2u) : ((num_tiles + 1u) / 2u);
}

// -----------------------------------------------------------------------------
// 64-bit byte/element offset helpers (authoritative across all five pools)
// -----------------------------------------------------------------------------

__aicore__ constexpr uint64_t x1_byte_offset(uint32_t s, uint32_t m, uint32_t d, uint32_t H) {
    return (static_cast<uint64_t>(s) * kBlockM + m) * H + d;
}

__aicore__ constexpr uint64_t sf1_elem_offset(uint32_t s, uint32_t m, uint32_t sf_pair, uint32_t H) {
    return (static_cast<uint64_t>(s) * kBlockM + m) * (H / kMxSfDivisor) + sf_pair;
}

// W1Pool[3] (N = 2*I, K = H) and W2Pool[3] (N = H, K = I)
// Slice (n, k) relative to slot base is always (n * K + kBlockK * k) * kBlockN bytes.
__aicore__ constexpr uint64_t weight_tile_byte_offset(uint32_t n, uint32_t k_blk, uint32_t K) {
    return (static_cast<uint64_t>(n) * K + static_cast<uint64_t>(k_blk) * kBlockK) * kBlockN;
}

__aicore__ constexpr uint64_t w1_slot_bytes(uint32_t H, uint32_t I) {
    return static_cast<uint64_t>(2u) * I * H;
}

__aicore__ constexpr uint64_t w2_slot_bytes(uint32_t H, uint32_t I) {
    return static_cast<uint64_t>(I) * H;
}

__aicore__ constexpr uint64_t w_pool_slice_byte_offset(
    uint32_t slot, uint32_t n, uint32_t k_blk, uint32_t K, uint64_t per_slot_bytes
) {
    return static_cast<uint64_t>(slot) * per_slot_bytes + weight_tile_byte_offset(n, k_blk, K);
}

__aicore__ constexpr uint64_t w1_pool_slice_byte_offset(
    uint32_t slot, uint32_t n, uint32_t k_blk, uint32_t H, uint32_t I
) {
    return w_pool_slice_byte_offset(slot, n, k_blk, H, w1_slot_bytes(H, I));
}

__aicore__ constexpr uint64_t w2_pool_slice_byte_offset(
    uint32_t slot, uint32_t n, uint32_t k_blk, uint32_t H, uint32_t I
) {
    return w_pool_slice_byte_offset(slot, n, k_blk, I, w2_slot_bytes(H, I));
}

// K32-strip (32 rows x 512 cols) byte offsets for W1Pool/W2Pool and packed W4
__aicore__ constexpr uint64_t weight_k32_byte_offset(uint32_t n, uint32_t k32, uint32_t K) {
    return (static_cast<uint64_t>(n) * K + static_cast<uint64_t>(k32) * kMxGroupSize) * kBlockN;
}

__aicore__ constexpr uint64_t w_pool_k32_slice_byte_offset(
    uint32_t slot, uint32_t n, uint32_t k32, uint32_t K, uint64_t per_slot_bytes
) {
    return static_cast<uint64_t>(slot) * per_slot_bytes + weight_k32_byte_offset(n, k32, K);
}

__aicore__ constexpr uint64_t w1_pool_k32_slice_byte_offset(
    uint32_t slot, uint32_t n, uint32_t k32, uint32_t H, uint32_t I
) {
    return w_pool_k32_slice_byte_offset(slot, n, k32, H, w1_slot_bytes(H, I));
}

__aicore__ constexpr uint64_t w2_pool_k32_slice_byte_offset(
    uint32_t slot, uint32_t n, uint32_t k32, uint32_t H, uint32_t I
) {
    return w_pool_k32_slice_byte_offset(slot, n, k32, I, w2_slot_bytes(H, I));
}

// External read-only W4 expert strides (packed 2 FP4 values per byte)
__aicore__ constexpr uint64_t w4_l1_expert_byte_offset(uint32_t local_expert, uint32_t H, uint32_t I) {
    return static_cast<uint64_t>(local_expert) * I * H;
}

__aicore__ constexpr uint64_t w4_l2_expert_byte_offset(uint32_t local_expert, uint32_t H, uint32_t I) {
    return static_cast<uint64_t>(local_expert) * H * (I / 2u);
}

__aicore__ constexpr uint64_t w4_k32_slice_byte_offset(uint32_t n, uint32_t k32, uint32_t K) {
    return (static_cast<uint64_t>(n) * K + static_cast<uint64_t>(k32) * kMxGroupSize) * (kBlockN / 2u);
}

__aicore__ constexpr uint64_t w4_tile_byte_offset(uint32_t n, uint32_t k_blk, uint32_t K) {
    return weight_tile_byte_offset(n, k_blk, K) >> 1u;
}

__aicore__ constexpr uint64_t w4_l1_k32_slice_byte_offset(
    uint32_t local_expert, uint32_t n, uint32_t k32, uint32_t H, uint32_t I
) {
    return w4_l1_expert_byte_offset(local_expert, H, I) + w4_k32_slice_byte_offset(n, k32, H);
}

__aicore__ constexpr uint64_t w4_l2_k32_slice_byte_offset(
    uint32_t local_expert, uint32_t n, uint32_t k32, uint32_t H, uint32_t I
) {
    return w4_l2_expert_byte_offset(local_expert, H, I) + w4_k32_slice_byte_offset(n, k32, I);
}

__aicore__ constexpr uint64_t w4_l1_slice_byte_offset(
    uint32_t local_expert, uint32_t n, uint32_t k_blk, uint32_t H, uint32_t I
) {
    return w4_l1_expert_byte_offset(local_expert, H, I) + w4_tile_byte_offset(n, k_blk, H);
}

__aicore__ constexpr uint64_t w4_l2_slice_byte_offset(
    uint32_t local_expert, uint32_t n, uint32_t k_blk, uint32_t H, uint32_t I
) {
    return w4_l2_expert_byte_offset(local_expert, H, I) + w4_tile_byte_offset(n, k_blk, I);
}

// External read-only WSF [E_local, N/512, K/64, 512] int16 (shared omits E_local)
__aicore__ constexpr uint64_t wsf_slice_elem_offset(
    uint32_t local_expert, uint32_t num_n_blocks, uint32_t K, uint32_t n, uint32_t sf_pair
) {
    const uint64_t sf_pairs = K / kMxSfDivisor;
    return ((static_cast<uint64_t>(local_expert) * num_n_blocks + n) * sf_pairs + sf_pair) * kBlockN;
}

// GU[B, Amax, 128, 512] BF16
__aicore__ constexpr uint64_t gu_elem_offset(uint32_t s, uint32_t a, uint32_t m, uint32_t c, uint32_t Amax) {
    return ((static_cast<uint64_t>(s) * Amax + a) * kBlockM + m) * kBlockN + c;
}

// X2 & SF2 exact 64-bit byte offsets (MM-003)
__aicore__ constexpr uint64_t x2_byte_offset(uint32_t s, uint32_t m, uint32_t a, uint32_t c, uint32_t Jmax) {
    return (static_cast<uint64_t>(s) * kBlockM + m) * Jmax + static_cast<uint64_t>(a) * (kBlockN / 2u) + c;
}

__aicore__ constexpr uint64_t sf2_byte_offset(uint32_t s, uint32_t a, uint32_t p, uint32_t m, uint32_t Jmax) {
    const uint64_t sf_pairs_per_slot = Jmax / kMxSfDivisor;
    const uint64_t sf_pairs_per_slice = (kBlockN / 2u) / kMxSfDivisor;  // 4
    return ((static_cast<uint64_t>(s) * sf_pairs_per_slot + static_cast<uint64_t>(a) * sf_pairs_per_slice + p) *
                kBlockM +
            m) *
           sizeof(int16_t);
}

// Z[B, 128, H] BF16
__aicore__ constexpr uint64_t z_elem_offset(uint32_t s, uint32_t m, uint32_t j, uint32_t c, uint32_t H) {
    return (static_cast<uint64_t>(s) * kBlockM + m) * H + static_cast<uint64_t>(j) * kBlockN + c;
}

__aicore__ constexpr uint64_t z_tile_byte_offset(uint32_t s, uint32_t m, uint32_t j, uint32_t H) {
    return z_elem_offset(s, m, j, 0u, H) * 2u;
}

// Combine Return[P*Tmax, H] BF16 slice offset and bounds check (README.md §7.3, MM-014)
__aicore__ constexpr bool checked_return_tile_offset(
    uint32_t return_id, uint32_t j, uint32_t H, uint64_t active_bytes, uint64_t& out_offset
) {
    if (H == 0u || H % kBlockN != 0u || j >= H / kBlockN) return false;
    uint64_t row_elems = 0u, col_elems = 0u, total_elems = 0u, byte_off = 0u;
    if (!checked_mul_u64(return_id, H, row_elems)) return false;
    if (!checked_mul_u64(j, kBlockN, col_elems)) return false;
    if (!checked_add_u64(row_elems, col_elems, total_elems)) return false;
    if (!checked_mul_u64(total_elems, 2u, byte_off)) return false;
    const uint64_t slice_bytes = static_cast<uint64_t>(kBlockN) * 2u;
    if (byte_off > active_bytes || slice_bytes > active_bytes - byte_off) return false;
    out_offset = byte_off;
    return true;
}

__aicore__ constexpr bool combine_return_slice_bounds_ok(
    uint32_t return_id, uint32_t j, uint32_t P, uint32_t Tmax, uint32_t H,
    uint64_t active_offset, uint64_t active_bytes, uint64_t reg_bytes, uint64_t& out_slice_offset
) {
    uint64_t max_returns = 0u;
    if (!checked_mul_u64(P, Tmax, max_returns)) return false;
    if (return_id >= max_returns) return false;
    if (active_offset > reg_bytes || active_bytes > reg_bytes - active_offset) return false;
    return checked_return_tile_offset(return_id, j, H, active_bytes, out_slice_offset);
}

// Signal flat-index helpers (all multiplied by kSignalStrideBytes = 128)
__aicore__ constexpr uint64_t gu_ready_flat_idx(uint32_t s, uint32_t a, uint32_t Amax) {
    return static_cast<uint64_t>(s) * Amax + a;
}

__aicore__ constexpr uint64_t act_ready_flat_idx(uint32_t s, uint32_t a, uint32_t Amax) {
    return static_cast<uint64_t>(s) * Amax + a;
}

__aicore__ constexpr uint64_t z_ready_flat_idx(uint32_t s, uint32_t j, uint32_t O) {
    return static_cast<uint64_t>(s) * O + j;
}

// -----------------------------------------------------------------------------
// Pointer accessors (both base-address README §7.3 overloads & RegionEntry overloads)
// -----------------------------------------------------------------------------

template <typename T>
__aicore__ inline __gm__ T* region_ptr(uint64_t ws_base, const RegionEntry& r, uint64_t byte_offset = 0u) {
    return reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(ws_base + r.offset + byte_offset));
}

__aicore__ inline __gm__ uint32_t* signal_ptr(uint64_t base, uint64_t flat_idx) {
    return reinterpret_cast<__gm__ uint32_t*>(
        static_cast<uintptr_t>(base + flat_idx * kSignalStrideBytes));
}

__aicore__ inline __gm__ uint32_t* signal_ptr(uint64_t ws_base, const RegionEntry& r, uint64_t flat_idx = 0u) {
    return signal_ptr(ws_base + r.offset, flat_idx);
}

__aicore__ inline __gm__ BlockDesc* block_desc_ptr(uint64_t base, uint32_t s) {
    return reinterpret_cast<__gm__ BlockDesc*>(
        static_cast<uintptr_t>(base + static_cast<uint64_t>(s) * kBlockDescStrideBytes));
}

__aicore__ inline __gm__ BlockSlot* block_slot_ptr(uint64_t ws_base, const RegionTable& rt, uint32_t s) {
    return reinterpret_cast<__gm__ BlockSlot*>(
        static_cast<uintptr_t>(ws_base + rt.block_desc.offset + static_cast<uint64_t>(s) * kBlockStrideBytes));
}

__aicore__ inline __gm__ RowDesc* row_desc_ptr(uint64_t base, uint32_t s, uint32_t m = 0u) {
    return reinterpret_cast<__gm__ RowDesc*>(
        static_cast<uintptr_t>(base + static_cast<uint64_t>(s) * kRowSlotBytes +
                               static_cast<uint64_t>(m) * kRowDescBytes));
}

__aicore__ inline __gm__ RowDesc* row_desc_ptr(uint64_t ws_base, const RegionTable& rt, uint32_t s, uint32_t m = 0u) {
    return row_desc_ptr(ws_base + rt.row_desc.offset, s, m);
}

__aicore__ inline __gm__ ExpertBlockCountSlot* expert_count_slot_ptr(
    uint64_t ws_base, const RegionTable& rt, uint32_t local_expert
) {
    return reinterpret_cast<__gm__ ExpertBlockCountSlot*>(
        static_cast<uintptr_t>(ws_base + rt.expert_block_count.offset +
                               static_cast<uint64_t>(local_expert) * kExpertCountStrideBytes));
}

__aicore__ inline __gm__ ErrorSlot* error_slot_ptr(uint64_t ws_base, const RegionTable& rt, PoolId pool) {
    return reinterpret_cast<__gm__ ErrorSlot*>(
        static_cast<uintptr_t>(ws_base + rt.error_slots.offset +
                               static_cast<uint64_t>(static_cast<uint32_t>(pool)) * kErrorStrideBytes));
}

// -----------------------------------------------------------------------------
// Default PoolMap builder
// -----------------------------------------------------------------------------

__aicore__ inline PoolMap make_pool_map(
    uint32_t num_g, uint32_t num_d, uint32_t num_w, uint32_t num_s, uint32_t num_c
) {
    PoolMap m{};
    for (uint32_t i = 0u; i < kMaxAICores; ++i) {
        m.aic_pool[i] = kNone;
        m.aic_local_id[i] = kNone;
    }
    for (uint32_t i = 0u; i < kMaxAIVCores; ++i) {
        m.aiv_pool[i] = kNone;
        m.aiv_local_id[i] = kNone;
    }
    m.pool_size[static_cast<uint32_t>(PoolId::kD)] = num_d;
    m.pool_size[static_cast<uint32_t>(PoolId::kW)] = num_w;
    m.pool_size[static_cast<uint32_t>(PoolId::kG)] = num_g;
    m.pool_size[static_cast<uint32_t>(PoolId::kS)] = num_s;
    m.pool_size[static_cast<uint32_t>(PoolId::kC)] = num_c;

    // Balance G-pool AICs across the two 16-core locality domains
    uint32_t assigned_g = 0u;
    const uint32_t d0_target = (num_g + 1u) / 2u;
    const uint32_t d1_target = num_g / 2u;
    for (uint32_t i = 0u; i < d0_target && i < kNumAICoresPerDomain; ++i) {
        m.aic_pool[i] = static_cast<uint32_t>(PoolId::kG);
        m.aic_local_id[i] = assigned_g++;
    }
    for (uint32_t i = 0u; i < d1_target && i < kNumAICoresPerDomain; ++i) {
        const uint32_t phys = kNumAICoresPerDomain + i;
        m.aic_pool[phys] = static_cast<uint32_t>(PoolId::kG);
        m.aic_local_id[phys] = assigned_g++;
    }

    uint32_t cursor = 0u;
    const uint32_t counts[4] = {num_d, num_w, num_s, num_c};
    const PoolId ids[4] = {PoolId::kD, PoolId::kW, PoolId::kS, PoolId::kC};
    for (uint32_t p = 0u; p < 4u; ++p) {
        for (uint32_t local = 0u; local < counts[p] && cursor < kMaxAIVCores; ++local, ++cursor) {
            m.aiv_pool[cursor] = static_cast<uint32_t>(ids[p]);
            m.aiv_local_id[cursor] = local;
        }
    }
    return m;
}

// -----------------------------------------------------------------------------
// Authoritative shape validation & workspace layout calculator
// -----------------------------------------------------------------------------

namespace detail {

__aicore__ inline bool alloc_region(
    uint64_t& cursor, uint64_t count, uint64_t elem_bytes, uint32_t elem_stride,
    AddressSpace space, RegionEntry& out
) {
    uint64_t aligned_off = 0u;
    if (!checked_align_up_u64(cursor, kRegionAlignBytes, aligned_off)) return false;
    uint64_t total_bytes = 0u;
    if (!checked_mul_u64(count, elem_bytes, total_bytes)) return false;
    uint64_t next_cursor = 0u;
    if (!checked_add_u64(aligned_off, total_bytes, next_cursor)) return false;
    out = RegionEntry{aligned_off, total_bytes, elem_stride, static_cast<uint32_t>(space)};
    cursor = next_cursor;
    return true;
}

}  // namespace detail

__aicore__ inline bool validate_shape(const ShapeConfig& s) {
    if (s.num_ranks == 0u || s.num_ranks > kMaxRanks || s.rank >= s.num_ranks) return false;
    if (s.num_experts == 0u || s.num_experts % s.num_ranks != 0u) return false;
    if (s.local_experts() > kMaxLocalExperts) return false;
    if (s.num_shared_experts > kMaxSharedExperts) return false;
    if (s.num_max_tokens_per_rank == 0u || s.num_tokens > s.num_max_tokens_per_rank) return false;
    if (s.num_topk == 0u || s.num_topk > kMaxTopk) return false;
    if (s.hidden == 0u || s.hidden % (kBlockN * kNumLocalityDomains) != 0u) return false;
    if (s.intermediate_hidden < kBlockN || s.intermediate_hidden % (kBlockN / 2u) != 0u) return false;
    if (s.hidden % kBlockK != 0u || s.intermediate_hidden % kBlockK != 0u) return false;
    if (s.num_block_slots == 0u) return false;

    uint64_t p_tmax = 0u;
    if (!checked_mul_u64(s.num_topk, s.num_max_tokens_per_rank, p_tmax)) return false;
    if (p_tmax >= (uint64_t{1} << 31)) return false;  // MM-011

    if (s.legacy_24bit_pack != 0u) {
        uint64_t r_p_tmax = 0u;
        if (!checked_mul_u64(s.num_ranks, p_tmax, r_p_tmax)) return false;
        if (r_p_tmax >= (uint64_t{1} << 24)) return false;  // MM-011 legacy guard
    }
    return true;
}

__aicore__ inline bool build_region_table(
    const ShapeConfig& s, const PoolPrivateSizes& priv, RegionTable& rt
) {
    if (!validate_shape(s)) return false;
    rt = RegionTable{};

    const uint64_t B = s.num_block_slots;
    const uint64_t L = s.local_experts();
    const uint64_t R = s.num_ranks;
    const uint64_t H = s.hidden;
    const uint64_t I = s.intermediate_hidden;
    const uint64_t Jmax = s.j_max();
    const uint64_t Amax = s.a_max();
    const uint64_t O = s.num_z_slices();
    const uint64_t Tmax = s.num_max_tokens_per_rank;
    const uint64_t P = s.num_topk;

    uint64_t cursor = 0u;
    uint64_t tmp = 0u;

    // 1. Local payload & descriptor buffers
    if (!checked_mul_u64(B, kBlockM, tmp)) return false;
    if (!detail::alloc_region(cursor, tmp, H, 1u, AddressSpace::kLocalGm, rt.x1)) return false;
    if (!detail::alloc_region(cursor, tmp, (H / kMxSfDivisor) * sizeof(int16_t), sizeof(int16_t), AddressSpace::kLocalGm, rt.sf1)) return false;

    const uint64_t w_slots = L > 0u ? L : 1u;
    uint64_t w1_per_slot = 0u, w2_per_slot = 0u;
    if (!checked_mul_u64(2u * I, H, w1_per_slot)) return false;
    if (!checked_mul_u64(I, H, w2_per_slot)) return false;
    if (!detail::alloc_region(cursor, w_slots, w1_per_slot, 1u, AddressSpace::kLocalGm, rt.w1_pool)) return false;
    if (!detail::alloc_region(cursor, w_slots, w2_per_slot, 1u, AddressSpace::kLocalGm, rt.w2_pool)) return false;

    uint64_t b_amax = 0u, gu_tile_bytes = 0u;
    if (!checked_mul_u64(B, Amax, b_amax)) return false;
    if (!checked_mul_u64(kBlockM, kBlockN * 2u, gu_tile_bytes)) return false;
    if (!detail::alloc_region(cursor, b_amax, gu_tile_bytes, 2u, AddressSpace::kLocalGm, rt.gu)) return false;

    if (!detail::alloc_region(cursor, tmp, Jmax, 1u, AddressSpace::kLocalGm, rt.x2)) return false;
    if (!detail::alloc_region(cursor, B, (Jmax / kMxSfDivisor) * kBlockM * sizeof(int16_t), sizeof(int16_t), AddressSpace::kLocalGm, rt.sf2)) return false;
    if (!detail::alloc_region(cursor, tmp, H * 2u, 2u, AddressSpace::kLocalGm, rt.z)) return false;

    uint64_t return_row_stride = 0u;
    if (!compute_return_row_stride_bytes(H, return_row_stride)) return false;
    uint64_t shared_rows = 0u;
    if (s.num_shared_experts > 0u) {
        if (!checked_mul_u64(Tmax, kCombineReturnBankCount, shared_rows)) return false;
    }
    // Explicitly align dual-bank sentinel buffers to physical 512B GM chunks
    // (kRegionAlignBytes is 128B, which otherwise allows offset % 512 == 256).
    if (!checked_align_up_u64(cursor, kCombineReturnRowAlignBytes, cursor)) return false;
    if (!detail::alloc_region(cursor, shared_rows, return_row_stride, 2u, AddressSpace::kLocalGm, rt.shared_out)) return false;
    if (!detail::alloc_region(cursor, B, kRowSlotBytes, static_cast<uint32_t>(kRowDescBytes), AddressSpace::kLocalGm, rt.row_desc)) return false;
    if (!detail::alloc_region(cursor, Tmax, sizeof(uint32_t), sizeof(uint32_t), AddressSpace::kLocalGm, rt.expect_mask)) return false;

    uint64_t p_tmax = 0u;
    if (!checked_mul_u64(P, Tmax, p_tmax)) return false;
    if (!detail::alloc_region(cursor, p_tmax, sizeof(uint32_t), sizeof(uint32_t), AddressSpace::kLocalGm, rt.return_map)) return false;

    // 2. Local descriptors & 128 B isolated signals (contiguous zeroable section)
    if (!checked_align_up_u64(cursor, kRegionAlignBytes, cursor)) return false;
    rt.local_signal_zero_begin = cursor;

    if (!detail::alloc_region(cursor, B, kBlockStrideBytes, static_cast<uint32_t>(kBlockStrideBytes), AddressSpace::kLocalGm, rt.block_desc)) return false;
    if (!detail::alloc_region(cursor, L, kExpertCountStrideBytes, static_cast<uint32_t>(kExpertCountStrideBytes), AddressSpace::kLocalGm, rt.expert_block_count)) return false;
    if (!detail::alloc_region(cursor, 1u, kSignalStrideBytes, static_cast<uint32_t>(kSignalStrideBytes), AddressSpace::kLocalGm, rt.nblocks)) return false;

    uint64_t b_o = 0u;
    if (!checked_mul_u64(B, O, b_o)) return false;

    if (!detail::alloc_region(cursor, B, kSignalStrideBytes, static_cast<uint32_t>(kSignalStrideBytes), AddressSpace::kLocalGm, rt.plan_ready)) return false;
    if (!detail::alloc_region(cursor, B, kSignalStrideBytes, static_cast<uint32_t>(kSignalStrideBytes), AddressSpace::kLocalGm, rt.x_ready)) return false;
    if (!detail::alloc_region(cursor, b_amax, kSignalStrideBytes, static_cast<uint32_t>(kSignalStrideBytes), AddressSpace::kLocalGm, rt.gu_ready)) return false;
    if (!detail::alloc_region(cursor, b_amax, kSignalStrideBytes, static_cast<uint32_t>(kSignalStrideBytes), AddressSpace::kLocalGm, rt.act_ready)) return false;
    if (!detail::alloc_region(cursor, b_o, kSignalStrideBytes, static_cast<uint32_t>(kSignalStrideBytes), AddressSpace::kLocalGm, rt.z_ready)) return false;
    if (!detail::alloc_region(cursor, B, kSignalStrideBytes, static_cast<uint32_t>(kSignalStrideBytes), AddressSpace::kLocalGm, rt.g_done)) return false;
    if (!detail::alloc_region(cursor, B, kSignalStrideBytes, static_cast<uint32_t>(kSignalStrideBytes), AddressSpace::kLocalGm, rt.block_free)) return false;

    // Full-L dedicated weight pool signals (1:1 with local routed experts [0, L), zero WFree coupling)
    if (!detail::alloc_region(cursor, w_slots, kSignalStrideBytes, static_cast<uint32_t>(kSignalStrideBytes), AddressSpace::kLocalGm, rt.w1_ready)) return false;
    if (!detail::alloc_region(cursor, w_slots, kSignalStrideBytes, static_cast<uint32_t>(kSignalStrideBytes), AddressSpace::kLocalGm, rt.w2_ready)) return false;
    if (!detail::alloc_region(cursor, w_slots, kSignalStrideBytes, static_cast<uint32_t>(kSignalStrideBytes), AddressSpace::kLocalGm, rt.w1_free)) return false;
    if (!detail::alloc_region(cursor, w_slots, kSignalStrideBytes, static_cast<uint32_t>(kSignalStrideBytes), AddressSpace::kLocalGm, rt.w2_free)) return false;

    if (!detail::alloc_region(cursor, 1u, kSignalStrideBytes, static_cast<uint32_t>(kSignalStrideBytes), AddressSpace::kLocalGm, rt.route_ready)) return false;
    if (!detail::alloc_region(cursor, 1u, kSignalStrideBytes, static_cast<uint32_t>(kSignalStrideBytes), AddressSpace::kLocalGm, rt.d_end)) return false;
    if (!detail::alloc_region(cursor, 1u, kSignalStrideBytes, static_cast<uint32_t>(kSignalStrideBytes), AddressSpace::kLocalGm, rt.w_end)) return false;
    if (!detail::alloc_region(cursor, 1u, kSignalStrideBytes, static_cast<uint32_t>(kSignalStrideBytes), AddressSpace::kLocalGm, rt.s_end)) return false;
    if (!detail::alloc_region(cursor, 1u, kSignalStrideBytes, static_cast<uint32_t>(kSignalStrideBytes), AddressSpace::kLocalGm, rt.g_end)) return false;
    if (!detail::alloc_region(cursor, 1u, kSignalStrideBytes, static_cast<uint32_t>(kSignalStrideBytes), AddressSpace::kLocalGm, rt.c_end)) return false;

    if (!detail::alloc_region(cursor, kNumPools, kErrorStrideBytes, static_cast<uint32_t>(kErrorStrideBytes), AddressSpace::kLocalGm, rt.error_slots)) return false;
    if (!detail::alloc_region(cursor, kNumPools, kSignalStrideBytes, static_cast<uint32_t>(kSignalStrideBytes), AddressSpace::kLocalGm, rt.abort_slots)) return false;
    if (!detail::alloc_region(cursor, 1u, kSignalStrideBytes, static_cast<uint32_t>(kSignalStrideBytes), AddressSpace::kLocalGm, rt.local_stop)) return false;

    if (!detail::alloc_region(cursor, priv.g_private_bytes, 1u, 1u, AddressSpace::kLocalGm, rt.g_private)) return false;
    if (!detail::alloc_region(cursor, priv.w_private_bytes, 1u, 1u, AddressSpace::kLocalGm, rt.w_private)) return false;
    if (!detail::alloc_region(cursor, priv.s_private_bytes, 1u, 1u, AddressSpace::kLocalGm, rt.s_private)) return false;

    if (!checked_align_up_u64(cursor, kRegionAlignBytes, cursor)) return false;
    rt.local_signal_zero_bytes = cursor - rt.local_signal_zero_begin;

    // 3. Cross-rank / symmetric & pool-private communication regions (outside local zeroing range)
    if (!detail::alloc_region(cursor, R, kSignalStrideBytes, static_cast<uint32_t>(kSignalStrideBytes), AddressSpace::kSymmetricPeer, rt.peer_abort)) return false;
    uint64_t return_total_rows = 0u;
    if (!checked_mul_u64(p_tmax, kCombineReturnBankCount, return_total_rows)) return false;
    if (!checked_align_up_u64(cursor, kCombineReturnRowAlignBytes, cursor)) return false;
    if (!detail::alloc_region(cursor, return_total_rows, return_row_stride, 2u, AddressSpace::kSymmetricPeer, rt.return_buf)) return false;
    if (!detail::alloc_region(cursor, priv.c_return_ctrl_bytes, 1u, 1u, AddressSpace::kSymmetricPeer, rt.c_return_ctrl)) return false;
    if (!detail::alloc_region(cursor, priv.c_private_progress_bytes, 1u, 1u, AddressSpace::kLocalGm, rt.c_private_progress)) return false;
    if (!detail::alloc_region(cursor, priv.c_send_staging_bytes, 1u, 1u, AddressSpace::kLocalRegisteredSend, rt.c_send_staging)) return false;
    if (!detail::alloc_region(cursor, priv.d_send_staging_bytes, 1u, 1u, AddressSpace::kLocalRegisteredSend, rt.d_send_staging)) return false;
    if (!detail::alloc_region(cursor, priv.d_recv_inbox_bytes, 1u, 1u, AddressSpace::kSymmetricPeer, rt.d_recv_inbox)) return false;

    if (!checked_align_up_u64(cursor, kRegionAlignBytes, rt.total_bytes)) return false;
    return true;
}

// Cross-pool one-shot signal (zeroed every epoch with local_signal_zero_begin..bytes):
// Combine's last native R core sets this to run.epoch after finishing output_y zeroing
// in Stage 18 / Step C1, gating Pool G SharedGMM2's direct Fixpipe BF16 atomic-add.
// Uses the upper half (+64 B) of the 128 B c_end slot (written ~300+ us before c_end[0]).
__aicore__ inline __gm__ uint32_t* output_y_zero_ready_ptr(uint64_t ws_base, const RegionTable& rt) {
    return reinterpret_cast<__gm__ uint32_t*>(ws_base + rt.c_end.offset + 64u);
}

// Cross-pool one-shot signal (zeroed every epoch with local_signal_zero_begin..bytes):
// Pool G dispatcher sets this to cfg.epoch once all Routed GMM1/GMM2 tiles have been
// pushed to AICs and Pool G enters the pure local SharedGMM2 tail under Step C1-Tail,
// waking borrowed Pool W helpers ~30 us before g_end when kFlagEarlyPoolWReduce is set.
// Uses the upper half (+64 B) of the 128 B g_end slot.
__aicore__ inline __gm__ uint32_t* routed_tail_ready_ptr(uint64_t ws_base, const RegionTable& rt) {
    return reinterpret_cast<__gm__ uint32_t*>(ws_base + rt.g_end.offset + 64u);
}

// Cross-pool compact 128-slot gen-1 g_done bitmap (zeroed every epoch with
// local_signal_zero_begin..bytes). Lives in its own alignas(128) SignalSlot
// inside GmmPoolHeader (rt.g_private + 7 * 128 B), 100% isolated from d_end
// and every other cross-pool writer. Written exclusively by the single-core
// Pool G SPSC-1W dispatcher right after publishing g_done[s] = 1 so Combine
// Send polls all ready blocks in 1-2 scalar load64 instructions instead of
// launching a 32T SIMT VF over 56+ strided 128 B slots.
inline constexpr uint64_t kGmmDoneBitmapPrivateOffset = 7u * kSignalStrideBytes;
__aicore__ inline __gm__ uint64_t* g_done_bitmap_ptr(uint64_t ws_base, const RegionTable& rt) {
    return reinterpret_cast<__gm__ uint64_t*>(ws_base + rt.g_private.offset + kGmmDoneBitmapPrivateOffset);
}

// Batch 2/3 (O6b): Unidirectional 1-word 64-bit completed-block broadcast ring
// written by the SPSC 1W GMM AIV dispatcher and read sequentially by all Combine
// Send AIVs when kFlagExtCombineReadyRing is set (requires B <= 128).
// Located in unused lines [200..215] (16 x 128 B = 2048 B = 256 x uint64_t) inside
// g_private (auto-zeroed every epoch with local_signal_zero_begin..bytes, zero ABI
// change and disjoint from both 1W SPSC lines [104..135] and WSG lines [104..199]).
inline constexpr uint32_t kCombineReadyRingLine = 200u;
inline constexpr uint32_t kCombineReadyRingCap = 256u;
inline constexpr uint32_t kCombineReadyRingMask = kCombineReadyRingCap - 1u;
inline constexpr uint64_t kCombineReadyRingMinGPrivateBytes =
    static_cast<uint64_t>(kCombineReadyRingLine + 16u) * kSignalStrideBytes;
static_assert((kCombineReadyRingCap & kCombineReadyRingMask) == 0u);
static_assert(kCombineReadyRingCap * sizeof(uint64_t) == 16u * kSignalStrideBytes);

__aicore__ inline __gm__ uint64_t* combine_ready_ring_ptr(uint64_t ws_base, const RegionTable& rt) {
    return reinterpret_cast<__gm__ uint64_t*>(
        static_cast<uintptr_t>(ws_base + rt.g_private.offset +
                               static_cast<uint64_t>(kCombineReadyRingLine) * kSignalStrideBytes));
}

// Exact (((seq - 1) >> 8) % 255) + 1 in [1..255] with zero integer division.
__aicore__ inline uint32_t combine_ready_epoch8(uint32_t seq) {
    const uint32_t g = (seq - 1u) >> 8u;
    uint32_t r = (g & 0xffu) + ((g >> 8u) & 0xffu) + (g >> 16u);
    r = (r & 0xffu) + (r >> 8u);
    r = (r & 0xffu) + (r >> 8u);
    if (r >= 255u) r -= 255u;
    return r + 1u;
}

// Pack completed block metadata + 8-bit non-zero ring epoch into ONE uint64_t:
//   [0..8]   slot  (9b, B <= 511)
//   [9..32]  b     (24b, logical block id < 16M)
//   [33..41] valid (9b, valid rows in [1, kBlockM])
//   [42]     kind  (1b: 0 = routed, 1 = shared)
//   [56..63] epoch8 in [1..255]
__aicore__ inline uint64_t pack_combine_ready_u64(
    uint32_t slot, uint32_t b, uint32_t valid, uint32_t kind, uint32_t seq
) {
    return static_cast<uint64_t>(slot & 0x1ffu) |
           (static_cast<uint64_t>(b & 0xffffffu) << 9u) |
           (static_cast<uint64_t>(valid & 0x1ffu) << 33u) |
           (static_cast<uint64_t>(kind & 0x1u) << 42u) |
           (static_cast<uint64_t>(combine_ready_epoch8(seq)) << 56u);
}

__aicore__ inline void unpack_combine_ready_u64(
    uint64_t word, uint32_t& slot, uint32_t& b, uint32_t& valid, uint32_t& kind, uint32_t& epoch8
) {
    slot = static_cast<uint32_t>(word & 0x1ffu);
    b = static_cast<uint32_t>((word >> 9u) & 0xffffffu);
    valid = static_cast<uint32_t>((word >> 33u) & 0x1ffu);
    kind = static_cast<uint32_t>((word >> 42u) & 0x1u);
    epoch8 = static_cast<uint32_t>(word >> 56u);
}

// README.md §7.3 canonical capacity calculator
__aicore__ inline WorkspacePlan compute_workspace_layout(
    const ShapeConfig& cfg, const PoolPrivateSizes& priv = PoolPrivateSizes{}
) {
    WorkspacePlan plan{};
    plan.ok = build_region_table(cfg, priv, plan.regions);
    plan.total_bytes = plan.ok ? plan.regions.total_bytes : 0u;
    return plan;
}

}  // namespace deep_gemm::megamoe_pooled
