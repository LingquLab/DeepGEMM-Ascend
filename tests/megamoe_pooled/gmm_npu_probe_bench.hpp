#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// Shared POD structures for Ascend A5 single-card MM-002 visibility probes
// and standalone GMM functional + hot/cold-L2 performance benchmark.

#include <cstdint>

#include <deep_gemm/megamoe_pooled/common.hpp>

namespace deep_gemm::megamoe_pooled::npu_bench {

inline constexpr uint32_t kProbeRounds = 1000u;
inline constexpr uint32_t kProbePayloadBytes = 128u * 1024u;  // 128 KiB (one N512 x K256 NZ slice)

struct alignas(128) VisibilityProbeBuf {
    SignalSlot aic_to_aiv_ready;     // AIC -> AIV (cross-domain)
    SignalSlot aiv_to_aic_ack;       // AIV -> AIC (cross-domain)
    SignalSlot aiv_to_aic_ready;     // AIV -> AIC (cross-domain)
    SignalSlot aic_to_aiv_free;      // AIC -> AIV (after PIPE_MTE2 -> PIPE_S read retire)
    SignalSlot result_failures;      // Total mismatch count (must be 0)
    SignalSlot result_rounds_done;   // Completed rounds (must be kProbeRounds)
    SignalSlot result_first_round;   // First failing round if any
    SignalSlot result_observed;      // First failing observed value if any

    // 16 x 32 FP8 input A & B (for PIPE_FIX copy_l0c_to_gm probe) and 16 x 16 BF16 output
    alignas(128) uint8_t fix_probe_a[16u * 64u];
    alignas(128) uint8_t fix_probe_b[16u * 64u];
    alignas(128) int16_t fix_probe_sfa[16u];
    alignas(128) int16_t fix_probe_sfb[16u];
    alignas(128) uint16_t fix_probe_out[16u * 16u];

    // 128 KiB payload for AIV MTE3 -> AIC MTE2 -> PIPE_S retire -> AIV overwrite probe
    alignas(128) uint8_t mte3_payload[kProbePayloadBytes];
    // Readback checksum row written by AIC after MTE2 completes
    alignas(128) uint16_t mte2_check_out[16u * 16u];
};

// Host-side benchmark configuration passed to the single-card harness
struct BenchParams {
    uint32_t num_g_cores = 32u;
    uint32_t num_block_slots = 8u;
    uint32_t num_local_experts = 6u;
    uint32_t num_shared_experts = 1u;
    uint32_t blocks_per_expert = 2u;
    uint32_t hidden = 5120u;
    uint32_t intermediate = 2304u;
    uint32_t warmup_iters = 20u;
    uint32_t timed_iters = 50u;
    uint32_t cold_l2 = 0u;
    uint32_t dynamic_l2_evict = 0u;
    uint32_t deferred_fix_publish = 0u;
    uint32_t enable_trace = 0u;
};

}  // namespace deep_gemm::megamoe_pooled::npu_bench
