#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// Stage 0 shared POD buffer for Ascend A5 single-card MM-002 cross-engine
// visibility and AIC PIPE_MTE2 -> PIPE_S read-retirement probes.

#include <cstdint>

#include <deep_gemm/megamoe_pooled/common.hpp>

namespace deep_gemm::megamoe_pooled::stage0_probe {

inline constexpr uint32_t kProbeRounds = 1000u;
inline constexpr uint32_t kProbePayloadBytes = 128u * 1024u;  // 128 KiB (one N512 x K256 NZ slice)

struct alignas(128) VisibilityProbeBuf {
    SignalSlot aic_to_aiv_ready;     // AIC -> AIV (cross-domain)
    SignalSlot aiv_to_aic_ack;       // AIV -> AIC (cross-domain)
    SignalSlot aiv_to_aic_ready;     // AIV -> AIC (cross-domain)
    SignalSlot aic_to_aiv_free;      // AIC -> AIV (after PIPE_MTE2 -> PIPE_S read retire)
    SignalSlot result_failures;      // Total mismatch count (must be 0 with MM-002 barrier)
    SignalSlot result_rounds_done;   // Completed rounds (must be kProbeRounds)
    SignalSlot result_first_round;   // First failing round if any
    SignalSlot result_observed;      // First failing observed value if any

    // 16 x 64 FP8 input A & B (for PIPE_FIX copy_l0c_to_gm probe) and 16 x 16 BF16 output
    alignas(128) uint8_t fix_probe_a[16u * 64u];
    alignas(128) uint8_t fix_probe_b[16u * 64u];
    alignas(128) int16_t fix_probe_sfa[16u];
    alignas(128) int16_t fix_probe_sfb[16u];
    alignas(128) uint16_t fix_probe_out[16u * 16u];

    // 128 KiB payload for AIV MTE3 -> AIC MTE2 -> PIPE_S retire -> AIV poison probe
    alignas(128) uint8_t mte3_payload[kProbePayloadBytes];
    // Readback checksum row written by AIC after MTE2 completes
    alignas(128) uint16_t mte2_check_out[16u * 16u];
};

}  // namespace deep_gemm::megamoe_pooled::stage0_probe
