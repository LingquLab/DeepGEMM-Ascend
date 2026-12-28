#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// 模块化 MegaMoE 静态图规格定义与双 Die 物理核映射策略。
// 通过编译期策略模板统一描述：
//   1. 图描述范式（空间五池 Spatial5Pool / 时分阶段接力 PhaseHandoff）
//   2. 物理核排布（DualDieBalanced / Contiguous / Interleaved）
//   3. 正交传输策略（Dispatch 与 Combine 各自独立选择 MTE Push / MTE Pull(Read) /
//      URMA Write / URMA Read / Hybrid）
//   4. 池内执行与跨池移交策略（Weights 展开序与并发切分、GMM 调度与派发、
//      SwiGLU 共享早发、Combine 归约与 W/D/S 核移交）
//   5. 编译期死代码裁剪策略（按图裁剪未启用的 Split32 / FP32 / RMSNorm 分支）

#include <cstdint>

#include <deep_gemm/megamoe_pooled/common.hpp>

namespace deep_gemm::megamoe_modular {

using namespace deep_gemm::megamoe_pooled;

// 模块化扩展 RunConfig::flags 位（与现有 bit 0..12 互斥）
inline constexpr uint32_t kFlagModularDHandoffToC = 1u << 13;
inline constexpr uint32_t kFlagModularNoWHandoff = 1u << 14;
inline constexpr uint32_t kFlagModularSHandoffToC = 1u << 15;
inline constexpr uint32_t kFlagModularDispatchMtePull = 1u << 16;
inline constexpr uint32_t kFlagModularCombineMtePull = 1u << 17;
inline constexpr uint32_t kFlagModularDispatchUrmaRead = 1u << 18;
inline constexpr uint32_t kFlagModularCombineUrmaRead = 1u << 19;

enum class GraphParadigm : uint32_t {
    kSpatial5Pool = 0u,
    kPhaseHandoff = 1u,
    kFusedDC32 = 2u,
};

enum class PlacementPolicy : uint32_t {
    kDualDieBalanced = 0u,
    kContiguous = 1u,
    kInterleaved = 2u,
};

enum class TransportMode : uint32_t {
    kMtePush = 0u,    // 2-hop Peer-Memory Write (sender -> remote inbox/return_buf -> receiver)
    kMtePull = 1u,    // 1-hop Direct Peer-Memory Read (receiver reads remote input_x / Z directly)
    kUrmaWrite = 2u,  // TileXR UDMAOpcode::WRITE push
    kUrmaRead = 3u,   // TileXR UDMAOpcode::READ pull
    kHybrid = 4u,     // Intra-node MTE (push/pull) + Cross-node URMA (write/read)
};

enum class WeightsScheduleMode : uint32_t {
    kPairWaveFull = 0u,        // 全核 2-expert pair wave (W1[0..1], W2[0..1], ...)
    kPairWavePacedEp64 = 1u,   // 兼容现有 EP64 限速策略 (--gmm-opt 737)
    kAlt1x1Full = 2u,          // 全核 1-by-1 交替 (W1[0], W2[0], W1[1], W2[1], ...)
    kW1FirstFull = 3u,         // 全核先展开全部 W1[0..L-1] 再展开 W2[0..L-1]
    kExpertParallel = 4u,      // 无跨专家屏障的专家并行微组（每组独立展开单专家 W1+W2）
};

enum class GmmDispatcherMode : uint32_t {
    kExternalAiv = 0u,   // 从 Pool S 借 1 个 AIV 做独立派发器，32 AIC 全部参与计算
    kInternalAic0 = 1u,  // AIC 0 兼任派发器，0 S 核损耗
};

enum class HandoffTrigger : uint32_t {
    kNone = 0u,
    kAfterWEnd = 1u,
    kAfterGEnd = 2u,
    kAfterSEnd = 3u,
    kAfterDEnd = 4u,
};

// 编译期静态图描述模板：每个生成的模块化 .asc 仅实例化一份特化配置。
template <
    GraphParadigm kParadigmVal = GraphParadigm::kSpatial5Pool,
    WeightsScheduleMode kWeightsModeVal = WeightsScheduleMode::kPairWaveFull,
    GmmDispatcherMode kGmmDispVal = GmmDispatcherMode::kExternalAiv,
    HandoffTrigger kWHandoffVal = HandoffTrigger::kAfterWEnd,
    HandoffTrigger kDHandoffVal = HandoffTrigger::kNone,
    HandoffTrigger kSHandoffVal = HandoffTrigger::kNone,
    uint32_t kWeightsMaxChunkK32Val = 4u,
    bool kEnableProfileVal = false>
struct MegaMoeGraphSpec {
    static constexpr GraphParadigm kParadigm = kParadigmVal;
    static constexpr WeightsScheduleMode kWeightsMode = kWeightsModeVal;
    static constexpr GmmDispatcherMode kGmmDispatcher = kGmmDispVal;
    static constexpr HandoffTrigger kWHandoff = kWHandoffVal;
    static constexpr HandoffTrigger kDHandoff = kDHandoffVal;
    static constexpr HandoffTrigger kSHandoff = kSHandoffVal;
    static constexpr uint32_t kWeightsMaxChunkK32 = kWeightsMaxChunkK32Val;
    static constexpr bool kEnableProfile = kEnableProfileVal;
};

#ifndef __CCE__
// Host 侧物理双 Die 核映射构造器：
// 修复原 make_full5_pool_map 在任一池超过 16 核时退化为单 Die 连续排布导致的内存控制器失衡问题。
inline PoolMap make_modular_pool_map(
    uint32_t ng, uint32_t nw, uint32_t nd, uint32_t ns, uint32_t nc,
    PlacementPolicy placement = PlacementPolicy::kDualDieBalanced
) {
    PoolMap pm{};
    for (uint32_t i = 0u; i < kMaxAICores; ++i) {
        pm.aic_pool[i] = kNone;
        pm.aic_local_id[i] = kNone;
    }
    for (uint32_t i = 0u; i < kMaxAIVCores; ++i) {
        pm.aiv_pool[i] = kNone;
        pm.aiv_local_id[i] = kNone;
    }
    pm.pool_size[static_cast<uint32_t>(PoolId::kG)] = ng;
    for (uint32_t i = 0u; i < ng; ++i) {
        pm.aic_pool[i] = static_cast<uint32_t>(PoolId::kG);
        pm.aic_local_id[i] = i;
    }

    if (placement == PlacementPolicy::kContiguous) {
        uint32_t cur = 0u;
        auto assign = [&](PoolId pid, uint32_t cnt) {
            pm.pool_size[static_cast<uint32_t>(pid)] = cnt;
            for (uint32_t k = 0u; k < cnt && cur < kMaxAIVCores; ++k, ++cur) {
                pm.aiv_pool[cur] = static_cast<uint32_t>(pid);
                pm.aiv_local_id[cur] = k;
            }
        };
        assign(PoolId::kW, nw);
        assign(PoolId::kD, nd);
        assign(PoolId::kS, ns);
        assign(PoolId::kC, nc);
        return pm;
    }

    if (placement == PlacementPolicy::kInterleaved) {
        // 交错轮转分配到 Die0 (AIC 0..15) 与 Die1 (AIC 16..31) 的 AIV0/AIV1，避免单 Die 拥塞
        uint32_t order[kMaxAIVCores];
        uint32_t idx = 0u;
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            for (uint32_t half = 0u; half < 16u; ++half) {
                order[idx++] = 2u * half + sub;           // Die 0
                order[idx++] = 2u * (16u + half) + sub;   // Die 1
            }
        }
        uint32_t cur = 0u;
        auto assign = [&](PoolId pid, uint32_t cnt) {
            pm.pool_size[static_cast<uint32_t>(pid)] = cnt;
            for (uint32_t k = 0u; k < cnt && cur < kMaxAIVCores; ++k, ++cur) {
                const uint32_t phys = order[cur];
                pm.aiv_pool[phys] = static_cast<uint32_t>(pid);
                pm.aiv_local_id[phys] = k;
            }
        };
        assign(PoolId::kW, nw);
        assign(PoolId::kD, nd);
        assign(PoolId::kS, ns);
        assign(PoolId::kC, nc);
        return pm;
    }

    // kDualDieBalanced:
    // 1) 当所有池 <= 16 时保持原双 Die 均衡 AIV0(W/D) + AIV1(S/C) 映射；
    // 2) 当任意池 > 16（例如 24W/24D/24C）时，仍严格按 Die0/Die1 1:1 交替分配，
    //    优先占用 AIV0 通道放高带宽的 W/D，再溢流到对偶 Die 的 AIV1，绝不退化为单 Die 扎堆。
    if (nw <= 16u && nd <= 16u && ns <= 16u && nc <= 16u) {
        auto place_aiv = [&](PoolId pid, uint32_t count, uint32_t aic0, uint32_t aic1, uint32_t sub) {
            const uint32_t half = count / 2u;
            uint32_t lid = 0u;
            for (uint32_t k = 0u; k < half; ++k) {
                pm.aiv_pool[2u * (aic0 + k) + sub] = static_cast<uint32_t>(pid);
                pm.aiv_local_id[2u * (aic0 + k) + sub] = lid++;
            }
            for (uint32_t k = 0u; k < count - half; ++k) {
                pm.aiv_pool[2u * (aic1 + k) + sub] = static_cast<uint32_t>(pid);
                pm.aiv_local_id[2u * (aic1 + k) + sub] = lid++;
            }
            pm.pool_size[static_cast<uint32_t>(pid)] = lid;
        };
        place_aiv(PoolId::kW, nw, 0u, 16u, 0u);
        place_aiv(PoolId::kD, nd, 8u, 24u, 0u);
        place_aiv(PoolId::kS, ns, 0u, 16u, 1u);
        place_aiv(PoolId::kC, nc, 8u, 24u, 1u);
        return pm;
    }

    // 通用双 Die 均衡分配：AIV0 槽位列表（Die0/Die1 交替）+ AIV1 槽位列表（Die0/Die1 交替）
    uint32_t slots_sub0[32];
    uint32_t slots_sub1[32];
    for (uint32_t k = 0u; k < 16u; ++k) {
        slots_sub0[2u * k] = 2u * k;
        slots_sub0[2u * k + 1u] = 2u * (16u + k);
        slots_sub1[2u * k] = 2u * k + 1u;
        slots_sub1[2u * k + 1u] = 2u * (16u + k) + 1u;
    }
    uint32_t p0 = 0u, p1 = 0u;
    auto take_sub0_first = [&](PoolId pid, uint32_t cnt) {
        pm.pool_size[static_cast<uint32_t>(pid)] = cnt;
        for (uint32_t k = 0u; k < cnt; ++k) {
            const uint32_t phys = (p0 < 32u) ? slots_sub0[p0++] : slots_sub1[p1++];
            pm.aiv_pool[phys] = static_cast<uint32_t>(pid);
            pm.aiv_local_id[phys] = k;
        }
    };
    auto take_sub1_first = [&](PoolId pid, uint32_t cnt) {
        pm.pool_size[static_cast<uint32_t>(pid)] = cnt;
        for (uint32_t k = 0u; k < cnt; ++k) {
            const uint32_t phys = (p1 < 32u) ? slots_sub1[p1++] : slots_sub0[p0++];
            pm.aiv_pool[phys] = static_cast<uint32_t>(pid);
            pm.aiv_local_id[phys] = k;
        }
    };
    take_sub0_first(PoolId::kW, nw);
    take_sub0_first(PoolId::kD, nd);
    take_sub1_first(PoolId::kS, ns);
    take_sub1_first(PoolId::kC, nc);
    return pm;
}
#endif

}  // namespace deep_gemm::megamoe_modular
