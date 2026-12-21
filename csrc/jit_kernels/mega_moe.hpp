#pragma once

/*
 * 功能：根据 workspace、计算模式和 Combine backend 生成 MegaMoE 模板实例并编译、提交 kernel。
 * 调用关系：由 API 层传入 MegaMoEArgs，使用 Deep-JIT 编译本仓 Device kernel；
 * 编译后调用可选的 before_launch，再向当前 NPU stream 提交。
 * 资源与生命周期：kernel 使用的 Tensor 内存和通道为借用资源，调用方须保留至 kernel 完成。
 */

#include <torch/types.h>
#include <functional>

#include <deep_gemm/layout/mega_moe.hpp>
#include <deep_gemm/ep64_dispatch/layout.hpp>
#include <deep_gemm/mega_moe_timer.hpp>

#include "../jit/jit.hpp"

namespace deep_gemm {

struct MegaMoEArgs {
    const mega_moe::layout::Workspace& workspace;

    mega_moe::layout::SymBuffer sym_buffer;
    const torch::Tensor& y;
    int32_t* cumulative_local_expert_recv_stats;
    mega_moe::layout::Weights weights;
    uint32_t num_tokens;
    float activation_clamp;
    void* rms_weight;
    float rms_eps;
    std::optional<bool> low_latency;
    int64_t* timer;
    void* urma_channels = nullptr;
    int32_t* urma_rows = nullptr;
    uint32_t urma_port_mode = 0;
    std::function<void()> before_launch;
    bool no_dispatch = false;
    uint32_t tilexr_op_mode = 0;
};

static void launch_mega_moe(const MegaMoEArgs& args, const std::string& tilexr_include = "") {
    const auto& workspace = args.workspace;
    const auto& config = workspace.config;
    // Select one schedule for the entire group, including ranks with zero local tokens.
    // LL's per-expert fast metadata has a fixed capacity; larger prefill buffers use HT.
    const bool is_low_latency = args.low_latency.value_or(
        args.urma_channels != nullptr and
        config.num_max_tokens_per_rank <= mega_moe::layout::kNumFastSrcSlotsPerExpert);
    if (is_low_latency)
        DJ_HOST_ASSERT(args.num_tokens <= mega_moe::layout::kNumFastSrcSlotsPerExpert);
    const bool use_urma = is_low_latency and args.urma_channels != nullptr;
    DJ_HOST_ASSERT(!use_urma or (mega_moe::layout::supports_combine_urma(config.num_ranks) and args.urma_rows != nullptr),
                   "URMA Combine requires prepared channels on EP8/16/32/64");
    const bool interleave_nz = is_low_latency and args.num_tokens <= 32;
    auto code = std::format("#define DEEP_GEMM_OP_MODE {}\n", args.tilexr_op_mode) + std::format(R"(
#define DEEP_GEMM_NATIVE_A4 {}
#define DEEP_GEMM_COMBINE_URMA {}
#define DEEP_GEMM_COMBINE_URMA_PORT_MODE {}
// MegaMoE geometry: M{} N{} K{}
#include <deep_gemm/mega_moe.hpp>

static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&deep_gemm::mega_moe::mega_moe_impl<{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}>);
}}

)",
        config.native_a4 ? 1 : 0, use_urma ? 1 : 0, args.urma_port_mode,
        mega_moe::layout::BLOCK_M, mega_moe::layout::BLOCK_N, mega_moe::layout::BLOCK_K,
        config.num_ranks, config.num_experts, config.num_shared_experts, config.num_max_tokens_per_rank,
        config.num_topk, config.hidden, config.intermediate_hidden,
        is_low_latency, workspace.num_max_progress_blocks,
        args.y.scalar_type() == torch::kFloat32 ? "float" : "bfloat16_t",
        args.rms_weight != nullptr, args.timer != nullptr, static_cast<uint32_t>(config.pod_union_sync), interleave_nz,
        workspace.combine_geometry.topk, workspace.combine_geometry.tokens, workspace.combine_geometry.hidden, args.no_dispatch);
    deep_jit::ascend::CompilerOptions options;
    // CANN 9.3 的 Hcomm 设备头在 Bisheng C++20 下与系统 libstdc++ 冲突。
    if (is_low_latency)
        options.extra_bisheng_flags.emplace_back("-std=c++17");
    if (not tilexr_include.empty()) {
        DJ_HOST_ASSERT(args.urma_channels != nullptr);
        code = "#define DEEP_GEMM_COMBINE_TILEXR 1\n" + code;
        options.extra_bisheng_flags.emplace_back("-I" + tilexr_include);
    }
    if (runtime->get_dry_run()) {
        jit->compile_without_load("mega_moe", code, options);
        return;
    }
    const auto kernel = jit->compile("mega_moe", code, options);

    // 编译完成后排队时钟对齐，紧接融合 kernel。
    if (args.before_launch)
        args.before_launch();
    const auto stream = get_current_npu_stream();
    if (use_urma) {
        jit->launch(kernel, {.stream = stream, .num_blocks = kNumAICores},
                    args.y.data_ptr(), args.cumulative_local_expert_recv_stats, args.weights, args.num_tokens, args.activation_clamp,
                    args.sym_buffer, args.rms_weight, args.rms_eps, args.timer, args.urma_channels, args.urma_rows);
        return;
    }
    jit->launch(kernel, {.stream = stream, .num_blocks = kNumAICores},
                args.y.data_ptr(), args.cumulative_local_expert_recv_stats, args.weights, args.num_tokens, args.activation_clamp,
                args.sym_buffer, args.rms_weight, args.rms_eps, args.timer);
}

static void launch_dispatch_urma(const MegaMoEArgs& args, const ep64_dispatch::layout::Workspace& workspace,
                                 uint64_t* channels, uint64_t* phase_trace, uint32_t phase_trace_capacity,
                                 const std::string& tilexr_include = "") {
    const auto& config = workspace.config;
    const bool trace_enabled = phase_trace != nullptr;
    const auto entry = trace_enabled ? "mega_moe_impl_trace" : "mega_moe_impl";
    const auto name = trace_enabled ? "mega_moe_dispatch_urma_trace" : "mega_moe_dispatch_urma";
    const bool interleave_nz = args.num_tokens <= 32;
    auto code = std::format(R"(
// MegaMoE geometry: M{} N{} K{}
#include <deep_gemm/ep64_dispatch/mega_moe.hpp>

static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&deep_gemm::ep64_dispatch::{}<{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}>);
}}

)",
        ep64_dispatch::layout::BLOCK_M, ep64_dispatch::layout::BLOCK_N, ep64_dispatch::layout::BLOCK_K,
        entry, config.num_ranks, config.num_experts, config.num_shared_experts, config.num_max_tokens_per_rank,
        config.num_topk, config.hidden, config.intermediate_hidden,
        true, workspace.num_max_progress_blocks,
        args.y.scalar_type() == torch::kFloat32 ? "float" : "bfloat16_t",
        args.rms_weight != nullptr, workspace.dispatch_urma_write_batched, workspace.dispatch_urma_write_peer_owner,
        workspace.dispatch_urma_window, workspace.dispatch_urma_route_cache,
        workspace.dispatch_urma_first_block, workspace.dispatch_urma_reclaim_batches, workspace.dispatch_urma_direct_first_x,
        workspace.dispatch_urma_post_only, workspace.dispatch_urma_first_block_mte, workspace.dispatch_urma_merge_payload,
        workspace.dispatch_urma_expert_segments, workspace.dispatch_urma_interleave_pull, workspace.dispatch_urma_prioritize_epilogue,
        workspace.dispatch_urma_pack_after_recv_counts,
        workspace.combine_geometry.topk, workspace.combine_geometry.tokens, workspace.combine_geometry.hidden,
        interleave_nz);
    if (args.timer != nullptr)
        code = "#define DEEP_GEMM_DISPATCH_TIMER 1\n" + code;
    deep_jit::ascend::CompilerOptions options;
    options.extra_bisheng_flags.emplace_back("-std=c++17");
    if (not tilexr_include.empty()) {
        code = "#define DEEP_GEMM_DISPATCH_TILEXR 1\n" + code;
        code = std::format("#define DEEP_GEMM_TILEXR_OP_MODE {}\n", args.tilexr_op_mode) + code;
        if (args.urma_channels != nullptr)
            code = std::format("#define DEEP_GEMM_COMBINE_TILEXR 1\n#define DEEP_GEMM_COMBINE_URMA_PORT_MODE {}\n", args.urma_port_mode) + code;
        options.extra_bisheng_flags.emplace_back("-I" + tilexr_include);
    }
    if (runtime->get_dry_run()) {
        jit->compile_without_load(name, code, options);
        return;
    }
    const auto kernel = jit->compile(name, code, options);
    if (args.before_launch)
        args.before_launch();

    const ep64_dispatch::layout::SymBuffer sym_buffer{
        args.sym_buffer.base, args.sym_buffer.rank_idx, args.sym_buffer.offsets, channels,
        args.urma_channels, args.urma_rows};
    const auto as_dispatch_weight = [](mega_moe::layout::LinearWeights weight) {
        return ep64_dispatch::layout::LinearWeights{weight.data, weight.sf};
    };
    const ep64_dispatch::layout::Weights weights{
        as_dispatch_weight(args.weights.l1), as_dispatch_weight(args.weights.l2),
        as_dispatch_weight(args.weights.shared_l1), as_dispatch_weight(args.weights.shared_l2)};
    const auto stream = get_current_npu_stream();
    if (trace_enabled) {
        jit->launch(kernel, {.stream = stream, .num_blocks = kNumAICores},
                    args.y.data_ptr(), args.cumulative_local_expert_recv_stats, weights, args.num_tokens,
                    args.activation_clamp, sym_buffer, args.rms_weight, args.rms_eps, phase_trace, phase_trace_capacity, args.timer);
    } else {
        jit->launch(kernel, {.stream = stream, .num_blocks = kNumAICores},
                    args.y.data_ptr(), args.cumulative_local_expert_recv_stats, weights, args.num_tokens,
                    args.activation_clamp, sym_buffer, args.rms_weight, args.rms_eps, args.timer);
    }
}

} // namespace deep_gemm
