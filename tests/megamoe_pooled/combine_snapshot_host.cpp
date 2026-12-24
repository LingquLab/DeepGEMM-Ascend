// Copyright (c) 2026, DeepGEMM Ascend contributors.
// ACL direct-launch correctness runner for C-only v2 snapshots, BF16/FP32 and
// RMS on/off. Resources remain live until the launch stream has completed.
#include <deep_gemm/megamoe_pooled/combine/config.hpp>
#include <acl/acl.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using namespace deep_gemm::megamoe_pooled;
namespace c = deep_gemm::megamoe_pooled::combine;
static void check(aclError status) {
    if (status != ACL_SUCCESS) throw std::runtime_error("ACL status " + std::to_string(status));
}
static uint16_t bf16(float f) {
    uint32_t bits; std::memcpy(&bits, &f, 4);
    return static_cast<uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}
static float fp32(uint16_t h) { uint32_t b = uint32_t{h} << 16; float f; std::memcpy(&f, &b, 4); return f; }
struct DeviceMemory {
    void* pointer = nullptr;
    explicit DeviceMemory(size_t bytes) { check(aclrtMalloc(&pointer, bytes, ACL_MEM_MALLOC_HUGE_FIRST)); }
    ~DeviceMemory() { if (pointer) aclrtFree(pointer); }
    DeviceMemory(const DeviceMemory&) = delete;
    DeviceMemory& operator=(const DeviceMemory&) = delete;
};
struct FinishStream {
    aclrtStream stream;
    ~FinishStream() { if (stream) aclrtSynchronizeStream(stream); }
};

static void snapshot(aclrtFuncHandle kernel, aclrtStream stream, uint32_t workers,
                     uint32_t topk, uint32_t shared, bool fp, bool rms) {
    ShapeConfig shape{1, 0, 1, shared, 3, 8, topk, 5120, 2304, shared ? 2u : 1u, 0};
    const auto plan = compute_workspace_layout(shape, c::private_sizes(shape, workers));
    if (!plan.ok) throw std::runtime_error("workspace layout failed");
    std::vector<uint64_t> storage((plan.total_bytes + 256u) / 8u);
    const uint64_t host_base = (reinterpret_cast<uintptr_t>(storage.data()) + 127u) & ~uintptr_t{127};
    const uint64_t ybytes = uint64_t{shape.num_tokens} * shape.hidden * (fp ? 4u : 2u);
    DeviceMemory workspace(plan.total_bytes), output(ybytes + 128u), weight(shape.hidden * (fp ? 4u : 2u));
    DeviceMemory args(sizeof(RunConfig));
    FinishStream finish{stream};  // destroyed before any launch-owned allocation
    RunConfig run{};
    run.protocol_version = kProtocolVersion; run.epoch = 7; run.shape = shape;
    run.pool_map = make_pool_map(1, 1, 1, 1, workers); run.regions = plan.regions;
    run.workspace_base = host_base; run.workspace_bytes = plan.total_bytes;
    run.output_is_fp32 = fp; run.enable_rms_norm = rms; run.rms_eps = 1e-5f;
    run.output_y = reinterpret_cast<uintptr_t>(output.pointer);
    run.rms_weight = reinterpret_cast<uintptr_t>(weight.pointer);
    // This C-only snapshot never dereferences other pools' required inputs.
    run.wsf_l1 = run.wsf_l2 = run.input_x = run.input_x_sf = 128u;
    run.shared_w1 = run.shared_wsf1 = run.shared_w2 = run.shared_wsf2 = 128u;
    c::initialize_host_workspace(run, reinterpret_cast<void*>(host_base));
    std::memset(region_ptr<uint8_t>(host_base, run.regions.return_buf), 0xff, run.regions.return_buf.bytes);
    if (run.regions.shared_out.bytes)
        std::memset(region_ptr<uint8_t>(host_base, run.regions.shared_out), 0xff, run.regions.shared_out.bytes);
    std::memset(region_ptr<uint8_t>(host_base, run.regions.return_map), 0xff, run.regions.return_map.bytes);
    *block_desc_ptr(host_base + run.regions.block_desc.offset, 0) = {7, 0, 0, 0, 0, shape.num_tokens * topk};
    for (uint32_t t = 0; t < shape.num_tokens; ++t) {
        region_ptr<uint32_t>(host_base, run.regions.expect_mask)[t] = topk == 32u ? ~0u : (1u << topk) - 1u;
        for (uint32_t p = 0; p < topk; ++p) {
            const uint32_t u = topk * shape.num_max_tokens_per_rank - 1u - (t * topk + p);
            *row_desc_ptr(host_base, run.regions, 0, t * topk + p) = {0, t, p, u, .5f};
            region_ptr<uint32_t>(host_base, run.regions.return_map)[t * topk + p] = u;
            auto* z = region_ptr<uint16_t>(host_base, run.regions.z, z_tile_byte_offset(0, t * topk + p, 0, shape.hidden));
            for (uint32_t h = 0; h < shape.hidden; ++h) z[h] = bf16(.125f + p * .015625f + (h % 5u) * .0078125f);
        }
    }
    if (shared) {
        *block_desc_ptr(host_base + run.regions.block_desc.offset, 1) = {7, 1, 1, kNone, 0, shape.num_tokens};
        for (uint32_t t = 0; t < shape.num_tokens; ++t) {
            *row_desc_ptr(host_base, run.regions, 1, t) = {0, t, kNone, kNone, 1.f};
            auto* z = region_ptr<uint16_t>(host_base, run.regions.z, z_tile_byte_offset(1, t, 0, shape.hidden));
            for (uint32_t h = 0; h < shape.hidden; ++h) z[h] = bf16(.0625f);
        }
    }
    for (uint32_t s = 0; s < shape.num_block_slots; ++s) {
        *signal_ptr(host_base, run.regions.plan_ready, s) = 1;
        *signal_ptr(host_base, run.regions.g_done, s) = 1;
        for (uint32_t j = 0; j < shape.num_z_slices(); ++j)
            *signal_ptr(host_base, run.regions.z_ready, z_ready_flat_idx(s, j, shape.num_z_slices())) = 1;
    }
    *signal_ptr(host_base, run.regions.route_ready) = 7;
    *signal_ptr(host_base, run.regions.nblocks) = shape.num_block_slots;
    *signal_ptr(host_base, run.regions.d_end) = 7;
    *signal_ptr(host_base, run.regions.g_end) = 7;
    check(aclrtMemcpy(workspace.pointer, plan.total_bytes, reinterpret_cast<void*>(host_base),
        plan.total_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    run.workspace_base = reinterpret_cast<uintptr_t>(workspace.pointer);
    c::validate(run);
    std::vector<uint32_t> weights(shape.hidden, fp ? 0x3f800000u : 0x3f803f80u);
    check(aclrtMemcpy(weight.pointer, shape.hidden * (fp ? 4u : 2u), weights.data(),
        shape.hidden * (fp ? 4u : 2u), ACL_MEMCPY_HOST_TO_DEVICE));
    check(aclrtMemset(output.pointer, ybytes + 128u, 0xcc, ybytes + 128u));
    check(aclrtMemcpy(args.pointer, sizeof(run), &run, sizeof(run), ACL_MEMCPY_HOST_TO_DEVICE));
    struct { void* config; void* table; } parameters{args.pointer, nullptr};
    check(aclrtLaunchKernelWithHostArgs(kernel, workers, stream, nullptr, &parameters, sizeof(parameters), nullptr, 0));
    check(aclrtSynchronizeStream(stream));
    check(aclrtMemcpy(reinterpret_cast<void*>(host_base), plan.total_bytes, workspace.pointer,
        plan.total_bytes, ACL_MEMCPY_DEVICE_TO_HOST));
    if (*signal_ptr(host_base, run.regions.c_end) != 7u || *signal_ptr(host_base, run.regions.abort_slots, 4u))
        throw std::runtime_error("missing CEnd or unexpected Abort");
    for (uint32_t s = 0; s < shape.num_block_slots; ++s)
        if (*signal_ptr(host_base, run.regions.block_free, s) != 1u) throw std::runtime_error("missing Free");
    std::vector<uint64_t> result((ybytes + 128u) / 8u);
    check(aclrtMemcpy(result.data(), ybytes + 128u, output.pointer, ybytes + 128u, ACL_MEMCPY_DEVICE_TO_HOST));
    std::vector<float> expected(shape.hidden);
    long double squares = 0;
    const auto* ret_bank = reinterpret_cast<const uint16_t*>(
        host_base + run.regions.return_buf.offset + return_bank_offset(shape, run.epoch));
    const uint64_t ret_stride = return_row_stride_elems(shape.hidden);
    for (uint32_t h = 0; h < shape.hidden; ++h) {
        float sum = 0;
        for (uint32_t p = 0; p < topk; ++p) {
            const uint32_t u = topk * shape.num_max_tokens_per_rank - 1u - p;
            const uint16_t value = ret_bank[uint64_t{u} * ret_stride + h];
            if (value != bf16(.125f + p * .015625f + (h % 5u) * .0078125f))
                throw std::runtime_error("Return differs from Z");
            sum += fp32(value);
        }
        if (shared) sum += .0625f;
        expected[h] = fp ? sum : fp32(bf16(sum));
        squares += static_cast<long double>(expected[h]) * expected[h];
    }
    const float inv = 1.f / std::sqrt(static_cast<float>(squares / shape.hidden) + run.rms_eps);
    for (uint32_t t = 0; t < shape.num_tokens; ++t) for (uint32_t h = 0; h < shape.hidden; ++h) {
        float ref = rms ? expected[h] * inv : expected[h];
        if (!fp) ref = fp32(bf16(ref));
        const uint64_t index = uint64_t{t} * shape.hidden + h;
        const float actual = fp ? reinterpret_cast<const float*>(result.data())[index] :
            fp32(reinterpret_cast<const uint16_t*>(result.data())[index]);
        if (!std::isfinite(actual) || std::abs(actual - ref) > (fp ? 1e-6f + 1e-5f * std::abs(ref) : 0.f))
            throw std::runtime_error("incorrect Y");
    }
    for (size_t b = ybytes; b < ybytes + 128u; ++b)
        if (reinterpret_cast<const uint8_t*>(result.data())[b] != 0xcc) throw std::runtime_error("Y guard overwritten");
    std::printf("PASS H=5120 T=3 P=%u F=%u AIV=%u fp32=%u rms=%u Q=%u\n", topk, shared, workers,
        fp, rms, c::ub_plan(shape, fp, rms).q);
}

int main(int argc, char** argv) {
    if (argc != 3) { std::fprintf(stderr, "usage: %s BINARY DEVICE\n", argv[0]); return 2; }
    char* end = nullptr; const long device = std::strtol(argv[2], &end, 10);
    if (!*argv[2] || *end || device < 0 || device > INT32_MAX) return 2;
    aclrtStream stream = nullptr; aclrtBinHandle binary = nullptr;
    bool initialized = false, selected = false;
    int result = 0;
    try {
        check(aclInit(nullptr)); initialized = true;
        check(aclrtSetDevice(static_cast<int>(device))); selected = true;
        check(aclrtCreateStream(&stream)); check(aclrtBinaryLoadFromFile(argv[1], nullptr, &binary));
        aclrtFuncHandle kernel = nullptr; check(aclrtBinaryGetFunction(binary, "pooled_combine_snapshot", &kernel));
        for (uint32_t n : {1u, 3u, 16u}) for (uint32_t p : {6u, 32u})
            for (uint32_t f : {0u, 2u}) for (bool fp : {false, true}) for (bool rms : {false, true})
                snapshot(kernel, stream, n, p, f, fp, rms);
    } catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); result = 1; }
    if (stream && aclrtSynchronizeStream(stream) != ACL_SUCCESS) result = 1;
    if (binary && aclrtBinaryUnLoad(binary) != ACL_SUCCESS) result = 1;
    if (stream && aclrtDestroyStream(stream) != ACL_SUCCESS) result = 1;
    if (selected && aclrtResetDevice(static_cast<int>(device)) != ACL_SUCCESS) result = 1;
    if (initialized && aclFinalize() != ACL_SUCCESS) result = 1;
    return result;
}
