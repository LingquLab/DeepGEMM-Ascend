// Copyright (c) 2026, DeepGEMM Ascend contributors.
// Stage 1 Ascend A5 Host runner for weights_snapshot.asc (v2 3+3 weight pool + K32 row-sharding).
//
// Build on Ascend A5 host:
//   g++ -std=c++20 -O2 -Ideep_gemm/include -I"${ASCEND_HOME_PATH}/include" \
//     tests/megamoe_pooled/weights_snapshot_host.cpp \
//     -L"${ASCEND_HOME_PATH}/lib64" -lascendcl -o /tmp/weights_snapshot_host
//
// Run:
//   /tmp/weights_snapshot_host /tmp/weights_snapshot.o 0

#include <acl/acl.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

#include <deep_gemm/megamoe_pooled/weights/config.hpp>

using namespace deep_gemm::megamoe_pooled;
using namespace deep_gemm::megamoe_pooled::weights;

namespace {

#define ACL_CHECK(expr)                                                                     \
    do {                                                                                    \
        aclError _e = (expr);                                                               \
        if (_e != ACL_SUCCESS) {                                                            \
            std::fprintf(stderr, "ACL error %d at %s:%d: %s\n", _e, __FILE__, __LINE__, #expr); \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (0)

std::vector<uint8_t> read_binary(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        std::fprintf(stderr, "Failed to open kernel binary: %s\n", path);
        std::exit(1);
    }
    const auto sz = f.tellg();
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(buf.data()), sz);
    return buf;
}

bool verify_expert(const std::vector<uint8_t>& w4, const std::vector<uint8_t>& w_pool,
                   uint32_t layer_idx, uint32_t expert, uint32_t slot, uint32_t H, uint32_t I) {
    const uint64_t slot_bytes = (layer_idx == 0u) ? w1_slot_bytes(H, I) : w2_slot_bytes(H, I);
    const uint64_t src_off = (layer_idx == 0u) ? w4_l1_expert_byte_offset(expert, H, I)
                                               : w4_l2_expert_byte_offset(expert, H, I);
    const uint64_t dst_off = static_cast<uint64_t>(slot) * slot_bytes;
    for (uint64_t b = 0u; b < slot_bytes / 2u; ++b) {
        const uint8_t packed = w4[src_off + b];
        const uint8_t lo = expand_fp4_nibble(static_cast<uint8_t>(packed & 0x0fu));
        const uint8_t hi = expand_fp4_nibble(static_cast<uint8_t>(packed >> 4u));
        if (w_pool[dst_off + 2u * b] != lo || w_pool[dst_off + 2u * b + 1u] != hi) {
            std::fprintf(stderr, "Mismatch layer=%u expert=%u slot=%u byte=%llu\n",
                         layer_idx, expert, slot, static_cast<unsigned long long>(b));
            return false;
        }
    }
    return true;
}

int run_case(aclrtFuncHandle fn, aclrtStream stream, uint32_t L, uint32_t workers,
             uint32_t H, uint32_t I, bool with_mock_g) {
    RunConfig cfg{};
    cfg.protocol_version = kProtocolVersion;
    cfg.epoch = 7u;
    cfg.shape.num_ranks = 1u;
    cfg.shape.rank = 0u;
    cfg.shape.num_experts = L;
    cfg.shape.num_shared_experts = 0u;
    cfg.shape.num_tokens = 1u;
    cfg.shape.num_max_tokens_per_rank = 1u;
    cfg.shape.num_topk = 1u;
    cfg.shape.hidden = H;
    cfg.shape.intermediate_hidden = I;
    cfg.shape.num_block_slots = 1u;
    cfg.pool_map = make_pool_map(0u, 0u, workers, 0u, 0u);
    cfg.timeout_cycles = 500'000'000ull;  // 0.5 s at 1 GHz

    PoolPrivateSizes priv{};
    priv.w_private_bytes = required_w_private_bytes(workers, true);
    if (!build_region_table(cfg.shape, priv, cfg.regions)) {
        std::fprintf(stderr, "build_region_table failed\n");
        return 1;
    }

    const uint64_t w4_l1_bytes = static_cast<uint64_t>(L) * w1_slot_bytes(H, I) / 2u;
    const uint64_t w4_l2_bytes = static_cast<uint64_t>(L) * w2_slot_bytes(H, I) / 2u;

    void* dev_ws = nullptr;
    void* dev_w4_l1 = nullptr;
    void* dev_w4_l2 = nullptr;
    void* dev_cfg = nullptr;
    ACL_CHECK(aclrtMalloc(&dev_ws, cfg.regions.total_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&dev_w4_l1, w4_l1_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&dev_w4_l2, w4_l2_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&dev_cfg, sizeof(RunConfig), ACL_MEM_MALLOC_HUGE_FIRST));

    cfg.workspace_base = reinterpret_cast<uint64_t>(dev_ws);
    cfg.workspace_bytes = cfg.regions.total_bytes;
    cfg.w4_l1 = reinterpret_cast<uint64_t>(dev_w4_l1);
    cfg.w4_l2 = reinterpret_cast<uint64_t>(dev_w4_l2);
    cfg.wsf_l1 = 0x310000000ull;
    cfg.wsf_l2 = 0x330000000ull;

    validate_run_config(cfg, false, pool_mask(PoolId::kW));

    std::vector<uint8_t> h_w4_l1(w4_l1_bytes), h_w4_l2(w4_l2_bytes);
    for (uint64_t i = 0u; i < w4_l1_bytes; ++i) h_w4_l1[i] = static_cast<uint8_t>((i * 37u + 0x11u) & 0xffu);
    for (uint64_t i = 0u; i < w4_l2_bytes; ++i) h_w4_l2[i] = static_cast<uint8_t>((i * 53u + 0xa5u) & 0xffu);

    ACL_CHECK(aclrtMemset(dev_ws, cfg.regions.total_bytes, 0, cfg.regions.total_bytes));
    ACL_CHECK(aclrtMemcpy(dev_w4_l1, w4_l1_bytes, h_w4_l1.data(), w4_l1_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(dev_w4_l2, w4_l2_bytes, h_w4_l2.data(), w4_l2_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(dev_cfg, sizeof(RunConfig), &cfg, sizeof(RunConfig), ACL_MEMCPY_HOST_TO_DEVICE));

    struct KernelArgs {
        void* cfg_ptr;
        uint32_t enable_mock_g;
        uint32_t pad;
    } kargs{dev_cfg, with_mock_g ? 1u : 0u, 0u};

    const uint32_t blocks = workers + (with_mock_g ? 1u : 0u);
    ACL_CHECK(aclrtLaunchKernel(fn, blocks, &kargs, sizeof(kargs), stream));
    ACL_CHECK(aclrtSynchronizeStream(stream));

    uint32_t w_end = 0u;
    ACL_CHECK(aclrtMemcpy(&w_end, sizeof(w_end),
                          static_cast<uint8_t*>(dev_ws) + cfg.regions.w_end.offset,
                          sizeof(w_end), ACL_MEMCPY_DEVICE_TO_HOST));
    if (w_end != cfg.epoch) {
        std::fprintf(stderr, "FAIL L=%u workers=%u: WEnd=%u expected=%u\n", L, workers, w_end, cfg.epoch);
        return 1;
    }

    // Verify final resident experts in W1Pool[0..2] and W2Pool[0..2]
    std::vector<uint8_t> h_w1(cfg.regions.w1_pool.bytes), h_w2(cfg.regions.w2_pool.bytes);
    ACL_CHECK(aclrtMemcpy(h_w1.data(), h_w1.size(),
                          static_cast<uint8_t*>(dev_ws) + cfg.regions.w1_pool.offset,
                          h_w1.size(), ACL_MEMCPY_DEVICE_TO_HOST));
    ACL_CHECK(aclrtMemcpy(h_w2.data(), h_w2.size(),
                          static_cast<uint8_t*>(dev_ws) + cfg.regions.w2_pool.offset,
                          h_w2.size(), ACL_MEMCPY_DEVICE_TO_HOST));

    for (uint32_t s = 0u; s < kWeightPoolSlots; ++s) {
        if (s >= L) continue;
        uint32_t last_e = s;
        while (last_e + kWeightPoolSlots < L) last_e += kWeightPoolSlots;
        if (!verify_expert(h_w4_l1, h_w1, 0u, last_e, s, H, I) ||
            !verify_expert(h_w4_l2, h_w2, 1u, last_e, s, H, I)) {
            return 1;
        }
    }

    std::vector<WorkerTimingSlot> timing(workers);
    const uint64_t t_off = cfg.regions.w_private.offset + (1ull + 2ull * workers) * kSignalStrideBytes;
    ACL_CHECK(aclrtMemcpy(timing.data(), timing.size() * sizeof(WorkerTimingSlot),
                          static_cast<uint8_t*>(dev_ws) + t_off,
                          timing.size() * sizeof(WorkerTimingSlot), ACL_MEMCPY_DEVICE_TO_HOST));
    uint64_t min_b = timing[0].begin_cycle, max_e = timing[0].end_cycle;
    for (uint32_t i = 1u; i < workers; ++i) {
        if (timing[i].begin_cycle < min_b) min_b = timing[i].begin_cycle;
        if (timing[i].end_cycle > max_e) max_e = timing[i].end_cycle;
    }
    std::printf("[PASS] NPU L=%u workers=%u H=%u I=%u span=%.3f us\n",
                L, workers, H, I, static_cast<double>(max_e - min_b) / 1000.0);

    ACL_CHECK(aclrtFree(dev_cfg));
    ACL_CHECK(aclrtFree(dev_w4_l2));
    ACL_CHECK(aclrtFree(dev_w4_l1));
    ACL_CHECK(aclrtFree(dev_ws));
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <weights_snapshot.o> <device_id>\n", argv[0]);
        return 1;
    }
    const int device_id = std::atoi(argv[2]);
    ACL_CHECK(aclInit(nullptr));
    ACL_CHECK(aclrtSetDevice(device_id));
    aclrtStream stream = nullptr;
    ACL_CHECK(aclrtCreateStream(&stream));

    auto bin_data = read_binary(argv[1]);
    aclrtBinHandle bin = nullptr;
    aclrtFuncHandle fn = nullptr;
    ACL_CHECK(aclrtBinaryLoadFromData(bin_data.data(), bin_data.size(), nullptr, &bin));
    ACL_CHECK(aclrtBinaryGetFunction(bin, "pooled_weights_snapshot", &fn));

    if (run_case(fn, stream, 1u, 16u, 5120u, 2304u, false) != 0) return 1;
    if (run_case(fn, stream, 6u, 16u, 5120u, 2304u, true) != 0) return 1;
    if (run_case(fn, stream, 7u, 16u, 5120u, 2304u, true) != 0) return 1;

    ACL_CHECK(aclrtBinaryUnLoad(bin));
    ACL_CHECK(aclrtDestroyStream(stream));
    ACL_CHECK(aclrtResetDevice(device_id));
    ACL_CHECK(aclFinalize());
    std::printf("ALL NPU Stage 1 weights_snapshot tests PASSED.\n");
    return 0;
}
