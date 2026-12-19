// Copyright (c) 2026, DeepGEMM Ascend contributors.
// Stage 0 Ascend A5 single-card ACL host runner for MM-002 cross-engine visibility probes.

#include <acl/acl.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "visibility_probe_stage0.hpp"

using namespace deep_gemm::megamoe_pooled::stage0_probe;

#define CHECK_ACL(call)                                                                           \
    do {                                                                                          \
        const auto code__ = (call);                                                               \
        if (code__ != ACL_SUCCESS) {                                                              \
            std::fprintf(stderr, "%s failed: %d\n", #call, static_cast<int>(code__));             \
            const char* recent__ = aclGetRecentErrMsg();                                          \
            if (recent__) std::fprintf(stderr, "%.2000s\n", recent__);                            \
            return 1;                                                                             \
        }                                                                                         \
    } while (0)

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <visibility_probe_stage0.o> <device_id>\n", argv[0]);
        return 1;
    }
    const char* bin_path = argv[1];
    const int device = std::atoi(argv[2]);

    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(device));
    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));
    aclrtBinHandle binary = nullptr;
    CHECK_ACL(aclrtBinaryLoadFromFile(bin_path, nullptr, &binary));

    void* dev_buf = nullptr;
    CHECK_ACL(aclrtMalloc(&dev_buf, sizeof(VisibilityProbeBuf), ACL_MEM_MALLOC_HUGE_FIRST));

    std::vector<uint8_t> host_raw(sizeof(VisibilityProbeBuf), 0u);
    auto* host_buf = reinterpret_cast<VisibilityProbeBuf*>(host_raw.data());
    std::memset(host_buf->fix_probe_b, 0x38, sizeof(host_buf->fix_probe_b));
    for (auto& v : host_buf->fix_probe_sfa) v = 0x7f7f;
    for (auto& v : host_buf->fix_probe_sfb) v = 0x7f7f;

    const char* probe_names[4] = {
        "stage0_probe_fix_vis",
        "stage0_probe_fix_vis_nobarrier",
        "stage0_probe_mte3_mte2",
        "stage0_probe_mte3_mte2_nobarrier",
    };
    const char* probe_labels[4] = {
        "Probe 1a (MM-002 AIC PIPE_FIX -> cross-domain AIV MTE2, WITH barrier)",
        "Probe 1b (Negative counterexample: AIC PIPE_FIX -> AIV, NO barrier)",
        "Probe 2a (MM-002 AIV MTE3 -> cross-domain AIC MTE2 -> PIPE_S retire, WITH barrier)",
        "Probe 2b (Negative counterexample: AIV MTE3 -> AIC MTE2, NO PIPE_MTE2->PIPE_S)",
    };
    const bool expect_pass[4] = {true, false, true, false};

    int status = 0;
    for (int p = 0; p < 4; ++p) {
        host_buf->aic_to_aiv_ready.value = 0u;
        host_buf->aiv_to_aic_ack.value = 0u;
        host_buf->aiv_to_aic_ready.value = 0u;
        host_buf->aic_to_aiv_free.value = 0u;
        host_buf->result_failures.value = 0u;
        host_buf->result_rounds_done.value = 0u;
        host_buf->result_first_round.value = 0u;
        host_buf->result_observed.value = 0u;

        CHECK_ACL(aclrtMemcpy(dev_buf, sizeof(VisibilityProbeBuf), host_buf,
                              sizeof(VisibilityProbeBuf), ACL_MEMCPY_HOST_TO_DEVICE));

        aclrtFuncHandle fn = nullptr;
        CHECK_ACL(aclrtBinaryGetFunction(binary, probe_names[p], &fn));
        struct { void* raw; } args{dev_buf};
        CHECK_ACL(aclrtLaunchKernelWithHostArgs(fn, 32, stream, nullptr, &args, sizeof(args), nullptr, 0));
        CHECK_ACL(aclrtSynchronizeStream(stream));

        CHECK_ACL(aclrtMemcpy(host_buf, sizeof(VisibilityProbeBuf), dev_buf,
                              sizeof(VisibilityProbeBuf), ACL_MEMCPY_DEVICE_TO_HOST));

        const bool zero_fail = (host_buf->result_rounds_done.value == kProbeRounds &&
                                host_buf->result_failures.value == 0u);
        std::printf("[PROBE] %s: rounds=%u/%u failures=%u first_fail_round=%u first_obs=0x%x -> %s\n",
                    probe_labels[p],
                    host_buf->result_rounds_done.value,
                    kProbeRounds,
                    host_buf->result_failures.value,
                    host_buf->result_first_round.value,
                    host_buf->result_observed.value,
                    expect_pass[p] ? (zero_fail ? "PASS" : "FAIL")
                                   : (zero_fail ? "OBSERVED_NO_RACE" : "OBSERVED_RACE_AS_EXPECTED"));
        if (expect_pass[p] && !zero_fail) status = 1;
    }

    CHECK_ACL(aclrtFree(dev_buf));
    CHECK_ACL(aclrtBinaryUnLoad(binary));
    CHECK_ACL(aclrtDestroyStream(stream));
    CHECK_ACL(aclFinalize());
    return status;
}
