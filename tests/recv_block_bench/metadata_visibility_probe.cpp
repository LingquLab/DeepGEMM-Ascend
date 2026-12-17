#include <acl/acl.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include "metadata_visibility_probe.hpp"

#define CHECK_ACL(call) do { const auto code = (call); if (code != ACL_SUCCESS) { \
    std::fprintf(stderr, "%s failed: %d\n", #call, int(code)); \
    const char* recent = aclGetRecentErrMsg(); if (recent) std::fprintf(stderr, "%.2200s\n", recent); return 1; } } while (0)

int main(int argc, char** argv) {
    if (argc != 3) return 1;
    const int device = std::atoi(argv[2]);
    if (device < 0 || device > 7) return 1;
    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(device));
    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));
    void* allocation = nullptr;
    CHECK_ACL(aclrtMalloc(&allocation, sizeof(metadata_probe::Buffers), ACL_MEM_MALLOC_HUGE_FIRST));
    aclrtBinHandle binary = nullptr;
    CHECK_ACL(aclrtBinaryLoadFromFile(argv[1], nullptr, &binary));
    auto* host = static_cast<metadata_probe::Buffers*>(std::calloc(1, sizeof(metadata_probe::Buffers)));
    if (!host) return 1;
    std::printf("{\"status\":\"OBSERVED\",\"device\":%d,\"trials_per_configuration\":%u,\"configurations\":[", device, metadata_probe::trials);
    bool first = true;
    for (uint32_t mode = 0; mode < 3; ++mode) {
        aclrtFuncHandle function = nullptr;
        const char* names[]{"_ZN14metadata_probe7consumeILj0EEEvPh", "_ZN14metadata_probe7consumeILj1EEEvPh", "_ZN14metadata_probe7consumeILj2EEEvPh"};
        const char* name = names[mode];
        CHECK_ACL(aclrtBinaryGetFunction(binary, name, &function));
        std::memset(host, 0, sizeof(*host));
        CHECK_ACL(aclrtMemcpy(allocation, sizeof(*host), host, sizeof(*host), ACL_MEMCPY_HOST_TO_DEVICE));
        struct { void* pointer; } args{allocation};
        CHECK_ACL(aclrtLaunchKernelWithHostArgs(function, 1, stream, nullptr, &args, sizeof(args), nullptr, 0));
        CHECK_ACL(aclrtSynchronizeStream(stream));
        CHECK_ACL(aclrtMemcpy(host, sizeof(*host), allocation, sizeof(*host), ACL_MEMCPY_DEVICE_TO_HOST));
        std::printf("%s{\"load_policy\":%u,\"failures\":%llu,\"first_trial\":%llu,\"first_expert\":%llu,\"ub_mask\":%llu,\"gm_mask\":%llu,\"published_round\":%llu,\"before_clear_masks\":%llu,\"after_first_masks\":%llu,\"next_source1_before\":%llu,\"next_source1_after\":%llu}",
            first ? "" : ",", mode, static_cast<unsigned long long>(host->result[0]),
            static_cast<unsigned long long>(host->result[1]), static_cast<unsigned long long>(host->result[2]),
            static_cast<unsigned long long>(host->result[3]), static_cast<unsigned long long>(host->result[4]),
            static_cast<unsigned long long>(host->result[10]), static_cast<unsigned long long>(host->result[5]),
            static_cast<unsigned long long>(host->result[6]), static_cast<unsigned long long>(host->result[8]),
            static_cast<unsigned long long>(host->result[7]));
        first = false;
    }
    std::printf("]}\n");
    CHECK_ACL(aclrtBinaryUnLoad(binary));
    CHECK_ACL(aclrtFree(allocation));
    CHECK_ACL(aclrtDestroyStream(stream));
    CHECK_ACL(aclFinalize());
    std::free(host);
    return 0;
}
