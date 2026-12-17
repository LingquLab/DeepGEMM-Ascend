#include <acl/acl.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include "metadata_visibility_probe.hpp"

#define CHECK_ACL(call) do { const auto code = (call); if (code != ACL_SUCCESS) { \
    std::fprintf(stderr, "%s failed: %d\n", #call, int(code)); return 1; } } while (0)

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
    for (uint32_t mode = 0; mode < 2; ++mode) {
        aclrtFuncHandle function = nullptr;
        const char* name = mode ? "_ZN14metadata_probe7consumeILb1EEEvPhjj" : "_ZN14metadata_probe7consumeILb0EEEvPhjj";
        CHECK_ACL(aclrtBinaryGetFunction(binary, name, &function));
        for (uint32_t prime = 0; prime < 2; ++prime) {
            for (uint32_t delay : {0u, 128u, 1024u}) {
                std::memset(host, 0, sizeof(*host));
                CHECK_ACL(aclrtMemcpy(allocation, sizeof(*host), host, sizeof(*host), ACL_MEMCPY_HOST_TO_DEVICE));
                struct { void* pointer; uint32_t delay; uint32_t prime; } args{allocation, delay, prime};
                CHECK_ACL(aclrtLaunchKernelWithHostArgs(function, 1, stream, nullptr, &args, sizeof(args), nullptr, 0));
                CHECK_ACL(aclrtSynchronizeStream(stream));
                CHECK_ACL(aclrtMemcpy(host, sizeof(*host), allocation, sizeof(*host), ACL_MEMCPY_DEVICE_TO_HOST));
                std::printf("%s{\"dma_clear\":%u,\"prime_scalar\":%u,\"producer_delay\":%u,\"failures\":%llu,\"first_trial\":%llu,\"first_expert\":%llu,\"first_mask\":%llu,\"consumer_step\":%llu,\"producer_step\":%llu}",
                    first ? "" : ",", mode, prime, delay, static_cast<unsigned long long>(host->result[0]),
                    static_cast<unsigned long long>(host->result[1]), static_cast<unsigned long long>(host->result[2]),
                    static_cast<unsigned long long>(host->result[3]), static_cast<unsigned long long>(host->result[9]),
                    static_cast<unsigned long long>(host->result[10]));
                first = false;
            }
        }
    }
    std::printf("]}\n");
    CHECK_ACL(aclrtBinaryUnLoad(binary));
    CHECK_ACL(aclrtFree(allocation));
    CHECK_ACL(aclrtDestroyStream(stream));
    CHECK_ACL(aclFinalize());
    std::free(host);
    return 0;
}
