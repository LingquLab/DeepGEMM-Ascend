#include <acl/acl.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "readiness_probe.hpp"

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
    CHECK_ACL(aclrtMalloc(&allocation, sizeof(recv_probe::Buffers), ACL_MEM_MALLOC_HUGE_FIRST));
    aclrtBinHandle binary = nullptr;
    CHECK_ACL(aclrtBinaryLoadFromFile(argv[1], nullptr, &binary));
    auto* host = static_cast<recv_probe::Buffers*>(std::calloc(1, sizeof(recv_probe::Buffers)));
    if (!host) return 1;
    uint64_t expected[8];
    for (uint32_t i = 0; i < 8; ++i) {
        expected[i] = 0x1000000080000000ULL + i;
        std::memcpy(host->metadata + i / 4 * recv_probe::metadata_stride + i % 4 * 8, expected + i, 8);
    }
    for (uint32_t group = 0; group < 2; ++group)
        std::memcpy(host->epochs + group * 128, &recv_probe::epoch, 8);
    bool passed = true;
    uint64_t observed[2][2] = {};
    for (uint32_t mode = 0; mode < 2; ++mode) {
        std::memset(host->result, 0, sizeof(host->result));
        CHECK_ACL(aclrtMemcpy(allocation, sizeof(*host), host, sizeof(*host), ACL_MEMCPY_HOST_TO_DEVICE));
        aclrtFuncHandle function = nullptr;
        const char* name = mode ? "_ZN10recv_probe10epoch_rowsILb1EEEvPh" : "_ZN10recv_probe10epoch_rowsILb0EEEvPh";
        CHECK_ACL(aclrtBinaryGetFunction(binary, name, &function));
        struct { void* pointer; } args{allocation};
        CHECK_ACL(aclrtLaunchKernelWithHostArgs(function, 1, stream, nullptr, &args, sizeof(args), nullptr, 0));
        CHECK_ACL(aclrtSynchronizeStream(stream));
        CHECK_ACL(aclrtMemcpy(host, sizeof(*host), allocation, sizeof(*host), ACL_MEMCPY_DEVICE_TO_HOST));
        for (uint32_t i = 0; i < 8; ++i) passed &= host->result[i] == expected[i];
        observed[mode][0] = host->result[8]; observed[mode][1] = host->result[9];
        passed &= host->result[8] == recv_probe::epoch;
        passed &= host->result[9] == (mode ? recv_probe::epoch : recv_probe::progress_sentinel);
    }
    CHECK_ACL(aclrtBinaryUnLoad(binary));
    CHECK_ACL(aclrtFree(allocation));
    CHECK_ACL(aclrtDestroyStream(stream));
    CHECK_ACL(aclFinalize());
    std::free(host);
    std::printf("{\"status\":\"%s\",\"device\":%d,\"metadata_records\":8,\"metadata_stride\":%llu,"
        "\"old_epoch_rows\":[%llu,%llu],\"fixed_epoch_rows\":[%llu,%llu]}\n", passed ? "PASS" : "FAIL", device,
        static_cast<unsigned long long>(recv_probe::metadata_stride),
        static_cast<unsigned long long>(observed[0][0]), static_cast<unsigned long long>(observed[0][1]),
        static_cast<unsigned long long>(observed[1][0]), static_cast<unsigned long long>(observed[1][1]));
    return passed ? 0 : 2;
}
