// Direct ACL launcher; no HCCL, URMA or Torch host extension dependency.
#include <acl/acl.h>
#include <cstddef>
#include <cstdint>
#include <new>

namespace {
struct Handle { aclrtBinHandle binary{}; aclrtFuncHandle kernels[4][2]{}; };
struct Args {
    void *inbox, *map, *rows, *x, *sf, *weights, *metadata, *progress, *times;
    uint32_t blocks, packets, capacity, topk;
};
static_assert(sizeof(Args) == 88 && offsetof(Args, blocks) == 72);
}

extern "C" uint32_t dispatch_recv_hidden() { return DISPATCH_RECV_HIDDEN; }
extern "C" uint32_t dispatch_recv_timing_columns() { return 8; }
extern "C" int dispatch_recv_open(const char* path, void** result) {
    if (!path || !result) return -1;
    *result = nullptr;
    auto handle = new (std::nothrow) Handle;
    if (!handle) return -2;
    auto rc = aclrtBinaryLoadFromFile(path, nullptr, &handle->binary);
    const char* names[4][2] = {{"dispatch_recv_ready", "dispatch_recv_ready_trace"},
        {"dispatch_recv_contiguous", "dispatch_recv_contiguous_trace"},
        {"dispatch_recv_batch4", "dispatch_recv_batch4_trace"},
        {"dispatch_recv_batch8", "dispatch_recv_batch8_trace"}};
    for (int mode = 0; mode < 4 && rc == ACL_SUCCESS; ++mode)
        for (int trace = 0; trace < 2 && rc == ACL_SUCCESS; ++trace)
            rc = aclrtBinaryGetFunction(handle->binary, names[mode][trace], &handle->kernels[mode][trace]);
    if (rc != ACL_SUCCESS) {
        if (handle->binary) aclrtBinaryUnLoad(handle->binary);
        delete handle;
        return rc;
    }
    *result = handle;
    return 0;
}
extern "C" int dispatch_recv_launch(void* context, uint64_t stream, const Args* args, int trace, int mode) {
    if (!context || !args || !stream || !args->blocks || !args->packets || !args->capacity || !args->topk ||
        mode < 0 || mode >= 4 || trace < 0 || trace > 1)
        return -1;
    const auto handle = static_cast<Handle*>(context);
    aclrtLaunchKernelAttr attr{};
    attr.id = ACL_RT_LAUNCH_KERNEL_ATTR_TIMEOUT;
    attr.value.timeout = 25;
    aclrtLaunchKernelCfg config{};
    config.attrs = &attr;
    config.numAttrs = 1;
    return aclrtLaunchKernelWithHostArgs(handle->kernels[mode][trace], 32,
        reinterpret_cast<aclrtStream>(stream), &config, const_cast<Args*>(args), sizeof(Args), nullptr, 0);
}
extern "C" int dispatch_recv_close(void* context) {
    if (!context) return 0;
    auto handle = static_cast<Handle*>(context);
    auto rc = aclrtBinaryUnLoad(handle->binary);
    delete handle;
    return rc;
}
