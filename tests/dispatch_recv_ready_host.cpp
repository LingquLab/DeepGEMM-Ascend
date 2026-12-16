// Direct ACL launcher; no HCCL, URMA or Torch host extension dependency.
#include <acl/acl.h>
#include <cstddef>
#include <cstdint>
#include <new>

namespace {
struct Handle { aclrtBinHandle binary{}; aclrtFuncHandle plain{}, trace{}; };
struct Args {
    void *inbox, *map, *rows, *x, *sf, *weights, *metadata, *progress, *times;
    uint32_t blocks, packets, capacity, topk;
};
static_assert(sizeof(Args) == 88 && offsetof(Args, blocks) == 72);
}

extern "C" uint32_t dispatch_recv_hidden() { return DISPATCH_RECV_HIDDEN; }
extern "C" uint32_t dispatch_recv_timing_columns() { return 5; }
extern "C" int dispatch_recv_open(const char* path, void** result) {
    if (!path || !result) return -1;
    *result = nullptr;
    auto handle = new (std::nothrow) Handle;
    if (!handle) return -2;
    auto rc = aclrtBinaryLoadFromFile(path, nullptr, &handle->binary);
    if (rc == ACL_SUCCESS) rc = aclrtBinaryGetFunction(handle->binary, "dispatch_recv_ready", &handle->plain);
    if (rc == ACL_SUCCESS) rc = aclrtBinaryGetFunction(handle->binary, "dispatch_recv_ready_trace", &handle->trace);
    if (rc != ACL_SUCCESS) {
        if (handle->binary) aclrtBinaryUnLoad(handle->binary);
        delete handle;
        return rc;
    }
    *result = handle;
    return 0;
}
extern "C" int dispatch_recv_launch(void* context, uint64_t stream, const Args* args, int trace) {
    if (!context || !args || !stream || !args->blocks || !args->packets || !args->capacity || !args->topk)
        return -1;
    const auto handle = static_cast<Handle*>(context);
    aclrtLaunchKernelAttr attr{};
    attr.id = ACL_RT_LAUNCH_KERNEL_ATTR_TIMEOUT;
    attr.value.timeout = 25;
    aclrtLaunchKernelCfg config{};
    config.attrs = &attr;
    config.numAttrs = 1;
    return aclrtLaunchKernelWithHostArgs(trace ? handle->trace : handle->plain, 32,
        reinterpret_cast<aclrtStream>(stream), &config, const_cast<Args*>(args), sizeof(Args), nullptr, 0);
}
extern "C" int dispatch_recv_close(void* context) {
    if (!context) return 0;
    auto handle = static_cast<Handle*>(context);
    auto rc = aclrtBinaryUnLoad(handle->binary);
    delete handle;
    return rc;
}
