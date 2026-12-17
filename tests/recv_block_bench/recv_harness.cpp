// 单卡 recv block benchmark harness
// 分配 GM 对称缓冲 -> 预填 inbox 数据与到达 flag -> 多轮启动 -> 统计 P50/P95/max
// 注意: GM 布局必须与 kernel 中的 rb::GmLayout 逐字节一致
#include <acl/acl.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <cmath>
#include <cstddef>
#include <fstream>

#define CK(x) do { aclError e = (x); if (e != ACL_SUCCESS) { \
    const char* m = aclGetRecentErrMsg(); \
    fprintf(stderr, "[ACL] %s -> %d (%s)\n", #x, (int)e, m ? m : "?"); exit(1);} } while (0)

// ---- 与 kernel rb:: 命名空间保持一致 ----
static constexpr uint32_t kBlockM   = 256;
static constexpr uint32_t kNAiv     = 64;
static constexpr uint32_t kHid      = 5120;
static constexpr uint32_t kSfP      = 40;
static constexpr uint32_t kSfB      = kSfP * 2;
static constexpr uint32_t kRowB     = kHid + kSfB;   // 5200
static constexpr uint32_t kNumCores = 32;

struct GmLayoutHost {
    uint8_t  inbox[kBlockM * kRowB];
    uint64_t inbox_ready[kNAiv];
    uint8_t  routed[kBlockM * kRowB];
    uint32_t progress;
    int64_t  result[64];
};

static std::string extract_kernel_name(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) return "";
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> d(sz);
    if (fread(d.data(), 1, sz, f) != (size_t)sz) { fclose(f); return ""; }
    fclose(f);
    if (sz < 64 || memcmp(d.data(), "\x7f" "ELF", 4) != 0) return "";
    uint64_t shoff; uint16_t shent, shnum, shstrndx;
    memcpy(&shoff, d.data() + 0x28, 8);
    memcpy(&shent, d.data() + 0x3A, 2);
    memcpy(&shnum, d.data() + 0x3C, 2);
    memcpy(&shstrndx, d.data() + 0x3E, 2);
    auto sec = [&](int i, int field) -> uint64_t {
        size_t off = shoff + i * shent;
        uint32_t sh_name; uint64_t s_off, s_size;
        memcpy(&sh_name, d.data() + off, 4);
        memcpy(&s_off, d.data() + off + 24, 8);
        memcpy(&s_size, d.data() + off + 32, 8);
        return field == 0 ? sh_name : (field == 1 ? s_off : s_size);
    };
    uint64_t st_off = sec(shstrndx, 1), st_size = sec(shstrndx, 2);
    const std::string prefix = ".ascend.meta.";
    std::vector<std::string> names;
    for (int i = 0; i < shnum; ++i) {
        uint64_t n = sec(i, 0);
        if (n >= st_size) continue;
        std::string nm((const char*)d.data() + st_off + n);
        if (nm.rfind(prefix, 0) != 0) continue;
        std::string k = nm.substr(prefix.size());
        for (const char* suf : {"_mix_aic", "_mix_aiv"}) {
            size_t sl = strlen(suf);
            if (k.size() >= sl && k.compare(k.size() - sl, sl, suf) == 0) { k.resize(k.size() - sl); break; }
        }
        names.push_back(k);
    }
    std::sort(names.begin(), names.end());
    names.erase(std::unique(names.begin(), names.end()), names.end());
    return names.size() == 1 ? names.front() : "";
}

static double pct(std::vector<double> v, double p) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    double idx = p * (v.size() - 1);
    size_t lo = (size_t)idx, hi = std::min(lo + 1, v.size() - 1);
    return v[lo] + (v[hi] - v[lo]) * (idx - lo);
}

int main(int argc, char** argv) {
    const char* bin   = argc > 1 ? argv[1] : "kernel.o";
    int dev           = argc > 2 ? atoi(argv[2]) : 7;
    int reps          = argc > 3 ? atoi(argv[3]) : 300;
    const char* csv   = argc > 5 ? argv[5] : "recv-block-samples.csv";
    if (dev < 0 || dev > 7 || reps <= 0) { fprintf(stderr, "invalid device/repetitions\n"); return 1; }
    std::string kname = argc > 4 ? argv[4] : extract_kernel_name(bin);
    if (kname.empty()) { fprintf(stderr, "cannot resolve kernel name\n"); return 1; }
    printf("KERNEL=%s dev=%d reps=%d gm=%zu\n", kname.c_str(), dev, reps, sizeof(GmLayoutHost));

    CK(aclInit(nullptr));
    CK(aclrtSetDevice(dev));
    aclrtStream stream = nullptr;
    CK(aclrtCreateStream(&stream));

    void* d = nullptr;
    CK(aclrtMalloc(&d, sizeof(GmLayoutHost), ACL_MEM_MALLOC_HUGE_FIRST));

    // 填写可辨识数据，便于校验搬运真实发生
    GmLayoutHost* h = (GmLayoutHost*)calloc(1, sizeof(GmLayoutHost));
    for (uint32_t i = 0; i < kBlockM * kRowB; ++i) h->inbox[i] = (uint8_t)((i * 131 + 7) & 0xFF);
    for (uint32_t i = 0; i < kNAiv; ++i) h->inbox_ready[i] = 7ULL;
    CK(aclrtMemcpy(d, sizeof(GmLayoutHost), h, sizeof(GmLayoutHost), ACL_MEMCPY_HOST_TO_DEVICE));

    aclrtBinHandle bh = nullptr;
    CK(aclrtBinaryLoadFromFile(bin, nullptr, &bh));
    aclrtFuncHandle fh = nullptr;
    CK(aclrtBinaryGetFunction(bh, kname.c_str(), &fh));

    struct { void* p; } args = { d };
    auto launch = [&]() {
        CK(aclrtLaunchKernelWithHostArgs(fh, kNumCores, stream, nullptr, &args, sizeof(args), nullptr, 0));
    };
    auto cleanup = [&]() {
        CK(aclrtBinaryUnLoad(bh));
        CK(aclrtFree(d));
        CK(aclrtDestroyStream(stream));
        CK(aclFinalize());
        free(h);
    };

    for (int i = 0; i < 10; ++i) launch();
    CK(aclrtSynchronizeStream(stream));

    // 校验: routed 应与 inbox 前 256 行一致（验证搬运真实发生）
    uint32_t zero = 0;
    CK(aclrtMemcpy((uint8_t*)d + offsetof(GmLayoutHost, progress), 4, &zero, 4, ACL_MEMCPY_HOST_TO_DEVICE));
    memset(h->routed, 0xAA, sizeof(h->routed));
    CK(aclrtMemcpy((uint8_t*)d + offsetof(GmLayoutHost, routed), sizeof(h->routed),
                   h->routed, sizeof(h->routed), ACL_MEMCPY_HOST_TO_DEVICE));
    launch();
    CK(aclrtSynchronizeStream(stream));
    CK(aclrtMemcpy(h, sizeof(GmLayoutHost), d, sizeof(GmLayoutHost), ACL_MEMCPY_DEVICE_TO_HOST));
    {
        size_t mism = 0;
        for (size_t i = 0; i < (size_t)kBlockM * kRowB; ++i)
            if (h->routed[i] != (uint8_t)((i * 131 + 7) & 0xFF)) ++mism;
        printf("VERIFY routed-vs-inbox mismatch = %zu / %u\n", mism, kBlockM * kRowB);
        printf("VERIFY progress=%u ok=%lld ready=%lld\n", h->progress,
               (long long)h->result[4], (long long)h->result[5]);
        if (mism != 0 || h->result[4] != 8 || h->result[5] != 1 || h->progress != kBlockM) {
            fprintf(stderr, "VERIFY_FAILED; timings rejected\n"); cleanup(); return 2;
        }
        printf("OK: 搬运真实发生, 计时可信\n");
    }

    std::ofstream samples(csv);
    if (!samples) { fprintf(stderr, "cannot write samples\n"); cleanup(); return 1; }
    samples << "sample,total_cycles,init_cycles,check_cycles,move_cycles,publish_cycles,rows,ready,progress\n";
    std::vector<double> total, init, check, move;
    for (int r = 0; r < reps; ++r) {
        uint32_t zero = 0;
        int64_t cleared[64] = {};
        CK(aclrtMemcpy((uint8_t*)d + offsetof(GmLayoutHost, result), sizeof(cleared), cleared, sizeof(cleared), ACL_MEMCPY_HOST_TO_DEVICE));
        CK(aclrtMemcpy((uint8_t*)d + offsetof(GmLayoutHost, progress), 4, &zero, 4, ACL_MEMCPY_HOST_TO_DEVICE));
        CK(aclrtMemcpy((uint8_t*)d + offsetof(GmLayoutHost, inbox_ready), kNAiv * 8,
                       h->inbox_ready, kNAiv * 8, ACL_MEMCPY_HOST_TO_DEVICE));
        launch();
        CK(aclrtSynchronizeStream(stream));
        int64_t res[32];
        CK(aclrtMemcpy(res, sizeof(res), (uint8_t*)d + offsetof(GmLayoutHost, result),
                       sizeof(res), ACL_MEMCPY_DEVICE_TO_HOST));
        uint32_t progress = 0;
        CK(aclrtMemcpy(&progress, sizeof(progress), (uint8_t*)d + offsetof(GmLayoutHost, progress), sizeof(progress), ACL_MEMCPY_DEVICE_TO_HOST));
        if (res[0] <= 0 || res[1] < 0 || res[2] < 0 || res[3] < 0 ||
                res[0] < res[1] + res[2] + res[3] || res[4] != 8 || res[5] != 1 || progress != kBlockM) {
            fprintf(stderr, "SAMPLE_FAILED sample=%d; timings rejected\n", r); cleanup(); return 2;
        }
        samples << r << ',' << res[0] << ',' << res[1] << ',' << res[2] << ',' << res[3] << ','
                << res[0] - res[1] - res[2] - res[3] << ',' << res[4] << ',' << res[5] << ',' << progress << '\n';
        total.push_back(res[0] / 1000.0);
        init .push_back(res[1] / 1000.0);
        check.push_back(res[2] / 1000.0);
        move .push_back(res[3] / 1000.0);
    }

    auto report = [](const char* name, std::vector<double>& v) {
        double sum = 0; for (double x : v) sum += x;
        const double mean = sum / v.size();
        double variance = 0; for (double x : v) variance += (x - mean) * (x - mean);
        const double sd = v.size() > 1 ? std::sqrt(variance / (v.size() - 1)) : 0;
        printf("%-6s mean=%7.3f  p50=%7.3f  p95=%7.3f  p99=%7.3f  max=%7.3f  min=%7.3f  (us)\n",
               name, sum / v.size(), pct(v, 0.50), pct(v, 0.95), pct(v, 0.99),
               *std::max_element(v.begin(), v.end()), *std::min_element(v.begin(), v.end()));
        printf("%-6s std=%7.3f CV=%7.5f (sample ddof=1)\n", name, sd, mean ? sd / mean : 0);
    };
    printf("---- recv block breakdown ----\n");
    report("init",  init);
    report("check", check);
    report("move",  move);
    report("TOTAL", total);

    // A new pattern rejects stale output or periodic row aliases after all timing samples.
    auto expected = [](uint64_t i) -> uint8_t {
        uint64_t value = i * 0x9e3779b97f4a7c15ULL + 0x517cc1b727220a95ULL;
        value ^= value >> 17;
        return static_cast<uint8_t>(value ^ (value >> 32));
    };
    for (uint32_t i = 0; i < kBlockM * kRowB; ++i) h->inbox[i] = expected(i);
    memset(h->routed, 0xAA, sizeof(h->routed));
    memset(h->result, 0, sizeof(h->result));
    h->progress = 0;
    CK(aclrtMemcpy(d, sizeof(GmLayoutHost), h, sizeof(GmLayoutHost), ACL_MEMCPY_HOST_TO_DEVICE));
    launch();
    CK(aclrtSynchronizeStream(stream));
    CK(aclrtMemcpy(h, sizeof(GmLayoutHost), d, sizeof(GmLayoutHost), ACL_MEMCPY_DEVICE_TO_HOST));
    size_t mismatches = 0;
    for (uint32_t i = 0; i < kBlockM * kRowB; ++i)
        if (h->routed[i] != expected(i) || h->inbox[i] != expected(i)) ++mismatches;
    printf("POST_VERIFY mismatch=%zu ready=%lld ok=%lld progress=%u\n", mismatches,
        (long long)h->result[5], (long long)h->result[4], h->progress);
    const bool valid = mismatches == 0 && h->result[5] == 1 && h->result[4] == 8 && h->progress == kBlockM;
    samples.close();
    if (!samples) { fprintf(stderr, "samples write failed\n"); cleanup(); return 1; }
    cleanup();
    if (!valid) { fprintf(stderr, "POST_VERIFY_FAILED; timings rejected\n"); return 2; }
    return 0;
}
