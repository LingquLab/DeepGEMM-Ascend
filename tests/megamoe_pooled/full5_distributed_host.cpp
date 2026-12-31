// Copyright (c) 2026, DeepGEMM Ascend contributors.
// Native multi-rank (EP8 / EP16 / EP24 / EP32 / EP64 / ... / EP256) Ascend A5
// Host runner for the FULL 5-POOL MegaMoE v2 kernel:
//   ① Dispatch + ② Weights + ③ GMM + ④ SwiGLU + ⑤ Combine (96 cores, zero mock).
//
// Routes all 32 shared network QPs over the six-port path, with strictly disjoint
// physical SQ/CQ queues for Pool D (QP 0..N_D) and Pool C (QP N_D+1..N_D+1+senders).
// Same-node peers use MTE (or optional FullMesh URMA); cross-node peers use
// TileXR UDMA/URMA. Supports hardware clock alignment, optional 256 MiB Cold-L2
// flush, and deterministic end-to-end X -> Y mathematical verification across
// all ranks without Torch or MPI.

#include "combine_clock.hpp"
#include "combine_distributed.hpp"
#include "full5_profile_report.hpp"
#include "full5_qp_plan.hpp"
#include "swiglu_ref.hpp"

#include <deep_gemm/comm/tilexr_channel.hpp>
#include <deep_gemm/megamoe_pooled/combine/channels.hpp>
#include <deep_gemm/megamoe_pooled/combine/config.hpp>
#include <deep_gemm/megamoe_pooled/common.hpp>
#include <deep_gemm/megamoe_pooled/dispatch/config.hpp>
#include <deep_gemm/megamoe_pooled/gmm/gmm_scheduler.hpp>
#include <deep_gemm/megamoe_pooled/weights/config.hpp>

#include <acl/acl.h>
#include <tilexr/comm/api.h>
#include <tilexr/comm/types.h>
#include <tilexr/comm/udma/types.h>

#include <arpa/inet.h>
#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace p = deep_gemm::megamoe_pooled;
namespace d = p::dispatch;
namespace c = p::combine;
namespace w = p::weights;
namespace pc = pooled_combine_clock;
namespace t = pooled_combine_test;
using namespace deep_gemm::megamoe_pooled::test_ref;

namespace {

using pooled_full5::kSharedQps;
constexpr uint64_t kPayloadOffset = TileXR::TILEXR_FLAG_BUFF_BYTES;  // 4 MiB
constexpr uint64_t kColdL2FlushBytes = 256ull * 1024ull * 1024ull;

void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error(msg);
}

void acl_check(aclError st, const char* op) {
    if (st != ACL_SUCCESS) {
        const char* recent = aclGetRecentErrMsg();
        std::string msg = std::string(op) + ": ACL status " + std::to_string(static_cast<int>(st));
        if (recent && recent[0] != '\0') {
            msg += " (";
            msg.append(recent, std::min<size_t>(std::strlen(recent), 512u));
            msg += ")";
        }
        throw std::runtime_error(msg);
    }
}

void tilexr_check(int st, const char* op) {
    require(st == TileXR::TILEXR_SUCCESS, std::string(op) + ": TileXR status " + std::to_string(st));
}

template <class T>
T read_device(uint64_t address) {
    T val{};
    acl_check(aclrtMemcpy(&val, sizeof(val), reinterpret_cast<void*>(static_cast<uintptr_t>(address)),
                          sizeof(val), ACL_MEMCPY_DEVICE_TO_HOST),
              "read_device");
    return val;
}

uint32_t parse_u32(const std::string& text) {
    uint32_t val = 0u;
    const auto res = std::from_chars(text.data(), text.data() + text.size(), val);
    require(res.ec == std::errc{} && res.ptr == text.data() + text.size(), "invalid uint32: " + text);
    return val;
}

uint64_t align128(uint64_t v) {
    return (v + p::kRegionAlignBytes - 1u) & ~(p::kRegionAlignBytes - 1u);
}

struct Buffer {
    void* data = nullptr;
    uint64_t bytes = 0u;

    void allocate(uint64_t size) {
        close();
        bytes = size;
        if (size > 0u) {
            acl_check(aclrtMalloc(&data, static_cast<size_t>(size), ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc");
        }
    }
    uint64_t address() const { return reinterpret_cast<uintptr_t>(data); }
    void upload(const void* src, uint64_t n) const {
        if (n > 0u) {
            acl_check(aclrtMemcpy(data, static_cast<size_t>(bytes), src, static_cast<size_t>(n),
                                  ACL_MEMCPY_HOST_TO_DEVICE),
                      "Buffer::upload");
        }
    }
    void download(void* dst, uint64_t n) const {
        if (n > 0u) {
            acl_check(aclrtMemcpy(dst, static_cast<size_t>(n), data, static_cast<size_t>(n),
                                  ACL_MEMCPY_DEVICE_TO_HOST),
                      "Buffer::download");
        }
    }
    void zero() const {
        if (bytes > 0u) {
            acl_check(aclrtMemset(data, static_cast<size_t>(bytes), 0, static_cast<size_t>(bytes)), "Buffer::zero");
        }
    }
    void close() {
        if (data != nullptr) {
            acl_check(aclrtFree(data), "aclrtFree");
            data = nullptr;
            bytes = 0u;
        }
    }
    ~Buffer() {
        if (data != nullptr) {
            (void)aclrtFree(data);
            data = nullptr;
        }
    }
};

struct Full5Options {
    std::string binary;
    std::string master_addr = "127.0.0.1";
    std::string profile_dir;
    std::string route = "balanced";            // balanced | empty-last
    std::string intra_node = "auto";           // auto | mte | urma
    std::string combine_intra = "";            // "" (auto: clos if force_urma else mte) | mte | clos | mesh
    std::string qp_ports = "auto";             // auto | mixed (6+2) | six (all 32 six-port)
    std::string batch_metadata = "auto";       // auto | 0 | 1
    std::string shared_emit = "swiglu";        // swiglu | dispatch
    std::string send_order = "flat";           // flat | out_fm_first | in_first (split32; flat avoids Ring3 2-phase stall)
    std::string clock_align_mode = "each";     // each | once

    uint32_t split32 = 0u;                     // 1: fuse 32-core Dispatch (16TX+16RX) + Combine (16Send+16Reduce) on AIV 32..63
    uint32_t rank_cq = 0u;                     // split32 Phase0->Phase1 rank_cq barrier (0=per_qp, 1=rank_cq)
    uint32_t shared_fixpipe_atomic = 1u;       // 1: Step C1 SharedGMM2 Fixpipe direct BF16 atomic-add to output_y (when F==1 BF16 !RMS)
    uint32_t early_w_reduce = 1u;              // 1: Step B1 wake borrowed Pool W helpers at routed_tail_ready (~30 us before g_end)
    uint32_t send_early_reduce = 1u;           // 1: Step B2 let S1..S15 enter Reduce before tail URMA CQE drain (per-token poll)
    uint32_t gmm_tail_flush = 1u;              // 1: Opt 1 immediately flush PIPE_FIX on Routed GMM2 -> SharedGMM2 handoff
    uint32_t combine_prebuild = 1u;            // 1: Combine full-epoch d_end 76 KiB UB WQE prebuild + gd_only fast scan
    uint32_t combine_ro_noso = 1u;             // 1: Combine sentinel RO (0x01) + 0-SO / 0-CQE + tail 0x2D fencing NOP CQE
    uint32_t combine_reduce_safe = 1u;         // 1: Combine Reduce safe fallback to 4B probe + finer tail chunking (bit 29)
    uint32_t combine_fast_send = 1u;           // 1: Combine Send g_done_bitmap tight wait + single-block scalar WQE patch (bit 30)
    uint32_t combine_fast_finish = 1u;         // 1: Combine S0 SIMT block_free + lean finish + final-block Routed GMM2 flush (bit 31)
    uint32_t combine_ready_ring = 1u;          // 1: Batch 2/3 (O6b) unidirectional 1-word 64-bit c_ready_ring (flags_ext bit 0)

    uint32_t nnodes = 1u;
    uint32_t node_rank = 0u;
    uint32_t local_ranks = 8u;
    uint32_t local_rank = 0u;
    int32_t device_id = -1;                    // -1 -> local_rank
    uint32_t master_port = 29700u;
    uint32_t domain = 0u;

    uint32_t tokens = 256u;
    uint32_t tmax = 0u;                        // 0 -> max(tokens, 64)
    uint32_t local_experts = 6u;               // L (E = world * L)
    uint32_t topk = 6u;                        // P
    uint32_t shared = 1u;                      // F (0, 1, 2)
    uint32_t hidden = 5120u;                   // H
    uint32_t intermediate = 2304u;             // I
    uint32_t block_slots = 0u;                 // B (0 -> auto)

    uint32_t ng = 32u;
    uint32_t nw = 16u;
    uint32_t nd = 16u;
    uint32_t ns = 16u;
    uint32_t nc = 16u;

    uint32_t verify = 1u;                      // 0=off, 1=2-epoch verify before bench
    uint32_t warmup = 2u;
    uint32_t iterations = 5u;                  // timed rounds = iterations - warmup
    uint32_t clock_align = 1u;
    uint32_t clock_align_lead_us = 200000u;
    uint32_t cold_l2 = 0u;
    uint32_t profile = 0u;
    uint32_t gmm_opt = 3187397091u;   // default: T6 + bit22(GU drop) + bit24(W SIMT) + bit26(W drop) + bit27(1-word 64b SPSC d=3, PR#32 Wave-0 SharedGMM1 ON with bit9=0,bit10=0) + bit28(SwiGLU-HalfA) + bit29(AutoL2 Z=NAC+StealNAK) + bit31(WPool Ring3)
    uint32_t w_rotate = 8u;           // default: 8=half-domain 8-AIV baton-relay (0=off, 4=4-AIV, 8=8-AIV)
    uint32_t w_rotate_gran = 2u;      // N512 columns per handoff [1..15]
    uint32_t w_rotate_fast_e0 = 0u;   // 1=all W AIVs expand task 0 (W1[0]) before rotating
    uint32_t w_rotate_strict = 0u;    // 1=drain_writes + publish before baton handoff
    uint32_t w_rotate_backoff = 0u;   // 0=64, 1=256, 2=512, 3=1024 poll backoff cycles
    uint32_t wsg_unified = 0u;        // 1=enable unified 1-AIV SIMT W+S+G scheduler (kWsgPaceFlagUnifiedSched)
    uint32_t w_pace_cyc = 0u;         // Pool W K32 pacing period in cycles (1 GHz; 0=unthrottled, ~585=14 GB/s)
    uint32_t s_pace_cyc = 0u;         // Pool S GU-tile pacing period in cycles (1 GHz; 0=unthrottled)
    uint32_t w_pace_flags = 0u;       // bitmask: 1=fastE0, 16=flat_dom_w, 32=s_atomic_act, 64=spsc_d4_safedrop_earlyshut
    uint32_t act_ring_slots = 0u;     // 0=full B slots; >0=compact activation ring mod act_ring_slots
    uint32_t timeout = 300u;
    bool fp32 = false;
    bool rms = false;
    bool force_urma = false;

    uint32_t encode_w_rotate_flags() const {
        if (w_rotate == 0u) return 0u;
        uint32_t f = w::kFlagWeightsRotateEnable |
                     ((w_rotate_gran & w::kFlagWeightsRotateGranMask) << w::kFlagWeightsRotateGranShift) |
                     ((w_rotate_backoff & w::kFlagWeightsRotateBackoffMask) << w::kFlagWeightsRotateBackoffShift);
        if (w_rotate == 8u) f |= w::kFlagWeightsRotateActive8;
        if (w_rotate_fast_e0 != 0u) f |= w::kFlagWeightsRotateFastE0;
        if (w_rotate_strict != 0u) f |= w::kFlagWeightsRotateStrictHandoff;
        return f;
    }

    bool fused_dc32() const { return split32 != 0u || (nd == p::kFusedDispatchCombinePoolSize && nc == 0u); }
    std::string effective_combine_intra() const {
        if (!combine_intra.empty()) return combine_intra;
        if (force_urma) return "clos";
        return fused_dc32() ? "mesh" : "mte";
    }
    uint32_t world() const { return nnodes * local_ranks; }
    uint32_t rank() const { return node_rank * local_ranks + local_rank; }
    uint32_t effective_device_id() const { return device_id >= 0 ? static_cast<uint32_t>(device_id) : local_rank; }
    uint32_t effective_tmax() const { return tmax > 0u ? tmax : std::max<uint32_t>(tokens, 64u); }
    uint32_t effective_tokens_for(uint32_t r) const {
        if (route == "empty-last" && world() > 1u && r + 1u == world()) return 0u;
        return tokens;
    }
    uint32_t effective_block_slots() const {
        if (block_slots > 0u) return block_slots;
        const uint32_t Tm = effective_tmax();
        // Balanced load per local expert = (world * Tm * P) / (world * L) = Tm * P / L.
        // Add generous headroom for partial tails + shared blocks so default B never ring-stalls.
        const uint32_t routed_per_e = d::ceil_div_u32(Tm * topk, local_experts) + 16u;
        const uint32_t routed_blocks = local_experts * d::ceil_div_u32(routed_per_e, p::kBlockM);
        const uint32_t shared_blocks = (shared > 0u) ? d::ceil_div_u32(Tm, p::kBlockM) : 0u;
        return std::max<uint32_t>(16u, routed_blocks + shared_blocks + local_experts + 8u);
    }
    bool align_before(uint32_t bench_iter) const {
        return clock_align != 0u && world() > 1u && bench_iter >= warmup &&
               (clock_align_mode == "each" || bench_iter == warmup);
    }

    void validate() const {
        require(!binary.empty(), "missing --binary");
        require(nnodes >= 1u && nnodes <= 32u, "--nnodes must be in [1, 32]");
        require(local_ranks >= 1u && local_ranks <= 8u, "--local-ranks must be in [1, 8]");
        require(world() <= p::kMaxRanks, "nnodes * local_ranks exceeds kMaxRanks (256)");
        require(node_rank < nnodes && local_rank < local_ranks, "invalid node_rank/local_rank");
        require(master_port >= 1u && master_port <= 65535u && domain <= 65535u - master_port,
                "master-port + domain must fit in [1, 65535]");
        require(route == "balanced" || route == "empty-last", "--route must be balanced or empty-last");
        require(intra_node == "auto" || intra_node == "mte" || intra_node == "urma",
                "--intra-node must be auto, mte, or urma");
        require(combine_intra.empty() || combine_intra == "mte" ||
                combine_intra == "clos" || combine_intra == "mesh",
                "--combine-intra must be mte, clos, or mesh");
        require(combine_intra != "mesh" || fused_dc32(),
                "--combine-intra mesh requires --split32 1");
        require(qp_ports == "auto" || qp_ports == "mixed" || qp_ports == "six",
                "--qp-ports must be auto, mixed or six");
        require(batch_metadata == "auto" || batch_metadata == "0" || batch_metadata == "1",
                "--batch-metadata must be auto, 0, or 1");
        require(shared_emit == "swiglu" || shared_emit == "dispatch",
                "--shared-emit must be swiglu or dispatch");
        require(send_order == "flat" || send_order == "out_fm_first" || send_order == "in_first",
                "--send-order must be flat, out_fm_first, or in_first");
        require(split32 <= 1u && rank_cq <= 1u, "--split32 and --rank-cq must be 0 or 1");
        require(clock_align_mode == "each" || clock_align_mode == "once",
                "--clock-align-mode must be each or once");
        require(local_experts >= 1u && local_experts <= p::kMaxLocalExperts, "invalid --local-experts");
        require(topk >= 1u && topk <= p::kMaxTopk && topk <= world() * local_experts,
                "invalid --topk (must be <= world * local_experts)");
        require(shared <= p::kMaxSharedExperts, "--shared must be 0, 1, or 2");
        require(hidden > 0u && hidden % p::kBlockN == 0u, "--hidden must be a positive multiple of 512");
        require(intermediate > 0u && intermediate % (p::kBlockN / 2u) == 0u,
                "--intermediate must be a positive multiple of 256");
        require(effective_tmax() >= tokens && effective_tmax() > 0u, "--tmax must be >= --tokens and > 0");
        require(ng >= 1u && ng <= p::kMaxAICores, "--ng must be in [1, 32]");
        if (fused_dc32()) {
            require(local_ranks == 8u, "Split32 requires 8 ranks per node");
            require(d::is_split32_supported_ranks(world()), "--split32 fused D+C requires 1..8 complete 8-rank nodes");
            require(nd == p::kFusedDispatchCombinePoolSize && nc == 0u,
                    "--split32 fused D+C requires nd=32 and nc=0 (Combine runs on last 32 AIVs after Dispatch)");
            require(nw >= 1u && ns >= 1u && nw + ns <= 32u && nw + nd + ns <= p::kMaxAIVCores,
                    "--split32 fused D+C requires nw >= 1, ns >= 1, nw + ns <= 32");
            require(local_experts <= d::kFastWqeMaxLocalExperts,
                    "--split32 requires local_experts <= kFastWqeMaxLocalExperts");
            require(shared == 0u || shared_emit == "swiglu",
                    "--split32 with --shared > 0 requires --shared-emit swiglu");
        } else {
            require(nw >= 1u && nd >= 1u && ns >= 1u && nc >= 1u, "all AIV pool sizes must be >= 1");
            require(nw + nd + ns + nc <= p::kMaxAIVCores, "nw + nd + ns + nc must be <= 64");
            const uint32_t c_send = c::groups(nc).send;
            require(c_send >= 1u && c::groups(nc).reduce >= 1u, "invalid --nc");
            // Disjoint QPs in one 32-QP TileXR domain: D data [0..nd-1], D abort [nd], C send [nd+1..nd+c_send], C abort [nd+1+c_send]
            require(nd + 1u + c_send + 1u <= kSharedQps,
                    "nd + c_send + 2 exceeds 32 shared TileXR QPs (e.g. default 16 + 8 + 2 = 26 <= 32)");
        }
        require(iterations >= 1u && warmup < iterations, "require 0 <= warmup < iterations");
        require(verify <= 1u && clock_align <= 1u && cold_l2 <= 1u && profile <= 1u &&
                combine_ready_ring <= 1u,
                "boolean flags must be 0 or 1");
        require(w_rotate == 0u || w_rotate == 4u || w_rotate == 8u,
                "--w-rotate must be 0, 4, or 8");
        require(w_rotate_gran >= 1u && w_rotate_gran <= 15u,
                "--w-rotate-gran must be in [1, 15]");
        require(w_rotate_fast_e0 <= 1u && w_rotate_strict <= 1u,
                "--w-rotate-fast-e0 and --w-rotate-strict must be 0 or 1");
        require(w_rotate_backoff <= 3u,
                "--w-rotate-backoff must be in [0, 3]");
        require(wsg_unified <= 1u,
                "--wsg-unified must be 0 or 1");
        if (wsg_unified || (w_pace_flags & (p::kWsgPaceFlagGmm2Fifo | p::kWsgPaceFlagUnifiedSched))) {
            // A retained block can pin the next slot needed by Dispatch
            // before DEnd. For the launcher's balanced routes, each source
            // sends at most ceil(T * topk / E) rows to any one expert.
            const uint64_t experts = world() * local_experts;
            const uint64_t rows = world() * ((uint64_t{tokens} * topk + experts - 1u) / experts);
            const uint64_t needed = local_experts * ((rows + p::kBlockM - 1u) / p::kBlockM) +
                (shared ? d::ceil_div_u32(tokens, p::kBlockM) : 0u);
            require(effective_block_slots() >= needed && !act_ring_slots,
                    "GMM2 FIFO requires full activation storage and enough block slots to avoid reuse before DEnd");
        }
        require(!(act_ring_slots > 0u && p::wpool_ring_slots(gmm_opt & ~3u) != 0u),
                "--act-ring-slots cannot be combined with WPool Ring2/3 under interleaved distributed Dispatch");
        require(clock_align_lead_us >= 1000u && clock_align_lead_us <= 9000000u,
                "--clock-align-lead-us must be in [1000, 9000000]");
        require(timeout >= 1u && timeout <= UINT32_MAX / 1000u, "invalid --timeout");
    }
};

Full5Options parse_args(int argc, char** argv) {
    Full5Options o;
    bool nd_set = false, nc_set = false;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        if (k == "--fp32") { o.fp32 = true; continue; }
        if (k == "--rms") { o.rms = true; continue; }
        if (k == "--force-urma") { o.force_urma = true; continue; }
        require(i + 1 < argc, "missing value for " + k);
        const std::string v = argv[++i];
        if (k == "--binary") o.binary = v;
        else if (k == "--master-addr") o.master_addr = v;
        else if (k == "--profile-dir") o.profile_dir = v;
        else if (k == "--route") o.route = v;
        else if (k == "--intra-node") o.intra_node = v;
        else if (k == "--combine-intra") o.combine_intra = v;
        else if (k == "--qp-ports") o.qp_ports = v;
        else if (k == "--batch-metadata") o.batch_metadata = v;
        else if (k == "--shared-emit") o.shared_emit = v;
        else if (k == "--send-order") o.send_order = v;
        else if (k == "--split32") o.split32 = parse_u32(v);
        else if (k == "--rank-cq") o.rank_cq = parse_u32(v);
        else if (k == "--shared-fixpipe-atomic") o.shared_fixpipe_atomic = parse_u32(v);
        else if (k == "--early-w-reduce") o.early_w_reduce = parse_u32(v);
        else if (k == "--send-early-reduce") o.send_early_reduce = parse_u32(v);
        else if (k == "--gmm-tail-flush") o.gmm_tail_flush = parse_u32(v);
        else if (k == "--combine-prebuild") o.combine_prebuild = parse_u32(v);
        else if (k == "--combine-ro-noso") o.combine_ro_noso = parse_u32(v);
        else if (k == "--combine-reduce-safe") o.combine_reduce_safe = parse_u32(v);
        else if (k == "--combine-fast-send") o.combine_fast_send = parse_u32(v);
        else if (k == "--combine-fast-finish") o.combine_fast_finish = parse_u32(v);
        else if (k == "--combine-ready-ring") o.combine_ready_ring = parse_u32(v);
        else if (k == "--clock-align-mode") o.clock_align_mode = v;
        else if (k == "--nnodes") o.nnodes = parse_u32(v);
        else if (k == "--node-rank") o.node_rank = parse_u32(v);
        else if (k == "--local-ranks") o.local_ranks = parse_u32(v);
        else if (k == "--local-rank") o.local_rank = parse_u32(v);
        else if (k == "--device-id") o.device_id = static_cast<int32_t>(parse_u32(v));
        else if (k == "--master-port") o.master_port = parse_u32(v);
        else if (k == "--domain") o.domain = parse_u32(v);
        else if (k == "--tokens") o.tokens = parse_u32(v);
        else if (k == "--tmax") o.tmax = parse_u32(v);
        else if (k == "--local-experts") o.local_experts = parse_u32(v);
        else if (k == "--topk") o.topk = parse_u32(v);
        else if (k == "--shared") o.shared = parse_u32(v);
        else if (k == "--hidden") o.hidden = parse_u32(v);
        else if (k == "--intermediate") o.intermediate = parse_u32(v);
        else if (k == "--block-slots") o.block_slots = parse_u32(v);
        else if (k == "--ng") o.ng = parse_u32(v);
        else if (k == "--nw") o.nw = parse_u32(v);
        else if (k == "--nd") { o.nd = parse_u32(v); nd_set = true; }
        else if (k == "--ns") o.ns = parse_u32(v);
        else if (k == "--nc") { o.nc = parse_u32(v); nc_set = true; }
        else if (k == "--verify") o.verify = parse_u32(v);
        else if (k == "--warmup") o.warmup = parse_u32(v);
        else if (k == "--iterations") o.iterations = parse_u32(v);
        else if (k == "--clock-align") o.clock_align = parse_u32(v);
        else if (k == "--clock-align-lead-us") o.clock_align_lead_us = parse_u32(v);
        else if (k == "--cold-l2") o.cold_l2 = parse_u32(v);
        else if (k == "--profile") o.profile = parse_u32(v);
        else if (k == "--gmm-opt") o.gmm_opt = parse_u32(v);
        else if (k == "--w-rotate") o.w_rotate = parse_u32(v);
        else if (k == "--w-rotate-gran") o.w_rotate_gran = parse_u32(v);
        else if (k == "--w-rotate-fast-e0") o.w_rotate_fast_e0 = parse_u32(v);
        else if (k == "--w-rotate-strict") o.w_rotate_strict = parse_u32(v);
        else if (k == "--w-rotate-backoff") o.w_rotate_backoff = parse_u32(v);
        else if (k == "--wsg-unified") o.wsg_unified = parse_u32(v);
        else if (k == "--w-pace-cyc") o.w_pace_cyc = parse_u32(v);
        else if (k == "--s-pace-cyc") o.s_pace_cyc = parse_u32(v);
        else if (k == "--w-pace-flags") o.w_pace_flags = parse_u32(v);
        else if (k == "--act-ring-slots") o.act_ring_slots = parse_u32(v);
        else if (k == "--timeout") o.timeout = parse_u32(v);
        else throw std::runtime_error("unknown option: " + k);
    }
    if (o.split32 != 0u) {
        if (!nd_set) o.nd = p::kFusedDispatchCombinePoolSize;
        if (!nc_set) o.nc = 0u;
    }
    o.validate();
    return o;
}

// Flexible dual-domain 5-pool PoolMap supporting:
//   - Fused 32-core Dispatch+Combine (split32): first 32 AIVs [0..31] = W(16)+S(16),
//     last 32 AIVs [32..63] = Pool D (32 cores: 0..15 TX->Combine Send, 16..31 RX->Combine Reduce),
//     Pool C = 0 dedicated AIVs.
//   - Legacy 32G+16W+16D+16S+16C and arbitrary nw+nd+ns+nc <= 64 splits.
p::PoolMap make_full5_pool_map(uint32_t ng, uint32_t nw, uint32_t nd, uint32_t ns, uint32_t nc,
                               bool fused_dc32 = false, bool balanced_dc32 = false) {
    p::PoolMap pm{};
    for (uint32_t i = 0u; i < p::kMaxAICores; ++i) { pm.aic_pool[i] = p::kNone; pm.aic_local_id[i] = p::kNone; }
    for (uint32_t i = 0u; i < p::kMaxAIVCores; ++i) { pm.aiv_pool[i] = p::kNone; pm.aiv_local_id[i] = p::kNone; }

    pm.pool_size[static_cast<uint32_t>(p::PoolId::kG)] = ng;
    for (uint32_t i = 0u; i < ng; ++i) {
        pm.aic_pool[i] = static_cast<uint32_t>(p::PoolId::kG);
        pm.aic_local_id[i] = i;
    }

    if (fused_dc32) {
        if (balanced_dc32) {
            // Dual-half balanced 64-AIV placement (Ascend A5 64 MiB Half 0 [AIV 0..31] + 64 MiB Half 1 [AIV 32..63]):
            //   - ALL 32 even AIVs [0, 2, ..., 62] -> Dispatch & Combine (Pool D, lid 0..31):
            //       Half 0 gets 8 TX/Send (lid 0..7 on 0,4..28) + 8 RX/Reduce (lid 16..23 on 2,6..30)
            //       Half 1 gets 8 TX/Send (lid 8..15 on 32,36..60) + 8 RX/Reduce (lid 24..31 on 34,38..62)
            //   - 1st odd AIV [aiv = 1] -> AIC GmmDispatcher (Pool S, lid = ns - 1)
            //   - Remaining 31 odd AIVs [3, 5, ..., 63] -> alternating W (3,7..63: 8 in Half 0 + 8 in Half 1)
            //     and SwiGLU compute (5,9..61: 7 in Half 0 + 8 in Half 1).
            pm.pool_size[static_cast<uint32_t>(p::PoolId::kD)] = nd;
            if (nd == 32u) {
                for (uint32_t k = 0u; k < 8u; ++k) {
                    pm.aiv_pool[4u * k] = static_cast<uint32_t>(p::PoolId::kD);
                    pm.aiv_local_id[4u * k] = k;                   // TX/Send 0..7 in Half 0
                    pm.aiv_pool[32u + 4u * k] = static_cast<uint32_t>(p::PoolId::kD);
                    pm.aiv_local_id[32u + 4u * k] = 8u + k;        // TX/Send 8..15 in Half 1
                    pm.aiv_pool[4u * k + 2u] = static_cast<uint32_t>(p::PoolId::kD);
                    pm.aiv_local_id[4u * k + 2u] = 16u + k;        // RX/Reduce 16..23 in Half 0
                    pm.aiv_pool[32u + 4u * k + 2u] = static_cast<uint32_t>(p::PoolId::kD);
                    pm.aiv_local_id[32u + 4u * k + 2u] = 24u + k;  // RX/Reduce 24..31 in Half 1
                }
            } else {
                for (uint32_t i = 0u; i < nd && i < 32u; ++i) {
                    pm.aiv_pool[2u * i] = static_cast<uint32_t>(p::PoolId::kD);
                    pm.aiv_local_id[2u * i] = i;
                }
            }

            pm.pool_size[static_cast<uint32_t>(p::PoolId::kW)] = nw;
            pm.pool_size[static_cast<uint32_t>(p::PoolId::kS)] = ns;
            uint32_t s_compute = (ns > 0u) ? (ns - 1u) : 0u;
            if (ns > 0u) {
                // Pin AIC dispatcher (Pool S lid = ns - 1) on the 1st odd AIV (aiv = 1)
                pm.aiv_pool[1u] = static_cast<uint32_t>(p::PoolId::kS);
                pm.aiv_local_id[1u] = ns - 1u;
            }
            // Assign W on 3, 7, 11, ..., 63 (8 Half 0 + 8 Half 1) and S compute on 5, 9, 13, ..., 61 (7 Half 0 + 8 Half 1)
            uint32_t w_assigned = 0u;
            for (uint32_t i = 0u; i < 16u && w_assigned < nw; ++i) {
                const uint32_t aiv = 4u * i + 3u;
                pm.aiv_pool[aiv] = static_cast<uint32_t>(p::PoolId::kW);
                pm.aiv_local_id[aiv] = w_assigned++;
            }
            uint32_t s_assigned = 0u;
            for (uint32_t i = 0u; i < 15u && s_assigned < s_compute; ++i) {
                const uint32_t aiv = 4u * i + 5u;
                pm.aiv_pool[aiv] = static_cast<uint32_t>(p::PoolId::kS);
                pm.aiv_local_id[aiv] = s_assigned++;
            }
            // Fallback for asymmetric nw > 16 or s_compute > 15: fill remaining unused odd AIVs
            for (uint32_t aiv = 3u; aiv < p::kMaxAIVCores && (w_assigned < nw || s_assigned < s_compute); aiv += 2u) {
                if (pm.aiv_pool[aiv] != p::kNone) continue;
                if (w_assigned < nw) {
                    pm.aiv_pool[aiv] = static_cast<uint32_t>(p::PoolId::kW);
                    pm.aiv_local_id[aiv] = w_assigned++;
                } else if (s_assigned < s_compute) {
                    pm.aiv_pool[aiv] = static_cast<uint32_t>(p::PoolId::kS);
                    pm.aiv_local_id[aiv] = s_assigned++;
                }
            }
            pm.pool_size[static_cast<uint32_t>(p::PoolId::kC)] = 0u;
            return pm;
        }
        pm.pool_size[static_cast<uint32_t>(p::PoolId::kW)] = nw;
        for (uint32_t i = 0u; i < nw; ++i) {
            pm.aiv_pool[2u * i] = static_cast<uint32_t>(p::PoolId::kW);
            pm.aiv_local_id[2u * i] = i;
        }
        pm.pool_size[static_cast<uint32_t>(p::PoolId::kS)] = ns;
        for (uint32_t i = 0u; i < ns; ++i) {
            pm.aiv_pool[2u * i + 1u] = static_cast<uint32_t>(p::PoolId::kS);
            pm.aiv_local_id[2u * i + 1u] = i;
        }
        pm.pool_size[static_cast<uint32_t>(p::PoolId::kD)] = nd;
        for (uint32_t i = 0u; i < nd; ++i) {
            pm.aiv_pool[32u + i] = static_cast<uint32_t>(p::PoolId::kD);
            pm.aiv_local_id[32u + i] = i;
        }
        pm.pool_size[static_cast<uint32_t>(p::PoolId::kC)] = 0u;
        return pm;
    }

    if (nw <= 16u && nd <= 16u && ns <= 16u && nc <= 16u) {
        auto place_aiv = [&](p::PoolId pid, uint32_t count, uint32_t aic_base0, uint32_t aic_base1, uint32_t sub) {
            const uint32_t half = count / 2u;
            uint32_t lid = 0u;
            for (uint32_t k = 0u; k < half; ++k) {
                pm.aiv_pool[2u * (aic_base0 + k) + sub] = static_cast<uint32_t>(pid);
                pm.aiv_local_id[2u * (aic_base0 + k) + sub] = lid++;
            }
            for (uint32_t k = 0u; k < count - half; ++k) {
                pm.aiv_pool[2u * (aic_base1 + k) + sub] = static_cast<uint32_t>(pid);
                pm.aiv_local_id[2u * (aic_base1 + k) + sub] = lid++;
            }
            pm.pool_size[static_cast<uint32_t>(pid)] = lid;
        };
        place_aiv(p::PoolId::kW, nw, 0u, 16u, 0u);
        place_aiv(p::PoolId::kD, nd, 8u, 24u, 0u);
        place_aiv(p::PoolId::kS, ns, 0u, 16u, 1u);
        place_aiv(p::PoolId::kC, nc, 8u, 24u, 1u);
        return pm;
    }

    // Generic balanced dual-domain placement for asymmetric AIV splits (e.g. 12W+20D+16S+16C)
    std::array<uint32_t, 64> order{};
    uint32_t idx = 0u;
    for (uint32_t sub = 0u; sub < 2u; ++sub) {
        for (uint32_t c0 = 0u; c0 < 16u; ++c0) {
            order[idx++] = 2u * c0 + sub;
            order[idx++] = 2u * (16u + c0) + sub;
        }
    }
    uint32_t cursor = 0u;
    auto assign_seq = [&](p::PoolId pid, uint32_t count) {
        pm.pool_size[static_cast<uint32_t>(pid)] = count;
        for (uint32_t lid = 0u; lid < count; ++lid) {
            const uint32_t aiv = order[cursor++];
            pm.aiv_pool[aiv] = static_cast<uint32_t>(pid);
            pm.aiv_local_id[aiv] = lid;
        }
    };
    assign_seq(p::PoolId::kW, nw);
    assign_seq(p::PoolId::kD, nd);
    assign_seq(p::PoolId::kS, ns);
    assign_seq(p::PoolId::kC, nc);
    return pm;
}

// -----------------------------------------------------------------------------
// Deterministic tile-structured MXFP8 x FP4 synthetic generator & exact analytical
// end-to-end reference verifier (verifies ALL T * H output elements across all
// 32/64 ranks in < 5 ms on CPU with zero cross-rank weight exchange).
// -----------------------------------------------------------------------------

inline float ue8m0_to_f32(uint8_t eb) {
    return (eb == 255u) ? 0.0f : std::ldexp(1.0f, static_cast<int>(eb) - 127);
}

inline uint8_t unpack_fp4_to_fp8(uint8_t n) {
    return static_cast<uint8_t>(((n & 8u) << 4) | ((n & 7u) << 2));
}

inline uint32_t mix_hash(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

inline uint8_t x_code_for(uint32_t rank, uint32_t token, uint32_t kb, uint32_t epoch) {
    static constexpr uint8_t kCodes[8] = {0x38u, 0x3cu, 0x40u, 0x34u, 0xb8u, 0xbcu, 0xc0u, 0xb4u};
    return kCodes[mix_hash(rank * 997u + token * 131u + kb * 17u + epoch * 37u) & 7u];
}

inline uint8_t x_sf_for(uint32_t rank, uint32_t token, uint32_t kb, uint32_t epoch) {
    // 2^-3 = 0.125 or 2^-4 = 0.0625 -> keeps GEMM1 acc well inside SiLU non-linear range
    return static_cast<uint8_t>(123u + (mix_hash(rank * 313u + token * 71u + kb * 29u + epoch * 13u) & 1u));
}

inline uint8_t w1_nibble_for(uint32_t global_e, uint32_t a, uint32_t is_up, uint32_t kb) {
    // Non-zero mixed-sign FP4 nibbles: +0x2,+0x3,+0x4,+0x5, -0x2,-0x3,-0x4,-0x5
    static constexpr uint8_t kNibbles[8] = {0x2u, 0x3u, 0x4u, 0x5u, 0xau, 0xbu, 0xcu, 0xdu};
    return kNibbles[mix_hash(global_e * 4099u + a * 257u + is_up * 101u + kb * 19u + 11u) & 7u];
}

inline uint8_t w1_sf_for(uint32_t global_e, uint32_t a, uint32_t is_up, uint32_t kb) {
    // Unpacked FP4 has built-in 2^-6; scale 0x7c (2^-3) -> effective weight ~ 2^-9..2^-7
    return static_cast<uint8_t>(124u + (mix_hash(global_e * 211u + a * 43u + is_up * 7u + kb * 5u) & 1u));
}

inline uint8_t w2_nibble_for(uint32_t global_e, uint32_t j, uint32_t a) {
    static constexpr uint8_t kNibbles[8] = {0x2u, 0x3u, 0x4u, 0x5u, 0xau, 0xbu, 0xcu, 0xdu};
    return kNibbles[mix_hash(global_e * 5003u + j * 193u + a * 23u + 73u) & 7u];
}

inline uint8_t w2_sf_for(uint32_t global_e, uint32_t j, uint32_t a) {
    return static_cast<uint8_t>(123u + (mix_hash(global_e * 307u + j * 53u + a * 11u) & 1u));
}

inline uint8_t sw1_fp8_for(uint32_t a, uint32_t is_up, uint32_t kb) {
    static constexpr uint8_t kCodes[8] = {0x38u, 0x3cu, 0x34u, 0x30u, 0xb8u, 0xbcu, 0xb4u, 0xb0u};
    return kCodes[mix_hash(0x51a7u + a * 151u + is_up * 67u + kb * 29u) & 7u];
}

inline uint8_t sw1_sf_for(uint32_t a, uint32_t is_up, uint32_t kb) {
    return static_cast<uint8_t>(118u + (mix_hash(0x2201u + a * 31u + is_up * 13u + kb * 7u) & 1u));
}

inline uint8_t sw2_fp8_for(uint32_t j, uint32_t a) {
    static constexpr uint8_t kCodes[8] = {0x38u, 0x3cu, 0x34u, 0x30u, 0xb8u, 0xbcu, 0xb4u, 0xb0u};
    return kCodes[mix_hash(0x9b31u + j * 179u + a * 37u) & 7u];
}

inline uint8_t sw2_sf_for(uint32_t j, uint32_t a) {
    return static_cast<uint8_t>(117u + (mix_hash(0x4403u + j * 41u + a * 17u) & 1u));
}

inline float rms_weight_for(uint32_t h) {
    return 1.0f + 0.0625f * static_cast<float>(h % 4u);
}

inline float topk_weight_for(uint32_t rank, uint32_t token, uint32_t p_idx, uint32_t P) {
    const float base = 0.5f + 0.125f * static_cast<float>((rank + token + p_idx) % 5u);
    return base / static_cast<float>(P);
}

// Deterministic unique-per-token balanced routing across all E = R * L experts.
inline int64_t route_expert_for(uint32_t rank, uint32_t token, uint32_t p_idx, uint32_t E, uint32_t P) {
    const uint32_t start = static_cast<uint32_t>((static_cast<uint64_t>(rank) * 131u +
                                                  static_cast<uint64_t>(token) * P) %
                                                 E);
    // Stride coprime to E? Simplest guaranteed-unique-per-token balanced stride is +p_idx (P <= E).
    return static_cast<int64_t>((start + p_idx) % E);
}

void fill_local_weights(
    const p::ShapeConfig& sh,
    std::vector<uint8_t>& w4_l1, std::vector<uint16_t>& wsf_l1,
    std::vector<uint8_t>& w4_l2, std::vector<uint16_t>& wsf_l2,
    std::vector<uint8_t>& shared_w1, std::vector<uint16_t>& shared_wsf1,
    std::vector<uint8_t>& shared_w2, std::vector<uint16_t>& shared_wsf2
) {
    const uint32_t L = sh.local_experts();
    const uint32_t H = sh.hidden;
    const uint32_t I = sh.intermediate_hidden;
    const uint32_t F = sh.num_shared_experts;
    const uint32_t a_routed = sh.a_routed();
    const uint32_t num_kb = H / p::kBlockK;
    const uint32_t O = sh.num_z_slices();

    w4_l1.assign(static_cast<size_t>(L) * I * H, 0u);
    wsf_l1.assign(static_cast<size_t>(L) * a_routed * (H / 64u) * p::kBlockN, 0u);
    w4_l2.assign(static_cast<size_t>(L) * H * (I / 2u), 0u);
    wsf_l2.assign(static_cast<size_t>(L) * O * (I / 64u) * p::kBlockN, 0u);

    for (uint32_t le = 0u; le < L; ++le) {
        const uint32_t global_e = sh.rank * L + le;
        uint8_t* w1_exp = w4_l1.data() + p::w4_l1_expert_byte_offset(le, H, I);
        for (uint32_t a = 0u; a < a_routed; ++a) {
            for (uint32_t kb = 0u; kb < num_kb; ++kb) {
                const uint8_t n_gate = w1_nibble_for(global_e, a, 0u, kb);
                const uint8_t n_up = w1_nibble_for(global_e, a, 1u, kb);
                const uint8_t b_gate = static_cast<uint8_t>((n_gate & 0x0fu) | ((n_gate & 0x0fu) << 4));
                const uint8_t b_up = static_cast<uint8_t>((n_up & 0x0fu) | ((n_up & 0x0fu) << 4));
                for (uint32_t g32 = 0u; g32 < 8u; ++g32) {
                    const uint32_t k32 = kb * 8u + g32;
                    uint8_t* slice = w1_exp + p::w4_k32_slice_byte_offset(a, k32, H);
                    std::memset(slice, b_gate, (p::kBlockN / 2u) * 16u);
                    std::memset(slice + (p::kBlockN / 2u) * 16u, b_up, (p::kBlockN / 2u) * 16u);
                }
                const uint8_t sf_g = w1_sf_for(global_e, a, 0u, kb);
                const uint8_t sf_u = w1_sf_for(global_e, a, 1u, kb);
                const uint16_t pack_g = static_cast<uint16_t>(sf_g) | (static_cast<uint16_t>(sf_g) << 8);
                const uint16_t pack_u = static_cast<uint16_t>(sf_u) | (static_cast<uint16_t>(sf_u) << 8);
                for (uint32_t p64 = 0u; p64 < 4u; ++p64) {
                    uint16_t* row = wsf_l1.data() + p::wsf_slice_elem_offset(le, a_routed, H, a, kb * 4u + p64);
                    std::fill(row, row + (p::kBlockN / 2u), pack_g);
                    std::fill(row + (p::kBlockN / 2u), row + p::kBlockN, pack_u);
                }
            }
        }

        uint8_t* w2_exp = w4_l2.data() + p::w4_l2_expert_byte_offset(le, H, I);
        for (uint32_t j = 0u; j < O; ++j) {
            for (uint32_t a = 0u; a < a_routed; ++a) {
                const uint8_t nib = w2_nibble_for(global_e, j, a);
                const uint8_t b = static_cast<uint8_t>((nib & 0x0fu) | ((nib & 0x0fu) << 4));
                for (uint32_t g32 = 0u; g32 < (p::kBlockN / 64u); ++g32) {
                    uint8_t* slice = w2_exp + p::w4_k32_slice_byte_offset(j, a * (p::kBlockN / 64u) + g32, I);
                    std::memset(slice, b, p::kBlockN * 16u);
                }
                const uint8_t sf = w2_sf_for(global_e, j, a);
                const uint16_t pack = static_cast<uint16_t>(sf) | (static_cast<uint16_t>(sf) << 8);
                for (uint32_t p64 = 0u; p64 < (p::kBlockN / 128u); ++p64) {
                    uint16_t* row = wsf_l2.data() + p::wsf_slice_elem_offset(le, O, I, j, a * (p::kBlockN / 128u) + p64);
                    std::fill(row, row + p::kBlockN, pack);
                }
            }
        }
    }

    if (F > 0u) {
        const uint32_t J_s = sh.shared_intermediate();
        const uint32_t a_shared = sh.a_shared();
        shared_w1.assign(static_cast<size_t>(F) * 2u * I * H, 0u);
        shared_wsf1.assign(static_cast<size_t>(a_shared) * (H / 64u) * p::kBlockN, 0u);
        shared_w2.assign(static_cast<size_t>(F) * I * H, 0u);
        shared_wsf2.assign(static_cast<size_t>(O) * (J_s / 64u) * p::kBlockN, 0u);

        for (uint32_t a = 0u; a < a_shared; ++a) {
            for (uint32_t kb = 0u; kb < num_kb; ++kb) {
                const uint8_t c_g = sw1_fp8_for(a, 0u, kb);
                const uint8_t c_u = sw1_fp8_for(a, 1u, kb);
                uint8_t* wt = shared_w1.data() + p::weight_tile_byte_offset(a, kb, H);
                for (uint32_t g32 = 0u; g32 < 8u; ++g32) {
                    uint8_t* wg = wt + static_cast<uint64_t>(g32) * p::kBlockN * 32u;
                    std::memset(wg, c_g, (p::kBlockN / 2u) * 32u);
                    std::memset(wg + (p::kBlockN / 2u) * 32u, c_u, (p::kBlockN / 2u) * 32u);
                }
                const uint8_t sf_g = sw1_sf_for(a, 0u, kb);
                const uint8_t sf_u = sw1_sf_for(a, 1u, kb);
                const uint16_t pack_g = static_cast<uint16_t>(sf_g) | (static_cast<uint16_t>(sf_g) << 8);
                const uint16_t pack_u = static_cast<uint16_t>(sf_u) | (static_cast<uint16_t>(sf_u) << 8);
                for (uint32_t p64 = 0u; p64 < 4u; ++p64) {
                    uint16_t* row = shared_wsf1.data() + p::wsf_slice_elem_offset(0u, a_shared, H, a, kb * 4u + p64);
                    std::fill(row, row + (p::kBlockN / 2u), pack_g);
                    std::fill(row + (p::kBlockN / 2u), row + p::kBlockN, pack_u);
                }
            }
        }
        for (uint32_t j = 0u; j < O; ++j) {
            for (uint32_t a = 0u; a < a_shared; ++a) {
                const uint8_t code = sw2_fp8_for(j, a);
                const uint32_t hn = p::kBlockN / 2u;
                uint8_t* wt = shared_w2.data() + p::weight_tile_byte_offset(j, (a * hn) / p::kBlockK, J_s);
                const uint32_t g32o = ((a * hn) % p::kBlockK) / 32u;
                std::memset(wt + static_cast<size_t>(g32o) * p::kBlockN * 32u, code, static_cast<size_t>(hn) * p::kBlockN);
                const uint8_t sf = sw2_sf_for(j, a);
                const uint16_t pack = static_cast<uint16_t>(sf) | (static_cast<uint16_t>(sf) << 8);
                for (uint32_t p64 = 0u; p64 < (p::kBlockN / 128u); ++p64) {
                    uint16_t* row = shared_wsf2.data() + p::wsf_slice_elem_offset(0u, O, J_s, j, a * (p::kBlockN / 128u) + p64);
                    std::fill(row, row + p::kBlockN, pack);
                }
            }
        }
    }
}

void fill_inputs_for_epoch(
    const p::ShapeConfig& sh, uint32_t epoch,
    std::vector<uint8_t>& input_x, std::vector<uint16_t>& input_sf,
    std::vector<int64_t>& topk_idx, std::vector<float>& topk_weights
) {
    const uint32_t T = sh.num_tokens;
    const uint32_t Tmax = sh.num_max_tokens_per_rank;
    const uint32_t H = sh.hidden;
    const uint32_t P = sh.num_topk;
    const uint32_t E = sh.num_experts;
    const uint32_t num_kb = H / p::kBlockK;

    input_x.assign(static_cast<size_t>(Tmax) * H, 0u);
    input_sf.assign(static_cast<size_t>(Tmax) * (H / 64u), 0x7f7fu);
    topk_idx.assign(static_cast<size_t>(Tmax) * P, -1);
    topk_weights.assign(static_cast<size_t>(Tmax) * P, 0.0f);

    for (uint32_t tok = 0u; tok < T; ++tok) {
        uint8_t* xr = input_x.data() + static_cast<size_t>(tok) * H;
        uint16_t* xsr = input_sf.data() + static_cast<size_t>(tok) * (H / 64u);
        for (uint32_t kb = 0u; kb < num_kb; ++kb) {
            const uint8_t xc = x_code_for(sh.rank, tok, kb, epoch);
            const uint8_t xs = x_sf_for(sh.rank, tok, kb, epoch);
            const uint16_t pack = static_cast<uint16_t>(xs) | (static_cast<uint16_t>(xs) << 8);
            std::memset(xr + kb * p::kBlockK, xc, p::kBlockK);
            std::fill(xsr + kb * 4u, xsr + kb * 4u + 4u, pack);
        }
        for (uint32_t k = 0u; k < P; ++k) {
            topk_idx[static_cast<size_t>(tok) * P + k] = route_expert_for(sh.rank, tok, k, E, P);
            topk_weights[static_cast<size_t>(tok) * P + k] = topk_weight_for(sh.rank, tok, k, P);
        }
    }
}

// Fast exact analytical per-slice evaluation for a single (rank, token, epoch, expert).
void eval_expert_slices(
    const p::ShapeConfig& sh, float clamp_val, uint32_t epoch, uint32_t tok,
    bool is_shared, uint32_t global_e, float alpha, std::vector<float>& out_slices
) {
    const uint32_t H = sh.hidden;
    const uint32_t num_kb = H / p::kBlockK;
    const uint32_t num_a = is_shared ? sh.a_shared() : sh.a_routed();
    const uint32_t O = sh.num_z_slices();

    std::vector<float> x_kb(num_kb);
    for (uint32_t kb = 0u; kb < num_kb; ++kb) {
        x_kb[kb] = e4m3fn_to_f32(x_code_for(sh.rank, tok, kb, epoch)) *
                   ue8m0_to_f32(x_sf_for(sh.rank, tok, kb, epoch));
    }

    std::vector<float> x2_a(num_a, 0.0f);
    for (uint32_t a = 0u; a < num_a; ++a) {
        float acc_g = 0.0f, acc_u = 0.0f;
        for (uint32_t kb = 0u; kb < num_kb; ++kb) {
            float wg = 0.0f, wu = 0.0f;
            if (is_shared) {
                wg = e4m3fn_to_f32(sw1_fp8_for(a, 0u, kb)) * ue8m0_to_f32(sw1_sf_for(a, 0u, kb));
                wu = e4m3fn_to_f32(sw1_fp8_for(a, 1u, kb)) * ue8m0_to_f32(sw1_sf_for(a, 1u, kb));
            } else {
                wg = e4m3fn_to_f32(unpack_fp4_to_fp8(w1_nibble_for(global_e, a, 0u, kb))) *
                     ue8m0_to_f32(w1_sf_for(global_e, a, 0u, kb));
                wu = e4m3fn_to_f32(unpack_fp4_to_fp8(w1_nibble_for(global_e, a, 1u, kb))) *
                     ue8m0_to_f32(w1_sf_for(global_e, a, 1u, kb));
            }
            acc_g += 256.0f * x_kb[kb] * wg;
            acc_u += 256.0f * x_kb[kb] * wu;
        }
        float gate = bf16_to_f32(f32_to_bf16_rne(acc_g));
        float up = bf16_to_f32(f32_to_bf16_rne(acc_u));
        if (gate > clamp_val) gate = clamp_val;
        if (up > clamp_val) up = clamp_val;
        if (up < -clamp_val) up = -clamp_val;
        const float sw = (gate / (1.0f + std::exp(-gate))) * up;
        const float zval = is_shared ? sw : (sw * alpha);
        float inv_s = 1.0f;
        const uint8_t sb = compute_ue8m0_scale(std::fabs(zval), inv_s);
        const uint8_t q = f32_to_e4m3fn_rn_sat(zval * inv_s);
        x2_a[a] = e4m3fn_to_f32(q) * ue8m0_to_f32(sb);
    }

    out_slices.assign(O, 0.0f);
    for (uint32_t j = 0u; j < O; ++j) {
        float acc = 0.0f;
        for (uint32_t a = 0u; a < num_a; ++a) {
            float w2 = 0.0f;
            if (is_shared) {
                w2 = e4m3fn_to_f32(sw2_fp8_for(j, a)) * ue8m0_to_f32(sw2_sf_for(j, a));
            } else {
                w2 = e4m3fn_to_f32(unpack_fp4_to_fp8(w2_nibble_for(global_e, j, a))) *
                     ue8m0_to_f32(w2_sf_for(global_e, j, a));
            }
            acc += static_cast<float>(p::kBlockN / 2u) * x2_a[a] * w2;
        }
        out_slices[j] = bf16_to_f32(f32_to_bf16_rne(acc));
    }
}

struct VerifyMetrics {
    uint64_t checked_elems = 0u;
    double max_abs = 0.0;
    double max_rel = 0.0;
};

VerifyMetrics verify_output_y(
    const p::RunConfig& run, uint32_t epoch, const std::vector<uint8_t>& output_y, bool fp32, bool rms
) {
    const auto& sh = run.shape;
    const uint32_t T = sh.num_tokens;
    const uint32_t Tmax = sh.num_max_tokens_per_rank;
    const uint32_t H = sh.hidden;
    const uint32_t P = sh.num_topk;
    const uint32_t E = sh.num_experts;
    const uint32_t O = sh.num_z_slices();
    const uint32_t elem_bytes = fp32 ? 4u : 2u;

    // Verify trailing 128 B guard bytes untouched (0xCC).
    const size_t y_total_bytes = static_cast<size_t>(std::max<uint32_t>(Tmax, 1u)) * H * elem_bytes;
    for (size_t i = 0u; i < 128u; ++i) {
        require(output_y[y_total_bytes + i] == 0xccu,
                "output_y trailing guard corrupted at byte " + std::to_string(i));
    }

    VerifyMetrics m{};
    std::vector<float> expert_slices(O);
    std::vector<float> sum_slices(O);
    std::vector<float> ref_row(H);

    for (uint32_t tok = 0u; tok < T; ++tok) {
        std::fill(sum_slices.begin(), sum_slices.end(), 0.0f);
        for (uint32_t k = 0u; k < P; ++k) {
            const uint32_t ge = static_cast<uint32_t>(route_expert_for(sh.rank, tok, k, E, P));
            const float wt = topk_weight_for(sh.rank, tok, k, P);
            eval_expert_slices(sh, run.activation_clamp, epoch, tok, false, ge, wt, expert_slices);
            for (uint32_t j = 0u; j < O; ++j) sum_slices[j] += expert_slices[j];
        }
        if (sh.num_shared_experts > 0u) {
            eval_expert_slices(sh, run.activation_clamp, epoch, tok, true, 0u, 1.0f, expert_slices);
            for (uint32_t j = 0u; j < O; ++j) sum_slices[j] += expert_slices[j];
        }
        if (rms) {
            double sq_sum = 0.0;
            for (uint32_t j = 0u; j < O; ++j) {
                sq_sum += static_cast<double>(sum_slices[j]) * static_cast<double>(sum_slices[j]) * p::kBlockN;
            }
            const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sq_sum / static_cast<double>(H)) + run.rms_eps);
            for (uint32_t h = 0u; h < H; ++h) {
                ref_row[h] = sum_slices[h / p::kBlockN] * inv_rms * rms_weight_for(h);
            }
        } else {
            for (uint32_t h = 0u; h < H; ++h) {
                ref_row[h] = sum_slices[h / p::kBlockN];
            }
        }

        const uint8_t* got_row = output_y.data() + static_cast<size_t>(tok) * H * elem_bytes;
        const float abs_tol = fp32 ? 0.08f : 0.12f;
        const float rel_tol = fp32 ? 0.025f : 0.035f;
        for (uint32_t h = 0u; h < H; ++h) {
            float got = 0.0f;
            if (fp32) {
                std::memcpy(&got, got_row + static_cast<size_t>(h) * 4u, 4u);
            } else {
                uint16_t raw = 0u;
                std::memcpy(&raw, got_row + static_cast<size_t>(h) * 2u, 2u);
                got = bf16_to_f32(raw);
            }
            require(std::isfinite(got), "non-finite output_y at tok=" + std::to_string(tok) + " h=" + std::to_string(h));
            const double diff = std::fabs(static_cast<double>(got) - static_cast<double>(ref_row[h]));
            const double rel = diff / std::max(std::fabs(static_cast<double>(ref_row[h])), 1e-3);
            m.max_abs = std::max(m.max_abs, diff);
            m.max_rel = std::max(m.max_rel, rel);
            ++m.checked_elems;
            if (diff > abs_tol && rel > rel_tol) {
                char buf[256];
                std::snprintf(buf, sizeof(buf),
                              "output_y mismatch rank=%u epoch=%u tok=%u h=%u got=%.6f ref=%.6f abs=%.6f rel=%.6f",
                              sh.rank, epoch, tok, h, got, ref_row[h], diff, rel);
                throw std::runtime_error(buf);
            }
        }
    }
    return m;
}

// -----------------------------------------------------------------------------
// Runtime owning ACL, TileXR shared-QP communicator, clock aligner, and buffers
// -----------------------------------------------------------------------------

struct Runtime {
    using GatherFn = int (*)(TileXRCommPtr, const void*, size_t, void*, uint32_t);
    Full5Options opt;
    TileXRCommPtr comm = nullptr;
    TileXR::CommArgs* args = nullptr;
    GatherFn all_gather = nullptr;

    aclrtStream stream = nullptr;
    aclrtBinHandle binary = nullptr;
    aclrtFuncHandle full5_kernel = nullptr;
    aclrtFuncHandle sample_clock = nullptr;
    aclrtFuncHandle release_clock = nullptr;

    Buffer clock_bases;
    Buffer clock_data;
    uint64_t mailbox = 0u;
    int64_t reference = 0;
    int64_t deadline = 0;
    pc::Model model{};

    Buffer topk_idx, topk_weights;
    Buffer w4_l1, wsf_l1, w4_l2, wsf_l2;
    Buffer shared_w1, shared_wsf1, shared_w2, shared_wsf2;
    Buffer output_y, rms_weight;
    Buffer comm_descs, combine_handles, dispatch_handles, dispatch_net_cache, dispatch_mesh_cache;
    Buffer cold_l2_buf;
    Buffer profile_buf;

    template <class T>
    std::vector<T> gather(const T& val) const {
        if (opt.world() <= 1u) return {val};
        std::vector<T> out(opt.world());
        tilexr_check(all_gather(comm, &val, sizeof(T), out.data(), opt.timeout * 1000u), "HostAllGatherTimeout");
        return out;
    }

    void barrier(uint64_t phase) const {
        for (const auto v : gather(phase)) {
            require(v == phase, "collective phase mismatch");
        }
    }

    void initialize(const Full5Options& o) {
        opt = o;
        in_addr master{};
        require(inet_pton(AF_INET, o.master_addr.c_str(), &master) == 1, "master-addr must be valid IPv4");
        require(o.nnodes == 1u || (ntohl(master.s_addr) >> 24) != 127u,
                "multi-host master-addr cannot be loopback");

        acl_check(aclInit(nullptr), "aclInit");
        uint32_t dev_count = 0u;
        acl_check(aclrtGetDeviceCount(&dev_count), "aclrtGetDeviceCount");
        const uint32_t dev_id = o.effective_device_id();
        require(dev_id < dev_count,
                "requested --device-id " + std::to_string(dev_id) + " >= visible NPU count " + std::to_string(dev_count));
        acl_check(aclrtSetDevice(static_cast<int>(dev_id)), "aclrtSetDevice");
        acl_check(aclrtCreateStream(&stream), "aclrtCreateStream");

        const std::string endpoint = o.master_addr + ":" + std::to_string(o.master_port);
        const bool fused = o.fused_dc32();
        const uint32_t c_send = fused ? p::kFusedCombineSendWorkers : c::groups(o.nc).send;
        const auto plan = pooled_full5::qp_plan(o.qp_ports, fused, o.nnodes, o.nd, c_send);
        const uint32_t six_port_qps = plan.six_port_qps;
        const uint32_t two_port_qps = plan.two_port_qps;
        const std::string shared_qp_count_str = std::to_string(kSharedQps);
        const std::string six_port_qp_count_str = std::to_string(six_port_qps);
        for (const auto& kv : std::array<std::pair<const char*, const char*>, 8>{{
                 {"TILEXR_ENABLE_IPC", "1"},
                 {"TILEXR_ENABLE_UDMA", "1"},
                 {"TILEXR_UDMA_USE_PEER_MEM", "1"},
                 {"TILEXR_UDMA_SHARED_QP_COUNT", shared_qp_count_str.c_str()},
                 {"TILEXR_UDMA_SHARED_QP_SIX_PORT_COUNT", six_port_qp_count_str.c_str()},
                 {"TILEXR_ENABLE_CREDIT_IPC", "0"},
                 {"TILEXR_ENABLE_RDMA", "0"},
                 {"TILEXR_ENABLE_SDMA", "0"}}}) {
            require(::setenv(kv.first, kv.second, 1) == 0, "setenv failed");
        }
        require(::setenv("TILEXR_COMM_ID", endpoint.c_str(), 1) == 0, "setenv TILEXR_COMM_ID");
        require(::unsetenv("TILEXR_UDMA_QP_ROUTE_SPEC") == 0, "unsetenv TILEXR_UDMA_QP_ROUTE_SPEC");

        tilexr_check(TileXRCommInitRankWithSharedQpDomain(static_cast<int>(o.domain),
                                                          static_cast<int>(o.world()),
                                                          static_cast<int>(o.rank()), &comm),
                     "TileXRCommInitRankWithSharedQpDomain");
        using PortQueryFn = int (*)(void*, uint32_t*, uint32_t*);
        if (auto port_query = reinterpret_cast<PortQueryFn>(::dlsym(RTLD_DEFAULT, "TileXRUDMAGetSharedQpPortCounts"))) {
            uint32_t actual_six = 0u, actual_two = 0u;
            const int pst = port_query(comm, &actual_six, &actual_two);
            require(pst == 0 && actual_six == six_port_qps && actual_two == two_port_qps,
                    "TileXR shared QP port config mismatch: got=(" + std::to_string(actual_six) + "," +
                        std::to_string(actual_two) + ") exp=(" + std::to_string(six_port_qps) + "," +
                        std::to_string(two_port_qps) + ")");
            if (o.rank() == 0u) {
                std::printf(
                    "[TILEXR-PORTS] mode=%s world=%u N_D=%u C_send=%u six_port_qps=%u two_port_qps=%u d_split=%u:%u c_split=%u:%u\n",
                    o.qp_ports.c_str(), o.world(), o.nd, c_send, actual_six, actual_two,
                    plan.d_six, plan.d_two, plan.c_six, plan.c_two);
                std::fflush(stdout);
            }
        }
        tilexr_check(TileXRGetCommArgsHost(comm, args), "TileXRGetCommArgsHost");
        require(args != nullptr &&
                    args->rank == static_cast<int>(o.rank()) &&
                    args->rankSize == static_cast<int>(o.world()) &&
                    args->localRank == static_cast<int>(o.local_rank) &&
                    args->localRankSize == static_cast<int>(o.local_ranks),
                "TileXR physical host grouping mismatch");
        require(args->peerMems[o.rank()] != nullptr && args->udmaInfoPtr != nullptr && args->udmaRegistryPtr != nullptr,
                "missing TileXR mapped/registered peer memory");

        for (const char* sym : {"TileXRCommHostAllGatherTimeout", "_Z30TileXRCommHostAllGatherTimeoutPvPKvmS_j"}) {
            all_gather = reinterpret_cast<GatherFn>(::dlsym(RTLD_DEFAULT, sym));
            if (all_gather != nullptr) break;
        }
        require(all_gather != nullptr, "TileXR SDK lacks TileXRCommHostAllGatherTimeout");

        acl_check(aclrtBinaryLoadFromFile(o.binary.c_str(), nullptr, &binary), "aclrtBinaryLoadFromFile");
        const char* entry_name =
            (o.profile != 0u) ? "megamoe_pooled_full5_stage4_profiled" : "megamoe_pooled_full5_stage4";
        acl_check(aclrtBinaryGetFunction(binary, entry_name, &full5_kernel), "find full5 kernel entry");
        if (o.clock_align != 0u && o.world() > 1u) {
            acl_check(aclrtBinaryGetFunction(binary, "pooled_clock_sample", &sample_clock),
                      "find pooled_clock_sample");
            acl_check(aclrtBinaryGetFunction(binary, "pooled_clock_release", &release_clock),
                      "find pooled_clock_release");
        }
    }

    void prepare_clock(uint64_t sym_used_bytes) {
        if (opt.clock_align == 0u || opt.world() <= 1u) return;
        using Box = pc::ca::Mailbox;
        const uint64_t world = opt.world();
        const uint64_t begin = (kPayloadOffset + sym_used_bytes + alignof(Box) - 1u) & ~(uint64_t{alignof(Box)} - 1u);
        bool valid = c::contains(args->peerMemBytes, begin, world * sizeof(Box));
        std::vector<uint64_t> addrs(world, 0u);
        for (uint32_t k = 0u; k < world; ++k) {
            if (opt.rank() != 0u && k != 0u && k != opt.rank()) continue;
            const auto base = reinterpret_cast<uintptr_t>(args->peerMems[k]);
            if (!base || base > UINT64_MAX - begin || (base + begin) % alignof(Box) != 0u) valid = false;
            addrs[k] = base + begin;
        }
        for (auto ok : gather(uint32_t{valid})) {
            require(ok != 0u,
                    "clock_align requires peerMems mapped between rank 0 and all peers (pass --clock-align 0 if unavailable)");
        }
        mailbox = addrs[opt.rank()];
        clock_bases.allocate(world * sizeof(uint64_t));
        clock_bases.upload(addrs.data(), clock_bases.bytes);
        clock_data.allocate(sizeof(pc::Samples));
    }

    void align_epoch(uint64_t phase_id) {
        const auto bytes = opt.world() * sizeof(pc::ca::Mailbox);
        acl_check(aclrtMemset(reinterpret_cast<void*>(static_cast<uintptr_t>(mailbox)), bytes, 0, bytes),
                  "clear clock mailbox");
        clock_data.zero();
        acl_check(aclrtSynchronizeStream(stream), "before clock calibration");
        barrier(phase_id);
        struct {
            void* bases;
            void* data;
            uint32_t rank;
            uint32_t world;
        } sample{clock_bases.data, clock_data.data, opt.rank(), opt.world()};
        acl_check(aclrtLaunchKernelWithHostArgs(sample_clock, 1, stream, nullptr, &sample, sizeof(sample), nullptr, 0),
                  "launch pooled_clock_sample");
        acl_check(aclrtSynchronizeStream(stream), "clock calibration");
        const auto rows = read_device<pc::Samples>(clock_data.address());
        model = pc::estimate(rows);
        const auto all = gather(std::array<int64_t, 2>{model.valid, rows.back()[3]});
        for (const auto& item : all) require(item[0] != 0, "incomplete clock calibration");
        reference = pc::reference(all[0][1], opt.clock_align_lead_us);
        require(reference != 0 && model.offset < reference && model.offset >= reference - INT64_MAX,
                "invalid clock deadline");
        deadline = reference - model.offset;
        struct {
            uint64_t until;
            void* ticks;
        } release{static_cast<uint64_t>(deadline), clock_data.data};
        // Queue release immediately before full5 kernel without host sync.
        acl_check(aclrtLaunchKernelWithHostArgs(release_clock, 1, stream, nullptr, &release, sizeof(release), nullptr, 0),
                  "launch pooled_clock_release");
    }

    void verify_release(uint32_t epoch) const {
        const auto ticks = read_device<std::array<int64_t, 2>>(clock_data.address());
        const auto all = gather(std::array<int64_t, 2>{pc::on_time(ticks[0], ticks[1], deadline), ticks[1] - deadline});
        int64_t lo = INT64_MAX, hi = 0;
        for (const auto& item : all) {
            require(item[0] != 0, "missed clock deadline, discard run or increase --clock-align-lead-us");
            lo = std::min(lo, item[1]);
            hi = std::max(hi, item[1]);
        }
        if (opt.rank() == 0u) {
            std::printf("FULL5_CLOCK epoch=%u reference=%lld offset=%lld error=%lld release_skew_ticks=%lld\n",
                        epoch, static_cast<long long>(reference), static_cast<long long>(model.offset),
                        static_cast<long long>(model.error), static_cast<long long>(hi - lo));
            std::fflush(stdout);
        }
    }

    void close() {
        profile_buf.close();
        cold_l2_buf.close();
        dispatch_mesh_cache.close();
        dispatch_net_cache.close();
        dispatch_handles.close();
        combine_handles.close();
        comm_descs.close();
        rms_weight.close();
        output_y.close();
        shared_wsf2.close();
        shared_w2.close();
        shared_wsf1.close();
        shared_w1.close();
        wsf_l2.close();
        w4_l2.close();
        wsf_l1.close();
        w4_l1.close();
        topk_weights.close();
        topk_idx.close();
        clock_data.close();
        clock_bases.close();
        if (binary != nullptr) {
            acl_check(aclrtBinaryUnLoad(binary), "aclrtBinaryUnLoad");
            binary = nullptr;
        }
        if (stream != nullptr) {
            acl_check(aclrtDestroyStream(stream), "aclrtDestroyStream");
            stream = nullptr;
        }
        if (comm != nullptr) {
            tilexr_check(TileXRCommDestroy(comm), "TileXRCommDestroy");
            comm = nullptr;
        }
        acl_check(aclrtResetDevice(static_cast<int>(opt.effective_device_id())), "aclrtResetDevice");
        acl_check(aclFinalize(), "aclFinalize");
    }
};

// -----------------------------------------------------------------------------
// Build unified disjoint Dispatch (Pool D) + Combine (Pool C) CommChannelDesc
// table over one shared 32-QP TileXR domain.
//   QP 0 .. N_D - 1                 -> Pool D kDispatchInput (worker w = peer % N_D)
//   QP N_D                          -> Pool D kAbortControl  (owner_worker_id = 0, when cross-node URMA-only)
//   QP N_D + 1 .. N_D + senders     -> Pool C kCombineReturn (Send worker s)
//   QP N_D + 1 + senders            -> Pool C kAbortControl  (S0)
// -----------------------------------------------------------------------------

std::vector<p::CommChannelDesc> build_unified_channels(
    Runtime& rt, p::RunConfig& run, uint64_t sym_total_bytes
) {
    const auto& o = rt.opt;
    const auto& args = *rt.args;
    const uint32_t world = o.world();
    const uint32_t rank = o.rank();
    const uint32_t N_D = o.nd;
    const bool fused = o.fused_dc32();
    const uint32_t senders = fused ? p::kFusedCombineSendWorkers : c::groups(o.nc).send;
    const auto plan = pooled_full5::qp_plan(o.qp_ports, fused, o.nnodes, N_D, senders);

    const TileXR::TileXRUDMARegistry* registry = nullptr;
    tilexr_check(TileXRGetUDMARegistryHost(rt.comm, &registry), "TileXRGetUDMARegistryHost");
    require(TileXR::UDMARegistryValid(registry, world), "invalid TileXR UDMA registry");
    const auto& local_reg = registry->regions[rank];
    require(local_reg.base == args.peerMems[rank] && local_reg.bytes == args.peerMemBytes &&
                c::contains(local_reg.bytes, kPayloadOffset, sym_total_bytes),
            "local TileXR registration does not cover symmetric workspace + inputs");

    const uint64_t info_addr = reinterpret_cast<uintptr_t>(args.udmaInfoPtr);
    const auto info = read_device<TileXR::UDMAInfo>(info_addr);
    require(info.qpNum == kSharedQps && info.sqPtr && info.scqPtr && info.memPtr,
            "unexpected TileXR 32-QP UDMAInfo");

    // Check whether all peers have mapped UBMEM peerMems (true on single-node & UB supernodes).
    bool all_peers_mapped_local = true;
    for (uint32_t peer = 0u; peer < world; ++peer) {
        if (peer == rank) continue;
        if (args.peerMems[peer] == nullptr) {
            all_peers_mapped_local = false;
            break;
        }
    }
    bool all_peers_mapped = true;
    for (auto m : rt.gather(uint32_t{all_peers_mapped_local})) {
        if (m == 0u) all_peers_mapped = false;
    }

    // Optional FullMesh query for --intra-node urma, auto (tokens >= 256), or --split32.
    uint64_t mesh_info_addr = 0u;
    TileXR::UDMAInfo mesh_info{};
    bool intra_node_urma = false;
    const bool want_intra_urma = o.local_ranks > 1u &&
        (fused || (!o.force_urma && (o.intra_node == "urma" || (o.intra_node == "auto" && o.tokens >= 256u))));
    if (want_intra_urma) {
        struct MeshView {
            uint32_t version, slots, connected, local, mask, ready;
            uint64_t generation, info, view;
        } mesh{};
        static_assert(sizeof(MeshView) == 48u);
        using QueryMeshFn = int (*)(void*, MeshView*);
        auto query_mesh = reinterpret_cast<QueryMeshFn>(::dlsym(RTLD_DEFAULT, "TileXRUDMAFullmeshQuery"));
        const bool mesh_ok = (query_mesh != nullptr) &&
            (query_mesh(rt.comm, &mesh) == 0 && mesh.version == 1u && mesh.ready != 0u && mesh.info != 0u);
        if (fused || o.intra_node == "urma") {
            require(query_mesh != nullptr, "--split32 / --intra-node urma requires TileXRUDMAFullmeshQuery");
            require(mesh_ok, "TileXR FullMesh is not ready");
        }
        bool all_mesh_ok = true;
        for (auto ok : rt.gather(uint32_t{mesh_ok})) {
            if (ok == 0u) all_mesh_ok = false;
        }
        if (all_mesh_ok) {
            intra_node_urma = true;
            mesh_info_addr = mesh.info;
            mesh_info = read_device<TileXR::UDMAInfo>(mesh_info_addr);
        }
    }

    bool any_urma_dispatch = false;
    for (uint32_t peer = 0u; peer < world; ++peer) {
        if (peer == rank) continue;
        const bool same_node = !o.force_urma && (peer / o.local_ranks == o.node_rank);
        if (!same_node || intra_node_urma) any_urma_dispatch = true;
    }

    if (fused) {
        require(intra_node_urma, "--split32 fused D+C requires active TileXR FullMesh");
        d::SendOrderMode som = d::SendOrderMode::kHalf16OutFmFirst;
        if (o.send_order == "flat") som = d::SendOrderMode::kFlat;
        else if (o.send_order == "in_first") som = d::SendOrderMode::kHalf16InFirst;
        run.flags |= p::kFlagFusedDispatchCombine32 | d::kFlagSplit32Core16Tx16Rx |
                     d::kFlagTileXRFastWqe | d::encode_send_order_flags(som);
        if (o.rank_cq == 0u) run.flags |= d::kFlagDisableRankCqSync;
        if (o.shared_emit == "swiglu") run.flags |= p::kFlagSwigluEmitEarlyShared;
    } else {
        bool enable_batch_meta = false;
        if (o.batch_metadata == "1") {
            enable_batch_meta = true;
        } else if (o.batch_metadata == "auto") {
            // Dispatch batch_metadata requires MTE or (Fast-WQE + UrmaPeerMemMeta + MTE abort)
            // and L <= kFastWqeMaxLocalExperts.
            // Use the same protocol on all ranks. With an empty source
            // batch arrival can wait for metadata that never arrives.
            enable_batch_meta = o.tokens > 0u && o.route != "empty-last" &&
                                (world > 1u) && (world <= d::kArrivalRanks) &&
                                (o.local_experts <= d::kFastWqeMaxLocalExperts) &&
                                (!any_urma_dispatch || all_peers_mapped);
        }
        if (any_urma_dispatch) {
            run.flags |= d::kFlagTileXRFastWqe;
            if (all_peers_mapped) run.flags |= d::kFlagUrmaPeerMemMeta;
        }
        if (enable_batch_meta) {
            if (any_urma_dispatch && !all_peers_mapped) {
                throw std::runtime_error("--batch-metadata 1 requires peerMems mapped for URMA peers");
            }
            run.flags |= d::kFlagBatchMetadata;
        }
        if (o.shared_emit == "swiglu") {
            run.flags |= p::kFlagSwigluEmitEarlyShared;
        }
    }

    std::unordered_map<uint64_t, std::array<uint64_t, 2>> eid_cache;
    auto fill_fast_cache_entry = [&](const TileXR::UDMAMemInfo& rm, uint64_t remote_ws_base,
                                     d::DispatchTileXRPeerCacheEntry& dst) {
        require(rm.addr != 0u && rm.len >= kPayloadOffset + sym_total_bytes && rm.eidAddr != 0u,
                "TileXR UDMAMemInfo invalid for Dispatch Fast-WQE");
        auto it = eid_cache.find(rm.eidAddr);
        if (it == eid_cache.end()) {
            std::array<uint64_t, 2> eid{};
            acl_check(aclrtMemcpy(eid.data(), sizeof(eid),
                                  reinterpret_cast<void*>(static_cast<uintptr_t>(rm.eidAddr)),
                                  sizeof(eid), ACL_MEMCPY_DEVICE_TO_HOST),
                      "read TileXR EID");
            it = eid_cache.emplace(rm.eidAddr, eid).first;
        }
        dst.word0_base = (static_cast<uint64_t>(rm.tokenValueValid ? 1u : 0u) << 28u) |
                         (static_cast<uint64_t>(rm.rmtJettyType & 3u) << 29u) |
                         (static_cast<uint64_t>(rm.targetHint) << 32u) |
                         (3ull << 40u);  // TileXR::UDMAOpcode::WRITE
        dst.word1 = static_cast<uint64_t>(rm.tpn & 0xFFFFFFu) | (1ull << 24u) |
                    (static_cast<uint64_t>(rm.tid & 0xFFFFFu) << 32u);
        dst.eid[0] = it->second[0];
        dst.eid[1] = it->second[1];
        dst.token_value = static_cast<uint64_t>(rm.rmtTokenValue);
        dst.remote_base = remote_ws_base;
        dst.bytes = sym_total_bytes;
        dst.dispatch_mte = 0u;
        dst.flags = 1u;
    };

    t::QueueIdentities sq_ids, cq_ids;
    auto identify_qp = [&](const TileXR::UDMAInfo& uinfo, uint32_t peer, uint32_t qp,
                           uint32_t& out_sq_id, uint32_t& out_cq_id, uint32_t& out_depth,
                           d::DispatchTileXRChannel* out_compact = nullptr) {
        const uint64_t idx = static_cast<uint64_t>(peer) * uinfo.qpNum + qp;
        const uint64_t sq_addr = uinfo.sqPtr + idx * sizeof(TileXR::UDMAWQCtx);
        const uint64_t cq_addr = uinfo.scqPtr + idx * sizeof(TileXR::UDMACQCtx);
        const auto sq = read_device<TileXR::UDMAWQCtx>(sq_addr);
        const auto cq = read_device<TileXR::UDMACQCtx>(cq_addr);
        require(sq.bufAddr && cq.bufAddr && sq.depth && cq.depth, "missing SQ/CQ backing memory");
        out_sq_id = sq_ids.identify({
            {sq.bufAddr, sq.headAddr, sq.tailAddr, sq.dbAddr, sq.wqeCntAddr, sq.amoAddr},
            {sq.wqn, sq.baseBkShift, sq.depth, static_cast<uint32_t>(sq.dbMode), sq.sl, sq.localTokenId}});
        out_cq_id = cq_ids.identify({
            {cq.bufAddr, cq.headAddr, cq.tailAddr, cq.dbAddr, 0u, 0u},
            {cq.cqn, cq.baseBkShift, cq.depth, static_cast<uint32_t>(cq.dbMode), 0u, 0u}});
        out_depth = sq.depth;
        if (out_compact != nullptr && sq.headAddr && sq.tailAddr && sq.dbAddr && sq.wqeCntAddr &&
            sq.baseBkShift == 6u && cq.tailAddr && cq.dbAddr && cq.baseBkShift < 32u &&
            (1u << cq.baseBkShift) >= sizeof(TileXR::UDMACqeCtx)) {
            out_compact->sq_ctx = sq_addr;
            out_compact->cq_ctx = cq_addr;
            out_compact->sq_buf_addr = sq.bufAddr;
            out_compact->sq_head_addr = sq.headAddr;
            out_compact->sq_tail_addr = sq.tailAddr;
            out_compact->sq_wqe_cnt_addr = sq.wqeCntAddr;
            out_compact->cq_buf_addr = cq.bufAddr;
            out_compact->cq_tail_addr = cq.tailAddr;
            out_compact->local_token_hi = static_cast<uint64_t>(sq.localTokenId) << 32u;
            out_compact->sq_depth = sq.depth;
            out_compact->cq_depth = cq.depth;
            out_compact->magic = d::kDispatchTileXRCompactMagic;
        }
    };

    std::vector<d::DispatchTileXRPeerCacheEntry> h_net_cache(static_cast<size_t>(N_D) * p::kMaxRanks,
                                                             d::DispatchTileXRPeerCacheEntry{});
    std::vector<d::DispatchTileXRPeerCacheEntry> h_mesh_cache(p::kMaxRanks, d::DispatchTileXRPeerCacheEntry{});
    std::vector<d::DispatchTileXRChannel> h_disp_handles;
    std::vector<deep_gemm::tilexr::TileXRChannel> h_comb_handles;
    std::vector<p::CommChannelDesc> descs;
    std::vector<p::CommChannelDesc> c_descs;

    // Remember which indices in `descs` need handle patching after device upload.
    std::vector<std::pair<size_t, size_t>> disp_handle_patch;
    std::vector<std::pair<size_t, size_t>> comb_handle_patch;

    const uint64_t local_ws_base = reinterpret_cast<uintptr_t>(local_reg.base) + kPayloadOffset;
    if (fused) {
        // Fused 32-core Dispatch+Combine (mixed layout below, six keeps the same D indices):
        //   1) descs[0..30]: 31 indexed Split32 Dispatch SQs (16 six-port + 8 two-port + 7 FullMesh)
        //      w=0..7 : sq0=6p CLOS [0..3, 8..11], sq1=2p CLOS [28..31, 24..27]
        //      w=8..14: sq0=6p CLOS [4..7, 12..14], sq1=FullMesh [0..6]
        //      w=15   : sq0=6p CLOS [15]
        //   2) descs[31..]: Combine 16 Send workers (reusing drained 32-QP domain after Dispatch
        //      barrier_5: 12 six-port [0..11] + 4 two-port [24..27], or 16 six-port [0..15] under
        //      --qp-ports six) + Combine S0 Abort (QP 16, six-port, disjoint from all Send QPs).
        std::vector<d::DispatchTileXRPeerCacheEntry> h_sq_cache(
            static_cast<size_t>(d::kSplit32NumSqs) * d::kSplit32Ranks, d::DispatchTileXRPeerCacheEntry{});
        // On one node CLOS SQs are idle, but their descriptors still require a non-self peer.
        const uint32_t rep_clos_peer = (rank + (world == o.local_ranks ? 1u : o.local_ranks)) % world;
        for (uint32_t idx = 0u; idx < d::kSplit32NumSqs; ++idx) {
            const uint32_t w = idx / d::kSplit32MaxSqsPerTx;
            const uint32_t s = idx % d::kSplit32MaxSqsPerTx;
            const bool is_fm = (w >= 8u && s == 1u);
            auto* cache_row = h_sq_cache.data() + static_cast<size_t>(idx) * d::kSplit32Ranks;

            p::CommChannelDesc dd{};
            dd.owner_pool = static_cast<uint32_t>(p::PoolId::kD);
            dd.backend = static_cast<uint32_t>(p::CommBackend::kTileXrUrma);
            dd.direction = static_cast<uint32_t>(p::CommDirection::kDispatchInput);
            dd.owner_worker_id = w;
            dd.device_id = o.effective_device_id();
            dd.domain_id = is_fm ? (o.domain + 1000u) : o.domain;
            dd.explicit_payload_base = 1u;
            dd.local_reg_base = local_ws_base;
            dd.local_reg_bytes = sym_total_bytes;
            dd.local_src_offset = 0u;
            dd.local_src_bytes = sym_total_bytes;
            dd.remote_reg_bytes = sym_total_bytes;
            dd.remote_active_offset = run.regions.d_recv_inbox.offset;
            dd.remote_active_bytes = run.regions.d_recv_inbox.bytes;

            d::DispatchTileXRChannel dch{};
            if (is_fm) {
                const uint32_t fm_lane = w - 8u;
                const uint32_t fm_peer = (rank & ~7u) | (((rank & 7u) + 1u + fm_lane) & 7u);
                const uint32_t fm_qp = fm_peer & 7u;
                const auto& rreg = registry->regions[fm_peer];
                const uint64_t rws = reinterpret_cast<uintptr_t>(rreg.base) + kPayloadOffset;
                const uint64_t mem_idx = static_cast<uint64_t>(fm_peer) * mesh_info.qpNum + fm_qp;
                const auto mem = read_device<TileXR::UDMAMemInfo>(
                    mesh_info.memPtr + mem_idx * sizeof(TileXR::UDMAMemInfo));
                fill_fast_cache_entry(mem, rws, cache_row[fm_peer]);
                dd.peer_rank = fm_peer;
                dd.remote_reg_base = rws;
                dch.info = mesh_info_addr;
                dch.remote_base = rws;
                dch.bytes = sym_total_bytes;
                dch.peer = fm_peer;
                dch.qp = fm_qp;
                dch.magic = d::kDispatchTileXRFastMagic;
                identify_qp(mesh_info, fm_peer, fm_qp, dd.physical_sq_id, dd.physical_cq_id, dd.queue_depth, &dch);
            } else {
                uint32_t qp = 0u;
                if (s == 0u) {
                    if (w < 4u) qp = w;
                    else if (w < 8u) qp = 8u + (w - 4u);
                    else if (w < 12u) qp = 4u + (w - 8u);
                    else qp = 12u + (w - 12u);
                } else {
                    qp = (w < 4u) ? (28u + w) : (24u + (w - 4u));
                }
                for (uint32_t peer = 0u; peer < world; ++peer) {
                    if (peer == rank || (peer / o.local_ranks == o.node_rank)) continue;
                    const auto& rreg = registry->regions[peer];
                    const uint64_t rws = reinterpret_cast<uintptr_t>(rreg.base) + kPayloadOffset;
                    const uint64_t mem_idx = static_cast<uint64_t>(peer) * info.qpNum + qp;
                    const auto mem = read_device<TileXR::UDMAMemInfo>(
                        info.memPtr + mem_idx * sizeof(TileXR::UDMAMemInfo));
                    fill_fast_cache_entry(mem, rws, cache_row[peer]);
                }
                const uint64_t rep_rws =
                    reinterpret_cast<uintptr_t>(registry->regions[rep_clos_peer].base) + kPayloadOffset;
                dd.peer_rank = rep_clos_peer;
                dd.remote_reg_base = rep_rws;
                dch.info = info_addr;
                dch.remote_base = rep_rws;
                dch.bytes = sym_total_bytes;
                dch.peer = rep_clos_peer;
                dch.qp = qp;
                dch.magic = d::kDispatchTileXRFastMagic;
                identify_qp(info, rep_clos_peer, qp, dd.physical_sq_id, dd.physical_cq_id, dd.queue_depth, &dch);
            }
            const size_t h_idx = h_disp_handles.size();
            h_disp_handles.push_back(dch);
            disp_handle_patch.emplace_back(descs.size(), h_idx);
            descs.push_back(dd);
        }

        // Upload 31-SQ peer cache and pre-populate Split32TxStaticTable in d_send_staging.
        rt.dispatch_net_cache.allocate(h_sq_cache.size() * sizeof(h_sq_cache[0]));
        rt.dispatch_net_cache.upload(h_sq_cache.data(), rt.dispatch_net_cache.bytes);
        for (uint32_t idx = 0u; idx < d::kSplit32NumSqs; ++idx) {
            h_disp_handles[idx].peer_cache =
                rt.dispatch_net_cache.address() +
                static_cast<uint64_t>(idx) * d::kSplit32Ranks * sizeof(d::DispatchTileXRPeerCacheEntry);
        }
        const auto s32_layout = d::compute_private_layout(
            run.shape, false, 0u, 0u, 0u, d::kDefaultPayloadBatchRows, 0u, p::kMaxAIVCores, true);
        require(s32_layout.ok && run.regions.d_send_staging.bytes >= s32_layout.send_staging_total_bytes,
                "Split32 d_send_staging too small for static route table");
        std::vector<d::Split32TxStaticTable> h_static(d::kSplit32TxWorkers);
        d::populate_split32_tx_static_tables(
            h_static.data(), d::send_order_mode(run), world, o.local_experts, rank, h_sq_cache.data());
        acl_check(aclrtMemcpy(
                      reinterpret_cast<void*>(static_cast<uintptr_t>(
                          run.workspace_base + run.regions.d_send_staging.offset +
                          s32_layout.static_route_table_off)),
                      h_static.size() * sizeof(d::Split32TxStaticTable),
                      h_static.data(), h_static.size() * sizeof(d::Split32TxStaticTable),
                      ACL_MEMCPY_HOST_TO_DEVICE),
                  "upload Split32TxStaticTable");

        // Combine kFusedCombineSendWorkers Send workers (3:1 six-port:two-port when auto;
        // 16S -> 12 six-port [0..11] + 4 two-port [24..27], 8S -> 6 six-port [0..5] + 2 two-port [24..25])
        // + 1 Abort (S0, QP 16) sequentially reusing drained 32-QP domain.
        // Under --combine-intra mesh, workers 8..14 additionally reuse Dispatch's 7 drained
        // intra-node FullMesh QPs (mesh_info, domain + 1000) 1:1 for same-node peers.
        const std::string c_intra = o.effective_combine_intra();
        if (c_intra == "mesh") {
            require(senders >= 15u && o.local_ranks == 8u,
                    "--combine-intra mesh requires >=15 Combine senders and local_ranks=8");
            run.flags |= p::kFlagCombineFullmesh7x1;
        }
        const uint32_t c_six = plan.c_six;
        const uint32_t c_abort_qp = 16u;  // six-port, disjoint from [0..15] and [24..27]
        auto combine_fused_qp = [&](uint32_t entry) -> uint32_t {
            const uint32_t slot = (entry + rank) % senders;
            return (slot < c_six) ? slot : (24u + (slot - c_six));
        };
        for (uint32_t peer = 0u; peer < world; ++peer) {
            if (peer == rank) continue;
            const bool same_node_peer = (peer / o.local_ranks == o.node_rank);
            const bool use_mte = same_node_peer && (c_intra == "mte");
            const bool use_fm_peer = same_node_peer && (c_intra == "mesh");
            const uint32_t fm_owner = use_fm_peer ? c::fullmesh_owner_for_peer(rank, peer) : p::kNone;
            const uint32_t fm_qp = peer & 7u;
            const auto& remote_reg = registry->regions[peer];
            const uint64_t remote_raw_mte = reinterpret_cast<uintptr_t>(args.peerMems[peer]);
            const uint64_t remote_raw_urma = reinterpret_cast<uintptr_t>(remote_reg.base);
            if (use_mte) {
                require(args.peerMems[peer] != nullptr, "missing same-host IPC mapping for peer " + std::to_string(peer));
            }
            for (uint32_t entry = 0u; entry <= senders; ++entry) {
                const bool is_abort = (entry == senders);
                const bool use_mesh_qp = !is_abort && use_fm_peer && (entry == fm_owner);
                const uint32_t qp = is_abort ? c_abort_qp : (use_mesh_qp ? fm_qp : combine_fused_qp(entry));
                p::CommChannelDesc cd{};
                cd.owner_pool = static_cast<uint32_t>(p::PoolId::kC);
                cd.backend = static_cast<uint32_t>(use_mte ? p::CommBackend::kMte : p::CommBackend::kTileXrUrma);
                cd.direction = static_cast<uint32_t>(is_abort ? p::CommDirection::kAbortControl
                                                              : p::CommDirection::kCombineReturn);
                cd.owner_worker_id = is_abort ? 0u : entry;
                cd.peer_rank = peer;
                cd.device_id = o.effective_device_id();
                cd.domain_id = use_mesh_qp ? (o.domain + 1000u) : o.domain;
                cd.explicit_payload_base = 1u;
                cd.local_reg_base = reinterpret_cast<uintptr_t>(local_reg.base);
                cd.local_reg_bytes = local_reg.bytes;
                cd.local_src_offset = kPayloadOffset;
                cd.local_src_bytes = run.workspace_bytes;
                cd.remote_reg_base = use_mte ? remote_raw_mte : remote_raw_urma;
                cd.remote_reg_bytes = remote_reg.bytes;
                cd.remote_active_offset = kPayloadOffset + run.regions.return_buf.offset;
                cd.remote_active_bytes = run.regions.return_buf.bytes;
                const auto& ctrl_reg = is_abort ? run.regions.peer_abort : run.regions.c_return_ctrl;
                cd.remote_ctrl_offset = kPayloadOffset + ctrl_reg.offset;
                cd.remote_ctrl_bytes = ctrl_reg.bytes;
                uint64_t handle_info_addr = info_addr;
                if (!use_mte) {
                    const TileXR::UDMAInfo& uinfo = use_mesh_qp ? mesh_info : info;
                    handle_info_addr = use_mesh_qp ? mesh_info_addr : info_addr;
                    const uint64_t mem_idx = static_cast<uint64_t>(peer) * uinfo.qpNum + qp;
                    const auto mem = read_device<TileXR::UDMAMemInfo>(
                        uinfo.memPtr + mem_idx * sizeof(TileXR::UDMAMemInfo));
                    require(mem.addr == cd.remote_reg_base && mem.len >= remote_reg.bytes && mem.eidAddr != 0u,
                            "Combine UDMA target mapping differs from registration");
                    identify_qp(uinfo, peer, qp, cd.physical_sq_id, cd.physical_cq_id, cd.queue_depth);
                }
                const size_t h_idx = h_comb_handles.size();
                h_comb_handles.push_back({handle_info_addr, cd.remote_reg_base + kPayloadOffset, run.workspace_bytes, peer, qp});
                comb_handle_patch.emplace_back(c_descs.size(), h_idx);
                c_descs.push_back(cd);
            }
        }

        const size_t d_desc_count = descs.size();
        descs.insert(descs.end(), c_descs.begin(), c_descs.end());
        for (auto& patch : comb_handle_patch) patch.first += d_desc_count;
        rt.dispatch_handles.allocate(h_disp_handles.size() * sizeof(h_disp_handles[0]));
        rt.dispatch_handles.upload(h_disp_handles.data(), rt.dispatch_handles.bytes);
        for (const auto& [desc_idx, h_idx] : disp_handle_patch) {
            descs[desc_idx].channel_handle = rt.dispatch_handles.address() + h_idx * sizeof(h_disp_handles[0]);
        }
        rt.combine_handles.allocate(h_comb_handles.size() * sizeof(h_comb_handles[0]));
        rt.combine_handles.upload(h_comb_handles.data(), rt.combine_handles.bytes);
        for (const auto& [desc_idx, h_idx] : comb_handle_patch) {
            descs[desc_idx].channel_handle = rt.combine_handles.address() + h_idx * sizeof(h_comb_handles[0]);
        }
        rt.comm_descs.allocate(descs.size() * sizeof(descs[0]));
        rt.comm_descs.upload(descs.data(), rt.comm_descs.bytes);
        return descs;
    }

    // Independent pools cannot share queues, even across different phases.
    const uint32_t d_six = plan.d_six, d_two = plan.d_two, c_six = plan.c_six;
    const uint32_t six_port_qps = plan.six_port_qps;
    const uint32_t d_abort_qp = d_six + c_six;
    const uint32_t c_abort_qp = d_six + c_six + 1u;
    require(c_abort_qp < six_port_qps, "shared QP 6+2 partition overflow");
    auto dispatch_shared_qp = [&](uint32_t w) -> uint32_t {
        const uint32_t slot = (w + rank) % N_D;
        return (slot < d_six) ? slot : (six_port_qps + (slot - d_six));
    };
    auto combine_shared_qp = [&](uint32_t entry) -> uint32_t {
        const uint32_t slot = (entry + rank) % senders;
        return (slot < c_six) ? (d_six + slot) : (six_port_qps + d_two + (slot - c_six));
    };

    for (uint32_t peer = 0u; peer < world; ++peer) {
        if (peer == rank) continue;
        const bool same_node = !o.force_urma && (peer / o.local_ranks == o.node_rank);
        const auto& remote_reg = registry->regions[peer];
        require(remote_reg.base != nullptr && c::contains(remote_reg.bytes, kPayloadOffset, sym_total_bytes),
                "peer registration does not cover symmetric workspace");
        if (same_node) {
            require(args.peerMems[peer] != nullptr, "missing same-host IPC mapping for peer " + std::to_string(peer));
        }

        const uint64_t remote_raw_mte = reinterpret_cast<uintptr_t>(args.peerMems[peer]);
        const uint64_t remote_raw_urma = reinterpret_cast<uintptr_t>(remote_reg.base);
        const uint64_t remote_ws_mte = remote_raw_mte ? (remote_raw_mte + kPayloadOffset) : 0u;
        const uint64_t remote_ws_urma = remote_raw_urma + kPayloadOffset;

        // ---------------------------------------------------------------------
        // 1. Pool D: kDispatchInput + kAbortControl
        // ---------------------------------------------------------------------
        const uint32_t d_worker = peer % N_D;
        const bool d_uses_urma = !same_node || intra_node_urma;

        p::CommChannelDesc dd{};
        dd.owner_pool = static_cast<uint32_t>(p::PoolId::kD);
        dd.direction = static_cast<uint32_t>(p::CommDirection::kDispatchInput);
        dd.peer_rank = peer;
        dd.owner_worker_id = d_worker;
        dd.device_id = o.effective_device_id();
        dd.domain_id = (same_node && intra_node_urma) ? (o.domain + 1000u) : o.domain;
        dd.explicit_payload_base = 1u;
        dd.local_reg_base = local_ws_base;
        dd.local_reg_bytes = sym_total_bytes;
        dd.local_src_offset = 0u;
        dd.local_src_bytes = sym_total_bytes;
        dd.remote_reg_bytes = sym_total_bytes;
        dd.remote_active_offset = run.regions.d_recv_inbox.offset;
        dd.remote_active_bytes = run.regions.d_recv_inbox.bytes;

        if (d_uses_urma) {
            dd.backend = static_cast<uint32_t>(p::CommBackend::kTileXrUrma);
            dd.remote_reg_base = remote_ws_urma;
            const bool use_mesh = same_node && intra_node_urma;
            const TileXR::UDMAInfo& uinfo = use_mesh ? mesh_info : info;
            const uint64_t uinfo_addr = use_mesh ? mesh_info_addr : info_addr;
            const uint32_t qp = use_mesh ? (peer % o.local_ranks) : dispatch_shared_qp(d_worker);

            const uint64_t mem_idx = static_cast<uint64_t>(peer) * uinfo.qpNum + qp;
            const auto mem = read_device<TileXR::UDMAMemInfo>(uinfo.memPtr + mem_idx * sizeof(TileXR::UDMAMemInfo));
            require(mem.addr == remote_raw_urma && mem.len >= remote_reg.bytes && mem.eidAddr != 0u,
                    "Dispatch UDMA mem mapping differs from registration");
            if (use_mesh) {
                fill_fast_cache_entry(mem, remote_ws_urma, h_mesh_cache[peer]);
            } else {
                fill_fast_cache_entry(mem, remote_ws_urma, h_net_cache[static_cast<size_t>(d_worker) * p::kMaxRanks + peer]);
            }
            d::DispatchTileXRChannel dch{};
            dch.info = uinfo_addr;
            dch.remote_base = remote_ws_urma;
            dch.bytes = sym_total_bytes;
            dch.peer = peer;
            dch.qp = qp;
            dch.peer_cache = 0u;  // patched once d_net_cache / d_mesh_cache are uploaded
            dch.magic = d::kDispatchTileXRFastMagic;
            identify_qp(uinfo, peer, qp, dd.physical_sq_id, dd.physical_cq_id, dd.queue_depth, &dch);
            const size_t h_idx = h_disp_handles.size();
            h_disp_handles.push_back(dch);
            disp_handle_patch.emplace_back(descs.size(), h_idx);
        } else {
            dd.backend = static_cast<uint32_t>(p::CommBackend::kMte);
            dd.remote_reg_base = remote_ws_mte;
        }
        descs.push_back(dd);

        // Pool D kAbortControl: MTE if peerMems mapped (also enables kFlagUrmaPeerMemMeta), else URMA QP `d_abort_qp`.
        p::CommChannelDesc da{};
        da.owner_pool = static_cast<uint32_t>(p::PoolId::kD);
        da.direction = static_cast<uint32_t>(p::CommDirection::kAbortControl);
        da.peer_rank = peer;
        da.device_id = o.effective_device_id();
        da.domain_id = o.domain;
        da.explicit_payload_base = 1u;
        da.local_reg_base = local_ws_base;
        da.local_reg_bytes = sym_total_bytes;
        da.local_src_offset = 0u;
        da.local_src_bytes = sym_total_bytes;
        da.remote_reg_bytes = sym_total_bytes;
        da.remote_ctrl_offset = run.regions.peer_abort.offset;
        da.remote_ctrl_bytes = run.regions.peer_abort.bytes;
        if (same_node || all_peers_mapped) {
            da.backend = static_cast<uint32_t>(p::CommBackend::kMte);
            da.owner_worker_id = d_worker;
            da.remote_reg_base = remote_ws_mte;
        } else {
            da.backend = static_cast<uint32_t>(p::CommBackend::kTileXrUrma);
            da.owner_worker_id = 0u;
            da.remote_reg_base = remote_ws_urma;
            identify_qp(info, peer, d_abort_qp, da.physical_sq_id, da.physical_cq_id, da.queue_depth);
            d::DispatchTileXRChannel dch{};
            dch.info = info_addr;
            dch.remote_base = remote_ws_urma;
            dch.bytes = sym_total_bytes;
            dch.peer = peer;
            dch.qp = d_abort_qp;
            dch.peer_cache = 0u;
            dch.magic = 0u;
            const size_t h_idx = h_disp_handles.size();
            h_disp_handles.push_back(dch);
            disp_handle_patch.emplace_back(descs.size(), h_idx);
        }
        descs.push_back(da);

        // ---------------------------------------------------------------------
        // 2. Pool C: kCombineReturn (senders workers) + kAbortControl (S0)
        // ---------------------------------------------------------------------
        for (uint32_t entry = 0u; entry <= senders; ++entry) {
            const bool is_abort = (entry == senders);
            const uint32_t qp = is_abort ? c_abort_qp : combine_shared_qp(entry);
            p::CommChannelDesc cd{};
            cd.owner_pool = static_cast<uint32_t>(p::PoolId::kC);
            cd.backend = static_cast<uint32_t>(same_node ? p::CommBackend::kMte : p::CommBackend::kTileXrUrma);
            cd.direction = static_cast<uint32_t>(is_abort ? p::CommDirection::kAbortControl
                                                          : p::CommDirection::kCombineReturn);
            cd.owner_worker_id = is_abort ? 0u : entry;
            cd.peer_rank = peer;
            cd.device_id = o.effective_device_id();
            cd.domain_id = o.domain;
            cd.explicit_payload_base = 1u;
            cd.local_reg_base = reinterpret_cast<uintptr_t>(local_reg.base);
            cd.local_reg_bytes = local_reg.bytes;
            cd.local_src_offset = kPayloadOffset;
            cd.local_src_bytes = run.workspace_bytes;
            cd.remote_reg_base = same_node ? remote_raw_mte : remote_raw_urma;
            cd.remote_reg_bytes = remote_reg.bytes;
            cd.remote_active_offset = kPayloadOffset + run.regions.return_buf.offset;
            cd.remote_active_bytes = run.regions.return_buf.bytes;
            const auto& ctrl_reg = is_abort ? run.regions.peer_abort : run.regions.c_return_ctrl;
            cd.remote_ctrl_offset = kPayloadOffset + ctrl_reg.offset;
            cd.remote_ctrl_bytes = ctrl_reg.bytes;

            if (!same_node) {
                const uint64_t mem_idx = static_cast<uint64_t>(peer) * info.qpNum + qp;
                const auto mem = read_device<TileXR::UDMAMemInfo>(info.memPtr + mem_idx * sizeof(TileXR::UDMAMemInfo));
                require(mem.addr == cd.remote_reg_base && mem.len >= remote_reg.bytes && mem.eidAddr != 0u,
                        "Combine UDMA target mapping differs from registration");
                identify_qp(info, peer, qp, cd.physical_sq_id, cd.physical_cq_id, cd.queue_depth);
            }
            const size_t h_idx = h_comb_handles.size();
            h_comb_handles.push_back({info_addr, cd.remote_reg_base + kPayloadOffset, run.workspace_bytes, peer, qp});
            comb_handle_patch.emplace_back(c_descs.size(), h_idx);
            c_descs.push_back(cd);
        }
    }

    // Keep all Pool D channels contiguous at the front so Dispatch MTE2 peer-table
    // init finishes in a single 16 KiB tile without scanning Pool C channels.
    const size_t d_desc_count = descs.size();
    descs.insert(descs.end(), c_descs.begin(), c_descs.end());
    for (auto& patch : comb_handle_patch) patch.first += d_desc_count;

    // Upload peer caches & channel handles to device and patch pointers.
    if (any_urma_dispatch) {
        rt.dispatch_net_cache.allocate(h_net_cache.size() * sizeof(h_net_cache[0]));
        rt.dispatch_net_cache.upload(h_net_cache.data(), rt.dispatch_net_cache.bytes);
        if (intra_node_urma && o.local_ranks > 1u) {
            rt.dispatch_mesh_cache.allocate(h_mesh_cache.size() * sizeof(h_mesh_cache[0]));
            rt.dispatch_mesh_cache.upload(h_mesh_cache.data(), rt.dispatch_mesh_cache.bytes);
        }
        for (auto& dch : h_disp_handles) {
            if (dch.magic != d::kDispatchTileXRFastMagic &&
                dch.magic != d::kDispatchTileXRCompactMagic) continue;
            const bool use_mesh = (dch.info == mesh_info_addr && mesh_info_addr != 0u);
            if (use_mesh) {
                dch.peer_cache = rt.dispatch_mesh_cache.address();
            } else {
                const uint32_t w_idx = dch.peer % N_D;
                dch.peer_cache = rt.dispatch_net_cache.address() +
                                 static_cast<uint64_t>(w_idx) * p::kMaxRanks * sizeof(d::DispatchTileXRPeerCacheEntry);
            }
        }
    }

    if (!h_disp_handles.empty()) {
        rt.dispatch_handles.allocate(h_disp_handles.size() * sizeof(h_disp_handles[0]));
        rt.dispatch_handles.upload(h_disp_handles.data(), rt.dispatch_handles.bytes);
        for (const auto& [desc_idx, h_idx] : disp_handle_patch) {
            descs[desc_idx].channel_handle = rt.dispatch_handles.address() + h_idx * sizeof(h_disp_handles[0]);
        }
    }
    if (!h_comb_handles.empty()) {
        rt.combine_handles.allocate(h_comb_handles.size() * sizeof(h_comb_handles[0]));
        rt.combine_handles.upload(h_comb_handles.data(), rt.combine_handles.bytes);
        for (const auto& [desc_idx, h_idx] : comb_handle_patch) {
            descs[desc_idx].channel_handle = rt.combine_handles.address() + h_idx * sizeof(h_comb_handles[0]);
        }
    }
    if (!descs.empty()) {
        rt.comm_descs.allocate(descs.size() * sizeof(descs[0]));
        rt.comm_descs.upload(descs.data(), rt.comm_descs.bytes);
    }
    return descs;
}

void check_five_pool_completion(
    const Runtime& runtime, const p::RunConfig& run, uint32_t epoch
) {
    const uint64_t ws_base = run.workspace_base;
    const auto& rt = run.regions;
    const uint32_t world = run.shape.num_ranks;
    const uint32_t rank = run.shape.rank;
    auto read_sig = [&](const p::RegionEntry& reg, uint32_t idx = 0u) -> uint32_t {
        return read_device<uint32_t>(ws_base + reg.offset + static_cast<uint64_t>(idx) * p::kSignalStrideBytes);
    };
    const uint32_t de = read_sig(rt.d_end);
    const uint32_t we = read_sig(rt.w_end);
    const uint32_t se = read_sig(rt.s_end);
    const uint32_t ge = read_sig(rt.g_end);
    const uint32_t ce = read_sig(rt.c_end);
    bool any_abort = false;
    for (uint32_t pid = 0u; pid < p::kNumPools; ++pid) {
        if (read_sig(rt.abort_slots, pid) == epoch) any_abort = true;
    }
    bool any_peer_abort = false;
    for (uint32_t r = 0u; r < world; ++r) {
        if (read_sig(rt.peer_abort, r) == epoch) {
            any_peer_abort = true;
            break;
        }
    }
    if (de != epoch || we != epoch || se != epoch || ge != epoch || ce != epoch || any_abort || any_peer_abort) {
        std::string diag;
        char buf[512];
        const uint32_t rr = read_sig(rt.route_ready);
        const uint32_t nb = read_sig(rt.nblocks);
        const uint32_t lstop = read_sig(rt.local_stop);
        std::snprintf(buf, sizeof(buf),
                      "rank %u epoch %u incomplete End signals: D=%u W=%u S=%u G=%u C=%u rr=%u nb=%u lstop=%u",
                      rank, epoch, de, we, se, ge, ce, rr, nb, lstop);
        diag += buf;

        // Abort slots & pool error slots
        diag += " aborts=[";
        for (uint32_t pid = 0u; pid < p::kNumPools; ++pid) {
            if (pid) diag += ",";
            diag += std::to_string(read_sig(rt.abort_slots, pid));
        }
        diag += "]";

        uint32_t pa_cnt = 0u;
        int32_t pa_first = -1;
        for (uint32_t r = 0u; r < world; ++r) {
            if (read_sig(rt.peer_abort, r) == epoch) {
                if (pa_first < 0) pa_first = static_cast<int32_t>(r);
                ++pa_cnt;
            }
        }
        if (pa_cnt > 0u) {
            diag += " peer_abort_cnt=" + std::to_string(pa_cnt) + "(first=" + std::to_string(pa_first) + ")";
        }

        for (uint32_t pid = 0u; pid < p::kNumPools; ++pid) {
            const auto es = read_device<p::ErrorSlot>(
                ws_base + rt.error_slots.offset + static_cast<uint64_t>(pid) * p::kErrorStrideBytes);
            if (es.record.epoch == epoch || es.record.code != 0u) {
                std::snprintf(buf, sizeof(buf),
                              " errP%u=(ep=%u,code=%u,kind=%u,obj=%u,exp=%u,obs=%u,or=%u,op=%u)",
                              pid, es.record.epoch, es.record.code, es.record.object_kind,
                              es.record.object_id, es.record.expected, es.record.observed,
                              es.record.origin_rank, es.record.origin_pool);
                diag += buf;
            }
        }

        // Dispatch ctrl_scalars & worker errors (Split32 or legacy)
        const bool split32 = d::is_split32_16tx16rx(run);
        const auto dl = d::compute_private_layout(
            run.shape, d::is_compact_return_id(run), 0u, 0u, 0u,
            d::kDefaultPayloadBatchRows, 0u, p::kMaxAIVCores, split32);
        if (dl.ok) {
            auto rctrl = [&](d::CtrlScalarId cid) -> uint32_t {
                return read_device<uint32_t>(ws_base + rt.d_send_staging.offset + dl.ctrl_scalars_off +
                                             static_cast<uint64_t>(cid) * p::kSignalStrideBytes);
            };
            std::snprintf(buf, sizeof(buf),
                          " d_ctrl(nextB=%u,rDone=%u,b5=%u,cpPend=%u,errClm=%u)",
                          rctrl(d::kCtrlNextBlockB), rctrl(d::kCtrlRouteDoneCount),
                          rctrl(d::kCtrlBarrier5DoneCount), rctrl(d::kCtrlCopyBlocksPending),
                          rctrl(d::kCtrlErrorClaimed));
            diag += buf;
            const uint32_t nw = run.pool_map.pool_size[static_cast<uint32_t>(p::PoolId::kD)];
            for (uint32_t w = 0u; w < nw; ++w) {
                const auto wes = read_device<p::ErrorSlot>(
                    ws_base + rt.d_send_staging.offset + dl.worker_errors_off +
                    static_cast<uint64_t>(w) * p::kErrorStrideBytes);
                if (wes.record.epoch == epoch) {
                    std::snprintf(buf, sizeof(buf),
                                  " dW%uErr=(c=%u,k=%u,o=%u,e=%u,v=%u)",
                                  w, wes.record.code, wes.record.object_kind,
                                  wes.record.object_id, wes.record.expected, wes.record.observed);
                    diag += buf;
                }
            }
        }

        // Combine private progress & worker errors
        const uint32_t eff_c = c::full5_combine_total_workers(run);
        const auto cg = c::groups(eff_c, run.flags);
        const auto cp = c::private_layout(run.shape.num_block_slots, eff_c, world, run.flags);
        auto rcp = [&](uint64_t idx) -> uint32_t {
            return read_device<uint32_t>(ws_base + rt.c_private_progress.offset + idx * p::kSignalStrideBytes);
        };
        uint32_t dd_cnt = 0u, nd_cnt = 0u, rd_cnt = 0u;
        for (uint32_t i = 0u; i < cg.send; ++i) {
            if (rcp(cp.data_done + i) == epoch) ++dd_cnt;
            if (rcp(cp.notify_done + i) == epoch) ++nd_cnt;
        }
        const uint32_t rcnt = c::reduce_workers(eff_c);
        for (uint32_t i = 0u; i < rcnt; ++i) {
            if (rcp(cp.reduce_done + i) == epoch) ++rd_cnt;
        }
        uint32_t rr_cnt = 0u;
        for (uint32_t r = 0u; r < world; ++r) {
            if (read_sig(rt.c_return_ctrl, r) == epoch) ++rr_cnt;
        }
        std::snprintf(buf, sizeof(buf),
                      " c_prog(dd=%u/%u,nd=%u/%u,rd=%u/%u,rctrl=%u/%u,anyErr=%u,pStop=%u,allR=%u)",
                      dd_cnt, cg.send, nd_cnt, cg.send, rd_cnt, rcnt, rr_cnt, world,
                      rcp(cp.any_error), rcp(cp.pool_stop), rcp(cp.all_rank_ready));
        diag += buf;
        for (uint32_t w = 0u; w < eff_c; ++w) {
            const auto cer = read_device<p::ErrorRecord>(
                ws_base + rt.c_private_progress.offset + (cp.errors + w) * p::kSignalStrideBytes);
            if (cer.epoch == epoch) {
                std::snprintf(buf, sizeof(buf),
                              " cW%uErr=(c=%u,k=%u,o=%u,e=%u,v=%u)",
                              w, cer.code, cer.object_kind, cer.object_id, cer.expected, cer.observed);
                diag += buf;
            }
        }

        // Inspect Shared QP SQ/CQ head/tail (especially non-drained or near/past 16384 wrap!)
        if (runtime.args != nullptr && runtime.args->udmaInfoPtr != nullptr && world > 1u) {
            const auto info = read_device<TileXR::UDMAInfo>(reinterpret_cast<uintptr_t>(runtime.args->udmaInfoPtr));
            const uint32_t rep_peer = (rank + runtime.opt.local_ranks) % world;
            std::string qp_diag;
            for (uint32_t qp = 0u; qp < info.qpNum && qp < kSharedQps; ++qp) {
                const uint64_t idx = static_cast<uint64_t>(rep_peer) * info.qpNum + qp;
                const auto sq = read_device<TileXR::UDMAWQCtx>(info.sqPtr + idx * sizeof(TileXR::UDMAWQCtx));
                const auto cq = read_device<TileXR::UDMACQCtx>(info.scqPtr + idx * sizeof(TileXR::UDMACQCtx));
                const uint32_t h = read_device<uint32_t>(sq.headAddr);
                const uint32_t t = read_device<uint32_t>(sq.tailAddr);
                const uint32_t wc = read_device<uint32_t>(sq.wqeCntAddr);
                const uint32_t ct = read_device<uint32_t>(cq.tailAddr);
                if (h != t || wc != ct || qp == 0u || qp == 8u || qp == 24u) {
                    std::snprintf(buf, sizeof(buf), " q%u(h=%u,t=%u,wc=%u,ct=%u)", qp, h, t, wc, ct);
                    qp_diag += buf;
                }
            }
            if (!qp_diag.empty()) diag += " QPs:" + qp_diag;
        }
        throw std::runtime_error(diag);
    }
}

void reset_workspace_for_epoch(
    Runtime& rt, const p::RunConfig& host_run, uint32_t epoch,
    std::vector<uint8_t>& c_priv_img, std::vector<uint8_t>& c_stage_img
) {
    const auto& regs = host_run.regions;
    uint8_t* ws_dev = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(host_run.workspace_base));
    acl_check(aclrtMemsetAsync(ws_dev + regs.local_signal_zero_begin, regs.local_signal_zero_bytes, 0,
                               regs.local_signal_zero_bytes, rt.stream),
              "zero local signals");

    // Pre-build Combine's per-worker peer channel index on host (tiny ~16 KiB) + epoch staging words.
    p::RunConfig temp = host_run;
    temp.epoch = epoch;
    const uint32_t eff_c = c::effective_pool_size(temp);
    const uint32_t n_send = c::groups(eff_c, temp.flags).send;
    std::fill(c_stage_img.begin(), c_stage_img.end(), 0u);
    for (uint32_t i = 0u; i < n_send; ++i) {
        uint32_t* slot = reinterpret_cast<uint32_t*>(c_stage_img.data() + static_cast<size_t>(i) * p::kSignalStrideBytes);
        *slot = epoch;
    }
    acl_check(aclrtMemcpyAsync(ws_dev + regs.c_send_staging.offset, regs.c_send_staging.bytes,
                               c_stage_img.data(), c_stage_img.size(), ACL_MEMCPY_HOST_TO_DEVICE, rt.stream),
              "upload c_send_staging");

    // Build c_private_progress in a minimal host buffer using offset shift.
    std::fill(c_priv_img.begin(), c_priv_img.end(), 0u);
    if (temp.num_comm_channels > 0u) {
        p::RunConfig fake = temp;
        fake.regions.c_private_progress.offset = 0u;
        c::prepare_host_channels(fake, c_priv_img.data(), c::full5_combine_total_workers(temp));
    }
    acl_check(aclrtMemcpyAsync(ws_dev + regs.c_private_progress.offset, regs.c_private_progress.bytes,
                               c_priv_img.data(), c_priv_img.size(), ACL_MEMCPY_HOST_TO_DEVICE, rt.stream),
              "upload c_private_progress");
}

void execute(Runtime& rt, const Full5Options& o) {
    rt.initialize(o);

    const uint32_t world = o.world();
    const uint32_t rank = o.rank();
    const uint32_t T = o.effective_tokens_for(rank);
    const uint32_t Tmax = o.effective_tmax();
    const uint32_t B = o.effective_block_slots();
    const uint32_t E = world * o.local_experts;

    // Cross-rank launch contract check before interpreting any remote regions.
    const auto contract = std::to_array<uint64_t>({
        o.nnodes, o.local_ranks, o.tokens, Tmax, o.local_experts, o.topk, o.shared, o.hidden,
        o.intermediate, B, o.ng, o.nw, o.nd, o.ns, o.nc, o.verify, o.warmup, o.iterations,
        o.clock_align, o.cold_l2, o.profile, uint64_t{o.fp32}, uint64_t{o.rms},
        uint64_t{o.qp_ports == "six"}, uint64_t{o.qp_ports == "mixed"}, o.split32, o.rank_cq, o.shared_fixpipe_atomic,
        o.gmm_tail_flush, o.combine_prebuild, o.combine_ro_noso,
        o.combine_reduce_safe, o.combine_fast_send, o.combine_fast_finish, o.combine_ready_ring,
        o.wsg_unified, o.w_pace_cyc, o.s_pace_cyc, o.w_pace_flags, o.act_ring_slots,
        o.gmm_opt, o.encode_w_rotate_flags(), o.early_w_reduce, o.send_early_reduce,
        uint64_t{o.shared_emit == "swiglu"}, uint64_t{o.route == "empty-last"},
        uint64_t{o.send_order == "flat"}, uint64_t{o.send_order == "in_first"},
        uint64_t{o.intra_node == "auto"}, uint64_t{o.intra_node == "urma"}, uint64_t{o.force_urma},
        uint64_t{o.effective_combine_intra() == "clos"}, uint64_t{o.effective_combine_intra() == "mesh"},
        uint64_t{o.batch_metadata == "auto"}, uint64_t{o.batch_metadata == "1"},
        uint64_t{o.clock_align_mode == "each"}, o.clock_align_lead_us, p::kBlockM, p::kBlockN});
    for (const auto& peer : rt.gather(contract)) {
        require(peer == contract, "rank configuration mismatch across cluster");
    }

    p::RunConfig run{};
    run.protocol_version = p::kProtocolVersion;
    run.epoch = 1u;
    run.shape.num_ranks = world;
    run.shape.rank = rank;
    run.shape.num_experts = E;
    run.shape.num_shared_experts = o.shared;
    run.shape.num_tokens = T;
    run.shape.num_max_tokens_per_rank = Tmax;
    run.shape.num_topk = o.topk;
    run.shape.hidden = o.hidden;
    run.shape.intermediate_hidden = o.intermediate;
    run.shape.num_block_slots = B;
    const bool fused = o.fused_dc32();
    const bool balanced_dc32 = fused && ((o.gmm_opt & 65536u) != 0u);
    run.pool_map = make_full5_pool_map(o.ng, o.nw, o.nd, o.ns, o.nc, fused, balanced_dc32);
    if (fused) run.flags |= p::kFlagFusedDispatchCombine32;
    run.flags |= o.encode_w_rotate_flags();
    run.output_is_fp32 = o.fp32 ? 1u : 0u;
    run.enable_rms_norm = o.rms ? 1u : 0u;
    run.rms_eps = 1e-5f;
    run.activation_clamp = 7.0f;
    run.gmm_deferred_fix_publish = (o.gmm_opt & 1u) ? 1u : 0u;
    run.gmm_dynamic_l2_evict = (o.gmm_opt & 2u) ? 1u : 0u;
    run.reserved = o.gmm_opt & ~3u;
    const uint32_t total_c_for_flags = c::full5_combine_total_workers(run);
    if (o.shared_fixpipe_atomic != 0u &&
        c::shared_atomic_y_eligible(run, total_c_for_flags)) {
        run.flags |= p::kFlagGmmDirectSharedAtomicY;
    }
    if (o.early_w_reduce != 0u &&
        (run.flags & p::kFlagGmmDirectSharedAtomicY) != 0u) {
        run.flags |= p::kFlagEarlyPoolWReduce;
    }
    if (o.send_early_reduce != 0u &&
        c::sentinel_reduce_eligible(run, total_c_for_flags)) {
        run.flags |= p::kFlagCombineSendEarlyReduce;
    }
    if (o.gmm_tail_flush != 0u) {
        run.flags |= p::kFlagGmmTailFlushOnShared;
    }
    if (o.combine_prebuild != 0u) {
        run.flags |= p::kFlagCombinePrebuildWqe;
    }
    if (o.combine_ro_noso != 0u &&
        c::sentinel_reduce_eligible(run, total_c_for_flags)) {
        run.flags |= p::kFlagCombineRoUnsignaledWqe;
    }
    if (o.combine_reduce_safe != 0u &&
        c::sentinel_reduce_eligible(run, total_c_for_flags)) {
        run.flags |= p::kFlagCombineReduceSafeStream;
    }
    if (o.combine_fast_send != 0u) {
        run.flags |= p::kFlagCombineFastSendLoop;
    }
    if (o.combine_fast_finish != 0u) {
        run.flags |= p::kFlagCombineFastFinish;
    }
    run.w_pace_period_cyc = o.w_pace_cyc;
    run.s_pace_period_cyc = o.s_pace_cyc;
    run.w_pace_flags = o.w_pace_flags | (o.wsg_unified != 0u ? p::kWsgPaceFlagUnifiedSched : 0u);
    run.act_ring_slots = o.act_ring_slots;

    const auto d_priv = d::recommended_dispatch_private_sizes(
        run.shape, false, 0u, 0u, 0u, d::kDefaultPayloadBatchRows, 0u, p::kMaxAIVCores, fused);
    const auto c_priv = c::private_sizes(
        run.shape, c::full5_combine_total_workers(o.nc, o.nw, run.flags), run.flags);
    p::PoolPrivateSizes priv{};
    priv.d_send_staging_bytes = d_priv.d_send_staging_bytes;
    priv.d_recv_inbox_bytes = d_priv.d_recv_inbox_bytes;
    priv.w_private_bytes = w::required_w_private_bytes(o.nw, o.profile != 0u);
    priv.g_private_bytes = p::gmm_private_bytes(B, o.local_experts);
    priv.s_private_bytes = p::kSwigluPrivateSyncBytes;
    priv.c_private_progress_bytes = c_priv.c_private_progress_bytes;
    priv.c_send_staging_bytes = c_priv.c_send_staging_bytes;
    priv.c_return_ctrl_bytes = c_priv.c_return_ctrl_bytes;

    require(p::build_region_table(run.shape, priv, run.regions), "build_region_table failed");
    if (o.shared_emit == "swiglu" && o.shared) run.flags |= p::kFlagSwigluEmitEarlyShared;
    require(p::valid_schedule(run), "unsupported WSG/ActReady/FIFO/task-mirror/activation-ring configuration");
    if (o.combine_ready_ring && p::uses_one_word_dispatcher(run) &&
        run.regions.g_private.bytes >= p::kCombineReadyRingMinGPrivateBytes) {
        run.flags_ext |= p::kFlagExtCombineReadyRing;
    }
    run.workspace_bytes = run.regions.total_bytes;

    const uint64_t ws_aligned = align128(run.workspace_bytes);
    const uint64_t x_bytes = align128(static_cast<uint64_t>(Tmax) * o.hidden);
    const uint64_t sf_bytes = align128(static_cast<uint64_t>(Tmax) * d::sf1_row_bytes(o.hidden));
    const uint64_t sym_total_bytes = align128(ws_aligned + x_bytes + sf_bytes);
    require(c::contains(rt.args->peerMemBytes, kPayloadOffset, sym_total_bytes),
            "TileXR registered buffer (" + std::to_string(rt.args->peerMemBytes / (1024u * 1024u)) +
                " MiB) too small for workspace+inputs (" +
                std::to_string((kPayloadOffset + sym_total_bytes) / (1024u * 1024u)) + " MiB)");

    const uint64_t ws_base = reinterpret_cast<uintptr_t>(rt.args->peerMems[rank]) + kPayloadOffset;
    run.workspace_base = ws_base;
    run.input_x = ws_base + ws_aligned;
    run.input_x_sf = ws_base + ws_aligned + x_bytes;

    // Zero entire symmetric region once at startup so remote inbox / peer_abort / c_return_ctrl start clean.
    acl_check(aclrtMemset(reinterpret_cast<void*>(static_cast<uintptr_t>(ws_base)),
                          static_cast<size_t>(sym_total_bytes), 0, static_cast<size_t>(sym_total_bytes)),
              "zero symmetric workspace");
    // Stage 15B: Pre-fill both banks of return_buf and shared_out with 0xFF (0xFFFF BF16 sentinels).
    acl_check(aclrtMemset(reinterpret_cast<void*>(static_cast<uintptr_t>(ws_base + run.regions.return_buf.offset)),
                          static_cast<size_t>(run.regions.return_buf.bytes), 0xff,
                          static_cast<size_t>(run.regions.return_buf.bytes)),
              "init return_buf sentinels");
    if (run.regions.shared_out.bytes > 0u) {
        acl_check(aclrtMemset(reinterpret_cast<void*>(static_cast<uintptr_t>(ws_base + run.regions.shared_out.offset)),
                              static_cast<size_t>(run.regions.shared_out.bytes), 0xff,
                              static_cast<size_t>(run.regions.shared_out.bytes)),
                  "init shared_out sentinels");
    }

    // Precompute DispatchPrivateLayout once on Host (multi-round reusable across all epochs & T <= Tmax).
    {
        d::HostCachedDispatchLayout h_layout{};
        require(d::populate_host_dispatch_layout(
                    h_layout, run.shape, false, 0u, 0u, 0u,
                    d::kDefaultPayloadBatchRows, 0u, p::kMaxAIVCores, fused),
                "populate_host_dispatch_layout failed");
        acl_check(aclrtMemcpy(
                      reinterpret_cast<void*>(static_cast<uintptr_t>(
                          ws_base + run.regions.d_send_staging.offset + d::kDispatchHostLayoutFixedOff)),
                      sizeof(h_layout), &h_layout, sizeof(h_layout), ACL_MEMCPY_HOST_TO_DEVICE),
                  "upload HostCachedDispatchLayout");
    }

    rt.prepare_clock(sym_total_bytes);

    // Allocate & populate local weights, routing, RMS weight, output_y.
    std::vector<uint8_t> h_w4_l1, h_w4_l2, h_sw1, h_sw2;
    std::vector<uint16_t> h_wsf_l1, h_wsf_l2, h_swsf1, h_swsf2;
    fill_local_weights(run.shape, h_w4_l1, h_wsf_l1, h_w4_l2, h_wsf_l2, h_sw1, h_swsf1, h_sw2, h_swsf2);

    rt.w4_l1.allocate(h_w4_l1.size());       rt.w4_l1.upload(h_w4_l1.data(), h_w4_l1.size());
    rt.wsf_l1.allocate(h_wsf_l1.size() * 2u); rt.wsf_l1.upload(h_wsf_l1.data(), h_wsf_l1.size() * 2u);
    rt.w4_l2.allocate(h_w4_l2.size());       rt.w4_l2.upload(h_w4_l2.data(), h_w4_l2.size());
    rt.wsf_l2.allocate(h_wsf_l2.size() * 2u); rt.wsf_l2.upload(h_wsf_l2.data(), h_wsf_l2.size() * 2u);
    run.w4_l1 = rt.w4_l1.address();
    run.wsf_l1 = rt.wsf_l1.address();
    run.w4_l2 = rt.w4_l2.address();
    run.wsf_l2 = rt.wsf_l2.address();

    if (o.shared > 0u) {
        rt.shared_w1.allocate(h_sw1.size());          rt.shared_w1.upload(h_sw1.data(), h_sw1.size());
        rt.shared_wsf1.allocate(h_swsf1.size() * 2u); rt.shared_wsf1.upload(h_swsf1.data(), h_swsf1.size() * 2u);
        rt.shared_w2.allocate(h_sw2.size());          rt.shared_w2.upload(h_sw2.data(), h_sw2.size());
        rt.shared_wsf2.allocate(h_swsf2.size() * 2u); rt.shared_wsf2.upload(h_swsf2.data(), h_swsf2.size() * 2u);
        run.shared_w1 = rt.shared_w1.address();
        run.shared_wsf1 = rt.shared_wsf1.address();
        run.shared_w2 = rt.shared_w2.address();
        run.shared_wsf2 = rt.shared_wsf2.address();
    }

    const size_t tp_elems = static_cast<size_t>(std::max<uint32_t>(Tmax, 1u)) * o.topk;
    rt.topk_idx.allocate(tp_elems * sizeof(int64_t));
    rt.topk_weights.allocate(tp_elems * sizeof(float));
    run.topk_idx = rt.topk_idx.address();
    run.topk_weights = rt.topk_weights.address();

    const uint32_t elem_bytes = o.fp32 ? 4u : 2u;
    const size_t y_bytes = static_cast<size_t>(std::max<uint32_t>(Tmax, 1u)) * o.hidden * elem_bytes;
    rt.output_y.allocate(y_bytes + 128u);
    run.output_y = rt.output_y.address();

    std::vector<uint8_t> h_rms(static_cast<size_t>(o.hidden) * elem_bytes, 0u);
    for (uint32_t h = 0u; h < o.hidden; ++h) {
        const float wv = rms_weight_for(h);
        if (o.fp32) reinterpret_cast<float*>(h_rms.data())[h] = wv;
        else reinterpret_cast<uint16_t*>(h_rms.data())[h] = f32_to_bf16_rne(wv);
    }
    rt.rms_weight.allocate(h_rms.size());
    rt.rms_weight.upload(h_rms.data(), h_rms.size());
    run.rms_weight = rt.rms_weight.address();

    if (o.cold_l2 != 0u) {
        rt.cold_l2_buf.allocate(kColdL2FlushBytes);
        rt.cold_l2_buf.zero();
    }
    if (o.profile != 0u) {
        rt.profile_buf.allocate(sizeof(full5_profile::Full5ProfileBuffer));
        rt.profile_buf.zero();
    }

    // Build & triple-validate unified Dispatch + Combine CommChannelDesc table!
    auto h_channels = build_unified_channels(rt, run, sym_total_bytes);
    run.num_comm_channels = static_cast<uint32_t>(h_channels.size());
    run.comm_channels_ptr = h_channels.empty() ? 0u : reinterpret_cast<uintptr_t>(h_channels.data());

    // Strict pre-launch validation across ALL THREE validators (common + Dispatch + Combine).
    p::validate_run_config(run, true, p::kAllPoolsMask);
    d::validate_dispatch_config(run);
    c::validate(run);

    p::RunConfig host_run = run;  // keeps host comm_channels_ptr for prepare_host_channels
    p::RunConfig dev_run = run;
    dev_run.comm_channels_ptr = rt.comm_descs.address();
    if (o.profile != 0u) {
        dev_run.gmm_trace_enabled = 0u;
        dev_run.gmm_trace_buf = rt.profile_buf.address() + offsetof(full5_profile::Full5ProfileBuffer, gmm_trace);
    }

    auto launch_full5_kernel = [&](const p::RunConfig& cfg, bool capture_profile) {
        if (o.profile != 0u) {
            static_assert(sizeof(p::RunConfig) % 8u == 0u, "RunConfig must be 8-byte aligned for host args");
            struct {
                p::RunConfig run;
                void* prof;
            } args{cfg, capture_profile ? rt.profile_buf.data : nullptr};
            acl_check(aclrtLaunchKernelWithHostArgs(rt.full5_kernel, p::kMaxAICores, rt.stream, nullptr,
                                                    &args, sizeof(args), nullptr, 0),
                      "launch full5 profiled");
        } else {
            p::RunConfig arg = cfg;
            acl_check(aclrtLaunchKernelWithHostArgs(rt.full5_kernel, p::kMaxAICores, rt.stream, nullptr,
                                                    &arg, sizeof(arg), nullptr, 0),
                      "launch full5");
        }
    };

    if (rank == 0u) {
        std::printf(
            "FULL5_CONFIG world=%u (nnodes=%u x %u) T=%u Tmax=%u E=%u (L=%u) P=%u F=%u H=%u I=%u B=%u "
            "cores=(%uG+%uW+%uD+%uS+%uC) ws_mib=%.1f sym_mib=%.1f flags=0x%x flags_ext=0x%x combine_intra=%s fp32=%u rms=%u route=%s "
            "tile=%ux%u unified=%u ready_ring=%u pace_flags=0x%x act_slots=%u\n",
            world, o.nnodes, o.local_ranks, o.tokens, Tmax, E, o.local_experts, o.topk, o.shared,
            o.hidden, o.intermediate, B, o.ng, o.nw, o.nd, o.ns, o.nc,
            static_cast<double>(run.workspace_bytes) / (1024.0 * 1024.0),
            static_cast<double>(sym_total_bytes) / (1024.0 * 1024.0),
            run.flags, run.flags_ext, o.effective_combine_intra().c_str(), unsigned(o.fp32), unsigned(o.rms), o.route.c_str(),
            p::kBlockM, p::kBlockN, unsigned(p::unified_wsg_eligible(run)), unsigned(p::uses_ready_ring(run)),
            run.w_pace_flags, run.act_ring_slots);
        std::fflush(stdout);
    }

    std::vector<uint8_t> h_x, h_y(y_bytes + 128u, 0xccu);
    std::vector<uint16_t> h_sf;
    std::vector<int64_t> h_ti;
    std::vector<float> h_tw;
    std::vector<uint8_t> c_priv_img(static_cast<size_t>(run.regions.c_private_progress.bytes), 0u);
    std::vector<uint8_t> c_stage_img(static_cast<size_t>(run.regions.c_send_staging.bytes), 0u);

    auto upload_inputs = [&](uint32_t epoch) {
        fill_inputs_for_epoch(run.shape, epoch, h_x, h_sf, h_ti, h_tw);
        acl_check(aclrtMemcpyAsync(reinterpret_cast<void*>(static_cast<uintptr_t>(run.input_x)), x_bytes,
                                   h_x.data(), h_x.size(), ACL_MEMCPY_HOST_TO_DEVICE, rt.stream),
                  "upload input_x");
        acl_check(aclrtMemcpyAsync(reinterpret_cast<void*>(static_cast<uintptr_t>(run.input_x_sf)), sf_bytes,
                                   h_sf.data(), h_sf.size() * 2u, ACL_MEMCPY_HOST_TO_DEVICE, rt.stream),
                  "upload input_x_sf");
        acl_check(aclrtMemcpyAsync(rt.topk_idx.data, rt.topk_idx.bytes,
                                   h_ti.data(), h_ti.size() * sizeof(int64_t), ACL_MEMCPY_HOST_TO_DEVICE, rt.stream),
                  "upload topk_idx");
        acl_check(aclrtMemcpyAsync(rt.topk_weights.data, rt.topk_weights.bytes,
                                   h_tw.data(), h_tw.size() * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE, rt.stream),
                  "upload topk_weights");
    };

    uint32_t next_epoch = 1u;

    // -------------------------------------------------------------------------
    // Phase 1: Deterministic 2-epoch end-to-end verification (proves accuracy +
    // multi-epoch workspace reuse without re-zeroing d_recv_inbox/peer_abort).
    // -------------------------------------------------------------------------
    if (o.verify != 0u) {
        for (uint32_t v_round = 0u; v_round < 2u; ++v_round) {
            const uint32_t ep = next_epoch++;
            rt.barrier(0x10000ull + ep * 4u);
            upload_inputs(ep);
            reset_workspace_for_epoch(rt, host_run, ep, c_priv_img, c_stage_img);
            acl_check(aclrtMemsetAsync(rt.output_y.data, rt.output_y.bytes, 0xcc, rt.output_y.bytes, rt.stream),
                      "fill output_y guard");
            acl_check(aclrtSynchronizeStream(rt.stream), "sync before verify launch");
            rt.barrier(0x10000ull + ep * 4u + 1u);

            dev_run.epoch = ep;
            launch_full5_kernel(dev_run, false);
            acl_check(aclrtSynchronizeStream(rt.stream), "sync full5 verify");

            check_five_pool_completion(rt, dev_run, ep);
            rt.output_y.download(h_y.data(), h_y.size());
            const auto metrics = verify_output_y(run, ep, h_y, o.fp32, o.rms);
            const auto all_max_rel = rt.gather(metrics.max_rel);
            const auto all_max_abs = rt.gather(metrics.max_abs);
            const auto all_checked = rt.gather(metrics.checked_elems);
            if (rank == 0u) {
                double g_rel = 0.0;
                double g_abs = 0.0;
                uint64_t g_elems = 0u;
                for (uint32_t r = 0u; r < world; ++r) {
                    g_rel = std::max(g_rel, all_max_rel[r]);
                    g_abs = std::max(g_abs, all_max_abs[r]);
                    g_elems += all_checked[r];
                }
                std::printf("FULL5_VERIFY epoch=%u status=PASS total_checked_elems=%llu global_max_rel=%.6f global_max_abs=%.6f\n",
                            ep, static_cast<unsigned long long>(g_elems), g_rel, g_abs);
                std::fflush(stdout);
            }
            rt.barrier(0x10000ull + ep * 4u + 2u);
        }
    }

    // -------------------------------------------------------------------------
    // Phase 2: Warmup + Measured Multi-Rank Clock-Aligned Benchmark
    // -------------------------------------------------------------------------
    upload_inputs(next_epoch);
    acl_check(aclrtSynchronizeStream(rt.stream), "sync bench inputs");

    aclrtEvent ev_start = nullptr, ev_end = nullptr;
    acl_check(aclrtCreateEvent(&ev_start), "create ev_start");
    acl_check(aclrtCreateEvent(&ev_end), "create ev_end");

    std::vector<double> slowest_us;
    std::vector<double> mean_all_us;
    uint32_t profiled_epoch = 0u;
    double profiled_acl_us = 0.0;

    for (uint32_t it = 0u; it < o.iterations; ++it) {
        const uint32_t ep = next_epoch++;
        const bool is_profile_round = (o.profile != 0u) && (it + 1u == o.iterations);
        rt.barrier(0x20000ull + ep * 4u);
        reset_workspace_for_epoch(rt, host_run, ep, c_priv_img, c_stage_img);
        if (is_profile_round) {
            acl_check(aclrtMemsetAsync(rt.profile_buf.data, rt.profile_buf.bytes, 0, rt.profile_buf.bytes, rt.stream),
                      "zero profile_buf");
        }
        if (o.cold_l2 != 0u) {
            acl_check(aclrtMemsetAsync(rt.cold_l2_buf.data, rt.cold_l2_buf.bytes, static_cast<int>(ep & 0xffu),
                                       rt.cold_l2_buf.bytes, rt.stream),
                      "cold L2 flush");
        }
        acl_check(aclrtSynchronizeStream(rt.stream), "sync before bench launch");
        rt.barrier(0x20000ull + ep * 4u + 1u);

        const bool aligned = o.align_before(it);
        if (aligned) {
            rt.align_epoch(0x30000ull + ep);
        }

        dev_run.epoch = ep;
        dev_run.gmm_trace_enabled = is_profile_round ? 1u : 0u;
        acl_check(aclrtRecordEvent(ev_start, rt.stream), "record ev_start");
        launch_full5_kernel(dev_run, is_profile_round);
        acl_check(aclrtRecordEvent(ev_end, rt.stream), "record ev_end");
        acl_check(aclrtSynchronizeStream(rt.stream), "sync full5 bench");

        if (aligned) {
            rt.verify_release(ep);
        }
        check_five_pool_completion(rt, dev_run, ep);

        float ms = 0.0f;
        acl_check(aclrtEventElapsedTime(&ms, ev_start, ev_end), "aclrtEventElapsedTime");
        const double local_us = static_cast<double>(ms) * 1000.0;
        if (is_profile_round) {
            profiled_epoch = ep;
            profiled_acl_us = local_us;
        }
        const auto all_us = rt.gather(local_us);

        if (it >= o.warmup) {
            double mn = all_us[0], mx = all_us[0], sum = 0.0;
            for (double v : all_us) {
                mn = std::min(mn, v);
                mx = std::max(mx, v);
                sum += v;
            }
            const double avg = sum / static_cast<double>(world);
            slowest_us.push_back(mx);
            mean_all_us.push_back(avg);
            if (rank == 0u) {
                std::printf("FULL5_ITER iter=%u epoch=%u min_us=%.2f mean_us=%.2f max_us=%.2f\n",
                            it - o.warmup, ep, mn, avg, mx);
                std::fflush(stdout);
            }
        }
        rt.barrier(0x20000ull + ep * 4u + 2u);
    }

    acl_check(aclrtDestroyEvent(ev_start), "destroy ev_start");
    acl_check(aclrtDestroyEvent(ev_end), "destroy ev_end");

    if (rank == 0u && !slowest_us.empty()) {
        std::vector<double> sorted = slowest_us;
        std::sort(sorted.begin(), sorted.end());
        const double s_mean = std::accumulate(slowest_us.begin(), slowest_us.end(), 0.0) / slowest_us.size();
        const double a_mean = std::accumulate(mean_all_us.begin(), mean_all_us.end(), 0.0) / mean_all_us.size();
        const double p50 = sorted[sorted.size() / 2u];
        const double p95 = sorted[std::min<size_t>(sorted.size() - 1u, (sorted.size() * 95u) / 100u)];
        std::printf(
            "FULL5_BENCH_SUMMARY world=%u tokens=%u L=%u F=%u B=%u cold_l2=%u measured=%zu "
            "slowest_mean_us=%.2f slowest_p50_us=%.2f slowest_p95_us=%.2f all_ranks_mean_us=%.2f\n",
            world, o.tokens, o.local_experts, o.shared, B, o.cold_l2, slowest_us.size(),
            s_mean, p50, p95, a_mean);
        std::fflush(stdout);
    }

    if (o.profile != 0u && profiled_epoch != 0u) {
        auto h_prof = std::make_unique<full5_profile::Full5ProfileBuffer>();
        rt.profile_buf.download(h_prof.get(), sizeof(full5_profile::Full5ProfileBuffer));

        std::vector<w::WorkerTimingSlot> w_timings(o.nw);
        const uint64_t w_timing_off =
            (1ull + 2ull * static_cast<uint64_t>(o.nw)) * p::kSignalStrideBytes;
        acl_check(aclrtMemcpy(
                      w_timings.data(), w_timings.size() * sizeof(w::WorkerTimingSlot),
                      reinterpret_cast<void*>(static_cast<uintptr_t>(ws_base + run.regions.w_private.offset + w_timing_off)),
                      w_timings.size() * sizeof(w::WorkerTimingSlot), ACL_MEMCPY_DEVICE_TO_HOST),
                  "download weights WorkerTimingSlot");

        const auto my_summary = full5_profile::summarize_rank_profile(
            run, *h_prof, w_timings, profiled_epoch, profiled_acl_us);
        const auto all_prof = rt.gather(my_summary);

        uint32_t slowest_rank = 0u;
        for (uint32_t r = 1u; r < world; ++r) {
            if (all_prof[r].total_wall_us > all_prof[slowest_rank].total_wall_us) slowest_rank = r;
        }
        if (rank == 0u) {
            full5_profile::print_cluster_profile_report(all_prof, stdout);
            if (!o.profile_dir.empty()) {
                full5_profile::write_cluster_summary_json(o.profile_dir + "/profile_cluster_summary.json", all_prof);
            }
        }
        if (!o.profile_dir.empty() && (rank == 0u || rank == slowest_rank)) {
            const std::string tag = (rank == slowest_rank) ? "slowest" : "rank0";
            full5_profile::write_chrome_trace_json(
                o.profile_dir + "/chrome_trace_" + tag + "_rank" + std::to_string(rank) + ".json",
                run, *h_prof, profiled_epoch);
        }
    }

    rt.barrier(0x90000ull);
    std::printf("POOLED_FULL5_PASS rank=%u world=%u iterations=%u\n", rank, world, o.iterations);
    std::fflush(stdout);
    rt.close();
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const auto options = parse_args(argc, argv);
        Runtime rt;
        execute(rt, options);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "POOLED_FULL5_FAIL: %s\n", e.what());
        return 1;
    }
}
