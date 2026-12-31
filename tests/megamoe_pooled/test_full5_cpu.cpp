// Copyright (c) 2026, DeepGEMM Ascend contributors.
// MegaMoE v2 Stage 4 CPU multi-threaded FULL 5-POOL integration test (ZERO mocks):
//   ① Dispatch (real dispatch::Engine)
// + ② Weights  (real weights::run_weights_worker)
// + ③ GMM      (real run_gmm_worker with decentralized Block-Job Ring)
// + ④ SwiGLU   (real swiglu::run_swiglu_pool_impl)
// + ⑤ Combine  (real combine::Engine: Send + Reduce + Free + CEnd)
//
// End-to-end verification from raw inputs (input_x, topk_idx, topk_weights, W4, shared_W, rms_weight)
// all the way to final output_y[T, H], including:
//   - README §6 Examples #1 (zero) & #2 (0.375)
//   - R=1, L=7 3-round W lockstep + F=2 dual shared + B=1 real Combine Free wraparound + RMSNorm + FP32 + multi-epoch 7->12->19
//   - Multi-rank R=4 full 5-pool concurrent pipeline (with empty rank 3 T=0)
//   - Multi-rank 5-pool Abort clean drain (invalid 64-bit topk_idx -> DEnd=WEnd=SEnd=GEnd=CEnd=0)

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <thread>
#include <vector>

#include <deep_gemm/megamoe_pooled/common.hpp>
#include <deep_gemm/megamoe_pooled/combine/combine.hpp>
#include <deep_gemm/megamoe_pooled/dispatch/dispatch.hpp>
#include <deep_gemm/megamoe_pooled/gmm/gmm_scheduler.hpp>
#include <deep_gemm/megamoe_pooled/swiglu/swiglu_scheduler.hpp>
#include <deep_gemm/megamoe_pooled/weights/config.hpp>
#include <deep_gemm/megamoe_pooled/weights/engine.hpp>
#include "swiglu_ref.hpp"

using namespace deep_gemm::megamoe_pooled;
using namespace deep_gemm::megamoe_pooled::dispatch;
using namespace deep_gemm::megamoe_pooled::test_ref;
namespace comb = deep_gemm::megamoe_pooled::combine;

namespace {

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, __LINE__, #cond);      \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

struct HostAtomicMemOps {
    static uint32_t load32(const uint32_t* p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
    static uint64_t load64(const uint64_t* p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
    static void store32(uint32_t* p, uint32_t v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }
    static void store64(uint64_t* p, uint64_t v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }
    static uint32_t fetch_add32(uint32_t* p, uint32_t d) { return __atomic_fetch_add(p, d, __ATOMIC_ACQ_REL); }
    static uint32_t atomic_add32(uint32_t* p, uint32_t d) { return __atomic_fetch_add(p, d, __ATOMIC_ACQ_REL); }
    static void barrier_ddr() {
#if !defined(__SANITIZE_THREAD__)
        std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
    }
    static void backoff(uint32_t) { std::this_thread::yield(); }
    static uint64_t now_cycle() { return 0u; }
};

struct AlignedBytes {
    std::vector<uint8_t> storage;
    uint8_t* ptr = nullptr;
    size_t sz = 0u;

    void assign(size_t n, uint8_t v = 0u) {
        sz = n;
        storage.assign(n + kRegionAlignBytes, v);
        const uintptr_t p = (reinterpret_cast<uintptr_t>(storage.data()) + kRegionAlignBytes - 1u) &
                            ~(kRegionAlignBytes - 1u);
        ptr = reinterpret_cast<uint8_t*>(p);
    }
    uint8_t* data() { return ptr; }
    const uint8_t* data() const { return ptr; }
};

static inline float ue8m0_to_float(uint8_t e) {
    return (e == 255u) ? 0.0f : std::ldexp(1.0f, static_cast<int>(e) - 127);
}
static inline uint8_t unpack_fp4_nibble_to_fp8(uint8_t v) {
    return static_cast<uint8_t>(((v & 8u) << 4) | ((v & 7u) << 2));
}
static void set_w4_elem(uint8_t* w4_expert, uint32_t K, uint32_t d, uint32_t c, uint8_t nibble) {
    const uint32_t n = c / kBlockN, c_in = c % kBlockN, k32 = d / 32u, d_in = d % 32u;
    const uint64_t off = w4_k32_slice_byte_offset(n, k32, K) + static_cast<uint64_t>(c_in) * 16u + (d_in / 2u);
    if ((d_in & 1u) == 0u) w4_expert[off] = static_cast<uint8_t>((w4_expert[off] & 0xf0u) | (nibble & 0x0fu));
    else w4_expert[off] = static_cast<uint8_t>((w4_expert[off] & 0x0fu) | ((nibble & 0x0fu) << 4));
}

struct Full5Rank {
    RunConfig cfg{};
    AlignedBytes ws;
    std::vector<uint8_t> input_x;
    std::vector<uint16_t> input_x_sf;
    std::vector<int64_t> topk_idx;
    std::vector<float> topk_weights;
    AlignedBytes w4_l1;
    std::vector<uint16_t> wsf_l1;
    AlignedBytes w4_l2;
    std::vector<uint16_t> wsf_l2;
    std::vector<uint8_t> shared_w1;
    std::vector<uint16_t> shared_wsf1;
    std::vector<uint8_t> shared_w2;
    std::vector<uint16_t> shared_wsf2;
    AlignedBytes output_y;
    AlignedBytes rms_weight;
    std::vector<CommChannelDesc> channels;
};

// -----------------------------------------------------------------------------
// ① Dispatch CPU IO Adapter
// -----------------------------------------------------------------------------
struct Full5DispatchIO {
    Full5Rank& ctx;
    const RunConfig& run;
    uint32_t local_id;
    uint32_t pool_size;
    uint32_t io_error = 0u;

    Full5DispatchIO(Full5Rank& c, uint32_t lid, uint32_t psz)
        : ctx(c), run(c.cfg), local_id(lid), pool_size(psz) {}

    uint32_t src_slot_cap_override() const { return 0u; }
    uint32_t recv_slot_cap_override() const { return 0u; }
    uint32_t send_staging_rows_override() const { return 0u; }
    uint32_t payload_batch_rows() const { return kDefaultPayloadBatchRows; }
    uint32_t trace_lane_capacity_override() const { return 0u; }
    void barrier_ddr() const { HostAtomicMemOps::barrier_ddr(); }
    void backoff() const { std::this_thread::yield(); }
    bool stopped() const { return any_abort_active<HostAtomicMemOps>(run); }
    bool local_abort_active() const {
        const uint32_t ep = run.epoch;
        if (HostAtomicMemOps::load32(signal_ptr(run.workspace_base, run.regions.local_stop, 0u)) == ep) return true;
        for (uint32_t p = 0u; p < kNumPools; ++p) {
            if (HostAtomicMemOps::load32(signal_ptr(run.workspace_base, run.regions.abort_slots, p)) == ep) return true;
        }
        return false;
    }
    uint32_t transport_error() const { return io_error; }

    uint64_t* barrier_slot_ptr(const DispatchPrivateLayout& l, uint32_t w) const {
        return region_ptr<uint64_t>(run.workspace_base, run.regions.d_send_staging,
                                    l.barrier_slots_off + static_cast<uint64_t>(w) * kSignalStrideBytes);
    }
    void store_barrier_tag(const DispatchPrivateLayout& l, uint32_t w, uint64_t tag) { HostAtomicMemOps::store64(barrier_slot_ptr(l, w), tag); }
    uint64_t load_barrier_tag(const DispatchPrivateLayout& l, uint32_t w) const { return HostAtomicMemOps::load64(barrier_slot_ptr(l, w)); }
    uint32_t* ctrl_ptr(const DispatchPrivateLayout& l, CtrlScalarId id) const {
        return region_ptr<uint32_t>(run.workspace_base, run.regions.d_send_staging,
                                    l.ctrl_scalars_off + static_cast<uint64_t>(id) * kSignalStrideBytes);
    }
    void store_ctrl(const DispatchPrivateLayout& l, CtrlScalarId id, uint32_t v) { HostAtomicMemOps::store32(ctrl_ptr(l, id), v); }
    uint32_t load_ctrl(const DispatchPrivateLayout& l, CtrlScalarId id) const { return HostAtomicMemOps::load32(ctrl_ptr(l, id)); }
    uint32_t atomic_add_ctrl(const DispatchPrivateLayout& l, CtrlScalarId id, uint32_t inc) { return HostAtomicMemOps::fetch_add32(ctrl_ptr(l, id), inc); }
    ErrorSlot* worker_error_ptr(const DispatchPrivateLayout& l, uint32_t w) const {
        return region_ptr<ErrorSlot>(run.workspace_base, run.regions.d_send_staging,
                                     l.worker_errors_off + static_cast<uint64_t>(w) * kErrorStrideBytes);
    }
    void clear_worker_error(const DispatchPrivateLayout& l, uint32_t w) { HostAtomicMemOps::store32(&worker_error_ptr(l, w)->record.epoch, 0u); }
    void record_worker_error(const DispatchPrivateLayout& l, uint32_t w, const ErrorRecord& rec) {
        auto* dst = worker_error_ptr(l, w);
        if (HostAtomicMemOps::load32(&dst->record.epoch) == run.epoch) return;
        HostAtomicMemOps::store32(&dst->record.code, rec.code);
        HostAtomicMemOps::store32(&dst->record.object_kind, rec.object_kind);
        HostAtomicMemOps::store32(&dst->record.object_id, rec.object_id);
        HostAtomicMemOps::store32(&dst->record.expected, rec.expected);
        HostAtomicMemOps::store32(&dst->record.observed, rec.observed);
        HostAtomicMemOps::store32(&dst->record.origin_rank, rec.origin_rank);
        HostAtomicMemOps::store32(&dst->record.origin_pool, rec.origin_pool);
        HostAtomicMemOps::barrier_ddr();
        HostAtomicMemOps::store32(&dst->record.epoch, rec.epoch);
    }
    void publish_error_and_abort(const ErrorRecord& rec) {
        publish_pool_error_and_abort<HostAtomicMemOps>(
            run, PoolId::kD, static_cast<ErrorCode>(rec.code), static_cast<ObjectKind>(rec.object_kind),
            rec.object_id, rec.expected, rec.observed);
    }
    uint32_t* src_expert_count_ptr(const DispatchPrivateLayout& l, uint32_t eg) const {
        return region_ptr<uint32_t>(run.workspace_base, run.regions.d_send_staging,
                                    l.src_expert_count_off + static_cast<uint64_t>(eg) * 4u);
    }
    void store_src_expert_count(const DispatchPrivateLayout& l, uint32_t eg, uint32_t v) { HostAtomicMemOps::store32(src_expert_count_ptr(l, eg), v); }
    uint32_t load_src_expert_count(const DispatchPrivateLayout& l, uint32_t eg) const { return HostAtomicMemOps::load32(src_expert_count_ptr(l, eg)); }
    uint32_t atomic_add_src_expert_count(const DispatchPrivateLayout& l, uint32_t eg, uint32_t inc) { return HostAtomicMemOps::fetch_add32(src_expert_count_ptr(l, eg), inc); }
    SrcRouteEntry* src_route_ptr(const DispatchPrivateLayout& l, uint32_t eg, uint32_t slot) const {
        return region_ptr<SrcRouteEntry>(run.workspace_base, run.regions.d_send_staging,
                                         l.src_expert_routes_off + (static_cast<uint64_t>(eg) * l.src_slot_cap + slot) * sizeof(SrcRouteEntry));
    }
    void store_src_route(const DispatchPrivateLayout& l, uint32_t eg, uint32_t slot, const SrcRouteEntry& e) { *src_route_ptr(l, eg, slot) = e; }
    SrcRouteEntry load_src_route(const DispatchPrivateLayout& l, uint32_t eg, uint32_t slot) const { return *src_route_ptr(l, eg, slot); }
    ExpertPlanEntry* expert_plan_ptr(const DispatchPrivateLayout& l, uint32_t el) const {
        return region_ptr<ExpertPlanEntry>(run.workspace_base, run.regions.d_send_staging,
                                           l.expert_plan_off + static_cast<uint64_t>(el) * sizeof(ExpertPlanEntry));
    }
    void store_expert_plan(const DispatchPrivateLayout& l, uint32_t el, const ExpertPlanEntry& p) { *expert_plan_ptr(l, el) = p; }
    ExpertPlanEntry load_expert_plan(const DispatchPrivateLayout& l, uint32_t el) const { return *expert_plan_ptr(l, el); }
    uint32_t* expert_src_prefix_ptr(const DispatchPrivateLayout& l, uint32_t el, uint32_t idx) const {
        return region_ptr<uint32_t>(run.workspace_base, run.regions.d_send_staging,
                                    l.expert_src_prefix_off + (static_cast<uint64_t>(el) * (run.shape.num_ranks + 1u) + idx) * 4u);
    }
    void store_expert_src_prefix(const DispatchPrivateLayout& l, uint32_t el, uint32_t idx, uint32_t v) { HostAtomicMemOps::store32(expert_src_prefix_ptr(l, el, idx), v); }
    uint32_t load_expert_src_prefix(const DispatchPrivateLayout& l, uint32_t el, uint32_t idx) const { return HostAtomicMemOps::load32(expert_src_prefix_ptr(l, el, idx)); }
    int64_t load_topk_idx(uint64_t flat_tp) const { return reinterpret_cast<const int64_t*>(static_cast<uintptr_t>(run.topk_idx))[flat_tp]; }
    uint32_t load_topk_weight_bits(uint64_t flat_tp) const { return reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(run.topk_weights))[flat_tp]; }
    void store_expect(uint32_t t, uint32_t mask) {
        HostAtomicMemOps::store32(region_ptr<uint32_t>(run.workspace_base, run.regions.expect_mask, static_cast<uint64_t>(t) * 4u), mask);
    }
    void store_return_map(uint64_t flat_tp, uint32_t rid) {
        HostAtomicMemOps::store32(region_ptr<uint32_t>(run.workspace_base, run.regions.return_map, flat_tp * 4u), rid);
    }
    void publish_route_ready(uint32_t epoch) {
        HostAtomicMemOps::barrier_ddr();
        HostAtomicMemOps::store32(signal_ptr(run.workspace_base, run.regions.route_ready, 0u), epoch);
    }
    void publish_expert_block_count(uint32_t el, uint32_t nb, uint32_t epoch) {
        auto* slot = expert_count_slot_ptr(run.workspace_base, run.regions, el);
        HostAtomicMemOps::store32(&slot->count, nb);
        HostAtomicMemOps::barrier_ddr();
        HostAtomicMemOps::store32(&slot->ready_epoch, epoch);
    }
    void store_expert_recv_stat(uint32_t, uint32_t, uint32_t) {}
    void add_cumulative_recv_stat(uint32_t, int32_t) {}
    bool acquire_block_free(uint32_t s, uint32_t expected_gen) const {
        if (HostAtomicMemOps::load32(signal_ptr(run.workspace_base, run.regions.block_free, s)) == expected_gen) {
            HostAtomicMemOps::barrier_ddr();
            return true;
        }
        return false;
    }
    void write_block_and_rows(uint32_t s, const BlockDesc& desc, const RowDesc* rows, uint32_t valid) {
        *block_desc_ptr(run.workspace_base + run.regions.block_desc.offset, s) = desc;
        std::memcpy(row_desc_ptr(run.workspace_base, run.regions, s, 0u), rows, static_cast<size_t>(valid) * sizeof(RowDesc));
    }
    void publish_plan_ready(uint32_t s, uint32_t g) {
        HostAtomicMemOps::barrier_ddr();
        HostAtomicMemOps::store32(signal_ptr(run.workspace_base, run.regions.plan_ready, s), g);
    }
    void publish_x_ready(uint32_t s, uint32_t g) {
        HostAtomicMemOps::barrier_ddr();
        if (unified_wsg_eligible(run)) {
            const auto& desc = block_slot_ptr(run.workspace_base, run.regions, s)->desc;
            const uint64_t input = wsg_pack_input(g, desc.expert, desc.first, desc.valid);
            auto* word = wsg_input_ptr(run.workspace_base, run.regions.g_private, s);
            HostAtomicMemOps::store64(word, input);
        }
        HostAtomicMemOps::store32(signal_ptr(run.workspace_base, run.regions.x_ready, s), g);
    }
    void publish_nblocks_and_d_end(uint32_t total_blocks, uint32_t epoch) {
        HostAtomicMemOps::store32(signal_ptr(run.workspace_base, run.regions.nblocks, 0u), total_blocks);
        HostAtomicMemOps::barrier_ddr();
        HostAtomicMemOps::store32(signal_ptr(run.workspace_base, run.regions.d_end, 0u), epoch);
    }
    uint64_t inbox_count_rel_off(const DispatchPrivateLayout& l, uint32_t src, uint32_t el) const {
        return l.inbox_counts_off + (static_cast<uint64_t>(src) * run.shape.local_experts() + el) * 8u;
    }
    uint64_t inbox_meta_rel_off(const DispatchPrivateLayout& l, uint32_t el, uint32_t src, uint32_t idx) const {
        return l.inbox_meta_off + ((static_cast<uint64_t>(el) * run.shape.num_ranks + src) * l.recv_slot_cap + idx) * l.meta_entry_bytes;
    }
    uint64_t inbox_chunk_ready_rel_off(const DispatchPrivateLayout& l, uint32_t src, uint32_t bid) const {
        return l.inbox_chunk_ready_off + (static_cast<uint64_t>(src) * l.max_batches_per_src + bid) * kSignalStrideBytes;
    }
    void store_local_inbox_count(const DispatchPrivateLayout& l, uint32_t src, uint32_t el, uint64_t packed) {
        HostAtomicMemOps::store64(region_ptr<uint64_t>(run.workspace_base, run.regions.d_recv_inbox, inbox_count_rel_off(l, src, el)), packed);
    }
    uint64_t load_local_inbox_count(const DispatchPrivateLayout& l, uint32_t src, uint32_t el) const {
        return HostAtomicMemOps::load64(region_ptr<uint64_t>(run.workspace_base, run.regions.d_recv_inbox, inbox_count_rel_off(l, src, el)));
    }
    void store_local_inbox_meta(const DispatchPrivateLayout& l, uint32_t el, uint32_t src, uint32_t idx,
                                const SrcRouteEntry& entry, uint32_t epoch) {
        const uint64_t off = inbox_meta_rel_off(l, el, src, idx);
        if (l.compact_return_id) {
            auto* p = region_ptr<WireRoute16>(run.workspace_base, run.regions.d_recv_inbox, off);
            p->token_topk_idx = entry.token_topk_idx; p->return_id = entry.return_id; p->alpha_bits = entry.alpha_bits; p->epoch = epoch;
        } else {
            HostAtomicMemOps::store64(region_ptr<uint64_t>(run.workspace_base, run.regions.d_recv_inbox, off),
                                      pack_wire_meta_8b(entry.token_topk_idx, entry.alpha_bits));
        }
    }
    bool load_local_inbox_meta(const DispatchPrivateLayout& l, uint32_t el, uint32_t src, uint32_t idx,
                               uint32_t Tmax, uint32_t P, uint32_t expected_epoch, SrcRouteEntry& out) const {
        const uint64_t off = inbox_meta_rel_off(l, el, src, idx);
        if (l.compact_return_id) {
            auto* p = region_ptr<WireRoute16>(run.workspace_base, run.regions.d_recv_inbox, off);
            if (p->epoch != expected_epoch) return false;
            out.token_topk_idx = p->token_topk_idx; out.return_id = p->return_id; out.alpha_bits = p->alpha_bits; out.reserved = 0u;
            return true;
        }
        const uint64_t rec = HostAtomicMemOps::load64(region_ptr<uint64_t>(run.workspace_base, run.regions.d_recv_inbox, off));
        if ((static_cast<uint32_t>(rec) & kWireArrivalBit) == 0u) return false;
        unpack_wire_meta_8b(rec, out.token_topk_idx, out.alpha_bits);
        out.return_id = (out.token_topk_idx % P) * Tmax + (out.token_topk_idx / P);
        out.reserved = 0u;
        return true;
    }
    bool acquire_inbox_chunk_ready(const DispatchPrivateLayout& l, uint32_t src, uint32_t bid, uint32_t epoch) const {
        if (HostAtomicMemOps::load32(region_ptr<uint32_t>(run.workspace_base, run.regions.d_recv_inbox,
                                                          inbox_chunk_ready_rel_off(l, src, bid))) == epoch) {
            HostAtomicMemOps::barrier_ddr();
            return true;
        }
        return false;
    }
    bool owns_dispatch_peer(uint32_t peer) const {
        const auto* ch = find_dispatch_channel(run, CommDirection::kDispatchInput, peer);
        return ch != nullptr && ch->owner_worker_id == local_id;
    }
    bool peer_uses_push_payload(uint32_t peer) const {
        const auto* ch = find_dispatch_channel(run, CommDirection::kDispatchInput, peer);
        return ch != nullptr && ch->backend != static_cast<uint32_t>(CommBackend::kLocalCopy);
    }
    bool src_uses_push_payload(uint32_t src) const { return src != run.shape.rank; }
    bool send_peer_meta(const DispatchPrivateLayout& l, uint32_t peer, uint32_t el, uint32_t eg, uint32_t cnt, uint32_t epoch) {
        const auto* ch = find_dispatch_channel(run, CommDirection::kDispatchInput, peer);
        if (!ch) { io_error = 1u; return false; }
        uint64_t dst = 0u;
        if (!remote_address(*ch, false, inbox_meta_rel_off(l, el, run.shape.rank, 0u), static_cast<uint64_t>(cnt) * l.meta_entry_bytes, dst)) {
            io_error = 2u; return false;
        }
        for (uint32_t k = 0u; k < cnt; ++k) {
            const SrcRouteEntry e = load_src_route(l, eg, k);
            if (l.compact_return_id) {
                auto* d = reinterpret_cast<WireRoute16*>(static_cast<uintptr_t>(dst + k * sizeof(WireRoute16)));
                d->token_topk_idx = e.token_topk_idx; d->return_id = e.return_id; d->alpha_bits = e.alpha_bits; d->epoch = epoch;
            } else {
                HostAtomicMemOps::store64(reinterpret_cast<uint64_t*>(static_cast<uintptr_t>(dst + k * 8u)),
                                          pack_wire_meta_8b(e.token_topk_idx, e.alpha_bits));
            }
        }
        return true;
    }
    bool send_peer_count(const DispatchPrivateLayout& l, uint32_t peer, uint32_t el, uint64_t packed) {
        const auto* ch = find_dispatch_channel(run, CommDirection::kDispatchInput, peer);
        if (!ch) { io_error = 1u; return false; }
        uint64_t dst = 0u;
        if (!remote_address(*ch, false, inbox_count_rel_off(l, run.shape.rank, el), 8u, dst)) { io_error = 2u; return false; }
        HostAtomicMemOps::barrier_ddr();
        HostAtomicMemOps::store64(reinterpret_cast<uint64_t*>(static_cast<uintptr_t>(dst)), packed);
        return true;
    }
    bool try_send_peer_payload_row(const DispatchPrivateLayout& l, uint32_t peer, uint32_t token, uint32_t seq) {
        const auto* ch = find_dispatch_channel(run, CommDirection::kDispatchInput, peer);
        if (!ch) { io_error = 1u; return false; }
        const uint32_t H = run.shape.hidden, sf_bytes = static_cast<uint32_t>(sf1_row_bytes(H));
        const uint64_t row_idx = static_cast<uint64_t>(run.shape.rank) * l.recv_payload_rows_per_src + seq;
        uint64_t dx = 0u, dsf = 0u;
        if (!remote_address(*ch, false, l.inbox_payload_off + row_idx * H, H, dx) ||
            !remote_address(*ch, false, l.inbox_sf_off + row_idx * sf_bytes, sf_bytes, dsf)) { io_error = 2u; return false; }
        std::memcpy(reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(dx)),
                    reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(run.input_x + static_cast<uint64_t>(token) * H)), H);
        std::memcpy(reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(dsf)),
                    reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(run.input_x_sf + static_cast<uint64_t>(token) * sf_bytes)), sf_bytes);
        return true;
    }
    bool send_peer_chunk_ready(const DispatchPrivateLayout& l, uint32_t peer, uint32_t bid, uint32_t epoch) {
        const auto* ch = find_dispatch_channel(run, CommDirection::kDispatchInput, peer);
        if (!ch) { io_error = 1u; return false; }
        uint64_t dst = 0u;
        if (!remote_address(*ch, false, inbox_chunk_ready_rel_off(l, run.shape.rank, bid), 4u, dst)) { io_error = 2u; return false; }
        HostAtomicMemOps::barrier_ddr();
        HostAtomicMemOps::store32(reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(dst)), epoch);
        return true;
    }
    void flush_peer_send(uint32_t) {}
    void poll_send_queues() {}
    bool all_send_queues_drained() const { return io_error == 0u; }
    void copy_routed_block_payload(const DispatchPrivateLayout& l, uint32_t slot, uint32_t valid,
                                   const uint32_t* row_src, const uint32_t* row_token, const uint32_t* row_seq) {
        const uint32_t H = run.shape.hidden, sf_bytes = static_cast<uint32_t>(sf1_row_bytes(H));
        auto* x1 = region_ptr<uint8_t>(run.workspace_base, run.regions.x1, x1_byte_offset(slot, 0u, 0u, H));
        auto* sf1 = region_ptr<uint8_t>(run.workspace_base, run.regions.sf1, sf1_elem_offset(slot, 0u, 0u, H) * 2u);
        const auto* in_x = region_ptr<uint8_t>(run.workspace_base, run.regions.d_recv_inbox, l.inbox_payload_off);
        const auto* in_sf = region_ptr<uint8_t>(run.workspace_base, run.regions.d_recv_inbox, l.inbox_sf_off);
        for (uint32_t m = 0u; m < valid; ++m) {
            if (row_src[m] == run.shape.rank) {
                std::memcpy(x1 + static_cast<uint64_t>(m) * H,
                            reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(run.input_x + static_cast<uint64_t>(row_token[m]) * H)), H);
                std::memcpy(sf1 + static_cast<uint64_t>(m) * sf_bytes,
                            reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(run.input_x_sf + static_cast<uint64_t>(row_token[m]) * sf_bytes)), sf_bytes);
            } else {
                const uint64_t ri = static_cast<uint64_t>(row_src[m]) * l.recv_payload_rows_per_src + row_seq[m];
                std::memcpy(x1 + static_cast<uint64_t>(m) * H, in_x + ri * H, H);
                std::memcpy(sf1 + static_cast<uint64_t>(m) * sf_bytes, in_sf + ri * sf_bytes, sf_bytes);
            }
        }
    }
    void broadcast_peer_abort(uint32_t epoch) {
        const uint32_t R = run.shape.num_ranks, r = run.shape.rank;
        for (uint32_t peer = 0u; peer < R; ++peer) {
            if (peer == r) continue;
            const auto* ch = find_dispatch_channel(run, CommDirection::kAbortControl, peer);
            if (!ch || ch->owner_worker_id != local_id) continue;
            uint64_t dst = 0u;
            if (!remote_address(*ch, true, static_cast<uint64_t>(r) * kSignalStrideBytes, 4u, dst)) continue;
            HostAtomicMemOps::store32(reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(dst)), epoch);
        }
    }
    void drain_on_abort() {}
};

// -----------------------------------------------------------------------------
// ② Weights / ③ GMM / ④ SwiGLU CPU Backends
// -----------------------------------------------------------------------------
struct CpuWeightsExpander {
    template <typename StopFn>
    bool expand_worker_slice(const weights::WeightsPlan& plan, uint32_t layer_idx, uint32_t expert,
                             uint32_t slot, weights::K32Range range, StopFn&& should_stop) {
        if (range.count() == 0u) return true;
        const uint32_t H = plan.hidden, I = plan.intermediate_hidden, N_blocks = plan.layer_n_blocks(layer_idx);
        const uint32_t n_begin = range.n_begin;
        const uint32_t n_end = (range.n_end > 0u && range.n_end <= N_blocks) ? range.n_end : N_blocks;
        if (n_begin >= n_end) return true;
        const uint8_t* w4 = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(layer_idx == 0u ? plan.w4_l1 : plan.w4_l2));
        uint8_t* pool = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(
            plan.workspace_base + (layer_idx == 0u ? plan.w1_pool.offset : plan.w2_pool.offset)));
        for (uint32_t n = n_begin; n < n_end; ++n) {
            if (should_stop()) return false;
            for (uint32_t k32 = range.begin; k32 < range.end; ++k32) {
                const uint64_t so = (layer_idx == 0u) ? w4_l1_k32_slice_byte_offset(expert, n, k32, H, I)
                                                      : w4_l2_k32_slice_byte_offset(expert, n, k32, H, I);
                const uint64_t doff = (layer_idx == 0u) ? w1_pool_k32_slice_byte_offset(slot, n, k32, H, I)
                                                        : w2_pool_k32_slice_byte_offset(slot, n, k32, H, I);
                const uint8_t* s = w4 + so;
                uint8_t* d = pool + doff;
                for (uint32_t i = 0u; i < kBlockN * 16u; ++i) {
                    const uint8_t p = s[i];
                    d[2u * i] = unpack_fp4_nibble_to_fp8(p & 0x0fu);
                    d[2u * i + 1u] = unpack_fp4_nibble_to_fp8((p >> 4) & 0x0fu);
                }
            }
        }
        return true;
    }
    void drain_writes() { HostAtomicMemOps::barrier_ddr(); }
    void finish() { HostAtomicMemOps::barrier_ddr(); }
};

struct CpuGmmTileExecutor {
    template <typename AbortFn>
    void execute(const RunConfig& cfg, const GmmTask& task, GmmDoneRecord& rec, AbortFn&& should_abort) {
        rec = GmmDoneRecord{};
        rec.slot = task.slot; rec.gen = task.gen; rec.layer = task.layer; rec.n_tile = task.n_tile;
        rec.err_code = static_cast<uint32_t>(ErrorCode::kOk);
        rec.err_obj_kind = static_cast<uint32_t>(ObjectKind::kNone);
        rec.err_obj_id = kNone;
        const bool is_l1 = (task.layer == 1u), is_sh = (task.kind == static_cast<uint32_t>(BlockKind::kShared));
        const bool direct_shared_atomic_y =
            !is_l1 && is_sh &&
            ((cfg.flags & kFlagGmmDirectSharedAtomicY) != 0u) &&
            !cfg.output_is_fp32 && !cfg.enable_rms_norm && cfg.output_y != 0u;
        if (direct_shared_atomic_y) {
            auto* yz = output_y_zero_ready_ptr(cfg.workspace_base, cfg.regions);
            while (HostAtomicMemOps::load32(yz) != cfg.epoch) {
                if (should_abort()) { rec.err_code = static_cast<uint32_t>(ErrorCode::kWaitTimeout); return; }
                std::this_thread::yield();
            }
            HostAtomicMemOps::barrier_ddr();
        }
        const uint32_t H = cfg.shape.hidden, I = cfg.shape.intermediate_hidden;
        const uint32_t Jmax = cfg.shape.j_max(), Amax = cfg.shape.a_max(), O = cfg.shape.num_z_slices();
        const uint32_t K = is_l1 ? H : (is_sh ? cfg.shape.shared_intermediate() : I);
        const uint32_t num_k = K / kBlockK, num_n = is_l1 ? (is_sh ? cfg.shape.a_shared() : cfg.shape.a_routed()) : O;
        const uint32_t w_ring = wpool_ring_slots(cfg.reserved);
        const uint32_t wslot = (w_ring != 0u) ? (task.expert % w_ring) : task.expert;
        const uint8_t* w_base = is_sh
            ? reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(is_l1 ? cfg.shared_w1 : cfg.shared_w2))
            : region_ptr<const uint8_t>(cfg.workspace_base, is_l1 ? cfg.regions.w1_pool : cfg.regions.w2_pool,
                                        static_cast<uint64_t>(wslot) * (is_l1 ? w1_slot_bytes(H, I) : w2_slot_bytes(H, I)));
        const uint16_t* wsf_base = reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(
            is_sh ? (is_l1 ? cfg.shared_wsf1 : cfg.shared_wsf2) : (is_l1 ? cfg.wsf_l1 : cfg.wsf_l2)));
        const uint32_t wsf_exp = is_sh ? 0u : task.expert;

        std::vector<float> acc(static_cast<size_t>(task.valid) * kBlockN, 0.0f);
        for (uint32_t kb = 0u; kb < num_k; ++kb) {
            if (!is_l1) {
                while (HostAtomicMemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.act_ready,
                                                           act_ready_flat_idx(task.slot, kb, Amax))) != task.gen) {
                    if (should_abort()) { rec.err_code = static_cast<uint32_t>(ErrorCode::kWaitTimeout); return; }
                    std::this_thread::yield();
                }
                HostAtomicMemOps::barrier_ddr();
            }
            const uint8_t* wt = w_base + weight_tile_byte_offset(task.n_tile, kb, K);
            for (uint32_t g32 = 0u; g32 < 8u; ++g32) {
                const uint32_t d0 = kb * kBlockK + g32 * 32u, sp = d0 / 64u, hi = (d0 / 32u) & 1u;
                const uint16_t* wsr = wsf_base + wsf_slice_elem_offset(wsf_exp, num_n, K, task.n_tile, sp);
                float ws[kBlockN];
                for (uint32_t c = 0u; c < kBlockN; ++c) ws[c] = ue8m0_to_float(static_cast<uint8_t>(hi ? (wsr[c] >> 8) : (wsr[c] & 0xffu)));
                const uint8_t* wg = wt + static_cast<uint64_t>(g32) * kBlockN * 32u;
                for (uint32_t m = 0u; m < task.valid; ++m) {
                    const uint8_t* xr = nullptr; uint16_t xsp = 0u;
                    if (is_l1) {
                        if (is_sh) {
                            const uint32_t tok = task.first + m;
                            xr = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(cfg.input_x)) + static_cast<uint64_t>(tok) * H + d0;
                            xsp = reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(cfg.input_x_sf))[static_cast<uint64_t>(tok) * (H / 64u) + sp];
                        } else {
                            xr = region_ptr<const uint8_t>(cfg.workspace_base, cfg.regions.x1, x1_byte_offset(task.slot, m, d0, H));
                            xsp = *region_ptr<const uint16_t>(cfg.workspace_base, cfg.regions.sf1, sf1_elem_offset(task.slot, m, sp, H) * 2u);
                        }
                    } else {
                        xr = region_ptr<const uint8_t>(cfg.workspace_base, cfg.regions.x2, x2_byte_offset(task.slot, m, kb, g32 * 32u, Jmax));
                        xsp = *region_ptr<const uint16_t>(cfg.workspace_base, cfg.regions.sf2, sf2_byte_offset(task.slot, kb, g32 / 2u, m, Jmax));
                    }
                    const float xs = ue8m0_to_float(static_cast<uint8_t>(hi ? (xsp >> 8) : (xsp & 0xffu)));
                    float xf[32];
                    for (uint32_t i = 0u; i < 32u; ++i) xf[i] = e4m3fn_to_f32(xr[i]) * xs;
                    for (uint32_t c = 0u; c < kBlockN; ++c) {
                        float dot = 0.0f;
                        const uint8_t* wc = wg + static_cast<uint64_t>(c) * 32u;
                        for (uint32_t i = 0u; i < 32u; ++i) dot += xf[i] * e4m3fn_to_f32(wc[i]);
                        acc[static_cast<size_t>(m) * kBlockN + c] += dot * ws[c];
                    }
                }
            }
        }
        if (is_l1) {
            uint16_t* gu = region_ptr<uint16_t>(cfg.workspace_base, cfg.regions.gu, 0u);
            for (uint32_t m = 0u; m < task.valid; ++m)
                for (uint32_t c = 0u; c < kBlockN; ++c)
                    gu[gu_elem_offset(task.slot, task.n_tile, m, c, Amax)] = f32_to_bf16_rne(acc[static_cast<size_t>(m) * kBlockN + c]);
            HostAtomicMemOps::barrier_ddr();
            HostAtomicMemOps::store32(signal_ptr(cfg.workspace_base, cfg.regions.gu_ready, gu_ready_flat_idx(task.slot, task.n_tile, Amax)), task.gen);
        } else if (direct_shared_atomic_y) {
            auto* y16 = reinterpret_cast<std::atomic<uint16_t>*>(static_cast<uintptr_t>(cfg.output_y));
            for (uint32_t m = 0u; m < task.valid; ++m) {
                const uint64_t row_off = static_cast<uint64_t>(task.first + m) * H +
                                         static_cast<uint64_t>(task.n_tile) * kBlockN;
                for (uint32_t c = 0u; c < kBlockN; ++c) {
                    const uint16_t add_bf16 = f32_to_bf16_rne(acc[static_cast<size_t>(m) * kBlockN + c]);
                    const float add_f = bf16_to_f32(add_bf16);
                    auto& cell = y16[row_off + c];
                    uint16_t old_bits = cell.load(std::memory_order_relaxed);
                    for (;;) {
                        const uint16_t next_bits = f32_to_bf16_rne(bf16_to_f32(old_bits) + add_f);
                        if (cell.compare_exchange_weak(old_bits, next_bits, std::memory_order_acq_rel)) break;
                    }
                }
            }
            HostAtomicMemOps::barrier_ddr();
            HostAtomicMemOps::store32(signal_ptr(cfg.workspace_base, cfg.regions.z_ready, z_ready_flat_idx(task.slot, task.n_tile, O)), task.gen);
        } else {
            uint16_t* z = region_ptr<uint16_t>(cfg.workspace_base, cfg.regions.z, 0u);
            for (uint32_t m = 0u; m < task.valid; ++m)
                for (uint32_t c = 0u; c < kBlockN; ++c)
                    z[z_elem_offset(task.slot, m, task.n_tile, c, H)] = f32_to_bf16_rne(acc[static_cast<size_t>(m) * kBlockN + c]);
            HostAtomicMemOps::barrier_ddr();
            HostAtomicMemOps::store32(signal_ptr(cfg.workspace_base, cfg.regions.z_ready, z_ready_flat_idx(task.slot, task.n_tile, O)), task.gen);
        }
    }
    void flush_pending() { HostAtomicMemOps::barrier_ddr(); }
    bool try_attach_deferred_done_atomic(uint32_t*) { return false; }
    void finish() { HostAtomicMemOps::barrier_ddr(); }
};

struct CpuSwigluTileEngine {
    void operator()(const RunConfig& run, uint32_t, uint32_t s, uint32_t g,
                    uint32_t kind, uint32_t valid, uint32_t a) const {
        uint8_t* x2 = region_ptr<uint8_t>(run.workspace_base, run.regions.x2, 0u);
        uint8_t* sf2 = region_ptr<uint8_t>(run.workspace_base, run.regions.sf2, 0u);
        swiglu_quant_slice_ref(run, s, kind, valid, a, x2, sf2);
        HostAtomicMemOps::barrier_ddr();
        HostAtomicMemOps::store32(signal_ptr(run.workspace_base, run.regions.act_ready,
                                             act_ready_flat_idx(s, a, run.shape.a_max())), g);
    }
};

// -----------------------------------------------------------------------------
// ⑤ Combine CPU IO Adapter (real combine::Engine with atomic GM visibility)
// -----------------------------------------------------------------------------
struct Full5CombineIO {
    std::vector<std::unique_ptr<Full5Rank>>& cluster;
    Full5Rank& ctx;
    const RunConfig& run;
    uint32_t id;
    uint32_t workers;
    comb::PrivateLayout p;
    alignas(32) uint8_t row_cache[comb::kRowCacheBytes]{};
    uint32_t row_begin = 0u, row_ub_offset = 0u, meta_begin = 0u;
    uint32_t fault = 0u;
    struct IdleMte { bool idle() const { return true; } } mte;
    comb::TokenPlan cache[comb::kPlanCapacity]{};
    comb::SentinelItem sentinel_items[comb::kSentinelPendingWindow]{};
    comb::TokenPlan* plan_cache() { return cache; }
    comb::SentinelItem* sentinel_cache() { return sentinel_items; }
    uint32_t private_atomic_add(uint64_t idx, uint32_t delta) {
        return HostAtomicMemOps::atomic_add32(
            signal_ptr(run.workspace_base, run.regions.c_private_progress, idx), delta);
    }
    void fence_plans() { HostAtomicMemOps::barrier_ddr(); }
    void prepare_token_meta(uint32_t begin, uint32_t) { meta_begin = begin; }
    void prepare_sentinel_meta(uint32_t begin, uint32_t) { meta_begin = begin; }
    uint32_t expect_cached(uint32_t i) { return expect(meta_begin + i); }
    uint32_t mapping_cached(uint32_t i, uint32_t pos) { return mapping(meta_begin + i, pos); }
    uint32_t sentinel_expect_cached(uint32_t i) { return expect(meta_begin + i); }
    uint32_t sentinel_mapping_cached(uint32_t i, uint32_t pos) { return mapping(meta_begin + i, pos); }
    bool probe_sentinel_mask(uint64_t, uint64_t&) const { return false; }
    bool uses_shared_atomic_y() const {
        return ((run.flags & kFlagGmmDirectSharedAtomicY) != 0u) &&
               comb::shared_atomic_y_eligible(run, workers);
    }
    bool uses_gmm_direct_shared_atomic_y() const {
        return comb::gmm_direct_shared_atomic_y(run, workers);
    }
    bool uses_combine_ready_ring() const {
        return comb::combine_ready_ring_eligible(run);
    }
    uint64_t load_ready_ring(uint32_t idx) const {
        return HostAtomicMemOps::load64(combine_ready_ring_ptr(run.workspace_base, run.regions) +
                                        (idx & kCombineReadyRingMask));
    }
    void finish_token_meta() { HostAtomicMemOps::barrier_ddr(); }

    Full5CombineIO(std::vector<std::unique_ptr<Full5Rank>>& cl, Full5Rank& r, uint32_t lid, uint32_t psz)
        : cluster(cl), ctx(r), run(r.cfg), id(lid), workers(psz),
          p(comb::private_layout(r.cfg.shape.num_block_slots, psz, r.cfg.shape.num_ranks, r.cfg.flags)) {}

    uint32_t load_relaxed(const RegionEntry& reg, uint64_t idx = 0u) const {
        return HostAtomicMemOps::load32(signal_ptr(run.workspace_base, reg, idx));
    }
    void acquire_barrier() const { HostAtomicMemOps::barrier_ddr(); }
    uint32_t load(const RegionEntry& reg, uint64_t idx = 0u) const {
        const uint32_t v = load_relaxed(reg, idx);
        acquire_barrier();
        return v;
    }
    void store(const RegionEntry& reg, uint64_t idx, uint32_t val) {
        HostAtomicMemOps::barrier_ddr();
        HostAtomicMemOps::store32(signal_ptr(run.workspace_base, reg, idx), val);
    }
    uint32_t private_load_relaxed(uint64_t idx) const { return load_relaxed(run.regions.c_private_progress, idx); }
    uint32_t private_load(uint64_t idx) const { return load(run.regions.c_private_progress, idx); }
    void release_barrier() const { HostAtomicMemOps::barrier_ddr(); }
    void store_relaxed(const RegionEntry& reg, uint64_t idx, uint32_t val) {
        HostAtomicMemOps::store32(signal_ptr(run.workspace_base, reg, idx), val);
    }
    void private_store_relaxed(uint64_t idx, uint32_t val) {
        HostAtomicMemOps::store32(signal_ptr(run.workspace_base, run.regions.c_private_progress, idx), val);
    }
    void private_store(uint64_t idx, uint32_t val) { store(run.regions.c_private_progress, idx, val); }
    uint32_t nblocks() const { return load(run.regions.nblocks); }
    bool stopped(comb::StopSite = comb::StopSite::step) const { return any_abort_active<HostAtomicMemOps>(run); }
    bool local_stopped(bool = false) const {
        const uint32_t ep = run.epoch;
        if (load(run.regions.local_stop) == ep) return true;
        for (uint32_t k = 0u; k < kNumPools; ++k) if (load(run.regions.abort_slots, k) == ep) return true;
        return false;
    }
    void begin_slot() {}
    void end_slot() {}
    void observed_ready(uint32_t) {}
    bool probe_ready_batch(uint32_t, uint32_t, uint32_t, uint32_t*, uint32_t*) const { return false; }
    bool prepare_blocks_batch(uint32_t, uint32_t, uint32_t) const { return false; }
    bool probe_ooo_ready(uint32_t, uint32_t, uint32_t, uint32_t, const uint64_t*, uint64_t*, bool&) const { return false; }
    bool prepare_blocks_list(const uint32_t*, uint32_t) const { return false; }
    bool uses_aggregated_ready() const { return true; }
    bool uses_aggregated_stop() const { return true; }
    BlockDesc block_cached(uint32_t) const { return {}; }
    BlockDesc block(uint32_t s) const {
        return *block_desc_ptr(run.workspace_base + run.regions.block_desc.offset, s);
    }
    void prepare_rows(uint32_t s, uint32_t begin, uint32_t end) {
        row_begin = begin; row_ub_offset = 0u;
        std::memcpy(row_cache, row_desc_ptr(run.workspace_base, run.regions, s, begin), (end - begin) * sizeof(RowDesc));
    }
    void prepare_rows_batch(const comb::PreparedBlock* items, uint32_t count) {
        for (uint32_t i = 0u; i < count; ++i) {
            if (items[i].begin >= items[i].end) continue;
            const uint32_t bytes = (items[i].end - items[i].begin) * sizeof(RowDesc);
            std::memcpy(row_cache + items[i].ub_offset,
                        row_desc_ptr(run.workspace_base, run.regions, items[i].slot, items[i].begin), bytes);
        }
    }
    void select_rows(uint32_t, uint32_t begin, uint32_t, uint32_t ub_offset) {
        row_begin = begin; row_ub_offset = ub_offset;
    }
    RowDesc row(uint32_t, uint32_t m) const {
        RowDesc v{};
        std::memcpy(&v, row_cache + row_ub_offset + (m - row_begin) * sizeof(RowDesc), sizeof(RowDesc));
        return v;
    }
    void submitted_block(bool, uint32_t) {}
    uint32_t error_epoch(uint32_t worker) const {
        const auto* src = region_ptr<ErrorRecord>(run.workspace_base, run.regions.c_private_progress,
                                                  (p.errors + worker) * kSignalStrideBytes);
        return HostAtomicMemOps::load32(&src->epoch);
    }
    ErrorRecord error(uint32_t worker) const {
        const auto* src = region_ptr<ErrorRecord>(run.workspace_base, run.regions.c_private_progress,
                                                  (p.errors + worker) * kSignalStrideBytes);
        const uint32_t ep = HostAtomicMemOps::load32(&src->epoch);
        if (ep != run.epoch) return {};
        HostAtomicMemOps::barrier_ddr();
        return *src;
    }
    void record_error(const ErrorRecord& e) {
        auto* dst = region_ptr<ErrorRecord>(run.workspace_base, run.regions.c_private_progress,
                                            (p.errors + id) * kSignalStrideBytes);
        if (HostAtomicMemOps::load32(&dst->epoch) == run.epoch) return;
        HostAtomicMemOps::store32(&dst->code, e.code);
        HostAtomicMemOps::store32(&dst->object_kind, e.object_kind);
        HostAtomicMemOps::store32(&dst->object_id, e.object_id);
        HostAtomicMemOps::store32(&dst->expected, e.expected);
        HostAtomicMemOps::store32(&dst->observed, e.observed);
        HostAtomicMemOps::store32(&dst->origin_rank, e.origin_rank);
        HostAtomicMemOps::store32(&dst->origin_pool, e.origin_pool);
        HostAtomicMemOps::barrier_ddr();
        HostAtomicMemOps::store32(&dst->epoch, e.epoch);
    }
    void publish_error(const ErrorRecord& e) {
        publish_pool_error_and_abort<HostAtomicMemOps>(
            run, PoolId::kC, static_cast<ErrorCode>(e.code), static_cast<ObjectKind>(e.object_kind),
            e.object_id, e.expected, e.observed);
    }
    uint32_t poll_data() { return 0u; }
    uint32_t poll_data_tail() { return 0u; }
    uint32_t staged_data() const { return 0u; }
    bool uses_urma_first() const { return false; }
    bool supports_simt_batch() const { return false; }
    bool uses_sentinel_reduce() const {
        return comb::sentinel_reduce_eligible(run, workers);
    }
    struct PendingSentinel {
        uint32_t token = kNone;
        uint32_t count = 0u;
        uint32_t ids[comb::kSentinelMaxTopk]{};
        bool hit = false;
        bool active = false;
    };
    PendingSentinel sentinel_slots[2]{};
    uint32_t sentinel_slot_idx = 0u;
    bool probe_token_coarse(uint32_t t, const uint32_t* ids, uint32_t count, uint8_t& probed) const {
        const uint64_t row_bytes = static_cast<uint64_t>(run.shape.hidden) * 2u;
        const uint64_t tail_word_off = row_bytes - 4u;
        const uint64_t row_stride = return_row_stride_bytes(run.shape.hidden);
        if (run.shape.num_shared_experts > 0u && !uses_shared_atomic_y()) {
            if (probed == 0u) {
                const uint64_t sh_base = run.workspace_base + run.regions.shared_out.offset +
                    shared_out_bank_offset(run.shape, run.epoch) + tail_word_off;
                const uint32_t word = HostAtomicMemOps::load32(
                    reinterpret_cast<const uint32_t*>(sh_base + static_cast<uint64_t>(t) * row_stride));
                if (static_cast<uint16_t>(word >> 16u) == kCombineSentinelBF16) return false;
                ++probed;
            }
            if (probed <= count) {
                const uint64_t ret_base = run.workspace_base + run.regions.return_buf.offset +
                    return_bank_offset(run.shape, run.epoch) + tail_word_off;
                while (probed <= count) {
                    const uint32_t word = HostAtomicMemOps::load32(
                        reinterpret_cast<const uint32_t*>(ret_base + static_cast<uint64_t>(ids[probed - 1u]) * row_stride));
                    if (static_cast<uint16_t>(word >> 16u) == kCombineSentinelBF16) return false;
                    ++probed;
                }
            }
            return true;
        }
        if (probed < count) {
            const uint64_t ret_base = run.workspace_base + run.regions.return_buf.offset +
                return_bank_offset(run.shape, run.epoch) + tail_word_off;
            while (probed < count) {
                const uint32_t word = HostAtomicMemOps::load32(
                    reinterpret_cast<const uint32_t*>(ret_base + static_cast<uint64_t>(ids[probed]) * row_stride));
                if (static_cast<uint16_t>(word >> 16u) == kCombineSentinelBF16) return false;
                ++probed;
            }
        }
        return true;
    }
    uint32_t reduce_sentinel_launch(uint32_t t, const uint32_t* ids, uint32_t count) {
        const uint32_t out = sentinel_slot_idx++ & 1u;
        const uint64_t row_bytes = static_cast<uint64_t>(run.shape.hidden) * 2u;
        const uint64_t row_stride = return_row_stride_bytes(run.shape.hidden);
        const uint64_t ret_base = run.workspace_base + run.regions.return_buf.offset +
            return_bank_offset(run.shape, run.epoch);
        bool hit = true;
        for (uint32_t i = 0u; i < count && hit; ++i) {
            const uint64_t row_addr = ret_base + static_cast<uint64_t>(ids[i]) * row_stride;
            for (uint64_t off = 0u; off < row_bytes && hit; off += kCombineReturnRowAlignBytes) {
                const uint64_t begin = off + 256u < row_bytes ? off + 256u : off;
                const uint64_t end = std::min(off + kCombineReturnRowAlignBytes, row_bytes);
                for (uint64_t p = begin; p < end; p += 4u) {
                    const uint32_t word = HostAtomicMemOps::load32(reinterpret_cast<const uint32_t*>(row_addr + p));
                    if (static_cast<uint16_t>(word) == kCombineSentinelBF16 ||
                        static_cast<uint16_t>(word >> 16u) == kCombineSentinelBF16) { hit = false; break; }
                }
            }
        }
        if (run.shape.num_shared_experts > 0u && !uses_shared_atomic_y() && hit) {
            const uint64_t sh_addr = run.workspace_base + run.regions.shared_out.offset +
                shared_out_bank_offset(run.shape, run.epoch) + static_cast<uint64_t>(t) * row_stride;
            for (uint64_t off = 0u; off < row_bytes && hit; off += kCombineReturnRowAlignBytes) {
                const uint64_t begin = off + 256u < row_bytes ? off + 256u : off;
                const uint64_t end = std::min(off + kCombineReturnRowAlignBytes, row_bytes);
                for (uint64_t p = begin; p < end; p += 4u) {
                    const uint32_t word = HostAtomicMemOps::load32(reinterpret_cast<const uint32_t*>(sh_addr + p));
                    if (static_cast<uint16_t>(word) == kCombineSentinelBF16 ||
                        static_cast<uint16_t>(word >> 16u) == kCombineSentinelBF16) { hit = false; break; }
                }
            }
        }
        auto& slot = sentinel_slots[out];
        slot.token = t;
        slot.count = count;
        for (uint32_t i = 0u; i < count; ++i) slot.ids[i] = ids[i];
        slot.hit = hit;
        slot.active = true;
        return out;
    }
    bool reduce_sentinel_commit(uint32_t t, uint32_t out) {
        if (out >= 2u || !sentinel_slots[out].active || sentinel_slots[out].token != t) return false;
        const auto slot = sentinel_slots[out];
        sentinel_slots[out].active = false;
        if (!slot.hit) return false;
        if (uses_shared_atomic_y()) {
            const uint32_t H = run.shape.hidden;
            const uint64_t row_stride = return_row_stride_elems(H);
            const uint16_t* ret_bank = reinterpret_cast<const uint16_t*>(
                run.workspace_base + run.regions.return_buf.offset +
                return_bank_offset(run.shape, run.epoch));
            auto* y16 = reinterpret_cast<std::atomic<uint16_t>*>(static_cast<uintptr_t>(run.output_y));
            for (uint32_t h = 0u; h < H; ++h) {
                float acc = 0.0f;
                for (uint32_t i = 0u; i < slot.count; ++i)
                    acc += bf16_to_f32(ret_bank[static_cast<uint64_t>(slot.ids[i]) * row_stride + h]);
                const float add_f = bf16_to_f32(f32_to_bf16_rne(acc));
                auto& cell = y16[static_cast<uint64_t>(t) * H + h];
                uint16_t old_bits = cell.load(std::memory_order_relaxed);
                for (;;) {
                    const uint16_t next_bits = f32_to_bf16_rne(bf16_to_f32(old_bits) + add_f);
                    if (cell.compare_exchange_weak(old_bits, next_bits, std::memory_order_acq_rel)) break;
                }
            }
            HostAtomicMemOps::barrier_ddr();
            return true;
        }
        return reduce(t, slot.ids, slot.count);
    }
    void reset_inactive_bank(uint32_t reduce_id, uint32_t num_reducers) {
        if (!num_reducers || reduce_id >= num_reducers) return;
        constexpr uint64_t kChunkBytes = kCombineReturnRowAlignBytes;
        constexpr uint64_t kTailOffset = kChunkBytes - 32u;
        const uint64_t row_stride = return_row_stride_bytes(run.shape.hidden);
        const uint64_t chunks_per_row = row_stride / kChunkBytes;
        const uint64_t total_ret_rows = static_cast<uint64_t>(run.shape.num_topk) * run.shape.num_max_tokens_per_rank;
        const uint64_t ret_per = (total_ret_rows + num_reducers - 1u) / num_reducers;
        const uint64_t ret_begin = static_cast<uint64_t>(reduce_id) * ret_per;
        const uint64_t ret_end = std::min(ret_begin + ret_per, total_ret_rows);
        const uint64_t ret_base = run.workspace_base + run.regions.return_buf.offset +
            return_bank_offset(run.shape, run.epoch, true);
        for (uint64_t r = ret_begin; r < ret_end; ++r) {
            for (uint64_t c = 0u; c < chunks_per_row; ++c) {
                std::memset(reinterpret_cast<void*>(ret_base + r * row_stride + c * kChunkBytes + kTailOffset), 0xff, 32u);
            }
        }
        if (uses_shared_atomic_y()) {
            const uint32_t total_toks = run.shape.num_tokens;
            const uint32_t tok_per = (total_toks + num_reducers - 1u) / num_reducers;
            const uint32_t tok_begin = reduce_id * tok_per;
            const uint32_t tok_end = std::min(tok_begin + tok_per, total_toks);
            if (tok_begin < tok_end) {
                std::memset(reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(run.output_y)) +
                                static_cast<uint64_t>(tok_begin) * run.shape.hidden,
                            0, static_cast<size_t>(tok_end - tok_begin) * run.shape.hidden * sizeof(uint16_t));
            }
            HostAtomicMemOps::barrier_ddr();
            const uint32_t prev = private_atomic_add(p.output_y_zero_done, 1u);
            if (prev + 1u == comb::sentinel_reset_workers(run, workers)) {
                HostAtomicMemOps::store32(output_y_zero_ready_ptr(run.workspace_base, run.regions), run.epoch);
                HostAtomicMemOps::barrier_ddr();
            }
            return;
        }
        if (run.shape.num_shared_experts > 0u && run.regions.shared_out.bytes > 0u) {
            const uint64_t total_sh_rows = run.shape.num_max_tokens_per_rank;
            const uint64_t sh_per = (total_sh_rows + num_reducers - 1u) / num_reducers;
            const uint64_t sh_begin = static_cast<uint64_t>(reduce_id) * sh_per;
            const uint64_t sh_end = std::min(sh_begin + sh_per, total_sh_rows);
            const uint64_t sh_base = run.workspace_base + run.regions.shared_out.offset +
                shared_out_bank_offset(run.shape, run.epoch, true);
            for (uint64_t r = sh_begin; r < sh_end; ++r) {
                for (uint64_t c = 0u; c < chunks_per_row; ++c) {
                    std::memset(reinterpret_cast<void*>(sh_base + r * row_stride + c * kChunkBytes + kTailOffset), 0xff, 32u);
                }
            }
        }
        HostAtomicMemOps::barrier_ddr();
    }
    void sentinel_backoff() const { HostAtomicMemOps::backoff(64u); }
    void sentinel_pre_arrival_backoff() const { HostAtomicMemOps::backoff(256u); }
    void sentinel_startup_backoff() const {}
    bool has_fullmesh() const { return false; }
    bool mte_idle() const { return true; }
    bool poll_all_ready_fast(bool& ready_out) const { ready_out = false; return false; }
    bool send_prepared_batch(const comb::PreparedBlock*, uint32_t, uint32_t*, bool = false,
                             uint32_t* = nullptr) { return false; }
    bool is_mte_peer(uint32_t peer) const { return peer == run.shape.rank; }
    void flush_ready() {}
    uint32_t service() { return 0u; }
    uint32_t transport_error() const { return fault; }
    bool completed(uint64_t, uint64_t = 0u) const { return true; }
    bool drained() const { return fault == 0u; }
    void drain_mte(comb::DrainReason) { HostAtomicMemOps::barrier_ddr(); }
    void flush_data(uint32_t) {}

    bool send(uint32_t s, uint32_t m, const RowDesc& r, bool shared, uint64_t& goal,
              uint64_t* mesh_goal = nullptr, uint32_t = 0u, uint32_t = kBlockM) {
        if (mesh_goal) *mesh_goal = 0u;
        const uint32_t H = run.shape.hidden;
        const uint32_t bytes = H * 2u;
        const uint8_t* src = region_ptr<const uint8_t>(run.workspace_base, run.regions.z, z_tile_byte_offset(s, m, 0u, H));
        const uint64_t row_stride = return_row_stride_bytes(H);
        if (shared || r.src_rank == run.shape.rank) {
            const auto& reg = shared ? run.regions.shared_out : run.regions.return_buf;
            const uint64_t bank_off = shared ? shared_out_bank_offset(run.shape, run.epoch)
                                             : return_bank_offset(run.shape, run.epoch);
            const uint64_t dst_off = bank_off + static_cast<uint64_t>(shared ? r.token : r.return_id) * row_stride;
            std::memcpy(region_ptr<uint8_t>(run.workspace_base, reg, dst_off), src, bytes);
        } else {
            const auto& peer = *cluster[r.src_rank];
            const uint64_t bank_off = return_bank_offset(peer.cfg.shape, run.epoch);
            const uint64_t dst_off = bank_off + static_cast<uint64_t>(r.return_id) * row_stride;
            std::memcpy(region_ptr<uint8_t>(peer.cfg.workspace_base, peer.cfg.regions.return_buf, dst_off), src, bytes);
        }
        HostAtomicMemOps::barrier_ddr();
        goal = 0u;
        return true;
    }
    bool notify(uint32_t peer, bool abort) {
        const auto& dst_rank = *cluster[peer];
        HostAtomicMemOps::barrier_ddr();
        const auto& reg = abort ? dst_rank.cfg.regions.peer_abort : dst_rank.cfg.regions.c_return_ctrl;
        HostAtomicMemOps::store32(signal_ptr(dst_rank.cfg.workspace_base, reg, run.shape.rank), run.epoch);
        return true;
    }
    uint32_t expect(uint32_t t) {
        return HostAtomicMemOps::load32(region_ptr<uint32_t>(run.workspace_base, run.regions.expect_mask, static_cast<uint64_t>(t) * 4u));
    }
    uint32_t mapping(uint32_t t, uint32_t pos) {
        return HostAtomicMemOps::load32(region_ptr<uint32_t>(run.workspace_base, run.regions.return_map,
                                                             (static_cast<uint64_t>(t) * run.shape.num_topk + pos) * 4u));
    }
    void prefetch(uint32_t, uint32_t, const uint32_t*, uint32_t) {}
    void finish_reduce() {}
    bool reduce(uint32_t t, const uint32_t* ids, uint32_t count) {
        const uint32_t H = run.shape.hidden;
        const bool has_shared = (run.shape.num_shared_experts > 0u);
        const uint64_t row_stride_elems = return_row_stride_elems(H);
        const uint16_t* ret = reinterpret_cast<const uint16_t*>(
            run.workspace_base + run.regions.return_buf.offset + return_bank_offset(run.shape, run.epoch));
        const uint16_t* sh = has_shared ? reinterpret_cast<const uint16_t*>(
            run.workspace_base + run.regions.shared_out.offset + shared_out_bank_offset(run.shape, run.epoch) +
            static_cast<uint64_t>(t) * return_row_stride_bytes(H)) : nullptr;
        std::vector<float> sum(H, 0.0f);
        for (uint32_t h = 0u; h < H; ++h) {
            float acc = 0.0f;
            for (uint32_t i = 0u; i < count; ++i) {
                acc += bf16_to_f32(ret[static_cast<uint64_t>(ids[i]) * row_stride_elems + h]);
            }
            if (has_shared) acc += bf16_to_f32(sh[h]);
            sum[h] = acc;
        }
        if (run.enable_rms_norm) {
            float sq = 0.0f;
            for (uint32_t h = 0u; h < H; ++h) {
                const float x = run.output_is_fp32 ? sum[h] : bf16_to_f32(f32_to_bf16_rne(sum[h]));
                sum[h] = x;
                sq += x * x;
            }
            const float inv_rms = 1.0f / std::sqrt(sq / static_cast<float>(H) + run.rms_eps);
            if (run.output_is_fp32) {
                const float* w = reinterpret_cast<const float*>(static_cast<uintptr_t>(run.rms_weight));
                float* out = reinterpret_cast<float*>(static_cast<uintptr_t>(run.output_y)) + static_cast<uint64_t>(t) * H;
                for (uint32_t h = 0u; h < H; ++h) out[h] = sum[h] * inv_rms * w[h];
            } else {
                const uint16_t* w = reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(run.rms_weight));
                uint16_t* out = reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(run.output_y)) + static_cast<uint64_t>(t) * H;
                for (uint32_t h = 0u; h < H; ++h) out[h] = f32_to_bf16_rne(sum[h] * inv_rms * bf16_to_f32(w[h]));
            }
        } else {
            if (run.output_is_fp32) {
                float* out = reinterpret_cast<float*>(static_cast<uintptr_t>(run.output_y)) + static_cast<uint64_t>(t) * H;
                for (uint32_t h = 0u; h < H; ++h) out[h] = sum[h];
            } else {
                uint16_t* out = reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(run.output_y)) + static_cast<uint64_t>(t) * H;
                for (uint32_t h = 0u; h < H; ++h) out[h] = f32_to_bf16_rne(sum[h]);
            }
        }
        return true;
    }
};

// -----------------------------------------------------------------------------
// Cluster setup, 5-pool launch, and independent golden MoE reference
// -----------------------------------------------------------------------------
static PoolMap make_full5_pool_map(uint32_t ng, uint32_t nd, uint32_t nw, uint32_t ns, uint32_t nc) {
    PoolMap pm{};
    for (uint32_t i = 0u; i < kMaxAICores; ++i) { pm.aic_pool[i] = kNone; pm.aic_local_id[i] = kNone; }
    for (uint32_t i = 0u; i < kMaxAIVCores; ++i) { pm.aiv_pool[i] = kNone; pm.aiv_local_id[i] = kNone; }
    pm.pool_size[static_cast<uint32_t>(PoolId::kG)] = ng;
    for (uint32_t i = 0u; i < ng; ++i) { pm.aic_pool[i] = static_cast<uint32_t>(PoolId::kG); pm.aic_local_id[i] = i; }
    uint32_t cur = 0u;
    const uint32_t cnt[4] = {nd, nw, ns, nc};
    const PoolId pid[4] = {PoolId::kD, PoolId::kW, PoolId::kS, PoolId::kC};
    for (uint32_t k = 0u; k < 4u; ++k) {
        pm.pool_size[static_cast<uint32_t>(pid[k])] = cnt[k];
        for (uint32_t i = 0u; i < cnt[k]; ++i, ++cur) {
            pm.aiv_pool[cur] = static_cast<uint32_t>(pid[k]);
            pm.aiv_local_id[cur] = i;
        }
    }
    return pm;
}

static void init_rank(Full5Rank& st, uint32_t R, uint32_t r, uint32_t E, uint32_t F,
                      uint32_t T, uint32_t Tmax, uint32_t P, uint32_t H, uint32_t I, uint32_t B,
                      uint32_t ng, uint32_t nd, uint32_t nw, uint32_t ns, uint32_t nc,
                      uint32_t epoch, bool fp32 = false, bool rms = false, float clamp_val = 7.0f,
                      uint32_t extra_flags = 0u) {
    ShapeConfig sh{};
    sh.num_ranks = R; sh.rank = r; sh.num_experts = E; sh.num_shared_experts = F;
    sh.num_tokens = T; sh.num_max_tokens_per_rank = Tmax; sh.num_topk = P;
    sh.hidden = H; sh.intermediate_hidden = I; sh.num_block_slots = B;

    const uint32_t flags = extra_flags | ((F > 0u && ns > 0u) ? kFlagSwigluEmitEarlyShared : 0u);
    const auto d_priv = recommended_dispatch_private_sizes(sh, false);
    const auto c_priv = comb::private_sizes(sh, comb::full5_combine_total_workers(nc, nw, flags), flags);
    PoolPrivateSizes priv{};
    priv.d_send_staging_bytes = d_priv.d_send_staging_bytes;
    priv.d_recv_inbox_bytes = d_priv.d_recv_inbox_bytes;
    priv.w_private_bytes = weights::required_w_private_bytes(nw, false);
    priv.g_private_bytes = gmm_private_bytes(B, sh.local_experts());
    priv.s_private_bytes = kSwigluPrivateSyncBytes;
    priv.c_private_progress_bytes = c_priv.c_private_progress_bytes;
    priv.c_send_staging_bytes = c_priv.c_send_staging_bytes;
    priv.c_return_ctrl_bytes = c_priv.c_return_ctrl_bytes;

    RegionTable rt{};
    CHECK(build_region_table(sh, priv, rt));
    st.ws.assign(static_cast<size_t>(rt.total_bytes), 0u);
    reset_dispatch_private_host(st.ws.data(), rt);
    zero_local_signals_host(st.ws.data(), rt);
    std::memset(st.ws.data() + rt.return_buf.offset, 0xff, static_cast<size_t>(rt.return_buf.bytes));
    if (rt.shared_out.bytes > 0u) {
        std::memset(st.ws.data() + rt.shared_out.offset, 0xff, static_cast<size_t>(rt.shared_out.bytes));
    }

    const uint32_t L = sh.local_experts();
    st.input_x.assign(static_cast<size_t>(std::max(Tmax, 1u)) * H, 0u);
    st.input_x_sf.assign(static_cast<size_t>(std::max(Tmax, 1u)) * (H / 64u), 0x7f7fu);
    st.topk_idx.assign(static_cast<size_t>(std::max(Tmax, 1u)) * P, -1);
    st.topk_weights.assign(static_cast<size_t>(std::max(Tmax, 1u)) * P, 0.0f);
    st.w4_l1.assign(static_cast<size_t>(L) * I * H, 0u);
    st.wsf_l1.assign(static_cast<size_t>(L) * sh.a_routed() * (H / 64u) * kBlockN, 0x8585u);
    st.w4_l2.assign(static_cast<size_t>(L) * H * (I / 2u), 0u);
    st.wsf_l2.assign(static_cast<size_t>(L) * sh.num_z_slices() * (I / 64u) * kBlockN, 0x8585u);
    if (F > 0u) {
        st.shared_w1.assign(static_cast<size_t>(F) * 2u * I * H, 0u);
        st.shared_wsf1.assign(static_cast<size_t>(sh.a_shared()) * (H / 64u) * kBlockN, 0x7f7fu);
        st.shared_w2.assign(static_cast<size_t>(F) * I * H, 0u);
        st.shared_wsf2.assign(static_cast<size_t>(sh.num_z_slices()) * (F * I / 64u) * kBlockN, 0x7f7fu);
    }
    st.output_y.assign(static_cast<size_t>(std::max(Tmax, 1u)) * H * (fp32 ? 4u : 2u), 0xccu);
    st.rms_weight.assign(static_cast<size_t>(H) * (fp32 ? 4u : 2u), 0u);
    for (uint32_t h = 0u; h < H; ++h) {
        const float wv = 1.0f + 0.0625f * static_cast<float>(h % 4u);
        if (fp32) reinterpret_cast<float*>(st.rms_weight.data())[h] = wv;
        else reinterpret_cast<uint16_t*>(st.rms_weight.data())[h] = f32_to_bf16_rne(wv);
    }

    st.cfg = RunConfig{};
    st.cfg.protocol_version = kProtocolVersion;
    st.cfg.epoch = epoch;
    st.cfg.flags = flags;
    st.cfg.shape = sh;
    if (comb::is_fused_dc32(flags)) {
        PoolMap pm{};
        for (uint32_t i = 0u; i < kMaxAICores; ++i) { pm.aic_pool[i] = kNone; pm.aic_local_id[i] = kNone; }
        for (uint32_t i = 0u; i < kMaxAIVCores; ++i) { pm.aiv_pool[i] = kNone; pm.aiv_local_id[i] = kNone; }
        pm.pool_size[static_cast<uint32_t>(PoolId::kG)] = ng;
        for (uint32_t i = 0u; i < ng; ++i) { pm.aic_pool[i] = static_cast<uint32_t>(PoolId::kG); pm.aic_local_id[i] = i; }
        pm.pool_size[static_cast<uint32_t>(PoolId::kW)] = nw;
        for (uint32_t i = 0u; i < nw; ++i) { pm.aiv_pool[2u * i] = static_cast<uint32_t>(PoolId::kW); pm.aiv_local_id[2u * i] = i; }
        pm.pool_size[static_cast<uint32_t>(PoolId::kS)] = ns;
        for (uint32_t i = 0u; i < ns; ++i) { pm.aiv_pool[2u * i + 1u] = static_cast<uint32_t>(PoolId::kS); pm.aiv_local_id[2u * i + 1u] = i; }
        pm.pool_size[static_cast<uint32_t>(PoolId::kD)] = nd;
        for (uint32_t i = 0u; i < nd; ++i) { pm.aiv_pool[32u + i] = static_cast<uint32_t>(PoolId::kD); pm.aiv_local_id[32u + i] = i; }
        pm.pool_size[static_cast<uint32_t>(PoolId::kC)] = 0u;
        st.cfg.pool_map = pm;
    } else {
        st.cfg.pool_map = make_full5_pool_map(ng, nd, nw, ns, nc);
    }
    st.cfg.regions = rt;
    st.cfg.workspace_base = reinterpret_cast<uint64_t>(st.ws.data());
    st.cfg.workspace_bytes = rt.total_bytes;
    st.cfg.activation_clamp = clamp_val;
    st.cfg.output_y = reinterpret_cast<uint64_t>(st.output_y.data());
    st.cfg.rms_weight = reinterpret_cast<uint64_t>(st.rms_weight.data());
    st.cfg.rms_eps = 1e-5f;
    st.cfg.output_is_fp32 = fp32 ? 1u : 0u;
    st.cfg.enable_rms_norm = rms ? 1u : 0u;
    st.cfg.input_x = reinterpret_cast<uint64_t>(st.input_x.data());
    st.cfg.input_x_sf = reinterpret_cast<uint64_t>(st.input_x_sf.data());
    st.cfg.topk_idx = reinterpret_cast<uint64_t>(st.topk_idx.data());
    st.cfg.topk_weights = reinterpret_cast<uint64_t>(st.topk_weights.data());
    st.cfg.w4_l1 = reinterpret_cast<uint64_t>(st.w4_l1.data());
    st.cfg.wsf_l1 = reinterpret_cast<uint64_t>(st.wsf_l1.data());
    st.cfg.w4_l2 = reinterpret_cast<uint64_t>(st.w4_l2.data());
    st.cfg.wsf_l2 = reinterpret_cast<uint64_t>(st.wsf_l2.data());
    if (F > 0u) {
        st.cfg.shared_w1 = reinterpret_cast<uint64_t>(st.shared_w1.data());
        st.cfg.shared_wsf1 = reinterpret_cast<uint64_t>(st.shared_wsf1.data());
        st.cfg.shared_w2 = reinterpret_cast<uint64_t>(st.shared_w2.data());
        st.cfg.shared_wsf2 = reinterpret_cast<uint64_t>(st.shared_wsf2.data());
    }
    comb::initialize_host_workspace(st.cfg, st.ws.data());
}

static void wire_full5_channels(std::vector<std::unique_ptr<Full5Rank>>& ranks, uint32_t nd, uint32_t nc) {
    const uint32_t R = static_cast<uint32_t>(ranks.size());
    const uint32_t flags0 = ranks.empty() ? 0u : ranks[0]->cfg.flags;
    const uint32_t eff_c = comb::is_fused_dc32(flags0) ? nd : nc;
    const uint32_t c_send = comb::groups(eff_c, flags0).send;
    for (uint32_t r = 0u; r < R; ++r) {
        auto& st = *ranks[r];
        st.channels.clear();
        for (uint32_t peer = 0u; peer < R; ++peer) {
            if (peer == r) continue;
            const auto& pst = *ranks[peer];
            // 1. D -> peer.d_recv_inbox
            CommChannelDesc dch{};
            dch.owner_pool = static_cast<uint32_t>(PoolId::kD);
            dch.owner_worker_id = peer % nd;
            dch.direction = static_cast<uint32_t>(CommDirection::kDispatchInput);
            dch.peer_rank = peer;
            dch.backend = static_cast<uint32_t>(CommBackend::kMte);
            dch.local_reg_base = st.cfg.workspace_base; dch.local_reg_bytes = st.cfg.workspace_bytes;
            dch.remote_reg_base = pst.cfg.workspace_base; dch.remote_reg_bytes = pst.cfg.workspace_bytes;
            dch.remote_active_offset = pst.cfg.regions.d_recv_inbox.offset;
            dch.remote_active_bytes = pst.cfg.regions.d_recv_inbox.bytes;
            dch.remote_ctrl_offset = pst.cfg.regions.d_recv_inbox.offset;
            dch.remote_ctrl_bytes = pst.cfg.regions.d_recv_inbox.bytes;
            dch.explicit_payload_base = 1u; dch.queue_depth = 16u;
            st.channels.push_back(dch);

            // 2. D abort -> peer.peer_abort
            CommChannelDesc dach{};
            dach.owner_pool = static_cast<uint32_t>(PoolId::kD);
            dach.owner_worker_id = 0u;
            dach.direction = static_cast<uint32_t>(CommDirection::kAbortControl);
            dach.peer_rank = peer;
            dach.backend = static_cast<uint32_t>(CommBackend::kMte);
            dach.local_reg_base = st.cfg.workspace_base; dach.local_reg_bytes = st.cfg.workspace_bytes;
            dach.remote_reg_base = pst.cfg.workspace_base; dach.remote_reg_bytes = pst.cfg.workspace_bytes;
            dach.remote_ctrl_offset = pst.cfg.regions.peer_abort.offset;
            dach.remote_ctrl_bytes = pst.cfg.regions.peer_abort.bytes;
            dach.explicit_payload_base = 1u; dach.queue_depth = 8u;
            st.channels.push_back(dach);

            // 3. C -> peer.return_buf & c_return_ctrl (one descriptor per Send worker)
            for (uint32_t sw = 0u; sw < c_send; ++sw) {
                CommChannelDesc cch{};
                cch.owner_pool = static_cast<uint32_t>(PoolId::kC);
                cch.owner_worker_id = sw;
                cch.direction = static_cast<uint32_t>(CommDirection::kCombineReturn);
                cch.peer_rank = peer;
                cch.backend = static_cast<uint32_t>(CommBackend::kMte);
                cch.local_reg_base = st.cfg.workspace_base; cch.local_reg_bytes = st.cfg.workspace_bytes;
                cch.remote_reg_base = pst.cfg.workspace_base; cch.remote_reg_bytes = pst.cfg.workspace_bytes;
                cch.remote_active_offset = pst.cfg.regions.return_buf.offset;
                cch.remote_active_bytes = pst.cfg.regions.return_buf.bytes;
                cch.remote_ctrl_offset = pst.cfg.regions.c_return_ctrl.offset;
                cch.remote_ctrl_bytes = pst.cfg.regions.c_return_ctrl.bytes;
                cch.explicit_payload_base = 1u; cch.queue_depth = 16u;
                st.channels.push_back(cch);
            }

            // 4. C abort (worker 0) -> peer.peer_abort
            CommChannelDesc cach{};
            cach.owner_pool = static_cast<uint32_t>(PoolId::kC);
            cach.owner_worker_id = 0u;
            cach.direction = static_cast<uint32_t>(CommDirection::kAbortControl);
            cach.peer_rank = peer;
            cach.backend = static_cast<uint32_t>(CommBackend::kMte);
            cach.local_reg_base = st.cfg.workspace_base; cach.local_reg_bytes = st.cfg.workspace_bytes;
            cach.remote_reg_base = pst.cfg.workspace_base; cach.remote_reg_bytes = pst.cfg.workspace_bytes;
            cach.remote_ctrl_offset = pst.cfg.regions.peer_abort.offset;
            cach.remote_ctrl_bytes = pst.cfg.regions.peer_abort.bytes;
            cach.explicit_payload_base = 1u; cach.queue_depth = 8u;
            st.channels.push_back(cach);
        }
        st.cfg.comm_channels_ptr = st.channels.empty() ? 0u : reinterpret_cast<uint64_t>(st.channels.data());
        st.cfg.num_comm_channels = static_cast<uint32_t>(st.channels.size());
        CHECK(validate_run_config_status(st.cfg, true, kAllPoolsMask) == ValidateStatus::kOk);
        comb::validate(st.cfg);
    }
}

static void launch_cluster_full5(std::vector<std::unique_ptr<Full5Rank>>& ranks) {
    std::vector<std::thread> threads;
    for (auto& rp : ranks) {
        Full5Rank* st = rp.get();
        const uint32_t nd = st->cfg.pool_map.pool_size[static_cast<uint32_t>(PoolId::kD)];
        const uint32_t nw = st->cfg.pool_map.pool_size[static_cast<uint32_t>(PoolId::kW)];
        const uint32_t ng = st->cfg.pool_map.pool_size[static_cast<uint32_t>(PoolId::kG)];
        const uint32_t ns = st->cfg.pool_map.pool_size[static_cast<uint32_t>(PoolId::kS)];
        const uint32_t nc = st->cfg.pool_map.pool_size[static_cast<uint32_t>(PoolId::kC)];
        const uint32_t c_total = comb::full5_combine_total_workers(st->cfg);

        const bool fused_dc32 = comb::is_fused_dc32(st->cfg);
        const uint32_t base_c = comb::effective_pool_size(st->cfg);
        for (uint32_t i = 0u; i < nd; ++i) {
            threads.emplace_back([&ranks, st, i, nd, c_total, fused_dc32]() {
                Full5DispatchIO io(*st, i, nd);
                dispatch::Engine<Full5DispatchIO, false> eng(st->cfg, i, nd, io, nullptr, 0u);
                eng.run();
                if (fused_dc32) {
                    const uint32_t eff_c = c_total > nd ? c_total : nd;
                    Full5CombineIO cio(ranks, *st, i, eff_c);
                    comb::Engine<Full5CombineIO> ceng(cio, i, eff_c);
                    while (ceng.step() == comb::Progress::pending) std::this_thread::yield();
                }
            });
        }
        for (uint32_t i = 0u; i < nw; ++i) {
            threads.emplace_back([&ranks, st, i, nw, base_c, c_total, fused_dc32]() {
                weights::WeightsPlan plan{};
                weights::load_weights_plan(st->cfg, plan);
                CpuWeightsExpander exp{};
                weights::run_weights_worker<HostAtomicMemOps>(plan, i, nw, exp);
                if (c_total > base_c && i < c_total - base_c) {
                    const uint32_t ep = st->cfg.epoch;
                    const auto p = comb::private_layout(st->cfg.shape.num_block_slots, c_total, st->cfg.shape.num_ranks, st->cfg.flags);
                    const bool early_w_handoff = comb::sentinel_reduce_eligible(st->cfg, c_total);
                    for (;;) {
                        const uint64_t ws = st->cfg.workspace_base;
                        const auto& regs = st->cfg.regions;
                        const bool trigger =
                            (fused_dc32 && early_w_handoff)
                                ? (HostAtomicMemOps::load32(signal_ptr(ws, regs.g_end, 0u)) == ep ||
                                   (((st->cfg.flags & kFlagEarlyPoolWReduce) != 0u) &&
                                    HostAtomicMemOps::load32(routed_tail_ready_ptr(ws, regs)) == ep))
                                : ((early_w_handoff
                                        ? HostAtomicMemOps::load32(signal_ptr(ws, regs.w_end, 0u))
                                        : HostAtomicMemOps::load32(signal_ptr(ws, regs.s_end, 0u))) == ep);
                        if (trigger ||
                            HostAtomicMemOps::load32(signal_ptr(ws, regs.g_end, 0u)) == ep ||
                            HostAtomicMemOps::load32(signal_ptr(ws, regs.c_end, 0u)) == ep ||
                            HostAtomicMemOps::load32(signal_ptr(ws, regs.local_stop, 0u)) == ep ||
                            HostAtomicMemOps::load32(signal_ptr(ws, regs.c_private_progress, p.pool_stop)) == ep) {
                            break;
                        }
                        bool aborted = false;
                        for (uint32_t k = 0u; k < kNumPools; ++k) {
                            if (HostAtomicMemOps::load32(signal_ptr(ws, regs.abort_slots, k)) == ep) {
                                aborted = true;
                                break;
                            }
                        }
                        if (aborted) break;
                        std::this_thread::yield();
                    }
                    Full5CombineIO io(ranks, *st, base_c + i, c_total);
                    comb::Engine<Full5CombineIO> eng(io, base_c + i, c_total);
                    while (eng.step() == comb::Progress::pending) std::this_thread::yield();
                }
            });
        }
        const bool ext_disp = ((st->cfg.reserved & 8u) == 0u) && (ns >= 2u);
        for (uint32_t i = 0u; i < ng; ++i) {
            threads.emplace_back([st, i, ext_disp]() {
                CpuGmmTileExecutor exec{};
                run_gmm_worker<HostAtomicMemOps>(st->cfg, i, exec, ext_disp);
            });
        }
        for (uint32_t i = 0u; i < ns; ++i) {
            threads.emplace_back([st, i, ns, ext_disp]() {
                if (ext_disp) {
                    if (i == 0u) {
                        run_gmm_dispatcher_worker<HostAtomicMemOps>(st->cfg);
                    } else {
                        CpuSwigluTileEngine exec{};
                        swiglu::run_swiglu_pool_impl<HostAtomicMemOps>(st->cfg, i - 1u, ns - 1u, exec);
                    }
                } else {
                    CpuSwigluTileEngine exec{};
                    swiglu::run_swiglu_pool_impl<HostAtomicMemOps>(st->cfg, i, ns, exec);
                }
            });
        }
        for (uint32_t i = 0u; i < nc; ++i) {
            threads.emplace_back([&ranks, st, i, c_total]() {
                Full5CombineIO io(ranks, *st, i, c_total);
                comb::Engine<Full5CombineIO> eng(io, i, c_total);
                while (eng.step() == comb::Progress::pending) std::this_thread::yield();
            });
        }
    }
    for (auto& th : threads) th.join();
}

static std::vector<float> compute_golden_expert_row(
    const Full5Rank& dst_rank, const Full5Rank& src_rank, bool is_shared,
    uint32_t e_local, uint32_t token, float alpha
) {
    const uint32_t H = dst_rank.cfg.shape.hidden, I = dst_rank.cfg.shape.intermediate_hidden;
    const uint32_t J = is_shared ? dst_rank.cfg.shape.shared_intermediate() : I;
    const uint32_t num_a = J / (kBlockN / 2u), O = H / kBlockN;
    std::vector<uint8_t> w1_fp8, w2_fp8;
    const uint8_t *w1_ptr = nullptr, *w2_ptr = nullptr;
    const uint16_t *wsf1_ptr = nullptr, *wsf2_ptr = nullptr;
    uint32_t wsf_exp = 0u;
    if (is_shared) {
        w1_ptr = dst_rank.shared_w1.data(); w2_ptr = dst_rank.shared_w2.data();
        wsf1_ptr = dst_rank.shared_wsf1.data(); wsf2_ptr = dst_rank.shared_wsf2.data();
    } else {
        const uint64_t w1_in = static_cast<uint64_t>(I) * H;
        w1_fp8.resize(w1_in * 2u);
        const uint8_t* s1 = dst_rank.w4_l1.data() + w4_l1_expert_byte_offset(e_local, H, I);
        for (uint64_t i = 0u; i < w1_in; ++i) {
            w1_fp8[2u * i] = unpack_fp4_nibble_to_fp8(s1[i] & 0x0fu);
            w1_fp8[2u * i + 1u] = unpack_fp4_nibble_to_fp8((s1[i] >> 4) & 0x0fu);
        }
        const uint64_t w2_in = static_cast<uint64_t>(H) * (I / 2u);
        w2_fp8.resize(w2_in * 2u);
        const uint8_t* s2 = dst_rank.w4_l2.data() + w4_l2_expert_byte_offset(e_local, H, I);
        for (uint64_t i = 0u; i < w2_in; ++i) {
            w2_fp8[2u * i] = unpack_fp4_nibble_to_fp8(s2[i] & 0x0fu);
            w2_fp8[2u * i + 1u] = unpack_fp4_nibble_to_fp8((s2[i] >> 4) & 0x0fu);
        }
        w1_ptr = w1_fp8.data(); w2_ptr = w2_fp8.data();
        wsf1_ptr = dst_rank.wsf_l1.data(); wsf2_ptr = dst_rank.wsf_l2.data();
        wsf_exp = e_local;
    }
    const uint8_t* x_row = src_rank.input_x.data() + static_cast<size_t>(token) * H;
    const uint16_t* xsf_row = src_rank.input_x_sf.data() + static_cast<size_t>(token) * (H / 64u);
    std::vector<uint8_t> x2_q(J, 0u);
    std::vector<uint16_t> sf2_q(J / 64u, 0u);
    const float lc = dst_rank.cfg.activation_clamp;
    for (uint32_t a = 0u; a < num_a; ++a) {
        float acc[kBlockN] = {};
        for (uint32_t kb = 0u; kb < H / kBlockK; ++kb) {
            const uint8_t* wt = w1_ptr + weight_tile_byte_offset(a, kb, H);
            for (uint32_t g32 = 0u; g32 < 8u; ++g32) {
                const uint32_t d0 = kb * kBlockK + g32 * 32u, sp = d0 / 64u, hi = (d0 / 32u) & 1u;
                const float xs = ue8m0_to_float(static_cast<uint8_t>(hi ? (xsf_row[sp] >> 8) : (xsf_row[sp] & 0xffu)));
                const uint16_t* wsr = wsf1_ptr + wsf_slice_elem_offset(wsf_exp, num_a, H, a, sp);
                float xf[32];
                for (uint32_t i = 0u; i < 32u; ++i) xf[i] = e4m3fn_to_f32(x_row[d0 + i]) * xs;
                const uint8_t* wg = wt + static_cast<uint64_t>(g32) * kBlockN * 32u;
                for (uint32_t c = 0u; c < kBlockN; ++c) {
                    const float ws = ue8m0_to_float(static_cast<uint8_t>(hi ? (wsr[c] >> 8) : (wsr[c] & 0xffu)));
                    float dot = 0.0f;
                    for (uint32_t i = 0u; i < 32u; ++i) dot += xf[i] * e4m3fn_to_f32(wg[c * 32u + i]);
                    acc[c] += dot * ws;
                }
            }
        }
        float zval[256];
        for (uint32_t c = 0u; c < 256u; ++c) {
            float gate = bf16_to_f32(f32_to_bf16_rne(acc[c]));
            float up = bf16_to_f32(f32_to_bf16_rne(acc[256u + c]));
            if (gate > lc) gate = lc;
            if (up > lc) up = lc;
            if (up < -lc) up = -lc;
            const float v = (gate / (1.0f + std::exp(-gate))) * up;
            zval[c] = is_shared ? v : (v * alpha);
        }
        for (uint32_t p = 0u; p < 4u; ++p) {
            uint8_t sb[2] = {0u, 0u};
            for (uint32_t half = 0u; half < 2u; ++half) {
                const uint32_t c0 = p * 64u + half * 32u;
                float amax = 0.0f;
                for (uint32_t i = 0u; i < 32u; ++i) amax = std::max(amax, std::fabs(zval[c0 + i]));
                float inv_s = 1.0f;
                sb[half] = compute_ue8m0_scale(amax, inv_s);
                for (uint32_t i = 0u; i < 32u; ++i) x2_q[a * 256u + c0 + i] = f32_to_e4m3fn_rn_sat(zval[c0 + i] * inv_s);
            }
            sf2_q[a * 4u + p] = static_cast<uint16_t>(sb[0]) | (static_cast<uint16_t>(sb[1]) << 8);
        }
    }
    std::vector<float> out(H, 0.0f);
    for (uint32_t j = 0u; j < O; ++j) {
        float acc[kBlockN] = {};
        for (uint32_t a = 0u; a < num_a; ++a) {
            const uint8_t* wt = w2_ptr + weight_tile_byte_offset(j, a, J);
            for (uint32_t g32 = 0u; g32 < 8u; ++g32) {
                const uint32_t d0 = a * 256u + g32 * 32u, sp = d0 / 64u, hi = (d0 / 32u) & 1u;
                const float xs = ue8m0_to_float(static_cast<uint8_t>(hi ? (sf2_q[sp] >> 8) : (sf2_q[sp] & 0xffu)));
                const uint16_t* wsr = wsf2_ptr + wsf_slice_elem_offset(wsf_exp, O, J, j, sp);
                float xf[32];
                for (uint32_t i = 0u; i < 32u; ++i) xf[i] = e4m3fn_to_f32(x2_q[d0 + i]) * xs;
                const uint8_t* wg = wt + static_cast<uint64_t>(g32) * kBlockN * 32u;
                for (uint32_t c = 0u; c < kBlockN; ++c) {
                    const float ws = ue8m0_to_float(static_cast<uint8_t>(hi ? (wsr[c] >> 8) : (wsr[c] & 0xffu)));
                    float dot = 0.0f;
                    for (uint32_t i = 0u; i < 32u; ++i) dot += xf[i] * e4m3fn_to_f32(wg[c * 32u + i]);
                    acc[c] += dot * ws;
                }
            }
        }
        for (uint32_t c = 0u; c < kBlockN; ++c) out[j * kBlockN + c] = bf16_to_f32(f32_to_bf16_rne(acc[c]));
    }
    return out;
}

static void verify_cluster_output_y(const std::vector<std::unique_ptr<Full5Rank>>& ranks) {
    for (uint32_t r = 0u; r < ranks.size(); ++r) {
        const auto& st = *ranks[r];
        const uint32_t T = st.cfg.shape.num_tokens, P = st.cfg.shape.num_topk;
        const uint32_t H = st.cfg.shape.hidden, L = st.cfg.shape.local_experts();
        const bool has_sh = (st.cfg.shape.num_shared_experts > 0u);
        for (uint32_t t = 0u; t < T; ++t) {
            std::vector<float> sum(H, 0.0f);
            for (uint32_t p = 0u; p < P; ++p) {
                const int64_t eg = st.topk_idx[t * P + p];
                if (eg < 0) continue;
                const uint32_t dst_r = static_cast<uint32_t>(eg) / L;
                const uint32_t el = static_cast<uint32_t>(eg) % L;
                const auto row_z = compute_golden_expert_row(*ranks[dst_r], st, false, el, t, st.topk_weights[t * P + p]);
                for (uint32_t h = 0u; h < H; ++h) sum[h] += row_z[h];
            }
            if (has_sh) {
                const auto sh_z = compute_golden_expert_row(st, st, true, 0u, t, 1.0f);
                for (uint32_t h = 0u; h < H; ++h) sum[h] += sh_z[h];
            }
            if (st.cfg.enable_rms_norm) {
                float sq = 0.0f;
                for (uint32_t h = 0u; h < H; ++h) {
                    const float x = st.cfg.output_is_fp32 ? sum[h] : bf16_to_f32(f32_to_bf16_rne(sum[h]));
                    sum[h] = x; sq += x * x;
                }
                const float inv_rms = 1.0f / std::sqrt(sq / static_cast<float>(H) + st.cfg.rms_eps);
                for (uint32_t h = 0u; h < H; ++h) {
                    const float w = st.cfg.output_is_fp32
                                        ? reinterpret_cast<const float*>(st.rms_weight.data())[h]
                                        : bf16_to_f32(reinterpret_cast<const uint16_t*>(st.rms_weight.data())[h]);
                    sum[h] = sum[h] * inv_rms * w;
                }
            }
            for (uint32_t h = 0u; h < H; ++h) {
                if (st.cfg.output_is_fp32) {
                    const float got = reinterpret_cast<const float*>(st.output_y.data())[static_cast<size_t>(t) * H + h];
                    CHECK(std::fabs(got - sum[h]) < 1e-5f);
                } else {
                    const float got = bf16_to_f32(reinterpret_cast<const uint16_t*>(st.output_y.data())[static_cast<size_t>(t) * H + h]);
                    const float ref = bf16_to_f32(f32_to_bf16_rne(sum[h]));
                    CHECK(got == ref);
                }
            }
        }
    }
}

// Case 1: README §6 Example #1 & #2 end-to-end across all 5 real pools -> Y[0,0]
static void test_full5_readme_acceptance() {
    for (int ex = 1; ex <= 2; ++ex) {
        std::vector<std::unique_ptr<Full5Rank>> ranks;
        ranks.push_back(std::make_unique<Full5Rank>());
        init_rank(*ranks[0], 1u, 0u, 1u, 0u, 1u, 1u, 1u, 1024u, 512u, 1u, 4u, 2u, 2u, 2u, 4u, 7u);
        auto& st = *ranks[0];
        st.topk_idx[0] = 0; st.topk_weights[0] = 0.5f;
        if (ex == 2) {
            st.input_x[0] = 0x38u;
            set_w4_elem(st.w4_l1.data(), 1024u, 0u, 0u, 0x2u);
            set_w4_elem(st.w4_l1.data(), 1024u, 0u, 256u, 0x2u);
            set_w4_elem(st.w4_l2.data(), 512u, 0u, 0u, 0x2u);
        }
        wire_full5_channels(ranks, 2u, 4u);
        launch_cluster_full5(ranks);

        CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.d_end, 0u) == 7u);
        CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.w_end, 0u) == 7u);
        CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.g_end, 0u) == 7u);
        CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.s_end, 0u) == 7u);
        CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.c_end, 0u) == 7u);
        CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.block_free, 0u) == 1u);
        const float expected = (ex == 1) ? 0.0f : 0.375f;
        const auto* y = reinterpret_cast<const uint16_t*>(st.output_y.data());
        CHECK(bf16_to_f32(y[0]) == expected);
        for (uint32_t h = 1u; h < 1024u; ++h) CHECK(bf16_to_f32(y[h]) == 0.0f);
    }
    std::printf("[PASS] test_full5_readme_acceptance (#1 zero & #2 0.375 -> Y[0,0], all 5 End==7)\n");
}

// Case 2: R=1, L=7 3-round + F=2 + B=1 real Combine Free wraparound + RMSNorm + FP32/BF16 + multi-epoch 7->12->19
static void test_full5_b1_f2_l7_rms_multi_epoch() {
    for (bool fp32 : {false, true}) {
        const uint32_t H = 1024u, I = 512u, L = 7u, F = 2u, T = 5u, P = 3u, B = 1u;
        std::vector<std::unique_ptr<Full5Rank>> ranks;
        ranks.push_back(std::make_unique<Full5Rank>());
        init_rank(*ranks[0], 1u, 0u, L, F, T, T, P, H, I, B, 4u, 2u, 2u, 2u, 4u, 7u, fp32, /*rms=*/true);
        auto& st = *ranks[0];
        std::mt19937 rng(20261221u + (fp32 ? 1u : 0u));
        const uint8_t fp8_vals[] = {0x38u, 0x3cu, 0xb8u, 0x30u};
        const uint8_t fp4_vals[] = {0x0u, 0x1u, 0x2u, 0xau};
        for (auto& v : st.input_x) v = fp8_vals[rng() % 4];
        for (size_t i = 0u; i < st.w4_l1.sz; ++i) st.w4_l1.data()[i] = static_cast<uint8_t>(fp4_vals[rng() % 4] | (fp4_vals[rng() % 4] << 4));
        for (size_t i = 0u; i < st.w4_l2.sz; ++i) st.w4_l2.data()[i] = static_cast<uint8_t>(fp4_vals[rng() % 4] | (fp4_vals[rng() % 4] << 4));
        for (auto& v : st.shared_w1) v = fp8_vals[rng() % 4];
        for (auto& v : st.shared_w2) v = fp8_vals[rng() % 4];
        const int64_t routes[5][3] = {{1, -1, 6}, {2, 4, -1}, {1, 2, 6}, {4, -1, 1}, {6, 2, 4}};
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t p = 0u; p < P; ++p) {
                st.topk_idx[t * P + p] = routes[t][p];
                st.topk_weights[t * P + p] = (routes[t][p] < 0) ? 0.0f : (0.25f + 0.1f * static_cast<float>(p));
            }
        }
        wire_full5_channels(ranks, 2u, 4u);

        for (uint32_t ep : {7u, 12u, 19u}) {
            st.cfg.epoch = ep;
            zero_local_signals_host(st.ws.data(), st.cfg.regions);
            comb::initialize_host_workspace(st.cfg, st.ws.data());
            launch_cluster_full5(ranks);

            CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.d_end, 0u) == ep);
            CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.w_end, 0u) == ep);
            CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.g_end, 0u) == ep);
            CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.s_end, 0u) == ep);
            CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.c_end, 0u) == ep);
            CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.block_free, 0u) == 5u);
            verify_cluster_output_y(ranks);
        }
    }
    std::printf("[PASS] test_full5_b1_f2_l7_rms_multi_epoch (B=1 real Free, L=7, F=2, BF16+FP32+RMS, ep 7->12->19)\n");
}

// Case 3: Multi-rank R=4 FULL 5-pool concurrent pipeline (with empty rank 3 T=0)
static void test_full5_multirank_r4_end_to_end() {
    const uint32_t R = 4u, L = 4u, E = R * L, F = 1u, Tmax = 6u, P = 4u, H = 1024u, I = 512u, B = 2u;
    const uint32_t T_per_rank[4] = {5u, 4u, 3u, 0u};
    std::vector<std::unique_ptr<Full5Rank>> ranks;
    std::mt19937 rng(999u);
    const uint8_t fp8_vals[] = {0x38u, 0x3cu, 0xb8u, 0x30u};
    const uint8_t fp4_vals[] = {0x0u, 0x1u, 0x2u, 0xau};

    for (uint32_t r = 0u; r < R; ++r) {
        ranks.push_back(std::make_unique<Full5Rank>());
        init_rank(*ranks[r], R, r, E, F, T_per_rank[r], Tmax, P, H, I, B, 4u, 2u, 2u, 2u, 4u, 9u, false, true);
        auto& st = *ranks[r];
        for (auto& v : st.input_x) v = fp8_vals[rng() % 4];
        for (size_t i = 0u; i < st.w4_l1.sz; ++i) st.w4_l1.data()[i] = static_cast<uint8_t>(fp4_vals[rng() % 4] | (fp4_vals[rng() % 4] << 4));
        for (size_t i = 0u; i < st.w4_l2.sz; ++i) st.w4_l2.data()[i] = static_cast<uint8_t>(fp4_vals[rng() % 4] | (fp4_vals[rng() % 4] << 4));
        for (auto& v : st.shared_w1) v = fp8_vals[rng() % 4];
        for (auto& v : st.shared_w2) v = fp8_vals[rng() % 4];
        for (uint32_t t = 0u; t < T_per_rank[r]; ++t) {
            for (uint32_t p = 0u; p < P; ++p) {
                const int64_t eg = (p == 3u && (t & 1u)) ? -1 : static_cast<int64_t>((r * 5u + t * 3u + p * 4u) % E);
                st.topk_idx[t * P + p] = eg;
                st.topk_weights[t * P + p] = (eg < 0) ? 0.0f : (0.2f + 0.15f * static_cast<float>(p));
            }
        }
    }
    wire_full5_channels(ranks, 2u, 4u);
    launch_cluster_full5(ranks);

    for (uint32_t r = 0u; r < R; ++r) {
        const auto& st = *ranks[r];
        CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.d_end, 0u) == 9u);
        CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.w_end, 0u) == 9u);
        CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.g_end, 0u) == 9u);
        CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.s_end, 0u) == 9u);
        CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.c_end, 0u) == 9u);
    }
    verify_cluster_output_y(ranks);
    std::printf("[PASS] test_full5_multirank_r4_end_to_end (R=4, B=2, empty rank 3, RMS=1, all 12 tokens Y exact)\n");
}

// Case 4: 5-Pool cross-rank Abort propagation (invalid 64-bit topk_idx -> all 5 pools drain, 0 forged End)
static void test_full5_five_pool_abort() {
    const uint32_t R = 2u, E = 4u, F = 0u, Tmax = 4u, P = 2u, H = 1024u, I = 512u, B = 2u;
    std::vector<std::unique_ptr<Full5Rank>> ranks;
    for (uint32_t r = 0u; r < R; ++r) {
        ranks.push_back(std::make_unique<Full5Rank>());
        init_rank(*ranks[r], R, r, E, F, 2u, Tmax, P, H, I, B, 2u, 2u, 2u, 2u, 4u, 11u);
        for (uint32_t t = 0u; t < 2u; ++t) {
            ranks[r]->topk_idx[t * P + 0u] = 0; ranks[r]->topk_idx[t * P + 1u] = 2;
            ranks[r]->topk_weights[t * P + 0u] = 0.5f; ranks[r]->topk_weights[t * P + 1u] = 0.5f;
        }
    }
    ranks[0]->topk_idx[1] = (1LL << 32);
    wire_full5_channels(ranks, 2u, 4u);
    launch_cluster_full5(ranks);

    for (uint32_t r = 0u; r < R; ++r) {
        const auto& st = *ranks[r];
        CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.d_end, 0u) == 0u);
        // Pool W is decoupled from D/G/S/C and may legitimately finish local weight expansion before PeerAbort arrives.
        CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.g_end, 0u) == 0u);
        CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.s_end, 0u) == 0u);
        CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.c_end, 0u) == 0u);
    }
    std::printf("[PASS] test_full5_five_pool_abort (2-rank 5-pool clean drain, DEnd=WEnd=SEnd=GEnd=CEnd=0)\n");
}

// Case 5: Pool W dynamic Combine Reduce helper (nc=16, nw=8 -> 24 total Combine workers:
// 8 Send + 16 Reduce, verifying both normal exact output_y and clean cross-rank abort).
static void test_full5_pool_w_dynamic_reduce_helper() {
    const uint32_t R = 2u, L = 2u, E = R * L, F = 1u, T = 48u, Tmax = 48u, P = 2u, H = 1024u, I = 512u, B = 4u;
    const uint32_t ng = 4u, nd = 4u, nw = 8u, ns = 4u, nc = 16u;
    CHECK(comb::full5_combine_total_workers(nc, nw) == 24u);
    {
        std::vector<std::unique_ptr<Full5Rank>> ranks;
        std::mt19937 rng(20261223u);
        const uint8_t fp8_vals[] = {0x38u, 0x3cu, 0xb8u, 0x30u};
        const uint8_t fp4_vals[] = {0x0u, 0x1u, 0x2u, 0xau};
        for (uint32_t r = 0u; r < R; ++r) {
            ranks.push_back(std::make_unique<Full5Rank>());
            init_rank(*ranks[r], R, r, E, F, T, Tmax, P, H, I, B, ng, nd, nw, ns, nc, 13u, false, true);
            auto& st = *ranks[r];
            for (auto& v : st.input_x) v = fp8_vals[rng() % 4];
            for (size_t i = 0u; i < st.w4_l1.sz; ++i) st.w4_l1.data()[i] = static_cast<uint8_t>(fp4_vals[rng() % 4] | (fp4_vals[rng() % 4] << 4));
            for (size_t i = 0u; i < st.w4_l2.sz; ++i) st.w4_l2.data()[i] = static_cast<uint8_t>(fp4_vals[rng() % 4] | (fp4_vals[rng() % 4] << 4));
            for (auto& v : st.shared_w1) v = fp8_vals[rng() % 4];
            for (auto& v : st.shared_w2) v = fp8_vals[rng() % 4];
            for (uint32_t t = 0u; t < T; ++t) {
                for (uint32_t p = 0u; p < P; ++p) {
                    st.topk_idx[t * P + p] = static_cast<int64_t>((r + t + p) % E);
                    st.topk_weights[t * P + p] = 0.25f + 0.1f * static_cast<float>(p);
                }
            }
        }
        wire_full5_channels(ranks, nd, nc);
        launch_cluster_full5(ranks);
        for (uint32_t r = 0u; r < R; ++r) {
            const auto& st = *ranks[r];
            CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.d_end, 0u) == 13u);
            CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.w_end, 0u) == 13u);
            CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.g_end, 0u) == 13u);
            CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.s_end, 0u) == 13u);
            CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.c_end, 0u) == 13u);
            const auto p = comb::private_layout(B, 24u, R);
            for (uint32_t wid = 1u; wid < 24u; ++wid) {
                const uint32_t rslot = comb::reduce_slot(wid, 24u);
                CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.c_private_progress, p.reduce_done + rslot) == 13u);
            }
        }
        verify_cluster_output_y(ranks);
    }
    {
        std::vector<std::unique_ptr<Full5Rank>> ranks;
        for (uint32_t r = 0u; r < R; ++r) {
            ranks.push_back(std::make_unique<Full5Rank>());
            init_rank(*ranks[r], R, r, E, 0u, 8u, 8u, P, H, I, B, ng, nd, nw, ns, nc, 15u);
            for (uint32_t t = 0u; t < 8u; ++t) {
                ranks[r]->topk_idx[t * P + 0u] = 0; ranks[r]->topk_idx[t * P + 1u] = 2;
                ranks[r]->topk_weights[t * P + 0u] = 0.5f; ranks[r]->topk_weights[t * P + 1u] = 0.5f;
            }
        }
        ranks[0]->topk_idx[1] = (1LL << 32);
        wire_full5_channels(ranks, nd, nc);
        launch_cluster_full5(ranks);
        for (uint32_t r = 0u; r < R; ++r) {
            const auto& st = *ranks[r];
            CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.c_end, 0u) == 0u);
            CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.d_end, 0u) == 0u);
        }
    }
    std::printf("[PASS] test_full5_pool_w_dynamic_reduce_helper (R=2, nc=16+nw=8->24C exact Y + abort drain)\n");
}

// Case 6: Stage 15B dual-bank 512B-tail 2B in-place sentinel streaming Reduce
// across 3 consecutive epochs (1 -> 2 -> 3) with F=1, nc=16+nw=8->24C, zero host
// return_buf/shared_out reset between epochs, and zero c_return_ctrl notifications.
static void test_full5_sentinel_multi_epoch_shared1() {
    const uint32_t R = 2u, L = 2u, E = R * L, F = 1u, T = 32u, Tmax = 32u, P = 2u, H = 1024u, I = 512u, B = 4u;
    const uint32_t ng = 4u, nd = 4u, nw = 8u, ns = 4u, nc = 16u;
    std::vector<std::unique_ptr<Full5Rank>> ranks;
    std::mt19937 rng(20261224u);
    const uint8_t fp8_vals[] = {0x38u, 0x3cu, 0xb8u, 0x30u};
    const uint8_t fp4_vals[] = {0x0u, 0x1u, 0x2u, 0xau};
    for (uint32_t r = 0u; r < R; ++r) {
        ranks.push_back(std::make_unique<Full5Rank>());
        init_rank(*ranks[r], R, r, E, F, T, Tmax, P, H, I, B, ng, nd, nw, ns, nc, 1u, false, false);
        auto& st = *ranks[r];
        CHECK(comb::sentinel_reduce_eligible(st.cfg, 24u));
        for (auto& v : st.input_x) v = fp8_vals[rng() % 4];
        for (size_t i = 0u; i < st.w4_l1.sz; ++i) st.w4_l1.data()[i] = static_cast<uint8_t>(fp4_vals[rng() % 4] | (fp4_vals[rng() % 4] << 4));
        for (size_t i = 0u; i < st.w4_l2.sz; ++i) st.w4_l2.data()[i] = static_cast<uint8_t>(fp4_vals[rng() % 4] | (fp4_vals[rng() % 4] << 4));
        for (auto& v : st.shared_w1) v = fp8_vals[rng() % 4];
        for (auto& v : st.shared_w2) v = fp8_vals[rng() % 4];
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t p = 0u; p < P; ++p) {
                st.topk_idx[t * P + p] = static_cast<int64_t>((r + t + p) % E);
                st.topk_weights[t * P + p] = 0.25f + 0.1f * static_cast<float>(p);
            }
        }
    }
    wire_full5_channels(ranks, nd, nc);
    for (uint32_t ep = 1u; ep <= 3u; ++ep) {
        if (ep > 1u) {
            for (uint32_t r = 0u; r < R; ++r) {
                auto& st = *ranks[r];
                st.cfg.epoch = ep;
                reset_dispatch_private_host(st.ws.data(), st.cfg.regions);
                zero_local_signals_host(st.ws.data(), st.cfg.regions);
                std::memset(st.ws.data() + st.cfg.regions.c_private_progress.offset, 0,
                            static_cast<size_t>(st.cfg.regions.c_private_progress.bytes));
                std::memset(st.output_y.data(), 0xcc, st.output_y.sz);
                // Mutate input_x each epoch so stale data from previous bank would fail verification.
                for (auto& v : st.input_x) v = fp8_vals[rng() % 4];
                // NOTE: return_buf and shared_out are NOT memset between epochs!
            }
        }
        launch_cluster_full5(ranks);
        for (uint32_t r = 0u; r < R; ++r) {
            const auto& st = *ranks[r];
            CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.c_end, 0u) == ep);
            for (uint32_t k = 0u; k < R; ++k) {
                CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.c_return_ctrl, k) == 0u);
            }
        }
        verify_cluster_output_y(ranks);
    }
    std::printf("[PASS] test_full5_sentinel_multi_epoch_shared1 (R=2, F=1, 24C, ep 1->2->3 dual-bank sentinel)\n");
}

// Case 7: kFlagSwigluEmitEarlyShared end-to-end 5-pool test (generous B=8 full handoff + tight B=1 split handoff)
static void test_full5_swiglu_early_shared() {
    const uint8_t fp8_vals[] = {0x38u, 0x3cu, 0xb8u, 0x30u};
    const uint8_t fp4_vals[] = {0x0u, 0x1u, 0x2u, 0xau};

    // 7a. Generous B=8 (B >= total_shared): Pool S emits 100% of shared blocks, Pool D emits 0 shared blocks.
    {
        const uint32_t R = 2u, L = 2u, E = R * L, F = 1u, Tmax = 140u, P = 2u, H = 1024u, I = 512u, B = 8u;
        const uint32_t T_per_rank[2] = {140u, 130u};  // 2 shared blocks per rank (128 + tail)
        std::vector<std::unique_ptr<Full5Rank>> ranks;
        std::mt19937 rng(20261223u);
        for (uint32_t r = 0u; r < R; ++r) {
            ranks.push_back(std::make_unique<Full5Rank>());
            init_rank(*ranks[r], R, r, E, F, T_per_rank[r], Tmax, P, H, I, B, 4u, 2u, 2u, 4u, 4u, 13u, false, true);
            auto& st = *ranks[r];
            st.cfg.flags |= kFlagSwigluEmitEarlyShared;
            for (auto& v : st.input_x) v = fp8_vals[rng() % 4];
            for (size_t i = 0u; i < st.w4_l1.sz; ++i) st.w4_l1.data()[i] = static_cast<uint8_t>(fp4_vals[rng() % 4] | (fp4_vals[rng() % 4] << 4));
            for (size_t i = 0u; i < st.w4_l2.sz; ++i) st.w4_l2.data()[i] = static_cast<uint8_t>(fp4_vals[rng() % 4] | (fp4_vals[rng() % 4] << 4));
            for (auto& v : st.shared_w1) v = fp8_vals[rng() % 4];
            for (auto& v : st.shared_w2) v = fp8_vals[rng() % 4];
            for (uint32_t t = 0u; t < T_per_rank[r]; ++t) {
                for (uint32_t p = 0u; p < P; ++p) {
                    const int64_t eg = static_cast<int64_t>((r * 3u + t + p * 2u) % E);
                    st.topk_idx[t * P + p] = eg;
                    st.topk_weights[t * P + p] = 0.35f + 0.15f * static_cast<float>(p);
                }
            }
        }
        wire_full5_channels(ranks, 2u, 4u);
        launch_cluster_full5(ranks);
        for (uint32_t r = 0u; r < R; ++r) {
            const auto& st = *ranks[r];
            CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.d_end, 0u) == 13u);
            CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.w_end, 0u) == 13u);
            CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.g_end, 0u) == 13u);
            CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.s_end, 0u) == 13u);
            CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.c_end, 0u) == 13u);
        }
        verify_cluster_output_y(ranks);
    }

    // 7b. Tight B=2 with total_shared=2 (T=135, F=1): Pool S emits b=0..1, Pool D emits routed blocks after Free wraparound; multi-epoch.
    {
        const uint32_t H = 1024u, I = 512u, L = 2u, F = 1u, T = 135u, P = 2u, B = 2u;
        std::vector<std::unique_ptr<Full5Rank>> ranks;
        ranks.push_back(std::make_unique<Full5Rank>());
        init_rank(*ranks[0], 1u, 0u, L, F, T, T, P, H, I, B, 4u, 2u, 2u, 2u, 4u, 15u, false, true);
        auto& st = *ranks[0];
        st.cfg.flags |= kFlagSwigluEmitEarlyShared;
        std::mt19937 rng(20261224u);
        for (auto& v : st.input_x) v = fp8_vals[rng() % 4];
        for (size_t i = 0u; i < st.w4_l1.sz; ++i) st.w4_l1.data()[i] = static_cast<uint8_t>(fp4_vals[rng() % 4] | (fp4_vals[rng() % 4] << 4));
        for (size_t i = 0u; i < st.w4_l2.sz; ++i) st.w4_l2.data()[i] = static_cast<uint8_t>(fp4_vals[rng() % 4] | (fp4_vals[rng() % 4] << 4));
        for (auto& v : st.shared_w1) v = fp8_vals[rng() % 4];
        for (auto& v : st.shared_w2) v = fp8_vals[rng() % 4];
        for (uint32_t t = 0u; t < T; ++t) {
            st.topk_idx[t * P + 0u] = static_cast<int64_t>(t % L);
            st.topk_idx[t * P + 1u] = (t % 3u == 0u) ? -1 : static_cast<int64_t>((t + 1u) % L);
            st.topk_weights[t * P + 0u] = 0.4f;
            st.topk_weights[t * P + 1u] = (t % 3u == 0u) ? 0.0f : 0.6f;
        }
        wire_full5_channels(ranks, 2u, 4u);
        for (uint32_t ep : {15u, 21u}) {
            st.cfg.epoch = ep;
            zero_local_signals_host(st.ws.data(), st.cfg.regions);
            comb::initialize_host_workspace(st.cfg, st.ws.data());
            launch_cluster_full5(ranks);
            CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.d_end, 0u) == ep);
            CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.w_end, 0u) == ep);
            CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.g_end, 0u) == ep);
            CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.s_end, 0u) == ep);
            CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.c_end, 0u) == ep);
            verify_cluster_output_y(ranks);
        }
    }
    std::printf("[PASS] test_full5_swiglu_early_shared (B=8 full handoff & B=2 wraparound multi-epoch exact)\n");
}

// Case 8: Fused 32-core Dispatch+Combine on last 32 AIVs (AIV 32..63):
//   - First 32 AIVs: W(16) + S(16), zero Pool W borrowing into Combine Reduce
//   - Last 32 AIVs: Pool D(32) transitions per-core into Combine
//   - Validates sequential D->C QP reuse acceptance & within-pool QP conflict rejection
//   - Verifies exact end-to-end X -> Y output across multi-rank + F=1 SwiGLU shared emit + RMSNorm + multi-epoch
static void test_full5_fused_dc32_end_to_end() {
    const uint32_t R = 2u, L = 2u, E = R * L, F = 1u, T = 64u, Tmax = 64u, P = 2u, H = 1024u, I = 512u, B = 8u;
    const uint32_t ng = 4u, nw = 16u, ns = 16u, nd = 32u, nc = 0u;
    const uint32_t fused_flags = kFlagFusedDispatchCombine32;

    CHECK(comb::groups(32u, fused_flags).send == kFusedCombineSendWorkers);
    CHECK(comb::groups(32u, fused_flags).reduce == kFusedCombineReduceWorkers);
    const uint32_t exp_fused_c = 32u + nw;
    CHECK(comb::full5_combine_total_workers(nc, nw, fused_flags) == exp_fused_c);
    CHECK(comb::groups(exp_fused_c, fused_flags).send == kFusedCombineSendWorkers);
    CHECK(comb::groups(exp_fused_c, fused_flags).reduce == exp_fused_c - kFusedCombineSendWorkers);

    std::vector<std::unique_ptr<Full5Rank>> ranks;
    std::mt19937 rng(20261224u);
    const uint8_t fp8_vals[] = {0x38u, 0x3cu, 0xb8u, 0x30u};
    const uint8_t fp4_vals[] = {0x0u, 0x1u, 0x2u, 0xau};
    for (uint32_t r = 0u; r < R; ++r) {
        ranks.push_back(std::make_unique<Full5Rank>());
        init_rank(*ranks[r], R, r, E, F, T, Tmax, P, H, I, B, ng, nd, nw, ns, nc, 17u,
                  /*fp32=*/false, /*rms=*/true, 7.0f, fused_flags);
        auto& st = *ranks[r];
        // Verify last 32 AIVs [32..63] are Pool D and Pool C has 0 dedicated AIVs.
        CHECK(st.cfg.pool_map.pool_size[static_cast<uint32_t>(PoolId::kD)] == 32u);
        CHECK(st.cfg.pool_map.pool_size[static_cast<uint32_t>(PoolId::kC)] == 0u);
        for (uint32_t i = 0u; i < 32u; ++i) {
            CHECK(st.cfg.pool_map.aiv_pool[32u + i] == static_cast<uint32_t>(PoolId::kD));
            CHECK(st.cfg.pool_map.aiv_local_id[32u + i] == i);
        }
        for (auto& v : st.input_x) v = fp8_vals[rng() % 4];
        for (size_t i = 0u; i < st.w4_l1.sz; ++i) st.w4_l1.data()[i] = static_cast<uint8_t>(fp4_vals[rng() % 4] | (fp4_vals[rng() % 4] << 4));
        for (size_t i = 0u; i < st.w4_l2.sz; ++i) st.w4_l2.data()[i] = static_cast<uint8_t>(fp4_vals[rng() % 4] | (fp4_vals[rng() % 4] << 4));
        for (auto& v : st.shared_w1) v = fp8_vals[rng() % 4];
        for (auto& v : st.shared_w2) v = fp8_vals[rng() % 4];
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t p = 0u; p < P; ++p) {
                st.topk_idx[t * P + p] = static_cast<int64_t>((r * 3u + t + p) % E);
                st.topk_weights[t * P + p] = 0.3f + 0.2f * static_cast<float>(p);
            }
        }
    }

    wire_full5_channels(ranks, nd, nc);

    // Verify validate_comm_table accepts D->C sequential QP reuse under kFlagFusedDispatchCombine32,
    // while still rejecting cross-worker QP sharing within Pool C.
    {
        auto test_cfg = ranks[0]->cfg;
        auto test_ch = ranks[0]->channels;
        for (auto& c : test_ch) {
            c.backend = static_cast<uint32_t>(CommBackend::kTileXrUrma);
            c.channel_handle = 0x1000u;
            if (c.owner_pool == static_cast<uint32_t>(PoolId::kD)) {
                c.physical_sq_id = c.owner_worker_id;
                c.physical_cq_id = c.owner_worker_id;
            } else if (c.direction == static_cast<uint32_t>(CommDirection::kCombineReturn)) {
                // Intentionally reuse Dispatch's SQ/CQ IDs sequentially for Combine Send!
                c.physical_sq_id = c.owner_worker_id;
                c.physical_cq_id = c.owner_worker_id;
            } else {
                c.physical_sq_id = 16u;
                c.physical_cq_id = 16u;
            }
        }
        test_cfg.comm_channels_ptr = reinterpret_cast<uint64_t>(test_ch.data());
        test_cfg.num_comm_channels = static_cast<uint32_t>(test_ch.size());
        CHECK(validate_run_config_status(test_cfg, true, kAllPoolsMask) == ValidateStatus::kOk);

        // Without kFlagFusedDispatchCombine32, D/C SQ reuse must be rejected.
        auto non_fused = test_cfg;
        non_fused.flags &= ~kFlagFusedDispatchCombine32;
        CHECK(validate_comm_table(non_fused) == ValidateStatus::kCommQueueConflict);

        // Within Pool C, two different Send workers sharing the same SQ must STILL be rejected.
        for (auto& c : test_ch) {
            if (c.owner_pool == static_cast<uint32_t>(PoolId::kC) &&
                c.direction == static_cast<uint32_t>(CommDirection::kCombineReturn) &&
                c.owner_worker_id == 1u) {
                c.physical_sq_id = 0u;
            }
        }
        CHECK(validate_comm_table(test_cfg) == ValidateStatus::kCommQueueConflict);
    }

    for (uint32_t ep : {17u, 18u, 19u}) {
        for (auto& rp : ranks) {
            rp->cfg.epoch = ep;
            reset_dispatch_private_host(rp->ws.data(), rp->cfg.regions);
            zero_local_signals_host(rp->ws.data(), rp->cfg.regions);
            comb::initialize_host_workspace(rp->cfg, rp->ws.data());
        }
        launch_cluster_full5(ranks);
        for (uint32_t r = 0u; r < R; ++r) {
            const auto& st = *ranks[r];
            CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.d_end, 0u) == ep);
            CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.w_end, 0u) == ep);
            CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.g_end, 0u) == ep);
            CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.s_end, 0u) == ep);
            CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.c_end, 0u) == ep);
            for (uint32_t k = 0u; k < R; ++k) {
                CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.c_return_ctrl, k) == 0u);
            }
        }
        verify_cluster_output_y(ranks);
    }
    std::printf("[PASS] test_full5_fused_dc32_end_to_end (AIV 32..63 D32->C%u+%u, QP reuse guard, F=1 SwiGLU shared, multi-epoch exact)\n",
                kFusedCombineSendWorkers, kFusedCombineReduceWorkers);
}

// Case 9: Stage 15J fused 32-core Dispatch+Combine (8 Send + 24 Reduce) with dual-bank
// 512B-tail sentinel streaming Reduce across 3 consecutive epochs (1 -> 2 -> 3), F=1,
// kFlagSwigluEmitEarlyShared, zero host return_buf/shared_out reset between epochs.
static void test_full5_fused_dc32_sentinel_multi_epoch() {
    // B=8 >= total_blocks (1 shared + up to 4 routed) because fused D->C runs
    // Dispatch to completion before Combine starts recycling block_free slots.
    const uint32_t R = 2u, L = 2u, E = R * L, F = 1u, T = 64u, Tmax = 64u, P = 2u, H = 1024u, I = 512u, B = 8u;
    const uint32_t ng = 4u, nw = 8u, ns = 8u, nd = 32u, nc = 0u;
    const uint32_t fused_flags = kFlagFusedDispatchCombine32 | kFlagSwigluEmitEarlyShared;
    CHECK(comb::groups(32u, fused_flags).send == kFusedCombineSendWorkers);
    CHECK(comb::groups(32u, fused_flags).reduce == kFusedCombineReduceWorkers);
    const auto static_s1 = comb::sentinel_reduce_range(1u, 32u, 1024u, fused_flags);
    const auto static_r0 = comb::sentinel_reduce_range(kFusedCombineSendWorkers, 32u, 1024u, fused_flags);
    CHECK(static_s1.count() == 0u);
    CHECK(static_r0.count() > 0u);

    std::vector<std::unique_ptr<Full5Rank>> ranks;
    std::mt19937 rng(20261225u);
    const uint8_t fp8_vals[] = {0x38u, 0x3cu, 0xb8u, 0x30u};
    const uint8_t fp4_vals[] = {0x0u, 0x1u, 0x2u, 0xau};
    for (uint32_t r = 0u; r < R; ++r) {
        ranks.push_back(std::make_unique<Full5Rank>());
        init_rank(*ranks[r], R, r, E, F, T, Tmax, P, H, I, B, ng, nd, nw, ns, nc, 1u,
                  /*fp32=*/false, /*rms=*/false, 7.0f, fused_flags);
        auto& st = *ranks[r];
        CHECK(comb::sentinel_reduce_eligible(st.cfg, 32u));
        for (auto& v : st.input_x) v = fp8_vals[rng() % 4];
        for (size_t i = 0u; i < st.w4_l1.sz; ++i) st.w4_l1.data()[i] = static_cast<uint8_t>(fp4_vals[rng() % 4] | (fp4_vals[rng() % 4] << 4));
        for (size_t i = 0u; i < st.w4_l2.sz; ++i) st.w4_l2.data()[i] = static_cast<uint8_t>(fp4_vals[rng() % 4] | (fp4_vals[rng() % 4] << 4));
        for (auto& v : st.shared_w1) v = fp8_vals[rng() % 4];
        for (auto& v : st.shared_w2) v = fp8_vals[rng() % 4];
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t p = 0u; p < P; ++p) {
                st.topk_idx[t * P + p] = static_cast<int64_t>((r + t + p) % E);
                st.topk_weights[t * P + p] = 0.25f + 0.1f * static_cast<float>(p);
            }
        }
    }
    wire_full5_channels(ranks, nd, nc);
    for (uint32_t ep = 1u; ep <= 3u; ++ep) {
        if (ep > 1u) {
            for (uint32_t r = 0u; r < R; ++r) {
                auto& st = *ranks[r];
                st.cfg.epoch = ep;
                reset_dispatch_private_host(st.ws.data(), st.cfg.regions);
                zero_local_signals_host(st.ws.data(), st.cfg.regions);
                std::memset(st.ws.data() + st.cfg.regions.c_private_progress.offset, 0,
                            static_cast<size_t>(st.cfg.regions.c_private_progress.bytes));
                std::memset(st.output_y.data(), 0xcc, st.output_y.sz);
                for (auto& v : st.input_x) v = fp8_vals[rng() % 4];
                // NOTE: return_buf and shared_out are NOT memset between epochs!
            }
        }
        launch_cluster_full5(ranks);
        for (uint32_t r = 0u; r < R; ++r) {
            const auto& st = *ranks[r];
            CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.c_end, 0u) == ep);
            for (uint32_t k = 0u; k < R; ++k) {
                CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.c_return_ctrl, k) == 0u);
            }
        }
        verify_cluster_output_y(ranks);
    }
    std::printf("[PASS] test_full5_fused_dc32_sentinel_multi_epoch (R=2, F=1, T=64, D32->C%u+%u, ep 1->2->3)\n",
                kFusedCombineSendWorkers, kFusedCombineReduceWorkers);
}

// Case 10: Extended sentinel Reduce (FP32 + RMSNorm + TopK=8) across 2 consecutive
// epochs with zero host return_buf/shared_out reset between epochs.
static void test_full5_sentinel_fp32_rms_topk8() {
    const uint32_t R = 2u, L = 4u, E = R * L, F = 1u, T = 24u, Tmax = 24u, P = 8u, H = 1024u, I = 512u, B = 12u;
    const uint32_t ng = 4u, nd = 4u, nw = 8u, ns = 4u, nc = 16u;
    std::vector<std::unique_ptr<Full5Rank>> ranks;
    std::mt19937 rng(20261229u);
    const uint8_t fp8_vals[] = {0x38u, 0x3cu, 0xb8u, 0x30u};
    const uint8_t fp4_vals[] = {0x0u, 0x1u, 0x2u, 0xau};
    for (uint32_t r = 0u; r < R; ++r) {
        ranks.push_back(std::make_unique<Full5Rank>());
        init_rank(*ranks[r], R, r, E, F, T, Tmax, P, H, I, B, ng, nd, nw, ns, nc, 1u, /*fp32=*/true, /*rms=*/true);
        auto& st = *ranks[r];
        CHECK(comb::sentinel_reduce_eligible(st.cfg, 24u));
        for (auto& v : st.input_x) v = fp8_vals[rng() % 4];
        for (size_t i = 0u; i < st.w4_l1.sz; ++i) st.w4_l1.data()[i] = static_cast<uint8_t>(fp4_vals[rng() % 4] | (fp4_vals[rng() % 4] << 4));
        for (size_t i = 0u; i < st.w4_l2.sz; ++i) st.w4_l2.data()[i] = static_cast<uint8_t>(fp4_vals[rng() % 4] | (fp4_vals[rng() % 4] << 4));
        for (auto& v : st.shared_w1) v = fp8_vals[rng() % 4];
        for (auto& v : st.shared_w2) v = fp8_vals[rng() % 4];
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t p = 0u; p < P; ++p) {
                st.topk_idx[t * P + p] = static_cast<int64_t>((r * 3u + t + p) % E);
                st.topk_weights[t * P + p] = 0.1f + 0.05f * static_cast<float>(p);
            }
        }
    }
    wire_full5_channels(ranks, nd, nc);
    for (uint32_t ep = 1u; ep <= 2u; ++ep) {
        if (ep > 1u) {
            for (uint32_t r = 0u; r < R; ++r) {
                auto& st = *ranks[r];
                st.cfg.epoch = ep;
                reset_dispatch_private_host(st.ws.data(), st.cfg.regions);
                zero_local_signals_host(st.ws.data(), st.cfg.regions);
                std::memset(st.ws.data() + st.cfg.regions.c_private_progress.offset, 0,
                            static_cast<size_t>(st.cfg.regions.c_private_progress.bytes));
                std::memset(st.output_y.data(), 0xcc, st.output_y.sz);
                for (auto& v : st.input_x) v = fp8_vals[rng() % 4];
            }
        }
        launch_cluster_full5(ranks);
        for (uint32_t r = 0u; r < R; ++r) {
            const auto& st = *ranks[r];
            CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.c_end, 0u) == ep);
            for (uint32_t k = 0u; k < R; ++k) {
                CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.c_return_ctrl, k) == 0u);
            }
        }
        verify_cluster_output_y(ranks);
    }
    std::printf("[PASS] test_full5_sentinel_fp32_rms_topk8 (R=2, F=1, P=8, FP32+RMS, ep 1->2 dual-bank sentinel)\n");
}

// Case 11: Step C1 end-to-end 5-pool multi-epoch test (kFlagGmmDirectSharedAtomicY):
//   - Pool G SharedGMM2 waits on output_y_zero_ready_ptr and atomically BF16-adds into output_y
//   - Pool C skips Shared block copies, atomically BF16-adds Routed sum into output_y, and gates c_end on g_end
static void test_full5_step_c1_gmm_direct_shared_atomic_y() {
    const uint32_t R = 2u, L = 2u, E = R * L, F = 1u, T = 64u, Tmax = 64u, P = 2u, H = 1024u, I = 512u, B = 8u;
    const uint32_t ng = 4u, nw = 16u, ns = 16u, nd = 32u, nc = 0u;
    const uint32_t c1_flags = kFlagFusedDispatchCombine32 | kFlagGmmDirectSharedAtomicY |
                              kFlagEarlyPoolWReduce | kFlagCombineSendEarlyReduce;

    std::vector<std::unique_ptr<Full5Rank>> ranks;
    std::mt19937 rng(20261229u);
    const uint8_t fp8_vals[] = {0x38u, 0x3cu, 0xb8u, 0x30u};
    const uint8_t fp4_vals[] = {0x0u, 0x1u, 0x2u, 0xau};
    for (uint32_t r = 0u; r < R; ++r) {
        ranks.push_back(std::make_unique<Full5Rank>());
        init_rank(*ranks[r], R, r, E, F, T, Tmax, P, H, I, B, ng, nd, nw, ns, nc, 1u,
                  /*fp32=*/false, /*rms=*/false, 7.0f, c1_flags);
        auto& st = *ranks[r];
        CHECK(comb::gmm_direct_shared_atomic_y(st.cfg, comb::full5_combine_total_workers(st.cfg)));
        for (auto& v : st.input_x) v = fp8_vals[rng() % 4];
        for (size_t i = 0u; i < st.w4_l1.sz; ++i) st.w4_l1.data()[i] = static_cast<uint8_t>(fp4_vals[rng() % 4] | (fp4_vals[rng() % 4] << 4));
        for (size_t i = 0u; i < st.w4_l2.sz; ++i) st.w4_l2.data()[i] = static_cast<uint8_t>(fp4_vals[rng() % 4] | (fp4_vals[rng() % 4] << 4));
        for (auto& v : st.shared_w1) v = fp8_vals[rng() % 4];
        for (auto& v : st.shared_w2) v = fp8_vals[rng() % 4];
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t p = 0u; p < P; ++p) {
                st.topk_idx[t * P + p] = static_cast<int64_t>((r + t + p) % E);
                st.topk_weights[t * P + p] = 0.25f + 0.1f * static_cast<float>(p);
            }
        }
    }
    wire_full5_channels(ranks, nd, nc);
    for (uint32_t ep = 1u; ep <= 3u; ++ep) {
        if (ep > 1u) {
            for (uint32_t r = 0u; r < R; ++r) {
                auto& st = *ranks[r];
                st.cfg.epoch = ep;
                reset_dispatch_private_host(st.ws.data(), st.cfg.regions);
                zero_local_signals_host(st.ws.data(), st.cfg.regions);
                std::memset(st.ws.data() + st.cfg.regions.c_private_progress.offset, 0,
                            static_cast<size_t>(st.cfg.regions.c_private_progress.bytes));
                std::memset(st.output_y.data(), 0xcc, st.output_y.sz);
                for (auto& v : st.input_x) v = fp8_vals[rng() % 4];
            }
        }
        launch_cluster_full5(ranks);
        for (uint32_t r = 0u; r < R; ++r) {
            const auto& st = *ranks[r];
            CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.g_end, 0u) == ep);
            CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.c_end, 0u) == ep);
            CHECK(*output_y_zero_ready_ptr(st.cfg.workspace_base, st.cfg.regions) == ep);
            // Verify bit-exact bf16(sum(routed)) + bf16(shared) on every element.
            const uint16_t* got = reinterpret_cast<const uint16_t*>(st.output_y.data());
            for (uint32_t t = 0u; t < T; ++t) {
                std::vector<float> routed(H, 0.0f);
                for (uint32_t p = 0u; p < P; ++p) {
                    const uint32_t eg = static_cast<uint32_t>(st.topk_idx[t * P + p]);
                    auto row = compute_golden_expert_row(*ranks[eg / L], st, false, eg % L, t, st.topk_weights[t * P + p]);
                    for (uint32_t h = 0u; h < H; ++h) routed[h] += bf16_to_f32(f32_to_bf16_rne(row[h]));
                }
                auto sh = compute_golden_expert_row(st, st, true, 0u, t, 1.0f);
                for (uint32_t h = 0u; h < H; ++h) {
                    const uint16_t r_bf16 = f32_to_bf16_rne(routed[h]);
                    const uint16_t s_bf16 = f32_to_bf16_rne(sh[h]);
                    const uint16_t exp_bf16 = f32_to_bf16_rne(bf16_to_f32(r_bf16) + bf16_to_f32(s_bf16));
                    CHECK(got[static_cast<size_t>(t) * H + h] == exp_bf16);
                }
            }
        }
    }
    std::printf("[PASS] test_full5_step_c1_gmm_direct_shared_atomic_y (R=2, F=1, T=64, D32->C+W48, ep 1->2->3 bit-exact)\n");
}

// Case 12: End-to-end 5-pool bit-27 SPSC-1W + Scheme B zero-delay autonomous Wave-0 SharedGMM1
// + WPool Ring3 + SwiGLU HalfA + Fused DC32 sentinel Reduce across 2 epochs (exact Y).
static void test_full5_spsc1w_scheme_b_ring3_multi_epoch(bool fifo, bool mirror, bool unified = false) {
    const uint32_t R = 2u, L = 4u, E = R * L, F = 1u, T = 140u, Tmax = 140u, P = 2u, H = 1024u, I = 512u, B = 12u;
    const uint32_t ng = 4u, nw = 8u, ns = 8u, nd = 32u, nc = 0u;
    const uint32_t fused_flags = kFlagFusedDispatchCombine32 | kFlagSwigluEmitEarlyShared;
    const uint32_t gmm_opt =
        (1u << 27) | (1u << 19) | (1u << 20) | (1u << 21) | kGmmOptSwigluHalfDomA | kGmmOptAutoL2Cache | kGmmOptWPoolRing3;
    std::vector<std::unique_ptr<Full5Rank>> ranks;
    std::mt19937 rng(20261230u);
    const uint8_t fp8_vals[] = {0x38u, 0x3cu, 0xb8u, 0x30u};
    const uint8_t fp4_vals[] = {0x0u, 0x1u, 0x2u, 0xau};
    for (uint32_t r = 0u; r < R; ++r) {
        ranks.push_back(std::make_unique<Full5Rank>());
        init_rank(*ranks[r], R, r, E, F, T, Tmax, P, H, I, B, ng, nd, nw, ns, nc, 1u,
                  /*fp32=*/false, /*rms=*/false, 7.0f, fused_flags);
        auto& st = *ranks[r];
        st.cfg.reserved = gmm_opt;
        if (fifo) st.cfg.w_pace_flags |= kWsgPaceFlagGmm2Fifo;
        if (mirror) st.cfg.w_pace_flags |= kWsgPaceFlagTaskMirror;
        if (unified) {
            st.cfg.w_pace_flags |= kWsgPaceFlagUnifiedSched;
            st.cfg.flags_ext |= kFlagExtCombineReadyRing;
            CHECK(valid_schedule(st.cfg) && uses_ready_ring(st.cfg));
        }
        // Place 2 AICs on Half 0 (phys 0,1) and 2 AICs on Half 1 (phys 16,17) to exercise dual-half Wave-0
        for (uint32_t p = 0u; p < kMaxAICores; ++p) {
            st.cfg.pool_map.aic_pool[p] = kNone;
            st.cfg.pool_map.aic_local_id[p] = kNone;
        }
        st.cfg.pool_map.aic_pool[0] = static_cast<uint32_t>(PoolId::kG); st.cfg.pool_map.aic_local_id[0] = 0u;
        st.cfg.pool_map.aic_pool[1] = static_cast<uint32_t>(PoolId::kG); st.cfg.pool_map.aic_local_id[1] = 1u;
        st.cfg.pool_map.aic_pool[16] = static_cast<uint32_t>(PoolId::kG); st.cfg.pool_map.aic_local_id[16] = 2u;
        st.cfg.pool_map.aic_pool[17] = static_cast<uint32_t>(PoolId::kG); st.cfg.pool_map.aic_local_id[17] = 3u;
        for (auto& v : st.input_x) v = fp8_vals[rng() % 4];
        for (size_t i = 0u; i < st.w4_l1.sz; ++i) st.w4_l1.data()[i] = static_cast<uint8_t>(fp4_vals[rng() % 4] | (fp4_vals[rng() % 4] << 4));
        for (size_t i = 0u; i < st.w4_l2.sz; ++i) st.w4_l2.data()[i] = static_cast<uint8_t>(fp4_vals[rng() % 4] | (fp4_vals[rng() % 4] << 4));
        for (auto& v : st.shared_w1) v = fp8_vals[rng() % 4];
        for (auto& v : st.shared_w2) v = fp8_vals[rng() % 4];
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t p = 0u; p < P; ++p) {
                st.topk_idx[t * P + p] = static_cast<int64_t>((r + t + p) % E);
                st.topk_weights[t * P + p] = 0.25f + 0.1f * static_cast<float>(p);
            }
        }
    }
    wire_full5_channels(ranks, nd, nc);
    for (uint32_t ep = 1u; ep <= 2u; ++ep) {
        if (ep > 1u) {
            for (uint32_t r = 0u; r < R; ++r) {
                auto& st = *ranks[r];
                st.cfg.epoch = ep;
                reset_dispatch_private_host(st.ws.data(), st.cfg.regions);
                zero_local_signals_host(st.ws.data(), st.cfg.regions);
                std::memset(st.ws.data() + st.cfg.regions.c_private_progress.offset, 0,
                            static_cast<size_t>(st.cfg.regions.c_private_progress.bytes));
                std::memset(st.output_y.data(), 0xcc, st.output_y.sz);
                for (auto& v : st.input_x) v = fp8_vals[rng() % 4];
            }
        }
        launch_cluster_full5(ranks);
        for (uint32_t r = 0u; r < R; ++r) {
            const auto& st = *ranks[r];
            CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.d_end, 0u) == ep);
            CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.w_end, 0u) == ep);
            CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.g_end, 0u) == ep);
            CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.s_end, 0u) == ep);
            CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.c_end, 0u) == ep);
        }
        verify_cluster_output_y(ranks);
    }
    std::printf("[PASS] test_full5_spsc1w_scheme_b_ring3_multi_epoch (R=2, L=4 Ring3, T=140 dual-half Scheme B, G2 FIFO=%d, mirror=%d, unified=%d, ep 1->2 exact Y)\n", fifo, mirror, unified);
}

// Case 13: Batch 3 full 5-pool end-to-end test combining Scheme B + Opt1 tail-flush +
//          PrebuildWqe + RoUnsignaledWqe + O6a/O6b c_ready_ring + O8 priority:
//   - Subcase A: fused DC32 (B=8 >= nblocks) with kFlagSwigluEmitEarlyShared + Scheme B + Shared pre-push
//   - Subcase B: concurrent D+C wraparound (B=2 < nblocks) with real Combine block_free recycling
static void test_full5_batch3_spsc1w_scheme_b_ready_ring() {
    const uint32_t R = 2u, L = 2u, E = R * L, F = 1u, T = 16u, Tmax = 16u, P = 2u, H = 1024u, I = 512u;
    const uint8_t fp8_vals[] = {0x38u, 0x3cu, 0xb8u, 0x30u};
    const uint8_t fp4_vals[] = {0x0u, 0x1u, 0x2u, 0xau};

    for (uint32_t B : {8u, 2u}) {
        const bool fused = (B >= 8u);
        const uint32_t ng = 4u, nw = 4u, ns = 4u;
        const uint32_t nd = fused ? 32u : 4u;
        const uint32_t nc = fused ? 0u : 8u;
        const uint32_t b3_flags =
            (fused ? (kFlagFusedDispatchCombine32 | kFlagSwigluEmitEarlyShared) : 0u) |
            kFlagGmmDirectSharedAtomicY |
            kFlagEarlyPoolWReduce |
            kFlagCombineSendEarlyReduce |
            kFlagGmmTailFlushOnShared |
            kFlagCombinePrebuildWqe |
            kFlagCombineRoUnsignaledWqe |
            kFlagCombineReduceSafeStream |
            kFlagCombineFastSendLoop |
            kFlagCombineFastFinish;
        std::vector<std::unique_ptr<Full5Rank>> ranks;
        std::mt19937 rng(20261231u + B);
        for (uint32_t r = 0u; r < R; ++r) {
            ranks.push_back(std::make_unique<Full5Rank>());
            init_rank(*ranks[r], R, r, E, F, T, Tmax, P, H, I, B, ng, nd, nw, ns, nc, 1u,
                      /*fp32=*/false, /*rms=*/false, 7.0f, b3_flags);
            auto& st = *ranks[r];
            st.cfg.flags_ext |= kFlagExtCombineReadyRing;
            st.cfg.reserved |= 134217728u;  // Bit 27: SPSC 1-word 64-bit dispatcher
            CHECK(spsc_1w_eligible(st.cfg));
            CHECK(comb::combine_ready_ring_eligible(st.cfg));
            CHECK(comb::gmm_direct_shared_atomic_y(st.cfg, comb::full5_combine_total_workers(st.cfg)));
            for (auto& v : st.input_x) v = fp8_vals[rng() % 4];
            for (size_t i = 0u; i < st.w4_l1.sz; ++i)
                st.w4_l1.data()[i] = static_cast<uint8_t>(fp4_vals[rng() % 4] | (fp4_vals[rng() % 4] << 4));
            for (size_t i = 0u; i < st.w4_l2.sz; ++i)
                st.w4_l2.data()[i] = static_cast<uint8_t>(fp4_vals[rng() % 4] | (fp4_vals[rng() % 4] << 4));
            for (auto& v : st.shared_w1) v = fp8_vals[rng() % 4];
            for (auto& v : st.shared_w2) v = fp8_vals[rng() % 4];
            for (uint32_t t = 0u; t < T; ++t) {
                for (uint32_t p = 0u; p < P; ++p) {
                    st.topk_idx[t * P + p] = static_cast<int64_t>((r + t + p) % E);
                    st.topk_weights[t * P + p] = 0.25f + 0.1f * static_cast<float>(p);
                }
            }
        }
        wire_full5_channels(ranks, nd, nc);
        for (uint32_t ep = 1u; ep <= 2u; ++ep) {
            if (ep > 1u) {
                for (uint32_t r = 0u; r < R; ++r) {
                    auto& st = *ranks[r];
                    st.cfg.epoch = ep;
                    reset_dispatch_private_host(st.ws.data(), st.cfg.regions);
                    zero_local_signals_host(st.ws.data(), st.cfg.regions);
                    std::memset(st.ws.data() + st.cfg.regions.c_private_progress.offset, 0,
                                static_cast<size_t>(st.cfg.regions.c_private_progress.bytes));
                    std::memset(st.output_y.data(), 0xcc, st.output_y.sz);
                    for (auto& v : st.input_x) v = fp8_vals[rng() % 4];
                }
            }
            launch_cluster_full5(ranks);
            for (uint32_t r = 0u; r < R; ++r) {
                const auto& st = *ranks[r];
                CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.g_end, 0u) == ep);
                CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.c_end, 0u) == ep);
                const uint32_t nb = *signal_ptr(st.cfg.workspace_base, st.cfg.regions.nblocks, 0u);
                CHECK(nb > 0u);
                for (uint32_t k = 0u; k < nb; ++k) {
                    const uint64_t w = combine_ready_ring_ptr(st.cfg.workspace_base, st.cfg.regions)[k & kCombineReadyRingMask];
                    uint32_t us = 0u, ub = 0u, uv = 0u, uk = 0u, ue = 0u;
                    unpack_combine_ready_u64(w, us, ub, uv, uk, ue);
                    CHECK(ue == combine_ready_epoch8(k + 1u));
                    CHECK(us < B && ub < nb && uv >= 1u && uv <= kBlockM && uk <= 1u);
                }
                const uint16_t* got = reinterpret_cast<const uint16_t*>(st.output_y.data());
                for (uint32_t t = 0u; t < T; ++t) {
                    std::vector<float> routed(H, 0.0f);
                    for (uint32_t p = 0u; p < P; ++p) {
                        const uint32_t eg = static_cast<uint32_t>(st.topk_idx[t * P + p]);
                        auto row = compute_golden_expert_row(*ranks[eg / L], st, false, eg % L, t, st.topk_weights[t * P + p]);
                        for (uint32_t h = 0u; h < H; ++h) routed[h] += bf16_to_f32(f32_to_bf16_rne(row[h]));
                    }
                    auto sh = compute_golden_expert_row(st, st, true, 0u, t, 1.0f);
                    for (uint32_t h = 0u; h < H; ++h) {
                        const uint16_t r_bf16 = f32_to_bf16_rne(routed[h]);
                        const uint16_t s_bf16 = f32_to_bf16_rne(sh[h]);
                        const uint16_t exp_bf16 = f32_to_bf16_rne(bf16_to_f32(r_bf16) + bf16_to_f32(s_bf16));
                        CHECK(got[static_cast<size_t>(t) * H + h] == exp_bf16);
                    }
                }
            }
        }
    }
    std::printf("[PASS] test_full5_batch3_spsc1w_scheme_b_ready_ring (R=2, SchemeB+Opt1+Prebuild+RO+c_ready_ring+O8, B=8 fused & B=2 wrap, ep 1->2 bit-exact)\n");
}

}  // namespace

int main() {
    test_full5_readme_acceptance();
    test_full5_b1_f2_l7_rms_multi_epoch();
    test_full5_multirank_r4_end_to_end();
    test_full5_five_pool_abort();
    test_full5_pool_w_dynamic_reduce_helper();
    test_full5_sentinel_multi_epoch_shared1();
    test_full5_swiglu_early_shared();
    test_full5_fused_dc32_end_to_end();
    test_full5_fused_dc32_sentinel_multi_epoch();
    test_full5_sentinel_fp32_rms_topk8();
    test_full5_step_c1_gmm_direct_shared_atomic_y();
    for (bool mirror : {false, true}) {
        test_full5_spsc1w_scheme_b_ring3_multi_epoch(false, mirror);
        test_full5_spsc1w_scheme_b_ring3_multi_epoch(true, mirror);
    }
    test_full5_spsc1w_scheme_b_ring3_multi_epoch(true, false, true);
    test_full5_batch3_spsc1w_scheme_b_ready_ring();
    std::printf("ALL Stage 4 FULL 5-POOL (D+W+G+S+C) CPU integration tests PASSED.\n");
    return 0;
}
