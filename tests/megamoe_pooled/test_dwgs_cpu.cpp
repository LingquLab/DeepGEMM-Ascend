// Copyright (c) 2026, DeepGEMM Ascend contributors.
// MegaMoE v2 Stage 3 CPU multi-threaded 4-pool integration test:
//   ① Dispatch (real dispatch::Engine<DwgsHostIO, false>)
// + ② Weights  (real weights::run_weights_worker)
// + ③ GMM      (real run_gmm_worker with decentralized Block-Job Ring)
// + ④ SwiGLU   (real run_swiglu_pool_impl with s_private atomic SEnd)
// + Lightweight Mock C consumer (observes GDone[s]==g, captures Z, publishes Free[s]=g)
//
// Build & run:
//   g++ -std=c++20 -O2 -pthread -Wall -Wextra -Werror -Ideep_gemm/include
//     tests/megamoe_pooled/test_dwgs_cpu.cpp -o /tmp/test_dwgs_cpu && /tmp/test_dwgs_cpu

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
#include <deep_gemm/megamoe_pooled/dispatch/dispatch.hpp>
#include <deep_gemm/megamoe_pooled/gmm/gmm_scheduler.hpp>
#include <deep_gemm/megamoe_pooled/swiglu/swiglu_scheduler.hpp>
#include <deep_gemm/megamoe_pooled/weights/config.hpp>
#include <deep_gemm/megamoe_pooled/weights/engine.hpp>
#include "swiglu_ref.hpp"

using namespace deep_gemm::megamoe_pooled;
using namespace deep_gemm::megamoe_pooled::dispatch;
using namespace deep_gemm::megamoe_pooled::test_ref;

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
    const uint32_t n = c / kBlockN;
    const uint32_t c_in = c % kBlockN;
    const uint32_t k32 = d / 32u;
    const uint32_t d_in = d % 32u;
    const uint64_t off = w4_k32_slice_byte_offset(n, k32, K) +
                         static_cast<uint64_t>(c_in) * 16u + (d_in / 2u);
    if ((d_in & 1u) == 0u) {
        w4_expert[off] = static_cast<uint8_t>((w4_expert[off] & 0xf0u) | (nibble & 0x0fu));
    } else {
        w4_expert[off] = static_cast<uint8_t>((w4_expert[off] & 0x0fu) | ((nibble & 0x0fu) << 4));
    }
}

struct CapturedBlockZ {
    uint32_t b = 0u;
    uint32_t kind = 0u;
    uint32_t expert = kNone;
    uint32_t first = 0u;
    uint32_t valid = 0u;
    std::vector<RowDesc> rows;
    std::vector<uint16_t> z_bf16;  // [valid, H] row-major
};

struct RankState {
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
    std::vector<CommChannelDesc> channels;
    std::vector<CapturedBlockZ> captured;
};

struct DwgsHostIO {
    RankState& ctx;
    const RunConfig& run;
    uint32_t local_id;
    uint32_t pool_size;
    uint32_t io_error = 0u;

    DwgsHostIO(RankState& c, uint32_t lid, uint32_t psz)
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

    uint64_t* barrier_slot_ptr(const DispatchPrivateLayout& l, uint32_t worker) const {
        return region_ptr<uint64_t>(run.workspace_base, run.regions.d_send_staging,
                                    l.barrier_slots_off + static_cast<uint64_t>(worker) * kSignalStrideBytes);
    }
    void store_barrier_tag(const DispatchPrivateLayout& l, uint32_t worker, uint64_t tag) {
        HostAtomicMemOps::store64(barrier_slot_ptr(l, worker), tag);
    }
    uint64_t load_barrier_tag(const DispatchPrivateLayout& l, uint32_t worker) const {
        return HostAtomicMemOps::load64(barrier_slot_ptr(l, worker));
    }

    uint32_t* ctrl_ptr(const DispatchPrivateLayout& l, CtrlScalarId id) const {
        return region_ptr<uint32_t>(run.workspace_base, run.regions.d_send_staging,
                                    l.ctrl_scalars_off + static_cast<uint64_t>(id) * kSignalStrideBytes);
    }
    void store_ctrl(const DispatchPrivateLayout& l, CtrlScalarId id, uint32_t val) {
        HostAtomicMemOps::store32(ctrl_ptr(l, id), val);
    }
    uint32_t load_ctrl(const DispatchPrivateLayout& l, CtrlScalarId id) const {
        return HostAtomicMemOps::load32(ctrl_ptr(l, id));
    }
    uint32_t atomic_add_ctrl(const DispatchPrivateLayout& l, CtrlScalarId id, uint32_t inc) {
        return HostAtomicMemOps::fetch_add32(ctrl_ptr(l, id), inc);
    }

    ErrorSlot* worker_error_ptr(const DispatchPrivateLayout& l, uint32_t worker) const {
        return region_ptr<ErrorSlot>(run.workspace_base, run.regions.d_send_staging,
                                     l.worker_errors_off + static_cast<uint64_t>(worker) * kErrorStrideBytes);
    }
    void clear_worker_error(const DispatchPrivateLayout& l, uint32_t worker) {
        HostAtomicMemOps::store32(&worker_error_ptr(l, worker)->record.epoch, 0u);
    }
    void record_worker_error(const DispatchPrivateLayout& l, uint32_t worker, const ErrorRecord& rec) {
        auto* dst = worker_error_ptr(l, worker);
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

    uint32_t* src_expert_count_ptr(const DispatchPrivateLayout& l, uint32_t e_global) const {
        return region_ptr<uint32_t>(run.workspace_base, run.regions.d_send_staging,
                                    l.src_expert_count_off + static_cast<uint64_t>(e_global) * sizeof(uint32_t));
    }
    void store_src_expert_count(const DispatchPrivateLayout& l, uint32_t e_global, uint32_t val) {
        HostAtomicMemOps::store32(src_expert_count_ptr(l, e_global), val);
    }
    uint32_t load_src_expert_count(const DispatchPrivateLayout& l, uint32_t e_global) const {
        return HostAtomicMemOps::load32(src_expert_count_ptr(l, e_global));
    }
    uint32_t atomic_add_src_expert_count(const DispatchPrivateLayout& l, uint32_t e_global, uint32_t inc) {
        return HostAtomicMemOps::fetch_add32(src_expert_count_ptr(l, e_global), inc);
    }

    SrcRouteEntry* src_route_ptr(const DispatchPrivateLayout& l, uint32_t e_global, uint32_t slot) const {
        const uint64_t idx = static_cast<uint64_t>(e_global) * l.src_slot_cap + slot;
        return region_ptr<SrcRouteEntry>(run.workspace_base, run.regions.d_send_staging,
                                         l.src_expert_routes_off + idx * sizeof(SrcRouteEntry));
    }
    void store_src_route(const DispatchPrivateLayout& l, uint32_t e_global, uint32_t slot, const SrcRouteEntry& e) {
        *src_route_ptr(l, e_global, slot) = e;
    }
    SrcRouteEntry load_src_route(const DispatchPrivateLayout& l, uint32_t e_global, uint32_t slot) const {
        return *src_route_ptr(l, e_global, slot);
    }

    ExpertPlanEntry* expert_plan_ptr(const DispatchPrivateLayout& l, uint32_t e_local) const {
        return region_ptr<ExpertPlanEntry>(run.workspace_base, run.regions.d_send_staging,
                                           l.expert_plan_off + static_cast<uint64_t>(e_local) * sizeof(ExpertPlanEntry));
    }
    void store_expert_plan(const DispatchPrivateLayout& l, uint32_t e_local, const ExpertPlanEntry& p) {
        *expert_plan_ptr(l, e_local) = p;
    }
    ExpertPlanEntry load_expert_plan(const DispatchPrivateLayout& l, uint32_t e_local) const {
        return *expert_plan_ptr(l, e_local);
    }

    uint32_t* expert_src_prefix_ptr(const DispatchPrivateLayout& l, uint32_t e_local, uint32_t idx) const {
        const uint64_t flat = static_cast<uint64_t>(e_local) * (run.shape.num_ranks + 1u) + idx;
        return region_ptr<uint32_t>(run.workspace_base, run.regions.d_send_staging,
                                    l.expert_src_prefix_off + flat * sizeof(uint32_t));
    }
    void store_expert_src_prefix(const DispatchPrivateLayout& l, uint32_t e_local, uint32_t idx, uint32_t val) {
        HostAtomicMemOps::store32(expert_src_prefix_ptr(l, e_local, idx), val);
    }
    uint32_t load_expert_src_prefix(const DispatchPrivateLayout& l, uint32_t e_local, uint32_t idx) const {
        return HostAtomicMemOps::load32(expert_src_prefix_ptr(l, e_local, idx));
    }

    int64_t load_topk_idx(uint64_t flat_tp) const {
        return reinterpret_cast<const int64_t*>(static_cast<uintptr_t>(run.topk_idx))[flat_tp];
    }
    uint32_t load_topk_weight_bits(uint64_t flat_tp) const {
        return reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(run.topk_weights))[flat_tp];
    }

    void store_expect(uint32_t t, uint32_t mask) {
        HostAtomicMemOps::store32(
            region_ptr<uint32_t>(run.workspace_base, run.regions.expect_mask, static_cast<uint64_t>(t) * 4u), mask);
    }
    void store_return_map(uint64_t flat_tp, uint32_t rid) {
        HostAtomicMemOps::store32(
            region_ptr<uint32_t>(run.workspace_base, run.regions.return_map, flat_tp * 4u), rid);
    }
    void publish_route_ready(uint32_t epoch) {
        HostAtomicMemOps::barrier_ddr();
        HostAtomicMemOps::store32(signal_ptr(run.workspace_base, run.regions.route_ready, 0u), epoch);
    }
    void publish_expert_block_count(uint32_t e_local, uint32_t num_blocks, uint32_t epoch) {
        auto* slot = expert_count_slot_ptr(run.workspace_base, run.regions, e_local);
        HostAtomicMemOps::store32(&slot->count, num_blocks);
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
        std::memcpy(row_desc_ptr(run.workspace_base, run.regions, s, 0u), rows,
                    static_cast<size_t>(valid) * sizeof(RowDesc));
    }
    void publish_plan_ready(uint32_t s, uint32_t g) {
        HostAtomicMemOps::barrier_ddr();
        HostAtomicMemOps::store32(signal_ptr(run.workspace_base, run.regions.plan_ready, s), g);
    }
    void publish_x_ready(uint32_t s, uint32_t g) {
        HostAtomicMemOps::barrier_ddr();
        HostAtomicMemOps::store32(signal_ptr(run.workspace_base, run.regions.x_ready, s), g);
    }
    void publish_nblocks_and_d_end(uint32_t total_blocks, uint32_t epoch) {
        HostAtomicMemOps::store32(signal_ptr(run.workspace_base, run.regions.nblocks, 0u), total_blocks);
        HostAtomicMemOps::barrier_ddr();
        HostAtomicMemOps::store32(signal_ptr(run.workspace_base, run.regions.d_end, 0u), epoch);
    }

    uint64_t inbox_count_rel_off(const DispatchPrivateLayout& l, uint32_t src, uint32_t e_local) const {
        return l.inbox_counts_off + (static_cast<uint64_t>(src) * run.shape.local_experts() + e_local) * 8u;
    }
    uint64_t inbox_meta_rel_off(const DispatchPrivateLayout& l, uint32_t e_local, uint32_t src, uint32_t idx) const {
        const uint64_t flat = (static_cast<uint64_t>(e_local) * run.shape.num_ranks + src) * l.recv_slot_cap + idx;
        return l.inbox_meta_off + flat * l.meta_entry_bytes;
    }
    uint64_t inbox_chunk_ready_rel_off(const DispatchPrivateLayout& l, uint32_t src, uint32_t batch_id) const {
        return l.inbox_chunk_ready_off + (static_cast<uint64_t>(src) * l.max_batches_per_src + batch_id) * kSignalStrideBytes;
    }

    void store_local_inbox_count(const DispatchPrivateLayout& l, uint32_t src, uint32_t e_local, uint64_t packed) {
        HostAtomicMemOps::store64(region_ptr<uint64_t>(run.workspace_base, run.regions.d_recv_inbox,
                                                       inbox_count_rel_off(l, src, e_local)),
                                  packed);
    }
    uint64_t load_local_inbox_count(const DispatchPrivateLayout& l, uint32_t src, uint32_t e_local) const {
        return HostAtomicMemOps::load64(region_ptr<uint64_t>(run.workspace_base, run.regions.d_recv_inbox,
                                                             inbox_count_rel_off(l, src, e_local)));
    }
    void store_local_inbox_meta(const DispatchPrivateLayout& l, uint32_t e_local, uint32_t src, uint32_t idx,
                                const SrcRouteEntry& entry, uint32_t epoch) {
        const uint64_t off = inbox_meta_rel_off(l, e_local, src, idx);
        if (l.compact_return_id) {
            auto* p = region_ptr<WireRoute16>(run.workspace_base, run.regions.d_recv_inbox, off);
            p->token_topk_idx = entry.token_topk_idx;
            p->return_id = entry.return_id;
            p->alpha_bits = entry.alpha_bits;
            p->epoch = epoch;
        } else {
            HostAtomicMemOps::store64(region_ptr<uint64_t>(run.workspace_base, run.regions.d_recv_inbox, off),
                                      pack_wire_meta_8b(entry.token_topk_idx, entry.alpha_bits));
        }
    }
    bool load_local_inbox_meta(const DispatchPrivateLayout& l, uint32_t e_local, uint32_t src, uint32_t idx,
                               uint32_t Tmax, uint32_t P, uint32_t expected_epoch, SrcRouteEntry& out) const {
        const uint64_t off = inbox_meta_rel_off(l, e_local, src, idx);
        if (l.compact_return_id) {
            auto* p = region_ptr<WireRoute16>(run.workspace_base, run.regions.d_recv_inbox, off);
            if (p->epoch != expected_epoch) return false;
            out.token_topk_idx = p->token_topk_idx;
            out.return_id = p->return_id;
            out.alpha_bits = p->alpha_bits;
            out.reserved = 0u;
            return true;
        }
        const uint64_t rec = HostAtomicMemOps::load64(
            region_ptr<uint64_t>(run.workspace_base, run.regions.d_recv_inbox, off));
        if ((static_cast<uint32_t>(rec) & kWireArrivalBit) == 0u) return false;
        unpack_wire_meta_8b(rec, out.token_topk_idx, out.alpha_bits);
        out.return_id = (out.token_topk_idx % P) * Tmax + (out.token_topk_idx / P);
        out.reserved = 0u;
        return true;
    }
    bool acquire_inbox_chunk_ready(const DispatchPrivateLayout& l, uint32_t src, uint32_t batch_id, uint32_t epoch) const {
        auto* p = region_ptr<uint32_t>(run.workspace_base, run.regions.d_recv_inbox,
                                       inbox_chunk_ready_rel_off(l, src, batch_id));
        if (HostAtomicMemOps::load32(p) == epoch) {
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

    bool send_peer_meta(const DispatchPrivateLayout& l, uint32_t peer, uint32_t e_local, uint32_t e_global,
                        uint32_t cnt, uint32_t epoch) {
        const auto* ch = find_dispatch_channel(run, CommDirection::kDispatchInput, peer);
        if (ch == nullptr) { io_error = 1u; return false; }
        const uint64_t rel_off = inbox_meta_rel_off(l, e_local, run.shape.rank, 0u);
        uint64_t dst_addr = 0u;
        if (!remote_address(*ch, false, rel_off, static_cast<uint64_t>(cnt) * l.meta_entry_bytes, dst_addr)) {
            io_error = 2u; return false;
        }
        for (uint32_t k = 0u; k < cnt; ++k) {
            const SrcRouteEntry entry = load_src_route(l, e_global, k);
            if (l.compact_return_id) {
                auto* dst = reinterpret_cast<WireRoute16*>(static_cast<uintptr_t>(dst_addr + k * sizeof(WireRoute16)));
                dst->token_topk_idx = entry.token_topk_idx;
                dst->return_id = entry.return_id;
                dst->alpha_bits = entry.alpha_bits;
                dst->epoch = epoch;
            } else {
                HostAtomicMemOps::store64(
                    reinterpret_cast<uint64_t*>(static_cast<uintptr_t>(dst_addr + k * 8u)),
                    pack_wire_meta_8b(entry.token_topk_idx, entry.alpha_bits));
            }
        }
        return true;
    }
    bool send_peer_count(const DispatchPrivateLayout& l, uint32_t peer, uint32_t e_local, uint64_t packed) {
        const auto* ch = find_dispatch_channel(run, CommDirection::kDispatchInput, peer);
        if (ch == nullptr) { io_error = 1u; return false; }
        uint64_t dst_addr = 0u;
        if (!remote_address(*ch, false, inbox_count_rel_off(l, run.shape.rank, e_local), 8u, dst_addr)) {
            io_error = 2u; return false;
        }
        HostAtomicMemOps::barrier_ddr();
        HostAtomicMemOps::store64(reinterpret_cast<uint64_t*>(static_cast<uintptr_t>(dst_addr)), packed);
        return true;
    }
    bool try_send_peer_payload_row(const DispatchPrivateLayout& l, uint32_t peer, uint32_t token, uint32_t src_row_seq) {
        const auto* ch = find_dispatch_channel(run, CommDirection::kDispatchInput, peer);
        if (ch == nullptr) { io_error = 1u; return false; }
        const uint32_t H = run.shape.hidden;
        const uint32_t sf_bytes = static_cast<uint32_t>(sf1_row_bytes(H));
        const uint64_t row_idx = static_cast<uint64_t>(run.shape.rank) * l.recv_payload_rows_per_src + src_row_seq;
        uint64_t dst_x = 0u, dst_sf = 0u;
        if (!remote_address(*ch, false, l.inbox_payload_off + row_idx * H, H, dst_x) ||
            !remote_address(*ch, false, l.inbox_sf_off + row_idx * sf_bytes, sf_bytes, dst_sf)) {
            io_error = 2u; return false;
        }
        std::memcpy(reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(dst_x)),
                    reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(run.input_x + static_cast<uint64_t>(token) * H)), H);
        std::memcpy(reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(dst_sf)),
                    reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(run.input_x_sf + static_cast<uint64_t>(token) * sf_bytes)), sf_bytes);
        return true;
    }
    bool send_peer_chunk_ready(const DispatchPrivateLayout& l, uint32_t peer, uint32_t batch_id, uint32_t epoch) {
        const auto* ch = find_dispatch_channel(run, CommDirection::kDispatchInput, peer);
        if (ch == nullptr) { io_error = 1u; return false; }
        uint64_t dst_addr = 0u;
        if (!remote_address(*ch, false, inbox_chunk_ready_rel_off(l, run.shape.rank, batch_id), 4u, dst_addr)) {
            io_error = 2u; return false;
        }
        HostAtomicMemOps::barrier_ddr();
        HostAtomicMemOps::store32(reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(dst_addr)), epoch);
        return true;
    }
    void flush_peer_send(uint32_t) {}
    void poll_send_queues() {}
    bool all_send_queues_drained() const { return io_error == 0u; }

    void copy_routed_block_payload(const DispatchPrivateLayout& l, uint32_t slot, uint32_t valid,
                                   const uint32_t* row_src, const uint32_t* row_token, const uint32_t* row_payload_seq) {
        const uint32_t H = run.shape.hidden;
        const uint32_t sf_bytes = static_cast<uint32_t>(sf1_row_bytes(H));
        auto* x1_base = region_ptr<uint8_t>(run.workspace_base, run.regions.x1, x1_byte_offset(slot, 0u, 0u, H));
        auto* sf1_base = region_ptr<uint8_t>(run.workspace_base, run.regions.sf1,
                                             sf1_elem_offset(slot, 0u, 0u, H) * sizeof(int16_t));
        const auto* inbox_x = region_ptr<uint8_t>(run.workspace_base, run.regions.d_recv_inbox, l.inbox_payload_off);
        const auto* inbox_sf = region_ptr<uint8_t>(run.workspace_base, run.regions.d_recv_inbox, l.inbox_sf_off);
        for (uint32_t m = 0u; m < valid; ++m) {
            const uint32_t src = row_src[m];
            if (src == run.shape.rank) {
                std::memcpy(x1_base + static_cast<uint64_t>(m) * H,
                            reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(run.input_x + static_cast<uint64_t>(row_token[m]) * H)), H);
                std::memcpy(sf1_base + static_cast<uint64_t>(m) * sf_bytes,
                            reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(run.input_x_sf + static_cast<uint64_t>(row_token[m]) * sf_bytes)), sf_bytes);
            } else {
                const uint64_t row_idx = static_cast<uint64_t>(src) * l.recv_payload_rows_per_src + row_payload_seq[m];
                std::memcpy(x1_base + static_cast<uint64_t>(m) * H, inbox_x + row_idx * H, H);
                std::memcpy(sf1_base + static_cast<uint64_t>(m) * sf_bytes, inbox_sf + row_idx * sf_bytes, sf_bytes);
            }
        }
    }

    void broadcast_peer_abort(uint32_t epoch) {
        const uint32_t R = run.shape.num_ranks;
        const uint32_t r = run.shape.rank;
        for (uint32_t peer = 0u; peer < R; ++peer) {
            if (peer == r) continue;
            const auto* ch = find_dispatch_channel(run, CommDirection::kAbortControl, peer);
            if (ch == nullptr || ch->owner_worker_id != local_id) continue;
            uint64_t dst_addr = 0u;
            if (!remote_address(*ch, true, static_cast<uint64_t>(r) * kSignalStrideBytes, 4u, dst_addr)) continue;
            HostAtomicMemOps::store32(reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(dst_addr)), epoch);
        }
    }
    void drain_on_abort() {}
};

// CPU backend for ② Weights
struct CpuWeightsExpander {
    template <typename StopFn>
    bool expand_worker_slice(const weights::WeightsPlan& plan, uint32_t layer_idx, uint32_t expert,
                             uint32_t slot, weights::K32Range range, StopFn&& should_stop) {
        if (range.count() == 0u) return true;
        const uint32_t H = plan.hidden, I = plan.intermediate_hidden;
        const uint32_t N_blocks = plan.layer_n_blocks(layer_idx);
        const uint32_t n_begin = range.n_begin;
        const uint32_t n_end = (range.n_end > 0u && range.n_end <= N_blocks) ? range.n_end : N_blocks;
        if (n_begin >= n_end) return true;
        const uint8_t* w4_base = reinterpret_cast<const uint8_t*>(
            static_cast<uintptr_t>(layer_idx == 0u ? plan.w4_l1 : plan.w4_l2));
        uint8_t* pool_base = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(
            plan.workspace_base + (layer_idx == 0u ? plan.w1_pool.offset : plan.w2_pool.offset)));
        for (uint32_t n = n_begin; n < n_end; ++n) {
            if (should_stop()) return false;
            for (uint32_t k32 = range.begin; k32 < range.end; ++k32) {
                const uint64_t src_off = (layer_idx == 0u)
                                             ? w4_l1_k32_slice_byte_offset(expert, n, k32, H, I)
                                             : w4_l2_k32_slice_byte_offset(expert, n, k32, H, I);
                const uint64_t dst_off = (layer_idx == 0u)
                                             ? w1_pool_k32_slice_byte_offset(slot, n, k32, H, I)
                                             : w2_pool_k32_slice_byte_offset(slot, n, k32, H, I);
                const uint8_t* src = w4_base + src_off;
                uint8_t* dst = pool_base + dst_off;
                constexpr uint32_t kInBytes = kBlockN * 16u;
                for (uint32_t i = 0u; i < kInBytes; ++i) {
                    const uint8_t p = src[i];
                    dst[2u * i] = unpack_fp4_nibble_to_fp8(p & 0x0fu);
                    dst[2u * i + 1u] = unpack_fp4_nibble_to_fp8((p >> 4) & 0x0fu);
                }
            }
        }
        return true;
    }
    void drain_writes() { HostAtomicMemOps::barrier_ddr(); }
    void finish() { HostAtomicMemOps::barrier_ddr(); }
};

// CPU backend for ③ GMM
struct CpuGmmTileExecutor {
    template <typename AbortFn>
    void execute(const RunConfig& cfg, const GmmTask& task, GmmDoneRecord& rec, AbortFn&& should_abort) {
        rec.slot = task.slot;
        rec.gen = task.gen;
        rec.layer = task.layer;
        rec.n_tile = task.n_tile;
        rec.err_code = static_cast<uint32_t>(ErrorCode::kOk);
        rec.err_obj_kind = static_cast<uint32_t>(ObjectKind::kNone);
        rec.err_obj_id = kNone;
        rec.err_expected = 0u;
        rec.err_observed = 0u;
        const bool is_linear1 = (task.layer == 1u);
        const bool is_shared = (task.kind == static_cast<uint32_t>(BlockKind::kShared));
        const uint32_t H = cfg.shape.hidden, I = cfg.shape.intermediate_hidden;
        const uint32_t Jmax = cfg.shape.j_max(), Amax = cfg.shape.a_max(), O = cfg.shape.num_z_slices();
        const uint32_t K = is_linear1 ? H : (is_shared ? cfg.shape.shared_intermediate() : I);
        const uint32_t num_k = K / kBlockK;
        const uint32_t num_n = is_linear1 ? (is_shared ? cfg.shape.a_shared() : cfg.shape.a_routed()) : O;

        const uint8_t* w_base = nullptr;
        const uint16_t* wsf_base = nullptr;
        uint32_t wsf_expert = 0u;
        if (is_shared) {
            w_base = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(is_linear1 ? cfg.shared_w1 : cfg.shared_w2));
            wsf_base = reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(is_linear1 ? cfg.shared_wsf1 : cfg.shared_wsf2));
        } else {
            const uint32_t wslot = task.expert;
            w_base = is_linear1
                         ? region_ptr<const uint8_t>(cfg.workspace_base, cfg.regions.w1_pool,
                                                     static_cast<uint64_t>(wslot) * w1_slot_bytes(H, I))
                         : region_ptr<const uint8_t>(cfg.workspace_base, cfg.regions.w2_pool,
                                                     static_cast<uint64_t>(wslot) * w2_slot_bytes(H, I));
            wsf_base = reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(is_linear1 ? cfg.wsf_l1 : cfg.wsf_l2));
            wsf_expert = task.expert;
        }

        std::vector<float> acc(static_cast<size_t>(task.valid) * kBlockN, 0.0f);
        for (uint32_t k_blk = 0u; k_blk < num_k; ++k_blk) {
            if (!is_linear1) {
                const uint32_t act_idx = act_ready_flat_idx(task.slot, k_blk, Amax);
                while (HostAtomicMemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.act_ready, act_idx)) != task.gen) {
                    if (should_abort()) {
                        rec.err_code = static_cast<uint32_t>(ErrorCode::kWaitTimeout);
                        return;
                    }
                    std::this_thread::yield();
                }
                HostAtomicMemOps::barrier_ddr();
            }
            const uint8_t* w_tile = w_base + weight_tile_byte_offset(task.n_tile, k_blk, K);
            for (uint32_t g32 = 0u; g32 < 8u; ++g32) {
                const uint32_t d0 = k_blk * kBlockK + g32 * 32u;
                const uint32_t sf_pair = d0 / 64u;
                const uint32_t sf_hi = (d0 / 32u) & 1u;
                const uint16_t* wsf_row = wsf_base + wsf_slice_elem_offset(wsf_expert, num_n, K, task.n_tile, sf_pair);
                float ws[kBlockN];
                for (uint32_t c = 0u; c < kBlockN; ++c) {
                    const uint8_t eb = static_cast<uint8_t>(sf_hi ? (wsf_row[c] >> 8) : (wsf_row[c] & 0xffu));
                    ws[c] = ue8m0_to_float(eb);
                }
                const uint8_t* w_g32 = w_tile + static_cast<uint64_t>(g32) * kBlockN * 32u;
                for (uint32_t m = 0u; m < task.valid; ++m) {
                    const uint8_t* x_row = nullptr;
                    uint16_t xsf_pair = 0u;
                    if (is_linear1) {
                        if (is_shared) {
                            const uint32_t tok = task.first + m;
                            x_row = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(cfg.input_x)) +
                                    static_cast<uint64_t>(tok) * H + d0;
                            xsf_pair = reinterpret_cast<const uint16_t*>(
                                static_cast<uintptr_t>(cfg.input_x_sf))[static_cast<uint64_t>(tok) * (H / 64u) + sf_pair];
                        } else {
                            x_row = region_ptr<const uint8_t>(cfg.workspace_base, cfg.regions.x1,
                                                              x1_byte_offset(task.slot, m, d0, H));
                            xsf_pair = *region_ptr<const uint16_t>(
                                cfg.workspace_base, cfg.regions.sf1,
                                sf1_elem_offset(task.slot, m, sf_pair, H) * sizeof(uint16_t));
                        }
                    } else {
                        x_row = region_ptr<const uint8_t>(cfg.workspace_base, cfg.regions.x2,
                                                          x2_byte_offset(task.slot, m, k_blk, g32 * 32u, Jmax));
                        xsf_pair = *region_ptr<const uint16_t>(
                            cfg.workspace_base, cfg.regions.sf2,
                            sf2_byte_offset(task.slot, k_blk, g32 / 2u, m, Jmax));
                    }
                    const float xs = ue8m0_to_float(static_cast<uint8_t>(sf_hi ? (xsf_pair >> 8) : (xsf_pair & 0xffu)));
                    float xf[32];
                    for (uint32_t i = 0u; i < 32u; ++i) xf[i] = e4m3fn_to_f32(x_row[i]) * xs;
                    for (uint32_t c = 0u; c < kBlockN; ++c) {
                        float dot = 0.0f;
                        const uint8_t* wc = w_g32 + static_cast<uint64_t>(c) * 32u;
                        for (uint32_t i = 0u; i < 32u; ++i) dot += xf[i] * e4m3fn_to_f32(wc[i]);
                        acc[static_cast<size_t>(m) * kBlockN + c] += dot * ws[c];
                    }
                }
            }
        }

        if (is_linear1) {
            uint16_t* gu = region_ptr<uint16_t>(cfg.workspace_base, cfg.regions.gu, 0u);
            for (uint32_t m = 0u; m < task.valid; ++m) {
                for (uint32_t c = 0u; c < kBlockN; ++c) {
                    gu[gu_elem_offset(task.slot, task.n_tile, m, c, Amax)] =
                        f32_to_bf16_rne(acc[static_cast<size_t>(m) * kBlockN + c]);
                }
            }
            HostAtomicMemOps::barrier_ddr();
            HostAtomicMemOps::store32(
                signal_ptr(cfg.workspace_base, cfg.regions.gu_ready, gu_ready_flat_idx(task.slot, task.n_tile, Amax)),
                task.gen);
        } else {
            uint16_t* z = region_ptr<uint16_t>(cfg.workspace_base, cfg.regions.z, 0u);
            for (uint32_t m = 0u; m < task.valid; ++m) {
                for (uint32_t c = 0u; c < kBlockN; ++c) {
                    z[z_elem_offset(task.slot, m, task.n_tile, c, H)] =
                        f32_to_bf16_rne(acc[static_cast<size_t>(m) * kBlockN + c]);
                }
            }
            HostAtomicMemOps::barrier_ddr();
            HostAtomicMemOps::store32(
                signal_ptr(cfg.workspace_base, cfg.regions.z_ready, z_ready_flat_idx(task.slot, task.n_tile, O)),
                task.gen);
        }
    }
    void flush_pending() { HostAtomicMemOps::barrier_ddr(); }
    bool try_attach_deferred_done_atomic(uint32_t*) { return false; }
    void finish() { HostAtomicMemOps::barrier_ddr(); }
};

// CPU backend for ④ SwiGLU
struct CpuSwigluTileEngine {
    void operator()(const RunConfig& run, uint32_t, uint32_t s, uint32_t g,
                    uint32_t kind, uint32_t valid, uint32_t a) const {
        uint8_t* x2_base = region_ptr<uint8_t>(run.workspace_base, run.regions.x2, 0u);
        uint8_t* sf2_base = region_ptr<uint8_t>(run.workspace_base, run.regions.sf2, 0u);
        swiglu_quant_slice_ref(run, s, kind, valid, a, x2_base, sf2_base);
        HostAtomicMemOps::barrier_ddr();
        HostAtomicMemOps::store32(
            signal_ptr(run.workspace_base, run.regions.act_ready,
                       act_ready_flat_idx(s, a, run.shape.a_max())),
            g);
    }
};

// Lightweight Mock C consumer: waits GDone[s]==g, captures Z[s] & BlockDesc[s], publishes Free[s]=g.
static void run_mock_c_consumer(RankState& st) {
    const RunConfig& run = st.cfg;
    const uint32_t B = run.shape.num_block_slots;
    const uint32_t H = run.shape.hidden;
    const uint32_t ep = run.epoch;
    st.captured.clear();
    uint32_t next_b = 0u;
    for (;;) {
        if (any_abort_active<HostAtomicMemOps>(run)) break;
        const uint32_t s = block_slot(next_b, B);
        const uint32_t g = block_gen(next_b, B);
        if (HostAtomicMemOps::load32(signal_ptr(run.workspace_base, run.regions.g_done, s)) == g) {
            HostAtomicMemOps::barrier_ddr();
            const auto* blk = block_desc_ptr(run.workspace_base + run.regions.block_desc.offset, s);
            CHECK(blk->epoch == ep);
            CHECK(blk->b == next_b);
            CapturedBlockZ cap{};
            cap.b = blk->b;
            cap.kind = blk->kind;
            cap.expert = blk->expert;
            cap.first = blk->first;
            cap.valid = blk->valid;
            cap.rows.resize(cap.valid);
            std::memcpy(cap.rows.data(), row_desc_ptr(run.workspace_base, run.regions, s, 0u),
                        cap.valid * sizeof(RowDesc));
            cap.z_bf16.resize(static_cast<size_t>(cap.valid) * H);
            const uint16_t* z_ws = region_ptr<const uint16_t>(run.workspace_base, run.regions.z, 0u);
            for (uint32_t m = 0u; m < cap.valid; ++m) {
                for (uint32_t h = 0u; h < H; ++h) {
                    cap.z_bf16[static_cast<size_t>(m) * H + h] = z_ws[z_elem_offset(s, m, h / kBlockN, h % kBlockN, H)];
                }
            }
            st.captured.push_back(std::move(cap));
            HostAtomicMemOps::barrier_ddr();
            HostAtomicMemOps::store32(signal_ptr(run.workspace_base, run.regions.block_free, s), g);
            ++next_b;
            continue;
        }
        if (HostAtomicMemOps::load32(signal_ptr(run.workspace_base, run.regions.g_end, 0u)) == ep) {
            const uint32_t total = HostAtomicMemOps::load32(signal_ptr(run.workspace_base, run.regions.nblocks, 0u));
            if (next_b >= total) break;
        }
        std::this_thread::yield();
    }
}

static PoolMap make_dwgs_pool_map(uint32_t nd, uint32_t nw, uint32_t ng, uint32_t ns) {
    PoolMap pm{};
    for (uint32_t i = 0u; i < kMaxAICores; ++i) {
        pm.aic_pool[i] = static_cast<uint32_t>(PoolId::kDisabled);
        pm.aic_local_id[i] = kNone;
    }
    for (uint32_t i = 0u; i < kMaxAIVCores; ++i) {
        pm.aiv_pool[i] = static_cast<uint32_t>(PoolId::kDisabled);
        pm.aiv_local_id[i] = kNone;
    }
    pm.pool_size[static_cast<uint32_t>(PoolId::kG)] = ng;
    for (uint32_t i = 0u; i < ng; ++i) { pm.aic_pool[i] = static_cast<uint32_t>(PoolId::kG); pm.aic_local_id[i] = i; }
    uint32_t cur = 0u;
    pm.pool_size[static_cast<uint32_t>(PoolId::kD)] = nd;
    for (uint32_t i = 0u; i < nd; ++i, ++cur) { pm.aiv_pool[cur] = static_cast<uint32_t>(PoolId::kD); pm.aiv_local_id[cur] = i; }
    pm.pool_size[static_cast<uint32_t>(PoolId::kW)] = nw;
    for (uint32_t i = 0u; i < nw; ++i, ++cur) { pm.aiv_pool[cur] = static_cast<uint32_t>(PoolId::kW); pm.aiv_local_id[cur] = i; }
    pm.pool_size[static_cast<uint32_t>(PoolId::kS)] = ns;
    for (uint32_t i = 0u; i < ns; ++i, ++cur) { pm.aiv_pool[cur] = static_cast<uint32_t>(PoolId::kS); pm.aiv_local_id[cur] = i; }
    return pm;
}

static void init_rank(RankState& st, uint32_t R, uint32_t r, uint32_t E, uint32_t F,
                      uint32_t T, uint32_t Tmax, uint32_t P, uint32_t H, uint32_t I, uint32_t B,
                      uint32_t nd, uint32_t nw, uint32_t ng, uint32_t ns, uint32_t epoch, float clamp_val = 7.0f) {
    ShapeConfig sh{};
    sh.num_ranks = R;
    sh.rank = r;
    sh.num_experts = E;
    sh.num_shared_experts = F;
    sh.num_tokens = T;
    sh.num_max_tokens_per_rank = Tmax;
    sh.num_topk = P;
    sh.hidden = H;
    sh.intermediate_hidden = I;
    sh.num_block_slots = B;

    const auto d_priv = recommended_dispatch_private_sizes(sh, false);
    PoolPrivateSizes priv{};
    priv.d_send_staging_bytes = d_priv.d_send_staging_bytes;
    priv.d_recv_inbox_bytes = d_priv.d_recv_inbox_bytes;
    priv.w_private_bytes = weights::required_w_private_bytes(nw, false);
    priv.g_private_bytes = gmm_private_bytes(B, sh.local_experts());
    priv.s_private_bytes = kSwigluPrivateSyncBytes;

    RegionTable rt{};
    CHECK(build_region_table(sh, priv, rt));
    st.ws.assign(static_cast<size_t>(rt.total_bytes), 0u);
    reset_dispatch_private_host(st.ws.data(), rt);
    zero_local_signals_host(st.ws.data(), rt);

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

    st.cfg = RunConfig{};
    st.cfg.protocol_version = kProtocolVersion;
    st.cfg.epoch = epoch;
    st.cfg.shape = sh;
    st.cfg.pool_map = make_dwgs_pool_map(nd, nw, ng, ns);
    st.cfg.regions = rt;
    st.cfg.workspace_base = reinterpret_cast<uint64_t>(st.ws.data());
    st.cfg.workspace_bytes = rt.total_bytes;
    st.cfg.activation_clamp = clamp_val;
    st.cfg.input_x = (T > 0u || F > 0u) ? reinterpret_cast<uint64_t>(st.input_x.data()) : 0u;
    st.cfg.input_x_sf = (T > 0u || F > 0u) ? reinterpret_cast<uint64_t>(st.input_x_sf.data()) : 0u;
    st.cfg.topk_idx = (T > 0u) ? reinterpret_cast<uint64_t>(st.topk_idx.data()) : 0u;
    st.cfg.topk_weights = (T > 0u) ? reinterpret_cast<uint64_t>(st.topk_weights.data()) : 0u;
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
}

static void wire_multirank_channels(std::vector<std::unique_ptr<RankState>>& ranks, uint32_t nd) {
    const uint32_t R = static_cast<uint32_t>(ranks.size());
    for (uint32_t r = 0u; r < R; ++r) {
        auto& st = *ranks[r];
        st.channels.clear();
        for (uint32_t peer = 0u; peer < R; ++peer) {
            if (peer == r) continue;
            const auto& pst = *ranks[peer];
            // Data channel: D -> peer.d_recv_inbox
            CommChannelDesc dch{};
            dch.owner_pool = static_cast<uint32_t>(PoolId::kD);
            dch.owner_worker_id = peer % nd;
            dch.direction = static_cast<uint32_t>(CommDirection::kDispatchInput);
            dch.peer_rank = peer;
            dch.backend = static_cast<uint32_t>(CommBackend::kMte);
            dch.local_reg_base = st.cfg.workspace_base;
            dch.local_reg_bytes = st.cfg.workspace_bytes;
            dch.remote_reg_base = pst.cfg.workspace_base;
            dch.remote_reg_bytes = pst.cfg.workspace_bytes;
            dch.remote_active_offset = pst.cfg.regions.d_recv_inbox.offset;
            dch.remote_active_bytes = pst.cfg.regions.d_recv_inbox.bytes;
            dch.remote_ctrl_offset = pst.cfg.regions.d_recv_inbox.offset;
            dch.remote_ctrl_bytes = pst.cfg.regions.d_recv_inbox.bytes;
            dch.explicit_payload_base = 1u;
            dch.queue_depth = 16u;
            st.channels.push_back(dch);

            // Abort control channel: D worker 0 -> peer.peer_abort
            CommChannelDesc ach{};
            ach.owner_pool = static_cast<uint32_t>(PoolId::kD);
            ach.owner_worker_id = 0u;
            ach.direction = static_cast<uint32_t>(CommDirection::kAbortControl);
            ach.peer_rank = peer;
            ach.backend = static_cast<uint32_t>(CommBackend::kMte);
            ach.local_reg_base = st.cfg.workspace_base;
            ach.local_reg_bytes = st.cfg.workspace_bytes;
            ach.remote_reg_base = pst.cfg.workspace_base;
            ach.remote_reg_bytes = pst.cfg.workspace_bytes;
            ach.remote_ctrl_offset = pst.cfg.regions.peer_abort.offset;
            ach.remote_ctrl_bytes = pst.cfg.regions.peer_abort.bytes;
            ach.explicit_payload_base = 1u;
            ach.queue_depth = 8u;
            st.channels.push_back(ach);
        }
        st.cfg.comm_channels_ptr = st.channels.empty() ? 0u : reinterpret_cast<uint64_t>(st.channels.data());
        st.cfg.num_comm_channels = static_cast<uint32_t>(st.channels.size());
        const uint32_t mask = pool_mask(PoolId::kD) | pool_mask(PoolId::kW) |
                              pool_mask(PoolId::kG) | pool_mask(PoolId::kS);
        CHECK(validate_run_config_status(st.cfg, false, mask) == ValidateStatus::kOk);
    }
}

static void launch_cluster_4pool(std::vector<std::unique_ptr<RankState>>& ranks) {
    std::vector<std::thread> threads;
    for (auto& rp : ranks) {
        RankState* st = rp.get();
        const uint32_t nd = st->cfg.pool_map.pool_size[static_cast<uint32_t>(PoolId::kD)];
        const uint32_t nw = st->cfg.pool_map.pool_size[static_cast<uint32_t>(PoolId::kW)];
        const uint32_t ng = st->cfg.pool_map.pool_size[static_cast<uint32_t>(PoolId::kG)];
        const uint32_t ns = st->cfg.pool_map.pool_size[static_cast<uint32_t>(PoolId::kS)];

        for (uint32_t i = 0u; i < nd; ++i) {
            threads.emplace_back([st, i, nd]() {
                DwgsHostIO io(*st, i, nd);
                Engine<DwgsHostIO, false> eng(st->cfg, i, nd, io, nullptr, 0u);
                eng.run();
            });
        }
        for (uint32_t i = 0u; i < nw; ++i) {
            threads.emplace_back([st, i, nw]() {
                weights::WeightsPlan plan{};
                weights::load_weights_plan(st->cfg, plan);
                CpuWeightsExpander exp{};
                weights::run_weights_worker<HostAtomicMemOps>(plan, i, nw, exp);
            });
        }
        for (uint32_t i = 0u; i < ng; ++i) {
            threads.emplace_back([st, i]() {
                CpuGmmTileExecutor exec{};
                run_gmm_worker<HostAtomicMemOps>(st->cfg, i, exec);
            });
        }
        for (uint32_t i = 0u; i < ns; ++i) {
            threads.emplace_back([st, i, ns]() {
                CpuSwigluTileEngine exec{};
                swiglu::run_swiglu_pool_impl<HostAtomicMemOps>(st->cfg, i, ns, exec);
            });
        }
        threads.emplace_back([st]() { run_mock_c_consumer(*st); });
    }
    for (auto& th : threads) th.join();
}

// Reference Z computation for a single token row through a given expert (or shared).
static std::vector<float> compute_golden_row(
    const RankState& dst_rank,
    const RankState& src_rank,
    bool is_shared,
    uint32_t e_local,
    uint32_t token,
    float alpha
) {
    const uint32_t H = dst_rank.cfg.shape.hidden;
    const uint32_t I = dst_rank.cfg.shape.intermediate_hidden;
    const uint32_t J = is_shared ? dst_rank.cfg.shape.shared_intermediate() : I;
    const uint32_t num_a = J / (kBlockN / 2u);
    const uint32_t O = H / kBlockN;

    std::vector<uint8_t> w1_fp8, w2_fp8;
    const uint8_t* w1_ptr = nullptr;
    const uint8_t* w2_ptr = nullptr;
    const uint16_t* wsf1_ptr = nullptr;
    const uint16_t* wsf2_ptr = nullptr;
    uint32_t wsf_exp = 0u;
    if (is_shared) {
        w1_ptr = dst_rank.shared_w1.data();
        w2_ptr = dst_rank.shared_w2.data();
        wsf1_ptr = dst_rank.shared_wsf1.data();
        wsf2_ptr = dst_rank.shared_wsf2.data();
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
        w1_ptr = w1_fp8.data();
        w2_ptr = w2_fp8.data();
        wsf1_ptr = dst_rank.wsf_l1.data();
        wsf2_ptr = dst_rank.wsf_l2.data();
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
                const uint32_t d0 = kb * kBlockK + g32 * 32u;
                const uint32_t sp = d0 / 64u, hi = (d0 / 32u) & 1u;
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
                for (uint32_t i = 0u; i < 32u; ++i) {
                    x2_q[a * 256u + c0 + i] = f32_to_e4m3fn_rn_sat(zval[c0 + i] * inv_s);
                }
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
                const uint32_t d0 = a * 256u + g32 * 32u;
                const uint32_t sp = d0 / 64u, hi = (d0 / 32u) & 1u;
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
        for (uint32_t c = 0u; c < kBlockN; ++c) {
            out[j * kBlockN + c] = bf16_to_f32(f32_to_bf16_rne(acc[c]));
        }
    }
    return out;
}

// -----------------------------------------------------------------------------
// Case 1: README §6 Example #1 (all-zero) & #2 (unit 0.375) with real D+W+G+S
// -----------------------------------------------------------------------------
static void test_dwgs_readme_acceptance() {
    for (int ex = 1; ex <= 2; ++ex) {
        std::vector<std::unique_ptr<RankState>> ranks;
        ranks.push_back(std::make_unique<RankState>());
        init_rank(*ranks[0], 1u, 0u, 1u, 0u, 1u, 1u, 1u, 1024u, 512u, 1u, 2u, 2u, 4u, 2u, 7u);
        auto& st = *ranks[0];
        st.topk_idx[0] = 0;
        st.topk_weights[0] = 0.5f;
        if (ex == 2) {
            st.input_x[0] = 0x38u;  // 1.0
            set_w4_elem(st.w4_l1.data(), 1024u, 0u, 0u, 0x2u);
            set_w4_elem(st.w4_l1.data(), 1024u, 0u, 256u, 0x2u);
            set_w4_elem(st.w4_l2.data(), 512u, 0u, 0u, 0x2u);
        }
        wire_multirank_channels(ranks, 2u);
        launch_cluster_4pool(ranks);

        CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.d_end, 0u) == 7u);
        CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.w_end, 0u) == 7u);
        CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.g_end, 0u) == 7u);
        CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.s_end, 0u) == 7u);
        CHECK(st.captured.size() == 1u);
        CHECK(st.captured[0].valid == 1u);
        const float expected = (ex == 1) ? 0.0f : 0.375f;
        CHECK(bf16_to_f32(st.captured[0].z_bf16[0]) == expected);
        for (uint32_t h = 1u; h < 1024u; ++h) CHECK(bf16_to_f32(st.captured[0].z_bf16[h]) == 0.0f);
    }
    std::printf("[PASS] test_dwgs_readme_acceptance (#1 zero & #2 0.375, B=1)\n");
}

// -----------------------------------------------------------------------------
// Case 2: R=1, L=7 3-round W lockstep + F=2 dual shared zero-copy + B=1 wrap +
//         -1 skip + empty experts + multi-round epoch 7 -> 12 -> 19 reuse
// -----------------------------------------------------------------------------
static void test_dwgs_b1_wrap_f2_l7_and_multi_epoch() {
    const uint32_t H = 1024u, I = 512u, L = 7u, F = 2u, Tmax = 10u, P = 3u, B = 1u;
    std::vector<std::unique_ptr<RankState>> ranks;
    ranks.push_back(std::make_unique<RankState>());
    init_rank(*ranks[0], 1u, 0u, L, F, 6u, Tmax, P, H, I, B, 2u, 4u, 4u, 4u, 7u);
    auto& st = *ranks[0];

    std::mt19937 rng(20261221u);
    const uint8_t fp8_vals[] = {0x38u, 0x3cu, 0x40u, 0xb8u, 0xbcu, 0x30u};
    const uint8_t fp4_vals[] = {0x0u, 0x1u, 0x2u, 0x3u, 0xau, 0xbu};
    for (auto& v : st.input_x) v = fp8_vals[rng() % 6];
    for (size_t i = 0u; i < st.w4_l1.sz; ++i) st.w4_l1.data()[i] = static_cast<uint8_t>(fp4_vals[rng() % 6] | (fp4_vals[rng() % 6] << 4));
    for (size_t i = 0u; i < st.w4_l2.sz; ++i) st.w4_l2.data()[i] = static_cast<uint8_t>(fp4_vals[rng() % 6] | (fp4_vals[rng() % 6] << 4));
    for (auto& v : st.shared_w1) v = fp8_vals[rng() % 6];
    for (auto& v : st.shared_w2) v = fp8_vals[rng() % 6];

    // Leave experts 0, 3, 5 empty -> tests 3-round lockstep with e=6 on slot 0!
    const int64_t routes[6][3] = {
        {1, -1, 6}, {2, 4, -1}, {1, 2, 6}, {4, -1, 1}, {6, 2, 4}, {-1, 6, 1}
    };
    for (uint32_t t = 0u; t < 6u; ++t) {
        for (uint32_t p = 0u; p < P; ++p) {
            st.topk_idx[t * P + p] = routes[t][p];
            st.topk_weights[t * P + p] = (routes[t][p] < 0) ? 0.0f : (0.25f + 0.1f * static_cast<float>(p));
        }
    }
    wire_multirank_channels(ranks, 2u);

    for (uint32_t ep : {7u, 12u, 19u}) {
        st.cfg.epoch = ep;
        zero_local_signals_host(st.ws.data(), st.cfg.regions);  // deliberately NOT resetting d_send_staging/d_recv_inbox!
        launch_cluster_4pool(ranks);

        CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.d_end, 0u) == ep);
        CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.w_end, 0u) == ep);
        CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.g_end, 0u) == ep);
        CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.s_end, 0u) == ep);
        for (uint32_t e = 0u; e < L; ++e) {
            CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.w1_ready, e) == 1u);
            CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.w2_ready, e) == 1u);
        }
        CHECK(st.captured.size() == 5u);  // 1 shared + 4 non-empty routed experts (1, 2, 4, 6)

        for (const auto& blk : st.captured) {
            const bool is_sh = (blk.kind == static_cast<uint32_t>(BlockKind::kShared));
            for (uint32_t m = 0u; m < blk.valid; ++m) {
                const uint32_t tok = is_sh ? (blk.first + m) : blk.rows[m].token;
                const float alpha = is_sh ? 1.0f : blk.rows[m].alpha;
                const auto ref = compute_golden_row(st, st, is_sh, is_sh ? 0u : blk.expert, tok, alpha);
                for (uint32_t h = 0u; h < H; ++h) {
                    const float got = bf16_to_f32(blk.z_bf16[static_cast<size_t>(m) * H + h]);
                    CHECK(got == ref[h]);
                }
            }
        }
    }
    std::printf("[PASS] test_dwgs_b1_wrap_f2_l7_and_multi_epoch (B=1, L=7, F=2, epoch 7->12->19 bit-exact)\n");
}

// -----------------------------------------------------------------------------
// Case 3: Multi-rank R=4 full 4-pool concurrent pipeline (with empty rank T=0)
// -----------------------------------------------------------------------------
static void test_dwgs_multirank_r4_full_pipeline() {
    const uint32_t R = 4u, L = 4u, E = R * L, F = 1u, Tmax = 8u, P = 4u, H = 1024u, I = 512u, B = 2u;
    const uint32_t T_per_rank[4] = {6u, 5u, 4u, 0u};  // rank 3 has T=0 (empty input, computes remote rows!)

    std::vector<std::unique_ptr<RankState>> ranks;
    std::mt19937 rng(777u);
    const uint8_t fp8_vals[] = {0x38u, 0x3cu, 0xb8u, 0x30u};
    const uint8_t fp4_vals[] = {0x0u, 0x1u, 0x2u, 0xau};

    for (uint32_t r = 0u; r < R; ++r) {
        ranks.push_back(std::make_unique<RankState>());
        init_rank(*ranks[r], R, r, E, F, T_per_rank[r], Tmax, P, H, I, B, 2u, 2u, 4u, 2u, 9u);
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
    wire_multirank_channels(ranks, 2u);
    launch_cluster_4pool(ranks);

    size_t total_rows_verified = 0u;
    for (uint32_t r = 0u; r < R; ++r) {
        const auto& st = *ranks[r];
        CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.d_end, 0u) == 9u);
        CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.w_end, 0u) == 9u);
        CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.g_end, 0u) == 9u);
        CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.s_end, 0u) == 9u);
        for (const auto& blk : st.captured) {
            const bool is_sh = (blk.kind == static_cast<uint32_t>(BlockKind::kShared));
            if (is_sh) CHECK(T_per_rank[r] > 0u);  // empty rank 3 must emit 0 shared blocks
            for (uint32_t m = 0u; m < blk.valid; ++m) {
                const uint32_t src_r = is_sh ? r : blk.rows[m].src_rank;
                const uint32_t tok = is_sh ? (blk.first + m) : blk.rows[m].token;
                const float alpha = is_sh ? 1.0f : blk.rows[m].alpha;
                const auto ref = compute_golden_row(st, *ranks[src_r], is_sh, is_sh ? 0u : blk.expert, tok, alpha);
                for (uint32_t h = 0u; h < H; ++h) {
                    const float got = bf16_to_f32(blk.z_bf16[static_cast<size_t>(m) * H + h]);
                    CHECK(got == ref[h]);
                }
                ++total_rows_verified;
            }
        }
    }
    CHECK(total_rows_verified > 40u);
    std::printf("[PASS] test_dwgs_multirank_r4_full_pipeline (R=4, B=2, empty rank 3, %zu Z rows bit-exact)\n",
                total_rows_verified);
}

// -----------------------------------------------------------------------------
// Case 4: 4-Pool cross-rank Abort propagation (64-bit invalid topk_idx on rank 0)
// -----------------------------------------------------------------------------
static void test_dwgs_four_pool_abort() {
    const uint32_t R = 2u, E = 4u, F = 0u, Tmax = 4u, P = 2u, H = 1024u, I = 512u, B = 2u;
    std::vector<std::unique_ptr<RankState>> ranks;
    for (uint32_t r = 0u; r < R; ++r) {
        ranks.push_back(std::make_unique<RankState>());
        init_rank(*ranks[r], R, r, E, F, 2u, Tmax, P, H, I, B, 2u, 2u, 2u, 2u, 11u);
        for (uint32_t t = 0u; t < 2u; ++t) {
            ranks[r]->topk_idx[t * P + 0u] = 0;
            ranks[r]->topk_idx[t * P + 1u] = 2;
            ranks[r]->topk_weights[t * P + 0u] = 0.5f;
            ranks[r]->topk_weights[t * P + 1u] = 0.5f;
        }
    }
    // Inject 64-bit out-of-range topk_idx on rank 0 (low 32 bits == 0, high 32 bits == 1!)
    ranks[0]->topk_idx[1] = (1LL << 32);
    wire_multirank_channels(ranks, 2u);
    launch_cluster_4pool(ranks);

    for (uint32_t r = 0u; r < R; ++r) {
        const auto& st = *ranks[r];
        CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.d_end, 0u) == 0u);
        // Pool W is decoupled from D/G/S and may legitimately finish local weight expansion before PeerAbort arrives.
        CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.g_end, 0u) == 0u);
        CHECK(*signal_ptr(st.cfg.workspace_base, st.cfg.regions.s_end, 0u) == 0u);
    }
    CHECK(*signal_ptr(ranks[0]->cfg.workspace_base, ranks[0]->cfg.regions.abort_slots,
                      static_cast<uint32_t>(PoolId::kD)) == 11u);
    CHECK(*signal_ptr(ranks[1]->cfg.workspace_base, ranks[1]->cfg.regions.peer_abort, 0u) == 11u);
    std::printf("[PASS] test_dwgs_four_pool_abort (64-bit invalid topk_idx -> 2-rank 4-pool clean drain, 0 forged End)\n");
}

}  // namespace

int main() {
    test_dwgs_readme_acceptance();
    test_dwgs_b1_wrap_f2_l7_and_multi_epoch();
    test_dwgs_multirank_r4_full_pipeline();
    test_dwgs_four_pool_abort();
    std::printf("ALL Stage 3 D+W+G+S CPU 4-pool integration tests PASSED.\n");
    return 0;
}
