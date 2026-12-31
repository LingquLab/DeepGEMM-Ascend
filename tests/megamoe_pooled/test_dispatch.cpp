// Copyright (c) 2026, DeepGEMM Ascend contributors.
// Comprehensive WSL/Host functional, protocol, concurrency, multi-rank, and error-injection
// verification suite for MegaMoE v2 Dispatch pool (MM-001..MM-016).

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <random>
#include <set>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <vector>

#include "full5_qp_plan.hpp"

#include <deep_gemm/megamoe_pooled/common.hpp>
#include <deep_gemm/megamoe_pooled/dispatch/channel_policy.hpp>
#include <deep_gemm/megamoe_pooled/dispatch/dispatch.hpp>

using namespace deep_gemm::megamoe_pooled;
using namespace deep_gemm::megamoe_pooled::dispatch;

#define CHECK(cond)                                                                         \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
            std::abort();                                                                   \
        }                                                                                   \
    } while (0)

namespace {

// -----------------------------------------------------------------------------
// Host atomic memory operations matching DeviceMemOps semantics
// -----------------------------------------------------------------------------

struct HostMemOps {
    static uint32_t load32(const uint32_t* p) {
        return __atomic_load_n(p, __ATOMIC_ACQUIRE);
    }
    static void store32(uint32_t* p, uint32_t v) {
        __atomic_store_n(p, v, __ATOMIC_RELEASE);
    }
    static uint64_t load64(const uint64_t* p) {
        return __atomic_load_n(p, __ATOMIC_ACQUIRE);
    }
    static void store64(uint64_t* p, uint64_t v) {
        __atomic_store_n(p, v, __ATOMIC_RELEASE);
    }
    static uint32_t fetch_add32(uint32_t* p, uint32_t inc) {
        return __atomic_fetch_add(p, inc, __ATOMIC_ACQ_REL);
    }
    static void barrier_ddr() {
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
};

// -----------------------------------------------------------------------------
// Simulated single-rank / multi-rank workspace and HostIO
// -----------------------------------------------------------------------------

struct RankContext {
    RunConfig cfg{};
    std::vector<uint8_t> ws_storage;
    std::vector<uint8_t> x_data;
    std::vector<int16_t> x_sf_data;
    std::vector<int64_t> topk_idx;
    std::vector<float> topk_weights;
    std::vector<uint32_t> expert_recv_stats_buf;
    std::vector<int32_t> cumulative_stats_buf;
    std::vector<CommChannelDesc> channels;

    // Instrumentation for strict verification
    std::atomic<uint32_t> forbidden_weight_reads{0u};
    std::vector<uint8_t> weight_read_forbidden_mask;
    uint32_t src_slot_cap_override = 0u;
    uint32_t recv_slot_cap_override = 0u;
    uint32_t send_staging_rows_override = 0u;
    uint32_t payload_batch_rows = kDefaultPayloadBatchRows;
    uint32_t trace_lane_capacity_override = 0u;
    uint32_t inject_transport_error_on_peer = kNone;

    uint8_t* ws_ptr() const { return reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(cfg.workspace_base)); }
};

struct ClusterContext {
    std::vector<std::unique_ptr<RankContext>> ranks;
    bool delay_remote_delivery = false;
};

struct HostIO {
    ClusterContext& cluster;
    RankContext& ctx;
    const RunConfig& run;
    uint32_t local_id;
    uint32_t pool_size;
    uint32_t io_error = 0u;

    HostIO(ClusterContext& cl, RankContext& c, uint32_t lid, uint32_t psz)
        : cluster(cl), ctx(c), run(c.cfg), local_id(lid), pool_size(psz) {}

    uint32_t src_slot_cap_override() const { return ctx.src_slot_cap_override; }
    uint32_t recv_slot_cap_override() const { return ctx.recv_slot_cap_override; }
    uint32_t send_staging_rows_override() const { return ctx.send_staging_rows_override; }
    uint32_t payload_batch_rows() const { return ctx.payload_batch_rows; }
    uint32_t trace_lane_capacity_override() const { return ctx.trace_lane_capacity_override; }

    void barrier_ddr() const { HostMemOps::barrier_ddr(); }
    void backoff() const { std::this_thread::yield(); }
    bool stopped() const { return any_abort_active<HostMemOps>(run); }

    bool local_abort_active() const {
        const uint32_t ep = run.epoch;
        if (HostMemOps::load32(signal_ptr(run.workspace_base, run.regions.local_stop, 0u)) == ep) return true;
        for (uint32_t p = 0u; p < kNumPools; ++p) {
            if (HostMemOps::load32(signal_ptr(run.workspace_base, run.regions.abort_slots, p)) == ep) return true;
        }
        return false;
    }

    uint32_t transport_error() const { return io_error; }

    // --- d_send_staging ---

    uint64_t* barrier_slot_ptr(const DispatchPrivateLayout& l, uint32_t worker) const {
        return region_ptr<uint64_t>(
            run.workspace_base, run.regions.d_send_staging,
            l.barrier_slots_off + static_cast<uint64_t>(worker) * kSignalStrideBytes);
    }
    void store_barrier_tag(const DispatchPrivateLayout& l, uint32_t worker, uint64_t tag) {
        HostMemOps::store64(barrier_slot_ptr(l, worker), tag);
    }
    uint64_t load_barrier_tag(const DispatchPrivateLayout& l, uint32_t worker) const {
        return HostMemOps::load64(barrier_slot_ptr(l, worker));
    }

    uint32_t* ctrl_ptr(const DispatchPrivateLayout& l, CtrlScalarId id) const {
        return region_ptr<uint32_t>(
            run.workspace_base, run.regions.d_send_staging,
            l.ctrl_scalars_off + static_cast<uint64_t>(id) * kSignalStrideBytes);
    }
    void store_ctrl(const DispatchPrivateLayout& l, CtrlScalarId id, uint32_t val) {
        HostMemOps::store32(ctrl_ptr(l, id), val);
    }
    uint32_t load_ctrl(const DispatchPrivateLayout& l, CtrlScalarId id) const {
        return HostMemOps::load32(ctrl_ptr(l, id));
    }
    uint32_t atomic_add_ctrl(const DispatchPrivateLayout& l, CtrlScalarId id, uint32_t inc) {
        return HostMemOps::fetch_add32(ctrl_ptr(l, id), inc);
    }

    ErrorSlot* worker_error_ptr(const DispatchPrivateLayout& l, uint32_t worker) const {
        return region_ptr<ErrorSlot>(
            run.workspace_base, run.regions.d_send_staging,
            l.worker_errors_off + static_cast<uint64_t>(worker) * kErrorStrideBytes);
    }
    void clear_worker_error(const DispatchPrivateLayout& l, uint32_t worker) {
        HostMemOps::store32(&worker_error_ptr(l, worker)->record.epoch, 0u);
    }
    void record_worker_error(const DispatchPrivateLayout& l, uint32_t worker, const ErrorRecord& rec) {
        auto* dst = worker_error_ptr(l, worker);
        if (HostMemOps::load32(&dst->record.epoch) == run.epoch) return;
        HostMemOps::store32(&dst->record.code, rec.code);
        HostMemOps::store32(&dst->record.object_kind, rec.object_kind);
        HostMemOps::store32(&dst->record.object_id, rec.object_id);
        HostMemOps::store32(&dst->record.expected, rec.expected);
        HostMemOps::store32(&dst->record.observed, rec.observed);
        HostMemOps::store32(&dst->record.origin_rank, rec.origin_rank);
        HostMemOps::store32(&dst->record.origin_pool, rec.origin_pool);
        HostMemOps::barrier_ddr();
        HostMemOps::store32(&dst->record.epoch, rec.epoch);
    }
    void publish_error_and_abort(const ErrorRecord& rec) {
        publish_pool_error_and_abort<HostMemOps>(
            run, PoolId::kD, static_cast<ErrorCode>(rec.code), static_cast<ObjectKind>(rec.object_kind),
            rec.object_id, rec.expected, rec.observed);
    }

    uint32_t* src_expert_count_ptr(const DispatchPrivateLayout& l, uint32_t e_global) const {
        return region_ptr<uint32_t>(
            run.workspace_base, run.regions.d_send_staging,
            l.src_expert_count_off + static_cast<uint64_t>(e_global) * sizeof(uint32_t));
    }
    void store_src_expert_count(const DispatchPrivateLayout& l, uint32_t e_global, uint32_t val) {
        HostMemOps::store32(src_expert_count_ptr(l, e_global), val);
    }
    uint32_t load_src_expert_count(const DispatchPrivateLayout& l, uint32_t e_global) const {
        return HostMemOps::load32(src_expert_count_ptr(l, e_global));
    }
    uint32_t atomic_add_src_expert_count(const DispatchPrivateLayout& l, uint32_t e_global, uint32_t inc) {
        return HostMemOps::fetch_add32(src_expert_count_ptr(l, e_global), inc);
    }

    SrcRouteEntry* src_route_ptr(const DispatchPrivateLayout& l, uint32_t e_global, uint32_t slot) const {
        const uint64_t idx = static_cast<uint64_t>(e_global) * l.src_slot_cap + slot;
        return region_ptr<SrcRouteEntry>(
            run.workspace_base, run.regions.d_send_staging,
            l.src_expert_routes_off + idx * sizeof(SrcRouteEntry));
    }
    void store_src_route(const DispatchPrivateLayout& l, uint32_t e_global, uint32_t slot, const SrcRouteEntry& e) {
        *src_route_ptr(l, e_global, slot) = e;
    }
    SrcRouteEntry load_src_route(const DispatchPrivateLayout& l, uint32_t e_global, uint32_t slot) const {
        return *src_route_ptr(l, e_global, slot);
    }

    ExpertPlanEntry* expert_plan_ptr(const DispatchPrivateLayout& l, uint32_t e_local) const {
        return region_ptr<ExpertPlanEntry>(
            run.workspace_base, run.regions.d_send_staging,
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
        return region_ptr<uint32_t>(
            run.workspace_base, run.regions.d_send_staging,
            l.expert_src_prefix_off + flat * sizeof(uint32_t));
    }
    void store_expert_src_prefix(const DispatchPrivateLayout& l, uint32_t e_local, uint32_t idx, uint32_t val) {
        HostMemOps::store32(expert_src_prefix_ptr(l, e_local, idx), val);
    }
    uint32_t load_expert_src_prefix(const DispatchPrivateLayout& l, uint32_t e_local, uint32_t idx) const {
        return HostMemOps::load32(expert_src_prefix_ptr(l, e_local, idx));
    }

    // --- Inputs & public outputs ---

    int64_t load_topk_idx(uint64_t flat_tp) const {
        CHECK(run.topk_idx != 0u);
        const auto* p = reinterpret_cast<const int64_t*>(static_cast<uintptr_t>(run.topk_idx));
        return p[flat_tp];
    }

    uint32_t load_topk_weight_bits(uint64_t flat_tp) const {
        CHECK(run.topk_weights != 0u);
        if (flat_tp < ctx.weight_read_forbidden_mask.size() && ctx.weight_read_forbidden_mask[flat_tp] != 0u) {
            ctx.forbidden_weight_reads.fetch_add(1u, std::memory_order_relaxed);
        }
        const auto* p = reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(run.topk_weights));
        return p[flat_tp];
    }

    void store_expect(uint32_t t, uint32_t mask) {
        auto* p = region_ptr<uint32_t>(
            run.workspace_base, run.regions.expect_mask, static_cast<uint64_t>(t) * sizeof(uint32_t));
        HostMemOps::store32(p, mask);
    }

    void store_return_map(uint64_t flat_tp, uint32_t rid) {
        auto* p = region_ptr<uint32_t>(
            run.workspace_base, run.regions.return_map, flat_tp * sizeof(uint32_t));
        HostMemOps::store32(p, rid);
    }

    void publish_route_ready(uint32_t epoch) {
        HostMemOps::barrier_ddr();
        HostMemOps::store32(signal_ptr(run.workspace_base, run.regions.route_ready, 0u), epoch);
    }

    void publish_expert_block_count(uint32_t e_local, uint32_t num_blocks, uint32_t epoch) {
        auto* slot = expert_count_slot_ptr(run.workspace_base, run.regions, e_local);
        HostMemOps::store32(&slot->count, num_blocks);
        HostMemOps::barrier_ddr();
        HostMemOps::store32(&slot->ready_epoch, epoch);
    }

    void store_expert_recv_stat(uint32_t src, uint32_t e_local, uint32_t cnt) {
        const uint64_t flat = static_cast<uint64_t>(src) * run.shape.local_experts() + e_local;
        auto* p = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(run.expert_recv_stats));
        HostMemOps::store32(&p[flat], cnt);
    }

    void add_cumulative_recv_stat(uint32_t e_local, int32_t delta) {
        auto* p = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(run.cumulative_local_expert_recv_stats));
        const int32_t prev = static_cast<int32_t>(HostMemOps::load32(&p[e_local]));
        HostMemOps::store32(&p[e_local], static_cast<uint32_t>(prev + delta));
    }

    bool acquire_block_free(uint32_t s, uint32_t expected_gen) const {
        if (HostMemOps::load32(signal_ptr(run.workspace_base, run.regions.block_free, s)) == expected_gen) {
            HostMemOps::barrier_ddr();
            return true;
        }
        return false;
    }

    void write_block_and_rows(uint32_t s, const BlockDesc& desc, const RowDesc* rows, uint32_t valid) {
        auto* blk = block_desc_ptr(run.workspace_base + run.regions.block_desc.offset, s);
        *blk = desc;
        auto* dst_rows = row_desc_ptr(run.workspace_base, run.regions, s, 0u);
        std::memcpy(dst_rows, rows, static_cast<size_t>(valid) * sizeof(RowDesc));
    }

    void publish_plan_ready(uint32_t s, uint32_t g) {
        HostMemOps::barrier_ddr();
        HostMemOps::store32(signal_ptr(run.workspace_base, run.regions.plan_ready, s), g);
    }

    void publish_x_ready(uint32_t s, uint32_t g) {
        HostMemOps::barrier_ddr();
        HostMemOps::store32(signal_ptr(run.workspace_base, run.regions.x_ready, s), g);
    }

    void publish_nblocks_and_d_end(uint32_t total_blocks, uint32_t epoch) {
        HostMemOps::store32(signal_ptr(run.workspace_base, run.regions.nblocks, 0u), total_blocks);
        HostMemOps::barrier_ddr();
        HostMemOps::store32(signal_ptr(run.workspace_base, run.regions.d_end, 0u), epoch);
    }

    // --- d_recv_inbox ---

    uint64_t inbox_count_rel_off(const DispatchPrivateLayout& l, uint32_t src, uint32_t e_local) const {
        const uint64_t flat = static_cast<uint64_t>(src) * run.shape.local_experts() + e_local;
        return l.inbox_counts_off + flat * sizeof(uint64_t);
    }
    uint64_t inbox_meta_rel_off(
        const DispatchPrivateLayout& l, uint32_t e_local, uint32_t src, uint32_t idx
    ) const {
        const uint64_t flat =
            (static_cast<uint64_t>(e_local) * run.shape.num_ranks + src) * l.recv_slot_cap + idx;
        return l.inbox_meta_off + flat * l.meta_entry_bytes;
    }
    uint64_t inbox_chunk_ready_rel_off(const DispatchPrivateLayout& l, uint32_t src, uint32_t batch_id) const {
        const uint64_t flat = static_cast<uint64_t>(src) * l.max_batches_per_src + batch_id;
        return l.inbox_chunk_ready_off + flat * kSignalStrideBytes;
    }

    void store_local_inbox_count(const DispatchPrivateLayout& l, uint32_t src, uint32_t e_local, uint64_t packed) {
        auto* p = region_ptr<uint64_t>(
            run.workspace_base, run.regions.d_recv_inbox, inbox_count_rel_off(l, src, e_local));
        HostMemOps::store64(p, packed);
    }
    uint64_t load_local_inbox_count(const DispatchPrivateLayout& l, uint32_t src, uint32_t e_local) const {
        auto* p = region_ptr<uint64_t>(
            run.workspace_base, run.regions.d_recv_inbox, inbox_count_rel_off(l, src, e_local));
        return HostMemOps::load64(p);
    }

    void store_local_inbox_meta(
        const DispatchPrivateLayout& l, uint32_t e_local, uint32_t src, uint32_t idx,
        const SrcRouteEntry& entry, uint32_t epoch
    ) {
        const uint64_t off = inbox_meta_rel_off(l, e_local, src, idx);
        if (l.compact_return_id) {
            auto* p = region_ptr<WireRoute16>(run.workspace_base, run.regions.d_recv_inbox, off);
            p->token_topk_idx = entry.token_topk_idx;
            p->return_id = entry.return_id;
            p->alpha_bits = entry.alpha_bits;
            p->epoch = epoch;
        } else {
            auto* p = region_ptr<uint64_t>(run.workspace_base, run.regions.d_recv_inbox, off);
            HostMemOps::store64(p, pack_wire_meta_8b(entry.token_topk_idx, entry.alpha_bits));
        }
    }

    bool load_local_inbox_meta(
        const DispatchPrivateLayout& l, uint32_t e_local, uint32_t src, uint32_t idx,
        uint32_t Tmax, uint32_t P, uint32_t expected_epoch, SrcRouteEntry& out
    ) const {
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
        auto* p = region_ptr<uint64_t>(run.workspace_base, run.regions.d_recv_inbox, off);
        const uint64_t rec = HostMemOps::load64(p);
        if ((static_cast<uint32_t>(rec) & kWireArrivalBit) == 0u) return false;
        unpack_wire_meta_8b(rec, out.token_topk_idx, out.alpha_bits);
        const uint32_t token = out.token_topk_idx / P;
        const uint32_t topk_pos = out.token_topk_idx % P;
        out.return_id = topk_pos * Tmax + token;
        out.reserved = 0u;
        return true;
    }

    bool acquire_inbox_chunk_ready(
        const DispatchPrivateLayout& l, uint32_t src, uint32_t batch_id, uint32_t epoch
    ) const {
        auto* p = region_ptr<uint32_t>(
            run.workspace_base, run.regions.d_recv_inbox, inbox_chunk_ready_rel_off(l, src, batch_id));
        if (HostMemOps::load32(p) == epoch) {
            HostMemOps::barrier_ddr();
            return true;
        }
        return false;
    }

    // --- Cross-rank simulation via CommChannelDesc explicit remote addresses ---

    bool owns_dispatch_peer(uint32_t peer) const {
        const auto* ch = find_dispatch_channel(run, CommDirection::kDispatchInput, peer);
        return ch != nullptr && ch->owner_worker_id == local_id;
    }

    bool peer_uses_push_payload(uint32_t peer) const {
        const auto* ch = find_dispatch_channel(run, CommDirection::kDispatchInput, peer);
        return ch != nullptr && ch->backend != static_cast<uint32_t>(CommBackend::kLocalCopy);
    }

    bool src_uses_push_payload(uint32_t src) const {
        return src != run.shape.rank;
    }

    bool send_peer_meta(
        const DispatchPrivateLayout& l, uint32_t peer, uint32_t e_local, uint32_t e_global,
        uint32_t cnt, uint32_t epoch
    ) {
        if (ctx.inject_transport_error_on_peer == peer) { io_error = 0x55u; return false; }
        const auto* ch = find_dispatch_channel(run, CommDirection::kDispatchInput, peer);
        if (ch == nullptr) { io_error = 1u; return false; }
        const uint64_t rel_off = inbox_meta_rel_off(l, e_local, run.shape.rank, 0u);
        const uint64_t bytes = static_cast<uint64_t>(cnt) * l.meta_entry_bytes;
        uint64_t dst_addr = 0u;
        if (!remote_address(*ch, false, rel_off, bytes, dst_addr)) { io_error = 2u; return false; }

        for (uint32_t k = 0u; k < cnt; ++k) {
            const SrcRouteEntry entry = load_src_route(l, e_global, k);
            if (l.compact_return_id) {
                auto* dst = reinterpret_cast<WireRoute16*>(
                    static_cast<uintptr_t>(dst_addr + static_cast<uint64_t>(k) * sizeof(WireRoute16)));
                dst->token_topk_idx = entry.token_topk_idx;
                dst->return_id = entry.return_id;
                dst->alpha_bits = entry.alpha_bits;
                dst->epoch = epoch;
            } else {
                auto* dst = reinterpret_cast<uint64_t*>(
                    static_cast<uintptr_t>(dst_addr + static_cast<uint64_t>(k) * sizeof(uint64_t)));
                HostMemOps::store64(dst, pack_wire_meta_8b(entry.token_topk_idx, entry.alpha_bits));
            }
        }
        return true;
    }

    bool send_peer_count(const DispatchPrivateLayout& l, uint32_t peer, uint32_t e_local, uint64_t packed) {
        if (ctx.inject_transport_error_on_peer == peer) { io_error = 0x55u; return false; }
        const auto* ch = find_dispatch_channel(run, CommDirection::kDispatchInput, peer);
        if (ch == nullptr) { io_error = 1u; return false; }
        if (cluster.delay_remote_delivery) {
            std::this_thread::sleep_for(std::chrono::microseconds(100 * ((run.shape.rank + peer) % 3 + 1)));
        }
        const uint64_t rel_off = inbox_count_rel_off(l, run.shape.rank, e_local);
        uint64_t dst_addr = 0u;
        if (!remote_address(*ch, false, rel_off, sizeof(uint64_t), dst_addr)) { io_error = 2u; return false; }
        HostMemOps::barrier_ddr();
        HostMemOps::store64(reinterpret_cast<uint64_t*>(static_cast<uintptr_t>(dst_addr)), packed);
        return true;
    }

    bool try_send_peer_payload_row(
        const DispatchPrivateLayout& l, uint32_t peer, uint32_t token, uint32_t src_row_seq
    ) {
        if (ctx.inject_transport_error_on_peer == peer) { io_error = 0x55u; return false; }
        const auto* ch = find_dispatch_channel(run, CommDirection::kDispatchInput, peer);
        if (ch == nullptr) { io_error = 1u; return false; }
        const uint32_t H = run.shape.hidden;
        const uint32_t sf_bytes = static_cast<uint32_t>(sf1_row_bytes(H));
        const uint64_t row_idx = static_cast<uint64_t>(run.shape.rank) * l.recv_payload_rows_per_src + src_row_seq;
        const uint64_t dst_x_rel = l.inbox_payload_off + row_idx * H;
        const uint64_t dst_sf_rel = l.inbox_sf_off + row_idx * sf_bytes;
        uint64_t dst_x_addr = 0u, dst_sf_addr = 0u;
        if (!remote_address(*ch, false, dst_x_rel, H, dst_x_addr) ||
            !remote_address(*ch, false, dst_sf_rel, sf_bytes, dst_sf_addr)) {
            io_error = 2u;
            return false;
        }
        const auto* src_x = reinterpret_cast<const uint8_t*>(
            static_cast<uintptr_t>(run.input_x + static_cast<uint64_t>(token) * H));
        const auto* src_sf = reinterpret_cast<const uint8_t*>(
            static_cast<uintptr_t>(run.input_x_sf + static_cast<uint64_t>(token) * sf_bytes));
        std::memcpy(reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(dst_x_addr)), src_x, H);
        std::memcpy(reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(dst_sf_addr)), src_sf, sf_bytes);
        return true;
    }

    bool send_peer_chunk_ready(
        const DispatchPrivateLayout& l, uint32_t peer, uint32_t batch_id, uint32_t epoch
    ) {
        if (ctx.inject_transport_error_on_peer == peer) { io_error = 0x55u; return false; }
        const auto* ch = find_dispatch_channel(run, CommDirection::kDispatchInput, peer);
        if (ch == nullptr) { io_error = 1u; return false; }
        if (cluster.delay_remote_delivery) {
            std::this_thread::sleep_for(std::chrono::microseconds(150));
        }
        const uint64_t rel_off = inbox_chunk_ready_rel_off(l, run.shape.rank, batch_id);
        uint64_t dst_addr = 0u;
        if (!remote_address(*ch, false, rel_off, sizeof(uint32_t), dst_addr)) { io_error = 2u; return false; }
        HostMemOps::barrier_ddr();
        HostMemOps::store32(reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(dst_addr)), epoch);
        return true;
    }

    void flush_peer_send(uint32_t) {}
    void poll_send_queues() {}
    bool all_send_queues_drained() const { return io_error == 0u; }

    void copy_routed_block_payload(
        const DispatchPrivateLayout& l, uint32_t slot, uint32_t valid,
        const uint32_t* row_src, const uint32_t* row_token, const uint32_t* row_payload_seq
    ) {
        const uint32_t H = run.shape.hidden;
        const uint32_t sf_bytes = static_cast<uint32_t>(sf1_row_bytes(H));
        auto* x1_base = region_ptr<uint8_t>(run.workspace_base, run.regions.x1, x1_byte_offset(slot, 0u, 0u, H));
        auto* sf1_base = region_ptr<uint8_t>(
            run.workspace_base, run.regions.sf1, sf1_elem_offset(slot, 0u, 0u, H) * sizeof(int16_t));
        const auto* inbox_x = region_ptr<uint8_t>(
            run.workspace_base, run.regions.d_recv_inbox, l.inbox_payload_off);
        const auto* inbox_sf = region_ptr<uint8_t>(
            run.workspace_base, run.regions.d_recv_inbox, l.inbox_sf_off);

        for (uint32_t m = 0u; m < valid; ++m) {
            const uint32_t src = row_src[m];
            if (src == run.shape.rank) {
                const auto* sx = reinterpret_cast<const uint8_t*>(
                    static_cast<uintptr_t>(run.input_x + static_cast<uint64_t>(row_token[m]) * H));
                const auto* ssf = reinterpret_cast<const uint8_t*>(
                    static_cast<uintptr_t>(run.input_x_sf + static_cast<uint64_t>(row_token[m]) * sf_bytes));
                std::memcpy(x1_base + static_cast<uint64_t>(m) * H, sx, H);
                std::memcpy(sf1_base + static_cast<uint64_t>(m) * sf_bytes, ssf, sf_bytes);
            } else {
                const uint64_t row_idx =
                    static_cast<uint64_t>(src) * l.recv_payload_rows_per_src + row_payload_seq[m];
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
            HostMemOps::store32(reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(dst_addr)), epoch);
        }
    }

    void drain_on_abort() {}
};

// -----------------------------------------------------------------------------
// Cluster builder & deterministic input generators
// -----------------------------------------------------------------------------

uint8_t pattern_x_byte(uint32_t rank, uint32_t token, uint32_t col) {
    return static_cast<uint8_t>((rank * 37u + token * 13u + col * 7u + 19u) & 0xffu);
}

int16_t pattern_sf_val(uint32_t rank, uint32_t token, uint32_t pair) {
    return static_cast<int16_t>(((rank * 17u + token * 11u + pair * 3u + 5u) & 0x7fffu));
}

// Scalar reference for the one-warp probe. The scheduler, reservations, Free,
// PlanReady, payload copy and XReady follow the same Engine as the A5 kernel.
struct ArrivalHostIO : HostIO {
    using HostIO::HostIO;
    SourceProgress progress[kFastWqeMaxLocalExperts][kArrivalRanks]{};
    ArrivalSegment segments[kArrivalRanks]{};

    bool enable_arrival_blocks() const { return true; }
    ArrivalSegment arrival_segment(uint32_t i) const { return segments[i]; }

    uint64_t seen = 0u;
    void trace_progress(const DispatchPrivateLayout& l, DispatchTrace<true>& trace, uint32_t e,
                        uint64_t observed) const {
        for (uint64_t bits = seen; bits; bits &= bits - 1u) {
            const auto src = __builtin_ctzll(bits);
            const auto& p = progress[e][src];
            const uint32_t batch = (p.base + p.arrived - 1u) / l.payload_batch_rows;
            trace.record(TraceEvent::kRecvProgress, observed, observed, e, src, batch, kTraceSideRecv);
        }
    }

    template <bool kTrace>
    ArrivalResult probe_arrivals(const DispatchPrivateLayout& l, uint32_t e, uint32_t first,
                                 uint32_t total, bool init) {
        const uint32_t R = run.shape.num_ranks;
        if constexpr (kTrace) seen = 0u;
        CHECK(R <= kArrivalRanks && e < kFastWqeMaxLocalExperts);
        uint32_t sum = 0u, pending = 0u;
        bool known = true;
        for (uint32_t r = 0u; r < R; ++r) {
            auto& p = progress[e][r];
            if (init) p = {0u, kNone, 0u, 0u};
            if (p.count == kNone) {
                const auto packed = load_local_inbox_count(l, r, e);
                bool ready = epoch_count_epoch(packed) == run.epoch;
                uint32_t base = 0u;
                if (ready && r != run.shape.rank && epoch_count_value(packed)) {
                    const uint32_t L = run.shape.local_experts();
                    const uint32_t shift = expert_send_shift(r, L);
                    const uint32_t target_pos = expert_to_send_pos(e, shift, L);
                    for (uint32_t j = 0u; j < target_pos; ++j) {
                        const uint32_t prev_el = send_pos_to_expert(j, shift, L);
                        const auto prev = load_local_inbox_count(l, r, prev_el);
                        ready &= epoch_count_epoch(prev) == run.epoch;
                        base += epoch_count_value(prev);
                    }
                }
                if (!ready) { known = false; continue; }
                p.count = epoch_count_value(packed);
                p.base = base;
                if (p.count > l.recv_slot_cap) return {kNone, 0u, 0u, p.count};
                if (run.expert_recv_stats) store_expert_recv_stat(r, e, p.count);
                if (r == run.shape.rank) p.arrived = p.count;
            }
            sum += p.count;
            if (p.arrived < p.count && p.arrived - p.used < kBlockM) {
                const uint32_t b_rows = effective_batch_rows(run);
                const uint32_t batch = (p.base + p.arrived) / b_rows;
                if (acquire_inbox_chunk_ready(l, r, batch, run.epoch)) {
                    p.arrived = std::min(p.count, (batch + 1u) * b_rows - p.base);
                    if constexpr (kTrace) seen |= 1ull << r;
                }
            }
            pending += p.arrived - p.used;
        }
        if (known) total = sum;
        const auto valid = simt::arrival_block_rows(pending, first, total);
        uint32_t n = 0u, pos = 0u;
        for (uint32_t i = 0u; i < kArrivalRanks && pos < valid; ++i) {
            const uint32_t r = i / 2u + (i % 2u) * kSimtWarpSize;
            if (r >= R) continue;
            auto& p = progress[e][r];
            const uint32_t take = simt::take_rows(pos, p.arrived - p.used, valid);
            if (!take) continue;
            segments[n++] = {r, p.used, p.base + p.used, pos};
            pos += take;
            p.used += take;
        }
        CHECK(pos == valid);
        return {total, valid, n, 0u};
    }
};

ClusterContext build_cluster(
    uint32_t R, uint32_t E, uint32_t F, const std::vector<uint32_t>& T_per_rank,
    uint32_t Tmax, uint32_t P, uint32_t H, uint32_t I, uint32_t B, uint32_t N_D,
    uint32_t epoch, uint32_t flags = 0u, bool enable_stats = true,
    uint32_t src_slot_cap = 0u, uint32_t recv_slot_cap = 0u,
    uint32_t payload_batch_rows = kDefaultPayloadBatchRows
) {
    CHECK(T_per_rank.size() == R);
    ClusterContext cl{};
    cl.ranks.resize(R);

    for (uint32_t r = 0u; r < R; ++r) {
        cl.ranks[r] = std::make_unique<RankContext>();
        auto& ctx = *cl.ranks[r];
        auto& cfg = ctx.cfg;
        ctx.src_slot_cap_override = src_slot_cap;
        ctx.recv_slot_cap_override = recv_slot_cap;
        ctx.payload_batch_rows = payload_batch_rows;

        cfg.protocol_version = kProtocolVersion;
        cfg.epoch = epoch;
        cfg.flags = flags;
        cfg.shape.num_ranks = R;
        cfg.shape.rank = r;
        cfg.shape.num_experts = E;
        cfg.shape.num_shared_experts = F;
        cfg.shape.num_tokens = T_per_rank[r];
        cfg.shape.num_max_tokens_per_rank = Tmax;
        cfg.shape.num_topk = P;
        cfg.shape.hidden = H;
        cfg.shape.intermediate_hidden = I;
        cfg.shape.num_block_slots = B;
        cfg.shape.legacy_24bit_pack = 0u;

        cfg.pool_map = make_pool_map(1u, N_D, 1u, 1u, 1u);

        PoolPrivateSizes priv = recommended_dispatch_private_sizes(
            cfg.shape, is_compact_return_id(cfg), src_slot_cap, recv_slot_cap, 0u, payload_batch_rows);
        priv.g_private_bytes = 256u;
        priv.c_private_progress_bytes = 256u;
        priv.c_send_staging_bytes = 256u;
        priv.c_return_ctrl_bytes = 256u;
        CHECK(build_region_table(cfg.shape, priv, cfg.regions));

        ctx.ws_storage.assign(static_cast<size_t>(cfg.regions.total_bytes + kRegionAlignBytes), 0u);
        const uintptr_t raw = reinterpret_cast<uintptr_t>(ctx.ws_storage.data());
        const uintptr_t aligned = (raw + kRegionAlignBytes - 1u) & ~(kRegionAlignBytes - 1u);
        cfg.workspace_base = static_cast<uint64_t>(aligned);
        cfg.workspace_bytes = cfg.regions.total_bytes;
        zero_local_signals_host(ctx.ws_ptr(), cfg.regions);
        reset_dispatch_private_host(ctx.ws_ptr(), cfg.regions);

        // External read-only inputs
        const uint32_t T = T_per_rank[r];
        if (T > 0u) {
            ctx.x_data.resize(static_cast<size_t>(Tmax) * H, 0u);
            ctx.x_sf_data.resize(static_cast<size_t>(Tmax) * (H / kMxSfDivisor), 0);
            ctx.topk_idx.assign(static_cast<size_t>(Tmax) * P, -1);
            ctx.topk_weights.assign(static_cast<size_t>(Tmax) * P, 0.0f);
            for (uint32_t t = 0u; t < T; ++t) {
                for (uint32_t c = 0u; c < H; ++c) {
                    ctx.x_data[static_cast<size_t>(t) * H + c] = pattern_x_byte(r, t, c);
                }
                for (uint32_t p = 0u; p < H / kMxSfDivisor; ++p) {
                    ctx.x_sf_data[static_cast<size_t>(t) * (H / kMxSfDivisor) + p] = pattern_sf_val(r, t, p);
                }
            }
            cfg.input_x = reinterpret_cast<uint64_t>(ctx.x_data.data());
            cfg.input_x_sf = reinterpret_cast<uint64_t>(ctx.x_sf_data.data());
            cfg.topk_idx = reinterpret_cast<uint64_t>(ctx.topk_idx.data());
            cfg.topk_weights = reinterpret_cast<uint64_t>(ctx.topk_weights.data());
        } else {
            // Deliberately keep null pointers when T == 0 (except dummy x/x_sf if F > 0 for validate_run_config)
            if (F > 0u) {
                ctx.x_data.resize(128u, 0u);
                ctx.x_sf_data.resize(64u, 0);
                cfg.input_x = reinterpret_cast<uint64_t>(ctx.x_data.data());
                cfg.input_x_sf = reinterpret_cast<uint64_t>(ctx.x_sf_data.data());
            } else {
                cfg.input_x = 0u;
                cfg.input_x_sf = 0u;
            }
            cfg.topk_idx = 0u;
            cfg.topk_weights = 0u;
        }

        // Dummy external weights for validate_run_config
        cfg.w4_l1 = 0x300000000ull;
        cfg.wsf_l1 = 0x310000000ull;
        cfg.w4_l2 = 0x320000000ull;
        cfg.wsf_l2 = 0x330000000ull;
        if (F > 0u) {
            cfg.shared_w1 = 0x340000000ull;
            cfg.shared_wsf1 = 0x350000000ull;
            cfg.shared_w2 = 0x360000000ull;
            cfg.shared_wsf2 = 0x370000000ull;
        }

        if (enable_stats) {
            const uint32_t L = cfg.shape.local_experts();
            ctx.expert_recv_stats_buf.assign(static_cast<size_t>(R) * L + 64u, 0xdeadbeefu);
            const uintptr_t s_raw = reinterpret_cast<uintptr_t>(ctx.expert_recv_stats_buf.data());
            cfg.expert_recv_stats = static_cast<uint64_t>((s_raw + kRegionAlignBytes - 1u) & ~(kRegionAlignBytes - 1u));

            ctx.cumulative_stats_buf.assign(static_cast<size_t>(L) + 64u, 0);
            const uintptr_t c_raw = reinterpret_cast<uintptr_t>(ctx.cumulative_stats_buf.data());
            cfg.cumulative_local_expert_recv_stats =
                static_cast<uint64_t>((c_raw + kRegionAlignBytes - 1u) & ~(kRegionAlignBytes - 1u));
        }
    }

    // Wire cross-rank CommChannelDesc table (kMte backend for pure-WRITE Host simulation)
    if (R > 1u) {
        for (uint32_t r = 0u; r < R; ++r) {
            auto& ctx = *cl.ranks[r];
            auto& cfg = ctx.cfg;
            ctx.channels.clear();
            for (uint32_t peer = 0u; peer < R; ++peer) {
                if (peer == r) continue;
                const auto& peer_cfg = cl.ranks[peer]->cfg;

                CommChannelDesc d_data{};
                d_data.owner_pool = static_cast<uint32_t>(PoolId::kD);
                d_data.backend = static_cast<uint32_t>(CommBackend::kMte);
                d_data.direction = static_cast<uint32_t>(CommDirection::kDispatchInput);
                d_data.peer_rank = peer;
                d_data.owner_worker_id = peer % N_D;
                d_data.remote_reg_base = peer_cfg.workspace_base;
                d_data.remote_reg_bytes = peer_cfg.workspace_bytes;
                d_data.remote_active_offset = peer_cfg.regions.d_recv_inbox.offset;
                d_data.remote_active_bytes = peer_cfg.regions.d_recv_inbox.bytes;
                d_data.explicit_payload_base = 1u;
                ctx.channels.push_back(d_data);

                CommChannelDesc d_abort{};
                d_abort.owner_pool = static_cast<uint32_t>(PoolId::kD);
                d_abort.backend = static_cast<uint32_t>(CommBackend::kMte);
                d_abort.direction = static_cast<uint32_t>(CommDirection::kAbortControl);
                d_abort.peer_rank = peer;
                d_abort.owner_worker_id = peer % N_D;
                d_abort.remote_reg_base = peer_cfg.workspace_base;
                d_abort.remote_reg_bytes = peer_cfg.workspace_bytes;
                d_abort.remote_ctrl_offset = peer_cfg.regions.peer_abort.offset;
                d_abort.remote_ctrl_bytes = peer_cfg.regions.peer_abort.bytes;
                d_abort.explicit_payload_base = 1u;
                ctx.channels.push_back(d_abort);

                CommChannelDesc c_abort{};
                c_abort.owner_pool = static_cast<uint32_t>(PoolId::kC);
                c_abort.backend = static_cast<uint32_t>(CommBackend::kMte);
                c_abort.direction = static_cast<uint32_t>(CommDirection::kAbortControl);
                c_abort.peer_rank = peer;
                c_abort.owner_worker_id = 0u;
                c_abort.remote_reg_base = peer_cfg.workspace_base;
                c_abort.remote_reg_bytes = peer_cfg.workspace_bytes;
                c_abort.remote_ctrl_offset = peer_cfg.regions.peer_abort.offset;
                c_abort.remote_ctrl_bytes = peer_cfg.regions.peer_abort.bytes;
                c_abort.explicit_payload_base = 1u;
                ctx.channels.push_back(c_abort);
            }
            cfg.comm_channels_ptr = reinterpret_cast<uint64_t>(ctx.channels.data());
            cfg.num_comm_channels = static_cast<uint32_t>(ctx.channels.size());
        }
    }

    return cl;
}

struct CapturedBlock {
    BlockDesc desc{};
    std::vector<RowDesc> rows;
    std::vector<uint8_t> x1;
    std::vector<int16_t> sf1;
    uint32_t plan_gen = 0u;
    uint32_t x_gen = 0u;
};

// Mock downstream consumer (simulates G/S/C reading PlanReady/XReady and writing Free[s])
struct MockConsumer {
    RankContext& ctx;
    std::vector<CapturedBlock> captured;
    std::atomic<bool> stop_requested{false};
    uint32_t free_delay_us = 0u;
    bool out_of_order_free = false;

    MockConsumer(RankContext& c, uint32_t delay_us, bool ooo)
        : ctx(c), free_delay_us(delay_us), out_of_order_free(ooo) {}

    void run() {
        const auto& cfg = ctx.cfg;
        const uint32_t B = cfg.shape.num_block_slots;
        const uint32_t H = cfg.shape.hidden;
        const uint32_t sf_pairs = H / kMxSfDivisor;
        std::vector<uint32_t> expected_gen(B, 1u);
        std::vector<std::pair<uint32_t, uint32_t>> pending_frees;

        for (;;) {
            if (any_abort_active<HostMemOps>(cfg)) break;

            bool any_ready = false;
            for (uint32_t s = 0u; s < B; ++s) {
                const uint32_t g = expected_gen[s];
                // Load XReady (acquire) BEFORE PlanReady to check happens-before:
                // if XReady==g is visible, PlanReady MUST already be >= g.
                const uint32_t xr = HostMemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.x_ready, s));
                const uint32_t pr = HostMemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.plan_ready, s));
                CHECK(xr <= pr);
                if (xr == g) {
                    HostMemOps::barrier_ddr();
                    CHECK(pr == g);
                    CapturedBlock cb{};
                    cb.plan_gen = pr;
                    cb.x_gen = xr;
                    cb.desc = *block_desc_ptr(cfg.workspace_base + cfg.regions.block_desc.offset, s);
                    CHECK(cb.desc.epoch == cfg.epoch);
                    CHECK(block_slot(cb.desc.b, B) == s);
                    CHECK(block_gen(cb.desc.b, B) == g);
                    CHECK(cb.desc.valid >= 1u && cb.desc.valid <= kBlockM);

                    cb.rows.resize(cb.desc.valid);
                    std::memcpy(cb.rows.data(), row_desc_ptr(cfg.workspace_base, cfg.regions, s, 0u),
                                static_cast<size_t>(cb.desc.valid) * sizeof(RowDesc));

                    if (cb.desc.kind == static_cast<uint32_t>(BlockKind::kRouted)) {
                        cb.x1.resize(static_cast<size_t>(cb.desc.valid) * H);
                        cb.sf1.resize(static_cast<size_t>(cb.desc.valid) * sf_pairs);
                        std::memcpy(cb.x1.data(),
                                    region_ptr<uint8_t>(cfg.workspace_base, cfg.regions.x1, x1_byte_offset(s, 0u, 0u, H)),
                                    cb.x1.size());
                        std::memcpy(
                            cb.sf1.data(),
                            region_ptr<int16_t>(cfg.workspace_base, cfg.regions.sf1,
                                                sf1_elem_offset(s, 0u, 0u, H) * sizeof(int16_t)),
                            cb.sf1.size() * sizeof(int16_t));
                    }
                    captured.push_back(std::move(cb));
                    expected_gen[s] = g + 1u;
                    pending_frees.emplace_back(s, g);
                    any_ready = true;
                }
            }

            if (!pending_frees.empty()) {
                if (free_delay_us > 0u) {
                    std::this_thread::sleep_for(std::chrono::microseconds(free_delay_us));
                }
                if (out_of_order_free && pending_frees.size() > 1u) {
                    std::reverse(pending_frees.begin(), pending_frees.end());
                }
                for (const auto& [s, g] : pending_frees) {
                    HostMemOps::barrier_ddr();
                    HostMemOps::store32(signal_ptr(cfg.workspace_base, cfg.regions.block_free, s), g);
                }
                pending_frees.clear();
            }

            const uint32_t d_end = HostMemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.d_end, 0u));
            if (d_end == cfg.epoch) {
                HostMemOps::barrier_ddr();
                const uint32_t nb = HostMemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.nblocks, 0u));
                if (captured.size() == nb) break;
            } else if (stop_requested.load(std::memory_order_acquire)) {
                // Workers exited without DEnd (abort/error test)
                break;
            }
            if (!any_ready) std::this_thread::yield();
        }
    }
};

// Launch all ranks' D-pool threads + mock consumers and join cleanly
template <typename IO = HostIO>
std::vector<std::unique_ptr<MockConsumer>> run_cluster_dispatch(
    ClusterContext& cl, uint32_t free_delay_us = 0u, bool out_of_order_free = false,
    bool run_consumers = true
) {
    const uint32_t R = static_cast<uint32_t>(cl.ranks.size());
    std::vector<std::unique_ptr<MockConsumer>> consumers;
    std::vector<std::thread> consumer_threads;
    if (run_consumers) {
        consumers.reserve(R);
        for (uint32_t r = 0u; r < R; ++r) {
            auto mc = std::make_unique<MockConsumer>(*cl.ranks[r], free_delay_us, out_of_order_free);
            auto* ptr = mc.get();
            consumers.push_back(std::move(mc));
            consumer_threads.emplace_back([ptr]() { ptr->run(); });
        }
    }

    std::vector<std::thread> worker_threads;
    for (uint32_t r = 0u; r < R; ++r) {
        auto& ctx = *cl.ranks[r];
        const uint32_t N_D = ctx.cfg.pool_map.pool_size[static_cast<uint32_t>(PoolId::kD)];
        for (uint32_t lid = 0u; lid < N_D; ++lid) {
            worker_threads.emplace_back([&cl, &ctx, lid, N_D]() {
                IO io(cl, ctx, lid, N_D);
                Engine<IO> eng(ctx.cfg, lid, N_D, io);
                eng.run();
            });
        }
    }

    for (auto& th : worker_threads) th.join();
    for (auto& mc : consumers) mc->stop_requested.store(true, std::memory_order_release);
    for (auto& th : consumer_threads) th.join();
    return consumers;
}

// Reference verifier for an entire cluster run (all ranks, routed + shared, stats, bit-exact payloads)
void verify_cluster_outputs(
    const ClusterContext& cl,
    const std::vector<std::unique_ptr<MockConsumer>>& consumers,
    const std::vector<std::vector<int32_t>>& prev_cumulative
) {
    const uint32_t R = static_cast<uint32_t>(cl.ranks.size());

    // 1. Verify RouteReady, Expect, ReturnMap on every source rank and collect expected routed rows per target rank
    using RouteTuple = std::tuple<uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>;  // (src, token, topk_pos, rid, alpha_bits)
    std::vector<std::vector<std::vector<RouteTuple>>> expected_routed(R);
    std::vector<std::vector<std::vector<uint32_t>>> expected_src_counts(R);

    for (uint32_t r = 0u; r < R; ++r) {
        const auto& cfg = cl.ranks[r]->cfg;
        const uint32_t L = cfg.shape.local_experts();
        expected_routed[r].resize(L);
        expected_src_counts[r].assign(R, std::vector<uint32_t>(L, 0u));
    }

    for (uint32_t src = 0u; src < R; ++src) {
        const auto& ctx = *cl.ranks[src];
        const auto& cfg = ctx.cfg;
        const uint32_t T = cfg.shape.num_tokens;
        const uint32_t Tmax = cfg.shape.num_max_tokens_per_rank;
        const uint32_t P = cfg.shape.num_topk;
        const uint32_t L = cfg.shape.local_experts();
        const bool compact = is_compact_return_id(cfg);

        CHECK(ctx.forbidden_weight_reads.load() == 0u);
        CHECK(HostMemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.route_ready, 0u)) == cfg.epoch);
        CHECK(HostMemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.d_end, 0u)) == cfg.epoch);
        CHECK(!any_abort_active<HostMemOps>(cfg));

        const auto* expect_ptr = region_ptr<uint32_t>(cfg.workspace_base, cfg.regions.expect_mask);
        const auto* rmap_ptr = region_ptr<uint32_t>(cfg.workspace_base, cfg.regions.return_map);
        std::set<uint32_t> used_rids;

        for (uint32_t t = 0u; t < T; ++t) {
            uint32_t exp_mask = 0u;
            for (uint32_t p = 0u; p < P; ++p) {
                const uint64_t flat = static_cast<uint64_t>(t) * P + p;
                const int64_t e = ctx.topk_idx[flat];
                const uint32_t rid = rmap_ptr[flat];
                if (e == -1) {
                    CHECK(rid == kNone);
                } else {
                    exp_mask |= (uint32_t{1} << p);
                    CHECK(rid < P * Tmax);
                    if (!compact) {
                        CHECK(rid == p * Tmax + t);
                    }
                    CHECK(used_rids.insert(rid).second);  // Strictly unique per (epoch, src)
                    const uint32_t dst_rank = static_cast<uint32_t>(e) / L;
                    const uint32_t e_local = static_cast<uint32_t>(e) % L;
                    uint32_t alpha_bits = 0u;
                    std::memcpy(&alpha_bits, &ctx.topk_weights[flat], sizeof(uint32_t));
                    expected_routed[dst_rank][e_local].emplace_back(src, t, p, rid, alpha_bits);
                    ++expected_src_counts[dst_rank][src][e_local];
                }
            }
            CHECK(expect_ptr[t] == exp_mask);
        }
    }

    // 2. Verify every target rank's ExpertBlockCount, nblocks, stats, captured blocks, rows, and X1/SF1 bytes
    for (uint32_t r = 0u; r < R; ++r) {
        const auto& ctx = *cl.ranks[r];
        const auto& cfg = ctx.cfg;
        const uint32_t L = cfg.shape.local_experts();
        const uint32_t H = cfg.shape.hidden;
        const uint32_t sf_pairs = H / kMxSfDivisor;
        const uint32_t expected_shared_blocks = 0u;  // ShareGMM1 prep is no longer performed by Dispatch.

        uint32_t expected_total_routed_blocks = 0u;
        for (uint32_t e_local = 0u; e_local < L; ++e_local) {
            const uint32_t exp_rows = static_cast<uint32_t>(expected_routed[r][e_local].size());
            const uint32_t exp_blks = ceil_div_u32(exp_rows, kBlockM);
            expected_total_routed_blocks += exp_blks;

            const auto* slot = expert_count_slot_ptr(cfg.workspace_base, cfg.regions, e_local);
            CHECK(slot->ready_epoch == cfg.epoch);
            CHECK(slot->count == exp_blks);

            if (cfg.expert_recv_stats != 0u) {
                const auto* stats = reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(cfg.expert_recv_stats));
                for (uint32_t src = 0u; src < R; ++src) {
                    CHECK(stats[static_cast<size_t>(src) * L + e_local] == expected_src_counts[r][src][e_local]);
                }
            }
            if (cfg.cumulative_local_expert_recv_stats != 0u) {
                const auto* cum = reinterpret_cast<const int32_t*>(
                    static_cast<uintptr_t>(cfg.cumulative_local_expert_recv_stats));
                CHECK(cum[e_local] == prev_cumulative[r][e_local] + static_cast<int32_t>(exp_rows));
            }
        }

        const uint32_t nb = HostMemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.nblocks, 0u));
        CHECK(nb == expected_total_routed_blocks + expected_shared_blocks);
        CHECK(consumers[r]->captured.size() == nb);

        // Verify unique contiguous b in [0, nb)
        std::set<uint32_t> seen_b;
        std::vector<std::vector<bool>> expert_row_cov(L);
        for (uint32_t e_local = 0u; e_local < L; ++e_local) {
            expert_row_cov[e_local].assign(expected_routed[r][e_local].size(), false);
        }
        std::vector<std::set<RouteTuple>> observed_routed(L);
        std::vector<bool> shared_token_cov(cfg.shape.num_tokens, false);
        uint32_t obs_shared_blocks = 0u;

        for (const auto& cb : consumers[r]->captured) {
            CHECK(seen_b.insert(cb.desc.b).second);
            CHECK(cb.desc.b < nb);

            if (cb.desc.kind == static_cast<uint32_t>(BlockKind::kShared)) {
                ++obs_shared_blocks;
                CHECK(cb.desc.expert == kNone);
                for (uint32_t m = 0u; m < cb.desc.valid; ++m) {
                    const uint32_t tok = cb.desc.first + m;
                    CHECK(tok < cfg.shape.num_tokens);
                    CHECK(!shared_token_cov[tok]);
                    shared_token_cov[tok] = true;
                    const auto& row = cb.rows[m];
                    CHECK(row.src_rank == r);
                    CHECK(row.token == tok);
                    CHECK(row.topk_pos == kNone);
                    CHECK(row.return_id == kNone);
                    CHECK(row.alpha == 1.0f);
                }
            } else {
                CHECK(cb.desc.kind == static_cast<uint32_t>(BlockKind::kRouted));
                const uint32_t e_local = cb.desc.expert;
                CHECK(e_local < L);
                for (uint32_t m = 0u; m < cb.desc.valid; ++m) {
                    const uint32_t pos = cb.desc.first + m;
                    CHECK(pos < expert_row_cov[e_local].size());
                    CHECK(!expert_row_cov[e_local][pos]);
                    expert_row_cov[e_local][pos] = true;

                    const auto& row = cb.rows[m];
                    uint32_t alpha_bits = 0u;
                    std::memcpy(&alpha_bits, &row.alpha, sizeof(uint32_t));
                    CHECK(observed_routed[e_local]
                              .emplace(row.src_rank, row.token, row.topk_pos, row.return_id, alpha_bits)
                              .second);

                    // Bit-exact X1 and SF1 payload check against source rank
                    const auto& src_ctx = *cl.ranks[row.src_rank];
                    CHECK(std::memcmp(&cb.x1[static_cast<size_t>(m) * H],
                                      &src_ctx.x_data[static_cast<size_t>(row.token) * H], H) == 0);
                    CHECK(std::memcmp(&cb.sf1[static_cast<size_t>(m) * sf_pairs],
                                      &src_ctx.x_sf_data[static_cast<size_t>(row.token) * sf_pairs],
                                      static_cast<size_t>(sf_pairs) * sizeof(int16_t)) == 0);
                }
            }
        }

        CHECK(obs_shared_blocks == expected_shared_blocks);
        if (expected_shared_blocks > 0u) {
            for (bool covered : shared_token_cov) CHECK(covered);
        }
        for (uint32_t e_local = 0u; e_local < L; ++e_local) {
            for (bool covered : expert_row_cov[e_local]) CHECK(covered);
            std::set<RouteTuple> exp_set(expected_routed[r][e_local].begin(), expected_routed[r][e_local].end());
            CHECK(observed_routed[e_local] == exp_set);
        }
    }
}

// -----------------------------------------------------------------------------
// Test 1: README §7.3 common acceptance example (R=1, E=1, T=1, P=1, F=0, B=1, epoch=7)
// -----------------------------------------------------------------------------

void test_common_acceptance_example() {
    auto cl = build_cluster(1u, 1u, 0u, {1u}, 1u, 1u, 5120u, 2304u, 1u, 4u, 7u);
    auto& ctx = *cl.ranks[0];
    std::fill(ctx.x_data.begin(), ctx.x_data.end(), 0u);
    std::fill(ctx.x_sf_data.begin(), ctx.x_sf_data.end(), static_cast<int16_t>(0x7f7f));
    ctx.topk_idx[0] = 0;
    ctx.topk_weights[0] = 0.5f;

    validate_dispatch_config(ctx.cfg, false);
    auto consumers = run_cluster_dispatch(cl);

    const auto& cfg = ctx.cfg;
    CHECK(*region_ptr<uint32_t>(cfg.workspace_base, cfg.regions.expect_mask, 0u) == 1u);
    CHECK(*region_ptr<uint32_t>(cfg.workspace_base, cfg.regions.return_map, 0u) == 0u);
    const auto* ec = expert_count_slot_ptr(cfg.workspace_base, cfg.regions, 0u);
    CHECK(ec->count == 1u && ec->ready_epoch == 7u);
    CHECK(HostMemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.plan_ready, 0u)) == 1u);
    CHECK(HostMemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.x_ready, 0u)) == 1u);
    CHECK(HostMemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.nblocks, 0u)) == 1u);
    CHECK(HostMemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.route_ready, 0u)) == 7u);
    CHECK(HostMemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.d_end, 0u)) == 7u);

    CHECK(consumers[0]->captured.size() == 1u);
    const auto& cb = consumers[0]->captured[0];
    CHECK(cb.desc.epoch == 7u && cb.desc.b == 0u && cb.desc.kind == 0u &&
          cb.desc.expert == 0u && cb.desc.first == 0u && cb.desc.valid == 1u);
    CHECK(cb.rows[0].src_rank == 0u && cb.rows[0].token == 0u &&
          cb.rows[0].topk_pos == 0u && cb.rows[0].return_id == 0u && cb.rows[0].alpha == 0.5f);

    verify_cluster_outputs(cl, consumers, {{0}});
    std::printf("[PASS] test_common_acceptance_example\n");
}

// -----------------------------------------------------------------------------
// Test 2: TopK = [13, -1, 13], skip -1 without reading topk_weights
// -----------------------------------------------------------------------------

void test_duplicate_expert_and_skip_neg1() {
    auto cl = build_cluster(1u, 16u, 0u, {1u}, 4u, 3u, 1024u, 512u, 4u, 4u, 11u);
    auto& ctx = *cl.ranks[0];
    ctx.topk_idx[0] = 13;
    ctx.topk_idx[1] = -1;
    ctx.topk_idx[2] = 13;
    ctx.topk_weights[0] = 0.25f;
    ctx.topk_weights[1] = 12345.0f;  // Poison weight at skipped position 1
    ctx.topk_weights[2] = 0.75f;
    ctx.weight_read_forbidden_mask.assign(3u, 0u);
    ctx.weight_read_forbidden_mask[1] = 1u;

    validate_dispatch_config(ctx.cfg, false);
    auto consumers = run_cluster_dispatch(cl);

    const auto& cfg = ctx.cfg;
    CHECK(ctx.forbidden_weight_reads.load() == 0u);  // Position 1 weight was NEVER read!
    CHECK(*region_ptr<uint32_t>(cfg.workspace_base, cfg.regions.expect_mask, 0u) == 0b101u);
    const auto* rmap = region_ptr<uint32_t>(cfg.workspace_base, cfg.regions.return_map);
    CHECK(rmap[0] != rmap[2]);
    CHECK(rmap[1] == kNone);
    CHECK(consumers[0]->captured.size() == 1u);
    CHECK(consumers[0]->captured[0].desc.expert == 13u);
    CHECK(consumers[0]->captured[0].desc.valid == 2u);
    verify_cluster_outputs(cl, consumers, {std::vector<int32_t>(16u, 0)});
    std::printf("[PASS] test_duplicate_expert_and_skip_neg1\n");
}

// -----------------------------------------------------------------------------
// Test 3: Non-default compact return_id & P = 32 all-valid (bit 31 legal)
// -----------------------------------------------------------------------------

void test_compact_return_id_and_p32() {
    // 3a. P = 32 all-valid + compact return_id on R = 1
    {
        auto cl = build_cluster(1u, 4u, 0u, {3u}, 8u, 32u, 1024u, 512u, 4u, 4u, 5u, kFlagCompactReturnId);
        auto& ctx = *cl.ranks[0];
        for (uint32_t t = 0u; t < 3u; ++t) {
            for (uint32_t p = 0u; p < 32u; ++p) {
                ctx.topk_idx[t * 32u + p] = static_cast<int64_t>((t + p) % 4u);
                ctx.topk_weights[t * 32u + p] = 0.01f * static_cast<float>(p + 1u);
            }
        }
        validate_dispatch_config(ctx.cfg, false);
        auto consumers = run_cluster_dispatch(cl);
        const auto* expect_ptr = region_ptr<uint32_t>(ctx.cfg.workspace_base, ctx.cfg.regions.expect_mask);
        for (uint32_t t = 0u; t < 3u; ++t) CHECK(expect_ptr[t] == 0xffffffffu);
        verify_cluster_outputs(cl, consumers, {std::vector<int32_t>(4u, 0)});
    }
    // 3b. Multi-rank R = 4 with compact return_id and sparse -1 entries
    {
        auto cl = build_cluster(4u, 8u, 0u, {5u, 7u, 0u, 4u}, 8u, 6u, 1024u, 512u, 4u, 4u, 9u, kFlagCompactReturnId);
        for (uint32_t r = 0u; r < 4u; ++r) {
            auto& ctx = *cl.ranks[r];
            for (uint32_t t = 0u; t < ctx.cfg.shape.num_tokens; ++t) {
                for (uint32_t p = 0u; p < 6u; ++p) {
                    if ((t + p + r) % 2u == 0u) {
                        ctx.topk_idx[t * 6u + p] = -1;
                    } else {
                        ctx.topk_idx[t * 6u + p] = static_cast<int64_t>((r * 3u + t + p) % 8u);
                        ctx.topk_weights[t * 6u + p] = static_cast<float>(p) * 0.1f;
                    }
                }
            }
            validate_dispatch_config(ctx.cfg, true);
        }
        auto consumers = run_cluster_dispatch(cl);
        verify_cluster_outputs(cl, consumers, std::vector<std::vector<int32_t>>(4u, std::vector<int32_t>(2u, 0)));
    }
    std::printf("[PASS] test_compact_return_id_and_p32\n");
}

// -----------------------------------------------------------------------------
// Test 4: 129 rows -> 128 + 1 blocks; B = 1 hold Free[0] prevents overwrite
// -----------------------------------------------------------------------------

void test_129_rows_tail_and_b1_hold_free() {
    auto cl = build_cluster(1u, 2u, 0u, {129u}, 129u, 1u, 1024u, 512u, 1u, 4u, 3u);
    auto& ctx = *cl.ranks[0];
    for (uint32_t t = 0u; t < 129u; ++t) {
        ctx.topk_idx[t] = 0;  // All 129 rows go to expert 0; expert 1 is empty
        ctx.topk_weights[t] = static_cast<float>(t) * 0.25f;
    }
    validate_dispatch_config(ctx.cfg, false);

    // Launch D workers without automatic consumer so we can explicitly hold Free[0]
    std::vector<std::thread> workers;
    for (uint32_t lid = 0u; lid < 4u; ++lid) {
        workers.emplace_back([&cl, &ctx, lid]() {
            HostIO io(cl, ctx, lid, 4u);
            Engine<HostIO> eng(ctx.cfg, lid, 4u, io);
            eng.run();
        });
    }

    const auto& cfg = ctx.cfg;
    // Wait for first block XReady[0] == 1
    while (HostMemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.x_ready, 0u)) != 1u) {
        std::this_thread::yield();
    }
    HostMemOps::barrier_ddr();
    CHECK(HostMemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.plan_ready, 0u)) == 1u);

    // Snapshot slot 0 and hold Free[0] == 0 for 20 ms to verify zero overwrite.
    // With N_D=4 concurrent workers, either block (first=0,valid=128) or (first=128,valid=1) may claim b=0.
    const BlockDesc first_blk = *block_desc_ptr(cfg.workspace_base + cfg.regions.block_desc.offset, 0u);
    CHECK(first_blk.expert == 0u && first_blk.b == 0u);
    const bool first_is_full = (first_blk.first == 0u && first_blk.valid == 128u);
    const bool first_is_tail = (first_blk.first == 128u && first_blk.valid == 1u);
    CHECK(first_is_full || first_is_tail);

    std::vector<RowDesc> first_rows(first_blk.valid);
    std::memcpy(first_rows.data(), row_desc_ptr(cfg.workspace_base, cfg.regions, 0u, 0u),
                first_blk.valid * sizeof(RowDesc));
    std::vector<uint8_t> first_x1(static_cast<size_t>(first_blk.valid) * 1024u);
    std::memcpy(first_x1.data(), region_ptr<uint8_t>(cfg.workspace_base, cfg.regions.x1), first_x1.size());
    std::vector<int16_t> first_sf1(static_cast<size_t>(first_blk.valid) * (1024u / 64u));
    std::memcpy(first_sf1.data(), region_ptr<int16_t>(cfg.workspace_base, cfg.regions.sf1),
                first_sf1.size() * sizeof(int16_t));

    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    CHECK(HostMemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.plan_ready, 0u)) == 1u);
    CHECK(HostMemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.x_ready, 0u)) == 1u);
    CHECK(HostMemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.d_end, 0u)) == 0u);
    CHECK(std::memcmp(&first_blk, block_desc_ptr(cfg.workspace_base + cfg.regions.block_desc.offset, 0u),
                      sizeof(BlockDesc)) == 0);
    CHECK(std::memcmp(first_rows.data(), row_desc_ptr(cfg.workspace_base, cfg.regions, 0u, 0u),
                      first_blk.valid * sizeof(RowDesc)) == 0);
    CHECK(std::memcmp(first_x1.data(), region_ptr<uint8_t>(cfg.workspace_base, cfg.regions.x1),
                      first_x1.size()) == 0);
    CHECK(std::memcmp(first_sf1.data(), region_ptr<int16_t>(cfg.workspace_base, cfg.regions.sf1),
                      first_sf1.size() * sizeof(int16_t)) == 0);

    // Release Free[0] = 1 -> complementary block must now emit at gen=2
    HostMemOps::store32(signal_ptr(cfg.workspace_base, cfg.regions.block_free, 0u), 1u);
    for (auto& th : workers) th.join();

    CHECK(HostMemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.plan_ready, 0u)) == 2u);
    CHECK(HostMemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.x_ready, 0u)) == 2u);
    CHECK(HostMemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.d_end, 0u)) == 3u);
    CHECK(HostMemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.nblocks, 0u)) == 2u);
    const BlockDesc second_blk = *block_desc_ptr(cfg.workspace_base + cfg.regions.block_desc.offset, 0u);
    CHECK(second_blk.expert == 0u && second_blk.b == 1u);
    if (first_is_full) {
        CHECK(second_blk.first == 128u && second_blk.valid == 1u);
    } else {
        CHECK(second_blk.first == 0u && second_blk.valid == 128u);
    }
    CHECK(expert_count_slot_ptr(cfg.workspace_base, cfg.regions, 0u)->count == 2u);
    CHECK(expert_count_slot_ptr(cfg.workspace_base, cfg.regions, 1u)->count == 0u);
    CHECK(expert_count_slot_ptr(cfg.workspace_base, cfg.regions, 1u)->ready_epoch == 3u);

    // Also verify flat large B = 8 (no wrap)
    auto cl_flat = build_cluster(1u, 2u, 0u, {129u}, 129u, 1u, 1024u, 512u, 8u, 4u, 4u);
    for (uint32_t t = 0u; t < 129u; ++t) {
        cl_flat.ranks[0]->topk_idx[t] = 0;
        cl_flat.ranks[0]->topk_weights[t] = 1.0f;
    }
    auto cons_flat = run_cluster_dispatch(cl_flat);
    verify_cluster_outputs(cl_flat, cons_flat, {{0, 0}});
    for (const auto& cb : cons_flat[0]->captured) CHECK(cb.x_gen == 1u);
    std::printf("[PASS] test_129_rows_tail_and_b1_hold_free\n");
}

// -----------------------------------------------------------------------------
// Test 5: ShareGMM1 is stripped from Dispatch (F=1 and F=2 emit 0 shared blocks; X1/SF1 untouched)
// -----------------------------------------------------------------------------

void test_shared_zero_copy_f1_and_f2() {
    for (uint32_t F : {1u, 2u}) {
        auto cl = build_cluster(1u, 2u, F, {130u}, 130u, 2u, 1024u, 512u, 4u, 4u, 10u + F);
        auto& ctx = *cl.ranks[0];
        // All routed entries -1: Dispatch emits 0 blocks even when F > 0
        std::fill(ctx.topk_idx.begin(), ctx.topk_idx.end(), -1);

        auto* x1 = region_ptr<uint8_t>(ctx.cfg.workspace_base, ctx.cfg.regions.x1);
        auto* sf1 = region_ptr<uint8_t>(ctx.cfg.workspace_base, ctx.cfg.regions.sf1);
        std::memset(x1, 0xA5, static_cast<size_t>(ctx.cfg.regions.x1.bytes));
        std::memset(sf1, 0xA5, static_cast<size_t>(ctx.cfg.regions.sf1.bytes));

        validate_dispatch_config(ctx.cfg, false);
        auto consumers = run_cluster_dispatch(cl);
        verify_cluster_outputs(cl, consumers, {{0, 0}});

        CHECK(consumers[0]->captured.empty());
        for (uint64_t i = 0u; i < ctx.cfg.regions.x1.bytes; ++i) CHECK(x1[i] == 0xA5u);
        for (uint64_t i = 0u; i < ctx.cfg.regions.sf1.bytes; ++i) CHECK(sf1[i] == 0xA5u);
    }
    std::printf("[PASS] test_shared_zero_copy_f1_and_f2 (no shared blocks emitted)\n");
}

// -----------------------------------------------------------------------------
// Test 6: T[r] = 0 with remote large token IDs + completely empty cluster
// -----------------------------------------------------------------------------

void test_zero_tokens_remote_and_all_empty() {
    // 6a: Rank 0 has T[0]=0 (F=1); Rank 1 has T[1]=20 and routes token 19 (> T[0]) to Rank 0
    {
        auto cl = build_cluster(2u, 4u, 1u, {0u, 20u}, 32u, 2u, 1024u, 512u, 4u, 4u, 15u);
        auto& r1 = *cl.ranks[1];
        for (uint32_t t = 0u; t < 20u; ++t) {
            r1.topk_idx[t * 2u + 0u] = 0;  // Rank 0, local expert 0
            r1.topk_idx[t * 2u + 1u] = 1;  // Rank 0, local expert 1
            r1.topk_weights[t * 2u + 0u] = 0.5f;
            r1.topk_weights[t * 2u + 1u] = 0.0f;  // Explicit alpha=0.0f
        }
        for (uint32_t r = 0u; r < 2u; ++r) validate_dispatch_config(cl.ranks[r]->cfg, true);
        auto consumers = run_cluster_dispatch(cl);
        verify_cluster_outputs(cl, consumers, {{0, 0}, {0, 0}});
        // Rank 0 received 2 routed blocks (20 rows each) and 0 shared blocks
        CHECK(consumers[0]->captured.size() == 2u);
        // Rank 1 received 0 routed blocks and 0 shared blocks (ShareGMM1 removed from Dispatch)
        CHECK(consumers[1]->captured.empty());
    }

    // 6b: All empty (T={0,0}, F=0) -> RouteReady, ExpertBlockCount=0, nblocks=0, DEnd
    {
        auto cl = build_cluster(2u, 4u, 0u, {0u, 0u}, 16u, 2u, 1024u, 512u, 2u, 2u, 16u);
        for (uint32_t r = 0u; r < 2u; ++r) validate_dispatch_config(cl.ranks[r]->cfg, true);
        auto consumers = run_cluster_dispatch(cl);
        verify_cluster_outputs(cl, consumers, {{0, 0}, {0, 0}});
        CHECK(consumers[0]->captured.empty());
        CHECK(consumers[1]->captured.empty());
    }
    std::printf("[PASS] test_zero_tokens_remote_and_all_empty\n");
}

// -----------------------------------------------------------------------------
// Test 7: Multi-rank stress with N_D in {1, 4}, B in {1, 2, 8}, delayed/OOO Free
// -----------------------------------------------------------------------------

void test_multirank_concurrency_and_deadlock_freedom() {
    const std::vector<std::pair<uint32_t, uint32_t>> configs = {
        {1u, 1u},  // Hardest deadlock case: single worker, single slot!
        {4u, 1u},  // Multi-worker, single slot!
        {1u, 2u},
        {8u, 4u},
    };
    for (const auto& [nd, B] : configs) {
        auto cl = build_cluster(4u, 16u, 1u, {0u, 17u, 130u, 5u}, 136u, 6u, 1024u, 512u, B, nd, 20u + nd + B,
                                0u, true, 0u, 0u, 8u);
        cl.delay_remote_delivery = (nd == 1u && B == 1u);
        for (uint32_t r = 0u; r < 4u; ++r) {
            auto& ctx = *cl.ranks[r];
            for (uint32_t t = 0u; t < ctx.cfg.shape.num_tokens; ++t) {
                for (uint32_t p = 0u; p < 6u; ++p) {
                    if ((t + p) % 5u == 0u) {
                        ctx.topk_idx[t * 6u + p] = -1;
                    } else {
                        // Intentionally leave expert 3 & 11 empty, skew traffic onto experts 0, 4, 8, 12
                        const uint32_t target_e = ((r * 5u + t * 3u + p) % 4u) * 4u + ((t + p) % 3u);
                        ctx.topk_idx[t * 6u + p] = static_cast<int64_t>(target_e);
                        ctx.topk_weights[t * 6u + p] = ((t + p) % 7u == 0u) ? 0.0f : (0.125f * static_cast<float>(p + 1u));
                    }
                }
            }
            validate_dispatch_config(ctx.cfg, true, 0u, 0u, 0u, 8u);
        }
        auto consumers = run_cluster_dispatch(cl, /*free_delay_us=*/50u, /*out_of_order_free=*/true);
        verify_cluster_outputs(cl, consumers, std::vector<std::vector<int32_t>>(4u, std::vector<int32_t>(4u, 0)));
    }
    std::printf("[PASS] test_multirank_concurrency_and_deadlock_freedom\n");
}

// -----------------------------------------------------------------------------
// Test 8: Multi-round reuse without zeroing d_send_staging / d_recv_inbox + tail untouched
// -----------------------------------------------------------------------------

void test_multi_round_reuse_and_cumulative_stats() {
    auto cl = build_cluster(2u, 4u, 1u, {10u, 8u}, 16u, 4u, 1024u, 512u, 2u, 4u, 7u);
    std::vector<std::vector<int32_t>> expected_cum = {{100, 200}, {300, 400}};
    for (uint32_t r = 0u; r < 2u; ++r) {
        auto* cum = reinterpret_cast<int32_t*>(static_cast<uintptr_t>(cl.ranks[r]->cfg.cumulative_local_expert_recv_stats));
        cum[0] = expected_cum[r][0];
        cum[1] = expected_cum[r][1];
    }

    const uint32_t epochs[3] = {7u, 12u, 19u};
    const uint32_t T_seq[3][2] = {{10u, 8u}, {4u, 6u}, {0u, 3u}};

    for (int round = 0; round < 3; ++round) {
        for (uint32_t r = 0u; r < 2u; ++r) {
            auto& ctx = *cl.ranks[r];
            auto& cfg = ctx.cfg;
            cfg.epoch = epochs[round];
            cfg.shape.num_tokens = T_seq[round][r];

            // ONLY zero local signals (MM-006): DO NOT zero d_send_staging or d_recv_inbox!
            zero_local_signals_host(ctx.ws_ptr(), cfg.regions);

            // Sentinel values in [T[r], Tmax) tail of Expect and ReturnMap must remain untouched (MM-011)
            auto* exp_ptr = region_ptr<uint32_t>(cfg.workspace_base, cfg.regions.expect_mask);
            auto* rmap_ptr = region_ptr<uint32_t>(cfg.workspace_base, cfg.regions.return_map);
            for (uint32_t t = cfg.shape.num_tokens; t < cfg.shape.num_max_tokens_per_rank; ++t) {
                exp_ptr[t] = 0x55AA55AAu;
                for (uint32_t p = 0u; p < cfg.shape.num_topk; ++p) {
                    rmap_ptr[t * cfg.shape.num_topk + p] = 0xCAFEBABEu;
                }
            }

            std::fill(ctx.topk_idx.begin(), ctx.topk_idx.end(), -1);
            for (uint32_t t = 0u; t < cfg.shape.num_tokens; ++t) {
                for (uint32_t p = 0u; p < cfg.shape.num_topk; ++p) {
                    ctx.topk_idx[t * 4u + p] = static_cast<int64_t>((round + r + t + p) % 4u);
                    ctx.topk_weights[t * 4u + p] = 0.5f;
                }
            }
        }

        auto consumers = run_cluster_dispatch(cl);
        verify_cluster_outputs(cl, consumers, expected_cum);

        // Verify tail untouched and update cumulative expectation for next round
        for (uint32_t r = 0u; r < 2u; ++r) {
            const auto& cfg = cl.ranks[r]->cfg;
            const auto* exp_ptr = region_ptr<uint32_t>(cfg.workspace_base, cfg.regions.expect_mask);
            const auto* rmap_ptr = region_ptr<uint32_t>(cfg.workspace_base, cfg.regions.return_map);
            for (uint32_t t = cfg.shape.num_tokens; t < cfg.shape.num_max_tokens_per_rank; ++t) {
                CHECK(exp_ptr[t] == 0x55AA55AAu);
                for (uint32_t p = 0u; p < cfg.shape.num_topk; ++p) {
                    CHECK(rmap_ptr[t * cfg.shape.num_topk + p] == 0xCAFEBABEu);
                }
            }
            const auto* cum = reinterpret_cast<const int32_t*>(
                static_cast<uintptr_t>(cfg.cumulative_local_expert_recv_stats));
            expected_cum[r][0] = cum[0];
            expected_cum[r][1] = cum[1];
        }
    }
    std::printf("[PASS] test_multi_round_reuse_and_cumulative_stats\n");
}

// -----------------------------------------------------------------------------
// Test 9: Error handling (64-bit invalid topk_idx, capacity, PeerAbort, validate_dispatch_config)
// -----------------------------------------------------------------------------

void test_errors_aborts_and_config_validation() {
    // 9a: 64-bit invalid topk_idx including non-zero high 32 bits (0x1_00000000 and 0x1_FFFFFFFF)
    const int64_t bad_indices[4] = {
        static_cast<int64_t>(0x100000000ull),
        static_cast<int64_t>(0x1ffffffffull),
        -2,
        4,  // == E
    };
    for (int64_t bad : bad_indices) {
        auto cl = build_cluster(1u, 4u, 0u, {2u}, 4u, 2u, 1024u, 512u, 2u, 4u, 31u);
        auto& ctx = *cl.ranks[0];
        ctx.topk_idx[0] = 0;
        ctx.topk_idx[1] = bad;
        ctx.topk_idx[2] = 1;
        ctx.topk_idx[3] = 2;
        run_cluster_dispatch(cl);

        const auto& cfg = ctx.cfg;
        CHECK(HostMemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.abort_slots, 0u)) == 31u);
        CHECK(HostMemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.local_stop, 0u)) == 31u);
        CHECK(HostMemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.d_end, 0u)) == 0u);
        CHECK(HostMemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.route_ready, 0u)) == 0u);
        const auto* err = error_slot_ptr(cfg.workspace_base, cfg.regions, PoolId::kD);
        CHECK(err->record.epoch == 31u);
        CHECK(err->record.code == static_cast<uint32_t>(ErrorCode::kInvalidParamOrRoute));
        CHECK(err->record.origin_pool == static_cast<uint32_t>(PoolId::kD));
    }

    // 9b: Capacity overflow on src_slot_cap
    {
        auto cl = build_cluster(1u, 2u, 0u, {5u}, 5u, 1u, 1024u, 512u, 2u, 2u, 32u, 0u, false, /*src_cap=*/2u, 5u);
        auto& ctx = *cl.ranks[0];
        for (uint32_t t = 0u; t < 5u; ++t) ctx.topk_idx[t] = 0;  // 5 > src_slot_cap (2)
        run_cluster_dispatch(cl);
        const auto& cfg = ctx.cfg;
        CHECK(HostMemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.abort_slots, 0u)) == 32u);
        CHECK(HostMemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.d_end, 0u)) == 0u);
        CHECK(error_slot_ptr(cfg.workspace_base, cfg.regions, PoolId::kD)->record.code ==
              static_cast<uint32_t>(ErrorCode::kInsufficientCapacity));
    }

    // 9c: Multi-rank PeerAbort Scheme A (rank 2 hits invalid route -> broadcasts PeerAbort[2] -> all 4 exit!)
    {
        auto cl = build_cluster(4u, 8u, 0u, {4u, 4u, 4u, 4u}, 8u, 2u, 1024u, 512u, 1u, 2u, 33u);
        for (uint32_t r = 0u; r < 4u; ++r) {
            for (uint32_t i = 0u; i < 8u; ++i) cl.ranks[r]->topk_idx[i] = static_cast<int64_t>(i % 8u);
        }
        cl.ranks[2]->topk_idx[3] = static_cast<int64_t>(0x200000001ull);  // Invalid 64-bit expert on rank 2
        run_cluster_dispatch(cl);

        for (uint32_t r = 0u; r < 4u; ++r) {
            const auto& cfg = cl.ranks[r]->cfg;
            CHECK(HostMemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.d_end, 0u)) == 0u);
            if (r == 2u) {
                CHECK(HostMemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.abort_slots, 0u)) == 33u);
            } else {
                CHECK(HostMemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.peer_abort, 2u)) == 33u);
            }
        }
    }

    // 9d: External local pool abort (W-pool sets Abort[1] = epoch on rank 1 -> D forwards PeerAbort[1] & exits)
    {
        auto cl = build_cluster(2u, 4u, 0u, {4u, 4u}, 8u, 2u, 1024u, 512u, 2u, 2u, 34u);
        for (uint32_t r = 0u; r < 2u; ++r) {
            for (uint32_t i = 0u; i < 8u; ++i) cl.ranks[r]->topk_idx[i] = static_cast<int64_t>(i % 4u);
        }
        HostMemOps::store32(
            signal_ptr(cl.ranks[1]->cfg.workspace_base, cl.ranks[1]->cfg.regions.abort_slots,
                       static_cast<uint32_t>(PoolId::kW)),
            34u);
        run_cluster_dispatch(cl);
        CHECK(HostMemOps::load32(signal_ptr(cl.ranks[0]->cfg.workspace_base, cl.ranks[0]->cfg.regions.peer_abort, 1u)) == 34u);
        CHECK(HostMemOps::load32(signal_ptr(cl.ranks[0]->cfg.workspace_base, cl.ranks[0]->cfg.regions.d_end, 0u)) == 0u);
        CHECK(HostMemOps::load32(signal_ptr(cl.ranks[1]->cfg.workspace_base, cl.ranks[1]->cfg.regions.d_end, 0u)) == 0u);
    }

    // 9e: Host validate_dispatch_config negative tests
    {
        auto cl = build_cluster(2u, 4u, 0u, {4u, 4u}, 8u, 2u, 1024u, 512u, 2u, 4u, 35u);
        validate_dispatch_config(cl.ranks[0]->cfg, true);

        // Null input_x when T > 0 must throw
        {
            RunConfig bad = cl.ranks[0]->cfg;
            bad.input_x = 0u;
            bool threw = false;
            try { validate_dispatch_config(bad, true); } catch (const std::invalid_argument&) { threw = true; }
            CHECK(threw);
        }
        // Undersized d_send_staging must throw
        {
            RunConfig bad = cl.ranks[0]->cfg;
            bad.regions.d_send_staging.bytes = 128u;
            bool threw = false;
            try { validate_dispatch_config(bad, true); } catch (const std::invalid_argument&) { threw = true; }
            CHECK(threw);
        }
        // pool_size[kD] == 0 must throw
        {
            RunConfig bad = cl.ranks[0]->cfg;
            bad.pool_map = make_pool_map(1u, 0u, 1u, 1u, 1u);
            bool threw = false;
            try { validate_dispatch_config(bad, true); } catch (const std::invalid_argument&) { threw = true; }
            CHECK(threw);
        }
        // QP channel with unregistered input_x and send_staging_rows == 0 must throw (MM-014)
        {
            RunConfig bad = cl.ranks[0]->cfg;
            auto chs = cl.ranks[0]->channels;
            for (auto& c : chs) {
                if (c.owner_pool == static_cast<uint32_t>(PoolId::kD) &&
                    c.direction == static_cast<uint32_t>(CommDirection::kDispatchInput)) {
                    c.backend = static_cast<uint32_t>(CommBackend::kTileXrUrma);
                    c.channel_handle = 0x1000ull;
                    c.queue_depth = 64u;
                    c.physical_sq_id = 0u;
                    c.physical_cq_id = 0u;
                    c.local_reg_base = bad.workspace_base;
                    c.local_reg_bytes = bad.workspace_bytes;
                    c.local_src_offset = bad.regions.d_send_staging.offset;
                    c.local_src_bytes = bad.regions.d_send_staging.bytes;
                }
            }
            bad.comm_channels_ptr = reinterpret_cast<uint64_t>(chs.data());
            bool threw = false;
            try { validate_dispatch_config(bad, true); } catch (const std::invalid_argument&) { threw = true; }
            CHECK(threw);
        }
    }

    // 9f: Transport failure injection on rank 0 -> Error[0]=kTransportFailure, PeerAbort[0] broadcast, no DEnd
    {
        auto cl = build_cluster(2u, 4u, 0u, {4u, 4u}, 8u, 2u, 1024u, 512u, 2u, 2u, 36u);
        for (uint32_t r = 0u; r < 2u; ++r) {
            for (uint32_t i = 0u; i < 8u; ++i) cl.ranks[r]->topk_idx[i] = static_cast<int64_t>(i % 4u);
        }
        cl.ranks[0]->inject_transport_error_on_peer = 1u;
        run_cluster_dispatch(cl);
        CHECK(HostMemOps::load32(signal_ptr(cl.ranks[0]->cfg.workspace_base, cl.ranks[0]->cfg.regions.abort_slots, 0u)) == 36u);
        CHECK(error_slot_ptr(cl.ranks[0]->cfg.workspace_base, cl.ranks[0]->cfg.regions, PoolId::kD)->record.code ==
              static_cast<uint32_t>(ErrorCode::kTransportFailure));
        CHECK(HostMemOps::load32(signal_ptr(cl.ranks[1]->cfg.workspace_base, cl.ranks[1]->cfg.regions.peer_abort, 0u)) == 36u);
        CHECK(HostMemOps::load32(signal_ptr(cl.ranks[0]->cfg.workspace_base, cl.ranks[0]->cfg.regions.d_end, 0u)) == 0u);
        CHECK(HostMemOps::load32(signal_ptr(cl.ranks[1]->cfg.workspace_base, cl.ranks[1]->cfg.regions.d_end, 0u)) == 0u);
    }
    std::printf("[PASS] test_errors_aborts_and_config_validation\n");
}

// -----------------------------------------------------------------------------
// Test 10: Non-intrusive Send/Recv PhaseTrace (zero-overhead off, full Send/Recv on)
// -----------------------------------------------------------------------------

void test_dispatch_trace_send_recv_and_zero_overhead() {
    // 10a: Compile-time zero-overhead guarantees when kEnableTrace == false
    static_assert(sizeof(DispatchTrace<false>) == 1u);
    static_assert(sizeof(PendingTraceState<false>) == 1u);
    static_assert(sizeof(SendTraceState<false>) == 1u);

    // 10b: Multi-rank (R=2, N_D=4, B=2, F=1) with delayed remote delivery & delayed Free
    //      using in-workspace trace tail (kFlagEnableTrace) + binary dump for Python decoder.
    const uint32_t R = 2u;
    const uint32_t N_D = 4u;
    const uint32_t lane_cap = 512u;
    auto cl = build_cluster(R, 4u, 1u, {20u, 20u}, 32u, 4u, 1024u, 512u, 2u, N_D, 41u,
                            kFlagEnableTrace, true, 0u, 0u, 8u);
    cl.delay_remote_delivery = true;

    // Re-allocate workspace with in-workspace trace tail sized for lane_cap
    for (uint32_t r = 0u; r < R; ++r) {
        auto& ctx = *cl.ranks[r];
        auto& cfg = ctx.cfg;
        ctx.trace_lane_capacity_override = lane_cap;
        PoolPrivateSizes priv = recommended_dispatch_private_sizes(
            cfg.shape, false, 0u, 0u, 0u, 8u, lane_cap, N_D);
        priv.g_private_bytes = 256u;
        priv.c_private_progress_bytes = 256u;
        priv.c_send_staging_bytes = 256u;
        priv.c_return_ctrl_bytes = 256u;
        CHECK(build_region_table(cfg.shape, priv, cfg.regions));
        ctx.ws_storage.assign(static_cast<size_t>(cfg.regions.total_bytes + kRegionAlignBytes), 0u);
        const uintptr_t raw = reinterpret_cast<uintptr_t>(ctx.ws_storage.data());
        cfg.workspace_base = static_cast<uint64_t>((raw + kRegionAlignBytes - 1u) & ~(kRegionAlignBytes - 1u));
        cfg.workspace_bytes = cfg.regions.total_bytes;
        zero_local_signals_host(ctx.ws_ptr(), cfg.regions);
        reset_dispatch_private_host(ctx.ws_ptr(), cfg.regions);

        for (uint32_t t = 0u; t < 20u; ++t) {
            for (uint32_t p = 0u; p < 4u; ++p) {
                ctx.topk_idx[t * 4u + p] = static_cast<int64_t>((r + t + p) % 4u);
                ctx.topk_weights[t * 4u + p] = 0.25f;
            }
        }
    }
    // Re-point remote channel bases after realloc
    for (uint32_t r = 0u; r < R; ++r) {
        auto& ctx = *cl.ranks[r];
        for (auto& ch : ctx.channels) {
            const auto& peer_cfg = cl.ranks[ch.peer_rank]->cfg;
            ch.remote_reg_base = peer_cfg.workspace_base;
            ch.remote_reg_bytes = peer_cfg.workspace_bytes;
            if (ch.direction == static_cast<uint32_t>(CommDirection::kDispatchInput)) {
                ch.remote_active_offset = peer_cfg.regions.d_recv_inbox.offset;
                ch.remote_active_bytes = peer_cfg.regions.d_recv_inbox.bytes;
            } else {
                ch.remote_ctrl_offset = peer_cfg.regions.peer_abort.offset;
                ch.remote_ctrl_bytes = peer_cfg.regions.peer_abort.bytes;
            }
        }
        validate_dispatch_config(ctx.cfg, true, 0u, 0u, 0u, 8u, lane_cap);
    }

    // Launch traced Dispatch workers + delayed MockConsumer
    std::vector<std::unique_ptr<MockConsumer>> consumers;
    std::vector<std::thread> cthreads;
    for (uint32_t r = 0u; r < R; ++r) {
        auto mc = std::make_unique<MockConsumer>(*cl.ranks[r], /*free_delay_us=*/300u, false);
        auto* ptr = mc.get();
        consumers.push_back(std::move(mc));
        cthreads.emplace_back([ptr]() { ptr->run(); });
    }
    std::vector<std::thread> wthreads;
    for (uint32_t r = 0u; r < R; ++r) {
        auto& ctx = *cl.ranks[r];
        for (uint32_t lid = 0u; lid < N_D; ++lid) {
            wthreads.emplace_back([&cl, &ctx, lid, N_D]() {
                HostIO io(cl, ctx, lid, N_D);
                Engine<HostIO, true> eng(ctx.cfg, lid, N_D, io);
                eng.run();
            });
        }
    }
    for (auto& th : wthreads) th.join();
    for (auto& mc : consumers) mc->stop_requested.store(true, std::memory_order_release);
    for (auto& th : cthreads) th.join();

    verify_cluster_outputs(cl, consumers, {{0, 0}, {0, 0}});

    // Verify Send-side and Recv-side trace completeness, schema, TTFB milestones, and export
    for (uint32_t r = 0u; r < R; ++r) {
        const auto& cfg = cl.ranks[r]->cfg;
        const auto layout = compute_private_layout(cfg.shape, false, 0u, 0u, 0u, 8u, lane_cap, N_D);
        const auto* tbuf = region_ptr<uint64_t>(cfg.workspace_base, cfg.regions.d_send_staging, layout.trace_buf_off);
        const auto sum = summarize_dispatch_trace(tbuf, N_D, lane_cap);
        CHECK(sum.valid);
        CHECK(sum.complete);  // Zero dropped records!
        CHECK(sum.total_records > 0u);
        CHECK(sum.send_envelope_cycles() > 0u);
        CHECK(sum.recv_envelope_cycles() > 0u);

        // Must have Send-side events
        CHECK(sum.find_stat(TraceEvent::kSendMetaIssue) != nullptr);
        CHECK(sum.find_stat(TraceEvent::kSendCountIssue) != nullptr);
        CHECK(sum.find_stat(TraceEvent::kSendPeerFlush) != nullptr);
        CHECK(sum.find_stat(TraceEvent::kSendPayloadBatch) != nullptr);
        CHECK(sum.find_stat(TraceEvent::kSendReadyIssue) != nullptr);
        CHECK(sum.find_stat(TraceEvent::kSendReadyIssue)->count ==
              sum.find_stat(TraceEvent::kSendPayloadBatch)->count);
        CHECK(sum.find_stat(TraceEvent::kRecvReadyObserved) != nullptr);
        CHECK(sum.ttfb_first_ready_observed >= sum.ttfb_first_routed_plan_ready);
        CHECK(sum.first_routed_dependencies > 0u);
        CHECK(sum.ttfb_first_ready_observed <= sum.ttfb_first_routed_xready);
        // Must have Recv-side events
        CHECK(sum.find_stat(TraceEvent::kRecvExpertPlanPub) != nullptr);
        CHECK(sum.find_stat(TraceEvent::kRecvPlanEmit) != nullptr);
        CHECK(sum.find_stat(TraceEvent::kRecvPayloadCopy) != nullptr);
        CHECK(sum.find_stat(TraceEvent::kRecvBlockEnvelope) != nullptr);
        // Must have Meta and Lifecycle anchors (ShareGMM1 is no longer emitted by Dispatch)
        CHECK(sum.find_stat(TraceEvent::kStage0Reset) != nullptr);
        CHECK(sum.find_stat(TraceEvent::kStage1RouteScan) != nullptr);
        CHECK(sum.find_stat(TraceEvent::kRouteReadyPublish) != nullptr);
        CHECK(sum.find_stat(TraceEvent::kSharedBlockEmit) == nullptr);
        CHECK(sum.find_stat(TraceEvent::kDEndPublish) != nullptr);

        if (r == 0u) {
            print_dispatch_trace_summary(sum);
            // Dump rank 0 trace for offline Python decoder verification in run_dispatch.sh
            if (FILE* fp = std::fopen("/tmp/test_dispatch_trace_r0.bin", "wb")) {
                std::fwrite(tbuf, 1, static_cast<size_t>(layout.trace_buf_bytes), fp);
                std::fclose(fp);
            }
            CHECK(export_dispatch_chrome_trace_json(tbuf, N_D, lane_cap, "/tmp/test_dispatch_trace_r0.chrome.json"));
        }
    }

    // 10c: Verify consolidated FreeWait (1 single consolidated event per blocked block, NOT spin-flooded!)
    {
        auto cl1 = build_cluster(1u, 2u, 0u, {129u}, 129u, 1u, 1024u, 512u, 1u, 2u, 42u);
        auto& ctx = *cl1.ranks[0];
        for (uint32_t t = 0u; t < 129u; ++t) {
            ctx.topk_idx[t] = 0;
            ctx.topk_weights[t] = 1.0f;
        }
        std::vector<uint64_t> ext_trace(trace_buffer_bytes(2u, 256u) / sizeof(uint64_t), 0u);
        std::vector<std::thread> ths;
        for (uint32_t lid = 0u; lid < 2u; ++lid) {
            ths.emplace_back([&cl1, &ctx, &ext_trace, lid]() {
                HostIO io(cl1, ctx, lid, 2u);
                Engine<HostIO, true> eng(ctx.cfg, lid, 2u, io, ext_trace.data(), 256u);
                eng.run();
            });
        }
        while (HostMemOps::load32(signal_ptr(ctx.cfg.workspace_base, ctx.cfg.regions.x_ready, 0u)) != 1u) {
            std::this_thread::yield();
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        HostMemOps::store32(signal_ptr(ctx.cfg.workspace_base, ctx.cfg.regions.block_free, 0u), 1u);
        for (auto& th : ths) th.join();

        const auto sum = summarize_dispatch_trace(ext_trace.data(), 2u, 256u);
        CHECK(sum.valid && sum.complete);
        const auto* fw = sum.find_stat(TraceEvent::kRecvFreeWait);
        CHECK(fw != nullptr);
        CHECK(fw->count == 1u);  // Strictly ONE consolidated wait record (zero spin flooding)!
        CHECK(fw->max_cycles >= 10000000ull);  // >= 10 ms captured in steady_clock ns
    }
    std::printf("[PASS] test_dispatch_trace_send_recv_and_zero_overhead\n");
}

// -----------------------------------------------------------------------------
// Test 11: 16-card (2x8) and 32-card (4x8) topologies + multi-QP per worker
// -----------------------------------------------------------------------------

void test_16_and_32_rank_topologies() {
    // 11a: R = 16 (2x8 nodes), E = 32 (L = 2), N_D = 4, B = 2, F = 1
    {
        const uint32_t R = 16u;
        const uint32_t E = 32u;
        std::vector<uint32_t> T_vec(R);
        for (uint32_t r = 0u; r < R; ++r) T_vec[r] = (r % 4u == 0u) ? 0u : (2u + (r % 3u));
        auto cl = build_cluster(R, E, 1u, T_vec, 4u, 2u, 1024u, 512u, 2u, 4u, 51u);
        for (uint32_t r = 0u; r < R; ++r) {
            auto& ctx = *cl.ranks[r];
            for (uint32_t t = 0u; t < T_vec[r]; ++t) {
                for (uint32_t p = 0u; p < 2u; ++p) {
                    // Mix intra-node (same 8-card group) and cross-node peers + occasional -1
                    if ((r + t + p) % 7u == 0u) {
                        ctx.topk_idx[t * 2u + p] = -1;
                    } else {
                        const uint32_t dst_e = (r * 3u + t * 5u + p * 17u) % E;
                        ctx.topk_idx[t * 2u + p] = static_cast<int64_t>(dst_e);
                        ctx.topk_weights[t * 2u + p] = 0.5f;
                    }
                }
            }
            validate_dispatch_config(ctx.cfg, true);
        }
        auto consumers = run_cluster_dispatch(cl);
        verify_cluster_outputs(cl, consumers, std::vector<std::vector<int32_t>>(R, std::vector<int32_t>(2u, 0)));
    }

    // 11b: R = 32 (4x8 nodes), E = 64 (L = 2), N_D = 2, B = 2, F = 1
    {
        const uint32_t R = 32u;
        const uint32_t E = 64u;
        std::vector<uint32_t> T_vec(R);
        for (uint32_t r = 0u; r < R; ++r) T_vec[r] = (r % 8u == 0u) ? 0u : (1u + (r % 3u));
        auto cl = build_cluster(R, E, 1u, T_vec, 4u, 2u, 1024u, 512u, 2u, 2u, 52u);
        for (uint32_t r = 0u; r < R; ++r) {
            auto& ctx = *cl.ranks[r];
            for (uint32_t t = 0u; t < T_vec[r]; ++t) {
                for (uint32_t p = 0u; p < 2u; ++p) {
                    const uint32_t dst_e = (r * 5u + t * 11u + p * 23u) % E;
                    ctx.topk_idx[t * 2u + p] = static_cast<int64_t>(dst_e);
                    ctx.topk_weights[t * 2u + p] = 0.25f * static_cast<float>(p + 1u);
                }
            }
            validate_dispatch_config(ctx.cfg, true);
        }
        auto consumers = run_cluster_dispatch(cl);
        verify_cluster_outputs(cl, consumers, std::vector<std::vector<int32_t>>(R, std::vector<int32_t>(2u, 0)));
    }

    // 11c: Multi-QP per worker validation for R = 32 (Network QP + FullMesh QP on same worker)
    {
        const uint32_t R = 32u;
        const uint32_t N_D = 16u;
        auto cl = build_cluster(R, 64u, 0u, std::vector<uint32_t>(R, 2u), 4u, 2u, 1024u, 512u, 2u, N_D, 53u);
        auto& ctx = *cl.ranks[0];
        auto cfg = ctx.cfg;
        // Allocate staging rows so QP validation passes even without registering input_x
        PoolPrivateSizes priv = recommended_dispatch_private_sizes(cfg.shape, false, 0u, 0u, /*staging_rows=*/32u);
        CHECK(build_region_table(cfg.shape, priv, cfg.regions));
        std::vector<uint8_t> ws_buf(static_cast<size_t>(cfg.regions.total_bytes + kRegionAlignBytes), 0u);
        const uintptr_t raw = reinterpret_cast<uintptr_t>(ws_buf.data());
        cfg.workspace_base = static_cast<uint64_t>((raw + kRegionAlignBytes - 1u) & ~(kRegionAlignBytes - 1u));
        cfg.workspace_bytes = cfg.regions.total_bytes;

        std::vector<CommChannelDesc> chs;
        for (uint32_t peer = 1u; peer < R; ++peer) {
            const uint32_t w = peer % N_D;
            const bool intra_node = (peer < 8u);
            CommChannelDesc d{};
            d.owner_pool = static_cast<uint32_t>(PoolId::kD);
            d.backend = static_cast<uint32_t>(CommBackend::kTileXrUrma);
            d.direction = static_cast<uint32_t>(CommDirection::kDispatchInput);
            d.peer_rank = peer;
            d.device_id = 0u;
            d.domain_id = intra_node ? 1u : 0u;  // Separate FullMesh domain (1) and Network domain (0)
            d.physical_sq_id = w;
            d.physical_cq_id = w;
            d.queue_depth = 64u;
            d.owner_worker_id = w;
            d.channel_handle = 0x10000ull + peer;
            d.local_reg_base = cfg.workspace_base;
            d.local_reg_bytes = cfg.workspace_bytes;
            d.local_src_offset = cfg.regions.d_send_staging.offset;
            d.local_src_bytes = cfg.regions.d_send_staging.bytes;
            d.remote_reg_base = 0x500000000ull;
            d.remote_reg_bytes = cfg.workspace_bytes;
            d.remote_active_offset = cfg.regions.d_recv_inbox.offset;
            d.remote_active_bytes = cfg.regions.d_recv_inbox.bytes;
            d.explicit_payload_base = 1u;
            chs.push_back(d);

            CommChannelDesc ca{};
            ca.owner_pool = static_cast<uint32_t>(PoolId::kC);
            ca.backend = static_cast<uint32_t>(CommBackend::kMte);
            ca.direction = static_cast<uint32_t>(CommDirection::kAbortControl);
            ca.peer_rank = peer;
            ca.owner_worker_id = 0u;
            ca.remote_reg_base = 0x500000000ull;
            ca.remote_reg_bytes = cfg.workspace_bytes;
            ca.remote_ctrl_offset = cfg.regions.peer_abort.offset;
            ca.remote_ctrl_bytes = cfg.regions.peer_abort.bytes;
            ca.explicit_payload_base = 1u;
            chs.push_back(ca);
        }
        cfg.comm_channels_ptr = reinterpret_cast<uint64_t>(chs.data());
        cfg.num_comm_channels = static_cast<uint32_t>(chs.size());
        // 2 distinct QPs per worker (FullMesh + Network) <= kMaxDataQueuesPerWorker (4) -> PASS
        validate_dispatch_config(cfg, true, 0u, 0u, 32u);

        auto hybrid = chs;
        for (auto& d : hybrid) {
            use_intra_node_mte(d, d.peer_rank < 8u, 0x600000000ull);
        }
        for (size_t i = 0; i < chs.size(); ++i) {
            const auto& d = hybrid[i];
            if (i % 2u != 0u || d.peer_rank >= 8u) {
                CHECK(std::memcmp(&d, &chs[i], sizeof(d)) == 0);
                continue;
            }
            CHECK(d.backend == static_cast<uint32_t>(CommBackend::kMte));
            CHECK(d.remote_reg_base == 0x600000000ull && d.remote_active_offset == chs[i].remote_active_offset);
            CHECK(d.channel_handle == 0u && d.queue_depth == 0u && d.local_reg_base == 0u);
            CHECK(d.owner_worker_id == chs[i].owner_worker_id);
        }
        using Mode = IntraNodePolicy::Mode;
        const IntraNodePolicy policy{Mode::kAuto};
        CHECK(!IntraNodePolicy{Mode::kMte}.fullmesh(1024u));
        CHECK(IntraNodePolicy{Mode::kUrma}.fullmesh(0u));
        const IntraNodePolicy custom{Mode::kAuto, 384u};
        CHECK(!custom.fullmesh(383u) && custom.fullmesh(384u));
        for (uint32_t bs : {0u, 64u, 511u, 512u, 1024u, 256u, 512u}) {
            CHECK(policy.fullmesh(bs) == (bs >= 512u));
            cfg.comm_channels_ptr = reinterpret_cast<uint64_t>((policy.fullmesh(bs) ? chs : hybrid).data());
            validate_dispatch_config(cfg, true, 0u, 0u, 32u);
        }

        // Exceeding kMaxDataQueuesPerWorker (5 distinct QPs on worker 0) must throw
        for (uint32_t k = 0u; k < kMaxDataQueuesPerWorker + 1u; ++k) {
            chs[k * 2u].owner_worker_id = 0u;
            chs[k * 2u].domain_id = 0u;
            chs[k * 2u].physical_sq_id = 100u + k;
            chs[k * 2u].physical_cq_id = 100u + k;
        }
        bool threw = false;
        try {
            validate_dispatch_config(cfg, true, 0u, 0u, 32u);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw);
    }
    std::printf("[PASS] test_16_and_32_rank_topologies\n");
}

// -----------------------------------------------------------------------------
// Test 12: Pure-WRITE kMte Push (SendPayloadBatch + multi-round reuse, R=4 & R=16)
// -----------------------------------------------------------------------------

void test_arrival_before_slow_count() {
    constexpr uint32_t R = 4u, L = kWeightPoolSlots + 1u, N = 1u;
    constexpr uint32_t quarter = kBlockM / R;
    constexpr uint32_t slow = 1u;
    const std::vector<uint32_t> rows{quarter, quarter, 2u * quarter, quarter};
    for (uint32_t flags : {0u, static_cast<uint32_t>(kFlagCompactReturnId)}) {
        auto cl = build_cluster(R, R * L, 0u, rows, kBlockM, 1u, 1024u, 512u, 1u, N, 7u,
                                flags, true, 0u, 0u, 7u);
        std::vector<std::unique_ptr<MockConsumer>> consumers;
        std::vector<std::thread> sinks, workers;
        for (uint32_t r = 0u; r < R; ++r) {
            auto& ctx = *cl.ranks[r];
            std::fill_n(ctx.topk_idx.begin(), rows[r], 0);
            std::fill_n(ctx.topk_weights.begin(), rows[r], 1.0f);
            ctx.topk_idx[0] = r == slow ? kWeightPoolSlots : 0u;
            consumers.push_back(std::make_unique<MockConsumer>(ctx, 0u, false));
            sinks.emplace_back([mc = consumers.back().get()] { mc->run(); });
        }
        for (uint32_t r = 0u; r < R; ++r) {
            workers.emplace_back([&cl, r] {
                if (r == slow) {
                    // Hold back every Count from this rank until the first XReady.
                    const auto& dst = cl.ranks.front()->cfg;
                    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                    while (!HostMemOps::load32(signal_ptr(dst.workspace_base, dst.regions.x_ready, 0u))) {
                        CHECK(std::chrono::steady_clock::now() < until);
                        std::this_thread::yield();
                    }
                    CHECK(HostMemOps::load32(&expert_count_slot_ptr(dst.workspace_base, dst.regions, 0u)->ready_epoch)
                          != dst.epoch);
                }
                auto& ctx = *cl.ranks[r];
                ArrivalHostIO io(cl, ctx, 0u, N);
                Engine<ArrivalHostIO> eng(ctx.cfg, 0u, N, io);
                eng.run();
            });
        }
        for (auto& w : workers) w.join();
        for (auto& mc : consumers) mc->stop_requested.store(true, std::memory_order_release);
        for (auto& s : sinks) s.join();
        verify_cluster_outputs(cl, consumers, std::vector<std::vector<int32_t>>(R, std::vector<int32_t>(L)));
        const auto& blocks = consumers.front()->captured;
        CHECK(blocks.size() == 3u);
        CHECK(blocks[0].desc.valid == kBlockM && blocks[0].desc.expert == 0u);
        for (const auto& row : blocks[0].rows) CHECK(row.src_rank != slow);
        CHECK(blocks[1].desc.first == kBlockM && blocks[1].desc.valid == quarter - 1u);
        CHECK(blocks[2].desc.expert == kWeightPoolSlots);
    }
    std::printf("[PASS] test_arrival_before_slow_count\n");
}

void test_mte_pure_write_multiround_and_trace() {
    // 12a: R = 4, N_D = 4, B = 2, F = 1, empty last rank, 3-round reuse + PhaseTrace write check
    {
        const uint32_t R = 4u, E = 8u, L = 2u, P = 4u, H = 1024u, Tmax = 32u, B = 2u, N_D = 4u;
        auto cl = build_cluster(R, E, 1u, {20u, 16u, 12u, 0u}, Tmax, P, H, 512u, B, N_D, 7u,
                                0u, true, 0u, 0u, kDefaultPayloadBatchRows);
        std::vector<std::vector<int32_t>> cum_prev(R, std::vector<int32_t>(L, 0));
        const uint32_t epochs[3] = {7u, 12u, 19u};

        for (uint32_t ri = 0u; ri < 3u; ++ri) {
            const uint32_t ep = epochs[ri];
            for (uint32_t r = 0u; r < R; ++r) {
                auto& ctx = *cl.ranks[r];
                ctx.cfg.epoch = ep;
                zero_local_signals_host(ctx.ws_ptr(), ctx.cfg.regions);
                const uint32_t T = ctx.cfg.shape.num_tokens;
                for (uint32_t t = 0u; t < T; ++t) {
                    for (uint32_t p = 0u; p < P; ++p) {
                        if ((t + p + ri) % 6u == 0u) {
                            ctx.topk_idx[t * P + p] = -1;
                        } else {
                            ctx.topk_idx[t * P + p] = static_cast<int64_t>((r + t + p + ri) % E);
                            ctx.topk_weights[t * P + p] = 0.25f * static_cast<float>((p % 4u) + 1u);
                        }
                    }
                }
                validate_dispatch_config(ctx.cfg, true);
            }

            // Launch traced Engine<HostIO, true> across all ranks using external trace buffers
            std::vector<std::unique_ptr<MockConsumer>> consumers(R);
            std::vector<std::thread> consumer_ths;
            std::vector<std::vector<uint64_t>> trace_bufs(R);
            const uint32_t lane_cap = kDefaultTraceLaneCapacity;
            for (uint32_t r = 0u; r < R; ++r) {
                trace_bufs[r].assign(trace_buffer_bytes(N_D, lane_cap) / sizeof(uint64_t), 0u);
                consumers[r] = std::make_unique<MockConsumer>(*cl.ranks[r], 0u, false);
                auto* ptr = consumers[r].get();
                consumer_ths.emplace_back([ptr]() { ptr->run(); });
            }
            std::vector<std::thread> worker_ths;
            for (uint32_t r = 0u; r < R; ++r) {
                for (uint32_t lid = 0u; lid < N_D; ++lid) {
                    worker_ths.emplace_back([&cl, &trace_bufs, r, lid, N_D, lane_cap]() {
                        ArrivalHostIO io(cl, *cl.ranks[r], lid, N_D);
                        Engine<ArrivalHostIO, true> eng(cl.ranks[r]->cfg, lid, N_D, io, trace_bufs[r].data(), lane_cap);
                        eng.run();
                    });
                }
            }
            for (auto& th : worker_ths) th.join();
            for (auto& mc : consumers) mc->stop_requested.store(true, std::memory_order_release);
            for (auto& th : consumer_ths) th.join();

            verify_cluster_outputs(cl, consumers, cum_prev);
            for (uint32_t r = 0u; r < R; ++r) {
                const auto sum = summarize_dispatch_trace(trace_bufs[r].data(), N_D, lane_cap);
                CHECK(sum.valid);
                CHECK(sum.complete);
                if (cl.ranks[r]->cfg.shape.num_tokens > 0u) {
                    CHECK(sum.find_stat(TraceEvent::kSendPayloadBatch) != nullptr);
                }
                CHECK(sum.find_stat(TraceEvent::kRecvPayloadCopy) != nullptr);
                CHECK(sum.find_stat(TraceEvent::kRecvBlockSelect) != nullptr);
                CHECK(sum.find_stat(TraceEvent::kRecvXReadyPub) != nullptr);
                if constexpr (kDispatchVerboseRecvTrace) {
                    CHECK(sum.find_stat(TraceEvent::kRecvProgress) != nullptr);
                    CHECK(sum.find_stat(TraceEvent::kRecvBlockBatch) != nullptr);
                }
                if (r == 0u && ri == 0u) {
                    FILE* fp = std::fopen("/tmp/test_dispatch_arrival.bin", "wb");
                    CHECK(fp != nullptr);
                    std::fwrite(trace_bufs[r].data(), sizeof(uint64_t), trace_bufs[r].size(), fp);
                    std::fclose(fp);
                }
                const auto* cum = reinterpret_cast<const int32_t*>(
                    static_cast<uintptr_t>(cl.ranks[r]->cfg.cumulative_local_expert_recv_stats));
                for (uint32_t e = 0u; e < L; ++e) cum_prev[r][e] = cum[e];
            }
        }
    }

    // 12b: R = 16 pure-WRITE end-to-end verification
    {
        const uint32_t R = 16u, E = 32u;
        std::vector<uint32_t> T_vec(R);
        for (uint32_t r = 0u; r < R; ++r) T_vec[r] = (r == 15u) ? 0u : (2u + (r % 4u));
        auto cl = build_cluster(R, E, 1u, T_vec, 8u, 2u, 1024u, 512u, 2u, 4u, 61u,
                                0u, true, 0u, 0u, kDefaultPayloadBatchRows);
        for (uint32_t r = 0u; r < R; ++r) {
            auto& ctx = *cl.ranks[r];
            for (uint32_t t = 0u; t < T_vec[r]; ++t) {
                for (uint32_t p = 0u; p < 2u; ++p) {
                    ctx.topk_idx[t * 2u + p] = static_cast<int64_t>((r * 3u + t * 5u + p * 7u) % E);
                    ctx.topk_weights[t * 2u + p] = 0.5f;
                }
            }
            validate_dispatch_config(ctx.cfg, true);
        }
        auto consumers = run_cluster_dispatch(cl);
        verify_cluster_outputs(cl, consumers, std::vector<std::vector<int32_t>>(R, std::vector<int32_t>(2u, 0)));
    }
    std::printf("[PASS] test_mte_pure_write_multiround_and_trace\n");
}

// -----------------------------------------------------------------------------
// Test 13: SIMT 2-Row/4-SGE Fast-WQE bit packing, TileXR channel ABI, and meta staging
// -----------------------------------------------------------------------------

void test_batch_protocol() {
    // The padding lanes of a non-divisor TopK must never contribute a token.
    for (uint32_t p = 1; p <= kSimtWarpSize; ++p) {
        const uint32_t k = kSimtWarpSize / p;
        for (uint32_t tail = 1; tail <= k; ++tail) {
            for (uint32_t vote : {0u, ~0u, 0xaaaaaaaau, 0x80000001u, 0xdeadbeefu}) {
                for (uint32_t token = 0; token < tail; ++token) {
                    uint32_t expected = 0u;
                    for (uint32_t i = 0u; i < p; ++i)
                        expected |= ((vote >> (token * p + i)) & 1u) << i;
                    CHECK(simt::token_vote(vote, token * p, p) == expected);
                }
            }
        }
    }
    CHECK(simt::append_rows(0u, 96u, 0u, kNone, false) == 0u);
    CHECK(simt::append_rows(0u, 96u, 0u, kNone, true) == 96u);
    CHECK(simt::append_rows(96u, 0u, 0u, 96u, true) == 0u);
    CHECK(simt::append_rows(96u, 33u, 0u, 129u, true) == 32u);
    CHECK(simt::append_rows(0u, 1u, 128u, 129u, false) == 1u);
    SendLanes priority{};
    priority.append(0u, 0u);
    priority.prepend(0u, 1u);
    CHECK(priority.head[0] == 1u);
    priority.advance(0u, true);
    CHECK(priority.head[0] == 0u && priority.tail[0] == 1u);
    for (uint32_t room = 0; room <= 64; ++room) {
        for (uint32_t rows = 1u; rows <= kDefaultPayloadBatchRows; ++rows) {
            uint32_t sent = 0u;
            if (room < kBatchMinBbs) {
                CHECK(fit_data_rows(room, rows, true) == 0u);
                continue;
            }
            while (sent < rows) {
                const uint32_t n = fit_data_rows(room, rows - sent, true);
                CHECK(n > 0u && sent + n <= rows);
                sent += n;
                CHECK(kFastWqeDataBbs * ((n + kFastWqeRowsPerJob - 1u) / kFastWqeRowsPerJob) + (sent == rows ? 3u : 0u) <= room);
            }
        }
    }

    // A single Ready spans e0, an empty e1, and e2. Count and Ready may
    // arrive in either order. The stale epoch cannot authorize a read.
    constexpr uint32_t L = 3u, cap = 32u;
    const uint32_t prefix[L + 1u] = {0u, 7u, 7u, 21u};
    uint64_t inbox[2u * L * cap]{};
    for (uint32_t i = 0u; i < 21u; ++i)
        inbox[batch_meta_index(1u, L, cap, i)] = pack_wire_meta_8b(i, 0x7fc00000u + i);
    for (uint32_t e = 0u; e < L; ++e) {
        SourceProgress progress{0u, 0u, 0u, 0u};
        progress.base = prefix[e];
        progress.count = prefix[e + 1u] - prefix[e];
        for (bool count_first : {true, false}) {
            progress.arrived = 0u;
            uint64_t count = pack_epoch_count(7u, 21u);
            uint32_t ready = 7u;
            for (uint32_t step = 0u; step < 2u; ++step) {
                if (count_first == (step == 0u)) count = pack_epoch_count(12u, progress.count);
                else ready = 12u;
                if (epoch_count_epoch(count) == 12u && ready == 12u)
                    progress.arrived = simt::take_rows(progress.base, epoch_count_value(count), 16u);
                const uint32_t expected = e == 0 ? 7u : e == 1 ? 0u : 9u;
                CHECK(progress.arrived == (step ? expected : 0u));
            }
        }
        for (uint32_t row = 0u; row < progress.count; ++row) {
            const uint32_t seq = progress.base + row;
            CHECK(inbox[batch_meta_index(1u, L, cap, seq)] == pack_wire_meta_8b(seq, 0x7fc00000u + seq));
        }
    }
    CHECK(batch_meta_index(1u, L, cap, 0u) == batch_meta_index(0u, L, cap, L * cap - 1u) + 1u);

    for (uint32_t workers : {1u, 2u, 3u, 8u, 64u}) {
        for (uint32_t rows = 1u; rows <= kBlockM; ++rows) {
            const uint32_t count = copy_task_count(rows, workers);
            CHECK(count < workers && count <= kTaskSlots && count * kTaskRows < rows);
            if (rows <= kTaskRows || workers == 1u) CHECK(count == 0u);
        }
    }
    std::atomic<uint64_t> state{task_tag(12u, 5u) | 1u};
    uint64_t stale = task_tag(7u, 5u) | 1u;
    CHECK(!state.compare_exchange_strong(stale, task_tag(7u, 5u) | 2u));
    std::atomic<uint32_t> winners{0u};
    std::vector<std::thread> helpers;
    for (uint32_t i = 0; i < 8; ++i) helpers.emplace_back([&]() {
        uint64_t offered = task_tag(12u, 5u) | 1u;
        if (state.compare_exchange_strong(offered, task_tag(12u, 5u) | 2u)) ++winners;
    });
    for (auto& t : helpers) t.join();
    CHECK(winners == 1u);
    CHECK(state == (task_tag(12u, 5u) | 2u));
    std::printf("[PASS] test_batch_protocol\n");
}

void test_fast_wqe_bit_layout_and_channel_abi() {
    static_assert(sizeof(DispatchTileXRPeerCacheEntry) == 64u);
    static_assert(sizeof(DispatchTileXRChannel) == 128u);
    static_assert(offsetof(DispatchTileXRChannel, magic) == 40u);
    static_assert(sizeof(DispatchFastWqeRange) == 64u);

    // A blocked SQ cannot starve the other SQ or MTE. Complete peers rotate
    // behind the original tail, a split batch remains at the front.
    SendLanes lanes{};
    lanes.append(0u, 3u);
    lanes.append(0u, 5u);
    lanes.append(1u, 1u);
    lanes.append(SendLanes::kMte, 2u);
    CHECK(lanes.choose(lanes.active) == 0u);
    CHECK(lanes.choose(lanes.active & ~1u) == 1u);
    lanes.advance(1u, false);
    CHECK(lanes.choose(lanes.active & ~1u) == SendLanes::kMte);
    lanes.advance(SendLanes::kMte, false);
    CHECK(lanes.choose(lanes.active) == 0u && lanes.head[0] == 3u);
    lanes.advance(0u, true);
    CHECK(lanes.head[0] == 5u && lanes.tail[0] == 3u);
    lanes.advance(0u, false);
    CHECK(lanes.head[0] == 3u);
    lanes.advance(0u, true);
    CHECK(lanes.active == 1u && lanes.head[0] == 3u);
    lanes.advance(0u, false);
    CHECK(!lanes.active);

    const uint32_t mask = (1u << kProbeWidth) - 1u;
    for (uint32_t hits = 0u; hits <= mask; ++hits) {
        for (uint32_t start = 0u; start < kSimtWarpSize; start += kProbeWidth) {
            const uint32_t ballot = ~(mask << start) | (hits << start);
            const uint32_t bits = (ballot >> start) & mask;
            uint32_t prefix = 0u;
            while (prefix < kProbeWidth && (hits & (1u << prefix))) ++prefix;
            CHECK(ready_prefix_bits(bits) == (1u << prefix) - 1u);
        }
    }

    // Split a batch across SQ submissions and resume with an odd final row.
    for (uint32_t rows : {1u, 7u, kDefaultPayloadBatchRows, kFastWqeMaxBatchBbs + 1u}) {
        for (uint32_t seq = 0u; seq < rows * 3u; ++seq) {
            const uint32_t batch = seq / rows;
            CHECK(seq + payload_batch_remaining(seq, batch, rows) == (batch + 1u) * rows);
        }
    }

    DispatchTileXRPeerCacheEntry pc{};
    pc.word0_base = (1ull << 28u) | (2ull << 29u) | (0x5auLL << 32u) | (3ull << 40u);
    pc.word1 = 0x123456ull | (1ull << 24u) | (0x789abull << 32u);
    pc.eid[0] = 0x1122334455667788ull;
    pc.eid[1] = 0x99aabbccddeeff00ull;
    pc.token_value = 0xdeadbeefull;
    pc.remote_base = 0x800000000ull;
    pc.bytes = 0x10000000ull;

    // Range with 5 rows: job 0 = 4-row 4-SGE X-only, job 1 = 1-row 1-SGE X-only,
    // job 2 = 1-BB packed SF, job 3 = 1-BB chunk_ready
    DispatchFastWqeRange rg{};
    rg.inbox_rel = 0x10000ull;
    rg.ready_dst_rel = 0x20000ull;
    rg.epoch_addr = 0x700000080ull;
    rg.peer = 5u;
    rg.peer_slot = 0u;
    rg.row_begin = 0u;
    rg.rows = 5u;
    rg.bb_begin = 0u;
    rg.job_begin = 0u;
    rg.job_end = 4u;
    rg.ready = 1u;
    rg.flags = 0x8du;

    const uint32_t head = 254u;  // Tests wrap across sq_depth = 256 and owner bit flip!
    const uint32_t sq_depth = 256u;
    const uint64_t token_hi = 0x42ull << 32u;
    const uint32_t H = 5120u;
    const uint32_t sf_b = 160u;
    const uint64_t x_base = 0x600000000ull;
    const uint64_t sf_base = 0x610000000ull;
    const uint64_t sf_src = 0x700002000ull;
    const uint64_t sf_dst = 0x40000ull;
    const uint32_t toks[4] = {10u, 27u, 44u, 61u};

    // Job 0: 4 rows (4 X SGEs), bb=0, h=254 -> slot=254, owner=1 ((254 & 256) == 0), flags=0
    uint64_t w0[16]{};
    for (uint32_t lane = 0u; lane < 16u; ++lane) {
        const uint32_t tok = (lane >= 6u && lane < 14u) ? toks[(lane - 6u) / 2u] : 0u;
        w0[lane] = build_fast_wqe_word(&rg, &pc, 0u, lane, head, sq_depth, token_hi, H, sf_b, x_base, sf_base, tok);
    }
    CHECK(w0[0] == (pc.word0_base | 254ull | (1ull << 31u)));
    CHECK(w0[1] == (pc.word1 + (3ull << 24u)));  // sge_num = 1 + 3 = 4
    CHECK(w0[2] == pc.eid[0] && w0[3] == pc.eid[1] && w0[4] == pc.token_value);
    CHECK(w0[5] == pc.remote_base + rg.inbox_rel);
    CHECK(w0[6] == (token_hi | H) && w0[7] == x_base + 10ull * H);
    CHECK(w0[8] == (token_hi | H) && w0[9] == x_base + 27ull * H);
    CHECK(w0[10] == (token_hi | H) && w0[11] == x_base + 44ull * H);
    CHECK(w0[12] == (token_hi | H) && w0[13] == x_base + 61ull * H);
    CHECK(w0[14] == 0ull && w0[15] == 0ull);

    // Job 1: trailing 1 row (1 X SGE), bb=2, h=256 -> slot=0, owner=0 ((256 & 256) != 0)
    uint64_t w1[16]{};
    for (uint32_t lane = 0u; lane < 16u; ++lane) {
        w1[lane] = build_fast_wqe_word(&rg, &pc, 1u, lane, head, sq_depth, token_hi, H, sf_b, x_base, sf_base, 99u);
    }
    CHECK(w1[0] == (pc.word0_base | 0ull));  // owner flipped to 0!
    CHECK(w1[1] == pc.word1);  // sge_num = 1
    CHECK(w1[5] == pc.remote_base + rg.inbox_rel + 4ull * H);
    CHECK(w1[6] == (token_hi | H) && w1[7] == x_base + 99ull * H);
    for (uint32_t lane = 8u; lane < 16u; ++lane) CHECK(w1[lane] == 0ull);

    // Job 2: 1-BB packed SF WQE, bb=3 (job 1 is 1-SGE = 1 BB!), h=257 -> slot=1, owner=0, flags=0
    uint64_t wsf[8]{};
    for (uint32_t lane = 0u; lane < 8u; ++lane) {
        wsf[lane] = build_fast_wqe_word(&rg, &pc, 2u, lane, head, sq_depth, token_hi, H, sf_b,
                                        x_base, sf_base, 0u, 0u, 0u, sf_src, sf_dst, 5u);
    }
    CHECK(wsf[0] == (pc.word0_base | 1ull));
    CHECK(wsf[1] == pc.word1);
    CHECK(wsf[5] == pc.remote_base + sf_dst);
    CHECK(wsf[6] == (token_hi | (5ull * sf_b)));
    CHECK(wsf[7] == sf_src);

    // Job 3: trailing 1-BB chunk_ready WQE, bb=4, h=258 -> slot=2, owner=0, flags=rg.flags
    uint64_t wr[8]{};
    for (uint32_t lane = 0u; lane < 8u; ++lane) {
        wr[lane] = build_fast_wqe_word(&rg, &pc, 3u, lane, head, sq_depth, token_hi, H, sf_b,
                                       x_base, sf_base, 0u, 0u, 0u, sf_src, sf_dst, 5u);
    }
    CHECK(wr[0] == (pc.word0_base | 2ull | (uint64_t{rg.flags} << 16u)));
    CHECK(wr[1] == pc.word1);
    CHECK(wr[5] == pc.remote_base + rg.ready_dst_rel);
    CHECK(wr[6] == (token_hi | sizeof(uint32_t)));
    CHECK(wr[7] == rg.epoch_addr);

    // Batched continuation: job 2 = SF(15 rows, bb=3->slot 1), job 3 = Meta(bb=4->slot 2), job 4 = Ready(bb=5->slot 3).
    rg.meta_rows = 15u;
    rg.row_begin = 10u;
    rg.job_end = 5u;
    auto word = [&](uint32_t job, uint32_t lane) {
        return build_fast_wqe_word(&rg, &pc, job, lane, head, sq_depth, token_hi, H, sf_b,
                                   x_base, sf_base, 99u, 0x700001000ull, 0x30000ull,
                                   sf_src, sf_dst, 15u);
    };
    CHECK(word(2u, 0u) == (pc.word0_base | 1ull));
    CHECK(word(2u, 6u) == (token_hi | (15ull * sf_b)));
    CHECK(word(3u, 0u) == (pc.word0_base | 2ull));
    CHECK(word(3u, 5u) == pc.remote_base + 0x30000ull);
    CHECK(word(3u, 6u) == (token_hi | 120u));
    CHECK(word(3u, 7u) == 0x700001000ull);
    CHECK(word(4u, 0u) == (pc.word0_base | 3ull | (uint64_t{rg.flags} << 16u)));
    CHECK(word(4u, 5u) == pc.remote_base + rg.ready_dst_rel);
    CHECK(word(4u, 6u) == (token_hi | 4u));
    CHECK(word(4u, 7u) == rg.epoch_addr);

    // Data+SF+Meta-First / Ready-Tail relocation: ready upper 16 bits carry (ready_bb + 1).
    rg.ready = 1u | ((10u + 1u) << 16u);
    CHECK(word(3u, 0u) == (pc.word0_base | 2ull));
    CHECK(word(4u, 0u) == (pc.word0_base | ((head + 10u) & (sq_depth - 1u)) | (uint64_t{rg.flags} << 16u)));
    CHECK(word(4u, 5u) == pc.remote_base + rg.ready_dst_rel);
    rg.ready = 1u;

    rg.meta_rows = 0u;
    rg.row_begin = 0u;
    rg.job_end = 2u;

    // A checkpoint on partial data must address payload, never SF or Ready.
    rg.ready = 0u;
    CHECK(build_fast_wqe_word(&rg, &pc, 1u, 0u, head, sq_depth, token_hi, H, sf_b, x_base, sf_base, 99u)
          == (w1[0] | (uint64_t{rg.flags} << 16u)));
    CHECK(build_fast_wqe_word(&rg, &pc, 1u, 5u, head, sq_depth, token_hi, H, sf_b, x_base, sf_base, 99u)
          == w1[5]);

    // Verify dedicated meta_send_staging_off is allocated for R > 1 even when send_staging_rows == 0
    ShapeConfig sh{};
    sh.num_ranks = 64u;
    sh.rank = 0u;
    sh.num_experts = 384u;
    sh.num_shared_experts = 1u;
    sh.num_tokens = 256u;
    sh.num_max_tokens_per_rank = 256u;
    sh.num_topk = 6u;
    sh.hidden = 5120u;
    sh.intermediate_hidden = 2304u;
    sh.num_block_slots = 32u;
    const auto lay = compute_private_layout(sh, false);
    CHECK(lay.ok);
    CHECK(lay.send_staging_rows == 0u);
    CHECK(lay.meta_send_staging_off > 0u);
    CHECK(lay.meta_send_staging_off + kMaxAIVCores * DispatchPrivateLayout::kMetaSendStagingPerWorkerBytes <=
          lay.send_staging_total_bytes);

    std::printf("[PASS] test_fast_wqe_bit_layout_and_channel_abi\n");
}

// Check EP64 address arithmetic without allocating a full workspace for each rank.
void test_ep64_inbox_layout() {
    ShapeConfig s{};
    s.num_ranks = 64;
    s.num_experts = 384;
    s.num_shared_experts = 1;
    s.num_topk = 6;
    s.hidden = 5120;
    s.intermediate_hidden = 2304;
    s.num_block_slots = 84;
    for (uint32_t t : {32u, 64u, 128u, 256u, 511u, 512u, 513u, 1024u}) {
        s.num_tokens = s.num_max_tokens_per_rank = t;
        const auto l = compute_private_layout(s, false);
        const uint32_t cap = std::min(3072u, 6u * t);
        CHECK(l.ok && l.src_slot_cap == cap && l.recv_slot_cap == cap);
        CHECK(l.recv_payload_rows_per_src == cap);
        CHECK(l.inbox_payload_off + 64ull * cap * 5120 <= l.inbox_sf_off);
        CHECK(l.inbox_sf_off + 64ull * cap * 160 <= l.inbox_chunk_ready_off);
        CHECK(l.inbox_chunk_ready_off + 64ull * l.max_batches_per_src * kSignalStrideBytes <=
              l.recv_inbox_total_bytes);
        RegionTable rt{};
        CHECK(build_region_table(s, recommended_dispatch_private_sizes(s, false), rt));
        CHECK(rt.d_recv_inbox.bytes >= l.recv_inbox_total_bytes);
        // Registered buffer includes the TileXR prefix, X, SF and 64 clock mailboxes.
        const uint64_t registered = (4ull << 20) + rt.total_bytes + uint64_t{t} * (5120 + 160) +
                                    64u * 128u + 3u * (kRegionAlignBytes - 1u);
        CHECK(registered <= (2ull << 30));
    }
    std::printf("[PASS] test_ep64_inbox_layout\n");
}

void test_ep64_auto_channels() {
    const IntraNodePolicy policy{IntraNodePolicy::Mode::kAuto};
    for (uint32_t rank = 0; rank < 64; ++rank) {
        RunConfig cfg{};
        cfg.shape.num_ranks = 64;
        cfg.shape.rank = rank;
        cfg.pool_map = make_pool_map(1, 16, 1, 1, 1);
        std::vector<CommChannelDesc> mesh;
        for (uint32_t peer = 0; peer < 64; ++peer) {
            if (peer == rank) continue;
            CommChannelDesc d{};
            d.peer_rank = peer;
            d.owner_pool = static_cast<uint32_t>(PoolId::kD);
            d.direction = static_cast<uint32_t>(CommDirection::kDispatchInput);
            d.backend = static_cast<uint32_t>(CommBackend::kTileXrUrma);
            d.owner_worker_id = peer % 16;
            d.domain_id = peer / 8 == rank / 8 ? 1 : 0;
            d.physical_sq_id = d.physical_cq_id = d.domain_id ? peer % 8 : 64 + peer % 16;
            d.explicit_payload_base = 1;
            d.remote_reg_base = 0x10000000;
            d.remote_reg_bytes = 4096;
            d.remote_active_bytes = 2048;
            mesh.push_back(d);
            for (auto pool : {PoolId::kD, PoolId::kC}) {
                CommChannelDesc abort{};
                abort.owner_pool = static_cast<uint32_t>(pool);
                abort.direction = static_cast<uint32_t>(CommDirection::kAbortControl);
                abort.backend = static_cast<uint32_t>(CommBackend::kMte);
                abort.peer_rank = peer;
                abort.explicit_payload_base = 1;
                abort.remote_reg_base = 0x20000000;
                abort.remote_reg_bytes = abort.remote_ctrl_bytes = kSignalStrideBytes;
                mesh.push_back(abort);
            }
        }
        auto hybrid = mesh;
        for (auto& d : hybrid) use_intra_node_mte(d, d.peer_rank / 8 == rank / 8, 0x30000000);
        for (uint32_t bs : {32u, 64u, 128u, 256u, 511u, 512u, 513u, 1024u, 256u}) {
            cfg.shape.num_tokens = rank == 63 ? 0 : bs;
            const auto& table = policy.fullmesh(bs) ? mesh : hybrid;
            cfg.comm_channels_ptr = reinterpret_cast<uint64_t>(table.data());
            cfg.num_comm_channels = static_cast<uint32_t>(table.size());
            CHECK(validate_comm_table(cfg) == ValidateStatus::kOk);
            uint32_t mte_inputs = 0;
            for (size_t i = 0; i < table.size(); ++i) {
                const auto& d = table[i];
                if (i % 3 == 0 && d.peer_rank / 8 == rank / 8 && bs < 512) {
                    CHECK(d.backend == static_cast<uint32_t>(CommBackend::kMte));
                    CHECK(d.remote_reg_base == 0x30000000);
                    ++mte_inputs;
                } else {
                    CHECK(std::memcmp(&d, &mesh[i], sizeof(d)) == 0);
                }
            }
            CHECK(mte_inputs == (bs < 512 ? 7u : 0u));
        }
        // A same-node C return may reuse a QP only when D uses MTE for that peer.
        const auto it = std::find_if(mesh.begin(), mesh.end(), [](const auto& d) { return d.domain_id == 1; });
        CHECK(it != mesh.end());
        const auto local = *it;
        for (bool collide_sq : {false, true}) {
            auto c = local;
            c.owner_pool = static_cast<uint32_t>(PoolId::kC);
            c.direction = static_cast<uint32_t>(CommDirection::kCombineReturn);
            c.owner_worker_id = 0;
            if (collide_sq) c.physical_cq_id += 100;
            else c.physical_sq_id += 100;
            for (auto* table : {&mesh, &hybrid}) {
                table->push_back(c);
                cfg.comm_channels_ptr = reinterpret_cast<uint64_t>(table->data());
                cfg.num_comm_channels = static_cast<uint32_t>(table->size());
                CHECK(validate_comm_table(cfg) == (table == &mesh ? ValidateStatus::kCommQueueConflict
                                                                  : ValidateStatus::kOk));
                table->pop_back();
            }
        }
    }
    std::printf("[PASS] test_ep64_auto_channels\n");
}

void test_zero_copy_sf_wqe() {
    DispatchTileXRPeerCacheEntry pc{};
    pc.remote_base = 0x100000000ull;
    constexpr uint64_t sf_base = 0x200000000ull, sf_dst = 0x40000ull, tag = 0x123400000000ull;
    CHECK(sf1_row_bytes(5120) == 160u);
    for (uint32_t n = 1; n <= 32; ++n) {
        DispatchFastWqeRange r{};
        r.rows = r.meta_rows = n;
        r.ready = 1;
        r.ready_dst_rel = 0x80000;
        r.epoch_addr = 0x700000080ull;
        const uint32_t jobs = (n + 3) / 4;
        r.job_end = jobs + 2;
        auto word = [&](uint32_t job, uint32_t lane, uint32_t token, bool sf) {
            return build_fast_wqe_word<true>(&r, &pc, job, lane, 255, 256, tag, 5120, 160,
                                             0x1000, sf_base, token, 0x2000, 0x3000, 0, sf_dst, n, sf);
        };
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t token = 255 - 7 * i;  // Non-contiguous source rows.
            const uint32_t job = i / 4, lane = 6 + 2 * (i % 4);
            CHECK(word(job, 5, token, true) == pc.remote_base + sf_dst + (i / 4) * 4 * 160);
            CHECK(word(job, lane, token, true) == (tag | 160u));
            CHECK(word(job, lane + 1, token, true) == sf_base + token * 160);
        }
        if (n % 4) CHECK(word(jobs - 1, 6 + 2 * (n % 4), 0, true) == 0);
        CHECK(word(jobs, 5, 0, false) == pc.remote_base + 0x3000);
        CHECK(word(jobs, 6, 0, false) == (tag | (8 * n)));
        CHECK(word(jobs + 1, 5, 0, false) == pc.remote_base + r.ready_dst_rel);
        CHECK(word(jobs + 1, 7, 0, false) == r.epoch_addr);
    }
    std::printf("[PASS] test_zero_copy_sf_wqe\n");
}

void test_skew_capacity_abort() {
    // Force the EP64 per-expert cap in a two-rank HostIO fixture. Rank 1 has no local input.
    for (uint32_t rows : {3072u, 3073u}) {
        auto cl = build_cluster(2, 12, 0, {513, 0}, 513, 6, 1024, 512, 2, 4, 71, 0, true, 3072, 3072);
        auto& src = *cl.ranks[0];
        std::fill_n(src.topk_idx.begin(), rows, 6);
        std::fill_n(src.topk_weights.begin(), rows, 0.25f);
        auto consumers = run_cluster_dispatch(cl, 10, true);
        const auto& dst = cl.ranks[1]->cfg;
        if (rows == 3072) {
            verify_cluster_outputs(cl, consumers, std::vector<std::vector<int32_t>>(2, std::vector<int32_t>(6)));
            CHECK(consumers[1]->captured.size() == 24);
        } else {
            const auto& cfg = src.cfg;
            const auto& err = error_slot_ptr(cfg.workspace_base, cfg.regions, PoolId::kD)->record;
            CHECK(err.code == static_cast<uint32_t>(ErrorCode::kInsufficientCapacity));
            CHECK(err.expected == 3072 && err.observed == 3073);
            CHECK(HostMemOps::load32(signal_ptr(cfg.workspace_base, cfg.regions.abort_slots, 0)) == cfg.epoch);
            CHECK(HostMemOps::load32(signal_ptr(dst.workspace_base, dst.regions.peer_abort, 0)) == cfg.epoch);
            for (const auto& rank : cl.ranks) {
                CHECK(HostMemOps::load32(signal_ptr(rank->cfg.workspace_base, rank->cfg.regions.d_end, 0)) == 0);
            }
        }
    }
    std::printf("[PASS] test_skew_capacity_abort\n");
}

void test_mte_send_cursor() {
    // Enumerate holes at the head, inside either group and at the group boundary.
    for (uint32_t mask = 1; mask < 64; ++mask) {
        uint32_t pref[7] = {};
        constexpr uint32_t counts[6] = {32, 1, 63, 4, 71, 16};
        std::vector<uint32_t> reference;
        for (uint32_t pos = 0; pos < 6; ++pos) {
            if (mask & (1u << pos)) reference.insert(reference.end(), counts[pos], pos);
            pref[pos + 1] = reference.size();
        }
        for (uint32_t batch : {4u, 32u}) {
            uint32_t cursor = 0;
            for (uint32_t start = 0; start < pref[6]; start += batch) {
                const uint32_t end = std::min(start + batch, pref[6]);
                CHECK(cursor <= reference[start]);
                const bool single = end <= pref[cursor + 1];
                for (uint32_t row = start; row < end; ++row) {
                    const auto pos = single ? cursor : payload_send_pos(pref, 6, row);
                    CHECK(pos == reference[row]);
                    if (row + 1 == end) cursor = next_send_pos(pos, end, pref[pos + 1]);
                }
            }
        }
    }
    std::printf("[PASS] test_mte_send_cursor\n");
}

void test_weight_round_send_order() {
    constexpr uint32_t order[3][6] = {{0, 1, 2, 3, 4, 5}, {1, 2, 0, 4, 5, 3}, {2, 0, 1, 5, 3, 4}};
    for (uint32_t src = 0; src < 64; ++src) {
        for (uint32_t L = 1; L <= kFastWqeMaxLocalExperts; ++L) {
            const auto shift = expert_send_shift(src, L);
            CHECK(shift == 0u);
            for (uint32_t pos = 0; pos < L; ++pos) {
                const auto e = send_pos_to_expert(pos, shift, L);
                CHECK(e == consumption_wave_expert(pos, L) && e == pos);
                CHECK(expert_to_send_pos(e, shift, L) == pos);
            }
            for (uint32_t s = 0; s < kWeightPoolSlots; ++s) {
                for (uint32_t pos = 0; pos < L; ++pos) {
                    const auto e = send_pos_to_expert(pos, s, L);
                    CHECK(e < L && e / kWeightPoolSlots == pos / kWeightPoolSlots);
                    CHECK(expert_to_send_pos(e, s, L) == pos);
                    if (L == 6) CHECK(e == order[s][pos]);
                    if (pos >= L - L % kWeightPoolSlots) CHECK(e == pos);
                }
            }
        }
    }

    // Exercise nonuniform prefixes, empty experts, remote rows across Ready batches
    // and both receiver paths. B=1 forces weight chains, B=16 allows all owners.
    for (uint32_t slots : {1u, 16u}) {
        for (bool arrival : {false, true}) {
            auto cl = build_cluster(4, 24, 0, {65, 65, 65, 65}, 65, 6, 1024, 512, slots, 6, 91, 0, false);
            for (auto& rank : cl.ranks) {
                for (uint32_t t = 0; t < 65; ++t) {
                    const uint32_t dst = (rank->cfg.shape.rank + 1 + t % 3) % 4;
                    for (uint32_t e = 0; e < 6; ++e) {
                        const uint32_t i = t * 6 + e;
                        rank->topk_idx[i] = t % 7 < e || (dst == 0 && e == 1) ? -1 : int64_t(dst * 6 + e);
                        rank->topk_weights[i] = (e + 1) / 8.0f;
                    }
                }
            }
            auto consumers = arrival ? run_cluster_dispatch<ArrivalHostIO>(cl, 20, true)
                                     : run_cluster_dispatch(cl, 20, true);
            verify_cluster_outputs(cl, consumers, {});
        }
    }
    std::printf("[PASS] test_weight_round_send_order\n");
}

void test_seeded_route_reuse() {
    std::mt19937 rng(20261221);
    auto cl = build_cluster(4, 16, 1, {65, 65, 65, 65}, 65, 6, 1024, 512, 2, 4, 81, 0, false);
    for (uint32_t round = 0; round < 8; ++round) {
        cl.delay_remote_delivery = round % 2;
        for (auto& rank : cl.ranks) {
            auto& cfg = rank->cfg;
            cfg.epoch = 81 + 3 * round;
            cfg.shape.num_tokens = cfg.shape.rank == round % 4 ? 0 : 1 + rng() % 65;
            zero_local_signals_host(rank->ws_ptr(), cfg.regions);
            for (uint32_t i = 0; i < 6 * cfg.shape.num_tokens; ++i) {
                rank->topk_idx[i] = rng() % 7 == 0 ? -1 : int64_t(rng() % (round == 0 ? 1 : 16));
                rank->topk_weights[i] = float(rng() % 32) / 32.0f;
            }
        }
        auto consumers = run_cluster_dispatch(cl, 1 + rng() % 80, true);
        verify_cluster_outputs(cl, consumers, {});
    }
    std::printf("[PASS] test_seeded_route_reuse\n");
}

void test_split32_routes() {
    for (uint32_t ranks = 0; ranks <= 72u; ++ranks) {
        CHECK(is_split32_supported_ranks(ranks) == (ranks >= 8u && ranks <= 64u && ranks % 8u == 0u));
    }
    for (uint32_t ranks = 8; ranks <= 64; ranks += 8) {
        for (auto mode : {SendOrderMode::kFlat, SendOrderMode::kHalf16OutFmFirst, SendOrderMode::kHalf16InFirst}) {
            for (uint32_t experts : {6u, 12u, 14u, 15u, 16u}) {
                uint32_t rx_two[kSplit32Ranks][kFastWqeMaxLocalExperts]{};
                for (uint32_t r = 0; r < ranks; ++r) {
                    Split32TxStaticTable tables[kSplit32TxWorkers];
                    populate_split32_tx_static_tables(tables, mode, ranks, experts, r);
                    uint32_t total = 0;
                    for (const auto& table : tables) {
                        const auto groups = (mode == SendOrderMode::kFlat ? 2u : 4u) * experts;
                        const auto count = table.group_span[groups * 2u - 1u];
                        CHECK(count <= kSplit32MaxBuckets);
                        total += count;
                    }
                    CHECK(total == (ranks - 1u) * experts);
                    for (uint32_t e = 0; e < experts; ++e) {
                        uint32_t fm = 0, two = 0;
                        for (uint32_t peer = 0; peer < ranks; ++peer) {
                            if (peer == r) continue;
                            const auto t = split32_route_target(mode, r, peer, e, ranks, experts);
                            CHECK(t.worker < kSplit32TxWorkers && t.sq_slot < 2u);
                            CHECK(t.is_fm == same_node_8p(r, peer));
                            const auto& table = tables[t.worker];
                            const uint32_t bucket = table.own_map[peer * experts + e];
                            const uint32_t g = ((2u * t.phase + t.sq_slot) * experts + e) * 2u;
                            CHECK(table.group_span[g] <= bucket && bucket < table.group_span[g + 1u]);
                            const auto& b = table.bucket_info[bucket];
                            CHECK(b.peer == peer && b.e_local == e && b.phase == t.phase && b.sq_slot == t.sq_slot);
                            if (t.is_fm) {
                                CHECK(t.phase == 0u && t.sq_slot == 1u);
                                CHECK(t.worker == 8u + ((peer + 8u - r) % 8u) - 1u);
                                ++fm;
                            } else {
                                CHECK(t.phase == peer_send_phase(mode, r, peer));
                                if (t.sq_slot) {
                                    CHECK(t.worker < 8u);
                                    ++rx_two[peer][e];
                                    ++two;
                                }
                            }
                        }
                        CHECK(fm == 7u && two == (ranks - 8u) / 4u);
                    }
                }
                for (uint32_t r = 0; r < ranks; ++r)
                    for (uint32_t e = 0; e < experts; ++e) CHECK(rx_two[r][e] == (ranks - 8u) / 4u);
            }
        }
    }
    std::puts("[PASS] test_split32_routes");
}

void test_shared_qp_plan() {
    for (uint32_t nodes = 1; nodes <= 8; ++nodes) {
        for (bool fused : {false, true}) {
            for (std::string_view mode : {"auto", "mixed", "six"}) {
                const auto q = pooled_full5::qp_plan(mode, fused, nodes, fused ? 32 : 16, fused ? 16 : 8);
                const bool mixed = mode == "mixed" || (mode == "auto" && (fused || nodes > 1u));
                CHECK(q.six_port_qps + q.two_port_qps == 32u);
                CHECK(q.two_port_qps == (mixed ? (fused ? 8u : 6u) : 0u));
                CHECK(q.d_six + q.d_two == (fused ? 24u : 16u));
                CHECK(q.c_six + q.c_two == (fused ? 16u : 8u));
                CHECK(q.d_two == (mixed ? (fused ? 8u : 4u) : 0u));
                CHECK(q.c_two == (mixed ? (fused ? 4u : 2u) : 0u));
            }
        }
    }
    std::puts("[PASS] test_shared_qp_plan");
}

void test_split32_half16_and_16_8_7_balance() {
    constexpr uint32_t R = 64u;
    constexpr uint32_t L = 6u;

    // 1. Verify Group 0 = {0..15} U {32..47} and Group 1 = {16..31} U {48..63}.
    uint32_t g0_cnt = 0u, g1_cnt = 0u;
    for (uint32_t r = 0u; r < R; ++r) {
        const uint32_t g = half16_group(r);
        const bool expected_g0 = (r < 16u) || (r >= 32u && r < 48u);
        CHECK((g == 0u) == expected_g0);
        if (g == 0u) ++g0_cnt;
        else ++g1_cnt;
    }
    CHECK(g0_cnt == 32u && g1_cnt == 32u);

    // 2. Verify Option A (out_fm_first) & Option B (in_first) peer counts + exact 3:1 TX/RX + per-QP balance.
    for (SendOrderMode mode : {SendOrderMode::kFlat, SendOrderMode::kHalf16OutFmFirst, SendOrderMode::kHalf16InFirst}) {
        // Track RX 6-port vs 2-port counts per (target_peer, e_local) across all 64 senders.
        uint32_t rx_six[R][L]{};
        uint32_t rx_two[R][L]{};
        uint32_t rx_fm[R][L]{};

        for (uint32_t r = 0u; r < R; ++r) {
            uint32_t p0_peers = 0u, p1_peers = 0u;
            uint32_t p0_fm = 0u, p0_intra = 0u, p0_inter = 0u;
            uint32_t p1_intra = 0u, p1_inter = 0u;
            for (uint32_t p = 0u; p < R; ++p) {
                if (p == r) continue;
                const uint32_t ph = peer_send_phase(mode, r, p);
                if (ph == 0u) {
                    ++p0_peers;
                    if (same_node_8p(r, p)) ++p0_fm;
                    else if (same_cabinet_32p(r, p)) ++p0_intra;
                    else ++p0_inter;
                } else {
                    ++p1_peers;
                    CHECK(!same_node_8p(r, p));
                    if (same_cabinet_32p(r, p)) ++p1_intra;
                    else ++p1_inter;
                }
            }
            if (mode == SendOrderMode::kFlat) {
                CHECK(p0_peers == 63u && p1_peers == 0u);
            } else if (mode == SendOrderMode::kHalf16OutFmFirst) {
                // Option A: Phase 0 = 7 FM + 16 intra + 16 inter = 39; Phase 1 = 8 intra + 16 inter = 24.
                CHECK(p0_peers == 39u && p0_fm == 7u && p0_intra == 16u && p0_inter == 16u);
                CHECK(p1_peers == 24u && p1_intra == 8u && p1_inter == 16u);
            } else {
                // Option B: Phase 0 = 7 FM + 8 intra + 16 inter = 31; Phase 1 = 16 intra + 16 inter = 32.
                CHECK(p0_peers == 31u && p0_fm == 7u && p0_intra == 8u && p0_inter == 16u);
                CHECK(p1_peers == 32u && p1_intra == 16u && p1_inter == 16u);
            }

            // Per-expert and per-phase exact 3:1 balance + 31-SQ load balance.
            uint32_t qp_tasks[2][kSplit32NumSqs]{};
            for (uint32_t el = 0u; el < L; ++el) {
                uint32_t tx_six[2]{}, tx_two[2]{}, tx_fm_cnt[2]{};
                for (uint32_t p = 0u; p < R; ++p) {
                    if (p == r) continue;
                    const auto tgt = split32_route_target(mode, r, p, el);
                    CHECK(tgt.worker < kSplit32TxWorkers);
                    CHECK(tgt.sq_slot < kSplit32MaxSqsPerTx);
                    CHECK(!(tgt.worker == 15u && tgt.sq_slot == 1u));
                    const uint32_t sq_idx = static_cast<uint32_t>(tgt.worker) * kSplit32MaxSqsPerTx + tgt.sq_slot;
                    CHECK(sq_idx < kSplit32NumSqs);
                    ++qp_tasks[tgt.phase][sq_idx];
                    if (tgt.is_fm) {
                        CHECK(tgt.phase == 0u && tgt.worker >= 8u && tgt.worker <= 14u && tgt.sq_slot == 1u);
                        ++tx_fm_cnt[tgt.phase];
                        ++rx_fm[p][el];
                    } else if (tgt.sq_slot == 0u) {
                        ++tx_six[tgt.phase];
                        ++rx_six[p][el];
                    } else {
                        CHECK(tgt.worker < 8u && tgt.sq_slot == 1u);
                        ++tx_two[tgt.phase];
                        ++rx_two[p][el];
                    }
                }
                // Exact 3:1 CLOS ratio on EVERY SINGLE EXPERT in EVERY SINGLE PHASE!
                CHECK(tx_six[0] == 3u * tx_two[0]);
                CHECK(tx_fm_cnt[0] == 7u);
                if (mode != SendOrderMode::kFlat) {
                    CHECK(tx_six[1] == 3u * tx_two[1]);
                    CHECK(tx_fm_cnt[1] == 0u);
                }
            }

            // Verify balanced 16+8+7 per-QP balance across all 6 experts in Phase 0 and Phase 1.
            if (mode == SendOrderMode::kHalf16OutFmFirst) {
                for (uint32_t w = 0u; w < 16u; ++w) {
                    // Every worker's sq0 is a 6-port CLOS SQ (intra: w in 0..3,8..11; inter: w in 4..7,12..15).
                    CHECK(qp_tasks[0][w * 2u + 0u] == 9u);
                    const bool is_intra6 = (w < 4u) || (w >= 8u && w < 12u);
                    if (is_intra6) {
                        CHECK(qp_tasks[1][w * 2u + 0u] >= 4u && qp_tasks[1][w * 2u + 0u] <= 5u);
                    } else {
                        CHECK(qp_tasks[1][w * 2u + 0u] == 9u);
                    }
                }
                for (uint32_t w = 8u; w < 15u; ++w) {
                    CHECK(qp_tasks[0][w * 2u + 1u] == L);   // FM: exact L tasks!
                }
            }
        }

        // Verify exact 3:1 RX symmetry on EVERY rank and EVERY expert (zero 2-port RX incast!).
        for (uint32_t p = 0u; p < R; ++p) {
            for (uint32_t el = 0u; el < L; ++el) {
                CHECK(rx_fm[p][el] == 7u);
                CHECK(rx_six[p][el] == 42u);  // 56 * 3/4 = 42 exact!
                CHECK(rx_two[p][el] == 14u);  // 56 * 1/4 = 14 exact!
            }
        }
    }

    // 3. Verify 64-bit count-in-Ready packing/unpacking & 64B-stride expert-indexed inbox layout.
    {
        const uint64_t r0 = pack_expert_ready_64(7u, 0u, true);
        CHECK(expert_ready_epoch(r0) == 7u && expert_ready_final(r0) && expert_ready_rows(r0) == 0u);
        const uint64_t r1 = pack_expert_ready_64(19u, 16u, false);
        CHECK(expert_ready_epoch(r1) == 19u && !expert_ready_final(r1) && expert_ready_rows(r1) == 16u);
        const uint64_t r2 = pack_expert_ready_64(42u, 512u, true);
        CHECK(expert_ready_epoch(r2) == 42u && expert_ready_final(r2) && expert_ready_rows(r2) == 512u);
        if constexpr (kSplit32PackedInbox != 0u) {
            const uint64_t r3 = pack_expert_ready_64(99u, 377u, true, 645u);
            CHECK(expert_ready_epoch(r3) == 99u && expert_ready_final(r3) &&
                  expert_ready_rows(r3) == 377u && expert_ready_base(r3) == 645u);
            const uint64_t r4 = pack_expert_ready_64(100u, 1024u, false, 32767u);
            CHECK(expert_ready_epoch(r4) == 100u && !expert_ready_final(r4) &&
                  expert_ready_rows(r4) == 1024u && expert_ready_base(r4) == 32767u);
        }

        ShapeConfig s{};
        s.num_ranks = 64u;
        s.rank = 0u;
        s.num_experts = 384u;
        s.num_shared_experts = 1u;
        s.num_tokens = 1024u;
        s.num_max_tokens_per_rank = 1024u;
        s.num_topk = 6u;
        s.hidden = 5120u;
        s.intermediate_hidden = 2304u;
        s.num_block_slots = 64u;

        const auto layout = compute_private_layout(
            s, false, 0u, 0u, 0u, kDefaultPayloadBatchRows, 0u, kMaxAIVCores, /*split32_mode=*/true);
        CHECK(layout.ok && layout.split32_mode);
        if constexpr (kSplit32PackedInbox != 0u) {
            CHECK(layout.src_slot_cap == kSplit32PackedCapPerSrc && layout.recv_slot_cap == kSplit32PackedCapPerSrc);
            CHECK(layout.recv_payload_rows_per_src == kSplit32PackedCapPerSrc);
            const uint64_t expected_max = static_cast<uint64_t>(kSplit32PackedCapPerSrc) * 64ull * 5400ull + (1ull << 20);
            CHECK(layout.recv_inbox_total_bytes < expected_max);
        } else {
            CHECK(layout.src_slot_cap == 512u && layout.recv_slot_cap == 512u);
            CHECK(layout.recv_payload_rows_per_src == 3072u);
            CHECK(layout.recv_inbox_total_bytes < (1200ull << 20));  // ~992..998 MiB << 2 GiB
        }
        CHECK(layout.phase0_done_off > 0u && layout.ready_val_src_off > layout.phase0_done_off);
        CHECK(split32_sf_meta_off_bytes(160u) == 160u);
        CHECK(split32_sf_meta_stride_bytes(160u) == 192u);
        CHECK(split32_sf_meta_off_bytes(4u) == 8u);
        CHECK(split32_sf_meta_stride_bytes(4u) == 32u);
        const uint64_t rows_per_src = layout.recv_payload_rows_per_src;
        if constexpr (kSplit32WqeMode == 1u) {
            CHECK(layout.inbox_sf_off == layout.inbox_payload_off + s.hidden);
        } else if constexpr (kSplit32WqeMode >= 2u) {
            CHECK(layout.inbox_sf_off >= layout.inbox_payload_off + 64ull * rows_per_src * s.hidden);
            CHECK(layout.inbox_chunk_ready_off >= layout.inbox_sf_off + 64ull * rows_per_src * 192ull);
        }

        // Validate 31-SQ Split32 RunConfig acceptance & rejection of bad configs.
        RunConfig run{};
        run.protocol_version = kProtocolVersion;
        run.epoch = 7u;
        run.shape = s;
        run.flags = kFlagSplit32Core16Tx16Rx | kFlagTileXRFastWqe |
                    encode_send_order_flags(SendOrderMode::kHalf16OutFmFirst);
        CHECK(is_split32_16tx16rx(run));
        CHECK(send_order_mode(run) == SendOrderMode::kHalf16OutFmFirst);
        CHECK(is_rank_cq_sync_enabled(run));
        run.flags |= kFlagDisableRankCqSync;
        CHECK(!is_rank_cq_sync_enabled(run));
        run.flags &= ~kFlagDisableRankCqSync;

        run.pool_map = make_pool_map(1u, 32u, 1u, 1u, 1u);
        const PoolPrivateSizes priv = recommended_dispatch_private_sizes(
            s, false, 0u, 0u, 0u, kDefaultPayloadBatchRows, 0u, kMaxAIVCores, true);
        CHECK(build_region_table(s, priv, run.regions));
        run.workspace_base = 0x100000000ull;
        run.workspace_bytes = run.regions.total_bytes;
        const uint64_t sym_bytes = run.regions.total_bytes + 0x2000000ull;
        run.input_x = run.workspace_base + run.regions.total_bytes;
        run.input_x_sf = run.input_x + 0x1000000ull;
        run.topk_idx = 0x200000000ull;
        run.topk_weights = 0x210000000ull;
        run.w4_l1 = 0x220000000ull;
        run.w4_l2 = 0x230000000ull;
        run.wsf_l1 = 0x240000000ull;
        run.wsf_l2 = 0x250000000ull;
        run.shared_w1 = 0x260000000ull;
        run.shared_wsf1 = 0x270000000ull;
        run.shared_w2 = 0x280000000ull;
        run.shared_wsf2 = 0x290000000ull;

        std::vector<CommChannelDesc> chs;
        for (uint32_t idx = 0u; idx < kSplit32NumSqs; ++idx) {
            CommChannelDesc c{};
            c.owner_pool = static_cast<uint32_t>(PoolId::kD);
            c.backend = static_cast<uint32_t>(CommBackend::kTileXrUrma);
            c.direction = static_cast<uint32_t>(CommDirection::kDispatchInput);
            c.peer_rank = (idx % 63u) + 1u;
            c.owner_worker_id = idx / kSplit32MaxSqsPerTx;
            c.device_id = 0u;
            c.domain_id = (c.owner_worker_id >= 8u && (idx & 1u) == 1u) ? 1u : 0u;
            c.physical_sq_id = idx;
            c.physical_cq_id = idx;
            c.queue_depth = 512u;
            c.channel_handle = 0x300000000ull + idx * 128u;
            c.local_reg_base = run.workspace_base;
            c.local_reg_bytes = sym_bytes;
            c.local_src_offset = 0u;
            c.local_src_bytes = sym_bytes;
            c.remote_reg_base = 0x400000000ull;
            c.remote_reg_bytes = sym_bytes;
            c.remote_active_offset = run.regions.d_recv_inbox.offset;
            c.remote_active_bytes = run.regions.d_recv_inbox.bytes;
            c.explicit_payload_base = 1u;
            chs.push_back(c);
        }
        for (uint32_t p = 1u; p < R; ++p) {
            CommChannelDesc ac{};
            ac.owner_pool = static_cast<uint32_t>(PoolId::kC);
            ac.backend = static_cast<uint32_t>(CommBackend::kMte);
            ac.direction = static_cast<uint32_t>(CommDirection::kAbortControl);
            ac.peer_rank = p;
            ac.owner_worker_id = 0u;
            ac.remote_reg_base = 0x400000000ull;
            ac.remote_reg_bytes = sym_bytes;
            ac.remote_ctrl_offset = run.regions.peer_abort.offset;
            ac.remote_ctrl_bytes = run.regions.peer_abort.bytes;
            ac.explicit_payload_base = 1u;
            chs.push_back(ac);
        }
        run.comm_channels_ptr = reinterpret_cast<uint64_t>(chs.data());
        run.num_comm_channels = static_cast<uint32_t>(chs.size());
        validate_dispatch_config(run, true);

        // Must reject wrong pool_size (e.g., 16 instead of 32)
        RunConfig bad = run;
        bad.pool_map = make_pool_map(1u, 16u, 1u, 1u, 1u);
        bool threw = false;
        try { validate_dispatch_config(bad, true); } catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw);
    }

    std::printf("[PASS] test_split32_half16_and_16_8_7_balance\n");
}

void test_host_cached_dispatch_layout() {
    ShapeConfig s{};
    s.num_ranks = 64u;
    s.rank = 3u;
    s.num_experts = 384u;
    s.num_shared_experts = 1u;
    s.num_tokens = 1024u;
    s.num_max_tokens_per_rank = 1024u;
    s.num_topk = 6u;
    s.hidden = 5120u;
    s.intermediate_hidden = 2304u;
    s.num_block_slots = 76u;

    for (bool split32 : {false, true}) {
        HostCachedDispatchLayout cached{};
        CHECK(populate_host_dispatch_layout(
            cached, s, false, 0u, 0u, 0u, kDefaultPayloadBatchRows, 0u, kMaxAIVCores, split32));
        CHECK(cached.layout.host_layout_off == kDispatchHostLayoutFixedOff);

        // Multi-round reuse across arbitrary per-round num_tokens <= num_max_tokens_per_rank
        for (uint32_t t_round : {0u, 1u, 128u, 512u, 1024u}) {
            ShapeConfig sr = s;
            sr.num_tokens = t_round;
            CHECK(host_dispatch_layout_matches_ptr(
                &cached, sr, false, 0u, 0u, 0u, kDefaultPayloadBatchRows, 0u, 32u, split32));
            DispatchPrivateLayout copied{};
            copy_dispatch_private_layout_from(copied, &cached.layout);
            const auto expected = compute_private_layout(
                sr, false, 0u, 0u, 0u, kDefaultPayloadBatchRows, 0u, 32u, split32);
            CHECK(std::memcmp(&copied, &expected, sizeof(DispatchPrivateLayout)) == 0);
        }

        // Mismatch checks must safely fall back
        ShapeConfig bad_t = s;
        bad_t.num_tokens = 1025u;
        CHECK(!host_dispatch_layout_matches_ptr(
            &cached, bad_t, false, 0u, 0u, 0u, kDefaultPayloadBatchRows, 0u, 32u, split32));
        CHECK(!host_dispatch_layout_matches_ptr(
            &cached, s, false, 0u, 0u, 0u, kDefaultPayloadBatchRows, 0u, 32u, !split32));
        CHECK(!host_dispatch_layout_matches_ptr(
            &cached, s, true, 0u, 0u, 0u, kDefaultPayloadBatchRows, 0u, 32u, split32));
        CHECK(!host_dispatch_layout_matches_ptr(
            &cached, s, false, 0u, 0u, 0u, kDefaultPayloadBatchRows, kDefaultTraceLaneCapacity, 32u, split32));
    }
    std::printf("[PASS] test_host_cached_dispatch_layout\n");
}

}  // namespace

int main() {
    test_common_acceptance_example();
    test_duplicate_expert_and_skip_neg1();
    test_compact_return_id_and_p32();
    test_129_rows_tail_and_b1_hold_free();
    test_shared_zero_copy_f1_and_f2();
    test_zero_tokens_remote_and_all_empty();
    test_multirank_concurrency_and_deadlock_freedom();
    test_multi_round_reuse_and_cumulative_stats();
    test_errors_aborts_and_config_validation();
    test_dispatch_trace_send_recv_and_zero_overhead();
    test_16_and_32_rank_topologies();
    test_arrival_before_slow_count();
    test_mte_pure_write_multiround_and_trace();
    test_batch_protocol();
    test_fast_wqe_bit_layout_and_channel_abi();
    test_ep64_inbox_layout();
    test_ep64_auto_channels();
    test_zero_copy_sf_wqe();
    test_skew_capacity_abort();
    test_weight_round_send_order();
    test_mte_send_cursor();
    test_seeded_route_reuse();
    test_split32_routes();
    test_shared_qp_plan();
    test_split32_half16_and_16_8_7_balance();
    test_host_cached_dispatch_layout();
    std::printf("ALL MegaMoE v2 Dispatch host tests PASSED.\n");
    return 0;
}
