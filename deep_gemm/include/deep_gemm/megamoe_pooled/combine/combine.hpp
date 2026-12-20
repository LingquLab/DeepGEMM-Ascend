#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// A5 implementation of the standard v2 C-pool entry. The common entry/Host
// initializes private state and completes writable/retired rank handshakes.
#include <deep_gemm/megamoe_pooled/combine/engine.hpp>
#include <deep_gemm/megamoe_pooled/combine/channels.hpp>
#ifdef __CCE__
#include <deep_gemm/megamoe_pooled/combine/reduce.hpp>

namespace deep_gemm::megamoe_pooled::combine {
template <typename Out, bool RMS>
struct DeviceIO {
    const RunConfig& run;
    uint32_t id;
    PrivateLayout p;
    PeerChannels<DeviceMemOps> peer_channels;
    Queue data{0u}, control{2048u};
    MteRowOps mte_ops;
    SegmentMte<MteRowOps> mte;
    bool async_mte;
    Reducer<Out, RMS> reducer;
    uint32_t configuration_error = 0;

    __aicore__ DeviceIO(const RunConfig& r, uint32_t worker, uint32_t size)
        : run(r), id(worker), p(private_layout(r.shape.num_block_slots, size, r.shape.num_ranks)),
          peer_channels(r, worker, p), mte_ops(r.shape.hidden), mte(mte_ops),
          async_mte(size > 1u), reducer(r) { peer_channels.initialize(); }

    __aicore__ uint32_t load(const RegionEntry& region, uint64_t index = 0) const {
        const uint32_t value = DeviceMemOps::load32(signal_ptr(run.workspace_base, region, index));
        DeviceMemOps::barrier_ddr();
        return value;
    }
    __aicore__ void store(const RegionEntry& region, uint64_t index, uint32_t value) {
        release_signal_scalar(signal_ptr(run.workspace_base, region, index), value);
    }
    __aicore__ uint32_t private_load(uint64_t index) const { return load(run.regions.c_private_progress, index); }
    __aicore__ void private_store(uint64_t index, uint32_t value) { store(run.regions.c_private_progress, index, value); }
    __aicore__ uint32_t nblocks() const { return load(run.regions.nblocks); }
    __aicore__ bool stopped() const { return poll_any_stop(run); }

    __aicore__ BlockDesc block(uint32_t s) const {
        auto* b = block_desc_ptr(run.workspace_base + run.regions.block_desc.offset, s);
        return {DeviceMemOps::load32(&b->epoch), DeviceMemOps::load32(&b->b),
            DeviceMemOps::load32(&b->kind), DeviceMemOps::load32(&b->expert),
            DeviceMemOps::load32(&b->first), DeviceMemOps::load32(&b->valid)};
    }
    __aicore__ RowDesc row(uint32_t s, uint32_t m) const {
        auto* r = row_desc_ptr(run.workspace_base, run.regions, s, m);
        return {DeviceMemOps::load32(&r->src_rank), DeviceMemOps::load32(&r->token),
            DeviceMemOps::load32(&r->topk_pos), DeviceMemOps::load32(&r->return_id), 0.f};
    }
    __aicore__ __gm__ SlotTask* task_ptr(uint32_t s, uint32_t worker) const {
        const auto g = groups(run.pool_map.pool_size[static_cast<uint32_t>(PoolId::kC)]);
        return region_ptr<SlotTask>(run.workspace_base, run.regions.c_private_progress,
            p.tasks + (uint64_t{s} * g.send + worker) * sizeof(SlotTask));
    }
    __aicore__ SlotTask task(uint32_t s, uint32_t worker) const {
        auto* t = task_ptr(s, worker);
        return {DeviceMemOps::load32(&t->generation), DeviceMemOps::load32(&t->next),
            DeviceMemOps::load32(&t->end), DeviceMemOps::load32(&t->reserved),
            DeviceMemOps::load64(&t->completion)};
    }
    __aicore__ void set_task(uint32_t s, uint32_t worker, const SlotTask& t) {
        auto* dest = task_ptr(s, worker);
        DeviceMemOps::store32(&dest->generation, t.generation);
        DeviceMemOps::store32(&dest->next, t.next);
        DeviceMemOps::store32(&dest->end, t.end);
        DeviceMemOps::store32(&dest->reserved, t.reserved);
        DeviceMemOps::store64(&dest->completion, t.completion);
    }
    __aicore__ ErrorRecord error(uint32_t worker) const {
        auto* src = region_ptr<ErrorRecord>(run.workspace_base, run.regions.c_private_progress,
            (p.errors + worker) * kSignalStrideBytes);
        const uint32_t epoch = DeviceMemOps::load32(&src->epoch);
        if (epoch != run.epoch) return {};
        DeviceMemOps::barrier_ddr();
        return {epoch, DeviceMemOps::load32(&src->code), DeviceMemOps::load32(&src->object_kind),
            DeviceMemOps::load32(&src->object_id), DeviceMemOps::load32(&src->expected),
            DeviceMemOps::load32(&src->observed), DeviceMemOps::load32(&src->origin_rank),
            DeviceMemOps::load32(&src->origin_pool)};
    }
    __aicore__ void record_error(const ErrorRecord& e) {
        auto* dest = region_ptr<ErrorRecord>(run.workspace_base, run.regions.c_private_progress,
            (p.errors + id) * kSignalStrideBytes);
        if (DeviceMemOps::load32(&dest->epoch) == run.epoch) return;
        DeviceMemOps::store32(&dest->code, e.code);
        DeviceMemOps::store32(&dest->object_kind, e.object_kind);
        DeviceMemOps::store32(&dest->object_id, e.object_id);
        DeviceMemOps::store32(&dest->expected, e.expected);
        DeviceMemOps::store32(&dest->observed, e.observed);
        DeviceMemOps::store32(&dest->origin_rank, e.origin_rank);
        DeviceMemOps::store32(&dest->origin_pool, e.origin_pool);
        release_signal_scalar(&dest->epoch, run.epoch);
    }
    __aicore__ void publish_error(const ErrorRecord& e) {
        publish_pool_error(run, PoolId::kC, static_cast<ErrorCode>(e.code),
            static_cast<ObjectKind>(e.object_kind), e.object_id, e.expected, e.observed);
    }
    __aicore__ void service() {
        data.flush();
        control.flush();
        poll_completions(data);
        poll_completions(control);
    }
    __aicore__ uint32_t transport_error() const {
        return configuration_error ? configuration_error : (data.error ? data.error : control.error);
    }
    __aicore__ bool completed(uint64_t goal) const { return data.retired >= goal; }
    __aicore__ bool drained() const { return mte.idle() && data.drained() && control.drained(); }
    __aicore__ void drain_mte() { mte.drain(); }
    __aicore__ void send_mte(uint64_t source, uint64_t destination, uint32_t bytes) {
        if (async_mte) mte.submit(source, destination, bytes);
        else mte_copy(source, destination, bytes);
    }

    __aicore__ __gm__ const CommChannelDesc* channel(uint32_t peer, bool abort) const {
        return peer_channels.get(peer, abort);
    }
    __aicore__ bool write(__gm__ const CommChannelDesc* c, uint64_t source,
                          uint64_t offset, uint32_t bytes, bool control_word, bool abort, uint64_t& goal) {
        uint64_t destination = 0;
        if (!c || !remote_address(*c, control_word, offset, bytes, destination)) {
            configuration_error = TileXR::TILEXR_UDMA_STATUS_INVALID; return false;
        }
        if (c->backend == static_cast<uint32_t>(CommBackend::kMte) ||
            c->backend == static_cast<uint32_t>(CommBackend::kLocalCopy)) {
            // MTE uses one 32-byte block for a control word, preserving zeros
            // in the reserved part of the isolated 128-byte signal slot.
            if (control_word && !remote_address(*c, true, offset, 32u, destination)) {
                configuration_error = TileXR::TILEXR_UDMA_STATUS_INVALID; return false;
            }
            if (control_word) mte_copy(source, destination, 32u);
            else send_mte(source, destination, bytes);
            goal = 0;
            return true;
        }
        if (!registered_source(*c, source, bytes)) {
            configuration_error = TileXR::TILEXR_UDMA_STATUS_INVALID; return false;
        }
        return abort ? control.write(*c, source, destination, bytes, goal) :
                       data.write(*c, source, destination, bytes, goal);
    }
    __aicore__ bool send(uint32_t s, uint32_t m, const RowDesc& row, bool shared, uint64_t& goal) {
        const uint64_t source = run.workspace_base + run.regions.z.offset +
            z_tile_byte_offset(s, m, 0, run.shape.hidden);
        const uint32_t bytes = run.shape.hidden * 2u;
        const uint64_t offset = uint64_t{shared ? row.token : row.return_id} * bytes;
        if (shared || row.src_rank == run.shape.rank) {
            const auto& region = shared ? run.regions.shared_out : run.regions.return_buf;
            if (!contains(region.bytes, offset, bytes)) {
                configuration_error = TileXR::TILEXR_UDMA_STATUS_INVALID; return false;
            }
            send_mte(source, run.workspace_base + region.offset + offset, bytes);
            goal = 0;
            return true;
        }
        return write(channel(row.src_rank, false), source, offset, bytes, false, false, goal);
    }
    __aicore__ bool notify(uint32_t peer, bool abort) {
        if (peer == run.shape.rank) {
            store(abort ? run.regions.peer_abort : run.regions.c_return_ctrl, run.shape.rank, run.epoch);
            return true;
        }
        uint64_t goal = 0;
        const uint64_t source = run.workspace_base + run.regions.c_send_staging.offset +
            uint64_t{id} * kSignalStrideBytes;
        return write(channel(peer, abort), source, uint64_t{run.shape.rank} * kSignalStrideBytes,
            4, true, abort, goal);
    }
    __aicore__ uint32_t expect(uint32_t t) const {
        return DeviceMemOps::load32(region_ptr<uint32_t>(run.workspace_base, run.regions.expect_mask) + t);
    }
    __aicore__ uint32_t mapping(uint32_t t, uint32_t k) const {
        return DeviceMemOps::load32(region_ptr<uint32_t>(run.workspace_base, run.regions.return_map) +
            uint64_t{t} * run.shape.num_topk + k);
    }
    __aicore__ bool reduce(uint32_t t, const uint32_t* ids, uint32_t count) { return reducer.reduce(t, ids, count); }
    __aicore__ void finish_reduce() { reducer.finish(); }
};

template <typename Out, bool RMS>
__aicore__ inline void run(const RunConfig& config, uint32_t id, uint32_t workers) {
    DeviceIO<Out, RMS> io(config, id, workers);
    Engine<DeviceIO<Out, RMS>> engine(io, id, workers);
    const uint64_t start = DeviceMemOps::now_cycle();
    uint64_t stop_at = 0;
    for (;;) {
        const auto result = engine.step();
        if (result != Progress::pending) return;
        const uint64_t elapsed = DeviceMemOps::now_cycle() - start;
        if (elapsed > kWaitCycles && !stop_at) {
            if (engine.on_wait_timeout() == Progress::complete) return;
            stop_at = elapsed;
        }
        // Bound both observer waits and abort drains. Without global
        // retirement the Host must quarantine the workspace.
        if (stop_at && elapsed - stop_at > kWaitCycles) return;
    }
}
}  // namespace deep_gemm::megamoe_pooled::combine

namespace deep_gemm::megamoe_pooled {
__aicore__ inline void run_combine_pool(const RunConfig& run, uint32_t local_id, uint32_t pool_size) {
    if (run.output_is_fp32) {
        if (run.enable_rms_norm) combine::run<float, true>(run, local_id, pool_size);
        else combine::run<float, false>(run, local_id, pool_size);
    } else {
        if (run.enable_rms_norm) combine::run<bfloat16_t, true>(run, local_id, pool_size);
        else combine::run<bfloat16_t, false>(run, local_id, pool_size);
    }
}
}  // namespace deep_gemm::megamoe_pooled
#endif
