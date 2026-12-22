#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// Each Send worker owns a peer-indexed C-private slice. Data and abort
// indices share one entry per peer. Self never needs a channel.
#include <deep_gemm/megamoe_pooled/combine/config.hpp>

namespace deep_gemm::megamoe_pooled::combine {
// Give each CQ its own budget so a busy data queue cannot starve Abort.
inline constexpr uint32_t kCqPollBudget = 8u;
template <class Queue>
__aicore__ inline uint32_t poll_completions(Queue& queue, uint32_t budget = kCqPollBudget) {
    uint32_t retired = 0, attempts = 0;
    for (; attempts < budget; ++attempts) {
        if (!queue.can_poll()) break;
        if (!queue.poll_one()) { ++attempts; break; }
        ++retired;
    }
    if (retired) queue.commit_poll();
    return attempts;
}

template <class MemOps>
struct PeerChannels {
    const RunConfig& run;
    uint32_t worker;
    __gm__ PeerChannelIndex* entries = nullptr;

    __aicore__ PeerChannels(const RunConfig& r, uint32_t id, const PrivateLayout& p)
        : run(r), worker(id) {
        if (id < groups(r.pool_map.pool_size[static_cast<uint32_t>(PoolId::kC)]).send)
            entries = region_ptr<PeerChannelIndex>(r.workspace_base, r.regions.c_private_progress,
                p.peer_channels + uint64_t{id} * p.peer_channel_stride);
    }

    // Host launch validation establishes unique channels, valid peer ids and
    // coverage. Reduce-only AIVs have no index storage and do not scan the table.
    __aicore__ void initialize() {
        if (!entries) return;
        const auto* stamp = entries + run.shape.rank;
        if (MemOps::load32(&stamp->data) == run.epoch &&
            MemOps::load32(&stamp->abort) == run.num_comm_channels) return;
        build();
    }
    __aicore__ void build() {
        for (uint32_t peer = 0; peer < run.shape.num_ranks; ++peer) {
            MemOps::store32(&entries[peer].data, kNone);
            MemOps::store32(&entries[peer].data2, kNone);
            MemOps::store32(&entries[peer].abort, kNone);
            MemOps::store32(&entries[peer].flags, 0u);
        }
        const uint32_t senders = groups(run.pool_map.pool_size[static_cast<uint32_t>(PoolId::kC)]).send;
        const uint32_t self_rank = run.shape.rank;
        const uint32_t self_node = self_rank / kLocalNodeRanks;
        const uint32_t w1_fm_peer = fullmesh_peer_for_worker(self_rank, 1u, senders, run.shape.num_ranks);
        uint32_t w1_local_qps = 0u;
        bool w1_fm_qp = false;
        bool has_dual_qp = false;
        auto* channels = reinterpret_cast<__gm__ const CommChannelDesc*>(run.comm_channels_ptr);
        for (uint32_t i = 0; i < run.num_comm_channels; ++i) {
            const auto* c = channels + i;
            if (MemOps::load32(&c->owner_pool) != static_cast<uint32_t>(PoolId::kC)) continue;
            const uint32_t owner = MemOps::load32(&c->owner_worker_id);
            const uint32_t peer = MemOps::load32(&c->peer_rank);
            if (peer == self_rank) continue;
            const uint32_t direction = MemOps::load32(&c->direction);
            if (w1_fm_peer != kNone && owner == 1u &&
                direction == static_cast<uint32_t>(CommDirection::kCombineReturn) &&
                peer / kLocalNodeRanks == self_node) {
                const uint32_t backend = MemOps::load32(&c->backend);
                if (backend == static_cast<uint32_t>(CommBackend::kUrma) ||
                    backend == static_cast<uint32_t>(CommBackend::kTileXrUrma)) {
                    ++w1_local_qps;
                    if (peer == w1_fm_peer) w1_fm_qp = true;
                }
            }
            if (owner != worker) continue;
            if (direction == static_cast<uint32_t>(CommDirection::kCombineReturn)) {
                if (MemOps::load32(&entries[peer].data) == kNone) {
                    MemOps::store32(&entries[peer].data, i);
                } else if (MemOps::load32(&entries[peer].data2) == kNone) {
                    MemOps::store32(&entries[peer].data2, i);
                    has_dual_qp = true;
                }
            } else if (worker == 0u && direction == static_cast<uint32_t>(CommDirection::kAbortControl)) {
                MemOps::store32(&entries[peer].abort, i);
            }
        }
        uint32_t mode_flags = 0u;
        if (w1_local_qps == 1u && w1_fm_qp) mode_flags |= kPeerFlagFullmesh;
        if (has_dual_qp) mode_flags |= kPeerFlagDualQp;
        MemOps::store32(&entries[self_rank].flags, mode_flags);
        MemOps::barrier_ddr();
    }

    __aicore__ uint32_t mode_flags() const {
        return entries ? MemOps::load32(&entries[run.shape.rank].flags) : 0u;
    }
    __aicore__ bool uses_fullmesh() const { return (mode_flags() & kPeerFlagFullmesh) != 0u; }
    __aicore__ bool uses_dual_qp() const { return (mode_flags() & kPeerFlagDualQp) != 0u; }

    __aicore__ __gm__ const CommChannelDesc* get(uint32_t peer, bool abort) const {
        if (!entries || peer >= run.shape.num_ranks || peer == run.shape.rank) return nullptr;
        const uint32_t index = MemOps::load32(abort ? &entries[peer].abort : &entries[peer].data);
        if (index >= run.num_comm_channels) return nullptr;
        return reinterpret_cast<__gm__ const CommChannelDesc*>(run.comm_channels_ptr) + index;
    }
    __aicore__ __gm__ const CommChannelDesc* get_secondary(uint32_t peer) const {
        if (!entries || peer >= run.shape.num_ranks || peer == run.shape.rank) return nullptr;
        const uint32_t index = MemOps::load32(&entries[peer].data2);
        if (index >= run.num_comm_channels) return nullptr;
        return reinterpret_cast<__gm__ const CommChannelDesc*>(run.comm_channels_ptr) + index;
    }
};

#ifndef __CCE__
// Optional after validate(), before uploading the workspace and replacing the
// Host table pointer with a device address. The same indices must be uploaded.
inline void prepare_host_channels(const RunConfig& validated, void* image) {
    struct HostOps {
        static uint32_t load32(const uint32_t* ptr) { return *ptr; }
        static void store32(uint32_t* ptr, uint32_t value) { *ptr = value; }
        static void barrier_ddr() {}
    };
    RunConfig run = validated;
    run.workspace_base = reinterpret_cast<uintptr_t>(image);
    const uint32_t n = run.pool_map.pool_size[static_cast<uint32_t>(PoolId::kC)];
    const auto p = private_layout(run.shape.num_block_slots, n, run.shape.num_ranks);
    if (!image || !p.bytes || run.regions.c_private_progress.bytes < p.bytes)
        throw std::invalid_argument("Combine channel index image");
    for (uint32_t i = 0; i < groups(n).send; ++i) {
        PeerChannels<HostOps> channels(run, i, p);
        channels.build();
        const uint32_t mode_flags = channels.entries[run.shape.rank].flags;
        channels.entries[run.shape.rank] = {run.epoch, 0u, run.num_comm_channels, mode_flags};
    }
}
#endif
}  // namespace deep_gemm::megamoe_pooled::combine
