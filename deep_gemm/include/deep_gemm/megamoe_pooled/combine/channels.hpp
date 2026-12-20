#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// Each Send worker scans the immutable communication table once into its own
// peer-indexed C-private slice. Data and abort indices share one entry per peer.
#include <deep_gemm/megamoe_pooled/combine/config.hpp>

namespace deep_gemm::megamoe_pooled::combine {
// Give each CQ its own budget so a busy data queue cannot starve Abort.
inline constexpr uint32_t kCqPollBudget = 8u;
template <class Queue>
__aicore__ inline void poll_completions(Queue& queue) {
    for (uint32_t i = 0; i < kCqPollBudget; ++i)
        if (!queue.poll_one()) break;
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
        for (uint32_t peer = 0; peer < run.shape.num_ranks; ++peer) {
            MemOps::store32(&entries[peer].data, kNone);
            MemOps::store32(&entries[peer].abort, kNone);
        }
        auto* channels = reinterpret_cast<__gm__ const CommChannelDesc*>(run.comm_channels_ptr);
        for (uint32_t i = 0; i < run.num_comm_channels; ++i) {
            const auto* c = channels + i;
            if (MemOps::load32(&c->owner_pool) != static_cast<uint32_t>(PoolId::kC) ||
                MemOps::load32(&c->owner_worker_id) != worker) continue;
            const uint32_t peer = MemOps::load32(&c->peer_rank);
            if (peer == run.shape.rank) continue;
            const uint32_t direction = MemOps::load32(&c->direction);
            if (direction == static_cast<uint32_t>(CommDirection::kCombineReturn))
                MemOps::store32(&entries[peer].data, i);
            else if (worker == 0u && direction == static_cast<uint32_t>(CommDirection::kAbortControl))
                MemOps::store32(&entries[peer].abort, i);
        }
        MemOps::barrier_ddr();
    }

    __aicore__ __gm__ const CommChannelDesc* get(uint32_t peer, bool abort) const {
        const uint32_t index = MemOps::load32(abort ? &entries[peer].abort : &entries[peer].data);
        if (index == kNone) return nullptr;
        return reinterpret_cast<__gm__ const CommChannelDesc*>(run.comm_channels_ptr) + index;
    }
};
}  // namespace deep_gemm::megamoe_pooled::combine
