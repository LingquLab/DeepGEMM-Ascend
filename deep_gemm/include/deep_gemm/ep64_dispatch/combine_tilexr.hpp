#pragma once
// Copyright (c) 2026, DeepGEMM Ascend contributors.
// PR2 Combine批次接口的TileXR队列适配；每个AIV独占从描述符基址起的一个QP。
// Dispatch和Combine按核顺序提交，批次末尾有序CQE配合SQ frontier回收。
#include <deep_gemm/ascend.hpp>
#include <deep_gemm/comm/combine_qp_layout.hpp>
#include <deep_gemm/ep64_dispatch/tilexr_channel.hpp>
#include <tilexr/comm/udma/device/api.h>

namespace deep_gemm::ep64_dispatch::tilexr_combine {
constexpr uint32_t kWqeBytes = 64, kBatchRows = 64, kMaxRanks = 64;
constexpr PipeEvent<PIPE_MTE3, PIPE_S> kWqeDone{6};
constexpr PipeEvent<PIPE_S, PIPE_MTE3> kWqeReady{6};
constexpr PipeEvent<PIPE_MTE2, PIPE_S> kPeerCacheLoad{2};
struct QueueState {
    uint32_t head, committed_head, start_head, completions, completed, sq_depth, cq_depth, pad;
};
struct State {
    QueueState network, mesh;
    TileXRPeerCacheEntry peers[kMaxRanks];
};

// Register-resident TileXR CQ drain handle so UB can be reused by combine_reduce
// while final URMA WRITE CQEs retire concurrently.
struct DrainState {
    __gm__ TileXR::UDMAWQCtx* queue = nullptr;
    __gm__ TileXR::UDMACQCtx* cq = nullptr;
    uint32_t target_head = 0;
    bool pending = false;

    __aicore__ bool poll_ready() {
        if (!pending) return true;
        TileXR::UDMADeviceQueueState device;
        uint32_t cq_tail = device.Load(cq->tailAddr);
        uint32_t sq_tail = device.Load(queue->tailAddr);
        const uint32_t cqe_size = 1U << cq->baseBkShift;
        while (sq_tail != target_head) {
            auto cqe = reinterpret_cast<__gm__ TileXR::UDMACqeCtx*>(
                cq->bufAddr + cqe_size * (cq_tail & (TileXR::TILEXR_UDMA_CQ_DEPTH - 1U)));
            TileXR::UDMACleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(cqe), sizeof(TileXR::UDMACqeCtx));
            const bool prev_owner = ((cq_tail / TileXR::TILEXR_UDMA_CQ_DEPTH) & 1U) != 0U;
            if ((cqe->owner != 0) == prev_owner)
                return false;
            assert(cqe->status == 0U && cqe->substatus == 0U);
            const uint32_t tail_idx = sq_tail % queue->depth;
            const uint32_t completed_idx = static_cast<uint32_t>(cqe->entryIdx) % queue->depth;
            const uint32_t completed_bb = (completed_idx + queue->depth - tail_idx) % queue->depth + 1U;
            sq_tail += completed_bb;
            ++cq_tail;
            device.Update(cq_tail, sq_tail, cq, queue);
        }
        pending = false;
        return true;
    }
};

class Jetty {
    __gm__ TileXR::UDMAInfo* info_;
    __gm__ TileXR::UDMAWQCtx* queue_;
    __gm__ TileXR::UDMACQCtx* cq_;
    __ubuf__ uint8_t* scratch_;
    uint64_t sq_buf_, sq_head_addr_, sq_wqe_cnt_addr_, sq_db_addr_, local_token_hi_;
    uint32_t target_, qp_, stage_head_;
public:
    __ubuf__ QueueState* state;
    __ubuf__ TileXRPeerCacheEntry* cache;
    uint32_t mesh_peer = ~0u;
    uint32_t port_count = 0;
    __aicore__ uint64_t route_tag() const {
        return mesh_peer == ~0u ? (uint64_t{port_count} << 32) | qp_ : (1ULL << 32) | mesh_peer;
    }
    uint32_t num_written_wqes = 0;
    __aicore__ Jetty(__ubuf__ State* s, __ubuf__ uint8_t* scratch, __gm__ TileXRChannel* peers,
                     uint32_t rank, uint32_t core, uint32_t ranks, uint32_t port_mode): scratch_(scratch), target_(rank < 8 ? 8u : 0u), state(&s->network), cache(s->peers) {
        assert(ranks <= kMaxRanks);
        const uint32_t slot = ::deep_gemm::urma::tilexr_combine_qp_slot(core, rank, ranks, port_mode);
        qp_ = peers[0].qp + slot;
        port_count = ::deep_gemm::urma::combine_lane(core, rank, ranks, port_mode) ? 2u : 6u;
        info_ = reinterpret_cast<__gm__ TileXR::UDMAInfo*>(peers[0].info);
        const auto peer_cache = reinterpret_cast<__gm__ uint8_t*>(
            peers[0].peer_cache + static_cast<uint64_t>(slot) * kMaxRanks * sizeof(TileXRPeerCacheEntry));
        const uint32_t peer_bytes = ranks * static_cast<uint32_t>(sizeof(TileXRPeerCacheEntry));
        copy_gm_to_ub(reinterpret_cast<__ubuf__ uint8_t*>(cache), peer_cache, 1, peer_bytes, peer_bytes,
                      asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
        notify<PIPE_MTE2, PIPE_S>(kPeerCacheLoad);
        // shared-QP域同一qp的所有peer共享物理SQ/CQ；选任一非self条目读取队列。
        bind();
        wait<PIPE_MTE2, PIPE_S>(kPeerCacheLoad);
        asc_sync_data_barrier(DSB_UB);
        notify<PIPE_MTE3, PIPE_S>(kWqeDone);
    }
    // A single UB staging credit is shared by the two queues on this AIV1.
    __aicore__ Jetty(__ubuf__ State* s, Jetty& network, __gm__ TileXRChannel* peers,
                     uint32_t rank, uint32_t peer): scratch_(network.scratch_), target_(peer),
                     qp_(peer % 8), state(&s->mesh), cache(s->peers) {
        state->head = state->committed_head = state->start_head = 0;
        state->completed = state->completions = 0;
        queue_ = nullptr;
        cq_ = nullptr;
        if (peer == rank || !network.has_peer(peer)) return;
        mesh_peer = peer;
        info_ = reinterpret_cast<__gm__ TileXR::UDMAInfo*>(peers[0].fullmesh_info);
        assert(info_ != nullptr && info_->qpNum == 8);
        bind();
    }
    __aicore__ void bind() {
        queue_ = TileXR::UDMAGetWQCtx(info_, target_, qp_);
        cq_ = TileXR::UDMAGetSCQCtx(info_, target_, qp_);
        sq_buf_ = queue_->bufAddr;
        sq_head_addr_ = queue_->headAddr;
        sq_wqe_cnt_addr_ = queue_->wqeCntAddr;
        sq_db_addr_ = queue_->dbAddr;
        local_token_hi_ = static_cast<uint64_t>(queue_->localTokenId) << 32;
        TileXR::UDMADeviceQueueState device;
        state->head = state->committed_head = state->start_head = device.Load(sq_head_addr_);
        state->completions = state->completed = device.Load(cq_->tailAddr);
        state->sq_depth = queue_->depth;
        state->cq_depth = cq_->depth;
        assert((state->sq_depth & (state->sq_depth - 1U)) == 0U);
    }
    __aicore__ bool has_peer(uint32_t peer) const { return cache[peer].bytes != 0; }
    __aicore__ __ubuf__ uint8_t* scratch() const { return scratch_; }
    __aicore__ uint64_t local_token_hi() const { return local_token_hi_; }
    __aicore__ uint32_t stage_head() const { return stage_head_; }
    __aicore__ void begin_stage(uint32_t head) {
        wait<PIPE_MTE3, PIPE_S>(kWqeDone);
        stage_head_ = head;
        num_written_wqes = 0;
    }
    __aicore__ uint32_t write_at(uint32_t head, uint32_t peer, uint64_t offset, __gm__ const void* src, uint32_t bytes) {
        const auto& entry = cache[peer];
        assert(entry.bytes != 0 && offset <= entry.bytes && bytes <= entry.bytes - offset);
        assert(num_written_wqes < kBatchRows);
        auto wqe = reinterpret_cast<__ubuf__ uint64_t*>(scratch_ + num_written_wqes * kWqeBytes);
        const uint32_t slot_idx = head & (state->sq_depth - 1U);
        const uint64_t owner = static_cast<uint64_t>((head & state->sq_depth) == 0U) << 31;
        wqe[0] = entry.word0_base | owner | slot_idx;
        wqe[1] = entry.word1;
        wqe[2] = entry.eid[0];
        wqe[3] = entry.eid[1];
        wqe[4] = entry.token_value;
        wqe[5] = entry.remote_base + offset;
        wqe[6] = local_token_hi_ | static_cast<uint64_t>(bytes);
        wqe[7] = reinterpret_cast<uint64_t>(src);
        ++num_written_wqes;
        return head + 1;
    }
    // 完成计数按批次递增；最后WRITE的有序完成覆盖该批所有前序WRITE。
    __aicore__ void mark_ready(bool final) {
        // All data precedes the first ready. Fence both ends of the ready
        // burst and request one completion at the SQ frontier.
        constexpr uint64_t ordered_fence = TileXR::TILEXR_UDMA_SQE_FLAG_STRONG_ORDER | 0x04U | 0x08U;
        assert(num_written_wqes > 0);
        auto last = reinterpret_cast<__ubuf__ uint64_t*>(scratch_ + (num_written_wqes - 1) * kWqeBytes);
        const uint64_t flag = ordered_fence | (final ? TileXR::TILEXR_UDMA_SQE_FLAG_COMPLETION : 0U);
        last[0] = (last[0] & ~(0xffULL << 16)) | (flag << 16);
        if (final) ++state->completions;
    }
    __aicore__ void checkpoint_last_write() {
        assert(num_written_wqes > 0);
        auto last = reinterpret_cast<__ubuf__ uint64_t*>(scratch_ + (num_written_wqes - 1) * kWqeBytes);
        last[0] = (last[0] & ~(0xffULL << 16)) | (static_cast<uint64_t>(TileXR::TILEXR_UDMA_SQE_FLAG_ORDERED_COMPLETION) << 16);
        ++state->completions;
    }
    __aicore__ void flush_stage() {
        asc_sync_data_barrier(DSB_UB);
        notify<PIPE_S, PIPE_MTE3>(kWqeReady);
        wait<PIPE_S, PIPE_MTE3>(kWqeReady);
        const uint32_t slot = stage_head_ & (state->sq_depth - 1U);
        const uint32_t first = min(num_written_wqes, state->sq_depth - slot);
        asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(sq_buf_ + uint64_t{slot} * kWqeBytes),
            scratch_, 1, first * kWqeBytes, static_cast<asc_store_l2_cache_mode>(12), first * kWqeBytes, first * kWqeBytes);
        if (first != num_written_wqes) {
            const auto bytes = (num_written_wqes - first) * kWqeBytes;
            asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(sq_buf_), scratch_ + first * kWqeBytes,
                1, bytes, static_cast<asc_store_l2_cache_mode>(12), bytes, bytes);
        }
        notify<PIPE_MTE3, PIPE_S>(kWqeDone);
        num_written_wqes = 0;
    }
    __aicore__ void flush_stage_bb(uint32_t bb_count) {
        assert(bb_count <= kBatchRows);
        num_written_wqes = bb_count;
        if (bb_count > 0) flush_stage();
    }
    __aicore__ void commit_to(uint32_t target_head, uint32_t target_completions) {
        if (static_cast<int32_t>(target_head - state->committed_head) <= 0) return;
        TileXR::UDMADeviceQueueState device;
        device.Store(sq_head_addr_, target_head);
        device.Store(sq_wqe_cnt_addr_, target_completions);
        st_dev(target_head, reinterpret_cast<__gm__ uint32_t*>(sq_db_addr_), 0);
        state->committed_head = target_head;
    }
    __aicore__ void commit() {
        commit_to(state->head, state->completions);
    }
    __aicore__ uint32_t poll() {
        if (state->completed != state->completions) {
            const auto status = TileXR::UDMAPollCQUntilSqTail(info_, target_, qp_, state->head);
            assert(status == 0);
            state->completed = state->completions;
        }
        return state->completed;
    }
    __aicore__ DrainState capture_drain() const {
        return {queue_, cq_, state->head, state->completed != state->completions};
    }
    __aicore__ void close() { wait<PIPE_MTE3, PIPE_S>(kWqeDone); }
};
}
