#pragma once
// Copyright (c) 2026, DeepGEMM Ascend contributors.
// PR2 Combine批次接口的TileXR队列适配；每个AIV独占从描述符基址起的一个QP。
// Dispatch和Combine按核顺序提交，批次末尾有序CQE配合SQ frontier回收。
#include <deep_gemm/ascend.hpp>
#include <deep_gemm/comm/combine_qp_layout.hpp>
#include <deep_gemm/ep64_dispatch/tilexr_channel.hpp>
#include <tilexr/comm/udma/device/api.h>

namespace deep_gemm::ep64_dispatch::tilexr_combine {
constexpr uint32_t kWqeBytes = 64, kBatchRows = 64;
constexpr PipeEvent<PIPE_MTE3, PIPE_S> kWqeDone{6};
constexpr PipeEvent<PIPE_S, PIPE_MTE3> kWqeReady{6};
struct State {
    uint32_t head, committed_head, start_head, completions, completed, sq_depth, cq_depth;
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
    __gm__ TileXRChannel* peers_;
    __gm__ TileXR::UDMAInfo* info_;
    __gm__ TileXR::UDMAWQCtx* queue_;
    __gm__ TileXR::UDMACQCtx* cq_;
    __ubuf__ uint8_t* scratch_;
    uint32_t rank_, qp_, stage_head_;
public:
    __ubuf__ State* state;
    uint32_t num_written_wqes = 0;
    __aicore__ Jetty(__ubuf__ State* s, __ubuf__ uint8_t* scratch, __gm__ TileXRChannel* peers,
                     uint32_t rank, uint32_t core, uint32_t ranks, uint32_t port_mode): peers_(peers), scratch_(scratch), rank_(rank),
                     qp_(peers[0].qp + ::deep_gemm::urma::tilexr_combine_qp_slot(core, rank, ranks, port_mode)), state(s) {
        info_ = reinterpret_cast<__gm__ TileXR::UDMAInfo*>(peers[0].info);
        // shared-QP域同一qp的所有peer共享物理SQ/CQ；选任一非self条目读取队列。
        queue_ = TileXR::UDMAGetWQCtx(info_, rank == 0 ? 1 : 0, qp_);
        cq_ = TileXR::UDMAGetSCQCtx(info_, rank == 0 ? 1 : 0, qp_);
        TileXR::UDMADeviceQueueState device;
        state->head = state->committed_head = state->start_head = device.Load(queue_->headAddr);
        state->completions = state->completed = device.Load(cq_->tailAddr);
        state->sq_depth = queue_->depth;
        state->cq_depth = cq_->depth;
        notify<PIPE_MTE3, PIPE_S>(kWqeDone);
    }
    __aicore__ bool has_peer(uint32_t peer) const { return peer / 8 != rank_ / 8 && peers_[peer].bytes != 0; }
    __aicore__ void begin_stage(uint32_t head) {
        wait<PIPE_MTE3, PIPE_S>(kWqeDone);
        stage_head_ = head;
        num_written_wqes = 0;
    }
    __aicore__ uint32_t write_at(uint32_t head, uint32_t peer, uint64_t offset, __gm__ const void* src, uint32_t bytes) {
        assert(has_peer(peer) && offset <= peers_[peer].bytes && bytes <= peers_[peer].bytes - offset);
        assert(num_written_wqes < kBatchRows);
        auto wqe = scratch_ + num_written_wqes * kWqeBytes;
        TileXR::UDMAClearWqeScratch(wqe, kWqeBytes);
        TileXR::UDMAFillSqeCtx<TileXR::UDMAOpcode::WRITE>(reinterpret_cast<__ubuf__ TileXR::UDMASqeCtx*>(wqe),
            reinterpret_cast<__gm__ uint8_t*>(peers_[peer].remote_base + offset),
            TileXR::UDMAGetRemoteMemInfo(info_, peer, qp_), head, 0U);
        TileXR::UDMAFillSgeCtx(reinterpret_cast<__ubuf__ TileXR::UDMASgeCtx*>(wqe + sizeof(TileXR::UDMASqeCtx)),
            bytes, reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ void*>(src)), queue_->localTokenId);
        ++num_written_wqes;
        return head + 1;
    }
    // 完成计数按批次递增；最后WRITE的有序完成覆盖该批所有前序WRITE。
    __aicore__ void mark_ready(bool final) {
        // All data precedes the first ready. Fence both ends of the ready
        // burst and request one completion at the SQ frontier.
        constexpr uint32_t ordered_fence = TileXR::TILEXR_UDMA_SQE_FLAG_STRONG_ORDER | 0x04U | 0x08U;
        assert(num_written_wqes > 0);
        auto last = reinterpret_cast<__ubuf__ TileXR::UDMASqeCtx*>(scratch_ + (num_written_wqes - 1) * kWqeBytes);
        last->flag = ordered_fence | (final ? TileXR::TILEXR_UDMA_SQE_FLAG_COMPLETION : 0U);
        if (final) ++state->completions;
    }
    __aicore__ void checkpoint_last_write() {
        assert(num_written_wqes > 0);
        auto last = reinterpret_cast<__ubuf__ TileXR::UDMASqeCtx*>(scratch_ + (num_written_wqes - 1) * kWqeBytes);
        last->flag = TileXR::TILEXR_UDMA_SQE_FLAG_ORDERED_COMPLETION;
        ++state->completions;
    }
    // Append one hardware-validated fencing NOP WQE (opcode 0x11) to retire prior unsignaled WRITEs.
    __aicore__ uint32_t append_checkpoint_nop(uint32_t head) {
        assert(num_written_wqes <= kBatchRows);
        auto wqe = scratch_ + num_written_wqes * kWqeBytes;
        TileXR::UDMAClearWqeScratch(wqe, kWqeBytes);
        auto sqe = reinterpret_cast<__ubuf__ TileXR::UDMASqeCtx*>(wqe);
        sqe->sqeBbIdx = head % state->sq_depth;
        sqe->opcode = 0x11U;
        sqe->flag = TileXR::TILEXR_UDMA_SQE_FLAG_COMPLETION | 0x0DU;
        sqe->owner = ((head / state->sq_depth) & 1U) == 0U ? 1U : 0U;
        ++num_written_wqes;
        ++state->completions;
        return head + 1;
    }
    __aicore__ void flush_stage() {
        asc_sync_data_barrier(DSB_UB);
        notify<PIPE_S, PIPE_MTE3>(kWqeReady);
        wait<PIPE_S, PIPE_MTE3>(kWqeReady);
        const uint32_t slot = stage_head_ % state->sq_depth;
        const uint32_t first = min(num_written_wqes, state->sq_depth - slot);
        asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(queue_->bufAddr + uint64_t{slot} * kWqeBytes),
            scratch_, 1, first * kWqeBytes, static_cast<asc_store_l2_cache_mode>(12), first * kWqeBytes, first * kWqeBytes);
        if (first != num_written_wqes) {
            const auto bytes = (num_written_wqes - first) * kWqeBytes;
            asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(queue_->bufAddr), scratch_ + first * kWqeBytes,
                1, bytes, static_cast<asc_store_l2_cache_mode>(12), bytes, bytes);
        }
        notify<PIPE_MTE3, PIPE_S>(kWqeDone);
        num_written_wqes = 0;
    }
    __aicore__ void commit() {
        if (state->head == state->committed_head) return;
        TileXR::UDMADeviceQueueState device;
        device.Store(queue_->headAddr, state->head);
        device.Store(queue_->wqeCntAddr, state->completions);
        TileXR::UDMARingDoorbell(state->head, queue_);
        state->committed_head = state->head;
    }
    __aicore__ uint32_t poll() {
        if (state->completed != state->completions) {
            const auto status = TileXR::UDMAPollCQUntilSqTail(info_, rank_ == 0 ? 1 : 0, qp_, state->head);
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
