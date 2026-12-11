#pragma once

#include <deep_gemm/ascend.hpp>
#include <deep_gemm/ep64_dispatch/token_writer.hpp>

namespace deep_gemm::ep64_dispatch {

inline constexpr AscendC::UrmaWqeEntry kProbeDataConfig{5U, 0U, 0U, 1U, 0U};
inline constexpr AscendC::UrmaWqeEntry kProbeReadyConfig{6U, 0U, 0U, 1U, 0U};

// 临时诊断：0仅准备；1/2对照批次/通道Drain；3复现full的连续包发送。
template <int = 0>
__global__ __mix__(0, 1) void native_queue_probe_impl(__gm__ int64_t* output, __gm__ uint64_t* channels,
                                                   __gm__ uint8_t* local, uint32_t rank, uint32_t mode) {
    asc_init();
    const auto index = static_cast<uint32_t>(block_idx);
    auto row = output + index * 40;
    for (uint32_t i = 0; i < 40; ++i) asc_store_dev(row + i, int64_t{0});
    for (uint32_t i = 21; i <= 34; ++i) asc_store_dev(row + i, int64_t{-99});
    const auto channel = asc_load_dev(channels + index);
    asc_store_dev(row, static_cast<int64_t>(channel != 0));
    if (channel == 0) return;
    const auto entity = reinterpret_cast<__gm__ AscendC::ChannelEntity*>(channel);
    asc_store_dev(row + 1, static_cast<int64_t>(entity->sqNum));
    asc_store_dev(row + 2, static_cast<int64_t>(entity->cqNum));
    asc_store_dev(row + 3, static_cast<int64_t>(entity->remoteBufferNum));
    constexpr auto qp = AscendC::HCOMM_URMA_DEFAULT_QP_IDX;
    if (entity->sqNum <= qp or entity->cqNum <= qp or
        entity->sqContextAddr == nullptr or entity->cqContextAddr == nullptr) return;
    const auto sq = entity->sqContextAddr[qp].contextInfo.ubJfs;
    const auto cq = entity->cqContextAddr[qp].contextInfo.ubJfc;
    asc_store_dev(row + 4, static_cast<int64_t>(sq.sqDepth));
    asc_store_dev(row + 5, static_cast<int64_t>(cq.cqDepth));
    asc_store_dev(row + 6, static_cast<int64_t>(cq.cqeSize));
    asc_store_dev(row + 7, static_cast<int64_t>(sq.wqeSize));
    asc_store_dev(row + 8, static_cast<int64_t>(cq.scqVa != 0));
    asc_store_dev(row + 9, static_cast<int64_t>(cq.dbVa != 0));
    asc_store_dev(row + 10, static_cast<int64_t>(entity->sqHead));
    asc_store_dev(row + 11, static_cast<int64_t>(entity->sqTail));
    asc_store_dev(row + 12, static_cast<int64_t>(entity->cqHead));
    asc_store_dev(row + 13, static_cast<int64_t>(entity->cqTail));
    constexpr ub_ptr<uint8_t> scratch(1, urma::kDispatchWriteWorkspaceBytes, 0);
    urma::TokenWriter writer;
    const auto status = writer.init(scratch.ptr(), urma::kDispatchWriteWorkspaceBytes);
    asc_store_dev(row + 14, static_cast<int64_t>(status));
    asc_store_dev(row + 15, static_cast<int64_t>(writer.can_track_pending_batches(channel, 1)));
    if (status != 0 or entity->remoteBufferNum != 1 or entity->remoteBufferAddr == nullptr) return;
    if (mode == 3) {
        const auto peer = index < rank ? index : index + 1;
        const auto source = local + 16384 + index * 8192;
        for (uint32_t word = 0; word < 5504 / sizeof(uint32_t); ++word)
            asc_store_dev(reinterpret_cast<__gm__ uint32_t*>(source) + word,
                ((rank + 1) << 24) | ((peer + 1) << 16) | (word + 1));
        asc_store_dev(reinterpret_cast<__gm__ uint64_t*>(source), uint64_t{1});
        asc_sync_data_barrier(DSB_DDR);
        const auto post = writer.post_contiguous_batch(channel, 131072 + rank * 8192,
            131072 + rank * 8192 + 6144, source, 5504,
            reinterpret_cast<__gm__ const uint64_t*>(source));
        asc_store_dev(row + 29, static_cast<int64_t>(post));
        if (post != 0) return;
        asc_store_dev(row + 30, static_cast<int64_t>(writer.drain_window(channel)));
        asc_store_dev(row + 31, static_cast<int64_t>(entity->sqHead));
        asc_store_dev(row + 32, static_cast<int64_t>(entity->sqTail));
        asc_store_dev(row + 33, static_cast<int64_t>(entity->cqHead));
        asc_store_dev(row + 34, static_cast<int64_t>(entity->cqTail));
        asc_store_dev(row + 35, int64_t{3});
        return;
    }
    AscendC::TBuffAddr address{};
    address.dataLen = urma::kDispatchWriteWorkspaceBytes;
    address.bufferAddr = 0;
    address.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECCALC);
    AscendC::LocalTensor<uint8_t> buffer;
    buffer.SetAddr(address);
    AscendC::Hcomm<AscendC::COMM_PROTOCOL_UB_CTP> comm;
    const auto init = comm.Init(scratch.ptr(), urma::kDispatchWriteWorkspaceBytes);
    asc_store_dev(row + 20, static_cast<int64_t>(init));
    if (init != 0) return;
    auto implicit = comm.MakeBatchHandle(channel, buffer, urma::kDispatchWriteWorkspaceBytes);
    asc_store_dev(row + 16, static_cast<int64_t>(implicit.channelHandle != 0));
    asc_store_dev(row + 17, static_cast<int64_t>(implicit.buffer.bufferCapacity));
    const auto remote = entity->remoteBufferAddr[0].bufferInfo.rma;
    auto explicit_address = comm.MakeBatchHandle(channel, buffer, urma::kDispatchWriteWorkspaceBytes,
        reinterpret_cast<__gm__ uint8_t*>(remote.addr));
    asc_store_dev(row + 18, static_cast<int64_t>(explicit_address.channelHandle != 0));
    asc_store_dev(row + 19, static_cast<int64_t>(remote.addr != 0 and remote.size != 0));
    const auto source = local + 16384 + index * 8192;
    const auto destination = remote.addr + 131072 + rank * 8192;
    const AscendC::BufDesc sources[]{{source, 64}, {source + 64, 5120}, {source + 5184, 320}};
    const auto payload = comm.WriteNbi<kProbeDataConfig>(implicit,
        reinterpret_cast<__gm__ uint8_t*>(destination), sources, 3);
    asc_store_dev(row + 21, static_cast<int64_t>(payload));
    if (payload == 0) {
        const auto ready = comm.WriteNbi<kProbeReadyConfig>(implicit,
            reinterpret_cast<__gm__ uint8_t*>(destination + 6144), source + 5504, uint32_t{8});
        asc_store_dev(row + 22, static_cast<int64_t>(ready));
    }
    asc_store_dev(row + 23, static_cast<int64_t>(implicit.cursor.preSqCnt));
    const auto explicit_payload = comm.WriteNbi<kProbeDataConfig>(explicit_address,
        reinterpret_cast<__gm__ uint8_t*>(destination), sources, 3);
    asc_store_dev(row + 24, static_cast<int64_t>(explicit_payload));
    if (explicit_payload == 0) {
        const auto ready = comm.WriteNbi<kProbeReadyConfig>(explicit_address,
            reinterpret_cast<__gm__ uint8_t*>(destination + 6144), source + 5504, uint32_t{8});
        asc_store_dev(row + 25, static_cast<int64_t>(ready));
    }
    asc_store_dev(row + 26, static_cast<int64_t>(explicit_address.cursor.preSqCnt));
    if (mode == 0) return;
    const auto peer = index < rank ? index : index + 1;
    for (uint32_t word = 0; word < 5504 / sizeof(uint32_t); ++word)
        asc_store_dev(reinterpret_cast<__gm__ uint32_t*>(source) + word,
            ((rank + 1) << 24) | ((peer + 1) << 16) | (word + 1));
    asc_store_dev(reinterpret_cast<__gm__ uint64_t*>(source + 5504), uint64_t{1});
    asc_sync_data_barrier(DSB_DDR);
    auto wire = comm.MakeBatchHandle(channel, buffer, urma::kDispatchWriteWorkspaceBytes);
    const auto data_status = comm.WriteNbi<kProbeDataConfig>(wire,
        reinterpret_cast<__gm__ uint8_t*>(destination), sources, 3);
    asc_store_dev(row + 27, static_cast<int64_t>(data_status));
    if (data_status != 0) return;
    const auto ready_status = comm.WriteNbi<kProbeReadyConfig>(wire,
        reinterpret_cast<__gm__ uint8_t*>(destination + 6144), source + 5504, uint32_t{8});
    asc_store_dev(row + 28, static_cast<int64_t>(ready_status));
    if (ready_status != 0) return;
    const auto commit = comm.BatchCommit(wire);
    asc_store_dev(row + 29, static_cast<int64_t>(commit));
    if (commit != 0) return;
    const auto drain = mode == 1 ? comm.Drain(wire) : comm.Drain(channel);
    asc_store_dev(row + 30, static_cast<int64_t>(drain));
    asc_store_dev(row + 31, static_cast<int64_t>(entity->sqHead));
    asc_store_dev(row + 32, static_cast<int64_t>(entity->sqTail));
    asc_store_dev(row + 33, static_cast<int64_t>(entity->cqHead));
    asc_store_dev(row + 34, static_cast<int64_t>(entity->cqTail));
    asc_store_dev(row + 35, static_cast<int64_t>(mode));
}

} // namespace deep_gemm::ep64_dispatch
