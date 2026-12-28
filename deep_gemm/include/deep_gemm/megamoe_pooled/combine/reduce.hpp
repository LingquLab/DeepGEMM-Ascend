#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// A2 ping/pong buffers with runtime H slicing; routed rows retain TopK order.
#include <deep_gemm/simd/mega_moe.hpp>
#include <deep_gemm/megamoe_pooled/combine/transport.hpp>

namespace deep_gemm::megamoe_pooled::combine {
// Runtime-H counterpart of mega_moe::vf_rms_norm. Instruction and rounding
// order match the existing template; no partial sums cross AIV boundaries.
template <typename Out>
__simd_vf__ inline void rms_norm(__ubuf__ Out* row, __ubuf__ Out* weight,
                                uint32_t hidden, float eps, __ubuf__ float* square) {
    constexpr uint32_t v = sizeof(vector_float) / sizeof(float);
    const auto mask = asc_create_mask_b32(PAT_ALL);
    vector_float inv, value, w, one;
    asc_loadalign(inv, square);
    asc_reduce_sum(inv, inv, mask);
    asc_duplicate(inv, inv, mask);
    asc_duplicate_scalar(one, 1.f, mask);
    asc_mul_scalar(inv, inv, 1.f / hidden, mask);
    asc_add_scalar(inv, inv, eps, mask);
    asc_sqrt(inv, inv, mask);
    asc_div(inv, one, inv, mask);
    for (uint32_t j = 0; j < hidden; j += v) {
        mega_moe::load_as_float(value, row + j);
        mega_moe::load_as_float(w, weight + j);
        asc_mul(value, value, inv, mask);
        asc_mul(value, value, w, mask);
        if constexpr (std::is_same_v<Out, float>) asc_storealign(row + j, value, mask);
        else {
            vector_bfloat16_t packed;
            asc_float2bfloat16_rn(packed, value, mask, ASC_POSITION_EVEN);
            asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(row + j),
                reinterpret_cast<vector_float&>(packed), mask);
        }
    }
}

template <typename Out, bool RMS>
struct Reducer {
    const RunConfig& run;
    UBPlan ub;
    uint32_t task_index = 0, slice_index = 0, sentinel_out_index = 0;
#ifdef DEEP_GEMM_COMBINE_D7
    __gm__ Timeline* timeline = nullptr;
#endif
    bool prefetched[2]{}, input_used[2]{}, output_used[2]{}, sentinel_v_pending[2]{}, weight_loaded = false;
    uint32_t reduce_worker_id = 0u;
    __aicore__ void set_reduce_id(uint32_t rid) { reduce_worker_id = rid; }
#if defined(DEEP_GEMM_MODULAR_COMBINE_MTE_PULL) && DEEP_GEMM_MODULAR_COMBINE_MTE_PULL
    static constexpr uint32_t kPullMaxPeers = 32u;
    uint64_t peer_z_base[kPullMaxPeers]{};
    bool peer_z_ready = false;

    __aicore__ void init_peer_z_bases() {
        if (peer_z_ready) return;
        peer_z_ready = true;
        for (uint32_t i = 0u; i < kPullMaxPeers; ++i) peer_z_base[i] = 0u;
        if (run.shape.rank < kPullMaxPeers) {
            peer_z_base[run.shape.rank] = run.workspace_base + run.regions.z.offset;
        }
        auto* chs = reinterpret_cast<__gm__ const CommChannelDesc*>(static_cast<uintptr_t>(run.comm_channels_ptr));
        for (uint32_t i = 0u; i < run.num_comm_channels && chs != nullptr; ++i) {
            const auto* c = chs + i;
            if (DeviceMemOps::load32(&c->owner_pool) != static_cast<uint32_t>(PoolId::kC) ||
                DeviceMemOps::load32(&c->owner_worker_id) != 0u ||
                DeviceMemOps::load32(&c->direction) != static_cast<uint32_t>(CommDirection::kCombineReturn)) {
                continue;
            }
            const uint32_t pr = DeviceMemOps::load32(&c->peer_rank);
            const uint32_t be = DeviceMemOps::load32(&c->backend);
            if (pr < kPullMaxPeers && is_mte(be)) {
                const uint64_t rbase = DeviceMemOps::load64(&c->remote_reg_base);
                const uint64_t roff = DeviceMemOps::load64(&c->remote_active_offset);
                peer_z_base[pr] = rbase + (roff - run.regions.return_buf.offset) + run.regions.z.offset;
            }
        }
    }
#endif
#if defined(DEEP_GEMM_MODULAR_COMBINE_URMA_READ) && DEEP_GEMM_MODULAR_COMBINE_URMA_READ
    __gm__ TileXR::UDMAInfo* urma_read_info = nullptr;
    bool urma_read_ready = false;

    __aicore__ void init_urma_read() {
        if (urma_read_ready) return;
        urma_read_ready = true;
        auto* chs = reinterpret_cast<__gm__ const CommChannelDesc*>(static_cast<uintptr_t>(run.comm_channels_ptr));
        for (uint32_t i = 0u; i < run.num_comm_channels && chs != nullptr; ++i) {
            const auto* c = chs + i;
            if (DeviceMemOps::load32(&c->owner_pool) == static_cast<uint32_t>(PoolId::kC) &&
                DeviceMemOps::load32(&c->direction) == static_cast<uint32_t>(CommDirection::kCombineReturn)) {
                const uint64_t hptr = DeviceMemOps::load64(&c->channel_handle);
                if (hptr != 0u) {
                    const auto* h = reinterpret_cast<__gm__ const deep_gemm::tilexr::TileXRChannel*>(
                        static_cast<uintptr_t>(hptr));
                    urma_read_info = reinterpret_cast<__gm__ TileXR::UDMAInfo*>(
                        static_cast<uintptr_t>(DeviceMemOps::load64(&h->info)));
                    break;
                }
            }
        }
    }
#endif

    __aicore__ explicit Reducer(const RunConfig& r)
        : run(r), ub(ub_plan(r.shape, std::is_same_v<Out, float>, RMS)) {}

    __aicore__ void load_input(uint32_t stage, uint32_t t, const uint32_t* ids,
                               uint32_t count, uint32_t base, uint32_t q) {
        if (input_used[stage]) {
            deep_gemm::wait<PIPE_V, PIPE_MTE2>(PipeEvent<PIPE_V, PIPE_MTE2>{stage});
            input_used[stage] = false;
        }
        auto* input = reinterpret_cast<__ubuf__ bfloat16_t*>(static_cast<uintptr_t>(ub.input[stage]));
        const uint64_t hidden = run.shape.hidden;
        const uint64_t stride_bytes = hidden * 2u;
        const uint64_t row_stride_elems = return_row_stride_elems(run.shape.hidden);
        auto* return_base = reinterpret_cast<__gm__ bfloat16_t*>(
            run.workspace_base + run.regions.return_buf.offset +
            return_bank_offset(run.shape, run.epoch)) + base;
#if defined(DEEP_GEMM_MODULAR_COMBINE_MTE_PULL) && DEEP_GEMM_MODULAR_COMBINE_MTE_PULL
        init_peer_z_bases();
        const uint64_t ret_bank_base = run.workspace_base + run.regions.return_buf.offset +
            return_bank_offset(run.shape, run.epoch);
        const uint64_t row_stride_bytes = return_row_stride_bytes(run.shape.hidden);
        for (uint32_t k = 0; k < count; ++k) {
            auto* loc = reinterpret_cast<__gm__ const uint32_t*>(
                static_cast<uintptr_t>(ret_bank_base + uint64_t{ids[k]} * row_stride_bytes));
            const uint32_t tag = DeviceMemOps::load32(loc + 4u);
            const uint32_t ep = DeviceMemOps::load32(loc + 3u);
            if (tag == 0x50554C4Cu && ep == run.epoch) {
                const uint32_t erank = DeviceMemOps::load32(loc + 0u);
                const uint32_t eslot = DeviceMemOps::load32(loc + 1u);
                const uint32_t erow = DeviceMemOps::load32(loc + 2u);
                const uint64_t z_addr = peer_z_base[erank] +
                    z_tile_byte_offset(eslot, erow, 0u, static_cast<uint32_t>(hidden)) + uint64_t{base} * 2u;
                const auto z_ld = (erank == run.shape.rank)
                    ? asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM
                    : asc_load_l2_cache_mode::NOTALLOC_DROP;
                copy_gm_to_ub(input + uint64_t{k} * q,
                              reinterpret_cast<__gm__ bfloat16_t*>(static_cast<uintptr_t>(z_addr)),
                              1, q, stride_bytes, z_ld);
            } else {
                copy_gm_to_ub(input + uint64_t{k} * q, return_base + uint64_t{ids[k]} * row_stride_elems,
                              1, q, stride_bytes, asc_load_l2_cache_mode::NOTALLOC_DROP);
            }
        }
#elif defined(DEEP_GEMM_MODULAR_COMBINE_URMA_READ) && DEEP_GEMM_MODULAR_COMBINE_URMA_READ
        init_urma_read();
        const uint64_t ret_bank_base = run.workspace_base + run.regions.return_buf.offset +
            return_bank_offset(run.shape, run.epoch);
        const uint64_t row_stride_bytes = return_row_stride_bytes(run.shape.hidden);
        const uint32_t row_bytes = static_cast<uint32_t>(hidden) * 2u;
        const uint32_t my_qp = (reduce_worker_id < 32u) ? (31u - reduce_worker_id) : 31u;
        // Phase 1: batch-post all remote UDMA READ SQEs in parallel across peers (on base == 0)
        uint32_t pend_peer[8]{};
        uint32_t pend_ct[8]{};
        uint32_t pend_stail[8]{};
        uint32_t peer_inflight[32]{};
        uint32_t n_pend = 0u;
        uint64_t local_z_src[8]{};
        bool use_local_z[8]{};
        for (uint32_t k = 0; k < count; ++k) {
            use_local_z[k] = false;
            auto* loc = reinterpret_cast<__gm__ const uint32_t*>(
                static_cast<uintptr_t>(ret_bank_base + uint64_t{ids[k]} * row_stride_bytes));
            const uint32_t tag = DeviceMemOps::load32(loc + 4u);
            const uint32_t ep = DeviceMemOps::load32(loc + 3u);
            if (tag == 0x50554C4Cu && ep == run.epoch) {
                const uint32_t erank = DeviceMemOps::load32(loc + 0u);
                const uint32_t eslot = DeviceMemOps::load32(loc + 1u);
                const uint32_t erow = DeviceMemOps::load32(loc + 2u);
                const uint64_t z_off = z_tile_byte_offset(eslot, erow, 0u, static_cast<uint32_t>(hidden));
                if (erank == run.shape.rank) {
                    use_local_z[k] = true;
                    local_z_src[k] = run.workspace_base + run.regions.z.offset + z_off + uint64_t{base} * 2u;
                } else if (base == 0u && urma_read_info != nullptr && erank < 32u) {
                    auto* sq = TileXR::UDMAGetWQCtx(urma_read_info, erank, my_qp);
                    auto* cq = TileXR::UDMAGetSCQCtx(urma_read_info, erank, my_qp);
                    auto* remote = TileXR::UDMAGetRemoteMemInfo(urma_read_info, erank, my_qp);
                    TileXR::UDMADeviceQueueState qmem;
                    const uint32_t head = qmem.Load(sq->headAddr);
                    const uint32_t stail = qmem.Load(sq->tailAddr);
                    const uint32_t ct = qmem.Load(cq->tailAddr);
                    const uint32_t wc = qmem.Load(sq->wqeCntAddr);
                    const uint32_t p_ord = peer_inflight[erank]++;
                    const uint64_t rmt_z = remote->addr + uint64_t{4u * 1024u * 1024u} +
                                           run.regions.z.offset + z_off;
                    const uint64_t loc_dst = ret_bank_base + uint64_t{ids[k]} * row_stride_bytes;
                    auto* wqe = reinterpret_cast<__ubuf__ uint8_t*>(uintptr_t{kCopyOffset});
                    TileXR::UDMAClearWqeScratch(wqe, 64u);
                    TileXR::UDMAFillSqeCtx<TileXR::UDMAOpcode::READ>(
                        reinterpret_cast<__ubuf__ TileXR::UDMASqeCtx*>(wqe),
                        reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(rmt_z)),
                        remote, head, TileXR::TILEXR_UDMA_SQE_FLAG_ORDERED_COMPLETION);
                    TileXR::UDMAFillSgeCtx(
                        reinterpret_cast<__ubuf__ TileXR::UDMASgeCtx*>(wqe + sizeof(TileXR::UDMASqeCtx)),
                        row_bytes,
                        reinterpret_cast<__gm__ uint8_t*>(static_cast<uintptr_t>(loc_dst)),
                        sq->localTokenId);
                    asc_sync_data_barrier(DSB_UB);
                    asc_sync_pipe(PIPE_ALL);
                    asc_copy_ub2gm_align(
                        reinterpret_cast<__gm__ uint8_t*>(sq->bufAddr + uint64_t{head % sq->depth} * 64u),
                        wqe, 1, 64u, asc_store_l2_cache_mode::NOTALLOC_CLEAN, 64u, 64u);
                    asc_sync_pipe(PIPE_ALL);
                    asc_sync_data_barrier(DSB_DDR);
                    qmem.Store(sq->headAddr, head + 1u);
                    qmem.Store(sq->wqeCntAddr, wc + 1u);
                    TileXR::UDMARingDoorbell(head + 1u, sq);
                    pend_peer[n_pend] = erank;
                    pend_ct[n_pend] = ct + p_ord;
                    pend_stail[n_pend] = stail + p_ord;
                    ++n_pend;
                }
            }
        }
        // Phase 2: poll all posted UDMA READ completions in flight
        for (uint32_t p_i = 0u; p_i < n_pend; ++p_i) {
            auto* sq = TileXR::UDMAGetWQCtx(urma_read_info, pend_peer[p_i], my_qp);
            auto* cq = TileXR::UDMAGetSCQCtx(urma_read_info, pend_peer[p_i], my_qp);
            const uint32_t ct = pend_ct[p_i];
            const uint32_t stail = pend_stail[p_i];
            const uint64_t t0 = DeviceMemOps::now_cycle();
            for (;;) {
                auto* cqe = reinterpret_cast<__gm__ TileXR::UDMACqeCtx*>(
                    cq->bufAddr + (uint64_t{1u << cq->baseBkShift}) * (ct % cq->depth));
                TileXR::UDMACleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(cqe), sizeof(*cqe));
                if ((cqe->owner != 0u) != (((ct / cq->depth) & 1u) != 0u)) {
                    TileXR::UDMAPollCQUpdateInfo(ct + 1u, stail + 1u, cq, sq);
                    break;
                }
                if (DeviceMemOps::now_cycle() - t0 > combine::kWaitCycles) break;
            }
        }
        if (n_pend > 0u) {
            DeviceMemOps::barrier_ddr();
        }
        // Phase 3: load local Z or UDMA-read return_buf into UB for vector reduction
        for (uint32_t k = 0; k < count; ++k) {
            if (use_local_z[k]) {
                copy_gm_to_ub(input + uint64_t{k} * q,
                              reinterpret_cast<__gm__ bfloat16_t*>(static_cast<uintptr_t>(local_z_src[k])),
                              1, q, stride_bytes, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
            } else {
                copy_gm_to_ub(input + uint64_t{k} * q, return_base + uint64_t{ids[k]} * row_stride_elems,
                              1, q, stride_bytes, asc_load_l2_cache_mode::NOTALLOC_DROP);
            }
        }
#else
        for (uint32_t k = 0; k < count; ++k) {
            copy_gm_to_ub(input + uint64_t{k} * q, return_base + uint64_t{ids[k]} * row_stride_elems,
                          1, q, stride_bytes, asc_load_l2_cache_mode::NOTALLOC_DROP);
        }
#endif
        if (run.shape.num_shared_experts) {
            auto* source = reinterpret_cast<__gm__ bfloat16_t*>(
                run.workspace_base + run.regions.shared_out.offset +
                shared_out_bank_offset(run.shape, run.epoch)) +
                uint64_t{t} * row_stride_elems + base;
            copy_gm_to_ub(input + uint64_t{count} * q, source, 1, q, stride_bytes,
                          asc_load_l2_cache_mode::NOTALLOC_DROP);
        }
        deep_gemm::notify<PIPE_MTE2, PIPE_V>(PipeEvent<PIPE_MTE2, PIPE_V>{stage});
    }

    __aicore__ bool probe_token_coarse(uint32_t t, const uint32_t* ids, uint32_t count,
                                       uint8_t& probed) const {
        if constexpr (RMS || std::is_same_v<Out, float>) {
            (void)t; (void)ids; (void)count; (void)probed;
            return true;
        } else {
            // Incremental coarse probe: when shared experts are enabled, check
            // shared_out[t] FIRST (probed == 0) because in 5-pool F>=1 routed
            // rows mostly land before G_end while shared_out copies finish last
            // (1 GM read instead of 7 on unready shared tokens). Then advance
            // `probed` monotonically across routed rows so landed rows are
            // never re-read from uncached GM.
            const uint32_t row_bytes = run.shape.hidden * 2u;
            const uint32_t tail_word_off = row_bytes - 4u;
            const uint64_t row_stride = return_row_stride_bytes(run.shape.hidden);
            if (run.shape.num_shared_experts) {
                if (probed == 0u) {
                    const uint64_t sh_base = run.workspace_base + run.regions.shared_out.offset +
                        shared_out_bank_offset(run.shape, run.epoch) + tail_word_off;
                    const auto* ptr = reinterpret_cast<__gm__ const uint32_t*>(sh_base + uint64_t{t} * row_stride);
                    if (static_cast<uint16_t>(DeviceMemOps::load32(ptr) >> 16u) == kCombineSentinelBF16)
                        return false;
                    ++probed;
                }
                if (probed <= count) {
                    const uint64_t ret_base = run.workspace_base + run.regions.return_buf.offset +
                        return_bank_offset(run.shape, run.epoch) + tail_word_off;
                    while (probed <= count) {
                        const auto* ptr = reinterpret_cast<__gm__ const uint32_t*>(
                            ret_base + uint64_t{ids[probed - 1u]} * row_stride);
                        if (static_cast<uint16_t>(DeviceMemOps::load32(ptr) >> 16u) == kCombineSentinelBF16)
                            return false;
                        ++probed;
                    }
                }
                return true;
            }
            if (probed < count) {
                const uint64_t ret_base = run.workspace_base + run.regions.return_buf.offset +
                    return_bank_offset(run.shape, run.epoch) + tail_word_off;
                while (probed < count) {
                    const auto* ptr = reinterpret_cast<__gm__ const uint32_t*>(
                        ret_base + uint64_t{ids[probed]} * row_stride);
                    if (static_cast<uint16_t>(DeviceMemOps::load32(ptr) >> 16u) == kCombineSentinelBF16)
                        return false;
                    ++probed;
                }
            }
            return true;
        }
    }

    // Stage 15C: 2-stage pipelined sentinel reduce split into non-blocking
    // launch (MTE2->V->status/output) and deferred commit (V->S check + MTE3),
    // eliminating the per-token PIPE_V->PIPE_S pipeline bubble.
    __aicore__ uint32_t reduce_sentinel_launch(uint32_t t, const uint32_t* ids, uint32_t count) {
        if constexpr (RMS || std::is_same_v<Out, float>) {
            (void)t; (void)ids; (void)count;
            return kNone;
        } else {
            if (!ub.ok || ub.q < run.shape.hidden) return kNone;
            const uint32_t out = sentinel_out_index & 1u;
            ++sentinel_out_index;
            if (output_used[out]) {
                deep_gemm::wait<PIPE_MTE3, PIPE_V>(PipeEvent<PIPE_MTE3, PIPE_V>{out + 2u});
                output_used[out] = false;
            }
            auto* output = reinterpret_cast<__ubuf__ Out*>(static_cast<uintptr_t>(ub.output[out]));
            auto* status_buf = reinterpret_cast<__ubuf__ uint16_t*>(uintptr_t{kSentinelStatusOffset});
            const uint32_t stage = slice_index & 1u;
            if (prefetched[stage]) prefetched[stage] = false;
            else load_input(stage, t, ids, count, 0, run.shape.hidden);
            deep_gemm::wait<PIPE_MTE2, PIPE_V>(PipeEvent<PIPE_MTE2, PIPE_V>{stage});
            auto* input = reinterpret_cast<__ubuf__ bfloat16_t*>(static_cast<uintptr_t>(ub.input[stage]));
#ifdef DEEP_GEMM_COMBINE_D7
            if (timeline && !task_index)
                DeviceMemOps::store64(&timeline->reduce_emit, DeviceMemOps::now_cycle());
#endif
            if (run.shape.num_shared_experts) {
                mega_moe::vf_combine_reduce_sentinel_512b_tail<true>(
                    input, output, count, run.shape.hidden, status_buf, out);
            } else {
                mega_moe::vf_combine_reduce_sentinel_512b_tail<false>(
                    input, output, count, run.shape.hidden, status_buf, out);
            }
            deep_gemm::notify<PIPE_V, PIPE_MTE2>(PipeEvent<PIPE_V, PIPE_MTE2>{stage});
            input_used[stage] = true;
            ++slice_index;
            deep_gemm::notify<PIPE_V, PIPE_S>(PipeEvent<PIPE_V, PIPE_S>{out});
            deep_gemm::notify<PIPE_V, PIPE_MTE3>(PipeEvent<PIPE_V, PIPE_MTE3>{out + 2u});
            sentinel_v_pending[out] = true;
            return out;
        }
    }

    __aicore__ bool reduce_sentinel_commit(uint32_t t, uint32_t out) {
        if constexpr (RMS || std::is_same_v<Out, float>) {
            (void)t; (void)out;
            return false;
        } else {
            if (out >= 2u || !sentinel_v_pending[out]) return false;
            deep_gemm::wait<PIPE_V, PIPE_S>(PipeEvent<PIPE_V, PIPE_S>{out});
            asc_sync_data_barrier(DSB_UB);
            __asm__ __volatile__("" ::: "memory");
            const uint16_t sentinel_max =
                reinterpret_cast<volatile __ubuf__ uint16_t*>(uintptr_t{kSentinelStatusOffset})[out];
            deep_gemm::wait<PIPE_V, PIPE_MTE3>(PipeEvent<PIPE_V, PIPE_MTE3>{out + 2u});
            sentinel_v_pending[out] = false;
            if (sentinel_max == kCombineSentinelBF16) return false;
            auto* output = reinterpret_cast<__ubuf__ Out*>(static_cast<uintptr_t>(ub.output[out]));
            copy_ub_to_gm(reinterpret_cast<__gm__ Out*>(run.output_y) + uint64_t{t} * run.shape.hidden,
                output, 1, run.shape.hidden, uint64_t{run.shape.hidden} * sizeof(Out),
                asc_store_l2_cache_mode::NOTALLOC_CLEAN);
            deep_gemm::notify<PIPE_MTE3, PIPE_V>(PipeEvent<PIPE_MTE3, PIPE_V>{out + 2u});
            output_used[out] = true;
            ++task_index;
            return true;
        }
    }

    __aicore__ void reset_inactive_bank(uint32_t reduce_id, uint32_t num_reducers) {
        if constexpr (RMS || std::is_same_v<Out, float>) {
            (void)reduce_id; (void)num_reducers;
            return;
        } else {
            if (!ub.ok || !num_reducers || reduce_id >= num_reducers) return;
            // Write 32B 0xFFFF sentinels to the TAIL (+480..511) of every physically
            // 512B-aligned GM chunk (4x fewer MTE3 transactions than 128B stride).
            constexpr uint32_t kChunkBytes = kCombineReturnRowAlignBytes;
            constexpr uint32_t kTailOffset = kChunkBytes - 32u;
            const uint32_t row_stride = static_cast<uint32_t>(return_row_stride_bytes(run.shape.hidden));
            const uint32_t chunks_per_row = row_stride >> 9u;
            if (!chunks_per_row) return;
            // Called at the start of reduce_sentinel (before any prefetch/reduce),
            // so ub.input[0] is 512B-aligned and completely idle.
            auto* tmpl_u32 = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(ub.input[0]));
            auto* tmpl_u8 = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(ub.input[0]));
            mega_moe::vf_fill_sentinel<sizeof(vector_uint32_t)>(tmpl_u32);
            fence<PIPE_V, PIPE_MTE3>(4u);

            // Use 32-bit counters and power-of-2 burst step (32768 < 65535) so
            // LLVM CCE never lowers 64-bit udiv / trip-count to __multi3.
            constexpr uint32_t kBurstMax = 32768u;
            const uint32_t total_ret_rows = run.shape.num_topk * run.shape.num_max_tokens_per_rank;
            const uint32_t ret_per = (total_ret_rows + num_reducers - 1u) / num_reducers;
            const uint32_t ret_begin = reduce_id * ret_per;
            const uint32_t ret_end = (ret_begin + ret_per < total_ret_rows) ? (ret_begin + ret_per) : total_ret_rows;
            if (ret_begin < ret_end) {
                uint32_t rem = (ret_end - ret_begin) * chunks_per_row;
                uint64_t addr = run.workspace_base + run.regions.return_buf.offset +
                    return_bank_offset(run.shape, run.epoch, true) + uint64_t{ret_begin} * row_stride + kTailOffset;
                while (rem > 0u) {
                    const uint32_t n = rem < kBurstMax ? rem : kBurstMax;
                    asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(addr), tmpl_u8,
                                         static_cast<uint16_t>(n), 32u, asc_store_l2_cache_mode::NOTALLOC_CLEAN,
                                         kChunkBytes, 0u);
                    addr += uint64_t{n} << 9u;
                    rem -= n;
                }
            }
            if (run.shape.num_shared_experts && run.regions.shared_out.bytes > 0u) {
                const uint32_t total_sh_rows = run.shape.num_max_tokens_per_rank;
                const uint32_t sh_per = (total_sh_rows + num_reducers - 1u) / num_reducers;
                const uint32_t sh_begin = reduce_id * sh_per;
                const uint32_t sh_end = (sh_begin + sh_per < total_sh_rows) ? (sh_begin + sh_per) : total_sh_rows;
                if (sh_begin < sh_end) {
                    uint32_t rem = (sh_end - sh_begin) * chunks_per_row;
                    uint64_t addr = run.workspace_base + run.regions.shared_out.offset +
                        shared_out_bank_offset(run.shape, run.epoch, true) + uint64_t{sh_begin} * row_stride + kTailOffset;
                    while (rem > 0u) {
                        const uint32_t n = rem < kBurstMax ? rem : kBurstMax;
                        asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(addr), tmpl_u8,
                                             static_cast<uint16_t>(n), 32u, asc_store_l2_cache_mode::NOTALLOC_CLEAN,
                                             kChunkBytes, 0u);
                        addr += uint64_t{n} << 9u;
                        rem -= n;
                    }
                }
            }
            fence<PIPE_MTE3, PIPE_S>(4u);
        }
    }

    __aicore__ void prefetch(uint32_t stage, uint32_t t, const uint32_t* ids, uint32_t count) {
        load_input(stage, t, ids, count, 0, run.shape.hidden);
        prefetched[stage] = true;
    }

    __aicore__ bool reduce(uint32_t t, const uint32_t* ids, uint32_t count) {
        // Engine owns batch and per-token stop checks for both adapters.
        if (!ub.ok) return false;
        const uint32_t out = task_index % 2u;
        if (output_used[out]) {
            deep_gemm::wait<PIPE_MTE3, PIPE_V>(PipeEvent<PIPE_MTE3, PIPE_V>{out + 2u});
            output_used[out] = false;
        }
        auto* output = reinterpret_cast<__ubuf__ Out*>(static_cast<uintptr_t>(ub.output[out]));
        auto* weight = reinterpret_cast<__ubuf__ Out*>(static_cast<uintptr_t>(ub.weight));
        auto* square = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(ub.square));
        if constexpr (RMS) {
            if (!weight_loaded) {
                copy_gm_to_ub(weight, reinterpret_cast<__gm__ Out*>(run.rms_weight),
                    1, run.shape.hidden, uint64_t{run.shape.hidden} * sizeof(Out));
                fence<PIPE_MTE2, PIPE_V>(4u);
                weight_loaded = true;
            }
        }
        uint32_t stage = slice_index % 2u;
        const uint32_t first_q = ub.q < run.shape.hidden ? ub.q : run.shape.hidden;
        if (prefetched[stage]) prefetched[stage] = false;
        else load_input(stage, t, ids, count, 0, first_q);
        for (uint32_t base = 0; base < run.shape.hidden; base += ub.q) {
            const uint32_t remaining = run.shape.hidden - base;
            const uint32_t q = remaining < ub.q ? remaining : ub.q;
            const bool next = remaining > ub.q;
            if (next) {
                const uint32_t tail = remaining - ub.q;
                load_input(stage ^ 1u, t, ids, count, base + ub.q, tail < ub.q ? tail : ub.q);
            }
            deep_gemm::wait<PIPE_MTE2, PIPE_V>(PipeEvent<PIPE_MTE2, PIPE_V>{stage});
            auto* input = reinterpret_cast<__ubuf__ bfloat16_t*>(static_cast<uintptr_t>(ub.input[stage]));
#ifdef DEEP_GEMM_COMBINE_D7
            if (timeline && !task_index && !base)
                DeviceMemOps::store64(&timeline->reduce_emit, DeviceMemOps::now_cycle());
#endif
            mega_moe::vf_combine_reduce<RMS>(input, output + base,
                count + (run.shape.num_shared_experts != 0u), q, square, base == 0u);
            deep_gemm::notify<PIPE_V, PIPE_MTE2>(PipeEvent<PIPE_V, PIPE_MTE2>{stage});
            input_used[stage] = true;
            ++slice_index;
            stage ^= 1u;
        }
        if constexpr (RMS) rms_norm(output, weight, run.shape.hidden, run.rms_eps, square);
        fence<PIPE_V, PIPE_MTE3>(out + 2u);
        copy_ub_to_gm(reinterpret_cast<__gm__ Out*>(run.output_y) + uint64_t{t} * run.shape.hidden,
            output, 1, run.shape.hidden, uint64_t{run.shape.hidden} * sizeof(Out),
            asc_store_l2_cache_mode::NOTALLOC_CLEAN);
        deep_gemm::notify<PIPE_MTE3, PIPE_V>(PipeEvent<PIPE_MTE3, PIPE_V>{out + 2u});
        output_used[out] = true;
        ++task_index;
        return true;
    }

    __aicore__ void finish() {
        for (uint32_t i = 0; i < 2u; ++i) {
            // Stop or invalid metadata may leave a prefetched/launched token unused.
            if (sentinel_v_pending[i]) {
                deep_gemm::wait<PIPE_V, PIPE_S>(PipeEvent<PIPE_V, PIPE_S>{i});
                deep_gemm::wait<PIPE_V, PIPE_MTE3>(PipeEvent<PIPE_V, PIPE_MTE3>{i + 2u});
                sentinel_v_pending[i] = false;
            }
            if (prefetched[i]) {
                deep_gemm::wait<PIPE_MTE2, PIPE_V>(PipeEvent<PIPE_MTE2, PIPE_V>{i});
                prefetched[i] = false;
            }
            if (input_used[i]) {
                deep_gemm::wait<PIPE_V, PIPE_MTE2>(PipeEvent<PIPE_V, PIPE_MTE2>{i});
                input_used[i] = false;
            }
            if (output_used[i]) {
                deep_gemm::wait<PIPE_MTE3, PIPE_V>(PipeEvent<PIPE_MTE3, PIPE_V>{i + 2u});
                output_used[i] = false;
            }
        }
        fence<PIPE_MTE2, PIPE_S>(4u);
        fence<PIPE_MTE3, PIPE_S>(4u);
        slice_index = 0u;
        sentinel_out_index = 0u;
    }
};
}  // namespace deep_gemm::megamoe_pooled::combine
