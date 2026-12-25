#pragma once

// Copyright (c) 2026, MegaMoE Single-NPU Memory Contention Microbenchmark Suite.
// Host + Device shared ABI for Ascend A5 (dav-3510, 32 AIC + 64 AIV).
// Implements Step 0 (a/b/c), Step 1 (a/b), Step 2 (a/b), Step 3 (a/b),
// Step 4 (a/b/c/d composite W+G+C+Poll), and Step 5 (a/b atomic & topk_weights).

#include <cstdint>

namespace a5_mem_bench {

inline constexpr uint32_t kMaxAICores = 32u;
inline constexpr uint32_t kMaxAIVCores = 64u;
inline constexpr uint32_t kCyclesPerUs = 1000u;  // Ascend A5 system cycle counter (~1 GHz)
inline constexpr uint32_t kCacheLineBytes = 64u;

// Real Dispatch / GMM1 geometry from commit 8c5164f (T=1024, P=6, E=384, L=6, H=5120, I=2304)
inline constexpr uint32_t kNumTokens = 1024u;
inline constexpr uint32_t kTopK = 6u;
inline constexpr uint32_t kTopkElems = kNumTokens * kTopK;                       // 6144
inline constexpr uint32_t kTopkIdxBytes = kTopkElems * sizeof(uint64_t);         // 49152 B (48 KiB)
inline constexpr uint32_t kTopkWgtBytes = kTopkElems * sizeof(float);            // 24576 B (24 KiB)
inline constexpr uint32_t kHidden = 5120u;                                       // FP8 bytes/row
inline constexpr uint32_t kSfBytes = 160u;                                       // 5120 / 32 = 160 B/row
inline constexpr uint32_t kRowStrideBytes = kHidden + kSfBytes;                  // 5280 B/row
inline constexpr uint32_t kBlockM = 128u;                                        // 128 rows/block
inline constexpr uint32_t kBlockXBytes = kBlockM * kHidden;                      // 655360 B (640 KiB)
inline constexpr uint32_t kBlockSfBytes = kBlockM * kSfBytes;                    // 20480 B (20 KiB)
inline constexpr uint32_t kBlockPayloadBytes = kBlockM * kRowStrideBytes;        // 675840 B (660 KiB)
inline constexpr uint32_t kGmmBlockK = 256u;
inline constexpr uint32_t kGmmKSteps = kHidden / kGmmBlockK;                     // 20 K-steps
inline constexpr uint32_t kCopyRowsPerStage = 4u;                                // COPY_ROWS=4
inline constexpr uint32_t kCopyStages = 3u;                                      // 3-stage UB ring

// Standard interference probes (decoupling HBM read/write vs L2 read vs L2 write-evict)
enum class ProbeKind : uint32_t {
    kNone = 0u,
    kProbeA_HbmRead = 1u,       // NOTALLOC_DROP streaming read on >=128 MiB (pure HBM read)
    kProbeB_HbmWrite = 2u,      // NOTALLOC_CLEAN streaming write on >=128 MiB (pure HBM write)
    kProbeC_L2HotRead = 3u,     // NORMAL_LAST_VICTIM repeated read on 4 MiB hot L2 region (pure L2 read)
    kProbeD_L2WriteEvict = 4u,  // NORMAL_FIRST_VICTIM streaming write on 64 MiB (L2 write + dirty writeback)
    kProbeN_NicSim = 5u,        // Half AIVs Probe A + half AIVs Probe B (simulates 64P URMA NIC HBM floor)
    kProbeW_WeightSim = 6u,     // Pool W W1[1] sim: NOTALLOC_KEEP 11.25 MiB HBM read + NORMAL_FIRST_VICTIM 22.5 MiB L2 write
};

// Store cache mode for X1/SF1 (matches DG_SPLIT32_X1_STORE_MODE in cc195b3)
enum class StoreMode : uint32_t {
    kWriteThroughShare = 0u,   // mode 12: L2 + HBM write-through (8c5164f default)
    kNormalLastVictim = 1u,    // Write-Back L2, keep last
    kNotAllocClean = 2u,       // Bypass L2 allocate, direct HBM write
    kNormalFirstVictim = 3u,   // Write-Back L2, evict first
};

// Physical AIV placement mode across the 32 Mix Blocks (each Block = 1 AIC + 2 AIV sharing BIU):
//   0 = kPacked:     logical [0..31] = core 0..15 (AIV0+AIV1 paired); [32..63] = core 16..31 (paired)
//   1 = kSpreadSub0: logical [0..31] = core 0..31 AIV0 (1 AIV/Block, unshared!); [32..63] = core 0..31 AIV1
//   2 = kRealFull5:  1:1 match with full5_distributed_host.cpp:364-378:
//                    logical [0..31]  = core 16..31 (Pool D)
//                    logical [32..47] = core  0..15 AIV0 (Pool W, 1 per Block -> ~1.97 TB/s!)
//                    logical [48..63] = core  0..15 AIV1 (Pool S / Combine)
enum class PlacementMode : uint32_t {
    kPacked = 0u,
    kSpreadSub0 = 1u,
    kRealFull5 = 2u,
};

// Composite stress bitmask for Step 4d / Step 6 (simulating Full5 W + G + C/NIC + Poll + Fragmentation)
inline constexpr uint32_t kCompBitPoolW   = 1u << 0;  // Pool W W1[0]/W1[1] (HBM read + L2 write)
inline constexpr uint32_t kCompBitPoolG   = 1u << 1;  // 32 AICs running SharedGMM1 (~4-5 TB/s L2 read)
inline constexpr uint32_t kCompBitCombine = 1u << 2;  // Combine/NIC bidirectional HBM (R+W)
inline constexpr uint32_t kCompBitPoll10  = 1u << 3;  // 10 AIVs running shared asc_load_dev storm
inline constexpr uint32_t kCompBitFrag1   = 1u << 4;  // DUT reads 1 row at a time (run_len=1 fragmented inbox)

// Step 6b RX full-copy feature flags (carried in args.delay_us)
inline constexpr uint32_t kRxFlagChunkMeta = 1u << 0; // MTE2 load 416 B ChunkMeta before copy
inline constexpr uint32_t kRxFlagRemAtomic = 1u << 1; // dsb_ddr + rem_chunks atomic_add + XReady + pending atomic
inline constexpr uint32_t kRxFlagPoll7e80  = 1u << 2; // 10 pollers zero-backoff every-iter (7e80); else 8c5 (bk64,m15)

// Benchmark step / sub-case selector
enum class BenchCaseId : uint32_t {
    // Step 0: Base calibration & TRUE A5 L2 effective capacity cliff
    kStep0a_ProbeCalib = 0u,
    kStep0b_L2CapSweep = 1u,
    kStep0c_L2CapReadback = 2u,  // 16/32 AIV write S MiB (WB_L2Last) -> 32 AIC readback via copy_gm_to_l1

    // Step 1: t=0 48 KiB topk_idx broadcast read (same vs distinct addr, cold vs hot, + probes)
    kStep1_TopkBcast = 10u,

    // Step 2: Frontend bind() 34 scalar loads vs PIPE_MTE2+PIPE_V overlap & probe sensitivity
    kStep2a_OverlapDecomp = 20u,
    kStep2b_BindUnderProbe = 21u,

    // Step 3: RX control-plane polling (Helper asc_load_dev & Owner asc_ldcg) vs 4-AIV victim copy
    kStep3a_HelperPoll = 30u,
    kStep3b_OwnerProbe = 31u,

    // Step 4: X1/SF1 copy (Producer AIV), GMM1 left-matrix read (Consumer AIC), & Composite W+G+C+Poll
    kStep4a_X1Copy = 40u,        // Producer AIV copy: K=1,2,4,8 / multi-block / StoreMode x Probes
    kStep4c_X1HandoffGmm = 42u,  // Producer AIV write -> optional delay+flush -> Consumer K_aic AIC read
    kStep4d_X1Composite = 43u,   // 4-AIV X1 copy under composite W + G(32 AIC) + C/NIC + 10-core Poll + Frag

    // Step 5: topk_weights (24 KiB) & multi-core GM atomic_add / atomic_cas duration scaling
    kStep5a_TopkWeights = 50u,
    kStep5b_AtomicScale = 51u,

    // Step 6: Root-cause closure suite (A1 TX e0 WQE flush, A2+A3 RX full copy+atomics+M3, A4 96-core cold startup, A5 Pool W barrier)
    kStep6a_TxE0Flush = 60u,
    kStep6b_RxFullCopy = 61u,
    kStep6c_Cold96Startup = 62u,
    kStep6d_PoolWBarrier = 63u,
};

// Matches DispatchTileXRChannel 128 B (2 cache lines) in commit 8c5164f transport.hpp
struct alignas(64) CompactChannelSim {
    uint64_t magic;
    uint64_t info;
    uint32_t qp;
    uint32_t sq_depth;
    uint64_t peer_cache;
    uint64_t sq_ctx;
    uint64_t cq_ctx;
    uint64_t sq_buf_addr;
    uint64_t sq_head_addr;
    uint64_t sq_tail_addr;
    uint64_t sq_wqe_cnt_addr;
    uint64_t cq_buf_addr;
    uint64_t cq_tail_addr;
    uint64_t local_token_hi;
    uint32_t cq_depth;
    uint32_t pad[3];
};
static_assert(sizeof(CompactChannelSim) == 128u);

// Per-core isolated 64 B output slot (ZERO false sharing across cores)
struct alignas(64) WorkerOutSlot {
    uint64_t t_start;
    uint64_t t_end;
    uint64_t dur_cycles;
    uint64_t bytes_moved;
    uint64_t aux_cycles_a;  // Step-specific secondary metric A (e.g., poll count, bind dur, producer dur)
    uint64_t aux_cycles_b;  // Step-specific secondary metric B (e.g., wait PIPE_V dur, consumer dur)
    uint64_t sink;          // anti-DCE checksum sink (written once after timing ends)
    uint32_t role;          // 0=idle, 1=DUT_AIV, 2=Interferer_AIV, 3=DUT_AIC, 4=Poller_AIV, 5=Interferer_AIC
    uint32_t status;        // 0=ok
};
static_assert(sizeof(WorkerOutSlot) == 64u);

// Cache-line-separated synchronization control block (each counter on its own 64 B line!)
struct alignas(64) BenchSyncCtrl {
    alignas(64) uint32_t int_ready_cnt;
    alignas(64) uint32_t dut_ready_cnt;
    alignas(64) uint32_t dut_done_cnt;
    alignas(64) uint32_t producer_done_cnt;
    alignas(64) uint32_t consumer_ready_cnt;
    alignas(64) uint32_t shared_poll_target;  // Step 3a/4d/6b shared 64 B line (simulates kCtrlBarrier5DoneCount)
    alignas(64) uint32_t atomic_target;       // Step 5b single 64 B line for atomic_add / atomic_cas
    alignas(64) uint32_t rem_chunks_blk0;     // Step 6b block 0 rem_chunks counter (isolated 64 B line)
    alignas(64) uint32_t rem_chunks_blk1;     // Step 6b block 1 rem_chunks counter (isolated 64 B line)
    alignas(64) uint32_t pending_blocks_cnt;  // Step 6b kCtrlCopyBlocksPending counter (isolated 64 B line)
    alignas(64) uint32_t x_ready_blk0;        // Step 6b block 0 XReady signal
    alignas(64) uint32_t x_ready_blk1;        // Step 6b block 1 XReady signal
    alignas(64) uint32_t poolw_barrier_cnt;   // Step 6d Pool W weights/engine.hpp:639 barrier counter
    alignas(64) uint64_t t_go_cycle;
    alignas(64) uint64_t t_consumer_go_cycle;
    alignas(64) uint64_t t_int_start_cycle;
    alignas(64) uint64_t t_int_end_cycle;
};

// Unified kernel launch argument struct (passed via device GM pointer to avoid stack/arg bloat)
struct alignas(64) BenchArgs {
    uint32_t case_id;          // BenchCaseId
    uint32_t sub_mode;         // Case-specific sub-mode (or Step 4d composite_mask)
    uint32_t dut_cores;        // Active DUT cores (AIV or AIC depending on case)
    uint32_t dut_aux_cores;    // Secondary DUT / Poller cores (Step 3a: N_poll; Step 4c: 4 AIV producers)
    uint32_t int_probe;        // ProbeKind
    uint32_t int_cores;        // Active interferer AIV cores
    uint32_t int_backoff_cyc;  // Interferer or Poller backoff cycles (Step 3a/3b: poll backoff)
    uint32_t store_mode;       // StoreMode (Step 4)
    uint32_t l2_read_mode;     // 0=NORMAL_LAST_VICTIM, 1=NORMAL_FIRST_VICTIM, 2=NOTALLOC_DROP
    uint32_t cold_l2;          // 0=hot (prewarmed), 1=cold (flushed prior to launch)
    uint32_t same_addr;        // Step 1: 1=same 48K, 0=distinct; Step 3a: 1=shared line, 0=private lines
    uint32_t iters;            // Inner repeat count (Step 0a / Step 5b atomics per core)
    uint32_t num_blocks;       // Step 4a: concurrent blocks (1..6)
    uint32_t delay_us;         // Step 4c: gap between AIV write and AIC read (0 or 25 us)
    uint64_t sweep_bytes;      // Step 0b / 0c: total write/readback volume in bytes (8..128 MiB)
    uint32_t flush_during_gap; // Step 4c: 1=run Probe D during gap; Step 3a: shared_poll_mask (0/3/15/63)
    uint32_t placement_mode;   // PlacementMode (0=Packed, 1=SpreadSub0, 2=RealFull5)

    // Device GM buffer addresses (all >= 256 B aligned)
    uint64_t sync_ctrl_gm;     // BenchSyncCtrl*
    uint64_t aiv_out_gm;       // WorkerOutSlot[64]
    uint64_t aic_out_gm;       // WorkerOutSlot[32]
    uint64_t dut_src_gm;       // Primary DUT source buffer (topk_idx / inbox / topk_weights)
    uint64_t dut_dst_gm;       // Primary DUT destination buffer (x1_pool / CompactChannelSim)
    uint64_t dut_aux_gm;       // Secondary DUT buffer (sf1_pool / queue scalars / private poll slots)
    uint64_t int_buf_a_gm;     // Interferer large buffer A (256 MiB: Probe A, L2 flush, Step 0c)
    uint64_t int_buf_b_gm;     // Interferer large buffer B (128 MiB: Probe B, Probe D, Pool W write)
    uint64_t int_hot_l2_gm;    // Interferer hot L2 buffer (32 MiB: Probe C & 32-AIC Pool G SharedGMM1)
    uint64_t int_buf_bytes;    // Size of int_buf_b_gm (128 MiB)
};

}  // namespace a5_mem_bench
