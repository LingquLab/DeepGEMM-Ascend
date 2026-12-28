#pragma once

// Copyright (c) 2026, MegaMoE Ascend A5 NIC-vs-HBM Contention Microbenchmark.
// Host + Device shared ABI for Ascend A5 (dav-3510, 32 AIC + 64 AIV, TileXR UDMA/URMA).
// Quantifies how local/remote HBM read/write/bidir and L2 traffic affect real URMA NIC
// throughput and tail latency (unidir TX-only / RX-only, bidir, bulk 64 KiB, MegaMoE 5280 B).

#include <cstdint>

namespace a5_nic_bench {

inline constexpr uint32_t kMaxAICores = 32u;
inline constexpr uint32_t kMaxAIVCores = 64u;
inline constexpr uint32_t kMaxNicQps = 16u;
inline constexpr uint32_t kMaxIntAiv = 32u;
inline constexpr uint32_t kCyclesPerUs = 1000u;         // Ascend A5 asc_get_system_cycle() = 1 GHz
inline constexpr uint32_t kCacheLineBytes = 64u;
inline constexpr uint32_t kOutSlotCount = 128u;         // [0..15] NIC, [16..47] IntAIV, [48..79] IntAIC
inline constexpr uint64_t kHandshakeTimeoutCycles = 8000000000ull;  // 8 s safety timeout (never hang NPU)

// Interference probe kinds (calibrated identically to single-NPU a5_mem_microbench)
enum class IntProbeKind : uint32_t {
    kNone = 0u,
    kHbmRead = 1u,          // NOTALLOC_DROP streaming read on 128 MiB HBM ring (pure HBM read)
    kHbmWrite = 2u,         // NOTALLOC_CLEAN streaming write on 128 MiB HBM ring (pure HBM write)
    kHbmBidir = 3u,         // 50% HBM read + 50% HBM write (pure HBM bidirectional)
    kL2HotRead = 4u,        // NORMAL_LAST_VICTIM read on 4 MiB hot L2 (pure L2 read, ~0 HBM)
    kL2HotWrite = 5u,       // NORMAL_FIRST_VICTIM write on 16 MiB ring (L2 write, <=64M dirty cap)
    kPoolWDirty96M = 6u,    // NORMAL_FIRST_VICTIM write on 96 MiB ring (triggers >64M dirty L2->HBM eviction!)
    kPoolWDirty24M = 7u,    // NORMAL_FIRST_VICTIM write on 24 MiB ring (W1[0] non-overflow)
};

// AIC interference modes (runs on 0..32 AIC simultaneously with AIV interference)
enum class AicIntKind : uint32_t {
    kNone = 0u,
    kPoolGL2Read = 1u,      // 32 AIC reading 24 MiB hot L2 (matches Pool G ~5.23 TB/s L2 read)
    kAicHbmRead = 2u,       // 32 AIC NOTALLOC_DROP direct HBM read (~2.48 TB/s pure HBM read)
};

// Traffic direction mode
enum class TrafficMode : uint32_t {
    kUnidir = 0u,           // Sender ranks -> Receiver ranks (decouples TX HBM read vs RX HBM write!)
    kBidir = 1u,            // Both partners send & receive simultaneously (full-duplex NIC)
};

// Per-rank hardware control block in device GM (64B-aligned fields to avoid false sharing)
struct alignas(64) NicSyncCtrl {
    uint32_t int_ready_cnt;
    uint32_t pad0[15];

    uint32_t tx_go;
    uint32_t pad1[15];

    uint32_t tx_ready_cnt;
    uint32_t pad2[15];

    uint64_t t_tx_go_cycle;
    uint64_t pad3[7];

    uint32_t tx_done_cnt;
    uint32_t pad4[15];

    uint32_t meas_window_active;
    uint32_t pad5[15];

    uint32_t stop_flag;
    uint32_t pad6[15];
};
static_assert(sizeof(NicSyncCtrl) == 7u * 64u);

// Cross-rank URMA handshake slots inside registered TileXR symmetric memory (kPayloadOffset + 0)
struct alignas(64) NicUrmaSyncSlots {
    uint64_t tx_seq_src;     // Host pre-writes trial_seq here before kernel launch (8B source for URMA WRITE)
    uint64_t pad0[7];

    uint64_t rx_ready_dst;   // Partner writes trial_seq here once its local interference pool is steady-state
    uint64_t pad1[7];

    uint64_t rx_done_dst;    // Partner writes trial_seq here after draining all data WQEs (ORDERED_COMPLETION)
    uint64_t pad2[7];

    uint64_t rx_ack_dst;     // RX-only partner writes trial_seq here after observing rx_done_dst
    uint64_t pad3[7];
};
static_assert(sizeof(NicUrmaSyncSlots) == 4u * 64u);

inline constexpr uint64_t kSymSyncBytes = 4096ull;  // 4 KiB reserved at head of symmetric payload region

// Per-worker output slot (written once at kernel exit)
struct alignas(64) NicWorkerOut {
    uint64_t t_start;
    uint64_t t_end;
    uint64_t dur_cycles;
    uint64_t bytes_moved;
    uint64_t aux_a;          // NIC: post_cycles (WQE build + SQ write + DB); Int: meas_window_cycles
    uint64_t aux_b;          // NIC: cqe_cycles (pure CQE wait/drain); Int: meas_window_bytes
    uint32_t role;           // 1=NIC_TX, 2=NIC_RX_COORD, 3=INT_AIV, 4=INT_AIC
    uint32_t status;         // 0=OK, non-zero=error/timeout code
};
static_assert(sizeof(NicWorkerOut) == 64u);

// Single kernel argument struct uploaded to GM before each launch
struct alignas(64) NicBenchArgs {
    uint64_t udma_info_gm;         // TileXR::UDMAInfo* (32-QP shared or FullMesh)
    uint64_t local_sym_base;       // local_reg.base + kPayloadOffset
    uint64_t remote_sym_base;      // remote_reg.base + kPayloadOffset (for partner_rank)
    uint64_t tx_buf_off;           // Offset from sym_base for TX payload (>= kSymSyncBytes)
    uint64_t rx_buf_off;           // Offset from sym_base for RX payload (disjoint from tx_buf_off)
    uint64_t total_tx_bytes;       // Total payload bytes per TX rank across all nic_qps
    uint32_t msg_bytes;            // Bytes per URMA WRITE WQE (e.g. 5280, 21120, 65536, 262144)
    uint32_t wqe_batch;            // WQEs per doorbell batch (1..16, default 16)

    uint32_t rank;
    uint32_t world;
    uint32_t partner_rank;
    uint32_t nic_qps;              // 1..16 active QPs (placed on high blocks 31..32-nic_qps AIV1)
    uint32_t qp_ids[kMaxNicQps];   // Physical QP id in udma_info_gm for worker w = 0..nic_qps-1

    uint32_t am_sender;            // 1 if this rank sends data payload
    uint32_t am_receiver;          // 1 if this rank receives data payload
    uint32_t traffic_mode;         // TrafficMode
    uint32_t pad_align0;

    uint64_t trial_seq;            // Strictly monotonic per-trial sentinel (>= 1)

    // Interference configuration on THIS rank (allows TX-only / RX-only / Both!)
    uint32_t int_aiv_probe;        // IntProbeKind
    uint32_t int_aiv_cores;        // 0..32 (placed on AIV0 block 0..int_aiv_cores-1; <=32-nic_qps is 100% block-isolated!)
    uint32_t int_aic_kind;         // AicIntKind
    uint32_t int_aic_cores;        // 0..32 AIC cores
    uint32_t int_backoff_cyc;      // Optional pacing cycles per 64 KiB chunk (0 = full speed)
    uint32_t flags;                // bit0: ordered_all_batches, bit1: wqe_store_notalloc (0=kWriteThroughShare, 1=NOTALLOC_CLEAN)

    uint64_t int_buf_a_gm;         // 128 MiB HBM read buffer
    uint64_t int_buf_b_gm;         // 128 MiB HBM write / dirty L2 overflow buffer
    uint64_t int_hot_l2_gm;        // 24 MiB hot L2 working set buffer
    uint64_t int_buf_bytes;        // 128 MiB

    uint64_t sync_ctrl_gm;         // NicSyncCtrl*
    uint64_t out_slots_gm;         // NicWorkerOut[kOutSlotCount]
};

}  // namespace a5_nic_bench
