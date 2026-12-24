#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// MegaMoE v2 GMM pool Ascend A5 AIC kernel and optional per-AIC event trace.
//
// Features:
//   - Centralized cross-module geometry (kBlockM=128, kBlockN=512, kBlockK=256 from common.hpp).
//   - Reuses DeepGEMM-Ascend verified L1/L0/Fixpipe primitives (deep_gemm/ascend.hpp).
//   - Strict MM-002 memory visibility:
//       * Explicit PIPE_MTE2 -> PIPE_S wait before retiring reads (W1Free/W2Free/GDone).
//       * Explicit PIPE_FIX -> PIPE_S + DSB_DDR + asc_store_dev before GUReady/ZReady.
//   - Strict MM-003 X2/SF2 physical stride Jmax = max(I, F*I) for both routed and shared blocks.
//   - Strict MM-012 zero-copy shared GMM1 input directly from RunConfig::input_x / input_x_sf.
//   - Configurable optimization toggles:
//       * cfg.gmm_dynamic_l2_evict (Opt-3): NORMAL_FIRST_VICTIM on last reader of weight pool
//         (never NOTALLOC_DROP: W1Pool/W2Pool lines written by AIV MTE3 are dirty in L2, and
//         NOTALLOC_DROP discards dirty lines without writeback, corrupting concurrent sibling blocks).
//       * cfg.gmm_deferred_fix_publish (Opt-4): overlap GMM1 Fixpipe drain with next GMM1 tile's
//         MTE2/MMA; flushed before any GMM2 task (prevents ActReady deadlock) and on idle/exit.
//       * Compile-time kEnableTrace: zero-overhead per-AIC hardware cycle trace when disabled.

#include <cstdint>

#include <deep_gemm/megamoe_pooled/common.hpp>
#include <deep_gemm/megamoe_pooled/gmm/gmm_scheduler.hpp>

#ifdef __CCE__
#include <c_api/asc_simd.h>
#include <deep_gemm/ascend.hpp>
#endif

namespace deep_gemm::megamoe_pooled {

// -----------------------------------------------------------------------------
// Optional zero-overhead per-AIC event trace (TileXR-inspired)
// -----------------------------------------------------------------------------

inline constexpr uint32_t kGmmTraceCapPerWorker = 1024u;

enum class GmmTraceKind : uint32_t {
    kNone = 0u,
    kGmm1Tile = 1u,
    kGmm2Tile = 2u,
    kSharedGmm1Tile = 3u,
    kSharedGmm2Tile = 4u,
    kActReadyWait = 5u,
    kFixSync = 6u,
    kMte2Retire = 7u,
    kW1ReadySeen = 8u,
    kW2ReadySeen = 9u,
    kW1FreePub = 10u,
    kW2FreePub = 11u,
    kIdleWait = 12u,
};

enum class GmmIdleCause : uint32_t {
    kWaitW1Ready = 1u,
    kWaitW2Ready = 2u,
    kWaitW1AndW2 = 3u,
    kWaitXReady = 4u,
    kWaitTailDrain = 5u,
};

struct alignas(32) GmmTraceEvent {
    uint64_t begin_cycle;
    uint64_t end_cycle;
    uint32_t kind;
    uint32_t slot;
    uint32_t n_tile;
    uint32_t expert;
};
static_assert(sizeof(GmmTraceEvent) == 32u);

struct alignas(128) GmmWorkerTrace {
    uint32_t count;
    uint32_t overflow;
    uint32_t reserved[30];
    GmmTraceEvent events[kGmmTraceCapPerWorker];
};
static_assert(sizeof(GmmWorkerTrace) % 128u == 0u);

struct alignas(128) GmmTraceBuffer {
    GmmWorkerTrace workers[kMaxAICores];
};

template <bool kEnableTrace>
class GmmTrace {
public:
    __aicore__ GmmTrace(__gm__ GmmTraceBuffer* /*buf*/, uint32_t /*worker_id*/) {}
    __aicore__ inline uint64_t now() const { return 0ull; }
    __aicore__ inline void record(uint64_t /*t0*/, uint64_t /*t1*/, GmmTraceKind /*kind*/,
                                  uint32_t /*slot*/, uint32_t /*n_tile*/, uint32_t /*expert*/) {}
    __aicore__ inline void flush_count() {}
};

#ifdef __CCE__
template <>
class GmmTrace<true> {
    __gm__ GmmWorkerTrace* wt_;
    uint32_t count_;
    uint32_t overflow_;

public:
    __aicore__ GmmTrace(__gm__ GmmTraceBuffer* buf, uint32_t worker_id)
        : wt_(buf != nullptr && worker_id < kMaxAICores ? &buf->workers[worker_id] : nullptr),
          count_(0u),
          overflow_(0u) {}

    __aicore__ inline uint64_t now() const {
        return static_cast<uint64_t>(asc_get_system_cycle());
    }

    __aicore__ inline void record(uint64_t t0, uint64_t t1, GmmTraceKind kind,
                                  uint32_t slot, uint32_t n_tile, uint32_t expert) {
        if (wt_ == nullptr) return;
        if (count_ < kGmmTraceCapPerWorker) {
            auto& ev = wt_->events[count_];
            ev.begin_cycle = t0;
            ev.end_cycle = t1;
            ev.kind = static_cast<uint32_t>(kind);
            ev.slot = slot;
            ev.n_tile = n_tile;
            ev.expert = expert;
            ++count_;
        } else {
            ++overflow_;
        }
    }

    __aicore__ inline void flush_count() {
        if (wt_ == nullptr) return;
        asc_sync_data_barrier(DSB_DDR);
        asc_store_dev(&wt_->count, count_);
        asc_store_dev(&wt_->overflow, overflow_);
    }
};

// -----------------------------------------------------------------------------
// Ascend A5 AIC Tile Executor (N512 x K256 Cube pipeline)
// -----------------------------------------------------------------------------

template <bool kEnableTrace = false>
class AicTileExecutor {
public:
    static constexpr uint32_t kNumL0Stages = 2u;
    static constexpr uint32_t kNumL1AStages = 3u;
    static constexpr uint32_t kNumL1BStages = 3u;
    static constexpr uint32_t kNumSFStages = 4u;

    static constexpr uint32_t kMadM = kBlockM;
    static constexpr uint32_t kMadK = L0ASizeBytes / kNumL0Stages / kMadM;
    static constexpr uint32_t kMadN =
        (L0BSizeBytes / kNumL0Stages / kMadK) < 128u ? (L0BSizeBytes / kNumL0Stages / kMadK) : 128u;

    static_assert(kMadM == kBlockM, "MAD_M must equal kBlockM");
    static_assert(kBlockK % kMadK == 0u && kBlockN % kMadN == 0u);
    static_assert(kMadM * kBlockN * sizeof(float) <= L0CSizeBytes);
    static_assert(kNumL1AStages + kNumSFStages <= 8u);

    static constexpr PipeEvent<PIPE_MTE1, PIPE_M> kL0Full{0u};
    static constexpr PipeEvent<PIPE_M, PIPE_MTE1> kL0Empty{0u};
    static constexpr PipeEvent<PIPE_MTE2, PIPE_MTE1> kL1AFull{0u};
    static constexpr PipeEvent<PIPE_MTE2, PIPE_MTE1> kSFFull{kNumL1AStages};
    static constexpr PipeEvent<PIPE_MTE1, PIPE_MTE2> kL1AEmpty{0u};
    static constexpr PipeEvent<PIPE_MTE1, PIPE_MTE2> kSFEmpty{kNumL1AStages};
    static constexpr PipeEvent<PIPE_MTE2, PIPE_S> kMte2Retire{0u};

    static constexpr l1_ptr<float8_e4m3_t, Major::K> kL1A{kBlockM, kBlockK, 0u};
    static constexpr l1_ptr<float8_e4m3_t, Major::K> kL1B{kBlockN, kBlockK, kL1A.offset(kNumL1AStages)};
    static constexpr uint32_t kSFPairsPerKBlock = kBlockK / MX_SF_DIVISOR;
    static constexpr uint32_t kNumSFPairsPerChunk =
        (L1SizeBytes - kL1B.offset(kNumL1BStages)) /
        (kNumSFStages * (kBlockM + kBlockN) * sizeof(int16_t)) /
        kSFPairsPerKBlock * kSFPairsPerKBlock;
    static constexpr l1_ptr<int16_t> kL1SFA{kBlockM, kNumSFPairsPerChunk, kL1B.offset(kNumL1BStages)};
    static constexpr l1_ptr<int16_t> kL1SFB{kBlockN, kNumSFPairsPerChunk, kL1SFA.offset(kNumSFStages)};
    static_assert(kNumSFPairsPerChunk >= kSFPairsPerKBlock && kNumSFPairsPerChunk % kSFPairsPerKBlock == 0u);
    static_assert(kL1SFB.offset(kNumSFStages) <= L1SizeBytes, "AIC L1 buffer overflow");

    // Paired 256x256 (2x128 M, 256 N, 256 K) L1/L0/L0C geometry (2x less weight traffic, 4x larger SF chunks)
    static constexpr uint32_t kBlockN256 = 256u;
    static constexpr uint32_t kMadM256 = kBlockM;   // 128 (each block occupies its own 128KB L0C stage)
    static constexpr uint32_t kMadK256 = 128u;      // 2 L0 stages * (128+128)*128 = 64KB L0A; 2 * 256*128 = 64KB L0B
    static constexpr uint32_t kMadN256 = 256u;      // 2 L0C stages * 128*256*4B = 256KB L0C (100% fill)
    static_assert(kBlockK % kMadK256 == 0u && kBlockN == 2u * kBlockN256);
    static_assert(2u * kMadM256 * kMadN256 * sizeof(float) == L0CSizeBytes);
    static_assert(kNumL0Stages * 2u * kMadM256 * kMadK256 == L0ASizeBytes);
    static_assert(kNumL0Stages * kMadN256 * kMadK256 == L0BSizeBytes);

    static constexpr l1_ptr<float8_e4m3_t, Major::K> kL1A0_256{kBlockM, kBlockK, 0u};
    static constexpr l1_ptr<float8_e4m3_t, Major::K> kL1A1_256{kBlockM, kBlockK, kL1A0_256.offset(kNumL1AStages)};
    static constexpr l1_ptr<float8_e4m3_t, Major::K> kL1B_256{kBlockN256, kBlockK, kL1A1_256.offset(kNumL1AStages)};
    static constexpr uint32_t kNumSFPairsPerChunk256 =
        (L1SizeBytes - kL1B_256.offset(kNumL1BStages)) /
        (kNumSFStages * (2u * kBlockM + kBlockN256) * sizeof(int16_t)) /
        kSFPairsPerKBlock * kSFPairsPerKBlock;
    static constexpr l1_ptr<int16_t> kL1SFA0_256{kBlockM, kNumSFPairsPerChunk256, kL1B_256.offset(kNumL1BStages)};
    static constexpr l1_ptr<int16_t> kL1SFA1_256{kBlockM, kNumSFPairsPerChunk256, kL1SFA0_256.offset(kNumSFStages)};
    static constexpr l1_ptr<int16_t> kL1SFB_256{kBlockN256, kNumSFPairsPerChunk256, kL1SFA1_256.offset(kNumSFStages)};
    static_assert(kNumSFPairsPerChunk256 >= kSFPairsPerKBlock && kNumSFPairsPerChunk256 % kSFPairsPerKBlock == 0u);
    static_assert(kL1SFB_256.offset(kNumSFStages) <= L1SizeBytes, "AIC L1 256x256 buffer overflow");

private:
    struct PendingFix {
        bool active = false;
        bool is_linear1 = false;
        bool is_paired = false;
        uint32_t slot = 0u;
        uint32_t slot2 = 0u;
        __gm__ uint32_t* sig_ptr = nullptr;
        uint32_t value = 0u;
        __gm__ uint32_t* sig_ptr2 = nullptr;
        uint32_t value2 = 0u;
        __gm__ uint32_t* half_done_ptr = nullptr;
        __gm__ uint32_t* done_sig = nullptr;
        uint32_t done_val = 0u;
        event_t evt = static_cast<event_t>(0);
    };

    struct ShapeCache {
        bool valid = false;
        uint32_t H = 0u;
        uint32_t H_sf = 0u;
        uint32_t I = 0u;
        uint32_t F = 0u;
        uint32_t Jmax = 0u;
        uint32_t Amax = 0u;
        uint32_t A_routed = 0u;
        uint32_t A_shared = 0u;
        uint32_t O = 0u;
    };

    GmmTrace<kEnableTrace> trace_;
    uint32_t l1_stage_idx_ = 0u;
    uint32_t sf_stage_idx_ = 0u;
    uint32_t l0a_stage_idx_ = 0u;
    uint32_t l0b_stage_idx_ = 0u;
    bool wait_before_l0a_load_ = true;
    bool last_was_paired_ = false;
    uint32_t fix_evt_toggle_ = 0u;
    PendingFix pending_fix_{};
    ShapeCache shape_cache_{};

    __aicore__ inline event_t next_fix_event() {
        const event_t ev = static_cast<event_t>(fix_evt_toggle_);
        fix_evt_toggle_ ^= 1u;
        return ev;
    }

public:
    __aicore__ AicTileExecutor(__gm__ GmmTraceBuffer* trace_buf, uint32_t worker_id)
        : trace_(trace_buf, worker_id) {
        asc_set_mmad_direction_n();
        notify<PIPE_M, PIPE_MTE1, kNumL0Stages>(kL0Empty);
        notify<PIPE_MTE1, PIPE_MTE2, kNumL1AStages>(kL1AEmpty);
        notify<PIPE_MTE1, PIPE_MTE2, kNumSFStages>(kSFEmpty);
    }

    __aicore__ inline void flush_pending() {
        if (!pending_fix_.active) return;
        const uint64_t t0 = trace_.now();
        asc_sync_wait(PIPE_FIX, PIPE_S, pending_fix_.evt);
        asc_sync_data_barrier(DSB_DDR);
        bool wrote_ready = false;
        if (pending_fix_.is_paired) {
            const uint32_t prev = DeviceMemOps::fetch_add32(pending_fix_.half_done_ptr, 1u);
            if (prev == 1u) {
                asc_sync_data_barrier(DSB_DDR);
                asc_store_dev(pending_fix_.sig_ptr, pending_fix_.value);
                asc_store_dev(pending_fix_.sig_ptr2, pending_fix_.value2);
                wrote_ready = true;
            }
        } else {
            asc_store_dev(pending_fix_.sig_ptr, pending_fix_.value);
            wrote_ready = true;
        }
        if (pending_fix_.done_sig != nullptr) {
            if (wrote_ready) asc_sync_data_barrier(DSB_DDR);
            static_cast<void>(DeviceMemOps::atomic_add32(pending_fix_.done_sig, 1u));
        }
        const uint64_t t1 = trace_.now();
        trace_.record(t0, t1, GmmTraceKind::kFixSync, 0u, 0u, pending_fix_.value);
        pending_fix_.active = false;
        pending_fix_.is_paired = false;
        pending_fix_.done_sig = nullptr;
        pending_fix_.half_done_ptr = nullptr;
    }

    __aicore__ inline bool try_attach_deferred_done_atomic(__gm__ uint32_t* done_tiles_ptr) {
        if (!pending_fix_.active) return false;
        pending_fix_.done_sig = done_tiles_ptr;
        return true;
    }

    __aicore__ inline uint64_t trace_now() const { return trace_.now(); }

    __aicore__ inline void trace_record_raw(
        uint64_t t0, uint64_t t1, uint32_t kind, uint32_t slot, uint32_t n_tile, uint32_t expert
    ) {
        trace_.record(t0, t1, static_cast<GmmTraceKind>(kind), slot, n_tile, expert);
    }

    __aicore__ inline void finish() {
        flush_pending();
        trace_.flush_count();
        asc_sync_pipe(PIPE_ALL);
    }

    template <typename AbortFn, typename PrefetchFn>
    __aicore__ void execute_paired_256x256(
        const RunConfig& cfg, const GmmTask& task, GmmDoneRecord& rec,
        AbortFn&& should_abort, PrefetchFn&& prefetch_next
    ) {
        const bool is_shared = (task.kind == static_cast<uint32_t>(BlockKind::kShared));
        const bool is_linear1 = (task.layer == 1u);
        const uint32_t n_half = task.n_half;
        const uint32_t job_idx = (task.flags >> kGmmTaskJobIdxShift) & kGmmTaskJobIdxMask;

        if (!is_linear1 && pending_fix_.active && pending_fix_.is_linear1 &&
            (pending_fix_.slot == task.slot || pending_fix_.slot == task.slot2 ||
             (pending_fix_.is_paired && (pending_fix_.slot2 == task.slot || pending_fix_.slot2 == task.slot2)))) {
            flush_pending();
        }

        if (!shape_cache_.valid) {
            shape_cache_.H = cfg.shape.hidden;
            shape_cache_.H_sf = cfg.shape.hidden / MX_SF_DIVISOR;
            shape_cache_.I = cfg.shape.intermediate_hidden;
            shape_cache_.F = cfg.shape.num_shared_experts;
            shape_cache_.Jmax = cfg.shape.j_max();
            shape_cache_.Amax = cfg.shape.a_max();
            shape_cache_.A_routed = cfg.shape.a_routed();
            shape_cache_.A_shared = cfg.shape.a_shared();
            shape_cache_.O = cfg.shape.num_z_slices();
            shape_cache_.valid = true;
        }
        const uint32_t H = shape_cache_.H;
        const uint32_t H_sf = shape_cache_.H_sf;
        const uint32_t I = shape_cache_.I;
        const uint32_t F = shape_cache_.F;
        const uint32_t Jmax = shape_cache_.Jmax;
        const uint32_t Amax = shape_cache_.Amax;
        const uint32_t A_routed = shape_cache_.A_routed;
        const uint32_t A_shared = shape_cache_.A_shared;
        const uint32_t O = shape_cache_.O;

        const uint32_t num_k = is_linear1 ? H : (is_shared ? (F * I) : I);
        const uint32_t num_sf_pairs = num_k / MX_SF_DIVISOR;
        const uint32_t valid_m0 = task.valid;
        const uint32_t valid_m1 = task.valid2;
        const uint32_t aligned_valid_m0 = aligned(valid_m0, FRAC_MN);
        const uint32_t aligned_valid_m1 = aligned(valid_m1, FRAC_MN);

        const __gm__ uint8_t* x_base0 = nullptr;
        const __gm__ int16_t* x_sf_base0 = nullptr;
        const __gm__ uint8_t* x_base1 = nullptr;
        const __gm__ int16_t* x_sf_base1 = nullptr;
        uint32_t x_row_stride = 0u;
        uint32_t x_sf_stride = 0u;
        if (is_linear1) {
            if (is_shared) {
                x_base0 = reinterpret_cast<const __gm__ uint8_t*>(static_cast<uintptr_t>(cfg.input_x)) +
                          static_cast<uint64_t>(task.first) * H;
                x_sf_base0 = reinterpret_cast<const __gm__ int16_t*>(static_cast<uintptr_t>(cfg.input_x_sf)) +
                             static_cast<uint64_t>(task.first) * H_sf;
                x_base1 = reinterpret_cast<const __gm__ uint8_t*>(static_cast<uintptr_t>(cfg.input_x)) +
                          static_cast<uint64_t>(task.first2) * H;
                x_sf_base1 = reinterpret_cast<const __gm__ int16_t*>(static_cast<uintptr_t>(cfg.input_x_sf)) +
                             static_cast<uint64_t>(task.first2) * H_sf;
            } else {
                x_base0 = region_ptr<const uint8_t>(cfg.workspace_base, cfg.regions.x1,
                                                    x1_byte_offset(task.slot, 0u, 0u, H));
                x_sf_base0 = region_ptr<const int16_t>(cfg.workspace_base, cfg.regions.sf1,
                                                       sf1_elem_offset(task.slot, 0u, 0u, H) * sizeof(int16_t));
                x_base1 = region_ptr<const uint8_t>(cfg.workspace_base, cfg.regions.x1,
                                                    x1_byte_offset(task.slot2, 0u, 0u, H));
                x_sf_base1 = region_ptr<const int16_t>(cfg.workspace_base, cfg.regions.sf1,
                                                       sf1_elem_offset(task.slot2, 0u, 0u, H) * sizeof(int16_t));
            }
            x_row_stride = H;
            x_sf_stride = H_sf;
        } else {
            x_base0 = region_ptr<const uint8_t>(cfg.workspace_base, cfg.regions.x2,
                                                x2_byte_offset(task.slot, 0u, 0u, 0u, Jmax));
            x_sf_base0 = region_ptr<const int16_t>(cfg.workspace_base, cfg.regions.sf2,
                                                   sf2_byte_offset(task.slot, 0u, 0u, 0u, Jmax));
            x_base1 = region_ptr<const uint8_t>(cfg.workspace_base, cfg.regions.x2,
                                                x2_byte_offset(task.slot2, 0u, 0u, 0u, Jmax));
            x_sf_base1 = region_ptr<const int16_t>(cfg.workspace_base, cfg.regions.sf2,
                                                   sf2_byte_offset(task.slot2, 0u, 0u, 0u, Jmax));
            x_row_stride = Jmax;
            x_sf_stride = kBlockM;
        }

        const __gm__ uint8_t* w_slice_base = nullptr;
        const __gm__ int16_t* wsf_slice_base = nullptr;
        if (is_linear1) {
            if (is_shared) {
                w_slice_base = reinterpret_cast<const __gm__ uint8_t*>(static_cast<uintptr_t>(cfg.shared_w1)) +
                               static_cast<uint64_t>(task.n_tile) * kBlockN * H;
                wsf_slice_base = reinterpret_cast<const __gm__ int16_t*>(static_cast<uintptr_t>(cfg.shared_wsf1)) +
                                 wsf_slice_elem_offset(0u, A_shared, H, task.n_tile, 0u);
            } else {
                const uint32_t wslot = task.expert;
                w_slice_base = region_ptr<const uint8_t>(
                    cfg.workspace_base, cfg.regions.w1_pool,
                    w1_pool_slice_byte_offset(wslot, task.n_tile, 0u, H, I));
                wsf_slice_base = reinterpret_cast<const __gm__ int16_t*>(static_cast<uintptr_t>(cfg.wsf_l1)) +
                                 wsf_slice_elem_offset(task.expert, A_routed, H, task.n_tile, 0u);
            }
        } else {
            if (is_shared) {
                w_slice_base = reinterpret_cast<const __gm__ uint8_t*>(static_cast<uintptr_t>(cfg.shared_w2)) +
                               static_cast<uint64_t>(task.n_tile) * kBlockN * (F * I);
                wsf_slice_base = reinterpret_cast<const __gm__ int16_t*>(static_cast<uintptr_t>(cfg.shared_wsf2)) +
                                 wsf_slice_elem_offset(0u, O, F * I, task.n_tile, 0u);
            } else {
                const uint32_t wslot = task.expert;
                w_slice_base = region_ptr<const uint8_t>(
                    cfg.workspace_base, cfg.regions.w2_pool,
                    w2_pool_slice_byte_offset(wslot, task.n_tile, 0u, H, I));
                wsf_slice_base = reinterpret_cast<const __gm__ int16_t*>(static_cast<uintptr_t>(cfg.wsf_l2)) +
                                 wsf_slice_elem_offset(task.expert, O, I, task.n_tile, 0u);
            }
        }

        __gm__ bfloat16_t* out_dst0 = nullptr;
        __gm__ bfloat16_t* out_dst1 = nullptr;
        uint64_t out_stride_elems = 0ull;
        __gm__ uint32_t* ready_sig0 = nullptr;
        __gm__ uint32_t* ready_sig1 = nullptr;
        const uint64_t half_col_off = static_cast<uint64_t>(n_half) * kBlockN256;
        if (is_linear1) {
            out_dst0 = region_ptr<bfloat16_t>(
                cfg.workspace_base, cfg.regions.gu,
                (gu_elem_offset(task.slot, task.n_tile, 0u, 0u, Amax) + half_col_off) * sizeof(bfloat16_t));
            out_dst1 = region_ptr<bfloat16_t>(
                cfg.workspace_base, cfg.regions.gu,
                (gu_elem_offset(task.slot2, task.n_tile, 0u, 0u, Amax) + half_col_off) * sizeof(bfloat16_t));
            out_stride_elems = kBlockN;
            ready_sig0 = signal_ptr(cfg.workspace_base, cfg.regions.gu_ready,
                                    gu_ready_flat_idx(task.slot, task.n_tile, Amax));
            ready_sig1 = signal_ptr(cfg.workspace_base, cfg.regions.gu_ready,
                                    gu_ready_flat_idx(task.slot2, task.n_tile, Amax));
        } else {
            const bool zero_copy_shared = is_shared && ((cfg.reserved & 131072u) != 0u);
            if (zero_copy_shared) {
                out_dst0 = region_ptr<bfloat16_t>(
                    cfg.workspace_base, cfg.regions.shared_out,
                    (static_cast<uint64_t>(task.first) * H + static_cast<uint64_t>(task.n_tile) * kBlockN +
                     half_col_off) * sizeof(bfloat16_t));
                out_dst1 = region_ptr<bfloat16_t>(
                    cfg.workspace_base, cfg.regions.shared_out,
                    (static_cast<uint64_t>(task.first2) * H + static_cast<uint64_t>(task.n_tile) * kBlockN +
                     half_col_off) * sizeof(bfloat16_t));
            } else {
                out_dst0 = region_ptr<bfloat16_t>(
                    cfg.workspace_base, cfg.regions.z,
                    (z_elem_offset(task.slot, 0u, task.n_tile, 0u, H) + half_col_off) * sizeof(bfloat16_t));
                out_dst1 = region_ptr<bfloat16_t>(
                    cfg.workspace_base, cfg.regions.z,
                    (z_elem_offset(task.slot2, 0u, task.n_tile, 0u, H) + half_col_off) * sizeof(bfloat16_t));
            }
            out_stride_elems = H;
            ready_sig0 = signal_ptr(cfg.workspace_base, cfg.regions.z_ready,
                                    z_ready_flat_idx(task.slot, task.n_tile, O));
            ready_sig1 = signal_ptr(cfg.workspace_base, cfg.regions.z_ready,
                                    z_ready_flat_idx(task.slot2, task.n_tile, O));
        }
        __gm__ uint32_t* half_done_ptr =
            gmm_job_half_done_ptr(gmm_header_ptr(cfg), job_idx, task.n_tile);

        const bool is_last_reader =
            (!is_shared) &&
            ((task.flags & static_cast<uint32_t>(GmmTaskFlags::kIsLastWeightReader)) != 0u);
        const asc_load_l2_cache_mode w_l2_hint =
            (cfg.gmm_dynamic_l2_evict != 0u && is_last_reader)
                ? asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM
                : asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
        const asc_load_l2_cache_mode x_l2_hint = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
        const asc_store_l2_cache_mode out_l2_hint =
            (cfg.gmm_dynamic_l2_evict != 0u && is_linear1)
                ? asc_store_l2_cache_mode::NORMAL_LAST_VICTIM
                : asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM;

        constexpr uint32_t kL0AStageBytes = L0ASizeBytes / kNumL0Stages;
        constexpr uint32_t kL0ASubBytes = kMadM256 * kMadK256;
        constexpr uint32_t kL0BStageBytes = L0BSizeBytes / kNumL0Stages;
        constexpr l0c_ptr<float> l0c256(kMadM256, kMadN256);
        const auto l0c_mad0 = l0c256[0u].as_mad_aligned(aligned_valid_m0, kMadN256);
        const auto l0c_mad1 = l0c256[1u].as_mad_aligned(aligned_valid_m1, kMadN256);

        const uint64_t tile_t0 = trace_.now();
        bool aborted_mid_tile = false;
        const bool all_act_ready_hint =
            (!is_linear1) && ((task.flags & static_cast<uint32_t>(GmmTaskFlags::kAllActReady)) != 0u);
        if (all_act_ready_hint) {
            asc_sync_data_barrier(DSB_DDR);
        }
        // Paired 256x256 issues 2x128x256 Fixpipe stores and 2x more MMA work per K-block:
        // flush late enough (14*256 for GMM1, 6*256 for GMM2, or is_last_k under bit 26 = 67108864)
        // so PIPE_S never stalls on the previous tile's PIPE_FIX.
        const uint32_t early_flush_k =
            ((cfg.reserved & 67108864u) != 0u)
                ? num_k
                : (is_linear1 ? (14u * kBlockK) : (6u * kBlockK));
        // GMM1 and all-ActReady GMM2 load 32 SF pairs (K=2048) per chunk;
        // streaming GMM2 reads only 4 SF pairs (K=256) after each ActReady[s, k_block].
        const uint32_t eff_sf_chunk =
            (is_linear1 || all_act_ready_hint) ? kNumSFPairsPerChunk256 : kSFPairsPerKBlock;
        const uint64_t w_half_byte_off = static_cast<uint64_t>(n_half) * (kBlockN256 * 32u);

        for (uint32_t k_idx = 0u; k_idx < num_k; k_idx += kBlockK) {
            const uint32_t valid_k = (k_idx + kBlockK <= num_k) ? kBlockK : (num_k - k_idx);
            const uint32_t k_block = k_idx / kBlockK;
            const uint32_t sf_pair_idx = k_idx / MX_SF_DIVISOR;
            const uint32_t num_chunk_pairs =
                (sf_pair_idx + eff_sf_chunk <= num_sf_pairs)
                    ? eff_sf_chunk
                    : (num_sf_pairs - sf_pair_idx);

            // 1. Load half-N (256 cols) of NZ weights & WSF into L1B_256 / L1SFB_256
            wait<PIPE_MTE1, PIPE_MTE2>(kL1AEmpty, l1_stage_idx_);
            asc_set_gm2l1_loop_size(1, 1);
            asc_copy_gm2l1_align(
                kL1B_256[l1_stage_idx_].template ptr<uint8_t>(),
                const_cast<__gm__ uint8_t*>(w_slice_base + static_cast<uint64_t>(k_idx) * kBlockN + w_half_byte_off),
                valid_k / 32u, kBlockN256 * 32u, 0, 0, false,
                w_l2_hint,
                kBlockN * 32u, kBlockN256 * 32u);

            const bool load_sf_chunk = (sf_pair_idx % eff_sf_chunk == 0u);
            if (load_sf_chunk) {
                wait<PIPE_MTE1, PIPE_MTE2>(kSFEmpty, sf_stage_idx_);
                copy_gm_to_l1_mx(
                    kL1SFB_256[sf_stage_idx_],
                    gm_ptr<int16_t, Major::MN>(
                        kBlockN,
                        reinterpret_cast<uintptr_t>(wsf_slice_base + static_cast<uint64_t>(sf_pair_idx) * kBlockN +
                                                    half_col_off)),
                    kBlockN256, num_chunk_pairs, w_l2_hint);
            }

            // 2. For GMM2, wait on BOTH ActReady[s0, k_block] == gen0 and ActReady[s1, k_block] == gen1
            //    (skipped when dispatcher already verified all ActReady slices for both blocks).
            if (!is_linear1 && !all_act_ready_hint) {
                __gm__ uint32_t* act_sig0 = signal_ptr(cfg.workspace_base, cfg.regions.act_ready,
                                                       act_ready_flat_idx(task.slot, k_block, Amax));
                __gm__ uint32_t* act_sig1 = signal_ptr(cfg.workspace_base, cfg.regions.act_ready,
                                                       act_ready_flat_idx(task.slot2, k_block, Amax));
                uint32_t obs0 = asc_load_dev(act_sig0);
                uint32_t obs1 = asc_load_dev(act_sig1);
                if (obs0 != task.gen || obs1 != task.gen2) {
                    if (pending_fix_.active) flush_pending();
                    const uint64_t wt0 = trace_.now();
                    while (obs0 != task.gen || obs1 != task.gen2) {
                        if (obs0 != task.gen && obs0 != 0u && obs0 + 1u != task.gen) {
                            rec.err_code = static_cast<uint32_t>(ErrorCode::kGenerationError);
                            rec.err_obj_kind = static_cast<uint32_t>(ObjectKind::kLogicalBlock);
                            rec.err_obj_id = task.b;
                            rec.err_expected = task.gen;
                            rec.err_observed = obs0;
                            aborted_mid_tile = true;
                            break;
                        }
                        if (obs1 != task.gen2 && obs1 != 0u && obs1 + 1u != task.gen2) {
                            rec.err_code = static_cast<uint32_t>(ErrorCode::kGenerationError);
                            rec.err_obj_kind = static_cast<uint32_t>(ObjectKind::kLogicalBlock);
                            rec.err_obj_id = task.b2;
                            rec.err_expected = task.gen2;
                            rec.err_observed = obs1;
                            aborted_mid_tile = true;
                            break;
                        }
                        if (should_abort()) {
                            aborted_mid_tile = true;
                            break;
                        }
                        DeviceMemOps::backoff(16u);
                        if (obs0 != task.gen) obs0 = asc_load_dev(act_sig0);
                        if (obs1 != task.gen2) obs1 = asc_load_dev(act_sig1);
                    }
                    trace_.record(wt0, trace_.now(), GmmTraceKind::kActReadyWait,
                                  task.slot, k_block, task.expert);
                }
                if (aborted_mid_tile) {
                    notify<PIPE_MTE2, PIPE_MTE1>(kL1AFull, l1_stage_idx_);
                    wait<PIPE_MTE2, PIPE_MTE1>(kL1AFull, l1_stage_idx_);
                    notify<PIPE_MTE1, PIPE_MTE2>(kL1AEmpty, l1_stage_idx_);
                    l1_stage_idx_ = (l1_stage_idx_ + 1u) % kNumL1AStages;
                    if (load_sf_chunk) {
                        notify<PIPE_MTE2, PIPE_MTE1>(kSFFull, sf_stage_idx_);
                        wait<PIPE_MTE2, PIPE_MTE1>(kSFFull, sf_stage_idx_);
                        notify<PIPE_MTE1, PIPE_MTE2>(kSFEmpty, sf_stage_idx_);
                        sf_stage_idx_ = (sf_stage_idx_ + 1u) % kNumSFStages;
                    }
                    break;
                }
                asc_sync_data_barrier(DSB_DDR);
            }

            // 3. Load both paired blocks' activations & scale factors into L1A0/L1A1 & L1SFA0/L1SFA1
            copy_gm_to_l1(
                kL1A0_256[l1_stage_idx_],
                gm_ptr<float8_e4m3_t, Major::K>(x_row_stride, reinterpret_cast<uintptr_t>(x_base0 + k_idx)),
                valid_m0, valid_k, x_l2_hint);
            copy_gm_to_l1(
                kL1A1_256[l1_stage_idx_],
                gm_ptr<float8_e4m3_t, Major::K>(x_row_stride, reinterpret_cast<uintptr_t>(x_base1 + k_idx)),
                valid_m1, valid_k, x_l2_hint);
            notify<PIPE_MTE2, PIPE_MTE1>(kL1AFull, l1_stage_idx_);

            if (load_sf_chunk) {
                if (is_linear1) {
                    copy_gm_to_l1_mx(
                        kL1SFA0_256[sf_stage_idx_],
                        gm_ptr<int16_t, Major::K>(x_sf_stride, reinterpret_cast<uintptr_t>(x_sf_base0 + sf_pair_idx)),
                        valid_m0, num_chunk_pairs, x_l2_hint);
                    copy_gm_to_l1_mx(
                        kL1SFA1_256[sf_stage_idx_],
                        gm_ptr<int16_t, Major::K>(x_sf_stride, reinterpret_cast<uintptr_t>(x_sf_base1 + sf_pair_idx)),
                        valid_m1, num_chunk_pairs, x_l2_hint);
                } else {
                    copy_gm_to_l1_mx(
                        kL1SFA0_256[sf_stage_idx_],
                        gm_ptr<int16_t, Major::MN>(
                            x_sf_stride,
                            reinterpret_cast<uintptr_t>(x_sf_base0 + static_cast<uint64_t>(sf_pair_idx) * kBlockM)),
                        valid_m0, num_chunk_pairs, x_l2_hint);
                    copy_gm_to_l1_mx(
                        kL1SFA1_256[sf_stage_idx_],
                        gm_ptr<int16_t, Major::MN>(
                            x_sf_stride,
                            reinterpret_cast<uintptr_t>(x_sf_base1 + static_cast<uint64_t>(sf_pair_idx) * kBlockM)),
                        valid_m1, num_chunk_pairs, x_l2_hint);
                }
                notify<PIPE_MTE2, PIPE_MTE1>(kSFFull, sf_stage_idx_);
            }

            // 4. L1 -> L0 -> Cube MMA (2 K-substeps of 128, L0B 256x128 reused across both M=128 blocks!)
            wait<PIPE_MTE2, PIPE_MTE1>(kL1AFull, l1_stage_idx_);
            for (uint32_t k_mad_idx = 0u; k_mad_idx < valid_k; k_mad_idx += kMadK256) {
                const uint32_t sf_pair_in_chunk =
                    (sf_pair_idx + k_mad_idx / MX_SF_DIVISOR) % eff_sf_chunk;
                const auto l0a_mad0 = l0a_ptr<float8_e4m3_t>(
                    kMadM256, kMadK256, l0b_stage_idx_ * kL0AStageBytes).as_mad_aligned(aligned_valid_m0, kMadK256);
                const auto l0a_mad1 = l0a_ptr<float8_e4m3_t>(
                    kMadM256, kMadK256, l0b_stage_idx_ * kL0AStageBytes + kL0ASubBytes)
                    .as_mad_aligned(aligned_valid_m1, kMadK256);
                const auto l0b_stage = l0b_ptr<float8_e4m3_t>(
                    kMadN256, kMadK256, l0b_stage_idx_ * kL0BStageBytes);

                wait<PIPE_M, PIPE_MTE1>(kL0Empty, l0b_stage_idx_);
                copy_l1_to_l0b(l0b_stage, kL1B_256[l1_stage_idx_], 0u, k_mad_idx);
                copy_l1_to_l0a(l0a_mad0, kL1A0_256[l1_stage_idx_], 0u, k_mad_idx);
                copy_l1_to_l0a(l0a_mad1, kL1A1_256[l1_stage_idx_], 0u, k_mad_idx);
                if (load_sf_chunk && k_mad_idx == 0u) {
                    wait<PIPE_MTE2, PIPE_MTE1>(kSFFull, sf_stage_idx_);
                }
                copy_l1_to_l0b_mx(l0b_stage, kL1SFB_256[sf_stage_idx_], 0u, sf_pair_in_chunk, kMadK256);
                copy_l1_to_l0a_mx(l0a_mad0, kL1SFA0_256[sf_stage_idx_], 0u, sf_pair_in_chunk, kMadK256);
                copy_l1_to_l0a_mx(l0a_mad1, kL1SFA1_256[sf_stage_idx_], 0u, sf_pair_in_chunk, kMadK256);

                notify<PIPE_MTE1, PIPE_M>(kL0Full, l0b_stage_idx_);
                wait<PIPE_MTE1, PIPE_M>(kL0Full, l0b_stage_idx_);

                const bool is_first_k = (k_idx + k_mad_idx == 0u);
                const bool is_last_k = (k_idx + k_mad_idx + kMadK256 == num_k);

                mad(l0c_mad0, l0a_mad0, l0b_stage, aligned_valid_m0, kMadN256, kMadK256,
                    is_last_k ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP,
                    is_first_k);
                if (is_last_k) {
                    if (pending_fix_.active) flush_pending();
                    copy_l0c_to_gm(out_dst0, l0c_mad0, valid_m0, kMadN256, out_stride_elems, out_l2_hint);
                }
                mad(l0c_mad1, l0a_mad1, l0b_stage, aligned_valid_m1, kMadN256, kMadK256,
                    is_last_k ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP,
                    is_first_k);
                notify<PIPE_M, PIPE_MTE1>(kL0Empty, l0b_stage_idx_);
                l0b_stage_idx_ = (l0b_stage_idx_ + 1u) % kNumL0Stages;

                if (is_last_k) {
                    copy_l0c_to_gm(out_dst1, l0c_mad1, valid_m1, kMadN256, out_stride_elems, out_l2_hint);
                }
            }

            // 5. Release L1/SF credits
            notify<PIPE_MTE1, PIPE_MTE2>(kL1AEmpty, l1_stage_idx_);
            l1_stage_idx_ = (l1_stage_idx_ + 1u) % kNumL1AStages;
            if ((sf_pair_idx + kSFPairsPerKBlock) % eff_sf_chunk == 0u ||
                k_idx + valid_k == num_k) {
                notify<PIPE_MTE1, PIPE_MTE2>(kSFEmpty, sf_stage_idx_);
                sf_stage_idx_ = (sf_stage_idx_ + 1u) % kNumSFStages;
            }
            if (pending_fix_.active && k_idx == early_flush_k) {
                flush_pending();
            }
        }

        const bool skip_mte2_retire = ((cfg.reserved & 32768u) != 0u) && !aborted_mid_tile;
        if (skip_mte2_retire) {
            prefetch_next();
        } else {
            notify<PIPE_MTE2, PIPE_S>(kMte2Retire);
            if (!aborted_mid_tile) prefetch_next();
            const uint64_t mt0 = trace_.now();
            wait<PIPE_MTE2, PIPE_S>(kMte2Retire);
            trace_.record(mt0, trace_.now(), GmmTraceKind::kMte2Retire,
                          task.slot, task.n_tile, task.expert);
        }

        if (aborted_mid_tile) {
            flush_pending();
            return;
        }

        const event_t fev = next_fix_event();
        if (cfg.gmm_deferred_fix_publish != 0u) {
            asc_sync_notify(PIPE_FIX, PIPE_S, fev);
            pending_fix_.active = true;
            pending_fix_.is_linear1 = is_linear1;
            pending_fix_.is_paired = true;
            pending_fix_.slot = task.slot;
            pending_fix_.slot2 = task.slot2;
            pending_fix_.sig_ptr = ready_sig0;
            pending_fix_.value = task.gen;
            pending_fix_.sig_ptr2 = ready_sig1;
            pending_fix_.value2 = task.gen2;
            pending_fix_.half_done_ptr = half_done_ptr;
            pending_fix_.done_sig = nullptr;
            pending_fix_.done_val = 0u;
            pending_fix_.evt = fev;
        } else {
            const uint64_t ft0 = trace_.now();
            asc_sync_notify(PIPE_FIX, PIPE_S, fev);
            asc_sync_wait(PIPE_FIX, PIPE_S, fev);
            asc_sync_data_barrier(DSB_DDR);
            const uint32_t prev = DeviceMemOps::fetch_add32(half_done_ptr, 1u);
            if (prev == 1u) {
                asc_sync_data_barrier(DSB_DDR);
                asc_store_dev(ready_sig0, task.gen);
                asc_store_dev(ready_sig1, task.gen2);
            }
            trace_.record(ft0, trace_.now(), GmmTraceKind::kFixSync,
                          task.slot, task.n_tile, task.expert);
        }

        const GmmTraceKind tk = is_shared
                                    ? (is_linear1 ? GmmTraceKind::kSharedGmm1Tile : GmmTraceKind::kSharedGmm2Tile)
                                    : (is_linear1 ? GmmTraceKind::kGmm1Tile : GmmTraceKind::kGmm2Tile);
        trace_.record(tile_t0, trace_.now(), tk, task.slot, (task.n_tile << 1u) | n_half, task.expert);
    }

    template <typename AbortFn, typename PrefetchFn>
    __aicore__ void execute_with_prefetch(
        const RunConfig& cfg, const GmmTask& task, GmmDoneRecord& rec,
        AbortFn&& should_abort, PrefetchFn&& prefetch_next
    ) {
        const bool is_paired = ((task.flags & static_cast<uint32_t>(GmmTaskFlags::kIsPaired256)) != 0u);
        if (is_paired != last_was_paired_) {
            flush_pending();
            asc_sync_pipe(PIPE_ALL);
            wait_before_l0a_load_ = true;
            last_was_paired_ = is_paired;
        }
        if (is_paired) {
            execute_paired_256x256(cfg, task, rec, should_abort, prefetch_next);
            return;
        }

        const bool is_shared = (task.kind == static_cast<uint32_t>(BlockKind::kShared));
        const bool is_linear1 = (task.layer == 1u);

        // Only flush a deferred GMM1 GUReady up front if this GMM2 task consumes the SAME block slot
        // (avoids stalling SwiGLU->ActReady on our own block while keeping cross-block/same-layer Fixpipe overlapped).
        if (!is_linear1 && pending_fix_.active && pending_fix_.is_linear1 && pending_fix_.slot == task.slot) {
            flush_pending();
        }

        if (!shape_cache_.valid) {
            shape_cache_.H = cfg.shape.hidden;
            shape_cache_.H_sf = cfg.shape.hidden / MX_SF_DIVISOR;
            shape_cache_.I = cfg.shape.intermediate_hidden;
            shape_cache_.F = cfg.shape.num_shared_experts;
            shape_cache_.Jmax = cfg.shape.j_max();
            shape_cache_.Amax = cfg.shape.a_max();
            shape_cache_.A_routed = cfg.shape.a_routed();
            shape_cache_.A_shared = cfg.shape.a_shared();
            shape_cache_.O = cfg.shape.num_z_slices();
            shape_cache_.valid = true;
        }
        const uint32_t H = shape_cache_.H;
        const uint32_t H_sf = shape_cache_.H_sf;
        const uint32_t I = shape_cache_.I;
        const uint32_t F = shape_cache_.F;
        const uint32_t Jmax = shape_cache_.Jmax;
        const uint32_t Amax = shape_cache_.Amax;
        const uint32_t A_routed = shape_cache_.A_routed;
        const uint32_t A_shared = shape_cache_.A_shared;
        const uint32_t O = shape_cache_.O;

        const uint32_t num_k = is_linear1 ? H : (is_shared ? (F * I) : I);
        const uint32_t num_sf_pairs = num_k / MX_SF_DIVISOR;
        const uint32_t valid_m = task.valid;
        const uint32_t aligned_valid_m = aligned(valid_m, FRAC_MN);

        // Resolve activation & scale GM pointers
        const __gm__ uint8_t* x_base = nullptr;
        const __gm__ int16_t* x_sf_base = nullptr;
        uint32_t x_row_stride = 0u;
        uint32_t x_sf_stride = 0u;
        if (is_linear1) {
            if (is_shared) {
                // MM-012: Shared GMM1 reads read-only Run.input_x / input_x_sf zero-copy
                x_base = reinterpret_cast<const __gm__ uint8_t*>(static_cast<uintptr_t>(cfg.input_x)) +
                         static_cast<uint64_t>(task.first) * H;
                x_sf_base = reinterpret_cast<const __gm__ int16_t*>(static_cast<uintptr_t>(cfg.input_x_sf)) +
                            static_cast<uint64_t>(task.first) * H_sf;
            } else {
                x_base = region_ptr<const uint8_t>(cfg.workspace_base, cfg.regions.x1,
                                                   x1_byte_offset(task.slot, 0u, 0u, H));
                x_sf_base = region_ptr<const int16_t>(cfg.workspace_base, cfg.regions.sf1,
                                                      sf1_elem_offset(task.slot, 0u, 0u, H) * sizeof(int16_t));
            }
            x_row_stride = H;
            x_sf_stride = H_sf;
        } else {
            // MM-003: X2 & SF2 always use physical stride Jmax even for routed blocks
            x_base = region_ptr<const uint8_t>(cfg.workspace_base, cfg.regions.x2,
                                               x2_byte_offset(task.slot, 0u, 0u, 0u, Jmax));
            x_sf_base = region_ptr<const int16_t>(cfg.workspace_base, cfg.regions.sf2,
                                                  sf2_byte_offset(task.slot, 0u, 0u, 0u, Jmax));
            x_row_stride = Jmax;
            x_sf_stride = kBlockM;  // Major::MN: [Jmax/64, 128] of int16_t
        }

        // Resolve weight & weight-scale GM pointers
        const __gm__ uint8_t* w_slice_base = nullptr;
        const __gm__ int16_t* wsf_slice_base = nullptr;
        if (is_linear1) {
            if (is_shared) {
                w_slice_base = reinterpret_cast<const __gm__ uint8_t*>(static_cast<uintptr_t>(cfg.shared_w1)) +
                               static_cast<uint64_t>(task.n_tile) * kBlockN * H;
                wsf_slice_base = reinterpret_cast<const __gm__ int16_t*>(static_cast<uintptr_t>(cfg.shared_wsf1)) +
                                 wsf_slice_elem_offset(0u, A_shared, H, task.n_tile, 0u);
            } else {
                const uint32_t wslot = task.expert;
                w_slice_base = region_ptr<const uint8_t>(
                    cfg.workspace_base, cfg.regions.w1_pool,
                    w1_pool_slice_byte_offset(wslot, task.n_tile, 0u, H, I));
                wsf_slice_base = reinterpret_cast<const __gm__ int16_t*>(static_cast<uintptr_t>(cfg.wsf_l1)) +
                                 wsf_slice_elem_offset(task.expert, A_routed, H, task.n_tile, 0u);
            }
        } else {
            if (is_shared) {
                w_slice_base = reinterpret_cast<const __gm__ uint8_t*>(static_cast<uintptr_t>(cfg.shared_w2)) +
                               static_cast<uint64_t>(task.n_tile) * kBlockN * (F * I);
                wsf_slice_base = reinterpret_cast<const __gm__ int16_t*>(static_cast<uintptr_t>(cfg.shared_wsf2)) +
                                 wsf_slice_elem_offset(0u, O, F * I, task.n_tile, 0u);
            } else {
                const uint32_t wslot = task.expert;
                w_slice_base = region_ptr<const uint8_t>(
                    cfg.workspace_base, cfg.regions.w2_pool,
                    w2_pool_slice_byte_offset(wslot, task.n_tile, 0u, H, I));
                wsf_slice_base = reinterpret_cast<const __gm__ int16_t*>(static_cast<uintptr_t>(cfg.wsf_l2)) +
                                 wsf_slice_elem_offset(task.expert, O, I, task.n_tile, 0u);
            }
        }

        // Resolve output GM pointer & ready signal pointer
        __gm__ bfloat16_t* out_dst = nullptr;
        uint64_t out_stride_elems = 0ull;
        __gm__ uint32_t* ready_sig = nullptr;
        if (is_linear1) {
            out_dst = region_ptr<bfloat16_t>(
                cfg.workspace_base, cfg.regions.gu,
                gu_elem_offset(task.slot, task.n_tile, 0u, 0u, Amax) * sizeof(bfloat16_t));
            out_stride_elems = kBlockN;
            ready_sig = signal_ptr(cfg.workspace_base, cfg.regions.gu_ready,
                                   gu_ready_flat_idx(task.slot, task.n_tile, Amax));
        } else {
            const bool zero_copy_shared = is_shared && ((cfg.reserved & 131072u) != 0u);
            if (zero_copy_shared) {
                // Zero-copy SharedGMM2 directly to shared_out[task.first .. task.first + valid]
                // (symmetric to MM-012 zero-copy SharedGMM1), eliminating 10 MB Z->shared_out copy.
                out_dst = region_ptr<bfloat16_t>(
                    cfg.workspace_base, cfg.regions.shared_out,
                    (static_cast<uint64_t>(task.first) * H + static_cast<uint64_t>(task.n_tile) * kBlockN) *
                        sizeof(bfloat16_t));
            } else {
                out_dst = region_ptr<bfloat16_t>(
                    cfg.workspace_base, cfg.regions.z,
                    z_elem_offset(task.slot, 0u, task.n_tile, 0u, H) * sizeof(bfloat16_t));
            }
            out_stride_elems = H;
            ready_sig = signal_ptr(cfg.workspace_base, cfg.regions.z_ready,
                                   z_ready_flat_idx(task.slot, task.n_tile, O));
        }

        // Dynamic L2 cache hints (Opt-3): use NORMAL_FIRST_VICTIM (safe dirty writeback) rather than
        // NOTALLOC_DROP, because W1Pool/W2Pool are written by AIV MTE3 into dirty L2 lines and a
        // faster last-dispatched sibling block (e.g., tail valid=3) can overtake a concurrent 128-row
        // block of the same expert.
        const bool is_last_reader =
            (!is_shared) &&
            ((task.flags & static_cast<uint32_t>(GmmTaskFlags::kIsLastWeightReader)) != 0u);
        const asc_load_l2_cache_mode w_l2_hint =
            (cfg.gmm_dynamic_l2_evict != 0u && is_last_reader)
                ? asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM
                : asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
        const asc_load_l2_cache_mode x_l2_hint = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
        const asc_store_l2_cache_mode out_l2_hint =
            (cfg.gmm_dynamic_l2_evict != 0u && is_linear1)
                ? asc_store_l2_cache_mode::NORMAL_LAST_VICTIM
                : asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM;

        constexpr l0a_ptr<float8_e4m3_t> l0a(kMadM, kMadK);
        constexpr l0c_ptr<float> l0c(kMadM, kMadN);

        const uint64_t tile_t0 = trace_.now();
        bool aborted_mid_tile = false;
        const bool all_act_ready_hint =
            (!is_linear1) && ((task.flags & static_cast<uint32_t>(GmmTaskFlags::kAllActReady)) != 0u);
        if (all_act_ready_hint) {
            asc_sync_data_barrier(DSB_DDR);
        }
        // Early mid-tile Opt-4 flush: after issuing 4 K-blocks for GMM1 (~10 us MMA queued)
        // or 3 K-blocks for GMM2 (~6 us MMA queued), the previous tile's ~3 us PIPE_FIX has
        // completely drained. Publishing GUReady/ZReady + done_tiles here preserves 100% FixSync
        // overlap (minimal FixSync wait) while waking SwiGLU and WFree ~15 us earlier than is_last_k.
        const uint32_t early_flush_k =
            ((cfg.reserved & 67108864u) != 0u)
                ? num_k
                : (is_linear1 ? (3u * kBlockK) : (2u * kBlockK));

        // Deterministic ascending K-block loop
        for (uint32_t k_idx = 0u; k_idx < num_k; k_idx += kBlockK) {
            const uint32_t valid_k = (k_idx + kBlockK <= num_k) ? kBlockK : (num_k - k_idx);
            const uint32_t k_block = k_idx / kBlockK;
            const uint32_t sf_pair_idx = k_idx / MX_SF_DIVISOR;
            const uint32_t num_chunk_pairs =
                (sf_pair_idx + kNumSFPairsPerChunk <= num_sf_pairs)
                    ? kNumSFPairsPerChunk
                    : (num_sf_pairs - sf_pair_idx);

            // 1. Acquire L1B/L1A and SF slots and prefetch independent weights (NZ) + weight SF
            wait<PIPE_MTE1, PIPE_MTE2>(kL1AEmpty, l1_stage_idx_);
            asc_set_gm2l1_loop_size(1, 1);
            asc_copy_gm2l1_align(
                kL1B[l1_stage_idx_].template ptr<uint8_t>(),
                const_cast<__gm__ uint8_t*>(w_slice_base + static_cast<uint64_t>(k_idx) * kBlockN),
                1, kBlockN * valid_k, 0, 0, false,
                w_l2_hint,
                kBlockN * kBlockK, kBlockN * kBlockK);

            const bool load_sf_chunk = (sf_pair_idx % kNumSFPairsPerChunk == 0u);
            if (load_sf_chunk) {
                wait<PIPE_MTE1, PIPE_MTE2>(kSFEmpty, sf_stage_idx_);
                copy_gm_to_l1_mx(
                    kL1SFB[sf_stage_idx_],
                    gm_ptr<int16_t, Major::MN>(
                        kBlockN,
                        reinterpret_cast<uintptr_t>(wsf_slice_base + static_cast<uint64_t>(sf_pair_idx) * kBlockN)),
                    kBlockN, num_chunk_pairs, w_l2_hint);
            }

            // 2. For GMM2, wait on ActReady[s, k_block] == task.gen before reading X2/SF2
            if (!is_linear1 && !all_act_ready_hint) {
                __gm__ uint32_t* act_sig = signal_ptr(cfg.workspace_base, cfg.regions.act_ready,
                                                      act_ready_flat_idx(task.slot, k_block, Amax));
                uint32_t obs = asc_load_dev(act_sig);
                if (obs != task.gen) {
                    // Never hold a deferred GUReady/ZReady/done_tail while spinning on ActReady.
                    if (pending_fix_.active) {
                        flush_pending();
                    }
                    const uint64_t wt0 = trace_.now();
                    while (obs != task.gen) {
                        if (obs != 0u && obs + 1u != task.gen) {
                            rec.err_code = static_cast<uint32_t>(ErrorCode::kGenerationError);
                            rec.err_obj_kind = static_cast<uint32_t>(ObjectKind::kLogicalBlock);
                            rec.err_obj_id = task.b;
                            rec.err_expected = task.gen;
                            rec.err_observed = obs;
                            aborted_mid_tile = true;
                            break;
                        }
                        if (should_abort()) {
                            aborted_mid_tile = true;
                            break;
                        }
                        DeviceMemOps::backoff(16u);
                        obs = asc_load_dev(act_sig);
                    }
                    trace_.record(wt0, trace_.now(), GmmTraceKind::kActReadyWait,
                                  task.slot, k_block, task.expert);
                }
                if (aborted_mid_tile) {
                    // Cleanly balance L1/SF credits and drain prefetched MTE2 before returning
                    notify<PIPE_MTE2, PIPE_MTE1>(kL1AFull, l1_stage_idx_);
                    wait<PIPE_MTE2, PIPE_MTE1>(kL1AFull, l1_stage_idx_);
                    notify<PIPE_MTE1, PIPE_MTE2>(kL1AEmpty, l1_stage_idx_);
                    l1_stage_idx_ = (l1_stage_idx_ + 1u) % kNumL1AStages;
                    if (load_sf_chunk) {
                        notify<PIPE_MTE2, PIPE_MTE1>(kSFFull, sf_stage_idx_);
                        wait<PIPE_MTE2, PIPE_MTE1>(kSFFull, sf_stage_idx_);
                        notify<PIPE_MTE1, PIPE_MTE2>(kSFEmpty, sf_stage_idx_);
                        sf_stage_idx_ = (sf_stage_idx_ + 1u) % kNumSFStages;
                    }
                    break;
                }
                // Acquire barrier so subsequent X2/SF2 MTE2 loads observe S's MTE3 writes
                asc_sync_data_barrier(DSB_DDR);
            }

            // 3. Load activations & activation scale factors into L1
            copy_gm_to_l1(
                kL1A[l1_stage_idx_],
                gm_ptr<float8_e4m3_t, Major::K>(
                    x_row_stride, reinterpret_cast<uintptr_t>(x_base + k_idx)),
                valid_m, valid_k, x_l2_hint);
            notify<PIPE_MTE2, PIPE_MTE1>(kL1AFull, l1_stage_idx_);

            if (load_sf_chunk) {
                if (is_linear1) {
                    copy_gm_to_l1_mx(
                        kL1SFA[sf_stage_idx_],
                        gm_ptr<int16_t, Major::K>(
                            x_sf_stride, reinterpret_cast<uintptr_t>(x_sf_base + sf_pair_idx)),
                        valid_m, num_chunk_pairs, x_l2_hint);
                } else {
                    copy_gm_to_l1_mx(
                        kL1SFA[sf_stage_idx_],
                        gm_ptr<int16_t, Major::MN>(
                            x_sf_stride,
                            reinterpret_cast<uintptr_t>(x_sf_base + static_cast<uint64_t>(sf_pair_idx) * kBlockM)),
                        valid_m, num_chunk_pairs, x_l2_hint);
                }
                notify<PIPE_MTE2, PIPE_MTE1>(kSFFull, sf_stage_idx_);
            }

            // 4. Wait for L1 inputs and issue L0A/L0B/MMA
            wait<PIPE_MTE2, PIPE_MTE1>(kL1AFull, l1_stage_idx_);

            for (uint32_t k_mad_idx = 0u; k_mad_idx < valid_k; k_mad_idx += kMadK) {
                const uint32_t sf_pair_in_chunk =
                    (sf_pair_idx + k_mad_idx / MX_SF_DIVISOR) % kNumSFPairsPerChunk;
                const auto l0a_mad = l0a[l0a_stage_idx_].as_mad_aligned(aligned_valid_m, kMadK);

                if (wait_before_l0a_load_) {
                    wait<PIPE_M, PIPE_MTE1>(kL0Empty, l0b_stage_idx_);
                }
                copy_l1_to_l0a(l0a_mad, kL1A[l1_stage_idx_], 0u, k_mad_idx);
                if (load_sf_chunk && k_mad_idx == 0u) {
                    wait<PIPE_MTE2, PIPE_MTE1>(kSFFull, sf_stage_idx_);
                }
                copy_l1_to_l0a_mx(l0a_mad, kL1SFA[sf_stage_idx_], 0u, sf_pair_in_chunk, kMadK);

                const bool is_first_k = (k_idx + k_mad_idx == 0u);
                const bool is_last_k = (k_idx + k_mad_idx + kMadK == num_k);

                for (uint32_t n_idx = 0u; n_idx < kBlockN; n_idx += kMadN) {
                    const auto l0c_mad = l0c[n_idx / kMadN].as_mad_aligned(aligned_valid_m, kMadN);
                    if (n_idx != 0u || !wait_before_l0a_load_) {
                        wait<PIPE_M, PIPE_MTE1>(kL0Empty, l0b_stage_idx_);
                    }
                    const auto l0b_stage = l0b_ptr<float8_e4m3_t>(
                        kMadN, kMadK, l0b_stage_idx_ * (L0BSizeBytes / kNumL0Stages));
                    copy_l1_to_l0b(l0b_stage, kL1B[l1_stage_idx_], n_idx, k_mad_idx);
                    copy_l1_to_l0b_mx(l0b_stage, kL1SFB[sf_stage_idx_], n_idx, sf_pair_in_chunk, kMadK);

                    notify<PIPE_MTE1, PIPE_M>(kL0Full, l0b_stage_idx_);
                    wait<PIPE_MTE1, PIPE_M>(kL0Full, l0b_stage_idx_);
                    mad(l0c_mad, l0a_mad, l0b_stage, aligned_valid_m, kMadN, kMadK,
                        is_last_k ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP,
                        is_first_k);
                    notify<PIPE_M, PIPE_MTE1>(kL0Empty, l0b_stage_idx_);
                    l0b_stage_idx_ = (l0b_stage_idx_ + 1u) % kNumL0Stages;

                    if (!is_last_k) continue;

                    // Flush previous tile's deferred Fixpipe publish right before issuing new Fixpipe stores
                    if (n_idx == 0u && pending_fix_.active) {
                        flush_pending();
                    }
                    copy_l0c_to_gm(out_dst + n_idx, l0c_mad, valid_m, kMadN, out_stride_elems, out_l2_hint);
                }
                wait_before_l0a_load_ = (kBlockN == kMadN);
                l0a_stage_idx_ = (l0a_stage_idx_ + 1u) % kNumL0Stages;
            }

            // 5. Release L1/SF credits
            notify<PIPE_MTE1, PIPE_MTE2>(kL1AEmpty, l1_stage_idx_);
            l1_stage_idx_ = (l1_stage_idx_ + 1u) % kNumL1AStages;
            if ((sf_pair_idx + kSFPairsPerKBlock) % kNumSFPairsPerChunk == 0u ||
                k_idx + valid_k == num_k) {
                notify<PIPE_MTE1, PIPE_MTE2>(kSFEmpty, sf_stage_idx_);
                sf_stage_idx_ = (sf_stage_idx_ + 1u) % kNumSFStages;
            }
            if (pending_fix_.active && k_idx == early_flush_k) {
                flush_pending();
            }
        }

        // MM-002: Explicitly retire all PIPE_MTE2 GM reads before reporting completion
        // (protects W1Free/W2Free/GDone from racing in-flight GM->L1 DMA).
        // Bit 15 (32768): on the normal non-abort path, skip redundant cross-tile MTE2->S drain:
        // L1/SF rings are hardware-interlocked via kL1AEmpty/kSFEmpty across tiles, full-L weights
        // have no WFree reuse, and GUReady/ZReady/done_tiles are gated by PIPE_FIX (strictly after
        // PIPE_M -> PIPE_MTE1 -> PIPE_MTE2). This overlaps tile (t+1)'s k=0 GM->L1 load with tile t's
        // tail MMA/Fixpipe, matching fp8_gemm.hpp cross-tile streaming.
        const bool skip_mte2_retire = ((cfg.reserved & 32768u) != 0u) && !aborted_mid_tile;
        if (skip_mte2_retire) {
            prefetch_next();
        } else {
            notify<PIPE_MTE2, PIPE_S>(kMte2Retire);
            if (!aborted_mid_tile) {
                prefetch_next();
            }
            const uint64_t mt0 = trace_.now();
            wait<PIPE_MTE2, PIPE_S>(kMte2Retire);
            trace_.record(mt0, trace_.now(), GmmTraceKind::kMte2Retire,
                          task.slot, task.n_tile, task.expert);
        }

        if (aborted_mid_tile) {
            flush_pending();
            return;
        }

        // MM-002: Publish GUReady / ZReady after PIPE_FIX retires to GM + DSB_DDR.
        // When Opt-4 (gmm_deferred_fix_publish) is enabled, both GMM1 and GMM2 defer the PIPE_FIX
        // wait + ready/done_tail publication behind the next queued tile's MTE2/MMA loop.
        const event_t fev = next_fix_event();
        if (cfg.gmm_deferred_fix_publish != 0u) {
            asc_sync_notify(PIPE_FIX, PIPE_S, fev);
            pending_fix_.active = true;
            pending_fix_.is_linear1 = is_linear1;
            pending_fix_.is_paired = false;
            pending_fix_.slot = task.slot;
            pending_fix_.slot2 = 0u;
            pending_fix_.sig_ptr = ready_sig;
            pending_fix_.value = task.gen;
            pending_fix_.sig_ptr2 = nullptr;
            pending_fix_.value2 = 0u;
            pending_fix_.half_done_ptr = nullptr;
            pending_fix_.done_sig = nullptr;
            pending_fix_.done_val = 0u;
            pending_fix_.evt = fev;
        } else {
            const uint64_t ft0 = trace_.now();
            release_signal_after_fix(ready_sig, task.gen, static_cast<uint32_t>(fev));
            trace_.record(ft0, trace_.now(), GmmTraceKind::kFixSync,
                          task.slot, task.n_tile, task.expert);
        }

        const GmmTraceKind tk = is_shared
                                    ? (is_linear1 ? GmmTraceKind::kSharedGmm1Tile : GmmTraceKind::kSharedGmm2Tile)
                                    : (is_linear1 ? GmmTraceKind::kGmm1Tile : GmmTraceKind::kGmm2Tile);
        trace_.record(tile_t0, trace_.now(), tk, task.slot, task.n_tile, task.expert);
    }

    template <typename AbortFn>
    __aicore__ void execute(
        const RunConfig& cfg, const GmmTask& task, GmmDoneRecord& rec, AbortFn&& should_abort
    ) {
        execute_with_prefetch(cfg, task, rec, should_abort, []() __aicore__ {});
    }
};

template <bool kEnableTrace>
struct GmmExecutorPrefetch<AicTileExecutor<kEnableTrace>, void> {
    template <typename AbortFn, typename PrefetchFn>
    __aicore__ static inline void execute(
        AicTileExecutor<kEnableTrace>& exec, const RunConfig& cfg, const GmmTask& task,
        GmmDoneRecord& rec, AbortFn&& should_abort, PrefetchFn&& prefetch_next
    ) {
        exec.execute_with_prefetch(cfg, task, rec, should_abort, prefetch_next);
    }
};

template <bool kEnableTrace>
struct GmmExecutorDeferredDone<AicTileExecutor<kEnableTrace>, void> {
    __aicore__ static inline bool try_attach_atomic(
        AicTileExecutor<kEnableTrace>& exec, __gm__ uint32_t* done_tiles_ptr
    ) {
        return exec.try_attach_deferred_done_atomic(done_tiles_ptr);
    }
};

template <bool kEnableTrace>
struct GmmExecutorTraceHook<AicTileExecutor<kEnableTrace>, void> {
    static constexpr bool kEnabled = kEnableTrace;
    __aicore__ static inline uint64_t now(const AicTileExecutor<kEnableTrace>& exec) {
        return exec.trace_now();
    }
    __aicore__ static inline void record(
        AicTileExecutor<kEnableTrace>& exec, uint64_t t0, uint64_t t1,
        uint32_t kind, uint32_t slot, uint32_t n_tile, uint32_t expert
    ) {
        if constexpr (kEnableTrace) {
            exec.trace_record_raw(t0, t1, kind, slot, n_tile, expert);
        }
    }
};

// -----------------------------------------------------------------------------
// Pool entry point (called from integrated 5-module mega-kernel or standalone)
// -----------------------------------------------------------------------------

__aicore__ inline void run_gmm_pool_impl(
    const RunConfig& run, uint32_t local_id, uint32_t pool_size, bool external_dispatcher
) {
    if (local_id >= pool_size || pool_size == 0u || pool_size > kMaxAICores) return;
    if (run.gmm_trace_enabled != 0u && run.gmm_trace_buf != 0u) {
        auto* tbuf = reinterpret_cast<__gm__ GmmTraceBuffer*>(static_cast<uintptr_t>(run.gmm_trace_buf));
        AicTileExecutor<true> executor(tbuf, local_id);
        run_gmm_worker<DeviceMemOps>(run, local_id, executor, external_dispatcher);
        executor.finish();
    } else {
        AicTileExecutor<false> executor(nullptr, local_id);
        run_gmm_worker<DeviceMemOps>(run, local_id, executor, external_dispatcher);
        executor.finish();
    }
}

// Standard pool-level device entry required by entry.hpp (README.md §6.2, §7.3)
__aicore__ inline void run_gmm_pool(
    const RunConfig& run, uint32_t local_id, uint32_t pool_size
) {
    run_gmm_pool_impl(run, local_id, pool_size, false);
}

// Pure-compute AIC entry paired with run_gmm_dispatcher_aiv (all N_G AICs compute 100%)
__aicore__ inline void run_gmm_pool_external_dispatch(
    const RunConfig& run, uint32_t local_id, uint32_t pool_size
) {
    run_gmm_pool_impl(run, local_id, pool_size, true);
}

// Dedicated AIV entry for external GMM scheduling (borrows 1 spare SwiGLU AIV so all 32 AICs compute)
__aicore__ inline void run_gmm_dispatcher_aiv(const RunConfig& run, bool publish_idle_diag = false) {
    run_gmm_dispatcher_worker<DeviceMemOps>(run, publish_idle_diag);
    asc_sync_pipe(PIPE_ALL);
}

template <bool kEnableTrace = false>
__aicore__ inline void gmm_pool_entry(
    const RunConfig& cfg, __gm__ GmmTraceBuffer* trace_buf = nullptr
) {
    if ASCEND_IS_AIC {
        const uint32_t phys_aic = static_cast<uint32_t>(block_idx);
        if (phys_aic >= kMaxAICores) return;
        if (cfg.pool_map.aic_pool[phys_aic] != static_cast<uint32_t>(PoolId::kG)) return;
        const uint32_t worker_id = cfg.pool_map.aic_local_id[phys_aic];
        const uint32_t ng = cfg.pool_map.pool_size[static_cast<uint32_t>(PoolId::kG)];
        if (worker_id >= ng || ng == 0u || ng > kMaxAICores) return;

        AicTileExecutor<kEnableTrace> executor(trace_buf, worker_id);
        run_gmm_worker<DeviceMemOps>(cfg, worker_id, executor);
        executor.finish();
    }
}

// Standalone Ascend A5 kernel for single-card module validation & benchmarking
template <bool kEnableTrace = false>
__global__ __mix__(1, 2) void megamoe_pooled_gmm_standalone(
    RunConfig cfg, __gm__ GmmTraceBuffer* trace_buf
) {
    asc_init();
    gmm_pool_entry<kEnableTrace>(cfg, trace_buf);
}
#endif  // __CCE__

}  // namespace deep_gemm::megamoe_pooled
