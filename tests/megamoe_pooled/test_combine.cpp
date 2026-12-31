// Copyright (c) 2026, DeepGEMM Ascend contributors.
// Integration replay of the production v2 progress engine. Delayed network
// reads keep referring to Z so an early Free/overwrite corrupts this test.
#include <deep_gemm/megamoe_pooled/combine/engine.hpp>
#include <deep_gemm/megamoe_pooled/combine/channels.hpp>
#include <deep_gemm/megamoe_pooled/combine/mte.hpp>
#include <deep_gemm/megamoe_pooled/combine/stop.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace deep_gemm::megamoe_pooled;
namespace c = deep_gemm::megamoe_pooled::combine;
#define REQUIRE(x) do { if (!(x)) throw std::runtime_error(std::string(#x) + " line " + std::to_string(__LINE__)); } while (0)

static float widen(uint16_t bits) { uint32_t u = uint32_t{bits} << 16; float f; std::memcpy(&f, &u, 4); return f; }
static uint16_t narrow(float f) {
    uint32_t u; std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffU) > 0x7f800000U) return static_cast<uint16_t>((u >> 16) | 0x40u);
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
static float sample(uint32_t rank, uint32_t token, uint32_t p, uint32_t h) {
    return widen(narrow((rank + 1u) * .125f + (token % 7u) * .03125f + p * .015625f + (h % 5u) * .0078125f));
}

struct Rank;
struct World;

struct HostMteOps {
    struct Buffer {
        uint64_t source = 0, destination = 0;
        uint32_t bytes = 0;
        bool pending = false, signaled = false;
        std::vector<uint8_t> data;
    };
    const RunConfig& run;
    Buffer buffers[c::kMaxSendMteStages];
    uint32_t stages_count() const {
        return c::send_ub_plan(run.shape.hidden, run.shape.num_ranks).stages;
    }
    uint32_t max_pending = 0, finishes = 0;
    bool stop_on_finish = false;
    std::vector<uint32_t> stages;
    std::vector<std::vector<uint32_t>> batches;
    explicit HostMteOps(const RunConfig& config) : run(config) {
        for (auto& b : buffers) b.data.resize(uint64_t{run.shape.hidden} * 2u);
    }
    void wait_reuse(uint32_t stage) {
        auto& b = buffers[stage];
        REQUIRE(b.pending && b.signaled && b.source && b.destination);
        // Delay even the Z read until completion: no early Free can be hidden
        // by a snapshot taken at submission time.
        std::memcpy(b.data.data(), reinterpret_cast<const void*>(b.source), b.bytes);
        if ((b.destination & 1ull) != 0u) {
            auto* dst = reinterpret_cast<uint16_t*>(b.destination & ~1ull);
            const auto* src = reinterpret_cast<const uint16_t*>(b.data.data());
            for (uint32_t i = 0u; i < b.bytes / 2u; ++i) dst[i] = narrow(widen(dst[i]) + widen(src[i]));
        } else {
            std::memcpy(reinterpret_cast<void*>(b.destination), b.data.data(), b.bytes);
        }
        b.source = b.destination = 0;
        b.bytes = 0; b.pending = b.signaled = false;
    }
    void load(uint32_t stage, uint64_t source, uint32_t bytes) {
        auto& b = buffers[stage];
        REQUIRE(!b.pending && !b.signaled && bytes <= b.data.size());
        b.source = source; b.bytes = bytes; b.pending = true;
        stages.push_back(stage);
        uint32_t pending = 0;
        for (const auto& buf : buffers) pending += buf.pending;
        max_pending = std::max(max_pending, pending);
    }
    void write(uint32_t stage, uint64_t destination, uint32_t bytes) {
        auto& b = buffers[stage];
        REQUIRE(b.pending && b.bytes == bytes && !b.destination);
        b.destination = destination;
    }
    void signal_reuse(uint32_t stage) {
        REQUIRE(buffers[stage].pending && !buffers[stage].signaled);
        buffers[stage].signaled = true;
    }
    void finish() {
        for (const auto& buf : buffers) REQUIRE(!buf.pending);
        ++finishes;
        batches.push_back(stages); stages.clear();
        if (stop_on_finish)
            *signal_ptr(run.workspace_base, run.regions.local_stop) = run.epoch;
    }
};

struct IO {
    World& world;
    Rank& rank;
    const RunConfig& run;
    uint32_t id;
    uint64_t issued = 0, retired = 0;
    uint32_t fault = 0, pending_control = 0, queue_capacity = 4;
    uint32_t writes = 0, notifications = 0, outputs = 0;
    mutable uint64_t slot_reads = 0, send_done_reads = 0;
    uint32_t services = 0, send_attempts = 0, backpressure_at = kNone;
    uint32_t submitted = 0, bypassed = 0, peak_pending = 0, stop_after_outputs = kNone;
    uint32_t stop_after_writes = kNone, stop_kind = 0, last_ready = kNone;
    uint32_t row_slot = kNone, row_begin = 0, row_end = 0, row_batches = 0, row_ub_offset = 0;
    alignas(32) uint8_t row_cache[c::kRowCacheBytes]{};
    HostMteOps mte_ops;
    c::SegmentMte<HostMteOps> mte;
    IO(World& w, Rank& r, uint32_t worker);
    uint32_t load_relaxed(const RegionEntry& r, uint64_t i = 0) const { return load(r, i); }
    void acquire_barrier() const {}
    uint32_t load(const RegionEntry& r, uint64_t i = 0) const {
        if (r.offset == run.regions.plan_ready.offset || r.offset == run.regions.g_done.offset ||
            r.offset == run.regions.block_free.offset) ++slot_reads;
        if (r.offset == run.regions.c_return_ctrl.offset) ++ready_ctrl_reads;
        return *signal_ptr(run.workspace_base, r, i);
    }
    void store(const RegionEntry& r, uint64_t i, uint32_t value) { *signal_ptr(run.workspace_base, r, i) = value; }
    uint32_t private_load_relaxed(uint64_t i) const { return private_load(i); }
    uint32_t private_load(uint64_t i) const {
        const auto g = c::groups(run.pool_map.pool_size[static_cast<uint32_t>(PoolId::kC)]);
        if (i < uint64_t{run.shape.num_block_slots} * g.send) ++send_done_reads;
        return load(run.regions.c_private_progress, i);
    }
    void release_barrier() const {}
    void store_relaxed(const RegionEntry& r, uint64_t i, uint32_t value) { store(r, i, value); }
    void private_store_relaxed(uint64_t i, uint32_t value) { private_store(i, value); }
    void private_store(uint64_t i, uint32_t value) {
        REQUIRE(mte.idle());
        store(run.regions.c_private_progress, i, value);
    }
    uint32_t nblocks() const { return load(run.regions.nblocks); }
    bool stopped(c::StopSite = c::StopSite::step) const;
    bool local_stopped(bool = false) const { return load(run.regions.local_stop) == run.epoch; }
    void begin_slot() {}
    void end_slot() {}
    void observed_ready(uint32_t peer) { last_ready = peer; }
    BlockDesc cached_descs[c::kRowBatchBlocks]{};
    uint32_t cached_desc_count = 0, fast_probe_calls = 0, fast_desc_calls = 0;
    uint32_t ooo_probe_calls = 0, ooo_desc_calls = 0;
    bool probe_ready_batch(uint32_t first_slot, uint32_t slots, uint32_t count,
                           uint32_t* ready_vals, uint32_t* done_vals) {
        if (!enable_simt_batch || !count || count > c::kRowBatchBlocks) return false;
        ++fast_probe_calls;
        for (uint32_t k = 0; k < count; ++k) {
            uint32_t s = first_slot + k;
            if (s >= slots) s -= slots;
            ready_vals[k] = load_relaxed(run.regions.plan_ready, s);
            done_vals[k] = load_relaxed(run.regions.g_done, s);
        }
        return true;
    }
    bool prepare_blocks_batch(uint32_t first_slot, uint32_t slots, uint32_t count) {
        if (!enable_simt_batch || !count || count > c::kRowBatchBlocks) return false;
        ++fast_desc_calls;
        cached_desc_count = count;
        for (uint32_t k = 0; k < count; ++k) {
            uint32_t s = first_slot + k;
            if (s >= slots) s -= slots;
            cached_descs[k] = block(s);
        }
        return true;
    }
    bool probe_ooo_ready(uint32_t first_slot, uint32_t slots, uint32_t window,
                         uint32_t first_gen, const uint64_t (&skip_mask)[2],
                         uint64_t (&ready_mask)[2], bool& any_bad) {
        ready_mask[0] = 0u;
        ready_mask[1] = 0u;
        any_bad = false;
        if (!enable_simt_batch || !window || window > c::kOooWindow || window > slots) return false;
        ++ooo_probe_calls;
        for (uint32_t d = 0u; d < window; ++d) {
            if (skip_mask[d >> 6u] & (uint64_t{1} << (d & 63u))) continue;
            uint32_t s = first_slot + d;
            uint32_t gen = first_gen;
            if (s >= slots) { s -= slots; ++gen; }
            const uint32_t pr = load_relaxed(run.regions.plan_ready, s);
            const uint32_t gd = load_relaxed(run.regions.g_done, s);
            if (pr > gen || gd > pr) any_bad = true;
            else if (pr == gen && gd == gen) ready_mask[d >> 6u] |= uint64_t{1} << (d & 63u);
        }
        return true;
    }
    bool prepare_blocks_list(const uint32_t* slot_list, uint32_t count) {
        if (!enable_simt_batch || !count || count > c::kRowBatchBlocks) return false;
        ++ooo_desc_calls;
        cached_desc_count = count;
        for (uint32_t k = 0; k < count; ++k) cached_descs[k] = block(slot_list[k]);
        return true;
    }
    BlockDesc block_cached(uint32_t k) const {
        REQUIRE(k < cached_desc_count);
        return cached_descs[k];
    }
    BlockDesc block(uint32_t s) const { return *block_desc_ptr(run.workspace_base + run.regions.block_desc.offset, s); }
    void prepare_rows(uint32_t s, uint32_t begin, uint32_t end) {
        REQUIRE(begin < end && end <= kBlockM);
        row_slot = s; row_begin = begin; row_end = end; row_ub_offset = 0; ++row_batches;
        std::memcpy(row_cache, row_desc_ptr(run.workspace_base, run.regions, s, begin), (end - begin) * sizeof(RowDesc));
    }
    void prepare_rows_batch(const c::PreparedBlock* items, uint32_t count) {
        bool copied = false;
        for (uint32_t i = 0; i < count; ++i) {
            if (items[i].begin >= items[i].end) continue;
            const uint32_t bytes = (items[i].end - items[i].begin) * sizeof(RowDesc);
            REQUIRE(items[i].end <= kBlockM && items[i].ub_offset + bytes <= c::kRowCacheBytes);
            std::memcpy(row_cache + items[i].ub_offset,
                        row_desc_ptr(run.workspace_base, run.regions, items[i].slot, items[i].begin), bytes);
            copied = true;
        }
        if (copied) ++row_batches;
    }
    uint32_t simt_batches = 0, simt_fallbacks = 0, deferred_mte_flushes = 0;
    bool enable_simt_batch = false;
    std::vector<std::pair<uintptr_t, uintptr_t>> deferred_mte;
    bool has_fullmesh() const { return false; }
    bool supports_simt_batch() const { return enable_simt_batch; }
    bool poll_all_ready_fast(bool& ready_out) const {
        ready_out = false;
        return false;
    }
    bool mte_idle() const { return mte.idle() && deferred_mte.empty(); }
    bool send_prepared_batch(const c::PreparedBlock* batch, uint32_t count,
                             uint32_t* block_goals, bool defer_mte = false,
                             uint32_t* mesh_goals = nullptr);
    void select_rows(uint32_t s, uint32_t begin, uint32_t end, uint32_t ub_offset) {
        REQUIRE(begin < end && end <= kBlockM && ub_offset + (end - begin) * sizeof(RowDesc) <= c::kRowCacheBytes);
        row_slot = s; row_begin = begin; row_end = end; row_ub_offset = ub_offset;
    }
    RowDesc row(uint32_t s, uint32_t m) const {
        REQUIRE(s == row_slot && m >= row_begin && m < row_end);
        RowDesc value{};
        std::memcpy(&value, row_cache + row_ub_offset + (m - row_begin) * sizeof(RowDesc), sizeof(RowDesc));
        return value;
    }
    void submitted_block(bool bypass, uint32_t pending) {
        ++submitted;
        bypassed += bypass;
        peak_pending = std::max(peak_pending, pending);
    }
    ErrorRecord error(uint32_t worker) const;
    uint32_t error_epoch(uint32_t worker) const;
    mutable uint32_t epoch_reads = 0, error_reads = 0, ready_ctrl_reads = 0, full_stop_calls = 0;
    void record_error(const ErrorRecord& e);
    void publish_error(const ErrorRecord& e);
    uint32_t data_polls = 0, ready_flushes = 0, data_flushes = 0, staged = 0, stall_peer = kNone;
    bool urma_first = false, aggregate_ready = false, aggregate_stop = false;
    std::vector<uint32_t> send_order, notify_order;
    void service() { ++services; staged = 0; }
    bool fast_cq = false;
    void poll_data();
    void poll_data_tail() { poll_data(); }
    uint32_t staged_data() const { return staged; }
    bool uses_urma_first() const { return urma_first; }
    bool uses_aggregated_ready() const { return aggregate_ready; }
    bool uses_aggregated_stop() const { return aggregate_stop; }
    bool enable_sentinel = false;
    bool enable_shared_atomic_y = false;
    uint32_t sentinel_coarse_probes = 0, sentinel_tries = 0, sentinel_stage_idx = 0, sentinel_misses = 0, sentinel_resets = 0, sentinel_pre_arrival_backoffs = 0;
    uint32_t shared_atomic_sends = 0, shared_atomic_reduces = 0;
    struct PendingSentinel {
        uint32_t token = kNone;
        uint32_t count = 0;
        uint32_t ids[c::kSentinelMaxTopk]{};
        bool hit = false;
        bool active = false;
    };
    PendingSentinel sentinel_slots[2]{};
    uint32_t sentinel_slot_idx = 0;
    bool uses_sentinel_reduce() const {
        return enable_sentinel &&
            c::sentinel_reduce_eligible(run, run.pool_map.pool_size[static_cast<uint32_t>(PoolId::kC)]);
    }
    bool uses_shared_atomic_y() const {
        return enable_shared_atomic_y &&
            uses_sentinel_reduce() && run.shape.num_shared_experts == 1u &&
            !run.output_is_fp32 && !run.enable_rms_norm;
    }
    bool uses_gmm_direct_shared_atomic_y() const {
        return uses_shared_atomic_y() &&
            ((run.flags & kFlagGmmDirectSharedAtomicY) != 0u);
    }
    bool probe_token_coarse(uint32_t t, const uint32_t* ids, uint32_t count, uint8_t& probed);
    uint32_t reduce_sentinel_launch(uint32_t t, const uint32_t* ids, uint32_t count);
    bool reduce_sentinel_commit(uint32_t t, uint32_t out);
    void reset_inactive_bank(uint32_t reduce_id, uint32_t num_reducers);
    void sentinel_backoff() {}
    void sentinel_pre_arrival_backoff() { ++sentinel_pre_arrival_backoffs; }
    void sentinel_startup_backoff() {}
    bool is_mte_peer(uint32_t peer) const;
    void flush_ready() { ++ready_flushes; }
    uint32_t transport_error() const { return fault; }
    bool completed(uint64_t goal, uint64_t mesh_goal = 0u) const { return retired >= goal && !mesh_goal; }
    bool drained() const { return mte_idle() && issued == retired && !pending_control && !fault; }
    uint32_t drain_counts[6]{};
    void drain_mte(c::DrainReason why) {
        REQUIRE(!mte_idle());
        ++drain_counts[static_cast<unsigned>(why)];
        if (!deferred_mte.empty()) {
            const auto jobs = std::move(deferred_mte);
            deferred_mte.clear();
            if (why != c::DrainReason::abort) {
                ++deferred_mte_flushes;
                for (const auto& j : jobs) {
                    if (run.pool_map.pool_size[static_cast<uint32_t>(PoolId::kC)] > 1u)
                        mte.submit(j.first, j.second, run.shape.hidden * 2u);
                    else std::memcpy(reinterpret_cast<void*>(j.second), reinterpret_cast<const void*>(j.first),
                                     run.shape.hidden * 2u);
                }
            }
        }
        mte.drain();
    }
    void flush_data(uint32_t threshold) {
        if (staged >= threshold) { ++data_flushes; staged = 0; }
    }
    bool send(uint32_t s, uint32_t m, const RowDesc& row, bool shared, uint64_t& goal,
              uint64_t* mesh_goal = nullptr, uint32_t seg_begin = 0u, uint32_t seg_end = kBlockM);
    bool notify(uint32_t peer, bool abort);
    uint32_t mask_reads = 0, map_reads = 0, meta_batches = 0, meta_begin = 0, meta_count = 0;
    bool meta_active = false;
    c::TokenPlan cache[c::kPlanCapacity]{};
    c::SentinelItem sentinel_items[c::kSentinelPendingWindow]{};
    uint32_t plan_fences = 0;
    uint32_t private_atomic_add(uint64_t index, uint32_t delta) {
        auto* ptr = signal_ptr(run.workspace_base, run.regions.c_private_progress, index);
        const uint32_t prev = *ptr;
        *ptr = prev + delta;
        return prev;
    }
    void prepare_sentinel_meta(uint32_t begin, uint32_t count) { prepare_token_meta(begin, count); }
    uint32_t sentinel_expect_cached(uint32_t i) { return expect_cached(i); }
    uint32_t sentinel_mapping_cached(uint32_t i, uint32_t p) { return mapping_cached(i, p); }
    bool probe_sentinel_mask(uint64_t pending_mask, uint64_t& ready_mask) {
        ready_mask = 0u;
        uint64_t m = pending_mask;
        while (m) {
            uint32_t idx = 0u;
            while (((m >> idx) & 1ull) == 0ull) ++idx;
            m &= ~(uint64_t{1} << idx);
            auto& item = sentinel_items[idx];
            if (probe_token_coarse(item.token, item.ids, item.count, item.probed))
                ready_mask |= uint64_t{1} << idx;
        }
        return true;
    }
    c::TokenPlan* plan_cache() { return cache; }
    c::SentinelItem* sentinel_cache() { return sentinel_items; }
    void fence_plans() { REQUIRE(!plan_fences); ++plan_fences; }
    void prepare_token_meta(uint32_t begin, uint32_t count) {
        REQUIRE(!meta_active && count && begin + count <= run.shape.num_tokens);
        REQUIRE(load(run.regions.route_ready) == run.epoch);
        meta_begin = begin; meta_count = count; meta_active = true; ++meta_batches;
    }
    uint32_t expect_cached(uint32_t i) {
        REQUIRE(meta_active && i < meta_count);
        return expect(meta_begin + i);
    }
    uint32_t mapping_cached(uint32_t i, uint32_t p) {
        REQUIRE(meta_active && i < meta_count);
        return mapping(meta_begin + i, p);
    }
    void finish_token_meta() { REQUIRE(meta_active); meta_active = false; }
    uint32_t expect(uint32_t t) {
        REQUIRE(t < run.shape.num_tokens && load(run.regions.route_ready) == run.epoch);
        ++mask_reads;
        return region_ptr<uint32_t>(run.workspace_base, run.regions.expect_mask)[t];
    }
    uint32_t mapping(uint32_t t, uint32_t p) {
        REQUIRE(t < run.shape.num_tokens && p < run.shape.num_topk);
        REQUIRE(load(run.regions.route_ready) == run.epoch);
        ++map_reads;
        return region_ptr<uint32_t>(run.workspace_base, run.regions.return_map)[uint64_t{t} * run.shape.num_topk + p];
    }
    bool reduce(uint32_t t, const uint32_t* ids, uint32_t count);
    uint32_t prefetches = 0, prefetched[2]{kNone, kNone}, max_prefetched = 0;
    std::vector<uint32_t> saved_ids[2];
    void prefetch(uint32_t stage, uint32_t token, const uint32_t* ids, uint32_t count) {
        REQUIRE(prefetched[stage] == kNone && stage == prefetches % 2u);
        REQUIRE(load(run.regions.route_ready) == run.epoch);
        if (uses_sentinel_reduce()) {
            REQUIRE(load(run.regions.g_end) == run.epoch ||
                    load(run.regions.w_end) == run.epoch);
        } else {
            for (uint32_t k = 0; k < run.shape.num_ranks; ++k)
                REQUIRE(load(run.regions.c_return_ctrl, k) == run.epoch);
        }
        prefetched[stage] = token;
        saved_ids[stage].assign(ids, ids + count);
        ++prefetches;
        max_prefetched = std::max(max_prefetched, prefetches - outputs);
    }
    void finish_reduce() { prefetched[0] = prefetched[1] = kNone; sentinel_stage_idx = 0; }
};

struct Rank {
    RunConfig run{};
    std::vector<uint64_t> memory, y;
    std::vector<ErrorRecord> errors;
    std::vector<std::unique_ptr<IO>> adapters;
    std::vector<std::unique_ptr<c::Engine<IO>>> engines;
    std::vector<std::vector<RowDesc>> blocks;
    std::vector<bool> shared;
    std::vector<uint32_t> ready_at;
    uint32_t published = 0;
    explicit Rank(ShapeConfig shape, uint32_t workers, bool fp32, bool rms) {
        run.shape = shape; run.epoch = 7; run.protocol_version = kProtocolVersion;
        run.pool_map = make_pool_map(1, 1, 1, 1, workers);
        const auto plan = compute_workspace_layout(shape, c::private_sizes(shape, workers));
        REQUIRE(plan.ok);
        memory.resize((plan.total_bytes + 128u) / 8u + 16u);
        run.workspace_base = (reinterpret_cast<uintptr_t>(memory.data()) + 127u) & ~uintptr_t{127};
        run.workspace_bytes = plan.total_bytes; run.regions = plan.regions;
        const uint64_t output_bytes = uint64_t{shape.num_tokens} * shape.hidden * (fp32 ? 4u : 2u);
        y.resize((output_bytes + 64u) / 8u + 8u, 0xccccccccccccccccull);
        run.output_y = reinterpret_cast<uintptr_t>(y.data());
        run.output_is_fp32 = fp32; run.enable_rms_norm = rms; run.rms_eps = 1e-5f;
        errors.resize(workers); ready_at.resize(shape.num_block_slots);
        c::initialize_host_workspace(run, reinterpret_cast<void*>(run.workspace_base));
        std::memset(region_ptr<uint8_t>(run.workspace_base, run.regions.return_buf), 0xff,
                    static_cast<size_t>(run.regions.return_buf.bytes));
        if (run.regions.shared_out.bytes)
            std::memset(region_ptr<uint8_t>(run.workspace_base, run.regions.shared_out), 0xff,
                        static_cast<size_t>(run.regions.shared_out.bytes));
        std::memset(region_ptr<uint8_t>(run.workspace_base, run.regions.return_map), 0xff,
                    static_cast<size_t>(run.regions.return_map.bytes));
    }
};

struct Packet {
    IO* owner;
    uint64_t sequence;
    uint32_t ready_at, source_rank, destination_rank, kind;
    const uint8_t* source;
    uint8_t* destination;
    uint32_t bytes;
};
struct World {
    std::vector<std::unique_ptr<Rank>> ranks;
    std::deque<Packet> packets;
    uint32_t tick = 0, workers, topk, hold_ready = kNone, hold_gdone = kNone;
    bool route_late = false, fail_network = false, hold_dend = false, hold_gend = false, hold_route = false, peer_mte = false;
    World(uint32_t size, uint32_t tokens, uint32_t p, uint32_t shared, uint32_t slots,
          uint32_t n, bool fp32 = false, bool rms = false, uint32_t hidden = 1024) : workers(n), topk(p) {
        for (uint32_t r = 0; r < size; ++r) {
            const uint32_t t = size > 1u && r == 1u ? 0u : tokens;
            ShapeConfig shape{size, r, size * 2u, shared, t, tokens ? tokens : 1u, p, hidden, 512, slots, 0};
            ranks.push_back(std::make_unique<Rank>(shape, workers, fp32, rms));
        }
        for (auto& rank : ranks)
            for (uint32_t i = 0; i < workers; ++i) {
                rank->adapters.push_back(std::make_unique<IO>(*this, *rank, i));
                rank->engines.push_back(std::make_unique<c::Engine<IO>>(*rank->adapters.back(), i, workers));
            }
        // Compact, deliberately non-affine ids. Unused mappings remain NONE.
        for (uint32_t r = 0; r < size; ++r) {
            auto& src = *ranks[r];
            std::vector<std::vector<RowDesc>> rows(size);
            for (uint32_t t = 0; t < src.run.shape.num_tokens; ++t) {
                uint32_t mask = 0;
                for (uint32_t k = 0; k < p; ++k) {
                    if (p > 1u && k == 1u && t % 2u == 0u) continue;
                    mask |= uint32_t{1} << k;
                    const uint32_t u = p * src.run.shape.num_max_tokens_per_rank - 1u - (t * p + k);
                    region_ptr<uint32_t>(src.run.workspace_base, src.run.regions.return_map)[uint64_t{t} * p + k] = u;
                    rows[(r + t + k % 2u) % size].push_back({r, t, k, u, .5f});
                }
                region_ptr<uint32_t>(src.run.workspace_base, src.run.regions.expect_mask)[t] = mask;
            }
            for (uint32_t dst = 0; dst < size; ++dst)
                for (size_t begin = 0; begin < rows[dst].size(); begin += kBlockM) {
                    const size_t end = std::min(begin + kBlockM, rows[dst].size());
                    ranks[dst]->blocks.emplace_back(rows[dst].begin() + begin, rows[dst].begin() + end);
                    ranks[dst]->shared.push_back(false);
                }
            if (shared) {
                for (uint32_t begin = 0; begin < src.run.shape.num_tokens; begin += kBlockM) {
                    std::vector<RowDesc> local;
                    for (uint32_t t = begin; t < std::min(begin + kBlockM, src.run.shape.num_tokens); ++t)
                        local.push_back({r, t, kNone, kNone, 1.f});
                    src.blocks.push_back(local); src.shared.push_back(true);
                }
            }
        }
    }

    void progress(uint32_t active_workers = 0u) {
        ++tick;
        for (auto& ptr : ranks) {
            auto& r = *ptr; const auto& run = r.run;
            if (!run.shape.rank || tick % 2u) { // different rank publication schedules
                if (r.published < r.blocks.size()) {
                    const uint32_t b = r.published, s = block_slot(b, run.shape.num_block_slots);
                    const uint32_t g = block_gen(b, run.shape.num_block_slots);
                    if (*signal_ptr(run.workspace_base, run.regions.block_free, s) == g - 1u) {
                        const auto& rows = r.blocks[b];
                        *block_desc_ptr(run.workspace_base + run.regions.block_desc.offset, s) =
                            {run.epoch, b, r.shared[b] ? 1u : 0u, r.shared[b] ? kNone : 0u,
                             r.shared[b] ? rows[0].token : 0u, static_cast<uint32_t>(rows.size())};
                        for (uint32_t m = 0; m < rows.size(); ++m) {
                            *row_desc_ptr(run.workspace_base, run.regions, s, m) = rows[m];
                            auto* z = region_ptr<uint16_t>(run.workspace_base, run.regions.z,
                                z_tile_byte_offset(s, m, 0, run.shape.hidden));
                            for (uint32_t h = 0; h < run.shape.hidden; ++h)
                                z[h] = narrow(r.shared[b] ? .0625f : sample(rows[m].src_rank, rows[m].token, rows[m].topk_pos, h));
                        }
                        *signal_ptr(run.workspace_base, run.regions.plan_ready, s) = g;
                        r.ready_at[s] = tick + 2u + b % 3u;
                        ++r.published;
                    }
                }
            }
            for (uint32_t s = 0; s < run.shape.num_block_slots; ++s) {
                const uint32_t g = *signal_ptr(run.workspace_base, run.regions.plan_ready, s);
                if (g && tick >= r.ready_at[s] && run.shape.rank != hold_gdone) {
                    for (uint32_t j = 0; j < run.shape.num_z_slices(); ++j)
                        *signal_ptr(run.workspace_base, run.regions.z_ready, z_ready_flat_idx(s, j, run.shape.num_z_slices())) = g;
                    *signal_ptr(run.workspace_base, run.regions.g_done, s) = g;
                }
            }
            if (!hold_dend && r.published == r.blocks.size()) {
                *signal_ptr(run.workspace_base, run.regions.nblocks) = static_cast<uint32_t>(r.blocks.size());
                *signal_ptr(run.workspace_base, run.regions.d_end) = run.epoch;
                if (!hold_gend && run.shape.rank != hold_gdone) {
                    bool all_gdone = true;
                    for (uint32_t s = 0; s < run.shape.num_block_slots && s < r.blocks.size(); ++s) {
                        const uint32_t exp_g = 1u + (static_cast<uint32_t>(r.blocks.size()) - 1u - s) / run.shape.num_block_slots;
                        if (*signal_ptr(run.workspace_base, run.regions.g_done, s) != exp_g) { all_gdone = false; break; }
                    }
                    if (all_gdone) *signal_ptr(run.workspace_base, run.regions.g_end) = run.epoch;
                }
            }
            if (!hold_route && (!route_late || tick > 80u))
                *signal_ptr(run.workspace_base, run.regions.route_ready) = run.epoch;
        }
        for (auto it = packets.begin(); it != packets.end();) {
            auto& packet = *it;
            const bool held = packet.kind == 1u && packet.source_rank == hold_ready;
            if (!held && tick >= packet.ready_at &&
                (packet.kind == 2u || packet.sequence == packet.owner->retired + 1u)) {
                if (packet.kind == 0u && fail_network) {
                    packet.owner->fault = 0x1234; it = packets.erase(it); continue;
                }
                if (packet.kind == 0u) std::memcpy(packet.destination, packet.source, packet.bytes);
                else *reinterpret_cast<uint32_t*>(packet.destination) = packet.owner->run.epoch;
                if (packet.kind == 2u) --packet.owner->pending_control;
                else packet.owner->retired = packet.sequence;
                it = packets.erase(it);
            } else ++it;
        }
        // Reverse order exposes asymmetric Send/Reduce and empty-segment races.
        const uint32_t step_n = active_workers ? active_workers : workers;
        for (auto& r : ranks)
            for (uint32_t i = step_n; i > 0u; --i) r->engines[i - 1u]->step();
    }
    bool done() const {
        for (const auto& r : ranks)
            if (*signal_ptr(r->run.workspace_base, r->run.regions.c_end) != r->run.epoch) return false;
        return true;
    }
    void finish() { for (uint32_t i = 0; i < 20000u && !done(); ++i) progress(); REQUIRE(done()); REQUIRE(packets.empty()); }
    void verify() const {
        for (const auto& r : ranks) {
            const auto& run = r->run;
            REQUIRE(!*signal_ptr(run.workspace_base, run.regions.abort_slots, 4));
            for (uint32_t s = 0; s < run.shape.num_block_slots; ++s) {
                const uint32_t n = static_cast<uint32_t>(r->blocks.size());
                REQUIRE(*signal_ptr(run.workspace_base, run.regions.block_free, s) ==
                    (s < n ? 1u + (n - 1u - s) / run.shape.num_block_slots : 0u));
            }
            const bool sentinel_mode = !r->adapters.empty() && r->adapters[0]->uses_sentinel_reduce();
            if (!sentinel_mode) {
                for (uint32_t k = 0; k < ranks.size(); ++k)
                    REQUIRE(*signal_ptr(run.workspace_base, run.regions.c_return_ctrl, k) == run.epoch);
            }
            const auto* ret_bank = reinterpret_cast<const uint16_t*>(
                run.workspace_base + run.regions.return_buf.offset + return_bank_offset(run.shape, run.epoch));
            const uint64_t row_stride = return_row_stride_elems(run.shape.hidden);
            for (uint32_t t = 0; t < run.shape.num_tokens; ++t) {
                std::vector<float> values(run.shape.hidden);
                long double squares = 0;
                const uint32_t mask = region_ptr<uint32_t>(run.workspace_base, run.regions.expect_mask)[t];
                for (uint32_t h = 0; h < run.shape.hidden; ++h) {
                    float sum = 0;
                    for (uint32_t k = 0; k < topk; ++k) if (mask & (uint32_t{1} << k)) {
                        const uint32_t u = region_ptr<uint32_t>(run.workspace_base, run.regions.return_map)[uint64_t{t} * topk + k];
                        const uint16_t actual = ret_bank[uint64_t{u} * row_stride + h];
                        REQUIRE(actual == narrow(sample(run.shape.rank, t, k, h)));
                        sum += sample(run.shape.rank, t, k, h);
                    }
                    if (run.shape.num_shared_experts) sum += .0625f;
                    values[h] = run.output_is_fp32 ? sum : widen(narrow(sum));
                    squares += static_cast<long double>(values[h]) * values[h];
                }
                const float inv = 1.f / std::sqrt(static_cast<float>(squares / run.shape.hidden) + run.rms_eps);
                for (uint32_t h = 0; h < run.shape.hidden; ++h) {
                    float expected = run.enable_rms_norm ? values[h] * inv : values[h];
                    if (!run.output_is_fp32) expected = widen(narrow(expected));
                    const uint64_t index = uint64_t{t} * run.shape.hidden + h;
                    const float actual = run.output_is_fp32 ? reinterpret_cast<const float*>(r->y.data())[index] :
                        widen(reinterpret_cast<const uint16_t*>(r->y.data())[index]);
                    REQUIRE(std::isfinite(actual));
                    REQUIRE(std::abs(actual - expected) <= (run.output_is_fp32 ? 1e-6f + 1e-5f * std::abs(expected) : 0.f));
                }
            }
            const size_t used = size_t{run.shape.num_tokens} * run.shape.hidden * (run.output_is_fp32 ? 4u : 2u);
            for (size_t b = used; b < r->y.size() * 8u; ++b)
                REQUIRE(reinterpret_cast<const uint8_t*>(r->y.data())[b] == 0xcc);
        }
    }
};

IO::IO(World& w, Rank& r, uint32_t worker)
    : world(w), rank(r), run(r.run), id(worker), mte_ops(run), mte(mte_ops) {}
struct CpuStopOps {
    static uint32_t load32(const uint32_t* p) { return *p; }
};
bool IO::stopped(c::StopSite) const {
    ++full_stop_calls;
    const bool stopped = c::StopSignals<CpuStopOps>(run).full();
    REQUIRE(stopped == any_abort_active<CpuStopOps>(run));
    return stopped;
}
void IO::poll_data() {
    ++data_polls;
    if (!fast_cq) return;
    for (auto it = world.packets.begin(); it != world.packets.end();) {
        if (it->owner != this || it->kind != 0) { ++it; continue; }
        REQUIRE(it->sequence == retired + 1u);
        std::memcpy(it->destination, it->source, it->bytes);
        ++retired;
        it = world.packets.erase(it);
    }
}
ErrorRecord IO::error(uint32_t worker) const {
    ++error_reads;
    return rank.errors[worker];
}
uint32_t IO::error_epoch(uint32_t worker) const { ++epoch_reads; return rank.errors[worker].epoch; }
void IO::record_error(const ErrorRecord& e) { if (!rank.errors[id].epoch) rank.errors[id] = e; }
void IO::publish_error(const ErrorRecord& e) {
    if (load(run.regions.abort_slots, 4) == run.epoch) return;
    *error_slot_ptr(run.workspace_base, run.regions, PoolId::kC) = ErrorSlot{e, {}};
    store(run.regions.abort_slots, 4, run.epoch); store(run.regions.local_stop, 0, run.epoch);
}
bool IO::is_mte_peer(uint32_t peer) const {
    return peer == run.shape.rank || (world.peer_mte && peer == (run.shape.rank + 1u) % run.shape.num_ranks);
}
bool IO::send(uint32_t s, uint32_t m, const RowDesc& row, bool shared, uint64_t& goal,
              uint64_t* mesh_goal, uint32_t, uint32_t) {
    if (mesh_goal) *mesh_goal = 0u;
    if (send_attempts++ == backpressure_at) return false;
    const auto* source = region_ptr<uint8_t>(run.workspace_base, run.regions.z, z_tile_byte_offset(s, m, 0, run.shape.hidden));
    auto& dst = world.ranks[row.src_rank]->run;
    const uint64_t row_stride = return_row_stride_bytes(run.shape.hidden);
    const uint64_t bank_off = shared ? shared_out_bank_offset(dst.shape, run.epoch)
                                     : return_bank_offset(dst.shape, run.epoch);
    const bool atomic_shared = shared && uses_shared_atomic_y();
    auto* target = atomic_shared
        ? reinterpret_cast<uint8_t*>(run.output_y + uint64_t{row.token} * (run.shape.hidden * 2u))
        : region_ptr<uint8_t>(dst.workspace_base, shared ? dst.regions.shared_out : dst.regions.return_buf,
            bank_off + uint64_t{shared ? row.token : row.return_id} * row_stride);
    const bool mapped_mte = world.peer_mte && row.src_rank == (run.shape.rank + 1u) % run.shape.num_ranks;
    if (row.src_rank == run.shape.rank || mapped_mte) {
        if (atomic_shared) {
            const uint32_t n = c::effective_pool_size(run);
            const auto pl = c::private_layout(run.shape.num_block_slots, n, run.shape.num_ranks, run.flags);
            if (private_load_relaxed(pl.output_y_zero_done) < c::sentinel_reset_workers(run, n)) {
                --send_attempts;
                return false;
            }
            ++shared_atomic_sends;
        }
        const uintptr_t dst_addr = reinterpret_cast<uintptr_t>(target) | (atomic_shared ? 1ull : 0ull);
        if (run.pool_map.pool_size[static_cast<uint32_t>(PoolId::kC)] > 1u)
            mte.submit(reinterpret_cast<uintptr_t>(source), dst_addr, run.shape.hidden * 2u);
        else std::memcpy(target, source, run.shape.hidden * 2u);
        goal = 0;
    }
    else {
        if (issued - retired >= queue_capacity) return false;
        goal = ++issued;
        ++staged;
        world.packets.push_back({this, goal, world.tick + 3u + id % 3u, run.shape.rank, row.src_rank,
            0u, source, target, run.shape.hidden * 2u});
    }
    if (urma_first) send_order.push_back(goal ? 1u : 0u);
    if (++writes == stop_after_writes) {
        if (stop_kind == 0) store(run.regions.local_stop, 0, run.epoch);
        else if (stop_kind == 1) store(run.regions.abort_slots, 0, run.epoch);
        else store(run.regions.peer_abort, 0, run.epoch);
    }
    return true;
}
bool IO::send_prepared_batch(const c::PreparedBlock* batch, uint32_t count,
                             uint32_t* block_goals, bool defer_mte, uint32_t* mesh_goals) {
    if (mesh_goals) {
        for (uint32_t k = 0; k < count; ++k) mesh_goals[k] = 0u;
    }
    if (!enable_simt_batch || !count || count > c::kRowBatchBlocks) return false;
    uint32_t total_rows = 0u;
    for (uint32_t k = 0; k < count; ++k) total_rows += batch[k].end - batch[k].begin;
    if (!total_rows || total_rows > c::kSimtMaxRows) return false;
    if (issued - retired + total_rows > queue_capacity ||
        (backpressure_at != kNone && send_attempts <= backpressure_at &&
         backpressure_at < send_attempts + total_rows)) {
        ++simt_fallbacks;
        return false;
    }
    const auto& shape = run.shape;
    const uint32_t row_bytes = shape.hidden * 2u;
    const uint64_t max_return_id = uint64_t{shape.num_topk} * shape.num_max_tokens_per_rank;
    struct UrmaItem { const uint8_t* src; uint8_t* dst; uint32_t dst_rank; };
    struct MteItem { uintptr_t src; uintptr_t dst; };
    std::vector<UrmaItem> urma_items;
    std::vector<MteItem> mte_items;
    uint32_t block_urma_end[c::kRowBatchBlocks]{};
    // Mirrors simt_build_send_batch_vf: validate all rows and partition URMA vs MTE
    // before mutating queue/MTE state; any bad route falls back cleanly to scalar.
    for (uint32_t k = 0; k < count; ++k) {
        const auto& item = batch[k];
        const bool shared = item.kind != 0u;
        const uint32_t before = static_cast<uint32_t>(urma_items.size());
        for (uint32_t m = item.begin; m < item.end; ++m) {
            RowDesc row{};
            std::memcpy(&row, row_cache + item.ub_offset + (m - item.begin) * sizeof(RowDesc), sizeof(RowDesc));
            const bool bad_route = row.src_rank >= shape.num_ranks || row.token >= shape.num_max_tokens_per_rank ||
                (row.src_rank == shape.rank && row.token >= shape.num_tokens) ||
                (shared ? (row.src_rank != shape.rank || row.topk_pos != kNone || row.return_id != kNone) :
                    (row.topk_pos >= shape.num_topk || row.return_id >= max_return_id));
            if (bad_route) { ++simt_fallbacks; return false; }
            const uint64_t z_off = z_tile_byte_offset(item.slot, m, 0, shape.hidden);
            auto& dst = world.ranks[row.src_rank]->run;
            const uint64_t row_stride = return_row_stride_bytes(shape.hidden);
            const uint64_t bank_off = shared ? shared_out_bank_offset(dst.shape, run.epoch)
                                             : return_bank_offset(dst.shape, run.epoch);
            const uint64_t off = bank_off + uint64_t{shared ? row.token : row.return_id} * row_stride;
            const auto& dst_region = shared ? dst.regions.shared_out : dst.regions.return_buf;
            if (!c::contains(run.regions.z.bytes, z_off, row_bytes) ||
                !c::contains(dst_region.bytes, off, row_bytes)) {
                ++simt_fallbacks;
                return false;
            }
            const auto* source = region_ptr<uint8_t>(run.workspace_base, run.regions.z, z_off);
            const bool atomic_shared = shared && uses_shared_atomic_y();
            auto* target = atomic_shared
                ? reinterpret_cast<uint8_t*>(run.output_y + uint64_t{row.token} * row_bytes)
                : region_ptr<uint8_t>(dst.workspace_base, dst_region, off);
            const bool mapped_mte = world.peer_mte && row.src_rank == (shape.rank + 1u) % shape.num_ranks;
            if (shared || row.src_rank == shape.rank || mapped_mte) {
                if (atomic_shared) {
                    const uint32_t n = c::effective_pool_size(run);
                    const auto pl = c::private_layout(shape.num_block_slots, n, shape.num_ranks, run.flags);
                    REQUIRE(private_load_relaxed(pl.output_y_zero_done) >= c::sentinel_reset_workers(run, n));
                    ++shared_atomic_sends;
                }
                mte_items.push_back({reinterpret_cast<uintptr_t>(source),
                    reinterpret_cast<uintptr_t>(target) | (atomic_shared ? 1ull : 0ull)});
            } else {
                urma_items.push_back({source, target, row.src_rank});
            }
        }
        const uint32_t after = static_cast<uint32_t>(urma_items.size());
        block_urma_end[k] = after > before ? after : 0u;
    }
    // Flush staged WQEs first (mirrors DeviceIO::run_simt_prepare_batch).
    if (staged) flush_data(1u);
    const uint64_t base_issued = issued;
    // Single-batch single-doorbell: emit all URMA WQEs before MTE copies.
    if (!urma_items.empty()) {
        for (const auto& u : urma_items) {
            const uint64_t seq = ++issued;
            world.packets.push_back({this, seq, world.tick + 3u + id % 3u, shape.rank, u.dst_rank,
                0u, u.src, u.dst, row_bytes});
            if (urma_first) send_order.push_back(1u);
        }
        ++data_flushes;
    }
    if (defer_mte && deferred_mte.size() + mte_items.size() <= c::kMaxDeferredMteJobs) {
        for (const auto& m : mte_items) {
            deferred_mte.emplace_back(m.src, m.dst);
            if (urma_first) send_order.push_back(0u);
        }
    } else {
        for (const auto& m : mte_items) {
            if (run.pool_map.pool_size[static_cast<uint32_t>(PoolId::kC)] > 1u)
                mte.submit(m.src, m.dst, row_bytes);
            else std::memcpy(reinterpret_cast<void*>(m.dst), reinterpret_cast<const void*>(m.src), row_bytes);
            if (urma_first) send_order.push_back(0u);
        }
    }
    for (uint32_t k = 0; k < count; ++k)
        block_goals[k] = block_urma_end[k] ? (base_issued + block_urma_end[k]) : 0u;
    send_attempts += total_rows;
    writes += total_rows;
    ++simt_batches;
    return true;
}
bool IO::notify(uint32_t peer, bool abort) {
    if (!abort && peer == stall_peer) { stall_peer = kNone; return false; }
    auto& dst = world.ranks[peer]->run;
    auto* target = signal_ptr(dst.workspace_base, abort ? dst.regions.peer_abort : dst.regions.c_return_ctrl, run.shape.rank);
    if (peer == run.shape.rank) *target = run.epoch;
    else {
        if (!abort && issued - retired >= queue_capacity) return false;
        if (abort) ++pending_control;
        const uint64_t seq = abort ? 0u : ++issued;
        world.packets.push_back({this, seq, world.tick + 2u, run.shape.rank, peer, abort ? 2u : 1u,
            nullptr, reinterpret_cast<uint8_t*>(target), 4});
    }
    if (urma_first && !abort) notify_order.push_back(is_mte_peer(peer) ? 0u : 1u);
    ++notifications;
    return true;
}
bool IO::probe_token_coarse(uint32_t t, const uint32_t* ids, uint32_t count, uint8_t& probed) {
    ++sentinel_coarse_probes;
    const uint64_t row_bytes = uint64_t{run.shape.hidden} * 2u;
    const uint64_t tail_off = row_bytes - 2u;
    const uint64_t row_stride = return_row_stride_bytes(run.shape.hidden);
    if (run.shape.num_shared_experts && !uses_shared_atomic_y()) {
        if (probed == 0u) {
            const uint64_t sh_base = run.workspace_base + run.regions.shared_out.offset +
                shared_out_bank_offset(run.shape, run.epoch) + tail_off;
            const uint16_t val = *reinterpret_cast<const uint16_t*>(sh_base + uint64_t{t} * row_stride);
            if (val == kCombineSentinelBF16) return false;
            ++probed;
        }
        if (probed <= count) {
            const uint64_t ret_base = run.workspace_base + run.regions.return_buf.offset +
                return_bank_offset(run.shape, run.epoch) + tail_off;
            while (probed <= count) {
                const uint16_t val = *reinterpret_cast<const uint16_t*>(ret_base + uint64_t{ids[probed - 1u]} * row_stride);
                if (val == kCombineSentinelBF16) return false;
                ++probed;
            }
        }
        return true;
    }
    if (probed < count) {
        const uint64_t ret_base = run.workspace_base + run.regions.return_buf.offset +
            return_bank_offset(run.shape, run.epoch) + tail_off;
        while (probed < count) {
            const uint16_t val = *reinterpret_cast<const uint16_t*>(ret_base + uint64_t{ids[probed]} * row_stride);
            if (val == kCombineSentinelBF16) return false;
            ++probed;
        }
    }
    return true;
}
uint32_t IO::reduce_sentinel_launch(uint32_t t, const uint32_t* ids, uint32_t count) {
    ++sentinel_tries;
    const uint32_t out = sentinel_slot_idx++ & 1u;
    REQUIRE(!sentinel_slots[out].active);
    if (prefetches) {
        const uint32_t stage = sentinel_stage_idx++ & 1u;
        REQUIRE(prefetched[stage] == t && saved_ids[stage] == std::vector<uint32_t>(ids, ids + count));
        prefetched[stage] = kNone;
    }
    bool hit = true;
    const uint64_t row_stride = return_row_stride_bytes(run.shape.hidden);
    const uint64_t ret_base = run.workspace_base + run.regions.return_buf.offset +
        return_bank_offset(run.shape, run.epoch);
    // Check the second 256B vector ([256..511]) of every 512B chunk (matching vf_combine_reduce_sentinel_512b_tail).
    for (uint32_t k = 0u; k < count && hit; ++k) {
        const auto* row_ptr = reinterpret_cast<const uint16_t*>(ret_base + uint64_t{ids[k]} * row_stride);
        for (uint32_t h = 0u; h < run.shape.hidden && hit; h += 256u) {
            const uint32_t check_begin = (h + 256u <= run.shape.hidden) ? (h + 128u) : h;
            const uint32_t check_end = std::min(h + 256u, run.shape.hidden);
            for (uint32_t j = check_begin; j < check_end; ++j) {
                if (row_ptr[j] == kCombineSentinelBF16) { hit = false; break; }
            }
        }
    }
    if (run.shape.num_shared_experts && !uses_shared_atomic_y() && hit) {
        const auto* sh_ptr = reinterpret_cast<const uint16_t*>(
            run.workspace_base + run.regions.shared_out.offset +
            shared_out_bank_offset(run.shape, run.epoch) + uint64_t{t} * row_stride);
        for (uint32_t h = 0u; h < run.shape.hidden && hit; h += 256u) {
            const uint32_t check_begin = (h + 256u <= run.shape.hidden) ? (h + 128u) : h;
            const uint32_t check_end = std::min(h + 256u, run.shape.hidden);
            for (uint32_t j = check_begin; j < check_end; ++j) {
                if (sh_ptr[j] == kCombineSentinelBF16) { hit = false; break; }
            }
        }
    }
    auto& slot = sentinel_slots[out];
    slot.token = t;
    slot.count = count;
    for (uint32_t k = 0u; k < count; ++k) slot.ids[k] = ids[k];
    slot.hit = hit;
    slot.active = true;
    return out;
}
bool IO::reduce_sentinel_commit(uint32_t t, uint32_t out) {
    REQUIRE(out < 2u && sentinel_slots[out].active && sentinel_slots[out].token == t);
    auto slot = sentinel_slots[out];
    sentinel_slots[out].active = false;
    if (!slot.hit) {
        ++sentinel_misses;
        return false;
    }
    if (uses_shared_atomic_y()) {
        const uint32_t n = c::effective_pool_size(run);
        const auto pl = c::private_layout(run.shape.num_block_slots, n, run.shape.num_ranks, run.flags);
        REQUIRE(private_load_relaxed(pl.output_y_zero_done) >= c::sentinel_reset_workers(run, n));
        const auto* ret_bank = reinterpret_cast<const uint16_t*>(
            run.workspace_base + run.regions.return_buf.offset + return_bank_offset(run.shape, run.epoch));
        const uint64_t row_stride = return_row_stride_elems(run.shape.hidden);
        auto* out_y = reinterpret_cast<uint16_t*>(run.output_y) + uint64_t{t} * run.shape.hidden;
        for (uint32_t h = 0u; h < run.shape.hidden; ++h) {
            float val = 0.0f;
            for (uint32_t k = 0u; k < slot.count; ++k) {
                val += widen(ret_bank[uint64_t{slot.ids[k]} * row_stride + h]);
            }
            const uint16_t routed_bf16 = narrow(val);
            out_y[h] = narrow(widen(out_y[h]) + widen(routed_bf16));
        }
        ++outputs;
        ++shared_atomic_reduces;
        return true;
    }
    // Temporarily suppress the prefetch assertion inside reduce() since we verified it in launch().
    const uint32_t saved_prefetches = prefetches;
    prefetches = 0u;
    const bool ok = reduce(t, slot.ids, slot.count);
    prefetches = saved_prefetches;
    return ok;
}
void IO::reset_inactive_bank(uint32_t reduce_id, uint32_t num_reducers) {
    ++sentinel_resets;
    if (!num_reducers || reduce_id >= num_reducers) return;
    constexpr uint64_t kChunkBytes = kCombineReturnRowAlignBytes;
    constexpr uint64_t kTailOffset = kChunkBytes - 32u;
    const uint64_t row_stride = return_row_stride_bytes(run.shape.hidden);
    const uint64_t chunks_per_row = row_stride / kChunkBytes;
    const uint64_t total_ret_rows = uint64_t{run.shape.num_topk} * run.shape.num_max_tokens_per_rank;
    const uint64_t ret_per = (total_ret_rows + num_reducers - 1u) / num_reducers;
    const uint64_t ret_begin = uint64_t{reduce_id} * ret_per;
    const uint64_t ret_end = std::min(ret_begin + ret_per, total_ret_rows);
    const uint64_t ret_base = run.workspace_base + run.regions.return_buf.offset +
        return_bank_offset(run.shape, run.epoch, true);
    for (uint64_t r = ret_begin; r < ret_end; ++r) {
        for (uint64_t c = 0u; c < chunks_per_row; ++c) {
            std::memset(reinterpret_cast<void*>(ret_base + r * row_stride + c * kChunkBytes + kTailOffset), 0xff, 32u);
        }
    }
    if (uses_shared_atomic_y()) {
        const uint32_t total_toks = run.shape.num_tokens;
        const uint32_t tok_per = (total_toks + num_reducers - 1u) / num_reducers;
        const uint32_t tok_begin = reduce_id * tok_per;
        const uint32_t tok_end = std::min(tok_begin + tok_per, total_toks);
        if (tok_begin < tok_end) {
            auto* out_y = reinterpret_cast<uint16_t*>(run.output_y);
            std::memset(out_y + uint64_t{tok_begin} * run.shape.hidden, 0,
                        uint64_t{tok_end - tok_begin} * run.shape.hidden * sizeof(uint16_t));
        }
        const uint32_t n = c::effective_pool_size(run);
        const auto pl = c::private_layout(run.shape.num_block_slots, n, run.shape.num_ranks, run.flags);
        const uint32_t prev = private_atomic_add(pl.output_y_zero_done, 1u);
        if (prev + 1u == c::sentinel_reset_workers(run, n)) {
            *output_y_zero_ready_ptr(run.workspace_base, run.regions) = run.epoch;
        }
    } else if (run.shape.num_shared_experts && run.regions.shared_out.bytes > 0u) {
        const uint64_t total_sh_rows = run.shape.num_max_tokens_per_rank;
        const uint64_t sh_per = (total_sh_rows + num_reducers - 1u) / num_reducers;
        const uint64_t sh_begin = uint64_t{reduce_id} * sh_per;
        const uint64_t sh_end = std::min(sh_begin + sh_per, total_sh_rows);
        const uint64_t sh_base = run.workspace_base + run.regions.shared_out.offset +
            shared_out_bank_offset(run.shape, run.epoch, true);
        for (uint64_t r = sh_begin; r < sh_end; ++r) {
            for (uint64_t c = 0u; c < chunks_per_row; ++c) {
                std::memset(reinterpret_cast<void*>(sh_base + r * row_stride + c * kChunkBytes + kTailOffset), 0xff, 32u);
            }
        }
    }
}
bool IO::reduce(uint32_t t, const uint32_t* ids, uint32_t count) {
    if (prefetches) {
        const uint32_t stage = outputs % 2u;
        REQUIRE(prefetched[stage] == t && saved_ids[stage] == std::vector<uint32_t>(ids, ids + count));
        prefetched[stage] = kNone;
    }
    std::vector<float> values(run.shape.hidden);
    float squares[64]{};
    const auto ub = c::ub_plan(run.shape, run.output_is_fp32, run.enable_rms_norm);
    REQUIRE(ub.ok);
    const auto* ret_bank = reinterpret_cast<const uint16_t*>(
        run.workspace_base + run.regions.return_buf.offset + return_bank_offset(run.shape, run.epoch));
    const auto* sh_bank = run.shape.num_shared_experts ? reinterpret_cast<const uint16_t*>(
        run.workspace_base + run.regions.shared_out.offset + shared_out_bank_offset(run.shape, run.epoch)) : nullptr;
    const uint64_t row_stride = return_row_stride_elems(run.shape.hidden);
    for (uint32_t base = 0; base < run.shape.hidden; base += ub.q) {
        for (uint32_t h = base; h < std::min(base + ub.q, run.shape.hidden); ++h) {
            float value = 0;
            for (uint32_t k = 0; k < count; ++k)
                value += widen(ret_bank[uint64_t{ids[k]} * row_stride + h]);
            if (run.shape.num_shared_experts)
                value += widen(sh_bank[uint64_t{t} * row_stride + h]);
            values[h] = run.output_is_fp32 ? value : widen(narrow(value));
            squares[h % 64u] += values[h] * values[h];
        }
    }
    float total = 0; for (float square : squares) total += square;
    const float inv = 1.f / std::sqrt(total / run.shape.hidden + run.rms_eps);
    for (uint32_t h = 0; h < run.shape.hidden; ++h) {
        const float value = run.enable_rms_norm ? values[h] * inv : values[h];
        const uint64_t index = uint64_t{t} * run.shape.hidden + h;
        if (run.output_is_fp32) reinterpret_cast<float*>(run.output_y)[index] = value;
        else reinterpret_cast<uint16_t*>(run.output_y)[index] = narrow(value);
    }
    ++outputs;
    if (outputs == stop_after_outputs) {
        if (!stop_kind) store(run.regions.local_stop, 0, run.epoch);
        else if (stop_kind == 1) store(run.regions.abort_slots, 0, run.epoch);
        else store(run.regions.peer_abort, 0, run.epoch);
    }
    return true;
}

static void test_partition_and_capacity() {
    for (uint32_t n : {1u, 3u, 8u}) for (uint32_t b = 0; b < 17; ++b)
        for (uint32_t valid : {1u, 3u, 13u, 127u, 128u}) {
            uint32_t visits[128]{};
            for (uint32_t i = 0; i < n; ++i) {
                const auto part = c::partition(valid, b, i, n);
                for (uint32_t m = part.begin; m < part.end; ++m) ++visits[m];
            }
            for (uint32_t m = 0; m < 128; ++m) REQUIRE(visits[m] == (m < valid ? 1u : 0u));
        }
    // Verify EP32 8-sender block-rotating contiguous partition balances URMA
    // and MTE rows across all 48 blocks for every local_rank (0..7).
    for (uint32_t rank : {0u, 3u, 7u, 16u, 24u, 31u}) {
        const uint32_t node = rank / 8u;
        for (uint32_t id = 0; id < 8u; ++id) {
            uint32_t urma = 0, local = 0;
            for (uint32_t b = 0; b < 48u; ++b) {
                const auto seg = c::partition(128u, b, id, 8u);
                REQUIRE(seg.end - seg.begin == 16u);
                for (uint32_t m = seg.begin; m < seg.end; ++m) {
                    const uint32_t src = (rank + 32u - (m % 32u)) % 32u;
                    if (src / 8u == node) ++local;
                    else ++urma;
                }
            }
            REQUIRE(urma == 576u && local == 192u);
        }
    }
    // Verify Stage 2-fix / 14 asymmetric reduce_range() partitions [0, num_tokens)
    // with zero overlap/gaps and excludes S0 whenever workers > 1.
    REQUIRE(c::groups(16u).send == 8u && c::groups(16u).reduce == 8u);
    REQUIRE(c::groups(24u).send == 8u && c::groups(24u).reduce == 16u);
    REQUIRE(c::groups(32u).send == 8u && c::groups(32u).reduce == 24u);
    REQUIRE(c::groups(40u).send == 8u && c::groups(40u).reduce == 32u);
    REQUIRE(c::full5_combine_total_workers(16u, 16u) == 32u);
    REQUIRE(c::full5_combine_total_workers(24u, 8u) == 32u);
    REQUIRE(c::full5_combine_total_workers(16u, 0u) == 16u);
    REQUIRE(c::full5_combine_total_workers(8u, 8u) == 8u);
    REQUIRE(c::full5_combine_total_workers(0u, 16u, kFlagFusedDispatchCombine32) == 48u);
    REQUIRE(c::groups(48u, kFlagFusedDispatchCombine32).send == kFusedCombineSendWorkers);
    REQUIRE(c::groups(48u, kFlagFusedDispatchCombine32).reduce == 48u - kFusedCombineSendWorkers);
    REQUIRE(c::reduce_workers(48u) == 47u && c::reduce_range(0u, 48u, 1024u).count() == 0u);
    REQUIRE(c::reduce_range(8u, 48u, 1024u).count() == 23u && c::reduce_range(47u, 48u, 1024u).count() == 22u);
    REQUIRE(c::reduce_range(1u, 48u, 1024u).count() == 19u && c::reduce_range(7u, 48u, 1024u).count() == 18u);
    for (uint32_t n : {1u, 2u, 3u, 4u, 6u, 16u, 24u, 32u, 40u})
        for (uint32_t tokens : {0u, 1u, 7u, 8u, 9u, 39u, 256u, 1024u}) {
            std::vector<uint32_t> seen(tokens, 0u);
            for (uint32_t id = 0; id < n; ++id) {
                const auto r = c::reduce_range(id, n, tokens);
                if (n > 1u && id == 0u) REQUIRE(r.count() == 0u && c::reduce_slot(id, n) == kNone);
                uint32_t cnt = 0;
                for (uint32_t t = r.begin; t < r.end; t += r.stride) {
                    REQUIRE(t < tokens);
                    ++seen[t]; ++cnt;
                }
                REQUIRE(cnt == r.count());
            }
            for (uint32_t t = 0; t < tokens; ++t) REQUIRE(seen[t] == 1u);
        }
    // On EP32 BS1024 16-AIV (9:8 weight, contiguous slices): 8 dedicated reducers
    // take 576 tokens (72 each), 7 collaborative Send workers (S1..S7) take
    // 448 tokens (64 each), and S0 takes 0 tokens.
    REQUIRE(c::reduce_workers(16u) == 15u && c::reduce_range(0u, 16u, 1024u).count() == 0u);
    REQUIRE(c::reduce_range(8u, 16u, 1024u).count() == 72u && c::reduce_range(1u, 16u, 1024u).count() == 64u);
    REQUIRE(c::reduce_range(8u, 16u, 1024u).stride == 1u && c::reduce_range(1u, 16u, 1024u).stride == 1u);
    // On 24-AIV (8 Send + 16 Reduce) and 32-AIV (8 Send + 24 Reduce) BS1024:
    // 4-token head-start yields 45..46 vs 41..42 (24-AIV) and 33..34 vs 29..30
    // (32-AIV) so dedicated and collaborative reducers finish within <0.5 us.
    REQUIRE(c::reduce_workers(24u) == 23u && c::reduce_range(0u, 24u, 1024u).count() == 0u);
    REQUIRE(c::reduce_range(8u, 24u, 1024u).count() == 46u && c::reduce_range(23u, 24u, 1024u).count() == 45u);
    REQUIRE(c::reduce_range(1u, 24u, 1024u).count() == 42u && c::reduce_range(7u, 24u, 1024u).count() == 41u);
    REQUIRE(c::reduce_workers(32u) == 31u && c::reduce_range(0u, 32u, 1024u).count() == 0u);
    REQUIRE(c::reduce_range(8u, 32u, 1024u).count() == 34u && c::reduce_range(31u, 32u, 1024u).count() == 33u);
    REQUIRE(c::reduce_range(1u, 32u, 1024u).count() == 30u && c::reduce_range(7u, 32u, 1024u).count() == 29u);
    ShapeConfig s{1, 0, 1, 2, 1, 1, 32, 5120, 2304, 1, 0};
    const auto ub = c::ub_plan(s, true, true);
    REQUIRE(ub.ok && ub.q < s.hidden && ub.used <= deep_gemm::UBSizeBytes);
    REQUIRE(!c::ub_plan(s, true, true, 5120).ok);
    REQUIRE(c::ub_plan(s, true, true, 1024).ok);
    const auto send_ub = c::send_ub_plan(5120);
    REQUIRE(send_ub.ok && send_ub.row_bytes == 10240u && send_ub.stride == 10240u);
    constexpr uint32_t start = c::kScratchBytes;
    REQUIRE(c::kWqeBatch == 64u && start == 12288u);
    REQUIRE(c::kQueueBytes * 2u <= c::kCopyOffset && c::kCopyOffset + 4096u == start);
    REQUIRE(send_ub.stages == c::kMaxSendMteStages && send_ub.stages == 5u);
    for (uint32_t st = 0; st < send_ub.stages; ++st)
        REQUIRE(send_ub.buffer[st] == start + st * 10240u);
    REQUIRE(send_ub.used == start + 51200u && !send_ub.simt);
    auto ep16 = c::send_ub_plan(5120, 16);
    REQUIRE(ep16.peers == send_ub.used && ep16.simt == ep16.peers + 1024u &&
            ep16.deferred_mte == ep16.simt + c::kSimtWorkspaceBytes &&
            ep16.mesh_rows == ep16.deferred_mte + c::kDeferredMteBytes &&
            ep16.mesh_wqe_out == ep16.mesh_rows + c::kMeshRowCacheBytes &&
            ep16.peers_2p == (ep16.prebuild_clos ? (ep16.prebuild_clos + c::kPrebuildArenaBytes) : 0u) &&
            ep16.used == (ep16.peers_2p ? (ep16.peers_2p + 1024u)
                                        : (ep16.prebuild_clos ? (ep16.prebuild_clos + c::kPrebuildArenaBytes)
                                                              : (ep16.mesh_wqe_out + c::kMeshWqeOutBytes))));
    auto ep256 = c::send_ub_plan(5120, kMaxRanks);
    REQUIRE(ep256.simt == ep256.peers + kMaxRanks * 64u &&
            ep256.deferred_mte == ep256.simt + c::kSimtWorkspaceBytes &&
            ep256.mesh_rows == ep256.deferred_mte + c::kDeferredMteBytes &&
            ep256.mesh_wqe_out == ep256.mesh_rows + c::kMeshRowCacheBytes &&
            ep256.peers_2p == 0u &&
            ep256.used == (ep256.prebuild_clos ? (ep256.prebuild_clos + c::kPrebuildArenaBytes)
                                               : (ep256.mesh_wqe_out + c::kMeshWqeOutBytes)));
    auto tight = c::send_ub_plan((deep_gemm::UBSizeBytes - c::kScratchBytes) / 4u, kMaxRanks);
    REQUIRE(tight.ok && tight.stages == 2u && !tight.peers && !tight.simt);
    RunConfig single{};
    single.shape.num_ranks = 16;
    single.shape.hidden = 5120;
    auto& workers = single.pool_map.pool_size[static_cast<uint32_t>(PoolId::kC)];
    workers = 1;
    REQUIRE(!c::peer_table(single).bytes());
    workers = 16;
    REQUIRE(c::peer_table(single).row_bytes() == 1024u);
    single.shape.hidden = tight.row_bytes / 2u;
    REQUIRE(!c::peer_table(single).bytes());
    REQUIRE(c::send_ub_plan(5136).stride == 10368u);
    REQUIRE(!c::send_ub_plan(deep_gemm::UBSizeBytes).ok);
    REQUIRE(!c::send_ub_plan(UINT32_MAX).ok);
    s.hidden = 65536; REQUIRE(!c::ub_plan(s, true, true).ok);
    uint32_t span = 0;
    REQUIRE(c::completion_span(14, 19, 2, 16, span) && span == 5u);
    REQUIRE(c::completion_span(UINT32_MAX - 2u, 2u, 1, 16, span) && span == 5u);
    REQUIRE(!c::completion_span(14, 16, 2, 16, span));
    REQUIRE(!c::completion_span(16, 16, 15, 16, span));
    REQUIRE(!c::completion_span(0, 17, 0, 16, span));
}

static void test_segment_mte(uint32_t hidden, uint32_t stages) {
    RunConfig run{}; run.shape.hidden = hidden;
    const uint32_t bytes = run.shape.hidden * 2u;
    for (uint32_t rows : {0u, 1u, 2u, 3u, 5u, 16u}) {
        std::vector<uint8_t> source(bytes * rows), destination(bytes * rows, 0xcc);
        for (size_t i = 0; i < source.size(); ++i) source[i] = static_cast<uint8_t>(i * 13u + i / bytes);
        HostMteOps ops(run);
        c::SegmentMte<HostMteOps> pipeline(ops);
        // A second segment proves that drain consumes all reuse events and
        // restarts at stage zero without a phantom wait on an unused buffer.
        for (uint32_t segment = 0; segment < 2u; ++segment) {
            for (uint32_t row = 0; row < rows; ++row)
                pipeline.submit(reinterpret_cast<uintptr_t>(source.data() + row * bytes),
                    reinterpret_cast<uintptr_t>(destination.data() + row * bytes), bytes);
            pipeline.drain(); pipeline.drain();
            REQUIRE(pipeline.idle() && source == destination);
        }
        REQUIRE(ops.finishes == (rows ? 2u : 0u));
        REQUIRE(ops.max_pending == std::min(rows, stages));
        for (const auto& batch : ops.batches) {
            REQUIRE(batch.size() == rows);
            for (size_t i = 0; i < batch.size(); ++i) REQUIRE(batch[i] == (i % stages));
        }
    }
}

static void test_mixed_mte_and_exit_paths() {
    World mixed(3, 8, 1, 0, 1, 2, false, false, 5120);
    mixed.peer_mte = true;
    for (auto& rank : mixed.ranks) {
        // Interleave local/mapped-MTE and URMA rows in the same routed block.
        std::vector<RowDesc> rows;
        for (size_t i = 0; ; ++i) {
            const size_t before = rows.size();
            for (const auto& block : rank->blocks) if (i < block.size()) rows.push_back(block[i]);
            if (rows.size() == before) break;
        }
        REQUIRE(rows.size() <= kBlockM);
        rank->blocks = {rows}; rank->shared = {false};
    }
    auto& first = *mixed.ranks[0]->adapters[0];
    REQUIRE(mixed.ranks[0]->blocks[0][0].src_rank == 0u);
    REQUIRE(mixed.ranks[0]->blocks[0][1].src_rank == 2u);
    // Model SQ backpressure immediately after a local MTE submission.
    first.backpressure_at = 1;
    mixed.finish(); mixed.verify();
    REQUIRE(first.mte_ops.batches.size() >= 2u && first.mte_ops.batches[0] == std::vector<uint32_t>{0u});
    REQUIRE(first.issued && first.mte_ops.max_pending == 2u);
    REQUIRE(mixed.ranks[1]->adapters[0]->mte_ops.finishes); // mapped peer MTE, no self rows
    for (const auto& rank : mixed.ranks) for (const auto& io : rank->adapters) {
        REQUIRE(io->mte.idle());
        const uint32_t stages = io->mte_ops.stages_count();
        for (const auto& batch : io->mte_ops.batches)
            for (size_t i = 0; i < batch.size(); ++i) REQUIRE(batch[i] == (i % stages));
    }
    World urma(3, 8, 1, 0, 1, 2);
    urma.finish(); urma.verify();
    REQUIRE(urma.ranks[1]->adapters[0]->issued && !urma.ranks[1]->adapters[0]->mte_ops.finishes);

    // Stage 1: single-pass ramp-up first doorbell and URMA-first Ready notification.
    {
        World opt(4, 16, 1, 0, 1, 2, false, false, 5120);
        opt.peer_mte = true;
        for (auto& rank : opt.ranks) {
            std::vector<RowDesc> rows;
            for (size_t i = 0; ; ++i) {
                const size_t before = rows.size();
                for (const auto& block : rank->blocks) if (i < block.size()) rows.push_back(block[i]);
                if (rows.size() == before) break;
            }
            REQUIRE(rows.size() <= kBlockM);
            rank->blocks = {rows}; rank->shared = {false};
            rank->adapters[0]->urma_first = true;
            rank->adapters[0]->queue_capacity = 32;
        }
        auto& r0 = *opt.ranks[0]->adapters[0];
        r0.backpressure_at = 2;
        r0.stall_peer = 3;
        opt.finish(); opt.verify();
        REQUIRE(r0.data_flushes >= 1u);
        // Remote URMA Ready notifications precede local MTE/self Ready.
        bool seen_local_notify = false;
        uint32_t remote_ready = 0, local_ready = 0;
        for (uint32_t kind : r0.notify_order) {
            if (!kind) { seen_local_notify = true; ++local_ready; }
            else { REQUIRE(!seen_local_notify); ++remote_ready; }
        }
        REQUIRE(remote_ready == 2u && local_ready == 2u && r0.ready_flushes >= 1u);
    }

    for (bool stop_during_drain : {false, true}) {
        World bad(1, 3, 1, 0, 1, 2);
        auto& rank = *bad.ranks[0];
        auto& io = *rank.adapters[0];
        if (stop_during_drain) io.mte_ops.stop_on_finish = true;
        else rank.blocks[0][1].return_id = kNone; // fail after submitting the first MTE row
        for (uint32_t i = 0; i < 30u; ++i) bad.progress();
        REQUIRE(io.mte.idle() && io.mte_ops.finishes == 1u && io.stopped());
        REQUIRE(!io.private_load(0)); // no SendDone after a failed/stopped drain
        REQUIRE(!io.load(rank.run.regions.block_free) && !io.load(rank.run.regions.c_end));
        REQUIRE(io.writes == (stop_during_drain ? 3u : 1u));
    }
}

static void test_stop_interval() {
    for (uint32_t kind : {0u, 1u, 2u}) for (uint32_t after : {1u, 16u, 17u}) {
        World world(1, 17, 1, 0, 1, 2);
        auto& rank = *world.ranks[0];
        auto& io = *rank.adapters[0];
        io.stop_kind = kind;
        io.stop_after_writes = after;
        for (unsigned i = 0; i < 20; ++i) world.progress();
        const uint32_t expected = kind ? 17u :
            std::min(17u, (after + c::kLocalStopInterval - 1u) / c::kLocalStopInterval * c::kLocalStopInterval);
        REQUIRE(io.writes == expected);
        REQUIRE(io.stopped() && io.mte.idle() && !io.private_load(0));
        REQUIRE(!io.load(rank.run.regions.block_free) && !io.load(rank.run.regions.c_end));
        REQUIRE(!io.load(rank.run.regions.c_return_ctrl));
    }
    // Cumulative full-stop check fires across blocks at kFullStopInterval rows.
    for (uint32_t kind : {1u, 2u}) {
        World world(1, 140, 1, 0, 2, 2);
        auto& rank = *world.ranks[0];
        auto& io = *rank.adapters[0];
        io.stop_kind = kind;
        io.stop_after_writes = 10;
        for (unsigned i = 0; i < 30; ++i) world.progress();
        REQUIRE(io.writes == c::kFullStopInterval);
        REQUIRE(io.stopped() && io.mte.idle() && !io.private_load(0));
        REQUIRE(!io.load(rank.run.regions.block_free) && !io.load(rank.run.regions.c_end));
    }
    World resume(1, 20, 1, 0, 1, 2);
    auto& io = *resume.ranks[0]->adapters[0];
    io.backpressure_at = 3;
    io.stop_kind = 0; io.stop_after_writes = 4;
    for (unsigned i = 0; i < 20; ++i) resume.progress();
    REQUIRE(io.row_batches == 2u &&
            io.row_begin == 3u && io.row_end == 20);
    REQUIRE(io.writes == 3u + c::kLocalStopInterval && !io.private_load(0));
}

static void test_push_resume() {
    // Rank 1's first segment is entirely remote. The first attempt stalls
    // before row zero, then the same task waits for a delayed completion.
    World world(3, 3, 1, 0, 1, 2);
    auto& rank = *world.ranks[1];
    auto& io = *rank.adapters[0];
    io.backpressure_at = 0;
    for (uint32_t i = 0; i < 20 && !io.send_attempts; ++i) world.progress();
    REQUIRE(rank.engines[0]->push.active && !io.submitted && !io.issued);
    world.progress();
    REQUIRE(io.submitted == 1 && io.peak_pending == 1 && io.issued && !io.retired);
    for (unsigned retry = 0; retry < 3; ++retry) rank.engines[0]->step();
    REQUIRE(io.submitted == 1 && !io.private_load(0) && io.row_batches == 2u);
    REQUIRE(!io.load(rank.run.regions.block_free));
    world.finish(); world.verify();
    REQUIRE(io.submitted == rank.blocks.size());

    World tail(1, 1, 1, 0, 1, 6);
    tail.finish(); tail.verify();
    auto& empty = *tail.ranks[0]->adapters[1];
    REQUIRE(!empty.writes && !empty.row_batches && empty.submitted == 1 && empty.private_load(1) == 1);
}

static void test_rotating_probes_and_retirement(bool fast_cq) {
    // Keep the preferred slot blocked and expose only a slot beyond the first
    // two lookahead windows. Split real routes to force ring reuse afterwards.
    constexpr uint32_t slots = 24;
    World world(2, 64, 1, 0, slots, 2);
    auto& rank = *world.ranks[1];
    std::vector<RowDesc> rows;
    for (const auto& block : rank.blocks) rows.insert(rows.end(), block.begin(), block.end());
    REQUIRE(rows.size() > slots);
    rank.blocks.clear();
    for (const auto& row : rows) rank.blocks.push_back({row});
    rank.shared.assign(rows.size(), false);
    auto& io = *rank.adapters[0];
    auto& engine = *rank.engines[0];
    io.queue_capacity = 80;
    io.fast_cq = fast_cq;
    world.hold_gdone = 1;
    for (uint32_t step = 0; step < 2 * slots; ++step) world.progress();
    REQUIRE(rank.published == slots && !io.issued);
    io.store(rank.run.regions.g_done, 9, 1);
    for (unsigned step = 0; step < 12; ++step) engine.step();
    REQUIRE(io.submitted == 1 && io.bypassed == 1 && io.issued == 1);
    REQUIRE(!io.private_load(9) && !io.load(rank.run.regions.block_free, 9));
    for (unsigned s = 0; s < slots; ++s) io.store(rank.run.regions.g_done, s, 1);
    for (unsigned step = 0; step < 8; ++step) engine.step();
    REQUIRE(io.data_polls && !engine.data_done && !io.notifications);
    if (fast_cq) {
        REQUIRE(io.retired == slots && io.peak_pending == c::kPollEveryBlocks);
        REQUIRE(io.data_polls == slots / c::kPollEveryBlocks);
    } else {
        const uint32_t expected_pending = std::min(slots, c::kPendingBlocks);
        REQUIRE(io.issued == expected_pending && io.peak_pending == expected_pending);
        REQUIRE(!io.retired);
        for (unsigned s = 0; s < slots; ++s)
            REQUIRE(!io.private_load(s) && !io.load(rank.run.regions.block_free, s));
    }
    world.hold_gdone = kNone;
    world.finish(); world.verify();
    REQUIRE(io.submitted == rows.size() && io.writes == rows.size() && !engine.pending_count);
}

static void test_stop_and_notify() {
    for (uint32_t n : {1u, 3u, 8u, 16u, 17u, 32u, 64u, 256u}) {
        Rank rank({n, 0, n, 0, 0, 1, 1, 1024, 512, 1, 0}, 2, false, false);
        const auto& r = rank.run;
        c::StopSignals<CpuStopOps> signals(r);
        auto inject = [&](const RegionEntry& region, uint32_t index) {
            auto* word = signal_ptr(r.workspace_base, region, index);
            *word = r.epoch + 1;
            REQUIRE(!signals.full());
            *word = r.epoch;
            REQUIRE(signals.full() && any_abort_active<CpuStopOps>(r));
            *word = 0;
        };
        inject(r.regions.local_stop, 0);
        for (uint32_t i = 0; i < kNumPools; ++i) inject(r.regions.abort_slots, i);
        for (uint32_t i = 0; i < n; ++i) inject(r.regions.peer_abort, i);
    }
    World world(8, 0, 1, 0, 1, 2);
    auto& rank = *world.ranks[0];
    auto& io = *rank.adapters[0];
    io.stall_peer = 2;
    world.progress();
    REQUIRE(io.notifications == 2 && io.ready_flushes == 1 && rank.engines[0]->next_peer == 2);
    REQUIRE(rank.engines[0]->all_data_done && !rank.engines[0]->notified);
    world.finish(); world.verify();
    REQUIRE(io.notifications == 8 && io.ready_flushes >= 2 && io.issued == io.retired);

    // Stage 13D: kNotifyBurst=16 posts all 7 remote EP64 Ready WQEs per Send
    // worker in a single doorbell + single step (instead of splitting 4+3).
    {
        World ep64(64, 0, 1, 0, 1, 16);
        ep64.peer_mte = true;
        for (auto& r : ep64.ranks)
            for (auto& a : r->adapters) { a->urma_first = true; a->queue_capacity = 32u; }
        ep64.finish();
        ep64.verify();
        for (uint32_t w = 0; w < c::groups(16).send; ++w) {
            const auto& a = *ep64.ranks[0]->adapters[w];
            REQUIRE(a.notifications == 8u && a.ready_flushes == 1u);
        }
    }

    // Stage 13D: collaborative Send worker (S1) that enters Reduce before its
    // Ready CQE retires must retire Ready and publish NotifyDone at the end of
    // Reduce in the same step (without waiting an extra step for S0 CEnd).
    {
        World w(2, 16, 1, 0, 2, 4);
        auto& r0 = *w.ranks[0];
        auto& e1 = *r0.engines[1];
        auto& io1 = *r0.adapters[1];
        // Drive S1 into ready_posted && !notified with all RankReady already visible.
        e1.d_ended = true;
        e1.total_blocks = 0u;
        e1.data_done = true;
        e1.all_data_done = true;
        e1.ready_posted = true;
        e1.next_peer = r0.run.shape.num_ranks;
        e1.notify_local_pass = true;
        e1.releases_done = true;
        io1.store(r0.run.regions.route_ready, 0u, r0.run.epoch);
        for (uint32_t k = 0; k < r0.run.shape.num_ranks; ++k)
            io1.store(r0.run.regions.c_return_ctrl, k, r0.run.epoch);
        // Simulate Ready CQE still pending before reduce() finishes, drained when service() runs.
        io1.issued = 1u;
        io1.retired = 1u;
        const uint32_t services_before = io1.services;
        e1.reduce();
        REQUIRE(e1.reduced && e1.notified);
        REQUIRE(io1.private_load(e1.p.reduce_done + e1.reduce_id) == r0.run.epoch);
        REQUIRE(io1.private_load(e1.p.notify_done + 1u) == r0.run.epoch);
        REQUIRE(io1.services == services_before);
        // If transport fault appears while draining Ready at end of Reduce,
        // NotifyDone must NOT be published and transport error must be recorded.
        World wf(2, 16, 1, 0, 2, 4);
        auto& rf = *wf.ranks[0];
        auto& ef = *rf.engines[1];
        auto& iof = *rf.adapters[1];
        ef.d_ended = true;
        ef.total_blocks = 0u;
        ef.data_done = true;
        ef.all_data_done = true;
        ef.ready_posted = true;
        ef.next_peer = rf.run.shape.num_ranks;
        ef.notify_local_pass = true;
        ef.releases_done = true;
        iof.store(rf.run.regions.route_ready, 0u, rf.run.epoch);
        for (uint32_t k = 0; k < rf.run.shape.num_ranks; ++k)
            iof.store(rf.run.regions.c_return_ctrl, k, rf.run.epoch);
        iof.issued = 1u;
        iof.retired = 0u;
        iof.fault = 0x55u;
        ef.reduce();
        REQUIRE(ef.reduced && ef.failed && !ef.notified);
        REQUIRE(iof.private_load(ef.p.notify_done + 1u) == 0u);
    }
}

static void test_cq_budget() {
    struct Queue {
        uint32_t available, retired = 0, attempts = 0, commits = 0;
        bool can_poll() const { return true; }
        bool poll_one() {
            ++attempts;
            if (retired == available) return false;
            ++retired;
            return true;
        }
        void commit_poll() { ++commits; }
    };
    Queue data{11}, control{2};
    REQUIRE(c::poll_completions(data) == 8);
    REQUIRE(c::poll_completions(control) == 3);
    REQUIRE(data.retired == 8 && data.attempts == 8 && data.commits == 1);
    REQUIRE(control.retired == 2 && control.attempts == 3 && control.commits == 1);
    c::poll_completions(data);
    REQUIRE(data.retired == 11 && data.attempts == 12 && data.commits == 2);
    c::poll_completions(data);
    REQUIRE(data.attempts == 13 && data.commits == 2); // No retry or commit on an unavailable CQE.
}

static void test_reduce_batches() {
    // A low-numbered missing peer must not hide later ready peers from the
    // observation bitmap. The last observed peer can have any rank.
    {
        World world(3, 1, 1, 0, 1, 2);
        auto& rank = *world.ranks[0];
        auto& io = *rank.adapters.back();
        const auto& ready = rank.run.regions.c_return_ctrl;
        io.store(ready, 1, rank.run.epoch);
        io.store(ready, 2, rank.run.epoch);
        REQUIRE(!rank.engines.back()->all_ready() && io.last_ready == 2);
        io.store(ready, 0, rank.run.epoch);
        REQUIRE(rank.engines.back()->all_ready() && io.last_ready == 0);
        REQUIRE(rank.engines.back()->all_ready() && io.last_ready == 0);
    }
    for (uint32_t workers : {1u, 2u}) {
        const uint32_t owned = workers == 1u ? 9u : c::kReduceTokensPerStep + 9u;
        const uint32_t tokens = owned;
        World world(1, tokens, 1, 0, 1, workers);
        world.hold_route = true;
        auto& rank = *world.ranks[0];
        auto& io = *rank.adapters.back();
        for (unsigned i = 0; i < 20; ++i) world.progress();
        REQUIRE(!io.outputs && io.load(rank.run.regions.c_return_ctrl) == rank.run.epoch);
        world.hold_route = false;
        const uint32_t step_tokens = workers == 1u ? c::kSingleAivTokensPerStep : c::kReduceTokensPerStep;
        for (unsigned expected = step_tokens; ; expected = std::min(owned, expected + step_tokens)) {
            world.progress();
            REQUIRE(io.outputs == expected);
            REQUIRE(rank.engines.back()->reduced == (expected == owned));
            if (expected == owned) break;
        }
        world.finish(); world.verify();
    }
    for (unsigned kind : {0u, 1u, 2u}) for (unsigned stop_after : {2u, 8u, 9u, 32u, 33u, 41u}) {
        World world(1, 41, 1, 0, 1, 2);
        auto& rank = *world.ranks[0];
        auto& io = *rank.adapters.back();
        io.stop_after_outputs = stop_after;
        io.stop_kind = kind;
        for (unsigned i = 0; i < 20; ++i) world.progress();
        const uint32_t cadence = kind ? c::kReduceTokensPerStep : c::kReduceLocalStopInterval;
        REQUIRE(io.stopped() && io.outputs == std::min(41u, (stop_after + cadence - 1u) / cadence * cadence));
        REQUIRE(!io.private_load(rank.engines.back()->p.reduce_done));
        REQUIRE(!io.load(rank.run.regions.c_end));
    }
}

static void test_mte_windows() {
    for (unsigned mode : {0u, 1u, 2u, 3u, 4u}) {
        const uint32_t slots = mode == 4u ? 12u : 13u;
        World world(1, 13, 1, 0, slots, 2);
        auto& rank = *world.ranks[0];
        auto& io = *rank.adapters[0];
        const auto rows = rank.blocks[0];
        rank.blocks.clear();
        for (const auto& row : rows) rank.blocks.push_back({row});
        rank.shared.assign(rows.size(), false);
        world.hold_gdone = 0;
        for (unsigned i = 0; i < 20; ++i) world.progress();
        REQUIRE(rank.published == slots && !io.writes);
        if (mode == 1) io.backpressure_at = 2;
        if (mode == 2) io.stop_after_writes = 2;
        if (mode == 3) {
            io.store(rank.run.regions.g_done, 0, 1);
            io.store(rank.run.regions.g_done, 1, 1);
            world.progress();
            REQUIRE(io.drain_counts[static_cast<unsigned>(c::DrainReason::wait)] == 1);
            REQUIRE(io.mte.idle() && io.private_load(0) == 1 && io.private_load(1) == 1);
        }
        world.hold_gdone = kNone;
        world.progress();
        REQUIRE(io.mte.idle());
        if (mode == 2) {
            REQUIRE(io.drain_counts[static_cast<unsigned>(c::DrainReason::abort)] == 1);
            REQUIRE(!io.private_load(0) && !io.load(rank.run.regions.block_free) && !io.notifications);
            continue;
        }
        if (mode == 1) REQUIRE(io.drain_counts[static_cast<unsigned>(c::DrainReason::pressure)] == 1);
        world.finish(); world.verify();
        REQUIRE(io.writes == 13);
        if (mode == 0) {
            // Stage 5A: when DEnd fixes total_blocks <= slots <= kPendingBlocks,
            // no mid-stream window MTE drain occurs (only lightweight poll_data()
            // every 2*kPollEveryBlocks to match WQE64 cadence); blocks 0..1 stay
            // single-probed until ramp-up, then blocks 2..12 batch together.
            REQUIRE(io.drain_counts[static_cast<unsigned>(c::DrainReason::window)] == 0u);
            REQUIRE(io.drain_counts[static_cast<unsigned>(c::DrainReason::tail)] == 1u);
            REQUIRE(io.data_polls == 13u / (2u * c::kPollEveryBlocks));
            REQUIRE(io.row_batches == 3u);
        }
        if (mode == 4) {
            // When total_blocks > slots (ring reuse), periodic window drains
            // remain active so slot Free retirement never stalls D/G.
            REQUIRE(io.drain_counts[static_cast<unsigned>(c::DrainReason::window)] == 13u / c::kPollEveryBlocks);
            REQUIRE(io.drain_counts[static_cast<unsigned>(c::DrainReason::tail)] == 1u);
        }
    }
}

static void test_token_prefetch() {
    for (unsigned mode : {0u, 1u, 2u, 3u}) {
        World world(2, 39, 6, 0, 2, 4, mode == 2, mode == 3, 5120);
        auto& rank = *world.ranks[0];
        auto& io = *rank.adapters[2];
        const uint32_t ded_owned = c::reduce_range(2u, 4u, 39u).count();
        const uint32_t collab_owned = c::reduce_range(1u, 4u, 39u).count();
        world.hold_ready = 1;
        for (unsigned i = 0; i < 120; ++i) world.progress();
        const bool pipeline = mode < 2 && c::ub_plan(rank.run.shape, false, false).q == 5120;
        REQUIRE(rank.engines[2]->planned == (pipeline ? ded_owned : 0u));
        REQUIRE(io.mask_reads == (pipeline ? ded_owned : 0u) && !io.plan_fences);
        REQUIRE(!io.prefetches && !io.outputs);
        if (mode == 1) io.stop_after_outputs = 1;
        world.hold_ready = kNone;
        if (mode == 1) {
            for (unsigned i = 0; i < 20; ++i) world.progress();
            REQUIRE(io.outputs == c::kReduceLocalStopInterval &&
                    io.prefetches == (pipeline ? c::kReduceLocalStopInterval + 1u : 0u));
            REQUIRE(io.prefetched[0] == kNone && io.prefetched[1] == kNone);
            REQUIRE(!io.load(rank.run.regions.c_end));
        } else {
            world.finish(); world.verify();
            REQUIRE(io.outputs == ded_owned && io.prefetches == (pipeline ? ded_owned : 0u));
            REQUIRE(io.max_prefetched == (pipeline ? 2u : 0u));
            const auto ded_r = c::reduce_range(2u, 4u, 39u);
            uint32_t ded_maps = 0u;
            for (uint32_t t = ded_r.begin; t < ded_r.end; t += ded_r.stride) ded_maps += 5u + (t & 1u);
            REQUIRE(io.mask_reads == ded_owned && io.map_reads == ded_maps);
            REQUIRE(io.plan_fences == (pipeline ? 1u : 0u));
            // S0 stays dedicated to Finish coordination; S1 collaboratively reduces its slice
            // (already pre-planned while waiting for held RankReady).
            REQUIRE(rank.adapters[0]->outputs == 0u && rank.adapters[1]->outputs == collab_owned);
            REQUIRE(rank.engines[1]->planned == (pipeline ? collab_owned : 0u));
        }
    }
    // P2: continuous prefetch across kReduceTokensPerStep boundary and clean
    // drain when a full Stop triggers right at the batch boundary.
    if (c::ub_plan(ShapeConfig{1, 0, 1, 0, 1, 1, 6, 5120, 512, 1, 0}, false, false).q == 5120) {
        for (bool stop_at_boundary : {false, true}) {
            const uint32_t owned = c::kReduceTokensPerStep + 5u;
            const uint32_t tokens = owned;
            World world(1, tokens, 6, 0, 1, 2, false, false, 5120);
            auto& rank = *world.ranks[0];
            auto& io = *rank.adapters[1];
            world.hold_route = true;
            for (unsigned i = 0; i < 200u && io.load(rank.run.regions.c_return_ctrl, 0) != rank.run.epoch; ++i)
                world.progress();
            world.hold_route = false;
            if (stop_at_boundary) { io.stop_kind = 1; io.stop_after_outputs = c::kReduceTokensPerStep; }
            world.progress();
            REQUIRE(io.outputs == c::kReduceTokensPerStep &&
                    io.prefetches == c::kReduceTokensPerStep + 1u);
            if (stop_at_boundary) {
                world.progress();
                REQUIRE(io.stopped() && io.prefetched[0] == kNone && io.prefetched[1] == kNone);
                REQUIRE(!io.load(rank.run.regions.c_end));
            } else {
                REQUIRE(io.prefetched[0] == c::kReduceTokensPerStep && io.prefetched[1] == kNone);
                world.finish(); world.verify();
                REQUIRE(io.outputs == owned && io.prefetches == owned && io.max_prefetched == 2u);
                REQUIRE(rank.adapters[0]->outputs == 0u);
            }
        }
    }
    // Stage 15A: shared=1 (5-pool default) enables 2-stage MTE2/V prefetch
    // after all_ready() while skipping pre-all_ready() TokenPlan prebuild so
    // concurrent W/G/S HBM/L2 bandwidth stays undisturbed.
    if (c::ub_plan(ShapeConfig{1, 0, 1, 1, 1, 1, 6, 5120, 512, 1, 0}, false, false).q == 5120) {
        World world(2, 39, 6, 1, 2, 4, false, false, 5120);
        auto& rank = *world.ranks[0];
        auto& ded_io = *rank.adapters[2];
        auto& col_io = *rank.adapters[1];
        const uint32_t ded_owned = c::reduce_range(2u, 4u, 39u).count();
        const uint32_t col_owned = c::reduce_range(1u, 4u, 39u).count();
        REQUIRE(rank.engines[2]->is_reduce_pipeline());
        REQUIRE(!rank.engines[2]->should_prebuild_plans());
        world.hold_ready = 1;
        for (unsigned i = 0; i < 120; ++i) world.progress();
        // Zero pre-all_ready() route/plan traffic on both dedicated and collab workers.
        REQUIRE(rank.engines[2]->planned == 0u && ded_io.mask_reads == 0u && ded_io.map_reads == 0u);
        REQUIRE(rank.engines[1]->planned == 0u && !rank.engines[1]->collab_preplanned);
        REQUIRE(!ded_io.prefetches && !ded_io.outputs);
        world.hold_ready = kNone;
        world.finish(); world.verify();
        REQUIRE(ded_io.outputs == ded_owned && ded_io.prefetches == ded_owned && ded_io.max_prefetched == 2u);
        REQUIRE(ded_io.plan_fences == 0u);
        REQUIRE(col_io.outputs == col_owned && col_io.prefetches == col_owned && col_io.max_prefetched == 2u);
        REQUIRE(rank.adapters[0]->outputs == 0u);
    }
}

static void test_route_planning() {
    if (c::ub_plan(ShapeConfig{1, 0, 2, 0, 1, 1, 6, 5120, 512, 1, 0}, false, false).q != 5120) return;
    // Hold the last notification. Release it immediately, halfway through
    // a batch, or after exhausting the bounded plan cache.
    for (uint32_t polls : {0u, 1u, c::kPlanCapacity / c::kPlansPerPoll + 2u}) {
        const uint32_t owned = polls > 1u ? c::kPlanCapacity + 5u : 13u;
        const uint32_t tokens = owned;
        World world(2, tokens, 6, 0, 4, 2, false, false, 5120);
        auto& rank = *world.ranks[0];
        auto& io = *rank.adapters.back();
        auto& engine = *rank.engines.back();
        world.hold_route = true;
        world.hold_ready = 1;
        const auto last_held = [&] {
            return io.load(rank.run.regions.c_return_ctrl, 0) == rank.run.epoch &&
                   world.packets.size() == 1u && world.packets.front().kind == 1u &&
                   world.packets.front().source_rank == 1u && world.packets.front().ready_at <= world.tick;
        };
        for (unsigned i = 0; i < 20000u && !last_held(); ++i) world.progress();
        REQUIRE(last_held() && !io.mask_reads && !io.map_reads && !io.prefetches);
        world.hold_route = false;
        const uint32_t cached = std::min(c::kPlanCapacity, polls * c::kPlansPerPoll);
        for (uint32_t i = 0; i < polls; ++i) {
            world.progress();
            REQUIRE(engine.planned == std::min(c::kPlanCapacity, (i + 1u) * c::kPlansPerPoll));
            REQUIRE(!io.prefetches && !io.outputs && !io.plan_fences);
        }
        world.hold_ready = kNone;
        world.progress();
        REQUIRE(io.outputs == std::min(owned, c::kReduceTokensPerStep) && engine.planned == cached);
        world.finish(); world.verify();
        REQUIRE(engine.plan_cursor == cached && io.plan_fences == (cached ? 1u : 0u));
        REQUIRE(io.mask_reads == owned && io.map_reads == owned * 5u + owned / 2u);
    }

    // Stage 2-fix: 15-AIV asymmetric collaborative Reduce (S0 excluded, 8
    // dedicated reducers take ~70% strided, 7 Send workers S1..S7 take ~30%
    // contiguous with batch UB metadata prefetch).
    {
        World world(1, 256, 6, 0, 4, 16, false, false, 5120);
        auto& rank = *world.ranks[0];
        world.hold_gdone = 0;
        for (unsigned i = 0; i < 12; ++i) world.progress();
        for (unsigned i = 8; i < 16; ++i) {
            const auto& io = *rank.adapters[i];
            const auto r = c::reduce_range(i, 16u, 256u);
            const uint32_t expected = r.count();
            uint32_t expected_maps = 0u;
            for (uint32_t t = r.begin; t < r.end; t += r.stride) expected_maps += 5u + (t & 1u);
            REQUIRE(io.mask_reads == expected && io.map_reads == expected_maps);
            REQUIRE(!io.prefetches && !io.outputs);
        }
        for (unsigned i = 0; i < 8; ++i) {
            const auto& io = *rank.adapters[i];
            REQUIRE(!io.mask_reads && !io.prefetches && !io.outputs);
        }
        world.hold_gdone = kNone;
        world.finish(); world.verify();
        REQUIRE(rank.adapters[0]->outputs == 0u && !rank.adapters[0]->meta_batches);
        for (unsigned i = 8; i < 16; ++i) {
            const auto& io = *rank.adapters[i];
            const uint32_t expected = c::reduce_range(i, 16u, 256u).count();
            REQUIRE(io.mask_reads == expected && io.outputs == expected && io.plan_fences == 1u);
        }
        for (unsigned i = 1; i < 8; ++i) {
            const auto& io = *rank.adapters[i];
            const uint32_t expected = c::reduce_range(i, 16u, 256u).count();
            REQUIRE(io.outputs == expected && io.mask_reads == expected);
            REQUIRE(io.meta_batches == 1u && io.plan_fences == 1u);
        }
    }

    // Invalid route in a collaborative Send worker's contiguous slice must be
    // rejected during prepare_contiguous_plans() before any prefetch/reduce.
    {
        World bad_collab(1, 39, 6, 0, 2, 4, false, false, 5120);
        auto& rank = *bad_collab.ranks[0];
        const auto r = c::reduce_range(1u, 4u, 39u);
        REQUIRE(r.count() > 2u);
        region_ptr<uint32_t>(rank.run.workspace_base, rank.run.regions.return_map)[6u * (r.begin + 1u)] = kNone;
        for (unsigned i = 0; i < 80; ++i) bad_collab.progress();
        REQUIRE(rank.engines[1]->failed && rank.adapters[1]->meta_batches == 1u);
        REQUIRE(rank.errors[1].code == static_cast<uint32_t>(ErrorCode::kInvalidParamOrRoute));
        REQUIRE(!rank.adapters[1]->prefetches && !rank.adapters[1]->outputs);
        REQUIRE(!rank.adapters[0]->load(rank.run.regions.c_end));
    }

    // Invalid mapping beyond the initial pair, or a peer abort between
    // polls. Neither may lead to a Return read or a successful ReduceDone.
    for (bool abort : {false, true}) {
        World world(1, 24, 6, 0, 1, 2, false, false, 5120);
        auto& rank = *world.ranks[0];
        auto& io = *rank.adapters.back();
        auto& engine = *rank.engines.back();
        world.hold_gdone = 0;
        if (!abort)
            region_ptr<uint32_t>(rank.run.workspace_base, rank.run.regions.return_map)[6 * 5] = kNone;
        world.progress();
        REQUIRE(io.mask_reads == c::kPlansPerPoll);
        if (abort) io.store(rank.run.regions.peer_abort, 0, rank.run.epoch);
        world.progress();
        REQUIRE(io.mask_reads == (abort ? c::kPlansPerPoll : 6u));
        if (!abort) REQUIRE(engine.failed && rank.errors[1].code == static_cast<uint32_t>(ErrorCode::kInvalidParamOrRoute));
        REQUIRE(!io.prefetches && !io.outputs && !io.private_load(engine.p.reduce_done));
    }
}

static void test_final_gates() {
    // Each completion gate is held separately after all others are complete.
    // Four logical blocks in three slots also exercises a final generation >1.
    for (uint32_t gate = 0; gate < 5u; ++gate) {
        World world(1, 0, 1, 0, 3, 6);
        auto& rank = *world.ranks[0];
        auto& e = *rank.engines[0]; auto& io = *rank.adapters[0];
        e.data_done = e.all_data_done = e.notified = e.releases_done = true;
        REQUIRE(e.reduced); // S0 does not reduce when workers > 1.
        io.store(rank.run.regions.nblocks, 0, 4u);
        for (uint32_t i = 0; i < e.g.send; ++i)
            io.private_store(e.p.notify_done + i, gate == 0u && i == 1u ? rank.run.epoch - 1u : rank.run.epoch);
        for (uint32_t i = 0; i < e.reduce_count; ++i)
            io.private_store(e.p.reduce_done + i, gate == 1u && i == 2u ? rank.run.epoch - 1u : rank.run.epoch);
        io.store(rank.run.regions.c_return_ctrl, 0, gate == 2u ? 0u : rank.run.epoch);
        for (uint32_t i = 0; i < 3u; ++i)
            io.store(rank.run.regions.block_free, i, gate == 3u && i == 2u ? 0u : e.expected(i, 4u));
        REQUIRE(e.step() == c::Progress::pending && !e.finish_started); // DEnd is still missing.
        io.store(rank.run.regions.d_end, 0, rank.run.epoch);
        if (gate == 4u) {
            // Even fully cached successful gates must not mask a late Abort.
            REQUIRE(e.advance_finish());
            io.store(rank.run.regions.peer_abort, 0, rank.run.epoch);
            REQUIRE(e.step() == c::Progress::stopped && !io.load(rank.run.regions.c_end));
            continue;
        }
        for (uint32_t n = 0; n < 12u; ++n)
            REQUIRE(e.step() == c::Progress::pending && !io.load(rank.run.regions.c_end));
        if (gate == 0u) io.private_store(e.p.notify_done + 1u, rank.run.epoch);
        if (gate == 1u) io.private_store(e.p.reduce_done + 2u, rank.run.epoch);
        if (gate == 2u) io.store(rank.run.regions.c_return_ctrl, 0, rank.run.epoch);
        if (gate == 3u) io.store(rank.run.regions.block_free, 2u, 1u);
        REQUIRE(e.step() == c::Progress::complete && io.load(rank.run.regions.c_end) == rank.run.epoch);
    }
    // Stage 2-fix: S0 scans all 48 already-released block_free slots in one
    // advance_finish() call rather than capping at kLookahead=4 per step.
    {
        World wide(1, 0, 1, 0, 48, 16);
        auto& rank = *wide.ranks[0];
        auto& e = *rank.engines[0]; auto& io = *rank.adapters[0];
        e.data_done = e.all_data_done = e.notified = e.releases_done = true;
        io.store(rank.run.regions.nblocks, 0, 48u);
        io.store(rank.run.regions.d_end, 0, rank.run.epoch);
        for (uint32_t i = 0; i < e.g.send; ++i) io.private_store(e.p.notify_done + i, rank.run.epoch);
        for (uint32_t i = 0; i < e.reduce_count; ++i) io.private_store(e.p.reduce_done + i, rank.run.epoch);
        io.store(rank.run.regions.c_return_ctrl, 0, rank.run.epoch);
        for (uint32_t s = 0; s < 48u; ++s) io.store(rank.run.regions.block_free, s, 1u);
        REQUIRE(e.step() == c::Progress::complete && e.final_free == 48u &&
                io.load(rank.run.regions.c_end) == rank.run.epoch);
    }
}

static void test_grouped_errors() {
    for (uint32_t workers : {1u, 3u, 6u, 16u}) for (bool tail : {false, true}) {
        World world(1, 0, 1, 0, 1, workers);
        auto& rank = *world.ranks[0]; auto& io = *rank.adapters[0];
        rank.engines[0]->scan_errors();
        REQUIRE(io.epoch_reads == workers && !io.error_reads && !io.stopped());
        const uint32_t first = tail ? workers - 1u : std::min(1u, workers - 1u);
        for (uint32_t i = 0; i < workers; ++i)
            rank.errors[i] = {i >= first ? rank.run.epoch : rank.run.epoch - 1u,
                static_cast<uint32_t>(ErrorCode::kTransportFailure),
                static_cast<uint32_t>(ObjectKind::kCommQueue), i, 7u, 9u, 0u, 4u};
        rank.engines[0]->scan_errors();
        const auto& published = error_slot_ptr(rank.run.workspace_base, rank.run.regions, PoolId::kC)->record;
        REQUIRE(io.stopped() && io.error_reads == 1u && published.epoch == rank.run.epoch);
        REQUIRE(published.object_id == first && published.expected == 7u && published.observed == 9u);
        REQUIRE(!io.load(rank.run.regions.c_end));
    }
}


static void test_quiescent_send() {
    for (uint32_t workers : {1u, 6u}) {
        World world(1, 5, 3, 1, 3, workers);
        world.hold_route = true;
        auto& rank = *world.ranks[0];
        const uint32_t senders = c::groups(workers).send;
        auto quiet = [&] {
            for (uint32_t i = 0; i < senders; ++i) {
                const auto& e = *rank.engines[i];
                if (!e.data_done || !e.notified || !e.releases_done) return false;
            }
            return true;
        };
        for (uint32_t i = 0; i < 100u && !quiet(); ++i) world.progress();
        REQUIRE(quiet() && !world.done());
        std::vector<uint64_t> slots, acknowledgements;
        std::vector<uint32_t> services;
        for (uint32_t i = 0; i < senders; ++i) {
            slots.push_back(rank.adapters[i]->slot_reads);
            acknowledgements.push_back(rank.adapters[i]->send_done_reads);
            services.push_back(rank.adapters[i]->services);
        }
        for (uint32_t i = 0; i < 32u; ++i) world.progress();
        for (uint32_t i = 0; i < senders; ++i) {
            const auto& io = *rank.adapters[i];
            REQUIRE(io.slot_reads == slots[i] && io.send_done_reads == acknowledgements[i]);
            REQUIRE(io.services > services[i]);
        }
        world.hold_route = false;
        world.finish(); world.verify(); // single-AIV Send must still advance Reduce
        if (workers == 1u) REQUIRE(!rank.adapters[0]->mte_ops.finishes);
    }

    // DataDone/NotifyDone alone cannot retire a worker's Free coordinator.
    World pending_free(1, 0, 1, 0, 1, 6);
    auto& rank = *pending_free.ranks[0];
    auto& engine = *rank.engines[0];
    auto& io = *rank.adapters[0];
    engine.data_done = engine.notified = true;
    io.store(rank.run.regions.nblocks, 0, 1u);
    io.store(rank.run.regions.g_done, 0, 1u);
    for (uint32_t i = 0; i < engine.g.send; ++i)
        io.private_store(engine.p.send_done(0, i, engine.g), 1u);
    REQUIRE(engine.step() == c::Progress::pending);
    REQUIRE(io.load(rank.run.regions.block_free) == 1u && engine.releases_done);
    const uint64_t reads = io.slot_reads;
    engine.step();
    REQUIRE(io.slot_reads == reads);
    io.store(rank.run.regions.local_stop, 0, rank.run.epoch);
    io.store(rank.run.regions.d_end, 0, rank.run.epoch);
    REQUIRE(engine.step() == c::Progress::stopped);
    REQUIRE(!io.load(rank.run.regions.c_end)); // quiescent Send still handles Abort
}

struct ChannelMemOps {
    static inline uint64_t loads = 0, descriptor_loads = 0, owner_loads = 0;
    static inline uintptr_t table_begin = 0, table_end = 0;
    static void reset(const RunConfig& run) {
        loads = descriptor_loads = owner_loads = 0;
        table_begin = static_cast<uintptr_t>(run.comm_channels_ptr);
        table_end = table_begin + uint64_t{run.num_comm_channels} * sizeof(CommChannelDesc);
    }
    static uint32_t load32(const uint32_t* ptr) {
        ++loads;
        const auto address = reinterpret_cast<uintptr_t>(ptr);
        if (address >= table_begin && address < table_end) {
            ++descriptor_loads;
            if ((address - table_begin) % sizeof(CommChannelDesc) == offsetof(CommChannelDesc, owner_pool))
                ++owner_loads;
        }
        return *ptr;
    }
    static void store32(uint32_t* ptr, uint32_t value) { *ptr = value; }
    static void barrier_ddr() {}
};

static void check_peer_channel_index(uint32_t ranks, uint32_t workers, uint32_t self) {
    const auto g = c::groups(workers);
    Rank rank({ranks, self, ranks, 0, 0, 1, 1, 1024, 512, 3, 0}, workers, false, false);
    auto& run = rank.run;
    const auto p = c::private_layout(run.shape.num_block_slots, workers, ranks);
    REQUIRE(p.peer_channel_stride == (ranks * sizeof(c::PeerChannelIndex) + 127u) / 128u * 128u);
    REQUIRE(p.peer_channel_stride % kRegionAlignBytes == 0);
    REQUIRE(p.peer_channels >= (p.output_y_zero_done + 1u) * kSignalStrideBytes);
    REQUIRE(p.bytes == p.peer_channels + g.send * p.peer_channel_stride);
    std::vector<CommChannelDesc> channels;
    for (uint32_t peer = 0; peer < ranks; ++peer) {
        if (peer == self) continue;
        for (uint32_t id = 0; id < g.send; ++id) {
            CommChannelDesc ch{};
            ch.owner_pool = static_cast<uint32_t>(PoolId::kC);
            ch.owner_worker_id = id; ch.peer_rank = peer;
            ch.direction = static_cast<uint32_t>(CommDirection::kCombineReturn);
            ch.physical_sq_id = ch.physical_cq_id = id;
            channels.push_back(ch);
        }
        CommChannelDesc control{};
        control.owner_pool = static_cast<uint32_t>(PoolId::kC);
        control.owner_worker_id = 0; control.peer_rank = peer;
        control.direction = static_cast<uint32_t>(CommDirection::kAbortControl);
        control.physical_sq_id = control.physical_cq_id = 100;
        channels.push_back(control);
        // Dispatch descriptors have otherwise matching keys and must be ignored.
        auto dispatch = control;
        dispatch.owner_pool = static_cast<uint32_t>(PoolId::kD);
        channels.push_back(dispatch);
    }
    std::reverse(channels.begin(), channels.end());
    run.comm_channels_ptr = reinterpret_cast<uintptr_t>(channels.data());
    run.num_comm_channels = static_cast<uint32_t>(channels.size());
    std::vector<std::unique_ptr<c::PeerChannels<ChannelMemOps>>> indices;
    for (uint32_t id = 0; id < g.send; ++id)
        indices.push_back(std::make_unique<c::PeerChannels<ChannelMemOps>>(run, id, p));

    auto initialize_and_verify = [&](bool prepared = false) {
        for (auto& index : indices) {
            ChannelMemOps::reset(run);
            index->initialize();
            REQUIRE(ChannelMemOps::owner_loads == (prepared ? 0u : run.num_comm_channels));
        }
        // Initializing other workers must not overwrite an earlier worker's index.
        for (uint32_t id = 0; id < g.send; ++id) for (uint32_t peer = 0; peer < ranks; ++peer) {
            const auto* data = indices[id]->get(peer, false);
            const auto* control = indices[id]->get(peer, true);
            if (peer == self) { REQUIRE(!data && !control); continue; }
            REQUIRE(data && data->owner_pool == static_cast<uint32_t>(PoolId::kC));
            REQUIRE(data->owner_worker_id == id && data->peer_rank == peer);
            REQUIRE(data->direction == static_cast<uint32_t>(CommDirection::kCombineReturn));
            REQUIRE(data->physical_sq_id == id && data->physical_cq_id == id);
            if (id == 0u) {
                REQUIRE(control && control->owner_pool == static_cast<uint32_t>(PoolId::kC));
                REQUIRE(control->owner_worker_id == 0u && control->peer_rank == peer);
                REQUIRE(control->direction == static_cast<uint32_t>(CommDirection::kAbortControl));
                REQUIRE(control->physical_sq_id == 100u && control->physical_cq_id == 100u);
            } else REQUIRE(!control);
        }
    };
    initialize_and_verify();
    c::prepare_host_channels(run, reinterpret_cast<void*>(run.workspace_base));
    initialize_and_verify(true);
    ++run.epoch;
    initialize_and_verify(); // An old Host stamp must fall back to a fresh scan.

    // Data and RankReady share the data lookup; S0 abort uses the paired field.
    // Repeated sends/retries perform one index read and no descriptor matching.
    ChannelMemOps::reset(run);
    constexpr uint32_t lookups = 1536;
    for (uint32_t i = 0; i < lookups; ++i) {
        const uint32_t peer = i % ranks == self ? 0u : i % ranks;
        REQUIRE(indices[i % g.send]->get(peer, false));
        REQUIRE(indices[0]->get(peer, true));
    }
    REQUIRE(ChannelMemOps::loads == 2u * lookups);
    REQUIRE(ChannelMemOps::descriptor_loads == 0u);

    c::PeerChannels<ChannelMemOps> reduce_only(run, g.send, p);
    ChannelMemOps::reset(run);
    reduce_only.initialize();
    REQUIRE(!reduce_only.entries && ChannelMemOps::loads == 0u);

    // The previous call has retired: rebuild for a reordered table in a new epoch.
    run.epoch = 9;
    c::initialize_host_workspace(run, reinterpret_cast<void*>(run.workspace_base));
    std::reverse(channels.begin(), channels.end());
    initialize_and_verify();
}

static void test_peer_channel_index() {
    check_peer_channel_index(3, 6, 1);
    check_peer_channel_index(64, 16, 7);
    check_peer_channel_index(kMaxRanks, 16, kMaxRanks - 1u);
    Rank local({1, 0, 1, 0, 0, 1, 1, 1024, 512, 1, 0}, 1, false, false);
    const auto local_layout = c::private_layout(1, 1, 1);
    c::PeerChannels<ChannelMemOps> single(local.run, 0, local_layout);
    single.initialize();
    REQUIRE(!single.get(0, false) && !single.get(0, true));
}

static void test_udma_guards() {
    // Exercise the same dereference guards as Queue without the CANN headers.
    struct Info { uint32_t qpNum; uint64_t sqPtr, scqPtr, memPtr; };
    constexpr uint32_t limit = 128;
    Info info{limit, 1, 2, 3};
    REQUIRE(c::valid_udma_info(&info, limit - 1, limit));
    REQUIRE(!c::valid_udma_info<Info>(nullptr, 0, limit));
    REQUIRE(!c::valid_udma_info(&info, limit, limit));
    for (auto count : {0u, limit + 1u, UINT32_MAX}) {
        auto bad = info;
        bad.qpNum = count;
        REQUIRE(!c::valid_udma_info(&bad, 0, limit));
    }
    for (auto base : {&Info::sqPtr, &Info::scqPtr, &Info::memPtr}) {
        auto bad = info;
        bad.*base = 0;
        REQUIRE(!c::valid_udma_info(&bad, 0, limit));
    }

    struct SQ { uint32_t depth; } sq{16384};
    struct CQ {} cq;
    const SQ* no_sq = nullptr;
    const CQ* no_cq = nullptr;
    REQUIRE(c::valid_queue_pair(&sq, &cq, sq.depth));
    REQUIRE(!c::valid_queue_pair(no_sq, &cq, sq.depth));
    REQUIRE(!c::valid_queue_pair(&sq, no_cq, sq.depth));
    REQUIRE(!c::valid_queue_pair(&sq, &cq, sq.depth / 2u));
    struct Remote { uint64_t eidAddr; } remote{0};
    REQUIRE(!c::valid_remote_memory<Remote>(nullptr));
    REQUIRE(!c::valid_remote_memory(&remote));
    remote.eidAddr = 128;
    REQUIRE(c::valid_remote_memory(&remote));
}

static void test_launch_validation() {
    World world(3, 1, 3, 0, 1, 6);
    auto run = world.ranks[0]->run;
    run.w4_l1 = run.w4_l2 = run.wsf_l1 = run.wsf_l2 = 128u;
    std::vector<CommChannelDesc> channels;
    const auto g = c::groups(6);
    for (uint32_t worker = 0; worker < g.send; ++worker)
        for (uint32_t peer = 1; peer < 3; ++peer) {
            CommChannelDesc ch{};
            ch.owner_pool = static_cast<uint32_t>(PoolId::kC);
            ch.backend = static_cast<uint32_t>(CommBackend::kTileXrUrma);
            ch.direction = static_cast<uint32_t>(CommDirection::kCombineReturn);
            ch.owner_worker_id = worker; ch.peer_rank = peer; ch.explicit_payload_base = 1;
            ch.device_id = ch.domain_id = 0;
            ch.physical_sq_id = ch.physical_cq_id = worker;
            ch.queue_depth = 16384; ch.channel_handle = 128;
            ch.local_reg_base = run.workspace_base; ch.local_reg_bytes = ch.local_src_bytes = run.workspace_bytes;
            const auto& remote = world.ranks[peer]->run;
            ch.remote_reg_base = remote.workspace_base; ch.remote_reg_bytes = remote.workspace_bytes;
            ch.remote_active_offset = remote.regions.return_buf.offset;
            ch.remote_active_bytes = remote.regions.return_buf.bytes;
            ch.remote_ctrl_offset = remote.regions.c_return_ctrl.offset;
            ch.remote_ctrl_bytes = remote.regions.c_return_ctrl.bytes;
            channels.push_back(ch);
        }
    for (uint32_t peer = 1; peer < 3; ++peer) {
        auto ch = channels[peer - 1u];
        ch.direction = static_cast<uint32_t>(CommDirection::kAbortControl);
        ch.physical_sq_id = ch.physical_cq_id = 100;
        ch.remote_ctrl_offset = world.ranks[peer]->run.regions.peer_abort.offset;
        ch.remote_ctrl_bytes = world.ranks[peer]->run.regions.peer_abort.bytes;
        channels.push_back(ch);
    }
    run.comm_channels_ptr = reinterpret_cast<uintptr_t>(channels.data());
    run.num_comm_channels = static_cast<uint32_t>(channels.size());
    c::validate(run);
    auto rejected = [&]() {
        try { c::validate(run); } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    const auto original = channels[0];
    --channels[0].remote_active_bytes; REQUIRE(rejected()); channels[0] = original;
    channels[0].local_src_bytes = run.regions.z.offset; REQUIRE(rejected()); channels[0] = original;
    channels[0].owner_worker_id = 1; REQUIRE(rejected()); channels[0] = original;
    channels[0].physical_cq_id = 100; REQUIRE(rejected()); channels[0] = original;
    channels[0].peer_rank = 0; REQUIRE(rejected()); channels[0] = original;
    const auto private_bytes = run.regions.c_private_progress.bytes;
    run.regions.c_private_progress.bytes = 128; REQUIRE(rejected());
    run.regions.c_private_progress.bytes = private_bytes;
    const auto ready_bytes = run.regions.plan_ready.bytes;
    run.regions.plan_ready.bytes = 0; REQUIRE(rejected()); run.regions.plan_ready.bytes = ready_bytes;
    c::validate(run);

    const auto valid_channels = channels;
    const size_t abort_index = g.send * (run.shape.num_ranks - 1u);
    const size_t next_worker = run.shape.num_ranks - 1u;
    auto check_channels = [&](const char* name, auto change, bool must_reject = true) {
        change();
        const bool actual = rejected();
        std::copy(valid_channels.begin(), valid_channels.end(), channels.begin());
        if (actual != must_reject) throw std::runtime_error(std::string("channel validation: ") + name);
    };
    for (size_t peer : {0u, 1u}) {
        check_channels("data QP aliases disagree on SQ depth", [&] {
            channels[peer].queue_depth /= 2u;
        });
        check_channels("abort QP aliases disagree on SQ depth", [&] {
            channels[abort_index + peer].queue_depth /= 2u;
        });
    }
    check_channels("MTE peer does not share SQ depth", [&] {
        channels[1].backend = static_cast<uint32_t>(CommBackend::kMte);
        channels[1].queue_depth = 0;
    }, false);
    check_channels("Ready overlaps Return", [&] {
        channels[0].remote_ctrl_offset = channels[0].remote_active_offset;
    });
    check_channels("Ready partially overlaps Return tail", [&] {
        channels[0].remote_ctrl_offset = channels[0].remote_active_offset +
            channels[0].remote_active_bytes - kSignalStrideBytes;
    });
    check_channels("Ready overlaps PeerAbort", [&] {
        channels[0].remote_ctrl_offset = channels[abort_index].remote_ctrl_offset;
    });
    check_channels("PeerAbort overlaps Return", [&] {
        channels[abort_index].remote_ctrl_offset = channels[0].remote_active_offset;
    });
    check_channels("rebased PeerAbort overlaps Ready", [&] {
        auto& abort = channels[abort_index];
        const uint64_t shift = abort.remote_ctrl_offset;
        abort.remote_reg_base += shift;
        abort.remote_reg_bytes -= shift;
        abort.remote_active_bytes = 0;
        abort.remote_active_offset = 0;
        abort.remote_ctrl_offset = channels[0].remote_ctrl_offset - shift;
    });
    check_channels("unaligned Ready", [&] { channels[0].remote_ctrl_offset += 4u; });
    check_channels("unaligned PeerAbort", [&] { channels[abort_index].remote_ctrl_offset += 4u; });
    check_channels("aligned offset but unaligned target", [&] {
        channels[0].remote_reg_base += 4u;
    });
    check_channels("Ready array truncated after sender slot", [&] {
        channels[0].remote_ctrl_bytes = 4u;
    });
    check_channels("PeerAbort array truncated after sender slot", [&] {
        channels[abort_index].remote_ctrl_bytes = kSignalStrideBytes;
    });
    check_channels("Send workers disagree on Return", [&] {
        channels[next_worker].remote_active_offset -= kSignalStrideBytes;
    });
    check_channels("Send workers disagree on Ready", [&] {
        channels[next_worker].remote_ctrl_offset += kSignalStrideBytes;
    });
    check_channels("Send workers disagree on Return capacity", [&] {
        channels[next_worker].remote_active_bytes += kSignalStrideBytes;
        channels[next_worker].remote_ctrl_offset += kSignalStrideBytes;
    });
    check_channels("Send workers disagree on Ready capacity", [&] {
        channels[next_worker].remote_ctrl_bytes += kSignalStrideBytes;
    });
    check_channels("remote registration address overflow", [&] {
        channels[0].remote_reg_base = UINT64_MAX - kSignalStrideBytes;
    });
    check_channels("different registration bases with identical targets", [&] {
        auto& ch = channels[next_worker];
        ch.remote_reg_base += kSignalStrideBytes;
        ch.remote_reg_bytes -= kSignalStrideBytes;
        ch.remote_active_offset -= kSignalStrideBytes;
        ch.remote_ctrl_offset -= kSignalStrideBytes;
    }, false);
    check_channels("Return and PeerAbort registered as separate slices", [&] {
        for (auto& ch : channels) {
            const bool abort = ch.direction == static_cast<uint32_t>(CommDirection::kAbortControl);
            const uint64_t shift = abort ? ch.remote_ctrl_offset : ch.remote_active_offset;
            ch.remote_reg_base += shift;
            ch.remote_reg_bytes -= shift;
            ch.remote_ctrl_offset -= shift;
            if (abort) ch.remote_active_bytes = 0;
            ch.remote_active_offset = 0;
        }
    }, false);
    check_channels("equal numeric addresses on different peers", [&] {
        const uint64_t base = channels[0].remote_reg_base;
        for (auto& ch : channels) ch.remote_reg_base = base;
    }, false);
    check_channels("valid MTE control slots", [&] {
        for (auto& ch : channels) ch.backend = static_cast<uint32_t>(CommBackend::kMte);
    }, false);
    check_channels("MTE Ready only covers scalar notification", [&] {
        channels[0].backend = static_cast<uint32_t>(CommBackend::kMte);
        channels[0].remote_ctrl_bytes = sizeof(uint32_t);
    });
}

static void test_epoch_reuse_and_empty_routes() {
    World world(3, 3, 3, 2, 1, 6);
    for (uint32_t epoch : {7u, 9u, 7u}) {
        for (auto& rank : world.ranks) {
            rank->run.last_used_epoch = rank->run.epoch;
            rank->run.epoch = epoch;
            rank->published = 0;
            rank->engines.clear(); rank->adapters.clear();
            std::fill(rank->errors.begin(), rank->errors.end(), ErrorRecord{});
            std::fill(rank->ready_at.begin(), rank->ready_at.end(), 0u);
            zero_local_signals_host(reinterpret_cast<void*>(rank->run.workspace_base), rank->run.regions);
            // Live controls are cleared only here, after the prior round drained.
            c::initialize_host_workspace(rank->run, reinterpret_cast<void*>(rank->run.workspace_base));
            for (uint32_t i = 0; i < world.workers; ++i) {
                rank->adapters.push_back(std::make_unique<IO>(world, *rank, i));
                rank->engines.push_back(std::make_unique<c::Engine<IO>>(*rank->adapters.back(), i, world.workers));
            }
        }
        world.finish(); world.verify();
    }
    for (uint32_t shared : {0u, 2u}) {
        World empty(1, 3, 3, shared, 1, 1);
        auto& rank = *empty.ranks[0];
        for (size_t i = rank.blocks.size(); i > 0; --i) if (!rank.shared[i - 1u]) {
            rank.blocks.erase(rank.blocks.begin() + (i - 1u));
            rank.shared.erase(rank.shared.begin() + (i - 1u));
        }
        for (uint32_t t = 0; t < rank.run.shape.num_tokens; ++t)
            region_ptr<uint32_t>(rank.run.workspace_base, rank.run.regions.expect_mask)[t] = 0;
        empty.finish(); empty.verify();
    }
    World order(1, 1, 3, 0, 1, 1, true);
    auto& rank = *order.ranks[0];
    rank.blocks.clear(); rank.shared.clear();
    region_ptr<uint32_t>(rank.run.workspace_base, rank.run.regions.expect_mask)[0] = 7;
    const float values[] = {16777216.f, 1.f, -16777216.f};
    const auto order_ret_base = rank.run.workspace_base + rank.run.regions.return_buf.offset +
        return_bank_offset(rank.run.shape, rank.run.epoch);
    for (uint32_t p = 0; p < 3; ++p) {
        region_ptr<uint32_t>(rank.run.workspace_base, rank.run.regions.return_map)[p] = 2u - p;
        auto* data = reinterpret_cast<uint16_t*>(order_ret_base) + (2u - p) * return_row_stride_elems(1024u);
        std::fill(data, data + 1024, narrow(values[p]));
    }
    order.finish();
    REQUIRE(reinterpret_cast<float*>(rank.y.data())[0] == 0.f);
    World rounding(1, 1, 2, 0, 1, 1, false, true);
    auto& round_rank = *rounding.ranks[0];
    round_rank.blocks.clear(); round_rank.shared.clear();
    region_ptr<uint32_t>(round_rank.run.workspace_base, round_rank.run.regions.expect_mask)[0] = 3;
    const auto round_ret_base = round_rank.run.workspace_base + round_rank.run.regions.return_buf.offset +
        return_bank_offset(round_rank.run.shape, round_rank.run.epoch);
    for (uint32_t p = 0; p < 2; ++p) {
        region_ptr<uint32_t>(round_rank.run.workspace_base, round_rank.run.regions.return_map)[p] = p;
        auto* data = reinterpret_cast<uint16_t*>(round_ret_base) + p * return_row_stride_elems(1024u);
        for (uint32_t h = 0; h < 1024; ++h) data[h] = narrow(p == 0u ? 1.f : (h < 512u ? .009765625f : 0.f));
    }
    rounding.finish();
    REQUIRE(reinterpret_cast<uint16_t*>(round_rank.y.data())[0] == narrow(1.f));
}

static void test_replay() {
    for (uint32_t workers : {1u, 3u, 6u, 16u})
        for (uint32_t slots : {1u, 3u}) {
            World world(3, 5, 3, 2, slots, workers); world.route_late = true;
            world.finish(); world.verify();
        }
    for (bool fp32 : {false, true}) for (bool rms : {false, true}) {
        World world(1, 3, 32, 1, 1, 3, fp32, rms, 5120); world.finish(); world.verify();
    }
    World tails(3, 65, 3, 0, 1, 16); tails.finish(); tails.verify();
    World default_map(3, 3, 6, 1, 1, 6);
    for (auto& r : default_map.ranks) {
        for (auto& block : r->blocks) for (auto& row : block) {
            if (row.topk_pos == kNone) continue;
            auto& src = default_map.ranks[row.src_rank]->run;
            row.return_id = row.topk_pos * src.shape.num_max_tokens_per_rank + row.token;
            region_ptr<uint32_t>(src.workspace_base, src.regions.return_map)[
                uint64_t{row.token} * src.shape.num_topk + row.topk_pos] = row.return_id;
        }
    }
    default_map.finish(); default_map.verify();
    World empty(3, 0, 1, 0, 1, 1); empty.finish(); empty.verify();
    World ep64(64, 1, 1, 0, 1, 16); ep64.finish(); ep64.verify();
}

static void test_completion_at_timeout_boundary() {
    for (uint32_t workers : {1u, 3u, 16u}) {
        World world(1, 0, 1, 0, 1, workers);
        auto& rank = *world.ranks[0];
        auto& io = *rank.adapters[0];
        auto& coordinator = *rank.engines[0];
        io.store(rank.run.regions.route_ready, 0, rank.run.epoch);
        io.store(rank.run.regions.d_end, 0, rank.run.epoch);
        bool finished = false;
        for (uint32_t iteration = 0; iteration < 20u && !finished; ++iteration) {
            for (uint32_t i = workers; i > 1u; --i) {
                auto& observer = *rank.engines[i - 1u];
                REQUIRE(observer.step() == c::Progress::pending);
                // A retired worker may reach the deadline just before S0.
                if (observer.reduced || (observer.notified && observer.releases_done)) {
                    REQUIRE(observer.on_wait_timeout() == c::Progress::pending);
                    REQUIRE(!rank.errors[i - 1u].epoch);
                }
            }
            const auto result = coordinator.step();
            if (io.load(rank.run.regions.c_end) != rank.run.epoch) continue;
            // Emulate run() crossing its timeout boundary after this step.
            // A completed step must bypass that pending-only failure path.
            if (result == c::Progress::pending) coordinator.on_wait_timeout();
            coordinator.step();
            REQUIRE(!io.load(rank.run.regions.abort_slots, 4));
            REQUIRE(!io.load(rank.run.regions.peer_abort, 0));
            REQUIRE(!rank.errors[0].epoch);
            REQUIRE(result == c::Progress::complete);
            for (uint32_t i = 1; i < workers; ++i) {
                // S0 has just published CEnd between pending and the timeout check.
                REQUIRE(rank.engines[i]->on_wait_timeout() == c::Progress::complete);
                REQUIRE(!rank.errors[i].epoch);
                REQUIRE(rank.engines[i]->step() == c::Progress::complete);
            }
            finished = true;
        }
        REQUIRE(finished);
    }

    // A timeout before completion must still take the failure path.
    World waiting(1, 1, 1, 0, 1, 1);
    waiting.hold_gdone = 0;
    waiting.progress();
    auto& rank = *waiting.ranks[0];
    REQUIRE(rank.engines[0]->on_wait_timeout() == c::Progress::pending);
    REQUIRE(rank.engines[0]->step() == c::Progress::stopped);
    REQUIRE(!rank.adapters[0]->load(rank.run.regions.c_end));
    REQUIRE(rank.adapters[0]->load(rank.run.regions.abort_slots, 4) == rank.run.epoch);
    REQUIRE(rank.adapters[0]->load(rank.run.regions.peer_abort, 0) == rank.run.epoch);

    // Non-coordinators still own their deadlines until their work is complete.
    World active(1, 1, 1, 0, 2, 6);
    auto& busy = *active.ranks[0];
    // Send 1 has notified its peers but still owns the final Free of slot 1.
    busy.engines[1]->data_done = busy.engines[1]->notified = true;
    for (uint32_t i : {1u, 5u}) {
        REQUIRE(busy.engines[i]->on_wait_timeout() == c::Progress::pending);
        REQUIRE(busy.errors[i].code == static_cast<uint32_t>(ErrorCode::kWaitTimeout));
    }
    busy.engines[0]->step();
    REQUIRE(busy.adapters[0]->load(busy.run.regions.abort_slots, 4) == busy.run.epoch);
    REQUIRE(!busy.adapters[0]->load(busy.run.regions.c_end));
}

static void test_waits_and_failures() {
    World hold(3, 1, 1, 0, 1, 6); hold.hold_ready = 1;
    for (uint32_t i = 0; i < 80; ++i) hold.progress();
    REQUIRE(!hold.done());
    for (const auto& r : hold.ranks) for (const auto& io : r->adapters) REQUIRE(!io->outputs);
    hold.hold_ready = kNone; hold.finish(); hold.verify();

    World gdone(1, 1, 1, 0, 1, 16); gdone.hold_gdone = 0;
    for (uint32_t i = 0; i < 10; ++i) gdone.progress();
    for (const auto& io : gdone.ranks[0]->adapters) REQUIRE(!io->writes);
    REQUIRE(!*signal_ptr(gdone.ranks[0]->run.workspace_base, gdone.ranks[0]->run.regions.block_free));
    gdone.hold_gdone = kNone; gdone.finish(); gdone.verify();

    World bad(1, 1, 1, 0, 1, 3); bad.progress();
    auto& r = bad.ranks[0]->run;
    row_desc_ptr(r.workspace_base, r.regions, 0)->return_id = kNone;
    for (uint32_t i = 0; i < 30; ++i) bad.progress();
    REQUIRE(*signal_ptr(r.workspace_base, r.regions.abort_slots, 4) == r.epoch);
    REQUIRE(!*signal_ptr(r.workspace_base, r.regions.block_free));
    REQUIRE(!*signal_ptr(r.workspace_base, r.regions.c_end));
    REQUIRE(error_slot_ptr(r.workspace_base, r.regions, PoolId::kC)->record.code ==
        static_cast<uint32_t>(ErrorCode::kInvalidParamOrRoute));

    World failure(3, 2, 1, 0, 1, 6); failure.fail_network = true;
    for (uint32_t i = 0; i < 100; ++i) failure.progress();
    for (const auto& rank : failure.ranks) {
        REQUIRE(!*signal_ptr(rank->run.workspace_base, rank->run.regions.c_end));
        REQUIRE(rank->adapters[0]->stopped());
    }

    World handoff(3, 1, 1, 0, 1, 6); handoff.hold_dend = true;
    for (uint32_t i = 0; i < 30; ++i) handoff.progress();
    auto& origin = *handoff.ranks[0];
    origin.engines[1]->fail(ErrorCode::kTransportFailure, ObjectKind::kCommQueue, 1, 0, 1);
    REQUIRE(origin.engines[0]->step() == c::Progress::pending);
    REQUIRE(origin.adapters[0]->stopped());
    handoff.hold_dend = false;
    for (uint32_t i = 0; i < 50; ++i) handoff.progress();
    for (const auto& rank : handoff.ranks) {
        REQUIRE(rank->adapters[0]->stopped());
        REQUIRE(!*signal_ptr(rank->run.workspace_base, rank->run.regions.c_end));
    }
}

static void test_simt_batch_send() {
    // 1. Full 8-rank multi-block mixed URMA/MTE + shared-expert replay with SIMT batch path enabled:
    //    verify parallel batch probe and deferred MTE drain.
    {
        World world(8, 128, 3, 1, 32, 6);
        world.peer_mte = true;
        for (auto& rank : world.ranks)
            for (auto& io : rank->adapters) {
                io->enable_simt_batch = true;
                io->queue_capacity = 512;
            }
        world.finish();
        world.verify();
        uint32_t total_simt = 0, total_defer = 0, total_probes = 0, total_descs = 0;
        for (auto& rank : world.ranks)
            for (uint32_t i = 0; i < c::groups(6).send; ++i) {
                auto& io = *rank->adapters[i];
                total_simt += io.simt_batches;
                total_defer += io.deferred_mte_flushes;
                total_probes += io.fast_probe_calls;
                total_descs += io.fast_desc_calls;
            }
        REQUIRE(total_simt > 0u && total_defer > 0u && total_probes > 0u && total_descs > 0u);
    }
    // 2. Ring-reuse window drain (slots < nblocks) with parallel batch probe wraparound.
    {
        World world(4, 160, 3, 0, 2, 4);
        world.peer_mte = true;
        for (auto& rank : world.ranks) {
            REQUIRE(rank->blocks.size() > 2u);
            for (auto& io : rank->adapters) {
                io->enable_simt_batch = true;
                io->queue_capacity = 256;
            }
        }
        world.finish();
        world.verify();
        uint32_t total_probes = 0;
        for (auto& rank : world.ranks)
            for (uint32_t i = 0; i < c::groups(4).send; ++i)
                total_probes += rank->adapters[i]->fast_probe_calls;
        REQUIRE(total_probes > 0u);
    }
    // 3. Backpressure fallback to scalar under small queue capacity.
    {
        World world(4, 160, 3, 0, 4, 4);
        world.peer_mte = true;
        for (auto& rank : world.ranks)
            for (auto& io : rank->adapters) {
                io->enable_simt_batch = true;
                io->queue_capacity = 8; // Force backpressure fallback on multi-block batches.
            }
        world.finish();
        world.verify();
        uint32_t fallbacks = 0;
        for (auto& rank : world.ranks)
            for (uint32_t i = 0; i < c::groups(4).send; ++i)
                fallbacks += rank->adapters[i]->simt_fallbacks;
        REQUIRE(fallbacks > 0u);
    }
    // 4. Invalid route inside a multi-block batch must cleanly fall back to scalar
    //    and publish exact kInvalidParamOrRoute without corrupting completion state.
    {
        World world(8, 160, 3, 0, 32, 4);
        auto& r = *world.ranks[0];
        for (auto& io : r.adapters) { io->enable_simt_batch = true; io->queue_capacity = 256; }
        REQUIRE(r.blocks.size() >= 4u && !r.blocks[2].empty());
        r.blocks[2][0].return_id = 999999u;
        for (uint32_t step = 0; step < 80; ++step) world.progress();
        REQUIRE(r.adapters[0]->stopped());
        REQUIRE(error_slot_ptr(r.run.workspace_base, r.run.regions, PoolId::kC)->record.code ==
                static_cast<uint32_t>(ErrorCode::kInvalidParamOrRoute));
    }
    // 5. Stage 12 OOO SIMT batching + pre-DEnd non-wrapping deferred MTE:
    //    hold block 0 while releasing out-of-order blocks across a B=68 > nblocks
    //    5-pool-like ring, verify OOO blocks ride the SIMT VF batch path without
    //    falling back to scalar kLookahead=4 and without spurious window drains.
    {
        constexpr uint32_t slots = 68u;
        World world(4, 256, 6, 0, slots, 4);
        world.peer_mte = true;
        world.hold_gdone = 0u;
        world.hold_dend = true;
        auto& r0 = *world.ranks[0];
        REQUIRE(r0.blocks.size() >= 6u && r0.blocks.size() < slots);
        for (auto& rank : world.ranks)
            for (auto& io : rank->adapters) {
                io->enable_simt_batch = true;
                io->queue_capacity = 512;
            }
        // Let D publish all blocks of rank 0 while G holds g_done and DEnd is held.
        for (uint32_t step = 0; step < 30u; ++step) world.progress();
        REQUIRE(r0.published == r0.blocks.size());
        // Release out-of-order blocks (skipping block 0 and block 1) BEFORE DEnd.
        for (uint32_t b = 2u; b < r0.blocks.size(); ++b) {
            *signal_ptr(r0.run.workspace_base, r0.run.regions.g_done, b) = 1u;
        }
        for (uint32_t step = 0; step < 4u; ++step) world.progress();
        for (uint32_t i = 0; i < c::groups(4).send; ++i) {
            auto& io = *r0.adapters[i];
            REQUIRE(io.ooo_probe_calls > 0u && io.ooo_desc_calls > 0u);
            REQUIRE(io.simt_batches > 0u && io.bypassed >= r0.blocks.size() - 2u);
            REQUIRE(io.drain_counts[static_cast<unsigned>(c::DrainReason::window)] == 0u);
        }
        // Now release blocks 0 and 1 and DEnd; verify clean completion and bit-exact output.
        world.hold_gdone = kNone;
        world.hold_dend = false;
        world.finish();
        world.verify();
    }
    // 6. Stage 12 OOO SIMT batching with slot wraparound (B < nblocks) and
    //    corrupt generation detection falling back cleanly to exact kGenerationError.
    {
        World world(4, 256, 6, 0, 4, 4);
        world.peer_mte = true;
        for (auto& rank : world.ranks) {
            REQUIRE(rank->blocks.size() > 4u);
            for (auto& io : rank->adapters) {
                io->enable_simt_batch = true;
                io->queue_capacity = 256;
            }
        }
        // Hold g_done on rank 0 briefly and release slot 2 before slot 0.
        world.hold_gdone = 0u;
        for (uint32_t step = 0; step < 10u; ++step) world.progress();
        *signal_ptr(world.ranks[0]->run.workspace_base, world.ranks[0]->run.regions.g_done, 2u) = 1u;
        for (uint32_t step = 0; step < 3u; ++step) world.progress();
        REQUIRE(world.ranks[0]->adapters[0]->ooo_desc_calls > 0u);
        world.hold_gdone = kNone;
        world.finish();
        world.verify();
    }
}

static void test_stage14_32aiv_and_aggregation() {
    // 1. 32-AIV (8 Send + 24 Reduce) full replay with R0 AllRankReady and S0 PeerAbort
    //    single-point aggregation: only R0 (id==8) reads c_return_ctrl and only S0
    //    (id==0) runs full stopped(), while all 31 other AIVs read 1 private slot.
    {
        World world(4, 256, 6, 0, 16, 32);
        world.peer_mte = true;
        for (auto& r : world.ranks)
            for (auto& a : r->adapters) {
                a->enable_simt_batch = true;
                a->urma_first = true;
                a->queue_capacity = 256u;
                a->aggregate_ready = true;
                a->aggregate_stop = true;
            }
        world.finish();
        world.verify();
        for (const auto& r : world.ranks) {
            const auto p = c::private_layout(r->run.shape.num_block_slots, 32u, 4u);
            REQUIRE(r->adapters[0]->private_load(p.all_rank_ready) == r->run.epoch);
            REQUIRE(r->adapters[0]->private_load(p.pool_stop) == 0u);
            for (uint32_t w = 0u; w < 32u; ++w) {
                const auto& a = *r->adapters[w];
                if (w == 8u) REQUIRE(a.ready_ctrl_reads > 0u);
                else REQUIRE(a.ready_ctrl_reads == 0u);
                if (w == 0u) REQUIRE(a.full_stop_calls > 0u);
                else REQUIRE(a.full_stop_calls == 0u);
            }
        }
    }
    // 2. S0 single-point PeerAbort broadcast on 32-AIV: injecting PeerAbort stops
    //    all 32 AIVs cleanly via p.pool_stop without any non-S0 worker polling
    //    PeerAbort directly, and no CEnd is published.
    {
        World world(4, 128, 6, 0, 16, 32);
        world.hold_gdone = 0u;
        for (auto& r : world.ranks)
            for (auto& a : r->adapters) {
                a->aggregate_ready = true;
                a->aggregate_stop = true;
            }
        for (uint32_t step = 0u; step < 4u; ++step) world.progress();
        auto& r0 = *world.ranks[0];
        *signal_ptr(r0.run.workspace_base, r0.run.regions.peer_abort, 2u) = r0.run.epoch;
        bool all_stopped = false;
        for (uint32_t step = 0u; step < 30u && !all_stopped; ++step) {
            world.progress();
            all_stopped = true;
            for (uint32_t w = 0u; w < 32u; ++w)
                if (r0.engines[w]->step() != c::Progress::stopped) all_stopped = false;
        }
        const auto p = c::private_layout(r0.run.shape.num_block_slots, 32u, 4u);
        REQUIRE(all_stopped);
        REQUIRE(r0.adapters[0]->private_load(p.pool_stop) == r0.run.epoch);
        REQUIRE(*signal_ptr(r0.run.workspace_base, r0.run.regions.c_end) == 0u);
        REQUIRE(r0.adapters[0]->full_stop_calls > 0u);
        for (uint32_t w = 1u; w < 32u; ++w) REQUIRE(r0.adapters[w]->full_stop_calls == 0u);
    }
    // 3. Late-joining cross-pool Reduce helpers (ids 16..31 joining after Send has
    //    already started on ids 0..15) complete 32-AIV Reduce bit-exact with zero
    //    c_return_ctrl reads on all 16 helper workers.
    {
        World world(4, 256, 6, 0, 16, 32);
        world.peer_mte = true;
        for (auto& r : world.ranks)
            for (auto& a : r->adapters) {
                a->enable_simt_batch = true;
                a->urma_first = true;
                a->queue_capacity = 256u;
                a->aggregate_ready = true;
                a->aggregate_stop = true;
            }
        // Step only permanent Combine AIVs 0..15 while helpers 16..31 are still
        // running another pool (e.g., Pool W / Pool S).
        for (uint32_t step = 0u; step < 12u; ++step) world.progress(16u);
        // Now helpers 16..31 join and complete Reduce alongside 0..15.
        world.finish();
        world.verify();
        for (const auto& r : world.ranks) {
            for (uint32_t w = 16u; w < 32u; ++w) {
                REQUIRE(r->engines[w]->reduced);
                REQUIRE(r->adapters[w]->ready_ctrl_reads == 0u);
                REQUIRE(r->adapters[w]->full_stop_calls == 0u);
            }
        }
    }
    // 4. 128-slot OOO window beyond offset 64 + single-VF streaming miss:
    //    hold block 0 while releasing blocks >= 64 on a B=80 ring before DEnd;
    //    verify no wasted fast_probe_calls on stalled head and SIMT OOO covers d>=64.
    {
        constexpr uint32_t slots = 96u;
        World world(1, 1600, 6, 0, slots, 4);
        world.hold_gdone = 0u;
        world.hold_dend = true;
        auto& r0 = *world.ranks[0];
        REQUIRE(r0.blocks.size() >= 68u && r0.blocks.size() <= slots);
        for (auto& r : world.ranks)
            for (auto& a : r->adapters) {
                a->enable_simt_batch = true;
                a->queue_capacity = 1024u;
            }
        for (uint32_t step = 0u; step < 90u && r0.published < r0.blocks.size(); ++step) world.progress();
        REQUIRE(r0.published == r0.blocks.size());
        // While head block 0 is stalled, probe_batch must be skipped (single VF miss).
        REQUIRE(r0.adapters[0]->fast_probe_calls == 0u && r0.adapters[0]->ooo_probe_calls > 0u);
        // Release blocks 64..67 (beyond old 64-slot OOO cliff) while holding block 0.
        for (uint32_t b = 64u; b < 68u; ++b)
            *signal_ptr(r0.run.workspace_base, r0.run.regions.g_done, b) = 1u;
        for (uint32_t step = 0u; step < 4u; ++step) world.progress();
        for (uint32_t i = 0u; i < c::groups(4).send; ++i) {
            const auto& a = *r0.adapters[i];
            REQUIRE(a.ooo_desc_calls > 0u && a.simt_batches > 0u && a.bypassed >= 4u);
            REQUIRE(a.fast_probe_calls == 0u);
            REQUIRE(r0.engines[i]->next_block == 0u && r0.engines[i]->high_water == 68u);
            REQUIRE((r0.engines[i]->ooo_mask[1] & 0xfu) == 0xfu);
        }
        // Release remaining blocks and DEnd; verify full advancement and bit-exact Y.
        world.hold_gdone = kNone;
        world.hold_dend = false;
        world.finish();
        world.verify();
    }
}

static void test_stage15b_sentinel_reduce() {
    // 1. 4-rank 32-AIV H=5120 TopK=6 (shared=0 and shared=1): verify strict g_end
    //    gating (zero sentinel probes before g_end), zero c_return_ctrl traffic,
    //    bit-exact output_y, and inactive-bank 512B-start 0xFFFF reset.
    for (uint32_t shared : {0u, 1u}) {
        World world(4, 96, 6, shared, 16, 32, false, false, 5120);
        world.peer_mte = true;
        world.hold_gend = true;
        for (auto& r : world.ranks)
            for (auto& a : r->adapters) {
                a->enable_simt_batch = true;
                a->urma_first = true;
                a->queue_capacity = 512u;
                a->aggregate_ready = true;
                a->aggregate_stop = true;
                a->enable_sentinel = true;
            }
        // Corrupt inactive bank with 0x1234 before launch to prove device reset_inactive_bank restores 0xFFFF.
        for (auto& r : world.ranks) {
            const auto& run = r->run;
            uint64_t ret_bank_bytes = 0u;
            REQUIRE(compute_return_bank_bytes(run.shape, ret_bank_bytes));
            std::memset(reinterpret_cast<void*>(run.workspace_base + run.regions.return_buf.offset +
                        return_bank_offset(run.shape, run.epoch, true)), 0x12, static_cast<size_t>(ret_bank_bytes));
            if (shared) {
                uint64_t sh_bank_bytes = 0u;
                REQUIRE(compute_shared_out_bank_bytes(run.shape, sh_bank_bytes));
                std::memset(reinterpret_cast<void*>(run.workspace_base + run.regions.shared_out.offset +
                            shared_out_bank_offset(run.shape, run.epoch, true)), 0x34, static_cast<size_t>(sh_bank_bytes));
            }
        }
        // While g_end is held, zero sentinel probes or reduce attempts may run.
        for (uint32_t i = 0u; i < 40u; ++i) world.progress();
        for (const auto& r : world.ranks) {
            for (uint32_t w = 0u; w < 32u; ++w) {
                REQUIRE(r->adapters[w]->sentinel_coarse_probes == 0u);
                REQUIRE(r->adapters[w]->sentinel_tries == 0u);
                REQUIRE(r->adapters[w]->outputs == 0u);
            }
        }
        world.hold_gend = false;
        world.finish();
        world.verify();
        for (const auto& r : world.ranks) {
            const auto& run = r->run;
            // Physical 512B GM alignment on dual-bank sentinel buffers.
            REQUIRE((run.regions.return_buf.offset % kCombineReturnRowAlignBytes) == 0u);
            REQUIRE((run.regions.shared_out.offset % kCombineReturnRowAlignBytes) == 0u);
            // Zero c_return_ctrl Ready notifications sent or read.
            for (uint32_t k = 0u; k < 4u; ++k)
                REQUIRE(*signal_ptr(run.workspace_base, run.regions.c_return_ctrl, k) == 0u);
            for (uint32_t w = 0u; w < 32u; ++w)
                REQUIRE(r->adapters[w]->ready_ctrl_reads == 0u);
            // Only dedicated reducers R0..R23 (w=8..31) reset inactive bank and reduce; S1..S7 do 0 resets / 0 tokens.
            for (uint32_t w = 0u; w < 8u; ++w) {
                REQUIRE(r->adapters[w]->sentinel_resets == 0u);
                REQUIRE(r->adapters[w]->outputs == 0u);
            }
            for (uint32_t w = 8u; w < 32u; ++w) {
                REQUIRE(r->adapters[w]->sentinel_resets == 1u);
                if (run.shape.num_tokens > 0u) REQUIRE(r->adapters[w]->meta_batches > 0u);
            }
            // Inactive bank tail 32B (+480..511) of every 512B chunk must be restored to 0xFFFF.
            constexpr uint64_t kChunkBytes = kCombineReturnRowAlignBytes;
            constexpr uint64_t kTailOffset = kChunkBytes - 32u;
            const uint64_t row_stride = return_row_stride_bytes(run.shape.hidden);
            const uint64_t chunks = row_stride / kChunkBytes;
            const uint64_t ret_inact = run.workspace_base + run.regions.return_buf.offset +
                return_bank_offset(run.shape, run.epoch, true);
            const uint64_t total_ret_rows = uint64_t{run.shape.num_topk} * run.shape.num_max_tokens_per_rank;
            for (uint64_t row = 0u; row < total_ret_rows; ++row)
                for (uint64_t c = 0u; c < chunks; ++c)
                    REQUIRE(*reinterpret_cast<const uint16_t*>(ret_inact + row * row_stride + c * kChunkBytes + kTailOffset) == kCombineSentinelBF16);
            if (shared) {
                const uint64_t sh_inact = run.workspace_base + run.regions.shared_out.offset +
                    shared_out_bank_offset(run.shape, run.epoch, true);
                for (uint64_t t = 0u; t < run.shape.num_max_tokens_per_rank; ++t)
                    for (uint64_t c = 0u; c < chunks; ++c)
                        REQUIRE(*reinterpret_cast<const uint16_t*>(sh_inact + t * row_stride + c * kChunkBytes + kTailOffset) == kCombineSentinelBF16);
            }
        }
    }

    // 2. 512B row-stride alignment helper (including non-512B-multiple H=128/384),
    //    Stage 15H 5-pool F>=1 collaborative sentinel_reduce_range exact partition check,
    //    plus minimum valid H=1024 (2048B = 4x512B) shared=1 sentinel run.
    {
        REQUIRE(return_row_stride_bytes(128u) == 512u);
        REQUIRE(return_row_stride_bytes(384u) == 1024u);
        REQUIRE(return_row_stride_bytes(1024u) == 2048u);
        REQUIRE(return_row_stride_bytes(5120u) == 10240u);
        // Verify static sentinel_reduce_range covers [0, T) exactly once on
        // standalone 32-AIV (R owns 100%, S owns 0) and small pools (g.reduce < 16).
        auto check_static = [](uint32_t workers_n, uint32_t flags, uint32_t T) {
            std::vector<uint32_t> seen(T, 0u);
            const auto g = c::groups(workers_n, flags);
            for (uint32_t w = 0u; w < workers_n; ++w) {
                const auto rr = c::sentinel_reduce_range(w, workers_n, T, flags);
                if (w == 0u || (g.reduce >= 16u && w < g.send)) REQUIRE(rr.count() == 0u);
                for (uint32_t t = rr.begin; t < rr.end; t += rr.stride) ++seen[t];
            }
            for (uint32_t t = 0u; t < T; ++t) REQUIRE(seen[t] == 1u);
        };
        check_static(32u, 0u, 1024u);
        check_static(32u, kFlagFusedDispatchCombine32, 1024u);
        check_static(16u, 0u, 128u);
        // End-to-end 5-pool (w_end == epoch) 32-AIV Stage 15U dynamic SIMT-probe +
        // zero-flush guided chunk stealing for BOTH shared=0 and shared=1 (T=512 > 24*16).
        for (uint32_t sh : {0u, 1u}) {
            World world(2, 512, 6, sh, 16, 32, false, false, 1024);
            for (auto& r : world.ranks) {
                *signal_ptr(r->run.workspace_base, r->run.regions.w_end) = r->run.epoch;
                for (auto& a : r->adapters) {
                    a->enable_simt_batch = true;
                    a->enable_sentinel = true;
                    a->aggregate_stop = true;
                    a->queue_capacity = 512u;
                }
            }
            world.finish();
            world.verify();
            for (const auto& r : world.ranks) {
                uint32_t s_out = 0u, r_out = 0u, s_probes = 0u, r_pre_backoffs = 0u;
                for (uint32_t w = 1u; w < 8u; ++w) {
                    s_out += r->adapters[w]->outputs;
                    s_probes += r->adapters[w]->sentinel_coarse_probes;
                }
                for (uint32_t w = 8u; w < 32u; ++w) {
                    r_out += r->adapters[w]->outputs;
                    r_pre_backoffs += r->adapters[w]->sentinel_pre_arrival_backoffs;
                }
                if (r->run.shape.num_tokens > 0u) {
                    REQUIRE(s_out + r_out == r->run.shape.num_tokens && r_out > 0u);
                    // S workers always stream 0-probe after C_NotifyReady.
                    REQUIRE(s_probes == 0u);
                    // R workers use coarse pre-arrival anchor backoff before first token hits.
                    REQUIRE(r_pre_backoffs > 0u);
                } else {
                    REQUIRE(s_out == 0u && r_out == 0u);
                }
            }
        }
        // Stage 15Q/15U speculative-miss retry on S1..S7: hold rank 1's send so rank 0's
        // S1..S7 claim dynamic tail chunks, hit sentinel misses, backoff cleanly, and finish exact Y.
        {
            World world(2, 512, 6, 1, 16, 32, false, false, 1024);
            world.hold_gdone = 1u;
            for (auto& r : world.ranks) {
                *signal_ptr(r->run.workspace_base, r->run.regions.w_end) = r->run.epoch;
                for (auto& a : r->adapters) {
                    a->enable_simt_batch = true;
                    a->enable_sentinel = true;
                    a->aggregate_stop = true;
                    a->queue_capacity = 512u;
                }
            }
            // Rank 0 finishes its own sends while rank 1 is still held -> rank 0's S1..S7
            // enter speculative streaming on [0, s_total), hit sentinel misses, and fall back.
            for (uint32_t step = 0u; step < 80u; ++step) world.progress();
            uint32_t s_misses = 0u;
            for (uint32_t w = 1u; w < 8u; ++w) s_misses += world.ranks[0]->adapters[w]->sentinel_misses;
            REQUIRE(s_misses > 0u);
            world.hold_gdone = kNone;
            world.finish();
            world.verify();
        }
        World world(2, 16, 4, 1, 8, 8, false, false, 1024);
        for (auto& r : world.ranks)
            for (auto& a : r->adapters) {
                a->enable_simt_batch = true;
                a->enable_sentinel = true;
                a->queue_capacity = 256u;
            }
        world.finish();
        world.verify();
    }

    // 3. Cross-512B out-of-order false-positive retry: write last 512B chunk first
    //    while chunk 0 remains 0xFFFF -> coarse probe passes, reduce_sentinel_try
    //    detects chunk-0 sentinel and retries without corrupting output_y.
    {
        World world(2, 4, 2, 0, 4, 4, false, false, 1024);
        auto& r0 = *world.ranks[0];
        for (auto& r : world.ranks)
            for (auto& a : r->adapters) a->enable_sentinel = true;
        world.hold_gdone = 0u;
        world.hold_dend = true;
        *signal_ptr(r0.run.workspace_base, r0.run.regions.route_ready) = r0.run.epoch;
        *signal_ptr(r0.run.workspace_base, r0.run.regions.g_end) = r0.run.epoch;
        // Write ONLY the last 512B chunk of token 0's routed rows on rank 0 (chunk 0 stays 0xFFFF).
        const uint64_t row_stride = return_row_stride_bytes(1024u);
        const uint64_t last_off = 3u * kCombineReturnRowAlignBytes;
        const uint64_t ret_act = r0.run.workspace_base + r0.run.regions.return_buf.offset +
            return_bank_offset(r0.run.shape, r0.run.epoch);
        const uint32_t mask0 = region_ptr<uint32_t>(r0.run.workspace_base, r0.run.regions.expect_mask)[0];
        for (uint32_t k = 0u; k < 2u; ++k) {
            if (!(mask0 & (uint32_t{1} << k))) continue;
            const uint32_t u = region_ptr<uint32_t>(r0.run.workspace_base, r0.run.regions.return_map)[k];
            std::memset(reinterpret_cast<void*>(ret_act + uint64_t{u} * row_stride + last_off), 0x3c, 512u);
        }
        for (uint32_t step = 0u; step < 6u; ++step)
            for (uint32_t w = 2u; w < 4u; ++w) r0.engines[w]->step();
        uint32_t total_misses = 0u;
        for (uint32_t w = 2u; w < 4u; ++w) total_misses += r0.adapters[w]->sentinel_misses;
        REQUIRE(total_misses > 0u);
        // Token 0 output_y must remain untouched 0xcc guard.
        for (uint32_t b = 0u; b < 1024u * 2u; ++b)
            REQUIRE(reinterpret_cast<const uint8_t*>(r0.y.data())[b] == 0xccu);
        // Release real send & finish.
        world.hold_gdone = kNone;
        world.hold_dend = false;
        world.finish();
        world.verify();
    }

    // 4. Multi-epoch consecutive dual-bank switching (epochs 1 -> 2 -> 3 -> 4)
    //    with ZERO host return_buf/shared_out memset between epochs.
    {
        World world(2, 24, 4, 1, 8, 8, false, false, 1024);
        for (auto& r : world.ranks) {
            r->run.epoch = 1u;
            c::initialize_host_workspace(r->run, reinterpret_cast<void*>(r->run.workspace_base));
            for (auto& a : r->adapters) a->enable_sentinel = true;
        }
        for (uint32_t ep = 1u; ep <= 4u; ++ep) {
            if (ep > 1u) {
                world.tick = 0u;
                for (auto& r : world.ranks) {
                    r->run.epoch = ep;
                    r->published = 0u;
                    std::fill(r->ready_at.begin(), r->ready_at.end(), 0u);
                    std::fill(r->errors.begin(), r->errors.end(), ErrorRecord{});
                    std::fill(r->y.begin(), r->y.end(), 0xccccccccccccccccull);
                    zero_local_signals_host(reinterpret_cast<uint8_t*>(r->run.workspace_base), r->run.regions);
                    c::initialize_host_workspace(r->run, reinterpret_cast<void*>(r->run.workspace_base));
                    // NOTE: return_buf and shared_out are NOT memset between epochs!
                    for (uint32_t w = 0u; w < 8u; ++w) {
                        r->adapters[w] = std::make_unique<IO>(world, *r, w);
                        r->adapters[w]->enable_sentinel = true;
                        r->engines[w] = std::make_unique<c::Engine<IO>>(*r->adapters[w], w, 8u);
                    }
                }
            }
            world.finish();
            world.verify();
        }
    }

    // 5. PeerAbort during sentinel polling exits cleanly without deadlock.
    {
        World world(2, 16, 4, 1, 8, 8, false, false, 1024);
        world.hold_gdone = 1u;
        for (auto& r : world.ranks)
            for (auto& a : r->adapters) {
                a->enable_sentinel = true;
                a->aggregate_stop = true;
            }
        *signal_ptr(world.ranks[0]->run.workspace_base, world.ranks[0]->run.regions.g_end) = world.ranks[0]->run.epoch;
        for (uint32_t s = 0u; s < 10u; ++s) world.progress();
        *signal_ptr(world.ranks[0]->run.workspace_base, world.ranks[0]->run.regions.peer_abort, 1u) = world.ranks[0]->run.epoch;
        bool all_stopped = false;
        for (uint32_t s = 0u; s < 40u && !all_stopped; ++s) {
            world.progress();
            all_stopped = true;
            for (uint32_t w = 0u; w < 8u; ++w)
                if (world.ranks[0]->engines[w]->step() != c::Progress::stopped) all_stopped = false;
        }
        REQUIRE(all_stopped);
        REQUIRE(*signal_ptr(world.ranks[0]->run.workspace_base, world.ranks[0]->run.regions.c_end) == 0u);
    }
}

static void test_stage16d_fullmesh7x1() {
    // 1. Verify 1:1 bijection between workers [8..14] and the 7 intra-node peers
    //    matching Dispatch's Split32 formula across all 64 ranks.
    for (uint32_t self = 0u; self < 64u; ++self) {
        REQUIRE(c::fullmesh_owner_for_peer(self, self) == kNone);
        bool seen_worker[16]{};
        bool seen_peer[8]{};
        for (uint32_t lane = 0u; lane < 7u; ++lane) {
            const uint32_t w = 8u + lane;
            const uint32_t fm_peer = (self & ~7u) | (((self & 7u) + 1u + lane) & 7u);
            REQUIRE(fm_peer != self && (fm_peer >> 3u) == (self >> 3u));
            const uint32_t owner = c::fullmesh_owner_for_peer(self, fm_peer);
            REQUIRE(owner == w);
            REQUIRE(!seen_worker[w] && !seen_peer[fm_peer & 7u]);
            seen_worker[w] = true;
            seen_peer[fm_peer & 7u] = true;
        }
    }

    // 2. Verify SendUBPlan reserves mesh_rows + mesh_wqe_out within UB budget on H=5120, ranks=64.
    const auto ub = c::send_ub_plan(5120u, 64u);
    REQUIRE(ub.ok && ub.peers && ub.simt && ub.deferred_mte && ub.mesh_rows && ub.mesh_wqe_out);
    REQUIRE(ub.mesh_rows % 64u == 0u && ub.mesh_wqe_out % 64u == 0u && ub.used <= deep_gemm::UBSizeBytes);

    // 3. Verify validate() accepts valid 64P fused split32 + kFlagCombineFullmesh7x1
    //    on self_rank = 5 (where fm_peer == 0 occurs on worker 10!), and rejects domain conflict.
    const uint32_t world = 64u, self = 5u, senders = 16u;
    ShapeConfig shape{};
    shape.num_ranks = world; shape.rank = self;
    shape.num_experts = 384u; shape.num_shared_experts = 1u; shape.num_topk = 6u;
    shape.num_tokens = 1024u; shape.num_max_tokens_per_rank = 1024u;
    shape.hidden = 5120u; shape.intermediate_hidden = 2304u; shape.num_block_slots = 76u;
    const uint32_t flags = kFlagFusedDispatchCombine32 | kFlagCombineFullmesh7x1;
    const auto sizes = c::private_sizes(shape, kFusedDispatchCombinePoolSize, flags);
    const auto layout = compute_workspace_layout(shape, sizes);
    REQUIRE(layout.ok);

    RunConfig run{};
    run.protocol_version = kProtocolVersion;
    run.epoch = 1u;
    run.flags = flags;
    run.shape = shape;
    run.regions = layout.regions;
    run.workspace_base = 0x100000000ull;
    run.workspace_bytes = layout.total_bytes;
    run.input_x = 0x180000000ull;
    run.input_x_sf = 0x190000000ull;
    run.topk_idx = 0x1a0000000ull;
    run.topk_weights = 0x1b0000000ull;
    run.w4_l1 = 0x1c0000000ull;
    run.wsf_l1 = 0x1c8000000ull;
    run.w4_l2 = 0x1d0000000ull;
    run.wsf_l2 = 0x1d8000000ull;
    run.shared_w1 = 0x1e0000000ull;
    run.shared_wsf1 = 0x1e8000000ull;
    run.shared_w2 = 0x1f0000000ull;
    run.shared_wsf2 = 0x1f8000000ull;
    run.output_y = 0x200000000ull;
    for (uint32_t i = 0u; i < kMaxAICores; ++i) {
        run.pool_map.aic_pool[i] = static_cast<uint32_t>(PoolId::kG);
        run.pool_map.aic_local_id[i] = i;
    }
    run.pool_map.pool_size[static_cast<uint32_t>(PoolId::kG)] = kMaxAICores;
    for (uint32_t i = 0u; i < 16u; ++i) {
        run.pool_map.aiv_pool[2u * i] = static_cast<uint32_t>(PoolId::kW);
        run.pool_map.aiv_local_id[2u * i] = i;
        run.pool_map.aiv_pool[2u * i + 1u] = static_cast<uint32_t>(PoolId::kS);
        run.pool_map.aiv_local_id[2u * i + 1u] = i;
    }
    run.pool_map.pool_size[static_cast<uint32_t>(PoolId::kW)] = 16u;
    run.pool_map.pool_size[static_cast<uint32_t>(PoolId::kS)] = 16u;
    for (uint32_t i = 0u; i < 32u; ++i) {
        run.pool_map.aiv_pool[32u + i] = static_cast<uint32_t>(PoolId::kD);
        run.pool_map.aiv_local_id[32u + i] = i;
    }
    run.pool_map.pool_size[static_cast<uint32_t>(PoolId::kD)] = 32u;
    run.pool_map.pool_size[static_cast<uint32_t>(PoolId::kC)] = 0u;

    std::vector<CommChannelDesc> chans;
    for (uint32_t peer = 0u; peer < world; ++peer) {
        if (peer == self) continue;
        const bool same_node = (peer >> 3u) == (self >> 3u);
        const uint32_t fm_owner = same_node ? c::fullmesh_owner_for_peer(self, peer) : kNone;
        for (uint32_t entry = 0u; entry <= senders; ++entry) {
            const bool is_abort = (entry == senders);
            const bool use_mesh = !is_abort && same_node && (entry == fm_owner);
            CommChannelDesc cd{};
            cd.owner_pool = static_cast<uint32_t>(PoolId::kC);
            cd.backend = static_cast<uint32_t>(CommBackend::kTileXrUrma);
            cd.direction = static_cast<uint32_t>(is_abort ? CommDirection::kAbortControl
                                                          : CommDirection::kCombineReturn);
            cd.owner_worker_id = is_abort ? 0u : entry;
            cd.peer_rank = peer;
            cd.device_id = self & 7u;
            cd.domain_id = use_mesh ? 1000u : 0u;
            cd.physical_sq_id = is_abort ? 16u : (use_mesh ? (100u + (peer & 7u)) : entry);
            cd.physical_cq_id = cd.physical_sq_id;
            cd.queue_depth = 4096u;
            cd.channel_handle = 0xdeadbeef0000ull + entry * 64u + peer;
            cd.explicit_payload_base = 1u;
            cd.local_reg_base = run.workspace_base;
            cd.local_reg_bytes = run.workspace_bytes;
            cd.local_src_offset = 0u;
            cd.local_src_bytes = run.workspace_bytes;
            cd.remote_reg_base = 0x400000000ull + uint64_t{peer} * 0x40000000ull;
            cd.remote_reg_bytes = run.workspace_bytes;
            cd.remote_active_offset = run.regions.return_buf.offset;
            cd.remote_active_bytes = run.regions.return_buf.bytes;
            const auto& ctrl_reg = is_abort ? run.regions.peer_abort : run.regions.c_return_ctrl;
            cd.remote_ctrl_offset = ctrl_reg.offset;
            cd.remote_ctrl_bytes = ctrl_reg.bytes;
            chans.push_back(cd);
        }
    }
    run.comm_channels_ptr = reinterpret_cast<uintptr_t>(chans.data());
    run.num_comm_channels = static_cast<uint32_t>(chans.size());
    c::validate(run);

    // Corrupt a FullMesh channel's domain_id to collide with CLOS -> must be rejected!
    bool rejected = false;
    for (auto& cd : chans) {
        if (cd.domain_id == 1000u) { cd.domain_id = 0u; break; }
    }
    try { c::validate(run); } catch (const std::invalid_argument&) { rejected = true; }
    REQUIRE(rejected);

    // 3b. Verify 64P extended CLOS modes:
    //     - Mode 1 (kTs20_75): 20-QP Token-Slot 75:25 (16x6p @ 6 rows + 4x2p [S1..S4] @ 8 rows)
    //     - Mode 2 (kTs20_80): 20-QP Token-Slot 80:20 (16x6p @ 6.4 rows + 4x2p [S1..S4] @ 6.4 rows)
    //     - Mode 3 (kFull24_2D): Dispatch-style (peer, e_local) 2D Full-24 (16x6p + 8x2p [S1..S7,S15])
    {
        const auto ub64 = c::send_ub_plan(5120u, 64u);
        REQUIRE(ub64.ok && ub64.peers_2p != 0u && ub64.used <= c::kCombineMaxUBBytes);
        const auto ub256 = c::send_ub_plan(5120u, 256u);
        REQUIRE(ub256.ok && ub256.used <= c::kCombineMaxUBBytes);

        const uint32_t flags24 = flags | kFlagCombineClos24Qp;
        // (i) 20-QP Token-Slot 75:25 (sub=0) & 80:20 (sub=1): exact 1x coverage & row balance
        for (uint32_t sub : {c::kCombineOptClosSubTs20_75, c::kCombineOptClosSubTs20_80}) {
            const auto mode = c::combine_clos_mode(flags24, sub);
            uint32_t sum_6p_5 = 0u, sum_2p_5 = 0u;
            for (uint32_t valid = 1u; valid <= kBlockM; ++valid) {
                for (uint32_t b = 0u; b < 16u; ++b) {
                    uint32_t covered = 0u, rows_6p = 0u, rows_2p = 0u;
                    uint32_t claims[kBlockM]{};
                    for (uint32_t w = 0u; w < senders; ++w) {
                        const auto seg = c::partition_block(valid, b, 0u, w, senders, world, flags24, sub);
                        REQUIRE(seg.begin <= seg.end && seg.end <= valid);
                        const uint32_t len = seg.end - seg.begin;
                        if (c::is_clos_dual_worker(w, mode)) {
                            const uint32_t r6 = c::clos20_dual_6p_rows(len, b, mode);
                            REQUIRE(r6 <= len);
                            rows_6p += r6;
                            rows_2p += (len - r6);
                            if (valid == kBlockM && mode == c::ClosMode::kTs20_75) REQUIRE(len == 14u && r6 == 6u);
                        } else {
                            rows_6p += len;
                            if (valid == kBlockM && mode == c::ClosMode::kTs20_75) REQUIRE(len == 6u);
                        }
                        for (uint32_t m = seg.begin; m < seg.end; ++m) { ++claims[m]; ++covered; }
                    }
                    REQUIRE(covered == valid && rows_6p + rows_2p == valid);
                    for (uint32_t m = 0u; m < valid; ++m) REQUIRE(claims[m] == 1u);
                    if (valid == kBlockM && mode == c::ClosMode::kTs20_75) REQUIRE(rows_6p == 96u && rows_2p == 32u);
                    if (valid == kBlockM && mode == c::ClosMode::kTs20_80 && b < 10u) {
                        sum_6p_5 += rows_6p;
                        sum_2p_5 += rows_2p;
                    }
                }
            }
            if (mode == c::ClosMode::kTs20_80) REQUIRE(sum_6p_5 == 1024u && sum_2p_5 == 256u);
        }

        // (ii) Dispatch-style (peer, e_local) 2D Full-24: exact 9/6 inter-cab, 15..16/10..11 total, <=9 distinct peers/2p QP
        {
            uint32_t rx_inter_6p[64][16]{}, rx_inter_2p[64][8]{};
            for (uint32_t r = 0u; r < 64u; ++r) {
                uint32_t tx_inter_6p[16]{}, tx_intra_6p[16]{};
                uint32_t tx_inter_2p[8]{}, tx_intra_2p[8]{};
                uint64_t peer_mask_2p_inter[8]{}, peer_mask_2p_all[8]{};
                for (uint32_t p = 0u; p < 64u; ++p) {
                    if ((p >> 3u) == (r >> 3u)) continue;
                    const bool inter = (p >> 5u) != (r >> 5u);
                    for (uint32_t e = 0u; e < 6u; ++e) {
                        const auto rt = c::clos24_2d_route(r, p, e);
                        REQUIRE(rt.worker < 16u && rt.is_2p <= 1u);
                        if (rt.is_2p) {
                            REQUIRE(c::is_clos_dual_worker(rt.worker, c::ClosMode::kFull24_2D));
                            const uint32_t q2 = c::clos_secondary_qp(r, rt.worker, c::ClosMode::kFull24_2D) - 24u;
                            REQUIRE(q2 < 8u);
                            peer_mask_2p_all[q2] |= (uint64_t{1} << p);
                            if (inter) {
                                ++tx_inter_2p[q2];
                                ++rx_inter_2p[p][q2];
                                peer_mask_2p_inter[q2] |= (uint64_t{1} << p);
                            } else {
                                ++tx_intra_2p[q2];
                            }
                        } else {
                            const uint32_t q6 = c::clos24_primary_qp(r, rt.worker);
                            REQUIRE(q6 < 16u);
                            if (inter) { ++tx_inter_6p[q6]; ++rx_inter_6p[p][q6]; }
                            else { ++tx_intra_6p[q6]; }
                        }
                    }
                }
                for (uint32_t q = 0u; q < 16u; ++q) {
                    REQUIRE(tx_inter_6p[q] == 9u);
                    REQUIRE(tx_intra_6p[q] >= 6u && tx_intra_6p[q] <= 7u);
                }
                for (uint32_t q = 0u; q < 8u; ++q) {
                    REQUIRE(tx_inter_2p[q] == 6u);
                    REQUIRE(tx_intra_2p[q] >= 4u && tx_intra_2p[q] <= 5u);
                    REQUIRE(__builtin_popcountll(peer_mask_2p_inter[q]) == 4);
                    REQUIRE(__builtin_popcountll(peer_mask_2p_all[q]) <= 9);
                }
            }
            for (uint32_t p = 0u; p < 64u; ++p) {
                for (uint32_t q = 0u; q < 16u; ++q) REQUIRE(rx_inter_6p[p][q] == 9u);
                for (uint32_t q = 0u; q < 8u; ++q) REQUIRE(rx_inter_2p[p][q] == 6u);
            }
        }

        // (iii) Validate channel tables & SQ-collision rejection for all 3 modes (20-QP 75/80 & Full-24 2D)
        for (uint32_t sub : {c::kCombineOptClosSubTs20_75, c::kCombineOptClosSubTs20_80, c::kCombineOptClosSubFull24_2D}) {
            const auto mode = c::combine_clos_mode(flags24, sub);
            for (uint32_t r = 0u; r < 64u; ++r) {
                bool seen_p[16]{}, seen_s[8]{};
                const uint32_t anchor = c::clos24_anchor_peer(r);
                REQUIRE(anchor != r && (anchor >> 3u) == (r >> 3u));
                for (uint32_t w = 0u; w < 16u; ++w) {
                    const uint32_t pq = c::clos24_primary_qp(r, w);
                    REQUIRE(pq < 16u && !seen_p[pq]);
                    seen_p[pq] = true;
                    if (c::is_clos_dual_worker(w, mode)) {
                        const uint32_t sq = c::clos_secondary_qp(r, w, mode);
                        const uint32_t hi = (mode == c::ClosMode::kFull24_2D) ? 32u : 28u;
                        REQUIRE(sq >= 24u && sq < hi && !seen_s[sq - 24u]);
                        seen_s[sq - 24u] = true;
                    }
                }
            }
            RunConfig run24 = run;
            run24.flags = flags24;
            run24.reserved = sub;
            const uint32_t anchor_2p = c::clos24_anchor_peer(self);
            std::vector<CommChannelDesc> chans24;
            for (uint32_t peer = 0u; peer < world; ++peer) {
                if (peer == self) continue;
                const bool same_node = (peer >> 3u) == (self >> 3u);
                const uint32_t fm_owner = same_node ? c::fullmesh_owner_for_peer(self, peer) : kNone;
                for (uint32_t entry = 0u; entry <= senders; ++entry) {
                    const bool is_abort = (entry == senders);
                    const bool use_mesh = !is_abort && same_node && (entry == fm_owner);
                    const bool use_2p = !is_abort && c::is_clos_dual_worker(entry, mode) && (peer == anchor_2p);
                    const uint32_t qp = is_abort ? 16u
                        : (use_mesh ? (100u + (peer & 7u))
                           : (use_2p ? c::clos_secondary_qp(self, entry, mode)
                                     : c::clos24_primary_qp(self, entry)));
                    CommChannelDesc cd{};
                    cd.owner_pool = static_cast<uint32_t>(PoolId::kC);
                    cd.backend = static_cast<uint32_t>(CommBackend::kTileXrUrma);
                    cd.direction = static_cast<uint32_t>(is_abort ? CommDirection::kAbortControl
                                                                  : CommDirection::kCombineReturn);
                    cd.owner_worker_id = is_abort ? 0u : entry;
                    cd.peer_rank = peer;
                    cd.device_id = self & 7u;
                    cd.domain_id = use_mesh ? 1000u : 0u;
                    cd.physical_sq_id = qp;
                    cd.physical_cq_id = qp;
                    cd.queue_depth = 4096u;
                    cd.channel_handle = 0xdeadbeef0000ull + entry * 64u + peer;
                    cd.explicit_payload_base = 1u;
                    cd.local_reg_base = run24.workspace_base;
                    cd.local_reg_bytes = run24.workspace_bytes;
                    cd.local_src_offset = 0u;
                    cd.local_src_bytes = run24.workspace_bytes;
                    cd.remote_reg_base = 0x400000000ull + uint64_t{peer} * 0x40000000ull;
                    cd.remote_reg_bytes = run24.workspace_bytes;
                    cd.remote_active_offset = run24.regions.return_buf.offset;
                    cd.remote_active_bytes = run24.regions.return_buf.bytes;
                    const auto& ctrl_reg = is_abort ? run24.regions.peer_abort : run24.regions.c_return_ctrl;
                    cd.remote_ctrl_offset = ctrl_reg.offset;
                    cd.remote_ctrl_bytes = ctrl_reg.bytes;
                    chans24.push_back(cd);
                }
            }
            run24.comm_channels_ptr = reinterpret_cast<uintptr_t>(chans24.data());
            run24.num_comm_channels = static_cast<uint32_t>(chans24.size());
            c::validate(run24);
            bool rejected24 = false;
            for (auto& cd : chans24) {
                if (cd.domain_id == 0u && cd.physical_sq_id >= 24u) {
                    cd.physical_sq_id = c::clos24_primary_qp(self, cd.owner_worker_id);
                    break;
                }
            }
            try { c::validate(run24); } catch (const std::invalid_argument&) { rejected24 = true; }
            REQUIRE(rejected24);
        }
    }

    // 4. Exhaustive Stage 16E 4:3 weighted FullMesh partition coverage + load-balance check:
    //    - Exact 1x coverage for every valid in [1..128], every block rotation b in [0..15]
    //    - Balanced total sent rows across all 16 workers over 48 routed blocks (EP64: ~384 each!)
    //    - Shared blocks (kind == 1) remain evenly split (8 rows/block each).
    for (uint32_t valid = 1u; valid <= kBlockM; ++valid) {
        for (uint32_t b = 0u; b < senders; ++b) {
            uint32_t covered = 0u;
            uint32_t claims[kBlockM]{};
            for (uint32_t w = 0u; w < senders; ++w) {
                const auto seg = c::partition_block(valid, b, 0u, w, senders, world, flags);
                REQUIRE(seg.begin <= seg.end && seg.end <= valid);
                for (uint32_t m = seg.begin; m < seg.end; ++m) {
                    ++claims[m];
                    ++covered;
                }
            }
            REQUIRE(covered == valid);
            for (uint32_t m = 0u; m < valid; ++m) REQUIRE(claims[m] == 1u);
        }
    }
    uint32_t worker_sent[16]{};
    for (uint32_t b = 0u; b < 48u; ++b) {
        uint32_t row_claims[kBlockM]{};
        for (uint32_t w = 0u; w < senders; ++w) {
            const auto seg = c::partition_block(kBlockM, b, 0u, w, senders, world, flags);
            for (uint32_t m = seg.begin; m < seg.end; ++m) {
                const uint32_t sr = (m * 13u + b * 17u) % world;
                const bool intra_peer = (sr != self) && ((sr >> 3u) == (self >> 3u));
                if (!intra_peer) { ++row_claims[m]; ++worker_sent[w]; }
            }
            if (w >= 8u && w <= 14u) {
                const uint32_t fm_peer = (self & ~7u) | (((self & 7u) + 1u + (w - 8u)) & 7u);
                for (uint32_t m = 0u; m < kBlockM; ++m) {
                    const uint32_t sr = (m * 13u + b * 17u) % world;
                    if (sr == fm_peer) { ++row_claims[m]; ++worker_sent[w]; }
                }
            }
            // Shared blocks must stay evenly split (8 rows each).
            const auto sh_seg = c::partition_block(kBlockM, b, 1u, w, senders, world, flags);
            REQUIRE(sh_seg.end - sh_seg.begin == 8u);
        }
        for (uint32_t m = 0u; m < kBlockM; ++m) REQUIRE(row_claims[m] == 1u);
    }
    uint32_t min_sent = UINT32_MAX, max_sent = 0u, sum_sent = 0u;
    for (uint32_t w = 0u; w < senders; ++w) {
        min_sent = std::min(min_sent, worker_sent[w]);
        max_sent = std::max(max_sent, worker_sent[w]);
        sum_sent += worker_sent[w];
    }
    REQUIRE(sum_sent == 48u * kBlockM);
    // All 16 workers stay tightly balanced around 384 rows (within +-12 rows, vs 448 vs 352 in 16D!).
    REQUIRE(min_sent >= 372u && max_sent <= 396u);
}

static void test_stage18_dual_path_atomic_y() {
    // 1. Eligibility guard: enabled strictly for F == 1 (num_shared_experts == 1u);
    //    F == 0 and F == 2 must return false (prevents 3-operand non-associativity).
    auto make_cfg = [](uint32_t shared) {
        RunConfig r{};
        r.shape = ShapeConfig{64u, 0u, 384u, shared, 1024u, 1024u, 6u, 5120u, 2304u, 76u, 0u};
        r.flags = kFlagFusedDispatchCombine32 | kFlagCombineFullmesh7x1;
        return r;
    };
    REQUIRE(!c::shared_atomic_y_eligible(make_cfg(0u), 48u));
    REQUIRE(c::shared_atomic_y_eligible(make_cfg(1u), 48u));
    REQUIRE(!c::shared_atomic_y_eligible(make_cfg(2u), 48u));
    REQUIRE(c::sentinel_reset_workers(make_cfg(1u), 48u) == 16u);
    REQUIRE(c::sentinel_reset_workers(make_cfg(1u), 32u) == 16u);

    // 2. End-to-end 2-rank 32-worker (8S+24R) dual-path BF16 atomic-add test under
    //    BOTH arrival orders (order 0 = Shared arrives BEFORE Routed6; order 1 =
    //    Routed6 arrives BEFORE Shared), with 0xCC guard bytes in output_y and a
    //    0-routed token (token 0). Proves 100% bit-exact commutativity!
    const uint32_t R = 2u, T = 64u, P = 6u, H = 1024u, workers = 32u;
    std::vector<uint16_t> out_order[2];
    for (uint32_t order = 0u; order < 2u; ++order) {
        World world(R, T, P, /*shared=*/1u, /*slots=*/16u, workers, false, false, H);
        // Only rank 0 has T tokens (rank 1 has 0 tokens in World).
        auto& r0 = *world.ranks[0];
        auto& r1 = *world.ranks[1];
        for (auto& rp : world.ranks) {
            for (auto& a : rp->adapters) {
                a->enable_sentinel = true;
                a->enable_shared_atomic_y = true;
            }
            // Poison output_y with 0xCC guard bytes to prove kernel wipes them to 0.
            std::memset(reinterpret_cast<void*>(rp->run.output_y), 0xcc,
                        uint64_t{rp->run.shape.num_tokens} * H * sizeof(uint16_t));
            *signal_ptr(rp->run.workspace_base, rp->run.regions.w_end, 0u) = rp->run.epoch;
            *signal_ptr(rp->run.workspace_base, rp->run.regions.route_ready, 0u) = rp->run.epoch;
            // Clear active return_buf bank to 0xFFFF sentinel.
            const uint64_t stride = return_row_stride_bytes(H);
            auto* ret = reinterpret_cast<uint16_t*>(
                rp->run.workspace_base + rp->run.regions.return_buf.offset +
                return_bank_offset(rp->run.shape, rp->run.epoch));
            std::fill(ret, ret + (uint64_t{P} * rp->run.shape.num_max_tokens_per_rank * stride) / 2u,
                      kCombineSentinelBF16);
        }
        // Setup rank 0's expect_mask/return_map and 1 shared block in Z[slot 0].
        r0.blocks.clear(); r0.shared.clear(); r0.published = 0u;
        r1.blocks.clear(); r1.shared.clear(); r1.published = 0u;
        const uint64_t stride_elems = return_row_stride_elems(H);
        auto* mask_ptr = region_ptr<uint32_t>(r0.run.workspace_base, r0.run.regions.expect_mask);
        auto* map_ptr = region_ptr<uint32_t>(r0.run.workspace_base, r0.run.regions.return_map);
        auto* ret = reinterpret_cast<uint16_t*>(
            r0.run.workspace_base + r0.run.regions.return_buf.offset +
            return_bank_offset(r0.run.shape, r0.run.epoch));
        std::vector<RowDesc> sh_rows;
        std::vector<uint16_t> expected(T * H, 0u);
        auto val_for = [](uint32_t seed, uint32_t h) {
            return narrow(0.013f * float(((seed * 19u + h * 11u) % 97u) - 48));
        };
        for (uint32_t t = 0u; t < T; ++t) {
            mask_ptr[t] = (t == 0u) ? 0u : ((1u << P) - 1u);
            for (uint32_t k = 0u; k < P; ++k) map_ptr[t * P + k] = t * P + k;
            sh_rows.push_back({0u, t, kNone, kNone, 1.f});
            auto* z_row = region_ptr<uint16_t>(r0.run.workspace_base, r0.run.regions.z,
                                               z_tile_byte_offset(0u, t, 0u, H));
            for (uint32_t h = 0u; h < H; ++h) {
                const uint16_t sh_v = val_for(7000u + t, h);
                z_row[h] = sh_v;
                float rsum = 0.0f;
                if (t > 0u) {
                    for (uint32_t k = 0u; k < P; ++k) rsum += widen(val_for(1000u + t * 10u + k, h));
                }
                expected[t * H + h] = narrow(widen(narrow(rsum)) + widen(sh_v));
            }
        }
        auto publish_routed_rows = [&]() {
            for (uint32_t t = 1u; t < T; ++t) {
                for (uint32_t k = 0u; k < P; ++k) {
                    auto* dst = ret + uint64_t{t * P + k} * stride_elems;
                    for (uint32_t h = 0u; h < H; ++h) dst[h] = val_for(1000u + t * 10u + k, h);
                }
            }
        };
        auto publish_shared_block = [&]() {
            *block_desc_ptr(r0.run.workspace_base + r0.run.regions.block_desc.offset, 0u) =
                {r0.run.epoch, 0u, 1u, kNone, 0u, T};
            for (uint32_t t = 0u; t < T; ++t) {
                *row_desc_ptr(r0.run.workspace_base, r0.run.regions, 0u, t) = sh_rows[t];
            }
            *signal_ptr(r0.run.workspace_base, r0.run.regions.plan_ready, 0u) = 1u;
            *signal_ptr(r0.run.workspace_base, r0.run.regions.g_done, 0u) = 1u;
            *signal_ptr(r0.run.workspace_base, r0.run.regions.nblocks, 0u) = 1u;
            *signal_ptr(r0.run.workspace_base, r0.run.regions.d_end, 0u) = r0.run.epoch;
            *signal_ptr(r1.run.workspace_base, r1.run.regions.nblocks, 0u) = 0u;
            *signal_ptr(r1.run.workspace_base, r1.run.regions.d_end, 0u) = r1.run.epoch;
        };
        // Step R workers once at W_end so output_y is zeroed and output_y_zero_done == 24.
        for (auto& rp : world.ranks) {
            for (uint32_t w = 8u; w < workers; ++w) rp->engines[w]->step();
        }
        if (order == 0u) {
            // Order 0: Shared atomic-adds FIRST (while routed rows are still sentinel!), then Routed6!
            publish_shared_block();
            for (uint32_t s = 0u; s < 16u; ++s) {
                for (auto& rp : world.ranks)
                    for (uint32_t w = 0u; w < 8u; ++w) rp->engines[w]->step();
            }
            uint32_t sh_sends = 0u;
            for (uint32_t w = 0u; w < 8u; ++w) sh_sends += r0.adapters[w]->shared_atomic_sends;
            REQUIRE(sh_sends == T);
            publish_routed_rows();
            for (auto& rp : world.ranks)
                *signal_ptr(rp->run.workspace_base, rp->run.regions.g_end, 0u) = rp->run.epoch;
        } else {
            // Order 1: Routed6 atomic-adds FIRST (while Shared block is NOT published yet!), then Shared!
            publish_routed_rows();
            for (auto& rp : world.ranks)
                *signal_ptr(rp->run.workspace_base, rp->run.regions.g_end, 0u) = rp->run.epoch;
            for (uint32_t s = 0u; s < 24u; ++s) {
                for (auto& rp : world.ranks)
                    for (uint32_t w = 8u; w < workers; ++w) rp->engines[w]->step();
            }
            uint32_t r_done = 0u;
            for (uint32_t w = 8u; w < workers; ++w) r_done += r0.adapters[w]->shared_atomic_reduces;
            REQUIRE(r_done == T);
            publish_shared_block();
        }
        world.hold_dend = true;
        world.hold_gend = true;
        for (uint32_t s = 0u; s < 200u && !world.done(); ++s) world.progress();
        REQUIRE(world.done());
        const auto* got = reinterpret_cast<const uint16_t*>(r0.run.output_y);
        out_order[order].assign(got, got + T * H);
        for (uint32_t i = 0u; i < T * H; ++i) REQUIRE(got[i] == expected[i]);
    }
    // Bit-exact commutativity across both arrival orders!
    REQUIRE(out_order[0] == out_order[1]);
}

static void test_sentinel_fp32_rms_topk_gt6() {
    // 1. Metadata & UB budget invariants for extended sentinel mode.
    static_assert(sizeof(c::SentinelItem) == 48u, "SentinelItem must stay 48 B");
    REQUIRE(c::kSentinelMaxTopk == 10u);
    REQUIRE(c::sentinel_meta_max_tokens(6u) == 32u);
    REQUIRE(c::sentinel_meta_max_tokens(8u) == 24u);
    REQUIRE(c::sentinel_meta_max_tokens(10u) == 20u);

    auto make_cfg = [](uint32_t topk, uint32_t shared, bool fp32, bool rms, uint32_t hidden = 5120u) {
        RunConfig r{};
        r.shape = ShapeConfig{64u, 0u, 384u, shared, 1024u, 1024u, topk, hidden, 2304u, 76u, 0u};
        r.output_is_fp32 = fp32 ? 1u : 0u;
        r.enable_rms_norm = rms ? 1u : 0u;
        return r;
    };
    // Verify exact 220 KiB SIMT-safe UB whole-row ceiling per (fp32, rms) at H=5120 and H=4096.
    for (bool fp32 : {false, true}) {
        for (bool rms : {false, true}) {
            const auto ub = c::ub_plan(make_cfg(6u, 1u, fp32, rms).shape, fp32, rms);
            REQUIRE(ub.ok && ub.q == 5120u && ub.used <= c::kCombineMaxUBBytes);
            if (rms) REQUIRE(ub.used >= ub.square + 512u);
            REQUIRE(c::sentinel_reduce_eligible(make_cfg(6u, 1u, fp32, rms, 5120u), 32u));
            REQUIRE(c::sentinel_reduce_eligible(make_cfg(10u, 1u, fp32, rms, 2048u), 32u));
            REQUIRE(!c::sentinel_reduce_eligible(make_cfg(11u, 1u, fp32, rms, 2048u), 32u));
            // Stage 18 BF16 atomic-add stays strictly gated on !fp32 && !rms && F==1.
            REQUIRE(c::shared_atomic_y_eligible(make_cfg(6u, 1u, fp32, rms), 32u) == (!fp32 && !rms));
        }
    }
    // At H=5120 within 220 KiB SIMT-safe UB:
    // - BF16 F=1 fits up to TopK=8 (212 KiB); TopK=9 slices cleanly to non-sentinel.
    // - BF16+RMS F=0 fits TopK=8 (202.5 KiB); FP32 F=0 fits TopK=8 (212 KiB).
    // - FP32+RMS F=1 fits TopK=6 (212.5 KiB); TopK=8 slices cleanly (216.5 KiB <= 220 KiB, no EE1017).
    REQUIRE(c::sentinel_reduce_eligible(make_cfg(8u, 1u, false, false, 5120u), 32u));
    REQUIRE(!c::sentinel_reduce_eligible(make_cfg(9u, 1u, false, false, 5120u), 32u));
    REQUIRE(c::sentinel_reduce_eligible(make_cfg(8u, 0u, false, true, 5120u), 32u));
    REQUIRE(c::sentinel_reduce_eligible(make_cfg(8u, 0u, true, false, 5120u), 32u));
    const auto ub_t8_fp32_rms = c::ub_plan(make_cfg(8u, 0u, true, true, 5120u).shape, true, true);
    REQUIRE(ub_t8_fp32_rms.ok && ub_t8_fp32_rms.q < 5120u && ub_t8_fp32_rms.used <= c::kCombineMaxUBBytes);
    REQUIRE(!c::sentinel_reduce_eligible(make_cfg(8u, 0u, true, true, 5120u), 32u));
    REQUIRE(c::sentinel_reduce_eligible(make_cfg(10u, 1u, false, false, 4096u), 32u));
    // Standalone FullMesh 7x1 flag (without kFlagFusedDispatchCombine32) splits 32 AIVs as 16S + 16R.
    REQUIRE(c::is_combine_fullmesh(kFlagCombineFullmesh7x1));
    REQUIRE(!c::is_fused_dc32(kFlagCombineFullmesh7x1));
    REQUIRE(c::groups(32u, kFlagCombineFullmesh7x1).send == kFusedCombineSendWorkers);
    REQUIRE(c::groups(32u, kFlagCombineFullmesh7x1).reduce == 16u);
    REQUIRE(c::groups(16u, kFlagCombineFullmesh7x1).send == 8u);

    // 2. End-to-end sentinel Reduce for (fp32, rms) x (shared=0,1), both standalone and 5-pool dynamic.
    for (bool fp32 : {false, true}) {
        for (bool rms : {false, true}) {
            if (!fp32 && !rms) continue;
            for (uint32_t sh : {0u, 1u}) {
                World world(2, 48, 6, sh, 16, 16, fp32, rms, 1024);
                for (auto& r : world.ranks) {
                    *signal_ptr(r->run.workspace_base, r->run.regions.w_end) = r->run.epoch;
                    for (auto& a : r->adapters) {
                        a->enable_simt_batch = true;
                        a->enable_sentinel = true;
                        a->enable_shared_atomic_y = true;  // must auto-disable for fp32/rms
                        a->aggregate_stop = true;
                        a->queue_capacity = 512u;
                    }
                    REQUIRE(r->adapters[0]->uses_sentinel_reduce());
                    REQUIRE(!r->adapters[0]->uses_shared_atomic_y());
                }
                world.finish();
                world.verify();
                for (const auto& r : world.ranks) {
                    for (uint32_t k = 0u; k < 2u; ++k)
                        REQUIRE(*signal_ptr(r->run.workspace_base, r->run.regions.c_return_ctrl, k) == 0u);
                }
            }
        }
    }

    // 3. Sentinel TopK=8 and TopK=10 (exercises sentinel_meta_max_tokens capping in dynamic mode)
    //    plus TopK=11 clean fallback to non-sentinel Reduce.
    for (uint32_t topk : {8u, 10u, 11u}) {
        World world(2, 96, topk, 1, 24, 32, topk == 10u, topk != 11u, 1024);
        const bool expect_sentinel = topk <= c::kSentinelMaxTopk;
        for (auto& r : world.ranks) {
            *signal_ptr(r->run.workspace_base, r->run.regions.w_end) = r->run.epoch;
            for (auto& a : r->adapters) {
                a->enable_simt_batch = true;
                a->enable_sentinel = true;
                a->aggregate_stop = true;
                a->queue_capacity = 1024u;
            }
            REQUIRE(r->adapters[0]->uses_sentinel_reduce() == expect_sentinel);
        }
        world.finish();
        world.verify();
        for (const auto& r : world.ranks) {
            for (uint32_t k = 0u; k < 2u; ++k) {
                const uint32_t ctrl = *signal_ptr(r->run.workspace_base, r->run.regions.c_return_ctrl, k);
                REQUIRE(ctrl == (expect_sentinel ? 0u : r->run.epoch));
            }
        }
    }
    // 4. Step C1 gating & protocol test: kFlagGmmDirectSharedAtomicY skips Shared
    //    block sends in Combine, publishes output_y_zero_ready_ptr, and gates S0 c_end on g_end.
    {
        auto cfg_c1 = make_cfg(6u, 1u, false, false, 5120u);
        cfg_c1.flags |= kFlagGmmDirectSharedAtomicY;
        REQUIRE(c::gmm_direct_shared_atomic_y(cfg_c1, 32u));
        auto cfg_fp32 = cfg_c1; cfg_fp32.output_is_fp32 = 1u;
        REQUIRE(!c::gmm_direct_shared_atomic_y(cfg_fp32, 32u));
        auto cfg_f0 = cfg_c1; cfg_f0.shape.num_shared_experts = 0u;
        REQUIRE(!c::gmm_direct_shared_atomic_y(cfg_f0, 32u));

        World world(2, 32, 6, 1, 16, 16, false, false, 1024);
        for (auto& r : world.ranks) {
            r->run.flags |= kFlagGmmDirectSharedAtomicY;
            *signal_ptr(r->run.workspace_base, r->run.regions.w_end) = r->run.epoch;
            for (auto& a : r->adapters) {
                a->enable_simt_batch = true;
                a->enable_sentinel = true;
                a->enable_shared_atomic_y = true;
                a->aggregate_stop = true;
            }
        }
        bool g_published[2]{false, false};
        for (uint32_t it = 0u; it < 2000u && !world.done(); ++it) {
            for (uint32_t rk = 0u; rk < 2u; ++rk) {
                auto& r = *world.ranks[rk];
                if (!g_published[rk] &&
                    *output_y_zero_ready_ptr(r.run.workspace_base, r.run.regions) == r.run.epoch) {
                    auto* y16 = reinterpret_cast<uint16_t*>(r.run.output_y);
                    for (uint32_t t = 0u; t < r.run.shape.num_tokens; ++t) {
                        for (uint32_t h = 0u; h < r.run.shape.hidden; ++h) {
                            const uint64_t idx = uint64_t{t} * r.run.shape.hidden + h;
                            y16[idx] = narrow(widen(y16[idx]) + .0625f);
                        }
                    }
                    *signal_ptr(r.run.workspace_base, r.run.regions.g_end) = r.run.epoch;
                    g_published[rk] = true;
                }
            }
            world.progress();
        }
        REQUIRE(world.done() && g_published[0] && g_published[1]);
        for (auto& r : world.ranks) {
            uint64_t sh_sends = 0u;
            for (auto& a : r->adapters) sh_sends += a->shared_atomic_sends;
            REQUIRE(sh_sends == 0u);
        }
        world.verify();
    }
}

int main() {
    test_partition_and_capacity(); std::puts("PASS partition and UB capacity");
    test_stage16d_fullmesh7x1(); std::puts("PASS Stage 16D FullMesh 7x1 bijection, UB plan, validation and row ownership");
    test_stage18_dual_path_atomic_y(); std::puts("PASS Stage 18 dual-path BF16 atomic-add to output_y (commutative bit-exact)");
    test_sentinel_fp32_rms_topk_gt6(); std::puts("PASS extended sentinel Reduce (FP32, RMSNorm, TopK 8/10, TopK 11 fallback, standalone FullMesh)");
    test_simt_batch_send(); std::puts("PASS SIMT batch send, URMA-first overlap, backpressure and bad-route fallback");
    test_stage14_32aiv_and_aggregation(); std::puts("PASS Stage 14 32-AIV (8+24), R0 AllRankReady, S0 PeerAbort and late Reduce helpers");
    test_stage15b_sentinel_reduce(); std::puts("PASS Stage 15B dual-bank 512B-start 2B in-place sentinel streaming Reduce");
    test_segment_mte(5120, 5); test_segment_mte(51200, 2); std::puts("PASS whole-row two to five-stage MTE, odd segments, reuse and empty drains");
    test_mixed_mte_and_exit_paths(); std::puts("PASS mixed MTE/URMA rows, backpressure, invalid row and stop during drain");
    test_stop_interval(); std::puts("PASS local/peer/pool stop cadence and unsent suffix after backpressure");
    test_push_resume(); std::puts("PASS PushState resumes, CQ-only retry and empty owners");
    test_rotating_probes_and_retirement(false);
    test_rotating_probes_and_retirement(true);
    std::puts("PASS lookahead, early and delayed CQ, pending capacity and slot reuse");
    test_stop_and_notify(); std::puts("PASS all Stop words, non-aligned rank counts and Ready burst retry");
    test_cq_budget(); std::puts("PASS bounded CQ progress and independent control budget");
    test_reduce_batches(); std::puts("PASS Reduce readiness, 4 and 8 token batches, tails and stop");
    test_mte_windows(); std::puts("PASS four-block MTE windows, partial tail, GDone stall, pressure and abort");
    test_token_prefetch(); std::puts("PASS gated two-stage token prefetch, partial batch, stop and fallbacks");
    test_route_planning(); std::puts("PASS bounded route planning, partial cache, spill, metadata gate and abort");
    test_final_gates(); std::puts("PASS F1 delayed Notify/Reduce/Ready/final-generation Free and late Abort");
    test_grouped_errors(); std::puts("PASS S6 clean epochs, competing errors, stale records and group tails");
    test_quiescent_send(); std::puts("PASS quiescent Send, final Free coordination, single-AIV Reduce and Abort");
    test_peer_channel_index(); std::puts("PASS per-Send peer indices, unified abort entry and constant-time lookup");
    test_udma_guards(); std::puts("PASS UDMA metadata, SQ/CQ, depth and remote EID guards");
    test_launch_validation(); std::puts("PASS C-specific registration, channel and workspace rejection checks");
    test_replay(); std::puts("PASS public-v2 delayed transport replay, single AIV, tails, EP64 and precision");
    test_completion_at_timeout_boundary(); std::puts("PASS CEnd completion at timeout boundary and observer exit");
    test_waits_and_failures(); std::puts("PASS GDone/RankReady waits and abort propagation with failed data queues");
    test_epoch_reuse_and_empty_routes(); std::puts("PASS epoch 7/9/7 reuse, empty/shared-only routes and FP32 TopK order");
}
