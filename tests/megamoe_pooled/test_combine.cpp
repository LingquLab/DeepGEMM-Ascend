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
        std::memcpy(reinterpret_cast<void*>(b.destination), b.data.data(), b.bytes);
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
    uint32_t piggyback_ready_bursts = 0, mte_ready_all_writes = 0;
    uint32_t wave_sends = 0, wave_mte_drains = 0;
    bool enable_simt_batch = false, enable_piggyback_ready = false, enable_wave_send = false;
    std::vector<std::pair<uintptr_t, uintptr_t>> deferred_mte;
    uint32_t deferred_mte_cursor = 0u;
    uint32_t wave_mte_begin[c::kNumWaves]{}, wave_mte_end[c::kNumWaves]{};
    std::vector<RowDesc> wave_row_cache_vec;
    bool supports_simt_batch() const { return enable_simt_batch; }
    bool supports_wave_send() const {
        const uint32_t n = run.pool_map.pool_size[static_cast<uint32_t>(PoolId::kC)];
        return enable_simt_batch && enable_piggyback_ready && enable_wave_send &&
               c::wave_reduce_enabled(run.shape, n);
    }
    uint64_t data_issued() const { return issued; }
    uint32_t ready_senders() const {
        const uint32_t n = run.pool_map.pool_size[static_cast<uint32_t>(PoolId::kC)];
        const uint32_t senders = c::groups(n).send;
        return (enable_piggyback_ready && senders > 1u && senders <= c::kMaxPiggybackSenders) ? senders : 1u;
    }
    uint32_t load_ready_word(uint32_t rank, uint32_t word) const {
        return signal_ptr(run.workspace_base, run.regions.c_return_ctrl, rank)[word];
    }
    void store_ready_word(uint32_t rank, uint32_t word, uint32_t value) {
        signal_ptr(run.workspace_base, run.regions.c_return_ctrl, rank)[word] = value;
    }
    bool poll_all_ready_fast(uint32_t, uint32_t, bool& ready_out) const {
        ready_out = false;
        return false;
    }
    bool post_piggyback_ready(uint32_t& cursor, uint32_t word_base = 0u);
    bool notify_mte_peer_all(uint32_t peer, uint32_t word_base = 0u);
    void prepare_wave_rows(const c::PreparedBlock* items, uint32_t count);
    int32_t send_wave(const c::PreparedBlock* items, uint32_t count, uint32_t wave,
                      uint32_t& urma_out, uint32_t& mte_out);
    void drain_mte_wave(uint32_t wave);
    bool mte_idle() const { return mte.idle() && deferred_mte_cursor >= deferred_mte.size(); }
    bool send_prepared_batch(const c::PreparedBlock* batch, uint32_t count,
                             uint64_t* block_goals, bool defer_mte = false);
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
    mutable uint32_t epoch_reads = 0, error_reads = 0;
    void record_error(const ErrorRecord& e);
    void publish_error(const ErrorRecord& e);
    uint32_t data_polls = 0, ready_flushes = 0, data_flushes = 0, staged = 0, stall_peer = kNone;
    bool urma_first = false;
    std::vector<uint32_t> send_order, notify_order;
    void service() { ++services; staged = 0; }
    bool fast_cq = false;
    void poll_data();
    void poll_data_tail() { poll_data(); }
    uint32_t staged_data() const { return staged; }
    bool uses_urma_first() const { return urma_first; }
    bool is_mte_peer(uint32_t peer) const;
    void flush_ready() { ++ready_flushes; }
    uint32_t transport_error() const { return fault; }
    bool completed(uint64_t goal) const { return retired >= goal; }
    bool drained() const { return mte_idle() && issued == retired && !pending_control && !fault; }
    uint32_t drain_counts[6]{};
    void drain_mte(c::DrainReason why) {
        REQUIRE(!mte_idle());
        ++drain_counts[static_cast<unsigned>(why)];
        if (deferred_mte_cursor < deferred_mte.size()) {
            const uint32_t begin = deferred_mte_cursor;
            const auto jobs = std::move(deferred_mte);
            deferred_mte.clear();
            deferred_mte_cursor = 0u;
            if (why != c::DrainReason::abort) {
                ++deferred_mte_flushes;
                for (size_t i = begin; i < jobs.size(); ++i) {
                    const auto& j = jobs[i];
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
    bool send(uint32_t s, uint32_t m, const RowDesc& row, bool shared, uint64_t& goal);
    bool notify(uint32_t peer, bool abort);
    uint32_t mask_reads = 0, map_reads = 0, meta_batches = 0, meta_begin = 0, meta_count = 0;
    bool meta_active = false;
    c::TokenPlan cache[c::kPlanCapacity]{};
    uint32_t plan_fences = 0;
    c::TokenPlan* plan_cache() { return cache; }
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
    uint32_t prefetches = 0, prefetch_stage_counter = 0, reduce_stage_counter = 0;
    uint32_t prefetched[2]{kNone, kNone}, max_prefetched = 0;
    std::vector<uint32_t> saved_ids[2];
    void prefetch(uint32_t stage, uint32_t token, const uint32_t* ids, uint32_t count) {
        REQUIRE(prefetched[stage] == kNone && stage == prefetch_stage_counter % 2u);
        REQUIRE(load(run.regions.route_ready) == run.epoch);
        const uint32_t senders = ready_senders();
        const uint32_t n = run.pool_map.pool_size[static_cast<uint32_t>(PoolId::kC)];
        const bool wave_mode = senders > 1u && c::wave_reduce_enabled(run.shape, n);
        const uint32_t stride = (run.shape.num_max_tokens_per_rank + c::kNumWaves - 1u) / c::kNumWaves;
        const uint32_t wb = wave_mode ? c::wave_ctrl_word_base(token / stride) : 0u;
        for (uint32_t k = 0; k < run.shape.num_ranks; ++k)
            for (uint32_t w = 0u; w < senders; ++w)
                REQUIRE(load_ready_word(k, wb + w) == run.epoch || load_ready_word(k, w) == run.epoch);
        prefetched[stage] = token;
        saved_ids[stage].assign(ids, ids + count);
        ++prefetches;
        ++prefetch_stage_counter;
        max_prefetched = std::max(max_prefetched, prefetches - outputs);
    }
    void finish_reduce() {
        prefetched[0] = prefetched[1] = kNone;
        // Mirrors Reducer::finish() resetting slice_index = 0 across Wave boundaries.
        prefetch_stage_counter = reduce_stage_counter = 0u;
    }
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
    bool route_late = false, fail_network = false, hold_dend = false, hold_route = false, peer_mte = false;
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

    void publish_snapshot() {
        for (auto& ptr : ranks) {
            auto& r = *ptr; const auto& run = r.run;
            REQUIRE(r.blocks.size() <= run.shape.num_block_slots);
            for (uint32_t b = 0u; b < r.blocks.size(); ++b) {
                const auto& rows = r.blocks[b];
                *block_desc_ptr(run.workspace_base + run.regions.block_desc.offset, b) =
                    {run.epoch, b, r.shared[b] ? 1u : 0u, r.shared[b] ? kNone : 0u,
                     r.shared[b] ? rows[0].token : 0u, static_cast<uint32_t>(rows.size())};
                for (uint32_t m = 0u; m < rows.size(); ++m) {
                    *row_desc_ptr(run.workspace_base, run.regions, b, m) = rows[m];
                    auto* z = region_ptr<uint16_t>(run.workspace_base, run.regions.z,
                        z_tile_byte_offset(b, m, 0, run.shape.hidden));
                    for (uint32_t h = 0u; h < run.shape.hidden; ++h)
                        z[h] = narrow(r.shared[b] ? .0625f : sample(rows[m].src_rank, rows[m].token, rows[m].topk_pos, h));
                }
                *signal_ptr(run.workspace_base, run.regions.plan_ready, b) = 1u;
                for (uint32_t j = 0u; j < run.shape.num_z_slices(); ++j)
                    *signal_ptr(run.workspace_base, run.regions.z_ready, z_ready_flat_idx(b, j, run.shape.num_z_slices())) = 1u;
                *signal_ptr(run.workspace_base, run.regions.g_done, b) = 1u;
            }
            r.published = static_cast<uint32_t>(r.blocks.size());
            *signal_ptr(run.workspace_base, run.regions.nblocks) = static_cast<uint32_t>(r.blocks.size());
            *signal_ptr(run.workspace_base, run.regions.d_end) = run.epoch;
            *signal_ptr(run.workspace_base, run.regions.route_ready) = run.epoch;
        }
    }

    void progress() {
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
        for (auto& r : ranks)
            for (uint32_t i = workers; i > 0u; --i) r->engines[i - 1u]->step();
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
            for (uint32_t k = 0; k < ranks.size(); ++k)
                REQUIRE(*signal_ptr(run.workspace_base, run.regions.c_return_ctrl, k) == run.epoch);
            for (uint32_t t = 0; t < run.shape.num_tokens; ++t) {
                std::vector<float> values(run.shape.hidden);
                long double squares = 0;
                const uint32_t mask = region_ptr<uint32_t>(run.workspace_base, run.regions.expect_mask)[t];
                for (uint32_t h = 0; h < run.shape.hidden; ++h) {
                    float sum = 0;
                    for (uint32_t k = 0; k < topk; ++k) if (mask & (uint32_t{1} << k)) {
                        const uint32_t u = region_ptr<uint32_t>(run.workspace_base, run.regions.return_map)[uint64_t{t} * topk + k];
                        const uint16_t actual = region_ptr<uint16_t>(run.workspace_base, run.regions.return_buf)[uint64_t{u} * run.shape.hidden + h];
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
bool IO::send(uint32_t s, uint32_t m, const RowDesc& row, bool shared, uint64_t& goal) {
    if (send_attempts++ == backpressure_at) return false;
    const auto* source = region_ptr<uint8_t>(run.workspace_base, run.regions.z, z_tile_byte_offset(s, m, 0, run.shape.hidden));
    auto& dst = world.ranks[row.src_rank]->run;
    auto* target = region_ptr<uint8_t>(dst.workspace_base, shared ? dst.regions.shared_out : dst.regions.return_buf,
        uint64_t{shared ? row.token : row.return_id} * run.shape.hidden * 2u);
    const bool mapped_mte = world.peer_mte && row.src_rank == (run.shape.rank + 1u) % run.shape.num_ranks;
    if (row.src_rank == run.shape.rank || mapped_mte) {
        if (run.pool_map.pool_size[static_cast<uint32_t>(PoolId::kC)] > 1u)
            mte.submit(reinterpret_cast<uintptr_t>(source), reinterpret_cast<uintptr_t>(target), run.shape.hidden * 2u);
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
                             uint64_t* block_goals, bool defer_mte) {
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
            const uint64_t off = uint64_t{shared ? row.token : row.return_id} * row_bytes;
            auto& dst = world.ranks[row.src_rank]->run;
            const auto& dst_region = shared ? dst.regions.shared_out : dst.regions.return_buf;
            if (!c::contains(run.regions.z.bytes, z_off, row_bytes) ||
                !c::contains(dst_region.bytes, off, row_bytes)) {
                ++simt_fallbacks;
                return false;
            }
            const auto* source = region_ptr<uint8_t>(run.workspace_base, run.regions.z, z_off);
            auto* target = region_ptr<uint8_t>(dst.workspace_base, dst_region, off);
            const bool mapped_mte = world.peer_mte && row.src_rank == (shape.rank + 1u) % shape.num_ranks;
            if (shared || row.src_rank == shape.rank || mapped_mte) {
                mte_items.push_back({reinterpret_cast<uintptr_t>(source), reinterpret_cast<uintptr_t>(target)});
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
        if (!abort && issued - retired >= 4u) return false;
        if (abort) ++pending_control;
        const uint64_t seq = abort ? 0u : ++issued;
        world.packets.push_back({this, seq, world.tick + 2u, run.shape.rank, peer, abort ? 2u : 1u,
            nullptr, reinterpret_cast<uint8_t*>(target), 4});
    }
    if (urma_first && !abort) notify_order.push_back(is_mte_peer(peer) ? 0u : 1u);
    ++notifications;
    return true;
}
bool IO::post_piggyback_ready(uint32_t& cursor, uint32_t word_base) {
    if (cursor >= run.shape.num_ranks) return true;
    uint32_t emitted = 0u;
    while (cursor < run.shape.num_ranks && emitted < c::kWqeBatch) {
        const uint32_t peer = cursor;
        if (peer != run.shape.rank && !is_mte_peer(peer)) {
            if (peer == stall_peer) { stall_peer = kNone; return false; }
            auto& dst = world.ranks[peer]->run;
            auto* target = signal_ptr(dst.workspace_base, dst.regions.c_return_ctrl, run.shape.rank) +
                           word_base + id;
            const uint64_t seq = ++issued;
            world.packets.push_back({this, seq, world.tick + 2u, run.shape.rank, peer, 1u,
                nullptr, reinterpret_cast<uint8_t*>(target), 4u});
            ++emitted;
            ++notifications;
        }
        ++cursor;
    }
    if (emitted) ++piggyback_ready_bursts;
    return cursor >= run.shape.num_ranks;
}
bool IO::notify_mte_peer_all(uint32_t peer, uint32_t word_base) {
    if (peer == run.shape.rank) return true;
    auto& dst = world.ranks[peer]->run;
    auto* target = signal_ptr(dst.workspace_base, dst.regions.c_return_ctrl, run.shape.rank) + word_base;
    const uint32_t senders = ready_senders();
    for (uint32_t w = 0u; w < senders; ++w) target[w] = run.epoch;
    ++mte_ready_all_writes;
    ++notifications;
    return true;
}
void IO::prepare_wave_rows(const c::PreparedBlock* items, uint32_t count) {
    wave_row_cache_vec.clear();
    for (uint32_t k = 0u; k < count; ++k) {
        for (uint32_t m = items[k].begin; m < items[k].end; ++m)
            wave_row_cache_vec.push_back(*row_desc_ptr(run.workspace_base, run.regions, items[k].slot, m));
    }
    ++row_batches;
}
int32_t IO::send_wave(const c::PreparedBlock* items, uint32_t count, uint32_t wave,
                      uint32_t& urma_out, uint32_t& mte_out) {
    urma_out = mte_out = 0u;
    if (!supports_wave_send() || !count || count > c::kMaxWaveBlocks) return -1;
    const auto& shape = run.shape;
    const uint32_t row_bytes = shape.hidden * 2u;
    const uint64_t max_return_id = uint64_t{shape.num_topk} * shape.num_max_tokens_per_rank;
    const uint32_t stride = (shape.num_max_tokens_per_rank + c::kNumWaves - 1u) / c::kNumWaves;
    const uint32_t w_lo = wave * stride, w_hi = w_lo + stride;
    struct Item { uint32_t dst_rank; const uint8_t* src; uint8_t* dst; };
    std::vector<Item> urma_items;
    std::vector<std::pair<uintptr_t, uintptr_t>> mte_items;
    size_t idx = 0u;
    for (uint32_t k = 0u; k < count; ++k) {
        for (uint32_t m = items[k].begin; m < items[k].end; ++m, ++idx) {
            const auto& r = wave_row_cache_vec[idx];
            const bool in_wave = r.token >= w_lo && r.token < w_hi;
            if (in_wave || wave == 0u) {
                const bool bad = r.src_rank >= shape.num_ranks || r.token >= shape.num_max_tokens_per_rank ||
                    (r.src_rank == shape.rank && r.token >= shape.num_tokens) ||
                    r.topk_pos >= shape.num_topk || r.return_id >= max_return_id;
                if (bad) return -1;
                if (in_wave) {
                    const auto* src = region_ptr<uint8_t>(run.workspace_base, run.regions.z,
                        z_tile_byte_offset(items[k].slot, m, 0, shape.hidden));
                    auto& dst_run = world.ranks[r.src_rank]->run;
                    auto* dst = region_ptr<uint8_t>(dst_run.workspace_base, dst_run.regions.return_buf,
                        uint64_t{r.return_id} * row_bytes);
                    if (is_mte_peer(r.src_rank))
                        mte_items.emplace_back(reinterpret_cast<uintptr_t>(src), reinterpret_cast<uintptr_t>(dst));
                    else
                        urma_items.push_back({r.src_rank, src, dst});
                }
            }
        }
    }
    uint32_t cross_peers = 0u;
    for (uint32_t p = 0u; p < shape.num_ranks; ++p)
        if (p != shape.rank && !is_mte_peer(p)) ++cross_peers;
    if (cross_peers > c::kWaveMaxReadyWqes) return -1;
    if (urma_items.size() > c::kWaveMaxWqes ||
        deferred_mte.size() + mte_items.size() > c::kMaxDeferredMteJobs) return -1;
    if (issued - retired + urma_items.size() + cross_peers > queue_capacity) return 0;
    if (staged) flush_data(1u);
    for (const auto& u : urma_items) {
        const uint64_t seq = ++issued;
        world.packets.push_back({this, seq, world.tick + 3u + wave * 4u + id % 3u, shape.rank, u.dst_rank,
            0u, u.src, u.dst, row_bytes});
    }
    const uint32_t wb = c::wave_ctrl_word_base(wave);
    for (uint32_t p = 0u; p < shape.num_ranks; ++p) {
        if (p == shape.rank || is_mte_peer(p)) continue;
        auto& dst_run = world.ranks[p]->run;
        auto* target = signal_ptr(dst_run.workspace_base, dst_run.regions.c_return_ctrl, shape.rank) + wb + id;
        const uint64_t seq = ++issued;
        world.packets.push_back({this, seq, world.tick + 3u + wave * 4u + id % 3u, shape.rank, p,
            1u, nullptr, reinterpret_cast<uint8_t*>(target), 4u});
        ++notifications;
    }
    if (!urma_items.empty() || cross_peers) ++data_flushes;
    wave_mte_begin[wave] = static_cast<uint32_t>(deferred_mte.size());
    for (const auto& m : mte_items) deferred_mte.push_back(m);
    wave_mte_end[wave] = static_cast<uint32_t>(deferred_mte.size());
    urma_out = static_cast<uint32_t>(urma_items.size());
    mte_out = static_cast<uint32_t>(mte_items.size());
    send_attempts += urma_out + mte_out;
    writes += urma_out + mte_out;
    ++wave_sends;
    return 1;
}
void IO::drain_mte_wave(uint32_t wave) {
    const uint32_t begin = wave_mte_begin[wave];
    const uint32_t end = wave_mte_end[wave];
    for (uint32_t i = begin; i < end; ++i) {
        const auto& j = deferred_mte[i];
        mte.submit(j.first, j.second, run.shape.hidden * 2u);
    }
    if (end > deferred_mte_cursor) deferred_mte_cursor = end;
    if (deferred_mte_cursor >= deferred_mte.size()) {
        deferred_mte.clear();
        deferred_mte_cursor = 0u;
    }
    mte.drain();
    ++wave_mte_drains;
}
bool IO::reduce(uint32_t t, const uint32_t* ids, uint32_t count) {
    if (prefetches) {
        const uint32_t stage = reduce_stage_counter % 2u;
        REQUIRE(prefetched[stage] == t && saved_ids[stage] == std::vector<uint32_t>(ids, ids + count));
        prefetched[stage] = kNone;
        ++reduce_stage_counter;
    }
    std::vector<float> values(run.shape.hidden);
    float squares[64]{};
    const auto ub = c::ub_plan(run.shape, run.output_is_fp32, run.enable_rms_norm);
    REQUIRE(ub.ok);
    for (uint32_t base = 0; base < run.shape.hidden; base += ub.q) {
        for (uint32_t h = base; h < std::min(base + ub.q, run.shape.hidden); ++h) {
            float value = 0;
            for (uint32_t k = 0; k < count; ++k)
                value += widen(region_ptr<uint16_t>(run.workspace_base, run.regions.return_buf)[uint64_t{ids[k]} * run.shape.hidden + h]);
            if (run.shape.num_shared_experts)
                value += widen(region_ptr<uint16_t>(run.workspace_base, run.regions.shared_out)[uint64_t{t} * run.shape.hidden + h]);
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
    // Verify Stage 9A 16-AIV equal contiguous reduce_range() partitions [0, num_tokens)
    // with zero overlap/gaps across ALL workers (including S0).
    for (uint32_t n : {1u, 2u, 3u, 4u, 6u, 16u})
        for (uint32_t tokens : {0u, 1u, 7u, 8u, 9u, 39u, 256u, 1024u}) {
            std::vector<uint32_t> seen(tokens, 0u);
            for (uint32_t id = 0; id < n; ++id) {
                const auto r = c::reduce_range(id, n, tokens);
                REQUIRE(c::reduce_slot(id, n) != kNone);
                uint32_t cnt = 0;
                for (uint32_t t = r.begin; t < r.end; t += r.stride) {
                    REQUIRE(t < tokens);
                    ++seen[t]; ++cnt;
                }
                REQUIRE(cnt == r.count());
            }
            for (uint32_t t = 0; t < tokens; ++t) REQUIRE(seen[t] == 1u);
        }
    // On EP32 BS1024 16-AIV (equal 1:1 contiguous slices): all 16 AIVs
    // (8 dedicated reducers + 8 collaborative Send workers S0..S7) take 64 tokens each.
    REQUIRE(c::reduce_workers(16u) == 16u && c::reduce_range(0u, 16u, 1024u).count() == 64u);
    REQUIRE(c::reduce_range(8u, 16u, 1024u).count() == 64u && c::reduce_range(1u, 16u, 1024u).count() == 64u);
    REQUIRE(c::reduce_range(8u, 16u, 1024u).stride == 1u && c::reduce_range(0u, 16u, 1024u).stride == 1u);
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
            ep16.wave == ep16.deferred_mte + c::kDeferredMteBytes &&
            ep16.used == ep16.wave + c::kWaveWorkspaceBytes);
    auto ep256 = c::send_ub_plan(5120, kMaxRanks);
    REQUIRE(ep256.simt == ep256.peers + kMaxRanks * 64u &&
            ep256.deferred_mte == ep256.simt + c::kSimtWorkspaceBytes &&
            ep256.wave == ep256.deferred_mte + c::kDeferredMteBytes &&
            ep256.used == ep256.wave + c::kWaveWorkspaceBytes);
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
        const uint32_t tokens = workers == 1u ? owned : owned * 2u;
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
        World world(1, 82, 1, 0, 1, 2);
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
            // All 4 AIVs (including S0) collaboratively reduce their contiguous slices.
            REQUIRE(rank.adapters[0]->outputs == c::reduce_range(0u, 4u, 39u).count() &&
                    rank.adapters[1]->outputs == collab_owned);
            REQUIRE(rank.engines[1]->planned == (pipeline ? collab_owned : 0u));
        }
    }
    // P2: continuous prefetch across kReduceTokensPerStep boundary and clean
    // drain when a full Stop triggers right at the batch boundary.
    if (c::ub_plan(ShapeConfig{1, 0, 1, 0, 1, 1, 6, 5120, 512, 1, 0}, false, false).q == 5120) {
        for (bool stop_at_boundary : {false, true}) {
            const uint32_t owned = c::kReduceTokensPerStep + 5u;
            const uint32_t tokens = owned * 2u;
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
                REQUIRE(rank.adapters[0]->outputs == owned);
            }
        }
    }
}

static void test_route_planning() {
    if (c::ub_plan(ShapeConfig{1, 0, 2, 0, 1, 1, 6, 5120, 512, 1, 0}, false, false).q != 5120) return;
    // Hold the last notification. Release it immediately, halfway through
    // a batch, or after exhausting the bounded plan cache.
    for (uint32_t polls : {0u, 1u, c::kPlanCapacity / c::kPlansPerPoll + 2u}) {
        const uint32_t owned = polls > 1u ? c::kPlanCapacity + 5u : 13u;
        const uint32_t tokens = owned * 2u;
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
        for (unsigned i = 8; i < 16; ++i) {
            const auto& io = *rank.adapters[i];
            const uint32_t expected = c::reduce_range(i, 16u, 256u).count();
            REQUIRE(io.mask_reads == expected && io.outputs == expected && io.plan_fences == 1u);
        }
        for (unsigned i = 0; i < 8; ++i) {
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
        e.data_done = e.all_data_done = e.notified = e.releases_done = e.reduced = true;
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
        e.data_done = e.all_data_done = e.notified = e.releases_done = e.reduced = true;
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
    REQUIRE(p.peer_channels >= p.tasks + uint64_t{run.shape.num_block_slots} * g.send * sizeof(c::SlotTask));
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
    run.wsf_l1 = run.wsf_l2 = 128u;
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
    for (uint32_t p = 0; p < 3; ++p) {
        region_ptr<uint32_t>(rank.run.workspace_base, rank.run.regions.return_map)[p] = 2u - p;
        auto* data = region_ptr<uint16_t>(rank.run.workspace_base, rank.run.regions.return_buf) + (2u - p) * 1024u;
        std::fill(data, data + 1024, narrow(values[p]));
    }
    order.finish();
    REQUIRE(reinterpret_cast<float*>(rank.y.data())[0] == 0.f);
    World rounding(1, 1, 2, 0, 1, 1, false, true);
    auto& round_rank = *rounding.ranks[0];
    round_rank.blocks.clear(); round_rank.shared.clear();
    region_ptr<uint32_t>(round_rank.run.workspace_base, round_rank.run.regions.expect_mask)[0] = 3;
    for (uint32_t p = 0; p < 2; ++p) {
        region_ptr<uint32_t>(round_rank.run.workspace_base, round_rank.run.regions.return_map)[p] = p;
        auto* data = region_ptr<uint16_t>(round_rank.run.workspace_base, round_rank.run.regions.return_buf) + p * 1024u;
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
    // 1. Full 8-rank multi-block mixed URMA/MTE + shared-expert replay with SIMT batch path enabled.
    {
        World world(8, 32, 3, 1, 24, 6);
        world.peer_mte = true;
        for (auto& rank : world.ranks)
            for (auto& io : rank->adapters) {
                io->enable_simt_batch = true;
                io->queue_capacity = 512;
            }
        world.finish();
        world.verify();
        uint32_t total_simt = 0, total_defer = 0;
        for (auto& rank : world.ranks)
            for (uint32_t i = 0; i < c::groups(6).send; ++i) {
                total_simt += rank->adapters[i]->simt_batches;
                total_defer += rank->adapters[i]->deferred_mte_flushes;
            }
        REQUIRE(total_simt > 0u && total_defer > 0u);
    }
    // 2. Odd segments + ring-reuse window drain + backpressure fallback to scalar.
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
    // 3. Invalid route inside a multi-block batch must cleanly fall back to scalar
    //    and publish exact kInvalidParamOrRoute without corrupting completion state.
    {
        World world(4, 160, 3, 0, 16, 4);
        auto& r = *world.ranks[0];
        for (auto& io : r.adapters) { io->enable_simt_batch = true; io->queue_capacity = 256; }
        REQUIRE(r.blocks.size() >= 3u && !r.blocks[2].empty());
        r.blocks[2][0].return_id = 999999u;
        for (uint32_t step = 0; step < 60; ++step) world.progress();
        REQUIRE(r.adapters[0]->stopped());
        REQUIRE(error_slot_ptr(r.run.workspace_base, r.run.regions, PoolId::kC)->record.code ==
                static_cast<uint32_t>(ErrorCode::kInvalidParamOrRoute));
    }
}

static void test_piggyback_ready() {
    // 1. 16-rank, 16-AIV (8+8) multi-node mixed URMA/MTE replay with Per-sender
    //    Piggyback Ready + SIMT batch + deferred MTE + all-16-AIV Reduce (including S0).
    {
        World world(16, 64, 6, 0, 24, 16, false, false, 5120);
        world.peer_mte = true;
        for (auto& rank : world.ranks)
            for (auto& io : rank->adapters) {
                io->enable_simt_batch = true;
                io->enable_piggyback_ready = true;
                io->queue_capacity = 512;
            }
        world.finish();
        world.verify();
        uint32_t bursts = 0u, mte_all = 0u;
        for (const auto& rank : world.ranks) {
            for (uint32_t w = 0u; w < 8u; ++w) {
                bursts += rank->adapters[w]->piggyback_ready_bursts;
                mte_all += rank->adapters[w]->mte_ready_all_writes;
            }
            for (uint32_t w = 0u; w < 16u; ++w)
                REQUIRE(rank->adapters[w]->outputs == c::reduce_range(w, 16u, rank->run.shape.num_tokens).count());
            for (uint32_t peer = 0u; peer < 16u; ++peer)
                for (uint32_t w = 0u; w < 8u; ++w)
                    REQUIRE(rank->adapters[0]->load_ready_word(peer, w) == rank->run.epoch);
        }
        REQUIRE(bursts == 16u * 8u && mte_all == 16u);
    }
    // 2. Multi-epoch reuse (7 -> 9 -> 7) with held Ready and Piggyback Ready.
    {
        World world(8, 32, 3, 0, 16, 8);
        world.peer_mte = true;
        for (uint32_t epoch : {7u, 9u, 7u}) {
            for (auto& rank : world.ranks) {
                rank->run.last_used_epoch = rank->run.epoch;
                rank->run.epoch = epoch;
                rank->published = 0;
                rank->engines.clear(); rank->adapters.clear();
                std::fill(rank->errors.begin(), rank->errors.end(), ErrorRecord{});
                std::fill(rank->ready_at.begin(), rank->ready_at.end(), 0u);
                zero_local_signals_host(reinterpret_cast<void*>(rank->run.workspace_base), rank->run.regions);
                c::initialize_host_workspace(rank->run, reinterpret_cast<void*>(rank->run.workspace_base));
                for (uint32_t i = 0; i < world.workers; ++i) {
                    rank->adapters.push_back(std::make_unique<IO>(world, *rank, i));
                    rank->adapters.back()->enable_simt_batch = true;
                    rank->adapters.back()->enable_piggyback_ready = true;
                    rank->adapters.back()->queue_capacity = 512;
                    rank->engines.push_back(std::make_unique<c::Engine<IO>>(*rank->adapters.back(), i, world.workers));
                }
            }
            world.hold_ready = 3u;
            for (uint32_t step = 0u; step < 30u; ++step) world.progress();
            REQUIRE(!world.done());
            world.hold_ready = kNone;
            world.finish();
            world.verify();
        }
    }
    // 3. Peer abort during Piggyback Ready must drain/stop cleanly without c_end.
    {
        World world(8, 32, 3, 0, 16, 8);
        world.peer_mte = true;
        for (auto& rank : world.ranks)
            for (auto& io : rank->adapters) {
                io->enable_simt_batch = true;
                io->enable_piggyback_ready = true;
                io->queue_capacity = 512;
            }
        world.hold_ready = 1u;
        for (uint32_t step = 0u; step < 15u; ++step) world.progress();
        *signal_ptr(world.ranks[0]->run.workspace_base, world.ranks[0]->run.regions.local_stop) = world.ranks[0]->run.epoch;
        for (uint32_t step = 0u; step < 120u; ++step) world.progress();
        for (const auto& rank : world.ranks)
            REQUIRE(rank->adapters[0]->stopped() && !*signal_ptr(rank->run.workspace_base, rank->run.regions.c_end));
    }
}

static void test_wave_streaming_overlap() {
    // 1. Verify wave_reduce_range() partitions [0, num_tokens) cleanly with zero
    //    overlap/gaps across all (wave, worker) pairs for arbitrary shapes.
    for (uint32_t n : {4u, 8u, 16u})
        for (uint32_t max_t : {64u, 128u, 1024u})
            for (uint32_t num_t : {0u, 1u, 37u, max_t / 2u, max_t}) {
                std::vector<uint32_t> seen(num_t, 0u);
                for (uint32_t w = 0u; w < c::kNumWaves; ++w)
                    for (uint32_t id = 0u; id < n; ++id) {
                        const auto r = c::wave_reduce_range(id, n, num_t, max_t, w);
                        for (uint32_t t = r.begin; t < r.end; ++t) {
                            REQUIRE(t < num_t);
                            ++seen[t];
                        }
                    }
                for (uint32_t t = 0u; t < num_t; ++t) REQUIRE(seen[t] == 1u);
            }

    // 2. 16-rank, 16-AIV (8+8) 4-Wave streaming overlap: assert Wave 0 tokens are
    //    already reduced BEFORE Wave 3 (final) Ready arrives, and full output is bit-exact.
    {
        World world(16, 128, 6, 0, 32, 16, false, false, 5120);
        world.peer_mte = true;
        world.publish_snapshot();
        for (auto& rank : world.ranks) {
            rank->engines.clear();
            for (uint32_t i = 0u; i < world.workers; ++i) {
                auto& io = rank->adapters[i];
                io->enable_simt_batch = true;
                io->enable_piggyback_ready = true;
                io->enable_wave_send = true;
                io->queue_capacity = 2048;
                rank->engines.push_back(std::make_unique<c::Engine<IO>>(*io, i, world.workers));
            }
        }
        bool saw_early_wave_reduce = false;
        for (uint32_t step = 0u; step < 20000u && !world.done(); ++step) {
            world.progress();
            const auto& r0 = *world.ranks[0];
            bool all_final = true;
            for (uint32_t peer = 0u; peer < 16u; ++peer)
                if (r0.adapters[8]->load_ready_word(peer, 0u) != r0.run.epoch) all_final = false;
            if (!all_final && r0.adapters[8]->outputs > 0u) saw_early_wave_reduce = true;
        }
        REQUIRE(world.done() && world.packets.empty());
        REQUIRE(saw_early_wave_reduce);
        world.verify();
        uint32_t total_wave_sends = 0u, total_wave_mte = 0u;
        for (const auto& rank : world.ranks) {
            for (uint32_t w = 0u; w < 8u; ++w) {
                total_wave_sends += rank->adapters[w]->wave_sends;
                total_wave_mte += rank->adapters[w]->wave_mte_drains;
            }
            for (uint32_t w = 0u; w < 16u; ++w)
                REQUIRE(rank->adapters[w]->outputs == c::reduce_total_tokens(w, 16u, rank->run.shape));
        }
        REQUIRE(total_wave_sends == 16u * 8u * c::kNumWaves);
        REQUIRE(total_wave_mte == 16u * 8u * c::kNumWaves);
    }

    // 3. Mixed 4-Wave + 1-Wave fallback ranks (rank 0 disables wave send, ranks 1..7
    //    run 4-Wave) must never deadlock and must produce bit-exact outputs.
    {
        World world(8, 64, 6, 0, 24, 8, false, false, 5120);
        world.peer_mte = true;
        world.publish_snapshot();
        for (uint32_t r = 0u; r < 8u; ++r) {
            world.ranks[r]->engines.clear();
            for (uint32_t i = 0u; i < world.workers; ++i) {
                auto& io = world.ranks[r]->adapters[i];
                io->enable_simt_batch = true;
                io->enable_piggyback_ready = true;
                io->enable_wave_send = (r != 0u);
                io->queue_capacity = 1024;
                world.ranks[r]->engines.push_back(std::make_unique<c::Engine<IO>>(*io, i, world.workers));
            }
        }
        world.finish();
        world.verify();
        REQUIRE(world.ranks[0]->adapters[0]->wave_sends == 0u);
        REQUIRE(world.ranks[1]->adapters[0]->wave_sends == c::kNumWaves);
    }

    // 4. Bad route in a late wave is caught on Wave 0 before emitting any WQE and
    //    falls back cleanly to report exact kInvalidParamOrRoute.
    {
        World world(8, 64, 6, 0, 24, 8, false, false, 5120);
        world.peer_mte = true;
        for (auto& rank : world.ranks) {
            rank->engines.clear();
            for (uint32_t i = 0u; i < world.workers; ++i) {
                auto& io = rank->adapters[i];
                io->enable_simt_batch = true;
                io->enable_piggyback_ready = true;
                io->enable_wave_send = true;
                io->queue_capacity = 1024;
                rank->engines.push_back(std::make_unique<c::Engine<IO>>(*io, i, world.workers));
            }
        }
        auto& r = *world.ranks[0];
        REQUIRE(!r.blocks.empty() && !r.blocks.back().empty());
        r.blocks.back().back().return_id = 999999u;
        world.publish_snapshot();
        for (uint32_t step = 0u; step < 80u; ++step) world.progress();
        REQUIRE(r.adapters[0]->stopped());
        REQUIRE(error_slot_ptr(r.run.workspace_base, r.run.regions, PoolId::kC)->record.code ==
                static_cast<uint32_t>(ErrorCode::kInvalidParamOrRoute));
    }

    // 5. Multi-epoch reuse (7 -> 9 -> 7) in 4-Wave streaming mode.
    {
        World world(8, 64, 6, 0, 24, 8, false, false, 5120);
        world.peer_mte = true;
        for (uint32_t epoch : {7u, 9u, 7u}) {
            for (auto& rank : world.ranks) {
                rank->run.last_used_epoch = rank->run.epoch;
                rank->run.epoch = epoch;
                rank->published = 0;
                rank->engines.clear(); rank->adapters.clear();
                std::fill(rank->errors.begin(), rank->errors.end(), ErrorRecord{});
                std::fill(rank->ready_at.begin(), rank->ready_at.end(), 0u);
                zero_local_signals_host(reinterpret_cast<void*>(rank->run.workspace_base), rank->run.regions);
                c::initialize_host_workspace(rank->run, reinterpret_cast<void*>(rank->run.workspace_base));
                for (uint32_t i = 0; i < world.workers; ++i) {
                    rank->adapters.push_back(std::make_unique<IO>(world, *rank, i));
                    rank->adapters.back()->enable_simt_batch = true;
                    rank->adapters.back()->enable_piggyback_ready = true;
                    rank->adapters.back()->enable_wave_send = true;
                    rank->adapters.back()->queue_capacity = 1024;
                    rank->engines.push_back(std::make_unique<c::Engine<IO>>(*rank->adapters.back(), i, world.workers));
                }
            }
            world.publish_snapshot();
            world.finish();
            world.verify();
        }
    }

    // 6. Live streaming D->G->C arrival (d_end not set at t=0): cleanly falls back
    //    to 1-Wave Piggyback Ready without deadlocking Wave Reduce.
    {
        World world(8, 64, 6, 0, 24, 8, false, false, 5120);
        world.peer_mte = true;
        for (auto& rank : world.ranks) {
            rank->engines.clear();
            for (uint32_t i = 0u; i < world.workers; ++i) {
                auto& io = rank->adapters[i];
                io->enable_simt_batch = true;
                io->enable_piggyback_ready = true;
                io->enable_wave_send = true;
                io->queue_capacity = 1024;
                rank->engines.push_back(std::make_unique<c::Engine<IO>>(*io, i, world.workers));
            }
        }
        world.finish();
        world.verify();
        REQUIRE(world.ranks[0]->adapters[0]->wave_sends == 0u);
    }

    // 7. Odd-token-per-wave pipelined 4-Wave Reduce (hidden=5120, tokens=68 ->
    //    stride=17, slot 0 receives 3 odd tokens per wave across all 4 waves),
    //    verifying ping-pong stage parity resets cleanly at every Wave boundary.
    {
        World world(8, 68, 6, 0, 24, 8, false, false, 5120);
        world.peer_mte = true;
        world.publish_snapshot();
        for (auto& rank : world.ranks) {
            rank->engines.clear();
            for (uint32_t i = 0u; i < world.workers; ++i) {
                auto& io = rank->adapters[i];
                io->enable_simt_batch = true;
                io->enable_piggyback_ready = true;
                io->enable_wave_send = true;
                io->queue_capacity = 1024;
                rank->engines.push_back(std::make_unique<c::Engine<IO>>(*io, i, world.workers));
            }
        }
        const auto w0 = c::wave_reduce_range(4u, 8u, 68u, 68u, 0u);
        REQUIRE(w0.count() == 3u);
        world.finish();
        world.verify();
        REQUIRE(world.ranks[0]->adapters[4]->prefetches == 12u);
        REQUIRE(world.ranks[0]->adapters[4]->outputs == 12u);
    }
}

int main() {
    test_partition_and_capacity(); std::puts("PASS partition and UB capacity");
    test_simt_batch_send(); std::puts("PASS SIMT batch send, URMA-first overlap, backpressure and bad-route fallback");
    test_piggyback_ready(); std::puts("PASS per-sender Piggyback Ready, 16-AIV Reduce, epoch reuse and abort");
    test_wave_streaming_overlap(); std::puts("PASS 4-Wave token streaming overlap, mixed fallback, bad-route and epoch reuse");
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
