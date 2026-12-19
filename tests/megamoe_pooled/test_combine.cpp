// Copyright (c) 2026, DeepGEMM Ascend contributors.
// Integration replay of the production v2 progress engine. Delayed network
// reads keep referring to Z so an early Free/overwrite corrupts this test.
#include <deep_gemm/megamoe_pooled/combine/engine.hpp>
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
struct IO {
    World& world;
    Rank& rank;
    const RunConfig& run;
    uint32_t id;
    uint64_t issued = 0, retired = 0;
    uint32_t fault = 0, pending_control = 0;
    uint32_t writes = 0, notifications = 0, outputs = 0;
    IO(World& w, Rank& r, uint32_t worker);
    uint32_t load(const RegionEntry& r, uint64_t i = 0) const { return *signal_ptr(run.workspace_base, r, i); }
    void store(const RegionEntry& r, uint64_t i, uint32_t value) { *signal_ptr(run.workspace_base, r, i) = value; }
    uint32_t private_load(uint64_t i) const { return load(run.regions.c_private_progress, i); }
    void private_store(uint64_t i, uint32_t value) { store(run.regions.c_private_progress, i, value); }
    uint32_t nblocks() const { return load(run.regions.nblocks); }
    bool stopped() const;
    BlockDesc block(uint32_t s) const { return *block_desc_ptr(run.workspace_base + run.regions.block_desc.offset, s); }
    RowDesc row(uint32_t s, uint32_t m) const { return *row_desc_ptr(run.workspace_base, run.regions, s, m); }
    c::SlotTask* task_ptr(uint32_t s) const {
        const uint32_t workers = run.pool_map.pool_size[static_cast<uint32_t>(PoolId::kC)];
        const auto p = c::private_layout(run.shape.num_block_slots, workers);
        return region_ptr<c::SlotTask>(run.workspace_base, run.regions.c_private_progress,
            p.tasks + (uint64_t{s} * c::groups(workers).send + id) * sizeof(c::SlotTask));
    }
    c::SlotTask task(uint32_t s, uint32_t) const { return *task_ptr(s); }
    void set_task(uint32_t s, uint32_t, c::SlotTask value) { *task_ptr(s) = value; }
    ErrorRecord error(uint32_t worker) const;
    void record_error(const ErrorRecord& e);
    void publish_error(const ErrorRecord& e);
    void service() {}
    uint32_t transport_error() const { return fault; }
    bool completed(uint64_t goal) const { return retired >= goal; }
    bool drained() const { return issued == retired && !pending_control && !fault; }
    bool send(uint32_t s, uint32_t m, const RowDesc& row, bool shared, uint64_t& goal);
    bool notify(uint32_t peer, bool abort);
    uint32_t expect(uint32_t t) const { return region_ptr<uint32_t>(run.workspace_base, run.regions.expect_mask)[t]; }
    uint32_t mapping(uint32_t t, uint32_t p) const {
        return region_ptr<uint32_t>(run.workspace_base, run.regions.return_map)[uint64_t{t} * run.shape.num_topk + p];
    }
    bool reduce(uint32_t t, const uint32_t* ids, uint32_t count);
    void finish_reduce() {}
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
    bool route_late = false, fail_network = false, hold_dend = false;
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
            if (!route_late || tick > 80u) *signal_ptr(run.workspace_base, run.regions.route_ready) = run.epoch;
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

IO::IO(World& w, Rank& r, uint32_t worker) : world(w), rank(r), run(r.run), id(worker) {}
bool IO::stopped() const {
    if (load(run.regions.local_stop) == run.epoch) return true;
    for (uint32_t p = 0; p < kNumPools; ++p) if (load(run.regions.abort_slots, p) == run.epoch) return true;
    for (uint32_t r = 0; r < run.shape.num_ranks; ++r) if (load(run.regions.peer_abort, r) == run.epoch) return true;
    return false;
}
ErrorRecord IO::error(uint32_t worker) const { return rank.errors[worker]; }
void IO::record_error(const ErrorRecord& e) { if (!rank.errors[id].epoch) rank.errors[id] = e; }
void IO::publish_error(const ErrorRecord& e) {
    if (load(run.regions.abort_slots, 4) == run.epoch) return;
    *error_slot_ptr(run.workspace_base, run.regions, PoolId::kC) = ErrorSlot{e, {}};
    store(run.regions.abort_slots, 4, run.epoch); store(run.regions.local_stop, 0, run.epoch);
}
bool IO::send(uint32_t s, uint32_t m, const RowDesc& row, bool shared, uint64_t& goal) {
    const auto* source = region_ptr<uint8_t>(run.workspace_base, run.regions.z, z_tile_byte_offset(s, m, 0, run.shape.hidden));
    auto& dst = world.ranks[row.src_rank]->run;
    auto* target = region_ptr<uint8_t>(dst.workspace_base, shared ? dst.regions.shared_out : dst.regions.return_buf,
        uint64_t{shared ? row.token : row.return_id} * run.shape.hidden * 2u);
    if (row.src_rank == run.shape.rank) { std::memcpy(target, source, run.shape.hidden * 2u); goal = 0; }
    else {
        if (issued - retired >= 4u) return false;
        goal = ++issued;
        world.packets.push_back({this, goal, world.tick + 3u + id % 3u, run.shape.rank, row.src_rank,
            0u, source, target, run.shape.hidden * 2u});
    }
    ++writes;
    return true;
}
bool IO::notify(uint32_t peer, bool abort) {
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
    ++notifications;
    return true;
}
bool IO::reduce(uint32_t t, const uint32_t* ids, uint32_t count) {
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
    ShapeConfig s{1, 0, 1, 2, 1, 1, 32, 5120, 2304, 1, 0};
    const auto ub = c::ub_plan(s, true, true);
    REQUIRE(ub.ok && ub.q < s.hidden && ub.used <= deep_gemm::UBSizeBytes);
    REQUIRE(!c::ub_plan(s, true, true, 5120).ok);
    REQUIRE(c::ub_plan(s, true, true, 1024).ok);
    s.hidden = 65536; REQUIRE(!c::ub_plan(s, true, true).ok);
    uint32_t span = 0;
    REQUIRE(c::completion_span(14, 19, 2, 16, span) && span == 5u);
    REQUIRE(c::completion_span(UINT32_MAX - 2u, 2u, 1, 16, span) && span == 5u);
    REQUIRE(!c::completion_span(14, 16, 2, 16, span));
    REQUIRE(!c::completion_span(16, 16, 15, 16, span));
    REQUIRE(!c::completion_span(0, 17, 0, 16, span));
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
            ch.queue_depth = 16; ch.channel_handle = 128;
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

int main() {
    test_partition_and_capacity(); std::puts("PASS partition and UB capacity");
    test_launch_validation(); std::puts("PASS C-specific registration, channel and workspace rejection checks");
    test_replay(); std::puts("PASS public-v2 delayed transport replay, single AIV, tails, EP64 and precision");
    test_waits_and_failures(); std::puts("PASS GDone/RankReady waits and abort propagation with failed data queues");
    test_epoch_reuse_and_empty_routes(); std::puts("PASS epoch 7/9/7 reuse, empty/shared-only routes and FP32 TopK order");
}
