#pragma once

// Copyright (c) 2026, DeepGEMM Ascend contributors.
// C-only multi-host fixtures and reference checks over the public pooled ABI.
// D/G snapshots are preloaded; all workspace access here uses a Host image.
#include <deep_gemm/megamoe_pooled/combine/config.hpp>
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace pooled_combine_test {
namespace p = deep_gemm::megamoe_pooled;
namespace c = p::combine;
inline constexpr uint32_t kLocalRanks = 8;

inline void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

// One Runtime owns a single communicator, registration and immutable
// descriptor allocation. Only epoch and payload contents rotate in place.
using PeerTableKey = std::array<uint64_t, 13>;
inline PeerTableKey peer_table_key(const p::RunConfig& r) {
    return {r.comm_channels_ptr, r.num_comm_channels, r.workspace_base,
        r.workspace_bytes, r.regions.z.offset, r.regions.z.bytes, r.regions.return_buf.offset,
        r.regions.return_buf.bytes, r.shape.rank, r.shape.num_ranks, r.shape.hidden,
        r.pool_map.pool_size[static_cast<uint32_t>(p::PoolId::kC)], r.shape.num_block_slots};
}

// TileXR shared queues can all have wqn/cqn == 0. Descriptor IDs are
// canonical Host labels for actual backing memory, not those hardware fields.
struct QueueBacking {
    // Buffer, producer, consumer, doorbell, completion count, atomic scratch.
    std::array<uint64_t, 6> addresses;
    std::array<uint32_t, 6> attributes;
    bool operator==(const QueueBacking&) const = default;
};

struct QueueIdentities {
    std::vector<QueueBacking> queues;
    uint32_t identify(const QueueBacking& backing) {
        require(backing.addresses[0] != 0, "missing physical queue backing");
        for (uint32_t i = 0; i < queues.size(); ++i) {
            const auto& existing = queues[i];
            if (backing.addresses[0] == existing.addresses[0]) {
                require(backing == existing, "inconsistent physical queue alias");
                return i + 1u;
            }
            for (auto address : backing.addresses) for (auto prior : existing.addresses)
                require(!address || !prior || address != prior, "distinct queues share control memory");
        }
        queues.push_back(backing);
        return static_cast<uint32_t>(queues.size());
    }
};

struct Options {
    uint32_t nnodes = 1, node_rank = 0, local_rank = 0;
    uint32_t master_port = 29600, domain = 0, tokens = 8, topk = 6, hidden = 5120;
    uint32_t local_experts = 1;
    uint32_t shared = 0, aivs = 16, iterations = 2, timeout = 180;
    uint32_t warmup = 0, clock_align = 1, lead_us = 200000;
    // Intra-node transport mode:
    //   "auto" (default): FullMesh 7x1 URMA when nnodes >= 2 && aivs >= 32, else CLOS URMA
    //   "mesh" / "2":     FullMesh 7x1 URMA (requires nnodes >= 2 && aivs >= 32)
    //   "clos" / "1":     CLOS URMA over shared 32-QP domain
    //   "mte"  / "0":     intra-node IPC MTE
    std::string intra_urma = "auto";
    bool align_each = true;
    bool align_before(uint32_t iteration) const {
        return clock_align && iteration >= warmup && (align_each || iteration == warmup);
    }
    bool fp32 = false, rms = false;
    std::string master_addr = "127.0.0.1", binary, qp_ports = "auto";
    uint32_t world() const { return nnodes * kLocalRanks; }
    uint32_t rank() const { return node_rank * kLocalRanks + local_rank; }
    uint32_t effective_intra_urma() const {
        if (intra_urma == "0" || intra_urma == "mte") return 0u;
        if (intra_urma == "1" || intra_urma == "clos") return 1u;
        if (intra_urma == "2" || intra_urma == "mesh") return 2u;
        return (nnodes >= 2u && aivs >= p::kFusedDispatchCombinePoolSize) ? 2u : 1u;
    }
    bool uses_intra_urma() const { return effective_intra_urma() != 0u; }
    bool uses_fullmesh() const { return effective_intra_urma() == 2u; }
    uint32_t combine_flags() const { return uses_fullmesh() ? p::kFlagCombineFullmesh7x1 : 0u; }
    bool uses_mixed_ports() const {
        return qp_ports == "auto" && world() >= 32u && c::groups(aivs, combine_flags()).send >= 4u;
    }
    uint32_t two_port_workers() const {
        return uses_mixed_ports() ? c::groups(aivs, combine_flags()).send / 4u : 0u;
    }
    uint32_t six_port_workers() const {
        return c::groups(aivs, combine_flags()).send - two_port_workers();
    }
    void validate() const {
        require(nnodes >= 1 && nnodes <= p::kMaxRanks / kLocalRanks, "nnodes must be 1..32");
        require(node_rank < nnodes && local_rank < kLocalRanks, "invalid node/local rank");
        require(master_port && master_port <= 65535 && domain <= 65535 - master_port,
                "master-port + domain must be 1..65535");
        require(!master_addr.empty(), "missing master address");
        require(topk >= 1 && topk <= p::kMaxTopk && shared <= p::kMaxSharedExperts,
                "invalid topk/shared");
        require(local_experts >= 1 && local_experts <= p::kMaxLocalExperts, "invalid local-experts");
        require(hidden && hidden % 1024 == 0, "hidden must be a positive multiple of 1024");
        require(tokens <= UINT32_MAX - 2u, "token count overflows Tmax");
        require(intra_urma == "auto" || intra_urma == "0" || intra_urma == "mte" ||
                intra_urma == "1" || intra_urma == "clos" ||
                intra_urma == "2" || intra_urma == "mesh", "invalid intra-urma setting");
        const uint32_t flags = combine_flags();
        if (uses_fullmesh()) {
            require(nnodes >= 2u && aivs >= p::kFusedDispatchCombinePoolSize,
                    "intra-urma mesh requires nnodes >= 2 and aivs >= 32");
        }
        require(aivs >= 1 && aivs <= p::kMaxAIVCores - 3u && c::groups(aivs, flags).send &&
                c::groups(aivs, flags).reduce && c::groups(aivs, flags).send < 32u, "invalid C AIV count");
        require(iterations && timeout && timeout <= UINT32_MAX / 1000u, "invalid iterations/timeout");
        require(warmup < iterations && clock_align <= 1 && lead_us >= 1000 && lead_us <= 9000000,
                "invalid warmup or clock alignment settings");
        require(qp_ports == "auto" || qp_ports == "six", "invalid qp-ports setting");
    }
};

// Map Send workers [0..senders-1] and S0 abort (entry == senders) onto
// TileXR's 32-QP shared domain where [0..six_port_qps-1] are 6-port QPs and
// [six_port_qps..31] are 2-port QPs. When two_workers > 0, rotate by rank to
// balance 6-port and 2-port TX/RX traffic and prevent 2-port RX incast.
inline uint32_t combine_shared_qp_index(uint32_t entry, uint32_t senders, uint32_t rank,
                                        uint32_t two_workers, uint32_t six_port_qps,
                                        uint32_t total_qps = 32u) {
    require(entry <= senders && two_workers <= senders && six_port_qps <= total_qps,
            "invalid shared QP mapping parameters");
    if (!two_workers) return entry;
    const uint32_t six_workers = senders - two_workers;
    require(six_workers + 1u <= six_port_qps && two_workers <= total_qps - six_port_qps,
            "shared QP 6+2 partition overflow");
    if (entry == senders) return six_workers;  // Abort QP stays on 6-port plane
    const uint32_t slot = (entry + rank) % senders;
    return slot < six_workers ? slot : six_port_qps + (slot - six_workers);
}

inline uint32_t number(const std::string& text) {
    uint32_t value = 0;
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    require(result.ec == std::errc{} && result.ptr == text.data() + text.size(), "invalid unsigned integer: " + text);
    return value;
}

inline Options parse(int argc, char** argv) {
    Options o;
    if (const char* env = std::getenv("COMBINE_INTRA_URMA")) {
        if (env[0] != '\0') o.intra_urma = env;
    }
    if (const char* env = std::getenv("COMBINE_QP_PORTS")) {
        if (env[0] != '\0') o.qp_ports = env;
    }
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--fp32") { o.fp32 = true; continue; }
        if (key == "--rms") { o.rms = true; continue; }
        require(i + 1 < argc, "missing value for " + key);
        const std::string value = argv[++i];
        if (key == "--binary") o.binary = value;
        else if (key == "--master-addr") o.master_addr = value;
        else if (key == "--clock-align-mode") {
            require(value == "each" || value == "once", "invalid clock align mode");
            o.align_each = value == "each";
        }
        else if (key == "--intra-urma") o.intra_urma = value;
        else if (key == "--qp-ports") o.qp_ports = value;
        else {
            const uint32_t n = number(value);
            if (key == "--nnodes") o.nnodes = n;
            else if (key == "--node-rank") o.node_rank = n;
            else if (key == "--local-rank") o.local_rank = n;
            else if (key == "--master-port") o.master_port = n;
            else if (key == "--domain") o.domain = n;
            else if (key == "--tokens") o.tokens = n;
            else if (key == "--topk") o.topk = n;
            else if (key == "--hidden") o.hidden = n;
            else if (key == "--local-experts") o.local_experts = n;
            else if (key == "--shared") o.shared = n;
            else if (key == "--aivs") o.aivs = n;
            else if (key == "--iterations") o.iterations = n;
            else if (key == "--warmup") o.warmup = n;
            else if (key == "--clock-align") o.clock_align = n;
            else if (key == "--clock-align-lead-us") o.lead_us = n;
            else if (key == "--timeout") o.timeout = n;
            else throw std::runtime_error("unknown option: " + key);
        }
    }
    o.validate();
    require(!o.binary.empty(), "--binary is required");
    return o;
}

inline uint16_t bf16(float value) {
    uint32_t bits; std::memcpy(&bits, &value, sizeof(bits));
    return static_cast<uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}
inline float widen(uint16_t value) {
    const uint32_t bits = uint32_t{value} << 16;
    float result; std::memcpy(&result, &bits, sizeof(result)); return result;
}
inline float routed(uint32_t epoch, uint32_t source, uint32_t expert,
                    uint32_t token, uint32_t topk, uint32_t h) {
    return widen(bf16(.125f + source / 1024.f + expert / 2048.f + (token % 13u) / 256.f +
                      topk / 128.f + (h % 7u) / 512.f + (epoch % 13u) / 4096.f));
}
inline float shared(uint32_t epoch, uint32_t source, uint32_t count, uint32_t token, uint32_t h) {
    return widen(bf16(count * (.0625f + (source % 5u) / 512.f + (token % 3u) / 256.f +
                               (h % 5u) / 1024.f + (epoch % 7u) / 4096.f)));
}

struct Snapshot {
    struct BlockSpec {
        bool is_shared;
        uint32_t expert;
        uint64_t expert_first;
        uint64_t flat_first;
        uint32_t valid;
    };
    Options options;
    p::RunConfig run{};
    uint32_t nblocks, routed_blocks;
    std::vector<BlockSpec> block_specs;
    std::vector<uint64_t> storage;

    Snapshot(const Options& o, uint64_t capacity) : options(o) {
        o.validate();
        const uint64_t rows = uint64_t{o.tokens} * o.topk;
        const uint64_t per_expert = rows / o.local_experts;
        const uint64_t rem = rows % o.local_experts;
        uint64_t flat_cursor = 0;
        for (uint32_t e = 0; e < o.local_experts; ++e) {
            const uint64_t erows = per_expert + (e < rem ? 1u : 0u);
            for (uint64_t off = 0; off < erows; off += p::kBlockM) {
                const uint32_t valid = static_cast<uint32_t>(std::min<uint64_t>(erows - off, p::kBlockM));
                block_specs.push_back({false, e, off, flat_cursor + off, valid});
            }
            flat_cursor += erows;
        }
        const uint64_t routed_count = block_specs.size();
        if (o.shared) {
            for (uint64_t off = 0; off < o.tokens; off += p::kBlockM) {
                const uint32_t valid = static_cast<uint32_t>(std::min<uint64_t>(o.tokens - off, p::kBlockM));
                block_specs.push_back({true, p::kNone, off, off, valid});
            }
        }
        const uint64_t blocks = block_specs.size();
        require(blocks <= UINT32_MAX, "too many snapshot blocks");
        nblocks = static_cast<uint32_t>(blocks); routed_blocks = static_cast<uint32_t>(routed_count);
        run.protocol_version = p::kProtocolVersion;
        run.shape = {o.world(), o.rank(), o.world() * o.local_experts, o.shared, o.tokens, o.tokens + 2u, o.topk,
                     o.hidden, 2304, std::max(nblocks, 1u), 0};
        run.pool_map = p::make_pool_map(1, 1, 1, 1, o.aivs);
        run.flags = o.combine_flags();
        const auto plan = p::compute_workspace_layout(run.shape, c::private_sizes(run.shape, o.aivs, run.flags));
        require(plan.ok && plan.total_bytes <= capacity, "snapshot exceeds registered workspace capacity");
        require(c::ub_plan(run.shape, o.fp32, o.rms).ok &&
                (o.aivs == 1 || c::send_ub_plan(o.hidden, o.world()).ok),
                "snapshot exceeds UB capacity");
        run.regions = plan.regions; run.workspace_bytes = plan.total_bytes;
        run.output_is_fp32 = o.fp32; run.enable_rms_norm = o.rms; run.rms_eps = 1e-5f;
        // Other pools are mocked and never execute in this direct C-only entry.
        run.w4_l1 = run.w4_l2 = run.wsf_l1 = run.wsf_l2 = run.input_x = run.input_x_sf = 128u;
        run.shared_w1 = run.shared_wsf1 = run.shared_w2 = run.shared_wsf2 = 128u;
        storage.resize((plan.total_bytes + 127u) / 8u + 16u);
    }
    uint64_t host_base() const { return (reinterpret_cast<uintptr_t>(storage.data()) + 127u) & ~uint64_t{127}; }
    void* image() const { return reinterpret_cast<void*>(host_base()); }
    uint64_t output_bytes() const { return uint64_t{options.tokens} * options.hidden * (options.fp32 ? 4u : 2u); }
    uint32_t return_id(uint32_t token, uint32_t k) const {
        return options.topk * run.shape.num_max_tokens_per_rank - 1u - (token * options.topk + k);
    }
    p::RowDesc row(uint32_t token, uint32_t k) const {
        const uint32_t offset = static_cast<uint32_t>((uint64_t{token} * options.topk + k) % options.world());
        const uint32_t source = (options.rank() + options.world() - offset) % options.world();
        return {source, token, k, return_id(token, k), .5f};
    }
    uint32_t expert(uint32_t token, uint32_t k) const {
        return static_cast<uint32_t>((options.rank() + uint64_t{token} * options.topk + k) % options.world());
    }
    void prepare(uint32_t epoch, uint64_t device_base) {
        const auto base = host_base();
        const auto& s = run.shape; const auto& r = run.regions;
        std::memset(image(), 0, static_cast<size_t>(run.workspace_bytes));
        run.epoch = epoch; run.last_used_epoch = epoch - 1u; run.workspace_base = base;
        c::initialize_host_workspace(run, image());
        std::memset(p::region_ptr<uint8_t>(base, r.return_buf), 0xff, r.return_buf.bytes);
        if (r.shared_out.bytes) std::memset(p::region_ptr<uint8_t>(base, r.shared_out), 0xff, r.shared_out.bytes);
        std::memset(p::region_ptr<uint8_t>(base, r.return_map), 0xff, r.return_map.bytes);
        for (uint32_t t = 0; t < options.tokens; ++t) {
            p::region_ptr<uint32_t>(base, r.expect_mask)[t] = options.topk == 32u ? ~0u : (1u << options.topk) - 1u;
            for (uint32_t k = 0; k < options.topk; ++k)
                p::region_ptr<uint32_t>(base, r.return_map)[uint64_t{t} * options.topk + k] = return_id(t, k);
        }
        for (uint32_t b = 0; b < nblocks; ++b) {
            const auto& spec = block_specs[b];
            const bool is_shared = spec.is_shared;
            const uint32_t valid = spec.valid;
            *p::block_desc_ptr(base + r.block_desc.offset, b) =
                {epoch, b, is_shared ? 1u : 0u, spec.expert, static_cast<uint32_t>(spec.expert_first), valid};
            for (uint32_t m = 0; m < valid; ++m) {
                const uint64_t flat = spec.flat_first + m;
                const uint32_t t = static_cast<uint32_t>(is_shared ? flat : flat / options.topk);
                const uint32_t k = static_cast<uint32_t>(flat % options.topk);
                const auto route = is_shared ? p::RowDesc{options.rank(), t, p::kNone, p::kNone, 1.f} : row(t, k);
                *p::row_desc_ptr(base, r, b, m) = route;
                auto* z = p::region_ptr<uint16_t>(base, r.z, p::z_tile_byte_offset(b, m, 0, options.hidden));
                for (uint32_t h = 0; h < options.hidden; ++h)
                    z[h] = bf16(is_shared ? shared(epoch, options.rank(), options.shared, t, h) :
                               routed(epoch, route.src_rank, options.rank(), t, k, h));
            }
            *p::signal_ptr(base, r.plan_ready, b) = *p::signal_ptr(base, r.g_done, b) = 1u;
            for (uint32_t j = 0; j < s.num_z_slices(); ++j)
                *p::signal_ptr(base, r.z_ready, p::z_ready_flat_idx(b, j, s.num_z_slices())) = 1u;
        }
        *p::signal_ptr(base, r.nblocks) = nblocks;
        *p::signal_ptr(base, r.route_ready) = *p::signal_ptr(base, r.d_end) = *p::signal_ptr(base, r.g_end) = epoch;
        run.workspace_base = device_base;
    }
    std::vector<float> reference(uint32_t token) const {
        std::vector<float> values(options.hidden);
        long double squares = 0;
        const bool atomic_y = c::shared_atomic_y_eligible(run, options.aivs);
        for (uint32_t h = 0; h < options.hidden; ++h) {
            float value = 0;
            for (uint32_t k = 0; k < options.topk; ++k)
                value += routed(run.epoch, options.rank(), expert(token, k), token, k, h);
            if (options.shared) {
                const float sh = shared(run.epoch, options.rank(), options.shared, token, h);
                if (atomic_y) value = widen(bf16(widen(bf16(value)) + sh));
                else value += sh;
            }
            values[h] = options.fp32 ? value : widen(bf16(value));
            squares += static_cast<long double>(values[h]) * values[h];
        }
        if (options.rms) {
            const float inv = 1.f / std::sqrt(static_cast<float>(squares / options.hidden) + run.rms_eps);
            for (auto& value : values) value *= inv;
        }
        return values;
    }
    void verify(const std::vector<uint8_t>& output) const {
        const auto base = host_base(); const auto& r = run.regions;
        require(*p::signal_ptr(base, r.c_end) == run.epoch, "missing CEnd");
        require(!*p::signal_ptr(base, r.local_stop), "unexpected local stop");
        for (uint32_t i = 0; i < p::kNumPools; ++i)
            require(!*p::signal_ptr(base, r.abort_slots, i), "unexpected pool Abort");
        const bool sentinel_mode = c::sentinel_reduce_eligible(run, options.aivs);
        const bool atomic_y = c::shared_atomic_y_eligible(run, options.aivs);
        for (uint32_t i = 0; i < options.world(); ++i) {
            require(!*p::signal_ptr(base, r.peer_abort, i), "unexpected PeerAbort");
            if (!sentinel_mode)
                require(*p::signal_ptr(base, r.c_return_ctrl, i) == run.epoch, "missing RankReady");
        }
        for (uint32_t b = 0; b < run.shape.num_block_slots; ++b)
            require(*p::signal_ptr(base, r.block_free, b) == (b < nblocks ? 1u : 0u), "incorrect Free");
        const auto groups = c::groups(options.aivs, run.flags);
        const auto progress = c::private_layout(run.shape.num_block_slots, options.aivs, options.world(), run.flags);
        for (uint32_t i = 0; i < groups.send; ++i) {
            require(*p::signal_ptr(base, r.c_private_progress, progress.data_done + i) == run.epoch, "missing DataDone");
            require(*p::signal_ptr(base, r.c_private_progress, progress.notify_done + i) == run.epoch, "missing NotifyDone");
            for (uint32_t b = 0; b < run.shape.num_block_slots; ++b)
                require(*p::signal_ptr(base, r.c_private_progress, progress.send_done(b, i, groups)) ==
                        (b < nblocks ? 1u : 0u), "incorrect SendDone");
        }
        for (uint32_t i = 0; i < c::reduce_workers(options.aivs); ++i)
            require(*p::signal_ptr(base, r.c_private_progress, progress.reduce_done + i) == run.epoch, "missing ReduceDone");
        const auto* returned = reinterpret_cast<const uint16_t*>(
            base + r.return_buf.offset + p::return_bank_offset(run.shape, run.epoch));
        const uint64_t row_stride = p::return_row_stride_elems(options.hidden);
        const uint64_t capacity = uint64_t{options.topk} * run.shape.num_max_tokens_per_rank;
        const uint64_t active = uint64_t{options.tokens} * options.topk;
        for (uint64_t u = 0; u < capacity; ++u) for (uint32_t h = 0; h < options.hidden; ++h) {
            uint16_t expected = 0xffffu;
            if (u >= capacity - active) {
                const uint32_t n = static_cast<uint32_t>(capacity - 1u - u), t = n / options.topk, k = n % options.topk;
                expected = bf16(routed(run.epoch, options.rank(), expert(t, k), t, k, h));
            }
            require(returned[u * row_stride + h] == expected, "incorrect Return or inactive tail overwritten");
        }
        require(output.size() == output_bytes() + 128u, "incorrect output size");
        for (uint32_t t = 0; t < options.tokens; ++t) {
            const auto values = reference(t);
            for (uint32_t h = 0; h < options.hidden; ++h) {
                const uint64_t index = uint64_t{t} * options.hidden + h;
                float actual;
                if (options.fp32) std::memcpy(&actual, output.data() + index * 4u, 4u);
                else { uint16_t bits; std::memcpy(&bits, output.data() + index * 2u, 2u); actual = widen(bits); }
                const float expected = options.fp32 ? values[h] : widen(bf16(values[h]));
                const float tolerance = !options.rms ? 0.f :
                    (options.fp32 ? 1e-5f : .008f) * std::max(1.f, std::abs(expected));
                if (!(std::isfinite(actual) && std::abs(actual - expected) <= tolerance)) {
                    uint32_t got_bits = 0u, exp_bits = 0u;
                    if (options.fp32) {
                        std::memcpy(&got_bits, output.data() + index * 4u, 4u);
                        std::memcpy(&exp_bits, &expected, 4u);
                    } else {
                        uint16_t gb = 0u; std::memcpy(&gb, output.data() + index * 2u, 2u);
                        got_bits = gb; exp_bits = bf16(values[h]);
                    }
                    throw std::runtime_error("incorrect Y epoch=" + std::to_string(run.epoch) +
                        " token=" + std::to_string(t) + " col=" + std::to_string(h) +
                        " got=0x" + ([](uint32_t v) { char b[16]; std::snprintf(b, sizeof(b), "%x", v); return std::string(b); })(got_bits) +
                        " exp=0x" + ([](uint32_t v) { char b[16]; std::snprintf(b, sizeof(b), "%x", v); return std::string(b); })(exp_bits));
                }
            }
        }
        for (uint64_t b = output_bytes(); b < output.size(); ++b)
            require(output[b] == 0xcc, "output guard overwritten");
        if (options.shared && !atomic_y) {
            const auto* data = reinterpret_cast<const uint16_t*>(
                base + r.shared_out.offset + p::shared_out_bank_offset(run.shape, run.epoch));
            for (uint32_t t = 0; t < options.tokens; ++t) for (uint32_t h = 0; h < options.hidden; ++h)
                require(data[uint64_t{t} * row_stride + h] ==
                        bf16(shared(run.epoch, options.rank(), options.shared, t, h)), "incorrect Shared");
        }
    }
};
}  // namespace pooled_combine_test
