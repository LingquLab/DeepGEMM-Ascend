// Copyright (c) 2026, DeepGEMM Ascend contributors.
// Offline integration checks for distributed fixtures and their error oracle.
#include "combine_distributed.hpp"
#define DEEP_GEMM_COMBINE_D7 1
#include "combine_trace.hpp"
#include "combine_clock.hpp"
#include <cstdio>
#include <set>
#include <tuple>

namespace t = pooled_combine_test;
namespace p = deep_gemm::megamoe_pooled;
namespace c = p::combine;
constexpr uint64_t kCapacity = 2044ull * 1024u * 1024u;

template <class Function> void rejected(Function function) {
    bool failed = false;
    try { function(); } catch (const std::runtime_error&) { failed = true; }
    t::require(failed, "invalid case was accepted");
}

void test_peer_table() {
    t::Options options;
    options.nnodes = 2;
    options.aivs = 16;
    options.tokens = 3;
    t::Snapshot snapshot(options, kCapacity);
    auto& run = snapshot.run;
    snapshot.prepare(1, 0x400000000ull);
    const auto key = t::peer_table_key(run);
    const auto layout = c::peer_table(run);
    t::require(layout.senders == c::groups(16).send && layout.tables == 2u &&
               layout.row_bytes() == 2048u &&
               layout.bytes() == layout.senders * (2048u + sizeof(c::PeerBinding)), "I5 dual-table size");
    t::require(!layout.valid({0, p::kNone, p::kNone, 0}, 0) &&
               !layout.valid({1, p::kNone, p::kNone, 0}, 0) &&
               !layout.valid({17, p::kNone, p::kNone, 0}, 0) &&
               layout.valid({1, 1, p::kNone, c::kPeerFlagDualQp}, 8) &&
               layout.valid({9, 9, 2, c::kPeerFlagDualQp | c::kPeerFlagFullmesh}, 0) &&
               layout.valid({p::kNone, p::kNone, p::kNone, 0}, 0), "I5 multi-queue binding");
    snapshot.prepare(2, 0x400000000ull);
    t::require(t::peer_table_key(run) == key, "I5 epoch reuse");
    for (auto* field : {&run.workspace_base, &run.comm_channels_ptr, &run.regions.z.offset,
                        &run.regions.return_buf.bytes}) {
        ++*field;
        t::require(t::peer_table_key(run) != key, "I5 stale table");
        --*field;
    }
}

void test_routes() {
    for (uint32_t nodes : {1u, 2u, 3u, 4u, 32u}) for (bool last : {false, true}) {
        t::Options options;
        options.nnodes = nodes; options.node_rank = last ? nodes - 1u : 0u;
        options.local_rank = last ? 7u : 0u; options.tokens = 3; options.hidden = 1024; options.shared = 1;
        t::Snapshot snapshot(options, kCapacity);
        snapshot.prepare(9u, 0x400000000ull);
        using Key = std::tuple<uint32_t, uint32_t, uint32_t>;
        std::set<Key> expected, actual;
        // Enumerate forward routing independently of the fixture's inverse map.
        for (uint32_t source = 0; source < options.world(); ++source)
            for (uint32_t token = 0; token < options.tokens; ++token)
                for (uint32_t k = 0; k < options.topk; ++k)
                    if ((source + token * options.topk + k) % options.world() == options.rank())
                        expected.emplace(source, token, k);
        const auto base = snapshot.host_base(); const auto& regions = snapshot.run.regions;
        for (uint32_t b = 0; b < snapshot.routed_blocks; ++b) {
            const auto& block = *p::block_desc_ptr(base + regions.block_desc.offset, b);
            for (uint32_t m = 0; m < block.valid; ++m) {
                const auto row = *p::row_desc_ptr(base, regions, b, m);
                t::require(actual.emplace(row.src_rank, row.token, row.topk_pos).second, "duplicate route");
                const uint32_t position = row.token * options.topk + row.topk_pos;
                t::require(row.return_id == options.topk * (options.tokens + 2u) - 1u - position, "bad compact map");
            }
        }
        t::require(actual == expected && actual.size() == options.tokens * options.topk, "routing coverage mismatch");
        t::require(snapshot.run.shape.num_ranks == nodes * 8u && snapshot.nblocks == 2u, "bad distributed geometry");
    }
}

std::vector<uint8_t> successful_image(t::Snapshot& snapshot) {
    const auto& o = snapshot.options; const auto& r = snapshot.run.regions;
    const auto base = snapshot.host_base(); const uint32_t epoch = snapshot.run.epoch;
    for (uint32_t token = 0; token < o.tokens; ++token) for (uint32_t k = 0; k < o.topk; ++k) {
        const uint32_t owner = (o.rank() + token * o.topk + k) % o.world();
        auto* returned = p::region_ptr<uint16_t>(base, r.return_buf) + uint64_t{snapshot.return_id(token, k)} * o.hidden;
        for (uint32_t h = 0; h < o.hidden; ++h) returned[h] = t::bf16(t::routed(epoch, o.rank(), owner, token, k, h));
    }
    if (o.shared) for (uint32_t token = 0; token < o.tokens; ++token) for (uint32_t h = 0; h < o.hidden; ++h)
        p::region_ptr<uint16_t>(base, r.shared_out)[uint64_t{token} * o.hidden + h] =
            t::bf16(t::shared(epoch, o.rank(), o.shared, token, h));
    for (uint32_t peer = 0; peer < o.world(); ++peer) *p::signal_ptr(base, r.c_return_ctrl, peer) = epoch;
    for (uint32_t b = 0; b < snapshot.nblocks; ++b) *p::signal_ptr(base, r.block_free, b) = 1u;
    *p::signal_ptr(base, r.c_end) = epoch;
    const auto groups = c::groups(o.aivs);
    const auto progress = c::private_layout(snapshot.run.shape.num_block_slots, o.aivs, o.world());
    for (uint32_t i = 0; i < groups.send; ++i) {
        *p::signal_ptr(base, r.c_private_progress, progress.data_done + i) = epoch;
        *p::signal_ptr(base, r.c_private_progress, progress.notify_done + i) = epoch;
        for (uint32_t b = 0; b < snapshot.nblocks; ++b)
            *p::signal_ptr(base, r.c_private_progress, progress.send_done(b, i, groups)) = 1u;
    }
    for (uint32_t i = 0; i < c::reduce_workers(o.aivs); ++i)
        *p::signal_ptr(base, r.c_private_progress, progress.reduce_done + i) = epoch;
    std::vector<uint8_t> output(snapshot.output_bytes() + 128u, 0xcc);
    for (uint32_t token = 0; token < o.tokens; ++token) {
        const auto values = snapshot.reference(token);
        for (uint32_t h = 0; h < o.hidden; ++h) {
            const uint64_t index = uint64_t{token} * o.hidden + h;
            if (o.fp32) std::memcpy(output.data() + index * 4u, &values[h], 4u);
            else { const uint16_t bits = t::bf16(values[h]); std::memcpy(output.data() + index * 2u, &bits, 2u); }
        }
    }
    return output;
}

void test_oracle() {
    for (bool fp32 : {false, true}) for (bool rms : {false, true}) for (uint32_t tokens : {0u, 3u, 65u}) {
        t::Options options;
        options.nnodes = 3; options.node_rank = 2; options.local_rank = 7;
        options.tokens = tokens; options.topk = 3; options.hidden = 1024; options.shared = 2;
        options.fp32 = fp32; options.rms = rms;
        t::Snapshot snapshot(options, kCapacity);
        for (uint32_t epoch : {1u, 2u}) {
            snapshot.prepare(epoch, 0x400000000ull);
            auto output = successful_image(snapshot);
            snapshot.verify(output);
            output.back() ^= 1u;
            rejected([&] { snapshot.verify(output); });
            output.back() ^= 1u;
            auto* returned = p::region_ptr<uint16_t>(snapshot.host_base(), snapshot.run.regions.return_buf);
            returned[0] ^= 1u; // unused Return tail must remain poison
            rejected([&] { snapshot.verify(output); });
            returned[0] ^= 1u;
            *p::signal_ptr(snapshot.host_base(), snapshot.run.regions.c_end) = 0;
            rejected([&] { snapshot.verify(output); });
        }
    }
}

void test_queue_identities() {
    t::QueueIdentities sq_ids, cq_ids;
    auto backing = [](uint64_t base) {
        return t::QueueBacking{{base, base + 128, base + 256, base + 384, 0, 0}, {0, 6, 1024, 1, 0, 0}};
    };
    p::CommChannelDesc channels[3]{};
    for (uint32_t i = 0; i < 3; ++i) {
        auto& channel = channels[i];
        channel.owner_pool = static_cast<uint32_t>(p::PoolId::kC);
        channel.backend = static_cast<uint32_t>(p::CommBackend::kTileXrUrma);
        channel.direction = static_cast<uint32_t>(i == 2 ? p::CommDirection::kAbortControl : p::CommDirection::kCombineReturn);
        channel.owner_worker_id = i == 2 ? 0 : i;
        channel.peer_rank = 1; channel.explicit_payload_base = 1;
        channel.remote_reg_base = 4096; channel.remote_reg_bytes = 4096; channel.remote_ctrl_bytes = 128;
        channel.physical_sq_id = sq_ids.identify(backing(0x10000ull + i * 4096));
        channel.physical_cq_id = cq_ids.identify(backing(0x20000ull + i * 4096));
    }
    // A peer alias of the same SQ is stable, even though every wqn is zero.
    t::require(sq_ids.identify(backing(0x10000)) == channels[0].physical_sq_id, "unstable peer queue alias");
    p::RunConfig run{}; run.shape.num_ranks = 2;
    run.comm_channels_ptr = reinterpret_cast<uintptr_t>(channels); run.num_comm_channels = 3;
    t::require(p::validate_comm_table(run) == p::ValidateStatus::kOk, "distinct zero-number queues rejected");
    channels[1].physical_sq_id = channels[0].physical_sq_id;
    t::require(p::validate_comm_table(run) == p::ValidateStatus::kCommQueueConflict, "cross-worker SQ sharing accepted");
    auto inconsistent = backing(0x10000); inconsistent.addresses[1] += 8;
    rejected([&] { sq_ids.identify(inconsistent); });
    auto shared_control = backing(0x90000); shared_control.addresses[2] = 0x10000 + 256;
    rejected([&] { sq_ids.identify(shared_control); });
}

void test_clock() {
    namespace clock = pooled_combine_clock;
    clock::Samples rows{};
    rows.fill({100, 160, 162, 122});
    rows[6] = {200, 254, 257, 211};
    auto model = clock::estimate(rows);
    t::require(model.valid && model.offset == 50 && model.error == 4, "minimum RTT");
    rows[6] = {200, 153, 154, 208};
    model = clock::estimate(rows);
    t::require(model.valid && model.offset == -50 && model.error == 4, "negative offset");
    for (unsigned i = 0; i < 16; ++i) rows[i] = {};
    t::require(clock::estimate(rows).valid, "75 percent valid samples");
    rows[16] = {};
    t::require(!clock::estimate(rows).valid, "invalid sample count");
    rows[0] = rows[1] = {100, 100, 100, 100};
    rows.back() = {};
    t::require(!clock::estimate(rows).valid, "incomplete last sample");
    t::require(clock::reference(1000001, 200000) == 202000000 &&
               clock::on_time(12, 21, 20) && !clock::on_time(20, 21, 20) &&
               !clock::on_time(12, 12, 20), "release gate");
    t::Options o;
    o.iterations = 60; o.warmup = 10;
    for (unsigned i = 0; i < 60; ++i) t::require(o.align_before(i) == (i >= 10), "each measured epoch");
    o.align_each = false;
    for (unsigned i = 0; i < 60; ++i) t::require(o.align_before(i) == (i == 10), "wrong alignment boundary");
    o.align_each = true; o.clock_align = 0;
    t::require(!o.align_before(10), "disabled alignment");
    o.warmup = 60;
    rejected([&] { o.validate(); });
}

void test_trace_record() {
    namespace trace = pooled_combine_trace;
    trace::LightRecord light{};
    light.rank = 2; light.epoch = 3; light.worker = 0;
    light.send_rows = 1; light.reduce_tokens = 8;
    for (uint32_t i = 0; i < trace::point_count; ++i) light.ticks[i] = 10 + i;
    t::require(trace::valid_stages(light, 3, 2, 0, true, true), "light trace rejected");
    light.ticks[trace::notify_done] = 1;
    t::require(!trace::valid_stages(light, 3, 2, 0, true, true), "early NotifyDone accepted");
    trace::Record sender{};
    sender.epoch = 2; sender.rank = 3; sender.worker = 0; sender.send_rows = 192;
    sender.ticks[trace::entry] = 100;
    sender.ticks[trace::initialized] = 110;
    sender.ticks[trace::first_send] = 120;
    sender.ticks[trace::data_done] = 800;
    sender.ticks[trace::notify_done] = 850;
    sender.ticks[trace::c_end] = 990;
    sender.ticks[trace::exit] = 1000;
    sender.diagnostics[trace::config_loaded_tick] = 103;
    sender.diagnostics[trace::io_built_tick] = 105;
    sender.diagnostics[trace::peers_done_tick] = 108;
    sender.work[trace::send_submit] = 300;
    sender.detail[trace::row_batches] = sender.detail[trace::slot_scan_count] = 12;
    sender.metrics[trace::submitted_blocks] = sender.metrics[trace::stop_ack] = 12;
    sender.metrics[trace::last_ack_tick] = 799;
    sender.diagnostics[trace::first_data_wqe_tick] = 375;
    sender.diagnostics[trace::data_wqes] = sender.send_rows;
    sender.diagnostics[trace::data_doorbells] = 6;
    sender.metrics[trace::last_data_wqe_tick] = 575;
    sender.metrics[trace::last_data_cqe_tick] = 690;
    sender.detail[trace::stop_poll_count] = 48;
    sender.detail[trace::cq_poll_count] = 8;
    sender.diagnostics[trace::first_poll_tick] = 400;
    sender.diagnostics[trace::last_poll_tick] = 685;
    t::require(trace::valid(sender, 2, 3, 0, true, false, 16), "valid Send trace rejected");
    sender.diagnostics[trace::first_data_wqe_tick] = 576;
    t::require(!trace::valid(sender, 2, 3, 0, true, false, 16), "reversed doorbell timestamps");
    sender.diagnostics[trace::first_data_wqe_tick] = 375;
    sender.diagnostics[trace::window_drains] = 1;
    t::require(!trace::valid(sender, 2, 3, 0, true, false, 16), "excessive window drains");
    sender.diagnostics[trace::window_drains] = 0;
    t::require(trace::valid_ready(sender, {825}) && !trace::valid_ready(sender, {799}) &&
               !trace::valid_ready(sender, {851}), "Ready timeline bounds");
    sender.metrics[trace::last_data_cqe_tick] = 801;
    t::require(!trace::valid(sender, 2, 3, 0, true, false, 16), "late data CQE accepted");
    sender.metrics[trace::last_data_cqe_tick] = 690;
    sender.metrics[trace::bypass_blocks] = 13;
    t::require(!trace::valid(sender, 2, 3, 0, true, false, 16), "impossible bypass count");
    sender.metrics[trace::bypass_blocks] = 3;
    t::require(!trace::valid(sender, 1, 3, 0, true, false, 16), "stale trace accepted");
    sender.detail[trace::cq_retired_count] = 9;
    t::require(!trace::valid(sender, 2, 3, 0, true, false, 16), "excessive CQ count accepted");
    sender.detail[trace::cq_retired_count] = 7;
    sender.ticks[trace::notify_done] = 700;
    t::require(!trace::valid(sender, 2, 3, 0, true, false, 16), "reversed Send interval accepted");
    trace::Record reducer{};
    reducer.epoch = 2; reducer.rank = 3; reducer.worker = 8; reducer.reduce_tokens = 32;
    reducer.ticks[trace::entry] = 100;
    reducer.ticks[trace::initialized] = 110;
    reducer.ticks[trace::first_reduce] = 800;
    reducer.ticks[trace::reduce_done] = 950;
    reducer.ticks[trace::exit] = 1000;
    reducer.diagnostics[trace::config_loaded_tick] = 103;
    reducer.diagnostics[trace::io_built_tick] = 105;
    reducer.diagnostics[trace::peers_done_tick] = 108;
    reducer.detail[trace::last_rank_ready_tick] = 799;
    reducer.metrics[trace::reduce_local_count] = 32;
    reducer.detail[trace::last_ready_rank] = 16;
    t::require(!trace::valid(reducer, 2, 3, 8, false, true, 16), "invalid ready peer accepted");
    reducer.detail[trace::last_ready_rank] = 5;
    reducer.detail[trace::last_rank_ready_tick] = 801;
    t::require(!trace::valid(reducer, 2, 3, 8, false, true, 16), "late ready accepted");
    reducer.detail[trace::last_rank_ready_tick] = 799;
    t::require(trace::valid(reducer, 2, 3, 8, false, true, 16), "valid Reduce trace rejected");
    reducer.work[trace::reduce_call] = 1000;
    t::require(!trace::valid(reducer, 2, 3, 8, false, true, 16), "impossible work duration accepted");
}

void test_d7() {
    namespace trace = pooled_combine_trace;
    trace::Output row{};
    auto& d = row.timeline;
    row.ticks[trace::entry] = 1;
    d.config_loaded = 2;
    d.io_built = 3;
    d.peers_done = 4;
    row.ticks[trace::initialized] = 5;
    row.ticks[trace::first_send] = 6;
    row.ticks[trace::data_done] = 20;
    d.all_data_done = 21;
    row.ticks[trace::notify_done] = 40;
    d.ready_sent[0] = 22;
    d.batches = 2;
    d.batch[0] = {32, 0, 7, 8, 9, 10, 11, 12, 13, 1, 15, 32};
    d.batch[1] = {1, 1ull << 8, 23, 23, 24, 25, 26, 27, 28, 0, 29, 1};
    auto valid = [&] { return trace::valid_timeline(row, 16, 8, 32, false); };
    t::require(valid(), "D7 data and Ready batches");
    d.batch[0].retired = 31;
    t::require(!valid(), "D7 incomplete CQE coverage");
    d.batch[0].retired = 32;
    d.batch[1].ready_mask = 1ull << 9;
    t::require(!valid(), "D7 wrong Ready owner");
    d.batch[1].ready_mask = 1ull << 8;
    d.batch[0].db_begin = 9;
    t::require(!valid(), "D7 doorbell before SQ copy");
    d.batch[0].db_begin = 11;
    d.batches = c::kTraceBatches + 1;
    t::require(!valid(), "D7 overflow");

    row.worker = 8;
    d.batches = d.all_data_done = 0;
    row.reduce_tokens = 32;
    row.ticks[trace::first_reduce] = 25;
    row.ticks[trace::reduce_done] = 60;
    for (uint32_t i = 0; i < 16; ++i) d.observed[i] = 24;
    d.reduce_emit = 29;
    t::require(valid() && !trace::valid_timeline(row, 16, 8, 0, true), "D7 missing completion probe");
    d.input_done = 28;
    d.output_done = 31;
    t::require(!valid() && trace::valid_timeline(row, 16, 8, 0, true), "D7 token probe");
    d.observed[15] = 26;
    t::require(!trace::valid_timeline(row, 16, 8, 0, true), "D7 prefetch before all Ready");

    // EP32 BS1024 TopK6 with 6 local experts (192 global experts, 48 blocks)
    t::Options ep32;
    ep32.nnodes = 4; ep32.node_rank = 3; ep32.local_rank = 7;
    ep32.tokens = 1024; ep32.topk = 6; ep32.hidden = 5120; ep32.local_experts = 6; ep32.aivs = 16;
    t::Snapshot snap32(ep32, kCapacity);
    t::require(snap32.run.shape.num_ranks == 32u && snap32.run.shape.num_experts == 192u &&
               snap32.run.shape.local_experts() == 6u && snap32.routed_blocks == 48u &&
               snap32.nblocks == 48u, "EP32 BS1024 6-expert geometry");
    trace::Output row32{};
    auto& d32 = row32.timeline;
    row32.ticks[trace::entry] = 1; d32.config_loaded = 2; d32.io_built = 3; d32.peers_done = 4;
    row32.ticks[trace::initialized] = 5; row32.ticks[trace::first_send] = 6;
    row32.ticks[trace::data_done] = 200; d32.all_data_done = 201; row32.ticks[trace::notify_done] = 250;
    d32.ready_sent[0] = 202;
    d32.batches = 10;
    for (uint32_t i = 0; i < 9; ++i) {
        const uint64_t t0 = 10 + i * 10;
        d32.batch[i] = {64, 0, t0, t0 + 1, t0 + 2, t0 + 3, t0 + 4, t0 + 5, t0 + 6, 0, t0 + 7, 64};
    }
    d32.batch[9] = {3, (1ull << 8) | (1ull << 16) | (1ull << 24), 210, 211, 212, 213, 214, 215, 216, 0, 217, 3};
    t::require(trace::valid_timeline(row32, 32, 8, 576, false), "D7 EP32 10-batch sender (WQE64)");
    // Stage 3B: with intra_urma=true, same-node non-self peers also use URMA Ready.
    // On rank 0, worker 1 owns peers {1, 9, 17, 25} (all non-self -> all URMA Ready).
    trace::Output row32_intra{};
    row32_intra.rank = 0; row32_intra.worker = 1;
    auto& di = row32_intra.timeline;
    row32_intra.ticks[trace::entry] = 1; di.config_loaded = 2; di.io_built = 3; di.peers_done = 4;
    row32_intra.ticks[trace::initialized] = 5; row32_intra.ticks[trace::first_send] = 6;
    row32_intra.ticks[trace::data_done] = 300; di.all_data_done = 301; row32_intra.ticks[trace::notify_done] = 350;
    di.batches = 13;
    for (uint32_t i = 0; i < 11; ++i) {
        const uint64_t t0 = 10 + i * 10;
        di.batch[i] = {64, 0, t0, t0 + 1, t0 + 2, t0 + 3, t0 + 4, t0 + 5, t0 + 6, 0, t0 + 7, 64};
    }
    di.batch[11] = {40, 0, 120, 121, 122, 123, 124, 125, 126, 0, 127, 40};
    di.batch[12] = {4, (1ull << 1) | (1ull << 9) | (1ull << 17) | (1ull << 25),
                    310, 311, 312, 313, 314, 315, 316, 0, 317, 4};
    t::require(trace::valid_timeline(row32_intra, 32, 8, 744, false, true), "D7 EP32 intra-URMA sender");
    t::require(!trace::valid_timeline(row32_intra, 32, 8, 744, false, false), "D7 intra-URMA rejected when disabled");
}

void test_qp_ports() {
    const uint32_t default_send = c::groups(16u).send;
    const uint32_t default_two = default_send / 4u;
    const uint32_t default_six = default_send - default_two;
    // EP16 auto stays on 6-port only (0..send-1 data, send abort).
    t::Options ep16;
    ep16.nnodes = 2; ep16.aivs = 16;
    t::require(!ep16.uses_dual_qp() && !ep16.uses_mixed_ports() &&
               ep16.six_port_workers() == default_send && ep16.two_port_workers() == 0u,
               "EP16 auto stays six-port");
    for (uint32_t e = 0; e <= 8u; ++e)
        t::require(t::combine_shared_qp_index(e, 8u, 5u, 0u, 16u) == e, "six-port identity map");

    // Stage 8: EP32 auto enables single-core Dual QP (8x6-port + 8x2-port = 16 QPs + abort QP 8).
    t::Options ep32;
    ep32.nnodes = 4; ep32.aivs = 16;
    t::require(ep32.uses_dual_qp() && !ep32.uses_mixed_ports() &&
               ep32.six_port_workers() == default_send && ep32.two_port_workers() == default_send,
               "EP32 auto uses single-core Dual QP");
    {
        std::set<uint32_t> qps;
        for (uint32_t w = 0; w < 8u; ++w) {
            const uint32_t q6 = t::combine_dual_qp_index(w, 8u, false, 16u);
            const uint32_t q2 = t::combine_dual_qp_index(w, 8u, true, 16u);
            t::require(q6 == w && q2 == 16u + w && qps.insert(q6).second && qps.insert(q2).second,
                       "dual QP 6+2 disjoint assignment");
        }
        const uint32_t qa = t::combine_dual_qp_index(8u, 8u, false, 16u);
        t::require(qa == 8u && qps.insert(qa).second && qps.size() == 17u, "dual QP disjoint abort");
        rejected([&] { t::combine_dual_qp_index(8u, 8u, true, 16u); });
    }
    // Stage 4-7 worker-level 6+2 split remains available via --qp-ports split.
    ep32.qp_ports = "split";
    t::require(!ep32.uses_dual_qp() && ep32.uses_mixed_ports() &&
               ep32.six_port_workers() == default_six && ep32.two_port_workers() == default_two,
               "EP32 split uses worker-level 6+2");
    uint32_t two_hits[8]{};
    for (uint32_t rank = 0; rank < 32u; ++rank) {
        std::set<uint32_t> qps;
        uint32_t six_cnt = 0, two_cnt = 0;
        for (uint32_t w = 0; w < 8u; ++w) {
            const uint32_t qp = t::combine_shared_qp_index(w, 8u, rank, 2u, 16u);
            t::require(qps.insert(qp).second, "duplicate data QP");
            if (qp < 16u) ++six_cnt;
            else { t::require(qp == 16u || qp == 17u, "2-port QP out of range"); ++two_cnt; ++two_hits[w]; }
        }
        const uint32_t abort_qp = t::combine_shared_qp_index(8u, 8u, rank, 2u, 16u);
        t::require(abort_qp == 6u && qps.insert(abort_qp).second, "abort QP disjoint on 6-port");
        t::require(six_cnt == 6u && two_cnt == 2u, "exact 6:2 worker split");
    }
    for (uint32_t w = 0; w < 8u; ++w) t::require(two_hits[w] == 8u, "uniform 2-port rank rotation");

    // Explicit --qp-ports six disables 2-port split even on EP32.
    ep32.qp_ports = "six";
    t::require(!ep32.uses_dual_qp() && !ep32.uses_mixed_ports() &&
               ep32.six_port_workers() == default_send && ep32.two_port_workers() == 0u,
               "EP32 explicit six-port");
    // Explicit --qp-ports dual works on EP16 as well.
    ep16.qp_ports = "dual";
    t::require(ep16.uses_dual_qp(), "EP16 explicit dual");
    // FullMesh 7x1 option validation.
    ep32.intra_urma = 2u;
    ep32.validate();
    t::require(ep32.uses_fullmesh(), "FullMesh enabled");
    for (uint32_t r = 0; r < 32u; ++r) {
        std::set<uint32_t> peers;
        for (uint32_t w = 1u; w < 8u; ++w) {
            const uint32_t p = c::fullmesh_peer_for_worker(r, w, 8u, 32u);
            t::require(p != p::kNone && p != r && p / 8u == r / 8u && peers.insert(p).second,
                       "FullMesh 7x1 bijection");
            t::require(c::fullmesh_owner_for_peer(r, p, 8u, 32u) == w, "FullMesh inverse map");
        }
        t::require(c::fullmesh_peer_for_worker(r, 0u, 8u, 32u) == p::kNone &&
                   c::fullmesh_owner_for_peer(r, r, 8u, 32u) == 0u && peers.size() == 7u,
                   "FullMesh S0 self ownership");
    }
    t::Options fm_small = ep32; fm_small.aivs = 8;
    rejected([&] { fm_small.validate(); });
    // Verify 12+4 (exact 9x6-port + 3x2-port + abort 9) and 10+6 (8x6-port + 2x2-port + abort 8)
    // shared QP mappings used by Stage 5B core-split sweeps.
    for (auto [senders, two_w] : std::array<std::pair<uint32_t, uint32_t>, 2>{{{12u, 3u}, {10u, 2u}}}) {
        const uint32_t six_w = senders - two_w;
        for (uint32_t rank = 0; rank < 32u; ++rank) {
            std::set<uint32_t> qps;
            uint32_t six_cnt = 0, two_cnt = 0;
            for (uint32_t w = 0; w < senders; ++w) {
                const uint32_t qp = t::combine_shared_qp_index(w, senders, rank, two_w, 16u);
                t::require(qps.insert(qp).second, "duplicate data QP in sweep split");
                if (qp < 16u) ++six_cnt; else ++two_cnt;
            }
            const uint32_t abort_qp = t::combine_shared_qp_index(senders, senders, rank, two_w, 16u);
            t::require(abort_qp == six_w && qps.insert(abort_qp).second, "disjoint abort QP in sweep split");
            t::require(six_cnt == six_w && two_cnt == two_w, "exact 6+2 counts in sweep split");
        }
    }
    rejected([&] { t::combine_shared_qp_index(0u, 8u, 0u, 2u, 6u); }); // 6+1 > 6 six-port QPs
    rejected([&] { t::combine_dual_qp_index(0u, 8u, false, 8u); });     // 8+1 > 8 six-port QPs
}

int main() {
    test_peer_table();
    test_qp_ports();
    test_d7();
    test_routes(); test_oracle(); test_queue_identities(); test_trace_record(); test_clock();
    t::Options invalid; invalid.nnodes = 33; rejected([&] { invalid.validate(); });
    invalid = {}; invalid.aivs = 62; rejected([&] { invalid.validate(); });
    invalid = {}; invalid.tokens = UINT32_MAX; rejected([&] { invalid.validate(); });
    invalid = {}; invalid.intra_urma = 3; rejected([&] { invalid.validate(); });
    invalid = {}; invalid.qp_ports = "bad"; rejected([&] { invalid.validate(); });
    invalid = {}; invalid.hidden = 65536; invalid.fp32 = true; invalid.rms = true;
    rejected([&] { t::Snapshot snapshot(invalid, kCapacity); });
    std::puts("PASS distributed 8/16/24/32/256 fixtures, tails, epochs, precision and failure oracle");
}
