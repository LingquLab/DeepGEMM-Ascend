// Copyright (c) 2026, DeepGEMM Ascend contributors.
// Offline integration checks for distributed fixtures and their error oracle.
#include "combine_distributed.hpp"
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
    t::require(layout.senders == c::groups(16).send && layout.row_bytes() == 1024u &&
               layout.bytes() == layout.senders * 1028u, "I5 table size");
    t::require(!layout.valid(0, 0) && !layout.valid(1, 0) && !layout.valid(17, 0) &&
               layout.valid(1, 8) && layout.valid(9, 0) && layout.valid(p::kNone, 0), "I5 binding");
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
    const uint64_t row_stride = p::return_row_stride_elems(o.hidden);
    auto* ret_bank = reinterpret_cast<uint16_t*>(base + r.return_buf.offset + p::return_bank_offset(snapshot.run.shape, epoch));
    for (uint32_t token = 0; token < o.tokens; ++token) for (uint32_t k = 0; k < o.topk; ++k) {
        const uint32_t owner = (o.rank() + token * o.topk + k) % o.world();
        auto* returned = ret_bank + uint64_t{snapshot.return_id(token, k)} * row_stride;
        for (uint32_t h = 0; h < o.hidden; ++h) returned[h] = t::bf16(t::routed(epoch, o.rank(), owner, token, k, h));
    }
    if (o.shared && !c::shared_atomic_y_eligible(snapshot.run, o.aivs)) {
        auto* sh_bank = reinterpret_cast<uint16_t*>(base + r.shared_out.offset + p::shared_out_bank_offset(snapshot.run.shape, epoch));
        for (uint32_t token = 0; token < o.tokens; ++token) for (uint32_t h = 0; h < o.hidden; ++h)
            sh_bank[uint64_t{token} * row_stride + h] =
                t::bf16(t::shared(epoch, o.rank(), o.shared, token, h));
    }
    for (uint32_t peer = 0; peer < o.world(); ++peer) *p::signal_ptr(base, r.c_return_ctrl, peer) = epoch;
    for (uint32_t b = 0; b < snapshot.nblocks; ++b) *p::signal_ptr(base, r.block_free, b) = 1u;
    *p::signal_ptr(base, r.c_end) = epoch;
    const auto groups = c::groups(o.aivs, snapshot.run.flags);
    const auto progress = c::private_layout(snapshot.run.shape.num_block_slots, o.aivs, o.world(), snapshot.run.flags);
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
            auto* returned = reinterpret_cast<uint16_t*>(
                snapshot.host_base() + snapshot.run.regions.return_buf.offset +
                p::return_bank_offset(snapshot.run.shape, epoch));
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

void test_qp_ports() {
    const uint32_t default_send = c::groups(16u).send;
    const uint32_t default_two = default_send / 4u;
    const uint32_t default_six = default_send - default_two;
    t::Options ep8;
    ep8.nnodes = 1; ep8.aivs = 16;
    t::require(!ep8.uses_mixed_ports(), "EP8 auto stays six-port");
    ep8.qp_ports = "mixed";
    t::require(ep8.uses_mixed_ports() && ep8.two_port_workers() == default_two, "EP8 explicit mixed");
    t::Options ep16;
    ep16.nnodes = 2; ep16.aivs = 16;
    t::require(ep16.uses_mixed_ports() && ep16.six_port_workers() == default_six && ep16.two_port_workers() == default_two,
               "EP16 auto uses mixed ports");
    for (uint32_t e = 0; e <= 8u; ++e)
        t::require(t::combine_shared_qp_index(e, 8u, 5u, 0u, 16u) == e, "six-port identity map");

    // EP32 auto assigns 6-port + 2-port QPs according to groups(16).send (6+2 on 8+8,
    // 8+2 on 10+6, 9+3 on 12+4), rotating across ranks so every Send worker sees balanced placement.
    t::Options ep32;
    ep32.nnodes = 4; ep32.aivs = 16;
    t::require(ep32.uses_mixed_ports() && ep32.six_port_workers() == default_six && ep32.two_port_workers() == default_two,
               "EP32 auto uses 6+2 split");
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
    t::require(!ep32.uses_mixed_ports() && ep32.six_port_workers() == default_send && ep32.two_port_workers() == 0u,
               "EP32 explicit six-port");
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
}

void test_intra_urma_modes() {
    // Default is "auto": 1 (CLOS URMA) for single-node or aivs < 32, 2 (FullMesh URMA) for nnodes >= 2 && aivs >= 32.
    t::Options o;
    t::require(o.intra_urma == "auto" && o.effective_intra_urma() == 1u && o.combine_flags() == 0u,
               "default 1-node 16-AIV resolves to CLOS URMA");
    o.nnodes = 2; o.aivs = 16;
    t::require(o.effective_intra_urma() == 1u && o.combine_flags() == 0u,
               "2-node 16-AIV auto resolves to CLOS URMA");
    o.aivs = 32;
    t::require(o.effective_intra_urma() == 2u && o.combine_flags() == p::kFlagCombineFullmesh7x1,
               "2-node 32-AIV auto resolves to FullMesh URMA");
    o.intra_urma = "mte";
    t::require(o.effective_intra_urma() == 0u && o.combine_flags() == 0u, "explicit mte");
    o.intra_urma = "0";
    t::require(o.effective_intra_urma() == 0u && o.combine_flags() == 0u, "explicit 0");
    o.intra_urma = "clos";
    t::require(o.effective_intra_urma() == 1u && o.combine_flags() == 0u, "explicit clos");
    o.intra_urma = "mesh";
    t::require(o.effective_intra_urma() == 2u && o.combine_flags() == p::kFlagCombineFullmesh7x1, "explicit mesh");

    // FullMesh standalone Snapshot + verify with shared=1 (atomic-y) and fp32+rms.
    for (bool fp32 : {false, true}) {
        t::Options fm;
        fm.nnodes = 2; fm.node_rank = 1; fm.local_rank = 5;
        fm.aivs = 32; fm.tokens = 8; fm.topk = 6; fm.hidden = 1024; fm.shared = 1;
        fm.fp32 = fp32; fm.rms = fp32;
        t::Snapshot snap(fm, kCapacity);
        t::require(snap.run.flags == p::kFlagCombineFullmesh7x1, "standalone FullMesh flag wired");
        snap.prepare(1u, 0x400000000ull);
        auto out = successful_image(snap);
        snap.verify(out);
    }

    t::Options single; single.nnodes = 1; single.aivs = 32; single.intra_urma = "mesh";
    single.validate();
    t::require(single.uses_fullmesh(), "EP8 explicit FullMesh");
    t::Options bad_aivs; bad_aivs.nnodes = 2; bad_aivs.aivs = 16; bad_aivs.intra_urma = "2";
    rejected([&] { bad_aivs.validate(); });
}

int main() {
    test_peer_table();
    test_qp_ports();
    test_intra_urma_modes();
    test_routes(); test_oracle(); test_queue_identities(); test_trace_record(); test_clock();
    t::Options invalid; invalid.nnodes = 33; rejected([&] { invalid.validate(); });
    invalid = {}; invalid.aivs = 62; rejected([&] { invalid.validate(); });
    invalid = {}; invalid.tokens = UINT32_MAX; rejected([&] { invalid.validate(); });
    invalid = {}; invalid.intra_urma = "bad"; rejected([&] { invalid.validate(); });
    invalid = {}; invalid.intra_urma = "mesh"; rejected([&] { invalid.validate(); });
    invalid = {}; invalid.qp_ports = "bad"; rejected([&] { invalid.validate(); });
    invalid = {}; invalid.hidden = 65536; invalid.fp32 = true; invalid.rms = true;
    rejected([&] { t::Snapshot snapshot(invalid, kCapacity); });
    std::puts("PASS distributed 8/16/24/32/256 fixtures, tails, epochs, precision and failure oracle");
}
