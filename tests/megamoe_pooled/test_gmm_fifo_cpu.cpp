// Copyright (c) 2026, DeepGEMM Ascend contributors.
// Run the real dispatcher with scripted W/S/D publications and synchronous
// AIC acknowledgements. Observe queue writes, independent of thread timing.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <deep_gemm/megamoe_pooled/gmm/gmm_scheduler.hpp>

using namespace deep_gemm::megamoe_pooled;

namespace {

struct Script {
    RunConfig cfg{};
    uint32_t step = 0;
    uint32_t g1_tiles = 0;
    uint32_t* held_ack = nullptr;
    std::vector<uint32_t> g2;

    void publish(const RegionEntry& region, uint32_t index, uint32_t value = 1u) {
        *signal_ptr(cfg.workspace_base, region, index) = value;
    }

    void activate(uint32_t s, bool partial = false) {
        const uint32_t count = cfg.shape.a_routed();
        const uint32_t base = act_ready_flat_idx(s, 0u, cfg.shape.a_max());
        if (cfg.w_pace_flags & 32u) {
            publish(cfg.regions.act_ready, base, count - unsigned(partial));
            return;
        }
        for (uint32_t a = 0; a < count; ++a) {
            // The first and last slices are ready, but one middle slice is missing.
            if (!partial || a != count / 2u) publish(cfg.regions.act_ready, base + a);
        }
    }

    // Advance only when the dispatcher has exhausted all issuable work.
    void idle() {
        const uint32_t n = cfg.shape.num_z_slices();
        assert(g1_tiles == (step < 9 ? 6u : 7u) * cfg.shape.a_routed());
        if (step <= 5) assert(g2.empty());
        switch (step++) {
            case 0: activate(5); break;
            case 1: activate(1); break;
            case 2: activate(3); break;
            case 3: activate(0, true); break;
            case 4: activate(2); break;  // W2[2] missing
            case 5: activate(4); break;  // fourth ready, only slot 5 may issue
            case 6: assert(g2.size() == n); activate(0); break;
            case 7: assert(g2.size() == 2 * n); publish(cfg.regions.w2_ready, 2); break;
            case 8: assert(g2.size() == 3 * n); publish(cfg.regions.x_ready, 6); break;
            case 9: assert(g2.size() == 6 * n); activate(6); break;
            default: std::abort();
        }
    }
};

struct TestMemOps {
    static inline Script* script;
    static uint32_t load32(const uint32_t* p) { return *p; }
    static uint64_t load64(const uint64_t* p) { return *p; }
    static void store32(uint32_t* p, uint32_t v) { *p = v; }
    static void barrier_ddr() {}
    static void backoff(uint64_t) { script->idle(); }

    static void store64(uint64_t* p, uint64_t v) {
        *p = v;
        auto& run = *script;
        auto* hdr = gmm_header_ptr(run.cfg);
        const uintptr_t off = uintptr_t(p) - uintptr_t(spsc_1w_ring_ptr(hdr, 0));
        if (off >= kMaxAICores * sizeof(GmmSpscSlot)) return;
        GmmTask task{};
        unpack_spsc_1w_u64(v, run.cfg.shape.num_block_slots, task);
        if (task.layer == kSpsc1WLayerShutdown) return;
        if (task.layer == 1u) {
            ++run.g1_tiles;
            if (run.g1_tiles == 7u * run.cfg.shape.a_routed()) {
                // The first tail G2 must be issued before this G1 retires.
                run.held_ack = &hdr->spsc_status[off / sizeof(GmmSpscSlot)].done_seq;
                return;
            }
        } else {
            // No tail G2 tile may overtake the last G1 tile, even after
            // every G1 job has been staged and the AIC queues are full.
            if (run.g2.size() >= 3u * run.cfg.shape.num_z_slices())
                assert(run.g1_tiles == 7u * run.cfg.shape.a_routed());
            if (run.held_ack) {
                ++*run.held_ack;
                run.held_ack = nullptr;
            }
            run.g2.push_back(task.slot);
        }
        ++hdr->spsc_status[off / sizeof(GmmSpscSlot)].done_seq;
    }
};

void test_fifo(uint32_t flags) {
    Script run;
    auto& cfg = run.cfg;
    cfg.epoch = 1;
    cfg.shape = {16u, 0u, 96u, 0u, 1024u, 1024u, 6u, 5120u, 2304u, 16u, 0u};
    cfg.pool_map = make_pool_map(4, 16, 16, 16, 16);
    cfg.reserved = (1u << 27) | (1u << 20) | (1u << 19);
    cfg.w_pace_flags = flags | kWsgPaceFlagGmm2Fifo;
    PoolPrivateSizes priv{};
    priv.g_private_bytes = gmm_private_bytes(cfg.shape.num_block_slots, 6);
    assert(build_region_table(cfg.shape, priv, cfg.regions));
    assert(valid_schedule(cfg));
    auto* ws = std::aligned_alloc(kRegionAlignBytes, cfg.regions.total_bytes);
    assert(ws);
    cfg.workspace_base = uintptr_t(ws);
    zero_local_signals_host(ws, cfg.regions);
    for (uint32_t e = 0; e < 6; ++e) {
        auto* ec = expert_count_slot_ptr(cfg.workspace_base, cfg.regions, e);
        ec->count = e == 0 ? 2 : 1;
        ec->ready_epoch = 1;
        run.publish(cfg.regions.w1_ready, e);
        if (e != 2) run.publish(cfg.regions.w2_ready, e);
    }
    for (uint32_t s = 0; s < 7; ++s) {
        block_slot_ptr(cfg.workspace_base, cfg.regions, s)->desc = {1u, s, 0u, s % 6, 0u, kBlockM};
        run.publish(cfg.regions.plan_ready, s);
        if (s != 6) run.publish(cfg.regions.x_ready, s);
    }
    run.publish(cfg.regions.nblocks, 0, 7);
    run.publish(cfg.regions.d_end, 0);
    TestMemOps::script = &run;
    alignas(512) uint8_t scratch[kTaskScratchBytes];
    run_gmm_spsc_1w_dispatcher_worker<TestMemOps>(cfg, scratch);
    assert(run.step == 10);
    std::vector<uint32_t> expected;
    for (uint32_t s : {5u, 1u, 3u, 4u, 0u, 2u, 6u})
        expected.insert(expected.end(), cfg.shape.num_z_slices(), s);
    assert(run.g2 == expected);
    assert(*signal_ptr(cfg.workspace_base, cfg.regions.g_end, 0) == 1u);
    std::free(ws);
}

// Replay each worker's SPSC queue. Alternate between one completion and
// retiring the entire published prefix to exercise coalesced done_seq.
struct ReplayMemOps {
    static inline RunConfig* run;
    static inline std::vector<uint64_t> words;
    static inline uint32_t burst;
    static inline uint32_t idle;
    static inline uint32_t probes;
    static inline uint32_t routed_s, routed_g2;
    static constexpr uint32_t shared = 1024u / kBlockM;
    static constexpr uint32_t release_w2 = 48u;
    static constexpr uint32_t release_rest = 64u;
    static uint32_t load32(const uint32_t* p) {
        const auto& cfg = *run;
        const auto& r = cfg.regions.g_private;
        const uint64_t offset = uintptr_t(p) - uintptr_t(wsg_done_ptr(cfg.workspace_base, r, 0u));
        if (offset >= kWsgDoneBytes || offset % kWsgDoneStride) return *p;
        const uint32_t w = offset / kWsgDoneStride;
        auto* ring = task_ring_ptr(cfg.workspace_base, r, kUnifiedGRingLine + w, cfg.w_pace_flags);
        uint32_t seq = *p;
        for (uint32_t n = 0; n < burst; ++n) {
            const uint64_t word = ring[seq & kUnifiedRingMask];
            if ((word >> 56u) != unified_epoch8(seq + 1u)) break;
            if (burst == 3u && probes < release_rest) {
                if (w >= kWsgSBase && !(word & (1ull << 31u))) ++routed_s;
                if (w >= kWsgWBase && w < kWsgSBase && probes < release_w2 &&
                    (word & 127u) == 3u) break;  // Hold all W2[1] partitions.
            }
            words.push_back(w);
            words.push_back(word);
            ++seq;
        }
        *wsg_done_ptr(cfg.workspace_base, r, w) = seq;
        return seq;
    }
    static uint64_t load64(const uint64_t* p) {
        // Delay slot zero for four scans. Other blocks must progress.
        if (burst == 5u && p == wsg_input_ptr(run->workspace_base, run->regions.g_private, 0u)) {
            if (++probes <= 4u) return 0u;
            assert(probes == 5u && !words.empty());
        }
        if (burst == 3u) {
            // Admit one block of expert 0 first. Then reveal two more and
            // one of expert 1. The fourth full S mask alone cannot trigger G2.
            const auto slot = p - wsg_input_ptr(run->workspace_base, run->regions.g_private, 0u);
            if (slot == shared + 2u) {
                ++probes;
                if (probes == release_w2) {
                    assert(routed_s == 4u * run->shape.a_routed() && !routed_g2);
                    assert(*signal_ptr(run->workspace_base, run->regions.w2_ready, 0u));
                    assert(!*signal_ptr(run->workspace_base, run->regions.w2_ready, 1u));
                }
                if (probes == release_rest) assert(routed_g2 == run->shape.num_z_slices());
            }
            if (slot > shared && probes < release_rest) {
                if (probes < 16u || (slot != shared + 1u && slot != shared + 6u && slot != shared + 12u))
                    return 0u;
            }
        }
        return *p;
    }
    static void store32(uint32_t* p, uint32_t v) { *p = v; }
    static void store64(uint64_t* p, uint64_t v) {
        if (burst == 3u && probes < release_rest) {
            auto* base = unified_line_u64(run->workspace_base, run->regions.g_private, kUnifiedGRingLine);
            const auto off = uintptr_t(p) - uintptr_t(base);
            if (off < kWsgWBase * kSignalStrideBytes && ((v >> 50u) & 7u) == 2u) {
                assert(probes >= release_w2 && (v & 511u) == shared);
                ++routed_g2;
            }
        }
        *p = v;
    }
    static void barrier_ddr() {}
    static void backoff(uint64_t) { assert(++idle < 10000u); }
};

std::vector<uint64_t> replay_wsg(uint32_t burst, bool interleaved) {
    Script script;
    auto& cfg = script.cfg;
    cfg.epoch = 1u;
    constexpr uint32_t per_expert = 1024u / kBlockM;
    constexpr uint32_t blocks = per_expert * 7u;
    cfg.shape = {16u, 0u, 96u, 1u, 1024u, 1024u, 6u, 5120u, 2304u, blocks, 0u};
    cfg.pool_map = make_pool_map(32, 16, 16, 16, 16);
    if (burst == 4u) cfg.flags |= kFlagSwigluEmitEarlyShared;
    if (interleaved) {
        for (uint32_t w = 0; w < 32; ++w) cfg.pool_map.aic_local_id[w] = (w % 16u) * 2u + w / 16u;
    }
    cfg.w_pace_flags = kWsgPaceFlagUnifiedSched | kWsgPaceFlagGmm2Fifo;
    cfg.reserved = (1u << 27) | (1u << 19) | (1u << 20) | kGmmOptWPoolRing3;
    PoolPrivateSizes priv{};
    priv.g_private_bytes = gmm_private_bytes(blocks, 6);
    auto& r = cfg.regions;
    assert(build_region_table(cfg.shape, priv, r) && valid_schedule(cfg));
    auto* ws = std::aligned_alloc(kRegionAlignBytes, r.total_bytes);
    assert(ws);
    cfg.workspace_base = uintptr_t(ws);
    zero_local_signals_host(ws, r);
    for (uint32_t e = 0; e < 6; ++e) {
        auto* ec = expert_count_slot_ptr(cfg.workspace_base, r, e);
        ec->count = per_expert;
        ec->ready_epoch = cfg.epoch;
    }
    for (uint32_t s = 0; s < blocks; ++s) {
        const bool shared = s < per_expert;
        const uint32_t e = shared ? kNone : (s - per_expert) % 6u;
        const uint32_t first = (shared ? s : (s - per_expert) / 6u) * kBlockM;
        block_slot_ptr(cfg.workspace_base, r, s)->desc = {1u, s, uint32_t(shared), e, first, kBlockM};
        script.publish(r.plan_ready, s);
        script.publish(r.x_ready, s);
        // Wave-0 must work even when S has yet to publish the first slots.
        if (burst != 4u || s >= wsg::kFirstWindow)
            *wsg_input_ptr(cfg.workspace_base, r.g_private, s) = wsg_pack_input(1u, e, first, kBlockM);
    }
    script.publish(r.nblocks, 0, blocks);
    script.publish(r.d_end, 0);
    ReplayMemOps::run = &cfg;
    ReplayMemOps::words.clear();
    ReplayMemOps::idle = ReplayMemOps::probes = 0u;
    ReplayMemOps::routed_s = ReplayMemOps::routed_g2 = 0u;
    ReplayMemOps::burst = burst;
    run_gmm_dispatcher_worker<ReplayMemOps>(cfg);
    if (burst == 4u) {
        uint32_t started = 0u;
        const auto& words = ReplayMemOps::words;
        for (size_t i = 0; i < words.size(); i += 2u) {
            const uint32_t w = words[i];
            if (w >= 32u || (started & (1u << w))) continue;
            started |= 1u << w;
            GmmTask first{};
            assert(unified_wave0_task_for_worker(cfg, w, first));
            assert(words[i+1] == unified_pack_g_u64(first.slot, first.gen, first.expert, first.first,
                                                   first.valid, first.n_tile, first.layer, first.kind, first.flags, 1u));
        }
        assert(started == 0xffffffffu);
        auto disabled = cfg;
        disabled.reserved |= kGmmOptSpsc1WNoAicSelfStart;
        assert(!wsg::wave0_enabled(disabled));
    }
    if (burst == 3u) assert(ReplayMemOps::probes == ReplayMemOps::release_rest);
    if (burst == 5u) assert(ReplayMemOps::probes == 5u);
    for (auto region : {r.g_end, r.w_end, r.s_end}) assert(*signal_ptr(cfg.workspace_base, region, 0u) == 1u);
    for (uint32_t s = 0; s < blocks; ++s) assert(*signal_ptr(cfg.workspace_base, r.g_done, s) == 1u);
    uint32_t total = 0u;
    for (uint32_t w = 0; w < 32; ++w) total += *wsg_done_ptr(cfg.workspace_base, r.g_private, w);
    assert(total == 1064u);
    std::free(ws);
    return ReplayMemOps::words;
}

void test_wsg_simt_replay() {
    for (bool interleaved : {false, true}) {
        for (uint32_t burst : {1u, 2u, 3u, 4u, 5u}) {
            const auto stream = replay_wsg(burst, interleaved);
            uint32_t seen[3][56]{};
            uint32_t w_count = 0;
            constexpr uint32_t strips[] = {4608u / kBlockN * 160u, 5120u / kBlockN * 72u};
            bool covered[2][6][strips[0]]{};
            bool first_g = true;
            for (size_t i = 0; i < stream.size(); i += 2) {
                const uint32_t w = stream[i];
                const uint64_t word = stream[i+1];
                if (w >= kWsgWBase && w < kWsgSBase) {
                    ++w_count;
                    UnifiedWTask task{};
                    unified_unpack_w_u64(word, task);
                    assert(!task.shutdown && task.expert < 6u && task.slot == task.expert % 3u);
                    assert(task.strip_begin < task.strip_end && task.strip_end <= strips[task.layer]);
                    for (uint32_t j = task.strip_begin; j < task.strip_end; ++j) {
                        auto& bit = covered[task.layer][task.expert][j];
                        assert(!bit);
                        bit = true;
                    }
                    continue;
                }
                const uint32_t slot = word & 511u;
                const uint32_t phase = w >= kWsgSBase ? 1u : ((word >> 51u) & 1u) * 2u;
                const uint32_t tile = w >= kWsgSBase ? ((word >> 25u) & 63u) : ((word >> 43u) & 127u);
                if (first_g && w < kWsgWBase) {
                    if (burst == 5u) assert(slot != 0u);
                    first_g = false;
                }
                assert(slot < 7u * 1024u / kBlockM && tile < 32);
                assert(!(seen[phase][slot] & (1u << tile)));
                seen[phase][slot] |= 1u << tile;
            }
            assert(w_count == 192);
            for (uint32_t l = 0; l < 2; ++l)
                for (uint32_t e = 0; e < 6; ++e)
                    for (uint32_t j = 0; j < strips[l]; ++j) assert(covered[l][e][j]);
            for (uint32_t s = 0; s < 7u * 1024u / kBlockM; ++s) {
                assert(seen[0][s] == wsg::expected_mask(4608 / kBlockN));
                assert(seen[1][s] == seen[0][s]);
                assert(seen[2][s] == wsg::expected_mask(5120 / kBlockN));
            }
        }
    }
    std::printf("[PASS] WSG SIMT replay M%u, sequential and interleaved worker IDs\n", kBlockM);
}


void test_fifo_batch() {
    Gmm2ReadyFifo fifo;
    fifo.g1_issued = 6;
    uint64_t masks[2][2] = {{0x18, 0x6}, {0x1, 0x1}};
    uint32_t pending = 3u;
    auto done = [](uint32_t) { return true; };
    fifo.collect(pending, masks, 2u, done);
    fifo.collect(pending, masks, 3u, done);
    fifo.collect(pending, masks, 3u, done);
    assert(!pending && fifo.ready == 6u);
    for (uint32_t slot : {0u, 64u, 3u}) {
        assert(fifo.can_admit(false, 6u) && fifo.next_slot() == slot);
        ++fifo.admitted;
    }
    assert(!fifo.can_admit(false, 6u) && !fifo.can_admit(true, 7u));
    for (uint32_t slot : {4u, 65u, 66u}) {
        assert(fifo.can_admit(true, 6u) && fifo.next_slot() == slot);
        ++fifo.admitted;
    }
    assert(!fifo.can_admit(true, 6u));
}

void test_weight_order() {
    for (uint32_t l = 1; l <= kUnifiedMaxExperts; ++l) {
        for (bool alt : {false, true}) {
            for (uint32_t ring : {2u, 3u}) {
                uint32_t next[2] = {};
                for (uint32_t t = 0; t < l * 2; ++t) {
                    uint32_t layer, e;
                    decode_weight_task(t, l, alt, ring, layer, e);
                    assert(layer < 2 && e == next[layer]);
                    ++next[layer];
                    if (layer == 1 && e >= ring) assert(next[0] == l);
                }
                assert(next[0] == l && next[1] == l);
            }
        }
    }
}

}  // namespace

int main() {
    test_fifo_batch();
    test_wsg_simt_replay();
    test_weight_order();
    test_fifo(0u);
    test_fifo(1393u);
    std::printf("[PASS] GMM2 FIFO M%u N%u, full slices and atomic ActReady, depth 3/4\n", kBlockM, kBlockN);
}
