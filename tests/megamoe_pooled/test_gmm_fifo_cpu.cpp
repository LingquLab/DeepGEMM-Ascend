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
    run_gmm_spsc_1w_dispatcher_worker<TestMemOps>(cfg);
    assert(run.step == 10);
    std::vector<uint32_t> expected;
    for (uint32_t s : {5u, 1u, 3u, 4u, 0u, 2u, 6u})
        expected.insert(expected.end(), cfg.shape.num_z_slices(), s);
    assert(run.g2 == expected);
    assert(*signal_ptr(cfg.workspace_base, cfg.regions.g_end, 0) == 1u);
    std::free(ws);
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
    test_weight_order();
    test_fifo(0u);
    test_fifo(1393u);
    std::printf("[PASS] GMM2 FIFO M%u N%u, full slices and atomic ActReady, depth 3/4\n", kBlockM, kBlockN);
}
