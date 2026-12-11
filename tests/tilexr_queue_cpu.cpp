// Compile with the TileXR SDK headers and its existing UDMA CPU kernel_operator.h stub.
// Device copies/events are synchronous here; this does not simulate NPU ordering.
#include <kernel_operator.h>
#include <deep_gemm/ascend.hpp>
#include <array>
#include <cassert>
#include <cstring>
#include <limits>
#include <vector>

enum Pipe { PIPE_S, PIPE_MTE3 };
constexpr int DSB_UB = 1;
template <typename T> void asc_store_dev(T* ptr, T value) { *ptr = value; }
inline void asc_copy_ub2gm_align(uint8_t* dst, const uint8_t* src, uint32_t, uint32_t bytes,
                               deep_gemm::asc_store_l2_cache_mode, uint32_t, uint32_t) { std::memcpy(dst, src, bytes); }
namespace deep_gemm {
template <Pipe, Pipe> struct PipeEvent { uint32_t id; };
template <Pipe A, Pipe B> void notify(PipeEvent<A, B>) {}
template <Pipe A, Pipe B> void wait(PipeEvent<A, B>) {}
}

#include <deep_gemm/ep64_dispatch/combine_tilexr.hpp>
#include <deep_gemm/ep64_dispatch/token_writer_tilexr.hpp>

using namespace deep_gemm::ep64_dispatch;
namespace tc = deep_gemm::ep64_dispatch::tilexr_combine;
template <typename T> static uint64_t address(T* ptr) { return reinterpret_cast<uint64_t>(ptr); }

struct Queue {
    uint32_t head, tail, count = 0, sq_db = 0, cq_tail = 7, cq_db = 0, produced = 7, hardware_head;
    std::vector<uint8_t> sq = std::vector<uint8_t>(TileXR::TILEXR_UDMA_SQ_BB_COUNT * 64);
    std::vector<TileXR::UDMACqeCtx> cq = std::vector<TileXR::UDMACqeCtx>(TileXR::TILEXR_UDMA_CQ_DEPTH);
    TileXR::UDMAWQCtx wq{};
    TileXR::UDMACQCtx scq{};
    explicit Queue(uint32_t initial) : head(initial), tail(initial), hardware_head(initial) {
        wq.bufAddr = address(sq.data());
        wq.headAddr = address(&head); wq.tailAddr = address(&tail);
        wq.wqeCntAddr = address(&count); wq.dbAddr = address(&sq_db);
        wq.depth = TileXR::TILEXR_UDMA_SQ_BB_COUNT; wq.baseBkShift = 6;
        wq.dbMode = TileXR::UDMADBMode::SW_DB;
        scq.bufAddr = address(cq.data()); scq.tailAddr = address(&cq_tail);
        scq.dbAddr = address(&cq_db); scq.baseBkShift = 6;
        scq.depth = TileXR::TILEXR_UDMA_CQ_DEPTH;
    }
    void complete_to(uint32_t end) {
        while (hardware_head != end) {
            // Published payloads produce a CQE only at a requested checkpoint.
            // A future entry represents the synchronous Dispatch call below.
            const auto sqe = reinterpret_cast<const TileXR::UDMASqeCtx*>(
                sq.data() + uint64_t{hardware_head % wq.depth} * 64);
            if (static_cast<int32_t>(head - hardware_head) > 0 &&
                (sqe->flag & TileXR::TILEXR_UDMA_SQE_FLAG_COMPLETION) == 0) {
                ++hardware_head;
                continue;
            }
            auto& cqe = cq[produced % cq.size()];
            cqe = {};
            cqe.owner = ((produced / cq.size()) & 1) == 0;
            cqe.entryIdx = hardware_head % wq.depth;
            ++hardware_head; ++produced;
        }
    }
};

struct Fixture {
    Queue shared, fullmesh;
    TileXR::UDMAInfo info{};
    std::vector<TileXR::UDMAWQCtx> wqs{64 * 64};
    std::vector<TileXR::UDMACQCtx> cqs{64 * 64};
    std::vector<TileXR::UDMAMemInfo> mem{64 * 64};
    std::array<std::array<uint64_t, 32>, 64> remote{}, mapped{};
    std::array<std::array<uint64_t, 2>, 64> eids{};
    std::array<TileXRChannel, 64> peers{};
    explicit Fixture(uint32_t initial = 100) : shared(initial), fullmesh(900) {
        info.qpNum = 64; info.sqPtr = address(wqs.data());
        info.scqPtr = address(cqs.data()); info.memPtr = address(mem.data());
        for (uint32_t peer : {1u, 9u, 33u, 41u}) {
            const uint32_t qp = tilexr_peer_owner(peer);
            const auto index = peer * 64 + qp;
            const auto& q = peer == 1 ? fullmesh : shared;
            wqs[index] = q.wq; cqs[index] = q.scq;
            mem[index].addr = address(remote[peer].data());
            mem[index].len = sizeof(remote[peer]);
            mem[index].eidAddr = address(eids[peer].data());
            mem[index].tpn = 1000 + peer;
            peers[peer] = {address(&info), address(remote[peer].data()), sizeof(remote[peer]),
                           peer, qp, address(mapped[peer].data())};
        }
    }
    uint64_t channel(uint32_t peer) { return address(&peers[peer]); }
};

static void test_sparse_checkpoint_and_nonblocking_drain(uint32_t initial) {
    Fixture f(initial);
    alignas(32) std::array<uint8_t, tc::kBatchRows * tc::kWqeBytes> scratch{};
    tc::State state{};
    tc::Jetty jetty(&state, scratch.data(), f.peers.data(), 0, 9);
    jetty.select_peer(9);
    jetty.begin_stage(state.head);
    uint64_t values[4] = {1, 2, 3, 4};
    for (uint32_t i = 0; i < 7; ++i)
        state.head = jetty.write_at(state.head, i % 2 ? 41 : 9, 0, values, sizeof(values), 4);
    jetty.checkpoint_last_write();
    for (uint32_t i = 0; i < 7; ++i) {
        const auto wqe = reinterpret_cast<const TileXR::UDMASqeCtx*>(scratch.data() + 64 * i);
        assert(wqe->flag == (i == 6 ? TileXR::TILEXR_UDMA_SQE_FLAG_ORDERED_COMPLETION : 0));
        assert(wqe->opcode == static_cast<uint32_t>(TileXR::UDMAOpcode::WRITE));
    }
    jetty.flush_stage(); jetty.commit();
    assert(f.shared.count == 1 && jetty.submitted_rows == 28);
    auto drain = jetty.close();
    // Final reduction may overwrite all UB state while the captured drain waits.
    state = {}; scratch.fill(0);
    assert(!drain.poll_ready() && f.shared.tail == initial);
    f.shared.complete_to(initial + 7);
    assert(f.shared.produced == 8);  // One CQE confirms seven payload WQEs.
    // A checkpoint can cover a requested intermediate SQ position as well.
    bool ready = false;
    assert(unified_poll_ready(&f.info, 9, 9, initial + 3, ready) == 0 && ready);
    assert(drain.poll_ready() && f.shared.tail == initial + 7);
    assert(f.shared.cq_tail == 8);
    // Rechecking an older target must not consume another completion.
    ready = false;
    assert(unified_poll_ready(&f.info, 9, 9, initial + 3, ready) == 0 && ready);
    assert(f.shared.cq_tail == 8);
}

static void submit(tc::Jetty& jetty) {
    jetty.checkpoint_last_write(); jetty.flush_stage(); jetty.commit();
}

static void test_unsignaled_doorbells(uint32_t initial) {
    Fixture f(initial);
    alignas(32) std::array<uint8_t, tc::kBatchRows * tc::kWqeBytes> scratch{};
    tc::State state{};
    tc::Jetty jetty(&state, scratch.data(), f.peers.data(), 0, 9);
    uint64_t values[4] = {1, 2, 3, 4};
    for (uint32_t batch = 0; batch < 3; ++batch) {
        jetty.select_peer(batch % 2 ? 41 : 9);
        assert(state.sq_end == initial);  // Selecting the shared alias does not signal.
        jetty.begin_stage(state.head);
        for (uint32_t i = 0; i < 2; ++i)
            state.head = jetty.write_at(state.head, 9, 0, values, sizeof(values), 4);
        if (batch == 2) jetty.checkpoint_last_write();
        jetty.flush_stage(); jetty.commit();
        assert(f.shared.count == (batch == 2 ? 1u : 0u));
        assert((static_cast<int32_t>(state.head - state.sq_end) > 0) == (batch != 2));
        f.shared.complete_to(initial + 2 * (batch + 1));
        assert(f.shared.produced == (batch == 2 ? 8u : 7u));
    }
    assert(jetty.submitted_rows == 24 && f.shared.head == initial + 6);
    auto drain = jetty.close();
    assert(drain.poll_ready() && f.shared.tail == initial + 6);
}
static void append(tc::Jetty& jetty, uint32_t peer, const uint64_t* src) {
    jetty.state->head = jetty.write_at(jetty.state->head, peer, 0, src, sizeof(*src));
}

static void test_dispatch_retires_unsignaled_combine(uint32_t initial) {
    Fixture f(initial);
    alignas(32) std::array<uint8_t, tc::kBatchRows * tc::kWqeBytes> scratch{};
    alignas(32) std::array<uint8_t, urma::kDispatchWriteWorkspaceBytes> dispatch_scratch{};
    tc::State state{};
    tc::Jetty jetty(&state, scratch.data(), f.peers.data(), 0, 9);
    urma::TokenWriter writer;
    assert(writer.init(dispatch_scratch.data(), dispatch_scratch.size()) == 0);
    uint64_t value = 42;
    jetty.select_peer(9); jetty.begin_stage(state.head);
    append(jetty, 9, &value); append(jetty, 41, &value);
    jetty.flush_stage(); jetty.commit();
    assert((static_cast<int32_t>(state.head - state.sq_end) > 0) && f.shared.count == 0);
    // The following Dispatch WRITE is the first signaled WQE on the shared SQ.
    f.shared.complete_to(initial + 3);
    assert(writer.post_contiguous_batch(f.channel(9), 0, 128,
        reinterpret_cast<uint8_t*>(&value), sizeof(value), &value) == 0);
    assert(f.shared.tail == initial + 3 && f.shared.cq_tail == 8);
    jetty.select_peer(41);
    assert(state.head == initial + 3 && state.sq_end == initial + 3);
    assert(!(static_cast<int32_t>(state.head - state.sq_end) > 0));
    jetty.begin_stage(state.head); append(jetty, 41, &value); submit(jetty);
    f.shared.complete_to(initial + 4);
    assert(jetty.poll() == initial + 4 && jetty.submitted_rows == 3);
    assert(f.shared.count == 2);
    jetty.close();
}

static void test_switch_queues_and_nonzero_frontiers() {
    Fixture f;
    alignas(32) std::array<uint8_t, tc::kBatchRows * tc::kWqeBytes> scratch{};
    tc::State state{}; tc::Jetty jetty(&state, scratch.data(), f.peers.data(), 0, 1);
    uint64_t value = 42;
    jetty.select_peer(1); assert(state.head == 900);
    jetty.begin_stage(state.head); append(jetty, 1, &value); submit(jetty);
    f.fullmesh.complete_to(901);
    jetty.select_peer(33);  // Retires FullMesh before replacing its cursor.
    assert(f.fullmesh.tail == 901 && state.head == 100);
    jetty.begin_stage(state.head); append(jetty, 33, &value); submit(jetty);
    f.shared.complete_to(101);
    assert(jetty.poll() == 101 && f.shared.tail == 101);
    assert(jetty.submitted_rows == 2);
    jetty.close();
}

static void test_aliases_and_dispatch_interleave(uint32_t initial) {
    Fixture f(initial);
    alignas(32) std::array<uint8_t, tc::kBatchRows * tc::kWqeBytes> scratch{};
    alignas(32) std::array<uint8_t, urma::kDispatchWriteWorkspaceBytes> dispatch_scratch{};
    tc::State state{}; tc::Jetty jetty(&state, scratch.data(), f.peers.data(), 0, 9);
    urma::TokenWriter writer; assert(writer.init(dispatch_scratch.data(), dispatch_scratch.size()) == 0);
    uint64_t value = 42;
    jetty.select_peer(9); jetty.begin_stage(state.head);
    append(jetty, 9, &value);
    assert(jetty.same_queue(41));  // Two destinations import the same physical QP.
    append(jetty, 41, &value); submit(jetty);
    f.shared.complete_to(initial + 3);
    // Dispatch advances and retires this SQ between two Combine batches.
    assert(writer.post_contiguous_batch(f.channel(9), 0, 128,
        reinterpret_cast<uint8_t*>(&value), sizeof(value), &value) == 0);
    assert(writer.drain_window(f.channel(9)) == 0);
    assert(f.shared.head == initial + 3 && f.shared.tail == initial + 3);
    assert(jetty.poll() == initial + 2);  // Already retired; do not consume a future CQE.
    jetty.select_peer(41); assert(state.head == initial + 3);
    jetty.begin_stage(state.head); append(jetty, 41, &value); submit(jetty);
    f.shared.complete_to(initial + 4);
    assert(jetty.poll() == initial + 4 && jetty.submitted_rows == 3);
    jetty.close();
}

static void test_ready_uses_peer_memory() {
    Fixture f;
    alignas(32) std::array<uint8_t, urma::kDispatchWriteWorkspaceBytes> scratch{};
    urma::TokenWriter writer; assert(writer.init(scratch.data(), scratch.size()) == 0);
    uint64_t payload = 42, ready = 123;
    f.shared.complete_to(101);
    assert(writer.post_contiguous_batch(f.channel(9), 0, 128,
        reinterpret_cast<uint8_t*>(&payload), sizeof(payload), &ready) == 0);
    assert(f.mapped[9][16] == ready && f.remote[9][16] == 0);
    assert(f.shared.count == 1);  // Control does not create a second URMA WQE.
}

static void test_destination_owners() {
    for (uint32_t world : {16u, 64u})
        for (uint32_t rank = 0; rank < world; ++rank) {
            std::array<uint32_t, 64> writers{};
            for (uint32_t core = 0; core < 32; ++core)
                for (uint32_t peer = core; peer < world; peer += 32)
                    if (peer != rank) {
                        assert(tilexr_peer_owner(peer) == core);
                        ++writers[peer];
                    }
            for (uint32_t peer = 0; peer < world; ++peer)
                assert(writers[peer] == (peer == rank ? 0u : 1u));
        }
}

int main() {
    test_destination_owners();
    test_switch_queues_and_nonzero_frontiers();
    test_aliases_and_dispatch_interleave(100);
    test_aliases_and_dispatch_interleave(std::numeric_limits<uint32_t>::max() - 1);
    test_ready_uses_peer_memory();
    test_sparse_checkpoint_and_nonblocking_drain(100);
    test_sparse_checkpoint_and_nonblocking_drain(TileXR::TILEXR_UDMA_SQ_BB_COUNT - 3);
    test_sparse_checkpoint_and_nonblocking_drain(std::numeric_limits<uint32_t>::max() - 3);
    test_unsignaled_doorbells(100);
    test_unsignaled_doorbells(TileXR::TILEXR_UDMA_SQ_BB_COUNT - 3);
    test_unsignaled_doorbells(std::numeric_limits<uint32_t>::max() - 3);
    test_dispatch_retires_unsignaled_combine(100);
    test_dispatch_retires_unsignaled_combine(std::numeric_limits<uint32_t>::max() - 1);
}
