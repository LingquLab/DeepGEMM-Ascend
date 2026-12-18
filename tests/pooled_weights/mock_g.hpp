#pragma once
#include "fixture.hpp"
#include <deep_gemm/pooled/weights/kernel.hpp>

namespace weights_test {
using namespace deep_gemm;
using namespace deep_gemm::pooled::weights;

__aicore__ inline uint64_t observe64(__gm__ const uint64_t* word) {
    __asc_aicore::asc_dcci_single(const_cast<__gm__ uint64_t*>(word));
    return *reinterpret_cast<__gm__ const volatile uint64_t*>(word);
}

__aicore__ inline bool mock_fail(const Fixture& f,uint32_t role,uint32_t u,uint32_t code) {
    auto slot=address<MockSlot>(f.mock_slots)+u;
    publish(role==0?&slot->g0_error:&slot->g1_error,code);
    // Distinct test abort words for the two consumers; W only observes them.
    publish(address<uint32_t>(f.args.abort_words)+2+role,f.args.epoch);
    return false;
}

__aicore__ inline uint32_t request_layer(uint32_t h) {return h%2 ? 1:2;}
__aicore__ inline uint32_t request_expert(const Fixture& f,uint32_t u,uint32_t h) {
    return (u+(h-1)/2)%f.args.shape.local_experts;
}

__aicore__ inline void request(const Fixture& f,uint32_t u,uint32_t h) {
    const Layout l{f.args.shape};
    auto words=address<uint32_t>(f.args.requests+u*l.request_stride());
    asc_store_dev(words+0,f.args.epoch);asc_store_dev(words+1,h);
    asc_store_dev(words+2,request_layer(h));asc_store_dev(words+3,request_expert(f,u,h));
    asc_store_dev(words+4,uint32_t{2});
    asc_store_dev(words+5,2*u+(h-1)/2*f.args.shape.block_slots);
    asc_store_dev(words+6,2*u+1+(h-1)/2*f.args.shape.block_slots);
    auto state=address<MockSlot>(f.mock_slots)+u;
    asc_store_dev(&state->checked_tiles,uint32_t{0});
    publish(&state->current_h,h);
    publish(address<uint32_t>(f.args.req_ready)+u,h);
}

// Read the complete tile after Ready, not a checksum or a handful of samples.
__aicore__ inline bool verify_tile(const Fixture& f,uint32_t role,uint32_t u,uint32_t h,
                                  uint32_t ni,uint32_t ki) {
    const Layout l{f.args.shape};const uint32_t layer=request_layer(h);
    const uint32_t expert=request_expert(f,u,h);
    auto actual=address<uint8_t>(f.args.w8)+l.output_offset(u,layer,ni,ki);
    auto expected=address<uint8_t>(layer==1?f.expected_l1:f.expected_l2)+l.source_offset(layer,expert,ni,ki)*2;
    constexpr uint32_t chunk=16384;
    constexpr ub_ptr<uint8_t> lhs(1,chunk,0),rhs(1,chunk,chunk);
    constexpr PipeEvent<PIPE_MTE2,PIPE_S> full{6};
    for (uint32_t offset=0;offset<131072;offset+=chunk) {
        if (aborted(f.args)) return false;
        copy_gm_to_ub(lhs,actual+offset,chunk,asc_load_l2_cache_mode::NOTALLOC_KEEP);
        copy_gm_to_ub(rhs,expected+offset,chunk,asc_load_l2_cache_mode::NOTALLOC_KEEP);
        notify<PIPE_MTE2,PIPE_S>(full);wait<PIPE_MTE2,PIPE_S>(full);
        auto a=reinterpret_cast<__ubuf__ volatile uint32_t*>(lhs.ptr());
        auto b=reinterpret_cast<__ubuf__ volatile uint32_t*>(rhs.ptr());
        for (uint32_t i=0;i<chunk/4;++i)
            if (a[i]!=b[i]) return mock_fail(f,role,u,100+layer);
    }
    return true;
}

struct HoldPublication {
    Fixture fixture;
    __aicore__ inline bool after_tile(const Arguments& a,uint32_t u,uint32_t h,uint32_t n,uint32_t k) const {
        if (u || h!=1 || n || k) return true;
        publish(address<uint32_t>(fixture.hold_seen),h);
        const auto begin=asc_get_system_cycle();
        while (observe(address<uint32_t>(fixture.allow_publish))!=h) {
            if (forward_error(a)) return false;
            if (asc_get_system_cycle()-begin>a.timeout_cycles) {
                record_error(a,0,Error::timeout,u,h,0);forward_error(a);return false;
            }
        }
        return true;
    }
};

__aicore__ inline void producer_and_consumer(const Fixture& f) {
    const auto& a=f.args;const Layout l{a.shape};const auto begin=asc_get_system_cycle();
    for (uint32_t u=0;u<a.shape.weight_slots;++u) request(f,u,1);
    uint32_t finished=0;
    while (finished<a.shape.weight_slots) {
        if (aborted(a)) return;
        if (asc_get_system_cycle()-begin>a.timeout_cycles) {mock_fail(f,0,0,201);return;}
        if (observe(address<uint32_t>(f.hold_seen))==1 && !observe(address<uint32_t>(f.hold_checked))) {
            if (observe(address<uint32_t>(a.w_ready)+l.ready_index(0,0,0))==1 ||
                observe(address<uint32_t>(a.w_done))==1) {mock_fail(f,0,0,202);return;}
            publish(address<uint32_t>(f.hold_checked),1);
            publish(address<uint32_t>(f.allow_publish),1);
        }
        for (uint32_t u=0;u<a.shape.weight_slots;++u) {
            auto state=address<MockSlot>(f.mock_slots)+u;
            if (observe(&state->g0_finished)) continue;
            const uint32_t h=observe(&state->current_h),layer=request_layer(h);
            for (uint32_t n=0;n<l.n_count(layer);++n) for (uint32_t k=0;k<l.k_count(layer);++k) {
                const auto index=l.ready_index(u,n,k);
                if (observe(address<uint32_t>(a.w_ready)+index)!=h ||
                    observe(address<uint32_t>(f.seen_tiles)+index)==h) continue;
                if (!verify_tile(f,0,u,h,n,k)) return;
                publish(address<uint32_t>(f.seen_tiles)+index,h);
                asc_store_dev(&state->checked_tiles,observe(&state->checked_tiles)+1);
            }
            if (observe(address<uint32_t>(a.w_done)+u)!=h) continue;
            // WDone may have arrived after this pass scanned an earlier tile.
            // Check its publication promise using fresh Ready reads, then let the
            // next pass consume any tile missed by the earlier scan.
            for (uint32_t n=0;n<l.n_count(layer);++n) for (uint32_t k=0;k<l.k_count(layer);++k) {
                if (observe(address<uint32_t>(a.w_ready)+l.ready_index(u,n,k))!=h) {
                    mock_fail(f,0,u,203);return;
                }
            }
            if (observe(&state->checked_tiles)!=l.n_count(layer)*l.k_count(layer)) continue;
            publish(&state->g0_read_h,h);
            if (observe(&state->g1_read_h)!=h) continue;
            publish(address<uint32_t>(a.w_free)+u,h);
            if (h<f.rounds) request(f,u,h+1);
            else {publish(&state->g0_finished,1);++finished;}
        }
    }
    for (uint32_t u=0;u<a.shape.weight_slots;++u) asc_store_dev(address<uint32_t>(a.last_h)+u,f.rounds);
    publish(address<uint32_t>(a.req_end),a.epoch);
}

__aicore__ inline void delayed_consumer(const Fixture& f) {
    const auto& a=f.args;const Layout l{a.shape};const auto begin=asc_get_system_cycle();
    uint32_t finished=0;
    while (finished<a.shape.weight_slots) {
        if (aborted(a)) return;
        if (asc_get_system_cycle()-begin>a.timeout_cycles) {mock_fail(f,1,0,211);return;}
        for (uint32_t u=0;u<a.shape.weight_slots;++u) {
            auto state=address<MockSlot>(f.mock_slots)+u;
            if (observe(&state->g1_finished)) continue;
            const uint32_t h=observe(&state->g1_read_h)+1;
            if (observe(address<uint32_t>(a.w_done)+u)!=h) continue;
            if (u==0 && h==1) {
                uint64_t deadline=observe64(&state->delay_until);
                if (!deadline) {
                    deadline=asc_get_system_cycle()+f.consumer_delay_cycles;
                    asc_store_dev(&state->delay_until,deadline);
                }
                if (asc_get_system_cycle()<deadline) continue;
            }
            const uint32_t layer=request_layer(h);
            for (uint32_t n=0;n<l.n_count(layer);++n) for (uint32_t k=0;k<l.k_count(layer);++k)
                if (!verify_tile(f,1,u,h,n,k)) return;
            publish(&state->g1_read_h,h);
            if (h==f.rounds) {publish(&state->g1_finished,1);++finished;}
        }
    }
}
} // namespace weights_test
