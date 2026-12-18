#pragma once

#include "contract.hpp"
#include <deep_gemm/simd/mega_moe.hpp>

namespace deep_gemm::pooled::weights {

template<class T> __aicore__ inline __gm__ T* address(uint64_t pointer) {
    return reinterpret_cast<__gm__ T*>(pointer);
}

// CCE address spaces prohibit aggregate copy construction from a GM lvalue.
// The launch descriptor is immutable; explicitly copy its scalar fields.
__aicore__ inline void load_arguments(__gm__ const Arguments* in,Arguments& a) {
#define DGW_COPY(field) a.field=in->field
    DGW_COPY(w4_l1);DGW_COPY(w4_l2);DGW_COPY(w8);DGW_COPY(requests);
    DGW_COPY(req_ready);DGW_COPY(w_ready);DGW_COPY(w_done);DGW_COPY(w_free);
    DGW_COPY(req_end);DGW_COPY(last_h);DGW_COPY(w_end);
    DGW_COPY(abort_words);DGW_COPY(own_abort);DGW_COPY(error);
    DGW_COPY(scratch);DGW_COPY(timing);
    DGW_COPY(shape.hidden);DGW_COPY(shape.intermediate);DGW_COPY(shape.local_experts);
    DGW_COPY(shape.block_slots);DGW_COPY(shape.weight_slots);DGW_COPY(shape.workers);
    DGW_COPY(epoch);DGW_COPY(abort_count);DGW_COPY(timeout_cycles);
#undef DGW_COPY
}

// All W control stores bypass DCache. Invalidate only clean polling lines:
// never use a cached scalar store + whole-line clean on packed public signals.
__aicore__ inline uint32_t observe(__gm__ const uint32_t* word) {
    __asc_aicore::asc_dcci_single(const_cast<__gm__ uint32_t*>(word));
    return *reinterpret_cast<__gm__ const volatile uint32_t*>(word);
}

__aicore__ inline void publish(__gm__ uint32_t* word, uint32_t value) {
    asc_sync_data_barrier(DSB_DDR);
    asc_store_dev(word, value);
    asc_sync_data_barrier(DSB_DDR);
}

__aicore__ inline __gm__ WorkerSlot* worker_slot(const Arguments& a, uint32_t u, uint32_t worker) {
    return address<WorkerSlot>(a.scratch) + uint64_t{u} * a.shape.workers + worker;
}

__aicore__ inline bool aborted(const Arguments& a) {
    if (observe(address<uint32_t>(a.own_abort)) == a.epoch) return true;
    for (uint32_t i=0;i<a.abort_count;++i)
        if (observe(address<uint32_t>(a.abort_words)+i)==a.epoch) return true;
    return false;
}

__aicore__ inline void record_error(const Arguments& a, uint32_t worker, Error code,
                                   uint32_t u, uint32_t expected, uint32_t observed) {
    auto out=address<Timing>(a.timing)+worker;
    asc_store_dev(&out->error_code,static_cast<uint32_t>(code));
    asc_store_dev(&out->error_u,u);
    asc_store_dev(&out->error_expected,expected);
    asc_store_dev(&out->error_observed,observed);
    publish(&out->error_epoch,a.epoch);
}

// Only W worker zero writes the module's common error projection and Abort.
__aicore__ inline bool forward_error(const Arguments& a) {
    if (aborted(a)) return true;
    for (uint32_t worker=0;worker<a.shape.workers;++worker) {
        auto in=address<Timing>(a.timing)+worker;
        if (observe(&in->error_epoch)!=a.epoch) continue;
        auto out=address<ErrorRecord>(a.error);
        asc_store_dev(&out->epoch,a.epoch);
        asc_store_dev(&out->code,observe(&in->error_code));
        asc_store_dev(&out->object,observe(&in->error_u));
        asc_store_dev(&out->expected,observe(&in->error_expected));
        asc_store_dev(&out->observed,observe(&in->error_observed));
        publish(address<uint32_t>(a.own_abort),a.epoch);
        return true;
    }
    return false;
}

struct NoHooks {
    __aicore__ inline bool after_tile(const Arguments&,uint32_t,uint32_t,uint32_t,uint32_t) const {return true;}
};

// Each part owns disjoint UB until all MTE3 reads have drained. Across parts,
// MTE2, VF and MTE3 can overlap; cross-module Ready remains a full K256 tile.
template<uint32_t kPartK>
__aicore__ inline void expand_tile(__gm__ uint8_t* source,__gm__ uint8_t* output) {
    static_assert(kPartK==64 || kPartK==128 || kPartK==256);
    constexpr uint32_t parts=256/kPartK;
    constexpr uint32_t input_bytes=512*kPartK/2,output_bytes=512*kPartK;
    constexpr ub_ptr<uint8_t> packed(1,input_bytes,0);
    constexpr ub_ptr<uint8_t> expanded(1,output_bytes,parts*input_bytes);
    static_assert(parts*(input_bytes+output_bytes)<=UBSizeBytes);
    constexpr PipeEvent<PIPE_MTE2,PIPE_V> input_ready{0};
    constexpr PipeEvent<PIPE_V,PIPE_MTE3> output_ready{0};
    constexpr PipeEvent<PIPE_MTE3,PIPE_S> drained{4};
    #pragma unroll
    for (uint32_t part=0;part<parts;++part) {
        copy_gm_to_ub(packed[part],source+part*input_bytes,input_bytes,
                      asc_load_l2_cache_mode::NOTALLOC_KEEP);
        notify<PIPE_MTE2,PIPE_V>(input_ready,part);
        wait<PIPE_MTE2,PIPE_V>(input_ready,part);
        mega_moe::vf_cast_fp4_to_fp8_scaled<512*kPartK>(packed[part].ptr(),expanded[part].ptr());
        notify<PIPE_V,PIPE_MTE3>(output_ready,part);
        wait<PIPE_V,PIPE_MTE3>(output_ready,part);
        copy_ub_to_gm(output+part*output_bytes,expanded[part],1,output_bytes,output_bytes,
                      asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM);
    }
    notify<PIPE_MTE3,PIPE_S>(drained);
    wait<PIPE_MTE3,PIPE_S>(drained);
    asc_sync_data_barrier(DSB_DDR);
}

__aicore__ inline bool accept_request(const Arguments& a,uint32_t worker,uint32_t u,
                                      __gm__ WorkerSlot* state,uint32_t h) {
    const Layout layout{a.shape};
    auto req=address<const RequestHead>(a.requests+u*layout.request_stride());
    const uint32_t epoch=observe(&req->epoch),header_h=observe(&req->h);
    const uint32_t layer=observe(&req->layer),expert=observe(&req->expert),count=observe(&req->count);
    const uint32_t free=observe(address<uint32_t>(a.w_free)+u);
    Error error=Error::none;uint32_t expected=0,actual=0;
    if (epoch!=a.epoch) {error=Error::epoch;expected=a.epoch;actual=epoch;}
    else if (header_h!=h) {error=Error::generation;expected=h;actual=header_h;}
    else if (layer!=1 && layer!=2) {error=Error::layer;expected=1;actual=layer;}
    else if (expert>=a.shape.local_experts) {error=Error::expert;expected=a.shape.local_experts;actual=expert;}
    else if (!count || count>a.shape.block_slots) {error=Error::readers;expected=a.shape.block_slots;actual=count;}
    else if (free!=h-1) {error=Error::not_free;expected=h-1;actual=free;}
    if (error!=Error::none) {record_error(a,worker,error,u,expected,actual);return false;}
    asc_store_dev(&state->layer,layer);asc_store_dev(&state->expert,expert);
    asc_store_dev(&state->next_task,worker);
    publish(&state->h,h);
    return true;
}

// One scheduler turn expands at most one tile from each active u. No worker
// waits for a reader or for an unavailable request while another u can advance.
template<uint32_t kPartK=128,class Hooks=NoHooks>
__aicore__ inline void run_worker(const Arguments& a,uint32_t worker,Hooks hooks={}) {
    const Layout layout{a.shape};
    auto timing=address<Timing>(a.timing)+worker;
    const uint64_t begin=asc_get_system_cycle();
    asc_store_dev(&timing->begin,begin);
    uint64_t bytes=0,tiles=0;
    bool ended=false,failed=false;
    while (!ended && !failed) {
        if ((worker==0 ? forward_error(a) : aborted(a))) {failed=true;break;}
        if (asc_get_system_cycle()-begin>a.timeout_cycles) {
            record_error(a,worker,Error::timeout,0,0,0);failed=true;break;
        }
        const uint32_t req_end=observe(address<uint32_t>(a.req_end));
        bool all_finished=req_end==a.epoch;
        for (uint32_t u=0;u<a.shape.weight_slots && !failed;++u) {
            auto state=worker_slot(a,u,worker);
            uint32_t h=observe(&state->h);
            const uint32_t ready=observe(address<uint32_t>(a.req_ready)+u);
            if (ready>h) {
                if (ready!=h+1) {
                    record_error(a,worker,Error::generation,u,h+1,ready);failed=true;break;
                }
                if (!accept_request(a,worker,u,state,ready)) {failed=true;break;}
                h=ready;
            }
            if (h && observe(&state->completed_h)!=h) {
                const uint32_t layer=observe(&state->layer),expert=observe(&state->expert);
                const uint32_t task=observe(&state->next_task),kc=layout.k_count(layer);
                const uint32_t total=layout.n_count(layer)*kc;
                if (task<total) {
                    const uint32_t ni=task/kc,ki=task%kc;
                    auto source=address<uint8_t>(layer==1 ? a.w4_l1 : a.w4_l2)+
                        layout.source_offset(layer,expert,ni,ki);
                    auto output=address<uint8_t>(a.w8)+layout.output_offset(u,layer,ni,ki);
                    expand_tile<kPartK>(source,output);
                    if (!hooks.after_tile(a,u,h,ni,ki)) {failed=true;break;}
                    publish(address<uint32_t>(a.w_ready)+layout.ready_index(u,ni,ki),h);
                    bytes+=131072; ++tiles;
                    asc_store_dev(&state->next_task,task+a.shape.workers);
                }
                if (task>=total || task+a.shape.workers>=total)
                    publish(&state->completed_h,h);
            }
            if (worker==0 && h && observe(&state->published_h)!=h) {
                bool completed=true;
                for (uint32_t i=0;i<a.shape.workers;++i)
                    completed=completed && observe(&worker_slot(a,u,i)->completed_h)==h;
                if (completed) {
                    publish(address<uint32_t>(a.w_done)+u,h);
                    asc_store_dev(&state->published_h,h);
                }
            }
            if (req_end==a.epoch) {
                const uint32_t last=observe(address<uint32_t>(a.last_h)+u);
                if (last<h) {
                    record_error(a,worker,Error::end_generation,u,h,last);failed=true;break;
                }
                all_finished=all_finished && observe(&state->completed_h)==last;
                if (worker==0) all_finished=all_finished && observe(&state->published_h)==last;
            }
        }
        if (all_finished && !failed) ended=true;
    }
    asc_sync_pipe(PIPE_ALL);
    asc_store_dev(&timing->end,asc_get_system_cycle());
    asc_store_dev(&timing->expanded_bytes,bytes);asc_store_dev(&timing->tiles,tiles);
    publish(&timing->end_epoch,a.epoch);
    if (worker!=0) return;
    const bool reported_error=forward_error(a);
    if (failed || reported_error) return;
    for (uint32_t i=1;i<a.shape.workers;++i) {
        while (observe(&address<Timing>(a.timing)[i].end_epoch)!=a.epoch) {
            if (forward_error(a)) return;
            if (asc_get_system_cycle()-begin>a.timeout_cycles) {
                record_error(a,0,Error::timeout,0,0,i);forward_error(a);return;
            }
        }
    }
    if (!forward_error(a)) {
        // Include coordinator drain/wait in the module span; WEnd is the final publication.
        asc_store_dev(&timing->end,asc_get_system_cycle());
        publish(address<uint32_t>(a.w_end),a.epoch);
    }
}

} // namespace deep_gemm::pooled::weights
