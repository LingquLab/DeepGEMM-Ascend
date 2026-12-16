#pragma once
// 仅用于 Dispatch 微基准。按 BB 计 SQ，按有序批次计 CQ。
#include <deep_gemm/ep64_dispatch/mega_moe.hpp>

namespace deep_gemm::ep64_dispatch::probe {
using namespace TileXR;
constexpr uint32_t MB=1u<<20, kSF=3*MB, kMock=51*MB, kMeta=53*MB;
constexpr uint32_t kMaxBB=256, kHeader=48;
static_assert(sizeof(UDMASqeCtx)==48 && sizeof(UDMASgeCtx)==16);
static_assert(sizeof(UDMAMemInfo)==40 && __builtin_offsetof(UDMAMemInfo,eidAddr)==32);
struct Job {
    uint32_t peer, dst, bb, count, src[4], bytes[4], pack, flag, pad[2];
};
struct Pack { uint32_t dst, meta, n, route[9]; };
struct Batch { uint32_t core, stage, slot, first, n, bb, pad[2]; };
struct Rx { uint32_t src, ready, rows, out, local, expert, owner, pad, pos[16]; };
struct Plan {
    uint32_t world, rank, bs, send, recv, meta, shared, gate, split, sentinel, nb, nr, trace, pad[3];
    Job jobs[4096];
    Pack packs[2048];
    Batch batches[256];
    Rx rx[512];
};
static_assert(sizeof(Plan)==(16+4096*16+2048*12+256*8+512*24)*4);
using Byte = __gm__ uint8_t*;
using Log = __gm__ uint64_t*;

__aicore__ inline uint64_t now() { return asc_get_system_cycle(); }
__aicore__ inline void vector_done() {
    notify<PIPE_V,PIPE_S>(PipeEvent<PIPE_V,PIPE_S>{5});
    wait<PIPE_V,PIPE_S>(PipeEvent<PIPE_V,PIPE_S>{5});
}

// 与 MoonEP DispatchPatchWriteWqeBatchVf 相同的批量 UB patch 思路。
// 一个 warp 一条 WQE，lane 0..15 分别填写连续的 64-bit 字。
template<bool fuse>
__simt_vf__ __aicore__ __launch_bounds__(256)
void patch(__gm__ Plan* plan, __gm__ Job* jobs, uint32_t n, __ubuf__ uint64_t* ub,
           Byte base, __gm__ TileXRChannel* peers, __gm__ UDMAInfo* info,
           uint32_t qp, uint32_t head, uint32_t token, uint32_t depth, uint32_t build) {
    constexpr uint32_t width=fuse ? 16 : 32;
    const uint32_t lane=threadIdx.x%width;
    for (uint32_t i=threadIdx.x/width;i<n;i+=256/width) {
        auto j=jobs+i;
        if (build && lane<(j->count==1 ? 8u : 16u)) {
            const uint32_t pe=j->peer, h=head+j->bb;
            const uint64_t remote=(info ? peers[pe].remote_base : reinterpret_cast<uint64_t>(base))+j->dst;
            auto m=info ? reinterpret_cast<__gm__ UDMAMemInfo*>(info->memPtr)+(pe*info->qpNum+qp) :
                reinterpret_cast<__gm__ UDMAMemInfo*>(base+62*MB)+pe;
            uint64_t v=0;
            if (lane==0) {
                v=(h%depth) | (uint64_t(j->flag)<<16) | (uint64_t(m->tokenValueValid)<<28) |
                  (uint64_t(m->rmtJettyType)<<29) | (uint64_t(1-((h/depth)&1))<<31) |
                  (uint64_t(m->targetHint)<<32) | (uint64_t(UDMAOpcode::WRITE)<<40);
            } else if (lane==1) {
                v=(m->tpn&0xffffffu) | (uint64_t(j->count)<<24) | (uint64_t(m->tid&0xfffffu)<<32);
            } else if (lane<4) {
                v=reinterpret_cast<__gm__ uint64_t*>(m->eidAddr)[lane-2];
            } else if (lane==4) v=m->rmtTokenValue;
            else if (lane==5) v=remote;
            else if ((lane-6)/2<j->count) {
                const uint32_t k=(lane-6)/2;
                v=lane%2 ? reinterpret_cast<uint64_t>(base+j->src[k]) : (uint64_t(token)<<32)|j->bytes[k];
            }
            ub[j->bb*8+lane]=v;
        }
        if ((fuse || !build) && j->pack) {
            auto p=plan->packs+j->pack-1;
            for (uint32_t t=lane;t<p->n*20;t+=width) {
                const uint32_t row=t/20, r=p->route[row];
                auto source=reinterpret_cast<__gm__ uint64_t*>(base+kSF)+(r/6)*20;
                asc_stcg(reinterpret_cast<__gm__ uint64_t*>(base+p->dst)+t,asc_ldcg(source+t%20));
            }
            if (p->meta && lane<p->n) {
                uint32_t r=p->route[lane];
                uint32_t weight=asc_ldcg(reinterpret_cast<__gm__ uint32_t*>(base+6*MB+32768)+r);
                asc_stcg(reinterpret_cast<__gm__ uint64_t*>(base+p->dst)+20*p->n+lane,
                         (uint64_t(weight)<<32)|((r%6)*512+r/6));
            }
        }
    }
    asc_threadfence();
}

template<int builder>
__aicore__ inline void scalar(__gm__ Job* jobs, uint32_t n, __ubuf__ uint8_t* ub, Byte base,
                             __gm__ TileXRChannel* peers,__gm__ UDMAInfo* info,uint32_t qp,
                             uint32_t head,uint32_t token,uint32_t depth) {
    uint32_t previous[2]={~0u,~0u};
    __ubuf__ UDMASqeCtx* cached[2]={nullptr,nullptr};
    for (uint32_t i=0;i<n;++i) {
        auto j=jobs+i;
        auto ptr=ub+64*j->bb;
        auto sqe=reinterpret_cast<__ubuf__ UDMASqeCtx*>(ptr);
        const uint32_t pe=j->peer,h=head+j->bb;
        auto addr=(info ? reinterpret_cast<Byte>(peers[pe].remote_base) : base)+j->dst;
        if (builder==1 && pe==previous[pe%2]) {
            for (uint32_t u=0;u<6;++u)
                reinterpret_cast<__ubuf__ uint64_t*>(sqe)[u]=reinterpret_cast<__ubuf__ uint64_t*>(cached[pe%2])[u];
            sqe->sqeBbIdx=h%depth;
            sqe->owner=1-((h/depth)&1);
            sqe->flag=j->flag;
            sqe->rmtAddrLOrTokenId=uint32_t(reinterpret_cast<uint64_t>(addr));
            sqe->rmtAddrHOrTokenValue=uint32_t(reinterpret_cast<uint64_t>(addr)>>32);
            if (j->count>1) UDMAClearWqeScratch(ptr+64,64);
        } else {
            auto m=info ? UDMAGetRemoteMemInfo(info,pe,qp) : reinterpret_cast<__gm__ UDMAMemInfo*>(base+62*MB)+pe;
            UDMAClearWqeScratch(ptr,j->count==1 ? 64 : 128);
            UDMAFillSqeCtx<UDMAOpcode::WRITE>(sqe,addr,m,h,j->flag);
            previous[pe%2]=pe;
            cached[pe%2]=sqe;
        }
        sqe->sgeNum=j->count;
        for (uint32_t k=0;k<j->count;++k)
            UDMAFillSgeCtx(reinterpret_cast<__ubuf__ UDMASgeCtx*>(ptr+kHeader)+k,j->bytes[k],base+j->src[k],token);
    }
}

__aicore__ inline void publish(Byte sq,__ubuf__ uint8_t* scratch,uint32_t head,uint32_t depth,uint32_t bb) {
    const uint32_t slot=head%depth, first=min(depth-slot,bb);
    asc_sync_data_barrier(DSB_UB);
    notify<PIPE_S,PIPE_MTE3>(tilexr_combine::kWqeReady);
    wait<PIPE_S,PIPE_MTE3>(tilexr_combine::kWqeReady);
    asc_copy_ub2gm_align(sq+slot*64,scratch,1,first*64,static_cast<asc_store_l2_cache_mode>(12),first*64,first*64);
    if (first<bb) {
        uint32_t bytes=(bb-first)*64;
        asc_copy_ub2gm_align(sq,scratch+first*64,1,bytes,static_cast<asc_store_l2_cache_mode>(12),bytes,bytes);
    }
    notify<PIPE_MTE3,PIPE_S>(tilexr_combine::kWqeDone);
    wait<PIPE_MTE3,PIPE_S>(tilexr_combine::kWqeDone);
}

// 固定 384 expert，32 个 metadata 核各拥有两个目的 rank。
// C0 分开发 rows/prefix/epoch，C1 先发前两个 expert，C2 合并本地描述符。
__simt_vf__ __aicore__ __launch_bounds__(512)
void metadata(Byte base,__gm__ int64_t* offsets,uint32_t core,uint32_t rank,uint32_t world,
              uint32_t bs,uint32_t mode,Log sample) {
    __ubuf__ uint32_t counts[12];
    uint32_t t=threadIdx.x;
    const uint64_t origin=sample && !t ? clock64() : 0;
    if (t<12) counts[t]=0;
    asc_syncthreads();
    for (uint32_t r=t;r<bs*6;r+=512) {
        uint32_t e=asc_ldcg(reinterpret_cast<__gm__ uint32_t*>(base+6*MB+65536)+r);
        if (e/12==core) {
            uint32_t s=asc_atomic_add(counts+e%12,1u);
            asc_stcg(reinterpret_cast<__gm__ uint32_t*>(base+kMeta)+e*16+s,r);
        }
    }
    asc_threadfence();
    asc_syncthreads();
    if (sample && !t) asc_stcg(sample+2,clock64()-origin);
    for (uint32_t step=0;step<(mode==1?1:2);++step) {
        if (t<12 && (mode==1 || ((t%6<2)==(step==0)))) {
            uint32_t e=core*12+t, peer=(e/6)%world, prefix=0;
            for (uint32_t k=t/6*6;k<t;++k) prefix+=(counts[k]+15)/16;
            auto local=reinterpret_cast<__gm__ uint32_t*>(base+kMeta+32768)+e*4;
            if (mode==3) asc_stcg(reinterpret_cast<__gm__ uint64_t*>(local),(1ull<<32)|(prefix<<16)|counts[t]);
            else {
                asc_stcg(local,counts[t]);
                asc_stcg(local+1,prefix);
                asc_threadfence();
                asc_stcg(local+2,1u);
            }
            auto dst=base+offsets[peer]+kMeta+65536;
            // 小规模时多个虚拟 peer 映射到同一卡，仍各占独立槽。
            auto words=reinterpret_cast<__gm__ uint32_t*>(dst)+(rank*384+e)*20;
            asc_stcg(words,0x80000000u|counts[t]);
            for (uint32_t s=0;s<counts[t];++s) {
                auto r=asc_ldcg(reinterpret_cast<__gm__ uint32_t*>(base+kMeta)+e*16+s);
                auto w=asc_ldcg(reinterpret_cast<__gm__ uint32_t*>(base+6*MB+32768)+r);
                asc_stcg(reinterpret_cast<__gm__ uint64_t*>(words+2)+s,(uint64_t(w)<<32)|r);
            }
        }
        asc_threadfence();
        asc_syncthreads();
        if (t==0 && !step) {
            if (sample) asc_stcg(sample+3,clock64()-origin);
            asc_stcg(reinterpret_cast<__gm__ uint32_t*>(base+kMeta+40000)+core,1u);
        }
    }
}

__aicore__ inline bool visible(Byte base,__gm__ Rx* r,bool sentinel) {
    if (r->local) return true;
    if (!sentinel) return asc_load_dev(reinterpret_cast<Log>(base+r->ready))!=0;
    // 合成输入每 32B 末字均非零。只用于测探测成本，另在 Host 逐字节比对。
    for (uint32_t j=0;j<2*r->rows;++j)
        for (uint32_t k=28;k<(j%2 ? 160u : 5120u);k+=32)
            if (!asc_load_dev(reinterpret_cast<__gm__ uint32_t*>(base+r->pos[j]+k))) return false;
    return true;
}

__aicore__ inline void receive(__gm__ Plan* p,Byte base,__gm__ int64_t* offsets,Log log,
                               uint32_t core,uint32_t lane,uint32_t stride,uint32_t part) {
    auto tmp=reinterpret_cast<__ubuf__ uint8_t*>(uint64_t{160*1024});
    uint64_t visited=0;
    const uint64_t start=now();
    bool pending;
    do {
        pending=false;
        for (uint32_t i=lane;i<p->nr;i+=stride) {
            auto r=p->rx+i;
            if (part==1 && r->expert!=0) continue;
            if (part==2 && r->expert==0) continue;
            uint64_t bit=1ull<<(i/stride);
            if (visited&bit) continue;
            auto out=log+8*(352+i);
            const uint64_t sample=now();
            if (p->world>8 && !visible(base,r,p->sentinel)) {
                if (p->trace) asc_store_dev(out,sample);
                pending=true;
                continue;
            }
            asc_sync_data_barrier(DSB_DDR);
            const auto hit=now();
            Byte src=r->local ? base+asc_load_dev(offsets+r->src) : base;
            uint64_t mid=0;
            for (uint32_t k=0;k<r->rows;++k) {
                copy_gm_to_ub(tmp,src+r->pos[k*2],1,5120,5120,asc_load_l2_cache_mode::NOTALLOC_KEEP);
                copy_gm_to_ub(tmp+5120,src+r->pos[k*2+1],1,160,160,asc_load_l2_cache_mode::NOTALLOC_KEEP);
                notify<PIPE_MTE2,PIPE_MTE3>(PipeEvent<PIPE_MTE2,PIPE_MTE3>{2});
                wait<PIPE_MTE2,PIPE_MTE3>(PipeEvent<PIPE_MTE2,PIPE_MTE3>{2});
                copy_ub_to_gm(base+r->out+k*5280,tmp,1,5280,5280,asc_store_l2_cache_mode::NORMAL_LAST_VICTIM);
                notify<PIPE_MTE3,PIPE_MTE2>(PipeEvent<PIPE_MTE3,PIPE_MTE2>{2});
                wait<PIPE_MTE3,PIPE_MTE2>(PipeEvent<PIPE_MTE3,PIPE_MTE2>{2});
                if (k==3 && p->bs==512) { asc_sync_pipe(PIPE_MTE3); mid=now(); }
            }
            asc_sync_pipe(PIPE_MTE3);
            if (p->trace) {
                asc_store_dev(out+2,now());
                asc_store_dev(out+1,hit);
                asc_store_dev(out+3,uint64_t(core));
                asc_store_dev(out+4,mid);
            }
            visited|=bit;
        }
        if (pending && now()-start>100000000ull) { asc_store_dev(log+8*(64+core)+7,1ull); return; }
    } while (pending);
}

template<int builder>
__aicore__ inline void send(__gm__ Plan* p,Byte base,__gm__ TileXRChannel* peers,Log log,uint32_t core,uint32_t phase) {
    auto ub=reinterpret_cast<__ubuf__ uint8_t*>(uint64_t{132*1024});
    auto words=reinterpret_cast<__ubuf__ uint64_t*>(ub);
    const bool net=p->world>8;
    auto info=net ? reinterpret_cast<__gm__ UDMAInfo*>(peers[0].info) : nullptr;
    const uint32_t ref=p->rank==0 ? 1 : 0;
    UDMADeviceQueueState state;
    for (uint32_t i=0;i<p->nb;++i) {
        auto b=p->batches+i;
        if (b->core!=core || b->stage!=phase) continue;
        const uint32_t qp=p->world+b->slot;
        auto queue=net ? UDMAGetWQCtx(info,ref,qp) : nullptr;
        auto out=log+8*(96+i);
        auto t0=now();
        const uint32_t depth=net ? queue->depth : TILEXR_UDMA_SQ_BB_COUNT;
        if (depth!=TILEXR_UDMA_SQ_BB_COUNT || b->bb>=depth) { asc_store_dev(out+7,2ull); return; }
        auto head=net ? state.Load(queue->headAddr) : 0u;
        const auto token=net ? queue->localTokenId : 123u;
        const auto jobs=p->jobs+b->first;
        auto t1=now();
        if (builder!=3 && b->pad[0]) {
            asc_vf_call<patch<false>>(dim3(256,1,1),p,jobs,b->n,words,base,peers,info,qp,head,token,depth,0u);
            vector_done();
        }
        auto t2=now();
        if constexpr (builder<2)
            scalar<builder>(jobs,b->n,ub,base,peers,info,qp,head,token,depth);
        else {
            asc_vf_call<patch<builder==3>>(dim3(256,1,1),p,jobs,b->n,words,base,peers,info,qp,head,token,depth,1u);
            vector_done();
        }
        asc_sync_data_barrier(DSB_UB);
        auto t3=now();
        // N 组把未测阶段推迟到首波结束，保证每轮最终清空 SQ。
        auto gate=[&]() __aicore__ {
            auto begin=now();
            for (;;) {
                bool ok=true;
                if (p->gate==1) {
                    auto flag=reinterpret_cast<__gm__ uint32_t*>(base+kMeta+40000);
                    for (uint32_t j=0;j<32;++j) if (!asc_load_dev(flag+j)) { ok=false; break; }
                } else {
                    for (uint32_t j=0;j<p->nr;++j)
                        if (!visible(base,p->rx+j,false)) { ok=false; break; }
                }
                if (ok) break;
                if (now()-begin>1000000ull) { asc_store_dev(out+6,1ull); break; }
            }
        };
        uint64_t gate_cycles=0;
        if (phase && p->gate==3) { gate(); gate_cycles=now()-t3; }
        Byte sq=net ? reinterpret_cast<Byte>(queue->bufAddr) : base+kMock+core*16384;
        publish(sq,ub,head,depth,b->bb);
        auto t4=now();
        if (phase && p->gate && p->gate!=3) { gate(); gate_cycles=now()-t4; }
        if (net) {
            head+=b->bb;
            state.Store(queue->headAddr,head);
            state.Store(queue->wqeCntAddr,state.Load(queue->wqeCntAddr)+1);
            UDMARingDoorbell(head,queue);
        }
        auto t5=now();
        if (p->trace) {
            asc_store_dev(out,t0); asc_store_dev(out+1,t1); asc_store_dev(out+2,t2);
            asc_store_dev(out+3,t3); asc_store_dev(out+4,t4); asc_store_dev(out+5,t5);
            asc_store_dev(log+8*(864+i),gate_cycles);
        }
    }
}

static constexpr layout::Workspace shared_ws{{8,48,1,64,6,5120,2304}};
static_assert(shared_ws.input.acts.sf.offset+64*160<96*MB);
template<int builder>
__global__ __mix__(1,2) void run(__gm__ uint8_t* base,__gm__ Plan* p,__gm__ int64_t* offsets,
                                  __gm__ TileXRChannel* peers,__gm__ uint64_t* log,__gm__ uint8_t* shared) {
    asc_init();
    uint32_t core=static_cast<uint32_t>(block_idx);
    auto start=now();
    if ASCEND_IS_AIC {
        if (p->shared) {
            layout::Weights weights{};
            weights.shared_l1={shared+96*MB,reinterpret_cast<__gm__ int16_t*>(shared+120*MB)};
            PhaseTrace<false> trace;
            aic_gemm_pipeline<shared_ws,true,false,true>(shared,p->bs,p->rank,weights,core,trace);
            asc_store_dev(log+8*core+1,now());
            asc_store_dev(log+8*core,start);
        }
        return;
    }
    if (asc_get_sub_block_id()==0) {
        if (p->meta) {
            auto out=log+8*(32+core);
            asc_vf_call<metadata>(dim3(512,1,1),base,offsets,core,p->rank,p->world,p->bs,p->meta,p->trace ? out : nullptr);
            vector_done();
            asc_store_dev(out+1,now());
            asc_store_dev(out,start);
        }
        return;
    }
    if (p->shared) notify_intra_block<PIPE_MTE3,1,kNumEpilogueStages>(kLinear1Empty);
    auto out=log+8*(64+core);
    if (core<p->send) send<builder>(p,base,peers,log,core,0);
    if (p->split==1) receive(p,base,offsets,log,core,core,32,1);
    if (core<p->send) send<builder>(p,base,peers,log,core,1);
    if (p->recv) {
        if (p->split==3) {
            if (core>=16) receive(p,base,offsets,log,core,core-16,16,1);
            receive(p,base,offsets,log,core,core,32,2);
        } else if (p->split==1) receive(p,base,offsets,log,core,core,32,2);
        else if (core>=32-p->recv) receive(p,base,offsets,log,core,core-(32-p->recv),p->recv,0);
    }
    asc_store_dev(out+2,now());
    if (p->world>8 && core<p->send) {
        auto info=reinterpret_cast<__gm__ UDMAInfo*>(peers[0].info);
        for (uint32_t i=0;i<p->nb;++i) {
            auto b=p->batches+i;
            if (b->core!=core) continue;
            const uint32_t qp=p->world+b->slot,ref=p->rank==0 ? 1 : 0;
            auto q=UDMAGetWQCtx(info,ref,qp);
            UDMADeviceQueueState state;
            auto status=UDMAPollCQUntilSqTail(info,ref,qp,state.Load(q->headAddr));
            if (status) asc_store_dev(out+7,uint64_t(status));
        }
    }
    if (p->shared && core%16<9) wait_intra_block<PIPE_S,1>(kLinear1Full,0);
    asc_store_dev(out+1,now());
    asc_store_dev(out,start);
}
} // namespace deep_gemm::ep64_dispatch::probe
