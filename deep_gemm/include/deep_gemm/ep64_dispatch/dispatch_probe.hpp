#pragma once
// 仅用于 Dispatch 微基准。按 BB 计 SQ，按有序批次计 CQ。
#include <deep_gemm/ep64_dispatch/mega_moe.hpp>

namespace deep_gemm::ep64_dispatch::probe {
using namespace TileXR;
constexpr uint32_t MB=1u<<20, kSF=3*MB, kMock=51*MB, kMeta=53*MB;
constexpr uint32_t kMaxBB=256, kHeader=sizeof(UDMASqeCtx);
constexpr uint32_t kBB=tilexr_combine::kWqeBytes, kWords=kBB/sizeof(uint64_t);
constexpr uint32_t kPatchThreads=256, kNode=8, kWarp=32;
constexpr uint32_t kLocal=6, kTopK=6, kExperts=kNumAICores*kLocal;
constexpr uint32_t kMetaTx=kMeta+MB, kMetaRx=kMetaTx+MB, kRoutes=6*MB+65536, kWeights=6*MB+32768;
constexpr uint32_t kMetaSimt=4, kMetaMte=5, kMetaUrma=6, kMetaSplit=7;
constexpr uint32_t kMetaRows=16, kFirstExperts=2;
constexpr uint32_t kCachedScalar=4, kCachedHalf=5, kCachedQuarter=6;
constexpr uint32_t kMockStride=kMaxBB*kBB;
constexpr auto kPatchReady=PipeEvent<PIPE_MTE2,PIPE_V>{3};
static_assert(sizeof(UDMASqeCtx)==48 && sizeof(UDMASgeCtx)==16);
static_assert(sizeof(UDMAMemInfo)==40 && __builtin_offsetof(UDMAMemInfo,eidAddr)==32);
struct Job {
    uint32_t peer, dst, bb, count, src[4], bytes[4], pack, flag, pad[2];
};
struct Pack { uint32_t dst, meta, n, route[21]; };
struct Batch { uint32_t core, stage, slot, first, n, bb, pad[2]; };
struct Rx { uint32_t src, ready, rows, out, local, expert, owner, blocks, pos[40]; };
struct Plan {
    uint32_t world, rank, bs, send, recv, meta, shared, gate, split, sentinel, nb, nr, trace, delay, pad[2];
    Job jobs[4096];
    Pack packs[1024];
    Batch batches[256-kNumAICores];
    uint32_t bounds[kNumAICores][8];
    Rx rx[256];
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
// 8 lane 对应一个 BB，带多段 SGE 的任务使用 16 lane。
template<bool fuse, uint32_t width, bool cached, class Jobs>
__simt_vf__ __aicore__ __launch_bounds__(256)
void patch(__gm__ Plan* plan, Jobs jobs, __ubuf__ TileXRPeerCacheEntry* cache, uint32_t n, __ubuf__ uint64_t* ub,
           Byte base, __gm__ TileXRChannel* peers, __gm__ UDMAInfo* info,
           uint32_t qp, uint32_t head, uint32_t token, uint32_t depth, uint32_t build) {
    const uint32_t lane=threadIdx.x%width;
    for (uint32_t i=threadIdx.x/width;i<n;i+=kPatchThreads/width) {
        auto j=jobs+i;
        if (build && lane<(j->count==1 ? 8u : 16u)) {
            const uint32_t pe=j->peer, h=head+j->bb;
            const uint64_t remote=(info ? peers[pe].remote_base : reinterpret_cast<uint64_t>(base))+j->dst;
            auto m=info ? reinterpret_cast<__gm__ UDMAMemInfo*>(info->memPtr)+(pe*info->qpNum+qp) :
                reinterpret_cast<__gm__ UDMAMemInfo*>(base+62*MB)+pe;
            uint64_t v=0;
            if constexpr (cached) {
                const auto entry=cache+pe;
                if (lane==0) v=entry->word0_base | (h%depth) | (uint64_t(j->flag)<<16) |
                              (uint64_t(1-((h/depth)&1))<<31);
                else if (lane==1) v=entry->word1+(uint64_t(j->count-1)<<24);
                else if (lane<4) v=entry->eid[lane-2];
                else if (lane==4) v=entry->token_value;
                else if (lane==5) v=entry->remote_base+j->dst;
            } else if (lane==0) {
                v=(h%depth) | (uint64_t(j->flag)<<16) | (uint64_t(m->tokenValueValid)<<28) |
                  (uint64_t(m->rmtJettyType)<<29) | (uint64_t(1-((h/depth)&1))<<31) |
                  (uint64_t(m->targetHint)<<32) | (uint64_t(UDMAOpcode::WRITE)<<40);
            } else if (lane==1) {
                v=(m->tpn&0xffffffu) | (uint64_t(j->count)<<24) | (uint64_t(m->tid&0xfffffu)<<32);
            } else if (lane<4) {
                v=reinterpret_cast<__gm__ uint64_t*>(m->eidAddr)[lane-2];
            } else if (lane==4) v=m->rmtTokenValue;
            else if (lane==5) v=remote;
            if (lane>=6 && (lane-6)/2<j->count) {
                const uint32_t k=(lane-6)/2;
                v=lane%2 ? reinterpret_cast<uint64_t>(base+j->src[k]) : (uint64_t(token)<<32)|j->bytes[k];
            }
            ub[j->bb*kWords+lane]=v;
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

template<int builder,class Jobs>
__aicore__ inline void scalar(Jobs jobs,__ubuf__ TileXRPeerCacheEntry* cache, uint32_t n, __ubuf__ uint8_t* ub, Byte base,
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
        if constexpr (builder==kCachedScalar) {
            const auto entry=cache+pe;
            auto wqe=reinterpret_cast<__ubuf__ uint64_t*>(ptr);
            wqe[0]=entry->word0_base | (h%depth) | (uint64_t(j->flag)<<16) | (uint64_t(1-((h/depth)&1))<<31);
            wqe[1]=entry->word1;
            wqe[2]=entry->eid[0];
            wqe[3]=entry->eid[1];
            wqe[4]=entry->token_value;
            wqe[5]=entry->remote_base+j->dst;
        } else if (builder==1 && pe==previous[pe%2]) {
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

// EP32 balanced 路由。每个 AIV0 负责一个 peer，连续 lane 处理各 token 的记录。
constexpr uint32_t kMetaWords=kMetaRows+2;
constexpr uint32_t kMetaMaxBytes=kLocal*kMetaWords*sizeof(uint64_t);
constexpr uint32_t kMetaThreads=4*kWarp;
constexpr auto kMetaCopy=PipeEvent<PIPE_V,PIPE_MTE3>{4};
constexpr auto kMetaDone=PipeEvent<PIPE_MTE3,PIPE_S>{4};

__simt_vf__ __aicore__ __launch_bounds__(kMetaThreads)
void stage_records(Byte base, __ubuf__ uint64_t* buf, uint32_t peer, uint32_t world,
                   uint32_t rows, uint32_t stride) {
    const uint32_t t=threadIdx.x;
    if (t<rows*kLocal) {
        const auto r=peer+t*world;
        const auto e=asc_ldcg(reinterpret_cast<__gm__ uint32_t*>(base+kRoutes)+r)%kLocal;
        const auto w=asc_ldcg(reinterpret_cast<__gm__ uint32_t*>(base+kWeights)+r);
        buf[e*stride+1+t/kLocal]=(uint64_t(w)<<32)|r;
    }
    if (t<kLocal) {
        buf[t*stride]=rows;
        buf[t*stride+stride-1]=0;
        if (rows==1) buf[t*stride+stride-2]=0;
    }
}

__simt_vf__ __aicore__ __launch_bounds__(kMetaThreads)
void put_records(__gm__ uint64_t* dst,__ubuf__ uint64_t* src,uint32_t n) {
    const uint32_t t=threadIdx.x;
    if (t<n) asc_stcg(dst+t,src[t]);
    asc_threadfence();
}

__aicore__ inline void publish_metadata(__gm__ Plan* p,Byte base,__gm__ int64_t* offsets,
                                        __gm__ TileXRChannel* peers,uint32_t peer,Log out) {
    alignas(kBB) __ubuf__ uint64_t data[kLocal*kMetaWords];
    const uint32_t rows=p->bs*kTopK/kExperts;
    const uint32_t stride=(rows+3)&~1u, bytes=kLocal*stride*sizeof(uint64_t);
    const uint32_t dst=kMetaRx+p->rank*kMetaMaxBytes;
    const bool urma=p->meta==kMetaUrma && peer/kNode!=p->rank/kNode;
    asc_vf_call<stage_records>(dim3(kMetaThreads,1,1),base,data,peer,p->world,rows,stride);
    if (p->meta==kMetaSimt || p->meta==kMetaSplit) {
        auto remote=reinterpret_cast<__gm__ uint64_t*>(base+offsets[peer]+dst);
        const uint32_t first=(p->meta==kMetaSplit ? kFirstExperts : kLocal)*stride;
        asc_vf_call<put_records>(dim3(kMetaThreads,1,1),remote,data,first);
        vector_done();
        if (p->meta==kMetaSplit) {
            asc_store_dev(out+2,now());
            asc_vf_call<put_records>(dim3(kMetaThreads,1,1),remote+first,data+first,kLocal*stride-first);
            vector_done();
        }
    } else {
        auto src=base+kMetaTx+peer*kMetaMaxBytes;
        notify<PIPE_V,PIPE_MTE3>(kMetaCopy);
        wait<PIPE_V,PIPE_MTE3>(kMetaCopy);
        copy_ub_to_gm(urma ? src : base+offsets[peer]+dst,reinterpret_cast<__ubuf__ uint8_t*>(data),
                      1,bytes,bytes,asc_store_l2_cache_mode::NOTALLOC_CLEAN);
        notify<PIPE_MTE3,PIPE_S>(kMetaDone);
        if (urma) {
            alignas(kBB) __ubuf__ uint8_t state_buf[sizeof(tilexr_combine::State)];
            alignas(kBB) __ubuf__ uint8_t sqe[kBB];
            auto state=reinterpret_cast<__ubuf__ tilexr_combine::State*>(state_buf);
            tilexr_combine::Jetty jetty(state,sqe,peers,p->rank,peer,p->world,kNode);
            jetty.begin_stage(state->head);
            state->head=jetty.write_at(state->head,peer,dst,src,bytes);
            jetty.checkpoint_last_write();
            jetty.flush_stage();
            jetty.close();
            wait<PIPE_MTE3,PIPE_S>(kMetaDone);
            jetty.commit();
            asc_store_dev(out+1,now());
            jetty.poll();
            asc_store_dev(out+3,now());
            return;
        }
        wait<PIPE_MTE3,PIPE_S>(kMetaDone);
    }
    asc_store_dev(out+1,now());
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
    uint64_t visited=0, block0=0, block1=0;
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
                if (p->bs==512 && k+1==r->rows/2) { asc_sync_pipe(PIPE_MTE3); mid=now(); }
            }
            asc_sync_pipe(PIPE_MTE3);
            const auto done=now();
            if (r->blocks&1) block0=mid ? mid : done;
            if (r->blocks&2) block1=done;
            if (p->trace) {
                asc_store_dev(out+2,done);
                asc_store_dev(out+1,hit);
                asc_store_dev(out+3,uint64_t(core));
                asc_store_dev(out+4,mid);
            }
            visited|=bit;
        }
        if (pending && now()-start>100000000ull) { asc_store_dev(log+8*(64+core)+7,1ull); return; }
    } while (pending);
    auto core_log=log+8*(2*kNumAICores+core);
    if (block0) asc_store_dev(core_log+5,block0);
    if (block1) asc_store_dev(core_log+6,block1);
}

// 一个 warp 按 lane 探测本 rank 的首波 ready，避免逐包 scalar 扫描。
__simt_vf__ __aicore__ __launch_bounds__(kWarp)
void wait_ready(__gm__ Plan* p,Byte base,Log error) {
    const bool meta=p->gate==1;
    const uint32_t n=meta ? kNumAICores : p->nr;
    const auto start=clock64();
    bool ready=false;
    while (!ready) {
        bool pending=false;
        for (uint32_t j=threadIdx.x;j<n;j+=kWarp) {
            auto r=p->rx+j;
            pending|=meta ? !asc_ldcg(reinterpret_cast<__gm__ uint32_t*>(base+kMeta+40000)+j)
                          : (!r->local && !asc_ldcg(reinterpret_cast<Log>(base+r->ready)));
        }
        ready=asc_ballot(pending)==0;
        if (asc_ballot(clock64()-start>1000000ull)) {
            if (!threadIdx.x) asc_stcg(error,1ull);
            break;
        }
    }
}

template<int builder>
__aicore__ inline uint64_t send(__gm__ Plan* p,Byte base,__gm__ TileXRChannel* peers,Log log,uint32_t core,uint32_t phase,uint64_t deadline=0) {
    // Shared FIX writes both epilogue stages at the base of AIV1 UB.
    constexpr uint32_t fix_bytes=kNumEpilogueStages*STORE_BLOCK_M*layout::BLOCK_N*sizeof(bfloat16_t);
    constexpr uint32_t job_bytes_max=kMaxBB*sizeof(Job);
    constexpr uint32_t cache_bytes=tilexr_combine::kMaxRanks*sizeof(TileXRPeerCacheEntry);
    constexpr uint32_t total=fix_bytes+kMockStride+job_bytes_max+cache_bytes;
    static_assert(total<=UBSizeBytes);
    alignas(kBB) __ubuf__ uint8_t scratch[total];
    auto ub=scratch+fix_bytes;
    auto local=reinterpret_cast<__ubuf__ Job*>(ub+kMockStride);
    auto cache=reinterpret_cast<__ubuf__ TileXRPeerCacheEntry*>(ub+kMockStride+job_bytes_max);
    auto words=reinterpret_cast<__ubuf__ uint64_t*>(ub);
    const bool net=p->world>8;
    auto info=net ? reinterpret_cast<__gm__ UDMAInfo*>(peers[0].info) : nullptr;
    const uint32_t ref=p->rank==0 ? 1 : 0;
    UDMADeviceQueueState state;
    const uint32_t end=p->bounds[core][phase+1];
    uint64_t submitted=0;
    for (uint32_t i=p->bounds[core][phase];i<end;++i) {
        auto b=p->batches+i;
        const uint32_t qp=p->world+b->slot;
        auto queue=net ? UDMAGetWQCtx(info,ref,qp) : nullptr;
        auto out=log+8*(96+i);
        auto t0=now();
        const uint32_t depth=net ? queue->depth : TILEXR_UDMA_SQ_BB_COUNT;
        if (depth!=TILEXR_UDMA_SQ_BB_COUNT || b->bb>=depth) { asc_store_dev(out+7,2ull); return 0; }
        auto head=net ? state.Load(queue->headAddr) : 0u;
        const auto token=net ? queue->localTokenId : 123u;
        const auto jobs=p->jobs+b->first;
        constexpr bool scalar_path=builder<2 || builder==kCachedScalar;
        constexpr bool fused=builder==3 || builder>=kCachedHalf;
        constexpr bool cached=builder>=kCachedScalar;
        if constexpr (cached) {
            const auto src=peers[0].peer_cache+uint64_t(b->slot)*tilexr_combine::kMaxRanks*sizeof(*cache);
            const uint32_t bytes=p->world*sizeof(*cache), job_bytes=b->n*sizeof(Job);
            copy_gm_to_ub(reinterpret_cast<__ubuf__ uint8_t*>(cache),reinterpret_cast<Byte>(src),
                          1,bytes,bytes,asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
            copy_gm_to_ub(reinterpret_cast<__ubuf__ uint8_t*>(local),reinterpret_cast<Byte>(jobs),
                          1,job_bytes,job_bytes,asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
            if constexpr (scalar_path) {
                notify<PIPE_MTE2,PIPE_S>(tilexr_combine::kPeerCacheLoad);
                wait<PIPE_MTE2,PIPE_S>(tilexr_combine::kPeerCacheLoad);
            } else {
                notify<PIPE_MTE2,PIPE_V>(kPatchReady);
                wait<PIPE_MTE2,PIPE_V>(kPatchReady);
            }
        }
        auto tasks=[&]() __aicore__ {
            if constexpr (cached) return local;
            else return jobs;
        }();
        auto t1=now();
        if (!fused && b->pad[0]) {
            asc_vf_call<patch<false,kWarp,false,decltype(jobs)>>(dim3(kPatchThreads,1,1),p,jobs,cache,b->n,words,base,peers,info,qp,head,token,depth,0u);
            vector_done();
        }
        auto t2=now();
        if constexpr (scalar_path)
            scalar<builder>(tasks,cache,b->n,ub,base,peers,info,qp,head,token,depth);
        else {
            if (builder==kCachedQuarter && b->n==b->bb)
                asc_vf_call<patch<true,kWords,true,decltype(tasks)>>(dim3(kPatchThreads,1,1),p,tasks,cache,b->n,words,base,peers,info,qp,head,token,depth,1u);
            else
                asc_vf_call<patch<fused,fused ? 2*kWords : kWarp,cached,decltype(tasks)>>(dim3(kPatchThreads,1,1),p,tasks,cache,b->n,words,base,peers,info,qp,head,token,depth,1u);
            vector_done();
        }
        asc_sync_data_barrier(DSB_UB);
        auto t3=now();
        // N 组把未测阶段推迟到首波结束，保证每轮最终清空 SQ。
        auto gate=[&]() __aicore__ {
            if (deadline) {
                const auto t=now();
                if (t<deadline) comm::backoff(deadline-t);
            } else {
                asc_vf_call<wait_ready>(dim3(kWarp,1,1),p,base,out+6);
                vector_done();
            }
        };
        uint64_t gate_cycles=0;
        if (phase && p->gate==3) { gate(); gate_cycles=now()-t3; }
        Byte sq=net ? reinterpret_cast<Byte>(queue->bufAddr) : base+kMock+core*kMockStride;
        publish(sq,ub,head,depth,b->bb);
        auto t4=now();
        if (phase && (p->gate || deadline) && p->gate!=3) { gate(); gate_cycles=now()-t4; }
        if (net) {
            head+=b->bb;
            state.Store(queue->headAddr,head);
            state.Store(queue->wqeCntAddr,state.Load(queue->wqeCntAddr)+1);
            UDMARingDoorbell(head,queue);
        }
        auto t5=now();
        submitted=t5;
        if (p->trace) {
            asc_store_dev(out,t0); asc_store_dev(out+1,t1); asc_store_dev(out+2,t2);
            asc_store_dev(out+3,t3); asc_store_dev(out+4,t4); asc_store_dev(out+5,t5);
            asc_store_dev(log+8*(864+i),gate_cycles);
        }
    }
    return submitted;
}

static constexpr layout::Workspace shared_ws{{kNode,kNode*kLocal,1,layout::BLOCK_M,kTopK,5120,2304}};
constexpr uint32_t kWeightOffset=192*MB;
static_assert(shared_ws.input.acts.sf.offset+layout::BLOCK_M*160<kWeightOffset);
template<int builder>
__global__ __mix__(1,2) void run(__gm__ uint8_t* base,__gm__ Plan* p,__gm__ int64_t* offsets,
                                  __gm__ TileXRChannel* peers,__gm__ uint64_t* log,__gm__ uint8_t* shared) {
    asc_init();
    uint32_t core=static_cast<uint32_t>(block_idx);
    auto start=now();
    if ASCEND_IS_AIC {
        if (p->shared) {
            layout::Weights weights{};
            weights.shared_l1={shared+kWeightOffset,reinterpret_cast<__gm__ int16_t*>(shared+kWeightOffset+24*MB)};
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
            if (p->meta>=kMetaSimt) {
                asc_store_dev(out,start);
                publish_metadata(p,base,offsets,peers,core,out);
                return;
            }
            asc_vf_call<metadata>(dim3(512,1,1),base,offsets,core,p->rank,p->world,p->bs,p->meta,p->trace ? out : nullptr);
            vector_done();
            asc_store_dev(out+1,now());
            asc_store_dev(out,start);
        }
        return;
    }
    if (p->shared) notify_intra_block<PIPE_MTE3,1,kNumEpilogueStages>(kLinear1Empty);
    auto out=log+8*(64+core);
    const auto db=core<p->send ? send<builder>(p,base,peers,log,core,0) : 0ull;
    if (p->split==1) receive(p,base,offsets,log,core,core,32,1);
    const auto background=core<p->send && p->bounds[core][1]!=p->bounds[core][2]
        ? send<builder>(p,base,peers,log,core,1,p->delay ? db+p->delay : 0ull) : 0ull;
    if (p->recv) {
        if (p->split==3) {
            if (core>=16) receive(p,base,offsets,log,core,core-16,16,1);
            receive(p,base,offsets,log,core,core,32,2);
        } else if (p->split==1) receive(p,base,offsets,log,core,core,32,2);
        else if (core>=32-p->recv) receive(p,base,offsets,log,core,core-(32-p->recv),p->recv,0);
    }
    asc_store_dev(out+2,now());
    if (db) asc_store_dev(out+3,db);
    if (background) asc_store_dev(out+4,background);
    if (p->world>8 && core<p->send) {
        auto info=reinterpret_cast<__gm__ UDMAInfo*>(peers[0].info);
        const uint32_t end=p->bounds[core][2];
        for (uint32_t i=p->bounds[core][0];i<end;++i) {
            auto b=p->batches+i;
            const uint32_t qp=p->world+b->slot,ref=p->rank==0 ? 1 : 0;
            auto q=UDMAGetWQCtx(info,ref,qp);
            UDMADeviceQueueState state;
            auto status=UDMAPollCQUntilSqTail(info,ref,qp,state.Load(q->headAddr));
            if (status) asc_store_dev(out+7,uint64_t(status));
        }
    }
    if (p->shared && core%16<9) {
        wait_intra_block<PIPE_S,1>(kLinear1Full,0);
        if (p->bs>STORE_BLOCK_M) wait_intra_block<PIPE_S,1>(kLinear1Full,1);
    }
    asc_store_dev(out+1,now());
    asc_store_dev(out,start);
}
} // namespace deep_gemm::ep64_dispatch::probe
