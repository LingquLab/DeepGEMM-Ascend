// Independent, single-device W-module harness; no G implementation is linked.
#include <acl/acl.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#include <deep_gemm/pooled/weights/host.hpp>
#include "fixture.hpp"

using namespace deep_gemm::pooled::weights;
using weights_test::Fixture;
using weights_test::MockSlot;

static void check(aclError code,const char* call) {
    if (code!=ACL_SUCCESS) throw std::runtime_error(std::string(call)+": ACL "+std::to_string(code));
}
#define ACL(call) check((call),#call)
static void require(bool good,const std::string& why) {if (!good) throw std::runtime_error(why);}

struct Runtime {
    aclrtStream stream=nullptr;
    aclrtBinHandle binary=nullptr;
    aclrtFuncHandle function=nullptr;
    Runtime(const char* object,int device) {
        ACL(aclInit(nullptr));ACL(aclrtSetDevice(device));ACL(aclrtCreateStream(&stream));
        ACL(aclrtBinaryLoadFromFile(object,nullptr,&binary));
        ACL(aclrtBinaryGetFunction(binary,"pooled_weights",&function));
    }
    ~Runtime() {
        if (binary) aclrtBinaryUnLoad(binary);
        if (stream) aclrtDestroyStream(stream);
        aclFinalize(); // Never reset the device or stop an unrelated process.
    }
    void launch(void* pointer,uint32_t grid) {
        struct {void* pointer;} args{pointer};
        ACL(aclrtLaunchKernelWithHostArgs(function,grid,stream,nullptr,&args,sizeof(args),nullptr,0));
        ACL(aclrtSynchronizeStream(stream));
    }
};

struct Region {size_t offset,bytes;};
struct Arena {
    std::vector<uint8_t> host;
    std::vector<Region> guards;
    void* device=nullptr;
    Arena():host(512,0) {}
    ~Arena() {if (device) aclrtFree(device);}
    Region add(size_t bytes) {
        const size_t offset=(host.size()+511)/512*512;
        host.resize(offset+bytes+512,0);
        std::fill(host.begin()+offset+bytes,host.end(),0x5a);
        guards.push_back({offset+bytes,512});
        return {offset,bytes};
    }
    template<class T> T* at(Region r) {return reinterpret_cast<T*>(host.data()+r.offset);}
    uint64_t ptr(Region r) const {return reinterpret_cast<uint64_t>(device)+r.offset;}
    void allocate() {ACL(aclrtMalloc(&device,host.size(),ACL_MEM_MALLOC_HUGE_FIRST));}
    void upload() {ACL(aclrtMemcpy(device,host.size(),host.data(),host.size(),ACL_MEMCPY_HOST_TO_DEVICE));}
    void download() {ACL(aclrtMemcpy(host.data(),host.size(),device,host.size(),ACL_MEMCPY_DEVICE_TO_HOST));}
    void put(Region r) {
        ACL(aclrtMemcpy(reinterpret_cast<uint8_t*>(device)+r.offset,r.bytes,host.data()+r.offset,r.bytes,ACL_MEMCPY_HOST_TO_DEVICE));
    }
    void get(Region r) {
        ACL(aclrtMemcpy(host.data()+r.offset,r.bytes,reinterpret_cast<uint8_t*>(device)+r.offset,r.bytes,ACL_MEMCPY_DEVICE_TO_HOST));
    }
    void check_guards() const {
        for (auto r:guards) for(size_t i=0;i<r.bytes;++i)
            require(host[r.offset+i]==0x5a,"GM region guard overwritten at "+std::to_string(r.offset+i));
    }
};

struct Case {
    Shape shape;
    Layout layout;
    Sizes sizes;
    Arena mem;
    Region fixture{0,sizeof(Fixture)},src1,src2,expected1,expected2,out,req,req_ready,ready,done,free;
    Region req_end,last_h,end,abort,error,scratch,timing,mock,seen,hold,allow,held;
    std::vector<Region> controls;
    std::vector<uint8_t> source1,source2;
    uint32_t epoch=0;
    Case(Shape s):shape(s),layout{s},sizes(workspace_sizes(s)) {
        src1=mem.add(sizes.w4_l1);src2=mem.add(sizes.w4_l2);
        expected1=mem.add(sizes.w4_l1*2);expected2=mem.add(sizes.w4_l2*2);
        out=mem.add(sizes.w8);req=control(sizes.requests);req_ready=control(s.weight_slots*4);
        ready=control(sizes.ready);done=control(s.weight_slots*4);free=control(s.weight_slots*4);
        req_end=control(4);last_h=control(s.weight_slots*4);end=control(4);
        abort=control(5*4);error=control(sizeof(ErrorRecord));scratch=control(sizes.scratch);timing=control(sizes.timing);
        mock=control(s.weight_slots*sizeof(MockSlot));seen=control(sizes.ready);
        hold=control(4);allow=control(4);held=control(4);
        mem.allocate();
        source1=random_bytes(src1.bytes,0x713e2901);source2=random_bytes(src2.bytes,0xa13f704b);
        std::copy(source1.begin(),source1.end(),mem.host.begin()+src1.offset);
        std::copy(source2.begin(),source2.end(),mem.host.begin()+src2.offset);
        expand(source1,mem.host.data()+expected1.offset);expand(source2,mem.host.data()+expected2.offset);
        mem.upload();
    }
    Region control(size_t bytes) {auto r=mem.add(bytes);controls.push_back(r);return r;}
    static std::vector<uint8_t> random_bytes(size_t bytes,uint32_t seed) {
        std::vector<uint8_t> result(bytes);
        for (auto& value:result) {seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;value=uint8_t(seed);}
        return result;
    }
    static void expand(const std::vector<uint8_t>& source,uint8_t* out) {
        // Independent golden E4M3 byte table, including negative zero.
        constexpr uint8_t golden[16]={0,4,8,12,16,20,24,28,128,132,136,140,144,148,152,156};
        for (size_t i=0;i<source.size();++i) {out[2*i]=golden[source[i]&15];out[2*i+1]=golden[source[i]>>4];}
    }
    Fixture& f() {return *mem.at<Fixture>(fixture);}
    uint32_t& word(Region r,uint32_t i=0) {return mem.at<uint32_t>(r)[i];}
    void reset(uint32_t mode,uint32_t rounds=1,bool poison=true) {
        ++epoch;
        for (auto r:controls) std::memset(mem.host.data()+r.offset,0,r.bytes);
        if (poison) {std::memset(mem.host.data()+out.offset,0xa5,out.bytes);mem.put(out);}
        Fixture value{};auto& a=value.args;
        a.w4_l1=mem.ptr(src1);a.w4_l2=mem.ptr(src2);a.w8=mem.ptr(out);a.requests=mem.ptr(req);
        a.req_ready=mem.ptr(req_ready);a.w_ready=mem.ptr(ready);a.w_done=mem.ptr(done);a.w_free=mem.ptr(free);
        a.req_end=mem.ptr(req_end);a.last_h=mem.ptr(last_h);a.w_end=mem.ptr(end);
        a.abort_words=mem.ptr(abort);a.own_abort=mem.ptr(abort)+4;a.error=mem.ptr(error);
        a.scratch=mem.ptr(scratch);a.timing=mem.ptr(timing);a.shape=shape;a.epoch=epoch;a.abort_count=5;
        a.timeout_cycles=uint64_t{10}*1000*1000*1000; // Finite ten-second device watchdog.
        value.expected_l1=mem.ptr(expected1);value.expected_l2=mem.ptr(expected2);
        value.mock_slots=mem.ptr(mock);value.seen_tiles=mem.ptr(seen);
        value.hold_seen=mem.ptr(hold);value.allow_publish=mem.ptr(allow);value.hold_checked=mem.ptr(held);
        value.consumer_delay_cycles=5000000; // Five ms, deliberately longer than independent-slot work.
        value.mode=mode;value.rounds=rounds;f()=value;
    }
    void request(uint32_t u,uint32_t layer,uint32_t expert) {
        auto header=reinterpret_cast<RequestHead*>(mem.host.data()+req.offset+u*layout.request_stride());
        *header={epoch,1,layer,expert,1};
        word(req_ready,u)=1;word(last_h,u)=1;
        // One reader is sufficient for the bulk benchmark. G owns the IDs.
        auto blocks=reinterpret_cast<uint32_t*>(header+1);blocks[0]=u;
    }
    void bulk(uint32_t layer=0,bool poison=true) {
        reset(0,1,poison);
        for(uint32_t u=0;u<shape.weight_slots;++u) request(u,layer?layer:1+u%2,u%shape.local_experts);
        word(req_end)=epoch;
    }
    void push_controls() {mem.put(fixture);for(auto r:controls) mem.put(r);}
    void run(Runtime& runtime) {
        push_controls();runtime.launch(mem.device,shape.workers+(f().mode==1?2:0));
    }
    void success(bool protocol=false) {
        mem.get(abort);mem.get(end);mem.get(error);mem.get(mock);
        const auto e=*mem.at<ErrorRecord>(error);
        for(uint32_t i=0;i<5;++i) require(word(abort,i)!=epoch,"Device Abort word "+std::to_string(i)+", W error "+std::to_string(e.code)+", mock errors "+mock_errors());
        require(word(end)==epoch,"WEnd missing");
        if (protocol) for(uint32_t u=0;u<shape.weight_slots;++u) {
            auto s=mem.at<MockSlot>(mock)[u];
            require(s.g0_finished && s.g1_finished && !s.g0_error && !s.g1_error,"mock G incomplete");
        }
    }
    std::string mock_errors() {
        std::string result;
        for(uint32_t u=0;u<shape.weight_slots;++u) {const auto s=mem.at<MockSlot>(mock)[u];result+=std::to_string(s.g0_error)+"/"+std::to_string(s.g1_error)+",";}
        return result;
    }
    void verify(bool protocol,uint32_t rounds=1) {
        success(protocol);mem.download();mem.check_guards();
        require(std::equal(source1.begin(),source1.end(),mem.host.begin()+src1.offset),"W1 source changed");
        require(std::equal(source2.begin(),source2.end(),mem.host.begin()+src2.offset),"W2 source changed");
        std::vector<uint8_t> wanted(out.bytes,0xa5);
        std::vector<uint32_t> signals(layout.ready_count(),0);
        for(uint32_t h=1;h<=rounds;++h) for(uint32_t u=0;u<shape.weight_slots;++u) {
            const auto header=reinterpret_cast<RequestHead*>(mem.host.data()+req.offset+u*layout.request_stride());
            const uint32_t layer=protocol?(h%2?1:2):header->layer;
            const uint32_t expert=protocol?(u+(h-1)/2)%shape.local_experts:header->expert;
            const auto expected=mem.host.data()+(layer==1?expected1:expected2).offset;
            for(uint32_t n=0;n<layout.n_count(layer);++n) for(uint32_t k=0;k<layout.k_count(layer);++k) {
                std::memcpy(wanted.data()+layout.output_offset(u,layer,n,k),expected+layout.source_offset(layer,expert,n,k)*2,131072);
                signals[layout.ready_index(u,n,k)]=h;
            }
            require(word(done,u)==rounds,"WDone generation mismatch");
            require(word(free,u)==(protocol?rounds:0),"Only mock G may write WFree");
        }
        auto mismatch=std::mismatch(wanted.begin(),wanted.end(),mem.host.begin()+out.offset);
        require(mismatch.first==wanted.end(),"Expanded payload mismatch byte "+std::to_string(mismatch.first-wanted.begin()));
        require(std::equal(signals.begin(),signals.end(),mem.at<uint32_t>(ready)),"WReady generation/domain mismatch");
        if(protocol) require(word(held)==1,"Publication hold was not exercised");
    }
    std::pair<uint64_t,uint64_t> cycle_span() {
        mem.get(timing);uint64_t first=UINT64_MAX,last=0,tiles=0;
        for(uint32_t i=0;i<shape.workers;++i) {auto t=mem.at<Timing>(timing)[i];
            require(t.end>=t.begin && t.end_epoch==epoch,"Invalid worker timer");
            first=std::min(first,t.begin);last=std::max(last,t.end);tiles+=t.tiles;
        }
        uint64_t expected=0;for(uint32_t u=0;u<shape.weight_slots;++u) {
            const auto h=reinterpret_cast<RequestHead*>(mem.host.data()+req.offset+u*layout.request_stride());
            expected+=layout.n_count(h->layer)*layout.k_count(h->layer);
        }
        require(tiles==expected,"Timed tile count mismatch");
        return {first,last};
    }
};

static uint32_t functional(Runtime& runtime) {
    uint32_t cases=0;
    for(uint32_t workers:{1u,3u,7u,16u}) for(uint32_t slots:{1u,2u,3u}) {
        Case c({1024,768,3,2*slots,slots,workers});
        for(uint32_t layer:{1u,2u}) {c.bulk(layer);c.run(runtime);c.verify(false);++cases;}
        for(uint32_t rounds:{2u,3u}) {c.reset(1,rounds);c.run(runtime);c.verify(true,rounds);++cases;}
        c.reset(0);c.word(c.req_end)=c.epoch;c.run(runtime);c.success();c.mem.download();c.mem.check_guards();
        require(std::all_of(c.mem.host.begin()+c.out.offset,c.mem.host.begin()+c.out.offset+c.out.bytes,[](uint8_t v){return v==0xa5;}),"Empty epoch wrote W8");++cases;
    }
    Case c({1024,512,2,4,1,3});
    for(uint32_t kind=0;kind<8;++kind) {
        c.bulk(1);auto h=c.mem.at<RequestHead>(c.req);
        uint32_t expected=0;
        switch(kind) {
            case 0:h->epoch=c.epoch+1;expected=uint32_t(Error::epoch);break;
            case 1:h->h=2;expected=uint32_t(Error::generation);break;
            case 2:h->layer=3;expected=uint32_t(Error::layer);break;
            case 3:h->expert=2;expected=uint32_t(Error::expert);break;
            case 4:h->count=0;expected=uint32_t(Error::readers);break;
            case 5:h->count=5;expected=uint32_t(Error::readers);break;
            case 6:c.word(c.free)=1;expected=uint32_t(Error::not_free);break;
            case 7:c.word(c.req_ready)=2;expected=uint32_t(Error::generation);break;
        }
        c.run(runtime);c.mem.download();c.mem.check_guards();
        require(c.word(c.abort,1)==c.epoch && c.word(c.end)==0,"Invalid request did not abort safely");
        require(c.mem.at<ErrorRecord>(c.error)->code==expected,"Wrong invalid-request error");
        require(std::all_of(c.mem.host.begin()+c.out.offset,c.mem.host.begin()+c.out.offset+c.out.bytes,[](uint8_t v){return v==0xa5;}),"Invalid request wrote W8");++cases;
    }
    c.bulk(1);c.word(c.abort)=c.epoch;c.run(runtime);c.mem.download();
    require(c.word(c.end)==0 && c.word(c.done)==0,"External abort published success");++cases;
    return cases;
}

static void performance(Runtime& runtime,uint32_t workers,uint32_t warmup,uint32_t iterations,uint32_t sets,const std::string& output) {
    require(workers<=64 && sets && sets<=16,"Invalid benchmark configuration");
    std::vector<std::unique_ptr<Case>> worksets;
    for(uint32_t i=0;i<sets;++i) worksets.emplace_back(new Case({5120,2304,6,4,2,workers}));
    std::vector<double> times;
    std::vector<std::pair<uint64_t,uint64_t>> spans;
    for(uint32_t i=0;i<warmup+iterations;++i) {
        auto& c=*worksets[i%sets];c.bulk(0,i<sets);c.run(runtime);c.success();const auto span=c.cycle_span();const double us=(span.second-span.first)/1000.0;
        if(i>=warmup) {times.push_back(us);spans.push_back(span);}
        if(i<sets || i+1==warmup+iterations) c.verify(false);
    }
    require(times.size()>1,"At least two measured iterations are required");
    std::ofstream csv(output);require(bool(csv),"Cannot create raw timer CSV");
    csv<<std::setprecision(12)<<"iteration,workset,module_device_span_us,begin_cycle,end_cycle,span_cycles\n";
    for(size_t i=0;i<times.size();++i) csv<<i<<','<<(i+warmup)%sets<<','<<times[i]<<','<<spans[i].first<<','<<spans[i].second<<','<<(spans[i].second-spans[i].first)<<'\n';
    auto sorted=times;std::sort(sorted.begin(),sorted.end());const double mean=std::accumulate(times.begin(),times.end(),0.0)/times.size();
    double sum=0;for(auto v:times) sum+=(v-mean)*(v-mean);const double sd=std::sqrt(sum/(times.size()-1));
    auto percentile=[&](double p) {const double q=p*(sorted.size()-1);const size_t a=size_t(q),b=std::min(a+1,sorted.size()-1);return sorted[a]+(q-a)*(sorted[b]-sorted[a]);};
    const uint64_t traffic=uint64_t{5120}*2304*3*3/2;
    std::cout<<std::setprecision(12)<<"{\"status\":\"PASS\",\"scope\":\"W module device body, excluding host launch and readback\",\"workers\":"<<workers
        <<",\"shape\":[5120,2304],\"experts\":6,\"slots\":2,\"layers\":[1,2],\"warmup\":"<<warmup<<",\"iterations\":"<<iterations
        <<",\"worksets\":"<<sets<<",\"active_source_output_bytes\":"<<traffic<<",\"allocated_bytes_per_workset\":"<<worksets[0]->mem.host.size()
        <<",\"mean_us\":"<<mean<<",\"median_us\":"<<percentile(.5)<<",\"min_us\":"<<sorted.front()<<",\"max_us\":"<<sorted.back()
        <<",\"p95_us\":"<<percentile(.95)<<",\"standard_deviation_us\":"<<sd<<",\"coefficient_of_variation\":"<<sd/mean
        <<",\"traffic_GBps\":"<<traffic/mean/1000<<",\"timer_cycles_per_us\":1000,\"raw_csv\":\""<<output<<"\"}\n";
}

int main(int argc,char** argv) {
    try {
        require(argc>=4,"Usage: runner OBJECT DEVICE check | perf WORKERS WARMUP ITERATIONS SETS CSV");
        Runtime runtime(argv[1],std::stoi(argv[2]));
        const std::string mode=argv[3];
        if(mode=="check") {const auto cases=functional(runtime);std::cout<<"{\"status\":\"PASS\",\"scope\":\"single-device W functional and mocked-G protocol checks\",\"cases\":"<<cases<<"}\n";}
        else {require(mode=="perf" && argc==9,"Invalid benchmark arguments");performance(runtime,std::stoul(argv[4]),std::stoul(argv[5]),std::stoul(argv[6]),std::stoul(argv[7]),argv[8]);}
        return 0;
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
