#include <acl/acl.h>
#include <deep_gemm/megamoe_pooled/weights/resident6.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include <set>
using namespace deep_gemm::megamoe_pooled;
using namespace deep_gemm::megamoe_pooled::weights;
#define ACL_CHECK(x) do {auto code=(x);if(code!=ACL_SUCCESS){std::fprintf(stderr,"ACL %d: %s line %d\n",code,#x,__LINE__);std::exit(2);}}while(0)
#define REQUIRE(x) do {if(!(x)){std::fprintf(stderr,"CHECK FAILED line %d: %s\n",__LINE__,#x);std::exit(3);}}while(0)
struct Buffers {void* cfg=nullptr;void* output=nullptr;void* w1=nullptr;void* w2=nullptr;void* control=nullptr;void* trace=nullptr;Resident6Config host_cfg{};};
uint8_t packed_byte(uint64_t i,uint32_t layer,uint32_t set) {
    uint64_t x=i+0x9e3779b97f4a7c15ull*(1ull+layer+2ull*set);
    x=(x^(x>>30u))*0xbf58476d1ce4e5b9ull;x=(x^(x>>27u))*0x94d049bb133111ebull;return (x^(x>>31u))&255u;
}
void free_buffers(Buffers& b){for(void* p:{b.trace,b.control,b.w2,b.w1,b.output,b.cfg})if(p)ACL_CHECK(aclrtFree(p));}
Buffers make_buffers(uint32_t workers,uint32_t experts,uint32_t active,uint32_t set,bool consumer) {
    Buffers b;auto& c=b.host_cfg;c.workers=workers;c.experts=experts;c.active_experts=active;c.enable_consumer=consumer;
    for(auto& x:c.aiv_local_id)x=kNone;uint32_t lid=0;
    for(uint32_t d=0;d<2;++d)for(uint32_t i=0;i<workers/2;++i)c.aiv_local_id[2u*(d*16u+i)]=lid++;
    REQUIRE(lid==workers);
    const uint64_t in1=std::max<uint64_t>(128u,uint64_t{experts}*w1_slot_bytes(c.hidden,c.intermediate)/2u),in2=std::max<uint64_t>(128u,uint64_t{experts}*w2_slot_bytes(c.hidden,c.intermediate)/2u);
    ACL_CHECK(aclrtMalloc(&b.cfg,sizeof(c),ACL_MEM_MALLOC_HUGE_FIRST));ACL_CHECK(aclrtMalloc(&b.output,resident6_output_bytes(c.hidden,c.intermediate),ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&b.w1,in1,ACL_MEM_MALLOC_HUGE_FIRST));ACL_CHECK(aclrtMalloc(&b.w2,in2,ACL_MEM_MALLOC_HUGE_FIRST));ACL_CHECK(aclrtMalloc(&b.control,sizeof(Resident6Control),ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&b.trace,32ull*13ull*64ull,ACL_MEM_MALLOC_HUGE_FIRST));
    c.output=reinterpret_cast<uint64_t>(b.output);c.w4_l1=reinterpret_cast<uint64_t>(b.w1);c.w4_l2=reinterpret_cast<uint64_t>(b.w2);c.control=reinterpret_cast<uint64_t>(b.control);c.trace=reinterpret_cast<uint64_t>(b.trace);
    REQUIRE(validate_resident6(c));
    for(uint32_t layer=0;layer<2;++layer){const auto bytes=layer?in2:in1;std::vector<uint8_t> input(bytes);for(uint64_t i=0;i<bytes;++i)input[i]=packed_byte(i,layer,set);ACL_CHECK(aclrtMemcpy(layer?b.w2:b.w1,bytes,input.data(),bytes,ACL_MEMCPY_HOST_TO_DEVICE));}
    ACL_CHECK(aclrtMemset(b.output,resident6_output_bytes(c.hidden,c.intermediate),0x5a,resident6_output_bytes(c.hidden,c.intermediate)));
    return b;
}
void validate_payload(const Buffers& b,uint32_t set){const auto& c=b.host_cfg;const auto bytes=resident6_output_bytes(c.hidden,c.intermediate);std::vector<uint8_t> output(bytes);ACL_CHECK(aclrtMemcpy(output.data(),bytes,b.output,bytes,ACL_MEMCPY_DEVICE_TO_HOST));
    for(uint32_t layer=0;layer<2;++layer){const auto size=layer?w2_slot_bytes(c.hidden,c.intermediate):w1_slot_bytes(c.hidden,c.intermediate);
     for(uint32_t expert=0;expert<6;++expert){const uint64_t base=resident6_expert_offset(layer,expert,c.hidden,c.intermediate);const bool active=expert<c.experts&&((c.active_experts>>expert)&1u);
      if(!active){for(uint64_t i=0;i<size;++i)REQUIRE(output[base+i]==0x5a);continue;}
      for(uint64_t i=0;i<size/2;++i){const auto packed=packed_byte(uint64_t{expert}*size/2u+i,layer,set);if(output[base+2*i]!=expand_fp4_nibble(packed&15u)||output[base+2*i+1]!=expand_fp4_nibble(packed>>4u)){std::fprintf(stderr,"Mismatch layer=%u e=%u byte=%llu\n",layer,expert,(unsigned long long)i);std::exit(4);}}
     }
    }
}
struct Sample{uint32_t iteration,set;double us;uint64_t begin,end;};
Sample launch(aclrtFuncHandle fn,aclrtStream stream,Buffers& b,uint32_t index,uint32_t set,bool abort,uint64_t delay) {
    auto& c=b.host_cfg;c.epoch=17u+index;
    ACL_CHECK(aclrtMemset(b.control,sizeof(Resident6Control),0,sizeof(Resident6Control)));ACL_CHECK(aclrtMemset(b.trace,32ull*13ull*64ull,0,32ull*13ull*64ull));
    if(abort)ACL_CHECK(aclrtMemcpy(static_cast<uint8_t*>(b.control)+offsetof(Resident6Control,abort_request),sizeof(c.epoch),&c.epoch,sizeof(c.epoch),ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(b.cfg,sizeof(c),&c,sizeof(c),ACL_MEMCPY_HOST_TO_DEVICE));
    struct Args{void* config;uint64_t delay;}args{b.cfg,delay};
    ACL_CHECK(aclrtLaunchKernelWithHostArgs(fn,kMaxAICores,stream,nullptr,&args,sizeof(args),nullptr,0));ACL_CHECK(aclrtSynchronizeStream(stream));
    Resident6Control control{};ACL_CHECK(aclrtMemcpy(&control,sizeof(control),b.control,sizeof(control),ACL_MEMCPY_DEVICE_TO_HOST));
    REQUIRE(control.w_end.value==(abort?0u:c.epoch));REQUIRE(control.consumer_errors.value==0u);if(!abort)REQUIRE(control.first_error.value==0u);
    uint64_t begin=control.timing[0].begin_cycle,end=control.timing[0].end_cycle,total_bytes=0u;std::set<uint64_t> cores;
    for(uint32_t w=0;w<c.workers;++w){const auto& t=control.timing[w];REQUIRE(t.begin_cycle>0&&t.end_cycle>=t.begin_cycle);REQUIRE(t.reserved[1]==0);cores.insert(t.reserved[0]);total_bytes+=t.expanded_bytes;begin=std::min(begin,t.begin_cycle);end=std::max(end,t.end_cycle);if(!abort)REQUIRE(t.k32_strips==2u*c.experts);}
    REQUIRE(cores.size()==c.workers);
    if(!abort)REQUIRE(total_bytes==uint64_t{static_cast<uint32_t>(__builtin_popcount(c.active_experts))}*(w1_slot_bytes(c.hidden,c.intermediate)+w2_slot_bytes(c.hidden,c.intermediate)));
    for(uint32_t j=0;j<12;++j){if(abort||j>=2u*c.experts){REQUIRE(control.ready[j].value==0u);}else{REQUIRE(control.ready[j].value==c.epoch);REQUIRE(control.complete[j].value==c.workers);}}
    return {index,set,(end-begin)/1000.0,begin,end};
}
int main(int argc,char**argv){
    if(argc!=10){std::fprintf(stderr,"usage: runner binary device workers check|perf|trace warmup iterations worksets outdir consumer\n");return 1;}
    const uint32_t workers=std::stoul(argv[3]),warmup=std::stoul(argv[5]),iterations=std::stoul(argv[6]),sets=std::stoul(argv[7]);const std::string mode=argv[4],out=argv[8];const bool consumer=std::stoul(argv[9]);
    REQUIRE(workers==4||workers==8||workers==16||workers==32);REQUIRE(iterations>0&&sets>0);
    ACL_CHECK(aclInit(nullptr));ACL_CHECK(aclrtSetDevice(std::stoi(argv[2])));aclrtStream stream=nullptr;ACL_CHECK(aclrtCreateStream(&stream));
    std::ifstream f(argv[1],std::ios::binary|std::ios::ate);REQUIRE(bool(f));std::vector<uint8_t> bin(f.tellg());f.seekg(0);f.read(reinterpret_cast<char*>(bin.data()),bin.size());aclrtBinHandle handle=nullptr;aclrtFuncHandle fn=nullptr;ACL_CHECK(aclrtBinaryLoadFromData(bin.data(),bin.size(),nullptr,&handle));ACL_CHECK(aclrtBinaryGetFunction(handle,"resident_weights",&fn));
    if(mode=="check"){
        uint32_t cases=0;
        for(const auto scenario: {0u,1u,2u,3u,4u,5u}){
            const uint32_t experts=scenario==2?1u:(scenario==3?0u:6u);const uint32_t active=scenario==1?0x15u:((1u<<experts)-1u);
            auto b=make_buffers(workers,experts,active,0,true);
            for(uint32_t epoch=0;epoch<2;++epoch){const bool abort=scenario==4;launch(fn,stream,b,epoch,0,abort,scenario==5?30000ull:0ull);if(!abort)validate_payload(b,0);++cases;}
            free_buffers(b);
        }
        std::printf("{\"status\":\"PASS\",\"mode\":\"check\",\"workers\":%u,\"cases\":%u,\"checks\":\"all resident payload bytes, empty mask, L1/L0, Abort, repeated epoch, delayed last AIV, AIC Ready acquire samples\"}\n",workers,cases);
    }else{
        REQUIRE(mode=="perf"||mode=="trace");std::vector<Buffers> buffers;for(uint32_t s=0;s<sets;++s)buffers.push_back(make_buffers(workers,6,0x3f,s,consumer));std::vector<Sample> samples;samples.reserve(iterations);
        for(uint32_t i=0;i<warmup+iterations;++i){const auto s=i%sets;auto sample=launch(fn,stream,buffers[s],i,s,false,0);if(i>=warmup)samples.push_back(sample);}
        if(mode=="trace"){REQUIRE(iterations==1);auto& b=buffers[(warmup+iterations-1)%sets];std::vector<uint8_t> raw(workers*13u*64u);ACL_CHECK(aclrtMemcpy(raw.data(),raw.size(),b.trace,raw.size(),ACL_MEMCPY_DEVICE_TO_HOST));std::ofstream dump(out+"/trace.bin",std::ios::binary);dump.write(reinterpret_cast<char*>(raw.data()),raw.size());}
        std::ofstream csv(out+"/samples.csv");csv<<"iteration,workset,begin_cycle,end_cycle,module_device_span_us\n";for(auto s:samples){char line[200];std::snprintf(line,sizeof(line),"%u,%u,%llu,%llu,%.9f\n",s.iteration,s.set,(unsigned long long)s.begin,(unsigned long long)s.end,s.us);csv<<line;}csv.close();
        std::vector<double> v;for(auto s:samples)v.push_back(s.us);std::sort(v.begin(),v.end());double mean=0;for(auto x:v)mean+=x;mean/=v.size();double variance=0;for(auto x:v)variance+=(x-mean)*(x-mean);const double sd=v.size()>1?std::sqrt(variance/(v.size()-1)):0;const double q=.95*(v.size()-1),p95=v[size_t(q)]+(v[std::min(size_t(q)+1,v.size()-1)]-v[size_t(q)])*(q-size_t(q));
        std::printf("{\"status\":\"PASS\",\"mode\":\"%s\",\"workers\":%u,\"warmup\":%u,\"iterations\":%u,\"worksets\":%u,\"shape\":[5120,2304],\"experts\":6,\"slots\":[6,6],\"input_bytes\":106168320,\"output_bytes\":212336640,\"mean_us\":%.9f,\"median_us\":%.9f,\"min_us\":%.9f,\"max_us\":%.9f,\"p95_us\":%.9f,\"stddev_us\":%.9f,\"cv\":%.9f,\"scope\":\"W module device span including Ready/End control; excludes host and trace dump\"}\n",mode.c_str(),workers,warmup,iterations,sets,mean,(v[(v.size()-1)/2]+v[v.size()/2])/2,v.front(),v.back(),p95,sd,sd/mean);
        for(auto& b:buffers)free_buffers(b);
    }
    ACL_CHECK(aclrtBinaryUnLoad(handle));ACL_CHECK(aclrtDestroyStream(stream));ACL_CHECK(aclFinalize());return 0;
}
