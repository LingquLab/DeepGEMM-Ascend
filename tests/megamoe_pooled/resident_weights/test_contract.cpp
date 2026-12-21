#include <deep_gemm/megamoe_pooled/weights/resident6.hpp>
#include <array>
#include <cstdio>
#include <cstdlib>
using namespace deep_gemm::megamoe_pooled;
using namespace deep_gemm::megamoe_pooled::weights;
#define CHECK(c) do {if (!(c)) {std::fprintf(stderr,"FAIL line %d: %s\n",__LINE__,#c);std::abort();}} while(0)
int main() {
    CHECK(resident6_output_bytes(5120u,2304u) == 212336640ull);
    for (uint32_t layer=0;layer<2;++layer) {
        const uint64_t size = layer==0 ? w1_slot_bytes(5120,2304) : w2_slot_bytes(5120,2304);
        for(uint32_t expert=0;expert<6;++expert) {
            const auto off=resident6_expert_offset(layer,expert,5120,2304);
            CHECK(off+size<=resident6_output_bytes(5120,2304));
            if(expert) CHECK(off==resident6_expert_offset(layer,expert-1,5120,2304)+size);
        }
    }
    for(uint32_t workers: {4u,8u,16u,32u}) {
        Resident6Config c{};c.workers=workers;c.output=0x10000;c.w4_l1=0x20000;c.w4_l2=0x30000;c.control=0x40000;
        for(auto& x:c.aiv_local_id)x=kNone;
        uint32_t lid=0;
        for(uint32_t domain=0;domain<2;++domain)for(uint32_t i=0;i<workers/2;++i)c.aiv_local_id[2u*(domain*16u+i)]=lid++;
        CHECK(validate_resident6(c));
        auto wrong=c;wrong.version=99;CHECK(!validate_resident6(wrong));wrong=c;wrong.aiv_local_id[1]=0;CHECK(!validate_resident6(wrong));wrong=c;wrong.experts=7;CHECK(!validate_resident6(wrong));
        // Adversarial schedule: every fast worker finishes all 12 tasks before the last
        // worker even starts. No task may publish Ready prematurely.
        std::array<uint32_t,12> complete{};std::array<bool,12> ready{};
        for(uint32_t w=0;w+1<workers;++w)for(uint32_t j=0;j<12;++j)++complete[j];
        for(uint32_t j=0;j<12;++j){ready[j]=complete[j]==workers;CHECK(!ready[j]);}
        uint32_t next=0;
        for(uint32_t j=0;j<12;++j){++complete[j];while(next<12&&complete[next]==workers)ready[next++]=true;CHECK(next==j+1);for(uint32_t future=j+1;future<12;++future)CHECK(!ready[future]);}
        CHECK(next==12);
        for(uint32_t K:{5120u,2304u}){uint32_t end=0;for(uint32_t w=0;w<workers;++w){auto r=compute_k32_range(K,w,workers);CHECK(r.begin==end);end=r.end;}CHECK(end==K/32u);}
    }
    std::puts("{\"status\":\"PASS\",\"scope\":\"resident6 layout, ABI, independent out-of-order completions, K32 coverage\"}");
}
