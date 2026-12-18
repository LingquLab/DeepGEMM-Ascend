#include <deep_gemm/pooled/weights/host.hpp>
#include <array>
#include <cassert>
#include <cstring>
#include <iostream>
#include <set>

using namespace deep_gemm::pooled::weights;

template<class Exception, class F> void rejects(F run) {
    bool rejected = false;
    try { run(); } catch (const Exception&) { rejected = true; }
    assert(rejected);
}

int main() {
    const Shape s{5120,2304,6,2,3,7};
    const Layout l{s}; const auto z=workspace_sizes(s);
    assert(sizeof(RequestHead)==20 && l.request_stride()==28);
    assert(l.n_count(1)==9 && l.k_count(1)==20);
    assert(l.n_count(2)==10 && l.k_count(2)==9);
    assert(l.n_capacity()==10 && l.k_capacity()==20);
    assert(l.slot_bytes()==23592960 && z.w8==3*23592960ull);
    assert(z.w4_l1==6*11796480ull && z.w4_l2==6*5898240ull);
    assert(z.ready==3*10*20*4 && z.scratch==3*7*128);

    const RequestHead req{7,1,1,5,2};
    std::array<uint32_t,7> words{};std::memcpy(words.data(),&req,sizeof(req));
    words[5]=13;words[6]=19;
    assert((words==std::array<uint32_t,7>{7,1,1,5,2,13,19}));
    validate_request(s,7,1,0,req);
    for (const auto bad : std::array<RequestHead,7>{RequestHead{6,1,1,5,2},
             {7,2,1,5,2},{7,1,0,5,2},{7,1,3,5,2},{7,1,1,6,2},
             {7,1,1,5,0},{7,1,1,5,3}})
        rejects<std::invalid_argument>([&]{validate_request(s,7,1,0,bad);});
    rejects<std::invalid_argument>([&]{validate_request(s,7,2,0,{7,2,2,5,2});});
    validate_request(s,7,2,1,{7,2,2,5,2});

    // All packed bytes, nibble order, signed zero, and an independent code table.
    constexpr std::array<uint8_t,16> expected{
        0,4,8,12,16,20,24,28,128,132,136,140,144,148,152,156};
    for (unsigned packed=0;packed<256;++packed) {
        assert(expand_nibble(packed&15)==expected[packed&15]);
        assert(expand_nibble(packed>>4)==expected[packed>>4]);
    }
    assert(expand_nibble(0)==0 && expand_nibble(8)==128);

    // Every complete tile lies in its layer and slot; W2 preserves padded flags.
    for (uint32_t layer=1;layer<=2;++layer) {
        std::set<uint64_t> flags, source_tiles, output_tiles;
        for (uint32_t n=0;n<l.n_count(layer);++n)
            for (uint32_t k=0;k<l.k_count(layer);++k) {
                const auto src=l.source_offset(layer,5,n,k);
                const auto dst=l.output_offset(2,layer,n,k);
                assert(src>=5*l.source_expert_bytes(layer));
                assert(src+65536<=6*l.source_expert_bytes(layer));
                assert(dst>=2*l.slot_bytes() && dst+131072<=3*l.slot_bytes());
                assert(src%65536==0 && dst%131072==0);
                assert(flags.insert(l.ready_index(2,n,k)).second);
                assert(source_tiles.insert(src).second && output_tiles.insert(dst).second);
            }
        assert(flags.size()==(layer==1?180:90));
    }
    assert(l.ready_index(1,9,8)==1*200+9*20+8);
    assert(l.output_offset(1,2,9,8)+131072==l.slot_bytes()+11796480);

    for (const auto bad : std::array<Shape,6>{Shape{0,2304,6,2,3,7},
         {5120,513,6,2,3,7},{5120,2304,0,2,3,7},
         {5120,2304,6,0,3,7},{5120,2304,6,2,0,7},{5120,2304,6,2,3,65}})
        rejects<std::invalid_argument>([&]{workspace_sizes(bad);});
    rejects<std::overflow_error>([]{checked_mul(UINT64_MAX,2);});
    rejects<std::overflow_error>([]{workspace_sizes({4294966272u,2147483392u,4294967295u,2,3,7});});
    std::cout<<"{\"status\":\"PASS\",\"packed_bytes\":256,\"layers\":2,\"ready_tiles\":[180,90]}\n";
}
