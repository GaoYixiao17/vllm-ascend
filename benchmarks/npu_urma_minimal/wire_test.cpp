#include "wire.hpp"
#include "kernel_params.hpp"
#include <cassert>
#include <initializer_list>
using namespace minimal_urma;
int main() {
    Request r{};
    r.local = 0x123456789abcdef0ULL; r.remote = 0xfedcba9876543210ULL;
    r.bytes = 576; r.local_token = 0x34567; r.remote_token = 4242;
    r.remote_segment = 0x45678; r.tpn = 0x812345; r.owner = 1; r.pi = 63;
    r.eid[0] = 0x01020304; r.eid[3] = 0x11223344;
    assert(valid(r)); auto w = encode(r);
    assert(w.word[0] == 0xa020003f && w.word[1] == 0x300);
    assert(w.word[2] == 0x01812345 && w.word[3] == 0x45678);
    assert(w.word[4] == 0x01020304 && w.word[7] == 0x11223344);
    assert(w.word[10] == 0x76543210 && w.word[11] == 0xfedcba98);
    assert(w.word[12] == 576 && w.word[13] == 0x34567);
    assert(w.word[14] == 0x9abcdef0 && w.word[15] == 0x12345678);
    r.read = 1; assert(encode(r).word[1] == 0x600);
    r.bytes = 577; assert(!valid(r)); r.bytes = 576;
    r.tpn = 0x1000000; assert(!valid(r));
    r.tpn = 1; r.local = UINT64_MAX - 575; assert(!valid(r));
    assert(!complete(0, 0, 6)); assert(complete(4, 0, 6));
    assert(!complete(4, 64, 6)); assert(complete(0, 64, 6));
    // Repeated 4096-IO batches cross both 16384-slot SQ and 16384-slot CQ.
    for(uint32_t seq=0;seq<300000;++seq) {
        r.local=4096; r.remote=8192; r.pi=seq&65535;
        r.owner=1^((seq>>14)&1);
        auto encoded=encode(r);
        assert((encoded.word[0]&65535)==(seq&65535));
        assert((encoded.word[0]>>31)==(1^((seq>>14)&1)));
        uint32_t owner=1^((seq>>14)&1);
        assert(complete(owner<<2,seq,14));
        assert(!complete((owner^1)<<2,seq,14));
    }
    assert(sizeof(KernelResult)==128 && alignof(KernelResult)==64);
    for(unsigned lanes: {1u,2u,4u,8u,16u,32u,64u}) {
        unsigned per_lane=4096/lanes;
        for(unsigned lane=0;lane<lanes;++lane) {
            uint64_t first=uint64_t(lane)*per_lane*4096+64;
            uint64_t end=first+uint64_t(per_lane-1)*4096+576;
            assert(end<=uint64_t(lane+1)*per_lane*4096);
            assert(end<=16u*1024*1024);
        }
    }
    assert(status(0xabcd0004) == 0xab && substatus(0xabcd0004) == 0xcd);
}
