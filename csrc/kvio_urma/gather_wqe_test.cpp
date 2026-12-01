// SPDX-License-Identifier: Apache-2.0
#include "gather_wqe.hpp"
#include <cassert>
#include <cstring>
#include <initializer_list>
#include <cstdio>
using namespace native_urma;
using namespace minimal_urma;
int main() {
  for (uint32_t width : {1u, 64u, 655u, 656u, 576u, 1024u, 4096u}) {
    Region region{0x100000000ull, uint64_t(width) * 37 + width - 1};
    GatherPlaneView plane{};
    assert(make_gather_plane(region, 0x200000000ull, uint64_t(width) * 53, width * 3, width, 40, 49, plane));
    assert(plane.slots == 37 && plane.sources == 49);
    Request base{};
    base.read = 1;
    base.completion = 0;
    base.tpn = 123;
    base.remote_segment = 456;
    for (unsigned i = 0; i < 4; ++i) base.eid[i] = 17 + i;
    Wqe actual = encode(base);
    for (uint32_t seq : {0u, 1u, 16383u, 16384u, 65535u, 0xffffffffu}) {
      for (uint64_t slot : {0ull, 36ull})
        for (uint64_t source : {0ull, 48ull}) {
          // Reuse a previously signaled/fenced descriptor across owner flips.
          actual.word[0] |= (1u << 19) | (1u << 21);
          auto fields = gather_wqe_fields(plane, slot, source, seq);
          actual.word[0] = fields.control;
          actual.word[10] = uint32_t(fields.remote);
          actual.word[11] = uint32_t(fields.remote >> 32);
          actual.word[12] = fields.bytes;
          actual.word[14] = uint32_t(fields.local);
          actual.word[15] = uint32_t(fields.local >> 32);
          Request expected = base;
          expected.local = region.address + slot * width;
          expected.remote = 0x200000000ull + 3 * width + source * width;
          expected.bytes = width;
          expected.pi = seq & (kSqDepth - 1);
          expected.owner = 1 ^ ((seq >> kSqShift) & 1);
          auto oracle = encode(expected);
          assert(valid(expected));
          assert(std::memcmp(&actual, &oracle, sizeof(Wqe)) == 0);
        }
    }
    assert(!make_gather_plane(region, 0, 32, 0, 0, 1, 1, plane));
    assert(!make_gather_plane(region, 0, 32, 33, width, 1, 1, plane));
    assert(!make_gather_plane(region, UINT64_MAX, 1024, 1, width, 1, 1, plane));
  }
  GatherPlaneView plane{};
  assert(!make_gather_plane({4096, 63}, 8192, 1024, 0, 64, 1, 1, plane));
  assert(!make_gather_plane({4096, 64}, 8192, 63, 0, 64, 1, 1, plane));
  assert(!make_gather_plane({4096, 64}, 8192, 64, 0, 64, 0, 1, plane));
  std::puts("GATHER_WQE_CPU_PASS");
}
