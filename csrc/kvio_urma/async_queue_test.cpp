// SPDX-License-Identifier: Apache-2.0
#include "async_queue.hpp"
#include "wire.hpp"
#include <cassert>
#include <cstdio>
#include <initializer_list>
using namespace native_urma;
using namespace minimal_urma;
int main() {
  Request r{};
  r.local = 4096;
  r.remote = 8192;
  r.bytes = 656;
  r.read = 1;
  r.owner = 1;
  auto w = encode(r);
  assert(w.word[0] & (1u << 21));
  assert(!(w.word[0] & (1u << 19)));
  r.completion = 0;
  w = encode(r);
  assert(!(w.word[0] & (1u << 21)));
  r.completion = 1;
  r.fence = 1;
  r.pi = 16383;
  w = encode(r);
  assert((w.word[0] & 0xffff) == 16383 && (w.word[0] & (1u << 19)));
  uint32_t retired = 0;
  assert(retire_checkpoint(15, 32, retired) && retired == 16);
  assert(retire_checkpoint(31, 32, retired) && retired == 32);
  assert(!retire_checkpoint(31, 32, retired));
  retired = 16380;
  assert(retire_checkpoint(3, 16388, retired) && retired == 16388);
  retired = 0xfffffff0;
  assert(retire_checkpoint(3, 4, retired) && retired == 4);
  retired = 100;
  assert(!retire_checkpoint(99, 116, retired) && retired == 100);
  assert(!retire_checkpoint(116, 116, retired) && retired == 100);
  assert(!retire_checkpoint(100, 100 + kMaxInflight + 1, retired));
  assert(valid_fused_config(16, 2048, 16));
  assert(valid_fused_config(64, 2048, 64));
  assert(!valid_fused_config(0, 2048, 16));
  assert(!valid_fused_config(3, 2048, 16));
  assert(!valid_fused_config(32, 2048, 16));
  assert(!valid_fused_config(16, 8, 16));
  assert(!valid_fused_config(16, kMaxInflight + 1, 16));
  // Compare checkpoint enumeration with the original per-WQE predicate for
  // every partial publication size, including single-WQE tails.
  for (uint32_t interval : {1u, 2u, 4u, 8u, 16u, 32u, 64u}) {
    for (uint32_t pending = 0; pending <= kMaxWindow; ++pending) {
      uint32_t ordinal = 0;
      for (uint32_t i = 0; i < pending; ++i) {
        if ((i + 1) % interval == 0 || i + 1 == pending) {
          assert(checkpoint_index(ordinal, pending, interval) == i);
          ++ordinal;
        }
      }
      assert(checkpoint_count(pending, interval) == ordinal);
    }
  }
  // Model arbitrary partial chunks, two planes, pressure retirement and wraps.
  for (unsigned interval : {1u, 4u, 16u, 64u}) {
    uint32_t produced = 0, cq = 0, retired = 0;
    for (unsigned launch = 0; launch < 10000; ++launch) {
      unsigned count = (launch * 37) % 513;
      for (unsigned done = 0; done < count;) {
        unsigned batch = count - done < 64 ? count - done : 64;
        for (unsigned i = 0; i < batch; ++i)
          if ((i + 1) % interval == 0 || i + 1 == batch) {
            unsigned end = produced + i + 1;
            assert(retire_checkpoint((end - 1) & (kRingDepth - 1), produced + batch, retired));
            ++cq;
          }
        produced += batch;
        done += batch;
      }
      assert(retired == produced);
    }
    assert(cq < produced || interval == 1);
  }
  std::puts("ASYNC_QUEUE_CPU_PASS");
}
