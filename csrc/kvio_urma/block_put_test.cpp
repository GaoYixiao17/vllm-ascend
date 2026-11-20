// SPDX-License-Identifier: Apache-2.0
#include <cassert>
#include <initializer_list>

#include "wire.hpp"

using namespace minimal_urma;

int main() {
  // The actual device helper and encoder must preserve whole KV blocks,
  // including packed int8 and separate BF16 K/V planes.
  for (uint32_t token_bytes : {64u, 128u, 576u, 656u, 1024u}) {
    for (uint32_t block_tokens : {16u, 128u, 256u}) {
      Request r{};
      r.local = (1ull << 40) + 64;
      r.remote = (1ull << 44) + 128;
      r.bytes = request_bytes(uint64_t(token_bytes) * block_tokens, false);
      assert(r.bytes == token_bytes * block_tokens);
      assert(valid(r));
      auto w = encode(r);
      assert(w.word[1] == 0x300 && w.word[12] == r.bytes);
      assert(w.word[10] == 128 && w.word[11] == 4096);
      assert(w.word[14] == 64 && w.word[15] == 256);
    }
  }
  // Oversized snapshot uploads split only at the supported WRITE limit,
  // with no 32-bit truncation, missing tail or extra bytes.
  for (uint64_t size : std::initializer_list<uint64_t>{
           uint64_t(kMaxWriteBytes) - 1, uint64_t(kMaxWriteBytes),
           uint64_t(kMaxWriteBytes) + 73, (1ull << 32) + 17}) {
    uint64_t done = 0, count = 0;
    while (done < size) {
      auto bytes = request_bytes(size - done, false);
      assert(bytes && bytes <= kMaxWriteBytes);
      done += bytes;
      ++count;
    }
    assert(done == size);
    assert(count == (size + kMaxWriteBytes - 1) / kMaxWriteBytes);
  }
  // Packed rows and full tail pages fit a single READ WQE.
  for (uint32_t bytes : {577u, 655u, 656u, 1024u, 128u * 656u}) {
    Request read{};
    read.local = 4096;
    read.remote = 8192;
    read.read = 1;
    read.bytes = request_bytes(bytes, true);
    assert(read.bytes == bytes && valid(read));
    auto w = encode(read);
    assert(w.word[1] == 0x600 && w.word[12] == bytes);
  }
  // Large READs split without truncating a >4 GiB logical descriptor.
  for (uint64_t size : std::initializer_list<uint64_t>{
           uint64_t(kMaxReadBytes) - 1, uint64_t(kMaxReadBytes),
           uint64_t(kMaxReadBytes) + 73, (1ull << 32) + 17}) {
    uint64_t done = 0, count = 0;
    while (done < size) {
      auto bytes = request_bytes(size - done, true);
      assert(bytes && bytes <= kMaxReadBytes);
      done += bytes;
      ++count;
    }
    assert(done == size);
    assert(count == (size + kMaxReadBytes - 1) / kMaxReadBytes);
  }
  assert(request_bytes(65, true) == 65);
  assert(request_bytes(0, false) == 0);
  Request r{};
  r.local = 4096;
  r.remote = 8192;
  r.bytes = kMaxWriteBytes;
  assert(valid(r));
  r.bytes++;
  assert(!valid(r));
  r.bytes = kMaxReadBytes;
  r.read = 1;
  assert(valid(r));
  r.bytes++;
  assert(!valid(r));
  r.bytes = 577;
  r.read = 0;
  r.local = UINT64_MAX - 576;
  assert(!valid(r));
}
