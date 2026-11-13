// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>
namespace native_urma {
constexpr uint32_t kMaxAivs = 64;
constexpr uint32_t kRingDepth = 16384;
constexpr uint32_t kMaxWindow = 16;
struct Region {
  uint64_t address, bytes;
};
struct alignas(64) Queue {
  uint64_t sq, cq, sq_db, cq_db;
  uint32_t sequence;
  uint32_t reserved[7];
};
static_assert(sizeof(Queue) == 64);
struct Params {
  uint64_t queues, regions, count, mr_ids, offsets, lengths, remotes, error,
      wait, latch;
  uint64_t remote, remote_bytes;
  uint32_t eid[4];
  uint32_t segment, tpn, capacity, region_count, lanes, read, window;
};
static_assert(sizeof(Params) == 144, "native ABI4 parameter layout changed");
}  // namespace native_urma
