// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>
namespace native_urma {
constexpr uint32_t kMaxAivs = 64;
constexpr uint32_t kRingDepth = 16384;
constexpr uint32_t kMaxWindow = 64;
// ABI5: SQ producer, CQ consumer and retired SQ positions are independent.
constexpr uint32_t kQueueError = 0, kCqConsumer = 1, kSqRetired = 2, kPendingCq = 3;
constexpr uint32_t kMaxInflight = kRingDepth / 2;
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
  uint32_t completion_interval = 16, max_inflight = 2048;
  uint32_t reserved_config[2] = {};
};
static_assert(sizeof(Params) == 160, "native ABI5 parameter layout changed");
}  // namespace native_urma
