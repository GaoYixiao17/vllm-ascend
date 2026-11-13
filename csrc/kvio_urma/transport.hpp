// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>
namespace native_urma {
constexpr uint32_t kMaxAivs = 64;
constexpr uint32_t kRingDepth = 16384;
constexpr uint32_t kChunkBytes = 576;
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
  uint64_t queues, regions, count, mr_ids, block_ids, offsets, lengths, hash, error, wait;
  uint64_t remote, remote_bytes;
  uint32_t eid[4];
  uint32_t segment, tpn, capacity, region_count, lanes, read;
};
}  // namespace native_urma
