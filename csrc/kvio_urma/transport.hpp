// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>
namespace native_urma {
constexpr uint32_t kMaxAivs = 64;
// CQ ring depth. The CQ is allocated with cq.in.depth == kRingDepth; both
// endpoints allow max_jfc_depth >= 32768, so 16384 fits everywhere.
constexpr uint32_t kRingDepth = 16384;
// SQ ring depth. Must equal qa.sqDepth in runtime.cpp: the kernel indexes the
// SQ ring modulo kSqDepth and derives the SQE owner bit from bit kSqShift of
// the producer sequence (hardware wraps the SQ at its allocated depth).
// NPU (udmac0d0e3) max_jfs_depth is 8192 and ASU (udma1) also reports 8192;
// 4096 stays at half the device limit on purpose.
constexpr uint32_t kSqDepth = 4096;
constexpr uint32_t kSqShift = 12;  // log2(kSqDepth)
constexpr uint32_t kMaxWindow = 64;
// ABI5: SQ producer, CQ consumer and retired SQ positions are independent.
constexpr uint32_t kQueueError = 0, kCqConsumer = 1, kSqRetired = 2, kPendingCq = 3;
// Unretired SQ slots may never exceed the SQ ring: software reuses an SQ slot
// (produced & (kSqDepth - 1)) only after its CQE retires, so produced - retired
// must stay within kSqDepth.
constexpr uint32_t kMaxInflight = kSqDepth;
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
  /* WQE token injection (diagnostic): hcomm's reference WQE always carries
   * tokenEn=1 with rmtTokenValue/SGE tokenId filled, while this stack leaves
   * both zero and WRITE still completes. READ (op 6) WQEs are suspected to be
   * silently dropped without them (-55). Zero keeps the historical wire
   * behavior; KVIO_WQE_LOCAL_TOKEN / KVIO_WQE_REMOTE_TOKEN inject values. */
  uint32_t local_token = 0, remote_token = 0;
};
static_assert(sizeof(Params) == 160, "native ABI5 parameter layout changed");
}  // namespace native_urma
