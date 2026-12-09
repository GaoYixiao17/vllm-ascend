// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>
namespace native_urma {
constexpr uint32_t kMaxAivs = 64;
/* CQ ring depth probe (12-10): forensic runs froze CQ consumption at exactly
 * 4096 (produced=4112 consumed=4096, -55) — hardware wrapped the CQ at 4096
 * while software kept polling slot 4096 of an assumed-16384 ring. CqCreateInfo
 * exposes no negotiated depth, so validate empirically: allocate 4096 and use
 * phase bit 12. If G12 passes, the hardware CQ depth is 4096, not 16384. */
constexpr uint32_t kRingDepth = 4096;
constexpr uint32_t kCqShift = 12;  // log2(kRingDepth): CQE phase = bit2 ^ ci bit12
// SQ ring depth. Must equal qa.sqDepth in runtime.cpp: the kernel indexes the
// SQ ring modulo kSqDepth and derives the SQE owner bit from bit kSqShift of
// the producer sequence (hardware wraps the SQ at its allocated depth).
// NPU (udmac0d0e3) max_jfs_depth is 8192 and ASU (udma1) also reports 8192;
// 4096 stays at half the device limit on purpose.
constexpr uint32_t kSqDepth = 4096;
constexpr uint32_t kSqShift = 12;  // log2(kSqDepth)
/* fix13 (SQ ring is 16384 basic blocks, not kSqDepth WQEs): NIDS-authoritative
 * (ub_v2_resource.cpp:1862-1875, aiv_conn.cpp:77-78) — a QpCreate with
 * sqDepth=4096 / sqebbNum=4096 gives the device an SQ ring of
 * qpDepth * UDMA_MAX_SQE_BB_NUM(4) = 16384 basic blocks. WQE #4097 (one
 * basic block each) goes to base-block slot 4096 in the SAME owner phase;
 * wrapping the slot at 4096 with an owner flip is NIDS' documented
 * "历史 4096 墙" mistake (ub_v2_resource.cpp:1871), and on this stack it earned
 * WQE #4096 a deterministic LOCAL_ACCESS_ERR CQE (0x02020002, entryIdx=4096)
 * even though the live slot-0 SQE was fully valid. */
constexpr uint32_t kSqBbDepth = kSqDepth * 4;
constexpr uint32_t kSqBbShift = 14;  // log2(kSqBbDepth)
constexpr uint32_t kMaxWindow = 64;
/* hcomm UbConnLite reference semantics (CANN pkg_inc ub_conn_lite.h): the
 * producer/consumer indices are u16 counters. sqeBbIdx in the SQE carries the
 * 16-bit PI; owner flips once per full 2^16 PI ring; the doorbells take the
 * same 16-bit values. SQ/CQ tables stay sized by kSqDepth/kRingDepth — the
 * hardware indexes them mod depth. Never reduce a PI modulo a ring depth:
 * the G>=15 wall was produced==kSqDepth per lane, where a rewound sqeBbIdx
 * read as PI regression and the remote jetty rejected the WQE (-67072). */
constexpr uint32_t kPiBits = 16;
constexpr uint32_t kPiMask = (1u << kPiBits) - 1;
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
