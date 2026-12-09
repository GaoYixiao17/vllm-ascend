// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
#include "transport.hpp"
#define KVIO_GATHER_INLINE __aicore__ inline
#include "gather.hpp"
#include "wire.hpp"
using namespace AscendC;
using namespace native_urma;
using namespace minimal_urma;
__aicore__ inline void flush(__gm__ uint32_t* pointer) {
  GlobalTensor<uint32_t> gm;
  gm.SetGlobalBuffer(pointer, 1);
  DataCacheCleanAndInvalid<uint32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(gm);
}
template <bool Logical>
__aicore__ inline void transfer(__gm__ const Params* p, const GatherCall& gather) {
  const uint32_t lane = GetBlockIdx();
  if (lane >= p->lanes) return;
  auto q = reinterpret_cast<__gm__ Queue*>(p->queues) + lane;
  auto error =
      Logical ? reinterpret_cast<__gm__ int32_t*>(&q->reserved[0]) : reinterpret_cast<__gm__ int32_t*>(p->error);
  auto latch = reinterpret_cast<__gm__ const int32_t*>(p->latch);
  auto count = reinterpret_cast<__gm__ const int64_t*>(Logical ? gather.logical_io : p->count);
  int64_t n = count[0];
  if constexpr (Logical) {
    // An all-hit plan has no queue work. Completion publishes its routes and
    // checks logical/sticky errors without scanning stale per-lane status.
    if (!n && !count[1] && !*latch &&
        !*reinterpret_cast<__gm__ const int32_t*>(gather.logical_error) &&
        p->window && p->window <= kMaxWindow) return;
    // Status and sequence share a line. Refresh it before a partial status
    // write so a reassigned physical AIV cannot write back an old sequence.
    flush(reinterpret_cast<__gm__ uint32_t*>(q));
    const uint64_t planes = gather.value_bytes ? 2 : 1;
    *error = gather_plan_error(gather, n, count[1], *reinterpret_cast<__gm__ const int32_t*>(gather.logical_error),
                               *latch, p->capacity);
    flush(reinterpret_cast<__gm__ uint32_t*>(error));
    if (*error || *latch) return;
    n *= planes;
  }
  if (*error || *latch) return;
  if (n < 0 || uint64_t(n) > p->capacity || count[1] || !p->window || p->window > kMaxWindow) {
    *error = -54;
    q->reserved[6] = 0x01000000;  // error-site tag: param check
    flush(reinterpret_cast<__gm__ uint32_t*>(error));
    flush(reinterpret_cast<__gm__ uint32_t*>(q));
    return;
  }
  if (!n) return;
  auto regions = reinterpret_cast<__gm__ const Region*>(p->regions);
  auto ids = reinterpret_cast<__gm__ const int64_t*>(p->mr_ids);
  auto offsets = reinterpret_cast<__gm__ const int64_t*>(p->offsets);
  auto lengths = reinterpret_cast<__gm__ const int64_t*>(p->lengths);
  auto remotes = reinterpret_cast<__gm__ const int64_t*>(p->remotes);
  TPipe pipe;
  TBuf<TPosition::VECCALC> scratch;
  pipe.InitBuffer(scratch, 2 * kMaxWindow * 64);
  auto sqe = scratch.Get<uint32_t>();
  auto cqe = sqe[kMaxWindow * 16];
  Request r{};
  r.tpn = p->tpn;
  r.local_token = p->local_token;
  r.remote_token = p->remote_token;
  r.token_enabled = (p->local_token || p->remote_token) ? 1 : 0;
  r.remote_segment = p->segment;
  r.read = p->read;
  for (unsigned k = 0; k < 4; ++k) r.eid[k] = p->eid[k];
  flush(reinterpret_cast<__gm__ uint32_t*>(q));
  if (q->reserved[kPendingCq] || q->reserved[kSqRetired] != q->sequence) {
    q->reserved[6] = 0x02000000;  // error-site tag: queue state check
    *error = -56; flush(reinterpret_cast<__gm__ uint32_t*>(error)); flush(reinterpret_cast<__gm__ uint32_t*>(q)); return;
  }
  // Error-site tagging: every error write below marks q->reserved[6] with
  // (site << 24) | consumed so the host dump identifies the failing path.
  uint32_t consumed = q->reserved[kCqConsumer], produced = q->sequence;
  uint32_t index = lane;
  uint64_t done = 0;
  while (index < uint64_t(n) && !*error && !*latch) {
    uint32_t posted = 0;
    // Fill a bounded SQ window before ringing its producer doorbell. Every
    // request still asks for a CQE. A normal block PUT occupies one WQE;
    // only oversized snapshot uploads are split at the WRITE size limit.
    while (posted < p->window && index < uint64_t(n)) {
      int64_t mr, offset, bytes, remote;
      if constexpr (Logical) {
        const uint32_t item = gather.value_bytes ? index / 2 : index;
        auto slots = reinterpret_cast<__gm__ const int64_t*>(gather.slots);
        auto sources = reinterpret_cast<__gm__ const int64_t*>(gather.sources);
        const auto descriptor = gather_descriptor(gather, index, slots[item], sources[item]);
        if (descriptor.error) {
          *error = descriptor.error;
          break;
        }
        mr = descriptor.mr;
        offset = descriptor.offset;
        bytes = descriptor.bytes;
        remote = descriptor.remote;
      } else {
        mr = ids[index];
        offset = offsets[index];
        bytes = lengths[index];
        remote = remotes[index];
      }
      if (mr < 0 || uint64_t(mr) >= p->region_count || offset < 0 ||
          remote < 0 || bytes <= 0 || uint64_t(bytes) > regions[mr].bytes ||
          uint64_t(offset) > regions[mr].bytes - uint64_t(bytes) ||
          uint64_t(bytes) > p->remote_bytes ||
          uint64_t(remote) > p->remote_bytes - uint64_t(bytes)) {
        *error = -53;
        q->reserved[6] = 0x04000000 | index;  // error-site tag: descriptor check
        break;
      }
      const uint64_t remaining = uint64_t(bytes) - done;
      r.bytes = request_bytes(remaining, r.read);
      r.local = regions[mr].address + uint64_t(offset) + done;
      r.remote = p->remote + uint64_t(remote) + done;
      /* hcomm UbConnLite reference (CANN pkg_inc ub_conn_lite.h): the producer
       * index is a u16 counter (u16 pi{0}); sqeBbIdx carries that 16-bit PI
       * and the owner bit flips once per full 2^16 PI ring, NOT per SQ-ring
       * wrap. This stack previously used produced mod kSqDepth for pi and
       * bit12 of produced for owner, which coincided with the 16-bit PI only
       * in the first SQ ring (0..4095); at produced==4096 the rewound
       * sqeBbIdx read as PI regression and the remote jetty rejected the WQE
       * (-67072) or dropped it (-55) — the real G>=15 wall (aivs=8 lanes put
       * it at 8*4096 total WQEs). SQE slots are still physical kSqDepth
       * entries: the hardware indexes the SQ by sqeBbIdx mod sqDepth. */
      /* fix7 (NIDS cross-check): NIDS' AIV-direct path (NIDS include/device/
       * udma_ops_real_impl.hpp:250) hard-codes sqeBbIdx = 0 — the CPU umdk
       * sqe_bb_idx = pi semantics do NOT apply to an AIV-pushed SQ ring; the
       * hardware locates the PI from the unmasked doorbell instead (SQE slots
       * are indexed by curHead % depth). Writing produced & 0xffff here makes
       * the field rewind exactly at the second ring, where the remote began
       * refusing WQEs (-67072 status 6; rejected pi 4096..4111). */
      r.pi = 0;
      // fix6 probe: keep the 16-bit PI in sqeBbIdx/doorbells (no regression at
      // the SQ wrap), but flip the owner bit per physical SQ ring (4096).
      // fix5 (owner per 2^16 PI ring) still hit -67072 at G12; the hardware
      // indexes the SQ slot mod sqDepth and may key the slot owner on the
      // physical wrap rather than the 2^16 PI wrap.
      /* fix10: owner flips per physical SQ ring, NIDS-authoritative
       * (udma_ops_real_impl.hpp: owner = (curHead & depth) == 0 ? 1 : 0).
       * Verified against the actually-deployed kernel (12-10: the e2e loads
       * the CONTAINER's ~/kvio-build, not the host's — every prior fix6/7/8
       * A/B run silently executed the stale fix5 binary): with owner held
       * constant (=1, fix8) the first second-ring WQE (#4096, slot 0) gets a
       * LOCAL_ACCESS_ERR CQE (r4=0x02020002, entryIdx=4096) — the slot-reuse
       * polarity check fails. errorSuspend=0 (fix9) kept the error from
       * cascading into a WR flush, so the drain itself now completes across
       * the wrap (produced=consumed=retired=4213). */
      /* fix13: the SQ ring is kSqBbDepth = kSqDepth*4 = 16384 basic blocks
       * (NIDS ub_v2_resource.cpp:1871 "历史 4096 墙根因" — with QpCreate
       * sqDepth=4096 the 4097th WQE belongs at base-block slot 4096 in the
       * SAME owner phase). fix10's per-4096 flip made WQE #4096 rewind to
       * slot 0 with a flipped owner and take LOCAL_ACCESS_ERR. */
      r.owner = (produced & kSqBbDepth) == 0 ? 1 : 0;
      /* fix12: sqeBbIdx = the untruncated 16-bit PI (hcomm UbConnLite
       * reference, CANN pkg_inc ub_conn_lite.h: the producer index is a u16
       * counter and sqeBbIdx carries it; owner flips once per full 2^16 PI
       * ring). This contradicts NIDS' AIV path (hard-coded 0) — but with
       * sqeBbIdx=0 deployed, WQE #4096 (first second-SQ-ring WQE, slot 0)
       * deterministically returns LOCAL_ACCESS_ERR (v4 snapshot: the live
       * slot-0 WQE is fully valid), so the hardware DOES look at this field
       * at the wrap. 16-bit PI never rewinds before 65536, so this matches
       * the pre-wrap behavior for every WQE tested so far. */
      r.pi = produced & kPiMask;
      const Wqe w = encode(r);
      // Stage contiguous SQEs in UB and publish once per window.
      for (unsigned k = 0; k < 16; ++k)
        sqe.SetValue(posted * 16 + k, w.word[k]);
      ++produced;
      ++posted;
      done += r.bytes;
      if (done == uint64_t(bytes)) {
        index += p->lanes;
        done = 0;
      }
    }
    if (!posted) break;
    PipeBarrier<PIPE_ALL>();
    // fix13: SQ slots are indexed modulo kSqBbDepth (16384 basic blocks), not
    // kSqDepth — see the fix13 note above the owner computation.
    const uint32_t first = (produced - posted) & (kSqBbDepth - 1);
    const uint32_t head = posted < kSqBbDepth - first ? posted : kSqBbDepth - first;
    GlobalTensor<uint32_t> sq;
    sq.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(q->sq + uint64_t(first) * 64), head * 16);
    DataCopy(sq, sqe, head * 16);
    if (head != posted) {
      sq.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(q->sq), (posted - head) * 16);
      DataCopy(sq, sqe[head * 16], (posted - head) * 16);
    }
    // SQ writes must finish before the producer doorbell is visible.
    PipeBarrier<PIPE_ALL>();
    /* fix11 (12-10): the 12-10 diagnostic archive mirrored SQEs/CQEs into
     * p->offsets/p->lengths — on the physical path those arrays are the live
     * descriptor inputs, so the archive was removed. Re-testing without it
     * reproduced the SAME LOCAL_ACCESS_ERR at WQE #4096, so the archive was
     * NOT the root cause (superseded by fix13: the 4096 slot wrap + owner
     * flip itself); the removal stays because the archive genuinely could
     * poison live descriptors. r4/r5/r6 counter latches stay. */
    /* fix7 (NIDS cross-check): NIDS' AIV-direct path (NIDS include/device/
     * udma_ops_real_impl.hpp:326) rings the SQ doorbell with the FULL 32-bit
     * curHead, never a 16-bit mask — the hardware PI is the unmasked value. */
    st_dev(produced, reinterpret_cast<__gm__ uint32_t*>(q->sq_db), 0);
    // Drain all published requests even if a later descriptor was invalid.
    // No next window is issued after any CQ error; a timeout poisons context.
    uint32_t completed = 0, idle_polls = 0;
    // First fetch the whole ready prefix; after a stalled fetch, probe only
    // its head until progress resumes, then return to bulk CQ consumption.
    bool probe_head = false;
    while (completed < posted) {
      const uint32_t first = consumed & (kRingDepth - 1);
      const uint32_t remaining = posted - completed;
      const uint32_t batch = remaining < kRingDepth - first ? remaining : kRingDepth - first;
      const uint32_t fetch = probe_head ? 1u : batch;
      GlobalTensor<uint32_t> cq;
      cq.SetGlobalBuffer(
          reinterpret_cast<__gm__ uint32_t*>(q->cq + uint64_t(first) * 64), fetch * 16);
      DataCopy(cqe, cq, fetch * 16);
      PipeBarrier<PIPE_ALL>();
      uint32_t ready = 0;
      for (; ready < fetch; ++ready) {
        const uint32_t dw0 = cqe.GetValue(ready * 16);
        if (!complete(dw0, consumed & kPiMask, kCqShift)) break;
        if (status(dw0) || substatus(dw0)) {
          /* Diagnostic probe v4 (12-10): on the FIRST CQE error, hard-stop
           * this launch and snapshot the full 16-word error CQE plus the
           * LIVE 16 words of the SQ slot the hardware fingered (CQE DW1
           * entryIdx = the WQE's 16-bit bb counter; slot = entryIdx &
           * (kSqDepth-1)). Written into p->offsets as 40 uint32 words:
           * [0..15] CQE, [16..31] SQ slot, [32] entryIdx, [33] produced,
           * [34] consumed, [35] posted-window first WQE. Descriptor
           * consumption ends here (early return), so reusing the offsets
           * array as the snapshot target is safe. */
          const uint32_t w1 = cqe.GetValue(ready * 16 + 1);
          q->reserved[4] = dw0;
          q->reserved[5] = w1;
          q->reserved[6] = 0x05000000 | consumed;
          auto snap = reinterpret_cast<__gm__ uint32_t*>(p->offsets);
          for (unsigned k = 0; k < 16; ++k)
            st_dev(cqe.GetValue(ready * 16 + k), snap + k, 0);
          auto wqgm = reinterpret_cast<__gm__ uint32_t*>(
              q->sq + uint64_t(w1 & (kSqBbDepth - 1)) * 64);
          for (unsigned k = 0; k < 16; ++k)
            st_dev(ld_dev(wqgm + k, 0), snap + 16 + k, 0);
          st_dev(w1, snap + 32, 0);
          st_dev(produced, snap + 33, 0);
          st_dev(consumed, snap + 34, 0);
          st_dev(produced - posted, snap + 35, 0);
          q->sequence = produced;
          q->reserved[kCqConsumer] = consumed;
          q->reserved[kSqRetired] = produced;
          flush(reinterpret_cast<__gm__ uint32_t*>(q));
          return;
        }
        // Retire the consumed CQE's phase bit before the slot can be
        // re-consumed. The hardware phase repeats every 2*kRingDepth
        // completions, so an unmodified two-ring-old CQE left in this slot
        // validates as fresh and is consumed early (seen at produced 0x8000:
        // -67072/-55 after the second CQ wrap). Writing the flipped dw0 back
        // parks the slot as invalid for its next read; the one-ring wrap is
        // still safe because the hardware overwrites the slot for completion
        // ci+kRingDepth before software can poll it (inflight < kRingDepth).
        cqe.SetValue(ready * 16, dw0 ^ (1u << 2));
        ++consumed;
        ++completed;
      }
      if (ready) {
        // Publish the retired phases back to GM before the slots are polled
        // again in a later window.
        DataCopy(cq, cqe, ready * 16);
        PipeBarrier<PIPE_ALL>();
      }
      probe_head = ready == 0;
      if (ready) idle_polls = 0;
      else if (++idle_polls == 100000) {
        *error = -55;
        q->reserved[6] = 0x06000000 | consumed;  // error-site tag: CQ idle timeout
        q->sequence = produced;
        q->reserved[kCqConsumer] = consumed;
        flush(reinterpret_cast<__gm__ uint32_t*>(q));
        flush(reinterpret_cast<__gm__ uint32_t*>(error));
        return;
      }
    }
    q->reserved[kSqRetired] = produced;
    /* fix7: NIDS masks the CQ doorbell to 24 bits (:686), not 16. */
    st_dev(consumed & 0xFFFFFFu,
           reinterpret_cast<__gm__ uint32_t*>(q->cq_db), 0);
  }
  q->sequence = produced;
  q->reserved[kCqConsumer] = consumed;
  flush(reinterpret_cast<__gm__ uint32_t*>(q));
  flush(reinterpret_cast<__gm__ uint32_t*>(error));
}
extern "C" __global__ __aicore__ void kvio_urma_transfer_v5(GM_ADDR params) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  transfer<false>(reinterpret_cast<__gm__ const Params*>(params), GatherCall{});
}
extern "C" __global__ __aicore__ void kvio_urma_finish_v5(GM_ADDR params) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  if (GetBlockIdx()) return;
  auto p = reinterpret_cast<__gm__ const Params*>(params);
  auto error = reinterpret_cast<__gm__ int32_t*>(p->error);
  auto latch = reinterpret_cast<__gm__ int32_t*>(p->latch);
  auto count = reinterpret_cast<__gm__ const int64_t*>(p->count);
  auto wait = reinterpret_cast<__gm__ int64_t*>(p->wait);
  const int32_t previous = *latch;
  const int32_t result = previous ? previous : *error;
  *latch = result;
  *error = result;
  *wait = result ? -1 : count[0];
  flush(reinterpret_cast<__gm__ uint32_t*>(latch));
  flush(reinterpret_cast<__gm__ uint32_t*>(error));
  flush(reinterpret_cast<__gm__ uint32_t*>(wait));
}

// Scalar launch arguments are copied by rtKernelLaunch at capture time. Unlike
// a mutable Host->device parameter buffer, they need no extra device launch and
// cannot be overwritten by another layer before a captured replay consumes them.
#define GATHER_ARGUMENTS                                                                                    \
  uint64_t params, uint64_t slots, uint64_t sources, uint64_t logical_io, uint64_t logical_error,           \
      uint64_t ready_template, uint64_t ready, uint64_t physical_table, uint64_t counters, uint64_t key_mr, \
      uint64_t value_mr, uint64_t key_base, uint64_t value_base, uint64_t key_bytes, uint64_t value_bytes,  \
      uint64_t logical_capacity, uint64_t ready_words, uint64_t table_words, uint64_t control
#define GATHER_VALUES                                                                                         \
  params, slots, sources, logical_io, logical_error, ready_template, ready, physical_table, counters, key_mr, \
      value_mr, key_base, value_base, key_bytes, value_bytes, logical_capacity, ready_words, table_words, control

extern "C" __global__ __aicore__ void kvio_urma_gather_v2(GATHER_ARGUMENTS) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  const GatherCall gather{GATHER_VALUES};
  transfer<true>(reinterpret_cast<__gm__ const Params*>(params), gather);
}

extern "C" __global__ __aicore__ void kvio_urma_finish_gather_v2(GATHER_ARGUMENTS) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  const auto p = reinterpret_cast<__gm__ const Params*>(params);
  const auto queues = reinterpret_cast<__gm__ const Queue*>(p->queues);
  auto latch = reinterpret_cast<__gm__ int32_t*>(p->latch);
  auto batch_error = reinterpret_cast<__gm__ int32_t*>(p->error);
  auto wait = reinterpret_cast<__gm__ int64_t*>(p->wait);
  auto io = reinterpret_cast<__gm__ int64_t*>(p->count);
  const auto logical_count = reinterpret_cast<__gm__ const int64_t*>(logical_io);
  const uint64_t planes = value_bytes ? 2 : 1;
  const int64_t n = logical_count[0];
  const GatherCall gather{GATHER_VALUES};
  const bool valid_count = n >= 0 && uint64_t(n) <= logical_capacity;
  const int64_t total = valid_count ? n * planes : 0;
  const int64_t submitted = uint64_t(total) > p->capacity ? p->capacity : total;
  flush(reinterpret_cast<__gm__ uint32_t*>(latch));
  int32_t error = gather_plan_error(
      gather, n, logical_count[1],
      *reinterpret_cast<__gm__ const int32_t*>(logical_error), *latch, p->capacity);
  if (!error && (!p->window || p->window > kMaxWindow)) error = -54;
  // The launch dependency retires all transfer AIVs. No spin barrier is used;
  // all-hit plans need neither queue initialization nor a completion scan.
  for (uint32_t lane = 0; n > 0 && lane < p->lanes && !error; ++lane) {
    flush(reinterpret_cast<__gm__ uint32_t*>(p->queues + uint64_t(lane) * sizeof(Queue)));
    error = int32_t(queues[lane].reserved[0]);
  }
  if (GetBlockIdx() == 0) {
    *latch = error;
    *batch_error = error;
    *wait = error ? -1 : submitted;
    io[0] = submitted;
    io[1] = total - submitted;
    auto totals = reinterpret_cast<__gm__ int64_t*>(counters);
    totals[0] += 1;
    totals[1] += error ? 0 : submitted;
    flush(reinterpret_cast<__gm__ uint32_t*>(latch));
    flush(reinterpret_cast<__gm__ uint32_t*>(batch_error));
    flush(reinterpret_cast<__gm__ uint32_t*>(wait));
    flush(reinterpret_cast<__gm__ uint32_t*>(io));
    flush(reinterpret_cast<__gm__ uint32_t*>(totals));
  }
  constexpr uint32_t block = 256;
  TPipe pipe;
  TBuf<TPosition::VECCALC> scratch;
  pipe.InitBuffer(scratch, block * sizeof(int16_t));
  auto buffer = scratch.Get<int16_t>();
  const uint64_t words_total = error && table_words > ready_words ? table_words : ready_words;
  for (uint64_t offset = uint64_t(GetBlockIdx()) * block; offset < words_total;
       offset += uint64_t(GetBlockNum()) * block) {
    if (offset < ready_words) {
      const uint32_t words = ready_words - offset < block ? ready_words - offset : block;
      GlobalTensor<int16_t> src, dst;
      src.SetGlobalBuffer(reinterpret_cast<__gm__ int16_t*>(ready_template) + offset, words);
      dst.SetGlobalBuffer(reinterpret_cast<__gm__ int16_t*>(ready) + offset, words);
      DataCopy(buffer, src, words);
      PipeBarrier<PIPE_ALL>();
      if (error) {
        for (uint32_t i = 0; i < words; ++i) {
          const uint64_t column = (offset + i) % (control + 16);
          if (column >= control - 2048 && column < control) buffer.SetValue(i, 0);
          if (column == control + 4) buffer.SetValue(i, -1);
        }
      // Publish scalar UB edits before MTE3 copies the sanitized routes to GM.
      PipeBarrier<PIPE_ALL>();
      }
      DataCopy(dst, buffer, words);
      PipeBarrier<PIPE_ALL>();
    }
    if (error && offset < table_words) {
      // Error cleanup is deliberately scalar; the successful path does no table
      // work and must preserve the current physical routes byte for byte.
      auto table = reinterpret_cast<__gm__ int32_t*>(physical_table);
      const uint32_t words = table_words - offset < block ? table_words - offset : block;
      for (uint32_t i = 0; i < words; ++i) table[offset + i] = 0;
      for (uint32_t i = 0; i < words; i += 16) flush(reinterpret_cast<__gm__ uint32_t*>(table + offset + i));
    }
  }
}
#undef GATHER_ARGUMENTS
#undef GATHER_VALUES

#include "fused_kernel.h"
