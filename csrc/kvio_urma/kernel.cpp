// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
#include "transport.hpp"
#include "wire.hpp"
using namespace AscendC;
using namespace native_urma;
using namespace minimal_urma;
__aicore__ inline void flush(__gm__ uint32_t* pointer) {
  GlobalTensor<uint32_t> gm;
  gm.SetGlobalBuffer(pointer, 1);
  DataCacheCleanAndInvalid<uint32_t, CacheLine::SINGLE_CACHE_LINE,
                           DcciDst::CACHELINE_OUT>(gm);
}
extern "C" __global__ __aicore__ void kvio_urma_transfer_v4(GM_ADDR params) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  auto p = reinterpret_cast<__gm__ const Params*>(params);
  const uint32_t lane = GetBlockIdx();
  if (lane >= p->lanes) return;
  auto error = reinterpret_cast<__gm__ int32_t*>(p->error);
  auto latch = reinterpret_cast<__gm__ const int32_t*>(p->latch);
  auto count = reinterpret_cast<__gm__ const int64_t*>(p->count);
  auto q = reinterpret_cast<__gm__ Queue*>(p->queues) + lane;
  const int64_t n = count[0];
  if (*error || *latch) return;
  if (n < 0 || uint64_t(n) > p->capacity || count[1] || !p->window ||
      p->window > kMaxWindow) {
    *error = -54;
    flush(reinterpret_cast<__gm__ uint32_t*>(error));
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
  r.remote_segment = p->segment;
  r.read = p->read;
  for (unsigned k = 0; k < 4; ++k) r.eid[k] = p->eid[k];
  uint32_t consumed = q->sequence, produced = consumed;
  uint32_t index = lane;
  uint64_t done = 0;
  while (index < uint64_t(n) && !*error && !*latch) {
    uint32_t posted = 0;
    // Fill a bounded SQ window before ringing its producer doorbell. Every
    // request still asks for a CQE. A normal block PUT occupies one WQE;
    // only oversized snapshot uploads are split at the WRITE size limit.
    while (posted < p->window && index < uint64_t(n)) {
      const int64_t mr = ids[index], offset = offsets[index];
      const int64_t bytes = lengths[index], remote = remotes[index];
      if (mr < 0 || uint64_t(mr) >= p->region_count || offset < 0 ||
          remote < 0 || bytes <= 0 || uint64_t(bytes) > regions[mr].bytes ||
          uint64_t(offset) > regions[mr].bytes - uint64_t(bytes) ||
          uint64_t(bytes) > p->remote_bytes ||
          uint64_t(remote) > p->remote_bytes - uint64_t(bytes)) {
        *error = -53;
        break;
      }
      const uint64_t remaining = uint64_t(bytes) - done;
      r.bytes = request_bytes(remaining, r.read);
      r.local = regions[mr].address + uint64_t(offset) + done;
      r.remote = p->remote + uint64_t(remote) + done;
      r.pi = 0;
      r.owner = 1 ^ ((produced >> 14) & 1);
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
    const uint32_t first = (produced - posted) & (kRingDepth - 1);
    const uint32_t head = posted < kRingDepth - first ? posted : kRingDepth - first;
    GlobalTensor<uint32_t> sq;
    sq.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(q->sq + uint64_t(first) * 64), head * 16);
    DataCopy(sq, sqe, head * 16);
    if (head != posted) {
      sq.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(q->sq), (posted - head) * 16);
      DataCopy(sq, sqe[head * 16], (posted - head) * 16);
    }
    // SQ writes must finish before the producer doorbell is visible.
    PipeBarrier<PIPE_ALL>();
    st_dev(produced & 0xffffff, reinterpret_cast<__gm__ uint32_t*>(q->sq_db),
           0);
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
        if (!complete(dw0, consumed, 14)) break;
        if (status(dw0) || substatus(dw0))
          *error = -int32_t(0x10000 + (status(dw0) << 8) + substatus(dw0));
        ++consumed;
        ++completed;
      }
      probe_head = ready == 0;
      if (ready) idle_polls = 0;
      else if (++idle_polls == 100000) {
        *error = -55;
        q->sequence = consumed;
        flush(reinterpret_cast<__gm__ uint32_t*>(q));
        flush(reinterpret_cast<__gm__ uint32_t*>(error));
        return;
      }
    }
    st_dev(consumed & 0xffffff, reinterpret_cast<__gm__ uint32_t*>(q->cq_db),
           0);
  }
  q->sequence = consumed;
  flush(reinterpret_cast<__gm__ uint32_t*>(q));
  flush(reinterpret_cast<__gm__ uint32_t*>(error));
}
extern "C" __global__ __aicore__ void kvio_urma_finish_v4(GM_ADDR params) {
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
