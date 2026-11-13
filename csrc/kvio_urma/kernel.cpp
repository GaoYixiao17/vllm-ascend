// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
#include "wire.hpp"
#include "transport.hpp"
using namespace AscendC;
using namespace native_urma;
using namespace minimal_urma;
__aicore__ inline void flush(__gm__ uint32_t* pointer) {
  GlobalTensor<uint32_t> gm;
  gm.SetGlobalBuffer(pointer, 1);
  DataCacheCleanAndInvalid<uint32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(gm);
}
extern "C" __global__ __aicore__ void kvio_urma_transfer_v3(GM_ADDR params) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  auto p = reinterpret_cast<__gm__ const Params*>(params);
  uint32_t lane = GetBlockIdx();
  if (lane >= p->lanes) return;
  auto error = reinterpret_cast<__gm__ int32_t*>(p->error);
  auto count = reinterpret_cast<__gm__ const int64_t*>(p->count);
  auto q = reinterpret_cast<__gm__ Queue*>(p->queues) + lane;
  int64_t n = count[0];
  // Planner error/drop is never treated as a partially successful batch.
  if (*error) return;
  if (n < 0 || uint64_t(n) > p->capacity || count[1]) {
    *error = -54;
    flush(reinterpret_cast<__gm__ uint32_t*>(error));
    return;
  }
  if (!n) return;  // Real no-op, no doorbell and no manufactured CQE.
  auto regions = reinterpret_cast<__gm__ const Region*>(p->regions);
  auto ids = reinterpret_cast<__gm__ const int64_t*>(p->mr_ids);
  auto blocks = reinterpret_cast<__gm__ const int64_t*>(p->block_ids);
  auto offsets = reinterpret_cast<__gm__ const int64_t*>(p->offsets);
  auto lengths = reinterpret_cast<__gm__ const int64_t*>(p->lengths);
  auto hash = reinterpret_cast<__gm__ const int64_t*>(p->hash);
  TPipe pipe;
  TBuf<TPosition::VECCALC> scratch;
  pipe.InitBuffer(scratch, 256);
  auto sqe = scratch.Get<uint32_t>();
  auto cqe = sqe[32];
  Request r{};
  r.tpn = p->tpn;
  r.remote_segment = p->segment;
  r.read = p->read;
  for (unsigned k = 0; k < 4; ++k) r.eid[k] = p->eid[k];
  uint32_t seq = q->sequence;
  for (uint32_t i = lane; i < uint64_t(n); i += p->lanes) {
    int64_t mr = ids[i], block = blocks[i], offset = offsets[i], bytes = lengths[i];
    uint64_t slot = 2 * (uint64_t(block) & (4 * p->capacity - 2));
    int64_t remote = hash[slot + 1];
    if (mr < 0 || uint64_t(mr) >= p->region_count || block <= 0 || (block & 1) || hash[slot] != block || offset < 0 ||
        remote < 0 || bytes <= 0 || uint64_t(bytes) > regions[mr].bytes ||
        uint64_t(offset) > regions[mr].bytes - uint64_t(bytes) || uint64_t(bytes) > p->remote_bytes ||
        uint64_t(remote) > p->remote_bytes - uint64_t(bytes)) {
      *error = -53;
      break;
    }
    for (uint64_t done = 0; done < uint64_t(bytes);) {
      uint64_t remaining = uint64_t(bytes) - done;
      r.bytes = remaining > kChunkBytes ? kChunkBytes : remaining;
      uint64_t actual = regions[mr].address + uint64_t(offset) + done;
      r.local = actual;
      r.remote = p->remote + uint64_t(remote) + done;
      r.pi = 0;
      r.owner = 1 ^ ((seq >> 14) & 1);
      Wqe w = encode(r);
      for (unsigned k = 0; k < 16; ++k) sqe.SetValue(k, w.word[k]);
      PipeBarrier<PIPE_ALL>();
      GlobalTensor<uint32_t> sq, cq;
      sq.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(q->sq + uint64_t(seq & 16383) * 64), 16);
      cq.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(q->cq + uint64_t(seq & 16383) * 64), 16);
      DataCopy(sq, sqe, 16);
      PipeBarrier<PIPE_ALL>();
      st_dev((seq + 1) & 0xffffff, reinterpret_cast<__gm__ uint32_t*>(q->sq_db), 0);
      bool ready = false;
      for (unsigned poll = 0; poll < 100000; ++poll) {
        DataCopy(cqe, cq, 16);
        PipeBarrier<PIPE_ALL>();
        if (complete(cqe.GetValue(0), seq, 14)) {
          ready = true;
          break;
        }
      }
      uint32_t dw0 = cqe.GetValue(0);
      if (!ready || status(dw0) || substatus(dw0)) {
        *error = ready ? -int32_t(0x10000 + (status(dw0) << 8) + substatus(dw0)) : -55;
        q->sequence = seq;
        flush(reinterpret_cast<__gm__ uint32_t*>(q));
        flush(reinterpret_cast<__gm__ uint32_t*>(error));
        return;
      }
      ++seq;
      st_dev(seq & 0xffffff, reinterpret_cast<__gm__ uint32_t*>(q->cq_db), 0);
      done += r.bytes;
    }
  }
  q->sequence = seq;
  flush(reinterpret_cast<__gm__ uint32_t*>(q));
  flush(reinterpret_cast<__gm__ uint32_t*>(error));
}
// A second ordered kernel publishes completion only after all AIVs finished.
extern "C" __global__ __aicore__ void kvio_urma_finish_v3(GM_ADDR params) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  if (GetBlockIdx()) return;
  auto p = reinterpret_cast<__gm__ const Params*>(params);
  auto error = reinterpret_cast<__gm__ const int32_t*>(p->error);
  auto count = reinterpret_cast<__gm__ const int64_t*>(p->count);
  auto wait = reinterpret_cast<__gm__ int64_t*>(p->wait);
  *wait = *error ? -1 : count[0];
  flush(reinterpret_cast<__gm__ uint32_t*>(wait));
}
