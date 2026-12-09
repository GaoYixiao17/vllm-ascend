// SPDX-License-Identifier: Apache-2.0
#include "../../../kvio_urma/fused.hpp"
#include "../../../kvio_urma/async_queue.hpp"
#include "../../../kvio_urma/gather_wqe.hpp"
struct DsaKvGatherTilingData {
  uint32_t rows, control, columns, pageSize, hostPages, kBytes, vBytes;
  uint64_t hotTokens, hostK, hostV;
};
#include "dsa_kv_gather_impl.h"
namespace {
// CQ consumption has a separate sequence from SQ publication. Checkpoints use
// fenced READs: their completion covers every earlier READ on this ordered QP.
__aicore__ inline void WaitGatherQueue(__gm__ const Params* p, __gm__ Queue* q, LocalTensor<uint32_t> cqe) {
  if (*reinterpret_cast<__gm__ const int32_t*>(p->latch)) return;
  uint32_t consumer = q->reserved[kCqConsumer];
  uint32_t retired = q->reserved[kSqRetired];
  uint32_t remaining = q->reserved[kPendingCq];
  int32_t error = int32_t(q->reserved[kQueueError]);
  uint32_t idle = 0;
  bool probe = false;
  while (remaining) {
    const uint32_t first = consumer & (kRingDepth - 1);
    uint32_t fetch = remaining < kMaxWindow ? remaining : kMaxWindow;
    if (fetch > kRingDepth - first) fetch = kRingDepth - first;
    if (probe) fetch = 1;
    GlobalTensor<uint32_t> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(q->cq + uint64_t(first) * 64), fetch * 16);
    DataCopy(cqe, gm, fetch * 16);
    PipeBarrier<PIPE_ALL>();
    uint32_t ready = 0;
    bool fatal = false;
    for (; ready < fetch; ++ready) {
      const uint32_t word = cqe.GetValue(ready * 16);
      if (!complete(word, consumer, kCqShift)) break;
      ++consumer;
      --remaining;
      if (status(word) || substatus(word)) {
        if (!error) error = -int32_t(0x10000 + (status(word) << 8) + substatus(word));
        // Forensics: park the rejected CQE and the consumer position so the
        // host dump can see exactly which completion the remote refused.
        q->reserved[4] = word;
        q->reserved[5] = cqe.GetValue(ready * 16 + 1);
        q->reserved[6] = consumer;
        fatal = true;
        break;
      }
      if (!retire_checkpoint(cqe.GetValue(ready * 16 + 1) & 0xffff, q->sequence, retired)) {
        if (!error) error = -56;
        fatal = true;
        break;
      }
    }
    if (fatal) break;
    probe = ready == 0;
    if (ready)
      idle = 0;
    else if (++idle == 100000) {
      if (!error) error = -55;
      break;
    }
  }
  if (!remaining && retired != q->sequence && !error) error = -56;
  st_dev(consumer & kPiMask, reinterpret_cast<__gm__ uint32_t*>(q->cq_db), 0);
  q->reserved[kCqConsumer] = consumer;
  q->reserved[kSqRetired] = retired;
  q->reserved[kPendingCq] = remaining;
  q->reserved[kQueueError] = uint32_t(error);
  flush(reinterpret_cast<__gm__ uint32_t*>(q));
}
class UrmaGather {
 public:
  static constexpr bool ENABLED = true;
  __aicore__ inline void Init(const native_urma::FusedCall& call) {
    f = call;
    p = reinterpret_cast<__gm__ const Params*>(call.params);
    q = reinterpret_cast<__gm__ Queue*>(p->queues) + GetBlockIdx();
    flush(reinterpret_cast<__gm__ uint32_t*>(q));
    produced = q->sequence;
    cqPending = q->reserved[kPendingCq];
    retired = q->reserved[kSqRetired];
    error = *reinterpret_cast<__gm__ const int32_t*>(p->latch);
    if (!error) error = int32_t(q->reserved[kQueueError]);
    if (!valid_fused_config(p->completion_interval, p->max_inflight, p->window)) error = -54;
    if (!error && (cqPending || retired != produced)) error = -56;
    q->reserved[kQueueError] = uint32_t(error);
    flush(reinterpret_cast<__gm__ uint32_t*>(q));
  }
  __aicore__ inline void InitBuffer(TPipe& pipe) {
    pipe.InitBuffer(buffer, 2 * kMaxWindow * sizeof(Wqe));
    sqe = buffer.Get<uint32_t>();
    cqe = sqe[kMaxWindow * 16];
  }
  __aicore__ inline void Read(uint64_t slot, uint64_t source) {
    if (error) return;
    if (!prepared) Prepare();
    if (error) return;
    Plane(keyPlane, slot, source);
    if (f.vBytes) Plane(valuePlane, slot, source);
  }
  // Plane and transport invariants are immutable for this launch. Prepare them
  // lazily so an all-hit Gather does not read or initialize any SQ descriptor.
  __aicore__ inline void Prepare() {
    auto regions = reinterpret_cast<__gm__ const Region*>(p->regions);
    if (f.keyMr >= p->region_count || (f.vBytes && f.valueMr >= p->region_count)) {
      error = -53;
      return;
    }
    const uint64_t tokens = f.hostPages * f.pageSize;
    const Region keyRegion{regions[f.keyMr].address, regions[f.keyMr].bytes};
    if (!make_gather_plane(keyRegion, p->remote, p->remote_bytes, f.hostK, f.kBytes, f.hotTokens, tokens, keyPlane)) {
      error = -53;
      return;
    }
    if (f.vBytes) {
      const Region valueRegion{regions[f.valueMr].address, regions[f.valueMr].bytes};
      if (!make_gather_plane(valueRegion, p->remote, p->remote_bytes, f.hostV, f.vBytes, f.hotTokens, tokens,
                             valuePlane)) {
        error = -53;
        return;
      }
    }
    Request request{};
    request.read = 1;
    request.completion = 0;
    request.tpn = p->tpn;
    request.remote_segment = p->segment;
    for (unsigned j = 0; j < 4; ++j) request.eid[j] = p->eid[j];
    prototype = encode(request);
    prepared = true;
  }
  __aicore__ inline void Plane(const GatherPlaneView& plane, uint64_t slot, uint64_t source) {
    if (error) return;
    if (slot >= plane.slots || source >= plane.sources) {
      error = -53;
      return;
    }
    const uint32_t offset = pending * 16;
    if (pending == initialized) {
      // Initialize only the reached slots, once per launch. The dynamic words
      // below are fully overwritten on every reuse, including CQ/fence bits.
      sqe.SetValue(offset + 1, prototype.word[1]);
      sqe.SetValue(offset + 2, prototype.word[2]);
      sqe.SetValue(offset + 3, prototype.word[3]);
      sqe.SetValue(offset + 4, prototype.word[4]);
      sqe.SetValue(offset + 5, prototype.word[5]);
      sqe.SetValue(offset + 6, prototype.word[6]);
      sqe.SetValue(offset + 7, prototype.word[7]);
      sqe.SetValue(offset + 8, prototype.word[8]);
      sqe.SetValue(offset + 9, prototype.word[9]);
      sqe.SetValue(offset + 13, prototype.word[13]);
      ++initialized;
    }
    const auto fields = gather_wqe_fields(plane, slot, source, produced + pending);
    sqe.SetValue(offset, fields.control);
    sqe.SetValue(offset + 10, uint32_t(fields.remote));
    sqe.SetValue(offset + 11, uint32_t(fields.remote >> 32));
    sqe.SetValue(offset + 12, fields.bytes);
    sqe.SetValue(offset + 14, uint32_t(fields.local));
    sqe.SetValue(offset + 15, uint32_t(fields.local >> 32));
    ++pending;
    if (pending == p->window) Drain();
  }
  // Publish a full window or the launch tail. Normal CQ polling is
  // deferred to the separate wait kernel. Capacity pressure is the sole
  // exception: all published checkpoints must retire before SQ reuse.
  __aicore__ inline void Drain() {
    if (!pending) {
      Save();
      return;
    }
    if (produced - retired + pending > p->max_inflight) {
      Save();
      WaitGatherQueue(p, q, cqe);
      error = int32_t(q->reserved[kQueueError]);
      retired = q->reserved[kSqRetired];
      cqPending = q->reserved[kPendingCq];
      if (error) {
        pending = 0;
        Save();
        return;
      }
    }
    const uint32_t signals = checkpoint_count(pending, p->completion_interval);
    const uint32_t flags = (1u << 21) | (p->completion_interval > 1 ? (1u << 19) : 0u);
    for (uint32_t ordinal = 0; ordinal < signals; ++ordinal) {
      const uint32_t i = checkpoint_index(ordinal, pending, p->completion_interval);
      sqe.SetValue(i * 16, sqe.GetValue(i * 16) | flags);
    }
    // fix13: SQ slots are indexed modulo the 16384-basic-block ring
    // (kSqBbDepth = kSqDepth*4), not mod kSqDepth — see transport.hpp.
    const uint32_t first = produced & (kSqBbDepth - 1);
    const uint32_t head = pending < kSqBbDepth - first ? pending : kSqBbDepth - first;
    GlobalTensor<uint32_t> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(q->sq + uint64_t(first) * 64), head * 16);
    PipeBarrier<PIPE_ALL>();
    DataCopy(gm, sqe, head * 16);
    if (head != pending) {
      gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(q->sq), (pending - head) * 16);
      DataCopy(gm, sqe[head * 16], (pending - head) * 16);
    }
    PipeBarrier<PIPE_ALL>();
    produced += pending;
    cqPending += signals;
    pending = 0;
    // fix13: ring the SQ doorbell with the FULL 32-bit curHead (NIDS
    // udma_ops_real_impl.hpp:326), never a 16-bit mask — the hardware PI is
    // the unmasked value and the 16-bit mask rewound it every 65536.
    st_dev(produced, reinterpret_cast<__gm__ uint32_t*>(q->sq_db), 0);
    Save();
  }

 private:
  __aicore__ inline void Save() {
    q->sequence = produced;
    q->reserved[kPendingCq] = cqPending;
    q->reserved[kQueueError] = uint32_t(error);
    flush(reinterpret_cast<__gm__ uint32_t*>(q));
  }
  native_urma::FusedCall f{};
  __gm__ const Params* p = nullptr;
  __gm__ Queue* q = nullptr;
  TBuf<TPosition::VECCALC> buffer;
  LocalTensor<uint32_t> sqe, cqe;
  uint32_t produced = 0, retired = 0, cqPending = 0, pending = 0;
  int32_t error = 0;
  GatherPlaneView keyPlane{}, valuePlane{};
  Wqe prototype{};
  uint32_t initialized = 0;
  bool prepared = false;
};
}  // namespace
#define FUSED_ARGS                                                                                                     \
  uint64_t params, uint64_t query, uint64_t prefix, uint64_t table, uint64_t membership, uint64_t key, uint64_t value, \
      uint64_t ready, uint64_t hostK, uint64_t hostV, uint64_t hostPages, uint64_t pageSize, uint64_t kBytes,          \
      uint64_t vBytes, uint64_t hotTokens, uint64_t rows, uint64_t columns, uint64_t control, uint64_t keyMr,          \
      uint64_t valueMr
#define FUSED_VALUES                                                                                              \
  params, query, prefix, table, membership, key, value, ready, hostK, hostV, hostPages, pageSize, kBytes, vBytes, \
      hotTokens, rows, columns, control, keyMr, valueMr
extern "C" __global__ __aicore__ void dsa_kv_gather_urma_v2(FUSED_ARGS) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  native_urma::FusedCall f{FUSED_VALUES};
  UrmaGather remote;
  remote.Init(f);
  DsaKvGatherTilingData data{uint32_t(rows),
                             uint32_t(control),
                             uint32_t(columns),
                             uint32_t(pageSize),
                             uint32_t(hostPages),
                             uint32_t(kBytes),
                             uint32_t(vBytes),
                             hotTokens,
                             hostK,
                             hostV};
  KernelDsaKvGather<UrmaGather> op;
  op.Init(reinterpret_cast<GM_ADDR>(query), reinterpret_cast<GM_ADDR>(prefix), reinterpret_cast<GM_ADDR>(table),
          reinterpret_cast<GM_ADDR>(membership), reinterpret_cast<GM_ADDR>(key), reinterpret_cast<GM_ADDR>(value),
          reinterpret_cast<GM_ADDR>(ready), data, &remote);
  op.Process();
  remote.Drain();
}
extern "C" __global__ __aicore__ void dsa_kv_gather_urma_wait_v2(FUSED_ARGS) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  auto p = reinterpret_cast<__gm__ const Params*>(params);
  auto q = reinterpret_cast<__gm__ Queue*>(p->queues) + GetBlockIdx();
  flush(reinterpret_cast<__gm__ uint32_t*>(q));
  TPipe pipe;
  TBuf<TPosition::VECCALC> buffer;
  pipe.InitBuffer(buffer, kMaxWindow * sizeof(Wqe));
  WaitGatherQueue(p, q, buffer.Get<uint32_t>());
}
// Stream dependency joins every AIV. No global spin barrier or shared status
// writes in the transfer kernel. Failed batches never publish usable routes.
extern "C" __global__ __aicore__ void dsa_kv_gather_urma_finish_v2(FUSED_ARGS) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  auto p = reinterpret_cast<__gm__ const Params*>(params);
  auto queues = reinterpret_cast<__gm__ Queue*>(p->queues);
  int32_t error = *reinterpret_cast<__gm__ int32_t*>(p->latch);
  for (uint32_t i = 0; i < p->lanes; ++i) {
    flush(reinterpret_cast<__gm__ uint32_t*>(queues + i));
    if (!error) error = int32_t(queues[i].reserved[0]);
  }
  *reinterpret_cast<__gm__ int32_t*>(p->latch) = error;
  *reinterpret_cast<__gm__ int32_t*>(p->error) = error;
  flush(reinterpret_cast<__gm__ uint32_t*>(p->latch));
  flush(reinterpret_cast<__gm__ uint32_t*>(p->error));
  if (error) {
    auto out = reinterpret_cast<__gm__ int16_t*>(ready);
    const uint64_t width = control + 16;
    for (uint64_t i = 0; i < rows * width; ++i) {
      const uint64_t col = i % width;
      if (col == control + 4)
        out[i] = -1;
      else if (col >= control - 2048 && col < control)
        out[i] = 0;
    }
    PipeBarrier<PIPE_ALL>();
    for (uint64_t i = 0; i < rows * width; i += 16) flush(reinterpret_cast<__gm__ uint32_t*>(out + i));
  }
}
#undef FUSED_ARGS
#undef FUSED_VALUES
