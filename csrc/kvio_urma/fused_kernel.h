// SPDX-License-Identifier: Apache-2.0
#include "fused.hpp"
// The ACLNN mapped operator and native URMA entry use the same miss compaction,
// page lookup, slot calculation and ready-route implementation.
struct DsaKvGatherTilingData {
  uint32_t rows, control, columns, pageSize, hostPages, kBytes, vBytes;
  uint64_t hotTokens, hostK, hostV;
};
#include "../attention/dsa_kv_gather/op_kernel/dsa_kv_gather_impl.h"
namespace {
class UrmaGather {
 public:
  static constexpr bool ENABLED = true;
  __aicore__ inline void Init(const native_urma::FusedCall& call) {
    f = call;
    p = reinterpret_cast<__gm__ const Params*>(call.params);
    q = reinterpret_cast<__gm__ Queue*>(p->queues) + GetBlockIdx();
    // Refresh persistent sequence before writing the status on its cache line.
    flush(reinterpret_cast<__gm__ uint32_t*>(q));
    sequence = q->sequence;
    error = *reinterpret_cast<__gm__ int32_t*>(p->latch);
    if (!p->window || p->window > kMaxWindow) error = -54;
    q->reserved[0] = uint32_t(error);
    flush(reinterpret_cast<__gm__ uint32_t*>(q));
  }
  __aicore__ inline void InitBuffer(TPipe& owner) {
    owner.InitBuffer(buffer, 2 * kMaxWindow * sizeof(Wqe));
    sqe = buffer.Get<uint32_t>();
    cqe = sqe[kMaxWindow * 16];
  }
  __aicore__ inline void Read(uint64_t slot, uint64_t source) {
    Plane(f.keyMr, slot, source, f.kBytes, f.hostK);
    if (f.vBytes) Plane(f.valueMr, slot, source, f.vBytes, f.hostV);
  }
  __aicore__ inline void Plane(uint64_t mr, uint64_t slot, uint64_t source, uint64_t width, uint64_t base) {
    if (error) return;
    auto regions = reinterpret_cast<__gm__ const Region*>(p->regions);
    if (mr >= p->region_count || slot >= f.hotTokens || source >= f.hostPages * f.pageSize ||
        width > regions[mr].bytes || slot > (regions[mr].bytes - width) / width ||
        base > p->remote_bytes || width > p->remote_bytes - base ||
        source > (p->remote_bytes - base - width) / width) { error = -53; return; }
    uint64_t remaining = width, offset = 0;
    while (remaining && !error) {
      Request request{};
      request.read = 1;
      request.tpn = p->tpn;
      request.remote_segment = p->segment;
      for (unsigned j = 0; j < 4; ++j) request.eid[j] = p->eid[j];
      request.local = regions[mr].address + slot * width + offset;
      request.remote = p->remote + base + source * width + offset;
      request.bytes = request_bytes(remaining, true);
      request.owner = 1 ^ (((sequence + pending) >> 14) & 1);
      const auto w = encode(request);
      for (unsigned j = 0; j < 16; ++j) sqe.SetValue(pending * 16 + j, w.word[j]);
      ++pending;
      remaining -= request.bytes;
      offset += request.bytes;
      if (pending == p->window) Drain();
    }
  }
  __aicore__ inline void Drain() {
    if (pending) {
      const uint32_t first = sequence & (kRingDepth - 1);
      const uint32_t head = pending < kRingDepth - first ? pending : kRingDepth - first;
      GlobalTensor<uint32_t> gm;
      gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(q->sq + uint64_t(first) * 64), head * 16);
      PipeBarrier<PIPE_ALL>();
      DataCopy(gm, sqe, head * 16);
      if (head != pending) {
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(q->sq), (pending - head) * 16);
        DataCopy(gm, sqe[head * 16], (pending - head) * 16);
      }
      PipeBarrier<PIPE_ALL>();
      st_dev((sequence + pending) & 0xffffff, reinterpret_cast<__gm__ uint32_t*>(q->sq_db), 0);
      uint32_t completed = 0, idle = 0;
      while (completed < pending) {
        const uint32_t index = sequence & (kRingDepth - 1);
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(q->cq + uint64_t(index) * 64), 16);
        DataCopy(cqe, gm, 16);
        PipeBarrier<PIPE_ALL>();
        const uint32_t word = cqe.GetValue(0);
        if (complete(word, sequence, 14)) {
          if (status(word) || substatus(word)) error = -int32_t(0x10000 + (status(word) << 8) + substatus(word));
          ++sequence;
          ++completed;
          idle = 0;
        } else if (++idle == 100000) { error = -55; break; }
      }
      st_dev(sequence & 0xffffff, reinterpret_cast<__gm__ uint32_t*>(q->cq_db), 0);
      pending = 0;
    }
    q->sequence = sequence;
    q->reserved[0] = uint32_t(error);
    flush(reinterpret_cast<__gm__ uint32_t*>(q));
  }
 private:
  native_urma::FusedCall f{};
  __gm__ const Params* p = nullptr;
  __gm__ Queue* q = nullptr;
  TBuf<TPosition::VECCALC> buffer;
  LocalTensor<uint32_t> sqe, cqe;
  uint32_t sequence = 0, pending = 0;
  int32_t error = 0;
};
}
#define FUSED_ARGS uint64_t params, uint64_t query, uint64_t prefix, uint64_t table, uint64_t membership, \
 uint64_t key, uint64_t value, uint64_t ready, uint64_t hostK, uint64_t hostV, uint64_t hostPages, \
 uint64_t pageSize, uint64_t kBytes, uint64_t vBytes, uint64_t hotTokens, uint64_t rows, uint64_t columns, \
 uint64_t control, uint64_t keyMr, uint64_t valueMr
#define FUSED_VALUES params, query, prefix, table, membership, key, value, ready, hostK, hostV, hostPages, \
 pageSize, kBytes, vBytes, hotTokens, rows, columns, control, keyMr, valueMr
extern "C" __global__ __aicore__ void dsa_kv_gather_urma_v1(FUSED_ARGS) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  native_urma::FusedCall f{FUSED_VALUES};
  UrmaGather remote;
  remote.Init(f);
  DsaKvGatherTilingData data{uint32_t(rows), uint32_t(control), uint32_t(columns), uint32_t(pageSize),
    uint32_t(hostPages), uint32_t(kBytes), uint32_t(vBytes), hotTokens, hostK, hostV};
  KernelDsaKvGather<UrmaGather> op;
  op.Init(reinterpret_cast<GM_ADDR>(query), reinterpret_cast<GM_ADDR>(prefix), reinterpret_cast<GM_ADDR>(table),
    reinterpret_cast<GM_ADDR>(membership), reinterpret_cast<GM_ADDR>(key), reinterpret_cast<GM_ADDR>(value),
    reinterpret_cast<GM_ADDR>(ready), data, &remote);
  op.Process();
  remote.Drain();
}
// Stream dependency joins every AIV. No global spin barrier or shared status
// writes in the transfer kernel. Failed batches never publish usable routes.
extern "C" __global__ __aicore__ void dsa_kv_gather_urma_finish_v1(FUSED_ARGS) {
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
      if (col == control + 4) out[i] = -1;
      else if (col >= control - 2048 && col < control) out[i] = 0;
    }
    PipeBarrier<PIPE_ALL>();
    for (uint64_t i = 0; i < rows * width; i += 16)
      flush(reinterpret_cast<__gm__ uint32_t*>(out + i));
  }
}
#undef FUSED_ARGS
#undef FUSED_VALUES
