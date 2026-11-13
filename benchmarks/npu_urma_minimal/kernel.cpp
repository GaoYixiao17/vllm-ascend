// Single AIV, one fresh queue slot, one outstanding request. No CPU WR path.
#include "kernel_operator.h"
#include "kernel_params.hpp"
using namespace AscendC;
using namespace minimal_urma;
__aicore__ inline void publish_result(GM_ADDR result) {
    GlobalTensor<uint32_t> first, last;
    first.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(result),16);
    last.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(result)+16,3);
    DataCacheCleanAndInvalid<uint32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(first);
    DataCacheCleanAndInvalid<uint32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(last);
}
extern "C" __global__ __aicore__ void minimal_urma_smoke(GM_ADDR params, GM_ADDR result) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (GetBlockIdx()!=0 || GetSubBlockIdx()!=0) return;
    auto p=reinterpret_cast<__gm__ const KernelParams*>(params);
    auto out=reinterpret_cast<__gm__ KernelResult*>(result);
    out->status=p->cq_depth_shift;
    out->stage=6;
    publish_result(result);
}
extern "C" __global__ __aicore__ void minimal_urma_inspect(GM_ADDR params, GM_ADDR result) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (GetBlockIdx() != 0 || GetSubBlockIdx() != 0) return;
    auto p = reinterpret_cast<__gm__ const KernelParams*>(params);
    auto out = reinterpret_cast<__gm__ KernelResult*>(result);
    TPipe pipe; TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(scratch,128);
    auto cqe=scratch.Get<uint32_t>();
    GlobalTensor<uint32_t> cq;
    cq.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(p->cq_slot),16);
    DataCopy(cqe,cq,16);
    PipeBarrier<PIPE_ALL>();
    for(unsigned i=0;i<16;++i) out->raw_cqe[i]=cqe.GetValue(i);
    out->stage=5;
    publish_result(result);
}
extern "C" __global__ __aicore__ void minimal_urma_io(GM_ADDR params, GM_ADDR result) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (GetBlockIdx() != 0 || GetSubBlockIdx() != 0) return;
    auto p = reinterpret_cast<__gm__ const KernelParams*>(params);
    auto out = reinterpret_cast<__gm__ KernelResult*>(result);
    out->stage = 1;
    publish_result(result);
    if (p->directly_mapped != 1 || !p->sq_slot || !p->cq_slot ||
        !p->sq_doorbell || !p->cq_doorbell || p->cq_depth_shift != 14 ||
        p->max_polls == 0 || p->max_polls > 1000000) return;
    Request r{};
    r.local = p->request.local; r.remote = p->request.remote;
    r.bytes = p->request.bytes; r.local_token = p->request.local_token;
    r.remote_token = p->request.remote_token; r.remote_segment = p->request.remote_segment;
    r.tpn = p->request.tpn; r.pi = p->request.pi; r.owner = p->request.owner;
    r.read = p->request.read; r.token_enabled = p->request.token_enabled;
    for (unsigned i = 0; i < 4; ++i) r.eid[i] = p->request.eid[i];
    if (!valid(r)) return;
    Wqe w = encode(r);
    TPipe pipe; TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(scratch,256);
    auto wqe=scratch.Get<uint32_t>();
    auto cqe=wqe[32];
    GlobalTensor<uint32_t> sq, cq;
    sq.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(p->sq_slot), 16);
    cq.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(p->cq_slot), 16);
    for (unsigned i = 0; i < 16; ++i) wqe.SetValue(i, w.word[i]);
    PipeBarrier<PIPE_ALL>();
    DataCopy(sq,wqe,16);
    PipeBarrier<PIPE_ALL>();
    st_dev(p->next_pi,reinterpret_cast<__gm__ uint32_t*>(p->sq_doorbell),0);
    out->stage = 2;
    for (uint32_t poll = 0; poll < p->max_polls; ++poll) {
        DataCopy(cqe,cq,16);
        PipeBarrier<PIPE_ALL>();
        uint32_t dw0 = cqe.GetValue(0);
        if (!complete(dw0, p->ci, p->cq_depth_shift)) continue;
        PipeBarrier<PIPE_ALL>();
        for (unsigned i = 0; i < 16; ++i) out->raw_cqe[i] = cqe.GetValue(i);
        out->status = status(dw0); out->substatus = substatus(dw0);
        st_dev((p->ci+1)&0xffffff,reinterpret_cast<__gm__ uint32_t*>(p->cq_doorbell),0);
        out->stage = 3;
        publish_result(result);
        return;
    }
    out->stage = 4;
    publish_result(result);
}

// This pinned RA normal-SQ configuration allocates four 64B WQEBBs per
// requested depth entry, matching HCOMM SetWqInfo: 4096 * 4 = 16384.
// One AIV posts bounded windows and consumes every completion. Absolute sequence
// numbers preserve SQ owner and CQ phase across repeated batches and ring wraps.
extern "C" __global__ __aicore__ void minimal_urma_batch(GM_ADDR params, GM_ADDR result) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    // AIV-only kernels use the vector block ID directly. Each block owns one
    // queue pair and a disjoint payload/result slice; no shared producer index.
    uint32_t lane=GetBlockIdx();
    auto p=reinterpret_cast<__gm__ const KernelParams*>(params)+lane;
    auto out=reinterpret_cast<__gm__ KernelResult*>(result)+lane;
    result=reinterpret_cast<GM_ADDR>(out);
    out->stage=1;
    if(p->directly_mapped!=1 || !p->count || p->count>4096 || !p->window ||
       p->window>4096 || p->cq_depth_shift!=14 || !p->max_polls ||
       p->max_polls>1000000) { publish_result(result); return; }
    Request r{};
    r.bytes=p->request.bytes; r.local_token=p->request.local_token;
    r.remote_token=p->request.remote_token; r.remote_segment=p->request.remote_segment;
    r.tpn=p->request.tpn; r.read=p->request.read;
    r.token_enabled=p->request.token_enabled;
    for(unsigned i=0;i<4;++i) r.eid[i]=p->request.eid[i];
    TPipe pipe; TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(scratch,256);
    auto wqe=scratch.Get<uint32_t>(); auto cqe=wqe[32];
    uint64_t start=GetSystemCycle();
    for(uint32_t begin=0;begin<p->count;begin+=p->window) {
        uint32_t end=begin+p->window; if(end>p->count) end=p->count;
        for(uint32_t j=begin;j<end;++j) {
            uint32_t seq=p->next_pi+j;
            r.local=p->request.local+uint64_t(j)*p->local_stride;
            r.remote=p->request.remote+uint64_t(j)*p->remote_stride;
            // sqe_bb_idx is for direct-WQE MMIO, reserved in normal SQ mode.
            r.pi=0; r.owner=1^((seq>>14)&1);
            if(!valid(r)) { publish_result(result); return; }
            Wqe w=encode(r);
            for(unsigned k=0;k<16;++k) wqe.SetValue(k,w.word[k]);
            PipeBarrier<PIPE_ALL>();
            GlobalTensor<uint32_t> sq;
            sq.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(p->sq_slot+uint64_t(seq&16383)*64),16);
            DataCopy(sq,wqe,16); PipeBarrier<PIPE_ALL>();
        }
        st_dev((p->next_pi+end)&0xffffff,reinterpret_cast<__gm__ uint32_t*>(p->sq_doorbell),0);
        out->stage=2;
        for(uint32_t j=begin;j<end;++j) {
            uint32_t ci=p->ci+j;
            GlobalTensor<uint32_t> cq;
            cq.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(p->cq_slot+uint64_t(ci&16383)*64),16);
            bool ready=false;
            for(uint32_t poll=0;poll<p->max_polls;++poll) {
                DataCopy(cqe,cq,16); PipeBarrier<PIPE_ALL>();
                if(complete(cqe.GetValue(0),ci,14)) { ready=true; break; }
            }
            uint32_t dw0=cqe.GetValue(0);
            if(!ready || status(dw0) || substatus(dw0)) {
                for(unsigned k=0;k<16;++k) out->raw_cqe[k]=cqe.GetValue(k);
                out->status=status(dw0); out->substatus=substatus(dw0);
                out->stage=ready?7:4; out->ticks=GetSystemCycle()-start;
                publish_result(result); return;
            }
            out->completed=j+1;
        }
        st_dev((p->ci+end)&0xffffff,reinterpret_cast<__gm__ uint32_t*>(p->cq_doorbell),0);
    }
    out->ticks=GetSystemCycle()-start; out->stage=3;
    publish_result(result);
}
