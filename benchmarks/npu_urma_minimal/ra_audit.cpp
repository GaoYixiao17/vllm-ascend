// GLIBC audit observer for calls through dlsym as well as normal PLT bindings.
// Uses installed CANN declarations; never changes arguments or return codes.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <link.h>
#include <cstring>
#include <cstdio>
#include <hccp_ctx.h>
#include <acl/acl.h>
#include <arpa/inet.h>
static decltype(&RaCtxQpCreate) real_qp;
static decltype(&RaCtxCqCreate) real_cq;
static decltype(&RaCtxInit) real_ctx;
static decltype(&RaCtxLmemRegister) real_mr;
extern "C" unsigned la_version(unsigned) { return LAV_CURRENT; }
extern "C" unsigned la_objopen(link_map*, Lmid_t, uintptr_t*) {
    return LA_FLG_BINDTO | LA_FLG_BINDFROM;
}
static int observe_qp(void* ctx, QpCreateAttr* a, QpCreateInfo* info, void** qp) {
    std::fprintf(stderr, "RA_AUDIT_QP mode=%u sqDepth=%u rqDepth=%u transport=%u priority=%u tokenValue=%u tokenHandle=%p scq=%p rcq=%p srq=%p shareJfr=%u jfsFlags=%u rnr=%u timeout=%u piType=%u cstmFlags=%u sqebbNum=%u\n",
        a->ub.mode, a->sqDepth, a->rqDepth, a->transportMode, a->ub.priority,
        a->ub.tokenValue, a->ub.tokenIdHandle, a->scqHandle, a->rcqHandle,
        a->srqHandle, a->ub.flag.bs.shareJfr, a->ub.jfsFlag.value,
        a->ub.rnrRetry, a->ub.errTimeout, a->ub.extMode.piType,
        a->ub.extMode.cstmFlag.value, a->ub.extMode.sqebbNum);
    return real_qp(ctx, a, info, qp);
}
static int observe_cq(void* ctx, CqInfoT* i, void** cq) {
    std::fprintf(stderr, "RA_AUDIT_CQ mode=%u depth=%u flags=%u ceqn=%u\n",
        i->in.ub.mode, i->in.depth, i->in.ub.flag.value, i->in.ub.ceqn);
    return real_cq(ctx, i, cq);
}
static int observe_ctx(CtxInitCfg* cfg, CtxInitAttr* a, void** ctx) {
    char eid[INET6_ADDRSTRLEN]{}; inet_ntop(AF_INET6,&a->ub.eid,eid,sizeof(eid));
    std::fprintf(stderr, "RA_AUDIT_CTX mode=%d phy=%u eidIndex=%u eid=%s\n", cfg->mode, a->phyId, a->ub.eidIndex,eid);
    return real_ctx(cfg, a, ctx);
}
static int observe_mr(void* ctx, MrRegInfoT* r, void** mr) {
    std::fprintf(stderr,"RA_AUDIT_MR bytes=%llu flags=0x%x access=%u tokenPolicy=%u tokenValid=%u nonPin=%u tokenValue=%u tokenHandle=%p va=0x%llx reserved=%x,%x,%x,%x,%x,%x,%x,%x\n",
        (unsigned long long)r->in.mem.size,r->in.ub.flags.value,r->in.ub.flags.bs.access,
        r->in.ub.flags.bs.tokenPolicy,r->in.ub.flags.bs.tokenIdValid,r->in.ub.flags.bs.nonPin,
        r->in.ub.tokenValue,r->in.ub.tokenIdHandle,(unsigned long long)r->in.mem.addr,
        r->in.resv[0],r->in.resv[1],r->in.resv[2],r->in.resv[3],r->in.resv[4],r->in.resv[5],r->in.resv[6],r->in.resv[7]);
    return real_mr(ctx,r,mr);
}
extern "C" uintptr_t la_symbind64(Elf64_Sym* sym, unsigned, uintptr_t*, uintptr_t*, unsigned*, const char* name) {
    if (!std::strcmp(name, "RaCtxLmemRegister")) {
        real_mr = reinterpret_cast<decltype(real_mr)>(sym->st_value);
        return reinterpret_cast<uintptr_t>(&observe_mr);
    }
    if (!std::strcmp(name, "RaCtxQpCreate")) {
        real_qp = reinterpret_cast<decltype(real_qp)>(sym->st_value);
        return reinterpret_cast<uintptr_t>(&observe_qp);
    }
    if (!std::strcmp(name, "RaCtxCqCreate")) {
        real_cq = reinterpret_cast<decltype(real_cq)>(sym->st_value);
        return reinterpret_cast<uintptr_t>(&observe_cq);
    }
    if (!std::strcmp(name, "RaCtxInit")) {
        real_ctx = reinterpret_cast<decltype(real_ctx)>(sym->st_value);
        return reinterpret_cast<uintptr_t>(&observe_ctx);
    }
    return sym->st_value;
}
