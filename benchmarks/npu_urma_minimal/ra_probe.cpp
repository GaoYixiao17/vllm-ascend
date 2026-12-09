// Independent CANN RA resource probe. No NIDS symbols and no payload WRs.
#include <acl/acl.h>
#include <hccp.h>
#include <hccp_ctx.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>
#include <arpa/inet.h>
#include <tsd/tsd_client.h>
#include "client.hpp"

static void check(int rc, const char* where) {
    std::printf("API %s rc=%d\n", where, rc);
    if (rc) throw std::runtime_error(where);
}
#define CALL(x) check((x), #x)
int main(int argc, char** argv) {
    setbuf(stdout, nullptr);
    if (argc != 4 && argc != 5 && argc != 9 && argc != 10 && argc != 12 && argc != 13) {
        std::fprintf(stderr, "usage: ra_probe DEVICE URMA_DEVICE HDC_SERVICE_TYPE [INIT_NETWORK_MODE [KERNEL ENDPOINT_YAML SERVER_IP PORT [SEED_OFFSET [BATCH_WINDOW REPEATS [AIV_COUNT]]]]]\n");
        return 2;
    }
    int device = std::atoi(argv[1]);
    RaInitConfig init{}; init.phyId = device;
    init.nicPosition = argc >= 5 ? std::atoi(argv[4]) : NETWORK_OFFLINE;
    init.hdcType = std::atoi(argv[3]); init.enableHdcAsync = true;
    void *ctx = nullptr, *chan = nullptr, *cq = nullptr, *rcq = nullptr, *qp = nullptr, *token_handle = nullptr;
    bool acl = false, active = false, ra = false, tsd = false;
    pid_t sub_pid = -1;
    int status = 1;
    try {
        CALL(aclInit(nullptr)); acl = true;
        CALL(aclrtSetDevice(device)); active = true;
        char hdc_arg[32]; std::snprintf(hdc_arg, sizeof(hdc_arg), "--hdcType=%d", init.hdcType);
        ProcExtParam ext{}; ext.paramInfo = hdc_arg; ext.paramLen = std::strlen(hdc_arg) + 1;
        ProcOpenArgs open{}; open.procType = TSD_SUB_PROC_HCCP;
        open.extParamList = &ext; open.extParamCnt = 1; open.subPid = &sub_pid;
        CALL(TsdProcessOpen(device, &open));
        if (sub_pid <= 0) throw std::runtime_error("TSD returned invalid child PID");
        tsd = true;
        CALL(RaInit(&init)); ra = true;
        RaInfo ri{}; ri.mode = init.nicPosition; ri.phyId = device;
        unsigned n = 0; CALL(RaGetDevEidInfoNum(ri, &n));
        if (!n || n > 4096) throw std::runtime_error("invalid EID count");
        std::vector<HccpDevEidInfo> eids(n);
        CALL(RaGetDevEidInfoList(ri, eids.data(), &n));
        const HccpDevEidInfo* selected = nullptr;
        for (unsigned i = 0; i < n; ++i) {
            if (!std::strcmp(eids[i].name, argv[2])) {
                char candidate[INET6_ADDRSTRLEN]{};
                inet_ntop(AF_INET6,&eids[i].eid,candidate,sizeof(candidate));
                std::printf("EID_CANDIDATE index=%u name=%s eid=%s\n",i,eids[i].name,candidate);
                if (!selected) selected = &eids[i];
            }
        }
        if (!selected) throw std::runtime_error("requested EID absent; no fallback");
        char eid_text[INET6_ADDRSTRLEN]{};
        inet_ntop(AF_INET6, &selected->eid, eid_text, sizeof(eid_text));
        std::printf("ENDPOINT name=%s eid=%s type=%u die=%u chip=%u func=%u network_mode=%u\n",
            selected->name, eid_text, selected->type, selected->dieId,
            selected->chipId, selected->funcId, init.nicPosition);
        CtxInitCfg cfg{}; cfg.mode = init.nicPosition;
        CtxInitAttr attr{}; attr.phyId = device;
        attr.ub.eidIndex = selected->eidIndex; attr.ub.eid = selected->eid;
        CALL(RaCtxInit(&cfg, &attr, &ctx));
        DevBaseAttr caps{}; CALL(RaGetDevBaseAttr(ctx, &caps));
        std::printf("PRIORITY_TABLE_BEGIN\n");
        for (unsigned i = 0; i < MAX_PRIORITY_CNT; ++i) {
            const auto& slot = caps.ub.priorityInfo[i];
            std::printf("PRIORITY slot=%u SL=%u rtp=%u ctp=%u utp=%u raw=0x%x\n",
                i, slot.SL, slot.tpType.bs.rtp, slot.tpType.bs.ctp,
                slot.tpType.bs.utp, slot.tpType.value);
        }
        std::printf("PRIORITY_TABLE_END\n");
        HccpTokenId token{};
        CALL(RaCtxTokenIdAlloc(ctx, &token, &token_handle));
        // Configuration observed through the public RA API on this firmware.
        // HCOMM HrtRaUbCreateJfcUserCtl deliberately uses no CPU event channel.
        CqInfoT cqinfo{}; cqinfo.in.chanHandle = nullptr; cqinfo.in.depth = 16384;
        cqinfo.in.ub.mode = JFC_MODE_USER_CTL_NORMAL;
        CALL(RaCtxCqCreate(ctx, &cqinfo, &cq));
        CqInfoT recvinfo{}; recvinfo.in = cqinfo.in;
        CALL(RaCtxCqCreate(ctx, &recvinfo, &rcq));
        QpCreateAttr qa{}; qa.scqHandle = cq; qa.rcqHandle = rcq; qa.srqHandle = cq;
        qa.sqDepth = 4096; qa.rqDepth = 256;
        qa.ub.mode = JETTY_MODE_USER_CTL_NORMAL;
        qa.ub.tokenIdHandle = token_handle; qa.ub.tokenValue = 4242;
        qa.ub.rnrRetry = 7; qa.ub.errTimeout = 0;
        qa.ub.flag.bs.shareJfr = 1; qa.ub.jfsFlag.bs.errorSuspend = 1;
        qa.ub.extMode.sqebbNum = 4096;
        bool ctp = false;
        for (unsigned i = 0; i < MAX_PRIORITY_CNT; ++i) {
            if (caps.ub.priorityInfo[i].tpType.bs.ctp) {
                qa.ub.priority = i; ctp = true; break;
            }
        }
        if (!ctp) throw std::runtime_error("no CTP priority slot");
        // enum value is supplied by the installed header, not an assumed NIDS ABI.
        qa.transportMode = CONN_RM;
        QpCreateInfo qi{}; CALL(RaCtxQpCreate(ctx, &qa, &qi, &qp));
        std::printf("RESOURCE sq=0x%llx wqebb=%llu db=0x%llx db_token=%u cq=0x%llx cqe_size=%u cq_swdb=0x%llx\n",
            (unsigned long long)qi.ub.sqBuffVa, (unsigned long long)qi.ub.wqebbSize,
            (unsigned long long)qi.ub.dbAddr, qi.ub.dbTokenId,
            (unsigned long long)cqinfo.out.bufAddr, cqinfo.out.cqeSize,
            (unsigned long long)cqinfo.out.swdbAddr);
        if (!qi.ub.sqBuffVa || !qi.ub.dbAddr || !cqinfo.out.bufAddr)
            throw std::runtime_error("missing device queue resource");
        if(argc>=9) verify_transport(ctx,qp,qi,cqinfo,qa,token_handle,argv[5],argv[6],argv[7],std::stoul(argv[8]),argc>=10?std::stoul(argv[9]):0,argc>=12?std::stoul(argv[10]):0,argc>=12?std::stoul(argv[11]):30,argc==13?std::stoul(argv[12]):1);
        else std::puts("PASS resource_creation_only; no NPU transfer submitted");
        status = 0;
    } catch (const std::exception& e) { std::fprintf(stderr, "FAIL %s\n", e.what()); }
    auto cleanup = [&status](int rc, const char* name) {
        std::printf("CLEANUP %s rc=%d\n", name, rc);
        if (rc) status = 1;
    };
    if (qp) cleanup(RaCtxQpDestroy(qp), "RaCtxQpDestroy");
    if (rcq) cleanup(RaCtxCqDestroy(ctx, rcq), "RaCtxCqDestroy (receive)");
    if (cq) cleanup(RaCtxCqDestroy(ctx, cq), "RaCtxCqDestroy");
    if (chan) cleanup(RaCtxChanDestroy(ctx, chan), "RaCtxChanDestroy");
    if (token_handle) cleanup(RaCtxTokenIdFree(ctx, token_handle), "RaCtxTokenIdFree");
    if (ctx) cleanup(RaCtxDeinit(ctx), "RaCtxDeinit");
    if (ra) cleanup(RaDeinit(&init), "RaDeinit");
    if (tsd) cleanup(TsdProcessClose(device, sub_pid), "TsdProcessClose (own child)");
    if (active) cleanup(aclrtResetDevice(device), "aclrtResetDevice (own context)");
    if (acl) cleanup(aclFinalize(), "aclFinalize");
    return status;
}
