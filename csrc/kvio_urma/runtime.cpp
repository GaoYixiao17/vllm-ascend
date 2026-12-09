// SPDX-License-Identifier: Apache-2.0
// Worker-owned C API. Caller owns ACL initialization, device and stream.
#include <acl/acl.h>
#include <hccp.h>
#include <hccp_async_ctx.h>
#include <hccp_ctx.h>
#include <runtime/kernel.h>
#include <tsd/tsd_client.h>
#include <urma_types.h>

#include <unistd.h>

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "allocation_registry.hpp"
#include "endpoint.hpp"
#include "transport.hpp"
#include "gather.hpp"
#include "fused.hpp"
#include "async_queue.hpp"
using namespace native_urma;
static_assert(uint32_t(URMA_CTP) == kCtpTransportType, "unsupported native CTP transport ABI");
static_assert(uint32_t(URMA_RTP) == kRtpTransportType, "unsupported native RTP transport ABI");
static void check_call(int rc, const char* call) {
  if (rc)
    throw std::runtime_error(std::string(call) + " rc=" + std::to_string(rc));
}
#define URMA_CALL(x) check_call((x), #x)
/* Teardown must never bail out mid-way: every URMA_CALL that throws out of
 * close() skips RaCtxDeinit/RaDeinit, and each skipped deinit leaks one
 * device-side HCCP ctx on the aicpu — ctxs accumulate until the device
 * mailbox wedges with ENOMEM (see DEV_NOTES_20261208_NIGHT.md §4.6/§4.6.1:
 * mbx stats ~1774 pending events, post -16 EBUSY, chip-reset-only healing).
 * All close()-path steps therefore log and continue. */
static void teardown_call(int rc, const char* call) {
  if (rc)
    std::fprintf(stderr, "Native URMA teardown step %s rc=%d (continuing)\n",
                 call, rc);
}
#define TEARDOWN_CALL(x) teardown_call((x), #x)
// Exported by libra.so but only declared in the source tree's hccp_async.h,
// which CANN 9.1 shipped headers omit.
extern "C" int RaGetAsyncReqResult(void *reqHandle, int *reqResult);
static void require(bool ok, const char* msg) {
  if (!ok) throw std::runtime_error(msg);
}
static void unhex(const std::string& text, void* dst, unsigned bytes) {
  require(text.size() == bytes * 2, "invalid endpoint hex size");
  auto p = static_cast<unsigned char*>(dst);
  for (unsigned i = 0; i < bytes; ++i) {
    size_t used = 0;
    auto n = std::stoul(text.substr(i * 2, 2), &used, 16);
    require(used == 2, "invalid hex");
    p[i] = n;
  }
}
struct NativeContext {
  struct Resources {
    void *qp = nullptr, *cq = nullptr, *rcq = nullptr;
    Queue state{};
  };
  unsigned device = 0, physical_device = 0, lanes = 0;
  bool initialized = false, tsd = false;
  pid_t child = -1;
  // UB-C and UB-G share the Ubc profile; only the transport-point type differs.
  // The kind is resolved once in open() so JFS priority slots and the import
  // always agree, avoiding the mismatched-slot empty-CQ failure mode.
  TransportKind kind = TransportKind::kCtp;
  // EID of the created local jetty, in network order, taken from the QpKey the
  // driver fills at RaCtxQpCreate. TP queries must use this jetty EID, not the
  // context EID: perftest convention, and the two can differ.
  union HccpEid jetty_eid{};
  bool jetty_eid_captured = false;
  /* Local jetty identity from QpCreateInfo.ub (uasid + jetty id) plus the
   * selected local RTP TP handle. Together with the fixed 4242 token these
   * are the exact facts the server's reciprocal IMPORT needs (host_server.c
   * "IMPORT <eid> <uasid> <id> <token> <client_tp>" handler), exposed through
   * the KVIO_WIRE_INFO_FILE side channel for the wire bootstrap's phase 2.5. */
  uint32_t jetty_uasid = 0, jetty_jetty_id = 0;
  uint64_t local_tp_handle = 0;
  // Pending import diagnostics from the extended RTP import. peer_tpn comes
  // from the kernel's IMPORT ioctl output; zero means the TP never activated
  // and every later CQE would be dropped (LOC_ACCESS_ERR + tpn=0 pattern).
  unsigned peer_tpn = 0;
  RaInitConfig init{};
  void *ctx = nullptr, *token = nullptr, *remote_qp = nullptr,
       *remote_mem = nullptr;
  void *queue_memory = nullptr, *region_memory = nullptr, *args[2]{};
  rtBinHandle bin = nullptr;
  int transfer_stub = 0, finish_stub = 0;
  int gather_stub = 0, finish_gather_stub = 0;
  int fused_stub = 0, fused_wait_stub = 0, fused_finish_stub = 0;
  bool fused_enabled = false, fused_started = false;
  bool gather_enabled = false;
  std::vector<char> image;
  std::vector<Resources> queues;
  Params base{};
  bool closing = false;
  std::unique_ptr<AllocationRegistry> allocation_registry;
  // No destructor calls ACL after worker teardown. Explicit close is required.
  void close() {
    closing = true;
    TEARDOWN_CALL(aclrtSynchronizeDevice());
    for (auto& q : queues)
      if (q.qp) {
        TEARDOWN_CALL(RaCtxQpDestroy(q.qp));
        q.qp = nullptr;
      }
    if (allocation_registry) allocation_registry->close();
    if (remote_mem) {
      TEARDOWN_CALL(RaCtxRmemUnimport(ctx, remote_mem));
      remote_mem = nullptr;
    }
    if (remote_qp) {
      TEARDOWN_CALL(RaCtxQpUnimport(ctx, remote_qp));
      remote_qp = nullptr;
    }
    for (auto& q : queues) {
      if (q.rcq) {
        TEARDOWN_CALL(RaCtxCqDestroy(ctx, q.rcq));
        q.rcq = nullptr;
      }
      if (q.cq) {
        TEARDOWN_CALL(RaCtxCqDestroy(ctx, q.cq));
        q.cq = nullptr;
      }
    }
    if (bin) {
      TEARDOWN_CALL(rtDevBinaryUnRegister(bin));
      bin = nullptr;
    }
    for (auto& arg : args)
      if (arg) {
        TEARDOWN_CALL(aclrtFree(arg));
        arg = nullptr;
      }
    if (region_memory) {
      TEARDOWN_CALL(aclrtFree(region_memory));
      region_memory = nullptr;
    }
    if (queue_memory) {
      TEARDOWN_CALL(aclrtFree(queue_memory));
      queue_memory = nullptr;
    }
    if (token) {
      TEARDOWN_CALL(RaCtxTokenIdFree(ctx, token));
      token = nullptr;
    }
    if (ctx) {
      TEARDOWN_CALL(RaCtxDeinit(ctx));
      ctx = nullptr;
    }
    if (initialized) {
      TEARDOWN_CALL(RaDeinit(&init));
      initialized = false;
    }
    if (tsd) {
      TEARDOWN_CALL(TsdProcessClose(device, child));
      tsd = false;
    }
  }
  void initialize_context(const char* name) {
    RaInfo ri{};
    ri.mode = 1;
    ri.phyId = physical_device;
    unsigned count = 0;
    // HCCL may already own the process-wide online RA/HDC service. A second
    // RaInit then fails with EEXIST. Probe the usable public API first; borrow
    // that service without opening/closing its TSD child or calling RaDeinit.
    const bool borrow_ra = RaGetDevEidInfoNum(ri, &count) == 0 && count > 0;
    if (!borrow_ra) initialize_owned_ra();
    URMA_CALL(RaGetDevEidInfoNum(ri, &count));
    require(count && count <= 4096, "invalid EID count");
    std::vector<HccpDevEidInfo> eids(count);
    URMA_CALL(RaGetDevEidInfoList(ri, eids.data(), &count));
    // Optional EID-based endpoint selection: KVIO_EID_SELECT carries the 32-hex
    // target EID so the caller can bind the context to a specific fabric EID
    // instead of the first name match (multiple urma endpoints on one NPU carry
    // different EIDs — host-channel vs fabric subnets).
    char eid_select[33]{};
    if (const char* env = std::getenv("KVIO_EID_SELECT"); env && *env) {
      std::snprintf(eid_select, sizeof eid_select, "%s", env);
      for (char* p = eid_select; *p; ++p) *p = char(std::tolower(*p));
    }
    const HccpDevEidInfo* selected = nullptr;
    for (auto& eid : eids) {
      char hex[33]{};
      for (unsigned i = 0; i < 16; ++i)
        std::snprintf(hex + 2 * i, 3, "%02x", eid.eid.raw[i]);
      std::fprintf(stderr, "Native URMA candidate name=%s eid=%s eidIndex=%u "
                   "physical_npu=%u\n", eid.name, hex, eid.eidIndex, physical_device);
      if (*eid_select && !std::strcmp(eid_select, hex)) {
        selected = &eid;
        break;
      }
    }
    if (!selected && !*eid_select)
      for (auto& eid : eids)
        if (!std::strcmp(name, eid.name)) {
          selected = &eid;
          break;
        }
    if (!selected) {
      std::set<std::string> names;
      for (const auto& eid : eids) names.emplace(eid.name);
      for (const auto& candidate : names)
        std::fprintf(stderr, "Native URMA candidate name=%s physical_npu=%u\n",
                     candidate.c_str(), physical_device);
      throw std::runtime_error("requested native URMA endpoint absent");
    }
    CtxInitCfg cfg{};
    cfg.mode = 1;
    CtxInitAttr attr{};
    attr.phyId = physical_device;
    attr.ub.eidIndex = selected->eidIndex;
    attr.ub.eid = selected->eid;
    URMA_CALL(RaCtxInit(&cfg, &attr, &ctx));
    HccpTokenId tok{};
    URMA_CALL(RaCtxTokenIdAlloc(ctx, &tok, &token));
    std::fprintf(stderr, "Native URMA RA ownership=%s physical_device=%u\n",
                 borrow_ra ? "caller" : "worker", physical_device);
  }
  void initialize_owned_ra() {
    char hdc[] = "--hdcType=18";
    ProcExtParam ext{};
    ext.paramInfo = hdc;
    ext.paramLen = sizeof(hdc);
    ProcOpenArgs oa{};
    oa.procType = TSD_SUB_PROC_HCCP;
    oa.extParamList = &ext;
    oa.extParamCnt = 1;
    oa.subPid = &child;
    URMA_CALL(TsdProcessOpen(device, &oa));
    require(child > 0, "invalid HCCP PID");
    tsd = true;
    init.phyId = physical_device;
    init.nicPosition = 1;
    init.hdcType = 18;
    init.enableHdcAsync = true;
    URMA_CALL(RaInit(&init));
    initialized = true;
  }
  std::vector<Queue> create_queues() {
    DevBaseAttr caps{};
    URMA_CALL(RaGetDevBaseAttr(ctx, &caps));
    QpCreateAttr qa{};
    qa.sqDepth = kSqDepth;
    qa.rqDepth = 256;
    qa.transportMode = CONN_RM;
    qa.ub.mode = JETTY_MODE_USER_CTL_NORMAL;
    qa.ub.tokenIdHandle = token;
    qa.ub.tokenValue = 4242;
    qa.ub.rnrRetry = 7;
    qa.ub.flag.bs.shareJfr = 1;
    /* fix9 (SQ-4096-wrap flush): NIDS production AIV stack sets
     * jfsFlag.value=2 -> outorderComp=1, errorSuspend=0 (ub_v2_resource.cpp:1791).
     * errorSuspend=1 makes the firmware suspend the JFS and flush every
     * in-flight WQE (CQE status 0x06 WR_FLUSH) once any error condition trips
     * at the wrap; error-continue keeps the remaining WQEs executing. */
    qa.ub.jfsFlag.bs.errorSuspend = 0;
    qa.ub.jfsFlag.bs.outorderComp = 1;
    qa.ub.extMode.sqebbNum = kSqDepth;
    qa.ub.priority = select_priority(MAX_PRIORITY_CNT, kind, [&](unsigned i) {
      return kind == TransportKind::kRtp ? caps.ub.priorityInfo[i].tpType.bs.rtp
                                         : caps.ub.priorityInfo[i].tpType.bs.ctp;
    });
    queues.resize(lanes);
    std::vector<Queue> states;
    for (auto& q : queues) {
      CqInfoT cq{};
      cq.in.depth = kRingDepth;
      cq.in.ub.mode = JFC_MODE_USER_CTL_NORMAL;
      URMA_CALL(RaCtxCqCreate(ctx, &cq, &q.cq));
      CqInfoT rcq{};
      rcq.in = cq.in;
      URMA_CALL(RaCtxCqCreate(ctx, &rcq, &q.rcq));
      qa.scqHandle = q.cq;
      qa.rcqHandle = q.rcq;
      qa.srqHandle = q.cq;
      QpCreateInfo qi{};
      URMA_CALL(RaCtxQpCreate(ctx, &qa, &qi, &q.qp));
      require(qi.ub.sqBuffVa && qi.ub.dbAddr && cq.out.bufAddr &&
                  cq.out.swdbAddr && qi.ub.dbTokenId == 0 &&
                  qi.ub.wqebbSize == 64 && cq.out.cqeSize == 64,
              "unsupported normal queue mapping");
      // QpKey layout is jetty_id(24) + trans_mode(4); jetty_id starts with the
      // 16-byte EID in network order. Every jetty on this context shares that
      // EID, so capture it once for RTP TP queries.
      if (!jetty_eid_captured) {
        std::memcpy(jetty_eid.raw, qi.key.value, sizeof(jetty_eid.raw));
        jetty_uasid = qi.ub.uasid;
        jetty_jetty_id = qi.ub.id;
        jetty_eid_captured = true;
      }
      q.state.sq = qi.ub.sqBuffVa;
      q.state.cq = cq.out.bufAddr;
      q.state.sq_db = qi.ub.dbAddr;
      q.state.cq_db = cq.out.swdbAddr;
      states.push_back(q.state);
    }
    return states;
  }
  // Query the RTP transport point from this endpoint towards the peer. The
  // lookup keeps the peer EID in network order; base.eid is byte-reversed only
  // for the AIV WQE encoding. The local endpoint is the created jetty's EID
  // from its QpKey, never the context EID. Selecting the newest (last) entry
  // avoids unreachable TPs left behind by abnormally exited processes, and
  // UMC_TP_INDEX overrides the selection for residual-TP triage.
  uint64_t lookup_local_tp(const EndpointValues& values) {
    require(jetty_eid_captured, "RTP TP query requires a created local jetty");
    unsigned char network_eid[16];
    unhex(values.at("eid"), network_eid, 16);
    GetTpCfg cfg{};
    cfg.flag.bs.rtp = 1;  // RTP query flag; CTP imports never query TPs.
    cfg.transMode = CONN_RM;
    cfg.localEid = jetty_eid;
    std::memcpy(cfg.peerEid.raw, network_eid, 16);
    HccpTpInfo infos[HCCP_MAX_TPID_INFO_NUM]{};
    unsigned num = HCCP_MAX_TPID_INFO_NUM;
    {
      char lhex[33]{}, phex[33]{};
      for (unsigned i = 0; i < 16; ++i) {
        std::snprintf(lhex + 2 * i, 3, "%02x", cfg.localEid.raw[i]);
        std::snprintf(phex + 2 * i, 3, "%02x", cfg.peerEid.raw[i]);
      }
      std::fprintf(stderr, "Native URMA tp_query local=%s peer=%s flag_rtp=1 mode=RM\n",
                   lhex, phex);
    }
    // Smoke-test bypass: the rs-daemon-delegated TP query can fail ENODEV
    // (228102) even with valid EIDs, while a direct device-OS urma_get_tp_list
    // succeeds. KVIO_LOCAL_TP_HANDLE injects that probe's TP handle directly.
    if (const char* env = std::getenv("KVIO_LOCAL_TP_HANDLE"); env && *env) {
      unsigned long long parsed = 0;
      try {
        parsed = std::stoull(env, nullptr, 0);
      } catch (const std::exception&) {
        require(false, "KVIO_LOCAL_TP_HANDLE is not an integer");
      }
      require(parsed, "KVIO_LOCAL_TP_HANDLE must be non-zero");
      std::fprintf(stderr, "Native URMA local_tp=ENV:%llu\n", parsed);
      return parsed;
    }
    // CANN 9.1 libra's sync RaCtxGetTpInfoList hardcodes the in-process peer
    // path, so under mode=NETWORK_OFFLINE it looks for the dev_cb locally and
    // fails with 228102 (ENODEV) even though the dev_cb lives in the device-OS
    // rs daemon. The async wrapper RaGetTpInfoListAsync routes the same query
    // over HDC to the daemon, which owns the urma_ctx the TP handles and the
    // following jetty import both live in. Poll RaGetAsyncReqResult until it
    // stops returning EAGAIN.
    void *tpReq = nullptr;
    URMA_CALL(RaGetTpInfoListAsync(ctx, &cfg, infos, &num, &tpReq));
    int tpRc = -1;
    bool tpDone = false;
    for (int spin = 0; spin < 30000; ++spin) {  // ~30s @1ms
      int waitRet = RaGetAsyncReqResult(tpReq, &tpRc);
      if (waitRet == 0) {
        tpDone = true;
        break;
      }
      usleep(1000);
    }
    require(tpDone, "RTP transport-point query over HDC timed out");
    std::fprintf(stderr, "Native URMA tp_query_async rc=%d\n", tpRc);
    require(tpRc == 0, "RTP transport-point query over HDC failed");
    require(num, "no RTP transport point between the configured EIDs");
    unsigned index = num - 1;
    if (const char* env = std::getenv("UMC_TP_INDEX"); env && *env) {
      long parsed = -1;
      try {
        parsed = std::stol(env, nullptr, 10);
      } catch (const std::exception&) {
        require(false, "UMC_TP_INDEX is not a decimal integer");
      }
      require(parsed >= 0 && unsigned(parsed) < num,
              "UMC_TP_INDEX out of range for the discovered TP list");
      index = unsigned(parsed);
    }
    std::fprintf(stderr, "Native URMA rtp_tp_list=%u selected=%u handle=%llu\n",
                 num, index, static_cast<unsigned long long>(infos[index].tpHandle));
    /* TP pairing triage: the extended RTP import takes both ends' handles,
     * and the two must denote the same transport point. The server side
     * caches its handle per peer EID (it only re-queries after a failed
     * import), so dumping every candidate here lets the operator match the
     * client's pick against the DESC answer's peer_tp_handle. KVIO_DEBUG_TP
     * prints the whole fabric-visible list; UMC_TP_INDEX then overrides the
     * newest-default selection. */
    if (const char* dbg = std::getenv("KVIO_DEBUG_TP"); dbg && *dbg)
      for (unsigned i = 0; i < num; ++i)
        std::fprintf(stderr, "Native URMA rtp_tp[%u/%u]=%llu\n", i, num,
                     static_cast<unsigned long long>(infos[i].tpHandle));
    return infos[index].tpHandle;
  }
  void import_peer(const EndpointValues& values) {
    QpImportInfoT peer{};
    peer.in.key.size = std::stoul(values.at("qp_key.size"));
    require(peer.in.key.size == 32, "wrong native QP key ABI");
    unhex(values.at("qp_key.value"), peer.in.key.value, 64);
    peer.in.ub.mode = JETTY_IMPORT_MODE_NORMAL;
    peer.in.ub.type = TARGET_TYPE_JETTY;
    peer.in.ub.tpType = kCtpTransportType;
    if (kind == TransportKind::kRtp) {
      // UB-G keeps the Ubc profile and flips the transport-point type to RTP.
      // A duplex RTP import requires the extended import path with an explicit
      // TP configuration: CANN 9.1 compatibility forwards plain imports with
      // an empty TP config and fails. Both ends use a fixed zero PSN so the
      // published and imported values cannot diverge.
      peer.in.ub.mode = JETTY_IMPORT_MODE_EXP;
      peer.in.ub.tpType = kRtpTransportType;
      peer.in.ub.expImportCfg.tpHandle = lookup_local_tp(values);
      local_tp_handle = peer.in.ub.expImportCfg.tpHandle;
      peer.in.ub.expImportCfg.peerTpHandle = peer_tp_handle(values);
      require(peer.in.ub.expImportCfg.peerTpHandle,
              "UB-G RTP import requires a non-zero peer_tp_handle in the endpoint file");
      peer.in.ub.expImportCfg.tag = 0;
      peer.in.ub.expImportCfg.txPsn = 0;
      peer.in.ub.expImportCfg.rxPsn = 0;
      std::fprintf(stderr, "Native URMA import=EXP local_tp=%llu peer_tp=%llu psn=0/0\n",
                   static_cast<unsigned long long>(peer.in.ub.expImportCfg.tpHandle),
                   static_cast<unsigned long long>(peer.in.ub.expImportCfg.peerTpHandle));
    }
    URMA_CALL(RaCtxQpImport(ctx, &peer, &remote_qp));
    peer_tpn = peer.out.ub.tpn;
    require(peer_tpn, "imported TP is not activated (tpn=0); check the TP query "
                      "local_eid and the extended import path");
    if (kind == TransportKind::kRtp) {
      std::fprintf(stderr, "Native URMA rtp_import_tpn=%u\n", peer_tpn);
      /* Side channel for the server's reciprocal IMPORT (host_server.c
       * "IMPORT <eid> <uasid> <id> <token> <client_tp>"): after this
       * endpoint's own extended RTP import succeeded, the server still
       * holds no activation for its half of the transport point. The
       * caller (wire bootstrap phase 2.5) reads this file and sends the
       * IMPORT over the control wire. Facts: the created jetty's EID,
       * uasid and jetty id from QpCreateInfo.ub, the fixed 4242 token,
       * and this side's selected TP handle. */
      if (const char* path = std::getenv("KVIO_WIRE_INFO_FILE"); path && *path) {
        char eid_text[40] = {};
        static const char digits[] = "0123456789abcdef";
        size_t at = 0;
        for (unsigned i = 0; i < 16; ++i) {
          if (i && !(i % 2)) eid_text[at++] = ':';
          eid_text[at++] = digits[jetty_eid.raw[i] >> 4];
          eid_text[at++] = digits[jetty_eid.raw[i] & 15];
        }
        std::ofstream out(path, std::ios::out | std::ios::trunc);
        require(out.is_open(), "KVIO_WIRE_INFO_FILE is not writable");
        out << eid_text << ' ' << jetty_uasid << ' ' << jetty_jetty_id
            << ' ' << 4242 << ' ' << local_tp_handle << '\n';
        require(out.good(), "KVIO_WIRE_INFO_FILE write failed");
        std::fprintf(stderr, "Native URMA wire_info file=%s\n", path);
      }
    }
    MrImportInfoT mem{};
    mem.in.key.size = std::stoul(values.at("mem_key.size"));
    require(mem.in.key.size == sizeof(urma_seg_t), "wrong native segment ABI");
    // The DESC/file value carries exactly key.size bytes (the exported
    // urma_seg_t), not the full MEM_KEY_SIZE buffer, so decode the declared
    // size; the buffer itself is MEM_KEY_SIZE wide.
    require(mem.in.key.size <= sizeof(mem.in.key.value), "native segment key overflows the import buffer");
    unhex(values.at("mem_key.value"), mem.in.key.value, mem.in.key.size);
    urma_seg_t exported{};
    std::memcpy(&exported, mem.in.key.value, sizeof(exported));
    require(exported.attr.bs.token_policy == URMA_TOKEN_NONE,
            "native Host exporter must use token NONE");
    mem.in.ub.flags.bs.access = MEM_SEG_ACCESS_READ | MEM_SEG_ACCESS_WRITE;
    URMA_CALL(RaCtxRmemImport(ctx, &mem, &remote_mem));
    base.remote = std::stoull(values.at("remote_addr"));
    base.remote_bytes = std::stoull(values.at("remote_size"));
    require(base.remote == exported.ubva.va &&
                base.remote_bytes <= exported.len && base.remote_bytes &&
                base.remote <= UINT64_MAX - base.remote_bytes,
            "invalid exported remote bounds");
    base.tpn = peer.out.ub.tpn;
    /* TP-slot triage: on this build the extended RTP import returns the TP's
     * tpid (index+1, 1..128 — see the UMC_TP_INDEX scans) in out.ub.tpn, but
     * the device-side TP table (device OS `urma_admin show dev udmac0d0e3 tp`,
     * NPU4) shows the 128 RM/RTP TPs on physical tpn slots 160..669
     * (tpn_start = 160 + 4*i, tp_cnt = 2 per TP). If the WQE's word[2] tpn
     * (wire.hpp) has no physical slot the hardware drops it silently and the
     * CQ stays empty (-55). KVIO_TPN_OVERRIDE forces the WQE tpn so the
     * mismatch can be proven or ruled out end-to-end. */
    if (const char* ovr = std::getenv("KVIO_TPN_OVERRIDE"); ovr && *ovr) {
      base.tpn = static_cast<uint32_t>(std::strtoul(ovr, nullptr, 0));
      std::fprintf(stderr, "Native URMA tpn override=%u (import returned %u)\n",
                   base.tpn, peer.out.ub.tpn);
    }
    base.segment = exported.token_id >> 8;
    unsigned char eid[16];
    unhex(values.at("eid"), eid, 16);
    auto encoded = reinterpret_cast<unsigned char*>(base.eid);
    for (unsigned i = 0; i < 16; ++i) encoded[i] = eid[15 - i];
  }
  void register_regions(const Region* regions, unsigned region_count) {
    for (unsigned i = 0; i < region_count; ++i)
      require(regions[i].address && regions[i].bytes &&
                  regions[i].address <= UINT64_MAX - regions[i].bytes,
              "invalid local region");
    auto register_memory = [this](const Region& allocation) -> void* {
      MrRegInfoT reg{};
      reg.in.mem.addr = allocation.address;
      reg.in.mem.size = allocation.bytes;
      reg.in.ub.flags.bs.tokenPolicy = MEM_SEG_TOKEN_PLAIN_TEXT;
      reg.in.ub.flags.bs.access =
          MEM_SEG_ACCESS_READ | MEM_SEG_ACCESS_WRITE | MEM_SEG_ACCESS_ATOMIC;
      reg.in.ub.flags.bs.cacheable = 1;
      reg.in.ub.flags.bs.nonPin = 1;
      reg.in.ub.flags.bs.tokenIdValid = 1;
      reg.in.ub.tokenValue = 4242;
      reg.in.ub.tokenIdHandle = token;
      void* handle = nullptr;
      URMA_CALL(RaCtxLmemRegister(ctx, &reg, &handle));
      return handle;
    };
    allocation_registry = std::make_unique<AllocationRegistry>(
        device,
        [](uint64_t address) {
          void* base = nullptr;
          size_t bytes = 0;
          URMA_CALL(aclrtMemGetAddressRange(reinterpret_cast<void*>(address),
                                            &base, &bytes));
          return Region{reinterpret_cast<uint64_t>(base), bytes};
        },
        register_memory,
        [this](void* handle) { URMA_CALL(RaCtxLmemUnregister(ctx, handle)); });
    for (unsigned i = 0; i < region_count; ++i)
      allocation_registry->acquire(regions[i]);
  }
  void upload_metadata(const std::vector<Queue>& states, const Region* regions,
                       unsigned region_count) {
    URMA_CALL(aclrtMalloc(&queue_memory, states.size() * sizeof(Queue),
                          ACL_MEM_MALLOC_HUGE_FIRST));
    URMA_CALL(aclrtMemcpy(queue_memory, states.size() * sizeof(Queue),
                          states.data(), states.size() * sizeof(Queue),
                          ACL_MEMCPY_HOST_TO_DEVICE));
    URMA_CALL(aclrtMalloc(&region_memory, region_count * sizeof(Region),
                          ACL_MEM_MALLOC_HUGE_FIRST));
    URMA_CALL(aclrtMemcpy(region_memory, region_count * sizeof(Region), regions,
                          region_count * sizeof(Region),
                          ACL_MEMCPY_HOST_TO_DEVICE));
    base.queues = (uintptr_t)queue_memory;
    base.regions = (uintptr_t)region_memory;
  }
  void load_kernel(const char* kernel) {
    std::ifstream binary(kernel, std::ios::binary);
    require(bool(binary), "cannot open native kernel binary");
    image.assign(std::istreambuf_iterator<char>(binary),
                 std::istreambuf_iterator<char>());
    rtDevBinary_t desc{};
    desc.magic = RT_DEV_BINARY_MAGIC_ELF_AIVEC;
    desc.data = image.data();
    desc.length = image.size();
    URMA_CALL(rtDevBinaryRegister(&desc, &bin));
    URMA_CALL(rtFunctionRegister(bin, &transfer_stub, "kvio_urma_transfer_v5",
                                 "kvio_urma_transfer_v5", 0));
    URMA_CALL(rtFunctionRegister(bin, &finish_stub, "kvio_urma_finish_v5",
                                 "kvio_urma_finish_v5", 0));
  }
  void open(unsigned requested_device, const char* name, const char* endpoint,
            const char* kernel, unsigned requested_lanes, unsigned window,
            const Region* regions, unsigned region_count) {
    device = requested_device;
    lanes = requested_lanes;
    require(window && window <= kMaxWindow, "invalid URMA in-flight window");
    base.window = window;
    while (base.completion_interval > window) base.completion_interval >>= 1;
    int32_t active = -1;
    int64_t cores = 0;
    URMA_CALL(aclrtGetDevice(&active));
    require(active == int(device),
            "native URMA must use caller's active device");
    int32_t physical = -1;
    URMA_CALL(aclrtGetPhyDevIdByLogicDevId(active, &physical));
    require(physical >= 0, "invalid native URMA physical device mapping");
    physical_device = unsigned(physical);
    URMA_CALL(aclrtGetDeviceInfo(device, ACL_DEV_ATTR_VECTOR_CORE_NUM, &cores));
    require(lanes && lanes <= kMaxAivs && lanes <= uint64_t(cores) &&
                !(lanes & (lanes - 1)),
            "invalid AIV count");
    require(regions && region_count && region_count <= 4096,
            "invalid registration count");
    base.lanes = lanes;
    base.region_count = region_count;
    std::ifstream file(endpoint);
    require(bool(file), "cannot open native endpoint file");
    const auto peer = read_endpoint(file);
    bool declared = false;
    kind = resolve_transport(peer, declared);
    std::fprintf(stderr, "Native URMA transport=%s endpoint_protocol=%s\n",
                 kind == TransportKind::kRtp ? "UB_RTP" : "UB_CTP",
                 declared ? "declared" : "legacy-default");
    initialize_context(name);
    const auto states = create_queues();
    import_peer(peer);
    register_regions(regions, region_count);
    upload_metadata(states, regions, region_count);
    load_kernel(kernel);
  }
  /* ---- Two-phase wire bootstrap (UB-G native smoke) --------------------
   * UB-C file deployments keep open() untouched. The wire path splits the
   * same sequence at the import boundary: the TP toward this client exists
   * only after the local jetty/QPs are created, so the OOB descriptor must
   * be requested BETWEEN local setup and import. resolve_transport runs in
   * phase one from the OOB transport answer (or UMC_JETTY_TP), so queue
   * creation still picks the priority slot matching the import transport —
   * the JFS priority/tp_type consistency contract. */
  void open_local(unsigned requested_device, const char* name,
                  TransportKind requested, unsigned requested_lanes,
                  unsigned window, const Region* regions, unsigned region_count) {
    device = requested_device;
    lanes = requested_lanes;
    require(window && window <= kMaxWindow, "invalid URMA in-flight window");
    base.window = window;
    while (base.completion_interval > window) base.completion_interval >>= 1;
    int32_t active = -1;
    URMA_CALL(aclrtGetDevice(&active));
    require(active == int(device), "native URMA must use caller's active device");
    int32_t physical = -1;
    URMA_CALL(aclrtGetPhyDevIdByLogicDevId(active, &physical));
    require(physical >= 0, "invalid native URMA physical device mapping");
    physical_device = unsigned(physical);
    int64_t cores = 0;
    URMA_CALL(aclrtGetDeviceInfo(device, ACL_DEV_ATTR_VECTOR_CORE_NUM, &cores));
    require(lanes && lanes <= kMaxAivs && lanes <= uint64_t(cores) &&
                !(lanes & (lanes - 1)),
            "invalid AIV count");
    require(regions && region_count && region_count <= 4096,
            "invalid registration count");
    base.lanes = lanes;
    base.region_count = region_count;
    kind = requested;
    std::fprintf(stderr, "Native URMA transport=%s wire_bootstrap=local\n",
                 kind == TransportKind::kRtp ? "UB_RTP" : "UB_CTP");
    initialize_context(name);
    local_states = create_queues();
    local_regions.assign(regions, regions + region_count);
    register_regions(regions, region_count);
  }
  void open_wire(const EndpointValues& peer, const char* kernel) {
    /* The phase-1 transport chose the JFS priority slots; the DESC answer
     * carries the server's transport fact. A disagreement (server restarted
     * between TRANSPORT and NDESC) would leave slots mismatched with the
     * import transport — empty CQs, the 0x3002 signature — so refuse it. */
    bool declared = false;
    const TransportKind answer = resolve_transport(peer, declared);
    require(answer == kind, "server transport answer disagrees with the wire bootstrap transport");
    import_peer(peer);
    upload_metadata(local_states, local_regions.data(),
                    unsigned(local_regions.size()));
    load_kernel(kernel);
    /* kvio_urma_bind already snapshotted c->base into the device Params
     * buffers when only phase 1 had run (queues/tpn/remote still zero).
     * Refresh them now that import and metadata upload filled base, or the
     * kernel dereferences NULL rings and faults with aivec-271. */
    for (unsigned read = 0; read < 2; ++read) {
      if (!args[read]) continue;
      Params p = base;
      p.read = read;
      URMA_CALL(aclrtMemcpy(args[read], sizeof(p), &p, sizeof(p),
                            ACL_MEMCPY_HOST_TO_DEVICE));
    }
  }
  /* Regions captured at open_local; open_wire re-uploads them after import
   * (the device-side region table must match the registered set). */
  std::vector<Region> local_regions;
  std::vector<Queue> local_states;
};
static void message(char* dst, size_t capacity, const char* text) {
  if (dst && capacity) std::snprintf(dst, capacity, "%s", text);
}
extern "C" int kvio_urma_create(unsigned device, const char* name,
                                const char* endpoint, const char* kernel,
                                unsigned lanes, unsigned window,
                                const Region* regions, unsigned count,
                                void** out, char* error, size_t capacity) {
  if (!out) return -1;
  auto c = new NativeContext;
  *out = c;  // Retain failed-open ownership if cleanup needs retry.
  try {
    c->open(device, name, endpoint, kernel, lanes, window, regions, count);
    return 0;
  } catch (const std::exception& e) {
    message(error, capacity, e.what());
    return -1;
  }
}
/* ---- Two-phase wire bootstrap (UB-G native smoke) --------------------
 * Phase 1 (kvio_urma_create_wire): device/RA context, local jetty + QPs,
 * local region registration. The TP toward this client materializes when
 * the QPs are created, so the server's TP lookup succeeds only after this
 * returns — that is the whole reason the split exists. requested_transport
 * is 0 (RTP) or 1 (CTP); -1 defers to UMC_JETTY_TP.
 * Phase 2 (kvio_urma_attach_wire): the caller parsed the server's DESC
 * answer (parse_desc_line) and passes the resulting endpoint values; the
 * import, metadata upload and kernel load run here. */
extern "C" int kvio_urma_create_wire(unsigned device, const char* name,
                                     int requested_transport,
                                     unsigned lanes, unsigned window,
                                     const Region* regions, unsigned count,
                                     void** out, char* error, size_t capacity) {
  if (!out) return -1;
  auto c = new NativeContext;
  *out = c;
  try {
    TransportKind requested = TransportKind::kCtp;
    if (requested_transport == 0) requested = TransportKind::kRtp;
    else if (requested_transport == 1) requested = TransportKind::kCtp;
    else {
      const char* env = std::getenv("UMC_JETTY_TP");
      std::string value = env && *env ? env : "";
      for (char& ch : value)
        ch = ch >= 'A' && ch <= 'Z' ? char(ch - 'A' + 'a') : ch;
      if (value == "rtp") requested = TransportKind::kRtp;
      else if (value == "ctp") requested = TransportKind::kCtp;
      else if (!value.empty())
        throw std::runtime_error(std::string("UMC_JETTY_TP must be ctp or rtp, got ") + env);
    }
    c->open_local(device, name, requested, lanes, window, regions, count);
    return 0;
  } catch (const std::exception& e) {
    message(error, capacity, e.what());
    return -1;
  }
}
extern "C" int kvio_urma_attach_wire(void* opaque, const char* desc_line,
                                     const char* kernel,
                                     char* error, size_t capacity) {
  if (!opaque || !desc_line || !kernel) return -1;
  try {
    auto* c = static_cast<NativeContext*>(opaque);
    const auto values = parse_desc_line(desc_line);
    c->open_wire(values, kernel);
    return 0;
  } catch (const std::exception& e) {
    message(error, capacity, e.what());
    return -1;
  }
}
/* The wire bootstrap announces this client's jetty EID to the server (NDESC).
 * The EID is captured from the created QpKey — the same fact the server's
 * TP lookup and this endpoint's own RTP query key on — so announcing it
 * needs no user-side configuration. Colon text matches urma_str_to_eid. */
extern "C" int kvio_urma_local_eid(void* opaque, char* text, size_t capacity) {
  if (!opaque || !text || capacity < 40) return -1;
  try {
    auto* c = static_cast<NativeContext*>(opaque);
    require(c->jetty_eid_captured, "local EID requires created queues");
    static const char digits[] = "0123456789abcdef";
    size_t at = 0;
    for (unsigned i = 0; i < 16; ++i) {
      if (i && !(i % 2)) text[at++] = ':';
      text[at++] = digits[c->jetty_eid.raw[i] >> 4];
      text[at++] = digits[c->jetty_eid.raw[i] & 15];
    }
    text[at] = '\0';
    return 0;
  } catch (const std::exception&) {
    return -1;
  }
}
extern "C" uint64_t kvio_urma_remote_bytes(void* opaque) {
  return static_cast<NativeContext*>(opaque)->base.remote_bytes;
}
extern "C" int kvio_urma_bind(void* opaque, const uint64_t* pointers,
                              unsigned capacity, char* error, size_t length) {
  try {
    auto c = static_cast<NativeContext*>(opaque);
    require(!c->args[0] && capacity && !(capacity & (capacity - 1)) &&
                capacity <= 131072,
            "invalid or already bound workspace");
    c->base.count = pointers[0];
    c->base.mr_ids = pointers[1];
    c->base.offsets = pointers[2];
    c->base.lengths = pointers[3];
    c->base.remotes = pointers[4];
    c->base.error = pointers[5];
    c->base.wait = pointers[6];
    c->base.latch = pointers[7];
    c->base.capacity = capacity;
    for (unsigned i = 0; i < 8; ++i)
      require(pointers[i], "null native descriptor pointer");
    if (const char* lt = std::getenv("KVIO_WQE_LOCAL_TOKEN"); lt && *lt)
      c->base.local_token = static_cast<uint32_t>(std::strtoul(lt, nullptr, 0));
    if (const char* rt = std::getenv("KVIO_WQE_REMOTE_TOKEN"); rt && *rt)
      c->base.remote_token = static_cast<uint32_t>(std::strtoul(rt, nullptr, 0));
    for (unsigned read = 0; read < 2; ++read) {
      auto p = c->base;
      p.read = read;
      URMA_CALL(
          aclrtMalloc(&c->args[read], sizeof(p), ACL_MEM_MALLOC_HUGE_FIRST));
      URMA_CALL(aclrtMemcpy(c->args[read], sizeof(p), &p, sizeof(p),
                            ACL_MEMCPY_HOST_TO_DEVICE));
    }
    return 0;
  } catch (const std::exception& e) {
    message(error, length, e.what());
    return -1;
  }
}
extern "C" int kvio_urma_submit(void* opaque, void* stream, unsigned read,
                                char* error, size_t length) {
  try {
    auto c = static_cast<NativeContext*>(opaque);
    require(!c->closing,
            "native context is closing; only close retry is permitted");
    require(read <= 1 && c->args[read] && stream,
            "unbound native context or stream");
    int32_t device = -1;
    URMA_CALL(aclrtGetDevice(&device));
    require(device == int32_t(c->device), "native context device changed");
    if (const char* dbg = std::getenv("KVIO_DEBUG_PARAMS"); dbg && *dbg) {
      Params p{};
      URMA_CALL(aclrtMemcpy(&p, sizeof(p), c->args[read], sizeof(p),
                            ACL_MEMCPY_DEVICE_TO_HOST));
      int64_t counts[2] = {-1, -1};
      if (p.count)
        URMA_CALL(aclrtMemcpy(counts, sizeof(counts),
                              reinterpret_cast<void*>(p.count), sizeof(counts),
                              ACL_MEMCPY_DEVICE_TO_HOST));
      std::vector<Queue> qs(p.lanes);
      if (p.queues && p.lanes)
        URMA_CALL(aclrtMemcpy(qs.data(), qs.size() * sizeof(Queue),
                              reinterpret_cast<void*>(p.queues),
                              qs.size() * sizeof(Queue), ACL_MEMCPY_DEVICE_TO_HOST));
      for (unsigned lane = 0; lane < p.lanes && lane < 8; ++lane)
        std::fprintf(stderr,
                     "KVIO_DEBUG_PARAMS read=%u lanes=%u window=%u capacity=%u "
                     "n=%lld rest=%lld regions=%u tpn=%u remote_bytes=%llu "
                     "interval=%u inflight=%u q[%u]=[sq=%llx cq=%llx "
                     "sq_db=%llx cq_db=%llx seq=%u r0=%u r1=%u r2=%u r3=%u "
                     "r4=%u r5=%u r6=%u]\n",
                     read, p.lanes, p.window, p.capacity, (long long)counts[0],
                     (long long)counts[1], p.region_count, unsigned(p.tpn),
                     (unsigned long long)p.remote_bytes, p.completion_interval,
                     p.max_inflight, lane,
                     (unsigned long long)qs[lane].sq,
                     (unsigned long long)qs[lane].cq,
                     (unsigned long long)qs[lane].sq_db,
                     (unsigned long long)qs[lane].cq_db,
                     qs[lane].sequence, qs[lane].reserved[0],
                     qs[lane].reserved[1], qs[lane].reserved[2],
                     qs[lane].reserved[3], qs[lane].reserved[4],
                     qs[lane].reserved[5], qs[lane].reserved[6]);
    }
    void* args[] = {c->args[read]};
    URMA_CALL(rtKernelLaunch(&c->transfer_stub, c->lanes, args, sizeof(args),
                             nullptr, stream));
    URMA_CALL(rtKernelLaunch(&c->finish_stub, 1, args, sizeof(args), nullptr,
                             stream));
    if (const char* dbg = std::getenv("KVIO_DEBUG_DUMP"); dbg && *dbg) {
      /* Failure-scene snapshot for CQ-timeout triage: after the stream
       * retires, read every lane's produced/consumed/retired counters and
       * dump the last posted WQE plus the CQE slots the kernel was polling.
       * A non-zero CQE with a mismatched owner bit points at the completion
       * decode; an all-zero CQE means the request never completed on the
       * wire. SQ indices use the kernel's kSqDepth mask. */
      std::fprintf(stderr, "KVIO_DUMP_STEP sync begin read=%u\n", read);
      URMA_CALL(aclrtSynchronizeStream(static_cast<aclrtStream>(stream)));
      std::fprintf(stderr, "KVIO_DUMP_STEP sync done read=%u\n", read);
      Params p{};
      URMA_CALL(aclrtMemcpy(&p, sizeof(p), c->args[read], sizeof(p),
                            ACL_MEMCPY_DEVICE_TO_HOST));
      std::vector<Queue> qs(p.lanes);
      URMA_CALL(aclrtMemcpy(qs.data(), qs.size() * sizeof(Queue),
                            reinterpret_cast<void*>(p.queues),
                            qs.size() * sizeof(Queue),
                            ACL_MEMCPY_DEVICE_TO_HOST));
      for (unsigned lane = 0; lane < p.lanes && lane < 8; ++lane) {
        const Queue& q = qs[lane];
        const uint32_t produced = q.sequence;
        const uint32_t consumed = q.reserved[kCqConsumer];
        const uint32_t retired = q.reserved[kSqRetired];
        std::fprintf(stderr,
                     "KVIO_DEBUG_DUMP read=%u lane=%u produced=%u consumed=%u "
                     "retired=%u err=%u pending=%u r4=%x r5=%x r6=%x\n",
                     read, lane, produced, consumed, retired,
                     q.reserved[kQueueError], q.reserved[kPendingCq],
                     q.reserved[4], q.reserved[5], q.reserved[6]);
        if (read == 1 && !lane && p.offsets && p.lengths) {
          /* v4 error snapshot (12-10): when the kernel stopped on a CQE error
           * it stored [0..15]=error CQE words, [16..31]=live SQ slot words,
           * [32]=entryIdx, [33]=produced, [34]=consumed, [35]=window first
           * WQE into p->offsets. Print it before the (now inert) archive. */
          if (q.reserved[4]) {
            std::vector<uint32_t> snap(48);
            URMA_CALL(aclrtMemcpy(snap.data(), snap.size() * 4,
                                  reinterpret_cast<void*>(p.offsets), snap.size() * 4,
                                  ACL_MEMCPY_DEVICE_TO_HOST));
            std::fprintf(stderr, "KVIO_ERR_SNAP cqe:");
            for (unsigned i = 0; i < 16; ++i)
              std::fprintf(stderr, " %08x", snap[i]);
            std::fprintf(stderr, "\nKVIO_ERR_SNAP sqe:");
            for (unsigned i = 0; i < 16; ++i)
              std::fprintf(stderr, " %08x", snap[16 + i]);
            std::fprintf(stderr,
                         "\nKVIO_ERR_SNAP entry=%u produced=%u consumed=%u win_first=%u\n",
                         snap[32], snap[33], snap[34], snap[35]);
          }
          std::fprintf(stderr, "KVIO_ARCHIVE addr offsets=%llx lengths=%llx\n",
                       (unsigned long long)p.offsets, (unsigned long long)p.lengths);
          /* Diagnostic archive dump (12-10): once the SQ wraps to its second
           * ring the transfer kernel mirrors posted SQEs into offsets[] and
           * drained CQEs into lengths[] (32 windows x 16 entries each). Print
           * each window's word0s so the second-ring rejection pattern is
           * visible without touching the jetty's special ring mapping. */
          std::vector<uint32_t> sq_arch(32 * 256), cq_arch(32 * 256);
          URMA_CALL(aclrtMemcpy(sq_arch.data(), sq_arch.size() * 4,
                                reinterpret_cast<void*>(p.offsets), sq_arch.size() * 4,
                                ACL_MEMCPY_DEVICE_TO_HOST));
          URMA_CALL(aclrtMemcpy(cq_arch.data(), cq_arch.size() * 4,
                                reinterpret_cast<void*>(p.lengths), cq_arch.size() * 4,
                                ACL_MEMCPY_DEVICE_TO_HOST));
          for (unsigned w = 0; w < 32; ++w) {
            bool any = false;
            for (unsigned i = 0; i < 256; ++i) any = any || sq_arch[w * 256 + i] || cq_arch[w * 256 + i];
            if (!any) continue;
            std::fprintf(stderr, "KVIO_ARCHIVE w=%02u sqe_w0:", w);
            for (unsigned i = 0; i < 16; ++i)
              std::fprintf(stderr, " %08x", sq_arch[w * 256 + i * 16]);
            std::fprintf(stderr, "\nKVIO_ARCHIVE w=%02u cqe_w0:", w);
            for (unsigned i = 0; i < 16; ++i)
              std::fprintf(stderr, " %08x", cq_arch[w * 256 + i * 16]);
            std::fprintf(stderr, "\n");
          }
        }
        if (!q.sq || !q.cq) continue;
        auto dump = [&](const char* tag, uint64_t ring, uint32_t index) {
          /* The SQ/CQ ring VAs belong to the jetty's DMA-mapped device
           * memory; a host-side D2H memcpy on them segfaults the process.
           * Stage through an own device buffer with a device-to-device
           * copy, then bring that back. */
          static void* staging = nullptr;
          std::fprintf(stderr, "KVIO_DUMP_STEP lane=%u %s malloc\n", lane, tag);
          if (!staging)
            URMA_CALL(aclrtMalloc(&staging, 128, ACL_MEM_MALLOC_HUGE_FIRST));
          std::fprintf(stderr, "KVIO_DUMP_STEP lane=%u %s d2d src=%llx\n",
                       lane, tag, (unsigned long long)(ring +
                       (uint64_t)(index % kRingDepth) * 64));
          URMA_CALL(aclrtMemcpy(staging, 128,
                                reinterpret_cast<void*>(
                                    ring + (uint64_t)(index % kRingDepth) * 64),
                                64, ACL_MEMCPY_DEVICE_TO_DEVICE));
          std::fprintf(stderr, "KVIO_DUMP_STEP lane=%u %s d2h\n", lane, tag);
          uint32_t w[16]{};
          URMA_CALL(aclrtMemcpy(w, sizeof(w), staging, 64,
                                ACL_MEMCPY_DEVICE_TO_HOST));
          std::fprintf(stderr, "KVIO_DUMP_STEP lane=%u %s print\n", lane, tag);
          std::fprintf(stderr, "KVIO_DEBUG_DUMP lane=%u %s[%u]=", lane, tag,
                       index);
          for (unsigned i = 0; i < 16; ++i)
            std::fprintf(stderr, "%s%08x", i ? " " : "", w[i]);
          std::fprintf(stderr, "\n");
        };
        /* Ring reads from host (D2H or D2D) segfault on the jetty's special
         * queue-mapping VA; counters only. WQE/CQE content needs a
         * device-side dumper. */
        (void)dump;
      }
    }
    return 0;
  } catch (const std::exception& e) {
    message(error, length, e.what());
    return -1;
  }
}
extern "C" int kvio_urma_enable_gather(void* opaque, char* error, size_t length) {
  try {
    auto c = static_cast<NativeContext*>(opaque);
    require(!c->closing, "native context is closing");
    if (!c->gather_enabled) {
      URMA_CALL(rtFunctionRegister(c->bin, &c->gather_stub, "kvio_urma_gather_v2", "kvio_urma_gather_v2", 0));
      URMA_CALL(rtFunctionRegister(c->bin, &c->finish_gather_stub, "kvio_urma_finish_gather_v2",
                                   "kvio_urma_finish_gather_v2", 0));
      c->gather_enabled = true;
    }
    return 0;
  } catch (const std::exception& e) {
    message(error, length, e.what());
    return -1;
  }
}

extern "C" int kvio_urma_gather(void* opaque, void* stream, const GatherCall* call, char* error, size_t length) {
  try {
    auto c = static_cast<NativeContext*>(opaque);
    require(!c->closing && c->gather_enabled && stream && call && c->args[1], "logical gather is not initialized");
    int32_t device = -1;
    URMA_CALL(aclrtGetDevice(&device));
    require(device == int32_t(c->device), "native context device changed");
    GatherCall args = *call;
    /* KVIO_GATHER_AS_WRITE=1: A/B diagnostic — run the logical gather on the
     * read=0 (write) Params snapshot instead of read=1. The gather then moves
     * bytes in the wrong direction, but a CQE still proves the gather plumbing
     * (SQ/CQ/doorbell/tpn) is sound and isolates whether READ (op 6) WQEs are
     * the ones being silently dropped (-55). Debug-only; never set in prod. */
    unsigned gather_channel = 1;
    if (const char* ab = getenv("KVIO_GATHER_AS_WRITE")) {
        if (*ab == '1') gather_channel = 0;
    }
    args.params = reinterpret_cast<uint64_t>(c->args[gather_channel]);
    require(args.slots && args.sources && args.logical_io && args.logical_error && args.ready_template && args.ready &&
                args.physical_table && args.counters,
            "logical gather requires live device buffers");
    require(args.control == 2080 || args.control == 16384, "invalid logical gather control layout");
    require(args.ready_words && args.ready_words % (args.control + 16) == 0 && args.ready_words % 16 == 0 &&
                args.table_words && args.ready_words <= UINT32_MAX && args.table_words <= UINT32_MAX &&
                args.logical_capacity == args.ready_words / (args.control + 16) * 2048,
            "invalid logical gather shape");
    require(!(args.ready % 32) && !(args.ready_template % 32),
            "logical gather ready buffers require 32-byte alignment");
    require(args.key_bytes && args.key_bytes <= INT64_MAX && args.value_bytes <= INT64_MAX &&
                args.key_mr < c->base.region_count && (!args.value_bytes || args.value_mr < c->base.region_count) &&
                args.key_base <= INT64_MAX && args.value_base <= INT64_MAX,
            "invalid logical gather registration geometry");
    URMA_CALL(rtKernelLaunch(&c->gather_stub, c->lanes, &args, sizeof(args), nullptr, stream));
    // One publisher avoids replicated status scans and any intra-kernel global
    // barrier. Its strided copy loop also handles larger ready/table buffers.
    URMA_CALL(rtKernelLaunch(&c->finish_gather_stub, 1, &args, sizeof(args), nullptr, stream));
    if (const char* dbg = std::getenv("KVIO_DEBUG_DUMP"); dbg && *dbg) {
      /* The logical gather shares the read/write channel queues, so its
       * progress must be visible too when triaging CQE-status failures
       * (-67072) that only appear on the gather path. Counters only: ring
       * memory lives in the jetty's special mapping and segfaults from host. */
      URMA_CALL(aclrtSynchronizeStream(static_cast<aclrtStream>(stream)));
      Params p{};
      URMA_CALL(aclrtMemcpy(&p, sizeof(p), c->args[gather_channel], sizeof(p),
                            ACL_MEMCPY_DEVICE_TO_HOST));
      std::vector<Queue> qs(p.lanes);
      URMA_CALL(aclrtMemcpy(qs.data(), qs.size() * sizeof(Queue),
                            reinterpret_cast<void*>(p.queues),
                            qs.size() * sizeof(Queue), ACL_MEMCPY_DEVICE_TO_HOST));
      for (unsigned lane = 0; lane < p.lanes && lane < 8; ++lane) {
        const Queue& q = qs[lane];
        std::fprintf(stderr,
                     "KVIO_DEBUG_GATHER ch=%u lane=%u produced=%u consumed=%u "
                     "retired=%u err=%u pending=%u\n",
                     gather_channel, lane, q.sequence, q.reserved[kCqConsumer],
                     q.reserved[kSqRetired], q.reserved[kQueueError],
                     q.reserved[kPendingCq]);
      }
    }
    return 0;
  } catch (const std::exception& e) {
    message(error, length, e.what());
    return -1;
  }
}
extern "C" int kvio_urma_close(void* opaque, char* error, size_t length) {
  if (!opaque) return 0;
  auto c = static_cast<NativeContext*>(opaque);
  try {
    c->close();
    delete c;
    return 0;
  } catch (const std::exception& e) {
    message(error, length, e.what());
    return -1;
  }
}

extern "C" unsigned kvio_urma_abi_version() { return 5; }
extern "C" int kvio_urma_stats(void* opaque, uint64_t* out, unsigned count) {
  if (!opaque || !out || count != 6) return -1;
  auto c = static_cast<NativeContext*>(opaque);
  out[0] = c->base.region_count;
  out[1] =
      c->allocation_registry ? c->allocation_registry->physical_count() : 0;
  out[2] =
      c->allocation_registry ? c->allocation_registry->registered_bytes() : 0;
  out[3] = c->lanes * 3ULL * 1024 * 1024;
  out[4] = c->lanes * sizeof(Queue) + c->base.region_count * sizeof(Region) +
           2 * sizeof(Params);
  out[5] = c->lanes;
  return 0;
}

extern "C" int kvio_urma_enable_fused(void* opaque, char* error, size_t length) {
  try {
    auto c = static_cast<NativeContext*>(opaque);
    require(!c->closing, "context is closing");
    if (!c->fused_enabled) {
      URMA_CALL(rtFunctionRegister(c->bin, &c->fused_stub, "dsa_kv_gather_urma_v2", "dsa_kv_gather_urma_v2", 0));
      URMA_CALL(rtFunctionRegister(c->bin, &c->fused_finish_stub, "dsa_kv_gather_urma_finish_v2", "dsa_kv_gather_urma_finish_v2", 0));
      URMA_CALL(rtFunctionRegister(c->bin, &c->fused_wait_stub, "dsa_kv_gather_urma_wait_v2", "dsa_kv_gather_urma_wait_v2", 0));
      c->fused_enabled = true;
    }
    return 0;
  } catch (const std::exception& e) { message(error, length, e.what()); return -1; }
}
extern "C" int kvio_urma_fused(void* opaque, void* stream, const FusedCall* call, char* error, size_t length) {
  try {
    auto c = static_cast<NativeContext*>(opaque);
    require(!c->closing && c->fused_enabled && stream && call && c->args[1], "fused Gather unavailable");
    int32_t device = -1;
    URMA_CALL(aclrtGetDevice(&device));
    require(device == int32_t(c->device), "fused Gather device mismatch");
    auto args = *call;
    args.params = reinterpret_cast<uint64_t>(c->args[1]);
    require(args.rows && args.rows <= UINT32_MAX / 8 && args.columns && args.columns <= 4096 &&
      args.hostPages && args.hostPages <= UINT32_MAX && args.pageSize && args.pageSize <= UINT32_MAX &&
      args.hostPages <= INT64_MAX / args.pageSize && (args.control == 2080 || args.control == 16384) &&
      args.kBytes && args.kBytes <= 4096 && args.vBytes <= 4096 &&
      args.keyMr < c->base.region_count && (!args.vBytes || args.valueMr < c->base.region_count), "invalid fused geometry");
    require(args.hostK <= c->base.remote_bytes && args.hostPages * args.pageSize <=
      (c->base.remote_bytes - args.hostK) / args.kBytes &&
      (!args.vBytes || (args.hostV <= c->base.remote_bytes && args.hostPages * args.pageSize <=
      (c->base.remote_bytes - args.hostV) / args.vBytes)), "remote plane exceeds segment");
    require(args.ready && !(args.ready % 32) && args.query && args.prefix && args.table && args.membership,
      "invalid fused buffers");
    c->fused_started = true;
    URMA_CALL(rtKernelLaunch(&c->fused_stub, c->lanes, &args, sizeof(args), nullptr, stream));
    URMA_CALL(rtKernelLaunch(&c->fused_wait_stub, c->lanes, &args, sizeof(args), nullptr, stream));
    URMA_CALL(rtKernelLaunch(&c->fused_finish_stub, 1, &args, sizeof(args), nullptr, stream));
    return 0;
  } catch (const std::exception& e) { message(error, length, e.what()); return -1; }
}

// Host boundary only, before the first fused launch and outside Graph capture.
extern "C" int kvio_urma_configure_fused(void* opaque, unsigned interval,
    unsigned inflight, char* error, size_t length) {
  try {
    auto c = static_cast<NativeContext*>(opaque);
    require(!c->closing && c->fused_enabled && !c->fused_started &&
      valid_fused_config(interval, inflight, c->base.window), "invalid or late async Gather configuration");
    auto config = c->base;
    config.read = 1; config.completion_interval = interval; config.max_inflight = inflight;
    URMA_CALL(aclrtMemcpy(c->args[1], sizeof(config), &config, sizeof(config), ACL_MEMCPY_HOST_TO_DEVICE));
    return 0;
  } catch (const std::exception& e) { message(error, length, e.what()); return -1; }
}
extern "C" int kvio_urma_queue_stats(void* opaque, uint64_t* out, unsigned count) {
  try {
    auto c = static_cast<NativeContext*>(opaque);
    require(count >= c->lanes * 8 && out && !c->closing, "invalid queue statistics buffer");
    std::vector<Queue> queues(c->lanes);
    URMA_CALL(aclrtMemcpy(queues.data(), queues.size()*sizeof(Queue), c->queue_memory,
      queues.size()*sizeof(Queue), ACL_MEMCPY_DEVICE_TO_HOST));
    for (unsigned i=0;i<c->lanes;++i) {
      out[i*8]=queues[i].sequence;
      for (unsigned j=0;j<7;++j) out[i*8+j+1]=queues[i].reserved[j];
    }
    return 0;
  } catch (...) { return -1; }
}
