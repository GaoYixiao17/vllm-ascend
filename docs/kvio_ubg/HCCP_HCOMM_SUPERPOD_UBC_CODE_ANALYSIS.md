# HCCP / hcomm SuperPod + UB-C 建联代码分析

> 调查日期:2026-12-13。对象:LingquLab/hcomm(GitHub master,HEAD `627f3d1`,已拉最新确认无新提交)。
> **定位说明(2026-12-13 补)**:本文的重心是 **SuperPod 拓扑编排 + framework/next 的 TpMgr/CCU 建链**。
> 如果你找的是 **"A5 上 RoCE 网口跑 UB 协议(不走 PCIe verbs 直驱)"**,那是另一条链 ——
> **UBOE(UB Over Ethernet)**,详见 [HCCP_HCOMM_UBOE_A5_ROCE_CODE_ANALYSIS.md](HCCP_HCOMM_UBOE_A5_ROCE_CODE_ANALYSIS.md)。
> 目的:回答"开源 HCCP/hcomm 里有没有支持 **SuperPod**(1825/Atlas 950 代)**+ RoCE 建联**、**基于 UB-C** 的代码",
> 把流程、代码位置、功能、分支逐层钉死。所有行号对着 checkout 实测,可直接跳转。

## 0. 结论先行

| 问题 | 答案 |
|---|---|
| 有 SuperPod 支持吗? | **有,一等公民**:rank table `super_pod_list` → 拓扑发现 → 校验 → 算法分层,全链路 |
| 有 "1825" 字样吗? | **没有字面量**。1825 是 **A5 PoD 的 RoCE 网卡**(CPU/NPU 经 UB-C 连它,OS 栈在其上)——仓内 NIC 支持列表写的是上代 `cx6, 1822`(ra_host.c:54/125);机型实名是 `A3`/`Ascend910_93`/`DEV_TYPE_910_93`/`DEV_TYPE_950`(Atlas 950 SuperPod,ut_topo_info.cc:768)。1825 的 UB/RoCE 链路详见 UBOE 文档 |
| 有 UB-C 建联吗? | **有**:`UB_CTP`(pod 内 UB-C)/ `UB_TP`(RTP,跨机 RoCE 型)两条协议路径,URMA jetty 全套 |
| 1825+RoCE 建联? | **有等价物**:跨 SuperPod 走 `RTP`(UB_TP,RoCE 网络),pod 内走 `CTP`(UB_CTP);传输实现是 URMA(urma API),不是传统 verbs RoCE |

三层结构(本文按此展开):

```
┌─ 编排层: SuperPod 拓扑(rank table / 拓扑发现 / 协议选择)          §1
├─ 建联层: TpMgr(查 TP) + HccpUbCreateJetty + HccpUbTpImportJetty   §2
└─ 传输层: HCCP rs_ub.c(aicpu daemon 的 URMA 全家桶)+ 数据面通道     §3
```

---

## 1. 编排层:SuperPod 拓扑

### 1.1 设备类型与拓扑枚举(1825 的实名)

| 枚举/字符串 | 含义 | 代码位置 |
|---|---|---|
| `NetType::A3_SERVER` / `TopoType::A3_SERVER` | A3(1825)服务器拓扑,CLOS/MESH_1D/MESH_2D/A3_SERVER/A2_AX_SERVER 五选一 | `src/legacy/framework/topo/new_topo_builder/common/topo_common_types.h:36-37` |
| `DEV_TYPE_910_93` | A3 芯片(型号串 Ascend910_9391/9381/9392/9382/9372/9362 → 910_93,含"预留暂不支持"注释) | `src/platform/inc/adapter/adapter_hal.h:49-54` |
| `DEV_TYPE_950` | Atlas 950(hcom 新入口 V950 全家走这个类型) | `src/framework/hcom/hcom_common.cc:58`(`{5, DevType::DEV_TYPE_950}`) |
| `"Atlas 950 SuperPod 2D"` | rank table JSON 的 hardwareType 示例 | `test/legacy/ut/framework/topo/new_topo_builder/topo_info/ut_topo_info.cc:768` |
| `Ascend910_93x`(老枚举) | 910_939/938/937 → `DEV_TYPE_910A3` | `src/legacy/unified_platform/external_system/orion_adapter_rts.cc:44-46` |

功能:类型映射把不同型号串统一到 A3/950 枚举,后续所有分支(拓扑、算法、jetty 模式)都查这两个枚举。

### 1.2 rank table 的 SuperPod 声明

**解析链**(concise 格式 rank table JSON):

```
super_pod_list[]                        topoinfo_ranktableConcise.cc:752-764
├─ super_pod_id(string,查重)            :774-787  CheckUniqueAndInsertPool(UNIQUE_INFO_TYPE_SUPER_POD_ID)
├─ server_list[]                        :797-809  GetSuperPodServerList
│  ├─ server_id(必须在 server_list 顶层也出现,:852-856 校验)
│  └─ → 逐 device 关联 rank             :840-851  rankInfo.superPodId/superPodIdx 赋值
└─ clusterInfo.superPodNum = list.size  :764
```

**校验**(环境非超节点时整段跳过,:745 注释"环境配置非超节点时,不解析超节点信息"):

- superPodId 空 / sdid == INVALID_UINT → 参数错(topoinfo_ranktableConcise.cc:866-869);
- **同 pod 内 superDeviceId(sdid)重复** → 报错(:893-899);
- **各 pod 的 server 数不一致** → 警告(exchange_agent 版 :986-993);
- `super_pod_list` 的 server 总数必须等于顶层 `server_list`(:907-909)。

**位置**:`src/framework/common/src/topo/topoinfo_ranktableConcise.cc:745-910`。

### 1.3 拓扑发现(免 rank table 的自动路径)

`TopoInfoDetect::GenerateLocalRankInfo`(`src/framework/common/src/topo/topoinfo_detect.cc:1000-1060`):

```
GenerateLocalRankInfo
├─ nicDeploy = NIC_DEPLOYMENT_DEVICE                      :1005(设备侧网卡,1825 形态)
├─ devType == DEV_TYPE_910_93?
│  └─ GetSuperPodInfo(deviceLogicId, superPodId, sdid)    :1018-1020
│     ├─ 优先:HCCL_LOGIC_SUPERPOD_ID 环境变量(逻辑 pod)    :1065  GetExternalInputLogicSuperPodId()
│     │   (支持 _HCCLSPLIT_ 把一个大 pod 切成多个逻辑 pod,   exchange_agent.cc:188-233)
│     └─ 否则:hrtGetDeviceInfo(HCCL_INFO_TYPE_SUPER_POD_ID) :1068-1070(真实 pod id)
│         + hrtGetDeviceInfo(HCCL_INFO_TYPE_SDID)           :1075-1076(超节点内 device 唯一标识)
├─ rankSize>1 → hrtRaGetDeviceIP(取 device 网卡 IP)        :1023-1026
│  └─ FilterDevIPs 过滤
├─ NPU_PORT_SWITCH 开 → PreemptDeviceNicPort + PreemptDeviceVnicPort :1028-1037
│   (A3 超节点内用 vnic 建链,不需要 device ip ——        topoinfo_ranktableConcise.cc:449 注释)
└─ useSuperPodMode && aicpuUnfold && InterSuperPodRetry → GetDeviceBackupNicInfo :1040-1044
```

**分支要点**:
- **910_93 才自动发现 SuperPod**(:1018 的 if);其他类型只有 rank table 声明式;
- `HCCL_LOGIC_SUPERPOD_ID` 支持把物理 pod 切逻辑 pod(`_HCCLSPLIT_`,exchange_agent.cc:225-233)、合并(serverId 加后缀拼 superPodId,exchange_agent.cc:553-554);
- 单 pod(`superPodNum==1`)且 `InterHccsDisable=false` 且 useSuperPodMode → pod 内直走 HCCS 互通(exchange_agent.cc:701/726),不走网络。

### 1.4 rank 信息交换与 SuperPod 重分配

`TopoInfoExchangeAgent`(`src/framework/common/src/topo/topoinfo_exchange_agent.cc`):

```
188-233  按 superPodId 分组 rank
         ├─ rankId 不连续且 superPodId 相同 → 合并范围
         ├─ "_HCCLSPLIT_" 切分 → 生成新逻辑 podId
         └─ clusterInfo.superPodNum = superPodIdSet.size()
285-308  SetSuperPodIdx:superPodId → 紧凑下标(算法层用)
915-996  VerifyClusterSuperPodInfo:
         ├─ 混合设备类型 → 跳过校验(:915)
         ├─ 非 SuperPod 模式 → 跳过(:923)
         ├─ superPodId 空 / sdid 无效 → para error(:930-935)
         ├─ 同 pod server 数不一致 → warning(:986-993)
         └─ 同 pod sdid 重复 → para error(:958-963 + ut 309-365 两组用例)
```

### 1.5 协议选择:哪条链用 UB-C(CTP)、哪条用 RTP(UB_TP)

**枚举转换**(`src/framework/next/comms/common/orion_adpt_utils.cc:64-87`):

```
CommProtocol → Hccl::LinkProtocol
  COMM_PROTOCOL_UBC_CTP → UB_CTP      ← pod 内 UB-C
  COMM_PROTOCOL_UBC_TP  → UB_TP       ← RTP(跨机 RoCE 型)
  COMM_PROTOCOL_ROCE    → ROCE        ← 传统 verbs RoCE
  COMM_PROTOCOL_UB_MEM  → UB_MEM      ← 单边 UB 内存
```

Endpoint 工厂按协议+位置分发(`src/framework/next/comms/endpoints/endpoint.cc:21-52`):
`COMM_PROTOCOL_UBC_TP/UBC_CTP/UB_MEM + ENDPOINT_LOC_TYPE_DEVICE → 传输端` 各建对应 endpoint。
通道分发(数据面):`aicpu_ts_urma_channel.cc:113-121` `UB_TP → DevUbTpConnection`,`UB_CTP → DevUbCtpConnection`;CCU 侧 `ccu_urma_channel.cc:95-97` 同款映射(`UBC_CTP/UBC_TP → CcuConnectionType`)。

**与"1825+RoCE"的对应关系**:跨 SuperPod 的物理网络是 RoCE(rnic),但**协议层不是 verbs RoCE,而是 URMA 的 RTP(UB_TP)跑在 RoCE 网上**;ping_mesh 的 rping 探测两模式都支持(`HCCN_RPING_MODE_ROCE / MODE_UB`,ping_mesh.h:182;`LinkType::LINK_ROCE=3 / LINK_UB=7` 只认这两种,ping_mesh.cc:787-788"当前只支持RoCE和UB")。

---

## 2. 建联层:TP 查询 + jetty 创建 + import(全异步状态机)

### 2.1 总流程图(mermaid)

```mermaid
flowchart TD
    A["CommInit(超节点模式)"] --> B["编排层确定 loc/rmt 地址 + tpProtocol<br/>CTP(pod内) / RTP(跨pod)"]
    B --> C["CcuConnection::UpdateInitStatus<br/>ccu_conn.cc:123 状态机"]
    C --> D["CreateJetty()<br/>ccu_conn.cc:164"]
    D --> E["HccpUbCreateJetty<br/>adapter_hccp.cc:143<br/>RaCtxQpCreate(QpCreateAttr.ub.*)"]
    E -->|"EAGAIN"| D
    E --> F["GetTpInfo()<br/>ccu_conn.cc:201 → TpMgr::GetTpInfo<br/>tp_mgr.cc:69"]
    F -->|"缓存命中"| H
    F -->|"首次"| G["StartGetTpInfoListRequest<br/>RaGetTpInfoListAsync(cfg.local/peer EID)<br/>tp_mgr.cc:160-184"]
    G -->|"EAGAIN 轮询"| G
    G --> H["Serialize/ccu DTO 交换<br/>ccu_conn.cc:225-259<br/>(ccuBuf地址/token + qpKey + localTpHandle + localPsn)"]
    H --> I["对端 Deserialize<br/>ccu_conn.cc:261-299(取 remoteTpHandle/remotePsn)"]
    I --> J["ImportJetty() 异步 ×jettyNum<br/>ccu_conn.cc:301 → HccpUbTpImportJettyAsync<br/>adapter_hccp.cc:376-425"]
    J -->|"CheckRequestResults EAGAIN"| J
    J --> K["RaCtxQpImport(EXP 模式)<br/>adapter_hccp.cc:337<br/>info.in.ub.expImportCfg{tpHandle, peerTpHandle, tag, PSN}"]
    K --> L["ConfigChannel → CONNECTED<br/>ccu_conn.cc:413-416"]
```

### 2.2 TpMgr:TP 查询与引用计数(跨机建联的核心)

`src/framework/next/comms/common/tp_mgr.cc`(单例 per devicePhyId,:22):

```
TpMgr::GetTpInfo(param{locAddr, rmtAddr, tpProtocol}, tpInfo)      :69-107
├─ CheckTpProtocol:只认 CTP/RTP(:59-67)
├─ FindAndGetTpInfo:缓存命中 → useCnt+1 直接返回                :141-158
├─ 未命中 → StartGetTpInfoListRequest:
│   GetTpInfoAsync                                                 :160-184
│   ├─ cfg.flag.bs.rtp/ctp 按 tpProtocol 置位                     :169-170
│   ├─ cfg.transMode = CONN_RM("当前只使用RM Jetty")              :171
│   ├─ IpAddressToHccpEid(loc/rmt → local/peer EID)               :172-177
│   └─ RaGetTpInfoListAsync(ctx, &cfg, info, &num, &raReqHandle)  :185  ← 异步!
│       (num=1,向管控面要 1 个 tp handle)
└─ 返回 HCCL_E_AGAIN,调用方下轮再查                                :92
```

**调用方轮询封装**(`ccu_comp.cc:452-473 RequestNewLoopTpInfo`):`do { tpMgr.GetTpInfo } while (EAGAIN)`,带 `LOOP_CHANNEL_WAIT_TIMEOUT_MS` 超时(:462-466,超时 → HCCL_E_TIMEOUT)。

**释放与 TP 生命周期**(`tp_mgr.cc:109-139 ReleaseTpInfo`):
- `useCnt > 1` → 只减计数(:131-134);
- 计数归零 → 从 map erase;**注释明说:"当前 ub 在 unimport jetty 时通过引用计数管理释放 tp handle"**(:137)——即 TpMgr 自己不 free TP,靠 unimport jetty 时的引用计数联动释放(与我们 ASU4 TP 泄漏案同款机制,见 DEFECT 文档)。

### 2.3 HccpUbCreateJetty:jetty(本地 QP)创建

`src/framework/next/comms/adpt/hcomm_adapter_hccp.cc:143-224`:

```
入参(HrtRaUbCreateJettyParam): sjfc/rcq handle、tokenValue、tokenIdHandle、
                               jettyMode、taJettyId、sqBufVa/sqBufSize、sqDepth
组装 QpCreateAttr:
  scq/rcq/srq handle  = jfc(共用)          :146-148
  rqDepth             = 256(RQ_DEPTH 常量)  :141/149
  sqDepth             = in.sqDepth
  transportMode       = RC|RM(映射表 :130-131)  ← 950 RM、其它 RC
  ub.mode             = HRT_JETTY_MODE_MAP(:132-138):
       STANDARD→URMA_NORMAL / HOST_OFFLOAD|HOST_OPBASE|DEV_USED→USER_CTL_NORMAL
       CACHE_LOCK_DWQE→CACHE_LOCK_DWQE / CCU_CCUM_CACHE→CCU
  ub.errTimeout=16(=8s 档,:157-162 注释 0-31 四档)
  ub.priority=2("CTP默认优先级2, TP/UBG 等模式后续 QoS 统一适配" :164-165)
  ub.rnrRetry=7、shareJfr=1、errorSuspend=1(:166-171,
       注释:continue 模式+wqe fence+远端权限错 → 硬件挂死,所以 errorSuspend 必开)
  ub.extMode.sqebbNum = sqDepth             :173
  分支:HOST_OFFLOAD → piType=1              :174-175
       CCU_CCUM_CACHE/DEV_USED → sqCstm=1 + sq.buffSize/buffVa(自定义 SQ) :176-185
→ RaCtxQpCreate(ctx, &attr, &info, &qpHandle)   :198
出参:id/uasid/jettyVa/dbVa + dbTokenId(右移8位适配 URMA WQE 的 tokenid,:209-216)
     + qpKey(info.key 拷出,:218-223;栈上 tokenValue 用后清零 :224)
```

### 2.4 HccpUbTpImportJetty:对端 jetty import(EXP 模式)

`src/framework/next/comms/adpt/hcomm_adapter_hccp.cc:296-374`(同步版)与 `:376-425`(异步版,差别只多 `raReqHandle`):

```
前置拒绝:
  JETTY_IMPORT_MODE_NORMAL → HCCL_E_NOT_SUPPORT(:304-308,"currently not support")
  protocol 只认 RTP/CTP(:310-314)
组装 QpImportInfoT:
  in.key         = 对端 qpKey(建链凭证)         :317-322
  in.ub.mode     = JETTY_IMPORT_MODE_EXP          :324
  in.ub.policy   = JETTY_GRP_POLICY_RR
  in.ub.type     = TARGET_TYPE_JETTY
  in.ub.flag     = TOKEN_POLICY_PLAIN_TEXT        :330
  in.ub.tpType   = RTP?0:CTP→1                    :333-334/:411-412
  in.ub.expImportCfg = {tpHandle(本端), peerTpHandle(对端), tag, txPsn, rxPsn} :332/:353-363
→ RaCtxQpImport(ctx, &info, &remQpHandle)         :337(同步)
  RaCtxQpImportAsync(...raReqHandle)              :415(异步)
出参:targetJettyHandle + tpn(info.out.ub.tpn)     :346-348
```

**DTO 交换内容**(`ccu_conn.cc:225-259 Serialize`):ccuBuf 地址/tokenId/tokenValue、jettyNum、每个 jetty 的 tokenValue+qpKey+keySize;`tpProtocol != INVALID` 时再加 **localTpHandle + localPsn**(:248-254;localPsn 是随机数,`GenerateLocalPsn → std::rand()`,:196-199)。对端 `Deserialize`(:261-299)取回 remoteTpHandle/remotePsn 填 import cfg。

### 2.5 状态机与超时/重试语义

`CcuConnection`(`src/framework/next/comms/ccu/ccu_transport/ccu_conn.cc`):

```
Update() :110-121
├─ INIT        → UpdateInitStatus
│    :123-162  INIT/JETTY_CREATING → CreateJetty(EAGAIN→停在 JETTY_CREATING,:129-132)
│              成功 → GetTpInfo(EAGAIN→TP_INFO_GETTING,:135-139;有缓存直接 EXCHANGEABLE,:141-144)
├─ JETTY_IMPORTING → UpdateExchangeStatus
│    :393-417  CheckRequestResults 逐个查 reqHandle(:358-391,
│              NOT_COMPLETED→continue;COMPLETED→收集;全清→SUCCESS)
│              → 取 tpn/tjettyHandle → ConfigChannel → CONNECTED(:402-416)
```

每步都是**异步推进、EAGAIN 留状态、下轮继续**——没有阻塞死等(除了 ccu_comp 的 loop 自建 TP 有超时轮询封装)。

---

## 3. 传输层:HCCP rs_ub(aicpu daemon 的 URMA 全家桶)+ 数据面

### 3.1 rs_ub.c:URMA API 的 C 封装层

`src/platform/hccp/rdma_service/ctx/rs_ub.c`(约 2400 行)+ `rs_ub_tp.c` + `ctx/product/`:

| 功能 | 函数 | 位置 |
|---|---|---|
| 设备/EID 枚举 | `RsUbFillInfoByEidList`(RsUrmaGetDeviceList/GetEidList/CreateContext/QueryDevice) | rs_ub.c:35-270 |
| 按 EID 找设备 | `RsUrmaGetDeviceByEid(eid, URMA_TRANSPORT_UB)` | rs_ub.c:354 |
| IP→EID | `RsUrmaGetEidByIp` | rs_ub.c:395-412 |
| **TP 查询** | `RsUbGetTpInfoList → RsUrmaGetTpList(flag/transMode/local/peerEid)` | rs_ub_tp.c:21-50 |
| TP 属性 | `RsUbGetTpAttr/SetTpAttr`(SMAC/DMAC 解析) | rs_ub_tp.c:64-100 |
| JFC/JFCE | `RsUrmaCreateJfc/Jfce/DeleteJfc(e)` | rs_ub.c:1332-1411/805-909 |
| token | `RsUrmaAllocTokenId/FreeTokenId` | rs_ub.c:949-1002 |
| **jetty 创建** | `RsUrmaCreateJetty/CreateJfr`(shareJfr 等) | rs_ub.c:1647-1678 |
| **jetty import** | `RsUrmaImportJetty / ImportJettyEx`(expCfg.tp_handle/peer_tp_handle/PSN) | rs_ub.c:1905-1918/1888-1899 |
| jetty 批量销毁 | `RsUbDeleteJettyBatch`(jetty+jfr 数组) | rs_ub.c:663-727 |
| 内存段 | `RsUrmaRegisterSeg/UnregisterSeg/ImportSeg` | rs_ub.c:1140-1285 |
| 数据面批量 WR | `RsUbCtxBatchSendWr → RsUrmaUserCtl`(urma_jfs_wr_t) | rs_ub.c:2219-2260 |
| CQ 消费进度 | `RsUrmaUserCtl update ci` | rs_ub.c:2319-2340 |

**按产品分支**:`ctx/product/ascend910_95/rs_ub_jetty.c|rs_ub_jfc.c`、`ascend910_96/...`、`stub/...`——jetty/jfc 的底层实现按芯片代分目录(95/96 两代 + 无硬件 stub),rs_ub.c 是公共编排。文件头版权 2026,说明这层是新合入的。

### 3.2 数据面通道(建联产物怎么被用)

- **AICPU TS 通道**:`aicpu_ts_urma_channel.cc:113-121` 按 LinkProtocol 建 `DevUbTpConnection/DevUbCtpConnection`;AICPU 侧轻量实现 `UbTransportLiteImpl`(aicpu_channel_process.cc:18-34,ubTransportMap_ 管理);
- **CCU 通道**(950 专用):`ccu_urma_channel.cc:95-97` UB_CTP/UBC_TP → `CcuConnectionType::UBC_CTP/UBC_TP`;`ccu_conn.cc:419+ ConfigChannel` 用 import 出的 tpn/jetty 配通道;
- **CCU loop 自建**(同卡 die 间环回):`ccu_comp.cc:410-449` —— **createJetty + 自查 TP(GetLoopTpInfo,loc==rmt)+ 立即 import 自己的 jetty**(`LOOP_JETTY_PROTOCOL`,:459),即"自己 import 自己"构成本地环;
- **AIV 单边内存通道**:`aiv_ub_mem_transport.cc / aiv_ub_mem_channel.cc`(LinkProtocol::UB_MEM),endpoint 工厂 `ub_mem_endpoint.cc`;
- **任务类型**:`TASK_UB / TASK_UB_INLINE_WRITE / TASK_UB_REDUCE_INLINE`(hcclCommTaskException.cc:388-390/464-470,UB CQE 错误码转 TS 错误码,RT_UB_LOCAL/REMOTE_OPERATIONERR :23-24)。

### 3.3 异构/白名单(heterog,旁支)

`transport_heterog_roce.cc:920`("HCCP 完成 QP 建链后需要两端握手确认 QP 状态 OK 后才能发起通信")、`transport_heterog.cc:307`("hdc 模式下 hccp 默认开启白名单校验,因此要配置 tag 进入白名单")——RoCE 直连异构设备的分支,与 URMA 主线并行。

---

## 4. 跟 KVIO UB-G 的同构对照(一表)

| 环节 | hcomm/HCCP | 我们 runtime.cpp / host_server |
|---|---|---|
| TP 查询 | `TpMgr::GetTpInfo → RaGetTpInfoListAsync`(EAGAIN 轮询+缓存+引用计数,tp_mgr.cc:69-184) | `lookup_local_tp → RaGetTpInfoListAsync` 轮询(runtime.cpp:313/355);server `lookup_tp → urma_get_tp_list`(host_server.c:1711/1766) |
| jetty 创建 | `HccpUbCreateJetty → RaCtxQpCreate`(QpCreateAttr.ub.* 全参,adapter_hccp.cc:143) | `create_queues → RaCtxQpCreate`(runtime.cpp:252-298) |
| import | `HccpUbTpImportJetty → RaCtxQpImport`(EXP,expImportCfg{tpHandle,peerTpHandle,tag,PSN},adapter_hccp.cc:296) | `import_peer → RaCtxQpImport`(EXP,双向 tp_handle,PSN 0/0,runtime.cpp:397-428);server reciprocal `urma_import_jetty_ex`(host_server.c:2671) |
| 凭证交换 | DTO BinaryStream(ccu_conn.cc:225-299:qpKey+localTpHandle+localPsn) | wire bootstrap HELLO→NDESC→DESC(段 key/qp key/tp handle) |
| TP 释放 | 引用计数 + "unimport jetty 时释放"(tp_mgr.cc:137 注释) | TEARDOWN→TD_ACK 协作(host_server.c:2422-2445);TP 泄漏案同款风险 |
| 错误族 | UB CQE→TS 错误码转换(hcclCommTaskExceptionLite.cc:315-322) | -53/-54/-55/-56 设备码粘滞(transport.hpp:18) |
| 协议二选一 | `info.in.ub.tpType = RTP?0:1`(adapter_hccp.cc:334) | `TransportKind kCtp/kRtp`(runtime.cpp:77;JFS 优先级槽按 kind 定) |

**可直接借鉴的三个点**:
1. **TpMgr 的引用计数 + 缓存**是多人共享 TP 的正确姿势(我们的 -55/ENOMEM 配额案正是缺这层);
2. **全异步状态机**(EAGAIN 留状态、下轮推进、loop 场景才带超时)比我们 e2e 的同步轮询更工程化;
3. `errorSuspend=1` 的硬件挂死规避注释(adapter_hccp.cc:169-171:continue 模式 + wqe fence + 远端权限错 → 硬件挂死)——**跟我们 -55 READ WQE 疑似被静默丢的场景要对照排查**(我们 wire.hpp tokenEn 目前是 0)。

## 5. 代码位置速查

| 事实 | 位置 |
|---|---|
| A3_SERVER 拓扑枚举 | `topo_common_types.h:36-37` |
| 910_93/950 型号映射 | `adapter_hal.h:49-54` / `hcom_common.cc:58` |
| super_pod_list 解析+校验 | `topoinfo_ranktableConcise.cc:745-910` |
| SuperPod 自动发现(逻辑/真实 pod、sdid) | `topoinfo_detect.cc:1018-1080` |
| SuperPod 交换/切分/校验 | `topoinfo_exchange_agent.cc:188-308/915-996` |
| 协议枚举转换(UBC_CTP/UBC_TP) | `orion_adpt_utils.cc:64-87` |
| TpMgr(查 TP+引用计数) | `tp_mgr.cc:22-184` |
| jetty 创建(全参+分支) | `hcomm_adapter_hccp.cc:130-224` |
| jetty import(EXP+tpType) | `hcomm_adapter_hccp.cc:296-425` |
| 建联状态机 | `ccu_conn.cc:110-417` |
| DTO 交换(qpKey/tp/psn) | `ccu_conn.cc:225-299` |
| CCU loop 自建(create+自import) | `ccu_comp.cc:410-484` |
| rs_ub URMA 全家桶 | `rs_ub.c`(全文)/ `rs_ub_tp.c:21-100` |
| 产品分支(910_95/96) | `rdma_service/ctx/product/{ascend910_95,ascend910_96}/` |
| UB 数据面任务/错误码 | `hcclCommTaskExceptionLite.cc:23-24/315-322` |
| rping ROCE/UB 双模式 | `ping_mesh.h:182` / `ping_mesh.cc:787-808` / `hccn_rping.cc:31-32/55-78` |
