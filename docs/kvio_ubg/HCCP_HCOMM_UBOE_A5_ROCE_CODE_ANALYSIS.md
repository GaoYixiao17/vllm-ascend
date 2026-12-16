# HCCP / hcomm UBOE:A5 上 UB 协议走 RoCE 网口的建联代码分析

> 调查日期:2026-12-13。对象:LingquLab/hcomm(master `627f3d1`)。
> 主题:**A5(950 代)机型上,跨机网络走 RoCE 时,用 UB(URMA)协议栈访问网卡 —— UBOE(UB Over Ethernet)—— 而不是 legacy 的 PCIe verbs 直驱**。
> 这是 [HCCP_HCOMM_SUPERPOD_UBC_CODE_ANALYSIS.md](HCCP_HCOMM_SUPERPOD_UBC_CODE_ANALYSIS.md) 的**正确定位版**:那篇的重心在 SuperPod 编排与 CCU 闭环,本文聚焦你要的 RoCE-over-UB 链路。所有 `文件:行` 实测可跳转。

## 0. 结论先行

| 问题 | 答案 |
|---|---|
| 有"基于 UB 而非 PCIe verbs 直驱访问 RoCE"的代码吗? | **有,实名 `UBOE`(UB Over Ethernet)**:枚举、连接工厂、TP 查询、TP 属性、jetty import 全链独立分支 |
| 机型 | A5 = `DEV_TYPE_950`/`Ascend910_95`/V950 入口(仓内 A3=910_93,A5=910_95/950;`rtsq_a5.cc`、注释"A5 ub error 类型"实证) |
| 1825 是什么 | **网卡**(A5 PoD 的 RoCE NIC),不是机型。仓内 NIC 支持列表写的是 `cx6, 1822`(ra_host.c:54/125)——1822 上代,1825 为 A5 代,**开源树无 "1825" 字面量** |
| UBOE 在网络分层的位置 | **scale-out(集群级)层,与 UBG 同层,与 legacy ROCE(verbs)并列**:`0 mesh, 1 scaleup, 2 UBOE/UBG, 3 ROCE`(product_pod.c:36) |
| 和 PCIe verbs RoCE 的关系 | 二选一:`LinkProtocol::ROCE → CreateRdmaConn`(verbs 直驱,老路);`LinkProtocol::UBOE → CreateUbConn`(URMA/UB,新路)。**同一张 RoCE 网,两种访问语义** |
| RoCE 属性怎么进 UB | UBOE 建联时**直接往 TP(transport point)里写 IPv4 sip/dip、查 SMAC/DMAC**;urma 拥塞控制枚举全是 RoCE 算法(DCQCN/LDCP/CAQM/HC3) |
| EID 从哪来 | **IPv4 地址查 EID**(`UboeIpv4ToEid`,带缓存)—— UBOE 的地址体系从 IPv4 出发 |

### 0.5 硬件架构定位:A5 PoD 中的 1825(用户提供线索 × 仓内证据,2026-12-13 对质)

用户提供的硬件模型:**CPU 和 NPU 都通过 UB-C 总线(而非 PCIe)连接到 1825 网卡;1825 上支持 RoCE 与 UBOE 两种协议,对外接标准 RoCE;整个 OS 栈跑在 1825 上(含 HCCP/urma 服务),暴露给 CPU/NPU 使用;用于 hcomm 集合并行。**

逐条对质(仓内证据):

| 线索 | 仓内证据 | 判定 |
|---|---|---|
| CPU/NPU 经 **UB-C** 连 1825(非 PCIe) | ① 950 代际"**超平面使用 Unified Bus 总线组网**"(topo_addr_info/README.md:5);② urma 传输枚举**只有 `URMA_TRANSPORT_UB`**(urma_types.h:325-329,无 verbs/IB 传输——PCIe verbs 直驱在新架构不存在);③ 950 上 host 侧建 QP 也全走 `Ra*`(HCCP)而非本地 ibverbs:host_rdma_connection.cc:38-44 **强制 `DEV_TYPE_950`,否则 NOT_SUPPORT**,用 `RaCreateCompChannel/HrtRaCreateQpWithCq` | ✅ 结构吻合("CPU 用 UB-C 直连"这半句是硬件事实,仓内无直接语句) |
| 1825 支持 **RoCE + UBOE** | LinkProtocol 两者并存(见 §1.1);NIC 支持列表 `cx6, 1822`(ra_host.c:54/125,1822=上代,1825=A5 代) | ✅ |
| **对外标准 RoCE** | UBOE 的 TpAttr 全是标准以太网 L2/L3 参数(IPv4 sip/dip、SMAC/DMAC、vlan/dscp/ttl,dev_ub_connection.cc:941-946)+ 拥塞控制全 RoCE 族(DCQCN/LDCP,urma_types.h:337-348)→ 标准交换机可路由;**UB↔RoCE 帧转换在 1825 固件里,仓内不可见** | ✅ 兼容 |
| **OS 栈在 1825 上** | 正是 HCCP"管控面"位置:TP 是**向管控面异步申请**的(tp_mgr.cc"向管控面申请 tp handle",reqHandle 轮询);`rdma_service/`(rs_*.c + liburma dlsym + 每产品 jetty 实现)即跑在 NIC OS 上的服务进程;CPU/NPU 侧进程经 `Ra*` RPC 访问 | ✅ 结构吻合(daemon 部署属 CANN/固件,开源树只含服务端实现) |
| **如何暴露给 CPU/NPU** | ① NPU:HAL 枚举 UB 实体——`HalGetUBEntityList`(product_pod.c:195)得 UE 列表,**EID 编码 FE 号/端口/IO die**(eid_util.c:60-87,`fe = raw[7]>>5`),NIC 的功能即一个 FE,配 urma 对象模型(seg/token/jetty);② CPU:HCCL 进程 → `Ra*` 客户端(ra_host.c)→ 1825 上的 HCCP daemon → urma;控制面消息走 NIC 的 TCP(vnic:`SOCKET_VNIC_IP_INFOS` opcode 55,adapter_hccp.cc:88) | ✅ 两层暴露:URMA 用户态对象 + HCCP 管控 RPC |
| 寻址(代码里最关键的一条) | **level 0(mesh)/1(CLOS)地址 = EID;level 2(UBOE scale-out)地址 = IP**(topo_addr_info/README.md:35-37)——NIC 以 IP 呈现但仍用 URMA/EID 语义访问,`UboeIpv4ToEid` 即 IP↔EID 桥 | ✅ "1825 挂 UB-C、对外 IP 网"的代码表达 |

**端到端语义收拢**:CPU/NPU —UB-C/URMA→ 1825(自带 OS:HCCP daemon + urma/ubcore)—— 标准 RoCE→ 外部交换机。仓内能证到 NIC 侧的最后一层是 `Ra*` RPC 与 TpAttr 以太网参数;wire 上 UB↔RoCE 转换在 1825 固件,开源树看不到。

三层结构:

```
┌─ 拓扑/枚举层: ConnectProtoType/LinkProtocol/TpProtocol 三套枚举 + 网络层级   §1
├─ 建联层: RmaConnManager 工厂 → DevUbUboeConnection 状态机 → TP/import       §2-§3
└─ 传输层: RaUbGetTpInfoAsync(flag.uboe) + SetTpAttr(IPv4/MAC) + URMA 驱动     §4
```

---

## 1. 枚举与拓扑层:UBOE 是一等公民

### 1.1 三套枚举,层层收敛

| 枚举 | 取值 | 位置 |
|---|---|---|
| `ConnectProtoType`(拓扑连接类型) | HCCS, PCIE, TCP, RDMA, **UB, UBOE** | `src/legacy/framework/topo/port.h:31` |
| `LinkProtocol`(链路协议) | UB_CTP, UB_TP, ROCE, HCCS, TCP, UB_MEM, PCIE, **UBOE** | `src/legacy/framework/topo/new_topo_builder/common/topo_common_types.h:31` |
| `TpProtocol`(TP 协议,建联用) | CTP, TP, **UBOE** | `src/legacy/unified_platform/external_system/orion_adapter_hccp.h:398` |

拓扑解析:`{"UBOE", LinkProtocol::UBOE}`(edge_info.cc:26);`ConnectProtoType::UBOE → LinkProtocol::UBOE`(port.h:99-100);port 有效性判断把 UBOE 与 UB_MEM 并列(port.h:57)。

### 1.2 网络层级:UBOE = scale-out,与 UBG 同层

`src/legacy/framework/topo/topo_addr_info/src/product_pod.c:36`:

```c
int level; // 网络层级  0 mesh, 1 scaleup, 2 UBOE/UBG, 3 ROCE
```

topo_addr_info README(:29):"通信质量最低,CLOS 组网,通信范围为**整个集群**,主要是 ROCE 或者 **UBOE 这类 scale out 网络**"。

**功能**:A5 的 pod 间/集群级网络有两个可选语义 —— 老的 `ROCE`(verbs 直驱)和新的 `UBOE`(UB 协议直驱)。级别同为 scale-out,拓扑发现按网口实际支持的协议选择。

### 1.3 与 PCIe verbs 路径的分岔点

`RmaConnManager::Create`(`src/legacy/framework/resource_manager/connection/rma_conn_manager.cc:101-139`):

```
linkData.type == DEV_NET:
├─ LinkProtocol::ROCE  → CreateRdmaConn(socket, tag, linkData)      :122-123  ← verbs 直驱(老)
└─ LinkProtocol::UB_TP / UB_CTP / UBOE → CreateUbConn(socket, ...)  :124-127  ← URMA(新)
```

## 2. 建联总流程(UBOE 分支)

### 2.1 流程图

```mermaid
flowchart TD
    A["拓扑发现: 网口为 UBOE<br/>LinkData(loc/rmt 地址)"] --> B["RmaConnManager::Create<br/>rma_conn_manager.cc:101"]
    B --> C{"LinkProtocol?"}
    C -->|ROCE| R["CreateRdmaConn<br/>verbs 直驱(老路,不走本文)"]
    C -->|UBOE| D["WaitUboeSocketReady<br/>rma_conn_manager.cc:373<br/>先等 socket(控制面)就绪"]
    C -->|UB_TP / UB_CTP| E["DevUbTp/CtpConnection<br/>(非 RoCE 场景)"]
    D --> F["CreateUbConn: make_unique&lt;DevUbUboeConnection&gt;<br/>多传 locIpv4Addr/rmtIpv4Addr<br/>rma_conn_manager.cc:93-94"]
    F --> G["DevUbConnection 构造<br/>dev_ub_connection.cc:30-62<br/>EID=IP 反转 / jfc / sqDepth"]
    G --> H["CreateJetty: RaUbCreateJettyAsync<br/>dev_ub_connection.cc:315"]
    H --> I["GetStatus 状态机<br/>dev_ub_connection.cc:146-195"]
    I -->|"INIT"| J["SetJettyInfo + GetTpInfo<br/>(EAGAIN→TP_INFO_GETTING)"]
    J --> K["EXCHANGEABLE: 交换 DTO<br/>qpKey+token+localTpHandle+localPsn"]
    K --> L["ImportRmtDto ★UBOE 专属★<br/>dev_ub_connection.cc:233-260"]
    L --> M["SetTpAttrAsync: 写 IPv4 sip/dip 进 TP<br/>dev_ub_connection.cc:938-965"]
    M --> N["GetTpAttrAsync: 查 SMAC/DMAC<br/>dev_ub_connection.cc:967-987"]
    N --> O["ImportJetty: RaUbTpImportJettyAsync<br/>dev_ub_connection.cc:365-382"]
    O --> P["READY: SetImportInfo 取 tpn<br/>数据面开跑"]
```

★ 标注的 ImportRmtDto 内两个 `tpProtocol == TpProtocol::UBOE` 分支(:248-256)是 **UBOE 与 CTP/TP 的唯一建联差异**:RoCE 网口需要 L2/L3 属性(IP/MAC)写进 TP,才能在以太网上路由 UB 流量。

### 2.2 UBOE 的 socket 先行(控制面就绪门)

`WaitUboeSocketReady`(rma_conn_manager.cc:373-395)调 `GetUboeSocketStatus`(:337-370)状态机:

```
UboeStatus: INIT → SOCKET_OK → READY (失败态 SOCKET_TIMEOUT)
READY = socket 收发对端 DTO 成功(即控制面 TCP 可用)
超时 → StringFormat("WaitUboeSocketReady timeout, commId[%s]") 抛错
```

**作用**:UB 走 RoCE 前,先用现成的 socket(TCP)完成建联消息交换可行性确认 —— 和我们 KVIO UB-G 的 wire bootstrap(TCP 33333 先通再建 URMA)同构。

### 2.3 DevUbConnection 通用构造(IP → EID)

`dev_ub_connection.cc:30-62`:

```
rmtEid/locEid = rmtAddr/locAddr.GetReverseEid()      :35   ← 地址即 EID 源
dieId/funcId  = RdmaHandleManager::GetDieAndFuncId() :40-42
jfcHandle     = GetJfcHandle(USER_CTL 时带 cqInfo)   :44-49
sqDepth:
  OPBASE → 8192 (OPBASED_UB_SQ_DEPTH_MAX)             :24/51
  OFFLOAD && !devUsed → 128 (UB_SQ_OFFLOAD_DEPTH)     :52-54
约束: SQE=4×WQEBB(URMA 约束), WQEBB=64B             :26-27
  → jetty SQ 缓冲 = sqDepth×64×4
CreateJetty(devUsed)                                  :61
```

**IPv4 → EID 桥**(UBOE 专属):`RdmaHandleManager::UboeIpv4ToEid`(rdma_handle_manager.cc:301-349):

```
LinkProtocol::UBOE → UboeIpv4ToEid(localIp, eidAddress)  :94-96(入口)
1. uboeIpv4EidMap 缓存命中直接返回                        :307-311
2. miss → 调 hccp 接口按 IPv4 查 EID → 写缓存             :302 注释/:341-342
```

**功能**:UBOE 的地址体系以 IPv4 为锚,EID 是查出来的(而非配置的)—— 这就是"RoCE 网口上挂 UB 身份"的转换点。

## 3. DevUbUboeConnection 建联状态机(分支详解)

### 3.1 三兄弟的分工

`dev_ub_connection.cc:64-86`:

| 类 | tpProtocol | 场景 | 构造差异 |
|---|---|---|---|
| `DevUbTpConnection` | `TP` | UB_TP(RTP 型)跨机 | 无 IPv4 附加参 |
| `DevUbCtpConnection` | `CTP` | pod 内 UB-C | 无 IPv4 附加参 |
| `DevUbUboeConnection` | **`UBOE`** | **RoCE 网口上的 UB** | **多传 `locIpv4Addr/rmtIpv4Addr`**(供 TP 属性用) |

### 3.2 状态机(GetStatus,dev_ub_connection.cc:146-195)

```
INIT:          SetJettyInfo(jettyId/qpn/sqBuffVa/dbAddr/qpnKey,:318-333)
               + GetTpInfo(TpManager 查 TP,:335-358, EAGAIN→TP_INFO_GETTING)
TP_INFO_GETTING: GetTpInfo 成功 → EXCHANGEABLE(JETTY_CREATED)
JETTY_CREATED:  等 ImportRmtDto(外部触发,不自动推进,:175-179)
JETTY_IMPORTING: SetImportInfo(取 tpn,:384-389) → READY
READY:          数据面
```

每步走 `CheckRequestResult`(:271-288)—— `HrtRaGetAsyncReqResult`,`NOT_COMPLETED` 返回 false 留状态,下轮再推。**全异步,无死等**(与 framework/next 的 ccu_conn 状态机同风格)。

### 3.3 DTO 交换(控制面消息)

```
GetExchangeDto(:197-216):  tokenValue + qpKey[HRT_UB_QP_KEY_MAX_LEN]
                           + localTpHandle + localPsn(随机, GenerateLocalPsn :360-363)
ParseRmtExchangeDto(:218-231): 对端 tokenValue/qpKey/tpHandle/psn → jettyImportCfg
```

### 3.4 ★UBOE 专属:把 RoCE 属性写进 TP★

`ImportRmtDto`(dev_ub_connection.cc:233-260)—— **只有 UBOE 走这两步**:

**(a) SetTpAttrAsync(:938-965)** —— 写 TP 属性:

```cpp
attrBitmap = 508;   // 0b0011_1111_1000: sip/dip/sma/dma/vlan/dscp 等位
TpAttr.sip ← locIpv4Addr(IPv4→16B 数组, 后12B 零,:910-936 Ipv4ToIpArray)
TpAttr.dip ← rmtIpv4Addr
HrtRaSetTpAttrAsync(rdmaHandle, tpHandle, attrBitmap, tpAttr, reqHandle)  :963
```

**(b) GetTpAttrAsync(:967-987)** —— 读回 TP 属性(拿 MAC):

```cpp
HrtRaGetTpAttrAsync(...) → tpAttr.sma[6]/dma[6](48bit MAC) 日志打印
```

**功能**:TP(transport point)是 URMA/UB 的"传输端点"对象;RoCE 网络的 L3(IP)由本端显式写入,L2(MAC)由驱动解析回填 —— UBOE 流量据此在以太网上路由。这是 UB 协议落到 RoCE 网口的核心粘合点。

### 3.5 TP 查询(flag.uboe 位)

`RaUbGetTpInfoAsync`(orion_adapter_hccp.cc:2106-2139)—— **legacy 版入适配层**(framework/next 版见 tp_mgr.cc,同一逻辑):

```cpp
cfg.flag.bs.rtp = (protocol == TpProtocol::TP)     :2116
cfg.flag.bs.ctp = (protocol == TpProtocol::CTP)    :2117
cfg.flag.bs.uboe = (protocol == TpProtocol::UBOE)  :2118   ← UBOE 专属标志位!
cfg.transMode = CONN_RM                            :2119
cfg.localEid/peerEid = IpAddressToHccpEid(...)     :2120-2123
→ RaGetTpInfoListAsync(rdmaHandle, &cfg, info, &num, &raReqHandle)  :2130
```

`GetTpCfg.flag` 的位域定义:`hccp_tp.h:33-36`(`uint32_t uboe : 1`),一路透传到 urma 层 `urma_types.h:1318`(同字段)。

**TpManager 缓存**(legacy/unified_platform/common/tp_manager.cc):CTP/TP/**UBOE** 三协议各自 `infoMap/reqMap/双 mutex`(:79-89/:213-256),查到后引用计数,与 framework/next TpMgr 同构。

### 3.6 jetty import(UBOE 归 CTP 型)

`ImportJettyAsync`(orion_adapter_hccp.cc:2141-2179):

```cpp
protocol 校验: CTP / TP / UBOE 三选一                  :2171-2174
info->in.ub.tpType = (protocol == TpProtocol::TP) ? 0 : 1   :2176
   // 0 = RTP 型; CTP 和 UBOE 都映射 1(CTP 型)
info->in.ub.expImportCfg = {tpHandle, peerTpHandle, tag, txPsn, rxPsn}
→ RaCtxQpImportAsync(rdmaHandle, info, &remQpHandle, &raReqHandle)  :2179
```

`DevUbConnection::ImportJetty`(dev_ub_connection.cc:365-382)调用之,`in.jettyImportCfg.protocol = tpProtocol`(UBOE)。

**含义**:import 层 UBOE 复用 CTP 通道类型(可靠连接语义),TP 查询层才区分 uboe 标志 —— 分层干净。

### 3.7 释放路径(资源逆序)

`ReleaseResource`(:400-413):`HrtRaUbUnimportJetty → ReleaseTp(TpManager 引用计数)→ HrtRaUbDestroyJetty`;析构兜底(:415-418,DECTOR_TRY_CATCH)。

## 4. 传输层证据:UB 协议确实跑在 RoCE 上

### 4.1 urma 拥塞控制 = RoCE 算法

`src/platform/hccp/external_depends/ubengine/urma_types.h:337-348`:

```c
typedef enum urma_tp_cc_alg {
    URMA_TP_CC_NONE, URMA_TP_CC_DCQCN, URMA_TP_CC_DCQCN_AND_NETWORK_CC,
    URMA_TP_CC_LDCP, URMA_TP_CC_LDCP_AND_CAQM, URMA_TP_CC_LDCP_AND_OPEN_CC,
    URMA_TP_CC_HC3, URMA_TP_CC_DIP, URMA_TP_CC_ACC, ...
} urma_tp_cc_alg_t; /* larger means better */
```

**DCQCN/LDCP/CAQM/HC3 全是以太网/RoCE 拥塞控制算法** —— UB 的 TP 原生带 RoCE 拥塞控制语义(我们 host_server 的 `urma_admin show dev tp` 里看到的 cc_alg 就是这族)。

### 4.2 TP 属性的字段即以太网头

`SetTpAttrAsync` 的 bitmap 注释(dev_ub_connection.cc:941-946):

```
0-retry_times_init(3b) 1-at(5b)      2-sip(128b)    3-dip(128b)
4-sma(48b)             5-dma(48b)    6-vlan_id(12b) 7-vlan_en(1b)
8-dscp(6b)             9-at_times(5b) 10-sl(4b)     11-ttl(8b)
```

—— 活脱脱一张 RoCE 报文头参数表(vlan/dscp/sl/ttl 全有)。`rs_ub_tp.c:79-100 RsUbSetTpAttr` 是 HCCP 侧的同名实现(SMAC/DMAC 查询分支)。

### 4.3 ping 探测双模式

`hccn_rping.cc:31-32`:`LINK_TYPE_MODE_ROCE = 3` / `LINK_TYPE_MODE_UB = 7`;`HccnRpingInit(devLogicId, LINK_TYPE_MODE_UB, ...)`(:78)。ping_mesh.h:182:`mode = HCCN_RPING_MODE_ROCE  //ROCEorUB`。**同一探测框架两种网**。

### 4.4 A5 实证

- `rtsq_a5.cc`(RtsqA5,A5 的 RTSQ SQE 构造,NotifyWait/NotifyRecordLoc/SdmaCopy/SdmaReduce)—— A5 名字直出现;
- `hcclCommTaskExceptionLite.cc:23` 注释:"A5 ub error 类型为 0x2 时,表示 UB 本端返回 ERROR"(RT_UB_LOCAL_OPERATIONERR)—— A5+UB 错误语义;
- framework/next V950 入口(op_base_v2.cc "Entry-...V950")+ `DEV_TYPE_950` 分支(hcom_common.cc:58)—— 950 的专用路径;
- HCCP 产品目录 `rdma_service/ctx/product/ascend910_95/`(rs_ub_jetty.c/rs_ub_jfc.c)—— 910_95 的 jetty 底层实现。

## 5. 数据面(建联产物,简)

`DevUbConnection` 的 Prepare* 家族(dev_ub_connection.cc:480-838):

```
HrtRaUbPostSend(jettyHandle, sendWrReq)  — URMA WR 下发(:608/:633/:654/:714...)
  opcode: READ / WRITE / WRITE_WITH_NOTIFY / inlineReduce(:471/:461/:724)
  切片: UB_MAX_TRANS_SIZE = 256MiB/次(:28),最后一片才开 CQE(:538/:545)
任务: DWQE→TaskUbDirectSend / DB_SEND→TaskUbDbSend / WRITE_VALUE→TaskWriteValue(:484-508)
SQ: pi/ci 维护, pi-ci > sqDepth/2 时更新 ci(:893-908), AddNop 补齐(:812-838)
AIV 直驱: urma_direct_transport.cc:74/110 — AIV 侧直接拿 DevUbCtpConnection 发单边
```

**注意**:这条 UBOE 数据面走的是 `HrtRaUbPostSend`(host/AICPU 下发 WR),与 AIV 手写 WQE(我们 B 栈/urma_direct_transport)是两种模式,同一条 UB 传输。

## 6. 两路 RoCE 访问对照 + 与我们 B 栈的同构

### 6.1 UBOE vs legacy ROCE(verbs)—— 同一张网两种语义

| | `LinkProtocol::ROCE`(verbs 直驱) | `LinkProtocol::UBOE`(UB over RoCE) |
|---|---|---|
| 工厂 | CreateRdmaConn(rma_conn_manager.cc:123) | CreateUbConn→DevUbUboeConnection(:126/:94) |
| 传输栈 | rdma-core/ibverbs(PCIe 用户态直驱 NIC) | URMA(RaCtx*/urma API,UB 驱动栈) |
| 端点 | QPN/GID/rkey(verbs) | jetty/TP/tpn(URMA) |
| 网络属性 | verbs 自带(RoCEv2 RC) | **显式写进 TpAttr(IPv4 sip/dip + SMAC/DMAC)** |
| 拥塞控制 | NIC DCQCN 配置 | urma_tp_cc_alg 枚举(DCQCN/LDCP...) |
| 代码位置 | transport_ibverbs.cc / rs_rdma.c | dev_ub_connection.cc / rs_ub.c |

### 6.2 与我们 KVIO UB-G 的同构(要点)

| 环节 | hcomm UBOE | 我们 B 栈 |
|---|---|---|
| 控制面先行 | WaitUboeSocketReady(socket READY 门,rma_conn_manager.cc:373) | wire bootstrap TCP 33333 先通 |
| 地址体系 | IPv4 → 查 EID(UboeIpv4ToEid 缓存) | NDESC 自报 EID / DESC 交换 |
| TP 查询 | RaUbGetTpInfoAsync(flag.uboe) + TpManager 三协议缓存/引用计数 | lookup_local_tp(RaGetTpInfoListAsync)+ host_server lookup_tp |
| RoCE 属性 | SetTpAttr(IPv4)/GetTpAttr(MAC) | (UB-C 线未做 TP 属性;ASU 侧由驱动默认) |
| import | RaUbTpImportJettyAsync(EXP,tpType=1) | RaCtxQpImport(EXP)+ reciprocal import |
| 交换凭证 | qpKey+token+tpHandle+PSN over DTO | DESC(段 key/qp key/peer_tp) |

**对我们的两个直接启示**:
1. **IPv4→EID + TpAttr 显式写 IP/MAC**:如果未来 B 栈要跨 RoCE 口(而非 UB 口)跑 UB-G,UBOE 就是官方参考实现 —— TP 属性那一层我们目前完全没有;
2. **TpManager 三协议三缓存 + 引用计数**:TP 配额管理(我们 -55/ENOMEM 案)的成熟做法。

## 7. 代码位置速查

| 事实 | 位置 |
|---|---|
| ConnectProtoType 枚举(含 UBOE) | `src/legacy/framework/topo/port.h:31` |
| LinkProtocol 枚举(含 UBOE) | `src/legacy/framework/topo/new_topo_builder/common/topo_common_types.h:31` |
| TpProtocol 枚举(CTP/TP/UBOE) | `src/legacy/unified_platform/external_system/orion_adapter_hccp.h:398` |
| 网络层级(UBOE/UBG 同层) | `src/legacy/framework/topo/topo_addr_info/src/product_pod.c:36` + README:29 |
| 连接工厂(UBOE 分岔) | `rma_conn_manager.cc:101-139(Create)` / `:77-99(CreateUbConn)` |
| UBOE socket 就绪门 | `rma_conn_manager.cc:337-395` |
| DevUbUboeConnection | `dev_ub_connection.cc:80-86` |
| UBOE 专属 TP 属性(IPv4/MAC) | `dev_ub_connection.cc:233-260(分支)` / `:938-987(实现)` |
| TP 查询 flag.uboe | `orion_adapter_hccp.cc:2106-2139` / `hccp_tp.h:33-36` / `urma_types.h:1318` |
| import tpType 映射(UBOE→CTP 型) | `orion_adapter_hccp.cc:2171-2176` |
| IPv4→EID | `rdma_handle_manager.cc:94-96/301-349` |
| urma RoCE 拥塞控制枚举 | `urma_types.h:337-360` |
| TpAttr 字段(以太网头) | `dev_ub_connection.cc:941-946` / `rs_ub_tp.c:79-100` |
| A5 实证(RtsqA5) | `src/legacy/unified_platform/resource/stream/aicpu/rtsq_a5.cc` |
| A5+UB 错误语义 | `hcclCommTaskExceptionLite.cc:23-24` |
| HCCP 产品层(910_95/96) | `src/platform/hccp/rdma_service/ctx/product/` |
| ping 双模式(ROCE/UB) | `hccn_rping.cc:31-32/55-78` / `ping_mesh.h:182` |
| 数据面 PostSend 家族 | `dev_ub_connection.cc:480-838` |
