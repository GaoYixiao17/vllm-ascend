# HCCP NDA 通道:RoCE 队列直通 NPU 内存原理与代码分析

> 调查日期:2026-12-13。对象:LingquLab/hcomm(master `627f3d1`)。
> 主题:**NDA 通道**——华为私有 verbs 扩展(`libibv_extend.so`),让 RoCE 网卡(1825,vendor 0x19E5)的**队列内存(SQ/RQ/CQ)和 doorbell 可以直接放在 NPU 设备内存里**,NIC 经 UB-C 直接 DMA 访问,数据面全程不经 host CPU。
> 写法:前半是**零基础原理**(假设你不懂设备驱动/体系结构),后半是代码链路 + 时序图。所有 `文件:行` 实测。

## 0. 结论先行

| 问题 | 答案 |
|---|---|
| NDA 是什么 | `libibv_extend.so` 导出的 **ibverbs 私有扩展接口族**(`ibv_open_extend/ibv_create_qp_extend/ibv_create_cq_extend`,ibv_extend.h)——名字的官方全称仓内未展开,代码语义是"**NIC 直通设备内存**"的队列直通通道 |
| 解决什么问题 | 经典 verbs 假设队列在 **host 内存**(PCIe DMA);A5 PoD 里 NPU 经 UB-C 连 1825,若队列还在 host 内存,AICPU 每次收发都要 host CPU 中转。NDA 让**队列本身放 NPU 内存(SVM 设备内存)**,注册成 **UB 段**后 NIC 经 UB-C 直接 DMA |
| 核心三件套 | ① `QBUF_DMA_MODE_INDEP_UB`(队列缓冲走独立 UB DMA);② `DB_MAP_MODE_UB_RES`(doorbell 作为 UB 资源映射,guid+resource_id+offset);③ alloc 回调链(上层注入设备内存分配器,HCCP 包装成"分配+UB 段注册") |
| 内存底座 | **SVM 兄弟绑定**:`DlHalMemBindSibling(hostPid, aicpuPid, vfId, devId, SVM_MEM_BIND_SP_GRP)` 把 host 的 HCCP 进程和 NPU 上的 AICPU 进程绑成共享虚拟内存组(rs.c:596),双方看到同一块设备内存 |
| vendor 分岔 | `vendor_id == 0x19E5`(海思,1825)→ `DIRECT_FLAG_UB`;第三方 NIC(Mellanox cx6)→ `DIRECT_FLAG_PCIE`(rs_nda.h:31-34) |
| 用到哪 | HCCP 导出 `RaNdaCqCreate/RaNdaQpCreate` 客户端 API(hccp_nda.h,librdma 组);仓内框架层无调用方,UT 用 stub —— 实际调用方是仓外的 CANN 组件(AICPU TS 传输路径)。**仓内可见实现只到 CQ**(QP create 只有声明) |

## 1. 预备知识(零基础,读懂后面所有内容的前提)

### 1.1 CPU 是怎么和网卡"说话"的

两个方向,两种机制:

```
CPU ──► NIC : doorbell(门铃)
   CPU 往网卡寄存器(映射成的一段内存地址)写一个值,
   意思是"我在队列里放了新东西,你来看"。
   这不是发数据,只是"按门铃"。

NIC ──► CPU/内存 : DMA(Direct Memory Access,直接内存访问)
   网卡自己搬数据,不占 CPU。
   但网卡只能访问"提前注册过"的内存区域(见 §5.1)。
```

**关键认知**:一次网卡收发 = CPU 写一小段描述符 + 敲门铃 → 网卡按描述符自己 DMA 搬数据 → 网卡把"完成事件"DMA 写回内存 → CPU 轮询看到。**数据的搬运者永远是网卡,不是 CPU**。

### 1.2 经典 RDMA verbs 模型(RDMA = 让"敲门铃+DMA"变成标准协议)

| 名词 | 是什么 | 类比 |
|---|---|---|
| **QP**(Queue Pair) | 一对队列:SQ(发送队列)+ RQ(接收队列) | 两端之间的"专属邮箱对" |
| **CQ**(Completion Queue) | 完成队列,收"办完了"的通知 | 快递签收回执单 |
| **WQE**(Work Queue Element) | 队列里的一条任务描述符:源地址/长度/目标地址/操作码 | 快递单 |
| **CQE** | 完成队列里的一条回执 | 签收记录 |
| **MR**(Memory Region) | 提前注册好的、允许网卡 DMA 的内存区,发 rkey 给对端 | "这段内存允许快递进出的通行证" |

一次 RDMA WRITE 的流程:**写 WQE 到 SQ → 敲 doorbell → 网卡按 WQE 描述直接把数据 DMA 到对端注册过的 MR 里 → 对端网卡写 CQE → 双方各自轮询 CQ**。对端 CPU 在整个过程中**只做了一件事:提前注册 MR**。

### 1.3 用户态/内核态切换:哪条路径陷入内核,哪条不陷

这是 RDMA 快的根源,也是后面理解 NDA 的钥匙:

| 路径 | 陷入内核吗 | 原因 |
|---|---|---|
| 建立资源(open 设备、create QP/CQ、注册 MR) | **是**(ioctl/系统调用) | 要内核分配资源、pin 物理页、建映射(见 §5.1) |
| 数据路径(post_send 写 WQE+敲 DB、poll_cq 读 CQE) | **否,纯用户态** | 因为:①**队列内存被 mmap 进用户进程**——用户态直接写 WQE、直接读 CQE;②**doorbell 寄存器区域也被 mmap 进用户进程**——用户态写这个虚拟地址 = 直接写网卡寄存器 |

`ibv_open_device` 时内核把 NIC 的 doorbell 区域 mmap 给你,之后通信全程**零系统调用**。所谓"RDMA 内核旁路"就是指这个。

### 1.4 A5 PoD 的特殊性:为什么经典模型不够用了

经典 verbs 的隐含假设:**队列和 MR 都在 host 内存,网卡经 PCIe DMA 访问它们**。

A5 PoD 的现实(对 1825 NIC 而言):

```
        PCIe?(不存在!)
CPU ─────┐
         │ UB-C 总线
NPU ─────┤◄──────► 1825 NIC ──标准RoCE──► 交换机
         │
```

- NIC 挂在 **UB-C 总线**上,不是 CPU 的 PCIe 树上(urma 传输枚举只有 `URMA_TRANSPORT_UB`,urma_types.h:325-329);
- **NPU 内存也是 UB 域的一部分**;
- 通信的主角是 **AICPU**(NPU 里的 CPU),不是 host CPU。

如果队列仍放 host 内存:AICPU 写 WQE 要跨系统访问 host 内存 → 慢,且要 host 配合。**NDA 的答案:把 SQ/RQ/CQ/doorbell 全部搬进 NPU 设备内存(SVM),注册成 UB 段,NIC 经 UB-C 直接 DMA**——AICPU 写 WQE 是访问自己家的内存,NIC 读 WQE 也是 UB 域内直达,host CPU 彻底旁观。

## 2. NDA 是什么:verbs 的私有扩展面

### 2.1 库的分层(dlopen 链,dl_ibverbs_function.c:536-567)

```
HCCP rdma_service 进程启动 (RsApiInit)
├─ dlopen libibverbs.so        ← 社区标准 verbs(ibv_open_device...)
├─ dlopen libhrn3-rdmav34.so   ← 海思 RoCE NIC 用户态驱动(HRN = Huawei RoCE NIC,v3.4)
├─ dlopen libibv_extend.so     ← ★ NDA 扩展(本文主角)
└─ dlopen roce user so         ← 自定义接口(roce_mmap_ai_db_reg 等,CUSTOM_INTERFACE)
```

**libibv_extend.so 是闭源的**(不在开源树里,仓里只有头文件 `external_depends/nda/ibv_extend.h`);hcomm 用 dlsym 取它的符号(dl_nda_function.c:33-59)。

### 2.2 扩展 API 全景(ibv_extend.h,共 15 个函数)

| 接口 | 作用 | 行 |
|---|---|---|
| `ibv_extend_get_version/check_version` | 版本协商(3.1.0) | :17-20/:167-169 |
| `ibv_open_extend(ibv_ctx) → ibv_ctx_extend` | 把扩展上下文挂在经典 ctx 上 | :171 |
| `ibv_query_device_extend` | 查扩展能力位 | :175 |
| `ibv_create_qp_extend(ctx_ex, attr_ex) → ibv_qp_extend` | 建 QP(带队列布局) | :177-178 |
| `ibv_create_cq_extend / srq_extend` | 同款 CQ/SRQ | :180-184 |
| `ibv_destroy_*_extend` | 销毁 | :186-190 |

**关键结构**(每个 queue 都带完整布局,这是"直通"的载体):

```c
struct queue_info {           // ibv_extend.h:92-98
    struct queue_buf qbuf;    //   队列本体:base/entryCnt/entrySize
    iov dbr_pi_va;            //   doorbell record PI(生产者指针,软件写在内存里)
    iov dbr_ci_va;            //   doorbell record CI(消费者指针)
    iov db_hw_va;             //   ★硬件 doorbell 地址(网卡寄存器)
};
struct ibv_qp_extend { struct ibv_qp *qp; queue_info sq_info, rq_info; };  // :100-106
struct ibv_cq_extend { struct ibv_cq *cq; queue_info cq_info; };           // :108-113
```

### 2.3 三个分支开关(NDA 的全部"旋钮")

| 旋钮 | 取值 | 位置 | 语义 |
|---|---|---|---|
| **dmaMode**(queue_buf_dma_mode) | `DEFAULT`(0)= host 内存 + PCIe DMA;`INDEP_UB`(1)= **独立 UB:设备内存 + NIC 经 UB DMA** | ibv_extend.h:22-26 / hccp_nda.h:31-35 | 队列缓冲放哪、网卡怎么访问 |
| **doorbell 映射**(doorbell_map_mode) | `HOST_VA`(0)= 传统 host 虚拟地址;`UB_RES`(1)= **doorbell 是 UB 资源**:64bit guid + resource_id(4bit)+ offset(32bit) | ibv_extend.h:28-32/:50-67 | 门铃怎么被"非 host 方"敲 |
| **能力位**(ibv_extend_device_cap) | `IBV_EXTEND_DEV_NDR`(1<<0)、`IBV_EXTEND_DEV_NDA`(1<<1) | ibv_extend.h:45-48 | 设备支持的直通能力(NDR 仓内定义了但无使用点) |

另有 QP 级开关 `QP_ENABLE_DIRECT_WQE`(ibv_extend.h:41-43)——直写 WQE 模式。

### 2.4 vendor 分岔(谁走 UB,谁走 PCIe)

`rs_nda.h:20-34`:

```c
#define RS_VENDOR_ID_19E5 0x19E5                       // 海思
static inline int rsNdaGetDirectFlagByVendorId(vendorId) {
    return (vendorId == RS_VENDOR_ID_19E5) ? DIRECT_FLAG_UB    // 1825 → UB 直通
                                           : DIRECT_FLAG_PCIE; // cx6 等 → 传统 PCIe
}
// DIRECT_FLAG: 0=NOTSUPP, 1=PCIE, 2=UB (hccp_nda.h:84-88)
```

这就是"1825 走 UB-C、第三方 NIC 走 PCIe"在代码里的**唯一判据**。

## 3. 内存底座:SVM 兄弟绑定 + UB 段注册(整个 NDA 的地基)

### 3.1 SVM 兄弟绑定:让 host 进程和 AICPU 进程共享设备内存

`RsSetupSharemem → RsBindSibling`(rs.c:578-613):

```
1. DlHalQueryDevPid({hostpid, devid, proc_type=DEVDRV_PROCESS_CP1}) → aicpuPid
   (查这个设备对应的 AICPU 进程 pid;CP1 = AICPU 进程类型)          :588-591
2. DlHalMemBindSibling(hostPid, aicpuPid, vfId, devId, SVM_MEM_BIND_SP_GRP)
   每 10ms 重试一次,最多 120s(等 AICPU 进程起来)                   :595-602
   ★把 host 的 HCCP 进程和 NPU 上的 AICPU 进程绑成 SVM 兄弟组
3. rsCb->aicpuPid = aicpuPid(后续 NDA/doorbell 都用它)               :609
```

**SVM(Shared Virtual Memory)是什么**:`SVM_MEM_BIND_SP_GRP` 绑定后,两个进程对**同一块 NPU 设备内存**看到**相同的虚拟地址**。host 侧 `malloc` 出来的"设备内存"(实际上是 NPU 内存映射进 host 地址空间)和 AICPU 侧看到的是同一块——**同一指针,两边都能解引用**。这是后面所有"回调注入分配器"能工作的前提。

### 3.2 UB 段注册:让 NIC 也能访问这块内存

`RsNdaUbAlloc`(rs_nda.c:68-102)——NDA 模式下替换进 `ibv_extend_ops.alloc` 的包装分配器:

```
RsNdaUbAlloc(size)
├─ ndaOps.alloc(size)                       ← 调用方注入的分配器(返回 NPU SVM 设备内存)  :79
├─ DlDrvMemGetAttribute(ptr, &attr)        ← 查这块内存的属性                               :82
│    attr.memType == DV_MEM_SVM_DEVICE?    ← 是设备 SVM 内存?                               :88
├─ 是 → DlHalMemRegUbSegment(attr.devId, ptr, size)
│        ★把 [ptr, ptr+size) 注册为 UB 段 → NIC(1825)可经 UB-C 直接 DMA       :89
└─ 失败 → ndaOps.free(ptr) 回滚                                              :98-101
```

释放对称:`RsNdaUbFree` 先 `DlHalMemUnRegUbSegment` 再 `free`(rs_nda.c:104-126)。

两个 HAL 接口的定义(dl_hal_function.h:193-195,实现在闭源驱动,thin wrapper 见 dl_hal_function.c:632-651):

```c
int DlHalMemRegUbSegment(uint32_t devId, uint64_t va, uint64_t size);
int DlDrvMemGetAttribute(DVdeviceptr vptr, struct DVattribute *attr);  // 返回 memType/devId
```

## 4. 代码链路全景

### 4.1 初始化链(每设备一次)

```
rs.c:RsRdevCbInit (:889-945)
├─ RsRdevCbInfoInit / mutex / 链表
├─ RsGetIbCtxAndRdevIndex      ← ibv_open_device(经典 verbs,open 系统调用→mmap doorbell)  :911
├─ RsGetSqDepthAndQpMaxNum     ← 查设备属性                                                    :917
├─ [CUSTOM_INTERFACE] RsRoceMmapAiDbReg(ibCtx, aicpuPid)
│    ★把 NIC 的 AI doorbell 区域 mmap 给 AICPU 进程(tgid=aicpuPid)                          :923-931
│    (底层:roce_mmap_ai_db_reg,dl_ibverbs_function.c:1071-1080)
├─ RsInitNdaCb                 ← ★ibv_open_extend(ibCtx) → ibv_ctx_extend + NdaCb           :933
│    (rs_nda.c:38-56;失败/无扩展则 ndaCb=NULL,后续 RsNdaCqCreate 返回 -ENOTSUPP)
└─ RsSetupPdAndNotify          ← PD/事件通道                                                   :939
```

### 4.2 CQ 创建链(dmaMode 两分支)

```
调用方(CANN 组件,仓外)
└─ RaNdaCqCreate(rdmaHandle, attr{dmaMode, ops{alloc/free/memset_s/memcpy_s}}, ...)   hccp_nda.h:112
    └─ RaPeerNdaCqCreate → RsNdaCqCreate(phyId, rdevIndex, attr, info, &ibvCqExt)     ra_nda.c:32-45
        rs_nda.c:166-188
        ├─ 校验: attr/info 非空、dmaMode < MAX、ndaCb != NULL(否则 -ENOTSUPP)          :174-177
        └─ RsNdaCqInitExPrepare(attr, ndaCb, &cqInitAttrEx)                            :128-149
            ├─ dmaMode == DEFAULT:
            │    ibvExOps.alloc = attr->ops->alloc      ← 直接用调用方分配器(host 内存)
            ├─ dmaMode == INDEP_UB:                       ★NDA 模式
            │    ndaOps.alloc  = attr->ops->alloc        ← 存下调用方分配器(设备内存!)
            │    ibvExOps.alloc = RsNdaUbAlloc           ← 换成"分配+UB段注册"包装
            │    ibvExOps.free  = RsNdaUbFree
            ├─ memset_s/memcpy_s: 直通调用方实现
            └─ db_mmap = db_unmap = NULL                 ← doorbell 映射不走 ops
        └─ RsNdaCqCreateEx → ibv_create_cq_extend(ibCtxEx, cqInitAttrEx)               :151-164
            (驱动内部回调 alloc → 拿到已注册 UB 段的设备内存,布局队列)
            返回 ibv_cq_extend{cq, cq_info{qbuf, dbr_pi, dbr_ci, db_hw}} → 拷给调用方
```

**设计精髓**:libibv_extend(闭源驱动)不知道内存从哪来——它只回调 `alloc/free/memset_s/memcpy_s`;HCCP 注入什么分配器,队列就落在什么内存上。INDEP_UB 模式注入的是"NPU SVM + UB 段注册"的包装,队列就直通 NPU。

**QP 链**:`RaNdaQpCreate/NdaQpInitAttr{qpCapFlag, dmaMode, ops}`/`ibv_qp_init_attr_extend` 都已声明(hccp_nda.h:137/:70-76;ibv_extend.h:122-131),但 **rs_nda.c 只实现了 CQ**——QP 直通路径在仓内未落地(或由仓外完成),诚实标注。

### 4.3 时序图

**(a) 初始化(每设备)**

```mermaid
sequenceDiagram
    participant RS as HCCP rdma_service(host进程)
    participant Sib as HAL/drv(闭源)
    participant V as libibverbs/libhrn3
    participant E as libibv_extend(NDA)
    Note over RS: 进程启动 RsApiInit
    RS->>V: dlopen libibverbs.so / libhrn3-rdmav34.so
    RS->>E: dlopen libibv_extend.so + dlsym 全套符号
    Note over RS: RsSetupSharemem
    RS->>Sib: DlHalQueryDevPid(hostPid, devid, CP1)
    Sib-->>RS: aicpuPid
    RS->>Sib: DlHalMemBindSibling(hostPid, aicpuPid, vfId, devId, SVM_MEM_BIND_SP_GRP)
    Note over Sib: host 进程 ↔ AICPU 进程绑成 SVM 兄弟组<br/>(共享 NPU 设备内存的虚拟地址)
    Note over RS: RsRdevCbInit(每 rdev)
    RS->>V: ibv_open_device(内核:open+mmap doorbell)
    RS->>E: ibv_open_extend(ibCtx)
    E-->>RS: ibv_ctx_extend(NDA 回调表挂载)
    RS->>V: roce_mmap_ai_db_reg(ibCtx, aicpuPid)
    Note over V: NIC doorbell 区域 mmap 给 AICPU 进程
```

**(b) CQ 创建(dmaMode=INDEP_UB)**

```mermaid
sequenceDiagram
    participant C as 调用方(仓外CANN组件)
    participant RS as rs_nda.c
    participant E as libibv_extend.so
    participant Hal as HAL(DlHalMemRegUbSegment)
    C->>RS: RaNdaCqCreate(attr{dmaMode=INDEP_UB, ops})
    RS->>RS: InitExPrepare: alloc←RsNdaUbAlloc 换入
    RS->>E: ibv_create_cq_extend(ctx_ex, attr_ex)
    Note over E: 驱动内部要分配 CQ 队列缓冲
    E->>RS: 回调 alloc(size) = RsNdaUbAlloc
    RS->>RS: ndaOps.alloc(size) → NPU SVM 设备内存 ptr
    RS->>Hal: DlDrvMemGetAttribute(ptr) → memType==DV_MEM_SVM_DEVICE
    RS->>Hal: DlHalMemRegUbSegment(devId, ptr, size)
    Note over Hal: [ptr,ptr+size) 注册为 UB 段<br/>→ 1825 NIC 经 UB-C 可直接 DMA
    RS-->>E: ptr(带 UB 段注册的设备内存)
    E->>RS: 回调 memset_s(清零队列,带方向)
    E-->>RS: ibv_cq_extend{cq, cq_info{qbuf/dbr_pi/dbr_ci/db_hw}}
    RS-->>C: NdaCqInfo + cqHandle
```

**(c) 数据面(建联后,host CPU 全程旁观)**

```mermaid
sequenceDiagram
    participant A as AICPU(NPU内,CP1)
    participant M as NPU设备内存(UB段/SVM)
    participant N as 1825 NIC
    participant P as 对端
    A->>M: 写 WQE 到 SQ(自家内存,零跨域)
    A->>M: 更新 dbr_pi / 敲 db_hw(doorbell 已 mmap 给 aicpuPid)
    N->>M: 经 UB-C DMA 读 WQE
    N->>P: 标准 RoCE 报文(对外协议不变!)
    P-->>N: 响应/ACK
    N->>M: 经 UB-C DMA 写 CQE 到 CQ
    A->>M: 轮询 CQ,更新 dbr_ci
    Note over A,P: 全程无 host CPU、无系统调用<br/>(host 只在 §4.1 初始化时参与)
```

## 5. 原理深挖(把 1.x 的概念落到位)

### 5.1 "DMA 注册"到底做了什么(经典 vs NDA)

**为什么必须注册**:网卡自己不会做虚拟地址→物理地址转换,也管不了页被换出/迁移。注册 = 内核帮你做三件事:① **pin 住物理页**(锁定,不能 swap);② 建立地址映射;③ 发 rkey/lkey 给对端当"通行证"。

| | 经典 MR 注册(verbs) | NDA 的 UB 段注册 |
|---|---|---|
| 谁做 | 内核 verbs 驱动(ibv_reg_mr) | HAL 的 `DlHalMemRegUbSegment`(闭源,rs_nda.c:89 调用) |
| 对象 | host 内存 | **NPU SVM 设备内存** |
| 映射到哪 | 网卡页表(经 PCIe/IOMMU) | **UB 域**(NIC 的 UB 口直接寻址) |
| 效果 | 网卡可 PCIe DMA 这块 host 内存 | **1825 可经 UB-C DMA 这块 NPU 内存** |
| 对端通行证 | rkey/lkey | (队列本身私有,不需要对端;对端 MR 仍按 MR 规则) |

**SVM 兄弟绑定是注册的前置**:先让 host 进程能"以自己的虚拟地址"拿到 NPU 内存(§3.1),`alloc` 回调才能返回这块内存,注册才有对象。

### 5.2 doorbell 的两种映射

`doorbell_map_desc`(ibv_extend.h:50-67):

```c
union {
    uint64_t hva;                              // HOST_VA 模式:host 虚拟地址(PCIe 世界)
    struct { uint64_t guid_l, guid_h;          // UB_RES 模式:UB 资源全局唯一标识
             uint64_t resource_id:4,           //   资源号(doorbell 属于哪个队列)
                      offset:32, resv:28; } ub_res;
};
```

- `DB_MAP_MODE_HOST_VA`:经典——doorbell 是 host 进程 mmap 的 NIC 寄存器,host CPU 敲;
- `DB_MAP_MODE_UB_RES`:doorbell 作为 **UB 资源**被寻址(guid+资源号+偏移)——NPU 侧/其他 UB 域成员也能定位它;
- 仓内实际走的另一条等价路:`roce_mmap_ai_db_reg(ibCtx, aicpuPid)`(CUSTOM_INTERFACE,rs.c:925)——**把 NIC 的 doorbell 区域直接 mmap 给 AICPU 进程**,AICPU 拿到后写它 = 敲 NIC 门铃。§4.3(c) 的 `db_hw` 就是这条路。
- rs_nda.c 路径里 `db_mmap/db_unmap = NULL`(:142-143)——NDA 的 ops 不含 doorbell 映射,doorbell 由上面两条路解决。

### 5.3 为什么 memset/memcpy 回调带"方向"

`MEMCPY_DIR_HOST_TO_HOST / HOST_TO_DEVICE / DEVICE_TO_HOST / DEVICE_TO_DEVICE`(ibv_extend.h:34-39;hccp_nda.h:37-42 同款)。设备内存虽然在 host 地址空间可见(SVM),但**清零/搬运它可能要不同路径**(比如走设备 DMA 引擎而非 CPU memcpy)——闭源驱动把"怎么拷"交回上层回调,方向参数就是让上层选路径的依据。hcomm 直通调用方的实现(rs_nda.c:140-141),自己不做差异化。

### 5.4 NDR 是什么

`IBV_EXTEND_DEV_NDR = 1<<0` 与 `IBV_EXTEND_DEV_NDA = 1<<1` 并列(ibv_extend.h:45-48),但**仓内 NDR 无任何使用点**。同为"设备直通"能力位族,具体差异在闭源侧,诚实标注:未知。

### 5.5 NdaOps/ibv_extend_ops 的回调表(把注入关系收拢)

```
调用方提供 ops(NdaOps)          HCCP 包装(ibv_extend_ops)           libibv_extend 使用
┌─────────────────┐   INDEP_UB   ┌──────────────────────┐   回调    ┌──────────────┐
│ alloc(设备内存)  │ ──────────► │ alloc = RsNdaUbAlloc  │ ◄─────── │ 队列布局/清零  │
│ free             │  存进ndaOps │ free  = RsNdaUbFree   │          │ (闭源驱动)    │
│ memset_s         │ ────────►  │ memset_s/memcpy_s 直通 │          └──────────────┘
│ memcpy_s(带方向) │             │ db_mmap/unmap = NULL  │
└─────────────────┘             └──────────────────────┘
```

## 6. 对照:经典 verbs / NDA / 我们 KVIO UB-G

| 维度 | 经典 verbs | hcomm NDA | 我们 B 栈(urma) |
|---|---|---|---|
| 队列内存 | host,pin+MR | **NPU SVM,UB 段注册** | host dma_alloc + register_seg |
| 谁写 WQE | host CPU(用户态) | **AICPU(写自家内存)** | AIV 手写 WQE(B 栈核心) |
| 门铃 | host mmap 的寄存器 | mmap 给 aicpuPid / UB_RES | DBREC(WQ 尾)+ UAR |
| 网卡访问队列 | PCIe DMA | **UB-C DMA** | UB(urma jetty) |
| 注册接口 | ibv_reg_mr | DlHalMemRegUbSegment | urma_register_seg |
| 数据面系统调用 | 0 | 0 | 0 |
| 控制面 | ioctl(内核) | HCCP RPC + HAL ioctl | RaCtx*(UMDK 通道) |

**给 B 栈的两点参考**:① NDA 的"**回调注入分配器**"设计——驱动不管内存来源,上层决定——比我们 host_server 写死 dma_alloc 更灵活,未来设备内存队列(把 CQ 放 NPU 内存让 AIV 直读 CQE)可以抄这个模式;② `doorbell_map_desc` 的 guid+resource_id+offset 是 UB 资源寻址的官方编码格式,若我们做 DBREC 跨域可见可参考。

## 7. 代码位置速查

| 事实 | 位置 |
|---|---|
| NDA 扩展头文件(全部结构/枚举/API) | `src/platform/hccp/external_depends/nda/ibv_extend.h` |
| NDA 客户端 API 声明(RaNda*) | `src/platform/hccp/inc/network/hccp_nda.h` |
| dlopen libibv_extend.so + dlsym | `rdma_service/dl_nda_function.c:64-118` |
| 库加载顺序(ibverbs/hrn/extend) | `rdma_service/dl_ibverbs_function.c:536-576` |
| vendor 分岔(0x19E5→UB) | `rdma_service/rs_nda.h:20-34` |
| ibv_open_extend 挂扩展上下文 | `rdma_service/rs_nda.c:38-56(RsInitNdaCb)` |
| 每设备初始化顺序 | `rdma_service/rs.c:889-945(RsRdevCbInit)` |
| SVM 兄弟绑定 | `rdma_service/rs.c:578-613(RsBindSibling)` |
| AI doorbell mmap 给 AICPU | `rs.c:923-931` / `dl_ibverbs_function.c:1071-1090` |
| CQ 创建 + dmaMode 分支 | `rdma_service/rs_nda.c:128-188` |
| UB 段注册包装分配器 | `rdma_service/rs_nda.c:68-102(RsNdaUbAlloc)` |
| UB 段注销+释放 | `rdma_service/rs_nda.c:104-126(RsNdaUbFree)` |
| HAL 注册接口声明 | `src/platform/hccp/common/dl_hal_function.h:193-195` |
| 客户端/peer 转发 | `rdma_agent/client/ra_nda.c` / `peer/ra_peer_nda.c` |
| UT stub | `test/ut/platform/hccp/rdma_service_{normal,abnormal}/CMakeLists.txt` |
| 910_96 jetty 用 aicpuPid 做 tgid | `rdma_service/ctx/product/ascend910_96/rs_ub_jetty.c:73` |

## 8. 证据边界(诚实声明)

1. **libibv_extend.so / libhrn3-rdmav34.so / HAL 实现均闭源**——本文对它们内部的描述止于头文件契约与调用点;队列布局算法、UB 段在 ubcore 里怎么落地,开源树不可见;
2. **RaNdaQpCreate 只有声明**,rs_nda.c 未实现 QP 直通(只到 CQ);
3. **仓内无框架层调用方**——Ra* NDA API 是导出给仓外 CANN 组件的,实际消费者(推测为 AICPU TS 传输路径)在闭源仓;
4. **NDR 能力位、NDA/NDR 缩写全称**:仓内无使用点/无展开,标注为未知;
5. 1825 NIC 固件内的 UB↔RoCE 帧转换:任何仓都不可见。
