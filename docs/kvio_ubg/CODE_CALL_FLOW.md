# KVIO UB-G 代码调用流程(调用栈级)

> 归档日期:2026-12-13。本文是 `MFLASHKV_VS_KVIO_UBG_PROTOCOL_ANALYSIS.md` 的**调用链专项**:
> 不画数据流,画"谁调用谁"。以 MiniMax 开源代码(MFlashKV HEAD `d9abc9d`)为基准把
> **NPU/GPU 算子侧**和 **umdk/用户态驱动侧**的调用栈逐层理清,再画我们自己的
> (`csrc/kvio_urma` + `benchmarks/ub_kvio_minimal/host_server.c`)。
> 所有调用点都标了 `文件:行`;mermaid 图在 GitHub 上直接渲染。

## 0. 术语:三个驱动侧的"面"

| 名字 | 是什么 | 在哪个仓库 |
|---|---|---|
| **umdk**(User-Mode Development Kit) | UB 用户态驱动套件,`<ub/umdk/urma/urma_api.h>` 的 `urma_*` API:context/jfc/jfr/jetty/tp 查询/import/unimport。CPU host 侧建 URMA 链路的手 | 随 CANN/UB 发布 |
| **HCCP / RA**(`RaCtx*` / `RaGet*`) | NPU 侧上下文与队列接口:`RaCtxInit` / `RaCtxQpCreate` / `RaCtxQpImport` / `RaGetTpInfoListAsync`。设备侧 jetty/QP/TP 的创建和导入 | 随 CANN 发布(`hccp_ctx.h` 等) |
| **DOCA GPUNETIO + verbs**(仅 CUDA 变体) | GPU 内联写 RDMA WQE 并直接敲网卡门铃:`doca_gpu_dev_verbs_*` | 随 DOCA/MLNX 发布 |
| **UBCORE / UDMA 内核** | 内核侧 export 段、TP 激活、token 表(`transport_urma.h` 的 `urma_region`) | MFlashKV `target/`(内核模块) |

三方的共同形状:**CPU host 建链**(umdk/HCCP/DOCA 对象)→ **加速器设备码手写/内联 WQE** →
**敲门铃** → **轮询 CQ**。差异在 WQE 是谁写的、门铃怎么敲、CQ 怎么轮。

### 0.1 两套传输的"远程"语义(先读这个,别再混淆)

MFlashKV 不是一套代码两种用法,是**两套互斥的传输**,远程语义完全不同:

| | **verbs / CUDA**(GPU) | **URMA / Ascend**(NPU) |
|---|---|---|
| 谁写 WQE | GPU warp 内联写 mlx5 verbs WQE | AIV 手写 16 字 UDMA WQE |
| 敲谁的门铃 | **本机 RoCEv2 NIC**(`doca_gpu_dev_verbs_submit`) | 本机 CPU URMA 设备的 UDMA 引擎(`st_dev`) |
| 跨机? | **是,跨主机**——RoCEv2 网络到 **SSD 主机** | **否,同主机**——"target 和 CPU URMA 设备必须在本机"(ascend.hpp 注释 / README.md) |
| 对端代码 | `target/transport_verbs.h`(内核 verbs target:QP/GID/MR/ib_post_send) | `target/transport_urma.h`(内核段导出:ubcore_register_seg) |
| 证据 | DESIGN.md:20 "RoCEv2 to a target on the SSD host";README.md:16 | target/README.md:19 "CPU URMA device that exports all target segments **on the Ascend host**" |

> 注意:即使跨机,GPU 也只敲**本地网卡**的门铃;真正跨网络的是**网卡对网卡**(RoCEv2 RC QP)。
> Ascend 变体的"远端段"是**同一台机器**上 CPU 侧导出的段,没有网卡、没有网络。

### 0.2 跨机流程图(verbs/CUDA 变体)

```mermaid
flowchart LR
    subgraph init["发起机 (GPU 主机)"]
        G["GPU warp<br/>构造 mlx5 verbs WQE<br/>(MLX5_OPCODE_RDMA_READ/WRITE)"]
        NIC1["本机 RoCEv2 NIC<br/>doca_gpu_dev_verbs_submit 敲门铃"]
    end
    subgraph net["RoCEv2 网络 (RC QP)"]
        N["跨主机: NIC 对 NIC"]
    end
    subgraph ssd["SSD 主机"]
        NIC2["RoCEv2 NIC"]
        VT["verbs target 内核模块<br/>transport_verbs.h<br/>QP/GID/MR/门铃转发"]
        NVME["NVMe 控制器"]
        SLOT["数据槽 (DRAM 或 HBM)<br/>MR 注册段"]
        SSD["SSD 介质"]
    end

    G -->|"① 内联写 WQE"| NIC1
    NIC1 -->|"② 敲本地网卡门铃"| N
    N -->|"③ RDMA_WRITE NVMe 命令 → 远端 SQ 段"| NIC2
    N -->|"④ RDMA_WRITE 门铃(4B, fence) → 远端 BAR 段"| NIC2
    NIC2 -->|"⑤ 命令投递"| VT
    VT -->|"⑥ 通知控制器消费"| NVME
    NVME -->|"⑦ DMA: 介质 → 数据槽"| SSD
    NVME -->|"⑧ DMA 完成 → 数据槽就绪"| SLOT
    NIC2 -. "⑨ RDMA_READ 数据槽 → GPU HBM (fetch_ready)" .-> N
    N -. "⑩ 完成 → 远端 CQ 段" .-> NIC1
```

```mermaid
sequenceDiagram
    autonumber
    participant G as GPU warp (发起机)
    participant N1 as 本机 RoCEv2 NIC
    participant N2 as SSD 主机 NIC
    participant V as verbs target 内核
    participant C as NVMe 控制器
    participant S as SSD 介质

    G->>G: prepare_sgl(): 构造 RDMA WQE<br/>(命令/门铃/数据三类)
    G->>N1: doca_gpu_dev_verbs_submit (敲网卡门铃)
    N1->>N2: RoCEv2 RC QP: RDMA_WRITE 命令 → 远端 SQ 段
    N1->>N2: RoCEv2 RC QP: RDMA_WRITE 门铃(4B, FENCE)
    N2->>V: 收包 → QP 完成
    V->>C: 门铃转发 → 控制器消费 SQ 命令
    C->>S: 介质 DMA → 数据槽 (SSD 主机 DRAM/HBM)
    C-->>V: 完成 → 写远端 CQ 段
    G->>N1: enqueue: RDMA_READ 远端 CQ 前缀
    G->>G: poll_one_cq_at / consume_cq (phase 校验)
    G->>N1: enqueue: RDMA_READ 数据槽 → GPU HBM (fetch_ready)
    G->>N1: RDMA_WRITE CQ 门铃 (整组退役)
```

对应的调用栈就是本文 **§1**(CUDA 侧 `batch_kernels.cu` → `rdma.cuh` → `doca_gpu_dev_verbs_*`)
和 **§1.3**(对端 `transport_verbs.h`:`ib_alloc_pd/ib_create_qp/rdma_resolve_ip/ib_post_send`)。
跨机图(真实图像):`figures/mflashkv_verbs_cross_host.png`。

### 0.3 三套拓扑一句话对照

| 传输 | 发起侧 | 数据槽在哪 | 跨机? | 数据跳数 |
|---|---|---|---|---|
| MFlashKV **verbs/CUDA**(hbm=0) | GPU warp(DOCA) | **SSD 主机** DRAM | ✅ 跨主机(RoCEv2) | 2(NVMe DMA→DRAM 槽→RDMA_READ→GPU) |
| MFlashKV **verbs/CUDA**(hbm=1) | GPU warp(DOCA) | **SSD 主机** GPU HBM(DMA-BUF) | ✅ 跨主机(RoCEv2) | 1(NVMe peer-DMA 直写 HBM) |
| MFlashKV **URMA/Ascend** | NPU AIV(UDMA) | **本机** CPU DRAM | ❌ 同主机 | 2(NVMe DMA→DRAM 槽→UDMA READ→HBM) |
| **KVIO UB-G**(我们) | NPU AIV(UDMA) | **ASU 主机** 远端段 | ✅ 跨主机(URMA 链路, §3) | 1(NPU/HBM→ASU 直通) |


---

## 1. MFlashKV CUDA 读路径(rdma 变体)

### 1.1 调用栈总览

```mermaid
flowchart TD
    subgraph user["用户侧 examples/cuda"]
        U["read.cc / common.hpp<br/>cuInit → cudaSetDevice → create stream"]
    end

    subgraph host["CPU host 侧 src/cuda/host.cc"]
        H1["IoContext 初始化<br/>cudaMalloc(4095 对齐) · cudaPointerGetAttributes<br/>ibv_reg_mr 注册 GPU 缓冲 · doca_verbs_qp 建 QP"]
        H2["submit_batches()<br/>batch_kernels.cu:68"]
        H3["finish_batches()<br/>batch_kernels.cu:77"]
    end

    subgraph dev["GPU 算子侧 (__global__)"]
        D1["issue<<<n,32>>> kernel<br/>batch_kernels.cu:7"]
        D2["finish<false|true><<<n,32>>> kernel<br/>batch_kernels.cu:24"]
        D3["submit_wave()<br/>batch.cuh:30<br/>校验 block_id · 算 WQEBB 预算"]
        D4["finish_wave&lt;Pipelined&gt;()<br/>batch.cuh:190<br/>CQ-first 完成循环"]
        D5["enqueue()/prepare_sgl()<br/>rdma.cuh:76 / :91<br/>GPU 内联写 verbs WQE"]
        D6["publish_nvme_sq()<br/>rdma.cuh:160<br/>SQ 写 + 读回排序 + fence 门铃"]
        D7["consume_cq()<br/>batch.cuh:94"]
        D8["fetch_ready()<br/>batch.cuh:148<br/>就绪位图分组取页"]
        D9["await_nic() → finish()<br/>batch.cuh:82 → rdma.cuh:136<br/>poll_one_cq 非阻塞轮询"]
    end

    subgraph nic["网卡 / 对端"]
        N["NIC 消费 WQE → 远端 NVMe 段"]
    end

    U --> H1
    U --> H2
    U --> H3
    H2 --> D1 --> D3
    D3 --> D5
    D3 --> D6
    H3 --> D2 --> D4
    D4 -->|"① 读远端 CQ 前缀"| D5 --> D9 --> D7
    D4 -->|"② 就绪即取"| D8 --> D5 --> D9
    D5 --> N
    D6 --> N
```

### 1.2 缩进式调用栈(读路径,`finish_wave<Pipelined>`)

```
examples/cuda/read.cc
└─ mflashkv::cuda::submit_batches()                      batch_kernels.cu:68
   └─ issue<<<n,32>>>()                                  batch_kernels.cu:7     (GPU)
      └─ detail::submit_wave()                           batch.cuh:30
         ├─ enqueue(数据, write)                          batch.cuh:52 → rdma.cuh:76
         │  └─ prepare() → doca_gpu_dev_verbs_wqe_prepare_* rdma.cuh:61/64
         ├─ 填 NVMe Command 到 staging                  batch.cuh:57-63
         └─ publish_nvme_sq()                            rdma.cuh:160
            ├─ enqueue(SQ 环, 命令) ×2                    rdma.cuh:162/165
            ├─ enqueue(读回最后一个槽, 排序)              rdma.cuh:169
            ├─ enqueue(SQDB, fence)                      rdma.cuh:171
            └─ ring() → doca_gpu_dev_verbs_submit()       rdma.cuh:85/70  (敲网卡门铃)
└─ mflashkv::cuda::finish_batches(policy=Pipelined)      batch_kernels.cu:77
   └─ finish<true><<<n,32>>>()                           batch_kernels.cu:24  (GPU)
      └─ detail::finish_wave<true>()                     batch.cuh:190
         loop 直到 wave.count 完成
            ├─ enqueue(读远端 CQ 前缀)                    batch.cuh:204/207
            ├─ ring() → submit_wqes()                    batch.cuh:229 → rdma.cuh:85
            ├─ await_nic() → finish()                    batch.cuh:82 → rdma.cuh:136
            │  └─ doca_gpu_dev_verbs_poll_one_cq_at()    rdma.cuh:143   (leader 非阻塞)
            ├─ consume_cq()                              batch.cuh:94   (phase/去重位图)
            └─ fetch_ready()                             batch.cuh:148
               loop 每就绪组(≤ kReadSge 页)
                  ├─ prepare_sgl() → enqueue(数据 READ)   batch.cuh:167 → rdma.cuh:76
                  ├─ ring()                              batch.cuh:176
                  └─ await_nic()                         batch.cuh:177
            end
         敲 CQ 门铃: enqueue(CQDB, ack)                  batch.cuh:243
```

要点(与代码对应):

- **GPU 算子侧写 WQE**:`prepare_sgl()` 在 GPU 上直接构造 `mlx5_wqe_ctrl_seg / raddr_seg / data_seg`(rdma.cuh:91-131),不用 CPU 参与。
- **预取核心在 `fetch_ready`**:CQ 完成只把 `seen[]` 位图置位 + 状态写 `Pending`;`fetch_ready` 扫描就绪前缀、按 WQEBB 预算分组发数据 READ(batch.cuh:148-185)——这就是"NVMe 完成节奏 ≠ 网卡传输节奏"的实现点。
- **完成只查一次**:`finish()` 用 `poll_one_cq_at` 在 DOCA 自己的消费者索引上非阻塞查一次,配合 `cq_update_dbrec` 写回(rdma.cuh:136-154),避免无界轮询。
- **门铃排序**:数据/命令 WQE 之后那条 `enqueue(SQDB, fence)` 带 `FENCE`,保证 NIC 先做完前面的 Read 再敲门铃(rdma.cuh:171-172)。

### 1.3 host 建链与内核 export(CUDA 侧)

```
CUDA host: host.cc
├─ 资源: cudaMalloc(GpuAllocation) · cudaPointerGetAttributes 校验  host.cc:95/113
├─ MR:  ibv_reg_mr / ibv_dereg_mr(释放时)                    host.cc:46-54
├─ QP:  doca_verbs_qp_attr_create → qp_modify(ERR 隔离)        host.cc:25-37
└─ 失败策略: 严重 cudaError → process_exit_required = kProcessExitRequired  host.cc:65-94

远端 export: target/(内核模块)
├─ target_ctl.c prepare-urma → ioctl(MFLASHKV_URMA_PREPARE)   target/target_ctl.c:65
└─ mflashkv_target.c: cmd==MFLASHKV_URMA_PREPARE              mflashkv_target.c:481
   └─ urma_prepare_ioctl()                                   transport_urma.h:107
      └─ urma_region() 导出 5 类段:                          transport_urma.h:30-84
         SQ(读写) · CQ(只读) · DATA 槽(读写) · SQDB/CQDB(各 4B,页对齐)
         → UBCORE/UDMA 内核 API(token_id/eid/extent 授权)
```

---

## 2. MFlashKV Ascend 读路径(UDMA 变体)

### 2.1 调用栈总览

```mermaid
flowchart TD
    subgraph user["用户侧 examples/ascend"]
        U["block_io.hpp transfer()<br/>:38<br/>ACL+ACLSHMEM 初始化 · 对称 HBM 分配"]
    end

    subgraph host["CPU host 侧 (umdk + HCCP)"]
        H1["open_link()<br/>link.cc:214"]
        H2["initialize_udma_link()<br/>urma_host.cc:8<br/>校验 wire endpoint · 填 DeviceLink 镜像"]
        H3["open_cpu()<br/>link.cc:55<br/>umdk: urma_get_device_by_name →<br/>urma_create_context → jfc/jfr/jetty"]
        H4["open_npu()<br/>link.cc:102<br/>HCCP: RaCtxInit → RaCtxCqCreate → RaCtxQpCreate"]
        H5["import_target()<br/>link.cc:146<br/>RaGetTpInfoListAsync + urma_get_tp_list + RaCtxQpImport"]
        H6["aclrtMemcpy(H2D 上传 DeviceLink)<br/>link.cc:239"]
    end

    subgraph dev["NPU 算子侧 (AIV, __aicore__)"]
        D1["submit_batches()<br/>queue_udma.cpp:137 → udma_submit_kernel:113"]
        D2["protocol::submit() → publish()<br/>queue_protocol.hpp:130 / :26"]
        D3["UdmaTransfers::write_sq / read_sq_word / ring<br/>queue_udma.cpp:99 / :102 / :108"]
        D4["prepare(): 手写 16 字 UDMA WQE<br/>queue_udma.cpp:16"]
        D5["submit_and_wait():<br/>st_dev 敲门铃 + CQ phase 轮询<br/>queue_udma.cpp:36"]
        D6["finish_batches()<br/>queue_udma.cpp:146 → udma_finish_kernel:121"]
        D7["protocol::finish() → retire()<br/>queue_protocol.hpp:147 / :66"]
        D8["read_cq() 读完成前缀<br/>queue_udma.cpp:105"]
        D9["read_pages(): 跳2 UDMA READ 数据槽→HBM<br/>queue_udma.cpp:79"]
    end

    U --> H1
    H1 --> H2
    H1 --> H3
    H1 --> H4
    H1 --> H5
    H1 --> H6
    H6 --> D1
    D1 --> D2 --> D3
    D3 --> D4 --> D5
    D6 --> D7 --> D8
    D8 --> D9
```

### 2.2 缩进式调用栈(读路径)

```
examples/ascend/read.cc → run_block_io()                    block_io.hpp:82
└─ transfer()                                               block_io.hpp:38
   ├─ open_link()                                           link.cc:214 (CPU)
   │  ├─ initialize_udma_link()                             urma_host.cc:8
   │  │  └─ 校验 wire endpoint(abi/depth/DRAM 槽/段尺寸/token) urma_host.cc:12-59
   │  ├─ find_source() → RaGetDevEidInfoNum/List              link.cc:30-53
   │  ├─ open_cpu()   [umdk 手]                             link.cc:55
   │  │  ├─ urma_get_device_by_name / urma_get_eid_list      link.cc:57/61
   │  │  ├─ urma_create_context()                            link.cc:74
   │  │  ├─ urma_create_jfc()  (CQ, depth 64)                link.cc:80
   │  │  ├─ urma_create_jfr()  (RQ, RM, max_sge 1)           link.cc:88
   │  │  └─ urma_create_jetty() (share_jfr, JFS depth 32)    link.cc:98
   │  ├─ open_npu()   [HCCP 手]                             link.cc:102
   │  │  ├─ RaCtxInit()        (NETWORK_OFFLINE, EID)        link.cc:111
   │  │  ├─ RaCtxCqCreate()    (NPU 私有 CQ, 用户态控制)     link.cc:117
   │  │  └─ RaCtxQpCreate()    (jetty, CONN_RM, 64B WQEBB)   link.cc:132
   │  ├─ import_target()                                     link.cc:146
   │  │  ├─ RaGetTpInfoListAsync → RaGetAsyncReqResult 轮询   link.cc:157-164 (NPU→CPU TP)
   │  │  ├─ urma_get_tp_list()  (CPU→NPU TP)                 link.cc:173
   │  │  └─ RaCtxQpImport()    (EXP import, 拿 tpn)          link.cc:193
   │  └─ aclrtMemcpy(H2D, DeviceLink 镜像)                   link.cc:239
   ├─ submit_batches(&batch, 1, stream, op)                  block_io.hpp:65
   │  └─ launch(udma_submit_kernel)  [AIV]                  queue_udma.cpp:137/113
   │     └─ protocol::submit() → publish()                  queue_protocol.hpp:130/26
   │        ├─ (写路径) xfer.write_page() 先搬数据           queue_udma.cpp:76
   │        ├─ xfer.write_sq(命令入远端 SQ 环)               queue_udma.cpp:99
   │        ├─ xfer.read_sq_word(读回排序)                   queue_udma.cpp:102
   │        └─ xfer.ring(true, &doorbell)                   queue_udma.cpp:108
   │           └─ prepare() 手写 16 字 WQE                  queue_udma.cpp:16
   │              └─ submit_and_wait()                      queue_udma.cpp:36
   │                 ├─ st_dev(head, sqdb)  敲 SQ 门铃       queue_udma.cpp:40
   │                 └─ dcci + CQ phase 位轮询(≤1e6 次)      queue_udma.cpp:44-54
   ├─ finish_batches(&batch, 1, stream)                      block_io.hpp:66
   │  └─ launch(udma_finish_kernel)  [AIV]                  queue_udma.cpp:146/121
   │     └─ protocol::finish() → retire()                   queue_protocol.hpp:147/66
   │        loop 直到 done==count
   │           ├─ xfer.read_cq(读 CQ 前缀, 单 phase)         queue_udma.cpp:105
   │           ├─ 校验 phase/qid/去重 → 收集就绪页槽          queue_protocol.hpp:81-103
   │           ├─ xfer.read_pages(跳2: UDMA READ 数据槽→HBM) queue_udma.cpp:79
   │           └─ xfer.ring(false, CQ 门铃) 整组退役          queue_protocol.hpp:119
   ├─ aclrtSynchronizeStream → close_link()                  block_io.hpp:67/68
   └─ close_link() → 逆序 teardown(见 §2.4)                 link.cc:249
```

### 2.3 两跳在调用链上的位置

- **跳1(NVMe 控制器 DMA 介质→DRAM 数据槽)**:调用链上**没有** MFlashKV 代码——控制器自己
  干活,发起方只做了 `write_sq(命令)` + `ring(SQDB)`(queue_udma.cpp:99/108)。
- **跳2(AIV UDMA READ 数据槽→NPU HBM)**:`retire()` 里对每个就绪页调用
  `xfer.read_pages()`(queue_udma.cpp:79),单页走 `transfer()`(59),整波批量走
  `prepare ×n → dcci_entire_cache → submit_and_wait → dcci_entire_cache`(85-97)。

### 2.4 teardown(无假 ACK 红线)

```
close_link()  link.cc:249
├─ process_exit_required? → 直接返回 kProcessExitRequired(-EOWNERDEAD)  link.cc:256
├─ RaCtxQpUnimport → RaCtxQpDestroy → RaCtxCqDestroy → RaCtxDeinit
│    任一步失败 → process_exit_required=true, 返回 kProcessExitRequired  link.cc:261-267
└─ umdk: urma_delete_jetty → urma_delete_jfr → urma_delete_jfc → urma_delete_context
                                                              link.cc:269-270
```

---

## 3. KVIO UB-G(我们)读路径

### 3.1 总览

```mermaid
flowchart TD
    subgraph py["Python 侧"]
        P["kvio_urma.py<br/>torch extension: ubc_kv_ops.py"]
    end
    subgraph c["C API 边界 csrc/kvio_urma/runtime.cpp"]
        C1["kvio_urma_create_wire (phase 1)<br/>:698"]
        C2["kvio_urma_local_eid<br/>:745"]
        C3["kvio_urma_attach_wire (phase 2)<br/>:727"]
        C4["kvio_urma_bind<br/>:766"]
        C5["kvio_urma_submit<br/>:802"]
        C6["kvio_urma_gather / fused<br/>:935 / :1019"]
    end
    subgraph wire["控制面 wire (TCP 33333)"]
        W["HELLO 1 → NDESC → DESC → IMPORT<br/>→ TEARDOWN → TD_ACK"]
    end
    subgraph srv["server: benchmarks/ub_kvio_minimal/host_server.c"]
        S1["serve_line 命令梯<br/>:2405"]
        S2["lookup_tp() → urma_get_tp_list<br/>:1711 / :1766"]
        S3["urma_import_jetty_ex (reciprocal IMPORT)<br/>:2671"]
        S4["peer_detach → TD_ACK<br/>:2354 / :2443"]
    end
    subgraph dev["NPU 算子侧 (AIV)"]
        D1["kvio_urma_transfer_v5 / kvio_urma_finish_v5"]
        D2["kvio_urma_gather_v2 / kvio_urma_finish_gather_v2"]
        D3["dsa_kv_gather_urma_v2 / _wait_v2 / _finish_v2<br/>urma_transport.h:230/252/264"]
    end

    P --> C1 --> W
    W --> S1 --> S2
    S1 --> S3
    C1 -. "jetty EID" .-> C2 --> W
    W -. "DESC 答复" .-> C3
    C3 --> C4 --> C5 --> D1
    C5 --> D2
    C5 --> D3
    C6 --> D2
    C6 --> D3
    S1 --> S4
```

### 3.2 建链:两阶段 wire bootstrap(调用栈)

```
kvio_urma.py → binding.cpp
├─ phase 1: kvio_urma_create_wire(device, name, transport, lanes, window, regions)  runtime.cpp:698
│  └─ NativeContext::open_local()                                      runtime.cpp:609
│     ├─ resolve: aclrtGetDevice → aclrtGetPhyDevIdByLogicDevId → aclrtGetDeviceInfo(VECTOR_CORE_NUM)
│     ├─ initialize_context():                                          runtime.cpp:171
│     │  ├─ RaGetDevEidInfoNum/List (EID 候选, KVIO_EID_SELECT 可选)     runtime.cpp:181-184
│     │  ├─ RaCtxInit()                                                 runtime.cpp:226
│     │  └─ RaCtxTokenIdAlloc()                                         runtime.cpp:228
│     ├─ create_queues():                                               runtime.cpp:252
│     │  ├─ RaCtxCqCreate() ×2 (scq+rcq, depth 16384)                  runtime.cpp:277/280
│     │  └─ RaCtxQpCreate() (jetty, CONN_RM, token=4242, RTP/CTP 优先级) runtime.cpp:285
│     │     └─ 捕获 jetty EID/uasid/id (来自 QpKey)                     runtime.cpp:293-298
│     └─ register_regions(): RaCtxLmemRegister(plain-text token 4242)   runtime.cpp:496/514
├─ kvio_urma_local_eid() → 报 EID 给 server                          runtime.cpp:745
├─ (wire) HELLO 1 → TRANSPORT → NDESC <eid>                          host_server.c:2466/2487/2497
│  └─ server: lookup_tp() → urma_get_tp_list(RTP, 缓存 4 条上限)        host_server.c:1711/1766
│  └─ server: 回 DESC(段 key/qp key/remote 地址/peer_tp_handle)
├─ phase 2: kvio_urma_attach_wire(desc_line)                          runtime.cpp:727
│  └─ NativeContext::open_wire()                                       runtime.cpp:641
│     ├─ resolve_transport() 校验与 phase 1 一致                        runtime.cpp:647
│     ├─ import_peer():                                                runtime.cpp:397
│     │  ├─ (RTP) lookup_local_tp(): RaGetTpInfoListAsync 轮询         runtime.cpp:313/355
│     │  ├─ RaCtxQpImport(EXP import, 双向 tp_handle, PSN 0/0)         runtime.cpp:425
│     │  │  └─ peer_tpn = out.ub.tpn (0 → 拒绝"未激活")                runtime.cpp:426-428
│     │  └─ RaCtxRmemImport(远端段, token NONE 校验)                   runtime.cpp:469
│     ├─ upload_metadata(): Queue 表 + Region 表 H2D                   runtime.cpp:531
│     ├─ load_kernel(): rtDevBinaryRegister + rtFunctionRegister       runtime.cpp:546-559
│     └─ Params 刷新到 args[0/1](read=0/1 两套)                        runtime.cpp:657-663
│
│  (server 侧同时):                                                 host_server.c:2623
│     IMPORT <eid> <uasid> <id> <token> <client_tp>
│     └─ urma_import_jetty_ex(reciprocal, EXP cfg)                    host_server.c:2671
├─ kvio_urma_bind(pointers[8]) → Params 上传(两套 read 快照)            runtime.cpp:766
└─ 数据面: kvio_urma_submit(stream, read)                             runtime.cpp:802
   ├─ rtKernelLaunch(&transfer_stub, lanes, args)                     runtime.cpp:846
   └─ rtKernelLaunch(&finish_stub, 1, args)                           runtime.cpp:848
```

### 3.3 数据面设备码(三档)

| 档位 | host 调用(runtime.cpp) | 设备内核 | 干什么 |
|---|---|---|---|
| 基本 | `kvio_urma_submit` :802 | `kvio_urma_transfer_v5`(lanes)+ `kvio_urma_finish_v5`(1) | 整窗口 gather + 独立 wait |
| gather | `kvio_urma_gather` :935 | `kvio_urma_gather_v2`(lanes)+ `kvio_urma_finish_gather_v2`(1) | 逻辑 gather(键值分离) |
| fused | `kvio_urma_fused` :1019 | `dsa_kv_gather_urma_v2`(lanes)→ `_wait_v2`(lanes)→ `_finish_v2`(1) | 融合 KV gather + checkpoint wait |

fused 内核内部调用栈(`csrc/attention/dsa_kv_gather/op_kernel/urma_transport.h`):

```
dsa_kv_gather_urma_v2()                 urma_transport.h:230
└─ GatherKernel::Read() → Prepare()     urma_transport.h:88/97
   └─ 组装 WQE(wire.hpp: word[0..15])   wire.hpp:43-53
      └─ st_dev(produced & 0xffffff, q->sq_db)    urma_transport.h:198  (敲 SQ 门铃)
dsa_kv_gather_urma_wait_v2()            urma_transport.h:252
└─ WaitGatherQueue()                    urma_transport.h:13
   └─ retire_checkpoint(cqe, sequence, retired)    urma_transport.h:42
      └─ st_dev(consumer, q->cq_db)     urma_transport.h:58   (敲 CQ 门铃)
dsa_kv_gather_urma_finish_v2()          urma_transport.h:264
└─ Drain() → Save()                     urma_transport.h:161/203
```

要点:

- **数据面一跳**:设备码只写 WQE + 敲门铃,数据直接单边 READ 远端段,全程无本地 DRAM 中转、
  CPU 零参与。与 MFlashKV Ascend 的 `retire()` 里 `read_pages` 形成对比(§2.3 两跳)。
- **窗口与 checkpoint**:`Params::completion_interval/max_inflight`(transport.hpp:38)控制
  checkpoint 密度,`wait_v2` 独立内核只等 checkpoint 前缀,`finish_v2` 收尾。
- **错误族**:设备码粘滞 `kQueueError`(transport.hpp:18),失败批次不下发、ready 下毒;
  wire 层错误码族为配置/窗口/卡死/序号/远端错。

### 3.4 teardown(协作拆链)

```
client: quiesce(本地排空可证明) → TEARDOWN         native_backend_e2e.py:314/328
server: peer_detach()                             host_server.c:2354
        ├─ drain_jfc(0) 非阻塞收一把已完成 CQE
        ├─ (unimport 路径) urma_unimport_jetty
        └─ tp_cache_invalidate() → 回 TD_ACK      host_server.c:2443
client: 收到 TD_ACK 才 aiv_destroy 自己的 TP 对     native_backend_e2e.py:336
        └─ kvio_urma_close() → NativeContext::close() 逆序销毁        runtime.cpp:110/977
           aclrtSynchronizeDevice → RaCtxQpDestroy → RmemUnimport →
           QpUnimport → CqDestroy → rtDevBinaryUnRegister →
           aclrtFree ×2 → RaCtxTokenIdFree → RaCtxDeinit → RaDeinit → TsdProcessClose
```

红线(与 MFlashKV `kProcessExitRequired` 同源):
- 收到 ACK 才销毁;server 只在 **HELLO 1 协商过**的连接上执行 detach(`ERR NOTNEG` 拒绝,host_server.c:2435);
- detach 失败回 `ERR DETACH` 而不是假 ACK(host_server.c:2444);
- `conn_drop`(TCP 断)永不 unimport——泄漏也不猜时序(host_server.c:2429-2431)。

---

## 4. 三方对照表

| 层 | MFlashKV **CUDA** | MFlashKV **Ascend** | **KVIO UB-G**(我们) |
|---|---|---|---|
| 用户 API | `mflashkv::cuda::submit/finish_batches` | `mflashkv::ascend::open_link/submit/finish_batches` | `kvio_urma.py` → C API(`runtime.cpp`) |
| host 建链手 | DOCA verbs + `ibv_reg_mr` | **umdk** `urma_create_*` + HCCP `RaCtx*` | HCCP `RaCtx*` + `RaCtxRmemImport` |
| TP 查询 | (RDMA 路,无 TP) | `RaGetTpInfoListAsync` + `urma_get_tp_list` | `RaGetTpInfoListAsync`(async 轮询)+ server `urma_get_tp_list` |
| import | `doca_verbs` QP modify | `RaCtxQpImport`(EXP) | `RaCtxQpImport`(EXP, 双向 TP)+ reciprocal server import |
| WQE 谁写 | GPU 内联(DOCA GPUNETIO) | **AIV 手写** 16 字(`queue_udma.cpp:16`) | **AIV 手写**(`wire.hpp:43`) |
| 敲 SQ 门铃 | `doca_gpu_dev_verbs_submit` | `st_dev(head, sqdb)` | `st_dev(produced, sq_db)` |
| 完成轮询 | `poll_one_cq_at`(leader 1 次) | CQ phase 位轮询(≤1e6) | `retire_checkpoint`(wait 内核) |
| 预取 | `fetch_ready` 就绪位图分批(CQ-first) | 整波 `read_pages` 批量 | 整窗口 gather + 独立 wait checkpoint |
| 数据跳数 | 1(直接 NIC→GPU,无 DRAM) | **2**(NVMe DMA→DRAM→UDMA READ→HBM) | **1**(NPU/HBM→URMA→ASU 段) |
| 拆链 | QP 隔离 + `kProcessExitRequired` | `kProcessExitRequired`(HCCP 失败保活) | 协作 `HELLO 1→TEARDOWN→TD_ACK`,失败不假 ACK |

## 5. 代码位置速查

| 事实 | 位置 |
|---|---|
| CUDA submit 内核 | `MFlashKV/src/cuda/batch_kernels.cu:7` |
| CUDA 预取 `fetch_ready` | `MFlashKV/src/cuda/batch.cuh:148` |
| CUDA 完成 `finish_wave<Pipelined>` | `MFlashKV/src/cuda/batch.cuh:190` |
| CUDA 门铃/轮询 | `MFlashKV/src/cuda/rdma.cuh:70/136` |
| Ascend umdk 建链 | `MFlashKV/src/ascend/link.cc:55` |
| Ascend UDMA WQE 手写 | `MFlashKV/src/ascend/queue_udma.cpp:16` |
| Ascend 两跳第 2 跳 | `MFlashKV/src/ascend/queue_udma.cpp:79` (`read_pages`) |
| Ascend teardown 红线 | `MFlashKV/src/ascend/link.cc:249` |
| 内核 export 段 | `MFlashKV/target/transport_urma.h:30/107` |
| 我们的 C API 边界 | `csrc/kvio_urma/runtime.cpp:673-1073` |
| 我们的建链 phase1/2 | `csrc/kvio_urma/runtime.cpp:698/727` |
| 我们的 WQE 布局 | `csrc/kvio_urma/wire.hpp:43` |
| 我们的 fused 三内核 | `csrc/attention/dsa_kv_gather/op_kernel/urma_transport.h:230/252/264` |
| server 命令梯 | `benchmarks/ub_kvio_minimal/host_server.c:2405` |
| server IMPORT / TD_ACK | `benchmarks/ub_kvio_minimal/host_server.c:2623 / 2443` |
| wire bootstrap 客户端顺序 | `benchmarks/npu_urma_minimal/native_backend_e2e.py:210-336` |
