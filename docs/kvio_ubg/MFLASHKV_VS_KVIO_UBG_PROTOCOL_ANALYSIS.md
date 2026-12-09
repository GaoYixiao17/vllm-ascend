# MFlashKV(AIV→NVMe)与 KVIO UB-G 协议栈流程对照分析

> 分析日期:2026-12-13。分析对象:
> - **外部参照**:MiniMax-AI/MFlashKV,HEAD `d9abc9d`(2026-12-06 "update ascend v2"),
>   本地克隆 `D:\code\nids-blue\MFlashKV`。Ascend 侧数据面 = **AIV 直接驱动 UDMA 队列**,
>   对端为 Linux 内核模块接管的本机 NVMe 控制器(把 SQ/CQ/BAR 门铃注册成 URMA 段)。
> - **我方**:vllm-ascend KVIO UB-G B 栈(`csrc/kvio_urma/` + `csrc/attention/dsa_kv_gather/`),
>   数据面 = **AIV 手写 WQE 单边读写远端注册段**,对端为跨主机 host_server 守护进程。
>
> 两张协议栈流程图(代码流程级):MFlashKV 见 §2,我方见 §3;预取/overlap 专项分析
> 见 §4。真实图像版见 `figures/`(SVG 矢量版,浏览器/GitHub 直接渲染;PNG 位图版同目录,
> 由 `figures/draw_png.py` 用 PIL 生成,仓库内可直接预览):
>
> - [`figures/mflashkv_ascend_stack.svg`](figures/mflashkv_ascend_stack.svg) / [`.png`](figures/mflashkv_ascend_stack.png)
> - [`figures/kvio_ubg_stack.svg`](figures/kvio_ubg_stack.svg) / [`.png`](figures/kvio_ubg_stack.png)
> - [`figures/mflashkv_prefetch_overlap.svg`](figures/mflashkv_prefetch_overlap.svg) / [`.png`](figures/mflashkv_prefetch_overlap.png)

---

## 1. 一句话定位

两家实现了**同一个原语**:让 AIV(向量核)在设备码里手写 UDMA WQE、用 `st_dev`
自己敲 SQ 门铃、自己轮询 CQ,把"传输驱动"整体搬进算子内核。差别在对端:

| | MFlashKV Ascend | KVIO UB-G B 栈 |
|---|---|---|
| 对端对象 | **NVMe 控制器**(SQ/CQ/门铃都是 URMA 段) | **KV 缓冲区 + host_server**(TCP/RaSocket 控制面) |
| 部署 | 同主机(NPU+CPU 一台,SSD 挂 CPU) | 跨主机(NPU ↔ ASU4 server) |
| 传输模式 | CTP(显式 tpHandle↔peerTpHandle 配对导入) | RM+RTP(`get_tp_list` 每查询分配) |
| AIV 里跑的是什么 | **NVMe 协议本身**(填充命令、查 phase 位、翻门铃) | **KV gather 语义**(平面映射、checkpoint 完成) |

---

## 2. MFlashKV Ascend 协议栈流程

### 2.1 分层总览

```mermaid
flowchart TB
    subgraph AIV["AIV 设备侧 (Ascend 950, bisheng 编译)"]
        K1["udma_submit_kernel<br/>protocol::submit → publish<br/>(queue_protocol.hpp:130-144 / 25-63)"]
        K2["udma_finish_kernel<br/>protocol::finish → retire<br/>(queue_protocol.hpp:147-160 / 66-127)"]
        T["UdmaTransfers (queue_udma.cpp:11-111)<br/>手写 64B WQE · st_dev 敲门铃 · 轮询 CQE · dcci 管缓存"]
    end
    subgraph HOST["CPU 用户态 (ACLSHMEM 双 rank)"]
        L["open_link (link.cc:214-247)<br/>open_cpu → open_npu → import_target<br/>生成 DeviceLink 图像上传设备"]
    end
    subgraph KERNEL["SSD 主机 Linux 内核"]
        M["mflashkv_target.ko<br/>接管 NVMe 控制器 (mflashkv_target.c)<br/>建 I/O 队列对,注册 URMA 段 (transport_urma.h)"]
        NVME["NVMe 控制器<br/>SQ · CQ · BAR 门铃 · 数据槽"]
    end
    EP["endpoint 文件 (ioctl PREPARE 导出)<br/>mflashkv_urma_endpoint<br/>nvme 几何 + 5~N 个段描述<br/>(eid/va/len/attr/token_id/token/addr)"]
    L -- "文件拷贝/bootstrap" --> EP
    EP -- "initialize_udma_link 校验 + 装载<br/>(urma_host.cc:8-61)" --> K1
    K1 -- "AIV: WQE→UDMA→单边写/读" --> M
    K2 -- "AIV: 轮询 CQ phase 位,收尾波" --> M
    M -- "门铃/命令/数据 (BAR + DRAM)" --> NVME
    M -- "注册: ubcore_register_seg<br/>token=随机 capability<br/>CQ 只读 (transport_urma.h:39/43)" --> KERNEL
```

### 2.2 启动/建链流程(代码级)

```mermaid
sequenceDiagram
    participant SS as SSD 主机 shell
    participant TM as target_ctl
    participant KO as mflashkv_target.ko
    participant NV as NVMe 控制器
    participant NPU as NPU 侧 (AIV + host)
    SS->>KO: insmod bdfs=.. urma_eid=.. queue_count=1 queue_depth=256
    KO->>NV: 解绑原生 nvme 驱动,接管控制器,建 I/O 队列对
    SS->>TM: target_ctl prepare-urma 0 1 ENDPOINT
    TM->>KO: ioctl MFLASHKV_URMA_PREPARE
    KO->>KO: transport_prepare (transport_urma.h:49-87)<br/>ubcore_register_seg × (SQ/CQ/SQDB/CQDB/DATA)
    KO-->>TM: 回填 mflashkv_urma_endpoint (含每段 token)
    TM-->>SS: ENDPOINT 文件 (含密钥,私密目录)
    Note over SS,NPU: 文件拷贝(手动) — 无版本协商/活握手
    NPU->>NPU: open_link (link.cc:214)<br/>open_cpu: urma ctx/jfc/jfr/jetty (CTP)
    NPU->>NPU: open_npu: RaCtxInit/CqCreate/QpCreate (CONN_RM, JETTY_MODE_USER_CTL_NORMAL)
    NPU->>NPU: import_target (link.cc:146-197)<br/>RaGetTpInfoListAsync(CTP) + urma_get_tp_list(CTP)<br/>RaCtxQpImport(显式 tpHandle+peerTpHandle) → tpn
    NPU->>NPU: initialize_udma_link 校验 wire(ABI/depth/qid/对齐)<br/>端点图像 aclrtMemcpy H2D
    NPU->>KO: (数据面就绪,无 CPU 参与)
```

### 2.3 每笔 I/O 的设备侧数据流(publish / retire)

```mermaid
sequenceDiagram
    participant AIV as AIV (udma_submit_kernel)
    participant SQ as 本端 UDMA SQ (NPU GM)
    participant UD as UDMA 引擎 (HCCP)
    participant RS as 远端 URMA 段 (NVMe SQ/CQ/门铃/数据槽)
    AIV->>AIV: 填 nvme::Command 到 staging<br/>fill_rw(cid/nsid/slot_dma/first_block+lba) (queue_protocol.hpp:31-37)
    AIV->>AIV: 写操作先传 payload 页<br/>xfer.write_page (queue_protocol.hpp:38-45)
    AIV->>SQ: prepare(): 64B WQE 8 字<br/>dw0=flags, dw1=op(3写/6读), dw2=tpn, tid, eid, token, 远端地址, 长度, 本地地址 (queue_udma.cpp:16-33)
    AIV->>SQ: dcci 清 WQE/载荷 cacheline<br/>st_dev(produced) 敲 SQ 门铃 (queue_udma.cpp:64-66, 40)
    UD->>RS: 按 WQE 单边 DMA 写 SQ 命令环<br/>再读回 SQ 尾字排序 (queue_protocol.hpp:49-51)
    UD->>RS: 写 NVMe BAR 门铃 (xfer.ring, 4B 逻辑子区域)
    Note over UD,RS: NVMe 控制器消费命令 → 数据进出数据槽
    AIV->>AIV: 轮询本端 CQ: (word>>2)&1 == 相位 (queue_udma.cpp:44-47)<br/>最后一个 WQE 才带 completion(1<<5)
    AIV->>AIV: 成功 → 推进 tail,敲 CQ 门铃,整组退役
    Note over AIV: 失败 → l->fault=1 粘滞,后续 submit 直接 TransportError (queue_protocol.hpp:119-126)
```

### 2.4 完成侧(retire):NVMe 协议语义在 AIV 内实现

`protocol::retire`(queue_protocol.hpp:66-127)是**最像"把 NVMe 驱动写进算子"**的部分:

1. 读 CQ 连续前缀(到 wrap 为止,保证同一 phase)——`read_cq`;
2. 逐条校验:**phase 位**、`sq_id==qid`、`sq_head<depth`、**CID→slot 去重位图**(防乱序/伪造);
3. 出错 → 透传 NVMe sct/sc 到 IoStatus;读操作 → 收集 ready slot 的页;
4. `read_pages` 批量把已就绪数据槽拉回本地;
5. 头部推进到 depth 即 `phase ^= 1`(NVMe 相位翻转);
6. 全部完成才敲 CQ 门铃;`done != count` → fault。

### 2.5 数据面是"两跳",不是直通(读路径)

**默认 DRAM-backed 形态下,一笔读是两跳,但 CPU 全程零参与**(`figures/mflashkv_ascend_stack.svg` 底部两跳条):

```
跳1  NVMe 控制器 --(自己的 DMA)--> CPU DRAM 数据槽 (URMA_DATA 段, transport_urma.h:70-74 注册)
跳2  AIV --(UDMA WQE 单边 READ, read_pages queue_udma.cpp:79-98)--> NPU HBM (请求本地地址)
```

- 第一跳:NVMe 控制器 DMA 写 DRAM 数据槽——**控制器自己的 DMA 引擎**,与 CPU/网络无关;
- 第二跳:AIV 发 UDMA 单边读,把 ready 槽批量拉回 NPU——**AIV 自己敲门铃自己搬,CPU 不代理**;
- 数据槽是"中转站":NVMe DMA 写进来,AIV 读走,二者节奏由 CQ 完成位解耦(§4)。

**HBM 变体才是直通**:`target_hbm.c` 用 `cuMemGetHandleForAddressRange` 把 GPU 显存 export 成 DMA-BUF 交给内核模块(`hbm=1`),数据槽直接落在 GPU HBM,NVMe 控制器 DMA 直达——单跳。但该变体挂在 verbs/CUDA 侧(README §"Verbs target with HBM"),**Ascend 侧目前只有 DRAM-backed 两跳路径**。

---

## 3. KVIO UB-G B 栈协议栈流程

### 3.1 分层总览

```mermaid
flowchart TB
    subgraph NPU["NPU 侧 (AIV_ONLY 融合内核)"]
        G["dsa_kv_gather_urma_v2 (urma_transport.h:230-251)<br/>UrmaGather: 平面映射 → 组 WQE → Drain 发布"]
        W["dsa_kv_gather_urma_wait_v2 (:252-261)<br/>WaitGatherQueue: 轮询 CQ + checkpoint 核对"]
        F["dsa_kv_gather_urma_finish_v2 (:264-290)<br/>汇拢 lanes 错误 → latch/ready 下毒"]
        Q["本端队列 Queue (async_queue.hpp)<br/>SQ/CQ/门铃 + reserved[kPendingCq/kSqRetired/kQueueError]<br/>checkpoint 语义 (retire_checkpoint)"]
    end
    subgraph HOST2["NPU 侧 CPU (runtime.cpp)"]
        R["NativeContext (runtime.cpp:66-170)<br/>RaCtx 初始化 · 建 jetty/队列 · import<br/>TP 查询 · 双路径 detach (UMC_DETACH_POLICY)"]
    end
    subgraph SERVER["远端 ASU4 (host_server)"]
        HS["host_server.c<br/>HELLO/NDESC/DESC/IMPORT/TEARDOWN 控制面<br/>注册段 · TP 缓存 · yaml 导出 · P-image 快照"]
    end
    R -- "TCP/RaSocket 控制面 (bootstrap)" --> HS
    HS -- "DESC 行: eid/jetty/qp_key/mem_key/addr/cap/tp_handle<br/>(send_desc host_server.c:2232-2258)" --> R
    G -- "AIV: 16 字 WQE 批量读 (kMaxWindow 窗口)" --> Q
    W --> Q
    Q -- "st_dev 门铃 → UDMA → 单边 READ 远端段" --> HS
    F -- "错误传播: ready 张量 -1/0 下毒 (urma_transport.h:277-289)" --> G
```

### 3.2 建链/握手流程(代码级)

```mermaid
sequenceDiagram
    participant C as NPU client (e2e)
    participant S as host_server (ASU4)
    C->>S: HELLO 1 (版本协商,混部署保护)
    S-->>C: OK 1
    C->>S: NDESC <client-EID> (自报地址)
    S->>S: lookup_tp: urma_get_tp_list (RM+RTP,每查询新 TP)<br/>TP 缓存按 EID 对复用 (host_server.c:2463-2464)
    S-->>C: DESC <eid> <jetty_id> <qp_key> <mem_key> <addr> <cap> <tp_handle><br/>(send_desc host_server.c:2232-2258)
    C->>C: runtime.cpp: 解析 DESC,<br/>建本端 jetty → IMPORT(显式 TP) → 数据面
    C->>C: AIV 融合内核: gather/wait/finish 三段<br/>(stream 依赖 join 全部 AIV,无全局自旋)
    C->>S: TEARDOWN (协作拆链,TD_ACK 排序保证)
    S-->>C: TD_ACK / ERR DETACH (双路径语义,host_server.c:2374-2396)
    C->>C: 收到 ACK 后才销毁 TP 对 (红线)
```

### 3.3 单次 gather 的设备侧数据流

```mermaid
sequenceDiagram
    participant A as AIV (UrmaGather)
    participant Q as 本端 Queue (GM)
    participant U as UDMA 引擎
    participant R as 远端注册段 (host_server)
    A->>A: Init: 校验 f/cqPending/retired (urma_transport.h:68-82)
    A->>A: Prepare: make_gather_plane (key/value 平面)<br/>惰性: 全命中不碰 SQ (urma_transport.h:95-96, 97-125)
    A->>A: Plane: 逐 slot 组 16 字 WQE<br/>prototype 静态字一次初始化,动态字每次覆盖 (:126-157)
    A->>Q: Drain: 窗口满 → DataCopy WQE 到 SQ<br/>checkpoint 位按 completion_interval 置 (1u<<21/1u<<19) (:178-183)
    A->>Q: st_dev(produced) 敲 SQ 门铃 (:198)
    Q->>U: 单边 READ 远端 (fenced,有序)
    U->>R: 读远端 K/V 平面 (跨主机 URMA)
    A->>A: 容量压力 → WaitGatherQueue 提前收尾 (:166-177)
    A->>A: 结尾 Drain → Save 序列/挂起计数 (q->sequence 持久)
    W->>Q: wait 内核: 轮询 CQ,complete() 14 位序号<br/>retire_checkpoint 核对 (async_queue.hpp:13-19)
    W->>Q: idle 超 100000 → error=-55;fatal → -56/-0x10000+status (:44-57)
    F->>F: finish 内核: 遍历 lanes,合并错误<br/>→ latch/error/ready 下毒 (urma_transport.h:264-290)
```

---

## 4. 预取与 overlap 专项分析(MFlashKV)

### 4.1 波次调度(submit/finish 两段式)—— 与我们的同构点

```mermaid
sequenceDiagram
    participant H as host (CUDA Graph / Ascend stream)
    participant S as submit 内核
    participant D as 数据面 (SSD/远端)
    participant F as finish 内核
    H->>S: submit_batches (只发第一波 wave,count 设备侧可改)
    S->>D: publish(wave): 命令+载荷+门铃<br/>其余请求标记 NotCompleted (queue_protocol.hpp:140-144)
    Note over D: SSD 处理第一波期间,图里独立工作并行跑
    H->>F: finish_batches
    F->>D: retire(第一波) → 完成后 publish 补波<br/>(finish 循环 queue_protocol.hpp:150-158)
    F-->>H: 全部完成,应用检查 IoStatus
    Note over H,F: 波次调度完全在设备侧;更新 count 可重放同一图
```

**同构对照**:我们的 `dsa_kv_gather_urma_v2`(gather)→ `wait_v2`(收尾)→ `finish_v2`(汇错)
就是同款三阶段;差别是我们把"波次"做成**可配 checkpoint 间隔 + kMaxWindow 滑窗**,
他们固定"第一波 = 一个 depth 窗口,finish 里补波"。他们无独立 wait 内核,
finish 自己 absorb;我们把 CQ 消费拆到 wait 内核,让 gather 内核的容量压力检查
(`produced - retired + pending > max_inflight`,urma_transport.h:166)更精确。

### 4.2 CUDA 侧的真正 overlap 工程:CQ-first + ready 位图分组取页

`finish_wave<true>`(batch.cuh:189-249)是预取优化的核心,分层画:

```mermaid
flowchart TB
    A["finish_wave&lt;Pipelined&gt; (batch.cuh:189)"]
    A --> B["enqueue: 先读远端 CQ 前缀 (cq_only 模式)<br/>batch.cuh:203-209"]
    B --> C["consume_cq: warp 并行校验 phase/qid/去重<br/>产出 ready 位图 + 错误 (batch.cuh:94-140)"]
    C --> D{"pipelined && read?"}
    D -- 是 --> E["fetch_ready: 按 ready 位图<br/>把已完成的连续组,<br/>凑 WQEBB 预算立即发数据 READ<br/>(batch.cuh:148-185)"]
    D -- 否 --> F["scatter_pages: 等整波完成再取页<br/>(batch.cuh:210-226)"]
    E --> G["ring → await_nic<br/>下一个 CQ 前缀循环"]
    F --> G
    G --> B
```

**overlap 的三层含义**:

1. **SSD ↔ 网络流水**:读 CQ 只确认"NVMe 完成了几条",数据页**不等全部完成**——
   `fetch_ready` 扫描 ready 位图,把**已就绪的连续块**按 `kReadSge` 分组、
   按 WQEBB 预算(`room - sq_pending_blocks`)立即发出去(batch.cuh:155-170);
   未就绪的留在原地,下一轮 CQ 前缀再取。→ **NVMe 完成节奏与网卡传输节奏解耦**。
2. **写路径合并**:连续地址 + 同 lkey 的写合并成单个大块 enqueue
   (`contiguous` 检测,batch.cuh:33-52),减少 scatter 开销。
3. **时间预算**:每个 wave 带 `deadline_ns`,`await_nic` 用 `bcast` 广播时钟,
   超时转 TransportError——**overlap 有界**,不无限等。

**Ascend 侧对应物**:AIV 端没有 fetch_ready 的"部分就绪即取"——`read_pages`
把本波 ready 槽**一次性批量拉回**(queue_udma.cpp:79-98),粒度是"整波 CQ 前缀"
而非"逐请求 ready"。CUDA 侧更细,是因为 RoCE 每条 SGL 有独立本地地址/lkey,
warp 可以按槽自由组合;AIV/UDMA 的 WQE 每笔一个本地地址,批量是更自然的形状。
→ **结论:预取思想同源(先 CQ 后数据、按就绪度分批),实现粒度随传输能力不同**。

### 4.3 与我们 B 栈的对应

| MFlashKV 预取/overlap | 我们的对应 |
|---|---|
| CQ-first 消费(finish_wave) | wait 内核 CQ 轮询 + checkpoint 核对(urma_transport.h:13-64) |
| fetch_ready 部分就绪即取页 | **无对应**——我们是整窗口 gather;若远端 K/V 平面存在"慢页",可借鉴"按槽就绪分批读" |
| wave deadline 有界等待 | idle 上限 100000 → -55(同型) |
| 写合并(contiguous) | 我们无写路径(只读 gather);A 栈写侧可借鉴 |
| 设备侧 count 可改 → 图重放 | 我们 params 每次启动重填,wqe 模板惰性复用 |

**可落地建议(对我方)**:
1. 若未来做"远端平面稀疏命中",把 wait 内核的 CQ 消费从"整窗口 checkpoint"
   改成"就绪前缀位图 + 分批回读",与 CUDA fetch_ready 同构;
2. `dcci` 纪律:批量多段读前后 `dcci_entire_cache`(MFlashKV queue_udma.cpp:93-96),
   可对冲我们 -55 静默丢族的缓存成分;
3. 每段最小权限:CQ 只读(transport_urma.h:43),我们注册整缓冲 RW 可收紧。

---

## 5. 关键差异总结表

| 维度 | MFlashKV Ascend | KVIO UB-G |
|---|---|---|
| 传输 | CTP 显式配对导入(link.cc:146-197) | RM+RTP 每查询新 TP(配额/泄漏/双路径族) |
| 对端 | 内核模块接管 NVMe(同主机) | 用户态 daemon(跨主机) |
| 控制面 | ioctl + endpoint 文件拷贝,无版本协商 | HELLO/NDESC/DESC/TEARDOWN 活握手 + TD_ACK |
| 完成语义 | 最后 WQE 带 completion,整组退役 | completion_interval 可配 checkpoint |
| 排序 | SQ 读回 + dcci(队列协议层) | PipeBarrier + flush + fenced READ |
| 错误模型 | l->fault 粘滞 + NVMe sct/sc 透传 | kQueueError 粘滞 + -53~-56 族 + ready 下毒 |
| 预取 | CUDA: CQ-first + ready 位图分组取页 | 整窗口 gather + 独立 wait 内核 |
| teardown | close_link 失败保活到进程退出(kProcessExitRequired) | 双路径: 不假 ack / 失败不硬拆 / 复用需重建 |
| 缓存 | 显式 dcci_cachelines / dcci_entire_cache | DataCopy/barrier 语义 |

## 6. 证据文件清单

| 内容 | 位置 |
|---|---|
| MFlashKV 克隆 | `D:\code\nids-blue\MFlashKV`(HEAD d9abc9d) |
| AIV 传输实现 | `src/ascend/queue_udma.cpp`、`queue_protocol.hpp`、`udma.hpp`、`link.cc`、`urma_host.cc` |
| 公共批接口 | `include/mflashkv/batch.hpp`、`ascend.hpp`、`urma_uapi.h`、`target_uapi.h` |
| target 内核模块 | `target/mflashkv_target.c`、`transport_urma.h`、`dma_slots.h`、`nvme_qos.h` |
| CUDA 预取/overlap | `src/cuda/batch.cuh`、`host.cc`、`rdma.cuh` |
| 我方 B 栈 | `csrc/kvio_urma/{fused_kernel.h,async_queue.hpp,gather_wqe.hpp,runtime.cpp,README.md}`、`csrc/attention/dsa_kv_gather/op_kernel/{urma_transport.h,dsa_kv_gather_impl.h}` |
| 我方服务端 | `benchmarks/ub_kvio_minimal/host_server.c` |
| 图像版流程图 | `figures/*.svg`(本目录) |
