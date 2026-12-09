# -*- coding: utf-8 -*-
"""Draw the three protocol-stack diagrams as PNG via PIL only (no external renderer)."""
import os
from PIL import Image, ImageDraw, ImageFont

OUT = os.path.dirname(os.path.abspath(__file__))

def font(size, bold=False):
    cands = [
        r"C:\Windows\Fonts\msyhbd.ttc" if bold else r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
    ]
    for c in cands:
        if os.path.exists(c):
            try:
                return ImageFont.truetype(c, size)
            except Exception:
                continue
    return ImageFont.load_default()

def box(d, x, y, w, h, fill, outline, r=8):
    d.rounded_rectangle([x, y, x + w, y + h], radius=r, fill=fill, outline=outline, width=2)

def text(d, xy, s, f, fill="#111", anchor="mm"):
    d.text(xy, s, font=f, fill=fill, anchor=anchor)

def arrow(d, p1, p2, color="#555", w=3):
    d.line([p1, p2], fill=color, width=w)
    # arrowhead
    import math
    ang = math.atan2(p2[1] - p1[1], p2[0] - p1[0])
    L = 12
    for da in (0.42, -0.42):
        d.line([p2, (p2[0] - L * math.cos(ang + da), p2[1] - L * math.sin(ang + da))], fill=color, width=w)

def title(d, w, main, sub):
    f1 = font(30, True); f2 = font(17)
    text(d, (w // 2, 34), main, f1)
    text(d, (w // 2, 64), sub, f2, "#666")

# ============================================================ 1
W, H = 1500, 1080
im = Image.new("RGB", (W, H), "white")
d = ImageDraw.Draw(im)
title(d, W, "MFlashKV Ascend — AIV 驱动本地 NVMe 队列 · 协议栈与数据流",
      "MiniMax-AI/MFlashKV @ d9abc9d · 对端 = Linux 内核模块接管的本机 NVMe 控制器")
f13 = font(13, True); f11 = font(11); f10 = font(10)
f11b = font(11, True)

# layer AIV
box(d, 40, 95, W - 80, 300, "#eef4fb", "#4a7ab5", 14)
text(d, (60, 118), "AIV 设备侧 (Ascend 950 · bisheng 编译 · __aicore__)", f13, "#2c5f8a", "lm")
box(d, 60, 135, 430, 130, "white", "#4a7ab5")
text(d, (275, 160), "udma_submit_kernel", f11b, "#1a3d5c")
text(d, (275, 182), "protocol::submit → publish", f11, "#333")
text(d, (275, 202), "queue_protocol.hpp:130-144 / 25-63", f10, "#555")
text(d, (275, 222), "填 NVMe Command → 先传写载荷", f10, "#555")
text(d, (275, 240), "→ 写 SQ → 读回排序 → 敲门铃", f10, "#555")
box(d, 510, 135, 430, 130, "white", "#4a7ab5")
text(d, (725, 160), "udma_finish_kernel", f11b, "#1a3d5c")
text(d, (725, 182), "protocol::finish → retire", f11, "#333")
text(d, (725, 202), "queue_protocol.hpp:147-160 / 66-127", f10, "#555")
text(d, (725, 222), "读 CQ 前缀 → phase/qid/slot 校验", f10, "#555")
text(d, (725, 240), "→ 收 ready 页 → 补波 → CQ 门铃", f10, "#555")
box(d, 960, 135, 500, 130, "white", "#4a7ab5")
text(d, (1210, 160), "UdmaTransfers — 传输驱动 (queue_udma.cpp:11-111)", f11b, "#1a3d5c")
text(d, (1210, 184), "手写 64B WQE · 8 字: dw0 flags / dw1 op(3写6读) / dw2 tpn", f10, "#333")
text(d, (1210, 202), "/ tid / eid×2 / token / 远端地址 / 长度 / 本地地址", f10, "#333")
text(d, (1210, 222), "st_dev 敲 SQ/CQ 门铃 · 轮询 CQE 相位 · retry≤1e6", f10, "#333")
text(d, (1210, 240), "dcci_cachelines 写前清 · dcci_entire_cache 读后弃", f10, "#333")
box(d, 60, 282, 1400, 95, "#fdf6e3", "#b58900", 8)
text(d, (80, 304), "本端 UDMA 队列 (NPU GM):", f11b, "#7a6000", "lm")
text(d, (80, 326), "SQ 64B×depth · CQ 64B×depth · SQ 门铃 · CQ 门铃 · 头/尾 (udma.hpp UdmaOwnedQueue)", f11, "#444", "lm")
text(d, (80, 350), "WQE 目标远端段 = NVMe SQ 环 / CQ 环 / BAR 门铃 / 数据槽 (全部是 URMA 注册段)", f11, "#444", "lm")

# layer CPU
box(d, 40, 415, W - 80, 125, "#f0f7f0", "#3a7d44", 14)
text(d, (60, 438), "CPU 用户态 (ACLSHMEM 双 rank · 仅控制面,不碰数据)", f13, "#2c5f2c", "lm")
box(d, 60, 455, 660, 75, "white", "#3a7d44")
text(d, (390, 478), "open_link (link.cc:214-247)", f11b, "#1f3d1f")
text(d, (390, 498), "open_cpu: urma ctx/jfc/jfr/jetty (CTP) · open_npu: RaCtxInit/CqCreate/QpCreate", f10, "#333")
text(d, (390, 516), "ACLSHMEM 双 rank, symmetric HBM, bootstrap URI (tcp://)", f10, "#555")
box(d, 740, 455, 720, 75, "white", "#3a7d44")
text(d, (1100, 478), "import_target (link.cc:146-197)", f11b, "#1f3d1f")
text(d, (1100, 498), "RaGetTpInfoListAsync(CTP) + urma_get_tp_list(CTP)", f10, "#333")
text(d, (1100, 516), "RaCtxQpImport(显式 tpHandle+peerTpHandle) → tpn", f10, "#333")

# layer kernel
box(d, 40, 560, W - 80, 190, "#fdf0f0", "#b54a4a", 14)
text(d, (60, 583), "SSD 主机 Linux 内核 (mflashkv_target.ko — 接管 NVMe 控制器)", f13, "#8a2c2c", "lm")
box(d, 60, 600, 820, 140, "white", "#b54a4a")
text(d, (470, 624), "transport_prepare (transport_urma.h:49-87)", f11b, "#5c1a1a")
text(d, (470, 646), "解绑原生 nvme 驱动 → 建 I/O 队列对 → 每队列注册 5 段:", f11, "#333")
text(d, (470, 668), "SQ(读写) · CQ(只读) · SQDB/CQDB(BAR 门铃页对齐,逻辑 4B) · DATA 槽", f11, "#333")
text(d, (470, 690), "ubcore_register_seg: non_pin + PLAIN_TEXT + 随机 token (capability)", f11, "#333")
text(d, (470, 712), "ioctl MFLASHKV_URMA_PREPARE → endpoint 文件 (含密钥)", f10, "#555")
box(d, 900, 600, 560, 140, "white", "#b54a4a")
text(d, (1180, 624), "NVMe 控制器", f11b, "#5c1a1a")
text(d, (1180, 648), "SQ 环 · CQ 环 · BAR 门铃", f11, "#333")
text(d, (1180, 670), "数据槽 (每 4KiB 一块)", f11, "#333")
text(d, (1180, 692), "AIV 说 NVMe 协议, CPU 零代理", f10, "#555")
text(d, (1180, 712), "(mflashkv_target.c: No CPU per-I/O proxy)", f10, "#555")

arrow(d, (1210, 265), (1210, 415), "#c0392b")
text(d, (1220, 350), "端点图像 aclrtMemcpy H2D (link.cc:239)", f10, "#c0392b", "lm")
arrow(d, (725, 377), (725, 415), "#c0392b")
arrow(d, (470, 740), (470, 775), "#2c3e50")
arrow(d, (470, 775), (1180, 775), "#2c3e50")
arrow(d, (1180, 775), (1180, 740), "#2c3e50")
text(d, (825, 772), "命令/门铃/数据 (SQ 写 + BAR 门铃 + 数据槽 DMA)", f10, "#333")
arrow(d, (390, 530), (390, 560), "#8a6d1a")
text(d, (400, 550), "endpoint 文件 (ioctl 导出)", f10, "#8a6d1a", "lm")

f10 = font(11)
# ---- 两跳数据路径 (读) ----
box(d, 40, 720, W - 80, 150, "#f4f1fb", "#7a5cb5", 14)
text(d, (60, 742), "数据面两跳 (读路径, CPU 零参与):", f13, "#4a2c8a", "lm")
box(d, 56, 758, 300, 96, "white", "#b54a4a")
text(d, (206, 780), "NVMe 控制器", f11b, "#5c1a1a")
text(d, (206, 800), "SSD 介质 ↔ 数据槽 DMA", f10, "#333")
text(d, (206, 818), "(控制器自己的 DMA 引擎)", f10, "#555")
text(d, (206, 838), "第一跳: 介质 → DRAM", f10, "#555")
arrow(d, (356, 806), (416, 806), "#c0392b", 4)
text(d, (386, 794), "跳1", f10, "#c0392b")
box(d, 416, 758, 360, 96, "white", "#7a5cb5")
text(d, (596, 780), "CPU DRAM 数据槽 (URMA_DATA 段)", f11b, "#4a2c8a")
text(d, (596, 800), "target 注册: ubcore_register_seg (transport_urma.h:70-74)", f10, "#333")
text(d, (596, 818), "每 4KiB 一块, 每 QID 一池", f10, "#333")
text(d, (596, 838), "中转站: NVMe DMA 写进来, AIV 读走", f10, "#888")
arrow(d, (776, 806), (836, 806), "#c0392b", 4)
text(d, (806, 794), "跳2", f10, "#c0392b")
box(d, 836, 758, 400, 96, "white", "#4a7ab5")
text(d, (1036, 780), "NPU HBM (请求本地地址)", f11b, "#1a3d5c")
text(d, (1036, 800), "AIV 发 UDMA 单边 READ 拉回", f10, "#333")
text(d, (1036, 818), "read_pages: 批量 ready 槽 (queue_udma.cpp:79-98)", f10, "#333")
text(d, (1036, 838), "第二跳: DRAM → NPU, CPU 不搬", f10, "#555")
text(d, (W // 2, 900), "bootstrap: target_ctl prepare-urma → endpoint 文件 → 拷贝给 NPU 侧 → initialize_udma_link 校验装载", f10, "#444")
text(d, (W // 2, 924), "完成语义: 最后一个 WQE 带 completion(1<<5), 成功 checkpoint 整组退役 (queue_udma.cpp:35)", f10, "#444")
text(d, (W // 2, 948), "错误: 任何传输失败 → l->fault=1 粘滞, 后续 submit 直接 TransportError (queue_protocol.hpp:119-126)", f10, "#444")
text(d, (W // 2, 972), "teardown: close_link 失败 → 保活到进程退出 (kProcessExitRequired, link.cc:259-266); 复用须 stop+重新 prepare", f10, "#444")
text(d, (W // 2, 996), "两跳形态: NVMe →(跳1: NVMe DMA)→ CPU DRAM 数据槽 →(跳2: AIV UDMA 单边 READ)→ NPU HBM。HBM 变体(hbm=1, CUDA 侧)为直通单跳。", f10, "#7a5cb5")
im.save(os.path.join(OUT, "mflashkv_ascend_stack.png"))
print("saved mflashkv_ascend_stack.png")

# ============================================================ 2: KVIO UB-G stack
W, H = 1500, 1080
im = Image.new("RGB", (W, H), "white")
d = ImageDraw.Draw(im)
title(d, W, "KVIO UB-G — NPU → ASU 直通单跳(对比 MFlashKV 的两跳中转)",
      "数据面: NPU/HBM 由 UB-G 直接单边读写 ASU 远端段, 无本地 DRAM 中转 · CPU 零参与")
f13 = font(13, True); f11 = font(11); f10 = font(10); f11b = font(11, True)
box(d, 40, 95, W - 80, 270, "#eef4fb", "#4a7ab5", 14)
text(d, (60, 118), "NPU 侧 (AIV · 传输与缓存一致性全在设备码)", f13, "#2c5f8a", "lm")
box(d, 60, 135, 1400, 100, "white", "#4a7ab5")
text(d, (760, 158), "UB-G 直通引擎 (AIV, NPU/HBM)", f11b, "#1a3d5c")
text(d, (760, 180), "手写 UDMA WQE 单边读写 · st_dev 敲门铃 · 轮询 CQ checkpoint · 有序 fenced", f11, "#333")
text(d, (760, 200), "缓存一致性: DataCopy/barrier + flush (设备码管理, CPU 不碰数据)", f11, "#333")
text(d, (760, 220), "跨主机单边 URMA — 与 MFlashKV 的 AIV 驱动 UDMA 是同一原语, 对端不同", f10, "#888")
box(d, 60, 250, 1400, 95, "#fdf6e3", "#b58900", 8)
text(d, (80, 272), "本端队列 (NPU/HBM):", f11b, "#7a6000", "lm")
text(d, (80, 294), "SQ/CQ/门铃 + 挂起/退役计数 + 错误位 (粘滞) · checkpoint 间隔可配", f11, "#444", "lm")
text(d, (80, 316), "WQE 指向 ASU 远端段地址 — 地址由握手 DESC 行线上带来, 无本地配置文件", f11, "#444", "lm")

box(d, 40, 385, W - 80, 110, "#f0f7f0", "#3a7d44", 14)
text(d, (60, 408), "NPU 侧 CPU (仅控制面, 不碰数据)", f13, "#2c5f2c", "lm")
box(d, 60, 422, 1400, 62, "white", "#3a7d44")
text(d, (760, 444), "建链/握手/拆链 (runtime 控制面)", f11b, "#1f3d1f")
text(d, (760, 464), "HELLO 协商 → NDESC 自报 → DESC 收远端地址/密钥 → IMPORT → 数据面 → TEARDOWN → TD_ACK", f10, "#333")
text(d, (760, 480), "协作拆链红线: 收到 ACK 才销毁 · 失败不硬拆 · 中途不撤退", f10, "#555")

box(d, 40, 515, W - 80, 150, "#fdf0f0", "#b54a4a", 14)
text(d, (60, 538), "ASU (远端, 跨主机)", f13, "#8a2c2c", "lm")
box(d, 60, 552, 660, 102, "white", "#b54a4a")
text(d, (390, 574), "控制面 (host_server)", f11b, "#5c1a1a")
text(d, (390, 594), "HELLO 1 · NDESC · DESC (eid/jetty/qp_key/mem_key/addr/cap)", f10, "#333")
text(d, (390, 612), "TEARDOWN → TD_ACK / ERR (不假 ack)", f10, "#333")
text(d, (390, 630), "TP 查询与缓存 · P-image 快照", f10, "#555")
box(d, 740, 552, 720, 102, "white", "#b54a4a")
text(d, (1100, 574), "数据面 (URMA 注册段)", f11b, "#5c1a1a")
text(d, (1100, 594), "AIV 单边 READ/WRITE 直达远端段", f10, "#333")
text(d, (1100, 612), "ASU 侧 CPU 全旁路 (DMA 直达)", f10, "#333")
text(d, (1100, 630), "(具体内存/介质形态不标注)", f10, "#555")

box(d, 40, 685, W - 80, 150, "#eafaf1", "#1e8e3e", 14)
text(d, (60, 708), "数据面一跳直通 (读路径):", f13, "#14522a", "lm")
box(d, 60, 724, 380, 96, "white", "#4a7ab5")
text(d, (250, 746), "NPU / HBM", f11b, "#1a3d5c")
text(d, (250, 766), "UB-G 直通引擎发起", f10, "#333")
text(d, (250, 784), "(AIV 在设备码里发单边 WQE)", f10, "#555")
text(d, (250, 802), "无本地 DRAM 中转", f10, "#555")
arrow(d, (440, 772), (520, 772), "#1e8e3e", 4)
text(d, (480, 760), "跳1 = 全程", f10, "#1e8e3e")
box(d, 520, 724, 420, 96, "white", "#1e8e3e")
text(d, (730, 746), "UB-G 单边 URMA", f11b, "#14522a")
text(d, (730, 766), "跨主机 · 单边 READ/WRITE", f10, "#333")
text(d, (730, 784), "CPU 零参与 · 无中间拷贝", f10, "#555")
text(d, (730, 802), "地址来自 DESC 线上握手", f10, "#555")
arrow(d, (940, 772), (1020, 772), "#1e8e3e", 4)
text(d, (980, 760), "直达", f10, "#1e8e3e")
box(d, 1020, 724, 420, 96, "white", "#b54a4a")
text(d, (1230, 746), "ASU (远端段)", f11b, "#5c1a1a")
text(d, (1230, 766), "URMA 注册段, AIV 直接读写", f10, "#333")
text(d, (1230, 784), "(不标注内存/介质形态)", f10, "#555")
text(d, (1230, 802), "无第二跳", f10, "#555")

arrow(d, (760, 235), (760, 385), "#1a5fb4", 3)
text(d, (770, 320), "控制面/参数装载", f10, "#1a5fb4", "lm")
arrow(d, (250, 345), (250, 385), "#1e8e3e", 3)
arrow(d, (250, 385), (1230, 385), "#1e8e3e", 3)
arrow(d, (1230, 385), (1230, 515), "#1e8e3e", 3)
text(d, (740, 456), "数据面: AIV 单边直达 ASU (跨主机 URMA)", f10, "#1e8e3e")
arrow(d, (390, 654), (390, 685), "#2c3e50", 2)
text(d, (400, 674), "握手/控制线 (TCP / RaSocket)", f10, "#2c3e50", "lm")

text(d, (W // 2, 870), "对比 MFlashKV: 他们 NVMe →(跳1: NVMe DMA)→ CPU DRAM 数据槽 →(跳2: AIV UDMA READ)→ NPU, 两跳;", f10, "#444")
text(d, (W // 2, 894), "我们 NPU/HBM →(UB-G 单边 URMA)→ ASU 远端段, 一跳直通, 无本地 DRAM 中转。", f10, "#444")
text(d, (W // 2, 918), "地址/密钥全部由 DESC 握手线上携带, 无需本地配置文件 (endpoint yaml 只是快照/桥接)。", f10, "#444")
text(d, (W // 2, 942), "错误处理: 粘滞错误位 + 失败批次不下发; 协作拆链 (TD_ACK) 保证不销毁未确认的对端。", f10, "#444")
im.save(os.path.join(OUT, "kvio_ubg_stack.png"))
print("saved kvio_ubg_stack.png")

# ============================================================ 3: prefetch/overlap
W, H = 1500, 1050
im = Image.new("RGB", (W, H), "white")
d = ImageDraw.Draw(im)
title(d, W, "MFlashKV 预取与 overlap — CQ-first + ready 位图分组取页 (CUDA 侧, batch.cuh)",
      "Ascend 侧对应: read_pages 整波批量拉回 (queue_udma.cpp:79-98) · 我方对应: 独立 wait 内核整窗口 checkpoint")
box(d, 40, 95, W - 80, 700, "#fafafa", "#cccccc", 10)
text(d, (W // 2, 118), "时间 →", f11b, "#333")
lanes = [
    (80, 150, 380, "#eef4fb", "#4a7ab5", "finish_wave<Pipelined> (warp 协同)"),
    (480, 150, 380, "#f0f7f0", "#3a7d44", "RDMA NIC (RoCEv2 RC)"),
    (880, 150, 380, "#fdf0f0", "#b54a4a", "远端 target (NVMe 控制器)"),
    (1280, 150, 0, "#fdf6e3", "#b58900", ""),
]
for x, y, w, fl, ol, t in lanes:
    if w:
        box(d, x, y, w, 40, fl, ol, 8)
        text(d, (x + w // 2, y + 20), t, f11b, "#333")

# step 1
box(d, 80, 210, 380, 60, "white", "#4a7ab5")
text(d, (270, 232), "① enqueue: 读远端 CQ 前缀", f11b, "#1a3d5c")
text(d, (270, 254), "cq_only 模式, batch.cuh:203-209", f10, "#555")
arrow(d, (460, 240), (480, 240), "#3a7d44")
box(d, 480, 210, 380, 60, "white", "#3a7d44")
text(d, (670, 232), "READ CQ 段 (n×16B)", f11b, "#1f3d1f")
text(d, (670, 254), "remote.memory.cq, head*16", f10, "#555")
arrow(d, (860, 240), (880, 240), "#3a7d44")
box(d, 880, 210, 580, 60, "white", "#b54a4a")
text(d, (1170, 232), "(NVMe 侧异步完成, 不受控)", f11b, "#5c1a1a")
text(d, (1170, 254), "SSD 还在处理未完成的请求", f10, "#555")
text(d, (1170, 276), "本端 CQ 快照落 SMEM · await_nic: finish() 轮询至非 EBUSY", f10, "#7a6000")

# step 2
box(d, 80, 300, 380, 60, "white", "#4a7ab5")
text(d, (270, 322), "② consume_cq (warp 并行)", f11b, "#1a3d5c")
text(d, (270, 344), "校验 phase/qid/去重位图 · batch.cuh:94-140", f10, "#555")
arrow(d, (270, 360), (270, 390), "#555")

# step 3
box(d, 80, 392, 600, 70, "#eafaf1", "#3a7d44")
text(d, (380, 414), "③ fetch_ready: 就绪即取 (核心预取)", f11b, "#1f3d1f")
text(d, (380, 436), "扫描 ready 位图 → 连续就绪槽按 kReadSge 分组", f10, "#333")
text(d, (380, 456), "按 WQEBB 预算立即发数据 READ (batch.cuh:148-185)", f10, "#333")
box(d, 880, 392, 580, 70, "white", "#b54a4a")
text(d, (1170, 414), "NVMe 完成节奏解耦", f11b, "#5c1a1a")
text(d, (1170, 436), "已就绪的页不等整波 · 未就绪留原地下轮再取", f10, "#555")
arrow(d, (680, 420), (880, 420), "#3a7d44")

# step 4
box(d, 480, 490, 380, 70, "white", "#3a7d44")
text(d, (670, 512), "READ 数据槽 (逐组 scatter)", f11b, "#1f3d1f")
text(d, (670, 534), "本地地址/lkey 独立, 自由组合", f10, "#333")
text(d, (670, 554), "prepare_sgl → ring → await_nic", f10, "#555")
arrow(d, (380, 462), (670, 490), "#3a7d44")
arrow(d, (670, 560), (670, 600), "#555")

# step 5 loop
box(d, 80, 600, 600, 70, "#eafaf1", "#3a7d44")
text(d, (380, 622), "④ 循环: 下一轮 CQ 前缀 → 新就绪组", f11b, "#1f3d1f")
text(d, (380, 644), "completed < wave.count 时重复 ①-③", f10, "#333")
text(d, (380, 664), "→ 本波全完成 → 敲 CQ 门铃 (ack) → 下一波 publish", f10, "#555")
text(d, (1170, 640), "超时 deadline_ns → TransportError", f10, "#8a2c2c")
text(d, (1170, 662), "(overlap 有界, 不无限等)", f10, "#8a2c2c")

box(d, 40, 830, W - 80, 150, "#f5f5f5", "#cccccc", 10)
text(d, (60, 856), "预取思想对照", f13, "#333", "lm")
text(d, (60, 882), "MFlashKV CUDA (batch.cuh): CQ-first + ready 位图分组取页 → SSD 完成节奏与网卡传输节奏解耦, warp 按槽自由组合 (每条 SGL 独立地址/lkey)", f11, "#333", "lm")
text(d, (60, 908), "MFlashKV Ascend (queue_udma.cpp:79-98): read_pages 把本波 ready 槽一次性批量拉回 — 整波粒度, WQE 每笔一个本地地址", f11, "#333", "lm")
text(d, (60, 934), "KVIO UB-G (urma_transport.h): 整窗口 gather + 独立 wait 内核 checkpoint 核对 — 若做稀疏命中, 可借鉴'就绪前缀分批回读'", f11, "#333", "lm")
text(d, (60, 960), "共同点: 先 CQ 后数据、按就绪度分批、设备侧波次调度、有界等待 (deadline / idle 上限)", f10, "#555", "lm")
im.save(os.path.join(OUT, "mflashkv_prefetch_overlap.png"))
print("saved mflashkv_prefetch_overlap.png")
