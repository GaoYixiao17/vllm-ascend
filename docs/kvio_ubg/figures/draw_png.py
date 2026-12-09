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
    import math
    ang = math.atan2(p2[1] - p1[1], p2[0] - p1[0])
    L = 13
    for da in (0.42, -0.42):
        d.line([p2, (p2[0] - L * math.cos(ang + da), p2[1] - L * math.sin(ang + da))], fill=color, width=w)

def label(d, cx, cy, w, s, f, fill, stroke):
    box(d, cx - w // 2, cy - 13, w, 26, fill, stroke, 6)
    text(d, (cx, cy), s, f, "#333")

def title(d, w, main, sub):
    f1 = font(30, True); f2 = font(17)
    text(d, (w // 2, 34), main, f1)
    text(d, (w // 2, 64), sub, f2, "#666")

f13 = font(13, True); f11 = font(11); f10 = font(10); f11b = font(11, True)

# ============================================================ 1: MFlashKV data flow
W, H = 1500, 1240
im = Image.new("RGB", (W, H), "white")
d = ImageDraw.Draw(im)
title(d, W, "MFlashKV Ascend — AIV 驱动本地 NVMe 队列 · 数据流图",
      "读路径: 命令下行使(蓝) + 数据两跳回收(红) · CPU 全程零参与")
# 泳道标题
box(d, 70, 82, 380, 26, "#eef4fb", "#4a7ab5", 5)
text(d, (260, 95), "NPU 侧 (发起)", f11b, "#2c5f8a")
box(d, 500, 82, 380, 26, "#fdf0f0", "#b54a4a", 5)
text(d, (690, 95), "远端导出 (URMA 段, target 内核)", f11b, "#8a2c2c")
box(d, 930, 82, 380, 26, "#f5f5f5", "#888", 5)
text(d, (1120, 95), "NVMe 硬件 / 数据终点", f11b, "#444")
# 行1
box(d, 70, 120, 380, 92, "white", "#4a7ab5")
text(d, (260, 148), "AIV 核", f13, "#1a3d5c")
text(d, (260, 172), "udma_submit / udma_finish 内核", f11, "#333")
text(d, (260, 192), "(Ascend 950, bisheng)", f10, "#555")
box(d, 500, 120, 380, 92, "white", "#b54a4a")
text(d, (690, 148), "NVMe SQ 环", f13, "#5c1a1a")
text(d, (690, 172), "提交队列 (URMA 段, 读写)", f11, "#333")
text(d, (690, 192), "depth × 64B 命令槽", f10, "#555")
box(d, 930, 120, 380, 92, "white", "#b54a4a")
text(d, (1120, 148), "NVMe 控制器", f13, "#5c1a1a")
text(d, (1120, 172), "消费 SQ 命令 · 执行 · 写 CQ", f11, "#333")
text(d, (1120, 192), "(mflashkv_target.ko 接管)", f10, "#555")
# 行2
box(d, 70, 290, 380, 100, "#fdf6e3", "#b58900")
text(d, (260, 316), "本端 UDMA 队列 (NPU GM)", f12 := font(14, True), "#7a6000")
text(d, (260, 340), "SQ · CQ · SQ 门铃 · CQ 门铃 · 头/尾", f11, "#333")
text(d, (260, 360), "st_dev 敲本端门铃 → 引擎搬远端", f10, "#555")
text(d, (260, 378), "dcci 管缓存一致性", f10, "#555")
box(d, 500, 290, 380, 100, "white", "#b54a4a")
text(d, (690, 316), "NVMe CQ 环", f13, "#5c1a1a")
text(d, (690, 340), "完成队列 (URMA 段, 只读)", f11, "#333")
text(d, (690, 360), "phase 位翻转标记新完成", f10, "#555")
box(d, 930, 290, 380, 100, "#f5f5f5", "#888")
text(d, (1120, 316), "SSD 介质", f13, "#444")
text(d, (1120, 340), "NAND 闪存 · 4KiB 块", f11, "#333")
text(d, (1120, 360), "(控制器 DMA 读写)", f10, "#555")
# 行3
box(d, 500, 430, 380, 70, "white", "#b54a4a")
text(d, (690, 458), "NVMe BAR 门铃", f13, "#5c1a1a")
text(d, (690, 482), "URMA 段 · 页对齐 · 逻辑 4B", f11, "#333")
# 行4
box(d, 500, 560, 380, 100, "#f4f1fb", "#7a5cb5")
text(d, (690, 586), "CPU DRAM 数据槽", f13, "#4a2c8a")
text(d, (690, 610), "URMA_DATA 段 · 每 4KiB 一块", f11, "#333")
text(d, (690, 630), "NVMe DMA 写进来 · AIV 读走", f10, "#555")
box(d, 930, 560, 380, 100, "white", "#4a7ab5")
text(d, (1120, 586), "NPU HBM", f13, "#1a3d5c")
text(d, (1120, 610), "请求本地地址 (最终落点)", f11, "#333")
text(d, (1120, 630), "read_pages 批量拉回", f10, "#555")
# 命令下行箭头
arrow(d, (260, 212), (260, 290), "#1a5fb4", 4)
label(d, 260, 251, 400, "① 填 NVMe Command → 组 UDMA WQE", f10, "#eef4fb", "#1a5fb4")
arrow(d, (450, 330), (470, 330), "#1a5fb4", 4)
arrow(d, (470, 330), (470, 166), "#1a5fb4", 4)
arrow(d, (470, 166), (500, 166), "#1a5fb4", 4)
label(d, 395, 193, 130, "② UDMA 单边写", f10, "#eef4fb", "#1a5fb4")
text(d, (395, 160), "命令入 SQ 环", f10, "#1a5fb4")
arrow(d, (880, 166), (930, 166), "#1a5fb4", 4)
label(d, 950, 193, 160, "③ 敲 NVMe 门铃", f10, "#eef4fb", "#1a5fb4")
arrow(d, (1120, 212), (1120, 290), "#1a5fb4", 4)
label(d, 1120, 251, 220, "④ 消费命令 · 执行", f10, "#eef4fb", "#1a5fb4")
# 完成上行箭头
arrow(d, (930, 285), (900, 285), "#444", 3)
arrow(d, (900, 285), (900, 340), "#444", 3)
arrow(d, (900, 340), (880, 340), "#444", 3)
label(d, 835, 213, 150, "⑤ 写完成入 CQ", f10, "#f5f5f5", "#444")
arrow(d, (500, 340), (450, 340), "#444", 3)
label(d, 460, 369, 160, "⑥ AIV 轮询 CQ phase 位", f10, "#f5f5f5", "#444")
arrow(d, (260, 390), (260, 430), "#444", 3)
label(d, 260, 421, 220, "⑦ 敲 CQ 门铃 · 整组退役", f10, "#f5f5f5", "#444")
# 数据两跳
arrow(d, (1120, 390), (1120, 610), "#c0392b", 5)
arrow(d, (1120, 610), (880, 610), "#c0392b", 5)
box(d, 900, 470, 280, 34, "#fdf0f0", "#c0392b", 7)
text(d, (1040, 484), "跳1 · NVMe 控制器 DMA", f11b, "#c0392b")
text(d, (1040, 500), "介质 → CPU DRAM 数据槽", f10, "#8a2c2c")
arrow(d, (880, 610), (930, 610), "#c0392b", 5)
box(d, 760, 636, 280, 34, "#fdf0f0", "#c0392b", 7)
text(d, (900, 650), "跳2 · AIV UDMA 单边 READ", f11b, "#c0392b")
text(d, (900, 666), "数据槽 → NPU HBM (read_pages)", f10, "#8a2c2c")
# 底部说明
box(d, 70, 720, 1240, 120, "#fafafa", "#cccccc", 10)
text(d, (90, 746), "要点", f13, "#333", "lm")
text(d, (90, 770), "· 命令路径 (①-④): AIV 手写 UDMA WQE, 单边写命令入远端 SQ 环, 敲 BAR 门铃, 控制器消费 — CPU 零代理", f11, "#333", "lm")
text(d, (90, 794), "· 完成路径 (⑤-⑦): 控制器写 CQ 环 → AIV 轮询 phase 位 → 敲 CQ 门铃 (最后 WQE 带 completion, 整组退役)", f11, "#333", "lm")
text(d, (90, 818), "· 数据两跳: 跳1 = NVMe DMA 介质→DRAM 数据槽; 跳2 = AIV UDMA 单边 READ 数据槽→NPU HBM — 都用箭头标注", f11, "#333", "lm")
text(d, (90, 842), "· HBM 变体 (hbm=1, CUDA 侧): 数据槽直接落在加速器 HBM, 无跳1/跳2, 直通单跳", f11, "#333", "lm")
text(d, (W // 2, 900), "teardown: close_link 失败 → 保活到进程退出 (kProcessExitRequired) · 复用队列须 stop+重新 prepare", f10, "#888")
im.save(os.path.join(OUT, "mflashkv_ascend_stack.png"))
print("saved mflashkv_ascend_stack.png")

# ============================================================ 2: KVIO UB-G data flow
W, H = 1500, 1100
im = Image.new("RGB", (W, H), "white")
d = ImageDraw.Draw(im)
title(d, W, "KVIO UB-G — NPU/HBM → ASU 一跳直通 · 数据流图",
      "读路径: 单边 URMA 直达, 无本地 DRAM 中转 · CPU 零参与(对比 MFlashKV 两跳)")
box(d, 70, 82, 400, 26, "#eef4fb", "#4a7ab5", 5)
text(d, (270, 95), "NPU 侧 (发起)", f11b, "#2c5f8a")
box(d, 520, 82, 320, 26, "#eafaf1", "#1e8e3e", 5)
text(d, (680, 95), "UB-G 传输", f11b, "#14522a")
box(d, 890, 82, 400, 26, "#fdf0f0", "#b54a4a", 5)
text(d, (1090, 95), "ASU (远端)", f11b, "#8a2c2c")
# 行1
box(d, 70, 120, 400, 100, "white", "#4a7ab5")
text(d, (270, 150), "AIV 核 (UB-G 直通引擎)", f13, "#1a3d5c")
text(d, (270, 174), "手写 UDMA WQE · st_dev 敲门铃", f11, "#333")
text(d, (270, 194), "缓存一致性由设备码管理", f10, "#555")
box(d, 520, 120, 320, 100, "white", "#1e8e3e")
text(d, (680, 150), "跨主机 URMA 链路", f13, "#14522a")
text(d, (680, 174), "单边 READ / WRITE", f11, "#333")
text(d, (680, 194), "地址/密钥来自 DESC 握手", f10, "#555")
box(d, 890, 120, 400, 100, "white", "#b54a4a")
text(d, (1090, 150), "ASU 远端段", f13, "#5c1a1a")
text(d, (1090, 174), "URMA 注册段, AIV 直接读写", f11, "#333")
text(d, (1090, 194), "(内存/介质形态不标注)", f10, "#555")
# 行2
box(d, 70, 290, 400, 100, "#fdf6e3", "#b58900")
text(d, (270, 316), "本端队列 (NPU/HBM)", f12, "#7a6000")
text(d, (270, 340), "SQ · CQ · 门铃 · 挂起/退役计数", f11, "#333")
text(d, (270, 360), "checkpoint 间隔可配 · 错误位粘滞", f10, "#555")
box(d, 520, 290, 320, 100, "white", "#888")
text(d, (680, 316), "WQE 指向", f13, "#444")
text(d, (680, 340), "16 字: control + 远端地址", f11, "#333")
text(d, (680, 360), "+ 长度 + 本地地址", f10, "#555")
# 读请求下发
arrow(d, (270, 220), (270, 290), "#1a5fb4", 4)
label(d, 270, 259, 380, "① 组读 WQE (K/V 远端地址) → 写本端 SQ", f10, "#eef4fb", "#1a5fb4")
arrow(d, (470, 340), (520, 340), "#1a5fb4", 4)
label(d, 475, 369, 150, "② st_dev 敲门铃", f10, "#eef4fb", "#1a5fb4")
arrow(d, (840, 170), (890, 170), "#1e8e3e", 5)
label(d, 897, 199, 170, "③ 单边 READ 直达", f10, "#eafaf1", "#1e8e3e")
# 完成/数据上行
arrow(d, (1090, 220), (1090, 290), "#1e8e3e", 5)
arrow(d, (1090, 290), (470, 290), "#1e8e3e", 5)
arrow(d, (470, 290), (470, 260), "#1e8e3e", 5)
label(d, 870, 253, 340, "④ 数据直达 NPU/HBM (无中间拷贝)", f10, "#eafaf1", "#1e8e3e")
arrow(d, (270, 390), (270, 440), "#444", 3)
label(d, 270, 425, 300, "⑤ AIV 轮询 CQ checkpoint · 核对", f10, "#f5f5f5", "#444")
# 一跳直通
arrow(d, (270, 470), (270, 540), "#1e8e3e", 5)
arrow(d, (270, 540), (1090, 540), "#1e8e3e", 5)
arrow(d, (1090, 540), (1090, 500), "#1e8e3e", 5)
box(d, 520, 512, 480, 34, "#eafaf1", "#1e8e3e", 7)
text(d, (760, 529), "全程一跳: NPU/HBM → ASU, 无本地 DRAM 中转", f11b, "#14522a")
# 控制面
box(d, 70, 600, 1240, 110, "#f5f5f5", "#cccccc", 10)
text(d, (90, 626), "控制面 (握手, 与数据面正交):", f13, "#333", "lm")
box(d, 90, 640, 1180, 56, "white", "#aaaaaa", 8)
text(d, (680, 662), "HELLO 协商 → NDESC 自报 EID → DESC 收地址/密钥 → IMPORT → 数据面 → TEARDOWN → TD_ACK", f11, "#333")
text(d, (680, 684), "协作拆链红线: 收到 ACK 才销毁 · 失败不硬拆 · 中途不撤退 (对照 MFlashKV kProcessExitRequired)", f10, "#555")
# 底部说明
box(d, 70, 740, 1240, 130, "#fafafa", "#cccccc", 10)
text(d, (90, 766), "要点", f13, "#333", "lm")
text(d, (90, 790), "· 数据面: AIV 手写 WQE 单边 READ ASU 远端段, 数据直达 NPU/HBM — 一跳, 无 DRAM 中转", f11, "#333", "lm")
text(d, (90, 814), "· 完成: AIV 轮询 CQ checkpoint, 失败批次不下发 (粘滞错误位), ready 下毒防误用", f11, "#333", "lm")
text(d, (90, 838), "· 对比 MFlashKV: 他们 NVMe →(跳1 DMA)→ CPU DRAM 数据槽 →(跳2 UDMA READ)→ NPU, 两跳; 我们一跳直达", f11, "#333", "lm")
text(d, (90, 862), "· 地址/密钥全部由 DESC 握手线上携带, 无需本地配置文件 (endpoint yaml 只是快照/桥接)", f11, "#333", "lm")
text(d, (W // 2, 920), "错误族: 配置 · 窗口 · 卡死 · 序号 · 远端错 (粘滞) — 全部由设备码捕获, 不污染上行", f10, "#888")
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
