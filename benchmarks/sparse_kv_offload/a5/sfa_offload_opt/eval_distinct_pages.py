# ruff: noqa: UP031
# Preserve the upstream diagnostic formatting in this standalone operator probe.
#!/usr/bin/env python3
"""compare_with_vendor.py —— 单文件 / 同输入 / 友商 `sfa_offload`(C8) vs 我方 `sfa_offload_opt`
**全输出**对拍。

一个脚本、两种角色
------------------
* 父进程（默认）：为每个 case 起 **两次子进程**（`--side wp` / `--side opt`），各自只指向自己的 OPP；
  子进程用同一 seed **确定性重建输入**，跑算子，把全部输出落到 npz；父进程读回、先校验"同输入"，
  再逐项比对、出表。
* 子进程（`--side`）：只跑一侧。

为什么必须分两个进程：两套 OPP 的 vendor 都叫 `custom_transformer`，同一进程里
`ASCEND_CUSTOM_OPP_PATH` 只能指一个，否则 opapi / kernel 互相遮蔽（串味）。

比什么 —— 全部输出
------------------
0. **`--golden`：加一路 fp32 CPU golden 当真值**（fp8 反量化 + QK^T + softmax + PV，P 落 fp16）。
   判定：两侧对 golden 的 `maxdiff` 都 ≤ `--atol` ⇒ `PASS(golden)`；同侧多跑（`--repeat N`）
   结果不一致且超 `--atol` ⇒ `RACE`；opt 超 8×atol 而 wp 不超 ⇒ `WRONG`；其余 ⇒ `NOISE`。
   另有 `--dump-diff` 落逐 row×head 误差矩阵，配 `diag_b64.py` 离线定位。
1. `attention_out`：`[T, n1, 512]` fp16。`maxdiff <= --atol` + `corr >= --corr` + 全 finite。
2. `softmax_max` / `softmax_sum`：本两颗算子在 950 上都**不写**这两个输出（友商 arch35 连指针都没传进
   kernel，我方 infershape 恒 `{0}`、kernel `(void)` 丢弃）。故做**结构比对**：两侧 numel / dtype / shape 一致。
3. **host KV 区**（`host_kv_address` 指向的 host 池，"把生成的 KV 写出去"）：
   友商用 `membership` control 区的 CURRENT_KV 描述符（`+15==0x5A57 && +13!=0`）触发，
   从 dest 池读 656 B 写到 `hostKv + (page*blockSize + token%blockSize)*656`。
   本脚本逐行造出该描述符，并用**纯 CPU oracle** 先算期望，要求 `wp == exp` 自证后再要求 `opt == wp`。

★ 宿主池别名（2026-10-25 定位并修掉，这是"B=64 竞态"的真凶）
------------------------------------------------------------
kernel 里 `sourceKey = offHostKvAddress`、`sourceBlockTable = hostBlockTable` ⇒ **swap 读源就是 host 池本身**。
若某行的 miss 读位置恰好落在**另一行**的 host 写目标上，两行可能在不同 cluster 上并发执行，
读到写前还是写后**没有定义** ⇒ `attention_out` 不确定、且随卡间时序翻转（实测：卡 0–3 与卡 4–7 分半）。
修法：把描述符 token 固定放在 host 池最后 `DESC_PAGES=2` 页（1022/1023），并让 `oq` 只读 0..1021 页，
读与写彻底不交叠；页表置换仍在 0..1021 内被真实激励。`--legacy-desc` 可回旧口径复现历史现象。
`audit_inputs` 会把"别名读"个数打进自检表，非 0 直接判输入不合格。

不比什么 —— destination（`key` / `value`）
----------------------------------------
两边布局不同，属各自内部数据，**不做交叉比对**；但每侧都做**单侧自检**（覆盖 fill / nofill 两种模式）：
* `fill`：install 槽的 dest 行 `[:656]` 必须等于该 token 的 swap 源行，`[656:672]` 必须全 0；
* `nofill`：install 槽的 dest 行必须**一个字节都没动**；
* 两种模式：被描述符读的 hit 槽行、以及每 pool 尾部未寻址区（预填 0xCC）都必须保持原样。

| 项 | 友商 `sfa_offload`(C8) | 我方 `sfa_offload_opt` |
|---|---|---|
| 行宽 | **656 B** | **672 B** |
| 构成 | 512 B fp8 nope + 128 B fp16 rope + 16 B scale | 同左 656 B + **16 B pad** |
| 张量视图 | `[B*TBL_W, 128, 1, 656]` int8 | `[B*TBL_W, 128, 1, 672]` fp8 |
| 寻址 | 自己的 `block_table` 分页表 | TND 线性槽池：`dstRow = (bIdx/MTP_FACTOR)*segLen + slot` |

用例命名
--------
`mtp{0|3}_h{000|050|090|100}_{nofill|fill}_B{B}_{identity|perm}[_nocmt]`
* `perm`：槽号 = perm[q]，证明 `e` 的数值被当地址用（host 写开启时禁用，见下）
* `nocmt`：全行不写 host（对照组，本来就该 PASS）
* `host 写开启时禁止 perm`：perm 的槽号会跨 token 行窗口，与 install 抢同一 dest 行 ⇒ 不确定

用法（在装有 CANN 的机器上，两套 OPP 各自装好）
----------------------------------------------
    OPP_WP=/workspace/opp_wp91 OPP_OPT=/workspace/opp_opt \\
      python3 compare_with_vendor.py --case mtp3_h090_nofill_B8_identity
    ... --matrix2 --mtp 3            # 15 例：nofill 7 + fill 7 + nocmt 1
    ... --matrix2 --mtp 0            # 15 例（OPP_OPT 要指向 MTP=0 的包）
    ... --selfcheck-only --matrix2   # 只造输入 + 打印自检表，不碰 NPU（本地可跑）
    ... --atol 1e-4 --device 0 --out /tmp/sfa_cmp --json /tmp/sfa_cmp/r.json

退出码：0 = 全部 PASS；1 = 有 FAIL；2 = 用法/环境/输入自检错误。
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys

import numpy as np

# ─────────────────────────── 共用常量（与算子几何一致） ───────────────────────────
PAGE = 128  # 页内行数（host_block_table 的一"块"）
INDEX = 128 * 1024  # swap 源池行数（外部约定 128K 行 × 656 B）
TOPK = 2048  # 每 token 的稀疏位置数
NOPE = 512  # nope 字节数（fp8）
ROPE = 128  # rope 字节数（64 × fp16）
SCALE_OFF = NOPE + ROPE  # 640：4×fp32 dequant scale
SCALE_BYTES = 16
ROW_SRC = 656  # 友商/外部 KV 源行宽
ROW_DST = 672  # 我方 dest 行宽（656 + 16 pad）
HEADS = 64
Q_DIM = 576  # query 每 head 元素数（512 nope + 64 rope，fp16）
CTRL = 2080  # membership control 区偏移（%16==0 且 >=TOPK）
MEM_W = CTRL + 16  # membership 行宽
ROUTE_OFF = CTRL - TOPK  # route 区（2048 项 int16）起点
HOST_TBL_COLS = INDEX // PAGE  # 1024：host_block_table 列数 (= host_block_count)
SCALE_VALUE = 1.0 / (Q_DIM**0.5)

# 描述符专用保留页数：写 host 的行固定落在最后 DESC_PAGES 页，oq 避开这些页
# ⇒ 宿主池"写目标"与"读源"不再别名，跨核可见性不再影响 attention_out（详见 README）
DESC_PAGES = 2
DESC_PAGE0 = HOST_TBL_COLS - DESC_PAGES  # 1022
READ_PAGES = DESC_PAGE0  # 0..1021 供 oq 读

# CURRENT_KV 描述符（与 vendor arch35 一致）
MK_CURKV = 0x5A57  # +15 描述符存在标记
MK_ERRMAG = 0x5A46  # +10 magic（commit 不读，填上更真实）
CANARY = 0xCC  # guard / 未寻址区填充
SKIP_RATIO = 0.25  # 不写 host 的行占比（两因各半）
HOST_ROWS = (HOST_TBL_COLS + 1) * PAGE  # 1024 有效页 + 1 页守卫页

# 编译期几何：MTP 档位 → (MTP 因子, 段长=每 pool 槽数, dest 分页表宽度)
GEOM = {0: dict(MF=1, SEG=10240, TBL_W=80), 3: dict(MF=4, SEG=16384, TBL_W=128)}

BATCHES = (1, 3, 8, 12, 16, 32, 64)


# ─────────────────────────── 确定性输入构造 ───────────────────────────
def _rng(seed, tag):
    return np.random.Generator(np.random.PCG64(int(seed) * 1000003 + tag * 7919))


def _md5(a):
    a = np.ascontiguousarray(a)
    h = hashlib.md5()
    if a.size:
        h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def _i16(v):
    """按 int16 回绕写入（内核侧用 (uint16_t) 强转读回）。"""
    v &= 0xFFFF
    return v - 0x10000 if v >= 0x8000 else v


def _kv_rows(seed, tag, nrows, row_bytes, pad_bytes=0, chunk=65536):
    """确定性 KV 行：nope 合法 fp8、rope 合法 fp16、scale=1.0f×4、pad=0。"""
    import torch  # 只在需要量化时用

    rng = _rng(seed, tag)
    out = np.zeros((nrows, row_bytes), dtype=np.uint8)
    sc = np.frombuffer(np.float32([1.0, 1.0, 1.0, 1.0]).tobytes(), dtype=np.uint8)
    for r0 in range(0, nrows, chunk):
        r1 = min(r0 + chunk, nrows)
        n = r1 - r0
        nope_f = rng.standard_normal((n, NOPE), dtype=np.float32) * 0.5
        out[r0:r1, :NOPE] = torch.from_numpy(nope_f).to(torch.float8_e4m3fn).view(torch.uint8).numpy()
        rope = (rng.standard_normal((n, ROPE // 2), dtype=np.float32) * 0.1).astype(np.float16)
        out[r0:r1, NOPE : NOPE + ROPE] = rope.view(np.uint8).reshape(n, ROPE)
        out[r0:r1, SCALE_OFF : SCALE_OFF + SCALE_BYTES] = sc
        if pad_bytes:
            out[r0:r1, ROW_SRC:] = 0
    return out


def parse_case(name):
    p = name.split("_")
    if len(p) not in (5, 6):
        raise ValueError("case 名必须是 mtp{m}_h{hit}_{nofill|fill}_B{b}_{identity|perm}[_nocmt]：%r" % name)
    nocmt = len(p) == 6 and p[5] == "nocmt"
    if len(p) == 6 and not nocmt:
        raise ValueError("第 6 段只支持 nocmt：%r" % name)
    return dict(mtp=int(p[0][3:]), hit=int(p[1][1:]) / 100.0, miss_mode=p[2], B=int(p[3][1:]), layout=p[4], nocmt=nocmt)


def build_case(mtp, hit, miss_mode, B, layout="identity", seed=2026, nocmt=False, legacy_desc=False):
    """确定性重建全部输入（纯 CPU）。返回 dict(meta, small, md5)。

    host 写出的描述符逐行不同（token/slot 都随行变化），任何一段地址算错都会立刻显形。

    ★ 宿主池别名（2026-10-25 修）：swap 读源 == host 池本身（`sourceKey = offHostKvAddress`），
      而 host 写又落到同一个池。若写行同时被别人当读源，跨核无同步 ⇒ attention_out 不确定。
      故默认把描述符 token 固定落在最后 DESC_PAGES 页（1022/1023），并让 oq 只读 0..1021 页，
      读与写彻底不交叠；页表置换仍在 0..1021 内被真实激励。`legacy_desc=True` 回到旧口径。
    """
    assert mtp in GEOM and miss_mode in ("fill", "nofill") and layout in ("identity", "perm")
    if layout == "perm" and not nocmt:
        raise ValueError("host 写开启时禁止 perm（槽号会跨 token 行窗口，与 install 抢同一 dest 行）")

    g = GEOM[mtp]
    mf, seg, tbl_w = g["MF"], g["SEG"], g["TBL_W"]
    rows = B * mf
    n_hit = int(round(TOPK * hit))
    if n_hit <= 0:
        raise ValueError("hit 太小：p_desc 需要至少 1 个命中位（hit>=1/2048）")

    # 命中集合：整池抽一次（跨 part 共用），避免"每 part 各自抽样"导致的命中率失真
    hit_set = _rng(seed, 21).permutation(TOPK)[:n_hit]

    # 槽号映射：identity ⇒ 槽号 == q；perm ⇒ 槽号 = perm[q]（证明 e 的数值被当地址用）
    if layout == "perm":
        slot_of_q = _rng(seed, 22).permutation(seg)[: mf * TOPK].astype(np.int64)
    else:
        slot_of_q = np.arange(mf * TOPK, dtype=np.int64)

    # 描述符：每行取一个不同的命中位 ⇒ token / slot 逐行变化
    hit_sorted = np.sort(hit_set)
    p_desc = np.array([hit_sorted[r % n_hit] for r in range(rows)], dtype=np.int64)

    oq = np.zeros((rows, TOPK), dtype=np.int32)
    rng_oq = _rng(seed, 12)
    tok_pool = INDEX if legacy_desc else READ_PAGES * PAGE
    if rows > DESC_PAGES * PAGE and not legacy_desc:
        raise ValueError("rows=%d 超过保留页容量 %d，需加大 DESC_PAGES" % (rows, DESC_PAGES * PAGE))
    for r in range(rows):
        oq[r] = rng_oq.permutation(INDEX)[:TOPK] if legacy_desc else rng_oq.permutation(tok_pool)[:TOPK]

    # 写 mask：确定性地留 2 行不写（奇偶各一）⇒ 两个门必然各测到一次
    if nocmt:
        mask = np.zeros(rows, dtype=bool)
    else:
        mask = np.ones(rows, dtype=bool)
        if rows >= 3:
            mask[rows - 1] = False
            mask[rows - 2] = False
        elif rows == 2:
            mask[1] = False
    gate13 = np.zeros(rows, dtype=bool)  # 有 marker、+13=0
    gate15 = np.zeros(rows, dtype=bool)  # 无 marker、+13=1
    for r in range(rows):
        if mask[r] or nocmt:
            continue
        if r % 2 == 0:
            gate13[r] = True
        else:
            gate15[r] = True

    token = np.zeros(rows, dtype=np.int64)
    slot = np.zeros(rows, dtype=np.int64)
    for r in range(rows):
        pool, base = r // mf, (r % mf) * TOPK
        token[r] = int(oq[r, p_desc[r]]) if legacy_desc else (DESC_PAGE0 + r // PAGE) * PAGE + (r % PAGE)
        slot[r] = int(slot_of_q[base + p_desc[r]])

    # host_block_table：**全表行一致**（见 README 前提 1）：我方按 request(pool) 取行、友商按 token 行取，
    # 两者只有"同一 request 的各个 token 行共享同一份页表"时才等价；列仍然打乱，保证 token→page 的算式被验证
    if legacy_desc:
        perm_page = _rng(seed, 24).permutation(HOST_TBL_COLS).astype(np.int32)
    else:
        perm_page = np.concatenate(
            [
                _rng(seed, 24).permutation(READ_PAGES).astype(np.int32),
                np.array([DESC_PAGE0 + 1, DESC_PAGE0], dtype=np.int32),
            ]
        ).astype(np.int32)
    hbt = np.tile(perm_page, (rows, 1))

    mem = np.zeros((rows, MEM_W), dtype=np.int16)
    for r in range(rows):
        pool, base = r // mf, (r % mf) * TOPK
        hit_mask = np.zeros(TOPK, dtype=bool)
        hit_mask[hit_set] = True
        qs = base + np.arange(TOPK, dtype=np.int64)
        s = slot_of_q[qs]
        e = np.zeros(TOPK, dtype=np.int16)
        e[hit_mask] = (s[hit_mask] + 1).astype(np.int16)
        if miss_mode == "fill":
            e[~hit_mask] = (-(s[~hit_mask] + 1)).astype(np.int16)
        mem[r, ROUTE_OFF:CTRL] = e

        c = np.zeros(16, dtype=np.int64)
        c[4], c[5], c[6], c[8] = pool, 0, seg, 1  # [5] 必须 0；[8] 关 allHits 快路径
        c[9] = 0  # 非 0 会 Trap
        c[10] = MK_ERRMAG
        c[11] = _i16(token[r] & 0xFFFF)
        c[12] = _i16((token[r] >> 16) & 0xFFFF)
        c[13] = 0 if (gate13[r] or nocmt) else 1  # 写行/gate15 行 =1；gate13 行与 nocmt =0
        c[14] = slot[r]
        c[15] = MK_CURKV if (mask[r] or gate13[r] or nocmt) else 0
        mem[r, CTRL : CTRL + 16] = c.astype(np.int16)
    assert not mem[:, :ROUTE_OFF].any(), "membership 哨兵区必须全 0"

    q = np.zeros((rows, HEADS, Q_DIM), dtype=np.float16)
    rng_q = _rng(seed, 11)
    q[:, :, :NOPE] = (rng_q.standard_normal((rows, HEADS, NOPE)) * 0.5).astype(np.float16)
    q[:, :, NOPE:] = (rng_q.standard_normal((rows, HEADS, Q_DIM - NOPE)) * 0.1).astype(np.float16)

    small = dict(
        membership=mem,
        offload_query=oq,
        query=q,
        actual_seq_q=np.arange(1, rows + 1, dtype=np.int32),
        actual_seq_kv=np.full(rows, INDEX, dtype=np.int32),
        stable_prefix=np.full(rows, INDEX, dtype=np.int32),
        host_block_table=hbt,
        block_table=np.tile(np.arange(tbl_w, dtype=np.int32), (rows, 1)),
        sparse_indices=np.zeros((B, mf * TOPK), dtype=np.int32),
    )
    md5 = {k: _md5(v) for k, v in small.items()}
    md5["slot_of_q"] = _md5(slot_of_q)
    md5["desc"] = _md5(np.stack([token, slot, mask.astype(np.int64)], axis=1))

    # host 行号（被写）与空号（不写，必须保持原样）
    host_row = hbt[np.arange(rows), (token // PAGE)] * PAGE + token % PAGE
    meta = dict(
        mtp=mtp,
        hit=hit,
        miss_mode=miss_mode,
        B=B,
        layout=layout,
        seed=seed,
        nocmt=nocmt,
        mf=mf,
        seg=seg,
        tbl_w=tbl_w,
        rows=rows,
        n_hit=n_hit,
        dest_rows=B * seg,
        mtp_factor=mf,
        token=token,
        slot=slot,
        mask=mask,
        gate13=gate13,
        gate15=gate15,
        hit_set=hit_set,
        host_row=host_row,
        pool=np.arange(rows) // mf,
    )
    return dict(meta=meta, small=small, md5=md5)


def materialize(case):
    """重算全部大块数据（纯 CPU）：swap 源 656B/行、dest 672B/行、host 初始内容。"""
    m = case["meta"]
    src = _kv_rows(m["seed"], 31, INDEX, ROW_SRC)
    dst = _kv_rows(m["seed"], 32, m["dest_rows"], ROW_DST, pad_bytes=16)
    # 每 pool 尾部未寻址区 [MF*TOPK, seg) 覆 CANARY（抓写飞/越界）
    span = m["mf"] * TOPK
    if m["seg"] > span:
        for p in range(m["B"]):
            dst[p * m["seg"] + span : (p + 1) * m["seg"]] = CANARY

    # host 池：1024 有效页做页级置换，最后 1 页做守卫页
    perm = _rng(m["seed"], 25).permutation(INDEX)
    host_init = np.full((HOST_ROWS, ROW_SRC), CANARY, dtype=np.uint8)
    host_init[:INDEX] = src[perm]
    return src, dst, host_init, dict(src=_md5(src), dst=_md5(dst), host_init=_md5(host_init))


def oracle_host(case, dst, host_init):
    """CPU oracle：算出 host 池在正确实现下应有的字节。"""
    m = case["meta"]
    exp = host_init.copy()
    for r in range(m["rows"]):
        if not m["mask"][r]:
            continue
        src_row = int(m["pool"][r]) * m["seg"] + int(m["slot"][r])
        exp[int(m["host_row"][r])] = dst[src_row, :ROW_SRC]
    return exp


# ───────────────────────── CPU golden + ULP 误差度量（判定"真错 vs 精度"） ─────────────────────────
def _fp8_to_f32(raw):
    """[n, m] uint8（e4m3fn）→ float32。优先 torch 原生换算，失败退化到 256 项 LUT。"""
    try:
        import torch

        return torch.from_numpy(np.ascontiguousarray(raw)).view(torch.float8_e4m3fn).float().numpy()
    except Exception:  # noqa: BLE001
        lut = np.zeros(256, dtype=np.float32)
        for b in range(256):
            s = -1.0 if (b >> 7) else 1.0
            e = (b >> 3) & 0xF
            m = b & 0x7
            if e == 0xF and m == 0x7:
                lut[b] = np.nan
            elif e == 0:
                lut[b] = s * (2.0**-6) * (m / 8.0)
            else:
                lut[b] = s * (2.0 ** (e - 7)) * (1.0 + m / 8.0)
        return lut[np.ascontiguousarray(raw)]


def host_alias_rows(case):
    """返回每行的「miss 读位置落在别的行会写的 host 行上」的个数（跨核无同步 ⇒ 顺序未定义）。"""
    m = case["meta"]
    oq = case["small"]["offload_query"]
    hbt = case["small"]["host_block_table"]
    mem = case["small"]["membership"]
    rows = m["rows"]
    wr = {int(m["host_row"][r]): r for r in range(rows) if m["mask"][r]}
    per_row = np.zeros(rows, dtype=np.int64)
    for r in range(rows):
        e = mem[r, ROUTE_OFF:CTRL].astype(np.int32)
        miss = e <= 0
        if not miss.any() or not wr:
            continue
        tok = oq[r].astype(np.int64)
        phys = hbt[r][tok[miss] // PAGE].astype(np.int64) * PAGE + tok[miss] % PAGE
        per_row[r] = sum(1 for x in phys if int(x) in wr and wr[int(x)] != r)
    return per_row


def cpu_golden(case, dst, host_init, p_cast_fp16=True):
    """fp32 CPU golden：按 membership route 选行、按「源页表 → host 池」取源，算 attention_out。

    与算子口径逐项对齐（见 kernel `sfa_offload_opt.cpp`）：
      · `sourceKey = offHostKvAddress` ⇒ swap 源 = host 池本身（不是 src 张量）
      · `sourceBlockTable = hostBlockTable` ⇒ 物理行 = hbt[r][tok//blockSize]*blockSize + tok%blockSize
      · e > 0  → 读 dest 段内第 (e-1) 行（本次运行前的内容；install 只写非命中位，互不重叠）
      · e <= 0 → 读 host 池的物理行
      · nope = fp8_e4m3 × per-128 fp32 scale；rope = 64 × fp16
      · score = (q_nope·k_nope + q_rope·k_rope) × 1/sqrt(576)，softmax 后 P 落成 fp16（与 kernel 一致）
      · out = P @ k_nope，fp32 返回（尚未做 fp16 输出舍入）
    前提：描述符 token 落在保留页 ⇒ 读与写不别名，host 池视为静态初值。
    """
    m = case["meta"]
    mem, oq, hbt = case["small"]["membership"], case["small"]["offload_query"], case["small"]["host_block_table"]
    query = case["small"]["query"]
    seg, rows = m["seg"], m["rows"]
    out = np.zeros((rows, HEADS, NOPE), dtype=np.float32)
    for r in range(rows):
        pool = int(m["pool"][r])
        e = mem[r, ROUTE_OFF:CTRL].astype(np.int32)
        hit = e > 0
        kv = np.empty((TOPK, ROW_SRC), dtype=np.uint8)
        if hit.any():
            kv[hit] = dst[pool * seg + (e[hit] - 1), :ROW_SRC]
        miss = ~hit
        if miss.any():
            tok = oq[r].astype(np.int64)[miss]
            phys = hbt[r][tok // PAGE].astype(np.int64) * PAGE + tok % PAGE
            kv[miss] = host_init[phys, :ROW_SRC]

        k_nope = _fp8_to_f32(kv[:, :NOPE])  # [T,512]
        sc4 = kv[:, SCALE_OFF : SCALE_OFF + SCALE_BYTES].copy().view(np.float32).reshape(TOPK, 4)
        if not bool(np.all(sc4 == 1.0)):
            k_nope = (k_nope.reshape(TOPK, 4, 128) * sc4[:, :, None]).reshape(TOPK, NOPE)
        if os.environ.get("SFA_BF16") == "1":
            import torch

            k_rope = torch.from_numpy(kv[:, NOPE : NOPE + ROPE].copy()).view(torch.bfloat16).float().numpy()
        else:
            k_rope = kv[:, NOPE : NOPE + ROPE].copy().view(np.float16).astype(np.float32)

        q = query[r].astype(np.float32)  # [64,576]
        sc = (q[:, :NOPE] @ k_nope.T + q[:, NOPE:] @ k_rope.T) * SCALE_VALUE
        sc -= sc.max(axis=-1, keepdims=True)
        p = np.exp(sc)
        p /= p.sum(axis=-1, keepdims=True)
        if p_cast_fp16:
            if os.environ.get("SFA_BF16") == "1":
                import torch

                p = torch.from_numpy(p).to(torch.bfloat16).float().numpy()
            else:
                p = p.astype(np.float16).astype(np.float32)
        out[r] = p @ k_nope
    return out


def _fp16_ulp(x):
    """逐元素 fp16 的 ULP（= 2^(floor(log2|x|)-10)），下限 2^-24（次正规）。"""
    ax = np.minimum(np.abs(np.asarray(x, np.float64)), 65504.0)
    ax = np.maximum(ax, 2.0**-14)
    return np.power(2.0, np.floor(np.log2(ax)) - 10.0)


def err_stats(got, ref, tag=""):
    """绝对差 + ULP 归一化统计（ULP 用两侧幅值较大者的 fp16 间距）。"""
    a = np.asarray(got, dtype=np.float64)
    b = np.asarray(ref, dtype=np.float64)
    fin = bool(np.isfinite(a).all() and np.isfinite(b).all())
    d = np.abs(np.nan_to_num(a, nan=1e30) - np.nan_to_num(b, nan=-1e30))
    ulp = _fp16_ulp(np.maximum(np.abs(a), np.abs(b)))
    u = d / ulp
    idx = tuple(int(i) for i in np.unravel_index(int(np.argmax(d)), d.shape)) if d.size else ()
    return dict(
        tag=tag,
        maxdiff=float(d.max()),
        mean=float(d.mean()),
        p999=float(np.percentile(d, 99.9)) if d.size else 0.0,
        max_ulp=float(u.max()),
        n_gt1=int((u > 1.0).sum()),
        n_gt2=int((u > 2.0).sum()),
        n_gt8=int((u > 8.0).sum()),
        n=int(d.size),
        finite=fin,
        argmax=list(idx),
        got_at=float(a[idx]) if idx else 0.0,
        ref_at=float(b[idx]) if idx else 0.0,
        ulp_at=float(ulp[idx]) if idx else 0.0,
    )


def out_ulp_stats(got, ref):
    """把 fp32 golden 正确舍入到 fp16 当"期望位型"，按**满量程格点**度量偏差。

    为什么不用逐元素 ULP：输出里存在大量 |x|→0 的元素，其 ULP 也趋于 2^-24，
    任何绝对误差除以它都会爆炸（实测 3e-5 / 6e-8 = 500），完全不可读。
    改用整块输出的最大幅值对应的 fp16 步长 `pitch` 作统一标尺：
      `max_ulp = maxdiff / pitch`，「≤1 格点」= 偏差不超过满量程的 1 个最小步长。
    """
    if os.environ.get("SFA_BF16") == "1":
        import torch

        g16 = torch.from_numpy(np.asarray(ref, dtype=np.float32)).to(torch.bfloat16).float().numpy().astype(np.float64)
    else:
        g16 = np.asarray(ref, dtype=np.float16).astype(np.float64)
    a = np.asarray(got, dtype=np.float64)
    fin = bool(np.isfinite(a).all() and np.isfinite(g16).all())
    amax = float(np.abs(g16).max()) if g16.size else 1.0
    pitch = float(_fp16_ulp(np.array([amax if amax > 0 else 1.0]))[0])
    d = np.abs(np.nan_to_num(a, nan=1e30) - np.nan_to_num(g16, nan=-1e30))
    idx = tuple(int(i) for i in np.unravel_index(int(np.argmax(d)), d.shape)) if d.size else ()
    return dict(
        tag="",
        maxdiff=float(d.max()),
        mean=float(d.mean()),
        p999=float(np.percentile(d, 99.9)) if d.size else 0.0,
        max_ulp=float(d.max()) / pitch,
        pitch=pitch,
        amax=amax,
        n_ne=int((d > 0).sum()),
        n_gt1=int((d > pitch).sum()),
        n_gt2=int((d > 2 * pitch).sum()),
        n_gt8=int((d > 8 * pitch).sum()),
        n=int(d.size),
        finite=fin,
        argmax=list(idx),
        got_at=float(a[idx]) if idx else 0.0,
        ref_at=float(g16[idx]) if idx else 0.0,
        ulp_at=pitch,
    )


def err_structure(got, ref, top=10):
    """逐 token 行 × 逐 head 的 maxdiff 矩阵 + top 行/head（用于定位 record/子核级错误）。"""
    a = np.asarray(got, dtype=np.float64)
    b = np.asarray(ref, dtype=np.float64)
    d = np.abs(np.nan_to_num(a, nan=1e30) - np.nan_to_num(b, nan=-1e30))
    if d.ndim != 3:
        return None
    rh = d.max(axis=2)
    rows_sorted = np.argsort(rh.max(axis=1))[::-1][:top]
    heads_sorted = np.argsort(rh.max(axis=0))[::-1][:top]
    return dict(
        rowhead=rh,
        rows_top=[int(i) for i in rows_sorted],
        rows_top_val=[float(rh[i].max()) for i in rows_sorted],
        heads_top=[int(i) for i in heads_sorted],
        heads_top_val=[float(rh[:, i].max()) for i in heads_sorted],
    )


def _fmt_pair(st):
    ne = st.get("n_ne", st["n_gt1"])
    return (
        "max %.3e | %.2f 格点 | mean %.2e | p99.9 %.2e | 不等 %d | >=1 %d | >=2 %d | >=8 %d / %d"
        " | argmax %s got %.6g ref %.6g ulp %.2e"
        % (
            st["maxdiff"],
            st["max_ulp"],
            st["mean"],
            st["p999"],
            ne,
            st["n_gt1"],
            st["n_gt2"],
            st["n_gt8"],
            st["n"],
            st["argmax"],
            st["got_at"],
            st["ref_at"],
            st["ulp_at"],
        )
    )


def _print_golden_detail(r, g, core_n=32):
    print("      · opt↔golden : %s" % _fmt_pair(g["opt_golden"]))
    print("      · wp ↔golden : %s" % _fmt_pair(g["wp_golden"]))
    print("      · opt↔wp     : %s" % _fmt_pair(g["opt_wp"]))
    for s in g["self_diff"]:
        print("      · 自比 %-12s: %s" % (s["tag"], _fmt_pair(s)))
    print("      · 自比逐位一致: %s" % ("Y" if g["deterministic"] else "N"))
    mat = r.get("_mat") or {}
    rows = (r.get("rec") or {}).get("rows") or 0
    an = (rows // core_n) if rows and rows % core_n == 0 else 0
    for key in ("opt_golden", "wp_golden", "opt_wp"):
        st = mat.get(key)
        if not st:
            continue
        rr = st["rows_top"][:6]
        rowtxt = ", ".join(
            "r%d=%.2e%s" % (i, st["rows_top_val"][k], ("(core%d)" % (i // an)) if an else "") for k, i in enumerate(rr)
        )
        hh = st["heads_top"][:6]
        headtxt = ", ".join("h%d=%.2e" % (i, st["heads_top_val"][k]) for k, i in enumerate(hh))
        print("      · %s 结构: top行 %s" % (key, rowtxt))
        print("      · %s 结构: top头 %s" % (key, headtxt))


# ─────────────────────────── 单侧执行（子进程） ───────────────────────────
ACL_FLOAT = 0
ACL_FLOAT16 = 1
ACL_INT32 = 3
ACL_INT16 = 6
ACL_FLOAT8_E4M3FN = 36
ACL_FORMAT_ND = 2
ACL_SUCCESS = 0


def _first_existing(cands):
    for c in cands:
        for p in __import__("glob").glob(c):
            if os.path.exists(p):
                return p
    return None


def _cann_libdirs():
    dirs = []
    home = os.environ.get("ASCEND_HOME_PATH") or os.environ.get("ASCEND_TOOLKIT_HOME")
    if home:
        dirs += [os.path.join(home, "lib64"), os.path.join(home, "aarch64-linux", "lib64")]
    dirs += sorted(__import__("glob").glob("/usr/local/Ascend/cann-*/aarch64-linux/lib64"))
    dirs += sorted(__import__("glob").glob("/usr/local/Ascend/cann-*/lib64"))
    return [d for d in dirs if os.path.isdir(d)]


class _Acl:
    """aclnn tensor 句柄管理（与 libnnopbase 的 aclCreateTensor 对接）。"""

    def __init__(self):
        import ctypes

        import torch  # noqa: F401

        cands = [
            os.path.join(d, "libnnopbase.so")
            for d in (os.environ.get("ASCEND_CUSTOM_OPP_PATH", "").split(":") + _cann_libdirs())
            if d
        ]
        path = _first_existing(cands) or _first_existing(["/usr/local/Ascend/**/libnnopbase.so*"])
        if path is None:
            raise OSError("找不到 libnnopbase.so（先 source CANN 的 set_env.sh）")
        self.path = path
        self.lib = ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
        self.lib.aclCreateTensor.restype = ctypes.c_void_p
        self.lib.aclCreateTensor.argtypes = [
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_uint64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_uint64,
            ctypes.c_void_p,
        ]
        self.lib.aclDestroyTensor.restype = ctypes.c_int
        self.lib.aclDestroyTensor.argtypes = [ctypes.c_void_p]
        if hasattr(self.lib, "aclGetRecentErrMsg"):
            self.lib.aclGetRecentErrMsg.restype = ctypes.c_char_p

    def err(self):
        try:
            m = self.lib.aclGetRecentErrMsg()
            return m.decode() if m else ""
        except Exception:  # noqa: BLE001
            return ""

    def tensor(self, t):
        import ctypes

        import torch

        mp = {
            torch.float32: ACL_FLOAT,
            torch.float16: ACL_FLOAT16,
            torch.int32: ACL_INT32,
            torch.int16: ACL_INT16,
            torch.bfloat16: 27,
        }
        dims = list(t.shape)
        n = len(dims)
        strides, acc = [], 1
        for d in reversed(dims):
            strides.insert(0, acc)
            acc *= d
        dt = mp.get(t.dtype, ACL_FLOAT8_E4M3FN)  # int8 / fp8 都按 1 字节类型注册
        vd = (ctypes.c_int64 * n)(*dims)
        sd = (ctypes.c_int64 * n)(*strides)
        st = (ctypes.c_int64 * n)(*dims)
        h = self.lib.aclCreateTensor(vd, n, dt, sd, 0, ACL_FORMAT_ND, st, n, ctypes.c_void_p(t.data_ptr()))
        if not h:
            raise RuntimeError("aclCreateTensor 失败: %s" % self.err())
        return h


def _acl_runner(symbol):
    """返回 (call, libpath)；symbol 是 aclnn 入口名。

    两个算子的 aclnn 签名**完全相同**（13 入 / 标量 + 3 int64 + 2 char* + 7 int64 + bool
    + 4 int64 + 3 出 + ws/exec），只有入口名不同：`aclnnSfaOffloadC8` / `aclnnInnerSfaOffloadOpt`。
    """
    import ctypes

    import torch

    acl = _Acl()

    dirs = []
    for p in os.environ.get("ASCEND_CUSTOM_OPP_PATH", "").split(":"):
        if p:
            dirs += [os.path.join(p, "op_api", "lib"), p]
    found = None
    for d in dirs:
        c = os.path.join(d, "libcust_opapi.so") if os.path.isdir(d) else d
        if os.path.isfile(c):
            found = c
            break
    if found is None:
        raise RuntimeError(
            "找不到 libcust_opapi.so（ASCEND_CUSTOM_OPP_PATH=%r）" % os.environ.get("ASCEND_CUSTOM_OPP_PATH")
        )
    lib = ctypes.CDLL(found, mode=ctypes.RTLD_GLOBAL)
    get_ws = getattr(lib, symbol + "GetWorkspaceSize")
    run = getattr(lib, symbol)
    get_ws.restype, run.restype = ctypes.c_int, ctypes.c_int
    get_ws.argtypes = (
        [ctypes.c_void_p] * 13
        + [ctypes.c_double]
        + [ctypes.c_int64] * 3
        + [ctypes.c_char_p, ctypes.c_char_p]
        + [ctypes.c_int64] * 7
        + [ctypes.c_bool]
        + [ctypes.c_int64] * 4
        + [ctypes.c_void_p] * 3
        + [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_void_p)]
    )
    run.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p]

    def current_stream():
        s = torch.npu.current_stream()
        for attr in ("npu_stream", "_as_parameter_", "stream_ptr"):
            v = getattr(s, attr, None)
            if isinstance(v, int):
                return v
        return int(s)

    def call(query, key, si, bt, aq, akv, oq, mem, hbt, pfx, host_ptr, host_blocks, ctrl_off):
        T, n1 = int(query.shape[0]), int(query.shape[1])
        out = torch.zeros((T, n1, 512), dtype=query.dtype, device=query.device)
        smax = torch.zeros((0,), dtype=torch.float32, device=query.device)
        ssum = torch.zeros((0,), dtype=torch.float32, device=query.device)
        handles = []
        try:
            # 11 个输入张量 + 3 个输出张量；两个 dequant_scale 走 None
            for t in (query, key, key, si, bt, aq, akv, oq, mem, hbt, pfx, out, smax, ssum):
                handles.append(acl.tensor(t))
            ws, ex = ctypes.c_uint64(0), ctypes.c_void_p()
            st = get_ws(
                *(ctypes.c_void_p(handles[i]) for i in range(4)),
                None,
                None,
                ctypes.c_void_p(handles[4]),
                ctypes.c_void_p(handles[5]),
                ctypes.c_void_p(handles[6]),
                ctypes.c_void_p(handles[7]),
                ctypes.c_void_p(handles[8]),
                ctypes.c_void_p(handles[9]),
                ctypes.c_void_p(handles[10]),
                ctypes.c_double(SCALE_VALUE),
                ctypes.c_int64(2),
                ctypes.c_int64(2),
                ctypes.c_int64(1),
                b"TND",
                b"PA_BSND",
                ctypes.c_int64(3),
                ctypes.c_int64((1 << 63) - 1),
                ctypes.c_int64((1 << 63) - 1),
                ctypes.c_int64(2),
                ctypes.c_int64(1),
                ctypes.c_int64(128),
                ctypes.c_int64(64),
                ctypes.c_bool(True),  # return_softmax_lse：partial 行偏移需要它
                ctypes.c_int64(int(host_ptr)),
                ctypes.c_int64(int(host_blocks)),
                ctypes.c_int64(int(ctrl_off)),
                ctypes.c_int64(0),
                ctypes.c_void_p(handles[11]),
                ctypes.c_void_p(handles[12]),
                ctypes.c_void_p(handles[13]),
                ctypes.byref(ws),
                ctypes.byref(ex),
            )
            if st != ACL_SUCCESS:
                raise RuntimeError("GetWorkspaceSize rc=%d msg=%s lib=%s" % (st, acl.err(), found))
            ws_mem = torch.zeros(int(ws.value), dtype=torch.uint8, device=query.device) if ws.value else None
            if os.environ.get("SFA_EVENT_TIMING") == "1":
                event_begin = torch.npu.Event(enable_timing=True)
                event_end = torch.npu.Event(enable_timing=True)
                torch.npu.synchronize()
                event_begin.record()
            st = run(
                ctypes.c_void_p(ws_mem.data_ptr()) if ws_mem is not None else None,
                ws.value,
                ex,
                ctypes.c_void_p(current_stream()),
            )
            if st != ACL_SUCCESS:
                raise RuntimeError("%s rc=%d msg=%s" % (symbol, st, acl.err()))
            if os.environ.get("SFA_EVENT_TIMING") == "1":
                event_end.record()
            torch.npu.synchronize()
            if os.environ.get("SFA_EVENT_TIMING") == "1":
                print("EVENT_US", event_begin.elapsed_time(event_end) * 1000, flush=True)
            return out, smax, ssum
        finally:
            for h in handles:
                if h:
                    acl.lib.aclDestroyTensor(ctypes.c_void_p(h))

    return call, found


def _to_cpu_2d(t, rows):
    """把 2D 张量按行搬到 CPU（swapped-memory 可能不支持整块 .cpu()）。"""
    try:
        return t.cpu().numpy().view(np.uint8)
    except Exception:  # noqa: BLE001
        out = np.empty((rows, t.shape[-1]), dtype=np.uint8)
        step = 4096
        for r0 in range(0, rows, step):
            r1 = min(r0 + step, rows)
            out[r0:r1] = t[r0:r1].cpu().numpy().view(np.uint8)
        return out


def dest_probe(case):
    """dest 单侧自检要抽的行：install 目标（真·miss 槽）/ hit 目标 / 尾部 canary。"""
    m = case["meta"]
    miss_p = np.setdiff1d(np.arange(TOPK, dtype=np.int64), m["hit_set"])[:3]
    inst_pairs, hits = [], []
    for r in range(m["rows"]):
        pool_base = int(m["pool"][r]) * m["seg"]
        if m["miss_mode"] == "fill":
            for p in miss_p:
                q = (r % m["mf"]) * TOPK + int(p)
                inst_pairs.append((r, int(p), pool_base + q))
        hits.append(pool_base + int(m["slot"][r]))
    # 最多抽 24 个 install / 24 个 hit，避免落盘过大
    inst_pairs = inst_pairs[:24]
    hit_rows = sorted(set(hits))[:24]
    tail = []
    span = m["mf"] * TOPK
    if m["seg"] > span:
        for p in range(min(m["B"], 8)):
            tail += [p * m["seg"] + span, p * m["seg"] + m["seg"] - 1]
    rows = sorted(set([row for _, _, row in inst_pairs] + hit_rows + tail))
    return dict(rows=rows, install_pairs=inst_pairs, hit=hit_rows, tail=tail)


def run_side(side, case, out_path, device):
    """子进程主体：建输入 → 跑算子 → 落 npz（全部输出）。"""
    import torch
    import torch_npu

    m, sm = case["meta"], case["small"]
    src, dst, host_init, md5_large = materialize(case)
    torch.npu.set_device(device)
    dev = "npu:%d" % device

    def T(a):
        t = torch.from_numpy(np.ascontiguousarray(a))
        if os.environ.get("SFA_BF16") == "1" and a is sm["query"]:
            t = t.to(torch.bfloat16)
        return t.to(dev)

    symbol = "aclnnSfaOffloadC8" if side == "wp" else "aclnnInnerSfaOffloadOpt"

    # destination：**各自行宽**（友商 656 / 我方 672），来自同一段 KV 字节
    if side == "wp":
        key = (
            torch.from_numpy(np.ascontiguousarray(dst[:, :ROW_SRC]))
            .view(torch.int8)
            .reshape(m["B"] * m["tbl_w"], PAGE, 1, ROW_SRC)
            .to(dev)
        )
    else:
        key = torch.from_numpy(dst).view(torch.float8_e4m3fn).reshape(m["B"] * m["tbl_w"], PAGE, 1, ROW_DST).to(dev)

    # swap 源池：两侧同一份 656 B 行
    src_npu = torch.from_numpy(src).view(torch.int8).to(dev)
    if side == "wp":
        src_npu = src_npu.reshape(INDEX // PAGE, PAGE, ROW_SRC)
    mf_host = os.environ.get("SFA_MEMFABRIC_HOST") == "1"
    if mf_host:
        from memfabric_hybrid import offload

        cfg = offload.OffloadConfig()
        cfg.device_id = device
        cfg.reserve_size = cfg.alloc_size = 1 << 30
        cfg.world_size = 1
        cfg.rank_id = 0
        cfg.scene = offload.Scene.SHARED
        rc = offload.initialize(cfg)
        if rc != 0:
            raise RuntimeError("MemFabric initialize rc=%s" % rc)
        host = offload.empty([HOST_ROWS, ROW_SRC], dtype=torch.int8, pin_memory=True)
        host.copy_(torch.from_numpy(host_init).view(torch.int8))
        print("MEMFABRIC_HOST", host.device, tuple(host.shape), hex(host.data_ptr()), flush=True)
    else:
        host = torch_npu.empty_with_swapped_memory((HOST_ROWS, ROW_SRC), dtype=torch.int8, device=dev)
        host.copy_(torch.from_numpy(host_init).view(torch.int8).to(dev))
    torch.npu.synchronize()

    call, libpath = _acl_runner(symbol)
    if side == "opt" and os.environ.get("SFA_NATIVE_BINDING") == "1":
        torch.ops.load_library("/experiment/sfa_opt_binding.so")

        def call(q, k, si, bt, aq, akv, oq, mem, hbt, pfx, ptr, blocks, ctrl):
            out = torch.ops._C_ascend.sfa_offload_opt(
                q,
                k.squeeze(2),
                host.view(torch.float8_e4m3fn).view(-1, PAGE, ROW_SRC),
                oq,
                mem,
                bt,
                torch.empty(0, dtype=torch.int32, device=q.device),
                hbt,
                aq,
                akv,
                pfx,
                SCALE_VALUE,
                membership_control_offset=ctrl,
                output_tokens=4 * q.size(0) if os.environ.get("SFA_OUTPUT_PAD") == "1" else 0,
            )
            torch.npu.synchronize()
            if os.environ.get("SFA_ACL_GRAPH") == "1":
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph):
                    out = torch.ops._C_ascend.sfa_offload_opt(
                        q,
                        k.squeeze(2),
                        host.view(torch.float8_e4m3fn).view(-1, PAGE, ROW_SRC),
                        oq,
                        mem,
                        bt,
                        torch.empty(0, dtype=torch.int32, device=q.device),
                        hbt,
                        aq,
                        akv,
                        pfx,
                        SCALE_VALUE,
                        membership_control_offset=ctrl,
                        output_tokens=4 * q.size(0) if os.environ.get("SFA_OUTPUT_PAD") == "1" else 0,
                    )
                graph.replay()
                torch.npu.synchronize()
                print("NATIVE_ACL_GRAPH_REPLAY_PASS", flush=True)
            if os.environ.get("SFA_OUTPUT_PAD") == "1":
                assert out.shape[0] == 4 * q.size(0)
                assert torch.count_nonzero(out[q.size(0) :]).item() == 0
                print("OUTPUT_PADDING_ZERO_PASS", flush=True)
                out = out[: q.size(0)]
            return out, torch.empty(0), torch.empty(0)

    if side == "wp":
        si = T(sm["offload_query"][:, None, :].astype(np.int32))
    else:
        si = T(sm["sparse_indices"])
    out, smax, ssum = call(
        T(sm["query"]),
        key,
        si,
        T(sm["block_table"]),
        T(sm["actual_seq_q"]),
        T(sm["actual_seq_kv"]),
        T(sm["offload_query"]),
        T(sm["membership"]),
        T(sm["host_block_table"]),
        T(sm["stable_prefix"]),
        host.data_ptr(),
        HOST_TBL_COLS,
        CTRL,
    )
    got = out.float().cpu().numpy()

    # host 区回读
    host_all = _to_cpu_2d(host.view(HOST_ROWS, ROW_SRC), HOST_ROWS)
    probe = dest_probe(case)
    dest_rows = np.asarray(probe["rows"], dtype=np.int64)
    row_w = ROW_SRC if side == "wp" else ROW_DST
    key2d = key.reshape(-1, row_w)
    if side != "wp":
        key2d = key2d.view(torch.uint8)  # fp8 张量不支持 index，转 uint8 再抽行
    sel = key2d[torch.from_numpy(dest_rows).to(dev)].cpu().numpy().view(np.uint8)
    dest_bytes = sel

    np.savez_compressed(
        out_path,
        attention_out=got,
        side=side,
        lib=os.path.basename(libpath),
        sm_numel=np.array([smax.numel(), ssum.numel()], dtype=np.int64),
        sm_dtype=np.array([str(smax.dtype), str(ssum.dtype)]),
        sm_shape=np.array([str(tuple(smax.shape)), str(tuple(ssum.shape))]),
        host_md5=np.array(_md5(host_all)),
        host_written=host_all[m["host_row"]][np.asarray(m["mask"])],
        host_skip=host_all[m["host_row"]][np.asarray(~np.asarray(m["mask"]))][:16],
        host_guard=host_all[INDEX : INDEX + 8],
        dest_rows=dest_rows,
        dest_bytes=dest_bytes,
        dest_row_bytes=np.array(row_w),
        md5_src=md5_large["src"],
        md5_dst=md5_large["dst"],
        md5_host_init=md5_large["host_init"],
        **{"md5_" + k: v for k, v in case["md5"].items()},
    )
    print(
        "[%s] out %s min=%.4f max=%.4f  host_md5=%s  lib=%s"
        % (side, got.shape, got.min(), got.max(), _md5(host_all)[:8], os.path.basename(libpath)),
        flush=True,
    )
    if mf_host:
        del host_all, host
        offload.uninitialize()
    return 0


# ─────────────────────────── 父进程：调度 + 比对 ───────────────────────────
def _child_env(opp_root):
    ven = os.path.join(opp_root, "vendors", "custom_transformer")
    env = dict(os.environ)
    env["ASCEND_CUSTOM_OPP_PATH"] = ven
    lib = os.path.join(ven, "op_api", "lib")
    ld = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = lib + (":" + ld if ld else "")
    env.pop("MK_SCALE", None)
    return env


def _corr(a, b):
    x, y = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    if x.size < 2 or np.std(x) == 0 or np.std(y) == 0:
        return 1.0 if np.array_equal(x, y) else 0.0
    return float(np.corrcoef(x, y)[0, 1])


def audit_inputs(name, case, src, dst, host_init, exp):
    """输入自检：打印 + 断言"输入的种类/分布符合用例语义"。返回 dict。"""
    m = case["meta"]
    rows = m["rows"]
    hit_pct = m["n_hit"] / TOPK
    inst = rows * (TOPK - m["n_hit"]) if m["miss_mode"] == "fill" else 0
    written = int(m["mask"].sum())
    n13 = int(m["gate13"].sum())
    n15 = int(m["gate15"].sum())
    pages = len(set(int(m["host_row"][r]) // PAGE for r in range(rows) if m["mask"][r]))
    wrows = [int(m["host_row"][r]) for r in range(rows) if m["mask"][r]]
    pg = [r // PAGE for r in wrows] or [0]
    alias = host_alias_rows(case) if (rows and not m["nocmt"]) else np.zeros(rows, dtype=np.int64)
    rec = dict(
        case=name,
        rows=rows,
        hit=hit_pct,
        inst=inst,
        hostW=written,
        skip13=n13,
        skip15=n15,
        pages=pages,
        alias=int(alias.sum()),
        alias_rows=int((alias > 0).sum()),
        tok_min=int(m["token"].min()) if rows else 0,
        tok_max=int(m["token"].max()) if rows else 0,
        pg_min=min(pg),
        pg_max=max(pg),
        slot_max=int(m["slot"].max()) if rows else 0,
        seg=m["seg"],
    )
    errs = []
    if int(alias.sum()):
        errs.append(
            "宿主池别名：%d 个读位置（%d 行）落在别的行的 host 写目标上，跨核顺序未定义"
            " ⇒ 加 --legacy-desc 才会出现，去掉它即可" % (int(alias.sum()), int((alias > 0).sum()))
        )
    if m["hit"] == 0.90 and m["n_hit"] != int(round(TOPK * 0.90)):
        errs.append("命中数 %d 不等于 round(2048*0.9)" % m["n_hit"])
    if m["miss_mode"] == "fill" and inst == 0:
        errs.append("fill 但无 install 行")
    if m["miss_mode"] == "nofill" and (case["small"]["membership"][:, ROUTE_OFF:CTRL] < 0).any():
        errs.append("nofill 却出现负槽值（会被当 install）")
    if rows > 0 and not m["nocmt"]:
        if written == 0:
            errs.append("没有任何 host 写行")
        if rows > 2 and (n13 == 0 or n15 == 0):
            errs.append("两个门（+13=0 / +15=0）没有各测到")
        if len(set(wrows)) != written:
            errs.append("host 行号碰撞：%d 写行只落在 %d 个 host 行" % (written, len(set(wrows))))
    if m["token"].max() >= INDEX:
        errs.append("token 越界")
    if int(m["host_row"].max()) >= INDEX:
        errs.append("host 行越界")
    if m["slot"].max() >= m["seg"]:
        errs.append("slot 越界")
    if int(dst.shape[1]) != ROW_DST:
        errs.append("dest 行宽异常")
    if not np.array_equal(host_init[INDEX:], np.full((HOST_ROWS - INDEX, ROW_SRC), CANARY, np.uint8)):
        errs.append("守卫页不是全 0xCC")
    if _md5(exp) == _md5(host_init) and written:
        errs.append("oracle 与初值相同（说明没写到任何行）")
    return rec, errs


def _spawn(name, side, root, rep, args):
    """派生一个子进程跑单侧；返回 npz 路径（失败返回 None）。rep>0 时文件名加 .rN 后缀。"""
    od = os.path.join(args.out, side)
    os.makedirs(od, exist_ok=True)
    suffix = "" if rep == 0 else (".r%d" % rep)
    path = os.path.join(od, name + suffix + ".npz")
    if getattr(args, "reuse", False) and os.path.isfile(path):
        print("    %-3s%s reuse %s" % (side, "" if rep == 0 else "#%d" % rep, os.path.basename(path)), flush=True)
        return path
    cmd = [
        sys.executable,
        os.path.abspath(__file__),
        "--side",
        side,
        "--case",
        name,
        "--out",
        args.out,
        "--device",
        str(args.device),
        "--seed",
        str(args.seed),
        "--rep",
        str(rep),
    ]
    r = subprocess.run(cmd, env=_child_env(root), capture_output=True, text=True, timeout=args.timeout)
    tail = (r.stdout or "").strip().splitlines()[-1:] or [""]
    print("    %-3s%s rc=%-2d %s" % (side, "" if rep == 0 else "#%d" % rep, r.returncode, tail[0][:120]), flush=True)
    if r.returncode != 0:
        print((r.stderr or "")[-800:], flush=True)
        return None
    return path


def compare_one(name, args):
    p = parse_case(name)
    case = build_case(
        p["mtp"],
        p["hit"],
        p["miss_mode"],
        p["B"],
        p["layout"],
        seed=args.seed,
        nocmt=p["nocmt"],
        legacy_desc=args.legacy_desc,
    )
    m = case["meta"]
    src, dst, host_init, md5_large = materialize(case)
    exp = oracle_host(case, dst, host_init)
    rec, errs = audit_inputs(name, case, src, dst, host_init, exp)
    rec["input_ok"] = not errs
    if args.selfcheck_only:
        return dict(name=name, ok=not errs, rec=rec, errs=errs, selfcheck=True)
    if errs:
        return dict(name=name, ok=False, why="输入自检失败: " + "; ".join(errs), rec=rec)

    paths = {}
    for side, root in (("wp", args.opp_wp), ("opt", args.opp_opt)):
        paths[side] = _spawn(name, side, root, 0, args)
        if paths[side] is None:
            return dict(name=name, ok=False, why="side %s 执行失败" % side, rec=rec)

    # opt 侧重复跑（竞态指纹）：同一输入、同一 OPP，多跑几次看结果是否逐位一致
    reps_opt = [np.load(paths["opt"], allow_pickle=False)["attention_out"]]
    for i in range(1, max(1, args.repeat)):
        pth = _spawn(name, "opt", args.opp_opt, i, args)
        if pth is None:
            return dict(name=name, ok=False, why="side opt rep%d 执行失败" % i, rec=rec)
        reps_opt.append(np.load(pth, allow_pickle=False)["attention_out"])

    wp = np.load(paths["wp"], allow_pickle=False)
    op = np.load(paths["opt"], allow_pickle=False)
    got_wp, got_op = wp["attention_out"], op["attention_out"]
    if got_wp.shape != got_op.shape:
        return dict(name=name, ok=False, why="形状不同 wp=%s opt=%s" % (got_wp.shape, got_op.shape), rec=rec)

    # 同输入校验
    same_in, bad = True, []
    for k in case["md5"]:
        a, b = str(wp.get("md5_" + k, "")), str(op.get("md5_" + k, ""))
        if not (a == b == str(case["md5"][k])):
            same_in, bad = False, bad + [k]
    for k in ("md5_src", "md5_dst", "md5_host_init"):
        if str(wp[k]) != str(op[k]):
            same_in, bad = False, bad + [k]

    # 1) attention_out：绝对差 + ULP 归一化；golden 模式下以 fp32 CPU golden 为真值
    a, b = got_op.astype(np.float64), got_wp.astype(np.float64)
    d = np.abs(a - b)
    dmax, dmean = float(d.max()), float(d.mean())
    finite = bool(np.isfinite(a).all() and np.isfinite(b).all())
    corr = _corr(a, b)
    exact = bool(np.array_equal(got_op, got_wp))
    out_ok = finite and dmax <= args.atol and corr >= args.corr

    golden_pass, verdict, deterministic, gstats, mat = None, "atol", True, {}, None
    if args.golden:
        K = args.ulp_k
        gold = cpu_golden(case, dst, host_init)
        st_self = []
        for i in range(1, len(reps_opt)):
            st_self.append(err_stats(reps_opt[i], reps_opt[0], "opt#1-opt#%d" % (i + 1)))
            if not np.array_equal(reps_opt[i], reps_opt[0]):
                deterministic = False
        st_og = out_ulp_stats(got_op, gold)
        st_wg = out_ulp_stats(got_wp, gold)
        st_ow = err_stats(got_op, got_wp, "opt-wp")
        golden_pass = bool(finite and st_og["maxdiff"] <= args.atol and st_wg["maxdiff"] <= args.atol)
        race = (not deterministic) and (max([s["maxdiff"] for s in st_self] + [0.0]) > args.atol)
        wrong = (st_og["maxdiff"] > 8.0 * args.atol) and (st_wg["maxdiff"] <= args.atol)
        verdict = "PASS(golden)" if golden_pass else "RACE" if race else "WRONG" if wrong else "NOISE"
        golden_pass = bool(golden_pass) and finite
        gstats = dict(
            ulp_k=K,
            opt_golden=st_og,
            wp_golden=st_wg,
            opt_wp=st_ow,
            self_diff=st_self,
            deterministic=deterministic,
            verdict=verdict,
        )
        mat = dict(
            opt_golden=err_structure(got_op, gold),
            wp_golden=err_structure(got_wp, gold),
            opt_wp=err_structure(got_op, got_wp),
        )
        if not args.strict_atol:
            out_ok = golden_pass

    # 2) softmax 结构
    sm_ok = bool(
        np.array_equal(wp["sm_numel"], op["sm_numel"])
        and np.array_equal(wp["sm_dtype"], op["sm_dtype"])
        and np.array_equal(wp["sm_shape"], op["sm_shape"])
    )

    # 3) host 区
    exp_md5 = _md5(exp)
    wp_md5, op_md5 = str(wp["host_md5"]), str(op["host_md5"])
    wp_oracle = wp_md5 == exp_md5
    host_ok = wp_oracle and op_md5 == exp_md5
    wrows = [int(m["host_row"][r]) for r in range(m["rows"]) if m["mask"][r]]
    skips = [int(m["host_row"][r]) for r in range(m["rows"]) if not m["mask"][r]][:16]
    bytes_ok = (
        np.array_equal(wp["host_written"], exp[wrows])
        and np.array_equal(op["host_written"], exp[wrows])
        and np.array_equal(wp["host_skip"], host_init[skips])
        and np.array_equal(op["host_skip"], host_init[skips])
    )
    guard_ok = bool(np.array_equal(op["host_guard"], np.full((8, ROW_SRC), CANARY, np.uint8)))
    bytes_dbg = "bytes: wp%s/%s exp%s/%s opt%s/%s skip wp%s exp%s" % (
        wp["host_written"].shape,
        _md5(wp["host_written"])[:6],
        exp[wrows].shape,
        _md5(exp[wrows])[:6],
        op["host_written"].shape,
        _md5(op["host_written"])[:6],
        _md5(wp["host_skip"])[:6],
        _md5(host_init[skips])[:6],
    )
    host_ok = host_ok and bytes_ok and guard_ok

    # 4) destination 单侧自检（不与友商交叉比，只按"该写/不该写"验自己）
    probe = dest_probe(case)
    rows_idx = {int(r): i for i, r in enumerate(probe["rows"])}
    oq_small = case["small"]["offload_query"]
    dest_ok, dest_bad = True, []
    for side, npz in (("wp", wp), ("opt", op)):
        for r, p_route, dest_row in probe["install_pairs"]:
            i = rows_idx[dest_row]
            if case["meta"]["miss_mode"] == "fill":
                tok = int(oq_small[r, p_route])
                page = int(case["small"]["host_block_table"][r, tok // PAGE])
                exp_row = host_init[page * PAGE + tok % PAGE]
                if not np.array_equal(npz["dest_bytes"][i][:ROW_SRC], exp_row):
                    dest_ok = False
                    j = int(np.argmax(npz["dest_bytes"][i][:ROW_SRC] != exp_row))
                    dest_bad.append(
                        "%s:install%d@%d got=%s exp=%s"
                        % (side, dest_row, j, npz["dest_bytes"][i][j : j + 4].tolist(), exp_row[j : j + 4].tolist())
                    )
                if side == "opt" and npz["dest_bytes"][i][ROW_SRC:].any():
                    dest_ok = False
                    dest_bad.append("%s:pad%d" % (side, dest_row))
            else:
                if not np.array_equal(npz["dest_bytes"][i][:ROW_SRC], dst[dest_row, :ROW_SRC]):
                    dest_ok = False
                    dest_bad.append("%s:nofill%d" % (side, dest_row))
        for dest_row in probe["hit"]:
            i = rows_idx[dest_row]
            if not np.array_equal(npz["dest_bytes"][i][:ROW_SRC], dst[dest_row, :ROW_SRC]):
                dest_ok = False
                j = int(np.argmax(npz["dest_bytes"][i][:ROW_SRC] != dst[dest_row, :ROW_SRC]))
                dest_bad.append(
                    "%s:hit%d@%d got=%s exp=%s"
                    % (side, dest_row, j, npz["dest_bytes"][i][j : j + 4].tolist(), dst[dest_row, j : j + 4].tolist())
                )
        for dest_row in probe["tail"]:
            i = rows_idx[dest_row]
            if not np.array_equal(npz["dest_bytes"][i][:ROW_SRC], dst[dest_row, :ROW_SRC]):
                dest_ok = False
                dest_bad.append("%s:tail%d" % (side, dest_row))

    ok = same_in and out_ok and sm_ok and host_ok and dest_ok
    return dict(
        name=name,
        ok=ok,
        same_in=same_in,
        bad=bad,
        dmax=dmax,
        dmean=dmean,
        corr=corr,
        exact=exact,
        finite=finite,
        out_ok=out_ok,
        sm_ok=sm_ok,
        host_ok=host_ok,
        wp_oracle=wp_oracle,
        bytes_ok=bytes_ok,
        guard_ok=guard_ok,
        dest_ok=dest_ok,
        dest_bad=dest_bad[:6],
        rec=rec,
        bytes_dbg=bytes_dbg,
        host_md5=op_md5[:8],
        exp_md5=exp_md5[:8],
        verdict=verdict,
        deterministic=deterministic,
        gstats=gstats,
        _mat=mat,
    )


def main():
    ap = argparse.ArgumentParser(description="友商 sfa_offload(C8) vs 我方 sfa_offload_opt 全输出对拍")
    ap.add_argument("--case", action="append", default=[], help="可多次；格式见文件头")
    ap.add_argument("--matrix", action="store_true", help="旧内置 7 档（MTP=3/hit90/nofill）")
    ap.add_argument("--matrix2", action="store_true", help="全输出 30 例（nofill+fill+nocmt）")
    ap.add_argument("--mtp", type=int, choices=(0, 3), default=None, help="配合 --matrix2 过滤档位")
    ap.add_argument("--selfcheck-only", action="store_true", help="只造输入 + 打印自检表，不跑算子")
    ap.add_argument("--side", choices=("wp", "opt"), default=None, help="内部使用：只跑一侧")
    ap.add_argument("--rep", type=int, default=0, help="内部使用：第几次重复（>0 时 npz 加 .rN 后缀）")
    ap.add_argument(
        "--golden",
        action="store_true",
        help="三方对拍：额外算 fp32 CPU golden，按 ULP 判定 PASS(golden)/RACE/WRONG/NOISE",
    )
    ap.add_argument("--repeat", type=int, default=1, help="opt 侧重复跑 N 次（竞态指纹，N>=2 才有意义）")
    ap.add_argument("--ulp-k", type=float, default=2.0, help="golden 判据：允许的 fp16 ULP 数（默认 2）")
    ap.add_argument("--strict-atol", action="store_true", help="golden 模式下仍用旧 atol 判据盖过 golden 结论")
    ap.add_argument("--dump-diff", action="store_true", help="把逐 row×head 误差矩阵落 npz")
    ap.add_argument("--reuse", action="store_true", help="npz 已存在就跳过子进程，只重算分析")
    ap.add_argument(
        "--legacy-desc",
        action="store_true",
        help="回到旧口径：描述符 token 取自 oq（会与 swap 读源在 host 池上别名，B=64 不确定）",
    )
    ap.add_argument("--out", default="/tmp/sfa_cmp")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--atol", type=float, default=1e-4)
    ap.add_argument("--corr", type=float, default=0.9999)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--json", default="")
    ap.add_argument("--seed", type=int, default=2026, help="输入构造 seed（换 seed 可判别差异是否随数据漂移）")
    ap.add_argument("--opp-wp", default=os.environ.get("OPP_WP", "/workspace/opp_wp91"))
    ap.add_argument("--opp-opt", default=os.environ.get("OPP_OPT", "/workspace/opp_opt"))
    args = ap.parse_args()

    if args.side:
        try:
            p = parse_case(args.case[0])
            case = build_case(
                p["mtp"],
                p["hit"],
                p["miss_mode"],
                p["B"],
                p["layout"],
                seed=args.seed,
                nocmt=p["nocmt"],
                legacy_desc=args.legacy_desc,
            )
            od = os.path.join(args.out, args.side)
            os.makedirs(od, exist_ok=True)
            suffix = "" if args.rep == 0 else (".r%d" % args.rep)
            return run_side(args.side, case, os.path.join(od, args.case[0] + suffix + ".npz"), args.device)
        except Exception as exc:  # noqa: BLE001
            print("[side=%s] ERROR %s: %s" % (args.side, type(exc).__name__, exc), file=sys.stderr)
            return 2

    cases = list(args.case)
    if args.matrix:
        cases += ["mtp3_h090_nofill_B%d_identity" % B for B in BATCHES]
    if args.matrix2:
        mtps = (args.mtp,) if args.mtp is not None else (3, 0)
        for mtp in mtps:
            for mode in ("nofill", "fill"):
                cases += ["mtp%d_h090_%s_B%d_identity" % (mtp, mode, B) for B in BATCHES]
            cases += ["mtp%d_h090_nofill_B8_identity_nocmt" % mtp]
    if not cases:
        ap.error("至少给一个 --case / --matrix / --matrix2")

    if not args.selfcheck_only:
        for root, tag in ((args.opp_wp, "OPP_WP"), (args.opp_opt, "OPP_OPT")):
            if not os.path.isdir(os.path.join(root, "vendors", "custom_transformer")):
                print("[ERR] %s=%s 不是有效的 OPP 安装目录" % (tag, root), file=sys.stderr)
                return 2

    print("=== 友商(C8) vs 我方(opt) **全输出**对拍 ===")
    print("  比 attention_out + softmax 结构 + host KV 区（membership CURRENT_KV 描述符驱动）")
    print("  **不比 destination**（布局不同），但每侧做自检：fill=install 行有值 / nofill=一行不动")
    print(
        "  判据：maxdiff <= %.0e、corr >= %.4f、全 finite、输入 md5 全等、host 逐字节 == oracle\n"
        % (args.atol, args.corr)
    )

    if args.selfcheck_only:
        print("| case | rows | hit% | inst | hostW | +13=0 | +15=0 | pages | token | page | slot<seg | 别名读 | 判定 |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        bad = 0
        for name in cases:
            r = compare_one(name, args)
            q = r["rec"]
            print(
                "| %-30s | %d | %.2f | %d | %d | %d | %d | %d | %d..%d | %d..%d | %s | %d | %s |"
                % (
                    name,
                    q["rows"],
                    q["hit"] * 100,
                    q["inst"],
                    q["hostW"],
                    q["skip13"],
                    q["skip15"],
                    q["pages"],
                    q["tok_min"],
                    q["tok_max"],
                    q["pg_min"],
                    q["pg_max"],
                    "Y" if q["slot_max"] < q["seg"] else "N",
                    q.get("alias", 0),
                    "OK" if r["ok"] else "BAD",
                )
            )
            if not r["ok"]:
                bad += 1
                print("      -> %s" % "; ".join(r["errs"]))
        print("\n[input-audit] %d/%d OK" % (len(cases) - bad, len(cases)))
        return 0 if bad == 0 else 2

    if args.golden:
        print("  真值 = fp32 CPU golden（fp8 反量化 + QK^T + softmax + PV，P 落 fp16 与 kernel 一致）")
        print(
            "  判定：两侧对 golden 的 maxdiff 都 <= %.1e ⇒ PASS(golden)；"
            "自比不一致且超 %.1e ⇒ RACE；opt 超 8×atol 而 wp 不超 ⇒ WRONG" % (args.atol, args.atol)
        )
        print("  说明：ULP 列按**满量程格点**（整块最大幅值的 fp16 步长）计，逐元素 ULP 对近零元素无意义\n")
        print(
            "| case | 同源 | host | dest | opt↔golden(格点/max) | wp↔golden(格点/max) | opt↔wp(max) | 自比一致 | 判定 |"
        )
        print("|---|---|---|---|---|---|---|---|---|")
    else:
        print("| case | 同源 | out | softmax | host | dest自检 | maxdiff | corr | 判定 |")
        print("|---|---|---|---|---|---|---|---|---|")
    results = []
    for name in cases:
        r = compare_one(name, args)
        results.append(r)
        if "dmax" in r:
            g = r.get("gstats") or {}
            if args.golden and g:
                og, wg, ow = g["opt_golden"], g["wp_golden"], g["opt_wp"]
                print(
                    "| %-30s | %s | %s | %s | %.2f / %.3e | %.2f / %.3e | %.3e | %s | %s |"
                    % (
                        name,
                        "Y" if r["same_in"] else "N",
                        "Y" if r["host_ok"] else "N",
                        "Y" if r["dest_ok"] else "N",
                        og["max_ulp"],
                        og["maxdiff"],
                        wg["max_ulp"],
                        wg["maxdiff"],
                        ow["maxdiff"],
                        "Y" if g["deterministic"] else "N",
                        ("PASS" if r["ok"] else "FAIL") + " / " + g["verdict"],
                    )
                )
                _print_golden_detail(r, g)
                if args.dump_diff and r.get("_mat"):
                    dd = os.path.join(args.out, "diff")
                    os.makedirs(dd, exist_ok=True)
                    np.savez_compressed(
                        os.path.join(dd, name + ".npz"), **{k: v["rowhead"] for k, v in r["_mat"].items() if v}
                    )
            else:
                print(
                    "| %-30s | %s | %s | %s | %s | %s | %.6f | %.6f | %s |"
                    % (
                        name,
                        "Y" if r["same_in"] else "N",
                        "Y" if r["out_ok"] else "N",
                        "Y" if r["sm_ok"] else "N",
                        "Y" if r["host_ok"] else "N",
                        "Y" if r["dest_ok"] else "N",
                        r["dmax"],
                        r["corr"],
                        "PASS" if r["ok"] else "FAIL",
                    )
                )
            if not r["ok"]:
                detail = []
                if not r["host_ok"]:
                    detail.append(
                        "host opt=%s exp=%s wp_oracle=%s bytes=%s guard=%s"
                        % (r["host_md5"], r["exp_md5"], r["wp_oracle"], r["bytes_ok"], r["guard_ok"])
                    )
                    detail.append(r.get("bytes_dbg", ""))
                if not r["dest_ok"]:
                    detail.append("dest:" + ",".join(r["dest_bad"]))
                if r["bad"]:
                    detail.append("输入不一致:" + ",".join(r["bad"]))
                print("      -> %s" % "; ".join(detail))
        else:
            print("| %-30s | - | - | - | - | - | - | - | FAIL (%s) |" % (name, r.get("why", "?")))

    npass = sum(1 for r in results if r["ok"])
    print("\n[summary] %d/%d PASS" % (npass, len(results)))
    if args.json:
        os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
        clean = []
        for r in results:
            r = dict(r)
            r.pop("_mat", None)
            clean.append(r)
        with open(args.json, "w") as f:
            json.dump(
                dict(
                    atol=args.atol,
                    corr=args.corr,
                    golden=bool(args.golden),
                    ulp_k=args.ulp_k,
                    repeat=args.repeat,
                    results=clean,
                ),
                f,
                indent=1,
                default=str,
            )
        print("[json] %s" % args.json)
    return 0 if npass == len(results) else 1


if os.environ.get("SFA_DEST_656") == "1":
    ROW_DST = 656

# Evaluation extension: distinct physical page mappings for different requests.
_original_build_case = build_case


def build_case(*args, **kwargs):
    case = _original_build_case(*args, **kwargs)
    if os.environ.get("SFA_DISTINCT_REQUEST_PAGES") == "1":
        sm, m = case["small"], case["meta"]
        base = sm["host_block_table"][0, :READ_PAGES].copy()
        for r in range(m["rows"]):
            req = r // m["mf"]
            sm["host_block_table"][r, :READ_PAGES] = np.roll(base, req * 17)
        case["md5"]["host_block_table"] = _md5(sm["host_block_table"])
        m["host_row"] = sm["host_block_table"][np.arange(m["rows"]), m["token"] // PAGE] * PAGE + m["token"] % PAGE
    if os.environ.get("SFA_REVERSE_POOL_MAP") == "1":
        sm, m = case["small"], case["meta"]
        m["pool"] = m["B"] - 1 - m["pool"]
        sm["membership"][:, CTRL + 4] = m["pool"].astype(np.int16)
        case["md5"]["membership"] = _md5(sm["membership"])
    if os.environ.get("SFA_VARIABLE_MTP") == "1":
        sm, m = case["small"], case["meta"]
        selected = np.array(
            [req * m["mf"] + j for req in range(m["B"]) for j in range(1 + req % m["mf"])], dtype=np.int64
        )
        for name in [
            "membership",
            "offload_query",
            "query",
            "actual_seq_kv",
            "stable_prefix",
            "host_block_table",
            "block_table",
        ]:
            sm[name] = sm[name][selected].copy()
        for name in ["token", "slot", "mask", "gate13", "gate15", "host_row", "pool"]:
            m[name] = m[name][selected].copy()
        m["rows"] = len(selected)
        if not m["nocmt"]:
            m["mask"] = np.ones(len(selected), dtype=bool)
            m["mask"][-2:] = False
            m["gate13"] = np.zeros(len(selected), dtype=bool)
            m["gate15"] = np.zeros(len(selected), dtype=bool)
            m["gate13"][-2] = True
            m["gate15"][-1] = True
            sm["membership"][:, CTRL + 13] = (~m["gate13"]).astype(np.int16)
            sm["membership"][:, CTRL + 15] = np.where(m["mask"] | m["gate13"], MK_CURKV, 0)
        sm["actual_seq_q"] = np.arange(1, len(selected) + 1, dtype=np.int32)
        for name in sm:
            case["md5"][name] = _md5(sm[name])
        case["md5"]["desc"] = _md5(np.stack([m["token"], m["slot"], m["mask"].astype(np.int64)], axis=1))
    return case


if os.environ.get("SFA_BF16") == "1":
    _original_materialize = materialize

    def materialize(case):
        import torch

        src, dst, host, _ = _original_materialize(case)
        for array in (src, dst, host):
            valid = ~np.all(array == CANARY, axis=1)
            rope = array[valid, NOPE : NOPE + ROPE].copy().view(np.float16)
            array[valid, NOPE : NOPE + ROPE] = (
                torch.from_numpy(rope).to(torch.bfloat16).view(torch.uint8).numpy().reshape(-1, ROPE)
            )
        return src, dst, host, dict(src=_md5(src), dst=_md5(dst), host_init=_md5(host))

    _build_before_bf16 = build_case

    def build_case(*args, **kwargs):
        import torch

        c = _build_before_bf16(*args, **kwargs)
        c["small"]["query"] = torch.from_numpy(c["small"]["query"]).to(torch.bfloat16).float().numpy()
        c["md5"]["query"] = _md5(c["small"]["query"])
        return c


if os.environ.get("SFA_INVALID_QUERIES") == "1":
    _build_before_invalid = build_case

    def build_case(*args, **kwargs):
        c = _build_before_invalid(*args, **kwargs)
        c["small"]["offload_query"].fill(-1)
        c["small"]["membership"][:, ROUTE_OFF:CTRL] = 0
        c["md5"]["offload_query"] = _md5(c["small"]["offload_query"])
        c["md5"]["membership"] = _md5(c["small"]["membership"])
        return c


if __name__ == "__main__":
    sys.exit(main())
