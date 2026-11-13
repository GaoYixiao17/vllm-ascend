# SPDX-License-Identifier: Apache-2.0
"""Convert Lookup-exported miss ranks to URMA descriptors without a TopK scan."""

from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["KM", "VM", "KR", "VR"])
def _emit(
    ranks,
    membership,
    query,
    prefix,
    table,
    ready,
    counts,
    errors,
    mr_ids,
    blocks,
    offsets,
    lengths,
    hashes,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    PAGE: tl.constexpr,
    HOT: tl.constexpr,
    HOST_PAGES: tl.constexpr,
    CAPACITY: tl.constexpr,
    KM: tl.int64,
    VM: tl.int64,
    KB: tl.constexpr,
    VB: tl.constexpr,
    KR: tl.int64,
    VR: tl.int64,
    SEGMENTS: tl.constexpr,
):
    segment = tl.program_id(0)
    row, half, sub = segment // 4, (segment % 4) // 2, segment % 2
    all_segments = tl.arange(0, SEGMENTS)
    heads = (all_segments // 4) * 2096 + ((all_segments % 4) // 2) * 16
    c = tl.load(membership + heads + 8 + (all_segments % 2) * 2, all_segments < ROWS * 4, other=0).to(tl.int32)
    # int32 counts are stored as two int16 words. Budgets are <=1024.
    n = tl.load(membership + row * 2096 + half * 16 + 8 + sub * 2).to(tl.int32)
    width = tl.load(membership + row * 2096 + half * 16 + 14).to(tl.int32)
    base = tl.sum(tl.where(all_segments < segment, c, 0), 0)
    c_ok = tl.sum(((all_segments < ROWS * 4) & ((c < 0) | (c > 1024))).to(tl.int32), 0) == 0
    marker = tl.load(membership + row * 2096 + half * 16 + 1)
    planes: tl.constexpr = 2 if VB else 1
    tl.store(counts + segment, n * planes)
    invalid = ~c_ok | (marker != 0x5A4E) | (n < 0) | (n > 1024)
    invalid |= (n > 0) & (((width != 512) & (width != 1024)) | (n > width) | ((sub == 1) & (width == 1024)))
    if n > 0:
        for chunk in range(tl.cdiv(tl.minimum(n, 1024), 256)):
            i = chunk * 256 + tl.arange(0, 256)
            rank = tl.load(
                ranks + row * 2048 + half * 1024 + sub * tl.minimum(tl.maximum(width, 0), 1024) + i,
                (i < n) & ~invalid,
                other=0,
            )
            rank_ok = (rank >= 0) & (rank < 2048)
            token = tl.load(query + row * 2048 + rank, (i < n) & rank_ok & ~invalid, other=-1).to(tl.int64)
            code = tl.load(membership + row * 2096 + 32 + rank, (i < n) & rank_ok & ~invalid, other=0).to(tl.int32)
            pool = tl.load(membership + row * 2096 + 2084).to(tl.int64)
            stride = tl.load(membership + row * 2096 + 2086).to(tl.int64)
            cut = tl.load(prefix + row)
            column = token // PAGE
            page = tl.load(
                table + row * COLS + column, (i < n) & ~invalid & (column >= 0) & (column < COLS), other=-1
            ).to(tl.int64)
            slot = pool * stride - code.to(tl.int64) - 1
            legal = rank_ok & (code < 0) & (code != -32768) & (token >= 0) & (token < cut)
            legal &= (pool >= 0) & (stride > 0) & (column >= 0) & (column < COLS)
            legal &= (page >= 0) & (page < HOST_PAGES) & (slot >= 0) & (slot < HOT)
            invalid |= tl.sum(((i < n) & ~legal).to(tl.int32), 0) > 0
            index = (base + i).to(tl.int64) * planes
            active = (i < n) & ~invalid & legal & (index >= 0) & (index + planes <= CAPACITY)
            source = page * PAGE + token % PAGE
            key = 2 * (index + 1)
            hashed = 2 * (key & (4 * CAPACITY - 2))
            tl.store(mr_ids + index, KM, active)
            tl.store(blocks + index, key, active)
            tl.store(offsets + index, slot * KB, active)
            tl.store(lengths + index, KB, active)
            tl.store(hashes + hashed, key, active)
            tl.store(hashes + hashed + 1, KR + source * KB, active)
            tl.store(hashes + hashed + 2, 0, active)
            tl.store(hashes + hashed + 3, 0, active)
            if VB:
                value = index + 1
                key_v = 2 * (value + 1)
                hashed_v = 2 * (key_v & (4 * CAPACITY - 2))
                tl.store(mr_ids + value, VM, active)
                tl.store(blocks + value, key_v, active)
                tl.store(offsets + value, slot * VB, active)
                tl.store(lengths + value, VB, active)
                tl.store(hashes + hashed_v, key_v, active)
                tl.store(hashes + hashed_v + 1, VR + source * VB, active)
                tl.store(hashes + hashed_v + 2, 0, active)
                tl.store(hashes + hashed_v + 3, 0, active)
            tl.store(ready + row * 2096 + 32 + rank, -code, active & rank_ok)
    if segment % 4 == 0:
        tl.store(ready + row * 2096 + 2087, 0x5A52)
    tl.store(errors + segment, invalid.to(tl.int32))


@triton.jit
def _publish(counts, errors, io, error, N: tl.constexpr, CAPACITY: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    total = tl.sum(tl.load(counts + i, i < N, other=0).to(tl.int64), 0)
    invalid = tl.sum(tl.load(errors + i, i < N, other=0), 0) > 0
    overflow = total > CAPACITY
    tl.store(io, tl.minimum(total, CAPACITY))
    tl.store(io + 1, tl.maximum(total - CAPACITY, 0))
    tl.store(error, tl.where(overflow, -54, tl.where(invalid, -53, 0)))


def plan(
    workspace,
    miss_ranks,
    query,
    membership,
    prefix,
    table,
    key,
    ready,
    page_size,
    key_mr,
    value_mr,
    host_k,
    host_v,
    host_pages,
    k_bytes,
    v_bytes,
    counts,
    errors,
):
    rows = query.shape[0]
    segments = triton.next_power_of_2(rows * 4)
    _emit[(rows * 4,)](
        miss_ranks,
        membership,
        query,
        prefix,
        table,
        ready,
        counts,
        errors,
        workspace.mr_ids,
        workspace.block_ids,
        workspace.mr_offsets,
        workspace.block_lengths,
        workspace.hash_table.view(-1),
        rows,
        table.shape[1],
        page_size,
        key.numel() * key.element_size() // k_bytes,
        host_pages,
        workspace.mr_ids.numel(),
        key_mr,
        value_mr,
        k_bytes,
        v_bytes,
        host_k,
        host_v,
        segments,
        debug=False,
        sanitize_overflow=False,
    )
    _publish[(1,)](
        counts,
        errors,
        workspace.io_nums,
        workspace.error_code,
        rows * 4,
        workspace.mr_ids.numel(),
        segments,
        debug=False,
    )
