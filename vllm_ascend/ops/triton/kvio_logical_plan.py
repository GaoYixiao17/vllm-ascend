# SPDX-License-Identifier: Apache-2.0
"""Step-scoped logical miss translation shared by a Lookup group."""

from vllm.triton_utils import tl, triton


@triton.jit
def _logical(
    ranks,
    membership,
    query,
    prefix,
    table,
    ready,
    counts,
    errors,
    slots,
    sources,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    PAGE: tl.constexpr,
    HOT: tl.constexpr,
    HOST_PAGES: tl.constexpr,
    CAPACITY: tl.constexpr,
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
    tl.store(counts + segment, n)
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
            index = (base + i).to(tl.int64)
            active = (i < n) & ~invalid & legal & (index >= 0) & (index < CAPACITY)
            tl.store(slots + index, slot, active)
            tl.store(sources + index, page * PAGE + token % PAGE, active)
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


@triton.jit
def _dense(
    query,
    membership,
    prefix,
    table,
    ready,
    slots,
    sources,
    io,
    error,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    CONTROL: tl.constexpr,
    PAGE: tl.constexpr,
    HOT: tl.constexpr,
    HOST_PAGES: tl.constexpr,
):
    count = tl.full((), 0, tl.int64)
    invalid = tl.full((), False, tl.int1)
    for row in range(ROWS):
        base = row * (CONTROL + 16)
        pool = tl.load(membership + base + CONTROL + 4).to(tl.int64)
        stride = tl.load(membership + base + CONTROL + 6).to(tl.int64)
        tl.store(ready + base + CONTROL + 7, 0x5A52)
        for chunk in range(8):
            rank = chunk * 256 + tl.arange(0, 256)
            codes = tl.load(membership + base + CONTROL - 2048 + rank).to(tl.int32)
            tokens = tl.load(query + row * 2048 + rank).to(tl.int64)
            cut = tl.load(prefix + row)
            candidate = (codes < 0) & (tokens >= 0) & (tokens < cut)
            column = tokens // PAGE
            page = tl.load(table + row * COLS + column, candidate & (column >= 0) & (column < COLS), other=-1).to(
                tl.int64
            )
            slot = pool * stride - codes.to(tl.int64) - 1
            legal = (pool >= 0) & (stride > 0) & (codes != -32768)
            legal &= (column >= 0) & (column < COLS) & (page >= 0) & (page < HOST_PAGES)
            legal &= (slot >= 0) & (slot < HOT)
            invalid |= tl.sum((candidate & ~legal).to(tl.int32), 0) > 0
            miss = candidate & legal
            compact = tl.cumsum(miss.to(tl.int32), 0) - 1
            index = count + compact.to(tl.int64)
            tl.store(slots + index, slot, miss)
            tl.store(sources + index, page * PAGE + tokens % PAGE, miss)
            tl.store(ready + base + CONTROL - 2048 + rank, tl.where(miss, -codes, codes))
            count += tl.sum(miss.to(tl.int32), 0).to(tl.int64)
    tl.store(io, count)
    tl.store(io + 1, 0)
    tl.store(error, tl.where(invalid, -53, 0))


@triton.jit(do_not_specialize=["KM", "VM", "KR", "VR"])
def _bind(
    slots,
    sources,
    logical_io,
    logical_error,
    template,
    ready,
    mr,
    offsets,
    lengths,
    remote_offsets,
    io,
    error,
    latch,
    WORDS: tl.constexpr,
    KB: tl.constexpr,
    VB: tl.constexpr,
    KM: tl.int64,
    VM: tl.int64,
    KR: tl.int64,
    VR: tl.int64,
    LOGICAL: tl.constexpr,
    CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    n = tl.load(logical_io).to(tl.int64)
    previous = tl.load(latch)
    current = tl.load(logical_error)
    planes: tl.constexpr = 2 if VB else 1
    total = tl.maximum(n, 0) * planes
    status = tl.where(
        previous != 0, previous, tl.where((n < 0) | (n > LOGICAL), -53, tl.where(total > CAPACITY, -54, current))
    )
    if tl.program_id(0) == 0:
        tl.store(io, tl.minimum(total, CAPACITY))
        tl.store(io + 1, tl.maximum(total - CAPACITY, 0))
        tl.store(error, status)
        tl.store(latch, status)
    value = tl.load(template + i, i < WORDS, other=0)
    tl.store(ready + i, value, i < WORDS)
    active = (i < total) & (i < CAPACITY) & (status == 0)
    slot = tl.load(slots + i // planes, active, other=0).to(tl.int64)
    source = tl.load(sources + i // planes, active, other=0).to(tl.int64)
    is_value = (i % planes) != 0
    width = tl.where(is_value, VB, KB)
    tl.store(mr + i, tl.where(is_value, VM, KM), active)
    tl.store(offsets + i, slot * width, active)
    tl.store(lengths + i, width, active)
    tl.store(remote_offsets + i, tl.where(is_value, VR, KR) + source * width, active)


def translate(plan, ranks, query, membership, prefix, table, page, hot, host_pages, control):
    rows = query.shape[0]
    plan.ready.copy_(membership)
    if ranks is None:
        _dense[(1,)](
            query,
            membership,
            prefix,
            table,
            plan.ready,
            plan.slots,
            plan.sources,
            plan.io_nums,
            plan.error_code,
            rows,
            table.shape[1],
            control,
            page,
            hot,
            host_pages,
            debug=False,
            sanitize_overflow=False,
        )
    else:
        segments = triton.next_power_of_2(rows * 4)
        _logical[(rows * 4,)](
            ranks,
            membership,
            query,
            prefix,
            table,
            plan.ready,
            plan.counts,
            plan.errors,
            plan.slots,
            plan.sources,
            rows,
            table.shape[1],
            page,
            hot,
            host_pages,
            plan.slots.numel(),
            segments,
            debug=False,
            sanitize_overflow=False,
        )
        _publish[(1,)](
            plan.counts,
            plan.errors,
            plan.io_nums,
            plan.error_code,
            rows * 4,
            plan.slots.numel(),
            segments,
            debug=False,
            sanitize_overflow=False,
        )


def bind(workspace, plan, ready, key_mr, value_mr, host_k, host_v, k_bytes, v_bytes, latch):
    descriptors = min(workspace.mr_ids.numel(), plan.slots.numel() * (2 if v_bytes else 1))
    programs = triton.cdiv(max(ready.numel(), descriptors), 256)
    _bind[(programs,)](
        plan.slots,
        plan.sources,
        plan.io_nums,
        plan.error_code,
        plan.ready,
        ready,
        workspace.mr_ids,
        workspace.mr_offsets,
        workspace.block_lengths,
        workspace.remote_offsets,
        workspace.io_nums,
        workspace.error_code,
        latch,
        ready.numel(),
        k_bytes,
        v_bytes,
        key_mr,
        value_mr,
        host_k,
        host_v,
        plan.slots.numel(),
        workspace.mr_ids.numel(),
        256,
        debug=False,
        sanitize_overflow=False,
    )
