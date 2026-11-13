# SPDX-License-Identifier: Apache-2.0
"""Device descriptor planning for native KVIO transfers."""
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["HOST_K", "HOST_V", "KEY_MR", "VALUE_MR"])
def _plan(
    query,
    membership,
    prefix,
    table,
    ready,
    io_nums,
    mr_ids,
    block_ids,
    mr_offsets,
    lengths,
    hash_table,
    error_code,
    ROWS: tl.constexpr,
    COLUMNS: tl.constexpr,
    CONTROL: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HOT_TOKENS: tl.constexpr,
    HOST_PAGES: tl.constexpr,
    HOST_K: tl.int64,
    HOST_V: tl.int64,
    K_BYTES: tl.constexpr,
    V_BYTES: tl.constexpr,
    KEY_MR: tl.int64,
    VALUE_MR: tl.int64,
    MAX_IO: tl.constexpr,
):
    # One planner owns the complete descriptor prefix. This deliberately avoids
    # aligned atomic reservations followed by counter rollback and their holes.
    count = tl.full((), 0, tl.int64)
    dropped = tl.full((), 0, tl.int64)
    invalid = tl.full((), False, tl.int1)
    for row in range(ROWS):
        base = row * (CONTROL + 16)
        pool = tl.load(membership + base + CONTROL + 4).to(tl.int64)
        stride = tl.load(membership + base + CONTROL + 6).to(tl.int64)
        tl.store(ready + base + CONTROL + 7, 0x5A52)
        # Bound live vector storage while preserving descriptor order.
        for chunk in range(8):
            rank = chunk * 256 + tl.arange(0, 256)
            codes = tl.load(membership + base + CONTROL - 2048 + rank).to(tl.int32)
            tokens = tl.load(query + row * 2048 + rank).to(tl.int64)
            cut = tl.load(prefix + row)
            candidate = (codes < 0) & (tokens >= 0) & (tokens < cut)
            column = tokens // PAGE_SIZE
            page = tl.load(table + row * COLUMNS + column, candidate & (column >= 0) & (column < COLUMNS), other=-1).to(
                tl.int64
            )
            slot = pool * stride - codes.to(tl.int64) - 1
            legal = (
                (pool >= 0)
                & (stride > 0)
                & (codes != -32768)
                & (column >= 0)
                & (column < COLUMNS)
                & (page >= 0)
                & (page < HOST_PAGES)
                & (slot >= 0)
                & (slot < HOT_TOKENS)
            )
            invalid = invalid | (tl.sum((candidate & ~legal).to(tl.int32), 0) > 0)
            miss = candidate & legal
            compact = tl.cumsum(miss.to(tl.int32), 0) - 1
            misses = tl.sum(miss.to(tl.int32), 0).to(tl.int64)
            if V_BYTES > 0:
                planes: tl.constexpr = 2
            else:
                planes: tl.constexpr = 1
            available = (MAX_IO - count) // planes
            published = tl.minimum(misses, available)
            active = miss & (compact < available)
            index = count + compact.to(tl.int64) * planes
            source = page * PAGE_SIZE + tokens % PAGE_SIZE
            key_id = 2 * (index + 1)
            hash_offset = 2 * (key_id & (4 * MAX_IO - 2))
            tl.store(mr_ids + index, KEY_MR, active)
            tl.store(block_ids + index, key_id, active)
            tl.store(mr_offsets + index, slot * K_BYTES, active)
            tl.store(lengths + index, K_BYTES, active)
            tl.store(hash_table + hash_offset, key_id, active)
            tl.store(hash_table + hash_offset + 1, HOST_K + source * K_BYTES, active)
            tl.store(hash_table + hash_offset + 2, 0, active)
            tl.store(hash_table + hash_offset + 3, 0, active)
            if V_BYTES > 0:
                value_index = index + 1
                value_id = 2 * (value_index + 1)
                value_hash = 2 * (value_id & (4 * MAX_IO - 2))
                tl.store(mr_ids + value_index, VALUE_MR, active)
                tl.store(block_ids + value_index, value_id, active)
                tl.store(mr_offsets + value_index, slot * V_BYTES, active)
                tl.store(lengths + value_index, V_BYTES, active)
                tl.store(hash_table + value_hash, value_id, active)
                tl.store(hash_table + value_hash + 1, HOST_V + source * V_BYTES, active)
                tl.store(hash_table + value_hash + 2, 0, active)
                tl.store(hash_table + value_hash + 3, 0, active)
            tl.store(ready + base + CONTROL - 2048 + rank, tl.where(active, -codes, codes))
            count += published * planes
            dropped += (misses - published) * planes
    tl.store(io_nums, count)
    tl.store(io_nums + 1, dropped)
    tl.store(error_code, tl.where(dropped > 0, -54, tl.where(invalid, -53, 0)))


def plan(
    workspace,
    query,
    membership,
    prefix,
    table,
    key,
    ready,
    page_size,
    control,
    key_mr_id,
    value_mr_id,
    host_k,
    host_v,
    host_pages,
    k_bytes,
    v_bytes,
):
    _plan[(1,)](
        query,
        membership,
        prefix,
        table,
        ready,
        workspace.io_nums,
        workspace.mr_ids,
        workspace.block_ids,
        workspace.mr_offsets,
        workspace.block_lengths,
        workspace.hash_table,
        workspace.error_code,
        ROWS=query.shape[0],
        COLUMNS=table.shape[1],
        CONTROL=control,
        PAGE_SIZE=page_size,
        HOT_TOKENS=key.numel() * key.element_size() // k_bytes,
        HOST_PAGES=host_pages,
        HOST_K=host_k,
        HOST_V=host_v,
        K_BYTES=k_bytes,
        V_BYTES=v_bytes,
        KEY_MR=key_mr_id,
        VALUE_MR=value_mr_id,
        MAX_IO=workspace.mr_ids.numel(),
    )
