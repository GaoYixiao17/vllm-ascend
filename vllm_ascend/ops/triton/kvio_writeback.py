# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Accepted-tail descriptor PUT planning and post-Wait dirty publication."""

from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.kvio_graph import latch_submission_error
from vllm_ascend.ops.triton.storage_block import accepted_prefix, completed_block


@triton.jit(do_not_specialize=["num_requests"])
def _plan_writeback(
    geometry,
    snapshot,
    tags,
    valid,
    dirty,
    request_pools,
    host_blocks,
    confirmed,
    sampled,
    io_nums,
    mr_ids,
    block_ids,
    offsets,
    storage_offsets,
    lengths,
    hash_table,
    error,
    remote_offsets,
    DIRECT: tl.constexpr,
    POOLS: tl.constexpr,
    PLANE_LAYERS: tl.constexpr,
    PAGE: tl.constexpr,
    num_requests,
    SAMPLE_WIDTH: tl.constexpr,
    SAMPLE_ROW_STRIDE: tl.constexpr,
    SAMPLE_COL_STRIDE: tl.constexpr,
    MAX_IO: tl.constexpr,
    SNAPSHOT_CAPACITY: tl.constexpr,
    PAGE_BLOCK: tl.constexpr,
    SAMPLE_BLOCK: tl.constexpr,
    REQUEST_BLOCK: tl.constexpr,
):
    # One program owns the dense descriptor prefix. Keep request metadata
    # scalar and reduce only contiguous token vectors: Ascend lowering cannot
    # handle the mixed broadcast/vector loop addresses used by a job vector.
    token_offset = tl.arange(0, PAGE_BLOCK)
    sample_column = tl.arange(0, SAMPLE_BLOCK)
    request_index = tl.arange(0, REQUEST_BLOCK)
    # Keep the duplicate-pool vector stable as requests finish. Inactive
    # capacity entries remain masked; tail batches need no new bucket kernel.
    all_pools = tl.load(request_pools + request_index, request_index < num_requests, other=-1)
    count = tl.full((), 0, tl.int64)
    dropped = tl.full((), 0, tl.int64)
    invalid = tl.full((), False, tl.int1)
    capacity: tl.constexpr = min(MAX_IO, SNAPSHOT_CAPACITY)
    for req in range(num_requests):
        pool = tl.load(request_pools + req).to(tl.int64)
        pool_ok = (pool >= 0) & (pool < POOLS)
        repeated = (request_index < num_requests) & (request_index != req) & (all_pools == pool)
        duplicate = tl.sum(repeated.to(tl.int32), 0) > 0
        invalid = invalid | ~pool_ok | duplicate
        confirmed_prefix = tl.load(confirmed + pool, pool_ok, other=0).to(tl.int64)
        samples = tl.load(
            sampled + req * SAMPLE_ROW_STRIDE + sample_column * SAMPLE_COL_STRIDE,
            sample_column < SAMPLE_WIDTH,
            other=-1,
        )
        prefix = accepted_prefix(confirmed_prefix, samples)
        for plane_layer in range(PLANE_LAYERS):
            mr = tl.load(geometry + plane_layer * 6)
            remote = tl.load(geometry + plane_layer * 6 + 1)
            pages = tl.load(geometry + plane_layer * 6 + 2)
            width = tl.load(geometry + plane_layer * 6 + 3)
            stride = tl.load(geometry + plane_layer * 6 + 4)
            for parity in range(2):
                state = (plane_layer * POOLS + pool) * 2 + parity
                logical = tl.load(tags + state, pool_ok, other=-1).to(tl.int64)
                changed = tl.load(dirty + state, pool_ok, other=0)
                present = tl.load(valid + state * PAGE + token_offset, pool_ok & (token_offset < PAGE), other=0)
                eligible = pool_ok & ~duplicate & (width > 0) & completed_block(logical, changed, prefix, present, PAGE)
                if eligible:
                    host = tl.load(host_blocks + pool * 2 + parity).to(tl.int64)
                    first = tl.load(geometry + plane_layer * 6 + 5) if DIRECT else 0
                    host_ok = (host >= first) & (host < pages)
                    invalid = invalid | ~host_ok
                    if host_ok:
                        if count < capacity:
                            local_token = pool * stride + stride - 3 * PAGE + parity * 2 * PAGE
                            block = 2 * (count + 1)
                            hashed = 2 * (block & (4 * MAX_IO - 2))
                            tl.store(mr_ids + count, mr)
                            if not DIRECT:
                                tl.store(block_ids + count, block)
                            tl.store(offsets + count, local_token * width)
                            if not DIRECT:
                                tl.store(storage_offsets + count, 0)
                            tl.store(lengths + count, PAGE * width)
                            if DIRECT:
                                tl.store(remote_offsets + count, remote + host * PAGE * width)
                            else:
                                tl.store(hash_table + hashed, block)
                                tl.store(hash_table + hashed + 1, remote + host * PAGE * width)
                                tl.store(hash_table + hashed + 2, 0)
                                tl.store(hash_table + hashed + 3, 0)
                            tl.store(snapshot + count * 3, state)
                            tl.store(snapshot + count * 3 + 1, logical)
                            tl.store(snapshot + count * 3 + 2, host)
                            count += 1
                        else:
                            dropped += 1
    tl.store(io_nums, count)
    tl.store(io_nums + 1, dropped)
    tl.store(error, tl.where(dropped > 0, -54, tl.where(invalid, -53, 0)))


@triton.jit
def _validate_completion(
    snapshot,
    tags,
    valid,
    dirty,
    host_blocks,
    io_nums,
    error,
    POOLS: tl.constexpr,
    PAGE: tl.constexpr,
    CAPACITY: tl.constexpr,
    PAGE_BLOCK: tl.constexpr,
):
    # The batch has completed, but no dirty state may be published until
    # all descriptor generations passed this independent validation kernel.
    token_offset = tl.arange(0, PAGE_BLOCK)
    count = tl.minimum(tl.load(io_nums), CAPACITY)
    invalid = tl.full((), False, tl.int1)
    for index in range(count):
        state = tl.load(snapshot + index * 3)
        logical = tl.load(snapshot + index * 3 + 1)
        host = tl.load(snapshot + index * 3 + 2)
        current_tag = tl.load(tags + state)
        current_host = tl.load(host_blocks + (state // 2 % POOLS) * 2 + state % 2)
        changed = tl.load(dirty + state)
        present = tl.load(valid + state * PAGE + token_offset, token_offset < PAGE, other=0)
        complete = tl.sum((present != 0).to(tl.int32), 0) == PAGE
        legal = (current_tag == logical) & (current_host == host) & (changed != 0) & complete
        invalid = invalid | ~legal
    previous = tl.load(error)
    tl.store(error, tl.where(previous != 0, previous, tl.where(invalid, -53, 0)))


@triton.jit
def _commit_writeback(
    snapshot,
    dirty,
    io_nums,
    lengths,
    error_latch,
    counters,
    CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
    RECORD_IO: tl.constexpr,
):
    count = tl.load(io_nums)
    success = tl.load(error_latch) == 0
    total_bytes = tl.full((), 0, tl.int64)
    # Full-model writeback can contain thousands of states. Keep the live
    # vector bounded instead of rounding the entire batch to an 8192-lane UB
    # allocation. One owner accumulates counters; validation and TP agreement
    # have already completed before this kernel may publish any clean state.
    if success:
        pending = tl.minimum(tl.maximum(count, 0), CAPACITY)
        for chunk in range(tl.cdiv(pending, BLOCK)):
            index = chunk * BLOCK + tl.arange(0, BLOCK)
            active = index < pending
            state = tl.load(snapshot + index * 3, active, other=0)
            tl.store(dirty + state, 0, active)
            if RECORD_IO:
                size = tl.load(lengths + index, active, other=0)
                total_bytes += tl.sum(size, 0)
    if RECORD_IO:
        tl.store(counters, tl.load(counters) + 1)
        tl.store(counters + 1, tl.load(counters + 1) + tl.where(success, count, 0))
        tl.store(counters + 2, tl.load(counters + 2) + total_bytes)


def plan_writeback(
    geometry,
    snapshot,
    tags,
    valid,
    dirty,
    request_pools,
    host_blocks,
    confirmed,
    sampled,
    workspace,
    pools,
    layers,
    page_size,
    num_requests,
):
    """Emit dense whole-page descriptors; never pre-copy the remote payload."""
    _plan_writeback[(1,)](
        geometry,
        snapshot,
        tags,
        valid,
        dirty,
        request_pools,
        host_blocks,
        confirmed,
        sampled,
        workspace.io_nums,
        workspace.mr_ids,
        workspace.block_ids if workspace.remote_offsets is None else workspace.mr_ids,
        workspace.mr_offsets,
        workspace.storage_offsets if workspace.remote_offsets is None else workspace.mr_ids,
        workspace.block_lengths,
        workspace.hash_table if workspace.remote_offsets is None else workspace.mr_ids,
        workspace.error_code,
        workspace.remote_offsets if workspace.remote_offsets is not None else workspace.mr_ids,
        workspace.remote_offsets is not None,
        pools,
        2 * layers,
        page_size,
        num_requests,
        sampled.shape[1],
        sampled.stride(0),
        sampled.stride(1),
        workspace.mr_ids.numel(),
        snapshot.shape[0],
        triton.next_power_of_2(page_size),
        triton.next_power_of_2(sampled.shape[1]),
        triton.next_power_of_2(max(pools, num_requests)),
    )


def validate_writeback(snapshot, tags, valid, dirty, host_blocks, workspace, error_latch, pools, page_size):
    """After Wait validate every generation; leave dirty unchanged for TP agreement."""
    capacity = min(snapshot.shape[0], workspace.mr_ids.numel())
    _validate_completion[(1,)](
        snapshot,
        tags,
        valid,
        dirty,
        host_blocks,
        workspace.io_nums,
        workspace.error_code,
        pools,
        page_size,
        capacity,
        triton.next_power_of_2(page_size),
    )
    latch_submission_error(workspace.error_code, error_latch)


def commit_writeback(snapshot, dirty, workspace, error_latch, counters, *, record_io=True):
    """Publish local dirty state after the caller's complete group error check."""
    capacity = min(snapshot.shape[0], workspace.mr_ids.numel())
    block = min(256, triton.next_power_of_2(capacity))
    _commit_writeback[(1,)](
        snapshot,
        dirty,
        workspace.io_nums,
        workspace.block_lengths,
        error_latch,
        counters,
        capacity,
        block,
        record_io,
    )
