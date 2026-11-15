# SPDX-License-Identifier: Apache-2.0
"""Translate model logical ranges to the shared dense-slot descriptor ABI."""

from vllm.triton_utils import tl, triton


@triton.jit
def _translate(
    io,
    in_mr,
    in_local,
    in_remote,
    in_len,
    plan_error,
    errors,
    planes,
    regions,
    out_mr,
    out_slot,
    out_local,
    out_remote,
    out_len,
    CAP: tl.constexpr,
    PLANES: tl.constexpr,
    REGIONS: tl.constexpr,
    PUT: tl.constexpr,
    STEPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    count = tl.load(io)
    active = (i < CAP) & (i < count)
    mr = tl.load(in_mr + i, active, other=0)
    local = tl.load(in_local + i, active, other=0)
    remote = tl.load(in_remote + i, active, other=0)
    length = tl.load(in_len + i, active, other=0)
    lo = tl.full((BLOCK,), 0, tl.int32)
    hi = tl.full((BLOCK,), PLANES, tl.int32)
    # First plane with end > remote. Logarithmic in the number of model planes.
    for _ in range(STEPS):
        mid = (lo + hi) // 2
        end = tl.load(planes + mid * 4 + 1, mid < PLANES, other=0)
        right = (mid < PLANES) & (remote >= end)
        lo = tl.where(right, mid + 1, lo)
        hi = tl.where(~right, mid, hi)
    plane = tl.minimum(lo, PLANES - 1)
    start = tl.load(planes + plane * 4)
    end = tl.load(planes + plane * 4 + 1)
    first = tl.load(planes + plane * 4 + 2)
    block = tl.load(planes + plane * 4 + 3)
    offset = remote - start
    within = offset % block
    mr_ok = (mr >= 0) & (mr < REGIONS)
    safe_mr = tl.minimum(tl.maximum(mr, 0), REGIONS - 1)
    mapped = tl.load(regions + safe_mr * 3)
    base = tl.load(regions + safe_mr * 3 + 1)
    span = tl.load(regions + safe_mr * 3 + 2)
    invalid = ~mr_ok | (local < 0) | (length <= 0) | (length > span) | (local > span - length)
    invalid |= (remote < start) | (remote >= end) | (length > block) | (within > block - length)
    if PUT:
        invalid |= (within != 0) | (length != block)
    invalid_count = (count < 0) | (count > CAP) | (tl.load(io + 1) != 0)
    error = tl.load(plan_error)
    descriptor_error = tl.where(invalid_count, -54, tl.where(tl.sum((invalid & active).to(tl.int32), 0) > 0, -53, 0))
    error = tl.where(error != 0, error, descriptor_error)
    # Each program owns its status cell. Avoid atomic synchronization, which
    # disables Ascend AutoBlockify and is not safe for this Graph path.
    tl.store(errors + tl.program_id(0), error)
    tl.store(out_mr + i, mapped, active)
    tl.store(out_slot + i, first + offset // block, active)
    tl.store(out_local + i, base + local, active)
    tl.store(out_remote + i, within, active)
    tl.store(out_len + i, length, active)


@triton.jit
def _publish(errors, plan_error, latch, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    error = tl.min(tl.load(errors + i, i < N, other=0), 0)
    planned = tl.load(plan_error)
    error = tl.where(planned != 0, planned, error)
    prior = tl.load(latch)
    tl.store(latch, tl.where(prior != 0, prior, error))


def translate(ws, descriptors, planes, regions, latch, *, put):
    capacity = ws.mr_ids.numel()
    _translate[(triton.cdiv(capacity, 256),)](
        ws.io_nums,
        ws.mr_ids,
        ws.mr_offsets,
        ws.remote_offsets,
        ws.block_lengths,
        ws.error_code,
        ws.translation_errors,
        planes,
        regions,
        descriptors.cache_ids,
        descriptors.storage_ids,
        descriptors.cache_offsets,
        descriptors.storage_offsets,
        descriptors.lengths,
        capacity,
        planes.shape[0],
        regions.shape[0],
        put,
        (planes.shape[0] + 1).bit_length(),
        256,
        debug=False,
        sanitize_overflow=False,
    )
    programs = triton.cdiv(capacity, 256)
    _publish[(1,)](
        ws.translation_errors,
        ws.error_code,
        latch,
        programs,
        triton.next_power_of_2(programs),
        debug=False,
        sanitize_overflow=False,
    )
