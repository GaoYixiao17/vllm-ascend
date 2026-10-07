# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Device-side adapters between grouped DSA Lookup and external-plan SFA."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.rotary_embedding import get_cos_and_sin_mla, get_mla_rope_gather_inputs

_PROLOG_SLOT_BLOCK_SIZE = 128


@triton.jit
def _write_fused_current_kv(
    current_k,
    current_v,
    cache_k,
    cache_v,
    slots,
    query_count,
    K_DIM: tl.constexpr,
    V_DIM: tl.constexpr,
    K_BLOCK: tl.constexpr,
    V_BLOCK: tl.constexpr,
):
    token = tl.program_id(0)
    if token < tl.load(query_count):
        slot = tl.load(slots + token)
        kcol = tl.arange(0, K_BLOCK)
        kval = tl.load(current_k + token * K_DIM + kcol, kcol < K_DIM, other=0)
        tl.store(cache_k + slot * K_DIM + kcol, kval, kcol < K_DIM)
        if V_DIM > 0:
            vcol = tl.arange(0, V_BLOCK)
            vval = tl.load(current_v + token * V_DIM + vcol, vcol < V_DIM, other=0)
            tl.store(cache_v + slot * V_DIM + vcol, vval, vcol < V_DIM)


def write_fused_current_kv(current_k, current_v, cache_k, cache_v, slots, query_count):
    """Write only active query rows to 10K tail slots; padding has no sink."""
    k_dim, v_dim = cache_k.shape[-1], cache_v.shape[-1]
    _write_fused_current_kv[(slots.numel(),)](
        current_k,
        current_v,
        cache_k,
        cache_v,
        slots,
        query_count,
        k_dim,
        v_dim,
        triton.next_power_of_2(k_dim),
        triton.next_power_of_2(max(v_dim, 1)),
    )


@triton.jit
def _prolog_slots(
    mapping,
    request_ids,
    cumulative,
    positions,
    output,
    TOKENS: tl.constexpr,
    MAPPED_TOKENS: tl.constexpr,
    REQUESTS: tl.constexpr,
    WIDTH: tl.constexpr,
    SLOTS: tl.constexpr,
    STRIDE: tl.constexpr,
    POOLS: tl.constexpr,
    FUSED_LAYOUT: tl.constexpr,
    PAGE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = token < TOKENS
    mapped = valid & (token < MAPPED_TOKENS)
    req = tl.load(mapping + token, mapped, other=0).to(tl.int32)
    mapped = mapped & (req >= 0) & (req < REQUESTS)
    req = tl.minimum(tl.maximum(req, 0), REQUESTS - 1)
    start = tl.load(cumulative + tl.maximum(req - 1, 0), mapped & (req > 0), other=0)
    end = tl.load(cumulative + req, mapped, other=0)
    pool = tl.load(request_ids + req, mapped, other=0).to(tl.int32) - 1
    local = token - start
    active = mapped & (pool >= 0) & (pool < POOLS) & (local >= 0) & (local < WIDTH) & (token < end)
    if FUSED_LAYOUT:
        position = tl.load(positions + token, valid, other=-1).to(tl.int32)
        tail_base = STRIDE - 3 * PAGE
        active = active & (position >= 0)
        sink = token // WIDTH * STRIDE + tail_base + PAGE + token % PAGE
        hot = tl.where(
            active,
            tl.maximum(pool, 0) * STRIDE + tail_base + ((position // PAGE) % 2) * (2 * PAGE) + position % PAGE,
            sink,
        ).to(tl.int64)
    else:
        sink = token // WIDTH * STRIDE + SLOTS + WIDTH + token % WIDTH
        hot = tl.where(active, tl.maximum(pool, 0) * STRIDE + SLOTS + local, sink).to(tl.int64)
    tl.store(output + token, hot, valid)


def prolog_slots(
    mapping,
    request_ids,
    cumulative,
    tokens,
    width,
    slots,
    stride,
    pools,
    output=None,
    positions=None,
    fused_layout=False,
    page_size=0,
):
    """Map Prolog writes to stable pool tails, with distinct padding sinks."""
    if tokens <= 0 or tokens > pools * width or mapping.numel() == 0:
        raise ValueError("Prolog rows must fit the reserved current-KV slots")
    if fused_layout and (positions is None or positions.numel() != tokens or page_size <= 0):
        raise ValueError("10K Prolog requires one position per token and a positive block size")
    if output is None:
        output = torch.empty(tokens, dtype=torch.int64, device=mapping.device)
    elif (
        output.shape != (tokens,)
        or output.dtype != torch.int64
        or output.device != mapping.device
        or not output.is_contiguous()
    ):
        raise ValueError("Prolog slot output must be a contiguous int64 token vector on the mapping device")
    _prolog_slots[(triton.cdiv(tokens, _PROLOG_SLOT_BLOCK_SIZE),)](
        mapping,
        request_ids,
        cumulative,
        positions if positions is not None else mapping,
        output,
        tokens,
        mapping.numel(),
        request_ids.numel(),
        width,
        slots,
        stride,
        pools,
        fused_layout,
        page_size,
        _PROLOG_SLOT_BLOCK_SIZE,
    )
    return output


@triton.jit
def _store_current(
    k,
    v,
    raw_kv,
    weight,
    cos,
    sin,
    mapping,
    request_ids,
    cumulative,
    sequence_lengths,
    cache_k,
    cache_v,
    K_DIM: tl.constexpr,
    V_DIM: tl.constexpr,
    K_STRIDE: tl.constexpr,
    V_STRIDE: tl.constexpr,
    WIDTH: tl.constexpr,
    SLOTS: tl.constexpr,
    STRIDE: tl.constexpr,
    POOLS: tl.constexpr,
    FUSE_NORM_ROPE: tl.constexpr,
    RAW_STRIDE: tl.constexpr,
    COS_STRIDE: tl.constexpr,
    SIN_STRIDE: tl.constexpr,
    EPSILON: tl.constexpr,
    MAPPED_TOKENS: tl.constexpr,
    FUSED_LAYOUT: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    token = tl.program_id(0)
    mapped = token < MAPPED_TOKENS
    req = tl.load(mapping + token, mapped, other=0).to(tl.int32)
    start = tl.load(cumulative + tl.maximum(req - 1, 0), req > 0, other=0).to(tl.int32)
    end = tl.load(cumulative + req).to(tl.int32)
    pool = tl.load(request_ids + req).to(tl.int32) - 1
    local = token - start
    active = mapped & (pool >= 0) & (pool < POOLS) & (local >= 0) & (local < WIDTH) & (token < end)
    if FUSED_LAYOUT:
        history = tl.load(sequence_lengths + req).to(tl.int32) - (end - start)
        position = history + local
        active = active & (position >= 0)
        hot = (
            pool * STRIDE
            + STRIDE
            - 3 * PAGE_SIZE
            + ((position // PAGE_SIZE) % 2) * (2 * PAGE_SIZE)
            + position % PAGE_SIZE
        ).to(tl.int64)
    else:
        sink = token // WIDTH * STRIDE + SLOTS + WIDTH + token % WIDTH
        hot = tl.where(active, tl.maximum(pool, 0) * STRIDE + SLOTS + local, sink).to(tl.int64)
    kc = tl.arange(0, K_DIM)
    vc = tl.arange(0, V_DIM)
    if FUSE_NORM_ROPE:
        x = tl.load(raw_kv + token * RAW_STRIDE + kc).to(tl.float32)
        scale = tl.rsqrt(tl.sum(x * x, 0) / K_DIM + EPSILON)
        gamma = tl.load(weight + kc).to(tl.float32)
        kval = (x * scale * gamma).to(k.dtype.element_ty)
        # npu_interleave_rope consumes adjacent pairs and emits the even
        # coordinates followed by the odd coordinates.
        source = 2 * (vc % (V_DIM // 2)) + vc // (V_DIM // 2)
        rope_row = tl.load(raw_kv + token * RAW_STRIDE + K_DIM + vc).to(tl.float32)
        rope = tl.gather(rope_row, source, 0)
        partner = tl.gather(rope_row, source ^ 1, 0)
        c = tl.load(cos + token * COS_STRIDE + vc).to(tl.float32)
        s = tl.load(sin + token * SIN_STRIDE + vc).to(tl.float32)
        rotated = tl.where(vc < V_DIM // 2, -partner, partner)
        vval = (rope * c + rotated * s).to(v.dtype.element_ty)
        tl.store(k + token * K_STRIDE + kc, kval)
        tl.store(v + token * V_STRIDE + vc, vval)
    else:
        kval = tl.load(k + token * K_STRIDE + kc)
        vval = tl.load(v + token * V_STRIDE + vc)
    tl.store(cache_k + hot * K_DIM + kc, kval, active if FUSED_LAYOUT else True)
    tl.store(cache_v + hot * V_DIM + vc, vval, active if FUSED_LAYOUT else True)


def store_current(
    k,
    v,
    mapping,
    request_ids,
    cumulative,
    cache_k,
    cache_v,
    width,
    slots,
    norm_rope=None,
    sequence_lengths=None,
    fused_layout=False,
    page_size=0,
):
    """Produce current KV into the hot tail; offload SFA owns Host writeback."""
    kd, vd = cache_k.shape[-1], cache_v.shape[-1]
    if k.dtype not in (torch.float16, torch.bfloat16) or any(t.dtype != k.dtype for t in (v, cache_k, cache_v)):
        raise ValueError("Direct current KV stores require matching FP16 or BF16 caches")
    if kd <= 0 or vd <= 0 or (kd & (kd - 1)) or (vd & (vd - 1)):
        raise ValueError("Direct current KV stores require power-of-two dimensions")
    tokens = k.shape[0]
    if k.numel() != tokens * kd or v.numel() != tokens * vd or mapping.numel() == 0:
        raise ValueError("Current K/V must have matching rows and a nonempty request mapping")
    if tokens > cache_k.shape[0] * width:
        raise ValueError("Current KV padding exceeds the reserved sink capacity")
    if k.stride(-1) != 1 or v.stride(-1) != 1:
        raise ValueError("Current KV feature dimensions must be contiguous")
    if fused_layout and (sequence_lengths is None or sequence_lengths.numel() != request_ids.numel()):
        raise ValueError("Fused current KV stores require one sequence length per request")
    if fused_layout and page_size <= 0:
        raise ValueError("Fused current KV stores require a positive page size")
    raw, weight, cos, sin, epsilon = (k, k, v, v, 0.0) if norm_rope is None else norm_rope
    if norm_rope is not None:
        if raw.shape != (tokens, kd + vd) or raw.stride(-1) != 1 or weight.numel() != kd:
            raise ValueError("Fused KV generation requires single-head contiguous feature rows")
        if any(t.dtype != k.dtype or t.device != k.device for t in (raw, weight, cos, sin)):
            raise ValueError("Fused KV generation requires matching input devices and dtypes")
        if not weight.is_contiguous() or any(t.numel() != tokens * vd or not t.is_contiguous() for t in (cos, sin)):
            raise ValueError("Fused KV generation requires contiguous per-token RoPE tables")
    _store_current[(tokens,)](
        k,
        v,
        raw,
        weight,
        cos,
        sin,
        mapping,
        request_ids,
        cumulative,
        sequence_lengths if sequence_lengths is not None else cumulative,
        cache_k,
        cache_v,
        kd,
        vd,
        k.stride(0),
        v.stride(0),
        width,
        slots,
        cache_k.shape[1],
        cache_k.shape[0],
        norm_rope is not None,
        raw.stride(0),
        vd,
        vd,
        epsilon,
        mapping.numel(),
        fused_layout,
        page_size,
        enable_fp_fusion=False,
    )


@triton.jit
def _gather_cos_sin_with_prolog_slots(
    positions,
    cos_cache,
    sin_cache,
    cos,
    sin,
    slot_output,
    mapping,
    request_ids,
    cumulative,
    ROWS: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
    PREPARE_SLOTS: tl.constexpr,
    MAPPED_TOKENS: tl.constexpr,
    REQUESTS: tl.constexpr,
    WIDTH: tl.constexpr,
    SLOTS: tl.constexpr,
    STRIDE: tl.constexpr,
    POOLS: tl.constexpr,
    FUSED_LAYOUT: tl.constexpr,
    PAGE: tl.constexpr,
):
    row = tl.program_id(0)
    raw_position = tl.load(positions + row)
    position = raw_position
    position = tl.where(position < 0, position + ROWS, position)
    col = tl.arange(0, BLOCK)
    cv = tl.load(cos_cache + position * DIM + col, col < DIM, other=0)
    sv = tl.load(sin_cache + position * DIM + col, col < DIM, other=0)
    tl.store(cos + row * DIM + col, cv, col < DIM)
    tl.store(sin + row * DIM + col, sv, col < DIM)
    if PREPARE_SLOTS:
        mapped = row < MAPPED_TOKENS
        req = tl.load(mapping + row, mapped, other=0).to(tl.int32)
        mapped = mapped & (req >= 0) & (req < REQUESTS)
        req = tl.minimum(tl.maximum(req, 0), REQUESTS - 1)
        start = tl.load(cumulative + tl.maximum(req - 1, 0), mapped & (req > 0), other=0)
        end = tl.load(cumulative + req, mapped, other=0)
        pool = tl.load(request_ids + req, mapped, other=0).to(tl.int32) - 1
        local = row - start
        active = mapped & (pool >= 0) & (pool < POOLS) & (local >= 0) & (local < WIDTH) & (row < end)
        if FUSED_LAYOUT:
            tail_base = STRIDE - 3 * PAGE
            active = active & (raw_position >= 0)
            sink = row // WIDTH * STRIDE + tail_base + PAGE + row % PAGE
            hot = tl.where(
                active,
                tl.maximum(pool, 0) * STRIDE
                + tail_base
                + ((raw_position // PAGE) % 2) * (2 * PAGE)
                + raw_position % PAGE,
                sink,
            ).to(tl.int64)
        else:
            sink = row // WIDTH * STRIDE + SLOTS + WIDTH + row % WIDTH
            hot = tl.where(active, tl.maximum(pool, 0) * STRIDE + SLOTS + local, sink).to(tl.int64)
        tl.store(slot_output + row, hot)


def gather_cos_sin_with_prolog_slots(positions, cos_cache, sin_cache, outputs=None, prolog_slot_args=None):
    n = positions.numel()
    if prolog_slot_args is not None:
        slot_output, mapping, request_ids, cumulative, width, slots, stride, pools = prolog_slot_args[:8]
        fused_layout, page = prolog_slot_args[8:]
        if (
            slot_output.shape != (n,)
            or slot_output.dtype != torch.int64
            or not slot_output.is_contiguous()
            or slot_output.device != positions.device
            or not 1 <= width <= 4
            or n > pools * width
            or stride < slots + 2 * width
            or (fused_layout and page <= 0)
            or any(
                t.ndim != 1
                or not t.is_contiguous()
                or t.device != positions.device
                or t.dtype not in (torch.int32, torch.int64)
                for t in (mapping, request_ids, cumulative)
            )
        ):
            raise ValueError("Invalid metadata or output for fused Prolog slot preparation")
    if outputs is None:
        outputs = tuple(
            torch.empty((n, 1, 1, cos_cache.shape[-1]), device=cos_cache.device, dtype=cos_cache.dtype)
            for _ in range(2)
        )
    slot_args = prolog_slot_args or (positions, positions, positions, positions, 1, 0, 0, 0, False, 0)
    if n:
        _gather_cos_sin_with_prolog_slots[(n,)](
            positions,
            cos_cache,
            sin_cache,
            *outputs,
            *slot_args[:4],
            cos_cache.shape[0],
            cos_cache.shape[-1],
            triton.next_power_of_2(cos_cache.shape[-1]),
            prolog_slot_args is not None,
            slot_args[1].numel(),
            slot_args[2].numel(),
            *slot_args[4:],
        )
    return outputs


def get_cos_and_sin_with_prolog_slots(positions, use_cache, slot_args):
    """Gather RoPE and prepare offload hot-cache slots in one device launch."""
    gather_inputs = get_mla_rope_gather_inputs(positions, use_cache)
    if gather_inputs is not None:
        return gather_cos_sin_with_prolog_slots(positions, *gather_inputs, prolog_slot_args=slot_args)
    output, mapping, request_ids, cumulative, width, slots, stride, pools, fused_layout, page_size = slot_args
    prolog_slots(
        mapping,
        request_ids,
        cumulative,
        positions.numel(),
        width,
        slots,
        stride,
        pools,
        output=output,
        positions=positions,
        fused_layout=fused_layout,
        page_size=page_size,
    )
    return get_cos_and_sin_mla(positions, use_cache=use_cache)
