# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Device-side adapters between grouped DSA Lookup and external-plan SFA."""

import torch
from vllm.triton_utils import tl, triton

_PREFETCH_ROWS = 8
_PROLOG_SLOT_BLOCK_SIZE = 128


@triton.jit
def _gather_followers(
    query,
    member,
    prefix,
    table,
    cache_k,
    cache_v,
    host_k,
    host_v,
    TOPK: tl.constexpr,
    MEMBER: tl.constexpr,
    CONTROL: tl.constexpr,
    PAGES: tl.constexpr,
    PAGE: tl.constexpr,
    STRIDE: tl.constexpr,
    KD: tl.constexpr,
    VD: tl.constexpr,
    ROWS: tl.constexpr,
    KB: tl.constexpr,
    VB: tl.constexpr,
):
    token = tl.program_id(0)
    hk = host_k.to(tl.pointer_type(cache_k.dtype.element_ty))
    hv = host_v.to(tl.pointer_type(cache_k.dtype.element_ty))
    # Full contiguous row stores avoid compiler-generated cross-block locks,
    # whose synchronous initialization is incompatible with GLOBAL capture.
    for offset in range(ROWS):
        rank = tl.program_id(1) * ROWS + offset
        q = tl.load(query + token * TOPK + rank)
        enc = tl.load(member + token * MEMBER + CONTROL - TOPK + rank).to(tl.int32)
        cut = tl.load(prefix + token)
        if (enc < 0) & (q >= 0) & (q < cut) & (q // PAGE < PAGES):
            page = tl.load(table + token * PAGES + q // PAGE).to(tl.int64)
            src_slot = page * PAGE + q % PAGE
            pool = tl.load(member + token * MEMBER + CONTROL + 4).to(tl.int64)
            dst_slot = pool * STRIDE - enc - 1
            kc = tl.arange(0, KB)
            k = tl.load(hk + src_slot * KD + kc, kc < KD, other=0)
            tl.store(cache_k + dst_slot * KD + kc, k, kc < KD)
            if VD > 0:
                vc = tl.arange(0, VB)
                v = tl.load(hv + src_slot * VD + vc, vc < VD, other=0)
                tl.store(cache_v + dst_slot * VD + vc, v, vc < VD)


def prefetch_kv(query, membership, prefix, host_table, host_k, host_v, cache_k, cache_v, page_size, control):
    """Copy historical misses directly from the existing mapped Host KV pool."""
    k_dim, v_dim = cache_k.shape[-1], cache_v.shape[-1]
    if cache_k.dtype not in (torch.bfloat16, torch.int8) or any(
        t.dtype != cache_k.dtype for t in (host_k, host_v, cache_v)
    ):
        raise ValueError("Gather requires matching BF16 or packed INT8 Host and device KV")
    if k_dim <= 0 or v_dim < 0:
        raise ValueError("Gather requires positive K and nonnegative V dimensions")
    if query.shape[1] % _PREFETCH_ROWS:
        raise ValueError("Follower Gather requires TopK divisible by eight")
    _gather_followers[(query.shape[0], query.shape[1] // _PREFETCH_ROWS)](
        query,
        membership,
        prefix,
        host_table,
        cache_k,
        cache_v,
        host_k.data_ptr(),
        host_v.data_ptr(),
        query.shape[1],
        membership.shape[-1],
        control,
        host_table.shape[1],
        page_size,
        cache_k.shape[1],
        k_dim,
        v_dim,
        _PREFETCH_ROWS,
        triton.next_power_of_2(k_dim),
        triton.next_power_of_2(max(v_dim, 1)),
    )


@triton.jit
def _prolog_slots(
    mapping,
    request_ids,
    cumulative,
    output,
    TOKENS: tl.constexpr,
    MAPPED_TOKENS: tl.constexpr,
    WIDTH: tl.constexpr,
    SLOTS: tl.constexpr,
    STRIDE: tl.constexpr,
    POOLS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = token < TOKENS
    mapped = valid & (token < MAPPED_TOKENS)
    req = tl.load(mapping + token, mapped, other=0).to(tl.int32)
    start = tl.load(cumulative + tl.maximum(req - 1, 0), mapped & (req > 0), other=0)
    end = tl.load(cumulative + req, mapped, other=0)
    pool = tl.load(request_ids + req, mapped, other=0).to(tl.int32) - 1
    local = token - start
    active = mapped & (pool >= 0) & (pool < POOLS) & (local >= 0) & (local < WIDTH) & (token < end)
    sink = token // WIDTH * STRIDE + SLOTS + WIDTH + token % WIDTH
    hot = tl.where(active, tl.maximum(pool, 0) * STRIDE + SLOTS + local, sink).to(tl.int64)
    tl.store(output + token, hot, valid)


def prolog_slots(mapping, request_ids, cumulative, tokens, width, slots, stride, pools, output=None):
    """Map Prolog writes to stable pool tails, with distinct padding sinks."""
    if tokens <= 0 or tokens > pools * width or mapping.numel() == 0:
        raise ValueError("Prolog rows must fit the reserved current-KV slots")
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
        output,
        tokens,
        mapping.numel(),
        width,
        slots,
        stride,
        pools,
        _PROLOG_SLOT_BLOCK_SIZE,
    )
    return output


@triton.jit
def _write_prolog_host(
    cache_k,
    cache_v,
    hot_slots,
    host_slots,
    host_k,
    host_v,
    K_DIM: tl.constexpr,
    V_DIM: tl.constexpr,
    MAPPED_TOKENS: tl.constexpr,
    HOST_TOKENS: tl.constexpr,
    HOST_CAPACITY: tl.constexpr,
    K_BLOCK: tl.constexpr,
    V_BLOCK: tl.constexpr,
):
    token = tl.program_id(0)
    slot = tl.load(host_slots + token, (token < MAPPED_TOKENS) & (token < HOST_TOKENS), other=-1).to(tl.int64)
    if (slot >= 0) & (slot < HOST_CAPACITY):
        hot = tl.load(hot_slots + token)
        kc = tl.arange(0, K_BLOCK)
        k = tl.load(cache_k + hot * K_DIM + kc, kc < K_DIM, other=0)
        hk = host_k.to(tl.pointer_type(cache_k.dtype.element_ty))
        tl.store(hk + slot * K_DIM + kc, k, kc < K_DIM)
        if V_DIM > 0:
            vc = tl.arange(0, V_BLOCK)
            v = tl.load(cache_v + hot * V_DIM + vc, vc < V_DIM, other=0)
            hv = host_v.to(tl.pointer_type(cache_v.dtype.element_ty))
            tl.store(hv + slot * V_DIM + vc, v, vc < V_DIM)


def write_prolog_host(cache_k, cache_v, hot_slots, host_slots, host_k, host_v, mapped_tokens):
    """Commit Prolog's current KV into the manager's existing mapped Host pool."""
    kd, vd = cache_k.shape[-1], cache_v.shape[-1]
    if not all(t.is_contiguous() for t in (cache_k, cache_v, hot_slots, host_slots)):
        raise ValueError("Prolog writeback requires contiguous caches and slot vectors")
    if kd <= 0 or vd < 0:
        raise ValueError("Prolog writeback requires positive K and nonnegative V dimensions")
    if any(t.dtype != cache_k.dtype for t in (cache_v, host_k, host_v)):
        raise ValueError("Prolog writeback requires matching cache dtypes")
    if vd and host_k.numel() // kd != host_v.numel() // vd:
        raise ValueError("Host K/V capacities must match")
    _write_prolog_host[(hot_slots.numel(),)](
        cache_k,
        cache_v,
        hot_slots,
        host_slots,
        host_k.data_ptr(),
        host_v.data_ptr(),
        kd,
        vd,
        mapped_tokens,
        host_slots.numel(),
        host_k.numel() // kd,
        triton.next_power_of_2(kd),
        triton.next_power_of_2(max(vd, 1)),
    )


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
    host_slots,
    cache_k,
    cache_v,
    host_k,
    host_v,
    K_DIM: tl.constexpr,
    V_DIM: tl.constexpr,
    K_STRIDE: tl.constexpr,
    V_STRIDE: tl.constexpr,
    WIDTH: tl.constexpr,
    SLOTS: tl.constexpr,
    STRIDE: tl.constexpr,
    POOLS: tl.constexpr,
    HOST_CAPACITY: tl.constexpr,
    WRITE_HOST: tl.constexpr,
    FUSE_NORM_ROPE: tl.constexpr,
    RAW_STRIDE: tl.constexpr,
    COS_STRIDE: tl.constexpr,
    SIN_STRIDE: tl.constexpr,
    EPSILON: tl.constexpr,
    MAPPED_TOKENS: tl.constexpr,
    HOST_TOKENS: tl.constexpr,
):
    token = tl.program_id(0)
    mapped = token < MAPPED_TOKENS
    req = tl.load(mapping + token, mapped, other=0).to(tl.int32)
    start = tl.load(cumulative + tl.maximum(req - 1, 0), req > 0, other=0).to(tl.int32)
    end = tl.load(cumulative + req).to(tl.int32)
    pool = tl.load(request_ids + req).to(tl.int32) - 1
    local = token - start
    active = mapped & (pool >= 0) & (pool < POOLS) & (local >= 0) & (local < WIDTH) & (token < end)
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
    tl.store(cache_k + hot * K_DIM + kc, kval)
    tl.store(cache_v + hot * V_DIM + vc, vval)
    if WRITE_HOST:
        slot = tl.load(host_slots + token, mapped & (token < HOST_TOKENS), other=-1).to(tl.int64)
        if (slot >= 0) & (slot < HOST_CAPACITY):
            hk = host_k.to(tl.pointer_type(k.dtype.element_ty))
            hv = host_v.to(tl.pointer_type(v.dtype.element_ty))
            tl.store(hk + slot * K_DIM + kc, kval)
            tl.store(hv + slot * V_DIM + vc, vval)


def store_current(
    k,
    v,
    mapping,
    request_ids,
    cumulative,
    host_slots,
    cache_k,
    cache_v,
    host_k,
    host_v,
    width,
    slots,
    write_host,
    norm_rope=None,
):
    """Write current KV to the reserved tail and the existing mapped Host pool.

    Whole-row stores preserve Graph capture compatibility. The caller supplies
    unique valid Host slots and request-major rows, with at most width queries
    per request. Only TP0 writes the replicated Host payload.
    """
    kd, vd = cache_k.shape[-1], cache_v.shape[-1]
    if k.dtype not in (torch.float16, torch.bfloat16) or any(
        t.dtype != k.dtype for t in (v, cache_k, cache_v, host_k, host_v)
    ):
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
    if host_k.numel() // kd != host_v.numel() // vd:
        raise ValueError("Host K/V capacities must match")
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
        host_slots,
        cache_k,
        cache_v,
        host_k.data_ptr(),
        host_v.data_ptr(),
        kd,
        vd,
        k.stride(0),
        v.stride(0),
        width,
        slots,
        cache_k.shape[1],
        cache_k.shape[0],
        host_k.numel() // kd,
        write_host,
        norm_rope is not None,
        raw.stride(0),
        vd,
        vd,
        epsilon,
        mapping.numel(),
        host_slots.numel(),
        enable_fp_fusion=False,
    )
