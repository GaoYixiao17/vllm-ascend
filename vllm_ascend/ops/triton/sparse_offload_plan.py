# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Device-side adapters between grouped DSA Lookup and external-plan SFA."""

import torch
from vllm.triton_utils import tl, triton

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


# Partial batches and individual MTP iterations change these bounds. Keep them
# runtime scalars instead of compiling a planning kernel for every tail shape.
@triton.jit(do_not_specialize=["TOKENS", "ACTUAL", "COPY", "MAPPED", "REQUESTS"])
def _prepare_positions_and_prolog_slots(
    source,
    previous,
    positions,
    mapping,
    request_ids,
    cumulative,
    computed_tokens,
    query_offsets,
    slots,
    TOKENS,
    ACTUAL,
    COPY,
    MAPPED,
    REQUESTS,
    WIDTH: tl.constexpr,
    STRIDE: tl.constexpr,
    POOLS: tl.constexpr,
    PAGE: tl.constexpr,
    MAIN: tl.constexpr,
    ADVANCE: tl.constexpr,
    MAX_POSITION: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mapped = (row < TOKENS) & (row < MAPPED)
    req = tl.load(mapping + row, mapped, other=-1).to(tl.int32)
    valid_req = mapped & (req >= 0) & (req < REQUESTS)
    req = tl.maximum(tl.minimum(req, REQUESTS - 1), 0)
    if MAIN:
        position = tl.load(computed_tokens + req, (row < ACTUAL) & valid_req, other=0).to(tl.int32)
        position += tl.load(query_offsets + row, row < ACTUAL, other=0).to(tl.int32)
    else:
        position = tl.load(source + row, row < ACTUAL, other=0).to(tl.int32)
        if ADVANCE:
            position += 1
            tl.store(source + row, position, row < ACTUAL)
        if MAX_POSITION > 0:
            position = tl.where(position >= MAX_POSITION, 0, position)
    old_position = tl.load(previous + row, (row >= ACTUAL) & (row < COPY), other=0).to(tl.int32)
    position = tl.where(row < ACTUAL, position, old_position)
    tl.store(positions + row, position, row < COPY)
    start = tl.load(cumulative + tl.maximum(req - 1, 0), valid_req & (req > 0), other=0)
    end = tl.load(cumulative + req, valid_req, other=0)
    pool = tl.load(request_ids + req, valid_req, other=0).to(tl.int32) - 1
    local = row - start
    active = valid_req & (pool >= 0) & (pool < POOLS) & (local >= 0) & (local < WIDTH)
    active &= (row < end) & (position >= 0)
    tail = STRIDE - 3 * PAGE
    sink = row // WIDTH * STRIDE + tail + PAGE + row % PAGE
    hot = pool * STRIDE + tail + ((position // PAGE) % 2) * (2 * PAGE) + position % PAGE
    tl.store(slots + row, tl.where(active, hot, sink).to(tl.int64), row < TOKENS)


def prepare_positions_and_prolog_slots(
    source,
    previous,
    positions,
    slot_args,
    actual_tokens,
    *,
    computed_tokens=None,
    query_offsets=None,
    advance=False,
    max_position=0,
    copy_tokens=None,
):
    """Prepare 10K tail slots while producing the existing position buffer."""
    slots, mapping, request_ids, cumulative, width, _, stride, pools, fused, page = slot_args
    if not fused:
        raise ValueError("Position fusion requires the 10K cache layout")
    copied = actual_tokens if copy_tokens is None else copy_tokens
    count = max(slots.numel(), copied)
    if count:
        _prepare_positions_and_prolog_slots[(triton.cdiv(count, _PROLOG_SLOT_BLOCK_SIZE),)](
            source,
            previous,
            positions,
            mapping,
            request_ids,
            cumulative,
            computed_tokens if computed_tokens is not None else source,
            query_offsets if query_offsets is not None else source,
            slots,
            slots.numel(),
            actual_tokens,
            copied,
            mapping.numel(),
            request_ids.numel(),
            width,
            stride,
            pools,
            page,
            computed_tokens is not None,
            advance,
            max_position,
            _PROLOG_SLOT_BLOCK_SIZE,
        )
    return slots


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


# The descriptor loop has identical semantics for every active request count.
@triton.jit(do_not_specialize=["MR", "REMOTE", "TASKS"])
def _prepare_tail_pages(
    cache,
    host_address,
    ids,
    lengths,
    cumulative,
    tags,
    valid,
    dirty,
    errors,
    confirmed,
    origin,
    request_pools,
    host_blocks,
    native_count,
    native_mrs,
    native_blocks,
    native_offsets,
    native_lengths,
    native_hash,
    native_error,
    native_remote_offsets,
    NATIVE: tl.constexpr,
    DIRECT: tl.constexpr,
    TASKS,
    MR,
    REMOTE,
    BYTES: tl.constexpr,
    CAPACITY: tl.constexpr,
    HOST_PAGES: tl.constexpr,
    DIM: tl.constexpr,
    STRIDE: tl.constexpr,
    PAGE: tl.constexpr,
    POOLS: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    TABLE_STRIDE: tl.constexpr,
    host_table,
    PUBLISH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One native program owns the complete descriptor prefix. Avoid the A5
    # compiler's global atomic lock across repeated tail-preparation launches.
    # Local copies keep their existing parallel request/parity grid.
    for task in range(TASKS):
        if NATIVE:
            req, parity = task // 2, task % 2
        else:
            req, parity = tl.program_id(0), tl.program_id(1)
        pool = tl.load(ids + req).to(tl.int32) - 1
        begin = tl.load(cumulative + req - 1, req > 0, other=0)
        end = tl.load(cumulative + req)
        length = tl.load(lengths + req).to(tl.int32)
        active = (pool >= 0) & (pool < POOLS) & (end > begin)
        if PUBLISH:
            if parity == 0:
                tl.store(request_pools + req, tl.where(active, pool, -1))
        if (pool >= 0) & (pool < POOLS) & (end > begin):
            prefix = length - (end - begin)
            initial = tl.load(origin + pool)
            if initial < 0:
                initial = prefix
            if PUBLISH:
                if parity == 0:
                    tl.store(origin + pool, initial)
                    tl.store(confirmed + pool, prefix)
            last = tl.maximum(length - 1, 0) // PAGE
            if PUBLISH:
                logical_host = last - (last % 2 != parity).to(tl.int32)
                host_block = tl.load(host_table + req * TABLE_STRIDE + logical_host, logical_host >= 0, other=-1)
                tl.store(host_blocks + pool * 2 + parity, host_block)
            first = tl.maximum(prefix, 0) // PAGE
            logical = tl.where(first % 2 == parity, first, first + 1)
            state = pool * 2 + parity
            previous = tl.load(tags + state)
            if (logical <= last) & (previous != logical):
                pending = tl.load(dirty + state)
                if (previous >= 0) & (pending != 0):
                    tl.store(errors + pool, 1)
                    if NATIVE:
                        tl.store(native_error, -53)
                    tl.device_assert(False, "Uncommitted sparse KV tail overwritten")
                # A new Decode page has no Host payload. Avoid even a masked
                # load from block zero: mapped Host pools may leave it unmapped.
                if logical * PAGE < initial:
                    host_block = tl.load(host_table + req * TABLE_STRIDE + logical)
                    hot = pool * STRIDE + STRIDE - 3 * PAGE + parity * 2 * PAGE
                    col = tl.arange(0, BLOCK)
                    if NATIVE:
                        for chunk in range(tl.cdiv(PAGE * DIM, BLOCK)):
                            offset = chunk * BLOCK + col
                            tl.store(cache + hot * DIM + offset, 0, offset < PAGE * DIM)
                        if (host_block >= 0) & (host_block < HOST_PAGES):
                            index = tl.load(native_count)
                            tl.store(native_count, index + 1)
                            if index < CAPACITY:
                                block = 2 * (index + 1)
                                hashed = 2 * (block & (4 * CAPACITY - 2))
                                tl.store(native_mrs + index, MR)
                                if not DIRECT:
                                    tl.store(native_blocks + index, block)
                                tl.store(native_offsets + index, hot * DIM * BYTES)
                                tl.store(
                                    native_lengths + index, tl.minimum(PAGE, initial - logical * PAGE) * DIM * BYTES
                                )
                                if DIRECT:
                                    tl.store(
                                        native_remote_offsets + index,
                                        REMOTE + host_block.to(tl.int64) * PAGE * DIM * BYTES,
                                    )
                                else:
                                    tl.store(native_hash + hashed, block)
                                    tl.store(
                                        native_hash + hashed + 1, REMOTE + host_block.to(tl.int64) * PAGE * DIM * BYTES
                                    )
                            else:
                                tl.store(native_error, -54)
                        else:
                            tl.store(native_error, -53)
                    else:
                        host = tl.load(host_address).to(tl.pointer_type(cache.dtype.element_ty))
                        for chunk in range(tl.cdiv(PAGE * DIM, BLOCK)):
                            offset = chunk * BLOCK + col
                            mask = (offset < PAGE * DIM) & (logical * PAGE + offset // DIM < initial)
                            value = tl.load(host + host_block * PAGE * DIM + offset, mask, other=0)
                            tl.store(cache + hot * DIM + offset, value, offset < PAGE * DIM)
                row = tl.arange(0, PAGE)
                tl.store(valid + state * PAGE + row, (logical * PAGE + row < initial).to(tl.uint8))
                tl.store(tags + state, logical)
                tl.store(dirty + state, 0)

            # Reserve the generated range in this same launch. These bits describe
            # the ordered KV writes, not payload readiness: commit runs only after
            # the producer/attention streams have joined.
            logical = tl.load(tags + state)
            row = tl.arange(0, PAGE)
            position = logical * PAGE + row
            produced = (logical >= 0) & (position >= prefix) & (position < length)
            initialized = tl.load(valid + state * PAGE + row).to(tl.int32)
            tl.store(valid + state * PAGE + row, tl.maximum(initialized, produced.to(tl.int32)).to(tl.uint8))
            has_writes = (logical >= 0) & (logical * PAGE < length) & ((logical + 1) * PAGE > prefix)
            changed = tl.maximum(tl.load(dirty + state), has_writes.to(tl.int32))
            tl.store(dirty + state, changed)


def prepare_tail_pages(
    cache,
    host,
    metadata,
    tags,
    valid,
    dirty,
    errors,
    confirmed,
    origin,
    request_pools,
    host_blocks,
    page_size,
    publish,
    *,
    host_address=None,
    native_workspace=None,
    native_mr=0,
    native_remote=0,
    remote_table=None,
    remote_pages=None,
):
    """Admit/rotate clean pages and reserve this step's ordered KV writes.

    ``host_address`` must be a one-element int64 device tensor holding the Host
    pool address. A5's bishengir cannot lower ``hivm.hir.pointer_cast`` of a
    runtime i64 scalar, so the address has to arrive as device memory.
    """
    requests = getattr(metadata, "num_decodes", metadata.cum_query_lens.numel())
    if requests == 0:
        # The native descriptor loop is empty too. Avoid an invalid (0, 2)
        # local launch and skip argument preparation for inactive DP ranks.
        return
    # Packed C8 is a byte payload, including its BF16 RoPE and scale fields.
    # Reinterpret FP8 before Triton tail clears/copies rather than casting values.
    if cache.element_size() == 1:
        cache = cache.view(torch.int8)
    if host_address is None:
        host_address = torch.tensor([host.data_ptr()], dtype=torch.int64, device=cache.device)
    elif isinstance(host_address, int):
        host_address = torch.tensor([host_address], dtype=torch.int64, device=cache.device)
    ws = native_workspace
    direct = ws is not None and ws.remote_offsets is not None
    native_args = (
        (
            ws.io_nums,
            ws.mr_ids,
            ws.mr_ids if direct else ws.block_ids,
            ws.mr_offsets,
            ws.block_lengths,
            ws.mr_ids if direct else ws.hash_table.view(-1),
            ws.error_code,
            ws.remote_offsets if direct else ws.mr_ids,
        )
        if ws is not None
        else (cache,) * 8
    )
    table = metadata.block_table if remote_table is None else remote_table
    grid = (1, 1) if ws is not None else (requests, 2)
    _prepare_tail_pages[grid](
        cache,
        host_address,
        metadata.req_ids_tensor,
        metadata.seq_lens,
        metadata.cum_query_lens,
        tags,
        valid,
        dirty,
        errors,
        confirmed,
        origin,
        request_pools,
        host_blocks,
        *native_args,
        ws is not None,
        direct,
        requests * 2 if ws is not None else 1,
        native_mr,
        native_remote,
        cache.element_size(),
        ws.mr_ids.numel() if ws is not None else 1,
        host.shape[0] if remote_pages is None else remote_pages,
        cache.shape[-1],
        cache.shape[1],
        page_size,
        cache.shape[0],
        table.shape[1],
        table.stride(0),
        table,
        publish,
        2048,
        # A5 bishengir crashes in ConvertLinalgRToBinary when lowering
        # tt.assert, and the frontend emits one for every int32 add/sub/mul
        # overflow check. The same condition is already recorded in ``errors``.
        debug=False,
        sanitize_overflow=False,
    )


@triton.jit
def _commit_completed_tail_blocks(
    addresses,
    tags,
    valid,
    dirty,
    request_pools,
    host_blocks,
    sampled_token_ids,
    confirmed,
    SAMPLED_WIDTH: tl.constexpr,
    SAMPLED_BLOCK: tl.constexpr,
    SAMPLED_ROW_STRIDE: tl.constexpr,
    SAMPLED_COLUMN_STRIDE: tl.constexpr,
    LAYERS: tl.constexpr,
    POOLS: tl.constexpr,
    STRIDE: tl.constexpr,
    PAGE: tl.constexpr,
    K_DIM: tl.constexpr,
    V_DIM: tl.constexpr,
    ELEMENT: tl.constexpr,
    WRITE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    plane_layer, req, parity = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    plane, layer = plane_layer // LAYERS, plane_layer % LAYERS
    dimension = K_DIM if plane == 0 else V_DIM
    pool = tl.load(request_pools + req).to(tl.int32)
    if (pool >= 0) & (pool < POOLS) & (dimension > 0):
        columns = tl.arange(0, SAMPLED_BLOCK)
        token = tl.load(
            sampled_token_ids + req * SAMPLED_ROW_STRIDE + columns * SAMPLED_COLUMN_STRIDE,
            columns < SAMPLED_WIDTH,
            other=-1,
        )
        prefix = tl.load(confirmed + pool) + tl.sum((token >= 0).to(tl.int32), 0)
        state = (plane_layer * POOLS + pool) * 2 + parity
        logical = tl.load(tags + state)
        changed = tl.load(dirty + state)
        if (logical >= 0) & ((logical + 1) * PAGE <= prefix) & (changed != 0):
            row = tl.arange(0, PAGE)
            initialized = tl.load(valid + state * PAGE + row).to(tl.int32)
            if tl.sum(initialized, 0) == PAGE:
                if WRITE:
                    source = tl.load(addresses + plane * LAYERS + layer).to(tl.pointer_type(ELEMENT))
                    target = tl.load(addresses + (plane + 2) * LAYERS + layer).to(tl.pointer_type(ELEMENT))
                    host_block = tl.load(host_blocks + pool * 2 + parity)
                    hot = pool * STRIDE + STRIDE - 3 * PAGE + parity * 2 * PAGE
                    col = tl.arange(0, BLOCK)
                    for chunk in range(tl.cdiv(PAGE * dimension, BLOCK)):
                        offset = chunk * BLOCK + col
                        payload = tl.load(source + hot * dimension + offset, offset < PAGE * dimension, other=0)
                        tl.store(target + host_block * PAGE * dimension + offset, payload, offset < PAGE * dimension)
                tl.store(dirty + state, 0)


def commit_completed_tail_blocks(
    addresses,
    tags,
    valid,
    dirty,
    request_pools,
    host_blocks,
    confirmed,
    sampled_token_ids,
    num_requests,
    cache,
    rope_dim,
    page_size,
    write,
):
    """Commit accepted pages using the private route published by main Prolog."""
    if num_requests == 0:
        return
    layers, pools = tags.shape[1:3]
    element = tl.int8 if cache.element_size() == 1 else tl.bfloat16
    _commit_completed_tail_blocks[(2 * layers, num_requests, 2)](
        addresses,
        tags,
        valid,
        dirty,
        request_pools,
        host_blocks,
        sampled_token_ids,
        confirmed,
        sampled_token_ids.shape[1],
        triton.next_power_of_2(sampled_token_ids.shape[1]),
        sampled_token_ids.stride(0),
        sampled_token_ids.stride(1),
        layers,
        pools,
        cache.shape[1],
        page_size,
        cache.shape[-1],
        rope_dim,
        element,
        write,
        2048,
    )


@triton.jit
def _resident_plan_inputs(
    topk,
    membership,
    pool_table,
    indices,
    query_table,
    query_lengths,
    key_lengths,
    TOPK: tl.constexpr,
    CONTROL: tl.constexpr,
    PLAN_STRIDE: tl.constexpr,
    PAGES: tl.constexpr,
    POOLS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    route = tl.load(membership + row * PLAN_STRIDE + CONTROL - TOPK + col, col < TOPK, other=0).to(tl.int32)
    pool = tl.load(membership + row * PLAN_STRIDE + CONTROL + 4).to(tl.int32)
    valid_pool = (pool >= 0) & (pool < POOLS)
    # A missing pool disables the row. Native Lookup also represents padding
    # with physical pool zero and empty routes; TopK scratch is not validity data.
    stride = tl.load(membership + row * PLAN_STRIDE + CONTROL + 6).to(tl.int32)
    # Keep device assertions on scalar error branches. Unconditional vector
    # assertions fault in whole-model multi-stream execution on Ascend.
    if valid_pool:
        if tl.min(route, 0) < 0:
            tl.device_assert(False, "Gather left an unresolved Host KV miss")
        if tl.max(route, 0) > stride:
            tl.device_assert(False, "Gather route exceeds the KV pool stride")
    pool = tl.where(valid_pool, pool, 0)
    tl.store(indices + row * TOPK + col, tl.where(valid_pool, route - 1, -1), col < TOPK)
    # Each row owns a selected KV sequence; pool capacity and original token
    # positions are not attention lengths after Gather.
    tl.store(query_lengths + row, row + 1)
    tl.store(key_lengths + row, tl.sum(((col < TOPK) & valid_pool & (route > 0)).to(tl.int32), 0))
    for begin in range(tl.cdiv(PAGES, BLOCK)):
        page = begin * BLOCK + col
        physical = tl.load(pool_table + pool * PAGES + page, page < PAGES, other=0)
        tl.store(query_table + row * PAGES + page, physical, page < PAGES)


def resident_plan_inputs(topk, membership, pool_table, control_offset):
    """Convert a completed compact Gather plan to ordinary paged SFA inputs.

    The device assertions intentionally run in debug mode without CPU reads or
    stream synchronization, including during ACLGraph capture/replay.
    """
    if topk.ndim != 2 or membership.shape != (topk.shape[0], 1, control_offset + 16):
        raise ValueError("Resident SFA requires matching TopK and complete ready plan rows")
    if control_offset < topk.shape[1] or pool_table.ndim != 2:
        raise ValueError("Resident SFA requires routes and a paged pool table")
    indices = torch.empty_like(topk, dtype=torch.int32).unsqueeze(1)
    table = torch.empty((topk.shape[0], pool_table.shape[1]), dtype=torch.int32, device=topk.device)
    # Keep both length pointers 16-byte aligned for every query row count.
    # An odd/small tail otherwise changes Triton's pointer-alignment
    # specialization and can compile a new planning kernel during Decode.
    rows = topk.shape[0]
    length_stride = triton.cdiv(rows, 4) * 4
    lengths = torch.empty((2, length_stride), dtype=torch.int32, device=topk.device)
    query_lengths, key_lengths = lengths[:, :rows].unbind()
    _resident_plan_inputs[(topk.shape[0],)](
        topk,
        membership,
        pool_table,
        indices,
        table,
        query_lengths,
        key_lengths,
        topk.shape[1],
        control_offset,
        membership.stride(0),
        pool_table.shape[1],
        pool_table.shape[0],
        triton.next_power_of_2(topk.shape[1]),
        debug=True,
    )
    return indices, table, query_lengths, key_lengths


_LEGACY_PLAN_CONTROL_OFFSET = 16384
_PLAN_CONTROL_WORDS = 16


@triton.jit
def _legacy_overlap_membership(
    source,
    destination,
    SOURCE_CONTROL: tl.constexpr,
    TARGET_CONTROL: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    target = destination + row * (TARGET_CONTROL + 16)
    # The old operator owns a full legacy membership row. Keep its scratch
    # private so native updates cannot corrupt a shared cohort miss plan.
    for chunk in range(tl.cdiv(TARGET_CONTROL - TOPK, BLOCK)):
        offset = chunk * BLOCK + col
        tl.store(target + offset, 0, offset < TARGET_CONTROL - TOPK)
    original = source + row * (SOURCE_CONTROL + 16)
    route = tl.load(original + SOURCE_CONTROL - TOPK + col, col < TOPK, other=0)
    tl.store(target + TARGET_CONTROL - TOPK + col, route, col < TOPK)
    header = tl.load(original + SOURCE_CONTROL + col, col < 16, other=0)
    header = tl.where(col == 3, TARGET_CONTROL - TOPK, header)
    tl.store(target + TARGET_CONTROL + col, header, col < 16)


def legacy_overlap_membership(membership, topk_width, control_offset, *, out=None):
    """Publish a private wide signed-route plan for the legacy fused consumer."""
    if (
        membership.ndim != 3
        or membership.shape[1:] != (1, control_offset + _PLAN_CONTROL_WORDS)
        or membership.dtype != torch.int16
        or not membership.is_contiguous()
        or topk_width != 2048
        or control_offset not in (2080, _LEGACY_PLAN_CONTROL_OFFSET)
    ):
        raise ValueError("Legacy overlap requires a complete INT16 NPU Lookup plan and TopK2048")
    shape = (membership.shape[0], 1, _LEGACY_PLAN_CONTROL_OFFSET + _PLAN_CONTROL_WORDS)
    result = torch.empty(shape, dtype=membership.dtype, device=membership.device) if out is None else out
    if (
        result.shape != shape
        or result.dtype != membership.dtype
        or result.device != membership.device
        or not result.is_contiguous()
        or result.data_ptr() == membership.data_ptr()
    ):
        raise ValueError("Legacy overlap requires matching private INT16 output storage")
    _legacy_overlap_membership[(membership.shape[0],)](
        membership,
        result,
        control_offset,
        _LEGACY_PLAN_CONTROL_OFFSET,
        topk_width,
        2048,
    )
    return result
