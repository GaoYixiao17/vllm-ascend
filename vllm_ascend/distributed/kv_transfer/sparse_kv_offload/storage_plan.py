# SPDX-License-Identifier: Apache-2.0
"""Step-local KV locations, independent of memory mapping or transport."""

from dataclasses import dataclass

import torch

_TOPK = 2048
_COMPACT_CONTROL = 2080
_FULL_CONTROL = 16384
_HEADER_WORDS = 16
_SEGMENTS_PER_ROW = 4


@dataclass
class LogicalKVPlan:
    slots: torch.Tensor
    sources: torch.Tensor
    io_nums: torch.Tensor
    error_code: torch.Tensor
    ready: torch.Tensor
    counts: torch.Tensor
    errors: torch.Tensor


def prepare_logical_plan(query, membership, prefix, table, ranks, page_size, hot, host_pages, control, cache=None):
    """Validate and translate KV locations; cache belongs to one Lookup step/group."""
    if query.ndim != 2 or query.shape[1] != _TOPK or query.dtype != torch.int32 or query.shape[0] <= 0:
        raise ValueError("Storage plan requires nonempty int32 TopK rows")
    rows = query.shape[0]
    if control not in (_COMPACT_CONTROL, _FULL_CONTROL) or min(page_size, hot, host_pages) <= 0:
        raise ValueError("Storage plan geometry is invalid")
    if (
        membership.ndim not in (2, 3)
        or membership.shape[0] != rows
        or membership.shape[-1] != control + _HEADER_WORDS
        or membership.numel() != rows * (control + _HEADER_WORDS)
        or membership.dtype != torch.int16
    ):
        raise ValueError("Storage membership geometry is invalid")
    if prefix.numel() != rows or prefix.dtype != torch.int32:
        raise ValueError("Storage prefix must have one int32 entry per row")
    if table.ndim != 2 or table.shape[0] != rows or table.shape[1] <= 0 or table.dtype != torch.int32:
        raise ValueError("Storage page table geometry is invalid")
    tensors = (query, membership, prefix, table)
    if ranks is not None:
        if ranks.shape != query.shape or ranks.dtype != torch.int32 or control != _COMPACT_CONTROL:
            raise ValueError("Storage miss export requires matching compact ranks")
        tensors += (ranks,)
    if any(t.device != query.device or not t.is_contiguous() for t in tensors):
        raise ValueError("Storage plan tensors must be contiguous on one device")
    capturing = query.device.type == "npu" and torch.npu.is_current_stream_capturing()
    key = (
        query.data_ptr(),
        membership.data_ptr(),
        prefix.data_ptr(),
        table.data_ptr(),
        ranks.data_ptr() if ranks is not None else None,
        rows,
        page_size,
        control,
        hot,
        host_pages,
        capturing,
    )
    logical = cache.get(key) if cache is not None else None
    if logical is None:
        from vllm_ascend.ops.triton.kvio_logical_plan import translate

        opt = dict(dtype=torch.int64, device=query.device)
        logical = LogicalKVPlan(
            slots=torch.empty(rows * _TOPK, **opt),
            sources=torch.empty(rows * _TOPK, **opt),
            io_nums=torch.empty(2, **opt),
            error_code=torch.empty(1, dtype=torch.int32, device=query.device),
            ready=torch.empty_like(membership),
            counts=torch.empty(rows * _SEGMENTS_PER_ROW, **opt),
            errors=torch.empty(rows * _SEGMENTS_PER_ROW, dtype=torch.int32, device=query.device),
        )
        translate(logical, ranks, query, membership, prefix, table, page_size, hot, host_pages, control)
        if cache is not None:
            cache[key] = logical
    return logical
