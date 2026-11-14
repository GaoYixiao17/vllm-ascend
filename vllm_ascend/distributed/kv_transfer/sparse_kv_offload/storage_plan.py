# SPDX-License-Identifier: Apache-2.0
"""Step-local KV locations, independent of memory mapping or transport."""

from dataclasses import dataclass

import torch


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
    if query.ndim != 2 or query.shape[1] != 2048 or query.dtype != torch.int32 or query.shape[0] <= 0:
        raise ValueError("Storage plan requires nonempty int32 TopK rows")
    rows = query.shape[0]
    if control not in (2080, 16384) or min(page_size, hot, host_pages) <= 0:
        raise ValueError("Storage plan geometry is invalid")
    if (
        membership.ndim not in (2, 3)
        or membership.shape[0] != rows
        or membership.shape[-1] != control + 16
        or membership.numel() != rows * (control + 16)
        or membership.dtype != torch.int16
    ):
        raise ValueError("Storage membership geometry is invalid")
    if prefix.numel() != rows or prefix.dtype != torch.int32:
        raise ValueError("Storage prefix must have one int32 entry per row")
    if table.ndim != 2 or table.shape[0] != rows or table.shape[1] <= 0 or table.dtype != torch.int32:
        raise ValueError("Storage page table geometry is invalid")
    tensors = (query, membership, prefix, table)
    if ranks is not None:
        if ranks.shape != query.shape or ranks.dtype != torch.int32 or control != 2080:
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
        query.shape[0],
        page_size,
        control,
        hot,
        host_pages,
        capturing,
    )
    logical = cache.get(key) if cache is not None else None
    if logical is None:
        from vllm_ascend.ops.triton.kvio_logical_plan import translate

        rows = query.shape[0]
        opt = dict(dtype=torch.int64, device=query.device)
        logical = LogicalKVPlan(
            torch.empty(rows * 2048, **opt),
            torch.empty(rows * 2048, **opt),
            torch.empty(2, **opt),
            torch.empty(1, dtype=torch.int32, device=query.device),
            torch.empty_like(membership),
            torch.empty(rows * 4, **opt),
            torch.empty(rows * 4, dtype=torch.int32, device=query.device),
        )
        translate(logical, ranks, query, membership, prefix, table, page_size, hot, host_pages, control)
        if cache is not None:
            cache[key] = logical
    return logical
