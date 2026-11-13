# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Transport-independent KVIO descriptor storage and device planning."""

from dataclasses import dataclass

import torch

GET_OPCODE = 0x46
# Semantic operation selectors; the native kernel encodes hardware opcodes.
PUT_OPCODE = 0x45
DEFAULT_MAX_IO = 131072
TOPK = 2048
PRIVATE_PLAN = 0x5A52
ERROR_INVALID = -53
ERROR_OVERFLOW = -54


@dataclass
class KVIOWorkspace:
    io_nums: torch.Tensor
    mr_ids: torch.Tensor
    block_ids: torch.Tensor
    mr_offsets: torch.Tensor
    storage_offsets: torch.Tensor
    block_lengths: torch.Tensor
    hash_table: torch.Tensor
    error_code: torch.Tensor
    wait_out: torch.Tensor
    remote_offsets: torch.Tensor | None = None


@dataclass
class KVIOLogicalPlan:
    slots: torch.Tensor
    sources: torch.Tensor
    io_nums: torch.Tensor
    error_code: torch.Tensor
    ready: torch.Tensor
    counts: torch.Tensor
    errors: torch.Tensor


def create_workspace(device: torch.device | str, max_io: int = DEFAULT_MAX_IO, *, direct=False) -> KVIOWorkspace:
    """Allocate stable descriptor storage before capture, never during replay."""
    if max_io <= 0 or max_io & (max_io - 1):
        raise ValueError("KVIO max_io must be a positive power of two")
    options = {"dtype": torch.int64, "device": device}
    return KVIOWorkspace(
        io_nums=torch.zeros(2, **options),
        mr_ids=torch.empty(max_io, **options),
        block_ids=torch.empty(0 if direct else max_io, **options),
        mr_offsets=torch.empty(max_io, **options),
        storage_offsets=torch.zeros(0 if direct else max_io, **options),
        block_lengths=torch.empty(max_io, **options),
        hash_table=torch.zeros((0 if direct else 4 * max_io, 2), **options),
        error_code=torch.zeros(1, dtype=torch.int32, device=device),
        wait_out=torch.zeros(1, **options),
        remote_offsets=torch.empty(max_io, **options) if direct else None,
    )


def _byte_view(tensor: torch.Tensor) -> torch.Tensor:
    if not tensor.is_contiguous():
        raise ValueError("KVIO regions must be contiguous")
    return tensor.reshape(-1).view(torch.uint8)


class KVIODescriptorPlanner:
    """Descriptor storage and NPU planning, without a payload-copy backend."""

    def __init__(self, local_regions, *, max_io=DEFAULT_MAX_IO, direct=False):
        if not local_regions:
            raise ValueError("KVIO requires local regions")
        self.local_regions = tuple(_byte_view(region) for region in local_regions)
        self.device = self.local_regions[0].device
        if any(region.device != self.device for region in self.local_regions):
            raise ValueError("KVIO regions must share one device")
        self.direct = direct
        self.workspace = create_workspace(self.device, max_io, direct=direct)
        self.error_latch = torch.zeros(1, dtype=torch.int32, device=self.device)
        self.max_io = max_io
        self._closed = False
        segments = 0 if direct else max(1, max_io // TOPK) * 4
        self._miss_counts = torch.empty(segments, dtype=torch.int64, device=self.device)
        self._miss_errors = torch.empty(segments, dtype=torch.int32, device=self.device)

    def close(self, *, synchronize=True):
        if self._closed:
            return
        if synchronize and self.device.type == "npu":
            torch.npu.synchronize(self.device)
        self._closed = True
        self.local_regions = ()

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("KVIO primitive is closed")

    def _validate_plan(
        self,
        query: torch.Tensor,
        membership: torch.Tensor,
        prefix: torch.Tensor,
        table: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        host_key: torch.Tensor,
        host_value: torch.Tensor,
        ready: torch.Tensor,
        page_size: int,
        control: int,
        cores: int,
        key_mr_id: int,
        value_mr_id: int,
    ) -> tuple[int, int, int, int, int]:
        self._require_open()
        if query.ndim != 2 or query.shape[1] != TOPK or query.dtype != torch.int32 or (query.shape[0] <= 0):
            raise ValueError("KVIO query must be nonempty int32 [rows, 2048]")
        rows = query.shape[0]
        width = control + 16
        if control not in (2080, 16384) or page_size <= 0 or cores <= 0:
            raise ValueError("KVIO requires valid control, page_size and cores")
        if (
            membership.ndim < 2
            or membership.dtype != torch.int16
            or membership.shape[0] != rows
            or (membership.shape[-1] != width)
            or (membership.numel() != rows * width)
            or (ready.shape != membership.shape)
            or (ready.dtype != torch.int16)
        ):
            raise ValueError("KVIO requires matching int16 membership and private ready plans")
        if torch._C._is_alias_of(ready, membership):
            raise ValueError("KVIO ready must not alias membership")
        if prefix.dtype != torch.int32 or prefix.numel() != rows:
            raise ValueError("KVIO prefix must be int32 with one entry per row")
        if table.dtype != torch.int32 or table.ndim != 2 or table.shape[0] != rows or (table.shape[1] <= 0):
            raise ValueError("KVIO requires an int32 page table per row")
        for tensor in (query, membership, prefix, table, key, value, ready):
            if tensor.device != self.device or not tensor.is_contiguous():
                raise ValueError("KVIO plan tensors must be contiguous on the registered device")
        for tensor in (host_key, host_value):
            if (
                tensor.device.type != "cpu"
                or tensor.dtype != torch.int64
                or tensor.numel() != 2
                or (not tensor.is_contiguous())
            ):
                raise ValueError("KVIO host metadata must be contiguous CPU int64 [offset, pages]")
        if key.ndim < 2 or (value.numel() and value.ndim < 2):
            raise ValueError("KVIO K/V must have row dimensions")
        k_bytes = key.shape[-1] * key.element_size()
        v_bytes = value.shape[-1] * value.element_size() if value.numel() else 0
        host_k, host_pages = host_key.reshape(-1).tolist()
        host_v, value_pages = host_value.reshape(-1).tolist()
        if host_k < 0 or host_v < 0 or host_pages <= 0 or (not 0 < k_bytes <= 4096) or (not 0 <= v_bytes <= 4096):
            raise ValueError("KVIO metadata and KV byte widths are invalid")
        if v_bytes and (
            value_pages != host_pages
            or value.numel() * value.element_size() // v_bytes != key.numel() * key.element_size() // k_bytes
        ):
            raise ValueError("KVIO K/V must have matching token and page geometry")
        planes = [(key, key_mr_id)]
        if v_bytes:
            planes.append((value, value_mr_id))
        for tensor, mr_id in planes:
            if not 0 <= mr_id < len(self.local_regions):
                raise ValueError("KVIO plane uses an unregistered MR")
            region = self.local_regions[mr_id]
            if tensor.data_ptr() != region.data_ptr() or tensor.numel() * tensor.element_size() != region.numel():
                raise ValueError("KVIO plane must match its registered MR")
        if v_bytes and key_mr_id == value_mr_id:
            raise ValueError("KVIO K/V must use different MRs")
        return (host_k, host_v, host_pages, k_bytes, v_bytes)

    def plan(
        self,
        query: torch.Tensor,
        membership: torch.Tensor,
        prefix: torch.Tensor,
        table: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        hostKey: torch.Tensor,
        hostValue: torch.Tensor,
        ready: torch.Tensor,
        pageSize: int,
        control: int,
        cores: int,
        *,
        key_mr_id: int = 0,
        value_mr_id: int = 1,
        miss_ranks: torch.Tensor | None = None,
        logical_cache: dict | None = None,
    ) -> torch.Tensor:
        """Produce descriptors without moving payload.

        logical_cache belongs to one immutable Lookup result, never multiple
        eager steps/captures. DsaPlan owns that lifetime in the framework.
        Captured translation nodes refresh the cached tensors on every replay.
        """
        geometry = self._validate_plan(
            query,
            membership,
            prefix,
            table,
            key,
            value,
            hostKey,
            hostValue,
            ready,
            pageSize,
            control,
            cores,
            key_mr_id,
            value_mr_id,
        )
        if miss_ranks is not None and control != 2080:
            raise ValueError("KVIO miss ranks require compact membership")
        if self.direct:
            if miss_ranks is not None and (
                miss_ranks.shape != query.shape
                or miss_ranks.dtype != torch.int32
                or miss_ranks.device != self.device
                or not miss_ranks.is_contiguous()
            ):
                raise ValueError("KVIO miss ranks must match the query geometry")
            host_k, host_v, host_pages, kb, vb = geometry
            hot = key.numel() * key.element_size() // kb
            capturing = self.device.type == "npu" and torch.npu.is_current_stream_capturing()
            cache_key = (
                query.data_ptr(),
                membership.data_ptr(),
                prefix.data_ptr(),
                table.data_ptr(),
                miss_ranks.data_ptr() if miss_ranks is not None else None,
                query.shape[0],
                pageSize,
                control,
                hot,
                host_pages,
                capturing,
            )
            logical = logical_cache.get(cache_key) if logical_cache is not None else None
            from vllm_ascend.ops.triton.kvio_logical_plan import bind, translate

            if logical is None:
                rows = query.shape[0]
                opt = dict(dtype=torch.int64, device=self.device)
                logical = KVIOLogicalPlan(
                    torch.empty(rows * TOPK, **opt),
                    torch.empty(rows * TOPK, **opt),
                    torch.empty(2, **opt),
                    torch.empty(1, dtype=torch.int32, device=self.device),
                    torch.empty_like(membership),
                    torch.empty(rows * 4, **opt),
                    torch.empty(rows * 4, dtype=torch.int32, device=self.device),
                )
                translate(logical, miss_ranks, query, membership, prefix, table, pageSize, hot, host_pages, control)
                if logical_cache is not None:
                    logical_cache[cache_key] = logical
            bind(self.workspace, logical, ready, key_mr_id, value_mr_id, host_k, host_v, kb, vb, self.error_latch)
            return ready
        if miss_ranks is not None:
            if (
                miss_ranks.shape != query.shape
                or miss_ranks.dtype != torch.int32
                or miss_ranks.device != self.device
                or not miss_ranks.is_contiguous()
                or query.shape[0] * 4 > self._miss_counts.numel()
            ):
                raise ValueError("KVIO miss ranks must match the query geometry and workspace capacity")
            ready.copy_(membership)
            from vllm_ascend.ops.triton.kvio_miss_plan import plan

            plan(
                self.workspace,
                miss_ranks,
                query,
                membership,
                prefix,
                table,
                key,
                ready,
                pageSize,
                key_mr_id,
                value_mr_id,
                *geometry,
                self._miss_counts,
                self._miss_errors,
            )
            return ready
        self.workspace.io_nums.zero_()
        self.workspace.error_code.zero_()
        ready.copy_(membership)
        arguments = (query, membership, prefix, table, key, ready, pageSize, control, key_mr_id, value_mr_id, *geometry)
        from vllm_ascend.ops.triton.kvio_plan import plan

        plan(self.workspace, *arguments)
        return ready
