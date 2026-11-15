# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Worker-owned remote URMA KV storage, registrations and Gather context."""

import hashlib
import json
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.kvio_descriptors import (
    DEFAULT_MAX_IO,
    PUT_OPCODE,
    TOPK,
)

if TYPE_CHECKING:
    from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.dsa_plan_backend import DsaPlan

_COMPACT_PLAN_CONTROL = 2080
_PLAN_HEADER_WORDS = 16
_GATHER_CORES = 32
_DESCRIPTOR_WORDS = 4
_SCALAR_RESERVE_WORDS = 10
_MAX_PLANES = 2
_MR_WORDS = 2
_TAIL_SLOTS = 2
_GATHER_COUNTERS = 2
_GATHER_PURPOSES = ("demand", "hidden_state", "indexshare")
_ERROR_LATCH_WORDS = 1
_PUT_GEOMETRY_WORDS = 6
_PUT_SNAPSHOT_WORDS = 3
_PUT_COUNTERS = 3


def estimate_workspace_bytes(rows: int, layers: int, pools: int) -> int:
    """Estimate tensor payload bytes, excluding allocator rounding/metadata.

    Reserve both MR planes even for packed C8 and round scalar payloads up to
    int64 words. The variable remote segment is budgeted separately per block.
    """
    descriptors = _DESCRIPTOR_WORDS * DEFAULT_MAX_IO
    registration = _MAX_PLANES * layers * _MR_WORDS
    scalar_and_mr = (_SCALAR_RESERVE_WORDS + registration) * torch.int64.itemsize
    ready = rows * (_COMPACT_PLAN_CONTROL + _PLAN_HEADER_WORDS) * torch.int16.itemsize
    audit = _MAX_PLANES * layers * pools * _TAIL_SLOTS * _PUT_SNAPSHOT_WORDS * torch.int64.itemsize
    audit += _MAX_PLANES * layers * _PUT_GEOMETRY_WORDS * torch.int64.itemsize
    graph_state = len(_GATHER_PURPOSES) * _GATHER_COUNTERS * torch.int64.itemsize
    graph_state += _ERROR_LATCH_WORDS * torch.int32.itemsize
    graph_state += _PUT_COUNTERS * torch.int64.itemsize
    logical = layers * (
        rows
        * (
            TOPK * 2 * torch.int64.itemsize
            + (_COMPACT_PLAN_CONTROL + _PLAN_HEADER_WORDS) * torch.int16.itemsize
            + 4 * (torch.int64.itemsize + torch.int32.itemsize)
        )
        + 20
    )
    # Conservative reservation: each layer could lead a distinct Lookup group.
    miss_ranks = layers * rows * TOPK * torch.int32.itemsize
    return descriptors * torch.int64.itemsize + scalar_and_mr + ready + audit + graph_state + logical + miss_ranks


def _serialize_native(function):
    @wraps(function)
    def wrapped(self, *args, **kwargs):
        with self.primitive.transaction():
            try:
                return function(self, *args, **kwargs)
            except Exception:
                self.error_latch.fill_(-55)
                self.primitive.workspace.error_code.fill_(-55)
                raise

    return wrapped


@dataclass(frozen=True)
class _LayerStorage:
    key: torch.Tensor
    value: torch.Tensor
    key_metadata: torch.Tensor
    value_metadata: torch.Tensor
    key_mr_id: int
    value_mr_id: int


class NativeUrmaStorage:
    """Own stable local MR IDs and one serial Gather workspace per worker."""

    def __init__(
        self,
        layer_names: list[str],
        local_keys: list[torch.Tensor],
        local_values: list[torch.Tensor],
        host_keys: list[torch.Tensor],
        host_values: list[torch.Tensor],
        max_rows: int,
        *,
        native_config=None,
    ) -> None:
        cache_lists = (local_keys, local_values, host_keys, host_values)
        if not layer_names or any(len(caches) != len(layer_names) for caches in cache_lists):
            raise ValueError("KVIO requires matching nonempty layer and cache lists")
        if max_rows <= 0:
            raise ValueError("KVIO max_rows must be positive")
        if len(set(layer_names)) != len(layer_names):
            raise ValueError("KVIO layer names must be unique")
        plane_count = 2 if any(value.numel() for value in local_values) else 1
        if max_rows * TOPK * plane_count > DEFAULT_MAX_IO:
            raise ValueError("KVIO maximum query rows exceed the descriptor capacity")
        if native_config is None:
            raise ValueError("KVIO requires native URMA configuration")
        device = local_keys[0].device
        if device.type != "npu":
            raise ValueError("KVIO requires NPU cache tensors")
        self.native = True
        self.device = device
        self._closed = False
        self.remote_pool_bytes = sum(t.numel() * t.element_size() for t in (*host_keys, *host_values))
        self.remote_pool = torch.empty(self.remote_pool_bytes, dtype=torch.uint8, device="meta")
        self._layers: dict[str, _LayerStorage] = {}
        local_regions: list[torch.Tensor] = []
        offset = 0
        for name, key, value, host_key, host_value in zip(
            layer_names, local_keys, local_values, host_keys, host_values
        ):
            planes: list[torch.Tensor] = []
            metadata: list[torch.Tensor] = []
            mr_ids: list[int] = []
            for local, host in ((key, host_key), (value, host_value)):
                if not local.is_contiguous() or not host.is_contiguous():
                    raise ValueError("KVIO cache planes must be contiguous")
                if local.device != device or local.dtype != host.dtype or local.shape[-1] != host.shape[-1]:
                    raise ValueError("KVIO local and remote cache layouts must agree")
                size = host.numel() * host.element_size()
                remote = self.remote_pool[offset : offset + size].view(host.dtype).view(host.shape)
                planes.append(remote)
                metadata.append(torch.tensor([offset, host.shape[0]], dtype=torch.int64, device="cpu"))
                mr_ids.append(len(local_regions) if local.numel() else 0)
                if local.numel():
                    local_regions.append(local.view(torch.uint8).reshape(-1))
                offset += size
            self._layers[name] = _LayerStorage(
                key=planes[0],
                value=planes[1],
                key_metadata=metadata[0],
                value_metadata=metadata[1],
                key_mr_id=mr_ids[0],
                value_mr_id=mr_ids[1],
            )
        layout = [
            (
                name,
                list(layer.key.shape),
                str(layer.key.dtype),
                list(layer.value.shape),
                str(layer.value.dtype),
                layer.key_metadata.tolist(),
                layer.value_metadata.tolist(),
            )
            for name, layer in self._layers.items()
        ]
        self.audit_identity = dict(
            backend="urma",
            bytes=self.remote_pool_bytes,
            endpoint_sha256=hashlib.sha256(Path(native_config.kvio_urma_endpoint).read_bytes()).hexdigest(),
            layout_sha256=hashlib.sha256(json.dumps(layout, separators=(",", ":")).encode()).hexdigest(),
        )
        self._staging = []
        from .kvio_urma import KVIOPrimitiveURMA

        # Bounded device ingress buffers for prefill snapshots/current KV.
        # Large uploads are chunked; native logical-region bindings remain stable.
        self._stage_bytes = 4096 * max(t.shape[-1] * t.element_size() for t in local_keys)
        self._staging = [torch.empty(self._stage_bytes, dtype=torch.uint8, device=device)]
        self._stage_mr = len(local_regions)
        local_regions.extend(self._staging)
        self.primitive = KVIOPrimitiveURMA(tuple(local_regions), self.remote_pool_bytes, native_config)
        self.consumer_plan = torch.empty(
            (max_rows, 1, _COMPACT_PLAN_CONTROL + _PLAN_HEADER_WORDS), dtype=torch.int16, device=device
        )
        # Context failure survives every subsequent plan/replay. Recovery
        # requires a new context; neither a successful batch nor a read clears it.
        self.error_latch = self.primitive.error_latch
        self.device_counters = torch.zeros(_GATHER_COUNTERS, dtype=torch.int64, device=device)
        self.prefetch_counters = torch.zeros(
            (len(_GATHER_PURPOSES) - 1, _GATHER_COUNTERS), dtype=torch.int64, device=device
        )
        self.put_counters = torch.zeros(_PUT_COUNTERS, dtype=torch.int64, device=device)
        self._writeback_geometry: torch.Tensor | None = None
        self._writeback_snapshot: torch.Tensor | None = None
        self._writeback_pools = 0
        self._writeback_page_size = 0

    def close(self, *, unlink: bool = True) -> None:
        """Drain this worker before unregister/unmap or same-process rebuild.

        Callers release borrowed remote cache views when disposing the manager.
        A failed close retains ownership so cleanup can be retried explicitly.
        """
        if self._closed:
            return
        torch.npu.synchronize(self.device)
        self.primitive.close(synchronize=False)
        self._layers.clear()
        self.remote_pool = None
        self._staging.clear()
        self._closed = True

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("KVIO backend is closed")

    def _require_host_boundary(self) -> None:
        self._require_open()
        if self.device.type == "npu" and torch.npu.is_current_stream_capturing():
            raise RuntimeError("KVIO host checks and statistics must run outside graph capture")

    @property
    def stats(self) -> dict[str, int]:
        """Read replay-updated counters once at an explicit host boundary."""
        self._require_host_boundary()
        counters = torch.cat((self.device_counters.view(1, -1), self.prefetch_counters)).cpu().tolist()
        put_calls, put_descriptors, put_bytes = self.put_counters.cpu().tolist()
        classified = {
            f"{purpose}_{name}": int(value)
            for purpose, values in zip(_GATHER_PURPOSES, counters)
            for name, value in zip(("gather_calls", "get_descriptors"), values)
        }
        return {
            "gather_calls": sum(int(values[0]) for values in counters),
            "get_descriptors": sum(int(values[1]) for values in counters),
            **classified,
            "put_calls": int(put_calls),
            "put_descriptors": int(put_descriptors),
            "put_bytes": int(put_bytes),
            "urma_writeback_planes": int(put_descriptors),
            "urma_writeback_bytes": int(put_bytes),
        }

    def check_step(self) -> None:
        """Reject a failed forward before accepted KV or tokens are published.

        Reading the status does not recover a poisoned context. The owner must
        rebuild the engine and its registered buffers after an error.
        """
        code = self.error_code()
        if code:
            raise RuntimeError(f"KVIO context is poisoned by error code {code}; rebuild the engine")

    def error_code(self) -> int:
        """Read the sticky status without raising, so all TP peers can agree."""
        self._require_host_boundary()
        return int(self.error_latch.cpu()[0])

    def publish_group_error(self, code: int) -> None:
        """Poison every TP peer before any peer publishes accepted dirty state."""
        self._require_open()
        if code:
            self.error_latch.copy_(torch.where(self.error_latch == 0, code, self.error_latch))
            self.primitive.workspace.error_code.copy_(self.error_latch)

    def guard_attention_output(self, output: torch.Tensor) -> torch.Tensor:
        """Discard a failed/all-masked SFA result, including any NaNs.

        Safe routes alone do not guarantee finite native SFA output. Selecting
        zeros (rather than multiplying by zero) prevents NaN propagation, while
        check_step still rejects the complete failed forward on the host.
        """
        self._require_open()
        if getattr(self.primitive, "logical_gather_enabled", False):
            from vllm_ascend.ops.triton.kvio_graph import guard_attention_output

            return guard_attention_output(output, self.error_latch)
        return torch.where(self.error_latch.view(()) == 0, output, torch.zeros_like(output))

    def host_metadata(self, layer_name: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Return offsets/pages for the unchanged 12-argument Gather ABI."""
        self._require_open()
        layer = self._layers[layer_name]
        return layer.key_metadata, layer.value_metadata

    def remote_caches(self, layer_name: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Return metadata-only remote KV views; their addresses cannot be dereferenced."""
        self._require_open()
        layer = self._layers[layer_name]
        return layer.key, layer.value

    def remote_address(self, layer_name: str, plane: int) -> int:
        """Return a non-dereferenceable address sentinel for remote storage."""
        self._require_open()
        if plane not in (0, 1):
            raise ValueError("KVIO remote plane must be K=0 or V=1")
        return 0  # Remote storage is accessed only through URMA descriptors.

    @_serialize_native
    def upload_snapshot(
        self,
        layer_name: str,
        key: torch.Tensor,
        value: torch.Tensor | None = None,
        *,
        block_ids: torch.Tensor | None = None,
    ) -> None:
        """Load actual payload into the same remote segment used by GET."""
        self._require_open()
        self._upload_native_snapshot(layer_name, key, value, block_ids=block_ids)

    @_serialize_native
    def gather(
        self,
        layer_name: str,
        plan: "DsaPlan",
        membership: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        page_size: int,
        *,
        consumer_plan: torch.Tensor | None = None,
        purpose: str = "demand",
    ) -> torch.Tensor:
        """Gather into a caller-owned stable plan, or the default demand plan.

        All purposes share descriptor storage and must be submitted serially
        on the owner's KVIO stream. Separate output plans preserve each
        consumer's routes until its Attention has finished reading them.
        """
        self._require_open()
        layer = self._layers[layer_name]
        rows = plan.topk.shape[0]
        if plan.control_offset != _COMPACT_PLAN_CONTROL or not 0 < rows <= self.consumer_plan.shape[0]:
            raise ValueError("KVIO Gather requires a bounded compact turbo plan")
        if purpose not in _GATHER_PURPOSES:
            raise ValueError("KVIO Gather purpose must be demand, hidden_state or indexshare")
        ready = self.consumer_plan[:rows] if consumer_plan is None else consumer_plan
        if (
            not isinstance(ready, torch.Tensor)
            or ready.shape != (rows, 1, _COMPACT_PLAN_CONTROL + _PLAN_HEADER_WORDS)
            or ready.shape != membership.shape
            or ready.dtype != torch.int16
            or ready.device != self.device
            or not ready.is_contiguous()
        ):
            raise ValueError("KVIO consumer plan must be matching contiguous int16 [rows, 1, 2096] on the cache device")
        if torch._C._is_alias_of(ready, membership):
            raise ValueError("KVIO consumer plan must not alias membership")
        purpose_index = _GATHER_PURPOSES.index(purpose)
        counters = self.device_counters if purpose_index == 0 else self.prefetch_counters[purpose_index - 1]
        arguments = (
            plan.topk,
            membership,
            plan.common_inputs.stable_prefix_lens,
            plan.common_inputs.full_kv_block_table,
            key,
            value,
            layer.key_metadata,
            layer.value_metadata,
            ready,
            page_size,
            plan.control_offset,
            _GATHER_CORES,
        )
        options = dict(
            key_mr_id=layer.key_mr_id,
            value_mr_id=layer.value_mr_id,
            miss_ranks=getattr(plan, "miss_ranks", None),
            logical_cache=getattr(plan, "storage_logical_cache", None),
        )
        if getattr(self.primitive, "logical_gather_enabled", False):
            self.primitive.gather_logical(*arguments, **options, physical_table=plan.block_table, counters=counters)
            return ready
        self.primitive.plan(*arguments, **options)
        if not self.primitive.direct:
            self._latch_submission_error()
        self.primitive.transfer()
        self._finalize_gather(ready, plan.block_table, counters)
        return ready

    def _latch_submission_error(self) -> None:
        error = self.primitive.workspace.error_code
        from vllm_ascend.ops.triton.kvio_graph import latch_submission_error

        latch_submission_error(error, self.error_latch)

    def _finalize_gather(self, ready: torch.Tensor, physical_table: torch.Tensor, counters: torch.Tensor) -> None:
        workspace = self.primitive.workspace
        from vllm_ascend.ops.triton.kvio_graph import finalize_gather

        finalize_gather(
            workspace.error_code,
            self.error_latch,
            workspace.io_nums,
            counters,
            ready,
            physical_table,
            _COMPACT_PLAN_CONTROL,
            TOPK,
            _PLAN_HEADER_WORDS,
        )

    def configure_writeback(self, pools: int, page_size: int) -> None:
        """Allocate tail PUT state before capture; registrations remain stable.

        Geometry rows are plane-major, then layer-major: local MR, remote byte
        offset, remote pages, token bytes, local pool stride, local token count.
        """
        self._require_host_boundary()
        if pools <= 0 or page_size <= 0:
            raise ValueError("KVIO writeback requires positive pools and page size")
        if self._writeback_geometry is not None:
            if (pools, page_size) != (self._writeback_pools, self._writeback_page_size):
                raise ValueError("KVIO writeback geometry cannot change after registration")
            return
        geometry = []
        for plane in range(_MAX_PLANES):
            for layer in self._layers.values():
                cache = layer.key if plane == 0 else layer.value
                metadata = layer.key_metadata if plane == 0 else layer.value_metadata
                mr_id = layer.key_mr_id if plane == 0 else layer.value_mr_id
                width = cache.shape[-1] * cache.element_size() if cache.numel() else 0
                tokens = self.primitive.local_regions[mr_id].numel() // width if width else 0
                if width and (tokens % pools or tokens // pools < 3 * page_size):
                    raise ValueError("KVIO local tail pools need a uniform stride of at least three pages")
                # Registered MLA caches retain their singleton KV-head axis;
                # compact test/adapter views omit it. Both have the same
                # contiguous page * token-bytes layout consumed by the ABI.
                if width and (
                    cache.ndim not in (3, 4) or cache.shape[1] != page_size or (cache.ndim == 4 and cache.shape[2] != 1)
                ):
                    raise ValueError("KVIO remote tail caches require [pages, page_size, (1), token_dim]")
                geometry.append((mr_id, int(metadata[0]), int(metadata[1]), width, tokens // pools, tokens))
        self._writeback_geometry = torch.tensor(geometry, dtype=torch.int64, device=self.device)
        states = _MAX_PLANES * len(self._layers) * pools * _TAIL_SLOTS
        self._writeback_snapshot = torch.empty((states, _PUT_SNAPSHOT_WORDS), dtype=torch.int64, device=self.device)
        self._writeback_pools, self._writeback_page_size = pools, page_size

    def writeback_completed_blocks(
        self,
        tags,
        valid,
        dirty,
        request_pools,
        host_blocks,
        confirmed,
        sampled_token_ids,
        num_requests: int,
        page_size: int,
    ) -> None:
        """TP1 plan → PUT → Wait → validate → dirty publication."""
        if num_requests == 0:
            return
        self.submit_writeback(
            tags, valid, dirty, request_pools, host_blocks, confirmed, sampled_token_ids, num_requests, page_size
        )
        self.validate_writeback(tags, valid, dirty, host_blocks)
        self.finalize_writeback(dirty)

    @_serialize_native
    def submit_writeback(
        self,
        tags: torch.Tensor,
        valid: torch.Tensor,
        dirty: torch.Tensor,
        request_pools: torch.Tensor,
        host_blocks: torch.Tensor,
        confirmed: torch.Tensor,
        sampled_token_ids: torch.Tensor,
        num_requests: int,
        page_size: int,
        *,
        write: bool = True,
    ) -> None:
        """Plan eligible pages and optionally submit owner PUT; retain all dirty state.

        The owner serializes this with Gather and joins writers before calling.
        A batch error preserves every dirty bit and permanently poisons the
        context. Sampling acceptance and descriptor counts stay on the device.
        """
        self._require_open()
        if self._writeback_geometry is None or self._writeback_snapshot is None:
            raise RuntimeError("KVIO configure_writeback must run before tail PUT or graph capture")
        pools, layers = self._writeback_pools, len(self._layers)
        shape = (_MAX_PLANES, layers, pools, _TAIL_SLOTS)
        if (
            page_size != self._writeback_page_size
            or tags.shape != shape
            or dirty.shape != shape
            or valid.shape != (*shape, page_size)
            or host_blocks.shape != (pools, _TAIL_SLOTS)
            or confirmed.shape != (pools,)
            or request_pools.ndim != 1
            or sampled_token_ids.ndim != 2
            or not 0 <= num_requests <= min(request_pools.numel(), sampled_token_ids.shape[0])
            or sampled_token_ids.shape[1] <= 0
        ):
            raise ValueError("KVIO writeback tensors must match configured tail geometry and request count")
        integer_types = (torch.int32, torch.int64)
        if any(t.dtype not in integer_types for t in (tags, dirty, request_pools, host_blocks, confirmed)):
            raise ValueError("KVIO tail indices and dirty state must be int32 or int64")
        if valid.dtype not in (torch.bool, torch.uint8) or sampled_token_ids.dtype not in integer_types:
            raise ValueError("KVIO tail validity must be bool/uint8 and sampled token IDs must be integer")
        for tensor in (tags, valid, dirty, request_pools, host_blocks, confirmed, sampled_token_ids):
            if tensor.device != self.device or (tensor is not sampled_token_ids and not tensor.is_contiguous()):
                raise ValueError("KVIO tail tensors must be contiguous on the registered device")
        ws = self.primitive.workspace
        if num_requests == 0:
            ws.io_nums.zero_()
            ws.error_code.zero_()
            self._latch_submission_error()
            return
        from vllm_ascend.ops.triton.kvio_writeback import plan_writeback

        plan_writeback(
            self._writeback_geometry,
            self._writeback_snapshot,
            tags,
            valid,
            dirty,
            request_pools,
            host_blocks,
            confirmed,
            sampled_token_ids,
            ws,
            pools,
            layers,
            page_size,
            num_requests,
        )
        self._latch_submission_error()
        if write:
            self.primitive.transfer(PUT_OPCODE)
        self._latch_submission_error()

    def validate_writeback(self, tags, valid, dirty, host_blocks) -> None:
        """Validate all completed generations before the TP group commit decision."""
        self._require_open()
        from vllm_ascend.ops.triton.kvio_writeback import validate_writeback

        validate_writeback(
            self._writeback_snapshot,
            tags,
            valid,
            dirty,
            host_blocks,
            self.primitive.workspace,
            self.error_latch,
            self._writeback_pools,
            self._writeback_page_size,
        )

    def finalize_writeback(self, dirty, *, record_io: bool = True) -> None:
        """Clear eligible local dirty bits only after every TP peer agreed success.

        The manager first publishes any collective error on every peer. Only
        the owner records physical PUT I/O; followers publish their local state.
        """
        self._require_open()
        from vllm_ascend.ops.triton.kvio_writeback import commit_writeback

        commit_writeback(
            self._writeback_snapshot,
            dirty,
            self.primitive.workspace,
            self.error_latch,
            self.put_counters,
            record_io=record_io,
        )

    @_serialize_native
    def write_tokens(self, layer_name, slots, key, value=None):
        """PUT actual token payloads to remote physical slots; PAD slots are no-op.

        Used by native prefill/current-KV ingress. Tail acceptance remains owned
        by submit_writeback, so speculative tail bytes are not published here.
        """
        from vllm_ascend.ops.triton.kvio_urma import plan_tokens

        layer = self._layers[layer_name]
        slots = slots.reshape(-1).to(device=self.device, dtype=torch.int64).contiguous()
        for source, metadata, shape in (
            (key, layer.key_metadata, layer.key),
            (value, layer.value_metadata, layer.value),
        ):
            if not shape.numel():
                if source is not None and source.numel():
                    raise ValueError("Nonempty payload for empty native KV plane")
                continue
            if source is None or source.dtype != shape.dtype or source.shape[-1] != shape.shape[-1]:
                raise ValueError("Native KV PUT dtype/width mismatch")
            source = source.reshape(-1, shape.shape[-1])
            if source.shape[0] != slots.numel():
                raise ValueError("Native KV PUT slots must match token rows")
            width = shape.shape[-1] * shape.element_size()
            chunk = min(self._stage_bytes // width, self.primitive.max_io)
            for start in range(0, slots.numel(), chunk):
                end = min(start + chunk, slots.numel())
                payload = source[start:end].contiguous().view(torch.uint8).reshape(-1)
                self._staging[0][: payload.numel()].copy_(payload)
                plan_tokens(
                    self.primitive.workspace,
                    slots[start:end],
                    width,
                    self._stage_mr,
                    int(metadata[0]),
                    shape.numel() * shape.element_size() // width,
                )
                self._latch_submission_error()
                self.primitive.transfer(PUT_OPCODE)
                self._latch_submission_error()

    def _upload_native_snapshot(self, layer_name, key, value, *, block_ids=None):
        layer = self._layers[layer_name]
        if key is None or key.ndim != layer.key.ndim or key.shape[1:] != layer.key.shape[1:]:
            raise ValueError("Native snapshot page layout mismatch")
        pages, page_size = key.shape[:2]
        if block_ids is None:
            if pages > layer.key.shape[0]:
                raise ValueError("Native snapshot exceeds remote pages")
            blocks = torch.arange(pages, dtype=torch.int64, device=self.device)
        else:
            if block_ids.ndim != 1 or block_ids.numel() != pages:
                raise ValueError("Native snapshot block IDs must match source pages")
            blocks = block_ids.to(device=self.device, dtype=torch.int64)
        offsets = torch.arange(page_size, device=self.device, dtype=torch.int64)
        slots = (blocks[:, None] * page_size + offsets).reshape(-1)
        self.write_tokens(layer_name, slots, key, value)

    @_serialize_native
    def upload_remote_bytes(self, layer_name, plane, offset, payload, *, verify=True):
        """Bounded P/D ingress: stage bytes on NPU, PUT, then optionally GET/hash.

        The P/D wire protocol still delivers its existing frame bytes to CPU;
        movement from NPU to remote Host DRAM always uses the real AIV path.
        """
        if not self.native or plane not in (0, 1):
            raise ValueError("Remote byte ingress requires native plane 0 or 1")
        layer = self._layers[layer_name]
        cache = layer.key if plane == 0 else layer.value
        metadata = layer.key_metadata if plane == 0 else layer.value_metadata
        if offset < 0 or offset + len(payload) > cache.numel() * cache.element_size():
            raise ValueError("Remote byte ingress exceeds KV plane")
        ws = self.primitive.workspace
        result = bytearray()
        for start in range(0, len(payload), self._stage_bytes):
            part = payload[start : start + self._stage_bytes]
            source = torch.frombuffer(bytearray(part), dtype=torch.uint8)
            stage = self._staging[0][: len(part)]
            stage.copy_(source)
            ws.io_nums.zero_()
            ws.io_nums[0] = 1
            ws.error_code.zero_()
            ws.mr_ids[0] = self._stage_mr
            ws.mr_offsets[0] = 0
            ws.block_lengths[0] = len(part)
            ws.remote_offsets[0] = int(metadata[0]) + offset + start
            self._latch_submission_error()
            self.primitive.transfer(PUT_OPCODE)
            self._latch_submission_error()
            if verify:
                stage.zero_()
                self.primitive.transfer()
                self._latch_submission_error()
                result.extend(stage.cpu().numpy().tobytes())
            self.check_step()
        return bytes(result)

    @_serialize_native
    def prepare_native_tail_pages(self, layer_name, metadata, manager):
        """Initialize historical tail prefixes through descriptors, never a VA load."""
        from vllm_ascend.ops.triton.sparse_offload_plan import prepare_tail_pages

        layer_index = manager._get_offload_layer_id(layer_name)
        storage = self._layers[layer_name]
        for plane, (cache, host, mr, remote) in enumerate(
            (
                (manager.topk_buffers_k[layer_index], storage.key, storage.key_mr_id, int(storage.key_metadata[0])),
                (
                    manager.topk_buffers_v[layer_index],
                    storage.value,
                    storage.value_mr_id,
                    int(storage.value_metadata[0]),
                ),
            )
        ):
            if not cache.numel():
                continue
            ws = self.primitive.workspace
            ws.io_nums.zero_()
            ws.error_code.zero_()
            if cache.dtype == torch.float8_e4m3fn:
                cache = cache.view(torch.int8)
            prepare_tail_pages(
                cache,
                host,
                metadata,
                manager.tail_tags[plane, layer_index],
                manager.tail_valid[plane, layer_index],
                manager.tail_dirty[plane, layer_index],
                manager.tail_errors[layer_index],
                manager.tail_confirmed,
                manager.tail_origin,
                manager.tail_request_pools,
                manager.tail_host_blocks,
                manager.block_size,
                layer_name == manager.offload_layer_names[0],
                host_address=manager.tail_addresses[2 + plane, layer_index : layer_index + 1],
                native_workspace=ws,
                native_mr=mr,
                native_remote=remote,
            )
            self._latch_submission_error()
            self.primitive.transfer()
            self._latch_submission_error()
