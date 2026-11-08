# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Worker-owned KVIO mock storage, registrations and Gather context.

The remote segment is an NPU allocation for functional validation, not a
network transport. CPU cache tensors remain ordinary snapshot staging buffers;
their addresses are never passed to an NPU kernel.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.kvio_mock_ops import (
    DEFAULT_MAX_IO,
    TOPK,
    KVIOPrimitiveMock,
)

if TYPE_CHECKING:
    from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.dsa_plan_backend import DsaPlan

_COMPACT_PLAN_CONTROL = 2080
_PLAN_HEADER_WORDS = 16
_GATHER_CORES = 32
_DESCRIPTOR_WORDS = 5
_HASH_WORDS_PER_IO = 8
_SCALAR_RESERVE_WORDS = 8
_MAX_PLANES = 2
_MR_WORDS = 2
_TAIL_SLOTS = 2


def estimate_workspace_bytes(rows: int, layers: int, pools: int) -> int:
    """Estimate tensor payload bytes, excluding allocator rounding/metadata.

    Reserve both MR planes even for packed C8 and round scalar payloads up to
    int64 words. The variable remote segment is budgeted separately per block.
    """
    descriptors = (_DESCRIPTOR_WORDS + _HASH_WORDS_PER_IO) * DEFAULT_MAX_IO
    registration = _MAX_PLANES * layers * _MR_WORDS
    scalar_and_mr = (_SCALAR_RESERVE_WORDS + registration) * torch.int64.itemsize
    ready = rows * (_COMPACT_PLAN_CONTROL + _PLAN_HEADER_WORDS) * torch.int16.itemsize
    audit = _MAX_PLANES * layers * pools * _TAIL_SLOTS * torch.int32.itemsize
    return descriptors * torch.int64.itemsize + scalar_and_mr + ready + audit


@dataclass(frozen=True)
class _LayerStorage:
    key: torch.Tensor
    value: torch.Tensor
    key_metadata: torch.Tensor
    value_metadata: torch.Tensor
    key_mr_id: int
    value_mr_id: int


class KVIOBackend:
    """Own stable local MR IDs and one serial Gather workspace per worker."""

    def __init__(
        self,
        layer_names: list[str],
        local_keys: list[torch.Tensor],
        local_values: list[torch.Tensor],
        host_keys: list[torch.Tensor],
        host_values: list[torch.Tensor],
        max_rows: int,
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
        device = local_keys[0].device
        self.remote_pool_bytes = sum(t.numel() * t.element_size() for t in (*host_keys, *host_values))
        self.remote_pool = torch.zeros(self.remote_pool_bytes, dtype=torch.uint8, device=device)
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
        self.primitive = KVIOPrimitiveMock(tuple(local_regions), self.remote_pool, max_io=DEFAULT_MAX_IO)
        self.consumer_plan = torch.empty(
            (max_rows, 1, _COMPACT_PLAN_CONTROL + _PLAN_HEADER_WORDS), dtype=torch.int16, device=device
        )
        self.stats: dict[str, int] = {
            "gather_calls": 0,
            "get_descriptors": 0,
            "mock_writeback_planes": 0,
            "mock_writeback_bytes": 0,
        }

    def host_metadata(self, layer_name: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Return offsets/pages for the unchanged 12-argument Gather ABI."""
        layer = self._layers[layer_name]
        return layer.key_metadata, layer.value_metadata

    def remote_caches(self, layer_name: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Return mock remote views for tail-page initialization and writeback."""
        layer = self._layers[layer_name]
        return layer.key, layer.value

    def upload_snapshot(
        self,
        layer_name: str,
        key: torch.Tensor,
        value: torch.Tensor | None = None,
        *,
        block_ids: torch.Tensor | None = None,
    ) -> None:
        """Load actual payload into the same remote segment used by GET."""
        for source, destination in zip((key, value), self.remote_caches(layer_name)):
            if not destination.numel():
                if source is not None and source.numel():
                    raise ValueError("KVIO snapshot has a nonempty plane for an empty remote cache")
                continue
            if source is None or source.dtype != destination.dtype or source.shape[1:] != destination.shape[1:]:
                raise ValueError("KVIO snapshot plane dtype and block layout must match the remote cache")
            if block_ids is None:
                if source.shape[0] > destination.shape[0]:
                    raise ValueError("KVIO snapshot exceeds remote cache capacity")
                destination[: source.shape[0]].copy_(source)
            else:
                if block_ids.ndim != 1 or block_ids.numel() != source.shape[0]:
                    raise ValueError("KVIO snapshot block IDs must match the payload block count")
                destination.index_copy_(
                    0, block_ids.to(device=destination.device, dtype=torch.int64), source.to(destination.device)
                )

    def gather(
        self,
        layer_name: str,
        plan: "DsaPlan",
        membership: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        page_size: int,
    ) -> torch.Tensor:
        layer = self._layers[layer_name]
        rows = plan.topk.shape[0]
        if plan.control_offset != _COMPACT_PLAN_CONTROL or rows > self.consumer_plan.shape[0]:
            raise ValueError("KVIO Gather requires a bounded compact turbo plan")
        ready = self.consumer_plan[:rows]
        self.primitive.gather(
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
            key_mr_id=layer.key_mr_id,
            value_mr_id=layer.value_mr_id,
        )
        # Eager-only validation intentionally synchronizes before SFA can use
        # routes whose transfer failed. Graph support needs device error state.
        self.primitive.check_error()
        # This eager-only audit is deliberate; no descriptor payload is read
        # back to implement the transport itself.
        self.stats["gather_calls"] += 1
        self.stats["get_descriptors"] += int(self.primitive.workspace.io_nums[0].item())
        return ready

    def record_mock_writeback(self, before: torch.Tensor, after: torch.Tensor, page_size: int) -> None:
        """Audit the equivalent tail PUT, distinct from GetPutBatch PUT.

        The existing tail kernel owns accepted-prefix checks and clears dirty
        only after copying the complete page into this context's remote views.
        """
        committed = ((before != 0) & (after == 0)).sum(dim=(2, 3)).cpu().tolist()
        for index, storage in enumerate(self._layers.values()):
            for plane, cache in enumerate((storage.key, storage.value)):
                count = int(committed[plane][index])
                self.stats["mock_writeback_planes"] += count
                self.stats["mock_writeback_bytes"] += count * page_size * cache.shape[-1] * cache.element_size()
