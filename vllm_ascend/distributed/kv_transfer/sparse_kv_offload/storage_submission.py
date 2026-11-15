# SPDX-License-Identifier: Apache-2.0
"""Shared device ordering for the two KV storage backends."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class StorageResult:
    ready_plan: torch.Tensor | None
    completed: object

    def wait_on(self, stream):
        stream.wait_event(self.completed)
        return self.ready_plan


def submit_storage(backend, operation, tensors):
    import torch_npu

    if backend._closed or backend._closing:
        raise RuntimeError("KV storage backend is closing or closed")
    producer = torch_npu.npu.current_stream()
    stream = backend.submission_stream(producer)
    if stream != producer:
        stream.wait_event(producer.record_event())
    for tensor in tensors:
        if tensor is not None:
            tensor.record_stream(stream)
    try:
        with torch_npu.npu.stream(stream):
            ready_plan = operation()
    except BaseException:
        producer.wait_event(stream.record_event())
        raise
    return StorageResult(ready_plan, stream.record_event())


def gather_async(backend, plan, layer_name, membership, ready_plan, *, purpose="demand"):
    if ready_plan is None:
        raise ValueError("Storage Gather requires a private ready_plan plan")
    return submit_storage(
        backend,
        lambda: backend.gather_plan(plan, layer_name, membership, ready_plan, purpose),
        (
            plan.topk,
            membership,
            plan.common_inputs.stable_prefix_lens,
            plan.common_inputs.full_kv_block_table,
            plan.block_table,
            getattr(plan, "miss_ranks", None),
            ready_plan,
        ),
    )


def create_backend(manager):
    from .memfabric_backend import MemFabricMappedBackend
    from .urma_backend import UrmaKVBackend

    if torch.npu.is_current_stream_capturing():
        raise RuntimeError("Storage backend must be initialized before Graph capture")
    if manager.native_storage is not None:
        return UrmaKVBackend.from_manager(manager)
    return MemFabricMappedBackend(manager)
