# SPDX-License-Identifier: Apache-2.0
"""Mapped-memory implementation of the common KV storage backend contract."""

import torch

from .storage_submission import gather_async, submit_storage

_TOPK = 2048
_PLAN_HEADER_WORDS = 16


class MemFabricMappedBackend:
    """Gather mapped Host KV while preserving the fused-attention fast path."""

    def __init__(self, manager):
        import torch_npu

        self.manager = manager
        self._closed = False
        self._closing = False
        self.stream = getattr(manager, "kvio_stream", None) or torch_npu.npu.Stream()
        device = manager.topk_buffers_k[0].device
        self.error_latch = torch.zeros(1, dtype=torch.int32, device=device)
        self.counters = torch.zeros(2, dtype=torch.int64, device=device)
        self._has_gather = False

    def _require_open(self):
        if self._closed or self._closing:
            raise RuntimeError("KV storage backend is closing or closed")

    def gather_async(self, plan, layer_name, membership, ready_plan, *, purpose="demand"):
        return gather_async(self, plan, layer_name, membership, ready_plan, purpose=purpose)

    def put_blocks_async(self, common, sampled):
        return submit_storage(self, lambda: self.put_blocks(common, sampled), (sampled,))

    def gather_plan(self, plan, layer_name, membership, ready_plan, purpose):
        self._require_open()
        self._has_gather = True
        from vllm_ascend.ops.triton.kvio_graph import finalize_gather
        from vllm_ascend.ops.triton.mapped_kv_gather import gather

        from .storage_plan import prepare_logical_plan

        manager = self.manager
        layer_index = manager._get_offload_layer_id(layer_name)
        key, value = manager.topk_buffers_k[layer_index], manager.topk_buffers_v[layer_index]
        host_key, host_value = manager.get_fused_overlap_cpu_kv_inputs(layer_name)
        if (
            ready_plan.shape != membership.shape
            or ready_plan.dtype != torch.int16
            or ready_plan.device != key.device
            or plan.topk.device != key.device
        ):
            raise ValueError("Mapped Gather requires matching private int16 ready storage")
        if torch._C._is_alias_of(ready_plan, membership):
            raise ValueError("Mapped Gather ready must not alias membership")
        if not all(t.is_contiguous() for t in (key, value, host_key, host_value, ready_plan, membership)):
            raise ValueError("Mapped Gather requires contiguous KV and plan storage")
        if (
            host_key.dtype != key.dtype
            or host_key.shape[-1] != key.shape[-1]
            or host_key.numel() % (manager.block_size * key.shape[-1])
        ):
            raise ValueError("Mapped K layout differs from resident KV")
        if value.numel() and (
            host_value.dtype != value.dtype
            or host_value.shape[-1] != value.shape[-1]
            or host_value.numel() // host_value.shape[-1] != host_key.numel() // host_key.shape[-1]
            or value.numel() // value.shape[-1] != key.numel() // key.shape[-1]
        ):
            raise ValueError("Mapped V layout differs from K token geometry")
        logical = prepare_logical_plan(
            plan.topk,
            membership,
            plan.common_inputs.stable_prefix_lens,
            plan.common_inputs.full_kv_block_table,
            getattr(plan, "miss_ranks", None),
            manager.block_size,
            key.numel() // key.shape[-1],
            host_key.numel() // (manager.block_size * host_key.shape[-1]),
            plan.control_offset,
            getattr(plan, "storage_logical_cache", None),
        )
        ready_plan.copy_(logical.ready)
        gather(logical, host_key, key, self.error_latch)
        if value.numel():
            gather(logical, host_value, value, self.error_latch)
        finalize_gather(
            logical.error_code,
            self.error_latch,
            logical.io_nums,
            self.counters,
            ready_plan,
            plan.block_table,
            plan.control_offset,
            _TOPK,
            _PLAN_HEADER_WORDS,
        )
        return ready_plan

    def prepare_tail_pages(self, layer_name, metadata):
        self._require_open()
        from vllm_ascend.ops.triton.sparse_offload_plan import prepare_tail_pages

        manager = self.manager
        layer = manager._get_offload_layer_id(layer_name)
        host_k, host_v = manager.get_fused_overlap_cpu_kv_inputs(layer_name)
        for plane, (cache, host) in enumerate(
            ((manager.topk_buffers_k[layer], host_k), (manager.topk_buffers_v[layer], host_v))
        ):
            if cache.numel():
                # Packed FP8 is payload here: preserve every byte in tail copies.
                if cache.dtype == torch.float8_e4m3fn:
                    cache, host = cache.view(torch.int8), host.view(torch.int8)
                # Track both C16 planes independently: neither may reuse a
                # dirty page before its complete payload has reached Host.
                prepare_tail_pages(
                    cache,
                    host,
                    metadata,
                    manager.tail_tags[plane, layer],
                    manager.tail_valid[plane, layer],
                    manager.tail_dirty[plane, layer],
                    manager.tail_errors[layer],
                    manager.tail_confirmed,
                    manager.tail_origin,
                    manager.tail_request_pools,
                    manager.tail_host_blocks,
                    manager.block_size,
                    layer_name == manager.offload_layer_names[0],
                    # Reuse the registered address tensor. Constructing it
                    # from a Python integer here performs a synchronous H2D
                    # copy, which is forbidden during GLOBAL graph capture.
                    host_address=manager.tail_addresses[2 + plane, layer : layer + 1],
                )

    def put_blocks(self, common, sampled):
        self._require_open()
        from vllm_ascend.ops.triton.sparse_offload_plan import commit_completed_tail_blocks

        manager = self.manager
        cache = manager.topk_buffers_k[0]
        commit_completed_tail_blocks(
            manager.tail_addresses,
            manager.tail_tags,
            manager.tail_valid,
            manager.tail_dirty,
            manager.tail_request_pools,
            manager.tail_host_blocks,
            manager.tail_confirmed,
            sampled,
            common.num_decodes,
            cache.view(torch.int8) if cache.dtype == torch.float8_e4m3fn else cache,
            manager.topk_buffers_v[0].shape[-1],
            manager.block_size,
            manager.tp_rank == 0,
        )

    def check_step(self, error=None):
        if error is not None:
            raise error
        # Preserve the existing fused mapped-attention path: it submits no
        # storage Gather and has no soft transfer status to read or reduce.
        if not self._has_gather:
            return
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError("Storage error checks must run outside Graph capture")
        if self.manager.tp_size > 1:
            reduced = self.manager.tp_group.all_reduce(self.error_latch)
            self.error_latch.copy_(reduced)
        if int(self.error_latch.cpu()[0]):
            raise RuntimeError("Mapped KV storage is poisoned; rebuild the engine")

    def submission_stream(self, producer):
        return self.stream

    def commit_blocks(self):
        return False

    def close(self):
        if not self._closed:
            if torch.npu.is_current_stream_capturing():
                raise RuntimeError("Mapped storage must close outside Graph capture")
            self._closing = True
            # The manager owns mapped allocations; drain before it releases them.
            self.stream.synchronize()
            self._closed = True
