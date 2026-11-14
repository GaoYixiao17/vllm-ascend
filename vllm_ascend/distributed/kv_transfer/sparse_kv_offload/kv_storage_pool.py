# SPDX-License-Identifier: Apache-2.0
"""Storage operations share stream ownership; cache policy belongs to the manager."""

from dataclasses import dataclass

import torch
import torch_npu


@dataclass(frozen=True)
class StorageResult:
    ready_plan: torch.Tensor | None
    completed: object

    def wait_on(self, stream):
        stream.wait_event(self.completed)
        return self.ready_plan


class KVStoragePool:
    def __init__(self, manager):
        self._closed = False
        self.manager = manager
        width = 2096 if manager.lookup_backend == "turbo_lookup" else 16400
        self.ready_plan = torch.empty(
            (manager.max_num_topk_rows, 1, width), dtype=torch.int16, device=manager.topk_buffers_k[0].device
        )
        self.stream = getattr(manager, "kvio_stream", None) or torch_npu.npu.Stream()

    def _submit(self, operation, tensors):
        if self._closed:
            raise RuntimeError("KV storage pool is closed")
        producer = torch_npu.npu.current_stream()
        self.stream.wait_event(producer.record_event())
        for tensor in tensors:
            if tensor is not None:
                tensor.record_stream(self.stream)
        try:
            with torch_npu.npu.stream(self.stream):
                ready = operation()
        except BaseException:
            producer.wait_event(self.stream.record_event())
            raise
        return StorageResult(ready, self.stream.record_event())

    def gather_async(self, plan, layer_name, membership, ready_plan, *, purpose="demand"):
        if ready_plan is None:
            raise ValueError("Storage Gather requires a private ready plan")
        return self._submit(
            lambda: self._gather(plan, layer_name, membership, ready_plan, purpose),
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

    def put_blocks_async(self, common, sampled):
        return self._submit(lambda: self._put(common, sampled), (sampled,))

    def prepare_tail_pages(self, layer_name, metadata):
        raise NotImplementedError

    def commit_blocks(self):
        return False

    def check_step(self, error=None):
        raise NotImplementedError

    def close(self):
        if not self._closed:
            self.stream.synchronize()
            self._closed = True


class URMAKVStoragePool(KVStoragePool):
    def __init__(self, manager):
        super().__init__(manager)
        self.backend = manager.kvio_backend
        self._pending_blocks = False

    def _gather(self, plan, name, membership, ready, purpose):
        m = self.manager
        i = m._get_offload_layer_id(name)
        return self.backend.gather(
            name,
            plan,
            membership,
            m.topk_buffers_k[i],
            m.topk_buffers_v[i],
            m.block_size,
            consumer_plan=ready,
            purpose=purpose,
        )

    def prepare_tail_pages(self, layer_name, metadata):
        self.backend.prepare_native_tail_pages(layer_name, metadata, self.manager)

    def _put(self, common, sampled):
        m = self.manager
        self._pending_blocks = common.num_decodes > 0
        if not self._pending_blocks:
            return
        arguments = (
            m.tail_tags,
            m.tail_valid,
            m.tail_dirty,
            m.tail_request_pools,
            m.tail_host_blocks,
            m.tail_confirmed,
            sampled,
            common.num_decodes,
            m.block_size,
        )
        if m.tp_size == 1:
            self.backend.writeback_completed_blocks(*arguments)
        else:
            self.backend.submit_writeback(*arguments, write=m.tp_rank == 0)
            self.backend.validate_writeback(m.tail_tags, m.tail_valid, m.tail_dirty, m.tail_host_blocks)

    def commit_blocks(self):
        if self.manager.tp_size > 1 and self._pending_blocks:
            self.backend.finalize_writeback(self.manager.tail_dirty, record_io=self.manager.tp_rank == 0)
            return True
        return False

    def check_step(self, error=None):
        m = self.manager
        if m.tp_size == 1:
            if error is not None:
                raise error
            self.backend.check_step()
            return
        code = 0
        try:
            code = self.backend.error_code()
        except Exception as exc:
            error = error or exc
        local = (code or (-55 if error is not None else 0), str(error) if error is not None else None)
        statuses = [None] * m.tp_size
        torch.distributed.all_gather_object(statuses, local, group=m.tp_group.cpu_group)
        failed = next((status for status in statuses if status[0]), None)
        if failed is not None:
            try:
                self.backend.publish_group_error(failed[0])
            finally:
                raise RuntimeError(f"KV storage TP{m.tp_size} failed: {statuses}; rebuild the engine")

    def close(self):
        if self._closed:
            return
        self.stream.synchronize()
        self.backend.close(unlink=False)
        self._closed = True


class MemFabricKVStoragePool(KVStoragePool):
    def __init__(self, manager):
        super().__init__(manager)
        device = manager.topk_buffers_k[0].device
        self.error_latch = torch.zeros(1, dtype=torch.int32, device=device)
        self.counters = torch.zeros(2, dtype=torch.int64, device=device)
        self._has_gather = False

    def _gather(self, plan, name, membership, ready, purpose):
        self._has_gather = True
        from vllm_ascend.ops.triton.kvio_graph import finalize_gather
        from vllm_ascend.ops.triton.mapped_kv_gather import gather

        from .storage_plan import prepare_logical_plan

        m = self.manager
        i = m._get_offload_layer_id(name)
        k, v = m.topk_buffers_k[i], m.topk_buffers_v[i]
        hk, hv = m.get_fused_overlap_cpu_kv_inputs(name)
        if (
            ready.shape != membership.shape
            or ready.dtype != torch.int16
            or ready.device != k.device
            or plan.topk.device != k.device
        ):
            raise ValueError("Mapped Gather requires matching private int16 ready storage")
        if torch._C._is_alias_of(ready, membership):
            raise ValueError("Mapped Gather ready must not alias membership")
        if not all(t.is_contiguous() for t in (k, v, hk, hv, ready, membership)):
            raise ValueError("Mapped Gather requires contiguous KV and plan storage")
        kb = k.shape[-1] * k.element_size()
        if hk.dtype != k.dtype or hk.shape[-1] != k.shape[-1] or hk.numel() % (m.block_size * k.shape[-1]):
            raise ValueError("Mapped K layout differs from resident KV")
        if v.numel() and (
            hv.dtype != v.dtype
            or hv.shape[-1] != v.shape[-1]
            or hv.numel() // hv.shape[-1] != hk.numel() // hk.shape[-1]
            or v.numel() // v.shape[-1] != k.numel() // k.shape[-1]
        ):
            raise ValueError("Mapped V layout differs from K token geometry")
        logical = prepare_logical_plan(
            plan.topk,
            membership,
            plan.common_inputs.stable_prefix_lens,
            plan.common_inputs.full_kv_block_table,
            getattr(plan, "miss_ranks", None),
            m.block_size,
            k.numel() * k.element_size() // kb,
            hk.numel() // (m.block_size * hk.shape[-1]),
            plan.control_offset,
            getattr(plan, "storage_logical_cache", None),
        )
        ready.copy_(logical.ready)
        gather(logical, hk, k, self.error_latch)
        if v.numel():
            gather(logical, hv, v, self.error_latch)
        finalize_gather(
            logical.error_code,
            self.error_latch,
            logical.io_nums,
            self.counters,
            ready,
            plan.block_table,
            plan.control_offset,
            2048,
            16,
        )
        return ready

    def prepare_tail_pages(self, layer_name, metadata):
        from vllm_ascend.ops.triton.sparse_offload_plan import prepare_tail_pages

        m = self.manager
        layer = m._get_offload_layer_id(layer_name)
        host_k, host_v = m.get_fused_overlap_cpu_kv_inputs(layer_name)
        for plane, (cache, host) in enumerate(((m.topk_buffers_k[layer], host_k), (m.topk_buffers_v[layer], host_v))):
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
                    m.tail_tags[plane, layer],
                    m.tail_valid[plane, layer],
                    m.tail_dirty[plane, layer],
                    m.tail_errors[layer],
                    m.tail_confirmed,
                    m.tail_origin,
                    m.tail_request_pools,
                    m.tail_host_blocks,
                    m.block_size,
                    layer_name == m.offload_layer_names[0],
                    # Reuse the registered address tensor. Constructing it
                    # from a Python integer here performs a synchronous H2D
                    # copy, which is forbidden during GLOBAL graph capture.
                    host_address=m.tail_addresses[2 + plane, layer : layer + 1],
                )

    def _put(self, common, sampled):
        from vllm_ascend.ops.triton.sparse_offload_plan import commit_completed_tail_blocks

        m = self.manager
        cache = m.topk_buffers_k[0]
        commit_completed_tail_blocks(
            m.tail_addresses,
            m.tail_tags,
            m.tail_valid,
            m.tail_dirty,
            m.tail_request_pools,
            m.tail_host_blocks,
            m.tail_confirmed,
            sampled,
            common.num_decodes,
            cache.view(torch.int8) if cache.dtype == torch.float8_e4m3fn else cache,
            m.topk_buffers_v[0].shape[-1],
            m.block_size,
            m.tp_rank == 0,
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


def create_storage_pool(manager):
    if torch.npu.is_current_stream_capturing():
        raise RuntimeError("Storage pool must be initialized before Graph capture")
    implementation = URMAKVStoragePool if manager.kvio_backend is not None else MemFabricKVStoragePool
    return implementation(manager)
