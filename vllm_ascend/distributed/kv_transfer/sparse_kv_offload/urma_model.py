# SPDX-License-Identifier: Apache-2.0
"""Fused remote Gather with native prefill ingress and accepted-tail writeback.

The colocated validation path retains the original mapped Host allocation for
framework registration only; remote main-KV reads never dereference that pool.
Each TP rank owns a disjoint remote arena and its own persistent queue set.
"""

from types import SimpleNamespace

import torch

from vllm_ascend.ops.urma_gather import RemotePlane, UrmaGatherPool


class UrmaModelStorage:
    def __init__(self, manager, caches):
        self.manager = manager
        config = manager.sparse_kv_offload_config.urma_config
        regions, self.hot_ids, self.source_ids = [], {}, {}
        geometry = []
        offset = 0
        self.remote = {}
        for plane in range(2):
            for layer, name in enumerate(manager.offload_layer_names):
                host = (manager.k_caches_cpu, manager.v_caches_cpu)[plane][layer]
                hot = (manager.topk_buffers_k, manager.topk_buffers_v)[plane][layer]
                width = hot.shape[-1] * hot.element_size()
                mr = len(regions) if hot.numel() else 0
                if hot.numel():
                    self.hot_ids[(layer, plane)] = mr
                    regions.append(hot)
                geometry.append([mr, offset, host.shape[0], width, hot.shape[1], 0])
                self.remote[(layer, plane)] = RemotePlane(offset, host.shape[0])
                offset += host.numel() * host.element_size()
        self.arena_bytes = offset
        base = manager.tp_rank * offset
        self.remote = {k: RemotePlane(v.offset + base, v.pages) for k, v in self.remote.items()}
        for row in geometry:
            row[1] += base
        for layer, name in enumerate(manager.offload_layer_names):
            for plane, tensor in enumerate(manager._as_cache_tuple(caches[name])[:2]):
                if tensor is not None and tensor.numel():
                    self.source_ids[(layer, plane)] = len(regions)
                    regions.append(tensor)
        capacity = (
            1 << (max(manager.max_num_tokens, 4 * manager.num_layers * manager.npu_pool_capacity, 2) - 1).bit_length()
        )
        import ubc_kvio_ext  # noqa: F401

        physical = torch.ops.kvio_ubc.physical_device_id(torch.npu.current_device())
        devices = config["device_names"]
        device_name = devices[str(physical)] if str(physical) in devices else devices[physical]
        self.pool = UrmaGatherPool(
            regions,
            library=config["library"],
            kernel=config["kernel"],
            endpoint=config["endpoint"],
            device_name=device_name,
            remote_bytes=(manager.tp_rank + 1) * offset,
            aivs=config.get("aivs", 8),
            window=config.get("window", 16),
            max_io=capacity,
        )
        ws = self.pool.workspace
        self.ws = SimpleNamespace(
            io_nums=ws[0],
            mr_ids=ws[1],
            mr_offsets=ws[2],
            block_lengths=ws[3],
            remote_offsets=ws[4],
            error_code=ws[5],
            wait_out=ws[6],
        )
        self.geometry = torch.tensor(geometry, dtype=torch.int64, device=self.pool.device)
        self.snapshot = torch.empty(
            (4 * manager.num_layers * manager.npu_pool_capacity, 3), dtype=torch.int64, device=self.pool.device
        )
        self.counters = torch.zeros(3, dtype=torch.int64, device=self.pool.device)
        self.host_address = torch.zeros(1, dtype=torch.int64, device=self.pool.device)
        self.by_pointer = {
            tensor.data_ptr(): (layer, plane)
            for (layer, plane), mr in self.hot_ids.items()
            for tensor in (regions[mr],)
        }

    def __call__(
        self, query, membership, prefix, table, key, value, host_key, host_value, ready, page_size, control, cores
    ):
        layer, plane = self.by_pointer[key.data_ptr()]
        if plane != 0:
            raise ValueError("Gather key does not refer to a registered K plane")
        return self.pool(
            query,
            membership,
            prefix,
            table,
            key,
            value,
            self.remote[layer, 0],
            self.remote[layer, 1] if value.numel() else None,
            ready,
            page_size,
            control,
            cores,
        )

    def prefill(self, layer_name, slots):
        from vllm_ascend.ops.triton.kvio_urma import plan_tokens

        layer = self.manager._get_offload_layer_id(layer_name)
        with self.pool.transaction():
            for plane in range(2):
                if (layer, plane) not in self.source_ids:
                    continue
                mr = self.source_ids[layer, plane]
                width = (self.manager.token_size_bytes_k, self.manager.token_size_bytes_v)[plane]
                remote = self.remote[layer, plane]
                plan_tokens(
                    self.ws,
                    slots.reshape(-1),
                    width,
                    mr,
                    remote.offset,
                    remote.pages * self.manager.block_size,
                    paged=True,
                )
                self.pool.transfer(0x45)

    def prepare_tail(self, layer_name, metadata):
        from vllm_ascend.ops.triton.sparse_offload_plan import prepare_tail_pages

        m = self.manager
        layer = m._get_offload_layer_id(layer_name)
        with self.pool.transaction():
            self.ws.io_nums.zero_()
            self.ws.error_code.zero_()
            for plane in range(2):
                if (layer, plane) not in self.hot_ids:
                    continue
                cache = (m.topk_buffers_k, m.topk_buffers_v)[plane][layer]
                host = (m.k_caches_cpu, m.v_caches_cpu)[plane][layer]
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
                    host_address=self.host_address,
                    native_workspace=self.ws,
                    native_mr=self.hot_ids[layer, plane],
                    native_remote=self.remote[layer, plane].offset,
                )
            self.pool.transfer(0x46)

    def writeback(self, metadata, sampled):
        from vllm_ascend.ops.triton.kvio_writeback import commit_writeback, plan_writeback, validate_writeback

        m = self.manager
        if metadata.num_decodes:
            with self.pool.transaction():
                plan_writeback(
                    self.geometry,
                    self.snapshot,
                    m.tail_tags,
                    m.tail_valid,
                    m.tail_dirty,
                    m.tail_request_pools,
                    m.tail_host_blocks,
                    m.tail_confirmed,
                    sampled,
                    self.ws,
                    m.npu_pool_capacity,
                    m.num_layers,
                    m.block_size,
                    metadata.num_decodes,
                )
                self.pool.transfer(0x45)
                validate_writeback(
                    self.snapshot,
                    m.tail_tags,
                    m.tail_valid,
                    m.tail_dirty,
                    m.tail_host_blocks,
                    self.ws,
                    self.pool.workspace[7],
                    m.npu_pool_capacity,
                    m.block_size,
                )
                failed = (self.pool.workspace[7] != 0).to(torch.int32)
                if m.tp_size > 1:
                    m.tp_group.all_reduce(failed)
                self.pool.workspace[7].copy_(
                    torch.where(self.pool.workspace[7] != 0, self.pool.workspace[7], torch.where(failed != 0, -53, 0))
                )
                commit_writeback(self.snapshot, m.tail_dirty, self.ws, self.pool.workspace[7], self.counters)
        # This runs at the existing sampler/writeback host boundary, outside
        # Graph capture, once per engine step rather than once per model layer.
        self.pool.check()
        m.tail_writeback_done = torch.npu.current_stream().record_event()

    def guard(self, output):
        from vllm_ascend.ops.triton.kvio_graph import guard_attention_output

        return guard_attention_output(output, self.pool.workspace[7])
