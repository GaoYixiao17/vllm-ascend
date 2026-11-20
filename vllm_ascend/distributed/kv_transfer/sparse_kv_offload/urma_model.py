# SPDX-License-Identifier: Apache-2.0
"""Fused remote Gather with native prefill ingress and accepted-tail writeback.

Remote planes use metadata-only tensors for framework layout registration.
Main-KV reads use native URMA and never dereference a Host mapping.
TP ranks share one remote arena and own independent persistent queue sets.
"""

import os
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace

import torch

from vllm_ascend.ops.urma_gather import RemotePlane, UrmaGatherPool

_SNAPSHOT_STAGING_BYTES = 8 * 1024 * 1024
_URMA_WRITE = 0x45


class UrmaModelStorage:
    def __init__(self, manager, caches):
        self.manager = manager
        config = manager.sparse_kv_offload_config.urma_config
        dp_rank = manager.vllm_config.parallel_config.data_parallel_rank
        endpoints = config.get("endpoints_by_dp_rank")
        if endpoints is None:
            endpoint = config["endpoint"]
            pool_rank = dp_rank
        else:
            if len(endpoints) != manager.vllm_config.parallel_config.data_parallel_size:
                raise ValueError("Provide one URMA endpoint per data-parallel rank")
            endpoint = endpoints[dp_rank]
            peers = [rank for rank, path in enumerate(endpoints) if path == endpoint]
            pool_rank = peers.index(dp_rank)
        self.shared_layout = None
        if os.environ.get("KVIO_SHARED_PREFIX_DIGEST"):
            from .shared_prefix import SharedPrefixLayout

            pool_ranks = manager.vllm_config.parallel_config.data_parallel_size if endpoints is None else len(peers)
            self.shared_layout = SharedPrefixLayout(manager, endpoint, dp_rank, pool_rank, pool_ranks)
        layout = self.shared_layout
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
                pages = layout.pages if layout else host.shape[0]
                write_end = layout.limit if layout else pages
                write_begin = layout.first if layout else 0
                geometry.append([mr, offset, write_end, width, hot.shape[1], write_begin])
                self.remote[(layer, plane)] = RemotePlane(offset, pages)
                offset += pages * host[0].numel() * host.element_size() if host.numel() else 0
        self.arena_bytes = offset
        if layout:
            layout.register(manager, geometry, offset)
        base = 0 if layout else config.get("remote_base_offset", pool_rank * offset)
        if type(base) is not int or base < 0:
            raise ValueError("remote_base_offset must be a nonnegative integer")
        self.remote = {k: RemotePlane(v.offset + base, v.pages) for k, v in self.remote.items()}
        for row in geometry:
            row[1] += base
        for layer, name in enumerate(manager.offload_layer_names):
            for plane, tensor in enumerate(manager._as_cache_tuple(caches[name])[:2]):
                if manager.tp_rank == 0 and tensor is not None and tensor.numel():
                    self.source_ids[(layer, plane)] = len(regions)
                    regions.append(tensor)
        self.snapshot_staging_id = None
        if not manager.sparse_kv_offload_config.keep_device_kv_cache:
            self.snapshot_staging_id = len(regions)
            regions.append(torch.empty(_SNAPSHOT_STAGING_BYTES, dtype=torch.uint8, device=regions[0].device))
        if manager.tp_size > 1:
            layout = [(row[1], row[2], row[3]) for row in geometry]
            layouts = [None] * manager.tp_size
            torch.distributed.all_gather_object(layouts, layout, group=manager.tp_group.cpu_group)
            if any(peer != layout for peer in layouts):
                raise ValueError("TP ranks disagree on the shared remote KV layout")
        capacity = (
            1 << (max(manager.max_num_tokens, 4 * manager.num_layers * manager.npu_pool_capacity, 2) - 1).bit_length()
        )
        import vllm_ascend.vllm_ascend_C  # noqa: F401

        physical = torch.ops.kvio_ubc.physical_device_id(torch.npu.current_device())
        devices = config["device_names"]
        device_name = devices[str(physical)] if str(physical) in devices else devices[physical]
        self._pool_options = dict(
            library=config["library"],
            kernel=config["kernel"],
            endpoint=endpoint,
            device_name=device_name,
            remote_bytes=base + offset,
            aivs=config.get("aivs", 8),
            window=config.get("window", 16),
            max_io=capacity,
            completion_interval=config.get("completion_interval"),
            max_inflight=config.get("max_inflight"),
        )
        self.pool = UrmaGatherPool(regions, **self._pool_options)
        self._prefetch_regions = regions[: len(self.hot_ids)]
        self.prefetch_pool = None
        self._prefetch_stream = None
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

    def bind_prefetch_stream(self, stream):
        """Own separate queues/workspace for copies overlapping model compute."""
        if self.prefetch_pool is not None:
            if stream != self._prefetch_stream:
                raise ValueError("URMA prefetch stream is immutable")
            return
        with torch.npu.stream(stream):
            self.prefetch_pool = UrmaGatherPool(self._prefetch_regions, **self._pool_options)
        self._prefetch_stream = stream

    @contextmanager
    def capture_scope(self):
        with ExitStack() as stack:
            for pool in (self.pool, self.prefetch_pool):
                if pool is not None:
                    stack.enter_context(pool.capture_scope())
            yield

    @contextmanager
    def transaction(self):
        # Graph finalizers join follower copies into the replay's main stream.
        # Its completion event therefore retires both persistent queue owners.
        with ExitStack() as stack:
            for pool in (self.pool, self.prefetch_pool):
                if pool is not None:
                    stack.enter_context(pool.transaction())
            yield

    def join_prefetch(self):
        """Propagate sticky read failures after the consumer's event wait."""
        if self.prefetch_pool is not None:
            error = self.pool.workspace[7]
            error.copy_(torch.where(error != 0, error, self.prefetch_pool.workspace[7]))

    def shared_snapshot(self, digest, tokens):
        if self.shared_layout is None:
            raise RuntimeError("Configure a shared prefix before restoring a shared snapshot")
        return self.shared_layout.snapshot(digest, tokens)

    def put_snapshot_blocks(self, layer, plane, block_ids, payload):
        """Restore complete prompt blocks before publishing the request to Decode."""
        if self.snapshot_staging_id is None:
            raise RuntimeError("Snapshot ingress requires a Decode-only URMA arena")
        if self.shared_layout:
            block_ids = self.shared_layout.snapshot_ids(layer, plane, block_ids, payload)
        remote = self.remote[layer, plane]
        staging = self.pool.regions[self.snapshot_staging_id]
        blocks = len(block_ids)
        if not blocks or payload.device.type != "cpu" or not payload.is_contiguous():
            raise ValueError("Snapshot PUT requires contiguous CPU blocks")
        payload = payload.view(torch.uint8).reshape(blocks, -1)
        block_bytes = payload.shape[1]
        if (
            block_bytes <= 0
            or block_bytes > staging.numel()
            or len(set(block_ids)) != blocks
            or min(block_ids) <= 0
            or max(block_ids) >= remote.pages
        ):
            raise ValueError("Invalid URMA snapshot block range or size")

        batch_size = min(staging.numel() // block_bytes, self.ws.mr_ids.numel())
        # A synchronous pool check makes the staging buffer reusable and
        # prevents the connector from publishing a failed remote write.
        for start in range(0, blocks, batch_size):
            stop = min(start + batch_size, blocks)
            count = stop - start
            with self.pool.transaction():
                staging[: count * block_bytes].copy_(payload[start:stop].reshape(-1))
                self.ws.io_nums[0].fill_(count)
                self.ws.io_nums[1].zero_()
                self.ws.error_code.zero_()
                self.ws.mr_ids[:count].fill_(self.snapshot_staging_id)
                offsets = torch.arange(count, dtype=torch.int64) * block_bytes
                self.ws.mr_offsets[:count].copy_(offsets)
                self.ws.block_lengths[:count].fill_(block_bytes)
                destinations = torch.tensor(block_ids[start:stop], dtype=torch.int64) * block_bytes + remote.offset
                self.ws.remote_offsets[:count].copy_(destinations)
                self.pool.transfer(_URMA_WRITE)
                self.pool.check()
        if self.shared_layout:
            self.shared_layout.written.add((layer, plane))

    def __call__(
        self, query, membership, prefix, table, key, value, host_key, host_value, ready, page_size, control, cores
    ):
        layer, plane = self.by_pointer[key.data_ptr()]
        if plane != 0:
            raise ValueError("Gather key does not refer to a registered K plane")
        pool = self.pool
        if self.prefetch_pool is not None and torch.npu.current_stream() == self._prefetch_stream:
            pool = self.prefetch_pool
        return pool(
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

    def _agree(self):
        m = self.manager
        self.join_prefetch()
        failed = (self.pool.workspace[7] != 0).to(torch.int32)
        if m.tp_size > 1:
            failed = m.tp_group.all_reduce(failed)
        self.pool.workspace[7].copy_(
            torch.where(self.pool.workspace[7] != 0, self.pool.workspace[7], torch.where(failed != 0, -53, 0))
        )

    def prefill(self, layer_name, slots):
        if self.shared_layout:
            raise RuntimeError("Dense Prefill PUT is unavailable for a shared immutable snapshot")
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
        # Prefill uses dense device caches. Join remote visibility at the
        # sampler boundary, after all MTP and shared-expert work is enqueued.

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
                    remote_table=(
                        self.shared_layout.table(metadata.block_table, metadata.req_ids_tensor)
                        if self.shared_layout
                        else None
                    ),
                    remote_pages=self.remote[layer, plane].pages,
                )
            self.pool.transfer(0x46)

    def writeback(self, metadata, sampled):
        from vllm_ascend.ops.triton.kvio_writeback import commit_writeback, plan_writeback, validate_writeback

        m = self.manager
        # Graph metadata counts padded request rows. The sampler only returns
        # actual request rows, in the same decode-first order.
        num_decodes = min(metadata.num_decodes, sampled.shape[0]) if metadata.num_decodes else 0
        if num_decodes:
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
                    num_decodes,
                )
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
                # Validate all local generations before the single remote writer.
                self._agree()
                if m.tp_rank == 0:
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
                # Collective is ordered after owner CQ completion on its stream.
                self._agree()
                commit_writeback(
                    self.snapshot,
                    m.tail_dirty,
                    self.ws,
                    self.pool.workspace[7],
                    self.counters,
                    record_io=m.tp_rank == 0,
                )
        else:
            with self.pool.transaction():
                self._agree()
        # This runs at the existing sampler/writeback host boundary, outside
        # Graph capture, once per engine step rather than once per model layer.
        self.pool.check()
        m.tail_writeback_done = torch.npu.current_stream().record_event()

    def guard(self, output):
        from vllm_ascend.ops.triton.kvio_graph import guard_attention_output

        return guard_attention_output(output, self.pool.workspace[7])
