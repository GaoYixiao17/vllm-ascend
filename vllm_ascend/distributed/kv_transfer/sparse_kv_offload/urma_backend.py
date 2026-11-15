# SPDX-License-Identifier: Apache-2.0
"""URMA KV backend with UBC and UMC runtime adapters; cache policy and slot allocation stay outside.

Prepare descriptors at request boundaries, then submit the same tensors without
allocating remote slots. Graph is opt-in per runtime, with device constraints
and a controlled lease. Failed submissions never imply that no DMA was posted.
"""

import threading
from dataclasses import dataclass

import torch

from .asu_layout import DenseSlotDirectory, RegionBinding
from .asu_runtime import AsuDescriptors, CompletionState, DescriptorConstraints, UmcRuntimeAdapter
from .storage_submission import gather_async, submit_storage


@dataclass(frozen=True)
class PreparedAsuBatch:
    layer_id: int
    plane: int
    direction: str
    descriptors: AsuDescriptors
    binding: object
    directory: object
    revision: int
    versions: tuple[int | None, ...]
    constraints: DescriptorConstraints


@dataclass(eq=False)
class AsuGraphLease:
    _backend: object
    _graph: object
    batches: tuple[PreparedAsuBatch, ...]
    completions: tuple
    directory: object
    revision: int
    closed: bool = False

    def replay(self):
        return self._backend.replay(self)

    def close(self):
        return self._backend.close_graph(self)


def _vectors(descriptors):
    return (
        descriptors.io_nums,
        descriptors.cache_ids,
        descriptors.storage_ids,
        descriptors.cache_offsets,
        descriptors.storage_offsets,
        descriptors.lengths,
    )


def _versions(descriptors):
    # Inference tensors have no version counter. Their immutability, like writes
    # by external NPU kernels, remains the caller's explicit ownership contract.
    return tuple(None if tensor.is_inference() else tensor._version for tensor in _vectors(descriptors))


_GROUP_ERROR = -55


class UrmaKVBackend:
    """Remote KV operations with a model binding or a standalone descriptor binding.

    ``from_manager`` owns model scheduling independently of a runtime adapter. The
    standalone ``initialize`` path owns a dense snapshot directory and supports
    either runtime adapter. These bindings are exclusive and cannot be mixed.

    Descriptor preparation reads control metadata in Eager mode. Payloads never
    travel through CPU here. Prepared tensors are caller-owned and must remain
    unchanged, including by external kernels, until submission completes.
    Initialization, directory updates and submissions share one NPU stream;
    switching streams is rejected rather than inserting a global device sync.
    """

    def __init__(self, runtime=None, *, stream_getter=None):
        self.runtime = runtime
        self.manager = None
        self.model_storage = None
        self.binding = None
        self.layout = None
        self.directory = None
        self.device_directory = None
        self.last_completion = None
        self._local_regions = ()
        self._layer_indices = {}
        self._num_blocks = 0
        self._closed = False
        self._closing = False
        self._control_error = None
        self._submission_error = None
        self._pending = None
        self._lock = threading.RLock()
        self._stream_getter = stream_getter
        self._stream = None
        self._generation = 0
        self._generation_device = None
        self._graphs = []
        self._pending_completions = []
        self._capture_active = False

    @classmethod
    def from_manager(cls, manager):
        """Bind model scheduling to the same public URMA backend."""
        if manager.native_storage is None:
            raise ValueError("URMA model backend requires storage")
        backend = cls()
        backend.model_storage = manager.native_storage
        backend.manager = manager
        backend._pending_blocks = False
        return backend

    def _require_model(self):
        if self.manager is None:
            raise RuntimeError("Model KV operations require a manager binding")
        if self._closed or self._closing:
            raise RuntimeError("KV storage backend is closing or closed")
        return self.manager

    def submission_stream(self, producer):
        # Demand GET, historical tail reads and PUT share one native queue.
        # Native prefetch is disabled; keep model Graph work on its owner stream.
        return producer

    def gather_async(self, plan, layer_name, membership, ready_plan, *, purpose="demand"):
        return gather_async(self, plan, layer_name, membership, ready_plan, purpose=purpose)

    def put_blocks_async(self, common, sampled):
        return submit_storage(self, lambda: self.put_blocks(common, sampled), (sampled,))

    def gather_plan(self, plan, layer_name, membership, ready_plan, purpose):
        manager = self._require_model()
        layer_index = manager._get_offload_layer_id(layer_name)
        return self.model_storage.gather(
            layer_name,
            plan,
            membership,
            manager.topk_buffers_k[layer_index],
            manager.topk_buffers_v[layer_index],
            manager.block_size,
            consumer_plan=ready_plan,
            purpose=purpose,
        )

    def prepare_tail_pages(self, layer_name, metadata):
        manager = self._require_model()
        self.model_storage.prepare_tail_pages(layer_name, metadata, manager)

    def put_blocks(self, common, sampled):
        manager = self._require_model()
        self._pending_blocks = common.num_decodes > 0
        if not self._pending_blocks:
            return
        arguments = (
            manager.tail_tags,
            manager.tail_valid,
            manager.tail_dirty,
            manager.tail_request_pools,
            manager.tail_host_blocks,
            manager.tail_confirmed,
            sampled,
            common.num_decodes,
            manager.block_size,
        )
        if manager.tp_size == 1:
            self.model_storage.writeback_completed_blocks(*arguments)
        else:
            self.model_storage.submit_writeback(*arguments, write=manager.tp_rank == 0)
            self.model_storage.validate_writeback(
                manager.tail_tags, manager.tail_valid, manager.tail_dirty, manager.tail_host_blocks
            )

    def commit_blocks(self):
        manager = self._require_model()
        if manager.tp_size > 1 and self._pending_blocks:
            self.model_storage.finalize_writeback(manager.tail_dirty, record_io=manager.tp_rank == 0)
            self._pending_blocks = False
            return True
        return False

    def check_step(self, error=None):
        manager = self._require_model()
        if manager.tp_size == 1:
            if error is not None:
                raise error
            self.model_storage.check_step()
            return
        code = 0
        try:
            code = self.model_storage.error_code()
        except Exception as exc:
            error = error or exc
        local = (code or (_GROUP_ERROR if error is not None else 0), str(error) if error is not None else None)
        statuses = [None] * manager.tp_size
        torch.distributed.all_gather_object(statuses, local, group=manager.tp_group.cpu_group)
        failed = next((status for status in statuses if status[0]), None)
        if failed is not None:
            try:
                self.model_storage.publish_group_error(failed[0])
            finally:
                raise RuntimeError(f"KV storage TP{manager.tp_size} failed: {statuses}; rebuild the engine")

    @property
    def graph_supported(self):
        owner = self.model_storage if self.manager is not None else self.runtime
        return bool(getattr(owner, "supports_graph", False))

    def _current_stream(self, device):
        if self._stream_getter is not None:
            return self._stream_getter(device)
        return torch.npu.current_stream(device) if device.type == "npu" else None

    def _require_host_boundary(self):
        if (self.runtime is not None and self.runtime.is_capturing()) or (
            self.manager is not None and torch.npu.is_current_stream_capturing()
        ):
            raise RuntimeError("ASU control operations must run outside Graph capture")

    def _require_idle(self, *, allow_capture=False, allow_pending=False):
        if not allow_capture:
            self._require_host_boundary()
        elif self.runtime is not None and self.runtime.is_capturing() and not self.graph_supported:
            raise RuntimeError("ASU runtime does not support Graph capture")
        if self._closed:
            raise RuntimeError("ASU backend is closed")
        if self.binding is None:
            raise RuntimeError("ASU backend is not initialized")
        if self._stream is not None and self._current_stream(self.binding.device) != self._stream:
            raise RuntimeError("ASU backend requires the initialization NPU stream for all operations")
        if self._control_error is not None:
            raise RuntimeError(
                "ASU directory update failed; its device state cannot be reused"
            ) from self._control_error
        if self._submission_error is not None:
            raise RuntimeError(
                "ASU submission has unknown in-flight ownership; keep all resources alive"
            ) from self._submission_error
        if self.last_completion is not None and self.last_completion.state == CompletionState.FAILED_UNKNOWN_INFLIGHT:
            raise RuntimeError("ASU has unknown in-flight DMA; keep bindings and descriptors alive")
        if self._pending_completions and not allow_pending and not self._capture_active:
            raise RuntimeError("ASU device completion is pending; check completion before updating or replaying")

    def initialize(self, layout, local_regions, runtime_config=None):
        with self._lock:
            self._require_host_boundary()
            if self._closed or self.binding is not None or self.manager is not None:
                raise RuntimeError("ASU backend initialization is immutable")
            config = dict(runtime_config or {})
            num_blocks = config.pop("num_blocks", layout.capacity_slots)
            if type(num_blocks) is not int or num_blocks <= 0:
                raise ValueError("ASU num_blocks must be positive")
            regions = tuple(local_regions)
            layout.validate_regions(
                tuple(RegionBinding(i, tensor.numel() * tensor.element_size()) for i, tensor in enumerate(regions)),
                num_blocks,
            )
            if self.runtime is None:
                if "model_id" not in config:
                    raise ValueError("ASU runtime_config requires an explicit numeric model_id")
                self.runtime = UmcRuntimeAdapter(config.pop("model_id"), config.pop("namespace", 1))
            self._require_host_boundary()
            owner_stream = self._current_stream(regions[0].device)
            layer_indices = {layer: index for index, layer in enumerate(sorted({p.layer_id for p in layout.planes}))}
            # Allocate before native registration; allocation failure cannot strand a registered directory.
            table = torch.full((len(layer_indices), num_blocks, 2), -1, dtype=torch.int64, device=regions[0].device)
            generation = torch.zeros(1, dtype=torch.int64, device=regions[0].device)
            binding = self.runtime.initialize(layout, regions, config)
            self.layout, self.binding = layout, binding
            self._local_regions, self._num_blocks = regions, num_blocks
            self._layer_indices, self.device_directory = layer_indices, table
            self._stream = owner_stream
            self._generation_device = generation
            return binding

    def _advance_generation(self):
        self._generation += 1
        self._generation_device.fill_(self._generation)

    def import_snapshot(self, snapshot, *, namespace, model_id, generation):
        with self._lock:
            self._require_idle()
            if not snapshot.layout.storage_compatible_with(self.layout):
                raise ValueError("ASU snapshot layout differs from the registered layout")
            if namespace != self.binding.namespace or model_id != self.binding.model_id:
                raise ValueError("ASU snapshot identity differs from the runtime registration")
            candidate = DenseSlotDirectory(
                snapshot, namespace=namespace, model_id=model_id, generation=generation, num_blocks=self._num_blocks
            )
            try:
                self._advance_generation()
                self.device_directory.fill_(-1)
            except Exception as error:
                self._control_error = error
                raise
            if self.directory is not None:
                self.directory.invalidate()
            self.directory = candidate
            return candidate

    def bind_blocks(self, layer_id, source_blocks, destination_blocks):
        with self._lock:
            self._require_idle()
            if self.directory is None:
                raise RuntimeError("ASU requires an imported snapshot before binding blocks")
            destinations = tuple(destination_blocks)
            candidate = self.directory.fork()
            rows = candidate.bind_blocks(layer_id, source_blocks, destinations)
            if not destinations:
                return rows
            indices = torch.tensor(destinations, dtype=torch.int64, device=self.binding.device)
            values = torch.tensor(rows, dtype=torch.int64, device=self.binding.device)
            try:
                self._advance_generation()
                self.device_directory[self._layer_indices[layer_id]].index_copy_(0, indices, values)
            except Exception as error:
                self._control_error = error
                raise
            self.directory = candidate
            return rows

    def release(self, destination_blocks):
        with self._lock:
            self._require_idle()
            if self.directory is None:
                raise RuntimeError("ASU has no imported snapshot")
            destinations = tuple(destination_blocks)
            candidate = self.directory.fork()
            candidate.release(destinations)
            if not destinations:
                return
            indices = torch.tensor(destinations, dtype=torch.int64, device=self.binding.device)
            try:
                self._advance_generation()
                self.device_directory.index_fill_(1, indices, -1)
            except Exception as error:
                self._control_error = error
                raise
            self.directory = candidate

    def prepare_batch(self, layer_id, plane, destination_blocks, descriptors, *, direction="get"):
        """Validate an existing descriptor buffer against an explicit layer/plane lease.

        PUT accepts preallocated, complete plane blocks only. GET supports token
        runs within one remote block. This is request-boundary preparation, with
        metadata readback, and must never be placed inside Graph or a hot loop.
        """
        with self._lock:
            self._require_idle()
            if self.directory is None:
                raise RuntimeError("ASU requires an imported snapshot")
            if direction not in ("get", "put") or not isinstance(descriptors, AsuDescriptors):
                raise ValueError("ASU requires get/put and prebuilt AsuDescriptors")
            if type(layer_id) is not int or type(plane) is not int or plane not in (0, 1):
                raise ValueError("ASU layer and plane must be integer IDs")
            binding = next((p for p in self.binding.planes if (p.layer_id, p.plane) == (layer_id, plane)), None)
            if binding is None:
                raise ValueError("ASU layer/plane is not registered")
            rows = self.directory.rows(layer_id, destination_blocks)
            allowed = {row[plane] for row in rows if row[plane] >= 0}
            tensors = _vectors(descriptors)
            if any(
                not isinstance(t, torch.Tensor)
                or t.ndim != 1
                or t.dtype != torch.int64
                or t.device != self.binding.device
                or not t.is_contiguous()
                for t in tensors
            ):
                raise ValueError("ASU descriptors must be contiguous int64 on the registered device")
            capacity = descriptors.cache_ids.numel()
            if (
                capacity > self.binding.max_io
                or descriptors.io_nums.numel() not in (1, 2)
                or any(t.numel() != capacity for t in tensors[1:])
            ):
                raise ValueError("ASU descriptor count geometry is invalid")
            counts = descriptors.io_nums.reshape(-1).tolist()
            count = counts[0]
            if count < 0 or count > min(capacity, self.binding.max_io) or (len(counts) == 2 and counts[1]):
                raise ValueError("ASU descriptor count overflows capacity")
            values = [t.reshape(-1)[:count].tolist() for t in tensors[1:]]
            for mr, slot, offset, remote_offset, length in zip(*values):
                if mr != binding.mr_id or slot not in allowed:
                    raise ValueError("ASU descriptor does not belong to the bound layer/plane slots")
                relative = offset - binding.base_offset
                if (
                    length <= 0
                    or length % binding.token_bytes
                    or relative < 0
                    or relative % binding.token_bytes
                    or relative + length > self._num_blocks * binding.block_bytes
                    or remote_offset < 0
                    or remote_offset % binding.token_bytes
                    or length > self.binding.remote_stride
                    or remote_offset + length > binding.block_bytes
                ):
                    raise ValueError("ASU descriptor exceeds its plane/token/stride bounds")
                if direction == "put" and (
                    remote_offset != 0 or length != binding.block_bytes or relative % binding.block_bytes
                ):
                    raise ValueError("ASU block PUT requires aligned complete blocks and zero storage offsets")
            bitmap = torch.zeros(self.layout.capacity_slots, dtype=torch.bool, device=self.binding.device)
            if allowed:
                bitmap.index_fill_(
                    0, torch.tensor(sorted(allowed), dtype=torch.int64, device=self.binding.device), True
                )
            constraints = DescriptorConstraints(
                binding.mr_id,
                binding.base_offset,
                self._num_blocks * binding.block_bytes,
                binding.token_bytes,
                binding.block_bytes,
                bitmap,
                self._generation_device,
                self._generation,
            )
            return PreparedAsuBatch(
                layer_id,
                plane,
                direction,
                descriptors,
                self.binding,
                self.directory,
                self.directory.revision,
                _versions(descriptors),
                constraints,
            )

    def submit_batch(self, prepared, direction=None):
        with self._lock:
            self._require_idle(allow_capture=True)
            if not isinstance(prepared, PreparedAsuBatch):
                raise ValueError("ASU submission requires a prepared layer/plane batch")
            if (
                prepared.binding is not self.binding
                or prepared.directory is not self.directory
                or prepared.revision != self.directory.revision
            ):
                raise RuntimeError("ASU prepared batch has a stale binding or directory lease")
            if direction is not None and direction != prepared.direction:
                raise ValueError("ASU submission direction differs from preparation")
            if not self.graph_supported and prepared.versions != _versions(prepared.descriptors):
                raise RuntimeError("ASU descriptors changed; prepare them again before submission")
            self._pending = prepared
            try:
                completion = self.runtime.submit_batch(
                    prepared.descriptors, prepared.direction, constraints=prepared.constraints
                )
            except ValueError:
                # Runtime envelope validation is guaranteed to happen before GetPutBatch.
                self._pending = None
                raise
            except Exception as error:
                self._submission_error = error
                raise
            self.last_completion = completion
            if completion.state == CompletionState.PENDING_DEVICE:
                self._pending_completions.append(completion)
            elif completion.state != CompletionState.FAILED_UNKNOWN_INFLIGHT:
                self._pending = None
            return completion

    def capture_graph(self, prepared_batches):
        """Capture stable buffers, retaining per-batch plane/slot/generation constraints.

        Native kernels must be warmed up on the initialization stream first.
        Only the returned lease's controlled replay API is supported. Device
        generation checks additionally reject stale raw replay payloads.
        """
        with self._lock:
            self._require_idle()
            if not self.graph_supported:
                raise RuntimeError("ASU runtime does not support Graph capture")
            batches = tuple(prepared_batches)
            if not batches:
                raise ValueError("ASU graph requires prepared batches")
            graph = torch.npu.NPUGraph()
            previous_completion = self.last_completion
            self._capture_active = True
            try:
                with torch.npu.graph(graph, stream=self._stream):
                    completions = tuple(self.submit_batch(batch) for batch in batches)
            finally:
                self._capture_active = False
            # Capture records work; it does not complete or launch payload DMA.
            self._pending_completions.clear()
            self._pending = None
            self.last_completion = previous_completion
            lease = AsuGraphLease(self, graph, batches, completions, self.directory, self.directory.revision)
            self._graphs.append(lease)
            return lease

    def replay(self, lease):
        with self._lock:
            self._require_idle()
            if not isinstance(lease, AsuGraphLease) or lease._backend is not self or lease.closed:
                raise RuntimeError("ASU graph lease is not owned by this live backend")
            if lease.directory is not self.directory or lease.revision != self.directory.revision:
                raise RuntimeError("ASU graph has a stale directory lease; prepare and capture again")
            try:
                self.runtime.replay(lease._graph, lease.completions)
            except Exception as error:
                self._submission_error = error
                self._pending = lease
                raise
            self._pending = lease
            self._pending_completions = list(lease.completions)
            self.last_completion = lease.completions[-1]
            return lease.completions

    def check_completion(self, completion):
        """Resolve pending device status only at an explicit boundary outside capture."""
        with self._lock:
            self._require_idle(allow_pending=True)
            if not any(item is completion for item in self._pending_completions):
                if completion is self.last_completion and completion.state != CompletionState.PENDING_DEVICE:
                    return completion
                raise ValueError("ASU completion is not pending on this backend")
            resolved = self.runtime.check_completion(completion)
            self.last_completion = resolved
            if resolved.state != CompletionState.FAILED_UNKNOWN_INFLIGHT:
                self._pending_completions = [item for item in self._pending_completions if item is not completion]
                if not self._pending_completions:
                    self._pending = None
            return resolved

    def close_graph(self, lease):
        """Release an idle captured graph without closing its registration context."""
        with self._lock:
            self._require_idle()
            if not isinstance(lease, AsuGraphLease) or lease._backend is not self:
                raise RuntimeError("ASU graph lease is not owned by this backend")
            if lease.closed:
                return
            if not any(item is lease for item in self._graphs):
                raise RuntimeError("ASU graph lease is not registered on this backend")
            lease._graph.reset()
            lease.closed = True
            self._graphs = [item for item in self._graphs if item is not lease]

    def gather_tokens(self, prepared):
        return self.submit_batch(prepared, "get")

    def close(self):
        """Close logical access; UMC registrations remain owned by the runtime.

        There is no verified unregister/drain API for unknown in-flight DMA.
        Such a failure deliberately prevents close and retains all references.
        """
        with self._lock:
            if self._closed:
                return
            if self.manager is not None:
                # Adopted model storage owns queue draining and native MR teardown.
                # Keep ownership on failure so close can be retried.
                self._require_host_boundary()
                self._closing = True
                self.model_storage.close(unlink=False)
                self._closed = True
                return
            self._require_idle()
            for lease in self._graphs:
                lease._graph.reset()
                lease.closed = True
            try:
                self.runtime.close()
            except Exception as error:
                self._submission_error = error
                raise
            if self.directory is not None:
                self.directory.invalidate()
            self._closed = True
