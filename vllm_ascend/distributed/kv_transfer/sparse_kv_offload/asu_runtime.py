# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Eager UMC adapter for the real GetPutBatch/SendWait tensor ABI.

Derived from the gyx KVIOTransferEngine registration/submission contract. Dense
slot allocation belongs to the storage directory, not this adapter. Initialization
uses the caller's existing UMC configuration; no environment is rewritten here.
"""

import importlib
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import torch


class CompletionState(str, Enum):
    SUCCESS = "success"
    NO_WORK = "no_work"
    PENDING_DEVICE = "pending_device"
    FAILED_UNKNOWN_INFLIGHT = "failed_unknown_inflight"


@dataclass(frozen=True)
class AsuDescriptors:
    io_nums: torch.Tensor
    cache_ids: torch.Tensor
    storage_ids: torch.Tensor
    cache_offsets: torch.Tensor
    storage_offsets: torch.Tensor
    lengths: torch.Tensor


@dataclass(frozen=True)
class DescriptorConstraints:
    mr_id: int
    base_offset: int
    span_bytes: int
    token_bytes: int
    block_bytes: int
    allowed_slots: torch.Tensor
    generation: torch.Tensor
    expected_generation: int


@dataclass(frozen=True)
class AsuCompletion:
    """State is portable; error tensors retain provider-native diagnostics.

    In particular UMC SendWait returns a status vector, while UBC wait_out is
    the completed IO count. Consumers must use state, not interpret wait_error
    as a provider-independent zero/nonzero success code.
    """

    state: CompletionState
    transfer_error: Any = None
    wait_error: Any = None
    task_id: int | None = None
    error: Exception | None = None
    _capture_checker: Callable = field(default=lambda: False, repr=False, compare=False)
    device_status: torch.Tensor | None = None
    dependency: Any = None
    _expected_io: torch.Tensor | None = field(default=None, repr=False, compare=False)

    def wait_on(self, stream=None):
        if self.state == CompletionState.PENDING_DEVICE:
            if self.dependency is None:
                raise RuntimeError("ASU pending completion has no device dependency")
            self.dependency.wait_on(stream)
            return self
        if self._capture_checker():
            raise RuntimeError("ASU host completion check forbidden during Graph capture")
        if self.state == CompletionState.FAILED_UNKNOWN_INFLIGHT:
            raise RuntimeError("ASU completion failed; outstanding DMA ownership is unknown") from self.error
        # SendWait and eager error .item() checks already completed before return.
        return self


@dataclass(frozen=True)
class MRBinding:
    mr_id: int
    address: int
    bytes: int


@dataclass(frozen=True)
class PlaneBinding:
    layer_id: int
    plane: int
    mr_id: int
    base_offset: int
    token_bytes: int
    block_bytes: int


@dataclass(frozen=True)
class AsuBinding:
    model_id: int
    namespace: int
    remote_stride: int
    device: torch.device
    error_code: torch.Tensor
    max_io: int
    regions: tuple[MRBinding, ...]
    planes: tuple[PlaneBinding, ...]


# Preserve the initial public name for existing callers.
UmcBinding = AsuBinding


def build_registration(layout, local_regions, *, max_regions):
    """Pure layout/MR validation shared by real UMC and UBC adapters."""
    tensors = tuple(local_regions)
    if not tensors or any(not t.is_contiguous() or t.numel() == 0 for t in tensors):
        raise ValueError("ASU needs nonempty contiguous local regions")
    device = tensors[0].device
    if any(t.device != device for t in tensors):
        raise ValueError("ASU regions must share a device")
    stride = layout.remote_block_stride
    if stride <= 0 or layout.block_size <= 0 or layout.capacity_slots <= 0:
        raise ValueError("ASU remote layout dimensions must be positive")
    if stride * layout.capacity_slots >= 1 << 63:
        raise ValueError("ASU remote layout exceeds signed descriptor addressing")
    regions, logical, seen = [], [], {}
    for tensor in tensors:
        storage = tensor.untyped_storage()
        key = (storage.data_ptr(), storage.nbytes())
        if key not in seen:
            seen[key] = len(regions)
            regions.append(MRBinding(len(regions), *key))
        logical.append((seen[key], tensor.data_ptr() - storage.data_ptr()))
    if len(regions) > max_regions:
        raise ValueError(f"ASU supports at most {max_regions} backing MRs")
    planes = []
    if not layout.planes:
        raise ValueError("ASU needs at least one plane binding")
    for plane in layout.planes:
        if not 0 <= plane.region_id < len(tensors):
            raise ValueError("ASU plane references an unknown region")
        block_bytes = plane.token_bytes * layout.block_size
        tensor = tensors[plane.region_id]
        if (
            plane.token_bytes <= 0
            or block_bytes > stride
            or plane.base_offset < 0
            or plane.base_offset + block_bytes > tensor.numel() * tensor.element_size()
        ):
            raise ValueError("ASU plane layout exceeds its region or remote stride")
        mr_id, view_offset = logical[plane.region_id]
        planes.append(
            PlaneBinding(
                plane.layer_id,
                plane.plane,
                mr_id,
                view_offset + plane.base_offset,
                plane.token_bytes,
                block_bytes,
            )
        )
    return tensors, device, stride, tuple(regions), tuple(planes)


class RuntimeAdapter:
    """Provider-neutral ownership, device descriptor validation and completion contract."""

    supports_graph = False

    def __init__(self, model_id, namespace=1, *, capture_checker=None):
        if any(type(x) is not int or not 0 <= x < 1 << 63 for x in (model_id, namespace)):
            raise ValueError("ASU model_id and namespace must be nonnegative int64")
        self.model_id, self.namespace = model_id, namespace
        self._capture_checker = capture_checker
        self._lock = threading.RLock()
        self.binding = None
        self._fingerprint = None
        self._failure = None
        self._registered = ()
        self._pending = None
        self._stream = None
        self._task_number = 1
        self._closed = False

    def is_capturing(self):
        if self._capture_checker is not None:
            return bool(self._capture_checker())
        npu = getattr(torch, "npu", None)
        return bool(npu is not None and npu.is_current_stream_capturing())

    def _require_host_boundary(self):
        if self.is_capturing():
            raise RuntimeError("ASU host/control operation forbidden during Graph capture")

    _require_eager = _require_host_boundary

    def _bind_device_stream(self, device):
        if device.type != "npu":
            return
        current = torch.npu.current_stream(device)
        if self._stream is not None and current != self._stream:
            raise RuntimeError("ASU runtime requires its initialization stream for serial submissions")
        self._stream = current

    def _quarantine(self, error):
        self._failure = error
        if self.binding is not None:
            try:
                if self.is_capturing() or int(self.binding.error_code.reshape(-1)[0].item()) == 0:
                    self.binding.error_code.fill_(-1)
            except Exception:
                # Device/runtime failure may prevent even this diagnostic write.
                # Preserve the initiating exception and Python-side quarantine.
                pass

    def _validate_constraints(self, constraints):
        if constraints is None:
            if self.is_capturing():
                raise ValueError("ASU Graph submission requires fixed layer/plane/slot constraints")
            return
        b = self.binding
        scalars = (
            constraints.mr_id,
            constraints.base_offset,
            constraints.span_bytes,
            constraints.token_bytes,
            constraints.block_bytes,
            constraints.expected_generation,
        )
        if any(type(v) is not int or v < 0 for v in scalars) or min(scalars[2:5]) <= 0:
            raise ValueError("ASU descriptor constraint geometry is invalid")
        if not any(
            (p.mr_id, p.base_offset, p.token_bytes, p.block_bytes)
            == (constraints.mr_id, constraints.base_offset, constraints.token_bytes, constraints.block_bytes)
            for p in b.planes
        ):
            raise ValueError("ASU constraints do not describe a registered plane")
        allowed, generation = constraints.allowed_slots, constraints.generation
        if (
            allowed.dtype != torch.bool
            or allowed.ndim != 1
            or allowed.numel() != self._capacity_slots
            or allowed.device != b.device
            or not allowed.is_contiguous()
            or generation.dtype != torch.int64
            or generation.shape != (1,)
            or generation.device != b.device
            or not generation.is_contiguous()
        ):
            raise ValueError("ASU slot/generation constraints need stable device buffers")

    def _device_descriptor_error(self, descriptors, direction, capacity, vectors, constraints):
        ids, slots, offsets, remote_offsets, lengths = vectors
        count = descriptors.io_nums[:1]
        indices = getattr(self, "_indices", None)
        if indices is None:
            indices = torch.arange(capacity, dtype=torch.int64, device=self.binding.device)
        active = indices[:capacity] < count
        invalid_count = (count < 0) | (count > capacity)
        if descriptors.io_nums.numel() == 2:
            invalid_count = invalid_count | (descriptors.io_nums[1:2] != 0)
        invalid = (
            (ids < 0)
            | (ids >= len(self.binding.regions))
            | (slots < 0)
            | (slots >= self._capacity_slots)
            | (offsets < 0)
            | (remote_offsets < 0)
            | (lengths <= 0)
            | (lengths > self.binding.remote_stride)
            | (remote_offsets > self.binding.remote_stride - lengths)
        )
        if direction == "put":
            invalid = invalid | (remote_offsets != 0)
        for region in self.binding.regions:
            invalid = invalid | (
                (ids == region.mr_id) & ((lengths > region.bytes) | (offsets > region.bytes - lengths))
            )
        invalid_generation = torch.zeros_like(invalid_count)
        if constraints is not None:
            relative = offsets - constraints.base_offset
            allowed = constraints.allowed_slots.gather(0, slots.clamp(0, self._capacity_slots - 1))
            invalid = (
                invalid
                | (ids != constraints.mr_id)
                | (relative < 0)
                | (lengths > constraints.span_bytes)
                | (relative > constraints.span_bytes - lengths)
                | (relative % constraints.token_bytes != 0)
                | (lengths % constraints.token_bytes != 0)
                | (remote_offsets % constraints.token_bytes != 0)
                | (lengths > constraints.block_bytes)
                | (remote_offsets > constraints.block_bytes - lengths)
                | ~allowed
            )
            if direction == "put":
                invalid = invalid | (lengths != constraints.block_bytes) | (relative % constraints.block_bytes != 0)
            invalid_generation = constraints.generation != constraints.expected_generation
        invalid_routes = (invalid & active).any().reshape(1) | invalid_generation
        code = torch.where(invalid_count, -54, torch.where(invalid_routes, -53, 0)).to(torch.int32)
        return code

    def _validate_structure(self, descriptors, direction):
        if self.binding is None:
            raise RuntimeError("ASU runtime is not initialized")
        if direction not in ("get", "put"):
            raise ValueError("ASU direction must be get or put")
        vectors = (
            descriptors.cache_ids,
            descriptors.storage_ids,
            descriptors.cache_offsets,
            descriptors.storage_offsets,
            descriptors.lengths,
        )
        for tensor in (descriptors.io_nums, *vectors):
            if (
                tensor.ndim != 1
                or tensor.dtype != torch.int64
                or tensor.device != self.binding.device
                or not tensor.is_contiguous()
            ):
                raise ValueError("ASU descriptors must be 1D contiguous int64 on the registered device")
        capacity = vectors[0].numel()
        if (
            capacity > self.binding.max_io
            or any(t.numel() != capacity for t in vectors)
            or descriptors.io_nums.numel() not in (1, 2)
        ):
            raise ValueError("ASU descriptor capacity/count geometry is invalid")
        return capacity, vectors

    def _validate(self, descriptors, direction):
        capacity, vectors = self._validate_structure(descriptors, direction)
        count = int(descriptors.io_nums.reshape(-1)[0].item())
        if (
            count < 0
            or count > capacity
            or (descriptors.io_nums.numel() == 2 and descriptors.io_nums.reshape(-1)[1].item())
        ):
            raise ValueError("ASU descriptor count overflows its capacity")
        ids, slots, offsets, remote_offsets, lengths = (t.reshape(-1)[:count] for t in vectors)
        invalid = (
            (ids < 0)
            | (ids >= len(self.binding.regions))
            | (slots < 0)
            | (slots >= self._capacity_slots)
            | (offsets < 0)
            | (remote_offsets < 0)
            | (lengths <= 0)
            | (lengths > self.binding.remote_stride)
            | (remote_offsets > self.binding.remote_stride - lengths)
        )
        if invalid.any().item() or (direction == "put" and (remote_offsets != 0).any().item()):
            raise ValueError("ASU descriptor addresses are invalid; PUT requires zero storage offsets")
        for region in self.binding.regions:
            if ((ids == region.mr_id) & ((lengths > region.bytes) | (offsets > region.bytes - lengths))).any().item():
                raise ValueError("ASU descriptor exceeds its local MR bounds")
        return count, vectors

    @staticmethod
    def _check_error(error, operation):
        if (
            not isinstance(error, torch.Tensor)
            or error.dtype not in (torch.int32, torch.int64)
            or not error.is_contiguous()
            or error.numel() == 0
        ):
            raise RuntimeError(f"ASU {operation} requires a nonempty contiguous int32/int64 completion status")
        code = int(error.reshape(-1)[0].item())
        if code:
            raise RuntimeError(f"ASU {operation} failed: {code}")

    def get(self, descriptors, **kwargs):
        return self.submit_batch(descriptors, "get", **kwargs)

    def put(self, descriptors, **kwargs):
        return self.submit_batch(descriptors, "put", **kwargs)


EagerRuntimeAdapter = RuntimeAdapter


class UmcRuntimeAdapter(RuntimeAdapter):
    """Real UMC GetPutBatch/SendWait over one immutable singleton registration."""

    def __init__(self, model_id, namespace=1, *, ops_module=None, tensor_ops=None, capture_checker=None):
        super().__init__(model_id, namespace, capture_checker=capture_checker)
        self._ops, self._tensor_ops = ops_module, tensor_ops

    def initialize(self, layout, local_regions, config=None):
        with self._lock:
            self._require_host_boundary()
            if self._closed:
                raise RuntimeError("ASU runtime is logically closed")
            if self._failure is not None:
                raise RuntimeError("ASU runtime is poisoned; registrations must remain alive") from self._failure
            config = dict(config or {})
            runtime_config = dict(config.get("runtime_config", {}))
            for settings in (config, runtime_config):
                if "qp_num" in settings and (type(settings["qp_num"]) is not int or settings["qp_num"] < 8):
                    raise ValueError("ASU UMC requires an integer qp_num >= 8")
            if "qp_num" in config and "qp_num" in runtime_config and config["qp_num"] != runtime_config["qp_num"]:
                raise ValueError("ASU runtime qp_num configuration conflicts")
            max_io = config.get("max_io", 131072)
            if type(max_io) is not int or max_io <= 0:
                raise ValueError("ASU max_io must be positive")
            tensors, device, stride, regions, planes = build_registration(layout, local_regions, max_regions=16)
            self._bind_device_stream(device)
            fingerprint = (
                self.model_id,
                self.namespace,
                str(device),
                repr(layout),
                tuple(regions),
                tuple(planes),
                max_io,
                repr(sorted(config.items())),
            )
            if self.binding is not None:
                if fingerprint != self._fingerprint:
                    raise RuntimeError("ASU singleton layout/configuration mismatch")
                return self.binding
            if self._ops is None:
                if device.type != "npu":
                    raise ValueError("ASU runtime requires NPU regions")
                self._ops = importlib.import_module("ub_kv_ops")
            for name in ("aiv_init", "ub_is_ready", "ub_get_resource_snapshot"):
                if not callable(getattr(self._ops, name, None)):
                    raise RuntimeError(f"ASU runtime requires {name} for verified registration")
            if self._ops.ub_is_ready():
                raise RuntimeError("ASU singleton already initialized; its MR layout ownership is unknown")
            if self._tensor_ops is None:
                importlib.import_module("ub_kvio_ext")
                self._tensor_ops = torch.ops._C_ascend
            for name in ("npu_get_put_batch", "npu_send_wait"):
                if not callable(getattr(self._tensor_ops, name, None)):
                    raise RuntimeError(f"ASU runtime requires {name}")
            # Retain these even if initialization partially fails.
            self._registered = tensors
            try:
                rc = self._ops.aiv_init([r.address for r in regions], [r.bytes for r in regions])
                if int(rc):
                    raise RuntimeError(f"ASU aiv_init failed: {rc}")
                snapshot = self._ops.ub_get_resource_snapshot() or {}
                for key in ("qp_num", "qp_count"):
                    if key in snapshot:
                        actual = snapshot[key]
                        if type(actual) is not int or actual < 8:
                            raise RuntimeError("ASU runtime requires at least 8 QPs")
                        expected = config.get("qp_num", runtime_config.get("qp_num"))
                        if expected is not None and actual != expected:
                            raise RuntimeError("ASU runtime QP count mismatches configuration")
                for key in ("rdma_read_block_size", "rdma_write_block_size"):
                    if int(snapshot.get(key, 0)) != stride:
                        raise RuntimeError(f"ASU runtime {key} mismatches remote stride {stride}")
                options = dict(dtype=torch.int64, device=device)
                self._task = torch.ones(1, **options)
                self._model = torch.full((1,), self.model_id, **options)
                self._namespace = torch.full((1,), self.namespace, **options)
                self._opcodes = {"get": torch.full((1,), 0x46, **options), "put": torch.full((1,), 0x45, **options)}
                self._empty_table = torch.empty(0, **options)
                self._capacity_slots = layout.capacity_slots
                self.binding = UmcBinding(
                    self.model_id,
                    self.namespace,
                    stride,
                    device,
                    torch.zeros(1, **options),
                    max_io,
                    tuple(regions),
                    tuple(planes),
                )
                self._fingerprint = fingerprint
                return self.binding
            except Exception as error:
                self._failure = error
                raise

    def submit_batch(self, descriptors, direction="get", *, constraints=None):
        with self._lock:
            self._require_host_boundary()
            if self._closed:
                raise RuntimeError("ASU runtime is logically closed")
            if self._failure is not None:
                raise RuntimeError("ASU runtime poisoned; unknown in-flight DMA") from self._failure
            if self.binding is not None:
                self._bind_device_stream(self.binding.device)
            self._validate_constraints(constraints)
            if constraints is not None:
                capacity, vectors = self._validate_structure(descriptors, direction)
                code = self._device_descriptor_error(descriptors, direction, capacity, vectors, constraints)
                if int(code.item()):
                    raise ValueError("UMC descriptors violate layer/plane/slot/generation constraints")
            count, vectors = self._validate(descriptors, direction)
            if not count:
                return AsuCompletion(CompletionState.NO_WORK, _capture_checker=self.is_capturing)
            task_id, transfer_error, wait_error = self._task_number, None, None
            self._pending = descriptors
            io_count = descriptors.io_nums.narrow(0, 0, 1)
            try:
                transfer_error = self._tensor_ops.npu_get_put_batch(
                    self._task,
                    self._model,
                    self._namespace,
                    io_count,
                    self._opcodes[direction],
                    *vectors,
                    self._empty_table,
                )
                self._check_error(transfer_error, "GetPutBatch")
                wait_error = self._tensor_ops.npu_send_wait(self._task, io_count)
                self._check_error(wait_error, "SendWait")
                self._task.add_(1)
                self._task_number += 1
                self._pending = None
                return AsuCompletion(
                    CompletionState.SUCCESS, transfer_error, wait_error, task_id, _capture_checker=self.is_capturing
                )
            except Exception as error:
                self._quarantine(error)
                return AsuCompletion(
                    CompletionState.FAILED_UNKNOWN_INFLIGHT,
                    transfer_error,
                    wait_error,
                    task_id,
                    error,
                    self.is_capturing,
                )

    def close(self):
        """Logically close, retaining registrations and their tensor references.

        UMC has no verified unregister/destroy quiesce contract here. The owner
        must keep this adapter alive; close is not proof that its MRs are free.
        Unknown in-flight work requires an independently proved drain first.
        """
        with self._lock:
            self._require_host_boundary()
            if self._closed:
                return
            if self._failure is not None or self._pending is not None:
                raise RuntimeError("ASU cannot close unknown in-flight DMA; retain adapter and buffers")
            if self._stream is not None:
                try:
                    self._stream.synchronize()
                except Exception as error:
                    self._failure = error
                    raise
            self._closed = True
