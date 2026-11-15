# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Common UBC/UMC submission contract and real UMC tensor ABI adapter.

Derived from the gyx KVIOTransferEngine registration/submission contract. Dense
slot allocation belongs to the storage directory, not this adapter. Initialization
uses the caller's existing UMC configuration; no environment is rewritten here.
"""

import importlib
import threading
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any

import torch

MAX_RUNTIME_MRS = 16
MAX_RUNTIME_IO = 131072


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
    device_task_id: torch.Tensor | None = field(default=None, repr=False, compare=False)
    _owner: Any = field(default=None, repr=False, compare=False)
    _captured: bool = field(default=False, repr=False, compare=False)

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


@dataclass(frozen=True, eq=False)
class AsuSubmission:
    """Single-use ticket retaining a batch between GetPutBatch and SendWait.

    Model/namespace belong to the initialized runtime. The runtime owns task
    IDs; callers cannot accidentally wait on another batch or provider. A
    ticket is not evidence of transfer completion.
    """

    descriptors: AsuDescriptors
    completion: AsuCompletion
    _owner: Any = field(repr=False)
    _capturing: bool = field(repr=False)
    _previous_pending: Any = field(default=None, repr=False)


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


@dataclass(frozen=True)
class StaticPoolConstraints:
    """An immutable whole-model pool; block generations remain cache-owned."""

    binding: AsuBinding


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
        self._pending_constraints = None
        self._stream = None
        self._task_number = 1
        self._closed = False
        self._closing = False
        self._active_submission = None
        self._pending_completions = []
        self._model_mode = False

    def initialize(self, layout, local_regions, config=None):
        """Own registration once; only provider setup differs below this boundary."""
        with self._lock:
            self._require_host_boundary()
            if self._closed or self._closing:
                raise RuntimeError("KV runtime is closed or closing")
            if self._failure is not None:
                raise RuntimeError("KV runtime poisoned; retain registered buffers") from self._failure
            config = dict(config or {})
            self._validate_config(config)
            max_io = self._max_io(config)
            tensors, device, stride, regions, planes = build_registration(
                layout, local_regions, max_regions=MAX_RUNTIME_MRS
            )
            self._bind_device_stream(device)
            fingerprint = (
                self.model_id,
                self.namespace,
                str(device),
                repr(layout),
                regions,
                planes,
                max_io,
                repr(sorted(config.items())),
            )
            if self.binding is not None:
                if fingerprint != self._fingerprint:
                    raise RuntimeError("KV registration layout/configuration mismatch")
                return self.binding
            # Allocation failures here have not entered a provider and can be
            # retried safely. Do not allocate these buffers after publishing MRs.
            indices = torch.arange(max_io, dtype=torch.int64, device=device)
            task = torch.ones(1, dtype=torch.int64, device=device)
            self._indices, self._task = indices, task
            # Initialization may publish MRs before failing. Never release their
            # backing tensors or retry registration after an uncertain failure.
            self._registered = tensors
            self._model_mode = bool(config.get("model_mode", False))
            try:
                status = self._initialize_transport(layout, tensors, regions, device, max_io, config)
                self._capacity_slots = layout.capacity_slots
                self.binding = AsuBinding(
                    self.model_id, self.namespace, stride, device, status, max_io, regions, planes
                )
                self._fingerprint = fingerprint
                return self.binding
            except Exception as error:
                self._failure = error
                raise

    def _validate_config(self, config):
        raise NotImplementedError

    def _initialize_transport(self, layout, tensors, regions, device, max_io, config):
        raise NotImplementedError

    def get_put_batch(self, descriptors, direction="get", *, constraints=None):
        """Enqueue one batch; pair with send_wait before submitting another.

        Both providers consume the same AsuDescriptors. Provider-specific
        opcode tensors, task IDs, MR registration and wire addresses stay
        internal. UBC records the same device operations in Eager and Graph.
        """
        with self._lock:
            if not self.supports_graph:
                self._require_host_boundary()
            if self._failure is not None:
                raise RuntimeError("KV runtime poisoned; unknown in-flight DMA") from self._failure
            if self._closed or self._closing:
                raise RuntimeError("KV runtime is closed or closing")
            if self._active_submission is not None:
                raise RuntimeError("Previous GetPutBatch requires SendWait before another submission")
            if self._pending is not None and not self.is_capturing():
                raise RuntimeError("Previous batch requires check_completion before workspace reuse")
            if self.binding is None:
                raise RuntimeError("KV runtime is not initialized for descriptor submission")
            self._bind_device_stream(self.binding.device)
            previous = self._pending
            capacity, vectors = self._validate_structure(descriptors, direction)
            self._validate_constraints(constraints)
            code = self._device_descriptor_error(descriptors, direction, capacity, vectors, constraints)
            if isinstance(constraints, StaticPoolConstraints):
                code = torch.where(self.binding.error_code != 0, self.binding.error_code, code).to(torch.int32)
            # The same device validation guards both transports. Until the UMC
            # ABI provides verified device-side submission gating, reject bad
            # descriptors at the host boundary before entering its operator.
            self._validate_submission(code, direction)
            self._pending = descriptors
            self._pending_constraints = constraints
            try:
                completion = self._submit_device(descriptors, direction, capacity, vectors, code)
            except Exception as error:
                completion = self._failed_completion(error)
            if completion.state == CompletionState.NO_WORK:
                self._pending = previous
            completion = replace(completion, _owner=self, _captured=self.is_capturing())
            ticket = AsuSubmission(descriptors, completion, self, self.is_capturing(), previous)
            self._active_submission = ticket
            return ticket

    def send_wait(self, submission):
        """Enqueue the matching completion dependency, without claiming success.

        Resolve PENDING_DEVICE outside capture with check_completion. A failed
        submit is returned unchanged: blindly waiting cannot drain an unknown
        partially submitted batch.
        """
        with self._lock:
            if not isinstance(submission, AsuSubmission) or submission._owner is not self:
                raise ValueError("SendWait requires a ticket from this runtime")
            if self._active_submission is not submission:
                raise RuntimeError("SendWait ticket is stale or already consumed")
            if submission._capturing != self.is_capturing():
                raise RuntimeError("GetPutBatch and SendWait must share the same capture scope")
            self._bind_device_stream(self.binding.device)
            completion = submission.completion
            if completion.state == CompletionState.PENDING_DEVICE:
                try:
                    completion = self._wait_device(submission)
                except Exception as error:
                    completion = self._failed_completion(error, completion)
            self._active_submission = None
            if not submission._capturing and completion.state == CompletionState.PENDING_DEVICE:
                self._pending_completions.append(completion)
            if submission._capturing and completion.state != CompletionState.FAILED_UNKNOWN_INFLIGHT:
                self._pending = submission._previous_pending
            return completion

    def submit_batch(self, descriptors, direction="get", *, constraints=None):
        """Compatibility convenience using exactly the same split interface."""
        with self._lock:
            ticket = self.get_put_batch(descriptors, direction, constraints=constraints)
            completion = self.send_wait(ticket)
            return completion if self.is_capturing() else self.check_completion(completion)

    def check_completion(self, completion):
        with self._lock:
            self._require_host_boundary()
            if self._active_submission is not None:
                raise RuntimeError("SendWait must precede check_completion")
            if not isinstance(completion, AsuCompletion) or completion._owner is not self:
                raise ValueError("Completion must belong to this runtime")
            if completion.state != CompletionState.PENDING_DEVICE:
                return completion
            if not any(item is completion for item in self._pending_completions):
                raise ValueError("Completion is stale or not pending on this runtime")
            return self._resolve_completion(completion)

    def bind_model_stream(self, stream):
        """Called by the model's event-ordered queue owner, never standalone IO."""
        with self._lock:
            if self._closed or self._closing or self._failure is not None:
                raise RuntimeError("Model runtime is closed, closing or poisoned")
            if not self._model_mode or self._pending is not None or self._active_submission is not None:
                raise RuntimeError("Model stream handoff requires an idle model runtime")
            self._stream = stream

    def device_capture_scope(self):
        if not self.supports_graph:
            raise RuntimeError("Selected KV runtime has no verified Graph submission support")
        return self._device_capture_scope()

    def _device_capture_scope(self):
        return nullcontext()

    def submit_ordered(self, descriptors, direction, *, constraints, plan_error):
        """Model FIFO chain: publish device status before the next logical batch.

        ModelTransfer owns stream events, registered buffers and descriptor reuse.
        Device SendWait orders payload visibility; sticky status gates subsequent
        IO and ready/dirty publication. Host checks happen at model step boundaries.
        """
        with self._lock:
            if not self._model_mode or not isinstance(constraints, StaticPoolConstraints):
                raise RuntimeError("Ordered submissions require a static model pool")
            if self._pending is not None or self._active_submission is not None or self._pending_completions:
                raise RuntimeError("Ordered model IO cannot adopt an outstanding standalone batch")
            status = self.binding.error_code
            status.copy_(torch.where(status != 0, status, plan_error).to(status.dtype))
            ticket = self.get_put_batch(descriptors, direction, constraints=constraints)
            completion = self.send_wait(ticket)
            if completion.state == CompletionState.FAILED_UNKNOWN_INFLIGHT:
                raise RuntimeError("Model transfer failed; retain all registered buffers") from completion.error
            code = self._device_completion_error(completion)
            status.copy_(torch.where(status != 0, status, code).to(status.dtype))
            self._pending_completions = [item for item in self._pending_completions if item is not completion]
            self._pending = None
            self._pending_constraints = None
            return status.to(torch.int32)

    def _device_completion_error(self, completion):
        raise NotImplementedError

    def _validate_submission(self, code, direction):
        """Device-only providers override this gate inside their submit implementation."""
        if int(code.item()):
            raise ValueError(
                "KV descriptors violate count/region/slot/generation constraints; PUT requires zero storage offsets"
            )

    def _submit_device(self, descriptors, direction, capacity, vectors, code):
        raise NotImplementedError

    def _wait_device(self, submission):
        raise NotImplementedError

    def _failed_completion(self, error, completion=None):
        self._quarantine(error)
        completion = completion or AsuCompletion(
            CompletionState.FAILED_UNKNOWN_INFLIGHT, _capture_checker=self.is_capturing
        )
        return replace(completion, state=CompletionState.FAILED_UNKNOWN_INFLIGHT, error=error)

    def _resolve_completion(self, completion):
        self._bind_device_stream(self.binding.device)
        try:
            resolved = self._read_completion(completion)
            self._pending_completions = [item for item in self._pending_completions if item is not completion]
            if not self._pending_completions:
                self._pending = None
                self._pending_constraints = None
            return resolved
        except Exception as error:
            return self._failed_completion(error, completion)

    def _read_completion(self, completion):
        raise NotImplementedError("Provider must resolve device completion at a step boundary")

    def _device_scope(self):
        return nullcontext()

    def replay(self, graph, completions=()):
        """Use one stream/ownership policy for replay and direct submissions."""
        with self._lock:
            self._require_host_boundary()
            if not self.supports_graph:
                raise RuntimeError("KV runtime does not support Graph replay")
            if self._closed or self._closing or self._failure is not None:
                raise RuntimeError("KV runtime is unavailable for replay")
            if self._active_submission is not None or self._pending is not None:
                raise RuntimeError("Previous batch must complete before Graph replay")
            completions = tuple(completions)
            if (
                not completions
                or any(
                    not isinstance(item, AsuCompletion) or item._owner is not self or not item._captured
                    for item in completions
                )
                or len({id(item) for item in completions}) != len(completions)
            ):
                raise ValueError("Graph replay requires its distinct captured completions from this runtime")
            self._bind_device_stream(self.binding.device)
            self._pending = graph
            self._pending_completions = list(completions)
            try:
                with self._device_scope():
                    graph.replay()
            except Exception as error:
                self._quarantine(error)
                raise

    def close(self):
        """Retain ownership on failures; provider teardown must prove quiescence."""
        with self._lock:
            self._require_host_boundary()
            if self._closed:
                return
            if self._failure is not None or self._pending is not None or self._active_submission is not None:
                raise RuntimeError("KV runtime cannot close unknown in-flight DMA; retain adapter and buffers")
            self._closing = True
            if self._stream is not None:
                try:
                    self._stream.synchronize()
                except Exception as error:
                    self._quarantine(error)
                    raise
            self._close_transport()
            self._closed = True

    def _close_transport(self):
        raise NotImplementedError

    @staticmethod
    def _max_io(config):
        max_io = config.get("max_io", MAX_RUNTIME_IO)
        if type(max_io) is not int or not 0 < max_io <= MAX_RUNTIME_IO:
            raise ValueError(f"KV max_io must be a positive integer <= {MAX_RUNTIME_IO}")
        return max_io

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
        if isinstance(constraints, StaticPoolConstraints):
            if not self._model_mode or constraints.binding is not self.binding:
                raise ValueError("Static model descriptors require their initialized model binding")
            return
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
        if constraints is not None and not isinstance(constraints, StaticPoolConstraints):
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

    def _validate_config(self, config):
        if config.get("remote_base_offset", 0) != 0:
            raise ValueError("UMC addresses dense slots; remote_base_offset is a UBC-only setting")
        runtime_config = dict(config.get("runtime_config", {}))
        for settings in (config, runtime_config):
            if "qp_num" in settings and (type(settings["qp_num"]) is not int or settings["qp_num"] < 8):
                raise ValueError("ASU UMC requires an integer qp_num >= 8")
        if "qp_num" in config and "qp_num" in runtime_config and config["qp_num"] != runtime_config["qp_num"]:
            raise ValueError("ASU runtime qp_num configuration conflicts")

    def _initialize_transport(self, layout, tensors, regions, device, max_io, config):
        stride = layout.remote_block_stride
        runtime_config = dict(config.get("runtime_config", {}))
        if self._ops is None:
            if device.type != "npu":
                raise ValueError("ASU runtime requires NPU regions")
            self._ops = importlib.import_module("ub_kv_ops")
        for name in ("aiv_init", "ub_is_ready", "ub_get_resource_snapshot"):
            if not callable(getattr(self._ops, name, None)):
                raise RuntimeError(f"ASU runtime requires {name} for verified registration")
        # The vendor runtime is a process singleton without a verified destroy
        # contract. Its already imported module is the lifetime owner, not an
        # application adapter that may be garbage collected after close/failure.
        # No second registry is created, and this reference is never removed by
        # logical close or failed initialization: only worker exit releases it.
        module_state = getattr(self._ops, "__dict__", None)
        if not isinstance(module_state, dict):
            raise RuntimeError("UMC registration requires a persistent module ownership dictionary")
        owner_key = "_vllm_ascend_umc_registration_owner"
        owner = module_state.get(owner_key)
        if owner is not None and owner is not self:
            raise RuntimeError("UMC process singleton registration is owned by another adapter")
        if self._ops.ub_is_ready():
            raise RuntimeError("ASU singleton already initialized; its MR layout ownership is unknown")
        if self._tensor_ops is None:
            importlib.import_module("ub_kvio_ext")
            self._tensor_ops = torch.ops._C_ascend
        for name in ("npu_get_put_batch", "npu_send_wait"):
            if not callable(getattr(self._tensor_ops, name, None)):
                raise RuntimeError(f"ASU runtime requires {name}")
        options = dict(dtype=torch.int64, device=device)
        self._model = torch.full((1,), self.model_id, **options)
        self._namespace = torch.full((1,), self.namespace, **options)
        self._opcodes = {"get": torch.full((1,), 0x46, **options), "put": torch.full((1,), 0x45, **options)}
        self._empty_table = torch.empty(0, **options)
        status = torch.zeros(1, **options)
        # setdefault atomically arbitrates concurrent adapter initialization in
        # the shared module dictionary before any call can publish native MRs.
        # self._registered is already retained by the common initializer.
        if module_state.setdefault(owner_key, self) is not self:
            raise RuntimeError("UMC process singleton registration is owned by another adapter")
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
        return status

    def _submit_device(self, descriptors, direction, capacity, vectors, code):
        count = int(descriptors.io_nums[0].item())
        if not count:
            return AsuCompletion(CompletionState.NO_WORK, _capture_checker=self.is_capturing)
        task_id, transfer_error = self._task_number, None
        io_count = descriptors.io_nums.narrow(0, 0, 1)
        try:
            expected = io_count.clone()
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
            return AsuCompletion(
                CompletionState.PENDING_DEVICE,
                transfer_error=transfer_error,
                task_id=task_id,
                _capture_checker=self.is_capturing,
                _expected_io=expected,
                device_task_id=self._task.clone(),
            )
        except Exception as error:
            return self._failed_completion(
                error,
                AsuCompletion(
                    CompletionState.FAILED_UNKNOWN_INFLIGHT,
                    transfer_error=transfer_error,
                    task_id=task_id,
                    error=error,
                    _capture_checker=self.is_capturing,
                ),
            )

    def _wait_device(self, submission):
        completion = submission.completion
        wait_error = None
        try:
            wait_error = self._tensor_ops.npu_send_wait(self._task, completion._expected_io)
            self._check_error(wait_error, "SendWait")
            self._task.add_(1)
            self._task_number += 1
            return replace(completion, wait_error=wait_error)
        except Exception as error:
            return self._failed_completion(error, replace(completion, wait_error=wait_error))

    def _device_completion_error(self, completion):
        if completion.state == CompletionState.NO_WORK:
            return torch.zeros_like(self.binding.error_code)
        transfer, wait = completion.transfer_error[:1], completion.wait_error[:1]
        return torch.where(transfer != 0, transfer, wait).to(torch.int32)

    @property
    def registration_stats(self):
        """Provider diagnostics; callers must not infer completion from them."""
        return self._ops.ub_get_resource_snapshot()

    def _read_completion(self, completion):
        # The vendor ABI currently requires host status inspection before
        # SendWait. Both providers still publish success at this common boundary.
        return replace(completion, state=CompletionState.SUCCESS)

    def _close_transport(self):
        # UMC does not expose a verified unregister/quiesce contract here.
        # Logical close deliberately retains its MRs until worker exit.
        pass
