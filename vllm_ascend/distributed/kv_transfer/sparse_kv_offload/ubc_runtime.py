# SPDX-License-Identifier: Apache-2.0
"""ASU backend descriptor contract over native UBC access to remote Host DRAM.

This validates the backend on a native segment, not an ASU object service.
Model/namespace identify framework metadata only: UBC does not enforce them.
Use a dedicated segment or explicitly disjoint remote_base_offset arenas. This
adapter cannot prove that different callers' arenas are disjoint.
"""

from dataclasses import replace
from types import SimpleNamespace

import torch

from .asu_runtime import AsuBinding, AsuCompletion, CompletionState, RuntimeAdapter, build_registration


def _native_primitive(local_regions, remote_bytes, native_config, *, max_io):
    # UMC is never imported or impersonated. The default is the actual native
    # UBC implementation; CPU contract tests may inject their own primitive.
    from .kvio_urma import KVIOPrimitiveURMA

    if native_config is None:
        raise ValueError("UBC runtime requires native_config")
    return KVIOPrimitiveURMA(local_regions, remote_bytes, native_config, max_io=max_io)


class StreamDependency:
    """Device FIFO dependency; cross-stream handoff is explicitly unsupported."""

    def __init__(self, device, owner):
        self.device, self.owner = device, owner

    def wait_on(self, stream=None):
        current = stream
        if current is None and self.device.type == "npu":
            current = torch.npu.current_stream(self.device)
        if current != self.owner:
            raise RuntimeError("UBC completion requires its owner stream; explicit cross-stream dependency unavailable")


class UbcRuntimeAdapter(RuntimeAdapter):
    """Reuse pure ASU validation, replacing all UMC initialization and IO."""

    supports_graph = True

    def __init__(self, model_id, namespace=1, *, primitive_factory=None, capture_checker=None):
        super().__init__(model_id, namespace, capture_checker=capture_checker)
        self._primitive_factory = primitive_factory or _native_primitive
        self._primitive = None
        self._backing_views = ()
        self._remote_base_offset = 0
        self._closing = False
        self._model_storage = None

    @classmethod
    def from_model_storage(cls, storage):
        """Adopt existing native model registration without registering it twice."""
        if storage is None:
            raise ValueError("UBC model runtime requires native storage")
        runtime = cls(model_id=0)
        runtime._model_storage = storage
        return runtime

    @property
    def model_storage(self):
        if self._model_storage is None:
            raise RuntimeError("UBC runtime has no model storage binding")
        return self._model_storage

    def initialize(self, layout, local_regions, config=None):
        with self._lock:
            if self._model_storage is not None:
                raise RuntimeError("Model storage and descriptor registration cannot share one runtime")
            self._require_host_boundary()
            if self._closed or self._closing:
                raise RuntimeError("UBC runtime is closing or closed")
            if self._failure is not None:
                raise RuntimeError("UBC runtime poisoned; retain registered buffers") from self._failure
            config = dict(config or {})
            max_io = config.get("max_io", 131072)
            base = config.get("remote_base_offset", 0)
            if type(max_io) is not int or not 0 < max_io <= 131072:
                raise ValueError("UBC max_io must be a positive integer <= 131072")
            native_capacity = 1 << (max_io - 1).bit_length()
            if type(base) is not int or not 0 <= base < 1 << 63:
                raise ValueError("UBC remote_base_offset must be a nonnegative int64")
            tensors, device, stride, regions, planes = build_registration(layout, local_regions, max_regions=4096)
            self._bind_device_stream(device)
            required_bytes = base + layout.capacity_slots * stride
            if required_bytes >= 1 << 63:
                raise ValueError("UBC remote arena exceeds signed addressing")
            fingerprint = (
                self.model_id,
                self.namespace,
                str(device),
                repr(layout),
                regions,
                planes,
                max_io,
                base,
                repr(sorted(config.items())),
            )
            if self.binding is not None:
                if fingerprint != self._fingerprint:
                    raise RuntimeError("UBC registration layout/configuration mismatch")
                return self.binding
            native_config = config.get("native_config")
            if isinstance(native_config, dict):
                native_config = SimpleNamespace(**native_config)
            views, seen = [], set()
            for tensor in tensors:
                storage = tensor.untyped_storage()
                key = (storage.data_ptr(), storage.nbytes())
                if key in seen:
                    continue
                seen.add(key)
                view = torch.empty(0, dtype=torch.uint8, device=device)
                view.set_(storage, 0, (storage.nbytes(),), (1,))
                views.append(view)
            self._registered, self._backing_views = tensors, tuple(views)
            try:
                primitive = self._primitive_factory(
                    self._backing_views, required_bytes, native_config, max_io=native_capacity
                )
                self._primitive = primitive
                if type(primitive.remote_bytes) is not int or primitive.remote_bytes < required_bytes:
                    raise RuntimeError("UBC remote segment is smaller than the configured arena")
                # Ensure the primitive did not change logical MR order or bounds.
                actual = tuple((t.data_ptr(), t.numel() * t.element_size()) for t in primitive.local_regions)
                if actual != tuple((r.address, r.bytes) for r in regions):
                    raise RuntimeError("UBC native logical MR layout differs from binding")
                self._capacity_slots = layout.capacity_slots
                self._indices = torch.arange(max_io, dtype=torch.int64, device=device)
                self._constraints = {}
                self._remote_base_offset = base
                self.binding = AsuBinding(
                    self.model_id,
                    self.namespace,
                    stride,
                    device,
                    primitive.workspace.error_code,
                    max_io,
                    regions,
                    planes,
                )
                self._fingerprint = fingerprint
                return self.binding
            except Exception as error:
                self._failure = error
                raise

    def _stage_device(self, descriptors, direction, capacity, vectors, constraints):
        """Fixed-shape graph nodes; all count/routing decisions stay on device."""
        ws = self._primitive.workspace
        ids, slots, offsets, remote_offsets, lengths = vectors
        count = descriptors.io_nums[:1]
        code = self._device_descriptor_error(descriptors, direction, capacity, vectors, constraints)
        latch = self._primitive.error_latch
        latch.copy_(torch.where(latch != 0, latch, code))
        ws.error_code.copy_(latch)
        ws.io_nums[:1].copy_(count)
        ws.io_nums[1:].zero_()
        ws.mr_ids[:capacity].copy_(ids)
        ws.mr_offsets[:capacity].copy_(offsets)
        ws.block_lengths[:capacity].copy_(lengths)
        ws.remote_offsets[:capacity].copy_(
            slots * self.binding.remote_stride + remote_offsets + self._remote_base_offset
        )

    def submit_batch(self, descriptors, direction="get", *, constraints=None):
        with self._lock:
            if self._closed or self._closing:
                raise RuntimeError("UBC runtime is closing or closed")
            if self._failure is not None:
                raise RuntimeError("UBC runtime poisoned; unknown in-flight DMA") from self._failure
            if self.binding is not None:
                self._bind_device_stream(self.binding.device)
            capacity, vectors = self._validate_structure(descriptors, direction)
            self._validate_constraints(constraints)
            primitive = self._primitive
            capturing = self.is_capturing()
            previous_pending = self._pending
            self._pending = (descriptors, constraints)
            try:
                with primitive.transaction():
                    self._stage_device(descriptors, direction, capacity, vectors, constraints)
                    status = primitive.transfer(0x46 if direction == "get" else 0x45)
                    # These clone nodes refresh per-batch count snapshots on
                    # every replay; a later transfer may reuse the workspace.
                    completion = AsuCompletion(
                        CompletionState.PENDING_DEVICE,
                        transfer_error=status.clone(),
                        wait_error=primitive.workspace.wait_out.clone(),
                        _capture_checker=self.is_capturing,
                        device_status=primitive.error_latch,
                        dependency=StreamDependency(self.binding.device, self._stream),
                        _expected_io=descriptors.io_nums[:1].clone(),
                    )
                if capturing:
                    # The lease owns captured inputs; capture did not execute
                    # DMA and must not strand a logical pending submission.
                    self._pending = previous_pending
                    return completion
                return self.check_completion(completion)
            except Exception as error:
                self._quarantine(error)
                return AsuCompletion(
                    CompletionState.FAILED_UNKNOWN_INFLIGHT,
                    error=error,
                    _capture_checker=self.is_capturing,
                    device_status=primitive.error_latch,
                )

    def replay(self, graph):
        """Replay only under the native queue owner and original stream."""
        with self._lock:
            self._require_host_boundary()
            if self._closed or self._closing or self._failure is not None:
                raise RuntimeError("UBC runtime is unavailable for replay")
            self._bind_device_stream(self.binding.device)
            self._pending = graph
            try:
                with self._primitive.transaction():
                    graph.replay()
            except Exception as error:
                self._quarantine(error)
                raise

    def check_completion(self, completion):
        """Explicit eager step boundary; never called from a captured submit."""
        with self._lock:
            self._require_host_boundary()
            if completion.state != CompletionState.PENDING_DEVICE:
                return completion
            self._bind_device_stream(self.binding.device)
            try:
                self._check_error(completion.device_status, "UBC sticky status")
                self._check_error(completion.transfer_error, "UBC transfer")
                actual, expected = completion.wait_error, completion._expected_io
                if (
                    actual.dtype != torch.int64
                    or actual.numel() != 1
                    or expected.numel() != 1
                    or int(actual.item()) != int(expected.item())
                ):
                    raise RuntimeError("UBC native completion count does not match submitted IO")
                state = CompletionState.NO_WORK if int(expected.item()) == 0 else CompletionState.SUCCESS
                self._pending = None
                return replace(completion, state=state)
            except Exception as error:
                self._quarantine(error)
                return replace(completion, state=CompletionState.FAILED_UNKNOWN_INFLIGHT, error=error)

    def close(self):
        """Close only drained native contexts; unknown DMA remains quarantined.

        Successful close releases native QPs/MRs through the existing primitive
        but retains adapter tensor references. Remote arena data is untouched.
        A failed close retains its primitive for explicit cleanup retry and
        prevents new submissions.
        """
        with self._lock:
            self._require_host_boundary()
            if self._closed:
                return
            if self._model_storage is not None:
                self._closing = True
                self._model_storage.close(unlink=False)
                self._closed = True
                return
            if self._failure is not None or self._pending is not None:
                raise RuntimeError("UBC cannot close unknown in-flight DMA; retain primitive and buffers")
            self._closing = True
            if self._primitive is not None:
                self._primitive.close()
            self._closed = True
