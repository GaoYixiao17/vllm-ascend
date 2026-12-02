# SPDX-License-Identifier: Apache-2.0
"""One model descriptor planner and ordered submission path for UBC and UMC."""

import threading
import warnings
from contextlib import contextmanager
from dataclasses import dataclass

import torch

from .asu_layout import KVLayout, PlaneLayout
from .asu_runtime import AsuDescriptors, StaticPoolConstraints, UmcRuntimeAdapter, build_registration
from .kvio_descriptors import DEFAULT_MAX_IO, GET_OPCODE, PUT_OPCODE, KVIODescriptorPlanner
from .ubc_runtime import UbcRuntimeAdapter


@dataclass(frozen=True)
class ModelPlane:
    layer: int
    plane: int
    region: int
    start: int
    pages: int
    page_size: int
    token_bytes: int

    @property
    def block_bytes(self):
        return self.page_size * self.token_bytes


class ModelTransfer(KVIODescriptorPlanner):
    """Plan logical byte ranges, then use the shared GetPutBatch/SendWait API.

    The logical address space is tightly packed and independent of the provider.
    Conversion into dense slots and backing MR offsets happens on device. UBC
    maps slots back to compact segment addresses; UMC consumes slots directly.
    The same sequence is used eagerly and recorded into an NPU Graph.
    """

    logical_gather_enabled = False

    def __init__(self, regions, planes, remote_bytes, config, *, runtime=None, max_io=DEFAULT_MAX_IO):
        if getattr(config, "kvio_urma_fused_gather", False):
            warnings.warn(
                "kvio_urma_fused_gather applies only to the standalone native primitive; "
                "model execution uses the shared descriptor path for both runtimes.",
                UserWarning,
                stacklevel=2,
            )
        super().__init__(regions, max_io=max_io, direct=True)
        self._lock = threading.RLock()
        self._event = None
        self._stream = None
        self._capturing = False
        self._capture_stream = None
        self._closing = False
        planes = tuple(planes)
        if not planes or any(p.page_size != planes[0].page_size for p in planes):
            raise ValueError("Model storage needs one nonempty, uniform page layout")
        expected, slots, rows = 0, 0, []
        for p in planes:
            if p.start != expected or min(p.pages, p.token_bytes) <= 0:
                raise ValueError("Model planes must cover a contiguous logical address space")
            end = p.start + p.pages * p.block_bytes
            rows.append((p.start, end, slots, p.block_bytes))
            expected, slots = end, slots + p.pages
        if expected != remote_bytes:
            raise ValueError("Model plane capacity differs from the logical pool")
        self.remote_bytes = remote_bytes
        self.layout = KVLayout(
            1,
            planes[0].page_size,
            slots,
            max(p.block_bytes for p in planes),
            tuple(PlaneLayout(p.layer, p.plane, p.token_bytes, p.region) for p in planes),
        )
        provider = getattr(config, "kvio_runtime", "ubc")
        if provider not in ("ubc", "umc"):
            raise ValueError("kvio_runtime must be ubc or umc")
        runtime_config = dict(getattr(config, "kvio_runtime_config", {}))
        # UBC ranks need disjoint byte arenas; UMC uses dense slot addressing.
        if provider == "ubc" and runtime_config.get("remote_base_offset") is None:
            try:
                from vllm.distributed import get_dp_group

                dp_group = get_dp_group()
                dp_rank, dp_size = dp_group.rank_in_group, dp_group.world_size
            except (ImportError, AssertionError):
                dp_rank, dp_size = 0, 1
            if dp_size > 1:
                runtime_config["remote_base_offset"] = dp_rank * remote_bytes
        runtime_config.update(max_io=max_io, model_mode=True)
        if runtime is None:
            model_id = runtime_config.pop("model_id", 0)
            namespace = runtime_config.pop("namespace", 1)
            runtime = (UbcRuntimeAdapter if provider == "ubc" else UmcRuntimeAdapter)(model_id, namespace)
        if provider == "ubc":
            runtime_config.update(native_config=config, compact_planes=tuple(rows))
        self.runtime = runtime
        _, _, _, backing, _ = build_registration(self.layout, self.local_regions, max_regions=16)
        # Logical regions can be separate views of the same packed allocation.
        logical = []
        for region in self.local_regions:
            storage = region.untyped_storage()
            mr = next(r for r in backing if r.address == storage.data_ptr() and r.bytes == storage.nbytes())
            logical.append((mr.mr_id, region.data_ptr() - mr.address, region.numel()))
        self.workspace.translation_errors = torch.empty((max_io + 255) // 256, dtype=torch.int32, device=self.device)
        self._regions = torch.tensor(logical, dtype=torch.int64, device=self.device)
        self._planes = torch.tensor(rows, dtype=torch.int64, device=self.device)
        options = dict(dtype=torch.int64, device=self.device)
        self.descriptors = AsuDescriptors(self.workspace.io_nums, *(torch.empty(max_io, **options) for _ in range(5)))
        self._event = torch.npu.Event() if self.device.type == "npu" else None
        self.supports_graph = runtime.supports_graph
        # Allocate metadata and create the event before publishing any MRs.
        # After registration, only the completion fence needs a device call.
        binding = runtime.initialize(self.layout, self.local_regions, runtime_config)
        self.constraints = StaticPoolConstraints(binding)
        if self._event is not None:
            # Initialization produces device tables too. The first operation
            # may run on another stream before those writes finish.
            self._stream = torch.npu.current_stream(self.device)
            self._event.record(self._stream)

    @contextmanager
    def transaction(self):
        with self._lock:
            self._require_open()
            if self._closing:
                raise RuntimeError("Model transfer is closing")
            if self.device.type != "npu":
                yield
                return
            stream = torch.npu.current_stream(self.device)
            capturing = torch.npu.is_current_stream_capturing()
            if capturing:
                if not self.supports_graph:
                    raise RuntimeError("Selected KV runtime has no verified Graph submission support")
                if self._capturing:
                    if self._capture_stream not in (None, stream.npu_stream):
                        raise RuntimeError("Model KV Graph must use one submission stream")
                    self._capture_stream = stream.npu_stream
                elif self._stream is not None and self._stream != stream:
                    raise RuntimeError("Warm up model KV on the capture stream first")
            elif self._stream is not None and self._stream != stream:
                stream.wait_event(self._event)
            self.runtime.bind_model_stream(stream)
            try:
                yield
            finally:
                if not capturing:
                    self._event.record(stream)
                    self._stream = stream

    @contextmanager
    def capture_scope(self):
        with self._lock:
            self._require_open()
            if not self.supports_graph:
                raise RuntimeError("Selected KV runtime has no verified Graph submission support")
            if self._capturing or self.runtime.is_capturing():
                raise RuntimeError("Model KV capture scope must begin outside capture")
            if self._stream is not None:
                self._event.synchronize()
            self._capturing, self._capture_stream = True, None
            try:
                with self.runtime.device_capture_scope():
                    yield
            finally:
                self._capturing, self._capture_stream = False, None

    def transfer(self, opcode=GET_OPCODE):
        if opcode not in (GET_OPCODE, PUT_OPCODE):
            raise ValueError("KV operation must be GET or PUT")
        with self.transaction():
            from vllm_ascend.ops.triton.kvio_model_descriptors import translate

            translate(
                self.workspace,
                self.descriptors,
                self._planes,
                self._regions,
                self.error_latch,
                put=opcode == PUT_OPCODE,
            )
            status = self.runtime.submit_ordered(
                self.descriptors,
                "put" if opcode == PUT_OPCODE else "get",
                constraints=self.constraints,
                plan_error=self.error_latch,
            )
            self.error_latch.copy_(torch.where(self.error_latch != 0, self.error_latch, status))
            self.workspace.error_code.copy_(self.error_latch)
            self.workspace.wait_out.copy_(torch.where(self.error_latch == 0, self.workspace.io_nums[:1], -1))
            return self.workspace.error_code

    def replay(self, graph):
        with self.transaction():
            graph.replay()

    @property
    def registration_stats(self):
        return self.runtime.registration_stats

    def close(self, *, synchronize=True):
        with self._lock:
            if self.runtime.is_capturing() or self._capturing:
                raise RuntimeError("Model transfer close must run outside Graph capture")
            if self._closed:
                return
            self._closing = True
            if self._stream is not None:
                self._stream.synchronize()
            latch_error = int(self.error_latch.item())
            if latch_error:
                # Error latch is set (e.g. the sticky-error test path). Tearing down the
                # wire is still mandatory: skipping aiv_destroy leaves TP/jetty stale,
                # which makes the next run fail on peer import and eventually exhausts
                # the TP query path. Surface the error only after teardown completes.
                warnings.warn(f"Model transfer closing with error latch {latch_error}; forcing teardown")
            self._closed = True
            try:
                self.runtime.close()
                super().close(synchronize=False)
            finally:
                if latch_error:
                    raise RuntimeError(
                        "Failed model IO has unknown in-flight ownership; retain registered tensors"
                    )
