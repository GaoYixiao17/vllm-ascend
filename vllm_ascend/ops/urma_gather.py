# SPDX-License-Identifier: Apache-2.0
"""Explicit persistent URMA pool for the fused dsa_kv_gather operator.

The main vllm_ascend_C extension registers the persistent transport context
and dsa_kv_gather.urma. Queue/MR lifetimes belong to this owner.
Mapped Host memory continues to use torch.ops._C_ascend.dsa_kv_gather.
"""

import threading
from contextlib import contextmanager
from dataclasses import dataclass

import torch

_MAX_INFLIGHT = 4096  # SQ ring depth (kSqDepth in csrc/transport.hpp); inflight must stay within it
_DEFAULT_COMPLETION_INTERVAL = 16
_DEFAULT_MAX_INFLIGHT = 2048


@dataclass(frozen=True)
class RemotePlane:
    offset: int
    pages: int

    def __post_init__(self):
        if type(self.offset) is not int or type(self.pages) is not int or self.offset < 0 or self.pages <= 0:
            raise ValueError("Remote plane requires a nonnegative byte offset and positive page count")


class UrmaGatherPool:
    """One queue set per serialized owner; call replay through this object.

    All region tensors and workspace storage remain alive until successful close.
    Register planes once; no payload registration or descriptor arrays per layer.
    Callers must retire captured graphs before close and retain this owner for
    their complete lifetime. A failed device operation retains the registrations.
    """

    def __init__(
        self,
        regions,
        *,
        library,
        kernel,
        endpoint,
        device_name,
        remote_bytes,
        aivs=8,
        window=16,
        max_io=2,
        completion_interval=None,
        max_inflight=None,
    ):
        if completion_interval is not None and (
            type(completion_interval) is not int
            or completion_interval <= 0
            or completion_interval > window
            or completion_interval & (completion_interval - 1)
        ):
            raise ValueError("completion_interval must be a power of two within the staging window")
        if max_inflight is not None and (
            type(max_inflight) is not int or max_inflight < window or max_inflight > _MAX_INFLIGHT
        ):
            raise ValueError("max_inflight must cover the staging window and be at most 4096")
        if not regions or any(t.device.type != "npu" or not t.is_contiguous() or not t.numel() for t in regions):
            raise ValueError("URMA Gather needs nonempty contiguous NPU regions")
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError("URMA registration must run outside Graph capture")
        import vllm_ascend.vllm_ascend_C  # noqa: F401

        self.regions = [t.reshape(-1).view(torch.uint8) for t in regions]
        self.device = self.regions[0].device
        if any(t.device != self.device for t in self.regions):
            raise ValueError("URMA regions must share one device")
        self._lock = threading.RLock()
        self._closed = False
        self._failed = False
        self._event = torch.npu.Event()
        self._stream = torch.npu.current_stream(self.device)
        if max_io < 2 or max_io > 131072 or max_io & (max_io - 1):
            raise ValueError("URMA workspace capacity must be a power of two in [2, 131072]")
        self.workspace = [torch.zeros(2 if i == 0 else max_io, dtype=torch.int64, device=self.device) for i in range(5)]
        self._graph_capture_active = False
        self._graph_capture_stream = None
        self.workspace += [
            torch.zeros(1, dtype=torch.int32, device=self.device),
            torch.zeros(1, dtype=torch.int64, device=self.device),
            torch.zeros(1, dtype=torch.int32, device=self.device),
        ]
        self.context = torch.classes.kvio_ubc.Context(library)
        self.context.initialize(
            self.regions, self.workspace, device_name, endpoint, kernel, aivs, window, max_io, remote_bytes, True
        )
        if completion_interval is not None or max_inflight is not None:
            interval = _DEFAULT_COMPLETION_INTERVAL
            while interval > window:
                interval //= 2
            self.context.configure_fused(
                interval if completion_interval is None else completion_interval,
                _DEFAULT_MAX_INFLIGHT if max_inflight is None else max_inflight,
            )
        self._event.record(self._stream)

    @contextmanager
    def transaction(self):
        with self._lock:
            if self._closed or self._failed:
                raise RuntimeError("URMA Gather pool is closed or poisoned")
            if torch.npu.current_device() != self.device.index:
                raise RuntimeError("URMA Gather device changed")
            stream = torch.npu.current_stream(self.device)
            capturing = torch.npu.is_current_stream_capturing()
            if capturing:
                if self._graph_capture_active:
                    if self._graph_capture_stream not in (None, stream):
                        raise RuntimeError("URMA model Graph requires one submission stream")
                    self._graph_capture_stream = stream
                elif stream != self._stream:
                    raise RuntimeError("Warm up the URMA pool on its Graph capture stream")
            if not capturing and stream != self._stream:
                stream.wait_event(self._event)
            try:
                yield
            except Exception:
                self._failed = True
                raise
            finally:
                if not capturing:
                    self._event.record(stream)
                    self._stream = stream

    def gather(
        self,
        query,
        membership,
        prefix,
        table,
        ready,
        *,
        key_mr,
        value_mr=0,
        remote_key,
        remote_value=None,
        key_bytes,
        value_bytes=0,
        page_size,
        control=2080,
    ):
        if not isinstance(remote_key, RemotePlane) or (value_bytes and not isinstance(remote_value, RemotePlane)):
            raise ValueError("URMA Gather requires explicit remote plane descriptors")
        if value_bytes and remote_key.pages != remote_value.pages:
            raise ValueError("URMA K/V page counts must agree")
        geometry = [
            remote_key.offset,
            remote_value.offset if value_bytes else 0,
            remote_key.pages,
            page_size,
            key_bytes,
            value_bytes,
            control,
            key_mr,
            value_mr,
        ]
        with self.transaction():
            return torch.ops._C_ascend.dsa_kv_gather.urma(
                self.context, self.regions, self.workspace, [query, prefix, table, membership, ready], geometry
            )

    def __call__(
        self, query, membership, prefix, table, key, value, host_key, host_value, ready, page_size, control, cores
    ):
        """Same Gather tensor interface, with explicit RemotePlane Host arguments.

        Queue count is fixed at initialization; cores cannot resize live queues.
        """

        def region_id(tensor):
            for i, region in enumerate(self.regions):
                if tensor.data_ptr() == region.data_ptr() and tensor.numel() * tensor.element_size() == region.numel():
                    return i
            raise ValueError("Gather plane is not an originally registered region")

        if cores <= 0 or key.ndim < 2 or (value.numel() and value.ndim < 2):
            raise ValueError("Invalid Gather plane geometry or core count")
        return self.gather(
            query,
            membership,
            prefix,
            table,
            ready,
            key_mr=region_id(key),
            value_mr=region_id(value) if value.numel() else 0,
            remote_key=host_key,
            remote_value=host_value,
            key_bytes=key.shape[-1] * key.element_size(),
            value_bytes=value.shape[-1] * value.element_size() if value.numel() else 0,
            page_size=page_size,
            control=control,
        )

    @contextmanager
    def capture_scope(self):
        with self._lock:
            if self._closed or self._failed or torch.npu.is_current_stream_capturing() or self._graph_capture_active:
                raise RuntimeError("URMA capture scope requires an available pool outside capture")
            self._event.synchronize()
            self._graph_capture_active = True
            self._graph_capture_stream = None
            try:
                yield
            finally:
                self._graph_capture_active = False
                self._graph_capture_stream = None

    def transfer(self, opcode):
        with self.transaction():
            return torch.ops.kvio_ubc.npu_get_put_batch(self.context, self.regions, self.workspace, opcode)

    def replay(self, graph):
        with self.transaction():
            graph.replay()

    def check(self):
        """Host boundary only; a timeout is not cancellation of outstanding DMA."""
        with self._lock:
            if torch.npu.is_current_stream_capturing():
                raise RuntimeError("URMA completion check must run outside Graph capture")
            self._event.synchronize()
            error = int(self.workspace[7].item())
            if error:
                self._failed = True
                raise RuntimeError(f"URMA Gather failed ({error}); retain pool and registered buffers")

    def close(self):
        with self._lock:
            if self._closed:
                return
            self.check()
            self.context.close()
            self._closed = True
