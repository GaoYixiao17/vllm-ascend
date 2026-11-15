# SPDX-License-Identifier: Apache-2.0
"""Persistent, stream-ordered A5 URMA transport. No CPU WR or mock fallback."""

import ctypes
import threading
from contextlib import contextmanager
from pathlib import Path

import torch

from .kvio_descriptors import DEFAULT_MAX_IO, GET_OPCODE, PUT_OPCODE, KVIODescriptorPlanner


def resolve_urma_device(config, logical_device):
    mapping = getattr(config, "kvio_urma_devices", {})
    if not mapping:
        return config.kvio_urma_device
    runtime = ctypes.CDLL("libascendcl.so")
    physical_id = ctypes.c_int32(-1)
    query = runtime.aclrtGetPhyDevIdByLogicDevId
    query.argtypes = [ctypes.c_int32, ctypes.POINTER(ctypes.c_int32)]
    query.restype = ctypes.c_int32
    if query(logical_device, ctypes.byref(physical_id)) != 0 or physical_id.value < 0:
        raise RuntimeError("Cannot resolve physical NPU for native URMA endpoint selection")
    if physical_id.value not in mapping:
        raise ValueError(f"No native URMA endpoint configured for physical NPU {physical_id.value}")
    return mapping[physical_id.value]


class _Region(ctypes.Structure):
    _fields_ = [("address", ctypes.c_uint64), ("bytes", ctypes.c_uint64)]


class _GatherCall(ctypes.Structure):
    """Scalar launch ABI shared with csrc/kvio_urma/gather.hpp."""

    _fields_ = [
        (name, ctypes.c_uint64)
        for name in (
            "params",
            "slots",
            "sources",
            "logical_io",
            "logical_error",
            "ready_template",
            "ready",
            "physical_table",
            "counters",
            "key_mr",
            "value_mr",
            "key_base",
            "value_base",
            "key_bytes",
            "value_bytes",
            "logical_capacity",
            "ready_words",
            "table_words",
            "control",
        )
    ]


class KVIOPrimitiveURMA(KVIODescriptorPlanner):
    """Own persistent URMA queues and a transport-independent descriptor planner."""

    def __init__(self, local_regions, remote_bytes, config, *, max_io=DEFAULT_MAX_IO):
        device = local_regions[0].device
        if device.type != "npu":
            raise ValueError("Native URMA requires NPU regions")
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError("Native URMA initialization must run outside graph capture")
        self._lock = threading.RLock()
        self._event = None
        self._graph_capture_active = False
        self._graph_capture_stream = None
        self._handle = ctypes.c_void_p()
        self._failure = None
        self._closing = False
        for field in ("kvio_urma_library", "kvio_urma_kernel", "kvio_urma_endpoint"):
            if not Path(getattr(config, field)).is_file():
                raise ValueError(f"Native URMA requires an existing {field}")
        super().__init__(local_regions, max_io=max_io, direct=True)
        self._library = ctypes.CDLL(config.kvio_urma_library)
        lib = self._library
        if not hasattr(lib, "kvio_urma_abi_version"):
            raise RuntimeError("Native URMA library predates ABI v4; rebuild library and kernel together")
        lib.kvio_urma_abi_version.argtypes = []
        lib.kvio_urma_abi_version.restype = ctypes.c_uint
        if lib.kvio_urma_abi_version() != 4:
            raise RuntimeError("Native URMA ABI mismatch; rebuild library and kernel together")
        P, U, S = ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t
        E = ctypes.POINTER(ctypes.c_char)
        lib.kvio_urma_create.argtypes = [
            U,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            U,
            U,
            ctypes.POINTER(_Region),
            U,
            ctypes.POINTER(P),
            E,
            S,
        ]
        lib.kvio_urma_create.restype = ctypes.c_int
        lib.kvio_urma_bind.argtypes = [P, ctypes.POINTER(ctypes.c_uint64), U, E, S]
        lib.kvio_urma_bind.restype = ctypes.c_int
        lib.kvio_urma_submit.argtypes = [P, P, U, E, S]
        lib.kvio_urma_submit.restype = ctypes.c_int
        lib.kvio_urma_close.argtypes = [P, E, S]
        lib.kvio_urma_close.restype = ctypes.c_int
        lib.kvio_urma_remote_bytes.argtypes = [P]
        lib.kvio_urma_remote_bytes.restype = ctypes.c_uint64
        lib.kvio_urma_stats.argtypes = [P, ctypes.POINTER(ctypes.c_uint64), U]
        lib.kvio_urma_stats.restype = ctypes.c_int
        self.logical_gather_enabled = getattr(config, "kvio_urma_fused_gather", False)
        if self.logical_gather_enabled:
            if not all(hasattr(lib, name) for name in ("kvio_urma_enable_gather", "kvio_urma_gather")):
                raise RuntimeError("Fused Gather requires rebuilding the native library and kernel together")
            lib.kvio_urma_enable_gather.argtypes = [P, E, S]
            lib.kvio_urma_enable_gather.restype = ctypes.c_int
            lib.kvio_urma_gather.argtypes = [P, P, ctypes.POINTER(_GatherCall), E, S]
            lib.kvio_urma_gather.restype = ctypes.c_int
        regions = (_Region * len(self.local_regions))(*[_Region(t.data_ptr(), t.numel()) for t in self.local_regions])
        try:
            self._call(
                lib.kvio_urma_create,
                torch.npu.current_device(),
                resolve_urma_device(config, torch.npu.current_device()).encode(),
                config.kvio_urma_endpoint.encode(),
                config.kvio_urma_kernel.encode(),
                config.kvio_urma_aivs,
                getattr(config, "kvio_urma_window", 16),
                regions,
                len(regions),
                ctypes.byref(self._handle),
            )
            self.remote_bytes = int(lib.kvio_urma_remote_bytes(self._handle))
            if remote_bytes > self.remote_bytes:
                raise ValueError(
                    f"Remote URMA segment {self.remote_bytes} bytes is smaller than KV layout {remote_bytes}"
                )
            ws = self.workspace
            tensors = (
                ws.io_nums,
                ws.mr_ids,
                ws.mr_offsets,
                ws.block_lengths,
                ws.remote_offsets,
                ws.error_code,
                ws.wait_out,
                self.error_latch,
            )
            pointers = (ctypes.c_uint64 * len(tensors))(*(t.data_ptr() for t in tensors))
            self._call(lib.kvio_urma_bind, self._handle, pointers, max_io)
            if self.logical_gather_enabled:
                self._call(lib.kvio_urma_enable_gather, self._handle)
            # This fence is recorded outside capture and drained by the host.
            # ExternalEvent is a graph event; host synchronize crashes on CANN 9.1.
            self._event = torch.npu.Event()
            stream = torch.npu.current_stream(self.device)
            self._event.record(stream)
            self._last_stream = stream.npu_stream
        except Exception:
            if self._handle.value:
                self._call(lib.kvio_urma_close, self._handle)
                self._handle = ctypes.c_void_p()
            raise

    def _require_open(self):
        super()._require_open()
        if getattr(self, "_closing", False):
            raise RuntimeError("Native URMA context is closing; only close retry is permitted")

    @property
    def registration_stats(self):
        self._require_open()
        values = (ctypes.c_uint64 * 6)()
        if self._library.kvio_urma_stats(self._handle, values, len(values)):
            raise RuntimeError("Native URMA statistics query failed")
        names = (
            "logical_regions",
            "physical_mrs",
            "registered_bytes",
            "queue_nominal_bytes",
            "explicit_acl_bytes",
            "aivs",
        )
        return dict(zip(names, values))

    @staticmethod
    def _call(function, *args):
        error = ctypes.create_string_buffer(2048)
        rc = function(*args, error, len(error))
        if rc:
            raise RuntimeError(f"Native URMA: {error.value.decode(errors='replace')}")

    @contextmanager
    def capture_scope(self):
        """Drain earlier submissions before recording a single-owner model graph.

        Replay must use ``transaction`` so ingress and tail PUT cannot reuse
        the queue/workspace before the model graph's native work completes.
        """
        with self._lock:
            self._require_open()
            if torch.npu.is_current_stream_capturing() or self._graph_capture_active:
                raise RuntimeError("Native URMA capture scope must begin outside capture")
            if self._event is not None:
                self._event.synchronize()
            self._graph_capture_active = True
            self._graph_capture_stream = None
            try:
                yield
            finally:
                self._graph_capture_active = False
                self._graph_capture_stream = None

    @contextmanager
    def transaction(self):
        """Serialize descriptor producers and native consumers across streams."""
        with self._lock:
            self._require_open()
            if torch.npu.current_device() != self.device.index:
                raise RuntimeError("Native URMA device changed")
            stream = torch.npu.current_stream(self.device)
            stream_id = stream.npu_stream
            capturing = torch.npu.is_current_stream_capturing()
            if capturing:
                if self._graph_capture_active:
                    if self._graph_capture_stream not in (None, stream_id):
                        raise RuntimeError("Native URMA model graph requires one submission stream")
                    self._graph_capture_stream = stream_id
                elif self._last_stream != stream_id:
                    raise RuntimeError("Warm up native URMA on the capture stream before capturing")
            if not capturing and self._event is not None and self._last_stream != stream_id:
                stream.wait_event(self._event)
            try:
                yield
            finally:
                # Includes descriptor planning, all CQ waits and status publication.
                # Capture only stable device work. Replay records completion
                # outside the graph, so a first cross-stream replay cannot wait
                # for an event node in the graph it has not submitted yet.
                if not capturing:
                    self._event.record(stream)
                    self._last_stream = stream_id

    def replay(self, graph):
        """Replay with the same cross-stream queue/workspace ownership as eager."""
        with self.transaction():
            graph.replay()

    def transfer(self, opcode=GET_OPCODE):
        self._require_open()
        if opcode not in (GET_OPCODE, PUT_OPCODE):
            raise ValueError("Native URMA requires GET or PUT semantic operation")
        if self._failure is not None:
            raise RuntimeError("Native URMA context is poisoned") from self._failure
        try:
            stream = torch.npu.current_stream(self.device)
            self._call(self._library.kvio_urma_submit, self._handle, stream.npu_stream, int(opcode == GET_OPCODE))
        except Exception as error:
            self._failure = error
            self.workspace.error_code.fill_(-55)
            raise
        return self.workspace.error_code

    def gather_logical(
        self,
        query,
        membership,
        prefix,
        table,
        key,
        value,
        host_key,
        host_value,
        ready,
        page_size,
        control,
        cores,
        *,
        key_mr_id,
        value_mr_id,
        miss_ranks,
        logical_cache,
        physical_table,
        counters,
    ):
        """Read logical misses and publish completion in two device launches."""
        from .storage_plan import prepare_logical_plan

        self._require_open()
        if not self.logical_gather_enabled:
            raise RuntimeError("Fused logical Gather is disabled")
        if self._failure is not None:
            raise RuntimeError("Native URMA context is poisoned") from self._failure
        host_k, host_v, pages, kb, vb = self._validate_plan(
            query,
            membership,
            prefix,
            table,
            key,
            value,
            host_key,
            host_value,
            ready,
            page_size,
            control,
            cores,
            key_mr_id,
            value_mr_id,
        )
        if (
            physical_table.dtype != torch.int32
            or counters.dtype != torch.int64
            or counters.numel() != 2
            or any(t.device != self.device or not t.is_contiguous() for t in (physical_table, counters))
        ):
            raise ValueError("Fused Gather requires an int32 route table and two int64 counters on its NPU")
        logical = prepare_logical_plan(
            query,
            membership,
            prefix,
            table,
            miss_ranks,
            page_size,
            key.numel() * key.element_size() // kb,
            pages,
            control,
            logical_cache,
        )
        stream = torch.npu.current_stream(self.device)
        tensors = (
            logical.slots,
            logical.sources,
            logical.io_nums,
            logical.error_code,
            logical.ready,
            ready,
            physical_table,
            counters,
        )
        for tensor in tensors:
            tensor.record_stream(stream)
        call = _GatherCall(
            0,
            *(t.data_ptr() for t in tensors),
            key_mr_id,
            value_mr_id,
            host_k,
            host_v,
            kb,
            vb,
            logical.slots.numel(),
            ready.numel(),
            physical_table.numel(),
            control,
        )
        try:
            self._call(self._library.kvio_urma_gather, self._handle, stream.npu_stream, ctypes.byref(call))
        except Exception as error:
            self._failure = error
            self.workspace.error_code.fill_(-55)
            raise

    def close(self, *, synchronize=True):
        if self._closed:
            return
        with self._lock, torch.npu.device(self.device):
            self._closing = True
            if synchronize:
                # Flush PyTorch's host task queue before the raw runtime drain.
                torch.npu.synchronize(self.device)
            # C API stops QPs before releasing registrations, and retains failed
            # cleanup ownership for explicit retry. Never reset/finalize caller ACL.
            self._call(self._library.kvio_urma_close, self._handle)
            self._handle = ctypes.c_void_p()
            super().close(synchronize=False)
