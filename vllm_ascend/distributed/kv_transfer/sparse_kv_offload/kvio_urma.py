# SPDX-License-Identifier: Apache-2.0
"""Persistent, stream-ordered A5 URMA transport. No CPU WR or mock fallback."""

import sys
import threading
from contextlib import contextmanager
from pathlib import Path

import torch

from .kvio_descriptors import DEFAULT_MAX_IO, GET_OPCODE, PUT_OPCODE, KVIODescriptorPlanner


def resolve_urma_device(config, logical_device):
    mapping = getattr(config, "kvio_urma_devices", {})
    if not mapping:
        return config.kvio_urma_device
    import ubc_kv_ops

    physical_id = ubc_kv_ops.physical_device_id(logical_device)
    if physical_id not in mapping:
        raise ValueError(f"No native URMA endpoint configured for physical NPU {physical_id}")
    return mapping[physical_id]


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
        self._context = None
        self._failure = None
        self._closing = False
        # UB-G wire bootstrap: config.kvio_urma_bootstrap is a callable
        # (local_eid_text) -> DESC answer line. Static facts (server, port)
        # live in the caller; every dynamic fact (jetty, QP key, mem key,
        # remote address, peer TP handle) comes back over the control
        # connection between the two phases, so no endpoint file exists.
        bootstrap = getattr(config, "kvio_urma_bootstrap", None)
        if bootstrap is not None and not callable(bootstrap):
            raise ValueError("kvio_urma_bootstrap must be callable(local_eid) -> DESC line")
        # Engine wire mode: the config names the OOB control server instead of
        # an endpoint file (which goes stale once the exporting session tears
        # down and its TP is unimported). The explicit callable contract used
        # by e2e keeps precedence and never sees this overlay.
        self._wire_connection = None
        wire_server = getattr(config, "kvio_urma_wire_server", "")
        if bootstrap is None and wire_server:
            from .kvio_wire import KVWireControlConnection, WireConfigOverlay

            import ubc_kv_ops

            self._wire_connection = KVWireControlConnection(
                wire_server,
                getattr(config, "kvio_urma_wire_port", 0),
                device_id=ubc_kv_ops.physical_device_id(torch.npu.current_device()),
                local_ip=getattr(config, "kvio_urma_wire_local_ip", "") or None,
            )
            config = WireConfigOverlay(config, self._wire_connection)
            bootstrap = self._wire_connection.bootstrap
        for field in ("kvio_urma_library", "kvio_urma_kernel"):
            if not Path(getattr(config, field)).is_file():
                raise ValueError(f"Native URMA requires an existing {field}")
        if bootstrap is None and not Path(config.kvio_urma_endpoint).is_file():
            raise ValueError("Native URMA requires an existing kvio_urma_endpoint")
        super().__init__(local_regions, max_io=max_io, direct=True)
        # The companion library registers torch.ops.kvio_ubc. No ctypes or
        # silent fallback: kernels enter torch_npu's stream/task-queue ordering.
        import ubc_kv_ops

        self._ops = ubc_kv_ops
        self._context = ubc_kv_ops.create_context(config.kvio_urma_library)
        # Process-exit safety net: the device-side HCCP ctx is burned (until
        # an npu-smi reset) whenever the process exits without RaCtxDeinit.
        # vllm's shutdown path force-kills EngineCore after a short grace
        # window, so a -55 poisoned engine can die before Python teardown
        # reaches close(). Registering at interpreter exit returns the ctx
        # in every non-SIGKILL exit path.
        import atexit

        atexit.register(self._atexit_close)
        self.logical_gather_enabled = getattr(config, "kvio_urma_fused_gather", False)
        ws = self.workspace
        self._workspace_tensors = [
            ws.io_nums,
            ws.mr_ids,
            ws.mr_offsets,
            ws.block_lengths,
            ws.remote_offsets,
            ws.error_code,
            ws.wait_out,
            self.error_latch,
        ]
        try:
            if bootstrap is None:
                ubc_kv_ops.aiv_init(
                    self._context,
                    self.local_regions,
                    self._workspace_tensors,
                    config,
                    max_io=max_io,
                    remote_bytes=remote_bytes,
                    fused_gather=self.logical_gather_enabled,
                    urma_device=resolve_urma_device(config, torch.npu.current_device()),
                )
            else:
                # Phase 1: create the local jetty/QPs first — the kernel TP
                # toward this client materializes here, so the server's TP
                # lookup (inside NDESC) succeeds only after this call.
                ubc_kv_ops.aiv_init_wire(
                    self._context,
                    self.local_regions,
                    self._workspace_tensors,
                    config,
                    max_io=max_io,
                    remote_bytes=remote_bytes,
                    fused_gather=self.logical_gather_enabled,
                    urma_device=resolve_urma_device(config, torch.npu.current_device()),
                )
                # OOB exchange: announce this jetty's EID (read back from the
                # created QpKey — the same EID the server's TP lookup keys
                # on) and collect the live DESC answer.
                desc_line = bootstrap(ubc_kv_ops.local_eid(self._context))
                # Phase 2: import + metadata + kernel from the live answer.
                ubc_kv_ops.aiv_attach(self._context, desc_line, config.kvio_urma_kernel)
                # Phase 2.5 (RTP): the library just published this side's jetty
                # identity and selected TP handle via KVIO_WIRE_INFO_FILE. The
                # server needs them for its reciprocal IMPORT — without it the
                # server half of the transport point is never activated and the
                # data plane stalls with no CQE.
                reciprocal = getattr(config, "kvio_urma_reciprocal", None)
                if reciprocal is not None:
                    import os

                    info_path = os.environ.get("KVIO_WIRE_INFO_FILE", "")
                    if not info_path or not Path(info_path).is_file():
                        raise RuntimeError(
                            "RTP reciprocal import requested but the library published no "
                            "KVIO_WIRE_INFO_FILE (is this an RTP wire bootstrap?)"
                        )
                    reciprocal(Path(info_path).read_text().strip())
            self.remote_bytes = self._context.remote_bytes()
            # This fence is recorded outside capture and drained by the host.
            # ExternalEvent is a graph event; host synchronize crashes on CANN 9.1.
            self._event = torch.npu.Event()
            stream = torch.npu.current_stream(self.device)
            self._event.record(stream)
            self._last_stream = stream.npu_stream
        except Exception:
            # Failed close retains the custom-class context and its registered
            # tensors; the extension never silently frees unknown in-flight MRs.
            ubc_kv_ops.aiv_destroy(self._context)
            if self._wire_connection is not None:
                self._wire_connection.close()
                self._wire_connection = None
            raise

    def _require_open(self):
        super()._require_open()
        if getattr(self, "_closing", False):
            raise RuntimeError("Native URMA context is closing; only close retry is permitted")

    @property
    def registration_stats(self):
        self._require_open()
        return self._ops.ub_get_resource_snapshot(self._context)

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
            torch.ops.kvio_ubc.npu_get_put_batch(
                self._context, list(self.local_regions), self._workspace_tensors, opcode
            )
            torch.ops.kvio_ubc.npu_send_wait(self._context, list(self.local_regions), self._workspace_tensors)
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
        geometry = [key_mr_id, value_mr_id, host_k, host_v, kb, vb, control]
        try:
            torch.ops.kvio_ubc.npu_gather(
                self._context, list(self.local_regions), self._workspace_tensors, list(tensors), geometry
            )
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
            self._ops.aiv_destroy(self._context)
            if self._wire_connection is not None:
                self._wire_connection.close()
                self._wire_connection = None
            super().close(synchronize=False)

    def _atexit_close(self):
        if self._closed or self._context is None:
            return
        print(
            "[kvio_urma] atexit: releasing URMA context (HCCP ctx safety net)",
            file=sys.stderr,
            flush=True,
        )
        try:
            self.close(synchronize=False)
        except Exception as error:  # best effort: never block interpreter exit
            print(f"[kvio_urma] atexit close failed: {error!r}", file=sys.stderr, flush=True)
