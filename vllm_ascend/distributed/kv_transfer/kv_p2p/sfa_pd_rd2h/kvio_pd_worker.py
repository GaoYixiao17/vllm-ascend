# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Online layer-wise P/D workers using the bounded TCP ingress and native remote KV storage.

P sends live cache bytes synchronously from eager execution. D copies them into
its KVIO segment/indexer caches on a receiver-owned stream, before acknowledging
each frame. No snapshot or MemFabric allocation participates in this path.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import regex as re
import torch
from vllm.distributed import get_tensor_model_parallel_rank, get_tp_group
from vllm.utils.network_utils import get_ip

from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.kvio_pd_protocol import VERSION
from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.kvio_pd_transport import (
    Receiver,
    RetryableTransportError,
    Sender,
    TransportError,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.protocol import (
    get_external_request_id,
    infer_sfa_component_group_ids,
)
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager import (
    get_sparse_kv_offload_manager,
)

_DEFAULT_TIMEOUT_SECONDS = 60.0
_DEFAULT_CHUNK_BYTES = 1 << 20
_MAX_REQUESTS = 1024
_RECEIPT_LIMIT = 64
_OPEN_RETRY_SECONDS = 0.01
_FRAME_RETRY_ATTEMPTS = 3
_FRAME_ATTEMPT_SECONDS = 2.0
_LAYER_PATTERN = re.compile(r"layers\.(\d+)")


def _retain_receipt(receipts: OrderedDict, key: str, receipt: dict[str, Any]) -> None:
    receipts[key] = receipt
    receipts.move_to_end(key)
    while len(receipts) > _RECEIPT_LIMIT:
        receipts.popitem(last=False)


def _layer_number(name: str) -> str:
    match = _LAYER_PATTERN.search(name)
    if match is None:
        raise ValueError(f"KVIO P/D layer has no transformer index: {name!r}")
    return match.group(1)


def _options(config: Any) -> tuple[dict[str, Any], float, int]:
    parallel = config.parallel_config
    if getattr(parallel, "tensor_parallel_size", 1) not in (1, 2, 4, 8):
        raise ValueError("KVIO online P/D supports only symmetric TP1, TP2, TP4 or TP8 with PP/CP1")
    for name in (
        "pipeline_parallel_size",
        "prefill_context_parallel_size",
        "decode_context_parallel_size",
    ):
        if getattr(parallel, name, 1) != 1:
            raise ValueError("KVIO online P/D requires PP=PCP=DCP=1")
    extra = config.kv_transfer_config.kv_connector_extra_config or {}
    timeout = extra.get("pd_read_timeout_s", _DEFAULT_TIMEOUT_SECONDS)
    if isinstance(timeout, bool) or not isinstance(timeout, (float, int)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("pd_read_timeout_s must be a finite positive number")
    chunk_bytes = extra.get("kvio_pd_max_chunk_bytes", _DEFAULT_CHUNK_BYTES)
    if isinstance(chunk_bytes, bool) or not isinstance(chunk_bytes, int) or chunk_bytes <= 0:
        raise ValueError("kvio_pd_max_chunk_bytes must be a positive integer")
    return extra, float(timeout), chunk_bytes


@dataclass(frozen=True)
class _Component:
    tensor: torch.Tensor
    group: int
    block_size: int
    token_bytes: int
    byte_blocks: torch.Tensor

    @classmethod
    def create(cls, tensor: torch.Tensor, group: int, block_size: int, num_blocks: int) -> _Component:
        if tensor.ndim < 2 or not tensor.is_contiguous() or num_blocks <= 0 or block_size <= 0:
            raise ValueError("KVIO P/D requires contiguous paged cache tensors")
        if tensor.shape[0] % num_blocks:
            raise ValueError("KVIO cache kernel blocks must divide into scheduler blocks")
        block_bytes = tensor.numel() * tensor.element_size() // num_blocks
        if not block_bytes or block_bytes % block_size:
            raise ValueError("KVIO cache scheduler block bytes must divide into token rows")
        return cls(
            tensor, group, block_size, block_bytes // block_size, tensor.view(torch.uint8).reshape(num_blocks, -1)
        )


def _components(
    main: dict[str, tuple[torch.Tensor, ...]],
    kv_caches: dict[str, Any],
    cache_config: Any,
    *,
    include_main: bool = True,
    native_remote: bool = False,
) -> dict[tuple[str, str], _Component]:
    main_group, indexer_group = infer_sfa_component_group_ids(cache_config)
    groups = cache_config.kv_cache_groups
    block_sizes = {index: group.kv_cache_spec.block_size for index, group in enumerate(groups)}
    indexers = {_layer_number(name): caches for name, caches in kv_caches.items() if "indexer" in name.lower()}
    result: dict[tuple[str, str], _Component] = {}
    layers = set()
    for name, tensors in main.items():
        layer = _layer_number(name)
        if layer in layers:
            raise ValueError("KVIO P/D main cache layer indices must be unique, including MTP")
        layers.add(layer)
        planes = tuple(tensor for tensor in tensors if tensor.numel())
        if not 1 <= len(planes) <= 2:
            raise ValueError("KVIO P/D main cache must contain packed K or separate K/RoPE")
        entries = (
            [(component, tensor, main_group) for component, tensor in zip(("k", "v"), planes)] if include_main else []
        )
        indexer = indexers.get(layer)
        if indexer is not None:
            planes = indexer if isinstance(indexer, (tuple, list)) else (indexer,)
            if not 1 <= len(planes) <= 2:
                raise ValueError("KVIO P/D indexer must contain keys and optional quantization scales")
            entries.extend(
                (component, tensor, indexer_group) for component, tensor in zip(("indexer", "scale"), planes)
            )
        for component, tensor, group in entries:
            result[layer, component] = _Component.create(tensor, group, block_sizes[group], cache_config.num_blocks)
    if not result:
        raise ValueError("KVIO P/D did not find required cache components")
    devices = {entry.tensor.device for entry in result.values()}
    if (
        any(device.type not in (("cpu", "npu", "meta") if native_remote else ("cpu", "npu")) for device in devices)
        or len({device for device in devices if device.type == "npu"}) > 1
    ):
        raise ValueError("KVIO P/D worker components require CPU and at most one local NPU")
    return result


class _ParallelWorker:
    """Exchange outcomes on engine threads before any rank can leave a phase."""

    def _initialize_parallel(self, config):
        self.tp_size = getattr(config.parallel_config, "tensor_parallel_size", 1)
        self.tp_rank = get_tensor_model_parallel_rank() if self.tp_size > 1 else 0
        self._cpu_group = get_tp_group().cpu_group if self.tp_size > 1 else None

    def _exchange_rank_state(self, phase, error=None, done=()):
        if self.tp_size == 1:
            if error is not None:
                raise error
            return [dict(done=list(done))]
        local = dict(
            phase=phase,
            rank=self.tp_rank,
            error=None if error is None else f"{type(error).__name__}: {error}",
            done=list(done),
        )
        gathered = [None] * self.tp_size
        torch.distributed.all_gather_object(gathered, local, group=self._cpu_group)
        failures = [state for state in gathered if state is None or state.get("phase") != phase or state.get("error")]
        if failures or {state.get("rank") for state in gathered if state is not None} != set(range(self.tp_size)):
            self._failure = RuntimeError(f"KVIO P/D TP group failed during {phase}: {gathered}")
            raise self._failure
        return gathered

    def _run_rank_phase(self, phase, callback, *args, **kwargs):
        if self.tp_size == 1:
            return callback(*args, **kwargs)
        result, error = None, None
        try:
            result = callback(*args, **kwargs)
        except Exception as exc:
            error = exc
        self._exchange_rank_state(phase, error)
        return result

    def _check_peer_route(self, header):
        ranked = self.tp_size > 1 or "tp_rank" in header or "tp_size" in header
        if ranked and (header.get("tp_size") != self.tp_size or header.get("tp_rank") != self.tp_rank):
            raise ValueError("KVIO P/D frame TP rank/size does not match this receiver")


def _fingerprint(components: dict[tuple[str, str], _Component]) -> str:
    layout = [
        (layer, name, str(component.tensor.dtype), component.token_bytes, component.block_size)
        for (layer, name), component in sorted(components.items())
    ]
    return hashlib.sha256(json.dumps(layout, separators=(",", ":")).encode()).hexdigest()


def _frame_digest(header: dict[str, Any], payload: bytes) -> str:
    digest = hashlib.sha256(json.dumps(header, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())
    digest.update(payload)
    return digest.hexdigest()


@dataclass(frozen=True)
class _FrameReceipt:
    digest: str
    reply: dict[str, Any]


@dataclass
class _TerminalRequest:
    status: str
    producer_session: str | None
    recent_frames: dict[tuple[str, str], _FrameReceipt]


class _RequestCancelled(Exception):
    """D acknowledged cancellation of this exact generation and session."""


@dataclass
class _ReceiveRequest:
    internal_id: str
    generation: str
    num_tokens: int
    main_ids: list[int]
    indexer_ids: list[int]
    deadline: float
    producer_session: str | None = None
    sequences: dict[tuple[str, str], int] = field(default_factory=dict)
    covered: dict[tuple[str, str], int] = field(default_factory=dict)
    complete: set[tuple[str, str]] = field(default_factory=set)
    failed: str | None = None
    reported: bool = False
    hashes: dict[tuple[str, str], Any] = field(default_factory=dict)
    allocation_ready: Any | None = None
    recent_frames: dict[tuple[str, str], _FrameReceipt] = field(default_factory=dict)


class KVIOPDConsumerWorker(_ParallelWorker):
    """Receive bounded frames and retain destination leases through device copy."""

    def __init__(self, vllm_config: Any, use_layerwise: bool, kv_cache_config: Any):
        _, self._timeout, self._chunk_bytes = _options(vllm_config)
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config
        self.use_layerwise = use_layerwise
        self._initialize_parallel(vllm_config)
        self._tp_pending_finished: set[tuple[str, str]] = set()
        self.session = uuid.uuid4().hex
        self.side_channel_host = get_ip()
        base = vllm_config.kv_transfer_config.kv_port
        self.side_channel_port = (
            base + getattr(vllm_config.parallel_config, "data_parallel_rank", 0) * self.tp_size + self.tp_rank
            if base
            else 0
        )
        self._lock = threading.RLock()
        self._thread = threading.local()
        self._requests: dict[str, _ReceiveRequest] = {}
        self._owners: dict[tuple[int, int], str] = {}
        self._cancelled_terminal: set[str] = set()
        self._receipts: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._tombstones: OrderedDict[tuple[str, str], _TerminalRequest] = OrderedDict()
        self._components: dict[tuple[str, str], _Component] = {}
        self._receiver: Receiver | None = None
        self._closed = False
        self._backend_closed = False
        self._failure: Exception | None = None
        self._audit = {"prepared": 0, "complete": 0, "cancelled": 0, "failed": 0, "bytes": 0}

    def register_kv_caches(self, kv_caches: dict[str, Any]) -> None:
        return self._run_rank_phase("register", self._register_kv_caches, kv_caches)

    def _register_kv_caches(self, kv_caches: dict[str, Any]) -> None:
        with self._lock:
            if self._receiver is not None:
                raise RuntimeError("KVIO P/D caches are already registered")
            self.offload_manager = get_sparse_kv_offload_manager()
            backend = getattr(self.offload_manager, "native_storage", None)
            if backend is None:
                raise RuntimeError("KVIO P/D consumer requires a registered KVIO backend")
            main = {name: backend.remote_caches(name) for name in self.offload_manager.offload_layer_names}
            self._native_backend = backend if getattr(backend, "native", False) else None
            self._native_layer_names = {_layer_number(name): name for name in main}
            self._components = _components(
                main,
                kv_caches,
                self.kv_cache_config,
                include_main=self.tp_rank == 0,
                native_remote=self._native_backend is not None,
            )
            self.layout_fingerprint = _fingerprint(self._components)
            self._device = next(
                (entry.tensor.device for entry in self._components.values() if entry.tensor.device.type == "npu"),
                backend.device if self._native_backend is not None else torch.device("cpu"),
            )
        self._receiver = Receiver(
            self.side_channel_host,
            self.side_channel_port,
            self._handle,
            timeout_ms=max(1, int(self._timeout * 1000)),
            max_payload_bytes=self._chunk_bytes,
        ).start()
        self.endpoint = self._receiver.endpoint

    def _release(self, external: str, state: _ReceiveRequest) -> None:
        for slot, owner in list(self._owners.items()):
            if owner == external:
                del self._owners[slot]

    def _cancel(self, internal_ids: set[str]) -> None:
        for external, state in list(self._requests.items()):
            if state.internal_id in internal_ids:
                complete = state.reported or len(state.complete) == len(self._components)
                status = "complete" if complete else "cancelled"
                if complete and not state.reported:
                    self._audit["complete"] += 1
                if not complete:
                    self._audit["cancelled"] += 1
                self._remember(external, state, status)
                self._tombstones[external, state.generation] = _TerminalRequest(
                    status, state.producer_session, dict(state.recent_frames)
                )
                while len(self._tombstones) > _RECEIPT_LIMIT:
                    self._tombstones.popitem(last=False)
                self._release(external, state)
                del self._requests[external]
                if not state.reported:
                    # Upstream retains cancelled async-load blocks until a
                    # terminal receive signal. The lock has joined any copy.
                    self._cancelled_terminal.add(state.internal_id)
                    if self.tp_size > 1:
                        self._tp_pending_finished.add((state.internal_id, state.generation))

    def _terminal_reply(self, tombstone: _TerminalRequest, header: dict[str, Any], payload: bytes) -> dict[str, Any]:
        opening = header.get("op") == "open"
        producer_session = header["session"] if opening else header.get("producer_session")
        if (not opening and header["session"] != self.session) or not producer_session:
            raise RuntimeError("KVIO P/D terminal session is stale")
        if tombstone.producer_session is None and opening:
            tombstone.producer_session = producer_session
        if producer_session != tombstone.producer_session:
            raise RuntimeError("KVIO P/D terminal producer session is stale")
        if tombstone.status == "cancelled":
            if opening and payload:
                raise ValueError("KVIO P/D open must not contain payload")
            return {"cancelled": True, "producer_session": producer_session, "receiver_session": self.session}
        key = (header.get("layer"), header.get("component"))
        receipt = tombstone.recent_frames.get(key)
        if receipt is not None and receipt.digest == _frame_digest(header, payload):
            return dict(receipt.reply)
        raise RuntimeError("KVIO P/D completed request received an unknown or modified frame")

    def _fail(self, external: str, state: _ReceiveRequest, message: str) -> None:
        if state.failed is None:
            state.failed = message
            if self._failure is None:
                self._failure = RuntimeError(f"{state.internal_id}: {message}")
            self._release(external, state)
            self._audit["failed"] += 1
            self._remember(external, state, "failed")

    def _remember(self, external: str, state: _ReceiveRequest, status: str) -> None:
        _retain_receipt(
            self._receipts,
            f"{external}/{state.generation}",
            {
                "status": status,
                "internal_id": state.internal_id,
                "failed": state.failed,
                "component_hashes": {
                    f"{external}/{state.generation}/{layer}/{component}": digest.hexdigest()
                    for (layer, component), digest in state.hashes.items()
                },
            },
        )

    def _expire(self) -> None:
        now = time.monotonic()
        for external, state in self._requests.items():
            if not state.failed and len(state.complete) != len(self._components) and now >= state.deadline:
                self._fail(external, state, "KVIO P/D receive timeout")

    def start_load_kv(self, metadata: Any) -> None:
        return self._run_rank_phase("start_load", self._start_load_kv, metadata)

    def _start_load_kv(self, metadata: Any) -> None:
        with self._lock:
            if self._closed or not self._components:
                raise RuntimeError("KVIO P/D receiver is not registered or is closed")
            self._cancel(set(getattr(metadata, "finished_req_ids", set())))
            self._expire()
            self._raise_receive_failure()
            main_group, indexer_group = infer_sfa_component_group_ids(self.kv_cache_config)
            for request in getattr(metadata, "requests", []):
                external = get_external_request_id(request.req_id)
                generation = getattr(request, "kvio_generation", "")
                total = getattr(request, "num_tokens", 0)
                if (
                    not isinstance(generation, str)
                    or not generation
                    or isinstance(total, bool)
                    or not isinstance(total, int)
                    or total <= 0
                ):
                    raise ValueError("KVIO P/D allocation requires generation and positive prompt token count")
                if (external, generation) in self._tombstones:
                    raise RuntimeError("KVIO P/D terminal request generation cannot be reused")
                main_ids, indexer_ids = list(request.main_block_ids), list(request.indexer_block_ids)
                existing = self._requests.get(external)
                if existing is not None:
                    if (
                        existing.internal_id == request.req_id
                        and existing.generation == generation
                        and existing.main_ids == main_ids
                        and existing.indexer_ids == indexer_ids
                        and existing.num_tokens == total
                    ):
                        continue
                    raise RuntimeError("KVIO P/D external request is already active with different allocation")
                if len(self._requests) >= _MAX_REQUESTS:
                    raise RuntimeError("KVIO P/D pending request capacity exceeded")
                for group, ids in ((main_group, main_ids), (indexer_group, indexer_ids)):
                    if len(set(ids)) != len(ids) or any(
                        isinstance(block, bool)
                        or not isinstance(block, int)
                        or not 0 <= block < self.kv_cache_config.num_blocks
                        for block in ids
                    ):
                        raise ValueError("KVIO P/D destination block IDs are invalid")
                    for block in ids:
                        if (group, block) in self._owners:
                            raise RuntimeError("KVIO P/D destination block is owned by another request")
                for component in self._components.values():
                    ids = main_ids if component.group == main_group else indexer_ids
                    if len(ids) * component.block_size < total:
                        raise ValueError("KVIO P/D allocation cannot hold the prompt")
                state = _ReceiveRequest(
                    request.req_id, generation, total, main_ids, indexer_ids, time.monotonic() + self._timeout
                )
                if self._device.type == "npu":
                    # Async block zeroing/allocation is ordered on the engine
                    # stream, not the receiver thread's private copy stream.
                    state.allocation_ready = torch.npu.current_stream().record_event()
                self._requests[external] = state
                for group, ids in ((main_group, main_ids), (indexer_group, indexer_ids)):
                    for block in ids:
                        self._owners[group, block] = external
                self._audit["prepared"] += 1

    def _receiver_stream(self):
        if self._device.type == "cpu":
            return None
        if not hasattr(self._thread, "stream"):
            torch.npu.set_device(self._device)
            self._thread.stream = torch.npu.Stream()
        return self._thread.stream

    @torch.inference_mode()
    def _copy(self, destination: torch.Tensor, payload: bytes, allocation_ready: Any | None = None) -> bytes:
        source = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
        stream = None if destination.device.type == "cpu" else self._receiver_stream()
        if stream is None:
            destination.copy_(source)
            return destination.numpy().tobytes()
        with torch.npu.stream(stream):
            if allocation_ready is not None:
                stream.wait_event(allocation_ready)
            destination.copy_(source.to(destination.device))
            complete = stream.record_event()
        # The request lock stays held through completion, so cancellation
        # cannot release/reassign this block while the device copy is in flight.
        complete.synchronize()
        # Hash destination readback rather than trusting the received payload.
        # Both staging and readback remain bounded by the transport chunk size.
        return destination.cpu().numpy().tobytes()

    def _handle(self, header: dict[str, Any], payload: bytes) -> dict[str, Any]:
        with self._lock:
            self._check_peer_route(header)
            if self._closed:
                raise RuntimeError("KVIO P/D receiver is closed")
            self._expire()
            self._raise_receive_failure()
            external = header["request_id"]
            tombstone = self._tombstones.get((external, header["generation"]))
            if tombstone is not None:
                return self._terminal_reply(tombstone, header, payload)
            state = self._requests.get(external)
            if state is None:
                if header.get("op") == "open" and not payload:
                    return {"pending": True, "receiver_session": self.session}
                raise RuntimeError("KVIO P/D request is not registered yet")
            if state.generation != header["generation"] or state.failed:
                raise RuntimeError("KVIO P/D request generation is stale or failed")
            operation = header.get("op")
            if operation == "open":
                if payload:
                    raise ValueError("KVIO P/D open must not contain payload")
                if header.get("layout_fingerprint") != self.layout_fingerprint:
                    self._fail(external, state, "KVIO P/D component layout fingerprint differs, including MTP/scales")
                    raise ValueError(state.failed)
                if state.producer_session is None:
                    state.producer_session = header["session"]
                elif state.producer_session != header["session"]:
                    raise RuntimeError("KVIO P/D producer session changed")
                return {"receiver_session": self.session}
            if (
                not state.producer_session
                or header["session"] != self.session
                or header.get("producer_session") != state.producer_session
            ):
                raise RuntimeError("KVIO P/D session is stale")
            key = (header["layer"], header["component"])
            try:
                component = self._components[key]
                digest = _frame_digest(header, payload)
                receipt = state.recent_frames.get(key)
                if receipt is not None and receipt.digest == digest:
                    return dict(receipt.reply)
                if state.reported or len(state.complete) == len(self._components):
                    raise ValueError("KVIO P/D completed request received an unknown or modified frame")
                sequence = state.sequences.get(key, 0)
                if header["seq"] != sequence or key in state.complete:
                    raise ValueError("KVIO P/D duplicate or out-of-order component sequence")
                start, end = header.get("start_token"), header.get("end_token")
                if any(isinstance(value, bool) or not isinstance(value, int) for value in (start, end)):
                    raise ValueError("KVIO P/D token range must contain integers")
                if start != state.covered.get(key, 0) or not start <= end <= state.num_tokens:
                    raise ValueError("KVIO P/D component coverage is discontinuous or exceeds prompt")
                final = header.get("final", False)
                if not isinstance(final, bool):
                    raise ValueError("KVIO P/D final must be boolean")
                if final and end != state.num_tokens:
                    raise ValueError("KVIO P/D component completed before the prompt end")
                if operation == "data":
                    if start == end or start // component.block_size != (end - 1) // component.block_size:
                        raise ValueError("KVIO P/D frame must stay inside one scheduler block")
                    if (
                        header.get("dtype") != str(component.tensor.dtype)
                        or header.get("token_bytes") != component.token_bytes
                    ):
                        raise ValueError("KVIO P/D source and destination component layouts differ")
                    if len(payload) != (end - start) * component.token_bytes or len(payload) > self._chunk_bytes:
                        raise ValueError("KVIO P/D payload does not match its bounded token range")
                    main_group, _ = infer_sfa_component_group_ids(self.kv_cache_config)
                    ids = state.main_ids if component.group == main_group else state.indexer_ids
                    physical = ids[start // component.block_size]
                    if self._owners.get((component.group, physical)) != external:
                        raise RuntimeError("KVIO P/D destination lease was revoked")
                    offset = (start % component.block_size) * component.token_bytes
                    if component.tensor.device.type == "meta":
                        stream = self._receiver_stream()
                        with torch.npu.stream(stream):
                            if state.allocation_ready is not None:
                                stream.wait_event(state.allocation_ready)
                            readback = self._native_backend.upload_remote_bytes(
                                self._native_layer_names[key[0]],
                                0 if key[1] == "k" else 1,
                                physical * component.byte_blocks.shape[1] + offset,
                                payload,
                            )
                        state.allocation_ready = None
                    else:
                        target = component.byte_blocks[physical, offset : offset + len(payload)]
                        readback = self._copy(target, payload, state.allocation_ready)
                        if target.device.type != "cpu":
                            state.allocation_ready = None
                    state.hashes.setdefault(key, hashlib.sha256()).update(readback)
                    self._audit["bytes"] += len(payload)
                elif operation != "finish" or payload or start != end or end != state.num_tokens or not final:
                    raise ValueError("KVIO P/D invalid component completion frame")
                if final:
                    state.complete.add(key)
                state.covered[key] = end
                state.sequences[key] = sequence + 1
                state.deadline = time.monotonic() + self._timeout
                reply = {"complete": len(state.complete) == len(self._components)}
                state.recent_frames[key] = _FrameReceipt(digest, reply)
                return dict(reply)
            except Exception as error:
                self._fail(external, state, str(error))
                raise

    def get_finished(self, finished_req_ids: set[str] | None = None) -> tuple[set[str], set[str]]:
        if self.tp_size == 1:
            return self._get_finished(finished_req_ids)
        error = None
        try:
            self._get_finished(finished_req_ids)
        except Exception as exc:
            error = exc
        gathered = self._exchange_rank_state("get_finished", error, sorted(self._tp_pending_finished))
        generations = {}
        for state in gathered:
            for request, generation in state["done"]:
                generations.setdefault(request, set()).add(generation)
        if any(len(values) != 1 for values in generations.values()):
            self._failure = RuntimeError("KVIO P/D TP ranks completed different request generations")
            raise self._failure
        complete = set.intersection(*(set(map(tuple, state["done"])) for state in gathered))
        self._tp_pending_finished.difference_update(complete)
        return set(), {request for request, _ in complete}

    def _get_finished(self, finished_req_ids: set[str] | None = None) -> tuple[set[str], set[str]]:
        with self._lock:
            self._cancel(finished_req_ids or set())
            self._expire()
            self._raise_receive_failure()
            done = self._cancelled_terminal
            self._cancelled_terminal = set()
            for state in self._requests.values():
                if not state.failed and not state.reported and len(state.complete) == len(self._components):
                    state.reported = True
                    self._audit["complete"] += 1
                    self._remember(get_external_request_id(state.internal_id), state, "complete")
                    done.add(state.internal_id)
                    if self.tp_size > 1:
                        self._tp_pending_finished.add((state.internal_id, state.generation))
            return set(), done

    def _raise_receive_failure(self) -> None:
        if self._receiver is not None and self._receiver.error is not None and self._failure is None:
            self._failure = self._receiver.error
        if self._failure is not None:
            # This decode-only backend cannot recompute a failed prompt.
            # Invalid-block reporting without completion leaves upstream
            # WAITING_FOR_REMOTE_KVS blocked; HMA recompute is unsupported too.
            raise RuntimeError(f"KVIO P/D receive failed: {self._failure}; rebuild engine") from self._failure

    def get_block_ids_with_load_errors(self) -> set[int]:
        return self._run_rank_phase("load_errors", self._get_block_ids_with_load_errors)

    def _get_block_ids_with_load_errors(self) -> set[int]:
        with self._lock:
            self._expire()
            self._raise_receive_failure()
            return set()  # Fatal transport failures never enter HMA recompute.

    def get_num_cpu_blocks(self, req_ids: list[str]) -> dict[str, int] | None:
        with self._lock:
            result = {
                state.internal_id: len(state.main_ids)
                for state in self._requests.values()
                if state.internal_id in req_ids
            }
            return result or None

    def save_kv_layer(self, *args, **kwargs) -> None:
        return

    def wait_for_save(self) -> None:
        return

    def audit_state(self) -> dict[str, Any]:
        with self._lock:
            hashes = {
                key: value for receipt in self._receipts.values() for key, value in receipt["component_hashes"].items()
            }
            hashes.update(
                {
                    f"{external}/{state.generation}/{layer}/{component}": digest.hexdigest()
                    for external, state in self._requests.items()
                    for (layer, component), digest in state.hashes.items()
                }
            )
            return {
                **self._audit,
                "tp_rank": self.tp_rank,
                "tp_size": self.tp_size,
                "endpoint": getattr(self, "endpoint", None),
                "component_keys": ["/".join(key) for key in self._components],
                "session": self.session,
                "active_requests": len(self._requests),
                "owned_blocks": len(self._owners),
                "tombstones": len(self._tombstones),
                "component_hashes": hashes,
                "receipts": dict(self._receipts),
                "requests": {
                    key: {
                        "generation": value.generation,
                        "components": len(value.complete),
                        "required": len(self._components),
                        "failed": value.failed,
                    }
                    for key, value in self._requests.items()
                },
            }

    def shutdown(self) -> None:
        with self._lock:
            self._closed = True
            self._cancel({state.internal_id for state in self._requests.values()})
        if self._receiver is not None:
            self._receiver.stop()
        native = getattr(getattr(getattr(self, "offload_manager", None), "native_storage", None), "native", False)
        if self.tp_size > 1 or native:
            with self._lock:
                if not self._backend_closed:
                    # Drop borrowed mmap views only after the receiver has joined.
                    # Shutdown must not wait for another TP rank to exit.
                    self._components.clear()
                    manager = getattr(self, "offload_manager", None)
                    close = getattr(manager, "close_storage_backend", None)
                    if close is not None:
                        close()
                    self._backend_closed = True


class KVIOPDProducerWorker(_ParallelWorker):
    """Synchronously stage and acknowledge live eager P cache components."""

    def __init__(self, vllm_config: Any, kv_cache_config: Any, engine_id: str):
        _, self._timeout, self._chunk_bytes = _options(vllm_config)
        self._initialize_parallel(vllm_config)
        self._destination_endpoint = None
        if not vllm_config.model_config.enforce_eager:
            raise ValueError("KVIO online P/D producer currently requires eager execution")
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config
        self.engine_id = engine_id
        self.session = uuid.uuid4().hex
        self._sender = Sender(timeout_ms=max(1, int(self._timeout * 1000)), max_payload_bytes=self._chunk_bytes)
        self._components: dict[tuple[str, str], _Component] = {}
        self._lock = threading.RLock()
        self._sessions: dict[tuple[str, str, str], str] = {}
        self._progress: dict[tuple[str, str, str, str], tuple[int, int, bool]] = {}
        self._hashes: dict[tuple[str, str, str, str], Any] = {}
        self._completed_requests: set[tuple[str, str]] = set()
        self._cancelled_requests: set[tuple[str, str]] = set()
        self._request_generations: dict[str, str] = {}
        self._receipts: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._saved_layers: set[str] = set()
        self._failure: Exception | None = None
        self._closed = False
        self._audit = {"prepared": 0, "complete": 0, "cancelled": 0, "bytes": 0, "failed": 0, "retries": 0}

    def register_kv_caches(self, kv_caches: dict[str, Any]) -> None:
        return self._run_rank_phase("register", self._register_kv_caches, kv_caches)

    def _register_kv_caches(self, kv_caches: dict[str, Any]) -> None:
        with self._lock:
            main = {
                name: caches if isinstance(caches, (tuple, list)) else (caches,)
                for name, caches in kv_caches.items()
                if "indexer" not in name.lower()
            }
            self._components = _components(main, kv_caches, self.kv_cache_config, include_main=self.tp_rank == 0)
            self.layout_fingerprint = _fingerprint(self._components)
            if any(component.token_bytes > self._chunk_bytes for component in self._components.values()):
                raise ValueError("KVIO P/D chunk budget cannot hold one token row")
            self.stage_layer_names = list(main)

    def _raise_failure(self) -> None:
        if self._closed:
            raise RuntimeError("KVIO P/D producer is closed")
        if self._failure is not None:
            raise RuntimeError("KVIO P/D producer send failed; source cache reuse is unsafe") from self._failure

    def start_load_kv(self, metadata: Any) -> None:
        return self._run_rank_phase("start_load", self._start_load_kv, metadata)

    def _start_load_kv(self, metadata: Any) -> None:
        with self._lock:
            self._raise_failure()
            self._saved_layers.clear()
            for internal_id, request in getattr(metadata, "requests", {}).items():
                if not getattr(request, "kvio_generation", ""):
                    raise ValueError("KVIO P/D producer metadata requires a request generation")
                remote_tp = getattr(request, "remote_tp_size", 1)
                if remote_tp != self.tp_size and not (self.tp_size == 1 and remote_tp is None):
                    raise ValueError("KVIO P/D requires symmetric TP size on both peers")
                for name in ("remote_pcp_size", "remote_dcp_size"):
                    if getattr(request, name, 1) not in (None, 1):
                        raise ValueError("KVIO online P/D requires TP/CP1 on both peers")
                previous = self._request_generations.get(internal_id)
                if previous is not None and previous != request.kvio_generation:
                    raise ValueError("KVIO P/D producer request generation changed before cleanup")
                if previous is None:
                    if len(self._request_generations) >= _MAX_REQUESTS:
                        raise RuntimeError("KVIO P/D producer pending request capacity exceeded")
                    self._request_generations[internal_id] = request.kvio_generation
                    self._audit["prepared"] += 1

    def _header(self, operation, request_id, generation, session, layer="", component="", seq=0):
        header = {
            "version": VERSION,
            "op": operation,
            "session": session,
            "request_id": request_id,
            "generation": generation,
            "layer": layer,
            "component": component,
            "seq": seq,
        }
        if self.tp_size > 1:
            header.update(tp_rank=self.tp_rank, tp_size=self.tp_size)
        return header

    def _open(self, endpoint: str, request_id: str, generation: str) -> str:
        key = (endpoint, request_id, generation)
        if key not in self._sessions:
            deadline = time.monotonic() + self._timeout
            observed_session = None
            while True:
                header = self._header("open", request_id, generation, self.session)
                header["layout_fingerprint"] = self.layout_fingerprint
                response = self._send_frame(endpoint, header, deadline=deadline)
                pending, cancelled = self._reply_flags(response)
                session = response.get("receiver_session")
                if not isinstance(session, str) or not session:
                    raise RuntimeError("KVIO P/D receiver did not provide a session")
                if observed_session is not None and session != observed_session:
                    raise RuntimeError("KVIO P/D receiver session changed while opening request")
                observed_session = session
                if cancelled:
                    self._accept_cancel(response, header, session)
                if not pending:
                    self._sessions[key] = session
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TransportError("KVIO P/D destination registration timed out")
                time.sleep(min(_OPEN_RETRY_SECONDS, remaining))
        return self._sessions[key]

    @staticmethod
    def _reply_flags(response: dict[str, Any]) -> tuple[bool, bool]:
        pending, cancelled = response.get("pending", False), response.get("cancelled", False)
        if type(pending) is not bool or type(cancelled) is not bool or (pending and cancelled):
            raise RuntimeError("KVIO P/D receiver returned invalid lifecycle flags")
        return pending, cancelled

    def _accept_cancel(self, response: dict[str, Any], header: dict[str, Any], receiver_session: str) -> None:
        if (
            response.get("generation") != header["generation"]
            or response.get("request_id") != header["request_id"]
            or response.get("session") != header["session"]
            or response.get("producer_session") != self.session
            or response.get("receiver_session") != receiver_session
        ):
            raise RuntimeError("KVIO P/D cancellation does not match request generation and sessions")
        request = (header["request_id"], header["generation"])
        if request not in self._cancelled_requests:
            # Active cancellations must survive every later layer hook until
            # scheduler cleanup. Admission bounds this set by _MAX_REQUESTS.
            self._cancelled_requests.add(request)
            self._audit["cancelled"] += 1
        self._remember_request(request, "cancelled")
        self._clear_request(request)
        raise _RequestCancelled

    def _send_frame(self, endpoint, header, payload=b"", *, deadline=None):
        deadline = time.monotonic() + self._timeout if deadline is None else deadline
        for attempt in range(_FRAME_RETRY_ATTEMPTS):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RetryableTransportError("KVIO P/D frame acknowledgement timed out")
            timeout_ms = max(1, int(min(remaining, _FRAME_ATTEMPT_SECONDS) * 1000))
            try:
                response = self._sender.send(endpoint, header, payload, timeout_ms=timeout_ms)
                pending, cancelled = self._reply_flags(response)
                if header["op"] != "open":
                    if pending:
                        raise RuntimeError("KVIO P/D pending reply is only valid for OPEN")
                    if cancelled:
                        self._accept_cancel(response, header, header["session"])
                return response
            except RetryableTransportError:
                if attempt + 1 == _FRAME_RETRY_ATTEMPTS or time.monotonic() >= deadline:
                    raise
                self._audit["retries"] += 1

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, connector_metadata, **kwargs) -> None:
        return self._run_rank_phase(
            f"save:{layer_name}", self._save_kv_layer, layer_name, kv_layer, attn_metadata, connector_metadata, **kwargs
        )

    def _save_kv_layer(self, layer_name, kv_layer, attn_metadata, connector_metadata, **kwargs) -> None:
        del kv_layer, kwargs
        with self._lock:
            self._raise_failure()
            if not getattr(connector_metadata, "requests", None) or "indexer" in layer_name.lower():
                return
            layer = _layer_number(layer_name)
            if layer in self._saved_layers:
                return
            selected = [(key, component) for key, component in self._components.items() if key[0] == layer]
            if not selected:
                if self.tp_rank > 0:
                    self._saved_layers.add(layer)
                    return
                raise ValueError("KVIO P/D save refers to an unregistered layer")
            event = getattr(attn_metadata, "reshape_cache_event", None)
            if isinstance(attn_metadata, dict):
                event = getattr(attn_metadata.get(layer_name), "reshape_cache_event", event)
            if event is not None:
                event.synchronize()
            try:
                for internal_id, request in connector_metadata.requests.items():
                    try:
                        self._send_layer(get_external_request_id(internal_id), request, selected)
                    except _RequestCancelled:
                        continue
                self._saved_layers.add(layer)
            except Exception as error:
                self._failure = error
                self._audit["failed"] += 1
                raise

    def _send_layer(self, request_id, request, components):
        generation = request.kvio_generation
        if not generation:
            raise ValueError("KVIO P/D producer metadata requires a request generation")
        if (request_id, generation) in self._cancelled_requests:
            return
        host, port = request.remote_host, request.remote_port
        if (
            not isinstance(host, str)
            or not host
            or isinstance(port, bool)
            or not isinstance(port, int)
            or not 1 <= port <= 65535
        ):
            raise ValueError("KVIO P/D producer requires a valid destination endpoint")
        if port + self.tp_rank > 65535:
            raise ValueError("KVIO P/D per-rank destination port exceeds TCP range")
        endpoint = f"tcp://{host}:{port + self.tp_rank}"
        self._destination_endpoint = endpoint
        session = self._open(endpoint, request_id, generation)
        prompt = int(request.prompt_len)
        end = min(int(request.local_computed_tokens), prompt)
        if prompt <= 0 or end < 0:
            raise ValueError("KVIO P/D producer token bounds are invalid")
        for key, component in components:
            progress_key = (request_id, generation, *key)
            start, sequence, complete = self._progress.get(progress_key, (0, 0, False))
            if complete:
                continue
            if end < start:
                raise ValueError("KVIO P/D producer token range regressed")
            ids = request.local_block_ids[component.group]
            if len(ids) * component.block_size < end or any(
                isinstance(block, bool)
                or not isinstance(block, int)
                or not 0 <= block < self.kv_cache_config.num_blocks
                for block in ids
            ):
                raise ValueError("KVIO P/D producer source block IDs are invalid")
            while start < end:
                count = min(
                    end - start,
                    component.block_size - start % component.block_size,
                    self._chunk_bytes // component.token_bytes,
                )
                offset = start % component.block_size * component.token_bytes
                source = component.byte_blocks[
                    ids[start // component.block_size], offset : offset + count * component.token_bytes
                ]
                payload = source.cpu().numpy().tobytes()
                final = bool(request.chunk_finish) and start + count == prompt
                header = self._header("data", request_id, generation, session, *key, sequence)
                header.update(
                    producer_session=self.session,
                    start_token=start,
                    end_token=start + count,
                    dtype=str(component.tensor.dtype),
                    token_bytes=component.token_bytes,
                    final=final,
                )
                self._send_frame(endpoint, header, payload)
                self._hashes.setdefault(progress_key, hashlib.sha256()).update(payload)
                self._audit["bytes"] += len(payload)
                start += count
                sequence += 1
                complete = final
            if request.chunk_finish and end == prompt and not complete:
                header = self._header("finish", request_id, generation, session, *key, sequence)
                header.update(producer_session=self.session, start_token=end, end_token=end, final=True)
                self._send_frame(endpoint, header)
                sequence += 1
                complete = True
            self._progress[progress_key] = (start, sequence, complete)
        request_key = (request_id, generation)
        if request_key not in self._completed_requests and all(
            self._progress.get((request_id, generation, *key), (0, 0, False))[2] for key in self._components
        ):
            self._completed_requests.add(request_key)
            self._audit["complete"] += 1

    def on_kv_cache_written(self, *args, **kwargs) -> None:
        # Wait for the regular layer-end hook so main and indexer/scale writes
        # are ready together; dispatching both hooks would duplicate frames.
        return

    def wait_for_layer_send(self, layer_idx: int) -> None:
        return self._run_rank_phase(f"wait_layer:{layer_idx}", self._wait_for_layer_send)

    def _wait_for_layer_send(self) -> None:
        with self._lock:
            self._raise_failure()

    def wait_for_layer_reuse(self, layer_idx: int) -> None:
        self.wait_for_layer_send(layer_idx)

    def wait_for_save(self) -> None:
        return self._run_rank_phase("wait_save", self._wait_for_layer_send)

    def _remember_request(self, request: tuple[str, str], status: str) -> None:
        key = "/".join(request)
        hashes = dict(self._receipts.get(key, {}).get("component_hashes", {}))
        hashes.update({"/".join(key): value.hexdigest() for key, value in self._hashes.items() if key[:2] == request})
        _retain_receipt(self._receipts, key, {"status": status, "component_hashes": hashes})

    def _clear_request(self, request: tuple[str, str]) -> None:
        self._progress = {key: value for key, value in self._progress.items() if key[:2] != request}
        self._hashes = {key: value for key, value in self._hashes.items() if key[:2] != request}
        self._sessions = {key: value for key, value in self._sessions.items() if key[1:] != request}
        self._completed_requests.discard(request)

    def get_finished(self, finished_req_ids: set[str] | None = None) -> tuple[set[str], set[str]]:
        return self._run_rank_phase("get_finished", self._get_finished, finished_req_ids)

    def _get_finished(self, finished_req_ids: set[str] | None = None) -> tuple[set[str], set[str]]:
        with self._lock:
            self._raise_failure()
            for internal_id in finished_req_ids or set():
                generation = self._request_generations.pop(internal_id, None)
                if generation is None:
                    continue
                request = (get_external_request_id(internal_id), generation)
                status = "complete" if request in self._completed_requests else "cancelled"
                if status == "cancelled" and request not in self._cancelled_requests:
                    self._audit["cancelled"] += 1
                self._remember_request(request, status)
                self._clear_request(request)
                self._cancelled_requests.discard(request)
            return set(), set()  # Synchronous sends do not retain P blocks.

    def get_block_ids_with_load_errors(self) -> set[int]:
        return set()

    def get_num_cpu_blocks(self, req_ids: list[str]) -> None:
        return None

    def audit_state(self) -> dict[str, Any]:
        with self._lock:
            hashes = {
                key: value for receipt in self._receipts.values() for key, value in receipt["component_hashes"].items()
            }
            hashes.update({"/".join(key): digest.hexdigest() for key, digest in self._hashes.items()})
            return {
                **self._audit,
                "tp_rank": self.tp_rank,
                "tp_size": self.tp_size,
                "destination_endpoint": self._destination_endpoint,
                "component_keys": ["/".join(key) for key in self._components],
                "session": self.session,
                "active_requests": len(self._request_generations),
                "sessions": len(self._sessions),
                "progress_entries": len(self._progress),
                "cancelled_requests": len(self._cancelled_requests),
                "components": len(self._components),
                "sent_components": sum(complete for _, _, complete in self._progress.values()),
                "component_hashes": hashes,
                "receipts": dict(self._receipts),
            }

    def shutdown(self) -> None:
        with self._lock:
            self._closed = True
