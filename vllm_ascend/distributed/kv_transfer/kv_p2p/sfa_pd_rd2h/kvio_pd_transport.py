# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Request/reply TCP byte transport for KVIO functional tests, not RDMA."""

import errno
import threading
import time
from collections.abc import Callable
from typing import Any

import zmq

from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.kvio_pd_protocol import (
    DEFAULT_MAX_HEADER_BYTES,
    DEFAULT_MAX_PAYLOAD_BYTES,
    ProtocolError,
    decode_header,
    encode_header,
    make_reply,
    validate_header,
    validate_reply,
)

_POLL_INTERVAL_MS = 50
_RETRYABLE_NETWORK_ERRORS = frozenset(
    (errno.ECONNREFUSED, errno.ECONNRESET, errno.ENOTCONN, errno.ETIMEDOUT, errno.EHOSTUNREACH, errno.ENETUNREACH)
)


class TransportError(RuntimeError):
    """Startup, communication, remote handler or shutdown failed."""


class RetryableTransportError(TransportError):
    """Transient communication failure; delivery or ACK may already have occurred.

    Callers may retry only when their request protocol can identify and
    acknowledge the exact same frame without applying its payload twice.
    """


def _validate_limits(timeout_ms: int, max_header_bytes: int, max_payload_bytes: int) -> None:
    if timeout_ms <= 0 or max_header_bytes <= 0 or max_payload_bytes <= 0:
        raise ValueError("KVIO timeout and frame size limits must be positive")


def _configure(socket: zmq.Socket, timeout_ms: int, max_frame_bytes: int) -> None:
    socket.setsockopt(zmq.LINGER, 0)
    socket.setsockopt(zmq.SNDTIMEO, timeout_ms)
    socket.setsockopt(zmq.RCVTIMEO, timeout_ms)
    socket.setsockopt(zmq.SNDHWM, 1)
    socket.setsockopt(zmq.RCVHWM, 1)
    socket.setsockopt(zmq.MAXMSGSIZE, max_frame_bytes)


class Sender:
    """Send one bounded chunk and await its ACK, with no implicit retries.

    A fresh socket per call avoids the REQ state-machine trap after a timeout.
    Request generations and duplicate/sequence policy are owned by the worker.
    """

    def __init__(
        self,
        *,
        timeout_ms: int = 2000,
        max_header_bytes: int = DEFAULT_MAX_HEADER_BYTES,
        max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
    ) -> None:
        _validate_limits(timeout_ms, max_header_bytes, max_payload_bytes)
        self.timeout_ms = timeout_ms
        self.max_header_bytes = max_header_bytes
        self.max_payload_bytes = max_payload_bytes

    def send(
        self, endpoint: str, header: dict[str, Any], payload: bytes = b"", *, timeout_ms: int | None = None
    ) -> dict[str, Any]:
        timeout = self.timeout_ms if timeout_ms is None else timeout_ms
        if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout <= 0:
            raise ValueError("KVIO send timeout must be a positive integer in milliseconds")
        validate_header(header)
        if not isinstance(payload, bytes):
            raise ProtocolError("KVIO chunk payload must be bytes")
        if len(payload) > self.max_payload_bytes:
            raise ProtocolError("KVIO payload exceeds the configured byte limit")
        encoded = encode_header(header, self.max_header_bytes)
        if not isinstance(endpoint, str) or not endpoint.startswith("tcp://"):
            raise ProtocolError("KVIO mock endpoint must use tcp://")
        context = zmq.Context()
        socket = context.socket(zmq.REQ)
        try:
            deadline = time.monotonic() + timeout / 1000
            _configure(socket, timeout, max(self.max_header_bytes, self.max_payload_bytes))
            socket.connect(endpoint)
            socket.send_multipart([encoded, payload])
            remaining = int((deadline - time.monotonic()) * 1000)
            if remaining <= 0:
                raise RetryableTransportError(f"KVIO chunk timed out after {timeout} ms: {endpoint}")
            socket.setsockopt(zmq.RCVTIMEO, remaining)
            frames = socket.recv_multipart()
            if len(frames) != 1:
                raise ProtocolError("KVIO reply must contain exactly one header frame")
            reply = decode_header(frames[0], self.max_header_bytes)
            validate_reply(header, reply)
            if reply["status"] == "ERROR":
                raise TransportError(f"KVIO remote error: {reply.get('error', 'unspecified failure')}")
            return reply
        except zmq.Again as exc:
            raise RetryableTransportError(f"KVIO chunk timed out after {timeout} ms: {endpoint}") from exc
        except ProtocolError as exc:
            raise TransportError(f"KVIO received an invalid reply: {exc}") from exc
        except zmq.ZMQError as exc:
            if exc.errno in _RETRYABLE_NETWORK_ERRORS:
                raise RetryableTransportError(f"KVIO communication interrupted: {endpoint}: {exc}") from exc
            raise TransportError(f"KVIO communication failed: {endpoint}: {exc}") from exc
        finally:
            socket.close(linger=0)
            context.term()


class Receiver:
    """One serial handler thread, with explicit startup/shutdown status.

    Handler ACKs must mean that its payload copy and lifecycle publication have
    completed. The transport cannot cancel a handler already executing; stop
    waits for it and reports a timeout instead of claiming it has stopped.
    """

    def __init__(
        self,
        host: str,
        port: int,
        handler: Callable[[dict[str, Any], bytes], dict[str, Any] | None],
        *,
        timeout_ms: int = 2000,
        max_header_bytes: int = DEFAULT_MAX_HEADER_BYTES,
        max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
    ) -> None:
        _validate_limits(timeout_ms, max_header_bytes, max_payload_bytes)
        if not host or not 0 <= port <= 65535 or not callable(handler):
            raise ValueError("KVIO receiver requires a host, valid port and handler")
        self.host, self.port, self.handler = host, port, handler
        self.timeout_ms = timeout_ms
        self.max_header_bytes = max_header_bytes
        self.max_payload_bytes = max_payload_bytes
        self.ready_event = threading.Event()
        self.error: BaseException | None = None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._endpoint: str | None = None

    @property
    def endpoint(self) -> str:
        if self._endpoint is None:
            raise TransportError("KVIO receiver is not ready")
        return self._endpoint

    def start(self) -> "Receiver":
        if self._thread is not None:
            raise TransportError("KVIO receiver instances can only be started once")
        self._thread = threading.Thread(target=self._run, name="kvio-pd-receiver", daemon=True)
        self._thread.start()
        if not self.ready_event.wait(self.timeout_ms / 1000):
            self._stop_event.set()
            raise TransportError("KVIO receiver startup timed out")
        if self.error is not None:
            raise TransportError(f"KVIO receiver startup failed: {self.error}") from self.error
        return self

    def stop(self, timeout: float = 5.0) -> None:
        if timeout <= 0:
            raise ValueError("KVIO shutdown timeout must be positive")
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout)
            if self._thread.is_alive():
                raise TransportError("KVIO receiver shutdown timed out waiting for its handler")

    def _handle(self, socket: zmq.Socket) -> bytes:
        header: dict[str, Any] = {}
        try:
            frames = socket.recv_multipart()
            if len(frames) != 2:
                raise ProtocolError("KVIO request must contain header and payload frames")
            header = decode_header(frames[0], self.max_header_bytes)
            validate_header(header)
            if len(frames[1]) > self.max_payload_bytes:
                raise ProtocolError("KVIO payload exceeds the configured byte limit")
            result = self.handler(header, frames[1])
            reply = make_reply(header, result=result)
            return encode_header(reply, self.max_header_bytes)
        except Exception as exc:
            # A bad request must not poison REP state or terminate the server.
            reply = make_reply(header, error=str(exc))
            try:
                return encode_header(reply, self.max_header_bytes)
            except ProtocolError:
                return encode_header({"status": "ERROR"}, self.max_header_bytes)

    def _run(self) -> None:
        context = zmq.Context()
        socket = context.socket(zmq.REP)
        try:
            _configure(socket, self.timeout_ms, max(self.max_header_bytes, self.max_payload_bytes))
            address = f"tcp://{self.host}"
            port = socket.bind_to_random_port(address) if self.port == 0 else self.port
            if self.port:
                socket.bind(f"{address}:{port}")
            self._endpoint = f"{address}:{port}"
            self.ready_event.set()
            while not self._stop_event.is_set():
                if socket.poll(_POLL_INTERVAL_MS, zmq.POLLIN):
                    socket.send(self._handle(socket))
        except BaseException as exc:
            self.error = exc
        finally:
            self.ready_event.set()
            socket.close(linger=0)
            context.term()
