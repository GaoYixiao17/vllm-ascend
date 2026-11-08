# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Real TCP/process tests for the CPU byte mock; no NPU or MemFabric."""

import hashlib
import multiprocessing
import threading
from contextlib import contextmanager

import pytest
import zmq

from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.kvio_pd_protocol import (
    VERSION,
    ProtocolError,
    decode_header,
    encode_header,
    validate_header,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.kvio_pd_transport import (
    Receiver,
    RetryableTransportError,
    Sender,
    TransportError,
)

GENERATION = "a" * 32


def header(request="request", seq=0, **extra):
    return {
        "version": VERSION,
        "session": "receiver-session",
        "request_id": request,
        "generation": GENERATION,
        "layer": "model.layers.0.self_attn",
        "component": "key",
        "seq": seq,
        **extra,
    }


def _receiver_process(ready, shutdown):
    states = {}

    def handler(envelope, payload):
        # These checks represent worker policy, not hidden transport state.
        if envelope["generation"] != GENERATION:
            raise ValueError("stale generation")
        if envelope["session"] != "receiver-session":
            raise ValueError("stale session")
        if envelope.get("op") == "fail":
            raise ValueError("handler rejected the chunk")
        key = (envelope["request_id"], envelope["layer"], envelope["component"])
        sequence, total, digest = states.get(key, (0, 0, hashlib.sha256()))
        if envelope["seq"] != sequence:
            raise ValueError("duplicate or out-of-order chunk")
        digest.update(payload)
        total += len(payload)
        states[key] = (sequence + 1, total, digest)
        return {
            "received_bytes": len(payload),
            "total_bytes": total,
            "payload_sha256": hashlib.sha256(payload).hexdigest(),
            "stream_sha256": digest.hexdigest(),
        }

    receiver = Receiver("127.0.0.1", 0, handler, timeout_ms=1000)
    try:
        receiver.start()
        ready.put((receiver.endpoint, None))
        shutdown.get(timeout=60)
    except Exception as exc:
        ready.put((None, str(exc)))
        raise
    finally:
        receiver.stop()


@pytest.fixture(scope="module")
def remote_receiver():
    context = multiprocessing.get_context("spawn")
    ready, shutdown = context.Queue(), context.Queue()
    process = context.Process(target=_receiver_process, args=(ready, shutdown))
    process.start()
    try:
        endpoint, error = ready.get(timeout=30)
        assert error is None
        yield endpoint
    finally:
        shutdown.put(True)
        process.join(timeout=10)
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)
        ready.close()
        shutdown.close()
    assert process.exitcode == 0


def test_cross_process_chunks_preserve_every_byte_and_ack_identity(remote_receiver):
    sender = Sender()
    chunks = (b"", bytes(range(256)) * 4096, b"tail\x00\xff")
    assembled = b""
    for sequence, payload in enumerate(chunks):
        request = header("byte-roundtrip", sequence, dtype="int8", shape=[128, 656], part_offset=len(assembled))
        reply = sender.send(remote_receiver, request, payload)
        assembled += payload
        assert reply["status"] == "ACK"
        assert reply["generation"] == GENERATION
        assert reply["seq"] == sequence
        assert reply["received_bytes"] == len(payload)
        assert reply["total_bytes"] == len(assembled)
        assert reply["payload_sha256"] == hashlib.sha256(payload).hexdigest()
        assert reply["stream_sha256"] == hashlib.sha256(assembled).hexdigest()


def test_worker_rejection_of_stale_duplicate_and_out_of_order_chunks_is_recoverable(remote_receiver):
    sender = Sender()
    sender.send(remote_receiver, header("ordering"), b"first")
    for bad in (
        header("ordering", 0),
        header("ordering", 2),
        header("ordering", 1, generation="b" * 32),
        header("ordering", 1, session="old-session"),
    ):
        with pytest.raises(TransportError):
            sender.send(remote_receiver, bad, b"rejected")
    reply = sender.send(remote_receiver, header("ordering", 1), b"second")
    assert reply["stream_sha256"] == hashlib.sha256(b"firstsecond").hexdigest()


def test_handler_error_returns_error_and_next_request_still_succeeds(remote_receiver):
    sender = Sender()
    with pytest.raises(TransportError, match="handler rejected"):
        sender.send(remote_receiver, header("handler-failure", op="fail"), b"bad")
    assert sender.send(remote_receiver, header("handler-failure"), b"good")["status"] == "ACK"


def test_sender_timeout_does_not_poison_its_next_request(remote_receiver):
    # A local REP socket reserves an endpoint but deliberately never replies.
    context = zmq.Context()
    unavailable = context.socket(zmq.REP)
    unavailable.setsockopt(zmq.LINGER, 0)
    port = unavailable.bind_to_random_port("tcp://127.0.0.1")
    sender = Sender(timeout_ms=200)
    try:
        with pytest.raises(RetryableTransportError, match="timed out"):
            sender.send(f"tcp://127.0.0.1:{port}", header("timeout"), b"pending")
        assert sender.send(remote_receiver, header("after-timeout"), b"fresh")["status"] == "ACK"
    finally:
        unavailable.close(linger=0)
        context.term()


def test_temporary_disconnect_can_reconnect_to_the_same_endpoint():
    instance = Receiver("127.0.0.1", 0, lambda envelope, payload: {"bytes": len(payload)}).start()
    endpoint = instance.endpoint
    port = int(endpoint.rsplit(":", 1)[1])
    sender = Sender(timeout_ms=2000)
    assert sender.send(endpoint, header("before-disconnect"), b"one")["bytes"] == 3
    instance.stop()
    with pytest.raises(RetryableTransportError, match="after 40 ms"):
        sender.send(endpoint, header("disconnected"), b"two", timeout_ms=40)
    with receiver(lambda envelope, payload: {"bytes": len(payload)}, port=port) as restarted:
        assert restarted.endpoint == endpoint
        assert sender.send(endpoint, header("after-reconnect"), b"three")["bytes"] == 5
    assert sender.timeout_ms == 2000  # The short attempt did not change future calls.


@pytest.mark.parametrize("timeout", [0, -1, True, 0.5])
def test_per_attempt_timeout_requires_positive_integer(timeout):
    with pytest.raises(ValueError, match="positive integer"):
        Sender().send("tcp://127.0.0.1:1", header(), timeout_ms=timeout)


def test_remote_handler_error_is_never_classified_as_retryable():
    def reject(envelope, payload):
        raise ValueError("layout mismatch")

    with receiver(reject) as instance:
        with pytest.raises(TransportError, match="layout mismatch") as caught:
            Sender().send(instance.endpoint, header(), b"bad")
        assert not isinstance(caught.value, RetryableTransportError)


@pytest.mark.parametrize(
    "field,value",
    [
        ("generation", 1),
        ("generation", ""),
        ("seq", True),
        ("seq", -1),
        ("version", 2),
        ("session", ""),
        ("request_id", ""),
    ],
)
def test_malformed_identity_fails_before_connect(field, value):
    with pytest.raises(ProtocolError):
        Sender().send("tcp://127.0.0.1:1", header(**{field: value}), b"")


def test_sender_rejects_oversized_header_payload_and_non_bytes():
    sender = Sender(max_header_bytes=512, max_payload_bytes=4)
    for envelope, payload in ((header(extra="x" * 1024), b""), (header(), b"12345"), (header(), bytearray(b"1"))):
        with pytest.raises(ProtocolError):
            sender.send("tcp://127.0.0.1:1", envelope, payload)


@contextmanager
def receiver(handler, **options):
    port = options.pop("port", 0)
    instance = Receiver("127.0.0.1", port, handler, **options).start()
    try:
        yield instance
    finally:
        instance.stop()


def test_receiver_startup_failure_signals_ready_and_error_and_shutdown_is_idempotent():
    with receiver(lambda envelope, payload: None) as first:
        port = int(first.endpoint.rsplit(":", 1)[1])
        conflict = Receiver("127.0.0.1", port, lambda envelope, payload: None)
        with pytest.raises(TransportError, match="startup failed"):
            conflict.start()
        assert conflict.ready_event.is_set()
        assert conflict.error is not None
        conflict.stop()
        conflict.stop()


def test_receiver_enforces_frame_count_and_payload_limit_without_losing_rep_state():
    with receiver(lambda envelope, payload: None, max_payload_bytes=4) as instance:
        context = zmq.Context()
        socket = context.socket(zmq.REQ)
        socket.setsockopt(zmq.RCVTIMEO, 1000)
        socket.setsockopt(zmq.LINGER, 0)
        socket.connect(instance.endpoint)
        try:
            for frames in (
                [encode_header(header()), b"12345"],
                [encode_header(header()), b"", b"extra"],
                [b"invalid JSON", b""],
                [encode_header(header(version=2)), b""],
            ):
                socket.send_multipart(frames)
                assert decode_header(socket.recv())["status"] == "ERROR"
            assert Sender().send(instance.endpoint, header(), b"ok")["status"] == "ACK"
        finally:
            socket.close(linger=0)
            context.term()


def test_receiver_reports_handler_shutdown_timeout_then_can_finish():
    entered, release = threading.Event(), threading.Event()

    def handler(envelope, payload):
        entered.set()
        release.wait(timeout=5)

    instance = Receiver("127.0.0.1", 0, handler).start()
    send_errors = []

    def send():
        try:
            Sender().send(instance.endpoint, header(), b"blocked")
        except Exception as exc:
            send_errors.append(exc)

    thread = threading.Thread(target=send)
    thread.start()
    try:
        assert entered.wait(timeout=3)
        with pytest.raises(TransportError, match="shutdown timed out"):
            instance.stop(timeout=0.01)
    finally:
        release.set()
        thread.join(timeout=5)
        instance.stop()
    assert not thread.is_alive()
    assert not send_errors


def test_protocol_keeps_worker_metadata_and_forbids_ack_identity_replacement():
    envelope = header(op="open", layer="", component="", shape=[1, 128, 656], offsets={"k": 0})
    validate_header(envelope)
    assert decode_header(encode_header(envelope)) == envelope
    with (
        receiver(lambda request, payload: {"generation": "forged"}) as instance,
        pytest.raises(TransportError, match="cannot replace reply identity"),
    ):
        Sender().send(instance.endpoint, envelope)


@pytest.mark.parametrize("encoded", [b"[]", b'{"extra":NaN}', b'{"extra":Infinity}'])
def test_protocol_rejects_nonobject_and_nonfinite_json(encoded):
    with pytest.raises(ProtocolError):
        decode_header(encoded)


def test_sender_rejects_ack_for_another_chunk_identity():
    context = zmq.Context()
    socket = context.socket(zmq.REP)
    socket.setsockopt(zmq.LINGER, 0)
    socket.setsockopt(zmq.RCVTIMEO, 2000)
    port = socket.bind_to_random_port("tcp://127.0.0.1")

    def wrong_ack():
        request = decode_header(socket.recv_multipart()[0])
        socket.send(encode_header({**request, "seq": request["seq"] + 1, "status": "ACK"}))

    thread = threading.Thread(target=wrong_ack)
    thread.start()
    try:
        with pytest.raises(TransportError, match="does not match"):
            Sender().send(f"tcp://127.0.0.1:{port}", header(), b"pending")
    finally:
        thread.join(timeout=5)
        socket.close(linger=0)
        context.term()
    assert not thread.is_alive()
