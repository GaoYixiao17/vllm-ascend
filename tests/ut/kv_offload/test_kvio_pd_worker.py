# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Live P/D worker tests with CPU caches and the real bounded TCP transport."""

import copy
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h import kvio_pd_worker as module

PAGE = 4
BLOCKS = 8
TOKENS = 7
P_ID = "online" + "P" * 9
D_ID = "online" + "D" * 9
GENERATION = "generation-one"
NAMES = ["model.layers.0.self_attn", "model.layers.8.self_attn"]  # Includes MTP.


def config(port=0, **extra):
    return SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=True),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            data_parallel_rank=0,
        ),
        kv_transfer_config=SimpleNamespace(
            kv_port=port,
            kv_connector_extra_config={
                "pd_read_timeout_s": 2.0,
                "kvio_pd_max_chunk_bytes": 2048,
                **extra,
            },
        ),
    )


def layouts():
    return SimpleNamespace(
        num_blocks=BLOCKS,
        kv_cache_groups=[
            SimpleNamespace(layer_names=NAMES, kv_cache_spec=SimpleNamespace(block_size=PAGE)),
            SimpleNamespace(
                layer_names=[name + ".indexer" for name in NAMES], kv_cache_spec=SimpleNamespace(block_size=PAGE)
            ),
        ],
    )


def cache_map(packed=False, initialized=False):
    result = {}
    for ordinal, name in enumerate(NAMES):
        dtype, key_dim, value_dim = (torch.int8, 656, 0) if packed else (torch.bfloat16, 2, 1)
        key = torch.full((BLOCKS, PAGE, 1, key_dim), -7, dtype=dtype)
        value = torch.full((BLOCKS, PAGE, 1, value_dim), -9, dtype=dtype)
        indexer = torch.full((BLOCKS, PAGE, 1, 3), -11, dtype=torch.int8)
        scale = torch.full((BLOCKS, PAGE, 1, 1), -13, dtype=torch.float32)
        if initialized:
            for component, tensor in enumerate((key, value, indexer, scale)):
                if tensor.numel():
                    tensor.copy_(torch.arange(tensor.numel()).remainder(61).reshape(tensor.shape) + ordinal + component)
        result[name] = (key, value) if value.numel() else (key,)
        result[name + ".indexer"] = (indexer, scale)
    return result


def d_metadata(generation=GENERATION, *, finished=(), main=(1, 3), indexer=(2, 5), internal=D_ID):
    return SimpleNamespace(
        finished_req_ids=set(finished),
        requests=[
            SimpleNamespace(
                req_id=internal,
                kvio_generation=generation,
                num_tokens=TOKENS,
                main_block_ids=list(main),
                indexer_block_ids=list(indexer),
            )
        ],
    )


def p_metadata(consumer, end=TOKENS, final=True, generation=GENERATION):
    port = int(consumer.endpoint.rsplit(":", 1)[1])
    return SimpleNamespace(
        requests={
            P_ID: SimpleNamespace(
                kvio_generation=generation,
                remote_host="127.0.0.1",
                remote_port=port,
                remote_tp_size=1,
                remote_pcp_size=1,
                remote_dcp_size=1,
                prompt_len=TOKENS,
                local_computed_tokens=end,
                local_transed_tokens=0,
                chunk_finish=final,
                local_block_ids=[[6, 4], [3, 6]],
            )
        }
    )


@pytest.fixture(params=[False, True], ids=["bf16", "packed-c8"])
def peers(request):
    source = cache_map(request.param, True)
    with torch.inference_mode():
        destination = cache_map(request.param)
    backend = SimpleNamespace(
        remote_caches=lambda name: (
            destination[name][0],
            destination[name][1] if len(destination[name]) > 1 else destination[name][0][..., :0],
        )
    )
    manager = SimpleNamespace(offload_layer_names=NAMES, native_storage=backend)
    with (
        patch.object(module, "get_ip", return_value="127.0.0.1"),
        patch.object(module, "get_sparse_kv_offload_manager", return_value=manager),
    ):
        consumer = module.KVIOPDConsumerWorker(config(), True, layouts())
        producer = module.KVIOPDProducerWorker(config(), layouts(), "prefill")
        consumer.register_kv_caches(destination)
        producer.register_kv_caches(source)
        try:
            yield producer, consumer, source, destination
        finally:
            producer.shutdown()
            consumer.shutdown()


def send(producer, metadata, names=NAMES):
    producer.start_load_kv(metadata)
    for name in names:
        producer.on_kv_cache_written(name, metadata)
        producer.save_kv_layer(name, None, SimpleNamespace(), metadata)


def test_live_layer_chunks_include_mtp_and_preserve_padding(peers):
    producer, consumer, source, destination = peers
    consumer.start_load_kv(d_metadata())
    send(producer, p_metadata(consumer, 3, False))
    assert consumer.get_finished() == (set(), set())
    metadata = p_metadata(consumer)
    send(producer, metadata, NAMES[:1])
    assert consumer.get_finished() == (set(), set())  # MTP layer is still required.
    producer.save_kv_layer(NAMES[1], None, SimpleNamespace(), metadata)
    assert consumer.get_finished() == (set(), {D_ID})
    assert consumer.get_finished() == (set(), set())
    for name in source:
        source_ids, destination_ids = ([3, 6], [2, 5]) if "indexer" in name else ([6, 4], [1, 3])
        for initial, actual in zip(source[name], destination[name]):
            for token in range(TOKENS):
                torch.testing.assert_close(
                    actual[destination_ids[token // PAGE], token % PAGE],
                    initial[source_ids[token // PAGE], token % PAGE],
                    rtol=0,
                    atol=0,
                )
    for component in consumer._components.values():
        ids = [1, 3] if component.group == 0 else [2, 5]
        # The final padding token must retain its original sentinel bytes.
        original = -7 if component.group == 0 and component.tensor.shape[-1] != 1 else None
        if original is not None:
            assert (component.tensor[ids[1], PAGE - 1] == original).all()
    assert producer.audit_state()["component_hashes"] == consumer.audit_state()["component_hashes"]
    assert producer.audit_state()["complete"] == consumer.audit_state()["complete"] == 1
    producer.get_finished({P_ID})
    consumer.get_finished({D_ID})
    assert not producer._progress and not producer._sessions and not producer._hashes
    assert not consumer._requests and not consumer._owners
    assert producer.audit_state()["component_hashes"] == consumer.audit_state()["component_hashes"]


def test_open_before_destination_registration_is_retried(peers):
    producer, consumer, _, _ = peers
    metadata = p_metadata(consumer)
    errors = []

    def prefill():
        try:
            send(producer, metadata)
        except Exception as error:
            errors.append(error)

    thread = threading.Thread(target=prefill)
    thread.start()
    time.sleep(0.03)
    consumer.start_load_kv(d_metadata())
    thread.join(timeout=3)
    assert not thread.is_alive() and not errors
    assert consumer.get_finished() == (set(), {D_ID})


def frame(consumer, generation=GENERATION, *, seq=0):
    opened = consumer._handle(
        {
            "request_id": "online",
            "generation": generation,
            "session": "prefill-session",
            "op": "open",
            "layout_fingerprint": consumer.layout_fingerprint,
        },
        b"",
    )
    key = next(iter(consumer._components))
    component = consumer._components[key]
    header = {
        "request_id": "online",
        "generation": generation,
        "session": opened["receiver_session"],
        "producer_session": "prefill-session",
        "op": "data",
        "layer": key[0],
        "component": key[1],
        "seq": seq,
        "start_token": 0,
        "end_token": 1,
        "dtype": str(component.tensor.dtype),
        "token_bytes": component.token_bytes,
        "final": False,
    }
    return header, bytes([23]) * component.token_bytes


def test_cancel_releases_lease_and_rejects_late_generation(peers):
    _, consumer, _, _ = peers
    consumer.start_load_kv(d_metadata())
    old, payload = frame(consumer)
    consumer._handle(old, payload)
    consumer.start_load_kv(d_metadata("new-generation", finished={D_ID}, internal="online" + "N" * 9))
    before = next(iter(consumer._components.values())).tensor.clone()
    assert consumer._handle(old, payload)["cancelled"] is True
    torch.testing.assert_close(next(iter(consumer._components.values())).tensor, before, rtol=0, atol=0)
    assert consumer.get_finished() == (set(), {D_ID})  # Cancelled async allocation can be freed.
    assert consumer.get_finished() == (set(), set())


def test_cancel_during_live_transfer_does_not_poison_producer(peers):
    producer, consumer, _, _ = peers
    consumer.start_load_kv(d_metadata())
    send(producer, p_metadata(consumer, end=3, final=False))
    before_cancel = {key: component.tensor.clone() for key, component in consumer._components.items()}
    assert consumer.get_finished({D_ID}) == (set(), {D_ID})
    assert consumer.get_finished() == (set(), set())
    send(producer, p_metadata(consumer))
    for key, component in consumer._components.items():
        torch.testing.assert_close(component.tensor, before_cancel[key], rtol=0, atol=0)
    assert producer.audit_state()["failed"] == 0
    assert producer.audit_state()["cancelled"] == 1
    assert producer.audit_state()["complete"] == 0
    producer.wait_for_save()
    producer.wait_for_layer_reuse(0)
    producer.get_finished({P_ID})
    consumer.start_load_kv(d_metadata("next-generation"))
    send(producer, p_metadata(consumer, generation="next-generation"))
    assert consumer.get_finished() == (set(), {D_ID})
    assert producer.audit_state()["complete"] == 1


@pytest.mark.parametrize("bad", ["seq", "length", "layout"])
def test_bad_current_generation_frame_is_fatal_not_waiting_forever(peers, bad):
    _, consumer, _, _ = peers
    consumer.start_load_kv(d_metadata())
    header, payload = frame(consumer)
    if bad == "seq":
        header["seq"] = 1
    elif bad == "length":
        payload += b"x"
    else:
        header["token_bytes"] += 1
    with pytest.raises(ValueError):
        consumer._handle(header, payload)
    with pytest.raises(RuntimeError, match="rebuild engine"):
        consumer.get_finished()
    with pytest.raises(RuntimeError, match="rebuild engine"):
        consumer.get_block_ids_with_load_errors()


def test_incomplete_receive_timeout_is_explicit_fatal(peers):
    _, consumer, _, _ = peers
    consumer.start_load_kv(d_metadata())
    consumer._requests["online"].deadline = time.monotonic() - 1
    with pytest.raises(RuntimeError, match="timeout"):
        consumer.get_finished()
    assert not consumer._owners


def test_receiver_thread_failure_is_not_hidden_without_requests(peers):
    _, consumer, _, _ = peers
    consumer._receiver.error = RuntimeError("receiver thread died")
    with pytest.raises(RuntimeError, match="receiver thread died"):
        consumer.get_finished()


@pytest.mark.parametrize("block_ids", [[-1, 3], [1, 999], [1, 1]])
def test_invalid_destination_ids_do_not_create_leases(peers, block_ids):
    _, consumer, _, _ = peers
    with pytest.raises(ValueError):
        consumer.start_load_kv(d_metadata(main=block_ids))
    assert not consumer._requests and not consumer._owners


def test_missing_generation_fails_closed(peers):
    producer, consumer, _, _ = peers
    with pytest.raises(ValueError, match="generation"):
        consumer.start_load_kv(d_metadata(""))
    with pytest.raises(ValueError, match="generation"):
        producer.start_load_kv(p_metadata(consumer, generation=""))


def test_data_without_open_cannot_bind_a_session_or_write(peers):
    _, consumer, _, _ = peers
    consumer.start_load_kv(d_metadata())
    before = next(iter(consumer._components.values())).tensor.clone()
    header = {"request_id": "online", "generation": GENERATION, "session": consumer.session, "op": "data"}
    with pytest.raises(RuntimeError, match="session"):
        consumer._handle(header, b"bad")
    torch.testing.assert_close(next(iter(consumer._components.values())).tensor, before, rtol=0, atol=0)
    assert consumer._requests["online"].producer_session is None


def test_layout_fingerprint_rejects_missing_mtp_components_at_open(peers):
    producer, consumer, _, _ = peers
    consumer.start_load_kv(d_metadata())
    producer.layout_fingerprint = "missing-MTP-and-scales"
    with pytest.raises(module.TransportError, match="fingerprint"):
        send(producer, p_metadata(consumer))
    assert consumer.audit_state()["bytes"] == 0
    with pytest.raises(RuntimeError, match="rebuild engine"):
        consumer.get_finished()


def test_unsupported_tp_and_graph_producer_are_rejected():
    unsupported = config()
    unsupported.parallel_config.tensor_parallel_size = 16
    with pytest.raises(ValueError, match="symmetric TP1, TP2, TP4 or TP8"):
        module.KVIOPDProducerWorker(unsupported, layouts(), "p")
    unsupported = config()
    unsupported.model_config.enforce_eager = False
    with pytest.raises(ValueError, match="eager"):
        module.KVIOPDProducerWorker(unsupported, layouts(), "p")


def test_interleaved_requests_cancel_one_and_finish_other(peers):
    producer, consumer, _, _ = peers
    second_d = "other" + "D" * 9
    second_p = "other" + "P" * 9
    allocation = d_metadata()
    allocation.requests.extend(d_metadata("other-generation", main=(0, 4), indexer=(0, 4), internal=second_d).requests)
    consumer.start_load_kv(allocation)
    partial = p_metadata(consumer, end=3, final=False)
    partial.requests[second_p] = copy.copy(partial.requests[P_ID])
    partial.requests[second_p].kvio_generation = "other-generation"
    send(producer, partial)
    assert consumer.get_finished({D_ID}) == (set(), {D_ID})
    final = p_metadata(consumer)
    final.requests[second_p] = copy.copy(final.requests[P_ID])
    final.requests[second_p].kvio_generation = "other-generation"
    send(producer, final)
    assert consumer.get_finished() == (set(), {second_d})
    assert consumer.audit_state()["cancelled"] == producer.audit_state()["cancelled"] == 1
    assert consumer.audit_state()["complete"] == producer.audit_state()["complete"] == 1
    assert producer.audit_state()["failed"] == 0
    producer.get_finished({P_ID, second_p})
    consumer.get_finished({second_d})
    assert not producer._progress and not producer._sessions and not producer._request_generations
    assert not consumer._requests and not consumer._owners


def test_cancel_before_open_is_acknowledged_without_writing(peers):
    producer, consumer, _, _ = peers
    consumer.start_load_kv(d_metadata())
    assert consumer.get_finished({D_ID}) == (set(), {D_ID})
    send(producer, p_metadata(consumer))
    assert consumer.audit_state()["bytes"] == producer.audit_state()["bytes"] == 0
    assert producer.audit_state()["cancelled"] == 1
    assert producer._failure is None


def test_cancel_tombstone_requires_same_bound_producer_session(peers):
    producer, consumer, _, _ = peers
    consumer.start_load_kv(d_metadata())
    old, payload = frame(consumer)
    consumer.get_finished({D_ID})
    assert consumer._handle(old, payload)["cancelled"] is True
    changed = dict(old, producer_session=producer.session)
    with pytest.raises(RuntimeError, match="producer session"):
        consumer._handle(changed, payload)
    assert consumer._failure is None


def test_cancellation_joins_in_flight_copy_before_release(peers):
    _, consumer, _, _ = peers
    consumer.start_load_kv(d_metadata())
    header, payload = frame(consumer)
    copying, release, cancelled = threading.Event(), threading.Event(), threading.Event()
    original_copy = consumer._copy
    errors = []

    def blocked_copy(*args):
        copying.set()
        assert release.wait(2)
        return original_copy(*args)

    def receive():
        try:
            consumer._handle(header, payload)
        except Exception as error:
            errors.append(error)

    def cancel():
        consumer.get_finished({D_ID})
        cancelled.set()

    with patch.object(consumer, "_copy", side_effect=blocked_copy):
        receiving = threading.Thread(target=receive)
        receiving.start()
        assert copying.wait(1)
        cancelling = threading.Thread(target=cancel)
        cancelling.start()
        assert not cancelled.wait(0.02)
        release.set()
        receiving.join(2)
        cancelling.join(2)
    assert not errors and cancelled.is_set()
    assert not receiving.is_alive() and not cancelling.is_alive()
    assert not consumer._owners
    assert consumer._handle(header, payload)["cancelled"] is True


@pytest.mark.parametrize("last_frame", [False, True], ids=["data", "final-after-cleanup"])
def test_lost_ack_retries_same_bytes_without_duplicate_copy(peers, last_frame):
    producer, consumer, _, _ = peers
    consumer.start_load_kv(d_metadata())
    original_send = producer._sender.send
    lost = []
    attempts = []

    def lose_ack(endpoint, header, payload=b"", **kwargs):
        response = original_send(endpoint, header, payload, **kwargs)
        attempts.append((dict(header), payload))
        final = all(state.complete == set(consumer._components) for state in consumer._requests.values())
        if header["op"] == "data" and not lost and (not last_frame or final):
            lost.append((dict(header), payload))
            if last_frame:
                assert consumer.get_finished() == (set(), {D_ID})
                consumer.get_finished({D_ID})
            raise module.RetryableTransportError("simulated lost ACK after destination commit")
        return response

    with patch.object(producer._sender, "send", side_effect=lose_ack):
        send(producer, p_metadata(consumer))
    assert len(lost) == 1
    assert sum(header == lost[0][0] and payload == lost[0][1] for header, payload in attempts) == 2
    assert producer.audit_state()["retries"] == 1
    assert consumer.audit_state()["bytes"] == producer.audit_state()["bytes"]
    assert consumer.audit_state()["component_hashes"] == producer.audit_state()["component_hashes"]
    assert producer.audit_state()["complete"] == 1


@pytest.mark.parametrize("changed", ["payload", "header"])
def test_same_last_frame_is_acknowledged_again_but_changed_duplicate_is_fatal(peers, changed):
    _, consumer, _, _ = peers
    consumer.start_load_kv(d_metadata())
    header, payload = frame(consumer)
    reply = consumer._handle(header, payload)
    transferred = consumer.audit_state()["bytes"]
    assert consumer._handle(dict(reversed(list(header.items()))), payload) == reply
    assert consumer.audit_state()["bytes"] == transferred
    with pytest.raises(ValueError, match="duplicate"):
        if changed == "payload":
            consumer._handle(header, bytes([24]) * len(payload))
        else:
            consumer._handle(dict(header, unexpected_field="modified"), payload)
    with pytest.raises(RuntimeError, match="rebuild engine"):
        consumer.get_finished()


def test_older_than_last_frame_duplicate_is_fatal(peers):
    _, consumer, _, _ = peers
    consumer.start_load_kv(d_metadata())
    header, payload = frame(consumer)
    consumer._handle(header, payload)
    consumer._handle(dict(header, seq=1, start_token=1, end_token=2), payload)
    with pytest.raises(ValueError, match="duplicate"):
        consumer._handle(header, payload)


def test_transport_retry_budget_exhaustion_keeps_engine_failure(peers):
    producer, consumer, _, _ = peers
    consumer.start_load_kv(d_metadata())
    original_send = producer._sender.send
    attempts = []

    def disconnected(endpoint, header, payload=b"", **kwargs):
        if header["op"] == "open":
            return original_send(endpoint, header, payload, **kwargs)
        attempts.append((dict(header), payload, kwargs["timeout_ms"]))
        raise module.RetryableTransportError("connection interrupted")

    with (
        patch.object(producer._sender, "send", side_effect=disconnected),
        pytest.raises(module.RetryableTransportError),
    ):
        send(producer, p_metadata(consumer))
    assert len(attempts) == module._FRAME_RETRY_ATTEMPTS
    assert all(item[:2] == attempts[0][:2] for item in attempts)
    with pytest.raises(RuntimeError, match="source cache reuse is unsafe"):
        producer.wait_for_save()


def test_remote_error_is_not_retried(peers):
    producer, consumer, _, _ = peers
    consumer.start_load_kv(d_metadata())
    with (
        patch.object(producer._sender, "send", side_effect=module.TransportError("remote ERROR")) as sender,
        pytest.raises(module.TransportError),
    ):
        send(producer, p_metadata(consumer))
    assert sender.call_count == 1
    assert producer.audit_state()["retries"] == 0


@pytest.mark.parametrize(
    "change", ["generation", "producer_session", "receiver_session", "flags", "cancelled-type", "pending-type"]
)
def test_forged_cancellation_ack_cannot_release_producer_request(peers, change):
    producer, consumer, _, _ = peers
    consumer.start_load_kv(d_metadata())
    send(producer, p_metadata(consumer, end=3, final=False))
    consumer.get_finished({D_ID})
    original_send = producer._sender.send

    def corrupt_reply(*args, **kwargs):
        response = original_send(*args, **kwargs)
        if change == "flags":
            response["pending"] = True
        elif change == "cancelled-type":
            response["cancelled"] = 1
        elif change == "pending-type":
            response["pending"] = "false"
        else:
            response[change] = "forged"
        return response

    with (
        patch.object(producer._sender, "send", side_effect=corrupt_reply),
        pytest.raises(RuntimeError, match="cancellation|flags"),
    ):
        send(producer, p_metadata(consumer))
    assert producer.audit_state()["cancelled"] == 0
    assert producer.audit_state()["failed"] == 1


def test_actual_tcp_ack_timeout_reconnects_and_reacks_without_recopy(peers):
    producer, consumer, _, _ = peers
    consumer.start_load_kv(d_metadata())
    original_handle = consumer._receiver.handler
    delayed = []

    def delay_ack(header, payload):
        reply = original_handle(header, payload)
        if header["op"] == "data" and not delayed:
            delayed.append(header)
            time.sleep(0.15)
        return reply

    consumer._receiver.handler = delay_ack
    with patch.object(module, "_FRAME_ATTEMPT_SECONDS", 0.1):
        send(producer, p_metadata(consumer))
    assert producer.audit_state()["retries"] == 1
    assert consumer.get_finished() == (set(), {D_ID})
    assert consumer.audit_state()["bytes"] == producer.audit_state()["bytes"]
    assert consumer.audit_state()["component_hashes"] == producer.audit_state()["component_hashes"]


def test_receiver_restart_on_same_tcp_endpoint_cannot_rebind_inflight_data(peers):
    producer, consumer, _, _ = peers
    consumer.start_load_kv(d_metadata())
    send(producer, p_metadata(consumer, end=3, final=False))
    endpoint = consumer.endpoint
    consumer._receiver.stop()
    consumer.session = "restarted-receiver-session"
    consumer._receiver = module.Receiver(
        "127.0.0.1", int(endpoint.rsplit(":", 1)[1]), consumer._handle, max_payload_bytes=consumer._chunk_bytes
    ).start()
    assert consumer._receiver.endpoint == endpoint
    with pytest.raises(module.TransportError, match="session is stale"):
        send(producer, p_metadata(consumer))
    assert producer.audit_state()["complete"] == 0
    assert producer.audit_state()["cancelled"] == 0
    assert producer.audit_state()["retries"] == 0
    with pytest.raises(RuntimeError, match="source cache reuse is unsafe"):
        producer.wait_for_save()


def test_receiver_session_change_after_pending_open_is_fatal(peers):
    producer, consumer, _, _ = peers
    original_send = producer._sender.send
    replies = []

    def restart_after_pending(*args, **kwargs):
        response = original_send(*args, **kwargs)
        replies.append(response)
        if len(replies) == 1:
            assert response["pending"] is True
            consumer.session = "new-receiver-during-open"
            consumer.start_load_kv(d_metadata())
        return response

    with (
        patch.object(producer._sender, "send", side_effect=restart_after_pending),
        pytest.raises(RuntimeError, match="receiver session changed"),
    ):
        send(producer, p_metadata(consumer))
    assert len(replies) == 2
    assert producer.audit_state()["complete"] == 0
    assert producer.audit_state()["failed"] == 1


def test_registration_pending_obeys_total_deadline_and_fails_closed(peers):
    producer, consumer, _, _ = peers
    producer._timeout = 0.04
    started = time.monotonic()
    with pytest.raises(module.TransportError, match="timed out"):
        send(producer, p_metadata(consumer))
    assert time.monotonic() - started < 0.5
    assert producer.audit_state()["complete"] == 0
    assert producer.audit_state()["failed"] == 1


def test_real_tcp_disconnect_without_ack_exhausts_total_deadline(peers):
    producer, consumer, _, _ = peers
    consumer.start_load_kv(d_metadata())
    send(producer, p_metadata(consumer, end=3, final=False))
    consumer._receiver.stop()
    producer._timeout = 0.12
    started = time.monotonic()
    with (
        patch.object(module, "_FRAME_ATTEMPT_SECONDS", 0.04),
        pytest.raises(module.RetryableTransportError),
    ):
        send(producer, p_metadata(consumer))
    assert time.monotonic() - started < 0.5
    assert producer.audit_state()["complete"] == 0
    assert producer.audit_state()["failed"] == 1
    assert producer.audit_state()["retries"] == 2


def test_eighty_complete_reuse_cycles_keep_state_bounded_without_cancel_audit(peers):
    producer, consumer, _, _ = peers
    oldest = None
    for cycle in range(80):
        generation = f"reuse-{cycle}"
        consumer.start_load_kv(d_metadata(generation))
        if cycle == 0:
            original_send = producer._sender.send

            def record(*args, original_send=original_send, **kwargs):
                nonlocal oldest
                if args[1]["op"] == "data":
                    oldest = (dict(args[1]), args[2])
                return original_send(*args, **kwargs)

            with patch.object(producer._sender, "send", side_effect=record):
                send(producer, p_metadata(consumer, generation=generation))
        else:
            send(producer, p_metadata(consumer, generation=generation))
        assert consumer.get_finished() == (set(), {D_ID})
        consumer.get_finished({D_ID})
        producer.get_finished({P_ID})
        assert not producer._progress and not producer._hashes and not producer._sessions
        assert not producer._request_generations and not producer._completed_requests
        assert not consumer._requests and not consumer._owners
    assert len(producer._receipts) == len(consumer._receipts) == len(consumer._tombstones) == module._RECEIPT_LIMIT
    assert producer.audit_state()["cancelled"] == consumer.audit_state()["cancelled"] == 0
    assert producer.audit_state()["complete"] == consumer.audit_state()["complete"] == 80
    assert oldest is not None
    with pytest.raises(RuntimeError, match="not registered"):
        consumer._handle(*oldest)


def test_active_cancelled_requests_survive_more_than_receipt_limit_until_cleanup(peers):
    producer, consumer, _, _ = peers
    pending = SimpleNamespace(requests={})
    count = module._RECEIPT_LIMIT + 8
    for index in range(count):
        external, generation = f"cancel-{index}", f"generation-{index}"
        internal_p, internal_d = external + "P" * 9, external + "D" * 9
        allocation = d_metadata(generation, internal=internal_d)
        consumer.start_load_kv(allocation)
        assert consumer.get_finished({internal_d}) == (set(), {internal_d})
        request = p_metadata(consumer, generation=generation).requests[P_ID]
        metadata = SimpleNamespace(requests={internal_p: request})
        send(producer, metadata)
        pending.requests[internal_p] = request
    assert len(producer._cancelled_requests) == count
    assert len(producer._receipts) == len(consumer._tombstones) == module._RECEIPT_LIMIT
    # Older D tombstones are now gone, but P must skip every active cancelled
    # request instead of reopening it during the next layer/model iteration.
    send(producer, pending)
    assert producer.audit_state()["failed"] == 0
    assert producer.audit_state()["cancelled"] == count
    producer.get_finished(set(pending.requests))
    assert not producer._request_generations and not producer._cancelled_requests
    assert not producer._sessions and not producer._progress
