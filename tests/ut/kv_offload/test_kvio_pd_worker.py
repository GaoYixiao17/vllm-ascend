# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Live P/D worker tests with CPU caches and the real bounded TCP transport."""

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
    manager = SimpleNamespace(offload_layer_names=NAMES, kvio_backend=backend)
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
    with pytest.raises(RuntimeError, match="stale"):
        consumer._handle(old, payload)
    torch.testing.assert_close(next(iter(consumer._components.values())).tensor, before, rtol=0, atol=0)
    assert consumer.get_finished() == (set(), {D_ID})  # Cancelled async allocation can be freed.
    assert consumer.get_finished() == (set(), set())


def test_cancel_during_live_transfer_requires_producer_rebuild(peers):
    producer, consumer, _, _ = peers
    consumer.start_load_kv(d_metadata())
    send(producer, p_metadata(consumer, end=3, final=False))
    assert consumer.get_finished() == (set(), set())
    before_cancel = {key: component.tensor.clone() for key, component in consumer._components.items()}

    # Cancellation joins the active copy, revokes leases and releases the
    # scheduler's delayed blocks exactly once, without declaring KV success.
    assert consumer.get_finished({D_ID}) == (set(), {D_ID})
    assert consumer.get_finished() == (set(), set())
    assert not consumer._requests and not consumer._owners

    # P already holds the OPEN session. Its next DATA sees the cancellation
    # through the real TCP transport; this is intentionally not a recoverable
    # cross-peer cancellation handshake in the current implementation.
    with pytest.raises(module.TransportError, match="not registered"):
        send(producer, p_metadata(consumer))
    for key, component in consumer._components.items():
        torch.testing.assert_close(component.tensor, before_cancel[key], rtol=0, atol=0)
    assert consumer.get_finished() == (set(), set())
    assert consumer._failure is None
    assert producer.audit_state()["failed"] == 1
    assert producer.audit_state()["complete"] == 0
    for operation in (producer.wait_for_save, lambda: producer.wait_for_layer_reuse(0)):
        with pytest.raises(RuntimeError, match="source cache reuse is unsafe"):
            operation()
    with pytest.raises(RuntimeError, match="source cache reuse is unsafe"):
        producer.start_load_kv(p_metadata(consumer, generation="new-generation"))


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


def test_only_tp_pp_cp1_eager_producer_is_supported():
    unsupported = config()
    unsupported.parallel_config.tensor_parallel_size = 2
    with pytest.raises(ValueError, match="TP/PP/CP1"):
        module.KVIOPDProducerWorker(unsupported, layouts(), "p")
    unsupported = config()
    unsupported.model_config.enforce_eager = False
    with pytest.raises(ValueError, match="eager"):
        module.KVIOPDProducerWorker(unsupported, layouts(), "p")
