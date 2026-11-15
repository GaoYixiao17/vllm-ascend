# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Symmetric TP2 routing and collective failure boundaries using real CPU TCP."""

import copy
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from tests.ut.kv_offload.test_kvio_pd_worker import (
    D_ID,
    GENERATION,
    NAMES,
    P_ID,
    TOKENS,
    cache_map,
    config,
    d_metadata,
    layouts,
    p_metadata,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h import kvio_pd_worker as module
from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.kvio_pd_protocol import (
    ProtocolError,
    make_reply,
    validate_header,
    validate_reply,
)


class _Group:
    """CPU collective stand-in that waits for all ranks at every numbered phase."""

    def __init__(self, size=2):
        self.size = size
        self.condition = threading.Condition()
        self.positions = [0] * size
        self.rounds = {}

    def exchange(self, output, local):
        rank = local["rank"]
        with self.condition:
            position = self.positions[rank]
            self.positions[rank] += 1
            states = self.rounds.setdefault(position, {})
            states[rank] = copy.deepcopy(local)
            self.condition.notify_all()
            assert self.condition.wait_for(lambda: len(states) == self.size, timeout=10), (position, states)
            output[:] = [states[index] for index in range(self.size)]


def _together(callbacks, *, failed=False):
    with ThreadPoolExecutor(max_workers=len(callbacks)) as executor:
        futures = [executor.submit(callback) for callback in callbacks]
        if failed:
            failures = [future.exception(timeout=12) for future in futures]
            assert all(isinstance(error, RuntimeError) for error in failures), failures
            return failures
        return [future.result(timeout=12) for future in futures]


def _free_pair(size=2):
    for _ in range(20):
        with ExitStack() as stack:
            first = stack.enter_context(socket.socket())
            first.bind(("127.0.0.1", 0))
            port = first.getsockname()[1]
            if port + size - 1 > 65535:
                continue
            try:
                for offset in range(1, size):
                    stack.enter_context(socket.socket()).bind(("127.0.0.1", port + offset))
            except OSError:
                continue
            return port
    raise RuntimeError("Could not reserve adjacent test ports")


@pytest.fixture(params=[False, True], ids=["bf16", "packed-c8"])
def peers(request):
    options = request.param if isinstance(request.param, tuple) else (request.param, False)
    packed, missing_follower_indexer = options[:2]
    size = options[2] if len(options) > 2 else 2
    base = _free_pair(size)
    sources = [cache_map(packed, True) for _ in range(size)]
    destinations = [cache_map(packed) for _ in range(size)]
    for rank in range(1, size):
        for name in NAMES:
            sources[rank][name][0].fill_(99)  # A non-owner main plane must never be sent.
            destinations[rank][name] = destinations[0][name]
            for tensor in sources[rank][name + ".indexer"]:
                tensor.add_(17 * rank)
    if missing_follower_indexer:
        for caches in sources + destinations:
            del caches[NAMES[1] + ".indexer"]
    backend = SimpleNamespace(
        remote_caches=lambda name: (
            destinations[0][name][0],
            destinations[0][name][1] if len(destinations[0][name]) > 1 else destinations[0][name][0][..., :0],
        )
    )
    manager = SimpleNamespace(offload_layer_names=NAMES, native_storage=backend)
    groups = [_Group(size), _Group(size)]
    producers, consumers = [], []
    with (
        patch.object(module, "get_ip", return_value="127.0.0.1"),
        patch.object(module, "get_sparse_kv_offload_manager", return_value=manager),
        patch.object(
            module.torch.distributed,
            "all_gather_object",
            side_effect=lambda output, local, group: group.exchange(output, local),
        ),
    ):
        for rank in range(size):
            settings = config(base)
            settings.parallel_config.tensor_parallel_size = size
            with patch.object(module, "get_tensor_model_parallel_rank", return_value=rank):
                with patch.object(module, "get_tp_group", return_value=SimpleNamespace(cpu_group=groups[0])):
                    producers.append(module.KVIOPDProducerWorker(settings, layouts(), "p"))
                with patch.object(module, "get_tp_group", return_value=SimpleNamespace(cpu_group=groups[1])):
                    consumers.append(module.KVIOPDConsumerWorker(settings, True, layouts()))
        try:
            _together(
                [lambda rank=rank: consumers[rank].register_kv_caches(destinations[rank]) for rank in range(size)]
            )
            _together([lambda rank=rank: producers[rank].register_kv_caches(sources[rank]) for rank in range(size)])
            assert [worker.side_channel_port for worker in consumers] == list(range(base, base + size))
            yield producers, consumers, sources, destinations
        finally:
            for worker in producers + consumers:
                worker.shutdown()


def _prepare(producers, consumers):
    _together([lambda worker=worker: worker.start_load_kv(d_metadata()) for worker in consumers])
    metadata = p_metadata(consumers[0])
    metadata.requests[P_ID].remote_tp_size = len(producers)
    _together([lambda worker=worker: worker.start_load_kv(metadata) for worker in producers])
    return metadata


def _send(producers, metadata, names=NAMES):
    for name in names:
        _together(
            [
                lambda worker=worker, name=name: worker.save_kv_layer(name, None, SimpleNamespace(), metadata)
                for worker in producers
            ]
        )


@pytest.mark.parametrize(
    "peers", [(packed, False, size) for size in (2, 4, 8) for packed in (False, True)], indirect=True
)
def test_tp_main_owner_and_rank_local_indexers_match_destinations(peers):
    producers, consumers, sources, destinations = peers
    metadata = _prepare(producers, consumers)
    _send(producers, metadata)
    assert _together([worker.get_finished for worker in consumers]) == [(set(), {D_ID})] * len(producers)
    assert _together([worker.get_finished for worker in consumers]) == [(set(), set())] * len(producers)
    for rank in range(len(producers)):
        p_audit, d_audit = producers[rank].audit_state(), consumers[rank].audit_state()
        assert p_audit["tp_rank"] == d_audit["tp_rank"] == rank
        assert p_audit["tp_size"] == d_audit["tp_size"] == len(producers)
        assert p_audit["destination_endpoint"] == consumers[rank].endpoint
        assert p_audit["component_hashes"] == d_audit["component_hashes"]
        assert any(key.endswith("/k") for key in p_audit["component_keys"]) == (rank == 0)
        for name in NAMES:
            for source, destination in zip(sources[rank][name + ".indexer"], destinations[rank][name + ".indexer"]):
                expected = source[[3, 6]].reshape(-1, source.shape[-1])[:TOKENS]
                actual = destination[[2, 5]].reshape(-1, destination.shape[-1])[:TOKENS]
                torch.testing.assert_close(actual, expected)
            for source, destination in zip(sources[0][name], destinations[rank][name]):
                expected = source[[6, 4]].reshape(-1, source.shape[-1])[:TOKENS]
                actual = destination[[1, 3]].reshape(-1, destination.shape[-1])[:TOKENS]
                torch.testing.assert_close(actual, expected)


def test_tp2_early_local_completion_waits_for_other_rank_and_retains_identity(peers):
    _, consumers, _, _ = peers
    consumers[1]._tp_pending_finished.add((D_ID, GENERATION))
    assert _together([worker.get_finished for worker in consumers]) == [(set(), set())] * 2
    assert consumers[1]._tp_pending_finished == {(D_ID, GENERATION)}
    consumers[0]._tp_pending_finished.add((D_ID, GENERATION))
    assert _together([worker.get_finished for worker in consumers]) == [(set(), {D_ID})] * 2


@pytest.mark.parametrize("peers", [(False, True), (True, True)], indirect=True, ids=["bf16", "packed-c8"])
def test_tp2_indexer_only_rank_finishes_early_but_waits_for_shared_main(peers):
    producers, consumers, _, _ = peers
    metadata = _prepare(producers, consumers)
    _send(producers, metadata, NAMES[:1])
    assert _together([worker.get_finished for worker in consumers]) == [(set(), set())] * 2
    rank_one = consumers[1]._requests[module.get_external_request_id(D_ID)]
    assert rank_one.reported and consumers[1]._tp_pending_finished == {(D_ID, GENERATION)}
    assert not consumers[0]._requests[module.get_external_request_id(D_ID)].reported
    # The follower has no rank-local indexer. Rank one still participates in
    # the send phase and cannot publish group readiness ahead of TP0's main.
    _send(producers, metadata, NAMES[1:])
    assert _together([worker.get_finished for worker in consumers]) == [(set(), {D_ID})] * 2


@pytest.mark.parametrize("phase", ["allocation", "timeout", "generation"])
def test_tp2_local_receive_errors_reach_every_rank_without_early_exit(peers, phase):
    _, consumers, _, _ = peers
    if phase == "allocation":
        consumers[1]._owners[(1, 2)] = "another-request"
        callbacks = [lambda worker=worker: worker.start_load_kv(d_metadata()) for worker in consumers]
    elif phase == "timeout":
        _together([lambda worker=worker: worker.start_load_kv(d_metadata()) for worker in consumers])
        consumers[1]._requests[next(iter(consumers[1]._requests))].deadline = time.monotonic() - 1
        callbacks = [worker.get_finished for worker in consumers]
    else:
        for rank, worker in enumerate(consumers):
            worker._tp_pending_finished.add((D_ID, GENERATION + str(rank)))
        callbacks = [worker.get_finished for worker in consumers]
    _together(callbacks, failed=True)
    assert all(worker._failure is not None for worker in consumers)
    _together([worker.get_finished for worker in consumers], failed=True)


def test_tp2_single_rank_send_failure_is_exchanged_before_next_layer(peers):
    producers, consumers, _, _ = peers
    metadata = _prepare(producers, consumers)
    with patch.object(producers[1], "_send_layer", side_effect=RuntimeError("rank-one TCP failure")):
        _together(
            [
                lambda worker=worker: worker.save_kv_layer(NAMES[0], None, SimpleNamespace(), metadata)
                for worker in producers
            ],
            failed=True,
        )
    assert all(worker._failure is not None for worker in producers)
    _together([lambda worker=worker: worker.wait_for_layer_send(0) for worker in producers], failed=True)


def test_tp2_cancellation_is_group_terminal_and_rejects_cross_rank_frames(peers):
    producers, consumers, _, _ = peers
    metadata = _prepare(producers, consumers)
    _send(producers, metadata, NAMES[:1])
    _together(
        [
            lambda worker=worker: worker.start_load_kv(SimpleNamespace(finished_req_ids={D_ID}, requests=[]))
            for worker in consumers
        ]
    )
    _send(producers, metadata, NAMES[1:])
    assert _together([worker.get_finished for worker in consumers]) == [(set(), {D_ID})] * 2
    assert all(worker.audit_state()["owned_blocks"] == 0 for worker in consumers)
    assert all(worker.audit_state()["cancelled"] == 1 for worker in producers)
    header = producers[0]._header("open", "cancelled", GENERATION, producers[0].session)
    header["layout_fingerprint"] = consumers[1].layout_fingerprint
    with pytest.raises(ValueError, match="TP rank"):
        consumers[1]._handle(header, b"")
    _together([lambda worker=worker: worker.get_finished({P_ID}) for worker in producers])
    replacement = GENERATION + "-replacement"
    _together([lambda worker=worker: worker.start_load_kv(d_metadata(replacement)) for worker in consumers])
    metadata.requests[P_ID].kvio_generation = replacement
    _together([lambda worker=worker: worker.start_load_kv(metadata) for worker in producers])
    _send(producers, metadata)
    assert _together([worker.get_finished for worker in consumers]) == [(set(), {D_ID})] * 2
    before = consumers[0]._components[("0", "k")].tensor.clone()
    old = producers[0]._header("data", module.get_external_request_id(P_ID), GENERATION, consumers[0].session, "0", "k")
    old["producer_session"] = producers[0].session
    assert consumers[0]._handle(old, b"stale-generation-bytes")["cancelled"]
    torch.testing.assert_close(consumers[0]._components[("0", "k")].tensor, before)


def test_tp2_metadata_cannot_route_one_rank_to_an_asymmetric_peer(peers):
    producers, consumers, _, _ = peers
    metadata = p_metadata(consumers[0])
    metadata.requests[P_ID].remote_tp_size = 2
    bad = copy.deepcopy(metadata)
    bad.requests[P_ID].remote_tp_size = 1
    _together(
        [
            lambda: producers[0].start_load_kv(metadata),
            lambda: producers[1].start_load_kv(bad),
        ],
        failed=True,
    )
    assert all(worker._failure is not None for worker in producers)


@pytest.mark.parametrize("size", [2, 4, 8])
def test_tp_endpoint_uses_global_dp_rank_and_local_tp_rank(size):
    settings = config(19000)
    settings.parallel_config.tensor_parallel_size = size
    settings.parallel_config.data_parallel_rank = 3
    settings.parallel_config.data_parallel_rank_local = 0
    with (
        patch.object(module, "get_tensor_model_parallel_rank", return_value=size - 1),
        patch.object(module, "get_tp_group", return_value=SimpleNamespace(cpu_group=object())),
    ):
        worker = module.KVIOPDConsumerWorker(settings, True, layouts())
    assert worker.side_channel_port == 19000 + 3 * size + size - 1


@pytest.mark.parametrize("size", [2, 4, 8])
@pytest.mark.parametrize("owner", [False, True])
def test_tp_full_consumer_is_accepted_and_producer_stays_eager(size, owner):
    rank = 0 if owner else size - 1
    settings = config(0)
    settings.parallel_config.tensor_parallel_size = size
    settings.model_config.enforce_eager = False
    with (
        patch.object(module, "get_tensor_model_parallel_rank", return_value=rank),
        patch.object(module, "get_tp_group", return_value=SimpleNamespace(cpu_group=object())),
        patch.object(
            module.torch.distributed, "all_gather_object", side_effect=AssertionError("constructor collective")
        ),
    ):
        consumer = module.KVIOPDConsumerWorker(settings, True, layouts())
        assert consumer.tp_rank == rank and consumer.tp_size == size
        with pytest.raises(ValueError, match="producer currently requires eager"):
            module.KVIOPDProducerWorker(settings, layouts(), "p")


def test_cpu_component_copy_does_not_use_the_indexer_npu_stream():
    worker = object.__new__(module.KVIOPDConsumerWorker)
    worker._device = torch.device("npu:1")
    destination = torch.zeros(4, dtype=torch.uint8)
    with patch.object(worker, "_receiver_stream", side_effect=AssertionError("CPU main must not use NPU stream")):
        assert worker._copy(destination, bytes([1, 2, 3, 4]), object()) == bytes([1, 2, 3, 4])
    assert destination.tolist() == [1, 2, 3, 4]


@pytest.mark.parametrize("include_main", [False, True])
def test_component_registry_allows_shared_cpu_main_and_one_local_npu(include_main):
    caches = cache_map()
    main = {name: caches[name] for name in NAMES}

    def component(tensor, group, *args):
        return SimpleNamespace(tensor=SimpleNamespace(device=torch.device("cpu" if group == 0 else "npu:1")))

    with patch.object(module._Component, "create", side_effect=component):
        components = module._components(main, caches, layouts(), include_main=include_main)
    assert any(name == "k" for _, name in components) == include_main
    assert {entry.tensor.device.type for entry in components.values()} == ({"cpu", "npu"} if include_main else {"npu"})


def test_component_registry_rejects_two_distinct_indexer_npu_devices():
    caches = cache_map()
    first = caches[NAMES[0] + ".indexer"][0]

    def component(tensor, group, *args):
        device = "cpu" if group == 0 else "npu:0" if tensor is first else "npu:1"
        return SimpleNamespace(tensor=SimpleNamespace(device=torch.device(device)))

    with (
        patch.object(module._Component, "create", side_effect=component),
        pytest.raises(ValueError, match="at most one local NPU"),
    ):
        module._components({name: caches[name] for name in NAMES}, caches, layouts())


@pytest.mark.parametrize("change", [{"tp_rank": 0}, {"tp_size": 1}, {"tp_rank": True}, {"tp_rank": None}])
def test_optional_tp_ack_identity_cannot_change_rank_or_size(change):
    header = dict(
        version=1,
        session="session",
        request_id="request",
        generation="generation",
        layer="0",
        component="indexer",
        seq=0,
        tp_size=2,
        tp_rank=1,
    )
    reply = make_reply(header)
    validate_reply(header, reply)
    reply.update(change)
    with pytest.raises(ProtocolError):
        validate_reply(header, reply)


@pytest.mark.parametrize("identity", [{"tp_rank": 1}, {"tp_size": 2}, {"tp_rank": 2, "tp_size": 2}])
def test_optional_tp_identity_requires_both_bounded_integer_fields(identity):
    header = dict(version=1, session="s", request_id="r", generation="g", layer="", component="", seq=0, **identity)
    with pytest.raises(ProtocolError):
        validate_header(header)


@pytest.fixture
def shutdown_worker():
    settings = config(0)
    settings.parallel_config.tensor_parallel_size = 2
    with (
        patch.object(module, "get_tensor_model_parallel_rank", return_value=0),
        patch.object(module, "get_tp_group", return_value=SimpleNamespace(cpu_group=object())),
        patch.object(module.torch.distributed, "all_gather_object", side_effect=AssertionError("shutdown collective")),
    ):
        worker = module.KVIOPDConsumerWorker(settings, True, layouts())
        worker._components = {("0", "k"): object()}
        yield worker


def test_tp2_shutdown_stops_receiver_before_releasing_views_and_closes_once(shutdown_worker):
    worker = shutdown_worker
    events = []

    def stop():
        assert worker._closed
        assert worker._components
        events.append("stop")

    def close():
        assert not worker._components
        assert events == ["stop"]
        events.append("close")

    worker._receiver = SimpleNamespace(stop=Mock(side_effect=stop))
    worker.offload_manager = SimpleNamespace(close_storage_backend=Mock(side_effect=close))
    worker.shutdown()
    # Receiver.stop is itself idempotent; backend cleanup must execute only once.
    worker._receiver.stop.side_effect = None
    worker.shutdown()
    worker.offload_manager.close_storage_backend.assert_called_once_with()
    assert events == ["stop", "close"]


def test_tp2_shutdown_propagates_backend_failure_and_allows_retry(shutdown_worker):
    worker = shutdown_worker
    worker._receiver = SimpleNamespace(stop=Mock())
    close = Mock(side_effect=[BufferError("borrowed mapping view"), None])
    worker.offload_manager = SimpleNamespace(close_storage_backend=close)
    with pytest.raises(BufferError, match="borrowed mapping view"):
        worker.shutdown()
    assert not worker._backend_closed
    worker.shutdown()
    assert worker._backend_closed
    assert close.call_count == 2


def test_tp2_shutdown_preserves_mapping_when_receiver_cannot_stop(shutdown_worker):
    worker = shutdown_worker
    worker._receiver = SimpleNamespace(stop=Mock(side_effect=[RuntimeError("receiver still copying"), None]))
    worker.offload_manager = SimpleNamespace(close_storage_backend=Mock())
    with pytest.raises(RuntimeError, match="receiver still copying"):
        worker.shutdown()
    assert worker._components
    worker.offload_manager.close_storage_backend.assert_not_called()
    worker.shutdown()
    assert not worker._components
    worker.offload_manager.close_storage_backend.assert_called_once_with()


@pytest.mark.parametrize("manager", [None, SimpleNamespace()])
def test_tp2_shutdown_before_backend_registration_is_safe(shutdown_worker, manager):
    if manager is not None:
        shutdown_worker.offload_manager = manager
    shutdown_worker.shutdown()
    shutdown_worker.shutdown()
    assert shutdown_worker._backend_closed


def test_tp1_shutdown_retains_existing_backend_ownership(shutdown_worker):
    worker = shutdown_worker
    worker.tp_size = 1
    worker._receiver = SimpleNamespace(stop=Mock())
    worker.offload_manager = SimpleNamespace(close_storage_backend=Mock())
    worker.shutdown()
    worker._receiver.stop.assert_called_once_with()
    assert worker._components
    worker.offload_manager.close_storage_backend.assert_not_called()
