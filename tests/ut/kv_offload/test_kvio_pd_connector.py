# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Backend isolation and allocation identities for online KVIO P/D."""

import builtins
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1, KVConnectorRole

from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h import connector as connector_module
from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.protocol import SfaPDProducerMetadata
from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.scheduler import SFAPDRD2HScheduler

_PACKAGE = "vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h"


def config(producer=False, backend="kvio"):
    return SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_role="kv_producer" if producer else "kv_consumer",
            is_kv_producer=producer,
            is_kv_consumer=not producer,
            kv_connector_extra_config={"transfer_backend": backend, "kvio_mock": True},
            engine_id="test-engine",
            kv_port=19800,
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            data_parallel_rank=0,
            data_parallel_size=1,
        ),
        model_config=SimpleNamespace(enforce_eager=True),
    )


def offload(producer=False, backend="kvio"):
    return SimpleNamespace(enabled=not producer, transfer_backend=backend, kvio_mock=True)


@pytest.mark.parametrize("producer", [False, True])
@pytest.mark.parametrize("backend", ["kvio", "memfabric"])
def test_worker_selection_imports_only_the_selected_data_plane(producer, backend):
    vc = config(producer, backend)
    workers = ModuleType(_PACKAGE + (".kvio_pd_worker" if backend == "kvio" else ".worker"))
    producer_class, consumer_class = Mock(), Mock()
    prefix = "KVIOPD" if backend == "kvio" else "SFAPDRD2H"
    setattr(workers, prefix + "ProducerWorker", producer_class)
    setattr(workers, prefix + "ConsumerWorker", consumer_class)
    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if backend == "kvio" and (name == _PACKAGE + ".worker" or "memfabric" in name):
            raise AssertionError(f"KVIO imported {name}")
        return real_import(name, *args, **kwargs)

    with (
        patch.dict(sys.modules, {workers.__name__: workers}),
        patch.object(builtins, "__import__", guarded_import),
        patch.object(KVConnectorBase_V1, "__init__", return_value=None),
        patch("vllm_ascend.ascend_config.init_ascend_config"),
        patch(
            "vllm_ascend.ascend_config.get_ascend_config",
            return_value=SimpleNamespace(sparse_kv_offload_config=offload(producer, backend)),
        ),
    ):
        connector = connector_module.SfaRemoteD2HConnector(vc, KVConnectorRole.WORKER, object())
    selected, unused = (producer_class, consumer_class) if producer else (consumer_class, producer_class)
    assert connector.connector_worker is selected.return_value
    selected.assert_called_once()
    unused.assert_not_called()


@pytest.mark.parametrize("producer", [False, True])
def test_kvio_scheduler_does_not_load_either_worker(producer):
    vc = config(producer)
    target = "SFAPDRD2HProducerScheduler" if producer else "SFAPDRD2HScheduler"
    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name in (_PACKAGE + ".worker", _PACKAGE + ".kvio_pd_worker"):
            raise AssertionError(f"Scheduler imported {name}")
        return real_import(name, *args, **kwargs)

    with (
        patch.object(builtins, "__import__", guarded_import),
        patch.object(KVConnectorBase_V1, "__init__", return_value=None),
        patch("vllm_ascend.ascend_config.init_ascend_config"),
        patch(
            "vllm_ascend.ascend_config.get_ascend_config",
            return_value=SimpleNamespace(sparse_kv_offload_config=offload(producer)),
        ),
        patch.object(connector_module, target) as scheduler,
    ):
        connector = connector_module.SfaRemoteD2HConnector(vc, KVConnectorRole.SCHEDULER, object())
    assert connector.connector_scheduler is scheduler.return_value
    assert connector.connector_worker is None


@pytest.mark.parametrize("backend", ["kvio", "memfabric"])
def test_producer_request_cleanup_preserves_the_memfabric_call_signature(backend):
    connector = object.__new__(connector_module.SfaRemoteD2HConnector)
    connector.is_consumer = False
    connector.transfer_backend = backend
    connector.connector_worker = Mock()
    finished = {"request-id"}
    connector.get_finished(finished)
    if backend == "kvio":
        connector.connector_worker.get_finished.assert_called_once_with(finished)
    else:
        connector.connector_worker.get_finished.assert_called_once_with()


@pytest.mark.parametrize(
    "dimension",
    ["pipeline_parallel_size", "prefill_context_parallel_size", "decode_context_parallel_size"],
)
def test_kvio_rejects_unimplemented_parallel_layouts(dimension):
    vc = config()
    setattr(vc.parallel_config, dimension, 2)
    connector = object.__new__(connector_module.SfaRemoteD2HConnector)
    connector.is_producer, connector.is_consumer, connector.use_layerwise = False, True, True
    with pytest.raises(ValueError, match="PP=PCP=DCP=1"):
        connector._validate_kvio_config(vc, offload())


@pytest.mark.parametrize("producer", [False, True])
@pytest.mark.parametrize("tp", [2, 4, 8])
def test_kvio_allows_symmetric_tp_eager_without_prefetch_or_mtp(producer, tp):
    vc = config(producer)
    vc.parallel_config.tensor_parallel_size = tp
    connector = object.__new__(connector_module.SfaRemoteD2HConnector)
    connector.is_producer, connector.is_consumer, connector.use_layerwise = producer, not producer, True
    connector._validate_kvio_config(vc, offload(producer))


@pytest.mark.parametrize("enforce_eager", [True, False], ids=["eager", "full"])
@pytest.mark.parametrize("tp", [2, 4, 8])
@pytest.mark.parametrize("feature", ["tp16", "mtp"])
def test_kvio_tp_rejects_features_outside_the_supported_scope(feature, enforce_eager, tp):
    vc = config()
    vc.parallel_config.tensor_parallel_size = tp
    vc.model_config.enforce_eager = enforce_eager
    options = offload()
    if feature == "tp16":
        vc.parallel_config.tensor_parallel_size = 16
    else:
        vc.speculative_config = SimpleNamespace(num_speculative_tokens=3)
    connector = object.__new__(connector_module.SfaRemoteD2HConnector)
    connector.is_producer, connector.is_consumer, connector.use_layerwise = False, True, True
    with pytest.raises(ValueError, match="symmetric TP1, TP2, TP4 or TP8|MTP"):
        connector._validate_kvio_config(vc, options)


@pytest.mark.parametrize("hidden,followers", [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize("enforce_eager", [True, False], ids=["eager", "full"])
@pytest.mark.parametrize("tp", [2, 4, 8])
def test_kvio_consumer_accepts_independent_and_combined_tp_prefetch(hidden, followers, enforce_eager, tp):
    vc = config()
    vc.parallel_config.tensor_parallel_size = tp
    vc.model_config.enforce_eager = enforce_eager
    options = offload()
    options.enable_prefetch_with_hidden_states = hidden
    options.prefetch_indexshare_kv = followers
    connector = object.__new__(connector_module.SfaRemoteD2HConnector)
    connector.is_producer, connector.is_consumer, connector.use_layerwise = False, True, True
    connector._validate_kvio_config(vc, options)


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
def test_kvio_consumer_accepts_full_graph(tp):
    vc = config()
    vc.parallel_config.tensor_parallel_size = tp
    vc.model_config.enforce_eager = False
    connector = object.__new__(connector_module.SfaRemoteD2HConnector)
    connector.is_producer, connector.is_consumer, connector.use_layerwise = False, True, True
    connector._validate_kvio_config(vc, offload())


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
def test_kvio_rejects_real_transport_graph_producer_and_mismatched_consumer(tp):
    connector = object.__new__(connector_module.SfaRemoteD2HConnector)
    connector.is_producer, connector.is_consumer, connector.use_layerwise = True, False, True
    vc = config(True)
    vc.parallel_config.tensor_parallel_size = tp
    vc.kv_transfer_config.kv_connector_extra_config["kvio_mock"] = False
    with pytest.raises(ValueError, match="kvio_mock=true"):
        connector._validate_kvio_config(vc, offload(True))
    vc.kv_transfer_config.kv_connector_extra_config["kvio_mock"] = True
    vc.model_config.enforce_eager = False
    with pytest.raises(ValueError, match="enforce_eager=true"):
        connector._validate_kvio_config(vc, offload(True))
    connector.is_producer, connector.is_consumer = False, True
    with pytest.raises(ValueError, match="both select KVIO"):
        connector._validate_kvio_config(config(), offload(backend="memfabric"))


@pytest.mark.parametrize("both_roles", [False, True])
def test_kvio_requires_a_dedicated_pd_role(both_roles):
    connector = object.__new__(connector_module.SfaRemoteD2HConnector)
    connector.is_producer = connector.is_consumer = both_roles
    with pytest.raises(ValueError, match="dedicated producer or consumer"):
        connector._validate_kvio_config(config(), offload())


def test_kvio_rejects_async_scheduling():
    connector = object.__new__(connector_module.SfaRemoteD2HConnector)
    connector.is_producer, connector.is_consumer, connector.use_layerwise = False, True, True
    vc = config()
    vc.scheduler_config = SimpleNamespace(async_scheduling=True)
    with pytest.raises(ValueError, match="async_scheduling=false"):
        connector._validate_kvio_config(vc, offload())


@pytest.mark.parametrize("connector_backend,sparse_backend", [("memfabric", "kvio"), ("kvio", "memfabric")])
def test_consumer_backends_must_match_in_both_directions(connector_backend, sparse_backend):
    with (
        patch.object(KVConnectorBase_V1, "__init__", return_value=None),
        patch("vllm_ascend.ascend_config.init_ascend_config"),
        patch(
            "vllm_ascend.ascend_config.get_ascend_config",
            return_value=SimpleNamespace(sparse_kv_offload_config=offload(backend=sparse_backend)),
        ),
        pytest.raises(ValueError, match="backends must match"),
    ):
        connector_module.SfaRemoteD2HConnector(config(backend=connector_backend), KVConnectorRole.WORKER, object())


@pytest.fixture
def scheduler():
    cache = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(layer_names=["model.layers.0.self_attn"], kv_cache_spec=SimpleNamespace(block_size=4))
        ]
    )
    with patch(_PACKAGE + ".scheduler.get_ip", return_value="127.0.0.1"):
        result = SFAPDRD2HScheduler(config(), True, cache)
    result._submit_metaserver_request = Mock()
    yield result
    result.shutdown()


def allocate(scheduler, request_id="request-0"):
    request = SimpleNamespace(
        request_id=request_id,
        prompt_token_ids=list(range(8)),
        num_computed_tokens=0,
        kv_transfer_params={"do_remote_prefill": True, "metaserver": "http://unused"},
    )
    scheduler.update_state_after_alloc(request, SimpleNamespace(get_block_ids=lambda: ([2, 3],)), 8)
    message = scheduler._submit_metaserver_request.call_args.kwargs["message"]
    meta = scheduler.build_connector_meta(SimpleNamespace(finished_req_ids=set()))
    return request, message, meta.requests[0]


def test_scheduler_passes_same_generation_to_both_roles_and_reallocates_it(scheduler):
    request, rendezvous, destination = allocate(scheduler)
    generation = rendezvous["kvio_generation"]
    assert generation and destination.kvio_generation == generation
    assert destination.num_tokens == 8
    producer = SfaPDProducerMetadata()
    producer.add_new_req("request-0", [[5, 6]], rendezvous, prompt_len=8)
    assert producer.requests["request-0"].kvio_generation == generation
    scheduler.request_finished_all_groups(request, ([2, 3],))
    assert request.request_id not in scheduler._kvio_allocations
    _, replacement, _ = allocate(scheduler)
    assert replacement["kvio_generation"] != generation


def test_cancellation_ids_reach_the_worker_even_without_new_requests(scheduler):
    meta = scheduler.build_connector_meta(SimpleNamespace(finished_req_ids={"cancelled-request"}))
    assert meta.finished_req_ids == {"cancelled-request"}
    assert meta.requests == []
