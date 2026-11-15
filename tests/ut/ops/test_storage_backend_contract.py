# SPDX-License-Identifier: Apache-2.0
"""Execute real storage adapters with fake streams, without a device runtime."""

import ast
from contextlib import contextmanager
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tests.ut.ops.storage_backend_test_utils import load_backends


class Tensor:
    device = torch.device("cpu")

    def __init__(self, name, calls):
        self.name, self.calls = name, calls

    def record_stream(self, stream):
        self.calls.append(("keep", self.name, stream.name))


@pytest.fixture
def environment(monkeypatch):
    calls = []

    class Stream:
        def __init__(self, name="transfer"):
            self.name = name

        def record_event(self):
            calls.append(("record", self.name))
            return self.name + "-done"

        def wait_event(self, event):
            calls.append(("wait", self.name, event))

        def synchronize(self):
            calls.append(("drain", self.name))

    producer, transfer = Stream("producer"), Stream("transfer")
    state = SimpleNamespace(current=producer)

    @contextmanager
    def use(stream):
        before, state.current = state.current, stream
        try:
            yield
        finally:
            state.current = before

    npu = SimpleNamespace(
        Stream=Stream,
        current_stream=lambda: state.current,
        stream=use,
        is_current_stream_capturing=lambda: False,
    )
    exports = load_backends(monkeypatch, npu)
    m = SimpleNamespace(
        topk_buffers_k=[Tensor("K", calls)],
        topk_buffers_v=[Tensor("V", calls)],
        max_num_topk_rows=4,
        lookup_backend="turbo_lookup",
        kvio_stream=transfer,
        block_size=128,
        tp_size=1,
        _get_offload_layer_id=lambda _: 0,
    )
    ready = Tensor("ready", calls)

    def gather(*args, **kw):
        assert state.current is producer
        calls.append(("gather",))
        return kw["consumer_plan"]

    m.native_storage = SimpleNamespace(
        gather=gather, check_step=lambda: calls.append(("check",)), close=lambda **kw: calls.append(("close",))
    )
    plan = SimpleNamespace(
        topk=Tensor("topk", calls),
        block_table=Tensor("table", calls),
        miss_ranks=Tensor("ranks", calls),
        common_inputs=SimpleNamespace(
            stable_prefix_lens=Tensor("prefix", calls), full_kv_block_table=Tensor("host_table", calls)
        ),
    )
    return exports, m, plan, ready, calls, producer, transfer


@pytest.mark.parametrize("purpose", ["demand", "hidden_state", "indexshare"])
def test_gather_returns_device_dependency_without_waiting_producer(environment, purpose):
    e, m, plan, ready, calls, producer, _ = environment
    backend = e["UrmaKVBackend"].from_manager(m)
    result = backend.gather_async(plan, "layer", Tensor("member", calls), ready, purpose=purpose)
    assert result.ready_plan is ready
    assert not any("transfer" in call for call in calls)
    assert not any(c[:2] == ("wait", "producer") for c in calls)
    assert {c[1] for c in calls if c[0] == "keep"} >= {"topk", "ranks", "ready", "member", "table"}
    assert result.wait_on(producer) is ready
    assert calls[-1] == ("wait", "producer", "producer-done")


def test_mapped_storage_retains_auxiliary_stream_dependency(environment):
    e, m, _, ready, calls, producer, _ = environment
    backend = e["MemFabricMappedBackend"](m)
    result = e["submit_storage"](backend, lambda: ready, (ready,))
    assert calls[:2] == [("record", "producer"), ("wait", "transfer", "producer-done")]
    result.wait_on(producer)
    assert calls[-1] == ("wait", "producer", "transfer-done")


def test_failed_submission_joins_before_workspace_can_be_reused(environment):
    e, m, plan, ready, calls, _, _ = environment

    def fail(*args, **kwargs):
        raise RuntimeError("partly submitted")

    m.native_storage.gather = fail
    backend = e["UrmaKVBackend"].from_manager(m)
    with pytest.raises(RuntimeError, match="partly submitted"):
        backend.gather_async(plan, "layer", Tensor("member", calls), ready)
    assert calls[-1] == ("wait", "producer", "producer-done")


def test_private_ready_is_required(environment):
    e, m, plan, _, _, _, _ = environment
    with pytest.raises(ValueError, match="private"):
        e["UrmaKVBackend"].from_manager(m).gather_async(plan, "layer", None, None)


def test_model_close_delegates_drain_and_unregister_to_runtime(environment):
    e, m, _, _, calls, _, _ = environment
    e["UrmaKVBackend"].from_manager(m).close()
    assert calls == [("close",)]


def test_put_keeps_sampling_and_dirty_policy_above_transport(environment):
    e, m, _, _, calls, producer, _ = environment
    for name in ("tags", "valid", "dirty", "request_pools", "host_blocks", "confirmed"):
        setattr(m, "tail_" + name, object())
    args = []
    m.native_storage.writeback_completed_blocks = lambda *a: args.append(a)
    backend = e["UrmaKVBackend"].from_manager(m)
    sampled = Tensor("sampled", calls)
    result = backend.put_blocks_async(SimpleNamespace(num_decodes=2), sampled)
    result.wait_on(producer)
    assert args == [
        (
            m.tail_tags,
            m.tail_valid,
            m.tail_dirty,
            m.tail_request_pools,
            m.tail_host_blocks,
            m.tail_confirmed,
            sampled,
            2,
            128,
        )
    ]
    assert calls[-1] == ("wait", "producer", "producer-done")


@pytest.mark.parametrize("rank", [0, 1])
def test_tp_only_owner_submits_put_and_commit_is_deferred(environment, rank):
    e, m, _, _, calls, _, _ = environment
    m.tp_size, m.tp_rank = 2, rank
    for name in ("tags", "valid", "dirty", "request_pools", "host_blocks", "confirmed"):
        setattr(m, "tail_" + name, object())
    submitted, committed, validated = [], [], []
    m.native_storage.submit_writeback = lambda *a, **kw: submitted.append(kw)
    m.native_storage.validate_writeback = lambda *a: validated.append(a)
    m.native_storage.finalize_writeback = lambda *a, **kw: committed.append(kw)
    backend = e["UrmaKVBackend"].from_manager(m)
    backend.put_blocks_async(SimpleNamespace(num_decodes=1), None)
    assert submitted == [dict(write=rank == 0)] and len(validated) == 1
    assert not committed
    assert backend.commit_blocks()
    assert not backend.commit_blocks()
    assert committed == [dict(record_io=rank == 0)]


def test_close_is_idempotent_and_rejects_new_submission(environment):
    e, m, _, _, calls, _, _ = environment
    backend = e["UrmaKVBackend"].from_manager(m)
    backend.close()
    backend.close()
    assert calls == [("close",)]
    with pytest.raises(RuntimeError, match="closed"):
        backend.put_blocks_async(SimpleNamespace(num_decodes=0), None)


def test_close_failure_can_retry_native_resource_release(environment):
    e, m, _, _, calls, _, _ = environment
    backend = e["UrmaKVBackend"].from_manager(m)

    def fail(**kwargs):
        raise RuntimeError("unregister incomplete")

    m.native_storage.close = fail
    with pytest.raises(RuntimeError, match="unregister incomplete"):
        backend.close()
    assert not backend._closed
    m.native_storage.close = lambda **kwargs: calls.append(("retry-close",))
    backend.close()
    assert backend._closed and calls[-1] == ("retry-close",)


def test_mapped_peer_error_uses_returned_collective_tensor(environment):
    e, m, _, _, _, _, _ = environment
    m.tp_size = 2
    # GroupCoordinator can return separate reduced storage.
    m.tp_group = SimpleNamespace(all_reduce=lambda value: torch.tensor([-53], dtype=torch.int32))
    backend = e["MemFabricMappedBackend"](m)
    backend._has_gather = True
    with (
        patch.object(torch, "npu", SimpleNamespace(is_current_stream_capturing=lambda: False), create=True),
        pytest.raises(RuntimeError, match="poisoned"),
    ):
        backend.check_step()
    assert backend.error_latch.item() == -53


def test_native_tp_peer_failure_poisoned_before_dirty_publication(environment):
    e, m, _, _, _, _, _ = environment
    m.tp_size, m.tp_rank = 2, 0
    m.tp_group = SimpleNamespace(cpu_group="cpu-status-group")
    m.native_storage.error_code = lambda: 0
    poisoned = []
    m.native_storage.publish_group_error = poisoned.append

    def exchange(values, local, group):
        assert local == (0, None) and group == "cpu-status-group"
        values[:] = [local, (-53, "peer generation changed")]

    backend = e["UrmaKVBackend"].from_manager(m)
    with (
        patch.object(torch.distributed, "all_gather_object", side_effect=exchange),
        pytest.raises(RuntimeError, match="TP2 failed"),
    ):
        backend.check_step()
    assert poisoned == [-53]


def test_prefill_step_does_not_commit_stale_tail_descriptors(environment):
    e, m, _, _, _, _, _ = environment
    m.tp_size = 2
    backend = e["UrmaKVBackend"].from_manager(m)
    backend.put_blocks_async(SimpleNamespace(num_decodes=0), None)
    assert not backend.commit_blocks()


@pytest.mark.parametrize("native", [False, True])
def test_factory_returns_exactly_one_concrete_backend(environment, native):
    e, manager, _, _, _, _, _ = environment
    storage = manager.native_storage
    if not native:
        manager.native_storage = None
    backend = e["create_backend"](manager)
    expected = e["UrmaKVBackend"] if native else e["MemFabricMappedBackend"]
    assert type(backend) is expected
    assert not hasattr(backend, "ready_plan")
    if native:
        assert backend.model_storage is storage
        assert backend.runtime is None  # Model policy does not masquerade as a runtime.
        assert backend.binding is None  # Native model registration was adopted, not repeated.


def test_model_binding_rejects_descriptor_reinitialization(environment):
    e, manager, _, _, _, _, _ = environment
    backend = e["UrmaKVBackend"].from_manager(manager)
    with pytest.raises(RuntimeError, match="immutable"):
        backend.initialize(None, ())
    assert backend.runtime is None
    assert not hasattr(e["UbcRuntimeAdapter"], "from_model_storage")


def test_mapped_close_drains_and_rejects_submissions(environment):
    e, manager, _, _, calls, _, _ = environment
    backend = e["MemFabricMappedBackend"](manager)
    backend.close()
    backend.close()
    assert calls == [("drain", "transfer")]
    with pytest.raises(RuntimeError, match="closed"):
        backend.put_blocks_async(SimpleNamespace(num_decodes=0), None)


def test_failed_close_blocks_io_until_cleanup_retried(environment):
    e, manager, _, _, _, _, _ = environment
    backend = e["UrmaKVBackend"].from_manager(manager)

    def fail(**kwargs):
        raise RuntimeError("unregister incomplete")

    manager.native_storage.close = fail
    with pytest.raises(RuntimeError, match="unregister incomplete"):
        backend.close()
    with pytest.raises(RuntimeError, match="closing"):
        backend.put_blocks_async(SimpleNamespace(num_decodes=0), None)
    with pytest.raises(RuntimeError, match="closing"):
        backend.prepare_tail_pages("layer", None)
    manager.native_storage.close = lambda **kwargs: None
    backend.close()
    assert backend._closed


@pytest.mark.parametrize("native", [False, True])
def test_capture_rejects_creation_and_close_without_poisoning(environment, monkeypatch, native):
    e, manager, _, _, calls, _, _ = environment
    if not native:
        manager.native_storage = None
    backend = e["create_backend"](manager)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="before Graph capture"):
        e["create_backend"](manager)
    with pytest.raises(RuntimeError, match="capture"):
        backend.close()
    assert not backend._closed and not backend._closing
    assert not calls
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False)
    backend.close()
    assert backend._closed


def bind_manager_method(manager, name):
    path = (
        Path(__file__).resolve().parents[3]
        / "vllm_ascend/distributed/kv_transfer/sparse_kv_offload/sparse_kv_offload_manager.py"
    )
    tree = ast.parse(path.read_text())
    owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SparseKVOffloadManager")
    method = next(n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == name)
    constants = [
        n
        for n in tree.body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id in ("_COMPACT_READY_WIDTH", "_FULL_READY_WIDTH") for t in n.targets)
    ]
    namespace = {"torch": torch, "__package__": "storage_backend_contract"}
    exec(compile(ast.Module(body=[*constants, method], type_ignores=[]), str(path), "exec"), namespace)
    return MethodType(namespace[name], manager)


@pytest.mark.parametrize("lookup,width", [("turbo_lookup", 2096), ("fused_lookup_update", 16400)])
def test_manager_owns_one_stable_workspace_and_backend(environment, monkeypatch, lookup, width):
    e, manager, _, _, _, _, _ = environment
    manager.lookup_backend = lookup
    get = bind_manager_method(manager, "_get_storage_backend")
    backend = get()
    ready = manager.storage_ready_plan
    assert type(backend) is e["UrmaKVBackend"]
    assert ready.shape == (4, 1, width) and ready.dtype == torch.int16
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: True)
    assert get() is backend and manager.storage_ready_plan is ready


def test_manager_capture_cannot_allocate_lazy_workspace(environment, monkeypatch):
    _, manager, _, _, _, _, _ = environment
    get = bind_manager_method(manager, "_get_storage_backend")
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="before Graph capture"):
        get()
    assert not hasattr(manager, "storage_ready_plan")
    assert not hasattr(manager, "storage_backend")


def test_manager_keeps_borrowed_views_until_successful_close(environment):
    e, manager, _, _, _, _, _ = environment
    manager.storage_backend = e["create_backend"](manager)
    manager.k_caches_cpu, manager.v_caches_cpu = [object()], [object()]
    close = bind_manager_method(manager, "close_storage_backend")

    def fail(**kwargs):
        raise RuntimeError("drain failed")

    manager.native_storage.close = fail
    with pytest.raises(RuntimeError, match="drain failed"):
        close()
    assert manager.k_caches_cpu and manager.v_caches_cpu
    manager.native_storage.close = lambda **kwargs: None
    close()
    assert not manager.k_caches_cpu and not manager.v_caches_cpu


def test_mapped_failed_drain_blocks_tail_and_can_retry(environment, monkeypatch):
    e, manager, _, _, _, _, stream = environment
    backend = e["MemFabricMappedBackend"](manager)

    def fail():
        raise RuntimeError("drain failed")

    monkeypatch.setattr(stream, "synchronize", fail)
    with pytest.raises(RuntimeError, match="drain failed"):
        backend.close()
    with pytest.raises(RuntimeError, match="closing"):
        backend.prepare_tail_pages("layer", None)
    with pytest.raises(RuntimeError, match="closing"):
        backend.put_blocks(None, None)
    monkeypatch.setattr(stream, "synchronize", lambda: None)
    backend.close()
    assert backend._closed
