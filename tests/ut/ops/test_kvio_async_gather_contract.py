# SPDX-License-Identifier: Apache-2.0
"""Actual manager submission preserves native single-stream completion ordering."""

import ast
from contextlib import contextmanager
from pathlib import Path
from types import MethodType, SimpleNamespace

import pytest
import torch

from tests.ut.ops.storage_backend_test_utils import load_backends


class Tensor:
    device = torch.device("cpu")

    def __init__(self, name, calls):
        self.name, self.calls = name, calls

    def record_stream(self, stream):
        self.calls.append(("lifetime", self.name, stream.name))


def manager(monkeypatch, fail=False):
    calls = []

    def make_stream(name):
        return SimpleNamespace(
            name=name,
            record_event=lambda: calls.append(("record", name)) or name,
            wait_event=lambda event: calls.append(("wait", name, event)),
        )

    producer, comm = make_stream("producer"), make_stream("comm")
    state = SimpleNamespace(current=producer)

    @contextmanager
    def use_stream(stream):
        previous, state.current = state.current, stream
        try:
            yield
        finally:
            state.current = previous

    npu = SimpleNamespace(current_stream=lambda: state.current, stream=use_stream)
    source = (
        Path(__file__).resolve().parents[3]
        / "vllm_ascend/distributed/kv_transfer/sparse_kv_offload/sparse_kv_offload_manager.py"
    )
    owner = next(
        n
        for n in ast.parse(source.read_text()).body
        if isinstance(n, ast.ClassDef) and n.name == "SparseKVOffloadManager"
    )
    methods = [n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name in ("gather_kv", "gather_kv_async")]
    namespace = dict(torch=torch, torch_npu=SimpleNamespace(npu=npu), _NpuFusedPlan=object)
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(source), "exec"), namespace)
    consumer = Tensor("consumer", calls)

    def gather(*args, **kwargs):
        assert state.current is producer
        calls.append(("backend",))
        if fail:
            raise RuntimeError("submit failed")
        return kwargs["consumer_plan"]

    obj = SimpleNamespace(
        kvio_stream=comm,
        native_storage=SimpleNamespace(gather=gather),
        lookup_backend="turbo_lookup",
        max_num_topk_rows=4,
        topk_buffers_k=[Tensor("K", calls)],
        topk_buffers_v=[Tensor("V", calls)],
        block_size=128,
        _get_offload_layer_id=lambda name: 0,
    )
    exports = load_backends(monkeypatch, npu)
    backend = exports["UrmaKVBackend"].from_manager(obj)
    obj._get_storage_backend = lambda: backend
    for name in ("gather_kv", "gather_kv_async"):
        setattr(obj, name, MethodType(namespace[name], obj))
    plan = SimpleNamespace(
        topk=Tensor("query", calls),
        miss_ranks=Tensor("ranks", calls),
        block_table=Tensor("physical", calls),
        common_inputs=SimpleNamespace(
            stable_prefix_lens=Tensor("prefix", calls), full_kv_block_table=Tensor("table", calls)
        ),
    )
    return obj, plan, Tensor("membership", calls), consumer, calls


@pytest.mark.parametrize("asynchronous", [False, True])
def test_success_waits_only_at_the_consumer_boundary(asynchronous, monkeypatch):
    obj, plan, membership, consumer, calls = manager(monkeypatch)
    method = obj.gather_kv_async if asynchronous else obj.gather_kv
    result = method("layer", plan, membership, consumer_plan=consumer)
    if asynchronous:
        assert result == (consumer, "producer")
        assert not any(c[:2] == ("wait", "producer") for c in calls)
    else:
        assert result is consumer
        assert calls[-1] == ("wait", "producer", "producer")
    assert ("lifetime", "ranks", "producer") in calls
    assert ("lifetime", "consumer", "producer") in calls


@pytest.mark.parametrize("asynchronous", [False, True])
def test_submission_failure_always_joins_before_caller_can_reassign_buffers(asynchronous, monkeypatch):
    obj, plan, membership, consumer, calls = manager(monkeypatch, fail=True)
    method = obj.gather_kv_async if asynchronous else obj.gather_kv
    with pytest.raises(RuntimeError, match="submit failed"):
        method("layer", plan, membership, consumer_plan=consumer)
    assert calls[-1] == ("wait", "producer", "producer")
