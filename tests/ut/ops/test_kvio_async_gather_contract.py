# SPDX-License-Identifier: Apache-2.0
"""Actual manager submission joins failures but permits independent compute."""

import ast
from contextlib import contextmanager
from pathlib import Path
from runpy import run_path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
import torch


class Tensor:
    device = torch.device("cpu")

    def __init__(self, name, calls):
        self.name, self.calls = name, calls

    def record_stream(self, stream):
        self.calls.append(("lifetime", self.name, stream.name))


def manager(fail=False):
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
        assert state.current is comm
        calls.append(("backend",))
        if fail:
            raise RuntimeError("submit failed")
        return kwargs["consumer_plan"]

    obj = SimpleNamespace(
        kvio_stream=comm,
        kvio_backend=SimpleNamespace(gather=gather),
        lookup_backend="turbo_lookup",
        max_num_topk_rows=4,
        topk_buffers_k=[Tensor("K", calls)],
        topk_buffers_v=[Tensor("V", calls)],
        block_size=128,
        _get_offload_layer_id=lambda name: 0,
    )
    with patch.dict("sys.modules", {"torch_npu": SimpleNamespace(npu=npu)}):
        pool_module = run_path(str(source.with_name("kv_storage_pool.py")))
    pool = pool_module["URMAKVStoragePool"](obj)
    obj._get_storage_pool = lambda: pool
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
def test_success_waits_only_at_the_consumer_boundary(asynchronous):
    obj, plan, membership, consumer, calls = manager()
    method = obj.gather_kv_async if asynchronous else obj.gather_kv
    result = method("layer", plan, membership, consumer_plan=consumer)
    if asynchronous:
        assert result == (consumer, "comm")
        assert not any(c[:2] == ("wait", "producer") for c in calls)
    else:
        assert result is consumer
        assert calls[-1] == ("wait", "producer", "comm")
    assert ("lifetime", "ranks", "comm") in calls
    assert ("lifetime", "consumer", "comm") in calls


@pytest.mark.parametrize("asynchronous", [False, True])
def test_submission_failure_always_joins_before_caller_can_reassign_buffers(asynchronous):
    obj, plan, membership, consumer, calls = manager(fail=True)
    method = obj.gather_kv_async if asynchronous else obj.gather_kv
    with pytest.raises(RuntimeError, match="submit failed"):
        method("layer", plan, membership, consumer_plan=consumer)
    assert calls[-1] == ("wait", "producer", "comm")
