# SPDX-License-Identifier: Apache-2.0
"""Stream ownership and capture/replay ordering using the actual native methods."""

import ast
import threading
from contextlib import contextmanager
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[3]


def primitive(capturing=False, stream_id=11):
    calls = []
    event = SimpleNamespace(
        record=lambda stream: calls.append(("record", stream.npu_stream)),
        synchronize=lambda: calls.append(("drain",)),
    )
    stream = SimpleNamespace(npu_stream=stream_id, wait_event=lambda event: calls.append(("wait", stream_id)))
    npu = SimpleNamespace(
        current_device=lambda: 0, current_stream=lambda device: stream, is_current_stream_capturing=lambda: capturing
    )
    source = ROOT / "vllm_ascend/distributed/kv_transfer/sparse_kv_offload/kvio_urma.py"
    tree = ast.parse(source.read_text())
    owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "KVIOPrimitiveURMA")
    names = ("transaction", "replay", "capture_scope")
    methods = [n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name in names]
    namespace = dict(contextmanager=contextmanager, torch=SimpleNamespace(npu=npu))
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(source), "exec"), namespace)
    p = SimpleNamespace(
        _lock=threading.RLock(),
        _event=event,
        _last_stream=11,
        _graph_capture_active=False,
        _graph_capture_stream=None,
        device=SimpleNamespace(index=0),
        _require_open=lambda: None,
    )
    for name in names:
        setattr(p, name, MethodType(namespace[name], p))
    return p, calls


@pytest.mark.parametrize("stream", [11, 22])
def test_eager_and_replay_serialize_cross_stream_queue_ownership(stream):
    p, calls = primitive(stream_id=stream)
    p.replay(SimpleNamespace(replay=lambda: calls.append(("replay", stream))))
    assert calls == ([("wait", stream)] if stream != 11 else []) + [("replay", stream), ("record", stream)]
    assert p._last_stream == stream


def test_capture_records_only_device_work_without_future_event_dependency():
    p, calls = primitive(capturing=True)
    with p.transaction():
        calls.append("device_work")
    assert calls == ["device_work"]
    assert p._last_stream == 11


def test_capture_requires_same_stream_warmup():
    p, calls = primitive(capturing=True, stream_id=22)
    with pytest.raises(RuntimeError, match="Warm up"), p.transaction():
        pytest.fail("unsafe capture ran")
    assert calls == []


def test_failed_submission_still_records_completion_before_cleanup():
    p, calls = primitive(stream_id=22)
    with pytest.raises(ValueError), p.transaction():
        raise ValueError("submit failed")
    assert calls == [("wait", 22), ("record", 22)]


def test_model_capture_scope_drains_before_capture_and_admits_new_single_owner_stream():
    p, calls = primitive(stream_id=22)
    with p.capture_scope():
        assert calls == [("drain",)]
        p.transaction.__func__.__wrapped__.__globals__["torch"].npu.is_current_stream_capturing = lambda: True
        with p.transaction():
            calls.append("capture_work")
        assert p._graph_capture_stream == 22
        assert p._last_stream == 11
    assert calls == [("drain",), "capture_work"]
    assert not p._graph_capture_active and p._graph_capture_stream is None


def test_model_capture_scope_rejects_second_submission_stream_and_cleans_up():
    p, calls = primitive(stream_id=22)
    npu = p.transaction.__func__.__wrapped__.__globals__["torch"].npu
    with pytest.raises(RuntimeError, match="one submission stream"), p.capture_scope():
        npu.is_current_stream_capturing = lambda: True
        with p.transaction():
            pass
        npu.current_stream = lambda device: SimpleNamespace(npu_stream=33)
        with p.transaction():
            pytest.fail("cross-stream capture was accepted")
    assert not p._graph_capture_active and p._graph_capture_stream is None
    assert calls == [("drain",)]


@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("backend", ["kvio", "memfabric", "disabled"])
def test_model_wrapper_scope_owns_only_native_capture_and_replay(capture, backend):
    calls = []

    @contextmanager
    def scope(label):
        calls.append(("enter", label))
        try:
            yield
        finally:
            calls.append(("exit", label))

    native = SimpleNamespace(capture_scope=lambda: scope("capture"), transaction=lambda: scope("replay"))
    config = SimpleNamespace(enabled=backend != "disabled", transfer_backend=backend)
    namespace = dict(
        contextmanager=contextmanager,
        get_ascend_config=lambda: SimpleNamespace(sparse_kv_offload_config=config),
    )
    source = ROOT / "vllm_ascend/compilation/acl_graph.py"
    tree = ast.parse(source.read_text())
    helper = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_native_kvio_graph_scope")
    exec(compile(ast.Module(body=[helper], type_ignores=[]), str(source), "exec"), namespace)
    manager = SimpleNamespace(native_storage=SimpleNamespace(primitive=native))
    module = "vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager"
    with (
        patch.dict("sys.modules", {module: SimpleNamespace(get_sparse_kv_offload_manager=lambda: manager)}),
        namespace["_native_kvio_graph_scope"](capture=capture),
    ):
        calls.append("model_work")
    label = "capture" if capture else "replay"
    assert calls == ([("enter", label), "model_work", ("exit", label)] if backend == "kvio" else ["model_work"])
