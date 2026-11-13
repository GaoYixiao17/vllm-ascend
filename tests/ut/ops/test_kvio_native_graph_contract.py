# SPDX-License-Identifier: Apache-2.0
"""Stream ownership and capture/replay ordering using the actual native methods."""

import ast
import threading
from contextlib import contextmanager
from pathlib import Path
from types import MethodType, SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]


def primitive(capturing=False, stream_id=11):
    calls = []
    event = SimpleNamespace(record=lambda stream: calls.append(("record", stream.npu_stream)))
    stream = SimpleNamespace(npu_stream=stream_id, wait_event=lambda event: calls.append(("wait", stream_id)))
    npu = SimpleNamespace(
        current_device=lambda: 0, current_stream=lambda device: stream, is_current_stream_capturing=lambda: capturing
    )
    source = ROOT / "vllm_ascend/distributed/kv_transfer/sparse_kv_offload/kvio_urma.py"
    tree = ast.parse(source.read_text())
    owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "KVIOPrimitiveURMA")
    methods = [n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name in ("transaction", "replay")]
    namespace = dict(contextmanager=contextmanager, torch=SimpleNamespace(npu=npu))
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(source), "exec"), namespace)
    p = SimpleNamespace(
        _lock=threading.RLock(),
        _event=event,
        _last_stream=11,
        device=SimpleNamespace(index=0),
        _require_open=lambda: None,
    )
    for name in ("transaction", "replay"):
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
