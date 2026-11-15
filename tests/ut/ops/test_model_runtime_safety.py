# SPDX-License-Identifier: Apache-2.0
"""Regression checks for model queue ownership and compact address bounds."""

from types import SimpleNamespace

import pytest
import torch

from tests.ut.ops import test_asu_over_ubc
from tests.ut.ops.test_asu_over_ubc import FakeNativePrimitive


@pytest.fixture
def api(monkeypatch):
    return test_asu_over_ubc.api.__wrapped__(monkeypatch)


def test_compact_v_slot_cannot_use_larger_k_stride(api):
    layouts, common, ubc, _ = api
    region = torch.zeros(64, dtype=torch.uint8)
    remote = torch.full((24,), 0xA5, dtype=torch.uint8)
    engine = SimpleNamespace(graph=None)
    instances = []

    def factory(regions, remote_bytes, config, *, max_io):
        assert remote_bytes == 24
        primitive = FakeNativePrimitive(regions, remote_bytes, config, max_io=max_io, remote=remote, engine=engine)
        instances.append(primitive)
        return primitive

    runtime = ubc.UbcRuntimeAdapter(0, primitive_factory=factory, capture_checker=lambda: False)
    layout = layouts.KVLayout(1, 4, 2, 16, (layouts.PlaneLayout(0, 0, 4),))
    runtime.initialize(layout, [region], dict(max_io=1, compact_planes=((0, 16, 0, 16), (16, 24, 1, 8))))
    descriptors = common.AsuDescriptors(*(torch.tensor([n]) for n in (1, 0, 1, 0, 0, 16)))
    result = runtime.submit_batch(descriptors)
    assert result.state == common.CompletionState.FAILED_UNKNOWN_INFLIGHT
    assert not instances[0].calls
    assert torch.all(remote == 0xA5) and torch.all(region == 0)


def test_ordered_io_cannot_erase_outstanding_standalone_completion(api):
    _, common, _, _ = api
    runtime = common.RuntimeAdapter(0, capture_checker=lambda: False)
    runtime._model_mode = True
    pending = object()
    runtime._pending = pending
    with pytest.raises(RuntimeError, match="outstanding standalone"):
        runtime.submit_ordered(None, "get", constraints=common.StaticPoolConstraints(None), plan_error=torch.zeros(1))
    assert runtime._pending is pending


def test_poisoned_model_stream_handoff_is_rejected(api):
    _, common, _, _ = api
    runtime = common.RuntimeAdapter(0, capture_checker=lambda: False)
    runtime._model_mode = True
    previous = object()
    runtime._stream = previous
    runtime._failure = RuntimeError("prior enqueue failure")
    with pytest.raises(RuntimeError, match="poisoned"):
        runtime.bind_model_stream(object())
    assert runtime._stream is previous


def test_umc_device_buffers_are_allocated_before_registering_mrs(api, monkeypatch):
    layouts, common, _, _ = api
    registered = [False]
    region = torch.zeros(64, dtype=torch.uint8)
    layout = layouts.KVLayout(1, 4, 2, 16, (layouts.PlaneLayout(0, 0, 4),))

    def initialize(addresses, sizes):
        registered[0] = True
        return 0

    runtime = common.UmcRuntimeAdapter(
        0,
        ops_module=SimpleNamespace(
            aiv_init=initialize,
            ub_is_ready=lambda: False,
            ub_get_resource_snapshot=lambda: dict(rdma_read_block_size=16, rdma_write_block_size=16),
        ),
        tensor_ops=SimpleNamespace(npu_get_put_batch=lambda *args: None, npu_send_wait=lambda *args: None),
        capture_checker=lambda: False,
    )
    for name in ("empty", "zeros", "ones", "full", "arange", "tensor"):
        original = getattr(torch, name)

        def checked(*args, _original=original, **kwargs):
            assert not registered[0], "Device allocation after aiv_init risks releasing registered memory on OOM"
            return _original(*args, **kwargs)

        monkeypatch.setattr(torch, name, checked)
    assert runtime.initialize(layout, [region], dict(max_io=8)).max_io == 8
    assert registered[0] and runtime._registered == (region,)
