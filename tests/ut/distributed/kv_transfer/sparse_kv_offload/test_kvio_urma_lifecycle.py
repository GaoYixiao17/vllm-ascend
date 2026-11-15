# SPDX-License-Identifier: Apache-2.0
"""Native cleanup ordering and failed-close ownership, without hardware IO."""

import threading
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.kvio_urma import KVIOPrimitiveURMA


def context():
    primitive = object.__new__(KVIOPrimitiveURMA)
    primitive._closed = False
    primitive._lock = threading.RLock()
    primitive._context = object()
    primitive._ops = SimpleNamespace()
    primitive.local_regions = (torch.empty(32, dtype=torch.uint8),)
    primitive.device = torch.device("cpu")
    return primitive


@pytest.mark.parametrize("synchronize", [False, True])
def test_native_close_drains_host_queue_before_releasing_registration(synchronize):
    primitive = context()
    order = []

    def destroy(context):
        assert context is primitive._context
        order.append("native_close")

    primitive._ops.aiv_destroy = destroy
    with (
        patch.object(torch.npu, "device", return_value=nullcontext()),
        patch.object(torch.npu, "synchronize", side_effect=lambda *args: order.append("host_queue_drain")),
    ):
        primitive.close(synchronize=synchronize)
        primitive.close(synchronize=synchronize)
    assert order == (["host_queue_drain"] if synchronize else []) + ["native_close"]
    assert primitive._closed and primitive.local_regions == ()


def test_failed_native_close_keeps_context_for_retry():
    primitive = context()
    native_context, regions = primitive._context, primitive.local_regions

    def fail(*args):
        raise RuntimeError("QP stop failed")

    primitive._ops.aiv_destroy = fail
    with (
        patch.object(torch.npu, "device", return_value=nullcontext()),
        pytest.raises(RuntimeError, match="QP stop failed"),
    ):
        primitive.close(synchronize=False)
    assert not primitive._closed and primitive._context is native_context
    assert primitive.local_regions is regions
    with pytest.raises(RuntimeError, match="closing"):
        primitive.transfer()
    primitive._ops.aiv_destroy = lambda context: None
    with patch.object(torch.npu, "device", return_value=nullcontext()):
        primitive.close(synchronize=False)
    assert primitive._closed and primitive.local_regions == ()


def test_native_primitive_never_falls_back_to_cpu_payload_copy():
    with pytest.raises(ValueError, match="requires NPU"):
        KVIOPrimitiveURMA((torch.empty(32, dtype=torch.uint8),), 32, SimpleNamespace())
