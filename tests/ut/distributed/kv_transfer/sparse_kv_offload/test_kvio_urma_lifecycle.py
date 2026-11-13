# SPDX-License-Identifier: Apache-2.0
"""Native cleanup ordering and failed-close ownership, without hardware IO."""
import ctypes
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
    primitive._handle = ctypes.c_void_p(1)
    primitive._library = SimpleNamespace(kvio_urma_close=object())
    primitive.device = torch.device("cpu")
    return primitive


@pytest.mark.parametrize("synchronize", [False, True])
def test_native_close_drains_host_queue_before_releasing_registration(synchronize):
    primitive = context()
    order = []
    primitive._call = lambda *args: order.append("native_close")
    with patch.object(torch.npu, "device", return_value=nullcontext()), patch.object(
        torch.npu, "synchronize", side_effect=lambda *args: order.append("host_queue_drain")
    ):
        primitive.close(synchronize=synchronize)
        primitive.close(synchronize=synchronize)
    assert order == (["host_queue_drain"] if synchronize else []) + ["native_close"]
    assert primitive._closed and primitive._handle.value is None


def test_failed_native_close_keeps_context_for_retry():
    primitive = context()

    def fail(*args):
        raise RuntimeError("QP stop failed")

    primitive._call = fail
    with patch.object(torch.npu, "device", return_value=nullcontext()):
        with pytest.raises(RuntimeError, match="QP stop failed"):
            primitive.close(synchronize=False)
    assert not primitive._closed and primitive._handle.value == 1
    with pytest.raises(RuntimeError, match="closing"):
        primitive.transfer()


def test_native_primitive_never_falls_back_to_cpu_payload_copy():
    with pytest.raises(ValueError, match="requires NPU"):
        KVIOPrimitiveURMA((torch.empty(32, dtype=torch.uint8),), 32, SimpleNamespace())
