# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""A failed accepted PUT must join its caller and reject that same sample."""

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.distributed.kv_transfer.sparse_kv_offload import sparse_kv_offload_manager as module


@pytest.mark.parametrize("failure", [None, "submission", "completion"])
def test_accepted_put_joins_shared_stream_and_rejects_before_publication(failure):
    order = []

    class Stream:
        def __init__(self, name):
            self.name = name

        def record_event(self):
            order.append((self.name, "record"))
            return self.name

        def wait_event(self, event):
            order.append((self.name, "wait", event))

    caller, transfer = Stream("caller"), Stream("kvio")
    manager = object.__new__(module.SparseKVOffloadManager)
    manager.lookup_backend, manager.max_num_topk_rows = "turbo_lookup", 4
    manager.topk_buffers_k, manager.topk_buffers_v = [torch.empty(1)], [torch.empty(0)]
    manager.kvio_stream = transfer
    manager.native_storage = MagicMock()
    manager.tp_size, manager.block_size = 1, 128
    manager.tail_writeback_done = None
    for name in ("tags", "valid", "dirty", "request_pools", "host_blocks", "confirmed"):
        setattr(manager, "tail_" + name, object())
    sampled = MagicMock()
    checks = 0

    def check():
        nonlocal checks
        checks += 1
        order.append(("check", checks))
        if failure == "completion" and checks == 2:
            raise RuntimeError("PUT completion failed")

    def put(*args):
        order.append(("put",))
        if failure == "submission":
            raise RuntimeError("PUT submission interrupted")

    @contextmanager
    def on_stream(stream):
        assert stream is transfer
        yield

    manager.native_storage.check_step.side_effect = check
    manager.native_storage.writeback_completed_blocks.side_effect = put
    with (
        patch.object(module.torch_npu.npu, "current_stream", return_value=caller),
        patch.object(module.torch_npu.npu, "stream", side_effect=on_stream),
        patch("vllm_ascend.ops.triton.sparse_offload_plan.commit_completed_tail_blocks") as direct_copy,
    ):
        if failure:
            with pytest.raises(RuntimeError, match="PUT"):
                manager.writeback_completed_blocks(SimpleNamespace(num_decodes=2), sampled)
        else:
            manager.writeback_completed_blocks(SimpleNamespace(num_decodes=2), sampled)
    assert order[:4] == [("check", 1), ("caller", "record"), ("kvio", "wait", "caller"), ("put",)]
    assert order[4:6] == [("kvio", "record"), ("caller", "wait", "kvio")]
    assert checks == (1 if failure == "submission" else 2)
    assert manager.tail_writeback_done == (None if failure else "caller")
    sampled.record_stream.assert_called_once_with(transfer)
    direct_copy.assert_not_called()
    manager.native_storage.writeback_completed_blocks.assert_called_once_with(
        manager.tail_tags,
        manager.tail_valid,
        manager.tail_dirty,
        manager.tail_request_pools,
        manager.tail_host_blocks,
        manager.tail_confirmed,
        sampled,
        2,
        128,
    )


def test_memfabric_accepted_tail_keeps_existing_copy_and_visibility_join():
    manager = object.__new__(module.SparseKVOffloadManager)
    manager.native_storage = None
    manager.tp_size, manager.tp_rank, manager.block_size = 2, 0, 128
    manager.tp_group, manager.tail_visibility = MagicMock(), object()
    for name in ("addresses", "tags", "valid", "dirty", "request_pools", "host_blocks", "confirmed"):
        setattr(manager, "tail_" + name, object())
    manager.lookup_backend, manager.max_num_topk_rows = "turbo_lookup", 4
    manager.topk_buffers_k = [torch.empty(1, dtype=torch.bfloat16)]
    manager.topk_buffers_v = [torch.empty(1, 128, 64)]
    stream, sampled = MagicMock(), MagicMock()
    with (
        patch.object(module.torch_npu.npu, "current_stream", return_value=stream),
        patch.object(module.torch_npu.npu, "Stream", return_value=stream),
        patch.object(module.torch_npu.npu, "stream", return_value=nullcontext()),
        patch("vllm_ascend.ops.triton.sparse_offload_plan.commit_completed_tail_blocks") as copy,
    ):
        manager.writeback_completed_blocks(SimpleNamespace(num_decodes=2), sampled)
    copy.assert_called_once_with(
        manager.tail_addresses,
        manager.tail_tags,
        manager.tail_valid,
        manager.tail_dirty,
        manager.tail_request_pools,
        manager.tail_host_blocks,
        manager.tail_confirmed,
        sampled,
        2,
        manager.topk_buffers_k[0],
        64,
        128,
        True,
    )
    manager.tp_group.all_reduce.assert_called_once_with(manager.tail_visibility)
    assert manager.tail_writeback_done is stream.record_event.return_value
