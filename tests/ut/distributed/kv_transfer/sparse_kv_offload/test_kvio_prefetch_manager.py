# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""KVIO's shared workspace joins every prefetch caller, including failed launches."""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.distributed.kv_transfer.sparse_kv_offload import dsa_prefetch
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload import sparse_kv_offload_manager as module


@pytest.mark.parametrize("purpose", ["demand", "hidden_state", "indexshare"])
@pytest.mark.parametrize("failed", [False, True])
def test_shared_workspace_joins_each_caller_and_keeps_inputs_alive(purpose, failed):
    order = []

    class Stream:
        def __init__(self, name):
            self.name = name

        def record_event(self):
            order.append(f"{self.name}:record")
            return f"{self.name}:event"

        def wait_event(self, event):
            order.append(f"{self.name}:wait:{event}")

    caller, transfer = Stream(purpose), Stream("kvio")
    tensors = [MagicMock() for _ in range(7)]
    topk, member, prefix, host_table, physical_table, private, miss_ranks = tensors
    plan = SimpleNamespace(
        topk=topk,
        block_table=physical_table,
        miss_ranks=miss_ranks,
        common_inputs=SimpleNamespace(stable_prefix_lens=prefix, full_kv_block_table=host_table),
    )
    manager = object.__new__(module.SparseKVOffloadManager)
    manager.lookup_backend, manager.max_num_topk_rows = "turbo_lookup", 4
    manager.kvio_stream = transfer
    manager._get_offload_layer_id = lambda _: 0
    manager.topk_buffers_k, manager.topk_buffers_v, manager.block_size = [torch.empty(1)], [torch.empty(0)], 128
    manager.native_storage = MagicMock()

    def gather(*args, **kwargs):
        order.append("gather")
        if failed:
            raise RuntimeError("submission interrupted after plan launch")
        return private

    manager.native_storage.gather.side_effect = gather

    @contextmanager
    def on_stream(stream):
        assert stream is transfer
        order.append("enter")
        yield
        order.append("exit")

    with (
        patch.object(module.torch_npu.npu, "current_stream", return_value=caller),
        patch.object(module.torch_npu.npu, "stream", side_effect=on_stream),
    ):
        if failed:
            with pytest.raises(RuntimeError, match="submission interrupted"):
                manager.gather_kv("layer", plan, member, consumer_plan=private, purpose=purpose)
        else:
            assert manager.gather_kv("layer", plan, member, consumer_plan=private, purpose=purpose) is private
    assert order[:3] == [f"{purpose}:record", "kvio:wait:" + purpose + ":event", "enter"]
    assert order[-2:] == ["kvio:record", f"{purpose}:wait:kvio:event"]
    for tensor in tensors:
        tensor.record_stream.assert_called_once_with(transfer)
    manager.native_storage.gather.assert_called_once_with(
        "layer",
        plan,
        member,
        manager.topk_buffers_k[0],
        manager.topk_buffers_v[0],
        128,
        consumer_plan=private,
        purpose=purpose,
    )


@pytest.mark.parametrize("backend", ["kvio", "memfabric"])
@pytest.mark.parametrize("hidden,followers", [(False, False), (True, False), (False, True), (True, True)])
def test_both_storage_backends_initialize_the_requested_prefetch(backend, hidden, followers):
    manager = object.__new__(module.SparseKVOffloadManager)
    manager.storage_backend = MagicMock()
    manager.transfer_backend = backend
    manager.sparse_kv_offload_config = SimpleNamespace(
        prefetch_indexshare_kv=followers, enable_prefetch_with_hidden_states=hidden
    )
    manager.plan_backend = SimpleNamespace(prediction_targets=frozenset())
    manager.indexshare_prefetch = manager.hidden_state_prefetch = None
    with (
        patch.object(dsa_prefetch, "DsaIndexSharePrefetch") as indexshare,
        patch.object(dsa_prefetch, "DsaHiddenStatePrefetch") as prediction,
    ):
        prediction.return_value.targets = {"target": object()}
        manager._initialize_npu_prefetch()
    assert indexshare.call_count == int(followers)
    assert prediction.call_count == int(hidden)
    assert manager.plan_backend.prediction_targets == (frozenset({"target"}) if hidden else frozenset())
