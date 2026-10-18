# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from contextlib import ExitStack, nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.ascend_config import SparseKVOffloadConfig
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload import dsa_prefetch as module
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload import sparse_kv_offload_manager as manager_module
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.dsa_plan_backend import DsaAttentionInputs


@pytest.mark.parametrize("backend", ["turbo_lookup", "fused_lookup_update"])
def test_prefetch_configuration_is_optional_and_device_only(backend):
    assert not SparseKVOffloadConfig().prefetch_indexshare_kv
    assert SparseKVOffloadConfig(lookup_backend=backend, prefetch_indexshare_kv=True).prefetch_indexshare_kv
    with pytest.raises(ValueError, match="NPU Lookup"):
        SparseKVOffloadConfig(prefetch_indexshare_kv=True)


def inputs(backend, size=4):
    group = tuple(f"layer.{i}" for i in range(size))
    caches = [torch.empty((1, 128, 656), dtype=torch.int8) for _ in group]
    manager = SimpleNamespace(
        lookup_backend=backend,
        topk_buffers_k=caches,
        topk_buffers_v=caches,
        max_num_topk_rows=8,
        block_size=128,
        _get_offload_layer_id=group.index,
        get_fused_overlap_cpu_kv_inputs=MagicMock(return_value=(object(), object())),
    )
    width = module.indexshare_plan_width(backend)
    plan = SimpleNamespace(
        group=group,
        next_layer=0,
        topk=torch.empty((4, 2048), dtype=torch.int32),
        membership=torch.empty((4, 1, width), dtype=torch.int16),
        control_offset=width - 16,
        common_inputs=DsaAttentionInputs(*(MagicMock() for _ in range(6))),
    )
    return manager, plan


@pytest.mark.parametrize("backend,control", [("turbo_lookup", 2080), ("fused_lookup_update", 16384)])
@pytest.mark.parametrize("group_size", [1, 2, 4])
def test_staggered_gathers_use_exact_master_plan_and_one_private_buffer(backend, control, group_size):
    manager, plan = inputs(backend, group_size)
    gather = MagicMock()
    context = SimpleNamespace(capturing=False)
    with (
        patch.object(module.torch, "ops", SimpleNamespace(_C_ascend=SimpleNamespace(dsa_kv_gather=gather))),
        patch.object(module, "get_forward_context", return_value=context),
        patch.object(module.torch_npu.npu, "Stream"),
        patch.object(module.torch_npu.npu, "stream", return_value=nullcontext()),
        patch.object(module.torch_npu.npu, "current_stream") as current,
        patch.object(module, "wait_for_kv_layer_from_connector") as connector,
        patch.object(torch.Tensor, "record_stream"),
    ):
        prefetch = module.DsaIndexSharePrefetch(manager)
        assert prefetch.consumer_plan.shape == (8, 1, control + 16)
        assert prefetch.consume(plan.group[0], plan) is plan.membership
        for ordinal in range(group_size - 1):
            plan.next_layer = ordinal
            ready, done = object(), object()
            gather.return_value = ready
            prefetch.stream.record_event.return_value = done
            prefetch.submit_next(plan.group[ordinal], plan)
            args = gather.call_args.args
            assert args[0] is plan.topk and args[1] is plan.membership
            assert args[4] is manager.topk_buffers_k[ordinal + 1]
            assert args[8].data_ptr() == prefetch.consumer_plan.data_ptr()
            assert args[8].shape == plan.membership.shape
            assert args[9:] == (128, control, 32)
            connector.assert_called_with(plan.group[ordinal + 1])
            assert prefetch.consume(plan.group[ordinal + 1], plan) is ready
            current.return_value.wait_event.assert_called_with(done)
            assert not prefetch.pending
        plan.next_layer = group_size - 1
        prefetch.submit_next(plan.group[-1], plan)
        assert gather.call_count == group_size - 1


def test_partial_capture_joins_auxiliary_work_before_scope_exit():
    manager, plan = inputs("turbo_lookup")
    context = SimpleNamespace(capturing=True)
    gather = MagicMock()
    with (
        patch.object(module.torch, "ops", SimpleNamespace(_C_ascend=SimpleNamespace(dsa_kv_gather=gather))),
        patch.object(module, "get_forward_context", return_value=context),
        patch.object(module.torch_npu.npu, "Stream"),
        patch.object(module.torch_npu.npu, "stream", return_value=nullcontext()),
        patch.object(module.torch_npu.npu, "current_stream") as current,
        patch.object(module, "wait_for_kv_layer_from_connector"),
        patch.object(torch.Tensor, "record_stream"),
    ):
        prefetch = module.DsaIndexSharePrefetch(manager)
        with pytest.raises(RuntimeError, match="interrupted"), ExitStack() as finalizers:
            context._graph_capture_finalizers = finalizers
            prefetch.submit_next(plan.group[0], plan)
            done = prefetch.pending[plan.group[1]][0]
            raise RuntimeError("interrupted")
        current.return_value.wait_event.assert_called_once_with(done)
        assert not prefetch.pending


@pytest.mark.parametrize("pending", [False, True])
def test_interrupted_eager_transfer_is_drained_before_pool_reuse(pending):
    manager = object.__new__(manager_module.SparseKVOffloadManager)
    manager.indexshare_prefetch = MagicMock(pending={"layer": object()} if pending else {})
    manager.plan_backend = MagicMock(npu_capture_needs_reset=False)
    result = manager.assign_npu_request_pools(["new"])
    assert result is manager.plan_backend.assign_npu_request_pools.return_value
    assert manager.indexshare_prefetch.drain.call_count == int(pending)
    assert manager.plan_backend.npu_capture_needs_reset == pending


def test_prefetch_requires_native_gather():
    manager, _ = inputs("turbo_lookup")
    with (
        patch.object(module.torch, "ops", SimpleNamespace(_C_ascend=SimpleNamespace())),
        pytest.raises(RuntimeError, match="dsa_kv_gather"),
    ):
        module.DsaIndexSharePrefetch(manager)


@pytest.mark.parametrize("enabled", [False, True])
def test_cache_registration_initializes_optional_prefetch(enabled):
    cache = torch.empty((1, 128, 1, 16), dtype=torch.bfloat16)
    manager = MagicMock(
        lookup_backend="turbo_lookup",
        sparse_kv_offload_config=SimpleNamespace(prefetch_indexshare_kv=enabled),
        offload_layer_names=["layer.0"],
        tp_rank=0,
        num_layers=1,
        block_size=128,
        topk_buffer_size=128,
        topk=2048,
        max_num_tokens=4,
        max_num_topk_rows=4,
        kv_cache_config=SimpleNamespace(num_blocks=1),
    )
    manager._as_cache_tuple.side_effect = tuple
    with (
        patch.object(manager_module.torch, "empty"),
        patch.object(manager_module.torch, "zeros"),
        patch.object(manager_module.torch, "arange"),
        patch.object(manager_module.torch, "full"),
        patch.object(manager_module.torch, "tensor"),
        patch.object(manager_module.torch_npu.npu, "Stream"),
        patch.object(module, "DsaIndexSharePrefetch") as prefetch,
    ):
        manager_module.SparseKVOffloadManager.register_kv_caches(manager, {"layer.0": (cache,) * 6})
    manager._initialize_npu_lookup_states.assert_called_once_with(cache.device)
    manager._validate_npu_maintain_capability.assert_called_once_with(cache.device)
    assert prefetch.call_count == int(enabled)
    if enabled:
        assert manager.indexshare_prefetch is prefetch.return_value


@pytest.mark.parametrize("backend,width", [("turbo_lookup", 2096), ("fused_lookup_update", 16400)])
def test_private_plan_budget_covers_all_mtp_rows(backend, width):
    assert 48 * module.indexshare_plan_width(backend) * torch.int16.itemsize == 48 * width * 2
