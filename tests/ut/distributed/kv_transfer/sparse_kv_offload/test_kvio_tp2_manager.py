# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""TP0 writes once; all ranks agree before clearing dirty or publishing samples."""

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from tests.ut.distributed.kv_transfer.sparse_kv_offload.test_sparse_kv_offload_manager import _make_memory_plan_inputs
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload import sparse_kv_offload_manager as module
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.kvio_shared_store import KVIOSharedStore


def manager(rank):
    instance = object.__new__(module.SparseKVOffloadManager)
    instance.tp_size, instance.tp_rank, instance.block_size = 2, rank, 128
    instance.tp_group = SimpleNamespace(cpu_group=object())
    instance.kvio_backend = MagicMock()
    instance.kvio_backend.error_code.return_value = 0
    instance.kvio_stream = MagicMock()
    instance.tail_writeback_done = None
    for name in ("tags", "valid", "dirty", "request_pools", "host_blocks", "confirmed"):
        setattr(instance, "tail_" + name, object())
    return instance


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("failure", [None, "peer-forward", "peer-wait", "local-submit", "local-finalize"])
def test_group_failure_blocks_dirty_commit_and_sample_publication(rank, failure):
    owner = manager(rank)
    caller, sampled = MagicMock(), MagicMock()
    phases = []
    if failure == "local-submit":
        owner.kvio_backend.submit_writeback.side_effect = RuntimeError("interrupted PUT")
    if failure == "local-finalize":
        owner.kvio_backend.finalize_writeback.side_effect = RuntimeError("interrupted finalization")

    def exchange(output, local, *, group):
        assert group is owner.tp_group.cpu_group
        phases.append(local)
        output[:] = [(0, None), (0, None)]
        output[rank] = local
        target = {"peer-forward": 1, "peer-wait": 2}.get(failure)
        if len(phases) == target:
            output[1 - rank] = (-52, "peer transfer failed")

    with (
        patch.object(module.torch.distributed, "all_gather_object", side_effect=exchange),
        patch.object(module.torch_npu.npu, "current_stream", return_value=caller),
        patch.object(module.torch_npu.npu, "stream", side_effect=lambda stream: nullcontext()),
    ):
        if failure is not None:
            with pytest.raises(RuntimeError, match="KVIO TP2"):
                owner.writeback_completed_blocks(SimpleNamespace(num_decodes=1), sampled)
            assert owner.tail_writeback_done is None
            owner.kvio_backend.publish_group_error.assert_called_once()
        else:
            owner.writeback_completed_blocks(SimpleNamespace(num_decodes=1), sampled)
            assert owner.tail_writeback_done is caller.record_event.return_value
            owner.kvio_backend.publish_group_error.assert_not_called()
    owner.kvio_backend.check_step.assert_not_called()  # A local early raise would strand a peer.
    owner.kvio_backend.writeback_completed_blocks.assert_not_called()
    if failure == "peer-forward":
        owner.kvio_backend.submit_writeback.assert_not_called()
    else:
        assert owner.kvio_backend.submit_writeback.call_args.kwargs == {"write": rank == 0}
        sampled.record_stream.assert_called_once_with(owner.kvio_stream)
        caller.wait_event.assert_called()
    if failure in ("peer-forward", "peer-wait", "local-submit"):
        owner.kvio_backend.finalize_writeback.assert_not_called()
    else:
        owner.kvio_backend.finalize_writeback.assert_called_once_with(owner.tail_dirty, record_io=rank == 0)
        assert len(phases) == 3


def test_local_device_status_read_failure_still_reaches_group_exchange():
    owner = manager(1)
    owner.kvio_backend.error_code.side_effect = RuntimeError("status read failed")

    def exchange(output, local, *, group):
        output[:] = [(0, None), local]

    with (
        patch.object(module.torch.distributed, "all_gather_object", side_effect=exchange) as gathered,
        pytest.raises(RuntimeError, match="status read failed"),
    ):
        owner._check_kvio_tp_step("forward")
    gathered.assert_called_once()
    owner.kvio_backend.publish_group_error.assert_called_once_with(module._KVIO_TP_GROUP_ERROR)


def test_nonowner_uses_its_own_mapped_address_for_initial_tail_reads():
    owner = manager(1)
    owner.offload_layer_names = ["layer"]
    owner.layer_name_to_offload_id = {"layer": 0}
    owner.topk_buffers_k = [torch.zeros((1, 4096, 1, 656), dtype=torch.int8)]
    owner.topk_buffers_v = [torch.empty((1, 4096, 1, 0), dtype=torch.int8)]
    owner.kvio_backend.remote_caches.return_value = (torch.empty((4, 128, 1, 656)), torch.empty(0))
    owner.kvio_backend.remote_address.return_value = 123456
    owner.tail_tags = owner.tail_valid = owner.tail_dirty = owner.tail_errors = torch.zeros((2, 1, 1, 2))
    owner.tail_origin = object()
    with patch("vllm_ascend.ops.triton.sparse_offload_plan.prepare_tail_pages") as prepare:
        owner.prepare_npu_tail_pages("layer", object())
    assert prepare.call_args.kwargs == {"host_address": 123456}
    owner.kvio_backend.remote_address.assert_called_once_with("layer", 0)


@pytest.mark.parametrize("failure", ["create", "attach"])
def test_shared_store_initialization_reports_failures_and_unlinks_owned_file(failure):
    owner = manager(0)
    owner.k_caches_cpu = [torch.zeros((1, 128, 1, 16), dtype=torch.uint8)]
    owner.v_caches_cpu = [torch.empty((1, 128, 1, 0), dtype=torch.uint8)]
    owner.offload_layer_names = ["layer"]
    payloads = []

    def broadcast(payload, src):
        payloads.append(payload)
        return payload

    def gather(output, local, *, group):
        output[:] = [local, "peer registration failed"]

    owner.tp_group.broadcast_object = broadcast
    create = KVIOSharedStore.create
    with (
        patch.object(
            KVIOSharedStore, "create", side_effect=RuntimeError("register failed") if failure == "create" else create
        ),
        patch.object(module.torch.distributed, "all_gather_object", side_effect=gather) as gathered,
        pytest.raises(RuntimeError, match="cold-store"),
    ):
        owner._create_kvio_shared_store(torch.device("cpu"))
    assert bool(gathered.call_count) == (failure == "attach")
    if failure == "attach":
        assert not Path(payloads[0]["path"]).exists()


def test_shared_store_budget_does_not_charge_a_replicated_hbm_cold_pool():
    specs, config, reserve = _make_memory_plan_inputs()
    config.additional_config = {"sparse_kv_offload_config": {"transfer_backend": "kvio", "kvio_mock": True}}
    config.parallel_config = SimpleNamespace(tensor_parallel_size=2)
    result = module.plan_sparse_kv_offload_memory(specs, config, 512 * 10, reserve + 2048 * 100, False)
    assert result.npu_limit_blocks == 10
    assert result.planned_device_bytes == result.final_num_blocks * 512


def test_shutdown_drops_borrowed_views_before_unmapping():
    owner = manager(0)
    owner.k_caches_cpu, owner.v_caches_cpu = [object()], [object()]

    def close(**options):
        assert options == {"unlink": False}
        assert owner.k_caches_cpu == owner.v_caches_cpu == []

    owner.kvio_backend.close.side_effect = close
    owner.close_kvio_backend()
    owner.kvio_backend.close.assert_called_once_with(unlink=False)
