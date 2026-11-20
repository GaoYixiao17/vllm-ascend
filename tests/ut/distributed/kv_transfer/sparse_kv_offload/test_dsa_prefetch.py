# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from contextlib import ExitStack, nullcontext
from dataclasses import make_dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.ascend_config import SparseKVOffloadConfig
from vllm_ascend.attention.indexer import AscendSFAIndexerBackend
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload import dsa_prefetch as module
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload import sparse_kv_offload_manager as manager_module
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.dsa_plan_backend import DsaAttentionInputs
from vllm_ascend.utils import AscendDeviceType


@pytest.mark.parametrize("backend", ["turbo_lookup", "fused_lookup_update"])
def test_prefetch_configuration_is_optional_and_device_only(backend):
    assert not SparseKVOffloadConfig().prefetch_indexshare_kv
    assert SparseKVOffloadConfig(lookup_backend=backend, prefetch_indexshare_kv=True).prefetch_indexshare_kv
    with pytest.raises(ValueError, match="NPU Lookup"):
        SparseKVOffloadConfig(lookup_backend="cpu", prefetch_indexshare_kv=True)


def inputs(backend, size=4):
    group = tuple(f"layer.{i}" for i in range(size))
    caches = [torch.empty((1, 128, 656), dtype=torch.int8) for _ in group]
    manager = SimpleNamespace(
        lookup_backend=backend,
        plan_backend=SimpleNamespace(npu_layer_groups={group[0]: group}),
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
def test_group_gathers_use_exact_plan_and_independent_ready_buffers(backend, control, group_size):
    manager, plan = inputs(backend, group_size)
    count = group_size - 1
    ready = [object() for _ in range(count)]
    done = [object() for _ in range(count)]
    gather = MagicMock(side_effect=ready)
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
        assert prefetch.consumer_plans.shape == (count, 8, 1, control + 16)
        prefetch.stream.record_event.side_effect = done
        assert prefetch.consume(plan.group[0], plan) is plan.membership
        last = prefetch.submit_group(plan.group[0], plan)
        assert last is (done[-1] if count else None)
        assert gather.call_count == count
        pointers = []
        for ordinal, call in enumerate(gather.call_args_list):
            args = call.args
            assert args[0] is plan.topk and args[1] is plan.membership
            assert args[4] is manager.topk_buffers_k[ordinal + 1]
            pointers.append(args[8].data_ptr())
            assert args[8].shape == plan.membership.shape
            assert args[9:] == (128, control, 32)
        assert len(set(pointers)) == count
        assert [call.args[0] for call in connector.call_args_list] == list(plan.group[1:])
        # All three copies are queued before any follower consumes its plan.
        assert set(prefetch.pending) == set(plan.group[1:])
        for ordinal, follower in enumerate(plan.group[1:]):
            assert prefetch.consume(follower, plan) is ready[ordinal]
            current.return_value.wait_event.assert_called_with(done[ordinal])
            assert prefetch.submit_group(follower, plan) is None
        assert not prefetch.pending
        assert gather.call_count == count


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
            prefetch.submit_group(plan.group[0], plan)
            raise RuntimeError("interrupted")
        current.return_value.wait_stream.assert_called_once_with(prefetch.stream)
        assert not prefetch.pending


@pytest.mark.parametrize("failed_copy", [0, 1, 2])
def test_interrupted_group_copy_is_registered_for_pool_reuse(failed_copy):
    manager, plan = inputs("turbo_lookup")
    gather = MagicMock(side_effect=[object()] * failed_copy + [RuntimeError("interrupted")])
    context = SimpleNamespace(capturing=True)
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
            try:
                prefetch.submit_group(plan.group[0], plan)
            finally:
                assert plan.group[failed_copy + 1] in prefetch.pending
        current.return_value.wait_stream.assert_called_once_with(prefetch.stream)
        assert not prefetch.pending


@pytest.mark.parametrize("pending", [False, True])
def test_interrupted_eager_transfer_is_drained_before_pool_reuse(pending):
    manager = object.__new__(manager_module.SparseKVOffloadManager)
    manager.tail_writeback_done = None
    manager.hidden_state_prefetch = None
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


@pytest.mark.parametrize("backend", ["sfa_offload", "npu_fused_sparse_attention_overlap", "gather_sfa"])
@pytest.mark.parametrize("enabled", [False, True])
def test_cache_registration_initializes_optional_prefetch(enabled, backend):
    cache = torch.empty((1, 128, 1, 16), dtype=torch.bfloat16)
    manager = MagicMock(
        lookup_backend="turbo_lookup",
        sparse_kv_offload_config=SimpleNamespace(
            prefetch_indexshare_kv=enabled,
            enable_prefetch_with_hidden_states=False,
            attention_backend=backend,
            use_gather_sfa=backend == "gather_sfa",
        ),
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
    assert prefetch.call_count == int(enabled or backend == "gather_sfa")
    assert (manager.legacy_overlap_plan is not None) == (backend == "npu_fused_sparse_attention_overlap")
    if enabled or backend == "gather_sfa":
        assert manager.indexshare_prefetch is prefetch.return_value


@pytest.mark.parametrize("backend,width", [("turbo_lookup", 2096), ("fused_lookup_update", 16400)])
def test_private_plan_budget_covers_all_mtp_rows(backend, width):
    assert 48 * module.indexshare_plan_width(backend) * torch.int16.itemsize == 48 * width * 2


@pytest.mark.parametrize(
    "backend,width,hidden",
    [("turbo_lookup", 2096, False), ("fused_lookup_update", 16400, False), ("turbo_lookup", 2096, True)],
)
@pytest.mark.parametrize("gather", [False, True])
def test_profile_budget_accounts_for_ready_plans(backend, width, hidden, gather):
    group = tuple(f"layer.{i}" for i in range(4))
    config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=65536, hf_text_config=SimpleNamespace(hidden_size=6144)),
        scheduler_config=SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=8),
        cache_config=SimpleNamespace(block_size=128),
    )
    options = SimpleNamespace(
        lookup_backend=backend,
        prefetch_indexshare_kv=True,
        enable_prefetch_with_hidden_states=hidden,
        use_gather_sfa=gather,
    )
    empty = torch.empty

    def cpu_empty(size, **kwargs):
        return empty(size, dtype=kwargs.get("dtype"), device="cpu")

    with (
        patch.object(manager_module, "allocate_kv_offload_topk_buffer_pair", return_value=(empty(0), empty(0))),
        patch.object(manager_module, "_npu_layer_groups", return_value={name: group for name in group}),
        patch.object(manager_module, "_npu_cache_geometry", return_value=(4, 16384, 16384)),
        patch.object(manager_module, "_npu_index_capacity", return_value=128 * 1024),
        patch.object(manager_module.torch, "empty", side_effect=cpu_empty),
    ):
        buffers = manager_module.allocate_kv_offload_topk_profile_buffers(
            {name: SimpleNamespace(store_on_host=True) for name in group}, config, options
        )
    assert buffers[-2 if hidden else -1][0].numel() == (3 + int(gather)) * 8 * width * torch.int16.itemsize


@pytest.mark.parametrize("exact", [False, True])
def test_hidden_prediction_does_not_require_follower_prefetch(exact):
    config = SparseKVOffloadConfig(
        lookup_backend="turbo_lookup", enable_prefetch_with_hidden_states=True, prefetch_indexshare_kv=exact
    )
    assert config.enable_prefetch_with_hidden_states
    assert config.prefetch_top_k == 2048
    assert config.prefetch_indexshare_kv == exact


@pytest.mark.parametrize("backend", ["cpu", "fused_lookup_update"])
def test_hidden_prediction_requires_split_lookup(backend):
    with pytest.raises(ValueError, match="split|turbo_lookup"):
        SparseKVOffloadConfig(lookup_backend=backend, enable_prefetch_with_hidden_states=True)


@pytest.mark.parametrize("budget", [0, 2049])
def test_prediction_budget_checks_candidate_count(budget):
    with pytest.raises(ValueError, match="prefetch_top_k"):
        SparseKVOffloadConfig(prefetch_top_k=budget)


def test_leader_consumption_preserves_master_miss_plan():
    predictor = object.__new__(module.DsaHiddenStatePrefetch)
    predictor.pending = {"owner": object()}
    shared = torch.tensor([-100], dtype=torch.int16)
    leader = torch.tensor([100], dtype=torch.int16)
    plan = SimpleNamespace(membership=shared, leader_membership=leader)
    assert predictor.consume("owner", plan) is leader
    assert shared.tolist() == [-100]
    assert not predictor.pending


@pytest.mark.parametrize("captured", [False, True])
def test_prediction_key_reads_join_before_real_key_writes(captured):
    predictor = object.__new__(module.DsaHiddenStatePrefetch)
    generation = object() if captured else None
    event = MagicMock()
    predictor.pending = {"target": SimpleNamespace(keys_read=event, capture_generation=generation)}
    predictor.manager = SimpleNamespace(plan_backend=SimpleNamespace(_capture_generation=lambda: generation))
    with patch.object(module.torch_npu.npu, "current_stream") as current:
        predictor.before_layer("source")
        current.return_value.wait_event.assert_not_called()
        predictor.before_layer("target")
        current.return_value.wait_event.assert_called_once_with(event)


@pytest.mark.parametrize("interrupted", [False, True])
def test_prediction_uses_history_only_and_one_miss_gather_without_maintain(interrupted):
    predictor = object.__new__(module.DsaHiddenStatePrefetch)
    predictor.pending = {}
    predictor.stream, predictor.transfer_stream = MagicMock(), MagicMock()
    predictor.topk = 2
    predictor.pairs = {"source": "target"}
    fields = ("actual_seq_lengths_query", "actual_seq_lengths_key", "cos", "sin")
    metadata_type = make_dataclass("IndexerMetadata", fields)
    indexer_metadata = metadata_type(
        torch.tensor([4, 8]), torch.tensor([100, 200]), torch.zeros(8, 1), torch.zeros(8, 1)
    )
    indexer = MagicMock()
    impl = SimpleNamespace(
        indexer=SimpleNamespace(impl=indexer),
        layerwise_kv_cache_hook=None,
        _get_indexer_attn_metadata=lambda: indexer_metadata,
    )
    target = module._PredictionTarget(
        impl, 2.0, 1.0, 0, torch.empty(8, 1, 2096, dtype=torch.int16), torch.empty(8, 2048, dtype=torch.int32)
    )
    predictor.targets = {"target": target}
    metadata = SimpleNamespace(
        num_prefills=0,
        num_decode_tokens=8,
        token_to_req=torch.tensor([0] * 4 + [1] * 4),
        req_ids_tensor=torch.tensor([1, 2]),
        block_table=torch.zeros(2, 2, dtype=torch.int32),
        cum_query_lens=torch.tensor([4, 8]),
        seq_lens=torch.tensor([100, 200]),
    )
    common = DsaAttentionInputs(*(torch.empty(8) for _ in range(6)))
    plan = SimpleNamespace(
        topk=torch.empty(8, 2048), membership=torch.empty(8, 1, 2096), common_inputs=common, control_offset=2080
    )
    backend = MagicMock()
    backend._capture_generation.return_value = None
    backend.prepare_npu_prediction_plan.return_value = plan
    predictor.manager = SimpleNamespace(
        npu_width=4,
        plan_backend=backend,
        block_size=128,
        get_fused_overlap_cpu_kv_inputs=MagicMock(return_value=(torch.empty(1), torch.empty(0))),
        topk_buffers_k=[torch.empty(1)],
        topk_buffers_v=[torch.empty(0)],
    )
    context = SimpleNamespace(capturing=False, attn_metadata={"target": metadata})
    candidates = torch.arange(8).view(2, 1, 4)
    hidden = torch.arange(24, dtype=torch.float32).reshape(8, 3)
    last_follower = object()
    with (
        patch.object(module, "get_forward_context", return_value=context),
        patch.object(module, "wait_for_kv_layer_from_connector"),
        patch.object(module.torch_npu.npu, "current_stream"),
        patch.object(module.torch_npu.npu, "stream", return_value=nullcontext()),
        patch.object(module.DsaHiddenStatePrefetch, "_query_lora", return_value=torch.empty(2, 1)),
        patch.object(indexer, "compute_topk", return_value=candidates) as compute_topk,
        patch.object(module.torch.ops._C_ascend, "dsa_kv_gather", create=True) as gather,
        patch.object(torch.Tensor, "record_stream"),
    ):
        if interrupted:
            gather.side_effect = RuntimeError("transfer interrupted")
            with pytest.raises(RuntimeError, match="transfer interrupted"):
                predictor.start("source", hidden)
                gather.assert_not_called()
                predictor.submit_transfer("source", after_event=last_follower)
        else:
            predictor.start("source", hidden)
            gather.assert_not_called()
            predictor.submit_transfer("source", after_event=last_follower)
    predictor.transfer_stream.wait_event.assert_any_call(last_follower)
    predictor.transfer_stream.wait_event.assert_any_call(predictor.pending["target"].plan_ready)
    assert compute_topk.call_args.args[2].actual_seq_lengths_key.tolist() == [96, 196]
    assert indexer_metadata.actual_seq_lengths_key.tolist() == [100, 200]
    torch.testing.assert_close(compute_topk.call_args.args[0], hidden[[0, 4]] * 2 + 1)
    assert compute_topk.call_args.args[2].actual_seq_lengths_query.tolist() == [1, 2]
    indexer.write_cache.assert_not_called()
    backend._maintain_npu_plan.assert_not_called()
    backend._submit_npu_maintain.assert_not_called()
    assert gather.call_args.args[1] is plan.membership
    assert gather.call_args.args[4] is predictor.manager.topk_buffers_k[0]
    assert gather.call_args.args[9:] == (128, 2080, 32)
    assert predictor.pending["target"].plan is plan
    indices = backend.prepare_npu_prediction_plan.call_args.args[1]
    torch.testing.assert_close(indices[:, :2], candidates.reshape(2, 4)[:, :2].int())
    assert bool((indices[:, 2:] == -1).all())


@pytest.mark.parametrize("device", [AscendDeviceType.A3, AscendDeviceType.A5])
@pytest.mark.parametrize("backend", ["turbo_lookup", "fused_lookup_update"])
def test_npu_lookup_selects_soc_kernel_without_a5_config_gate(device, backend):
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(index_topk=2048), max_model_len=65536),
        speculative_config=SimpleNamespace(num_speculative_tokens=3),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1, decode_context_parallel_size=1, pipeline_parallel_size=1
        ),
        kv_transfer_config=SimpleNamespace(is_kv_consumer=True, kv_connector_extra_config={}),
        use_v2_model_runner=False,
    )
    with patch("vllm_ascend.ascend_config.get_ascend_device_type", return_value=device):
        result = SparseKVOffloadConfig.from_additional_config(
            config,
            dict(
                enabled=True,
                lookup_backend=backend,
                keep_device_kv_cache=False,
                enable_prefetch_with_hidden_states=backend == "turbo_lookup",
            ),
        )
    assert result.lookup_backend == backend


@pytest.mark.parametrize("pending", [False, True])
def test_incomplete_prediction_capture_resets_slots_after_join(pending):
    predictor = object.__new__(module.DsaHiddenStatePrefetch)
    predictor.pending = {"target": object()} if pending else {}
    predictor.manager = SimpleNamespace(plan_backend=SimpleNamespace(npu_capture_needs_reset=False))
    predictor.stream, predictor.transfer_stream = object(), object()
    with patch.object(module.torch_npu.npu, "current_stream") as current:
        predictor._join_pending()
    assert [call.args[0] for call in current.return_value.wait_stream.call_args_list] == [
        predictor.stream,
        predictor.transfer_stream,
    ]
    assert predictor.manager.plan_backend.npu_capture_needs_reset is pending
    assert not predictor.pending


@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize("torch_indexer", [False, True])
def test_prediction_selection_reuses_device_dispatch_without_key_writes(quantized, torch_indexer):
    hidden, query = object(), object()
    metadata = SimpleNamespace(actual_seq_lengths_query=object(), actual_seq_lengths_key=object())
    operands = tuple(object() for _ in range(4))
    indexer = SimpleNamespace(
        prepare_query=MagicMock(return_value=operands),
        k_cache=SimpleNamespace(kv_cache=object()),
        enable_sparse_li_c8=quantized,
        use_torch_npu_lightning_indexer=torch_indexer,
        write_cache=MagicMock(),
        forward_k=MagicMock(),
    )
    with patch("vllm_ascend.attention.indexer.DeviceOperator.indexer_select_post_process") as select:
        result = AscendSFAIndexerBackend.compute_topk(indexer, hidden, query, metadata)
    indexer.prepare_query.assert_called_once_with(hidden, query, metadata, weights=None)
    select.assert_called_once_with(
        *operands,
        indexer.k_cache.kv_cache,
        0,
        1,
        metadata,
        metadata.actual_seq_lengths_query,
        metadata.actual_seq_lengths_key,
        quantized,
        torch_indexer,
    )
    assert result is select.return_value
    indexer.write_cache.assert_not_called()
    indexer.forward_k.assert_not_called()


@pytest.mark.parametrize("size", [1, 4])
@pytest.mark.parametrize("predicted", [False, True])
def test_leader_gather_uses_private_ready_storage_and_formal_plan(size, predicted):
    manager, plan = inputs("turbo_lookup", size)
    manager.sparse_kv_offload_config = SparseKVOffloadConfig(
        lookup_backend="turbo_lookup",
        prefetch_indexshare_kv=True,
        enable_prefetch_with_hidden_states=True,
        attention_backend="gather_sfa",
    )
    private = torch.ones_like(plan.membership) if predicted else plan.membership
    with (
        patch.object(module.torch_npu.npu, "Stream"),
        patch.object(module.torch.ops._C_ascend, "dsa_kv_gather", create=True) as gather,
    ):
        prefetch = module.DsaIndexSharePrefetch(manager)
        output = prefetch.gather_leader(plan.group[0], plan, private)
        assert output is gather.return_value
        args = gather.call_args.args
        assert args[0] is plan.topk and args[1] is private
        assert args[8].data_ptr() == prefetch.leader_consumer_plan.data_ptr()
        assert args[8].data_ptr() != private.data_ptr()
        assert args[8].shape == plan.membership.shape
        assert args[2] is plan.common_inputs.stable_prefix_lens
        assert args[3] is plan.common_inputs.full_kv_block_table
        if size > 1:
            with pytest.raises(ValueError, match="group leader"):
                prefetch.gather_leader(plan.group[1], plan, private)


@pytest.mark.parametrize("device", [AscendDeviceType.A3, AscendDeviceType.A5])
@pytest.mark.parametrize("attention", ["gather_sfa"])
def test_explicit_gather_backend_preconditions(device, attention):
    vc = SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype="bfloat16"),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(index_topk=2048), max_model_len=65536),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1, decode_context_parallel_size=1, pipeline_parallel_size=1
        ),
        kv_transfer_config=SimpleNamespace(is_kv_consumer=True, kv_connector_extra_config={}),
        speculative_config=None,
        use_v2_model_runner=False,
    )
    with patch("vllm_ascend.ascend_config.get_ascend_device_type", return_value=device):
        config = SparseKVOffloadConfig.from_additional_config(
            vc,
            dict(
                enabled=True,
                lookup_backend="turbo_lookup",
                attention_backend=attention,
                prefetch_indexshare_kv=True,
                enable_prefetch_with_hidden_states=True,
            ),
        )
    assert config.use_gather_sfa
    assert config.attention_backend == attention


@pytest.mark.parametrize("backend,dtype", [("sfa_offload_opt", "int8"), ("npu_fused_sparse_attention_overlap", "auto")])
@pytest.mark.parametrize("indexshare", [False, True])
def test_hidden_prefetch_accepts_explicit_fused_backends(backend, dtype, indexshare):
    vc = SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype=dtype),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(index_topk=2048), max_model_len=65536),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1, decode_context_parallel_size=1, pipeline_parallel_size=1
        ),
        kv_transfer_config=SimpleNamespace(is_kv_consumer=True, kv_connector_extra_config={}),
        speculative_config=SimpleNamespace(num_speculative_tokens=3),
        use_v2_model_runner=False,
    )
    with patch("vllm_ascend.ascend_config.get_ascend_device_type", return_value=AscendDeviceType.A3):
        options = SparseKVOffloadConfig.from_additional_config(
            vc,
            dict(
                enabled=True,
                lookup_backend="turbo_lookup",
                attention_backend=backend,
                enable_prefetch_with_hidden_states=True,
                prefetch_indexshare_kv=indexshare,
            ),
        )
    assert not options.use_gather_sfa
    assert options.attention_backend == backend


@pytest.mark.parametrize("indexshare", [False, True])
def test_legacy_fused_rejects_packed_kv_before_launch(indexshare):
    options = SparseKVOffloadConfig(
        enabled=True,
        lookup_backend="turbo_lookup",
        attention_backend="npu_fused_sparse_attention_overlap",
        prefetch_indexshare_kv=indexshare,
        enable_prefetch_with_hidden_states=True,
    )
    with pytest.raises(ValueError, match="requires FP16/BF16 KV"):
        options._validate_preconditions(
            SimpleNamespace(kv_transfer_config=None, cache_config=SimpleNamespace(cache_dtype="int8"))
        )


@pytest.mark.parametrize("indexshare", [False, True])
@pytest.mark.parametrize("hidden", [False, True])
@pytest.mark.parametrize(
    "attention", ["gather_sfa", "sfa_offload", "sfa_offload_opt", "npu_fused_sparse_attention_overlap"]
)
def test_attention_selection_is_independent_of_prefetch(indexshare, hidden, attention):
    config = SparseKVOffloadConfig(
        lookup_backend="turbo_lookup",
        attention_backend=attention,
        prefetch_indexshare_kv=indexshare,
        enable_prefetch_with_hidden_states=hidden,
    )
    assert config.use_gather_sfa == (attention == "gather_sfa")


def test_gather_backend_rejects_cpu_lookup():
    with pytest.raises(ValueError, match="gather_sfa requires an NPU Lookup"):
        SparseKVOffloadConfig(lookup_backend="cpu", attention_backend="gather_sfa")


@pytest.mark.parametrize("hidden", [False, True])
def test_explicit_gather_without_indexshare_copies_each_layer_without_prefetch(hidden):
    manager, plan = inputs("turbo_lookup")
    manager.sparse_kv_offload_config = SparseKVOffloadConfig(
        lookup_backend="turbo_lookup", attention_backend="gather_sfa", enable_prefetch_with_hidden_states=hidden
    )
    with (
        patch.object(module.torch_npu.npu, "Stream"),
        patch.object(module.torch.ops._C_ascend, "dsa_kv_gather", create=True) as gather,
    ):
        state = module.DsaIndexSharePrefetch(manager)
        assert not state.prefetch_enabled
        assert state.consumer_plans.shape[0] == 0
        for layer in plan.group:
            state.gather_layer(layer, plan, plan.membership)
            assert state.submit_group(layer, plan) is None
        assert gather.call_count == len(plan.group)
        assert not state.pending
