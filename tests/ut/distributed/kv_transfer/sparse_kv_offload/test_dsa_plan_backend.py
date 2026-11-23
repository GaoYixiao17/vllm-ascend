# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.distributed.kv_transfer.sparse_kv_offload import dsa_plan_backend as plan_module
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload import sparse_kv_offload_manager as manager_module
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.dsa_plan_backend import (
    DsaPlanBackend,
    _npu_cache_geometry,
    _npu_index_capacity,
)


def make_backend(name="fused_lookup_update"):
    model = SimpleNamespace(
        hf_text_config=SimpleNamespace(num_hidden_layers=4, index_topk_freq=4, index_skip_topk_offset=1),
        max_model_len=131072,
    )
    config = SimpleNamespace(speculative_config=SimpleNamespace(num_speculative_tokens=3))
    geometry = _npu_cache_geometry(config, 128, name)
    caches = [torch.empty((2, geometry[2], 1), dtype=torch.int8) for _ in range(4)]
    layers = [f"model.layers.{layer}.self_attn" for layer in range(4)]
    return DsaPlanBackend(
        model_config=model,
        lookup_backend=name,
        block_size=128,
        geometry=geometry,
        pool_capacity=2,
        max_num_topk_rows=8,
        layer_names=layers,
        topk_buffers_k=caches,
        topk_buffers_v=caches,
        tp_rank=0,
        async_maintain=False,
        device=torch.device("cpu"),
    )


@pytest.mark.parametrize(
    ("max_model_len", "capacity"),
    [(131072, 131072), (135000, 147456), (1024000, 1032192)],
)
def test_npu_index_capacity_uses_lookup_tile_alignment(max_model_len, capacity):
    assert _npu_index_capacity(max_model_len) == capacity


@pytest.mark.parametrize(
    ("max_model_len", "capacity"),
    [(65536, 131072), (131072, 131072), (135000, 147456), (1024000, 1032192), (1048576, 1048576)],
)
def test_fused_lookup_scales_index_capacity_for_long_context(max_model_len, capacity):
    assert _npu_index_capacity(max_model_len, "fused_lookup_update") == capacity


@pytest.mark.parametrize("name", ["turbo_lookup", "fused_lookup_update"])
def test_request_reentry_resets_state_after_all_dependencies(name):
    backend = make_backend(name)
    assert backend.assign_npu_request_pools(["a", "b"]) == [1, 2]
    assert backend.assign_npu_request_pools(["b", "a"]) == [2, 1]
    state = next(iter(backend.npu_states.values()))
    state.index[0, 4] = 2
    state.reverse[0, 2] = 4
    state.maintain_done, state.payload_ready = object(), object()
    events = (state.maintain_done, state.payload_ready)
    stream = MagicMock()
    with patch.object(plan_module.torch_npu.npu, "current_stream", return_value=stream):
        assert backend.assign_npu_request_pools(["b", "c"]) == [2, 1]
    assert [call.args[0] for call in stream.wait_event.call_args_list] == list(events)
    assert state.maintain_done is None and state.payload_ready is None
    assert (state.index[0] == -1).all()
    assert torch.equal(state.free_slots[0], backend.npu_initial_free_slots)
    if name == "fused_lookup_update":
        assert (state.reverse[0, 8192:] == -2).all()
        assert state.free_head[0, 3] == 2048
    else:
        assert (state.reverse[0] == -1).all()
        assert (state.free_head[0] == 0).all()


@pytest.mark.parametrize("requests", [["a", "a"], ["a", "b", "c"]])
def test_invalid_requests_do_not_mutate_pool_assignment(requests):
    backend = make_backend()
    with pytest.raises(ValueError, match="unique request IDs"):
        backend.assign_npu_request_pools(requests)
    assert backend.npu_request_pools == {}


def test_capture_dummy_state_reset_waits_for_payload_before_reuse():
    backend = make_backend()
    backend.assign_npu_request_pools(["old"])
    backend.npu_capture_needs_reset = True
    state = next(iter(backend.npu_states.values()))
    state.payload_ready = object()
    event = state.payload_ready
    stream = MagicMock()
    with patch.object(plan_module.torch_npu.npu, "current_stream", return_value=stream):
        assert backend.assign_npu_request_pools(["new"]) == [1]
    stream.wait_event.assert_called_once_with(event)
    stream.synchronize.assert_called_once()
    assert backend.npu_request_pools == {"new": 0}
    assert not backend.npu_capture_needs_reset


def test_capability_check_requires_lookup_update_entry():
    legacy_only = SimpleNamespace(npu_fused_sparse_attention_overlap=object())
    with (
        patch.object(plan_module.torch.ops, "_C_ascend", legacy_only),
        pytest.raises(RuntimeError, match="dsa_lookup_update"),
    ):
        DsaPlanBackend.validate_operators("fused_lookup_update")


def test_both_lookup_backends_share_plan_with_followers():
    for name in ("turbo_lookup", "fused_lookup_update"):
        backend = make_backend(name)
        layer = "model.layers.1.self_attn"
        group = backend.npu_layer_groups[layer]
        plan = SimpleNamespace(group=group, next_layer=1, topk=torch.empty(4, 2048))
        context = SimpleNamespace(_npu_sparse_offload_plans={group[0]: plan}, capturing=False)
        with patch.object(plan_module, "get_forward_context", return_value=context):
            args = (layer, plan.topk, torch.empty(1), torch.empty(1), torch.empty(1))
            if name == "turbo_lookup":
                actual = backend.prepare_npu_fused_plan(*args, torch.empty(1, 1))
            else:
                actual = backend.prepare_fused_lookup_update_plan(*args, torch.empty(4), torch.empty(1, 1))
        assert actual is plan


def test_capture_finalizer_joins_only_its_maintain_dependency():
    backend = make_backend("turbo_lookup")
    state = next(iter(backend.npu_states.values()))
    event = object()
    plan = SimpleNamespace(group=("owner",), next_layer=0, state=state, maintain_done=event)
    finalizers = MagicMock()
    context = SimpleNamespace(
        capturing=True, _graph_capture_finalizers=finalizers, _npu_sparse_offload_plans={"owner": plan}
    )
    stream = MagicMock()
    with (
        patch.object(plan_module, "get_forward_context", return_value=context),
        patch.object(plan_module.torch_npu.npu, "current_stream", return_value=stream),
    ):
        backend.finish_npu_fused_layer("owner", plan)
        assert state.maintain_done is event
        assert state.payload_ready is None
        stream.wait_event.assert_not_called()
        finalizer, *args = finalizers.callback.call_args.args
        finalizer(*args)
        stream.wait_event.assert_called_once_with(event)
        assert state.maintain_done is None
        finalizer(*args)
        stream.wait_event.assert_called_once()
    assert context._npu_sparse_offload_plans == {}


def test_eager_group_completion_joins_maintain_after_last_reader():
    backend = make_backend("turbo_lookup")
    state = next(iter(backend.npu_states.values()))
    event = object()
    plan = SimpleNamespace(group=("owner", "follower"), next_layer=0, state=state, maintain_done=event)
    context = SimpleNamespace(capturing=False, _npu_sparse_offload_plans={"owner": plan})
    stream = MagicMock()
    with (
        patch.object(plan_module, "get_forward_context", return_value=context),
        patch.object(plan_module.torch_npu.npu, "current_stream", return_value=stream),
        patch.object(plan_module, "is_mtp_layer", return_value=False),
    ):
        backend.finish_npu_fused_layer("owner", plan)
        stream.wait_event.assert_not_called()
        backend.finish_npu_fused_layer("follower", plan)
        stream.wait_event.assert_called_once_with(event)
    assert state.payload_ready is None
    assert context._npu_sparse_offload_plans == {}


@pytest.mark.parametrize("capturing", [False, True])
def test_fused_lookup_joins_payload_before_mutating_metadata(capturing):
    backend = make_backend()
    backend.assign_npu_request_pools(["a", "b"])
    layer = "model.layers.0.self_attn"
    state = backend.npu_states[layer]
    event = MagicMock()
    state.payload_ready = event
    context = SimpleNamespace(capturing=capturing)
    stream = MagicMock()

    def checked_kernel(*args):
        assert state.payload_ready is None
        if capturing:
            event.synchronize.assert_called_once()
            stream.wait_event.assert_not_called()
        else:
            stream.wait_event.assert_called_once_with(event)
            event.synchronize.assert_not_called()
        raise RuntimeError("checked lookup dependency")

    with (
        patch.object(plan_module, "get_forward_context", return_value=context),
        patch.object(plan_module.torch_npu.npu, "current_stream", return_value=stream),
        patch.object(
            plan_module.torch.ops._C_ascend,
            "dsa_lookup_update",
            side_effect=checked_kernel,
            create=True,
        ),
        pytest.raises(RuntimeError, match="checked lookup dependency"),
    ):
        backend.prepare_fused_lookup_update_plan(
            layer,
            torch.empty(8, 2048),
            torch.tensor([4, 8]),
            torch.tensor([1, 2]),
            torch.tensor([4096, 4096]),
            torch.empty(8),
            torch.empty(2, 32),
        )


@pytest.mark.parametrize("cache_dtype", [torch.bfloat16, torch.int8, torch.float8_e4m3fn])
def test_turbo_lookup_uses_compact_plan_for_all_cache_dtypes(cache_dtype):
    backend = make_backend("turbo_lookup")
    backend.topk_buffers_k = [torch.empty_like(cache, dtype=cache_dtype) for cache in backend.topk_buffers_k]
    enable_c8 = cache_dtype in (torch.int8, torch.float8_e4m3fn)
    rows, tokens, columns = 8, 8, 32
    history = torch.zeros((rows, 2048), dtype=torch.int32)
    membership = torch.zeros((tokens, 2096), dtype=torch.int16)
    packed = torch.zeros(rows * (2048 + 6) + tokens * (2048 + 7 + columns), dtype=torch.int32)
    context = SimpleNamespace(capturing=False)
    with (
        patch.object(plan_module, "get_forward_context", return_value=context),
        patch.object(
            plan_module.torch.ops._C_ascend,
            "dsa_lookup_prepare_plan",
            return_value=(history, membership, packed),
            create=True,
        ) as lookup,
    ):
        plan = backend.prepare_npu_fused_plan(
            "model.layers.0.self_attn",
            torch.empty(tokens, 2048, dtype=torch.int32),
            torch.tensor([4, 8]),
            torch.tensor([1, 2]),
            torch.tensor([4096, 4096]),
            torch.empty(2, columns, dtype=torch.int32),
        )
    assert lookup.call_args.args[-2] is True
    assert lookup.call_args.args[-1] == 0
    assert plan.control_offset == 2080
    assert plan.resident_slots is history
    assert plan.membership.shape == (tokens, 1, 2096)
    assert plan.block_status.data_ptr() == backend.npu_fused_block_status.data_ptr()
    assert (plan.resident_layout is not None) == enable_c8
    if enable_c8:
        assert plan.resident_layout[0] is None
        assert plan.resident_layout[2].data_ptr() == backend.npu_qsfa_cache_lengths.data_ptr()


@pytest.mark.parametrize("phase", [0, 1, 2])
def test_prediction_uses_device_transactions_and_private_leader_plan(phase):
    backend = make_backend("turbo_lookup")
    layer = "model.layers.0.self_attn"
    if phase == 2:
        backend.prediction_targets = frozenset((layer,))
    rows, tokens, columns = 8, 8, 33
    base_size = rows * 2054 + tokens * (2055 + columns)
    size = (base_size + 7) // 8 * 8 + tokens * 1048 if phase == 2 else base_size
    packed = torch.arange(size, dtype=torch.int32)
    membership = torch.zeros((tokens, 2096), dtype=torch.int16)
    arguments = (
        layer,
        torch.zeros(tokens, 2048, dtype=torch.int32),
        torch.tensor([4, 8]),
        torch.tensor([1, 2]),
        torch.tensor([4096, 4096]),
        torch.zeros(2, columns, dtype=torch.int32),
    )
    context = SimpleNamespace(capturing=False)
    backend.npu_maintain_stream = object()
    with (
        patch.object(plan_module, "get_forward_context", return_value=context),
        patch.object(
            plan_module.torch.ops._C_ascend,
            "dsa_lookup_prepare_plan",
            return_value=(arguments[1], membership, packed),
            create=True,
        ) as lookup,
        patch.object(backend, "_submit_npu_maintain") as maintain,
        patch.object(torch.Tensor, "cpu", side_effect=AssertionError("unexpected host read")),
    ):
        build = backend.prepare_npu_prediction_plan if phase == 1 else backend.prepare_npu_fused_plan
        plan = build(*arguments)
    assert lookup.call_args.args[-1] == phase
    assert maintain.call_count == (phase != 1)
    assert plan.common_inputs.full_kv_block_table.shape == (tokens, columns)
    if phase == 2:
        assert plan.leader_membership.shape == plan.membership.shape
        assert plan.leader_membership.data_ptr() != plan.membership.data_ptr()
        assert plan.leader_membership.untyped_storage().data_ptr() == packed.untyped_storage().data_ptr()
    else:
        assert plan.leader_membership is None


@pytest.mark.parametrize("mtp", range(4))
@pytest.mark.parametrize("name", ["turbo_lookup", "fused_lookup_update"])
def test_cache_layout_keeps_two_tail_pages_outside_lookup(mtp, name):
    config = SimpleNamespace(speculative_config=SimpleNamespace(num_speculative_tokens=mtp))
    width, slots, stride = _npu_cache_geometry(config, 128, name)
    assert width == mtp + 1
    assert slots == 8192 + (1 if name == "fused_lookup_update" else width) * 2048
    assert stride == slots + 3 * 128


@pytest.mark.parametrize("draft_index", [None, 0, 1, 2])
def test_turbo_slots_use_actual_positions(draft_index):
    backend = make_backend("turbo_lookup")
    common = SimpleNamespace(positions=torch.tensor([126, 127, 128, 129]))
    backend.prepare_fused_positions = MagicMock(return_value=object())
    output = backend.prepare_turbo_host_slots(common, 4, draft_index)
    backend.prepare_fused_positions.assert_called_once_with(common, common.positions, common.positions, 4, draft_index)
    assert output is backend.prepare_fused_positions.return_value


@pytest.mark.parametrize("draft_index", [None, 0, 1, 2])
def test_fused_positions_publish_separate_stable_slots(draft_index):
    backend = make_backend()
    common = SimpleNamespace(
        num_reqs=2,
        token_to_req=torch.tensor([0, 0, 0, 0, 1, 1, 1, 1]),
        req_ids_tensor=torch.tensor([2, 1]),
        query_start_loc=torch.tensor([0, 4, 8]),
        positions=torch.arange(8),
        offload_prolog_slot_mapping=None,
    )
    output = torch.empty_like(common.positions)

    def fill(source, previous, positions, args, actual, **kwargs):
        assert source is common.positions and previous is common.positions
        assert positions is output and actual == 8
        args[0].fill_(123)
        return args[0]

    with patch(
        "vllm_ascend.ops.triton.sparse_offload_plan.prepare_positions_and_prolog_slots",
        side_effect=fill,
    ) as fused:
        slots = backend.prepare_fused_positions(common, common.positions, output, 8, draft_index)
    assert fused.call_count == 1
    assert common.offload_prolog_slot_mapping is slots
    assert slots.data_ptr() == backend.npu_prolog_slot_buffers[draft_index].data_ptr()


def test_host_pool_snapshot_survives_next_batch_upload():
    starts = SimpleNamespace(cpu=torch.tensor([0, 2, 4]))

    def buffer(n):
        value = torch.zeros(n, dtype=torch.int64)
        return SimpleNamespace(cpu=value, np=value.numpy(), copy_to_gpu=MagicMock())

    pools, mapping = buffer(2), buffer(4)
    owner = SimpleNamespace(
        lookup_backend="turbo_lookup", assign_npu_request_pools=MagicMock(side_effect=[[2, 1], [1, 2]])
    )
    with patch.object(manager_module, "_SPARSE_KV_OFFLOAD_MANAGER", owner):
        first = manager_module.update_sparse_kv_offload_metadata(4, 2, 4, 2, ["a", "b"], starts, pools, mapping)
        second = manager_module.update_sparse_kv_offload_metadata(4, 2, 4, 2, ["b", "c"], starts, pools, mapping)
    assert first.tolist() == [2, 1]
    assert second.tolist() == [1, 2]
    assert first.data_ptr() != pools.cpu.data_ptr()


def test_tail_pool_reentry_preserves_active_request_and_resets_new_owner():
    backend = make_backend("turbo_lookup")
    owner = manager_module.SparseKVOffloadManager.__new__(manager_module.SparseKVOffloadManager)
    owner.plan_backend = backend
    owner.indexshare_prefetch = owner.hidden_state_prefetch = None
    owner.num_layers, owner.npu_pool_capacity, owner.block_size = 4, 2, 128
    owner.addr_k_bases = owner.addr_v_bases = owner.gvas_k_bases = owner.gvas_v_bases = [0] * 4
    owner._initialize_tail_pages(torch.device("cpu"))
    assert owner.assign_npu_request_pools(["a", "b"]) == [1, 2]
    owner.tail_tags.fill_(5)
    owner.tail_valid.fill_(1)
    owner.tail_dirty.fill_(1)
    owner.tail_origin.fill_(123)
    owner.tail_confirmed.fill_(123)
    writeback_done = MagicMock()
    owner.tail_writeback_done = writeback_done
    assert owner.assign_npu_request_pools(["b", "a"]) == [2, 1]
    assert (owner.tail_tags == 5).all()
    writeback_done.synchronize.assert_not_called()
    assert owner.assign_npu_request_pools(["b", "c"]) == [2, 1]
    assert (owner.tail_tags[:, :, 0] == -1).all()
    assert (owner.tail_valid[:, :, 0] == 0).all()
    assert (owner.tail_dirty[:, :, 0] == 0).all()
    assert owner.tail_origin[0] == -1
    assert owner.tail_confirmed[0] == 0
    assert owner.tail_confirmed[1] == 123
    assert (owner.tail_tags[:, :, 1] == 5).all()
    assert owner.tail_origin[1] == 123
    writeback_done.synchronize.assert_called_once()


def test_selected_attention_operator_is_required():
    available = SimpleNamespace(dsa_lookup_update=object(), sfa_offload_opt=object())
    with patch.object(plan_module.torch.ops, "_C_ascend", available):
        DsaPlanBackend.validate_operators("fused_lookup_update", "sfa_offload_opt")
        with pytest.raises(RuntimeError, match="sfa_offload$"):
            DsaPlanBackend.validate_operators("fused_lookup_update")


@pytest.mark.parametrize(
    "dtype,attention", [("int8", "npu_kv_quant_sparse_flash_attention"), ("auto", "npu_sparse_flash_attention")]
)
def test_dual_prefetch_operator_probe_does_not_require_fused_attention(dtype, attention):
    available = SimpleNamespace(dsa_lookup_prepare_plan=object(), dsa_maintain=object(), dsa_kv_gather=object())
    setattr(available, attention, object())
    with patch.object(torch.ops, "_C_ascend", available):
        DsaPlanBackend.validate_operators("turbo_lookup", "sfa_offload_opt", use_gather_sfa=True, cache_dtype=dtype)
        delattr(available, "dsa_kv_gather")
        DsaPlanBackend.validate_operators("turbo_lookup", use_gather_sfa=True, cache_dtype=dtype)
        delattr(available, attention)
        with pytest.raises(RuntimeError, match=attention):
            DsaPlanBackend.validate_operators("turbo_lookup", use_gather_sfa=True, cache_dtype=dtype)


@pytest.mark.parametrize(
    ("device", "lookup", "allowed"),
    [
        ("A3", "cpu", True),
        ("A3", "turbo_lookup", True),
        ("A5", "turbo_lookup", True),
        ("A5", "fused_lookup_update", True),
        ("A5", "cpu", False),
        ("A2", "turbo_lookup", False),
    ],
)
def test_manager_factory_accepts_a5_turbo_lookup(monkeypatch, device, lookup, allowed):
    monkeypatch.setattr(manager_module, "_SPARSE_KV_OFFLOAD_MANAGER", None)
    monkeypatch.setattr(
        manager_module, "get_ascend_device_type", lambda: getattr(manager_module.AscendDeviceType, device)
    )
    factory = MagicMock()
    monkeypatch.setattr(manager_module, "SparseKVOffloadManager", factory)
    config = SimpleNamespace(lookup_backend=lookup)
    if allowed:
        result = manager_module.init_sparse_kv_offload_manager(None, None, config)
        assert result is factory.return_value
        assert manager_module.init_sparse_kv_offload_manager(None, None, config) is result
        factory.assert_called_once_with(None, None, config)
    else:
        with pytest.raises(RuntimeError, match="requires A3"):
            manager_module.init_sparse_kv_offload_manager(None, None, config)
        factory.assert_not_called()


@pytest.mark.parametrize("tp_rank", [0, 1])
@pytest.mark.parametrize("value_bytes", [0, 64])
def test_colocated_packed_allocation_omits_zero_byte_value(tp_rank, value_bytes):
    def allocate(numel, alignment):
        assert numel > 0
        return torch.empty(numel, dtype=torch.int8)

    allocator = MagicMock(side_effect=allocate)
    with patch.object(
        manager_module, "empty_aligned_int8_cpu_tensors", return_value=(torch.empty(656), torch.empty(0))
    ):
        key, value, _, _, total = manager_module.allocate_kv_cache_tensors_for_sparse_kv_offload(
            656, value_bytes, 64, tp_rank, True, allocator
        )
    assert key.numel() == 656
    assert value.numel() == value_bytes
    assert value.dtype == key.dtype and value.device == key.device
    assert total == 656 + value_bytes
    assert allocator.call_count == (2 if value_bytes else 1)


@pytest.mark.parametrize("dtype", [torch.int8, torch.float8_e4m3fn])
def test_restore_packed_host_view_keeps_dtype_and_byte_geometry(dtype):
    manager = manager_module.SparseKVOffloadManager.__new__(manager_module.SparseKVOffloadManager)
    backing = torch.empty((3, 4, 1, 328), dtype=torch.bfloat16)
    manager._restore_bfloat16_tensor = MagicMock(return_value=backing)
    restored = manager._restore_offload_tensor(backing.data_ptr(), [3, 4, 1, 656], dtype)
    manager._restore_bfloat16_tensor.assert_called_once_with(backing.data_ptr(), [3, 4, 1, 328])
    assert restored.dtype == dtype and list(restored.shape) == [3, 4, 1, 656]
    assert restored.data_ptr() == backing.data_ptr()
    assert restored.numel() * restored.element_size() == backing.numel() * backing.element_size()


@pytest.mark.parametrize("cache_dtype", ["int8", "fp8", "auto"])
def test_hot_buffers_match_packed_c8_cache_layout(cache_dtype):
    config = SimpleNamespace(
        speculative_config=SimpleNamespace(num_speculative_tokens=3),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(kv_lora_rank=512, qk_rope_head_dim=64)),
        scheduler_config=SimpleNamespace(max_num_seqs=1, max_num_batched_tokens=1024),
        cache_config=SimpleNamespace(cache_dtype=cache_dtype, block_size=128),
    )
    options = SimpleNamespace(topk_buffer_size=4096, lookup_backend="turbo_lookup")
    empty = torch.empty

    def cpu_empty(size, **kwargs):
        return empty(size, dtype=kwargs["dtype"], device="cpu")

    with (
        patch.object(manager_module.torch, "empty", side_effect=cpu_empty),
        patch.object(manager_module, "_npu_cache_geometry", return_value=(4, 16384, 16384)),
    ):
        key, value = manager_module.allocate_kv_offload_topk_buffer_pair(config, options)
    if cache_dtype in ("int8", "fp8"):
        assert key.shape == (1, 16384, 1, 656)
        assert value.shape == (1, 16384, 1, 0)
        assert key.dtype == (torch.int8 if cache_dtype == "int8" else torch.float8_e4m3fn)
        assert key.numel() * key.element_size() == 16384 * 656
    else:
        assert key.shape == (1, 16384, 1, 512)
        assert value.shape == (1, 16384, 1, 64)
        assert key.dtype == torch.bfloat16
    assert value.dtype == key.dtype
