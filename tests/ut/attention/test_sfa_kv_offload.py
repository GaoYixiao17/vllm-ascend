"""Regression tests for SFA KV-offload attention metadata."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from vllm_ascend.attention.attention_v1 import AscendAttentionState  # noqa: E402
from vllm_ascend.attention.sfa_kv_offload import (  # noqa: E402
    AscendSFAKVOffloadImpl,
    AscendSFAKVOffloadMetadataBuilder,
    PreprocessType,
)
from vllm_ascend.attention.sfa_v1 import AscendSFAMetadataBuilder  # noqa: E402
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager import (  # noqa: E402
    FSA_EXTERNAL_PLAN_READY_MARKER,
    FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT,
    FSA_SELECTION_MEMBERSHIP_STORAGE_INT16_COUNT,
)
from vllm_ascend.ops.triton.sparse_offload_plan import legacy_overlap_membership  # noqa: E402


def _make_boundary_decode_metadata():
    return SimpleNamespace(
        context_parallel_metadata=None,
        max_query_len=1,
        num_reqs=1,
        num_actual_tokens=1,
        query_start_loc_cpu=torch.tensor([0, 1]),
        is_prefilling=torch.tensor([True]),
        req_ids_tensor=torch.tensor([7]),
        token_to_req=torch.tensor([0]),
    )


@pytest.mark.parametrize(
    ("kv_transfer_config", "expected"),
    [
        (None, False),
        (SimpleNamespace(is_kv_consumer=False, is_kv_producer=True), False),
        (SimpleNamespace(is_kv_consumer=True, is_kv_producer=True), False),
        (SimpleNamespace(is_kv_consumer=True, is_kv_producer=False), True),
    ],
)
def test_pd_decode_consumer_is_derived_from_kv_role(kv_transfer_config, expected):
    vllm_config = SimpleNamespace(kv_transfer_config=kv_transfer_config)
    with patch.object(AscendSFAMetadataBuilder, "__init__", return_value=None):
        builder = AscendSFAKVOffloadMetadataBuilder(
            kv_cache_spec=None,
            layer_names=[],
            vllm_config=vllm_config,
            device=torch.device("cpu"),
        )

    assert builder.is_pd_decode_consumer is expected


@pytest.mark.parametrize(
    ("is_pd_decode_consumer", "expected_decodes", "expected_prefills"),
    [
        (True, 1, 0),
        (False, 0, 1),
    ],
)
def test_boundary_token_classification_depends_on_pd_decode_role(
    is_pd_decode_consumer,
    expected_decodes,
    expected_prefills,
):
    builder = AscendSFAKVOffloadMetadataBuilder.__new__(AscendSFAKVOffloadMetadataBuilder)
    builder.decode_threshold = 1
    builder.is_pd_decode_consumer = is_pd_decode_consumer
    metadata = SimpleNamespace(attn_state=AscendAttentionState.DecodeOnly)

    with patch(
        "vllm_ascend.attention.utils.is_pd_decode_recompute_scheduler_enabled",
        return_value=False,
    ):
        builder._populate_offload_metadata(metadata, _make_boundary_decode_metadata())

    assert metadata.num_decodes == expected_decodes
    assert metadata.num_prefills == expected_prefills
    assert metadata.num_decode_tokens == expected_decodes
    assert metadata.req_ids_tensor.tolist() == [7]
    assert metadata.token_to_req.tolist() == [0]
    assert AscendSFAKVOffloadImpl._is_decode_only(metadata) is is_pd_decode_consumer


def test_pd_decode_consumer_still_rejects_long_prefill_classification():
    builder = AscendSFAKVOffloadMetadataBuilder.__new__(AscendSFAKVOffloadMetadataBuilder)
    builder.decode_threshold = 1
    builder.is_pd_decode_consumer = True
    metadata = SimpleNamespace()
    common_metadata = _make_boundary_decode_metadata()
    common_metadata.max_query_len = 2
    common_metadata.num_actual_tokens = 2
    common_metadata.query_start_loc_cpu = torch.tensor([0, 2])

    with patch(
        "vllm_ascend.attention.utils.is_pd_decode_recompute_scheduler_enabled",
        return_value=False,
    ):
        builder._populate_offload_metadata(metadata, common_metadata)

    assert metadata.num_decodes == 0
    assert metadata.num_prefills == 1
    assert metadata.num_decode_tokens == 0


def _make_fused_overlap_impl() -> AscendSFAKVOffloadImpl:
    impl = AscendSFAKVOffloadImpl.__new__(AscendSFAKVOffloadImpl)
    impl.lookup_backend = "cpu"
    impl.block_size = 4
    impl.local_num_heads = 2
    impl.lru_resident_capacity = 8
    impl.sfa_sparse_topk = 4
    impl.max_num_topk_rows = 4
    impl.scale = 0.5
    impl.selection_kv_block_table = None
    impl.selection_kv_block_status = None
    impl.selection_membership_map = None
    impl.fused_overlap_last_req_ids = None
    impl._fused_overlap_selection_capacity = None
    impl._fused_overlap_decode_logged = True
    impl.skip_topk = False
    return impl


def test_cpu_decode_offload_uses_fused_overlap_by_default():
    impl = _make_fused_overlap_impl()
    impl._offload_layer_name = lambda: "layer.0"
    output = torch.empty((1, 2))
    impl._execute_fused_overlap_offload_decode = lambda *args, **kwargs: output
    impl._pad_to_input_tokens = lambda result, count: result
    metadata = SimpleNamespace(
        num_decodes=1,
        num_decode_tokens=1,
        num_prefills=0,
        req_ids_tensor=torch.tensor([7]),
        token_to_req=torch.tensor([0]),
    )

    result = impl._execute_sparse_flash_attention_process(
        torch.empty((1, 2)),
        torch.empty((1, 2)),
        (),
        torch.empty((1, 4), dtype=torch.int32),
        metadata,
        torch.tensor([1]),
        torch.tensor([1]),
    )

    assert result is output


def test_mtp_rewrite_invalidates_membership_slot_map():
    impl = _make_fused_overlap_impl()
    topk_count = 4
    selection_status = torch.full((4, 1, 8), -1, dtype=torch.int32)
    selection_status[:, 0, :topk_count] = torch.tensor([8, 9, 10, 11])
    selection_status[:, 0, topk_count] = topk_count
    membership = torch.full(
        (4, FSA_SELECTION_MEMBERSHIP_STORAGE_INT16_COUNT),
        -1,
        dtype=torch.int16,
    )
    control = membership[
        :, FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT : FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT + 8
    ]
    control[:, 0] = 0x5A4D
    last_req_ids = torch.full((4,), 7, dtype=torch.int64)
    metadata = SimpleNamespace(
        token_to_req=torch.zeros(4, dtype=torch.int32),
        req_ids_tensor=torch.tensor([7], dtype=torch.int64),
    )

    with patch(
        "vllm_ascend.attention.sfa_kv_offload.get_forward_context",
        return_value=SimpleNamespace(capturing=False),
    ):
        impl._invalidate_fused_overlap_selection_rows(
            selection_status,
            membership,
            last_req_ids,
            metadata,
            num_tokens=4,
            num_reqs=1,
            topk_count=topk_count,
            seq_lens=torch.tensor([12], dtype=torch.int32),
            cum_query_lens=torch.tensor([4], dtype=torch.int32),
        )

    assert bool((selection_status[:, 0, :topk_count] == -1).all())
    assert bool((control[:, 0] == -1).all())


def test_fused_overlap_external_plan_passes_raw_topk_and_full_selection_state():
    """
    Test that the fused overlap external plan receives the raw topk indices and the full selection state,
    and that the fused op receives the correct inputs.
    """
    impl = _make_fused_overlap_impl()
    ql_nope = torch.arange(12, dtype=torch.float32).reshape(2, 2, 3)
    q_pe = torch.ones((2, 2, 1), dtype=torch.float32)
    topk = torch.tensor([[0, -1, 2, 5], [3, 7, 1, -1]], dtype=torch.int64)
    full_kv_cpu = torch.zeros((3, 4, 1, 3), dtype=torch.float32)
    full_rope_cpu = torch.zeros((3, 4, 1, 1), dtype=torch.float32)
    metadata = SimpleNamespace(
        num_decodes=2,
        token_to_req=torch.tensor([0, 1], dtype=torch.int32),
        req_ids_tensor=torch.tensor([101, 202], dtype=torch.int64),
        block_table=torch.tensor([[0, 1], [1, 2]], dtype=torch.int32),
    )
    call_order = []
    fused_inputs = {}
    plan_inputs = {}

    def allocate_membership(row_capacity):
        membership = torch.full(
            (row_capacity, FSA_SELECTION_MEMBERSHIP_STORAGE_INT16_COUNT),
            -1,
            dtype=torch.int16,
        )
        control = membership[
            :,
            FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT : FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT + 8,
        ]
        control[:, 1] = FSA_EXTERNAL_PLAN_READY_MARKER
        control[:, 2] = 4
        control[:, 3] = FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT - 4
        return membership

    def prepare_plan(**kwargs):
        call_order.append("plan")
        plan_inputs.update(kwargs)
        return True

    def inject_current(**kwargs):
        call_order.append("inject")
        assert kwargs["layer_name"] == "model.layers.0.self_attn"
        assert kwargs["num_tokens"] == 2
        assert kwargs["selection_kv_cache"].shape == (8, 4, 3)
        assert kwargs["selection_k_rope"].shape == (8, 4, 1)
        assert kwargs["capturing"] is False

    def wait_for_writeback(capturing):
        call_order.append("wait_writeback")
        assert capturing is False

    def fused_op(**kwargs):
        call_order.append("fused")
        fused_inputs.update(kwargs)
        return kwargs["query"] + 10

    manager = SimpleNamespace(
        topk_buffers_k=[torch.zeros((4, 8, 1, 3), dtype=torch.float32)],
        topk_buffers_v=[torch.zeros((4, 8, 1, 1), dtype=torch.float32)],
        _get_offload_layer_id=lambda _: 0,
        get_fused_overlap_cpu_kv_inputs=lambda _: (full_kv_cpu, full_rope_cpu),
        allocate_fused_overlap_membership_map=allocate_membership,
        prepare_fused_overlap_external_plan=prepare_plan,
        inject_current_kv_into_selection=inject_current,
        wait_for_current_kv_writeback=wait_for_writeback,
    )

    with (
        patch.object(impl, "_require_custom_op", return_value=fused_op) as require_op,
        patch(
            "vllm_ascend.attention.sfa_kv_offload.get_sparse_kv_offload_manager",
            return_value=manager,
        ),
        patch(
            "vllm_ascend.attention.sfa_kv_offload.get_forward_context",
            return_value=SimpleNamespace(capturing=False),
        ),
    ):
        output = impl._execute_fused_overlap_offload_decode(
            ql_nope,
            q_pe,
            topk,
            metadata,
            torch.tensor([1, 2], dtype=torch.int32),
            torch.tensor([4, 4], dtype=torch.int32),
            "model.layers.0.self_attn",
        )

    require_op.assert_called_once_with("npu_fused_sparse_attention_overlap")
    torch.testing.assert_close(output, ql_nope + 10)
    assert call_order == [
        "plan",
        "inject",
        "fused",
        "wait_writeback",
    ]
    assert fused_inputs["selection_kv_cache"].shape == (8, 4, 3)
    assert fused_inputs["selection_k_rope"].shape == (8, 4, 1)
    assert fused_inputs["selection_kv_block_table"].shape == (4, 2)
    assert fused_inputs["selection_kv_block_status"].shape == (4, 1, 8)
    assert fused_inputs["selection_membership_map"].shape == (4, 16400)
    assert fused_inputs["selection_membership_map"].dtype == torch.int16
    torch.testing.assert_close(
        fused_inputs["query"],
        torch.cat([ql_nope, q_pe], dim=-1),
    )
    assert plan_inputs["selection_membership_map"].data_ptr() == fused_inputs["selection_membership_map"].data_ptr()
    expected_topk = torch.tensor(
        [[[0, -1, 2, 5]], [[3, 7, 1, -1]]],
        dtype=torch.int32,
    )
    torch.testing.assert_close(
        fused_inputs["selection_topk_indices"],
        expected_topk,
    )
    torch.testing.assert_close(
        plan_inputs["topk_indices_npu"],
        expected_topk.squeeze(1),
    )
    torch.testing.assert_close(
        plan_inputs["req_ids_npu"],
        torch.tensor([101, 202], dtype=torch.int64),
    )
    torch.testing.assert_close(
        plan_inputs["stable_prefix_lens_npu"],
        torch.tensor([3, 3], dtype=torch.int32),
    )
    torch.testing.assert_close(
        plan_inputs["visible_seq_lens_npu"],
        torch.tensor([4, 4], dtype=torch.int32),
    )
    assert plan_inputs["capturing"] is False


def test_fused_overlap_common_inputs_are_reused_only_within_one_forward():
    impl = _make_fused_overlap_impl()
    metadata = SimpleNamespace(
        num_decodes=2,
        token_to_req=torch.tensor([0, 1], dtype=torch.int32),
        req_ids_tensor=torch.tensor([101, 202], dtype=torch.int64),
        block_table=torch.tensor([[0, 1], [1, 2]], dtype=torch.int32),
    )
    topk = torch.tensor(
        [[[0, 1, 2, 3]], [[3, 2, 1, 0]]],
        dtype=torch.int32,
    )
    query_lens = torch.tensor([1, 2], dtype=torch.int32)
    kv_lens = torch.tensor([4, 5], dtype=torch.int32)
    first_forward = SimpleNamespace(capturing=False)
    second_forward = SimpleNamespace(capturing=False)
    current_forward = [first_forward]

    with patch(
        "vllm_ascend.attention.sfa_kv_offload.get_forward_context",
        side_effect=lambda: current_forward[0],
    ):
        first = impl._prepare_fused_overlap_decode_common_inputs(
            metadata,
            num_tokens=2,
            num_reqs=2,
            topk_indices_decode=topk,
            actual_seq_lengths_query_decode=query_lens,
            actual_seq_lengths_key_decode=kv_lens,
        )
        reused = impl._prepare_fused_overlap_decode_common_inputs(
            metadata,
            num_tokens=2,
            num_reqs=2,
            topk_indices_decode=topk,
            actual_seq_lengths_query_decode=query_lens,
            actual_seq_lengths_key_decode=kv_lens,
        )
        kv_lens.add_(1)
        current_forward[0] = second_forward
        refreshed = impl._prepare_fused_overlap_decode_common_inputs(
            metadata,
            num_tokens=2,
            num_reqs=2,
            topk_indices_decode=topk,
            actual_seq_lengths_query_decode=query_lens,
            actual_seq_lengths_key_decode=kv_lens,
        )

    assert reused is first
    assert refreshed is not first
    torch.testing.assert_close(
        first.seq_len_thresholds.reshape(-1),
        torch.tensor([4, 5], dtype=torch.int32),
    )
    torch.testing.assert_close(
        refreshed.seq_len_thresholds.reshape(-1),
        torch.tensor([5, 6], dtype=torch.int32),
    )


@pytest.mark.parametrize(
    "lookup_backend,prediction", [("turbo_lookup", False), ("fused_lookup_update", False), ("turbo_lookup", True)]
)
@pytest.mark.parametrize("enable_c8", [False, True])
@pytest.mark.parametrize("has_prefill", [False, True])
@pytest.mark.parametrize("exact_prefetch", [False, True])
def test_npu_backends_share_host_capable_sfa_consumer(
    lookup_backend, prediction, enable_c8, has_prefill, exact_prefetch, attention_backend="sfa_offload"
):
    impl = _make_fused_overlap_impl()
    impl.lookup_backend = lookup_backend
    impl.offload_attention_backend = attention_backend
    impl.enable_sparse_sfa_c8 = enable_c8
    impl._is_mtp_layer = False
    impl.sfa_qsfa_tile_size = 128
    impl.qk_rope_head_dim = 1
    query = torch.ones((2, 2, 3))
    rope = torch.ones((2, 2, 1))
    topk = torch.zeros((2, 4), dtype=torch.int32)
    cumulative = torch.tensor([1, 2], dtype=torch.int32)
    lengths = torch.tensor([8, 8], dtype=torch.int32)
    table = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
    layer = "model.layers.1.self_attn"
    calls = []
    metadata = SimpleNamespace(
        attn_state=AscendAttentionState.DecodeOnly,
        num_decodes=2,
        num_prefills=int(has_prefill),
        req_ids_tensor=torch.tensor([1, 2]),
        token_to_req=torch.tensor([0, 1], dtype=torch.int32),
        block_table=table,
    )
    compact = lookup_backend == "turbo_lookup"
    control_offset = 2080 if compact else 16384
    plan = SimpleNamespace(
        topk=topk,
        group=(layer,),
        membership=torch.zeros((2, 1, control_offset + 16), dtype=torch.int16),
        block_table=table,
        block_status=torch.zeros((2, 1, 8), dtype=torch.int32),
        resident_layout=(None if compact else topk.unsqueeze(1), table, lengths),
        control_offset=control_offset,
        common_inputs=(lengths, metadata.req_ids_tensor, lengths - 1, table, lengths, cumulative),
    )
    cache_dtype = torch.int8 if enable_c8 else torch.bfloat16
    cache_k = torch.zeros((2, 8, 1, 3), dtype=cache_dtype)
    cache_v = torch.zeros((2, 8, 1, 0 if enable_c8 else 1), dtype=cache_dtype)
    leader = torch.ones_like(plan.membership)
    predictor = MagicMock()
    predictor.consume.return_value = leader
    followers_ready = object()
    prefetch = MagicMock()
    prefetch.consume.return_value = plan.membership
    prefetch.submit_group.side_effect = lambda *args: calls.append("follower_gathers") or followers_ready
    predictor.submit_transfer.side_effect = lambda *args: calls.append("prediction_transfer")
    manager = SimpleNamespace(
        indexshare_prefetch=prefetch if exact_prefetch else None,
        hidden_state_prefetch=predictor if prediction else None,
        prepare_npu_fused_plan=MagicMock(return_value=plan),
        prepare_fused_lookup_update_plan=MagicMock(return_value=plan),
        topk_buffers_k=[cache_k],
        topk_buffers_v=[cache_v],
        _get_offload_layer_id=lambda _: 0,
        get_fused_overlap_cpu_kv_inputs=lambda _: (cache_k, cache_v),
        inject_npu_current_kv=lambda *args: calls.append("current_kv"),
        finish_npu_fused_layer=lambda *args: calls.append("finish"),
        wait_for_current_kv_writeback=lambda *args, **kwargs: calls.append("writeback"),
        prepare_npu_tail_pages=lambda *args: calls.append("tail_admission"),
        current_kv_save_stream=object(),
    )
    op_inputs = {}

    def require_op(name):
        assert name == attention_backend

        def op(**kwargs):
            calls.append("host_capable_sfa")
            op_inputs.update(kwargs)
            return query

        return op

    with (
        patch.object(impl, "_require_custom_op", side_effect=require_op),
        patch("vllm_ascend.attention.sfa_kv_offload.get_sparse_kv_offload_manager", return_value=manager),
        patch("vllm_ascend.attention.sfa_kv_offload.get_forward_context", return_value=SimpleNamespace(capturing=True)),
    ):
        result = impl._execute_fused_overlap_offload_decode(query, rope, topk, metadata, cumulative, lengths, layer)

    assert result is query
    assert calls == [
        *(["tail_admission", "current_kv"] if has_prefill else []),
        "host_capable_sfa",
        *(["follower_gathers"] if exact_prefetch else []),
        *(["prediction_transfer"] if prediction else []),
        "finish",
    ]
    if prediction:
        predictor.submit_transfer.assert_called_once_with(layer, followers_ready if exact_prefetch else None)
    else:
        predictor.submit_transfer.assert_not_called()
    if lookup_backend == "turbo_lookup":
        manager.prepare_npu_fused_plan.assert_called_once()
        manager.prepare_fused_lookup_update_plan.assert_not_called()
    else:
        manager.prepare_fused_lookup_update_plan.assert_called_once()
        manager.prepare_npu_fused_plan.assert_not_called()
    assert op_inputs["membership_control_offset"] == plan.control_offset
    assert op_inputs["membership"] is (leader if prediction else plan.membership)
    assert predictor.consume.call_count == int(prediction)
    assert op_inputs["topk_indices"] is plan.topk
    if enable_c8:
        assert op_inputs["resident_indices"] is plan.resident_layout[0]
        assert "query_rope" not in op_inputs
    else:
        assert op_inputs["query_rope"] is rope
        assert "resident_indices" not in op_inputs
    assert op_inputs["output_tokens"] == 0


@pytest.mark.parametrize("lookup_backend", ["turbo_lookup", "fused_lookup_update"])
def test_npu_backends_share_native_bf16_kv_generation(lookup_backend):
    impl = _make_fused_overlap_impl()
    impl.lookup_backend = lookup_backend
    impl.enable_sparse_sfa_c8 = False
    impl.num_kv_heads = 1
    impl.kv_lora_rank = 4
    impl.qk_rope_head_dim = 2
    impl.kv_a_layernorm = SimpleNamespace(weight=torch.ones(4), variance_epsilon=1e-6)
    impl._offload_layer_name = lambda: "layer.0"
    impl._compute_kv_only = MagicMock(side_effect=AssertionError("NPU backends must fuse KV generation"))
    metadata = SimpleNamespace(attn_state=AscendAttentionState.DecodeOnly, num_prefills=0, num_decodes=1)
    store = MagicMock()
    with patch(
        "vllm_ascend.attention.sfa_kv_offload.get_sparse_kv_offload_manager",
        return_value=SimpleNamespace(store_npu_current_kv=store, prepare_npu_tail_pages=MagicMock()),
    ):
        rope, kv = impl.exec_kv(
            torch.ones((1, 6)), torch.ones((1, 2)), torch.zeros((1, 2)), (), torch.tensor([0]), metadata
        )
    store.assert_called_once()
    assert store.call_args.args[0] == "layer.0"
    assert store.call_args.args[1] is kv
    assert store.call_args.args[2] is rope
    assert store.call_args.kwargs["norm_rope"][-1] == 1e-6


@pytest.mark.parametrize("lookup_backend", ["cpu", "turbo_lookup", "fused_lookup_update"])
def test_only_npu_backends_share_prolog_selection(lookup_backend):
    impl = _make_fused_overlap_impl()
    impl.lookup_backend = lookup_backend
    with (
        patch(
            "vllm_ascend.attention.sfa_kv_offload.AscendSFAImpl._fused_preprocess_type",
            return_value=PreprocessType.PROLOG_V3,
        ),
        patch(
            "vllm_ascend.attention.sfa_kv_offload.AscendSFAImpl._resolve_preprocess_type",
            return_value=PreprocessType.PROLOG_V3,
        ) as resolve,
    ):
        actual = impl._resolve_preprocess_type(torch.bfloat16)
    if lookup_backend == "cpu":
        assert actual == PreprocessType.NATIVE
        resolve.assert_not_called()
    else:
        assert actual == PreprocessType.PROLOG_V3
        resolve.assert_called_once_with(torch.bfloat16)


@pytest.mark.parametrize("backend", ["turbo_lookup", "fused_lookup_update"])
def test_offload_reuses_prepared_slots_and_public_rope(backend):
    builder = AscendSFAKVOffloadMetadataBuilder.__new__(AscendSFAKVOffloadMetadataBuilder)
    builder.decode_threshold = 4
    builder.is_pd_decode_consumer = True
    builder._offload_impl = SimpleNamespace(lookup_backend=backend, enable_sparse_sfa_c8=True)
    common = _make_boundary_decode_metadata()
    common.attn_state = AscendAttentionState.SpecDecoding
    common.offload_prolog_slot_mapping = torch.tensor([123, 456])
    metadata = SimpleNamespace(num_input_tokens=1)
    with patch("vllm_ascend.attention.sfa_kv_offload.get_sparse_kv_offload_manager") as manager:
        builder._populate_offload_metadata(metadata, common)
    manager.assert_not_called()
    assert metadata.prolog_slot_mapping.tolist() == [123]
    assert metadata.prolog_slot_mapping.data_ptr() == common.offload_prolog_slot_mapping.data_ptr()
    assert AscendSFAKVOffloadMetadataBuilder._prepare_rope_metadata is AscendSFAMetadataBuilder._prepare_rope_metadata


def test_opt_consumes_fused_lookup_plan():
    test_npu_backends_share_host_capable_sfa_consumer(
        "fused_lookup_update", False, True, False, False, attention_backend="sfa_offload_opt"
    )


@pytest.mark.parametrize("missing_ready", [False, True])
@pytest.mark.parametrize("tuple_output", [False, True])
def test_turbo_prefetched_follower_uses_resident_c8_sfa(missing_ready, tuple_output):
    impl = _make_fused_overlap_impl()
    impl.lookup_backend = "turbo_lookup"
    impl.enable_sparse_sfa_c8 = True
    impl._is_mtp_layer = False
    layer = "model.layers.2.self_attn"
    topk = torch.tensor([[10, 11, 12, -1]], dtype=torch.int32)
    membership = torch.zeros((1, 1, 2096), dtype=torch.int16)
    ready = membership.clone()
    ready[0, 0, 2076:2080] = torch.tensor([3, 4, 6, 0])
    ready[0, 0, 2084] = 1
    indices = torch.tensor([[[2, 3, 5, -1]]], dtype=torch.int32)
    key_lengths = torch.tensor([3], dtype=torch.int32)
    cumulative = torch.tensor([1], dtype=torch.int32)
    lengths = torch.tensor([8], dtype=torch.int32)
    table = torch.tensor([[0], [1]], dtype=torch.int32)
    query = torch.ones((1, 2, 3))
    rope = torch.ones((1, 2, 1))
    cache = torch.zeros((2, 8, 1, 3), dtype=torch.int8)
    plan = SimpleNamespace(
        topk=topk,
        membership=membership,
        control_offset=2080,
        group=("model.layers.1.self_attn", layer),
        block_table=table,
        common_inputs=(lengths, cumulative, lengths, table, lengths, cumulative),
    )
    prefetch = MagicMock()
    prefetch.consume.return_value = membership if missing_ready else ready
    manager = SimpleNamespace(
        prepare_npu_fused_plan=MagicMock(return_value=plan),
        topk_buffers_k=[cache],
        topk_buffers_v=[cache[..., :0]],
        _get_offload_layer_id=lambda _: 0,
        get_fused_overlap_cpu_kv_inputs=lambda _: (cache, cache[..., :0]),
        indexshare_prefetch=prefetch,
        hidden_state_prefetch=None,
        finish_npu_fused_layer=MagicMock(),
    )
    metadata = SimpleNamespace(
        num_decodes=1,
        num_prefills=0,
        token_to_req=cumulative,
        req_ids_tensor=cumulative,
        block_table=table,
    )
    with (
        patch("vllm_ascend.attention.sfa_kv_offload.get_sparse_kv_offload_manager", return_value=manager),
        patch(
            "vllm_ascend.attention.sfa_kv_offload.resident_plan_inputs",
            return_value=(indices, table[1:2], cumulative, key_lengths),
        ) as convert,
        patch(
            "vllm_ascend.attention.sfa_kv_offload.DeviceOperator._execute_kv_quant_sparse_flash_attention",
            return_value=(query, None, None) if tuple_output else query,
        ) as resident_sfa,
        patch.object(impl, "_require_custom_op") as offload_sfa,
    ):
        if missing_ready:
            with pytest.raises(RuntimeError, match="completed prefetch plan"):
                impl._execute_npu_fused_overlap_offload_decode(query, rope, topk, metadata, cumulative, lengths, layer)
            resident_sfa.assert_not_called()
        else:
            result = impl._execute_npu_fused_overlap_offload_decode(
                query, rope, topk, metadata, cumulative, lengths, layer
            )
            assert result is query
            args = resident_sfa.call_args.args
            assert args[5] is indices
            assert args[6] is cumulative and args[7] is key_lengths
            assert resident_sfa.call_args.kwargs["sparse_mode"] == 0
            convert.assert_called_once_with(topk, ready, table, 2080)
            assert torch.equal(args[4], table[1:2])
            manager.finish_npu_fused_layer.assert_called_once_with(layer, plan)
        offload_sfa.assert_not_called()
        prefetch.submit_group.assert_not_called()


@pytest.mark.parametrize("leader,predicted", [(True, False), (True, True), (False, False)])
@pytest.mark.parametrize("enable_c8", [False, True])
@pytest.mark.parametrize("indexshare", [False, True])
def test_explicit_gather_backend_uses_gather_and_resident_sfa(leader, predicted, enable_c8, indexshare):
    impl = _make_fused_overlap_impl()
    impl.lookup_backend = "turbo_lookup"
    impl.offload_attention_backend = "gather_sfa"
    impl.use_gather_sfa = True
    impl.enable_sparse_sfa_c8 = enable_c8
    impl._is_mtp_layer = False
    group = ("model.layers.1.self_attn", "model.layers.2.self_attn")
    layer = group[0 if leader else 1]
    query, rope = torch.ones(2, 2, 3), torch.ones(2, 2, 1)
    topk = torch.zeros(2, 4, dtype=torch.int32)
    lengths = torch.tensor([8, 8], dtype=torch.int32)
    cumulative = torch.tensor([1, 2], dtype=torch.int32)
    table = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
    membership = torch.zeros(2, 1, 2096, dtype=torch.int16)
    private_leader = torch.ones_like(membership)
    ready = torch.full_like(membership, 2)
    indices = torch.zeros(2, 1, 4, dtype=torch.int32)
    calls = []
    plan = SimpleNamespace(
        topk=topk,
        membership=membership,
        group=group,
        block_table=table,
        control_offset=2080,
        common_inputs=(lengths, cumulative, lengths, table, lengths, cumulative),
    )
    cache = torch.zeros(2, 8, 1, 3, dtype=torch.int8 if enable_c8 else torch.bfloat16)
    prefetch, prediction = MagicMock(), MagicMock()
    prefetch.prefetch_enabled = indexshare
    prefetch.gather_layer.side_effect = lambda *args: calls.append("sync_gather") or ready
    prefetch.consume.return_value = membership if leader else ready
    prefetch.gather_leader.side_effect = lambda *args: calls.append("leader_gather") or ready
    prediction.consume.return_value = private_leader
    event = object()
    prefetch.submit_group.side_effect = lambda *args: calls.append("followers") or event
    prediction.submit_transfer.side_effect = lambda *args: calls.append("prediction")
    manager = SimpleNamespace(
        prepare_npu_fused_plan=MagicMock(return_value=plan),
        topk_buffers_k=[cache],
        topk_buffers_v=[cache[..., :0] if enable_c8 else cache[..., :1]],
        _get_offload_layer_id=lambda _: 0,
        get_fused_overlap_cpu_kv_inputs=lambda _: (cache, cache),
        indexshare_prefetch=prefetch,
        hidden_state_prefetch=prediction if predicted else None,
        finish_npu_fused_layer=lambda *args: calls.append("finish"),
    )
    metadata = SimpleNamespace(
        num_decodes=2,
        num_prefills=0,
        token_to_req=cumulative,
        req_ids_tensor=cumulative,
        block_table=table,
    )

    def sfa(*args, **kwargs):
        calls.append("sfa")
        assert args[3][0].dtype == cache.dtype
        assert args[3][1].shape[-1] == (0 if enable_c8 else 1)
        assert args[4] is indices
        assert kwargs["block_table"] is table
        assert args[6] is cumulative and args[7] is lengths
        assert kwargs["sparse_mode"] == 0
        return query

    with (
        patch("vllm_ascend.attention.sfa_kv_offload.get_sparse_kv_offload_manager", return_value=manager),
        patch(
            "vllm_ascend.attention.sfa_kv_offload.resident_plan_inputs",
            return_value=(indices, table, cumulative, lengths),
        ) as convert,
        patch(
            "vllm_ascend.attention.sfa_kv_offload.DeviceOperator.execute_sparse_flash_attention_process",
            side_effect=sfa,
        ),
        patch.object(impl, "_require_custom_op") as fused,
    ):
        result = impl._execute_npu_fused_overlap_offload_decode(query, rope, topk, metadata, cumulative, lengths, layer)
    assert result is query
    convert.assert_called_once_with(topk, ready, table, 2080)
    fused.assert_not_called()
    if not indexshare:
        prefetch.gather_layer.assert_called_once_with(
            layer, plan, private_leader if predicted and leader else membership if leader else ready
        )
    elif leader:
        prefetch.gather_leader.assert_called_once_with(layer, plan, private_leader if predicted else membership)
    else:
        prefetch.gather_leader.assert_not_called()
    assert calls == [
        *(["sync_gather"] if not indexshare else ["leader_gather"] if leader else []),
        "sfa",
        "followers",
        *(["prediction"] if predicted else []),
        "finish",
    ]
    if predicted:
        prediction.submit_transfer.assert_called_once_with(layer, event)


def test_hidden_prefetch_legacy_fused_uses_private_wide_plan_and_keeps_transfer_dependency():
    impl = _make_fused_overlap_impl()
    impl.lookup_backend = "turbo_lookup"
    impl.offload_attention_backend = "npu_fused_sparse_attention_overlap"
    impl.use_gather_sfa = False
    impl.enable_sparse_sfa_c8 = False
    impl._is_mtp_layer = False
    query, rope = torch.ones(2, 2, 3), torch.ones(2, 2, 1)
    lengths = torch.tensor([8, 8], dtype=torch.int32)
    cumulative = torch.tensor([1, 2], dtype=torch.int32)
    topk = torch.zeros(2, 4, dtype=torch.int32)
    table = torch.tensor([[0], [1]], dtype=torch.int32)
    member = torch.zeros(2, 1, 2096, dtype=torch.int16)
    predicted = torch.ones_like(member)
    private = torch.zeros(2, 1, 16400, dtype=torch.int16)
    layer = "model.layers.2.self_attn"
    plan = SimpleNamespace(
        topk=topk,
        membership=member,
        group=(layer,),
        block_table=table,
        block_status=torch.zeros(2, 1, 2064, dtype=torch.int32),
        control_offset=2080,
        common_inputs=(lengths, cumulative, lengths, table, lengths, cumulative),
    )
    cache = torch.zeros(2, 8, 1, 3, dtype=torch.bfloat16)
    prediction = MagicMock()
    prediction.consume.return_value = predicted
    manager = SimpleNamespace(
        prepare_npu_fused_plan=MagicMock(return_value=plan),
        topk_buffers_k=[cache],
        topk_buffers_v=[cache[..., :1]],
        _get_offload_layer_id=lambda _: 0,
        get_fused_overlap_cpu_kv_inputs=lambda _: (cache, cache[..., :1]),
        indexshare_prefetch=None,
        hidden_state_prefetch=prediction,
        legacy_overlap_plan=private,
        finish_npu_fused_layer=MagicMock(),
    )
    metadata = SimpleNamespace(
        num_decodes=2,
        num_prefills=0,
        token_to_req=cumulative,
        req_ids_tensor=cumulative,
        block_table=table,
    )
    fused = MagicMock(return_value=query)
    with (
        patch("vllm_ascend.attention.sfa_kv_offload.get_sparse_kv_offload_manager", return_value=manager),
        patch("vllm_ascend.attention.sfa_kv_offload.legacy_overlap_membership", return_value=private) as convert,
        patch.object(impl, "_require_custom_op", return_value=fused) as select,
    ):
        output = impl._execute_npu_fused_overlap_offload_decode(
            query,
            rope,
            topk,
            metadata,
            cumulative,
            lengths,
            layer,
        )
    assert output is query
    select.assert_called_once_with("npu_fused_sparse_attention_overlap")
    assert convert.call_args.args[0] is predicted
    assert convert.call_args.kwargs["out"].data_ptr() == private.data_ptr()
    assert fused.call_args.kwargs["selection_membership_map"] is private
    assert fused.call_args.kwargs["selection_topk_indices"].shape == (2, 1, 4)
    prediction.submit_transfer.assert_called_once_with(layer, None)
    manager.finish_npu_fused_layer.assert_called_once_with(layer, plan)


@pytest.mark.parametrize("invalid", ["dtype", "width", "stride", "output_alias"])
def test_legacy_plan_adapter_rejects_invalid_storage(invalid):
    control = 16384 if invalid == "output_alias" else 2080
    member = torch.zeros((4, 1, control + 16), dtype=torch.int16)
    if invalid == "dtype":
        member = member.int()
    elif invalid == "stride":
        member = torch.zeros((8, 1, control + 16), dtype=torch.int16)[::2]
    with pytest.raises(ValueError, match="Legacy overlap requires"):
        legacy_overlap_membership(
            member,
            1024 if invalid == "width" else 2048,
            control,
            out=member if invalid == "output_alias" else None,
        )
