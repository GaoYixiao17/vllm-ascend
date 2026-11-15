# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from contextlib import ExitStack, nullcontext
from dataclasses import make_dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.distributed.kv_transfer.sparse_kv_offload import dsa_prefetch as module
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.dsa_plan_backend import DsaAttentionInputs


@pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
@pytest.mark.parametrize("quantization", ["W4A8_DYNAMIC", "W8A8_DYNAMIC"])
def test_prediction_coefficients_cover_each_supported_tp_rank(tp_size, quantization):
    config = SimpleNamespace(quant_description={"linear.weight": quantization})
    fits = module.GLM52_W4A8_COEFFICIENTS if quantization.startswith("W4") else module.GLM52_W8A8_COEFFICIENTS
    for layer, pair in fits:
        for rank in range(tp_size):
            expected = (
                (pair[0][rank], pair[1][rank]) if quantization.startswith("W4") else (pair if rank == 0 else (1.0, 0.0))
            )
            assert module.prediction_coefficients(config, layer, rank) == expected


@pytest.mark.parametrize("kind", ["NATIVE", "PROLOG_V3"])
def test_prediction_query_projection_matches_replicated_query_lora(kind):
    hidden = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    weight = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    norm = MagicMock(side_effect=lambda query: query + 1)
    projection = MagicMock(return_value=(hidden @ weight, None))
    impl = SimpleNamespace(
        preprocess_type=SimpleNamespace(name=kind),
        weight_dq=weight.to(torch.bfloat16),
        fused_qkv_a_proj=projection,
        q_lora_rank=2,
        q_a_layernorm=norm,
    )
    # PROLOG V3 stores only Q, whereas Native returns Q concatenated with KV.
    if kind == "PROLOG_V3":
        impl.weight_dq = weight[:, :2].to(torch.bfloat16)
        hidden = hidden.to(torch.bfloat16)
    result = module.DsaHiddenStatePrefetch._query_lora(impl, hidden)
    expected = hidden @ (impl.weight_dq if kind == "PROLOG_V3" else weight[:, :2]) + 1
    torch.testing.assert_close(result, expected)
    assert projection.call_count == int(kind == "NATIVE")
    norm.assert_called_once()


def test_prediction_int8_query_projection_keeps_dynamic_per_token_scale():
    hidden = torch.empty(2, 3, dtype=torch.bfloat16)
    quant, per_token_scale = torch.empty(2, 3, dtype=torch.int8), torch.empty(2)
    query = torch.empty(2, 4, dtype=torch.bfloat16)
    impl = SimpleNamespace(
        preprocess_type=SimpleNamespace(name="PROLOG_V3"),
        weight_dq=torch.empty(3, 4, dtype=torch.int8),
        dequant_scale_w_dq=torch.ones(1, 4),
        q_a_layernorm=MagicMock(return_value=query),
    )
    with (
        patch.object(
            module.torch_npu, "npu_dynamic_quant", return_value=(quant, per_token_scale), create=True
        ) as dynamic_quant,
        patch.object(module.torch_npu, "npu_quant_matmul", return_value=query, create=True) as matmul,
    ):
        assert module.DsaHiddenStatePrefetch._query_lora(impl, hidden) is query
    dynamic_quant.assert_called_once_with(hidden)
    assert matmul.call_args.args[0] is quant
    assert matmul.call_args.args[1] is impl.weight_dq
    torch.testing.assert_close(matmul.call_args.args[2], impl.dequant_scale_w_dq.reshape(-1))
    assert matmul.call_args.kwargs == {"pertoken_scale": per_token_scale, "output_dtype": hidden.dtype}
    impl.q_a_layernorm.assert_called_once_with(query)


@pytest.mark.parametrize("failure", ["projection", "plan", "transfer", None])
def test_hidden_capture_joins_only_streams_forked_before_failure(failure):
    predictor = object.__new__(module.DsaHiddenStatePrefetch)
    predictor.pending = {}
    predictor.pairs = {"source": "target"}
    predictor.topk = module.DSA_TOPK
    predictor.stream, predictor.transfer_stream = MagicMock(), MagicMock()
    metadata_type = make_dataclass(
        "IndexerMetadata", ["actual_seq_lengths_query", "actual_seq_lengths_key", "cos", "sin"]
    )
    indexer_metadata = metadata_type(torch.tensor([1]), torch.tensor([2178]), torch.zeros(1, 1), torch.zeros(1, 1))
    impl = SimpleNamespace(
        layerwise_kv_cache_hook=None,
        _get_indexer_attn_metadata=lambda: indexer_metadata,
        indexer=SimpleNamespace(impl=SimpleNamespace(compute_topk=MagicMock(return_value=torch.zeros(1, 2048)))),
    )
    predictor.targets = {"target": module._PredictionTarget(impl, 1.0, 0.0, 0, torch.empty(1, 1, 2096), None)}
    plan = SimpleNamespace(
        topk=torch.zeros(1, 2048),
        membership=torch.empty(1, 1, 2096),
        common_inputs=DsaAttentionInputs(*(torch.empty(1) for _ in range(6))),
        control_offset=2080,
    )
    backend = SimpleNamespace(
        _capture_generation=lambda: generation,
        prepare_npu_prediction_plan=MagicMock(return_value=plan),
        set_npu_payload_ready=MagicMock(),
        npu_capture_needs_reset=False,
    )
    predictor.manager = SimpleNamespace(
        npu_width=1, plan_backend=backend, native_storage=object(), gather_kv=MagicMock()
    )
    metadata = SimpleNamespace(
        num_prefills=0,
        num_decode_tokens=1,
        cum_query_lens=torch.tensor([1]),
        req_ids_tensor=torch.tensor([1]),
        seq_lens=torch.tensor([2178]),
        block_table=torch.zeros(1, 18),
        token_to_req=torch.tensor([0]),
    )
    context = SimpleNamespace(capturing=True, attn_metadata={"target": metadata})
    if failure == "plan":
        backend.prepare_npu_prediction_plan.side_effect = RuntimeError("interrupted")
    if failure == "transfer":
        predictor.manager.gather_kv.side_effect = RuntimeError("interrupted")
    projection = MagicMock(return_value=torch.empty(1, 2))
    if failure == "projection":
        projection.side_effect = RuntimeError("interrupted")
    with (
        patch.object(module, "get_forward_context", return_value=context),
        patch.object(module, "wait_for_kv_layer_from_connector"),
        patch.object(module.torch_npu.npu, "current_stream") as current,
        patch.object(module.torch_npu.npu, "stream", return_value=nullcontext()),
        patch.object(module.DsaHiddenStatePrefetch, "_query_lora", projection),
        patch.object(torch.Tensor, "record_stream"),
    ):
        with ExitStack() as finalizers:
            generation = context._graph_capture_finalizers = finalizers
            with pytest.raises(RuntimeError, match="interrupted") if failure else nullcontext():
                predictor.start("source", torch.empty(1, 3))
                predictor.submit_transfer("source")
            if not failure:
                predictor.consume("target", SimpleNamespace(leader_membership=None, membership=plan.membership))
        joined = [call.args[0] for call in current.return_value.wait_stream.call_args_list]
    expected = [predictor.stream] + ([predictor.transfer_stream] if failure in ("transfer", None) else [])
    assert joined == expected
    assert not predictor.pending
    assert backend.npu_capture_needs_reset is bool(failure)
