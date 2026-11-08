# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""MC2 reserved masks cover TP padding even for a single decode token."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend import ascend_forward_context as context_module
from vllm_ascend.ops.fused_moe import moe_comm_method
from vllm_ascend.ops.fused_moe import prepare_finalize as prepare_module


@pytest.fixture
def forward_context(monkeypatch):
    context = SimpleNamespace(dp_metadata=None)
    monkeypatch.setattr(context_module, "_reserved_mc2_mask", None)
    monkeypatch.setattr(context_module, "is_moe_model", lambda _: True)
    monkeypatch.setattr(context_module, "set_current_vllm_config", lambda _: nullcontext())
    monkeypatch.setattr(context_module, "set_forward_context", lambda **_: nullcontext())
    monkeypatch.setattr(context_module, "get_forward_context", lambda: context)
    monkeypatch.setattr(context_module, "has_layer_idx", lambda _: False)
    monkeypatch.setattr(context_module, "select_moe_comm_method", lambda *_, **__: None)
    monkeypatch.setattr(context_module, "use_cann_megamoe", lambda _: False)
    monkeypatch.setattr(context_module, "_is_decode_only_node", lambda _: True)
    monkeypatch.setattr(moe_comm_method, "get_moe_comm_method", lambda _: None)
    monkeypatch.setattr(prepare_module, "get_dynamic_mx_quant_scale_alg", lambda: None)
    return context


def _config(tp_size, max_tokens):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=tp_size),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=max_tokens),
    )


@pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
@pytest.mark.parametrize("max_tokens", [1, 3, 8, 9])
def test_mc2_tp_masks_match_hidden_and_router_shards(forward_context, monkeypatch, tp_size, max_tokens):
    config = _config(tp_size, max_tokens)
    monkeypatch.setattr(context_module, "get_tensor_model_parallel_world_size", lambda: tp_size)
    monkeypatch.setattr(context_module, "get_dp_group", lambda: SimpleNamespace(world_size=1))
    monkeypatch.setattr(prepare_module, "get_tensor_model_parallel_world_size", lambda: tp_size)
    context_module.set_mc2_mask(config, "cpu")
    mask = context_module.get_mc2_mask()
    expected_rows = ((max_tokens + tp_size - 1) // tp_size) * tp_size
    assert mask.shape == (expected_rows,)
    assert mask.dtype == torch.bool and not mask.any()
    address = mask.data_ptr()
    hidden = torch.arange(max_tokens * 8, dtype=torch.bfloat16).reshape(max_tokens, 8)
    router = torch.arange(max_tokens * 4, dtype=torch.float32).reshape(max_tokens, 4)
    with context_module.set_ascend_forward_context(None, config, num_tokens=max_tokens):
        assert forward_context.padded_num_tokens == expected_rows
        outputs = []
        for rank in range(tp_size):
            monkeypatch.setattr(prepare_module, "get_tensor_model_parallel_rank", lambda rank=rank: rank)
            layer = prepare_module.PrepareAndFinalizeWithMC2(SimpleNamespace())
            output = layer.prepare(hidden, router)
            assert output.hidden_states.shape[0] == output.router_logits.shape[0] == output.mc2_mask.numel()
            assert output.mc2_mask.numel() == expected_rows // tp_size
            assert output.hidden_states.dtype == torch.bfloat16 and output.router_logits.dtype == torch.float32
            outputs.append(output)
        torch.testing.assert_close(torch.cat([output.hidden_states for output in outputs])[:max_tokens], hidden)
        torch.testing.assert_close(torch.cat([output.router_logits for output in outputs])[:max_tokens], router)
        actual_mask = torch.cat([output.mc2_mask for output in outputs])
        torch.testing.assert_close(actual_mask, torch.arange(expected_rows) < max_tokens)
    context_module.set_mc2_mask(config, "cpu")
    assert context_module.get_mc2_mask().data_ptr() == address


@pytest.mark.parametrize("tp_size", [2, 4, 8])
@pytest.mark.parametrize("replace_allreduce", [False, True], ids=["tp", "sp"])
def test_mc2_dp_padding_preserves_shard_validity(forward_context, monkeypatch, tp_size, replace_allreduce):
    config = _config(tp_size, 2 * tp_size + 1)
    monkeypatch.setattr(context_module, "get_tensor_model_parallel_world_size", lambda: tp_size)
    monkeypatch.setattr(context_module, "get_dp_group", lambda: SimpleNamespace(world_size=2))
    monkeypatch.setattr(prepare_module, "get_tensor_model_parallel_world_size", lambda: tp_size)
    context_module.set_mc2_mask(config, "cpu")
    # A DP peer has more tokens; the local SP shard contains only one token.
    forward_context.dp_metadata = SimpleNamespace(num_tokens_across_dp_cpu=torch.tensor([1, 2 * tp_size + 1]))
    with context_module.set_ascend_forward_context(None, config, num_tokens=1):
        for rank in range(tp_size):
            monkeypatch.setattr(prepare_module, "get_tensor_model_parallel_rank", lambda rank=rank: rank)
            layer = prepare_module.PrepareAndFinalizeWithMC2(SimpleNamespace())
            hidden = torch.full((1, 8), rank + 1.0, dtype=torch.bfloat16)
            router = torch.full((1, 4), rank + 2.0)
            output = layer.prepare(hidden, router, replace_allreduce=replace_allreduce)
            assert output.hidden_states.shape[0] == output.router_logits.shape[0] == output.mc2_mask.numel() == 3
            assert output.hidden_states.dtype == torch.bfloat16 and output.router_logits.dtype == torch.float32
            torch.testing.assert_close(output.mc2_mask, torch.tensor([rank == 0, False, False]))
            expected_hidden = hidden if replace_allreduce or rank == 0 else torch.zeros_like(hidden)
            expected_router = router if replace_allreduce or rank == 0 else torch.zeros_like(router)
            torch.testing.assert_close(output.hidden_states[:1], expected_hidden)
            torch.testing.assert_close(output.router_logits[:1], expected_router)
            assert not output.hidden_states[1:].any() and not output.router_logits[1:].any()
            if replace_allreduce:
                torch.testing.assert_close(layer.finalize(output.hidden_states, reduce_results=False), hidden)


def test_non_moe_does_not_allocate_mc2_mask(monkeypatch):
    monkeypatch.setattr(context_module, "_reserved_mc2_mask", None)
    monkeypatch.setattr(context_module, "is_moe_model", lambda _: False)
    context_module.set_mc2_mask(_config(2, 1), "cpu")
    assert context_module.get_mc2_mask() is None
