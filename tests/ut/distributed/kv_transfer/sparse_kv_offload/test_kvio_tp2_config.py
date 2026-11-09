# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Admit symmetric TP2/4/8 online eager/FULL decode; preserve TP1."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from vllm_ascend.ascend_config import SparseKVOffloadConfig
from vllm_ascend.utils import AscendDeviceType


def config(tp=2):
    return SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype="int8"),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(index_topk=2048), max_model_len=8192, enforce_eager=True
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            pipeline_parallel_size=1,
        ),
        kv_transfer_config=SimpleNamespace(
            is_kv_consumer=True, kv_connector_extra_config={"transfer_backend": "kvio", "kvio_mock": True}
        ),
        speculative_config=None,
        use_v2_model_runner=False,
    )


def offload(**kwargs):
    return SparseKVOffloadConfig(
        enabled=True, transfer_backend="kvio", kvio_mock=True, lookup_backend="turbo_lookup", **kwargs
    )


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
@pytest.mark.parametrize("enforce_eager", [True, False], ids=["eager", "full"])
def test_explicit_kvio_online_decode_topology_is_supported(tp, enforce_eager):
    vc = config(tp)
    vc.model_config.enforce_eager = enforce_eager
    with patch("vllm_ascend.ascend_config.get_ascend_device_type", return_value=AscendDeviceType.A3):
        offload()._validate_preconditions(vc)


@pytest.mark.parametrize("enforce_eager", [True, False], ids=["eager", "full"])
@pytest.mark.parametrize("tp", [2, 4, 8])
@pytest.mark.parametrize("failure", ["mtp", "connector", "pipeline", "prefill-cp", "decode-cp", "larger-tp"])
def test_tp_rejects_unimplemented_execution_or_missing_connector(failure, enforce_eager, tp):
    vc = config(tp)
    vc.model_config.enforce_eager = enforce_eager
    if failure == "mtp":
        vc.speculative_config = SimpleNamespace(num_speculative_tokens=3)
    elif failure == "connector":
        vc.kv_transfer_config.kv_connector_extra_config = {}
    else:
        dimension = {
            "pipeline": "pipeline_parallel_size",
            "prefill-cp": "prefill_context_parallel_size",
            "decode-cp": "decode_context_parallel_size",
            "larger-tp": "tensor_parallel_size",
        }[failure]
        setattr(vc.parallel_config, dimension, 16 if failure == "larger-tp" else 2)
    with pytest.raises(ValueError, match="KVIO"):
        offload()._validate_preconditions(vc)


@pytest.mark.parametrize("hidden,followers", [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize("enforce_eager", [True, False], ids=["eager", "full"])
@pytest.mark.parametrize("tp", [2, 4, 8])
def test_tp_accepts_independent_and_combined_prefetch(hidden, followers, enforce_eager, tp):
    vc = config(tp)
    vc.model_config.enforce_eager = enforce_eager
    with patch("vllm_ascend.ascend_config.get_ascend_device_type", return_value=AscendDeviceType.A3):
        options = offload(enable_prefetch_with_hidden_states=hidden, prefetch_indexshare_kv=followers)
        options._validate_preconditions(vc)
    assert options.use_gather_sfa


def test_tp1_graph_behavior_is_preserved():
    vc = config(1)
    vc.model_config.enforce_eager = False
    with patch("vllm_ascend.ascend_config.get_ascend_device_type", return_value=AscendDeviceType.A3):
        offload()._validate_preconditions(vc)
