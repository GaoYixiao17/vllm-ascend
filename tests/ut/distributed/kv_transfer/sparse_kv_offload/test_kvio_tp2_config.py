# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Admit only the implemented TP2 online eager topology; preserve TP1."""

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


@pytest.mark.parametrize("tp", [1, 2])
def test_explicit_kvio_online_eager_topology_is_supported(tp):
    with patch("vllm_ascend.ascend_config.get_ascend_device_type", return_value=AscendDeviceType.A3):
        offload()._validate_preconditions(config(tp))


@pytest.mark.parametrize("failure", ["graph", "mtp", "connector", "pipeline", "prefill-cp", "decode-cp", "larger-tp"])
def test_tp2_rejects_unimplemented_execution_or_missing_connector(failure):
    vc = config()
    if failure == "graph":
        vc.model_config.enforce_eager = False
    elif failure == "mtp":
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
        setattr(vc.parallel_config, dimension, 4 if failure == "larger-tp" else 2)
    with pytest.raises(ValueError, match="KVIO"):
        offload()._validate_preconditions(vc)


@pytest.mark.parametrize("prefetch", ["prefetch_indexshare_kv", "enable_prefetch_with_hidden_states"])
def test_tp2_prefetch_requires_a_separate_validated_stage(prefetch):
    with pytest.raises(ValueError, match="prefetch"):
        offload(**{prefetch: True})._validate_preconditions(config())


def test_tp1_graph_behavior_is_preserved():
    vc = config(1)
    vc.model_config.enforce_eager = False
    with patch("vllm_ascend.ascend_config.get_ascend_device_type", return_value=AscendDeviceType.A3):
        offload()._validate_preconditions(vc)
