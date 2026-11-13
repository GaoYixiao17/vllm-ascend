# SPDX-License-Identifier: Apache-2.0
"""Admission tests for the implemented A5 TP1 eager/Graph decode transport scope."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from vllm_ascend.ascend_config import SparseKVOffloadConfig
from vllm_ascend.utils import AscendDeviceType


def config(tp=1):
    return SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype="auto"),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(index_topk=2048), max_model_len=8192, enforce_eager=True
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            pipeline_parallel_size=1,
        ),
        kv_transfer_config=SimpleNamespace(is_kv_consumer=True, kv_connector_extra_config={"transfer_backend": "kvio"}),
        speculative_config=None,
        use_v2_model_runner=False,
    )


def native(**options):
    values = dict(
        enabled=True,
        transfer_backend="kvio",
        lookup_backend="turbo_lookup",
        kvio_urma_endpoint="/run/endpoint.yaml",
        kvio_urma_library="/opt/libkvio_urma.so",
        kvio_urma_kernel="/opt/kernel.o",
    )
    values.update(options)
    return SparseKVOffloadConfig(**values)


@pytest.mark.parametrize("eager", [False, True])
def test_native_admits_explicit_a5_tp1_connector(eager):
    vc = config(1)
    vc.model_config.enforce_eager = eager
    with patch("vllm_ascend.ascend_config.get_ascend_device_type", return_value=AscendDeviceType.A5):
        native(kvio_urma_aivs=64)._validate_preconditions(vc)


@pytest.mark.parametrize("method", ["deepseek_mtp", "mtp"])
@pytest.mark.parametrize("eager", [False, True])
def test_native_admits_mtp3(method, eager):
    vc = config(1)
    vc.model_config.enforce_eager = eager
    vc.speculative_config = SimpleNamespace(num_speculative_tokens=3, method=method, enforce_eager=eager)
    with patch("vllm_ascend.ascend_config.get_ascend_device_type", return_value=AscendDeviceType.A5):
        native()._validate_preconditions(vc)


@pytest.mark.parametrize("method,eager", [("eagle", True), ("eagle", False)])
def test_native_rejects_other_speculation(method, eager):
    vc = config(1)
    vc.speculative_config = SimpleNamespace(num_speculative_tokens=3, method=method, enforce_eager=eager)
    with (
        patch("vllm_ascend.ascend_config.get_ascend_device_type", return_value=AscendDeviceType.A5),
        pytest.raises(ValueError, match="MTP3"),
    ):
        native()._validate_preconditions(vc)


@pytest.mark.parametrize("failure", ["tp", "speculation", "connector", "a3"])
def test_native_rejects_unimplemented_topology(failure):
    vc = config(1)
    if failure == "tp":
        vc.parallel_config.tensor_parallel_size = 2
    elif failure == "speculation":
        vc.speculative_config = SimpleNamespace(num_speculative_tokens=1)
    elif failure == "connector":
        vc.kv_transfer_config.kv_connector_extra_config = {}
    hardware = AscendDeviceType.A3 if failure == "a3" else AscendDeviceType.A5
    with (
        patch("vllm_ascend.ascend_config.get_ascend_device_type", return_value=hardware),
        pytest.raises(ValueError),
    ):
        native()._validate_preconditions(vc)


@pytest.mark.parametrize(
    "options",
    [
        dict(kvio_urma_endpoint=""),
        dict(kvio_urma_library=""),
        dict(kvio_urma_kernel=""),
        dict(kvio_urma_aivs=3),
        dict(kvio_urma_aivs=128),
        dict(kvio_urma_window=0),
        dict(kvio_urma_window=17),
        dict(prefetch_indexshare_kv=True),
    ],
)
def test_native_requires_complete_artifacts_and_supported_options(options):
    with pytest.raises(ValueError):
        native(**options)


@pytest.mark.parametrize("legacy", [False, True])
def test_removed_mock_switch_is_rejected_instead_of_enabling_real_io(legacy):
    with pytest.raises(ValueError, match="kvio_mock was removed"):
        native(kvio_mock=legacy)
