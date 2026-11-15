# SPDX-License-Identifier: Apache-2.0
"""Local RA endpoint names are machine-specific and must survive configuration."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("endpoint", [None, "udmac0d1e2", "udmac0d0e2", "udmac0d0e3"])
def test_native_validation_preserves_explicit_local_endpoint(endpoint):
    source = Path(__file__).resolve().parents[3] / "benchmarks/npu_urma_minimal/native_validation.py"
    function = next(
        n for n in ast.parse(source.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "config"
    )
    namespace = {"SimpleNamespace": SimpleNamespace}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
    args = SimpleNamespace(endpoint="remote.yaml", library="lib.so", kernel="kernel.o", aivs=2, window=16)
    if endpoint is not None:
        args.urma_device = endpoint
    actual = namespace["config"](args)
    assert actual.kvio_urma_device == (endpoint or "udmac0d1e2")
    assert actual.kvio_urma_endpoint == "remote.yaml"
    assert actual.kvio_urma_aivs == 2 and actual.kvio_urma_window == 16


def validate_model_runtime_config(provider, **overrides):
    source = Path(__file__).resolve().parents[3] / "vllm_ascend/ascend_config.py"
    owner = next(
        n
        for n in ast.parse(source.read_text()).body
        if isinstance(n, ast.ClassDef) and n.name == "SparseKVOffloadConfig"
    )
    method = next(n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == "_validate_values")
    method.decorator_list = []
    namespace = {}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
    values = dict(
        transfer_backend="kvio",
        kvio_runtime=provider,
        kvio_urma_endpoint="",
        kvio_urma_library="",
        kvio_urma_kernel="",
        kvio_urma_devices={-1: ""},
        kvio_urma_aivs=3,
        kvio_urma_window=0,
        prefetch_indexshare_kv=False,
        enable_prefetch_with_hidden_states=False,
        lookup_backend="turbo_lookup",
        keep_device_kv_cache=False,
        use_gather_sfa=True,
        topk_buffer_size=4096,
        dram_size_per_dp_GB=4,
        prefetch_top_k=2048,
        async_maintain=False,
    )
    values.update(overrides)
    config = SimpleNamespace(**values)
    return namespace["_validate_values"](config)


def test_umc_model_initialization_does_not_require_unused_native_files_or_queue_settings():
    assert validate_model_runtime_config("umc").kvio_runtime == "umc"
    with pytest.raises(ValueError, match="kvio_urma_endpoint"):
        validate_model_runtime_config("ubc")


@pytest.mark.parametrize("provider", ("ubc", "umc"))
@pytest.mark.parametrize(
    "setting", ({"keep_device_kv_cache": True}, {"lookup_backend": "cpu"}, {"prefetch_indexshare_kv": True})
)
def test_model_policy_validation_is_the_same_for_both_runtimes(provider, setting):
    with pytest.raises(ValueError):
        validate_model_runtime_config(
            provider,
            kvio_urma_endpoint="endpoint",
            kvio_urma_library="lib.so",
            kvio_urma_kernel="kernel.o",
            kvio_urma_devices={},
            kvio_urma_aivs=2,
            kvio_urma_window=16,
            **setting,
        )
