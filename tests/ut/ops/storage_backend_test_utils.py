# SPDX-License-Identifier: Apache-2.0
"""Import real storage backends in isolation from vLLM and the NPU driver."""

import importlib
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import torch


def load_backends(monkeypatch, npu):
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu=npu))
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    package = ModuleType("storage_backend_contract")
    package.__path__ = [
        str(Path(__file__).resolve().parents[3] / "vllm_ascend/distributed/kv_transfer/sparse_kv_offload")
    ]
    monkeypatch.setitem(sys.modules, package.__name__, package)
    for name in ("storage_submission", "memfabric_backend", "urma_backend", "ubc_runtime", "asu_runtime", "asu_layout"):
        monkeypatch.delitem(sys.modules, f"{package.__name__}.{name}", raising=False)
    modules = {
        name: importlib.import_module(f"{package.__name__}.{name}")
        for name in ("storage_submission", "memfabric_backend", "urma_backend", "ubc_runtime")
    }
    return {
        "MemFabricMappedBackend": modules["memfabric_backend"].MemFabricMappedBackend,
        "UrmaKVBackend": modules["urma_backend"].UrmaKVBackend,
        "UbcRuntimeAdapter": modules["ubc_runtime"].UbcRuntimeAdapter,
        "create_backend": modules["storage_submission"].create_backend,
        "submit_storage": modules["storage_submission"].submit_storage,
    }
