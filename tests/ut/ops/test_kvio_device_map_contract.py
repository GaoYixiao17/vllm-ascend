# SPDX-License-Identifier: Apache-2.0
"""Endpoint selection follows physical IDs even when visibility reorders cards."""

import ast
import ctypes
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest


def resolver():
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/distributed/kv_transfer/sparse_kv_offload/kvio_urma.py"
    node = next(
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "resolve_urma_device"
    )
    ns = dict(ctypes=ctypes)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), ns)
    return ns["resolve_urma_device"]


def test_legacy_explicit_endpoint_needs_no_physical_query():
    with patch.object(ctypes, "CDLL", side_effect=AssertionError("unexpected lookup")):
        assert resolver()(SimpleNamespace(kvio_urma_device="udmac0d1e2"), 0) == "udmac0d1e2"


@pytest.mark.parametrize("physical,expected", [(1, "udmac0d1e2"), (5, "udmac1d1e2"), (7, None)])
def test_mapping_never_uses_logical_id_or_silent_fallback(physical, expected):
    def query(logical, pointer):
        assert logical == 0
        pointer._obj.value = physical
        return 0

    cfg = SimpleNamespace(kvio_urma_devices={1: "udmac0d1e2", 5: "udmac1d1e2"}, kvio_urma_device="wrong")
    with patch.object(ctypes, "CDLL", return_value=SimpleNamespace(aclrtGetPhyDevIdByLogicDevId=query)):
        if expected is None:
            with pytest.raises(ValueError, match="physical NPU 7"):
                resolver()(cfg, 0)
        else:
            assert resolver()(cfg, 0) == expected
