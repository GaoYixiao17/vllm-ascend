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
