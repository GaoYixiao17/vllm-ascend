# SPDX-License-Identifier: Apache-2.0
"""Validate large-mapping probe bounds without importing NPU/MemFabric."""

import ast
from pathlib import Path

import pytest


def geometry():
    path = (
        Path(__file__).resolve().parents[3]
        / "benchmarks/sparse_kv_offload/a5/probes/validate_mapped_block_visibility.py"
    )
    fn = next(
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == "mapped_geometry"
    )
    namespace = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["mapped_geometry"]


def test_small_mapping_preserves_existing_extent():
    assert geometry()(79, 0, None, 64 << 20) == (26533888, 26533888, 0)


@pytest.mark.parametrize("prefix", [2 << 30, 4 << 30, 6706692096, 6710886400])
def test_large_backing_sparse_windows_above_32_bit(prefix):
    allocation, payload, guard = geometry()(79, prefix, 8 << 30, 8 << 30)
    assert allocation == 8 << 30 and payload == 26533888 and guard == 83968
    assert guard <= prefix and prefix + payload <= allocation
    assert prefix + 78 * 4 * 128 * 656 < allocation


@pytest.mark.parametrize(
    "args",
    [
        (0, 0, None, 64 << 20),
        (80, 0, None, 64 << 20),
        (79, -64, None, 64 << 20),
        (79, 1, None, 64 << 20),
        (79, 64, None, 64 << 20),
        (79, 4 << 30, 4 << 30, 8 << 30),
        (79, 4 << 30, 8 << 30, 64 << 20),
        (79, 1 << 63, None, 1 << 63),
        (79, 0, 1 << 63, 1 << 63),
        (79, 0, True, 64 << 20),
    ],
)
def test_invalid_geometry_fails_before_allocation(args):
    with pytest.raises(ValueError):
        geometry()(*args)
