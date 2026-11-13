# SPDX-License-Identifier: Apache-2.0
"""Fused status publication keeps first error and invalidates every route."""

import ast
from pathlib import Path
from runpy import run_path

import pytest
import torch

_reference = run_path(str(Path(__file__).with_name("test_kvio_miss_plan_contract.py")))
CPU, Pointer = (_reference[name] for name in ("CPU", "Pointer"))


@pytest.mark.parametrize("previous,current", [(0, 0), (0, -53), (-55, 0), (-55, -53)])
def test_fused_finalize_counters_and_fail_closed_routes(previous, current):
    source = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/triton/kvio_graph.py"
    node = next(
        n for n in ast.parse(source.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "_finalize_gather"
    )
    node.decorator_list = []
    namespace = {"tl": CPU}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), namespace)
    batch = torch.tensor([current], dtype=torch.int32)
    latch = torch.tensor([previous], dtype=torch.int32)
    io = torch.tensor([10, 0], dtype=torch.int64)
    counters = torch.zeros(2, dtype=torch.int64)
    ready = torch.ones((4, 2096), dtype=torch.int16)
    table = torch.full((4, 5), 127, dtype=torch.int32)
    for pid in range((ready.numel() + 255) // 256):
        CPU.pid = pid
        namespace["_finalize_gather"](
            *map(Pointer, [batch, latch, io, counters, ready, table]), ready.numel(), table.numel(), 2080, 2048, 16, 256
        )
    error = previous or current
    assert int(latch[0]) == int(batch[0]) == error
    assert counters.tolist() == [1, 0 if error else 10]
    if error:
        assert bool((ready[:, 32:2080] == 0).all())
        assert bool((ready[:, 2084] == -1).all())
        assert bool((table == 0).all())
    else:
        assert bool((ready == 1).all()) and bool((table == 127).all())
