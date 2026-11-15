# SPDX-License-Identifier: Apache-2.0
"""Run the real guard kernel on CPU, including NaNs and partial blocks."""

import ast
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import pytest
import torch

reference = run_path(str(Path(__file__).with_name("test_kvio_miss_plan_contract.py")))
CPU, Pointer = reference["CPU"], reference["Pointer"]


def guard_functions():
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/triton/kvio_graph.py"
    nodes = [
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name in ("_guard_attention_output", "guard_attention_output")
    ]
    for node in nodes:
        node.decorator_list = []
    ns = dict(torch=torch, tl=CPU, triton=SimpleNamespace(cdiv=CPU.cdiv), _BLOCK_WORDS=256)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)
    return ns


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("error", [0, -53, -55])
@pytest.mark.parametrize("size", [0, 1, 255, 256, 259, 6144])
def test_guard_is_one_launch_and_keeps_input_storage(dtype, error, size):
    ns = guard_functions()
    kernel, launches = ns["_guard_attention_output"], []

    class Launch:
        def __getitem__(self, grid):
            def run(source, target, latch, n, block):
                launches.append(grid)
                for pid in range(grid[0]):
                    CPU.pid = pid
                    kernel(*map(Pointer, (source, target, latch)), n, block)

            return run

    ns["_guard_attention_output"] = Launch()
    source = torch.arange(size, dtype=dtype)
    if size:
        source[0] = float("nan")
    if size > 2:
        source[1], source[-1] = -float("inf"), float("inf")
    original = source.clone()
    result = ns["guard_attention_output"](source, torch.tensor([error], dtype=torch.int32))
    assert len(launches) == bool(size)
    assert result.shape == source.shape and result.dtype == source.dtype
    assert not torch._C._is_alias_of(source, result)
    torch.testing.assert_close(source, original, equal_nan=True)
    torch.testing.assert_close(result, torch.zeros_like(source) if error else source, equal_nan=True)


@pytest.mark.parametrize("error", [0, -53, -55])
@pytest.mark.parametrize("layout", ["noncontiguous", "float64", "complex64", "complex128"])
def test_guard_fallback_preserves_values_and_private_output(layout, error):
    ns = guard_functions()

    class NoKernel:
        def __getitem__(self, grid):
            raise AssertionError("Fallback must not launch the fused kernel")

    ns["_guard_attention_output"] = NoKernel()
    dtype = torch.float32 if layout == "noncontiguous" else getattr(torch, layout)
    source = torch.arange(12, dtype=torch.float32).reshape(3, 4).to(dtype)
    if layout == "noncontiguous":
        source = source.t()
        assert not source.is_contiguous()
    source[0, 0], source[-1, -1] = float("nan"), float("inf")
    original = source.clone()
    result = ns["guard_attention_output"](source, torch.tensor([error], dtype=torch.int32))
    assert result.shape == source.shape and result.dtype == source.dtype
    assert not torch._C._is_alias_of(source, result)
    torch.testing.assert_close(source, original, equal_nan=True)
    torch.testing.assert_close(result, torch.zeros_like(source) if error else source, equal_nan=True)
