# SPDX-License-Identifier: Apache-2.0
"""Execute mapped payload kernel with a CPU pointer interpreter and guard bytes."""

import ast
from pathlib import Path
from runpy import run_path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
ref = run_path(str(Path(__file__).with_name("test_kvio_miss_plan_contract.py")))


class CPU(ref["CPU"]):
    uint8 = torch.uint8

    @staticmethod
    def pointer_type(_):
        return None


class Address(ref["Pointer"]):
    def to(self, _):
        return self


@pytest.mark.parametrize("width", [64, 128, 576, 656, 1024])
@pytest.mark.parametrize("count,error,sticky", [(3, 0, 0), (0, 0, 0), (3, -53, 0), (3, 0, -55)])
def test_mapped_copy_preserves_slots_guards_and_poison(width, count, error, sticky):
    p = ROOT / "vllm_ascend/ops/triton/mapped_kv_gather.py"
    node = next(n for n in ast.parse(p.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "_copy")
    node.decorator_list = []
    ns = dict(tl=CPU)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(p), "exec"), ns)
    slots, sources = torch.tensor([5, 2, 7]), torch.tensor([3, 8, 1])
    host = (torch.arange(10 * width) % 251).to(torch.uint8)
    destination = torch.full((10 * width,), 0xA5, dtype=torch.uint8)
    expected = destination.clone().view(10, width)
    if count and not error and not sticky:
        expected[slots] = host.view(10, width)[sources]
    for pid in range(3):
        CPU.pid = pid
        ns["_copy"](
            *map(
                ref["Pointer"],
                [slots, sources, torch.tensor([count]), torch.tensor([error]), torch.tensor([sticky]), destination],
            ),
            Address(host),
            width,
            3,
            1 << (width - 1).bit_length(),
        )
    assert torch.equal(destination.view(10, width), expected)
