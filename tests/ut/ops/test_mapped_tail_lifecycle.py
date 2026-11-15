# SPDX-License-Identifier: Apache-2.0
"""CPU execution of production tail kernels, without NPU ordering claims."""

import ast
from itertools import product
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import pytest
import torch

_ref = run_path(str(Path(__file__).with_name("test_kvio_miss_plan_contract.py")))
Pointer = _ref["Pointer"]


class CPU(_ref["CPU"]):
    int8, uint8, bfloat16 = torch.int8, torch.uint8, torch.bfloat16
    pids = (0, 0, 0)
    memory = {}

    @classmethod
    def program_id(cls, axis):
        return cls.pids[axis]

    @classmethod
    def resolve(cls, address):
        return Pointer(cls.memory[int(address)])

    @staticmethod
    def device_assert(condition, message):
        assert bool(condition), message


class PointerCast(ast.NodeTransformer):
    """Resolve emulated addresses; preserve every production arithmetic branch."""

    def visit_Call(self, node):
        self.generic_visit(node)
        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "to"
            and node.args
            and isinstance(node.args[0], ast.Call)
            and isinstance(node.args[0].func, ast.Attribute)
            and node.args[0].func.attr == "pointer_type"
        ):
            return ast.copy_location(
                ast.Call(
                    func=ast.Attribute(value=ast.Name(id="tl", ctx=ast.Load()), attr="resolve", ctx=ast.Load()),
                    args=[node.func.value],
                    keywords=[],
                ),
                node,
            )
        return node


def kernels():
    source = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/triton/sparse_offload_plan.py"
    ns = dict(tl=CPU, torch=torch, triton=SimpleNamespace(next_power_of_2=lambda n: 1 << (n - 1).bit_length()))
    selected = {
        "_prepare_tail_pages",
        "prepare_tail_pages",
        "_commit_completed_tail_blocks",
        "commit_completed_tail_blocks",
    }
    for path, names in (
        (source.with_name("storage_block.py"), {"accepted_prefix", "completed_block"}),
        (source, selected),
    ):
        nodes = [n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name in names]
        for node in nodes:
            node.decorator_list = []
        tree = ast.fix_missing_locations(PointerCast().visit(ast.Module(body=nodes, type_ignores=[])))
        exec(compile(tree, str(path), "exec"), ns)

    class Kernel:
        def __init__(self, fn):
            self.fn = fn

        def __getitem__(self, grid):
            def call(*args, **kwargs):
                pointers = [Pointer(x) if isinstance(x, torch.Tensor) else x for x in args]
                for pids in product(*(range(n) for n in grid)):
                    CPU.pids = (*pids, *(0 for _ in range(3 - len(pids))))
                    self.fn(*pointers)

            return call

    for name in ("_prepare_tail_pages", "_commit_completed_tail_blocks"):
        ns[name] = Kernel(ns[name])
    return SimpleNamespace(**ns)


class Tail:
    page, stride, width, layers = 128, 768, 8, 2

    def __init__(self, initial):
        CPU.memory = {}
        self.ops = kernels()
        self.cache = [torch.full((1, self.stride, 1, self.width), -91, dtype=torch.int8) for _ in range(self.layers)]
        self.host = [torch.full((8, self.page, 1, self.width), -53, dtype=torch.int8) for _ in range(self.layers)]
        self.oracle = [torch.zeros((8 * self.page, self.width), dtype=torch.int8) for _ in range(self.layers)]
        self.table = torch.tensor([[5, 2, 7, 1, 6, 0, 4, 3]], dtype=torch.int32)
        for layer in range(self.layers):
            for pos in range(initial):
                value = self.payload(layer, pos, 0)
                self.host[layer][self.table[0, pos // self.page], pos % self.page, 0] = value
                self.oracle[layer][pos] = value
        self.tags = torch.full((2, self.layers, 1, 2), -1, dtype=torch.int32)
        self.valid = torch.zeros((*self.tags.shape, self.page), dtype=torch.uint8)
        self.dirty = torch.zeros_like(self.tags)
        self.errors = torch.zeros(self.layers, 1, dtype=torch.int32)
        self.confirmed = torch.zeros(1, dtype=torch.int32)
        self.origin = torch.full((1,), -1, dtype=torch.int32)
        self.pools = torch.full((1,), -1, dtype=torch.int32)
        self.blocks = torch.full((1, 2), -1, dtype=torch.int32)
        self.addresses = torch.tensor(
            [[c.data_ptr() for c in self.cache], [0, 0], [h.data_ptr() for h in self.host], [0, 0]], dtype=torch.int64
        )
        for tensor in self.cache + self.host:
            CPU.memory[tensor.data_ptr()] = tensor

    def payload(self, layer, pos, version):
        return ((torch.arange(self.width) * 39 + pos * 13 + layer * 79 + version * 17) % 256).to(torch.int8)

    def prepare(self, layer, begin, end):
        metadata = SimpleNamespace(
            num_decodes=1,
            req_ids_tensor=torch.tensor([1]),
            seq_lens=torch.tensor([end]),
            cum_query_lens=torch.tensor([end - begin]),
            block_table=self.table,
        )
        self.ops.prepare_tail_pages(
            self.cache[layer],
            self.host[layer],
            metadata,
            self.tags[0, layer],
            self.valid[0, layer],
            self.dirty[0, layer],
            self.errors[layer],
            self.confirmed,
            self.origin,
            self.pools,
            self.blocks,
            self.page,
            layer == 0,
        )

    def produce(self, layer, begin, end, version):
        self.prepare(layer, begin, end)
        for pos in range(begin, end):
            slot = self.stride - 3 * self.page + (pos // self.page % 2) * 2 * self.page + pos % self.page
            value = self.payload(layer, pos, version)
            self.cache[layer][0, slot, 0] = value
            self.oracle[layer][pos] = value

    def commit(self, accepted):
        samples = torch.full((1, 4), -1, dtype=torch.int64)
        samples[0, :accepted] = 11
        self.ops.commit_completed_tail_blocks(
            self.addresses,
            self.tags,
            self.valid,
            self.dirty,
            self.pools,
            self.blocks,
            self.confirmed,
            samples,
            1,
            self.cache[0],
            0,
            self.page,
            True,
        )
        prefix = int(self.confirmed[0]) + accepted
        for layer in range(self.layers):
            for logical in range(prefix // self.page):
                assert torch.equal(
                    self.host[layer][self.table[0, logical], :, 0],
                    self.oracle[layer][logical * self.page : (logical + 1) * self.page],
                ), (layer, logical, prefix)
        assert not bool(self.errors.any())


@pytest.mark.parametrize("initial", [0, 123, 124, 125, 126, 127, 128, 253, 255, 256])
@pytest.mark.parametrize("acceptances", [(4,), (1,), (1, 3, 2, 4)])
def test_mapped_mtp_tail_across_two_block_boundaries(initial, acceptances):
    tail = Tail(initial)
    prefix = initial
    step = 0
    while prefix < initial + 260:
        accepted = acceptances[step % len(acceptances)]
        tail.produce(0, prefix, prefix + 4, step)
        # First draft pass consumes the accepted target prefix; subsequent
        # phases extend it, but only acceptance may publish complete blocks.
        tail.produce(1, prefix, prefix + accepted, step)
        for phase in range(2):
            position = prefix + accepted + phase
            tail.produce(1, position, position + 1, step)
        tail.commit(accepted)
        prefix += accepted
        step += 1


@pytest.mark.parametrize("accepted", [0, 1, 2, 3])
def test_partial_acceptance_does_not_publish_uncommitted_block(accepted):
    tail = Tail(124)
    before = [tensor.clone() for tensor in tail.host]
    for layer in range(2):
        tail.produce(layer, 124, 128, 7)
    tail.commit(accepted)
    assert all(torch.equal(a, b) for a, b in zip(before, tail.host))
    assert tail.dirty[0, :, 0, 0].tolist() == [1, 1]


@pytest.mark.parametrize("position", [126, 127, 128, 129, 254, 255, 256, 257])
@pytest.mark.parametrize("advance", [False, True])
def test_draft_prolog_slots_match_tail_parity(position, advance):
    source = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/triton/sparse_offload_plan.py"
    node = next(
        n
        for n in ast.parse(source.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "_prepare_positions_and_prolog_slots"
    )
    node.decorator_list = []
    ns = dict(tl=CPU)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), ns)
    positions = torch.tensor([position], dtype=torch.int32)
    output = torch.zeros_like(positions)
    slots = torch.zeros(1, dtype=torch.int64)
    CPU.pids = (0, 0, 0)
    ns[node.name](
        *map(
            Pointer,
            [
                positions,
                positions,
                output,
                torch.tensor([0]),
                torch.tensor([1]),
                torch.tensor([1]),
                positions,
                positions,
                slots,
            ],
        ),
        1,
        1,
        1,
        1,
        1,
        4,
        Tail.stride,
        1,
        128,
        False,
        advance,
        1024,
        1,
    )
    expected = position + int(advance)
    assert output.item() == expected
    assert slots.item() == Tail.stride - 384 + (expected // 128 % 2) * 256 + expected % 128
