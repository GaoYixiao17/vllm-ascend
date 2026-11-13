# SPDX-License-Identifier: Apache-2.0
"""Execute the actual planner bodies with CPU pointer/Tensor semantics.

This validates descriptor semantics, not Ascend compilation or NPU timing.
"""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

SOURCE = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/triton/kvio_miss_plan.py"


class Pointer:
    def __init__(self, data, offset=0):
        self.data, self.offset = data.reshape(-1), offset

    def __add__(self, offset):
        return Pointer(self.data, self.offset + offset)

    def __sub__(self, offset):
        return Pointer(self.data, self.offset - offset)


class CPU:
    int32, int64, int1, constexpr = torch.int32, torch.int64, torch.bool, int
    pid = 0

    @classmethod
    def program_id(cls, _):
        return cls.pid

    @staticmethod
    def arange(start, stop):
        return torch.arange(start, stop)

    @staticmethod
    def load(pointer, mask=True, other=0):
        offset = torch.as_tensor(pointer.offset, dtype=torch.int64)
        mask = torch.broadcast_to(torch.as_tensor(mask, dtype=torch.bool), offset.shape)
        result = torch.full(offset.shape, other, dtype=pointer.data.dtype)
        result[mask] = pointer.data[offset[mask]]
        return result

    @staticmethod
    def store(pointer, value, mask=True):
        offset = torch.as_tensor(pointer.offset, dtype=torch.int64)
        mask = torch.broadcast_to(torch.as_tensor(mask, dtype=torch.bool), offset.shape)
        value = torch.broadcast_to(torch.as_tensor(value, dtype=pointer.data.dtype), offset.shape)
        pointer.data[offset[mask]] = value[mask]

    @staticmethod
    def full(shape, value, dtype):
        return torch.full(shape, value, dtype=dtype)

    @staticmethod
    def cumsum(value, axis):
        return value.cumsum(axis)

    @staticmethod
    def cdiv(a, b):
        return (a + b - 1) // b

    @staticmethod
    def sum(value, axis):
        return value.sum(axis)

    @staticmethod
    def where(condition, yes, no):
        return torch.where(condition, yes, no)

    @staticmethod
    def minimum(a, b):
        return torch.minimum(torch.as_tensor(a), torch.as_tensor(b))

    @staticmethod
    def maximum(a, b):
        return torch.maximum(torch.as_tensor(a), torch.as_tensor(b))


def kernels():
    tree = ast.parse(SOURCE.read_text())
    selected = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in ("_emit", "_publish"):
            node.decorator_list = []
            selected.append(node)
    namespace = {"tl": CPU}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace["_emit"], namespace["_publish"]


def case(rows, width, misses, planes):
    # Exporter's half/sub partition and count fields; source tokens deliberately
    # have a different ordering from destination slots.
    member = torch.zeros(rows, 2096, dtype=torch.int16)
    member[:, 2086] = 8448
    query = torch.arange(2048, dtype=torch.int32)[None].repeat(rows, 1) * 3 % 4096
    ranks = torch.full((rows, 2048), -999, dtype=torch.int32)
    for row in range(rows):
        member[row, 32:2080] = torch.arange(2048, dtype=torch.int16) + 1 + row * 2048
        selected = torch.randperm(2048, generator=torch.Generator().manual_seed(7 + row))[:misses]
        member[row, 32 + selected] *= -1
        for half in range(2):
            member[row, half * 16 + 1] = 0x5A4E
            member[row, half * 16 + 14] = width
            for sub in range(1024 // width):
                begin = half * 1024 + sub * width
                positions = torch.sort(selected[(selected >= begin) & (selected < begin + width)]).values
                member[row, half * 16 + 8 + sub * 2] = len(positions)
                ranks[row, begin : begin + len(positions)] = positions.to(torch.int32)
    prefix = torch.full((rows,), 4096, dtype=torch.int32)
    table = torch.arange(32, dtype=torch.int32).flip(0)[None].repeat(rows, 1)
    ws = SimpleNamespace(
        **{n: torch.full((16384,), -777, dtype=torch.int64) for n in ["mr_ids", "blocks", "offsets", "lengths"]}
    )
    ws.hashes = torch.full((8 * 16384,), -777, dtype=torch.int64)
    ws.counts = torch.full((rows * 4,), -777, dtype=torch.int64)
    ws.errors = torch.full((rows * 4,), -777, dtype=torch.int32)
    ws.ready = member.clone()
    ws.io = torch.zeros(2, dtype=torch.int64)
    ws.error = torch.zeros(1, dtype=torch.int32)
    return member, query, ranks, prefix, table, ws


def execute(data, planes=1, capacity=16384):
    member, query, ranks, prefix, table, ws = data
    rows = query.shape[0]
    emit, publish = kernels()
    segments = 1 << (rows * 4 - 1).bit_length()
    for pid in range(rows * 4):
        CPU.pid = pid
        emit(
            *map(
                Pointer,
                [
                    ranks,
                    member,
                    query,
                    prefix,
                    table,
                    ws.ready,
                    ws.counts,
                    ws.errors,
                    ws.mr_ids,
                    ws.blocks,
                    ws.offsets,
                    ws.lengths,
                    ws.hashes,
                ],
            ),
            rows,
            32,
            128,
            8448,
            32,
            capacity,
            3,
            7,
            576,
            64 if planes == 2 else 0,
            4096,
            8192,
            segments,
        )
    publish(*map(Pointer, [ws.counts, ws.errors, ws.io, ws.error]), rows * 4, capacity, segments)
    return ws


@pytest.mark.parametrize("rows", [1, 4])
@pytest.mark.parametrize("width", [512, 1024])
@pytest.mark.parametrize("misses", [0, 1, 205, 2048])
@pytest.mark.parametrize("planes", [1, 2])
def test_exported_misses_match_independent_dense_descriptor_oracle(rows, width, misses, planes):
    data = case(rows, width, misses, planes)
    member, query, _, _, table, _ = data
    expected = []
    for row in range(rows):
        for rank in range(2048):
            code = int(member[row, 32 + rank])
            token = int(query[row, rank])
            if code < 0:
                physical = int(table[row, token // 128]) * 128 + token % 128
                expected.append((3, (-code - 1) * 576, 576, 4096 + physical * 576))
                if planes == 2:
                    expected.append((7, (-code - 1) * 64, 64, 8192 + physical * 64))
    ws = execute(data, planes)
    assert int(ws.error[0]) == 0
    assert int(ws.io[0]) == len(expected)
    for i, want in enumerate(expected):
        got = (int(ws.mr_ids[i]), int(ws.offsets[i]), int(ws.lengths[i]), int(ws.hashes[4 * (i + 1) + 1]))
        assert got == want
    assert bool((ws.mr_ids[len(expected) :] == -777).all())
    assert bool((ws.ready[:, 32:2080] >= 0).all())


@pytest.mark.parametrize("failure", ["count", "width", "rank", "marker", "page", "code"])
def test_invalid_export_fails_closed_without_out_of_bounds_access(failure):
    data = case(1, 512, 205, 1)
    member, _, ranks, _, table, _ = data
    if failure == "count":
        member[0, 8] = 32767
    elif failure == "width":
        member[0, 14] = -32768
    elif failure == "rank":
        ranks[0, 0] = 99999
    elif failure == "marker":
        member[0, 1] = 0
    elif failure == "page":
        table.fill_(-1)
    elif failure == "code":
        member[0, 32:2080].fill_(1)
    ws = execute(data)
    assert int(ws.error[0]) == (-54 if failure == "count" else -53)


def test_overflow_publishes_error_and_does_not_overrun_descriptor_capacity():
    data = case(1, 512, 205, 2)
    ws = execute(data, 2, capacity=128)
    assert int(ws.error[0]) == -54
    assert int(ws.io[0]) == 128
    assert bool((ws.mr_ids[128:] == -777).all())
