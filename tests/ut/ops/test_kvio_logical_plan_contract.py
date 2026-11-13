# SPDX-License-Identifier: Apache-2.0
"""Actual logical/bind kernel bodies against independent address oracles."""

import ast
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import pytest
import torch

_reference = run_path(str(Path(__file__).with_name("test_kvio_miss_plan_contract.py")))
CPU, Pointer, case = (_reference[name] for name in ("CPU", "Pointer", "case"))

SOURCE = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/triton/kvio_logical_plan.py"


def kernels():
    tree = ast.parse(SOURCE.read_text())
    selected = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in ("_logical", "_publish", "_dense", "_bind"):
            node.decorator_list = []
            selected.append(node)
    namespace = {"tl": CPU}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace


def translate(data, dense=False, pool=0):
    member, query, ranks, prefix, table, ws = data
    rows = query.shape[0]
    member[:, 2084] = pool
    ready = member.clone()
    capacity = rows * 2048
    slots, sources = [torch.full((capacity,), -777, dtype=torch.int64) for _ in range(2)]
    funcs = kernels()
    if dense:
        CPU.pid = 0
        funcs["_dense"](
            *map(Pointer, [query, member, prefix, table, ready, slots, sources, ws.io, ws.error]),
            rows,
            table.shape[1],
            2080,
            128,
            8448 * (pool + 1),
            32,
        )
    else:
        segments = 1 << (rows * 4 - 1).bit_length()
        for pid in range(rows * 4):
            CPU.pid = pid
            funcs["_logical"](
                *map(Pointer, [ranks, member, query, prefix, table, ready, ws.counts, ws.errors, slots, sources]),
                rows,
                table.shape[1],
                128,
                8448 * (pool + 1),
                32,
                capacity,
                segments,
            )
        funcs["_publish"](*map(Pointer, [ws.counts, ws.errors, ws.io, ws.error]), rows * 4, capacity, segments)
    return SimpleNamespace(slots=slots, sources=sources, ready=ready, io=ws.io, error=ws.error)


def bind(logical, planes, geometry=(3, 7, 4096, 8192, 576, 64), capacity=None, previous=0):
    capacity = capacity or logical.slots.numel() * planes
    out = SimpleNamespace(
        **{k: torch.full((capacity,), -777, dtype=torch.int64) for k in ("mr", "offsets", "lengths", "remote")}
    )
    out.io = torch.full((2,), -777, dtype=torch.int64)
    out.error = torch.full((1,), -777, dtype=torch.int32)
    out.latch = torch.tensor([previous], dtype=torch.int32)
    out.ready = torch.full_like(logical.ready, -777)
    km, vm, kr, vr, kb, vb = geometry
    vb = vb if planes == 2 else 0
    emit = kernels()["_bind"]
    for pid in range((max(out.ready.numel(), capacity) + 255) // 256):
        CPU.pid = pid
        emit(
            *map(
                Pointer,
                [
                    logical.slots,
                    logical.sources,
                    logical.io,
                    logical.error,
                    logical.ready,
                    out.ready,
                    out.mr,
                    out.offsets,
                    out.lengths,
                    out.remote,
                    out.io,
                    out.error,
                    out.latch,
                ],
            ),
            out.ready.numel(),
            kb,
            vb,
            km,
            vm,
            kr,
            vr,
            logical.slots.numel(),
            capacity,
            256,
        )
    return out


@pytest.mark.parametrize("rows", [1, 4])
@pytest.mark.parametrize("width", [512, 1024])
@pytest.mark.parametrize("misses", [0, 1, 205, 2048])
@pytest.mark.parametrize("planes", [1, 2])
def test_one_logical_translation_binds_distinct_layer_addresses(rows, width, misses, planes):
    data = case(rows, width, misses, planes)
    logical = translate(data, pool=1)
    reference = translate(case(rows, width, misses, planes), dense=True, pool=1)
    assert int(logical.error[0]) == 0
    assert int(logical.io[0]) == rows * misses
    torch.testing.assert_close(logical.slots, reference.slots)
    torch.testing.assert_close(logical.sources, reference.sources)
    torch.testing.assert_close(logical.ready[:, 32:], reference.ready[:, 32:])
    before = (logical.slots.clone(), logical.sources.clone(), logical.ready.clone())
    for geometry in [(3, 7, 4096, 8192, 576, 64), (9, 11, 2**31 + 7, 2**40 + 17, 288, 32)]:
        out = bind(logical, planes, geometry)
        assert int(out.error[0]) == 0
        assert int(out.io[0]) == rows * misses * planes
        expected = []
        member, query, _, _, table, _ = data
        km, vm, kr, vr, kb, vb = geometry
        for row in range(rows):
            for rank in range(2048):
                code = int(member[row, 32 + rank])
                if code < 0:
                    token = int(query[row, rank])
                    source = int(table[row, token // 128]) * 128 + token % 128
                    slot = 8448 - code - 1
                    expected.append((km, slot * kb, kb, kr + source * kb))
                    if planes == 2:
                        expected.append((vm, slot * vb, vb, vr + source * vb))
        for i, want in enumerate(expected):
            assert (int(out.mr[i]), int(out.offsets[i]), int(out.lengths[i]), int(out.remote[i])) == want
    torch.testing.assert_close(logical.slots, before[0])
    torch.testing.assert_close(logical.sources, before[1])
    torch.testing.assert_close(logical.ready, before[2])


@pytest.mark.parametrize("failure", ["rank", "page", "marker"])
def test_invalid_logical_plan_never_emits_native_descriptors(failure):
    data = case(1, 512, 205, 1)
    if failure == "rank":
        data[2][0, 0] = 99999
    elif failure == "page":
        data[4].fill_(-1)
    else:
        data[0][0, 1] = 0
    logical = translate(data)
    out = bind(logical, 1)
    assert int(out.error[0]) == int(out.latch[0]) == -53
    assert bool((out.mr == -777).all())


def test_descriptor_plane_expansion_overflow_and_persistent_poison():
    logical = translate(case(1, 512, 205, 2))
    out = bind(logical, 2, capacity=128)
    assert int(out.error[0]) == -54 and int(out.io[1]) == 282
    assert bool((out.mr == -777).all())
    poisoned = bind(logical, 2, previous=-55)
    assert int(poisoned.error[0]) == -55
    assert bool((poisoned.mr == -777).all())


def test_invalid_logical_count_is_rejected_before_pointer_loads():
    logical = translate(case(1, 512, 205, 1))
    logical.io[0] = logical.slots.numel() + 1
    out = bind(logical, 1, capacity=8192)
    assert int(out.error[0]) == -53
    assert bool((out.mr == -777).all())
