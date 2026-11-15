# SPDX-License-Identifier: Apache-2.0
"""Run real writeback wrappers/kernels on CPU to validate block publication."""

import ast
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import pytest
import torch

_reference = run_path(str(Path(__file__).with_name("test_kvio_miss_plan_contract.py")))
CPU, Pointer = (_reference[name] for name in ("CPU", "Pointer"))


class Kernel:
    def __init__(self, function):
        self.function = function

    def __getitem__(self, grid):
        def launch(*args):
            args = [Pointer(x) if isinstance(x, torch.Tensor) else x for x in args]
            return self.function(*args)

        return launch


def writeback():
    source = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/triton/kvio_writeback.py"
    nodes = [n for n in ast.parse(source.read_text()).body if isinstance(n, ast.FunctionDef)]
    for node in nodes:
        node.decorator_list = []

    def latch(error, sticky):
        sticky[0] = sticky[0] or error[0]

    shared = source.with_name("storage_block.py")
    helpers = [n for n in ast.parse(shared.read_text()).body if isinstance(n, ast.FunctionDef)]
    for node in helpers:
        node.decorator_list = []
    helper_ns = dict(tl=CPU)
    exec(compile(ast.Module(body=helpers, type_ignores=[]), str(shared), "exec"), helper_ns)
    namespace = dict(
        accepted_prefix=helper_ns["accepted_prefix"],
        completed_block=helper_ns["completed_block"],
        tl=CPU,
        triton=SimpleNamespace(next_power_of_2=lambda n: 1 << (n - 1).bit_length()),
        latch_submission_error=latch,
    )
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), namespace)
    for name in ("_plan_writeback", "_validate_completion", "_commit_writeback"):
        namespace[name] = Kernel(namespace[name])
    return SimpleNamespace(**namespace)


def fixture(widths, direct=True, capacity=8):
    page, stride = 128, 8448
    geometry = torch.tensor(
        [[3, 2**40, 8, widths[0], stride, 0], [7, 2**41, 8, widths[1], stride, 0]], dtype=torch.int64
    )
    snapshot = torch.full((capacity, 3), -777, dtype=torch.int64)
    tags = torch.tensor([2, 1, 2, 1], dtype=torch.int32)
    valid = torch.zeros(4, page, dtype=torch.uint8)
    valid[:, :4] = 1
    valid[1::2] = 1
    dirty = torch.ones(4, dtype=torch.int32)
    workspace = SimpleNamespace(
        **{
            name: torch.full((capacity,), -777, dtype=torch.int64) for name in ("mr_ids", "mr_offsets", "block_lengths")
        },
        block_ids=torch.full((0 if direct else capacity,), -777, dtype=torch.int64),
        storage_offsets=torch.full((0 if direct else capacity,), -777, dtype=torch.int64),
        hash_table=torch.full((0 if direct else 8 * capacity,), -777, dtype=torch.int64),
        remote_offsets=torch.full((capacity,), -777, dtype=torch.int64) if direct else None,
        io_nums=torch.zeros(2, dtype=torch.int64),
        error_code=torch.zeros(1, dtype=torch.int32),
    )
    return geometry, snapshot, tags, valid, dirty, workspace


def plan(module, data, accepted):
    geometry, snapshot, tags, valid, dirty, workspace = data
    samples = torch.full((1, 4), -1, dtype=torch.int64)
    samples[0, :accepted] = 42
    module.plan_writeback(
        geometry,
        snapshot,
        tags,
        valid,
        dirty,
        torch.tensor([0]),
        torch.tensor([[2, 1]]),
        torch.tensor([252]),
        samples,
        workspace,
        1,
        1,
        128,
        1,
    )


@pytest.mark.parametrize("widths", [(576, 64), (656, 0), (1024, 128)])
@pytest.mark.parametrize("accepted", range(5))
@pytest.mark.parametrize("direct", [True, False])
def test_only_complete_accepted_blocks_emit_one_descriptor_per_plane(widths, accepted, direct):
    module, data = writeback(), fixture(widths, direct)
    geometry, snapshot, tags, valid, dirty, workspace = data
    plan(module, data, accepted)
    count = sum(w > 0 for w in widths) if accepted == 4 else 0
    assert workspace.io_nums.tolist() == [count, 0]
    assert workspace.error_code.item() == 0
    for index in range(count):
        assert workspace.mr_ids[index] == geometry[index, 0]
        assert workspace.mr_offsets[index] == (8448 - 128) * widths[index]
        assert workspace.block_lengths[index] == 128 * widths[index]
        remote = int(geometry[index, 1]) + 128 * widths[index]
        if direct:
            assert workspace.remote_offsets[index] == remote
        else:
            block = int(workspace.block_ids[index])
            assert workspace.hash_table[2 * block + 1] == remote
        assert snapshot[index].tolist() == [2 * index + 1, 1, 1]
    assert bool((workspace.block_lengths[count:] == -777).all())
    latch, counters = torch.zeros(1, dtype=torch.int32), torch.zeros(3, dtype=torch.int64)
    module.validate_writeback(snapshot, tags, valid, dirty, torch.tensor([[2, 1]]), workspace, latch, 1, 128)
    assert latch.item() == 0
    assert bool((dirty == 1).all())  # Completion validation alone cannot publish clean state.
    module.commit_writeback(snapshot, dirty, workspace, latch, counters)
    expected = [1, 1, 1, 1]
    for i in range(count):
        expected[2 * i + 1] = 0
    assert dirty.tolist() == expected
    assert counters.tolist() == [1, count, 128 * sum(widths) if count else 0]


@pytest.mark.parametrize("failure", ["tag", "host", "valid", "transport"])
def test_failure_keeps_block_dirty(failure):
    module, data = writeback(), fixture((576, 64))
    _, snapshot, tags, valid, dirty, workspace = data
    plan(module, data, 4)
    host = torch.tensor([[2, 1]])
    latch, counters = torch.zeros(1, dtype=torch.int32), torch.zeros(3, dtype=torch.int64)
    if failure == "tag":
        tags[1] = 3
    elif failure == "host":
        host[0, 1] = 3
    elif failure == "valid":
        valid[1, 127] = 0
    else:
        workspace.error_code[0] = -55
    module.validate_writeback(snapshot, tags, valid, dirty, host, workspace, latch, 1, 128)
    assert latch.item() == (-55 if failure == "transport" else -53)
    module.commit_writeback(snapshot, dirty, workspace, latch, counters)
    assert dirty.tolist() == [1, 1, 1, 1]
    assert counters.tolist() == [1, 0, 0]


def test_descriptor_overflow_does_not_publish_a_partial_block_batch():
    module, data = writeback(), fixture((576, 64), capacity=1)
    _, snapshot, tags, valid, dirty, workspace = data
    plan(module, data, 4)
    assert workspace.io_nums.tolist() == [1, 1]
    assert workspace.error_code.item() == -54
    latch, counters = torch.zeros(1, dtype=torch.int32), torch.zeros(3, dtype=torch.int64)
    module.validate_writeback(snapshot, tags, valid, dirty, torch.tensor([[2, 1]]), workspace, latch, 1, 128)
    module.commit_writeback(snapshot, dirty, workspace, latch, counters)
    assert latch.item() == -54
    assert dirty.tolist() == [1, 1, 1, 1]


def test_invalid_remote_block_is_rejected_before_submission():
    module, data = writeback(), fixture((576, 64))
    data[0][:, 2] = 1  # Physical block 1 is outside the registered page geometry.
    plan(module, data, 4)
    assert data[-1].io_nums.tolist() == [0, 0]
    assert data[-1].error_code.item() == -53
    assert data[4].tolist() == [1, 1, 1, 1]


def test_clean_complete_block_is_not_written_again():
    module, data = writeback(), fixture((576, 64))
    data[4][1::2] = 0
    plan(module, data, 4)
    assert data[-1].io_nums.tolist() == [0, 0]
    assert data[-1].error_code.item() == 0
    assert data[4].tolist() == [1, 0, 1, 0]


@pytest.mark.parametrize("count", [0, 1, 255, 256, 257, 4096, 5056])
@pytest.mark.parametrize("record_io", [False, True])
def test_full_model_commit_uses_bounded_vectors_and_exact_counters(count, record_io):
    module = writeback()
    capacity = 5056
    # Nontrivial destination order catches chunk-relative indexing mistakes.
    states = torch.arange(capacity, dtype=torch.int64).flip(0) * 2 + 1
    snapshot = torch.stack((states, torch.zeros_like(states), torch.zeros_like(states)), dim=1)
    dirty = torch.ones(2 * capacity + 1, dtype=torch.int32)
    lengths = torch.arange(capacity, dtype=torch.int64) * 17 + 83968
    workspace = SimpleNamespace(io_nums=torch.tensor([count, 0]), mr_ids=torch.empty(capacity), block_lengths=lengths)
    latch = torch.zeros(1, dtype=torch.int32)
    counters = torch.tensor([7, 11, 13], dtype=torch.int64)
    original_arange = CPU.arange
    widths = []

    def bounded_arange(start, stop):
        widths.append(stop - start)
        assert stop - start <= 256, "full-model commit must not allocate an 8192-lane vector"
        return original_arange(start, stop)

    CPU.arange = staticmethod(bounded_arange)
    try:
        module.commit_writeback(snapshot, dirty, workspace, latch, counters, record_io=record_io)
    finally:
        CPU.arange = staticmethod(original_arange)
    expected = torch.ones_like(dirty)
    expected[states[:count]] = 0
    assert torch.equal(dirty, expected)
    assert len(widths) == (count + 255) // 256
    assert counters.tolist() == ([8, 11 + count, 13 + int(lengths[:count].sum())] if record_io else [7, 11, 13])


@pytest.mark.parametrize("failure_index", [0, 255, 256, 5055])
def test_full_model_validation_failure_keeps_every_chunk_dirty(failure_index):
    module = writeback()
    capacity, page = 5056, 128
    # One plane, 2528 pools, two parity states each. All tags and host routes
    # are initially valid; a mismatch anywhere must prevent all publication.
    states = torch.arange(capacity, dtype=torch.int64)
    snapshot = torch.stack((states, torch.ones_like(states), states % 2), dim=1)
    tags = torch.ones(capacity, dtype=torch.int32)
    tags[failure_index] = 2
    dirty = torch.ones(capacity, dtype=torch.int32)
    valid = torch.ones(capacity, page, dtype=torch.uint8)
    host = torch.tensor([[0, 1]], dtype=torch.int64).repeat(capacity // 2, 1)
    workspace = SimpleNamespace(
        io_nums=torch.tensor([capacity, 0]),
        mr_ids=torch.empty(capacity),
        block_lengths=torch.full((capacity,), 83968, dtype=torch.int64),
        error_code=torch.zeros(1, dtype=torch.int32),
    )
    latch = torch.zeros(1, dtype=torch.int32)
    counters = torch.zeros(3, dtype=torch.int64)
    module.validate_writeback(snapshot, tags, valid, dirty, host, workspace, latch, capacity // 2, page)
    assert latch.item() == -53
    module.commit_writeback(snapshot, dirty, workspace, latch, counters)
    assert bool((dirty == 1).all())
    assert counters.tolist() == [1, 0, 0]
