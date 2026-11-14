# SPDX-License-Identifier: Apache-2.0
"""Historical tail preparation must publish ABI4 direct descriptors safely."""

import ast
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import pytest
import torch

ref = run_path(str(Path(__file__).with_name("test_kvio_miss_plan_contract.py")))
Pointer = ref["Pointer"]


class CPU(ref["CPU"]):
    uint8 = torch.uint8


@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("width", [64, 512, 576])
def test_historical_tail_uses_selected_descriptor_layout(direct, width):
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/triton/sparse_offload_plan.py"
    names = ("_prepare_tail_pages", "prepare_tail_pages")
    nodes = [n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name in names]
    for node in nodes:
        node.decorator_list = []
    ns = dict(tl=CPU, torch=torch)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)
    kernel = ns["_prepare_tail_pages"]

    class Launch:
        def __getitem__(self, grid):
            assert grid == (1, 1)

            def call(*args, **kwargs):
                return kernel(*(Pointer(x) if isinstance(x, torch.Tensor) else x for x in args))

            return call

    ns["_prepare_tail_pages"] = Launch()
    capacity, page, stride = 4, 128, 16768
    ws = SimpleNamespace(
        **{n: torch.full((capacity,), -777, dtype=torch.int64) for n in ("mr_ids", "mr_offsets", "block_lengths")}
    )
    ws.io_nums = torch.zeros(2, dtype=torch.int64)
    ws.error_code = torch.zeros(1, dtype=torch.int32)
    ws.block_ids = torch.full((0 if direct else capacity,), -777, dtype=torch.int64)
    ws.hash_table = torch.full((0 if direct else 8 * capacity,), -777, dtype=torch.int64)
    ws.remote_offsets = torch.full((capacity,), -777, dtype=torch.int64) if direct else None
    cache = torch.full((1, stride, 1, width), 0xA5, dtype=torch.uint8)
    host = torch.empty((40, page, 1, width), device="meta", dtype=torch.uint8)
    metadata = SimpleNamespace(
        num_decodes=1,
        req_ids_tensor=torch.tensor([1]),
        seq_lens=torch.tensor([2303]),
        cum_query_lens=torch.tensor([1]),
        block_table=torch.arange(1, 33, dtype=torch.int32)[None],
    )
    tags = torch.full((1, 2), -1, dtype=torch.int32)
    valid = torch.zeros((1, 2, page), dtype=torch.uint8)
    dirty, errors = torch.zeros_like(tags), torch.zeros(1, dtype=torch.int32)
    confirmed, origin = torch.zeros(1, dtype=torch.int32), torch.full((1,), -1, dtype=torch.int32)
    pools, host_blocks = torch.full((1,), -1, dtype=torch.int32), torch.full((1, 2), -1, dtype=torch.int32)
    ns["prepare_tail_pages"](
        cache,
        host,
        metadata,
        tags,
        valid,
        dirty,
        errors,
        confirmed,
        origin,
        pools,
        host_blocks,
        page,
        True,
        host_address=torch.zeros(1, dtype=torch.int64),
        native_workspace=ws,
        native_mr=7,
        native_remote=2**40,
    )
    assert ws.io_nums.tolist() == [1, 0]
    assert ws.error_code.item() == errors.item() == 0
    assert ws.mr_ids[0] == 7 and ws.mr_offsets[0] == (stride - page) * width
    assert ws.block_lengths[0] == 126 * width
    expected = 2**40 + 18 * page * width
    if direct:
        assert ws.remote_offsets[0] == expected
        assert ws.remote_offsets[1:].tolist() == [-777] * (capacity - 1)
    else:
        assert ws.block_ids[0] == 2
        assert ws.hash_table[4:6].tolist() == [2, expected]
    assert tags.tolist() == [[-1, 17]] and dirty.tolist() == [[0, 1]]
    assert valid[0, 1].sum() == 127
    assert confirmed.item() == origin.item() == 2302
    assert pools.item() == 0 and host_blocks.tolist() == [[17, 18]]
    assert bool((cache[:, : stride - page] == 0xA5).all())
    assert bool((cache[:, stride - page :] == 0).all())
