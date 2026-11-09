# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Layer offsets/MR IDs stay runtime launch scalars in eager and captured GET."""

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.kvio_mock_ops import KVIOPrimitiveMock
from vllm_ascend.ops.triton import kvio_mock

TOPK = 2048
CONTROL = 2080
ROWS = 2
STRIDE = 16
PAGE_SIZE = 4
HOST_PAGES = 4
TOKENS = (0, 5, 7)
LAYERS = 3


def _cache_keys():
    # Triton caches in this supported runtime are per JIT function/device.
    cached = kvio_mock._plan.cache.get(torch.npu.current_device(), {})
    assert cached, "Planner warmup must populate the inspected device cache"
    return set(cached)


def _case(packed):
    dtype, k_width, v_width = (torch.int8, 16, 0) if packed else (torch.bfloat16, 16, 8)
    keys = [torch.zeros((ROWS * STRIDE, k_width), dtype=dtype, device="npu") for _ in range(LAYERS)]
    values = [torch.zeros((ROWS * STRIDE, v_width), dtype=dtype, device="npu") for _ in range(LAYERS)]
    k_bytes, v_bytes = k_width * keys[0].element_size(), v_width * keys[0].element_size()
    span = HOST_PAGES * PAGE_SIZE * (k_bytes + v_bytes) + 128
    remote = torch.zeros(LAYERS * span + 128, dtype=torch.uint8, device="npu")
    primitive = KVIOPrimitiveMock(tuple(plane for pair in zip(keys, values) for plane in pair), remote, max_io=32)
    query = torch.full((ROWS, TOPK), -1, dtype=torch.int32, device="npu")
    member = torch.zeros((ROWS, 1, CONTROL + 16), dtype=torch.int16, device="npu")
    member[:, 0, CONTROL + 4] = torch.arange(ROWS, dtype=torch.int32, device="npu").to(torch.int16)
    member[:, 0, CONTROL + 6] = STRIDE
    prefix = torch.full((ROWS,), 8, dtype=torch.int32, device="npu")
    table = torch.tensor([[2, 0], [3, 1]], dtype=torch.int32, device="npu")
    calls = []
    for layer in range(LAYERS):
        host_k = layer * span + (0, 1, 16)[layer]
        host_v = host_k + HOST_PAGES * PAGE_SIZE * k_bytes + 17
        args = (
            query,
            member,
            prefix,
            table,
            keys[layer],
            values[layer],
            torch.tensor([host_k, HOST_PAGES], dtype=torch.int64),
            torch.tensor([host_v, HOST_PAGES], dtype=torch.int64),
            torch.empty_like(member),
            PAGE_SIZE,
            CONTROL,
            8,
        )
        calls.append((args, {"key_mr_id": 2 * layer, "value_mr_id": 2 * layer + 1}))
    return primitive, calls


def _set_inputs(calls, count):
    query, member = calls[0][0][:2]
    query.fill_(-1)
    member[:, 0, CONTROL - TOPK : CONTROL].zero_()
    if count:
        query[:, :count] = torch.tensor(TOKENS[:count], dtype=torch.int32, device="npu")
        member[:, 0, CONTROL - TOPK : CONTROL - TOPK + count] = (
            -torch.arange(1, count + 1, dtype=torch.int32, device="npu")
        ).to(torch.int16)


def _snapshots(primitive, calls):
    return [
        {
            **{name: torch.empty_like(value) for name, value in vars(primitive.workspace).items()},
            "ready": torch.empty_like(args[8]),
        }
        for args, _ in calls
    ]


def _run(primitive, calls, snapshots, *, plan_only=False):
    for (args, options), snapshot in zip(calls, snapshots):
        if plan_only:
            primitive.plan(*args, **options)
        else:
            primitive.gather(*args, **options)
        for name, value in vars(primitive.workspace).items():
            snapshot[name].copy_(value)
        snapshot["ready"].copy_(args[8])


def _check(primitive, calls, snapshots, count, *, remote=None):
    primitive.check_error()
    for (args, options), snapshot in zip(calls, snapshots):
        data = {name: value.cpu() for name, value in snapshot.items()}
        planes = 1 if not args[5].numel() else 2
        assert data["io_nums"].tolist() == [ROWS * count * planes, 0]
        assert data["error_code"].tolist() == [0]
        expected = []
        table = args[3].cpu()
        for row in range(ROWS):
            for rank, token in enumerate(TOKENS[:count]):
                source = int(table[row, token // PAGE_SIZE]) * PAGE_SIZE + token % PAGE_SIZE
                for plane, mr in ((0, options["key_mr_id"]), (1, options["value_mr_id"])):
                    target = args[4 + plane]
                    if not target.numel():
                        continue
                    width = target.shape[-1] * target.element_size()
                    local_offset = (row * STRIDE + rank) * width
                    remote_offset = int(args[6 + plane][0]) + source * width
                    expected.append((mr, local_offset, remote_offset, width))
                    if remote is not None:
                        actual = target.view(torch.uint8).reshape(-1).cpu()
                        torch.testing.assert_close(
                            actual[local_offset : local_offset + width],
                            remote[remote_offset : remote_offset + width],
                            rtol=0,
                            atol=0,
                        )
        actual = []
        for index in range(ROWS * count * planes):
            block = int(data["block_ids"][index])
            slot = block & (4 * primitive.max_io - 2)
            hashed = data["hash_table"].reshape(-1)[2 * slot : 2 * slot + 2]
            assert int(hashed[0]) == block
            actual.append(
                (
                    int(data["mr_ids"][index]),
                    int(data["mr_offsets"][index]),
                    int(hashed[1]),
                    int(data["block_lengths"][index]),
                )
            )
        assert actual == expected
        ready = args[1].cpu().clone()
        ready[:, 0, CONTROL - TOPK : CONTROL - TOPK + count].neg_()
        ready[:, 0, CONTROL + 7] = 0x5A52
        torch.testing.assert_close(data["ready"], ready, rtol=0, atol=0)


@pytest.mark.parametrize("packed", [True, False], ids=["packed-k", "k-v"])
@pytest.mark.parametrize("graph_mode", [False, True], ids=["eager", "capture-replay"])
def test_distinct_layer_offsets_and_mrs_reuse_one_binary(packed, graph_mode):
    primitive, calls = _case(packed)
    snapshots = _snapshots(primitive, calls)
    _set_inputs(calls, 1)
    _run(primitive, calls[:1], snapshots[:1])
    torch.npu.synchronize()
    warmed = _cache_keys()
    graph = None
    try:
        if graph_mode:
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                _run(primitive, calls, snapshots)
        for seed, count in enumerate((1, 3, 0, 1)):
            _set_inputs(calls, count)
            remote = (
                (torch.arange(primitive.remote_pool.numel(), dtype=torch.int32) + seed * 37)
                .remainder(251)
                .to(torch.uint8)
            )
            primitive.remote_pool.copy_(remote)
            for region in primitive.local_regions:
                region.zero_()
            if graph is None:
                _run(primitive, calls, snapshots)
            else:
                graph.replay()
            torch.npu.synchronize()
            _check(primitive, calls, snapshots, count, remote=remote)
            assert _cache_keys() == warmed, "Layer offset/MR values must not create new planner binaries"
    finally:
        if graph is not None:
            graph.reset()
        primitive.close()


@pytest.mark.parametrize("graph_mode", [False, True], ids=["eager", "capture-replay"])
def test_plan_preserves_large_signed_64bit_offsets_without_large_allocation(graph_mode):
    primitive, layers = _case(False)
    calls = []
    for index, offset in enumerate((0, 1, 16, 2**31 + 7, 2**40 + 17, 2**62)):
        args, options = layers[index % LAYERS]
        args = list(args)
        args[6] = torch.tensor([offset, HOST_PAGES], dtype=torch.int64)
        args[7] = torch.tensor([offset + 1024, HOST_PAGES], dtype=torch.int64)
        args[8] = torch.empty_like(args[1])
        calls.append((tuple(args), options))
    _set_inputs(calls, 1)
    snapshots = _snapshots(primitive, calls)
    # These remote offsets deliberately exceed the small allocated pool. Only
    # plan is launched: inspect descriptors without submitting an invalid GET.
    _run(primitive, calls[:1], snapshots[:1], plan_only=True)
    torch.npu.synchronize()
    warmed = _cache_keys()
    graph = None
    try:
        if graph_mode:
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                _run(primitive, calls, snapshots, plan_only=True)
        if graph is None:
            _run(primitive, calls, snapshots, plan_only=True)
        else:
            graph.replay()
        torch.npu.synchronize()
        _check(primitive, calls, snapshots, 1)
        assert _cache_keys() == warmed, "Crossing int32 range must retain the same i64 planner signature"
    finally:
        if graph is not None:
            graph.reset()
        primitive.close()
