# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Single-NPU KVIO descriptor mocks: real byte copies, no network transport."""

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.kvio_mock_ops import KVIOPrimitiveMock

TOPK = 2048
PAGE_SIZE = 4
HOST_PAGES = 4
STRIDE = 16


def make_case(control, packed):
    dtype, width, value_width = (torch.int8, 656, 0) if packed else (torch.bfloat16, 512, 64)
    key = torch.zeros((32, width), dtype=dtype, device="npu")
    value = torch.zeros((32, value_width), dtype=dtype, device="npu")
    k_offset = 32
    v_offset = k_offset + HOST_PAGES * PAGE_SIZE * width * key.element_size()
    remote_size = v_offset + HOST_PAGES * PAGE_SIZE * value_width * value.element_size() + 32
    remote = torch.zeros(remote_size, dtype=torch.uint8, device="npu")
    primitive = KVIOPrimitiveMock((key, value), remote, max_io=32)
    query = torch.full((2, TOPK), -1, dtype=torch.int32, device="npu")
    member = torch.zeros((2, 1, control + 16), dtype=torch.int16, device="npu")
    member[:, 0, control + 4] = torch.tensor([0, 1], dtype=torch.int16, device="npu")
    member[:, 0, control + 6] = STRIDE
    args = (
        query,
        member,
        torch.full((2,), 8, dtype=torch.int32, device="npu"),
        torch.tensor([[2, 0], [3, 1]], dtype=torch.int32, device="npu"),
        key,
        value,
        torch.tensor([k_offset, HOST_PAGES], dtype=torch.int64),
        torch.tensor([v_offset, HOST_PAGES], dtype=torch.int64),
        torch.empty_like(member),
        PAGE_SIZE,
        control,
        8,
    )
    return primitive, args


def update_inputs(args, count):
    query, member = args[:2]
    control = args[10]
    query.fill_(-1)
    member[:, 0, control - TOPK : control].zero_()
    if count:
        query[:, :count] = torch.arange(count, dtype=torch.int32, device="npu")
        member[:, 0, control - TOPK : control - TOPK + count] = (
            -torch.arange(1, count + 1, dtype=torch.int32, device="npu")
        ).to(torch.int16)
    for plane in args[4:6]:
        plane.zero_()


def assert_result(primitive, args, count, remote):
    primitive.check_error()
    planes = 1 if args[5].numel() == 0 else 2
    assert primitive.workspace.io_nums.cpu().tolist() == [2 * count * planes, 0]
    table = args[3].cpu()
    for plane, host in zip(args[4:6], args[6:8]):
        if not plane.numel():
            continue
        actual = plane.view(torch.uint8).reshape(32, -1).cpu()
        expected = torch.zeros_like(actual)
        for row in range(2):
            for rank in range(count):
                source = int(table[row, rank // PAGE_SIZE]) * PAGE_SIZE + rank % PAGE_SIZE
                offset = int(host[0]) + source * actual.shape[-1]
                expected[row * STRIDE + rank].copy_(remote[offset : offset + actual.shape[-1]])
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    expected_plan = args[1].cpu().clone()
    control = args[10]
    expected_plan[:, 0, control - TOPK : control - TOPK + count].neg_()
    expected_plan[:, 0, control + 7] = 0x5A52
    torch.testing.assert_close(args[8].cpu(), expected_plan, rtol=0, atol=0)


@pytest.mark.parametrize("control", [2080, 16384])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("graph_mode", [False, True])
def test_device_io_count_changes_without_recapture(control, packed, graph_mode):
    primitive, args = make_case(control, packed)
    update_inputs(args, 1)
    primitive.gather(*args)
    torch.npu.synchronize()
    graph = None
    if graph_mode:
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            primitive.gather(*args)
    workspace_addresses = tuple(t.data_ptr() for t in vars(primitive.workspace).values())
    try:
        for step, count in enumerate([0, 1, 7, 2, 0] * 2):
            update_inputs(args, count)
            remote = (
                (torch.arange(primitive.remote_pool.numel(), dtype=torch.int32) + 13 * step)
                .remainder(251)
                .to(torch.uint8)
            )
            primitive.remote_pool.copy_(remote)
            primitive.gather(*args) if graph is None else graph.replay()
            torch.npu.synchronize()
            assert_result(primitive, args, count, remote)
            assert tuple(t.data_ptr() for t in vars(primitive.workspace).values()) == workspace_addresses
    finally:
        if graph is not None:
            graph.reset()
        torch.npu.synchronize()


def test_overflow_prevents_get_from_consuming_incomplete_ready():
    primitive, args = make_case(2080, False)
    update_inputs(args, 7)
    # Seven misses per row, two planes: 28 descriptors exceed capacity eight.
    primitive = KVIOPrimitiveMock((args[4], args[5]), primitive.remote_pool, max_io=8)
    primitive.remote_pool.fill_(21)
    primitive.gather(*args)
    torch.npu.synchronize()
    assert primitive.workspace.io_nums[0].cpu().item() <= 8
    assert primitive.workspace.io_nums[1].cpu().item() > 0
    with pytest.raises(RuntimeError):
        primitive.check_error()
    assert not args[4].view(torch.uint8).cpu().any()
    assert not args[5].view(torch.uint8).cpu().any()


@pytest.mark.parametrize("packed", [False, True])
def test_device_put_get_roundtrip_preserves_each_token_and_scale_byte(packed):
    primitive, args = make_case(2080, packed)
    update_inputs(args, 7)
    primitive.plan(*args)
    work = primitive.workspace
    primitive.check_error()
    remote_expected = torch.full((primitive.remote_pool.numel(),), 231, dtype=torch.uint8)
    primitive.remote_pool.copy_(remote_expected)
    original = []
    for ordinal, plane in enumerate(args[4:6]):
        payload = (
            (torch.arange(plane.numel() * plane.element_size(), dtype=torch.int32) + 37 * ordinal)
            .remainder(251)
            .to(torch.uint8)
        )
        plane.view(torch.uint8).reshape(-1).copy_(payload)
        original.append(payload.reshape(32, -1) if plane.numel() else payload)
    scalar = lambda value: torch.tensor([value], dtype=torch.int64, device="npu")
    task, model, pd = scalar(1), scalar(0), scalar(0)

    def transfer(opcode):
        primitive.get_put_batch(
            task,
            model,
            pd,
            work.io_nums[:1],
            scalar(opcode),
            work.mr_ids,
            work.block_ids,
            work.mr_offsets,
            work.storage_offsets,
            work.block_lengths,
            work.hash_table,
            work.error_code,
        )
        primitive.send_wait(task, work.io_nums[:1], work.wait_out)
        torch.npu.synchronize()
        primitive.check_error()

    transfer(0x45)  # Mock-only PUT convention; not a verified URMA opcode.
    table = args[3].cpu()
    for payload, host in zip(original, args[6:8]):
        if not payload.numel():
            continue
        width = payload.shape[-1]
        for row in range(2):
            for rank in range(7):
                source = int(table[row, rank // PAGE_SIZE]) * PAGE_SIZE + rank % PAGE_SIZE
                offset = int(host[0]) + source * width
                remote_expected[offset : offset + width] = payload[row * STRIDE + rank]
    torch.testing.assert_close(primitive.remote_pool.cpu(), remote_expected, rtol=0, atol=0)
    for plane in args[4:6]:
        plane.zero_()
    transfer(0x46)
    for plane, saved in zip(args[4:6], original):
        if not plane.numel():
            continue
        expected = torch.zeros_like(saved)
        expected[:7] = saved[:7]
        expected[STRIDE : STRIDE + 7] = saved[STRIDE : STRIDE + 7]
        torch.testing.assert_close(plane.view(torch.uint8).reshape(32, -1).cpu(), expected, rtol=0, atol=0)
