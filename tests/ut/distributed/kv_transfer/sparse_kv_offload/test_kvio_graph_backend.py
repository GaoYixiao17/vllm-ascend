# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU error-lifetime checks for the Graph-capable mock, not network tests."""

from types import SimpleNamespace

import pytest
import torch

from tests.ut.distributed.kv_transfer.sparse_kv_offload.test_kvio_mock_backend import make_case, make_layer_backend
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.kvio_mock_ops import KVIOPrimitiveMock


def make_plan(count=1):
    control = 2080
    topk = torch.full((1, 2048), -1, dtype=torch.int32)
    topk[:, :count] = torch.arange(count, dtype=torch.int32)
    member = torch.zeros((1, 1, control + 16), dtype=torch.int16)
    member[:, 0, control - 2048 : control - 2048 + count] = -torch.arange(1, count + 1, dtype=torch.int16)
    member[:, 0, control + 6] = 16
    plan = SimpleNamespace(
        topk=topk,
        control_offset=control,
        block_table=torch.arange(8, dtype=torch.int32).reshape(2, 4),
        common_inputs=SimpleNamespace(
            stable_prefix_lens=torch.tensor([8], dtype=torch.int32),
            full_kv_block_table=torch.tensor([[2, 0]], dtype=torch.int32),
        ),
    )
    return plan, member


@pytest.mark.parametrize("packed", [False, True])
def test_transfer_consumes_the_existing_plan_without_resetting_descriptors(packed):
    primitive, args = make_case(packed=packed)
    primitive.plan(*args)
    workspace = primitive.workspace
    before = tuple(
        tensor.clone()
        for tensor in (
            workspace.io_nums,
            workspace.mr_ids,
            workspace.block_ids,
            workspace.mr_offsets,
            workspace.block_lengths,
            workspace.hash_table,
        )
    )
    primitive.remote_pool.fill_(17)
    primitive.transfer()
    primitive.check_error()
    for actual, expected in zip(
        (
            workspace.io_nums,
            workspace.mr_ids,
            workspace.block_ids,
            workspace.mr_offsets,
            workspace.block_lengths,
            workspace.hash_table,
        ),
        before,
    ):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for plane in args[4:6]:
        if plane.numel():
            payload = plane.view(torch.uint8).reshape(32, -1)
            assert (payload[:3] == 17).all()
            assert (payload[16:19] == 17).all()


def test_transfer_keeps_plan_overflow_and_never_copies_a_partial_batch():
    primitive, args = make_case(packed=False, max_io=8)
    primitive.remote_pool.fill_(17)
    primitive.plan(*args)
    code = primitive.workspace.error_code.clone()
    counts = primitive.workspace.io_nums.clone()
    assert counts[1] > 0
    primitive.transfer()
    torch.testing.assert_close(primitive.workspace.error_code, code, rtol=0, atol=0)
    torch.testing.assert_close(primitive.workspace.io_nums, counts, rtol=0, atol=0)
    with pytest.raises(RuntimeError):
        primitive.check_error()
    assert not args[4].view(torch.uint8).any()
    assert not args[5].view(torch.uint8).any()


@pytest.mark.parametrize("packed", [False, True])
def test_successful_layers_preserve_the_table_and_accumulate_device_counters(packed):
    backend, names, keys, values = make_layer_backend(packed)
    plan, member = make_plan(3)
    table_before = plan.block_table.clone()
    backend.remote_pool.fill_(17)
    for name, key, value in zip(names, keys, values):
        ready = backend.gather(name, plan, member, key, value, 4)
        backend.check_step()
        assert ready[0, 0, 32:35].tolist() == [1, 2, 3]
        torch.testing.assert_close(plan.block_table, table_before, rtol=0, atol=0)
        assert (key.view(torch.uint8).reshape(32, -1)[:3] == 17).all()
    assert backend.device_counters.tolist() == [2, 6 * (1 if packed else 2)]
    assert backend.stats["gather_calls"] == 2
    assert backend.stats["get_descriptors"] == 6 * (1 if packed else 2)


@pytest.mark.parametrize("failure_stage", ["plan", "get"])
@pytest.mark.parametrize("packed", [False, True])
def test_first_layer_error_survives_later_plans_and_blocks_their_get(failure_stage, packed):
    backend, names, keys, values = make_layer_backend(packed)
    plan, member = make_plan()
    backend.remote_pool.fill_(17)
    if failure_stage == "plan":
        member[0, 0, 32] = -32768
    else:
        backend.host_metadata(names[0])[0][0] = backend.remote_pool.numel()
    latch_address = backend.error_latch.data_ptr()
    first_ready = backend.gather(names[0], plan, member, keys[0], values[0], 4)
    error = backend.error_latch.clone()
    assert error[0] != 0
    assert not first_ready[0, 0, 32:2080].any()
    assert int(first_ready[0, 0, 2084]) == -1
    assert not plan.block_table.any()
    assert not keys[0].any()

    member[0, 0, 32] = -1
    for _ in range(3):
        # Models repeated layers and later replay submissions sharing scratch.
        ready = backend.gather(names[1], plan, member, keys[1], values[1], 4)
        assert backend.error_latch.data_ptr() == latch_address
        torch.testing.assert_close(backend.error_latch, error, rtol=0, atol=0)
        assert not ready[0, 0, 32:2080].any()
        assert int(ready[0, 0, 2084]) == -1
        assert not keys[1].any()
        with pytest.raises(RuntimeError):
            backend.check_step()
    assert backend.device_counters.tolist() == [4, 0]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_poisoned_attention_guard_produces_finite_zero_even_from_nan(dtype):
    backend, _, _, _ = make_layer_backend()
    valid = torch.tensor([1.0, 2.0], dtype=dtype)
    torch.testing.assert_close(backend.guard_attention_output(valid), valid, rtol=0, atol=0)
    backend.error_latch.fill_(-53)
    unsafe = torch.tensor([float("nan"), float("inf"), -3.0], dtype=dtype)
    result = backend.guard_attention_output(unsafe)
    assert torch.isfinite(result).all()
    assert not result.any()


def test_first_error_is_retained_when_a_later_layer_has_a_different_error():
    backend, names, keys, values = make_layer_backend(packed=True)
    backend.primitive = KVIOPrimitiveMock(backend.primitive.local_regions, backend.remote_pool, max_io=2)
    plan, member = make_plan()
    member[0, 0, 32] = -32768
    backend.gather(names[0], plan, member, keys[0], values[0], 4)
    first_error = backend.error_latch.clone()
    assert int(first_error[0]) == -53

    plan, member = make_plan(3)  # Three descriptors exceed the test's capacity.
    backend.gather(names[1], plan, member, keys[1], values[1], 4)
    assert int(backend.primitive.workspace.io_nums[1]) > 0
    torch.testing.assert_close(backend.error_latch, first_error, rtol=0, atol=0)
    assert backend.device_counters.tolist() == [2, 0]
    assert not keys[1].any()
