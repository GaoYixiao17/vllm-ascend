# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Independent KVIO consumer outputs sharing one serial descriptor workspace."""

import pytest
import torch

from tests.ut.distributed.kv_transfer.sparse_kv_offload.test_kvio_graph_backend import make_plan
from tests.ut.distributed.kv_transfer.sparse_kv_offload.test_kvio_mock_backend import make_layer_backend


def consumer_inputs(count, rows):
    plan, member = make_plan(count)
    plan.topk = plan.topk.repeat(rows, 1)
    plan.common_inputs.stable_prefix_lens = plan.common_inputs.stable_prefix_lens.repeat(rows)
    plan.common_inputs.full_kv_block_table = plan.common_inputs.full_kv_block_table.repeat(rows, 1)
    member = member.repeat(rows, 1, 1)
    member[:, 0, 2084] = torch.arange(rows, dtype=torch.int16)
    return plan, member


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("rows", [1, 2], ids=["single-row", "multiple-rows"])
def test_private_consumer_plans_survive_other_purposes_and_reuse_one_workspace(packed, rows):
    backend, names, keys, values = make_layer_backend(packed)
    backend.remote_pool.fill_(17)
    backend.consumer_plan.fill_(-99)
    default_before = backend.consumer_plan.clone()
    workspace = backend.primitive.workspace
    descriptors_address = workspace.mr_offsets.data_ptr()
    plans = [consumer_inputs(count, rows) for count in (1, 3)]
    outputs = [torch.empty_like(member) for _, member in plans]
    purposes = ("hidden_state", "indexshare")
    for index, ((plan, member), output, purpose) in enumerate(zip(plans, outputs, purposes)):
        member_before = member.clone()
        result = backend.gather(
            names[index], plan, member, keys[index], values[index], 4, consumer_plan=output, purpose=purpose
        )
        assert result is output
        assert result.data_ptr() != member.data_ptr()
        torch.testing.assert_close(member, member_before, rtol=0, atol=0)
        torch.testing.assert_close(backend.consumer_plan, default_before, rtol=0, atol=0)
        assert backend.primitive.workspace is workspace
        assert workspace.mr_offsets.data_ptr() == descriptors_address
        payload = keys[index].view(torch.uint8).reshape(32, -1)
        for row in range(rows):
            assert (payload[row * 16 : row * 16 + (1 if index == 0 else 3)] == 17).all()
    assert outputs[0][0, 0, 32:35].tolist() == [1, 0, 0]
    assert outputs[1][0, 0, 32:35].tolist() == [1, 2, 3]
    saved = [output.clone() for output in outputs]
    plan, member = consumer_inputs(2, rows)
    default = backend.gather(names[0], plan, member, keys[0], values[0], 4)
    assert default.data_ptr() == backend.consumer_plan.data_ptr()
    for output, expected in zip(outputs, saved):
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
    planes = 1 if packed else 2
    assert backend.device_counters.tolist() == [1, 2 * planes * rows]
    assert backend.prefetch_counters.tolist() == [[1, planes * rows], [1, 3 * planes * rows]]
    assert backend.stats == {
        "gather_calls": 3,
        "get_descriptors": 6 * planes * rows,
        "demand_gather_calls": 1,
        "demand_get_descriptors": 2 * planes * rows,
        "hidden_state_gather_calls": 1,
        "hidden_state_get_descriptors": planes * rows,
        "indexshare_gather_calls": 1,
        "indexshare_get_descriptors": 3 * planes * rows,
        "put_calls": 0,
        "put_descriptors": 0,
        "put_bytes": 0,
        "mock_writeback_planes": 0,
        "mock_writeback_bytes": 0,
    }


@pytest.mark.parametrize("bad", ["shape", "rows", "dtype", "device", "strides", "not-tensor"])
def test_invalid_private_output_fails_before_changing_workspace_or_cache(bad):
    backend, names, keys, values = make_layer_backend(packed=True)
    plan, member = make_plan()
    output = torch.empty_like(member)
    if bad == "shape":
        output = output.squeeze(1)
    elif bad == "rows":
        output = output.repeat(2, 1, 1)
    elif bad == "dtype":
        output = output.to(torch.int32)
    elif bad == "device":
        output = torch.empty_like(output, device="meta")
    elif bad == "strides":
        output = torch.empty((1, 1, member.shape[-1] * 2), dtype=torch.int16)[..., ::2]
    else:
        output = object()
    backend.primitive.workspace.io_nums.fill_(17)
    with pytest.raises(ValueError, match="consumer plan"):
        backend.gather(names[0], plan, member, keys[0], values[0], 4, consumer_plan=output)
    assert backend.primitive.workspace.io_nums.tolist() == [17, 17]
    assert not keys[0].any()
    assert backend.stats["gather_calls"] == 0


@pytest.mark.parametrize("disjoint_view", [False, True])
def test_output_cannot_share_membership_storage_even_with_different_offsets(disjoint_view):
    backend, names, keys, values = make_layer_backend(packed=True)
    plan, member = make_plan()
    storage = member.repeat(2, 1, 1)
    member = storage[:1]
    output = storage[1:] if disjoint_view else member.view_as(member)
    with pytest.raises(ValueError, match="alias membership"):
        backend.gather(names[0], plan, member, keys[0], values[0], 4, consumer_plan=output)
    assert backend.stats["gather_calls"] == 0


@pytest.mark.parametrize("rows", [0, 3])
def test_private_output_cannot_bypass_backend_row_capacity(rows):
    backend, names, keys, values = make_layer_backend(packed=True)
    plan, member = make_plan()
    plan.topk = plan.topk.repeat(rows, 1)
    member = member.repeat(rows, 1, 1)
    with pytest.raises(ValueError, match="bounded compact"):
        backend.gather(names[0], plan, member, keys[0], values[0], 4, consumer_plan=torch.empty_like(member))
    assert backend.stats["gather_calls"] == 0


@pytest.mark.parametrize("purpose", ["unknown", "", None])
def test_invalid_purpose_is_rejected_before_submission(purpose):
    backend, names, keys, values = make_layer_backend(packed=True)
    plan, member = make_plan()
    with pytest.raises(ValueError, match="purpose"):
        backend.gather(names[0], plan, member, keys[0], values[0], 4, purpose=purpose)
    assert backend.stats["gather_calls"] == 0


@pytest.mark.parametrize("packed", [False, True])
def test_all_hit_prefetch_counts_calls_without_get_descriptors(packed):
    backend, names, keys, values = make_layer_backend(packed)
    plan, member = make_plan()
    member[0, 0, 32] = 1
    for purpose in ("hidden_state", "indexshare"):
        output = torch.empty_like(member)
        backend.gather(names[0], plan, member, keys[0], values[0], 4, consumer_plan=output, purpose=purpose)
        assert output[0, 0, 32] == 1
    assert backend.stats["gather_calls"] == 2
    assert backend.stats["get_descriptors"] == 0
    assert backend.prefetch_counters.tolist() == [[1, 0], [1, 0]]
    assert backend.device_counters.tolist() == [0, 0]


@pytest.mark.parametrize("first_purpose", ["demand", "hidden_state", "indexshare"])
def test_prefetch_and_demand_share_sticky_failure_but_keep_private_outputs(first_purpose):
    backend, names, keys, values = make_layer_backend(packed=True)
    backend.remote_pool.fill_(17)
    plan, member = make_plan()
    member[0, 0, 32] = -32768
    output = torch.empty_like(member)
    backend.gather(names[0], plan, member, keys[0], values[0], 4, consumer_plan=output, purpose=first_purpose)
    first_error = backend.error_latch.clone()
    assert int(first_error[0]) != 0
    assert not output[0, 0, 32:2080].any()
    assert int(output[0, 0, 2084]) == -1
    frozen = output.clone()
    for purpose in ("demand", "hidden_state", "indexshare"):
        next_plan, next_member = make_plan()
        next_output = torch.empty_like(next_member)
        backend.gather(
            names[1], next_plan, next_member, keys[1], values[1], 4, consumer_plan=next_output, purpose=purpose
        )
        assert not next_output[0, 0, 32:2080].any()
        assert not next_plan.block_table.any()
        assert not keys[1].any()
        torch.testing.assert_close(backend.error_latch, first_error, rtol=0, atol=0)
        torch.testing.assert_close(output, frozen, rtol=0, atol=0)
        with pytest.raises(RuntimeError, match="poisoned"):
            backend.check_step()
    assert backend.stats["gather_calls"] == 4
    assert backend.stats["get_descriptors"] == 0
