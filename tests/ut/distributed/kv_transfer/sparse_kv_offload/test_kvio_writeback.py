# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Descriptor PUT, accepted-page selection and fail-closed publication."""

from unittest.mock import patch

import pytest
import torch

from tests.ut.distributed.kv_transfer.sparse_kv_offload.test_kvio_graph_backend import make_plan
from tests.ut.distributed.kv_transfer.sparse_kv_offload.test_kvio_mock_backend import make_layer_backend
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.kvio_mock_ops import create_workspace

PAGE = 4
POOLS = 2
STRIDE = 16


def writeback_case(packed=False, accepted=2):
    backend, names, keys, values = make_layer_backend(packed)
    backend.configure_writeback(POOLS, PAGE)
    tags = torch.zeros((2, len(names), POOLS, 2), dtype=torch.int32)
    tags[..., 1] = 1
    dirty = torch.ones_like(tags)
    valid = torch.ones((*tags.shape, PAGE), dtype=torch.uint8)
    # Request order intentionally differs from pool order, with unequal lengths.
    request_pools = torch.tensor([1, 0], dtype=torch.int32)
    host = torch.tensor([[2, 0], [1, 3]], dtype=torch.int32)
    confirmed = torch.tensor([6, 4], dtype=torch.int32)
    sampled = torch.full((2, 4), -1, dtype=torch.int64)
    sampled[0, 0] = 42
    sampled[1, :accepted] = 43
    for layer, planes in enumerate(zip(keys, values)):
        for plane, local in enumerate(planes):
            for pool in range(POOLS):
                for parity in range(2):
                    start = pool * STRIDE + STRIDE - 3 * PAGE + parity * 2 * PAGE
                    local[start : start + PAGE].fill_(layer * 32 + plane * 8 + pool * 2 + parity + 1)
    args = (tags, valid, dirty, request_pools, host, confirmed, sampled, 2, PAGE)
    return backend, names, keys, values, args


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("accepted", [1, 2, 3, 4])
def test_put_preserves_mtp_boundary_and_roundtrips_actual_descriptors(packed, accepted):
    backend, names, keys, values, args = writeback_case(packed, accepted)
    tags, valid, dirty, _, host, *_ = args
    expected_dirty = dirty.clone()
    saved = [local.clone() for pair in zip(keys, values) for local in pair]
    planes = 1 if packed else 2
    selected = [(0, 0), (1, 0)] + ([(0, 1)] if accepted >= 2 else [])
    for plane in range(planes):
        for pool, parity in selected:
            expected_dirty[plane, :, pool, parity] = 0
    original_wait = backend.primitive.send_wait

    def wait(*wait_args):
        assert torch.equal(dirty, torch.ones_like(dirty)), "dirty cleared before SendWait"
        return original_wait(*wait_args)

    with patch.object(backend.primitive, "send_wait", side_effect=wait) as waited:
        backend.writeback_completed_blocks(*args)
    waited.assert_called_once()
    backend.check_step()
    torch.testing.assert_close(dirty, expected_dirty)
    for layer, name in enumerate(names):
        for plane, remote in enumerate(backend.remote_caches(name)):
            expected = torch.zeros_like(remote)
            if remote.numel():
                source = saved[2 * layer + plane]
                for pool, parity in selected:
                    start = pool * STRIDE + STRIDE - 3 * PAGE + parity * 2 * PAGE
                    expected[host[pool, parity]] = source[start : start + PAGE]
            torch.testing.assert_close(remote, expected, rtol=0, atol=0)
    count = len(selected) * len(names) * planes
    stats = backend.stats
    assert stats["put_calls"] == 1
    assert stats["put_descriptors"] == stats["mock_writeback_planes"] == count
    expected_bytes = len(selected) * len(names) * PAGE * (656 if packed else (512 + 64) * 2)
    assert stats["put_bytes"] == stats["mock_writeback_bytes"] == expected_bytes
    # Destroy resident data, then GET precisely the PUT descriptor batch.
    for local in (*keys, *values):
        local.zero_()
    backend.primitive.transfer()
    backend.primitive.check_error()
    for layer, pair in enumerate(zip(keys, values)):
        for plane, local in enumerate(pair):
            for pool, parity in selected:
                start = pool * STRIDE + STRIDE - 3 * PAGE + parity * 2 * PAGE
                torch.testing.assert_close(local[start : start + PAGE], saved[2 * layer + plane][start : start + PAGE])


@pytest.mark.parametrize("failure", ["host-page", "duplicate-pool", "pool-range", "overflow", "sticky"])
def test_invalid_put_batch_copies_nothing_and_keeps_all_dirty(failure):
    backend, _, _, _, args = writeback_case()
    before = args[2].clone()
    if failure == "host-page":
        args[4][0, 0] = 99
    elif failure == "duplicate-pool":
        args[3][1] = args[3][0]
    elif failure == "pool-range":
        args[3][0] = POOLS
    elif failure == "overflow":
        backend.primitive.workspace = create_workspace("cpu", max_io=2)
        backend.primitive.max_io = 2
    else:
        backend.error_latch.fill_(-52)
    backend.writeback_completed_blocks(*args)
    assert not backend.remote_pool.any()
    torch.testing.assert_close(args[2], before)
    with pytest.raises(RuntimeError, match="poisoned"):
        backend.check_step()
    original_error = int(backend.error_latch[0])
    args[3][:] = torch.tensor([1, 0])
    args[4][0, 0] = 2
    backend.writeback_completed_blocks(*args)
    assert int(backend.error_latch[0]) == original_error
    assert not backend.remote_pool.any()
    assert backend.stats["put_descriptors"] == 0
    assert backend.stats["put_calls"] == 2


def test_generation_change_after_wait_prevents_every_dirty_commit():
    backend, _, _, _, args = writeback_case()
    before = args[2].clone()
    original_transfer = backend.primitive.transfer

    def transfer(opcode):
        result = original_transfer(opcode)
        args[0][0, 0, 0, 0] += 2
        return result

    with patch.object(backend.primitive, "transfer", side_effect=transfer):
        backend.writeback_completed_blocks(*args)
    assert backend.remote_pool.any(), "test must reach the real mock PUT"
    torch.testing.assert_close(args[2], before)
    with pytest.raises(RuntimeError, match="poisoned"):
        backend.check_step()
    assert backend.stats["put_descriptors"] == 0


def test_incomplete_tail_is_retained_and_empty_replay_does_not_reuse_batch():
    backend, _, _, _, args = writeback_case()
    args[1][0, 0, 0, 0, 1] = 0
    backend.writeback_completed_blocks(*args)
    assert int(args[2][0, 0, 0, 0]) == 1
    count = int(backend.primitive.workspace.io_nums[0])
    assert count > 0
    args[1].zero_()
    backend.writeback_completed_blocks(*args)
    backend.check_step()
    assert backend.primitive.workspace.io_nums.tolist() == [0, 0]
    assert backend.primitive.workspace.wait_out.tolist() == [0]
    assert backend.stats["put_descriptors"] == count
    assert backend.stats["put_calls"] == 2


def test_writeback_configuration_is_required_and_immutable():
    backend, _, _, _, args = writeback_case()
    with pytest.raises(ValueError, match="cannot change"):
        backend.configure_writeback(1, PAGE)
    backend._writeback_geometry = None
    with pytest.raises(RuntimeError, match="configure_writeback"):
        backend.writeback_completed_blocks(*args)


@pytest.mark.parametrize("first_failure", ["get", "put"])
def test_get_and_put_share_the_same_permanent_error_latch(first_failure):
    backend, names, keys, values, args = writeback_case()
    plan, member = make_plan()
    if first_failure == "get":
        plan.common_inputs.full_kv_block_table.fill_(99)
        backend.gather(names[0], plan, member, keys[0], values[0], PAGE)
        before = args[2].clone()
        backend.writeback_completed_blocks(*args)
        torch.testing.assert_close(args[2], before)
        assert not backend.remote_pool.any()
    else:
        args[4][0, 0] = 99
        backend.writeback_completed_blocks(*args)
        backend.remote_pool.fill_(17)
        before = keys[0].clone()
        ready = backend.gather(names[0], plan, member, keys[0], values[0], PAGE)
        torch.testing.assert_close(keys[0], before)
        assert not ready[..., 32:2080].any()
        assert int(ready[..., 2084]) == -1
    with pytest.raises(RuntimeError, match="poisoned"):
        backend.check_step()
    assert backend.stats["put_descriptors"] == 0


def test_sampled_token_views_use_actual_row_and_column_strides():
    backend, _, _, _, args = writeback_case(accepted=3)
    backing = torch.full((2, 12), -1, dtype=torch.int64)
    sampled = backing[:, 1:9:2]
    sampled.copy_(args[6])
    assert not sampled.is_contiguous()
    view_args = (*args[:6], sampled, *args[7:])
    backend.writeback_completed_blocks(*view_args)
    backend.check_step()
    assert backend.stats["put_descriptors"] == 12
    assert not args[2][:, :, 0, 1].any()


@pytest.mark.parametrize("packed", [False, True])
def test_registered_four_dimensional_mla_layout_put_get_roundtrip(packed):
    # register_kv_caches receives [pages, page, kv_heads=1, dim] remote
    # views and [pools, stride, kv_heads=1, dim] resident views.
    original, names, keys, values, args = writeback_case(packed)
    local_keys = [key.view(POOLS, STRIDE, 1, key.shape[-1]) for key in keys]
    local_values = [value.view(POOLS, STRIDE, 1, value.shape[-1]) for value in values]
    host_keys, host_values = [], []
    for name in names:
        host_key, host_value = original.remote_caches(name)
        host_keys.append(torch.zeros_like(host_key.unsqueeze(2)))
        host_values.append(torch.zeros_like(host_value.unsqueeze(2)))
    backend = type(original)(names, local_keys, local_values, host_keys, host_values, max_rows=2)
    backend.configure_writeback(POOLS, PAGE)
    saved = [plane.clone() for pair in zip(keys, values) for plane in pair]
    backend.writeback_completed_blocks(*args)
    backend.check_step()
    selected = [(0, 0), (0, 1), (1, 0)]
    for layer, name in enumerate(names):
        for plane, remote in enumerate(backend.remote_caches(name)):
            assert remote.ndim == 4 and remote.shape[2] == 1
            expected = torch.zeros_like(remote)
            for pool, parity in selected:
                start = pool * STRIDE + STRIDE - 3 * PAGE + parity * 2 * PAGE
                expected[args[4][pool, parity], :, 0] = saved[2 * layer + plane][start : start + PAGE]
            torch.testing.assert_close(remote, expected, rtol=0, atol=0)
    expected_count = len(selected) * len(names) * (1 if packed else 2)
    assert backend.stats["put_descriptors"] == expected_count
    for local in (*keys, *values):
        local.zero_()
    backend.primitive.transfer()
    backend.primitive.check_error()
    for layer, pair in enumerate(zip(keys, values)):
        for plane, local in enumerate(pair):
            for pool, parity in selected:
                start = pool * STRIDE + STRIDE - 3 * PAGE + parity * 2 * PAGE
                torch.testing.assert_close(local[start : start + PAGE], saved[2 * layer + plane][start : start + PAGE])


@pytest.mark.parametrize("layout", ["multiple-heads", "wrong-page-size", "extra-axis"])
def test_writeback_still_rejects_unsupported_registered_page_layouts(layout):
    original, names, keys, values, _ = writeback_case()
    shape = {"multiple-heads": (4, PAGE, 2), "wrong-page-size": (4, PAGE + 1, 1), "extra-axis": (4, PAGE, 1, 1)}[layout]
    host_keys = [torch.zeros((*shape, key.shape[-1]), dtype=key.dtype) for key in keys]
    host_values = [torch.zeros((*shape, value.shape[-1]), dtype=value.dtype) for value in values]
    backend = type(original)(names, keys, values, host_keys, host_values, max_rows=2)
    with pytest.raises(ValueError, match="page_size"):
        backend.configure_writeback(POOLS, PAGE)
