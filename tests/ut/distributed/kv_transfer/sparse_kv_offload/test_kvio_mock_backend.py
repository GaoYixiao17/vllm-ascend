# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""CPU reference tests for the descriptor-driven KVIO mock, not RDMA tests."""

from collections import Counter
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.kvio_backend import KVIOBackend
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.kvio_mock_ops import KVIOPrimitiveMock

TOPK = 2048
PAGE_SIZE = 4
HOST_PAGES = 4
HOT_STRIDE = 16


def make_case(control=2080, packed=True, max_io=32, rank_count=3):
    rows = 2
    dtype, k_width, v_width = (torch.int8, 656, 0) if packed else (torch.bfloat16, 512, 64)
    key = torch.zeros((rows * HOT_STRIDE, k_width), dtype=dtype)
    value = torch.zeros((rows * HOT_STRIDE, v_width), dtype=dtype)
    k_bytes = k_width * key.element_size()
    v_bytes = v_width * value.element_size()
    host_k_offset = 32
    host_v_offset = host_k_offset + HOST_PAGES * PAGE_SIZE * k_bytes
    remote = torch.arange(host_v_offset + HOST_PAGES * PAGE_SIZE * v_bytes + 32).remainder(251).to(torch.uint8)
    mock = KVIOPrimitiveMock((key, value), remote, max_io=max_io)
    query = torch.full((rows, TOPK), -1, dtype=torch.int32)
    membership = torch.zeros((rows, 1, control + 16), dtype=torch.int16)
    membership[:, 0, control + 4] = torch.arange(rows)
    membership[:, 0, control + 6] = HOT_STRIDE
    tokens = torch.tensor([0, 5, 7, 1, 2, 3, 4][:rank_count], dtype=torch.int32)
    query[:, :rank_count] = tokens
    membership[:, 0, control - TOPK : control - TOPK + rank_count] = -torch.arange(1, rank_count + 1, dtype=torch.int16)
    prefix = torch.full((rows,), 8, dtype=torch.int32)
    table = torch.tensor([[2, 0], [3, 1]], dtype=torch.int32)
    ready = torch.full_like(membership, -99)
    host_key = torch.tensor([host_k_offset, HOST_PAGES], dtype=torch.int64)
    host_value = torch.tensor([host_v_offset, HOST_PAGES], dtype=torch.int64)
    args = (query, membership, prefix, table, key, value, host_key, host_value, ready, PAGE_SIZE, control, 8)
    return mock, args


def descriptor_golden(args):
    query, member, prefix, table, key, value, host_k, host_v, _, page, control, _ = args
    plans = member.reshape(query.shape[0], -1)
    expected = []
    for row in range(query.shape[0]):
        pool, stride = (int(plans[row, control + offset]) for offset in (4, 6))
        for rank, token in enumerate(query[row].tolist()):
            code = int(plans[row, control - TOPK + rank])
            if code >= 0 or token < 0 or token >= int(prefix[row]):
                continue
            source = int(table[row, token // page]) * page + token % page
            slot = pool * stride - code - 1
            for mr, plane, host in ((0, key, host_k), (1, value, host_v)):
                if plane.numel():
                    width = plane.shape[-1] * plane.element_size()
                    expected.append((mr, slot * width, int(host[0]) + source * width, width))
    return expected


def submitted_descriptors(mock):
    work = mock.workspace
    count = int(work.io_nums[0])
    result = []
    flat_hash = work.hash_table.reshape(-1)
    for index in range(count):
        block_id = int(work.block_ids[index])
        slot = block_id & (4 * work.mr_ids.numel() - 2)
        assert int(flat_hash[2 * slot]) == block_id
        result.append(
            (
                int(work.mr_ids[index]),
                int(work.mr_offsets[index]),
                int(flat_hash[2 * slot + 1]),
                int(work.block_lengths[index]),
            )
        )
    return result


@pytest.mark.parametrize("control", [2080, 16384])
@pytest.mark.parametrize("packed", [False, True])
def test_plan_get_wait_preserves_every_payload_byte(control, packed):
    mock, args = make_case(control, packed)
    before = args[1].clone()
    golden = descriptor_golden(args)
    mock.gather(*args)
    mock.check_error()
    assert Counter(submitted_descriptors(mock)) == Counter(golden)
    for mr, local_offset, remote_offset, length in golden:
        target = args[4 + mr].view(torch.uint8).reshape(-1)
        torch.testing.assert_close(
            target[local_offset : local_offset + length],
            mock.remote_pool[remote_offset : remote_offset + length],
            rtol=0,
            atol=0,
        )
    torch.testing.assert_close(args[1], before, rtol=0, atol=0)
    expected = before.clone()
    expected[:, 0, control - TOPK : control - TOPK + 3].neg_()
    expected[:, 0, control + 7] = 0x5A52
    torch.testing.assert_close(args[8], expected, rtol=0, atol=0)


@pytest.mark.parametrize("rank_count", [1, 2, 3, 7])
def test_plan_publishes_dense_descriptors_without_alignment_holes(rank_count):
    mock, args = make_case(packed=False, rank_count=rank_count)
    mock.plan(*args)
    mock.check_error()
    assert int(mock.workspace.io_nums[0]) == 4 * rank_count
    assert Counter(submitted_descriptors(mock)) == Counter(descriptor_golden(args))


def test_empty_batch_does_not_reuse_previous_descriptors():
    mock, args = make_case()
    mock.gather(*args)
    mock.check_error()
    key = args[4]
    key.fill_(42)
    args[1][:, 0, 2080 - TOPK : 2080] = 0
    mock.gather(*args)
    mock.check_error()
    assert mock.workspace.io_nums.tolist() == [0, 0]
    assert torch.equal(key, torch.full_like(key, 42))


def test_overflow_is_an_error_and_never_exceeds_capacity():
    mock, args = make_case(packed=False, max_io=8)
    mock.gather(*args)
    assert 0 <= int(mock.workspace.io_nums[0]) <= 8
    assert int(mock.workspace.io_nums[1]) > 0
    with pytest.raises(RuntimeError):
        mock.check_error()


def test_mock_put_then_get_uses_the_same_registered_remote_bytes():
    mock, args = make_case(packed=False)
    mock.plan(*args)
    mock.check_error()
    work = mock.workspace
    saved = [plane.clone() for plane in args[4:6]]
    for plane in args[4:6]:
        plane.fill_(3)
    call = (
        torch.tensor([1], dtype=torch.int64),
        torch.tensor([0], dtype=torch.int64),
        torch.tensor([0], dtype=torch.int64),
        work.io_nums[:1],
        torch.tensor([0x45], dtype=torch.int64),
        work.mr_ids,
        work.block_ids,
        work.mr_offsets,
        work.storage_offsets,
        work.block_lengths,
        work.hash_table,
        work.error_code,
    )
    mock.get_put_batch(*call)
    mock.send_wait(call[0], call[3], work.wait_out)
    mock.check_error()
    for plane in args[4:6]:
        plane.zero_()
    get_call = list(call)
    get_call[4] = torch.tensor([0x46], dtype=torch.int64)
    mock.get_put_batch(*get_call)
    mock.send_wait(call[0], call[3], work.wait_out)
    mock.check_error()
    for mr, offset, _, size in descriptor_golden(args):
        restored = args[4 + mr].view(torch.uint8).reshape(-1)[offset : offset + size]
        expected = torch.full_like(saved[mr], 3).view(torch.uint8).reshape(-1)[offset : offset + size]
        torch.testing.assert_close(restored, expected, rtol=0, atol=0)


@pytest.mark.parametrize("capacity", [0, 3, -1])
def test_descriptor_capacity_must_be_a_positive_power_of_two(capacity):
    with pytest.raises(ValueError):
        make_case(max_io=capacity)


def submit_get(mock):
    work = mock.workspace
    return mock.get_put_batch(
        torch.ones(1, dtype=torch.int64),
        torch.zeros(1, dtype=torch.int64),
        torch.zeros(1, dtype=torch.int64),
        work.io_nums,
        torch.tensor([0x46], dtype=torch.int64),
        work.mr_ids,
        work.block_ids,
        work.mr_offsets,
        work.storage_offsets,
        work.block_lengths,
        work.hash_table,
        work.error_code,
    )


def test_int16_minimum_code_is_rejected_without_payload_copy():
    mock, args = make_case()
    args[1][0, 0, 2080 - TOPK] = -32768
    mock.gather(*args)
    with pytest.raises(RuntimeError):
        mock.check_error()
    assert not args[4].any()


@pytest.mark.parametrize("shape", [(), (2096,)])
def test_invalid_membership_rank_has_actionable_error(shape):
    mock, args = make_case()
    invalid = list(args)
    invalid[1] = torch.zeros(shape, dtype=torch.int16)
    with pytest.raises(ValueError):
        mock.plan(*invalid)


def test_unregistered_plan_mr_fails_before_submission():
    mock, args = make_case()
    with pytest.raises(ValueError, match="MR"):
        mock.plan(*args, key_mr_id=99)


@pytest.mark.parametrize("corruption", ["mr", "local_offset", "remote_offset", "hash_key", "length"])
def test_bad_descriptor_rejects_entire_batch_without_partial_copy(corruption):
    mock, args = make_case()
    mock.plan(*args)
    work = mock.workspace
    if corruption == "mr":
        work.mr_ids[0] = 99
    elif corruption == "local_offset":
        work.mr_offsets[0] = args[4].numel() * args[4].element_size()
    elif corruption == "length":
        work.block_lengths[0] = -1
    else:
        slot = int(work.block_ids[0]) & (4 * work.mr_ids.numel() - 2)
        work.hash_table.reshape(-1)[2 * slot + (corruption == "remote_offset")] = (
            mock.remote_pool.numel() if corruption == "remote_offset" else 0
        )
    submit_get(mock)
    with pytest.raises(RuntimeError):
        mock.check_error()
    assert not args[4].any()


def test_overflow_error_remains_sticky_on_standalone_get():
    mock, args = make_case(packed=False, max_io=8)
    mock.plan(*args)
    error = int(mock.workspace.error_code[0])
    assert error != 0
    submit_get(mock)
    assert int(mock.workspace.error_code[0]) == error
    with pytest.raises(RuntimeError):
        mock.check_error()
    assert not args[4].any()


def make_layer_backend(packed=False):
    names = ["model.layers.0.self_attn", "model.layers.1.self_attn"]
    dtype, k_width, v_width = (torch.int8, 656, 0) if packed else (torch.bfloat16, 512, 64)
    keys = [torch.zeros((32, k_width), dtype=dtype) for _ in names]
    values = [torch.zeros((32, v_width), dtype=dtype) for _ in names]
    host_keys = [torch.zeros((HOST_PAGES, PAGE_SIZE, k_width), dtype=dtype) for _ in names]
    host_values = [torch.zeros((HOST_PAGES, PAGE_SIZE, v_width), dtype=dtype) for _ in names]
    return KVIOBackend(names, keys, values, host_keys, host_values, max_rows=2), names, keys, values


@pytest.mark.parametrize("packed", [False, True])
def test_layer_snapshot_mapping_and_get_use_distinct_registered_regions(packed):
    backend, names, keys, values = make_layer_backend(packed)
    for ordinal, name in enumerate(names):
        remote_key, remote_value = backend.remote_caches(name)
        source_key = torch.full_like(remote_key[:2], ordinal + 1)
        source_value = torch.full_like(remote_value[:2], ordinal + 3) if remote_value.numel() else None
        backend.upload_snapshot(name, source_key, source_value, block_ids=torch.tensor([3, 1]))
        torch.testing.assert_close(remote_key[3], source_key[0], rtol=0, atol=0)
        torch.testing.assert_close(remote_key[1], source_key[1], rtol=0, atol=0)
        assert not remote_key[0].any()
        host_k, host_v = backend.host_metadata(name)
        assert host_k.dtype == host_v.dtype == torch.int64
        assert host_k.device.type == host_v.device.type == "cpu"
        assert int(host_k[1]) == HOST_PAGES
    control = 2080
    topk = torch.full((1, TOPK), -1, dtype=torch.int32)
    topk[0, 0] = 0
    membership = torch.zeros((1, 1, control + 16), dtype=torch.int16)
    membership[0, 0, control - TOPK] = -1
    membership[0, 0, control + 6] = HOT_STRIDE
    plan = SimpleNamespace(
        topk=topk,
        control_offset=control,
        block_table=torch.arange(2 * HOT_STRIDE // PAGE_SIZE, dtype=torch.int32).view(2, -1),
        common_inputs=SimpleNamespace(
            stable_prefix_lens=torch.tensor([1], dtype=torch.int32),
            full_kv_block_table=torch.tensor([[3]], dtype=torch.int32),
        ),
    )
    for ordinal, name in enumerate(names):
        ready = backend.gather(name, plan, membership, keys[ordinal], values[ordinal], PAGE_SIZE)
        assert int(ready[0, 0, control - TOPK]) == 1
        torch.testing.assert_close(keys[ordinal][0], torch.full_like(keys[ordinal][0], ordinal + 1), rtol=0, atol=0)
        if not packed:
            torch.testing.assert_close(
                values[ordinal][0], torch.full_like(values[ordinal][0], ordinal + 3), rtol=0, atol=0
            )
    assert backend.stats["get_descriptors"] == (2 if packed else 4)
    assert backend.stats["gather_calls"] == 2


def test_equivalent_writeback_audit_counts_only_completed_planes():
    backend, names, _, _ = make_layer_backend()
    before = torch.ones((2, len(names), 1, 2), dtype=torch.int32)
    after = before.clone()
    after[:, 0, 0, 0] = 0
    backend.record_mock_writeback(before, after, PAGE_SIZE)
    assert backend.stats["mock_writeback_planes"] == 2
    assert backend.stats["mock_writeback_bytes"] == PAGE_SIZE * (512 + 64) * 2
