# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Real CPU PUT/GET bytes with unequal MTP acceptance and TP group commits."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from threading import Barrier, local
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.distributed.kv_transfer.sparse_kv_offload import sparse_kv_offload_manager as module
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.kvio_backend import KVIOBackend
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.kvio_mock_ops import create_workspace
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.kvio_shared_store import KVIOSharedStore

_PAGE = 128
_STRIDE = 4 * _PAGE
_NAMES = ["model.layers.0.self_attn", "model.layers.8.self_attn"]


def _rank_case(store, rank, tp, batch, packed):
    dtype, key_dim, value_dim = (torch.int8, 656, 0) if packed else (torch.bfloat16, 2, 1)
    keys = [torch.full((batch * _STRIDE, key_dim), 7 + rank, dtype=dtype) for _ in _NAMES]
    values = [torch.full((batch * _STRIDE, value_dim), 13 + rank, dtype=dtype) for _ in _NAMES]
    host_keys = [torch.empty(batch * 2, _PAGE, 1, key_dim, dtype=dtype) for _ in _NAMES]
    host_values = [torch.empty(batch * 2, _PAGE, 1, value_dim, dtype=dtype) for _ in _NAMES]
    backend = KVIOBackend(_NAMES, keys, values, host_keys, host_values, batch * 4, shared_store=store)
    backend.primitive.max_io = 64
    backend.primitive.workspace = create_workspace(torch.device("cpu"), 64)
    backend.configure_writeback(batch, _PAGE)
    owner = object.__new__(module.SparseKVOffloadManager)
    owner.tp_rank, owner.tp_size, owner.block_size = rank, tp, _PAGE
    owner.kvio_backend, owner.kvio_stream = backend, MagicMock()
    owner.tp_group = SimpleNamespace(cpu_group=object())
    owner.tail_writeback_done = None
    owner.tail_tags = torch.zeros(2, len(_NAMES), batch, 2, dtype=torch.int32)
    owner.tail_tags[..., 1] = 1
    owner.tail_valid = torch.ones(*owner.tail_tags.shape, _PAGE, dtype=torch.uint8)
    owner.tail_dirty = torch.ones_like(owner.tail_tags)
    owner.tail_request_pools = torch.tensor([1, 0] if batch == 2 else [2, 0, 3, 1], dtype=torch.int32)
    owner.tail_host_blocks = torch.arange(batch * 2, dtype=torch.int32).reshape(batch, 2).flip(0).contiguous()
    owner.tail_confirmed = torch.arange(124, 124 + batch, dtype=torch.int32)
    widths = [1, 4] if batch == 2 else [1, 2, 3, 4]
    sampled = torch.full((batch, 4), -1, dtype=torch.int64)
    for row, count in enumerate(widths):
        sampled[row, :count] = torch.arange(count) + 41 + row
    return owner, keys, values, sampled


@pytest.mark.parametrize("tp", [2, 4, 8])
@pytest.mark.parametrize("batch", [2, 4])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("failure", [None, "owner-wait", "peer-generation"])
def test_group_mtp_commit_uses_reordered_rows_and_only_owner_payload(tmp_path, tp, batch, packed, failure):
    dtype_bytes, key_dim, value_dim = (1, 656, 0) if packed else (2, 2, 1)
    size = len(_NAMES) * batch * 2 * _PAGE * (key_dim + value_dim) * dtype_bytes
    gate, thread, states = Barrier(tp, timeout=10), local(), [None] * tp
    contexts, failures = [], []
    with ExitStack() as lifetime:
        path = tmp_path / "cold.kv"
        first = KVIOSharedStore.create(path, size)
        lifetime.callback(first.close)
        for rank in range(tp):
            store = first if rank == 0 else KVIOSharedStore.attach(path, size)
            if rank:
                lifetime.callback(store.close)
            contexts.append(_rank_case(store, rank, tp, batch, packed))
        dirty_before = [item[0].tail_dirty.clone() for item in contexts]
        owner = contexts[0][0]
        # Whole-page qualification uses each reordered row's accepted prefix.
        eligible = []
        for row, pool in enumerate(owner.tail_request_pools.tolist()):
            count = int((contexts[0][3][row] >= 0).sum())
            if int(owner.tail_confirmed[pool]) + count >= _PAGE:
                eligible.append(pool)
        assert 0 < len(eligible) < batch
        if failure == "owner-wait":
            primitive = owner.kvio_backend.primitive
            original = primitive.send_wait

            def failed_wait(*args):
                result = original(*args)
                primitive.workspace.error_code.fill_(-52)
                return result

            lifetime.enter_context(patch.object(primitive, "send_wait", side_effect=failed_wait))
        if failure == "peer-generation":
            peer = contexts[-1][0]
            original = peer.kvio_backend.validate_writeback

            def changed_generation(*args):
                peer.tail_tags[0, 0, eligible[0], 0] += 2
                return original(*args)

            lifetime.enter_context(
                patch.object(peer.kvio_backend, "validate_writeback", side_effect=changed_generation)
            )

        def exchange(output, status, *, group):
            assert group is contexts[thread.rank][0].tp_group.cpu_group
            states[thread.rank] = status
            gate.wait()
            output[:] = list(states)
            gate.wait()

        def execute(rank):
            thread.rank = rank
            manager, _, _, sampled = contexts[rank]
            try:
                manager.writeback_completed_blocks(SimpleNamespace(num_decodes=batch), sampled)
            except RuntimeError as error:
                return error
            return None

        with (
            patch.object(module.torch.distributed, "all_gather_object", side_effect=exchange),
            patch.object(
                module.torch_npu.npu, "current_stream", side_effect=lambda: contexts[thread.rank][0].kvio_stream
            ),
            patch.object(module.torch_npu.npu, "stream", side_effect=lambda _: nullcontext()),
            patch.object(torch.Tensor, "record_stream"),
            ThreadPoolExecutor(max_workers=tp) as executor,
        ):
            futures = [executor.submit(execute, rank) for rank in range(tp)]
            failures = [future.result(timeout=15) for future in futures]
        for rank, (manager, keys, values, _) in enumerate(contexts):
            backend = manager.kvio_backend
            if failure:
                assert isinstance(failures[rank], RuntimeError)
                assert "failed on the group" in str(failures[rank])
                assert manager.tail_writeback_done is None
                torch.testing.assert_close(manager.tail_dirty, dirty_before[rank])
                with pytest.raises(RuntimeError, match="poisoned"):
                    backend.check_step()
            else:
                assert failures[rank] is None
                assert manager.tail_writeback_done is not None
                backend.check_step()
                expected_dirty = dirty_before[rank].clone()
                expected_dirty[: 1 if packed else 2, :, eligible, 0] = 0
                torch.testing.assert_close(manager.tail_dirty, expected_dirty)
            if rank:
                assert backend.stats["put_calls"] == backend.stats["put_descriptors"] == backend.stats["put_bytes"] == 0
        if not failure:
            planes = 1 if packed else 2
            assert owner.kvio_backend.stats["put_descriptors"] == len(eligible) * len(_NAMES) * planes
            # Rejected partial pages and alternate tails are still untouched.
            for layer, name in enumerate(_NAMES):
                for plane, remote in enumerate(owner.kvio_backend.remote_caches(name)):
                    expected = torch.zeros_like(remote)
                    if remote.numel():
                        source = contexts[0][1 + plane][layer]
                        for pool in eligible:
                            begin = pool * _STRIDE + _STRIDE - 3 * _PAGE
                            expected[owner.tail_host_blocks[pool, 0], :, 0] = source[begin : begin + _PAGE]
                    torch.testing.assert_close(remote, expected, rtol=0, atol=0)
            # Every peer GETs exactly those committed bytes into its own MR.
            for manager, keys, values, _ in contexts:
                saved = [plane.clone() for plane in (*contexts[0][1], *contexts[0][2])]
                for plane in (*keys, *values):
                    plane.zero_()
                manager.kvio_backend.primitive.transfer()
                manager.kvio_backend.check_step()
                for index, plane in enumerate((*keys, *values)):
                    for pool in eligible:
                        begin = pool * _STRIDE + _STRIDE - 3 * _PAGE
                        torch.testing.assert_close(plane[begin : begin + _PAGE], saved[index][begin : begin + _PAGE])
