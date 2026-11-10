# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.distributed.kv_transfer.utils import kvio_transfer_engine as engine_module
from vllm_ascend.distributed.kv_transfer.utils.kvio_transfer_engine import KVIOTransferEngine


class FakeKVIOOps:
    """Stand-in for ``ub_kv_ops``, mirroring its process-wide singleton link."""

    def __init__(
        self,
        error_code: int = 0,
        block_bytes: int | None = None,
        *,
        already_ready: bool = False,
        single_sided: bool = True,
    ) -> None:
        self.error_code = error_code
        self.block_bytes = block_bytes
        self.ready = already_ready
        self.single_sided = single_sided
        self.init_calls: list[tuple[list[int], list[int]]] = []
        self.ub_init_calls: list[dict] = []

    def aiv_init(self, addresses: list[int], lengths: list[int]) -> int:
        self.init_calls.append((addresses, lengths))
        if self.error_code == 0:
            self.ready = True
        return self.error_code

    def ub_init(self, **kwargs) -> bool:
        self.ub_init_calls.append(kwargs)
        if self.error_code == 0:
            self.ready = True
        return self.error_code == 0

    def ub_is_ready(self) -> bool:
        return self.ready

    def ub_get_resource_snapshot(self) -> dict:
        block_bytes = self.block_bytes
        if block_bytes is None:
            return {}
        return {
            "rdma_read_block_size": block_bytes,
            "rdma_write_block_size": block_bytes,
            "single_sided_enabled": int(self.single_sided),
        }


class FakeTensorOps:
    def __init__(self, error_code: int = 0, wait_error_code: int = 0) -> None:
        self.error_code = error_code
        self.wait_error_code = wait_error_code
        self.batch_calls: list[tuple[torch.Tensor, ...]] = []
        self.wait_calls: list[tuple[torch.Tensor, ...]] = []

    def npu_get_put_batch(self, *arguments: torch.Tensor) -> torch.Tensor:
        self.batch_calls.append(tuple(argument.clone() for argument in arguments))
        return torch.tensor([self.error_code], dtype=torch.int32)

    def npu_send_wait(self, *arguments: torch.Tensor) -> torch.Tensor:
        self.wait_calls.append(tuple(argument.clone() for argument in arguments))
        return torch.tensor([self.wait_error_code], dtype=torch.int64)


def make_backend(
    error_code: int = 0,
    *,
    hash_table_capacity: int | None = None,
    block_bytes: int | None = None,
    already_ready: bool = False,
    single_sided: bool = True,
) -> tuple[KVIOTransferEngine, FakeKVIOOps, FakeTensorOps]:
    kvio_ops = FakeKVIOOps(
        error_code, block_bytes, already_ready=already_ready, single_sided=single_sided
    )
    tensor_ops = FakeTensorOps()
    engine = KVIOTransferEngine(
        17,
        ops_module=kvio_ops,
        tensor_ops=tensor_ops,
        hash_table_capacity=hash_table_capacity,
    )
    return engine, kvio_ops, tensor_ops


def int64(values: list[int]) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.int64)


def descriptors(tensor_ops: FakeTensorOps) -> tuple[list[int], ...]:
    call = tensor_ops.batch_calls[-1]
    return tuple(tensor.tolist() for tensor in call[5:10])


def hash_table(tensor_ops: FakeTensorOps) -> list[int]:
    return tensor_ops.batch_calls[-1][10].reshape(-1).tolist()


PLANE_TAG = 1 << 62


def test_two_plane_put_descriptors() -> None:
    backend, kvio_ops, tensor_ops = make_backend(hash_table_capacity=8)
    nope = torch.empty((4, 2, 3), dtype=torch.float16)
    rope = torch.empty((4, 2, 1), dtype=torch.float32)
    backend.register_put_cache(layer_id=5, block_size=2, cache_planes=(nope, rope))
    backend.finalize_registration()

    backend.put_blocks(
        layer_id=5,
        storage_ids=int64([101, 202]),
        source_block_ids=int64([2, 1]),
    )

    assert kvio_ops.init_calls == [([nope.data_ptr(), rope.data_ptr()], [48, 32])]
    assert descriptors(tensor_ops) == (
        [0, 1, 0, 1],
        [101, 101 ^ PLANE_TAG, 202, 202 ^ PLANE_TAG],
        [24, 16, 12, 8],
        [0, 12, 0, 12],
        [12, 8, 12, 8],
    )
    assert tuple(tensor.tolist() for tensor in tensor_ops.batch_calls[0][:5]) == (
        [1],
        [17],
        [1],
        [4],
        [0x45],
    )
    assert tensor_ops.wait_calls[0][1].tolist() == [4]


def test_two_plane_get_descriptors() -> None:
    backend, _, tensor_ops = make_backend(hash_table_capacity=8)
    nope = torch.empty((4, 2, 3), dtype=torch.float16)
    rope = torch.empty((4, 2, 1), dtype=torch.float32)
    backend.register_get_cache(layer_id=5, block_size=2, cache_planes=(nope, rope))
    backend.finalize_registration()

    backend.get_tokens(
        layer_id=5,
        storage_ids=int64([101, 202]),
        token_offsets=int64([1, 0]),
        destination_slots=int64([3, 1]),
    )

    assert descriptors(tensor_ops) == (
        [0, 1, 0, 1],
        [101, 101 ^ PLANE_TAG, 202, 202 ^ PLANE_TAG],
        [18, 12, 6, 4],
        [6, 16, 0, 12],
        [6, 4, 6, 4],
    )
    assert tensor_ops.batch_calls[0][4].tolist() == [0x46]


def test_hash_table_is_prefilled_before_submit() -> None:
    """Every key must be in the table already: only AI core 0 can insert."""
    backend, _, tensor_ops = make_backend(hash_table_capacity=8)
    cache = torch.empty((4, 2, 4), dtype=torch.float16)
    backend.register_put_cache(layer_id=0, block_size=2, cache_planes=(cache,))
    backend.finalize_registration()

    backend.put_blocks(layer_id=0, storage_ids=int64([7]), source_block_ids=int64([1]))

    table = hash_table(tensor_ops)
    rows = [tuple(table[i : i + 2]) for i in range(0, len(table), 2)]
    assert (7, 16) in rows
    # The reserved metadata slot holds the next free offset and the count.
    assert rows[-1] == (32, 1)
    # The kernel allocates nothing itself, so the allocator never moves on replay.
    backend.put_blocks(layer_id=0, storage_ids=int64([7]), source_block_ids=int64([1]))
    assert hash_table(tensor_ops) == table


def test_hash_table_full_is_reported() -> None:
    backend, _, _ = make_backend(hash_table_capacity=4)
    cache = torch.empty((4, 2, 4), dtype=torch.float16)
    backend.register_put_cache(layer_id=0, block_size=2, cache_planes=(cache,))
    backend.finalize_registration()

    # Three usable slots plus the reserved metadata row.
    backend.put_blocks(layer_id=0, storage_ids=int64([1, 2, 3]), source_block_ids=int64([0, 1, 2]))
    with pytest.raises(RuntimeError, match="hash table is full"):
        backend.put_blocks(layer_id=0, storage_ids=int64([4]), source_block_ids=int64([3]))


def test_zero_storage_id_is_rejected() -> None:
    backend, _, _ = make_backend(hash_table_capacity=8)
    cache = torch.empty((4, 2, 4), dtype=torch.float16)
    backend.register_put_cache(layer_id=0, block_size=2, cache_planes=(cache,))
    backend.finalize_registration()

    with pytest.raises(ValueError, match="must be non-zero"):
        backend.put_blocks(layer_id=0, storage_ids=int64([0]), source_block_ids=int64([0]))


def test_single_plane_without_hash_table_passes_empty_tensor() -> None:
    backend, _, tensor_ops = make_backend()
    cache = torch.empty((2, 2, 4), dtype=torch.float16)
    backend.register_put_cache(layer_id=0, block_size=2, cache_planes=(cache,))
    backend.finalize_registration()

    backend.put_blocks(layer_id=0, storage_ids=int64([5]), source_block_ids=int64([0]))

    assert hash_table(tensor_ops) == []


def test_multi_plane_without_hash_table_is_rejected() -> None:
    backend, _, _ = make_backend()
    nope = torch.empty((4, 2, 3), dtype=torch.float16)
    rope = torch.empty((4, 2, 1), dtype=torch.float32)
    backend.register_put_cache(layer_id=0, block_size=2, cache_planes=(nope, rope))
    with pytest.raises(RuntimeError, match="hash_table_capacity"):
        backend.finalize_registration()


def test_more_than_two_planes_is_rejected() -> None:
    backend, _, _ = make_backend(hash_table_capacity=8)
    planes = tuple(torch.empty((2, 2, 4), dtype=torch.float16) for _ in range(3))
    backend.register_put_cache(layer_id=0, block_size=2, cache_planes=planes)
    with pytest.raises(ValueError, match="at most two cache planes"):
        backend.finalize_registration()


def test_invalid_hash_table_capacity() -> None:
    for capacity in (2, 6, 12):
        with pytest.raises(ValueError, match="power of two"):
            KVIOTransferEngine(1, hash_table_capacity=capacity)


def test_single_packed_plane_is_shared_between_put_and_get() -> None:
    backend, kvio_ops, tensor_ops = make_backend()
    packed = torch.empty((3, 2, 5), dtype=torch.uint8)
    backend.register_put_cache(layer_id=1, block_size=2, cache_planes=(packed,))
    backend.register_get_cache(layer_id=1, block_size=2, cache_planes=(packed,))
    backend.finalize_registration()

    backend.put_blocks(layer_id=1, storage_ids=int64([11]), source_block_ids=int64([2]))
    backend.get_tokens(
        layer_id=1,
        storage_ids=int64([11]),
        token_offsets=int64([1]),
        destination_slots=int64([4]),
    )

    assert kvio_ops.init_calls == [([packed.data_ptr()], [30])]
    assert descriptors(tensor_ops) == ([0], [11], [20], [5], [5])
    assert tensor_ops.batch_calls[-1][0].tolist() == [2]


def test_separate_put_and_get_tensors_have_distinct_cache_ids() -> None:
    backend, kvio_ops, tensor_ops = make_backend()
    put_cache = torch.empty((3, 2, 4), dtype=torch.float16)
    get_cache = torch.empty((2, 2, 4), dtype=torch.float16)
    backend.register_put_cache(layer_id=1, block_size=2, cache_planes=(put_cache,))
    backend.register_get_cache(layer_id=1, block_size=2, cache_planes=(get_cache,))
    backend.finalize_registration()

    backend.get_tokens(
        layer_id=1,
        storage_ids=int64([7]),
        token_offsets=int64([0]),
        destination_slots=int64([1]),
    )

    assert kvio_ops.init_calls == [([put_cache.data_ptr(), get_cache.data_ptr()], [48, 32])]
    assert descriptors(tensor_ops)[0] == [1]


def test_empty_batch_does_not_submit() -> None:
    backend, _, tensor_ops = make_backend()
    cache = torch.empty((2, 2, 4), dtype=torch.float16)
    backend.register_put_cache(layer_id=1, block_size=2, cache_planes=(cache,))
    backend.finalize_registration()

    backend.put_blocks(layer_id=1, storage_ids=int64([]), source_block_ids=int64([]))

    assert tensor_ops.batch_calls == []
    assert tensor_ops.wait_calls == []


def test_registration_and_descriptor_contract_errors() -> None:
    backend, _, _ = make_backend()
    cache = torch.empty((2, 2, 4), dtype=torch.float16)
    backend.register_put_cache(layer_id=1, block_size=2, cache_planes=(cache,))

    with pytest.raises(ValueError, match="already registered"):
        backend.register_put_cache(layer_id=1, block_size=2, cache_planes=(cache,))
    with pytest.raises(RuntimeError, match="not finalized"):
        backend.put_blocks(layer_id=1, storage_ids=int64([1]), source_block_ids=int64([0]))

    backend.finalize_registration()
    with pytest.raises(RuntimeError, match="finalized"):
        backend.register_get_cache(layer_id=1, block_size=2, cache_planes=(cache,))
    with pytest.raises(ValueError, match="not registered"):
        backend.get_tokens(
            layer_id=1,
            storage_ids=int64([1]),
            token_offsets=int64([0]),
            destination_slots=int64([0]),
        )
    with pytest.raises(ValueError, match="contiguous int64 vector"):
        backend.put_blocks(
            layer_id=1,
            storage_ids=torch.tensor([1], dtype=torch.int32),
            source_block_ids=int64([0]),
        )


def test_layout_and_initialization_errors() -> None:
    backend, _, _ = make_backend()
    cache = torch.empty((2, 2, 4), dtype=torch.float16)

    with pytest.raises(ValueError, match="must not be empty"):
        backend.register_put_cache(layer_id=1, block_size=2, cache_planes=())
    with pytest.raises(ValueError, match="block dimension"):
        backend.register_put_cache(layer_id=1, block_size=3, cache_planes=(cache,))

    noncontiguous = torch.empty((2, 2, 4), dtype=torch.float16).transpose(1, 2)
    with pytest.raises(ValueError, match="contiguous"):
        backend.register_put_cache(layer_id=1, block_size=4, cache_planes=(noncontiguous,))

    mismatch_backend, _, _ = make_backend()
    mismatch_backend.register_put_cache(layer_id=1, block_size=2, cache_planes=(cache,))
    mismatch_backend.register_get_cache(
        layer_id=1,
        block_size=2,
        cache_planes=(torch.empty((2, 2, 3), dtype=torch.float16),),
    )
    with pytest.raises(ValueError, match="layouts differ"):
        mismatch_backend.finalize_registration()

    failing_backend, _, _ = make_backend(error_code=9)
    failing_backend.register_put_cache(layer_id=1, block_size=2, cache_planes=(cache,))
    with pytest.raises(RuntimeError, match="error code 9"):
        failing_backend.finalize_registration()


def test_prebuilt_batch_reuses_count_and_advances_task_id():
    engine, _, ops = make_backend()
    engine.register_get_cache(layer_id=0, block_size=2, cache_planes=(torch.empty(2, 2, 4),))
    engine.finalize_registration()
    arrays = dict(
        cache_ids=int64([0]),
        storage_ids=int64([19]),
        cache_offsets=int64([0]),
        storage_offsets=int64([0]),
        lengths=int64([16]),
    )
    engine.submit_batch(direction="get", **arrays)
    count = engine._io_counts[1]
    engine.submit_batch(direction="get", **arrays)
    assert engine._io_counts[1] is count
    assert [call[0].tolist() for call in ops.batch_calls] == [[1], [2]]
    assert [call[0].tolist() for call in ops.wait_calls] == [[1], [2]]
    assert engine._task_id.tolist() == [3]


def test_invalid_prebuilt_batch_does_not_submit():
    engine, _, ops = make_backend()
    engine.register_get_cache(layer_id=0, block_size=2, cache_planes=(torch.empty(2, 2, 4),))
    engine.finalize_registration()
    arrays = dict(
        cache_ids=int64([0]),
        storage_ids=int64([19]),
        cache_offsets=int64([0]),
        storage_offsets=int64([0]),
        lengths=int64([16]),
    )
    with pytest.raises(ValueError, match="direction"):
        engine.submit_batch(direction="bad", **arrays)
    with pytest.raises(ValueError, match="equal size"):
        engine.submit_batch(direction="get", **(arrays | {"lengths": int64([])}))
    with pytest.raises(ValueError, match="int64 vector"):
        engine.submit_batch(direction="get", **(arrays | {"lengths": torch.tensor([16], dtype=torch.int32)}))
    assert ops.batch_calls == []
    assert engine._task_id.tolist() == [1]


def test_close_is_terminal_and_keeps_registered_cache_alive():
    engine, _, _ = make_backend()
    cache = torch.empty(2, 2, 4)
    engine.register_get_cache(layer_id=0, block_size=2, cache_planes=(cache,))
    engine.finalize_registration()
    stream = MagicMock()
    engine._submission_stream = stream
    engine.close()
    engine.close()
    stream.synchronize.assert_called_once()
    assert engine._get_regions[0][0].cache is cache
    with pytest.raises(RuntimeError, match="closed"):
        engine.finalize_registration()
    with pytest.raises(RuntimeError, match="closed"):
        engine.register_put_cache(layer_id=1, block_size=2, cache_planes=(cache,))
    with pytest.raises(RuntimeError, match="closed"):
        engine.get_tokens(layer_id=0, storage_ids=int64([1]), token_offsets=int64([0]), destination_slots=int64([0]))


def test_missing_operator_fails_before_runtime_initialization():
    runtime = FakeKVIOOps()
    engine = KVIOTransferEngine(1, ops_module=runtime, tensor_ops=SimpleNamespace())
    engine.register_get_cache(layer_id=0, block_size=2, cache_planes=(torch.empty(2, 2, 4),))
    with pytest.raises(RuntimeError, match="npu_get_put_batch"):
        engine.finalize_registration()
    assert runtime.init_calls == []


@pytest.mark.parametrize("model_id", [-1, 1 << 63, "1"])
def test_invalid_model_id(model_id):
    with pytest.raises(ValueError, match="model ID"):
        KVIOTransferEngine(model_id)


def test_default_runtime_rejects_cpu_addresses_before_import():
    engine = KVIOTransferEngine(1)
    engine.register_get_cache(layer_id=0, block_size=2, cache_planes=(torch.empty(2, 2, 4),))
    with pytest.raises(ValueError, match="NPU cache planes"):
        engine.finalize_registration()


def test_registration_is_idempotent_and_failure_can_be_retried():
    engine, runtime, _ = make_backend(error_code=7)
    engine.register_get_cache(layer_id=0, block_size=2, cache_planes=(torch.empty(2, 2, 4),))
    with pytest.raises(RuntimeError, match="error code 7"):
        engine.finalize_registration()
    assert engine._task_id is None
    runtime.error_code = 0
    engine.finalize_registration()
    engine.finalize_registration()
    assert len(runtime.init_calls) == 2


@pytest.mark.parametrize("packed", [False, True])
def test_put_get_roundtrip_preserves_payload_and_scale_bytes(packed):
    """Emulate the single-sided byte transport with whole-block GETs.

    The kernel resolves a remote offset from the block key through the hash
    table and ignores ``storage_offsets``, so the emulation does the same and
    the test only issues block-aligned reads.
    """
    source = (
        (torch.arange(2 * 4 * 656, dtype=torch.int64).to(torch.int8).view(2, 4, 656),)
        if packed
        else (
            torch.arange(2 * 4 * 3, dtype=torch.float16).view(2, 4, 3),
            torch.arange(2 * 4 * 2, dtype=torch.float32).view(2, 4, 2),
        )
    )
    destination = tuple(torch.zeros_like(plane) for plane in source)
    # Alias each plane's own bytes so the emulated transport writes through.
    planes = {
        plane.untyped_storage().data_ptr(): plane.view(torch.uint8).flatten() for plane in (*source, *destination)
    }

    # The kernel spaces remote slots by the engine-wide block granularity, which
    # is the largest plane block, not the size of the individual transfer.
    block_bytes = max(plane[0].numel() * plane.element_size() for plane in source)

    class ByteTransport(FakeKVIOOps, FakeTensorOps):
        def __init__(self):
            FakeKVIOOps.__init__(self)
            FakeTensorOps.__init__(self)
            self.registered = []
            self.remote = torch.zeros(1 << 20, dtype=torch.uint8)

        def aiv_init(self, addresses, lengths):
            self.registered = [planes[addr] for addr in addresses]
            return super().aiv_init(addresses, lengths)

        @staticmethod
        def _slot(key, capacity, probe):
            return ((key & (capacity - 2)) + probe) % capacity

        @classmethod
        def _lookup(cls, table, key):
            capacity = table.shape[0]
            for probe in range(capacity - 1):
                slot = cls._slot(key, capacity, probe)
                if slot == capacity - 1:
                    continue
                if table[slot, 0].item() == 0:
                    return None
                if table[slot, 0].item() == key:
                    return int(table[slot, 1].item())
            return None

        def npu_get_put_batch(self, *arguments):
            super().npu_get_put_batch(*arguments)
            _, _, _, _, opcode, caches, ids, cache_offsets, _, lengths, table = arguments
            for cache_id, key, target, size in zip(
                caches.tolist(), ids.tolist(), cache_offsets.tolist(), lengths.tolist()
            ):
                local = self.registered[cache_id][target : target + size]
                if opcode.item() == 0x45:
                    offset = self._lookup(table, key)
                    if offset is None:
                        capacity = table.shape[0]
                        next_offset = int(table[capacity - 1, 0].item()) or block_bytes
                        for probe in range(capacity - 1):
                            slot = self._slot(key, capacity, probe)
                            if slot == capacity - 1:
                                continue
                            if table[slot, 0].item() == 0:
                                table[slot, 0] = key
                                table[slot, 1] = next_offset
                                table[capacity - 1, 0] = next_offset + block_bytes
                                offset = next_offset
                                break
                    assert offset is not None
                    self.remote[offset : offset + size].copy_(local)
                else:
                    offset = self._lookup(table, key)
                    assert offset is not None
                    local.copy_(self.remote[offset : offset + size])
            return torch.tensor([0], dtype=torch.int32)

    runtime = ByteTransport()
    engine = KVIOTransferEngine(1, ops_module=runtime, tensor_ops=runtime, hash_table_capacity=64)
    engine.register_put_cache(layer_id=0, block_size=4, cache_planes=source)
    engine.register_get_cache(layer_id=0, block_size=4, cache_planes=destination)
    engine.finalize_registration()
    engine.put_blocks(layer_id=0, storage_ids=int64([100, 200]), source_block_ids=int64([1, 0]))
    # Only token 0 of each block is addressable: the kernel reads from the block
    # start regardless of token_offsets, so a non-zero offset would be wrong.
    engine.get_tokens(
        layer_id=0,
        storage_ids=int64([200, 100]),
        token_offsets=int64([0, 0]),
        destination_slots=int64([4, 0]),
    )
    for src, dst in zip(source, destination):
        src = src.flatten(0, 1)
        dst = dst.flatten(0, 1)
        assert torch.equal(dst[4], src[0])
        assert torch.equal(dst[0], src[4])
    engine.close()


def test_two_plane_roundtrip_keeps_k_and_v_separate():
    """Both planes share one storage ID, so only the hash table keeps them apart."""
    source = (
        torch.arange(2 * 2 * 2, dtype=torch.float16).view(2, 2, 2),
        torch.arange(100, 100 + 2 * 2 * 2, dtype=torch.float16).view(2, 2, 2),
    )
    destination = tuple(torch.zeros_like(plane) for plane in source)
    planes = {
        plane.untyped_storage().data_ptr(): plane.view(torch.uint8).flatten() for plane in (*source, *destination)
    }

    class ByteTransport(FakeKVIOOps, FakeTensorOps):
        def __init__(self):
            FakeKVIOOps.__init__(self)
            FakeTensorOps.__init__(self)
            self.registered = []
            self.remote = torch.zeros(1 << 16, dtype=torch.uint8)
            self.slots = {}

        def aiv_init(self, addresses, lengths):
            self.registered = [planes[addr] for addr in addresses]
            return super().aiv_init(addresses, lengths)

        def npu_get_put_batch(self, *arguments):
            super().npu_get_put_batch(*arguments)
            _, _, _, _, opcode, caches, ids, cache_offsets, _, lengths, _ = arguments
            for cache_id, key, target, size in zip(
                caches.tolist(), ids.tolist(), cache_offsets.tolist(), lengths.tolist()
            ):
                # One remote slot per key, exactly like the kernel's hash table.
                offset = self.slots.setdefault(key, len(self.slots) * 64)
                local = self.registered[cache_id][target : target + size]
                if opcode.item() == 0x45:
                    self.remote[offset : offset + size].copy_(local)
                else:
                    local.copy_(self.remote[offset : offset + size])
            return torch.tensor([0], dtype=torch.int32)

    runtime = ByteTransport()
    engine = KVIOTransferEngine(1, ops_module=runtime, tensor_ops=runtime, hash_table_capacity=8)
    engine.register_put_cache(layer_id=0, block_size=2, cache_planes=source)
    engine.register_get_cache(layer_id=0, block_size=2, cache_planes=destination)
    engine.finalize_registration()
    engine.put_blocks(layer_id=0, storage_ids=int64([5]), source_block_ids=int64([1]))
    engine.get_tokens(
        layer_id=0,
        storage_ids=int64([5]),
        token_offsets=int64([0]),
        destination_slots=int64([0]),
    )
    for src, dst in zip(source, destination):
        # Only the first token of block 0 was requested.
        assert torch.equal(dst[0][0], src[1][0])
    # K and V must land in different remote slots despite sharing the storage ID.
    assert not torch.equal(destination[0][0], destination[1][0])


def test_stream_binding_preserves_graph_order_without_exported_events():
    engine, _, _ = make_backend()
    engine._task_id = SimpleNamespace(device=SimpleNamespace(type="npu"))
    stream = MagicMock()
    with patch.object(engine_module.torch.npu, "current_stream", return_value=stream):
        engine._bind_submission_stream()
        engine._bind_submission_stream()
    assert engine._submission_stream is stream
    stream.record_event.assert_not_called()
    stream.wait_event.assert_not_called()
    with (
        patch.object(engine_module.torch.npu, "current_stream", return_value=MagicMock()),
        pytest.raises(RuntimeError, match="one stream"),
    ):
        engine._bind_submission_stream()


def test_missing_runtime_reports_actionable_error_with_original_cause():
    engine = KVIOTransferEngine(1)
    storage = MagicMock()
    storage.data_ptr.return_value = 4096
    storage.nbytes.return_value = 32
    cache = MagicMock()
    cache.device = SimpleNamespace(type="npu")
    cache.ndim = 3
    cache.shape = (2, 2, 4)
    cache.numel.return_value = 16
    cache.element_size.return_value = 2
    cache.is_contiguous.return_value = True
    cache.untyped_storage.return_value = storage
    cache.data_ptr.return_value = 4096
    cache[0].numel.return_value = 8
    engine.register_get_cache(layer_id=0, block_size=2, cache_planes=(cache,))
    error = ModuleNotFoundError("ub_kv_ops missing")
    with (
        patch.object(engine_module.importlib, "import_module", side_effect=error),
        pytest.raises(ImportError, match="ub_kv_ops runtime") as raised,
    ):
        engine.finalize_registration()
    assert raised.value.__cause__ is error
    assert engine._task_id is None


def test_ub_init_sets_block_size_and_is_validated():
    kvio_ops = FakeKVIOOps(block_bytes=16)
    backend = KVIOTransferEngine(
        1,
        ops_module=kvio_ops,
        tensor_ops=FakeTensorOps(),
        ub_init_kwargs={"local_ip": "10.0.0.1", "remote_ips": ["10.0.0.2"]},
    )
    cache = torch.empty((2, 2, 4), dtype=torch.float16)
    backend.register_put_cache(layer_id=0, block_size=2, cache_planes=(cache,))
    backend.finalize_registration()

    assert kvio_ops.ub_init_calls[0]["rdma_read_block_size"] == 16
    assert kvio_ops.ub_init_calls[0]["rdma_write_block_size"] == 16
    assert kvio_ops.ub_init_calls[0]["qp_num"] == 8
    assert kvio_ops.init_calls == []


def test_ub_init_rejects_too_few_queue_pairs():
    kvio_ops = FakeKVIOOps(block_bytes=16)
    backend = KVIOTransferEngine(
        1,
        ops_module=kvio_ops,
        tensor_ops=FakeTensorOps(),
        ub_init_kwargs={"local_ip": "10.0.0.1", "remote_ips": ["10.0.0.2"], "qp_num": 1},
    )
    cache = torch.empty((2, 2, 4), dtype=torch.float16)
    backend.register_put_cache(layer_id=0, block_size=2, cache_planes=(cache,))
    with pytest.raises(ValueError, match="qp_num >= 8"):
        backend.finalize_registration()
    assert kvio_ops.ub_init_calls == []


def test_already_initialized_link_is_reused_not_reinitialized():
    """The UB link is a process-wide singleton; a second init would fail."""
    backend, kvio_ops, _ = make_backend(block_bytes=16, already_ready=True)
    cache = torch.empty((2, 2, 4), dtype=torch.float16)
    backend.register_put_cache(layer_id=0, block_size=2, cache_planes=(cache,))
    backend.finalize_registration()

    assert kvio_ops.init_calls == []
    assert kvio_ops.ub_init_calls == []


def test_reused_link_still_validates_block_size():
    backend, _, _ = make_backend(block_bytes=4096, already_ready=True)
    cache = torch.empty((2, 2, 4), dtype=torch.float16)
    backend.register_put_cache(layer_id=0, block_size=2, cache_planes=(cache,))
    with pytest.raises(RuntimeError, match="rdma_read_block_size is 4096"):
        backend.finalize_registration()


def test_hash_table_requires_single_sided_path():
    # The guard only applies when hash-table addressing is actually requested.
    # block_bytes must match the widest plane (3 fp16 per token = 12 B), or the
    # block-size check fires first.
    backend, _, _ = make_backend(block_bytes=12, single_sided=False, hash_table_capacity=8)
    nope = torch.empty((4, 2, 3), dtype=torch.float16)
    rope = torch.empty((4, 2, 1), dtype=torch.float32)
    backend.register_put_cache(layer_id=0, block_size=2, cache_planes=(nope, rope))
    with pytest.raises(RuntimeError, match="single_sided_enabled=0"):
        backend.finalize_registration()


def test_block_size_mismatch_in_snapshot_is_rejected():
    backend, _, _ = make_backend(block_bytes=4096)
    cache = torch.empty((2, 2, 4), dtype=torch.float16)
    backend.register_put_cache(layer_id=0, block_size=2, cache_planes=(cache,))
    with pytest.raises(RuntimeError, match="rdma_read_block_size is 4096"):
        backend.finalize_registration()


def test_transfer_error_code_is_raised():
    engine, _, ops = make_backend()
    cache = torch.empty((2, 2, 4), dtype=torch.float16)
    engine.register_put_cache(layer_id=0, block_size=2, cache_planes=(cache,))
    engine.finalize_registration()
    ops.error_code = -60

    with pytest.raises(RuntimeError, match="error code -60"):
        engine.put_blocks(layer_id=0, storage_ids=int64([1]), source_block_ids=int64([0]))


def test_wait_error_code_is_raised():
    engine, _, ops = make_backend()
    cache = torch.empty((2, 2, 4), dtype=torch.float16)
    engine.register_put_cache(layer_id=0, block_size=2, cache_planes=(cache,))
    engine.finalize_registration()
    ops.wait_error_code = -61

    with pytest.raises(RuntimeError, match="npu_send_wait with error code -61"):
        engine.put_blocks(layer_id=0, storage_ids=int64([1]), source_block_ids=int64([0]))
