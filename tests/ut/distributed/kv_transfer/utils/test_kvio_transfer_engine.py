# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.distributed.kv_transfer.utils import kvio_transfer_engine as engine_module
from vllm_ascend.distributed.kv_transfer.utils.kvio_transfer_engine import KVIOTransferEngine


class FakeKVIOOps:
    def __init__(self, error_code: int = 0) -> None:
        self.error_code = error_code
        self.init_calls: list[tuple[list[int], list[int]]] = []

    def aiv_init(self, addresses: list[int], lengths: list[int]) -> int:
        self.init_calls.append((addresses, lengths))
        return self.error_code


class FakeTensorOps:
    def __init__(self) -> None:
        self.batch_calls: list[tuple[torch.Tensor, ...]] = []
        self.wait_calls: list[tuple[torch.Tensor, ...]] = []

    def npu_get_put_batch(self, *arguments: torch.Tensor) -> None:
        self.batch_calls.append(tuple(argument.clone() for argument in arguments))

    def npu_send_wait(self, *arguments: torch.Tensor) -> None:
        self.wait_calls.append(tuple(argument.clone() for argument in arguments))


def make_backend(error_code: int = 0) -> tuple[KVIOTransferEngine, FakeKVIOOps, FakeTensorOps]:
    kvio_ops = FakeKVIOOps(error_code)
    tensor_ops = FakeTensorOps()
    return KVIOTransferEngine(17, ops_module=kvio_ops, tensor_ops=tensor_ops), kvio_ops, tensor_ops


def int64(values: list[int]) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.int64)


def descriptors(tensor_ops: FakeTensorOps) -> tuple[list[int], ...]:
    call = tensor_ops.batch_calls[-1]
    return tuple(tensor.tolist() for tensor in call[5:10])


def test_two_plane_put_descriptors() -> None:
    backend, kvio_ops, tensor_ops = make_backend()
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
        [101, 101, 202, 202],
        [24, 16, 12, 8],
        [0, 12, 0, 12],
        [12, 8, 12, 8],
    )
    assert tuple(tensor.tolist() for tensor in tensor_ops.batch_calls[0][:5]) == (
        [1],
        [17],
        [1],
        [4],
        [5],
    )
    assert tensor_ops.wait_calls[0][1].tolist() == [4]


def test_two_plane_get_descriptors() -> None:
    backend, _, tensor_ops = make_backend()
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
        [101, 101, 202, 202],
        [18, 12, 6, 4],
        [6, 16, 0, 12],
        [6, 4, 6, 4],
    )
    assert tensor_ops.batch_calls[0][4].tolist() == [6]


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
    """Emulate the external byte transport, including reordered sparse GETs."""
    source = (
        (torch.arange(2 * 4 * 656, dtype=torch.int64).to(torch.int8).view(2, 4, 656),)
        if packed
        else (
            torch.arange(2 * 4 * 3, dtype=torch.float16).view(2, 4, 3),
            torch.arange(2 * 4 * 2, dtype=torch.float32).view(2, 4, 2),
        )
    )
    destination = tuple(torch.zeros_like(plane) for plane in source)
    planes = {plane.data_ptr(): plane.view(torch.uint8).flatten() for plane in (*source, *destination)}

    class ByteTransport(FakeKVIOOps, FakeTensorOps):
        def __init__(self):
            FakeKVIOOps.__init__(self)
            FakeTensorOps.__init__(self)
            self.registered = []
            self.storage = {}

        def aiv_init(self, addresses, lengths):
            self.registered = [planes[addr] for addr in addresses]
            return super().aiv_init(addresses, lengths)

        def npu_get_put_batch(self, *arguments):
            super().npu_get_put_batch(*arguments)
            _, _, _, _, opcode, caches, ids, cache_offsets, storage_offsets, lengths = arguments
            for cache_id, key, target, offset, size in zip(
                caches.tolist(), ids.tolist(), cache_offsets.tolist(), storage_offsets.tolist(), lengths.tolist()
            ):
                local = self.registered[cache_id][target : target + size]
                if opcode.item() == 5:
                    if key not in self.storage:
                        self.storage[key] = torch.empty(
                            sum(plane[0].numel() * plane.element_size() for plane in source), dtype=torch.uint8
                        )
                    self.storage[key][offset : offset + size].copy_(local)
                else:
                    local.copy_(self.storage[key][offset : offset + size])

    runtime = ByteTransport()
    engine = KVIOTransferEngine(1, ops_module=runtime, tensor_ops=runtime)
    engine.register_put_cache(layer_id=0, block_size=4, cache_planes=source)
    engine.register_get_cache(layer_id=0, block_size=4, cache_planes=destination)
    engine.finalize_registration()
    engine.put_blocks(layer_id=0, storage_ids=int64([100, 200]), source_block_ids=int64([1, 0]))
    engine.get_tokens(
        layer_id=0,
        storage_ids=int64([100, 200, 100]),
        token_offsets=int64([3, 1, 0]),
        destination_slots=int64([0, 5, 7]),
    )
    for src, dst in zip(source, destination):
        src = src.flatten(0, 1)
        dst = dst.flatten(0, 1)
        assert torch.equal(dst[0], src[7])
        assert torch.equal(dst[5], src[1])
        assert torch.equal(dst[7], src[4])
    engine.close()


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
    cache = MagicMock()
    cache.device = SimpleNamespace(type="npu")
    cache.ndim = 3
    cache.shape = (2, 2, 4)
    cache.numel.return_value = 16
    cache.element_size.return_value = 2
    cache.is_contiguous.return_value = True
    cache[0].numel.return_value = 8
    engine.register_get_cache(layer_id=0, block_size=2, cache_planes=(cache,))
    error = ModuleNotFoundError("rdma_kv_ops missing")
    with (
        patch.object(engine_module.importlib, "import_module", side_effect=error),
        pytest.raises(ImportError, match="rdma_kv_ops runtime") as raised,
    ):
        engine.finalize_registration()
    assert raised.value.__cause__ is error
    assert engine._task_id is None
