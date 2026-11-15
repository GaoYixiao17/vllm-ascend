# SPDX-License-Identifier: Apache-2.0
"""The actual common model storage over two test-only device transports.

CPU copies below are test doubles, not production fallback or hardware evidence.
"""

import importlib
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

from tests.ut.ops.test_asu_over_ubc import FakeNativePrimitive


def translate_reference(ws, out, planes, regions, latch, *, put):
    count = int(ws.io_nums[0])
    if int(ws.error_code[0]) or not 0 <= count <= ws.mr_ids.numel():
        latch.fill_(int(ws.error_code[0]) or -54)
        return
    for i in range(count):
        mr, local, address, length = (
            int(t[i]) for t in (ws.mr_ids, ws.mr_offsets, ws.remote_offsets, ws.block_lengths)
        )
        try:
            if not 0 <= mr < len(regions):
                raise ValueError
            mapped, base, span = regions[mr].tolist()
            start, end, first, block = next(row.tolist() for row in planes if int(row[0]) <= address < int(row[1]))
            offset = (address - start) % block
            if local < 0 or length <= 0 or local + length > span or offset + length > block:
                raise ValueError
            if put and (offset or length != block):
                raise ValueError
            values = (mapped, first + (address - start) // block, base + local, offset, length)
            for target, value in zip(
                (out.cache_ids, out.storage_ids, out.cache_offsets, out.storage_offsets, out.lengths), values
            ):
                target[i] = value
        except (ValueError, StopIteration):
            latch.fill_(-53)


@pytest.fixture(params=("ubc", "umc"))
def model(request, monkeypatch, tmp_path):
    settings = request.param if isinstance(request.param, dict) else {}
    provider, dtype, packed = (
        (settings.get("provider", "ubc"), settings.get("dtype", torch.uint8), settings.get("packed", False))
        if settings
        else request.param
        if isinstance(request.param, tuple)
        else (request.param, torch.uint8, False)
    )
    model_id, namespace = settings.get("model_id", 1), settings.get("namespace", 1)
    base = settings.get("remote_base_offset", 0)
    itemsize = torch.empty(0, dtype=dtype).element_size()
    vdim = 0 if packed else 2
    layer_bytes = 16 * (4 + vdim) * itemsize
    stride = 16 * itemsize
    package = ModuleType("common_model_test")
    package.__path__ = [
        str(Path(__file__).resolve().parents[3] / "vllm_ascend/distributed/kv_transfer/sparse_kv_offload")
    ]
    monkeypatch.setitem(sys.modules, package.__name__, package)
    for name in (
        "model_storage",
        "model_transfer",
        "asu_layout",
        "asu_runtime",
        "ubc_runtime",
        "kvio_descriptors",
        "storage_plan",
    ):
        monkeypatch.delitem(sys.modules, package.__name__ + "." + name, raising=False)
    storage_module = importlib.import_module(package.__name__ + ".model_storage")
    contract = importlib.import_module(package.__name__ + ".asu_runtime")
    ubc = importlib.import_module(package.__name__ + ".ubc_runtime")
    monkeypatch.setitem(
        sys.modules, "vllm_ascend.ops.triton.kvio_model_descriptors", SimpleNamespace(translate=translate_reference)
    )
    arena = torch.full((2 * layer_bytes,), 0xA5, dtype=torch.uint8)
    keys = [arena[i * layer_bytes : i * layer_bytes + 64 * itemsize].view(dtype).view(1, 16, 1, 4) for i in range(2)]
    values = [
        arena[i * layer_bytes + 64 * itemsize : (i + 1) * layer_bytes].view(dtype).view(1, 16, 1, vdim)
        for i in range(2)
    ]
    host_keys = [torch.empty(4, 4, 1, 4, dtype=dtype, device="meta") for _ in range(2)]
    host_values = [torch.empty(4, 4, 1, vdim, dtype=dtype, device="meta") for _ in range(2)]
    engine = SimpleNamespace(graph=None, calls=[], regions=None)
    if provider == "ubc":
        engine.remote = torch.zeros(base + 2 * layer_bytes, dtype=torch.uint8)

        def factory(regions, remote_bytes, config, *, max_io):
            assert remote_bytes == base + 2 * layer_bytes
            engine.primitive = FakeNativePrimitive(
                regions, remote_bytes, config, max_io=max_io, remote=engine.remote, engine=engine
            )
            return engine.primitive

        runtime = ubc.UbcRuntimeAdapter(model_id, namespace, primitive_factory=factory, capture_checker=lambda: False)
    else:
        engine.remote = torch.zeros(8 * (1 if packed else 2) * stride, dtype=torch.uint8)

        def initialize(addresses, sizes):
            backings, seen = [], set()
            for tensor in runtime._registered:
                backing = tensor.untyped_storage()
                if backing.data_ptr() not in seen:
                    seen.add(backing.data_ptr())
                    backings.append(torch.empty(0, dtype=torch.uint8).set_(backing, 0, (backing.nbytes(),), (1,)))
            engine.regions = backings
            assert addresses == [x.data_ptr() for x in backings]
            return 0

        def submit(task, model, namespace, count, opcode, mr, slot, local, remote, length, table):
            for i in range(int(count[0])):
                a, n = int(local[i]), int(length[i])
                if int(opcode[0]) == 0x45:
                    assert int(remote[i]) == 0  # Vendor PUT deliberately ignores this field.
                b = int(slot[i]) * stride + (int(remote[i]) if int(opcode[0]) == 0x46 else 0)
                view = engine.regions[int(mr[i])][a : a + n]
                if int(opcode[0]) == 0x45:
                    engine.remote[b : b + n].copy_(view)
                else:
                    view.copy_(engine.remote[b : b + n])
                engine.calls.append((int(opcode[0]), int(slot[i]), int(remote[i]), n))
            return torch.zeros(1, dtype=torch.int64)

        runtime = contract.UmcRuntimeAdapter(
            model_id,
            namespace,
            ops_module=SimpleNamespace(
                aiv_init=initialize,
                ub_is_ready=lambda: False,
                ub_get_resource_snapshot=lambda: dict(rdma_read_block_size=stride, rdma_write_block_size=stride),
            ),
            tensor_ops=SimpleNamespace(
                npu_get_put_batch=submit, npu_send_wait=lambda *args: torch.zeros(1, dtype=torch.int64)
            ),
            capture_checker=lambda: False,
        )
    endpoint = tmp_path / "endpoint"
    endpoint.write_text("test-only registration")
    config = SimpleNamespace(
        kvio_runtime=provider,
        kvio_urma_endpoint=str(endpoint),
        kvio_runtime_config=dict(model_id=model_id, namespace=namespace, remote_base_offset=base),
    )
    storage = storage_module.UrmaModelStorage(
        ["a", "b"], keys, values, host_keys, host_values, 1, native_config=config, runtime=runtime
    )
    yield SimpleNamespace(
        storage=storage,
        runtime=runtime,
        engine=engine,
        keys=keys,
        values=values,
        provider=provider,
        dtype=dtype,
        packed=packed,
    )
    if not int(storage.error_latch[0]):
        storage.close()


def read_plane(model, layer, plane):
    storage = model.storage
    item = storage._layers[layer]
    remote = item.key if plane == 0 else item.value
    metadata = item.key_metadata if plane == 0 else item.value_metadata
    mr = item.key_mr_id if plane == 0 else item.value_mr_id
    width = remote.shape[-1] * remote.element_size()
    ws = storage.primitive.workspace
    ws.io_nums[:] = torch.tensor([4, 0])
    ws.error_code.zero_()
    for block in range(4):
        ws.mr_ids[block] = mr
        ws.mr_offsets[block] = block * 4 * width
        ws.remote_offsets[block] = int(metadata[0]) + block * 4 * width
        ws.block_lengths[block] = 4 * width
    storage.primitive.transfer()
    storage.check_step()
    return storage.primitive.local_regions[mr].clone()


def test_same_model_snapshot_and_scattered_reads_on_both_runtimes(model):
    assert len(model.runtime.binding.regions) == 2  # resident slab plus ingress staging
    for layer_id, name in enumerate(("a", "b")):
        k = (torch.arange(64, dtype=torch.uint8) + layer_id * 64).view(4, 4, 1, 4)
        v = (torch.arange(32, dtype=torch.uint8) + layer_id * 32).view(4, 4, 1, 2)
        model.storage.upload_snapshot(name, k, v)
        torch.testing.assert_close(read_plane(model, name, 0), k.flatten())
        torch.testing.assert_close(read_plane(model, name, 1), v.flatten())
    assert model.runtime._pending is None
    assert not model.runtime._pending_completions


def test_partial_pd_frames_preserve_previous_bytes_and_publish_full_blocks(model):
    storage = model.storage
    assert storage.upload_remote_bytes("b", 0, 3, b"first") == b"first"
    assert storage.upload_remote_bytes("b", 0, 6, b"replacement-crosses-a-block") == b"replacement-crosses-a-block"
    expected = torch.zeros(64, dtype=torch.uint8)
    expected[3:8] = torch.tensor(list(b"first"), dtype=torch.uint8)
    expected[6:33] = torch.tensor(list(b"replacement-crosses-a-block"), dtype=torch.uint8)
    torch.testing.assert_close(read_plane(model, "b", 0), expected)
    if model.provider == "umc":
        assert all(offset == 0 and length == 16 for op, slot, offset, length in model.engine.calls if op == 0x45)


def test_duplicate_ingress_token_is_deterministic_and_other_tokens_survive(model):
    storage = model.storage
    storage.upload_snapshot(
        "a", torch.arange(64, dtype=torch.uint8).view(4, 4, 1, 4), torch.arange(32, dtype=torch.uint8).view(4, 4, 1, 2)
    )
    storage.write_tokens(
        "a",
        torch.tensor([5, -1, 5]),
        torch.tensor([[1] * 4, [2] * 4, [3] * 4], dtype=torch.uint8),
        torch.tensor([[4] * 2, [5] * 2, [6] * 2], dtype=torch.uint8),
    )
    expected = torch.arange(64, dtype=torch.uint8)
    expected[20:24] = 3
    torch.testing.assert_close(read_plane(model, "a", 0), expected)
    expected = torch.arange(32, dtype=torch.uint8)
    expected[10:12] = 6
    torch.testing.assert_close(read_plane(model, "a", 1), expected)


def test_snapshot_rejects_duplicate_blocks_before_any_remote_publication(model):
    before = model.engine.remote.clone()
    with pytest.raises(ValueError, match="unique"):
        model.storage.upload_snapshot(
            "a",
            torch.ones((2, 4, 1, 4), dtype=torch.uint8),
            torch.ones((2, 4, 1, 2), dtype=torch.uint8),
            block_ids=torch.tensor([1, 1]),
        )
    torch.testing.assert_close(model.engine.remote, before)
    assert not model.storage._initialized_blocks


def test_snapshot_can_scatter_complete_blocks_without_touching_other_layers(model):
    key = torch.arange(32, dtype=torch.uint8).view(2, 4, 1, 4)
    value = torch.arange(16, dtype=torch.uint8).view(2, 4, 1, 2)
    model.storage.upload_snapshot("a", key, value, block_ids=torch.tensor([3, 1]))
    expected = torch.zeros(64, dtype=torch.uint8)
    expected[48:64], expected[16:32] = key[0].flatten(), key[1].flatten()
    torch.testing.assert_close(read_plane(model, "a", 0), expected)
    torch.testing.assert_close(read_plane(model, "b", 0), torch.zeros(64, dtype=torch.uint8))
    # Snapshot is two bulk device batches (one per plane), not token-sized PUTs.
    if model.provider == "ubc":
        writes = [(op, rows) for op, rows in model.engine.primitive.calls if op == 0x45]
        assert len(writes) == 2 and all(len(rows) == 2 for _, rows in writes)
    else:
        writes = [entry for entry in model.engine.calls if entry[0] == 0x45]
        assert len(writes) == 4 and sorted(entry[-1] for entry in writes) == [8, 8, 16, 16]


def test_aligned_pd_frames_use_complete_block_batch_and_verify_bytes(model):
    payload = bytes(range(64))
    assert model.storage.upload_remote_bytes("a", 0, 0, payload) == payload
    torch.testing.assert_close(read_plane(model, "a", 0), torch.arange(64, dtype=torch.uint8))
    if model.provider == "ubc":
        writes = [rows for op, rows in model.engine.primitive.calls if op == 0x45]
        assert len(writes) == 1 and len(writes[0]) == 4


@pytest.mark.parametrize(
    "model",
    [
        (provider, dtype, packed)
        for provider in ("ubc", "umc")
        for dtype, packed in (
            (torch.int8, True),
            (torch.float8_e4m3fn, True),
            (torch.bfloat16, False),
            (torch.float8_e4m3fn, False),
        )
    ],
    indirect=True,
)
def test_typed_ingress_preserves_exact_bytes_and_empty_plane(model, monkeypatch):
    dtype, size = model.dtype, model.keys[0].element_size()
    width = 4 * size
    key_raw = torch.arange(64 * size, dtype=torch.uint8)
    key = key_raw.view(dtype).view(4, 4, 1, 4)
    value_raw = torch.arange(32 * size, dtype=torch.uint8)
    value = None if model.packed else value_raw.view(dtype).view(4, 4, 1, 2)
    model.storage.upload_snapshot("a", key, value)
    if model.packed:
        assert len(model.runtime.binding.planes) == 2  # one K plane per layer
        assert all(p.plane == 0 for p in model.runtime.binding.planes)
        assert model.storage._layers["a"].value.numel() == 0
    else:
        assert len(model.runtime.binding.planes) == 4
    assert len(model.runtime.binding.regions) == 2

    # Use a strided source and arbitrary bit patterns (including NaN encodings).
    # No floating point operation may reinterpret or canonicalize these bytes.
    raw = (torch.arange(3 * 8 * size, dtype=torch.uint8) + 141).view(dtype).view(3, 8)
    update = raw[:, ::2]
    value_update = None if model.packed else update[:, :2]
    indices = torch.tensor([5, -1, 5])
    expected_key = key_raw.clone()
    expected_key[5 * width : 6 * width] = update[2].contiguous().view(torch.uint8)
    expected_value = value_raw.clone()
    if value_update is not None:
        expected_value[10 * size : 12 * size] = value_update[2].contiguous().view(torch.uint8)
    original_select, original_copy = torch.Tensor.index_select, torch.Tensor.index_copy_

    def byte_select(tensor, *args, **kwargs):
        assert tensor.dtype == torch.uint8
        return original_select(tensor, *args, **kwargs)

    def byte_copy(tensor, *args, **kwargs):
        assert tensor.dtype == torch.uint8
        return original_copy(tensor, *args, **kwargs)

    with monkeypatch.context() as guard:
        guard.setattr(torch.Tensor, "index_select", byte_select)
        guard.setattr(torch.Tensor, "index_copy_", byte_copy)
        model.storage.write_tokens("a", indices, update, value_update)
    torch.testing.assert_close(read_plane(model, "a", 0), expected_key)
    if not model.packed:
        torch.testing.assert_close(read_plane(model, "a", 1), expected_value)
    # Byte ingress is deliberately unaligned with the scalar element size.
    assert model.storage.upload_remote_bytes("a", 0, 3, b"raw-byte-fragment") == b"raw-byte-fragment"
    expected_key[3:20] = torch.tensor(list(b"raw-byte-fragment"), dtype=torch.uint8)
    torch.testing.assert_close(read_plane(model, "a", 0), expected_key)


def make_audit_identity(settings, monkeypatch, tmp_path):
    # Construct the real UrmaModelStorage and real RuntimeAdapter registration;
    # only payload transport is replaced. Close every owner before rebuilding.
    owner = model.__wrapped__(SimpleNamespace(param=settings), monkeypatch, tmp_path)
    instance = next(owner)
    try:
        identity = dict(instance.storage.audit_identity)
        geometry = tuple(
            (
                name,
                tuple(layer.key.shape),
                tuple(layer.value.shape),
                tuple(layer.key_metadata.tolist()),
                tuple(layer.value_metadata.tolist()),
            )
            for name, layer in instance.storage._layers.items()
        )
        return identity, geometry
    finally:
        try:
            next(owner)
        except StopIteration:
            pass
        finally:
            owner.close()


@pytest.mark.parametrize(
    "change",
    [
        dict(provider="umc"),
        dict(model_id=19),
        dict(namespace=23),
        dict(remote_base_offset=4096),
    ],
)
def test_layout_audit_distinguishes_remote_identity_with_identical_geometry(change, monkeypatch, tmp_path):
    baseline, geometry = make_audit_identity(dict(provider="ubc"), monkeypatch, tmp_path)
    changed, changed_geometry = make_audit_identity(dict(provider="ubc") | change, monkeypatch, tmp_path)
    assert changed_geometry == geometry
    assert changed["bytes"] == baseline["bytes"]
    assert changed["layout_sha256"] != baseline["layout_sha256"]
    assert len(changed["layout_sha256"]) == 64


@pytest.mark.parametrize("provider", ["ubc", "umc"])
def test_layout_audit_is_stable_across_fresh_registrations(provider, monkeypatch, tmp_path):
    settings = dict(provider=provider, model_id=17, namespace=31)
    first, geometry = make_audit_identity(settings, monkeypatch, tmp_path)
    # Independently initialized workers must agree on the remote layout even
    # though their local registrations are allocated and initialized separately.
    second, second_geometry = make_audit_identity(dict(settings), monkeypatch, tmp_path)
    assert geometry == second_geometry
    assert first["layout_sha256"] == second["layout_sha256"]
    assert first["endpoint_sha256"] == second["endpoint_sha256"]


@pytest.mark.parametrize("operation", ["snapshot", "tokens"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bool])
def test_ingress_rejects_noninteger_routes_without_remote_writes(model, operation, dtype):
    before = model.engine.remote.clone()
    ids = torch.tensor([1.5], dtype=dtype)
    with pytest.raises(ValueError, match="must be int32 or int64"):
        if operation == "snapshot":
            model.storage.upload_snapshot(
                "a",
                torch.zeros(1, 4, 1, 4, dtype=torch.uint8),
                torch.zeros(1, 4, 1, 2, dtype=torch.uint8),
                block_ids=ids,
            )
        else:
            model.storage.write_tokens(
                "a",
                ids,
                torch.zeros(1, 4, dtype=torch.uint8),
                torch.zeros(1, 2, dtype=torch.uint8),
            )
    torch.testing.assert_close(model.engine.remote, before)
