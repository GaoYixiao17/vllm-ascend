# SPDX-License-Identifier: Apache-2.0
"""Real ASU/UBC Python composition over a test-only memory-backed native transport.

This proves descriptor translation and ownership contracts on CPU. It does not
execute native kernels, URMA, UMC, Graph or any NPU payload operation.
"""

import builtins
import importlib
import sys
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

SENTINEL = 0xA5


@pytest.fixture
def api(monkeypatch):
    original_import = builtins.__import__
    original_import_module = importlib.import_module

    def require_no_umc(name):
        if any(part in ("ub_kv_ops", "ub_kvio_ext") for part in name.split(".")):
            raise ImportError("UMC deliberately unavailable in ASU-over-UBC integration")

    def guarded_import(name, *args, **kwargs):
        require_no_umc(name)
        return original_import(name, *args, **kwargs)

    def guarded_import_module(name, *args, **kwargs):
        require_no_umc(name)
        return original_import_module(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    monkeypatch.setattr(importlib, "import_module", guarded_import_module)
    package = ModuleType("asu_over_ubc_contract")
    package.__path__ = [
        str(Path(__file__).resolve().parents[3] / "vllm_ascend/distributed/kv_transfer/sparse_kv_offload")
    ]
    monkeypatch.setitem(sys.modules, package.__name__, package)
    names = ("asu_layout", "asu_runtime", "ubc_runtime", "urma_backend")
    for name in names:
        monkeypatch.delitem(sys.modules, f"{package.__name__}.{name}", raising=False)
    return tuple(importlib.import_module(f"{package.__name__}.{name}") for name in names)


class FakeGraph(TorchDispatchMode):
    """CPU operator replay, not an emulation of NPU cache/queue ordering."""

    def __init__(self):
        super().__init__()
        self.nodes, self.capturing = [], False
        self.replays = 0
        self.destroyed = False

    def __enter__(self):
        self.capturing = True
        return super().__enter__()

    def __exit__(self, *args):
        self.capturing = False
        return super().__exit__(*args)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if "_local_scalar_dense" in str(func):
            raise AssertionError("Capture must not materialize a device scalar on CPU")
        kwargs = kwargs or {}
        outputs = func(*args, **kwargs)

        def execute():
            actual = func(*args, **kwargs)
            original_leaves, _ = tree_flatten(outputs)
            actual_leaves, _ = tree_flatten(actual)
            for original, current in zip(original_leaves, actual_leaves):
                if isinstance(original, torch.Tensor) and original.data_ptr() != current.data_ptr():
                    original.copy_(current)

        self.nodes.append(execute)
        return outputs

    def enqueue(self, node):
        self.nodes.append(node)

    def reset(self):
        self.nodes.clear()
        self.destroyed = True

    def replay(self):
        if self.destroyed:
            raise RuntimeError("Graph was reset before releasing its registered buffers")
        assert not self.capturing
        self.replays += 1
        for node in self.nodes:
            node()


class FakeNativePrimitive:
    """Only the native device data plane is replaced; adapters are production code."""

    def __init__(self, regions, remote_bytes, native_config, *, max_io, remote, engine):
        self.engine = engine
        self.local_regions = tuple(regions)
        self.remote_bytes, self.remote = remote_bytes, remote
        self.native_config, self.max_io = native_config, max_io
        self.error_latch = torch.zeros(1, dtype=torch.int32)
        self.workspace = SimpleNamespace(
            io_nums=torch.zeros(2, dtype=torch.int64),
            mr_ids=torch.zeros(max_io, dtype=torch.int64),
            mr_offsets=torch.zeros(max_io, dtype=torch.int64),
            block_lengths=torch.zeros(max_io, dtype=torch.int64),
            remote_offsets=torch.zeros(max_io, dtype=torch.int64),
            error_code=torch.zeros(1, dtype=torch.int32),
            wait_out=torch.zeros(1, dtype=torch.int64),
        )
        self.calls, self.close_calls = [], 0
        self.failure, self.fail_close = False, False
        self.closed = False
        self.transactions = 0

    @contextmanager
    def transaction(self):
        self.transactions += 1
        yield

    def transfer(self, opcode):
        if self.engine.graph is not None and self.engine.graph.capturing:
            self.engine.graph.enqueue(lambda: self._execute(opcode))
            return self.workspace.error_code
        return self._execute(opcode)

    def replay(self, graph):
        graph.replay()

    def _execute(self, opcode):
        ws = self.workspace
        count = int(ws.io_nums[0])
        prior_error = int(self.error_latch[0]) or int(ws.error_code[0])
        if prior_error:
            ws.error_code.fill_(prior_error)
            self.error_latch.fill_(prior_error)
            ws.wait_out.fill_(-1)
            return ws.error_code
        rows = list(
            zip(
                ws.mr_ids[:count].tolist(),
                ws.mr_offsets[:count].tolist(),
                ws.remote_offsets[:count].tolist(),
                ws.block_lengths[:count].tolist(),
            )
        )
        self.calls.append((opcode, rows))
        for index, (mr, offset, remote, size) in enumerate(rows):
            if self.failure and index == 1:
                break
            local = self.local_regions[mr][offset : offset + size]
            if opcode == 0x45:
                self.remote[remote : remote + size].copy_(local)
            elif opcode == 0x46:
                local.copy_(self.remote[remote : remote + size])
            else:
                raise AssertionError(f"Unexpected opcode {opcode}")
        ws.error_code.fill_(-55 if self.failure else 0)
        self.error_latch.copy_(ws.error_code)
        ws.wait_out.fill_(-1 if self.failure else count)
        return ws.error_code

    def close(self):
        self.close_calls += 1
        if self.fail_close:
            raise RuntimeError("injected native stop failure")
        self.closed = True


class NativeFactory:
    def __init__(self, remote_base=0):
        self.remote_base = remote_base
        self.remote = torch.full((remote_base + 16 * 32,), SENTINEL, dtype=torch.uint8)
        self.instances = []
        self.graph = None

    def __call__(self, regions, remote_bytes, native_config, *, max_io):
        assert remote_bytes == self.remote.numel()
        result = FakeNativePrimitive(
            regions, remote_bytes, native_config, max_io=max_io, remote=self.remote, engine=self
        )
        self.instances.append(result)
        return result


def build(api, factory, *, producer, max_io=8, capture_checker=lambda: False):
    layouts, _, ubc, backend = api
    if producer:
        backing = torch.full((512,), SENTINEL, dtype=torch.uint8)
        backings = (backing,)
        views = (backing[16:176], backing[224:384])
        planes = (layouts.PlaneLayout(7, 0, 4, 0, 8), layouts.PlaneLayout(7, 1, 2, 1, 16))
    else:
        backings = tuple(torch.full((256,), SENTINEL, dtype=torch.uint8) for _ in range(2))
        views = (backings[0][32:192], backings[1][48:208])
        planes = (layouts.PlaneLayout(7, 0, 4, 0, 4), layouts.PlaneLayout(7, 1, 2, 1, 8))
    layout = layouts.KVLayout(1, 4, 16, 32, planes)
    runtime = ubc.UbcRuntimeAdapter(41, 17, primitive_factory=factory, capture_checker=capture_checker)
    obj = backend.UrmaKVBackend(runtime)
    obj.initialize(
        layout, views, dict(num_blocks=8, max_io=max_io, native_config={}, remote_base_offset=factory.remote_base)
    )
    return SimpleNamespace(
        backend=obj, runtime=runtime, layout=layout, views=views, backings=backings, primitive=factory.instances[-1]
    )


def import_and_bind(api, producer, consumer):
    layouts = api[0]
    snapshot = layouts.StorageSnapshot(1, 17, 41, 7, producer.layout, {"7:0:6": 9, "7:1:6": 2, "7:0:1": 5, "7:1:1": 12})
    for bundle, destinations in ((producer, [6, 1]), (consumer, [3, 0])):
        bundle.backend.import_snapshot(snapshot, namespace=17, model_id=41, generation=7)
        bundle.backend.bind_blocks(7, [6, 1], destinations)


def batch(api, bundle, *, plane, destinations, direction, count=2, capacity=4):
    descriptor = api[1].AsuDescriptors
    bound = next(p for p in bundle.backend.binding.planes if p.plane == plane)
    rows = bundle.backend.directory.rows(7, destinations)
    local_token = 0 if direction == "put" else 2
    remote_token = 0 if direction == "put" else 1
    length = bound.block_bytes if direction == "put" else 2 * bound.token_bytes
    columns = (
        [bound.mr_id] * len(rows),
        [row[plane] for row in rows],
        [bound.base_offset + d * bound.block_bytes + local_token * bound.token_bytes for d in destinations],
        [remote_token * bound.token_bytes] * len(rows),
        [length] * len(rows),
    )
    tensors = [torch.tensor([count, 0], dtype=torch.int64)]
    tensors += [torch.tensor(values + [-999] * (capacity - len(values)), dtype=torch.int64) for values in columns]
    return descriptor(*tensors)


def payload(plane, block):
    width = (4, 2)[plane]
    return torch.tensor([(i * 13 + block * 19 + plane * 53) % 251 for i in range(4 * width)], dtype=torch.uint8)


def publish(api, producer):
    for plane in (0, 1):
        geometry = producer.layout.plane(7, plane)
        for block in (6, 1):
            start = geometry.base_offset + block * producer.layout.block_bytes(geometry)
            producer.views[plane][start : start + 4 * geometry.token_bytes].copy_(payload(plane, block))
        descriptors = batch(api, producer, plane=plane, destinations=[6, 1], direction="put")
        prepared = producer.backend.prepare_batch(7, plane, [6, 1], descriptors, direction="put")
        assert producer.backend.submit_batch(prepared, "put").state == api[1].CompletionState.SUCCESS


@pytest.mark.parametrize("remote_base", [0, 64])
def test_whole_block_put_and_nonzero_token_get_translate_planes_views_and_padding(api, remote_base):
    # Both module import routes fail before creating real adapters or primitives.
    for name in ("ub_kv_ops", "ub_kvio_ext"):
        with pytest.raises(ImportError, match="deliberately unavailable"):
            importlib.import_module(name)
        with pytest.raises(ImportError, match="deliberately unavailable"):
            __import__(name)
    factory = NativeFactory(remote_base)
    p, d = build(api, factory, producer=True), build(api, factory, producer=False)
    import_and_bind(api, p, d)
    assert p.layout.storage_compatible_with(d.layout) and p.layout != d.layout
    assert len(p.backend.binding.regions) == 1 and len(d.backend.binding.regions) == 2
    publish(api, p)
    expected_remote = torch.full_like(factory.remote, SENTINEL)
    slots = ((9, 5), (2, 12))
    for plane in (0, 1):
        for block, slot in zip((6, 1), slots[plane]):
            value = payload(plane, block)
            expected_remote[remote_base + slot * 32 : remote_base + slot * 32 + value.numel()] = value
    torch.testing.assert_close(factory.remote, expected_remote)
    expected_local = [value.clone() for value in d.backings]
    for plane in (0, 1):
        descriptors = batch(api, d, plane=plane, destinations=[3, 0], direction="get")
        prepared = d.backend.prepare_batch(7, plane, [3, 0], descriptors)
        assert d.backend.gather_tokens(prepared).state == api[1].CompletionState.SUCCESS
        bound = next(value for value in d.backend.binding.planes if value.plane == plane)
        for source, destination, slot in zip((6, 1), (3, 0), slots[plane]):
            start = bound.base_offset + destination * bound.block_bytes + 2 * bound.token_bytes
            value = payload(plane, source)[bound.token_bytes : 3 * bound.token_bytes]
            expected_local[bound.mr_id][start : start + value.numel()] = value
        opcode, actual = d.primitive.calls[-1]
        assert opcode == 0x46
        assert [row[2] for row in actual] == [remote_base + slot * 32 + bound.token_bytes for slot in slots[plane]]
    for actual, expected in zip(d.backings, expected_local):
        torch.testing.assert_close(actual, expected)
    p.backend.close()
    d.backend.close()
    assert p.primitive.closed and d.primitive.closed


def test_effective_io_count_and_no_work_ignore_poisoned_descriptor_tail(api):
    factory = NativeFactory()
    p, d = build(api, factory, producer=True), build(api, factory, producer=False)
    import_and_bind(api, p, d)
    publish(api, p)
    for count in (0, 1, 2, 0):
        descriptors = batch(api, d, plane=0, destinations=[3, 0], direction="get", count=count, capacity=8)
        previous = len(d.primitive.calls)
        prepared = d.backend.prepare_batch(7, 0, [3, 0], descriptors)
        completion = d.backend.gather_tokens(prepared)
        assert completion.state == (api[1].CompletionState.NO_WORK if count == 0 else api[1].CompletionState.SUCCESS)
        assert len(d.primitive.calls) == previous + 1
        assert len(d.primitive.calls[-1][1]) == count
    p.backend.close()
    d.backend.close()


def test_partial_native_failure_quarantines_descriptors_registration_and_reuse(api):
    factory = NativeFactory()
    p, d = build(api, factory, producer=True), build(api, factory, producer=False)
    import_and_bind(api, p, d)
    publish(api, p)
    descriptors = batch(api, d, plane=0, destinations=[3, 0], direction="get")
    prepared = d.backend.prepare_batch(7, 0, [3, 0], descriptors)
    d.primitive.failure = True
    completion = d.backend.gather_tokens(prepared)
    assert completion.state == api[1].CompletionState.FAILED_UNKNOWN_INFLIGHT
    assert int(d.backend.binding.error_code[0]) != 0
    bound = next(value for value in d.backend.binding.planes if value.plane == 0)
    first_offset = bound.base_offset + 3 * bound.block_bytes + 2 * bound.token_bytes
    expected = torch.full_like(d.backings[0], SENTINEL)
    expected[first_offset : first_offset + 2 * bound.token_bytes] = payload(0, 6)[4:12]
    torch.testing.assert_close(d.backings[0], expected)
    assert d.runtime._pending is descriptors and d.backend._pending is prepared
    assert not d.primitive.closed and d.primitive.close_calls == 0
    for action in (
        lambda: completion.wait_on(),
        lambda: d.backend.release([3]),
        lambda: d.backend.gather_tokens(prepared),
        d.backend.close,
    ):
        with pytest.raises(RuntimeError):
            action()
    assert len(d.primitive.calls) == 1 and d.primitive.close_calls == 0
    assert d.backend._local_regions == d.views
    p.backend.close()


def test_failed_native_stop_preserves_registered_buffers_and_poisoned_backend(api):
    factory = NativeFactory()
    p = build(api, factory, producer=True)
    p.primitive.fail_close = True
    with pytest.raises(RuntimeError, match="stop failure"):
        p.backend.close()
    assert p.backend.binding is not None and p.backend._local_regions == p.views
    assert not p.primitive.closed
    with pytest.raises(RuntimeError):
        p.backend.close()
    assert p.primitive.close_calls == 1


def test_ubc_is_provider_sibling_and_preserves_odd_logical_capacity(api):
    assert not issubclass(api[2].UbcRuntimeAdapter, api[1].UmcRuntimeAdapter)
    factory = NativeFactory()
    p, d = build(api, factory, producer=True, max_io=3), build(api, factory, producer=False, max_io=3)
    import_and_bind(api, p, d)
    assert p.backend.binding.max_io == d.backend.binding.max_io == 3
    assert p.primitive.max_io == d.primitive.max_io == 4
    descriptors = batch(api, p, plane=0, destinations=[6, 1], direction="put", capacity=3)
    prepared = p.backend.prepare_batch(7, 0, [6, 1], descriptors, direction="put")
    assert p.backend.submit_batch(prepared, "put").state == api[1].CompletionState.SUCCESS
    with pytest.raises(ValueError, match="geometry"):
        p.backend.prepare_batch(
            7, 0, [6, 1], batch(api, p, plane=0, destinations=[6, 1], direction="put", capacity=4), direction="put"
        )
    p.backend.close()
    d.backend.close()


def install_fake_graph_surface(monkeypatch, factory):
    def new_graph():
        graph = FakeGraph()
        factory.graph = graph
        return graph

    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(
            NPUGraph=new_graph, graph=lambda graph, **kwargs: graph, current_stream=lambda *args, **kwargs: None
        ),
        raising=False,
    )


def capture_without_host_reads(monkeypatch, backend, prepared):
    def forbidden(*args, **kwargs):
        raise AssertionError("Graph capture must not read device values on CPU")

    with monkeypatch.context() as guard:
        for name in ("item", "tolist", "cpu"):
            guard.setattr(torch.Tensor, name, forbidden)
        return backend.capture_graph(prepared if isinstance(prepared, tuple) else (prepared,))


def graph_fixture(api, monkeypatch):
    factory = NativeFactory()
    install_fake_graph_surface(monkeypatch, factory)
    p = build(api, factory, producer=True)
    d = build(
        api, factory, producer=False, capture_checker=lambda: factory.graph is not None and factory.graph.capturing
    )
    import_and_bind(api, p, d)
    publish(api, p)
    descriptors = batch(api, d, plane=0, destinations=[3, 0], direction="get", capacity=8)
    prepared = d.backend.prepare_batch(7, 0, [3, 0], descriptors)
    staged_modes = []
    original_stage = d.runtime._stage_device

    def trace_stage(*args, **kwargs):
        staged_modes.append(factory.graph is not None and factory.graph.capturing)
        return original_stage(*args, **kwargs)

    monkeypatch.setattr(d.runtime, "_stage_device", trace_stage)
    assert d.backend.gather_tokens(prepared).state == api[1].CompletionState.SUCCESS
    d.primitive.calls.clear()
    for backing in d.backings:
        backing.fill_(SENTINEL)
    lease = capture_without_host_reads(monkeypatch, d.backend, prepared)
    assert staged_modes == [False, True], "Eager and Graph must execute the same device staging helper"
    return factory, p, d, descriptors, lease


def test_graph_dynamic_count_uses_device_nodes_and_resolves_completion_at_boundary(api, monkeypatch):
    factory, p, d, descriptors, lease = graph_fixture(api, monkeypatch)
    assert factory.graph.nodes and not d.primitive.calls
    for count in (0, 1, 2, 0):
        for backing in d.backings:
            backing.fill_(SENTINEL)
        descriptors.io_nums[0] = count
        completions = d.backend.replay(lease)
        assert len(completions) == 1
        assert completions[0].state == api[1].CompletionState.PENDING_DEVICE
        resolved = d.backend.check_completion(completions[0])
        assert resolved.state == (api[1].CompletionState.NO_WORK if count == 0 else api[1].CompletionState.SUCCESS)
        bound = next(value for value in d.backend.binding.planes if value.plane == 0)
        expected = torch.full_like(d.backings[0], SENTINEL)
        for source, destination in list(zip((6, 1), (3, 0)))[:count]:
            offset = bound.base_offset + destination * bound.block_bytes + 2 * bound.token_bytes
            expected[offset : offset + 8] = payload(0, source)[4:12]
        torch.testing.assert_close(d.backings[0], expected)
        torch.testing.assert_close(d.backings[1], torch.full_like(d.backings[1], SENTINEL))
    assert factory.graph.replays == 4
    p.backend.close()
    d.backend.close()


def test_graph_lease_close_releases_uncalled_graph_and_rejects_foreign_owner(api, monkeypatch):
    factory, p, d, _, lease = graph_fixture(api, monkeypatch)
    with pytest.raises(RuntimeError, match="owned"):
        p.backend.close_graph(lease)
    lease.close()
    lease.close()
    assert lease.closed and factory.graph.destroyed
    assert not d.backend._graphs
    assert d.runtime._pending is None
    with pytest.raises(RuntimeError, match="live backend"):
        lease.replay()
    p.backend.close()
    d.backend.close()


def test_graph_lease_close_requires_all_pending_completions_checked(api, monkeypatch):
    _, p, d, _, lease = graph_fixture(api, monkeypatch)
    (completion,) = lease.replay()
    with pytest.raises(RuntimeError, match="pending"):
        lease.close()
    assert not lease.closed
    assert d.backend.check_completion(completion).state == api[1].CompletionState.SUCCESS
    lease.close()
    assert lease.closed and not d.backend._graphs
    p.backend.close()
    d.backend.close()


def test_graph_replay_rejects_stale_directory_and_device_generation_guard(api, monkeypatch):
    factory, p, d, _, lease = graph_fixture(api, monkeypatch)
    for completion in d.backend.replay(lease):
        assert d.backend.check_completion(completion).state == api[1].CompletionState.SUCCESS
    d.backend.release([3])
    for backing in d.backings:
        backing.fill_(SENTINEL)
    with pytest.raises(RuntimeError, match="stale|lease|generation|directory"):
        d.backend.replay(lease)
    # Even a test-only bypass of the wrapper must not execute stale DMA.
    factory.graph.replay()
    for backing in d.backings:
        torch.testing.assert_close(backing, torch.full_like(backing, SENTINEL))
    assert int(d.primitive.error_latch[0]) != 0
    p.backend.close()


def test_graph_bad_dynamic_descriptor_does_not_publish_static_success(api, monkeypatch):
    factory, p, d, descriptors, lease = graph_fixture(api, monkeypatch)
    descriptors.storage_ids[0] = 13  # In capacity, but not in this layer/plane request lease.
    (completion,) = d.backend.replay(lease)
    assert completion.state == api[1].CompletionState.PENDING_DEVICE
    resolved = d.backend.check_completion(completion)
    assert resolved.state == api[1].CompletionState.FAILED_UNKNOWN_INFLIGHT
    for backing in d.backings:
        torch.testing.assert_close(backing, torch.full_like(backing, SENTINEL))
    with pytest.raises(RuntimeError):
        d.backend.release([3])
    assert int(d.backend.binding.error_code[0]) != 0
    p.backend.close()


@pytest.mark.parametrize("split", [False, True])
def test_runtime_capture_replays_tensor_translation_without_host_count_reads(api, monkeypatch, split):
    factory = NativeFactory()
    p = build(api, factory, producer=True)
    d = build(
        api, factory, producer=False, capture_checker=lambda: factory.graph is not None and factory.graph.capturing
    )
    import_and_bind(api, p, d)
    publish(api, p)
    descriptors = batch(api, d, plane=0, destinations=[3, 0], direction="get", capacity=8)
    bound = next(value for value in d.backend.binding.planes if value.plane == 0)
    allowed = torch.zeros(16, dtype=torch.bool)
    allowed[[9, 5]] = True
    constraints = api[1].DescriptorConstraints(
        bound.mr_id,
        bound.base_offset,
        8 * bound.block_bytes,
        bound.token_bytes,
        bound.block_bytes,
        allowed,
        torch.zeros(1, dtype=torch.int64),
        0,
    )
    graph = FakeGraph()
    factory.graph = graph

    def forbidden(*args, **kwargs):
        raise AssertionError("Capture must not read device values on CPU")

    with monkeypatch.context() as guard:
        for name in ("item", "tolist", "cpu"):
            guard.setattr(torch.Tensor, name, forbidden)
        with graph:
            if split:
                ticket = d.runtime.get_put_batch(descriptors, "get", constraints=constraints)
                completion = d.runtime.send_wait(ticket)
            else:
                completion = d.runtime.submit_batch(descriptors, "get", constraints=constraints)
    assert completion.state == api[1].CompletionState.PENDING_DEVICE
    assert not d.primitive.calls
    previous_task = None
    for count in (0, 1, 2):
        descriptors.io_nums[0] = count
        d.runtime.replay(graph, (completion,))
        resolved = d.runtime.check_completion(completion)
        assert resolved.state == (api[1].CompletionState.NO_WORK if count == 0 else api[1].CompletionState.SUCCESS)
        assert len(d.primitive.calls[-1][1]) == count
        if count:
            if previous_task is not None:
                assert resolved.task_id == previous_task + 1
            previous_task = resolved.task_id
        else:
            assert resolved.task_id is None
    assert graph.replays == 3
    # Replayed address translation must also follow changed device values.
    descriptors.storage_ids[:2] = torch.tensor([5, 9])
    descriptors.io_nums[0] = 2
    d.runtime.replay(graph, (completion,))
    assert d.runtime.check_completion(completion).state == api[1].CompletionState.SUCCESS
    assert [row[2] for row in d.primitive.calls[-1][1]] == [5 * 32 + 4, 9 * 32 + 4]
    p.backend.close()
    d.backend.close()


def test_graph_two_planes_share_workspace_but_keep_individual_completion_counts(api, monkeypatch):
    factory = NativeFactory(remote_base=64)
    install_fake_graph_surface(monkeypatch, factory)
    p = build(api, factory, producer=True)
    d = build(
        api, factory, producer=False, capture_checker=lambda: factory.graph is not None and factory.graph.capturing
    )
    import_and_bind(api, p, d)
    publish(api, p)
    descriptors = tuple(
        batch(api, d, plane=plane, destinations=[3, 0], direction="get", capacity=8) for plane in (0, 1)
    )
    prepared = tuple(d.backend.prepare_batch(7, plane, [3, 0], value) for plane, value in enumerate(descriptors))
    lease = capture_without_host_reads(monkeypatch, d.backend, prepared)
    for counts in ((2, 1), (1, 2), (0, 2)):
        for value, count in zip(descriptors, counts):
            value.io_nums[0] = count
        for backing in d.backings:
            backing.fill_(SENTINEL)
        completions = d.backend.replay(lease)
        assert len(completions) == 2
        for plane, (completion, count) in enumerate(zip(completions, counts)):
            assert completion.state == api[1].CompletionState.PENDING_DEVICE
            resolved = d.backend.check_completion(completion)
            assert resolved.state == (api[1].CompletionState.NO_WORK if count == 0 else api[1].CompletionState.SUCCESS)
            if plane == 0:
                assert d.runtime._pending is lease._graph
                with pytest.raises(RuntimeError, match="check_completion"):
                    d.runtime.get_put_batch(descriptors[0])
                with pytest.raises(RuntimeError, match="unknown in-flight"):
                    d.runtime.close()
            else:
                assert d.runtime._pending is None
            bound = next(value for value in d.backend.binding.planes if value.plane == plane)
            expected = torch.full_like(d.backings[bound.mr_id], SENTINEL)
            for source, destination in list(zip((6, 1), (3, 0)))[:count]:
                offset = bound.base_offset + destination * bound.block_bytes + 2 * bound.token_bytes
                expected[offset : offset + 2 * bound.token_bytes] = payload(plane, source)[
                    bound.token_bytes : 3 * bound.token_bytes
                ]
            torch.testing.assert_close(d.backings[bound.mr_id], expected)
    p.backend.close()
    d.backend.close()
    assert factory.graph.destroyed
    with pytest.raises(RuntimeError, match="reset"):
        factory.graph.replay()


@pytest.fixture(params=["ubc", "umc"])
def split_runtime(api, request):
    """Run identical public lifecycle cases against both real adapter classes."""
    layouts, contracts, ubc, _ = api
    layout = layouts.KVLayout(1, 4, 16, 32, (layouts.PlaneLayout(0, 0, 4, 0, 0),))
    region = torch.zeros(128, dtype=torch.uint8)
    factory = NativeFactory()
    calls = []
    failure = [False]

    def enqueue(*args):
        calls.append(("get_put_batch", tuple(x.clone() for x in args)))
        return torch.tensor([9 if failure[0] else 0], dtype=torch.int64)

    def wait(*args):
        calls.append(("send_wait", tuple(x.clone() for x in args)))
        return torch.zeros(1, dtype=torch.int64)

    if request.param == "ubc":
        runtime = ubc.UbcRuntimeAdapter(41, 17, primitive_factory=factory, capture_checker=lambda: False)
    else:
        ops = SimpleNamespace(
            ub_is_ready=lambda: False,
            aiv_init=lambda addresses, lengths: 0,
            ub_get_resource_snapshot=lambda: dict(rdma_read_block_size=32, rdma_write_block_size=32),
        )
        runtime = contracts.UmcRuntimeAdapter(
            41,
            17,
            ops_module=ops,
            tensor_ops=SimpleNamespace(npu_get_put_batch=enqueue, npu_send_wait=wait),
            capture_checker=lambda: False,
        )
    runtime.initialize(layout, [region], dict(max_io=8, native_config={}))
    descriptors = contracts.AsuDescriptors(
        torch.tensor([1, 0]),
        torch.tensor([0]),
        torch.tensor([2]),
        torch.tensor([0]),
        torch.tensor([0]),
        torch.tensor([16]),
    )
    return SimpleNamespace(
        runtime=runtime,
        descriptors=descriptors,
        contracts=contracts,
        calls=calls,
        failure=failure,
        factory=factory,
        provider=request.param,
        layout=layout,
        region=region,
    )


def test_public_split_interface_is_inherited_by_both_providers(api):
    import inspect

    _, common, ubc, _ = api
    for name in ("initialize", "get_put_batch", "send_wait", "submit_batch", "check_completion", "replay", "close"):
        assert getattr(ubc.UbcRuntimeAdapter, name) is getattr(common.UmcRuntimeAdapter, name)
    assert inspect.signature(ubc.UbcRuntimeAdapter.initialize) == inspect.signature(common.UmcRuntimeAdapter.initialize)


def test_split_submit_wait_ownership_and_task_sequence(split_runtime):
    s = split_runtime
    runtime, batch = s.runtime, s.descriptors
    for expected in (1, 2):
        ticket = runtime.get_put_batch(batch, "put")
        assert ticket.completion.state == s.contracts.CompletionState.PENDING_DEVICE
        if s.provider == "umc":
            assert s.calls[-1][0] == "get_put_batch"  # No implicit SendWait.
        with pytest.raises(RuntimeError, match="SendWait"):
            runtime.get_put_batch(batch)
        with pytest.raises(RuntimeError, match="SendWait"):
            runtime.check_completion(ticket.completion)
        with pytest.raises(RuntimeError, match="unknown in-flight"):
            runtime.close()
        other = s.contracts.RuntimeAdapter(41, 17)
        with pytest.raises(ValueError, match="this runtime"):
            other.send_wait(ticket)
        completed = runtime.send_wait(ticket)
        with pytest.raises(RuntimeError, match="already consumed"):
            runtime.send_wait(ticket)
        with pytest.raises(RuntimeError, match="check_completion"):
            runtime.get_put_batch(batch)
        result = runtime.check_completion(completed)
        assert result.state == s.contracts.CompletionState.SUCCESS
        assert result.task_id == expected
        assert result.device_task_id.item() == expected
    runtime.close()


def test_split_wait_uses_submitted_count_snapshot(split_runtime):
    s = split_runtime
    ticket = s.runtime.get_put_batch(s.descriptors)
    s.descriptors.io_nums.zero_()
    result = s.runtime.check_completion(s.runtime.send_wait(ticket))
    assert result.state == s.contracts.CompletionState.SUCCESS
    assert result._expected_io.item() == 1
    if s.provider == "umc":
        assert s.calls[-1][0] == "send_wait" and s.calls[-1][1][1].item() == 1
    s.runtime.close()


def test_split_zero_work_does_not_consume_a_successful_task(split_runtime):
    s = split_runtime
    s.descriptors.io_nums.zero_()
    ticket = s.runtime.get_put_batch(s.descriptors)
    with pytest.raises(RuntimeError, match="unknown in-flight"):
        s.runtime.close()
    result = s.runtime.check_completion(s.runtime.send_wait(ticket))
    assert result.state == s.contracts.CompletionState.NO_WORK and result.task_id is None
    assert not s.calls
    s.descriptors.io_nums[0] = 1
    result = s.runtime.submit_batch(s.descriptors)
    assert result.state == s.contracts.CompletionState.SUCCESS and result.task_id == 1
    s.runtime.close()


def test_split_failure_retains_registration_and_disables_new_work(split_runtime):
    s = split_runtime
    s.failure[0] = True
    if s.provider == "ubc":
        s.factory.instances[0].failure = True
    ticket = s.runtime.get_put_batch(s.descriptors, "put")
    result = s.runtime.check_completion(s.runtime.send_wait(ticket))
    assert result.state == s.contracts.CompletionState.FAILED_UNKNOWN_INFLIGHT
    assert s.runtime._registered == (s.region,)
    assert s.runtime._pending is not None
    with pytest.raises(RuntimeError, match="poisoned"):
        s.runtime.get_put_batch(s.descriptors)
    with pytest.raises(RuntimeError, match="unknown in-flight"):
        s.runtime.close()
    with pytest.raises(RuntimeError, match="unknown"):
        result.wait_on()
    assert all(call[0] != "send_wait" for call in s.calls)


@pytest.mark.parametrize("count", [True, 0, 131073])
def test_common_initialization_io_limit(split_runtime, count):
    s = split_runtime
    with pytest.raises(ValueError, match="max_io"):
        s.runtime.initialize(s.layout, [s.region], dict(max_io=count))
    s.runtime.close()


def test_common_initialization_mr_limit(split_runtime):
    s = split_runtime
    with pytest.raises(ValueError, match="16 backing MRs"):
        s.runtime.initialize(s.layout, [torch.zeros(128, dtype=torch.uint8) for _ in range(17)])
    s.runtime.close()


@pytest.mark.parametrize("mutation", ["count", "mr", "slot", "offset", "put_offset", "zero_length"])
def test_both_providers_share_device_bounds_before_submission(split_runtime, mutation):
    s = split_runtime
    fields = {
        "count": (s.descriptors.io_nums, 2),
        "mr": (s.descriptors.cache_ids, 1),
        "slot": (s.descriptors.storage_ids, s.layout.capacity_slots),
        "offset": (s.descriptors.cache_offsets, s.region.numel()),
        "put_offset": (s.descriptors.storage_offsets, 1),
        "zero_length": (s.descriptors.lengths, 0),
    }
    tensor, value = fields[mutation]
    tensor[0] = value
    capacity, vectors = s.runtime._validate_structure(s.descriptors, "put")
    error = s.runtime._device_descriptor_error(s.descriptors, "put", capacity, vectors, None)
    assert error.item() == (-54 if mutation == "count" else -53)
    assert not s.calls
    if s.provider == "ubc":
        assert not s.factory.instances[0].calls
    s.runtime.close()


def test_wait_is_not_permission_to_reuse_workspace(split_runtime):
    s = split_runtime
    ticket = s.runtime.get_put_batch(s.descriptors, "put")
    completion = s.runtime.send_wait(ticket)
    assert completion.state == s.contracts.CompletionState.PENDING_DEVICE
    assert s.runtime._pending is s.descriptors
    with pytest.raises(RuntimeError, match="check_completion"):
        s.runtime.get_put_batch(s.descriptors)
    with pytest.raises(RuntimeError, match="unknown in-flight"):
        s.runtime.close()
    assert s.runtime.check_completion(completion).state == s.contracts.CompletionState.SUCCESS
    assert s.runtime._pending is None
    s.runtime.close()


def test_graph_capability_cannot_fall_back_to_eager(split_runtime):
    s = split_runtime
    if s.provider == "umc":
        graph = FakeGraph()
        with pytest.raises(RuntimeError, match="does not support Graph"):
            s.runtime.replay(graph)
        assert not graph.replays and not s.calls
    s.runtime.close()


def test_old_completion_cannot_clear_a_new_batch(split_runtime):
    s = split_runtime
    old = s.runtime.send_wait(s.runtime.get_put_batch(s.descriptors))
    s.runtime.check_completion(old)
    current = s.runtime.send_wait(s.runtime.get_put_batch(s.descriptors))
    with pytest.raises(ValueError, match="stale"):
        s.runtime.check_completion(old)
    assert s.runtime._pending is s.descriptors
    with pytest.raises(RuntimeError, match="check_completion"):
        s.runtime.get_put_batch(s.descriptors)
    assert s.runtime.check_completion(current).state == s.contracts.CompletionState.SUCCESS
    s.runtime.close()


def test_completion_cannot_be_resolved_by_another_runtime(split_runtime):
    s = split_runtime
    completion = s.runtime.send_wait(s.runtime.get_put_batch(s.descriptors))
    other = s.contracts.RuntimeAdapter(41, 17)
    with pytest.raises(ValueError, match="this runtime"):
        other.check_completion(completion)
    assert s.runtime._pending is s.descriptors
    s.runtime.check_completion(completion)
    s.runtime.close()
