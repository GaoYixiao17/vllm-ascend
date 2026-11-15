# SPDX-License-Identifier: Apache-2.0
"""ASU adapter ownership and address contracts, with injected CPU transport."""

import importlib
import sys
import threading
from pathlib import Path
from types import ModuleType

import pytest
import torch


@pytest.fixture
def api(monkeypatch):
    package = ModuleType("urma_backend_contract")
    package.__path__ = [
        str(Path(__file__).resolve().parents[3] / "vllm_ascend/distributed/kv_transfer/sparse_kv_offload")
    ]
    monkeypatch.setitem(sys.modules, package.__name__, package)
    for name in ("asu_layout", "asu_runtime", "urma_backend"):
        monkeypatch.delitem(sys.modules, f"{package.__name__}.{name}", raising=False)
    return tuple(
        importlib.import_module(f"{package.__name__}.{name}") for name in ("asu_layout", "asu_runtime", "urma_backend")
    )


class Transport:
    """Test-only injection; never reachable from the production constructor."""

    def __init__(self, runtime_api):
        self.api = runtime_api
        self.capturing = False
        self.submissions = []
        self.outcome = runtime_api.CompletionState.SUCCESS
        self.failure = None
        self.closed = False

    def is_capturing(self):
        return self.capturing

    def initialize(self, layout, regions, config):
        r = self.api
        return r.UmcBinding(
            41,
            17,
            layout.remote_block_stride,
            regions[0].device,
            torch.zeros(1, dtype=torch.int32),
            config.get("max_io", 16),
            tuple(r.MRBinding(i, t.data_ptr(), t.numel() * t.element_size()) for i, t in enumerate(regions)),
            tuple(
                r.PlaneBinding(p.layer_id, p.plane, p.region_id, p.base_offset, p.token_bytes, layout.block_bytes(p))
                for p in layout.planes
            ),
        )

    def submit_batch(self, descriptors, direction, *, constraints=None):
        if self.failure is not None:
            raise self.failure
        self.submissions.append((descriptors, direction))
        return self.api.AsuCompletion(self.outcome, _capture_checker=self.is_capturing)

    def close(self):
        self.closed = True


def make_backend(api, *, producer_placement=False, stream_getter=None):
    layout_api, runtime_api, backend_api = api
    layout = layout_api.KVLayout(
        1,
        4,
        16,
        32,
        (
            layout_api.PlaneLayout(9, 0, 2, 0, 8),
            layout_api.PlaneLayout(9, 1, 1, 1, 4),
        ),
    )
    source = layout
    if producer_placement:
        source = layout_api.KVLayout(
            1,
            4,
            16,
            32,
            (
                layout_api.PlaneLayout(9, 0, 2, 1, 100),
                layout_api.PlaneLayout(9, 1, 1, 0, 200),
            ),
        )
    snapshot = layout_api.StorageSnapshot(1, 17, 41, 7, source, {"9:0:70": 3, "9:1:70": 4})
    runtime = Transport(runtime_api)
    backend = backend_api.UrmaKVBackend(runtime, stream_getter=stream_getter)
    regions = (torch.zeros(64, dtype=torch.uint8), torch.zeros(64, dtype=torch.uint8))
    backend.initialize(layout, regions, {"num_blocks": 4})
    backend.import_snapshot(snapshot, namespace=17, model_id=41, generation=7)
    backend.bind_blocks(9, [70], [2])
    return backend, runtime, snapshot


def descriptors(api, *, plane=0, count=1, slot=None, cache_offset=None, remote_offset=0, length=None):
    _, runtime, _ = api
    return runtime.AsuDescriptors(
        *[
            torch.tensor(values, dtype=torch.int64)
            for values in (
                [count, 0],
                [plane],
                [slot if slot is not None else 3 + plane],
                [cache_offset if cache_offset is not None else 8 if plane == 0 else 4],
                [remote_offset],
                [length if length is not None else 2 if plane == 0 else 1],
            )
        ]
    )


def test_import_remaps_producer_placement_to_decoder_mrs(api):
    backend, runtime, _ = make_backend(api, producer_placement=True)
    assert backend.device_directory[0, 2].tolist() == [3, 4]
    batch = descriptors(api)
    prepared = backend.prepare_batch(9, 0, [2], batch)
    completion = backend.gather_tokens(prepared)
    assert completion is backend.last_completion
    assert completion.state == api[1].CompletionState.SUCCESS
    assert runtime.submissions == [(batch, "get")]


@pytest.mark.parametrize("plane", [0, 1])
def test_put_requires_preallocated_plane_slot_and_complete_zero_offset_block(api, plane):
    backend, runtime, _ = make_backend(api)
    batch = descriptors(api, plane=plane, length=8 if plane == 0 else 4)
    prepared = backend.prepare_batch(9, plane, [2], batch, direction="put")
    backend.submit_batch(prepared, "put")
    assert runtime.submissions == [(batch, "put")]
    with pytest.raises(ValueError, match="direction"):
        backend.gather_tokens(prepared)


@pytest.mark.parametrize(
    "changes",
    [
        {"slot": 4},
        {"slot": 15},
        {"cache_offset": 0},
        {"cache_offset": 9},
        {"remote_offset": 7},
        {"length": 34},
        {"remote_offset": 8},
    ],
)
def test_prepare_rejects_wrong_plane_slots_and_bounds(api, changes):
    backend, runtime, _ = make_backend(api)
    with pytest.raises(ValueError):
        backend.prepare_batch(9, 0, [2], descriptors(api, **changes))
    assert not runtime.submissions


@pytest.mark.parametrize(
    "changes", [{"remote_offset": 2, "length": 2}, {"length": 2}, {"cache_offset": 10, "length": 8}]
)
def test_partial_or_offset_put_is_rejected_before_submission(api, changes):
    backend, runtime, _ = make_backend(api)
    with pytest.raises(ValueError, match="PUT"):
        backend.prepare_batch(9, 0, [2], descriptors(api, **changes), direction="put")
    assert not runtime.submissions


def test_zero_io_is_distinct_and_preserves_descriptor_storage(api):
    backend, runtime, _ = make_backend(api)
    runtime.outcome = api[1].CompletionState.NO_WORK
    batch = descriptors(api, count=0)
    prepared = backend.prepare_batch(9, 0, [], batch)
    assert backend.gather_tokens(prepared).state == api[1].CompletionState.NO_WORK
    assert runtime.submissions[0][0] is batch


def test_submit_rejects_mutated_descriptors_and_released_lease(api):
    backend, runtime, _ = make_backend(api)
    batch = descriptors(api)
    prepared = backend.prepare_batch(9, 0, [2], batch)
    batch.storage_ids.fill_(15)
    with pytest.raises(RuntimeError, match="changed"):
        backend.gather_tokens(prepared)
    batch = descriptors(api)
    prepared = backend.prepare_batch(9, 0, [2], batch)
    backend.release([2])
    assert backend.device_directory[0, 2].tolist() == [-1, -1]
    with pytest.raises(RuntimeError, match="stale"):
        backend.gather_tokens(prepared)
    with pytest.raises(ValueError, match="unbound"):
        backend.prepare_batch(9, 0, [2], batch)
    assert not runtime.submissions


def test_snapshot_replacement_retires_old_prepared_batches(api):
    backend, _, snapshot = make_backend(api)
    prepared = backend.prepare_batch(9, 0, [2], descriptors(api))
    backend.import_snapshot(snapshot, namespace=17, model_id=41, generation=7)
    backend.bind_blocks(9, [70], [2])
    with pytest.raises(RuntimeError, match="stale"):
        backend.gather_tokens(prepared)


@pytest.mark.parametrize("action", ["bind", "release", "snapshot", "close", "submit"])
def test_unknown_inflight_keeps_all_resources_and_prohibits_reuse(api, action):
    backend, runtime, snapshot = make_backend(api)
    batch = backend.prepare_batch(9, 0, [2], descriptors(api))
    runtime.outcome = api[1].CompletionState.FAILED_UNKNOWN_INFLIGHT
    completion = backend.gather_tokens(batch)
    assert backend._pending is batch and completion is backend.last_completion
    operations = {
        "bind": lambda: backend.bind_blocks(9, [70], [2]),
        "release": lambda: backend.release([2]),
        "snapshot": lambda: backend.import_snapshot(snapshot, namespace=17, model_id=41, generation=7),
        "close": backend.close,
        "submit": lambda: backend.gather_tokens(batch),
    }
    with pytest.raises(RuntimeError, match="unknown in-flight"):
        operations[action]()
    assert backend._local_regions and backend.binding is batch.binding


def test_pre_submission_validation_failure_does_not_poison_backend(api):
    backend, runtime, _ = make_backend(api)
    prepared = backend.prepare_batch(9, 0, [2], descriptors(api))
    runtime.failure = ValueError("Invalid envelope before submission")
    with pytest.raises(ValueError):
        backend.gather_tokens(prepared)
    assert backend._pending is None and backend.last_completion is None
    runtime.failure = None
    assert backend.gather_tokens(prepared).state == api[1].CompletionState.SUCCESS


def test_unexpected_runtime_exception_fails_closed(api):
    backend, runtime, _ = make_backend(api)
    prepared = backend.prepare_batch(9, 0, [2], descriptors(api))
    runtime.failure = RuntimeError("Unexpected adapter failure")
    with pytest.raises(RuntimeError, match="Unexpected"):
        backend.gather_tokens(prepared)
    with pytest.raises(RuntimeError, match="unknown in-flight"):
        backend.close()
    assert backend._pending is prepared


@pytest.mark.parametrize("operation", ["prepare", "submit", "bind", "close"])
def test_capture_fails_before_transport_or_directory_mutation(api, operation):
    backend, runtime, _ = make_backend(api)
    batch = descriptors(api)
    prepared = backend.prepare_batch(9, 0, [2], batch)
    runtime.capturing = True
    operations = {
        "prepare": lambda: backend.prepare_batch(9, 0, [2], batch),
        "submit": lambda: backend.gather_tokens(prepared),
        "bind": lambda: backend.bind_blocks(9, [70], [2]),
        "close": backend.close,
    }
    with pytest.raises(RuntimeError, match="Graph"):
        operations[operation]()
    assert not runtime.submissions and backend.device_directory[0, 2].tolist() == [3, 4]


def test_failed_binding_is_atomic_and_successful_close_is_idempotent(api):
    backend, runtime, _ = make_backend(api)
    directory = backend.directory
    with pytest.raises(ValueError, match="Missing dense slot"):
        backend.bind_blocks(9, [70, 71], [0, 1])
    assert backend.directory is directory and backend.device_directory[0, 0].tolist() == [-1, -1]
    backend.close()
    backend.close()
    assert runtime.closed
    assert backend._local_regions  # Registration lifetime remains owned until a verified unregister exists.
    with pytest.raises(RuntimeError, match="closed"):
        backend.prepare_batch(9, 0, [2], descriptors(api))
    assert not runtime.submissions


def test_inference_descriptors_follow_explicit_immutable_caller_contract(api):
    backend, runtime, _ = make_backend(api)
    with torch.inference_mode():
        batch = descriptors(api)
        prepared = backend.prepare_batch(9, 0, [2], batch)
        assert prepared.versions == (None,) * 6
        assert backend.gather_tokens(prepared).state == api[1].CompletionState.SUCCESS
    assert runtime.submissions[0][0] is batch


def test_failed_device_table_update_is_never_published_and_poisoned(api):
    backend, runtime, _ = make_backend(api)
    previous = backend.directory

    class BrokenPlane:
        def index_copy_(self, *args):
            raise RuntimeError("Device directory copy failed after launch")

    class BrokenTable:
        def __getitem__(self, index):
            return BrokenPlane()

    backend.device_directory = BrokenTable()
    with pytest.raises(RuntimeError, match="Device directory"):
        backend.bind_blocks(9, [70], [0])
    assert backend.directory is previous
    with pytest.raises(RuntimeError, match="directory update failed"):
        backend.prepare_batch(9, 0, [2], descriptors(api))
    assert backend._local_regions and not runtime.submissions


def test_release_cannot_overtake_inflight_submission(api):
    backend, runtime, _ = make_backend(api)
    prepared = backend.prepare_batch(9, 0, [2], descriptors(api))
    entered, proceed, releasing, released = (threading.Event() for _ in range(4))
    failures, order = [], []
    original = runtime.submit_batch

    def submit(*args, **kwargs):
        order.append("submit_enter")
        entered.set()
        assert proceed.wait(2)
        result = original(*args, **kwargs)
        order.append("submit_exit")
        return result

    def transfer():
        try:
            backend.gather_tokens(prepared)
        except BaseException as error:
            failures.append(error)

    def release():
        releasing.set()
        try:
            backend.release([2])
            order.append("release")
            released.set()
        except BaseException as error:
            failures.append(error)

    runtime.submit_batch = submit
    worker = threading.Thread(target=transfer)
    releaser = threading.Thread(target=release)
    worker.start()
    assert entered.wait(2)
    releaser.start()
    assert releasing.wait(2)
    try:
        assert not released.wait(0.02)
    finally:
        proceed.set()
        worker.join(2)
        releaser.join(2)
    assert not worker.is_alive() and not releaser.is_alive() and not failures
    assert order == ["submit_enter", "submit_exit", "release"]


def test_default_backend_never_uses_cpu_transport_as_a_production_fallback(api):
    backend, _, _ = make_backend(api)
    default = api[2].UrmaKVBackend()
    with pytest.raises(ValueError, match="requires NPU"):
        default.initialize(backend.layout, backend._local_regions, {"num_blocks": 4, "model_id": 41, "namespace": 17})


@pytest.mark.parametrize("action", ["snapshot", "bind", "release", "prepare", "submit", "close"])
def test_initialization_stream_owns_directory_updates_and_submissions(api, action):
    owner, other = object(), object()
    current = [owner]
    backend, runtime, snapshot = make_backend(api, stream_getter=lambda device: current[0])
    batch = descriptors(api)
    prepared = backend.prepare_batch(9, 0, [2], batch)
    directory = backend.directory
    table = backend.device_directory.clone()
    assert backend._stream is owner
    current[0] = other
    operations = {
        "snapshot": lambda: backend.import_snapshot(snapshot, namespace=17, model_id=41, generation=7),
        "bind": lambda: backend.bind_blocks(9, [70], [0]),
        "release": lambda: backend.release([2]),
        "prepare": lambda: backend.prepare_batch(9, 0, [2], batch),
        "submit": lambda: backend.gather_tokens(prepared),
        "close": backend.close,
    }
    with pytest.raises(RuntimeError, match="initialization NPU stream"):
        operations[action]()
    assert backend.directory is directory and torch.equal(backend.device_directory, table)
    assert not runtime.submissions and not runtime.closed
    current[0] = owner
    assert backend.gather_tokens(prepared).state == api[1].CompletionState.SUCCESS
