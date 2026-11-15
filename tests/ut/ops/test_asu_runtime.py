# SPDX-License-Identifier: Apache-2.0
"""CPU-only contracts for the real UMC tensor ABI adapter; no NPU/runtime import."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

PATH = Path(__file__).resolve().parents[3] / "vllm_ascend/distributed/kv_transfer/sparse_kv_offload/asu_runtime.py"
SPEC = importlib.util.spec_from_file_location("asu_runtime_cpu_contract", PATH)
runtime = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = runtime
SPEC.loader.exec_module(runtime)


class Ops:
    def __init__(self, ready=False, stride=16, rc=0):
        self.ready, self.stride, self.rc = ready, stride, rc
        self.registrations = []

    def ub_is_ready(self):
        return self.ready

    def aiv_init(self, addresses, lengths):
        self.registrations.append((addresses, lengths))
        self.ready = True
        return self.rc

    def ub_get_resource_snapshot(self):
        return dict(rdma_read_block_size=self.stride, rdma_write_block_size=self.stride)


class TensorOps:
    def __init__(self, transfer=0, wait=0, raises=False):
        self.transfer, self.wait, self.raises = transfer, wait, raises
        self.batches, self.waits = [], []

    def npu_get_put_batch(self, *args):
        self.batches.append(args)
        if self.raises:
            raise RuntimeError("enqueue state unknown")
        return torch.tensor([self.transfer], dtype=torch.int64)

    def npu_send_wait(self, task, count):
        self.waits.append((task, count))
        return torch.tensor([self.wait], dtype=torch.int64)


def layout(**overrides):
    values = dict(
        block_size=4,
        capacity_slots=8,
        remote_block_stride=16,
        planes=(SimpleNamespace(layer_id=78, plane=0, token_bytes=4, region_id=0, base_offset=8),),
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def adapter(*, ops=None, tensor_ops=None, capture_checker=lambda: False):
    obj = runtime.UmcRuntimeAdapter(
        17, 9, ops_module=ops or Ops(), tensor_ops=tensor_ops or TensorOps(), capture_checker=capture_checker
    )
    region = torch.empty(128, dtype=torch.uint8)
    obj.initialize(layout(), [region], dict(max_io=8, runtime_config={"qp_num": 8}))
    return obj, region


def descriptors(count=1, capacity=3, **changes):
    values = dict(
        io_nums=torch.tensor([count, 0], dtype=torch.int64),
        cache_ids=torch.zeros(capacity, dtype=torch.int64),
        storage_ids=torch.ones(capacity, dtype=torch.int64),
        cache_offsets=torch.full((capacity,), 8, dtype=torch.int64),
        storage_offsets=torch.zeros(capacity, dtype=torch.int64),
        lengths=torch.full((capacity,), 4, dtype=torch.int64),
    )
    values.update(changes)
    return runtime.AsuDescriptors(**values)


def test_registration_exports_real_storage_mr_and_view_offsets():
    ops = Ops()
    obj = runtime.UmcRuntimeAdapter(17, 9, ops_module=ops, tensor_ops=TensorOps(), capture_checker=lambda: False)
    backing = torch.empty(256, dtype=torch.uint8)
    first, alias = backing[32:128], backing[128:224]
    plan = layout(planes=(SimpleNamespace(layer_id=78, plane=0, token_bytes=4, region_id=1, base_offset=8),))
    binding = obj.initialize(plan, [first, alias])
    assert ops.registrations == [([backing.data_ptr()], [256])]
    assert len(binding.regions) == 1
    plane = binding.planes[0]
    assert (plane.layer_id, plane.plane, plane.mr_id, plane.base_offset, plane.block_bytes) == (78, 0, 0, 136, 16)
    assert (binding.model_id, binding.namespace, binding.remote_stride) == (17, 9, 16)
    assert obj.initialize(plan, [first, alias]) is binding
    with pytest.raises(RuntimeError, match="mismatch"):
        obj.initialize(plan, [first, alias], dict(max_io=2))
    assert len(ops.registrations) == 1


def test_existing_unknown_singleton_is_refused_before_registration():
    ops = Ops(ready=True)
    obj = runtime.UmcRuntimeAdapter(17, ops_module=ops, tensor_ops=TensorOps(), capture_checker=lambda: False)
    with pytest.raises(RuntimeError, match="ownership is unknown"):
        obj.initialize(layout(), [torch.empty(128)])
    assert not ops.registrations


@pytest.mark.parametrize("ops", [Ops(stride=32), Ops(rc=7)])
def test_partial_initialization_retains_regions_and_refuses_retry(ops):
    obj = runtime.UmcRuntimeAdapter(17, ops_module=ops, tensor_ops=TensorOps(), capture_checker=lambda: False)
    region = torch.empty(128)
    with pytest.raises(RuntimeError):
        obj.initialize(layout(), [region])
    assert obj._registered == (region,)
    with pytest.raises(RuntimeError, match="poisoned"):
        obj.initialize(layout(), [region])


def test_effective_device_count_not_descriptor_capacity_and_identity_passthrough():
    obj, _ = adapter()
    batch = descriptors(count=1, capacity=3)
    # Capacity tail is unused and need not contain valid descriptor values.
    batch.storage_ids[1:] = -999
    result = obj.submit_batch(batch, "get")
    assert result.state == runtime.CompletionState.SUCCESS and result.task_id == 1
    args = obj._tensor_ops.batches[0]
    assert args[1].item() == 17 and args[2].item() == 9 and args[4].item() == 0x46
    assert args[3].numel() == 1 and args[3].data_ptr() == batch.io_nums.data_ptr()
    assert args[5] is batch.cache_ids and args[-1].numel() == 0
    assert obj._tensor_ops.waits[0][1].numel() == 1
    assert len(obj._tensor_ops.waits) == 1 and result.wait_on() is result
    assert obj._task_number == 2


def test_zero_io_does_not_submit_wait_or_increment_task():
    obj, _ = adapter()
    result = obj.get(descriptors(count=0))
    assert result.state == runtime.CompletionState.NO_WORK
    assert not obj._tensor_ops.batches and not obj._tensor_ops.waits and obj._task_number == 1


@pytest.mark.parametrize("failure", ["transfer", "wait", "raise"])
def test_partial_failure_never_blind_waits_or_reuses_unknown_inflight_buffers(failure):
    tensor_ops = TensorOps(
        transfer=9 if failure == "transfer" else 0, wait=10 if failure == "wait" else 0, raises=failure == "raise"
    )
    obj, region = adapter(tensor_ops=tensor_ops)
    batch = descriptors()
    result = obj.put(batch)
    assert result.state == runtime.CompletionState.FAILED_UNKNOWN_INFLIGHT
    assert len(tensor_ops.waits) == (1 if failure == "wait" else 0)
    assert obj._pending is batch and obj._registered == (region,) and obj._task_number == 1
    assert obj.binding.error_code.item() == -1
    with pytest.raises(RuntimeError, match="unknown"):
        result.wait_on()
    with pytest.raises(RuntimeError, match="poisoned"):
        obj.get(batch)
    with pytest.raises(RuntimeError, match="unknown in-flight"):
        obj.close()
    assert len(tensor_ops.batches) == 1


@pytest.mark.parametrize(
    "changes",
    [
        dict(io_nums=torch.tensor([4, 0])),
        dict(io_nums=torch.tensor([1, 1])),
        dict(io_nums=torch.tensor([-1, 0])),
        dict(cache_ids=torch.ones(3, dtype=torch.int64)),
        dict(storage_ids=torch.full((3,), 8, dtype=torch.int64)),
        dict(cache_offsets=torch.full((3,), 127, dtype=torch.int64)),
        dict(storage_offsets=torch.full((3,), 15, dtype=torch.int64)),
        dict(lengths=torch.zeros(3, dtype=torch.int64)),
        dict(cache_ids=torch.zeros((1, 3), dtype=torch.int64)),
        dict(io_nums=torch.ones((1, 1), dtype=torch.int64)),
    ],
)
def test_invalid_descriptors_are_rejected_without_entering_runtime(changes):
    obj, _ = adapter()
    with pytest.raises(ValueError):
        obj.get(descriptors(**changes))
    assert not obj._tensor_ops.batches and obj._failure is None


def test_put_rejects_nonzero_remote_offset_even_when_in_bounds():
    obj, _ = adapter()
    with pytest.raises(ValueError, match="PUT requires zero"):
        obj.put(descriptors(storage_offsets=torch.ones(3, dtype=torch.int64)))
    assert not obj._tensor_ops.batches


def test_capture_is_refused_before_import_registration_submission_or_wait():
    capturing = [False]
    obj, _ = adapter(capture_checker=lambda: capturing[0])
    completion = obj.get(descriptors(count=0))
    capturing[0] = True
    for action in [
        lambda: obj.initialize(layout(), obj._registered),
        lambda: obj.get(descriptors()),
        completion.wait_on,
        obj.close,
    ]:
        with pytest.raises(RuntimeError, match="Graph capture"):
            action()
    assert not obj._tensor_ops.batches


@pytest.mark.parametrize(
    "config",
    [
        dict(qp_num=True),
        dict(qp_num=0),
        dict(qp_num=7),
        dict(runtime_config={"qp_num": 4}),
        dict(qp_num=8, runtime_config={"qp_num": 16}),
    ],
)
def test_bad_qp_configuration_rejected_before_runtime_init(config):
    ops = Ops()
    obj = runtime.UmcRuntimeAdapter(17, ops_module=ops, tensor_ops=TensorOps(), capture_checker=lambda: False)
    with pytest.raises(ValueError, match="qp_num"):
        obj.initialize(layout(), [torch.empty(128)], config)
    assert not ops.registrations


@pytest.mark.parametrize("actual", [True, 4, 16])
def test_runtime_qp_mismatch_poisoned_and_registration_retained(actual):
    ops = Ops()
    original = ops.ub_get_resource_snapshot
    ops.ub_get_resource_snapshot = lambda: dict(original(), qp_num=actual)
    obj = runtime.UmcRuntimeAdapter(17, ops_module=ops, tensor_ops=TensorOps(), capture_checker=lambda: False)
    region = torch.empty(128)
    with pytest.raises(RuntimeError, match="QP"):
        obj.initialize(layout(), [region], dict(qp_num=8))
    assert obj._failure is not None and obj._registered == (region,)


def test_logical_close_retains_mr_references_and_refuses_new_work():
    obj, region = adapter()
    obj.get(descriptors())
    binding = obj.binding
    obj.close()
    obj.close()
    assert obj.binding is binding and obj._registered == (region,)
    with pytest.raises(RuntimeError, match="closed"):
        obj.get(descriptors())
    with pytest.raises(RuntimeError, match="closed"):
        obj.initialize(layout(), [region])


def test_close_drain_failure_retains_registration_and_poisons_submissions():
    obj, region = adapter()

    def fail():
        raise RuntimeError("stream drain failed")

    obj._stream = SimpleNamespace(synchronize=fail)
    with pytest.raises(RuntimeError, match="drain failed"):
        obj.close()
    assert obj._registered == (region,) and not obj._closed
    with pytest.raises(RuntimeError, match="poisoned"):
        obj.get(descriptors())


@pytest.mark.parametrize("operation", ["transfer", "wait"])
@pytest.mark.parametrize(
    "bad_status",
    [
        torch.tensor([0.5]),
        torch.tensor([False]),
        torch.empty(0, dtype=torch.int64),
        torch.zeros(4, dtype=torch.int64)[::2],
        None,
    ],
)
def test_invalid_status_is_unknown_inflight_and_retained_without_blind_wait(operation, bad_status):
    tensor_ops = TensorOps()
    if operation == "transfer":
        tensor_ops.npu_get_put_batch = lambda *args: bad_status
    else:
        tensor_ops.npu_send_wait = lambda *args: bad_status
    obj, region = adapter(tensor_ops=tensor_ops)
    batch = descriptors()
    result = obj.get(batch)
    assert result.state == runtime.CompletionState.FAILED_UNKNOWN_INFLIGHT
    assert (result.transfer_error if operation == "transfer" else result.wait_error) is bad_status
    assert obj._pending is batch and obj._registered == (region,)
    assert obj._task_number == 1
    if operation == "transfer":
        assert not tensor_ops.waits
    with pytest.raises(RuntimeError, match="unknown"):
        result.wait_on()


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_sendwait_diagnostic_status_accepts_integer_vectors(dtype):
    tensor_ops = TensorOps()
    tensor_ops.npu_send_wait = lambda *args: torch.zeros(32, dtype=dtype)
    obj, _ = adapter(tensor_ops=tensor_ops)
    assert obj.get(descriptors()).state == runtime.CompletionState.SUCCESS


def test_common_stream_owner_cannot_switch_after_initialization(monkeypatch):
    obj = runtime.EagerRuntimeAdapter(17, capture_checker=lambda: False)
    owner = object()
    stream = [owner]
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda device: stream[0]), raising=False)
    device = SimpleNamespace(type="npu")
    obj._bind_device_stream(device)
    assert obj._stream is owner
    obj._bind_device_stream(device)
    stream[0] = object()
    with pytest.raises(RuntimeError, match="initialization stream"):
        obj._bind_device_stream(device)
    assert obj._stream is owner


def test_failure_diagnostic_write_cannot_mask_initiating_exception():
    obj = runtime.EagerRuntimeAdapter(17, capture_checker=lambda: False)

    class BrokenDeviceStatus:
        def reshape(self, *args):
            return [torch.tensor(0)]

        def fill_(self, value):
            raise RuntimeError("diagnostic write failed")

    obj.binding = SimpleNamespace(error_code=BrokenDeviceStatus())
    error = RuntimeError("original transfer failure")
    obj._quarantine(error)
    assert obj._failure is error


def test_umc_rejects_ubc_byte_base_instead_of_silently_addressing_another_pool():
    ops = Ops()
    obj = runtime.UmcRuntimeAdapter(17, ops_module=ops, tensor_ops=TensorOps(), capture_checker=lambda: False)
    with pytest.raises(ValueError, match="remote_base_offset"):
        obj.initialize(layout(), [torch.empty(128)], dict(remote_base_offset=4096))
    assert not ops.registrations


@pytest.mark.parametrize("failure", [None, "return_code", "exception"])
def test_vendor_module_pins_registration_through_close_or_failed_init_and_gc(failure, monkeypatch):
    import gc
    import weakref
    from types import ModuleType

    ops = ModuleType("test_umc_persistent_singleton")
    monkeypatch.setitem(sys.modules, ops.__name__, ops)
    calls = []
    ops.ub_is_ready = lambda: False  # Failed/logically closed vendor state may report false.
    ops.ub_get_resource_snapshot = lambda: dict(rdma_read_block_size=16, rdma_write_block_size=16)

    def initialize(addresses, sizes):
        calls.append((addresses, sizes))
        # The lifetime anchor must exist before native MR publication can begin.
        assert ops._vllm_ascend_umc_registration_owner._registered
        if failure == "exception":
            raise RuntimeError("partial native registration")
        return 7 if failure == "return_code" else 0

    ops.aiv_init = initialize
    obj = runtime.UmcRuntimeAdapter(17, ops_module=ops, tensor_ops=TensorOps(), capture_checker=lambda: False)
    region = torch.empty(128, dtype=torch.uint8)
    owner_ref, region_ref = weakref.ref(obj), weakref.ref(region)
    if failure is None:
        binding = obj.initialize(layout(), [region])
        # Reusing exactly the same owner/config is idempotent before close.
        assert obj.initialize(layout(), [region]) is binding
        obj.close()
    else:
        with pytest.raises(RuntimeError, match="failed|partial"):
            obj.initialize(layout(), [region])
        with pytest.raises(RuntimeError, match="poisoned"):
            obj.initialize(layout(), [region])
    del obj, region
    gc.collect()
    assert owner_ref() is ops._vllm_ascend_umc_registration_owner
    assert region_ref() is owner_ref()._registered[0]
    assert len(calls) == 1
    replacement = runtime.UmcRuntimeAdapter(17, ops_module=ops, tensor_ops=TensorOps(), capture_checker=lambda: False)
    with pytest.raises(RuntimeError, match="owned by another adapter"):
        replacement.initialize(layout(), [torch.empty(128, dtype=torch.uint8)])
    assert len(calls) == 1
    assert ops._vllm_ascend_umc_registration_owner is owner_ref()


def test_atomic_module_claim_rejects_competing_owner_before_native_init():
    ops = Ops()
    first = runtime.UmcRuntimeAdapter(17, ops_module=ops, tensor_ops=TensorOps(), capture_checker=lambda: False)
    second = runtime.UmcRuntimeAdapter(18, ops_module=ops, tensor_ops=TensorOps(), capture_checker=lambda: False)
    first_region, second_region = torch.empty(128, dtype=torch.uint8), torch.empty(128, dtype=torch.uint8)

    # Simulate the second owner claiming between the first owner's early check
    # and its final setdefault, without relying on nondeterministic threads.
    def readiness():
        ops._vllm_ascend_umc_registration_owner = second
        second._registered = (second_region,)
        return False

    ops.ub_is_ready = readiness
    with pytest.raises(RuntimeError, match="owned by another adapter"):
        first.initialize(layout(), [first_region])
    assert ops._vllm_ascend_umc_registration_owner is second
    assert not ops.registrations
