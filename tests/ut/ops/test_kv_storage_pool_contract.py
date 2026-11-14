# SPDX-License-Identifier: Apache-2.0
"""Execute real storage adapters with fake streams, without a device runtime."""

from contextlib import contextmanager
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]


class Tensor:
    device = torch.device("cpu")

    def __init__(self, name, calls):
        self.name, self.calls = name, calls

    def record_stream(self, stream):
        self.calls.append(("keep", self.name, stream.name))


@pytest.fixture
def environment():
    calls = []

    class Stream:
        def __init__(self, name="transfer"):
            self.name = name

        def record_event(self):
            calls.append(("record", self.name))
            return self.name + "-done"

        def wait_event(self, event):
            calls.append(("wait", self.name, event))

        def synchronize(self):
            calls.append(("drain", self.name))

    producer, transfer = Stream("producer"), Stream("transfer")
    state = SimpleNamespace(current=producer)

    @contextmanager
    def use(stream):
        before, state.current = state.current, stream
        try:
            yield
        finally:
            state.current = before

    npu = SimpleNamespace(Stream=Stream, current_stream=lambda: state.current, stream=use)
    with patch.dict("sys.modules", {"torch_npu": SimpleNamespace(npu=npu)}):
        exports = run_path(str(ROOT / "vllm_ascend/distributed/kv_transfer/sparse_kv_offload/kv_storage_pool.py"))
    m = SimpleNamespace(
        topk_buffers_k=[Tensor("K", calls)],
        topk_buffers_v=[Tensor("V", calls)],
        max_num_topk_rows=4,
        lookup_backend="turbo_lookup",
        kvio_stream=transfer,
        block_size=128,
        tp_size=1,
        _get_offload_layer_id=lambda _: 0,
    )
    ready = Tensor("ready", calls)

    def gather(*args, **kw):
        assert state.current is transfer
        calls.append(("gather",))
        return kw["consumer_plan"]

    m.kvio_backend = SimpleNamespace(
        gather=gather, check_step=lambda: calls.append(("check",)), close=lambda **kw: calls.append(("close",))
    )
    plan = SimpleNamespace(
        topk=Tensor("topk", calls),
        block_table=Tensor("table", calls),
        miss_ranks=Tensor("ranks", calls),
        common_inputs=SimpleNamespace(
            stable_prefix_lens=Tensor("prefix", calls), full_kv_block_table=Tensor("host_table", calls)
        ),
    )
    return exports, m, plan, ready, calls, producer, transfer


@pytest.mark.parametrize("purpose", ["demand", "hidden_state", "indexshare"])
def test_gather_returns_device_dependency_without_waiting_producer(environment, purpose):
    e, m, plan, ready, calls, producer, _ = environment
    pool = e["URMAKVStoragePool"](m)
    result = pool.gather_async(plan, "layer", Tensor("member", calls), ready, purpose=purpose)
    assert result.ready_plan is ready
    assert calls[0:2] == [("record", "producer"), ("wait", "transfer", "producer-done")]
    assert not any(c[:2] == ("wait", "producer") for c in calls)
    assert {c[1] for c in calls if c[0] == "keep"} >= {"topk", "ranks", "ready", "member", "table"}
    assert result.wait_on(producer) is ready
    assert calls[-1] == ("wait", "producer", "transfer-done")


def test_failed_submission_joins_before_workspace_can_be_reused(environment):
    e, m, plan, ready, calls, _, _ = environment

    def fail(*args, **kwargs):
        raise RuntimeError("partly submitted")

    m.kvio_backend.gather = fail
    pool = e["URMAKVStoragePool"](m)
    with pytest.raises(RuntimeError, match="partly submitted"):
        pool.gather_async(plan, "layer", Tensor("member", calls), ready)
    assert calls[-1] == ("wait", "producer", "transfer-done")


def test_private_ready_is_required(environment):
    e, m, plan, _, _, _, _ = environment
    with pytest.raises(ValueError, match="private"):
        e["URMAKVStoragePool"](m).gather_async(plan, "layer", None, None)


def test_close_drains_before_unregister(environment):
    e, m, _, _, calls, _, _ = environment
    e["URMAKVStoragePool"](m).close()
    assert calls == [("drain", "transfer"), ("close",)]


def test_put_keeps_sampling_and_dirty_policy_above_transport(environment):
    e, m, _, _, calls, producer, _ = environment
    for name in ("tags", "valid", "dirty", "request_pools", "host_blocks", "confirmed"):
        setattr(m, "tail_" + name, object())
    args = []
    m.kvio_backend.writeback_completed_blocks = lambda *a: args.append(a)
    pool = e["URMAKVStoragePool"](m)
    sampled = Tensor("sampled", calls)
    result = pool.put_blocks_async(SimpleNamespace(num_decodes=2), sampled)
    result.wait_on(producer)
    assert args == [
        (
            m.tail_tags,
            m.tail_valid,
            m.tail_dirty,
            m.tail_request_pools,
            m.tail_host_blocks,
            m.tail_confirmed,
            sampled,
            2,
            128,
        )
    ]
    assert calls[-1] == ("wait", "producer", "transfer-done")


@pytest.mark.parametrize("rank", [0, 1])
def test_tp_only_owner_submits_put_and_commit_is_deferred(environment, rank):
    e, m, _, _, calls, _, _ = environment
    m.tp_size, m.tp_rank = 2, rank
    for name in ("tags", "valid", "dirty", "request_pools", "host_blocks", "confirmed"):
        setattr(m, "tail_" + name, object())
    submitted, committed, validated = [], [], []
    m.kvio_backend.submit_writeback = lambda *a, **kw: submitted.append(kw)
    m.kvio_backend.validate_writeback = lambda *a: validated.append(a)
    m.kvio_backend.finalize_writeback = lambda *a, **kw: committed.append(kw)
    pool = e["URMAKVStoragePool"](m)
    pool.put_blocks_async(SimpleNamespace(num_decodes=1), None)
    assert submitted == [dict(write=rank == 0)] and len(validated) == 1
    assert not committed
    assert pool.commit_blocks()
    assert committed == [dict(record_io=rank == 0)]


def test_close_is_idempotent_and_rejects_new_submission(environment):
    e, m, _, _, calls, _, _ = environment
    pool = e["URMAKVStoragePool"](m)
    pool.close()
    pool.close()
    assert calls == [("drain", "transfer"), ("close",)]
    with pytest.raises(RuntimeError, match="closed"):
        pool.put_blocks_async(SimpleNamespace(num_decodes=0), None)


def test_close_failure_can_retry_native_resource_release(environment):
    e, m, _, _, calls, _, _ = environment
    pool = e["URMAKVStoragePool"](m)

    def fail(**kwargs):
        raise RuntimeError("unregister incomplete")

    m.kvio_backend.close = fail
    with pytest.raises(RuntimeError, match="unregister incomplete"):
        pool.close()
    assert not pool._closed
    m.kvio_backend.close = lambda **kwargs: calls.append(("retry-close",))
    pool.close()
    assert pool._closed and calls[-1] == ("retry-close",)


def test_mapped_peer_error_uses_returned_collective_tensor(environment):
    e, m, _, _, _, _, _ = environment
    m.tp_size = 2
    # GroupCoordinator can return separate reduced storage.
    m.tp_group = SimpleNamespace(all_reduce=lambda value: torch.tensor([-53], dtype=torch.int32))
    pool = e["MemFabricKVStoragePool"](m)
    pool._has_gather = True
    with (
        patch.object(torch, "npu", SimpleNamespace(is_current_stream_capturing=lambda: False), create=True),
        pytest.raises(RuntimeError, match="poisoned"),
    ):
        pool.check_step()
    assert pool.error_latch.item() == -53


def test_native_tp_peer_failure_poisoned_before_dirty_publication(environment):
    e, m, _, _, _, _, _ = environment
    m.tp_size, m.tp_rank = 2, 0
    m.tp_group = SimpleNamespace(cpu_group="cpu-status-group")
    m.kvio_backend.error_code = lambda: 0
    poisoned = []
    m.kvio_backend.publish_group_error = poisoned.append

    def exchange(values, local, group):
        assert local == (0, None) and group == "cpu-status-group"
        values[:] = [local, (-53, "peer generation changed")]

    pool = e["URMAKVStoragePool"](m)
    with (
        patch.object(torch.distributed, "all_gather_object", side_effect=exchange),
        pytest.raises(RuntimeError, match="TP2 failed"),
    ):
        pool.check_step()
    assert poisoned == [-53]


def test_prefill_step_does_not_commit_stale_tail_descriptors(environment):
    e, m, _, _, _, _, _ = environment
    m.tp_size = 2
    pool = e["URMAKVStoragePool"](m)
    pool.put_blocks_async(SimpleNamespace(num_decodes=0), None)
    assert not pool.commit_blocks()
