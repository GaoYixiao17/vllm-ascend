# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "benchmarks/sparse_kv_offload"))

from online_pd_admission import BatchAdmissionBarrier, observe_connector  # noqa: E402


def identifier(parent, child):
    return f"cmpl-{parent}-{child}-abcdefgh"


@pytest.mark.parametrize("size", [2, 4])
def test_holds_until_all_actual_children_ready(size):
    barrier = BatchAdmissionBarrier(size, 10)
    for child in range(size):
        released, groups = barrier.poll({identifier("a", child)}, set())
        if child < size - 1:
            assert not released and not groups
    assert released == {identifier("a", child) for child in range(size)}
    assert groups == [
        {"response_id": "cmpl-a", "internal_request_ids": [identifier("a", child) for child in range(size)]}
    ]
    assert not barrier.pending


def test_groups_do_not_mix():
    barrier = BatchAdmissionBarrier(2, 10)
    assert barrier.poll({identifier("a", 0), identifier("b", 1)}, set()) == (set(), [])
    released, groups = barrier.poll({identifier("b", 0)}, set())
    assert released == {identifier("b", 0), identifier("b", 1)}
    assert groups[0]["response_id"] == "cmpl-b"
    assert list(barrier.pending) == ["cmpl-a"]


def test_timeout_and_cancellation_fail_closed():
    clock = [0]
    barrier = BatchAdmissionBarrier(2, 2, clock=lambda: clock[0])
    barrier.poll({identifier("a", 0)}, set())
    with pytest.raises(RuntimeError, match="cancelled"):
        barrier.poll(set(), {identifier("a", 0)})
    clock[0] = 3
    with pytest.raises(TimeoutError):
        barrier.poll(set(), set())


@pytest.mark.parametrize("size", [1, 3, True, 2.0])
def test_bad_size(size):
    with pytest.raises(ValueError):
        BatchAdmissionBarrier(size, 10)


@pytest.mark.parametrize("timeout", [0, -1, True, float("inf"), float("nan")])
def test_bad_timeout(timeout):
    with pytest.raises(ValueError):
        BatchAdmissionBarrier(2, timeout)


@pytest.mark.parametrize("bad", ["x", "not-completion-0-abcdefgh", identifier("a", 2), "cmpl-a-00-abcdefgh"])
def test_invalid_identity(bad):
    with pytest.raises(ValueError):
        BatchAdmissionBarrier(2, 10).poll({bad}, set())


def test_conflicting_identity_and_duplicate_release():
    barrier = BatchAdmissionBarrier(2, 10)
    barrier.poll({identifier("a", 0)}, set())
    with pytest.raises(RuntimeError, match="Conflicting"):
        barrier.poll({"cmpl-a-0-12345678"}, set())
    barrier.poll({identifier("a", 1)}, set())
    with pytest.raises(RuntimeError, match="repeated"):
        barrier.poll({identifier("a", 0)}, set())


@pytest.mark.parametrize("backend", ["memfabric", "kvio"])
def test_connector_preserves_sent_and_true_receive_evidence(tmp_path, backend):
    class Connector:
        def get_finished(self, finished_req_ids):
            self.calls.append(finished_req_ids)
            return {"sent"}, self.incoming

    worker = SimpleNamespace(
        tp_rank=1,
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(data_parallel_rank=0, data_parallel_size=1, tensor_parallel_size=2)
        ),
    )
    observe_connector(Connector, tmp_path, 2, 10)
    connector = Connector()
    connector.is_consumer = True
    connector.transfer_backend = backend
    connector.connector_worker = worker
    connector.calls = []
    connector.incoming = {identifier("a", 0)}
    assert connector.get_finished(set()) == ({"sent"}, set())
    connector.incoming = {identifier("a", 1)}
    assert connector.get_finished(set()) == ({"sent"}, {identifier("a", 0), identifier("a", 1)})
    logs = [json.loads(line) for line in (tmp_path / "batch-admission-dp0-tp1.jsonl").read_text().splitlines()]
    assert len(logs) == 2
    assert logs[0]["released_groups"] == []
    assert logs[1]["released_groups"][0]["response_id"] == "cmpl-a"
    assert len(connector.calls) == 2
    connector.is_consumer = False
    assert connector.get_finished(set()) == ({"sent"}, connector.incoming)


def test_same_poll_cancel_cannot_release_or_enter_pending():
    barrier = BatchAdmissionBarrier(2, 10)
    with pytest.raises(RuntimeError, match="cancelled"):
        barrier.poll({identifier("a", 0), identifier("a", 1)}, {identifier("a", 0)})
    assert not barrier.pending and not barrier.released
