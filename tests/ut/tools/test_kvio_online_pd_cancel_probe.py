# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Cancellation probes require observed abort, stable sessions and fresh readback."""

import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "benchmarks/sparse_kv_offload/online_pd_cancel_probe.py"


@pytest.fixture
def probe():
    spec = importlib.util.spec_from_file_location("online_pd_cancel_probe", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def idle():
    common = {
        "active_requests": 0,
        "failed": 0,
        "memfabric_modules": [],
        "prepared": 4,
        "complete": 4,
        "cancelled": 0,
        "bytes": 100,
        "receipts": {},
    }
    return {
        "prefill": {**common, "session": "p-session", "sessions": 0, "progress_entries": 0, "cancelled_requests": 0},
        "decode": {**common, "session": "d-session", "owned_blocks": 0},
    }


@pytest.mark.parametrize("field", ["active_requests", "owned_blocks"])
def test_probe_waits_for_destination_leases_to_be_released(probe, field):
    records = idle()
    records["decode"][field] = 1
    assert not probe.validate_idle(records)


def test_probe_rejects_failure_or_memfabric_instead_of_waiting(probe):
    for field, value in (("failed", 1), ("memfabric_modules", ["memfabric_hybrid"])):
        records = idle()
        records["prefill"][field] = value
        with pytest.raises(RuntimeError, match="failed or loaded"):
            probe.validate_idle(records)


@pytest.mark.parametrize("broken", [None, "session", "hash", "no_fresh_transfer", "no_partial_data"])
def test_probe_closes_actual_request_and_requires_healthy_fresh_transfer(probe, tmp_path, monkeypatch, broken):
    before = idle()
    observed = copy.deepcopy(before)
    observed["decode"].update(
        prepared=5, active_requests=1, bytes=120, requests={"cancelled": {"components": 1, "required": 15}}
    )
    cancelled = copy.deepcopy(before)
    cancelled["decode"].update(prepared=5, cancelled=1)
    after = copy.deepcopy(cancelled)
    for role in after:
        after[role].update(
            complete=5,
            bytes=200,
            receipts={"new/generation": {"status": "complete", "component_hashes": {"new/generation/8/k": "digest"}}},
        )
    if broken == "session":
        after["prefill"]["session"] = "rebuilt-engine"
    elif broken == "hash":
        after["decode"]["receipts"]["new/generation"]["component_hashes"]["new/generation/8/k"] = "different"
    elif broken == "no_fresh_transfer":
        after["decode"]["complete"] = cancelled["decode"]["complete"]
    elif broken == "no_partial_data":
        observed["decode"]["bytes"] = before["decode"]["bytes"]
    records = iter((before, observed, cancelled, after))

    def wait(run, predicate, timeout):
        current = next(records)
        if not predicate(current):
            raise TimeoutError("Required lifecycle transition was not observed")
        return current

    class Connection:
        def __init__(self, *args, **kwargs):
            self.closed = self.response_closed = False
            self.status = 200

        def request(self, method, path, body, headers):
            assert json.loads(body)["stream"] is True

        def getresponse(self):
            return self

        def close(self):
            if self.response_closed:
                self.closed = True
            self.response_closed = True

    connection = Connection()
    monkeypatch.setattr(probe, "_wait_audits", wait)
    monkeypatch.setattr(probe.http.client, "HTTPConnection", lambda *args, **kwargs: connection)
    (tmp_path / "baseline-input.json").write_text(
        json.dumps({"rounds": [{"prompt_token_ids": [1, 2, 3], "output_token_ids": [4] * 16}]})
    )

    def send(url, body):
        assert connection.closed and body["stream"] is False
        assert body["max_tokens"] == 16
        return {"choices": [{"token_ids": [4] * 16}]}

    if broken:
        expected_error = TimeoutError if broken == "no_partial_data" else RuntimeError
        with pytest.raises(expected_error):
            probe.run_cancel_probe(SimpleNamespace(proxy_port=1234), tmp_path, send=send)
        assert not (tmp_path / "cancel-probe.json").exists()
    else:
        result = probe.run_cancel_probe(SimpleNamespace(proxy_port=1234), tmp_path, send=send)
        assert result["status"] == "passed" and result["recovery_component_pairs"] == 1
        assert result["bytes_received_before_disconnect"] == 20
        assert "no token-golden" in result["scope"]
    assert connection.closed
