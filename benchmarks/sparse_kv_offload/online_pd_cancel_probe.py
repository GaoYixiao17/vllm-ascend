# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Actual HTTP disconnect and recovery probe, separate from token-golden runs."""

import http.client
import json
import time
from pathlib import Path

_POLL_SECONDS = 0.01
_RECOVERY_OUTPUT_LIMIT = 128


def _audits(run):
    result = {}
    for role in ("prefill", "decode"):
        paths = list((run / role).glob("worker-dp*.json"))
        if len(paths) != 1:
            raise ValueError("Cancellation probe requires exactly one worker per role")
        result[role] = json.loads(paths[0].read_text())
    return result


def _wait_audits(run, predicate, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            records = _audits(run)
            if predicate(records):
                return records
        except (FileNotFoundError, json.JSONDecodeError):
            pass  # Worker audit replacement can be observed between writes.
        time.sleep(_POLL_SECONDS)
    raise TimeoutError("Cancellation probe did not observe the required lifecycle transition")


def validate_idle(records):
    for role, record in records.items():
        if record.get("failed", 0) or record.get("memfabric_modules"):
            raise RuntimeError(f"Cancellation probe {role} failed or loaded MemFabric")
        fields = (
            ("active_requests", "owned_blocks")
            if role == "decode"
            else ("active_requests", "sessions", "progress_entries", "cancelled_requests")
        )
        if any(record.get(field) != 0 for field in fields):
            return False
    return True


def run_cancel_probe(options, run, *, send, timeout=90):
    """Cancel during KV loading, then verify a healthy request on the same engines.

    Formal exact-token comparisons finish before this diagnostic begins. The
    recovery request is checked for full length, real payload hashes, resource
    release and stable sessions; it is not labeled a token-golden comparison.
    """
    run = Path(run)
    before = _wait_audits(run, validate_idle, timeout)
    baseline = json.loads((run / "baseline-input.json").read_text())
    tokens = baseline["rounds"][-1]["prompt_token_ids"]
    output_tokens = min(_RECOVERY_OUTPUT_LIMIT, len(baseline["rounds"][-1]["output_token_ids"]))
    body = {
        "model": "kvio-online",
        "prompt": tokens,
        "max_tokens": output_tokens,
        "temperature": 0,
        "ignore_eos": True,
        "return_token_ids": True,
        "stream": True,
    }
    connection = http.client.HTTPConnection("127.0.0.1", options.proxy_port, timeout=timeout)
    response = None
    try:
        connection.request("POST", "/v1/completions", json.dumps(body), {"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Cancellation stream returned HTTP {response.status}")

        def receiving(records):
            record = records["decode"]
            return (
                record["prepared"] > before["decode"]["prepared"]
                and record["bytes"] > before["decode"]["bytes"]
                and any(state["components"] < state["required"] for state in record.get("requests", {}).values())
            )

        observed = _wait_audits(run, receiving, timeout)
    finally:
        if response is not None:
            response.close()
        connection.close()

    def cancelled_and_idle(records):
        return records["decode"]["cancelled"] > before["decode"]["cancelled"] and validate_idle(records)

    cancelled = _wait_audits(run, cancelled_and_idle, timeout)
    for role in before:
        if before[role]["session"] != cancelled[role]["session"]:
            raise RuntimeError("Cancellation recovery restarted an engine")
    recovery_body = {**body, "stream": False}
    recovery = send(f"http://127.0.0.1:{options.proxy_port}/v1/completions", recovery_body)
    (run / "cancel-recovery-response.json").write_text(json.dumps(recovery, indent=2) + "\n")
    generated = recovery["choices"][0]["token_ids"]
    if len(generated) != output_tokens:
        raise RuntimeError("Cancellation recovery did not return the exact output length")
    after = _wait_audits(run, validate_idle, timeout)
    hashes = {}
    for role, record in after.items():
        if record["session"] != before[role]["session"]:
            raise RuntimeError("Recovery used a rebuilt engine")
        if record["complete"] <= cancelled[role]["complete"] or record["bytes"] <= cancelled[role]["bytes"]:
            raise RuntimeError("Recovery did not complete a fresh online transfer")
        receipts = record.get("receipts", {})
        new = {key: receipt for key, receipt in receipts.items() if key not in cancelled[role].get("receipts", {})}
        hashes[role] = {
            key: digest
            for receipt in new.values()
            if receipt["status"] == "complete"
            for key, digest in receipt["component_hashes"].items()
        }
    if not hashes["prefill"] or hashes["prefill"] != hashes["decode"]:
        raise RuntimeError("Recovery component send/readback hashes differ or are missing")
    result = {
        "status": "passed",
        "scope": "HTTP cancellation/recovery; no token-golden comparison",
        "cancelled_during_kv_load": True,
        "bytes_received_before_disconnect": observed["decode"]["bytes"] - before["decode"]["bytes"],
        "recovery_output_tokens": len(generated),
        "recovery_component_pairs": len(hashes["decode"]),
        "sessions_unchanged": True,
        "resources_released": True,
        "before": before,
        "cancelled": cancelled,
        "after": after,
    }
    (run / "cancel-probe.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
