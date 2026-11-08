# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Observe real synchronous MTP sampling and isolate formal-request acceptance."""

import json
import time
import urllib.request
from functools import wraps
from pathlib import Path

from online_pd_audit import install_runner_observer

DRAFTS = "vllm:spec_decode_num_drafts_total"
DRAFT_TOKENS = "vllm:spec_decode_num_draft_tokens_total"
ACCEPTED = "vllm:spec_decode_num_accepted_tokens_total"
DECODE_REQUESTS = "vllm:request_decode_time_seconds_count"
METRICS = (DRAFTS, DRAFT_TOKENS, ACCEPTED, DECODE_REQUESTS)
INVALID_DRAFT_TOKEN_ID = -1


def _observe_sampling(cls, destination):
    """Preserve sampling results while recording existing CPU lists by request."""
    original = cls.sample_tokens

    @wraps(original)
    def sample(self, *args, **kwargs):
        state = self.execute_model_state
        if state is None:
            return original(self, *args, **kwargs)
        if self.use_async_scheduling:
            raise RuntimeError("MTP acceptance observer requires synchronous sampling")
        drafts = {key: list(value) for key, value in state.scheduler_output.scheduled_spec_decode_tokens.items()}
        result = original(self, *args, **kwargs)
        if result is None or not hasattr(result, "sampled_token_ids"):
            return result
        if not isinstance(result.sampled_token_ids, list) or len(result.sampled_token_ids) != len(result.req_ids):
            raise RuntimeError("MTP observer requires already-materialized CPU sampled lists")
        step = getattr(self, "_benchmark_mtp_step", 0)
        self._benchmark_mtp_step = step + 1
        rank = self.vllm_config.parallel_config.data_parallel_rank
        records = []
        for identifier, tokens in zip(result.req_ids, result.sampled_token_ids):
            proposed = drafts.get(identifier, [])
            if not isinstance(tokens, list):
                raise RuntimeError("MTP observer must not transfer device samples to CPU")
            records.append(
                {
                    "rank": rank,
                    "step": step,
                    "internal_request_id": identifier,
                    "external_request_id": identifier[:-9] if len(identifier) > 9 else identifier,
                    "scheduled_draft_count": len(proposed),
                    "scheduled_draft_ids": proposed,
                    "sampled_width_including_bonus": len(tokens),
                    "sampled_token_ids": tokens,
                    "accepted_draft_tokens": max(len(tokens) - 1, 0),
                }
            )
        with (destination / f"mtp-sampling-dp{rank}.jsonl").open("a") as stream:
            for record in records:
                stream.write(json.dumps(record) + "\n")
        return result

    cls.sample_tokens = sample


def install_mtp_sampling_audit(directory):
    """Record existing CPU output lists without modifying proposals or sampling."""
    destination = Path(directory)
    install_runner_observer(lambda cls: _observe_sampling(cls, destination))


def fetch_mtp_metrics(port, destination):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=10) as response:
        raw = response.read().decode()
    Path(destination).write_text(raw)
    totals = {}
    for line in raw.splitlines():
        name = line.split("{", 1)[0].split(" ", 1)[0]
        if name in METRICS:
            totals[name] = totals.get(name, 0.0) + float(line.rsplit(" ", 1)[1])
    if set(totals) != set(METRICS):
        raise RuntimeError("MTP acceptance requires actual draft, accepted and completed-decode metrics")
    return totals


def formal_request_ids(rounds):
    identifiers = []
    for record in rounds:
        parent, choice = record.get("response_id"), record.get("choice_index")
        if not isinstance(parent, str) or not parent.startswith("cmpl-") or type(choice) is not int or choice < 0:
            raise ValueError("MTP acceptance requires each actual response ID and exact child choice index")
        identifiers.append(f"{parent}-{choice}")
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Formal MTP request identities must be unique")
    return identifiers


def validate_mtp_acceptance(evidence, rounds):
    """Cross-check real draft-prefix acceptance, excluding bonus and other requests."""
    expected = formal_request_ids(rounds)
    if not isinstance(evidence, dict) or evidence.get("formal_request_ids") != expected:
        raise ValueError("MTP evidence must identify precisely the formal completion children")
    rows = evidence.get("sampling_rows", [])
    if not isinstance(rows, list) or not rows:
        raise ValueError("MTP acceptance requires actual CPU sampling observations")
    accepted, drafted, seen, steps = 0, 0, set(), set()
    for row in rows:
        identifier = row.get("external_request_id")
        key = (row.get("rank"), row.get("step"), identifier)
        internal = row.get("internal_request_id")
        if (
            identifier not in expected
            or key in steps
            or type(key[0]) is not int
            or type(key[1]) is not int
            or key[1] < 0
            or not isinstance(internal, str)
            or internal[:-9] != identifier
        ):
            raise ValueError("MTP observations contain duplicate, unrelated or unmapped request steps")
        proposed, tokens = row.get("scheduled_draft_ids"), row.get("sampled_token_ids")
        if not isinstance(proposed, list) or not isinstance(tokens, list):
            raise ValueError("MTP acceptance requires explicit CPU draft and sampled token lists")
        if any(type(token) is not int or token < INVALID_DRAFT_TOKEN_ID for token in proposed) or any(
            type(token) is not int or token < 0 for token in tokens
        ):
            raise ValueError("Invalid MTP draft or sampled token IDs")
        width, count = row.get("sampled_width_including_bonus"), row.get("scheduled_draft_count")
        actual = max(len(tokens) - 1, 0)
        if (
            type(width) is not int
            or type(count) is not int
            or width != len(tokens)
            or count != len(proposed)
            or actual > count
            or row.get("accepted_draft_tokens") != actual
            or tokens[:actual] != proposed[:actual]
        ):
            raise ValueError("MTP accepted tokens must be the scheduled draft prefix, excluding one bonus")
        steps.add(key)
        seen.add(identifier)
        accepted += actual
        drafted += sum(token != INVALID_DRAFT_TOKEN_ID for token in proposed)
    delta = evidence.get("metrics_delta", {})
    if (
        seen != set(expected)
        or accepted <= 0
        or drafted <= 0
        or delta.get(ACCEPTED) != accepted
        or delta.get(DRAFT_TOKENS, 0) <= 0
        or delta.get(DRAFTS, 0) <= 0
        or delta.get(DECODE_REQUESTS) != len(expected)
        or evidence.get("accepted_draft_tokens") != accepted
    ):
        raise ValueError("Formal MTP acceptance must be positive and match isolated actual metrics")
    return evidence


def finish_mtp_acceptance(options, run, rounds, before, *, metrics_reader=fetch_mtp_metrics):
    """Close the formal metrics window before cancellation or recovery probes."""
    deadline = time.monotonic() + 15
    while True:
        after = metrics_reader(options.decode_port, run / "mtp-metrics-after.prom")
        delta = {name: after[name] - before[name] for name in METRICS}
        if delta[DECODE_REQUESTS] >= len(rounds):
            break
        if time.monotonic() >= deadline:
            raise TimeoutError("MTP metrics did not cover every completed formal request")
        time.sleep(0.05)
    identifiers = formal_request_ids(rounds)
    rows = [
        json.loads(line)
        for path in sorted((run / "decode").glob("mtp-sampling-dp*.jsonl"))
        for line in path.read_text().splitlines()
        if line
    ]
    rows = [row for row in rows if row.get("external_request_id") in identifiers]
    evidence = {
        "formal_request_ids": identifiers,
        "sampling_rows": rows,
        "accepted_draft_tokens": sum(row.get("accepted_draft_tokens", 0) for row in rows),
        "metrics_delta": delta,
        "scope": "formal request CPU sampling and isolated metrics; bonus, warmup and cancel/recovery excluded",
    }
    (run / "mtp-acceptance.json").write_text(json.dumps(evidence, indent=2) + "\n")
    return validate_mtp_acceptance(evidence, rounds)
