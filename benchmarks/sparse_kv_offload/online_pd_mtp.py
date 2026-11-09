# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Observe real synchronous MTP sampling and isolate formal-request acceptance."""

import json
import math
import time
import urllib.request
from functools import wraps
from pathlib import Path

from online_pd_audit import formal_request_ids, install_runner_observer
from online_pd_topology import expected_ranks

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
        parallel = self.vllm_config.parallel_config
        rank = parallel.data_parallel_rank
        tp_size = getattr(parallel, "tensor_parallel_size", 1)
        tp_rank = getattr(self, "tp_rank", 0 if tp_size == 1 else None)
        forward_step = getattr(self, "_benchmark_last_forward_step", step if tp_size == 1 else None)
        if type(tp_rank) is not int or not 0 <= tp_rank < tp_size or type(forward_step) is not int:
            raise RuntimeError("MTP sampling requires actual TP rank and completed forward identity")
        records = []
        for identifier, tokens in zip(result.req_ids, result.sampled_token_ids):
            proposed = drafts.get(identifier, [])
            if not isinstance(tokens, list):
                raise RuntimeError("MTP observer must not transfer device samples to CPU")
            records.append(
                {
                    "rank": rank,
                    "data_parallel_rank": rank,
                    "data_parallel_size": getattr(parallel, "data_parallel_size", 1),
                    "tensor_parallel_rank": tp_rank,
                    "tensor_parallel_size": tp_size,
                    "forward_step": forward_step,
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
        filename = f"mtp-sampling-dp{rank}.jsonl" if tp_size == 1 else f"mtp-sampling-dp{rank}-tp{tp_rank}.jsonl"
        with (destination / filename).open("a") as stream:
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


def validate_mtp_acceptance(evidence, rounds, *, topology=None):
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
            or type(row.get("accepted_draft_tokens")) is not int
            or row["accepted_draft_tokens"] != actual
            or tokens[:actual] != proposed[:actual]
        ):
            raise ValueError("MTP accepted tokens must be the scheduled draft prefix, excluding one bonus")
        steps.add(key)
        seen.add(identifier)
        accepted += actual
        drafted += sum(token != INVALID_DRAFT_TOKEN_ID for token in proposed)
    delta = evidence.get("metrics_delta", {})
    if any(
        type(delta.get(name)) not in (int, float)
        or not math.isfinite(delta[name])
        or delta[name] < 0
        or int(delta[name]) != delta[name]
        for name in METRICS
    ):
        raise ValueError("MTP metrics must be finite nonnegative integer counters, excluding booleans")
    if (
        seen != set(expected)
        or accepted <= 0
        or drafted <= 0
        or delta.get(ACCEPTED) != accepted
        or delta.get(DRAFT_TOKENS, 0) <= 0
        or delta.get(DRAFTS, 0) <= 0
        or delta.get(DECODE_REQUESTS) != len(expected)
        or type(evidence.get("accepted_draft_tokens")) is not int
        or evidence["accepted_draft_tokens"] != accepted
    ):
        raise ValueError("Formal MTP acceptance must be positive and match isolated actual metrics")
    if topology is not None and topology["tensor_parallel_size"] > 1:
        _validate_rank_sampling(evidence, rounds, topology)
    return evidence


def _validate_rank_sampling(evidence, rounds, topology):
    if (
        evidence.get("parallel_topology") != topology
        or type(evidence.get("canonical_tensor_parallel_rank")) is not int
        or evidence["canonical_tensor_parallel_rank"] != 0
    ):
        raise ValueError("Multi-TP sampling must identify the actual topology and canonical sampler")
    rows, forward_rows = evidence.get("rank_sampling_rows", []), evidence.get("sampling_forward_rows", [])
    ranks = expected_ranks(topology, "decode")
    grouped = {rank: [] for rank in ranks}
    expected = formal_request_ids(rounds)
    forwards = {}
    for row in forward_rows:
        key = (row.get("data_parallel_rank"), row.get("tensor_parallel_rank"), row.get("step"))
        if (
            key in forwards
            or any(type(value) is not int for value in key)
            or key[:2] not in ranks
            or row.get("model_forward_completed") is not True
            or key[2] < 0
        ):
            raise ValueError("Sampling requires unique actual completed forward steps")
        forwards[key] = row
    seen = set()
    for row in rows:
        rank = (row.get("data_parallel_rank"), row.get("tensor_parallel_rank"))
        if any(type(value) is not int for value in rank) or rank not in grouped:
            raise ValueError("Unexpected MTP sampling rank")
        if (
            any(
                type(row.get(name)) is not int
                for name in ("tensor_parallel_size", "data_parallel_size", "rank", "step")
            )
            or row["step"] < 0
            or row.get("tensor_parallel_size") != topology["tensor_parallel_size"]
            or row.get("data_parallel_size") != topology["decode_data_parallel_size"]
            or row.get("rank") != rank[0]
        ):
            raise ValueError("Every MTP sampling row requires matching actual DP/TP identity")
        key = (*rank, row.get("forward_step"))
        forward = forwards.get(key, {})
        sample_key = (*key, row.get("external_request_id"))
        if (
            type(key[2]) is not int
            or key[2] < 0
            or sample_key in seen
            or row.get("external_request_id") not in expected
            or row["external_request_id"] not in forward.get("request_ids", [])
            or any(forward.get(name) != row.get(name) for name in ("tensor_parallel_size", "data_parallel_size"))
        ):
            raise ValueError("Every sample must join its actual completed request/rank forward exactly once")
        seen.add(sample_key)
        grouped[rank].append(row)
    if any(not rows for rows in grouped.values()):
        raise ValueError("Every Decode TP rank requires actual formal CPU sampling observations")
    canonical = [row for row in rows if row["tensor_parallel_rank"] == 0]
    if canonical != evidence.get("sampling_rows"):
        raise ValueError("Metrics must count canonical logical samples once, never multiply by TP")
    fields = (
        "scheduled_draft_ids",
        "sampled_token_ids",
        "scheduled_draft_count",
        "sampled_width_including_bonus",
        "accepted_draft_tokens",
    )
    for (dp, tp), values in grouped.items():
        validate_mtp_acceptance({**evidence, "sampling_rows": values}, rounds)
        for child in expected:
            reference = [
                tuple(row.get(field) for field in fields)
                for row in grouped[(dp, 0)]
                if row["external_request_id"] == child
            ]
            actual = [
                tuple(row.get(field) for field in fields) for row in values if row["external_request_id"] == child
            ]
            if not reference or actual != reference:
                raise ValueError("Every TP sampling replica must agree on each child's actual draft/sample sequence")
    accepted_by_group = {}
    groups = {f"{row['response_id']}-{row['choice_index']}": row.get("group", 0) for row in rounds}
    for row in canonical:
        group = str(groups[row["external_request_id"]])
        accepted_by_group[group] = accepted_by_group.get(group, 0) + row["accepted_draft_tokens"]
    if (
        any(value <= 0 for value in accepted_by_group.values())
        or evidence.get("accepted_per_group") != accepted_by_group
    ):
        raise ValueError("Every formal MTP batch group requires natural positive acceptance")


def finish_mtp_acceptance(options, run, rounds, before, *, metrics_reader=fetch_mtp_metrics, topology=None):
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
    rank_rows = rows
    multi_tp = topology is not None and topology["tensor_parallel_size"] > 1
    if multi_tp:
        rows = [row for row in rows if row.get("tensor_parallel_rank") == 0]
    evidence = {
        "formal_request_ids": identifiers,
        "sampling_rows": rows,
        "accepted_draft_tokens": sum(row.get("accepted_draft_tokens", 0) for row in rows),
        "metrics_delta": delta,
        "scope": "formal request CPU sampling and isolated metrics; bonus, warmup and cancel/recovery excluded",
    }
    if multi_tp:
        forwards = [
            json.loads(line)
            for path in sorted((run / "decode").glob("tp-forwards-dp*-tp*.jsonl"))
            for line in path.read_text().splitlines()
            if line
        ]
        groups = {f"{row['response_id']}-{row['choice_index']}": row.get("group", 0) for row in rounds}
        accepted_by_group = {}
        for row in rows:
            group = str(groups[row["external_request_id"]])
            accepted_by_group[group] = accepted_by_group.get(group, 0) + row["accepted_draft_tokens"]
        evidence.update(
            parallel_topology=topology,
            canonical_tensor_parallel_rank=0,
            rank_sampling_rows=rank_rows,
            sampling_forward_rows=forwards,
            accepted_per_group=accepted_by_group,
        )
    (run / "mtp-acceptance.json").write_text(json.dumps(evidence, indent=2) + "\n")
    return validate_mtp_acceptance(evidence, rounds, topology=topology)
