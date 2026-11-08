# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Strict child-request and local runner evidence for online device batches."""

import json
from functools import wraps
from pathlib import Path

from online_pd_audit import install_runner_observer


def request_groups(plan):
    groups = []
    for number, request in enumerate(plan["requests"]):
        if not groups or groups[-1][0][1]["group"] != request["group"]:
            groups.append([])
        groups[-1].append((number, request))
    return groups


def batch_choices(response, count):
    """Require exactly one indexed completion for each child in input order."""
    choices = response.get("choices")
    identifier = response.get("id")
    if not isinstance(identifier, str) or not identifier.startswith("cmpl-"):
        raise ValueError("Device batch requires the actual completion response ID")
    if not isinstance(choices, list) or len(choices) != count:
        raise ValueError("Device batch requires one complete response per child")
    indexed = {}
    for choice in choices:
        index = choice.get("index")
        if type(index) is not int or not 0 <= index < count or index in indexed:
            raise ValueError("Batch choice indices must be unique and cover the exact input order")
        indexed[index] = choice
    return [indexed[index] for index in range(count)]


def batch_submission(group, response):
    batch_choices(response, len(group))
    return {
        "group": group[0][1]["group"],
        "round_indices": [number for number, _ in group],
        "request_ids": [request["request_id"] for _, request in group],
        "response_id": response["id"],
        "external_request_ids": [f"{response['id']}-{index}" for index in range(len(group))],
    }


def _external_id(identifier):
    # The production protocol removes vLLM's nine-character EngineCore suffix.
    return identifier[:-9] if len(identifier) > 9 else identifier


def _observe_runner(cls, destination):
    """Record actual local request membership only after a completed forward."""
    original = cls.execute_model

    @wraps(original)
    def execute(self, scheduler_output, *args, **kwargs):
        result = original(self, scheduler_output, *args, **kwargs)
        state = getattr(self, "execute_model_state", None)
        scheduled = {key: int(value) for key, value in scheduler_output.num_scheduled_tokens.items() if value > 0}
        if state is None or not scheduled:
            return result  # Empty connector polling is not a model forward.
        actual = list(self.input_batch.req_ids)
        if not actual or not all(identifier in actual for identifier in scheduled):
            raise RuntimeError("Batch audit cannot map scheduled requests to the actual runner input")
        decoded = []
        computed = {}
        for identifier in scheduled:
            request = self.requests[identifier]
            count = int(request.num_computed_tokens)
            prompt_length = len(request.prompt_token_ids)
            computed[_external_id(identifier)] = {"computed": count, "prompt": prompt_length}
            if count >= prompt_length:
                decoded.append(_external_id(identifier))
        step = getattr(self, "_benchmark_batch_step", 0)
        self._benchmark_batch_step = step + 1
        rank = self.vllm_config.parallel_config.data_parallel_rank
        record = {
            "rank": rank,
            "step": step,
            "model_forward_completed": True,
            "scheduled_tokens": {_external_id(key): value for key, value in scheduled.items()},
            "input_request_ids": [_external_id(key) for key in actual],
            "decode_request_ids": decoded,
            "computed_tokens": computed,
            "total_scheduled_tokens": int(scheduler_output.total_num_scheduled_tokens),
        }
        with (destination / f"batch-steps-dp{rank}.jsonl").open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        return result

    cls.execute_model = execute


def install_device_batch_audit(directory):
    """Observe completed local forwards without changing model or scheduling."""
    destination = Path(directory)
    install_runner_observer(lambda cls: _observe_runner(cls, destination))


def read_batch_steps(directory):
    return [
        json.loads(line)
        for path in sorted(Path(directory).glob("batch-steps-dp*.jsonl"))
        for line in path.read_text().splitlines()
        if line
    ]


def validate_device_batch_evidence(plan, evidence):
    """Require every multi-child group in one actual local decode forward."""
    groups = request_groups(plan)
    if not isinstance(evidence, list) or len(evidence) != len(groups):
        raise ValueError("Every HTTP prompt batch requires exact child and runner evidence")
    for group, record in zip(groups, evidence):
        expected = {
            "group": group[0][1]["group"],
            "round_indices": [number for number, _ in group],
            "request_ids": [request["request_id"] for _, request in group],
        }
        if any(record.get(key) != value for key, value in expected.items()):
            raise ValueError("Device batch evidence does not match exact request identity and order")
        identifier = record.get("response_id")
        if not isinstance(identifier, str) or not identifier.startswith("cmpl-"):
            raise ValueError("Device batch evidence requires an actual completion response ID")
        children = [f"{identifier}-{index}" for index in range(len(group))]
        if record.get("external_request_ids") != children:
            raise ValueError("Device batch evidence must map every exact response child")
        step = record.get("runner_step", {})
        scheduled = step.get("scheduled_tokens", {})
        if (
            step.get("model_forward_completed") is not True
            or type(step.get("rank")) is not int
            or type(step.get("step")) is not int
            or step["step"] < 0
            or not all(type(scheduled.get(child)) is int and scheduled[child] > 0 for child in children)
            or set(scheduled) != set(children)
            or not set(children).issubset(step.get("decode_request_ids", []))
            or set(children) != set(step.get("input_request_ids", []))
            or step.get("total_scheduled_tokens") != sum(scheduled.values())
        ):
            raise ValueError("Batch requires all exact children in one completed local decode forward")
        for child, (_, request) in zip(children, group):
            counts = step.get("computed_tokens", {}).get(child, {})
            if (
                type(counts.get("computed")) is not int
                or type(counts.get("prompt")) is not int
                or counts["prompt"] != request["prompt_tokens"]
                or counts["computed"] < counts["prompt"]
            ):
                raise ValueError("A simultaneous prefill or unfinished KV load is not decode batching")


def attach_batch_steps(plan, submissions, steps):
    result = []
    for record in submissions:
        children = set(record["external_request_ids"])
        step = next(
            (step for step in steps if children.issubset(step.get("decode_request_ids", []))),
            None,
        )
        if step is None:
            raise RuntimeError("No actual same-step decode forward contains every child of the HTTP batch")
        result.append({**record, "runner_step": step})
    validate_device_batch_evidence(plan, result)
    return result
