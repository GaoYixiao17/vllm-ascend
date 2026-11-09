# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Strict child-request and local runner evidence for online device batches."""

import json
from functools import wraps
from pathlib import Path

from online_pd_audit import install_runner_observer
from online_pd_topology import NATIVE_REPLAY_OBSERVER, validate_worker_ranks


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
        parallel = self.vllm_config.parallel_config
        rank = parallel.data_parallel_rank
        tp_size = getattr(parallel, "tensor_parallel_size", 1)
        tp_rank = getattr(self, "tp_rank", 0 if tp_size == 1 else None)
        if type(tp_rank) is not int or not 0 <= tp_rank < tp_size:
            raise RuntimeError("Batch observation requires the actual TP rank")
        record = {
            "data_parallel_rank": rank,
            "data_parallel_size": getattr(parallel, "data_parallel_size", 1),
            "tensor_parallel_rank": tp_rank,
            "tensor_parallel_size": tp_size,
            "forward_step": getattr(self, "_benchmark_active_forward_step", step),
            "rank": rank,
            "step": step,
            "model_forward_completed": True,
            "scheduled_tokens": {_external_id(key): value for key, value in scheduled.items()},
            "input_request_ids": [_external_id(key) for key in actual],
            "decode_request_ids": decoded,
            "computed_tokens": computed,
            "total_scheduled_tokens": int(scheduler_output.total_num_scheduled_tokens),
        }
        filename = f"batch-steps-dp{rank}.jsonl" if tp_size == 1 else f"batch-steps-dp{rank}-tp{tp_rank}.jsonl"
        with (destination / filename).open("a") as stream:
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


def _validate_batch_step(step, children, group):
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


def _validate_replays(events):
    if not isinstance(events, list) or not events:
        raise ValueError("Every FULL batch rank needs native replay in the same completed decode step")
    for event in events:
        if (
            not isinstance(event, dict)
            or event.get("observer") != NATIVE_REPLAY_OBSERVER
            or event.get("runtime_mode") != "FULL"
            or event.get("capturing") is not False
            or event.get("native_replay_completed") is not True
            or type(event.get("graph_id")) is not int
            or event["graph_id"] <= 0
        ):
            raise ValueError("Capture or incomplete calls cannot qualify FULL batch replay")


def validate_device_batch_evidence(plan, evidence, *, topology=None, decode_eager=None):
    """Require actual same-step children independently on every expected TP rank."""
    groups = request_groups(plan)
    if not isinstance(evidence, list) or len(evidence) != len(groups):
        raise ValueError("Every HTTP prompt batch requires exact child and runner evidence")
    multi_tp = topology is not None and topology["tensor_parallel_size"] > 1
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
        steps = record.get("rank_steps", []) if multi_tp else [record.get("runner_step", {})]
        if multi_tp:
            try:
                validate_worker_ranks(steps, topology, "decode")
            except RuntimeError as error:
                raise ValueError(str(error)) from error
            if type(record.get("decode_eager")) is not bool or (
                decode_eager is not None and record["decode_eager"] is not decode_eager
            ):
                raise ValueError("Batch evidence must preserve the actual Decode execution mode")
        for step in steps:
            _validate_batch_step(step, children, group)
            if multi_tp:
                if (
                    type(step.get("forward_step")) is not int
                    or step["forward_step"] < 0
                    or set(step.get("forward_request_ids", [])) != set(children)
                ):
                    raise ValueError("Batch rank evidence must join the exact completed TP forward")
                if record["decode_eager"] and step.get("native_graph_replays"):
                    raise ValueError("Eager batch evidence must not claim native FULL replay")
                if not record["decode_eager"]:
                    _validate_replays(step.get("native_graph_replays"))


def validate_batch_round_mapping(plan, evidence, rounds):
    """Join each reference/formal round to its actual HTTP response child."""
    groups = request_groups(plan)
    if len(evidence) != len(groups) or len(rounds) != len(plan["requests"]):
        raise ValueError("Batch child mapping requires every complete group and round")
    for group, batch in zip(groups, evidence):
        for ordinal, (number, request) in enumerate(group):
            row = rounds[number]
            if (
                row.get("response_id") != batch.get("response_id")
                or type(row.get("choice_index")) is not int
                or row["choice_index"] != ordinal
            ):
                raise ValueError("Round identity must match its exact HTTP batch response child")


def _rank_batch_steps(group, record, steps, topology, run, decode_eager):
    if run is None or type(decode_eager) is not bool:
        raise ValueError("TP device batch requires actual forward logs and Decode mode")
    children = record["external_request_ids"]
    forwards = {}
    for path in sorted((Path(run) / "decode").glob("tp-forwards-dp*-tp*.jsonl")):
        for line in path.read_text().splitlines():
            if not line:
                continue
            row = json.loads(line)
            key = (row.get("data_parallel_rank"), row.get("tensor_parallel_rank"), row.get("step"))
            if key in forwards:
                raise ValueError("Duplicate actual TP forward step identity")
            forwards[key] = row
    result = {}
    for step in steps:
        if set(step.get("decode_request_ids", [])) != set(children):
            continue
        try:
            _validate_batch_step(step, children, group)
        except ValueError:
            continue
        key = (step.get("data_parallel_rank"), step.get("tensor_parallel_rank"), step.get("forward_step"))
        forward = forwards.get(key, {})
        if forward.get("model_forward_completed") is not True or set(forward.get("request_ids", [])) != set(children):
            continue
        if any(forward.get(name) != step.get(name) for name in ("data_parallel_size", "tensor_parallel_size")):
            continue
        events = forward.get("native_graph_replays", [])
        if not decode_eager:
            try:
                _validate_replays(events)
            except ValueError:
                continue
        result.setdefault(
            key[:2], {**step, "forward_request_ids": forward["request_ids"], "native_graph_replays": events}
        )
    return [result[key] for key in sorted(result)]


def attach_batch_steps(plan, submissions, steps, *, topology=None, run=None, decode_eager=None):
    result = []
    multi_tp = topology is not None and topology["tensor_parallel_size"] > 1
    for group, record in zip(request_groups(plan), submissions):
        if multi_tp:
            rank_steps = _rank_batch_steps(group, record, steps, topology, run, decode_eager)
            result.append({**record, "rank_steps": rank_steps, "decode_eager": decode_eager})
        else:
            children = set(record["external_request_ids"])
            step = next((step for step in steps if children.issubset(step.get("decode_request_ids", []))), None)
            if step is None:
                raise RuntimeError("No actual same-step decode forward contains every child of the HTTP batch")
            result.append({**record, "runner_step": step})
    validate_device_batch_evidence(plan, result, topology=topology, decode_eager=decode_eager)
    return result
