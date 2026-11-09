# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Batch-only device work attribution; a forward delta belongs to its whole group."""

import json
from pathlib import Path

from online_pd_batch import (
    _validate_batch_step,
    _validate_replays,
    read_batch_steps,
    request_groups,
    validate_device_batch_evidence,
)
from online_pd_prefetch import validate_rank_prefetch
from online_pd_topology import collect_tp_execution_evidence, collect_tp_native_replay_evidence, validate_worker_ranks


def _device_delta(row, fields):
    before, after = row.get("prefetch_device_before", {}), row.get("prefetch_device_after", {})
    if any(type(values.get(name)) is not int or values[name] < 0 for values in (before, after) for name in fields):
        raise RuntimeError("Every qualifying batch forward requires actual before/after device counters")
    delta = {name: after[name] - before[name] for name in fields}
    if any(value < 0 for value in delta.values()):
        raise RuntimeError("Batch device counters must be monotonic")
    return delta


def _group_rank_work(options, group, children, rank, forwards, steps, fields):
    total = dict.fromkeys(fields, 0)
    qualifying = []
    for row in forwards:
        identity = (row.get("data_parallel_rank"), row.get("tensor_parallel_rank"))
        if identity != rank or set(row.get("request_ids", [])) != set(children):
            continue
        key = (*rank, row.get("step"))
        step = steps.get(key)
        if step is None or row.get("model_forward_completed") is not True:
            continue
        if row.get("tensor_parallel_size") != options.tensor_parallel_size or row.get("data_parallel_size") != 1:
            raise RuntimeError("Batch device work requires the actual matching rank topology")
        try:
            _validate_batch_step(step, children, group)
        except ValueError:
            continue
        if not options.decode_eager:
            try:
                _validate_replays(row.get("native_graph_replays"))
            except ValueError:
                continue
        delta = _device_delta(row, fields)
        for name, value in delta.items():
            total[name] += value
        qualifying.append(row["step"])
    for purpose, active in {
        "demand": True,
        "hidden_state": options.hidden_state_prefetch,
        "indexshare": options.indexshare_prefetch,
    }.items():
        names = [f"{purpose}_{field}" for field in ("gather_calls", "get_descriptors")]
        if active and any(total[name] <= 0 for name in names):
            raise RuntimeError(f"Every formal batch/rank requires actual {purpose} device increments")
        if not active and any(total[name] for name in names):
            raise RuntimeError(f"Disabled {purpose} changed counters in a formal batch")
    return {
        "data_parallel_rank": rank[0],
        "tensor_parallel_rank": rank[1],
        "data_parallel_size": 1,
        "tensor_parallel_size": options.tensor_parallel_size,
        "completed_forward_steps": qualifying,
        "batch_device_counters": total,
    }


def collect_batch_prefetch_execution(options, audits, topology, run, rounds, plan):
    rank_audits = validate_rank_prefetch(options, audits, topology)
    batch_evidence = json.loads((Path(run) / "device-batch-evidence.json").read_text())
    validate_device_batch_evidence(plan, batch_evidence, topology=topology, decode_eager=options.decode_eager)
    steps = {}
    for row in read_batch_steps(Path(run) / "decode"):
        key = (row.get("data_parallel_rank"), row.get("tensor_parallel_rank"), row.get("forward_step"))
        if key in steps:
            raise ValueError("Duplicate actual batch forward/rank identity")
        steps[key] = row
    forwards = []
    seen = set()
    for path in sorted((Path(run) / "decode").glob("tp-forwards-dp*-tp*.jsonl")):
        for line in path.read_text().splitlines():
            if not line:
                continue
            row = json.loads(line)
            key = (row.get("data_parallel_rank"), row.get("tensor_parallel_rank"), row.get("step"))
            if key in seen:
                raise ValueError("Duplicate actual TP forward/rank identity")
            seen.add(key)
            forwards.append(row)
    fields = [
        f"{purpose}_{field}"
        for purpose in ("demand", "hidden_state", "indexshare")
        for field in ("gather_calls", "get_descriptors")
    ]
    groups = []
    for group, batch in zip(request_groups(plan), batch_evidence):
        children = batch["external_request_ids"]
        records = [
            _group_rank_work(
                options,
                group,
                children,
                (row["data_parallel_rank"], row["tensor_parallel_rank"]),
                forwards,
                steps,
                fields,
            )
            for row in rank_audits
        ]
        validate_worker_ranks(records, topology, "decode")
        groups.append({"group": batch["group"], "external_request_ids": children, "decode": records})
    execution = collect_tp_execution_evidence(run, topology, rounds)
    native = None if options.decode_eager else collect_tp_native_replay_evidence(run, topology, rounds)
    return {
        "schema_version": 1,
        "attribution": "one delta per batch forward/rank, never duplicated per child",
        "decode": rank_audits,
        "batch_device_work": groups,
        "execution": execution,
        "native_replay": native,
    }
