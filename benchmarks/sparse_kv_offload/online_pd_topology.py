# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Rank-complete benchmark evidence for symmetric tensor-parallel P/D."""

import json
from contextvars import ContextVar
from functools import wraps
from pathlib import Path

from online_pd_audit import formal_request_ids, install_runner_observer

NATIVE_REPLAY_OBSERVER = "vllm_ascend.compilation.updatable_graph.UpdatableGraph.replay"


def expected_ranks(topology, role):
    return {
        (dp, tp)
        for dp in range(topology[f"{role}_data_parallel_size"])
        for tp in range(topology["tensor_parallel_size"])
    }


def validate_worker_ranks(records, topology, role):
    identities = []
    for record in records:
        identity = (record.get("data_parallel_rank"), record.get("tensor_parallel_rank"))
        if (
            any(type(value) is not int for value in identity)
            or record.get("tensor_parallel_size") != topology["tensor_parallel_size"]
            or record.get("data_parallel_size") != topology[f"{role}_data_parallel_size"]
        ):
            raise RuntimeError(f"{role} worker audit lacks matching DP/TP rank identity")
        identities.append(identity)
    if len(set(identities)) != len(identities) or set(identities) != expected_ranks(topology, role):
        raise RuntimeError(f"{role} requires exactly one audit for every DP/TP rank")


def validate_shared_store_identity(records, topology):
    """Compare physical backing, without equating process-local virtual addresses."""
    validate_worker_ranks(records, topology, "decode")
    groups = {}
    for record in records:
        remote = record.get("storage_identity", {})
        if remote.get("backend") == "urma":
            digests = (remote.get("endpoint_sha256"), remote.get("layout_sha256"))
            if (
                type(remote.get("bytes")) is not int
                or remote["bytes"] <= 0
                or any(
                    not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value)
                    for value in digests
                )
            ):
                raise RuntimeError("Every Decode TP rank requires its actual remote storage identity")
            physical = {key: remote[key] for key in ("backend", "bytes", "endpoint_sha256", "layout_sha256")}
        else:
            identity = record.get("shared_store_identity", {})
            if (
                type(identity.get("st_dev")) is not int
                or identity["st_dev"] < 0
                or any(
                    type(identity.get(name)) is not int or identity[name] <= 0
                    for name in ("st_ino", "size", "device_address", "host_address")
                )
            ):
                raise RuntimeError("Every Decode TP rank requires its actual mapped shared-store identity")
            physical = {name: identity[name] for name in ("st_dev", "st_ino", "size")}
        dp = record["data_parallel_rank"]
        if dp in groups and groups[dp] != physical:
            raise RuntimeError("Decode TP ranks do not share the same physical cold segment")
        groups[dp] = physical
    return {f"dp{dp}": identity for dp, identity in sorted(groups.items())}


def _observe_native_replay(graph_cls, active_forward, forward_context):
    original = graph_cls.replay

    @wraps(original)
    def replay(graph, *args, **kwargs):
        events = active_forward.get()
        context = forward_context() if events is not None else None
        full = context is not None and getattr(context.cudagraph_runtime_mode, "name", None) == "FULL"
        capturing = getattr(context, "capturing", False)
        result = original(graph, *args, **kwargs)
        if events is not None and full and capturing is False:
            events.append(
                {
                    "observer": NATIVE_REPLAY_OBSERVER,
                    "graph_id": id(graph),
                    "runtime_mode": "FULL",
                    "capturing": False,
                    "native_replay_completed": True,
                }
            )
        return result

    graph_cls.replay = replay


def _observe_tp_forward(cls, destination, *, graph_cls=None, forward_context=None, prefetch_stats=None):
    """Observe actual completed forwards on every rank, without device readback."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    original = cls.execute_model
    active_forward = ContextVar("kvio_benchmark_tp_forward", default=None)
    if graph_cls is not None:
        _observe_native_replay(graph_cls, active_forward, forward_context)

    @wraps(original)
    def execute(self, scheduler_output, *args, **kwargs):
        # Explicitly enabled functional acceptance only. Keep readbacks outside
        # model execution/capture; the performance controller never enables it.
        before = prefetch_stats(self) if prefetch_stats is not None else None
        events = []
        step = getattr(self, "_benchmark_tp_forward_step", 0)
        self._benchmark_active_forward_step = step
        token = active_forward.set(events)
        try:
            result = original(self, scheduler_output, *args, **kwargs)
        finally:
            active_forward.reset(token)
            del self._benchmark_active_forward_step
        if self.execute_model_state is None or scheduler_output.total_num_scheduled_tokens <= 0:
            return result
        parallel = self.vllm_config.parallel_config
        actual = set(self.input_batch.req_ids)
        identifiers = [key for key, value in scheduler_output.num_scheduled_tokens.items() if value > 0]
        if not set(identifiers).issubset(actual):
            raise RuntimeError("TP forward audit cannot map scheduled requests to actual runner input")
        self._benchmark_tp_forward_step = step + 1
        self._benchmark_last_forward_step = step
        dp, tp = parallel.data_parallel_rank, self.tp_rank
        record = {
            "step": step,
            "data_parallel_rank": dp,
            "tensor_parallel_rank": tp,
            "tensor_parallel_size": parallel.tensor_parallel_size,
            "data_parallel_size": parallel.data_parallel_size,
            "model_forward_completed": True,
            "request_ids": [identifier[:-9] for identifier in identifiers],
        }
        if graph_cls is not None:
            record["native_graph_replays"] = events
        if prefetch_stats is not None:
            record["prefetch_device_before"] = before
            record["prefetch_device_after"] = prefetch_stats(self)
        with (destination / f"tp-forwards-dp{dp}-tp{tp}.jsonl").open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        return result

    cls.execute_model = execute


def install_tp_execution_audit(directory, *, native_replay=False, prefetch=False):
    destination = Path(directory)

    def observe(cls):
        snapshots = None
        if prefetch:
            from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager import (
                get_sparse_kv_offload_manager,
            )

            def snapshots(runner):
                return get_sparse_kv_offload_manager().native_storage.stats

        if native_replay:
            # Lazy worker-only imports; the CLI and CPU evidence validators do
            # not load torch/NPU or alter production model-runner source.
            from vllm.forward_context import get_forward_context

            from vllm_ascend.compilation.updatable_graph import UpdatableGraph

            _observe_tp_forward(
                cls,
                destination,
                graph_cls=UpdatableGraph,
                forward_context=get_forward_context,
                prefetch_stats=snapshots,
            )
        else:
            _observe_tp_forward(cls, destination, prefetch_stats=snapshots)

    install_runner_observer(observe)


def collect_tp_execution_evidence(run, topology, rounds):
    identities = formal_request_ids(rounds)
    evidence = {"formal_request_ids": identities, "roles": {}}
    for role in ("prefill", "decode"):
        grouped = {}
        for path in sorted((Path(run) / role).glob("tp-forwards-dp*-tp*.jsonl")):
            rows = [json.loads(line) for line in path.read_text().splitlines() if line]
            if not rows:
                continue
            identity = (rows[0]["data_parallel_rank"], rows[0]["tensor_parallel_rank"])
            if identity in grouped or any(
                (row.get("data_parallel_rank"), row.get("tensor_parallel_rank")) != identity
                or row.get("model_forward_completed") is not True
                for row in rows
            ):
                raise ValueError("Invalid or duplicate TP forward audit identities")
            grouped[identity] = {
                **{
                    key: rows[0][key]
                    for key in (
                        "data_parallel_rank",
                        "tensor_parallel_rank",
                        "tensor_parallel_size",
                        "data_parallel_size",
                    )
                },
                "request_ids": sorted({identifier for row in rows for identifier in row["request_ids"]}),
                "completed_forward_steps": len(rows),
            }
        evidence["roles"][role] = [grouped[key] for key in sorted(grouped)]
    validate_tp_execution_evidence(evidence, topology, rounds)
    return evidence


def validate_tp_execution_evidence(evidence, topology, rounds):
    """Require both P and D TP ranks to execute every exact formal request."""
    expected = formal_request_ids(rounds)
    if not isinstance(evidence, dict) or evidence.get("formal_request_ids") != expected:
        raise ValueError("TP baseline requires actual formal request execution evidence")
    for role in ("prefill", "decode"):
        records = evidence.get("roles", {}).get(role, [])
        try:
            validate_worker_ranks(records, topology, role)
        except RuntimeError as error:
            raise ValueError(str(error)) from error
        for record in records:
            if record.get("completed_forward_steps", 0) <= 0 or not set(expected).issubset(
                record.get("request_ids", [])
            ):
                raise ValueError("Every TP rank must execute every formal request on both P and D")


def collect_tp_native_replay_evidence(run, topology, rounds):
    """Require native replay inside each formal request's completed D forward."""
    forwards = collect_tp_execution_evidence(run, topology, rounds)
    formal = forwards["formal_request_ids"]
    records = []
    for path in sorted((Path(run) / "decode").glob("tp-forwards-dp*-tp*.jsonl")):
        rows = [json.loads(line) for line in path.read_text().splitlines() if line]
        if not rows:
            continue
        record = {
            key: rows[0][key]
            for key in ("data_parallel_rank", "tensor_parallel_rank", "tensor_parallel_size", "data_parallel_size")
        }
        requests, graph_ids, calls = set(), set(), 0
        for row in rows:
            matched = set(formal).intersection(row["request_ids"])
            if not matched:
                continue
            events = row.get("native_graph_replays", [])
            if not isinstance(events, list):
                raise ValueError("Native replay evidence requires actual graph replay events")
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
                    raise ValueError("Capture, eager or incomplete calls are not native FULL replay evidence")
                graph_ids.add(event["graph_id"])
            if events:
                requests.update(matched)
                calls += len(events)
        records.append(
            {**record, "request_ids": sorted(requests), "native_replay_calls": calls, "graph_ids": sorted(graph_ids)}
        )
    evidence = {"observer": NATIVE_REPLAY_OBSERVER, "formal_request_ids": formal, "decode": records}
    validate_tp_native_replay_evidence(evidence, topology, rounds)
    return evidence


def validate_tp_native_replay_evidence(evidence, topology, rounds):
    """Reject global log labels, capture-only runs and missing per-rank requests."""
    expected = formal_request_ids(rounds)
    if (
        not isinstance(evidence, dict)
        or evidence.get("observer") != NATIVE_REPLAY_OBSERVER
        or evidence.get("formal_request_ids") != expected
    ):
        raise ValueError("TP FULL requires native graph replay evidence for its exact formal requests")
    records = evidence.get("decode", [])
    try:
        validate_worker_ranks(records, topology, "decode")
    except RuntimeError as error:
        raise ValueError(str(error)) from error
    for record in records:
        graph_ids = record.get("graph_ids")
        calls = record.get("native_replay_calls")
        if (
            type(calls) is not int
            or calls <= 0
            or not isinstance(graph_ids, list)
            or not graph_ids
            or any(type(value) is not int or value <= 0 for value in graph_ids)
            or not set(expected).issubset(record.get("request_ids", []))
        ):
            raise ValueError("Every Decode TP rank must actually replay FULL graphs for every formal request")
