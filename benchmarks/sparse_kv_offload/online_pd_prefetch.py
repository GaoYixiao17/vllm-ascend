# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Acceptance-only host launch and rank-complete device prefetch evidence."""

import json
from functools import wraps
from pathlib import Path

from online_pd_audit import install_runner_observer
from online_pd_topology import (
    collect_tp_execution_evidence,
    collect_tp_native_replay_evidence,
    validate_worker_ranks,
)

OBSERVER = "online_pd_prefetch.completed_launches.v1"
PIPELINE_METHODS = {
    "hidden_state": ("start", "submit_transfer", "consume"),
    "indexshare": ("submit_group", "consume"),
}


def _record(manager, event, context):
    counters = getattr(manager, "_benchmark_prefetch_launches", None)
    if counters is None:
        counters = {"eager": {}, "capture": {}}
        manager._benchmark_prefetch_launches = counters
    phase = "capture" if context.capturing else "eager"
    counters[phase][event] = counters[phase].get(event, 0) + 1


def _observe_pipeline(cls, purpose, method, forward_context):
    original = getattr(cls, method)

    @wraps(original)
    def observed(self, layer_name, *args, **kwargs):
        context = forward_context()
        target = self.pairs.get(layer_name) if purpose == "hidden_state" and method != "consume" else layer_name
        pending = self.pending.get(target)
        result = original(self, layer_name, *args, **kwargs)
        if method == "start":
            prediction = self.pending.get(target)
            completed = pending is None and prediction is not None and prediction.plan is not None
        elif method == "submit_transfer":
            completed = pending is not None and pending.plan is not None
        elif method == "submit_group":
            completed = result is not None
        else:
            completed = pending is not None and (
                pending.plan is not None if purpose == "hidden_state" else all(value is not None for value in pending)
            )
        if completed:
            _record(self.manager, f"{purpose}.{method}", context)
        return result

    setattr(cls, method, observed)


def _observe_reconcile(cls, reconcile_phase, forward_context):
    original = cls._build_npu_lookup_plan

    @wraps(original)
    def build(self, *args, **kwargs):
        phase = kwargs.get("lookup_phase", args[6] if len(args) > 6 else None)
        context = forward_context()
        result = original(self, *args, **kwargs)
        if phase == reconcile_phase:
            _record(self, "hidden_state.reconcile", context)
        return result

    cls._build_npu_lookup_plan = build


def install_prefetch_audit():
    """Install only in generated acceptance bootstraps; no device readback."""

    def observe(runner_cls):
        # Worker-only imports: preparing launches and validating evidence stays
        # CPU-only. Production modules and methods retain their data paths.
        from vllm.forward_context import get_forward_context

        from vllm_ascend.distributed.kv_transfer.sparse_kv_offload import dsa_plan_backend, dsa_prefetch

        for purpose, cls in (
            ("hidden_state", dsa_prefetch.DsaHiddenStatePrefetch),
            ("indexshare", dsa_prefetch.DsaIndexSharePrefetch),
        ):
            for method in PIPELINE_METHODS[purpose]:
                _observe_pipeline(cls, purpose, method, get_forward_context)
        _observe_reconcile(dsa_plan_backend.DsaPlanBackend, dsa_plan_backend.DSA_LOOKUP_RECONCILE, get_forward_context)

    install_runner_observer(observe)


def snapshot_prefetch(manager):
    """Report actual worker configuration, observed launches and drained state."""
    config = manager.sparse_kv_offload_config
    pipelines = {purpose: getattr(manager, f"{purpose}_prefetch", None) for purpose in PIPELINE_METHODS}
    launches = {"eager": {}, "capture": {}}
    for owner in (manager, getattr(manager, "plan_backend", None)):
        for phase, values in getattr(owner, "_benchmark_prefetch_launches", {}).items():
            for name, count in values.items():
                launches[phase][name] = launches[phase].get(name, 0) + count
    return {
        "observer": OBSERVER,
        "config": {
            "hidden_state": config.enable_prefetch_with_hidden_states,
            "indexshare": config.prefetch_indexshare_kv,
            "prefetch_top_k": config.prefetch_top_k,
        },
        "initialized": {purpose: pipeline is not None for purpose, pipeline in pipelines.items()},
        "pending": {
            purpose: len(pipeline.pending) if pipeline is not None else 0 for purpose, pipeline in pipelines.items()
        },
        "launches": launches,
    }


def _positive(values, names, message):
    if any(type(values.get(name)) is not int or values[name] <= 0 for name in names):
        raise RuntimeError(message)


def validate_rank_prefetch(options, audits, topology):
    """No rank may borrow another rank's configuration or descriptor evidence."""
    validate_worker_ranks(audits["decode"], topology, "decode")
    enabled = {
        "hidden_state": getattr(options, "hidden_state_prefetch", False),
        "indexshare": getattr(options, "indexshare_prefetch", False),
    }
    expected = {**enabled, "prefetch_top_k": getattr(options, "prefetch_top_k", 2048)}
    records = []
    for audit in audits["decode"]:
        observed = audit.get("prefetch_audit", {})
        actual_config = observed.get("config", {})
        if (
            observed.get("observer") != OBSERVER
            or actual_config != expected
            or any(type(actual_config.get(name)) is not bool for name in enabled)
            or type(actual_config.get("prefetch_top_k")) is not int
        ):
            raise RuntimeError("Every Decode rank must report its actual matching prefetch configuration")
        stats = audit.get("kvio_get_stats", {})
        _positive(
            stats,
            ("demand_gather_calls", "demand_get_descriptors"),
            "Every Decode rank requires actual demand Gather/fallback descriptor evidence",
        )
        phase = "eager" if options.decode_eager else "capture"
        launches = observed.get("launches", {}).get(phase, {})
        for purpose, active in enabled.items():
            if observed.get("initialized", {}).get(purpose) is not active:
                raise RuntimeError("Actual prefetch instances do not match the selected pipelines")
            pending = observed.get("pending", {}).get(purpose)
            if type(pending) is not int or pending != 0:
                raise RuntimeError("Every Decode rank must drain pending prefetch state")
            names = tuple(f"{purpose}_{field}" for field in ("gather_calls", "get_descriptors"))
            if active:
                _positive(stats, names, f"Every Decode rank requires actual {purpose} device descriptor evidence")
                methods = [f"{purpose}.{method}" for method in PIPELINE_METHODS[purpose]]
                if purpose == "hidden_state":
                    methods.append("hidden_state.reconcile")
                _positive(launches, methods, f"Every Decode rank requires actual {purpose} {phase} launches")
            elif any(type(stats.get(name)) is not int or stats[name] != 0 for name in names):
                raise RuntimeError(f"Disabled {purpose} must have zero actual device calls and descriptors")
        records.append(
            {key: audit[key] for key in ("data_parallel_rank", "tensor_parallel_rank")}
            | {"prefetch_audit": observed, "device_counters": stats}
        )
    return records


def collect_formal_prefetch(options, topology, run, rounds):
    """Tie replay-updated device deltas to each exact formal request/rank."""
    expected = [row["response_id"] + "-0" for row in rounds]
    enabled = {
        "hidden_state": getattr(options, "hidden_state_prefetch", False),
        "indexshare": getattr(options, "indexshare_prefetch", False),
    }
    fields = [f"{purpose}_{field}" for purpose in ("demand", *enabled) for field in ("gather_calls", "get_descriptors")]
    records = []
    for path in sorted((Path(run) / "decode").glob("tp-forwards-dp*-tp*.jsonl")):
        rows = [json.loads(line) for line in path.read_text().splitlines() if line]
        if not rows:
            continue
        totals = {request: dict.fromkeys(fields, 0) for request in expected}
        identity = {
            key: rows[0][key]
            for key in ("data_parallel_rank", "tensor_parallel_rank", "data_parallel_size", "tensor_parallel_size")
        }
        for row in rows:
            matched = set(expected).intersection(row["request_ids"])
            if not matched:
                continue
            if not isinstance(row["request_ids"], list) or len(row["request_ids"]) != 1:
                raise RuntimeError("BS1 formal prefetch work requires exactly one actual request per forward")
            if (
                any(row.get(key) != value for key, value in identity.items())
                or row.get("model_forward_completed") is not True
            ):
                raise RuntimeError(
                    "Formal prefetch deltas require successful forwards with stable actual rank identities"
                )
            before, after = row.get("prefetch_device_before", {}), row.get("prefetch_device_after", {})
            if any(
                type(record.get(name)) is not int or record[name] < 0 for record in (before, after) for name in fields
            ):
                raise RuntimeError("Every formal forward requires actual before/after prefetch device counters")
            delta = {name: after[name] - before[name] for name in fields}
            if any(value < 0 for value in delta.values()):
                raise RuntimeError("Formal prefetch device counters must be monotonic")
            if not options.decode_eager and not row.get("native_graph_replays"):
                continue  # An eager/capture-only forward cannot qualify FULL work.
            for request in matched:
                for name, value in delta.items():
                    totals[request][name] += value
        for counters in totals.values():
            for purpose, active in {"demand": True, **enabled}.items():
                names = [f"{purpose}_{field}" for field in ("gather_calls", "get_descriptors")]
                if active:
                    _positive(
                        counters,
                        names,
                        f"Every formal request/rank requires actual {purpose} device counter increments",
                    )
                elif any(counters[name] for name in names):
                    raise RuntimeError(f"Disabled {purpose} changed device counters during a formal request")
        records.append({**identity, "requests": totals})
    validate_worker_ranks(records, topology, "decode")
    return {
        "formal_request_ids": expected,
        "decode": records,
        "scope": "before/after device counter increments around successful formal forwards; "
        "FULL contributions require actual native replay in the same forward",
    }


def collect_prefetch_execution(options, audits, topology, run, rounds):
    records = validate_rank_prefetch(options, audits, topology)
    forwards = collect_tp_execution_evidence(run, topology, rounds)
    replay = None if options.decode_eager else collect_tp_native_replay_evidence(run, topology, rounds)
    formal = collect_formal_prefetch(options, topology, run, rounds)
    return {
        "observer": OBSERVER,
        "decode": records,
        "formal_device_work": formal,
        "execution": forwards,
        "native_replay": replay,
        "scope": "successful eager/capture host launches; replay-updated device counters; "
        "FULL requires native replay for every formal request/rank; no per-replay host-call claim",
    }
