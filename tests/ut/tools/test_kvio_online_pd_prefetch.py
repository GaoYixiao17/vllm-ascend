# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""CPU acceptance gates for per-rank prefetch launch and transfer evidence."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def observer(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "benchmarks/sparse_kv_offload"))
    import online_pd_prefetch

    return online_pd_prefetch


def evidence_fixture(observer, tp, hidden, indexshare, eager):
    options = SimpleNamespace(
        hidden_state_prefetch=hidden, indexshare_prefetch=indexshare, prefetch_top_k=256, decode_eager=eager
    )
    topology = {"tensor_parallel_size": tp, "prefill_data_parallel_size": 1, "decode_data_parallel_size": 1}
    phase = "eager" if eager else "capture"
    enabled = {"hidden_state": hidden, "indexshare": indexshare}
    audits = []
    for rank in range(tp):
        calls = {
            f"{purpose}.{method}": 3
            for purpose, active in enabled.items()
            if active
            for method in observer.PIPELINE_METHODS[purpose]
        }
        if hidden:
            calls["hidden_state.reconcile"] = 3
        stats = {
            f"{purpose}_{field}": (5 if active else 0)
            for purpose, active in {"demand": True, **enabled}.items()
            for field in ("gather_calls", "get_descriptors")
        }
        audits.append(
            {
                "data_parallel_rank": 0,
                "tensor_parallel_rank": rank,
                "tensor_parallel_size": tp,
                "data_parallel_size": 1,
                "kvio_get_stats": stats,
                "prefetch_audit": {
                    "observer": observer.OBSERVER,
                    "config": {**enabled, "prefetch_top_k": 256},
                    "initialized": dict(enabled),
                    "pending": {name: 0 for name in enabled},
                    "launches": {phase: calls},
                },
            }
        )
    return options, topology, {"decode": audits}


@pytest.mark.parametrize("tp", [2, 4, 8])
@pytest.mark.parametrize("hidden,indexshare", [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize("eager", [True, False])
def test_all_selected_pipelines_require_each_actual_rank(observer, tp, hidden, indexshare, eager):
    options, topology, audits = evidence_fixture(observer, tp, hidden, indexshare, eager)
    records = observer.validate_rank_prefetch(options, audits, topology)
    assert len(records) == tp
    assert {record["tensor_parallel_rank"] for record in records} == set(range(tp))


@pytest.mark.parametrize("eager", [True, False])
@pytest.mark.parametrize(
    "failure",
    [
        "missing-rank",
        "duplicate-rank",
        "config",
        "topk",
        "instance",
        "pending",
        "demand",
        "hidden-descriptor",
        "indexshare-call",
        "reconcile",
        "capture-only",
        "flag-only",
        "boolean-counter",
    ],
)
def test_healthy_rank_cannot_mask_another_ranks_missing_work(observer, eager, failure):
    options, topology, audits = evidence_fixture(observer, 2, True, True, eager)
    audit = audits["decode"][1]
    observation = audit["prefetch_audit"]
    phase = "eager" if eager else "capture"
    if failure == "missing-rank":
        audits["decode"].pop()
    elif failure == "duplicate-rank":
        audit["tensor_parallel_rank"] = 0
    elif failure == "config":
        observation["config"]["hidden_state"] = False
    elif failure == "topk":
        observation["config"]["prefetch_top_k"] = 2048
    elif failure == "instance":
        observation["initialized"]["hidden_state"] = False
    elif failure == "pending":
        observation["pending"]["indexshare"] = 1
    elif failure == "demand":
        audit["kvio_get_stats"]["demand_get_descriptors"] = 0
    elif failure == "hidden-descriptor":
        audit["kvio_get_stats"]["hidden_state_get_descriptors"] = 0
    elif failure == "indexshare-call":
        observation["launches"][phase]["indexshare.consume"] = 0
    elif failure == "reconcile":
        observation["launches"][phase].pop("hidden_state.reconcile")
    elif failure == "capture-only":
        observation["launches"] = {"capture" if eager else "eager": observation["launches"][phase]}
    elif failure == "flag-only":
        observation["launches"] = {}
    else:
        audit["kvio_get_stats"]["hidden_state_gather_calls"] = True
    with pytest.raises(RuntimeError):
        observer.validate_rank_prefetch(options, audits, topology)


@pytest.mark.parametrize("purpose", ["hidden_state", "indexshare"])
def test_disabled_pipeline_cannot_submit_calls_or_descriptors(observer, purpose):
    options, topology, audits = evidence_fixture(observer, 2, purpose != "hidden_state", purpose != "indexshare", True)
    audits["decode"][1]["kvio_get_stats"][f"{purpose}_gather_calls"] = 1
    with pytest.raises(RuntimeError, match="Disabled"):
        observer.validate_rank_prefetch(options, audits, topology)


def test_completed_launch_observation_keeps_result_and_ignores_noop_or_failure(observer):
    context = SimpleNamespace(capturing=False)
    manager = SimpleNamespace()

    class Pipeline:
        def __init__(self):
            self.manager, self.pending, self.pairs = manager, {}, {"source": "target"}

        def start(self, layer_name, hidden):
            if hidden == "fail":
                raise ValueError("CPU simulated production failure")
            if layer_name in self.pairs:
                self.pending["target"] = SimpleNamespace(plan=object())
            return hidden

        def consume(self, layer_name, plan):
            self.pending.pop(layer_name, None)
            return plan

    observer._observe_pipeline(Pipeline, "hidden_state", "start", lambda: context)
    observer._observe_pipeline(Pipeline, "hidden_state", "consume", lambda: context)
    pipeline = Pipeline()
    assert pipeline.start("unmapped", 4) == 4
    assert not hasattr(manager, "_benchmark_prefetch_launches")
    with pytest.raises(ValueError, match="production failure"):
        pipeline.start("source", "fail")
    assert not hasattr(manager, "_benchmark_prefetch_launches")
    assert pipeline.start("source", 9) == 9
    assert pipeline.consume("target", "same-result") == "same-result"
    pipeline.consume("target", None)
    assert manager._benchmark_prefetch_launches == {
        "eager": {"hidden_state.start": 1, "hidden_state.consume": 1},
        "capture": {},
    }
    context.capturing = True
    pipeline.start("source", 8)
    assert manager._benchmark_prefetch_launches["capture"] == {"hidden_state.start": 1}


def test_reconcile_observes_actual_phase_without_replacing_plan_or_counting_failure(observer):
    context = SimpleNamespace(capturing=True)

    class Backend:
        def _build_npu_lookup_plan(self, *args, **kwargs):
            if kwargs.get("fail"):
                raise ValueError("CPU simulated lookup failure")
            return "original-plan"

    observer._observe_reconcile(Backend, 2, lambda: context)
    backend = Backend()
    assert backend._build_npu_lookup_plan(*range(6), 0) == "original-plan"
    assert not hasattr(backend, "_benchmark_prefetch_launches")
    assert backend._build_npu_lookup_plan(*range(6), 2) == "original-plan"
    assert backend._build_npu_lookup_plan(lookup_phase=2) == "original-plan"
    with pytest.raises(ValueError):
        backend._build_npu_lookup_plan(lookup_phase=2, fail=True)
    assert backend._benchmark_prefetch_launches == {"eager": {}, "capture": {"hidden_state.reconcile": 2}}


def test_worker_snapshot_merges_instance_launches_and_backend_reconcile_without_device_reads(observer):
    manager = SimpleNamespace(
        sparse_kv_offload_config=SimpleNamespace(
            enable_prefetch_with_hidden_states=True, prefetch_indexshare_kv=False, prefetch_top_k=256
        ),
        hidden_state_prefetch=SimpleNamespace(pending={}),
        indexshare_prefetch=None,
        _benchmark_prefetch_launches={"eager": {"hidden_state.start": 3}},
        plan_backend=SimpleNamespace(_benchmark_prefetch_launches={"eager": {"hidden_state.reconcile": 3}}),
    )
    result = observer.snapshot_prefetch(manager)
    assert result["launches"]["eager"] == {"hidden_state.start": 3, "hidden_state.reconcile": 3}
    assert result["initialized"] == {"hidden_state": True, "indexshare": False}
    assert result["pending"] == {"hidden_state": 0, "indexshare": 0}
    json.dumps(result)
    result["launches"]["eager"]["hidden_state.start"] += 1
    assert manager._benchmark_prefetch_launches["eager"]["hidden_state.start"] == 3


@pytest.mark.parametrize("eager", [True, False])
def test_formal_execution_and_native_replay_are_required_in_addition_to_prefetch_counters(observer, monkeypatch, eager):
    options, topology, audits = evidence_fixture(observer, 2, True, True, eager)
    calls = []
    rounds = [{"response_id": "cmpl-real", "choice_index": 0}]

    def forwards(*args):
        assert args == ("run", topology, rounds)
        calls.append("forwards")
        return {"formal_request_ids": ["cmpl-real-0"]}

    def replay(*args):
        assert args == ("run", topology, rounds)
        calls.append("native")
        raise ValueError("CPU missing actual per-rank formal native replay")

    monkeypatch.setattr(observer, "collect_formal_prefetch", lambda *args: {"formal": "verified"})
    monkeypatch.setattr(observer, "collect_tp_execution_evidence", forwards)
    monkeypatch.setattr(observer, "collect_tp_native_replay_evidence", replay)
    if eager:
        result = observer.collect_prefetch_execution(options, audits, topology, "run", rounds)
        assert result["native_replay"] is None and calls == ["forwards"]
    else:
        with pytest.raises(ValueError, match="actual per-rank formal native replay"):
            observer.collect_prefetch_execution(options, audits, topology, "run", rounds)
        assert calls == ["forwards", "native"]


@pytest.mark.parametrize("eager", [True, False])
@pytest.mark.parametrize("hidden,indexshare", [(True, False), (False, True), (True, True)])
def test_formal_counter_deltas_require_each_request_and_rank(observer, tmp_path, eager, hidden, indexshare):
    options, topology, _ = evidence_fixture(observer, 2, hidden, indexshare, eager)
    rounds = [{"response_id": f"cmpl-p{i}", "choice_index": 0} for i in range(2)]
    write_formal_device_fixture(tmp_path, topology, rounds, hidden, indexshare, eager)
    evidence = observer.collect_formal_prefetch(options, topology, tmp_path, rounds)
    assert evidence["formal_request_ids"] == ["cmpl-p0-0", "cmpl-p1-0"]
    assert len(evidence["decode"]) == 2
    for rank in evidence["decode"]:
        assert set(rank["requests"]) == {"cmpl-p0-0", "cmpl-p1-0"}
        assert rank["requests"]["cmpl-p1-0"]["demand_get_descriptors"] == 2


def write_formal_device_fixture(path, topology, rounds, hidden, indexshare, eager):
    destination = path / "decode"
    destination.mkdir()
    enabled = {"demand": True, "hidden_state": hidden, "indexshare": indexshare}
    for rank in range(topology["tensor_parallel_size"]):
        rows = []
        for number, request in enumerate(rounds):
            before = {
                f"{purpose}_{field}": 100 + number * 2 if active else 0
                for purpose, active in enabled.items()
                for field in ("gather_calls", "get_descriptors")
            }
            # Use explicit purpose construction so underscores in hidden_state
            # cannot be confused with the gather/descriptor field suffix.
            after = {
                f"{purpose}_{field}": before[f"{purpose}_{field}"] + 2 if active else 0
                for purpose, active in enabled.items()
                for field in ("gather_calls", "get_descriptors")
            }
            rows.append(
                {
                    "data_parallel_rank": 0,
                    "tensor_parallel_rank": rank,
                    "data_parallel_size": 1,
                    "tensor_parallel_size": topology["tensor_parallel_size"],
                    "model_forward_completed": True,
                    "request_ids": [request["response_id"] + "-0"],
                    "prefetch_device_before": before,
                    "prefetch_device_after": after,
                    "native_graph_replays": [{"completed": True}] if not eager else [],
                }
            )
        (destination / f"tp-forwards-dp0-tp{rank}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.mark.parametrize(
    "failure",
    [
        "warmup-only",
        "later-request",
        "missing-before",
        "negative",
        "boolean",
        "no-native",
        "failed-forward",
        "wrong-rank",
        "disabled-call",
        "multi-request",
    ],
)
def test_warmup_or_other_request_work_cannot_qualify_formal_prefetch(observer, tmp_path, failure):
    options, topology, _ = evidence_fixture(observer, 2, True, False, False)
    rounds = [{"response_id": f"cmpl-p{i}", "choice_index": 0} for i in range(2)]
    write_formal_device_fixture(tmp_path, topology, rounds, True, False, False)
    path = tmp_path / "decode/tp-forwards-dp0-tp1.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    row = rows[1]
    if failure == "warmup-only":
        for entry in rows:
            entry["prefetch_device_after"] = dict(entry["prefetch_device_before"])
    elif failure == "later-request":
        row["prefetch_device_after"]["hidden_state_get_descriptors"] = row["prefetch_device_before"][
            "hidden_state_get_descriptors"
        ]
    elif failure == "missing-before":
        row.pop("prefetch_device_before")
    elif failure == "negative":
        row["prefetch_device_after"]["hidden_state_get_descriptors"] = 0
    elif failure == "boolean":
        row["prefetch_device_before"]["hidden_state_gather_calls"] = True
    elif failure == "no-native":
        row["native_graph_replays"] = []
    elif failure == "failed-forward":
        row["model_forward_completed"] = False
    elif failure == "wrong-rank":
        row["tensor_parallel_rank"] = 0
    elif failure == "multi-request":
        row["request_ids"].append("cmpl-p0-0")
    else:
        row["prefetch_device_after"]["indexshare_gather_calls"] = 1
    path.write_text("".join(json.dumps(entry) + "\n" for entry in rows))
    with pytest.raises(RuntimeError):
        observer.collect_formal_prefetch(options, topology, tmp_path, rounds)


def test_optional_forward_probe_reads_only_at_model_boundaries_and_preserves_result(observer, tmp_path):
    from online_pd_topology import _observe_tp_forward

    calls, total = [], {"count": 0}
    expected_result = object()

    class Runner:
        def execute_model(self, schedule):
            calls.append("model")
            total["count"] += 3
            self.execute_model_state = object()
            return expected_result

    def snapshot(worker):
        calls.append("snapshot")
        return {"hidden_state_get_descriptors": total["count"]}

    _observe_tp_forward(Runner, tmp_path, prefetch_stats=snapshot)
    runner = Runner()
    runner.tp_rank = 1
    runner.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_rank=0, data_parallel_size=1, tensor_parallel_size=2)
    )
    identifier = "cmpl-real-0-12345678"
    runner.input_batch = SimpleNamespace(req_ids=[identifier])
    schedule = SimpleNamespace(total_num_scheduled_tokens=1, num_scheduled_tokens={identifier: 1})
    assert runner.execute_model(schedule) is expected_result
    assert calls == ["snapshot", "model", "snapshot"]
    record = json.loads((tmp_path / "tp-forwards-dp0-tp1.jsonl").read_text())
    assert record["request_ids"] == ["cmpl-real-0"]
    assert record["prefetch_device_before"]["hidden_state_get_descriptors"] == 0
    assert record["prefetch_device_after"]["hidden_state_get_descriptors"] == 3


def test_bootstrap_installs_real_prefetch_and_lookup_method_observers_without_cpu_npu_imports(observer, monkeypatch):
    import sys
    from types import ModuleType

    callbacks = []
    monkeypatch.setattr(observer, "install_runner_observer", callbacks.append)
    context = ModuleType("vllm.forward_context")
    context.get_forward_context = lambda: SimpleNamespace(capturing=False)
    monkeypatch.setitem(sys.modules, context.__name__, context)
    package = ModuleType("vllm_ascend.distributed.kv_transfer.sparse_kv_offload")

    class Hidden:
        def start(self, *args):
            return None

        def submit_transfer(self, *args):
            return None

        def consume(self, *args):
            return None

    class IndexShare:
        def submit_group(self, *args):
            return None

        def consume(self, *args):
            return None

    class Plan:
        def _build_npu_lookup_plan(self, *args):
            return "unchanged"

    originals = [
        Hidden.start,
        Hidden.submit_transfer,
        Hidden.consume,
        IndexShare.submit_group,
        IndexShare.consume,
        Plan._build_npu_lookup_plan,
    ]
    package.dsa_prefetch = SimpleNamespace(DsaHiddenStatePrefetch=Hidden, DsaIndexSharePrefetch=IndexShare)
    package.dsa_plan_backend = SimpleNamespace(DsaPlanBackend=Plan, DSA_LOOKUP_RECONCILE=2)
    monkeypatch.setitem(sys.modules, package.__name__, package)
    observer.install_prefetch_audit()
    assert len(callbacks) == 1
    callbacks[0](object)
    methods = [
        Hidden.start,
        Hidden.submit_transfer,
        Hidden.consume,
        IndexShare.submit_group,
        IndexShare.consume,
        Plan._build_npu_lookup_plan,
    ]
    assert all(method.__wrapped__ is original for method, original in zip(methods, originals))


def test_disabled_optional_forward_probe_does_not_read_device_counters(observer, tmp_path):
    from online_pd_topology import _observe_tp_forward

    class Runner:
        def execute_model(self, schedule):
            self.execute_model_state = object()
            return "original"

    _observe_tp_forward(Runner, tmp_path)
    runner = Runner()
    runner.tp_rank = 0
    runner.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_rank=0, data_parallel_size=1, tensor_parallel_size=2)
    )
    identifier = "cmpl-real-0-12345678"
    runner.input_batch = SimpleNamespace(req_ids=[identifier])
    schedule = SimpleNamespace(total_num_scheduled_tokens=1, num_scheduled_tokens={identifier: 1})
    assert runner.execute_model(schedule) == "original"
    record = json.loads((tmp_path / "tp-forwards-dp0-tp0.jsonl").read_text())
    assert not any(name.startswith("prefetch_device") for name in record)
