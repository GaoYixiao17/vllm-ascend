# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""CPU-only multi-TP MTP/batch configuration and actual-evidence regression gates."""

import copy
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

SOURCE = Path(__file__).resolve().parents[3] / "benchmarks/sparse_kv_offload"


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(SOURCE))
    names = (
        "run_online_pd",
        "run_online_pd_resident",
        "online_pd_batch",
        "online_pd_mtp",
        "online_pd_topology",
        "online_pd_batch_prefetch",
    )
    result = SimpleNamespace(**{name: importlib.import_module(name) for name in names})
    for name in names:
        assert Path(getattr(result, name).__file__).resolve().parent == SOURCE.resolve()
    return result


def options_fixture(tmp_path, modules, *, tp=2, mtp=0, batch=2, eager=True):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["GlmMoeDsaForCausalLM"],
                "num_hidden_layers": 8,
                "num_nextn_predict_layers": 1,
                "index_topk": 2048,
            }
        )
    )
    scenario = tmp_path / "scenarios.json"
    requests = [
        {
            "request_id": f"p{i}",
            "prompt_tokens": length,
            "output_tokens": 128,
            "group": 0 if batch > 1 else i,
            "prompt_token_ids": [i + 1] * length,
        }
        for i, length in enumerate((2177, 4095, 4096, 4225)[:batch])
    ]
    scenario.write_text(json.dumps({"requests": requests, "client_concurrency": 1, "max_num_seqs": batch}))
    options = modules.run_online_pd_resident.parse_arguments(
        [
            "--model",
            str(model),
            "--output",
            str(tmp_path / "run"),
            "--tensor-parallel-size",
            str(tp),
            "--request-scenarios",
            str(scenario),
            "--mtp-tokens",
            str(mtp),
            "--max-num-seqs",
            str(batch),
            "--prepare-only",
            *([] if eager else ["--decode-full"]),
        ]
    )
    options.hidden_state_prefetch, options.indexshare_prefetch, options.prefetch_top_k = False, False, 256
    return options


def native_event(modules):
    return {
        "observer": modules.online_pd_topology.NATIVE_REPLAY_OBSERVER,
        "graph_id": 77,
        "runtime_mode": "FULL",
        "capturing": False,
        "native_replay_completed": True,
    }


def write_actual_logs(modules, output, options, *, hidden=False, indexshare=False):
    online, mtp = modules.run_online_pd, modules.online_pd_mtp
    plan, topology = online.request_plan(options), online.parallel_topology(options)
    rounds, submissions = [], []
    fields = {
        f"{purpose}_{field}": 2 if active else 0
        for purpose, active in {"demand": True, "hidden_state": hidden, "indexshare": indexshare}.items()
        for field in ("gather_calls", "get_descriptors")
    }
    for group in modules.online_pd_batch.request_groups(plan):
        identifier = f"cmpl-group{group[0][1]['group']}"
        response = {"id": identifier, "choices": [{"index": index} for index in range(len(group))]}
        submissions.append(modules.online_pd_batch.batch_submission(group, response))
        for index, (number, request) in enumerate(group):
            rounds.append(
                {
                    "round": number,
                    **request,
                    "response_id": identifier,
                    "choice_index": index,
                    "output_token_ids": list(range(128)),
                }
            )
    for role in ("prefill", "decode"):
        (output / role).mkdir(parents=True, exist_ok=True)
        for rank in range(options.tensor_parallel_size):
            forward_rows, batch_rows, samples = [], [], []
            for step, (group, submission) in enumerate(zip(modules.online_pd_batch.request_groups(plan), submissions)):
                children = submission["external_request_ids"]
                identity = {
                    "data_parallel_rank": 0,
                    "tensor_parallel_rank": rank,
                    "data_parallel_size": 1,
                    "tensor_parallel_size": options.tensor_parallel_size,
                }
                forward = {
                    **identity,
                    "step": step,
                    "model_forward_completed": True,
                    "request_ids": children,
                    "native_graph_replays": [native_event(modules)]
                    if role == "decode" and not options.decode_eager
                    else [],
                    "prefetch_device_before": {key: value * step for key, value in fields.items()},
                    "prefetch_device_after": {key: value * (step + 1) for key, value in fields.items()},
                }
                forward_rows.append(forward)
                batch_rows.append(
                    {
                        **identity,
                        "rank": 0,
                        "step": step,
                        "forward_step": step,
                        "model_forward_completed": True,
                        "scheduled_tokens": {child: options.mtp_tokens + 1 for child in children},
                        "input_request_ids": children,
                        "decode_request_ids": children,
                        "computed_tokens": {
                            child: {"computed": request["prompt_tokens"], "prompt": request["prompt_tokens"]}
                            for child, (_, request) in zip(children, group)
                        },
                        "total_scheduled_tokens": len(children) * (options.mtp_tokens + 1),
                    }
                )
                for child in children:
                    samples.append(
                        {
                            **identity,
                            "rank": 0,
                            "step": step,
                            "forward_step": step,
                            "internal_request_id": child + "-12345678",
                            "external_request_id": child,
                            "scheduled_draft_count": 3,
                            "scheduled_draft_ids": [10, 11, 12],
                            "sampled_width_including_bonus": 2,
                            "sampled_token_ids": [10, 20],
                            "accepted_draft_tokens": 1,
                        }
                    )
            (output / role / f"tp-forwards-dp0-tp{rank}.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in forward_rows)
            )
            if role == "decode":
                (output / role / f"batch-steps-dp0-tp{rank}.jsonl").write_text(
                    "".join(json.dumps(row) + "\n" for row in batch_rows)
                )
                if options.mtp_tokens:
                    (output / role / f"mtp-sampling-dp0-tp{rank}.jsonl").write_text(
                        "".join(json.dumps(row) + "\n" for row in samples)
                    )
    metrics = {
        mtp.DRAFTS: len(rounds),
        mtp.DRAFT_TOKENS: 3 * len(rounds),
        mtp.ACCEPTED: len(rounds),
        mtp.DECODE_REQUESTS: len(rounds),
    }
    return plan, topology, rounds, submissions, metrics


@pytest.mark.parametrize("tp", [2, 4, 8])
@pytest.mark.parametrize("mtp,batch", [(0, 2), (3, 1), (3, 2), (3, 4)])
@pytest.mark.parametrize("eager", [True, False])
def test_multitp_prepare_minimal_stages_and_combination_capture_geometry(modules, tmp_path, tp, mtp, batch, eager):
    options = options_fixture(tmp_path, modules, tp=tp, mtp=mtp, batch=batch, eager=eager)
    output, config = modules.run_online_pd.prepare(options)
    command = config["commands"]["decode"]
    assert int(command[command.index("--max-num-batched-tokens") + 1]) == batch * (mtp + 1)
    graph = json.loads(command[command.index("--compilation-config") + 1])
    assert graph == {
        "mode": 0,
        "cudagraph_mode": "NONE" if eager else "FULL_DECODE_ONLY",
        "cudagraph_capture_sizes": [] if eager else [n * (mtp + 1) for n in range(1, batch + 1)],
    }
    bootstrap = (output / "decode/bootstrap/sitecustomize.py").read_text()
    assert ("install_device_batch_audit" in bootstrap) == (batch > 1)
    assert ("install_mtp_sampling_audit" in bootstrap) == bool(mtp)
    assert config["parallel_topology"]["tensor_parallel_size"] == tp
    assert not (output / "decode.pid").exists()


def test_multitp_mtp_cannot_pass_from_configuration_without_positive_acceptance_gate(modules, tmp_path):
    options = options_fixture(tmp_path, modules, mtp=3, batch=1)
    options.require_mtp_acceptance = False
    with pytest.raises(ValueError, match="require-mtp-acceptance"):
        modules.run_online_pd.prepare(options)


@pytest.mark.parametrize("batch", [2, 4])
@pytest.mark.parametrize("eager", [True, False])
def test_real_all_choice_mapping_same_step_batch_and_one_replay_can_cover_all_children(modules, tmp_path, batch, eager):
    options = options_fixture(tmp_path, modules, mtp=3, batch=batch, eager=eager)
    plan, topology, rounds, submissions, _ = write_actual_logs(modules, tmp_path / "logs", options)
    logs = tmp_path / "logs"
    batch_evidence = modules.online_pd_batch.attach_batch_steps(
        plan,
        submissions,
        modules.online_pd_batch.read_batch_steps(logs / "decode"),
        topology=topology,
        run=logs,
        decode_eager=eager,
    )
    assert [row["choice_index"] for row in rounds] == list(range(batch))
    assert len(batch_evidence[0]["rank_steps"]) == 2
    execution = modules.online_pd_topology.collect_tp_execution_evidence(logs, topology, rounds)
    assert execution["formal_request_ids"] == [f"cmpl-group0-{i}" for i in range(batch)]
    if not eager:
        replay = modules.online_pd_topology.collect_tp_native_replay_evidence(logs, topology, rounds)
        assert [row["native_replay_calls"] for row in replay["decode"]] == [1, 1]


@pytest.mark.parametrize("failure", ["missing-rank", "partial-child", "prefill", "wrong-step", "no-native", "capture"])
def test_rank0_or_separate_single_request_steps_cannot_qualify_tp_batch(modules, tmp_path, failure):
    options = options_fixture(tmp_path, modules, batch=2, eager=False)
    plan, topology, rounds, submissions, _ = write_actual_logs(modules, tmp_path / "logs", options)
    logs = tmp_path / "logs"
    steps = modules.online_pd_batch.read_batch_steps(logs / "decode")
    if failure == "missing-rank":
        steps.pop()
    elif failure == "partial-child":
        steps[1]["decode_request_ids"] = steps[1]["decode_request_ids"][:1]
    elif failure == "prefill":
        child = steps[1]["input_request_ids"][1]
        steps[1]["computed_tokens"][child]["computed"] -= 1
    elif failure == "wrong-step":
        steps[1]["forward_step"] = 999
    else:
        path = logs / "decode/tp-forwards-dp0-tp1.jsonl"
        row = json.loads(path.read_text())
        if failure == "no-native":
            row["native_graph_replays"] = []
        else:
            row["native_graph_replays"][0]["capturing"] = True
        path.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError):
        modules.online_pd_batch.attach_batch_steps(
            plan, submissions, steps, topology=topology, run=logs, decode_eager=False
        )


@pytest.mark.parametrize("mtp,batch", [(0, 2), (3, 1), (3, 2), (3, 4)])
@pytest.mark.parametrize("eager", [True, False])
def test_fresh_resident_collector_preserves_mode_batch_natural_acceptance_and_strict_loader(
    modules, tmp_path, monkeypatch, mtp, batch, eager
):
    reference, online = modules.run_online_pd_resident, modules.run_online_pd
    options = options_fixture(tmp_path, modules, mtp=mtp, batch=batch, eager=eager)
    output, config = reference.prepare(options)
    plan, topology, rounds, submissions, metrics = write_actual_logs(modules, output, options)
    (output / "decode.log").write_text("Replaying aclgraph\n")
    groups = iter(modules.online_pd_batch.request_groups(plan))

    def post(url, body):
        group = next(groups)
        return {
            "id": f"cmpl-group{group[0][1]['group']}",
            "choices": [{"index": i, "token_ids": list(range(128))} for i in range(len(group))],
        }

    monkeypatch.setattr(online, "post", post)
    monkeypatch.setattr(reference, "fetch_mtp_metrics", lambda *args: dict.fromkeys(metrics, 0))
    real_finish = modules.online_pd_mtp.finish_mtp_acceptance
    monkeypatch.setattr(
        reference,
        "finish_mtp_acceptance",
        lambda opts, run, records, before, **kwargs: real_finish(
            opts, run, records, before, metrics_reader=lambda *args: metrics, **kwargs
        ),
    )
    result = reference.collect(options, output, config)
    assert result["status"] == "passed"
    assert result["config"]["compilation_mode"] == 0
    assert result["config"]["prefetch_indexshare_kv"] is True
    assert result["config"]["enable_prefetch_with_hidden_states"] is True
    assert len(result["rounds"]) == batch
    options.baseline_results = output / "baseline.json"
    assert online.load_baseline(options) == result
    if mtp:
        acceptance = result["mtp_acceptance_evidence"]
        assert acceptance["accepted_draft_tokens"] == batch
        assert len(acceptance["rank_sampling_rows"]) == batch * 2
        assert acceptance["metrics_delta"][modules.online_pd_mtp.ACCEPTED] == batch


@pytest.mark.parametrize(
    "failure", ["missing-rank", "replica-tokens", "duplicate", "forward", "count-times-tp", "canonical", "zero-group"]
)
def test_mtp_natural_acceptance_requires_actual_rank_samples_and_canonical_metrics(modules, tmp_path, failure):
    options = options_fixture(tmp_path, modules, mtp=3, batch=2)
    logs = tmp_path / "logs"
    plan, topology, rounds, _, metrics = write_actual_logs(modules, logs, options)
    before = dict.fromkeys(metrics, 0)
    evidence = modules.online_pd_mtp.finish_mtp_acceptance(
        options, logs, rounds, before, metrics_reader=lambda *args: metrics, topology=topology
    )
    broken = copy.deepcopy(evidence)
    if failure == "missing-rank":
        broken["rank_sampling_rows"] = broken["rank_sampling_rows"][:2]
    elif failure == "replica-tokens":
        broken["rank_sampling_rows"][2]["sampled_token_ids"][0] += 1
    elif failure == "duplicate":
        broken["rank_sampling_rows"].append(copy.deepcopy(broken["rank_sampling_rows"][-1]))
    elif failure == "forward":
        broken["rank_sampling_rows"][2]["forward_step"] = 99
    elif failure == "count-times-tp":
        broken["sampling_rows"] = broken["rank_sampling_rows"]
        broken["accepted_draft_tokens"] *= 2
    elif failure == "canonical":
        broken["canonical_tensor_parallel_rank"] = 1
    else:
        broken["accepted_per_group"]["0"] = 0
    with pytest.raises(ValueError):
        modules.online_pd_mtp.validate_mtp_acceptance(broken, rounds, topology=topology)


def prefetch_audits(options):
    from online_pd_prefetch import OBSERVER, PIPELINE_METHODS

    enabled = {"hidden_state": options.hidden_state_prefetch, "indexshare": options.indexshare_prefetch}
    phase = "eager" if options.decode_eager else "capture"
    launches = {
        f"{purpose}.{method}": 3
        for purpose, active in enabled.items()
        if active
        for method in PIPELINE_METHODS[purpose]
    }
    if enabled["hidden_state"]:
        launches["hidden_state.reconcile"] = 3
    return {
        "decode": [
            {
                "data_parallel_rank": 0,
                "data_parallel_size": 1,
                "tensor_parallel_rank": rank,
                "tensor_parallel_size": options.tensor_parallel_size,
                "kvio_get_stats": {
                    f"{purpose}_{field}": 8 if active else 0
                    for purpose, active in {"demand": True, **enabled}.items()
                    for field in ("gather_calls", "get_descriptors")
                },
                "prefetch_audit": {
                    "observer": OBSERVER,
                    "config": {**enabled, "prefetch_top_k": 256},
                    "initialized": enabled.copy(),
                    "pending": {name: 0 for name in enabled},
                    "launches": {phase: launches.copy()},
                },
            }
            for rank in range(options.tensor_parallel_size)
        ]
    }


def batch_work_fixture(modules, tmp_path, *, batch=2, eager=True):
    options = options_fixture(tmp_path, modules, mtp=3, batch=batch, eager=eager)
    options.hidden_state_prefetch, options.indexshare_prefetch = True, True
    logs = tmp_path / "logs"
    plan, topology, rounds, submissions, _ = write_actual_logs(modules, logs, options, hidden=True, indexshare=True)
    evidence = modules.online_pd_batch.attach_batch_steps(
        plan,
        submissions,
        modules.online_pd_batch.read_batch_steps(logs / "decode"),
        topology=topology,
        run=logs,
        decode_eager=eager,
    )
    (logs / "device-batch-evidence.json").write_text(json.dumps(evidence))
    return options, logs, plan, topology, rounds


@pytest.mark.parametrize("batch", [2, 4])
@pytest.mark.parametrize("eager", [True, False])
def test_batch_device_delta_is_counted_once_for_the_child_set_never_copied_to_each_child(
    modules, tmp_path, batch, eager
):
    options, logs, plan, topology, rounds = batch_work_fixture(modules, tmp_path, batch=batch, eager=eager)
    result = modules.online_pd_batch_prefetch.collect_batch_prefetch_execution(
        options, prefetch_audits(options), topology, logs, rounds, plan
    )
    assert "formal_device_work" not in result
    work = result["batch_device_work"][0]
    assert len(work["external_request_ids"]) == batch
    for rank in work["decode"]:
        assert rank["batch_device_counters"]["hidden_state_get_descriptors"] == 2
        assert "requests" not in rank and "per_child_counters" not in rank
        assert rank["completed_forward_steps"] == [0]


@pytest.mark.parametrize(
    "failure", ["warmup-only", "missing-counter", "boolean", "negative", "no-native", "not-decode", "duplicate-step"]
)
def test_batch_global_or_other_rank_activity_cannot_replace_qualifying_actual_step_work(modules, tmp_path, failure):
    options, logs, plan, topology, rounds = batch_work_fixture(modules, tmp_path, eager=False)
    path = logs / "decode/tp-forwards-dp0-tp1.jsonl"
    row = json.loads(path.read_text())
    if failure == "warmup-only":
        row["prefetch_device_after"] = dict(row["prefetch_device_before"])
    elif failure == "missing-counter":
        row.pop("prefetch_device_before")
    elif failure == "boolean":
        row["prefetch_device_after"]["hidden_state_get_descriptors"] = True
    elif failure == "negative":
        row["prefetch_device_after"]["hidden_state_get_descriptors"] = -1
    elif failure == "no-native":
        row["native_graph_replays"] = []
    elif failure == "not-decode":
        batch_path = logs / "decode/batch-steps-dp0-tp1.jsonl"
        step = json.loads(batch_path.read_text())
        step["decode_request_ids"] = []
        batch_path.write_text(json.dumps(step) + "\n")
    lines = json.dumps(row) + "\n"
    path.write_text(lines * (2 if failure == "duplicate-step" else 1))
    with pytest.raises((ValueError, RuntimeError)):
        modules.online_pd_batch_prefetch.collect_batch_prefetch_execution(
            options, prefetch_audits(options), topology, logs, rounds, plan
        )


@pytest.mark.parametrize("failure", ["parent", "choice", "missing"])
def test_batch_round_reference_and_actual_http_children_must_be_joined(modules, tmp_path, failure):
    options = options_fixture(tmp_path, modules, batch=2)
    logs = tmp_path / "logs"
    plan, topology, rounds, submissions, _ = write_actual_logs(modules, logs, options)
    evidence = modules.online_pd_batch.attach_batch_steps(
        plan,
        submissions,
        modules.online_pd_batch.read_batch_steps(logs / "decode"),
        topology=topology,
        run=logs,
        decode_eager=True,
    )
    modules.online_pd_batch.validate_batch_round_mapping(plan, evidence, rounds)
    if failure == "parent":
        rounds[1]["response_id"] = "cmpl-other-valid-response"
    elif failure == "choice":
        rounds[1]["choice_index"] = 0
    else:
        rounds[1].pop("choice_index")
    # Both components can be independently well formed; their joint identity
    # still must match the actual parent/ordinal relationship.
    modules.online_pd_batch.validate_device_batch_evidence(plan, evidence, topology=topology, decode_eager=True)
    with pytest.raises(ValueError, match="exact HTTP batch response child"):
        modules.online_pd_batch.validate_batch_round_mapping(plan, evidence, rounds)


def test_multitp_batch_and_sampling_observers_write_separate_rank_files_and_actual_forward_links(modules, tmp_path):
    results = SimpleNamespace(
        req_ids=["cmpl-live-0-12345678", "cmpl-live-1-12345678"], sampled_token_ids=[[10, 20], [10, 20]]
    )

    class Runner:
        def execute_model(self, scheduler_output):
            self.execute_model_state = SimpleNamespace(scheduler_output=scheduler_output)
            return "model-result"

        def sample_tokens(self):
            return results

    modules.online_pd_batch._observe_runner(Runner, tmp_path)
    modules.online_pd_mtp._observe_sampling(Runner, tmp_path)
    for rank in range(2):
        worker = Runner()
        worker.tp_rank = rank
        worker.vllm_config = SimpleNamespace(
            parallel_config=SimpleNamespace(data_parallel_rank=0, data_parallel_size=1, tensor_parallel_size=2)
        )
        worker.input_batch = SimpleNamespace(req_ids=results.req_ids)
        worker.requests = {
            identifier: SimpleNamespace(num_computed_tokens=2177, prompt_token_ids=[1] * 2177)
            for identifier in results.req_ids
        }
        worker._benchmark_active_forward_step = 7
        worker._benchmark_last_forward_step = 7
        worker.use_async_scheduling = False
        schedule = SimpleNamespace(
            num_scheduled_tokens=dict.fromkeys(results.req_ids, 4),
            total_num_scheduled_tokens=8,
            scheduled_spec_decode_tokens={identifier: [10, 11, 12] for identifier in results.req_ids},
        )
        assert worker.execute_model(schedule) == "model-result"
        assert worker.sample_tokens() is results
    assert len(list(tmp_path.glob("batch-steps-dp0-tp*.jsonl"))) == 2
    assert len(list(tmp_path.glob("mtp-sampling-dp0-tp*.jsonl"))) == 2
    assert not (tmp_path / "mtp-sampling-dp0.jsonl").exists()
    for rank in range(2):
        steps = [json.loads(line) for line in (tmp_path / f"batch-steps-dp0-tp{rank}.jsonl").read_text().splitlines()]
        samples = [
            json.loads(line) for line in (tmp_path / f"mtp-sampling-dp0-tp{rank}.jsonl").read_text().splitlines()
        ]
        assert len(steps) == 1 and len(samples) == 2
        assert all(row["tensor_parallel_rank"] == rank and row["forward_step"] == 7 for row in steps + samples)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), True, 0.5, -1])
@pytest.mark.parametrize("metric", ["vllm:spec_decode_num_drafts_total", "vllm:spec_decode_num_draft_tokens_total"])
def test_natural_acceptance_rejects_nonfinite_boolean_or_fractional_metrics(modules, tmp_path, value, metric):
    options = options_fixture(tmp_path, modules, mtp=3, batch=1)
    logs = tmp_path / "logs"
    _, topology, rounds, _, metrics = write_actual_logs(modules, logs, options)
    evidence = modules.online_pd_mtp.finish_mtp_acceptance(
        options, logs, rounds, dict.fromkeys(metrics, 0), metrics_reader=lambda *args: metrics, topology=topology
    )
    evidence["metrics_delta"][metric] = value
    with pytest.raises(ValueError, match="finite nonnegative integer"):
        modules.online_pd_mtp.validate_mtp_acceptance(evidence, rounds, topology=topology)


@pytest.mark.parametrize("failure", ["parent", "choice"])
def test_strict_baseline_loader_joins_batch_and_independently_valid_round_forward_metadata(
    modules, tmp_path, monkeypatch, failure
):
    reference, online = modules.run_online_pd_resident, modules.run_online_pd
    options = options_fixture(tmp_path, modules, mtp=0, batch=2)
    output, config = reference.prepare(options)
    _, topology, _, _, _ = write_actual_logs(modules, output, options)
    monkeypatch.setattr(
        online,
        "post",
        lambda *args: {
            "id": "cmpl-group0",
            "choices": [{"index": index, "token_ids": list(range(128))} for index in range(2)],
        },
    )
    baseline = reference.collect(options, output, config)
    if failure == "parent":
        baseline["rounds"][1]["response_id"] = "cmpl-another-valid-parent"
    else:
        baseline["rounds"][1]["choice_index"] = 3
    children = [f"{row['response_id']}-{row['choice_index']}" for row in baseline["rounds"]]
    baseline["tp_execution_evidence"]["formal_request_ids"] = children
    for records in baseline["tp_execution_evidence"]["roles"].values():
        for row in records:
            row["request_ids"] = children
    online.validate_tp_execution_evidence(baseline["tp_execution_evidence"], topology, baseline["rounds"])
    online.validate_device_batch_evidence(
        online.request_plan(options), baseline["device_batch_evidence"], topology=topology, decode_eager=True
    )
    options.baseline_results = output / "baseline.json"
    options.baseline_results.write_text(json.dumps(baseline))
    with pytest.raises(ValueError, match="exact HTTP batch response child"):
        online.load_baseline(options)
