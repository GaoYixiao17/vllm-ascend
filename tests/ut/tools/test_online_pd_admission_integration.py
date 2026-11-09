# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Actual benchmark prepare/collect and baseline mode checks; CPU only."""

import copy
import importlib
import importlib.util
import json
import sys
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
        "online_pd_admission",
        "online_pd_batch",
        "online_pd_mtp",
        "online_pd_topology",
        "online_pd_batch_prefetch",
    )
    result = SimpleNamespace(**{name: importlib.import_module(name) for name in names})
    assert all(Path(getattr(result, name).__file__).resolve().parent == SOURCE.resolve() for name in names)
    return result


def support_module():
    path = Path(__file__).with_name("test_kvio_online_pd_multitp.py")
    spec = importlib.util.spec_from_file_location("admission_multitp_support", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def options_fixture(tmp_path, modules, *, enabled=True, batch=2, tp=2):
    options = support_module().options_fixture(tmp_path, modules, batch=batch, tp=tp)
    options.batch_admission_barrier = enabled
    return options


def admission_logs(modules, output, options):
    plan = modules.run_online_pd.request_plan(options)

    class Connector:
        is_consumer = True

        def get_finished(self, finished_req_ids):
            return set(), self.incoming

    modules.online_pd_admission.observe_connector(Connector, output / "decode", plan["max_num_seqs"], 10)
    for rank in range(options.tensor_parallel_size):
        connector = Connector()
        connector.connector_worker = SimpleNamespace(
            tp_rank=rank,
            vllm_config=SimpleNamespace(
                parallel_config=SimpleNamespace(
                    data_parallel_rank=0,
                    data_parallel_size=1,
                    tensor_parallel_size=options.tensor_parallel_size,
                )
            ),
        )
        for group in modules.online_pd_batch.request_groups(plan):
            parent = f"cmpl-group{group[0][1]['group']}"
            for child in range(len(group)):
                connector.incoming = {f"{parent}-{child}-12345678"}
                _, released = connector.get_finished(set())
                assert bool(released) == (child == len(group) - 1)


def collect_reference(tmp_path, modules, monkeypatch, *, enabled=True, batch=2):
    options = options_fixture(tmp_path, modules, enabled=enabled, batch=batch)
    reference, online = modules.run_online_pd_resident, modules.run_online_pd
    output, config = reference.prepare(options)
    plan, _, _, _, _ = support_module().write_actual_logs(modules, output, options)
    groups = iter(modules.online_pd_batch.request_groups(plan))
    if enabled:
        admission_logs(modules, output, options)

    def post(url, body):
        group = next(groups)
        return {
            "id": f"cmpl-group{group[0][1]['group']}",
            "choices": [{"index": child, "token_ids": list(range(128))} for child in range(len(group))],
        }

    monkeypatch.setattr(online, "post", post)
    result = reference.collect(options, output, config)
    options.baseline_results = output / "baseline.json"
    return options, output, result


@pytest.mark.parametrize("resident", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("batch", [2, 4])
def test_actual_prepare_install_only_decode_and_keep_both_backend_commands(modules, tmp_path, resident, enabled, batch):
    options = options_fixture(tmp_path, modules, enabled=enabled, batch=batch)
    target = modules.run_online_pd_resident if resident else modules.run_online_pd
    output, config = target.prepare(options)
    assert config["acceptance_batch_admission"] is enabled
    for role in ("prefill", "decode"):
        text = (output / role / "bootstrap/sitecustomize.py").read_text()
        assert ("install_batch_admission" in text) is (enabled and role == "decode")
        command = config["commands"][role]
        transfer = json.loads(command[command.index("--kv-transfer-config") + 1])
        assert transfer["kv_connector_extra_config"]["transfer_backend"] == ("memfabric" if resident else "kvio")
        assert "--batch-admission-barrier" not in command
    assert not list(output.glob("*.pid"))


@pytest.mark.parametrize("failure", ["bs1", "partial_group", "dp2", "bool_flag", "cancel_probe"])
def test_prepare_rejects_unsupported_admission_before_writing_run(modules, tmp_path, failure):
    options = options_fixture(tmp_path, modules, batch=1 if failure == "bs1" else 2, tp=1 if failure == "dp2" else 2)
    if failure == "partial_group":
        scenario = json.loads(options.request_scenarios.read_text())
        entry = dict(scenario["requests"][0], request_id="partial", group=1)
        scenario["requests"].append(entry)
        options.request_scenarios.write_text(json.dumps(scenario))
    elif failure == "dp2":
        options.prefill_devices, options.decode_devices = "0,1", "2,3"
    elif failure == "bool_flag":
        options.batch_admission_barrier = 1
    elif failure == "cancel_probe":
        options.cancel_probe = True
    with pytest.raises(ValueError, match="admission|boolean"):
        modules.run_online_pd.prepare(options)
    assert not options.output.exists()


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("batch", [2, 4])
def test_actual_resident_collect_roundtrip_same_mode_loader(modules, tmp_path, monkeypatch, enabled, batch):
    options, output, result = collect_reference(tmp_path, modules, monkeypatch, enabled=enabled, batch=batch)
    assert result["status"] == "passed" and result["config"]["acceptance_batch_admission"] is enabled
    assert modules.run_online_pd.load_baseline(options) == result
    evidence = result["batch_admission_evidence"]
    if enabled:
        assert evidence["acceptance_only"] is True and evidence["ordinary_service_scheduling"] is False
        assert len(evidence["decode"]) == options.tensor_parallel_size
        assert all(len(rank["polls"]) == batch for rank in evidence["decode"])
        assert (output / "decode/batch-admission-dp0-tp0.jsonl").is_file()
    else:
        assert evidence is None and not list((output / "decode").glob("batch-admission-*.jsonl"))


@pytest.mark.parametrize(
    "reference_mode,target_mode", [(True, False), (False, True), (1, True), (0, False), ("true", True), (None, True)]
)
def test_baseline_refuses_cross_mode_and_nonboolean_flags(modules, tmp_path, monkeypatch, reference_mode, target_mode):
    options, output, result = collect_reference(tmp_path, modules, monkeypatch)
    result["config"]["acceptance_batch_admission"] = reference_mode
    options.batch_admission_barrier = target_mode
    (output / "baseline.json").write_text(json.dumps(result))
    with pytest.raises(ValueError, match="acceptance_batch_admission"):
        modules.run_online_pd.load_baseline(options)


def test_old_missing_mode_is_only_compatible_with_disabled_target(modules, tmp_path, monkeypatch):
    options, output, result = collect_reference(tmp_path, modules, monkeypatch, enabled=False)
    del result["config"]["acceptance_batch_admission"]
    (output / "baseline.json").write_text(json.dumps(result))
    assert modules.run_online_pd.load_baseline(options) == result
    options.batch_admission_barrier = True
    with pytest.raises(ValueError, match="acceptance_batch_admission"):
        modules.run_online_pd.load_baseline(options)


@pytest.mark.parametrize(
    "failure",
    [
        "missing_evidence",
        "missing_rank",
        "wrong_rank",
        "unready",
        "partial_release",
        "wrong_children",
        "duplicate_ready",
        "wrong_observer",
    ],
)
def test_baseline_revalidates_true_rank_complete_admission_history(modules, tmp_path, monkeypatch, failure):
    options, output, result = collect_reference(tmp_path, modules, monkeypatch)
    evidence = result["batch_admission_evidence"]
    if failure == "missing_evidence":
        result["batch_admission_evidence"] = None
    elif failure == "missing_rank":
        evidence["decode"].pop()
    elif failure == "wrong_rank":
        evidence["decode"][1]["tensor_parallel_rank"] = 0
    else:
        polls = evidence["decode"][0]["polls"]
        if failure == "unready":
            polls[0]["received_internal_ids"] = []
        elif failure == "partial_release":
            polls[1]["released_internal_ids"].pop()
        elif failure == "wrong_children":
            polls[1]["released_groups"][0]["internal_request_ids"].reverse()
        elif failure == "duplicate_ready":
            polls[1]["received_internal_ids"] = copy.deepcopy(polls[0]["received_internal_ids"])
        elif failure == "wrong_observer":
            polls[0]["acceptance_only"] = 1
    (output / "baseline.json").write_text(json.dumps(result))
    with pytest.raises(ValueError):
        modules.run_online_pd.load_baseline(options)


@pytest.mark.parametrize("failure", ["missing_rank", "extra_rank", "invalid_json", "unready"])
def test_actual_collector_refuses_missing_or_corrupt_audit_files(modules, tmp_path, monkeypatch, failure):
    options, output, result = collect_reference(tmp_path, modules, monkeypatch)
    path = output / "decode/batch-admission-dp0-tp1.jsonl"
    if failure == "missing_rank":
        path.unlink()
    elif failure == "extra_rank":
        (output / "decode/batch-admission-dp1-tp0.jsonl").write_text(path.read_text())
    elif failure == "invalid_json":
        path.write_text("garbage")
    else:
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]["received_internal_ids"] = []
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError):
        modules.online_pd_admission.collect_batch_admission(
            options,
            output,
            result["rounds"],
            topology=modules.run_online_pd.parallel_topology(options),
            plan=modules.run_online_pd.request_plan(options),
        )


def test_disabled_collector_does_not_infer_or_install_admission(modules, tmp_path):
    assert (
        modules.online_pd_admission.collect_batch_admission(
            SimpleNamespace(batch_admission_barrier=False), tmp_path, [], topology={}, plan={}
        )
        is None
    )


def test_real_online_cli_prepare_accepts_opt_in_without_starting_services(modules, tmp_path, monkeypatch):
    options = options_fixture(tmp_path, modules)
    argv = [
        "run_online_pd.py",
        "--model",
        str(options.model),
        "--output",
        str(options.output),
        "--request-scenarios",
        str(options.request_scenarios),
        "--max-num-seqs",
        "2",
        "--tensor-parallel-size",
        "2",
        "--prefill-devices",
        "0,1",
        "--decode-devices",
        "2,3",
        "--batch-admission-barrier",
        "--prepare-only",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(
        modules.run_online_pd.subprocess,
        "Popen",
        lambda *args, **kwargs: pytest.fail("prepare-only launched a service"),
    )
    modules.run_online_pd.main()
    assert json.loads((options.output / "config.json").read_text())["acceptance_batch_admission"] is True


def test_resident_cli_accepts_opt_in_default_remains_disabled(modules, tmp_path):
    args = ["--model", str(tmp_path), "--output", str(tmp_path / "run")]
    assert modules.run_online_pd_resident.parse_arguments(args).batch_admission_barrier is False
    assert (
        modules.run_online_pd_resident.parse_arguments(args + ["--batch-admission-barrier"]).batch_admission_barrier
        is True
    )
