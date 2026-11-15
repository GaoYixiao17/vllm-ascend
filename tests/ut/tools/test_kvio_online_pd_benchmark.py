# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import hashlib
import importlib.util
import json
import shlex
import sys
import threading
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "benchmarks/sparse_kv_offload/run_online_pd.py"


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    spec = importlib.util.spec_from_file_location("run_online_pd", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def options(tmp_path):
    model = tmp_path / "reduced model"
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
    return SimpleNamespace(
        model=model,
        output=tmp_path / "run",
        env=None,
        binding_dir=None,
        prefill_devices="0",
        decode_devices="1",
        prefill_port=8918,
        decode_port=8919,
        proxy_port=8920,
        prefill_kv_port=45410,
        decode_kv_port=45510,
        prefill_worker_port=56310,
        decode_worker_port=56510,
        prefill_dp_port=56410,
        decode_dp_port=56610,
        prompt_tokens=4096,
        output_tokens=128,
        max_model_len=8192,
        prefill_batch_tokens=1024,
        mtp_tokens=0,
        decode_eager=True,
        memory_utilization=0.85,
        rounds=3,
    )


def test_prepare_generates_real_server_proxy_commands_without_starting(runner, options):
    run, config = runner.prepare(options)
    assert not config["full_78_layer_model"] and not config["snapshot_restore"]
    assert config["main_layers"] == 8
    assert "load_balance_proxy_layerwise_server_example.py" in " ".join(config["commands"]["proxy"])
    for role, card in (("prefill", "0"), ("decode", "1")):
        lines = (run / f"launch-{role}.sh").read_text().splitlines()
        assert f"export ASCEND_RT_VISIBLE_DEVICES={card}" in lines
        assert shlex.split(next(line for line in lines if line.startswith("exec ")))[1:] == config["commands"][role]
        assert "install_online_audit" in (run / role / "bootstrap/sitecustomize.py").read_text()
    with pytest.raises(FileExistsError):
        runner.prepare(options)


@pytest.mark.parametrize("failure", ["overlap", "short_prompt", "model", "context", "mtp"])
def test_prepare_rejects_invalid_acceptance_scope(runner, options, failure):
    if failure == "overlap":
        options.decode_devices = options.prefill_devices
    elif failure == "short_prompt":
        options.prompt_tokens = 2048
    elif failure == "model":
        (options.model / "config.json").write_text(json.dumps({"architectures": ["Qwen3ForCausalLM"]}))
    elif failure == "context":
        options.max_model_len = 4096
    else:
        options.mtp_tokens = 2
    with pytest.raises(ValueError):
        runner.prepare(options)
    assert not options.output.exists()


def make_audits(path):
    for role in ("prefill", "decode"):
        (path / role).mkdir()
        audit = {
            "memfabric_modules": [],
            "complete": 3,
            "bytes": 128,
            "failed": 0,
            "component_hashes": {"request/generation/0/k": "digest"},
        }
        if role == "decode":
            audit["kvio_get_stats"] = {"get_descriptors": 4, "put_calls": 1, "put_descriptors": 2, "put_bytes": 128}
            audit.update(active_requests=0, owned_blocks=0)
        else:
            audit.update(active_requests=0, sessions=0, progress_entries=0, cancelled_requests=0)
        (path / role / "worker-dp0.json").write_text(json.dumps(audit))


def test_acceptance_requires_real_payload_hash_and_get_evidence(runner, tmp_path):
    make_audits(tmp_path)
    assert set(runner.validate_audits(tmp_path, 3)) == {"prefill", "decode"}


@pytest.mark.parametrize("failure", ["hash", "memfabric", "failed", "bytes", "complete", "get"])
def test_audit_failure_is_not_accepted_as_online_transfer(runner, tmp_path, failure):
    make_audits(tmp_path)
    path = tmp_path / "decode/worker-dp0.json"
    audit = json.loads(path.read_text())
    if failure == "hash":
        audit["component_hashes"]["request/generation/0/k"] = "different"
    elif failure == "memfabric":
        audit["memfabric_modules"] = ["memfabric_hybrid"]
    elif failure == "get":
        audit["kvio_get_stats"]["get_descriptors"] = 0
    elif failure == "failed":
        audit["failed"] = 1
    else:
        audit[failure] = 0
    path.write_text(json.dumps(audit))
    with pytest.raises(RuntimeError):
        runner.validate_audits(tmp_path, 3)


def test_online_audit_preserves_component_hash_after_request_cleanup(runner, tmp_path, monkeypatch):
    module = ModuleType(runner.WORKER_MODULE)

    class Worker:
        def __init__(self):
            self.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(data_parallel_rank=0))
            self.hashes = {"request/generation/0/k": "digest"}

        def audit_state(self):
            return {"component_hashes": dict(self.hashes)}

        def get_finished(self):
            self.hashes.clear()
            return {"finished"}, set()

    module.KVIOPDProducerWorker = Worker
    monkeypatch.setitem(sys.modules, runner.WORKER_MODULE, module)
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    runner.install_online_audit("prefill", tmp_path)
    worker = Worker()
    assert worker.get_finished() == ({"finished"}, set())
    audit = json.loads((tmp_path / "worker-dp0.json").read_text())
    assert audit["component_hashes"] == {"request/generation/0/k": "digest"}


def test_full_acceptance_requires_native_replay_log(runner, tmp_path):
    assert runner.validate_native_replay(tmp_path, True) is False
    with pytest.raises(RuntimeError, match="Replaying aclgraph"):
        runner.validate_native_replay(tmp_path, False)
    (tmp_path / "decode.log").write_text("Capturing aclgraph\n")
    with pytest.raises(RuntimeError, match="Replaying aclgraph"):
        runner.validate_native_replay(tmp_path, False)
    (tmp_path / "decode.log").write_text("Replaying aclgraph\n")
    assert runner.validate_native_replay(tmp_path, False) is True


def standalone_baseline(options):
    options.baseline_results = options.model.parent / "baseline.json"
    value = {
        "status": "passed",
        "native_replay_observed": not options.decode_eager,
        "config": {
            "model": str(options.model.resolve()),
            "model_config_sha256": hashlib.sha256((options.model / "config.json").read_bytes()).hexdigest(),
            "mtp_tokens": options.mtp_tokens,
            "decode_eager": options.decode_eager,
            "prompt_tokens": options.prompt_tokens,
            "output_tokens": options.output_tokens,
            "rounds": options.rounds,
            "max_model_len": options.max_model_len,
            "seed": 1024,
            "kv_cache_dtype": "int8",
            "indexer_kv_dtype": "int8",
            "snapshot_restore": False,
            "sparse_offload": False,
            "kv_connector": None,
        },
        "rounds": [
            {
                "round": number,
                "prompt_token_ids": list(range(options.prompt_tokens)),
                "output_token_ids": list(range(options.output_tokens)),
            }
            for number in range(options.rounds)
        ],
    }
    options.baseline_results.write_text(json.dumps(value))
    return value


def test_full_cannot_use_eager_prefill_as_its_reference(runner, options):
    options.decode_eager = False
    with pytest.raises(ValueError, match="baseline-results"):
        runner.prepare(options)
    assert not options.output.exists()
    expected = standalone_baseline(options)
    run, config = runner.prepare(options)
    assert config["baseline_source"] == str(options.baseline_results.resolve())
    assert json.loads((run / "baseline-input.json").read_text()) == expected


def test_prepare_only_can_plan_full_without_a_measured_baseline(runner, options):
    options.decode_eager, options.prepare_only = False, True
    run, config = runner.prepare(options)
    assert config["baseline_source"] == "unprovided_prepare_only"
    assert not (run / "baseline-input.json").exists()


def test_main_requires_explicit_baseline_before_starting_any_service(runner, options, monkeypatch):
    monkeypatch.setattr(
        sys, "argv", [str(SCRIPT), "--model", str(options.model), "--output", str(options.output), "--decode-eager"]
    )
    with pytest.raises(SystemExit) as error:
        runner.main()
    assert error.value.code == 2
    assert not options.output.exists()


def test_requests_never_implicitly_generate_a_normal_paged_prefill_golden(runner, options, tmp_path, monkeypatch):
    def unexpected_post(*_):
        raise AssertionError("No request should be sent without an explicit baseline")

    monkeypatch.setattr(runner, "post", unexpected_post)
    with pytest.raises(RuntimeError, match="baseline-results"):
        runner.run_requests(options, tmp_path)


@pytest.mark.parametrize(
    "failure",
    [
        "model_config_sha256",
        "decode_eager",
        "mtp_tokens",
        "prompt_tokens",
        "output_tokens",
        "rounds",
        "input_ids",
        "output_ids",
        "native_replay",
    ],
)
def test_standalone_golden_requires_matching_provenance_and_complete_tokens(runner, options, failure):
    options.decode_eager = False
    baseline = standalone_baseline(options)
    if failure == "input_ids":
        baseline["rounds"][0]["prompt_token_ids"].pop()
    elif failure == "output_ids":
        baseline["rounds"][0]["output_token_ids"][0] = True
    elif failure == "native_replay":
        baseline["native_replay_observed"] = False
    else:
        baseline["config"][failure] = "mismatched"
    options.baseline_results.write_text(json.dumps(baseline))
    with pytest.raises(ValueError):
        runner.prepare(options)
    assert not options.output.exists()


def test_online_uses_exact_standalone_prompt_without_new_prefill_baseline(runner, options, monkeypatch):
    options.decode_eager = False
    baseline = standalone_baseline(options)
    run, _ = runner.prepare(options)
    calls = []

    def post(url, body):
        calls.append((url, body))
        assert url == f"http://127.0.0.1:{options.proxy_port}/v1/completions"
        assert body["prompt"] == baseline["rounds"][len(calls) - 1]["prompt_token_ids"]
        return {"choices": [{"token_ids": list(range(options.output_tokens))}]}

    monkeypatch.setattr(runner, "post", post)
    rounds = runner.run_requests(options, run)
    assert len(calls) == len(rounds) == options.rounds
    assert all(record["tokens_match"] for record in rounds)


def resident_baseline(options):
    baseline = standalone_baseline(options)
    baseline["reference_backend"] = "memfabric_gather_resident"
    baseline["config"].update(
        reference_backend="memfabric_gather_resident",
        sparse_offload=True,
        kv_connector="SfaRemoteD2HConnector",
        transfer_protocol="sdma",
        prefetch_indexshare_kv=True,
        enable_prefetch_with_hidden_states=True,
    )
    options.baseline_results.write_text(json.dumps(baseline))
    return baseline


def test_explicit_resident_reference_keeps_truthful_backend_provenance(runner, options):
    baseline = resident_baseline(options)
    assert runner.load_baseline(options) == baseline


def test_resident_reference_response_is_labeled_with_actual_backend(runner, options, monkeypatch):
    resident_baseline(options)
    run, _ = runner.prepare(options)
    monkeypatch.setattr(runner, "post", lambda *_: {"choices": [{"token_ids": list(range(options.output_tokens))}]})
    runner.run_requests(options, run)
    result = json.loads((run / "round-0.json").read_text())
    assert result["baseline"]["baseline_source"] == "memfabric_gather_resident"


@pytest.mark.parametrize(
    "failure",
    [
        "marker",
        "config_marker",
        "connector",
        "offload",
        "indexshare",
        "prediction",
        "protocol",
        "mode",
        "mtp",
        "input",
        "output",
        "rounds",
        "modelhash",
    ],
)
def test_resident_reference_whitelist_rejects_arbitrary_memfabric_or_mismatched_run(runner, options, failure):
    baseline = resident_baseline(options)
    config = baseline["config"]
    if failure == "marker":
        baseline["reference_backend"] = "memfabric"
    elif failure == "config_marker":
        config["reference_backend"] = "memfabric"
    elif failure == "connector":
        config["kv_connector"] = "OtherConnector"
    elif failure == "offload":
        config["sparse_offload"] = False
    elif failure == "indexshare":
        config["prefetch_indexshare_kv"] = False
    elif failure == "prediction":
        config["enable_prefetch_with_hidden_states"] = False
    elif failure == "protocol":
        config["transfer_protocol"] = "device_rdma"
    elif failure == "mode":
        config["decode_eager"] = False
    elif failure == "mtp":
        config["mtp_tokens"] = 3
    elif failure == "input":
        baseline["rounds"][0]["prompt_token_ids"].pop()
    elif failure == "output":
        baseline["rounds"][0]["output_token_ids"].pop()
    elif failure == "rounds":
        config["rounds"] = 1
    else:
        config["model_config_sha256"] = "incorrect"
    options.baseline_results.write_text(json.dumps(baseline))
    with pytest.raises(ValueError):
        runner.load_baseline(options)


def write_scenarios(options, concurrency=2):
    options.request_scenarios = options.model.parent / "scenarios.json"
    source = {
        "client_concurrency": concurrency,
        "max_num_seqs": 1,
        "requests": [
            {
                "request_id": f"scenario-{index}",
                "prompt_tokens": length,
                "output_tokens": 128,
                "group": index if index < 2 or concurrency == 1 else 2,
            }
            for index, length in enumerate((2177, 4095, 4096, 4225))
        ],
    }
    options.request_scenarios.write_text(json.dumps(source))
    return source


def scenario_baseline(runner, options):
    baseline = standalone_baseline(options)
    plan = runner.request_plan(options)
    baseline["config"].update(
        prompt_tokens=None, output_tokens=None, rounds=len(plan["requests"]), **runner.plan_provenance(options)
    )
    baseline["rounds"] = [
        {
            "round": index,
            **request,
            "prompt_token_ids": request.get("prompt_token_ids", list(range(request["prompt_tokens"]))),
            "output_token_ids": list(range(request["output_tokens"])),
        }
        for index, request in enumerate(plan["requests"])
    ]
    baseline["queue_evidence"] = (
        []
        if plan["client_concurrency"] == 1
        else [
            {
                "first": 2,
                "queued": 3,
                "group": 2,
                "running_before_submit": {"running": 1, "waiting": 0},
                "queue_observed": {"running": 1, "waiting": 1},
            }
        ]
    )
    options.baseline_results.write_text(json.dumps(baseline))
    return baseline


def test_non_aligned_scenarios_record_actual_client_queue_scope(runner, options):
    write_scenarios(options)
    options.prepare_only = True
    run, config = runner.prepare(options)
    plan = config["request_scenarios"]
    assert [request["prompt_tokens"] for request in plan["requests"]] == [2177, 4095, 4096, 4225]
    assert plan["client_concurrency"] == 2 and plan["max_num_seqs"] == 1
    assert plan["execution_scope"] == "client_queue_only_device_max_num_seqs_1"
    assert config["rounds"] == 4 and config["prompt_tokens"] is None
    assert len(config["request_scenarios_sha256"]) == 64
    args = config["commands"]["decode"]
    assert args[args.index("--max-num-seqs") + 1] == "1"
    assert (run / "config.json").is_file()


@pytest.mark.parametrize(
    "failure",
    ["duplicate_id", "group_order", "unsupported_batch", "short", "context", "input_length", "fractional_concurrency"],
)
def test_invalid_scenarios_are_rejected_before_launch(runner, options, failure):
    source = write_scenarios(options)
    if failure == "duplicate_id":
        source["requests"][1]["request_id"] = source["requests"][0]["request_id"]
    elif failure == "group_order":
        source["requests"][0]["group"] = 1
    elif failure == "unsupported_batch":
        source["max_num_seqs"] = 2
    elif failure == "short":
        source["requests"][0]["prompt_tokens"] = 2048
    elif failure == "context":
        source["requests"][0]["output_tokens"] = 8192
    elif failure == "input_length":
        source["requests"][0]["prompt_token_ids"] = [1, 2]
    else:
        source["client_concurrency"] = 1.5
    options.request_scenarios.write_text(json.dumps(source))
    with pytest.raises(ValueError):
        runner.prepare(options)
    assert not options.output.exists()


@pytest.mark.parametrize("failure", ["order", "digest", "ids", "group", "prompt_ids", "output_length", "queue"])
def test_scenario_golden_requires_exact_order_inputs_and_queue_evidence(runner, options, failure):
    source = write_scenarios(options)
    source["requests"][0]["prompt_token_ids"] = [7] * 2177
    options.request_scenarios.write_text(json.dumps(source))
    baseline = scenario_baseline(runner, options)
    assert runner.load_baseline(options) == baseline
    if failure == "order":
        baseline["config"]["request_scenarios"]["requests"].reverse()
    elif failure == "digest":
        baseline["config"]["request_scenarios_sha256"] = "wrong"
    elif failure == "ids":
        baseline["rounds"][0]["request_id"] = "other"
    elif failure == "group":
        baseline["rounds"][0]["group"] = 2
    elif failure == "prompt_ids":
        baseline["rounds"][0]["prompt_token_ids"][0] = 9
    elif failure == "output_length":
        baseline["rounds"][0]["output_token_ids"].pop()
    else:
        baseline["queue_evidence"] = []
    options.baseline_results.write_text(json.dumps(baseline))
    with pytest.raises(ValueError):
        runner.load_baseline(options)


def test_sequential_variable_requests_use_each_measured_prompt_and_limit(runner, options, monkeypatch):
    write_scenarios(options, concurrency=1)
    baseline = scenario_baseline(runner, options)
    run, _ = runner.prepare(options)
    calls = []

    def post(url, body):
        number = len(calls)
        calls.append(body)
        assert url.endswith(f":{options.proxy_port}/v1/completions")
        assert body["prompt"] == baseline["rounds"][number]["prompt_token_ids"]
        return {"choices": [{"token_ids": list(range(body["max_tokens"]))}]}

    monkeypatch.setattr(runner, "post", post)
    rounds = runner.run_requests(options, run)
    assert len(rounds) == 4
    assert [len(call["prompt"]) for call in calls] == [2177, 4095, 4096, 4225]
    assert json.loads((run / "queue-evidence.json").read_text()) == []


def test_ordered_clients_prove_one_running_one_waiting_and_keep_results_ordered(runner, options):
    write_scenarios(options)
    plan = runner.request_plan(options)
    lock, release = threading.Lock(), threading.Event()
    state, entered, peak = {}, [], 0

    def invoke(number, _):
        nonlocal peak
        with lock:
            entered.append(number)
            state[number] = "waiting" if state else "running"
            peak = max(peak, len(state))
        if number == 2:
            assert release.wait(2)
        elif number == 3:
            deadline = time.monotonic() + 2
            while True:
                with lock:
                    if 2 not in state:
                        break
                assert time.monotonic() < deadline
                time.sleep(0.001)
        with lock:
            state.pop(number)
        return number

    def metrics():
        with lock:
            result = {name: sum(value == name for value in state.values()) for name in ("running", "waiting")}
            if result["waiting"]:
                release.set()
            return result

    records, evidence = runner.run_ordered_requests(plan, invoke, metrics)
    assert entered == records == [0, 1, 2, 3]
    assert peak == 2 and not state
    runner.validate_queue_evidence(plan, evidence)
    assert [(record["first"], record["queued"]) for record in evidence] == [(2, 3)]


def test_fast_requests_cannot_be_misreported_as_verified_queue_overlap(runner, options):
    write_scenarios(options)
    with pytest.raises(RuntimeError, match="overlap"):
        runner.run_ordered_requests(
            runner.request_plan(options), lambda number, _: number, lambda: {"running": 0, "waiting": 0}
        )


def test_cancelled_partial_hashes_do_not_count_as_successful_payloads(runner, tmp_path):
    make_audits(tmp_path)
    for role in ("prefill", "decode"):
        path = tmp_path / role / "worker-dp0.json"
        record = json.loads(path.read_text())
        record["receipts"] = {
            "healthy": {"status": "complete", "component_hashes": {"healthy/k": "matching"}},
            "cancelled": {"status": "cancelled", "component_hashes": {"cancelled/k": role}},
        }
        path.write_text(json.dumps(record))
    assert runner.validate_audits(tmp_path, 3)
    path = tmp_path / "decode/worker-dp0.json"
    record = json.loads(path.read_text())
    record["receipts"]["healthy"]["component_hashes"]["healthy/k"] = "different"
    path.write_text(json.dumps(record))
    with pytest.raises(RuntimeError, match="hashes differ"):
        runner.validate_audits(tmp_path, 3)


@pytest.mark.parametrize(
    "role,field",
    [
        ("decode", "active_requests"),
        ("decode", "owned_blocks"),
        ("prefill", "active_requests"),
        ("prefill", "sessions"),
        ("prefill", "progress_entries"),
        ("prefill", "cancelled_requests"),
    ],
)
def test_finished_http_does_not_hide_retained_worker_resources(runner, tmp_path, role, field):
    make_audits(tmp_path)
    path = tmp_path / role / "worker-dp0.json"
    record = json.loads(path.read_text())
    record[field] = 1
    path.write_text(json.dumps(record))
    with pytest.raises(RuntimeError, match="retained"):
        runner.validate_audits(tmp_path, 3)


def test_clean_audit_boundary_requires_no_remaining_ownership(runner, tmp_path):
    make_audits(tmp_path)
    runner.wait_for_clean_audits(tmp_path, timeout=0.1)
    path = tmp_path / "decode/worker-dp0.json"
    record = json.loads(path.read_text())
    record["owned_blocks"] = 1
    path.write_text(json.dumps(record))
    with pytest.raises(TimeoutError, match="release"):
        runner.wait_for_clean_audits(tmp_path, timeout=0.001)


def test_benchmark_observer_retains_only_completed_receipts_as_success(runner, tmp_path, monkeypatch):
    module = ModuleType(runner.WORKER_MODULE)

    class Worker:
        def __init__(self):
            self.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(data_parallel_rank=0))
            self.receipts = {
                "complete": {"status": "complete", "component_hashes": {"complete/k": "digest"}},
                "cancelled": {"status": "cancelled", "component_hashes": {"cancelled/k": "partial"}},
            }

        def audit_state(self):
            return {"receipts": dict(self.receipts), "component_hashes": {}}

        def get_finished(self):
            self.receipts.clear()
            return set(), set()

    module.KVIOPDProducerWorker = Worker
    monkeypatch.setitem(sys.modules, runner.WORKER_MODULE, module)
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    runner.install_online_audit("prefill", tmp_path)
    worker = Worker()
    worker.get_finished()
    audit = json.loads((tmp_path / "worker-dp0.json").read_text())
    assert audit["completed_component_hashes"] == {"complete/k": "digest"}


@pytest.mark.parametrize("hidden,indexshare", [(False, False), (True, False), (False, True), (True, True)])
def test_prefetch_combinations_use_same_strict_golden_and_record_actual_flags(runner, options, hidden, indexshare):
    resident_baseline(options)
    options.hidden_state_prefetch, options.indexshare_prefetch, options.prefetch_top_k = hidden, indexshare, 256
    run, config = runner.prepare(options)
    assert runner.load_baseline(options)
    assert config["prefetch_flags"] == {"hidden_state": hidden, "indexshare": indexshare, "prefetch_top_k": 256}
    args = config["commands"]["decode"]
    sparse = json.loads(args[args.index("--additional-config") + 1])["sparse_kv_offload_config"]
    assert sparse["enable_prefetch_with_hidden_states"] is hidden
    assert sparse["prefetch_indexshare_kv"] is indexshare
    assert sparse["prefetch_top_k"] == 256
    producer_args = config["commands"]["prefill"]
    producer = json.loads(producer_args[producer_args.index("--additional-config") + 1])["sparse_kv_offload_config"]
    assert producer == {"enabled": False}
    assert (run / "baseline-input.json").is_file()


@pytest.mark.parametrize("topk", [0, 2049])
def test_invalid_prediction_width_is_rejected_before_launch(runner, options, topk):
    options.prefetch_top_k = topk
    with pytest.raises(ValueError, match="prefetch-top-k"):
        runner.prepare(options)
    assert not options.output.exists()


@pytest.mark.parametrize("hidden,indexshare", [(True, False), (False, True), (True, True)])
def test_prefetch_requires_actual_device_descriptors_from_every_enabled_pipeline(runner, options, hidden, indexshare):
    options.hidden_state_prefetch, options.indexshare_prefetch = hidden, indexshare
    stats = {
        "demand_gather_calls": 8,
        "demand_get_descriptors": 80,
        "hidden_state_gather_calls": 4 if hidden else 0,
        "hidden_state_get_descriptors": 20 if hidden else 0,
        "indexshare_gather_calls": 6 if indexshare else 0,
        "indexshare_get_descriptors": 60 if indexshare else 0,
    }
    audits = {"decode": [{"kvio_get_stats": stats}]}
    result = runner.validate_prefetch_evidence(options, audits)
    assert result["enabled"] == {"hidden_state": hidden, "indexshare": indexshare}
    for purpose, active in (("hidden_state", hidden), ("indexshare", indexshare)):
        if active:
            previous = stats[f"{purpose}_get_descriptors"]
            stats[f"{purpose}_get_descriptors"] = 0
            with pytest.raises(RuntimeError, match="actual device descriptor"):
                runner.validate_prefetch_evidence(options, audits)
            stats[f"{purpose}_get_descriptors"] = previous


def test_prefetch_flags_or_warmup_calls_alone_do_not_count_as_work(runner, options):
    options.hidden_state_prefetch = True
    audits = {"decode": [{"kvio_get_stats": {"hidden_state_gather_calls": 20, "hidden_state_get_descriptors": 0}}]}
    with pytest.raises(RuntimeError, match="descriptor evidence"):
        runner.validate_prefetch_evidence(options, audits)
    options.hidden_state_prefetch = False
    audits["decode"][0]["kvio_get_stats"]["hidden_state_get_descriptors"] = 1
    with pytest.raises(RuntimeError, match="Disabled"):
        runner.validate_prefetch_evidence(options, audits)


def write_device_batch(options, capacity=2):
    options.max_num_seqs = capacity
    options.request_scenarios = options.model.parent / "device-batch.json"
    source = {
        "client_concurrency": 1,
        "max_num_seqs": capacity,
        "requests": [
            {"request_id": f"child-{index}", "prompt_tokens": 2177 + 128 * index, "output_tokens": 128, "group": 0}
            for index in range(capacity)
        ],
    }
    options.request_scenarios.write_text(json.dumps(source))
    return source


def device_batch_step(plan, response_id="cmpl-measured"):
    children = [f"{response_id}-{number}" for number in range(len(plan["requests"]))]
    return {
        "rank": 0,
        "step": 7,
        "model_forward_completed": True,
        "scheduled_tokens": {child: 1 for child in children},
        "input_request_ids": children,
        "decode_request_ids": children,
        "computed_tokens": {
            child: {"computed": request["prompt_tokens"] + 3, "prompt": request["prompt_tokens"]}
            for child, request in zip(children, plan["requests"])
        },
        "total_scheduled_tokens": len(children),
    }


def measured_batch_baseline(runner, options):
    baseline = resident_baseline(options)
    plan = runner.request_plan(options)
    baseline["config"].update(
        prompt_tokens=None, output_tokens=None, rounds=len(plan["requests"]), **runner.plan_provenance(options)
    )
    baseline["rounds"] = [
        {
            "round": number,
            **request,
            "prompt_token_ids": [number + 1] * request["prompt_tokens"],
            "output_token_ids": [number + 7] * request["output_tokens"],
        }
        for number, request in enumerate(plan["requests"])
    ]
    submission = runner.batch_submission(
        runner.request_groups(plan)[0],
        {"id": "cmpl-measured", "choices": [{"index": i} for i in range(len(plan["requests"]))]},
    )
    baseline["device_batch_evidence"] = runner.attach_batch_steps(plan, [submission], [device_batch_step(plan)])
    options.baseline_results.write_text(json.dumps(baseline))
    return baseline


@pytest.mark.parametrize("capacity", [2, 4])
@pytest.mark.parametrize("mtp", [0, 3])
def test_device_batch_launch_budgets_cover_all_actual_request_rows(runner, options, capacity, mtp):
    write_device_batch(options, capacity)
    options.mtp_tokens, options.decode_eager, options.prepare_only = mtp, False, True
    run, config = runner.prepare(options)
    plan = config["request_scenarios"]
    assert plan["execution_scope"] == "local_same_step_device_batch"
    assert plan["admission_policy"] == "single_http_prompt_batch"
    assert plan["client_concurrency"] == 1 and plan["max_num_seqs"] == capacity
    for role in ("prefill", "decode"):
        args = config["commands"][role]
        assert args[args.index("--max-num-seqs") + 1] == str(capacity)
        assert args[args.index("--num-gpu-blocks-override") + 1] == str(capacity * 64 + 8)
    args = config["commands"]["decode"]
    assert args[args.index("--max-num-batched-tokens") + 1] == str(capacity * (mtp + 1))
    assert json.loads(args[args.index("--compilation-config") + 1])["cudagraph_capture_sizes"] == [
        n * (mtp + 1) for n in range(1, capacity + 1)
    ]
    assert "install_device_batch_audit" in (run / "decode/bootstrap/sitecustomize.py").read_text()
    assert "install_device_batch_audit" not in (run / "prefill/bootstrap/sitecustomize.py").read_text()


@pytest.mark.parametrize(
    "failure", ["capacity", "no_full_group", "too_many", "http_clients", "different_limits", "multi_card"]
)
def test_invalid_device_batch_scope_is_rejected_before_launch(runner, options, failure):
    source = write_device_batch(options)
    if failure == "capacity":
        options.max_num_seqs = source["max_num_seqs"] = 3
    elif failure == "no_full_group":
        source["requests"][1]["group"] = 1
    elif failure == "too_many":
        source["requests"].append({**source["requests"][0], "request_id": "third"})
    elif failure == "http_clients":
        source["client_concurrency"] = 2
    elif failure == "different_limits":
        source["requests"][1]["output_tokens"] = 64
    else:
        options.decode_devices = "1,2"
    options.request_scenarios.write_text(json.dumps(source))
    with pytest.raises(ValueError):
        runner.prepare(options)
    assert not options.output.exists()


@pytest.mark.parametrize("capacity", [2, 4])
def test_same_batch_resident_golden_requires_every_child_and_actual_local_step(runner, options, capacity):
    write_device_batch(options, capacity)
    baseline = measured_batch_baseline(runner, options)
    assert runner.load_baseline(options) == baseline


@pytest.mark.parametrize(
    "failure", ["missing", "queue_only", "wrong_child", "prefill", "split_step", "wrong_prompt", "not_resident"]
)
def test_batch_golden_rejects_queue_and_partial_or_unrelated_forward_evidence(runner, options, failure):
    write_device_batch(options)
    baseline = measured_batch_baseline(runner, options)
    evidence = baseline["device_batch_evidence"]
    step = evidence[0]["runner_step"]
    if failure == "missing":
        baseline.pop("device_batch_evidence")
    elif failure == "queue_only":
        evidence[0]["runner_step"] = {"running": 1, "waiting": 1}
    elif failure == "wrong_child":
        evidence[0]["external_request_ids"][0] = "cmpl-other-0"
    elif failure == "prefill":
        step["decode_request_ids"] = []
    elif failure == "split_step":
        step["scheduled_tokens"].pop("cmpl-measured-1")
    elif failure == "wrong_prompt":
        step["computed_tokens"]["cmpl-measured-0"]["prompt"] = 1
    else:
        baseline.pop("reference_backend")
        baseline["config"].update(sparse_offload=False, kv_connector=None)
        baseline["config"].pop("reference_backend")
    options.baseline_results.write_text(json.dumps(baseline))
    with pytest.raises(ValueError):
        runner.load_baseline(options)


def test_old_single_request_golden_cannot_be_used_for_device_batch(runner, options):
    resident_baseline(options)
    write_device_batch(options)
    with pytest.raises(ValueError, match="provenance"):
        runner.load_baseline(options)


@pytest.mark.parametrize("capacity", [2, 4])
def test_device_batch_posts_one_prompt_list_and_maps_exact_choice_indices(runner, options, monkeypatch, capacity):
    write_device_batch(options, capacity)
    baseline = measured_batch_baseline(runner, options)
    run, _ = runner.prepare(options)
    step = device_batch_step(runner.request_plan(options), "cmpl-live")
    (run / "decode/batch-steps-dp0.jsonl").write_text(json.dumps(step) + "\n")
    calls = []

    def post(url, body):
        calls.append((url, body))
        return {
            "id": "cmpl-live",
            "choices": [
                {"index": i, "token_ids": record["output_token_ids"]}
                for i, record in reversed(list(enumerate(baseline["rounds"])))
            ],
        }

    monkeypatch.setattr(runner, "post", post)
    records = runner.run_requests(options, run)
    assert len(calls) == 1 and len(calls[0][1]["prompt"]) == capacity
    assert calls[0][1]["prompt"] == [record["prompt_token_ids"] for record in baseline["rounds"]]
    assert [record["round"] for record in records] == list(range(capacity))
    assert all(record["tokens_match"] for record in records)
    evidence = json.loads((run / "device-batch-evidence.json").read_text())
    runner.validate_device_batch_evidence(runner.request_plan(options), evidence)
    assert json.loads((run / "queue-evidence.json").read_text()) == []


@pytest.mark.parametrize("indices", [[0, 0], [0], [0, 2], [False, 1]])
def test_duplicate_missing_or_invalid_batch_choices_are_not_silently_reordered(runner, indices):
    with pytest.raises(ValueError):
        runner.batch_choices({"id": "cmpl-live", "choices": [{"index": value} for value in indices]}, 2)


def test_batch_observer_records_completed_real_input_without_device_reads(runner, tmp_path):
    from online_pd_batch import _observe_runner

    result = object()
    identifiers = ["cmpl-live-0-12345678", "cmpl-live-1-12345678"]

    class Runner:
        def execute_model(self, scheduler_output):
            self.execute_model_state = object()
            return result

    _observe_runner(Runner, tmp_path)
    worker = Runner()
    worker.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(data_parallel_rank=0))
    worker.input_batch = SimpleNamespace(req_ids=identifiers)
    worker.requests = {
        identifier: SimpleNamespace(num_computed_tokens=2200, prompt_token_ids=[7] * 2177) for identifier in identifiers
    }
    output = SimpleNamespace(
        num_scheduled_tokens={identifier: 1 for identifier in identifiers}, total_num_scheduled_tokens=2
    )
    assert worker.execute_model(output) is result
    records = runner.read_batch_steps(tmp_path)
    assert len(records) == 1 and records[0]["model_forward_completed"] is True
    assert records[0]["decode_request_ids"] == ["cmpl-live-0", "cmpl-live-1"]
    assert records[0]["computed_tokens"]["cmpl-live-1"] == {"computed": 2200, "prompt": 2177}


def test_empty_connector_poll_is_not_reported_as_a_completed_batch_forward(runner, tmp_path):
    from online_pd_batch import _observe_runner

    class Runner:
        execute_model_state = None

        def execute_model(self, scheduler_output):
            return None

    _observe_runner(Runner, tmp_path)
    assert Runner().execute_model(SimpleNamespace(num_scheduled_tokens={}, total_num_scheduled_tokens=0)) is None
    assert runner.read_batch_steps(tmp_path) == []


@pytest.mark.parametrize("failure", ["put_calls", "put_descriptors", "put_bytes", "legacy_only", "legacy_mismatch"])
def test_online_acceptance_requires_new_descriptor_put_not_old_copy_counters(runner, tmp_path, failure):
    make_audits(tmp_path)
    path = tmp_path / "decode/worker-dp0.json"
    audit = json.loads(path.read_text())
    stats = audit["kvio_get_stats"]
    if failure == "legacy_only":
        for name in ("put_calls", "put_descriptors", "put_bytes"):
            stats.pop(name)
        stats.update(urma_writeback_planes=2, urma_writeback_bytes=128)
    elif failure == "legacy_mismatch":
        stats.update(urma_writeback_planes=2, urma_writeback_bytes=256)
    else:
        stats[failure] = 0
    path.write_text(json.dumps(audit))
    with pytest.raises(RuntimeError, match="PUT|writeback"):
        runner.validate_audits(tmp_path, 3)


def test_descriptor_put_aliases_may_be_compared_but_are_not_extra_evidence(runner, tmp_path):
    make_audits(tmp_path)
    audits = runner.validate_audits(tmp_path, 3)
    audits["decode"][0]["kvio_get_stats"].update(urma_writeback_planes=2, urma_writeback_bytes=128)
    assert runner.validate_put_evidence(audits)["put_bytes"] == 128


def mtp_evidence_fixture():
    rounds = [{"round": 0, "response_id": "cmpl-formal", "choice_index": 0}]
    row = {
        "rank": 0,
        "step": 1,
        "internal_request_id": "cmpl-formal-0-12345678",
        "external_request_id": "cmpl-formal-0",
        "scheduled_draft_count": 3,
        "scheduled_draft_ids": [11, 22, 33],
        "sampled_width_including_bonus": 2,
        "sampled_token_ids": [11, 99],
        "accepted_draft_tokens": 1,
    }
    evidence = {
        "formal_request_ids": ["cmpl-formal-0"],
        "sampling_rows": [row],
        "accepted_draft_tokens": 1,
        "metrics_delta": {
            "vllm:spec_decode_num_drafts_total": 1,
            "vllm:spec_decode_num_draft_tokens_total": 3,
            "vllm:spec_decode_num_accepted_tokens_total": 1,
            "vllm:request_decode_time_seconds_count": 1,
        },
    }
    return rounds, evidence


def test_positive_mtp_flag_requires_actual_mtp_before_prepare(runner, options):
    options.require_mtp_acceptance = True
    with pytest.raises(ValueError, match="requires actual MTP"):
        runner.prepare(options)
    assert not options.output.exists()


def test_positive_mtp_audit_is_explicit_and_does_not_change_sampling_flags(runner, options):
    options.require_mtp_acceptance, options.mtp_tokens, options.prepare_only = True, 3, True
    expected = runner.server_arguments(options, "decode")
    run, config = runner.prepare(options)
    assert config["commands"]["decode"] == expected
    assert "install_mtp_sampling_audit" in (run / "decode/bootstrap/sitecustomize.py").read_text()
    assert "install_mtp_sampling_audit" not in (run / "prefill/bootstrap/sitecustomize.py").read_text()


def test_required_mtp_reference_must_itself_have_positive_real_acceptance(runner, options):
    options.require_mtp_acceptance, options.mtp_tokens, options.rounds = True, 3, 1
    baseline = resident_baseline(options)
    with pytest.raises(ValueError, match="MTP"):
        runner.load_baseline(options)
    rounds, evidence = mtp_evidence_fixture()
    baseline["rounds"][0].update(rounds[0])
    baseline["mtp_acceptance_evidence"] = evidence
    options.baseline_results.write_text(json.dumps(baseline))
    assert runner.load_baseline(options) == baseline


@pytest.mark.parametrize(
    "failure",
    ["bonus_only", "too_many", "wrong_prefix", "wrong_request", "duplicate", "metrics", "decode_count", "width"],
)
def test_positive_mtp_rejects_bonus_other_requests_and_unverified_acceptance(runner, failure):
    rounds, evidence = mtp_evidence_fixture()
    row = evidence["sampling_rows"][0]
    if failure == "bonus_only":
        row.update(sampled_width_including_bonus=1, sampled_token_ids=[99], accepted_draft_tokens=0)
    elif failure == "too_many":
        row.update(sampled_width_including_bonus=5, sampled_token_ids=[11, 22, 33, 44, 55], accepted_draft_tokens=4)
    elif failure == "wrong_prefix":
        row["sampled_token_ids"] = [98, 99]
    elif failure == "wrong_request":
        row["external_request_id"] = "cmpl-other-0"
    elif failure == "duplicate":
        evidence["sampling_rows"].append(dict(row))
    elif failure == "metrics":
        evidence["metrics_delta"]["vllm:spec_decode_num_accepted_tokens_total"] = 2
    elif failure == "decode_count":
        evidence["metrics_delta"]["vllm:request_decode_time_seconds_count"] = 2
    else:
        row["sampled_width_including_bonus"] = 3
    with pytest.raises(ValueError, match="MTP"):
        runner.validate_mtp_acceptance(evidence, rounds)


def test_formal_mtp_metrics_exclude_warmup_cancel_and_recovery_request_ids(runner, options, tmp_path):
    from online_pd_mtp import finish_mtp_acceptance

    rounds, evidence = mtp_evidence_fixture()
    (tmp_path / "decode").mkdir()
    extra = {**evidence["sampling_rows"][0], "external_request_id": "cmpl-cancel-0"}
    (tmp_path / "decode/mtp-sampling-dp0.jsonl").write_text(
        "\n".join(json.dumps(row) for row in [extra, *evidence["sampling_rows"]]) + "\n"
    )
    before = {name: 7 for name in evidence["metrics_delta"]}
    after = {name: before[name] + value for name, value in evidence["metrics_delta"].items()}
    result = finish_mtp_acceptance(options, tmp_path, rounds, before, metrics_reader=lambda *args: after)
    assert result["accepted_draft_tokens"] == 1
    assert result["sampling_rows"] == evidence["sampling_rows"]
    assert (tmp_path / "mtp-acceptance.json").is_file()


def test_mtp_sampling_observer_uses_cpu_result_request_order_and_excludes_bonus(runner, tmp_path):
    from online_pd_mtp import _observe_sampling

    first, second = "cmpl-first-0-12345678", "cmpl-second-0-12345678"
    result = SimpleNamespace(req_ids=[second, first], sampled_token_ids=[[9], [11, 99]])

    class Runner:
        use_async_scheduling = False

        def sample_tokens(self):
            self.execute_model_state = None
            return result

    _observe_sampling(Runner, tmp_path)
    worker = Runner()
    worker.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(data_parallel_rank=0))
    worker.execute_model_state = SimpleNamespace(
        scheduler_output=SimpleNamespace(scheduled_spec_decode_tokens={first: [11, 22, 33], second: [4, 5, 6]})
    )
    assert worker.sample_tokens() is result
    rows = [json.loads(line) for line in (tmp_path / "mtp-sampling-dp0.jsonl").read_text().splitlines()]
    assert [row["external_request_id"] for row in rows] == ["cmpl-second-0", "cmpl-first-0"]
    assert [row["accepted_draft_tokens"] for row in rows] == [0, 1]
    assert rows[1]["scheduled_draft_ids"] == [11, 22, 33]


def test_batch_and_mtp_import_observers_compose_on_one_runner_import(runner, monkeypatch):
    import online_pd_audit as audit

    monkeypatch.delitem(sys.modules, audit.RUNNER_MODULE, raising=False)
    monkeypatch.setattr(
        sys, "meta_path", [finder for finder in sys.meta_path if not hasattr(finder, "kvio_benchmark_runner_observers")]
    )
    calls = []

    class Loader:
        def create_module(self, spec):
            return None

        def exec_module(self, module):
            module.NPUModelRunner = type("Runner", (), {})
            calls.append("base")

    def find_spec(fullname, path=None):
        return importlib.util.spec_from_loader(fullname, Loader())

    monkeypatch.setattr(audit.importlib.machinery.PathFinder, "find_spec", find_spec)
    audit.install_runner_observer(lambda cls: calls.append("batch"))
    audit.install_runner_observer(lambda cls: calls.append("mtp"))
    finder = sys.meta_path[0]
    assert len(finder.kvio_benchmark_runner_observers) == 2
    spec = finder.find_spec(audit.RUNNER_MODULE)
    spec.loader.exec_module(SimpleNamespace())
    assert calls == ["base", "batch", "mtp"]


def test_mtp_schedule_padding_is_not_a_token_or_accepted_draft(runner):
    rounds, evidence = mtp_evidence_fixture()
    padding = {
        **evidence["sampling_rows"][0],
        "step": 0,
        "scheduled_draft_ids": [-1, -1, -1],
        "sampled_width_including_bonus": 1,
        "sampled_token_ids": [99],
        "accepted_draft_tokens": 0,
    }
    evidence["sampling_rows"].insert(0, padding)
    assert runner.validate_mtp_acceptance(evidence, rounds) is evidence
    padding.update(sampled_width_including_bonus=2, sampled_token_ids=[11, 99], accepted_draft_tokens=1)
    with pytest.raises(ValueError, match="prefix"):
        runner.validate_mtp_acceptance(evidence, rounds)


def test_unrecognized_negative_draft_tokens_do_not_count_as_padding(runner):
    rounds, evidence = mtp_evidence_fixture()
    evidence["sampling_rows"][0]["scheduled_draft_ids"][-1] = -2
    with pytest.raises(ValueError, match="Invalid"):
        runner.validate_mtp_acceptance(evidence, rounds)


def configure_tp2(options):
    return configure_tp(options, 2)


def configure_tp(options, size):
    options.tensor_parallel_size = size
    options.prefill_devices = ",".join(map(str, range(size)))
    options.decode_devices = ",".join(map(str, range(size, size * 2)))
    return options


def tp2_execution_fixture(topology, rounds):
    identifiers = [record["response_id"] + "-0" for record in rounds]
    return {
        "formal_request_ids": identifiers,
        "roles": {
            role: [
                {
                    "data_parallel_rank": 0,
                    "tensor_parallel_rank": tp,
                    "tensor_parallel_size": topology["tensor_parallel_size"],
                    "data_parallel_size": 1,
                    "request_ids": identifiers,
                    "completed_forward_steps": len(rounds),
                }
                for tp in range(topology["tensor_parallel_size"])
            ]
            for role in ("prefill", "decode")
        },
    }


def tp2_native_replay_fixture(topology, rounds):
    from online_pd_topology import NATIVE_REPLAY_OBSERVER

    return {
        "observer": NATIVE_REPLAY_OBSERVER,
        "formal_request_ids": [record["response_id"] + "-0" for record in rounds],
        "decode": [
            {**record, "native_replay_calls": len(rounds), "graph_ids": [1000 + record["tensor_parallel_rank"]]}
            for record in tp2_execution_fixture(topology, rounds)["roles"]["decode"]
        ],
    }


def tp2_baseline(runner, options, *, tp_size=2):
    configure_tp(options, tp_size)
    options.rounds = 1
    baseline = resident_baseline(options)
    topology = runner.parallel_topology(options)
    baseline["config"]["parallel_topology"] = topology
    baseline["rounds"][0].update(response_id="cmpl-tp2", choice_index=0)
    baseline["tp_execution_evidence"] = tp2_execution_fixture(topology, baseline["rounds"])
    if not options.decode_eager:
        baseline["tp_native_replay_evidence"] = tp2_native_replay_fixture(topology, baseline["rounds"])
    options.baseline_results.write_text(json.dumps(baseline))
    return baseline


def test_tp2_roles_use_one_dp_group_and_two_tp_shards(runner, options):
    configure_tp2(options)
    options.prepare_only = True
    run, config = runner.prepare(options)
    assert config["parallel_topology"] == {
        "tensor_parallel_size": 2,
        "prefill_data_parallel_size": 1,
        "decode_data_parallel_size": 1,
        "prefill_expert_parallel_size": 2,
        "decode_expert_parallel_size": 2,
        "enable_expert_parallel": True,
    }
    for role in ("prefill", "decode"):
        args = config["commands"][role]
        assert args[args.index("--tensor-parallel-size") + 1] == "2"
        assert args[args.index("--data-parallel-size") + 1] == "1"
        assert args[args.index("--data-parallel-size-local") + 1] == "1"
        assert "--enable-expert-parallel" in args and "--enforce-eager" in args
        assert "install_tp_execution_audit" in (run / role / "bootstrap/sitecustomize.py").read_text()


@pytest.mark.parametrize("failure", ["odd_cards", "extra_dp", "mtp", "batch"])
def test_tp2_first_stage_rejects_unverified_execution_combinations(runner, options, failure):
    configure_tp2(options)
    if failure == "odd_cards":
        options.decode_devices = "2,3,4"
    elif failure == "extra_dp":
        options.decode_devices = "2,3,4,5"
    elif failure == "mtp":
        options.mtp_tokens = 3
    else:
        options.max_num_seqs = 2
    with pytest.raises(ValueError):
        runner.prepare(options)
    assert not options.output.exists()


def test_tp1_golden_cannot_be_reused_for_tp2(runner, options):
    resident_baseline(options)
    configure_tp2(options)
    with pytest.raises(ValueError, match="provenance"):
        runner.load_baseline(options)


def test_matching_tp2_resident_golden_requires_whole_rank_forward_evidence(runner, options):
    baseline = tp2_baseline(runner, options)
    assert runner.load_baseline(options) == baseline


@pytest.mark.parametrize("failure", ["tp", "dp", "ep", "missing_rank", "missing_role", "wrong_request"])
def test_tp2_golden_rejects_wrong_parallelism_or_incomplete_tp_group(runner, options, failure):
    baseline = tp2_baseline(runner, options)
    topology = baseline["config"]["parallel_topology"]
    if failure == "tp":
        topology["tensor_parallel_size"] = 1
    elif failure == "dp":
        topology["decode_data_parallel_size"] = 2
    elif failure == "ep":
        topology["decode_expert_parallel_size"] = 4
    elif failure == "missing_rank":
        baseline["tp_execution_evidence"]["roles"]["decode"].pop()
    elif failure == "missing_role":
        baseline["tp_execution_evidence"]["roles"].pop("prefill")
    else:
        baseline["tp_execution_evidence"]["roles"]["decode"][1]["request_ids"] = ["cmpl-other-0"]
    options.baseline_results.write_text(json.dumps(baseline))
    with pytest.raises(ValueError):
        runner.load_baseline(options)


def make_tp2_audits(path, *, tp_size=2):
    for role in ("prefill", "decode"):
        (path / role).mkdir()
        for tp in range(tp_size):
            hashes = {"request/gen/0/indexer": f"indexer-tp{tp}", "request/gen/0/scale": f"scale-tp{tp}"}
            if tp == 0:
                hashes.update({"request/gen/0/k": "main-k", "request/gen/0/v": "main-v"})
            audit = {
                "data_parallel_rank": 0,
                "tensor_parallel_rank": tp,
                "tensor_parallel_size": tp_size,
                "data_parallel_size": 1,
                "memfabric_modules": [],
                "complete": 1,
                "bytes": 64,
                "failed": 0,
                "component_hashes": hashes,
                "active_requests": 0,
            }
            if role == "decode":
                audit.update(
                    owned_blocks=0,
                    kvio_get_stats={
                        "get_descriptors": 4,
                        "put_calls": 1 if tp == 0 else 0,
                        "put_descriptors": 2 if tp == 0 else 0,
                        "put_bytes": 128 if tp == 0 else 0,
                    },
                    shared_store_identity={
                        "st_dev": 1,
                        "st_ino": 99,
                        "size": 4096,
                        "payload_bytes": 2048,
                        "device_address": 10000 + tp * 8192,
                        "host_address": 20000 + tp * 8192,
                    },
                )
            else:
                audit.update(sessions=0, progress_entries=0, cancelled_requests=0)
            (path / role / f"worker-dp0-tp{tp}.json").write_text(json.dumps(audit))


def test_tp2_hashes_are_rank_scoped_with_main_owner_and_rank_local_indexers(runner, options, tmp_path):
    configure_tp2(options)
    make_tp2_audits(tmp_path)
    audits = runner.validate_audits(tmp_path, 1, topology=runner.parallel_topology(options))
    assert len(audits["prefill"]) == len(audits["decode"]) == 2
    assert runner.validate_put_evidence(audits, topology=runner.parallel_topology(options))["put_bytes"] == 128


@pytest.mark.parametrize(
    "failure",
    [
        "missing_rank",
        "duplicate_rank",
        "hash",
        "scale",
        "nonowner_main",
        "owner_main",
        "get",
        "put_owner",
        "put_nonowner",
        "complete",
    ],
)
def test_tp2_cannot_hide_missing_rank_component_or_failed_owner_by_merging_counts(runner, options, tmp_path, failure):
    configure_tp2(options)
    make_tp2_audits(tmp_path)
    path = tmp_path / "decode/worker-dp0-tp1.json"
    audit = json.loads(path.read_text())
    if failure == "missing_rank":
        path.unlink()
    elif failure == "duplicate_rank":
        (tmp_path / "decode/worker-duplicate.json").write_text(json.dumps(audit))
        (tmp_path / "decode/worker-dp0-tp9.json").write_text(json.dumps(audit))
    elif failure == "hash":
        audit["component_hashes"]["request/gen/0/indexer"] = "wrong"
    elif failure == "scale":
        audit["component_hashes"].pop("request/gen/0/scale")
    elif failure == "nonowner_main":
        audit["component_hashes"]["request/gen/0/k"] = "main-k"
    elif failure in ("owner_main", "put_owner"):
        path = tmp_path / "decode/worker-dp0-tp0.json"
        audit = json.loads(path.read_text())
        if failure == "owner_main":
            audit["component_hashes"].pop("request/gen/0/k")
        else:
            audit["kvio_get_stats"]["put_bytes"] = 0
    elif failure == "get":
        audit["kvio_get_stats"]["get_descriptors"] = 0
    elif failure == "put_nonowner":
        audit["kvio_get_stats"].update(put_calls=1, put_descriptors=1, put_bytes=64)
    else:
        audit["complete"] = 0
    if failure != "missing_rank":
        path.write_text(json.dumps(audit))
    with pytest.raises(RuntimeError):
        runner.validate_audits(tmp_path, 1, topology=runner.parallel_topology(options))


def test_tp_worker_audit_names_do_not_overwrite_other_tp_rank(runner, tmp_path, monkeypatch):
    module = ModuleType(runner.WORKER_MODULE)

    class Worker:
        def __init__(self, rank):
            self.tp_rank = rank
            self.vllm_config = SimpleNamespace(
                parallel_config=SimpleNamespace(data_parallel_rank=0, data_parallel_size=1, tensor_parallel_size=2)
            )

        def audit_state(self):
            return {"tp_rank": self.tp_rank, "component_hashes": {}}

        def get_finished(self):
            return set(), set()

    module.KVIOPDProducerWorker = Worker
    monkeypatch.setitem(sys.modules, runner.WORKER_MODULE, module)
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    runner.install_online_audit("prefill", tmp_path)
    for tp in range(2):
        Worker(tp).get_finished()
        record = json.loads((tmp_path / f"worker-dp0-tp{tp}.json").read_text())
        assert record["tensor_parallel_rank"] == tp and record["tensor_parallel_size"] == 2
    assert not (tmp_path / "worker-dp0.json").exists()


@pytest.mark.parametrize("failure", ["missing", "inode", "device", "size", "zero_size"])
def test_tp2_requires_shared_physical_cold_segment_not_just_matching_paths(runner, options, tmp_path, failure):
    configure_tp2(options)
    make_tp2_audits(tmp_path)
    path = tmp_path / "decode/worker-dp0-tp1.json"
    audit = json.loads(path.read_text())
    if failure == "missing":
        audit.pop("shared_store_identity")
    elif failure == "zero_size":
        audit["shared_store_identity"]["size"] = 0
    else:
        key = {"inode": "st_ino", "device": "st_dev", "size": "size"}[failure]
        audit["shared_store_identity"][key] += 1
    path.write_text(json.dumps(audit))
    with pytest.raises(RuntimeError, match="shared|physical"):
        runner.validate_audits(tmp_path, 1, topology=runner.parallel_topology(options))


def test_shared_store_identity_allows_distinct_per_process_virtual_addresses(runner, options, tmp_path):
    configure_tp2(options)
    make_tp2_audits(tmp_path)
    audits = runner.validate_audits(tmp_path, 1, topology=runner.parallel_topology(options))
    evidence = runner.validate_shared_store_identity(audits["decode"], runner.parallel_topology(options))
    assert evidence == {"dp0": {"st_dev": 1, "st_ino": 99, "size": 4096}}
    addresses = [record["shared_store_identity"]["device_address"] for record in audits["decode"]]
    assert len(set(addresses)) == 2


def test_decode_worker_audit_records_actual_shared_store_backing_identity(runner, tmp_path, monkeypatch):
    module = ModuleType(runner.WORKER_MODULE)
    identity = {
        "st_dev": 1,
        "st_ino": 99,
        "size": 4096,
        "payload_bytes": 2048,
        "device_address": 10000,
        "host_address": 20000,
    }

    class Worker:
        def __init__(self):
            self.tp_rank = 0
            self.vllm_config = SimpleNamespace(
                parallel_config=SimpleNamespace(data_parallel_rank=0, data_parallel_size=1, tensor_parallel_size=2)
            )
            self.offload_manager = SimpleNamespace(
                native_storage=SimpleNamespace(
                    stats={"get_descriptors": 1}, shared_store=SimpleNamespace(audit_identity=identity)
                )
            )

        def audit_state(self):
            return {"tp_rank": 0, "component_hashes": {}}

        def get_finished(self):
            return set(), set()

    module.KVIOPDConsumerWorker = Worker
    monkeypatch.setitem(sys.modules, runner.WORKER_MODULE, module)
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    runner.install_online_audit("decode", tmp_path)
    Worker().get_finished()
    record = json.loads((tmp_path / "worker-dp0-tp0.json").read_text())
    assert record["shared_store_identity"] == identity


def test_tp_forward_observer_requires_both_roles_and_every_actual_rank(runner, options, tmp_path):
    from online_pd_topology import _observe_tp_forward, collect_tp_execution_evidence

    configure_tp2(options)
    topology = runner.parallel_topology(options)
    identifier, result = "cmpl-tp2-0-12345678", object()
    for role in ("prefill", "decode"):
        destination = tmp_path / role
        assert not destination.exists()

        class Runner:
            def execute_model(self, scheduler_output):
                self.execute_model_state = object()
                return result

        _observe_tp_forward(Runner, destination)
        for tp in range(2):
            worker = Runner()
            worker.tp_rank = tp
            worker.vllm_config = SimpleNamespace(
                parallel_config=SimpleNamespace(data_parallel_rank=0, tensor_parallel_size=2, data_parallel_size=1)
            )
            worker.input_batch = SimpleNamespace(req_ids=[identifier])
            assert (
                worker.execute_model(
                    SimpleNamespace(num_scheduled_tokens={identifier: 1}, total_num_scheduled_tokens=1)
                )
                is result
            )
    rounds = [{"response_id": "cmpl-tp2", "choice_index": 0}]
    evidence = collect_tp_execution_evidence(tmp_path, topology, rounds)
    assert len(evidence["roles"]["prefill"]) == len(evidence["roles"]["decode"]) == 2
    (tmp_path / "decode/tp-forwards-dp0-tp1.jsonl").unlink()
    with pytest.raises(ValueError, match="every DP/TP rank"):
        collect_tp_execution_evidence(tmp_path, topology, rounds)


def test_tp2_full_launch_preserves_eager_producer_and_installs_decode_native_observer(runner, options):
    configure_tp2(options)
    options.decode_eager, options.prepare_only = False, True
    run, config = runner.prepare(options)
    prefill, decode = (config["commands"][role] for role in ("prefill", "decode"))
    assert "--enforce-eager" in prefill and "--enforce-eager" not in decode
    compilation = json.loads(decode[decode.index("--compilation-config") + 1])
    assert compilation == {"mode": 3, "cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1]}
    assert "native_replay=False" in (run / "prefill/bootstrap/sitecustomize.py").read_text()
    assert "native_replay=True" in (run / "decode/bootstrap/sitecustomize.py").read_text()


def test_tp2_full_golden_requires_actual_per_rank_native_replay(runner, options):
    options.decode_eager = False
    baseline = tp2_baseline(runner, options)
    assert runner.load_baseline(options) == baseline


@pytest.mark.parametrize("tp", [1, 2])
@pytest.mark.parametrize("mode", [0, 3])
def test_compilation_mode_is_explicit_without_enabling_eager_decode(runner, options, tp, mode):
    if tp == 2:
        configure_tp2(options)
    options.decode_eager, options.prepare_only, options.compilation_mode = False, True, mode
    run, config = runner.prepare(options)
    assert config["compilation_mode"] == runner.plan_provenance(options)["compilation_mode"] == mode
    decoder = config["commands"]["decode"]
    graph = json.loads(decoder[decoder.index("--compilation-config") + 1])
    assert graph == {"mode": mode, "cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1]}
    assert "--enforce-eager" not in decoder
    producer = config["commands"]["prefill"]
    assert "--enforce-eager" in producer
    assert json.loads(producer[producer.index("--compilation-config") + 1]) == {
        "cudagraph_mode": "NONE",
        "cudagraph_capture_sizes": [],
    }
    assert json.loads((run / "config.json").read_text())["compilation_mode"] == mode


@pytest.mark.parametrize("tp", [1, 2])
@pytest.mark.parametrize("requested,recorded", [(0, 0), (3, 3), (0, 3), (3, 0), (0, None), (3, None)])
def test_compilation_mode_provenance_rejects_different_golden_and_limits_legacy_to_three(
    runner, options, tp, requested, recorded
):
    options.decode_eager, options.compilation_mode = False, requested
    baseline = tp2_baseline(runner, options) if tp == 2 else resident_baseline(options)
    if recorded is not None:
        baseline["config"]["compilation_mode"] = recorded
    else:
        baseline["config"].pop("compilation_mode", None)
    options.baseline_results.write_text(json.dumps(baseline))
    if requested == (3 if recorded is None else recorded):
        assert runner.load_baseline(options) == baseline
    else:
        with pytest.raises(ValueError, match="compilation_mode"):
            runner.load_baseline(options)


@pytest.mark.parametrize("mode", [-1, 1, 2, True, "0"])
def test_compilation_mode_rejects_unsupported_or_noninteger_values(runner, options, mode):
    options.compilation_mode = mode
    with pytest.raises(ValueError, match="compilation-mode"):
        runner.prepare(options)
    assert not options.output.exists()


@pytest.mark.parametrize("mode", [0, 3])
def test_cli_compilation_mode_prepares_without_starting_services(runner, options, monkeypatch, mode):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT),
            "--model",
            str(options.model),
            "--output",
            str(options.output),
            "--prepare-only",
            "--compilation-mode",
            str(mode),
        ],
    )
    runner.main()
    config = json.loads((options.output / "config.json").read_text())
    assert config["compilation_mode"] == mode
    assert not (options.output / "prefill.pid").exists()


@pytest.mark.parametrize(
    "failure", ["missing", "missing_rank", "wrong_request", "zero_calls", "no_graph", "bool_graph", "observer", "eager"]
)
def test_tp2_full_golden_cannot_use_global_labels_or_partial_native_replay(runner, options, failure):
    options.decode_eager = False
    baseline = tp2_baseline(runner, options)
    evidence = baseline["tp_native_replay_evidence"]
    if failure == "missing":
        baseline.pop("tp_native_replay_evidence")
    elif failure == "missing_rank":
        evidence["decode"].pop()
    elif failure == "wrong_request":
        evidence["decode"][1]["request_ids"] = ["cmpl-warmup-0"]
    elif failure == "zero_calls":
        evidence["decode"][1]["native_replay_calls"] = 0
    elif failure in ("no_graph", "bool_graph"):
        evidence["decode"][1]["graph_ids"] = [] if failure == "no_graph" else [True]
    elif failure == "observer":
        evidence["observer"] = "decode.log:Replaying aclgraph"
    else:
        baseline["config"]["decode_eager"] = True
    options.baseline_results.write_text(json.dumps(baseline))
    with pytest.raises(ValueError):
        runner.load_baseline(options)


def write_tp2_forward_fixture(path, topology, rounds):
    from online_pd_topology import NATIVE_REPLAY_OBSERVER

    for role, records in tp2_execution_fixture(topology, rounds)["roles"].items():
        (path / role).mkdir()
        for record in records:
            row = {**record, "model_forward_completed": True}
            if role == "decode":
                row["native_graph_replays"] = [
                    {
                        "observer": NATIVE_REPLAY_OBSERVER,
                        "graph_id": 1000 + record["tensor_parallel_rank"],
                        "runtime_mode": "FULL",
                        "capturing": False,
                        "native_replay_completed": True,
                    }
                ]
            (path / role / f"tp-forwards-dp0-tp{record['tensor_parallel_rank']}.jsonl").write_text(
                json.dumps(row) + "\n"
            )


def test_tp2_native_replay_collector_requires_every_formal_request_on_both_ranks(runner, options, tmp_path):
    configure_tp2(options)
    topology = runner.parallel_topology(options)
    rounds = [{"response_id": "cmpl-formal", "choice_index": 0}]
    write_tp2_forward_fixture(tmp_path, topology, rounds)
    evidence = runner.collect_tp_native_replay_evidence(tmp_path, topology, rounds)
    assert [record["native_replay_calls"] for record in evidence["decode"]] == [1, 1]
    assert evidence["decode"][1]["graph_ids"] == [1001]
    extra = [{"response_id": "cmpl-another", "choice_index": 0}]
    with pytest.raises(ValueError, match="Every TP rank"):
        runner.collect_tp_native_replay_evidence(tmp_path, topology, rounds + extra)


@pytest.mark.parametrize("failure", ["missing", "capture", "eager", "incomplete", "graph_id", "observer", "warmup"])
def test_tp2_native_replay_collector_rejects_capture_eager_and_incomplete_calls(runner, options, tmp_path, failure):
    configure_tp2(options)
    topology = runner.parallel_topology(options)
    rounds = [{"response_id": "cmpl-formal", "choice_index": 0}]
    write_tp2_forward_fixture(tmp_path, topology, rounds)
    path = tmp_path / "decode/tp-forwards-dp0-tp1.jsonl"
    row = json.loads(path.read_text())
    event = row["native_graph_replays"][0]
    if failure == "missing":
        row.pop("native_graph_replays")
    elif failure == "capture":
        event["capturing"] = True
    elif failure == "eager":
        event["runtime_mode"] = "NONE"
    elif failure == "incomplete":
        event["native_replay_completed"] = False
    elif failure == "graph_id":
        event["graph_id"] = 0
    elif failure == "observer":
        event["observer"] = "Replaying aclgraph"
    else:
        # A prior warmup request's replay cannot qualify a formal request.
        warmup = {**row, "request_ids": ["cmpl-warmup-0"]}
        row["native_graph_replays"] = []
        path.write_text(json.dumps(warmup) + "\n" + json.dumps(row) + "\n")
    if failure != "warmup":
        path.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError):
        runner.collect_tp_native_replay_evidence(tmp_path, topology, rounds)


@pytest.mark.parametrize(
    "scenario", ["full", "capture", "eager", "piecewise", "no_state", "replay_error", "forward_error"]
)
def test_native_observer_counts_successful_graph_replay_inside_completed_formal_forward(tmp_path, scenario):
    from online_pd_topology import NATIVE_REPLAY_OBSERVER, _observe_tp_forward

    context = SimpleNamespace(cudagraph_runtime_mode=SimpleNamespace(name="FULL"), capturing=False)

    class Graph:
        def replay(self):
            if scenario == "replay_error":
                raise RuntimeError("native replay failed")
            return "native-result"

    graph = Graph()

    class Runner:
        def execute_model(self, scheduler_output):
            assert graph.replay() == "native-result"
            if scenario == "forward_error":
                raise RuntimeError("model forward failed")
            self.execute_model_state = None if scenario == "no_state" else object()
            return "model-result"

    _observe_tp_forward(Runner, tmp_path, graph_cls=Graph, forward_context=lambda: context)
    worker = Runner()
    worker.tp_rank = 1
    worker.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_rank=0, tensor_parallel_size=2, data_parallel_size=1)
    )
    worker.input_batch = SimpleNamespace(req_ids=["cmpl-formal-0-12345678"])
    if scenario == "capture":
        context.capturing = True
    elif scenario in ("eager", "piecewise"):
        context.cudagraph_runtime_mode.name = "NONE" if scenario == "eager" else "PIECEWISE"
    scheduled = SimpleNamespace(num_scheduled_tokens={"cmpl-formal-0-12345678": 1}, total_num_scheduled_tokens=1)
    path = tmp_path / "tp-forwards-dp0-tp1.jsonl"
    if scenario.endswith("error"):
        with pytest.raises(RuntimeError, match="failed"):
            worker.execute_model(scheduled)
        assert not path.exists()
        return
    # Calls outside actual execute_model do not become formal replay evidence.
    assert graph.replay() == "native-result"
    assert worker.execute_model(scheduled) == "model-result"
    if scenario == "no_state":
        assert not path.exists()
        return
    row = json.loads(path.read_text())
    assert row["request_ids"] == ["cmpl-formal-0"]
    if scenario == "full":
        assert row["native_graph_replays"] == [
            {
                "observer": NATIVE_REPLAY_OBSERVER,
                "graph_id": id(graph),
                "runtime_mode": "FULL",
                "capturing": False,
                "native_replay_completed": True,
            }
        ]
    else:
        assert not row["native_graph_replays"]


@pytest.mark.parametrize("tp_size", [4, 8])
@pytest.mark.parametrize("mode", [0, 3])
@pytest.mark.parametrize("eager", [False, True])
def test_scaled_tp_commands_keep_symmetric_dp1_and_matching_compilation(runner, options, tp_size, mode, eager):
    configure_tp(options, tp_size)
    options.compilation_mode, options.decode_eager, options.prepare_only = mode, eager, True
    run, config = runner.prepare(options)
    topology = config["parallel_topology"]
    assert topology["tensor_parallel_size"] == tp_size
    for role in ("prefill", "decode"):
        assert topology[f"{role}_data_parallel_size"] == 1
        assert topology[f"{role}_expert_parallel_size"] == tp_size
        command = config["commands"][role]
        assert command[command.index("--tensor-parallel-size") + 1] == str(tp_size)
        assert command[command.index("--data-parallel-size") + 1] == "1"
        assert ("--enforce-eager" in command) == (role == "prefill" or eager)
    decoder = config["commands"]["decode"]
    graph = json.loads(decoder[decoder.index("--compilation-config") + 1])
    assert graph["mode"] == mode and graph["cudagraph_mode"] == ("NONE" if eager else "FULL_DECODE_ONLY")
    assert f"native_replay={not eager!r}" in (run / "decode/bootstrap/sitecustomize.py").read_text()


@pytest.mark.parametrize("tp_size", [4, 8])
@pytest.mark.parametrize("failure", ["extra_dp", "missing_card", "mtp", "batch"])
def test_scaled_tp_rejects_asymmetric_or_unverified_combinations(runner, options, tp_size, failure):
    configure_tp(options, tp_size)
    if failure == "extra_dp":
        options.decode_devices = ",".join(map(str, range(tp_size, 3 * tp_size)))
    elif failure == "missing_card":
        options.decode_devices = ",".join(map(str, range(tp_size, 2 * tp_size - 1)))
    elif failure == "mtp":
        options.mtp_tokens = 3
    else:
        options.max_num_seqs = 2
    with pytest.raises(ValueError):
        runner.prepare(options)
    assert not options.output.exists()


@pytest.mark.parametrize("tp_size", [2, 4, 8])
@pytest.mark.parametrize("failure", ["http", "proxy", "worker", "dp", "other_role", "overflow"])
def test_all_rank_connector_port_ranges_are_reserved(runner, options, tp_size, failure):
    configure_tp(options, tp_size)
    last_port = options.decode_kv_port + tp_size - 1
    if failure == "http":
        options.prefill_port = last_port
    elif failure == "proxy":
        options.proxy_port = last_port
    elif failure == "worker":
        options.prefill_worker_port = last_port
    elif failure == "dp":
        options.decode_dp_port = last_port
    elif failure == "other_role":
        options.prefill_kv_port = last_port
    else:
        options.decode_kv_port = 65536 - tp_size + 1
    with pytest.raises(ValueError, match="ports"):
        runner.prepare(options)
    assert not options.output.exists()


@pytest.mark.parametrize("tp_size", [4, 8])
@pytest.mark.parametrize("mode", [0, 3])
def test_scaled_tp_full_reference_requires_all_rank_native_replays(runner, options, tmp_path, tp_size, mode):
    options.decode_eager, options.compilation_mode = False, mode
    baseline = tp2_baseline(runner, options, tp_size=tp_size)
    baseline["config"]["compilation_mode"] = mode
    options.baseline_results.write_text(json.dumps(baseline))
    assert runner.load_baseline(options) == baseline
    topology, rounds = baseline["config"]["parallel_topology"], baseline["rounds"]
    forwards = tmp_path / "forwards"
    forwards.mkdir()
    write_tp2_forward_fixture(forwards, topology, rounds)
    replay = runner.collect_tp_native_replay_evidence(forwards, topology, rounds)
    assert len(replay["decode"]) == tp_size
    assert all(row["native_replay_calls"] > 0 for row in replay["decode"])
    baseline["tp_native_replay_evidence"]["decode"][-1]["request_ids"] = ["cmpl-warmup-0"]
    options.baseline_results.write_text(json.dumps(baseline))
    with pytest.raises(ValueError, match="Every Decode TP rank"):
        runner.load_baseline(options)
    (forwards / "decode" / f"tp-forwards-dp0-tp{tp_size - 1}.jsonl").unlink()
    with pytest.raises(ValueError, match="every DP/TP rank"):
        runner.collect_tp_native_replay_evidence(forwards, topology, rounds)


@pytest.mark.parametrize("tp_size", [4, 8])
@pytest.mark.parametrize("failure", ["tp", "dp", "ep", "mode", "missing_forward"])
def test_scaled_tp_reference_provenance_is_exact(runner, options, tp_size, failure):
    options.decode_eager, options.compilation_mode = False, 0
    baseline = tp2_baseline(runner, options, tp_size=tp_size)
    baseline["config"]["compilation_mode"] = 0
    topology = baseline["config"]["parallel_topology"]
    if failure == "tp":
        topology["tensor_parallel_size"] = 2
    elif failure == "dp":
        topology["decode_data_parallel_size"] = 2
    elif failure == "ep":
        topology["decode_expert_parallel_size"] = 2
    elif failure == "mode":
        baseline["config"]["compilation_mode"] = 3
    else:
        baseline["tp_execution_evidence"]["roles"]["prefill"].pop()
    options.baseline_results.write_text(json.dumps(baseline))
    with pytest.raises(ValueError):
        runner.load_baseline(options)


@pytest.mark.parametrize("tp_size", [4, 8])
def test_scaled_tp_cli_accepts_explicit_native_full_configuration(runner, options, monkeypatch, tp_size):
    configure_tp(options, tp_size)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT),
            "--model",
            str(options.model),
            "--output",
            str(options.output),
            "--tensor-parallel-size",
            str(tp_size),
            "--prefill-devices",
            options.prefill_devices,
            "--decode-devices",
            options.decode_devices,
            "--compilation-mode",
            "0",
            "--prepare-only",
        ],
    )
    runner.main()
    config = json.loads((options.output / "config.json").read_text())
    assert config["parallel_topology"]["tensor_parallel_size"] == tp_size
    assert config["compilation_mode"] == 0 and config["decode_eager"] is False
    assert not (options.output / "prefill.pid").exists()


@pytest.mark.parametrize("tp_size", [4, 8])
@pytest.mark.parametrize("failure", ["missing_rank", "hash", "inode", "nonowner_put", "zero_get", "owner_main"])
def test_scaled_tp_cannot_hide_one_rank_failure_in_totals(runner, options, tmp_path, tp_size, failure):
    configure_tp(options, tp_size)
    make_tp2_audits(tmp_path, tp_size=tp_size)
    topology = runner.parallel_topology(options)
    audits = runner.validate_audits(tmp_path, 1, topology=topology)
    assert len(audits["decode"]) == tp_size
    assert runner.validate_put_evidence(audits, topology=topology)["put_bytes"] == 128
    path = tmp_path / "decode" / f"worker-dp0-tp{tp_size - 1}.json"
    audit = json.loads(path.read_text())
    if failure == "missing_rank":
        path.unlink()
    elif failure == "hash":
        audit["component_hashes"]["request/gen/0/indexer"] = "wrong-last-rank"
    elif failure == "inode":
        audit["shared_store_identity"]["st_ino"] += 1
    elif failure == "nonowner_put":
        audit["kvio_get_stats"].update(put_calls=1, put_descriptors=1, put_bytes=64)
    elif failure == "zero_get":
        audit["kvio_get_stats"]["get_descriptors"] = 0
    else:
        path = tmp_path / "decode/worker-dp0-tp0.json"
        audit = json.loads(path.read_text())
        audit["component_hashes"].pop("request/gen/0/k")
    if failure != "missing_rank":
        path.write_text(json.dumps(audit))
    with pytest.raises(RuntimeError):
        runner.validate_audits(tmp_path, 1, topology=topology)


@pytest.mark.parametrize("tp_size", [2, 4, 8])
@pytest.mark.parametrize("hidden,indexshare", [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize("eager", [True, False])
def test_tp_prefetch_prepare_preserves_exact_flags_and_installs_acceptance_observer(
    runner, options, tp_size, hidden, indexshare, eager
):
    configure_tp(options, tp_size)
    options.decode_eager, options.compilation_mode = eager, 0
    options.hidden_state_prefetch, options.indexshare_prefetch = hidden, indexshare
    options.prefetch_top_k = 256
    options.prepare_only = True
    run, config = runner.prepare(options)
    assert config["prefetch_flags"] == {"hidden_state": hidden, "indexshare": indexshare, "prefetch_top_k": 256}
    args = config["commands"]["decode"]
    sparse = json.loads(args[args.index("--additional-config") + 1])["sparse_kv_offload_config"]
    assert sparse["enable_prefetch_with_hidden_states"] is hidden
    assert sparse["prefetch_indexshare_kv"] is indexshare
    assert sparse["prefetch_top_k"] == 256
    assert "install_prefetch_audit" in (run / "decode/bootstrap/sitecustomize.py").read_text()
    assert "install_prefetch_audit" not in (run / "prefill/bootstrap/sitecustomize.py").read_text()
    assert not (run / "prefill.pid").exists()


@pytest.mark.parametrize("mismatch", [None, "endpoint_sha256", "layout_sha256", "bytes"])
def test_tp_native_storage_identity_matches_registration_and_layout(runner, options, tmp_path, mismatch):
    configure_tp2(options)
    make_tp2_audits(tmp_path)
    for rank in range(2):
        path = tmp_path / f"decode/worker-dp0-tp{rank}.json"
        record = json.loads(path.read_text())
        record.pop("shared_store_identity")
        identity = dict(backend="urma", bytes=4096, endpoint_sha256="a" * 64, layout_sha256="b" * 64)
        if rank == 1 and mismatch:
            identity[mismatch] = 8192 if mismatch == "bytes" else "c" * 64
        record["storage_identity"] = identity
        path.write_text(json.dumps(record))
    if mismatch:
        with pytest.raises(RuntimeError, match="physical cold segment"):
            runner.validate_audits(tmp_path, 1, topology=runner.parallel_topology(options))
    else:
        runner.validate_audits(tmp_path, 1, topology=runner.parallel_topology(options))


@pytest.mark.parametrize("dtype,valid", [("bf16", True), ("int8", False)])
def test_tp_bfloat16_indexer_requires_no_quantization_scale(runner, options, tmp_path, dtype, valid):
    configure_tp2(options)
    make_tp2_audits(tmp_path)
    for path in tmp_path.glob("*/worker*.json"):
        record = json.loads(path.read_text())
        record["component_hashes"] = {
            key: value for key, value in record["component_hashes"].items() if not key.endswith("/scale")
        }
        path.write_text(json.dumps(record))
    if valid:
        runner.validate_audits(tmp_path, 1, topology=runner.parallel_topology(options), indexer_dtype=dtype)
    else:
        with pytest.raises(RuntimeError, match="required scale"):
            runner.validate_audits(tmp_path, 1, topology=runner.parallel_topology(options), indexer_dtype=dtype)
