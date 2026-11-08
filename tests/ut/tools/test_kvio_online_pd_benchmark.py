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


@pytest.mark.parametrize("mtp", [0, 3])
@pytest.mark.parametrize("eager", [False, True])
def test_live_connector_arguments_keep_prefill_and_decode_separate(runner, options, mtp, eager):
    options.mtp_tokens, options.decode_eager = mtp, eager
    for role in ("prefill", "decode"):
        args = runner.server_arguments(options, role)
        transfer = json.loads(args[args.index("--kv-transfer-config") + 1])
        assert transfer["kv_connector"] == "SfaRemoteD2HConnector"
        assert transfer["kv_connector_extra_config"]["transfer_backend"] == "kvio"
        assert transfer["kv_connector_extra_config"]["kvio_mock"]
        assert "Snapshot" not in json.dumps(transfer)
        offload = json.loads(args[args.index("--additional-config") + 1])["sparse_kv_offload_config"]
        assert offload["enabled"] == (role == "decode")
        assert "--no-async-scheduling" in args
        assert ("--enforce-eager" in args) == (role == "prefill" or eager)
        assert ("--speculative-config" in args) == bool(mtp)
        if mtp:
            assert json.loads(args[args.index("--speculative-config") + 1])["num_speculative_tokens"] == 3
        if role == "decode" and not eager:
            assert json.loads(args[args.index("--compilation-config") + 1])["cudagraph_capture_sizes"] == [mtp + 1]
        if role == "prefill":
            assert args[args.index("--max-num-batched-tokens") + 1] == "1024"
            assert "--enable-chunked-prefill" in args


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
            audit["kvio_get_stats"] = {"get_descriptors": 4}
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
