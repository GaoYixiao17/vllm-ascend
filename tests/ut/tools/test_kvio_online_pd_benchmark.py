# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import hashlib
import importlib.util
import json
import shlex
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "benchmarks/sparse_kv_offload/run_online_pd.py"


@pytest.fixture
def runner():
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
