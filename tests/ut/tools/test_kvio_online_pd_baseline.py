# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "benchmarks/sparse_kv_offload/run_online_pd_baseline.py"


@pytest.fixture
def baseline(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    spec = importlib.util.spec_from_file_location("run_online_pd_baseline", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def options(tmp_path):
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
    return SimpleNamespace(
        model=model,
        output=tmp_path / "baseline",
        devices="0",
        port=8930,
        worker_port=56710,
        dp_port=56810,
        prompt_tokens=4096,
        output_tokens=128,
        rounds=1,
        mtp_tokens=3,
        max_model_len=8192,
        prefill_batch_tokens=1024,
        memory_utilization=0.85,
        decode_eager=False,
        env=None,
        binding_dir=None,
    )


@pytest.mark.parametrize("eager", [False, True])
def test_standalone_reference_uses_same_mode_without_connector(baseline, options, eager):
    options.decode_eager = eager
    args = baseline.arguments(options)
    assert "--kv-transfer-config" not in args
    assert json.loads(args[args.index("--additional-config") + 1])["sparse_kv_offload_config"] == {"enabled": False}
    assert "--enable-chunked-prefill" in args
    assert args[args.index("--max-num-batched-tokens") + 1] == "1024"
    assert ("--enforce-eager" in args) == eager
    compilation = json.loads(args[args.index("--compilation-config") + 1])
    assert compilation["cudagraph_mode"] == ("NONE" if eager else "FULL_DECODE_ONLY")
    assert json.loads(args[args.index("--speculative-config") + 1])["num_speculative_tokens"] == 3


def test_prepare_records_reproducible_no_offload_configuration(baseline, options):
    output, config = baseline.prepare(options)
    assert not config["sparse_offload"] and config["kv_connector"] is None
    assert config["kv_cache_dtype"] == config["indexer_kv_dtype"] == "int8"
    assert config["seed"] == 1024 and config["mtp_tokens"] == 3
    assert "export ASCEND_RT_VISIBLE_DEVICES=0" in (output / "launch-baseline.sh").read_text()


def test_collect_keeps_exact_real_prompt_and_output_tokens(baseline, options, monkeypatch):
    output, config = baseline.prepare(options)
    (output / "decode.log").write_text("Replaying aclgraph\n")
    requests = []

    def post(url, body):
        requests.append((url, body))
        return (
            {"tokens": list(range(5000))}
            if url.endswith("/tokenize")
            else {"choices": [{"token_ids": list(range(128))}]}
        )

    monkeypatch.setattr(baseline, "post", post)
    result = baseline.collect(options, output, config)
    assert result["rounds"][0]["prompt_token_ids"] == list(range(4096))
    assert result["rounds"][0]["output_token_ids"] == list(range(128))
    assert result["native_replay_observed"]
    assert "kv_transfer_params" not in requests[1][1]
    assert json.loads((output / "baseline.json").read_text()) == result


def test_scenario_baseline_preserves_variable_lengths_and_can_load_as_exact_golden(baseline, options, monkeypatch):
    options.request_scenarios = options.model.parent / "requests.json"
    options.request_scenarios.write_text(
        json.dumps(
            {
                "requests": [
                    {"request_id": f"r-{number}", "prompt_tokens": length, "output_tokens": 128 + number}
                    for number, length in enumerate((2177, 4095, 4096, 4225))
                ]
            }
        )
    )
    output, config = baseline.prepare(options)
    (output / "decode.log").write_text("Replaying aclgraph\n")

    def post(url, body):
        return (
            {"tokens": list(range(6000))}
            if url.endswith("/tokenize")
            else {"choices": [{"token_ids": list(range(body["max_tokens"]))}]}
        )

    monkeypatch.setattr(baseline, "post", post)
    result = baseline.collect(options, output, config)
    assert config["rounds"] == 4 and config["prompt_tokens"] is None
    assert [record["prompt_tokens"] for record in result["rounds"]] == [2177, 4095, 4096, 4225]
    assert [len(record["output_token_ids"]) for record in result["rounds"]] == [128, 129, 130, 131]
    assert result["queue_evidence"] == []
    options.baseline_results = output / "baseline.json"
    online = importlib.import_module("run_online_pd")
    assert online.load_baseline(options) == result
